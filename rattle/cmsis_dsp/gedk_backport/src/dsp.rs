//! Pure-Rust portable scalar port of ARM CMSIS-DSP v1.18.0 kernels.
//!
//! Numerical contracts:
//! - Regime A (`0 LSB` vs portable scalar `libCMSISDSP.a`): `arm_fir_q15`, `arm_cfft_q15`.
//! - Regime B (`0 ULP` bit-exact IEEE-754 binary32 vs portable scalar
//!   `libCMSISDSP.a -O2 -fno-fast-math`): `arm_fir_f32`,
//!   `arm_biquad_cascade_df2t_f32`, `arm_rfft_fast_f32` (256/1024),
//!   `arm_cfft_f32` (128/256/512), `arm_pid_f32`,
//!   `arm_clarke_f32`, `arm_park_f32`, `arm_inv_park_f32`, `arm_inv_clarke_f32`,
//!   `arm_lms_norm_f32`.

use crate::tables::{
    ARM_BITREV_INDEX_TABLE_128, ARM_BITREV_INDEX_TABLE_256, ARM_BITREV_INDEX_TABLE_512,
    ARM_BITREV_INDEX_TABLE_FIXED_256, TWIDDLE_COEF_128, TWIDDLE_COEF_256, TWIDDLE_COEF_256_Q15,
    TWIDDLE_COEF_512, TWIDDLE_COEF_RFFT_256, TWIDDLE_COEF_RFFT_1024,
};

/// Active execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Rust,
}

impl Backend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Backend::Rust => "rust",
        }
    }
}

/// Summary telemetry snapshot for UI display.
#[derive(Debug, Clone, Copy, Default)]
pub struct CmsisDspTelemetry {
    pub fir_f32_last: f32,
    pub fir_q15_last: i16,
    pub biquad_f32_last: f32,
    pub rfft256_dc: f32,
    pub rfft1024_dc: f32,
    pub cfft256_f32_re0: f32,
    pub cfft256_q15_re0: i16,
    pub pid_last: f32,
    pub lms_err_last: f32,
}

// ---------------------------------------------------------------------------
// Fixed-point helpers (matching CMSIS-DSP portable scalar `none.h`)
// ---------------------------------------------------------------------------

#[inline]
fn ssat16_i32(val: i32) -> i16 {
    if val > i16::MAX as i32 {
        i16::MAX
    } else if val < i16::MIN as i32 {
        i16::MIN
    } else {
        val as i16
    }
}

#[inline]
fn ssat16_i64(val: i64) -> i16 {
    if val > i16::MAX as i64 {
        i16::MAX
    } else if val < i16::MIN as i64 {
        i16::MIN
    } else {
        val as i16
    }
}

// ---------------------------------------------------------------------------
// 1. arm_fir_f32 (portable scalar, ARM_MATH_LOOPUNROLL=ON)
// ---------------------------------------------------------------------------

/// Stateful wrapper for `arm_fir_f32`.
pub struct FirF32<'a> {
    pub coeffs: &'a [f32],
    pub state: &'a mut [f32],
}

impl<'a> FirF32<'a> {
    pub fn new(coeffs: &'a [f32], state: &'a mut [f32], block_size: usize) -> Self {
        assert!(!coeffs.is_empty(), "num_taps must be > 0");
        assert!(
            state.len() >= coeffs.len() + block_size - 1,
            "fir_f32 state buffer too short"
        );
        state[..coeffs.len() + block_size - 1].fill(0.0);
        Self { coeffs, state }
    }

    pub fn process(&mut self, src: &[f32], dst: &mut [f32]) {
        arm_fir_f32_slice(self.coeffs, self.state, src, dst);
    }
}

/// Slice-based `arm_fir_f32` matching portable scalar `ARM_MATH_LOOPUNROLL=ON`.
pub fn arm_fir_f32_slice(coeffs: &[f32], state: &mut [f32], src: &[f32], dst: &mut [f32]) {
    let num_taps = coeffs.len();
    let block_size = src.len();
    assert_eq!(dst.len(), block_size, "dst length must match src length");
    assert!(num_taps > 0, "num_taps must be > 0");
    assert!(
        state.len() >= num_taps + block_size - 1,
        "state buffer must have len >= num_taps + block_size - 1"
    );

    #[cfg(feature = "rattle")]
    if num_taps + block_size <= 1_073_741_824 {
        use crate::rattle_bridge::{RattleMode, current_mode, fir_f32_base, fir_f32_opt};
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                fir_f32_base(coeffs, state, src, dst);
                return;
            }
            RattleMode::Opt => {
                fir_f32_opt(coeffs, state, src, dst);
                return;
            }
            RattleMode::Rust => {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above; all slice lengths checked by asserts above.
        unsafe {
            arm_fir_f32_avx2(coeffs, state, src, dst);
        }
        return;
    }

    let keep = num_taps - 1;
    state[keep..keep + block_size].copy_from_slice(src);
    let mut dst_idx = 0usize;
    while dst_idx + 8 <= block_size {
        let mut acc = [0.0_f32; 8];
        for (t, &c0) in coeffs.iter().enumerate() {
            let s = &state[dst_idx + t..dst_idx + t + 8];
            for j in 0..8 {
                acc[j] += s[j] * c0;
            }
        }
        dst[dst_idx..dst_idx + 8].copy_from_slice(&acc);
        dst_idx += 8;
    }
    while dst_idx < block_size {
        let mut acc0 = 0.0_f32;
        for (t, &c0) in coeffs.iter().enumerate() {
            acc0 += state[dst_idx + t] * c0;
        }
        dst[dst_idx] = acc0;
        dst_idx += 1;
    }
    state.copy_within(block_size..block_size + keep, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arm_fir_f32_avx2(coeffs: &[f32], state: &mut [f32], src: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps,
    };
    let num_taps = coeffs.len();
    let block_size = src.len();
    let keep = num_taps - 1;
    state[keep..keep + block_size].copy_from_slice(src);

    let mut dst_idx = 0usize;
    let s_ptr = state.as_ptr();
    let d_ptr = dst.as_mut_ptr();

    while dst_idx + 32 <= block_size {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        for (t, &c) in coeffs.iter().enumerate() {
            let vc = _mm256_set1_ps(c);
            let p = unsafe { s_ptr.add(dst_idx + t) };
            let x0 = unsafe { _mm256_loadu_ps(p) };
            let x1 = unsafe { _mm256_loadu_ps(p.add(8)) };
            let x2 = unsafe { _mm256_loadu_ps(p.add(16)) };
            let x3 = unsafe { _mm256_loadu_ps(p.add(24)) };
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x0, vc));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(x1, vc));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(x2, vc));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(x3, vc));
        }
        unsafe {
            _mm256_storeu_ps(d_ptr.add(dst_idx), acc0);
            _mm256_storeu_ps(d_ptr.add(dst_idx + 8), acc1);
            _mm256_storeu_ps(d_ptr.add(dst_idx + 16), acc2);
            _mm256_storeu_ps(d_ptr.add(dst_idx + 24), acc3);
        }
        dst_idx += 32;
    }

    while dst_idx + 8 <= block_size {
        let mut acc0 = _mm256_setzero_ps();
        for (t, &c) in coeffs.iter().enumerate() {
            let vc = _mm256_set1_ps(c);
            let x0 = unsafe { _mm256_loadu_ps(s_ptr.add(dst_idx + t)) };
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(x0, vc));
        }
        unsafe { _mm256_storeu_ps(d_ptr.add(dst_idx), acc0) };
        dst_idx += 8;
    }

    while dst_idx < block_size {
        let mut acc0 = 0.0_f32;
        for (t, &c) in coeffs.iter().enumerate() {
            acc0 += state[dst_idx + t] * c;
        }
        dst[dst_idx] = acc0;
        dst_idx += 1;
    }

    state.copy_within(block_size..block_size + keep, 0);
}

// ---------------------------------------------------------------------------
// 2. arm_fir_q15 (portable scalar, ARM_MATH_LOOPUNROLL=ON, exact 64-bit acc)
// ---------------------------------------------------------------------------

/// Stateful wrapper for `arm_fir_q15`.
pub struct FirQ15<'a> {
    pub coeffs: &'a [i16],
    pub state: &'a mut [i16],
}

impl<'a> FirQ15<'a> {
    pub fn new(coeffs: &'a [i16], state: &'a mut [i16], block_size: usize) -> Self {
        assert!(!coeffs.is_empty() && coeffs.len() >= 4 && coeffs.len() % 2 == 0);
        assert!(
            state.len() >= coeffs.len() + block_size,
            "fir_q15 state buffer must have len >= num_taps + block_size"
        );
        state[..coeffs.len() + block_size].fill(0);
        Self { coeffs, state }
    }

    pub fn process(&mut self, src: &[i16], dst: &mut [i16]) {
        arm_fir_q15_slice(self.coeffs, self.state, src, dst);
    }
}

/// Slice-based `arm_fir_q15` matching portable scalar `ARM_MATH_LOOPUNROLL=ON`.
///
/// Requires `num_taps` even and `>= 4`, and `state.len() >= num_taps + block_size`.
pub fn arm_fir_q15_slice(coeffs: &[i16], state: &mut [i16], src: &[i16], dst: &mut [i16]) {
    let num_taps = coeffs.len();
    let block_size = src.len();
    assert_eq!(dst.len(), block_size, "dst length must match src length");
    assert!(
        num_taps >= 4 && num_taps % 2 == 0,
        "arm_fir_q15 requires even num_taps >= 4"
    );
    assert!(
        state.len() >= num_taps + block_size,
        "state buffer must have len >= num_taps + block_size"
    );

    #[cfg(feature = "rattle")]
    if num_taps <= 65_536 && num_taps + block_size <= 1_073_741_824 {
        use crate::rattle_bridge::{RattleMode, current_mode, fir_q15_base, fir_q15_opt};
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                fir_q15_base(coeffs, state, src, dst);
                return;
            }
            RattleMode::Opt => {
                fir_q15_opt(coeffs, state, src, dst);
                return;
            }
            RattleMode::Rust => {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above; all slice lengths checked by asserts above.
        unsafe {
            arm_fir_q15_avx2(coeffs, state, src, dst);
        }
        return;
    }

    let keep = num_taps - 1;
    state[keep..keep + block_size].copy_from_slice(src);

    let mut dst_idx = 0usize;
    while dst_idx + 4 <= block_size {
        let mut acc = [0i64; 4];
        for (t, &c) in coeffs.iter().enumerate() {
            let c64 = c as i64;
            let s = &state[dst_idx + t..dst_idx + t + 4];
            acc[0] += (s[0] as i64) * c64;
            acc[1] += (s[1] as i64) * c64;
            acc[2] += (s[2] as i64) * c64;
            acc[3] += (s[3] as i64) * c64;
        }
        for j in 0..4 {
            dst[dst_idx + j] = ssat16_i64(acc[j] >> 15);
        }
        dst_idx += 4;
    }
    while dst_idx < block_size {
        let mut acc: i64 = 0;
        for (t, &c) in coeffs.iter().enumerate() {
            acc += (state[dst_idx + t] as i32 * c as i32) as i64;
        }
        dst[dst_idx] = ssat16_i64(acc >> 15);
        dst_idx += 1;
    }
    state.copy_within(block_size..block_size + keep, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn arm_fir_q15_avx2(coeffs: &[i16], state: &mut [i16], src: &[i16], dst: &mut [i16]) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi16_epi32,
        _mm256_cvtepi32_epi64, _mm256_extracti128_si256, _mm256_mullo_epi32, _mm256_set1_epi32,
        _mm256_setzero_si256, _mm256_storeu_si256,
    };
    let num_taps = coeffs.len();
    let block_size = src.len();
    let keep = num_taps - 1;
    state[keep..keep + block_size].copy_from_slice(src);

    let s_ptr = state.as_ptr();
    let mut dst_idx = 0usize;

    // 8-output-wide exact 64-bit Q15 MAC: vpmovsxwd + vpmulld (8 exact i32 products) -> 2x vpmovsxdq + vpaddq
    while dst_idx + 8 <= block_size {
        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        for (t, &c) in coeffs.iter().enumerate() {
            let vc = _mm256_set1_epi32(c as i32);
            let s16 = unsafe { _mm_loadu_si128(s_ptr.add(dst_idx + t) as *const __m128i) };
            let s32 = _mm256_cvtepi16_epi32(s16);
            let p32 = _mm256_mullo_epi32(s32, vc);
            let p_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p32));
            let p_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(p32));
            acc0 = _mm256_add_epi64(acc0, p_lo);
            acc1 = _mm256_add_epi64(acc1, p_hi);
        }
        let mut a0 = [0i64; 4];
        let mut a1 = [0i64; 4];
        unsafe {
            _mm256_storeu_si256(a0.as_mut_ptr() as *mut _, acc0);
            _mm256_storeu_si256(a1.as_mut_ptr() as *mut _, acc1);
        }
        dst[dst_idx] = ssat16_i64(a0[0] >> 15);
        dst[dst_idx + 1] = ssat16_i64(a0[1] >> 15);
        dst[dst_idx + 2] = ssat16_i64(a0[2] >> 15);
        dst[dst_idx + 3] = ssat16_i64(a0[3] >> 15);
        dst[dst_idx + 4] = ssat16_i64(a1[0] >> 15);
        dst[dst_idx + 5] = ssat16_i64(a1[1] >> 15);
        dst[dst_idx + 6] = ssat16_i64(a1[2] >> 15);
        dst[dst_idx + 7] = ssat16_i64(a1[3] >> 15);
        dst_idx += 8;
    }

    while dst_idx < block_size {
        let mut acc: i64 = 0;
        for (t, &c) in coeffs.iter().enumerate() {
            acc += (state[dst_idx + t] as i32 * c as i32) as i64;
        }
        dst[dst_idx] = ssat16_i64(acc >> 15);
        dst_idx += 1;
    }

    state.copy_within(block_size..block_size + keep, 0);
}

// ---------------------------------------------------------------------------
// 3. arm_biquad_cascade_df2T_f32 (CMSIS-DSP negated a1/a2 sign convention)
// ---------------------------------------------------------------------------

/// Stateful wrapper for `arm_biquad_cascade_df2T_f32`.
pub struct BiquadCascadeDf2TF32<'a> {
    pub num_stages: usize,
    pub coeffs: &'a [f32],
    pub state: &'a mut [f32],
}

impl<'a> BiquadCascadeDf2TF32<'a> {
    pub fn new(num_stages: usize, coeffs: &'a [f32], state: &'a mut [f32]) -> Self {
        assert!(num_stages > 0, "num_stages must be > 0");
        assert!(coeffs.len() >= num_stages * 5, "coeffs buffer too short");
        assert!(state.len() >= num_stages * 2, "state buffer too short");
        state[..num_stages * 2].fill(0.0);
        Self {
            num_stages,
            coeffs,
            state,
        }
    }

    pub fn process(&mut self, src: &[f32], dst: &mut [f32]) {
        arm_biquad_cascade_df2t_f32_slice(self.num_stages, self.coeffs, self.state, src, dst);
    }
}

/// Slice-based `arm_biquad_cascade_df2T_f32`.
///
/// Coefficient layout per stage: `[b0, b1, b2, -a1_std, -a2_std]`.
pub fn arm_biquad_cascade_df2t_f32_slice(
    num_stages: usize,
    coeffs: &[f32],
    state: &mut [f32],
    src: &[f32],
    dst: &mut [f32],
) {
    let block_size = src.len();
    assert_eq!(dst.len(), block_size, "dst length must match src length");
    assert!(num_stages > 0, "num_stages must be > 0");
    assert!(coeffs.len() >= num_stages * 5, "coeffs buffer too short");
    assert!(state.len() >= num_stages * 2, "state buffer too short");

    #[cfg(feature = "rattle")]
    if num_stages <= 1024 {
        use crate::rattle_bridge::{
            RattleMode, biquad_df2t_f32_base, biquad_df2t_f32_opt, current_mode,
        };
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                biquad_df2t_f32_base(num_stages, coeffs, state, src, dst);
                return;
            }
            RattleMode::Opt => {
                biquad_df2t_f32_opt(num_stages, coeffs, state, src, dst);
                return;
            }
            RattleMode::Rust => {}
        }
    }

    let mut stage = 0usize;
    while stage + 2 <= num_stages {
        let c0 = stage * 5;
        let s0 = stage * 2;
        let b0_0 = coeffs[c0];
        let b1_0 = coeffs[c0 + 1];
        let b2_0 = coeffs[c0 + 2];
        let a1_0 = coeffs[c0 + 3];
        let a2_0 = coeffs[c0 + 4];
        let mut d1_0 = state[s0];
        let mut d2_0 = state[s0 + 1];

        let c1 = c0 + 5;
        let b0_1 = coeffs[c1];
        let b1_1 = coeffs[c1 + 1];
        let b2_1 = coeffs[c1 + 2];
        let a1_1 = coeffs[c1 + 3];
        let a2_1 = coeffs[c1 + 4];
        let mut d1_1 = state[s0 + 2];
        let mut d2_1 = state[s0 + 3];

        if stage == 0 {
            for (&xn0, y_out) in src.iter().zip(dst.iter_mut()) {
                let y0 = b0_0 * xn0 + d1_0;
                let nd1_0 = (b1_0 * xn0 + d2_0) + a1_0 * y0;
                d2_0 = b2_0 * xn0 + a2_0 * y0;
                d1_0 = nd1_0;

                let y1 = b0_1 * y0 + d1_1;
                let nd1_1 = (b1_1 * y0 + d2_1) + a1_1 * y1;
                d2_1 = b2_1 * y0 + a2_1 * y1;
                d1_1 = nd1_1;

                *y_out = y1;
            }
        } else {
            for sample in dst.iter_mut() {
                let xn0 = *sample;
                let y0 = b0_0 * xn0 + d1_0;
                let nd1_0 = (b1_0 * xn0 + d2_0) + a1_0 * y0;
                d2_0 = b2_0 * xn0 + a2_0 * y0;
                d1_0 = nd1_0;

                let y1 = b0_1 * y0 + d1_1;
                let nd1_1 = (b1_1 * y0 + d2_1) + a1_1 * y1;
                d2_1 = b2_1 * y0 + a2_1 * y1;
                d1_1 = nd1_1;

                *sample = y1;
            }
        }

        state[s0] = d1_0;
        state[s0 + 1] = d2_0;
        state[s0 + 2] = d1_1;
        state[s0 + 3] = d2_1;
        stage += 2;
    }

    if stage < num_stages {
        let c_off = stage * 5;
        let s_off = stage * 2;
        let b0 = coeffs[c_off];
        let b1 = coeffs[c_off + 1];
        let b2 = coeffs[c_off + 2];
        let a1 = coeffs[c_off + 3];
        let a2 = coeffs[c_off + 4];
        let mut d1 = state[s_off];
        let mut d2 = state[s_off + 1];

        if stage == 0 {
            for (&xn1, y_out) in src.iter().zip(dst.iter_mut()) {
                let acc1 = b0 * xn1 + d1;
                d1 = b1 * xn1 + d2;
                d1 += a1 * acc1;
                d2 = b2 * xn1;
                d2 += a2 * acc1;
                *y_out = acc1;
            }
        } else {
            for sample in dst.iter_mut() {
                let xn1 = *sample;
                let acc1 = b0 * xn1 + d1;
                d1 = b1 * xn1 + d2;
                d1 += a1 * acc1;
                d2 = b2 * xn1;
                d2 += a2 * acc1;
                *sample = acc1;
            }
        }

        state[s_off] = d1;
        state[s_off + 1] = d2;
    }
}

// ---------------------------------------------------------------------------
// 4. arm_cfft_f32 (N=128, 256, 512 portable scalar mixed radix-8)
// ---------------------------------------------------------------------------

#[inline]
fn arm_bitreversal_32(buf: &mut [f32], table: &[u16]) {
    let mut i = 0usize;
    while i < table.len() {
        let a = (table[i] >> 2) as usize;
        let b = (table[i + 1] >> 2) as usize;
        buf.swap(a, b);
        buf.swap(a + 1, b + 1);
        i += 2;
    }
}

#[inline]
fn arm_bitreversal_16(buf: &mut [i16], table: &[u16]) {
    let mut i = 0usize;
    while i < table.len() {
        let a = (table[i] >> 2) as usize;
        let b = (table[i + 1] >> 2) as usize;
        buf.swap(a, b);
        buf.swap(a + 1, b + 1);
        i += 2;
    }
}

/// Core radix-8 DIF butterfly matching `arm_cfft_radix8_f32.c`.
fn arm_radix8_butterfly_f32(
    p_src: &mut [f32],
    fft_len: usize,
    p_coef: &[f32],
    mut twid_coef_modifier: usize,
) {
    const C81: f32 = 0.707_106_781_18_f32;
    let mut n2 = fft_len;

    loop {
        let n1 = n2;
        n2 >>= 3;
        let mut i1 = 0usize;

        while i1 < fft_len {
            let i2 = i1 + n2;
            let i3 = i2 + n2;
            let i4 = i3 + n2;
            let i5 = i4 + n2;
            let i6 = i5 + n2;
            let i7 = i6 + n2;
            let i8 = i7 + n2;

            let mut r1 = p_src[2 * i1] + p_src[2 * i5];
            let mut r5 = p_src[2 * i1] - p_src[2 * i5];
            let mut r2 = p_src[2 * i2] + p_src[2 * i6];
            let mut r6 = p_src[2 * i2] - p_src[2 * i6];
            let mut r3 = p_src[2 * i3] + p_src[2 * i7];
            let mut r7 = p_src[2 * i3] - p_src[2 * i7];
            let mut r4 = p_src[2 * i4] + p_src[2 * i8];
            let mut r8 = p_src[2 * i4] - p_src[2 * i8];

            let mut t1 = r1 - r3;
            r1 += r3;
            r3 = r2 - r4;
            r2 += r4;
            p_src[2 * i1] = r1 + r2;
            p_src[2 * i5] = r1 - r2;

            r1 = p_src[2 * i1 + 1] + p_src[2 * i5 + 1];
            let mut s5 = p_src[2 * i1 + 1] - p_src[2 * i5 + 1];
            r2 = p_src[2 * i2 + 1] + p_src[2 * i6 + 1];
            let mut s6 = p_src[2 * i2 + 1] - p_src[2 * i6 + 1];
            let mut s3 = p_src[2 * i3 + 1] + p_src[2 * i7 + 1];
            let mut s7 = p_src[2 * i3 + 1] - p_src[2 * i7 + 1];
            r4 = p_src[2 * i4 + 1] + p_src[2 * i8 + 1];
            let mut s8 = p_src[2 * i4 + 1] - p_src[2 * i8 + 1];

            let mut t2 = r1 - s3;
            r1 += s3;
            s3 = r2 - r4;
            r2 += r4;
            p_src[2 * i1 + 1] = r1 + r2;
            p_src[2 * i5 + 1] = r1 - r2;
            p_src[2 * i3] = t1 + s3;
            p_src[2 * i7] = t1 - s3;
            p_src[2 * i3 + 1] = t2 - r3;
            p_src[2 * i7 + 1] = t2 + r3;

            r1 = (r6 - r8) * C81;
            r6 = (r6 + r8) * C81;
            r2 = (s6 - s8) * C81;
            s6 = (s6 + s8) * C81;

            t1 = r5 - r1;
            r5 += r1;
            r8 = r7 - r6;
            r7 += r6;
            t2 = s5 - r2;
            s5 += r2;
            s8 = s7 - s6;
            s7 += s6;

            p_src[2 * i2] = r5 + s7;
            p_src[2 * i8] = r5 - s7;
            p_src[2 * i6] = t1 + s8;
            p_src[2 * i4] = t1 - s8;
            p_src[2 * i2 + 1] = s5 - r7;
            p_src[2 * i8 + 1] = s5 + r7;
            p_src[2 * i6 + 1] = t2 - r8;
            p_src[2 * i4 + 1] = t2 + r8;

            i1 += n1;
        }

        if n2 < 8 {
            break;
        }

        let mut ia1 = 0usize;
        let mut j = 1usize;

        while j < n2 {
            let id = ia1 + twid_coef_modifier;
            ia1 = id;
            let ia2 = ia1 + id;
            let ia3 = ia2 + id;
            let ia4 = ia3 + id;
            let ia5 = ia4 + id;
            let ia6 = ia5 + id;
            let ia7 = ia6 + id;

            let co2 = p_coef[2 * ia1];
            let co3 = p_coef[2 * ia2];
            let co4 = p_coef[2 * ia3];
            let co5 = p_coef[2 * ia4];
            let co6 = p_coef[2 * ia5];
            let co7 = p_coef[2 * ia6];
            let co8 = p_coef[2 * ia7];
            let si2 = p_coef[2 * ia1 + 1];
            let si3 = p_coef[2 * ia2 + 1];
            let si4 = p_coef[2 * ia3 + 1];
            let si5 = p_coef[2 * ia4 + 1];
            let si6 = p_coef[2 * ia5 + 1];
            let si7 = p_coef[2 * ia6 + 1];
            let si8 = p_coef[2 * ia7 + 1];

            let mut i1 = j;
            while i1 < fft_len {
                let i2 = i1 + n2;
                let i3 = i2 + n2;
                let i4 = i3 + n2;
                let i5 = i4 + n2;
                let i6 = i5 + n2;
                let i7 = i6 + n2;
                let i8 = i7 + n2;

                let mut r1 = p_src[2 * i1] + p_src[2 * i5];
                let mut r5 = p_src[2 * i1] - p_src[2 * i5];
                let mut r2 = p_src[2 * i2] + p_src[2 * i6];
                let mut r6 = p_src[2 * i2] - p_src[2 * i6];
                let mut r3 = p_src[2 * i3] + p_src[2 * i7];
                let mut r7 = p_src[2 * i3] - p_src[2 * i7];
                let r4 = p_src[2 * i4] + p_src[2 * i8];
                let mut r8 = p_src[2 * i4] - p_src[2 * i8];

                let mut t1 = r1 - r3;
                r1 += r3;
                r3 = r2 - r4;
                r2 += r4;
                p_src[2 * i1] = r1 + r2;
                r2 = r1 - r2;

                let mut s1 = p_src[2 * i1 + 1] + p_src[2 * i5 + 1];
                let mut s5 = p_src[2 * i1 + 1] - p_src[2 * i5 + 1];
                let mut s2 = p_src[2 * i2 + 1] + p_src[2 * i6 + 1];
                let mut s6 = p_src[2 * i2 + 1] - p_src[2 * i6 + 1];
                let mut s3 = p_src[2 * i3 + 1] + p_src[2 * i7 + 1];
                let mut s7 = p_src[2 * i3 + 1] - p_src[2 * i7 + 1];
                let s4 = p_src[2 * i4 + 1] + p_src[2 * i8 + 1];
                let mut s8 = p_src[2 * i4 + 1] - p_src[2 * i8 + 1];

                let mut t2 = s1 - s3;
                s1 += s3;
                s3 = s2 - s4;
                s2 += s4;
                r1 = t1 + s3;
                t1 -= s3;
                p_src[2 * i1 + 1] = s1 + s2;
                s2 = s1 - s2;
                s1 = t2 - r3;
                t2 += r3;

                let p1 = co5 * r2;
                let p2 = si5 * s2;
                let p3 = co5 * s2;
                let p4 = si5 * r2;
                p_src[2 * i5] = p1 + p2;
                p_src[2 * i5 + 1] = p3 - p4;

                let p1 = co3 * r1;
                let p2 = si3 * s1;
                let p3 = co3 * s1;
                let p4 = si3 * r1;
                p_src[2 * i3] = p1 + p2;
                p_src[2 * i3 + 1] = p3 - p4;

                let p1 = co7 * t1;
                let p2 = si7 * t2;
                let p3 = co7 * t2;
                let p4 = si7 * t1;
                p_src[2 * i7] = p1 + p2;
                p_src[2 * i7 + 1] = p3 - p4;

                r1 = (r6 - r8) * C81;
                r6 = (r6 + r8) * C81;
                s1 = (s6 - s8) * C81;
                s6 = (s6 + s8) * C81;

                t1 = r5 - r1;
                r5 += r1;
                r8 = r7 - r6;
                r7 += r6;
                t2 = s5 - s1;
                s5 += s1;
                s8 = s7 - s6;
                s7 += s6;

                r1 = r5 + s7;
                r5 -= s7;
                r6 = t1 + s8;
                t1 -= s8;
                s1 = s5 - r7;
                s5 += r7;
                s6 = t2 - r8;
                t2 += r8;

                let p1 = co2 * r1;
                let p2 = si2 * s1;
                let p3 = co2 * s1;
                let p4 = si2 * r1;
                p_src[2 * i2] = p1 + p2;
                p_src[2 * i2 + 1] = p3 - p4;

                let p1 = co8 * r5;
                let p2 = si8 * s5;
                let p3 = co8 * s5;
                let p4 = si8 * r5;
                p_src[2 * i8] = p1 + p2;
                p_src[2 * i8 + 1] = p3 - p4;

                let p1 = co6 * r6;
                let p2 = si6 * s6;
                let p3 = co6 * s6;
                let p4 = si6 * r6;
                p_src[2 * i6] = p1 + p2;
                p_src[2 * i6 + 1] = p3 - p4;

                let p1 = co4 * t1;
                let p2 = si4 * t2;
                let p3 = co4 * t2;
                let p4 = si4 * t1;
                p_src[2 * i4] = p1 + p2;
                p_src[2 * i4 + 1] = p3 - p4;

                i1 += n1;
            }

            j += 1;
        }

        twid_coef_modifier <<= 3;
        if n2 <= 7 {
            break;
        }
    }
}

fn arm_cfft_radix8by2_f32(p1: &mut [f32], fft_len: usize, tw: &[f32]) {
    let mut i1 = 0usize;
    let mut i2 = fft_len;
    let half = fft_len >> 1;
    let mut m1 = half;
    let mut m2 = fft_len + half;
    let mut tw_i = 0usize;

    for _ in 0..(half >> 2) {
        let t1 = [p1[i1], p1[i1 + 1], p1[i1 + 2], p1[i1 + 3]];
        let mut t2 = [p1[i2], p1[i2 + 1], p1[i2 + 2], p1[i2 + 3]];
        let t3 = [p1[m1], p1[m1 + 1], p1[m1 + 2], p1[m1 + 3]];
        let mut t4 = [p1[m2], p1[m2 + 1], p1[m2 + 2], p1[m2 + 3]];

        p1[i1] = t1[0] + t2[0];
        p1[i1 + 1] = t1[1] + t2[1];
        p1[i1 + 2] = t1[2] + t2[2];
        p1[i1 + 3] = t1[3] + t2[3];
        i1 += 4;

        t2[0] = t1[0] - t2[0];
        t2[1] = t1[1] - t2[1];
        t2[2] = t1[2] - t2[2];
        t2[3] = t1[3] - t2[3];

        p1[m1] = t3[0] + t4[0];
        p1[m1 + 1] = t3[1] + t4[1];
        p1[m1 + 2] = t3[2] + t4[2];
        p1[m1 + 3] = t3[3] + t4[3];
        m1 += 4;

        t4[0] -= t3[0];
        t4[1] -= t3[1];
        t4[2] -= t3[2];
        t4[3] -= t3[3];

        let tw_r = tw[tw_i];
        let tw_im = tw[tw_i + 1];
        tw_i += 2;

        let m0 = t2[0] * tw_r;
        let mm1 = t2[1] * tw_im;
        let mm2 = t2[1] * tw_r;
        let mm3 = t2[0] * tw_im;
        p1[i2] = m0 + mm1;
        p1[i2 + 1] = mm2 - mm3;

        let m0 = t4[0] * tw_im;
        let mm1 = t4[1] * tw_r;
        let mm2 = t4[1] * tw_im;
        let mm3 = t4[0] * tw_r;
        p1[m2] = m0 - mm1;
        p1[m2 + 1] = mm2 + mm3;

        let tw_r = tw[tw_i];
        let tw_im = tw[tw_i + 1];
        tw_i += 2;

        let m0 = t2[2] * tw_r;
        let mm1 = t2[3] * tw_im;
        let mm2 = t2[3] * tw_r;
        let mm3 = t2[2] * tw_im;
        p1[i2 + 2] = m0 + mm1;
        p1[i2 + 3] = mm2 - mm3;
        i2 += 4;

        let m0 = t4[2] * tw_im;
        let mm1 = t4[3] * tw_r;
        let mm2 = t4[3] * tw_im;
        let mm3 = t4[2] * tw_r;
        p1[m2 + 2] = m0 - mm1;
        p1[m2 + 3] = mm2 + mm3;
        m2 += 4;
    }

    arm_radix8_butterfly_f32(&mut p1[..fft_len], half, tw, 2);
    arm_radix8_butterfly_f32(&mut p1[fft_len..2 * fft_len], half, tw, 2);
}

fn arm_cfft_radix8by4_f32(buf: &mut [f32], fft_len: usize, tw: &[f32]) {
    let col_stride = fft_len >> 1;
    let mut p1 = 0usize;
    let mut p2 = col_stride;
    let mut p3 = p2 + col_stride;
    let mut p4 = p3 + col_stride;

    let mut e1 = p2 - 1;
    let mut e2 = p3 - 1;
    let mut e3 = p4 - 1;
    let mut e4 = e3 + col_stride;

    let l = col_stride >> 1;
    let mut tw2 = 0usize;
    let mut tw3 = 0usize;
    let mut tw4 = 0usize;

    // TOP
    let p1ap3_0 = buf[p1] + buf[p3];
    let p1sp3_0 = buf[p1] - buf[p3];
    let p1ap3_1 = buf[p1 + 1] + buf[p3 + 1];
    let p1sp3_1 = buf[p1 + 1] - buf[p3 + 1];

    let t2_0 = p1sp3_0 + buf[p2 + 1] - buf[p4 + 1];
    let t2_1 = p1sp3_1 - buf[p2] + buf[p4];
    let t3_0 = p1ap3_0 - buf[p2] - buf[p4];
    let t3_1 = p1ap3_1 - buf[p2 + 1] - buf[p4 + 1];
    let t4_0 = p1sp3_0 - buf[p2 + 1] + buf[p4 + 1];
    let t4_1 = p1sp3_1 + buf[p2] - buf[p4];

    buf[p1] = p1ap3_0 + buf[p2] + buf[p4];
    buf[p1 + 1] = p1ap3_1 + buf[p2 + 1] + buf[p4 + 1];
    buf[p2] = t2_0;
    buf[p2 + 1] = t2_1;
    buf[p3] = t3_0;
    buf[p3 + 1] = t3_1;
    buf[p4] = t4_0;
    buf[p4 + 1] = t4_1;

    p1 += 2;
    p2 += 2;
    p3 += 2;
    p4 += 2;
    tw2 += 2;
    tw3 += 4;
    tw4 += 6;

    for _ in 0..((l - 2) >> 1) {
        // TOP
        let p1ap3_0 = buf[p1] + buf[p3];
        let p1sp3_0 = buf[p1] - buf[p3];
        let p1ap3_1 = buf[p1 + 1] + buf[p3 + 1];
        let p1sp3_1 = buf[p1 + 1] - buf[p3 + 1];

        let t2_0 = p1sp3_0 + buf[p2 + 1] - buf[p4 + 1];
        let t2_1 = p1sp3_1 - buf[p2] + buf[p4];
        let t3_0 = p1ap3_0 - buf[p2] - buf[p4];
        let t3_1 = p1ap3_1 - buf[p2 + 1] - buf[p4 + 1];
        let t4_0 = p1sp3_0 - buf[p2 + 1] + buf[p4 + 1];
        let t4_1 = p1sp3_1 + buf[p2] - buf[p4];

        buf[p1] = p1ap3_0 + buf[p2] + buf[p4];
        buf[p1 + 1] = p1ap3_1 + buf[p2 + 1] + buf[p4 + 1];
        p1 += 2;

        // BOTTOM
        let p1ap3_1 = buf[e1 - 1] + buf[e3 - 1];
        let p1sp3_1 = buf[e1 - 1] - buf[e3 - 1];
        let p1ap3_0 = buf[e1] + buf[e3];
        let p1sp3_0 = buf[e1] - buf[e3];

        let t2_2 = buf[e2] - buf[e4] + p1sp3_1;
        let t2_3 = buf[e1] - buf[e3] - buf[e2 - 1] + buf[e4 - 1];
        let t3_2 = p1ap3_1 - buf[e2 - 1] - buf[e4 - 1];
        let t3_3 = p1ap3_0 - buf[e2] - buf[e4];
        let t4_2 = buf[e2] - buf[e4] - p1sp3_1;
        let t4_3 = buf[e4 - 1] - buf[e2 - 1] - p1sp3_0;

        buf[e1] = p1ap3_0 + buf[e2] + buf[e4];
        buf[e1 - 1] = p1ap3_1 + buf[e2 - 1] + buf[e4 - 1];
        e1 -= 2;

        // COL 2
        let tw_r = tw[tw2];
        let tw_im = tw[tw2 + 1];
        tw2 += 2;

        let m0 = t2_0 * tw_r;
        let m1 = t2_1 * tw_im;
        let m2 = t2_1 * tw_r;
        let m3 = t2_0 * tw_im;
        buf[p2] = m0 + m1;
        buf[p2 + 1] = m2 - m3;
        p2 += 2;

        let m0 = t2_3 * tw_im;
        let m1 = t2_2 * tw_r;
        let m2 = t2_2 * tw_im;
        let m3 = t2_3 * tw_r;
        buf[e2] = m0 - m1;
        buf[e2 - 1] = m2 + m3;
        e2 -= 2;

        // COL 3
        let tw_r = tw[tw3];
        let tw_im = tw[tw3 + 1];
        tw3 += 4;

        let m0 = t3_0 * tw_r;
        let m1 = t3_1 * tw_im;
        let m2 = t3_1 * tw_r;
        let m3 = t3_0 * tw_im;
        buf[p3] = m0 + m1;
        buf[p3 + 1] = m2 - m3;
        p3 += 2;

        let m0 = -t3_3 * tw_r;
        let m1 = t3_2 * tw_im;
        let m2 = t3_2 * tw_r;
        let m3 = t3_3 * tw_im;
        buf[e3] = m0 - m1;
        buf[e3 - 1] = m3 - m2;
        e3 -= 2;

        // COL 4
        let tw_r = tw[tw4];
        let tw_im = tw[tw4 + 1];
        tw4 += 6;

        let m0 = t4_0 * tw_r;
        let m1 = t4_1 * tw_im;
        let m2 = t4_1 * tw_r;
        let m3 = t4_0 * tw_im;
        buf[p4] = m0 + m1;
        buf[p4 + 1] = m2 - m3;
        p4 += 2;

        let m0 = t4_3 * tw_im;
        let m1 = t4_2 * tw_r;
        let m2 = t4_2 * tw_im;
        let m3 = t4_3 * tw_r;
        buf[e4] = m0 - m1;
        buf[e4 - 1] = m2 + m3;
        e4 -= 2;
    }

    // MIDDLE
    let p1ap3_0 = buf[p1] + buf[p3];
    let p1sp3_0 = buf[p1] - buf[p3];
    let p1ap3_1 = buf[p1 + 1] + buf[p3 + 1];
    let p1sp3_1 = buf[p1 + 1] - buf[p3 + 1];

    let t2_0 = p1sp3_0 + buf[p2 + 1] - buf[p4 + 1];
    let t2_1 = p1sp3_1 - buf[p2] + buf[p4];
    let t3_0 = p1ap3_0 - buf[p2] - buf[p4];
    let t3_1 = p1ap3_1 - buf[p2 + 1] - buf[p4 + 1];
    let t4_0 = p1sp3_0 - buf[p2 + 1] + buf[p4 + 1];
    let t4_1 = p1sp3_1 + buf[p2] - buf[p4];

    buf[p1] = p1ap3_0 + buf[p2] + buf[p4];
    buf[p1 + 1] = p1ap3_1 + buf[p2 + 1] + buf[p4 + 1];

    let tw_r = tw[tw2];
    let tw_im = tw[tw2 + 1];
    let m0 = t2_0 * tw_r;
    let m1 = t2_1 * tw_im;
    let m2 = t2_1 * tw_r;
    let m3 = t2_0 * tw_im;
    buf[p2] = m0 + m1;
    buf[p2 + 1] = m2 - m3;

    let tw_r = tw[tw3];
    let tw_im = tw[tw3 + 1];
    let m0 = t3_0 * tw_r;
    let m1 = t3_1 * tw_im;
    let m2 = t3_1 * tw_r;
    let m3 = t3_0 * tw_im;
    buf[p3] = m0 + m1;
    buf[p3 + 1] = m2 - m3;

    let tw_r = tw[tw4];
    let tw_im = tw[tw4 + 1];
    let m0 = t4_0 * tw_r;
    let m1 = t4_1 * tw_im;
    let m2 = t4_1 * tw_r;
    let m3 = t4_0 * tw_im;
    buf[p4] = m0 + m1;
    buf[p4 + 1] = m2 - m3;

    arm_radix8_butterfly_f32(&mut buf[0..col_stride], l, tw, 4);
    arm_radix8_butterfly_f32(&mut buf[col_stride..2 * col_stride], l, tw, 4);
    arm_radix8_butterfly_f32(&mut buf[2 * col_stride..3 * col_stride], l, tw, 4);
    arm_radix8_butterfly_f32(&mut buf[3 * col_stride..4 * col_stride], l, tw, 4);
}

/// In-place `arm_cfft_f32` supporting lengths 128, 256, and 512.
///
/// `buf` holds `2 * fft_len` interleaved `[re, im]` floats.
pub fn arm_cfft_f32_inplace(buf: &mut [f32], ifft_flag: bool, bit_reverse_flag: bool) {
    assert!(buf.len() % 2 == 0, "complex buffer must have even length");
    let fft_len = buf.len() / 2;

    #[cfg(feature = "rattle")]
    if matches!(fft_len, 128 | 256 | 512) {
        use crate::rattle_bridge::{RattleMode, cfft_f32_base, cfft_f32_opt, current_mode};
        let (tw, br): (&[f32], &[u16]) = match fft_len {
            128 => (&TWIDDLE_COEF_128, &ARM_BITREV_INDEX_TABLE_128),
            256 => (&TWIDDLE_COEF_256, &ARM_BITREV_INDEX_TABLE_256),
            _ => (&TWIDDLE_COEF_512, &ARM_BITREV_INDEX_TABLE_512),
        };
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                cfft_f32_base(buf, tw, br, ifft_flag, bit_reverse_flag);
                return;
            }
            RattleMode::Opt => {
                cfft_f32_opt(buf, tw, br, ifft_flag, bit_reverse_flag);
                return;
            }
            RattleMode::Rust => {}
        }
    }

    if ifft_flag {
        for i in 0..fft_len {
            buf[2 * i + 1] = -buf[2 * i + 1];
        }
    }

    let bitrev_table: &[u16] = match fft_len {
        128 => {
            arm_cfft_radix8by2_f32(buf, fft_len, &TWIDDLE_COEF_128);
            &ARM_BITREV_INDEX_TABLE_128
        }
        256 => {
            arm_cfft_radix8by4_f32(buf, fft_len, &TWIDDLE_COEF_256);
            &ARM_BITREV_INDEX_TABLE_256
        }
        512 => {
            arm_radix8_butterfly_f32(buf, fft_len, &TWIDDLE_COEF_512, 1);
            &ARM_BITREV_INDEX_TABLE_512
        }
        _ => panic!("unsupported arm_cfft_f32 length: {fft_len}"),
    };

    if bit_reverse_flag {
        arm_bitreversal_32(buf, bitrev_table);
    }

    if ifft_flag {
        let inv_l = 1.0_f32 / (fft_len as f32);
        for i in 0..fft_len {
            buf[2 * i] *= inv_l;
            buf[2 * i + 1] = (-buf[2 * i + 1]) * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. arm_rfft_fast_f32 (N=256 and N=1024 forward + inverse)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stage_rfft_f32_avx2(p: &[f32], p_out: &mut [f32], tw: &[f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permute_ps, _mm256_permute2f128_ps,
        _mm256_set1_ps, _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_unpackhi_ps,
        _mm256_unpacklo_ps,
    };
    let cfft_len = p.len() / 2;
    let half = 0.5_f32;
    let vhalf = _mm256_set1_ps(0.5_f32);

    let x_ar0 = p[0];
    let x_ai0 = p[1];
    let t1a0 = x_ar0 + x_ar0;
    let t1b0 = x_ai0 + x_ai0;
    p_out[0] = half * (t1a0 + t1b0);
    p_out[1] = half * (t1a0 - t1b0);

    let p_ptr = p.as_ptr();
    let tw_ptr = tw.as_ptr();
    let out_ptr = p_out.as_mut_ptr();

    let mut k = 1usize;
    while k + 8 <= cfft_len {
        let pa = 2 * k;
        let pb_lo = 2 * (cfft_len - k - 7);
        unsafe {
            let a0 = _mm256_loadu_ps(p_ptr.add(pa));
            let a1 = _mm256_loadu_ps(p_ptr.add(pa + 8));
            let a_lo = _mm256_permute2f128_ps::<0x20>(a0, a1);
            let a_hi = _mm256_permute2f128_ps::<0x31>(a0, a1);
            let xar = _mm256_shuffle_ps::<0x88>(a_lo, a_hi);
            let xai = _mm256_shuffle_ps::<0xDD>(a_lo, a_hi);

            let b0 = _mm256_loadu_ps(p_ptr.add(pb_lo));
            let b1 = _mm256_loadu_ps(p_ptr.add(pb_lo + 8));
            let b_lo = _mm256_permute2f128_ps::<0x20>(b0, b1);
            let b_hi = _mm256_permute2f128_ps::<0x31>(b0, b1);
            let br_f = _mm256_shuffle_ps::<0x88>(b_lo, b_hi);
            let bi_f = _mm256_shuffle_ps::<0xDD>(b_lo, b_hi);
            let xbr = _mm256_permute2f128_ps::<0x01>(
                _mm256_permute_ps::<0x1B>(br_f),
                _mm256_permute_ps::<0x1B>(br_f),
            );
            let xbi = _mm256_permute2f128_ps::<0x01>(
                _mm256_permute_ps::<0x1B>(bi_f),
                _mm256_permute_ps::<0x1B>(bi_f),
            );

            let t0 = _mm256_loadu_ps(tw_ptr.add(pa));
            let t1 = _mm256_loadu_ps(tw_ptr.add(pa + 8));
            let t_lo = _mm256_permute2f128_ps::<0x20>(t0, t1);
            let t_hi = _mm256_permute2f128_ps::<0x31>(t0, t1);
            let twr = _mm256_shuffle_ps::<0x88>(t_lo, t_hi);
            let twi = _mm256_shuffle_ps::<0xDD>(t_lo, t_hi);

            let t1a = _mm256_sub_ps(xbr, xar);
            let t1b = _mm256_add_ps(xbi, xai);
            let p0 = _mm256_mul_ps(twr, t1a);
            let p1 = _mm256_mul_ps(twi, t1a);
            let p2 = _mm256_mul_ps(twr, t1b);
            let p3 = _mm256_mul_ps(twi, t1b);

            let outr = _mm256_mul_ps(
                vhalf,
                _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(xar, xbr), p0), p3),
            );
            let outi = _mm256_mul_ps(
                vhalf,
                _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(xai, xbi), p1), p2),
            );

            let il0 = _mm256_unpacklo_ps(outr, outi);
            let il1 = _mm256_unpackhi_ps(outr, outi);
            let o0 = _mm256_permute2f128_ps::<0x20>(il0, il1);
            let o1 = _mm256_permute2f128_ps::<0x31>(il0, il1);
            _mm256_storeu_ps(out_ptr.add(pa), o0);
            _mm256_storeu_ps(out_ptr.add(pa + 8), o1);
        }
        k += 8;
    }

    while k < cfft_len {
        let pa = 2 * k;
        let pb = 2 * (cfft_len - k);
        let x_ar = p[pa];
        let x_ai = p[pa + 1];
        let x_br = p[pb];
        let x_bi = p[pb + 1];
        let tw_r = tw[pa];
        let tw_i = tw[pa + 1];
        let t1a = x_br - x_ar;
        let t1b = x_bi + x_ai;
        let p0 = tw_r * t1a;
        let p1 = tw_i * t1a;
        let p2 = tw_r * t1b;
        let p3 = tw_i * t1b;
        p_out[pa] = half * (x_ar + x_br + p0 + p3);
        p_out[pa + 1] = half * (x_ai - x_bi + p1 - p2);
        k += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn merge_rfft_f32_avx2(p: &[f32], p_out: &mut [f32], tw: &[f32]) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_permute_ps, _mm256_permute2f128_ps,
        _mm256_set1_ps, _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm256_unpackhi_ps,
        _mm256_unpacklo_ps,
    };
    let cfft_len = p.len() / 2;
    let half = 0.5_f32;
    let vhalf = _mm256_set1_ps(0.5_f32);

    let x_ar0 = p[0];
    let x_ai0 = p[1];
    p_out[0] = half * (x_ar0 + x_ai0);
    p_out[1] = half * (x_ar0 - x_ai0);

    let p_ptr = p.as_ptr();
    let tw_ptr = tw.as_ptr();
    let out_ptr = p_out.as_mut_ptr();

    let mut k = 1usize;
    while k + 8 <= cfft_len {
        let pa = 2 * k;
        let pb_lo = 2 * (cfft_len - k - 7);
        unsafe {
            let a0 = _mm256_loadu_ps(p_ptr.add(pa));
            let a1 = _mm256_loadu_ps(p_ptr.add(pa + 8));
            let a_lo = _mm256_permute2f128_ps::<0x20>(a0, a1);
            let a_hi = _mm256_permute2f128_ps::<0x31>(a0, a1);
            let xar = _mm256_shuffle_ps::<0x88>(a_lo, a_hi);
            let xai = _mm256_shuffle_ps::<0xDD>(a_lo, a_hi);

            let b0 = _mm256_loadu_ps(p_ptr.add(pb_lo));
            let b1 = _mm256_loadu_ps(p_ptr.add(pb_lo + 8));
            let b_lo = _mm256_permute2f128_ps::<0x20>(b0, b1);
            let b_hi = _mm256_permute2f128_ps::<0x31>(b0, b1);
            let br_f = _mm256_shuffle_ps::<0x88>(b_lo, b_hi);
            let bi_f = _mm256_shuffle_ps::<0xDD>(b_lo, b_hi);
            let xbr = _mm256_permute2f128_ps::<0x01>(
                _mm256_permute_ps::<0x1B>(br_f),
                _mm256_permute_ps::<0x1B>(br_f),
            );
            let xbi = _mm256_permute2f128_ps::<0x01>(
                _mm256_permute_ps::<0x1B>(bi_f),
                _mm256_permute_ps::<0x1B>(bi_f),
            );

            let t0 = _mm256_loadu_ps(tw_ptr.add(pa));
            let t1 = _mm256_loadu_ps(tw_ptr.add(pa + 8));
            let t_lo = _mm256_permute2f128_ps::<0x20>(t0, t1);
            let t_hi = _mm256_permute2f128_ps::<0x31>(t0, t1);
            let twr = _mm256_shuffle_ps::<0x88>(t_lo, t_hi);
            let twi = _mm256_shuffle_ps::<0xDD>(t_lo, t_hi);

            let t1a = _mm256_sub_ps(xar, xbr);
            let t1b = _mm256_add_ps(xai, xbi);
            let r = _mm256_mul_ps(twr, t1a);
            let s = _mm256_mul_ps(twi, t1b);
            let t = _mm256_mul_ps(twi, t1a);
            let u = _mm256_mul_ps(twr, t1b);

            let outr = _mm256_mul_ps(
                vhalf,
                _mm256_sub_ps(_mm256_sub_ps(_mm256_add_ps(xar, xbr), r), s),
            );
            let outi = _mm256_mul_ps(
                vhalf,
                _mm256_sub_ps(_mm256_add_ps(_mm256_sub_ps(xai, xbi), t), u),
            );

            let il0 = _mm256_unpacklo_ps(outr, outi);
            let il1 = _mm256_unpackhi_ps(outr, outi);
            let o0 = _mm256_permute2f128_ps::<0x20>(il0, il1);
            let o1 = _mm256_permute2f128_ps::<0x31>(il0, il1);
            _mm256_storeu_ps(out_ptr.add(pa), o0);
            _mm256_storeu_ps(out_ptr.add(pa + 8), o1);
        }
        k += 8;
    }

    while k < cfft_len {
        let pa = 2 * k;
        let pb = 2 * (cfft_len - k);
        let x_ar = p[pa];
        let x_ai = p[pa + 1];
        let x_br = p[pb];
        let x_bi = p[pb + 1];
        let tw_r = tw[pa];
        let tw_i = tw[pa + 1];
        let t1a = x_ar - x_br;
        let t1b = x_ai + x_bi;
        let r = tw_r * t1a;
        let s = tw_i * t1b;
        let t = tw_i * t1a;
        let u = tw_r * t1b;
        p_out[pa] = half * (x_ar + x_br - r - s);
        p_out[pa + 1] = half * (x_ai - x_bi + t - u);
        k += 1;
    }
}

fn stage_rfft_f32(p: &[f32], p_out: &mut [f32], tw: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above; caller validates equal slice lengths.
        unsafe {
            stage_rfft_f32_avx2(p, p_out, tw);
        }
        return;
    }
    let cfft_len = p.len() / 2;
    let mut k = cfft_len - 1;
    let mut pa = 0usize;
    let mut pb = 0usize;
    let mut out = 0usize;
    let mut coeff = 0usize;

    let x_br = p[pb];
    let x_bi = p[pb + 1];
    let x_ar = p[pa];
    let x_ai = p[pa + 1];
    coeff += 2;

    let t1a = x_br + x_ar;
    let t1b = x_bi + x_ai;
    p_out[out] = 0.5_f32 * (t1a + t1b);
    p_out[out + 1] = 0.5_f32 * (t1a - t1b);
    out += 2;

    pb = 2 * k;
    pa += 2;

    while k > 0 {
        let x_bi = p[pb + 1];
        let x_br = p[pb];
        let x_ar = p[pa];
        let x_ai = p[pa + 1];

        let tw_r = tw[coeff];
        let tw_i = tw[coeff + 1];
        coeff += 2;

        let t1a = x_br - x_ar;
        let t1b = x_bi + x_ai;

        let p0 = tw_r * t1a;
        let p1 = tw_i * t1a;
        let p2 = tw_r * t1b;
        let p3 = tw_i * t1b;

        p_out[out] = 0.5_f32 * (x_ar + x_br + p0 + p3);
        p_out[out + 1] = 0.5_f32 * (x_ai - x_bi + p1 - p2);
        out += 2;

        pa += 2;
        pb = pb.wrapping_sub(2);
        k -= 1;
    }
}

fn merge_rfft_f32(p: &[f32], p_out: &mut [f32], tw: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above; caller validates equal slice lengths.
        unsafe {
            merge_rfft_f32_avx2(p, p_out, tw);
        }
        return;
    }
    let cfft_len = p.len() / 2;
    let mut k = cfft_len - 1;
    let mut pa = 0usize;
    let mut out = 0usize;
    let mut coeff = 2usize;

    let x_ar = p[pa];
    let x_ai = p[pa + 1];
    p_out[out] = 0.5_f32 * (x_ar + x_ai);
    p_out[out + 1] = 0.5_f32 * (x_ar - x_ai);
    out += 2;

    let mut pb = 2 * k;
    pa += 2;

    while k > 0 {
        let x_bi = p[pb + 1];
        let x_br = p[pb];
        let x_ar = p[pa];
        let x_ai = p[pa + 1];

        let tw_r = tw[coeff];
        let tw_i = tw[coeff + 1];
        coeff += 2;

        let t1a = x_ar - x_br;
        let t1b = x_ai + x_bi;

        let r = tw_r * t1a;
        let s = tw_i * t1b;
        let t = tw_i * t1a;
        let u = tw_r * t1b;

        p_out[out] = 0.5_f32 * (x_ar + x_br - r - s);
        p_out[out + 1] = 0.5_f32 * (x_ai - x_bi + t - u);
        out += 2;

        pa += 2;
        pb = pb.wrapping_sub(2);
        k -= 1;
    }
}

/// Slice-based `arm_rfft_fast_f32` supporting lengths 256 and 1024.
///
/// Mirrors CMSIS-DSP semantics: `work` may be modified in place during forward transforms.
pub fn arm_rfft_fast_f32_slice(work: &mut [f32], dst: &mut [f32], ifft_flag: bool) {
    let n = work.len();
    assert_eq!(dst.len(), n, "dst length must match work length");
    let rfft_tw: &[f32] = match n {
        256 => &TWIDDLE_COEF_RFFT_256,
        1024 => &TWIDDLE_COEF_RFFT_1024,
        _ => panic!("unsupported arm_rfft_fast_f32 length: {n}"),
    };

    #[cfg(feature = "rattle")]
    {
        use crate::rattle_bridge::{
            RattleMode, current_mode, rfft_fast_f32_base, rfft_fast_f32_opt,
        };
        let (cfft_tw, bitrev): (&[f32], &[u16]) = if n == 256 {
            (&TWIDDLE_COEF_128, &ARM_BITREV_INDEX_TABLE_128)
        } else {
            (&TWIDDLE_COEF_512, &ARM_BITREV_INDEX_TABLE_512)
        };
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                rfft_fast_f32_base(work, dst, cfft_tw, bitrev, rfft_tw, ifft_flag);
                return;
            }
            RattleMode::Opt => {
                rfft_fast_f32_opt(work, dst, cfft_tw, bitrev, rfft_tw, ifft_flag);
                return;
            }
            RattleMode::Rust => {}
        }
    }

    if ifft_flag {
        merge_rfft_f32(work, dst, rfft_tw);
        arm_cfft_f32_inplace(dst, true, true);
    } else {
        arm_cfft_f32_inplace(work, false, true);
        stage_rfft_f32(work, dst, rfft_tw);
    }
}

// ---------------------------------------------------------------------------
// 6. arm_cfft_q15 (N=256 forward, portable scalar Q1.15 -> Q9.7 scaling)
// ---------------------------------------------------------------------------

fn arm_radix4_butterfly_q15(
    p_src: &mut [i16],
    fft_len: usize,
    p_coef: &[i16],
    mut twid_coef_modifier: usize,
) {
    let mut n2 = fft_len >> 2;
    let mut ic = 0usize;
    let mut i0 = 0usize;
    let mut j = n2;

    // First stage: input downscaled by 4 (>> 2)
    while j > 0 {
        let i1 = i0 + n2;
        let i2 = i1 + n2;
        let i3 = i2 + n2;

        let t0 = p_src[i0 * 2] >> 2;
        let t1 = p_src[i0 * 2 + 1] >> 2;
        let s0 = p_src[i2 * 2] >> 2;
        let s1 = p_src[i2 * 2 + 1] >> 2;

        let r0 = ssat16_i32(t0 as i32 + s0 as i32);
        let r1 = ssat16_i32(t1 as i32 + s1 as i32);
        let s0 = ssat16_i32(t0 as i32 - s0 as i32);
        let s1 = ssat16_i32(t1 as i32 - s1 as i32);

        let t0 = p_src[i1 * 2] >> 2;
        let t1 = p_src[i1 * 2 + 1] >> 2;
        let u0 = p_src[i3 * 2] >> 2;
        let u1 = p_src[i3 * 2 + 1] >> 2;

        let t0 = ssat16_i32(t0 as i32 + u0 as i32);
        let t1 = ssat16_i32(t1 as i32 + u1 as i32);

        p_src[i0 * 2] = (r0 >> 1) + (t0 >> 1);
        p_src[i0 * 2 + 1] = (r1 >> 1) + (t1 >> 1);

        let r0 = ssat16_i32(r0 as i32 - t0 as i32);
        let r1 = ssat16_i32(r1 as i32 - t1 as i32);

        let co2 = p_coef[4 * ic] as i32;
        let si2 = p_coef[4 * ic + 1] as i32;
        let out1 = ((co2 * r0 as i32 + si2 * r1 as i32) >> 16) as i16;
        let out2 = ((-si2 * r0 as i32 + co2 * r1 as i32) >> 16) as i16;

        let t0 = p_src[i1 * 2] >> 2;
        let t1 = p_src[i1 * 2 + 1] >> 2;

        p_src[i1 * 2] = out1;
        p_src[i1 * 2 + 1] = out2;

        let u0 = p_src[i3 * 2] >> 2;
        let u1 = p_src[i3 * 2 + 1] >> 2;
        let t0 = ssat16_i32(t0 as i32 - u0 as i32);
        let t1 = ssat16_i32(t1 as i32 - u1 as i32);

        let r0 = ssat16_i32(s0 as i32 - t1 as i32);
        let r1 = ssat16_i32(s1 as i32 + t0 as i32);
        let s0 = ssat16_i32(s0 as i32 + t1 as i32);
        let s1 = ssat16_i32(s1 as i32 - t0 as i32);

        let co1 = p_coef[2 * ic] as i32;
        let si1 = p_coef[2 * ic + 1] as i32;
        let out1 = ((si1 * s1 as i32 + co1 * s0 as i32) >> 16) as i16;
        let out2 = ((-si1 * s0 as i32 + co1 * s1 as i32) >> 16) as i16;
        p_src[i2 * 2] = out1;
        p_src[i2 * 2 + 1] = out2;

        let co3 = p_coef[6 * ic] as i32;
        let si3 = p_coef[6 * ic + 1] as i32;
        let out1 = ((si3 * r1 as i32 + co3 * r0 as i32) >> 16) as i16;
        let out2 = ((-si3 * r0 as i32 + co3 * r1 as i32) >> 16) as i16;
        p_src[i3 * 2] = out1;
        p_src[i3 * 2 + 1] = out2;

        ic += twid_coef_modifier;
        i0 += 1;
        j -= 1;
    }

    // Middle stages
    twid_coef_modifier <<= 2;
    let mut k = fft_len / 4;
    while k > 4 {
        let n1 = n2;
        n2 >>= 2;
        ic = 0;

        for j in 0..n2 {
            let co1 = p_coef[2 * ic] as i32;
            let si1 = p_coef[2 * ic + 1] as i32;
            let co2 = p_coef[4 * ic] as i32;
            let si2 = p_coef[4 * ic + 1] as i32;
            let co3 = p_coef[6 * ic] as i32;
            let si3 = p_coef[6 * ic + 1] as i32;
            ic += twid_coef_modifier;

            let mut i0 = j;
            while i0 < fft_len {
                let i1 = i0 + n2;
                let i2 = i1 + n2;
                let i3 = i2 + n2;

                let t0 = p_src[i0 * 2];
                let t1 = p_src[i0 * 2 + 1];
                let s0 = p_src[i2 * 2];
                let s1 = p_src[i2 * 2 + 1];

                let r0 = ssat16_i32(t0 as i32 + s0 as i32);
                let r1 = ssat16_i32(t1 as i32 + s1 as i32);
                let s0 = ssat16_i32(t0 as i32 - s0 as i32);
                let s1 = ssat16_i32(t1 as i32 - s1 as i32);

                let t0 = p_src[i1 * 2];
                let t1 = p_src[i1 * 2 + 1];
                let u0 = p_src[i3 * 2];
                let u1 = p_src[i3 * 2 + 1];

                let t0 = ssat16_i32(t0 as i32 + u0 as i32);
                let t1 = ssat16_i32(t1 as i32 + u1 as i32);

                p_src[i0 * 2] = ((r0 >> 1) + (t0 >> 1)) >> 1;
                p_src[i0 * 2 + 1] = ((r1 >> 1) + (t1 >> 1)) >> 1;

                let r0 = (r0 >> 1) - (t0 >> 1);
                let r1 = (r1 >> 1) - (t1 >> 1);
                let out1 = ((co2 * r0 as i32 + si2 * r1 as i32) >> 16) as i16;
                let out2 = ((-si2 * r0 as i32 + co2 * r1 as i32) >> 16) as i16;

                let t0 = p_src[i1 * 2];
                let t1 = p_src[i1 * 2 + 1];
                p_src[i1 * 2] = out1;
                p_src[i1 * 2 + 1] = out2;

                let u0 = p_src[i3 * 2];
                let u1 = p_src[i3 * 2 + 1];
                let t0 = ssat16_i32(t0 as i32 - u0 as i32);
                let t1 = ssat16_i32(t1 as i32 - u1 as i32);

                let r0 = (s0 >> 1) - (t1 >> 1);
                let r1 = (s1 >> 1) + (t0 >> 1);
                let s0 = (s0 >> 1) + (t1 >> 1);
                let s1 = (s1 >> 1) - (t0 >> 1);

                let out1 = ((co1 * s0 as i32 + si1 * s1 as i32) >> 16) as i16;
                let out2 = ((-si1 * s0 as i32 + co1 * s1 as i32) >> 16) as i16;
                p_src[i2 * 2] = out1;
                p_src[i2 * 2 + 1] = out2;

                let out1 = ((si3 * r1 as i32 + co3 * r0 as i32) >> 16) as i16;
                let out2 = ((-si3 * r0 as i32 + co3 * r1 as i32) >> 16) as i16;
                p_src[i3 * 2] = out1;
                p_src[i3 * 2 + 1] = out2;

                i0 += n1;
            }
        }

        twid_coef_modifier <<= 2;
        k >>= 2;
    }

    // Last stage
    let n1 = n2;
    n2 >>= 2;
    let mut i0 = 0usize;
    while i0 <= (fft_len - n1) {
        let i1 = i0 + n2;
        let i2 = i1 + n2;
        let i3 = i2 + n2;

        let t0 = p_src[i0 * 2];
        let t1 = p_src[i0 * 2 + 1];
        let s0 = p_src[i2 * 2];
        let s1 = p_src[i2 * 2 + 1];

        let r0 = ssat16_i32(t0 as i32 + s0 as i32);
        let r1 = ssat16_i32(t1 as i32 + s1 as i32);
        let s0 = ssat16_i32(t0 as i32 - s0 as i32);
        let s1 = ssat16_i32(t1 as i32 - s1 as i32);

        let t0 = p_src[i1 * 2];
        let t1 = p_src[i1 * 2 + 1];
        let u0 = p_src[i3 * 2];
        let u1 = p_src[i3 * 2 + 1];

        let t0 = ssat16_i32(t0 as i32 + u0 as i32);
        let t1 = ssat16_i32(t1 as i32 + u1 as i32);

        p_src[i0 * 2] = (r0 >> 1) + (t0 >> 1);
        p_src[i0 * 2 + 1] = (r1 >> 1) + (t1 >> 1);

        let r0 = (r0 >> 1) - (t0 >> 1);
        let r1 = (r1 >> 1) - (t1 >> 1);

        let t0 = p_src[i1 * 2];
        let t1 = p_src[i1 * 2 + 1];
        p_src[i1 * 2] = r0;
        p_src[i1 * 2 + 1] = r1;

        let u0 = p_src[i3 * 2];
        let u1 = p_src[i3 * 2 + 1];
        let t0 = ssat16_i32(t0 as i32 - u0 as i32);
        let t1 = ssat16_i32(t1 as i32 - u1 as i32);

        p_src[i2 * 2] = (s0 >> 1) + (t1 >> 1);
        p_src[i2 * 2 + 1] = (s1 >> 1) - (t0 >> 1);
        p_src[i3 * 2] = (s0 >> 1) - (t1 >> 1);
        p_src[i3 * 2 + 1] = (s1 >> 1) + (t0 >> 1);

        i0 += n1;
    }
}

/// In-place forward `arm_cfft_q15` for N=256 (Q1.15 input -> Q9.7 output).
pub fn arm_cfft_q15_inplace(buf: &mut [i16], ifft_flag: bool, bit_reverse_flag: bool) {
    assert_eq!(buf.len(), 512, "only N=256 (512 i16) cfft_q15 is supported");
    assert!(!ifft_flag, "only forward cfft_q15 is frozen in the oracle");
    arm_radix4_butterfly_q15(buf, 256, &TWIDDLE_COEF_256_Q15, 1);
    if bit_reverse_flag {
        arm_bitreversal_16(buf, &ARM_BITREV_INDEX_TABLE_FIXED_256);
    }
}

// ---------------------------------------------------------------------------
// 7. ControllerFunctions: PID + Clarke / Park / InvPark / InvClarke
// ---------------------------------------------------------------------------

/// `arm_pid_instance_f32` matching `arm_pid_init_f32.c` and `controller_functions.h`.
#[derive(Debug, Clone, Copy)]
pub struct PidF32 {
    pub kp: f32,
    pub ki: f32,
    pub kd: f32,
    pub a0: f32,
    pub a1: f32,
    pub a2: f32,
    pub state: [f32; 3],
}

impl PidF32 {
    pub fn new(kp: f32, ki: f32, kd: f32) -> Self {
        let a0 = kp + ki + kd;
        let a1 = (-kp) - (2.0_f32 * kd);
        let a2 = kd;
        Self {
            kp,
            ki,
            kd,
            a0,
            a1,
            a2,
            state: [0.0; 3],
        }
    }

    pub fn reset(&mut self) {
        self.state = [0.0; 3];
    }

    #[inline]
    pub fn step(&mut self, input: f32) -> f32 {
        let out = (self.a0 * input)
            + (self.a1 * self.state[0])
            + (self.a2 * self.state[1])
            + self.state[2];
        self.state[1] = self.state[0];
        self.state[0] = input;
        self.state[2] = out;
        out
    }

    pub fn process_block(&mut self, src: &[f32], dst: &mut [f32]) {
        assert_eq!(dst.len(), src.len(), "dst length must match src length");
        for (&x, y) in src.iter().zip(dst.iter_mut()) {
            *y = self.step(x);
        }
    }
}

#[inline]
pub fn arm_clarke_f32(ia: f32, ib: f32) -> (f32, f32) {
    (ia, 0.577_350_269_19_f32 * ia + 1.154_700_538_38_f32 * ib)
}

#[inline]
pub fn arm_park_f32(ialpha: f32, ibeta: f32, sin_val: f32, cos_val: f32) -> (f32, f32) {
    let id = ialpha * cos_val + ibeta * sin_val;
    let iq = -ialpha * sin_val + ibeta * cos_val;
    (id, iq)
}

#[inline]
pub fn arm_inv_park_f32(id: f32, iq: f32, sin_val: f32, cos_val: f32) -> (f32, f32) {
    let ialpha = id * cos_val - iq * sin_val;
    let ibeta = id * sin_val + iq * cos_val;
    (ialpha, ibeta)
}

#[inline]
pub fn arm_inv_clarke_f32(ialpha: f32, ibeta: f32) -> (f32, f32) {
    (ialpha, -0.5_f32 * ialpha + 0.866_025_403_9_f32 * ibeta)
}

pub fn arm_clarke_f32_slice(ia: &[f32], ib: &[f32], ialpha: &mut [f32], ibeta: &mut [f32]) {
    let n = ia.len();
    assert_eq!(ib.len(), n);
    assert_eq!(ialpha.len(), n);
    assert_eq!(ibeta.len(), n);
    for i in 0..n {
        let (a, b) = arm_clarke_f32(ia[i], ib[i]);
        ialpha[i] = a;
        ibeta[i] = b;
    }
}

pub fn arm_park_f32_slice(
    ialpha: &[f32],
    ibeta: &[f32],
    sin_val: &[f32],
    cos_val: &[f32],
    id: &mut [f32],
    iq: &mut [f32],
) {
    let n = ialpha.len();
    assert_eq!(ibeta.len(), n);
    assert_eq!(sin_val.len(), n);
    assert_eq!(cos_val.len(), n);
    assert_eq!(id.len(), n);
    assert_eq!(iq.len(), n);
    for i in 0..n {
        let (d, q) = arm_park_f32(ialpha[i], ibeta[i], sin_val[i], cos_val[i]);
        id[i] = d;
        iq[i] = q;
    }
}

pub fn arm_inv_park_f32_slice(
    id: &[f32],
    iq: &[f32],
    sin_val: &[f32],
    cos_val: &[f32],
    ialpha: &mut [f32],
    ibeta: &mut [f32],
) {
    let n = id.len();
    assert_eq!(iq.len(), n);
    assert_eq!(sin_val.len(), n);
    assert_eq!(cos_val.len(), n);
    assert_eq!(ialpha.len(), n);
    assert_eq!(ibeta.len(), n);
    for i in 0..n {
        let (a, b) = arm_inv_park_f32(id[i], iq[i], sin_val[i], cos_val[i]);
        ialpha[i] = a;
        ibeta[i] = b;
    }
}

pub fn arm_inv_clarke_f32_slice(ialpha: &[f32], ibeta: &[f32], ia: &mut [f32], ib: &mut [f32]) {
    let n = ialpha.len();
    assert_eq!(ibeta.len(), n);
    assert_eq!(ia.len(), n);
    assert_eq!(ib.len(), n);
    for i in 0..n {
        let (a, b) = arm_inv_clarke_f32(ialpha[i], ibeta[i]);
        ia[i] = a;
        ib[i] = b;
    }
}

// ---------------------------------------------------------------------------
// 8. arm_lms_norm_f32 (portable scalar, ARM_MATH_LOOPUNROLL=ON)
// ---------------------------------------------------------------------------

/// Stateful wrapper for `arm_lms_norm_f32`.
pub struct LmsNormF32<'a> {
    pub num_taps: usize,
    pub mu: f32,
    pub energy: f32,
    pub x0: f32,
    pub coeffs: &'a mut [f32],
    pub state: &'a mut [f32],
}

impl<'a> LmsNormF32<'a> {
    pub fn new(
        num_taps: usize,
        mu: f32,
        coeffs: &'a mut [f32],
        state: &'a mut [f32],
        block_size: usize,
    ) -> Self {
        assert!(num_taps > 0, "num_taps must be > 0");
        assert!(coeffs.len() >= num_taps, "coeffs buffer too short");
        assert!(
            state.len() >= num_taps + block_size - 1,
            "state buffer too short"
        );
        state[..num_taps + block_size - 1].fill(0.0);
        Self {
            num_taps,
            mu,
            energy: 0.0,
            x0: 0.0,
            coeffs,
            state,
        }
    }

    pub fn process(&mut self, src: &[f32], ref_sig: &[f32], out: &mut [f32], err: &mut [f32]) {
        arm_lms_norm_f32_slice(
            self.num_taps,
            self.mu,
            self.coeffs,
            self.state,
            &mut self.energy,
            &mut self.x0,
            src,
            ref_sig,
            out,
            err,
        );
    }
}

/// Slice-based `arm_lms_norm_f32` matching portable scalar `ARM_MATH_LOOPUNROLL=ON`.
#[allow(clippy::too_many_arguments)]
pub fn arm_lms_norm_f32_slice(
    num_taps: usize,
    mu: f32,
    coeffs: &mut [f32],
    state: &mut [f32],
    energy_state: &mut f32,
    x0_state: &mut f32,
    src: &[f32],
    ref_sig: &[f32],
    out: &mut [f32],
    err: &mut [f32],
) {
    let block_size = src.len();
    assert_eq!(ref_sig.len(), block_size);
    assert_eq!(out.len(), block_size);
    assert_eq!(err.len(), block_size);
    assert!(num_taps > 0);
    assert!(coeffs.len() >= num_taps);
    assert!(state.len() >= num_taps + block_size - 1);

    #[cfg(feature = "rattle")]
    if num_taps + block_size <= 1_073_741_824 {
        use crate::rattle_bridge::{RattleMode, current_mode, lms_norm_f32_base, lms_norm_f32_opt};
        match current_mode() {
            RattleMode::Base | RattleMode::All => {
                lms_norm_f32_base(
                    num_taps,
                    mu,
                    coeffs,
                    state,
                    energy_state,
                    x0_state,
                    src,
                    ref_sig,
                    out,
                    err,
                );
                return;
            }
            RattleMode::Opt => {
                lms_norm_f32_opt(
                    num_taps,
                    mu,
                    coeffs,
                    state,
                    energy_state,
                    x0_state,
                    src,
                    ref_sig,
                    out,
                    err,
                );
                return;
            }
            RattleMode::Rust => {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && num_taps == 32 {
        // SAFETY: AVX2 support verified above; all slice lengths checked by asserts above.
        unsafe {
            arm_lms_norm_f32_32_avx2(
                mu,
                coeffs,
                state,
                energy_state,
                x0_state,
                src,
                ref_sig,
                out,
                err,
            );
        }
        return;
    }

    const EPS: f32 = 0.000_000_119_209_289_f32;
    let keep = num_taps - 1;
    state[keep..keep + block_size].copy_from_slice(src);
    let mut energy = *energy_state;
    let mut x0 = *x0_state;

    for n in 0..block_size {
        let inp = src[n];
        energy -= x0 * x0;
        energy += inp * inp;

        let mut acc = 0.0_f32;
        let win = &state[n..n + num_taps];
        for (t, &c) in coeffs[..num_taps].iter().enumerate() {
            acc += win[t] * c;
        }

        out[n] = acc;
        let e = ref_sig[n] - acc;
        err[n] = e;

        let w = (e * mu) / (energy + EPS);
        for (c, &s) in coeffs[..num_taps].iter_mut().zip(win.iter()) {
            *c += w * s;
        }

        x0 = state[n];
    }

    *energy_state = energy;
    *x0_state = x0;
    state.copy_within(block_size..block_size + keep, 0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn arm_lms_norm_f32_32_avx2(
    mu: f32,
    coeffs: &mut [f32],
    state: &mut [f32],
    energy_state: &mut f32,
    x0_state: &mut f32,
    src: &[f32],
    ref_sig: &[f32],
    out: &mut [f32],
    err: &mut [f32],
) {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    #[inline(always)]
    unsafe fn hsum_ordered(mut acc: f32, v: __m256) -> f32 {
        let mut buf = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), v) };
        acc += buf[0];
        acc += buf[1];
        acc += buf[2];
        acc += buf[3];
        acc += buf[4];
        acc += buf[5];
        acc += buf[6];
        acc + buf[7]
    }

    const EPS: f32 = 0.000_000_119_209_289_f32;
    let block_size = src.len();
    state[31..31 + block_size].copy_from_slice(src);

    let mut energy = *energy_state;
    let mut x0 = *x0_state;
    let c_ptr = coeffs.as_mut_ptr();
    let s_ptr = state.as_ptr();

    let mut c0 = unsafe { _mm256_loadu_ps(c_ptr) };
    let mut c1 = unsafe { _mm256_loadu_ps(c_ptr.add(8)) };
    let mut c2 = unsafe { _mm256_loadu_ps(c_ptr.add(16)) };
    let mut c3 = unsafe { _mm256_loadu_ps(c_ptr.add(24)) };

    for n in 0..block_size {
        let inp = src[n];
        energy -= x0 * x0;
        energy += inp * inp;

        let sp = unsafe { s_ptr.add(n) };
        let mut acc = unsafe { hsum_ordered(0.0_f32, _mm256_mul_ps(_mm256_loadu_ps(sp), c0)) };
        acc = unsafe { hsum_ordered(acc, _mm256_mul_ps(_mm256_loadu_ps(sp.add(8)), c1)) };
        acc = unsafe { hsum_ordered(acc, _mm256_mul_ps(_mm256_loadu_ps(sp.add(16)), c2)) };
        acc = unsafe { hsum_ordered(acc, _mm256_mul_ps(_mm256_loadu_ps(sp.add(24)), c3)) };

        out[n] = acc;
        let e = ref_sig[n] - acc;
        err[n] = e;

        let vw = _mm256_set1_ps((e * mu) / (energy + EPS));
        c0 = _mm256_add_ps(c0, _mm256_mul_ps(vw, unsafe { _mm256_loadu_ps(sp) }));
        c1 = _mm256_add_ps(c1, _mm256_mul_ps(vw, unsafe { _mm256_loadu_ps(sp.add(8)) }));
        c2 = _mm256_add_ps(
            c2,
            _mm256_mul_ps(vw, unsafe { _mm256_loadu_ps(sp.add(16)) }),
        );
        c3 = _mm256_add_ps(
            c3,
            _mm256_mul_ps(vw, unsafe { _mm256_loadu_ps(sp.add(24)) }),
        );

        x0 = state[n];
    }

    unsafe {
        _mm256_storeu_ps(c_ptr, c0);
        _mm256_storeu_ps(c_ptr.add(8), c1);
        _mm256_storeu_ps(c_ptr.add(16), c2);
        _mm256_storeu_ps(c_ptr.add(24), c3);
    }
    *energy_state = energy;
    *x0_state = x0;
    state.copy_within(block_size..block_size + 31, 0);
}
