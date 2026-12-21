//! Optional FFI bridge to the proved Rattle `cmsis_dsp` kernels.
//!
//! Runtime selection via `CMSIS_DSP_RATTLE`:
//! - `rust` (default): pure-Rust implementation
//! - `base` / `all`: proved baseline Rattle kernels (`cmsis_dsp_base`)
//! - `opt`: proved AVX2 SIMD Rattle kernels (`cmsis_dsp_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
    All,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("CMSIS_DSP_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") => RattleMode::Opt,
            Some("all") => RattleMode::All,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn cmsis_dsp_rattle_fir_f32_base(
        coeffs_ptr: *const f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_fir_q15_base(
        coeffs_ptr: *const i16,
        coeffs_len: usize,
        state_ptr: *mut i16,
        state_len: usize,
        src_ptr: *const i16,
        src_len: usize,
        dst_ptr: *mut i16,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_biquad_df2t_f32_base(
        num_stages: usize,
        coeffs_ptr: *const f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_lms_norm_f32_base(
        num_taps: usize,
        mu: f32,
        coeffs_ptr: *mut f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        energy_x0_ptr: *mut f32,
        energy_x0_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        ref_sig_ptr: *const f32,
        ref_sig_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        err_ptr: *mut f32,
        err_len: usize,
    );
    fn cmsis_dsp_rattle_cfft_f32_base(
        buf_ptr: *mut f32,
        buf_len: usize,
        tw_ptr: *const f32,
        tw_len: usize,
        bitrev_ptr: *const u16,
        bitrev_len: usize,
        ifft_flag: bool,
        bit_reverse_flag: bool,
    );
    fn cmsis_dsp_rattle_rfft_fast_f32_base(
        work_ptr: *mut f32,
        work_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
        cfft_tw_ptr: *const f32,
        cfft_tw_len: usize,
        bitrev_ptr: *const u16,
        bitrev_len: usize,
        rfft_tw_ptr: *const f32,
        rfft_tw_len: usize,
        ifft_flag: bool,
    );

    fn cmsis_dsp_rattle_fir_f32_opt(
        coeffs_ptr: *const f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_fir_q15_opt(
        coeffs_ptr: *const i16,
        coeffs_len: usize,
        state_ptr: *mut i16,
        state_len: usize,
        src_ptr: *const i16,
        src_len: usize,
        dst_ptr: *mut i16,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_biquad_df2t_f32_opt(
        num_stages: usize,
        coeffs_ptr: *const f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
    );
    fn cmsis_dsp_rattle_lms_norm_f32_opt(
        num_taps: usize,
        mu: f32,
        coeffs_ptr: *mut f32,
        coeffs_len: usize,
        state_ptr: *mut f32,
        state_len: usize,
        energy_x0_ptr: *mut f32,
        energy_x0_len: usize,
        src_ptr: *const f32,
        src_len: usize,
        ref_sig_ptr: *const f32,
        ref_sig_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        err_ptr: *mut f32,
        err_len: usize,
    );
    fn cmsis_dsp_rattle_cfft_f32_opt(
        buf_ptr: *mut f32,
        buf_len: usize,
        tw_ptr: *const f32,
        tw_len: usize,
        bitrev_ptr: *const u16,
        bitrev_len: usize,
        ifft_flag: bool,
        bit_reverse_flag: bool,
    );
    fn cmsis_dsp_rattle_rfft_fast_f32_opt(
        work_ptr: *mut f32,
        work_len: usize,
        dst_ptr: *mut f32,
        dst_len: usize,
        cfft_tw_ptr: *const f32,
        cfft_tw_len: usize,
        bitrev_ptr: *const u16,
        bitrev_len: usize,
        rfft_tw_ptr: *const f32,
        rfft_tw_len: usize,
        ifft_flag: bool,
    );
}

#[inline]
pub fn fir_f32_base(coeffs: &[f32], state: &mut [f32], src: &[f32], dst: &mut [f32]) {
    unsafe {
        cmsis_dsp_rattle_fir_f32_base(
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[inline]
pub fn fir_f32_opt(coeffs: &[f32], state: &mut [f32], src: &[f32], dst: &mut [f32]) {
    unsafe {
        cmsis_dsp_rattle_fir_f32_opt(
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[inline]
pub fn fir_q15_base(coeffs: &[i16], state: &mut [i16], src: &[i16], dst: &mut [i16]) {
    unsafe {
        cmsis_dsp_rattle_fir_q15_base(
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[inline]
pub fn fir_q15_opt(coeffs: &[i16], state: &mut [i16], src: &[i16], dst: &mut [i16]) {
    unsafe {
        cmsis_dsp_rattle_fir_q15_opt(
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[inline]
pub fn biquad_df2t_f32_base(
    num_stages: usize,
    coeffs: &[f32],
    state: &mut [f32],
    src: &[f32],
    dst: &mut [f32],
) {
    unsafe {
        cmsis_dsp_rattle_biquad_df2t_f32_base(
            num_stages,
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[inline]
pub fn biquad_df2t_f32_opt(
    num_stages: usize,
    coeffs: &[f32],
    state: &mut [f32],
    src: &[f32],
    dst: &mut [f32],
) {
    unsafe {
        cmsis_dsp_rattle_biquad_df2t_f32_opt(
            num_stages,
            coeffs.as_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            src.as_ptr(),
            src.len(),
            dst.as_mut_ptr(),
            dst.len(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn lms_norm_f32_base(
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
    let mut ex = [*energy_state, *x0_state];
    unsafe {
        cmsis_dsp_rattle_lms_norm_f32_base(
            num_taps,
            mu,
            coeffs.as_mut_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            ex.as_mut_ptr(),
            ex.len(),
            src.as_ptr(),
            src.len(),
            ref_sig.as_ptr(),
            ref_sig.len(),
            out.as_mut_ptr(),
            out.len(),
            err.as_mut_ptr(),
            err.len(),
        );
    }
    *energy_state = ex[0];
    *x0_state = ex[1];
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn lms_norm_f32_opt(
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
    let mut ex = [*energy_state, *x0_state];
    unsafe {
        cmsis_dsp_rattle_lms_norm_f32_opt(
            num_taps,
            mu,
            coeffs.as_mut_ptr(),
            coeffs.len(),
            state.as_mut_ptr(),
            state.len(),
            ex.as_mut_ptr(),
            ex.len(),
            src.as_ptr(),
            src.len(),
            ref_sig.as_ptr(),
            ref_sig.len(),
            out.as_mut_ptr(),
            out.len(),
            err.as_mut_ptr(),
            err.len(),
        );
    }
    *energy_state = ex[0];
    *x0_state = ex[1];
}

#[inline]
pub fn cfft_f32_base(
    buf: &mut [f32],
    tw: &[f32],
    bitrev: &[u16],
    ifft_flag: bool,
    bit_reverse_flag: bool,
) {
    unsafe {
        cmsis_dsp_rattle_cfft_f32_base(
            buf.as_mut_ptr(),
            buf.len(),
            tw.as_ptr(),
            tw.len(),
            bitrev.as_ptr(),
            bitrev.len(),
            ifft_flag,
            bit_reverse_flag,
        );
    }
}

#[inline]
pub fn cfft_f32_opt(
    buf: &mut [f32],
    tw: &[f32],
    bitrev: &[u16],
    ifft_flag: bool,
    bit_reverse_flag: bool,
) {
    unsafe {
        cmsis_dsp_rattle_cfft_f32_opt(
            buf.as_mut_ptr(),
            buf.len(),
            tw.as_ptr(),
            tw.len(),
            bitrev.as_ptr(),
            bitrev.len(),
            ifft_flag,
            bit_reverse_flag,
        );
    }
}

#[inline]
pub fn rfft_fast_f32_base(
    work: &mut [f32],
    dst: &mut [f32],
    cfft_tw: &[f32],
    bitrev: &[u16],
    rfft_tw: &[f32],
    ifft_flag: bool,
) {
    unsafe {
        cmsis_dsp_rattle_rfft_fast_f32_base(
            work.as_mut_ptr(),
            work.len(),
            dst.as_mut_ptr(),
            dst.len(),
            cfft_tw.as_ptr(),
            cfft_tw.len(),
            bitrev.as_ptr(),
            bitrev.len(),
            rfft_tw.as_ptr(),
            rfft_tw.len(),
            ifft_flag,
        );
    }
}

#[inline]
pub fn rfft_fast_f32_opt(
    work: &mut [f32],
    dst: &mut [f32],
    cfft_tw: &[f32],
    bitrev: &[u16],
    rfft_tw: &[f32],
    ifft_flag: bool,
) {
    unsafe {
        cmsis_dsp_rattle_rfft_fast_f32_opt(
            work.as_mut_ptr(),
            work.len(),
            dst.as_mut_ptr(),
            dst.len(),
            cfft_tw.as_ptr(),
            cfft_tw.len(),
            bitrev.as_ptr(),
            bitrev.len(),
            rfft_tw.as_ptr(),
            rfft_tw.len(),
            ifft_flag,
        );
    }
}
