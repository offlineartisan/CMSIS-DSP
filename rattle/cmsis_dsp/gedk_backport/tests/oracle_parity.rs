//! Exact parity suite covering all 30 frozen CMSIS-DSP v1.18.0 golden files.

use std::fs;
use std::path::PathBuf;

use cmsis_dsp_gedk::dsp::{
    BiquadCascadeDf2TF32, FirF32, FirQ15, LmsNormF32, PidF32, arm_cfft_f32_inplace,
    arm_cfft_q15_inplace, arm_clarke_f32_slice, arm_inv_clarke_f32_slice, arm_inv_park_f32_slice,
    arm_park_f32_slice, arm_rfft_fast_f32_slice,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    assert_eq!(bytes.len() % 4, 0, "{rel} byte length not multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i16(rel: &str) -> Vec<i16> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    assert_eq!(bytes.len() % 2, 0, "{rel} byte length not multiple of 2");
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn assert_f32_parity(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut max_ulp = 0u64;
    let mut first_diff = None;

    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() {
            nan_count += 1;
        }
        if a.is_infinite() {
            inf_count += 1;
        }
        let ab = a.to_bits();
        let eb = e.to_bits();
        if ab != eb {
            let ulp = if (ab as i32 ^ eb as i32) >= 0 {
                ab.abs_diff(eb) as u64
            } else {
                // Handle -0.0 vs +0.0 cleanly (still flag if non-zero!)
                if a == 0.0 && e == 0.0 {
                    0
                } else {
                    (ab as i32 as i64).abs_diff(eb as i32 as i64)
                }
            };
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if first_diff.is_none() && ulp > 0 {
                first_diff = Some((i, a, e, ulp));
            } else if first_diff.is_none() {
                first_diff = Some((i, a, e, 0));
            }
        }
    }

    println!(
        "PARITY {name:<32} n={:<6} max_ulp={max_ulp:<4} nan={nan_count} inf={inf_count}",
        actual.len()
    );
    assert_eq!(nan_count, 0, "{name}: found {nan_count} NaN");
    assert_eq!(inf_count, 0, "{name}: found {inf_count} Inf");
    assert!(
        max_ulp == 0 && first_diff.is_none(),
        "{name}: bit mismatch max_ulp={max_ulp} first={first_diff:?}"
    );
}

fn assert_q15_parity(name: &str, actual: &[i16], expected: &[i16]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length mismatch");
    let mut max_lsb = 0i32;
    let mut first_diff = None;

    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a as i32 - e as i32).abs();
        if diff > max_lsb {
            max_lsb = diff;
        }
        if diff != 0 && first_diff.is_none() {
            first_diff = Some((i, a, e, diff));
        }
    }

    println!(
        "PARITY {name:<32} n={:<6} max_lsb={max_lsb:<4}",
        actual.len()
    );
    assert_eq!(
        max_lsb, 0,
        "{name}: Q15 mismatch max_lsb={max_lsb} first={first_diff:?}"
    );
}

#[test]
fn parity_fir_f32() {
    let coeffs = read_f32("inputs/fir_coeffs_f32.bin");
    for (case_name, inp, gold) in [
        (
            "fir_f32_signal_4096",
            "inputs/fir_signal_4096_f32.bin",
            "golden/fir_f32_signal_4096.bin",
        ),
        (
            "fir_f32_impulse_256",
            "inputs/fir_impulse_256_f32.bin",
            "golden/fir_f32_impulse_256.bin",
        ),
        (
            "fir_f32_silence_256",
            "inputs/fir_silence_256_f32.bin",
            "golden/fir_f32_silence_256.bin",
        ),
    ] {
        let src = read_f32(inp);
        let expected = read_f32(gold);
        let mut state = vec![0.0_f32; coeffs.len() + src.len() - 1];
        let mut out = vec![0.0_f32; src.len()];
        let mut fir = FirF32::new(&coeffs, &mut state, src.len());
        fir.process(&src, &mut out);
        assert_f32_parity(case_name, &out, &expected);
    }
}

#[test]
fn parity_fir_q15() {
    let coeffs = read_i16("inputs/fir_coeffs_q15.bin");
    for (case_name, inp, gold) in [
        (
            "fir_q15_signal_4096",
            "inputs/fir_signal_4096_q15.bin",
            "golden/fir_q15_signal_4096.bin",
        ),
        (
            "fir_q15_impulse_256",
            "inputs/fir_impulse_256_q15.bin",
            "golden/fir_q15_impulse_256.bin",
        ),
        (
            "fir_q15_silence_256",
            "inputs/fir_silence_256_q15.bin",
            "golden/fir_q15_silence_256.bin",
        ),
    ] {
        let src = read_i16(inp);
        let expected = read_i16(gold);
        let mut state = vec![0_i16; coeffs.len() + src.len()];
        let mut out = vec![0_i16; src.len()];
        let mut fir = FirQ15::new(&coeffs, &mut state, src.len());
        fir.process(&src, &mut out);
        assert_q15_parity(case_name, &out, &expected);
    }
}

#[test]
fn parity_biquad_cascade_df2t_f32() {
    let coeffs = read_f32("inputs/biquad_coeffs_f32.bin");
    let num_stages = 2usize;

    for (case_name, inp, gold, state_gold) in [
        (
            "biquad_f32_signal_4096",
            "inputs/biquad_signal_4096_f32.bin",
            "golden/biquad_f32_signal_4096.bin",
            None,
        ),
        (
            "biquad_f32_long_65536",
            "inputs/biquad_long_65536_f32.bin",
            "golden/biquad_f32_long_65536.bin",
            Some("golden/biquad_f32_long_final_state.bin"),
        ),
        (
            "biquad_f32_impulse_256",
            "inputs/biquad_impulse_256_f32.bin",
            "golden/biquad_f32_impulse_256.bin",
            None,
        ),
        (
            "biquad_f32_silence_256",
            "inputs/biquad_silence_256_f32.bin",
            "golden/biquad_f32_silence_256.bin",
            None,
        ),
    ] {
        let src = read_f32(inp);
        let expected = read_f32(gold);
        let mut state = vec![0.0_f32; num_stages * 2];
        let mut out = vec![0.0_f32; src.len()];
        let mut bq = BiquadCascadeDf2TF32::new(num_stages, &coeffs, &mut state);
        bq.process(&src, &mut out);
        assert_f32_parity(case_name, &out, &expected);
        if let Some(sg) = state_gold {
            let expected_state = read_f32(sg);
            assert_f32_parity("biquad_f32_long_final_state", &state, &expected_state);
        }
    }
}

#[test]
fn parity_rfft_fast_f32() {
    for (n, inp, g_fwd, g_inv) in [
        (
            256,
            "inputs/rfft_256_f32.bin",
            "golden/rfft_256_fwd_f32.bin",
            "golden/rfft_256_inv_f32.bin",
        ),
        (
            1024,
            "inputs/rfft_1024_f32.bin",
            "golden/rfft_1024_fwd_f32.bin",
            "golden/rfft_1024_inv_f32.bin",
        ),
    ] {
        let input = read_f32(inp);
        let expected_fwd = read_f32(g_fwd);
        let expected_inv = read_f32(g_inv);

        let mut work = input.clone();
        let mut fwd = vec![0.0_f32; n];
        arm_rfft_fast_f32_slice(&mut work, &mut fwd, false);
        assert_f32_parity(&format!("rfft_{n}_fwd_f32"), &fwd, &expected_fwd);

        let mut work_inv = fwd.clone();
        let mut inv = vec![0.0_f32; n];
        arm_rfft_fast_f32_slice(&mut work_inv, &mut inv, true);
        assert_f32_parity(&format!("rfft_{n}_inv_f32"), &inv, &expected_inv);
    }
}

#[test]
fn parity_cfft_f32() {
    let input = read_f32("inputs/cfft_256_f32.bin");
    let expected_fwd = read_f32("golden/cfft_256_fwd_f32.bin");
    let expected_inv = read_f32("golden/cfft_256_inv_f32.bin");

    let mut fwd = input;
    arm_cfft_f32_inplace(&mut fwd, false, true);
    assert_f32_parity("cfft_256_fwd_f32", &fwd, &expected_fwd);

    let mut inv = fwd;
    arm_cfft_f32_inplace(&mut inv, true, true);
    assert_f32_parity("cfft_256_inv_f32", &inv, &expected_inv);
}

#[test]
fn parity_cfft_q15() {
    let input = read_i16("inputs/cfft_256_q15.bin");
    let expected_fwd = read_i16("golden/cfft_256_fwd_q15.bin");
    let mut fwd = input;
    arm_cfft_q15_inplace(&mut fwd, false, true);
    assert_q15_parity("cfft_256_fwd_q15", &fwd, &expected_fwd);
}

#[test]
fn parity_controller_f32() {
    let pid_err = read_f32("inputs/pid_err_1024_f32.bin");
    let pid_gold = read_f32("golden/pid_out_1024_f32.bin");
    let mut pid = PidF32::new(1.2_f32, 0.05_f32, 0.15_f32);
    let mut pid_out = vec![0.0_f32; pid_err.len()];
    pid.process_block(&pid_err, &mut pid_out);
    assert_f32_parity("pid_out_1024_f32", &pid_out, &pid_gold);

    let ia = read_f32("inputs/foc_ia_1024_f32.bin");
    let ib = read_f32("inputs/foc_ib_1024_f32.bin");
    let sin_v = read_f32("inputs/foc_sin_1024_f32.bin");
    let cos_v = read_f32("inputs/foc_cos_1024_f32.bin");
    let n = ia.len();

    let mut c_alpha = vec![0.0_f32; n];
    let mut c_beta = vec![0.0_f32; n];
    let mut p_id = vec![0.0_f32; n];
    let mut p_iq = vec![0.0_f32; n];
    let mut ip_alpha = vec![0.0_f32; n];
    let mut ip_beta = vec![0.0_f32; n];
    let mut ic_ia = vec![0.0_f32; n];
    let mut ic_ib = vec![0.0_f32; n];

    arm_clarke_f32_slice(&ia, &ib, &mut c_alpha, &mut c_beta);
    arm_park_f32_slice(&c_alpha, &c_beta, &sin_v, &cos_v, &mut p_id, &mut p_iq);
    arm_inv_park_f32_slice(&p_id, &p_iq, &sin_v, &cos_v, &mut ip_alpha, &mut ip_beta);
    arm_inv_clarke_f32_slice(&ip_alpha, &ip_beta, &mut ic_ia, &mut ic_ib);

    assert_f32_parity(
        "clarke_ialpha_1024_f32",
        &c_alpha,
        &read_f32("golden/clarke_ialpha_1024_f32.bin"),
    );
    assert_f32_parity(
        "clarke_ibeta_1024_f32",
        &c_beta,
        &read_f32("golden/clarke_ibeta_1024_f32.bin"),
    );
    assert_f32_parity(
        "park_id_1024_f32",
        &p_id,
        &read_f32("golden/park_id_1024_f32.bin"),
    );
    assert_f32_parity(
        "park_iq_1024_f32",
        &p_iq,
        &read_f32("golden/park_iq_1024_f32.bin"),
    );
    assert_f32_parity(
        "inv_park_ialpha_1024_f32",
        &ip_alpha,
        &read_f32("golden/inv_park_ialpha_1024_f32.bin"),
    );
    assert_f32_parity(
        "inv_park_ibeta_1024_f32",
        &ip_beta,
        &read_f32("golden/inv_park_ibeta_1024_f32.bin"),
    );
    assert_f32_parity(
        "inv_clarke_ia_1024_f32",
        &ic_ia,
        &read_f32("golden/inv_clarke_ia_1024_f32.bin"),
    );
    assert_f32_parity(
        "inv_clarke_ib_1024_f32",
        &ic_ib,
        &read_f32("golden/inv_clarke_ib_1024_f32.bin"),
    );
}

#[test]
fn parity_lms_norm_f32() {
    let x = read_f32("inputs/lms_x_4096_f32.bin");
    let ref_sig = read_f32("inputs/lms_ref_4096_f32.bin");
    let gold_out = read_f32("golden/lms_out_4096_f32.bin");
    let gold_err = read_f32("golden/lms_err_4096_f32.bin");
    let gold_coeffs = read_f32("golden/lms_coeffs_final_32_f32.bin");

    let num_taps = 32usize;
    let block_size = x.len();
    let mut coeffs = vec![0.0_f32; num_taps];
    let mut state = vec![0.0_f32; num_taps + block_size - 1];
    let mut out = vec![0.0_f32; block_size];
    let mut err = vec![0.0_f32; block_size];

    let mut lms = LmsNormF32::new(num_taps, 0.25_f32, &mut coeffs, &mut state, block_size);
    lms.process(&x, &ref_sig, &mut out, &mut err);

    assert_f32_parity("lms_out_4096_f32", &out, &gold_out);
    assert_f32_parity("lms_err_4096_f32", &err, &gold_err);
    assert_f32_parity("lms_coeffs_final_32_f32", &coeffs, &gold_coeffs);
}
