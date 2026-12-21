//! Pinned baseline benchmark for `cmsis_dsp_gedk`.
//!
//! Run with:
//! `taskset -c 0 cargo run --offline --release --bin bench_cmsis_dsp`

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use cmsis_dsp_gedk::dsp::{
    PidF32, arm_biquad_cascade_df2t_f32_slice, arm_cfft_f32_inplace, arm_cfft_q15_inplace,
    arm_clarke_f32_slice, arm_fir_f32_slice, arm_fir_q15_slice, arm_inv_clarke_f32_slice,
    arm_inv_park_f32_slice, arm_lms_norm_f32_slice, arm_park_f32_slice, arm_rfft_fast_f32_slice,
};

const WARMUP_ROUNDS: usize = 10;
const BENCH_ROUNDS: usize = 51;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
}

fn read_f32(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i16(rel: &str) -> Vec<i16> {
    let bytes = fs::read(oracle_dir().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"));
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn stats_ns(samples: &mut [u64]) -> (f64, f64, f64) {
    samples.sort_unstable();
    let n = samples.len();
    let median = samples[n / 2] as f64;
    let p99_idx = ((n * 99) / 100).min(n - 1);
    let p99 = samples[p99_idx] as f64;
    let min = samples[0] as f64;
    (min, median, p99)
}

fn bench_kernel<F: FnMut()>(name: &str, iters_per_round: usize, mut f: F) -> f64 {
    for _ in 0..WARMUP_ROUNDS {
        for _ in 0..iters_per_round {
            f();
        }
    }
    let mut samples = Vec::with_capacity(BENCH_ROUNDS);
    for _ in 0..BENCH_ROUNDS {
        let t0 = Instant::now();
        for _ in 0..iters_per_round {
            f();
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        samples.push(elapsed_ns / iters_per_round as u64);
    }
    let (min_ns, med_ns, p99_ns) = stats_ns(&mut samples);
    println!(
        "{name:<30} iters/rnd={iters_per_round:<4} min={:>10.1} ns  median={:>10.1} ns ({:>7.2} us)  p99={:>10.1} ns",
        min_ns,
        med_ns,
        med_ns / 1000.0,
        p99_ns
    );
    med_ns
}

fn main() {
    println!(
        "cmsis_dsp_gedk baseline benchmark (backend=rust, warmup={WARMUP_ROUNDS}, rounds={BENCH_ROUNDS})"
    );

    // Preload inputs
    let fir_coeffs_f32 = read_f32("inputs/fir_coeffs_f32.bin");
    let fir_sig_f32 = read_f32("inputs/fir_signal_4096_f32.bin");
    let mut fir_state_f32 = vec![0.0_f32; fir_coeffs_f32.len() + fir_sig_f32.len() - 1];
    let mut fir_out_f32 = vec![0.0_f32; fir_sig_f32.len()];

    let fir_coeffs_q15 = read_i16("inputs/fir_coeffs_q15.bin");
    let fir_sig_q15 = read_i16("inputs/fir_signal_4096_q15.bin");
    let mut fir_state_q15 = vec![0_i16; fir_coeffs_q15.len() + fir_sig_q15.len()];
    let mut fir_out_q15 = vec![0_i16; fir_sig_q15.len()];

    let bq_coeffs = read_f32("inputs/biquad_coeffs_f32.bin");
    let bq_sig = read_f32("inputs/biquad_signal_4096_f32.bin");
    let mut bq_state = vec![0.0_f32; 4];
    let mut bq_out = vec![0.0_f32; bq_sig.len()];

    let rfft256_in = read_f32("inputs/rfft_256_f32.bin");
    let mut rfft256_work = vec![0.0_f32; 256];
    let mut rfft256_out = vec![0.0_f32; 256];

    let rfft1024_in = read_f32("inputs/rfft_1024_f32.bin");
    let mut rfft1024_work = vec![0.0_f32; 1024];
    let mut rfft1024_out = vec![0.0_f32; 1024];

    let cfft256_f32_in = read_f32("inputs/cfft_256_f32.bin");
    let mut cfft256_f32_buf = vec![0.0_f32; 512];

    let cfft256_q15_in = read_i16("inputs/cfft_256_q15.bin");
    let mut cfft256_q15_buf = vec![0_i16; 512];

    let pid_err = read_f32("inputs/pid_err_1024_f32.bin");
    let mut pid_out = vec![0.0_f32; pid_err.len()];

    let foc_ia = read_f32("inputs/foc_ia_1024_f32.bin");
    let foc_ib = read_f32("inputs/foc_ib_1024_f32.bin");
    let foc_sin = read_f32("inputs/foc_sin_1024_f32.bin");
    let foc_cos = read_f32("inputs/foc_cos_1024_f32.bin");
    let mut c_alpha = vec![0.0_f32; 1024];
    let mut c_beta = vec![0.0_f32; 1024];
    let mut p_id = vec![0.0_f32; 1024];
    let mut p_iq = vec![0.0_f32; 1024];
    let mut ip_alpha = vec![0.0_f32; 1024];
    let mut ip_beta = vec![0.0_f32; 1024];
    let mut ic_ia = vec![0.0_f32; 1024];
    let mut ic_ib = vec![0.0_f32; 1024];

    let lms_x = read_f32("inputs/lms_x_4096_f32.bin");
    let lms_ref = read_f32("inputs/lms_ref_4096_f32.bin");
    let mut lms_coeffs = vec![0.0_f32; 32];
    let mut lms_state = vec![0.0_f32; 32 + lms_x.len() - 1];
    let mut lms_out = vec![0.0_f32; lms_x.len()];
    let mut lms_err = vec![0.0_f32; lms_x.len()];

    let mut total_med_ns = 0.0_f64;

    total_med_ns += bench_kernel("fir_f32_4096x64", 16, || {
        fir_state_f32[..63].fill(0.0);
        arm_fir_f32_slice(
            black_box(&fir_coeffs_f32),
            black_box(&mut fir_state_f32),
            black_box(&fir_sig_f32),
            black_box(&mut fir_out_f32),
        );
    });

    total_med_ns += bench_kernel("fir_q15_4096x64", 16, || {
        fir_state_q15[..63].fill(0);
        arm_fir_q15_slice(
            black_box(&fir_coeffs_q15),
            black_box(&mut fir_state_q15),
            black_box(&fir_sig_q15),
            black_box(&mut fir_out_q15),
        );
    });

    total_med_ns += bench_kernel("biquad_df2t_f32_4096x2", 32, || {
        bq_state.fill(0.0);
        arm_biquad_cascade_df2t_f32_slice(
            2,
            black_box(&bq_coeffs),
            black_box(&mut bq_state),
            black_box(&bq_sig),
            black_box(&mut bq_out),
        );
    });

    total_med_ns += bench_kernel("rfft_fast_f32_256_fwd+inv", 64, || {
        rfft256_work.copy_from_slice(&rfft256_in);
        arm_rfft_fast_f32_slice(
            black_box(&mut rfft256_work),
            black_box(&mut rfft256_out),
            false,
        );
        rfft256_work.copy_from_slice(&rfft256_out);
        arm_rfft_fast_f32_slice(
            black_box(&mut rfft256_work),
            black_box(&mut rfft256_out),
            true,
        );
    });

    total_med_ns += bench_kernel("rfft_fast_f32_1024_fwd+inv", 16, || {
        rfft1024_work.copy_from_slice(&rfft1024_in);
        arm_rfft_fast_f32_slice(
            black_box(&mut rfft1024_work),
            black_box(&mut rfft1024_out),
            false,
        );
        rfft1024_work.copy_from_slice(&rfft1024_out);
        arm_rfft_fast_f32_slice(
            black_box(&mut rfft1024_work),
            black_box(&mut rfft1024_out),
            true,
        );
    });

    total_med_ns += bench_kernel("cfft_f32_256_fwd+inv", 64, || {
        cfft256_f32_buf.copy_from_slice(&cfft256_f32_in);
        arm_cfft_f32_inplace(black_box(&mut cfft256_f32_buf), false, true);
        arm_cfft_f32_inplace(black_box(&mut cfft256_f32_buf), true, true);
    });

    total_med_ns += bench_kernel("cfft_q15_256_fwd", 128, || {
        cfft256_q15_buf.copy_from_slice(&cfft256_q15_in);
        arm_cfft_q15_inplace(black_box(&mut cfft256_q15_buf), false, true);
    });

    total_med_ns += bench_kernel("pid_f32_1024", 128, || {
        let mut pid = PidF32::new(1.2_f32, 0.05_f32, 0.15_f32);
        pid.process_block(black_box(&pid_err), black_box(&mut pid_out));
        black_box(pid.state);
    });

    total_med_ns += bench_kernel("foc_chain_f32_1024", 128, || {
        arm_clarke_f32_slice(
            black_box(&foc_ia),
            black_box(&foc_ib),
            black_box(&mut c_alpha),
            black_box(&mut c_beta),
        );
        arm_park_f32_slice(
            black_box(&c_alpha),
            black_box(&c_beta),
            black_box(&foc_sin),
            black_box(&foc_cos),
            black_box(&mut p_id),
            black_box(&mut p_iq),
        );
        arm_inv_park_f32_slice(
            black_box(&p_id),
            black_box(&p_iq),
            black_box(&foc_sin),
            black_box(&foc_cos),
            black_box(&mut ip_alpha),
            black_box(&mut ip_beta),
        );
        arm_inv_clarke_f32_slice(
            black_box(&ip_alpha),
            black_box(&ip_beta),
            black_box(&mut ic_ia),
            black_box(&mut ic_ib),
        );
    });

    total_med_ns += bench_kernel("lms_norm_f32_4096x32", 8, || {
        lms_coeffs.fill(0.0);
        lms_state[..31].fill(0.0);
        let mut energy = 0.0_f32;
        let mut x0 = 0.0_f32;
        arm_lms_norm_f32_slice(
            32,
            0.25_f32,
            black_box(&mut lms_coeffs),
            black_box(&mut lms_state),
            &mut energy,
            &mut x0,
            black_box(&lms_x),
            black_box(&lms_ref),
            black_box(&mut lms_out),
            black_box(&mut lms_err),
        );
    });

    println!(
        "{:<30} median_sum={:>10.1} ns ({:>7.2} us)",
        "END_TO_END_SUM",
        total_med_ns,
        total_med_ns / 1000.0
    );
}
