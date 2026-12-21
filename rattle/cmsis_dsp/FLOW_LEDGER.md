# Rattle DSP Flow Ledger — `cmsis_dsp`

- **Upstream:** `ARM-software/CMSIS-DSP` (v1.18.0, commit `6c27d38bd524ad829e20b2f95d6e792bea6b9b52`), Apache-2.0
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:**
  - **Regime A (`0 LSB`)**: `arm_fir_q15`, `arm_cfft_q15`
  - **Regime B (`0 ULP` Rattle vs pure-Rust; frozen scalar `libCMSISDSP.a` `-O2 -fno-fast-math` baseline)**: `arm_fir_f32`, `arm_biquad_cascade_df2T_f32`, `arm_rfft_fast_f32` (256/1024), `arm_cfft_f32` (256), `arm_pid_f32`, `arm_clarke/park/inv_park/inv_clarke_f32`, `arm_lms_norm_f32`.

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: cmsis\_dsp](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A99be538d-571f-4ffd-9961-2d22d554b004))
- **Fixtures:** 25 inputs + 30 goldens, 57/57 SHA-256 verified under `dsp_flow/cmsis_dsp/oracle/` (`manifest.json`, `sha256sums.txt`), `0` NaN/Inf across all 46 float files, exact Q15 bounds.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: cmsis\_dsp](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A29da34d6-d995-41b5-b56d-0248535b1b33))
- **Parity:** `8/8` tests passed; **`0 ULP` / `0 LSB`** across all **30/30** frozen golden files (`0` NaN/Inf).
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 51 rounds):** `lms_norm_f32_4096x32 = 125.14 us`, `fir_q15_4096x64 = 77.44 us`, `fir_f32_4096x64 = 27.24 us`, `biquad_df2t_f32_4096x2 = 15.72 us`, `rfft_fast_f32_1024 = 5.17 us`, `end_to_end_sum = 257.23 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: cmsis\_dsp (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Ac43728cc-805b-4b84-8550-41194c524231))
- **Crates (`prototypes/cmsis_dsp/`):** `//cmsis_dsp/base:cmsis_dsp_base` (`#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**), `//cmsis_dsp:libcmsis_dsp_rattle.so` (`o3 = True`, `whole_program = True`, `-fuse-ld=bfd`).
- **Kernels & Theorems:** `ssat16_i64`, `fir_f32_base`, `fir_q15_base`, `biquad_df2t_f32_base`, `lms_norm_f32_base`, `cfft_f32_base`, `rfft_fast_f32_base`; mechanized `ℤ`/`ℚ` theorems in `CmsisTheorems.antt` (Q15 saturation bounds/idempotence, 4-tap FIR linearity, Park/Clarke Parseval & invertibility, DF2T steady-state DC gain).
- **Planted-bug check:** `ssat16_i64` clamp `-32768 -> -32767` rejected by `bazel test //cmsis_dsp/base/... --nocache_test_results` and restored.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate (`prototypes/cmsis_dsp/opt/`):** `//cmsis_dsp/opt:cmsis_dsp_opt` (`#![total]`, `proved = True`, **0 axioms**), lane-exact IEEE-754 & integer SIMD specs/proofs (`fir_mac_f32x8`, `q15_mul_i32x8`, `q15_mac_i64x4`, `rfft_stage_f32x8`, `rfft_merge_f32x8`), `opt_fir_f32` (`4×f32x8`), `opt_fir_q15` (`i64x4`), `opt_biquad_df2t_f32` (2-stage fused), `opt_lms_norm_f32` (register-resident 32-tap), `opt_cfft_f32`, `opt_rfft_fast_f32`.
- **Planted-bug check:** `fir_mac_f32x8` `acc + p -> acc - p` rejected at proof-check time by `bazel test //cmsis_dsp/opt/... --nocache_test_results` and restored.
- **Disassembly audit (`objdump -d libcmsis_dsp_rattle.so`):** **`0` `ud2`**, **`0` panic/abort**, **`0` FMA** across all 6 hot kernels (`477` `ymm` SIMD ops).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Parity:** `8/8` tests (`30/30` goldens, **`0 ULP` / `0 LSB`**, `0` NaN/Inf) across default zero-Rattle pure Rust and all 4 `CMSIS_DSP_RATTLE` modes (`rust`, `base`, `all`, `opt`).
- **3-way pinned benchmark (`taskset -c 0`, 15 interleaved rounds, `dsp_flow/cmsis_dsp/bench/{timings.csv,run.json}`):**
  - `fir_f32_4096x64`: `27.841 → 7.460 → 6.784 us` (**`3.73×`** / **`4.10×`**, `103.3%` cap)
  - `fir_q15_4096x64`: `77.908 → 29.740 → 20.297 us` (**`2.62×`** / **`3.84×`**, `119.6%` cap)
  - `biquad_df2t_f32_4096x2`: `15.783 → 7.922 → 8.195 us` (**`1.99×`** / **`1.93×`**, `96.5%` cap)
  - `rfft_fast_f32_1024_fwd+inv`: `5.007 → 4.101 → 4.229 us` (**`1.22×`** / **`1.18×`**, `85.9%` cap)
  - `lms_norm_f32_4096x32`: `126.693 → 104.658 → 105.550 us` (**`1.21×`** / **`1.20×`**, `96.0%` cap)
  - **`END_TO_END_SUM`**: `259.539 → 160.076 → 151.834 us` (**`1.62×`** / **`1.71×`**, `108.3%` cap)

## Stage 6 — Final Check
- **Status:** `done`
- **Gate:** Lead-audited `./dsp_flow/cmsis_dsp/check` exited `0` (0 axioms, `bazel test --nocache_test_results`, `cargo fmt --check`, zero-Rattle `--offline`, all 4 `CMSIS_DSP_RATTLE` modes, `orig_snapshot/dsp.rs` intact).
