//! Pure-Rust GEDK port of ARM CMSIS-DSP v1.18.0 portable scalar kernels.

pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle_bridge;
pub mod tables;
pub mod ui;
