//! Minimal GEDK status view for `cmsis_dsp`.

use gedk::prelude::*;

use crate::dsp::{Backend, CmsisDspTelemetry};

/// Renders summary telemetry for the CMSIS-DSP kernel suite.
pub struct CmsisDspView {
    pub telemetry: CmsisDspTelemetry,
    pub backend: Backend,
}

impl CmsisDspView {
    pub fn new(telemetry: CmsisDspTelemetry, backend: Backend) -> Self {
        Self { telemetry, backend }
    }
}

impl Render for CmsisDspView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.telemetry;
        div()
            .size_full()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .p(px(16.0))
            .bg(rgb(0x16181d))
            .text_color(white())
            .child(format!(
                "cmsis_dsp GEDK — backend: {}",
                self.backend.as_str()
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(format!("FIR f32 last:      {:.6}", t.fir_f32_last))
                    .child(format!("FIR q15 last:      {}", t.fir_q15_last))
                    .child(format!("Biquad f32 last:   {:.6}", t.biquad_f32_last))
                    .child(format!("RFFT256 bin0:      {:.6}", t.rfft256_dc))
                    .child(format!("RFFT1024 bin0:     {:.6}", t.rfft1024_dc))
                    .child(format!("CFFT256 f32[0]:    {:.6}", t.cfft256_f32_re0))
                    .child(format!("CFFT256 q15[0]:    {}", t.cfft256_q15_re0))
                    .child(format!("PID f32 last:      {:.6}", t.pid_last))
                    .child(format!("LMS err last:      {:.6}", t.lms_err_last)),
            )
    }
}
