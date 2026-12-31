// The first spatial moment cancels for a symmetric texture peak.
// A monotone edge has a gradient as large as its range. Reapplying
// contrast there undoes subpixel coverage from the resolve.
fn edge_sharpen_weight(gradient: vec2f, span: f32) -> f32 {
    return 1. - smoothstep(.45, .95, length(gradient) / max(span, 1e-6));
}
