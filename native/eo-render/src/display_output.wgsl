// Display-referred linear Rec.709, in units of SDR white. The shoulder
// starts with zero slope at white and asymptotically spends only the
// available extra range. One gain preserves the source highlight's hue.
fn display_linear(graded: vec3<f32>, exposed: vec3<f32>, peak: f32) -> vec3<f32> {
    if (peak <= 1.0) {
        return graded;
    }
    let x = clamp(exposed, vec3<f32>(0.0), vec3<f32>(65504.0));
    let brightest = max(x.r, max(x.g, x.b));
    if (brightest <= 1.0) {
        return graded;
    }
    let over = brightest - 1.0;
    let rise = over * (over / brightest);
    let room = peak - 1.0;
    let extra = room * rise / (room + rise);
    return min(graded + x * (extra / brightest), vec3<f32>(peak));
}
