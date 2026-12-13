// Optical coverage of a breaking crest. The profile supplies the strength
// of the roller, before accounting for the gaps in the aerated sheet.
// Scale the optical thickness with the square of that strength (energy)
// and let overlapping bubbles obscure each other. A full roller at mean
// density covers about 91% of a pixel. This calibration is inferred.
fn sf_roller_coverage(whitewater: f32, inner: f32, lace: f32, turbulence: f32, footprint: f32) -> f32 {
    let resolved = 1.0 - smoothstep(0.35, 2.0, footprint);
    let network = smoothstep(0.18, 0.82, lace);
    let eddy = smoothstep(0.26, 0.74, turbulence);
    let density = 1.0 + resolved * (0.96 * (network - 0.5) + 0.84 * (eddy - 0.5));
    let area = 1.0 - exp(-2.4 * whitewater * whitewater * density);
    return area * inner;
}

// At the moving lip, the 75 cm shallow-water grid averages the brief burst
// of entrained air over a cell. Estimate its subcell coverage from the speed
// normal to shore relative to shallow-water wave speed. Keep the advected
// foam behind it and the retreat marks on the draining sheet.
fn sf_swash_bubbles(ph: vec4<f32>, st: vec4<f32>, column: f32, shoreward: vec2<f32>, ocean: f32, lace: f32) -> f32 {
    if (column <= 0.0) {
        return 0.0;
    }
    let memory = clamp(ph.b + (1.0 - ph.b) * max(ph.a * 0.6, st.w * 0.45), 0.0, 1.0);
    let froude = dot(st.yz, shoreward) * inverseSqrt(9.81 * max(column, 0.01));
    // As for bore_lip in liquid_sim.wgsl, the source vanishes beyond 34 cm.
    // The subcritical shoulder represents a partially filled grid cell.
    let lip = smoothstep(0.18, 0.90, froude) * (1.0 - smoothstep(0.10, 0.34, column));
    let cover = lip * smoothstep(0.35, 0.75, ocean) * mix(0.48, 0.78, lace);
    return memory + (1.0 - memory) * cover;
}
