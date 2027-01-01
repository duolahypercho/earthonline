// Appended only to the instrumented GI receiver. lc.settings.y is set
// on the one observed draw. Sums use Q16 and one carry word each.
fn gc_sum(slot: u32, value: f32) {
    let q = u32(round(65536. * value));
    let previous = atomicAdd(&lc.counts[slot], q);
    if (previous + q < previous) { atomicAdd(&lc.counts[slot+1u], 1u); }
}

// Read the actual before/after values. Never recompute or apply contact.
fn gc_corrected(pixel: vec2i, n: vec3f, bent: vec3f, residual: f32, before: vec3f, after: vec3f) {
    if (lc.settings.y == 0u) { return; }
    atomicAdd(&lc.counts[121u], 1u);
    let a = lk_luma(before);
    let b = lk_luma(after);
    let loss = (a - b) / max(a, 1e-8);
    let tilt = length(cross(n,bent));
    let angle = atan2(tilt, dot(n,bent)) / 3.14159265;
    if (!(angle >= 0. && angle <= 1. && residual > 0. && residual <= 1.
        && loss >= -.0001 && loss <= 1.0001)) {
        atomicAdd(&lc.counts[125u], 1u);
        return;
    }
    gc_sum(126u, residual);
    gc_sum(128u, angle);
    gc_sum(130u, saturate(loss));
    if (b < a) { atomicAdd(&lc.counts[123u], 1u); }
    if (gc_bins.w <= 0.) { atomicAdd(&lc.counts[124u], 1u); }
    // Preserve one actual normal pair rather than averaging opposing walls.
    // Only the first bent receiver in the observed dispatch owns the tuple.
    if (tilt > 1e-4 && atomicAdd(&lc.counts[122u], 1u) == 0u) {
        atomicStore(&lc.counts[132u], u32(pixel.x) | (u32(pixel.y) << 16u));
        atomicStore(&lc.counts[133u], pack4x8snorm(vec4f(n, 0.)));
        atomicStore(&lc.counts[134u], pack4x8snorm(vec4f(bent, 0.)));
        atomicStore(&lc.counts[135u], pack2x16unorm(vec2f(residual, saturate(loss))));
    }
}
