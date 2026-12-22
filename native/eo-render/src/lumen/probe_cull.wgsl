// (`--lumen-probe-cull`) The integral reads a probe's direction d for a
// receiver of normal n only when dot(d, n) > 0 (lp_integral). Before tracing,
// each probe's group marks the directions any of its receivers can read.
var<workgroup> lp_cull_dirs: array<vec3f, 64>;
var<workgroup> lp_cull_bits: array<atomic<u32>, 2>;
// The integrate pass computes the same directions in another pipeline and
// normalizes the normal. This is far above what either rounds by.
const LP_CULL_MARGIN: f32 = 1e-3;

// lp_stencil gives a pixel the tiles base and base + 1, where
// base = (max(pixel, jitter) - jitter) / 16, clamped to the grid. Probe t is
// therefore read only by pixels in [(t - 1) * 16 + jitter, (t + 1) * 16 +
// jitter), from 0 for the first two tiles. Receivers are the even pixels
// 2 * hp of the half-resolution grid.
fn lp_cull_mask(tile: vec2u, lane: u32) {
    lp_cull_dirs[lane] = lp_direction(vec2u(lane % 8u, lane / 8u));
    workgroupBarrier();
    let jitter = lp_jitter(u32(rt.cam.w));
    let from_px = select((max(tile, vec2u(1u)) - 1u) * 16u + jitter, vec2u(0u), tile < vec2u(2u));
    let last_px = min((tile + 1u) * 16u + jitter, rt.size.zw) - 1u;
    let lo = (from_px + 1u) / 2u;
    let end = min(last_px / 2u + 1u, rt.size.xy);
    let span = max(end, lo) - lo;
    var bits = vec2u(0u);
    var previous = vec3f(0.);
    for (var k = lane; k < span.x * span.y; k += 64u) {
        let hp = lo + vec2u(k % span.x, k / span.x);
        let gn = textureLoad(rt_gb_n, min(vec2i(hp) * 2, vec2i(rt.size.zw) - 1), 0);
        // The receiver test without depth: a superset of the pixels that
        // integrate. An encoded normal is never zero, so it differs from the
        // initial `previous`.
        let n = gn.xyz * 2. - 1.;
        if (gn.a < .25 || all(n == previous)) { continue; }
        previous = n;
        for (var i = 0u; i < 32u; i++) {
            bits.x |= select(0u, 1u << i, dot(lp_cull_dirs[i], n) > -LP_CULL_MARGIN);
            bits.y |= select(0u, 1u << i, dot(lp_cull_dirs[i + 32u], n) > -LP_CULL_MARGIN);
        }
    }
    atomicOr(&lp_cull_bits[0], bits.x);
    atomicOr(&lp_cull_bits[1], bits.y);
    workgroupBarrier();
}

fn lp_cull_read(lane: u32) -> bool {
    return (atomicLoad(&lp_cull_bits[lane / 32u]) & (1u << (lane % 32u))) != 0u;
}
