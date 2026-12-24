// (`--probe-spatial-filter`; probe_filter.rs) Screen probes share their radiance
// before the gather: each cell of a probe's 8 x 8 map becomes the mean of that
// cell in the probe and in its neighbours: the four beside it (mode 1), or the
// eight round it weighted 1-2-1 by 1-2-1 (mode 2), which gives each of the four
// classes of probe directions the same share, so their 2 x 2 pattern cancels.
// A neighbour's cell is
// taken only if it saw what this probe would see in that direction: the
// neighbour is on this probe's plane, and its hit, seen from here, lies within
// LPF_ANGLE of the way it was traced. A hit farther than this probe's own is
// first pulled in to this probe's distance, so a probe that sees something close
// (contact shade) does not take light from a neighbour that looks past it. After
// Unreal Engine's screen probe gather (public talks); written here.
//
// The raw atlas keeps in alpha the open share of a ray that left (>= 0), minus
// the hit's distance, or LPF_UNTRACED for a direction no receiver reads. The
// filtered atlas keeps the open share alone, as the gather expects.
@group(2) @binding(40) var lpf_in: texture_2d<f32>;

const LPF_ANGLE_COS: f32 = 0.9848; // 10 degrees
const LPF_PLANE: f32 = 10000.;     // as lp_resolve's weights
const LPF_UNTRACED: f32 = -60000.;

// the group's probe and its neighbours: position (w: usable), normal
var<workgroup> lpf_at: array<vec4f, 9>;
var<workgroup> lpf_n: array<vec3f, 9>;
LPF_TABLES

@compute @workgroup_size(8, 8)
fn rt_probe_filter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = gid.xy / 8u;
    let grid = lp_grid(rt.size.zw);
    if (any(tile >= grid)) { return; }
    let own = textureLoad(lpf_in, vec2i(gid.xy), 0);
    // rt.jitter.x is the frame's point, under 1, plus twice the mode
    let mode = u32(rt.jitter.x) / 2u;
    if (mode == 0u) {
        textureStore(rt_out_a, vec2i(gid.xy), own);
        return;
    }
    let taps = select(5u, 9u, mode == 2u);
    if (lane < 9u) {
        var steps = LPF_STEPS;
        let t = vec2i(tile) + steps[lane];
        var at = vec4f(0.);
        var n = vec3f(0., 1., 0.);
        if (all(t >= vec2i(0)) && all(t < vec2i(grid))) {
            let px = lp_pixel(vec2u(t), rt.size.zw, u32(rt.cam.w));
            let gn = textureLoad(rt_gb_n, px, 0);
            let c = rt_pos(px);
            let vd = dot(c.xyz, rt.fwd.xyz);
            if (gn.a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y) {
                at = vec4f(c.xyz, vd);
                n = normalize(gn.xyz * 2. - 1.);
            }
        }
        lpf_at[lane] = at;
        lpf_n[lane] = n;
    }
    workgroupBarrier();
    let centre = lpf_at[0];
    let cell = gid.xy % 8u;
    if (!(centre.w > 0.) || own.a <= LPF_UNTRACED + 1.) {
        textureStore(rt_out_a, vec2i(gid.xy), vec4f(own.rgb, max(own.a, 0.)));
        return;
    }
    let reach = select(1e9, -own.a, own.a < 0.);
    // Cosine-weighted about this probe's normal: the neighbours traced other points
    // of the cell, and a plain mean of them dims what the gather weights by cosine.
    var steps = LPF_STEPS;
    let t0 = vec2u(vec2i(tile) + steps[0]);
    let mine = max(0., dot(LPF_OWN, lpf_n[0])) * select(1., LPF_BINOMIAL[0], mode == 2u);
    var sum = vec4f(own.rgb, max(own.a, 0.)) * mine;
    var total = mine;
    var binomial = LPF_BINOMIAL;
    for (var k = 1u; k < taps; k++) {
        let at = lpf_at[k];
        if (!(at.w > 0.)) { continue; }
        let off = dot(at.xyz - centre.xyz, lpf_n[0]) / centre.w;
        if (exp2(-LPF_PLANE * off * off) < .5) { continue; }
        let t = vec2u(vec2i(tile) + steps[k]);
        let s = textureLoad(lpf_in, vec2i(t * 8u + cell), 0);
        if (s.a <= LPF_UNTRACED + 1.) { continue; }
        // a miss is at any distance: only this probe's own hit can refuse it
        let far = min(select(1e9, -s.a, s.a < 0.), reach);
        let d = LPF_DIRECTION;
        if (far < 1e8) {
            let seen = at.xyz + d * far - centre.xyz;
            if (dot(seen, d) < LPF_ANGLE_COS * length(seen)) { continue; }
        }
        let weight = max(0., dot(d, lpf_n[0])) * select(1., binomial[k], mode == 2u);
        sum += vec4f(s.rgb, max(s.a, 0.)) * weight;
        total += weight;
    }
    // a direction under this probe's own surface stays as it was traced
    var out = vec4f(own.rgb, max(own.a, 0.));
    if (total > 1e-3) { out = sum / total; }
    textureStore(rt_out_a, vec2i(gid.xy), out);
}
