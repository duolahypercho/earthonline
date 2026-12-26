// `--hero-bounce-light` (people_hero/bounce_light.rs): the radiance cache's irradiance round each
// near person, at three heights and along six axes, once a frame. Placed after the cache's
// sampling code (`sample_wgsl_at(1)`) in a tracing module (`rt_scene::module_source`).
//
// A probe counts by the cache's own rules (radiance_interpolation.wgsl `rc_eval_cascade`): it is
// published, its segment to the point is clear, its two atlases hold it. The one difference: the
// segment steps past people, since the point lies inside its own person. The visibility ray is
// traced once a point and probe; the six directions are look-ups.
//
// A workgroup is one height of one person and each thread traces ONE ray: a few threads that
// trace dozens in turn keep the whole frame waiting (10 ms at a station platform). Thread 0
// then adds the rays up, in their own order.

struct HbCounts { counts: vec4<u32>, baked: vec4<u32>, wind_time: vec4<f32> };
struct HbInstance {
    pos_scale: vec4<f32>,
    rot: vec4<f32>,
    mesh_slice: vec4<u32>,
    rig_info: vec4<u32>,
    physiology: vec4<f32>,
    eye_target: vec4<f32>,
    hair_dynamics: vec4<f32>,
    hair_tint: vec4<f32>,
};

@group(2) @binding(0) var<uniform> hb_dispatch: HbCounts;
@group(2) @binding(1) var<storage, read> hb_instances: array<HbInstance>;
// rgb x share, share: (slot x 3 + height) x 6 + direction (+x, -x, up, down, +z, -z)
@group(2) @binding(2) var<storage, read_write> hb_out: array<vec4<f32>>;

const HB_PERSON_STEPS: u32 = 6u;
const HB_LANES: u32 = 64u;
// what each thread's ray found
var<workgroup> hb_lane: array<vec3f, HB_LANES>;

// No probe behind a wall.
fn hb_connected(origin: vec3f, probe: vec3f) -> bool {
    let delta = probe - origin;
    let span = length(delta);
    if (span <= 1e-5) { return true; }
    let d = delta / span;
    var start = 1e-5;
    for (var k = 0u; k < HB_PERSON_STEPS; k++) {
        let h = rt_hit_ex(origin, d, start, span, false, 0.);
        if (!h.hit) { return true; }
        if ((h.flags & RT_HF_PERSON) == 0u) { return false; }
        start = h.t + 0.02;
    }
    return false;
}

fn hb_axis(d: u32) -> vec3f {
    var n = vec3f(0.);
    n[d / 2u] = select(1., -1., (d & 1u) != 0u);
    return n;
}

// Where cascade `c` is read for the point: the cache's own shift toward the eye; a point in the
// air has no normal to shift along.
fn hb_shifted(p: vec3f, spacing: f32) -> vec3f {
    let view = rc.frame_rot.xyz - p;
    let bias = .8 * saturate(length(view) / spacing);
    let v = view * inverseSqrt(max(dot(view, view), 1e-12));
    return p + v * bias * (.75 * spacing * .8);
}

// The thread's ray: to corner `lane % 8` of cascade `lane / 8`. x: 1 where the segment is clear.
fn hb_point_ray(p: vec3f, lane: u32) -> vec3f {
    let c = lane / 8u;
    if (c >= RC_CASCADES) { return vec3f(0.); }
    let os = rc.origin_spacing[c];
    if (!(os.w > 0.)) { return vec3f(0.); }
    let dims = rc.dims_pad[c].xyz;
    let g = (hb_shifted(p, os.w) - os.xyz) / os.w;
    if (lrc_edge(g, dims) <= 0.) { return vec3f(0.); }
    let coord = vec3i(floor(g)) + lrc_corner(lane % 8u);
    let slot = rc_toroidal_coord(coord + rc.scroll_offset[c].xyz, dims);
    let state = rc_probe_state[rc_probe_flat_idx(c, slot)].published;
    if (state.w < .5) { return vec3f(0.); }
    return vec3f(select(0., 1., hb_connected(p, os.xyz + vec3f(coord) * os.w + state.xyz)), 0., 0.);
}

fn hb_point(p: vec3f, out_base: u32) {
    var light: array<vec3f, 6>;
    var held: array<f32, 6>;
    for (var c = 0u; c < RC_CASCADES; c++) {
        var least = 1.;
        for (var d = 0u; d < 6u; d++) { least = min(least, held[d]); }
        if (least >= 1.) { break; }
        let os = rc.origin_spacing[c];
        if (!(os.w > 0.)) { continue; }
        let dims = rc.dims_pad[c].xyz;
        let sample_pos = hb_shifted(p, os.w);
        let g = (sample_pos - os.xyz) / os.w;
        let edge = lrc_edge(g, dims);
        if (edge <= 0.) { continue; }
        let f = clamp(fract(g), vec3f(.001), vec3f(.999));
        let base = vec3i(floor(g));
        var value: array<vec3f, 6>;
        var total: array<f32, 6>;
        var valid: array<f32, 6>;
        for (var i = 0u; i < 8u; i++) {
            let q = lrc_corner(i);
            let coord = base + q;
            let slot = rc_toroidal_coord(coord + rc.scroll_offset[c].xyz, dims);
            let state = rc_probe_state[rc_probe_flat_idx(c, slot)].published;
            if (state.w < .5) { continue; }
            let pos = os.xyz + vec3f(coord) * os.w + state.xyz;
            if (hb_lane[c * 8u + i].x < .5) { continue; }
            let delta = pos - sample_pos;
            let dist = max(length(delta), 1e-6);
            let moments = lrc_moments(c, slot, -delta / dist);
            if (!(moments.w > 0.)) { continue; }
            let tri = lrc_weight(f, q);
            for (var d = 0u; d < 6u; d++) {
                let n = hb_axis(d);
                let sample = lrc_light(c, slot, n, false);
                if (!(sample.w > 0.)) { continue; }
                let w = tri * lrc_weighted_visibility(pos - p, n, dist / os.w, moments);
                value[d] += w * sqrt(max(sample.rgb, vec3f(0.)));
                total[d] += w;
                valid[d] += tri;
            }
        }
        for (var d = 0u; d < 6u; d++) {
            if (total[d] < .0001 * 8. * 1.5) { continue; }
            let n = value[d] / total[d];
            let w = (1. - held[d]) * clamp(edge * valid[d], 0., 1.);
            light[d] += w * n * n;
            held[d] += w;
        }
    }
    // The floor is left only where nothing answered: an eighth of a cell's weight is an answer
    // in full (half a cell's probes lie under a floor or in a ceiling).
    for (var d = 0u; d < 6u; d++) {
        let share = saturate(held[d] * 8.);
        hb_out[out_base + d] = vec4f(light[d] / max(held[d], 1e-8) * share, share);
    }
}

@compute @workgroup_size(64)
fn hero_bounce_cs(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let slot = group.x / 3u;
    let height = group.x % 3u;
    let held = slot < hb_dispatch.counts.x && (slot + 1u) * 18u <= arrayLength(&hb_out);
    var p = vec3f(0.);
    if (held) {
        let feet = hb_instances[slot].pos_scale;
        let up = select(select(1.6, .95, height == 1u), .15, height == 0u) * max(feet.w, .1);
        p = feet.xyz + vec3f(0., up, 0.);
        hb_lane[lane] = hb_point_ray(p, lane);
    }
    workgroupBarrier();
    if (held && lane == 0u) {
        hb_point(p, (slot * 3u + height) * 6u);
    }
}
