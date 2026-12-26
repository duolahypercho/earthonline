// (`--posed-page-cull`) Appended to the clump grass' draw module. How far from
// its root a tuft's vertex can stand, and each virtual sun page's own list of the
// selected tufts. The bound reads the terms of `grass_pose`
// (lawn_blades_clump_draw.wgsl) and changes none of them: a term added there
// needs its amplitude here.

// The largest distance, in metres, between the tuft's root and any vertex of its
// four blades, this frame.
fn gc_reach(tuft: LbTuft, eye: vec3<f32>, wind: vec4<f32>, bend: LbBendU) -> f32 {
    let root = tuft.pos_h.xyz;
    let tuft_h = tuft.pos_h.w;
    var n_xz: vec2<f32>;
    if (LB_LAWN_PHOTOREAL) {
        n_xz = unpack4x8snorm(tuft.norm_xz).xy;
    } else {
        n_xz = unpack2x16snorm(tuft.norm_xz);
    }
    let n_terr = normalize(vec3<f32>(n_xz.x, sqrt(max(1.0 - dot(n_xz, n_xz), 0.01)), n_xz.y));
    // Root offsets: the blade's place in the tuft, the pull to the crown, the
    // creep over a flush edge. Each is laid on the terrain's plane (longer on a
    // slope); then the sink along the normal.
    let off = 0.044 * min(abs(tuft.w_scale), 1.45);
    let pull = length(tuft.to_crown) * 0.28;
    let creep = 0.032;
    let rise = length(n_terr.xz) / max(n_terr.y, 0.35);
    let sink = 0.014;
    let root_part = (off + pull + creep) * sqrt(1.0 + rise * rise) + sink;
    // Height: crown 1.18, tier 1.08, spread 1.24, wall stalk 1.75; the flat
    // kinds are clamped to 0.08. Forward bend: 1.28 of the height, straw 1.38
    // more; the rosette's is at most 0.18.
    let h = max(tuft_h * 1.18 * 1.08 * 1.24 * 1.75, 0.08);
    let lean = max(tuft_h * 1.18 * 1.08 * 1.24 * 1.28 * 1.38, max(h * 0.72, 0.18));
    let tall = max(h * 0.84, 0.004);
    // Wind: the tip amplitude at the stiffest kind (1.35) and tallest scale
    // (1.65), times `cs_wind`'s largest wave (1.38 along, 0.40 across) and its
    // speed gain.
    let sway = 1.44 * abs(bend.params.y) * 1.35 * 1.65 * cs_wind_dir_speed(wind).z;
    // Trampling: each live impulse in reach of the root adds its push.
    var trample = 0.0;
    let count = min(u32(bend.params.x + 0.5), 16u);
    for (var i = 0u; i < count; i = i + 1u) {
        let imp = bend.impulses[i];
        let d = root.xz - imp.xz;
        let d2 = dot(d, d);
        let near = imp.w + 0.35;
        if (abs(root.y - imp.y) <= 1.8 && d2 < near * near) {
            trample = trample + (1.0 - smoothstep(imp.w * 0.25, near, sqrt(max(d2, 1e-6)))) * h * 1.15;
        }
    }
    // Half width, widest profile (1.48): the clamped flat kinds, the thinned
    // coverage (1/sqrt(0.28)), or the floor by distance.
    let width = 1.48 * max(0.022, max(0.0044 * abs(tuft.w_scale) * 1.89, distance(root, eye) * 0.0007));
    // (2 cm for rounding)
    return root_part + tall + lean + sway + trample + width + 0.02;
}

struct GcParams {
    // page slots that are drawn (bits), tufts a list holds, pad
    pages: u32,
    capacity: u32,
    pad: vec2<u32>,
}
struct GcView {
    vp: mat4x4<f32>,
    pad: array<vec4<f32>, 12>,
}
@group(3) @binding(10) var<uniform> gc: GcParams;
@group(3) @binding(11) var<storage, read> gc_ids: array<u32>;
@group(3) @binding(12) var<storage, read> gc_cuts: array<u32>;
@group(3) @binding(13) var<uniform> gc_views: array<GcView, 11>;
@group(3) @binding(14) var<storage, read_write> gc_out_cmds: array<atomic<u32>>;
@group(3) @binding(15) var<storage, read_write> gc_out_ids: array<u32>;

// Each page's two draws: the selection's, with no instance yet.
@compute @workgroup_size(1)
fn gc_begin() {
    for (var k = 0u; k < 16u; k = k + 1u) {
        let src = (k % 2u) * 5u;
        for (var w = 0u; w < 5u; w = w + 1u) {
            atomicStore(&gc_out_cmds[k * 5u + w], select(gc_cuts[src + w], 0u, w == 1u));
        }
    }
}

// Whether a ball meets the page. `row_x` and `row_y` are the page matrix's first
// two rows.
fn gc_meets(center: vec3<f32>, radius: f32, row_x: vec4<f32>, row_y: vec4<f32>) -> bool {
    let p = vec2<f32>(dot(row_x.xyz, center) + row_x.w, dot(row_y.xyz, center) + row_y.w);
    let r = radius * vec2<f32>(length(row_x.xyz), length(row_y.xyz));
    // (false for a non-finite value too: it is kept)
    return !(abs(p.x) > 1.001 + r.x) && !(abs(p.y) > 1.001 + r.y);
}

// One selected tuft of one of the two streams per thread. A list's order is not
// the selection's: the casters write depth alone, so every order gives the same
// map.
@compute @workgroup_size(64)
fn gc_cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let cut = id.x % 2u;
    let k = id.x / 2u;
    if (k >= min(gc_cuts[cut * 5u + 1u], gc.capacity)) {
        return;
    }
    let tuft_id = gc_ids[cut * gc.capacity + k];
    // (the vertex stage draws nothing for an id past the roots)
    if (tuft_id >= arrayLength(&lb_tufts)) {
        return;
    }
    let tuft = lb_tufts[tuft_id];
    let radius = gc_reach(tuft, frame.cam_pos.xyz, skyu.wind, lb_bend);
    for (var page = 0u; page < 8u; page = page + 1u) {
        if ((gc.pages & (1u << page)) == 0u) {
            continue;
        }
        let vp = gc_views[3u + page].vp;
        let row_x = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
        let row_y = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
        if (gc_meets(tuft.pos_h.xyz, radius, row_x, row_y)) {
            let list = page * 2u + cut;
            let at = atomicAdd(&gc_out_cmds[list * 5u + 1u], 1u);
            gc_out_ids[list * gc.capacity + at] = tuft_id;
        }
    }
}
