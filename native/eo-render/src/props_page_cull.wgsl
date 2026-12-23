// (`--posed-page-cull`) Appended to props_caster_bound.wgsl. For each virtual sun
// page, cascade 0's prop commands with only the instances that can reach the
// page's XY. The commands keep their slots, and each instance list its order
// (the maps hold depth alone, so order could not change them either).

struct PcInstance {
    pos: vec3<f32>,
    yaw: f32,
    scale: vec3<f32>,
    model: u32,
    variant: u32,
    lamp: u32,
    slope: f32,
    pad: u32,
}
// a model's mesh box, largest sway weight and flags (1: may be culled, 2: a palm)
struct PcModel {
    lo: vec3<f32>,
    wmax: f32,
    hi: vec3<f32>,
    flags: u32,
}
struct PcParams {
    wind: vec4<f32>,
    ws: f32,
    rain: f32,
    mode: u32,
    pages: u32,
    meshes: u32,
    cap: u32,
    models: u32,
    pad: u32,
}
struct PcView {
    vp: mat4x4<f32>,
    pad: array<vec4<f32>, 12>,
}

@group(0) @binding(0) var<uniform> pc: PcParams;
@group(0) @binding(1) var<storage, read> pc_instances: array<PcInstance>;
@group(0) @binding(2) var<storage, read> pc_visible: array<u32>;
@group(0) @binding(3) var<storage, read> pc_cmds: array<u32>;
@group(0) @binding(4) var<storage, read> pc_models: array<PcModel>;
@group(0) @binding(5) var<uniform> pc_views: array<PcView, 11>;
@group(0) @binding(6) var<storage, read_write> pc_out_cmds: array<u32>;
@group(0) @binding(7) var<storage, read_write> pc_out_visible: array<u32>;

// Whether the instance's box, grown by the vertex stage's reach, meets the page.
// `row_x` and `row_y` are the page matrix's first two rows.
fn pc_meets(pos: vec3<f32>, yaw: f32, scale: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, reach: vec2<f32>, row_x: vec4<f32>, row_y: vec4<f32>) -> bool {
    let c = (lo + hi) * 0.5 * scale;
    let e = (hi - lo) * 0.5 * abs(scale);
    let s = sin(yaw);
    let k = cos(yaw);
    let center = pos + vec3<f32>(c.x * k + c.z * s, c.y, -c.x * s + c.z * k);
    // 5 cm of slack for rounding
    let extent = vec3<f32>(abs(k) * e.x + abs(s) * e.z + reach.x + 0.05, e.y + reach.y + 0.05, abs(s) * e.x + abs(k) * e.z + reach.x + 0.05);
    let p = vec2<f32>(dot(row_x.xyz, center) + row_x.w, dot(row_y.xyz, center) + row_y.w);
    let r = vec2<f32>(dot(abs(row_x.xyz), extent), dot(abs(row_y.xyz), extent));
    // (false for a non-finite value too: it is kept)
    return !(abs(p.x) > 1.001 + r.x) && !(abs(p.y) > 1.001 + r.y);
}

@compute @workgroup_size(64)
fn pc_cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = pc.meshes;
    let n = id.x;
    if (n >= m * 16u) {
        return;
    }
    let page = n / (m * 2u);
    let part = (n / m) % 2u;
    let slot = n % m;
    if ((pc.pages & (1u << page)) == 0u) {
        return;
    }
    // cascade 0's lists are 2 (opaque) and 3 (cut)
    let from = ((2u + part) * m + slot) * 5u;
    let instances = pc_cmds[from + 1u];
    let first = pc_cmds[from + 4u];
    if (instances == 0u || first < pc.cap) {
        return;
    }
    let vp = pc_views[3u + page].vp;
    let row_x = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let row_y = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let base = page * pc.cap + first - pc.cap;
    var out = 0u;
    for (var j = 0u; j < instances; j++) {
        let word = pc_visible[first + j];
        let i = pc_instances[word & 0x1ffffu];
        var keep = true;
        if (i.model < pc.models && i.lamp != 0x4c4f4f53u) {
            let b = pc_models[i.model];
            if ((b.flags & 1u) != 0u) {
                let gain = select(1.0, 1.32, (b.flags & 2u) != 0u);
                let reach = pr_caster_reach(b.wmax, i.scale.y, gain, pc.mode, pc.wind, pc.ws, pc.rain);
                keep = pc_meets(i.pos, i.yaw, i.scale, b.lo, b.hi, reach, row_x, row_y);
            }
        }
        if (keep) {
            pc_out_visible[base + out] = word;
            out++;
        }
    }
    let to = ((page * 2u + part) * m + slot) * 5u;
    pc_out_cmds[to] = pc_cmds[from];
    pc_out_cmds[to + 1u] = out;
    pc_out_cmds[to + 2u] = pc_cmds[from + 2u];
    pc_out_cmds[to + 3u] = pc_cmds[from + 3u];
    pc_out_cmds[to + 4u] = base;
}
