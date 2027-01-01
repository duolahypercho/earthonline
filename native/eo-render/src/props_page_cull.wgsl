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
// a model's mesh box, largest sway weight and flags (1: may be culled, 2: a palm,
// 4: a crown the instance may shape, 8: sheared by its ground, 16: leans)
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
    // the instances a repeated blade stream draws per visible word (1: none)
    repeats: u32,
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
// Per page the instances kept and left out, then four slot masks for
// the virtual sun receipt (opaque, cutout, evaluated, C0 cutout input).
@group(0) @binding(8) var<storage, read_write> pc_counts: array<atomic<u32>, 17>;

// The least and the largest of x * k over x in [a, b].
fn pc_span(a: f32, b: f32, k: f32) -> vec2<f32> {
    return vec2<f32>(min(a * k, b * k), max(a * k, b * k));
}

// Whether the instance's box, grown by the vertex stage's reach, meets the page.
// `crown` is the shaped crown's squeeze and tilt (props_instance.wgsl `pr_local`,
// zero for none), `shear` the ground's gradient and `lean` the trunk's (both
// `pr_world`, zero for none). `row_x` and `row_y` are the page matrix's first two
// rows.
fn pc_meets(pos: vec3<f32>, yaw: f32, scale: vec3<f32>, lo_in: vec3<f32>, hi_in: vec3<f32>, reach: vec2<f32>, crown: vec2<f32>, shear: vec2<f32>, lean: vec2<f32>, row_x: vec4<f32>, row_y: vec4<f32>) -> bool {
    var lo = lo_in;
    var hi = hi_in;
    if (crown.x != 0.0 || crown.y != 0.0) {
        let x = pc_span(lo.x, hi.x, 1.0 - abs(crown.x));
        let y = pc_span(lo.y, hi.y, crown.y * crown.x);
        lo.x = x.x + y.x;
        hi.x = x.y + y.y;
    }
    let c = (lo + hi) * 0.5 * scale;
    let e = (hi - lo) * 0.5 * abs(scale);
    let s = sin(yaw);
    let k = cos(yaw);
    var center = vec3<f32>(c.x * k + c.z * s, c.y, -c.x * s + c.z * k);
    var extent = vec3<f32>(abs(k) * e.x + abs(s) * e.z, e.y, abs(s) * e.x + abs(k) * e.z);
    // the shear and the lean are linear in the turned point
    let up = center.y;
    let tall = extent.y;
    center.y = center.y + shear.x * center.x + shear.y * center.z;
    extent.y = extent.y + abs(shear.x) * extent.x + abs(shear.y) * extent.z;
    center.x = center.x + lean.x * up;
    center.z = center.z + lean.y * up;
    extent.x = extent.x + abs(lean.x) * tall;
    extent.z = extent.z + abs(lean.y) * tall;
    center = center + pos;
    // 5 cm of slack for rounding
    extent = extent + vec3<f32>(reach.x + 0.05, reach.y + 0.05, reach.x + 0.05);
    let p = vec2<f32>(dot(row_x.xyz, center) + row_x.w, dot(row_y.xyz, center) + row_y.w);
    let r = vec2<f32>(dot(abs(row_x.xyz), extent), dot(abs(row_y.xyz), extent));
    // (false for a non-finite value too: it is kept)
    return !(abs(p.x) > 1.001 + r.x) && !(abs(p.y) > 1.001 + r.y);
}

// How far a blade stands off its bud (horizontal, vertical), metres: two 11-bit
// counts of millimetres above the model's flags, zero without bud words.
fn pc_blade(flags: u32) -> vec2<f32> {
    return vec2<f32>(f32((flags >> 8u) & 2047u), f32((flags >> 19u) & 2047u)) * 0.001;
}

// The C0 lists are independently compacted in mesh order, then zero
// filled (props_cull and props_offsets_large). Both parts of one mesh
// refer to the same visible words, even at different command slots.
// Undo blade repetition before comparing starts.
fn pc_stride(first: u32) -> u32 {
    return select(1u, pc.repeats, first >= 2u * pc.cap);
}

fn pc_find(part: u32, start: u32) -> u32 {
    var lo = 0u;
    var hi = pc.meshes;
    while (lo < hi) {
        let mid = lo + (hi - lo) / 2u;
        let at = ((2u + part) * pc.meshes + mid) * 5u;
        let first = pc_cmds[at + 4u];
        let word = first / pc_stride(first);
        if (pc_cmds[at + 1u] == 0u || word > start) {
            hi = mid;
        } else if (word < start) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return pc.meshes;
}

// Keep draw ranges, command slots and per-command diagnostics separate.
fn pc_emit(page: u32, part: u32, slot: u32, base: u32, out: u32, words: u32, repeats: u32) {
    let cmd_at = ((2u + part) * pc.meshes + slot) * 5u;
    atomicAdd(&pc_counts[page * 2u], out);
    atomicAdd(&pc_counts[page * 2u + 1u], words - out);
    if (pc_cmds[cmd_at] != 0u && words != 0u) {
        let kept = select(0u, 1u << (page + 8u * part), out != 0u);
        let cut_input = select(0u, 1u << (page + 24u), part == 1u);
        if ((kept | cut_input) != 0u) {
            atomicOr(&pc_counts[16], kept | cut_input);
        }
    }
    let to = ((page * 2u + part) * pc.meshes + slot) * 5u;
    pc_out_cmds[to] = pc_cmds[cmd_at];
    pc_out_cmds[to + 1u] = out * repeats;
    pc_out_cmds[to + 2u] = pc_cmds[cmd_at + 2u];
    pc_out_cmds[to + 3u] = pc_cmds[cmd_at + 3u];
    pc_out_cmds[to + 4u] = base * repeats;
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
    if (part == 0u && slot == 0u) {
        atomicOr(&pc_counts[16], 1u << (16u + page));
    }
    // cascade 0's lists are 2 (opaque) and 3 (cut)
    let cmd_at = ((2u + part) * m + slot) * 5u;
    let instances = pc_cmds[cmd_at + 1u];
    let first = pc_cmds[cmd_at + 4u];
    if (instances == 0u || first < pc.cap) {
        return;
    }
    // cascade 0's words lie in [cap, 2 cap); a repeated stream's start is that times the repeats
    let repeats = pc_stride(first);
    let start = first / repeats;
    // One writer per range. The cutout owns a mixed mesh so repeated
    // blades keep the entire C0 list for both draws. For ordinary meshes
    // pc_models bounds both parts, so a single page test covers both.
    let other = pc_find(1u - part, start);
    if (part == 0u && other < m) { return; }
    let words = instances / repeats;
    let vp = pc_views[3u + page].vp;
    let row_x = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let row_y = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let base = page * pc.cap + start - pc.cap;
    var out = 0u;
    for (var j = 0u; j < words; j++) {
        let word = pc_visible[start + j];
        let i = pc_instances[word & 0x1ffffu];
        var keep = true;
        // (a repeated stream is drawn whole)
        if (repeats == 1u && i.model < pc.models && i.lamp != 0x4c4f4f53u) {
            let b = pc_models[i.model];
            if ((b.flags & 1u) != 0u) {
                let gain = select(1.0, 1.32, (b.flags & 2u) != 0u);
                let reach = pr_caster_reach(b.wmax, i.scale.y, gain, pc.mode, pc.wind, pc.ws, pc.rain) + pc_blade(b.flags);
                // the instance's word of gradient, lean or crown (`pad`, two snorm16 of value / 4)
                let g = 4.0 * unpack2x16snorm(i.pad);
                let shaped = (b.flags & 4u) != 0u && (i.variant & 0x40000000u) != 0u;
                let crown = select(vec2<f32>(0.0), g, shaped);
                let shear = select(vec2<f32>(0.0), g, (b.flags & 8u) != 0u);
                let lean = select(vec2<f32>(0.0), g, (b.flags & 16u) != 0u && !shaped);
                keep = pc_meets(i.pos, i.yaw, i.scale, b.lo, b.hi, reach, crown, shear, lean, row_x, row_y);
            }
        }
        if (keep) {
            pc_out_visible[base + out] = word;
            out++;
        }
    }
    pc_emit(page, part, slot, base, out, words, repeats);
    if (other < m) {
        pc_emit(page, 0u, other, base, out, words, 1u);
    }
}
