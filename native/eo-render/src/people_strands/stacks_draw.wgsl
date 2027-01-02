// (`--strand-stacks`, stacks.rs) The measured scalp's fragments recorded and shaded apart.
// Appended to the strands' draw module: it uses its vertex function and its radiance.
//
// 1. `strand_stack_cull_cs` keeps the triangles that may own a fragment.
// 2. `strand_stack_vs` / `strand_stack_fs` rasterise them with the ordered draw's state and record
//    each fragment's interpolants instead of shading it.
// 3. (stacks.wgsl puts every pixel's records in draw order.)
// 4. `strand_texel_vs` / `strand_texel_fs` shade one record per texel.

struct StrandRecord {
    world: vec3<f32>,
    alpha: f32,
    // As interpolated, not unit length.
    tan: vec3<f32>,
    optics: u32,
    color: vec3<f32>,
    // As the depth test took it.
    depth: f32,
};

struct StackSize {
    // The target's.
    x: u32,
    y: u32,
    // Sections drawn, and records one list holds.
    sections: u32,
    list: u32,
    // (`--strand-spread`) Layers of the record pass, and the longest side of a head in pixels
    // that still uses them all.
    layers: u32,
    reach: u32,
};
@group(3) @binding(0) var<uniform> sk_size: StackSize;
@group(3) @binding(1) var<storage, read> sk_stream: array<u32>;
@group(3) @binding(2) var<storage, read_write> sk_found: array<u32>;
@group(3) @binding(3) var<storage, read_write> sk_draw: array<atomic<u32>>;
@group(3) @binding(4) var sk_depth: texture_depth_2d;
@group(3) @binding(5) var<storage, read> sk_kept: array<u32>;
@group(3) @binding(6) var<storage, read_write> sk_counts: array<atomic<u32>>;
@group(3) @binding(7) var<storage, read_write> sk_tags: array<vec2<u32>>;
@group(3) @binding(8) var<storage, read_write> sk_records: array<StrandRecord>;
@group(3) @binding(9) var<storage, read_write> sk_pixels: array<atomic<u32>>;
@group(3) @binding(10) var<storage, read> sk_args: array<u32>;
@group(3) @binding(11) var<storage, read> sk_shade: array<StrandRecord>;
@group(3) @binding(12) var<storage, read> sk_sorted: array<u32>;
// (`--strand-record-early`) The depth the records were tested against, and their tags again.
@group(3) @binding(13) var sk_then: texture_depth_2d;
@group(3) @binding(14) var<storage, read> sk_at: array<vec2<u32>>;
// (`--strand-spread`) `sk_draw` for the vertices.
@group(3) @binding(15) var<storage, read> sk_spread: array<u32>;

// ---- 1. Triangles that may own a fragment.
// A pixel centre this far outside a triangle still counts as inside: the raster snaps
// vertices to its own grid, and this module may round a position differently.
const SK_MARGIN: f32 = 0.125;
// Depth is near / w: 0.01 % is 0.2 mm at 2 m, far above any rounding.
const SK_NEARER: f32 = 1.0001;

var<workgroup> sk_masks: array<u32, 64>;
var<workgroup> sk_first: u32;

// Pixels that the kept triangles may cover.
var<private> sk_low: vec2<f32> = vec2<f32>(65536.0);
var<private> sk_high: vec2<f32> = vec2<f32>(-1.0);

fn sk_keep(first: vec2<f32>, last: vec2<f32>) -> bool {
    sk_low = min(sk_low, first);
    sk_high = max(sk_high, last);
    return true;
}

fn sk_outside(a: vec2<f32>, b: vec2<f32>, turn: f32, at: vec2<f32>) -> bool {
    let edge = b - a;
    let to = at - a;
    let reach = length(edge);
    // Without a direction the edge excludes nothing.
    return reach > 1e-4 && turn * (edge.x * to.y - edge.y * to.x) < -SK_MARGIN * reach;
}

fn sk_may_cover(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>) -> bool {
    let depth = vec3<f32>(a.z / a.w, b.z / b.w, c.z / c.w);
    let size = vec2<f32>(f32(sk_size.x), f32(sk_size.y));
    // The raster clips what crosses the near plane.
    if (!(min(a.w, min(b.w, c.w)) > 0.0) || !(max(depth.x, max(depth.y, depth.z)) < 0.999)) {
        return sk_keep(vec2<f32>(0.0), size - 1.0);
    }
    let p = (a.xy / a.w * vec2<f32>(0.5, -0.5) + 0.5) * size;
    let q = (b.xy / b.w * vec2<f32>(0.5, -0.5) + 0.5) * size;
    let r = (c.xy / c.w * vec2<f32>(0.5, -0.5) + 0.5) * size;
    let first = max(ceil(min(p, min(q, r)) - SK_MARGIN - 0.5), vec2<f32>(0.0));
    let last = min(floor(max(p, max(q, r)) + SK_MARGIN - 0.5), size - 1.0);
    if (!all(first <= last)) {
        return false;
    }
    // Close shafts are long; testing them pixel by pixel would not pay.
    if (any(last - first > vec2<f32>(7.0))) {
        return sk_keep(first, last);
    }
    let area = (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
    let turn = select(-1.0, 1.0, area > 0.0);
    let thin = abs(area) < 1e-3;
    let nearest = max(depth.x, max(depth.y, depth.z)) * SK_NEARER;
    for (var y = first.y; y <= last.y; y += 1.0) {
        for (var x = first.x; x <= last.x; x += 1.0) {
            let at = vec2<f32>(x, y) + 0.5;
            if (!thin && (sk_outside(p, q, turn, at) || sk_outside(q, r, turn, at) || sk_outside(r, p, turn, at))) {
                continue;
            }
            if (nearest >= textureLoad(sk_depth, vec2<i32>(i32(x), i32(y)), 0)) {
                return sk_keep(first, last);
            }
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn strand_stack_cull_cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    sk_cull(id.x, lane);
}

fn sk_cull(at_section: u32, lane: u32) {
    var mask = 0u;
    if (at_section == 0u) {
        // One instance; the vertices are counted below.
        atomicStore(&sk_draw[1], 1u);
    }
    if (at_section < sk_size.sections) {
        let word = sk_stream[at_section];
        let job = word >> 24u;
        let part = word & 3u;
        let first = ((word & 0xffffffu) >> 2u) * 15u + part * 4u;
        var left = strand_vertex(first * 6u, job, true).clip;
        var right = strand_vertex(first * 6u + 1u, job, true).clip;
        // Corners of a quad: 0 start left, 1 start right, 2 end left, 5 end right.
        for (var q = 0u; q < select(4u, 3u, part == 3u); q++) {
            let quad = (first + q) * 6u;
            let left_end = strand_vertex(quad + 2u, job, true).clip;
            let right_end = strand_vertex(quad + 5u, job, true).clip;
            mask |= select(0u, 1u, sk_may_cover(left, right, left_end)) << (2u * q);
            mask |= select(0u, 2u, sk_may_cover(left_end, right, right_end)) << (2u * q);
            left = left_end;
            right = right_end;
        }
    }
    sk_masks[lane] = mask;
    workgroupBarrier();
    var before = 0u;
    for (var i = 0u; i < lane; i++) {
        before += countOneBits(sk_masks[i]);
    }
    if (lane == 63u) {
        let n = before + countOneBits(mask);
        if (n > 0u) {
            sk_first = atomicAdd(&sk_draw[0], 3u * n) / 3u;
        }
    }
    workgroupBarrier();
    var at = sk_first + before;
    for (var left = mask; left != 0u; left &= left - 1u) {
        sk_found[at] = at_section * 8u + firstTrailingBit(left);
        at++;
    }
}

// (`--strand-spread`) A head is small on the screen and holds a million fragments: few tiles, so
// few GPU cores, record them all. Here the same triangles are drawn in turn into the layers of
// one target, so there are as many tiles more. Each layer tests against its own copy of the
// scene's depth, filled over the kept triangles' pixels first. The list's order is no matter.
//
// Words of `sk_draw`: 0 to 3 draw the records, 4 to 7 fill the depth (one instance a layer),
// 8 to 11 hold the pixels to fill, counted from the target's right and lower edge and from its
// left and upper one, so that zero is none.
var<workgroup> sk_lows: array<vec2<f32>, 64>;
var<workgroup> sk_highs: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn strand_spread_cull_cs(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    sk_cull(id.x, lane);
    sk_lows[lane] = sk_low;
    sk_highs[lane] = sk_high;
    workgroupBarrier();
    if (lane != 0u) {
        return;
    }
    var low = sk_lows[0];
    var high = sk_highs[0];
    for (var i = 1u; i < 64u; i++) {
        low = min(low, sk_lows[i]);
        high = max(high, sk_highs[i]);
    }
    if (high.x >= low.x) {
        atomicMax(&sk_draw[8], sk_size.x - u32(low.x));
        atomicMax(&sk_draw[9], sk_size.y - u32(low.y));
        atomicMax(&sk_draw[10], u32(high.x) + 1u);
        atomicMax(&sk_draw[11], u32(high.y) + 1u);
    }
}

@compute @workgroup_size(1)
fn strand_spread_plan_cs() {
    if (atomicLoad(&sk_draw[0]) == 0u) {
        return;
    }
    let wide = atomicLoad(&sk_draw[8]) + atomicLoad(&sk_draw[10]) - sk_size.x;
    let high = atomicLoad(&sk_draw[9]) + atomicLoad(&sk_draw[11]) - sk_size.y;
    // A head that covers many tiles gains nothing from more of them.
    atomicStore(&sk_draw[4], 6u);
    atomicStore(&sk_draw[5], select(1u, sk_size.layers, max(wide, high) <= sk_size.reach));
}

// ---- 2. Their fragments, recorded.
struct StackVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_t: vec4<f32>,
    @location(1) tan_edge: vec4<f32>,
    @location(2) color_cov: vec4<f32>,
    @location(3) @interpolate(flat) smeta: vec4<u32>,
    // Place in the ordered draw: instance * 8 + triangle.
    @location(4) @interpolate(flat) place: u32,
};

@vertex
fn strand_stack_vs(@builtin(vertex_index) vi: u32) -> StackVertOut {
    return sk_vertex(vi);
}

fn sk_vertex(vi: u32) -> StackVertOut {
    let place = sk_kept[vi / 3u];
    let word = sk_stream[place >> 3u];
    let first = ((word & 0xffffffu) >> 2u) * 15u + (word & 3u) * 4u;
    let v = strand_vertex((first + ((place >> 1u) & 3u)) * 6u + (place & 1u) * 3u + vi % 3u, word >> 24u, true);
    var out: StackVertOut;
    out.clip = v.clip;
    out.world_t = v.world_t;
    out.tan_edge = v.tan_edge;
    out.color_cov = v.color_cov;
    out.smeta = v.smeta;
    out.place = place;
    return out;
}

struct SpreadVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_t: vec4<f32>,
    @location(1) tan_edge: vec4<f32>,
    @location(2) color_cov: vec4<f32>,
    @location(3) @interpolate(flat) smeta: vec4<u32>,
    @location(4) @interpolate(flat) place: u32,
    // The Metal backend takes it for the layer (`[layer-at-15]`).
    @location(15) @interpolate(flat) layer: u32,
};

@vertex
fn strand_spread_vs(@builtin(vertex_index) vi: u32) -> SpreadVertOut {
    let v = sk_vertex(vi);
    return SpreadVertOut(v.clip, v.world_t, v.tan_edge, v.color_cov, v.smeta, v.place, (vi / 3u) % sk_spread[5]);
}

struct FillVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(15) @interpolate(flat) layer: u32,
};

@vertex
fn strand_fill_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) layer: u32) -> FillVertOut {
    let right = vi == 1u || vi == 4u || vi == 5u;
    let below = vi == 2u || vi == 3u || vi == 5u;
    let size = vec2<f32>(f32(sk_size.x), f32(sk_size.y));
    // A pixel more on each side than the kept triangles reach.
    let low = size - vec2<f32>(f32(sk_spread[8]), f32(sk_spread[9])) - 1.0;
    let high = vec2<f32>(f32(sk_spread[10]), f32(sk_spread[11])) + 1.0;
    let at = select(low, high, vec2<bool>(right, below)) / size;
    return FillVertOut(vec4<f32>(at.x * 2.0 - 1.0, 1.0 - at.y * 2.0, 0.0, 1.0), layer);
}

@fragment
fn strand_fill_fs(@builtin(position) at: vec4<f32>) -> @builtin(frag_depth) f32 {
    return textureLoad(sk_depth, vec2<i32>(at.xy), 0);
}

@fragment
fn strand_stack_fs(in: StackVertOut) {
    // The coverage `strand_shade` gives a measured fragment, and the discards of `strand_fringe_eval`.
    let radius = in.color_cov.a;
    let dx = abs(in.tan_edge.w) * (radius + 0.5);
    let alpha = max(0.0, min(0.5, dx + radius) - max(-0.5, dx - radius));
    if (alpha <= 0.0 || alpha >= 0.99) {
        return;
    }
    // A list for each place in an 8 x 8 block: neighbours do not queue for one counter.
    let at = vec2<u32>(in.clip.xy);
    let list = (at.x & 7u) | ((at.y & 7u) << 3u);
    let n = atomicAdd(&sk_counts[list * SK_COUNTER_STRIDE], 1u);
    if (n >= sk_size.list) {
        return;
    }
    // Store the 64 lanes of one tile together. Edge tiles have empty
    // padding, so the scan never mixes two partial rows of hair.
    let tile = (at.y >> 3u) * ((sk_size.x + 7u) >> 3u) + (at.x >> 3u);
    let pixel = tile * SK_LISTS + list;
    atomicAdd(&sk_pixels[pixel], 1u);
    let i = list * sk_size.list + n;
    sk_tags[i] = vec2<u32>(pixel, in.place);
    sk_records[i] = StrandRecord(in.world_t.xyz, alpha, in.tan_edge.xyz, in.smeta.z, in.color_cov.rgb, in.clip.z);
}

// ---- 4. One record per texel, in the order they will be blended.
@vertex
fn strand_texel_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let rows = (sk_args[SK_TOTAL] + SK_WIDTH - 1u) / SK_WIDTH;
    let right = vi == 1u || vi == 4u || vi == 5u;
    let below = vi == 2u || vi == 3u || vi == 5u;
    return vec4<f32>(select(-1.0, 1.0, right), select(1.0, 1.0 - 2.0 * f32(rows) / f32(SK_ROWS), below), 0.0, 1.0);
}

@fragment
fn strand_texel_fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let slot = u32(at.y) * SK_WIDTH + u32(at.x);
    if (slot >= sk_args[SK_TOTAL]) {
        return vec4<f32>(0.0);
    }
    return strand_record_radiance(sk_shade[sk_sorted[slot]]);
}

// The same for records made before the last draws (`--strand-record-early`): what those draws hid
// gets no coverage, which leaves the blended colour as it is.
@fragment
fn strand_texel_early_fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let slot = u32(at.y) * SK_WIDTH + u32(at.x);
    if (slot >= sk_args[SK_TOTAL]) {
        return vec4<f32>(0.0);
    }
    let i = sk_sorted[slot];
    let pixel = sk_at[i].x;
    let tile = pixel / SK_LISTS;
    let cols = (sk_size.x + 7u) >> 3u;
    let place = vec2<i32>(vec2u(tile % cols, tile / cols) * 8u + vec2u(pixel & 7u, (pixel >> 3u) & 7u));
    let now = textureLoad(sk_depth, place, 0);
    // Where nothing was drawn since, the raster's own test stands.
    if (now != textureLoad(sk_then, place, 0) && sk_shade[i].depth < now) {
        return vec4<f32>(0.0);
    }
    return strand_record_radiance(sk_shade[i]);
}

fn strand_record_radiance(r: StrandRecord) -> vec4<f32> {
    let tan = normalize(r.tan);
    let v = normalize(hframe.cam_pos.xyz - r.world);
    // Only the measured draw matching the live DOM slot can record a stack.
    let dom = h_strand_dom_u.params.z;
    var portrait = false;
    if (dom >= 2.0 && dom < 2.0 + f32(arrayLength(&h_instances))) {
        // The deferred fragment needs the same bounce owner as the ordered draw.
        let slot = hero_slot(u32(dom) - 2u);
        portrait = hero_is_portrait(h_instances[slot].rig_info.y);
    }
    return vec4<f32>(strand_measured_radiance(r.world, tan, v, r.color, unpack2x16unorm(r.optics), portrait), r.alpha);
}
