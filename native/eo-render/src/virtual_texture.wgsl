// The prefix is present only on the VT specialization of binding 21.
// One page-table entry covers all three BC maps.
struct VtMaterials {
    counts: array<atomic<u32>, VT_COUNT + 2u>,
    pages: array<u32, VT_COUNT>,
    entries: array<vec4f>,
}
@group(0) @binding(21) var<storage, read_write> vt_materials: VtMaterials;
const VT_BASE: i32 = i32(CC0_MAT_LAYERS - VT_SET_COUNT);

fn vt_layer(layer: i32) -> bool {
    return layer >= VT_BASE && layer < i32(CC0_MAT_LAYERS);
}

struct VtAddress {
    uv: vec2f,
    scale: f32,
    slice: i32,
}

// Resolve the requested mip, then walk towards a pinned ancestor. Recompute
// local UV from the original chart at each level (also for negative repeats).
fn vt_lookup(layer: i32, uv: vec2f, level: u32) -> VtAddress {
    var mip = level;
    let base = u32(layer - VT_BASE) * VT_PAGES;
    var address: VtAddress;
    loop {
        let side = u32(VT_SIDE) >> mip;
        let pos = fract(uv) * f32(side);
        let grid = max(side / VT_TILE, 1u);
        let cell = min(vec2u(pos) / VT_TILE, vec2u(grid - 1u));
        var id = base + VT_FINE + mip - VT_TAIL;
        if (mip < VT_TAIL) {
            id = base + VT_FINE - ((grid * grid - 1u) / 3u) * 4u + cell.y * grid + cell.x;
        }
        let entry = vt_materials.pages[id];
        if (mip == level) {
            atomicAdd(&vt_materials.counts[id], 1u);
            if (entry == 0u) { atomicAdd(&vt_materials.counts[VT_COUNT], 1u); }
        }
        if (entry != 0u || mip == VT_LAST) {
            let slot = max(entry, 1u) - 1u;
            let local_slot = slot % (VT_GRID * VT_GRID);
            let slice = VT_BASE + i32(slot / (VT_GRID * VT_GRID));
            let corner = vec2u(local_slot % VT_GRID, local_slot / VT_GRID) * VT_PITCH + VT_GUTTER;
            let local = pos - vec2f(cell * VT_TILE);
            address = VtAddress((vec2f(corner) + local) / VT_SIDE, f32(side) / VT_SIDE, slice);
            break;
        }
        mip++;
    }
    return address;
}

// Bilinear at physical level zero. Derive the ellipse before wrapping or
// remapping UV. Up to 16 taps along its major axis, with the full footprint
// inside the repeated 16-texel guard even at the finer trilinear endpoint.
struct VtFilter {
    lod: f32,
    span: vec2f,
    taps: u32,
}
fn vt_filter(dx: vec2f, dy: vec2f) -> VtFilter {
    let x = dx * VT_SIDE;
    let y = dy * VT_SIDE;
    let a = dot(x, x);
    let b = dot(x, y);
    let c = dot(y, y);
    let major2 = 0.5 * (a + c + length(vec2f(a - c, 2. * b)));
    let major = sqrt(max(major2, 1.));
    let minor = abs(x.x * y.y - x.y * y.x) / major;
    let width = max(max(minor, major / 16.), 1.);
    let axis = select(vec2f(b, major2 - a), vec2f(major2 - c, b), a >= c);
    let unit = axis * inverseSqrt(max(dot(axis, axis), 1e-20));
    let lod = min(log2(width), f32(VT_LAST));
    let taps = u32(clamp(ceil(major / width), 1., 16.));
    let span = (dx * unit.x + dy * unit.y) * min(1., (16. * exp2(lod)) / major);
    return VtFilter(lod, span, taps);
}

fn vt_level(tex: texture_2d_array<f32>, address: VtAddress, filter_info: VtFilter) -> vec4f {
    var sum = vec4f(0.);
    let inv = 1. / f32(filter_info.taps);
    for (var i = 0u; i < filter_info.taps; i++) {
        let offset = (f32(i) + .5) * inv - .5;
        let uv = address.uv + filter_info.span * (address.scale * offset);
        sum += textureSampleLevel(tex, cc0_samp, uv, address.slice, 0.);
    }
    return sum * inv;
}

struct VtPair {
    lo: VtAddress,
    hi: VtAddress,
    f: VtFilter,
}
fn vt_pair(layer: i32, uv: vec2f, f: VtFilter) -> VtPair {
    let lo = vt_lookup(layer, uv, u32(f.lod));
    var hi = lo;
    if (fract(f.lod) > 0.) { hi = vt_lookup(layer, uv, u32(ceil(f.lod))); }
    return VtPair(lo, hi, f);
}
fn vt_map(tex: texture_2d_array<f32>, pair: VtPair) -> vec4f {
    let a = vt_level(tex, pair.lo, pair.f);
    if (pair.lo.scale == pair.hi.scale) { return a; }
    return mix(a, vt_level(tex, pair.hi, pair.f), fract(pair.f.lod));
}
fn vt_tap(uv: vec2f, dx: vec2f, dy: vec2f, layer: i32) -> Cc0Tap {
    let pair = vt_pair(layer, uv, vt_filter(dx, dy));
    var t: Cc0Tap;
    t.alb = vt_map(cc0_albedo, pair);
    t.n = vt_map(cc0_normal, pair).xy * 2. - 1.;
    let r = vt_map(cc0_rhm, pair);
    t.rough = r.x;
    t.ao = r.y;
    t.h = r.z;
    t.metal = r.w;
    return t;
}
