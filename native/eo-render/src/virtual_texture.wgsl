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

// Matched by the host before enabling the second physical level.
const VT_ATLAS_VERSION: u32 = 2u;

struct VtAddress {
    uv: vec2f,
    scale: f32,
    slice: i32,
    atlas_level: f32,
    virtual_level: u32,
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
            // The physical level only selects storage. Two virtual levels
            // can have equal atlas-space scales and still need blending.
            let extra = VT_EXTRA_LEVEL && slot >= VT_MIP_START;
            let atlas_grid = select(VT_GRID, VT_GRID / 2u, extra);
            let atlas_side = select(VT_SIDE, VT_SIDE * 0.5, extra);
            let index = slot - select(0u, VT_MIP_START, extra);
            let per_slice = atlas_grid * atlas_grid;
            let local_slot = index % per_slice;
            let slice = VT_BASE + i32(index / per_slice);
            let corner = vec2u(local_slot % atlas_grid, local_slot / atlas_grid) * VT_PITCH + VT_GUTTER;
            let local = pos - vec2f(cell * VT_TILE);
            address = VtAddress((vec2f(corner) + local) / atlas_side, f32(side) / atlas_side,
                                slice, select(0., 1., extra), mip);
            break;
        }
        mip++;
    }
    return address;
}

// Bilinear at the resolved physical level. Derive the ellipse before wrapping or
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
        sum += textureSampleLevel(tex, cc0_samp, uv, address.slice, address.atlas_level);
    }
    return sum * inv;
}

struct VtPair {
    lo: VtAddress,
    hi: VtAddress,
    f: VtFilter,
}
fn vt_pair(layer: i32, uv: vec2f, f: VtFilter) -> VtPair {
    // One lookup site keeps the inlined page walk small on Metal. The
    // feedback writer still votes low then high, once at integral LOD.
    let lo = u32(f.lod);
    let hi = select(lo, u32(ceil(f.lod)), fract(f.lod) > 0.);
    var pair: VtPair;
    pair.f = f;
    for (var level = lo; level <= hi; level++) {
        let address = vt_lookup(layer, uv, level);
        if (level == lo) { pair.lo = address; }
        pair.hi = address;
    }
    return pair;
}
fn vt_map(tex: texture_2d_array<f32>, pair: VtPair) -> vec4f {
    let a = vt_level(tex, pair.lo, pair.f);
    if (pair.lo.virtual_level == pair.hi.virtual_level) { return a; }
    return mix(a, vt_level(tex, pair.hi, pair.f), fract(pair.f.lod));
}

// A material tap uses the same footprint for all three maps. Step through
// the anisotropic samples together, retaining each sum's order, mip blend
// and the normal decode after filtering. Height-only taps keep vt_map.
struct VtMaterial {
    alb: vec4f,
    normal: vec2f,
    rhm: vec4f,
}
fn vt_material_level(address: VtAddress, f: VtFilter) -> VtMaterial {
    var sum: VtMaterial;
    let inv = 1. / f32(f.taps);
    for (var i = 0u; i < f.taps; i++) {
        let offset = (f32(i) + .5) * inv - .5;
        let st = address.uv + f.span * (address.scale * offset);
        sum.alb += textureSampleLevel(cc0_albedo, cc0_samp, st, address.slice, address.atlas_level);
        sum.normal += textureSampleLevel(cc0_normal, cc0_samp, st, address.slice, address.atlas_level).xy;
        sum.rhm += textureSampleLevel(cc0_rhm, cc0_samp, st, address.slice, address.atlas_level);
    }
    return VtMaterial(sum.alb * inv, sum.normal * inv, sum.rhm * inv);
}
fn vt_tap(uv: vec2f, dx: vec2f, dy: vec2f, layer: i32) -> Cc0Tap {
    let pair = vt_pair(layer, uv, vt_filter(dx, dy));
    var m = vt_material_level(pair.lo, pair.f);
    if (pair.lo.virtual_level != pair.hi.virtual_level) {
        let b = vt_material_level(pair.hi, pair.f);
        let w = fract(pair.f.lod);
        m.alb = mix(m.alb, b.alb, w);
        m.normal = mix(m.normal, b.normal, w);
        m.rhm = mix(m.rhm, b.rhm, w);
    }
    var t: Cc0Tap;
    t.alb = m.alb;
    t.n = m.normal * 2. - 1.;
    t.rough = m.rhm.x;
    t.ao = m.rhm.y;
    t.h = m.rhm.z;
    t.metal = m.rhm.w;
    return t;
}
