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

// A lookup asks once for the page it wanted, whichever page serves it.
// (specialization.rs and visible.rs replace these lines as they stand.)
fn vt_vote(id: u32, entry: u32, mip: u32, level: u32) {
        if (mip == level) {
            atomicAdd(&vt_materials.counts[id], 1u);
            if (entry == 0u) { atomicAdd(&vt_materials.counts[VT_COUNT], 1u); }
        }
}

// (`--vt-resolved-table`; virtual_texture/resolved.rs) The page of `uv` at a mip.
fn vt_page(layer: i32, uv: vec2f, level: u32) -> u32 {
    let base = u32(layer - VT_BASE) * VT_PAGES + VT_FINE;
    if (level >= VT_TAIL) { return base + level - VT_TAIL; }
    let side = u32(VT_SIDE) >> level;
    let grid = side / VT_TILE;
    let cell = min(vec2u(fract(uv) * f32(side)) / VT_TILE, vec2u(grid - 1u));
    // The finer pages before this mip's: four times (grid * grid - 1) / 3.
    return base - (((VT_FINE / 4u) >> (2u * level)) * 4u) + cell.y * grid + cell.x;
}
// Its word names the page that serves it, and has this bit when that is itself.
const VT_RESIDENT: u32 = 0x800000u;
fn vt_address(word: u32, uv: vec2f) -> VtAddress {
    let mip = VT_LAST - ((word >> 19u) & 15u);
    let side = u32(VT_SIDE) >> mip;
    let pos = fract(uv) * f32(side);
    let cell = min(vec2u(pos) / VT_TILE, vec2u(max(side / VT_TILE, 1u) - 1u));
    let extra = VT_EXTRA_LEVEL && (word & 0x40000u) != 0u;
    let atlas_side = select(VT_SIDE, VT_SIDE * 0.5, extra);
    let corner = vec2u(word & 31u, (word >> 5u) & 31u) * VT_PITCH + VT_GUTTER;
    let local = pos - vec2f(cell * VT_TILE);
    return VtAddress((vec2f(corner) + local) / atlas_side, f32(side) / atlas_side,
                     VT_BASE + i32((word >> 10u) & 255u), select(0., 1., extra), mip);
}

// Resolve the requested mip, then walk towards a pinned ancestor. Recompute
// local UV from the original chart at each level (also for negative repeats).
fn vt_lookup(layer: i32, uv: vec2f, level: u32) -> VtAddress {
    if (VT_RESOLVED) {
        let id = vt_page(layer, uv, level);
        let word = vt_materials.pages[id];
        vt_vote(id, word & VT_RESIDENT, level, level);
        return vt_address(word, uv);
    }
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
        vt_vote(id, entry, mip, level);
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

// Where a sample of the footprint lies, `offset` of its span from the middle.
fn vt_at(address: VtAddress, filter_info: VtFilter, offset: f32) -> vec2f {
    return address.uv + filter_info.span * (address.scale * offset);
}

fn vt_level(tex: texture_2d_array<f32>, address: VtAddress, filter_info: VtFilter) -> vec4f {
    var sum = vec4f(0.);
    let inv = 1. / f32(filter_info.taps);
    for (var i = 0u; i < filter_info.taps; i++) {
        let offset = (f32(i) + .5) * inv - .5;
        sum += textureSampleLevel(tex, cc0_samp, vt_at(address, filter_info, offset), address.slice, address.atlas_level);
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
    if (VT_RESOLVED) {
        // Neither read waits for the other. The same votes, low then high.
        let a = vt_page(layer, uv, lo);
        let b = vt_page(layer, uv, hi);
        let x = vt_materials.pages[a];
        let y = vt_materials.pages[b];
        vt_vote(a, x & VT_RESIDENT, lo, lo);
        if (hi != lo) { vt_vote(b, y & VT_RESIDENT, hi, hi); }
        pair.lo = vt_address(x, uv);
        pair.hi = vt_address(y, uv);
        return pair;
    }
    for (var level = lo; level <= hi; level++) {
        let address = vt_lookup(layer, uv, level);
        if (level == lo) { pair.lo = address; }
        pair.hi = address;
    }
    return pair;
}
fn vt_map(tex: texture_2d_array<f32>, pair: VtPair) -> vec4f {
    if (VT_RESOLVED) { return vt_map_together(tex, pair); }
    let a = vt_level(tex, pair.lo, pair.f);
    if (pair.lo.virtual_level == pair.hi.virtual_level) { return a; }
    return mix(a, vt_level(tex, pair.hi, pair.f), fract(pair.f.lod));
}

// (`--vt-resolved-table`) Both mips of two anisotropic samples at a time, so
// that many reads are under way together. Each mip's sum keeps its order.
fn vt_map_together(tex: texture_2d_array<f32>, pair: VtPair) -> vec4f {
    let f = pair.f;
    let inv = 1. / f32(f.taps);
    var lo = vec4f(0.);
    var hi = vec4f(0.);
    for (var i = 0u; i < f.taps; i += 2u) {
        let first = (f32(i) + .5) * inv - .5;
        let a = textureSampleLevel(tex, cc0_samp, vt_at(pair.lo, f, first), pair.lo.slice, pair.lo.atlas_level);
        let b = textureSampleLevel(tex, cc0_samp, vt_at(pair.hi, f, first), pair.hi.slice, pair.hi.atlas_level);
        var c = vec4f(0.);
        var d = vec4f(0.);
        if (i + 1u < f.taps) {
            let second = (f32(i + 1u) + .5) * inv - .5;
            c = textureSampleLevel(tex, cc0_samp, vt_at(pair.lo, f, second), pair.lo.slice, pair.lo.atlas_level);
            d = textureSampleLevel(tex, cc0_samp, vt_at(pair.hi, f, second), pair.hi.slice, pair.hi.atlas_level);
        }
        lo = (lo + a) + c;
        hi = (hi + b) + d;
    }
    if (pair.lo.virtual_level == pair.hi.virtual_level) { return lo * inv; }
    return mix(lo * inv, hi * inv, fract(f.lod));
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
        let st = vt_at(address, f, offset);
        sum.alb += textureSampleLevel(cc0_albedo, cc0_samp, st, address.slice, address.atlas_level);
        sum.normal += textureSampleLevel(cc0_normal, cc0_samp, st, address.slice, address.atlas_level).xy;
        sum.rhm += textureSampleLevel(cc0_rhm, cc0_samp, st, address.slice, address.atlas_level);
    }
    return VtMaterial(sum.alb * inv, sum.normal * inv, sum.rhm * inv);
}
fn vt_material_at(address: VtAddress, f: VtFilter, offset: f32) -> VtMaterial {
    let st = vt_at(address, f, offset);
    return VtMaterial(textureSampleLevel(cc0_albedo, cc0_samp, st, address.slice, address.atlas_level),
                      textureSampleLevel(cc0_normal, cc0_samp, st, address.slice, address.atlas_level).xy,
                      textureSampleLevel(cc0_rhm, cc0_samp, st, address.slice, address.atlas_level));
}
// `vt_map_together` for all three maps.
fn vt_material_together(pair: VtPair) -> VtMaterial {
    let f = pair.f;
    let inv = 1. / f32(f.taps);
    var lo: VtMaterial;
    var hi: VtMaterial;
    for (var i = 0u; i < f.taps; i += 2u) {
        let first = (f32(i) + .5) * inv - .5;
        let a = vt_material_at(pair.lo, f, first);
        let b = vt_material_at(pair.hi, f, first);
        var c: VtMaterial;
        var d: VtMaterial;
        if (i + 1u < f.taps) {
            let second = (f32(i + 1u) + .5) * inv - .5;
            c = vt_material_at(pair.lo, f, second);
            d = vt_material_at(pair.hi, f, second);
        }
        lo = VtMaterial((lo.alb + a.alb) + c.alb, (lo.normal + a.normal) + c.normal, (lo.rhm + a.rhm) + c.rhm);
        hi = VtMaterial((hi.alb + b.alb) + d.alb, (hi.normal + b.normal) + d.normal, (hi.rhm + b.rhm) + d.rhm);
    }
    var m = VtMaterial(lo.alb * inv, lo.normal * inv, lo.rhm * inv);
    if (pair.lo.virtual_level != pair.hi.virtual_level) {
        let w = fract(f.lod);
        m = VtMaterial(mix(m.alb, hi.alb * inv, w), mix(m.normal, hi.normal * inv, w), mix(m.rhm, hi.rhm * inv, w));
    }
    return m;
}
fn vt_tap(uv: vec2f, dx: vec2f, dy: vec2f, layer: i32) -> Cc0Tap {
    let pair = vt_pair(layer, uv, vt_filter(dx, dy));
    var m: VtMaterial;
    if (VT_RESOLVED) {
        m = vt_material_together(pair);
    } else {
        m = vt_material_level(pair.lo, pair.f);
        if (pair.lo.virtual_level != pair.hi.virtual_level) {
            let b = vt_material_level(pair.hi, pair.f);
            let w = fract(pair.f.lod);
            m.alb = mix(m.alb, b.alb, w);
            m.normal = mix(m.normal, b.normal, w);
            m.rhm = mix(m.rhm, b.rhm, w);
        }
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
