// Earth visibility adapter. A probe's numeric code is exact in f32 for a
// viewport up to 16384 pixels per axis: at most 1024² row-major bases and
// four corner flags, hence (1024² - 1) * 16 + 15 = 16777215. Zero has
// no transferable support; the receiver retains its own temporal sample.
fn lp_pack(base: vec2u, mask: u32, size: vec2u) -> f32 {
    if (mask == 0u || mask > 15u || any(size == vec2u(0u)) || any(size > vec2u(16384u))) { return 0.; }
    let grid = (size + 15u) / 16u;
    if (any(base >= grid)) { return 0.; }
    return f32((base.y * grid.x + base.x) * 16u + mask);
}


// Full-resolution ownership, packed separately from the exact 24-bit
// probe key. No component relies on bitcast subnormals or half storage.
fn lp_footprint(hp: vec2u, size: vec2u) -> vec2u {
    let half_extent = max(size / 2u, vec2u(1u));
    return select(vec2u(2u), size - 2u * hp, hp + 1u >= half_extent);
}

fn lp_owns(owners: f32, pixel: vec2u, size: vec2u) -> bool {
    if (any(pixel >= size) || !(owners >= 1. && owners <= 511. && floor(owners) == owners)) { return false; }
    let hp = min(pixel / 2u, max(size / 2u, vec2u(1u)) - 1u);
    let sub = pixel - 2u * hp;
    let bits = u32(owners);
    return (bits & 1u) != 0u && (bits & (1u << (sub.x + 3u * sub.y))) != 0u;
}

// Replicated corners refer to the same last tile. Collapse before
// comparing so an east neighbor cannot wrap into the next row.
fn lp_bits(mask: u32, at: vec2u, grid: vec2u) -> u32 {
    var m = mask & 15u;
    if (at.x + 1u == grid.x) { m = (m | (m >> 1u)) & 5u; }
    if (at.y + 1u == grid.y) { m = (m | (m >> 2u)) & 3u; }
    return (m & 3u) | ((m & 12u) << 1u);
}

// Sharing a verified donor establishes a connected path, not direct
// pairwise visibility around a corner. Only same-frame keys are comparable.
fn lp_common(a: f32, b: f32, size: vec2u) -> bool {
    if (any(size == vec2u(0u)) || any(size > vec2u(16384u))) { return false; }
    let grid = (size + 15u) / 16u;
    let pair = vec2f(a, b);
    if (!(all(pair > vec2f(0.)) && all(pair < vec2f(f32(grid.x * grid.y * 16u))) &&
        all(floor(pair) == pair))) { return false; }
    let keys = vec2u(pair);
    let bases = keys >> vec2u(4u);
    let p = vec2u(bases.x % grid.x, bases.x / grid.x);
    let q = vec2u(bases.y % grid.x, bases.y / grid.x);
    let lo = min(p, q);
    if (any(max(p, q) - lo > vec2u(1u))) { return false; }
    // Align the two adjacent 2x2 masks in a common 3x3 grid.
    let left = lp_bits(keys.x, p, grid) << (p.x - lo.x + 3u * (p.y - lo.y));
    let right = lp_bits(keys.y, q, grid) << (q.x - lo.x + 3u * (q.y - lo.y));
    return (left & right) != 0u;
}
