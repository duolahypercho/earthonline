// The light of the cell at a point, for who has a hit and no stored ray: the bounce ray of
// bounce_by_ray.wgsl, the reflections' hits and the floor bounce on close people
// (`--one-light-cache`). Read-only: nothing is made, nothing marked. hit_cache.rs
// `cell_lookup` puts the eye in place of BR_EYE and adds the cells' names before it.

// Behind the cells' tags: word 0 the mode (lab `bounce_by_ray`), word 1 the bits of
// `one_light_cache`, then the counts (bounce_by_ray.rs `NAMES`, in that order).
@group(2) @binding(32) var<storage, read_write> lh_tags: array<atomic<u32>>;
const BR_WORDS: u32 = LH_CELLS + 2u;
const BR_SIZES: u32 = 32u;
// `--one-light-cache` is launched (hit_cache.rs sets it): without it no size is tried or
// counted that `--bounce-by-ray` alone does not need.
const BR_ONE_LIGHT: bool = BR_LAUNCHED;

fn br_bits() -> u32 { return atomicLoad(&lh_tags[LH_CELLS + 1u]); }
fn br_tally(name: u32) { atomicAdd(&lh_tags[BR_WORDS + name], 1u); }

// The place of the cell of `key`.
fn br_place(key: vec2u) -> u32 {
    for (var i = 0u; i < LH_BUCKET; i++) {
        if (atomicLoad(&lh_tags[key.x + i]) == key.y) { return key.x + i; }
    }
    return LH_NONE;
}

// A cell with light for a hit at `p` that a ray along `d` reached after `t`. A cell is as
// wide as the ray that made it asked, which was not this one: after the size this ray would
// ask, the next coarser, the next finer and the one above. With bit 32 two more (four times
// finer and eight times coarser), but no coarser cell past a metre: one plane runs on under
// a wall, and only its size keeps a cell to its side of it.
fn br_cell(p: vec3f, n: vec3f, d: vec3f, t: f32, what: u32) -> u32 {
    let size = max(max(t * LH_RAY, distance(p, BR_EYE) * LH_EYE), LH_RAY_LEAST);
    let more = BR_ONE_LIGHT && (br_bits() & BR_SIZES) != 0u;
    let tries = select(4u, 6u, more);
    for (var k = 0u; k < tries; k++) {
        var wide = 1.;
        if (k == 1u) { wide = 2.; }
        if (k == 2u) { wide = .5; }
        if (k == 3u) { wide = 4.; }
        if (k == 4u) { wide = .25; }
        if (k == 5u) { wide = 8.; }
        if (more && wide > 1. && size * wide > max(size, 1.)) { continue; }
        let key = lh_key(p, n, size * wide, what, 0u);
        var slot = br_place(key);
        if (slot == LH_NONE) { continue; }
        var seen = lh_cells[slot].state & 255u;
        if (seen == LH_VIEW) {
            slot = br_place(lh_toward(key, d, LH_TOWARDS));
            if (slot == LH_NONE) { continue; }
            seen = lh_cells[slot].state & 255u;
        }
        if (seen != 0u && seen < LH_WATER) {
            if (BR_ONE_LIGHT) { br_tally(10u + k); }
            return slot;
        }
    }
    return LH_NONE;
}
