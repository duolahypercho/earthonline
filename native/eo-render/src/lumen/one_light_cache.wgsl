// (`--one-light-cache`; one_light_cache.rs) In the kernel that lights the listed misses: a
// ray that missed everything has the sky, so bit 2 keeps it from the world probes. While the
// bit is off the probes are asked as before, and what their answer does is counted.
// Behind the cells' tags, as bounce_by_ray.wgsl has them.
@group(2) @binding(32) var<storage, read_write> lh_tags: array<atomic<u32>>;
const OL_BITS: u32 = LH_CELLS + 1u;
const OL_MISSES: u32 = LH_CELLS + 6u;
const OL_ANSWERED: u32 = LH_CELLS + 7u;
const OL_SKY_LIGHT: u32 = LH_CELLS + 8u;   // luminance x 64, of the answered rays
const OL_TAP_LIGHT: u32 = LH_CELLS + 9u;   // and what they took instead

// Whether this missed ray asks the probes.
fn ol_asks() -> bool {
    atomicAdd(&lh_tags[OL_MISSES], 1u);
    return (atomicLoad(&lh_tags[OL_BITS]) & 2u) == 0u;
}

fn ol_count(sky: vec3f, tap: vec4f) {
    if (!(tap.w > 0.)) { return; }
    atomicAdd(&lh_tags[OL_ANSWERED], 1u);
    atomicAdd(&lh_tags[OL_SKY_LIGHT], u32(min(lk_luma(sky), 1000.) * 64.));
    atomicAdd(&lh_tags[OL_TAP_LIGHT], u32(min(lk_luma(lrc_apply(sky, tap)), 1000.) * 64.));
}
