// (`--one-light-cache`; one_light_cache.rs) In the kernel that lights the listed misses: a
// ray that missed everything has the sky, so bit 2 keeps it from the world probes. While the
// bit is off the probes are asked as before, and what their answer does is counted.
// cell_lookup.wgsl declares the tags where the bounce ray is in the same set of kernels;
// this kernel has its own declaration.
@group(2) @binding(32) var<storage, read_write> lh_tags: array<atomic<u32>>;
const OL_WORDS: u32 = LH_CELLS + 2u;

// Whether this missed ray asks the probes.
fn ol_asks() -> bool {
    atomicAdd(&lh_tags[OL_WORDS + 4u], 1u);
    return (atomicLoad(&lh_tags[LH_CELLS + 1u]) & 2u) == 0u;
}

fn ol_count(sky: vec3f, tap: vec4f) {
    if (!(tap.w > 0.)) { return; }
    atomicAdd(&lh_tags[OL_WORDS + 5u], 1u);
    atomicAdd(&lh_tags[OL_WORDS + 6u], u32(min(lk_luma(sky), 1000.) * 64.));
    atomicAdd(&lh_tags[OL_WORDS + 7u], u32(min(lk_luma(lrc_apply(sky, tap)), 1000.) * 64.));
}
