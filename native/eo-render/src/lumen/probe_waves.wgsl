// (`--ray-waves`; waves.rs) The probe trace in two kernels. The ray kernel
// lists each probe it traces; the shade kernel runs one group for each.
struct LpProbeList { count: atomic<u32>, items: array<u32> }
@group(2) @binding(26) var<storage, read_write> lp_probes: LpProbeList;
fn lp_ray_index(gid: vec2u) -> u32 {
    return gid.y * lp_grid(rt.size.zw).x * 8u + gid.x;
}
// wave:list
@group(2) @binding(27) var<storage, read_write> lp_probe_groups: array<atomic<u32>, 3>;
fn lp_list_probe(gid: vec2u) {
    if (any(gid % 8u != vec2u(0u))) { return; }
    let i = atomicAdd(&lp_probes.count, 1u);
    lp_probes.items[i] = (gid.x / 8u) | ((gid.y / 8u) << 16u);
    atomicAdd(&lp_probe_groups[0], 1u);
}
