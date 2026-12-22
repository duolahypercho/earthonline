// (`--lumen-fallback-list`) Receivers with a refused stencil run their eight
// proposals in an indirect dispatch of their own, so their rays no longer hold
// up the accepted receivers of a group.
struct LpFallbackList { count: atomic<u32>, items: array<u32> }
@group(2) @binding(22) var<storage, read_write> lp_list: LpFallbackList;
// fallback:defer
struct LpFallbackGroups { x: atomic<u32>, y: u32, z: u32 }
@group(2) @binding(23) var<storage, read_write> lp_groups: LpFallbackGroups;
// The list holds every half-resolution receiver, so it cannot overflow. Every
// 64th entry adds the group that runs it.
fn lp_defer(hp: vec2i) {
    let i = atomicAdd(&lp_list.count, 1u);
    lp_list.items[i] = u32(hp.x) | (u32(hp.y) << 16u);
    if (i % 64u == 0u) { atomicAdd(&lp_groups.x, 1u); }
}
