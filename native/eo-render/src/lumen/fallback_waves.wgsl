// (`--ray-waves`; waves.rs) The listed receivers' proposals as waves. One ray
// is a proposal of a receiver: eight in the list's order, eight receivers to a
// group of either kernel.
// wave:defer
struct LpWaveGroups { x: atomic<u32>, y: u32, z: u32 }
@group(2) @binding(23) var<storage, read_write> lp_groups: LpWaveGroups;
fn lp_defer(hp: vec2i) {
    let i = atomicAdd(&lp_list.count, 1u);
    lp_list.items[i] = u32(hp.x) | (u32(hp.y) << 16u);
    if (i % 8u == 0u) { atomicAdd(&lp_groups.x, 1u); }
}
// wave:shade
struct LpWave { total: vec4f, factors: vec2f, hp: vec2i, n: vec3f, vd: f32 }
var<workgroup> lp_wave_total: array<vec4f, 64>;
var<workgroup> lp_wave_factors: array<vec2f, 64>;
// Shade eight receivers' rays, then add each one's in the order the one kernel
// does and write what it writes.
@compute @workgroup_size(64)
fn rt_wave_shade_rays(@builtin(global_invocation_id) item: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let live = item.x < 8u * atomicLoad(&lp_list.count);
    var one = LpWave();
    if (live) { one = lp_wave_one(item.x); }
    lp_wave_total[lane] = one.total;
    lp_wave_factors[lane] = one.factors;
    workgroupBarrier();
    if (live && lane % 8u == 0u) {
        var total = vec4f(0.);
        var angular = vec2f(0.);
        for (var i = 0u; i < 8u; i++) {
            total += lp_wave_total[lane + i];
            // The one kernel's own statement, so that it rounds as that does.
            let f = lp_wave_factors[lane + i];
            angular += vec2f(f.x * f.y, f.x);
        }
        textureStore(rt_out_c, one.hp, vec4f(angular / f32(RT_ISOLATED_RAYS), 0., 0.));
        textureStore(rt_out_a, one.hp, rt_isolated_mean(total));
        textureStore(rt_out_b, one.hp, vec4<f32>(one.n, one.vd));
    }
}
