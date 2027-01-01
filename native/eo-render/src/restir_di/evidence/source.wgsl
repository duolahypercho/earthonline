
// Requested final shot only. One invocation per raw emitter at each
// selected DI pixel. No reads of a previous frame, tile, rank or sample.
struct DiSources {
    hp: vec2u,
    state: u32,
    count: u32,
    world: vec4f,
    normal: vec4f,
    raw: vec4f,
    filtered: vec4f,
    lamps: array<vec4f, 1024>,
}
@group(2) @binding(10) var<storage, read_write> di_sources: array<DiSources>;

@compute @workgroup_size(64)
fn di_source_probe(@builtin(global_invocation_id) gid: vec3u) {
    let tap = gid.y;
    let slot = gid.x;
    let count = rdi_light_count();
    if (slot != 0u && slot >= count) { return; }
    let hp = vec2i(di_sources[tap].hp);
    let s = rdi_load_surface(hp);
    if (slot == 0u) {
        di_sources[tap].state = select(1u, 2u, s.valid);
        di_sources[tap].count = count;
        di_sources[tap].world = vec4f(s.world, s.view_dist);
        di_sources[tap].normal = vec4f(s.n, s.albedo_luma);
        di_sources[tap].raw = textureLoad(rdi_surf_cur, hp, 0);
        di_sources[tap].filtered = textureLoad(rdi_rad_in, hp, 0);
    }
    if (!s.valid || slot >= count) { return; }
    let li = rt_local_lights[slot];
    let free = rdi_eval_irradiance(s.world, s.n, li);
    if (any(free != vec3f(0.))) {
        // The ordinary hard ray to the physical head. A sampled tube
        // endpoint or a spatially filtered history can legitimately differ.
        let vis = rdi_visibility_ray(s.world, s.n, s.view_dist, li);
        di_sources[tap].lamps[slot] = vec4f(free, 1. + vis);
    }
}
