// ---- (`--car-rt-maps`; agents_car_rt.rs `CarProbes`) Each near car's traced environment map:
// from the middle of its body, one ray per texel of an `AG_RT_HI`-texel octahedral map
// (world directions, y up) against the traced scene (group 0, rt_scene.wgsl), past the
// car's own traced copy: what it meets, lit as the traced scene lights it, and how much
// of it is open sky (rgb the hit's light, a the sky's share; the sky itself is read where
// a car reads the map, along its own reflection, look_light's). The 4 x 4 means of each
// map (`AG_RT_LO` texels a side) go to the second atlas, for the rough base coat.

struct AgRtProbeParams {
    // x: how many maps to trace
    counts: vec4<u32>,
    // slot -> agent
    agents: array<vec4<u32>, 12>,
    // the slots to trace
    traced: array<vec4<u32>, 12>,
};

@group(1) @binding(0) var<uniform> ap: AgRtProbeParams;
@group(1) @binding(1) var<storage, read> ag_agents: array<AgAgent>;
@group(1) @binding(2) var<storage, read> ag_models: array<AgModel>;
@group(1) @binding(3) var ap_hi: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var ap_lo: texture_storage_2d<rgba16float, write>;

var<workgroup> ap_acc: array<vec4<f32>, 64>;

// The first hits within this far of the ray's way out of the car's body box are still
// traced (the street under a car lies inside the box's lower margin).
const AP_BOX_BACK_M: f32 = 0.35;

// Where a ray from `o` (inside the box `b`, centred at the origin of the car's frame)
// along `d` leaves it: the slab test's far distance.
fn ap_box_exit(o: vec3<f32>, d: vec3<f32>, b: vec3<f32>) -> f32 {
    let inv = vec3<f32>(1.0) / select(d, vec3<f32>(1e-6), abs(d) < vec3<f32>(1e-6));
    let t1 = (b - o) * inv;
    let t2 = (-b - o) * inv;
    let tf = max(t1, t2);
    return max(min(min(tf.x, tf.y), tf.z), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn ag_rt_probe(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (wg.z >= ap.counts.x) {
        return;
    }
    let slot = ap.traced[wg.z / 4u][wg.z % 4u];
    let agent = ap.agents[slot / 4u][slot % 4u];
    let a = ag_agents[agent];
    let md = ag_models[a.model];
    let s = max(a.scale, 1e-3);
    let centre = a.pos + ag_rotate(a.rot, md.center * s);
    let texel = wg.xy * 8u + lid.xy;
    let d = ag_rt_unoct((vec2<f32>(texel) + vec2<f32>(0.5)) / f32(AG_RT_HI) * 2.0 - vec2<f32>(1.0));
    // start just inside where the ray leaves the car's own box (in its frame)
    let b = ag_rt_box(md);
    let dl = ag_rotate(vec4<f32>(-a.rot.xyz, a.rot.w), d);
    let t_out = select(md.radius, ap_box_exit(vec3<f32>(0.0), dl, b.xyz + vec3<f32>(AG_RT_SELF_MARGIN_M)), b.w > 0.0) * s;
    let ray = ag_rt_trace(centre, d, max(t_out - AP_BOX_BACK_M, 0.0), agent, 3u);
    let v = vec4<f32>(ray.rad, ray.sky);
    let col = slot % AG_RT_COLS;
    let row = slot / AG_RT_COLS;
    textureStore(ap_hi, vec2<u32>(col * AG_RT_HI, row * AG_RT_HI) + texel, v);
    ap_acc[li] = v;
    workgroupBarrier();
    // this workgroup's 8 x 8 texels are 2 x 2 of the coarse map's: each the mean of its 4 x 4.
    if (lid.x % 4u == 0u && lid.y % 4u == 0u) {
        var m = vec4<f32>(0.0);
        for (var y = 0u; y < 4u; y = y + 1u) {
            for (var x = 0u; x < 4u; x = x + 1u) {
                m = m + ap_acc[(lid.y + y) * 8u + lid.x + x];
            }
        }
        textureStore(ap_lo, vec2<u32>(col * AG_RT_LO, row * AG_RT_LO) + texel / 4u, m / 16.0);
    }
}
