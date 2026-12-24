// `--hero-bounce-light` (people_hero/bounce_light.rs): the near person's indirect light from
// `people_hero_bounce_light.wgsl`'s buffer, appended to every hero shader that takes it.

@group(0) @binding(32) var<storage, read> h_bounce: array<vec4<f32>>;

var<private> hb_slot: u32 = 0xffffffffu;
var<private> hb_ao: f32 = 1.0;
var<private> hb_share: f32 = 0.0;

fn hb_cube(point: u32, n: vec3f) -> vec4f {
    let w = n * n;
    let at = point * 6u;
    return h_bounce[at + select(1u, 0u, n.x >= 0.)] * w.x
        + h_bounce[at + select(3u, 2u, n.y >= 0.)] * w.y
        + h_bounce[at + select(5u, 4u, n.z >= 0.)] * w.z;
}

fn hb_light(world: vec3f, n: vec3f) -> vec4f {
    let slot = hb_slot;
    if (slot >= 64u || (slot + 1u) * 18u > arrayLength(&h_bounce)) { return vec4f(0.); }
    let feet = h_instances[slot].pos_scale;
    let y = (world.y - feet.y) / max(feet.w, .1);
    let m = n * inverseSqrt(max(dot(n, n), 1e-12));
    let upper = y >= .95;
    let point = slot * 3u + select(0u, 1u, upper);
    let t = select(saturate((y - .15) / .8), saturate((y - .95) / .65), upper);
    return mix(hb_cube(point, m), hb_cube(point + 1u, m), t);
}

// The rig's indirect (the volume's floor, or sky, hemisphere and screen bounce) where the cache
// does not answer; the cache's irradiance, which holds the sky and every bounce, where it does.
fn hero_indirect_irradiance_iv(world: vec3<f32>, n: vec3<f32>, dist: f32, iv: IvEval) -> vec3<f32> {
    hb_ao = 1.0;
    let rig = hero_rig_irradiance_iv(world, n, dist, iv);
    let cached = hb_light(world, n);
    hb_share = saturate(cached.a);
    return rig * (1. - hb_share) + cached.rgb * hb_ao;
}
