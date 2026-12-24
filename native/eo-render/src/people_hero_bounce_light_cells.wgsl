// (`--one-light-cache` bit 8; people_hero/bounce_light.rs) The same six-axis irradiance at a
// point beside a near person, from the hit cache's cells in place of the world probes: fixed
// directions over the sphere, what each hits read from its cell, the sky on a miss. Added
// after people_hero_bounce_light.wgsl and the lookup (lumen/cell_hit.wgsl).
const HB_RAYS: u32 = HB_LANES;
const HB_REACH: f32 = 60.;

// The sun on a hit that no cell holds, with its one shadow ray, and the hit's own emission.
fn hb_sun(h: RtHit, p: vec3f) -> vec3f {
    var e = vec3f(0.);
    let l = look.key_dir.xyz;
    let nl = max(dot(h.n, l), 0.);
    if (nl > 0. && look.sun.y > -.04 && look.key_dir.w > 0.) {
        e = look.key.xyz * (nl * rt_sun_visible(p + h.n * .004, l, HB_REACH) * rt_solar_transmission());
    }
    return clamp(h.albedo, vec3f(0.), vec3f(.92)) * e / LK_PI + rt_emitted(h);
}

fn hb_cells_dir(i: u32) -> vec3f {
    let y = 1. - (2. * f32(i) + 1.) / f32(HB_RAYS);
    let r = sqrt(max(1. - y * y, 0.));
    let phi = f32(i) * 2.3999632;
    return vec3f(r * cos(phi), y, r * sin(phi));
}

// The thread's ray: the light it brings.
fn hb_cells_ray(p: vec3f, i: u32) -> vec3f {
    let d = hb_cells_dir(i);
    var h: RtHit;
    var start = 1e-3;
    // the point lies inside its own person: the ray steps past people
    for (var k = 0u; k < HB_PERSON_STEPS; k++) {
        h = rt_hit_ex(p, d, start, HB_REACH, false, 0.);
        if (!h.hit || (h.flags & RT_HF_PERSON) == 0u) { break; }
        start = h.t + .02;
    }
    if (!h.hit || (h.flags & RT_HF_WATER) != 0u) {
        return rt_sky_radiance(vec3f(d.x, abs(d.y), d.z));
    }
    let q = p + d * h.t;
    let slot = br_hit(q, d, h.t);
    if (slot != LH_NONE) { return lh_cells[slot].light; }
    return hb_sun(h, q);
}

fn hb_cells(out_base: u32) {
    var light: array<vec3f, 6>;
    var held: array<f32, 6>;
    for (var i = 0u; i < HB_RAYS; i++) {
        let d = hb_cells_dir(i);
        for (var a = 0u; a < 6u; a++) {
            let w = max(dot(d, hb_axis(a)), 0.);
            light[a] += hb_lane[i] * w;
            held[a] += w;
        }
    }
    for (var a = 0u; a < 6u; a++) {
        hb_out[out_base + a] = vec4f(light[a] * (LK_PI / max(held[a], 1e-8)), 1.);
    }
}
