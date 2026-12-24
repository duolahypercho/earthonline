// (`--one-light-cache` bit 8; people_hero/bounce_light.rs) The same six-axis irradiance at a
// point beside a near person, from the hit cache's cells in place of the world probes: fixed
// directions over the sphere, what each hits read from its cell, the sky on a miss. Added
// after people_hero_bounce_light.wgsl and the lookup (lumen/cell_hit.wgsl).
const HB_RAYS: u32 = 64u;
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

fn hb_cells(p: vec3f, out_base: u32) {
    var light: array<vec3f, 6>;
    var held: array<f32, 6>;
    for (var i = 0u; i < HB_RAYS; i++) {
        let y = 1. - (2. * f32(i) + 1.) / f32(HB_RAYS);
        let r = sqrt(max(1. - y * y, 0.));
        let phi = f32(i) * 2.3999632;
        let d = vec3f(r * cos(phi), y, r * sin(phi));
        var h: RtHit;
        var start = 1e-3;
        // the point lies inside its own person: the ray steps past people
        for (var k = 0u; k < HB_PERSON_STEPS; k++) {
            h = rt_hit_ex(p, d, start, HB_REACH, false, 0.);
            if (!h.hit || (h.flags & RT_HF_PERSON) == 0u) { break; }
            start = h.t + .02;
        }
        var l = vec3f(0.);
        if (!h.hit || (h.flags & RT_HF_WATER) != 0u) {
            l = rt_sky_radiance(vec3f(d.x, abs(d.y), d.z));
        } else {
            let q = p + d * h.t;
            let slot = br_hit(q, d, h.t);
            if (slot != LH_NONE) { l = lh_cells[slot].light; } else { l = hb_sun(h, q); }
        }
        for (var a = 0u; a < 6u; a++) {
            let w = max(dot(d, hb_axis(a)), 0.);
            light[a] += l * w;
            held[a] += w;
        }
    }
    for (var a = 0u; a < 6u; a++) {
        hb_out[out_base + a] = vec4f(light[a] * (LK_PI / max(held[a], 1e-8)), 1.);
    }
}
