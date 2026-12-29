
// ---- (`--leaf-light`) a survey tree's leaf, lit by what it is and where it stands ----
// Appended to props_draw.wgsl only with the switch. `pr_shade` has read the leaf's own colour,
// outline and tilt; here it returns early, past every leaf tint and gain it has for the rest of the
// plants. The parts, all shared with the tree's distant picture (leaf_light.wgsl):
// - the near face reflects the leaf's reflectance, lit by look_light: the sun by the cascades'
//   shadow, the sky, the lamps, the bounce;
// - of the light on its far face it passes T, never more than 1 - R;
// - the sky and the ground reach it by the share its place in the crown leaves open (the vertex's
//   `leaf_seen`, eo-props crown_light.rs), and by what the leaves on the way pass on.

// the least n.v a seen leaf's shading normal keeps, as props_draw.wgsl PR_LEAF_NV_MIN
const PR_LL_NV_MIN: f32 = 0.28;

// Whether the fragment is a printed card, not a leaf drawn with its own tilt.
var<private> pr_ll_printed: bool = true;

// A vertex's two bytes (props_lib2/leaf_light.rs `pack`) as shares; x 0: it carries none.
fn pr_ll_shares(packed: vec2<f32>) -> vec2<f32> {
    return clamp((packed - 1.0) / 126.0, vec2<f32>(0.0), vec2<f32>(1.0));
}

// The sky's and the ground's light on a face, before the crown's shade.
fn pr_ll_irradiance(b: vec3<f32>, world: vec3<f32>) -> vec3<f32> {
    let env_i = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys()));
    var irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(b) * env_i;
    if (amb_on()) {
        irr = amb_irradiance(amb_sample(world, b), b, lk_sh(b) * env_i);
    }
    // rl+ irr = pr_room_irr(irr, b.y);
    return irr;
}

fn pr_leaf_lit(in: PrOut, s0: Surface, m0: Material, n: vec3<f32>, v: vec3<f32>, through: f32, dpx: vec3<f32>, dpy: vec3<f32>) -> vec4<f32> {
    var s = s0;
    var m = m0;
    let fw = max(length(dpx), length(dpy));
    // rain stands on a leaf's waxy face as drops: a little darker, a little glossier
    if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && (pr_instances[in.inst].variant & PR_SHELTERED_BIT) == 0u) {
// sf:FOLIAGE&WET_FOLIAGE+
        let cell = fract(sin(dot(floor(in.world * 4.0), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
        pr_wet_leaf(&s, skyu.wet.x, cell, 0.0, fw);
// sf:!FOLIAGE|!WET_FOLIAGE+
        s.rough = mix(s.rough, min(s.rough, 0.5), skyu.wet.x);
        s.albedo = s.albedo * mix(1.0, 0.85, skyu.wet.x);
// sf:end
    } else {
        // a pixel over many leaves spreads the cuticle's highlight by their tilts
        s.rough = max(s.rough, ll_spread(m.params.x, 0.12 * smoothstep(0.01, 0.08, fw)));
    }
    if (pr_ll_printed) {
        s.rough = max(s.rough, ll_spread(min(s0.rough, m.params.x), LL_CARD_SPREAD));
// lr:on+
        // (`--leaf-relief`) a near drawn leaf has its kind's gloss, not the material's; a low sun
        // behind it does not glare at grazing (as props_draw.wgsl's `back_glare`)
        if (pr_lr_out.y > 0.0) {
            let glare = smoothstep(0.15, 0.85, dot(-v, look.key_dir.xyz)) * (1.0 - smoothstep(0.18, 0.62, dot(s.n, v)));
            s.rough = pr_lr_gloss(s.rough, glare, 1.0);
        }
// lr:end
    }
    let nv = dot(s.n, v);
    if (nv < PR_LL_NV_MIN) {
        s.n = normalize(s.n + v * (PR_LL_NV_MIN - nv));
    }
    if (TRUE_SOURCES) { s.albedo *= min(1.0, 0.1 / max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5)); } // (`--true-sources`)
    let r = clamp(s.albedo, vec3<f32>(0.0), vec3<f32>(1.0));
    var t = min(ll_transmittance(r) * through, vec3<f32>(1.0) - r);
    if (TRUE_SOURCES) { t *= min(1.0, 0.1 / max(dot(t, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5)); } // (`--true-sources`)
    let seen = pr_ll_shares(in.leaf_seen);
    var screen = 1.0;
    if (frame.copy_step.z < 0.5) {
        screen = ao_fetch(in.world).a;
    }
    s.ao = ll_beside(dot(ll_passed(ll_face(seen, s.n.y), r, t), vec3<f32>(0.2126, 0.7152, 0.0722)), screen);
    // the far face's light: the sun behind the leaf, the sky and ground on that side, the lamps
    let l = look.key_dir.xyz;
    var far = pr_ll_irradiance(-n, in.world) * min(ll_passed(ll_face(seen, -n.y), r, t), vec3<f32>(ao_multi_bounce(screen)));
    let behind = dot(-n, l);
    if (behind > 0.0) {
        // rl= far = far + look.key.xyz * (behind * ll_forward(dot(-v, l)) * lk_shadow(in.world, -n) * sky_cloud_transmittance(in.world) * pr_room_sun);
        far = far + look.key.xyz * (behind * ll_forward(dot(-v, l)) * lk_shadow(in.world, -n) * sky_cloud_transmittance(in.world));
    }
    var passed = t * far / LK_PI;
    if (LL_CANOPY_BOUNCE) {
        var beam = look.key.xyz * (max(l.y, 0.) * sky_cloud_transmittance(in.world) * lk_shadow(in.world, n));
        // rl+ beam *= pr_room_sun;
        passed += ll_bounce(seen.x, r, t, beam + pr_ll_irradiance(-n, in.world)) * (ao_multi_bounce(screen) / LK_PI);
    }
    if (skyu.lights.x != 0u) {
        passed = passed + sky_local_lights_ao(in.world, -n, -n, t, vec3<f32>(0.0), 1.0, 1.0);
    }
    // carried on the emission, which look_light takes at the practicals' gain and fogs
    m.emissive = vec4<f32>(passed / lk_practical_gain(), 0.0);
    return look_light(s, m, v, in.world, n, 0u);
}
