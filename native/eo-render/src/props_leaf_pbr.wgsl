
// ---- (`--leaf-pbr`) the arbor trees' leaves in their own pipeline ----
// Appended to props_draw.wgsl in a module of its own (props.rs builds it only
// with the switch): the props colour shader stands at the edge of what Apple's
// compiler takes, so this leaf model is a separate entry point, not a branch of
// `pr_shade`. The cull sends only the arbor meshes' alpha-tested parts here
// (props_cull.wgsl `lp:`), so every fragment is an arbor leaf card on its
// species' kit layer (props_lib2/arbor_models.rs): albedo and alpha, the card-frame
// normal map with the leaves' occlusion of one another in its alpha, the orm map
// (R the lower face's share, G roughness, A thickness, 1 = 0.6 mm).
//
// A card has two sides. Its front (counter-clockwise: the side its spray was
// baked from) shows each leaf's face as the bake saw it; from behind, each texel
// shows the other face: a leaf's upper face is seen from below as its lower face
// (paler; white-felted on the Christmas tree, rust-felted on the magnolia), its
// albedo the baked one times the species' lower-over-upper ratio, its roughness
// the lower face's (`emissive.rgb`, `emissive.w`); a leaf baked turned over the
// other way round. The upper faces keep the bake's roughness: a waxy cuticle,
// 0.3-0.45 on the glossy evergreens, widened where a pixel spans many leaves
// (Toksvig, as the props' wet leaves) so a crown does not sparkle. No hashed
// palette: the colour is the card's (the species' cited leaf reflectance) times
// the tree's tint. The crown's light baked at the card (its vertex colour's
// tone, 0.4 deep in the crown to 1 on its shell) is the share of the sky and the
// ground a leaf inside the crown still sees: it occludes the ambient light, the
// sky's reflection in the cuticle and the sky through the leaf, not the sun,
// which the cascades shadow leaf by leaf (as an albedo it dimmed the sunlit
// leaves and left the inner ones' cuticles mirroring the open sky, a grey-blue
// sheen over the crown).
//
// Light through a leaf: of the light on its far face (the sun when it is behind
// the leaf, shadowed there and thinned by the clouds, a share of it forward
// scattered; the sky and ground on that side, occluded as the near side is), the
// leaf passes its upper face's albedo (its mesophyll's colour, whichever face the
// eye sees: transmittance is the same both ways; the pale, felted lower faces
// made the light through a crown seen from below grey-blue) times LOPEX93's band
// ratios of transmittance to
// reflectance (the props' `--leaf-shade` values), times the species'
// transmission (`rough_flatten`: a thin mesophytic leaf 1, the leathery
// evergreens less, their blade's thickness in it) and falling with the texel's
// thickness only past the species' blade (`thin_absorption`, mm: the midribs and
// veins; counting the blade twice left a leathery crown's light through its
// leaves at a third of a real one's). Carried on the emission, which
// look_light adds before its fog (at the practicals' gain, divided out here as
// the props' leaves do).

const LP_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35);
const LP_FWD_G: f32 = 0.5;
const LP_FWD_SHARE: f32 = 0.3;
// transmission falls by e per this much thickness past the species' blade (mm)
const LP_T_MM: f32 = 0.5;
// a card seen edge-on: |face . eye| under x is gone, from x to y it fades in (dithered)
const LP_EDGE_FACE: vec2<f32> = vec2<f32>(0.08, 0.42);
// the leaves' alpha from a level this much finer than the pixel's footprint (one mip: a thin
// leaf keeps its coverage at a distance, as the props' vegetation cards do)
const LP_ALPHA_K: f32 = 0.5;
// an instance's tint jitter at its word's full -1..1
const LP_TINT: f32 = 0.06;
// The sun inside the crown (with `--crown-light`, through look_light's `lk_leaf_sun`): Monsi and
// Saeki's e^-(k LAI), k 0.5 for leaves facing every way over a street crown's leaf area index of
// about 3, the share of it over the card from the crown tone (1 on the shell, 0.4 deep inside:
// mesh.rs `emit_cards`). The cascades cast the crown's own shadow, but through the cards' holes
// at their texel size, so a crown's inner leaves stood nearly as bright as its sunlit shell.
const LP_CROWN_KL: f32 = 1.5;
// the orm map's thickness at 1 (mm)
const LP_THICK_FULL_MM: f32 = 0.6;
// the least n.v a seen leaf's shading normal keeps (props_draw.wgsl PR_LEAF_NV_MIN)
const LP_NV_MIN: f32 = 0.28;
// the normals' spread a pixel covering many leaves adds to the lobe (alpha^2), and the footprint
// (m) over which it comes in
const LP_TOKSVIG: f32 = 0.06;
// ld:on+
// (`--leaf-diag <mode>`, a debug path; props.rs `leaf_pbr_source` keeps these blocks and declares
// `LP_DIAG` only with it, so off the module is as before) each mode takes one term out of the
// leaf, so the light, the camera and the leaf's own colour can be measured apart on the same code:
// 1 no cuticle reflection (the same light on a black leaf, its reflection, taken out), 2 no light
// through the leaf, 3 diffuse only (1 and 2), 4 a neutral grey leaf (albedo LP_DIAG_GREY, its
// light through the same grey), 5 the card's flat colour (its layer's mean, the top mip, times
// the tree's tint) in place of the leaves' texels.
const LP_DIAG_GREY: f32 = 0.08;
// ld:end

// Light through a leaf toward the eye (radiance before the fog): `t` its transmittance, `n` the
// face the eye sees, `sh` the key light's shadow on the far face, `ao` the occlusion there.
fn pr_lp_through(t: vec3<f32>, n: vec3<f32>, v: vec3<f32>, world: vec3<f32>, sh: f32, ao: f32) -> vec3<f32> {
    let b = -n;
    let l = look.key_dir.xyz;
    var e = vec3<f32>(0.0);
    let bl = dot(b, l);
    if (bl > 0.0) {
        let g = LP_FWD_G;
        let cs = dot(-v, l);
        let hg = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5));
        let phase = (1.0 - LP_FWD_SHARE) / LK_PI + LP_FWD_SHARE * hg;
        e = look.key.xyz * bl * sh * sky_cloud_transmittance(world) * phase * LK_PI;
    }
    let env_i = look.ambient.w * look.env_class.x;
    var irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(b) * env_i;
    if (amb_on()) {
        irr = amb_irradiance(amb_sample(world, b), b, lk_sh(b) * env_i);
    }
    return t * (e + irr * ao) / LK_PI;
}

fn pr_leaf_pbr(in: PrOut, front: bool, fade: bool) -> vec4<f32> {
// sf:PROP_FAR+
    lk_far_vertex = in.far_sun; // (`--prop-far-shadow`)
// sf:end
    var m = materials[in.material];
    var duvx = dpdx(in.uv);
    var duvy = dpdy(in.uv);
    if (PR_NANITE_FOLIAGE) {
        let k = pr_card_filter(duvx, duvy, false);
        duvx *= k;
        duvy *= k;
    }
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
// sf:MIP_BIAS-
    let tex = textureSampleGrad(kit_albedo, kit_sampler, in.uv, m.layer, duvx, duvy);
// sf:MIP_BIAS+
    let gs_lp = taau_grad_scale();
    let gdux = duvx * gs_lp;
    let gduy = duvy * gs_lp;
    let tex = textureSampleGrad(kit_albedo, kit_sampler, in.uv, m.layer, gdux, gduy);
// sf:end
    // The leaves' outline, anti-aliased: the alpha one mip finer than the footprint, its contour
    // (the props' alpha test) spread over one pixel as coverage, dithered with the moving
    // interleaved-gradient noise (`pr_dither`, as `--temporal-lod-fade`) so the temporal resolve
    // blends the edge (a hard test cut the leaves into stair-stepped texel squares). A card
    // turning edge-on fades out the same way as its own face turns from LP_EDGE_FACE.y to .x of
    // the eye (seen edge-on, a card's sprays smear into streaks; a raised test left only its
    // densest texels, as blocks).
// sf:MIP_BIAS-
    let a = textureSampleGrad(kit_albedo, kit_sampler, in.uv, m.layer, duvx * LP_ALPHA_K, duvy * LP_ALPHA_K).a;
// sf:MIP_BIAS+
    let a = textureSampleGrad(kit_albedo, kit_sampler, in.uv, m.layer, gdux * LP_ALPHA_K, gduy * LP_ALPHA_K).a;
// sf:end
    let cov = pr_arbor_coverage(a, dpx, dpy, frame.cam_pos.xyz - in.world, LP_EDGE_FACE);
    if (PR_NANITE_FOLIAGE && fade) { pr_fade_test(in); }
    if (cov <= pr_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w))) {
        discard;
    }
// sf:MIP_BIAS-
    let orm = textureSampleGrad(kit_orm, kit_sampler, in.uv, m.layer, duvx, duvy);
    let nt = textureSampleGrad(kit_normal, kit_sampler, in.uv, m.layer, duvx, duvy);
// sf:MIP_BIAS+
    let orm = textureSampleGrad(kit_orm, kit_sampler, in.uv, m.layer, gdux, gduy);
    let nt = textureSampleGrad(kit_normal, kit_sampler, in.uv, m.layer, gdux, gduy);
// sf:end
    let v = normalize(frame.cam_pos.xyz - in.world);
    var n = normalize(in.normal);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    // the face seen: as baked from the front; from behind, each texel's other face
    let baked_under = orm.r;
    let ratio = max(m.emissive.rgb, vec3<f32>(1e-3));
    // the texel's upper face (the bake shows the lower one where `baked_under`): the light
    // through a leaf is its mesophyll's colour whichever face the eye sees
    var upper = tex.rgb * mix(vec3<f32>(1.0), 1.0 / ratio, baked_under);
    var albedo = tex.rgb;
    var rough = orm.g;
    if (!front) {
        albedo = albedo * mix(ratio, 1.0 / ratio, baked_under);
        rough = mix(m.emissive.w, m.params.x, baked_under);
    }
    // the leaves' own relief (the card-frame normal map; its frame from the screen derivatives)
    var sn = n;
    let ntv = nt.xyz * 2.0 - 1.0;
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let tt = r1 * duvx.x + r2 * duvy.x;
    let bb = r1 * duvx.y + r2 * duvy.y;
    let inv = inverseSqrt(max(max(dot(tt, tt), dot(bb, bb)), 1e-20));
    let nm = normalize(tt * inv * ntv.x - bb * inv * ntv.y + n * max(ntv.z, 0.05));
    if (all(nm == nm)) {
// volume:off+
        sn = nm;
// volume:on+
        // Use the same resolved footprint as the cuticle roughness below.
        // Keep blade relief up close, then follow the rounded spray.
        sn = normalize(mix(nm, n, smoothstep(0.01, 0.08, max(length(dpx), length(dpy)))));
// volume:end
    }
    let lnv = dot(sn, v);
    if (lnv < LP_NV_MIN) {
        sn = normalize(sn + v * (LP_NV_MIN - lnv));
    }
    // the cuticle's lobe, widened where a pixel spans many leaves
    let fw = max(length(dpx), length(dpy));
    let a2 = rough * rough;
    let tok_k = select(LP_TOKSVIG, 0.045, SF_DOLORES_OPTICS);
    rough = sqrt(min(sqrt(a2 * a2 + 2.0 * tok_k * smoothstep(0.01, 0.08, fw)), 1.0));
    // the tree's own tint (eo-app `ArborFacts::place`: its instance's `slope`, -1..1): +-6 % in
    // value, the red a little more than the blue (older and younger foliage)
    let jt = pr_instances[in.inst].slope;
    // the crown's light at the card (arbor mesh.rs `emit_cards`: the tone times the variant's
    // tint, whose green is its value): an occlusion; the tint's hue stays on the leaf
    let tone = clamp(in.color.g, 0.05, 1.0);
    let tint = in.color / tone * (1.0 + LP_TINT * jt * vec3<f32>(1.3, 1.0, 0.7));
    albedo = albedo * tint;
    upper = upper * tint;
// sf:FOLIAGE_PHOTOREAL+
    // (`--foliage-photoreal`) Organic botanical cluster vitality variation: brighter warm
    // yellow-green outer shoots, deeper mature olive interiors, and subtle golden-olive dry tips.
    let fp_vit = pr_noise3(in.world * 0.55 + vec3<f32>(3.1, 1.7, 5.3));
    let fp_tip = pr_noise3(in.world * 2.3 + vec3<f32>(7.3, 2.9, 1.1));
    let fp_shoot = smoothstep(0.52, 0.94, tone) * smoothstep(0.42, 0.84, fp_vit);
    let fp_dry = smoothstep(0.76, 0.95, fp_vit * 0.68 + fp_tip * 0.32);
    let fp_var = mix(vec3<f32>(0.93, 0.98, 0.92), vec3<f32>(1.08, 1.07, 0.84), fp_shoot) * (0.94 + 0.12 * fp_tip);
    let fp_alb_l = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    albedo = mix(albedo * fp_var, vec3<f32>(fp_alb_l) * vec3<f32>(1.22, 1.06, 0.62), fp_dry * 0.16);
    upper = mix(upper * fp_var, vec3<f32>(dot(upper, vec3<f32>(0.2126, 0.7152, 0.0722))) * vec3<f32>(1.22, 1.06, 0.62), fp_dry * 0.16);
// sf:end
// sf:PALACE_GARDEN+
    albedo = pr_garden_colour(albedo, false);
    upper = pr_garden_colour(upper, false);
// sf:end
// ld:on+
    if (LP_DIAG == 4u) {
        albedo = vec3<f32>(LP_DIAG_GREY);
        upper = vec3<f32>(LP_DIAG_GREY);
    } else if (LP_DIAG == 5u) {
        let flat_c = textureSampleLevel(kit_albedo, kit_sampler, in.uv, m.layer, 16.0).rgb * tint;
        albedo = flat_c;
        upper = flat_c;
    }
// ld:end
    var s: Surface;
    s.albedo = albedo;
    s.rough = clamp(rough, 0.03, 1.0);
    s.metal = 0.0;
// volume:off+
    s.ao = nt.a * select(tone, pow(tone, 1.32), SF_DOLORES_OPTICS);
// volume:on+
    s.ao = min(nt.a, tone);
// volume:end
// sf:FOLIAGE_PHOTOREAL+
    // (`--foliage-photoreal`) Prevent deep crown interiors from collapsing to dead black while
    // preserving dimensional core-to-shell contrast.
    s.ao = mix(0.28, 1.0, clamp(s.ao, 0.0, 1.0));
// sf:end
    s.n = sn;
    s.alpha = 1.0;
    s.env = 0;
    // light through the leaf
    let thick = orm.a * LP_THICK_FULL_MM;
    var t = upper * LP_T_OVER_R * m.rough_flatten * exp(-max(thick - m.thin_absorption, 0.0) / LP_T_MM);
    if (SF_DOLORES_OPTICS) {
        // (`--dolores-optics`) Vivid warm golden-green backlit subsurface scatter on thin sunlit
        // outer crown shells while deeper shadowed crown cores stay rich ink-dark olive.
        t = t * mix(vec3<f32>(0.78, 0.84, 0.88), vec3<f32>(1.30, 1.34, 0.70), smoothstep(0.50, 0.95, tone));
    }
// sf:PHOTOREAL+
    // Deeper inner-crown self-occlusion, lush sunlit chlorophyll backlit translucency,
    // and drizzle-responsive rain-slicked wet cuticle sheen in coastal drizzle (card5).
    s.ao = nt.a * pow(tone, 1.48);
    t = t * mix(vec3<f32>(0.80, 0.86, 0.88), vec3<f32>(1.26, 1.32, 0.62), smoothstep(0.42, 0.92, tone));
    if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02) {
        let lw_p = smoothstep(0.08, 0.45, skyu.wet.x);
        s.albedo = s.albedo * mix(1.0, 0.72, lw_p);
        s.rough = mix(s.rough, min(s.rough, 0.30), lw_p * 0.82);
    }
// sf:end
// sf:CLUMP_SWARD+
    // (`--clump-sward`) Harmonize arbor tree canopies with the DSLR park turf palette:
    // ground bright lime foliage into natural Mediterranean oak/cypress olive-green with
    // deep inner-canopy shadow cavities (`p10 ~26`) and balanced backlit translucency.
    let cs_ar_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    s.albedo = s.albedo * mix(vec3<f32>(0.78, 0.80, 0.94), vec3<f32>(0.56, 0.60, 0.82), smoothstep(0.04, 0.14, cs_ar_lum));
    t = t * vec3<f32>(0.64, 0.62, 0.88);
    s.ao = pow(clamp(s.ao, 0.04, 1.0), 1.32);
// sf:end
    let sun_in = exp(-LP_CROWN_KL * clamp((1.0 - tone) / 0.6, 0.0, 1.0));
    var sh = 0.0;
    if (dot(-n, look.key_dir.xyz) > 0.0) {
        sh = lk_shadow(in.world, -n);
    }
// sf:CROWN+
    lk_leaf_sun = sun_in;
    sh = sh * sun_in;
// sf:end
    var ao = s.ao;
    if (frame.copy_step.z < 0.5) {
// volume:off+
        ao = ao * ao_multi_bounce(ao_fetch(in.world).a);
// volume:on+
        // The same local occluders are already in the baked leaf mask.
        // look_light multiplies by screen once more on the reflected side.
        let screen = ao_multi_bounce(ao_fetch(in.world).a);
        s.ao /= max(max(screen, s.ao), 1e-3);
        ao = min(ao, screen);
// volume:end
    }
    let gain = lk_practical_gain();
    var through = pr_lp_through(t, n, v, in.world, sh, ao);
// sf:FOLIAGE_PHOTOREAL+
    // (`--foliage-photoreal`) Multi-bounce canopy illumination, warm ground-reflected bounce,
    // dual-sided backlit leaf translucency, and grazing waxy cuticle sky Fresnel sheen.
    let fp_day = smoothstep(-0.04, 0.10, look.sun.y);
    let fp_l = look.key_dir.xyz;
    let fp_cloud = sky_cloud_transmittance(in.world);
    let fp_shell = smoothstep(0.35, 0.95, tone);
    let fp_back = pow(clamp(dot(-v, fp_l), 0.0, 1.0), 3.0);
    let fp_wrap = clamp((dot(-sn, fp_l) + 0.36) / 1.36, 0.0, 1.0);
    let fp_sss = look.key.xyz * (t * vec3<f32>(1.06, 1.08, 0.50)) * ((fp_back * 0.36 + fp_wrap * 0.14) * sh * fp_cloud * (0.28 + 0.72 * fp_shell) / LK_PI);
    let fp_down = smoothstep(0.2, -0.8, sn.y);
    let fp_gnd_sun = look.key.xyz * max(fp_l.y, 0.0) * fp_cloud * vec3<f32>(0.24, 0.27, 0.16);
    let fp_gnd = (look.hemi_ground.xyz * 0.85 + fp_gnd_sun) * s.albedo * (0.44 * fp_down * fp_day / LK_PI);
    let fp_deep = mix(1.0, 0.36, smoothstep(0.32, 0.92, s.ao));
    let fp_env = look.hemi_sky.xyz * 0.42 + look.hemi_ground.xyz * 0.34 + look.ambient.xyz * 0.62 + look.key.xyz * max(fp_l.y, 0.0) * fp_cloud * 0.14;
    let fp_mb = fp_env * (s.albedo * vec3<f32>(0.88, 1.02, 0.50)) * (0.22 * fp_deep * fp_day / LK_PI);
    let fp_up = smoothstep(-0.15, 0.65, sn.y);
    let fp_fres = 0.035 + 0.965 * pow(1.0 - clamp(dot(sn, v), 0.0, 1.0), 5.0);
    let fp_sky_c = (look.hemi_sky.xyz * 0.72 + look.ambient.xyz * 0.38) * vec3<f32>(0.88, 0.95, 1.08);
    let fp_sheen = fp_sky_c * (0.30 * fp_fres * fp_up * smoothstep(0.24, 0.88, s.ao) * (1.0 - 0.50 * s.rough) * fp_day / LK_PI);
    // (`--true-sources`) these were light counted a second time
    if (!TRUE_SOURCES) { through = through + fp_sss + fp_gnd + fp_mb + fp_sheen; }
// sf:end
// sf:CLUMP_SWARD+
    // Restrain daytime multi-bounce lime washout on arbor canopies so backlit tree crowns
    // retain deep photographic California eucalyptus/cypress contrast beside the park lawn.
    if (look.sun.y > 0.04) {
        through = through * vec3<f32>(0.66, 0.62, 0.88);
    }
// sf:end
    if (skyu.lights.x != 0u) {
        // the street's lamps on the far face pass through as the sun does
        through = through + sky_local_lights_ao(in.world, -n, -n, t, vec3<f32>(0.0), 1.0, 1.0);
    }
// ld:on+
    if (LP_DIAG == 2u || LP_DIAG == 3u) {
        through = vec3<f32>(0.0);
    }
// ld:end
    m.emissive = vec4<f32>(through / gain, 0.0);
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    let c = look_light(s, m, v, in.world, n, 0u);
// ld:on+
    var cd = c;
    if (LP_DIAG == 1u || LP_DIAG == 3u) {
        // the same light on a black leaf is its reflection (and the fog over it): taken out, the
        // fog put back
        var sb = s;
        sb.albedo = vec3<f32>(0.0);
        var mb = m;
        mb.emissive = vec4<f32>(0.0);
        let spec = look_light(sb, mb, v, in.world, n, 0u);
        cd = vec4<f32>(c.rgb - spec.rgb + look.fog_color.xyz * lk_fog_out, c.a);
    }
// ld:end
// sf:CROWN+
    lk_leaf_sun = 1.0;
// sf:end
// ld:off+
    return c;
// ld:end
// ld:on+
    return cd;
// ld:end
}

@fragment
fn prop_fs_leaf_pbr(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return pr_leaf_pbr(in, front, false);
}

@fragment
fn prop_fs_leaf_pbr_fade(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (!PR_NANITE_FOLIAGE) { pr_fade_test(in); }
    return pr_leaf_pbr(in, front, true);
}

@fragment
fn prop_fs_leaf_pbr_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    var out: PrIdsOut;
    out.color = pr_leaf_pbr(in, front, false);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}

@fragment
fn prop_fs_leaf_pbr_fade_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    if (!PR_NANITE_FOLIAGE) { pr_fade_test(in); }
    var out: PrIdsOut;
    out.color = pr_leaf_pbr(in, front, true);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}
