// the city shader's side of the sky slice (appended to the city shader
// by look.rs city_shader_source; group 1 is the look's): cloud shadows on the
// key, the clustered city lights (street lamps, headlights), wet ground with
// puddles and ripples, and the screen-space reflection of the previous frame
// for wet ground. Its bindings and the cloud shadow are in sky_light_core.wgsl
// (appended before this; the water shader takes that part too).

// sf:DRS+
fn sky_ao_z_dims() -> vec2<i32> {
    return drs_ao_dims(textureDimensions(lk_ao_z));
}
// sf:DRS-
fn sky_ao_z_dims() -> vec2<i32> {
    return vec2<i32>(textureDimensions(lk_ao_z));
}
// sf:end

/// Contact shadows (post-chain.js contact shadow: 0.85 m toward the key,
/// bias 0.022 m, thickness 0.5 m, intensity 0.72, faded 45-80 m), marched
/// here through the previous frame's half-resolution depth (the occlusion
/// pass's, with its camera): the small shadows under kerbs, sills,
/// feet, pots, plinths and wheels the cascades are too coarse for.
/// Under cinematic / AAA tiers, uses a quadratic near-dense 8-step march
/// with static IGN phase jitter and distance-weighted soft thickness gating
/// for razor-crisp micro-contact grounding without silhouette haloing.
fn sky_contact_shadow(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    if (!LK_SHADOW_CASCADES || !sky_on(skyu.flags.x, SKY_CONTACT) || look.ao_params.x < 0.5 || frame.copy_step.z > 0.5 || look.key_dir.w <= 0.0) {
        return 1.0;
    }
    let dist = length(world - skyu.eye.xyz);
    let fade = 1.0 - smoothstep(45.0, 80.0, dist);
    if (fade <= 0.0) {
        return 1.0;
    }
    let l = look.key_dir.xyz;
    let nl = dot(ng, l);
    if (nl <= 0.0) {
        return 1.0;
    }
// sf:WEATHER_FX_FLOOR+
    // (`--photoreal`) Screen-space contact shadows ground horizontal streets, sidewalks, curbs,
    // and plinths beneath vehicles, tires, bollards, and pedestrian feet; skip vertical walls &
    // columns (`abs(ng.y) < 0.55`) where forward-sun marching behind the column's own front depth
    // self-shadowed sunlit limestone/granite facades (`card3` sunlit column, `card1` left tower).
    let ph_ground = select(1.0, smoothstep(0.55, 0.82, abs(ng.y)), SF_PHOTOREAL || SF_OPTICS_PBR);
    if (ph_ground <= 0.001) {
        return 1.0;
    }
    let dims = sky_ao_z_dims();
    let cine = (SF_CINEMATIC_SHADERS || SF_PHOTOREAL || SF_OPTICS_PBR) && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC);
    let graz = 1.0 - clamp(nl, 0.0, 1.0);
    let bias = select(max(0.022, dist * 0.0015), max(0.013, dist * 0.0012) * (1.0 + 1.35 * graz), cine);
    let start = world + ng * bias;
    var jit = 0.0;
    if (cine) {
        let cp0 = look.ao_vp * vec4<f32>(world, 1.0);
        let sp0 = floor(vec2<f32>(cp0.x / max(cp0.w, 1e-4) * 0.5 + 0.5, 0.5 - cp0.y / max(cp0.w, 1e-4) * 0.5) * vec2<f32>(dims) * 2.0);
        jit = fract(52.9829189 * fract(dot(sp0, vec2<f32>(0.06711056, 0.00583715))));
    }
    let max_dz = select(0.5, 0.54, cine);
    let c0 = look.ao_vp * vec4<f32>(start, 1.0);
    let dc = look.ao_vp * vec4<f32>(l, 0.0);
    let z0 = dot(start - look.ao_cam.xyz, look.ao_fwd.xyz);
    let dz_dir = dot(l, look.ao_fwd.xyz);
    let dims_f = vec2<f32>(dims);
    let dims_max = dims - 1;
    // All hit weights are nonnegative. Once the final clamp saturates,
    // no remaining depth sample can change the light reaching this pixel.
    let full = select(0.45 * 8.0, 2.20, cine);
    var hits = 0.0;
    for (var i = 0; i < 8; i = i + 1) {
        let u = select(f32(i + 1) / 8.0, (f32(i) + 0.25 + 0.70 * jit) / 8.0, cine);
        let step_m = select(0.85 * u, 0.90 * (0.30 * u + 0.70 * u * u), cine);
        let clip = c0 + dc * step_m;
        if (clip.w <= 1e-3) {
            break;
        }
        let inv_w = 1.0 / clip.w;
        let uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * dims_f), vec2<i32>(0), dims_max), 0).r;
        let zr = z0 + dz_dir * step_m;
        let dz = zr - z;
        if (z > 0.0 && dz > bias && dz < max_dz) {
            let w = select(1.0, smoothstep(bias, bias * 2.15, dz) * (1.0 - smoothstep(0.24, 0.54, dz)) * mix(1.40, 0.62, u), cine);
            hits = hits + w;
            if (hits >= full) { break; }
        }
    }
    let occ = clamp(hits / full, 0.0, 1.0);
    return 1.0 - occ * select(0.72, select(0.82, 0.86, SF_PHOTOREAL || SF_OPTICS_PBR), cine) * fade * smoothstep(select(0.0, 0.02, cine), 0.25, nl) * ph_ground;
// sf:end
// sf:WEATHER_FX_FLOOR-
    let dims = sky_ao_z_dims();
    let bias = max(0.022, dist * 0.0015);
    let start = world + ng * bias;
    var hits = 0.0;
    for (var i = 1; i <= 8; i = i + 1) {
        let p = start + l * (0.85 * f32(i) / 8.0);
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            break;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        let dz = zr - z;
        if (z > 0.0 && dz > bias && dz < 0.5) {
            hits = hits + 1.0;
            if (hits >= 0.45 * 8.0) { break; }
        }
    }
    let occ = clamp(hits / (0.45 * 8.0), 0.0, 1.0);
    return 1.0 - occ * 0.72 * fade * smoothstep(0.0, 0.25, nl);
// sf:end
}

// ---- (`--look cinematic`, stage L2; eo-sky `cine_lamps`, its values kept
// equal by eo-render sky.rs `the_cinematic_lamp_constants_are_eo_skys`) ----
// A street luminaire's pool: an LED cobra head (IES type II/III) long along
// its street (the axis its `dir` leans toward, sky_lights.wgsl
// `lt_cine_lamp`), short across, a soft roll-off; the low beam's cut-off
// stepped up on the kerb side and its hot spot; the local lights' specular
// widened by the source's size and capped. Compiled out without the look.
const SKY_CINE_BEAM_CUT: vec2<f32> = vec2<f32>(0.4, 0.0);
const SKY_CINE_BEAM_STEP: f32 = 2.0;
const SKY_CINE_BEAM_EDGE: f32 = 0.35;
const SKY_CINE_BEAM_GLARE: f32 = 0.031;
const SKY_CINE_BEAM_HOT: vec2<f32> = vec2<f32>(1.5, 7.0);
const SKY_CINE_BEAM_SPREAD: f32 = 0.18;
const SKY_CINE_SRC_STREET: f32 = 0.3;
const SKY_CINE_SRC_HEADLAMP: f32 = 0.09;
const SKY_CINE_SPEC_CAP: f32 = 16.0;

// shared road angle begin
const SKY_CINE_COBRA_GAIN: f32 = 2.2;
const SKY_CINE_COBRA_ALONG_COS: vec2<f32> = vec2<f32>(0.4694716, 0.1391731);
const SKY_CINE_COBRA_ACROSS_COS: vec2<f32> = vec2<f32>(0.7431448, 0.3420201);
const SKY_CINE_COBRA_ROUND: f32 = 0.5;
// sf:NIGHT_LIGHT+
/// A props street light's spot (the JS practical's cone): its penumbra over this share of the cone.
const SKY_NL_SPOT_PENUMBRA: f32 = 0.6;

// The cobra head's pool as RP-8 draws it (eo-sky `cine_lamps::nl_cobra_shape`): the
// batwing's gain 2.2 -> 1.0 and its roll-offs opened, the nadir kept at the RP-8 peak, so
// each pool shows its inverse square and the pools overlap (avg 9-17 lux, 3-4.5:1 to min).
const SKY_NL_COBRA_GAIN: f32 = 1.0;
const SKY_NL_COBRA_ALONG_COS: vec2<f32> = vec2<f32>(0.6427876, 0.1736482);
const SKY_NL_COBRA_ACROSS_COS: vec2<f32> = vec2<f32>(0.7660444, 0.3090170);
/// (`--night-light`) `sky_cine_cobra` with the NL gain and roll-offs.
fn sky_nl_cobra(l: vec3<f32>, dir: vec3<f32>) -> f32 {
    let c = l.y;
    let ax = dir.xz;
    var along2 = SKY_CINE_COBRA_ROUND;
    if (dot(ax, ax) > 1e-6) {
        let hd = -l.xz;
        let k = dot(hd, ax);
        along2 = k * k / max(dot(hd, hd) * dot(ax, ax), 1e-12);
    }
    let lo = mix(SKY_NL_COBRA_ACROSS_COS.x, SKY_NL_COBRA_ALONG_COS.x, along2);
    let hi = mix(SKY_NL_COBRA_ACROSS_COS.y, SKY_NL_COBRA_ALONG_COS.y, along2);
    return (1.0 + SKY_NL_COBRA_GAIN * max(1.0 - c * c, 0.0) * along2) * smoothstep(hi, lo, c);
}
// sf:end

/// (`--lamp-optics`) A street luminaire's candela over its nadir's, `c` the cosine
/// from the nadir: the road batwing (IES type III, as eo-sky `street_lamp_lux`
/// states it): `1 + 1.5 sin^2` up to its 60 deg peak, none past 80 deg. With the
/// nadir at 30 lux this is about 6,000 lm; on a 5.1 m post 18 lux at 5 m and 5 at
/// 10 m (the narrowed cobra with `--lamp-pool-gaps` gave 8 and 0.5: black road).
fn sky_lamp_batwing(c: f32) -> f32 {
    return (1.0 + 1.5 * min(max(1.0 - c * c, 0.0), 0.75)) * smoothstep(0.1736, 0.5, c);
}

/// The cobra head's intensity over its nadir's toward `-l` (eo-sky `cobra_shape`).
fn sky_cine_cobra(l: vec3<f32>, dir: vec3<f32>) -> f32 {
// sf:NIGHT_LIGHT+
    if (SF_NIGHT_LIGHT) {
        return sky_nl_cobra(l, dir); // (`--night-light`) the pool as RP-8 draws it
    }
// sf:end
    let c = l.y;
    let ax = dir.xz;
    var along2 = SKY_CINE_COBRA_ROUND;
    if (dot(ax, ax) > 1e-6) {
        let hd = -l.xz;
        let k = dot(hd, ax);
        along2 = k * k / max(dot(hd, hd) * dot(ax, ax), 1e-12);
    }
    let lo = mix(SKY_CINE_COBRA_ACROSS_COS.x, SKY_CINE_COBRA_ALONG_COS.x, along2);
    let hi = mix(SKY_CINE_COBRA_ACROSS_COS.y, SKY_CINE_COBRA_ALONG_COS.y, along2);
    return (1.0 + SKY_CINE_COBRA_GAIN * max(1.0 - c * c, 0.0) * along2) * smoothstep(hi, lo, c);
}

// The bare road distribution is common to a clustered receiver and a
// sampled one. For a virtual spot the pool map owns the same share of
// both lobes, including the optics blend. Ordinary spots stay separate.
fn sky_road_angle(l: vec3f, axis: vec3f, cone: f32, ca: f32, outer: f32,
                  cobra: bool, cine: bool, share: f32) -> f32 {
    var shape = cone;
    if (cobra) {
        shape = (1.0 + 1.5 * (1.0 - ca * ca)) * cone;
        if (cine) {
            shape = sky_cine_cobra(l, axis);
        }
    } else {
// sf:NIGHT_LIGHT+
        if (SF_NIGHT_LIGHT) {
            shape = smoothstep(outer, mix(outer, 1.0, SKY_NL_SPOT_PENUMBRA), ca);
        }
// sf:end
        shape *= share;
    }
    if (skyu.extra.y > 0.0) {
        shape *= pow(max(l.y, 1e-4), 1.5 * skyu.extra.y);
    }
    if (skyu.lamps.x > 0.0) {
        shape = mix(shape, sky_lamp_batwing(l.y) * share, skyu.lamps.x);
    }
    return shape * sky_dusk_lamp_share(skyu.atmo.y, skyu.lamps.x);
}
// shared road angle end

// ---- A low beam's stray light high over its cut-off (`--no-headlamp-stray`:
// the glare zone's value at every height, as before; sky_reflect.rs
// `sky_light_source`). FMVSS 108 Table XIX (every US lower-beam type): at
// most 125 cd from 10 deg up to the zenith; compliant lamps measure 37 cd (an
// NHTSA compliance test) to 104 cd (a retail LB2V lamp's report), so their
// geometric mean, 62 cd, of the 20,000 cd peak (eo-sky photometry
// `LOW_BEAM_PEAK_CD`). Up to 4 deg the glare zone's value stands (ECE R112
// zone III, 625 cd; FMVSS 108's 4U points ask at least 64 cd), falling
// between. A car at a stop line lit the signal head over it at 620 cd.
const SKY_HEAD_STRAY_ON: bool = true;
/// x..y deg over the horizontal the fall's ends; z the stray share of the peak.
const SKY_HEAD_STRAY: vec3<f32> = vec3<f32>(4.0, 10.0, 0.0031);

/// The low beam's share of its peak over the cut-off: `glare` near it, the
/// stray share high over it (`dep` deg below the horizontal).
fn sky_head_glare(glare: f32, dep: f32) -> f32 {
    if (!SKY_HEAD_STRAY_ON) {
        return glare;
    }
    return mix(glare, SKY_HEAD_STRAY.z, smoothstep(SKY_HEAD_STRAY.x, SKY_HEAD_STRAY.y, -dep));
}

// car-beam-fns

/// The low beam's vertical and horizontal shape (eo-sky `low_beam_shape`):
/// `dep` deg below the horizontal, `h` deg right of the axis.
fn sky_cine_low_beam(dep: f32, h: f32) -> f32 {
// sf:NIGHT_LIGHT+
    if (SF_NIGHT_LIGHT) {
        return sky_nl_low_beam(dep, h); // (`--night-light`) its edge on the road
    }
// sf:end
    let cut = mix(SKY_CINE_BEAM_CUT.x, SKY_CINE_BEAM_CUT.y, smoothstep(0.0, SKY_CINE_BEAM_STEP, h));
    let under = smoothstep(cut, cut + SKY_CINE_BEAM_EDGE, dep);
    let x = (h - SKY_CINE_BEAM_HOT.x) / SKY_CINE_BEAM_HOT.y;
    let hot = SKY_CINE_BEAM_SPREAD + (1.0 - SKY_CINE_BEAM_SPREAD) * exp(-x * x);
    let fall = select(1.0, (2.5 / max(dep, 1e-3)) * (2.5 / max(dep, 1e-3)), dep > 2.5);
    return mix(sky_head_glare(SKY_CINE_BEAM_GLARE, dep), hot * fall, under);
}
// sf:NIGHT_LIGHT+
// ---- (`--night-light`, the night-light track; eo-sky `cine_lamps::nl_*`, its values kept
// equal by eo-render tests/cine_lamps.rs) ----
// The low beam as the road shows it: the regulation cut-off is a tenth of a degree sharp
// on the aiming screen, but a moving car pitches +-0.5 deg on its springs and the road's
// grade bends under it (SAE J1383 aim tolerance +-0.4 deg; INFERRED: 1.2 deg in all), so
// on the asphalt the beam's edge fades over tens of metres instead of a line; the
// foreground's (2.5 deg / depression)^2 joins the hot spot without a knee. A dry road's
// sheen toward the eye stays within the CIE's reflection tables: the R3 class's
// luminance coefficient toward a standard observer rises to ~1-2.5 cd m^-2 lx^-1 at the
// most grazing light (CIE 144:2001 r-table, beta 0, tan gamma 6-12; INFERRED 1.5), where
// the GGX lobe widened by the lamp gave up to SKY_CINE_SPEC_CAP (16): a white patch.
const SKY_NL_BEAM_EDGE: f32 = 1.2;
const SKY_NL_BEAM_EDGE_ABOVE: f32 = 0.25;
const SKY_NL_ROAD_Q_MAX: f32 = 1.5;
/// (`--night-light`) `sky_cine_low_beam` with the cut-off's edge on the road and a smooth foreground.
fn sky_nl_low_beam(dep: f32, h: f32) -> f32 {
    let cut = mix(SKY_CINE_BEAM_CUT.x, SKY_CINE_BEAM_CUT.y, smoothstep(0.0, SKY_CINE_BEAM_STEP, h));
    let under = smoothstep(cut - SKY_NL_BEAM_EDGE_ABOVE * SKY_NL_BEAM_EDGE, cut + (1.0 - SKY_NL_BEAM_EDGE_ABOVE) * SKY_NL_BEAM_EDGE, dep);
    let x = (h - SKY_CINE_BEAM_HOT.x) / SKY_CINE_BEAM_HOT.y;
    let hot = SKY_CINE_BEAM_SPREAD + (1.0 - SKY_CINE_BEAM_SPREAD) * exp(-x * x);
    let q = max(dep, 0.0) / 2.5;
    let q2 = q * q;
    let fall = inverseSqrt(sqrt(1.0 + q2 * q2 * q2 * q2)); // a soft minimum of 1 and (2.5 / dep)^2
    return mix(sky_head_glare(SKY_CINE_BEAM_GLARE, dep), hot * fall, under);
}

/// A low beam's horizontal cone on the road: its outer edge at this many times the record's.
const SKY_NL_BEAM_SIDE_WIDEN: f32 = 1.5;

// sf:end

// ---- (`--weather damp` and `--look cinematic`, stage L3; eo-sky `cine_wet`,
// its values kept equal by eo-render tests/cine_wet.rs) ----
// The damp street's drying patches (`--weather damp`, any look). Under the
// look: wet ground darker and glossier (Lekner & Dorf: the albedo about
// halves), and the lights' reflections on it as a water film's: an
// anisotropic GGX lobe (F0 0.02) long along the ground toward the eye and
// narrow across it, so lamps, headlamps and shop windows draw long streaks
// down the road. Each streak light (the frame's brightest toward the eye,
// sky_streaks.wgsl, its list after the clusters' in `sky_clusters`) is
// reflected without the clusters' reach, with its luminaire's lens as the
// floor of its emission (what the eye sees of it), its reflected radiance
// never over the film's Fresnel times the lens's luminance (a mirror's
// bound); the clusters keep the light's diffuse. Compiled into the street's
// pipelines (the full variant) only with SF_CINEMATIC.
const SKY_DAMP_DRY_FLOOR: f32 = 0.3;
const SKY_CINE_WET_DARKEN: vec2<f32> = vec2<f32>(0.45, 0.55);
const SKY_CINE_WET_ROUGH: vec2<f32> = vec2<f32>(0.17, 0.26);
const SKY_CINE_STREAK_F0: f32 = 0.02;
const SKY_CINE_STREAK_ALONG: f32 = 0.14;
const SKY_CINE_STREAK_ACROSS: f32 = 0.02;
const SKY_CINE_PUDDLE_ALPHA: f32 = 0.006;
// (`--true-wet-streaks`, true_streaks.rs) one slope spread both ways, and the
// water over the asphalt's texture as the share that mirrors
const SKY_TRUE_STREAK_ALPHA: f32 = 0.05;
// (on when `skyu.more2.x` is -2: natural_sky.rs `more2`)
const SKY_ROAD_TEXTURE_MM: f32 = 0.6;
// the patch noise's level above which a share x of a road mirrors: a - b x
const SKY_MIRROR_AT: vec2<f32> = vec2<f32>(0.76, 0.53);
fn sky_film_cover(w: f32) -> f32 {
    return clamp(-0.08 * log(1.0 - clamp(w, 0.0, 0.995)) / SKY_ROAD_TEXTURE_MM, 0.0, 1.0);
}
const SKY_CINE_STREAK_LENS: f32 = 0.35;
const SKY_CINE_STREAK_HEAD_LENS: f32 = 0.06;
const SKY_STREAK_CAP: u32 = 48u;
/// Neon fascia, blade, and window sign area light kind (`eo_render::shop_lights::NEON_LIGHT_KIND`).
const SKY_NEON_KIND: u32 = 9u;
/// The street's pipelines (the full shadow variant: the city, agents, wires,
/// CC0): the props and the far layer compile none of the look's wet code.
const SKY_CINE_FULL: bool = SF_CINEMATIC && LK_SHADOW_CASCADES && LK_SHADOW_FAR;

/// (stage L3) The wet film's share at the street fragment being shaded (set
/// by `sky_wet_street` under the look; 0 elsewhere: no streaks) and its puddle's.
var<private> sky_streak_w: f32;
var<private> sky_streak_pud: f32;
/// (stage L3) Car paint's clearcoat (set by agents_draw.wgsl under the look:
/// its share, its roughness; 0 elsewhere) and the street's lights in it (the
/// clusters' loop gathers them for look_light's coat).
var<private> sky_coat: f32;
var<private> sky_coat_rough: f32;
var<private> sky_coat_lights: vec3<f32>;
// sf:INTERIOR_PBR+
/// (`--interior-pbr`) The market's interior shading compiled into this pipeline (the city's;
/// look.rs folds it out of the street and landmark classes).
const LK_INTERIOR_PBR: bool = true;
/// (`--interior-pbr`) The clearcoat on a glossy UV0 surface in the market (look_light sets it,
/// 0 elsewhere) and the tubes' reflections in it (gathered by `sky_local_lights_ao`).
var<private> sm_coat: f32;
var<private> sm_coat_lights: vec3<f32>;
/// (`--interior-pbr`) A round bottle's or jar's sparkle weight (draw.wgsl sets it; 0 on flat
/// cooler doors and deli guards, and elsewhere).
var<private> sm_bottle_sparkle: f32;

/// (`--interior-pbr`) A market practical's tube axis in the world from the enclosure's inverse
/// basis (`field.zw` the inverse across, `(rim_dir.w, rim.w)` the inverse back), its kind
/// carried by `cos_outer` (sky_lights.wgsl `lt_interior_shop`): vertical, along x, along z.
fn sky_sm_tube_axis(cos_outer: f32) -> vec3<f32> {
    if (cos_outer < -0.8) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    if (cos_outer < -0.315) {
        let ib = vec2<f32>(look.rim_dir.w, look.rim.w);
        let ax = normalize(vec2<f32>(ib.y, -ib.x) + vec2<f32>(1e-6, 0.0));
        return vec3<f32>(ax.x, 0.0, ax.y);
    }
    let ia = look.field.zw;
    let bk = normalize(vec2<f32>(-ia.y, ia.x) + vec2<f32>(1e-6, 0.0));
    return vec3<f32>(bk.x, 0.0, bk.y);
}
// sf:end
// sf:HOUSE_CYCLES_PBR+
/// (`--house-cycles-pbr`) Cycles-grade interior shading compiled into `CITY_GENERAL`
/// (folded `false` out of street/landmark/glass/special/blend/probe/wire).
const LK_HOUSE_CYCLES_PBR: bool = true;
/// (`--house-cycles-pbr`) Dielectric clearcoat glaze weight, roughness (`0.06..0.09`),
/// and accumulated local-light clearcoat speculars gathered by `sky_local_lights_ao`.
var<private> hc_coat: f32;
var<private> hc_coat_rough: f32;
var<private> hc_coat_lights: vec3<f32>;
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
/// (`--interior-pbr`, `--interior-volumes`) A 4-step quadratic march of the screen's depth
/// (0.04..0.65 m) toward the strongest unshadowed interior practical within 12 m (8 m on rough
/// matte surfaces) of the eye: contact shadows under benches, fare gates, shelves, crates and
/// balustrades on `medium` and above.
fn sky_interior_shadow(world: vec3<f32>, n: vec3<f32>, l_dir: vec3<f32>, max_dist: f32, rough: f32) -> f32 {
    if (look.ao_params.x < 0.5 || frame.copy_step.z > 0.5 || n.y < -0.5) {
        return 1.0;
    }
    let nl_i = dot(n, l_dir);
    if (nl_i <= 0.02) {
        return 1.0;
    }
    let dist = length(world - skyu.eye.xyz);
    let max_r = select(select(11.0, 7.0, rough > 0.45), 5.5, abs(n.y) < 0.35);
    let fade = 1.0 - smoothstep(max_r * 0.625, max_r, dist);
    if (fade <= 0.0) {
        return 1.0;
    }
    let dims = sky_ao_z_dims();
    let bias = max(0.014, dist * 0.0018);
    let start = world + n * bias;
    let march_len = min(0.65, max(max_dist - 0.12, 0.14));
    var hits = 0.0;
    for (var i = 1; i <= 4; i = i + 1) {
        let t = f32(i) / 4.0;
        let p = start + l_dir * (march_len * t * t);
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            break;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        let dz = zr - z;
        if (z > 0.0 && dz > bias && dz < 0.42) {
            hits = hits + 1.0;
        }
    }
    let occ = clamp(hits / (0.40 * 4.0), 0.0, 1.0);
    return 1.0 - occ * 0.46 * fade * smoothstep(0.0, 0.20, nl_i);
}

/// (`--interior-pbr`, `--interior-volumes`) The representative point (Karis 2013) of a tube of
/// radius `tube_r` from `p_c - axis * half_len` to `p_c + axis * half_len` nearest reflection
/// ray `r_dir`: `(unit_dir, dist)`.
fn sky_tube_rep(world: vec3<f32>, r_dir: vec3<f32>, p_c: vec3<f32>, t_axis: vec3<f32>, half_len: f32, tube_r: f32) -> vec4<f32> {
    let l0 = (p_c - t_axis * half_len) - world;
    let ld = t_axis * (2.0 * half_len);
    let r_dot_l0 = dot(r_dir, l0);
    let r_dot_ld = dot(r_dir, ld);
    let l0_dot_ld = dot(l0, ld);
    let ld_len2 = max(dot(ld, ld), 1e-4);
    let denom = max(ld_len2 - r_dot_ld * r_dot_ld, 1e-4);
    let t_seg = clamp((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom, 0.0, 1.0);
    var seg_p = l0 + ld * t_seg;
    let center_to_ray = dot(seg_p, r_dir) * r_dir - seg_p;
    let ctr_len = max(length(center_to_ray), 1e-4);
    seg_p = seg_p + center_to_ray * clamp(tube_r / ctr_len, 0.0, 1.0);
    let seg_dist = max(length(seg_p), 0.14);
    return vec4<f32>(seg_p / seg_dist, seg_dist);
}
// sf:end

// sf:GARAGE_LIGHTS+
/// (`--ref-lookdev`) Karis 2013 representative point for a 4-ft garage LED batten segment
/// (`p_c ± axis * half_len`, diffuser radius `tube_r`) nearest reflection ray `r_dir`.
fn gl_tube_rep(world: vec3<f32>, r_dir: vec3<f32>, p_c: vec3<f32>, t_axis: vec3<f32>, half_len: f32, tube_r: f32) -> vec4<f32> {
    let l0 = (p_c - t_axis * half_len) - world;
    let ld = t_axis * (2.0 * half_len);
    let r_dot_l0 = dot(r_dir, l0);
    let r_dot_ld = dot(r_dir, ld);
    let l0_dot_ld = dot(l0, ld);
    let ld_len2 = max(dot(ld, ld), 1e-4);
    let denom = max(ld_len2 - r_dot_ld * r_dot_ld, 1e-4);
    let t_seg = clamp((r_dot_l0 * r_dot_ld - l0_dot_ld) / denom, 0.0, 1.0);
    var seg_p = l0 + ld * t_seg;
    let center_to_ray = dot(seg_p, r_dir) * r_dir - seg_p;
    let ctr_len = max(length(center_to_ray), 1e-4);
    seg_p = seg_p + center_to_ray * clamp(tube_r / ctr_len, 0.0, 1.0);
    let seg_dist = max(length(seg_p), 0.14);
    return vec4<f32>(seg_p / seg_dist, seg_dist);
}
// sf:end

/// (`--weather damp`) How much of the film is left at a point of the street
/// an hour after rain: drying patches by noise, the crown first, the gutter
/// and the kerb side last (`kerb` m from the kerb, < 0 none).
fn sky_damp_left(p: vec2<f32>, kerb: f32) -> f32 {
    let field = 0.55 * st_noise(p / 3.1 + 11.3) + 0.45 * st_noise(p / 0.9 + 7.3) + 0.35 * sky_drain(kerb);
    return mix(SKY_DAMP_DRY_FLOOR, 1.0, smoothstep(0.3, 0.62, field));
}

/// (stage L3) The water film's anisotropic GGX (Heitz 2014; height-correlated
/// Smith), `at` along `t`, `ab` across: the BRDF (1/sr) times n.l.
fn sky_cine_film(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, t: vec3<f32>, at: f32, ab: f32) -> f32 {
    let nl = dot(n, l);
    let nv = max(dot(n, v), 1e-4);
    if (nl <= 0.0) {
        return 0.0;
    }
    let b = cross(n, t);
    let h = normalize(l + v);
    let nh = dot(n, h);
// sf:ONE_BRDF+
    let d = brdf_d_ggx_aniso(nh, dot(t, h), dot(b, h), at, ab);
    let vis = brdf_v_smith_aniso(nv, nl, dot(t, v), dot(b, v), dot(t, l), dot(b, l), at, ab);
    let f = brdf_f_schlick(max(dot(v, h), 0.0), vec3<f32>(SKY_CINE_STREAK_F0)).x;
    return f * d * vis * nl;
// sf:ONE_BRDF-
    let th = dot(t, h) / at;
    let bh = dot(b, h) / ab;
    let dd = th * th + bh * bh + nh * nh;
    let d = 1.0 / (LK_PI * at * ab * dd * dd);
    let gv = nl * length(vec3<f32>(at * dot(t, v), ab * dot(b, v), nv));
    let gl = nv * length(vec3<f32>(at * dot(t, l), ab * dot(b, l), nl));
    let vis = 0.5 / max(gv + gl, 1e-6);
    let f = SKY_CINE_STREAK_F0 + (1.0 - SKY_CINE_STREAK_F0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return f * d * vis * nl;
// sf:end
}

// Both wet surfaces and car paint see the source aimed at the receiver.
// Only a lifted street head has a separate, visible lens beyond its pool.
// The two zero cutoffs encode a legacy plain point.
fn sky_streak_cone(li: SkyLight, ca: f32) -> f32 {
    if (li.kind == 2u && li.cos_outer == 0. && li.cos_inner == 0.) { return 1.; }
    var shape = select(0., 1., ca >= li.cos_outer);
    if (li.cos_inner > li.cos_outer) { shape = smoothstep(li.cos_outer, li.cos_inner, ca); }
    return select(shape, max(shape, SKY_CINE_STREAK_LENS), li.kind == 3u && li.size > 0.);
}

/// (stage L3) The streak lights' reflections in the wet film at a street
/// point. Source lighting applies the range window. A street lamp keeps
/// the larger of the pool and lens radiance toward this point.
// sf:SOURCE_LIGHTING+
// The streak list is global. Apply the same radial window as the clustered
// direct light, even when this receiver belongs to a different cluster.
fn sky_streak_window(li: SkyLight, d2: f32) -> f32 {
    // Dedicated rear strands (sky_lamp_streaks.wgsl) carry no cluster
    // radius or map. Their source power already includes their own fade.
    if (li.kind == 64u && li.range == 0.0 && li.pad == 0.0) { return 1.0; }
    if (li.range <= 0.0) { return 0.0; }
// sf:SOURCE_LIGHTING&PHOTOREAL_CITY+
    let ph_night = smoothstep(0.35, 0.75, skyu.night.z);
    let ph_rng_k = select(1.0, select(1.42, 1.38, li.kind == 4u && li.cos_outer >= 0.0), ph_night > 0.01 && (li.kind == 0u || li.kind == 3u || (li.kind == 4u && li.cos_outer >= 0.0)));
    let r_max = max(li.range * ph_rng_k, 1e-4);
// sf:SOURCE_LIGHTING&!PHOTOREAL_CITY+
    let r_max = max(li.range, 1e-4);
// sf:SOURCE_LIGHTING+
    let r2 = d2 / (r_max * r_max);
    let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return w * w;
}
// sf:INTERIOR_VOLUMES+
fn sky_cine_streaks(world: vec3f, n: vec3f, v: vec3f, thin_glass: bool, receiver: IvLightReceiver) -> vec3f {
// sf:INTERIOR_VOLUMES-
fn sky_cine_streaks(world: vec3f, n: vec3f, v: vec3f, thin_glass: bool) -> vec3f {
// sf:end
    let g = skyu.lights.yzw;
    let base = g.x * g.y * g.z * (1u + SKY_CLUSTER_CAP);
    // (`--lamp-streaks`) the cars' rear lamps appended to the list (`sky_ls_lamps`; none without)
    let count = min(sky_clusters[base], SKY_STREAK_CAP + sky_ls_lamps());
    // the tangent along the ground toward the eye (the streak's length)
    var t = v - n * dot(v, n);
    if (dot(t, t) < 1e-8) {
        t = cross(n, vec3<f32>(1.0, 0.0, 0.0));
    }
    t = normalize(t);
    // (`--wet-surfaces`) a puddle's own lobe, and in rain its rings' (`sky_w2_lobe`; 0 without)
    let a_pud = select(SKY_CINE_PUDDLE_ALPHA, max(SKY_CINE_PUDDLE_ALPHA, sky_w2_pud_alpha), SKY_W2_FULL);
    // (`--wet-relief`) the film's lobes as smooth as the surface under it (`sky_wr_film_k`; 1 without)
    let a_k = select(1.0, sky_wr_alpha_k, SKY_WR_FULL);
    let true_streaks = skyu.more2.x < -1.5;
    let film_along = select(SKY_CINE_STREAK_ALONG, SKY_TRUE_STREAK_ALPHA, true_streaks);
    let film_across = select(SKY_CINE_STREAK_ACROSS, SKY_TRUE_STREAK_ALPHA, true_streaks);
    let a_along = mix(film_along * a_k, a_pud, sky_streak_pud);
    let a_across = mix(film_across * a_k, a_pud, sky_streak_pud);
    let ring_w = select(0.0, sky_w2_ring * sky_streak_pud, SKY_W2_FULL);
    let r_along = mix(film_along, SKY_W2_RING_LOBE.y, sky_streak_pud);
    let r_across = mix(film_across, SKY_W2_RING_LOBE.y, sky_streak_pud);
    let lobes = select(1, 2, SKY_W2_FULL && ring_w > 0.0);
    // Subtle asphalt micro-aggregate slope breakup on non-puddle wet film so
    // night taillight and streetlamp streaks shimmer organically over coarse road grain.
    var ns = n;
    let film_grain = 1.0 - sky_streak_pud;
    if (film_grain > 0.02 && n.y > 0.7) {
        let dist_s = length(world - skyu.eye.xyz);
        let fp_s = dist_s * 2.0 * skyu.cluster.z / max(skyu.res.y, 1.0) / max(abs(dot(n, v)), 0.08);
        let gk = (1.0 - smoothstep(0.015, 0.14, fp_s)) * film_grain;
        if (gk > 0.01) {
            let p1 = world.xz * 7.5;
            let p2 = world.xz * 19.0 + vec2<f32>(4.3, 11.7);
            let w1 = select(0.65, 0.55, SF_PHOTOREAL);
            let w2 = 1.0 - w1;
            let gx = (st_noise(p1 + vec2<f32>(0.25, 0.0)) - st_noise(p1)) * w1
                + (st_noise(p2 + vec2<f32>(0.25, 0.0)) - st_noise(p2)) * w2;
            let gz = (st_noise(p1 + vec2<f32>(0.0, 0.25)) - st_noise(p1)) * w1
                + (st_noise(p2 + vec2<f32>(0.0, 0.25)) - st_noise(p2)) * w2;
            let grain_amp = select(0.14, 0.34, SF_PHOTOREAL);
            ns = normalize(n + vec3<f32>(gx, 0.0, gz) * (grain_amp * gk));
        }
    }
    var out = vec3<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let li = sky_lights[sky_clusters[base + 1u + k]];
        if (li.pad < -500. && world.y < li.pad + 1000.) { continue; }
        let d = li.pos - world;
        let d2_raw = dot(d, d);
        let d2 = max(d2_raw, 0.04);
// sf:SOURCE_LIGHTING+
        var incident = sky_streak_window(li, d2_raw);
        if (incident <= 0.0 || li.intensity <= 0.0) { continue; }
// sf:end
        let dist = sqrt(max(d2_raw, 1e-8));
        let l = d / dist;
        if (dot(ns, l) <= 0.0) {
            continue;
        }
        let ca = dot(-l, li.dir);
        var shape = 1.0;
        var src = SKY_CINE_SRC_STREET;
        if (li.kind == 0u) {
            shape = max(sky_cine_cobra(l, li.dir), SKY_CINE_STREAK_LENS);
        } else if (li.kind == 2u || li.kind == 3u) {
            shape = sky_streak_cone(li, ca);
        } else if (li.kind == 1u) {
            let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
            let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
            let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
            let hr = vec2<f32>(-ha.y, ha.x);
            let side = smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
            shape = max(sky_cine_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578) * side, SKY_CINE_STREAK_HEAD_LENS * smoothstep(-0.2, 0.2, dot(hl, ha)));
            if (SF_WET_OPTICS) {
                // Match the direct low beam footprint and near-field attenuation.
                let near = min(max(dist, 0.4) / 6.5, 1.0);
                let beam = sky_cine_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578);
                shape = max(beam, SKY_CINE_STREAK_HEAD_LENS) * side * near * near;
            }
// sf:CAR_BEAMS+
            let cb = car_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578, li.size > 0.5);
            shape = max(cb, SKY_CINE_STREAK_HEAD_LENS * smoothstep(-0.2, 0.2, dot(hl, ha))) * side;
// sf:end
            if (TRUE_SOURCES && li.size < 0.5) {
                shape = sf_head_lamp_shape(l, li.dir); // (head_lamp.rs) the rule's beam
            }
            src = SKY_CINE_SRC_HEADLAMP;
        } else if (li.kind == SKY_NEON_KIND) {
            // Neon fascia/blade/window sign: soft broad area lobe reflected down wet
            // asphalt with grazing wrap for protruding glass tubes and real sign radius.
            shape = max(smoothstep(li.cos_outer, li.cos_inner, ca), 0.22 * smoothstep(-0.6, 0.15, ca));
            src = clamp(0.5 * sqrt(max(li.size, 0.12)), 0.16, 1.15);
        } else if (li.kind >= 4u) {
            shape = smoothstep(li.cos_outer, li.cos_inner, ca);
            if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
                shape = sf_rear_lamp_shape(-l, li.dir); // (`--car-lamps`) a car's rear lamp's field (agents.rs)
            }
            if ((SF_SIGNAL_SPILL || SF_REAR_LAMPS) && (li.kind == NT_SIGNAL_KIND || li.kind == NT_REAR_KIND)) {
                // (`--signal-spill`, `--rear-lamps`) its lobe toward the film
                shape = nt_lobe(-l, li.dir, select(NT_REAR_V, NT_SIGNAL_V, li.kind == NT_SIGNAL_KIND), select(NT_REAR_H, NT_SIGNAL_H, li.kind == NT_SIGNAL_KIND));
            }
            src = 0.5 * sqrt(max(li.size, 0.0));
// sf:GARAGE_LIGHTS+
            if (li.kind == GL_KIND) {
                // (`--garage-lights`) a garage luminaire: a Lambertian downlight, on its storey alone
                shape = max(ca, 0.0) * select(0.0, 1.0, world.y >= li.pos.y - li.size);
                src = 0.1;
            }
// sf:end
        }
        // the source's size widens the lobe both ways (as the clusters' specular)
        if (shape <= 0.0) { continue; }
// sf:INTERIOR_VOLUMES+
        if (!iv_receives_lamp(receiver, li.pos, (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.)) { continue; }
// sf:SOURCE_LIGHTING+
        // Use the surface normal for map bias. The film grain only shapes
        // the lobe. Unassigned or uncovered maps keep the range fade.
        if (LS_SHADER && li.pad >= 1.0 && !thin_glass) {
            incident *= ls_light_visibility(u32(li.pad) - 1u, world, n);
            if (incident <= 0.0) { continue; }
        }
// sf:end
        let wide = src / (2.0 * dist);
        // (`--wet-surfaces`, in rain) the rings' lobe over their share (one
        // call site: the lit pipelines stand at Apple's compiler's limit)
        let is_day_tail = SF_PHOTOREAL && !true_streaks && !TRUE_SOURCES && li.kind == 64u && skyu.night.z < 0.25;
        let al_base = select(a_along, max(a_along, 0.15), is_day_tail);
        let ac_base = select(a_across, max(a_across, 0.068), is_day_tail);
        var f = 0.0;
        for (var lb = 0; lb < lobes; lb = lb + 1) {
            let second = lb == 1;
            let wl = select(select(1.0, 1.0 - ring_w, lobes == 2), ring_w, second);
            f = f + wl * sky_cine_film(ns, v, l, t, min(select(al_base, r_along, second) + wide, 1.0), min(select(ac_base, r_across, second) + wide, 1.0));
        }
        // a mirror's bound: no more than the film's Fresnel (<= 1) times the source's luminance
        var e = li.intensity * shape / d2;
        if (is_day_tail) {
            // Daytime overcast wet rear lamps (card5 Pin 1): natural short-to-medium crimson pools
            // clustered right behind bumpers & across the crosswalk (no 25 m neon laser stripes).
            e = pow(max(e * 18.0, 0.0), 0.76) / 18.0 * 1.15 * exp(-dist * 0.125);
        }
// sf:SOURCE_LIGHTING+
        e *= incident;
// sf:end
        var hue_gain = 1.0;
        if (SF_STANDING_WATER && !true_streaks && !TRUE_SOURCES) {
            // (`--standing-water`) signals, signs and lanterns: their coloured
            // trails were lost under the white lamps'
            let top = max(li.color.r, max(li.color.g, li.color.b));
            let sat = (top - min(li.color.r, min(li.color.g, li.color.b))) / max(top, 1e-4);
            hue_gain = 1.0 + 2.5 * smoothstep(0.3, 0.85, sat);
        }
        out = out + li.color * (e * hue_gain) * min(f, d2 / (LK_PI * src * src));
    }
    // Suppress grazing streak fireflies along sharply bent curb arrises & tilted curb-ramp flares
    // (`n.y < 0.90`) while keeping 100% full headlight/streetlamp streaks on wet streets & puddles.
    let streak_up = smoothstep(0.78, 0.96, n.y);
    // (`--standing-water`) the trails' strength, `skyu.more2.x`
    // (`--true-sources`: a road returns no more of a lamp than the lamp sends)
    let wet_gain = select(1.0, skyu.more2.x, skyu.more2.x > 0.0 && !TRUE_SOURCES);
    if (true_streaks) {
        return out * (max(sky_film_cover(sky_streak_w), sky_streak_pud) * streak_up);
    }
    return out * (sky_streak_w * streak_up * wet_gain);
}

/// The clustered city lights at a surface.
// sf:SOURCE_LIGHTING+
var<private> sky_retroreflector: bool;

// Redirect 1/32 of the plate diffuse power into a reciprocal return lobe.
// Its projected solid angle is at most 2*pi/(512+2), attained at normal
// incidence. The 257 factor thus cannot add power, even for a white plate.
// The broad street pool (sky.rs BOUNCE_LIGHT_KIND, 5) is indirect.
fn sky_source_diffuse(d: vec3<f32>, l: vec3<f32>, v: vec3<f32>, direct: bool) -> vec3<f32> {
    if (!direct || !sky_retroreflector) { return d; }
    let retro = pow(clamp(dot(l, v), 0.0, 1.0), 512.0);
    return d * (31.0 / 32.0 + (257.0 / 32.0) * retro);
}
// sf:end
// (street_retro.rs) The coefficient per lux square to the beam at the observation angle
// (|v - l| radians): sheeting and plates cd/lx/m2, paint its R_L in cd/m2/lx.
fn sky_retro_ra(d: vec3<f32>, cos_ent: f32, kind: f32) -> f32 {
    let a2 = dot(d, d);
    let cut = 1.0 - smoothstep(0.07, 0.14, sqrt(a2));
    let ent = pow(clamp(cos_ent, 0.0, 1.0), 5.0);
    if (kind > 2.5) {
        return 95.0 / (1.0 + a2 / 3.36e-5) * ent * cut;
    }
    if (kind > 1.5) {
        return 0.224 / (1.0 + a2 / 6.76e-4) * cut;
    }
    return 490.0 / (1.0 + a2 / 3.36e-5) * ent * cut;
}

fn sky_local_lights(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, diffuse: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    return sky_local_lights_ao(world, n, v, diffuse, f0, rough, 1.0);
}

// sf:LEAF_SHADE+
// (`--leaf-shade`, set by props_draw.wgsl on a palm's or a street tree's
// pixels; w 0 everywhere else) the crown the point stands in: its centre (xyz)
// and radius (w, m), and its leaf area's extinction (x per metre, uniform in
// the crown; y m, its radial part's C in sigma(r) = C / r^2: the fronds of a
// palm all leave the heart, so their leaf area per volume falls as the square
// of the distance from it).
var<private> sky_leaf: vec4<f32> = vec4<f32>(0.0);
var<private> sky_leaf_k: vec2<f32> = vec2<f32>(0.0);
// true in the props' module alone (look.rs `props_city_source`): every other
// pipeline's lights' loop compiles as before, its registers untouched.
const SKY_LEAF_ON: bool = false;

/// (`--leaf-shade`) The share of a light at `lp` that reaches `p` through the
/// crown's leaves (Beer-Lambert over the segment's optical depth inside the
/// crown: the uniform part's length, and the radial part's C / b (atan(t1 / b)
/// - atan(t0 / b)), b the segment line's distance from the centre, at least a
/// tenth of the radius: the heart and the trunk's top).
fn sky_leaf_t(p: vec3<f32>, lp: vec3<f32>) -> f32 {
    let d = lp - p;
    let len = max(length(d), 1e-4);
    let w = d / len;
    let oc = p - sky_leaf.xyz;
    let b = dot(oc, w);
    let disc = b * b - (dot(oc, oc) - sky_leaf.w * sky_leaf.w);
    if (disc <= 0.0) {
        return 1.0;
    }
    let r = sqrt(disc);
    let t0 = max(-b - r, 0.0);
    let t1 = min(-b + r, len);
    if (t1 <= t0) {
        return 1.0;
    }
    var tau = sky_leaf_k.x * (t1 - t0);
    if (sky_leaf_k.y > 0.0) {
        // atan(u1) - atan(u0) in one atan (u1 > u0: the difference lies in (0, pi))
        let bl = max(sqrt(max(dot(oc, oc) - b * b, 0.0)), 0.1 * sky_leaf.w);
        let u1 = (t1 + b) / bl;
        let u0 = (t0 + b) / bl;
        let q = 1.0 + u1 * u0;
        tau = tau + sky_leaf_k.y / bl * (atan((u1 - u0) / q) + select(0.0, 3.14159265, q < 0.0));
    }
    return exp(-tau);
}
// sf:end
// sf:SUPERMARKET+
/// Geometric surface normal passed from `look_light` so station/market practicals and street lamps
/// respect the macro horizon (eliminating 4K bump-map light-bleed sparkles through solid walls and
/// grazing specular fireflies when `SF_AAA_BRDF` is off).
var<private> sky_loc_ng: vec3<f32> = vec3<f32>(0.0);
// sf:end
/// `sky_local_lights` with the surface's occlusion `ao` (lighting,
/// `--light-shadows`, `--headlight-shadows`; light_shadow.rs): while they are
/// on, a light's record carries in its spare word its shadow map's tile + 1
/// (or -1: no map), and each light is then multiplied by `ao` and its shadow
/// (light_shadow_use.wgsl `ls_light_visibility`). Off, every record's word
/// is 0 and nothing here changes.
// Geometric pavement normal, set by the street shader for the photometric beam.
// The normal map can redistribute reflections, but cannot increase projected area.
var<private> sky_headlamp_pavement_n: vec3<f32>;
// sf:SOURCE_LIGHTING+
var<private> sky_street_pool: vec4f;
// sf:end
// sf:RESTIR_DI+
var<private> sky_rdi_opaque: bool;
var<private> sky_rdi_diffuse: bool;
// sf:PT_RESTIR_DI+
var<private> rtg_di_active: bool = false;
var<private> sky_restir_direct_scale: f32 = 1.0;
// sf:end

// The surface being shaded is a car mirror's silvered glass (agents_draw.wgsl sets it): it takes
// no lamp of its own. A mirror has no light on it to show; what stands before it, lamps and all,
// is what its ray finds. Lit directly, it showed the car's own rear and reversing lamps through
// the body as a white sheet.
var<private> sky_silvered: bool;

// shared bay begin
// --night-irradiance. A lit bay is a one-sided Lambertian disc of the
// window's area. Integrate the vector irradiance over the disc, divided
// by pi times its luminance. The normal and radial components follow
// from integrating h * (d + offset) / |d + offset|^4 in polar coordinates.
// The rational form avoids cancellation in the far field. The projection
// is exact with a fully visible disc, conservative at the receiver horizon.
fn sky_bay_factor(d: vec3f, axis: vec3f, n: vec3f, radius_sq: f32) -> f32 {
    let h = -dot(d, axis);
    if (h <= 0.0) { return 0.0; }
    let d2 = dot(d, d);
    let k = d2 - radius_sq;
    let q = max(sqrt(k * k + 4.0 * h * h * radius_sq), 1e-8);
    var axial = 0.5 * (1.0 - k / q);
    if (k >= 0.0) {
        axial = (2.0 * h * h * radius_sq) / (q * (q + k));
    }
    let radial = (2.0 * h * radius_sq) / (q * (q + d2 + radius_sq));
    let vector = radial * (d + h * axis) - axial * axis;
    return clamp(dot(n, vector), 0.0, 1.0);
}

// sf:SOURCE_LIGHTING+
// Source lighting uses the same area, facing and near field for a raster
// receiver and the ray that takes over its diffuse term. Keep the three
// factors separate for the raster specular and visibility paths.
fn sky_bay_response(d: vec3f, axis: vec3f, n: vec3f, size: f32,
                    ca: f32, nl: f32, d2: f32, rated: bool) -> vec3f {
    if (rated || TRUE_SOURCES) {
        // The disc projection includes both cosines and the inverse square.
        let radius_sq = max(size, 1e-4) / LK_PI;
        return vec3f(sky_bay_factor(d, axis, n, radius_sq), radius_sq, 1.0);
    }
    let area = max(size, 0.5);
    let shape = max(ca, 0.0);
    let d2_eff = d2 + area / LK_PI;
    return vec3f(shape, d2_eff, nl);
}
// sf:end
// shared bay end

// shared lamp window begin
// The cluster radius is a culling bound. Preserve the lamp's candela
// through the useful part of the beam and feather the outer quarter.
// Here the path is source to surface. Surface to camera is in the volume.
fn sky_lamp_transmission(range_sq_fraction: f32, distance_m: f32, extinction: f32) -> f32 {
    let window = 1.0 - smoothstep(0.75 * 0.75, 1.0, range_sq_fraction);
    if (transport_fast() && extinction == 0.0) { return window; }
    return window * exp(-extinction * distance_m);
}

fn sky_lamp_window(r2: f32, dist: f32, y: f32, height: f32) -> f32 {
    let below = skyu.cloud3.y - 0.5 * (y + height);
    let sigma = select(0.0, skyu.cloud3.x * smoothstep(0.0, max(skyu.cloud3.z, 1.0), below),
                       sky_on(skyu.flags.x, SKY_FOG));
    return sky_lamp_transmission(r2, dist, sigma);
}

// shared lamp window end

fn sky_local_lights_ao(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, pigment: vec3<f32>, f0: vec3<f32>, rough: f32, ao: f32) -> vec3<f32> {
    if (lk_regional_view() || !sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u || frame.copy_step.z > 0.5 || sky_silvered) {
        return vec3<f32>(0.0);
    }
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz <= 0.0 || vz > skyu.cluster.y) {
        return vec3<f32>(0.0);
    }
    let vx = dot(rel, skyu.cam_right.xyz);
    let vy = dot(rel, skyu.cam_up.xyz);
    let ndc = vec2<f32>(vx / (vz * skyu.cluster.z * skyu.cluster.w), vy / (vz * skyu.cluster.z));
    let g = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(g.x), 0.0, f32(g.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(g.y), 0.0, f32(g.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(g.z), 0.0, f32(g.z) - 1.0));
    let c = (tz * g.y + ty) * g.x + tx;
    let count = min(sky_clusters[c], SKY_CLUSTER_CAP);
    if (count == 0u && !(LK_STREAKS && SKY_CINE_FULL && sky_streak_w > 0.0)) {
        return vec3<f32>(0.0);
    }
    let base = g.x * g.y * g.z + c * SKY_CLUSTER_CAP;
    var out = vec3<f32>(0.0);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
    // (`--interior-pbr`, `--interior-volumes`) interior practicals gathered apart for 4-step contact shadows
    var int_out = vec3<f32>(0.0);
    var dom_e = 0.0;
    var dom_l = vec3<f32>(0.0, 1.0, 0.0);
    var dom_dist = 1.0;
    var int_pbr = false;
    let r_refl = reflect(-v, n);
    let is_thin_glass_loc = rough < 0.14 && f0.r < 0.06 && max(pigment.r, max(pigment.g, pigment.b)) < 1e-4;
// sf:end
// sf:INTERIOR_PBR+
    int_pbr = int_pbr || (LK_INTERIOR_PBR && look.hemi_ground.w > 0.5);
// sf:end
// sf:INTERIOR_VOLUMES+
    int_pbr = int_pbr || iv_tube_on;
// sf:end
    let cine = SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
// sf:SUPERMARKET+
    let loc_has_ng = dot(sky_loc_ng, sky_loc_ng) > 0.5;
    let loc_n_dev = select(0.0, clamp(1.0 - dot(n, sky_loc_ng), 0.0, 1.0), loc_has_ng);
    let loc_wet_floor = loc_has_ng && sky_loc_ng.y > 0.7 && rough < 0.25;
// sf:end
// sf:GARAGE_LIGHTS+
    var gl_deck = 0.0; // (`--garage-lights`) the deck fill's light here (the most of its pieces')
// sf:end
// sf:INTERIOR_VOLUMES+
    var lamp_room = -1; // (`--true-sources`) the sealed room this surface is in
    let lamp_air = iv_air(world, n);
    var lamp_parts = 0u;
    if (TRUE_SOURCES) {
        lamp_room = iv_room_at(lamp_air);
        lamp_parts = iv_room_parts(lamp_room, lamp_air);
    }
// sf:end
// sf:PT_RESTIR_DI+
    let di_loop_count = select(count, 0u, sky_restir_direct_scale <= 0.001);
    for (var k = 0u; k < di_loop_count; k = k + 1u) {
// sf:PT_RESTIR_DI-
    for (var k = 0u; k < count; k = k + 1u) {
// sf:end
        let li = sky_lights[sky_clusters[base + k]];
// sf:GARAGE_LIGHTS+
        if (li.kind == GL_DECK_KIND) {
            gl_deck = max(gl_deck, gl_deck_e(li, world, n));
            continue;
        }
// sf:end
        // (`--lamps-stay-on-their-storey`)
        if (li.pad < -500.0 && world.y < li.pad + 1000.0) {
            continue;
        }
        let d = li.pos - world;
        let d2_raw = dot(d, d);
// sf:PHOTOREAL_CITY-
        let r_max = max(li.range, 1e-4);
// sf:PHOTOREAL_CITY+
        // (`--photoreal`) the night street, cobra and shop-spot lights' reach (`ph_rng_k`)
        let ph_night = smoothstep(0.35, 0.75, skyu.night.z);
        let ph_rng_k = select(1.0, select(1.42, 1.38, li.kind == 4u && li.cos_outer >= 0.0), ph_night > 0.01 && (li.kind == 0u || li.kind == 3u || (li.kind == 4u && li.cos_outer >= 0.0)));
        let r_max = max(li.range * ph_rng_k, 1e-4);
// sf:end
        if (d2_raw >= r_max * r_max) {
            continue;
        }
        let is_neon = li.kind == SKY_NEON_KIND;
        let is_shop = li.kind == 4u && li.cos_outer >= 0.0;
        let rated = transport_enabled(2048u) && (li.kind == 0u || li.kind == 3u || is_shop || is_neon);
        if (!is_neon && dot(n, d) <= 0.0) {
            continue;
        }
        // A one-sided window cannot light a receiver behind its plane.
        if (transport_fast() && rated && is_shop && -dot(d, li.dir) <= 0.0) {
            continue;
        }
        let d2 = max(d2_raw, 0.04);
        // The finite-emitter near clamp belongs in attenuation only. A
        // short-range dimmer still needs its real cone and range window.
        let geometric_d2 = select(d2, max(d2_raw, 1e-8), SF_SOURCE_LIGHTING || rated);
        let dist = sqrt(geometric_d2);
        let l = d / dist;
        let r2 = geometric_d2 / (r_max * r_max);
        let w = clamp(1.0 - r2 * r2, 0.0, 1.0);
        var w2 = w * w;
        if (rated && !transport_fast()) {
            w2 = sky_lamp_window(r2, dist, world.y, li.pos.y);
        }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
        if (!SF_SOURCE_LIGHTING && (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0 && w2 < 0.015) {
            continue;
        }
        if (is_thin_glass_loc && dot(r_refl, l) < 0.20) {
            continue;
        }
// sf:end
        let ca = dot(-l, li.dir);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
        if ((li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0 && ca <= li.cos_outer) {
            continue;
        }
// sf:end
// sf:INTERIOR_VOLUMES+
        // (`--true-sources`) a lamp lights its own space: no light through a wall
        // (after the cheap tests: this one reads the rooms' boxes)
        if (TRUE_SOURCES && !iv_lamp_shares(lamp_room, lamp_parts, lamp_air, li.pos, (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0)) {
            continue;
        }
// sf:end
        var shape = 1.0;
        var li_col = li.color;
// sf:GARAGE_LIGHTS+
        var gl_soffit_wash = false;
// sf:end
        if (li.kind == 0u) {
            shape = sky_road_angle(l, li.dir, smoothstep(li.cos_outer, li.cos_inner, ca),
                                   ca, li.cos_outer, true, cine, 1.0);
// sf:SOURCE_LIGHTING+
            if (li.pad >= -1.0 && (fract(li.pad) == 0.25 || fract(li.pad) == 0.375)) { shape *= 1. - sky_street_pool.w; }
// sf:end
        } else if (li.kind == 1u) {
            // A low beam as UN ECE R112 shapes one: the hot spot just under
            // the cut-off (0.6-2.5 deg down), the foreground falling as
            // (2.5 deg / depression)^2 (an even ~10-30 lux carpet a few metres
            // out, not a hot spot), above the cut-off the glare zone's
            // ~625 cd of the 20,000 cd peak (B50L: 0.031); sideways the
            // cone (0.42 rad, penumbra 0.55); and the JS near-field limit
            // (VEHICLE_LIGHTS: x (d / 6.5)^2 inside 6.5 m, d >= 0.4 m).
            let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
            var vert = 1.0;
            if (dep < 0.6) {
                vert = sky_head_glare(0.031, dep); // high over the cut-off, the stray light
            } else if (dep < 1.3) {
                vert = mix(0.031, 1.0, (dep - 0.6) / 0.7);
            } else if (dep > 2.5) {
                vert = (2.5 / dep) * (2.5 / dep);
            }
            let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
            let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
            let side = smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
            let near = clamp(max(dist, 0.4) / 6.5, 0.0, 1.0);
            if (cine) {
                // (`--look cinematic`) the cut-off stepped up on the kerb side
                // (right of the heading: (-z, x)) and the hot spot.
                let hr = vec2<f32>(-ha.y, ha.x);
                vert = sky_cine_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578);
            }
// sf:NIGHT_LIGHT+
            if (SF_NIGHT_LIGHT && cine) {
                // (`--night-light`) the cone's outer edge opened (its foreground's spread), so the
                // pool fades sideways into the road instead of ending in two lines from the car
                let wide = cos(min(acos(clamp(li.cos_outer, -1.0, 1.0)) * SKY_NL_BEAM_SIDE_WIDEN, 1.5));
                let side_nl = smoothstep(wide, li.cos_inner, dot(hl, ha));
                shape = vert * side_nl * near * near;
            } else {
// sf:end
            shape = vert * side * near * near;
// sf:NIGHT_LIGHT+
            }
// sf:end
// sf:CAR_BEAMS+
            let right = vec2<f32>(-ha.y, ha.x);
            let hold = clamp(max(dist, 0.4) / CAR_BEAM_NEAR_M, 0.0, 1.0);
            shape = car_beam(dep, atan2(dot(hl, right), dot(hl, ha)) * 57.29578, li.size > 0.5) * side * hold * hold;
// sf:end
                if (TRUE_SOURCES && li.size < 0.5) {
                shape = sf_head_lamp_shape(l, li.dir); // (head_lamp.rs) the rule's beam
            }
        } else if (li.kind >= 2u) {
            // A props street light: the JS lamp practical's spot (three.js
            // SpotLight: smoothstep(cos angle, cos (angle (1 - penumbra))));
            // a shop window's light (kind 4, `--shop-light`) its window's lobe the same way.
            shape = smoothstep(li.cos_outer, li.cos_inner, ca);
            if (li.kind == 3u) {
                var share = 1.0;
// sf:SOURCE_LIGHTING+
                if (li.pad >= -1.0 && (fract(li.pad) == 0.25 || fract(li.pad) == 0.375)) { share = 1. - sky_street_pool.w; }
// sf:end
                if (li.size > 0.0 && li.dir.y < -0.99) {
                    shape = sky_road_angle(l, li.dir, shape, ca, li.cos_outer, false, cine, share);
                } else {
                    shape *= share;
                }
            }
            if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
                shape = sf_rear_lamp_shape(-l, li.dir); // (`--car-lamps`) a car's rear lamp's field (agents.rs)
            }
            if ((SF_SIGNAL_SPILL || SF_REAR_LAMPS) && (li.kind == NT_SIGNAL_KIND || li.kind == NT_REAR_KIND)) {
                // (`--signal-spill`, `--rear-lamps`) a signal lens's or rear lamp's lobe (eo-sky
                // lights `SIGNAL_LOBE`, `REAR_LOBE`); a signal's beam lights nothing nearer
                // it than NT_SIGNAL_CLEAR_M (what stood there would hide the lens).
                let sig = li.kind == NT_SIGNAL_KIND;
                shape = nt_lobe(-l, li.dir, select(NT_REAR_V, NT_SIGNAL_V, sig), select(NT_REAR_H, NT_SIGNAL_H, sig)) * select(1.0, smoothstep(0.75 * NT_SIGNAL_CLEAR_M, NT_SIGNAL_CLEAR_M, dist), sig);
            }
// sf:GARAGE_LIGHTS+
            if (li.kind == GL_KIND) {
                let near_w = gl_near(world);
                if (GL_CINEMATIC && ca <= 0.0 && n.y < -0.45 && world.y >= li.pos.y - 0.02 && world.y <= li.pos.y + 0.26) {
                    // (`--garage-cinematic`, `--ref-lookdev`) localized soffit wash halo around each 4-ft LED batten
                    let h2 = dot(d.xz, d.xz);
                    let sof_k = select(0.42, 0.44, SF_REF_LOOKDEV);
                    let sof_d = select(0.52, 0.94, SF_REF_LOOKDEV);
                    shape = sof_k * exp(-h2 * sof_d) * near_w;
                    gl_soffit_wash = true;
                } else {
                    // (`--garage-lights`) a garage luminaire: a Lambertian downlight (I0 cos), lighting
                    // only its own storey (down to `size` under it: no light through the deck below),
                    // handed over to its deck's fill away from the eye
                    let ca_pos = max(ca, 0.0);
                    let gl_day_s = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
                    let ca_sh = select(ca_pos, pow(ca_pos, mix(1.48, 1.12, gl_day_s)), SF_REF_LOOKDEV);
                    shape = ca_sh * select(0.0, 1.0, world.y >= li.pos.y - li.size) * near_w;
                }
                if (GL_CINEMATIC) {
                    // Subtle per-fixture ballast/LED-tube ageing: ±10% flux + gentle 4100K..4800K CCT drift.
                    // Daytime boosts motivated LED pools relative to bright open-bay exposure while
                    // nighttime stays restrained & moody so floor specular & bounce carry the contrast.
                    let fh = fract(sin(dot(floor(li.pos.xz * 2.0) + vec2<f32>(floor(li.pos.y * 0.5) * 3.1, 0.0), vec2<f32>(12.9898, 78.233))) * 43758.5453);
                    let flux_v = mix(0.90, 1.10, fh);
                    let cct_t = fract(fh * 13.7);
                    let cct_mod = mix(vec3<f32>(1.06, 0.99, 0.91), vec3<f32>(0.94, 0.99, 1.07), cct_t);
                    let gl_day_t = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
                    let gl_down_g = select(mix(2.25, 3.55, gl_day_t), mix(0.76, 2.75, gl_day_t), SF_REF_LOOKDEV);
                    let gl_sof_g = select(mix(0.92, 1.75, gl_day_t), mix(0.84, 1.45, gl_day_t), SF_REF_LOOKDEV);
                    let pr_warm = select(vec3<f32>(1.0), vec3<f32>(1.03, 1.00, 0.94), SF_REF_LOOKDEV);
                    li_col = li_col * cct_mod * pr_warm * (select(gl_down_g, gl_sof_g, gl_soffit_wash) * flux_v);
                }
            }
// sf:end
        }
        let nl_raw = dot(n, l);
        var nl = max(nl_raw, 0.0);
        if (SF_NIGHT_PHOTOMETRY && li.kind == 1u && sky_headlamp_pavement_n.y > 0.0) {
            nl = min(nl, max(dot(sky_headlamp_pavement_n, l), 0.0));
        }
        // (`--car-lights`) the road sends a headlamp's light back toward its driver
        // car-beam-site: if (li.kind == 1u && sky_headlamp_pavement_n.y > 0.0) { nl = car_road_retro(nl, dot(v, l)); }
        var d2_eff = d2;
        if (is_neon) {
            // Extended rect/line neon emitter: soft horizon wrap around adjacent masonry
            // and awnings plus finite-area near-field softening without point hot-spots.
            let area = max(li.size, 0.12);
            let sin_a = clamp(0.5 * sqrt(area) / max(dist, 0.25), 0.0, 0.85);
            nl = clamp((nl_raw + 0.35 * sin_a) / (1.0 + 0.35 * sin_a), 0.0, 1.0);
            d2_eff = d2 + 0.35 * area;
        } else if (is_shop) {
            // Extended glazed storefront bay: recessed-jamb reveal lobe, transom/canopy
            // upward cutoff, finite-area recess denominator, and glazing transmittance so
            // wide retail windows cast gentle sidewalk spill (~25-55 lux) without blowing
            // out sidewalks, canopy soffits, or adjacent awnings.
// sf:!SOURCE_LIGHTING+
            let area = max(li.size, 0.5);
// sf:!SOURCE_LIGHTING&!PHOTOREAL+
            let transom = 1.0 - 0.88 * smoothstep(0.08, 0.55, max(-l.y, 0.0));
            shape = smoothstep(0.18, 0.96, ca) * transom * 0.55;
            d2_eff = d2 + 1.15 * area + 1.5;
// sf:!SOURCE_LIGHTING&PHOTOREAL+
            // (`--photoreal`) Wide linear-bay storefront spill: suppress the sharp circular downward
            // hotspot on adjacent flat matte grass/soil verges (card6 Pin 1) while preserving warm
            // satin sheen on worn brick (`rough < 0.55`) and upward amber kiss on fascia/palms (Pins 2, 3, 6).
            let transom = 1.0 - 0.30 * smoothstep(0.28, 0.78, max(-l.y, 0.0));
            let matte_verge = smoothstep(0.50, 0.80, n.y) * smoothstep(0.58, 0.86, rough);
            let verge_clamp = (1.0 - 0.58 * smoothstep(0.18, 0.62, max(l.y, 0.0)) * smoothstep(0.50, 0.80, n.y)) * (1.0 - 0.54 * matte_verge);
            shape = smoothstep(-0.22, 0.62, ca) * transom * verge_clamp * 0.66;
            d2_eff = d2 + 5.20 * area + 12.20;
// sf:SOURCE_LIGHTING+
            // (`--source-lighting`) The bay as the Lambertian area it is: its luminance
            // times its glazed area (the light's intensity), by the form factor of a
            // disc of that area seen at `ca` from its normal (E = L A cos cos /
            // (d^2 + A / pi): exact on the axis, the inverse square far off, finite
            // at the glass). No receiver is exempt: the walk in front of a lit shop
            // takes its window's light.
            let bay = sky_bay_response(d, li.dir, n, li.size, ca, nl, d2, rated);
            shape = bay.x;
            d2_eff = bay.y;
            nl = bay.z;
// sf:SOURCE_LIGHTING-
            if (rated || TRUE_SOURCES) {
                // Candela = luminance times area. The projected factor
                // already includes both cosines and the inverse square.
                d2_eff = max(li.size, 1e-4) / LK_PI;
                shape = sky_bay_factor(d, li.dir, n, d2_eff);
                nl = 1.0;
            }
// sf:end
        }
// sf:SUPERMARKET|INTERIOR_VOLUMES+
        // (`--supermarket`, `--interior-volumes`, `--gas-station`) interior practical: kind 4 or 11 (shadow-casting
        // hero) whose `cos_outer < 0` carries its tube axis
        let interior_diffuser = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0;
// sf:SUPERMARKET+
        if (loc_has_ng) {
            // Geometric horizon terminator: prevents 4K normal-map crests from leaking practical/street
            // light through solid exterior walls or behind opaque baffles (matches `look_light` sun terminator).
            nl = nl * smoothstep(0.0, 0.18, dot(sky_loc_ng, l));
        }
        if (interior_diffuser) {
            // Finite luminaire diffuser size: softens extreme `1/d^2` grazing hotspots on adjacent
            // ceiling panels/soffits (e.g. car-wash tunnel ceiling & canopy fascia) while preserving
            // full illuminance at floor/pump distance (`d >= 2.5 m`).
            d2_eff = lk_interior_diffuser_d2(d2_raw, li.size);
        }
// sf:GARAGE_LIGHTS+
        if (gl_soffit_wash) {
            d2_eff = d2 + 0.38;
            nl = max(nl, 0.48); // LIGHT-LEDGER(garage-soffit-wrap)
        }
// sf:end
        if (rated && transport_fast()) {
            // Only the unrated interior diffusers can later replace the
            // lobe. Wait for cone, glass and horizon rejection before fog.
            if (shape == 0.0 || nl == 0.0 || li.intensity == 0.0) { continue; }
            w2 = sky_lamp_window(r2, dist, world.y, li.pos.y);
        }
        var e = li.intensity * shape * w2 / d2_eff * nl;
// sf:SUPERMARKET|INTERIOR_VOLUMES+
        if (SF_STATION_PATINA && interior_diffuser && li.pos.y < 1.5 && li.dir.y < -0.5) {
            // Physically baffled downward recessed coves & louvered corridor bays: concourse backlit
            // egg-crate & coffer lights (`li.pos.y > -0.5`) cast natural grazing wall scallops while
            // keeping beam soffits dark (`corridor.jpg`); deep Muni/BART coves stay tightly baffled.
            let is_shaft_glow = li.cos_outer < -0.7;
            let is_conc_fix = li.pos.y > -0.5;
            let baffle_cone = select(smoothstep(-0.02, 0.58, ca), smoothstep(-0.14, 0.46, ca), is_conc_fix);
            var cone_dir = select(baffle_cone, smoothstep(-0.24, 0.44, ca), is_shaft_glow);
            if ((SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && !is_shaft_glow) {
                // IES-like parabolic louver beam shaping: concentrates nadir energy into distinct
                // pools beneath each overhead fixture with natural falloff between fixtures on floors,
                // while preserving soft grazing wall scallops on vertical surfaces.
                let ca_p = clamp(ca, 0.0, 1.0);
                let ies_pool = pow(ca_p, 2.15) * 1.42 * smoothstep(0.02, 0.30, ca);
                let floor_w = smoothstep(0.55, 0.80, n.y);
                let wall_ies = mix(cone_dir * 0.86, ies_pool, 0.45);
                cone_dir = mix(wall_ies, ies_pool, floor_w);
            }
            e = li.intensity * cone_dir * w2 / d2_eff * nl;
        } else if ((SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && interior_diffuser && li.dir.y < -0.5 && li.cos_outer >= -0.7) {
            let shaped = lk_interior_floor_shape(shape, ca, n.y);
            e = li.intensity * shaped * w2 / d2_eff * nl;
        }
// sf:end
// sf:RADIANCE_CACHE|HYBRID_REFLECT+
        e = lk_road_floor_irradiance(e, li.kind, li.dir.y, n.y, ca);
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
        if (!SF_SOURCE_LIGHTING && interior_diffuser && e < 0.012) {
            continue;
        }
        if (!SF_SOURCE_LIGHTING && is_thin_glass_loc && e < 0.02) {
            continue;
        }
// sf:end
// sf:SOURCE_LIGHTING+
        // The integral part of pad is 0 when the atlas sleeps. Selection writes
        // -1 for an unassigned light. Both mean the same missing tile. Keep
        // the full AO factor for map candidates even when slots run out.
        if (LS_SHADER && (li.pad >= 1.0 || li.kind == 0u || li.kind == 1u || li.kind == 3u || li.kind == 11u) && e > 0.0) {
// sf:SOURCE_LIGHTING-
        if (LS_SHADER && li.pad != 0.0 && e > 0.0) {
// sf:end
            e = e * ao;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
            if (li.pad >= 1.0 && !is_thin_glass_loc) {
                e = e * ls_light_visibility(u32(li.pad) - 1u, world, n);
            }
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES-
            if (li.pad >= 1.0) {
                e = e * ls_light_visibility(u32(li.pad) - 1u, world, n);
            }
// sf:end
        } else if ((is_neon || is_shop) && e > 0.0) {
            // Neon signs and unshadowed shop bays use SSAO so colored/warm spill stays out of
            // deep masonry crevices and never bleeds through walls/alcoves.
            e = e * ao;
        }
// sf:GARAGE_LIGHTS+
        else if (li.kind == GL_KIND && e > 0.0) {
            // (`--garage-lights`) SSAO grounds parked cars, tyres, columns and bollards under the ceiling luminaires.
            e = e * mix(1.0, ao, select(0.82, select(0.92, 0.55, gl_soffit_wash), GL_CINEMATIC));
        }
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
        else if (interior_diffuser && int_pbr && e > 0.0) {
            let ao_coup = select(0.68, 0.88, SF_STATION_PATINA && li.pos.y < 1.5);
            e = e * mix(1.0, ao, ao_coup); // (`--interior-pbr`, `--interior-volumes`) cavities under shelves, benches, stairs & damp recesses
        }
// sf:end
// sf:SUPERMARKET+
        else if (interior_diffuser && e > 0.0) {
            // Ground pumps, islands, bollards, and wash-bay arches with SSAO under canopy/tunnel LEDs.
            e = e * mix(1.0, ao, 0.72);
        }
// sf:SOURCE_LIGHTING+
        // Other sources without a dedicated fallback keep the ordinary
        // local occlusion used by the running shadow pass.
        else if (LS_SHADER && e > 0.0) {
            e = e * ao;
        }
// sf:end
// sf:LEAF_SHADE+
        if (SKY_LEAF_ON && sky_leaf.w > 0.0 && e > 0.0 && li.pad < 1.0) {
            e = e * sky_leaf_t(world, li.pos); // (`--leaf-shade`) a light with no map of its own, through the crown's leaves
        }
// sf:end
        if (e > 0.0) {
            var diffuse = pigment;
// sf:RESTIR_DI+
            if (sky_rdi_diffuse && d2_raw < li.range * li.range &&
                lk_di_support(li.kind, li.range, li.intensity, li.cos_outer, li.pad)) {
                diffuse = vec3f(0.);
            }
// sf:end
            // CAR_DI_LAMP
            if (transport_enabled(1u)) {
                diffuse *= lk_diffuse_transmission(f0, rough, dot(n, v), nl_raw);
            }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
            if (interior_diffuser && int_pbr) {
                let has_shadow_map = LS_SHADER && li.pad >= 1.0;
                if (!has_shadow_map && e > dom_e) {
                    dom_e = e;
                    dom_l = l;
                    dom_dist = dist;
                }
                var sm_bs = 0.0;
                var sm_has_coat = false;
// sf:INTERIOR_PBR+
                sm_bs = sm_bottle_sparkle;
                sm_has_coat = LK_INTERIOR_PBR && sm_coat > 0.001;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
                var spec: vec3<f32>;
                if (rough > 0.72 && f0.r < 0.06 && !sm_has_coat) {
                    // Matte concrete/plaster walls & ceilings (`rough > 0.72, F0 = 0.04`): skip negligible specular.
                    spec = vec3<f32>(0.0);
                } else if (rough > 0.58 && f0.r < 0.08 && !sm_has_coat) {
                    // Semi-matte walls & trim: broadened GGX without linear-tube projection.
                    let re_m = sqrt(min(rough * rough + 0.35 / (2.0 * dist), 1.0));
                    spec = min(lk_ggx(n, v, l, f0, re_m), vec3<f32>(1.4));
                } else {
                // Linear tube GGX by the representative point (Karis 2013): ceiling fluorescent troughs,
                // cooler bars, under-shelf strips, and architectural pendants across all interior volumes.
                var t_axis = vec3<f32>(0.0, 0.0, 1.0);
// sf:INTERIOR_PBR+
                if (LK_INTERIOR_PBR && look.hemi_ground.w > 0.5) {
                    t_axis = sky_sm_tube_axis(li.cos_outer);
                }
// sf:INTERIOR_VOLUMES+
                if (iv_tube_on) {
                    t_axis = iv_tube_axis(iv_tube_inv_basis, li.cos_outer);
                }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
                let half_len = clamp(li.size, 0.06, 2.5);
                let gi_fl_spec = SF_RADIANCE_CACHE || SF_HYBRID_REFLECT;
                let floor_r_lim = select(select(0.22, 0.44, SF_STATION_PATINA && li.pos.y < 1.5), 0.56, gi_fl_spec);
                let is_floor = n.y > select(0.85, 0.75, gi_fl_spec) && rough < floor_r_lim;
                let floor_tube_r = select(
                    select(0.055, 0.28, SF_STATION_PATINA && li.pos.y > -0.5 && li.pos.y < 1.5),
                    select(0.16, 0.24, li.pos.y < 1.5),
                    gi_fl_spec
                );
                let tube_r = select(select(0.075, floor_tube_r, is_floor), 0.040, li.cos_outer < -0.8);
                let rep = sky_tube_rep(world, r_refl, li.pos, t_axis, half_len, tube_r);
                let l_spec = rep.xyz;
                let d_spec = rep.w;
                let nl_spec = max(dot(n, l_spec), 0.0);
                let re_tube = sqrt(min(rough * rough + tube_r / (2.0 * d_spec), 1.0));
                let fl_scale_max = select(
                    select(2.6, 3.8, SF_STATION_PATINA && li.pos.y > -0.5 && li.pos.y < 1.5),
                    select(3.6, 3.8, SF_STATION_PATINA && li.pos.y > -0.5 && li.pos.y < 1.5),
                    gi_fl_spec
                );
                let scale_max = select(1.5, fl_scale_max, is_floor || sm_bs > 0.25);
                let spec_scale = clamp((d2 / max(d_spec * d_spec, 0.08)) * (nl_spec / max(nl, 0.05)), 0.0, scale_max);
                let is_clear_glass = !is_floor && !sm_has_coat && rough < 0.14 && f0.r < 0.06;
                // Flat display glass capped at 0.22 (no glare bar); round bottles sparkle up to 4.4;
                // polished marble & honed Carnelian granite floors take smooth linear ceiling reflections.
                let glass_cap = mix(0.22, 4.4, sm_bs);
                let floor_cap = select(
                    mix(6.8, 2.6, smoothstep(0.18, 0.42, rough)),
                    mix(7.2, 2.4, smoothstep(0.18, 0.54, rough)),
                    gi_fl_spec
                );
                let opaque_cap = select(1.4, floor_cap, is_floor);
                let spec_cap = select(opaque_cap, glass_cap, is_clear_glass);
                spec = min(lk_ggx(n, v, l_spec, f0, re_tube) * spec_scale, vec3<f32>(spec_cap));
// sf:INTERIOR_PBR+
                if (sm_coat > 0.001) {
                    if (is_floor && li.pos.y > world.y + 2.35 && nl_spec > 0.0) {
                        // the waxed terrazzo's coat, anisotropic along the view: the overhead bars and
                        // pendants stretched into long streaks down the aisle.
                        let t_along = normalize(vec3<f32>(v.x, 0.0, v.z) + vec3<f32>(1e-5, 0.0, 0.0));
                        let t_across = normalize(cross(n, t_along));
                        let ax = 0.042;
                        let ay = 0.20;
                        let h = normalize(v + l_spec);
                        let hx = dot(h, t_across) / ax;
                        let hy = dot(h, t_along) / ay;
                        let hn = max(dot(h, n), 1e-4);
                        let d_den = hx * hx + hy * hy + hn * hn;
                        let d_aniso = 1.0 / (LK_PI * ax * ay * d_den * d_den);
                        let nv_f = max(dot(n, v), 1e-4);
                        let gv = nl_spec * length(vec3<f32>(ax * dot(t_across, v), ay * dot(t_along, v), nv_f));
                        let gl = nv_f * length(vec3<f32>(ax * dot(t_across, l_spec), ay * dot(t_along, l_spec), nl_spec));
                        let vis_a = 0.5 / max(gv + gl, 1e-6);
                        let f_a = 0.04 + 0.96 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
                        let micro_v = mix(0.65, 1.35, smoothstep(0.15, 0.05, rough));
                        let e_refl = li.intensity * shape * w / max(min(d_spec * d_spec, 22.0), 4.0);
                        let cc_a = min(d_aniso * vis_a * f_a * micro_v, 11.5);
                        sm_coat_lights = sm_coat_lights + li.color * e_refl * cc_a;
                    } else if (!is_floor) {
                        let r_cc = sqrt(min(0.08 * 0.08 + tube_r / (2.0 * d_spec), 1.0));
                        let cc_spec = min(lk_ggx(n, v, l_spec, vec3<f32>(0.04), r_cc) * spec_scale, vec3<f32>(2.4));
                        sm_coat_lights = sm_coat_lights + li.color * e * cc_spec;
                    }
                }
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
                if (LK_HOUSE_CYCLES_PBR && hc_coat > 0.001) {
                    let r_hc = sqrt(min(hc_coat_rough * hc_coat_rough + tube_r / (2.0 * d_spec), 1.0));
                    let hc_spec = min(lk_ggx(n, v, l_spec, vec3<f32>(0.04), r_hc) * spec_scale, vec3<f32>(3.0));
                    hc_coat_lights = hc_coat_lights + li.color * e * hc_spec;
                }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
                }
// sf:INTERIOR_PBR&SOURCE_LIGHTING|INTERIOR_VOLUMES&SOURCE_LIGHTING+
                let contrib = li.color * e * (sky_source_diffuse(diffuse, l, v, li.kind != 5u) / LK_PI + spec);
// sf:INTERIOR_PBR&!SOURCE_LIGHTING|INTERIOR_VOLUMES&!SOURCE_LIGHTING+
                let contrib = li.color * e * (diffuse / LK_PI + spec);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
                if (has_shadow_map) {
                    // Already shadow-mapped by `ls_light_visibility`: skip double-darkening by `sky_interior_shadow`.
                    out = out + contrib;
                } else {
                    int_out = int_out + contrib;
                }
            } else {
            // (the light as before)
// sf:end
            var re = rough;
            if (cine || is_neon || is_shop) {
                // (`--look cinematic`, neon area sign, or shop bay) the source's size widens the lobe.
                var src = select(select(SKY_CINE_SRC_STREET, SKY_CINE_SRC_HEADLAMP, li.kind == 1u), 0.5 * sqrt(max(li.size, 0.0)), li.kind >= 4u);
// sf:GARAGE_LIGHTS+
                // (`--garage-lights`) `li.size` holds mount height, not lens area; a linear LED batten is ~0.22 m across.
                if (li.kind == GL_KIND) {
                    src = select(0.22, select(0.16, 0.085, (n.y > 0.7 && rough < 0.52) || (LK_GLASS_COAT && LK_COAT && sky_coat > 0.0)), GL_CINEMATIC);
                }
// sf:end
                re = sqrt(min(rough * rough + src / (2.0 * dist), 1.0));
            }
// sf:SUPERMARKET+
            if (loc_has_ng) {
                // Anti-firefly micro-normal lobe broadening for local lights (covers default Medium
                // where `SF_AAA_BRDF` is off, while keeping glossy wet car-wash floors sharp).
                let dev_k = select(0.36, 0.08, loc_wet_floor);
                re = sqrt(min(re * re + dev_k * loc_n_dev, 1.0));
            }
// sf:SUPERMARKET|INTERIOR_VOLUMES+
            if (!cine && !is_neon && !is_shop && interior_diffuser) {
// sf:INTERIOR_VOLUMES&!SUPERMARKET+
                re = sqrt(min(rough * rough + 0.35 / (2.0 * dist), 1.0)); // (`--supermarket`, `--interior-volumes`) a broad linear diffuser: no fireflies
// sf:SUPERMARKET+
                let src_diff = select(0.35, 0.14, loc_wet_floor);
                re = sqrt(min(re * re + src_diff / (2.0 * dist), 1.0)); // (`--supermarket`, `--gas-station`) broad diffuser; crisp streak on wet deck
// sf:SUPERMARKET|INTERIOR_VOLUMES+
            }
// sf:end
            var spec = lk_ggx(n, v, l, f0, re);
            if (cine) {
                spec = min(spec, vec3<f32>(SKY_CINE_SPEC_CAP));
            } else if (is_neon || is_shop) {
                spec = min(spec, vec3<f32>(4.0));
            }
// sf:NIGHT_LIGHT+
            if (SF_NIGHT_LIGHT && (li.kind <= 1u || li.kind == 3u) && n.y > 0.7 && rough > 0.3) {
                spec = min(spec, vec3<f32>(SKY_NL_ROAD_Q_MAX)); // (`--night-light`) a dry road's sheen within the CIE's tables
            }
// sf:end
// sf:SUPERMARKET|INTERIOR_VOLUMES+
            if (!cine && interior_diffuser) {
// sf:INTERIOR_VOLUMES&!SUPERMARKET+
                spec = min(spec, vec3<f32>(1.6));
// sf:SUPERMARKET+
                spec = min(spec, vec3<f32>(select(1.6, 3.6, loc_wet_floor)));
            } else if (!cine && loc_has_ng) {
                // Guard normal-mapped vertical/curved station masonry & trim against street-lamp specular fireflies.
                spec = min(spec, vec3<f32>(select(3.2, 5.5, loc_wet_floor)));
// sf:SUPERMARKET|INTERIOR_VOLUMES+
            }
// sf:end
            if (LK_GLASS_COAT && LK_COAT && SKY_CINE_FULL && sky_coat > 0.0) {
                // (stage L3) the paint's clearcoat (look_light), its lobe widened by the
                // source as above, bounded as a mirror (the lens's luminance x Fresnel)
                // rather than by the spec cap: a sharp coat shows the lamp
                var cc_l = l;
                var cc_r = sqrt(min(sky_coat_rough * sky_coat_rough + (re * re - rough * rough), 1.0));
                var cc_e = e;
// sf:GARAGE_LIGHTS+
                if (SF_REF_LOOKDEV && li.kind == GL_KIND && !gl_soffit_wash) {
                    // (`--ref-lookdev`) Razor-crisp linear 4-ft LED batten reflection bar on parked
                    // car roofs, rear windshields, and curved metallic fenders (un-crushed by
                    // covered-ceiling GTAO so overhead luminaires pop cleanly on mirror lacquer).
                    let rc_dir = reflect(-v, n);
                    let b_len_c = length(gl_bay_dir.xz);
                    let ax_c = select(normalize(vec3<f32>(-v.z, 0.0, v.x) + vec3<f32>(1e-5, 0.0, 0.0)), vec3<f32>(-gl_bay_dir.z / b_len_c, 0.0, gl_bay_dir.x / b_len_c), b_len_c > 0.1);
                    let rep_c = gl_tube_rep(world, rc_dir, li.pos, ax_c, 0.72, 0.062);
                    cc_l = rep_c.xyz;
                    cc_r = sqrt(min(sky_coat_rough * sky_coat_rough + 0.062 / (2.0 * rep_c.w), 1.0));
                    let nl_c = max(dot(n, cc_l), 0.0);
                    let gl_day_cc = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
                    let cc_boost = mix(3.6, 1.35, gl_day_cc);
                    cc_e = li.intensity * smoothstep(0.0, 0.18, ca) * w * w / max(rep_c.w * rep_c.w, 0.35) * nl_c * mix(0.75, 1.0, ao) * cc_boost;
                }
// sf:end
                let bound = d2 / (LK_PI * SKY_CINE_SRC_STREET * SKY_CINE_SRC_STREET * max(nl, 1e-3));
                sky_coat_lights = sky_coat_lights + li_col * cc_e * min(lk_ggx(n, v, cc_l, vec3<f32>(0.04), cc_r), vec3<f32>(bound));
            }
// sf:HOUSE_CYCLES_PBR+
            if (LK_HOUSE_CYCLES_PBR && hc_coat > 0.001) {
                let r_hc = sqrt(min(hc_coat_rough * hc_coat_rough + max(re * re - rough * rough, 0.0) * 0.35, 1.0));
                let hc_spec = min(lk_ggx(n, v, l, vec3<f32>(0.04), r_hc), vec3<f32>(3.2));
                hc_coat_lights = hc_coat_lights + li_col * e * hc_spec;
            }
// sf:end
            if (LK_STREAKS && SKY_CINE_FULL && sky_streak_w > 0.0) {
                // (stage L3) the wet film reflects the streak lights below; here the
                // dry share's lobe only
                spec = spec * (1.0 - sky_streak_w);
            }
            let le_spec = select(1.0, EO_SURFACE_SPEC_GAIN * select(1.0, EO_FLOOR_SPEC_GAIN, n.y > 0.65), EO_LIGHT_ENV_ACTIVE);
// sf:PHOTOREAL_CITY-
// sf:!PHOTOREAL_CITY&SOURCE_LIGHTING+
            out = out + li_col * e * (sky_source_diffuse(diffuse, l, v, li.kind != 5u) / LK_PI + spec * le_spec);
// sf:!PHOTOREAL_CITY&!SOURCE_LIGHTING+
            out = out + li_col * e * (diffuse / LK_PI + spec * le_spec);
// sf:PHOTOREAL_CITY+
            var ph_col = li_col; // (the garage luminaires' photometric colour and flux, `li_col`)
            var ph_e = e;
            var ph_spec = spec;
            // Retain the gathered photometric colour and power, including
            // the indirect street return. Do not recolour the pavement.
            if (ph_night > 0.01 && !rated && !(transport_enabled(2048u) && li.kind == 5u)) {
                // Gate night grazing specular boost to satin/smooth surfaces (worn brick `0.18..0.38`,
                // tram rails, cars) and taper steep nadir streetlamp pool boost on flat matte grass/dirt
                // verges (`rough >= 0.86`) so card6 Pin 1 softens cleanly while Pins 3 & 5 keep warm sheen.
                let satin_k = 1.0 - smoothstep(0.42, 0.78, rough);
                let matte_gnd = smoothstep(0.50, 0.80, n.y) * smoothstep(0.62, 0.88, rough);
                if (is_shop) {
                    // Shift cool fluorescent storefront spill toward deep ~2450K warm tungsten amber.
                    let l_in = max(lk_luma(ph_col), 1e-4);
                    let warm_s = vec3<f32>(1.34, 0.78, 0.25);
                    let w_norm = warm_s * (l_in / max(lk_luma(warm_s), 1e-4));
                    ph_col = mix(ph_col, w_norm, 0.86 * ph_night);
                    ph_spec = ph_spec * mix(1.0, 2.25, satin_k);
                } else if (li.kind == 0u || li.kind == 3u) {
                    // SF Path-of-Gold warm amber streetlamp spill & grazing brick/rail sheen.
                    let l_in = max(lk_luma(ph_col), 1e-4);
                    let warm_l = ph_col * vec3<f32>(1.30, 0.84, 0.36);
                    let w_norm = warm_l * (l_in / max(lk_luma(warm_l), 1e-4));
                    ph_col = mix(ph_col, w_norm, 0.78 * ph_night);
                    let nadir_verge = smoothstep(0.32, 0.76, l.y) * matte_gnd;
                    ph_e = ph_e * mix(1.0, mix(1.78, 0.42, nadir_verge), ph_night);
                    ph_spec = ph_spec * mix(1.0, mix(1.0, 2.15, satin_k), ph_night);
                } else if (li.kind == 5u) {
                    let l_in = max(lk_luma(ph_col), 1e-4);
                    let warm_b = ph_col * vec3<f32>(1.24, 0.87, 0.42);
                    ph_col = mix(ph_col, warm_b * (l_in / max(lk_luma(warm_b), 1e-4)), 0.70 * ph_night);
                }
                if (matte_gnd > 0.01) {
                    ph_spec = mix(ph_spec, min(ph_spec, vec3<f32>(0.12)), matte_gnd * ph_night);
                }
            }
// sf:PHOTOREAL_CITY&SOURCE_LIGHTING+
            out = out + ph_col * ph_e * (sky_source_diffuse(diffuse, l, v, li.kind != 5u) / LK_PI + ph_spec);
// sf:PHOTOREAL_CITY&!SOURCE_LIGHTING+
            out = out + ph_col * ph_e * (diffuse / LK_PI + ph_spec);
// sf:end
            // (`--true-sources`, street_retro.rs) sheeting and beads send this lamp's light back
            // toward it (the light square to the beam is e / nl), and that share not diffusely
            if (TRUE_SOURCES && sky_retro.w > 0.0) {
                out = out + li_col * e * sky_retro.rgb * (sky_retro_ra(v - l, nl, sky_retro.w) / (max(nl, 0.1) * max(nl, 0.3))
                    - select(0.0, 0.3, sky_retro.w < 1.5) * diffuse / LK_PI);
            }
// sf:GARAGE_LIGHTS&REF_LOOKDEV_CITY+
            if (GL_CINEMATIC && li.kind == GL_KIND && !gl_soffit_wash) {
                let gl_perp = vec2<f32>(-gl_aisle_dir.y, gl_aisle_dir.x);
                let ax2 = select(gl_perp, gl_aisle_dir, abs(dot(v.xz, gl_aisle_dir)) >= abs(dot(v.xz, gl_perp)));
                let ax_g = vec3<f32>(ax2.x, 0.0, ax2.y);
                if (n.y > 0.7 && rough < 0.56) {
                    // (`--ref-lookdev`, Docs/GAME-REF-AUDIT.md) Glistening linear 4-ft LED batten
                    // reflection across sealed power-troweled concrete (`concrete_floor_worn_001`),
                    // preserving concrete micro-aggregate normal relief (`0.42`) so foreground and
                    // mid-aisle LED reflections break up organically into sparkling floor texture.
                    let nf = select(n, normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n, 0.42)), n.y > 0.85);
                    let rf = reflect(-v, nf);
                    let rep_f = gl_tube_rep(world, rf, li.pos, ax_g, 0.62, 0.055);
                    let lf = rep_f.xyz;
                    let nlf = max(dot(nf, lf), 0.0);
                    if (nlf > 0.0) {
                        let sealer_m = 1.0 - smoothstep(0.38, 0.45, rough);
                        let burn = sealer_m * mix(0.45, 1.0, 1.0 - smoothstep(0.18, 0.36, rough));
                        let nv_g = max(dot(nf, v), 0.04);
                        let fres_g = 0.04 + 0.96 * pow(1.0 - nv_g, 4.0);
                        let t_along = normalize(vec3<f32>(v.x, 0.0, v.z) + vec3<f32>(1e-5, 0.0, 0.0));
                        let t_across = normalize(cross(nf, t_along));
                        let ax = clamp(rough * 0.52, 0.08, 0.20);
                        let ay = clamp(rough * 2.10, 0.32, 0.72);
                        let h_g = normalize(v + lf);
                        let hx = dot(h_g, t_across) / ax;
                        let hy = dot(h_g, t_along) / ay;
                        let hn = max(dot(h_g, nf), 1e-4);
                        let d_den = hx * hx + hy * hy + hn * hn;
                        let d_aniso = 1.0 / (LK_PI * ax * ay * d_den * d_den);
                        let gv = nlf * length(vec3<f32>(ax * dot(t_across, v), ay * dot(t_along, v), nv_g));
                        let gl_v = nv_g * length(vec3<f32>(ax * dot(t_across, lf), ay * dot(t_along, lf), nlf));
                        let vis_a = 0.5 / max(gv + gl_v, 1e-5);
                        let g_aniso = min(d_aniso * vis_a, 9.0);
                        let gl_day_r = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
                        let run_k = mix(0.48, 0.32, gl_day_r);
                        let e_graz = li.intensity * smoothstep(0.04, 0.34, ca) * w * w / max(rep_f.w * rep_f.w, 1.0) * smoothstep(0.04, 0.22, ao);
                        out = out + li_col * (e_graz * burn * fres_g * run_k * g_aniso * le_spec);
                    }
                } else if (f0.r > 0.30 && abs(n.y) < 0.92 && rough < 0.48) {
                    // (`--ref-lookdev`) Vertical brushed #4 stainless steel anisotropic overhead-LED
                    // highlight ribbon on elevator doors, smooth spun lobby bin & rolled bin dome:
                    // tight horizontal azimuth (`ax_m`) vs tall vertical stretch (`ay_m`).
                    let rm = reflect(-v, n);
                    let rep_m = gl_tube_rep(world, rm, li.pos, ax_g, 0.62, 0.085);
                    let lm = rep_m.xyz;
                    let nlm = max(dot(n, lm), 0.0);
                    if (nlm > 0.0) {
                        let nvm = max(dot(n, v), 0.04);
                        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.90);
                        let t_vert = normalize(up_ref - n * dot(up_ref, n));
                        let t_horiz = normalize(cross(n, t_vert));
                        let ax_m = clamp(rough * 0.62, 0.12, 0.24);
                        let ay_m = clamp(rough * 2.80, 0.44, 0.92);
                        let hm = normalize(v + lm);
                        let hxm = dot(hm, t_horiz) / ax_m;
                        let hym = dot(hm, t_vert) / ay_m;
                        let hnm = max(dot(hm, n), 1e-4);
                        let d_denm = hxm * hxm + hym * hym + hnm * hnm;
                        let d_am = 1.0 / (LK_PI * ax_m * ay_m * d_denm * d_denm);
                        let gvm = nlm * length(vec3<f32>(ax_m * dot(t_horiz, v), ay_m * dot(t_vert, v), nvm));
                        let glm = nvm * length(vec3<f32>(ax_m * dot(t_horiz, lm), ay_m * dot(t_vert, lm), nlm));
                        let vis_m = 0.5 / max(gvm + glm, 1e-5);
                        let f_m = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - max(dot(v, hm), 0.0), 5.0);
                        let spec_m = min(vec3<f32>(d_am * vis_m) * f_m, vec3<f32>(6.5));
                        let e_m = li.intensity * smoothstep(0.02, 0.34, ca) * w * w / max(rep_m.w * rep_m.w, 0.85) * nlm * pow(clamp(ao, 0.0, 1.0), 1.4);
                        out = out + li_col * spec_m * (e_m * 2.15 * le_spec);
                    }
                }
            }
// sf:end
// sf:GARAGE_LIGHTS&!REF_LOOKDEV_CITY+
            if (GL_CINEMATIC && li.kind == GL_KIND && !gl_soffit_wash && n.y > 0.7 && rough < 0.46) {
                // (`--garage-cinematic`) Grazing linear-batten reflection streak on rubber-burnished
                // concrete tyre tracks and fresh oil patches (0 on dusty matte concrete rough >= 0.46).
                let burn = smoothstep(0.46, 0.22, rough);
                let nv_g = max(dot(n, v), 0.04);
                let fres_g = 0.04 + 0.96 * pow(1.0 - nv_g, 4.2);
                let re_b = clamp(rough * 0.68, 0.13, 0.36);
                let g_spec = min(lk_ggx(n, v, l, vec3<f32>(0.04), re_b), vec3<f32>(4.5));
                let e_graz = li.intensity * smoothstep(0.05, 0.35, ca) * w * w / max(d2, 2.5) * mix(1.0, ao, 0.85);
                out = out + li_col * (e_graz * burn * fres_g * 0.85 * le_spec) * g_spec;
            }
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
            }
// sf:end
        }
    }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
    if (dom_e > select(0.02, 0., SF_SOURCE_LIGHTING) && !is_thin_glass_loc) {
        let sh_int = sky_interior_shadow(world, n, dom_l, dom_dist, rough);
        out = out + int_out * mix(1.0, sh_int, 0.78);
        // cl:proof if (cl_inside) { cl_base += cl_interior * mix(1.0, sh_int, 0.78); }
// sf:INTERIOR_PBR+
        if (LK_INTERIOR_PBR && sm_coat > 0.001) {
            sm_coat_lights = sm_coat_lights * mix(1.0, sh_int, 0.65);
        }
// sf:HOUSE_CYCLES_PBR&INTERIOR_VOLUMES+
        if (LK_HOUSE_CYCLES_PBR && hc_coat > 0.001) {
            hc_coat_lights = hc_coat_lights * mix(1.0, sh_int, 0.55);
        }
// sf:INTERIOR_PBR|INTERIOR_VOLUMES+
    } else if (dom_e > 0.0) {
        out = out + int_out;
        // cl:proof if (cl_inside) { cl_base += cl_interior; }
    }
// sf:end
// sf:PT_RESTIR_DI+
    // Cross-fade direct clustered local lights smoothly to 0 inside PT ReSTIR DI's coverage
    // (140..200 m) without writing an extra G-buffer MRT (`GSlot::L`), while keeping
    // garage deck fills and wet-asphalt `sky_cine_streaks` ribbons 100% intact.
    out = out * sky_restir_direct_scale;
// sf:end
// sf:GARAGE_LIGHTS+
    out = out + GL_RGB * (gl_deck * ao) * (pigment / LK_PI); // (`--garage-lights`) the deck fill: diffuse alone (an even ceiling's broad lobe)
// sf:end
    if (LK_STREAKS && SKY_CINE_FULL && cine && sky_streak_w > 0.0) {
        let le_st = select(1.0, EO_SURFACE_SPEC_GAIN * select(1.0, EO_FLOOR_SPEC_GAIN, n.y > 0.65), EO_LIGHT_ENV_ACTIVE);
// sf:INTERIOR_VOLUMES+
        out = out + sky_cine_streaks(world, n, v, is_thin_glass_loc, IvLightReceiver(lamp_air, lamp_room, lamp_parts, TRUE_SOURCES)) * le_st;
// sf:!INTERIOR_VOLUMES&INTERIOR_PBR+
        out = out + sky_cine_streaks(world, n, v, is_thin_glass_loc) * le_st;
// sf:!INTERIOR_VOLUMES&!INTERIOR_PBR+
        out = out + sky_cine_streaks(world, n, v, false) * le_st;
// sf:end
    }
    if (EO_LIGHT_ENV_ACTIVE) {
        out = out * EO_LIGHT_LOCAL_GAIN;
        // cl:proof if (cl_inside) { cl_scale *= EO_LIGHT_LOCAL_GAIN; }
        sky_coat_lights = sky_coat_lights * (EO_LIGHT_LOCAL_GAIN * EO_SURFACE_SPEC_GAIN);
// sf:HOUSE_CYCLES_PBR+
        hc_coat_lights = hc_coat_lights * (EO_LIGHT_LOCAL_GAIN * EO_SURFACE_SPEC_GAIN);
// sf:end
    }
    return out;
}

// sf:GARAGE_LIGHTS+
/// (`--garage-lights`) How much of a garage luminaire's light a point takes one by one: all
/// near the eye, none past where the luminaires gathered (lt_garage: `GL_REACH_M` across) stop
/// lighting it whole; the deck fill takes the rest (`gl_deck_e`). All of it without the fill.
fn gl_near(world: vec3<f32>) -> f32 {
    return select(1.0, 1.0 - smoothstep(GL_HAND_NEAR_M, GL_HAND_FAR_M, distance(world.xz, skyu.eye.xz)), GL_DECK_ON);
}

/// (`--garage-lights`) A deck fill's piece's light at a point of normal `n` (sky_lights.wgsl
/// `lt_deck`): none off the piece (across its trapezoid, between its deck and soffit); over it
/// its luminaires' grid as an even ceiling of exitance E (their mean light on the deck), which
/// lights a face E (1 + n.y) / 2, and the deck under it lit E sending rho E (1 - n.y) / 2 back
/// up; where its storey's luminaires are lit one by one (near the eye's height, `lt_garage`'s
/// band) only past their reach (`gl_near`).
fn gl_deck_e(li: SkyLight, world: vec3<f32>, n: vec3<f32>) -> f32 {
    let q = world - li.pos;
    let u = vec2<f32>(li.dir.x, li.dir.z);
    let s = dot(q.xz, u);
    let w = dot(q.xz, vec2<f32>(-u.y, u.x));
    if (abs(q.y) > li.dir.y + 0.06 || abs(w) > li.color.z || s < li.color.x + li.cos_outer * w || s > li.color.y + li.cos_inner * w) {
        return 0.0;
    }
    let e = skyu.eye.xyz;
    let floor_y = li.pos.y - li.dir.y;
    let lens_y = li.pos.y + li.dir.y - GL_DROP_M;
    let live = lens_y + 0.5 >= e.y - GL_BAND_REACH_M && floor_y - GL_BAND_MARGIN_M <= e.y + GL_BAND_REACH_M;
    let far = select(1.0, 1.0 - gl_near(world), live);
    // the floor's light hands over to the luminaires near the eye; the deck's bounce up (the
    // ceiling's, a wall's lower half) does not: a luminaire lights the floor, not its ceiling
    let gl_day_t = 1.0 - smoothstep(0.15, 0.85, skyu.night.x);
    let gl_gain = select(1.0, select(mix(2.10, 3.25, gl_day_t), mix(1.35, 3.25, gl_day_t), SF_REF_LOOKDEV), GL_CINEMATIC);
    // (`--ref-lookdev`) Pull back unlocalized analytical soffit fill so real screen-space floor
    // bounce + localized radial LED soffit halos carve the concrete beams and coffers naturally.
    let sof_scale = select(1.0, mix(0.14, 0.56, gl_day_t), SF_REF_LOOKDEV) * select(1.0, EO_LIGHT_BOUNCE_GAIN * EO_FLOOR_BOUNCE_GAIN, EO_LIGHT_ENV_ACTIVE);
    return li.size * gl_gain * (far * 0.5 * (1.0 + n.y) + GL_DECK_ALBEDO * sof_scale * 0.5 * (1.0 - n.y));
}

/// Whether `p` lies in deck piece `li` (its storey's box, a hand over its floor and soffit).
fn gl_in_piece(li: SkyLight, p: vec3<f32>) -> bool {
    let q = p - li.pos;
    let u = vec2<f32>(li.dir.x, li.dir.z);
    let s = dot(q.xz, u);
    let w = dot(q.xz, vec2<f32>(-u.y, u.x));
    return abs(q.y) <= li.dir.y + select(0.1, 0.20, GL_CINEMATIC) && abs(w) <= li.color.z && s >= li.color.x + li.cos_outer * w && s <= li.color.y + li.cos_inner * w;
}

/// Cached result of `gl_enclosure` from `look_light` so downstream car-window shading in
/// `agents_draw.wgsl` reuses it without a second cluster walk (`1.0` outdoors or off).
var<private> gl_e_last: f32 = 1.0;

/// Horizontal unit vector pointing from the shaded interior point toward the nearest open
/// perimeter bay, populated alongside `gl_enclosure` for directional raking daylight.
var<private> gl_bay_dir: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);

/// Horizontal unit vector along the garage deck's true structural drive-aisle axis (`f.along`),
/// populated alongside `gl_enclosure` so aisle luminaire tubes & floor reflections never flip 90 deg.
var<private> gl_aisle_dir: vec2<f32> = vec2<f32>(1.0, 0.0);

/// Set `true` on `agent-opaque` under Apple Metal IR pressure (`agents.rs`) alongside
/// `GL_ENCLOSURE = false` so agents attenuate outdoor sky IBL inside covered garages via
/// `look.lx[17].w` (`eye_indoor_share`) without compiling a second cluster walk in `look_light`.
const GL_ENCLOSURE_EYE: bool = false;

/// (`--garage-lights`, `--no-garage-enclosure` off) Lateral daylight share entering a covered
/// garage storey through its open perimeter band: INFERRED from ~1.3 m parapet opening view
/// factor + multi-bounce (`0.55` at bay edge, `0.073` at 5 m, `0.017` at 15 m, clamped to
/// `0.012` deep inside; `1.0` outside every storey or when `--no-garage-enclosure`).
fn gl_enclosure(world: vec3<f32>) -> f32 {
    if (!GL_ENCLOSURE || !GL_DECK_ON || lk_regional_view() || !sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u || frame.copy_step.z > 0.5) {
        return 1.0;
    }
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz <= 0.0 || vz > skyu.cluster.y) {
        return 1.0;
    }
    let vx = dot(rel, skyu.cam_right.xyz);
    let vy = dot(rel, skyu.cam_up.xyz);
    let ndc = vec2<f32>(vx / (vz * skyu.cluster.z * skyu.cluster.w), vy / (vz * skyu.cluster.z));
    let g = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(g.x), 0.0, f32(g.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(g.y), 0.0, f32(g.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(g.z), 0.0, f32(g.z) - 1.0));
    let c = (tz * g.y + ty) * g.x + tx;
    let count = min(sky_clusters[c], SKY_CLUSTER_CAP);
    if (count == 0u) {
        return 1.0;
    }
    let base = g.x * g.y * g.z + c * SKY_CLUSTER_CAP;
    var share = 1.0;
    gl_bay_dir = vec3<f32>(0.0, 1.0, 0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let li = sky_lights[sky_clusters[base + k]];
        if (li.kind != GL_DECK_KIND || !gl_in_piece(li, world)) {
            continue;
        }
        let q = world - li.pos;
        let u = vec2<f32>(li.dir.x, li.dir.z);
        let nw = vec2<f32>(-u.y, u.x);
        let s = dot(q.xz, u);
        let w = dot(q.xz, nw);
        // to its slanted ends (the walls), along s
        let d_s0 = s - (li.color.x + li.cos_outer * w);
        let d_s1 = (li.color.y + li.cos_inner * w) - s;
        var d = min(d_s0, d_s1);
        var bdir = select(vec2<f32>(u.x, u.y), vec2<f32>(-u.x, -u.y), d_s0 < d_s1);
        // to a long side, where no other piece of the storey continues past it
        let side = sign(w + 1e-4);
        let beyond = world + vec3<f32>(nw.x, 0.0, nw.y) * side * (li.color.z - abs(w) + 0.4);
        var open_side = true;
        for (var j = 0u; j < count; j = j + 1u) {
            let lj = sky_lights[sky_clusters[base + j]];
            if (j != k && lj.kind == GL_DECK_KIND && gl_in_piece(lj, beyond)) {
                open_side = false;
                break;
            }
        }
        if (open_side) {
            let d_w = li.color.z - abs(w);
            if (d_w < d) {
                d = d_w;
                bdir = nw * side;
            }
        }
        let dd = max(d, 0.0);
        let piece_e = select(
            clamp(0.42 / (1.0 + dd / 2.6 + 0.018 * dd * dd), 0.082, 0.42),
            clamp(0.50 / (1.0 + dd / 2.2 + 0.024 * dd * dd), 0.032, 0.50),
            GL_CINEMATIC,
        );
        if (piece_e < share) {
            share = piece_e;
            gl_bay_dir = vec3<f32>(bdir.x, 0.0, bdir.y);
            gl_aisle_dir = u;
        }
    }
    return share;
}
// sf:end

/// Lit windows on the far boxes at night (the far ring and every building
/// drawn as its footprint box): a grid of windows (3.0 m bays, 3.4 m storeys,
/// the pane 60 % x 55 % of the cell) lit by the room drive's occupancy
/// (night-interiors.js `nightPracticalProfile`), warm 2650 K or cool 4900 K by
/// its cool share (renderer.js emissive windows); where a cell is under two
/// pixels the pattern gives way to its mean so it cannot shimmer. Radiance:
/// a lit pane at ~25 lux-equivalent / pi of the lamps' scale, about 10 x a lit
/// road's.
fn sky_far_windows(world: vec3<f32>, n: vec3<f32>, object: u32, dpx: vec3<f32>, dpy: vec3<f32>) -> vec3<f32> {
    let dusk = look.rooms_env.x;
    if (lk_regional_view() || !sky_on(skyu.flags.x, SKY_LIGHTS) || dusk <= 0.0 || abs(n.y) > 0.3 || frame.copy_step.z > 0.5) {
        return vec3<f32>(0.0);
    }
    let t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
    let u = dot(world.xz, t) / 3.0;
    let v = world.y / 3.4;
    let cell = floor(vec2<f32>(u, v));
    let f = fract(vec2<f32>(u, v));
    let pane = step(0.2, f.x) * step(f.x, 0.8) * step(0.25, f.y) * step(f.y, 0.8);
    let h = st_hash(cell * vec2<f32>(1.37, 2.11) + f32(object % 4096u) * 0.731);
    let occ = look.rooms_env.y;
    let lit = step(h, occ);
    let cool = step(1.0 - look.rooms_env.w, st_hash(cell + 17.3));
    let col = select(vec3<f32>(1.0, 0.62, 0.34), vec3<f32>(0.86, 0.93, 1.0), cool > 0.5);
    let px = max(length(dpx), length(dpy)) / 3.0;
    let mean = occ * 0.33;
    let k = mix(pane * lit, mean, smoothstep(0.25, 0.6, px));
    let level = skyu.bloom_w2.z * 25.0 / LK_PI * dusk * (0.6 + 0.8 * st_hash(cell + 5.1));
    return col * k * level * (1.0 - look.sources.x);
}

// ---- wet ground (wet-surface-reflection.js puddleMaskNode, environment-ibl.js
// classed-material grade, street-surface-v2-render.js film and roughness) ----

fn sky_drain(k: f32) -> f32 {
    if (k < 0.0) {
        return 0.0;
    }
    if (k <= 1.3) {
        return 1.0;
    }
    if (k <= 3.0) {
        return mix(1.0, 0.5, (k - 1.3) / 1.7);
    }
    return max(0.0, mix(0.5, 0.0, (k - 3.0) / 1.2));
}

/// The pixel's footprint on a surface at `world` (m, along the view's grazing stretch).
fn sky_ground_footprint(world: vec3<f32>, n: vec3<f32>) -> f32 {
    let d = world - skyu.eye.xyz;
    let dist = length(d);
    let nv = abs(dot(n, d)) / max(dist, 1e-3);
    return dist * 2.0 * skyu.cluster.z / max(skyu.res.y, 1.0) / max(nv, 0.08);
}

/// Standing water inside a puddle levels horizontally under gravity; on steep hills
/// (`n_geom.y < 0.955`) preserve the sloped grade for downhill runoff films.
fn sky_level_puddle_normal(n_geom: vec3<f32>) -> vec3<f32> {
    let level_ok = smoothstep(0.955, 0.990, n_geom.y);
    return normalize(mix(n_geom, vec3<f32>(0.0, 1.0, 0.0), level_ok));
}

// Keep optical shore coverage separate from the column that can carry a wave.
// Input is the signed distance from the bed to the waterline, in metres.
// A wet sheen below 0.1 mm carries no resolved crowns. Reach full contrast
// by 1 mm without a hard edge when the pool expands.
fn sky_impact_gain(depth_m: f32, fill: f32) -> f32 {
    return smoothstep(0.0001, 0.001, min(depth_m, SP_POND_DRAIN_M * fill));
}

// Approximate the sub-cell steady head by balancing unit-area inflow
// (moving sheet entering over the upstream edge) against the same open
// fraction used by the micro solver, Q/A = 0.32 * sqrt(2 g h).
fn sky_inlet_head(film: f32, pan: vec2f, grade: f32) -> f32 {
    let speed_sq = 9.81 * (grade * pan.y + ST_INLET_DROP);
    let ratio = film / max(2.0 * pan.x * 0.32, 1e-6);
    return min(film, ratio * ratio * speed_sq / (2.0 * 9.81));
}

// x is the footprint of the draining pan, y the residual head over its opening.
var<private> sky_inlet: vec2f;
fn sky_pool_gain(depth_m: f32) -> f32 {
    if (!SF_STANDING_WATER) { return 1.0; }
    let water = mix(depth_m, min(depth_m, sky_inlet.y), sky_inlet.x);
    return sky_impact_gain(water, skyu.wet.y);
}

/// Puddle coverage 0..1 at a horizontal point (kerb distance in m, < 0 none).
/// Pools first along gutters (`sky_drain`) and fills organic carriageway & intersection
/// depressions in moderate-to-heavy rain rather than leaving mid-road/crosswalks dry.
fn sky_puddle(p: vec2<f32>, kerb: f32) -> f32 {
    let fill = clamp(skyu.wet.y, 0.0, 1.0);
    if (fill <= 0.0) {
        return 0.0;
    }
    let warp = vec2<f32>(st_noise(p * 0.19 + 3.7), st_noise(p * 0.19 + 19.1)) - 0.5;
    let q = p + warp * 2.4;
    let h = 0.52 * st_noise(q / 3.8 + 31.7) + 0.33 * st_noise(q / 1.45 + 7.9) + 0.15 * st_noise(q / 0.55 + 2.3);
    let field = h + 0.28 * sky_drain(kerb);
    let thr = mix(0.84, 0.54, pow(fill, 0.65));
    return smoothstep(thr - 0.095, thr + 0.095, field);
}

/// Multi-scale, directionally anti-aliased expanding concentric raindrop ring & splash-crown
/// spectrum for puddles, wet streets, plazas, and bridge decks.
/// Combines fine 3.5-5.5 cm close capillary rings, 8-11 cm mid-range rings, and 14-18 cm
/// heavy-drop rings visible cleanly out to ~22-24 m with exact per-direction Nyquist filtering
/// (zero flickering/aliasing), fresh random drop locations per cycle, and `rain_mm_h` density
/// scaling. Returns `vec3(slope_x, slope_z, splash_crown)`.
fn sky_rain_rings_multi(world: vec3<f32>, n_geom: vec3<f32>, fp_g: f32) -> vec3<f32> {
    let rate = skyu.wet.z;
    if (rate <= 0.0) {
        return vec3<f32>(0.0);
    }
    let rel = world - skyu.eye.xyz;
    let dist = length(rel);
    if (dist > 26.0) {
        return vec3<f32>(0.0);
    }
    let dist_fade = 1.0 - smoothstep(17.5, 25.5, dist);
    let fp_iso = dist * 2.0 * skyu.cluster.z / max(skyu.res.y, 1.0);
    if (fp_iso > 0.055) {
        return vec3<f32>(0.0);
    }
    let v_hz_len = length(rel.xz);
    let v_hz = select(vec2<f32>(1.0, 0.0), rel.xz / v_hz_len, v_hz_len > 1e-4);
    let rain_lo = smoothstep(0.05, 4.5, rate);
    let rain_hi = smoothstep(3.5, 18.0, rate);
    let t = skyu.wet.w;
    let p = world.xz;
    let shower = 0.86 + 0.18 * sin(p.x * 0.037 + p.y * 0.029 - t * 0.42);
    let density = clamp((0.16 + 0.46 * rain_lo + 0.32 * rain_hi) * shower, 0.06, 0.95);
    let vigor = mix(0.70, 1.32, rain_hi) * smoothstep(0.0, 0.55, rate);
    let drop_vis = 1.0 - smoothstep(0.008, 0.032, fp_iso);

    var sl = vec2<f32>(0.0);
    var spark = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let cell_m = select(select(select(0.36, 0.39, k == 1u), 0.64, k == 2u), 0.98, k == 3u);
        let lam_base = select(select(select(0.042, 0.049, k == 1u), 0.092, k == 2u), 0.155, k == 3u);
        // Fast per-band Nyquist early-out on isotropic footprint (skips fine layers at mid/far range).
        if (fp_iso > 0.96 * lam_base) {
            continue;
        }
        let speed = select(select(select(0.25, 0.27, k == 1u), 0.31, k == 2u), 0.36, k == 3u);
        let life = select(select(select(0.44, 0.48, k == 1u), 0.62, k == 2u), 0.76, k == 3u);
        let amp0 = select(select(select(0.215, 0.190, k == 1u), 0.178, k == 2u), 0.155, k == 3u);
        let band_w = select(select(select(1.0, 0.85, k == 1u), 0.62 + 0.38 * rain_lo, k == 2u), 0.38 + 0.62 * rain_hi, k == 3u);
        let off = select(
            select(select(vec2<f32>(0.0, 0.0), vec2<f32>(0.47, 0.71), k == 1u), vec2<f32>(0.29, 0.53), k == 2u),
            vec2<f32>(0.61, 0.19),
            k == 3u,
        );
        let cell = floor(p / cell_m + off);
        let s0 = cell * 1.37 + vec2<f32>(3.1, 7.9) * f32(k + 1u);
        let h0 = st_hash(s0);
        let cyc_f = t / life + h0;
        let cyc = floor(cyc_f);
        let age = fract(cyc_f);
        let sc = s0 + vec2<f32>(cyc * 13.73, cyc * 7.19);
        if (st_hash(sc + vec2<f32>(5.3, 1.7)) > density) {
            continue;
        }
        let h1 = st_hash(sc + vec2<f32>(9.2, 1.4));
        let h2 = st_hash(sc + vec2<f32>(4.4, 8.7));
        let c = (cell - off + 0.31 + 0.38 * vec2<f32>(h1, h2)) * cell_m;
        let d = p - c;
        let r = length(d);
        let cell_r = 0.295 * cell_m;
        if (r >= cell_r) {
            continue;
        }
        let dir = d / max(r, 1e-4);
        let cv = abs(dot(dir, v_hz));
        let lam = lam_base * (0.86 + 0.28 * h1);
        // Exact directional Nyquist footprint: keeps across-view ring arcs crisp out to ~22 m
        // while smoothly filtering foreshortened grazing edges so zero shimmer can occur.
        let fp_dir = mix(fp_iso, fp_g, cv * cv);
        let aa = 1.0 - smoothstep(0.28 * lam, 0.95 * lam, fp_dir);
        let cell_fade = 1.0 - smoothstep(cell_r * select(0.56, 0.78, SF_WET_OPTICS), cell_r, r);
        let onset = smoothstep(0.0, 0.08, age);
        let front = min(age * life * speed, cell_r * 0.84);
        let x = (r - front) / lam;
        let persistence = select(select(0.0, 1.0, sky_streak_pud > 0.0), sky_streak_pud, SF_WET_OPTICS);
        let decay = mix(1.0 - age, 1.0 - age * age, select(0.0, persistence, SF_PUDDLE_SHORE));
        let tail = select(1.0 - age, 1.0 - smoothstep(0.55, 1.0, age), SF_WET_OPTICS);
        let env = onset * tail * decay * cell_fade * exp(-0.34 * x * x) / (1.0 + r / (1.85 * lam));
        if (SF_WET_OPTICS) {
            // The crest briefly scatters the incident light as it travels.
            let crest = exp(-55.0 * x * x);
            spark += 0.18 * crest * aa * env * band_w;
        }
        sl = sl + dir * (sin(6.2831853 * x) * env * amp0 * aa * band_w);

        // Crisp transient impact splash crown rim + central Worthington droplet sparkle (bands 0..2).
        if (k < 3u && drop_vis > 0.001 && age < 0.17) {
            let ct = age / 0.17;
            let px_m = max(fp_iso * 0.85, 0.0032);
            let cr_r = (0.004 + ct * select(0.020, 0.028, k == 2u)) * (0.80 + 0.40 * h2);
            let rw = max(px_m * 0.95, 0.0038);
            let dr = (r - cr_r) / rw;
            // Trig-free azimuthal droplet crown modulation (`cos(2*theta)` & `sin(2*theta)`).
            let c2 = dir.x * dir.x - dir.y * dir.y;
            let s2 = 2.0 * dir.x * dir.y;
            let asym = 0.68 + 0.32 * (c2 * (h1 - 0.5) * 2.0 + s2 * (h2 - 0.5) * 2.0);
            var sp = exp(-dr * dr) * sin(ct * 3.14159) * asym * 0.29;
            if (age > 0.02 && age < 0.15) {
                let jt = (age - 0.02) / 0.13;
                let bw = max(px_m * 0.90, 0.0042);
                sp = sp + exp(-(r * r) / (bw * bw)) * sin(jt * 3.14159) * 0.38;
            }
            let sub_att = clamp(0.0085 / max(px_m, 0.0085), 0.25, 1.0);
            spark = spark + sp * drop_vis * sub_att * band_w;
        }
    }
    return vec3<f32>(sl.x * vigor * dist_fade, sl.y * vigor * dist_fade, spark * vigor * dist_fade);
}

/// Rain rings on standing water: one drop per 0.45 m cell at a random phase,
/// a ring widening at 0.3 m/s, gone in 0.55 s. Returns a tangent-plane slope.
fn sky_ripple(p: vec2<f32>) -> vec2<f32> {
    let rate = skyu.wet.z;
    if (rate <= 0.0) {
        return vec2<f32>(0.0);
    }
    let cell = floor(p / 0.45);
    let h = st_hash(cell * 1.7 + 3.1);
    let c = (cell + 0.25 + 0.5 * vec2<f32>(h, st_hash(cell + 9.2))) * 0.45;
    let speed = 0.6 + 1.2 * clamp(rate / 10.0, 0.0, 1.0);
    let age = fract(skyu.wet.w * speed / 0.55 + h);
    let d = p - c;
    let r = length(d);
    let front = age * 0.17;
    let x = (r - front) * 70.0;
    let amp = (1.0 - age) * (1.0 - age) * exp(-x * x * 0.12) * 0.35;
    return select(vec2<f32>(0.0), d / max(r, 1e-4) * cos(x) * amp, r < 0.2);
}

// sf:WEATHER_FX_FLOOR+
/// (`--weather-fx`) Raindrop impact splash & droplet sparkle intensity for the
/// current floor fragment, written by `sky_wet_street` / `sky_wet_generic_at` and
/// consumed + cleared by `look_light`.
var<private> sky_rain_spark: f32 = 0.0;

/// (`--weather-fx`) Standing water pooling across gutters, carriageways,
/// sidewalks and horizontal floors as rainwater accumulates (`skyu.wet.y` +
/// current rain rate). Returns (puddle_mask, water_depth, soaked_rim).
fn sky_puddle_fx(p: vec2<f32>, kerb: f32, asphalt: bool) -> vec3<f32> {
    let fill = clamp(skyu.wet.y + select(smoothstep(2.5, 20.0, skyu.wet.z) * 0.14, 0.0, SF_STANDING_WATER), 0.0, 1.0);
    if (fill <= 0.005) {
        return vec3<f32>(0.0);
    }
    let n_lg = st_noise(p / 4.2 + vec2<f32>(7.3, 19.1));
    let n_md = st_noise(p / 1.55 + vec2<f32>(31.7, 4.9));
    let n_sm = st_noise(p / 0.52 + vec2<f32>(11.4, 27.3));
    let topo = 0.50 * n_lg + 0.35 * n_md + 0.15 * n_sm;
    let gutter = select(0.0, sky_drain(kerb) * 0.38, asphalt && kerb >= 0.0);
    let basin = topo + gutter;
    let thr = mix(0.92, 0.45, pow(fill, 0.52)) + select(0.05, 0.02, asphalt);
    let pud = smoothstep(thr - 0.035, thr + 0.035, basin);
    let depth = clamp((basin - thr) / 0.28, 0.0, 1.0) * pud;
    let rim = smoothstep(thr - 0.14, thr - 0.01, basin) * (1.0 - pud);
    return vec3<f32>(pud, depth, rim);
}

/// (`--weather-fx`) Subtle wind-driven capillary ripples drifting downwind
/// across deeper standing puddles, faded out on grazing far views.
fn sky_puddle_wind(p: vec2<f32>, t: f32, fp_g: f32) -> vec2<f32> {
    let ws = length(skyu.wind.xy);
    let vis = 1.0 - smoothstep(0.04, 0.14, fp_g);
    if (ws < 1.5 || vis <= 0.001) {
        return vec2<f32>(0.0);
    }
    let wd = skyu.wind.xy / ws;
    let perp = vec2<f32>(-wd.y, wd.x);
    let along = dot(p, wd);
    let across = dot(p, perp);
    let gain = smoothstep(1.5, 11.0, ws) * 0.024 * vis;
    let p1 = along * 28.0 - t * (5.5 + ws * 0.9) + sin(across * 6.5) * 1.4;
    let p2 = along * 46.0 - t * (8.5 + ws * 1.3) - sin(across * 11.0) * 1.1;
    let dw = (cos(p1) * 0.65 + cos(p2) * 0.35) * gain;
    return wd * dw + perp * (sin(p1 * 0.7 + across * 8.0) * gain * 0.25);
}

/// (`--weather-fx`) Raindrops impacting standing puddles and wet floors:
/// three staggered scales of expanding capillary ripple rings on standing water,
/// plus delicate impact splash crowns and parallaxed rebounding droplet sparkles
/// on both puddles and wet pavement. Uses the grazing ground footprint (`fp_g`)
/// so distant low-angle roadways stay mirror-smooth with zero ripple aliasing.
/// Returns (slope_x, slope_z, sparkle).
fn sky_rain_floor_fx(world: vec3<f32>, pud: f32, w: f32, v: vec3<f32>) -> vec3<f32> {
    let rate = skyu.wet.z;
    if (rate <= 0.1 || !sky_on(skyu.flags.x, SKY_RAIN)) {
        return vec3<f32>(0.0);
    }
    let dist = length(world - skyu.eye.xyz);
    let fp = max(dist * 2.0 * skyu.cluster.z * skyu.res.w, 1e-4);
    let fp_g = fp / max(abs(v.y), 0.14);
    if (fp_g > 0.24) {
        return vec3<f32>(0.0);
    }
    let rain = smoothstep(0.15, 7.0, rate);
    let heavy_r = smoothstep(5.0, 20.0, rate);
    let t = skyu.wet.w;
    let p = world.xz;
    let view_par = v.xz / max(abs(v.y), 0.26);
    // Natural rain intensity spectrum + passing spatial shower bands across city blocks.
    let shower = 0.84 + 0.22 * sin(p.x * 0.031 + p.y * 0.023 - t * 0.45) * cos(p.x * 0.019 - p.y * 0.037 - t * 0.31);
    let density = clamp((0.18 + 0.50 * rain + 0.26 * heavy_r) * shower, 0.08, 0.96);
    let vigor = mix(0.75, 1.35, heavy_r);
    var g = vec2<f32>(0.0);
    var spark = 0.0;
    for (var k = 0u; k < 3u; k = k + 1u) {
        let sc = select(select(2.2, 3.6, k == 1u), 5.6, k == 2u);
        let freq = select(select(1.12, 1.58, k == 1u), 2.25, k == 2u) * mix(0.85, 1.25, heavy_r);
        let ring_vis = 1.0 - smoothstep(0.028 / (sc / 2.2), 0.095 / (sc / 2.2), fp_g);
        let drop_vis = 1.0 - smoothstep(0.055, 0.20, fp_g);
        if (ring_vis <= 0.001 && drop_vis <= 0.001) {
            continue;
        }
        let q = p * sc + vec2<f32>(f32(k) * 0.43, f32(k) * 0.67);
        let cell = floor(q);
        let h = st_hash(cell * 1.7 + vec2<f32>(f32(k) * 19.3 + 3.1, f32(k) * 7.7 + 1.9));
        let h2 = fract(h * 17.31);
        let h3 = fract(h * 43.7);
        if (fract(h * 89.3) > density) {
            continue;
        }
        let centre = cell + vec2<f32>(0.30 + 0.40 * h, 0.30 + 0.40 * h2);
        let phase = fract(t * freq + h * 7.3 + f32(k) * 0.37);
        let d_m = (q - centre) / sc;
        let r_m = length(d_m);
        // Keep every expanding capillary ring strictly within its 0.30/sc cell margin with a smooth
        // circular boundary mask so rings never clip into artificial square tiles.
        let cell_r = 0.28 / sc;
        let cell_fade = 1.0 - smoothstep(cell_r * 0.62, cell_r, r_m);
        let onset = smoothstep(0.0, 0.08, phase);
        let size = (0.70 + 0.50 * h2) * mix(0.88, 1.12, heavy_r);
        let travel = min(0.115 * size, cell_r * 0.85);
        // Gentle, organic capillary ripples on standing water (and subtle dimple on wet film).
        if (ring_vis > 0.001 && cell_fade > 0.001) {
            if (pud > 0.02) {
                let lam = 0.016 * (0.85 + 0.30 * h2);
                let x = (r_m - phase * travel) / lam;
                let env = exp(-x * x * 0.45) * onset * (1.0 - phase) * (1.0 - phase) * cell_fade * ring_vis * pud;
                g = g + (d_m / max(r_m, 1e-4)) * (sin(6.2831853 * x) * env * 0.18 * vigor);
            } else if (phase < 0.14) {
                let x = (r_m - phase * min(0.045 * size, cell_r * 0.6)) / 0.012;
                let env = exp(-x * x * 0.55) * onset * (1.0 - phase / 0.14) * cell_fade * ring_vis * w * 0.05 * vigor;
                g = g + (d_m / max(r_m, 1e-4)) * (sin(6.2831853 * x) * env);
            }
        }
        // Understated splash glint on standing puddles (avoid bright painted white rings on asphalt).
        let crown_dur = mix(0.06, 0.085, pud);
        let jet_end = mix(0.11, 0.16, pud);
        if (drop_vis > 0.001 && phase < jet_end && pud > 0.05) {
            let px_m = max(fp * 0.7, 0.0035);
            var sp = 0.0;
            if (phase < crown_dur) {
                let ct = phase / crown_dur;
                let cr_r = (0.003 + ct * 0.016) * size;
                let ang = atan2(d_m.y, d_m.x);
                let asym = 0.65 + 0.35 * sin(ang * 3.0 + h * 23.0) * cos(ang * 5.0 - h2 * 17.0);
                let rw = max(px_m * 0.95, 0.0032);
                let dr = (r_m - cr_r) / rw;
                sp = sp + exp(-dr * dr) * sin(ct * 3.14159) * asym * 0.18 * pud;
            }
            if (phase > 0.015 && phase < jet_end) {
                let jt = (phase - 0.015) / (jet_end - 0.015);
                let h_jet_m = 0.030 * size * sin(jt * 3.14159);
                let p_jet = d_m + view_par * h_jet_m;
                let bw = max(px_m * 0.85, 0.0038);
                sp = sp + exp(-dot(p_jet, p_jet) / (bw * bw)) * sin(jt * 3.14159) * 0.36 * pud;
            }
            let sub_att = clamp(0.008 / max(px_m, 0.008), 0.25, 1.0);
            spark = spark + sp * drop_vis * sub_att * vigor * (0.55 + 0.45 * h3);
        }
    }
    return vec3<f32>(g.x, g.y, spark * rain * max(w, pud));
}
// sf:end

/// Wet the street surface (the carriageway and the walk), before lighting.
fn sky_wet_street(s: ptr<function, Surface>, world: vec3<f32>, n_geom: vec3<f32>, kerb: f32, asphalt: bool) {
// sf:WEATHER_FX_FLOOR+
    sky_rain_spark = 0.0;
// sf:end
    var w = skyu.wet.x;
    if (!sky_on(skyu.flags.x, SKY_WET) || w < 0.02) {
        return;
    }
    if (sky_w2_on()) {
        sky_w2_street(s, world, n_geom, kerb, asphalt); // (`--wet-surfaces`)
        return;
    }
    if (sky_on(skyu.flags.x, SKY_DAMP)) {
        w = w * sky_damp_left(world.xz, select(-1.0, kerb, asphalt)); // (`--weather damp`) drying patches
    }
    var darken = select(0.66, 0.64, asphalt);
    var wet_rough = select(0.32, mix(0.24, 0.17, smoothstep(0.35, 0.90, w)), asphalt);
    let cine = SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC);
    if (cine) {
        // (`--look cinematic`, stage L3) the film darker and glossier
        darken = select(SKY_CINE_WET_DARKEN.y, SKY_CINE_WET_DARKEN.x, asphalt);
        wet_rough = select(SKY_CINE_WET_ROUGH.y, SKY_CINE_WET_ROUGH.x, asphalt);
    }
    let fp = sky_ground_footprint(world, n_geom);
// sf:WEATHER_FX_FLOOR+
    let fx = sky_weather_fx_on(skyu.cirrus);
    var pud = 0.0;
    var pud_depth = 0.0;
    var pud_rim = 0.0;
    if (n_geom.y > 0.95) {
        if (fx) {
            let pf = sky_puddle_fx(world.xz, kerb, asphalt);
            pud = pf.x * w;
            pud_depth = pf.y * w;
            pud_rim = pf.z * w;
        } else {
            pud = sky_puddle(world.xz, select(-1.0, kerb, asphalt)) * w;
        }
        if (SF_STREET_PBR || SF_STREETSCAPE_LOOK || SF_STRUCTURE_WEATHER) {
            pud = max(pud, sp_pond); // (`--street-pbr`, `--streetscape-look`, `--structure-weather`) the water the street/deck relief holds
        }
    }
    if (cine && n_geom.y > 0.7) {
        let walk_flat = select(smoothstep(0.92, 0.992, n_geom.y), 1.0, asphalt);
        sky_streak_w = w * walk_flat;
        sky_streak_pud = pud * walk_flat;
    }
    (*s).albedo = (*s).albedo * mix(1.0, darken, w) * (1.0 - 0.16 * pud_rim) * (1.0 - 0.2 * pud - 0.14 * pud_depth);
    // The film's grazing sheet: widened smoothly for mid-angle street/crosswalk readability on
    // `--quality medium` while keeping concrete sidewalks satin at grazing angles.
    let v = normalize(skyu.eye.xyz - world);
    let graze = smoothstep(select(0.28, 0.38, asphalt), 0.05, abs(dot(n_geom, v))) * select(0.0, 1.0, n_geom.y > 0.95);
    let film = mix(wet_rough, select(0.16, 0.06, asphalt), graze * select(0.68, 0.92, asphalt));
    let pud_rough = select(0.04, mix(0.042, 0.018, pud_depth), fx);
    (*s).rough = mix(mix((*s).rough, film, select(w, sky_film_cover(w), skyu.more2.x < -1.5)), pud_rough, pud);
    // Gravity-level puddle normals and smooth flat-road quad facet jumps so triangle diagonals
    // never slice nighttime headlight streaks or daytime puddle reflections in half.
    let detail_n = (*s).n - n_geom;
    let flat_film = smoothstep(0.955, 0.992, n_geom.y);
    let film_base = normalize(mix(n_geom, vec3<f32>(0.0, 1.0, 0.0), flat_film * w * select(0.45, 0.92, asphalt)));
    var n = normalize(film_base + detail_n * (1.0 - clamp(w * select(0.70, 0.75, asphalt), 0.0, 1.0)));
    if (pud > 0.01) {
        let n_pud_base = sky_level_puddle_normal(n_geom);
        n = normalize(mix(n, n_pud_base, smoothstep(0.0, 1.0, pud)));
    }
    let basin = select(max(0.0, pud - 0.5 * w), pud_depth, fx) * SP_POND_DRAIN_M;
    let gain = sky_pool_gain(select(basin, sp_pond_water, sp_pond_water > -1.0));
    if (fx && n_geom.y > 0.92) {
        if (pud_depth > 0.05) {
            let fp_g = max(length(world - skyu.eye.xyz) * 2.0 * skyu.cluster.z * skyu.res.w, 1e-4) / max(abs(v.y), 0.14);
            let wr = sky_puddle_wind(world.xz, skyu.wet.w, fp_g) * pud_depth;
            n = normalize(n + vec3<f32>(wr.x, 0.0, wr.y));
        }
        let imp = sky_rain_floor_fx(world, pud, w, v) * gain;
        let rng = sky_rain_rings_multi(world, n_geom, fp) * gain * select(max(pud, 0.22 * w), pud, SF_STANDING_WATER);
        n = normalize(n + vec3<f32>(imp.x * 0.45 + rng.x, 0.0, imp.y * 0.45 + rng.y));
        sky_rain_spark = max(imp.z, rng.z);
    } else if (pud > 0.01) {
        let rng = sky_rain_rings_multi(world, n_geom, fp) * pud * gain;
        n = normalize(n + vec3<f32>(rng.x, 0.0, rng.y));
        sky_rain_spark = max(sky_rain_spark, rng.z);
    } else if (!SF_STANDING_WATER && w > 0.35 && n_geom.y > 0.95 && skyu.wet.z > 0.5) {
        let rng = sky_rain_rings_multi(world, n_geom, fp) * (0.24 * w);
        n = normalize(n + vec3<f32>(rng.x, 0.0, rng.y));
        sky_rain_spark = max(sky_rain_spark, rng.z * 0.40);
    }
    if (pud > 0.03 && lq_active()) {
        let lq_w = lq_window_w(world.xz);
        if (lq_w > 0.01) {
            let g = clamp(lq_grad_h(world.xz) * (0.65 * pud * lq_w * gain), vec2<f32>(-0.12), vec2<f32>(0.12));
            n = normalize(n + vec3<f32>(-g.x, 0.0, -g.y));
        }
    }
    (*s).n = n;
// sf:end
// sf:WEATHER_FX_FLOOR-
    var pud = 0.0;
    if (n_geom.y > 0.95) {
        pud = sky_puddle(world.xz, select(-1.0, kerb, asphalt)) * w;
        if (SF_STREET_PBR || SF_STREETSCAPE_LOOK || SF_STRUCTURE_WEATHER) {
            pud = max(pud, sp_pond); // (`--street-pbr`, `--streetscape-look`, `--structure-weather`) the water the street/deck relief holds
        }
    }
    if (cine && n_geom.y > 0.7) {
        let walk_flat = select(smoothstep(0.92, 0.992, n_geom.y), 1.0, asphalt);
        sky_streak_w = w * walk_flat;
        sky_streak_pud = pud * walk_flat;
    }
    (*s).albedo = (*s).albedo * mix(1.0, darken, w) * (1.0 - 0.2 * pud);
    let v = normalize(skyu.eye.xyz - world);
    let graze = smoothstep(select(0.28, 0.38, asphalt), 0.05, abs(dot(n_geom, v))) * select(0.0, 1.0, n_geom.y > 0.95);
    let film = mix(wet_rough, select(0.16, 0.06, asphalt), graze * select(0.68, 0.92, asphalt));
    (*s).rough = mix(mix((*s).rough, film, w), 0.04, pud);
    let detail_n = (*s).n - n_geom;
    let flat_film = smoothstep(0.955, 0.992, n_geom.y);
    let film_base = normalize(mix(n_geom, vec3<f32>(0.0, 1.0, 0.0), flat_film * w * select(0.45, 0.92, asphalt)));
    var n = normalize(film_base + detail_n * (1.0 - clamp(w * select(0.70, 0.75, asphalt), 0.0, 1.0)));
    let basin = max(0.0, pud - 0.5 * w) * SP_POND_DRAIN_M;
    let gain = sky_pool_gain(select(basin, sp_pond_water, sp_pond_water > -1.0));
    if (pud > 0.01) {
        let n_pud_base = sky_level_puddle_normal(n_geom);
        n = normalize(mix(n, n_pud_base, smoothstep(0.0, 1.0, pud)));
        let rng = sky_rain_rings_multi(world, n_geom, fp) * pud * gain;
        n = normalize(n + vec3<f32>(rng.x, 0.0, rng.y));
        if (pud > 0.03 && lq_active()) {
            let lq_w = lq_window_w(world.xz);
            if (lq_w > 0.01) {
                let g = clamp(lq_grad_h(world.xz) * (0.65 * pud * lq_w * gain), vec2<f32>(-0.12), vec2<f32>(0.12));
                n = normalize(n + vec3<f32>(-g.x, 0.0, -g.y));
            }
        }
    }
    (*s).n = n;
// sf:end
}

/// `sky_wet_generic` at `world` (look_light): with `--wet-surfaces` the
/// switch's porosity, puddles and wall runs (`sky_w2_generic`).
fn sky_wet_generic_at(s: ptr<function, Surface>, ng: vec3<f32>, world: vec3<f32>, allow_puddle: bool) {
    if (sky_w2_on()) {
        if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02) {
            sky_w2_generic(s, ng, world, allow_puddle);
        }
        return;
    }
    sky_wet_generic(s, ng);
// sf:WEATHER_FX_FLOOR+
    sky_rain_spark = 0.0;
    let w = skyu.wet.x;
    if (allow_puddle && sky_on(skyu.flags.x, SKY_WET) && w >= 0.02 && sky_weather_fx_on(skyu.cirrus) && ng.y > 0.97) {
        let pf = sky_puddle_fx(world.xz, -1.0, false);
        // Keep standing mirror puddles off vegetated grass slopes; pool on flat plazas, decks and roofs.
        let grass = smoothstep(0.015, 0.055, (*s).albedo.g - max((*s).albedo.r, (*s).albedo.b));
        let hard = 1.0 - 0.85 * grass;
        let pud = pf.x * w * hard;
        let depth = pf.y * w * hard;
        let rim = pf.z * w * hard;
        let v = normalize(skyu.eye.xyz - world);
        (*s).albedo = (*s).albedo * (1.0 - 0.14 * rim) * (1.0 - 0.2 * pud - 0.12 * depth);
        (*s).rough = mix((*s).rough, mix(0.08, 0.04, depth), pud);
        let n_pud_g = sky_level_puddle_normal(ng);
        var n = normalize(mix((*s).n, n_pud_g, clamp(pud * 0.95, 0.0, 1.0)));
        if (depth > 0.05) {
            let fp_g = max(length(world - skyu.eye.xyz) * 2.0 * skyu.cluster.z * skyu.res.w, 1e-4) / max(abs(v.y), 0.14);
            let wr = sky_puddle_wind(world.xz, skyu.wet.w, fp_g) * depth;
            n = normalize(n + vec3<f32>(wr.x, 0.0, wr.y));
        }
        let fp_gen = sky_ground_footprint(world, ng);
        let gain = sky_pool_gain(depth * SP_POND_DRAIN_M);
        let imp = sky_rain_floor_fx(world, pud, w, v) * gain;
        let rng = sky_rain_rings_multi(world, ng, fp_gen) * gain * select(max(pud, 0.20 * w * hard), pud, SF_STANDING_WATER);
        n = normalize(n + vec3<f32>(imp.x * 0.45 + rng.x, 0.0, imp.y * 0.45 + rng.y));
        if (pud > 0.03 && lq_active()) {
            let lq_w = lq_window_w(world.xz);
            if (lq_w > 0.01) {
                let g = clamp(lq_grad_h(world.xz) * (2.6 * pud * lq_w * gain), vec2<f32>(-0.45), vec2<f32>(0.45));
                n = normalize(n + vec3<f32>(-g.x, 0.0, -g.y));
            }
        }
        (*s).n = n;
        sky_rain_spark = max(imp.z, rng.z);
    }
// sf:end
}

/// Any other surface in the rain: roofs and ground soak (masonry darken 0.78,
/// wet roughness 0.54), walls take a third of it.
fn sky_wet_generic(s: ptr<function, Surface>, ng: vec3<f32>) {
    let w = skyu.wet.x;
    if (!sky_on(skyu.flags.x, SKY_WET) || w < 0.02) {
        return;
    }
    let wt = w * (0.33 + 0.67 * smoothstep(0.5, 0.9, ng.y));
    (*s).albedo = (*s).albedo * mix(1.0, 0.78, wt);
    (*s).rough = mix((*s).rough, min((*s).rough, 0.54), wt);
}

/// The screen-space reflection on glossy ground: a march of the mirrored ray
/// through the previous frame's depth (the occlusion pass's half-resolution
/// view distance, with the camera it was made with), the hit read from the
/// previous resolved frame (wet-surface-reflection.js WET_REFLECTION_MARCH:
/// 12 steps from 0.12 m, first 0.22 m, x1.7, scaled by range / 30 m, 6
/// refinements, no ray above an elevation sine of 0.5). rgb radiance, a weight.
fn sky_ssr(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec4<f32> {
    return sky_surface_reflection(world, n, v, rough, false);
}

fn sky_surface_reflection(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32, lake_in: bool) -> vec4<f32> {
    if (!LK_FRAG_SSR_ANY) {
        return vec4<f32>(0.0);
    }
    let lake = lake_in;
    if (LK_FRAG_SSR_COMPLEX && !lake && sky_sr_on()) {
        return sky_sr_ssr(world, n, v, rough); // (`--screen-reflect`)
    }
    if (LK_FRAG_SSR_COMPLEX && !lake && SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
        return sky_ssr_cine(world, n, v, rough); // (`--look cinematic`, stage L3)
    }
    let wet_road_ssr = !lake && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && n.y > 0.85;
// sf:INTERIOR_VOLUMES+
    let iv_int_ssr = iv_ssr_interior && !lake;
    let iv_fl_hi = (SF_STATION_PATINA || SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && iv_int_ssr && n.y > 0.70;
    let ssr_rough_max = select(select(0.36, 0.42, wet_road_ssr), 0.48, iv_fl_hi);
// sf:INTERIOR_VOLUMES-
    let ssr_rough_max = select(0.36, 0.42, wet_road_ssr);
// sf:end
    if (!sky_on(skyu.flags.x, SKY_SSR) || skyu.flags.z == 0u || look.ao_params.x < 0.5 || rough > ssr_rough_max || frame.copy_step.z > 0.5) {
        return vec4<f32>(0.0);
    }
    let r = reflect(-v, n);
// sf:!INTERIOR_VOLUMES&!UNIFIED_REFLECT+
    if ((lake && r.y <= 0.0) || r.y > 0.5 || n.y < 0.6) {
        return vec4<f32>(0.0);
    }
// sf:INTERIOR_VOLUMES&!UNIFIED_REFLECT+
    let iv_vert = iv_ssr_allow && !lake;
    if ((lake && r.y <= 0.0) || r.y > select(0.5, 0.72, iv_vert || iv_fl_hi) || (n.y < 0.6 && !iv_vert)) {
        return vec4<f32>(0.0);
    }
// sf:!INTERIOR_VOLUMES&UNIFIED_REFLECT+
    let ur_vert = SF_UNIFIED_REFLECT && n.y < 0.6 && !lake;
    if ((lake && r.y <= 0.0) || r.y > select(0.5, 0.65, ur_vert) || (n.y < 0.6 && (!SF_UNIFIED_REFLECT || lake || (!sky_sr_glass && rough > 0.30)))) {
        return vec4<f32>(0.0);
    }
// sf:INTERIOR_VOLUMES&UNIFIED_REFLECT+
    let iv_vert = iv_ssr_allow && !lake;
    let ur_vert = (SF_UNIFIED_REFLECT || iv_vert) && n.y < 0.6 && !lake;
    if ((lake && r.y <= 0.0) || r.y > select(select(0.5, 0.72, iv_fl_hi), select(0.65, 0.72, iv_vert), ur_vert) || (n.y < 0.6 && ((!SF_UNIFIED_REFLECT && !iv_vert) || lake || (!sky_sr_glass && !iv_vert && rough > 0.30)))) {
        return vec4<f32>(0.0);
    }
// sf:end
    let dims = sky_ao_z_dims();
    let range = length(world - skyu.eye.xyz);
// sf:INTERIOR_VOLUMES+
    if (iv_int_ssr && range > select(26.0, 42.0, iv_fl_hi)) {
        return vec4<f32>(0.0);
    }
// sf:end
// sf:UNIFIED_REFLECT+
    if (ur_vert && range > 95.0) {
        return vec4<f32>(0.0);
    }
// sf:end
// sf:INTERIOR_VOLUMES&!UNIFIED_REFLECT+
    if (iv_vert && range > 24.0) {
        return vec4<f32>(0.0);
    }
// sf:end
// sf:INTERIOR_VOLUMES+
    var step = select(0.22, 0.24, iv_int_ssr) * max(range / 30.0, 1.0);
// sf:INTERIOR_VOLUMES-
    var step = 0.22 * max(range / 30.0, 1.0);
// sf:end
    // Start beyond the water plane’s own depth footprint at grazing angles.
    var t = select(0.12, max(0.4, 0.12 / max(0.015, r.y)), lake);
    var t_prev = 0.0;
    var hit = -1.0;
// sf:INTERIOR_VOLUMES+
    let ssr_steps = select(12, select(8, 12, iv_fl_hi), iv_int_ssr);
    let step_grow = select(1.7, select(1.75, 1.55, iv_fl_hi), iv_int_ssr);
    for (var i = 0; i < ssr_steps; i = i + 1) {
// sf:INTERIOR_VOLUMES-
    for (var i = 0; i < 12; i = i + 1) {
// sf:end
        let p = world + r * t;
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            break;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        // Reconstruct the height of the sampled depth along the camera ray.
        // Reject the lake's own reflected image, including at shallow angles.
        let above = !lake || look.ao_cam.y + (p.y - look.ao_cam.y) * z / max(0.001, zr) > world.y + 0.09;
        // The opposite bank is much farther away than a road puddle’s reflector.
        // Bracket its first crossing, then check thickness at the refined hit.
        if (above && z > 0.0 && zr > z + 0.05 && (lake || zr - z < 0.6 + 0.04 * z)) {
            hit = t;
            break;
        }
        t_prev = t;
        t = t + step;
// sf:INTERIOR_VOLUMES+
        step = step * step_grow;
// sf:INTERIOR_VOLUMES-
        step = step * 1.7;
// sf:end
    }
    if (hit < 0.0) {
        return vec4<f32>(0.0);
    }
    var lo = t_prev;
    var hi = hit;
// sf:INTERIOR_VOLUMES+
    let ssr_refine = select(6, select(2, 4, iv_fl_hi), iv_int_ssr);
    for (var i = 0; i < ssr_refine; i = i + 1) {
// sf:INTERIOR_VOLUMES-
    for (var i = 0; i < 6; i = i + 1) {
// sf:end
        let mid = 0.5 * (lo + hi);
        let p = world + r * mid;
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        let above = !lake || look.ao_cam.y + (p.y - look.ao_cam.y) * z / max(0.001, zr) > world.y + 0.09;
        if (above && z > 0.0 && zr > z) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let p = world + r * hi;
    let clip = look.ao_vp * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    var c = textureSampleLevel(sky_prev, lk_ao_samp, uv, 0.0).rgb;
    var confidence = 1.0;
    if (lake) {
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let separation = abs(dot(p - look.ao_cam.xyz, look.ao_fwd.xyz) - z);
        confidence = 1.0 - smoothstep(0.35, 1.7 + 0.015 * z, separation);
        let blur = vec2<f32>(0.0, 1.8 / max(1.0, f32(dims.y)));
        c = c * 0.5 + 0.25 * (textureSampleLevel(sky_prev, lk_ao_samp, uv - blur, 0.0).rgb + textureSampleLevel(sky_prev, lk_ao_samp, uv + blur, 0.0).rgb);
    }
// sf:INTERIOR_VOLUMES+
    if (!lake && iv_fl_hi) {
        // Soft vertical glossy lobe blur on honed station granite & marble floors so reflected
        // gallery posters, piers, glass rails, and bright hall stretch naturally without louver striping.
        let lobe_y = clamp(max(rough * rough * 0.18, 0.0065), 0.0065, 0.038);
        let b1 = vec2<f32>(0.0, lobe_y * 0.5);
        let b2 = vec2<f32>(0.0, lobe_y);
        c = c * 0.36
            + (textureSampleLevel(sky_prev, lk_ao_samp, vec2<f32>(uv.x, clamp(uv.y - b1.y, 0.0, 1.0)), 0.0).rgb
             + textureSampleLevel(sky_prev, lk_ao_samp, vec2<f32>(uv.x, clamp(uv.y + b1.y, 0.0, 1.0)), 0.0).rgb) * 0.22
            + (textureSampleLevel(sky_prev, lk_ao_samp, vec2<f32>(uv.x, clamp(uv.y - b2.y, 0.0, 1.0)), 0.0).rgb
             + textureSampleLevel(sky_prev, lk_ao_samp, vec2<f32>(uv.x, clamp(uv.y + b2.y, 0.0, 1.0)), 0.0).rgb) * 0.10;
    }
// sf:end
    // The JS ceiling on a hit's radiance (6 x the sky + 3, in exposure terms).
    let cap = 8.0 / max(look.key.w, 0.1);
    c = c * min(1.0, cap / max(lk_luma(c), 1e-4));
    let edge = smoothstep(0.0, 0.05, min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)));
// sf:INTERIOR_VOLUMES&!UNIFIED_REFLECT+
    let iv_df = select(select(1.0, 1.0 - smoothstep(select(16.0, 24.0, iv_fl_hi), select(26.0, 42.0, iv_fl_hi), range), iv_int_ssr), 1.0 - smoothstep(14.0, 24.0, range), iv_vert);
    let r_fade = 1.0 - smoothstep(select(select(0.1, 0.12, wet_road_ssr), 0.28, iv_fl_hi), ssr_rough_max, rough);
    let w = edge * r_fade * (1.0 - smoothstep(select(0.3, 0.50, iv_fl_hi), select(0.5, 0.72, iv_fl_hi), r.y)) * iv_df;
// sf:!INTERIOR_VOLUMES&!UNIFIED_REFLECT+
    let w = edge * (1.0 - smoothstep(select(0.1, 0.12, wet_road_ssr), ssr_rough_max, rough)) * (1.0 - smoothstep(0.3, 0.5, r.y));
// sf:end
// sf:UNIFIED_REFLECT+
    let ry_fade = 1.0 - smoothstep(select(select(0.3, 0.50, ssr_rough_max > 0.40), 0.45, ur_vert), select(select(0.5, 0.72, ssr_rough_max > 0.40), 0.65, ur_vert), r.y);
    let dist_fade = select(1.0, 1.0 - smoothstep(45.0, 95.0, range), ur_vert);
    let r_fade_u = 1.0 - smoothstep(select(0.1, 0.28, ssr_rough_max > 0.40), ssr_rough_max, rough);
    let w = edge * r_fade_u * ry_fade * dist_fade;
// sf:end
    return vec4<f32>(c, w * confidence);
}

// ---- (`--look cinematic`, stage L3) the reflection on glossy ground, longer
// and softer: up to roughness 0.5 (damp asphalt) fading from 0.3, a march of
// 24 steps from 0.15 m x 1.32 (about 370 m at 30 m, scaled by range /
// 30 m) that takes the first step behind the depth as its hit and refines
// it (a long step can no longer jump a pole's thickness test), the hit's
// colour read as 7 taps along the frame's vertical, as long as the film's
// lobe (so signs, signals, windows and lamps streak down the street like the
// lights' analytic streaks), and its brightness cap raised from the JS's 8
// to 24 x the exposure (neon and lit signs keep their colour). Compiled into
// the street's pipelines only with SF_CINEMATIC (`SKY_CINE_FULL`). ----
const SKY_CINE_SSR_ROUGH: vec2<f32> = vec2<f32>(0.3, 0.5);
const SKY_CINE_SSR_STEPS: i32 = 24;
const SKY_CINE_SSR_STEP: vec2<f32> = vec2<f32>(0.15, 1.32);
const SKY_CINE_SSR_CAP: f32 = 24.0;

fn sky_ssr_cine_uv(p: vec3<f32>) -> vec3<f32> {
    let clip = look.ao_vp * vec4<f32>(p, 1.0);
    if (clip.w <= 1e-3) {
        return vec3<f32>(-1.0);
    }
    return vec3<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5, 1.0);
}

fn sky_ssr_cine(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec4<f32> {
// sf:INTERIOR_VOLUMES+
    let iv_fl_hi = (SF_STATION_PATINA || SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && iv_ssr_interior && n.y > 0.70;
    // (`--photoreal`) the wider glossy window (0.36 .. 0.58) takes precedence when on.
    let cine_r_max = select(select(SKY_CINE_SSR_ROUGH.y, 0.52, iv_fl_hi), 0.58, SF_PHOTOREAL);
// sf:INTERIOR_VOLUMES-
    let iv_fl_hi = false;
    let cine_r_max = select(SKY_CINE_SSR_ROUGH.y, 0.58, SF_PHOTOREAL);
// sf:end
// sf:HYBRID_REFLECT+
    let hyb_fl_hi = SF_HYBRID_REFLECT && n.y > 0.70;
    let hyb_dry_satin = select(0.0, (1.0 - clamp(sky_streak_w, 0.0, 1.0)) * smoothstep(0.12, 0.16, rough), hyb_fl_hi);
// sf:end
    let max_r_cine = select(cine_r_max, 0.56, sky_sr_interior && !SF_PHOTOREAL); // (`--photoreal`'s window as is)
    if (!sky_on(skyu.flags.x, SKY_SSR) || skyu.flags.z == 0u || look.ao_params.x < 0.5 || rough > max_r_cine || frame.copy_step.z > 0.5) {
        return vec4<f32>(0.0);
    }
    let r = reflect(-v, n);
    // (a car's clearcoat: its flanks too, the street and the fronts across it)
// sf:!UNIFIED_REFLECT&!HYBRID_REFLECT+
    if (r.y > select(0.6, 0.78, iv_fl_hi) || (n.y < 0.6 && !sky_sr_interior && !(LK_GLASS_COAT && LK_COAT && sky_coat > 0.0))) {
        return vec4<f32>(0.0);
    }
// sf:!UNIFIED_REFLECT&HYBRID_REFLECT+
    if (r.y > select(0.6, 0.78, iv_fl_hi || hyb_fl_hi) || (n.y < 0.6 && !sky_sr_interior && !(LK_GLASS_COAT && LK_COAT && sky_coat > 0.0))) {
        return vec4<f32>(0.0);
    }
// sf:UNIFIED_REFLECT&!HYBRID_REFLECT+
    let has_coat = LK_GLASS_COAT && LK_COAT && sky_coat > 0.0;
    let ur_vert = (SF_UNIFIED_REFLECT || sky_sr_interior) && n.y < 0.6 && !has_coat;
    if (r.y > select(select(0.6, 0.78, iv_fl_hi), 0.72, ur_vert) || (n.y < 0.6 && !has_coat && !sky_sr_interior && (!SF_UNIFIED_REFLECT || (!sky_sr_glass && rough > 0.30)))) {
        return vec4<f32>(0.0);
    }
// sf:UNIFIED_REFLECT&HYBRID_REFLECT+
    let has_coat = LK_GLASS_COAT && LK_COAT && sky_coat > 0.0;
    let ur_vert = (SF_UNIFIED_REFLECT || sky_sr_interior) && n.y < 0.6 && !has_coat;
    if (r.y > select(select(0.6, 0.78, iv_fl_hi || hyb_fl_hi), 0.72, ur_vert) || (n.y < 0.6 && !has_coat && !sky_sr_interior && (!SF_UNIFIED_REFLECT || (!sky_sr_glass && rough > 0.30)))) {
        return vec4<f32>(0.0);
    }
// sf:end
    let dims = sky_ao_z_dims();
    let range = length(world - skyu.eye.xyz);
// sf:UNIFIED_REFLECT+
    if (ur_vert && range > 110.0) {
        return vec4<f32>(0.0);
    }
// sf:end
    var step = SKY_CINE_SSR_STEP.x * max(range / 30.0, 1.0);
// sf:HYBRID_REFLECT-
    var t = 0.1;
// sf:HYBRID_REFLECT+
    let q_ign = sky_ssr_cine_uv(world);
    let jit_c = fract(sky_ign(q_ign.xy * skyu.res.xy) + f32(skyu.flags.y % 64u) * 0.618034);
    var t = 0.1 + step * 0.5 * jit_c;
// sf:end
    var t_prev = 0.0;
    var hit = -1.0;
    for (var i = 0; i < SKY_CINE_SSR_STEPS; i = i + 1) {
        let p = world + r * t;
        let q = sky_ssr_cine_uv(p);
        if (q.z < 0.0 || any(q.xy < vec2<f32>(0.0)) || any(q.xy > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(q.xy * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        if (z > 0.0 && zr > z + 0.03) {
            hit = t;
            break;
        }
        t_prev = t;
        t = t + step;
        step = step * SKY_CINE_SSR_STEP.y;
    }
    if (hit < 0.0) {
        return vec4<f32>(0.0);
    }
    var lo = t_prev;
    var hi = hit;
    for (var i = 0; i < 6; i = i + 1) {
        let mid = 0.5 * (lo + hi);
        let p = world + r * mid;
        let q = sky_ssr_cine_uv(p);
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(q.xy * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        if (z > 0.0 && zr > z) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let p = world + r * hi;
    let q = sky_ssr_cine_uv(p);
    // behind a thin thing (more than its thickness behind the depth there): no hit
    let z = textureLoad(lk_ao_z, clamp(vec2<i32>(q.xy * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
    let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
    let thick = 0.8 + 0.06 * z;
    let solid = 1.0 - smoothstep(thick, 2.0 * thick, zr - z);
    if (solid <= 0.0) {
        return vec4<f32>(0.0);
    }
    // the film's lobe along the frame's vertical (alpha, as a share of the frame's height)
    var along = mix(rough * rough, mix(SKY_CINE_STREAK_ALONG, SKY_CINE_PUDDLE_ALPHA, sky_streak_pud), sky_streak_w);
    if (iv_fl_hi) {
        // Satin-honed station granite & marble vertical anisotropic glossy lobe: blends 36 mm
        // overhead ceiling louvers into a smooth sheen while keeping vivid poster slides distinct.
        along = max(rough * rough * 1.55, 0.052);
    }
// sf:HYBRID_REFLECT+
    else if (hyb_dry_satin > 0.001) {
        // Global dry satin-stone/terrazzo/marble vertical anisotropic glossy lobe.
        along = mix(along, max(rough * rough * 1.55, 0.052), hyb_dry_satin);
    }
// sf:end
    let spread = along / max(skyu.cluster.z, 0.1);
    var c = vec3<f32>(0.0);
// sf:UNIFIED_REFLECT+
    if (ur_vert && rough < 0.12 && sky_streak_w < 0.05) {
        c = textureSampleLevel(sky_prev, lk_ao_samp, q.xy, 0.0).rgb;
    } else {
// sf:end
    var wsum = 0.0;
    for (var k = -3; k <= 3; k = k + 1) {
        let o = f32(k) / 3.0;
        let wk = exp(-1.5 * o * o);
        let uv = vec2<f32>(q.x, clamp(q.y + o * spread, 0.0, 1.0));
        c = c + textureSampleLevel(sky_prev, lk_ao_samp, uv, 0.0).rgb * wk;
        wsum = wsum + wk;
    }
    c = c / wsum;
// sf:UNIFIED_REFLECT+
    }
// sf:end
    let cap = SKY_CINE_SSR_CAP / max(look.key.w, 0.1);
    c = c * min(1.0, cap / max(lk_luma(c), 1e-4));
// sf:HYBRID_REFLECT-
    if (iv_fl_hi) {
// sf:HYBRID_REFLECT+
    if (iv_fl_hi || (hyb_fl_hi && sky_streak_w < 0.5)) {
// sf:end
        // Keep vivid posters & marble reflections 1:1 linear while softly rolling off >1.85x
        // overhead louver glare so bright ceiling sheen reads satin without overpowering slides.
        let knee = 1.85 / max(look.key.w, 0.1);
        let cl = lk_luma(c);
        if (cl > knee) {
            c = c * ((knee + 0.48 * (cl - knee) / (1.0 + (cl - knee) / knee)) / max(cl, 1e-4));
        }
    }
    let edge = smoothstep(0.0, 0.05, min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y)));
// sf:HYBRID_REFLECT-
    let r_fade = 1.0 - smoothstep(select(SKY_CINE_SSR_ROUGH.x, 0.36, iv_fl_hi || SF_PHOTOREAL), cine_r_max, rough);
// sf:HYBRID_REFLECT+
    let r_fade = 1.0 - smoothstep(select(SKY_CINE_SSR_ROUGH.x, 0.36, iv_fl_hi || hyb_fl_hi || SF_PHOTOREAL), cine_r_max, rough);
// sf:end
// sf:!UNIFIED_REFLECT&!HYBRID_REFLECT+
    let w = edge * solid * r_fade * (1.0 - smoothstep(select(0.4, 0.58, iv_fl_hi), select(0.6, 0.78, iv_fl_hi), r.y));
// sf:!UNIFIED_REFLECT&HYBRID_REFLECT+
    let w = edge * solid * r_fade * (1.0 - smoothstep(select(0.4, 0.58, iv_fl_hi || hyb_fl_hi), select(0.6, 0.78, iv_fl_hi || hyb_fl_hi), r.y));
// sf:UNIFIED_REFLECT&!HYBRID_REFLECT+
    let ry_fade = 1.0 - smoothstep(select(select(0.4, 0.58, iv_fl_hi), 0.52, ur_vert), select(select(0.6, 0.78, iv_fl_hi), 0.72, ur_vert), r.y);
    let dist_fade = select(1.0, 1.0 - smoothstep(55.0, 110.0, range), ur_vert);
    let w = edge * solid * r_fade * ry_fade * dist_fade;
// sf:UNIFIED_REFLECT&HYBRID_REFLECT+
    let ry_fade = 1.0 - smoothstep(select(select(0.4, 0.58, iv_fl_hi || hyb_fl_hi), 0.52, ur_vert), select(select(0.6, 0.78, iv_fl_hi || hyb_fl_hi), 0.72, ur_vert), r.y);
    let dist_fade = select(1.0, 1.0 - smoothstep(55.0, 110.0, range), ur_vert);
    let w = edge * solid * r_fade * ry_fade * dist_fade;
// sf:end
    return vec4<f32>(c, w);
}

// ---- (`--wet-surfaces`, the reflect track; sky.rs `SkyOptions::wet_surfaces`,
// `SKY_WET_SURFACES_BIT`; compiled out without SF_WET_SURFACES, and into the
// street's pipelines (the full shadow variant: the city, agents, wires, CC0)
// only) ----
// Every exposed surface takes the rain (Lagarde 2012, "Water drop 2a/2b";
// Lekner & Dorf 1988 for the darkening):
// * porosity: how much a surface darkens follows how porous it is, read from
//   its dry roughness (Lagarde: porosity = (roughness - 0.5) / 0.4, here from
//   0.45 over 0.45): open asphalt, concrete and render about halve, painted
//   metal and glazed faces keep their colour; the film fills the relief and
//   smooths every one;
// * puddles: water stands where the ground's hollow field (domain-warped
//   value-noise settlement hollows of about 4, 1.6 and 0.55 m, plus the
//   gutter's fall) passes the weather's water level (the puddle fill
//   `skyu.wet.y`, calibrated on the field's distribution: 3 % of an open
//   carriageway at fill 0.1, 11 % at 0.45, 16 % at 0.6, 30 % at 1; most of
//   the gutter pan). The shore is sharp (anti-aliased by the pixel's
//   footprint); a damp halo of saturated ground rings it; inside, still water:
//   roughness 0.05, the geometric normal, wind wavelets, rain rings;
// * the environment: a film or a puddle reflects its environment whole (the
//   rig's environment class, 0.66 for asphalt and 0.40 for walks, is a dry
//   surface's, look_light `sky_w2_env`);
// * walls: the rain's runs, vertical streaks of wet render below the edge of
//   the rain, a third as wet between them; soffits stay dry.
const SKY_WET_SURFACES: u32 = 8388608u;
const SKY_W2_FULL: bool = SF_WET_SURFACES && LK_SHADOW_CASCADES && LK_SHADOW_FAR;
/// The water level over the hollow field: thr(fill) = x - y fill^z.
const SKY_W2_LEVEL: vec3<f32> = vec3<f32>(0.795, 0.225, 0.7);
/// The gutter's fall in hollow units (x `sky_drain`), the walk's and open
/// ground's share of the carriageway's fill (better drained).
const SKY_W2_GUTTER: f32 = 0.22;
const SKY_W2_WALK_FILL: f32 = 0.5;
/// The damp halo's width in hollow units (capillary soak ring around every
/// puddle), and the further darkening of its soaked ground (saturated, no film:
/// Lekner & Dorf's full darkening past the wet film's).
const SKY_W2_HALO: f32 = 0.14;
const SKY_W2_HALO_DARKEN: f32 = 0.64;
/// The aggregate's relief in the hollow field (its 12 and 5 cm octaves'
/// weight): a shore's lobes and fingers.
const SKY_W2_GRIT: f32 = 0.085;
/// Still water: its mirror roughness (`0.022` calm .. `~0.04` gusty via
/// `sky_w2_lobe`), the darkening of the ground under it, the wind wavelets'
/// slope (at 1 m/s) and scale (m).
const SKY_W2_WATER_ROUGH: f32 = 0.022;
const SKY_W2_UNDER_WATER: f32 = 0.68;
const SKY_W2_WAVELET: vec2<f32> = vec2<f32>(0.011, 0.15);
/// Porosity from the dry roughness: (rough - x) / y.
const SKY_W2_POROSITY: vec2<f32> = vec2<f32>(0.45, 0.45);
/// Open ground and roofs (not the street): the darkening of a fully porous
/// one, the film's roughness.
const SKY_W2_GROUND: vec2<f32> = vec2<f32>(0.5, 0.24);
/// Walls: the runs' share of the wetness between them and in them, the
/// darkening of a porous wall fully wet, the film's roughness, the runs' width
/// and length scales (1/m).
const SKY_W2_WALL: vec4<f32> = vec4<f32>(0.3, 0.9, 0.62, 0.4);
const SKY_W2_RUNS: vec2<f32> = vec2<f32>(2.9, 0.16);
/// A puddle's surface is not a mirror. The wind's capillary wavelets finer
/// than the drawn ones tilt it: their mean square slope a m/s of wind, a
/// puddle's fetch of a metre or two taking a fortieth of the open sea's
/// (Cox & Munk 1954: 0.003 + 0.00512 W), capped at `x` m/s; the GGX alpha is
/// its root. The wind is the weather's, at 10 m; a puddle lies in the
/// street canyon's lowest centimetres, where the mean wind is a tenth to a
/// third of it (urban canopy measurements): `SKY_W2_CANYON_WIND` of it.
const SKY_W2_WAVELET_MSS: vec2<f32> = vec2<f32>(6.0, 2.2e-6);
const SKY_W2_CANYON_WIND: f32 = 0.2;
/// Rain rings (Lagarde 2012; drop counts from Marshall-Palmer): about 66 drops
/// of ~2 mm a square metre a second for each mm/h, each ring living ~0.4 s,
/// its packet (two crests, ~4 cm wide) covering ~0.005 m2 on average, so
/// the share of the water under rings is 1 - exp(-x rate); under them the
/// water's slopes make a second lobe of alpha `y`: the drawn packet's
/// (`SKY_W2_RING`: peak 0.16, falling as (1 - age)^2 and with radius over
/// 3 cm, a sine across it) has a root mean square slope of about 0.04 over
/// its life and area.
const SKY_W2_RING_LOBE: vec2<f32> = vec2<f32>(0.15, 0.04);
/// A ring drawn where the pixel can hold it: its wavelength (m), the speed
/// of its front (m/s), its life (s), its peak slope; the cells drops land in (m).
const SKY_W2_RING: vec4<f32> = vec4<f32>(0.024, 0.22, 0.42, 0.055);
const SKY_W2_RING_CELL: f32 = 0.42;

/// (`--wet-surfaces`) the share of the shaded surface that is water (the film
/// and puddles): look_light reads its environment whole there (`sky_w2_env`).
var<private> sky_w2_water: f32;
/// (`--wet-surfaces`) a puddle's lobe (set with the puddle; 0 elsewhere):
/// the still water's alpha with the wind's wavelets, and the share of the
/// water under rain rings (the second lobe's weight).
var<private> sky_w2_pud_alpha: f32;
var<private> sky_w2_ring: f32;

fn sky_w2_on() -> bool {
    return SKY_W2_FULL && sky_on(skyu.flags.x, SKY_WET_SURFACES);
}

/// (look_light) The environment's intensity at the surface: a dry surface's
/// class (`e`), the rig's whole environment on its water.
fn sky_w2_env(e: f32) -> f32 {
    if (!sky_w2_on()) {
        return e;
    }
    return mix(e, look.ambient.w, sky_w2_water);
}

/// The pixel's footprint on a surface at `world` (m, along the view's grazing stretch).
fn sky_w2_footprint(world: vec3<f32>, n: vec3<f32>) -> f32 {
    return sky_ground_footprint(world, n);
}

/// The ground's hollow field at a horizontal point (0 a crest .. 1 the deepest
/// hollow; mean 0.5, sd 0.133 without the gutter), the finest octave faded to
/// its mean where the pixel's footprint `fp` (m) cannot hold it.
fn sky_w2_hollow(p: vec2<f32>, kerb: f32, fp: f32) -> f32 {
    let warp = vec2<f32>(st_noise(p * 0.19 + 3.7), st_noise(p * 0.19 + 19.1)) - 0.5;
    let q = p + warp * 3.0;
    let fine = mix(st_noise(q * 1.8 + 23.1), 0.5, smoothstep(0.08, 0.3, fp));
    // the aggregate's own relief (about 12 and 5 cm), which breaks a shore
    // into lobes and fingers instead of a smooth ellipse
    let grit = mix(0.6 * st_noise(q * 8.3 + 5.1) + 0.4 * st_noise(q * 19.7 + 2.3), 0.5, smoothstep(0.02, 0.08, fp));
    return 0.5 * st_noise(q * 0.26 + 41.3) + 0.32 * st_noise(q * 0.63 + 7.9) + 0.18 * fine + SKY_W2_GRIT * (grit - 0.5) + SKY_W2_GUTTER * sky_drain(kerb);
}

/// The puddle (x, 0..1) and its damp halo (y, 0..1, none inside the water) at a
/// flat point: `fill` the water level's fill, `fp` the pixel's footprint.
fn sky_w2_puddle(p: vec2<f32>, kerb: f32, fill: f32, fp: f32) -> vec3<f32> {
    if (fill <= 0.0) {
        return vec3<f32>(0.0);
    }
    let depth = sky_w2_hollow(p, kerb, fp) - (SKY_W2_LEVEL.x - SKY_W2_LEVEL.y * pow(fill, SKY_W2_LEVEL.z));
    // the shore: soft capillary meniscus widened to the pixel footprint
    var shore = select(max(0.018, 0.62 * fp), 0.085 + 0.95 * fp, SF_WET_OPTICS);
    if (SF_STANDING_WATER) {
        shore = 0.012 + 0.6 * fp; // the pond's edge as the eye sees it: sharp
    }
    let pud = smoothstep(-0.5 * shore, 0.5 * shore, depth);
    let halo = smoothstep(-SKY_W2_HALO, 0.0, depth) * (1.0 - pud) * clamp(fill * 2.5, 0.0, 1.0);
    return vec3f(pud, select(halo, 0.0, SF_WET_OPTICS), depth * SP_POND_DRAIN_M);
}

/// Rain rings wrapper on tangent plane (`p`, `fp`), delegating to the multi-scale
/// anti-aliased ring spectrum (`sky_rain_rings_multi`).
fn sky_w2_rings(p: vec2<f32>, fp: f32) -> vec2<f32> {
    return sky_rain_rings_multi(vec3<f32>(p.x, skyu.eye.y - 1.65, p.y), vec3<f32>(0.0, 1.0, 0.0), fp).xy;
}

/// A puddle's lobe (sets `sky_w2_pud_alpha`, `sky_w2_ring`; returns its
/// roughness): the still water's alpha widened by the wind's unresolved
/// wavelets (their mean square slope adds to alpha squared), and in rain the
/// share of the water under rings, which reflects through a second, rough lobe
/// only where the pixel's footprint `fp` is too coarse to draw the multi-scale
/// rings (`sky_rain_rings_multi`).
fn sky_w2_lobe(fp: f32) -> f32 {
    let ws = min(length(skyu.wind.xy), SKY_W2_WAVELET_MSS.x);
    let a0 = SKY_W2_WATER_ROUGH * SKY_W2_WATER_ROUGH;
    let a = sqrt(a0 * a0 + SKY_W2_WAVELET_MSS.y * ws * SKY_W2_CANYON_WIND);
    sky_w2_pud_alpha = a;
    let drawn = 1.0 - smoothstep(0.28 * 0.155, 0.95 * 0.155, fp);
    sky_w2_ring = select(0.0, (1.0 - exp(-SKY_W2_RING_LOBE.x * skyu.wet.z)) * (1.0 - drawn), skyu.wet.z > 0.0);
    return sqrt(a);
}

/// Still water's gravity-leveled normal (xyz) and transient raindrop splash crown (w):
/// levels standing water horizontally under gravity (`sky_level_puddle_normal`) so street
/// quad diagonals never slice reflections in half, adds wind capillary wavelets, the
/// multi-scale anti-aliased raindrop ring spectrum, and live `LiquidGpu` wakes.
fn sky_w2_water_normal_fx(world: vec3<f32>, n_geom: vec3<f32>, fp: f32, gain: f32) -> vec4<f32> {
    let p = world.xz;
    var n = sky_level_puddle_normal(n_geom);
    if (gain <= 0.0) { return vec4f(n, 0.0); }
    let wind = skyu.wind.xy;
    let ws = length(wind);
    let fade = 1.0 - smoothstep(0.02, 0.12, fp);
    if (fade > 0.0) {
        let q = p / SKY_W2_WAVELET.y + wind * (skyu.wet.w * 0.35);
        let h0 = st_noise(q);
        let hx = st_noise(q + vec2<f32>(0.35, 0.0));
        let hz = st_noise(q + vec2<f32>(0.0, 0.35));
        let amp = SKY_W2_WAVELET.x * (0.4 + 0.6 * min(ws, 4.0)) * fade / 0.35;
        n = normalize(n + vec3<f32>(hx - h0, 0.0, hz - h0) * amp);
    }
    let rf = sky_rain_rings_multi(world, n_geom, fp);
    let impact = vec3<f32>(rf.x, 0.0, rf.y);
    var out_n = select(normalize(n + impact), n, SF_WET_OPTICS);
    if (lq_active()) {
        let lq_w = lq_window_w(p);
        if (lq_w > 0.01) {
            let g = clamp(lq_grad_h(p) * (0.65 * lq_w), vec2<f32>(-0.12), vec2<f32>(0.12));
            out_n = normalize(out_n + vec3<f32>(-g.x, 0.0, -g.y));
        }
    }
    if (SF_CLEAN_PUDDLES) {
        // Unresolved wave slopes belong in the roughness lobe.
        out_n = normalize(mix(out_n, sky_level_puddle_normal(n_geom), 1.0 - fade));
    }
    // The impact spectrum already filters each wavelength along the view.
    if (SF_WET_OPTICS) { out_n = normalize(out_n + impact); }
    if (SF_STANDING_WATER) {
        out_n = normalize(mix(sky_level_puddle_normal(n_geom), out_n, gain));
    }
    return vec4<f32>(out_n, rf.z * gain);
}

/// Still water's normal (backwards-compatible wrapper around `sky_w2_water_normal_fx`).
fn sky_w2_water_normal(p: vec2<f32>, n_geom: vec3<f32>, fp: f32) -> vec3<f32> {
    return sky_w2_water_normal_fx(vec3<f32>(p.x, skyu.eye.y - 1.65, p.y), n_geom, fp, 1.0).xyz;
}

/// The street surface wet (`sky_wet_street` with the switch on).
fn sky_w2_street(s: ptr<function, Surface>, world: vec3<f32>, n_geom: vec3<f32>, kerb: f32, asphalt: bool) {
    var w = skyu.wet.x;
    let k = select(-1.0, kerb, asphalt);
    if (sky_on(skyu.flags.x, SKY_DAMP)) {
        w = w * sky_damp_left(world.xz, k); // (`--weather damp`) drying patches
    }
    var darken = select(0.66, 0.58, asphalt);
    var wet_rough = select(0.32, 0.24, asphalt);
    let cine = SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC);
    if (cine) {
        darken = select(SKY_CINE_WET_DARKEN.y, SKY_CINE_WET_DARKEN.x, asphalt);
        wet_rough = select(SKY_CINE_WET_ROUGH.y, SKY_CINE_WET_ROUGH.x, asphalt);
    }
    let fp = sky_w2_footprint(world, n_geom);
    var ph = vec3f(0.0);
    // (`--wet-relief`) where the street pass measured its relief's water: the ponds it holds
    let relief = sky_wr_on();
    let held = relief && (SF_STREET_PBR || SF_STREETSCAPE_LOOK || SF_STRUCTURE_WEATHER) && sp_pond_water > -1.0;
    if (n_geom.y > 0.95) {
        if (held) {
            ph = sky_wr_pond(world.xz, fp);
        } else {
            ph = sky_w2_puddle(world.xz, k, skyu.wet.y * select(SKY_W2_WALK_FILL, 1.0, asphalt), fp);
        }
        if (SF_GAME_CINEMATIC) {
            // Steep hills (> ~5-10% grade) drain rather than pooling flat mirror lakes;
            // keep standing puddles strictly on flat/gently crowned streets while hills
            // form darkened, glistening downhill runoff films.
            let slope_flat = smoothstep(0.985, 0.9965, n_geom.y);
            ph = ph * slope_flat;
        }
    }
    let gain = sky_pool_gain(ph.z);
    let pud = ph.x * (1.0 - sky_inlet.x * (1.0 - gain));
    // (`--photoreal`) Porous asphalt/concrete capillary darkening and micro-sheen saturate rapidly
    // once steady drizzle wets the pavement (w ~ 0.40..0.47), well before deep puddles pool.
    let w_sat = select(w, clamp(smoothstep(0.04, 0.42, w), w, 1.0), SF_PHOTOREAL);
    // the halo is saturated ground: as wet as the film can be
    let soak = select(max(w_sat, ph.y), max(w_sat, pud), SF_PUDDLE_SHORE);
    if (cine && n_geom.y > 0.7) {
        // Attenuate streaks on tilted concrete curb-ramp flares & beveled edges so they never
        // fire glowing white triangle seam lines along nighttime sidewalks.
        let walk_flat = select(smoothstep(0.92, 0.992, n_geom.y), 1.0, asphalt);
        sky_streak_w = select(max(soak, pud), max(soak * select(0.45, 0.92, SF_PHOTOREAL), pud), relief && !asphalt) * walk_flat;
        sky_streak_pud = pud * walk_flat;
    }
    // (`--standing-water`) Between the hollows a soaked road still carries a
    // thin film that mirrors in patches: the water fills the asphalt's voids
    // and the stone tops stand out of it. `road_share` is the mirroring part.
    var road_share = 0.0;
    // Concrete is closer grained and drains better: a thinner, duller film.
    if (SF_STANDING_WATER && n_geom.y > 0.95 && skyu.more.z > 0.0) {
        let patch_n = st_noise(world.xz * 0.45 + vec2<f32>(3.1, 7.7)) * 0.65 + st_noise(world.xz * 2.3) * 0.35;
        road_share = skyu.more.z * soak * (1.0 - pud) * smoothstep(0.2, 0.75, patch_n) * select(0.7, 1.0, asphalt);
        sky_streak_pud = max(sky_streak_pud, select(0.35, 0.6, asphalt) * road_share);
    }
    sky_w2_water = max(soak, pud);
    if (held) {
        // (`--wet-relief`) Lekner & Dorf: the film and the ground under a pond alike
        (*s).albedo = (*s).albedo * mix(vec3<f32>(1.0), sky_wr_darken((*s).albedo), max(soak, pud));
        if (SF_PHOTOREAL) {
            (*s).albedo = (*s).albedo * mix(1.0, 0.78, ph.y) * mix(1.0, 0.84, pud);
        }
    } else {
        let dk = select(darken, darken * 0.68, SF_PHOTOREAL);
        let uw = select(SKY_W2_UNDER_WATER, SKY_W2_UNDER_WATER * 0.86, SF_PHOTOREAL);
        let hd = select(SKY_W2_HALO_DARKEN, SKY_W2_HALO_DARKEN * 0.82, SF_PHOTOREAL);
        (*s).albedo = (*s).albedo * mix(1.0, dk, soak) * mix(1.0, uw, pud) * mix(1.0, hd, ph.y);
    }
    let v = normalize(skyu.eye.xyz - world);
    let graze = smoothstep(0.28, 0.04, abs(dot(n_geom, v))) * select(0.0, 1.0, n_geom.y > 0.95);
    var film = mix(wet_rough, select(select(0.16, 0.06, asphalt), select(0.18, 0.088, asphalt), SF_PHOTOREAL), graze * select(0.68, 0.92, asphalt));
    if (relief && select(!held, !asphalt, SF_PHOTOREAL)) {
        sky_wr_iso = 1.0; // (`--wet-relief`) a walk's film is isotropic for the trace
    }
    if (held || (relief && !asphalt)) {
        // (`--wet-relief`) the film's roughness follows the substrate's physical regime
        // at every angle: bitumen tar snakes (0.10-0.14), polished wheel ruts (0.13-0.18),
        // coarse damp unworn aggregate/shoulders (0.30-0.44), and damp sidewalks (0.38-0.55),
        // keeping mirror puddles (0.02-0.04) visually distinct from wet film.
        film = wet_rough * sky_wr_film_k((*s).rough, asphalt);
        if (SF_PHOTOREAL) {
            // (`--photoreal`) Keep grazing collapse modest so damp broom concrete & coarse wet
            // aggregate retain real micro-facet grain instead of turning into uniform smooth lacquer.
            film = mix(film, min(film, select(0.28, 0.19, asphalt)), graze * select(0.28, 0.36, asphalt));
        }
    }
    if (SF_GAME_CINEMATIC && n_geom.y > 0.7 && n_geom.y < 0.9965) {
        // Sloped hillside wet concrete/asphalt runoff: glistening porous sheen with natural
        // downhill rivulet roughness breakup instead of uniform white mirror wash.
        let hill_k = 1.0 - smoothstep(0.985, 0.9965, n_geom.y);
        let slope_xz = normalize(vec2<f32>(n_geom.x, n_geom.z) + vec2<f32>(1e-5, 0.0));
        let perp_xz = vec2<f32>(-slope_xz.y, slope_xz.x);
        let riv = st_noise(vec2<f32>(dot(world.xz, perp_xz) * 3.2, dot(world.xz, slope_xz) * 0.55 + 4.1));
        let riv_k = smoothstep(0.32, 0.78, riv);
        film = mix(film, mix(0.32, 0.16, riv_k), hill_k * 0.85);
        (*s).albedo = (*s).albedo * mix(1.0, mix(0.82, 0.68, riv_k), hill_k * soak);
    }
    var soak_r = pow(clamp(soak, 0.0, 1.0), select(0.78, 0.62, SF_PHOTOREAL));
    if (skyu.more2.x < -1.5) {
        // (`--true-wet-streaks`) only where the water stands over the texture does
        // the road mirror the traced scene: that share of it, in patches (their
        // mean share once a pixel is as wide as a patch), the rest as dry
        let share = sky_film_cover(soak);
        let patch_t = st_noise(world.xz * 0.45 + vec2<f32>(3.1, 7.7)) * 0.65 + st_noise(world.xz * 2.3) * 0.35;
        let at = SKY_MIRROR_AT.x - SKY_MIRROR_AT.y * share;
        let patched = smoothstep(at - 0.05, at + 0.05, patch_t);
        soak_r = mix(patched, share, smoothstep(0.2, 0.8, fp));
        road_share = road_share * share;
        sky_streak_pud = max(pud * select(0.0, 1.0, n_geom.y > 0.92), select(0.35, 0.6, asphalt) * road_share);
        sky_w2_water = max(soak_r * soak, pud);
    }
    (*s).rough = mix(mix((*s).rough, film, soak_r), min(film, max(SKY_W2_WATER_ROUGH * 4.5, 0.095)), ph.y * 0.65);
    if (SF_PHOTOREAL) {
        (*s).rough = max((*s).rough, 0.088);
    }
    // Separate world-continuous bump detail from raw per-triangle `n_geom`, then level flat/gently
    // crowned wet streets & gravity-leveled puddles toward `(0, 1, 0)` so street quad diagonals
    // never slice nighttime headlights or daytime puddle reflections cleanly in half.
    let detail_n = (*s).n - n_geom;
    let flat_film = smoothstep(0.955, 0.992, n_geom.y);
    let film_up = select(0.45, 0.95, asphalt || SF_STANDING_WATER) * flat_film * soak;
    let film_base = normalize(mix(n_geom, vec3<f32>(0.0, 1.0, 0.0), film_up));
    let flat_k = select(select(0.70, 0.75, asphalt), select(0.18, 0.22, asphalt), SF_PHOTOREAL);
    var n = normalize(film_base + detail_n * (1.0 - clamp(soak * flat_k, 0.0, 1.0)));
    // (`--standing-water`) soaked paving sends back about half what it did dry
    // (with the darkening above), and a pond's bed all but disappears
    if (SF_STANDING_WATER) {
        (*s).albedo *= mix(1.0, 0.75, soak) * mix(1.0, 0.6, pud);
    }
    // (`road_share`) the film's patches polish the surface toward water's
    if (road_share > 0.0) {
        (*s).rough = mix((*s).rough, min((*s).rough, select(0.2, 0.1, asphalt)), road_share);
        if (!asphalt) {
            (*s).albedo *= 1.0 - 0.18 * road_share; // wet concrete darkens
        }
    }
    var w2_spark = 0.0;
    if (pud > 0.01) {
        let pud_r = select(sky_w2_lobe(fp), max(sky_w2_lobe(fp), 0.068), SF_PHOTOREAL);
        if (SF_PUDDLE_SHORE) {
            // Interpolate squared roughness across partially covered pixels.
            let film_r = (*s).rough;
            (*s).rough = sqrt(mix(film_r * film_r, pud_r * pud_r, pud));
        } else {
            (*s).rough = mix((*s).rough, pud_r, pud);
        }
        if (SF_STANDING_WATER) {
            // still water over the hollow: a mirror, whatever lies under it
            (*s).rough = mix((*s).rough, 0.035, smoothstep(0.5, 0.95, pud));
        }
        let wn_fx = sky_w2_water_normal_fx(world, n_geom, fp, gain);
        let cover = smoothstep(0.0, 1.0, pud);
        // Keep partial asphalt texture and the rain wave train continuous at the shore.
        if (SF_STANDING_WATER) {
            n = normalize(mix(n, wn_fx.xyz, cover));
        } else if (SF_WET_OPTICS) {
            let ripple = wn_fx.xyz - sky_level_puddle_normal(n_geom);
            n = normalize(mix(n, wn_fx.xyz, pud) + ripple * (0.24 * soak * (1.0 - pud)));
        } else {
            n = normalize(mix(n, wn_fx.xyz, cover));
        }
        w2_spark = wn_fx.w * select(pud, mix(0.35 * soak, 1.0, pud), SF_WET_OPTICS && !SF_STANDING_WATER);
    } else if ((!SF_STANDING_WATER || SF_LIT_RAIN) && soak > 0.25 && n_geom.y > 0.95 && skyu.wet.z > 0.5) {
        // Subtle rain impact dimples & splash glints on soaked asphalt film in steady/heavy rain.
        let film_fx = sky_rain_rings_multi(world, n_geom, fp);
        n = normalize(n + vec3<f32>(film_fx.x, 0.0, film_fx.y) * (0.24 * soak));
        w2_spark = film_fx.z * 0.35 * soak;
    }
    (*s).n = n;
// sf:WEATHER_FX_FLOOR+
    sky_rain_spark = max(sky_rain_spark, w2_spark);
// sf:end
}

/// Any other surface wet (`sky_wet_generic` with the switch on): open ground
/// and roofs as a porous walk with their own puddles, walls in the rain's runs,
/// soffits dry. Dynamic props and bodies (`!allow_puddle`) take soft dampness
/// without standing mirror puddles or building wall runs.
fn sky_w2_generic(s: ptr<function, Surface>, ng: vec3<f32>, world: vec3<f32>, allow_puddle: bool) {
    var w = skyu.wet.x;
    let porosity = clamp(((*s).rough - SKY_W2_POROSITY.x) / SKY_W2_POROSITY.y, 0.0, 1.0) * (1.0 - (*s).metal);
    if (!allow_puddle) {
        let wt = w * (0.28 + 0.52 * smoothstep(0.45, 0.9, ng.y));
        (*s).albedo = (*s).albedo * mix(1.0, mix(1.0, 0.72, porosity), wt);
        (*s).rough = mix((*s).rough, min((*s).rough, 0.42), wt);
        sky_w2_water = wt * 0.35;
        return;
    }
    let up = smoothstep(0.55, 0.9, ng.y);
    if (up > 0.0) {
        if (SF_PHOTOREAL && (*s).metal < 0.05 && (*s).albedo.g > max((*s).albedo.r, (*s).albedo.b) * 1.18) {
            // Keep rain-wetted upward-facing foliage & turf (e.g. Embarcadero palms, card5 Pin 9)
            // waxy-satin instead of pouring a 0.16-roughness standing sky-mirror puddle across leaves.
            let fw_wet = w * up;
            (*s).rough = max(mix((*s).rough, min((*s).rough, 0.56), fw_wet), 0.50);
            sky_w2_water = fw_wet * 0.12;
            return;
        }
        if (sky_on(skyu.flags.x, SKY_DAMP)) {
            w = w * sky_damp_left(world.xz, -1.0);
        }
        let fp = sky_w2_footprint(world, ng);
// sf:PHOTOREAL_CITY+
        if (ng.y > 0.85 && (*s).metal < 0.25) {
            // Keep wet horizontal landmark plazas, aprons, and terraces as broom/stone micro-grain
            // (`0.40..0.58`) with softly feathered patchy puddles (`0.14..0.24`) — NEVER flat mirror sheets.
            let wet_g = smoothstep(0.08, 0.45, w) * up;
            let micro_g = st_noise(world.xz * 14.5 + vec2<f32>(3.7, 9.1));
            let stain_g = st_noise(world.xz / 3.4 + vec2<f32>(6.1, 2.3));
            let basin_g = st_noise(world.xz / 6.8 + vec2<f32>(2.7, 5.1)) * 0.54
                + st_noise(world.xz / 2.2 + vec2<f32>(8.3, 1.9)) * 0.34
                + (micro_g - 0.5) * 0.12;
            let pud_g = smoothstep(0.45, 0.86, basin_g);
            let halo_g = smoothstep(0.34, 0.68, basin_g) * (1.0 - pud_g * 0.65);
            let damp_r = mix(0.40, 0.58, 0.55 * micro_g + 0.45 * stain_g);
            let pud_r = mix(0.24, 0.14, smoothstep(0.58, 0.90, basin_g));
            let target_r = mix(mix(damp_r, 0.30, halo_g * 0.42), pud_r, pud_g);
            let dk_g = mix(0.52, 0.38, pud_g) * (0.90 + 0.18 * stain_g);
            (*s).albedo = (*s).albedo * mix(1.0, mix(1.0, dk_g, porosity), wet_g);
            (*s).rough = max(mix((*s).rough, min((*s).rough, target_r), wet_g * 0.88), 0.12);
            let keep_g = 1.0 - smoothstep(0.02, 0.14, fp);
            if (keep_g > 0.01 && pud_g < 0.88) {
                let gx_g = st_noise(world.xz * 22.0 + vec2<f32>(0.22, 0.0)) - st_noise(world.xz * 22.0);
                let gz_g = st_noise(world.xz * 22.0 + vec2<f32>(0.0, 0.22)) - st_noise(world.xz * 22.0);
                (*s).n = normalize((*s).n + vec3<f32>(gx_g, 0.0, gz_g) * (0.20 * keep_g * (1.0 - pud_g * 0.82)));
            }
            let n_lvl_g = sky_level_puddle_normal(ng);
            var n_g = normalize(mix((*s).n, n_lvl_g, clamp(0.56 * pud_g * wet_g + 0.16 * wet_g, 0.0, 0.72)));
            let pud_eff_g = pud_g * wet_g * sky_pool_gain((basin_g - 0.45) * SP_POND_DRAIN_M);
            var g_spark = 0.0;
            if (pud_eff_g > 0.02) {
                let rf_g = sky_rain_rings_multi(world, ng, fp);
                n_g = normalize(n_g + vec3<f32>(rf_g.x, 0.0, rf_g.y) * pud_eff_g);
                g_spark = rf_g.z * pud_eff_g;
                if (lq_active()) {
                    let lq_w = lq_window_w(world.xz);
                    if (lq_w > 0.01) {
                        let g_lq = clamp(lq_grad_h(world.xz) * (2.6 * pud_eff_g * lq_w), vec2<f32>(-0.45), vec2<f32>(0.45));
                        n_g = normalize(n_g + vec3<f32>(-g_lq.x, 0.0, -g_lq.y));
                    }
                }
            }
            (*s).n = n_g;
// sf:PHOTOREAL_CITY&WEATHER_FX_FLOOR+
            sky_rain_spark = max(sky_rain_spark, g_spark);
// sf:PHOTOREAL_CITY+
            sky_w2_water = mix(0.22, 0.86, pud_g) * wet_g;
            if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
                let flat_p = smoothstep(0.92, 0.992, ng.y);
                sky_streak_w = mix(0.18, 0.78, pud_g) * wet_g * flat_p;
                sky_streak_pud = pud_g * 0.52 * wet_g * flat_p;
            }
            return;
        }
// sf:end
        var ph = vec3f(0.0);
        if (ng.y > 0.95) {
            ph = sky_w2_puddle(world.xz, -1.0, skyu.wet.y * SKY_W2_WALK_FILL, fp);
        }
        let soak = max(w * up, ph.y);
        let pud = ph.x;
        if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC) && ng.y > 0.7) {
            let flat_g = smoothstep(0.92, 0.992, ng.y);
            sky_streak_w = max(soak, pud) * flat_g;
            sky_streak_pud = pud * flat_g;
        }
        sky_w2_water = max(soak, pud);
        let gr_dk = select(SKY_W2_GROUND.x, 0.38, SF_PHOTOREAL);
        let gr_rg = select(SKY_W2_GROUND.y, 0.16, SF_PHOTOREAL);
        (*s).albedo = (*s).albedo * mix(1.0, mix(1.0, gr_dk, porosity), soak) * mix(1.0, SKY_W2_UNDER_WATER, pud) * mix(1.0, SKY_W2_HALO_DARKEN, ph.y);
        (*s).rough = mix((*s).rough, min((*s).rough, gr_rg), soak);
        if (SF_PHOTOREAL) {
            (*s).rough = max((*s).rough, 0.085);
        }
        let detail_g = (*s).n - ng;
        let flat_deck = smoothstep(0.984, 0.998, ng.y);
        let base_ng = normalize(mix(ng, vec3<f32>(0.0, 1.0, 0.0), flat_deck * soak * 0.65));
        var n = normalize(base_ng + detail_g * (1.0 - clamp(soak * 0.7, 0.0, 1.0)));
        var gen_spark = 0.0;
        if (pud > 0.01) {
            let pud_r = select(sky_w2_lobe(fp), max(sky_w2_lobe(fp), 0.068), SF_PHOTOREAL);
            (*s).rough = mix((*s).rough, pud_r, pud);
            let wn_fx = sky_w2_water_normal_fx(world, ng, fp, sky_pool_gain(ph.z));
            n = normalize(mix(n, wn_fx.xyz, smoothstep(0.0, 1.0, pud)));
            gen_spark = wn_fx.w * pud;
        } else if (!SF_STANDING_WATER && soak > 0.25 && ng.y > 0.95) {
            // Wet plazas, sidewalks, and bridge decks also respond to rain drops and `LiquidGpu` wakes.
            if (skyu.wet.z > 0.5) {
                let rf_g = sky_rain_rings_multi(world, ng, fp);
                n = normalize(n + vec3<f32>(rf_g.x, 0.0, rf_g.y) * (0.28 * soak));
                gen_spark = rf_g.z * 0.35 * soak;
            }
            if (lq_active()) {
                let lq_w = lq_window_w(world.xz);
                if (lq_w > 0.01) {
                    let g_lq = clamp(lq_grad_h(world.xz) * (1.8 * soak * lq_w), vec2<f32>(-0.36), vec2<f32>(0.36));
                    n = normalize(n + vec3<f32>(-g_lq.x, 0.0, -g_lq.y));
                }
            }
        }
        (*s).n = n;
// sf:WEATHER_FX_FLOOR+
        sky_rain_spark = max(sky_rain_spark, gen_spark);
// sf:end
        return;
    }
    if (ng.y < -0.3) {
        return; // a soffit: the rain does not reach it
    }
    // a wall: the rain's runs down it
    let t = normalize(vec2<f32>(-ng.z, ng.x) + vec2<f32>(1e-5, 0.0));
    let u_wall = dot(world.xz, t);
    let run_broad = st_noise(vec2<f32>(u_wall * SKY_W2_RUNS.x, world.y * SKY_W2_RUNS.y + 5.3));
    let run_fine = st_noise(vec2<f32>(u_wall * 6.4 + 2.1, world.y * 0.28 + 1.7));
    let drip_streak = smoothstep(0.46, 0.82, 0.68 * run_broad + 0.32 * run_fine);
    // (an hour after the rain, `--weather damp`, the walls have half dried)
    let w_wall = select(w, clamp(smoothstep(0.05, 0.46, w), w, 1.0), SF_PHOTOREAL);
    let ww = w_wall * mix(SKY_W2_WALL.x, SKY_W2_WALL.y, drip_streak) * select(1.0, 0.5, sky_on(skyu.flags.x, SKY_DAMP));
    let wl_dk = select(SKY_W2_WALL.z, 0.28, SF_PHOTOREAL);
    // Calibrated damp concrete/masonry wall roughness: subtle vertical rain-drip sheen (`>= 0.36` in
    // streaks, `0.56..0.72` on damp porous wall faces) while relaxing normal micro-grit so grazing
    // night streetlights never explode into high-contrast gravel sparkles.
    let wl_rg_base = select(max(SKY_W2_WALL.w, 0.46), 0.38, SF_PHOTOREAL);
    let wl_rg = mix(max(wl_rg_base + 0.14, 0.60), wl_rg_base, drip_streak);
    (*s).albedo = (*s).albedo * mix(1.0, mix(1.0, wl_dk, porosity), ww);
    if (SF_PHOTOREAL && ww > 0.02) {
        // Rain-splash capillary darkening along masonry plinths & lower ashlar (card5 Pins 7 & 8)
        let splash_n = st_noise(vec2<f32>(u_wall * 1.8, world.y * 2.4 + 3.7));
        let wall_grit = 0.90 + 0.16 * st_noise(vec2<f32>(u_wall * 6.5, world.y * 6.5));
        (*s).albedo = (*s).albedo * mix(1.0, (0.80 + 0.20 * splash_n) * wall_grit, clamp(w_wall * 0.55, 0.0, 0.55));
    }
    let wall_r_floor = select(0.32, 0.56, porosity > 0.35 && (*s).metal < 0.20 && drip_streak < 0.45);
    (*s).rough = max(mix((*s).rough, min((*s).rough, wl_rg), ww), min((*s).rough, wall_r_floor));
    if (porosity > 0.30 && (*s).metal < 0.20 && ww > 0.02) {
        // Rain film partially fills porous concrete/masonry micro-pits, calming grazing specular noise.
        (*s).n = normalize(mix((*s).n, ng, clamp(ww * 0.48, 0.0, 0.48)));
    }
    sky_w2_water = ww * 0.5;
}

// ---- (`--wet-relief`, the reflect track; sky.rs `SkyOptions::wet_relief`,
// `SKY_WET_RELIEF_BIT`; compiled out without SF_WET_RELIEF, and with it only
// over `--wet-surfaces` in the street's pipelines) ----
// The water stands where the street's own relief holds it, and the film is
// as smooth as the surface under it lets it be:
// Only where the street pass measured its relief (with `--street-pbr`: the
// carriageway and the gutter pan); walks and plazas keep `--wet-surfaces`'
// film and puddles (their noise hollows are the only ponds there, and a
// rougher film seen low made them dark holes in a bright sheet):
// * the carriageway and the gutter pan: the wheel
//   paths' ruts (laid out from the standards' lane, parking lane and design
//   vehicle), the settled birdbaths and the pan's flow line hold water deeper
//   than what has drained since the rain (street_pbr.wgsl `sp_wet_relief`,
//   its water depth `sp_pond_water`), over the pavement's profile inside
//   those basins (a chain of pools along a rut, lobed shores, not a strip with
//   a straight edge); the switch's value-noise hollows stay
//   off the road (on a crowned carriageway they drew blobs either side of the
//   centre line and, in a narrow street, a canal from kerb to kerb). The shore
//   is anti-aliased by the pixel's footprint over the relief's slope; a ring
//   of saturated ground half a millimetre of depth wide lies round each pond
//   where the water has just drawn back;
// * the film's roughness and the streaks' lobes follow the surface's own
//   (its scan, the polished wheel paths, the oil band, the sealant, the
//   patches): the film fills the texture's valleys and what stays rough is
//   the texture's tops, so a polished path is glossier wet than the open
//   binder beside it. The look's calibrated film (`SKY_CINE_WET_ROUGH`) is the
//   open texture's; each pixel takes it times its own roughness over the
//   street's mean (never more than the look's film),
//   the streak lobes' alphas times that squared, at every angle of view (no
//   drop toward a mirror seen low: GGX and Fresnel make the sheet; the drop
//   made the film as sharp as the ponds, which then could not be told from
//   it). Lamps and headlamps break into bands along the wheel paths and
//   glints on the sealant instead of one uniform bar per light, and a pond is
//   a sharp mirror in a rougher film;
// * the darkening is Lekner & Dorf's (1988): a rough surface under water
//   keeps (1 - r_e)(1 - r_i) / (1 - r_i A) of its albedo A (r_e water's
//   normal-incidence reflectance 0.0204, r_i the film's mean internal
//   reflectance 1 - (1 - 0.066) / 1.333^2 = 0.474): 0.53-0.55 for asphalt
//   (the street pass has already taken the dry aggregate's lighter tone,
//   `SP_WET_DARKEN`), 0.6 for concrete; the ground under a pond the same
//   (saturated), not a further fixed share. Wet asphalt kept a third of its
//   albedo before (x 0.45 over the street pass's x 0.7): a black sheet in
//   which the ponds read as stains.
const SKY_WET_RELIEF: u32 = 4194304u;
const SKY_WR_FULL: bool = SF_WET_RELIEF && SKY_W2_FULL;
/// Lekner & Dorf: (1 - r_e)(1 - r_i), r_i.
const SKY_WR_LEKNER: vec2<f32> = vec2<f32>(0.5149, 0.4744);
/// The saturated ring round a pond: its width in water depth (m; over a
/// rut's or a birdbath's sides, a few centimetres on the ground).
const SKY_WR_HALO_M: f32 = 0.0005;
/// The shore's width in depth (m) and per metre of the pixel's footprint
/// (the relief's slope, street_pbr.wgsl `sp_wet_relief`).
const SKY_WR_SHORE: vec2<f32> = vec2<f32>(3e-4, 0.015);
/// The film's roughness multiplier bounds over `SKY_CINE_WET_ROUGH`: spans from
/// glossy bitumen tar snakes / fresh seal (~0.10 -> 0.59x) through polished
/// wheel ruts (0.13-0.18 -> 0.76-1.06x) up to coarse damp unworn aggregate,
/// shoulders (0.30-0.44 -> 1.76-2.55x), and damp sidewalks (0.38-0.55 -> 1.46-2.12x).
const SKY_WR_FILM_K: vec2<f32> = vec2<f32>(0.55, 2.55);
/// The pavement's profile under the water (m of height, m of wavelength; two
/// octaves, domain-warped): a rut's floor, a birdbath's and the gutter's flow
/// line are not level along the road. The paver's screed and the base's
/// settling leave a few millimetres of undulation over a metre or two (an
/// urban street's roughness, IRI ~3-5 m/km), the mix's segregation about a
/// millimetre over half a metre. Against a rut's side slope of ~2 % that moves
/// a shore by up to 15 cm and leaves stretches of rut dry: the water stands in
/// a chain of pools with lobed shores, not in a strip with a straight edge.
const SKY_WR_PROFILE: vec4<f32> = vec4<f32>(0.003, 1.7, 0.0012, 0.45);
/// The profile pools the water only inside a basin of the relief (a rut, a
/// birdbath, the flow line: relief deeper than x, fully from y m): on the
/// open carriageway the crown's cross fall drains an undulation instead.
const SKY_WR_BASIN: vec2<f32> = vec2<f32>(0.0005, 0.002);

/// (`--wet-relief`) the streak lobes' alphas over the look's at the fragment
/// (the film's roughness ratio squared; 1 elsewhere).
var<private> sky_wr_alpha_k: f32 = 1.0;
/// (`--wet-relief`) the share of the fragment's film the trace filters as an
/// isotropic surface (walks and plazas: 1; 0 elsewhere). A broom-finished
/// walk's film is as rough across the view as along it, so what it reflects
/// blurs sideways by alpha n.v as it stretches toward the eye by alpha: the
/// look's anisotropic streak lobe (a seventh as wide across) drew a pillar, a
/// post or a person on a wet walk as a hard-edged slab.
var<private> sky_wr_iso: f32 = 0.0;

fn sky_wr_on() -> bool {
    return SKY_WR_FULL && sky_on(skyu.flags.x, SKY_WET_RELIEF) && sky_w2_on();
}

/// The pavement's profile at a horizontal point (m, mean 0; `SKY_WR_PROFILE`).
fn sky_wr_profile(p: vec2<f32>) -> f32 {
    let warp = vec2<f32>(st_noise(p * 0.31 + 5.7), st_noise(p * 0.31 + 13.9)) - 0.5;
    let q = p + warp * 1.6;
    return (st_noise(q / SKY_WR_PROFILE.y + 2.9) - 0.5) * 2.0 * SKY_WR_PROFILE.x + (st_noise(q / SKY_WR_PROFILE.w + 8.3) - 0.5) * 2.0 * SKY_WR_PROFILE.z;
}

/// The pond (x) and its saturated ring (y) at `p` where the street pass
/// measured the relief's water (`sp_pond_water`, m over the drained level),
/// over the pavement's profile there; the shore over the footprint `fp` (m).
fn sky_wr_pond(p: vec2<f32>, fp: f32) -> vec3<f32> {
    // the relief's depth there (the street pass's water over what has drained)
    let dip = sp_pond_water + SP_POND_DRAIN_M * (1.0 - clamp(skyu.wet.y, 0.0, 1.0));
    var water = sp_pond_water + sky_wr_profile(p) * smoothstep(SKY_WR_BASIN.x, SKY_WR_BASIN.y, dip);
    if (SF_CLEAN_PUDDLES && dip > SKY_WR_BASIN.x && skyu.wet.y > 0.0) {
        // Join relief and local hollows in signed depth before shading a single
        // shoreline. Taking the deeper column preserves equal depths, including
        // zero, so touching dry rims never generate additional water.
        water = max(water, sp_pond_water);
    }
    if (SF_PUDDLE_SHORE) {
        // Average unresolved hollows toward the measured basin depth.
        let spread = fp * SKY_WR_SHORE.y;
        let resolved = SKY_WR_HALO_M / (SKY_WR_HALO_M + spread);
        let depth = mix(sp_pond_water, water, resolved);
        // Filter both sides of the waterline, bounded by the filled basin.
        let width = (SKY_WR_SHORE.x + SKY_WR_HALO_M + spread) * select(1.0, 1.8, SF_WET_OPTICS);
        let feather = min(width, max(0.0, dip) * skyu.wet.y);
        let coverage = select(smoothstep(0.0, width, depth),
            smoothstep(-feather, width + feather, depth), SF_WET_OPTICS);
        return vec3f(coverage, 0.0, depth);
    }
    let pud = smoothstep(0.0, SKY_WR_SHORE.x + fp * SKY_WR_SHORE.y, water);
    let ring = smoothstep(-SKY_WR_HALO_M, 0.0, water) * (1.0 - pud);
    return vec3f(pud, ring, water);
}

/// Lekner & Dorf's wet albedo over the dry one, for albedo `a`.
fn sky_wr_darken(a: vec3<f32>) -> vec3<f32> {
    let ac = clamp(a, vec3<f32>(0.0), vec3<f32>(1.0));
    if (SF_PHOTOREAL) {
        // (`--photoreal`) Deeper porous wet internal scattering in asphalt binder & sandstone pores.
        return vec3<f32>(0.32) / (vec3<f32>(1.0) - 0.58 * ac);
    }
    return vec3<f32>(SKY_WR_LEKNER.x) / (vec3<f32>(1.0) - SKY_WR_LEKNER.y * ac);
}

/// The film's roughness over the look's at a surface of dry roughness `rough`
/// (asphalt or concrete), and the streak lobes' factor (`sky_wr_alpha_k`).
/// Maps dry micro-roughness into physically distinct wet regimes:
/// * bitumen tar snakes / fresh seal (dry ~0.28-0.44) -> wet 0.10-0.14
/// * polished wheel ruts (dry ~0.48-0.68)             -> wet 0.13-0.18
/// * coarse damp unworn aggregate/shoulders (0.78-0.96)-> wet 0.30-0.43
/// * damp concrete sidewalks (dry ~0.58-0.96)         -> wet 0.38-0.55
fn sky_wr_film_k(rough: f32, asphalt: bool) -> f32 {
    var target_r = 0.0;
    if (asphalt) {
        let t_seal = smoothstep(0.26, 0.48, rough);
        let t_rut = smoothstep(0.48, 0.70, rough);
        let t_coarse = smoothstep(0.70, 0.92, rough);
        if (SF_PHOTOREAL) {
            // (`--photoreal`) Wet asphalt spans [0.088..0.255], strictly above `RR_MIRROR` (0.06)
            // for full temporal denoising and below `lb_wet_cut` (0.38) for unified hardware RT.
            target_r = 0.088 + 0.024 * t_seal + 0.055 * t_rut + 0.088 * t_coarse;
        } else {
            target_r = 0.105 + 0.032 * t_seal + 0.055 * t_rut + 0.232 * t_coarse;
        }
    } else {
        // Granite curbs (dry 0.42-0.78 -> wet 0.28-0.46) and broom-finished
        // concrete sidewalks & curbs (dry 0.65-0.95 -> wet 0.38-0.55).
        if (SF_PHOTOREAL) {
            target_r = mix(0.105, 0.22, smoothstep(0.40, 0.94, rough));
        } else {
            target_r = mix(0.28, 0.55, smoothstep(0.40, 0.94, rough));
        }
    }
    let base = select(SKY_CINE_WET_ROUGH.y, SKY_CINE_WET_ROUGH.x, asphalt);
    let k_lo = select(SKY_WR_FILM_K.x, 0.48, SF_PHOTOREAL);
    let k = clamp(target_r / max(base, 0.05), k_lo, SKY_WR_FILM_K.y);
    sky_wr_alpha_k = clamp(k * k, select(0.32, 0.22, SF_PHOTOREAL), 4.2);
    return k;
}

// ---- (`--screen-reflect`, the reflect track; sky.rs `SkyOptions::screen_reflect`,
// `SKY_SCREEN_REFLECT_BIT`; compiled out without SF_SCREEN_REFLECT, and into the
// street's pipelines only) ----
// The screen-space reflection, third generation, on glossy ground, car paint's
// clearcoat and glass:
// * the trace (`sky_sr_trace`): the ray's own path across the previous frame's
//   depth (the occlusion pass's half-resolution view depth, with the camera it
//   was made with), stepped on the screen (McGuire & Mara 2014): the ray's 1/w
//   and its depth over w are linear on the screen, so its depth at each step
//   is exact and every stretch of its path is looked at, near and far alike.
//   It walks the depth's hierarchy (Hi-Z: the reflection pyramid's alpha,
//   sky_reflect.rs, the nearest depth of each cell of 2^l half-resolution
//   texels): a cell the ray crosses wholly in front of its nearest depth is
//   passed in one step and the walk climbs a level; a cell it may pass behind
//   is looked into a level finer; a texel is tested. So every texel of the
//   path is looked at (the linear march's 40 steps, packed toward the start,
//   skipped up to 25 texels at a time at its far end: thin poles and kerbs
//   were stepped over) in at most `SKY_SR_STEPS` steps. The first texel is a
//   texel and a half out, jittered per pixel and frame (interleaved gradient
//   noise, golden-ratio steps). A texel hits where its depth lies within the
//   ray's depth across it (passed by a small bias) and no more than the
//   sample's assumed thickness in front of it, but a ray that comes in behind
//   a face at its silhouette only as deep behind it as the thing is wide (a
//   person, a pole is passed, not drawn out into a slab); bisections on the screen place
//   the hit against the depth read bilinearly where its four texels are one
//   surface (a reflected facade moves smoothly with the pixel instead of in
//   half-resolution blocks). A ray that stays on the frame to its full reach
//   and meets nothing has escaped: it sees the sky;
// * the filter (`sky_sr_cone`): the surface's lobe at the hit seen through
//   the mirror, read from the previous frame's mip chain (sky_reflect.rs). A
//   GGX lobe of alpha a turns the reflected ray by about 1.1 a (a Gaussian's
//   sigma) in the plane of incidence and by 1.1 a n.v across it (a sideways
//   tilt of the normal turns the ray by only its cosine: why every light on a
//   wet road streaks toward the eye, longer the lower it is seen); at the hit,
//   L along the ray, that is an angle of sigma L / (D + L) from the eye over
//   the mirrored path. So the reflection is sharp where the reflected thing
//   stands on the surface (a pole's foot in a puddle) and long for far lamps,
//   windows and signs. The level is the across width; taps along the streak
//   (at most 12) where it is longer, each wide enough to meet its neighbours.
//   No tap is jittered across a lobe: the noise in tail-lamp and window
//   reflections was the jittered taps, which the history's clamp kept;
// * the lobes: the wet film's anisotropic one where the street is wet, a
//   puddle's own (`sky_w2_lobe`: the wind's wavelets), and in rain the rings'
//   second lobe where the rings are too fine to draw;
// * the open sky: a ray the trace does not stop reads the previous frame along
//   its own direction, the point at infinity, where that pixel is open sky or
//   scenery past 1.5-3 km (read from five depth texels round it, so the
//   frame's skyline fades in over a few pixels instead of cutting): the clouds,
//   the low sun's glow and the city's night glow as the frame draws them,
//   through the same lobe, and where it is scenery far past the surface
//   (parallax under 0.05-0.25 rad: the eye's view along the ray is the
//   ray's own; the far towers in a puddle). An escaped ray whose direction
//   lands on a nearer building reads the sky just above the skyline there
//   instead (it passed over or beside what the camera sees at that pixel). A direction off the frame (a
//   near puddle's view of the sky overhead) reads the frame's edge toward it
//   where that is sky (ground facing up and escaped rays: a pane's ray off the
//   frame that has not escaped runs low into the facades, which only the
//   probes know), scaled by the weather dome's gradient between the two
//   directions (by daylight only: its overcast weight's CIE (1 + 2 sin el) / 3,
//   held within 0.5-2; the night's city glow on a deck is flat) and trusted
//   less with the angle between them (fully within 0.3 rad, not past 0.9):
//   the probes keep only what the frame cannot say;
// * glass (look_light `sky_sr_glass`, `sky_sr_glass_mix`): panes trace too, in
//   any orientation, and their clearcoat reads the trace where it finds
//   something (the facade across the street, the street, the sky) over the
//   probe grid.
const SKY_SCREEN_REFLECT: u32 = 16777216u;
const SKY_SR_FULL: bool = SF_SCREEN_REFLECT && LK_SHADOW_CASCADES && LK_SHADOW_FAR;
/// The cone: the reflected ray's spread (a Gaussian's sigma, rad) per unit of
/// GGX alpha (twice the half-width at half maximum of the normals, 0.644 a,
/// over 1.177); a mip level m's blur, about `y` 2^m pixels (13-tap means read
/// bilinearly); the most taps along a streak.
const SKY_SR_CONE: vec3<f32> = vec3<f32>(1.1, 0.8, 12.0);
/// The trace: its most steps, its coarsest Hi-Z level (cells of 2^x
/// half-resolution texels: the pyramid's level x + 1), the bisections that
/// place a hit.
const SKY_SR_STEPS: i32 = 48;
const SKY_SR_HIZ_TOP: i32 = 6;
const SKY_SR_REFINE: i32 = 5;
/// The cone's coarsest level (1/32 of the frame: the widest lobe it filters;
/// the pyramid goes on for the Hi-Z).
const SKY_SR_CONE_TOP: f32 = 5.0;
/// The Hi-Z's sky (sky_reflect.wgsl `RP_FAR_M`): no surface in the cell.
const SKY_SR_HIZ_FAR: f32 = 60000.0;
/// The ray's reach (m) and the nearest view depth it is followed to (m).
const SKY_SR_REACH_M: f32 = 800.0;
const SKY_SR_NEAR_M: f32 = 0.25;
/// A depth sample's assumed thickness, x + y x its depth (m), and the margin a
/// ray must pass behind it by to count, x + y x its depth (m: the
/// half-resolution texel's own depth slope on ground seen low).
const SKY_SR_THICK: vec2<f32> = vec2<f32>(0.4, 0.04);
const SKY_SR_BIAS: vec2<f32> = vec2<f32>(0.03, 0.004);
/// The first thing a ray passes behind holds it (the ray is inside it) where
/// the ray is no deeper behind its face than x times its width (a canopy, a
/// facade, a car: about as deep as they are wide); its width measured where
/// the depth stays within y of its own at taps this many half-resolution
/// texels out (`sky_sr_width`). Without it a ray from a puddle up into a
/// street tree's crown passed behind the leaves the camera sees and read the
/// sky beyond: a hole the colour of the sky in the tree's reflection.
const SKY_SR_WIDE: vec2<f32> = vec2<f32>(1.0, 0.35);
const SKY_SR_WIDE_TAPS: vec3<f32> = vec3<f32>(4.0, 12.0, 32.0);
/// Four depth texels are one surface for the bilinear read within this share
/// of their nearest.
const SKY_SR_LIN_TOL: f32 = 0.08;
/// Scenery past this view distance (m) counts as open sky for the direction
/// lookup (fully past the second).
const SKY_SR_FAR_M: vec2<f32> = vec2<f32>(1500.0, 3000.0);
/// Scenery along the ray's direction reads as the ray's own where the
/// parallax between the eye's view and the surface's (range / depth, rad) is
/// under x, not past y.
const SKY_SR_PARALLAX: vec2<f32> = vec2<f32>(0.05, 0.25);
/// The open test's taps round the direction (uv, at least): x; an escaped
/// ray's search for the skyline above a building: y steps of z (uv).
const SKY_SR_OPEN: vec3<f32> = vec3<f32>(0.006, 6.0, 0.05);
/// A direction off the frame: the frame's edge read this far in (uv), trusted
/// fully within 0.3 rad of it (cosine x) and not at all past 0.9 rad (y), the
/// dome's gradient between them held within z..w.
const SKY_SR_EDGE_IN: f32 = 0.01;
/// Only a surface facing up past this normal y extends the frame's sky (its
/// ray off the frame climbs over the street; a pane's runs into the facades)
/// unless its ray escaped; it is also the ground whose lobe streaks along the
/// frame's vertical.
const SKY_SR_EXTEND_NY: f32 = 0.6;
const SKY_SR_OFF_FRAME: vec4<f32> = vec4<f32>(0.9553365, 0.6216100, 0.5, 2.0);
/// A pane's or a flank's ray that neither hits nor escapes: the share of the
/// frame along its direction over the probes where that is not open sky.
const SKY_SR_FRAME_ENV: f32 = 0.6;
/// (look_light) the surface being shaded is glass (set before `sky_ssr`).
var<private> sky_sr_glass: bool;
/// (look_light) covered interior surface tracing real Hi-Z SSR (vertical metals, glass & floors).
var<private> sky_sr_interior: bool;
/// (look_light) vertical brushed stainless steel: stretches SSR cone vertically along brushed grain.
var<private> sky_sr_brushed: bool;
/// The share of the reflection's weight the trace's hit carries (set by
/// `sky_sr_ssr`; the rest is the frame's sky along the ray).
var<private> sky_sr_hit: f32;

fn sky_sr_on() -> bool {
    return SKY_SR_FULL && sky_on(skyu.flags.x, SKY_SCREEN_REFLECT);
}

/// (look_light) The indirect specular: the environment `env` and the
/// reflection `ssr` (rgb, weight) through the split sum `fss`, under the
/// specular occlusion `so` (the occlusion pass's visibility as a cone, Lagarde
/// & de Rousiers 2014) only where the trace did not find what the ray meets:
/// a hit's radiance is what the occluder sends, and occluding it again took
/// most of a car's, a kerb's or a wall's reflection at its foot (where the
/// occlusion is deepest). Off, as before.
fn sky_sr_spec(env: vec3<f32>, ssr: vec4<f32>, fss: vec3<f32>, so: f32) -> vec3<f32> {
// sf:UNIFIED_REFLECT+
    if (SF_UNIFIED_REFLECT && !sky_sr_on()) {
        return mix(env * so, ssr.rgb, ssr.a) * fss;
    }
// sf:end
    if (!sky_sr_on()) {
        return mix(env, ssr.rgb, ssr.a) * fss * so;
    }
    return mix(env * so, ssr.rgb * mix(so, 1.0, sky_sr_hit), ssr.a) * fss;
}

/// (look_light) The glass clearcoat's environment `rad` (x `env_i` there) with
/// the trace's radiance `ssr` over it where it found something.
fn sky_sr_glass_mix(rad: vec3<f32>, ssr: vec4<f32>, env_i: f32) -> vec3<f32> {
// sf:UNIFIED_REFLECT+
    if (SF_UNIFIED_REFLECT && sky_sr_glass && ssr.a > 0.0) {
        return mix(rad, ssr.rgb / max(env_i, 1e-3), ssr.a);
    }
// sf:end
    if (!sky_sr_on() || !sky_sr_glass) {
        return rad;
    }
    return mix(rad, ssr.rgb / max(env_i, 1e-3), ssr.a);
}

/// The previous frame round `uv` through a lobe of Gaussian sigma `sig`
/// pixels across (x, the frame's horizontal) and along (y, its vertical) the
/// plane of incidence: the history's mip chain read at the across width, with
/// taps along the streak where it is longer (their level wide enough to meet
/// each other; `j` slides them within a spacing), Gaussian-weighted; capped
/// at 24 x the exposure.
fn sky_sr_cone(uv: vec2<f32>, sig: vec2<f32>, j: f32) -> vec3<f32> {
    let top = min(f32(textureNumLevels(sky_prev) - 1u), SKY_SR_CONE_TOP);
    let sa = max(sig.x, 0.5);
    let sl = max(sig.y, 0.5);
    let n = i32(clamp(ceil(2.0 * sl / sa), 1.0, SKY_SR_CONE.z));
    let spacing = 4.0 * sl / f32(n);
    let blur = select(sa, max(sa, 0.5 * spacing), n > 1);
    let lod = clamp(log2(blur / SKY_SR_CONE.y), 0.0, top);
    let h = 0.5 * exp2(ceil(lod)) / skyu.res.xy;
    var c = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var k = 0; k < n; k = k + 1) {
        let o = select(0.0, (f32(k) + j) * spacing - 2.0 * sl, n > 1);
        let wk = exp(-0.5 * (o / sl) * (o / sl));
        let ut = clamp(uv + vec2<f32>(0.0, o / skyu.res.y), h, vec2<f32>(1.0) - h);
        c = c + textureSampleLevel(sky_prev, sky_rep, ut, lod).rgb * wk;
        wsum = wsum + wk;
    }
    c = c / max(wsum, 1e-6);
    let cap = SKY_CINE_SSR_CAP / max(look.key.w, 0.1);
    return c * min(1.0, cap / max(lk_luma(c), 1e-4));
}

/// The frame's edge fade over `b` of it (the trace's hits: 0.05).
fn sky_sr_edge(q: vec2<f32>, b: f32) -> f32 {
    return smoothstep(0.0, b, min(min(q.x, 1.0 - q.x), min(q.y, 1.0 - q.y)));
}

/// The previous frame's view depth (m, <= 0 nothing) at texel `s`.
fn sky_sr_depth(s: vec2<f32>, top: vec2<i32>) -> f32 {
    return textureLoad(lk_ao_z, clamp(vec2<i32>(s), vec2<i32>(0), top), 0).r;
}

/// The depth at `s` (texels) read bilinearly where the four texels round it
/// are one surface (within `SKY_SR_LIN_TOL` of their nearest), else the
/// nearest texel's.
fn sky_sr_depth_lin(s: vec2<f32>, top: vec2<i32>) -> f32 {
    let p = s - 0.5;
    let b = vec2<i32>(floor(p));
    let f = p - floor(p);
    let z00 = textureLoad(lk_ao_z, clamp(b, vec2<i32>(0), top), 0).r;
    let z10 = textureLoad(lk_ao_z, clamp(b + vec2<i32>(1, 0), vec2<i32>(0), top), 0).r;
    let z01 = textureLoad(lk_ao_z, clamp(b + vec2<i32>(0, 1), vec2<i32>(0), top), 0).r;
    let z11 = textureLoad(lk_ao_z, clamp(b + vec2<i32>(1, 1), vec2<i32>(0), top), 0).r;
    let lo = min(min(z00, z10), min(z01, z11));
    let hi = max(max(z00, z10), max(z01, z11));
    if (lo <= 0.0 || hi - lo > SKY_SR_LIN_TOL * lo) {
        return sky_sr_depth(s, top);
    }
    return mix(mix(z00, z10, f.x), mix(z01, z11, f.x), f.y);
}

/// The nearest view depth (m) in Hi-Z cell `c` of level `l` (0: the
/// half-resolution depth's own texel, `top` its last; sky and nothing: far).
fn sky_sr_hiz(c: vec2<i32>, l: i32, top: vec2<i32>) -> f32 {
    if (l == 0) {
// sf:DRS-
        let z = textureLoad(lk_ao_z, clamp(c, vec2<i32>(0), top), 0).r;
        return select(SKY_SR_HIZ_FAR, z, z > 0.0);
// sf:DRS+
        if (textureNumLevels(sky_prev) > 2u && all(textureDimensions(sky_prev, 1) == textureDimensions(lk_ao_z))) {
            let d1 = vec2<i32>(textureDimensions(sky_prev, 1)) - 1;
            return textureLoad(sky_prev, clamp(c, vec2<i32>(0), d1), 1).a;
        }
        let z = textureLoad(lk_ao_z, clamp(c, vec2<i32>(0), top), 0).r;
        return select(SKY_SR_HIZ_FAR, z, z > 0.0);
// sf:end
    }
    let d = vec2<i32>(textureDimensions(sky_prev, l + 1)) - 1;
    return textureLoad(sky_prev, clamp(c, vec2<i32>(0), d), l + 1).a;
}

/// Open sky at the frame's `q` (uv): the share of five depth texels round it
/// (`rho` uv apart) that are sky or scenery past `SKY_SR_FAR_M`.
fn sky_sr_open(q: vec2<f32>, rho: f32) -> f32 {
    let dims = vec2<f32>(sky_ao_z_dims());
    let top = vec2<i32>(dims) - 1;
    var open = 0.0;
    for (var k = 0; k < 5; k = k + 1) {
        let a = f32(k) * 1.2566371;
        let o = select(vec2<f32>(cos(a), sin(a)) * rho, vec2<f32>(0.0), k == 4);
        let z = sky_sr_depth(clamp(q + o, vec2<f32>(0.0), vec2<f32>(1.0)) * dims, top);
        open = open + select(smoothstep(SKY_SR_FAR_M.x, SKY_SR_FAR_M.y, z), 1.0, z <= 0.0);
    }
    return open * 0.2;
}

/// The width (half-resolution texels) of what stands at texel `s` (view depth
/// `z`) along the ray's screen direction `dir` and across it: how far the
/// depth stays within `SKY_SR_WIDE.y` of `z` at taps `SKY_SR_WIDE_TAPS` out
/// (ahead; either side, summed), the smaller of the two.
fn sky_sr_width(s: vec2<f32>, dir: vec2<f32>, z: f32, top: vec2<i32>) -> f32 {
    let perp = vec2<f32>(-dir.y, dir.x);
    var along = 0.0;
    var left = 0.0;
    var right = 0.0;
    for (var m = 0; m < 3; m = m + 1) {
        let o = select(select(SKY_SR_WIDE_TAPS.z, SKY_SR_WIDE_TAPS.y, m == 1), SKY_SR_WIDE_TAPS.x, m == 0);
        let za = sky_sr_depth(s + dir * o, top);
        let zl = sky_sr_depth(s + perp * o, top);
        let zr = sky_sr_depth(s - perp * o, top);
        let tol = SKY_SR_WIDE.y * z;
        along = select(along, o, za > 0.0 && abs(za - z) < tol);
        left = select(left, o, zl > 0.0 && abs(zl - z) < tol);
        right = select(right, o, zr > 0.0 && abs(zr - z) < tol);
    }
    return min(along, left + right);
}

/// The trace (see above) from `p0` along `r`, jittered by `j`: the hit's uv,
/// its distance along the ray (m) and its weight (0: none; the thickness
/// test's fade). No hit: z -1 where the ray escaped (it stayed on the frame
/// to its full reach), else 0.
fn sky_sr_trace(p0: vec3<f32>, r: vec3<f32>, j: f32) -> vec4<f32> {
// sf:DRS-
    let dims = vec2<f32>(textureDimensions(lk_ao_z));
    let top = vec2<i32>(dims) - 1;
// sf:DRS+
    let ao_dims = vec2<f32>(drs_ao_dims(textureDimensions(lk_ao_z)));
    let ao_top = vec2<i32>(ao_dims) - 1;
    let drs_hiz = textureNumLevels(sky_prev) > 2u && all(textureDimensions(sky_prev, 1) == textureDimensions(lk_ao_z));
    let dims = select(ao_dims, vec2<f32>(textureDimensions(sky_prev, 1)), drs_hiz);
    let top = vec2<i32>(dims) - 1;
    let ao_scale = ao_dims / max(dims, vec2<f32>(1.0));
// sf:end
    let fwd = look.ao_fwd.xyz;
    let d0 = dot(p0 - look.ao_cam.xyz, fwd);
    let dr = dot(r, fwd);
    var reach = SKY_SR_REACH_M;
    if (dr < -1e-4) {
        reach = min(reach, (SKY_SR_NEAR_M - d0) / dr);
    }
    let c0 = look.ao_vp * vec4<f32>(p0, 1.0);
    let c1 = look.ao_vp * vec4<f32>(p0 + r * reach, 1.0);
    if (reach < 0.1 || c0.w <= 1e-3 || c1.w <= 1e-3) {
        return vec4<f32>(0.0);
    }
    // 1 / w and depth / w, linear on the screen
    let k0 = 1.0 / c0.w;
    let k1 = 1.0 / c1.w;
    let q0 = d0 * k0;
    let q1 = (d0 + dr * reach) * k1;
    let s0 = vec2<f32>(c0.x * k0 * 0.5 + 0.5, 0.5 - c0.y * k0 * 0.5) * dims;
    let s1 = vec2<f32>(c1.x * k1 * 0.5 + 0.5, 0.5 - c1.y * k1 * 0.5) * dims;
    let ds = s1 - s0;
    // the part of the path on the texture
    var fe = 1.0;
    if (s1.x < 0.0) {
        fe = min(fe, -s0.x / ds.x);
    }
    if (s1.x > dims.x) {
        fe = min(fe, (dims.x - s0.x) / ds.x);
    }
    if (s1.y < 0.0) {
        fe = min(fe, -s0.y / ds.y);
    }
    if (s1.y > dims.y) {
        fe = min(fe, (dims.y - s0.y) / ds.y);
    }
    // the whole reach on the frame: a ray that meets nothing and never
    // passes behind what the frame shows has escaped
    let whole = fe >= 1.0 && reach >= SKY_SR_REACH_M;
    let len = length(ds);
    let span = len * max(fe, 0.0);
    if (span < 2.0) {
        return vec4<f32>(0.0, 0.0, select(0.0, -1.0, whole), 0.0);
    }
    // the Hi-Z walk (see above): the levels the pyramid holds over this
    // depth (none where its level 1 is not the depth's size: a texel at a time)
    let hiz_ok = textureNumLevels(sky_prev) > 2u && all(textureDimensions(sky_prev, 1) == textureDimensions(lk_ao_z));
    let l_top = select(0, min(SKY_SR_HIZ_TOP, i32(textureNumLevels(sky_prev)) - 2), hiz_ok);
    let f_end = max(fe, 0.0);
    let inv = vec2<f32>(select(1e30, 1.0 / ds.x, abs(ds.x) > 1e-6), select(1e30, 1.0 / ds.y, abs(ds.y) > 1e-6));
    let toward = select(vec2<f32>(0.0), vec2<f32>(1.0), ds > vec2<f32>(0.0));
    let nudge = 1e-3 / len;
// sf:HYBRID_REFLECT-
    var f = (1.5 + j) / len;
// sf:HYBRID_REFLECT+
    // (`--hybrid-reflect`) Subtle IGN phase jitter breaks up row-locked horizontal louver stepping.
    var f = (1.25 + 1.5 * j) / len;
// sf:end
    var lvl = 0;
    var f_prev = 0.0;
    var f_hit = -1.0;
    var behind = false;
    // the width (m) of the last thing measured and its depth (0: none yet)
    var w_m = 0.0;
    var w_z = 0.0;
    for (var i = 0; i < SKY_SR_STEPS; i = i + 1) {
        if (f >= f_end) {
            break;
        }
        let cs = exp2(f32(lvl));
        let cell = floor((s0 + ds * f) / cs);
        // where the ray leaves the cell
        let tb = ((cell + toward) * cs - s0) * inv;
        let f_out = min(max(min(tb.x, tb.y), f), f_end);
        let za = mix(q0, q1, f) / mix(k0, k1, f);
        let zb = mix(q0, q1, f_out) / mix(k0, k1, f_out);
        let z = sky_sr_hiz(vec2<i32>(cell), lvl, top);
// sf:HYBRID_REFLECT-
        if (max(za, zb) <= z + SKY_SR_BIAS.x + SKY_SR_BIAS.y * z) {
// sf:HYBRID_REFLECT+
        let sr_bias = (SKY_SR_BIAS.x + SKY_SR_BIAS.y * z) * select(1.0, 0.75 + 0.50 * j, lvl == 0);
        if (max(za, zb) <= z + sr_bias) {
// sf:end
            // wholly in front of the cell's nearest: past it, a level up
            f = f_out + nudge;
            lvl = min(lvl + 1, l_top);
            continue;
        }
        if (lvl > 0) {
            lvl = lvl - 1;
            continue;
        }
        // a texel: a hit where the ray crosses its depth within its thickness
        let thick = SKY_SR_THICK.x + SKY_SR_THICK.y * z;
        let solid = z < SKY_SR_HIZ_FAR;
        // how far behind the texel's face the ray's nearer end lies, and what
        // a crossing in the texel allows (the ray's own depth across it and the bias)
        let gap = min(za, zb) - z;
        let cross = abs(zb - za) + SKY_SR_BIAS.x + SKY_SR_BIAS.y * z;
        let inside = solid && gap < thick;
        let past = solid && gap >= thick;
        // a ray that comes in behind a face (at its silhouette, not across
        // it) or passes wholly behind it is inside the thing only as deep as
        // it is wide (a canopy, a facade, a car body: about as deep as wide);
        // a pole, a sign or a person, narrow across the ray's path, it passes
        // (a fixed thickness held it a metre behind a person: his reflection
        // drawn out into a slab on a wet walk). The width: how far the depth
        // stays near this texel's along the ray's path and either side of it,
        // measured again only for another thing (one call site).
        if ((inside && gap > cross) || (past && !behind)) {
            if (w_z <= 0.0 || abs(z - w_z) > SKY_SR_WIDE.y * w_z) {
// sf:DRS-
                w_m = sky_sr_width(s0 + ds * f, ds / len, z, top) * z * 2.0 * skyu.cluster.z / dims.y;
// sf:DRS+
                w_m = sky_sr_width((s0 + ds * f) * ao_scale, ds / len, z, ao_top) * z * 2.0 * skyu.cluster.z / ao_dims.y;
// sf:end
                w_z = z;
            }
        }
        if (inside && (gap <= cross || gap < SKY_SR_WIDE.x * w_m)) {
            f_prev = f;
            f_hit = f_out;
            break;
        }
        if (past && !behind && gap < SKY_SR_WIDE.x * w_m) {
            // the first thing the ray passes behind holds it
            let kf = mix(k0, k1, f);
            return vec4<f32>((s0 + ds * f) / dims, reach * k1 * f / kf, 1.0);
        }
        behind = behind || past;
        f = f_out + nudge;
        lvl = min(1, l_top);
    }
    let escaped = select(0.0, -1.0, whole && !behind && f >= f_end);
    if (f_hit < 0.0) {
        return vec4<f32>(0.0, 0.0, escaped, 0.0);
    }
    // bisections, then the ray's gap to the depth at both ends of the last
    // interval (one call site: the lit pipelines stand at Apple's compiler's
    // limit) for the secant's crossing
    var lo = f_prev;
    var hi = f_hit;
    var gl = 0.0;
    var gh = 0.0;
    for (var i = 0; i < SKY_SR_REFINE + 2; i = i + 1) {
        let mid = select(select(hi, lo, i == SKY_SR_REFINE), 0.5 * (lo + hi), i < SKY_SR_REFINE);
// sf:DRS-
        let z = sky_sr_depth_lin(s0 + ds * mid, top);
// sf:DRS+
        let z = sky_sr_depth_lin((s0 + ds * mid) * ao_scale, ao_top);
// sf:end
        let g = select(-1.0, mix(q0, q1, mid) / mix(k0, k1, mid) - z, z > 0.0);
        if (i == SKY_SR_REFINE) {
            gl = g;
        } else if (i > SKY_SR_REFINE) {
            gh = g;
        } else if (g > 0.0) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    var fx = hi;
    if (gl < 0.0 && gh > 0.0) {
        fx = mix(lo, hi, clamp(-gl / (gh - gl), 0.0, 1.0));
    }
    let k = mix(k0, k1, fx);
// sf:DRS-
    let z = sky_sr_depth(s0 + ds * fx, top);
// sf:DRS+
    let z = sky_sr_depth((s0 + ds * fx) * ao_scale, ao_top);
// sf:end
    let thick = SKY_SR_THICK.x + SKY_SR_THICK.y * z;
    let solid = 1.0 - smoothstep(thick, 2.0 * thick, mix(q0, q1, fx) / k - z);
    if (z <= 0.0 || solid <= 0.0) {
        return vec4<f32>(0.0, 0.0, escaped, 0.0);
    }
    // the distance along the ray, perspective-correct
// sf:HYBRID_REFLECT-
    return vec4<f32>((s0 + ds * fx) / dims, reach * k1 * fx / k, solid);
// sf:HYBRID_REFLECT+
    let fx_j = clamp(fx + (j - 0.5) * 0.45 / len, 0.0, f_end);
    return vec4<f32>((s0 + ds * fx_j) / dims, reach * k1 * fx / k, solid);
// sf:end
}

/// The view direction through the frame's `q` (uv).
fn sky_sr_dir(q: vec2<f32>) -> vec3<f32> {
    let tn = skyu.cluster.z;
    return normalize(skyu.cam_fwd.xyz + skyu.cam_right.xyz * ((2.0 * q.x - 1.0) * tn * skyu.cluster.w) + skyu.cam_up.xyz * ((1.0 - 2.0 * q.y) * tn));
}

/// The reflection with the switch on (see above): rgb radiance, a weight.
fn sky_sr_ssr(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec4<f32> {
    sky_sr_hit = 0.0;
// sf:INTERIOR_VOLUMES+
    let iv_int_ssr = iv_ssr_interior;
    let iv_fl_hi = (SF_STATION_PATINA || SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && iv_int_ssr && n.y > 0.70;
    let sr_rough_max = select(SKY_CINE_SSR_ROUGH.y, 0.52, iv_fl_hi);
// sf:INTERIOR_VOLUMES-
    let iv_int_ssr = false;
    let iv_fl_hi = false;
    let sr_rough_max = SKY_CINE_SSR_ROUGH.y;
// sf:end
// sf:HYBRID_REFLECT+
    let hyb_fl_hi = SF_HYBRID_REFLECT && n.y > 0.70;
    let hyb_dry_satin = select(0.0, (1.0 - clamp(sky_streak_w, 0.0, 1.0)) * smoothstep(0.12, 0.16, rough), hyb_fl_hi);
// sf:end
    let max_r_sr = select(sr_rough_max, 0.56, sky_sr_interior && !SF_PHOTOREAL); // (`--photoreal`'s window as is)
    if (!sky_on(skyu.flags.x, SKY_SSR) || skyu.flags.z == 0u || look.ao_params.x < 0.5 || rough > max_r_sr || frame.copy_step.z > 0.5) {
        return vec4<f32>(0.0);
    }
    let glass = sky_sr_glass;
// sf:UNIFIED_REFLECT-
    if (n.y < 0.6 && !(LK_GLASS_COAT && LK_COAT && sky_coat > 0.0) && !glass && !sky_sr_interior) {
        return vec4<f32>(0.0);
    }
// sf:end
// sf:UNIFIED_REFLECT+
    let has_coat = LK_GLASS_COAT && LK_COAT && sky_coat > 0.0;
    let ur_non_glass_vert = (SF_UNIFIED_REFLECT || sky_sr_interior) && n.y < 0.6 && !has_coat && !glass;
    if (n.y < 0.6 && !has_coat && !glass && !sky_sr_interior && (!SF_UNIFIED_REFLECT || rough > 0.30)) {
        return vec4<f32>(0.0);
    }
    if (ur_non_glass_vert && length(world - skyu.eye.xyz) > 95.0) {
        return vec4<f32>(0.0);
    }
// sf:end
    let r = reflect(-v, n);
// sf:HYBRID_REFLECT-
    let fade = 1.0 - smoothstep(select(SKY_CINE_SSR_ROUGH.x, 0.36, iv_fl_hi || sky_sr_interior || SF_PHOTOREAL), select(max_r_sr, 0.58, SF_PHOTOREAL), rough);
// sf:HYBRID_REFLECT+
    let fade = 1.0 - smoothstep(select(SKY_CINE_SSR_ROUGH.x, 0.36, iv_fl_hi || hyb_fl_hi || sky_sr_interior || SF_PHOTOREAL), select(max_r_sr, 0.58, SF_PHOTOREAL), rough);
// sf:end
// sf:REF_LOOKDEV_CITY+
    if (sky_sr_brushed) {
        // Satin brushed #4 stainless steel (anisotropic vertical-stretch lobe): two-scale continuous
        // pre-filtered directional gather from `sky_prev` — near-field (`0.65 m`, mip 2.4) captures
        // adjacent dark charcoal CMU walls, door jambs & shaded floor directly beside the bin/doors,
        // smoothly handing off via soft depth comparison to mid-lobby (`2.6 m`, mip 3.0) for the
        // bright open bay & overhead lights, preserving rich dark-to-silver contrast with zero
        // binary ray-march cutout edges.
        let p_near = world + r * 0.65;
        let p_far = world + r * 2.6;
        let clip_n = look.ao_vp * vec4<f32>(p_near, 1.0);
        let clip_f = look.ao_vp * vec4<f32>(p_far, 1.0);
        if (clip_n.w <= 0.1 && clip_f.w <= 0.1) {
            return vec4<f32>(0.0);
        }
        let max_mip = f32(max(i32(textureNumLevels(sky_prev)) - 1, 0));
        let pad_b = vec2<f32>(0.02);
        var c_near = vec3<f32>(0.0);
        var w_near = 0.0;
        var near_occ = 0.0;
        if (clip_n.w > 0.1) {
            let qn = vec2<f32>(clip_n.x / clip_n.w * 0.5 + 0.5, 0.5 - clip_n.y / clip_n.w * 0.5);
            let wn = smoothstep(0.0, 0.18, min(min(qn.x, 1.0 - qn.x), min(qn.y, 1.0 - qn.y)));
            if (wn > 0.001) {
                let lod_n = clamp(max_mip - 4.8, 0.0, 1.3);
                let cn0 = textureSampleLevel(sky_prev, sky_rep, clamp(qn, pad_b, vec2<f32>(1.0) - pad_b), lod_n).rgb;
                let cn1 = textureSampleLevel(sky_prev, sky_rep, clamp(qn + vec2<f32>(0.0, -0.028), pad_b, vec2<f32>(1.0) - pad_b), lod_n).rgb;
                let cn2 = textureSampleLevel(sky_prev, sky_rep, clamp(qn + vec2<f32>(0.0, 0.028), pad_b, vec2<f32>(1.0) - pad_b), lod_n).rgb;
                c_near = cn0 * 0.48 + (cn1 + cn2) * 0.26;
                w_near = wn;
                let z_dims = vec2<f32>(sky_ao_z_dims());
                let z_top = vec2<i32>(z_dims) - 1;
                let z_n = sky_sr_depth(clamp(qn, vec2<f32>(0.0), vec2<f32>(1.0)) * z_dims, z_top);
                let d_n = dot(p_near - look.ao_cam.xyz, look.ao_fwd.xyz);
                if (z_n > 0.0) {
                    // Smooth soft occupancy: near CMU wall / jamb behind `p_near` pulls reflection into dark near-field
                    near_occ = 1.0 - smoothstep(d_n - 0.12, d_n + 0.95, z_n);
                }
            }
        }
        var c_far = vec3<f32>(0.0);
        var w_far = 0.0;
        if (clip_f.w > 0.1) {
            let qf = vec2<f32>(clip_f.x / clip_f.w * 0.5 + 0.5, 0.5 - clip_f.y / clip_f.w * 0.5);
            let wf = smoothstep(0.0, 0.20, min(min(qf.x, 1.0 - qf.x), min(qf.y, 1.0 - qf.y)));
            if (wf > 0.001) {
                let lod_f = clamp(max_mip - 4.0, 0.0, 1.9);
                let cf0 = textureSampleLevel(sky_prev, sky_rep, clamp(qf, pad_b, vec2<f32>(1.0) - pad_b), lod_f).rgb;
                let cf1 = textureSampleLevel(sky_prev, sky_rep, clamp(qf + vec2<f32>(0.0, -0.036), pad_b, vec2<f32>(1.0) - pad_b), lod_f).rgb;
                let cf2 = textureSampleLevel(sky_prev, sky_rep, clamp(qf + vec2<f32>(0.0, 0.036), pad_b, vec2<f32>(1.0) - pad_b), lod_f).rgb;
                let cf3 = textureSampleLevel(sky_prev, sky_rep, clamp(qf + vec2<f32>(-0.005, 0.0), pad_b, vec2<f32>(1.0) - pad_b), lod_f).rgb;
                let cf4 = textureSampleLevel(sky_prev, sky_rep, clamp(qf + vec2<f32>(0.005, 0.0), pad_b, vec2<f32>(1.0) - pad_b), lod_f).rgb;
                c_far = cf0 * 0.40 + (cf1 + cf2) * 0.24 + (cf3 + cf4) * 0.06;
                w_far = wf;
            }
        }
        let blend_n = select(clamp(0.18 + 0.74 * near_occ, 0.0, 0.92) * w_near, w_near, w_far <= 0.001);
        let w_tot = max(blend_n + w_far * (1.0 - blend_n), 0.0);
        if (w_tot <= 0.001) {
            return vec4<f32>(0.0);
        }
        var cb = (c_near * blend_n + c_far * (w_far * (1.0 - blend_n))) / w_tot;
        // Natural satin #4 brushed stainless reflection response (no artificial dark crush or
        // alcove double-occlusion; subtle warm architectural lobby bounce).
        let cb_l = lk_luma(cb);
        let mid_ref = 0.24 / max(look.key.w, 0.25);
        let cb_k = mix(0.76, 1.15, smoothstep(mid_ref * 0.25, mid_ref * 1.40, cb_l));
        cb = cb * (cb_k * vec3<f32>(1.03, 1.00, 0.95));
        let cap_b = 6.5 / max(look.key.w, 0.15);
        cb = cb * min(1.0, cap_b / max(lk_luma(cb), 1e-4));
        sky_sr_hit = 0.72; // prevent recessed door jambs/leaves from double-crushing via spec_occ
        return vec4<f32>(cb, w_tot * 0.86 * fade);
    }
// sf:end
    // this pixel and frame's jitter (interleaved gradient noise, golden-ratio steps a frame)
    let c0 = skyu.vp * vec4<f32>(world, 1.0);
    let px = (vec2<f32>(c0.x, -c0.y) / max(c0.w, 1e-4) * 0.5 + 0.5) * skyu.res.xy;
    let fi = f32(skyu.flags.y % 64u);
    let j = fract(sky_ign(px) + fi * 0.618034);
    let j2 = fract(sky_ign(px + vec2<f32>(37.0, 11.0)) + fi * 0.754878);
    // the lobe's alphas: the wet film's anisotropic one where the street is
    // wet, a puddle's own (`--wet-surfaces`: the wind's wavelets), and in rain
    // the rings' second lobe; as the reflected ray's spread (sigma, rad)
    // across (x n.v on the ground) and along the plane of incidence
    let ground = n.y >= SKY_SR_EXTEND_NY;
    let a_pud = max(SKY_CINE_PUDDLE_ALPHA, sky_w2_pud_alpha);
    let a_k = select(1.0, sky_wr_alpha_k, SKY_WR_FULL); // (`--wet-relief`) the film's lobes by the surface under it
    var a_along = mix(rough * rough, mix(SKY_CINE_STREAK_ALONG * a_k, a_pud, sky_streak_pud), sky_streak_w);
    var a_across = mix(rough * rough, mix(SKY_CINE_STREAK_ACROSS * a_k, a_pud, sky_streak_pud), sky_streak_w);
    if (SKY_WR_FULL) {
        a_across = mix(a_across, a_along, sky_wr_iso * (1.0 - sky_streak_pud)); // (`--wet-relief`) a walk's film is isotropic
    }
    if (iv_fl_hi) {
        // Satin-honed station granite & marble vertical anisotropic glossy lobe: blends 36 mm
        // overhead parabolic louvers into a smooth sheen while keeping poster floor slides silky.
        a_along = max(rough * rough * 1.55, 0.052);
        a_across = clamp(rough * rough * 0.95, 0.026, 0.115);
    }
// sf:HYBRID_REFLECT+
    else if (hyb_dry_satin > 0.001) {
        // Global satin-stone/terrazzo/marble vertical anisotropic glossy lobe across plazas & interiors.
        a_along = mix(a_along, max(rough * rough * 1.55, 0.052), hyb_dry_satin);
        a_across = mix(a_across, clamp(rough * rough * 0.95, 0.026, 0.115), hyb_dry_satin);
    }
// sf:end
    let cw = select(1.0, max(dot(n, v), 0.02), ground);
    // pixels a radian at the frame's centre
    let ppr = skyu.res.y / (2.0 * max(skyu.cluster.z, 0.1));
    let ang = SKY_SR_CONE.x * vec2<f32>(a_across * cw, a_along) * ppr;
    let ang_r = SKY_SR_CONE.x * SKY_W2_RING_LOBE.y * vec2<f32>(cw, 1.0) * ppr;
    let ring = sky_w2_ring * sky_streak_pud;
    let range = length(world - skyu.eye.xyz);
    let h = sky_sr_trace(world, r, j);
    var hit_w = 0.0;
    var contact = 0.0;
    if (h.w > 0.0) {
        // the lobe at the hit seen through the mirror: sigma L / (D + L) each way;
        // crisp contact on smooth floors/cars/glass, gentle blur on rougher satin indoor paint.
        let c_raw = h.z / (range + h.z);
        contact = select(c_raw, mix(select(0.28, 0.08, ground) * smoothstep(0.16, 0.40, rough), 1.0, c_raw), sky_sr_interior);
// sf:HYBRID_REFLECT+
        if (SF_HYBRID_REFLECT && rough >= 0.16 && n.y > 0.70) {
            // Keep dry satin stone/marble/plazas satin at close contact (baseboards, glass
            // balustrades, escalators) while wet rainwater puddles (`sky_streak_w > 0.5`) stay crisp.
            contact = max(contact, mix(0.24, 0.04, clamp(sky_streak_w, 0.0, 1.0)));
        }
// sf:end
        hit_w = sky_sr_edge(h.xy, 0.05) * h.w;
    }
    // the open sky along the ray's own direction (the point at infinity); skipped inside
    // sky-sealed interior volumes and covered interiors so SSR misses fall back cleanly to local
    // parallax probes or the indoor garage reflection environment.
    var q_sky = vec2<f32>(0.0);
    var sky_w = 0.0;
    var gain = 1.0;
    if (hit_w < 1.0 && !iv_int_ssr && !sky_sr_interior) {
        let clip = look.ao_vp * vec4<f32>(r, 0.0);
        if (clip.w > 1e-4) {
            let escaped = h.z < 0.0;
            let q = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            var qc = clamp(q, vec2<f32>(SKY_SR_EDGE_IN), vec2<f32>(1.0 - SKY_SR_EDGE_IN));
            let off = any(q != qc);
            let rho = max(SKY_SR_OPEN.x, 2.0 * ang.x / skyu.res.y);
            // scenery there far past the surface (against the eye's distance
            // to it) is at infinity for this ray too: the eye's view along r
            // and the surface's differ by about range / depth radians, so
            // what the frame shows there is what the ray meets (the far
            // towers in a puddle, which a trace's steps can pass between)
            let zd = vec2<f32>(sky_ao_z_dims());
            let zq = sky_sr_depth(qc * zd, vec2<i32>(zd) - 1);
            let far = select(0.0, 1.0 - smoothstep(SKY_SR_PARALLAX.x, SKY_SR_PARALLAX.y, range / max(zq, 1e-3)), zq > 0.0);
            // open sky there (or far scenery); an escaped ray whose direction
            // lands on a near building passed what the camera sees there: the
            // sky over the skyline above it (one call site, as above)
            var open = 0.0;
            for (var k = 0; k <= i32(SKY_SR_OPEN.y); k = k + 1) {
                let qk = vec2<f32>(qc.x, max(qc.y - f32(k) * SKY_SR_OPEN.z, SKY_SR_EDGE_IN));
                let ok = max(sky_sr_open(qk, rho), select(0.0, far, k == 0));
                if (k == 0) {
                    open = ok;
                    if (!escaped || ok >= 0.5) {
                        break;
                    }
                    open = 0.0;
                } else if (ok >= 0.5) {
                    qc = qk;
                    open = 1.0;
                    break;
                }
            }
            let moved = off || any(qc != clamp(q, vec2<f32>(SKY_SR_EDGE_IN), vec2<f32>(1.0 - SKY_SR_EDGE_IN)));
            if (!ground && !escaped) {
                // a pane's or a flank's ray off the frame runs low along the
                // street, where the frame cannot say what blocks it: the
                // probes. On the frame, what the camera sees along the ray's
                // direction stands for what the ray meets past the frame's
                // data (the facades across, the sky over them, no parallax):
                // wholly where that is open sky, `SKY_SR_FRAME_ENV` of it
                // over the probes elsewhere (the probes' dome is not the
                // frame's sky: a cut from clouds to flat blue in the glass)
                open = select(mix(SKY_SR_FRAME_ENV, 1.0, open) * sky_sr_edge(q, 0.15), 0.0, off);
            } else if (open > 0.0 && moved) {
                let rc = sky_sr_dir(qc);
                open = open * smoothstep(SKY_SR_OFF_FRAME.y, SKY_SR_OFF_FRAME.x, dot(r, rc));
                // the weather's dome by daylight (lk_sky_upper): toward the
                // CIE overcast gradient by its overcast weight, toward flat by
                // its isotropy; the night's glow on the deck is flat
                let cie = (1.0 + 2.0 * max(r.y, 0.0)) / (1.0 + 2.0 * max(rc.y, 0.0));
                gain = mix(clamp(mix(mix(1.0, cie, look.wx.x), 1.0, look.wx.y), SKY_SR_OFF_FRAME.z, SKY_SR_OFF_FRAME.w), 1.0, clamp(skyu.night.z, 0.0, 1.0));
            }
            q_sky = qc;
            sky_w = open;
        }
    }
    let w = hit_w + sky_w * (1.0 - hit_w);
    if (w <= 0.0) {
        return vec4<f32>(0.0);
    }
    sky_sr_hit = hit_w / w;
    // the lookups through the lobes (one call site: the lit pipelines stand
    // at Apple's compiler's limit): the hit through the surface's lobe and
    // the rings', the sky through the surface's
    var hit_c = vec3<f32>(0.0);
    var sky_c = vec3<f32>(0.0);
    for (var k = 0; k < 3; k = k + 1) {
        var wk = 0.0;
        var uv = h.xy;
        var sg = ang * contact;
        if (k == 0) {
            wk = select(0.0, 1.0 - ring, hit_w > 0.0);
        } else if (k == 1) {
            wk = select(0.0, ring, hit_w > 0.0);
            sg = ang_r * contact;
        } else {
            wk = select(0.0, 1.0, sky_w > 0.0);
            uv = q_sky;
            sg = ang;
        }
        if (wk <= 0.0) {
            continue;
        }
        let c = sky_sr_cone(uv, sg, j2) * wk;
        if (k < 2) {
            hit_c = hit_c + c;
        } else {
            sky_c = c * gain;
        }
    }
    var c = (hit_c * hit_w + sky_c * sky_w * (1.0 - hit_w)) / w;
// sf:HYBRID_REFLECT-
    if (iv_fl_hi) {
// sf:HYBRID_REFLECT+
    if (iv_fl_hi || (hyb_fl_hi && sky_streak_w < 0.5)) {
// sf:end
        // Keep vivid posters & marble reflections 1:1 linear while softly rolling off >1.85x
        // overhead louver glare so bright ceiling sheen reads satin without overpowering slides.
        let knee = 1.85 / max(look.key.w, 0.1);
        let cl = lk_luma(c);
        if (cl > knee) {
            c = c * ((knee + 0.48 * (cl - knee) / (1.0 + (cl - knee) / knee)) / max(cl, 1e-4));
        }
    }
// sf:UNIFIED_REFLECT-
    return vec4<f32>(c, w * fade);
// sf:end
// sf:UNIFIED_REFLECT+
    let ur_fade = select(1.0, 1.0 - smoothstep(45.0, 95.0, range), ur_non_glass_vert);
    return vec4<f32>(c, w * fade * ur_fade);
// sf:end
}

// ---- (`--lamp-streaks`, the reflect track; sky.rs `SkyOptions::lamp_streaks`;
// compiled out without SF_LAMP_STREAKS, and into the street's pipelines only;
// the gather's side is sky_lamp_streaks.wgsl) ----
// The cars' rear lamps streak on the wet street as the street lamps and
// headlamps do (`sky_cine_streaks`): the gather writes the rear lamps of the
// cars brightest at the eye as light records past the frame list's cap (a
// lens of the lamp's size, its intensity in the frame's light units, its
// lens's red at unit luminance, a cone round the car's rear axis) and appends
// their indices to the streak list, so the streak loop reflects them through
// the same film lobes with no other change to it (a loop that read them from
// a second place cost the city's opaque pass about a millisecond, compiled in
// and never run). With the switch off the gather appends none.
const SKY_LS_FULL: bool = SF_LAMP_STREAKS && SKY_CINE_FULL;
/// The rear lamps appended at most (two a car, sky_reflect.rs `LS_CARS`).
const SKY_LS_LAMPS: u32 = 12u;

/// (`--lamp-streaks`) The streak list's room past its own cap (0 off).
fn sky_ls_lamps() -> u32 {
    return select(0u, SKY_LS_LAMPS, SKY_LS_FULL);
}
