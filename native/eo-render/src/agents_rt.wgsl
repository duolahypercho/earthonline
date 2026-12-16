// ---- (`--car-rt`; agents.rs `car_rt_source`, look.rs `ShaderFeatures::car_rt`) Traced
// reflections on the near cars' lacquer, glass and bare metal. Appended (with the traced
// scene, rt_scene.wgsl through `rt_scene::blend_trace_wgsl(3)`) only to the cars' own
// pipelines made for the switch (`AgentsGpu::enable_car_rt`); the agents' other pipelines,
// and every pipeline without the switch, never see it, so their output is as before.
//
// One ray per pixel against the scene's acceleration structure (the city's static cells,
// the far boxes, the traced cars, people, trees and props round the eye), sampled from the
// layer's own GGX lobe (visible normals, Dupuy and Benyoub 2023), shaded by the traced
// scene's own hit light (rt_scene.wgsl `rt_hit_light`: the sun with its shadow ray, the
// sky, the street's lamps at night) or, where it leaves the scene, the sky the layer read
// before. The result stands in for the environment the layer read before (look_light.wgsl:
// the sky, the ambient volume's occlusion and the screen-space trace), inside the same
// Fresnel, split-sum and occlusion terms, so the energy and the lobe are the layer's own:
// the trace replaces where the reflection comes from, not how much of it there is or how
// sharp it is (no roughness or specular is changed; an old car's dull, filmed lacquer stays
// as dull as it was).
//
// What reads it (agents.rs splices the calls in): before `look_light`, `ag_rt_prepare`
// traces for the fragment; inside it the lacquer's environment (`ag_rt_coat`) and the base
// layer's (`ag_rt_base`) take the trace, and the paint's base coat reads its environment
// across its own lobe (`ag_rt_base_env`).

// Full weight to this distance from the eye, none past the second (m): the cars a shot
// is about; past them the reflections as before.
const AG_RT_FULL_M: f32 = 30.0;
const AG_RT_END_M: f32 = 46.0;
// The ray leaves the surface this far along its normal, plus a share of the distance
// (the depth buffer's and the traced copy's precision), m; reach covers the opposing street
// canyon and nearby towers (`AG_RT_REACH_M`), with a compact secondary sun-shadow reach
// (`AG_RT_SHADOW_REACH_M`) and sky-light share (`AG_RT_HIT_SKY`).
const AG_RT_BIAS_M: f32 = 0.035;
const AG_RT_BIAS_PER_M: f32 = 0.0008;
const AG_RT_REACH_M: f32 = 200.0;
const AG_RT_SHADOW_REACH_M: f32 = 100.0;
const AG_RT_HIT_SKY: f32 = 0.72;
const AG_RT_CROWN_GAP: f32 = 0.35;
// The traced copy of a car is its simpler body (agents.rs `build_vehicle_rt_library`:
// LOD 1), not the one drawn: starting the hardware ray query past the car's own OBB exit
// (plus this margin for the copy's lag behind a moving car) skips self-hits in one traversal.
const AG_RT_SELF_MARGIN_M: f32 = 0.2;
// Bare metal (chrome trim, a lamp's reflector bowl, a polished wheel) traces its own
// layer when it is this smooth; rougher, its environment as before.
const AG_RT_METAL_ROUGH: f32 = 0.26;
// The traced radiance held under this many times the exposure's white (as the glass's
// traced reflection, look.rs `BLEND_GLASS_RT_HOOK`): no sun-glint fireflies.
const AG_RT_MAX_WHITE: f32 = 32.0;

// What the fragment traced: 0 nothing (the reflections as before), 1 the lacquer over
// the paint, 2 thin glass, 3 bare metal; the weight (distance fade), whether the ray hit
// the scene, and the hit's radiance.
var<private> ag_rt_mode: u32 = 0u;
var<private> ag_rt_w: f32 = 0.0;
var<private> ag_rt_hit: bool = false;
var<private> ag_rt_sky_share: f32 = 1.0;
var<private> ag_rt_rad: vec3<f32> = vec3<f32>(0.0);

// Analytical exit distance past the shaded car's own traced LOD 1 proxy box in car-local
// space (box extents match `AgModel` wheels + `AG_RT_FLANK_M` + `AG_RT_SELF_MARGIN_M`, with
// the bottom slab kept slightly above tyre ground contact so downward door/bumper rays still
// reflect the street right beside the car). Starting `rt_hit` at `tmin = max(0.04, t_exit)`
// avoids self-hits against the car's own LOD 1 shell in a single BVH traversal while keeping
// adjacent cars in the next lane, pedestrians, trees, buildings, and asphalt outside the box.
const AG_RT_FLANK_M: f32 = 0.2;

fn ag_rt_self_exit(o: vec3<f32>, d: vec3<f32>, agent: u32) -> f32 {
    let a = ag_agents[agent];
    let md = ag_models[a.model];
    let sc = max(a.scale, 1e-3);
    let iq = vec4<f32>(-a.rot.xyz, a.rot.w);
    let q = ag_rotate(iq, o - a.pos) / sc - md.center;
    let qd = ag_rotate(iq, d);
    var hx = 0.0;
    var low = md.center.y;
    for (var i = 0u; i < 4u; i = i + 1u) {
        hx = max(hx, abs(md.wheel[i].x - md.center.x));
        low = min(low, md.wheel[i].y - md.wheel_radius);
    }
    var bmin: vec3<f32>;
    var bmax: vec3<f32>;
    if (hx < 0.3 || md.wheel_radius <= 0.0) {
        let r = md.radius + AG_RT_SELF_MARGIN_M;
        bmin = vec3<f32>(-r, max(-r, low - md.center.y + 0.02), -r);
        bmax = vec3<f32>(r);
    } else {
        let hx0 = hx + AG_RT_FLANK_M;
        let hy = max(md.center.y - low, 0.3);
        let hz0 = sqrt(max(md.radius * md.radius - hx0 * hx0 - hy * hy, 0.25));
        let bx = hx0 + AG_RT_SELF_MARGIN_M;
        let bz = hz0 + AG_RT_SELF_MARGIN_M;
        bmin = vec3<f32>(-bx, -(hy - 0.02), -bz);
        bmax = vec3<f32>(bx, hy + AG_RT_SELF_MARGIN_M, bz);
    }
    if (any(q <= bmin) || any(q >= bmax)) {
        return 0.04;
    }
    var t_exit = 1e6;
    if (abs(qd.x) > 1e-5) {
        t_exit = min(t_exit, (select(bmin.x, bmax.x, qd.x > 0.0) - q.x) / qd.x);
    }
    if (abs(qd.y) > 1e-5) {
        t_exit = min(t_exit, (select(bmin.y, bmax.y, qd.y > 0.0) - q.y) / qd.y);
    }
    if (abs(qd.z) > 1e-5) {
        t_exit = min(t_exit, (select(bmin.z, bmax.z, qd.z > 0.0) - q.z) / qd.z);
    }
    return max(t_exit * sc, 0.04);
}

// Before look_light: the car's layer that mirrors (the lacquer over paint, thin glass, a
// smooth bare metal), traced once with a SIMD-coherent mirror ray past the car's own OBB;
// nothing on backfaces (interior window sides seen through the cabin), rougher surfaces,
// past the range, or in a probe face.
fn ag_rt_prepare(in: AgOut, g: AgSurf, k: AgCar, paint: bool) {
    ag_rt_mode = 0u;
    if (frame.copy_step.z > 0.5) {
        return;
    }
    // `agents.rs` renders vehicles with `cull_mode: None`; skip geometric backfaces so
    // far-side cabin glass viewed through the windshield and hollow undersides never trace.
    if (dot(g.ng, g.v) <= 0.0) {
        return;
    }
    let dist = distance(in.world, look.cam_pos.xyz);
    var w = 1.0 - smoothstep(AG_RT_FULL_M, AG_RT_END_M, dist);
    if (w <= 0.0) {
        return;
    }
    var mode = 0u;
    // the layer's normal and roughness: the lacquer and the glass on the body's own
    // normal (as look_light lays their coat), bare metal on its shading normal.
    var nl = g.n;
    var rough = sky_coat_rough;
    if (paint && sky_coat > 0.0) {
        mode = 1u;
        // Preserve authentic factory polyurethane clearcoat gloss (`0.028..0.055`) on clean
        // body panels while keeping weathered/filmed or failed-lacquer cars naturally dull.
        let clean_k = 1.0 - smoothstep(0.14, 0.24, rough);
        sky_coat_rough = mix(rough, min(rough * 0.52, 0.055), clean_k * w);
        sky_coat = mix(sky_coat, max(sky_coat, 0.90), clean_k * w * smoothstep(0.35, 0.75, sky_coat));
        rough = sky_coat_rough;
        w = w * (1.0 - smoothstep(0.18, 0.34, rough));
    } else if (k.glass && k.role != AG_ROLE_LENS) {
        mode = 2u;
        rough = g.s.rough;
    } else if ((k.role == AG_ROLE_CHROME || k.role == AG_ROLE_REFLECTOR || k.role == AG_ROLE_WHEEL || k.role == AG_ROLE_BADGE) && g.s.metal > 0.5 && g.s.rough < AG_RT_METAL_ROUGH) {
        mode = 3u;
        nl = g.s.n;
        rough = g.s.rough;
        w = w * (1.0 - smoothstep(0.10, AG_RT_METAL_ROUGH, rough));
    }
    if (mode == 0u || w <= 0.0) {
        return;
    }
    let v = g.v;
    let ng = g.ng;
    if (dot(nl, v) < 0.0) {
        nl = -nl;
    }
    // Coherent mirror ray (matching `BLEND_GLASS_RT_HOOK`): preserves SIMD BVH coherence on
    // Metal RT cores and avoids un-denoised 1-spp forward speckle on curved vehicle panels.
    var d = reflect(-v, nl);
    // never under the surface it leaves (a sample past the horizon bent back over it)
    let dn = dot(d, ng);
    if (dn < 0.02) {
        d = normalize(d + ng * (0.02 - dn));
    }
    var o = in.world + ng * (AG_RT_BIAS_M + dist * AG_RT_BIAS_PER_M);
    var tmin = ag_rt_self_exit(o, d, in.agent);
    // WORKSHOP_MIRROR. The cabin mirror looks through the rear pane,
    // which the vehicle BVH models as opaque. Continue the same ray from
    // outside the vehicle bounds. Side mirrors retain their close view.
    if (g.m.layer == -7 && mode == 3u) {
        let a = ag_agents[in.agent];
        let md = ag_models[a.model];
        if (abs(in.local.x - md.center.x) < 0.5 * abs(md.wheel[0].x - md.wheel[1].x)) {
            let q = o - (a.pos + ag_rotate(a.rot, md.center * a.scale));
            let r = md.radius * a.scale;
            let b = dot(q, d);
            let exit_m = sqrt(max(0., b*b + r*r - dot(q, q))) - b;
            o += d * max(0., exit_m);
            tmin = 0.005;
        }
    }
    let h = rt_hit(o, d, tmin, AG_RT_REACH_M);
    var rad = vec3<f32>(0.0);
    var sky_share = 1.0;
    if (h.hit) {
// sf:RT_REFINE-
        rad = rt_hit_light(h, o, d, AG_RT_HIT_SKY, AG_RT_SHADOW_REACH_M);
// sf:RT_REFINE+
        rad = rt_hit_light(h, o, d, AG_RT_HIT_SKY, AG_RT_SHADOW_REACH_M, 1.0);
// sf:end
        sky_share = select(0.0, AG_RT_CROWN_GAP, (h.flags & RT_HF_FOLIAGE) != 0u);
        rad = rad * (1.0 - sky_share);
    }
    let cap = AG_RT_MAX_WHITE / max(look.key.w, 0.15);
    ag_rt_rad = clamp(max(rad, vec3<f32>(0.0)), vec3<f32>(0.0), vec3<f32>(cap));
    ag_rt_hit = h.hit;
    ag_rt_sky_share = sky_share;
    ag_rt_w = w;
    ag_rt_mode = mode;
}

// The base coat's environment read across its own lobe (paint, inside look_light before the
// environment's scale and the ambient volume's occlusion): look_light reads the paint's base
// (flake in a binder, roughness 0.3 or more: GGX alpha 0.09 or more) at its mirror direction
// alone, the physical sky's horizon a few degrees wide over it (look_light.wgsl
// `lk_phys_sky`), so the horizon lay across a car's flanks as a hard band, broken into
// blotches wherever the body's normals ripple. Here the same environment is averaged over
// the lobe's spread in elevation (five taps, binomial weights, at multiples of a sigma that
// is this share of alpha: the reflected GGX lobe's half-width at half maximum is about 1.3
// alpha radians, its tail longer), as a prefiltered environment map would give it; the
// lobe, the Fresnel and the energy are the base's own.
const AG_RT_BASE_SIGMA: f32 = 1.3;

fn ag_rt_env(d: vec3<f32>, sharp: f32) -> vec3<f32> {
    return mix(lk_sh(d) / LK_PI, lk_sky_spec(d, lk_sky_sample(d)), sharp);
}

fn ag_rt_base_env(rad: vec3<f32>, r: vec3<f32>, rough: f32) -> vec3<f32> {
    if (ag_rt_mode != 1u) {
        return rad;
    }
    let sharp = 1.0 - lk_smooth(0.15, 0.5, rough);
    if (sharp <= 0.0) {
        return rad;
    }
    let sigma = AG_RT_BASE_SIGMA * rough * rough;
    var acc = ag_rt_env(r, sharp) * 0.375;
    for (var k = 1; k <= 2; k = k + 1) {
        let o = f32(k) * sigma;
        let wk = select(0.25, 0.0625, k == 2);
        acc = acc + (ag_rt_env(normalize(r + vec3<f32>(0.0, o, 0.0)), sharp) + ag_rt_env(normalize(r - vec3<f32>(0.0, o, 0.0)), sharp)) * wk;
    }
    return mix(rad, acc, ag_rt_w);
}

// Inside look_light: the lacquer's environment (`orig`, the sky or the ambient volume's
// occluder with the screen-space trace over it) as the trace found it: the hit's light, or
// the open sky (`sky`, the lacquer's sky read without the volume's occlusion) where the ray
// left the scene.
fn ag_rt_coat(orig: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    if (ag_rt_mode != 1u && ag_rt_mode != 2u) {
        return orig;
    }
    let traced = ag_rt_rad + sky * ag_rt_sky_share;
    return mix(orig, traced, ag_rt_w);
}

// Traced clearcoat already resolves true 3D building/canyon occlusion via BVH traversal;
// avoid double-occluding it with diffuse canyon `ao` (matching `ag_rt_base` on glass).
fn ag_rt_coat_occ(orig: f32, so: f32) -> f32 {
    if (ag_rt_mode != 1u) {
        return orig;
    }
    return mix(orig, glass_trace_occ(so), ag_rt_w);
}

// Automotive polyurethane clearcoat Fresnel F0 (~0.054, IOR 1.60) on traced car paint.
fn ag_rt_coat_f0() -> f32 {
    if (ag_rt_mode != 1u) {
        return 0.04;
    }
    return mix(0.04, 0.054, ag_rt_w);
}

// Inside look_light: the base layer's indirect specular `orig` (look_light `sky_sr_spec`:
// the environment `rad_e` with the screen-space trace over it, through the split sum `fss`
// under the occlusion `so`). Thin glass and bare metal: the trace in the environment's
// place (the open sky `sky` where it left the scene), under the occlusion the traced glass
// keeps (look.rs `BLEND_GLASS_RT_HOOK`). Paint: the base coat (flake in a binder, its lobe
// at 0.3 or rougher) reads its environment without the screen-space trace, which was
// marched at the lacquer's sharp lobe on the body's normal and laid over the rough base as
// sharp, broken patches; the lacquer over it carries the sharp reflection.
fn ag_rt_base(orig: vec3<f32>, sky: vec3<f32>, rad_e: vec3<f32>, fss: vec3<f32>, so: f32) -> vec3<f32> {
    let traced_env = ag_rt_rad + sky * ag_rt_sky_share;
    if (ag_rt_mode == 2u || ag_rt_mode == 3u) {
        let traced = traced_env * fss * glass_trace_occ(so);
        return mix(orig, traced, ag_rt_w);
    }
    if (ag_rt_mode == 1u) {
        return mix(orig, sky_sr_spec(rad_e, vec4<f32>(0.0), fss, so), ag_rt_w);
    }
    return orig;
}
