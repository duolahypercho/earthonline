// ---- (`--car-rt-maps`, with `--car-rt`; agents.rs `car_rt_maps_source`, `car_rt_maps`) Traced
// reflections on the near cars' lacquer, base coat, glass and bare metal — read purely from each
// car's per-frame octahedral RT map (agents_car_rt.rs, agents_rt_probe.wgsl) with zero fragment-
// shader ray queries (`wgpu_ray_query` stays confined to the coherent compute probe pass, keeping
// full register occupancy in the vehicle draw passes). Appended only to the cars' own pipelines
// made for the switch (`AgentsGpu::enable_car_rt`), in place of agents_rt.wgsl (`--car-rt`
// without `--car-rt-maps`); every pipeline without the switch never sees it.
//
// What the reflections are made of: the traced scene (the city's static cells, the far
// boxes, the traced cars, people, trees and props round the eye), lit by its own hit light
// (rt_scene.wgsl `rt_hit_light`: the sun with its shadow ray, the sky, the street's lamps at
// night), and where a ray leaves the scene the sky the layer read before. It stands in for
// the environment the layer read before (look_light.wgsl: the sky, the ambient volume's
// occlusion and the screen-space trace laid over it), inside the same Fresnel, split-sum and
// occlusion terms, so the energy and the lobe are the layer's own: no roughness or specular
// is changed, and an old car's dull, filmed lacquer stays as dull as it was.
//
// What it replaces, and why (the diagnosis, cards 2, 3 and 7a with each term off): the cars
// never read the viewer's cube probe (their group 0 binds stand-ins, look.rs
// `city_shader_source_variant_probes`); their environment is the analytic sky with its
// horizon a few degrees wide, under the ambient plane's coarse occlusion, and, laid over it
// at the lacquer's sharp lobe on the body's normal, the screen-space trace. That trace finds
// the street and the facades only where they are on screen and breaks off at every hole and
// screen edge; on the bodies' rippled normals it is the camouflage blotches and the vertical
// streaks (with it off, a milder band remains: the sky's horizon across the flanks). Where it
// darkened the canyon's cars it was the only occlusion they had: without it, and no trace in
// its place, a dark car turns pale under a golden sky. A sharp ray per pixel in its place
// mirrors the rippled normals as warped, liquid-looking images and, sampled from the lobe,
// leaves the paint speckled under this resolve.
//
// So, by layer:
//   - the paint (the lacquer and the base coat under it): the car's own traced environment
//     map (agents_car_rt.rs, agents_rt_probe.wgsl: from the middle of its body, ~3 degrees a
//     texel, and its 4 x 4 means for the rough base), read along each layer's reflection:
//     the street, the facades, the sky and the cars round it, smooth at the map's texel, so
//     a rippled panel bends a clean image instead of breaking it;
//   - thin glass (flat panes, clean normals) and smooth bare metal (chrome, a reflector bowl,
//     a polished wheel): one ray per pixel along the mirror direction (deterministic; the
//     frame's jitter anti-aliases it as it does every edge), bare metal keeping part of its
//     old environment as it roughens.

// Full weight to this distance from the eye, none past the second (m): the cars a shot
// is about; past them the reflections as before (agents_car_rt.rs `RANGE_M`).
const AG_RT_FULL_M: f32 = 40.0;
const AG_RT_END_M: f32 = 60.0;
// Bare metal (chrome trim, a lamp's reflector bowl, a polished wheel) reads the probe map
// when it is this smooth; from the first roughness on, half its old environment comes back
// by the second and its sample blends toward the coarse map.
const AG_RT_METAL_ROUGH: f32 = 0.3;
const AG_RT_METAL_SHARP: f32 = 0.1;
// The base coat reads the fine map, and the coarse one (4 x 4 texels' means: ~13 degrees)
// as its lobe widens across these roughnesses (GGX 0.2: half width at half maximum ~3
// degrees, a fine texel; 0.45: ~15 degrees, a coarse one).
const AG_RT_BASE_FINE: f32 = 0.2;
const AG_RT_BASE_COARSE: f32 = 0.45;

fn ag_rt_above(d: vec3<f32>, ng: vec3<f32>) -> vec3<f32> {
    let dn = dot(d, ng);
    if (dn < 0.02) {
        return normalize(d + ng * (0.02 - dn));
    }
    return d;
}

fn ag_rt_oct(d: vec3<f32>) -> vec2<f32> {
    var p = d.xz / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    if (d.y < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    }
    return p;
}

// (agents_car_rt.rs `CarProbes`) which map an agent has (`AG_RT_NONE`: none), the maps.
@group(2) @binding(6) var ag_rt_slots: texture_2d<u32>;
@group(2) @binding(7) var ag_rt_hi: texture_2d<f32>;
@group(2) @binding(8) var ag_rt_lo: texture_2d<f32>;

// What the fragment traced: 0 nothing (the reflections as before), 1 the paint (its map),
// 2 thin glass, 3 bare metal; the weight (distance fade).
var<private> ag_rt_mode: u32 = 0u;
var<private> ag_rt_w: f32 = 0.0;
// Glass and bare metal: the ray's hit light and the share of the sky it saw.
var<private> ag_rt_rad: vec3<f32> = vec3<f32>(0.0);
var<private> ag_rt_sky: f32 = 1.0;
// Paint: the map along the lacquer's reflection and along the base coat's (rgb the hits'
// light, a the sky's share).
var<private> ag_rt_coat_map: vec4<f32> = vec4<f32>(0.0);
var<private> ag_rt_base_map: vec4<f32> = vec4<f32>(0.0);

fn ag_rt_slot(agent: u32) -> u32 {
    return textureLoad(ag_rt_slots, vec2<u32>(agent % AG_RT_MAP_W, agent / AG_RT_MAP_W), 0).r;
}

// A map read along `d`, bilinear between its texels (held inside the map: its folds lie
// in the lower hemisphere, toward the street).
fn ag_rt_map_hi(slot: u32, d: vec3<f32>) -> vec4<f32> {
    let f = (ag_rt_oct(d) * 0.5 + vec2<f32>(0.5)) * f32(AG_RT_HI) - vec2<f32>(0.5);
    let i = floor(f);
    let t = f - i;
    let o = vec2<i32>(vec2<u32>(slot % AG_RT_COLS, slot / AG_RT_COLS) * AG_RT_HI);
    let a = clamp(vec2<i32>(i), vec2<i32>(0), vec2<i32>(i32(AG_RT_HI) - 1)) + o;
    let b = clamp(vec2<i32>(i) + vec2<i32>(1), vec2<i32>(0), vec2<i32>(i32(AG_RT_HI) - 1)) + o;
    let v0 = mix(textureLoad(ag_rt_hi, vec2<i32>(a.x, a.y), 0), textureLoad(ag_rt_hi, vec2<i32>(b.x, a.y), 0), t.x);
    let v1 = mix(textureLoad(ag_rt_hi, vec2<i32>(a.x, b.y), 0), textureLoad(ag_rt_hi, vec2<i32>(b.x, b.y), 0), t.x);
    return mix(v0, v1, t.y);
}

fn ag_rt_map_lo(slot: u32, d: vec3<f32>) -> vec4<f32> {
    let f = (ag_rt_oct(d) * 0.5 + vec2<f32>(0.5)) * f32(AG_RT_LO) - vec2<f32>(0.5);
    let i = floor(f);
    let t = f - i;
    let o = vec2<i32>(vec2<u32>(slot % AG_RT_COLS, slot / AG_RT_COLS) * AG_RT_LO);
    let a = clamp(vec2<i32>(i), vec2<i32>(0), vec2<i32>(i32(AG_RT_LO) - 1)) + o;
    let b = clamp(vec2<i32>(i) + vec2<i32>(1), vec2<i32>(0), vec2<i32>(i32(AG_RT_LO) - 1)) + o;
    let v0 = mix(textureLoad(ag_rt_lo, vec2<i32>(a.x, a.y), 0), textureLoad(ag_rt_lo, vec2<i32>(b.x, a.y), 0), t.x);
    let v1 = mix(textureLoad(ag_rt_lo, vec2<i32>(a.x, b.y), 0), textureLoad(ag_rt_lo, vec2<i32>(b.x, b.y), 0), t.x);
    return mix(v0, v1, t.y);
}

// Before look_light: sample the car's traced octahedral map for paint lacquer/base coat,
// thin glass, and smooth bare metal (zero per-fragment ray queries).
fn ag_rt_prepare(in: AgOut, g: AgSurf, k: AgCar, paint: bool) {
    // Seen from inside its own car a pane's inner face mirrors the dark cabin, not the street or the
    // sky: a ray or a map from there skips the car and finds the lit houses (grey shards on the glass).
    // The dash's faint reflection by day is the windscreen's (car_windscreen.wgsl). No ray is traced.
// sf:CAR_GLASS&CAR_DAY_GLASS+
    if (k.glass && k.role != AG_ROLE_LENS && ag_cg_eye_inside(ag_agents[in.agent])) {
        ag_dg_open *= 0.0; // (nor the day's open-sky mix)
        ag_rt_rad = vec3<f32>(0.0);
        ag_rt_sky = 0.0;
        ag_rt_w = 1.0;
        ag_rt_mode = 2u;
        return;
    }
// sf:CAR_GLASS&!CAR_DAY_GLASS+
    if (k.glass && k.role != AG_ROLE_LENS && ag_cg_eye_inside(ag_agents[in.agent])) {
        ag_rt_rad = vec3<f32>(0.0);
        ag_rt_sky = 0.0;
        ag_rt_w = 1.0;
        ag_rt_mode = 2u;
        return;
    }
// sf:end
    ag_rt_mode = 0u;
    if (frame.copy_step.z > 0.5) {
        return;
    }
    let dist = distance(in.world, look.cam_pos.xyz);
    let w = 1.0 - smoothstep(AG_RT_FULL_M, AG_RT_END_M, dist);
    if (w <= 0.0) {
        return;
    }
    let slot = ag_rt_slot(in.agent);
    if (slot >= AG_RT_SLOTS) {
        return;
    }
    let v = g.v;
    var ng = g.n;
    if (dot(ng, v) < 0.0) {
        ng = -ng;
    }
    if (paint) {
        // the lacquer on the body's own normal (as look_light lays it), the base coat on
        // its shading normal, both kept over the body's horizon.
        var nb = g.s.n;
        if (dot(nb, v) < 0.0) {
            nb = -nb;
        }
        if (sky_coat > 0.0) {
            let clean_k = 1.0 - smoothstep(0.14, 0.24, sky_coat_rough);
            sky_coat_rough = mix(sky_coat_rough, min(sky_coat_rough * 0.52, 0.055), clean_k * w);
            sky_coat = mix(sky_coat, max(sky_coat, 0.90), clean_k * w * smoothstep(0.35, 0.75, sky_coat));
        }
        ag_rt_coat_map = ag_rt_map_hi(slot, ag_rt_above(reflect(-v, ng), ng));
        let rb = ag_rt_above(reflect(-v, nb), ng);
        ag_rt_base_map = mix(ag_rt_map_hi(slot, rb), ag_rt_map_lo(slot, rb), lk_smooth(AG_RT_BASE_FINE, AG_RT_BASE_COARSE, g.s.rough));
        ag_rt_w = w;
        ag_rt_mode = 1u;
        return;
    }
    if (k.glass && k.role != AG_ROLE_LENS) {
        // Skip interior-facing cabin glass backfaces viewed through the opposite window.
        if (dot(g.ng, v) <= 0.0) {
            return;
        }
        let s = ag_rt_map_hi(slot, ag_rt_above(reflect(-v, ng), ng));
        ag_rt_rad = s.rgb;
        ag_rt_sky = s.a;
        ag_rt_w = w;
        ag_rt_mode = 2u;
        return;
    }
    if ((k.role == AG_ROLE_CHROME || k.role == AG_ROLE_REFLECTOR || k.role == AG_ROLE_WHEEL || k.role == AG_ROLE_BADGE) && g.s.metal > 0.5 && g.s.rough < AG_RT_METAL_ROUGH) {
        var nl = g.s.n;
        if (dot(nl, v) < 0.0) {
            nl = -nl;
        }
        let rm = ag_rt_above(reflect(-v, nl), ng);
        let s = mix(ag_rt_map_hi(slot, rm), ag_rt_map_lo(slot, rm), lk_smooth(AG_RT_METAL_SHARP, AG_RT_METAL_ROUGH, g.s.rough));
        ag_rt_rad = s.rgb;
        ag_rt_sky = s.a;
        ag_rt_w = w;
        ag_rt_mode = 3u;
    }
}

// Inside look_light: the lacquer's environment (`orig`, the sky or the ambient volume's
// occluder with the screen-space trace over it) as the map or the ray found it: the hits'
// light, and the open sky (`sky`, the lacquer's sky read without the volume's occlusion)
// for the share of it that was sky.
fn ag_rt_coat(orig: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    if (ag_rt_mode == 1u) {
        return mix(orig, ag_rt_coat_map.rgb + sky * ag_rt_coat_map.a, ag_rt_w);
    }
    if (ag_rt_mode == 2u) {
        return mix(orig, ag_rt_rad + sky * ag_rt_sky, ag_rt_w);
    }
    return orig;
}

fn ag_rt_coat_occ(orig: f32, so: f32) -> f32 {
    if (ag_rt_mode != 1u) {
        return orig;
    }
    return mix(orig, glass_trace_occ(so), ag_rt_w);
}

fn ag_rt_coat_f0() -> f32 {
    if (ag_rt_mode != 1u) {
        return 0.04;
    }
    return mix(0.04, 0.054, ag_rt_w);
}

// Inside look_light: the base layer's indirect specular `orig` (look_light `sky_sr_spec`:
// the environment with the screen-space trace over it, through the split sum `fss` under
// the occlusion `so`) from the map or the ray, under the occlusion the traced glass keeps
// (look.rs `BLEND_GLASS_RT_HOOK`), the open sky `sky` (the layer's own along its reflection,
// before the volume's occlusion) for the share of it that was sky.
fn ag_rt_base(orig: vec3<f32>, sky: vec3<f32>, rough: f32, fss: vec3<f32>, so: f32) -> vec3<f32> {
    let occ = glass_trace_occ(so);
    if (ag_rt_mode == 1u) {
        return mix(orig, (ag_rt_base_map.rgb + sky * ag_rt_base_map.a) * fss * occ, ag_rt_w);
    }
    if (ag_rt_mode == 2u) {
        return mix(orig, (ag_rt_rad + sky * ag_rt_sky) * fss * occ, ag_rt_w);
    }
    if (ag_rt_mode == 3u) {
        let keep = 0.5 * smoothstep(AG_RT_METAL_SHARP, AG_RT_METAL_ROUGH, rough);
        return mix(orig, (ag_rt_rad + sky * ag_rt_sky) * fss * occ, ag_rt_w * (1.0 - keep));
    }
    return orig;
}
