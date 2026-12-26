// ---- (`--car-sharp-reflections`, with `--car-rt-maps`; agents.rs `car_rt_glass_source`) A car
// window's own mirror ray, in place of its read of the car's traced map (agents_rt_maps.wgsl).
// The map is taken from the middle of the body at 3 degrees a texel, so every pane of a car showed
// the same few smeared texels, whatever stood in front of it. The ray starts on the pane. Only the
// glass list's pipeline holds this; the rest of the car keeps its maps and mirror pixels.

// The start over the pane (m), and a share of the distance to the eye for the depth's precision.
const AG_RT_PANE_BIAS_M: f32 = 0.035;
const AG_RT_PANE_BIAS_PER_M: f32 = 0.0008;

// sf:CAR_DAY_GLASS+
// (`--car-day-glass`) What is left of a window's daylight sky mix (agents_draw.wgsl `ag_dg_sky`) where
// its ray met something: the gaps in a tree's crown, and past the rays' range the share they fade by.
fn ag_dg_saw(gap: f32, dist: f32) -> f32 {
    return mix(1.0, gap, 1.0 - smoothstep(AG_RT_FULL_M, AG_RT_END_M, dist));
}

// sf:end
// rgb the light of what the ray met, a the share of open sky it saw, as the map holds them. `n` the
// pane's shading normal toward the eye. The car's traced copy is coarser than the drawn body, so
// the ray is taken up where it leaves the car's own box (agents_rt.wgsl `ag_rt_self_exit`).
// No branch on the hit: Apple's compiler has lost values a long fragment shader keeps across one
// (look_light.wgsl's coat, black specks). A miss is lit as a black point at the rays' reach and
// weighted out.
fn ag_rt_pane(in: AgOut, g: AgSurf, n: vec3<f32>, dist: f32) -> vec4<f32> {
    let d = ag_rt_above(reflect(-g.v, n), g.ng);
    let o = in.world + g.ng * (AG_RT_PANE_BIAS_M + dist * AG_RT_PANE_BIAS_PER_M);
    let h = rt_hit(o, d, ag_rt_self_exit(o, d, in.agent), AG_RT_REACH_M);
// sf:RT_REFINE-
    let rad = rt_hit_light(h, o, d, AG_RT_HIT_SKY, 2.0 * AG_RT_REACH_M);
// sf:RT_REFINE+
    let rad = rt_hit_light(h, o, d, AG_RT_HIT_SKY, 2.0 * AG_RT_REACH_M, 1.0);
// sf:end
    let gap = select(1.0, select(0.0, AG_RT_CROWN_GAP, (h.flags & RT_HF_FOLIAGE) != 0u), h.hit);
// sf:CAR_DAY_GLASS+
    ag_dg_open = select(1.0, ag_dg_saw(gap, dist), h.hit);
// sf:end
    let cap = AG_RT_MAX_WHITE / max(look.key.w, 0.15);
    return vec4<f32>(select(vec3<f32>(0.0), clamp(rad, vec3<f32>(0.0), vec3<f32>(cap)) * (1.0 - gap), h.hit), gap);
}
