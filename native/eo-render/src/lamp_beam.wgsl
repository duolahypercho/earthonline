// (`--car-lights`, lamp_beams.rs) The one beam of a car's headlamp, spliced at each
// module's `// car-beam-fns` line, so the road, walls, people, fog and wet streaks
// all take the same cut-off and hot spot.

/// The beam's candela `dep` deg below the horizontal and `h` deg right of the heading,
/// over the low beam's peak.
fn car_beam(dep: f32, h: f32, high: bool) -> f32 {
    let v = -dep;
    let a = select(CAR_BEAM_LOW_0, CAR_BEAM_HIGH_0, high);
    let b = select(CAR_BEAM_LOW_1, CAR_BEAM_HIGH_1, high);
    let c = select(CAR_BEAM_LOW_2, CAR_BEAM_HIGH_2, high);
    let x = vec3<f32>((h - a.y) / a.z, (h - b.y) / b.z, (h - c.y) / c.z);
    let y = vec3<f32>((v - a.w) / select(CAR_BEAM_LOW_0_SV, CAR_BEAM_HIGH_0_SV, high), (v - b.w) / select(CAR_BEAM_LOW_1_SV, CAR_BEAM_HIGH_1_SV, high), (v - c.w) / select(CAR_BEAM_LOW_2_SV, CAR_BEAM_HIGH_2_SV, high));
    var cd = dot(vec3<f32>(a.x, b.x, c.x), exp(-(x * x + y * y)));
    if (!high) {
        let cut = mix(CAR_BEAM_CUT.x, CAR_BEAM_CUT.y, smoothstep(CAR_BEAM_CUT.z, CAR_BEAM_CUT.w, h));
        let under = 1.0 - smoothstep(cut - CAR_BEAM_CUT_HALF, cut + CAR_BEAM_CUT_HALF, v);
        let near = CAR_BEAM_FORE.y / max(dep, CAR_BEAM_FORE.y);
        let fh = h / CAR_BEAM_FORE.z;
        cd += CAR_BEAM_FORE.x * near * near * smoothstep(2.0, 4.0, dep) * exp(-fh * fh);
        let gh = h / CAR_BEAM_GLARE.w;
        let glare = mix(CAR_BEAM_GLARE.x, CAR_BEAM_GLARE.y, smoothstep(-0.5, 1.0, h)) * exp(-max(v, 0.0) / CAR_BEAM_GLARE.z - gh * gh) + CAR_BEAM_STRAY;
        cd = mix(glare, cd, under);
    }
    return cd / CAR_BEAM_UNIT_CD;
}

/// `car_beam` toward a point: `l` the unit direction from the point to the lamp; `axis`,
/// the cone's cosines and `size` (1: high beam) are the headlamp's frame light's (its
/// struct differs between the modules). The cone only ends the beam. `dist` (m): inside
/// `CAR_BEAM_NEAR_M` the lamp is no point source, so its inverse square is held
/// (lamp_beams.rs `NEAR_HOLD_M`).
fn car_beam_toward(l: vec3<f32>, axis: vec3<f32>, cos_outer: f32, cos_inner: f32, size: f32, dist: f32) -> f32 {
    let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
    let ha = normalize(vec2<f32>(axis.x, axis.z) + vec2<f32>(1e-6, 0.0));
    let right = vec2<f32>(-ha.y, ha.x);
    let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
    let h = atan2(dot(hl, right), dot(hl, ha)) * 57.29578;
    let near = clamp(max(dist, 0.4) / CAR_BEAM_NEAR_M, 0.0, 1.0);
    return car_beam(dep, h, size > 0.5) * smoothstep(cos_outer, cos_inner, dot(hl, ha)) * near * near;
}

/// The share a car's tail and plate lamps are on: `night` for a car no driver works, else
/// the switch (bit 23 side lamps or beams, bit 28 automatic with the night).
fn ag_car_side_on(flags: u32, night: f32) -> f32 {
    if ((flags & 0x100000u) == 0u) {
        return night;
    }
    return select(0.0, 1.0, (flags & 0x800000u) != 0u || ((flags & 0x10000000u) != 0u && night > 0.5));
}

/// 0 for a broken lamp (bits 24 to 27: front left, front right, rear left, rear right).
fn ag_car_lamp_whole(flags: u32, front: bool, local_x: f32) -> f32 {
    let bit = select(26u, 24u, front) + select(1u, 0u, local_x > 0.0);
    return select(1.0, 0.0, (flags & (1u << bit)) != 0u);
}

/// The share of its lamp's luminance a clear front cover scatters at the eye: a new lens
/// passes its optics' light and glows faintly round them (0.05 drew one flat white patch).
fn car_cover_fill() -> f32 {
    return 0.008;
}

/// The cosine a headlamp's light takes on the road: near the lamp's own line of sight the
/// rough asphalt sends it back (lamp_beams.rs `ROAD_RL`, `road_cos`), from the side it is
/// the geometric cosine again. `nl` that cosine, `cos_vl` between eye and lamp.
fn car_road_retro(nl: f32, cos_vl: f32) -> f32 {
    return nl + max(CAR_ROAD_BACK - nl, 0.0) * smoothstep(CAR_RETRO_COS.x, CAR_RETRO_COS.y, cos_vl);
}
