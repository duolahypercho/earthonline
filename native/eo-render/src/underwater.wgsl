// Submerged radiance is composed from the opaque scene before the sea, so
// air fog, rain sprites and the above-water mirror cannot obscure the view.
// Use the ordinary display transform after transport through the water.
struct UwView {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) level: f32,
    @location(1) @interpolate(flat) tilt: vec2<f32>,
    @location(2) @interpolate(flat) atmo_gain: f32,
    @location(3) @interpolate(flat) exposure: vec3<f32>,
    @location(4) to_near: vec3<f32>,
    // (`--dive-motes`) the swell's orbital sway of the water at the eye (m, x and z)
    @location(5) @interpolate(flat) sway: vec2<f32>,
    @location(6) @interpolate(flat) window_zenith: vec3f,
};

// Invert the horizontal choppiness for the point whose displaced position
// lies over the eye. Include the beach's breaking face and swash.
fn uw_height(xz: vec2<f32>, spacing: f32) -> f32 {
    let disp = w_displacement(xz, spacing, w_field_at(xz));
    let base = xz - disp.xz;
    return wu.grid.z + w_displacement(base, spacing, w_field_at(base)).y;
}

// Reconstruct a direction at reversed-Z far depth. At the reef the camera
// is kilometres from the origin but the near plane is centimetres away.
// Subtracting two near-coincident world positions quantizes adjacent pixels.
fn uw_relative_near(ndc: vec2f) -> vec3f {
    let far_h = wu.inv_view_proj * vec4f(ndc, 0., 1.);
    let direction = far_h.xyz - wu.cam.xyz * far_h.w;
    let near_w = wu.inv_view_proj[2].w + far_h.w;
    return direction / (dot(direction, wu.fwd.xyz) * near_w);
}

// In a perspective projection clip w is forward depth. Reconstruct its
// reciprocal directly. Subtracting two positions kilometres from the origin
// instead can move a nearby bed by a pixel and corrupt its normal.
fn uw_forward_depth(ndc: vec2f, pixel: vec2i) -> f32 {
    let z = textureLoad(w_depth, pixel, 0);
    if z <= 0.0 { return 1e9; }
    let inv_w = (wu.inv_view_proj * vec4f(ndc, z, 1.0)).w;
    return max(1.0 / max(inv_w, 1e-9), 1e-9 / z);
}

// Lightweight baseline exposure for default `--quality medium` (`!UW_OPTICS`):
// gently compensates downwelling attenuation so submerged views at -2..-6 m stay
// readable with natural coastal blue-green (Pacific) or estuarine green (Bay) cast.
fn uw_baseline_exposure(ocean: f32, depth: f32) -> vec3<f32> {
    let w = uw_water(ocean);
    let light = exp(-w.kd * depth);
    let lum = max(lk_luma(light), 0.14);
    let gain = clamp(pow(1.0 / lum, 0.58), 1.0, 4.8);
    let tint = mix(vec3<f32>(0.94, 1.02, 0.98), vec3<f32>(0.88, 1.02, 1.14), ocean);
    return tint * gain;
}

@vertex
fn uw_vs(@builtin(vertex_index) vi: u32) -> UwView {
    if UW_INLAND && wu.inland.y > 0.0 {
        let clip = vec4f(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0., 1.);
        let gain = w_atmo_gain();
        return UwView(clip, wu.inland.x, vec2f(0.), gain, uw_inland_meter(gain),
                      uw_relative_near(clip.xy), vec2f(0.), vec3f(0.));
    }
    let xz = wu.cam.xz;
    let spacing = wg_spacing(0.0, wu.fwd.w);
    w_expo_set(xz); // (iteration 2, exposure) the waves over the eye, as the surface's vertex
    let y = uw_height(xz, spacing);
    let slope = (vec2<f32>(uw_height(xz + vec2<f32>(spacing, 0.0), spacing),
                           uw_height(xz + vec2<f32>(0.0, spacing), spacing)) - y) / spacing;
    var out: UwView;
    out.clip = vec4<f32>(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0.0, 1.0);
    out.to_near = vec3f(0.);
    if UW_DIVE_DETAIL || UW_WAVE_OPTICS || UW_WATER_LINE { out.to_near = uw_relative_near(out.clip.xy); }
    // Across the near plane depth below the tangent wave is affine in screen XY.
    // If all four corners and the eye are well above the meniscus & near-plane seal band, every fragment would discard.
    let wet_margin = select(-0.001, -0.040, UW_MENISCUS);
    let d0_vs = y - wu.cam.y;
    let slope_eff = slope * mix(0.25, 1.0, smoothstep(-0.06, 0.03, d0_vs));
    if (wu.cam.y >= y - wet_margin) {
        var wet_corner = false;
        for (var k = 0u; k < 4u; k++) {
            let corner = vec2f(f32(k & 1u), f32(k >> 1u)) * 2.0 - 1.0;
            let h = wu.inv_view_proj * vec4f(corner, 1.0, 1.0);
            var delta = h.xyz / h.w - wu.cam.xyz;
            if UW_DIVE_DETAIL || UW_WAVE_OPTICS { delta = uw_relative_near(corner); }
            wet_corner = wet_corner || d0_vs - delta.y + dot(slope_eff, delta.xz) > wet_margin;
        }
        // (`--water-line`) a ripple can still cut the near plane within 0.6 m,
        // and a draining sheet covers a port that is already out
        if (UW_WATER_LINE && (d0_vs > -0.6 || wu.particles.z > 0.0)) { wet_corner = true; }
        if (!wet_corner) {out.clip = vec4f(0., 0., 0., 1.);}
    }
    out.level = y;
    out.tilt = slope;
    out.atmo_gain = w_atmo_gain();
    out.window_zenith = vec3f(0.0);
    if UW_CLEAR_WATER && W_PROFILES && !UW_RADIANCE {
        // At normal incidence the zenith is unchanged in direction. Use the
        // same sky and transmission as the ray through Snell's window.
        w_atmo_g = out.atmo_gain;
        out.window_zenith = w_atmo_dome(vec3f(0.0, 1.0, 0.0)) * ((1.0 - WO_F0) * WO_IOR * WO_IOR);
    }
    let ocean = wo_ocean_clarity(xz.x);
    out.exposure = select(uw_baseline_exposure(ocean, max(y - wu.cam.y, 0.0)), vec3<f32>(1.0), UW_OPTICS);
    if (UW_DEPTH_EXPOSURE) {
        // Open the camera for the downwelling light lost between the surface and eye.
        // Meter green-weighted luminance. Four stops of
        // travel preserve a dark deep field. At the interface the gain is exactly one.
        let cove = wo_cove(xz);
        let ext = mix(mix(WO_BAY_A + WO_BAY_S, WO_COAST_A + WO_COAST_S, ocean), WO_COVE_A + WO_COVE_S, cove);
        var depth = max(y - wu.cam.y, 0.0);
        if UW_DIVE_DAYLIGHT {
            // A passing crest at the camera cannot change the exposure of the whole reef.
            depth = mix(depth, max(wu.grid.z-wu.cam.y,0.), smoothstep(0.08,1.5,depth));
        }
        var light = exp(-(ext * mix(1.0, 0.63, cove)) * depth / 0.75);
        if (look.cove.y > 0.0 && cove > 0.0) {
            light = mix(light, exp(-ext * (wo_daylight_ratio(ext, look.cove.y) * depth)), cove);
        }
        if look.cove.z > 0.5 {
            light = exp(-wo_marine_kd(ocean,cove)*depth);
        }
        if W_PROFILES { light = exp(-uw_water(ocean).kd * depth); }
        let meter = max(lk_luma(light), mix(1.0 / 16.0, 1.0 / 5.0, cove));
        // Partial chromatic adaptation to the local illuminant. The view path
        // still carries its full spectral extinction and distance-dependent cast.
        let balance = clamp(sqrt(meter / max(light, vec3<f32>(0.015))), vec3<f32>(0.8), vec3<f32>(1.6));
        out.exposure = min(balance / meter, vec3<f32>(16.0));
        if UW_DIVE_DAYLIGHT {
            // The frame includes a brighter upper hemisphere, especially when looking up.
            let adaptation = mix(0.82, 0.58, smoothstep(-0.5, 0.65, wu.fwd.y));
            out.exposure = mix(vec3f(1.), balance, adaptation) / pow(meter, adaptation);
        }
        if UW_METER {
            // (the depth a passing crest does not move, as the daylight's above)
            out.exposure = uw_meter(ocean, mix(depth, max(wu.grid.z - wu.cam.y, 0.0), smoothstep(0.08, 1.5, depth)), wu.fwd.y, out.window_zenith);
        }
    }
    if UW_WATER_LINE {
        // one camera: the air's exposure at the surface, opening with depth
        out.exposure = mix(vec3f(1.0), out.exposure, smoothstep(0.0, 1.5, y - wu.cam.y));
    }
    out.sway = vec2f(0.);
    if UW_MOTES {
        // INFERRED: the water's sway at the eye is the surface's own horizontal
        // displacement over it (the swell's orbit, a 12-14 s swell hardly decays
        // over 5-15 m of water), its shorter waves' share falling with depth.
        out.sway = w_displacement(xz, spacing, w_field_at(xz)).xz * exp(-0.08 * max(y - wu.cam.y, 0.0));
    }
    return out;
}

// ---- (water-look) the light a diver sees: eo-water `dive` ----

// The water the eye is in: the bay's (eo-water `dive::BAY`, compiled in) to the
// open Pacific's (the uniform's `dive` rows, `--sea-clarity` or the constant
// coastal water) across the Gate. The radiance nodes blend geometrically.
struct UwWater {
    c: vec3<f32>,
    bb: vec3f,
    b: vec3<f32>,
    kd: vec3<f32>,
    nadir: vec3<f32>,
    horizon: vec3<f32>,
    zenith: vec3<f32>,
};

fn uw_water(ocean: f32) -> UwWater {
    var w: UwWater;
    w.c = mix(UW_BAY_C, wu.dive[0].xyz, ocean);
    w.b = mix(UW_BAY_B, wu.dive[1].xyz, ocean);
    w.kd = mix(UW_BAY_KD, wu.dive[2].xyz, ocean);
    let lo = vec3f(1e-6);
    w.nadir = exp(mix(log(UW_BAY_LN), log(max(wu.dive[3].xyz, lo)), ocean));
    w.horizon = exp(mix(log(UW_BAY_LH), log(max(wu.dive[4].xyz, lo)), ocean));
    w.zenith = exp(mix(log(UW_BAY_LZ), log(max(wu.dive[5].xyz, lo)), ocean));
    if W_PROFILES {
        let mass = wo_profile(ocean, w_field_at(wu.cam.xz), wo_cove(wu.cam.xz));
        w.c = mass.a + mass.b;
        w.b = mass.b;
        w.bb = mass.bb;
        w.kd = mass.kd;
        if UW_WAVE_OPTICS {
            // Invert the air-interface conversion in wp_resolve. A downward
            // ray sees the local mixture's sub-surface reflectance, including
            // clear shelf water and resuspended sediment.
            w.nadir = max(mass.rrs / (0.52 + 1.7 * mass.rrs), lo);
        }
    }
    // Added extinction per metre from suspended fines and entrained bubbles.
    let extra = wu.particles.x * vec3f(0.26, 0.33, 0.43) + wu.particles.y * vec3f(0.18);
    w.c += extra;
    w.b += 0.82 * extra;
    w.bb += 0.035 * extra;
    w.kd += 0.46 * extra;
    return w;
}

// Sanitize any non-finite (`NaN`/`Inf`) RGB triple so sky/refraction/scene edge cases
// never collapse through `max(NaN, 0.0)` into pitch-black `#000000` horizon slivers.
fn uw_finite3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let ok = (v >= vec3<f32>(-1e12)) & (v <= vec3<f32>(1e12));
    return select(fallback, v, ok);
}

// The in-water radiance seen along a ray whose vertical cosine is `mu` (1
// looking up), per unit downwelling irradiance (sr^-1): log-linear in mu
// between the nadir, horizon and zenith nodes (eo-water `dive::radiance_nodes`).
fn uw_field(w: UwWater, mu: f32) -> vec3<f32> {
    if mu >= 0.0 {
        return w.horizon * pow(w.zenith / w.horizon, vec3f(mu));
    }
    return w.horizon * pow(w.nadir / w.horizon, vec3f(-mu));
}

fn uw_ambient_open() -> vec3f {
    return w_sh(vec3f(0.0, 1.0, 0.0)) * look.ambient.w * look.env_class.w + look.hemi_sky.xyz + look.ambient.xyz;
}

fn uw_open_sun(sun: vec3f) -> vec3f {
    return look.key.xyz * (1.0 - wo_fresnel(sun.y, WO_IOR)) * smoothstep(0.0, 0.08, sun.y);
}

// Meter the same mixture of reflected water and transmitted sky as the
// interface. Integrate over each band's half-width to avoid a step in the
// whole frame's exposure as the band crosses the critical angle.
fn uw_meter_sample(w: UwWater, mu: f32, light: vec3f, share: vec3f, sky: vec3f) -> f32 {
    let ray = vec3f(sqrt(max(0.0, 1.0 - mu * mu)), mu, 0.0);
    let reflection = uw_window(ray, vec3f(0.0, 1.0, 0.0), 0.175, 0.0).w;
    return lk_luma(mix(sky, uw_field(w, mu) * share, reflection) * light);
}

// (`--dive-meter`) The dive's exposure: what a camera's averaging meter reads
// of the modelled water at the eye's depth, against the card the in-air
// exposure is set for (0.18 / pi of the downwelling irradiance in the air, an
// 18 % grey under the open daylight). The meter reads the view's middle and a
// band above and below it, half toward a level view (INFERRED: a matrix
// meter's centre weighting), and places that mean at 12 % (a reflected-light
// meter's calibration puts a scene's mean at about 12-13 %, half a stop under
// the 18 % card: ISO 2720, K = 12.5), opening by 0.85 of the stops the water
// is darker than that (INFERRED: a dark scene stays a little darker, as a
// camera's meter under-corrects it), never closing past the in-air exposure,
// at most 5 stops. Its colour takes out half the downwelling light's cast in
// log terms (INFERRED: the eye's and a camera's auto white balance take out
// part of a cast; more turned the bright water overhead a neutral grey), each
// channel at most 2x up, 0.6x down. The global
// exposure is held at the in-air card's while the eye is under water (sky.rs
// `set_dive`), so this is the whole meter.
fn uw_meter(ocean: f32, depth: f32, fwd_y: f32, window_zenith: vec3f) -> vec3<f32> {
    let w = uw_water(ocean);
    let light = exp(-w.kd * depth);
    if UW_WAVE_OPTICS && UW_CLEAR_WATER && W_PROFILES && !UW_RADIANCE {
        // The directional sun has not yet scattered into the whole field.
        // Meter its local diffuse share, as in the fragment pass below.
        let sun = normalize(look.key_dir.xyz);
        let open_ed = uw_ambient_open() + uw_open_sun(sun) * max(sun.y, 0.0);
        let surface = uw_surface_fraction(window_zenith, open_ed, w.zenith);
        let share = uw_diffuse_fraction(surface, w.b * (1.0 - WO_PHASE_G), depth);
        let sky = window_zenith / max((1.0 - WO_F0) * open_ed, vec3f(1e-6));
        let readings = vec3f(
            uw_meter_sample(w, min(fwd_y + 0.35, 1.0), light, share, sky),
            uw_meter_sample(w, fwd_y, light, share, sky),
            uw_meter_sample(w, max(fwd_y - 0.35, -1.0), light, share, sky));
        return uw_irradiance_meter(readings, light);
    }
    // Track pitch slightly more closely and average in log-luminance (geometric mean)
    // so the steep zenith lobe in clear Pacific water does not stop down level/downward dives.
    let at = mix(0.5, 0.65, ocean) * fwd_y;
    let l_hi = max(lk_luma(uw_field(w, clamp(at + 0.35, -1.0, 1.0)) * light), 1e-6);
    let l_md = max(lk_luma(uw_field(w, at) * light), 1e-6);
    let l_lo = max(lk_luma(uw_field(w, clamp(at - 0.35, -1.0, 1.0)) * light), 1e-6);
    let meter = exp(0.25 * log(l_hi) + 0.5 * log(l_md) + 0.25 * log(l_lo));
    let goal = 0.088 / WG_PI;
    let gain = clamp(pow(goal / meter, 0.80), 1.0, 28.0);
    let level = lk_luma(light);
    // Keep Pacific coastal blue-green clarity crisp (avoid boosting absorbed red back into khaki)
    // while giving turbid SF Bay realistic green-teal tonal separation instead of yellow-brown mud.
    let wb_power = mix(0.32, 0.12, ocean);
    let wb_min = mix(0.76, 0.88, ocean);
    let wb_max = mix(1.26, 1.04, ocean);
    let balance = clamp(pow(level / max(light, vec3f(1e-4)), vec3f(wb_power)), vec3f(wb_min), vec3f(wb_max))
        * mix(vec3f(0.92, 1.02, 0.98), vec3f(0.84, 1.02, 1.18), ocean);
    return balance * gain;
}

// Coastal Mie forward-scattering + Tyndall side-scatter lobe so diagonal volumetric sun
// shafts remain distinctly visible both looking toward the sun and 60-110 deg across the beam.
fn uw_phase_forward(cos_t: f32) -> f32 {
    let g = 0.80;
    let g2 = g * g;
    let fwd = 0.72 * ((1.0 - g2) / (4.0 * WG_PI)) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 0.065), 1.5);
    let side = 0.095 / (4.0 * WG_PI);
    return fwd + side;
}

// Integral along the sightline of attenuated downwelling light, with
// depth varying from d0 to d1. Use the limit for parallel optical paths.
fn uw_integral(ext: vec3<f32>, path: f32, d0: f32, d1: f32, mu: f32) -> vec3<f32> {
    let a = exp(-ext * d0 / mu);
    let b = exp(-ext * (path + d1 / mu));
    let k = 1.0 + (d1 - d0) / max(mu * path, 1e-5);
    if (abs(k) < 0.005) {
        return (a + b) * (path * 0.5);
    }
    return (a - b) / (ext * k);
}

// Reuse the dive radiance model for short sightlines. Forward scattering
// retains more image contrast nearby. At range the beam loses that light.
// The volume and the boundary must use the same effective extinction.
fn uw_directional_extinction(kd: vec3f, ext: vec3f, ocean: f32, path: f32, mu: f32) -> vec3f {
    let near_m = mix(0.10, 0.07, ocean);
    let far_m = mix(0.42, 0.21, ocean);
    let base_mix = mix(near_m, far_m, smoothstep(0.6, mix(5.5, 14.0, ocean), path));
    let up_clear = mix(base_mix, min(base_mix, mix(0.08, 0.06, ocean)), 0.78 * smoothstep(0.08, 0.60, mu));
    return mix(kd, ext, up_clear);
}

fn uw_profile_extinction(kd: vec3f, ext: vec3f, ocean: f32, path: f32, mu: f32) -> vec3f {
    if UW_CLEAR_WATER && W_PROFILES {
        return uw_directional_extinction(kd, ext, ocean, path, mu);
    }
    return mix(kd, ext, mix(0.28, 0.16, ocean));
}

// Integral of exp(-extinction * distance - Kd * depth) between the two
// endpoints. Use the midpoint limit per wavelength when optical depths meet.
fn uw_skylight_path(ext: vec3f, kd: vec3f, path: f32, d0: f32, d1: f32) -> vec3f {
    let start = kd * d0;
    let finish = ext * path + kd * d1;
    let delta = finish - start;
    let close = abs(delta) < vec3f(0.01);
    let integral = (exp(-start) - exp(-finish)) / select(delta, vec3f(1.), close);
    return path * select(integral, exp(-0.5*(start + finish)), close);
}

// A broad sky loses light with Kd. Detail against it (a pier or tree)
// loses contrast with the directional extinction along the view ray.
struct UwAirLight {
    scene: vec3f,
    sky: vec3f,
};

// A footprint at Snell's rim can straddle the critical angle. Integrate
// Fresnel transmission only over the portion facing air. A box with the
// same variance as the pixel cone plus unresolved slopes has half-width
// sqrt(3 * variance). Half the total slope power lies in the view plane.
// xyz is the normal of the transmitted ray's centroid, w is reflectance.
fn uw_window(ray: vec3f, n: vec3f, pixel_cone: f32, slope_power: f32) -> vec4f {
    let eta = 1.0 / WO_IOR;
    let c = clamp(dot(ray, n), 0.0, 1.0);
    let point = vec4f(n, wo_fresnel(c, eta));
    if !UW_WAVE_OPTICS { return point; }
    let width = sqrt(max(0.0, (1.0 - c*c) * (pixel_cone*pixel_cone + 1.5 * slope_power)));
    let critical = sqrt(1.0 - eta*eta);
    if width < 1e-6 || c + width <= critical || c >= critical + 2.0*width || c > 0.99999 {
        return point;
    }
    let lo = max(critical, c - width);
    let hi = min(1.0, c + width);
    // Two-point Gauss quadrature avoids a discontinuous sky sample as a
    // wave normal crosses the critical angle. Only one sky lookup follows.
    let taps = mix(vec2f(lo), vec2f(hi), vec2f(0.21132487, 0.78867513));
    let weights = vec2f(1.0) - vec2f(wo_fresnel(taps.x, eta), wo_fresnel(taps.y, eta));
    let sum = weights.x + weights.y;
    if sum <= 1e-6 { return point; }
    let keep = 1.0 - smoothstep(width, 2.0*width, c - critical);
    let t = mix(c, clamp(dot(taps, weights) / sum, critical, 1.0), keep);
    let normal = ray*t + normalize(n - c*ray) * sqrt(max(0.0, 1.0 - t*t));
    let through = clamp((hi - lo) * sum / (4.0 * width), 0.0, 1.0);
    return vec4f(normal, mix(point.w, 1.0 - through, keep));
}

// Use the actual frame along the bent ray where it projects on screen.
// Off screen the atmosphere supplies the sky and the scene probe the skyline.
fn uw_air_light(p: vec3<f32>, dir: vec3<f32>) -> UwAirLight {
    var radiance = w_drawn_sky(dir, w_atmo_dome(dir));
    let sky = max(uw_finite3(radiance, vec3f(0.0)), vec3f(0.0));
    let inland = UW_INLAND && wu.inland.y > 0.0;
    if (wu.flags.y > 0.5 && dir.y < 0.25 && !inland) {
        radiance = mix(w_probe_sample(dir, 0.0), radiance, smoothstep(0.0, 0.25, dir.y));
    }
    let s = w_to_screen(p + dir * 1000.0);
    if (s.z > 0.0 && all(s.xy > vec2<f32>(0.0)) && all(s.xy < vec2<f32>(1.0))) {
        let view_depth = w_scene_depth(s.xy);
        var behind_surface = view_depth < 1e8 && view_depth > w_view_depth(p);
        if ((UW_RADIANCE || UW_KELP_FOREST || UW_WAVE_OPTICS) && behind_surface) {
            // Only refract genuine above-water geometry (piers, bridges, skyline):
            // never refract submerged distant kelp canopy blades through Snell's window.
            let s_ndc = vec2<f32>(s.x * 2.0 - 1.0, 1.0 - s.y * 2.0);
            let s_ray = normalize(uw_relative_near(s_ndc));
            let s_dist = view_depth / max(dot(s_ray, wu.fwd.xyz), 1e-4);
            behind_surface = (wu.cam.y + s_ray.y * s_dist) > select(wu.grid.z, wu.inland.x, inland) + 0.05;
        }
        if (behind_surface) {
            let scene_air = max(uw_finite3(textureSampleLevel(w_scene, w_clamp, s.xy, 0.0).rgb, radiance), vec3<f32>(0.0));
            radiance = mix(radiance, scene_air, w_edge(s.xy));
        }
    }
    return UwAirLight(max(uw_finite3(radiance, vec3<f32>(0.0)), vec3<f32>(0.0)), sky);
}

// For a flat interface and a uniform sky, integrating (c - Kd * mu)
// returns exp(-Kd * depth) - exp(-c * path). Adding the transmitted beam
// then recovers exactly the measured diffuse loss. The reflected part of
// the cone and all rays beyond the critical angle retain the in-water field.
fn uw_profile_source(water: UwWater, ed0: vec3f, path_ext: vec3f, mu: f32, sky: vec3f, transmission: f32) -> vec3f {
    let rate = max(path_ext - water.kd * mu, vec3f(0.0));
    let source = ed0 * (uw_field(water, mu) * rate);
    if UW_CLEAR_WATER && W_PROFILES {
        return mix(source, sky * (WO_IOR * WO_IOR) * rate, transmission);
    }
    return source;
}

// Suspended grains advect with the water. Traverse only the nearby cells
// that the ray actually enters. Turbidity hides distant grains naturally.
// (`--no-silt-patches`: `silt` is (2, 2), every grain drawn) the share of
// grains suspended near (x, 0.25 m) and far (y, 0.75 m) along the sightline.
fn uw_grains(origin: vec3<f32>, ray: vec3<f32>, path: f32, ext: f32, cove_silt: f32, pixel_cone: f32, silt: vec2<f32>) -> f32 {
    let cell_m = 0.16;
    let q = (origin - UW_DRIFT * wu.cam.w) / cell_m;
    var cell = floor(q);
    let step = sign(ray);
    let stride = 1.0 / max(abs(ray), vec3<f32>(1e-6));
    var next = (step * (cell - q) + step * 0.5 + 0.5) * stride;
    var light = 0.0;
    for (var k = 0; k < 10; k++) {
        let seed = w_hash(cell.xz, cell.y);
        let offsets = vec3<f32>(seed, fract(seed * 83.31), fract(seed * 147.73));
        let v = (cell + 0.07 + 0.86 * offsets - q) * cell_m;
        let t = dot(v, ray);
        var suspended = true;
        if UW_SILT_PATCHES {
            // A grain hangs where the drifting patch holds enough of them.
            suspended = fract(seed * 211.37) < mix(silt.x, silt.y, clamp((t - 0.25) * 2.0, 0.0, 1.0));
        }
        if (t > 0.08 && t < path && suspended) {
            // Most cove sediment is unresolved and already contributes to volume
            // scattering. Filter the few visible aggregates over a pixel's cone
            // and conserve their projected area as they become subpixel.
            let aggregate = 0.00020 + 0.00062 * seed * seed;
            let filtered = max(aggregate, t * pixel_cone);
            let cover = aggregate / filtered;
            let gain = mix(1.0, (0.28 + 0.16 * seed) * cover * cover, cove_silt);
            let r = mix(0.00045 + 0.00065 * seed + 0.0006 * t, filtered, cove_silt);
            let dist = length(v - ray * t);
            light += gain * (1.0 - smoothstep(r * 0.2, r, dist)) * exp(-ext * t) * smoothstep(0.08, 0.18, t)
                * (1.0 - smoothstep(0.65, 0.9, t));
        }
        let t_next = min(next.x, min(next.y, next.z));
        if (t_next * cell_m >= min(path, 0.9)) { break; }
        let axis = vec3<f32>(next <= vec3<f32>(t_next));
        cell += axis * step;
        next += axis * stride;
    }
    return light;
}

// (`--dive-motes`) The particles a diver sees near the lens: the bay's silt
// flocs and the open sea's marine snow (aggregates of 0.5 mm and more,
// Alldredge and Silver 1988, Prog. Oceanogr. 20, 41), in two size classes, each
// on its own lattice anchored to the water: a fine class (0.4-1.2 mm across)
// within 0.7 m and a coarse class (1.5-6 mm) as far as the water lets one be
// seen (4 / c, at most 4 m). The water carries them (`UW_DRIFT`, and the
// swell's sway at the eye, `UwView.sway`), each wanders a centimetre or two
// (INFERRED: turbulence a few mm/s), so they stream past with parallax as the
// diver moves. A mote is lit by the downwelling light at its depth, a matte
// grain whose lit top faces a view from above and whose shaded underside
// faces a view from below: bright specks over the dark water below, dark
// specks against the bright water overhead. Past the mote the water in front
// veils it like anything else (its beam attenuation), and a mote under a pixel
// covers its share of the pixel (area kept as it shrinks below one).
// INFERRED: how many there are (the bay's flocs 1.4 per litre fine and 0.09
// coarse, the sea's snow 0.4 and 0.025), set as what reads in daylight
// without a strobe: measured counts include many too faint to see. Colours:
// the bay's flocs a grey-brown silt, the sea's snow off-white.
const UW_MOTE_FINE_M: f32 = 0.14;
const UW_MOTE_COARSE_M: f32 = 0.30;

fn uw_mote_class(acc: vec4<f32>, origin: vec3<f32>, ray: vec3<f32>, t_min: f32, t_fade: f32, t_max: f32, cell_m: f32, salt: f32, occupancy: f32,
                 radius: vec2<f32>, steps: i32, pixel_cone: f32, w: UwWater, ed0: vec3<f32>, down0: f32, albedo: vec3<f32>, opacity: f32, sway: vec3<f32>, sun_up: vec3<f32>) -> vec4<f32> {
    var out = acc;
    let q = (origin - UW_DRIFT * wu.cam.w - sway) / cell_m + salt;
    var cell = floor(q);
    let step = sign(ray);
    let stride = 1.0 / max(abs(ray), vec3<f32>(1e-6));
    var next = (step * (cell - q) + step * 0.5 + 0.5) * stride;
    // the water in front of a mote, by direction (the field the sightline sees)
    let behind_lit = uw_field(w, ray.y) * ed0 * exp(-w.kd * down0);
    // Sunlit forward/Tyndall scatter makes drifting marine snow glisten gently against deep water
    // while keeping shaded undersides readable in silhouette against overhead Snell's window.
    let fwd_glint = 1.0 + 1.65 * pow(max(dot(ray, sun_up), 0.0), 2.4);
    let shade_k = (0.72 - 0.32 * ray.y) * fwd_glint / WG_PI;
    let lit_base = albedo * ed0 * shade_k;
    for (var k = 0; k < steps; k++) {
        if (out.a > 0.96) { break; }
        let seed = w_hash(cell.xz + salt, cell.y);
        if (fract(seed * 13.71) < occupancy) {
            let phase = 6.2832 * fract(seed * vec3<f32>(5.13, 7.37, 3.91));
            let wander = 0.08 * sin(wu.cam.w * (0.6 + 0.5 * fract(seed * 29.3)) + phase);
            let offsets = vec3<f32>(fract(seed * 83.31), fract(seed * 147.73), fract(seed * 61.17)) * 0.8 + 0.1 + wander;
            let v = (cell + offsets - q) * cell_m;
            let t = dot(v, ray);
            if (t > t_min && t < t_max) {
                let size = fract(seed * 91.37);
                let r = mix(radius.x, radius.y, size * size);
                let filtered = max(r, t * pixel_cone * 1.15);
                let perp = v - ray * t;
                // Coarse squared-radius reject before vector normalize, elongation & two exp() calls.
                if (dot(perp, perp) < filtered * filtered * 1.75) {
                    // Give each floc a slight random elongation so specks never read as stamped bokeh circles.
                    let axis = normalize(vec3<f32>(fract(seed * 37.1) - 0.5, fract(seed * 53.7) - 0.5, fract(seed * 71.3) - 0.5) + vec3<f32>(1e-4));
                    let ax = axis - ray * dot(axis, ray);
                    let ax_len = length(ax);
                    var dist = length(perp);
                    if (ax_len > 1e-3) {
                        let u_dir = ax / ax_len;
                        let along = dot(perp, u_dir);
                        let across = length(perp - u_dir * along);
                        let stretch = 0.72 + 0.55 * fract(seed * 119.3);
                        dist = length(vec2<f32>(along / stretch, across * stretch));
                    }
                    let near_fade = smoothstep(t_min, t_fade, t) * (1.0 - smoothstep(t_max * 0.72, t_max, t));
                    let shape = 1.0 - smoothstep(0.15 * filtered, filtered, dist);
                    let area_k = min((r / filtered) * (r / filtered) * 1.35, 1.0);
                    let cover = opacity * near_fade * area_k * shape * sqrt(max(shape, 0.0));
                    if (cover > 0.0) {
                        let depth = max(down0 - ray.y * t, 0.0);
                        let lit = lit_base * exp(-w.kd * depth);
                        let through = exp(-mix(w.kd, w.c, 0.45) * t);
                        let seen = lit * through + behind_lit * (1.0 - through);
                        out = vec4<f32>(out.rgb + (1.0 - out.a) * cover * seen, out.a + (1.0 - out.a) * cover);
                    }
                }
            }
        }
        let t_next = min(next.x, min(next.y, next.z));
        if (t_next * cell_m >= t_max) { break; }
        let axis = vec3<f32>(next <= vec3<f32>(t_next));
        cell += axis * step;
        next += axis * stride;
    }
    return out;
}

fn uw_motes(radiance: vec3<f32>, origin: vec3<f32>, ray: vec3<f32>, path: f32, down0: f32, w: UwWater, ed0: vec3<f32>, ocean: f32, pixel_cone: f32, sway: vec3<f32>, sun_up: vec3<f32>) -> vec3<f32> {
    let albedo = mix(vec3<f32>(0.36, 0.35, 0.27), vec3<f32>(0.82, 0.92, 0.95), ocean);
    let opacity = mix(0.52, 0.54, ocean);
    var acc = vec4<f32>(0.0);
    acc = uw_mote_class(acc, origin, ray, 0.16, 0.40, min(path, 1.05), UW_MOTE_FINE_M, 0.0, mix(0.56, 0.34, ocean), vec2<f32>(0.00045, 0.00115), 7, pixel_cone, w, ed0, down0, albedo, opacity, sway, sun_up);
    acc = uw_mote_class(acc, origin, ray, 0.38, 0.80, min(path, min(3.4, 3.6 / max(w.c.g, 0.08))), UW_MOTE_COARSE_M, 17.0, mix(0.46, 0.28, ocean), vec2<f32>(0.00105, 0.00265), 9, pixel_cone, w, ed0, down0, albedo, opacity, sway, sun_up);
    return acc.rgb + (1.0 - acc.a) * radiance;
}

// The water's drift (m/s), which carries the grains and the silt patches: a
// slow residual flow and the settling of fine sand. INFERRED: Stokes settling
// of 0.1 mm quartz grains in sea water is about 6-7 mm/s.
const UW_DRIFT = vec3<f32>(0.018, -0.006, 0.009);

// The light that reaches a submerged point entered the water where its
// refracted beam meets the surface: (sun, sky) there, each 0..1.
// (`--no-dive-cloud-shadow`: `cam.x`, the eye's entry) The cloud decks' shadow
// map dims the sun at that entry.
// (`--no-dive-shade`: `cam.y` and an open sky) Whatever stands in the air over
// that entry (a pier deck and its piles, a moored hull, the city) shades the
// sun in the cascaded sun shadow, and a deck or a hull low over it hides most
// of the sky (`uw_cover_sky`).
fn uw_entry_light(p: vec3<f32>, depth: f32, sun_up: vec3<f32>, cam: vec2<f32>, cover: bool) -> vec2<f32> {
    let entry = p + sun_up * (depth / max(sun_up.y, 0.1));
    var cloud = cam.x;
    if UW_CLOUD_SHADOW { cloud = sky_cloud_transmittance(entry); }
    var shadow = cam.y;
    var sky = 1.0;
    if UW_SHADE {
        shadow = w_shadow(entry, vec3<f32>(0.0, 1.0, 0.0));
        if cover { sky = uw_cover_sky(entry); }
    }
    return vec2<f32>(cloud * shadow, sky);
}

// (`--no-dive-shade`) The share of the sky a point on the surface sees when
// something stands low over it. Read the cascade's occluder depth at four
// points 1.2 m about the entry: where three or four of them are shaded by a
// surface under UW_COVER_M over the water (a deck, a hull, not a lone pile or
// a building), the entry is under cover, with two partly. A horizontal receiver under the edge
// of a slab at height h, x metres in, sees 0.5 h^2 / (h^2 + x^2) of the sky's
// irradiance: 0.37 at h 2.5 m, x 1.5 m; 0.2 at x 3 m. INFERRED: UW_COVER_SKY
// stands for the first metres under a deck, where the swimmer looks in.
const UW_COVER_M: f32 = 6.0;
const UW_COVER_SKY: f32 = 0.3;
fn uw_cover_sky(e: vec3<f32>) -> f32 {
    if (look.key_dir.w <= 0.0 || look.key_dir.y < 0.05) { return 1.0; }
    let split = look.cascade_split;
    let vd = dot(e - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (vd >= split.z) { return 1.0; }
    var c = 0;
    if (vd > split.x) { c = 1; }
    if (vd > split.y) { c = 2; }
    let m = look.cascade_vp[c];
    let l = normalize(look.key_dir.xyz);
    let size = vec2<f32>(textureDimensions(lk_shadow_map).xy);
    var covered = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let a = f32(j) * 1.5707963 + 0.7853982;
        let q = e + vec3<f32>(cos(a), 0.0, sin(a)) * 1.2;
        let here = m * vec4<f32>(q, 1.0);
        let k = (m * vec4<f32>(q + l, 1.0)).z - here.z; // depth per metre toward the sun
        let uv = vec2<f32>(here.x * 0.5 + 0.5, 0.5 - here.y * 0.5);
        if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { continue; }
        let occluder = textureLoad(lk_shadow_map, vec2<i32>(uv * size), c, 0);
        let rise = (occluder - here.z) / select(k, -1e-9, abs(k) < 1e-9) * l.y;
        covered += select(0.0, 1.0, rise > 0.15 && rise < UW_COVER_M);
    }
    return mix(1.0, UW_COVER_SKY, smoothstep(0.4, 0.7, covered * 0.25));
}

// The sightline's (sun, sky) at its entries, as the mean weighted by the sun
// path's integrand (`uw_integral`) over the first three optical lengths, where
// almost all of the in-scatter is gathered: the shafts between piles, the gloom
// under a deck or a hull, the dimming under a passing cloud. A fixed per-pixel
// offset spreads the taps (the pass has no temporal resolve). The sky's cover
// changes over a deck's metres, not a pile's: two taps read it (the second and
// the fifth), which cut the shade's cost on a full submerged 1080p frame from
// about 0.45 to 0.25 ms (post pass medians, ocean_coast and ocean_reef bench
// paths, a shared machine).
const UW_BEAM_TAPS: u32 = 6u;
// (`--dive-shafts`) 8 stratified jittered taps carve coherent diagonal volumetric sunbeams.
const UW_SHAFT_TAPS: u32 = 8u;
// (`--dive-shafts`: z, else z = x) z the sun's mean with each tap's wave focus
// (`uw_shaft_focus`) and the kelp canopy over it (ocean_life canopy.wgsl
// `reef_transmission`, the blade cover the kelp track keeps current): points
// along one refracted sun ray share an entry, so the focus and a canopy gap
// stand as rods down the sun's direction: the shafts.
fn uw_beam_light(origin: vec3<f32>, ray: vec3<f32>, path: f32, d0: f32, ext: f32, sun_ext: f32, sun_up: vec3<f32>, jitter: f32, cam: vec2<f32>) -> vec3<f32> {
    let mu = max(sun_up.y, 0.1);
    var span = min(path, 3.0 / max(ext, 0.01));
    var taps = UW_BEAM_TAPS;
    if UW_SHAFTS {
        taps = UW_SHAFT_TAPS;
        // Sample shafts through the near-to-mid water column where diagonal sunbeams slice down.
        span = min(path, min(14.0, 2.6 / max(sun_ext, 0.05)));
    }
    var sun = 0.0;
    var weight = 0.0;
    var sky = 0.0;
    var sky_weight = 0.0;
    var shaft = 0.0;
    // Allow volumetric sunbeams across level and slightly downward angles (not only sun-facing upward rays).
    let reads = UW_SHAFTS && ray.y > -0.38 && dot(ray, sun_up) > -0.48 && exp(-sun_ext * max(d0 - max(ray.y, 0.0) * span, 0.0) / mu) > 0.008;
    var swell_curv = 0.0;
    if reads {
        let mid_p = origin + ray * (0.45 * span);
        let mid_d = max(d0 - ray.y * (0.45 * span), 0.0);
        let mid_m = mid_d / mu;
        let mid_e = mid_p.xz + sun_up.xz * mid_m;
        let spread = mid_m * sqrt(1.0 - exp(-ext * mid_m)) * (1.0 - WO_PHASE_G);
        let b1 = wu.sizes.y * (3.0 / 256.0);
        let h1 = w_cascade_curvature(mid_e, 1u, 3.0) * (wg_cascade_amp(mid_e.x).y * b1 * b1 / (b1 * b1 + spread * spread));
        swell_curv = (h1.x + h1.w) * 1.65;
    }
    for (var k = 0u; k < taps; k++) {
        let t = span * (f32(k) + jitter) / f32(taps);
        let depth = max(d0 - ray.y * t, 0.0);
        var w = exp(-ext * (t + (depth - d0) / mu));
        if UW_SHAFTS {
            w = exp(-mix(sun_ext, ext, 0.35) * t - sun_ext * (depth - d0) / mu);
        }
        let cover = k == 1u || k == 4u;
        let p = origin + ray * t;
        let light = uw_entry_light(p, depth, sun_up, cam, cover);
        sun += w * light.x;
        weight += w;
        if reads && UW_WAVE_OPTICS {
            // The same wave curvature and gaps between fronds modulate
            // shafts and bed illumination. A flat surface has unit focus.
            let focus = uw_shaft_focus(p, depth, sun_up, ext, swell_curv);
            shaft += w * light.x * mix(1.0, focus, wu.flags.w) * reef_transmission(p, sun_up).x;
        } else if reads {
            // Every point along one refracted sun ray shares `entry_xz`, projecting wave-focused
            // surface convergence bands into coherent diagonal shafts of sunlight.
            let entry_xz = p.xz + sun_up.xz * (depth / mu);
            let e_t = wu.cam.w * 0.55;
            let b_a = 0.5 + 0.5 * sin(entry_xz.x * 0.62 + entry_xz.y * 0.38 + e_t + 0.8 * sin(entry_xz.y * 0.27 - e_t * 0.6));
            let b_b = 0.5 + 0.5 * sin(-entry_xz.x * 0.44 + entry_xz.y * 0.76 - e_t * 0.8 + 0.7 * cos(entry_xz.x * 0.31 + e_t * 0.5));
            let wave_rods = pow(clamp(b_a * b_b * 1.45, 0.0, 1.0), 2.1);
            let fine_curtain = uw_caustic_layer(entry_xz * 0.26, wu.cam.w * 0.65);
            let depth_blur = 1.0 / (1.0 + 0.065 * depth);
            let curtain = 0.14 + (2.35 * wave_rods + 1.45 * fine_curtain) * depth_blur;
            let gap = pow(max(reef_transmission(p, sun_up).x, 0.0), 1.45);
            let foc = clamp(uw_shaft_focus(p, depth, sun_up, ext, swell_curv), 0.25, 3.2) * curtain;
            shaft += w * light.x * foc * gap;
        } else if UW_SHAFTS {
            shaft += w * light.x;
        }
        if cover {
            sky += w * light.y;
            sky_weight += w;
        }
    }
    let mean = sun / max(weight, 1e-6);
    return vec3<f32>(mean, sky / max(sky_weight, 1e-6), select(mean, shaft / max(weight, 1e-6), UW_SHAFTS));
}

// (`--dive-shafts`) The wave focus a point under the surface gets, from the
// second and third cascades' curvature at its entry (400 m swell `swell_curv`
// evaluated once per ray plus the medium wave cascade per tap): small-angle
// scattering widens the focus with depth (`b^2 / (b^2 + spread^2)`).
fn uw_shaft_focus(p: vec3<f32>, depth: f32, sun_up: vec3<f32>, ext: f32, swell_curv: f32) -> f32 {
    let metres = depth / max(sun_up.y, 0.1);
    let entry = p.xz + sun_up.xz * metres;
    let spread = metres * sqrt(1.0 - exp(-ext * metres)) * (1.0 - WO_PHASE_G);
    let amp = wg_cascade_amp(entry.x);
    let b2 = wu.sizes.z * (2.5 / 256.0);
    let h2 = w_cascade_curvature(entry, 2u, 2.5) * (amp.z * b2 * b2 / (b2 * b2 + spread * spread));
    let curv = swell_curv + (h2.x + h2.w) * 0.75;
    return clamp(1.0 - depth * (1.0 - 1.0 / WO_IOR) * curv, 0.06, 6.5);
}

// A smooth value noise on the integer lattice, 0..1.
fn uw_value_noise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(w_hash(i.xz, i.y), w_hash(i.xz + vec2<f32>(1.0, 0.0), i.y), u.x);
    let b = mix(w_hash(i.xz + vec2<f32>(0.0, 1.0), i.y), w_hash(i.xz + vec2<f32>(1.0, 1.0), i.y), u.x);
    let c = mix(w_hash(i.xz, i.y + 1.0), w_hash(i.xz + vec2<f32>(1.0, 0.0), i.y + 1.0), u.x);
    let d = mix(w_hash(i.xz + vec2<f32>(0.0, 1.0), i.y + 1.0), w_hash(i.xz + vec2<f32>(1.0, 1.0), i.y + 1.0), u.x);
    return mix(mix(a, b, u.z), mix(c, d, u.z), u.y);
}

// (`--no-silt-patches`) Suspended sediment hangs in patches, not evenly: the
// relative concentration at a point (mean about 1, from about 0.1 in clear
// lenses to about 2 in a cloud), carried with the water's drift and slowly
// reforming (the field's third axis advances 2.5 cm/s). Patch scales 3.4 m and
// 1.3 m. INFERRED: the patch sizes, the contrast and the reforming rate are
// set by eye against no measurement; resuspension plumes in shallow bays are
// metres to tens of metres across.
fn uw_silt(p: vec3<f32>) -> f32 {
    let q = p - UW_DRIFT * wu.cam.w + vec3<f32>(0.0, 0.025 * wu.cam.w, 0.0);
    let n = 0.68 * uw_value_noise(q / 3.4) + 0.32 * uw_value_noise(q / 1.3 + vec3<f32>(17.3, 5.1, 9.7));
    return 0.1 + 1.9 * smoothstep(0.28, 0.72, n);
}

// Fast dual-scale warped interference cellular caustic web (-0.24..+1.25),
// energy-balanced around 0 so sunlit Pacific beds & rocks show crisp moving webs.
fn uw_caustic_layer(p: vec2<f32>, t: f32) -> f32 {
    let q = p + 0.34 * vec2<f32>(sin(p.y * 1.30 + t * 1.15), cos(p.x * 1.22 - t * 0.92));
    let a = abs(sin(q.x * 1.85 + q.y * 1.05 + t * 1.32));
    let b = abs(sin(-q.x * 1.22 + q.y * 1.80 - t * 1.08));
    let c = abs(sin(q.x * 0.72 - q.y * 1.52 + t * 0.84));
    let r = min(min(a, b), c);
    return pow(1.0 - r, 5.0);
}

fn uw_caustic_web(p: vec2<f32>, t: f32) -> f32 {
    let web = 0.65 * uw_caustic_layer(p * 0.95, t) + 0.45 * uw_caustic_layer(p * 1.55 + vec2<f32>(4.3, -2.7), -t * 0.82);
    return web - 0.24;
}

// The submerged pass composites over the finished air view. The dive meter
// has already adjusted radiance for depth, so apply the hour's exposure once.
fn uw_display(shown: vec3f, pos: vec4f, dims: vec2f) -> vec4f {
// sf:SCENE_TONEMAP+
    if (look.ao_params.z <= 9.5 && !finish_blender_camera()) {
        let c = finish_mesopic(shown);
        let balanced = vec3f(dot(look.wb[0].xyz, c), dot(look.wb[1].xyz, c), dot(look.wb[2].xyz, c));
        let display = cam_luminance_curve(balanced * look.key.w, cam_daylight(look.sun.y));
        return finish_dither(to_srgb(display), pos, balanced * look.key.w);
    }
// sf:end
    if (look.tone2.z > 0.5 && !finish_blender_camera()) {
        return finish_camera(shown, pos);
    }
    return finish_color(shown, pos, dims);
}

// (`--water-line`) The port after it breaks the surface, `age` s ago: a thick
// lip of water (the meniscus) sinks off the foot of the frame, the whole
// picture swims for a moment while the film runs off, and a few drops stay,
// each a lens showing the picture upside down. No drawn lines. It bends the
// last finished frame (`sky_prev`, which has no part of this pass in it).
// INFERRED: every size and time, set from how a dome port clears.
fn uw_drop_hash(n: f32) -> f32 {
    return fract(sin(n) * 43758.5453);
}

fn uw_drain_noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let h = vec4f(dot(i, vec2f(127.1, 311.7))) + vec4f(0.0, 127.1, 311.7, 438.8);
    let r = fract(sin(h) * 43758.5453);
    return mix(mix(r.x, r.y, u.x), mix(r.z, r.w, u.x), u.y);
}

// the finished frame round `uv`, softened over `radius` (in frame heights)
fn uw_soft(uv: vec2f, radius: f32, aspect: f32) -> vec3f {
    var sum = vec3f(0.0);
    for (var k = 0; k < 9; k = k + 1) {
        let r = radius * sqrt((f32(k) + 0.5) / 9.0);
        let a = f32(k) * 2.39996;
        let at = clamp(uv + vec2f(cos(a) / aspect, sin(a)) * r, vec2f(0.001), vec2f(0.999));
        sum += uw_finite3(w_mirror_history(at), vec3f(0.0));
    }
    return sum / 9.0;
}

// The drops left on the port. Each is a wide lens: it shows much of the frame,
// upside down. They are laid over the drawn frame as a darkening plus added
// light, never a replacement: this pass tone-maps without the camera's metered
// gain, so a repainted disc stood out as flat grey once the meter had moved.
// Darkening is the ratio of what the lens sees to what is behind it, added
// light only where it sees something brighter (a gold crescent of sky over
// dark water). A drop goes by draining: it shrinks as it slides.
const UW_DROPS: i32 = 7;

fn uw_drops(uv: vec2f, pos: vec4f, dims: vec2f, age: f32, aspect: f32) -> vec4f {
    var out = vec4f(0.0);
    let come = smoothstep(0.22, 0.4, age);
    if (come <= 0.0) {
        return out;
    }
    for (var k = 0; k < UW_DROPS; k = k + 1) {
        let s = f32(k) * 12.9898 + 4.1;
        let big = uw_drop_hash(s + 2.0) * uw_drop_hash(s + 3.0);
        // each drains on its own time, the small ones first
        let left = 1.0 - smoothstep(0.7 + 0.6 * big, 1.5 + 0.9 * big, age);
        let radius = mix(0.005, 0.021, big) * sqrt(left);
        if (radius < 0.0015) {
            continue;
        }
        // the heavy ones run, the small ones hold
        let slide = (0.004 + 0.09 * big * big) * max(age - 0.3, 0.0);
        let centre = vec2f(uw_drop_hash(s), 0.08 + 0.8 * uw_drop_hash(s + 1.0) + slide);
        var d = (uv - centre) * vec2f(aspect, 1.0) / radius;
        // a ragged contact line, and a heavy drop sags: full below, drawn in above
        let turn = atan2(d.y, d.x);
        let ragged = 1.0 + 0.12 * sin(turn * 3.0 + s) + 0.07 * sin(turn * 5.0 + s * 1.7);
        let sag = smoothstep(0.15, 0.6, big);
        d.x *= 1.0 + sag * 0.45 * clamp(-d.y, 0.0, 1.0);
        d.y *= 1.0 - sag * 0.2;
        let r = length(d) / ragged;
        if (r < 1.0) {
            let edge = (1.0 - smoothstep(0.82, 1.0, r)) * come;
            // the lens: the ray through a point of the drop comes from far to
            // the other side of the frame
            let from_uv = clamp(centre - (uv - centre) / (radius * 2.2) * 0.8, vec2f(0.001), vec2f(0.999));
            let seen = uw_finite3(w_mirror_history(from_uv), vec3f(0.0));
            let behind = uw_finite3(w_mirror_history(uv), vec3f(0.0));
            let ratio = clamp((lk_luma(seen) + 1e-4) / (lk_luma(behind) + 1e-4), 0.0, 1.0);
            let added = max(uw_display(seen, pos, dims).rgb - uw_display(behind, pos, dims).rgb, vec3f(0.0));
            // the steep rim turns the light right out of the lens
            let rim = smoothstep(0.45, 0.95, r);
            let keep = mix(0.35, 0.9, ratio) * (1.0 - 0.45 * rim);
            let cover = (1.0 - keep) * edge;
            let light = added * edge * (0.55 + 0.45 * smoothstep(-0.2, 0.8, d.y)) * (1.0 - 0.6 * rim);
            out = vec4f(light + out.rgb * (1.0 - cover), cover + out.a * (1.0 - cover));
        } else if (sag > 0.3) {
            // the trail a running drop leaves above it: a thin wet streak
            let up = (centre.y - uv.y) / radius;
            let across = abs(uv.x - centre.x + 0.15 * radius * sin(uv.y * 90.0 + s)) * aspect / radius;
            if (up > 0.6 && up < 2.0 + 40.0 * slide / radius * 0.15 && across < 0.28) {
                let a = 0.16 * sag * come * left * (1.0 - smoothstep(0.1, 0.28, across)) * (1.0 - smoothstep(1.0, 6.0, up));
                out = vec4f(out.rgb * (1.0 - a), a + out.a * (1.0 - a));
            }
        }
    }
    return out;
}

fn uw_drain(uv: vec2f, pos: vec4f, dims: vec2f, age: f32) -> vec4f {
    if (skyu.flags.x == 0u || skyu.taa.y < 0.5) {
        discard;
    }
    let aspect = dims.x / dims.y;
    var from_uv = uv;
    var soft = 0.0;
    var cover = 0.0;
    var dim = 1.0;
    // the film running off: the whole picture soft and rippled for a third of a second
    let film = smoothstep(0.0, 0.08, age) * (1.0 - smoothstep(0.28, 0.52, age));
    if (film > 0.0) {
        let q = vec2f(uv.x * aspect * 5.0, uv.y * 4.0 - age * 6.0);
        let n = vec2f(uw_drain_noise(q), uw_drain_noise(q + vec2f(17.3, 5.1))) - 0.5;
        from_uv = uv + n * 0.022 * film;
        soft = 0.007 * film;
        cover = film;
    }
    // the lip: a thick band of water level across the foot of the frame, climbing
    // the port at its sides, sinking out of the frame in a quarter second
    if (age < 0.34) {
        let side = 2.0 * uv.x - 1.0;
        let sink = smoothstep(0.10, 0.32, age) * 0.2;
        let top = 1.0 - (0.09 + 0.06 * side * side) + sink + 0.008 * sin(uv.x * 13.0 + age * 21.0);
        let lip = smoothstep(top - 0.025, top + 0.02, uv.y);
        if (lip > 0.0) {
            // a fat cylinder of water: the picture above it, squeezed and turned over
            let bent = vec2f(uv.x, top - 0.02 - (uv.y - top) * 1.8);
            from_uv = mix(from_uv, bent, lip);
            soft = max(soft, 0.014 * lip);
            dim *= 1.0 - 0.38 * lip;
            cover = max(cover, lip);
        }
    }
    var sheet = vec4f(0.0);
    if (cover > 0.004) {
        let seen = uw_soft(clamp(from_uv, vec2f(0.001), vec2f(0.999)), soft, aspect) * dim;
        sheet = vec4f(uw_display(seen, pos, dims).rgb * cover, cover);
    }
    let drop = uw_drops(uv, pos, dims, age, aspect);
    // the drops over the sheet (both premultiplied)
    let both = drop + sheet * (1.0 - drop.a);
    if (max(both.a, max(both.r, max(both.g, both.b))) <= 0.004) {
        discard;
    }
    return both;
}

@fragment
fn uw_fs(i: UwView) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(w_depth));
    let uv = i.clip.xy / dims;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_h = wu.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    var to_near = near_h.xyz / near_h.w - wu.cam.xyz;
    if UW_DIVE_DETAIL || UW_WAVE_OPTICS || UW_WATER_LINE { to_near = i.to_near; }
    let ray = normalize(to_near);
    let pixel_cone = 0.5 * max(length(dpdx(ray)), length(dpdy(ray)));
    let d0 = i.level - wu.cam.y;
    // Softly damp local wave-tangent slope when the eye is just above the surface (`d0 <= 0`)
    // so steep approaching crests never hoist the meniscus line high into open sky, while a small
    // downward-only near-plane seal (`ray.y < -0.005`, `d0 in [-0.10, 0.02]`) closes any ~2 cm
    // triangle-interpolation clip gap between the coarse sea mesh and the near plane.
    let tilt_eff = i.tilt * mix(0.25, 1.0, smoothstep(-0.06, 0.03, d0));
    let rise = ray.y - dot(tilt_eff, ray.xz);
    let near_seal = 0.028 * smoothstep(-0.005, -0.055, ray.y) * smoothstep(0.02, -0.002, d0) * (1.0 - smoothstep(0.04, 0.10, -d0));
    let inland = UW_INLAND && wu.inland.y > 0.0;
    // Downward rays need the clipped lake continued to the near plane.
    // On upward rays that have already exited by that plane the actual
    // sky and bank are visible. Wet those pixels as the lens front dips.
    let lake_delta = min(to_near.y, to_near.y * wu.inland_bed.w);
    var d_near = select(d0 - rise * length(to_near) + near_seal, d0 - lake_delta, inland);
    var split = d0 <= 0.0 || (inland && !UW_MENISCUS);
    if (UW_WATER_LINE && !inland && abs(d0) < 2.0) {
        // (`--water-line`) the drawn surface at this pixel of the near plane,
        // its short waves included
        let at = wu.cam.xyz + to_near;
        w_expo_set(wu.cam.xz);
        d_near = uw_height(at.xz, 0.02) - at.y;
        split = true;
    }
    // Rasterization clips the sea inside the near plane. Continue the
    // wave across that plane so a crossing can show both media in a frame.
    let dry = split && d_near <= 0.0;
    // (`--no-waterline-meniscus`: a hard edge) Where the surface crosses the
    // lens, water clings to it: a film thinning above the line and a meniscus
    // whose curved face bends the light away (a dark band) and, at its foot,
    // totally reflects the bright surface (a thin bright line). The band follows
    // the drawn waterline, about 0.5 % of the frame's height, its thickness
    // working along the line as the water sloshes. Dry pixels in the band are
    // drawn darkened over the air's frame (premultiplied blend), the rest are
    // left to it. INFERRED: the band's width and contrast are set by eye.
    var film = 0.0;
    var foot = 0.0;
    var film_pixel = false;
    var uw_mx = 10.0;
    var uw_grad = 1.0;
    if UW_MENISCUS {
        uw_grad = length(vec2<f32>(dpdx(d_near), dpdy(d_near)));
        let along = i.clip.x / dims.y;
        let s = d_near / max(uw_grad, 1e-9);
        let wobble = 0.5 + 0.3 * sin(along * 7.3 + 0.9 * wu.cam.w) + 0.2 * sin(along * 17.9 - 1.7 * wu.cam.w);
        let w = 0.0045 * dims.y * (0.65 + 0.7 * wobble);
        uw_mx = s / w;
        film = 0.28 * exp(-uw_mx * uw_mx / select(0.22, 0.36, s < 0.0));
        foot = 0.42 * exp(-(uw_mx - 0.85) * (uw_mx - 0.85) / 0.055);
        film_pixel = dry && s > -1.4 * w;
    }
    if (UW_WATER_LINE && dry && !film_pixel && wu.particles.z > 0.0) {
        return uw_drain(uv, i.clip, dims, wu.particles.z);
    }
    if !UW_DIVE_DAYLIGHT && dry && !film_pixel { discard; }
    let start = select(0.0, max(d0 / min(rise, -1e-5), 0.0), d0 < 0.0);
    let origin = wu.cam.xyz + ray * start;
    var view_depth = 0.0;
    if UW_WAVE_OPTICS {
        view_depth = uw_forward_depth(ndc, vec2i(i.clip.xy));
    } else {
        view_depth = w_scene_depth(uv);
    }
    let raw_hit = view_depth / max(dot(ray, wu.fwd.xyz), 1e-4);
    let hit = select(1e9, clamp(raw_hit, 0.0, 1e9), raw_hit >= 0.0 && raw_hit <= 1e12);
    var receiver_normal = vec3f(0., 1., 0.);
    if UW_DIVE_DAYLIGHT {
        // Camera-relative derivatives keep centimetre detail far from the world origin.
        let receiver = ray * min(hit, 200.);
        let face = cross(dpdx(receiver), dpdy(receiver));
        let oriented = face * select(-1., 1., dot(face, -ray) >= 0.);
        receiver_normal = uw_finite3(oriented * inverseSqrt(max(dot(face,face), 1e-18)), vec3f(0., 1., 0.));
        if dry && !film_pixel { discard; }
    }
    if inland {
        if film_pixel { return vec4f(0., 0., 0., film); }
        let shown = uw_inland_light(i, ray, pixel_cone, hit, start, film, foot, dims);
        if UW_MENISCUS {
            // Where the underside survives clipping it is opaque. Do not
            // expose that reverse face through the dry part of the port.
            let opaque = d0 > 0. && d0 >= to_near.y;
            let edge = select(smoothstep(0., 0.85, uw_mx), 1., opaque);
            let lens_m = dot(to_near, wu.fwd.xyz) * wu.inland_bed.w;
            let coverage = uw_port_coverage(d0, lens_m, edge);
            return vec4f(shown.rgb * coverage, mix(film, 1., coverage));
        }
        return shown;
    }
    w_expo_set(origin.xz); // (iteration 2, exposure) the place's swell share and waves, as the surface's
    let ocean = wo_ocean_clarity(origin.x);
    let cove = wo_cove(origin.xz);
    var scatter = mix(mix(WO_BAY_S, WO_COAST_S, ocean), WO_COVE_S, cove);
    var ext = mix(mix(WO_BAY_A, WO_COAST_A, ocean), WO_COVE_A, cove) + scatter;
    var kd = wo_marine_kd(ocean,cove);
    if look.cove.z > 0.5 {ext = wo_marine_ext(ocean,cove,scatter);}
    // (`--dive-radiance` and baseline `!UW_OPTICS`) the water the eye is in (eo-water `dive`)
    var water: UwWater;
    let grain_scatter = scatter; // (the grains' as before)
    if UW_RADIANCE || !UW_OPTICS || W_PROFILES {
        water = uw_water(ocean);
        ext = water.c;
        scatter = water.b;
        kd = water.kd;
    }
    // Diffuse skylight penetrates suspended sediment farther than image contrast.
    var diffuse_depth = mix(1.0, 0.63, cove);
    let daylight = select(0.0, cove, look.cove.y > 0.0);
    if (daylight > 0.0) {
        diffuse_depth = mix(diffuse_depth, 0.75 * wo_daylight_ratio(ext, look.cove.y), daylight);
    }
    if look.cove.z > 0.5 || W_PROFILES { diffuse_depth=0.75*lk_luma(kd)/max(lk_luma(ext),0.001); }
    var limit = 10.0 / min(ext.r, min(ext.g, ext.b));
    if UW_RADIANCE || !UW_OPTICS || W_PROFILES {
        // Keep the full Snell's window and overhead wave interface unclipped even in turbid bay water.
        limit = 10.0 / min(kd.r, min(kd.g, kd.b));
    }
    var path = min(max(hit - start, 0.0), limit);
    var surface = false;
    if (d0 > 0.0 && rise > 0.001) {
        let t = d0 / rise;
        if (t < path) {
            path = t;
            surface = true;
        }
    }
    if UW_DIVE_DAYLIGHT && d0 > 0. {
        // The tangent over the eye is valid only near the waterline. Looking
        // up from depth, solve against the swell at the ray's entry instead.
        let near_surface = 1.-smoothstep(0.06,0.65,d0);
        let projected_rise = mix(ray.y, rise, near_surface);
        path = min(max(hit-start,0.),limit);
        surface = false;
        if projected_rise > 0.001 {
            let initial_depth = mix(max(wu.grid.z-origin.y,0.), d0, near_surface);
            var t = initial_depth/projected_rise;
            // Beyond optical visibility the interface has negligible radiance.
            if t < path + 2./projected_rise {
                let projected = origin.xz + ray.xz*t;
                let amp = wg_cascade_amp(projected.x);
                let swell = textureSampleLevel(w_disp,w_repeat,w_casc_uv(projected,0u),0u,0.).y*amp.x
                          + textureSampleLevel(w_disp,w_repeat,w_casc_uv(projected,1u),1u,0.).y*amp.y;
                let height = wu.grid.z + swell * w_wave_ramp(w_field_at(projected)) * wu.flags.w;
                // Require the wave surface to stand above eye depth on grazing rays so deep Pacific
                // swell troughs never collapse `path -> 0` into pitch-black horizon slivers.
                let dh = mix(height - origin.y, d0, near_surface);
                if dh > 0.02 || projected_rise >= 0.08 {
                    t = max(0.02 / max(projected_rise, 0.02), max(0.0, dh) / projected_rise);
                    if t < path { path = t; surface = true; }
                }
            }
        }
    }
    let end = origin + ray * path;
    var down0 = max(d0, 0.0);
    if UW_DIVE_DAYLIGHT {
        down0 = mix(down0,max(wu.grid.z-origin.y,0.),smoothstep(0.08,1.5,down0));
    }
    let down1 = select(max(down0 - ray.y * path, 0.0), 0.0, surface);
    let sun = normalize(look.key_dir.xyz);
    let sun_up = wo_refracted_sun_up(sun);
    let entry = origin + sun_up * (down0 / max(sun_up.y, 0.1));
    let open_sun = uw_open_sun(sun);
    // the cloud decks' and the sun shadow's transmission at the eye's entry
    let cam_light = vec2<f32>(sky_cloud_transmittance(entry), w_shadow(entry, vec3<f32>(0.0, 1.0, 0.0)));
    var direct = open_sun * cam_light.x * cam_light.y;
    // (`--no-dive-shade`: 1) the share of the sky the sightline's water sees
    var beam_sky = 1.0;
    var debug = vec3<f32>(cam_light.x * cam_light.y, 1.0, 0.0); // (`EO_UW_DEBUG`)
    // (`--dive-shafts`) the sun along the sightline with each tap's wave focus and canopy
    var direct_shaft = direct;
    if UW_SHADE || UW_CLOUD_SHADOW || UW_SHAFTS {
        // Each lit point's own entry: the volume's along the sightline, the bed's and the surface's below.
        // The submerged pass finishes after temporal reconstruction. A
        // screen-space hash here stays visible as stationary grain. Use
        // midpoint quadrature of the same world-space light distribution.
        let jitter = select(fract(52.9829189 * fract(dot(i.clip.xy, vec2<f32>(0.06711056, 0.00583715)))), 0.5, UW_WAVE_OPTICS);
        let shaft_sun_ext = select(lk_luma(ext), lk_luma(mix(kd, ext, 0.22)), UW_RADIANCE);
        let beam_raw = uw_beam_light(origin, ray, path, down0, lk_luma(ext), shaft_sun_ext, sun_up, jitter, cam_light);
        let beam = clamp(uw_finite3(beam_raw, vec3<f32>(cam_light.x * cam_light.y, 1.0, cam_light.x * cam_light.y)), vec3<f32>(0.0), vec3<f32>(8.0));
        direct = open_sun * beam.x;
        beam_sky = beam.y;
        debug = vec3<f32>(beam.xy, 0.0);
        direct_shaft = open_sun * beam.z;
    }
    // The entry hemisphere illuminates the suspended volume even in
    // bridge shadow. The diffuse irradiance includes sky and ambient fill.
    let ambient_open = uw_ambient_open();
    let ambient = ambient_open * beam_sky;
    var surface_share = vec3f(1.0);
    var volume_share = vec3f(1.0);
    if UW_CLEAR_WATER && W_PROFILES && !UW_RADIANCE {
        // The asymptotic field redistributes the whole incident beam. Right
        // at the surface the sun is still directional. Normalize the diffuse
        // field's zenith to the transmitted sky, preserving the local shadow
        // and canopy weights. The volume approaches the mixed field over a
        // transport mean free path, 1 / (b * (1 - g)), at the midpoint depth.
        let open_ed = ambient_open + open_sun * max(sun.y, 0.0);
        surface_share = uw_surface_fraction(i.window_zenith, open_ed, water.zenith);
        volume_share = uw_diffuse_fraction(surface_share, water.b * (1.0 - WO_PHASE_G), 0.5 * (down0 + down1));
    }
    // Lightweight baseline underwater medium (`!UW_OPTICS`, default `--quality medium`):
    // Beer-Lambert water volume absorption, rippling underside surface refraction + Snell's window
    // sky cone, and smooth waterline meniscus — skipping heavy grains/caustics/SSR loops.
    if !UW_OPTICS {
        let ed0 = ambient + direct * max(sun.y, 0.0);
        let path_ext = uw_profile_extinction(kd, ext, ocean, path, ray.y);
        var sky = vec3f(0.0);
        var transmitted = 0.0;
        var bnd = vec3<f32>(0.0);
        var bnd_ext = path_ext;
        if (surface) {
            var sl = i.tilt;
            let amp = wg_cascade_amp(end.x);
            let wr = w_wave_ramp(w_field_at(end.xz)) * wu.flags.w;
            for (var c = 1u; c < 3u; c++) {
                sl += textureSampleLevel(w_deriv, w_repeat, w_casc_uv(end.xz, c), c, 0.0).xy * amp[c] * wr;
            }
            let n = normalize(vec3<f32>(-sl.x, 1.0, -sl.y));
            let cos_s = max(dot(ray, n), 0.0);
            let cos_c = sqrt(1.0 - 1.0 / (WO_IOR * WO_IOR));
            let window = uw_window(ray, n, pixel_cone, 0.0);
            let f = window.w;
            let mirror = reflect(ray, n);
            let rim_glow = smoothstep(cos_c - 0.28, cos_c, cos_s);
            let tir_dir = mix(mirror.y, max(mirror.y, 0.25), rim_glow * 0.65);
            bnd = ed0 * surface_share * uw_field(water, tir_dir);
            if !UW_CLEAR_WATER || !W_PROFILES {
                let win = smoothstep(cos_c - 0.05, cos_c + 0.16, cos_s);
                bnd_ext = mix(path_ext, kd * mix(0.60, 0.68, ocean), max(win, smoothstep(0.08, 0.55, ray.y) * 0.72));
            }
            if (f < 0.999 && (UW_WAVE_OPTICS || cos_s > cos_c + 1e-4)) {
                w_atmo_g = i.atmo_gain;
                let air = refract(ray, -window.xyz, WO_IOR);
                if (dot(air, air) > 1e-4) {
                    let air_dir = normalize(vec3<f32>(air.x, max(air.y, 0.002), air.z));
                    let f_soft = select(max(f, 1.0 - smoothstep(cos_c, cos_c + mix(0.08, 0.03, ocean), cos_s)), f, UW_WAVE_OPTICS);
                    let light = uw_air_light(end, air_dir);
                    let air_rad = uw_finite3(light.scene * (WO_IOR * WO_IOR), bnd);
                    bnd = mix(air_rad, bnd, f_soft);
                    sky = light.sky;
                    transmitted = 1.0 - f_soft;
                }
            }
        } else if (hit - start < limit) {
            let scene_b = max(uw_finite3(textureLoad(w_scene, vec2<i32>(i.clip.xy), 0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
            bnd = scene_b * exp(-kd * down1);
        }
        let source = uw_profile_source(water, ed0 * volume_share, path_ext, ray.y, sky, transmitted);
        let vol_b = source * uw_skylight_path(path_ext, kd, path, down0, down1);
        let vol_b_fb = max(ed0 * uw_field(water, clamp(ray.y, -1.0, 1.0)) * exp(-kd * down0), vec3<f32>(1e-4));
        let vol_b_safe = max(uw_finite3(vol_b, vol_b_fb), vec3<f32>(0.0));
        let bnd_safe = max(uw_finite3(bnd, vec3<f32>(0.0)), vec3<f32>(0.0));
        var shown_b = clamp(uw_finite3((bnd_safe * exp(-bnd_ext * path) + vol_b_safe) * i.exposure, vol_b_fb * i.exposure), vec3<f32>(0.0), vec3<f32>(1e4));
        if UW_MENISCUS {
            if film_pixel {
                return vec4<f32>(0.0, 0.0, 0.0, film);
            }
            shown_b = shown_b * (1.0 - film) + foot * (ambient + open_sun * max(sun.y, 0.0)) / WG_PI * i.exposure;
        }
        let disp_b = uw_display(shown_b, i.clip, dims);
        if UW_MENISCUS {
            let sub_t = select(
                min(smoothstep(0.0, 0.85, uw_mx), mix(smoothstep(0.0, 0.05, d_near), 1.0, smoothstep(2e-5, 8e-5, uw_grad))),
                1.0,
                d0 > 0.25,
            );
            return vec4<f32>(disp_b.rgb * sub_t, mix(film, 1.0, sub_t));
        }
        return disp_b;
    }
    let back = select(scatter * mix(mix(WO_BAY_BB, WO_COAST_BB, ocean), 0.045, cove), water.bb, W_PROFILES);
    let multiple = 1.32 * back / (ext - scatter + back);
    // The same converging beam crosses the suspended material before it
    // lights the bed. Sample it within one optical mean free path of the eye.
    let scatter_t = min(0.5 * path, 1.0 / lk_luma(ext));
    let scatter_depth = mix(down0, down1, scatter_t / max(path, 1e-5));
    // Suspended sediment blurs wave focusing as the direct beam loses coherence.
    var beam_fraction = select(exp(-cove * scatter_depth * 1.5), exp(-lk_luma(ext)*scatter_depth/max(sun_up.y,0.1)), look.cove.z>0.5);
    if UW_DIVE_DETAIL {
        // The camera integrates shafts through a stretch of water. Project
        // that stretch onto the wave field along the refracted sun direction.
        // Fine focusing survives on a short receiver or along the beam itself.
        let projected_ray = ray.xz - sun_up.xz * (ray.y / max(sun_up.y, 0.1));
        let footprint = length(projected_ray) * min(path, 2.0 / lk_luma(ext));
        let aperture = 3.0 * wu.sizes.w / 256.0; // w_caustic's slope baseline
        beam_fraction *= inverseSqrt(1.0 + footprint / aperture);
    }
    let beam_focus = mix(1.0, w_caustic(origin + ray * scatter_t, scatter_depth, sun_up), beam_fraction);
    let shade_near = reef_transmission(origin + ray*(0.45*scatter_t), sun_up);
    let shade_far = reef_transmission(origin + ray*min(path,1.65*scatter_t), sun_up);
    let volume_light = 0.5*(shade_near+shade_far);
    var vol = volume_light.y * ambient * (scatter * 0.25 + ext * multiple) * uw_integral(ext, path, down0 * diffuse_depth, down1 * diffuse_depth, 0.75)
        + direct * (volume_light.x * scatter * wo_phase(dot(ray, sun_up)) * beam_focus + volume_light.y * ext * multiple / WG_PI)
          * uw_integral(ext, path, down0, down1, max(sun_up.y, 0.1));
    if UW_DIVE_DAYLIGHT {
        // Broad skylight fills the stand through gaps in the canopy. Only the
        // unscattered sun follows a narrow shadow. Use measured Kd for the fill.
        let diffuse_source = (ambient + direct * multiple) / WG_PI;
        let sky_path = uw_skylight_path(ext, kd, path, down0, down1);
        let sun_path = uw_integral(ext, path, down0, down1, max(sun_up.y, 0.1));
        vol = diffuse_source * scatter * sky_path
            + direct * scatter * wo_phase(dot(ray, sun_up)) * beam_focus * volume_light.x * sun_path;
        if UW_SHAFTS {
            vol = diffuse_source * scatter * sky_path + direct_shaft * scatter * wo_phase(dot(ray, sun_up)) * sun_path;
        }
    }
    // (`--dive-radiance`) The diffuse light by direction: the asymptotic field's
    // source along the sightline, J = L(mu) (c_eff - Kd mu) Ed(depth), so an endless
    // sightline at one depth sees L(mu) Ed there (eo-water `dive::radiance_nodes`):
    // bright looking up, dim level, darkest looking down. Ed under the surface over
    // the sightline is the sky's (the share a deck leaves it) and the sun's broad
    // canopy-filtered downwelling flux; the sun's forward lobe adds crisp rays
    // through pinpoint canopy gaps and wave foci (`--dive-shafts`).
    // Macro silhouettes retain small-angle forward-scattered radiance in the near field
    // (Wells 1969 MTF) while converging smoothly toward full beam c at range. `path_ext`
    // never jumps on the boolean `surface`, eliminating any horizon/circle seam; Snell's
    // window air-sky transmission blends cleanly across the Fresnel factor `f` below.
    var path_ext = ext;
    var window_sky = vec3f(0.0);
    var window_transmission = 0.0;
    // A particle-rich profile has much higher beam extinction than diffuse
    // attenuation. The sky fills a hemisphere, so most forward-scattered
    // light still reaches the eye. Use the same directional transport as
    // the lightweight dive. Leave the optional shaft treatment independent.
    if W_PROFILES && !UW_RADIANCE {
        path_ext = uw_profile_extinction(kd, ext, ocean, path, ray.y);
    }
    if UW_RADIANCE {
        path_ext = uw_directional_extinction(kd, ext, ocean, path, ray.y);
        let canopy_sky = mix(0.36, 0.82, volume_light.y);
        let ed0 = ambient * canopy_sky + direct * max(sun.y, 0.0) * mix(volume_light.y, volume_light.x, 0.48);
        let source = uw_field(water, ray.y) * max(path_ext - kd * ray.y, vec3<f32>(0.0));
        // Collimated sun shafts attenuate gently along forward-scattered coastal path so
        // Pacific Reef godrays slice crisply down through the water column while Bay stays subtle.
        let shaft_ext = mix(ext, mix(kd, ext, 0.32), ocean);
        let sun_path = uw_integral(shaft_ext, path, down0, down1, max(sun_up.y, 0.1));
        var sun_lit = direct * beam_focus * volume_light.x;
        var shaft_gain = 1.0;
        if UW_SHAFTS {
            let shaft_dir = smoothstep(-0.65, -0.10, dot(ray, sun_up)) * smoothstep(-0.42, 0.04, ray.y);
            let shaft_span = min(path, min(14.0, 2.6 / max(lk_luma(kd), 0.05)));
            let shaft_min_d = max(down0 - max(ray.y, 0.0) * shaft_span, 0.0);
            let shaft_vis = smoothstep(0.006, 0.040, exp(-lk_luma(mix(kd, ext, 0.22)) * shaft_min_d / max(sun_up.y, 0.1)));
            sun_lit = mix(sun_lit, direct_shaft * mix(0.55, 2.45, ocean), shaft_dir * shaft_vis);
            shaft_gain = mix(1.0, mix(1.25, 2.90, ocean), shaft_dir * shaft_vis);
        }
        let sun_glare = mix(0.36, 1.0, ocean) * smoothstep(-0.42, 0.10, ray.y);
        // Ensure clear coastal water has enough Tyndall scattering for visible sunbeams even ~90 deg off sun.
        let shaft_scatter = max(scatter, vec3<f32>(0.08, 0.17, 0.21) * mix(0.45, 1.0, ocean));
        let phase_shaft = mix(uw_phase_forward(dot(ray, sun_up)), 0.18 + 0.26 * max(dot(ray, sun_up), 0.0), 0.38);
        vol = ed0 * source * uw_skylight_path(path_ext, kd, path, down0, down1)
            + sun_lit * sun_glare * shaft_gain * shaft_scatter * phase_shaft * sun_path;
    }
    var boundary = vec3<f32>(0.0);
    var boundary_ext = path_ext;
    if (surface) {
        var slope = i.tilt;
        let amp = wg_cascade_amp(end.x);
        var foam = 0.0;
        var fine = 0.0;
        var first_band = 1u;
        if UW_DIVE_DAYLIGHT || UW_WAVE_OPTICS { slope = vec2f(0.); first_band = 0u; }
        var slope_power = 0.0;
        var resolution = vec4f(1.0);
        var gain = vec4f(1.0);
        let footprint = 2.0 * pixel_cone * path / max(ray.y, 0.06);
        if UW_DIVE_DAYLIGHT || UW_WAVE_OPTICS {
            let shore = w_field_at(end.xz);
            gain = vec4f(w_wave_ramp(shore));
            // Sheltered water can carry short wind waves under a pier even
            // when the long swell is absent. Match w_displacement's gains.
            if UW_WAVE_OPTICS && wv_feat(2048u) { gain = w_cascade_ramp(shore); }
            gain *= wu.flags.w;
            resolution = wg_band(footprint);
        }
        for (var c = first_band; c < 4u; c++) {
            let d = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(end.xz, c), c, 0.0);
            let resolved = resolution[c] * gain[c];
            if UW_WAVE_OPTICS {
                let scale = amp[c] * gain[c];
                slope_power += wu.wv_mss[c] * scale * scale * (1.0 - resolution[c]*resolution[c]);
            }
            slope += d.xy * amp[c] * resolved;
            foam = max(foam, mix(d.w, d.z, ocean));
            if UW_COASTAL_HABITAT && c >= 2u { fine += (d.x+d.y)*amp[c]; }
        }
        // The same moving capillary chop bends both views of the interface.
        let rough = wv_ripple(end.x);
        var chop_footprint = path / dims.y;
        var capillary_share = 1.;
        if UW_DIVE_DAYLIGHT || UW_WAVE_OPTICS {
            chop_footprint = footprint;
            capillary_share = 1. - smoothstep(0.012,0.045,chop_footprint);
        }
        var cap_bands = vec2f(1.0);
        if UW_WAVE_OPTICS {
            var omitted = dot(WC_GAIN, WC_GAIN) * (1.0 - capillary_share*capillary_share);
            if WC_FILTER {
                let bands = wc_bands(footprint, WC_SHORTEST_M);
                cap_bands = bands.xy;
                // Transfer only the power lost from the still-visible share.
                omitted += bands.z * capillary_share*capillary_share;
            }
            slope_power += omitted * wu.wv_mss.w * rough*rough;
        }
        slope += w_chop(end.xz, wu.cam.w, chop_footprint, 1.0, rough) + w_capillary(end.xz, cap_bands) * (rough*capillary_share);
        let n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
        // Above the critical angle the underside reflects only the water.
        let window = uw_window(ray, n, pixel_cone, slope_power);
        let f = window.w;
        let mirror = reflect(ray, n);
        boundary = ambient * (0.25 * scatter / ext + multiple)
            + direct * (scatter / ext * wo_phase(dot(mirror, sun_up)) + multiple / WG_PI);
        if UW_DIVE_DAYLIGHT {
            // The water mirrored by a grazing facet sees the same diffuse sky as the dive.
            boundary = scatter / ext * ((ambient + direct * multiple) / WG_PI + direct * wo_phase(dot(mirror,sun_up)));
        }
        if W_PROFILES && !UW_RADIANCE {
            boundary = (ambient + direct * max(sun.y, 0.0)) * surface_share * uw_field(water, mirror.y);
        }
        let cos_s = max(dot(ray, n), 0.0);
        let cos_c = sqrt(1.0 - 1.0 / (WO_IOR * WO_IOR));
        if UW_RADIANCE {
            // (`--dive-radiance`) past the critical angle the underside mirrors luminous mid-water
            // & silvery-turquoise critical-angle internal sheen rather than dark charcoal nadir.
            let rim_glow = smoothstep(cos_c - 0.38, cos_c, cos_s);
            let tir_mu = mix(max(mirror.y, 0.05), mix(0.32, 0.58, ocean), 0.52 + 0.48 * rim_glow);
            let wave_shimmer = 1.0 + 0.22 * smoothstep(0.04, 0.24, length(slope)) * (0.4 + 0.6 * rim_glow);
            boundary = (ambient + direct * max(sun.y, 0.0)) * uw_field(water, tir_mu) * wave_shimmer;
        }
        // A grazing facet can mirror a nearby submerged piling or seabed.
        // Use the opaque depth to reject samples in air and in front of the facet.
        if (f > select(0.02, 0.18, UW_RADIANCE || UW_KELP_FOREST) && mirror.y < -0.03) {
            for (var j = 0u; j < 5u; j++) {
                let distance = exp2(f32(j) - 2.0);
                let q = end + mirror * distance;
                let projected = w_to_screen(q);
                if (projected.z <= 0.0 || any(projected.xy <= vec2<f32>(0.0)) || any(projected.xy >= vec2<f32>(1.0))) { break; }
                let scene_z = w_scene_depth(projected.xy);
                let error = projected.z - scene_z;
                if (error >= 0.0 && error < distance * 0.45 && scene_z > w_view_depth(end)) {
                    var seen = max(uw_finite3(textureSampleLevel(w_scene, w_clamp, projected.xy, 0.0).rgb, boundary), vec3<f32>(0.0));
                    var refl_w = exp(-ext * distance) * w_edge(projected.xy);
                    if UW_WAVE_OPTICS {
                        // The depth belongs to the opaque scene, not the
                        // march point. Reject geometry above the interface
                        // and fade uncertain hits at the end of each step.
                        let seen_y = wu.cam.y + (q.y - wu.cam.y) * (scene_z / projected.z);
                        if seen_y >= end.y { continue; }
                        seen *= exp(-kd * max(wu.grid.z - seen_y, 0.0));
                        refl_w *= 1.0 - smoothstep(0.0, 0.45, error / distance);
                    } else if (UW_RADIANCE || UW_KELP_FOREST) {
                        // Attenuate reflected submerged geometry by its downwelling water depth
                        // so choppy Pacific underside waves never splatter bright unattenuated kelp confetti.
                        seen *= exp(-kd * max(wu.grid.z - q.y, 0.0));
                        refl_w *= smoothstep(0.18, 0.60, f) * mix(1.0, 0.25, ocean);
                    }
                    boundary = mix(boundary, seen, refl_w);
                    break;
                }
            }
        }
        if W_PROFILES && !UW_RADIANCE && !UW_CLEAR_WATER {
            let win = smoothstep(cos_c - 0.05, cos_c + 0.16, cos_s);
            boundary_ext = mix(path_ext, kd, max(win, smoothstep(0.08, 0.55, ray.y) * 0.72));
        }
        if UW_RADIANCE {
            // Overhead wave underside & Snell's window carry diffuse downwelling light (`kd`),
            // keeping both Pacific Snell's cone and SF Bay overhead surface light clearly legible.
            let win = smoothstep(cos_c - 0.08, cos_c + 0.16, cos_s);
            let up_glow = smoothstep(0.05, 0.50, ray.y);
            boundary_ext = mix(path_ext, kd * mix(0.42, 0.60, ocean), max(win, up_glow * 0.85));
        }
        if (f < 0.999 && (UW_WAVE_OPTICS || cos_s > cos_c + 1e-4)) {
            w_atmo_g = i.atmo_gain;
            let air = refract(ray, -window.xyz, WO_IOR);
            if (dot(air, air) > 1e-4) {
                let air_dir = normalize(vec3<f32>(air.x, max(air.y, 0.002), air.z));
                // Radiance / n² is invariant across a lossless interface; keep Snell's window crisp
                // across wave-tilted crests while feathering the critical-angle rim smoothly.
                let f_soft = max(f, 1.0 - smoothstep(cos_c, cos_c + mix(0.08, 0.025, ocean), cos_s));
                let f_blend = select(f, f_soft, UW_RADIANCE && !UW_WAVE_OPTICS);
                let light = uw_air_light(end, air_dir);
                let air_rad = uw_finite3(light.scene * (WO_IOR * WO_IOR), boundary);
                boundary = mix(air_rad, boundary, f_blend);
                window_sky = light.sky;
                window_transmission = 1.0 - f_blend;
            }
        }
        // Whitecap bubbles diffuse incident light on the underside.
        var cover = smoothstep(0.08, 0.65, foam);
        var transmission = 1.;
        if UW_COASTAL_HABITAT {
            // A compressing crest is a candidate for breaking. Only part of
            // its length spills. Use the same patch coverage as the surface.
            cover = 0.;
            if foam > 0.02 {
                w_fp_lat = max(0.001, 2.*pixel_cone*path);
                let far = smoothstep(0.15,0.6,w_fp_lat/max(abs(dot(n,ray)),0.08));
                cover = w_whitecap(foam, fine, end.xz, wu.cam.w, 1., far);
            }
            // The top returns 0.40–0.58 of incident light. The underside
            // can diffuse at most the remaining flux toward the swimmer.
            transmission = 1.-mix(0.4,0.58,smoothstep(0.3,0.9,cover));
        }
        if UW_RADIANCE || UW_KELP_FOREST {
            // Keep underside breaking-wave foam as translucent bubbly lace rather than an opaque flat mint disc.
            cover *= 0.24 * (0.55 + 0.45 * uw_value_noise(end * 4.5));
        }
        var foam_sun = direct;
        if UW_SHADE || UW_CLOUD_SHADOW { foam_sun = open_sun * uw_entry_light(end, 0.0, sun_up, cam_light, false).x; }
        boundary = mix(boundary, transmission * (ambient + foam_sun * max(sun.y, 0.0)) / WG_PI, cover);
        window_transmission *= 1.0 - cover;
    } else if (hit - start < limit) {
        // Only the incident sunlight is focused. Keep ambient in open shade.
        var direct_share = lk_luma(direct) / max(lk_luma(direct + ambient), 1e-5);
        // (`--no-dive-shade`, `--no-dive-cloud-shadow`: the eye's) (sun, sky) at this point's own entry
        var bed_entry = vec2<f32>(1.0);
        if UW_SHADE || UW_CLOUD_SHADOW {
            bed_entry = uw_entry_light(end, down1, sun_up, cam_light, true);
            direct_share = lk_luma(open_sun * bed_entry.x) / max(lk_luma(open_sun * bed_entry.x + ambient_open), 1e-5);
            debug.z = bed_entry.x;
        }
        if UW_DEBUG == 1u { return vec4<f32>(vec3<f32>(0.4 * w_caustic(end, down1, sun_up)), 1.0); }
        var focus = 1.0;
        if W_CAUSTIC_DETILE {
            // (`--no-caustic-detile`: the ripples' focus, blurred as one below) each cascade blurred at its own scale
            let metres = down1 / max(sun_up.y, 0.1);
            var scattered = select(0., metres * sqrt(1. - exp(-lk_luma(scatter) * metres)) * (1. - WO_PHASE_G), UW_DIVE_DAYLIGHT);
            if UW_WAVE_OPTICS {
                // Add the receiver pixel's projected variance to that of
                // the light beam before filtering each caustic cascade.
                let radius = path * pixel_cone / max(abs(dot(receiver_normal, ray)), 0.05);
                scattered = sqrt(scattered * scattered + radius * radius / 3.0);
            }
            focus = w_caustic_soft(end, down1, sun_up, cove, scattered);
        } else {
            focus = mix(1.0, w_caustic(end, down1, sun_up), w_focus_coherence(end.x, down1, sun_up.y, cove));
        }
        if UW_WAVE_OPTICS { focus = mix(1.0, focus, wu.flags.w); }
        var incident = mix(exp(-ext * mix(1.0, 0.63, cove) * down1 / 0.75),
            exp(-ext * down1 / max(sun_up.y, 0.1)) * focus, direct_share);
        if (daylight > 0.0) {
            incident = mix(incident, wo_daylight_bed(down1, ext, sun_up.y, direct_share, focus, look.cove.y), daylight);
        }
        if look.cove.z > 0.5 || W_PROFILES {
            let flux=exp(-kd*down1);
            let direct_beam=min(flux,exp(-ext*down1/max(sun_up.y,0.1)));
            incident=flux+direct_beam*direct_share*(focus-1.);
        }
        let bed_light = reef_transmission(end,sun_up);
        incident *= mix(bed_light.y,bed_light.x,direct_share);
        if UW_DIVE_DAYLIGHT {
            let metres = down1 / max(sun_up.y, 0.1);
            var obj_kd = kd;
            if UW_RADIANCE {
                // Broad-band amber/olive pigments (585-605 nm: bull kelp fucoxanthin,
                // orange sponges, bat stars, rockfish gold) attenuate slightly less rapidly
                // than deep 650 nm red (Pope & Fry 1997) without shifting kelp to salmon-peach
                // or grey basalt to mauve.
                obj_kd = mix(kd, vec3<f32>(kd.r * 0.72, kd.g * 0.96, kd.b * 0.91), ocean);
                boundary_ext = mix(path_ext, vec3<f32>(path_ext.r * 0.74, path_ext.g * 0.97, path_ext.b * 0.91), ocean);
            }
            let flux = exp(-obj_kd * down1);
            var beam = min(flux, exp(-ext * metres));
            if UW_RADIANCE {
                // Wave-focused caustics are macro convergence sheets (cm-dm scale): small-angle
                // forward scatter blurs fine folds, while sheet energy attenuates near obj_kd.
                beam = min(flux, exp(-mix(obj_kd, ext, 0.10) * metres));
            }
            let incidence = clamp(dot(receiver_normal, sun_up) / max(sun_up.y, 0.1), 0., 1.);
            // Small-angle scattering widens the solar image and erases fine
            // folds in the wave focus with depth, even on a sun-facing surface.
            let baseline = 3. * wu.sizes.w / 256.;
            let angular_spread = sqrt(1. - exp(-lk_luma(scatter)*metres)) * (1. - WO_PHASE_G);
            let blur = metres * angular_spread / baseline;
            var focus_change = (focus - 1.) / (1. + blur*blur);
            if W_CAUSTIC_DETILE { focus_change = focus - 1.; } // (the scatter's blur is in `w_caustic_soft`)
            if UW_RADIANCE && !UW_WAVE_OPTICS && receiver_normal.y > 0.05 && down1 < 18.0 && ray.y < 0.25 {
                let web = uw_caustic_web(end.xz + sun_up.xz * metres, wu.cam.w);
                let web_mask = smoothstep(0.05, 0.55, receiver_normal.y) * exp(-0.075 * down1) * mix(0.20, 1.0, ocean);
                focus_change += web * 1.15 * web_mask;
            }
            let canopy_sun = select(bed_light.x, mix(bed_light.y * 0.42, 1.0, bed_light.x), UW_RADIANCE);
            var sun_part = beam * (direct_share * incidence);
            if UW_SHADE || UW_CLOUD_SHADOW {
                // The drawn bed carries the open sun and sky (the marine beds are lit
                // unshadowed), so, as under the kelp canopy, take out the share its entry
                // does not get. A term whose switch is off stays as before: the eye's,
                // folded into the share, not taken out (both off: the earlier bed).
                let kept = select(cam_light.x, 1., UW_CLOUD_SHADOW) * select(cam_light.y, 1., UW_SHADE);
                let through = select(1., bed_entry.x / kept, kept > 1e-4);
                sun_part = beam * (lk_luma(open_sun * kept) / max(lk_luma(open_sun * kept + ambient_open), 1e-5) * incidence);
                incident = (flux - sun_part) * bed_light.y * bed_entry.y + sun_part * canopy_sun * through * (1. + focus_change);
            } else {
                incident = (flux - sun_part) * bed_light.y + sun_part * canopy_sun * (1. + focus_change);
            }
        }
        let scene_bed = max(uw_finite3(textureLoad(w_scene, vec2<i32>(i.clip.xy), 0).rgb, vec3<f32>(0.0)), vec3<f32>(0.0));
        boundary = scene_bed * max(uw_finite3(incident, vec3<f32>(0.0)), vec3<f32>(0.0));
    }
    if W_PROFILES && !UW_RADIANCE {
        let ed0 = ambient * volume_light.y + direct * max(sun.y, 0.0) * volume_light.x;
        let source = uw_profile_source(water, ed0 * volume_share, path_ext, ray.y, window_sky, window_transmission);
        vol = source * uw_skylight_path(path_ext, kd, path, down0, down1);
        if UW_SHAFTS {
            vol += direct_shaft * scatter * wo_phase(dot(ray, sun_up)) * uw_integral(ext, path, down0, down1, max(sun_up.y, 0.1));
        }
    }
    var silt = vec2<f32>(2.0);
    if UW_SILT_PATCHES {
        silt = vec2<f32>(uw_silt(origin + ray * 0.25), uw_silt(origin + ray * 0.75));
        // A cloud of silt within the first few metres scatters more light toward
        // the eye than a clear lens: the share of the in-scatter gathered there
        // follows half the patch's excess (x0.55 to x1.5), the rest is the far
        // water's. INFERRED: half, as the patch's silt is part of the water's
        // measured scattering, not added to it.
        let near = 0.5 * (uw_silt(origin + ray * min(1.2, 0.5 * path)) + uw_silt(origin + ray * min(3.0, 0.8 * path)));
        let near_share = 1.0 - exp(-lk_luma(ext) * min(path, 3.0));
        vol *= 1.0 + near_share * 0.5 * (near - 1.0);
    }
    var grains = 0.0;
    // Unresolved sediment already contributes to the measured scattering
    // coefficient. Reserve visible aggregates for the explicit particle modes.
    if !UW_MOTES && (!UW_WAVE_OPTICS || UW_SILT_PATCHES) {
        grains = uw_grains(origin, ray, path, lk_luma(ext), select(select(0.0, cove, look.cove.x > 0.0), 1., UW_DIVE_DAYLIGHT), pixel_cone, silt);
    }
    let vol_fb = select(
        max(ambient * (scatter * 0.25 + ext * multiple) * exp(-ext * down0), vec3<f32>(1e-4)),
        max((ambient + direct * max(sun.y, 0.0)) * uw_field(water, clamp(ray.y, -1.0, 1.0)) * exp(-kd * down0), vec3<f32>(1e-4)),
        UW_RADIANCE,
    );
    let safe_vol = max(uw_finite3(vol, vol_fb), vec3<f32>(0.0));
    let safe_bnd = max(uw_finite3(boundary, vec3<f32>(0.0)), vec3<f32>(0.0));
    // (`--water-line`) Near the surface the water keeps its own colour. The
    // light a sightline scatters there is all but direct low sun, which drew a
    // tan murk under the same water that reads green deeper: the volume's
    // colour is at least what 2.5 m of this water lets down, its brightness
    // unchanged (INFERRED: skylight and multiple scattering carry the water's
    // colour to the top of the column).
    var shallow_tint = vec3f(1.0);
    if UW_WATER_LINE {
        let t_w = exp(-kd * max(2.5 - down0, 0.0));
        shallow_tint = t_w / max(lk_luma(t_w), 1e-3);
    }
    var radiance = safe_bnd * exp(-boundary_ext * path) + safe_vol * shallow_tint
        + grains * grain_scatter * (ambient + direct * 0.25) * exp(-ext * diffuse_depth * down0 / 0.75);
    if UW_MOTES {
        // (`--dive-motes`, in place of the grains) the flocs and the marine snow near the eye,
        // shaded by overhead kelp canopy so specks in canopy shade never glow neon-bright.
        let mw = uw_water(ocean);
        let ed0 = ambient * mix(0.55, 1.0, volume_light.y) + direct * max(sun.y, 0.0) * mix(volume_light.y, volume_light.x, 0.45);
        radiance = uw_motes(radiance, origin, ray, path, down0, mw, ed0, ocean, pixel_cone, vec3f(i.sway.x, 0.0, i.sway.y), sun_up);
    }
    radiance = max(uw_finite3(radiance, safe_vol), vec3<f32>(0.0));
    // the dive exposure (`UW_DEPTH_EXPOSURE`; 1 without it), then the display transform
    if UW_DEBUG == 1u { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    if UW_DEBUG == 2u { return vec4<f32>(debug, 1.0); }
    var exposure = i.exposure;
    if UW_DEPTH_EXPOSURE && UW_METER {
        // Compensate dive meter for overhead kelp canopy shade (binding 20 is fragment-only),
        // keeping Pacific dives rich & punchy while tapering smoothly looking up at Snell's window.
        let cam_canopy = reef_transmission(wu.cam.xyz, sun_up);
        let sun_share = lk_luma(open_sun * max(sun.y, 0.0)) / max(lk_luma(open_sun * max(sun.y, 0.0) + ambient_open), 1e-4);
        let canopy_ed = mix(mix(0.55, 1.0, cam_canopy.y), mix(cam_canopy.y, cam_canopy.x, 0.25), sun_share);
        let raw_gain = clamp(pow(1.0 / max(canopy_ed, 0.34), 0.40), 1.0, 1.50);
        let up_taper = 1.0 - 0.95 * smoothstep(-0.05, 0.48, wu.fwd.y);
        exposure *= mix(1.0, raw_gain, up_taper);
    }
    exposure = clamp(uw_finite3(exposure, vec3<f32>(1.0)), vec3<f32>(0.1), vec3<f32>(64.0));
    var shown = clamp(uw_finite3(radiance * exposure, safe_vol * exposure), vec3<f32>(0.0), vec3<f32>(1e4));
    if UW_MENISCUS {
        if film_pixel {
            // the film over the air's frame (premultiplied: the frame times 1 - film)
            return vec4<f32>(0.0, 0.0, 0.0, film);
        }
        // the meniscus' foot mirrors the surface's mean radiance (the sky's irradiance over pi)
        shown = shown * (1.0 - film) + foot * (ambient + open_sun * max(sun.y, 0.0)) / WG_PI * exposure;
    }
    let disp_out = uw_display(shown, i.clip, dims);
    if UW_MENISCUS {
        if UW_WAVE_OPTICS {
            // The close dive camera and the surface camera have different
            // near planes. A fixed depth cutoff can expose the air image
            // through the underside until an entire strip switches at once.
            let near_m = dot(to_near, wu.fwd.xyz);
            let edge = smoothstep(0.0, 0.85, uw_mx);
            let coverage = uw_port_coverage(d0, near_m, edge);
            return vec4f(disp_out.rgb * coverage, mix(film, 1., coverage));
        }
        let sub_t = select(
            min(smoothstep(0.0, 0.85, uw_mx), mix(smoothstep(0.0, 0.05, d_near), 1.0, smoothstep(2e-5, 8e-5, uw_grad))),
            1.0,
            d0 > 0.25,
        );
        return vec4<f32>(disp_out.rgb * sub_t, mix(film, 1.0, sub_t));
    }
    return disp_out;
}
