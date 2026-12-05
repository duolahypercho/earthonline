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

@vertex
fn uw_vs(@builtin(vertex_index) vi: u32) -> UwView {
    let xz = wu.cam.xz;
    let spacing = wg_spacing(0.0, wu.fwd.w);
    w_expo_set(xz); // (iteration 2, exposure) the waves over the eye, as the surface's vertex
    let y = uw_height(xz, spacing);
    let slope = (vec2<f32>(uw_height(xz + vec2<f32>(spacing, 0.0), spacing),
                           uw_height(xz + vec2<f32>(0.0, spacing), spacing)) - y) / spacing;
    var out: UwView;
    out.clip = vec4<f32>(f32(i32(vi & 1u) * 4 - 1), f32(i32(vi >> 1u) * 4 - 1), 0.0, 1.0);
    out.to_near = vec3f(0.);
    if UW_DIVE_DETAIL { out.to_near = uw_relative_near(out.clip.xy); }
    // Across the near plane depth below the tangent wave is affine in screen XY.
    // If all four corners and the eye are in air, every fragment would discard.
    if (wu.cam.y >= y) {
        var wet_corner = false;
        for (var k = 0u; k < 4u; k++) {
            let corner = vec2f(f32(k & 1u), f32(k >> 1u)) * 2.0 - 1.0;
            let h = wu.inv_view_proj * vec4f(corner, 1.0, 1.0);
            var delta = h.xyz / h.w - wu.cam.xyz;
            if UW_DIVE_DETAIL { delta = uw_relative_near(corner); }
            wet_corner = wet_corner || y - wu.cam.y - delta.y + dot(slope, delta.xz) > -0.001;
        }
        if (!wet_corner) {out.clip = vec4f(0., 0., 0., 1.);}
    }
    out.level = y;
    out.tilt = slope;
    out.atmo_gain = w_atmo_gain();
    out.exposure = vec3<f32>(1.0);
    if (UW_DEPTH_EXPOSURE) {
        // Open the camera for the downwelling light lost between the surface and eye.
        // Meter green-weighted luminance. Four stops of
        // travel preserve a dark deep field. At the interface the gain is exactly one.
        let cove = wo_cove(xz);
        let ext = mix(mix(WO_BAY_A + WO_BAY_S, WO_COAST_A + WO_COAST_S, wg_ocean(xz.x)), WO_COVE_A + WO_COVE_S, cove);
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
            light = exp(-wo_marine_kd(wg_ocean(xz.x),cove)*depth);
        }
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
            out.exposure = uw_meter(wg_ocean(xz.x), mix(depth, max(wu.grid.z - wu.cam.y, 0.0), smoothstep(0.08, 1.5, depth)), wu.fwd.y);
        }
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
    return w;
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
fn uw_meter(ocean: f32, depth: f32, fwd_y: f32) -> vec3<f32> {
    let w = uw_water(ocean);
    let light = exp(-w.kd * depth);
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
    // Keep Pacific sapphire-emerald jewel color intact (subtle 16% red adaptation, capped at 1.12x)
    // while giving turbid SF Bay modest olive-cast compensation (36%, capped at 1.42x).
    let wb_power = mix(0.36, 0.16, ocean);
    let wb_min = mix(0.72, 0.88, ocean);
    let wb_max = mix(1.42, 1.12, ocean);
    let balance = clamp(pow(level / max(light, vec3f(1e-4)), vec3f(wb_power)), vec3f(wb_min), vec3f(wb_max))
        * mix(vec3f(1.0), vec3f(0.98, 0.96, 1.12), ocean);
    return balance * gain;
}

// The sun's single scatter off the forward lobe alone (`wo_phase` without its
// isotropic 30 %, which the diffuse field `uw_field` already carries): a single
// clean coastal forward lobe softly capped near cos_t = 1 so sunward views carve
// crisp diagonal god-rays without clipping the solar core into a broad white fog blob.
fn uw_phase_forward(cos_t: f32) -> f32 {
    let g = 0.86;
    let g2 = g * g;
    return 0.78 * ((1.0 - g2) / (4.0 * WG_PI)) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 0.055), 1.5);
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

// Use the actual frame along the bent ray where it projects on screen.
// Off screen the atmosphere supplies the sky and the scene probe the skyline.
fn uw_air_light(p: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var radiance = w_drawn_sky(dir, w_atmo_dome(dir));
    if (wu.flags.y > 0.5 && dir.y < 0.25) {
        radiance = mix(w_probe_sample(dir, 0.0), radiance, smoothstep(0.0, 0.25, dir.y));
    }
    let s = w_to_screen(p + dir * 1000.0);
    if (s.z > 0.0 && all(s.xy > vec2<f32>(0.0)) && all(s.xy < vec2<f32>(1.0))) {
        let view_depth = w_scene_depth(s.xy);
        var behind_surface = view_depth < 1e8 && view_depth > w_view_depth(p);
        if ((UW_RADIANCE || UW_KELP_FOREST) && behind_surface) {
            // Only refract genuine above-water geometry (piers, bridges, skyline):
            // never refract submerged distant kelp canopy blades through Snell's window.
            let s_ndc = vec2<f32>(s.x * 2.0 - 1.0, 1.0 - s.y * 2.0);
            let s_ray = normalize(uw_relative_near(s_ndc));
            let s_dist = view_depth / max(dot(s_ray, wu.fwd.xyz), 1e-4);
            behind_surface = (wu.cam.y + s_ray.y * s_dist) > wu.grid.z + 0.05;
        }
        if (behind_surface) {
            radiance = mix(radiance, textureSampleLevel(w_scene, w_clamp, s.xy, 0.0).rgb, w_edge(s.xy));
        }
    }
    return radiance;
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
const UW_MOTE_FINE_M: f32 = 0.09;
const UW_MOTE_COARSE_M: f32 = 0.22;

fn uw_mote_class(acc: vec4<f32>, origin: vec3<f32>, ray: vec3<f32>, t_min: f32, t_fade: f32, t_max: f32, cell_m: f32, salt: f32, occupancy: f32,
                 radius: vec2<f32>, steps: i32, pixel_cone: f32, w: UwWater, ed0: vec3<f32>, down0: f32, albedo: vec3<f32>, opacity: f32, sway: vec3<f32>) -> vec4<f32> {
    var out = acc;
    let q = (origin - UW_DRIFT * wu.cam.w - sway) / cell_m + salt;
    var cell = floor(q);
    let step = sign(ray);
    let stride = 1.0 / max(abs(ray), vec3<f32>(1e-6));
    var next = (step * (cell - q) + step * 0.5 + 0.5) * stride;
    // the water in front of a mote, by direction (the field the sightline sees)
    let behind_lit = uw_field(w, ray.y) * ed0 * exp(-w.kd * down0);
    let shade_k = (0.55 - 0.35 * ray.y) / WG_PI;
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
                let filtered = max(r, t * pixel_cone * 1.25);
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
                    let near_fade = smoothstep(t_min, t_fade, t);
                    let shape = 1.0 - smoothstep(0.12 * filtered, filtered, dist);
                    let cover = opacity * near_fade * (r / filtered) * (r / filtered) * shape * sqrt(max(shape, 0.0));
                    if (cover > 0.0) {
                        let depth = max(down0 - ray.y * t, 0.0);
                        let lit = lit_base * exp(-w.kd * depth);
                        let through = exp(-w.c * t);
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

fn uw_motes(radiance: vec3<f32>, origin: vec3<f32>, ray: vec3<f32>, path: f32, down0: f32, w: UwWater, ed0: vec3<f32>, ocean: f32, pixel_cone: f32, sway: vec3<f32>) -> vec3<f32> {
    let albedo = mix(vec3<f32>(0.28, 0.24, 0.17), vec3<f32>(0.42, 0.44, 0.40), ocean);
    let opacity = mix(0.42, 0.28, ocean);
    var acc = vec4<f32>(0.0);
    acc = uw_mote_class(acc, origin, ray, 0.14, 0.42, min(path, 0.72), UW_MOTE_FINE_M, 0.0, mix(0.65, 0.22, ocean), vec2<f32>(0.00018, 0.00048), 5, pixel_cone, w, ed0, down0, albedo, opacity, sway);
    acc = uw_mote_class(acc, origin, ray, 0.28, 0.72, min(path, min(2.5, 2.5 / max(w.c.g, 0.01))), UW_MOTE_COARSE_M, 17.0, mix(0.50, 0.16, ocean), vec2<f32>(0.00038, 0.00115), 6, pixel_cone, w, ed0, down0, albedo, opacity, sway);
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
// (`--dive-shafts`) 5 stratified jittered taps keep volumetric sunbeams crisp under the 10 ms frame budget.
const UW_SHAFT_TAPS: u32 = 5u;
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
        // Sample shafts through the near-to-mid kelp gallery where sunbeams carve crisp gaps.
        span = min(path, 2.4 / max(ext, 0.01));
    }
    var sun = 0.0;
    var weight = 0.0;
    var sky = 0.0;
    var sky_weight = 0.0;
    var shaft = 0.0;
    // Gate wave-focus/canopy lookups strictly outside the smooth blend range in `uw_fs`
    // (`ray.y > -0.14`, `dot > -0.20` and `exp > 0.015`) so downward floor pixels pay zero shaft work.
    let reads = UW_SHAFTS && ray.y > -0.14 && dot(ray, sun_up) > -0.20 && exp(-sun_ext * max(d0 - max(ray.y, 0.0) * span, 0.0) / mu) > 0.015;
    var swell_curv = 0.0;
    if reads {
        let mid_p = origin + ray * (0.5 * span);
        let mid_d = max(d0 - ray.y * (0.5 * span), 0.0);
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
            w = exp(-ext * t - sun_ext * (depth - d0) / mu);
        }
        let cover = k == 1u || k == 3u;
        let p = origin + ray * t;
        let light = uw_entry_light(p, depth, sun_up, cam, cover);
        sun += w * light.x;
        weight += w;
        if reads {
            let entry_xz = p.xz + sun_up.xz * (depth / mu);
            let curtain = 0.22 + 2.05 * uw_caustic_layer(entry_xz * 0.40, wu.cam.w);
            let gap = pow(max(reef_transmission(p, sun_up).x, 0.0), 1.55);
            let foc = clamp(uw_shaft_focus(p, depth, sun_up, ext, swell_curv), 0.15, 2.8) * curtain;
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

@fragment
fn uw_fs(i: UwView) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(w_depth));
    let uv = i.clip.xy / dims;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let near_h = wu.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    var to_near = near_h.xyz / near_h.w - wu.cam.xyz;
    if UW_DIVE_DETAIL { to_near = i.to_near; }
    let ray = normalize(to_near);
    let pixel_cone = 0.5 * max(length(dpdx(ray)), length(dpdy(ray)));
    let d0 = i.level - wu.cam.y;
    let rise = ray.y - dot(i.tilt, ray.xz);
    let d_near = d0 - rise * length(to_near);
    // Rasterization clips the sea inside the near plane. Continue the
    // wave across that plane so a crossing can show both media in a frame.
    let dry = d0 <= 0.0 && d_near <= 0.0;
    // (`--no-waterline-meniscus`: a hard edge) Where the surface crosses the
    // lens, water clings to it: a film thinning above the line and a meniscus
    // whose curved face bends the light away (a dark band) and, at its foot,
    // totally reflects the bright surface (a thin bright line). The band follows
    // the drawn waterline, about 1 % of the frame's height, its thickness
    // working along the line as the water sloshes. Dry pixels in the band are
    // drawn darkened over the air's frame (premultiplied blend), the rest are
    // left to it. INFERRED: the band's width and contrast are set by eye.
    var film = 0.0;
    var foot = 0.0;
    var film_pixel = false;
    if UW_MENISCUS {
        let grad = length(vec2<f32>(dpdx(d_near), dpdy(d_near)));
        let s = d_near / max(grad, 1e-9);
        let along = i.clip.x / dims.y;
        let wobble = 0.5 + 0.3 * sin(along * 7.3 + 0.9 * wu.cam.w) + 0.2 * sin(along * 17.9 - 1.7 * wu.cam.w);
        let w = 0.009 * dims.y * (0.65 + 0.7 * wobble);
        let x = s / w;
        film = 0.55 * exp(-x * x / select(0.2025, 0.49, s < 0.0));
        foot = 0.6 * exp(-(x - 0.85) * (x - 0.85) / 0.0484);
        film_pixel = dry && s > -2.5 * w;
    }
    if !UW_DIVE_DAYLIGHT && dry && !film_pixel { discard; }
    let start = select(0.0, max(d0 / min(rise, -1e-5), 0.0), d0 < 0.0);
    let origin = wu.cam.xyz + ray * start;
    let hit = w_scene_depth(uv) / max(dot(ray, wu.fwd.xyz), 1e-4);
    var receiver_normal = vec3f(0., 1., 0.);
    if UW_DIVE_DAYLIGHT {
        // Camera-relative derivatives keep centimetre detail far from the world origin.
        let receiver = ray * min(hit, 200.);
        let face = cross(dpdx(receiver), dpdy(receiver));
        let oriented = face * select(-1., 1., dot(face, -ray) >= 0.);
        receiver_normal = oriented * inverseSqrt(max(dot(face,face), 1e-18));
        if dry && !film_pixel { discard; }
    }
    w_expo_set(origin.xz); // (iteration 2, exposure) the place's swell share and waves, as the surface's
    let ocean = wg_ocean(origin.x);
    let cove = wo_cove(origin.xz);
    var scatter = mix(mix(WO_BAY_S, WO_COAST_S, ocean), WO_COVE_S, cove);
    var ext = mix(mix(WO_BAY_A, WO_COAST_A, ocean), WO_COVE_A, cove) + scatter;
    var kd = wo_marine_kd(ocean,cove);
    if look.cove.z > 0.5 {ext = wo_marine_ext(ocean,cove,scatter);}
    // (`--dive-radiance`) the water the eye is in (eo-water `dive`): its beam
    // attenuation, scattering and Kd, the cove's the bay's (both by USGS station 20)
    var water: UwWater;
    let grain_scatter = scatter; // (the grains' as before)
    if UW_RADIANCE {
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
    if look.cove.z > 0.5 { diffuse_depth=0.75*lk_luma(kd)/max(lk_luma(ext),0.001); }
    var limit = 10.0 / min(ext.r, min(ext.g, ext.b));
    if UW_RADIANCE {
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
                t = max(0.,mix(height-origin.y,d0,near_surface))/projected_rise;
                if t < path { path = t; surface = true; }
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
    let open_sun = look.key.xyz * (1.0 - wo_fresnel(sun.y, WO_IOR)) * smoothstep(0.0, 0.08, sun.y);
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
        let jitter = fract(52.9829189 * fract(dot(i.clip.xy, vec2<f32>(0.06711056, 0.00583715))));
        let shaft_sun_ext = select(lk_luma(ext), lk_luma(mix(kd, ext, 0.22)), UW_RADIANCE);
        let beam = uw_beam_light(origin, ray, path, down0, lk_luma(ext), shaft_sun_ext, sun_up, jitter, cam_light);
        direct = open_sun * beam.x;
        beam_sky = beam.y;
        debug = vec3<f32>(beam.xy, 0.0);
        direct_shaft = open_sun * beam.z;
    }
    // The entry hemisphere illuminates the suspended volume even in
    // bridge shadow. The diffuse irradiance includes sky and ambient fill.
    let ambient_open = w_sh(vec3<f32>(0.0, 1.0, 0.0)) * look.ambient.w * look.env_class.w + look.hemi_sky.xyz + look.ambient.xyz;
    let ambient = ambient_open * beam_sky;
    let back = scatter * mix(mix(WO_BAY_BB, WO_COAST_BB, ocean), 0.045, cove);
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
    if UW_RADIANCE {
        let near_m = mix(0.10, 0.12, ocean);
        let far_m = mix(0.42, 0.32, ocean);
        let base_mix = mix(near_m, far_m, smoothstep(0.5, mix(5.5, 11.0, ocean), path));
        let up_clear = mix(base_mix, min(base_mix, mix(0.10, 0.10, ocean)), 0.72 * smoothstep(0.10, 0.65, ray.y));
        path_ext = mix(kd, ext, up_clear);
        let canopy_sky = mix(0.36, 0.82, volume_light.y);
        let ed0 = ambient * canopy_sky + direct * max(sun.y, 0.0) * mix(volume_light.y, volume_light.x, 0.48);
        let source = uw_field(water, ray.y) * max(path_ext - kd * ray.y, vec3<f32>(0.0));
        // Collimated sun shafts attenuate by beam extinction `ext` (conserving single-scatter
        // albedo b/c <= 1 so turbid Bay never explodes into a blinding white sun-cloud).
        let sun_path = uw_integral(ext, path, down0, down1, max(sun_up.y, 0.1));
        var sun_lit = direct * beam_focus * volume_light.x;
        if UW_SHAFTS {
            let shaft_dir = smoothstep(-0.18, 0.12, dot(ray, sun_up)) * smoothstep(-0.12, 0.25, ray.y);
            let shaft_span = min(path, 2.4 / max(lk_luma(ext), 0.01));
            let shaft_min_d = max(down0 - max(ray.y, 0.0) * shaft_span, 0.0);
            let shaft_vis = smoothstep(0.016, 0.055, exp(-lk_luma(mix(kd, ext, 0.22)) * shaft_min_d / max(sun_up.y, 0.1)));
            sun_lit = mix(sun_lit, direct_shaft * mix(0.28, 1.35, ocean), shaft_dir * shaft_vis);
        }
        let sun_glare = mix(0.24, 1.0, ocean) * smoothstep(-0.22, 0.18, ray.y);
        vol = ed0 * source * uw_skylight_path(path_ext, kd, path, down0, down1)
            + sun_lit * sun_glare * scatter * uw_phase_forward(dot(ray, sun_up)) * sun_path;
    }
    var boundary = vec3<f32>(0.0);
    var boundary_ext = path_ext;
    if (surface) {
        var slope = i.tilt;
        let amp = wg_cascade_amp(end.x);
        var foam = 0.0;
        var fine = 0.0;
        var first_band = 1u;
        if UW_DIVE_DAYLIGHT { slope = vec2f(0.); first_band = 0u; }
        for (var c = first_band; c < 4u; c++) {
            let d = textureSampleLevel(w_deriv, w_repeat, w_casc_uv(end.xz, c), c, 0.0);
            var resolved = 1.;
            if UW_DIVE_DAYLIGHT {
                let footprint = 2.*pixel_cone*path/max(ray.y,0.06);
                resolved = wg_band(footprint)[c] * w_wave_ramp(w_field_at(end.xz)) * wu.flags.w;
            }
            slope += d.xy * amp[c] * resolved;
            foam = max(foam, mix(d.w, d.z, ocean));
            if UW_COASTAL_HABITAT && c >= 2u { fine += (d.x+d.y)*amp[c]; }
        }
        // The same moving capillary chop bends both views of the interface.
        let rough = wv_ripple(end.x);
        var chop_footprint = path / dims.y;
        var capillary_share = 1.;
        if UW_DIVE_DAYLIGHT {
            chop_footprint = 2.*pixel_cone*path/max(ray.y,0.06);
            capillary_share = 1. - smoothstep(0.012,0.045,chop_footprint);
        }
        slope += w_chop(end.xz, wu.cam.w, chop_footprint, 1.0, rough) + w_capillary(end.xz) * (rough*capillary_share);
        let n = normalize(vec3<f32>(-slope.x, 1.0, -slope.y));
        // Above the critical angle the underside reflects only the water.
        let f = wo_fresnel(max(dot(ray, n), 0.0), 1.0 / WO_IOR);
        let mirror = reflect(ray, n);
        boundary = ambient * (0.25 * scatter / ext + multiple)
            + direct * (scatter / ext * wo_phase(dot(mirror, sun_up)) + multiple / WG_PI);
        if UW_DIVE_DAYLIGHT {
            // The water mirrored by a grazing facet sees the same diffuse sky as the dive.
            boundary = scatter / ext * ((ambient + direct * multiple) / WG_PI + direct * wo_phase(dot(mirror,sun_up)));
        }
        if UW_RADIANCE {
            // (`--dive-radiance`) past the critical angle the underside mirrors the water below it
            boundary = (ambient + direct * max(sun.y, 0.0)) * uw_field(water, mirror.y);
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
                    var seen = textureSampleLevel(w_scene, w_clamp, projected.xy, 0.0).rgb;
                    var refl_w = exp(-ext * distance) * w_edge(projected.xy);
                    if (UW_RADIANCE || UW_KELP_FOREST) {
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
        let cos_s = max(dot(ray, n), 0.0);
        let cos_c = sqrt(1.0 - 1.0 / (WO_IOR * WO_IOR));
        if UW_RADIANCE {
            // Smooth Snell's-window transmission attenuation over a wide 25-deg cone around the
            // critical angle so turbid Bay water never snaps color from slate-blue to olive across 3 deg.
            let win = smoothstep(cos_c - 0.05, cos_c + 0.22, cos_s);
            boundary_ext = mix(path_ext, kd * mix(0.68, 0.82, ocean), win);
        }
        if (f < 1.0) {
            w_atmo_g = i.atmo_gain;
            let air = refract(ray, -n, WO_IOR);
            // Radiance / n² is invariant across a lossless interface; raise Fresnel C1-smoothly
            // to 1.0 at the critical angle (cos_c) so turbid Bay grazing ripples in ferry-pier-up
            // never jump discontinuously into TIR while interior Snell's window stays crisp.
            let f_soft = max(f, 1.0 - smoothstep(cos_c, cos_c + mix(0.20, 0.05, ocean), cos_s));
            let f_blend = select(f, f_soft, UW_RADIANCE);
            boundary = mix(uw_air_light(end, air) * (WO_IOR * WO_IOR), boundary, f_blend);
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
            let scattered = select(0., metres * sqrt(1. - exp(-lk_luma(scatter) * metres)) * (1. - WO_PHASE_G), UW_DIVE_DAYLIGHT);
            focus = w_caustic_soft(end, down1, sun_up, cove, scattered);
        } else {
            focus = mix(1.0, w_caustic(end, down1, sun_up), w_focus_coherence(end.x, down1, sun_up.y, cove));
        }
        var incident = mix(exp(-ext * mix(1.0, 0.63, cove) * down1 / 0.75),
            exp(-ext * down1 / max(sun_up.y, 0.1)) * focus, direct_share);
        if (daylight > 0.0) {
            incident = mix(incident, wo_daylight_bed(down1, ext, sun_up.y, direct_share, focus, look.cove.y), daylight);
        }
        if look.cove.z > 0.5 {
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
            if UW_RADIANCE && receiver_normal.y > 0.05 && down1 < 18.0 && ray.y < 0.25 {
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
        boundary = textureLoad(w_scene, vec2<i32>(i.clip.xy), 0).rgb * incident;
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
    if !UW_MOTES {
        grains = uw_grains(origin, ray, path, lk_luma(ext), select(select(0.0, cove, look.cove.x > 0.0), 1., UW_DIVE_DAYLIGHT), pixel_cone, silt);
    }
    var radiance = boundary * exp(-boundary_ext * path) + vol
        + grains * grain_scatter * (ambient + direct * 0.25) * exp(-ext * diffuse_depth * down0 / 0.75);
    if UW_MOTES {
        // (`--dive-motes`, in place of the grains) the flocs and the marine snow near the eye,
        // shaded by overhead kelp canopy so specks in canopy shade never glow neon-bright.
        let mw = uw_water(ocean);
        let ed0 = ambient * mix(0.55, 1.0, volume_light.y) + direct * max(sun.y, 0.0) * mix(volume_light.y, volume_light.x, 0.45);
        radiance = uw_motes(radiance, origin, ray, path, down0, mw, ed0, ocean, pixel_cone, vec3f(i.sway.x, 0.0, i.sway.y));
    }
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
    var shown = max(radiance, vec3<f32>(0.0)) * exposure;
    if UW_MENISCUS {
        if film_pixel {
            // the film over the air's frame (premultiplied: the frame times 1 - film)
            return vec4<f32>(0.0, 0.0, 0.0, film);
        }
        // the meniscus' foot mirrors the surface's mean radiance (the sky's irradiance over pi)
        shown = shown * (1.0 - film) + foot * (ambient + open_sun * max(sun.y, 0.0)) / WG_PI * exposure;
    }
    if (look.tone2.z > 0.5 && !finish_blender_camera()) {
        // the camera look (look_camera.wgsl), as the post pass finishes the drawn frame
        return finish_camera(shown, i.clip);
    }
    return finish_color(shown, i.clip, dims);
}
