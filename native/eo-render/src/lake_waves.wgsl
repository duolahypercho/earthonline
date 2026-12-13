// Four bands of travelling gravity-capillary waves. Each lane is a mode
// with fixed world-space direction and phase. A changing wind redistributes
// their energy without rotating the phase fronts around the world origin.
fn lake_modes(p: vec2f, drift: vec2f, dx: vec2f, dy: vec2f, time: f32, wind_dir: vec2f,
             angle: vec4f, wavelength: vec4f, phase: vec4f) -> vec2f {
    let tau = 6.283185307;
    let x = cos(angle);
    let z = sin(angle);
    // Directional rather than isotropic footprint. At grazing angles a
    // transverse crest can still span dozens of pixels across the view.
// sf:WAVE_OPTICS+
    // A mode crossing a pixel diagonally integrates over both derivatives.
    // Include both projected spans before sampling the half-resolution rays.
    let u = (x * dx.x + z * dx.y) / wavelength;
    let v = (x * dy.x + z * dy.y) / wavelength;
    let width = sqrt(u * u + v * v);
// sf:WAVE_OPTICS-
    let width = max(abs(x * dx.x + z * dx.y), abs(x * dy.x + z * dy.y)) / wavelength;
// sf:end
    // One reflection ray per 2x2 pixels gives a 0.25 cycle/pixel limit.
    let resolved = 1.0 - smoothstep(vec4f(0.12), vec4f(0.25), width);
// sf:WAVE_OPTICS+
    // When the whole packet falls below the ray sampling limit, its
    // energy is represented by the unresolved lobe, not its carrier phase.
    if (all(resolved == vec4f(0.0))) { return vec2f(0.0); }
// sf:end
    let k = tau / wavelength;
    // omega² = g k + surface tension / density * k³. Round to whole
    // cycles per hour so the existing hourly clock wraps continuously.
    let omega = sqrt(k * (9.80665 + 0.0000728 * k * k));
    let cycles = round(omega * (3600.0 / tau));
    // Keep the sub-cycle phase separate from kilometre-scale coordinates.
    let local = fract((x * p.x + z * p.y) / wavelength) - (x * drift.x + z * drift.y) / wavelength;
// sf:LAKE_GUSTS+
    // Each fixed axis carries a travelling wave. Reversing the wind
    // reverses its propagation, with zero amplitude at the change of sign.
    // Rotating the phase at world scale would make the lake swim.
    let projection = x * wind_dir.x + z * wind_dir.y;
    let theta = local - sign(projection) * fract(cycles * (time / 3600.0)) + phase;
    let slope = cos(tau * fract(theta)) * resolved * (projection * projection);
// sf:LAKE_GUSTS-
    let theta = local - fract(cycles * (time / 3600.0)) + phase;
    let projection = x * wind_dir.x + z * wind_dir.y;
    let slope = cos(tau * fract(theta)) * resolved * (0.34 + 0.66 * projection * projection);
// sf:end
    return vec2f(dot(x, slope), dot(z, slope));
}

// Finite crest lengths come from the interference of neighbouring
// frequencies and directions. Two sidebands avoid an infinite lattice of
// crossing ridges when only the larger scales survive projection. Evaluate
// dispersion and the pixel footprint independently for every component.
fn lake_band(p: vec2f, drift: vec2f, dx: vec2f, dy: vec2f, time: f32, wind_dir: vec2f,
             angle: vec4f, wavelength: vec4f, phase: vec4f) -> vec2f {
    let center = lake_modes(p, drift, dx, dy, time, wind_dir, angle, wavelength, phase);
// sf:LAKE_GUSTS+
    // Three unoriented axes 60 degrees apart per lane cover the compass.
    // Their squared amplitudes sum to 9/8 for any heading (sum of cos^4).
    let side = vec4f(1.04719755);
    let left = lake_modes(p, drift, dx, dy, time, wind_dir, angle - side,
                          wavelength * vec4f(0.84, 1.19, 0.91, 1.14), phase.zwxy);
    let right = lake_modes(p, drift, dx, dy, time, wind_dir, angle + side,
                           wavelength * vec4f(1.23, 0.87, 1.17, 0.83), phase.yxwz);
// sf:LAKE_GUSTS-
    let left = lake_modes(p, drift, dx, dy, time, wind_dir, angle - vec4f(0.28, 0.49, 0.36, 0.57),
                          wavelength * vec4f(0.84, 1.19, 0.91, 1.14), phase.zwxy);
    let right = lake_modes(p, drift, dx, dy, time, wind_dir, angle + vec4f(0.51, 0.25, 0.44, 0.31),
                           wavelength * vec4f(1.23, 0.87, 1.17, 0.83), phase.yxwz);
// sf:end
    // Independent phases add in power. Preserve the band's RMS slope.
    return (center + left + right) * inverseSqrt(3.0);
}

// sf:LAKE_GUSTS+
// Broad gusts and shorter patches of wind roughness. Fixed axes and
// integral cycles per hour keep the forcing continuous over the clock
// wrap. The projected weights sum to two for a unit wind vector.
// Lengths and speeds are inferred, independent of the camera and basin.
fn lake_stress(p: vec2f, time: f32, dir: vec2f) -> vec2f {
    let diagonal = 0.70710678;
    let axes = vec4f(p.x, (p.x + p.y)*diagonal, p.y, (p.y - p.x)*diagonal);
    let alignment = vec4f(dir.x, (dir.x + dir.y)*diagonal, dir.y, (dir.y - dir.x)*diagonal);
    let weights = alignment * alignment * 0.5;
    let clock = sign(alignment) * (time / 3600.0);
    let broad = fract(axes / vec4f(21.3, 32.7, 17.4, 26.1)) - fract(clock * vec4f(151., 95., 172., 127.));
    let ripples = fract(axes / vec4f(6.7, 4.9, 7.3, 5.8)) - fract(clock * vec4f(503., 623., 473., 536.));
    let envelope = cos(6.283185307 * broad);
    let local = cos(6.283185307 * ripples + envelope.zwxy);
    return vec2f(dot(weights, envelope), dot(weights, local));
}
// sf:end

// Inferred response in the absence of local wave observations. A basin's
// wetted area approximates fetch. Long waves need much more room to grow
// than short ripples. A wind shadow at each shore does not damp live wakes.
fn lake_waves(p: vec2f, dx: vec2f, dy: vec2f, time: f32, wind: vec2f,
              openness: f32, bank: f32) -> vec2f {
    let speed = length(wind);
    let dir = wind / max(speed, 0.01);
    let fetch = smoothstep(0.08, 0.90, openness);
    let shelter = mix(0.56, 1.0, smoothstep(0.0, 7.0, bank));
// sf:LAKE_GUSTS+
    let stress = lake_stress(p, time, dir);
    let breeze = min(1.75, sqrt(speed / 4.0));
    // Long crests outlive the gust that formed them. The short waves
    // respond first to local wind stress and die out in the lee of a bank.
    let forcing = breeze * shelter * (0.95 + 0.18 * stress.x);
    let wind_patch = smoothstep(-0.65, 0.85, stress.x + 0.58 * stress.y);
    let chop = smoothstep(0.0, 3.0, speed) * mix(0.18 + 0.20 * fetch, 1.25, wind_patch);
    let drift = min(1.0, forcing) * fetch;
    // A small wind-driven drift bends the fronts within a gust. Bound
    // its spatial variation by keeping the excursions much smaller than
    // the 17 m and 4.9 m minimum wavelengths of the two envelopes.
    let across = vec2f(-dir.y, dir.x);
    let current = drift * (dir * (0.26 * stress.x + 0.12 * stress.y) + across * (0.08 * stress.y));
    // Fill the gaps between sidebands with 15 degree steps. Coincident
    // axes in the metre band otherwise form very long parallel crests.
    let step_angle = 0.261799388;
    let long_axes = vec4f(0.35) + step_angle * vec4f(0., -5., -2., 1.);
    let mid_axes = vec4f(-0.44) + step_angle * vec4f(0., 5., -1., 2.);
// sf:LAKE_GUSTS-
    // Two crossing gust fronts, locked to the same hourly wrap as the
    // carriers. Their direction stays fixed as the mean wind veers.
    let fronts = vec2f(dot(p, vec2f(0.043, 0.016)), dot(p, vec2f(0.062, -0.074)));
    let arrival = vec2f(137.0, 223.0) * (time / 3600.0);
    let packets = cos(6.283185307 * (fract(fronts) - fract(arrival)));
    let gust = 0.89 + dot(vec2f(0.21, 0.14), packets);
    let forcing = min(1.75, sqrt(speed / 4.0)) * shelter * gust;
    // Short ripples travel with the larger waves. Approximate horizontal
    // orbital excursion as slope / wave number using a representative
    // wavelength in each band. Limit drift in strong wind to avoid folds.
    let drift = min(1.0, forcing) * fetch;
    let current = packets * vec2f(0.38, 0.27) * drift;
    let long_axes = vec4f(0.35, -0.76, 0.04, 1.09);
    let mid_axes = vec4f(-0.44, 0.69, -1.07, 0.12);
// sf:end
    let long = lake_band(p, current, dx, dy, time, dir,
        long_axes, vec4f(3.92, 2.17, 1.34, 0.92), vec4f(0.73, 0.08, 0.39, 0.91));
    let d1 = current + long * (0.020 * drift * fetch);
    let middle = lake_band(p, d1, dx, dy, time, dir,
        mid_axes, vec4f(0.73, 0.51, 0.36, 0.265), vec4f(0.16, 0.27, 0.81, 0.42));
    let d2 = d1 + middle * (0.005 * drift);
    let short = lake_band(p, d2, dx, dy, time, dir,
        vec4f(0.53, -0.24, 1.28, -0.90), vec4f(0.227, 0.179, 0.137, 0.108), vec4f(0.56, 0.93, 0.02, 0.69));
    let d3 = d2 + short * (0.0014 * drift);
    let fine = lake_band(p, d3, dx, dy, time, dir,
        vec4f(-0.62, 0.19, -1.47, 0.83), vec4f(0.081, 0.061, 0.047, 0.032), vec4f(0.31, 0.83, 0.63, 0.18));
// sf:LAKE_GUSTS+
    // Inferred slope amplitudes. Open basins carry broad, persistent
    // wave groups. Fine ripples retreat into patches as wind stress drops.
    return forcing * (long * (0.035 * fetch * fetch)
                    + middle * (mix(0.0025, 0.029, fetch) * mix(0.66, 1.0, chop))
                    + short * (mix(0.005, 0.020, fetch) * chop)
                    + fine * (mix(0.0035, 0.009, fetch) * chop * shelter));
// sf:WAVE_OPTICS&!LAKE_GUSTS+
    // Relative wind stress is inferred from the bay breeze. Energy in the
    // metre band develops last. Keep the centimetre band in sheltered ponds.
    return forcing * (long * (0.023 * fetch * fetch)
                    + middle * mix(0.0025, 0.033, fetch)
                    + short * mix(0.006, 0.032, fetch)
                    + fine * mix(0.0045, 0.017, fetch));
// sf:WAVE_OPTICS-
    return forcing * (long * (0.052 * fetch * fetch)
                    + middle * mix(0.004, 0.054, fetch)
                    + short * mix(0.009, 0.049, fetch)
                    + fine * mix(0.006, 0.028, fetch));
// sf:end
}

// sf:WAVE_OPTICS+
// A single-layer height field cannot trace another crest after a reflection
// rolls below the horizon. Approximate masking by compressing just the
// lee-facing component. For n = normalize(-s.x, 1, -s.y), reflected y has
// sign v.y*(1-|s|²) - 2*dot(v.xz,s). Solve its positive root along v.xz,
// preserving cross-slope and keeping the first derivative at the knee.
fn lake_visible_slope(s: vec2f, v: vec3f) -> vec2f {
    let horizontal = length(v.xz);
    let axis = v.xz / max(horizontal, 1e-6);
    let along = dot(s, axis);
    let across = s - axis * along;
    let cross2 = dot(across, across);
    let mu = max(0.0, v.y);
    let limit = mu * max(0.0, 1.0 - cross2) /
        max(horizontal + sqrt(max(0.0, 1.0 - mu * mu * cross2)), 1e-6);
    let excess = max(0.0, along - 0.5 * limit);
    return s - axis * (excess * excess / max(0.5 * limit + excess, 1e-6));
}
// sf:end
