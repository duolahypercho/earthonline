//! (`--true-sources`) Probe reads with no floor under a weight: a probe behind a wall
//! counts for exactly nothing, and where every probe does, the read falls to the coarser
//! cascade and then to black (radiance_cache_sample.wgsl, lumen/radiance_interpolation.wgsl).
//!
//! Exact only where the reading stage traces a ray to the probe (`lrc_connected`). The
//! moment test alone is a statistic: it shuts a near wall and lets a little past at a far,
//! grazing one.

/// (text as written, text under the switch)
const DDGI: [(&str, &str); 4] = [
    ("cheb = max(cheb * cheb * cheb, 0.0);", "cheb = saturate((cheb * cheb * cheb - 0.05) / 0.95);"),
    ("w = trilin * facing * max(cheb, 0.0005) * bf * vis;", "w = trilin * facing * cheb * bf * vis;"),
    ("let smooth_back = back_u * back_u + 0.02;", "let smooth_back = back_u * back_u;"),
    ("valid_trilin += weights.y;", "valid_trilin += select(0.0, weights.y, weights.x > 0.0);"),
];
const LUMEN: [(&str, &str); 4] = [
    ("var weight=wrap*wrap+.2;", "var weight=wrap*wrap;"),
    ("weight *= max(p*p*p,.05);", "weight *= saturate((p*p*p-.05)/.95);"),
    ("return max(weight,.0001);", "return weight;"),
    // (the line itself stays: light_field/posed.rs adds to it)
    ("valid+=tri;", "if(!(weight>0.)){continue;}\n        valid+=tri;"),
];

/// The probe sampler's text without its floors.
pub(crate) fn seal(source: String) -> String {
    DDGI.iter().chain(&LUMEN).fold(source, |s, (from, to)| s.replace(from, to))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sealed moment weight (`DDGI`, `LUMEN`): 0 past 1.3 deviations.
    fn moment_weight(dist: f32, mean: f32, mean2: f32, min_var: f32) -> f32 {
        if dist <= mean {
            return 1.0;
        }
        let var = (mean2 - mean * mean).max(min_var);
        let p = var / (var + (dist - mean) * (dist - mean));
        ((p * p * p - 0.05) / 0.95).clamp(0.0, 1.0)
    }

    /// Two rooms along x with a wall `|x| < 0.075`; a doorway where `z` is in `door`.
    fn connected(a: [f32; 2], b: [f32; 2], door: Option<[f32; 2]>) -> bool {
        if (a[0] < 0.0) == (b[0] < 0.0) {
            return true;
        }
        let z = a[1] + (b[1] - a[1]) * (-a[0] / (b[0] - a[0]));
        door.is_some_and(|d| z >= d[0] && z <= d[1])
    }

    /// The eight-probe read on a 1 m grid in the plane: probes in the lit room (x < 0) hold 1.
    fn read(x: [f32; 2], door: Option<[f32; 2]>) -> f32 {
        let base = [(x[0] - 0.5).floor() + 0.5, (x[1] - 0.5).floor() + 0.5];
        let (mut sum, mut total) = (0.0, 0.0);
        for i in 0..4 {
            let q = [(i & 1) as f32, (i >> 1) as f32];
            let probe = [base[0] + q[0], base[1] + q[1]];
            if !connected(x, probe, door) {
                continue;
            }
            let tri = (0..2).map(|k| 1.0 - (x[k] - probe[k]).abs()).product::<f32>();
            sum += tri * if probe[0] < 0.0 { 1.0 } else { 0.0 };
            total += tri;
        }
        if total > 0.0 { sum / total } else { 0.0 }
    }

    #[test]
    fn a_dark_room_beside_a_lit_one_reads_exactly_zero() {
        for i in 0..40 {
            for j in 0..40 {
                let x = [0.0751 + i as f32 * 0.02, -1.0 + j as f32 * 0.05];
                assert_eq!(read(x, None), 0.0, "{x:?}");
                assert_eq!(read([-x[0], x[1]], None), 1.0, "the lit side keeps its light");
            }
        }
    }

    #[test]
    fn a_doorway_lets_its_share_through() {
        let door = Some([-0.45, 0.45]);
        // in the doorway's line the two lit probes are seen: their trilinear share
        let at = [0.2, 0.0];
        let share = read(at, door);
        assert!((share - 0.3).abs() < 1e-5, "{share}");
        // off to the side behind the wall, nothing
        assert_eq!(read([0.2, 1.7], door), 0.0);
        assert!(read([0.1, 0.0], door) > read([0.4, 0.0], door));
    }

    /// Moments a probe `a` m from the wall's lit face stores toward a direction `deg` off the
    /// wall's normal: the mean over a 15 degree texel.
    fn texel(a: f32, deg: f32) -> (f32, f32) {
        let d: Vec<f32> = (0..32).map(|i| a / (deg + (i as f32 + 0.5) / 32.0 * 15.0 - 7.5).to_radians().cos()).collect();
        (d.iter().sum::<f32>() / 32.0, d.iter().map(|v| v * v).sum::<f32>() / 32.0)
    }

    /// With no ray: a 0.15 m wall is shut near the probe and head on, not far and grazing.
    #[test]
    fn the_moment_test_alone_shuts_a_near_wall_only() {
        let leak = |a: f32, deg: f32| {
            let (mean, mean2) = texel(a, deg);
            moment_weight((a + 0.15) / deg.to_radians().cos(), mean, mean2, 1e-4)
        };
        assert_eq!(leak(0.5, 0.0), 0.0);
        assert_eq!(leak(0.5, 45.0), 0.0);
        assert_eq!(leak(1.0, 30.0), 0.0);
        assert!(leak(2.0, 60.0) > 0.0, "why a ray is needed there");
    }

    #[test]
    fn validate_both_samplers_lose_every_floor() {
        use wgpu::naga;
        for lumen in [false, true] {
            let f = crate::look::ShaderFeatures { rt_gi: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE };
            let src = crate::radiance_cache::with_lumen_radiance_cache(lumen, || crate::look::with_shader_features(f, crate::radiance_cache::shader_source));
            let table = if lumen { &LUMEN } else { &DDGI };
            for (from, _) in table {
                assert!(src.contains(from), "lumen={lumen}: `{from}` moved");
            }
            let sealed = seal(src);
            for (from, to) in table {
                assert!((to.contains(from) || !sealed.contains(from)) && sealed.contains(to));
            }
            let module = naga::front::wgsl::parse_str(&sealed).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&sealed)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&sealed)));
        }
    }
}

/// (`--true-sources`) The path tracer as a reference: emission once, no escape term, no
/// rig standing in for the sky (rt_path_trace.wgsl, all behind `TRUE_SOURCES`).
#[cfg(test)]
mod reference_tests {
    #[test]
    fn validate_the_reference_adds_no_light_of_its_own() {
        let text = include_str!("rt_path_trace.wgsl");
        for line in text.lines().map(str::trim) {
            if line.contains("escape.rgb") && line.contains('=') {
                assert!(line.starts_with("if (!TRUE_SOURCES)"), "{line}");
            }
            if line.contains("rt_hit_emissive(hit") {
                assert!(line.contains("vec3f(0.), TRUE_SOURCES)"), "emission twice: {line}");
            }
            if line.starts_with("irr") || line.starts_with("rad +=") {
                assert!(!line.contains("rt_rig_irradiance") || line.contains("TRUE_SOURCES"), "a fill: {line}");
            }
        }
        use wgpu::naga;
        for on in [false, true] {
            for f in [
                crate::look::ShaderFeatures { path_trace: true, ..crate::look::ShaderFeatures::NONE },
                crate::look::ShaderFeatures { path_trace: true, pt_reference: true, pt_specular: true, enclosed_light: true, source_lighting: true, ..crate::look::ShaderFeatures::NONE },
            ] {
                let mut src = crate::look::with_shader_features(f, crate::rt_path_trace::shader_source);
                if on {
                    src = src.replacen("const TRUE_SOURCES: bool = false;", "const TRUE_SOURCES: bool = true;", 1);
                    assert!(src.contains("const TRUE_SOURCES: bool = true;"));
                }
                let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        }
    }
}
