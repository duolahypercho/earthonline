//! Exercise production shader functions against independent radiometric references.
use crate::metal_energy_tests::read_grid;

const OUTPUT: &str = "@group(0) @binding(0) var<storage, read_write> out: array<vec4f>;\n";
const MODE: &str = "var<private> fast: bool;\nfn transport_fast() -> bool { return fast; }\n";

fn include_functions(dst: &mut String, source: &str, names: &[&str]) {
    for name in names {
        let body = &source[source.find(&format!("fn {name}(")).unwrap()..];
        dst.push_str(&body[..body.find("\n}").unwrap() + 2]);
        dst.push('\n');
    }
}

#[test]
fn exposure_rolloff_keeps_grey_and_hue_and_protects_broad_highlights() {
    let mut src = crate::hyper_tonemap::wgsl(true);
    src += OUTPUT;
    src += MODE;
    src += "const CAM_LW = vec3f(0.2126, 0.7152, 0.0722);\n";
    include_functions(
        &mut src,
        crate::wgsl!("cine_camera.wgsl"),
        &["cam_white_cut"],
    );
    include_functions(
        &mut src,
        crate::wgsl!("scene_response.wgsl"),
        &[
            "cam_hyper_softplus",
            "cam_hyper_curve_1d",
            "cam_luminance_curve",
        ],
    );
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = 2u * (id.x + id.y * 17u);
    let ev = f32(id.x) - 8.0;
    let y = 0.18 * exp2(ev);
    let day = f32(id.y % 2u);
    let orange = vec3f(1., 0.4, 0.1);
    fast = id.y >= 2u;
    out[i] = vec4f(cam_luminance_curve(vec3f(y), day), cam_white_cut(ev, 0.0));
    out[i + 1u] = vec4f(cam_luminance_curve(orange * y / dot(orange, CAM_LW), day),
                        cam_luminance_curve(vec3f(0.), day).r);
}
"#;
    let Some(rows) = read_grid(src, 17, 4) else {
        return;
    };
    let (rows, optimized) = rows.split_at(34);
    assert_eq!(rows, optimized);
    for (day, sweep) in rows.chunks_exact(17).enumerate() {
        for (i, row) in sweep.iter().enumerate() {
            let [r, g, b, cut, red, green, blue, black] = *row;
            assert!(row.iter().all(|v| (0.0..=1.0).contains(v)), "{row:?}");
            assert_eq!(black, 0.);
            assert_eq!((r, g), (g, b));
            let grey = crate::hyper_tonemap::curve_1d(0.18 * 2f64.powi(i as i32 - 8), day as f64);
            assert!((r - grey as f32).abs() < 0.0001);
            assert!((0.2126 * red + 0.7152 * green + 0.0722 * blue - r).abs() < 0.0001);
            assert!(red >= green && green >= blue);
            assert!(((red - green) - 2. * (green - blue)).abs() < 0.0001);
            if i <= 8 {
                assert_eq!(cut, 0.);
            }
            if i > 8 {
                assert!(cut > sweep[i - 1][3] && cut < 1.);
            }
        }
    }
}

#[test]
fn marine_scattering_matches_fog_orders_and_mixed_beer_lambert_limit() {
    let mut src = OUTPUT.to_owned();
    include_functions(&mut src, crate::wgsl!("sky_common.wgsl"), &["sky_hg"]);
    include_functions(
        &mut src,
        crate::wgsl!("sky_volume.wgsl"),
        &[
            "vol_column_length",
            "vol_fog_lobes",
            "vol_fog_scatter",
            "vol_mixed_air",
        ],
    );
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x * 2u;
    let tau = f32(id.x) / 8.;
    let depth = 100. * tau;
    let tr = vec3f(exp(-tau));
    let mixed = vol_mixed_air((vec3f(1.) - tr) * 0.2, tr, vec3f(0.8), vec3f(tau), tr);
    let column = smoothstep(0., 100., depth) * vol_column_length(depth, 100.);
    let forward = vol_fog_lobes(1.);
    out[i] = vec4f(mixed.x, column, vol_fog_scatter(vol_fog_lobes(0.), tau, tau, 1.),
                   vol_fog_scatter(forward, tau, tau, 0.));
    out[i + 1u] = vec4f(vol_fog_scatter(forward, tau, tau, 1.), 0., 0., 0.);
}
"#;
    let Some(rows) = read_grid(src, 33, 1) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let tau = i as f64 / 8.;
        let d = tau * 100.;
        let col = (0..1000)
            .map(|j| {
                let z = ((j as f64 + 0.5) * tau / 1000.).min(1.);
                z * z * (3. - 2. * z) * d / 1000.
            })
            .sum::<f64>();
        assert!((row[0] - 0.5 * (1. - (-2. * tau).exp()) as f32).abs() < 0.0001);
        assert!((row[1] - col as f32).abs() < 0.001);
        let scatter = |c| {
            eo_sky::lit_fog::glow_phase(c, 2. * tau) * eo_sky::lit_fog::spread_transmittance(tau)
        };
        assert!((row[2] - scatter(0.) as f32).abs() < 0.0001);
        assert!((row[4] - scatter(1.) as f32).abs() < 0.001);
        assert!(row[3] >= 0. && row[3] <= row[4]);
        if i == 0 {
            assert_eq!(row[3], 0.);
        }
    }
}

#[test]
fn night_irradiance_matches_disc_quadrature_and_extinction() {
    let mut src = OUTPUT.to_owned();
    src += MODE;
    include_functions(
        &mut src,
        crate::wgsl!("sky_light.wgsl"),
        &["sky_bay_factor", "sky_lamp_transmission"],
    );
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = (id.x + 9u * id.y) * 2u;
    fast = id.y == 1u;
    let h = exp2(f32(id.x) - 2.);
    let n = vec3f(0., 1., 0.);
    let d = vec3f(1., h, 0.);
    out[i] = vec4f(sky_bay_factor(h*n, -n, n, 1.), sky_bay_factor(d, -n, n, 1.),
                   sky_bay_factor(d, -n, vec3f(1., 0., 0.), 1.), sky_bay_factor(d, n, n, 1.));
    out[i + 1u] = vec4f(sky_lamp_transmission(0.25, h, 0.),
                        sky_lamp_transmission(0.25, h, 0.02),
                        sky_lamp_transmission(1., h, 0.), 0.);
}
"#;
    let Some(rows) = read_grid(src, 9, 2) else {
        return;
    };
    let (rows, optimized) = rows.split_at(9);
    assert_eq!(rows, optimized);
    for (i, row) in rows.iter().enumerate() {
        let h = 2f64.powi(i as i32 - 2);
        let mut axial = 0.;
        let mut radial = 0.;
        // Equal-area quadrature over a unit emitter, centre offset by one radius.
        for j in 0..128 {
            let r = ((j as f64 + 0.5) / 128.).sqrt();
            for k in 0..256 {
                let x = r * (std::f64::consts::TAU * k as f64 / 256.).cos();
                let d2 = h * h + 1. + 2. * x + r * r;
                let dw = h / (d2 * d2 * 128. * 256.);
                axial += h * dw;
                radial += (1. + x) * dw;
            }
        }
        assert!((row[0] - (1. / (1. + h * h)) as f32).abs() < 0.0001);
        assert!(
            (row[1] - axial as f32).abs() < 0.0001,
            "{row:?} axial {axial}"
        );
        assert!(
            (row[2] - radial as f32).abs() < 0.0001,
            "{row:?} radial {radial}"
        );
        assert_eq!((row[3], row[4], row[6]), (0., 1., 0.));
        assert!((row[5] - (-0.02 * h).exp() as f32).abs() < 0.0001);
    }
}
