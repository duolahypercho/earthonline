/// sky_light.wgsl `sky_retro_ra`: per lux normal to the beam, at `obs` radians from the
/// lamp's own direction. Class 1 sheeting, 2 beaded paint, 3 plate.
fn ra(obs: f64, cos_ent: f64, class: u32) -> f64 {
    let a2 = obs * obs;
    let x = ((obs - 0.07) / 0.07).clamp(0.0, 1.0);
    let cut = 1.0 - x * x * (3.0 - 2.0 * x);
    let ent = cos_ent.max(0.0).powi(5);
    match class {
        1 => 490.0 / (1.0 + a2 / 3.36e-5) * ent * cut,
        3 => 95.0 / (1.0 + a2 / 3.36e-5) * ent * cut,
        _ => 0.224 / (1.0 + a2 / 6.76e-4) * cut,
    }
}

/// The share of the light arriving square on that goes back over the whole lobe.
fn share(class: u32) -> f64 {
    let (n, top) = (200_000, 0.15);
    let h = top / n as f64;
    (0..n).map(|i| (i as f64 + 0.5) * h).map(|a| ra(a, 1.0, class) * std::f64::consts::TAU * a.sin() * h).sum()
}

#[test]
fn retro_values_are_the_published_ones_and_no_more_comes_back_than_arrives() {
    let deg = |d: f64| d.to_radians();
    assert!((ra(deg(0.2), 1.0, 1) - 360.0).abs() < 8.0, "type IV at 0.2: {}", ra(deg(0.2), 1.0, 1));
    assert!((ra(deg(0.5), 1.0, 1) - 150.0).abs() < 8.0, "type IV at 0.5: {}", ra(deg(0.5), 1.0, 1));
    assert!((ra(deg(0.2), 1.0, 3) - 70.0).abs() < 3.0);
    assert!((ra(deg(1.05), 1.0, 2) - 0.150).abs() < 0.003);
    // a street lamp high over the road returns nothing to an eye on it
    assert_eq!(ra(deg(40.0), 1.0, 1), 0.0);
    let white = share(1);
    assert!(white > 0.2 && white < 0.35, "{white}");
    assert!(share(2) < 0.005 && share(3) < 0.1);
    // with the diffuse return taken down by the same share, a white sheet gives back under all
    assert!(0.85 * (1.0 - 0.3) + white < 1.0);
}

#[test]
fn retro_is_in_the_lamp_loop_behind_the_switch() {
    let sky = include_str!("../sky_light.wgsl");
    for text in ["return 490.0 / (1.0 + a2 / 3.36e-5) * ent * cut;", "return 0.224 / (1.0 + a2 / 6.76e-4) * cut;", "return 95.0 / (1.0 + a2 / 3.36e-5) * ent * cut;"] {
        assert!(sky.contains(text), "{text}");
    }
    // it is a share of the lamp's own light `li_col * e`: no lamp, nothing
    assert!(sky.contains("if (TRUE_SOURCES && sky_retro.w > 0.0) {\n                out = out + li_col * e *"));
}
