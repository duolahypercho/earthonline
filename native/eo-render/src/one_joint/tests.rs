use super::*;

/// The `if` blocks around each call of the world grid in `src`, outermost first. A block entered
/// by `else` is written "else of <the condition it follows>".
fn around_calls(src: &str) -> Vec<Vec<String>> {
    let (mut open, mut calls, mut closed) = (Vec::<String>::new(), vec![], String::new());
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("").trim();
        // the one-line form the switch writes
        if code.contains("cc0_on(CC0_RUN_ONE_JOINT)) {") && code.contains(CALL) {
            let mut at = open.clone();
            at.push("else of if (cc0_on(CC0_RUN_ONE_JOINT))".into());
            calls.push(at);
            continue;
        }
        if code.contains(CALL) {
            calls.push(open.clone());
        }
        let mut header = String::new();
        for c in code.chars() {
            match c {
                '{' => {
                    let h = header.trim();
                    open.push(if h == "else" { format!("else of {closed}") } else { h.to_string() });
                    header.clear();
                }
                '}' => {
                    closed = open.pop().unwrap_or_default();
                    header.clear();
                }
                _ => header.push(c),
            }
        }
    }
    calls
}

/// The calls a walk with a kerb coordinate reaches while the toggle is on, and the calls of
/// surfaces that have none. A call that is neither is a surface class nobody has judged.
fn reach(src: &str) -> (usize, usize) {
    let start = src.find("fn street_surface(").expect("the street's surface");
    let end = start + src[start..].find("\n}\n").expect("its end");
    let (mut walks, mut without) = (0, 0);
    for chain in around_calls(&src[start..end]) {
        let has = |s: &str| chain.iter().any(|h| h.contains(s) && !h.starts_with("else of"));
        if has("in.aux.y < 0.0") {
            without += 1;
        } else {
            assert!(has("in.aux.y >= 0.0"), "a call for neither: {chain:?}");
            walks += usize::from(!chain.iter().any(|h| h.starts_with("else of") && h.contains("CC0_RUN_ONE_JOINT")));
        }
    }
    (walks, without)
}

#[test]
fn a_walk_with_a_kerb_coordinate_draws_no_world_grid_and_one_without_keeps_it() {
    // (the switch is one for the process: both tests hold the same lock while they set it)
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let draw = crate::wgsl!("../draw.wgsl").to_string();
    set(Some(false));
    let off = source(draw.clone());
    assert_eq!(off, draw, "off: the same text");
    // today's text: the walk reaches the grid from both its calls
    assert_eq!(reach(&off), (2, 1));
    set(Some(true));
    let on = source(draw.clone());
    assert_eq!(reach(&on), (0, 1), "the plazas and pads without a coordinate keep their squares");
    // the finish has no squares of its own
    assert!(!FINISH.contains("pitch") && !FINISH.contains("floor("));
    set(None);
}

#[test]
fn the_citys_shaders_with_the_switch_validate() {
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    set(Some(true));
    crate::look::with_shader_features(crate::look::ShaderFeatures::ALL, || {
        let src = crate::look::city_shader_source_class(crate::look::CITY_STREET);
        assert_eq!(src.matches("cc0_walk_finish(&s, in.world, dpx, dpy)").count(), 3);
        // the second grid of the street pass goes through the slab window
        assert_eq!(src.matches(SCAN).count(), 0, "the sidewalk scan is read whatever the bit");
        assert_eq!(src.matches(SCAN_ONCE).count(), 1);
        crate::cache_visibility_test::validate(&src);
    });
    set(None);
}

#[test]
fn a_streets_walk_draws_no_second_grid_with_the_switch() {
    let _switches = crate::garage_lights::SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let pass = crate::wgsl!("../street_pbr.wgsl").to_string();
    set(Some(false));
    assert_eq!(street(&pass), pass, "off: the same text");
    set(Some(true));
    let on = street(&pass);
    // the street pass's one read of the jointed scan goes through the slab window
    let start = on.find("fn sp_street(").expect("the street pass");
    let body = &on[start..start + on[start..].find("\n}\n").expect("its end")];
    assert_eq!(body.matches("i32(CC0_L_SF_SIDEWALK)").count(), 1);
    assert_eq!(body.matches(SCAN_ONCE).count(), 1);
    assert!(!body.contains(SCAN));
    // a street's footway without a coordinate draws no map-aligned squares; other pads keep them
    let draw = source(crate::wgsl!("../draw.wgsl").to_string());
    assert!(draw.contains(&format!("{BARE}if ({BARE_STREET}) {{ cc0_walk_finish(")));
    assert_eq!(crate::scene::ObjectKind::Street as u32, 6);
    set(None);
}

/// The window `SLAB` reads stays inside its slab of the scan: half the street's slab and the most
/// of the nudge, against half the scan's slab less a joint's half width with its dark edges.
#[test]
fn the_slab_window_holds_no_joint_of_the_scan() {
    let (pitch, nudge, scan_slab, joint_half) = (0.9144_f32, 0.08_f32, 4.8 / 4.0, 0.03);
    assert!(pitch / 2.0 + nudge <= scan_slab / 2.0 - joint_half);
    assert!(SLAB.contains("- 0.5) * 0.16;") && SLAB.contains("pitch > 1.0"));
    // u (the scan's broom lines) across the walk in both turns, and the filter held to the margin
    assert!(SLAB.contains("let cu = vec2<f32>(0.0, turn);") && SLAB.contains("let most = 0.06 * inv_s;"));
}
