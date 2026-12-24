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
        assert_eq!(src.matches("cc0_walk_finish(&s, in.world, dpx, dpy)").count(), 2);
        crate::cache_visibility_test::validate(&src);
    });
    set(None);
}
