//! (`--true-sources`) The street's, the props' and the cars' own light: every term that sent
//! light out with no source reaching it is behind the switch's constant.

/// Each guarded term, by its shader.
const GUARDED: [(&str, &str); 8] = [
    ("props", "if (!TRUE_SOURCES && skyu.night.x > 0.05 && !retro_viewer) {"),
    ("props", "if (!TRUE_SOURCES && !SF_AGED_SIGNS && skyu.night.x > 0.05 && !retro_viewer) {"),
    ("props", "select(pr_lens[3u + k].rgb, vec3<f32>(0.0), TRUE_SOURCES)"),
    ("props", "select(hue * select(0.04, 0.0, TRUE_SOURCES), hue * (1.0 - look.sources.x), lit)"),
    ("props", "1.0, TRUE_SOURCES);\n        let outer_p"),
    ("agents", "night_w > 0.01 && !TRUE_SOURCES);"),
    ("agents", "select(wash_w, 0.0, TRUE_SOURCES)"),
    ("agents", "max(lk_luma(live_env), select(0.015, 0.0, TRUE_SOURCES));"),
];

#[test]
fn true_sources_guards_every_own_light_of_the_street_and_cars() {
    let props = include_str!("props_draw.wgsl");
    let agents = include_str!("agents_draw.wgsl");
    for (file, term) in GUARDED {
        let text = if file == "props" { props } else { agents };
        assert!(text.contains(term), "{file}: {term}");
    }
    for unlit in ["hand_hue * 0.04", "walk_hue * 0.04", "select(hue * 0.04"] {
        assert!(!props.contains(unlit), "{unlit}");
    }
}
