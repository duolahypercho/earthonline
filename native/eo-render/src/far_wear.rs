//! `--far-roofs` and `--far-walls`: what the far layer's roofs and walls look
//! like (hlod_draw.wgsl `FL_ROOF_TOPS`, `FL_WALL_LIFE`). Both off by default;
//! off, the far shader draws as before.
//!
//! - `--far-roofs`: a flat roof keeps its own measured colour (dark, grey or
//!   pale, from building to building) and carries plant with height: the sides
//!   the eye sees and the shade the key light throws.
//! - `--window-rule`: one rule for which windows are lit, how brightly and in
//!   what colour, at every distance (rooms.wgsl `wl_window`, `WL_LEVEL`).
//! - `--far-walls`: each window has its own blind and room, stone and precast
//!   windows are darker than the wall, lit windows differ in level and lamp,
//!   and the walls carry the rain's streaks.

pub const SWITCHES: [&str; 54] = ["--porch-lamps", "--no-porch-lamps", "--one-window-rule", "--no-one-window-rule", "--home-evenings", "--no-home-evenings", "--filtered-joints", "--no-filtered-joints", "--office-panes", "--no-office-panes", "--ground-floors", "--no-ground-floors", "--thin-fade", "--no-thin-fade", "--true-layers", "--no-true-layers", "--true-crowns", "--no-true-crowns", "--night-occupancy", "--no-night-occupancy", "--night-steady", "--no-night-steady", "--night-tenants", "--no-night-tenants", "--far-lamp-light", "--no-far-lamp-light", "--city-lights", "--no-city-lights", "--deep-fins", "--no-deep-fins", "--true-glass", "--no-true-glass", "--wall-variance", "--no-wall-variance", "--open-crown", "--no-open-crown", "--ferry-dark-doors", "--no-ferry-dark-doors", "--wavy-glass", "--no-wavy-glass", "--real-crowns", "--no-real-crowns", "--wall-weather", "--no-wall-weather", "--shop-interiors", "--no-shop-interiors", "--eave-lamps", "--no-eave-lamps", "--far-roofs", "--no-far-roofs", "--far-walls", "--no-far-walls", "--window-rule", "--no-window-rule"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// Values selected by the launch arguments, before live edits.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> + '_ {
    SWITCHES.chunks_exact(2).map(|p| (&p[0][2..], last(args, p[0], p[1])))
}

/// What the last of `on` and `off` among `args` says; off when neither is given.
fn last(args: &[String], on: &str, off: &str) -> bool {
    args.iter().rev().find(|a| *a == on || *a == off).is_some_and(|a| a == on)
}

fn from_env(on: &str, off: &str) -> bool {
    last(&std::env::args().collect::<Vec<_>>(), on, off)
}

/// `--city-lights`.
pub fn city_lights() -> bool {
    crate::lab::toggle_u32("city_lights", from_env("--city-lights", "--no-city-lights") as u32) == 1
}

/// `--far-lamp-light` (off; `--no-far-lamp-light`; lab toggle `far_lamp_light` = 1 at start-up):
/// past the frame's lamp lights every surface near the ground takes the lamp map's light, and
/// the city's glow lies on what faces up (look_light.wgsl `lk_far_lamp_surface`, sky.rs's map).
pub fn far_lamp_light() -> bool {
    crate::lab::toggle_u32("far_lamp_light", from_env("--far-lamp-light", "--no-far-lamp-light") as u32) == 1
}

/// look_light.wgsl with `--city-lights`' and `--far-lamp-light`'s constants as this run has them.
pub(crate) fn city_lights_wgsl(mut src: String) -> String {
    if far_lamp_light() {
        src = src.replace("const LK_FL_ON: bool = false;", "const LK_FL_ON: bool = true;");
    }
    if city_lights() {
        return src.replace(CL_OFF, CL_ONWARD);
    }
    src
}

/// `--far-roofs`.
pub fn roofs() -> bool {
    from_env("--far-roofs", "--no-far-roofs")
}

/// `--far-walls`.
pub fn walls() -> bool {
    from_env("--far-walls", "--no-far-walls")
}

/// `--window-rule`.
pub fn window_rule() -> bool {
    from_env("--window-rule", "--no-window-rule")
}

/// Days since 1970, for the colour-changing lights (`EO_NIGHT_DAY` pins one).
fn today() -> u64 {
    std::env::var("EO_NIGHT_DAY").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400)
    })
}

/// `--light-calendar plain|holiday|auto` (the last one wins; auto by default):
/// whether the holiday lights burn. Auto reads the game's date: late November
/// (day 328) to 11 January, the weeks the city's holiday lighting is up.
fn holiday() -> bool {
    holiday_on(&std::env::args().collect::<Vec<_>>(), eo_look::sun::day_of_year())
}

fn holiday_on(args: &[String], day_of_year: f64) -> bool {
    let asked = args.windows(2).rev().find(|w| w[0] == "--light-calendar").map(|w| w[1].as_str());
    match asked {
        Some("holiday") => true,
        Some("plain") => false,
        _ => day_of_year >= 328.0 || day_of_year < 12.0,
    }
}

/// `--one-window-rule` (off by default): one answer to "is this window lit" (window_lit.rs).
pub fn one_window_rule() -> bool {
    crate::lab::toggle_u32("one_window_rule", from_env("--one-window-rule", "--no-one-window-rule") as u32) == 1
}

/// `--ground-floors` (off by default): tower ground floors after dark by use and hour.
pub fn ground_floors() -> bool {
    from_env("--ground-floors", "--no-ground-floors")
}

/// rooms.wgsl with `--window-rule`'s constant as this process was started (off: the text as it is).
pub fn rooms_wgsl(src: &str) -> String {
    let mut s = src.to_string();
    for (on, off, new) in [
        (window_rule() || one_window_rule(), WL_OFF, WL_ONWARD),
        (one_window_rule(), "const OW_ON: bool = false;", "const OW_ON: bool = true;"),
        (crate::window_lit::porch_lamps(), "const PL_ON: bool = false;", "const PL_ON: bool = true;"),
        (from_env("--wall-weather", "--no-wall-weather"), WW_OFF, WW_ONWARD),
        (from_env("--shop-interiors", "--no-shop-interiors"), SI_OFF, SI_ONWARD),
        (city_lights(), CL_OFF, CL_ONWARD),
        (crate::lab::toggle_u32("night_occupancy", from_env("--night-occupancy", "--no-night-occupancy") as u32) == 1, "const NO_ON: bool = false;", "const NO_ON: bool = true;"),
        (crate::lab::toggle_u32("night_steady", from_env("--night-steady", "--no-night-steady") as u32) == 1, "const NS_ON: bool = false;", "const NS_ON: bool = true;"),
        (crate::lab::toggle_u32("ground_floors", ground_floors() as u32) == 1, "const GF_ON: bool = false;", "const GF_ON: bool = true;"),
        (crate::lab::toggle_u32("office_panes", from_env("--office-panes", "--no-office-panes") as u32) == 1, "const PN_ON: bool = false;", "const PN_ON: bool = true;"),
        (crate::lab::toggle_u32("home_evenings", from_env("--home-evenings", "--no-home-evenings") as u32) == 1, "const HE_ON: bool = false;", "const HE_ON: bool = true;"),
        (crate::lab::toggle_u32("filtered_joints", from_env("--filtered-joints", "--no-filtered-joints") as u32) == 1, "const FJ_ON: bool = false;", "const FJ_ON: bool = true;"),
        (crate::lab::toggle_u32("night_tenants", from_env("--night-tenants", "--no-night-tenants") as u32) == 1, "const NT_ON: bool = false;", "const NT_ON: bool = true;"),
        (crate::lab::toggle_u32("true_glass", from_env("--true-glass", "--no-true-glass") as u32) == 1, TG_OFF, TG_ONWARD),
        (crate::lab::toggle_u32("wall_variance", from_env("--wall-variance", "--no-wall-variance") as u32) == 1, WV_OFF, WV_ONWARD),
        (crate::lab::toggle_u32("wavy_glass", from_env("--wavy-glass", "--no-wavy-glass") as u32) == 1, GW_OFF, GW_ONWARD),
    ] {
        if on {
            s = s.replace(off, new);
        }
    }
    s.replace("const CL_DAY: u32 = 0u;", &format!("const CL_DAY: u32 = {}u;", today()))
        .replace("const CL_HOLIDAY: bool = false;", &format!("const CL_HOLIDAY: bool = {};", holiday()))
        .replace("const CL_BALANCE: bool = false;", &format!("const CL_BALANCE: bool = {};", eo_landmarks::night_balance::on()))
}

/// rooms.wgsl's constants, off and on.
pub const WW_OFF: &str = "const WW_ON: bool = false;";
pub const WW_ONWARD: &str = "const WW_ON: bool = true;";
pub const SI_OFF: &str = "const SI_ON: bool = false;";
pub const SI_ONWARD: &str = "const SI_ON: bool = true;";
pub const CL_OFF: &str = "const CL_ON: bool = false;";
pub const CL_ONWARD: &str = "const CL_ON: bool = true;";
pub const TG_OFF: &str = "const TG_ON: bool = false;";
pub const TG_ONWARD: &str = "const TG_ON: bool = true;";
pub const WV_OFF: &str = "const WV_ON: bool = false;";
pub const WV_ONWARD: &str = "const WV_ON: bool = true;";
pub const GW_OFF: &str = "const GW_ON: bool = false;";
pub const GW_ONWARD: &str = "const GW_ON: bool = true;";
pub const WL_OFF: &str = "const WL_ON: bool = false;";
pub const WL_ONWARD: &str = "const WL_ON: bool = true;";

/// The sourced lit tops (native/assets/sf-lit-crowns.json, its NOTICE beside it).
const CROWNS_JSON: &str = include_str!("../../assets/sf-lit-crowns.json");

/// The table's rows the far layer draws (those with a place): x, z, radius, the lit height
/// under the roof (metres) and the colour (linear).
pub fn crown_rows() -> Vec<([f32; 4], [f32; 3])> {
    let table: serde_json::Value = serde_json::from_str(CROWNS_JSON).expect("sf-lit-crowns.json");
    let lin = |v: &serde_json::Value| (v.as_f64().unwrap_or(0.0) as f32 / 255.0).powf(2.2);
    table["towers"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|r| {
                    let at = [r["x"].as_f64()?, r["z"].as_f64()?, r["radius_m"].as_f64()?, r["top_m"].as_f64()?];
                    let c = r["colour_srgb"].as_array()?;
                    Some((at.map(|v| v as f32), [lin(&c[0]), lin(&c[1]), lin(&c[2])]))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The far shader's part of `--real-crowns`: the switch and the table as constants.
pub fn crowns_wgsl() -> String {
    let rows = crown_rows();
    let n = rows.len().max(1);
    let get = |i: usize| rows.get(i).copied().unwrap_or(([0.0; 4], [0.0; 3]));
    let at: Vec<String> = (0..n).map(|i| get(i).0).map(|a| format!("vec4<f32>({:?}, {:?}, {:?}, {:?})", a[0], a[1], a[2], a[3])).collect();
    let rgb: Vec<String> = (0..n).map(|i| get(i).1).map(|c| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2])).collect();
    format!(
        "const CROWN_REAL: bool = {};\nconst CROWN_N: u32 = {n}u;\nconst CROWN_AT = array<vec4<f32>, {n}>({});\nconst CROWN_RGB = array<vec3<f32>, {n}>({});\n",
        from_env("--real-crowns", "--no-real-crowns"),
        at.join(", "),
        rgb.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_light_calendar_follows_the_date_unless_told() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(holiday_on(&args(&[]), 360.0) && holiday_on(&args(&[]), 3.0) && !holiday_on(&args(&[]), 200.0));
        assert!(holiday_on(&args(&["x", "--light-calendar", "holiday"]), 200.0));
        assert!(!holiday_on(&args(&["x", "--light-calendar", "plain"]), 360.0));
        assert!(!holiday_on(&args(&["--light-calendar", "holiday", "--light-calendar", "auto"]), 200.0));
    }

    #[test]
    fn the_composed_rooms_carry_the_day_and_the_calendar() {
        let out = rooms_wgsl("const CL_DAY: u32 = 0u; const CL_HOLIDAY: bool = false;");
        assert!(!out.contains("CL_DAY: u32 = 0u;"), "{out}");
        assert!(out.contains(&format!("CL_HOLIDAY: bool = {};", holiday())), "{out}");
    }

    #[test]
    fn far_wear_is_off_unless_asked_and_the_last_switch_wins() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!last(&args(&["eo-app"]), "--far-roofs", "--no-far-roofs"));
        assert!(last(&args(&["eo-app", "--far-roofs"]), "--far-roofs", "--no-far-roofs"));
        assert!(!last(&args(&["eo-app", "--far-roofs", "--no-far-roofs"]), "--far-roofs", "--no-far-roofs"));
        for s in SWITCHES {
            assert!(accepts(s));
        }
    }

    #[test]
    fn every_lit_crown_names_its_source_and_the_far_rows_are_placed() {
        let table: serde_json::Value = serde_json::from_str(CROWNS_JSON).unwrap();
        for r in table["towers"].as_array().unwrap() {
            assert!(r["source"].as_str().is_some_and(|s| s.starts_with("https://")), "{r}");
        }
        assert!(!crown_rows().is_empty() && crown_rows().iter().all(|(a, _)| a[2] > 0.0 && a[3] > 0.0));
    }

    #[test]
    fn the_far_shader_validates_with_the_switches_off_and_on() {
        use crate::look::{self, ShaderFeatures};
        use wgpu::naga;
        let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, ..ShaderFeatures::ALL };
        for (label, features) in [("play", play), ("plain", ShaderFeatures::NONE)] {
            let off = look::with_shader_features(features, || {
                format!("{}\n{}{}", look::city_shader_source_far(), crate::hlod::far_constants_wgsl(&Default::default()), crate::hlod::draw_wgsl())
            });
            assert!(off.contains("const FL_ROOF_TOPS: bool = false;") && off.contains("const FL_WALL_LIFE: bool = false;"));
            let on = off.replace("const FL_ROOF_TOPS: bool = false;", "const FL_ROOF_TOPS: bool = true;").replace("const FL_WALL_LIFE: bool = false;", "const FL_WALL_LIFE: bool = true;");
            assert!(off.contains(WL_OFF), "{label}: the far shader holds rooms.wgsl");
            assert!(off.contains(WW_OFF) && off.contains(SI_OFF));
            let all = |s: &str| s.replace(WL_OFF, WL_ONWARD).replace(WW_OFF, WW_ONWARD).replace(SI_OFF, SI_ONWARD).replace(GW_OFF, GW_ONWARD).replace(WV_OFF, WV_ONWARD).replace(TG_OFF, TG_ONWARD).replace(CL_OFF, CL_ONWARD).replace("const NT_ON: bool = false;", "const NT_ON: bool = true;").replace("const NO_ON: bool = false;", "const NO_ON: bool = true;").replace("const NS_ON: bool = false;", "const NS_ON: bool = true;").replace("const GF_ON: bool = false;", "const GF_ON: bool = true;").replace("const PN_ON: bool = false;", "const PN_ON: bool = true;").replace("const HE_ON: bool = false;", "const HE_ON: bool = true;").replace("const FJ_ON: bool = false;", "const FJ_ON: bool = true;").replace("const OW_ON: bool = false;", "const OW_ON: bool = true;").replace("const PL_ON: bool = false;", "const PL_ON: bool = true;")
        .replace("const CL_DAY: u32 = 0u;", &format!("const CL_DAY: u32 = {}u;", today()))
        .replace("const CL_HOLIDAY: bool = false;", &format!("const CL_HOLIDAY: bool = {};", holiday()))
        .replace("const CL_BALANCE: bool = false;", &format!("const CL_BALANCE: bool = {};", eo_landmarks::night_balance::on())).replace("const CROWN_REAL: bool = false;", "const CROWN_REAL: bool = true;");
            let ruled = all(&off);
            let near = look::with_shader_features(features, look::city_shader_source);
            assert!(near.contains(WL_OFF) && near.contains("fn lm_authored4("));
            let near_ruled = all(&near);
            // the class pipelines compose their own sources: each must hold the switches' code.
            let classes: Vec<String> = look::with_shader_features(features, || {
                [look::CITY_GENERAL, look::CITY_STREET, look::CITY_LANDMARK, look::CITY_SPECIAL, look::CITY_GLASS].map(|c| all(&look::city_shader_source_class(c))).to_vec()
            });
            for (i, src) in classes.iter().enumerate() {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} class {i}: {}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{label} class {i}: {}", e.emit_to_string(src)));
            }
            for (side, src) in [("off", &off), ("on", &on), ("window rule, far", &ruled), ("window rule, near", &near_ruled)] {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} {side}: {}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{label} {side}: {}", e.emit_to_string(src)));
            }
        }
    }
}

#[cfg(test)]
mod true_sources_tests {
    /// (NOGLOW) Every landmark term that added light from no source is weighed
    /// by `ci_fill()` (0 under `--true-sources`) or gated on `TRUE_SOURCES`. The terms
    /// left are lamps, lit rooms, screens, and reflections of sun and sky, each
    /// a product of a source's value.
    #[test]
    fn painted_terms_are_gated_by_the_true_sources_switch() {
        let src = include_str!("landmarks_surface.wgsl");
        for painted in [
            "(sky_irr * 0.16 + floor_rad)",
            "vec3<f32>(0.64, 0.38, 0.19) * irr",
            "vec3<f32>(0.66, 0.39, 0.19) * irr",
            "vec3<f32>(0.74, 0.52, 0.31) * irr",
            "vec3<f32>(0.34, 0.54, 0.46) * irr",
            "vec3<f32>(0.36, 0.56, 0.46) * irr",
            "moss_col * (look.hemi_sky.xyz",
            "day_cross_refl + night_amber_refl)",
            "vec3<f32>(0.16, 0.19, 0.23) * (fres_m",
            "vec3<f32>(0.52, 0.31, 0.105) * (in_cross",
            "rm_emit + spill",
            "rm_emit + gold_emit",
            "mix(roof_glow",
            "sky_l = max(lk_luma(sky_raw)",
        ] {
            let lines: Vec<&str> = src.lines().filter(|l| l.contains(painted)).collect();
            assert!(!lines.is_empty(), "{painted}: gone");
            assert!(lines.iter().all(|l| l.contains("ci_fill()")), "{painted}: {lines:?}");
            // a fill is never hidden by lights_out: the test must find it with the switch off
            assert!(lines.iter().all(|l| !l.contains("src_on()") || painted == "mix(roof_glow"), "{painted}: {lines:?}");
        }
    }

    /// With every source out (`src_on` 0) each light function of these files
    /// ends in that factor, so it returns exactly zero.
    #[test]
    fn every_real_source_is_weighed_by_lights_out() {
        let rooms = include_str!("rooms.wgsl");
        let landmarks = include_str!("landmarks_surface.wgsl");
        assert!(rooms.contains("return 1.0 - look.sources.x;"));
        for (src, source) in [
            (rooms, "w.light = tint * (level * blind * WL_LEVEL)"),
            (rooms, "+ select(select(0.025, 0.006, NO_ON), 0.0, TRUE_SOURCES)) * WL_LEVEL)"),
            (rooms, "return pal * (level * 0.6"),
            (rooms, "return lit * src"),
            (landmarks, "return mix(wash, white, top)"),
            (landmarks, "lamps * LM_FLOOD_RGB"),
            (landmarks, "(lo * ao + lens) * skyu.bloom_w2.z"),
            (landmarks, "LM_TOWER_FLOOD_RGB * e"),
            (landmarks, "lens_rgb * (bloom_hdr"),
            (landmarks, "LM_BAY_LOWER_LENS_RGB * (hdr"),
            (landmarks, "vec3<f32>(2.35, 2.18, 1.82)"),
            (landmarks, "mix(day_opal, night_opal"),
            (landmarks, "vert_glow * src"),
            (landmarks, "pow(max(skyu.bloom_w2.z / LM_SHOP_DAY_UNITS"),
        ] {
            let lines: Vec<&str> = src.lines().filter(|l| l.contains(source)).collect();
            assert!(!lines.is_empty(), "{source}: gone");
            assert!(lines.iter().all(|l| l.contains("src_on()")), "{source}: {lines:?}");
        }
    }
}

#[cfg(test)]
mod wall_takeover_tests {
    /// (`--true-sources`) A front past the frame list's reach takes the map's lamp light; the
    /// ground's rule (look_light.wgsl `lk_far_street_light`) and the wall's are one.
    #[test]
    fn fronts_past_the_lists_reach_take_the_maps_lamps() {
        let share = |d: f32, reach: f32| {
            let x = ((d - 0.85 * reach) / (0.15 * reach)).clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        assert_eq!((share(100.0, 400.0), share(400.0, 400.0), share(900.0, 400.0)), (0.0, 1.0, 1.0));
        let shader = crate::wgsl!("look_light.wgsl");
        assert_eq!(shader.matches("smoothstep(0.85 * reach, reach, distance(world, skyu.eye.xyz))").count(), 2);
    }
}

#[cfg(test)]
mod lights_out_tests {
    /// (NOGLOW, lab67 lights-out) Every far-cell, sign and shop-lamp emitter
    /// found glowing with the sources out ends in the `lights_out` weight, so
    /// it returns exactly zero then; the painted floors go under the switch.
    #[test]
    fn far_windows_crowns_signs_and_shop_lamps_go_out() {
        let far = include_str!("hlod_draw.wgsl");
        for source in ["let base = skyu.bloom_w2.z * 25.0", "let level = skyu.bloom_w2.z * 25.0", "return light * (glass * slab", "rgb[i] * (skyu.bloom_w2.z * 60.0", "let crown_base ="] {
            let lines: Vec<&str> = far.lines().filter(|l| l.contains(source)).collect();
            assert!(!lines.is_empty() && lines.iter().all(|l| l.contains("look.sources.x")), "{source}: {lines:?}");
        }
        assert!(far.contains("foot < 6.0 && !TRUE_SOURCES") && far.contains("* 0.048) * select(1.0, 0.0, TRUE_SOURCES)"));
        let draw = include_str!("draw.wgsl");
        assert!(draw.lines().filter(|l| l.contains("rm_emit = rm_emit + fc.emit")).all(|l| l.contains("look.sources.x")));
        assert!(include_str!("sky.rs").contains("if crate::true_sources::lights_out() { 0.0 } else { shop_k as f32 }"));
    }
}
