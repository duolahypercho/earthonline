//! `--car-day-glass` and `--car-fleet-finish` (agents_draw.wgsl): off, the shader's text without
//! their blocks; on, every module the cars are drawn with; and what their functions give, run on
//! the CPU from the assembled shader (wgsl_cpu.rs).

use super::together::{ALL, GLASS, check, features, module, module_of, name, spread, with};
use super::*;
use crate::agents::with_car_look;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::wgsl_cpu::{Shader, V};

const DAY: &str = "ag_dg_";
const FLEET: &str = "ag_fleet_";

const SWITCHES: [&str; 2] = ["// sf:CAR_DAY_GLASS", "// sf:CAR_FLEET_FINISH"];

/// `raw` without the blocks the `switches` add, and with what they leave out in their place.
pub(super) fn without(raw: &str, switches: &[&str]) -> String {
    let (mut out, mut dropping, mut open) = (String::new(), false, false);
    for line in raw.split_inclusive('\n') {
        let t = line.trim();
        if t.starts_with("// sf:") {
            dropping = false;
            if switches.iter().any(|s| t.starts_with(s)) {
                // (a marker ends the block before it)
                if std::mem::take(&mut open) {
                    out.push_str("// sf:end\n");
                }
                dropping = t.ends_with('+');
                continue;
            }
            // an end left with nothing to close goes too
            if t == "// sf:end" && !std::mem::take(&mut open) {
                continue;
            }
            open = t != "// sf:end";
        }
        if !dropping {
            out.push_str(line);
        }
    }
    out
}

/// Off (the default), the cars' and the mixed module are their text without the switches' blocks,
/// with and without the glass master, whose pane law the day glass uses.
#[test]
fn the_car_look_switches_off_leave_the_text() {
    let raw = crate::wgsl!("agents_draw.wgsl");
    let bare = without(raw, &SWITCHES);
    assert!(raw.contains(DAY) && raw.contains(FLEET) && !bare.contains(DAY) && !bare.contains(FLEET));
    assert!(!crate::agents::car_day_glass() && !crate::agents::car_fleet_finish(), "off by default");
    let jobs: Vec<(u32, bool, bool)> = [0, GLASS, ALL].into_iter().flat_map(|b| [(b, true, false), (b, false, false), (b, true, true)]).collect();
    spread(&jobs, |&(bits, cars, traced)| {
        let now = module(bits, cars, features(traced));
        let then = module_of(&bare, bits, cars, features(traced));
        let other = now.lines().zip(then.lines()).find(|(a, b)| a != b);
        assert!(now == then, "{} cars {cars} traced {traced}: other text, first {other:?}", name(bits));
        assert!(!now.contains(DAY) && !now.contains(FLEET), "{}", name(bits));
        with(bits, || {
            with_shader_features(features(true), || {
                if let Some(rays) = traced.then(|| crate::agents::car_rt_glass_source(&now)).flatten() {
                    assert!(!rays.contains(DAY), "{}: the windows' rays", name(bits));
                }
            });
        });
    });
}

/// The same against a commit's own files: `EO_CAR_BASE_REV` names the one before the switches.
#[test]
#[ignore = "compares with a commit's files"]
fn the_car_look_switches_off_leave_the_base_text() {
    let rev = std::env::var("EO_CAR_BASE_REV").unwrap_or_else(|_| "dee9ab45f".into());
    let repo = eo_data::DataPaths::discover().unwrap().repo_root;
    let show = std::process::Command::new("git").arg("-C").arg(&repo).args(["show", &format!("{rev}:native/eo-render/src/agents_draw.wgsl")]).output().unwrap();
    assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
    let base = String::from_utf8(show.stdout).unwrap();
    for bits in [0, GLASS, ALL] {
        for (cars, traced) in [(true, false), (false, false), (true, true), (false, true)] {
            let now = module(bits, cars, features(traced));
            assert!(now == module_of(&base, bits, cars, features(traced)), "{} cars {cars}, traced {traced}: not {rev}'s text", name(bits));
        }
    }
}

/// Each switch and both validate alone, with each of the seven and with all of them: the cars'
/// and the mixed module, each list's own, the traced maps, the windows' rays and the receiver.
fn every_module(what: &str) {
    let mut jobs = vec![];
    for look in [(true, false), (false, true), (true, true)] {
        jobs.extend([(look, 0, 0), (look, ALL, 0), (look, 0, 1), (look, ALL, 1), (look, 0, 2), (look, ALL, 2)]);
    }
    jobs.extend((0..7).map(|i| ((true, true), 1 << i, 0)));
    let role = |r: u32| 1u32 << (Kinds::ROLES + r);
    let opaque = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
    let glass = Kinds(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | role(1) | role(2) | role(6));
    spread(&jobs, |&((day, fleet), bits, part)| {
        with_car_look(day, fleet, || {
            let what = format!("{what}: day {day}, fleet {fleet}, {}", name(bits));
            if part == 0 {
                for cars in [true, false] {
                    let src = module(bits, cars, features(false));
                    assert_eq!((src.contains("fn ag_dg_cabin("), src.contains("fn ag_fleet_flake(")), (day, fleet), "{what}");
                    check(&format!("{what}, cars {cars}"), &src);
                }
                return;
            }
            let (list, kinds) = [("opaque", opaque), ("glass", glass)][part - 1];
            let (src, _) = specialise(&module(bits, true, features(true)), kinds).unwrap_or_else(|| panic!("{what} {list}: not specialised"));
            check(&format!("{what} {list}"), &src);
            with(bits, || {
                // play's city has a market, whose lamps light what a car mirrors
                let market = ShaderFeatures {
                    supermarket: true, interior_pbr: true, interior_volumes: true, source_lighting: true, rt_interior_emitters: true, ..features(true)
                };
                assert!(market.rt_interior_emitters_active());
                with_shader_features(features(true), || {
                    let traced = crate::agents::car_rt_source(&src).expect("the --car-rt splice points");
                    check(&format!("{what} traced {list}"), &traced);
                    let traced = with_shader_features(market, || crate::agents::car_rt_source(&src)).expect("the --car-rt splice points");
                    assert!(traced.contains("= lk_interior_diffuser_d2("), "{what} traced {list}: the market's lamps");
                    check(&format!("{what} traced {list} by the market"), &traced);
                    let maps = crate::agents::car_rt_maps_source(&src).expect("the --car-rt-maps splice points");
                    check(&format!("{what} traced maps {list}"), &maps);
                    if part == 1 {
                        let (input, shade) = crate::car_wear::receiver_entry();
                        check(&format!("{what} receiver"), &crate::agents::opaque_receiver_source(&src, input, shade));
                    } else {
                        let rays = crate::agents::car_rt_glass_source(&src).expect("the windows' splice point");
                        assert_eq!(rays.contains("ag_dg_open = select(1.0, ag_dg_saw("), day, "{what}: the windows' rays");
                        // seen from inside its car a pane mirrors the dark cabin: no ray, no open sky
                        assert_eq!(rays.contains("ag_dg_open *= 0.0;"), day, "{what}: the pane from inside");
                        check(&format!("{what} window rays"), &rays);
                        let rays = with_shader_features(market, || crate::agents::car_rt_glass_source(&src)).expect("the windows' splice point");
                        assert!(rays.contains("= lk_interior_diffuser_d2("), "{what}: the market's lamps");
                        check(&format!("{what} window rays by the market"), &rays);
                    }
                });
            });
        });
    });
}

/// (`--car-surfaces`) Off, the cars' module is its text without the switch's blocks; on, every
/// module the cars are drawn with compiles, one sample in place of the old noise.
#[test]
fn car_surfaces_compile_in_every_module() {
    const OURS: [&str; 1] = ["// sf:CAR_SURFACES"];
    let raw = crate::wgsl!("agents_draw.wgsl");
    let bare = without(raw, &OURS);
    assert!(raw.contains("ag_car_surface(") && !bare.contains("ag_car_surface("));
    assert!(!crate::car_surfaces::car_surfaces(), "off by default");
    let jobs: Vec<(u32, bool)> = [0, ALL].into_iter().flat_map(|b| [(b, true), (b, false)]).collect();
    spread(&jobs, |&(bits, cars)| {
        let now = module(bits, cars, features(false));
        assert!(now == module_of(&bare, bits, cars, features(false)), "{} cars {cars}: off changes the text", name(bits));
        assert!(!now.contains("ag_sf_"), "{}: off leaves it out", name(bits));
        crate::car_surfaces::with_car_surfaces(true, || {
            let src = module(bits, cars, features(false));
            assert!(src.contains("ag_car_surface(g, in.sf_rest, d.px)") && src.contains("fn ag_sf_per_m("), "{}", name(bits));
            assert!(!src.contains("st_noise(surface_uv * 520.)") && !src.contains("let creases = abs(st_noise"), "{}: the old grain", name(bits));
            check(&format!("surfaces {}, cars {cars}", name(bits)), &src);
        });
    });
    crate::car_surfaces::with_car_surfaces(true, || {
        let role = |r: u32| 1u32 << (Kinds::ROLES + r);
        let kinds = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
        let (src, _) = specialise(&module(0, true, features(true)), kinds).expect("specialised");
        check("surfaces opaque", &src);
        with_shader_features(features(true), || {
            let traced = crate::agents::car_rt_source(&src).expect("the --car-rt splice points");
            check("surfaces traced", &traced);
            let (input, shade) = crate::car_wear::receiver_entry();
            check("surfaces receiver", &crate::agents::opaque_receiver_source(&src, input, shade));
        });
    });
}

#[test]
fn resident_roles_and_car_grain_share_the_mixed_pipeline() {
    use crate::agents::{mixed_draw_source, with_npc_realism, with_npc_realism_test_lock};
    use wgpu::naga::TypeInner;

    // Play can assemble the mixed pipeline while both libraries are resident.
    // Validate the vertex/fragment interface with the wear and damage streams
    // attached. Check that specialization has not silently removed either input.
    for (roles, grain) in [(true, true), (false, true), (true, false), (false, false)] {
        let src = with_npc_realism_test_lock(|| with_npc_realism(roles, || {
            crate::car_surfaces::with_car_surfaces(grain, || with_car_look(true, true, || {
                with(ALL, || mixed_draw_source(features(true), true, true, true, true))
            }))
        }));
        let m = check(&format!("resident roles {roles}, car grain {grain}"), &src);
        let vertex = m.entry_points.iter().find(|v| v.name == "agent_vs").unwrap();
        let output = vertex.function.result.as_ref().unwrap();
        let TypeInner::Struct { members, .. } = &m.types[output.ty].inner else {
            panic!("missing agent vertex outputs");
        };
        let has = |name| members.iter().any(|field| field.name.as_deref() == Some(name) && field.binding.is_some());
        assert_eq!(has("person_role"), roles);
        assert_eq!(has("sf_rest"), grain);
    }
}

#[test]
fn the_car_look_switches_compile_in_every_module() {
    every_module("records");
}

/// With `--car-live-look`, whose switch is the process's: run alone,
/// `-- --ignored --exact agents::car_split::look_tests::the_car_look_switches_take_live_records`.
#[test]
#[ignore = "sets the process's live look; run alone"]
fn the_car_look_switches_take_live_records() {
    crate::car_records::set_live_look(true);
    with_car_look(true, true, || {
        let src = module(0, true, features(false));
        for read in ["ag_live_ag_cg_open_share()", "ag_live_ag_car_flake_cars()", "ag_live_ag_car_flake_light()", "ag_live_ag_car_flake_grey()", "ag_live_ag_car_flake_bound()", "ag_live_ag_car_chosen()", "ag_live_ag_car_flake_metal()"] {
            assert!(src.matches(read).count() > 1, "{read} is not read from the live table");
        }
    });
    every_module("live");
    crate::car_records::set_live_look(false);
}

/// Every number the two switches brought can be edited while the game runs.
#[test]
fn the_car_look_records_are_live() {
    for (id, field) in [
        ("car-glass/cabin/light", "open_share"),
        ("car/paint/fleet-flakes", "cars"),
        ("car/paint/fleet-flakes", "light_from"),
        ("car/paint/fleet-flakes", "grey_band"),
        ("car/paint/fleet-flakes", "bound_cars"),
        ("car/paint/fleet-flakes", "chosen"),
        ("car/master/paint", "flake_metal"),
    ] {
        assert!(crate::car_records::can_be_live(id, field), "{id} {field}");
    }
}

/// The cars' module with both switches, each constant of `set` given another value.
fn shader(set: &[(&str, &str)]) -> Shader {
    let mut src = with_car_look(true, true, || module(0, true, features(true)));
    for (from, to) in set {
        assert_eq!(src.matches(from).count(), 1, "{from}");
        src = src.replace(from, to);
    }
    Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))))
}

/// The share of the fleet with metallic flakes, at the record's 0, 0.5 (shipped) and 1: none at
/// all, half of it and every mid grey as the shader had it, every car of any colour.
#[test]
fn the_fleets_flake_share_follows_its_record() {
    const SHIPPED: &str = "const AG_CAR_FLAKE_CARS: f32 = 0.5;";
    let grid = |s: &Shader, pl: f32, grey: bool| -> Vec<bool> {
        (0..400).map(|k| s.call("ag_fleet_flake", vec![V::F((k as f32 + 0.5) / 400.0), V::F(pl), V::B(grey)]).unwrap().f() == 1.0).collect()
    };
    let share = |g: Vec<bool>| g.iter().filter(|f| **f).count() as f32 / g.len() as f32;
    let shipped = shader(&[]);
    for pl in [0.0, 0.05, 0.08, 0.081, 0.3, 0.5999, 0.6, 0.61, 0.9] {
        for grey in [false, true] {
            // the shader's own rule before the records
            let before: Vec<bool> = (0..400).map(|k| {
                let h = (k as f32 + 0.5) / 400.0;
                if grey && pl > 0.08 && pl < 0.6 { true } else if pl >= 0.6 { false } else { h < 0.5 }
            }).collect();
            assert_eq!(grid(&shipped, pl, grey), before, "lightness {pl}, grey {grey}");
        }
    }
    // (a dark colour, a mid grey, white)
    let cars = [(0.1, false), (0.3, true), (0.85, true)];
    let shares = |s: &Shader| cars.map(|(pl, grey)| share(grid(s, pl, grey)));
    assert_eq!(shares(&shipped), [0.5, 1.0, 0.0]);
    assert_eq!(shares(&shader(&[(SHIPPED, "const AG_CAR_FLAKE_CARS: f32 = 0.0;")])), [0.0; 3]);
    assert_eq!(shares(&shader(&[(SHIPPED, "const AG_CAR_FLAKE_CARS: f32 = 1.0;")])), [1.0; 3]);
    assert_eq!(shares(&shader(&[(SHIPPED, "const AG_CAR_FLAKE_CARS: f32 = 0.25;")])), [0.25, 1.0, 0.0]);
}

/// A white fleet car that carries a finish (1 metallic, 2 gloss, 3 pearl, 4 satin) is drawn with
/// it; with none, or with a player's profile (8 on), its paint is as it was.
#[test]
fn a_white_fleet_car_keeps_its_own_finish() {
    let s = shader(&[]);
    let (params, flags, clip) = (s.member("Material", "params"), s.member("Material", "flags"), s.member("AgAgent", "clip"));
    let run = |code: u32, bound: f32| {
        let member = |of: V, k: usize, v: V| {
            let V::L(mut l) = of else { unreachable!() };
            l[k] = v;
            V::L(l)
        };
        let agent = member(member(s.zeros("AgAgent"), clip, V::U(code << 24)), s.member("AgAgent", "color"), V::U(0x00ff_ffff));
        let paint = member(member(s.zeros("Material"), flags, V::U(256)), params, V::vec(&[0.45, 0.0, 0.0, bound]));
        s.store(&s.global("ag_selected"), paint);
        s.store(&s.global("ag_paint_finish"), V::U(0));
        let g = s.alloc(s.zeros("AgSurf"));
        s.call("ag_fleet_choice", vec![g, agent]);
        let selected = s.load(&s.global("ag_selected")).list()[params].floats();
        (s.load(&s.global("ag_paint_finish")).u(), selected)
    };
    for code in 1..=4 {
        // (params.w -1: `ag_car_prepare` takes the finish by its code; its metal and gloss: the record's)
        assert_eq!(run(code, 0.0), (code, vec![0.39, 0.46, 0.0, -1.0]), "finish {code}");
    }
    for code in [0, 5, 8] {
        assert_eq!(run(code, 0.0), (0, vec![0.45, 0.0, 0.0, 0.0]), "code {code}: as it was");
    }
    assert_eq!(run(3, -5.0), (0, vec![0.45, 0.0, 0.0, -5.0]), "a paint of another family: as it was");
    // and the paint's own rule reads both, whatever the colour
    let text = crate::wgsl!("agents_draw.wgsl");
    assert!(text.contains("let custom_paint = !works && ((family == 1. && (base.flags & AG_M_PAINT) != 0u) || body_vinyl);") && text.contains("let finish = max(1u, ag_paint_finish);"));
}

/// A cabin behind glass that passes 0.73 and 0.2 of the light: its sky and lamps by the windows'
/// share of its view and the glass, the sun (where its shadow lets it in) by the glass alone; the
/// outside of the car as it was. The pane's own numbers are eo-agents' `glass::pane`.
#[test]
fn a_cabins_light_came_in_through_its_glass() {
    let s = shader(&[]);
    let light = |marked: bool, turned: f32, paint: bool, t: f32| s.call("ag_dg_cabin", vec![V::B(marked), V::F(turned), V::B(paint), V::F(t)]).unwrap().floats()[..2].to_vec();
    let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
    let open = 0.23;
    for t in [0.73, 0.2] {
        let trim = light(true, 0.0, false, t);
        assert!(near(trim[0], open * t) && near(trim[0] + trim[1], t), "{t}: {trim:?}");
        for shell in [light(true, 0.0, true, t), light(true, 1.0, false, t), light(false, 1.0, true, t)] {
            assert!(near(shell[0], open * t) && near(shell[1], 0.0), "{t}: {shell:?}");
        }
        assert_eq!(light(false, 0.0, true, t), [1.0, 0.0], "outside");
    }
    let index = f64::from(s.named("AG_CG_N").f());
    let mut shown = vec![];
    for t0 in [0.73, 0.2] {
        for deg in [0.0f64, 45.0, 60.0, 75.0, 85.0] {
            let nv = deg.to_radians().cos();
            let o = s.call("ag_dg_optics", vec![V::F(t0 as f32), V::F(nv as f32)]).unwrap().floats();
            let [reflects, passes] = eo_agents::automotive::glass::pane(t0, nv, index);
            assert!((f64::from(o[0] + o[1]) - reflects).abs() < 1e-3 && (f64::from(o[2]) - passes).abs() < 1e-3, "{t0} at {deg}: {o:?}, {reflects} {passes}");
            shown.push(format!("glass {t0} at {deg} degrees reflects {reflects:.3}, passes {passes:.3}"));
        }
    }
    println!("{}", shown.join("\n"));
}

/// (`--car-day-glass`) A cabin's surfaces are lit by the windows' share alone: the arches' and
/// the underside's shade, the street side's, left a headliner (it faces down) a tenth of its
/// light. The estimate the day glass replaces is no longer compiled beside it.
#[test]
fn a_cabins_ceiling_is_not_shaded_as_the_underside() {
    let spared = "occ = select(occ, 1.0, (role == AG_ROLE_INTERIOR) | (in.glass_pane == 8u));";
    for day in [true, false] {
        let src = with_car_look(day, false, || module(0, true, features(false)));
        assert_eq!(src.matches(spared).count(), usize::from(day), "day glass {day}");
        assert!(!day || !src.contains("AG_CAR_CABIN_AO * ag_cg_cabin("), "the estimate, overwritten");
    }
}

/// (`--car-sharp-reflections`) The composite takes `lk_cc_ind` out of the paint and puts a ray's
/// light times `lk_cc_w` in. The first is what the colour holds, occlusion and all; the second is
/// the lacquer's reflectance alone, since the ray met what stands before the paint. Two lines
/// change, the shader does not grow, and without the switch it is as it was.
#[test]
fn a_doors_traced_reflection_is_not_shaded_twice() {
    use crate::rt_reflect::mirror::{COAT, COAT_AT, with_enabled};
    let receiver = |on: bool| with_car_look(false, false, || {
        with_enabled(on, || with_shader_features(features(true), || {
            let cars = with_enabled(false, || module(0, true, features(true)));
            crate::agents::opaque_receiver_source(&cars, "AgOut", "ag_shade(in)")
        }))
    });
    let (off, on) = (receiver(false), receiver(true));
    assert_eq!((off.matches(COAT_AT).count(), off.matches(COAT).count()), (1, 0), "off");
    assert_eq!((on.matches(COAT_AT).count(), on.matches(COAT).count()), (0, 1), "on");
    assert!(on.replacen(COAT, COAT_AT, 1) == off, "nothing else changes");
    assert!(on.len() <= off.len() + 2, "the receiver is near the size Apple's compiler refuses");
    // what the colour holds, and so what is taken out of it, keeps its occlusion
    assert!(on.contains("sky_coat * (rad_c * (0.04 * dfg_c.x + dfg_c.y) * coat_occ + cc_dir + coat_l)"));
    crate::cache_visibility_test::validate(&on);
}

/// The traced passes take a surface's own indirect light out of its colour and put theirs in
/// (rt_composite.rs): from a cabin or a driver, whose light is scaled to what the glass lets in,
/// they take the scaled share, so no channel goes under zero. Off, the receivers' text is as it was.
#[test]
fn a_cabins_receiver_is_scaled_as_its_colour() {
    let people = |day: bool| with_car_look(day, false, || {
        with(GLASS, || with_shader_features(features(true), || crate::agents::opaque_receiver_source(&module(GLASS, false, features(true)), "AgOut", "ag_shade(in)")))
    });
    let cars = |bits: u32, day: bool| with_car_look(day, false, || {
        with(bits, || {
            let (input, shade) = crate::car_wear::receiver_entry();
            with_shader_features(features(true), || crate::agents::opaque_receiver_source(&module(bits, true, features(true)), input, shade))
        })
    });
    assert!(!cars(0, false).contains("ag_receiver_scale"), "off");
    let calls = |src: &str| (src.matches("ag_receiver_scale(max(car.cg, 0.0)").count(), src.matches("ag_receiver_scale(vec3<f32>(seat.x)").count(), src.matches("fn ag_receiver_scale(").count());
    assert_eq!(calls(&cars(GLASS, false)), (1, 0, 1), "the glass master alone");
    let src = cars(ALL, true);
    assert_eq!((calls(&src).0, calls(&src).2), (1, 1), "every switch");
    let drivers = people(true);
    assert_eq!((calls(&drivers).1, calls(&drivers).2), (1, 1), "drivers");
    // (`--receivers-first`) the cars before the city are drawn with the same shaders
    crate::receivers_first::set_on(true);
    let first = (cars(ALL, true), people(true));
    crate::receivers_first::set_on(false);
    assert!(first == (src.clone(), drivers), "--receivers-first");
    // after the colour's own scale, before anything is added to it
    let scale = src.find("(c.rgb - cg_fog) * car.cg").unwrap();
    let keep = src.find("ag_receiver_scale(max(car.cg").unwrap();
    // a mirror's glass gives the rays its whole reflection, after the cabin's scale
    assert!(src[keep..].contains("if (ag_silver.x > 0.0) { rtg_d = vec4<f32>(ag_silver * (1.0 - lk_fog_out), rtg_d.a); }"));
    assert!(scale < keep && keep < src[scale..].find("cg_direct * cg_sun").unwrap() + scale);

    // a shaded seat under a blue sky: a cabin's traced light is a tenth of the map's
    let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
    let (sky, seat_fog) = ([0.10f32, 0.16, 0.30], 0.0);
    let left = |kept: f32| -> Vec<f32> {
        for (g, v) in [("rtg_a", sky), ("rtg_b", [0.1; 3]), ("rtg_c", [0.01, 0.02, 0.04]), ("rtg_d", [0.04; 3]), ("rtg_k", [0.5; 3])] {
            s.store(&s.global(g), V::vec(&[v[0], v[1], v[2], 0.7]));
        }
        s.call("ag_receiver_scale", vec![V::vec(&[kept; 3]), V::vec(&[kept * 2.0; 3])]);
        let of = |g: &str| s.load(&s.global(g)).floats();
        let (a, b, c, d, k) = (of("rtg_a"), of("rtg_b"), of("rtg_c"), of("rtg_d"), of("rtg_k"));
        assert!([&a, &b, &c, &d, &k].iter().all(|v| v[3] == 0.7), "roughness, visibility and class stay");
        assert!((k[0] - kept).abs() < 1e-6, "the sun by its own share");
        (0..3).map(|i| {
            let colour = seat_fog + (sky[i] + [0.01, 0.02, 0.04][i]) * 0.17; // as `ag_shade_all` leaves it
            colour + (b[i] * sky[i] - a[i]) + (d[i] * sky[i] - c[i])
        }).collect()
    };
    assert!(left(1.0).iter().all(|c| *c < 0.0), "taken out whole: {:?}", left(1.0));
    let shaded = left(0.17);
    assert!(shaded.iter().all(|c| *c > 0.0), "{shaded:?}");
    assert!((shaded[2] / shaded[0] - sky[2] / sky[0]).abs() < 0.2, "the sky's own hue: {shaded:?}");
}

/// The windows are solid to the traced passes' rays: they find a cabin a sealed, dark box, and must
/// not put that in place of the light the windows let in. A door's outside and a pane keep theirs.
#[test]
fn a_cabin_keeps_its_windows_light_from_the_traced_passes() {
    let s = shader(&[]);
    let traced = |within: f32, sun: f32, cg: f32| {
        s.store(&s.global("ag_dg_in"), V::F(within));
        s.store(&s.global("ag_dg_sun"), V::F(sun));
        let left = s.call("ag_dg_traced", vec![V::F(cg)]).unwrap().f();
        (left, left + s.load(&s.global("ag_dg_sun")).f())
    };
    let near = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6;
    for t in [0.73, 0.2] {
        let part = s.call("ag_dg_cabin", vec![V::B(true), V::F(0.0), V::B(false), V::F(t)]).unwrap().floats();
        assert_eq!(part[2], 1.0);
        assert!(near(traced(part[2], part[1], part[0]), (0.0, t)), "a dash: nothing to trade, all of its sun");
        let half = s.call("ag_dg_cabin", vec![V::B(false), V::F(0.5), V::B(true), V::F(t)]).unwrap().floats();
        assert!(near(traced(half[2], half[1], half[0]), (0.5, half[0])), "half turned: the outer half");
    }
    let out = s.call("ag_dg_cabin", vec![V::B(false), V::F(0.0), V::B(true), V::F(0.73)]).unwrap().floats();
    assert_eq!(out[2], 0.0);
    for cg in [1.0, 1.7, -1.0] {
        assert!(near(traced(0.0, 0.0, cg), (cg, cg)), "a door, a pane's mirror, a pane gone: as before");
    }
    assert!(near(traced(1.0, 0.0, 1.0), (0.0, 1.0)), "the mirror in there: all of the street it shows");
    // after the colour took the scale, before the receivers read it; a driver as the seat
    let text = crate::wgsl!("agents_draw.wgsl");
    let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("{what}"));
    assert!(at("ag_dg_in = lit.z;") < at("ag_dg_in = select(ag_dg_in, 1.0, in.glass_pane == 8u);"), "every part marked as in the cabin, whatever it is made of");
    assert!(at("(c.rgb - cg_fog) * car.cg") < at("car.cg = ag_dg_traced(car.cg);") && at("car.cg = ag_dg_traced(car.cg);") < at("// CAR_RECEIVER_KEEP"));
    assert!(at("ag_dg_person(lit_g, c.rgb") < at("seat = vec3<f32>(1.0 - in_cabin, in_cabin * (share.x + share.y), 1.0);") && at("seat = vec3<f32>(1.0 - in_cabin") < at("// SEAT_RECEIVER_KEEP"));
}

/// Change the three live records in one assembled material. Only the sky
/// lookup and shadow map are fixed inputs. Window, bounce and seat lighting
/// run together, including the zero-window and opaque-glass limits.
#[test]
fn a_cabin_and_seat_stay_finite_at_live_opening_limits() {
    let mut s = shader(&[
        ("const AG_CG_OPEN_SHARE:", "var<private> AG_CG_OPEN_SHARE:"),
        ("const AG_CG_SEAT_OPEN:", "var<private> AG_CG_SEAT_OPEN:"),
        ("const AG_DG_SEAT_T:", "var<private> AG_DG_SEAT_T:"),
    ]);
    s.stub("lk_sh", V::vec(&[0.; 3]));
    s.stub("lk_phys", V::F(0.));
    s.stub("lk_shadow_tent", V::F(0.));
    let put = |obj: V, field: usize, value: V| {
        let V::L(mut l) = obj else { unreachable!() };
        l[field] = value;
        V::L(l)
    };
    let normal = V::vec(&[0., 0., 1.]);
    let mut surface = s.zeros("Surface");
    for (k, v) in [("albedo", V::vec(&[1.; 3])), ("n", normal.clone()), ("ao", V::F(1.))] {
        surface = put(surface, s.member("Surface", k), v);
    }
    let mut g = s.zeros("AgSurf");
    for (k, v) in [("s", surface), ("n", normal.clone()), ("ng", normal)] {
        g = put(g, s.member("AgSurf", k), v);
    }
    let mut look = s.zeros("Look");
    for k in ["hemi_sky", "hemi_ground"] {
        look = put(look, s.member("Look", k), V::vec(&[1.; 4]));
    }
    let turn = V::vec(&[0., 0., 0., 1.]);
    let near = |got: f32, want: f32| assert!((got - want).abs() < 1e-5, "got {got}, want {want}");
    let rho = s.named("AG_CG_CABIN_RHO").f();
    let inner = s.named("AG_CG_GLASS_INNER").f();
    for mean in [0., 0.23, 1.] {
        s.store(&s.global("AG_CG_OPEN_SHARE"), V::F(mean));
        // The bore uses the mean. With local geometry a window keeps its
        // own opening and returns the remaining transmission to the sun.
        let part = |name: &str, marked, turned| {
            s.call(name, vec![V::B(marked), V::F(turned), V::B(false), V::F(0.75)]).unwrap().floats()
        };
        let coarse = part("ag_dg_cabin", true, 0.);
        near(coarse[0], mean * 0.75);
        near(coarse[0] + coarse[1], 0.75);
        for open in [0., 0.2, 1.] {
            let at = |marked, turned| {
                let p = part("ag_dg_panel", marked, turned);
                s.call("ag_dg_at", vec![V::vec(&p[..2]), V::F(p[2]), V::F(open)]).unwrap().floats()
            };
            let dash = at(true, 0.);
            near(dash[0], open * 0.75);
            near(dash[0] + dash[1], 0.75);
            near(at(false, 0.)[0], 1.);
            near(at(false, 0.5)[0], (0.5 + 0.5 * 0.23 * 0.75) * (0.5 + 0.5 * open / 0.23));
        }
        for open in [0., 0.30, 1.] {
            s.store(&s.global("AG_CG_SEAT_OPEN"), V::F(open));
            for t in [0., 0.75, 1.] {
                s.store(&s.global("AG_DG_SEAT_T"), V::F(t));
                let share = s.call("ag_dg_seat", vec![]).unwrap().floats();
                near(share[0], open * t);
                near(share[0] + share[1], t);
                let reflectance = (1. - mean) * rho + mean * inner;
                let bounce = mean * t * rho / (1. - reflectance) * s.named("AG_DG_PERSON_FILL").f() / std::f32::consts::PI;
                for sun in [-1., 1.] {
                    let frame = put(look.clone(), s.member("Look", "sun"), V::vec(&[0., sun, 0., 0.]));
                    s.store(&s.global("look"), frame);
                    let directional = s.call("ag_dg_openings", vec![g.clone(), turn.clone()]).unwrap().floats();
                    assert!(directional[0] > 0.);
                    let lit = s.call("ag_dg_person", vec![g.clone(), V::vec(&[1.; 3]), V::vec(&[0.; 3]),
                        V::vec(&share), turn.clone()]).unwrap().floats();
                    for (got, sky) in lit.into_iter().zip(directional) {
                        let day = sky * s.named("AG_DG_PERSON_LIFT").f() * (open * t / (0.30 * 0.75));
                        near(got, bounce + if sun > 0. { day } else { open * t });
                    }
                }
            }
        }
    }
}

/// Where the shader gives a cabin's materials their look.
fn at_role(text: &str) -> usize {
    text.find("// The cabin in its own shade; the screen dark in a parked car.").unwrap()
}

/// From a seat no pane stands between the eye and the dash: the glass colours its light once, on
/// the way in; from the street twice.
/// `--seated-light` beside the cars' switches: the cars' and the mixed module still validate,
/// with the day glass and without it, and the person's light is in them once.
#[test]
fn the_seat_light_validates_in_the_cars_and_mixed_modules() {
    for (day, cars) in [(false, false), (true, false), (false, true), (true, true)] {
        let src = crate::agents::with_seated_light(true, || with_car_look(day, false, || module(if day { ALL } else { 0 }, cars, features(false))));
        assert_eq!(src.matches("fn ag_dg_person(").count(), 1, "day {day} cars {cars}");
        assert_eq!(src.matches("const AG_DG_SEAT_T").count(), 1, "day {day} cars {cars}");
        crate::cache_visibility_test::validate(&src);
    }
}

/// (car-glass/cabin/light seat_sky) A black dash in full shade, seen by its driver beside a sunlit
/// street: the sky through the windscreen lies on it as matte light and as sheen, a footwell keeps
/// its dark, and what mirrors a seat or a door has no sheen of the sky.
#[test]
fn a_shaded_dash_shows_what_its_windows_give_it() {
    let src = crate::agents::with_seated_light(true, || with_car_look(true, true, || module(0, true, features(true))));
    let mut s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
    s.stub("ag_cg_frame", V::vec(&[0.0, 1.4, 1.0, 0.95]));
    s.stub("lk_sh", V::vec(&[0.0; 3]));
    s.stub("lk_phys", V::F(0.0));
    let put = |of: V, k: usize, v: V| {
        let V::L(mut l) = of else { unreachable!() };
        l[k] = v;
        V::L(l)
    };
    let wheel = |x: f32, z: f32| V::vec(&[x, 0.33, z, 0.0]);
    let model = put(s.zeros("AgModel"), s.member("AgModel", "wheel"), V::L(vec![wheel(0.78, 1.4), wheel(-0.78, 1.4), wheel(0.78, -1.4), wheel(-0.78, -1.4)]));
    s.store(&s.global("ag_models"), V::L(vec![model]));
    // (measured in play, sunny 10:30: the sky lobe up 0.85, 1.02, 1.40; the street's taken warm)
    let mut look = s.zeros("Look");
    for (name, v) in [("hemi_sky", [0.85, 1.02, 1.40, 1.0]), ("hemi_ground", [0.34, 0.30, 0.26, 1.0])] {
        look = put(look, s.member("Look", name), V::vec(&v));
    }
    s.store(&s.global("look"), look);
    let agent = put(s.zeros("AgAgent"), s.member("AgAgent", "rot"), V::vec(&[0.0, 0.0, 0.0, 1.0]));
    let eye = glam::Vec3::new(0.37, 1.18, -0.25);
    let lum = |c: Vec<f32>| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    // the light a part at `p` facing `n` gives back to the driver, matte and with its sheen
    let part = |p: [f32; 3], n: [f32; 3], albedo: f32, rough: f32| {
        let n = glam::Vec3::from(n).normalize();
        let v = (eye - glam::Vec3::from(p)).normalize();
        let fields = [("albedo", V::vec(&[albedo; 3])), ("n", V::vec(&n.to_array())), ("ao", V::F(1.0)), ("rough", V::F(rough))];
        let surface = fields.into_iter().fold(s.zeros("Surface"), |f, (k, v)| put(f, s.member("Surface", k), v));
        let mut g = s.zeros("AgSurf");
        for (name, v) in [("s", surface), ("n", V::vec(&n.to_array())), ("v", V::vec(&v.to_array()))] {
            g = put(g, s.member("AgSurf", name), v);
        }
        let vis = s.call("ag_dg_windows", vec![V::vec(&p), V::vec(&n.to_array()), V::U(0)]).unwrap().f();
        let all = lum(s.call("ag_dg_through", vec![g, V::vec(&p), V::F(vis), agent.clone()]).unwrap().floats());
        let r = v.reject_from(n) * -1.0 + n * v.dot(n);
        let out = s.call("ag_dg_leaves", vec![V::vec(&p), V::vec(&r.to_array()), V::F(rough), V::U(0)]).unwrap().f();
        (all, out, vis)
    };
    let top = part([0.0, 0.93, 0.62], [0.0, 1.0, 0.1], 0.045, 0.68);
    let face = part([-0.2, 0.78, 0.42], [0.0, 0.25, -1.0], 0.045, 0.68);
    let door = part([0.7, 0.75, 0.0], [-1.0, 0.1, 0.0], 0.045, 0.6);
    let foot = part([0.37, 0.25, 0.5], [0.0, 1.0, 0.0], 0.045, 0.9);
    let roof = part([0.2, 1.38, 0.3], [0.0, -1.0, 0.0], 0.045, 0.86);
    println!("light back to the driver, of the glass and vis: top {top:?} face {face:?} door {door:?} foot {foot:?} roof {roof:?}");
    // (scene units the play view shows as about 25 to 90 of 255: 0.0014 as 11, 0.076 as 113)
    let lift = s.named("AG_CG_SEAT_LIFT").f();
    assert!((0.006..0.05).contains(&(top.0 * lift)), "a dash top: {top:?}");
    assert!(top.1 > 0.6 && top.0 > 2.0 * face.0, "the sky's sheen lies on the top: {top:?} {face:?}");
    assert!(face.1 < 0.2 && door.1 < 0.2 && foot.1 < 0.1, "no sky where a seat, a door or the dash is mirrored: {face:?} {door:?} {foot:?}");
    assert!((0.0008..0.008).contains(&(face.0 * lift)) && (0.0008..0.008).contains(&(door.0 * lift)), "a face and a door still read: {face:?} {door:?}");
    // (a lining is seen at a low angle too, and mirrors the street ahead)
    assert!(roof.0 < 0.3 * top.0 && foot.0 < 0.15 * top.0, "a lining and a footwell keep their dark: {roof:?} {foot:?}");
}

#[test]
fn a_cabin_seen_from_its_seat_is_tinted_once() {
    let mut s = shader(&[]);
    s.stub("ag_cg_frame", V::vec(&[0.0, 1.4, 1.0, 0.95]));
    let put = |of: V, k: usize, v: V| {
        let V::L(mut l) = of else { unreachable!() };
        l[k] = v;
        V::L(l)
    };
    // a sedan: its axles 1.4 m ahead and behind, its wheels 0.78 m out
    let wheel = |x: f32, z: f32| V::vec(&[x, 0.33, z, 0.0]);
    let model = put(s.zeros("AgModel"), s.member("AgModel", "wheel"), V::L(vec![wheel(0.78, 1.4), wheel(-0.78, 1.4), wheel(0.78, -1.4), wheel(-0.78, -1.4)]));
    s.store(&s.global("ag_models"), V::L(vec![model]));
    let look = s.global("look");
    let seen = |yaw: f32, scale: f32, eye: [f32; 3]| {
        let (q, at) = (glam::Quat::from_rotation_y(yaw) * glam::Quat::from_rotation_x(0.1), glam::Vec3::new(1410.0, 12.5, -1016.0));
        let fields = [("rot", V::vec(&q.to_array())), ("pos", V::vec(&at.to_array())), ("scale", V::F(scale))];
        let agent = fields.into_iter().fold(s.zeros("AgAgent"), |a, (k, v)| put(a, s.member("AgAgent", k), v));
        let cam = at + q * (glam::Vec3::from(eye) * scale);
        s.store(&look, put(s.zeros("Look"), s.member("Look", "cam_pos"), V::vec(&[cam.x, cam.y, cam.z, 1.0])));
        matches!(s.call("ag_cg_eye_inside", vec![agent]), Some(V::B(true)))
    };
    for (yaw, scale) in [(0.0, 1.0), (2.3, 1.0), (-0.7, 1.05)] {
        for eye in [[0.37, 1.15, 0.2], [-0.37, 1.15, 0.2], [0.4, 1.1, -0.8], [0.0, 1.3, 0.0]] {
            assert!(seen(yaw, scale, eye), "a seat at {eye:?}, turned {yaw}, scaled {scale}");
        }
        for eye in [[1.3, 1.15, 0.2], [0.0, 1.6, 0.0], [0.0, 1.2, 1.5], [0.0, 1.3, -2.2], [0.3, -0.2, 0.0]] {
            assert!(!seen(yaw, scale, eye), "the street, the roof, the bonnet, the boot or under it: {eye:?}");
        }
    }
    // a pane's colour once, with the light-through once: the share that reaches a dash, by channel
    let (once, twice) = (s.named("AG_CF_GLASS_T").floats(), s.named("AG_CF_CABIN").floats());
    let lum = |c: &[f32]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    for k in 0..3 {
        assert!((twice[k] - once[k] * once[k] / lum(&once)).abs() < 2e-3, "seen through the glass again: {twice:?}");
    }
    let text = crate::wgsl!("agents_draw.wgsl");
    // (from a seat its dimming alone, no colour: the street through it has none of ours either)
    assert!(text.contains("ag_cf_cabin = select(AG_CF_CABIN, vec3<f32>(dot(AG_CF_GLASS_T, vec3<f32>(0.2126, 0.7152, 0.0722))), ag_cg_eye_inside(a));") && text.contains("(o.rgb - ff) * ag_cf_cabin + ff"));
    assert!(!text.contains("* AG_CF_CABIN"), "every use by the eye's place");
    // the model's own cabin colours: a dial's white marks, a pale headlining
    let cabin = &text[at_role(text)..];
    let cabin = &cabin[..cabin.find("k.fx.y = 1.0;").unwrap()];
    // (a drawn dial's face and the live screen are pictures of their own, not a colour of ours)
    let drawn = ["vec3f(0.006), vec3f(0.72), marks.x", "s.albedo = vec3f(0.01);"];
    let over: Vec<_> = cabin.lines().filter(|l| (l.contains("s.albedo =") || l.contains("s.albedo *=")) && !drawn.iter().any(|d| l.contains(d))).collect();
    assert!(over.is_empty(), "no colour of ours over the model's: {over:?}");
}

/// A ray that meets a rear lens sees the lamp the eye sees: its day and night values, its red and
/// its hold under the exposure's white. Dark by day unless the car brakes, and then no brighter
/// than a lamp of the records' candela over its lens.
#[test]
fn a_rear_lens_is_as_bright_in_a_reflection_as_to_the_eye() {
    for photoreal in [false, true] {
        let f = ShaderFeatures { photoreal, ..features(true) };
        let src = with(0, || with_shader_features(f, || crate::agents::car_rt_source(&module(0, true, f)).unwrap()));
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
        let lens = |braking: bool, on: f32, key: f32| s.call("rt_rear_lens", vec![V::B(braking), V::F(on), V::F(key)]).unwrap().floats();
        let js = eo_agents::catalog::AgentsJs::load().unwrap();
        let (tail, stop) = (&js.hero_lamp["tail"], &js.hero_lamp["brake"]);
        let (red, white) = (s.named("AG_CAR_LED_RED").floats(), s.named("AG_CAR_LAMP_WHITE").f());
        for (braking, on, want) in [(false, 0.0, tail.day), (true, 0.0, stop.day), (false, 1.0, tail.night), (true, 1.0, stop.night.max(tail.night))] {
            for key in [0.3, 1.0, 2.5] {
                let hold = (white / (stop.night as f32 * key)).min(1.0);
                for (got, r) in lens(braking, on, key).iter().zip(&red) {
                    assert!((got - r * want as f32 * hold).abs() < 1e-5, "braking {braking}, lamps {on}, key {key}: {got}");
                }
            }
        }
        assert_eq!(lens(false, 0.0, 1.0), [0.0; 3], "dark by day");
        // 100 cd over 0.0125 m^2, in the red channel of a red of that luminance
        let real = crate::agents::STOP_LAMP_CD / crate::agents::REAR_LAMP_LENS_M2 / eo_sky::photometry::lux_per_unit();
        let shown = lens(true, 0.0, 1.0);
        let y = f64::from(0.2126 * shown[0] + 0.7152 * shown[1] + 0.0722 * shown[2]);
        println!("a stop lamp by day: {y:.3} units, the records' {real:.3}");
        assert!((0.5..=2.0).contains(&(y / real)), "{y} against {real}");
    }
}

/// Where a window's ray met something, the daylight sky mix leaves its colour alone; the sky keeps
/// what the ray did not resolve: the gaps of a crown, a miss, a ray past its range.
#[test]
fn a_traced_window_keeps_what_its_ray_saw() {
    let src = with_car_look(true, false, || {
        with(0, || {
            with_shader_features(features(true), || crate::agents::car_rt_glass_source(&module(0, true, features(true))).unwrap())
        })
    });
    let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap());
    let sky = |open: Option<f32>, day: f32| {
        s.store(&s.global("ag_dg_open"), V::F(open.unwrap_or(1.0)));
        s.call("ag_dg_sky", vec![V::F(day)]).unwrap().f()
    };
    let saw = |gap: f32, dist: f32| s.call("ag_dg_saw", vec![V::F(gap), V::F(dist)]).unwrap().f();
    assert_eq!(s.load(&s.global("ag_dg_open")).f(), 1.0, "no ray: all of the mix");
    for dist in [1.0, 10.0, 40.0] {
        assert_eq!(sky(Some(saw(0.0, dist)), 1.0), 0.0, "a person {dist} m from the eye keeps their colour");
        assert!((sky(Some(saw(0.4, dist)), 1.0) - 0.55 * 0.4).abs() < 1e-6, "a crown's gaps show sky");
    }
    assert!((sky(Some(saw(0.0, 60.0)), 1.0) - 0.55).abs() < 1e-6, "past the rays' range: the map's, as before");
    assert!((sky(None, 1.0) - 0.55).abs() < 1e-6 && sky(None, 0.0) == 0.0, "a miss by day, and by night");
    // a miss leaves it at one, and nothing in the ray's own code branches on the hit
    let pane = &src[src.find("fn ag_rt_pane(").unwrap()..];
    let pane = &pane[..pane.find("\n}").unwrap()];
    assert!(pane.contains("ag_dg_open = select(1.0, ag_dg_saw(gap, dist), h.hit);"));
    assert!(!pane.contains("if ") && pane.matches("return").count() == 1);
    assert_eq!(src.matches("ag_dg_open = ").count(), 1);
}

/// In a tunnel (its own pipeline: lamps and the portal's daylight, no sky of ours) the cabin gets
/// the same share of whatever light the bore has, a window the same glass as in the street, and
/// the rest of the car, and a person outside one, all of it.
#[test]
fn a_cabin_in_a_tunnel_takes_the_tunnels_light() {
    let mut s = shader(&[]);
    s.stub("ag_car_on", V::B(true));
    s.stub("ag_cg_frame", V::vec(&[0.0, 1.4, 0.0, 0.0]));
    s.stub("ag_cg_behind", V::F(0.2));
    s.stub("ag_cg_cabin", V::F(0.73));
    let put = |of: V, k: usize, v: V| {
        let V::L(mut l) = of else { unreachable!() };
        l[k] = v;
        V::L(l)
    };
    let bore = |s: &Shader, class: u32, clip: u32, role: u32, pane: u32, nv: f32| {
        let model = put(s.zeros("AgModel"), s.member("AgModel", "model_class"), V::U(class));
        let agent = put(s.zeros("AgAgent"), s.member("AgAgent", "clip"), V::U(clip));
        s.store(&s.global("ag_models"), V::L(vec![model]));
        s.store(&s.global("ag_agents"), V::L(vec![agent]));
        let n = V::vec(&[0.0, (1.0 - nv * nv).sqrt(), nv]);
        let material = put(s.zeros("Material"), s.member("Material", "flags"), V::U(role << 20));
        let surface = put(s.zeros("Surface"), s.member("Surface", "albedo"), V::vec(&[0.5; 3]));
        let surf = [("s", surface), ("m", material), ("v", V::vec(&[0.0, 0.0, 1.0])), ("n", n.clone())].into_iter().fold(s.zeros("AgSurf"), |g, (k, v)| put(g, s.member("AgSurf", k), v));
        let input = put(put(s.zeros("AgOut"), s.member("AgOut", "normal"), n), s.member("AgOut", "glass_pane"), V::U(pane));
        let g = s.alloc(surf);
        let through = s.call("ag_dg_bore", vec![g.clone(), input]).unwrap().f();
        let after = s.load(&g).list()[s.member("AgSurf", "s")].clone();
        (through, after.list()[s.member("Surface", "alpha")].f())
    };
    let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
    let (interior, trim, glass) = (7, 9, 1);
    let index = f64::from(s.named("AG_CG_N").f());
    assert!(near(bore(&s, 0, 0, interior, 0, 1.0).0, 0.23 * 0.73), "the cabin");
    assert!(near(bore(&s, 0, 0, trim, 8, 1.0).0, 0.23 * 0.73), "trim inside it");
    assert_eq!(bore(&s, 0, 0, trim, 0, 1.0).0, 1.0, "trim outside it");
    assert!(near(bore(&s, 1, 259, 0, 0, 1.0).0, 0.23 * 0.75), "the driver");
    assert_eq!(bore(&s, 1, 0, 0, 0, 1.0).0, 1.0, "a person on foot");
    // the windscreen (0.73) and privacy glass (0.2): what each covers and mirrors
    for (class, t0) in [(1, 0.73), (3, 0.2)] {
        for nv in [1.0f32, 0.5] {
            let [reflects, passes] = eo_agents::automotive::glass::pane(t0, f64::from(nv), index);
            let (mirror, alpha) = bore(&s, 0, 0, glass, class, nv);
            let schlick = 0.04 + 0.96 * (1.0 - nv).powi(5);
            assert!(near(alpha, 1.0 - passes as f32), "{t0} at {nv}: covers {alpha}, passes {passes}");
            assert!((mirror * alpha * schlick - reflects as f32).abs() < 1e-3, "{t0} at {nv}: {mirror} {alpha} {reflects}");
        }
    }
}
