//! `--play-look`: the frame `--play` draws, for `--shots`, `--scene-cards`,
//! `--clip` and `--bench` (main.rs `parse_args_from`) and for `--play --bench`.

use super::*;

fn raw(flags: &[&str]) -> Vec<String> {
    flags.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn rt_wardrobe_keeps_the_play_and_shot_rollback_in_sync() {
    use eo_render::pbr_pipeline::{self as p, BIT_RT_WARDROBE as DYE, PLAY_DEFAULT_MASK};
    let on = "--rt-wardrobe";
    let off = "--no-rt-wardrobe";
    assert_eq!(PLAY_DEFAULT_MASK & DYE, 0);
    for (args, wanted) in [(vec![], false), (vec![on], true), (vec![on, off], false), (vec![off, on], true)] {
        let (_, globals) = play(&args);
        let mut shot = vec!["--play-look"];
        shot.extend(args);
        let mask = globals.pbr_pipeline_mask.unwrap();
        assert_eq!(mask & !DYE, PLAY_DEFAULT_MASK);
        assert_eq!(p::with_mask(mask, p::rt_wardrobe), wanted);
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, Some(mask));
        shot.push("--bench");
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, Some(mask));
    }
}

#[test]
fn kit_wall_datum_matches_shots_and_play() {
    use eo_render::pbr_pipeline::{self as p, BIT_KIT_WALL_DATUM as BIT};
    let on = "--kit-wall-datum";
    let off = "--no-kit-wall-datum";
    for (flags, enabled) in [(vec![], false), (vec![on], true), (vec![on, off], false), (vec![off, on], true)] {
        let (_, g) = play(&flags);
        let mut shot = vec!["--play-look"];
        shot.extend(flags);
        let mask = g.pbr_pipeline_mask.unwrap();
        assert_eq!(mask & !BIT, p::PLAY_DEFAULT_MASK);
        assert_eq!(p::with_mask(mask, p::kit_wall_datum), enabled);
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, Some(mask));
    }
}

#[test]
fn metahuman_trace_pose_keeps_the_play_and_shot_rollback_in_sync() {
    use eo_render::pbr_pipeline::{self as p, BIT_METAHUMAN_TRACE_POSE as POSE, PLAY_DEFAULT_MASK};
    let on = "--metahuman-trace-pose";
    let off = "--no-metahuman-trace-pose";
    assert_eq!(PLAY_DEFAULT_MASK & POSE, 0);
    for (args, wanted) in [(vec![], false), (vec![on], true), (vec![on, off], false), (vec![off, on], true)] {
        let (_, globals) = play(&args);
        let mut shot = vec!["--play-look"];
        shot.extend(args);
        let mask = globals.pbr_pipeline_mask.unwrap();
        assert_eq!(mask & !POSE, PLAY_DEFAULT_MASK);
        assert_eq!(p::with_mask(mask, p::metahuman_trace_pose), wanted);
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, Some(mask));
        shot.push("--bench");
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, Some(mask));
    }
}

#[test]
fn vt_split_feedback_is_independent_and_last_switch_wins() {
    use eo_render::pbr_pipeline::{BIT_VIRTUAL_TEXTURES as VT, BIT_VT_SPLIT_FEEDBACK as SPLIT, PLAY_DEFAULT_MASK};
    assert_eq!(PLAY_DEFAULT_MASK & (VT | SPLIT), 0);
    for (flags, extra) in [
        (vec![], 0),
        (vec!["--vt-split-feedback"], SPLIT),
        (vec!["--virtual-texturing", "--vt-split-feedback"], VT | SPLIT),
        (vec!["--virtual-texturing", "--vt-split-feedback", "--no-vt-split-feedback"], VT),
        (vec!["--no-vt-split-feedback", "--vt-split-feedback", "--no-virtual-texturing"], SPLIT),
    ] {
        let (_, g) = play(&flags);
        let mut shot = vec!["--play-look"];
        shot.extend(flags);
        assert_eq!(g.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK | extra));
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, g.pbr_pipeline_mask);
        shot.push("--bench");
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, g.pbr_pipeline_mask);
    }
}

#[test]
fn virtual_texturing_requires_an_explicit_launch_and_respects_rollback() {
    use eo_render::pbr_pipeline::{BIT_VIRTUAL_TEXTURES, BIT_REBUILD_VT, BIT_VT_CITY, PLAY_DEFAULT_MASK};
    assert_eq!(PLAY_DEFAULT_MASK & BIT_VT_CITY, 0);
    for (flags, extra) in [
        (vec![], 0),
        (vec!["--virtual-texturing"], BIT_VIRTUAL_TEXTURES),
        (vec!["--virtual-texturing", "--virtual-texturing-city"], BIT_VIRTUAL_TEXTURES | BIT_VT_CITY),
        (vec!["--virtual-texturing", "--virtual-texturing-city", "--no-virtual-texturing-city"], BIT_VIRTUAL_TEXTURES),
        (vec!["--virtual-texturing-city", "--no-virtual-texturing"], BIT_VT_CITY),
        (vec!["--virtual-texturing", "--no-virtual-texturing-cache"], BIT_VIRTUAL_TEXTURES | BIT_REBUILD_VT),
        (vec!["--virtual-texturing", "--no-virtual-texturing"], 0),
    ] {
        let (_, g) = play(&flags);
        let mut shot = vec!["--play-look"];
        shot.extend(flags);
        assert_eq!(g.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK | extra));
        assert_eq!(main_parse(&shot).play_globals.unwrap().pbr_pipeline_mask, g.pbr_pipeline_mask);
    }
}

fn play(flags: &[&str]) -> (Args, PlayGlobals) {
    let (a, _, g) = parse_full(&raw(&[&["--play"], flags].concat())).unwrap();
    (a, g)
}

#[test]
fn high_market_controls_parse_in_bench_and_play() {
    use eo_render::pbr_pipeline::BIT_VIRTUAL_TEXTURES;
    let shared = "--play-look --quality high --width 1920 --height 1080 --no-dynamic-res --render-scale 1 \
        --photoreal-trees --fig-assembly --nanite-pages --nanite-lod --fig-trace --fig-visible-normals \
        --rt-scene-match --foliage-velocity --lumen --lumen-radiance-cache --material-parallax --weather marine \
        --weather-fx --taa --time-of-day 13.5 --crowd --human-generator --human-body --metahuman-actor \
        --strand-hair --strand-depth-order --people-eye-chart --people-inset-shadows --cc0-res 4096 \
        --no-texture-stream --no-rt-shadows --no-dof --no-hdr";
    for (vt, vsm) in [(true, true), (false, true), (true, false), (false, false)] {
        let mut flags: Vec<_> = shared.split_whitespace().collect();
        flags.push(if vt { "--virtual-texturing" } else { "--no-virtual-texturing" });
        flags.push(if vsm { "--virtual-shadow-maps" } else { "--no-virtual-shadow-maps" });
        let (player, globals) = play(&[&flags[..], &["--planet", "--spawn", "2080.21,-1716.04,-1.723"]].concat());
        flags.extend(["--bench", "--pace", "none", "--segments", "pose-market"]);
        let bench = main_parse(&flags);
        assert!(bench.bench);
        for (args, g) in [(&player, &globals), (&bench, bench.play_globals.as_ref().unwrap())] {
            assert_eq!((args.width, args.height, args.msaa), (1920, 1080, 1));
            assert_eq!(args.quality.name(), "high");
            assert!(!args.hdr && !args.look.sky.dof && args.look.sky.drs_target_fps == 0.0);
            assert_eq!(args.look.sky.render_scale, 1.0);
            assert_eq!(args.look.virtual_shadow_maps, vsm);
            assert_eq!(g.pbr_pipeline_mask.unwrap() & BIT_VIRTUAL_TEXTURES != 0, vt);
            assert!(args.metahuman_actor.is_some());
        }
    }
}

#[test]
fn ordinary_play_stays_sharp_and_deliberate_focus_is_opt_in() {
    for (flags, expected) in [
        (&[][..], false),
        (&["--quality", "high"][..], false),
        (&["--dof"][..], true),
        (&["--portrait-dof"][..], true),
        (&["--portrait-dof", "--no-dof"][..], false),
        (&["--dof", "--no-dof"][..], false),
    ] {
        let shot = crate::parse_args_from(&raw(&[&["--play-look"][..], flags].concat())).unwrap();
        assert_eq!(play(flags).0.look.sky.dof, expected, "{flags:?}");
        assert_eq!(shot.look.sky.dof, expected, "{flags:?}");
    }
    // The walking-camera focus switch is read by the play parser, not the
    // separate scene-card/capture parser.
    assert!(play(&["--player-focus"]).0.look.sky.dof);
    assert!(!play(&["--player-focus", "--no-dof"]).0.look.sky.dof);
    assert!(play_look_default_table().iter().any(|(on, _, default)| on == "--dof" && !default));
}

#[test]
fn tree_collection_and_street_pack_are_independent() {
    for (flags, expected) in [
        (&[][..], (false, false)),
        (&["--street-tree-pack"][..], (true, false)),
        (&["--tree-collection"][..], (false, true)),
        (&["--street-tree-pack","--tree-collection","--no-street-tree-pack"][..], (false,true)),
        (&["--street-tree-pack","--tree-collection","--no-tree-collection"][..], (true,false)),
    ] {
        let capture = crate::parse_args_from(&raw(&[&["--play-look"][..], flags].concat())).unwrap();
        for a in [play(flags).0, capture] {
            assert_eq!((a.props2.street_tree_pack, a.props2.tree_collection), expected);
            assert!(!a.props2.tree_nursery);
            assert!(a.props2.photoreal_trees && a.props2.natural_leaves);
        }
    }
}

#[test]
fn tree_nursery_is_explicit_and_reversible() {
    for (flags, expected) in [
        (&[][..], false),
        (&["--tree-nursery"][..], true),
        (&["--tree-nursery", "--no-tree-nursery"][..], false),
    ] {
        assert_eq!(play(flags).0.props2.tree_nursery, expected);
        let capture = crate::parse_args_from(&raw(&[&["--play-look"][..], flags].concat())).unwrap();
        assert_eq!(capture.props2.tree_nursery, expected);
    }
}

#[test]
fn play_map_survives_saved_tiers_and_explicit_overrides() {
    for tier in ["low", "medium", "high", "hyper"] {
        let mut saved = eo_ui::settings::Settings::default();
        saved.apply_feature_preset(tier);
        saved.features.street_trees = Some(false);
        saved.features.beaver_house = Some("off".into());
        saved.features.landmark_access = Some(false);
        saved.world.structures = "off".into();
        for line in [raw(&["--play"]), raw(&["--play", "--quality", tier])] {
            let (mut a, _, g) = parse_full(&line).unwrap();
            crate::ui::apply_play_settings(&saved, &line, &mut a);
            assert!(a.park_layer_flags().iter().all(|(_, on)| *on), "{tier}");
            assert!(a.look.clump_sward && a.props2.inventory_trees && a.props2.tree_keep);
            assert!(a.boat_interiors && a.gas_station && a.supermarket && a.house_furniture && a.landmark_access);
            assert!(a.structures.is_some_and(|s| s.tunnels));
            assert!(a.look.interior_volumes && a.look.station_patina && a.look.station_gi);
            for flag in [g.ferry_architecture, g.ferry_interior, g.corridor_plaza_arch,
                         g.landmark_trim, g.grove_trees, g.garage_structures, g.garage_lights,
                         g.subway, g.tree_crowns, g.bridge_detail, g.enterable_houses, g.lot_surface, g.lot_cars] {
                assert_eq!(flag, Some(true), "{tier}");
            }
        }
    }
    let (a, g) = play(&["--no-gas-station", "--no-landmark-trim", "--no-grove-trees",
        "--no-garage-structures", "--no-garage-lights", "--no-ferry-interior", "--no-bridge-detail"]);
    assert!(!a.gas_station);
    for flag in [g.landmark_trim, g.grove_trees, g.garage_structures, g.garage_lights,
                 g.ferry_interior, g.bridge_detail] {
        assert_eq!(flag, Some(false));
    }
}

#[test]
fn ground_transport_matches_play_and_capture_and_respects_overrides() {
    use eo_ui::light_switches::SKY_TRANSPORT;
    let on = "--ground-transport";
    let off = "--no-ground-transport";
    let state = |a: Args| (a.look.lighting, a.light.effective().has(SKY_TRANSPORT));
    for flags in [&[on][..], &[on, "--no-ground-bounce"], &["--no-ambient-volume", on], &[on, off]] {
        assert_eq!(state(play(flags).0), state(main_parse(&[&["--play-look"][..], flags].concat())));
    }
    for (tier, level) in [("medium", 1), ("high", 1), ("hyper", 2)] {
        let (l, sky) = state(main_parse(&[on, "--quality", tier]));
        assert!(l.ground_bounce_on() && sky);
        assert_eq!(l.ambient_volume, level);
        assert_eq!(state(main_parse(&[on, off, "--quality", tier])), state(main_parse(&["--quality", tier])));
    }
    assert!(!state(play(&["--no-sky-transport", on]).0).1);
    assert!(!state(play(&[on, "--no-ground-bounce"]).0).0.ground_bounce_on());
    assert_eq!(state(main_parse(&["--no-ambient-volume", on])).0.ambient_volume, 0);
}

#[test]
fn daylight_shoulder_is_opt_in_and_independent_of_shade_exposure() {
    use eo_render::{cine_post::CAM_BIT_DAYLIGHT_SHOULDER as BIT, look::ShaderFeatures};
    let (on, off) = ("--daylight-shoulder", "--no-daylight-shoulder");
    let features = |a: &Args| ShaderFeatures::of(&a.look, false, false, false);
    for shade in ["--shade-exposure", "--no-shade-exposure"] {
        let base = play(&[shade]).0;
        assert_eq!(base.look.sky.cam_bits & BIT, 0);
        for flags in [&[shade, on][..], &[shade, off, on]] {
            let a = play(flags).0;
            let b = main_parse(&[&["--play-look"], flags].concat());
            for parsed in [a, b] {
                assert_eq!(parsed.look.sky.cam_bits, base.look.sky.cam_bits | BIT);
                assert!(features(&parsed).daylight_shoulder_active());
            }
        }
        // An explicit camera request also enables chroma and anamorphic lens options.
        let explicit = play(&[shade, "--cine-camera"]).0.look.sky.cam_bits;
        assert_eq!(play(&[on, shade, "--cine-camera"]).0.look.sky.cam_bits, explicit | BIT);
        let capture = main_parse(&["--play-look", shade, "--cine-camera"]);
        assert_eq!(main_parse(&["--play-look", on, shade, "--cine-camera"]).look.sky.cam_bits, capture.look.sky.cam_bits | BIT);
        let restored = play(&[shade, on, off]).0;
        assert_eq!(restored.look.sky.cam_bits, base.look.sky.cam_bits);
        let post = |a: &Args| eo_render::look::with_shader_features(features(a), eo_render::cine_post::shader_source);
        assert_eq!(post(&base), post(&restored));
    }
    for disable in ["--no-cine-camera", "--no-hyper-tonemap", "--no-photo-meter", "--scene-tonemap"] {
        assert!(!features(&play(&[on, disable]).0).daylight_shoulder_active());
    }
}

#[test]
fn shade_exposure_matches_play_and_capture_and_is_reversible() {
    let opt = eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE;
    let (on, off) = ("--shade-exposure", "--no-shade-exposure");
    let bits = |a: Args| a.look.sky.cam_bits;
    let base = bits(play(&[]).0);
    assert_eq!(base & opt, 0);
    assert_eq!(bits(play(&[on]).0), base | opt);
    assert_eq!(bits(main_parse(&["--play-look", on])), base | opt);
    assert_eq!(bits(main_parse(&["--play-look", on, off])), base);
    assert_eq!(bits(play(&[on, off]).0), base);
    assert_eq!(bits(play(&[off, on]).0), base | opt);
    assert_eq!(bits(main_parse(&["--cine-camera"])) & opt, 0);
    assert_eq!(bits(main_parse(&[on, "--cine-camera"])) & opt, opt);
    assert_eq!(bits(play(&[on, "--no-cine-camera"]).0), 0);
}

fn main_parse(flags: &[&str]) -> Args {
    crate::parse_args_from(&raw(flags)).unwrap()
}

#[test]
fn scene_tonemap_matches_play_captures_and_respects_the_camera_switches() {
    let active = |a: &Args| eo_render::look::ShaderFeatures::of(&a.look, false, false, false).scene_tonemap;
    for (flags, enabled) in [
        (&[][..], false),
        (&["--scene-tonemap"], true),
        (&["--scene-tonemap", "--no-scene-tonemap"], false),
        (&["--no-scene-tonemap", "--scene-tonemap"], true),
        (&["--scene-tonemap", "--no-cine-camera"], false),
        (&["--scene-tonemap", "--no-hyper-tonemap"], false),
        (&["--scene-tonemap", "--no-anamorphic"], true),
    ] {
        let (a, globals) = play(flags);
        let capture = main_parse(&[&["--play-look"], flags].concat());
        assert_same_frame(&a, &globals, &capture, &format!("{flags:?}"));
        assert_eq!(active(&a), enabled, "{flags:?}");
    }
    let (a, globals) = play(&["--natural-grade", "--scene-tonemap", "--no-scene-tonemap"]);
    let baseline = main_parse(&["--play-look", "--natural-grade"]);
    assert_same_frame(&a, &globals, &baseline, "restore the requested grade");
    assert!(!active(&main_parse(&["--quality", "medium", "--scene-tonemap"])));
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--scene-tonemap", "--no-scene-tonemap"])).is_ok());
}

#[test]
fn natural_grade_is_an_opt_in_for_the_play_camera_and_matched_captures() {
    use eo_render::look::ShaderFeatures;
    let active = |a: &Args| ShaderFeatures::of(&a.look, false, false, false).natural_grade;
    let original = play(&[]).0.look;
    for (flags, enabled) in [
        (&[][..], false),
        (&["--natural-grade"], true),
        (&["--natural-grade", "--no-natural-grade"], false),
        (&["--no-natural-grade", "--natural-grade"], true),
        (&["--natural-grade", "--no-cine-camera"], false),
        (&["--natural-grade", "--no-hyper-tonemap"], false),
        (&["--natural-grade", "--no-anamorphic"], true),
    ] {
        let (a, globals) = play(flags);
        let capture = main_parse(&[&["--play-look"], flags].concat());
        assert_same_frame(&a, &globals, &capture, &format!("{flags:?}"));
        assert_eq!(active(&a), enabled, "{flags:?}");
        if flags.last() == Some(&"--no-natural-grade") || flags == ["--natural-grade"] {
            let mut restored = a.look;
            restored.natural_grade = false;
            assert_eq!(format!("{restored:?}"), format!("{original:?}"));
        }
    }
    assert!(!active(&main_parse(&["--quality", "medium", "--natural-grade"])));
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--natural-grade", "--no-natural-grade"])).is_ok());
}

#[test]
fn anamorphic_matches_between_play_and_captures_and_leaves_camera_flags_alone() {
    let default = play(&[]).0.look;
    let active = |a: &Args| eo_render::look::ShaderFeatures::of(&a.look, false, false, false).anamorphic;
    for (flags, enabled) in [
        (&[][..], true),
        (&["--no-anamorphic"], false),
        (&["--anamorphic"], true),
        (&["--anamorphic", "--no-anamorphic"], false),
        (&["--no-anamorphic", "--anamorphic"], true),
    ] {
        let (p, g) = play(flags);
        let m = main_parse(&[&["--play-look"], flags].concat());
        assert_same_frame(&p, &g, &m, &format!("{flags:?}"));
        assert_eq!(p.look.anamorphic, enabled);
        assert_eq!(active(&p), enabled);
        assert!(p.look.sky.cine_camera);
        assert_eq!(p.look.sky.cam_bits, default.sky.cam_bits);
    }
    for flags in [["--no-cine-camera", "--anamorphic"], ["--anamorphic", "--no-cine-camera"]] {
        let (p, g) = play(&flags);
        let m = main_parse(&[&["--play-look"][..], &flags].concat());
        assert_same_frame(&p, &g, &m, &format!("{flags:?}"));
        assert!(!p.look.sky.cine_camera && !active(&p));
    }
}

#[test]
fn cinematic_reflections_match_between_play_and_captures_independently_of_the_lens() {
    for (flags, reflections, lens) in [
        (&[][..], false, true),
        (&["--cinematic-reflections"], true, true),
        (&["--no-anamorphic"], false, false),
        (&["--no-cinematic-reflections", "--cinematic-reflections", "--anamorphic"], true, true),
        (&["--cinematic-reflections", "--anamorphic", "--no-cinematic-reflections"], false, true),
        (&["--anamorphic", "--cinematic-reflections", "--no-anamorphic"], true, false),
    ] {
        let (p, g) = play(flags);
        let m = main_parse(&[&["--play-look"], flags].concat());
        assert_same_frame(&p, &g, &m, &format!("{flags:?}"));
        assert_eq!((p.look.cinematic_reflections, p.look.anamorphic), (reflections, lens));
    }
}

#[test]
fn beach_life_matches_between_play_and_captures() {
    for flags in [&[][..], &["--water-life"], &["--beach-life"], &["--beach-life", "--no-beach-life"], &["--no-beach-life", "--beach-life"]] {
        let expected = flags.last() == Some(&"--beach-life");
        assert_eq!(play(flags).0.beach_life, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).beach_life, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

#[test]
fn water_life_matches_between_play_and_captures() {
    for flags in [&[][..], &["--water-life"], &["--water-life", "--no-water-life"], &["--no-water-life", "--water-life"]] {
        let expected = flags.last() == Some(&"--water-life");
        assert_eq!(play(flags).0.water_life, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).water_life, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

#[test]
fn water_profiles_match_between_play_and_captures() {
    for flags in [&[][..], &["--water-profiles"], &["--water-profiles", "--no-water-profiles"]] {
        let expected = flags.last() == Some(&"--water-profiles");
        assert_eq!(play(flags).0.look.water_profiles, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).look.water_profiles, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

#[test]
fn clear_water_matches_between_play_and_captures() {
    for flags in [&[][..], &["--clear-water"], &["--clear-water", "--no-clear-water"]] {
        let expected = flags.last() == Some(&"--clear-water");
        assert_eq!(play(flags).0.look.clear_water, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).look.clear_water, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

#[test]
fn water_waves_match_between_play_and_captures() {
    for flags in [&[][..], &["--water-waves"], &["--water-waves", "--no-water-waves"]] {
        let expected = flags.last() == Some(&"--water-waves");
        assert_eq!(play(flags).0.look.water_waves, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).look.water_waves, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

#[test]
fn wave_optics_match_between_play_and_captures() {
    for flags in [&[][..], &["--wave-optics"], &["--wave-optics", "--no-wave-optics"]] {
        let expected = flags.last() == Some(&"--wave-optics");
        assert_eq!(play(flags).0.look.wave_optics, expected);
        assert_eq!(main_parse(&[&["--play-look"], flags].concat()).look.wave_optics, expected);
        crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], flags].concat())).unwrap();
    }
}

/// Every part of `Args` that decides the frame (the manifest's `look_digest`),
/// with the look, the props and the globals spelled out for a readable failure.
fn assert_same_frame(p: &Args, g: &PlayGlobals, m: &Args, case: &str) {
    assert_eq!(format!("{:?}", p.look), format!("{:?}", m.look), "{case}: look");
    assert_eq!(format!("{:?}", p.props2), format!("{:?}", m.props2), "{case}: props2");
    assert_eq!(p.play_globals.as_ref(), Some(g), "{case}: --play keeps its globals in Args");
    assert_eq!(m.play_globals.as_ref(), Some(g), "{case}: globals");
    assert_eq!(
        crate::bench::shots::look_digest(p),
        crate::bench::shots::look_digest(m),
        "{case}: every drawn switch (Args minus the run's size, output, timing and hour)"
    );
}

#[test]
fn play_look_in_shots_equals_interactive_play() {
    for extra in [
        &[][..],
        &["--no-foliage-light"][..],
        &["--no-crowd", "--no-cine-camera"][..],
        &["--no-yard-detail", "--no-tree-species", "--no-camera-print"][..],
        &["--no-lawn-pattern", "--no-mown-grass", "--no-drip-grime"][..],
        &["--no-lawn-tone", "--no-lawn-keep"][..],
        &["--quality", "hyper"][..],
    ] {
        let (p, g) = play(extra);
        let m = main_parse(&[&["--play-look"], extra].concat());
        assert_same_frame(&p, &g, &m, &format!("{extra:?}"));
        // a shots run's own switches do not change the frame
        let shots = main_parse(&[&["--shots", "cards.json", "--out", "caps", "--width", "1280", "--height", "720", "--play-look"], extra].concat());
        assert_same_frame(&p, &g, &shots, &format!("--shots {extra:?}"));
    }
}

#[test]
fn play_look_keeps_each_kill_switch() {
    let (on, _) = play(&[]);
    assert!(on.look.screen_gi && on.look.sky.cine_camera && on.look.nature != 0, "the play look has the features to switch off");
    let off = main_parse(&["--play-look", "--no-screen-gi", "--no-cine-camera", "--no-foliage-light"]);
    assert!(!off.look.screen_gi && !off.look.sky.cine_camera);
    assert_eq!(off.look.nature & eo_render::look::NATURE_FOLIAGE, 0);
    assert_eq!(off.look.nature | eo_render::look::NATURE_FOLIAGE, on.look.nature, "only the switched-off bit changes");
}

/// The play look draws the hue-preserving curve and the stills camera's day key
/// (the photo-library round's measured look, the owner's default since 2026-11-29),
/// each with its kill switch; outside the play look they stay opt-in.
#[test]
fn play_look_draws_hue_and_photo_meter() {
    let hue = eo_render::cine_post::CAM_BIT_HUE;
    let meter = eo_render::cine_post::CAM_BIT_METER;
    let bits = |a: &Args| a.look.sky.cam_bits;
    assert_eq!(bits(&play(&[]).0) & (hue | meter), hue | meter, "on in --play");
    assert_eq!(bits(&main_parse(&["--play-look"])) & (hue | meter), hue | meter, "on in --play-look shots");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-camera-hue"])) & (hue | meter), meter, "--no-camera-hue");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-photo-meter"])) & (hue | meter), hue, "--no-photo-meter");
    assert_eq!(bits(&play(&["--no-camera-hue", "--no-photo-meter"]).0) & (hue | meter), 0, "both off");
    // only their bits move
    assert_eq!(bits(&main_parse(&["--play-look", "--no-camera-hue", "--no-photo-meter"])), bits(&play(&[]).0) & !(hue | meter));
    // outside the play look, opt-in as before
    assert_eq!(bits(&main_parse(&[])) & (hue | meter), 0);
    // (`--camera-chroma`) opt-in, kept by the play look, the last wins
    for opt in [eo_render::cine_post::CAM_BIT_CHROMA] {
        let (on, off) = ("--camera-chroma", "--no-camera-chroma");
        assert_eq!(bits(&play(&[]).0) & opt, 0, "{on} off by default");
        assert_ne!(bits(&main_parse(&["--play-look", on])) & opt, 0, "{on}");
        assert_ne!(bits(&play(&[on]).0) & opt, 0, "--play {on}");
        assert_eq!(bits(&main_parse(&["--play-look", on, off])) & opt, 0, "the last wins");
        assert_eq!(bits(&main_parse(&["--play-look", on])) & !opt, bits(&play(&[]).0), "{on} moves only its bit");
    }
}

/// The play look balances on the light the surfaces send (`--wb-luma-weight`), with
/// its kill switch; outside the play look it stays opt-in.
#[test]
fn play_look_weighs_the_white_balance_by_luminance() {
    let luma = eo_render::cine_post::CAM_BIT_WB_LUMA;
    let bits = |a: &Args| a.look.sky.cam_bits;
    assert_ne!(bits(&play(&[]).0) & luma, 0, "on in --play");
    assert_ne!(bits(&main_parse(&["--play-look"])) & luma, 0, "on in --play-look shots");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-wb-luma-weight"])) & luma, 0, "--no-wb-luma-weight");
    assert_eq!(bits(&play(&["--no-wb-luma-weight"]).0) & luma, 0, "--play --no-wb-luma-weight");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-wb-luma-weight"])), bits(&play(&[]).0) & !luma, "only its bit moves");
    assert_eq!(bits(&main_parse(&[])) & luma, 0, "opt-in outside the play look");
    assert_ne!(bits(&main_parse(&["--wb-luma-weight"])) & luma, 0, "--wb-luma-weight alone");
}

/// The play look meters a half-shaded street by its sunlit surfaces (`--sunlit-meter`),
/// with its kill switch; outside the play look it stays opt-in.
#[test]
fn play_look_holds_the_meter_to_the_sunlit_surfaces() {
    let sun = eo_render::cine_post::CAM_BIT_SUNLIT;
    let bits = |a: &Args| a.look.sky.cam_bits;
    assert_ne!(bits(&play(&[]).0) & sun, 0, "on in --play");
    assert_ne!(bits(&main_parse(&["--play-look"])) & sun, 0, "on in --play-look shots");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-sunlit-meter"])) & sun, 0, "--no-sunlit-meter");
    assert_eq!(bits(&play(&["--no-sunlit-meter"]).0) & sun, 0, "--play --no-sunlit-meter");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-sunlit-meter"])), bits(&play(&[]).0) & !sun, "only its bit moves");
    assert_eq!(bits(&main_parse(&[])) & sun, 0, "opt-in outside the play look");
    assert_ne!(bits(&main_parse(&["--sunlit-meter"])) & sun, 0, "--sunlit-meter alone");
}

#[test]
fn play_look_applies_to_play_bench() {
    let (p, g) = play(&[]);
    let (b, _, bg) = parse_full(&raw(&["--play", "--bench", "--play-look"])).unwrap();
    assert_same_frame(&p, &g, &b, "--play --bench --play-look");
    assert_eq!(bg, g);
    // without it the walk/drive bench is timed as before: no play look
    let (plain, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert!(plain.play_globals.is_none());
    assert!(!plain.look.screen_gi && plain.look.nature == 0, "--play --bench alone keeps its old defaults");
}

#[test]
fn shots_without_play_look_unchanged() {
    let shots = main_parse(&["--shots", "cards.json", "--out", "caps"]);
    let none = main_parse(&[]);
    assert!(shots.play_globals.is_none());
    assert_eq!(format!("{:?}", shots.look), format!("{:?}", none.look), "no play look unless asked");
    assert_eq!(crate::bench::shots::look_digest(&shots), crate::bench::shots::look_digest(&none));
    // the play look's switches main.rs has no arm for stay unknown without it
    assert!(
        play_look_switches().iter().any(|n| crate::parse_args_from(&raw(&[n])).is_err()),
        "some play-look switch is accepted only with --play-look"
    );
}

#[test]
fn every_play_look_switch_parses_with_play_look() {
    let names = play_look_switches();
    assert!(names.len() > 100, "the defaults read {} switches", names.len());
    for name in names {
        assert!(crate::parse_args_from(&raw(&["--play-look", name])).is_ok(), "main.rs refuses {name} with --play-look");
        assert!(parse_full(&raw(&["--play", name])).is_ok(), "--play refuses {name}");
    }
}

/// The vegetation switches (`--species-lod`, `--species-table`, `--allometry-fix`,
/// `--young-trees`) as `(species_lod, species_table, allometry_fix, young_trees)`.
fn vegetation(a: &Args, g: &PlayGlobals) -> (Option<bool>, bool, bool, bool) {
    (g.species_lod, a.props2.species_table, a.props2.allometry_fix, a.props2.young_trees)
}

/// The street trees' species forms and size corrections are on in the play look, in
/// `--play` and `--play-look` alike, and stay off without it.
#[test]
fn play_look_turns_the_vegetation_switches_on() {
    let (p, g) = play(&[]);
    assert_eq!(vegetation(&p, &g), (Some(true), true, true, true), "--play");
    assert!(p.props2.tree_sizes, "the size corrections are read with --tree-sizes");
    let m = main_parse(&["--play-look"]);
    assert_eq!(vegetation(&m, m.play_globals.as_ref().unwrap()), (Some(true), true, true, true), "--play-look");
    // without the play look: off, and no species-lod global to apply
    let plain = main_parse(&[]);
    assert!(plain.play_globals.is_none());
    assert!(!plain.props2.species_table && !plain.props2.allometry_fix && !plain.props2.young_trees);
    let (b, _, bg) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert_eq!(vegetation(&b, &bg), (None, false, false, false), "--play --bench alone keeps its old defaults");
}

/// Each vegetation `--no-` switch clears its own field and nothing else, in both entries.
#[test]
fn play_look_vegetation_kill_switches_clear_only_their_own() {
    let cases: [(&str, (Option<bool>, bool, bool, bool)); 4] = [
        ("--no-species-lod", (Some(false), true, true, true)),
        ("--no-species-table", (Some(true), false, true, true)),
        ("--no-allometry-fix", (Some(true), true, false, true)),
        ("--no-young-trees", (Some(true), true, true, false)),
    ];
    let (on, on_g) = play(&[]);
    for (flag, want) in cases {
        let (p, g) = play(&[flag]);
        assert_eq!(vegetation(&p, &g), want, "--play {flag}");
        let m = main_parse(&["--play-look", flag]);
        let mg = m.play_globals.clone().unwrap();
        assert_eq!(vegetation(&m, &mg), want, "--play-look {flag}");
        assert_same_frame(&p, &g, &m, flag);
        // everything else in the frame is the play look's
        let mut back = p.props2;
        back.species_table = on.props2.species_table;
        back.allometry_fix = on.props2.allometry_fix;
        back.young_trees = on.props2.young_trees;
        assert_eq!(format!("{back:?}"), format!("{:?}", on.props2), "--play {flag}: props2 otherwise unchanged");
        assert_eq!(PlayGlobals { species_lod: on_g.species_lod, ..g }, on_g, "--play {flag}: globals otherwise unchanged");
        assert_eq!(format!("{:?}", p.look), format!("{:?}", on.look), "--play {flag}: look unchanged");
    }
    // the last of a pair wins
    let (p, g) = play(&["--no-species-table", "--species-table", "--species-lod", "--no-species-lod"]);
    assert_eq!(vegetation(&p, &g), (Some(false), true, true, true));
    // the --tree-* switches leave them alone
    let (p, g) = play(&["--no-tree-sizes", "--no-tree-species"]);
    assert_eq!(vegetation(&p, &g), (Some(true), true, true, true));
}

/// `--arbor` and `--leaf-pbr` are the play look's (on in `--play` and in a `--play-look` shot,
/// off in every other run unless given); each `--no-` form turns its feature off there, the last
/// form on the line wins, and the frame's digest follows them.
#[test]
fn play_look_turns_the_arbor_switches_on() {
    let (p, g) = play(&[]);
    assert!(p.props2.arbor && p.props2.leaf_pbr, "--play draws the arbor trees and the leaf pipeline");
    let m = main_parse(&["--play-look"]);
    assert!(m.props2.arbor && m.props2.leaf_pbr, "a --play-look shot too");
    assert_same_frame(&p, &g, &m, "the play look");
    let plain = main_parse(&[]);
    assert!(!plain.props2.arbor && !plain.props2.leaf_pbr, "off outside the play look");
    let off = main_parse(&["--play-look", "--no-arbor", "--no-leaf-pbr"]);
    assert!(!off.props2.arbor && !off.props2.leaf_pbr, "the kill switches");
    assert!(!main_parse(&["--play-look", "--no-leaf-pbr"]).props2.leaf_pbr && main_parse(&["--play-look", "--no-leaf-pbr"]).props2.arbor, "one without the other");
    assert!(main_parse(&["--play-look", "--no-arbor", "--arbor"]).props2.arbor, "the last wins");
    // (`--arbor-fit`) opt-in: off in the play look until captures and a blind review, on in
    // both when asked, and its `--no-` form wins when last
    assert!(!p.props2.arbor_fit && !m.props2.arbor_fit, "--arbor-fit is not in the play look");
    let (fp, fg) = play(&["--arbor-fit"]);
    let fm = main_parse(&["--play-look", "--arbor-fit"]);
    assert!(fp.props2.arbor_fit && fm.props2.arbor_fit, "--play --arbor-fit and --play-look --arbor-fit");
    assert_same_frame(&fp, &fg, &fm, "the play look with --arbor-fit");
    assert!(!main_parse(&["--play-look", "--arbor-fit", "--no-arbor-fit"]).props2.arbor_fit && !play(&["--arbor-fit", "--no-arbor-fit"]).0.props2.arbor_fit, "--no-arbor-fit");
    let (q, h) = play(&["--no-arbor", "--no-leaf-pbr"]);
    assert_same_frame(&q, &h, &off, "--play --no-arbor --no-leaf-pbr");
    let digest = crate::bench::shots::look_digest;
    assert_ne!(digest(&m), digest(&off), "the digest follows them");
    // everything else in the play look stays as it was
    let mut back = off.clone();
    back.props2.arbor = true;
    back.props2.leaf_pbr = true;
    assert_eq!(digest(&back), digest(&m));
}

/// The sky track's switches (`--fair-cumulus`, `--haze-medium`, `--sky-ground-light`, `--deck-sun`,
/// `--ground-light`, `--cloud-fringe`): on in the play look, each `--no-` turns its own feature
/// off and nothing else, and off outside the play look unless asked.
#[test]
fn play_look_draws_the_sky_tracks_features() {
    let (on, _) = play(&[]);
    assert!(
        on.look.sky.fair_cumulus
            && on.look.sky.haze_medium
            && on.look.sky.sky_ground_light
            && on.look.sky.deck_sun
            && on.look.sky.ground_light
            && on.look.sky.cloud_fringe
            && on.look.photo_tonemap
            && on.look.hyper_tonemap,
        "the play look draws them"
    );
    let m = main_parse(&["--play-look"]);
    assert!(
        m.look.sky.fair_cumulus
            && m.look.sky.haze_medium
            && m.look.sky.sky_ground_light
            && m.look.sky.deck_sun
            && m.look.sky.ground_light
            && m.look.sky.cloud_fringe
            && m.look.photo_tonemap
            && m.look.hyper_tonemap
    );
    for (flag, get) in [
        ("--no-fair-cumulus", (|a: &Args| a.look.sky.fair_cumulus) as fn(&Args) -> bool),
        ("--no-haze-medium", |a: &Args| a.look.sky.haze_medium),
        ("--no-sky-ground-light", |a: &Args| a.look.sky.sky_ground_light),
        ("--no-deck-sun", |a: &Args| a.look.sky.deck_sun),
        ("--no-ground-light", |a: &Args| a.look.sky.ground_light),
        ("--no-cloud-fringe", |a: &Args| a.look.sky.cloud_fringe),
        ("--no-photo-tonemap", |a: &Args| a.look.photo_tonemap),
        ("--no-hyper-tonemap", |a: &Args| a.look.hyper_tonemap),
    ] {
        let off = main_parse(&["--play-look", flag]);
        assert!(!get(&off), "{flag}");
        let (p_off, _) = play(&[flag]);
        assert!(!get(&p_off), "--play {flag}");
        // only its own field moves
        let mut back = off.look.clone();
        back.sky.fair_cumulus = true;
        back.sky.haze_medium = true;
        back.sky.sky_ground_light = true;
        back.sky.deck_sun = true;
        back.sky.ground_light = true;
        back.sky.cloud_fringe = true;
        back.photo_tonemap = true;
        back.hyper_tonemap = true;
        assert_eq!(format!("{back:?}"), format!("{:?}", m.look), "{flag} changes only its feature");
    }
    let plain = main_parse(&["--shots", "cards.json", "--out", "caps"]);
    assert!(
        !plain.look.sky.fair_cumulus
            && !plain.look.sky.haze_medium
            && !plain.look.sky.sky_ground_light
            && !plain.look.sky.deck_sun
            && !plain.look.sky.ground_light
            && !plain.look.sky.cloud_fringe
            && !plain.look.photo_tonemap
            && !plain.look.hyper_tonemap,
        "off without the play look"
    );
    let asked = main_parse(&[
        "--shots",
        "cards.json",
        "--out",
        "caps",
        "--fair-cumulus",
        "--haze-medium",
        "--sky-ground-light",
        "--deck-sun",
        "--ground-light",
        "--cloud-fringe",
        "--photo-tonemap",
        "--hyper-tonemap",
    ]);
    assert!(
        asked.look.sky.fair_cumulus
            && asked.look.sky.haze_medium
            && asked.look.sky.sky_ground_light
            && asked.look.sky.deck_sun
            && asked.look.sky.ground_light
            && asked.look.sky.cloud_fringe
            && asked.look.photo_tonemap
            && asked.look.hyper_tonemap,
        "asked for without the play look"
    );
    // Stage 4-5 lawn & foliage switches: on in play look, each `--no-` disables its own, off on plain medium
    let (_, g_on) = play(&[]);
    assert_eq!(g_on.lawn_mix, Some(true));
    assert_eq!(g_on.lawn_kinds, Some(true));
    assert_eq!(g_on.lawn_photoreal, Some(true));
    assert_eq!(g_on.foliage_photoreal, Some(true));
    let (_, g_no_mix) = play(&["--no-lawn-mix"]);
    assert_eq!(g_no_mix.lawn_mix, Some(false));
    assert_eq!(g_no_mix.lawn_kinds, Some(true));
    let (_, g_no_kinds) = play(&["--no-lawn-kinds"]);
    assert_eq!(g_no_kinds.lawn_mix, Some(true));
    assert_eq!(g_no_kinds.lawn_kinds, Some(false));
    let (_, g_no_lawn_pr) = play(&["--no-lawn-photoreal"]);
    assert_eq!(g_no_lawn_pr.lawn_photoreal, Some(false));
    assert_eq!(g_no_lawn_pr.foliage_photoreal, Some(true));
    let (_, g_no_foliage_pr) = play(&["--no-foliage-photoreal"]);
    assert_eq!(g_no_foliage_pr.lawn_photoreal, Some(true));
    assert_eq!(g_no_foliage_pr.foliage_photoreal, Some(false));
    assert_eq!(g_on.corridor_grass, Some(true));
    let (_, g_no_cg) = play(&["--no-corridor-grass"]);
    assert_eq!(g_no_cg.corridor_grass, Some(false));
    let (_, g_re_cg) = play(&["--no-corridor-grass", "--corridor-grass"]);
    assert_eq!(g_re_cg.corridor_grass, Some(true));
    assert_eq!(g_on.vlog_street_assets, Some(true));
    let (_, g_no_vlog) = play(&["--no-vlog-street-assets"]);
    assert_eq!(g_no_vlog.vlog_street_assets, Some(false));
    let (_, g_re_vlog) = play(&["--no-vlog-street-assets", "--vlog-street-assets"]);
    assert_eq!(g_re_vlog.vlog_street_assets, Some(true));
    assert_eq!(g_on.street_props_4k, Some(true));
    let (_, g_no_p4k) = play(&["--no-street-props-4k"]);
    assert_eq!(g_no_p4k.street_props_4k, Some(false));
    let (_, g_re_p4k) = play(&["--no-street-props-4k", "--street-props-4k"]);
    assert_eq!(g_re_p4k.street_props_4k, Some(true));
    assert_eq!(g_on.frontage_paths, Some(true));
    let (_, g_no_fp) = play(&["--no-frontage-paths"]);
    assert_eq!(g_no_fp.frontage_paths, Some(false));
    let (_, g_re_fp) = play(&["--no-frontage-paths", "--frontage-paths"]);
    assert_eq!(g_re_fp.frontage_paths, Some(true));
    assert_eq!(g_on.real_switchbacks, Some(true));
    let (_, g_no_rsb) = play(&["--no-real-switchbacks"]);
    assert_eq!(g_no_rsb.real_switchbacks, Some(false));
    let (_, g_re_rsb) = play(&["--no-real-switchbacks", "--real-switchbacks"]);
    assert_eq!(g_re_rsb.real_switchbacks, Some(true));
    assert!(on.look.clump_sward && m.look.clump_sward && !plain.look.clump_sward);
    assert!(!play(&["--no-clump-sward"]).0.look.clump_sward);
    assert!(!main_parse(&["--play-look", "--no-clump-sward"]).look.clump_sward);
    assert!(play(&["--no-clump-sward", "--clump-sward"]).0.look.clump_sward);
    assert!(plain.play_globals.is_none());
}

/// The ground plants (eo-props `ground_plants`) are on in the play look, every part, as
/// the owner asked (2026-11-29: default in the game); each `--no-<part>` turns its part off
/// and `--no-ground-plants` all of them, in `--play`, `--shots --play-look` and
/// `--play --bench --play-look` alike. Without the play look they stay off unless asked for, and
/// `--connect` takes them as the line gives them.
#[test]
fn the_play_look_plants_the_ground_and_keeps_each_kill_switch() {
    use eo_props::ground_plants::{ALL, BASIN, CRACK, IVY, KERB};
    assert!(play(&[]).0.props2.native_street_grass);
    assert!(main_parse(&["--play-look"]).props2.native_street_grass);
    assert!(!main_parse(&["--play-look", "--no-native-street-grass"]).props2.native_street_grass);
    assert!(play(&["--no-native-street-grass", "--native-street-grass"]).0.props2.native_street_grass);
    let all = ALL;
    for (line, want) in [
        (&[][..], all),
        (&["--no-basin-plants"][..], all & !BASIN),
        (&["--no-kerb-plantings", "--no-wall-ivy"][..], all & !(KERB | IVY)),
        (&["--no-crack-weeds"][..], all & !CRACK),
        (&["--no-ground-plants"][..], 0),
        (&["--no-basin-plants", "--basin-plants"][..], all),
    ] {
        assert_eq!(play(line).0.props2.ground_plants, want, "--play {line:?}");
        assert_eq!(play(&[&["--bench", "--play-look"], line].concat()).0.props2.ground_plants, want, "--play --bench --play-look {line:?}");
        assert_eq!(main_parse(&[&["--play-look"], line].concat()).props2.ground_plants, want, "--play-look {line:?}");
        let shots = main_parse(&[&["--shots", "cards.json", "--out", "caps", "--play-look"], line].concat());
        assert_eq!(shots.props2.ground_plants, want, "--shots --play-look {line:?}");
    }
    // without the play look: off, unless the line asks.
    assert_eq!(play(&["--bench"]).0.props2.ground_plants, 0, "--play --bench keeps its old defaults");
    assert_eq!(main_parse(&["--shots", "cards.json", "--out", "caps"]).props2.ground_plants, 0);
    assert_eq!(main_parse(&["--shots", "cards.json", "--out", "caps", "--kerb-plantings"]).props2.ground_plants, KERB);
    assert_eq!(main_parse(&["--ground-plants", "--no-crack-weeds"]).props2.ground_plants, all & !CRACK);
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--wall-ivy"])).is_ok(), "--connect accepts them");
    // the switches are the play look's (main accepts them with --play-look).
    for f in ["--basin-plants", "--no-basin-plants", "--no-ground-plants", "--no-wall-ivy"] {
        assert!(play_look_switches().iter().any(|s| s == f), "{f}");
    }
}

#[test]
fn emerald_luxe_selects_the_studio_body_without_replacing_the_default_sedan() {
    let (args, opts, _) = parse_full(&raw(&["--play", "--vehicle", "emerald-luxe"])).unwrap();
    assert!(args.studio_cars);
    assert_eq!(opts.vehicle.spec().config.model.body(), "sedanLuxe");
    let (old, opts, _) = parse_full(&raw(&["--play", "--vehicle", "sedanLuxe", "--no-studio-cars"])).unwrap();
    assert!(!old.studio_cars);
    assert_eq!(opts.vehicle.model.body(), "sedanLuxe");
    assert_eq!(parse_full(&raw(&["--play"])).unwrap().1.vehicle.model.body(), "sedan");
}

#[test]
fn metro_sport_selects_the_studio_body_and_leaves_the_standard_hatchback_available() {
    let (args, opts, _) = parse_full(&raw(&["--play", "--vehicle", "metro-sport"])).unwrap();
    assert!(args.studio_cars);
    assert_eq!(opts.vehicle.spec().config.model.body(), "compactHatchSport");
    let (old, opts, _) = parse_full(&raw(&["--play", "--vehicle", "compactHatchSport", "--no-studio-cars"])).unwrap();
    assert!(!old.studio_cars);
    assert_eq!(opts.vehicle.model.body(), "compactHatchSport");
    let (_, hatch, _) = parse_full(&raw(&["--play", "--vehicle", "hatchback"])).unwrap();
    assert_eq!(hatch.vehicle.model.body(), "compactHatch");
}

#[test]
fn studio_cars_follow_play_and_can_revert_to_the_previous_fleet() {
    assert!(!main_parse(&["--quality", "medium"]).studio_cars);
    assert!(main_parse(&["--studio-cars"]).studio_cars);
    for tier in ["low", "medium", "high", "hyper"] {
        assert!(play(&["--quality", tier]).0.studio_cars);
        assert!(main_parse(&["--play-look", "--quality", tier]).studio_cars);
    }
    let old = play(&["--no-studio-cars"]).0;
    assert!(old.fleet_v4 && !old.studio_cars);
    assert!(!main_parse(&["--play-look", "--no-fleet-v4"]).studio_cars);
    assert!(!main_parse(&["--play-look", "--no-studio-cars"]).studio_cars);
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--studio-cars"])).is_ok());
}

/// `--fleet-v4` (the fleet-v4 car bodies) is a play-look default since the gated merge
/// of 2026-11-30: on in `--play` and `--play-look` (every tier), off in plain runs and
/// plain `--quality` tiers until a line asks; `--no-fleet-v4` wins when it comes last,
/// and `--connect` takes both.
#[test]
fn fleet_v4_is_on_in_the_play_look_and_off_in_plain_runs() {
    for tier in ["low", "medium", "high", "hyper"] {
        assert!(!main_parse(&["--quality", tier]).fleet_v4, "--quality {tier}");
        assert!(main_parse(&["--play-look", "--quality", tier]).fleet_v4, "--play-look --quality {tier}");
        assert!(play(&["--quality", tier]).0.fleet_v4, "--play --quality {tier}");
    }
    assert!(!main_parse(&[]).fleet_v4);
    assert!(main_parse(&["--play-look"]).fleet_v4);
    assert!(main_parse(&["--shots", "cards.json", "--out", "caps", "--play-look"]).fleet_v4);
    assert!(!main_parse(&["--shots", "cards.json", "--out", "caps"]).fleet_v4);
    assert!(play(&[]).0.fleet_v4);
    assert!(play(&["--bench", "--play-look"]).0.fleet_v4);
    assert!(!play(&["--no-fleet-v4"]).0.fleet_v4);
    assert!(!main_parse(&["--play-look", "--no-fleet-v4"]).fleet_v4);
    assert!(play_look_switches().iter().any(|s| s == "--fleet-v4"), "a play-look default");
    for (line, want) in [(&["--fleet-v4"][..], true), (&["--fleet-v4", "--no-fleet-v4"][..], false), (&["--no-fleet-v4", "--fleet-v4"][..], true)] {
        assert_eq!(main_parse(line).fleet_v4, want, "{line:?}");
        assert_eq!(main_parse(&[&["--play-look", "--quality", "hyper"], line].concat()).fleet_v4, want, "--play-look --quality hyper {line:?}");
        assert_eq!(play(line).0.fleet_v4, want, "--play {line:?}");
        assert!(crate::net::parse_connect_for_test(&raw(&[&["--connect", "local"], line].concat())).is_ok(), "--connect {line:?}");
    }
}

/// `--fleet-v5` (the next road cars) is on in the play look at every tier since 2026-12-25, off
/// in plain runs; it follows the studio cars and `--no-fleet-v5` wins when it comes last.
#[test]
fn fleet_v5_is_on_in_the_play_look_and_off_in_plain_runs() {
    for tier in ["low", "medium", "high", "hyper"] {
        assert!(!main_parse(&["--quality", tier]).fleet_v5, "--quality {tier}");
        assert!(main_parse(&["--play-look", "--quality", tier]).fleet_v5, "--play-look --quality {tier}");
        assert!(play(&["--quality", tier]).0.fleet_v5, "--play --quality {tier}");
    }
    assert!(!main_parse(&[]).fleet_v5);
    assert!(play(&[]).0.fleet_v5);
    assert!(!play(&["--no-fleet-v5"]).0.fleet_v5);
    assert!(play(&["--no-fleet-v5"]).0.studio_cars);
    assert!(!play(&["--no-studio-cars"]).0.fleet_v5);
    assert!(play(&["--no-studio-cars", "--fleet-v5"]).0.fleet_v5);
    assert!(!main_parse(&["--play-look", "--no-fleet-v5"]).fleet_v5);
    assert!(main_parse(&["--fleet-v5"]).fleet_v5);
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--fleet-v5"])).is_ok());
}

/// The CC0 set A switches (eo-render cc0.rs `SET_A_*`; eo-landmarks `rocks::scan`'s
/// `--rock-variety`) are read from the line alone (models.rs and eo-landmarks), not from `Args`:
/// no tier turns one on, and the play look turns on only `SET_A_PLAY_LOOK`'s (the leaf litter and
/// the asphalt cracks, since the gated merge of 2026-11-30); every parser takes each as the line
/// gives it, `--connect` too, and none changes `Args`.
#[test]
fn cc0_set_a_switches_are_read_from_the_line() {
    use eo_render::cc0::{SET_A_ASPHALT_CRACKS, SET_A_FLAGS, SET_A_LEAF_LITTER, SET_A_PLAY_LOOK, set_a_from_args};
    let digest = crate::bench::shots::look_digest;
    for f in SET_A_FLAGS {
        assert!(!play_look_switches().iter().any(|s| s == f), "{f} is not a play-look default");
        assert_eq!(digest(&main_parse(&[f])), digest(&main_parse(&[])), "{f}");
        assert_eq!(digest(&main_parse(&["--play-look", "--quality", "hyper", f])), digest(&main_parse(&["--play-look", "--quality", "hyper"])), "--play-look {f}");
        main_parse(&["--shots", "cards.json", "--out", "caps", "--play-look", f]);
        play(&[f]);
        play(&["--bench", "--play-look", f]);
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", f])).is_ok(), "--connect {f}");
    }
    // plain runs and the tiers keep main's frame; the play look draws `SET_A_PLAY_LOOK`'s (the
    // gated merge of 2026-11-30: the leaf litter and the asphalt cracks), each `--no-` form wins.
    for line in [&[][..], &["--quality", "hyper"][..], &["--street-pbr", "--street-survey"][..], &["--shots", "cards.json", "--out", "caps"][..]] {
        assert_eq!(set_a_from_args(&raw(line)), 0, "{line:?}");
    }
    for line in [&["--play"][..], &["--play-look"][..], &["--play-look", "--quality", "low"][..], &["--bench", "--play-look"][..]] {
        assert_eq!(set_a_from_args(&raw(line)), SET_A_PLAY_LOOK, "{line:?}");
    }
    assert_eq!(set_a_from_args(&raw(&["--play-look", "--no-leaf-litter"])), SET_A_ASPHALT_CRACKS);
    assert_eq!(set_a_from_args(&raw(&["--play", "--no-leaf-litter", "--no-asphalt-cracks"])), 0);
    assert_eq!(set_a_from_args(&raw(&["--play-look", "--roof-bitumen", "--no-asphalt-cracks", "--no-roof-bitumen"])), SET_A_LEAF_LITTER);
}

/// (the merge gate's ports) `--shop-patrons` stays off in every default: a plain run,
/// `--play`, `--play-look` and every `--quality` tier; the line turns it on, and the last of
/// it and its `--no-` form wins, in `--play`, `--play-look` shots and `--connect` alike.
#[test]
fn the_shop_patrons_are_opt_in_everywhere() {
    for tier in [&[][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        assert!(!main_parse(tier).look.shop_patrons, "{tier:?}");
        assert!(!main_parse(&[&["--play-look"], tier].concat()).look.shop_patrons, "--play-look {tier:?}");
        assert!(!play(tier).0.look.shop_patrons, "--play {tier:?}");
        assert!(!play(&[&["--bench", "--play-look"], tier].concat()).0.look.shop_patrons, "--play --bench --play-look {tier:?}");
    }
    let on = main_parse(&["--shots", "cards.json", "--out", "caps", "--play-look", "--shop-patrons"]);
    assert!(on.look.shop_patrons && on.look.sky.shop_light > 0, "--play-look --shop-patrons: on, with the play look's shop light");
    let f = eo_render::look::ShaderFeatures::of(&on.look, false, false, false);
    assert!(f.shop_patrons, "compiled in with its switch and the shop light");
    assert!(!eo_render::look::ShaderFeatures::of(&main_parse(&["--play-look"]).look, false, false, false).shop_patrons, "compiled out in the play look");
    assert!(!eo_render::look::ShaderFeatures::of(&main_parse(&["--shop-patrons"]).look, false, false, false).shop_patrons, "no shop rooms without the shop light: nothing compiled in");
    assert!(play(&["--shop-patrons"]).0.look.shop_patrons);
    assert!(!play(&["--shop-patrons", "--no-shop-patrons"]).0.look.shop_patrons, "the last wins");
    assert!(main_parse(&["--no-shop-patrons", "--shop-patrons"]).look.shop_patrons, "the last wins");
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--shop-patrons", "--no-shop-patrons"])).is_ok(), "--connect accepts both forms");
}

/// (the merge gate's ports) `--grade-retune` stays off in every default: a plain run,
/// `--play`, `--play-look` and every `--quality` tier; the line turns it on (compiled in only
/// under the cinematic look), and the last of it and its `--no-` form wins, in `--play`,
/// `--play-look` shots and `--connect` alike.
#[test]
fn the_grade_retune_is_opt_in_everywhere() {
    let compiled = |a: &Args| eo_render::look::ShaderFeatures::of(&a.look, false, false, false).grade_retune;
    for tier in [&[][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        assert!(!main_parse(tier).look.grade_retune, "{tier:?}");
        assert!(!main_parse(&[&["--play-look"], tier].concat()).look.grade_retune, "--play-look {tier:?}");
        assert!(!play(tier).0.look.grade_retune, "--play {tier:?}");
        assert!(!play(&[&["--bench", "--play-look"], tier].concat()).0.look.grade_retune, "--play --bench --play-look {tier:?}");
        assert!(!compiled(&main_parse(&[&["--play-look"], tier].concat())), "compiled out in the play look {tier:?}");
    }
    let on = main_parse(&["--shots", "cards.json", "--out", "caps", "--play-look", "--grade-retune"]);
    assert!(on.look.grade_retune && on.look.look.is_cinematic() && compiled(&on), "--play-look --grade-retune: on, compiled in");
    assert!(!compiled(&main_parse(&["--grade-retune"])), "no cinematic look, no grade to retune: nothing compiled in");
    assert!(compiled(&main_parse(&["--look", "cinematic", "--grade-retune"])));
    assert!(play(&["--grade-retune"]).0.look.grade_retune);
    assert!(!play(&["--grade-retune", "--no-grade-retune"]).0.look.grade_retune, "the last wins");
    assert!(main_parse(&["--no-grade-retune", "--grade-retune"]).look.grade_retune, "the last wins");
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--grade-retune", "--no-grade-retune"])).is_ok(), "--connect accepts both forms");
}

/// (`--people-gait`) Realistic player & NPC locomotion is on with `--play` and
/// `--play-look` (under `--crowd`), off with `--no-people-gait` or `--no-crowd`,
/// and off by default in plain runs and `--play --bench` without `--play-look`.
#[test]
fn people_gait_switch_toggles_cleanly() {
    let (_, g_play) = play(&[]);
    assert_eq!(g_play.people_gait, Some(true), "on in --play");
    let m_look = main_parse(&["--play-look"]);
    assert_eq!(m_look.play_globals.as_ref().unwrap().people_gait, Some(true), "on in --play-look");
    let (_, g_off) = play(&["--no-people-gait"]);
    assert_eq!(g_off.people_gait, Some(false), "--no-people-gait clears only people_gait");
    assert_eq!(g_off.people_motion, Some(true), "other crowd switches stay on");
    let m_off = main_parse(&["--play-look", "--no-people-gait"]);
    assert_eq!(m_off.play_globals.as_ref().unwrap().people_gait, Some(false), "--play-look --no-people-gait");
    let (_, g_nocrowd) = play(&["--no-crowd"]);
    assert_eq!(g_nocrowd.people_gait, Some(false), "--no-crowd turns people_gait off");
    let (_, g_override) = play(&["--no-crowd", "--people-gait"]);
    assert_eq!(g_override.people_gait, Some(true), "explicit --people-gait wins after --no-crowd");
    let plain = main_parse(&[]);
    assert!(plain.play_globals.is_none(), "plain run keeps default medium without play globals");
    let (_, _, bg) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert_eq!(bg.people_gait, None, "--play --bench alone keeps its old defaults");
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--people-gait", "--no-people-gait"])).is_ok(), "--connect accepts both forms");
}

/// The play look takes half the shade's sky-blue cast off (`--shade-balance`), with its kill
/// switch; outside the play look it stays opt-in.
#[test]
fn play_look_balances_the_shade() {
    let sb = eo_render::cine_post::CAM_BIT_SHADE_BAL;
    let bits = |a: &Args| a.look.sky.cam_bits;
    assert_ne!(bits(&play(&[]).0) & sb, 0, "on in --play");
    assert_ne!(bits(&main_parse(&["--play-look"])) & sb, 0, "on in --play-look shots");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-shade-balance"])) & sb, 0, "--no-shade-balance");
    assert_eq!(bits(&main_parse(&["--play-look", "--no-shade-balance"])), bits(&play(&[]).0) & !sb, "only its bit moves");
    assert_eq!(bits(&main_parse(&[])) & sb, 0, "opt-in outside the play look");
}

/// `--glass-rt` and `--hybrid-rooms` are ON by default in `--play` and `--play-look`
/// (with `--no-glass-rt`, `--no-hybrid-rooms` and `--no-rt-reflect` kill switches), while
/// plain runs and `--quality` tiers keep them OFF. `--rt-shadows` left the play look on
/// 2026-12-03 (PR #49's straight-edged sunlit blocks in the leaf shadows on the road): it
/// is opt-in everywhere, and `--rt-shadows` still turns it on in the play look.
#[test]
fn play_look_enables_rt_and_hybrid_rooms_with_kill_switches() {
    let (p, g) = play(&[]);
    assert!(p.look.glass_rt && p.look.lighting.rt_reflect && p.look.unified_reflect && p.look.window_sunlight, "--play enables --glass-rt");
    assert!(!p.look.rt_shadows, "--play leaves --rt-shadows off");
    assert!(p.look.hybrid_rooms, "--play enables --hybrid-rooms");
    assert!(p.look.rt_refine && p.look.lighting.rt_gi, "--play turns --rt-refine and --realtime-gi (--rt-gi) on");
    assert!(!play(&["--no-realtime-gi"]).0.look.lighting.rt_gi, "--no-realtime-gi turns --rt-gi off");

    let m = main_parse(&["--play-look"]);
    assert_same_frame(&p, &g, &m, "--play-look RT and hybrid rooms");

    let off = main_parse(&["--play-look", "--no-glass-rt", "--no-rt-shadows", "--no-hybrid-rooms"]);
    assert!(!off.look.glass_rt && !off.look.lighting.rt_reflect && !off.look.unified_reflect && !off.look.window_sunlight);
    assert!(!off.look.rt_shadows && !off.look.hybrid_rooms);
    let (p_off, g_off) = play(&["--no-glass-rt", "--no-rt-shadows", "--no-hybrid-rooms"]);
    assert_same_frame(&p_off, &g_off, &off, "--play all RT/hybrid off");

    // Individual kill switches work cleanly without turning off the others.
    let no_glass = play(&["--no-glass-rt"]).0;
    assert!(!no_glass.look.glass_rt && !no_glass.look.lighting.rt_reflect && !no_glass.look.unified_reflect);
    assert!(!no_glass.look.rt_shadows && no_glass.look.hybrid_rooms && no_glass.look.window_sunlight);

    // `--rt-shadows` opts in, in --play and --play-look alike, and changes nothing else.
    let shadows = play(&["--rt-shadows"]);
    assert!(shadows.0.look.glass_rt && shadows.0.look.rt_shadows && shadows.0.look.hybrid_rooms);
    let shadows_m = main_parse(&["--play-look", "--rt-shadows"]);
    assert_same_frame(&shadows.0, &shadows.1, &shadows_m, "--play-look --rt-shadows");
    assert!(!play(&["--rt-shadows", "--no-rt-shadows"]).0.look.rt_shadows);
    let mut back = shadows.0.clone();
    back.look.rt_shadows = false;
    assert_same_frame(&back, &shadows.1, &m, "--rt-shadows moves only its own switch");

    let no_hybrid = play(&["--no-hybrid-rooms"]).0;
    assert!(no_hybrid.look.glass_rt && !no_hybrid.look.rt_shadows && !no_hybrid.look.hybrid_rooms && no_hybrid.look.window_sunlight);

    // Plain runs and quality tiers keep all three opt-in.
    for tier in [&[][..], &["--quality", "low"][..], &["--quality", "medium"][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        let a = main_parse(tier);
        assert!(!a.look.glass_rt && !a.look.rt_shadows && !a.look.hybrid_rooms, "{tier:?} stays opt-in");
    }
    let (b, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert!(!b.look.glass_rt && !b.look.rt_shadows && !b.look.hybrid_rooms, "--play --bench without --play-look stays off");
}

/// Real-Time GI (`--realtime-gi`) is ON by default in interactive `--play` and `--play-look`,
/// while plain runs (`medium`), `--quality` tiers, `--bench`, `--play --bench` (without
/// `--play-look`), and `--connect` stay 100% unchanged. Every kill switch overrides cleanly.
#[test]
fn play_look_enables_realtime_gi_by_default_with_kill_switches() {
    let (p, g) = play(&[]);
    assert!(
        p.look.lighting.rt_gi
            && p.look.radiance_cache
            && p.look.hybrid_reflect
            && p.look.underwater_gi_atten
            && p.look.rt_local_lights
            && p.look.rail_lighting,
        "--play enables full --realtime-gi bundle"
    );
    let m = main_parse(&["--play-look"]);
    assert!(
        m.look.lighting.rt_gi
            && m.look.radiance_cache
            && m.look.hybrid_reflect
            && m.look.underwater_gi_atten
            && m.look.rt_local_lights
            && m.look.rail_lighting,
        "--play-look enables full --realtime-gi bundle"
    );
    assert_same_frame(&p, &g, &m, "--play vs --play-look with default --realtime-gi");

    // `--no-realtime-gi` cleanly restores the previous `--play-look` without RTGI/DDGI.
    let (p_off, g_off) = play(&["--no-realtime-gi"]);
    let m_off = main_parse(&["--play-look", "--no-realtime-gi"]);
    assert_same_frame(&p_off, &g_off, &m_off, "--no-realtime-gi restores old play-look");
    assert!(
        !p_off.look.lighting.rt_gi
            && !p_off.look.radiance_cache
            && !p_off.look.hybrid_reflect
            && !p_off.look.underwater_gi_atten
            && !p_off.look.rail_lighting,
        "--play --no-realtime-gi disables the realtime-gi bundle"
    );
    assert!(p_off.look.screen_gi && p_off.look.glass_rt && p_off.look.rt_refine, "rest of play-look stays intact");

    // Individual sub-switch kill switches override cleanly on `--play` and `--play-look`.
    let no_ugi = play(&["--no-unified-gi"]).0;
    assert!(no_ugi.look.lighting.rt_gi && !no_ugi.look.radiance_cache && !no_ugi.look.hybrid_reflect && !no_ugi.look.underwater_gi_atten && !no_ugi.look.rail_lighting);
    let no_rtgi = play(&["--no-rt-gi"]).0;
    assert!(!no_rtgi.look.lighting.rt_gi && no_rtgi.look.radiance_cache && no_rtgi.look.hybrid_reflect);
    let no_rc = play(&["--no-radiance-cache"]).0;
    assert!(no_rc.look.lighting.rt_gi && !no_rc.look.radiance_cache && !no_rc.look.underwater_gi_atten && no_rc.look.hybrid_reflect);
    let no_hr = play(&["--no-hybrid-reflect"]).0;
    assert!(no_hr.look.lighting.rt_gi && no_hr.look.radiance_cache && !no_hr.look.hybrid_reflect);
    let no_uw = play(&["--no-underwater-gi-atten"]).0;
    assert!(no_uw.look.lighting.rt_gi && no_uw.look.radiance_cache && !no_uw.look.underwater_gi_atten);
    let no_ll = play(&["--no-rt-local-lights"]).0;
    assert!(no_ll.look.lighting.rt_gi && !no_ll.look.rt_local_lights);
    let no_rail = play(&["--no-rail-lighting"]).0;
    assert!(no_rail.look.lighting.rt_gi && !no_rail.look.rail_lighting);
    // Process-level RT switches parse cleanly on `--play` and `--play-look` and honor `--no-*`.
    for flag in [
        "--no-rt-dynamic-lights",
        "--no-rt-canopy",
        "--no-rt-underground",
        "--no-rt-emissive-bounce",
        "--no-rt-screen-trace",
    ] {
        assert!(parse_full(&raw(&["--play", flag])).is_ok(), "--play {flag}");
        assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look {flag}");
    }
    assert_eq!(eo_render::rt_scene::rt_canopy_last_given(&raw(&["--play", "--no-rt-canopy"])), Some(false));
    assert_eq!(eo_render::rt_scene::rt_underground_last_given(&raw(&["--play", "--no-rt-underground"])), Some(false));
    assert_eq!(eo_render::rt_scene::rt_emissive_bounce_last_given(&raw(&["--play", "--no-rt-emissive-bounce"])), Some(false));
    assert!(!eo_render::rt_dynamic_lights::resolve_rt_dynamic_lights(&["--play", "--no-rt-dynamic-lights"], true, true));
    assert!(!eo_render::rt_gi::resolve_rt_screen_trace(&["--play", "--no-rt-screen-trace"], true));

    // Plain `eo-app` (`medium`), `--quality` tiers, `--bench`, `--play --bench`, and `--connect` stay 100% unchanged.
    for line in [
        &[][..],
        &["--quality", "low"],
        &["--quality", "medium"],
        &["--quality", "high"],
        &["--quality", "hyper"],
        &["--bench"],
    ] {
        let a = main_parse(line);
        assert!(
            !a.look.lighting.rt_gi
                && !a.look.radiance_cache
                && !a.look.hybrid_reflect
                && !a.look.underwater_gi_atten
                && !a.look.rail_lighting,
            "non-play-look line must stay unchanged: {line:?}"
        );
    }
    let (pb, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert!(
        !pb.look.lighting.rt_gi && !pb.look.radiance_cache && !pb.look.hybrid_reflect && !pb.look.underwater_gi_atten && !pb.look.rail_lighting,
        "--play --bench without --play-look stays unchanged"
    );
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local"])).is_ok());
    // Reset global rt_canopy / rt_underground after `--play-look` parses above.
    let _ = main_parse(&[]);
}

/// Near-field hero people (`--npc-hero`) is ON by default in interactive `--play` and
/// `--play-look`, while plain runs (`medium`), `--quality` tiers, `--bench`, `--play --bench`
/// (without `--play-look`), `--ui`, and `--connect` stay 100% unchanged. Both `--no-npc-hero`
/// and every granular `--no-people-*` / `--no-hero-probe` kill switch override cleanly.
#[test]
fn play_look_enables_npc_hero_by_default_with_kill_switches() {
    use crate::quality::{
        NPC_EYES, NPC_FUR, NPC_HAIR_HQ, NPC_HD_HEAD, NPC_HERO_CAST, NPC_HERO_MASK, NPC_HERO_PROBE,
        NPC_LIVE_POSE, NPC_MORPHS, NPC_PORTRAIT_DOF, NPC_SSS, NPC_WRINKLES, NpcLifeOptions,
    };
    let (p, g) = play(&[]);
    assert_eq!(p.npc.mask(), NPC_HERO_MASK, "--play enables full --npc-hero bundle");
    assert!(p.player_dna.is_none() && !p.npc.portrait_dof && !p.npc.any_sim());
    let m = main_parse(&["--play-look"]);
    assert_eq!(m.npc.mask(), NPC_HERO_MASK, "--play-look enables full --npc-hero bundle");
    assert_same_frame(&p, &g, &m, "--play vs --play-look with default --npc-hero");

    // `--no-npc-hero` cleanly restores the previous `--play-look` without hero passes.
    let (p_off, g_off) = play(&["--no-npc-hero"]);
    let m_off = main_parse(&["--play-look", "--no-npc-hero"]);
    assert_same_frame(&p_off, &g_off, &m_off, "--no-npc-hero restores pre-hero play-look");
    assert_eq!(p_off.npc, NpcLifeOptions::OFF);
    assert_eq!(m_off.npc, NpcLifeOptions::OFF);
    assert!(p_off.look.lighting.rt_gi && p_off.look.glass_rt, "rest of play-look stays intact");

    // Every granular kill switch disables only its own bit on both `--play` and `--play-look`,
    // and the positive switch turns it back on.
    for (on, off, bit) in [
        ("--people-live-pose", "--no-people-live-pose", NPC_LIVE_POSE),
        ("--people-hd-head", "--no-people-hd-head", NPC_HD_HEAD),
        ("--people-morphs", "--no-people-morphs", NPC_MORPHS),
        ("--people-sss", "--no-people-sss", NPC_SSS),
        ("--people-eyes", "--no-people-eyes", NPC_EYES),
        ("--people-hair-hq", "--no-people-hair-hq", NPC_HAIR_HQ),
        ("--people-hero-cast", "--no-people-hero-cast", NPC_HERO_CAST),
        ("--people-wrinkles", "--no-people-wrinkles", NPC_WRINKLES),
        ("--people-fur", "--no-people-fur", NPC_FUR),
        ("--hero-probe", "--no-hero-probe", NPC_HERO_PROBE),
    ] {
        let (po, go) = play(&[off]);
        let mo = main_parse(&["--play-look", off]);
        assert_eq!(po.npc.mask(), NPC_HERO_MASK & !bit, "--play {off}");
        assert_eq!(mo.npc.mask(), NPC_HERO_MASK & !bit, "--play-look {off}");
        assert_same_frame(&po, &go, &mo, off);
        assert_eq!(play(&[off, on]).0.npc.mask(), NPC_HERO_MASK, "last word wins for {on}");
        assert_eq!(main_parse(&["--play-look", off, on]).npc.mask(), NPC_HERO_MASK, "last word wins for --play-look {on}");
    }

    // `--portrait-dof` stays opt-in alongside `--play`'s hero.
    assert_eq!(play(&["--portrait-dof"]).0.npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF);
    assert_eq!(main_parse(&["--play-look", "--portrait-dof"]).npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF);

    // Stored play settings (including a saved lighting tier) do not wipe `--play`'s hero default.
    let mut a_set = play(&[]).0;
    let mut saved = eo_ui::settings::Settings::default();
    saved.performance.lighting = "medium".to_string();
    crate::ui::apply_play_settings(&saved, &raw(&["--play"]), &mut a_set);
    assert_eq!(a_set.npc.mask(), NPC_HERO_MASK, "apply_play_settings preserves --npc-hero");

    // Plain `eo-app` (`medium`), `--quality` tiers, `--bench`, `--play --bench`, and `--connect` stay 100% unchanged.
    for line in [
        &[][..],
        &["--quality", "low"],
        &["--quality", "medium"],
        &["--quality", "high"],
        &["--quality", "hyper"],
        &["--bench"],
    ] {
        let a = main_parse(line);
        assert_eq!(a.npc, NpcLifeOptions::OFF, "non-play-look line must stay unchanged: {line:?}");
    }
    let (pb, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert_eq!(pb.npc, NpcLifeOptions::OFF, "--play --bench without --play-look stays unchanged");
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local"])).is_ok());
    let _ = main_parse(&[]);
}

/// (`--far-haze`, `--far-filter`) on in the play look (`--play`, and `--play-look` on any
/// line), off in a plain run and every `--quality` tier; each `--no-` form takes its own out
/// (compiled out: the far city as before), and the last of a switch and its `--no-` form wins.
#[test]
fn the_far_haze_and_filter_are_play_look_defaults_with_kill_switches() {
    let feats = |a: &Args| {
        let f = eo_render::look::ShaderFeatures::of(&a.look, false, false, false);
        (f.far_haze, f.far_filter)
    };
    for tier in [&[][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        assert_eq!(feats(&main_parse(tier)), (false, false), "{tier:?}");
        assert_eq!(feats(&main_parse(&[&["--play-look"], tier].concat())), (true, true), "--play-look {tier:?}");
        assert_eq!(feats(&play(tier).0), (true, true), "--play {tier:?}");
        assert_eq!(feats(&main_parse(&[&["--play-look", "--no-far-haze"], tier].concat())), (false, true), "{tier:?}");
        assert_eq!(feats(&main_parse(&[&["--play-look", "--no-far-filter"], tier].concat())), (true, false), "{tier:?}");
        assert_eq!(feats(&play(&[&["--no-far-haze", "--no-far-filter"], tier].concat()).0), (false, false), "--play {tier:?}");
    }
    for line in [&["--shots", "views.json", "--out", "caps"][..], &["--scene-cards", "--out", "caps"][..], &["--bench"][..]] {
        assert_eq!(feats(&main_parse(&[line, &["--play-look", "--no-far-haze", "--no-far-filter"]].concat())), (false, false), "{line:?}");
        assert_eq!(feats(&main_parse(&[line, &["--play-look", "--no-far-haze", "--far-haze"]].concat())), (true, true), "{line:?}: the last wins");
    }
    assert_eq!(feats(&main_parse(&["--far-haze", "--far-filter"])), (true, true), "asked for on a plain line");
    assert_eq!(feats(&main_parse(&["--far-haze", "--no-far-haze"])), (false, false), "the last wins");
}

/// (`--air-lens`) off in every default: a plain run, `--play`, `--play-look` and every
/// `--quality` tier; the line turns it on (compiled in only under the cinematic look) with
/// `--shots`, `--scene-cards`, `--bench` and `--play-look`, and the last of it and its `--no-`
/// form wins.
#[test]
fn the_air_lens_is_opt_in_everywhere() {
    let compiled = |a: &Args| eo_render::look::ShaderFeatures::of(&a.look, false, false, false).air_lens;
    for tier in [&[][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        assert!(!main_parse(tier).look.air_lens, "{tier:?}");
        assert!(!main_parse(&[&["--play-look"], tier].concat()).look.air_lens, "--play-look {tier:?}");
        assert!(!play(tier).0.look.air_lens, "--play {tier:?}");
        assert!(!play(&[&["--bench", "--play-look"], tier].concat()).0.look.air_lens, "--play --bench --play-look {tier:?}");
        assert!(!compiled(&main_parse(&[&["--play-look"], tier].concat())), "compiled out in the play look {tier:?}");
    }
    for line in [&["--shots", "views.json", "--out", "caps"][..], &["--scene-cards", "--out", "caps"][..], &["--bench"][..]] {
        let on = main_parse(&[line, &["--play-look", "--air-lens"]].concat());
        assert!(on.look.air_lens && on.look.look.is_cinematic() && compiled(&on), "{line:?} --play-look --air-lens: on, compiled in");
        assert!(!main_parse(&[line, &["--play-look", "--air-lens", "--no-air-lens"]].concat()).look.air_lens, "{line:?}: the last wins");
    }
    assert!(!compiled(&main_parse(&["--air-lens"])), "no cinematic look: nothing compiled in");
    assert!(compiled(&main_parse(&["--look", "cinematic", "--air-lens"])));
    assert!(play(&["--air-lens"]).0.look.air_lens && play(&["--bench", "--play-look", "--air-lens"]).0.look.air_lens);
    assert!(!play(&["--air-lens", "--no-air-lens"]).0.look.air_lens, "the last wins");
}

/// (`--canopy-light`, eo-render canopy.rs) The trees' crowns over the ground stay off in every
/// default: a plain run, `--play`, `--play-look` and every `--quality` tier, compiled out there;
/// the line turns them on (compiled in where the occlusion pass runs), the last of the switch
/// and its `--no-` form wins, and `--connect` takes both.
#[test]
fn the_canopy_light_is_opt_in_everywhere() {
    let compiled = |a: &Args| eo_render::look::ShaderFeatures::of(&a.look, false, false, false).canopy_light;
    for tier in [&[][..], &["--quality", "high"][..], &["--quality", "hyper"][..]] {
        assert!(!main_parse(tier).look.canopy_light, "{tier:?}");
        assert!(!main_parse(&[&["--play-look"], tier].concat()).look.canopy_light, "--play-look {tier:?}");
        assert!(!play(tier).0.look.canopy_light, "--play {tier:?}");
        assert!(!play(&[&["--bench", "--play-look"], tier].concat()).0.look.canopy_light, "--play --bench --play-look {tier:?}");
        assert!(!compiled(&main_parse(&[&["--play-look"], tier].concat())), "compiled out in the play look {tier:?}");
    }
    let on = main_parse(&["--shots", "cards.json", "--out", "caps", "--play-look", "--canopy-light"]);
    assert!(on.look.canopy_light && on.look.ao && compiled(&on), "--play-look --canopy-light: on, compiled in");
    let (a, b) = (main_parse(&["--play-look"]), on);
    assert_eq!((a.look.ao, a.look.screen_gi, a.look.sun_bounce), (b.look.ao, b.look.screen_gi, b.look.sun_bounce), "the occlusion pass's other parts as they were");
    assert!(play(&["--canopy-light"]).0.look.canopy_light);
    assert!(!play(&["--canopy-light", "--no-canopy-light"]).0.look.canopy_light, "the last wins");
    assert!(main_parse(&["--no-canopy-light", "--canopy-light"]).look.canopy_light, "the last wins");
    assert!(!main_parse(&["--canopy-light", "--no-canopy-light"]).look.canopy_light, "the last wins");
    assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--canopy-light", "--no-canopy-light"])).is_ok(), "--connect accepts both forms");
}

/// `--no-live-data` (eo-data `tables`, read by that crate: every data table from the binary's
/// built-in copy) parses with `--play`.
#[test]
fn the_live_data_kill_switch_parses_with_play() {
    assert!(parse_full(&raw(&["--play", eo_data::tables::NO_LIVE_DATA_SWITCH])).is_ok());
}

/// `--anamorphic-lens`, `--optics-pbr`, and `--aged-signs` remain opt-in in `--play`,
/// `--play-look`, and plain `medium` until visual-gate review (AGENTS.md), while every parser
/// cleanly toggles them on and off with their `--<flag>` / `--no-<flag>` pairs.
#[test]
fn anamorphic_optics_pbr_and_aged_signs_stay_opt_in_in_play_look_with_switches() {
    let anam = eo_render::cine_post::CAM_BIT_ANAMORPHIC;
    let (p_def, pg_def) = play(&[]);
    let m_def = main_parse(&["--play-look"]);
    assert_eq!(p_def.look.sky.cam_bits & anam, 0, "--anamorphic-lens stays opt-in in --play");
    assert_eq!(m_def.look.sky.cam_bits & anam, 0, "--anamorphic-lens stays opt-in in --play-look");
    assert_eq!(pg_def.optics_pbr, None, "--optics-pbr stays opt-in in --play");
    assert_eq!(m_def.play_globals.as_ref().unwrap().optics_pbr, None, "--optics-pbr stays opt-in in --play-look");
    assert_eq!(pg_def.aged_signs, None, "--aged-signs stays opt-in in --play");
    assert_eq!(m_def.play_globals.as_ref().unwrap().aged_signs, None, "--aged-signs stays opt-in in --play-look");

    let (p_on, pg_on) = play(&["--anamorphic-lens", "--optics-pbr", "--aged-signs"]);
    let m_on = main_parse(&["--play-look", "--anamorphic-lens", "--optics-pbr", "--aged-signs"]);
    assert_ne!(p_on.look.sky.cam_bits & anam, 0, "--play --anamorphic-lens enables CAM_BIT_ANAMORPHIC");
    assert_ne!(m_on.look.sky.cam_bits & anam, 0, "--play-look --anamorphic-lens enables CAM_BIT_ANAMORPHIC");
    assert_eq!(pg_on.optics_pbr, Some(true), "--play --optics-pbr sets PlayGlobals.optics_pbr");
    assert_eq!(pg_on.aged_signs, Some(true), "--play --aged-signs sets PlayGlobals.aged_signs");
    assert_eq!(m_def.look.sky.cam_bits | anam, m_on.look.sky.cam_bits, "only CAM_BIT_ANAMORPHIC moves");

    let (p_off, pg_off) = play(&["--anamorphic-lens", "--no-anamorphic-lens", "--optics-pbr", "--no-optics-pbr", "--aged-signs", "--no-aged-signs"]);
    let m_off = main_parse(&["--play-look", "--anamorphic-lens", "--no-anamorphic-lens", "--optics-pbr", "--no-optics-pbr", "--aged-signs", "--no-aged-signs"]);
    assert_eq!(p_off.look.sky.cam_bits & anam, 0);
    assert_eq!(m_off.look.sky.cam_bits & anam, 0);
    assert_eq!(pg_off.optics_pbr, Some(false));
    assert_eq!(pg_off.aged_signs, Some(false));

    // Plain `medium` keeps all three off (`0.000 ms` overhead).
    let plain = main_parse(&[]);
    assert_eq!(plain.look.sky.cam_bits & anam, 0, "plain medium leaves anamorphic off");
    assert!(plain.play_globals.is_none());
    assert!(!crate::aged_signs_in(&[]), "plain medium leaves aged signs off");
    assert_eq!(eo_render::optics_pbr::last_given::<&str>(&[]), None, "plain medium leaves optics-pbr off");

    // Online (`--connect`) and UI (`--ui`) parsers toggle CAM_BIT_ANAMORPHIC cleanly and accept all six forms.
    let net_on = crate::net::parse_args_for_test(&raw(&["--connect", "local", "--anamorphic-lens", "--optics-pbr", "--aged-signs"])).unwrap();
    assert_ne!(net_on.look.sky.cam_bits & anam, 0, "--connect --anamorphic-lens sets CAM_BIT_ANAMORPHIC");
    let net_off = crate::net::parse_args_for_test(&raw(&[
        "--connect",
        "local",
        "--anamorphic-lens",
        "--no-anamorphic-lens",
        "--optics-pbr",
        "--no-optics-pbr",
        "--aged-signs",
        "--no-aged-signs",
    ]))
    .unwrap();
    assert_eq!(net_off.look.sky.cam_bits & anam, 0, "--connect --no-anamorphic-lens clears CAM_BIT_ANAMORPHIC");
    let ui_on = crate::ui::parse_args(&raw(&["--ui", "--anamorphic-lens", "--optics-pbr", "--aged-signs"])).unwrap();
    assert_ne!(ui_on.look.sky.cam_bits & anam, 0, "--ui --anamorphic-lens sets CAM_BIT_ANAMORPHIC");
    let ui_off = crate::ui::parse_args(&raw(&["--ui", "--anamorphic-lens", "--no-anamorphic-lens", "--no-optics-pbr", "--no-aged-signs"])).unwrap();
    assert_eq!(ui_off.look.sky.cam_bits & anam, 0, "--ui --no-anamorphic-lens clears CAM_BIT_ANAMORPHIC");
}

/// (`--hero-locomotion`, `--npc-hero-gait`) Main character 6-layer continuous Vicon
/// locomotion and 8-archetype Vicon NPC walk/run gaits are wired on by default in
/// `--play` and `--play-look` (with `--npc-hero-gait` grouped under `--crowd`), keep
/// working `--no-*` kill switches, stay off in plain default `medium` and `--play --bench`
/// without `--play-look`, and parse cleanly in `--connect` and `--ui`.
#[test]
fn hero_locomotion_and_npc_hero_gait_wire_into_play_and_kill_switches() {
    let (p, g_play) = play(&[]);
    assert_eq!(g_play.hero_locomotion, Some(true), "hero_locomotion on in --play");
    assert_eq!(g_play.npc_hero_gait, Some(true), "npc_hero_gait on in --play");
    let m_look = main_parse(&["--play-look"]);
    assert_same_frame(&p, &g_play, &m_look, "--play-look hero/npc locomotion");
    assert_eq!(m_look.play_globals.as_ref().unwrap().hero_locomotion, Some(true), "hero_locomotion on in --play-look");
    assert_eq!(m_look.play_globals.as_ref().unwrap().npc_hero_gait, Some(true), "npc_hero_gait on in --play-look");

    let (_, g_no_hero) = play(&["--no-hero-locomotion"]);
    assert_eq!(g_no_hero.hero_locomotion, Some(false), "--no-hero-locomotion clears only hero_locomotion");
    assert_eq!(g_no_hero.npc_hero_gait, Some(true), "npc_hero_gait stays on");
    assert_eq!(g_no_hero.people_gait, Some(true), "people_gait stays on");

    let (_, g_no_npc) = play(&["--no-npc-hero-gait"]);
    assert_eq!(g_no_npc.npc_hero_gait, Some(false), "--no-npc-hero-gait clears only npc_hero_gait");
    assert_eq!(g_no_npc.hero_locomotion, Some(true), "hero_locomotion stays on");

    let (_, g_nocrowd) = play(&["--no-crowd"]);
    assert_eq!(g_nocrowd.npc_hero_gait, Some(false), "--no-crowd turns npc_hero_gait off");
    assert_eq!(g_nocrowd.hero_locomotion, Some(true), "--no-crowd leaves player hero_locomotion on");

    let (_, g_override) = play(&["--no-crowd", "--npc-hero-gait"]);
    assert_eq!(g_override.npc_hero_gait, Some(true), "explicit --npc-hero-gait wins after --no-crowd");

    let plain = main_parse(&[]);
    assert!(plain.play_globals.is_none(), "plain default medium stays unchanged");
    let (_, _, bg) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert_eq!(bg.hero_locomotion, None, "--play --bench alone keeps old defaults");
    assert_eq!(bg.npc_hero_gait, None, "--play --bench alone keeps old defaults");

    assert!(
        crate::net::parse_connect_for_test(&raw(&[
            "--connect", "local", "--hero-locomotion", "--no-hero-locomotion", "--npc-hero-gait", "--no-npc-hero-gait"
        ]))
        .is_ok(),
        "--connect accepts both forms"
    );
    assert!(
        crate::ui::parse_args(&raw(&[
            "--ui", "--hero-locomotion", "--no-hero-locomotion", "--npc-hero-gait", "--no-npc-hero-gait"
        ]))
        .is_ok(),
        "--ui accepts both forms"
    );
}

/// ReSTIR DI / MegaLights (`--restir-di` / `--megalights`) is ON by default in
/// `--play` and `--play-look`, strictly OFF by default in `--play --bench`, `--connect`,
/// and `--ui`, auto-enables `rt_local_lights` (unless `--no-rt-local-lights`), and honors `--no-*`.
#[test]
fn restir_di_is_default_in_play_and_opt_in_elsewhere() {
    let (p, g) = play(&[]);
    assert!(p.look.restir_di && p.look.rt_local_lights, "--play defaults restir_di on");
    let m = main_parse(&["--play-look"]);
    assert!(m.look.restir_di && m.look.rt_local_lights, "--play-look defaults restir_di on");
    assert_same_frame(&p, &g, &m, "--play vs --play-look restir_di default on");

    let (pb, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert!(!pb.look.restir_di, "--play --bench defaults restir_di off");

    assert!(
        crate::net::parse_connect_for_test(&raw(&["--connect", "local"])).is_ok(),
        "--connect parses cleanly"
    );

    let ui_default = crate::ui::parse_args(&raw(&["--ui"])).unwrap();
    assert!(!ui_default.look.restir_di, "--ui defaults restir_di off");

    for flag in ["--restir-di", "--megalights"] {
        let (p_on, g_on) = play(&[flag]);
        assert!(p_on.look.restir_di && p_on.look.rt_local_lights, "--play {flag}");
        let m_on = main_parse(&["--play-look", flag]);
        assert!(m_on.look.restir_di && m_on.look.rt_local_lights, "--play-look {flag}");
        assert_same_frame(&p_on, &g_on, &m_on, "--play vs --play-look with restir_di");

        let (p_no_ll, _) = play(&[flag, "--no-rt-local-lights"]);
        assert!(p_no_ll.look.restir_di && !p_no_ll.look.rt_local_lights, "--play {flag} --no-rt-local-lights");
    }

    let (p_off, g_off) = play(&["--no-restir-di"]);
    let m_off = main_parse(&["--play-look", "--no-restir-di"]);
    assert!(!p_off.look.restir_di && !m_off.look.restir_di, "--no-restir-di disables default");
    assert_same_frame(&p_off, &g_off, &m_off, "--play vs --play-look --no-restir-di");
    let (p_off_alias, _) = play(&["--no-megalights"]);
    assert!(!p_off_alias.look.restir_di, "--play --no-megalights disables default");
    let (p_cross_off, _) = play(&["--restir-di", "--no-megalights"]);
    assert!(!p_cross_off.look.restir_di, "--play --restir-di --no-megalights");

    assert!(
        crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--restir-di", "--no-restir-di", "--megalights", "--no-megalights"])).is_ok(),
        "--connect accepts restir-di / megalights and --no-* forms"
    );

    let ui_on = crate::ui::parse_args(&raw(&["--ui", "--restir-di"])).unwrap();
    assert!(ui_on.look.restir_di && ui_on.look.rt_local_lights, "--ui --restir-di");
    let ui_off = crate::ui::parse_args(&raw(&["--ui", "--restir-di", "--no-megalights"])).unwrap();
    assert!(!ui_off.look.restir_di, "--ui --restir-di --no-megalights");
}

/// Stored settings with the cinematic camera and the foliage light ON leave the camera's and the
/// plants' parts as fresh play has them (2026-12-25: they fell back to an older, shorter list, and
/// a noon street in SoMa came out at 32 of 255 instead of 50). A part turned off on the line stays
/// off, and a stored OFF still turns the whole group off.
#[test]
fn stored_camera_and_foliage_keep_the_parts_of_fresh_play() {
    use eo_render::cine_post::{CAM_BIT_METER, CAM_BIT_SHADE_BAL, CAM_BIT_SUNLIT};
    let with = |line: &[&str], camera: bool, foliage: bool| {
        let line = raw(&[&["--play"][..], line].concat());
        let mut a = parse_full(&line).unwrap().0;
        let fresh = (a.look.sky.cam_bits, a.look.nature);
        let mut saved = eo_ui::settings::Settings::default();
        saved.features.preset = Some("custom".into());
        saved.performance.lighting = "hyper".into();
        saved.features.cine_camera = Some(camera);
        saved.features.foliage_light = Some(foliage);
        crate::ui::apply_play_settings(&saved, &line, &mut a);
        (fresh, (a.look.sky.cam_bits, a.look.nature))
    };
    for line in [&["--quality", "high"][..], &["--quality", "high", "--no-sunlit-meter", "--no-lawn-tone"], &[]] {
        let (fresh, stored) = with(line, true, true);
        assert_eq!(fresh, stored, "{line:?}");
        assert_eq!(with(line, false, false).1, (0, 0), "{line:?}");
    }
    let (fresh, _) = with(&["--quality", "high"], true, true);
    for part in [CAM_BIT_METER, CAM_BIT_SUNLIT, CAM_BIT_SHADE_BAL] {
        assert_ne!(fresh.0 & part, 0);
    }
}

/// Transient dark-to-light eye-adaptation glare (`--adapt-glare` / `--no-adapt-glare`) is
/// ON by default in interactive `--play` and `--play-look`, OFF in plain `medium`, every
/// `--quality` tier, `--bench`, `--play --bench`, `--ui`, and `--connect` unless requested,
/// preserved across `apply_play_settings`, and cleanly overridden by `--no-adapt-glare`.
#[test]
fn play_look_enables_adapt_glare_by_default_with_kill_switch() {
    let glare = eo_render::cine_post::CAM_BIT_ADAPT_GLARE;
    let (p, g) = play(&[]);
    let m = main_parse(&["--play-look"]);
    assert_ne!(p.look.sky.cam_bits & glare, 0, "--play enables CAM_BIT_ADAPT_GLARE by default");
    assert_ne!(m.look.sky.cam_bits & glare, 0, "--play-look enables CAM_BIT_ADAPT_GLARE by default");
    assert_same_frame(&p, &g, &m, "--play vs --play-look with default --adapt-glare");
    assert!(play_look_switches().iter().any(|s| s == "--adapt-glare"));
    assert!(play_look_switches().iter().any(|s| s == "--no-adapt-glare"));

    // `--no-adapt-glare` clears only `CAM_BIT_ADAPT_GLARE`; last switch wins.
    let (p_off, g_off) = play(&["--no-adapt-glare"]);
    let m_off = main_parse(&["--play-look", "--no-adapt-glare"]);
    assert_same_frame(&p_off, &g_off, &m_off, "--no-adapt-glare");
    assert_eq!(p_off.look.sky.cam_bits & glare, 0);
    assert_eq!(m_off.look.sky.cam_bits & glare, 0);
    assert_eq!(p_off.look.sky.cam_bits | glare, p.look.sky.cam_bits, "only CAM_BIT_ADAPT_GLARE moves");
    assert_ne!(play(&["--no-adapt-glare", "--adapt-glare"]).0.look.sky.cam_bits & glare, 0);
    assert_ne!(main_parse(&["--play-look", "--no-adapt-glare", "--adapt-glare"]).look.sky.cam_bits & glare, 0);

    // Preserved across stored play settings (both default and saved lighting/cine_camera overrides).
    let mut a_def = play(&[]).0;
    crate::ui::apply_play_settings(&eo_ui::settings::Settings::default(), &raw(&["--play"]), &mut a_def);
    assert_ne!(a_def.look.sky.cam_bits & glare, 0, "default settings preserve CAM_BIT_ADAPT_GLARE");
    let mut a_saved = play(&[]).0;
    let mut saved = eo_ui::settings::Settings::default();
    saved.performance.lighting = "medium".to_string();
    saved.features.cine_camera = Some(true);
    crate::ui::apply_play_settings(&saved, &raw(&["--play"]), &mut a_saved);
    assert_ne!(a_saved.look.sky.cam_bits & glare, 0, "saved lighting + cine_camera preserve CAM_BIT_ADAPT_GLARE");

    // Plain `medium`, `--quality` tiers, `--bench`, `--play --bench`, `--ui`, and `--connect` stay untouched.
    for line in [
        &[][..],
        &["--quality", "low"],
        &["--quality", "medium"],
        &["--quality", "high"],
        &["--quality", "hyper"],
        &["--bench"],
    ] {
        assert_eq!(main_parse(line).look.sky.cam_bits & glare, 0, "non-play-look line stays off: {line:?}");
    }
    let (pb, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
    assert_eq!(pb.look.sky.cam_bits & glare, 0, "--play --bench stays off");

    // Explicit toggles work in `--connect` and `--ui`.
    let net_on = crate::net::parse_args_for_test(&raw(&["--connect", "local", "--adapt-glare"])).unwrap();
    assert_ne!(net_on.look.sky.cam_bits & glare, 0);
    let net_off = crate::net::parse_args_for_test(&raw(&["--connect", "local", "--adapt-glare", "--no-adapt-glare"])).unwrap();
    assert_eq!(net_off.look.sky.cam_bits & glare, 0);
    let ui_on = crate::ui::parse_args(&raw(&["--ui", "--adapt-glare"])).unwrap();
    assert_ne!(ui_on.look.sky.cam_bits & glare, 0);
    let ui_off = crate::ui::parse_args(&raw(&["--ui", "--adapt-glare", "--no-adapt-glare"])).unwrap();
    assert_eq!(ui_off.look.sky.cam_bits & glare, 0);
}

/// AAA PBR Materials & Geometry Pipeline (`--rough-mips`, `--one-brdf`, `--hex-tiling`,
/// `--detail-layer`, `--age-model`, `--far-surface`, `--surface-relief`, `--decals-by-cause`,
/// `--screen-cull`, `--auto-lod`, `--trim-sheets`, `--edge-bevel`, `--edge-round`,
/// `--organic-warp`, `--smooth-uv`, `--tag-materials`) is ON by default in `--play` and
/// `--play-look`, honors every individual `--no-<feature>` kill switch, preserves explicit
/// opt-ins (`--scan-colour`, `--texture-stream`, `--cluster-hzb`), and leaves plain `medium` off.
#[test]
fn play_look_enables_pbr_geometry_and_tag_materials_by_default_with_kill_switches() {
    use eo_render::pbr_pipeline::{
        BIT_CLUSTER_HZB, BIT_SCAN_COLOUR, BIT_TEXTURE_STREAM, PLAY_DEFAULT_MASK, PLAY_DEFAULT_SWITCH_BITS,
    };
    let (p, g) = play(&[]);
    let m = main_parse(&["--play-look"]);
    assert_same_frame(&p, &g, &m, "--play vs --play-look with default PBR/geometry/tag pipeline");
    assert_eq!(g.rough_mips, Some(true), "--play enables --rough-mips by default");
    assert_eq!(g.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK), "--play enables PLAY_DEFAULT_MASK by default");
    assert!(play_look_switches().iter().any(|s| s == "--rough-mips"));
    assert!(play_look_switches().iter().any(|s| s == "--no-rough-mips"));
    for &(on, off, bit) in &PLAY_DEFAULT_SWITCH_BITS {
        assert!(play_look_switches().iter().any(|s| s == on), "missing {on}");
        assert!(play_look_switches().iter().any(|s| s == off), "missing {off}");
        let (p_off, g_off) = play(&[off]);
        let m_off = main_parse(&["--play-look", off]);
        assert_same_frame(&p_off, &g_off, &m_off, off);
        assert_eq!(g_off.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK & !bit), "{off} clears only its bit");
        let (_, g_back) = play(&[off, on]);
        assert_eq!(g_back.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK), "{off} {on}: last switch wins");
    }
    let (_, enabled) = play(&["--material-parallax"]);
    let capture = main_parse(&["--play-look", "--material-parallax"]);
    let expected = Some(PLAY_DEFAULT_MASK | eo_render::pbr_pipeline::BIT_MATERIAL_PARALLAX);
    assert_eq!(enabled.pbr_pipeline_mask, expected);
    let group = main_parse(&["--play-look", "--advanced-pbr"]);
    assert_eq!(group.play_globals.unwrap().pbr_pipeline_mask, expected);
    assert_eq!(capture.play_globals.unwrap().pbr_pipeline_mask, expected);
    let (_, restored) = play(&["--material-parallax", "--no-material-parallax"]);
    assert_eq!(restored.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK));

    let (_, g_no_rm) = play(&["--no-rough-mips"]);
    assert_eq!(g_no_rm.rough_mips, Some(false));
    assert_eq!(g_no_rm.pbr_pipeline_mask, Some(PLAY_DEFAULT_MASK));

    // Explicit opt-ins not in `PLAY_DEFAULT_SWITCH_BITS` are preserved under `--play` / `--play-look`.
    let (_, g_opt) = play(&["--scan-colour", "--texture-stream", "--cluster-hzb"]);
    let m_opt = main_parse(&["--play-look", "--scan-colour", "--texture-stream", "--cluster-hzb"]);
    let want_opt = PLAY_DEFAULT_MASK | BIT_SCAN_COLOUR | BIT_TEXTURE_STREAM | BIT_CLUSTER_HZB;
    assert_eq!(g_opt.pbr_pipeline_mask, Some(want_opt));
    assert_eq!(m_opt.play_globals.as_ref().unwrap().pbr_pipeline_mask, Some(want_opt));

    // Plain default `medium` stays completely untouched (`play_globals == None`).
    assert!(main_parse(&[]).play_globals.is_none());
}

#[test]
fn local_coupe_is_offline_only_and_can_be_disabled() {
    let (_, selected, _) = parse_full(&raw(&["--play", "--vehicle", "local-coupe"])).unwrap();
    assert_eq!(selected.vehicle.model.body(), "localCoupe");
    assert!(!selected.coupe_optics);
    let (_, lit, _) = parse_full(&raw(&["--play", "--vehicle", "local-coupe", "--coupe-optics"])).unwrap();
    assert!(lit.coupe_optics && lit.coupe_textures);
    let (_, original, _) = parse_full(&raw(&["--play", "--vehicle", "local-coupe", "--coupe-optics", "--no-coupe-optics"])).unwrap();
    assert!(!original.coupe_optics && original.coupe_textures);
    assert!(VehicleModel::parse("local-coupe").is_err());
    assert!(VehicleModel::from_code(selected.vehicle.model as u8).is_none());
    let (_, off, _) = parse_full(&raw(&["--play", "--vehicle", "local-coupe", "--no-local-coupe"])).unwrap();
    let (_, default, _) = parse_full(&raw(&["--play"])).unwrap();
    assert_eq!(off.vehicle, default.vehicle);
    let (_, other, _) = parse_full(&raw(&["--play", "--vehicle", "van", "--no-local-coupe"])).unwrap();
    assert_eq!(other.vehicle.model, VehicleModel::DeliveryVan);
}

#[test]
fn npc_living_switches_are_opt_in_and_honor_kill_switches() {
    use crate::quality::NPC_HERO_MASK;
    // Strictly OFF by default across all quality tiers, --play, --play-look, --ui, and --connect.
    for line in [
        &[][..],
        &["--quality", "low"],
        &["--quality", "medium"],
        &["--quality", "high"],
        &["--quality", "hyper"],
        &["--play-look"],
        &["--bench"],
    ] {
        let a = main_parse(line);
        assert!(
            !a.npc.behavior && !a.npc.live_motion && !a.npc.voice && !a.npc.realism && !a.npc.stories && !a.npc.raw_dialogue,
            "{line:?}"
        );
    }
    let (p, g) = play(&[]);
    let m = main_parse(&["--play-look"]);
    assert!(!p.npc.behavior && !p.npc.live_motion && !p.npc.voice && !p.npc.realism && !p.npc.stories && !p.npc.raw_dialogue);
    assert_eq!(p.npc.mask(), NPC_HERO_MASK);
    assert_eq!(m.npc.mask(), NPC_HERO_MASK);
    assert_same_frame(&p, &g, &m, "default --play vs --play-look unchanged");

    // Bundle `--npc-living` turns on behavior/live_motion/voice/realism/stories while keeping raw_dialogue explicit opt-in ONLY.
    let m_on = main_parse(&["--play-look", "--npc-living"]);
    assert!(m_on.npc.behavior && m_on.npc.live_motion && m_on.npc.voice && m_on.npc.realism && m_on.npc.stories);
    assert!(!m_on.npc.raw_dialogue, "--npc-living must NOT enable --npc-raw-dialogue automatically");
    assert_eq!(m_on.npc.mask(), NPC_HERO_MASK, "mask untouched by opt-in living fields");
    assert_ne!(
        crate::bench::shots::look_digest(&m),
        crate::bench::shots::look_digest(&m_on),
        "look_digest distinguishes --npc-living ON vs OFF"
    );
    let sw_on = crate::bench::shots::switches_json(&m_on);
    assert_eq!(sw_on["npc_stories"], true);
    assert_eq!(sw_on["npc_raw_dialogue"], false);
    assert_eq!(sw_on["npc_living"], true);
    let lj_on = crate::quality::lighting_json(&m_on);
    assert_eq!(lj_on["npc_stories"], true);
    assert_eq!(lj_on["npc_raw_dialogue"], false);

    // Individual `--no-*` kill switches override `--npc-living` cleanly.
    let m_sub = main_parse(&["--play-look", "--npc-living", "--no-npc-voice"]);
    assert!(m_sub.npc.behavior && m_sub.npc.live_motion && !m_sub.npc.voice && m_sub.npc.realism && m_sub.npc.stories && !m_sub.npc.raw_dialogue);

    let m_no_stories = main_parse(&["--play-look", "--npc-living", "--no-npc-stories"]);
    assert!(m_no_stories.npc.behavior && m_no_stories.npc.live_motion && m_no_stories.npc.voice && m_no_stories.npc.realism && !m_no_stories.npc.stories && !m_no_stories.npc.raw_dialogue);
    assert_ne!(crate::bench::shots::look_digest(&m_on), crate::bench::shots::look_digest(&m_no_stories));
    assert_eq!(crate::bench::shots::switches_json(&m_no_stories)["npc_stories"], false);
    assert_eq!(crate::bench::shots::switches_json(&m_no_stories)["npc_living"], false);

    // Explicit `--npc-raw-dialogue` opt-in & `--no-npc-raw-dialogue` kill switch.
    let m_raw = main_parse(&["--play-look", "--npc-living", "--npc-raw-dialogue"]);
    assert!(m_raw.npc.stories && m_raw.npc.raw_dialogue);
    assert_ne!(crate::bench::shots::look_digest(&m_on), crate::bench::shots::look_digest(&m_raw));
    assert_eq!(crate::bench::shots::switches_json(&m_raw)["npc_raw_dialogue"], true);
    assert_eq!(crate::quality::lighting_json(&m_raw)["npc_raw_dialogue"], true);

    let m_raw_off = main_parse(&["--play-look", "--npc-living", "--npc-raw-dialogue", "--no-npc-raw-dialogue"]);
    assert!(!m_raw_off.npc.raw_dialogue && m_raw_off.npc.stories);
    assert_eq!(crate::bench::shots::look_digest(&m_on), crate::bench::shots::look_digest(&m_raw_off));

    let m_off = main_parse(&["--play-look", "--npc-living", "--no-npc-living"]);
    assert!(!m_off.npc.behavior && !m_off.npc.live_motion && !m_off.npc.voice && !m_off.npc.realism && !m_off.npc.stories && !m_off.npc.raw_dialogue);
    assert_eq!(crate::bench::shots::look_digest(&m), crate::bench::shots::look_digest(&m_off));

    // Individual opt-ins work independently and across --play, --connect, --ui.
    let (p_one, _) = play(&["--npc-behavior", "--npc-realism", "--npc-stories"]);
    assert!(p_one.npc.behavior && !p_one.npc.live_motion && !p_one.npc.voice && p_one.npc.realism && p_one.npc.stories && !p_one.npc.raw_dialogue);
    assert!(p_one.npc.any_sim());
    let (p_stories_only, _) = play(&["--npc-stories"]);
    assert!(p_stories_only.npc.stories && p_stories_only.npc.any_sim() && !p_stories_only.npc.raw_dialogue);
    let (p_raw_only, _) = play(&["--npc-raw-dialogue"]);
    assert!(p_raw_only.npc.raw_dialogue && !p_raw_only.npc.stories);
    assert!(crate::net::parse_connect_for_test(&raw(&[
        "--connect", "local", "--npc-living", "--no-npc-living",
        "--npc-behavior", "--no-npc-behavior", "--npc-live-motion", "--no-npc-live-motion",
        "--npc-voice", "--no-npc-voice", "--npc-realism", "--no-npc-realism",
        "--npc-stories", "--no-npc-stories", "--npc-raw-dialogue", "--no-npc-raw-dialogue"
    ])).is_ok());
    let ui_on = crate::ui::parse_args(&raw(&["--ui", "--npc-living", "--no-npc-realism", "--npc-raw-dialogue"])).unwrap();
    assert!(ui_on.npc.behavior && ui_on.npc.live_motion && ui_on.npc.voice && !ui_on.npc.realism && ui_on.npc.stories && ui_on.npc.raw_dialogue);

    // The 6-pose SF play-look character realism shot list parses cleanly.
    let repo = eo_data::DataPaths::discover().expect("repo").repo_root;
    let specs = crate::bench::shots::load_specs(&repo.join("native/tools/critic/cards/npc-realism-cards.shots.json")).expect("parse npc-realism-cards.shots.json");
    assert_eq!(specs.len(), 6);
}

#[test]
fn npc_planner_requires_explicit_local_opt_in() {
    let (default, _) = play(&[]);
    assert!(!default.npc.llm_mind);
    let (bundle, _) = play(&["--npc-living"]);
    assert!(!bundle.npc.llm_mind);
    let mut launch = raw(&["--play", "--npc-llm-mind"]);
    apply_population_default(&mut launch);
    let (on, _, _) = parse_full(&launch).unwrap();
    assert!(on.npc.daily && on.npc.routines && on.npc.any_sim());
    assert!(on.npc.llm_mind && on.npc.behavior);
    let (off, _) = play(&["--npc-llm-mind", "--no-npc-llm-mind"]);
    assert_eq!(default.npc, off.npc);
    let (blocked, _) = play(&["--npc-llm-mind", "--no-npc-behavior"]);
    assert!(!blocked.npc.llm_mind);
    let capture = main_parse(&["--play-look", "--npc-llm-mind"]);
    assert!(capture.npc.llm_mind && capture.npc.behavior);
}

/// `--walk-in-vehicles` is on in the play look, off in plain runs, and follows the city bus.
#[test]
fn walk_in_vehicles_is_on_in_the_play_look_and_off_in_plain_runs() {
    assert!(!main_parse(&[]).walk_in_vehicles);
    assert!(main_parse(&["--play-look"]).walk_in_vehicles);
    assert!(play(&[]).0.walk_in_vehicles);
    assert!(!play(&["--no-walk-in-vehicles"]).0.walk_in_vehicles);
    assert!(!play(&["--no-sf-city-bus"]).0.walk_in_vehicles);
}
