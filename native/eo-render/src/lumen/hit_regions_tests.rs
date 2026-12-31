//! `--hit-cache-regions` on the processor: off until named and then compiled
//! out, every ray set's kernels valid with it and within the stage's buffers,
//! and the table's shape the same in the shader and the launch.
use super::*;
use crate::lab;
use wgpu::naga;

use lumen::speed::{Experiment, with_hit_regions};
use lumen::{hit_cache as h, wide};

/// Metal's buffers a stage; the last is the runtime's table of array sizes.
const BUFFERS: usize = 30;

/// Every kernel of every ray set of the gather, with and without the regions.
fn each(body: impl Fn(&str, &str, &str, bool)) {
    let play = play_features();
    let plain = ShaderFeatures { rt_gi: true, surface_lighting: true, light_field: true, radiance_cache: true, ..ShaderFeatures::NONE };
    for f in [plain, play, ShaderFeatures { enclosed_light: true, ..play }] {
        look::with_shader_features(f, || rt_gi::with_lumen_screen_probes(true, || {
            rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(true, || {
                rt_gi::with_lumen_screen_trace(true, || rt_gi::with_lumen_surface_cache(true, || {
                    crate::radiance_cache::with_lumen_radiance_cache(true, || {
                        lumen::isolated::with_test_samples(true, || {
                            let trace = rt_gi::lumen_source(true, false);
                            let integrate = rt_gi::lumen_source(false, false);
                            h::with_test_mode(h::TestMode::Cells, || {
                                for regions in [false, true] {
                                    for (rays, source) in [(&h::PROBES, &trace), (&h::RECEIVERS, &integrate)] {
                                        for (kernel, _, entry, text) in rays.kernels(source, regions) {
                                            body(kernel, entry, &text, regions);
                                        }
                                    }
                                }
                            })
                        })
                    })
                }))
            }))
        }));
    }
}

/// The module and the buffers its entry uses.
fn validate(text: &str, entry: &str) -> usize {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(text)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
    let at = module.entry_points.iter().position(|e| e.name == entry).unwrap_or_else(|| panic!("no {entry}"));
    let used = info.get_entry_point(at);
    module.global_variables.iter()
        .filter(|(h, v)| matches!(v.space, naga::AddressSpace::Storage { .. } | naga::AddressSpace::Uniform) && !used[*h].is_empty())
        .count()
}

/// Where the hits are lit, the tap is behind "this ray taught no cell"; the misses teach none.
#[test]
fn lumen_hit_cache_a_ray_that_teaches_does_not_ask_the_world_probes_tap() {
    let (guarded, plain) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
    each(|kernel, entry, text, _| {
        let calls = text.matches("directional = lrc_gather(world,o,d,h);").count();
        if calls == 0 {
            return;
        }
        validate(text, entry);
        if text.contains("if (!lh_learned) { directional = lrc_gather(world,o,d,h); }") {
            assert_eq!((kernel, calls), ("light", 1));
            // the cell is taught before the tap, so what it holds does not hang on it
            assert!(text.find("lh_learn(").unwrap() < text.rfind("directional = lrc_gather(").unwrap(), "{kernel}");
            guarded.set(guarded.get() + 1);
        } else {
            assert_ne!(kernel, "light");
            plain.set(plain.get() + 1);
        }
    });
    assert!(guarded.get() > 0 && plain.get() > 0, "{} guarded, {} plain", guarded.get(), plain.get());
}

/// With `--light-by-cause` the find and pick kernels validate, fit the stage with no new buffer
/// and hold the count; without it, not one word of it.
#[test]
fn light_by_cause_kernels_validate_and_add_no_buffer() {
    let count = |on: bool| {
        let most = std::cell::Cell::new(0);
        let seen = std::cell::Cell::new(0);
        let run = || {
            each(|kernel, entry, text, regions| {
                if regions {
                    return;
                }
                let buffers = validate(text, entry);
                most.set(most.get().max(buffers));
                assert!(buffers <= BUFFERS, "{kernel} {entry}: {buffers} buffers");
                if text.contains("lb_wants(slot, p, state)") {
                    assert!(on && text.contains("lb_count(slot & LH_SLOT);"), "{kernel}");
                    seen.set(seen.get() + 1);
                }
            })
        };
        if on { crate::light_by_cause::with_launched(run) } else { run() }
        assert_eq!(seen.get() > 0, on);
        most.get()
    };
    assert_eq!(count(true), count(false), "no buffer more");
}

/// With `--ray-turf-tone` a lawn seen from a room has cells of its own: every kernel validates and
/// fits the stage, the one that finds the cells tells them apart, and without rooms or without the
/// switch there is not one word of it.
#[test]
fn ray_turf_kernels_validate_and_keep_the_streets_cells() {
    for on in [false, true] {
        let (found, lit) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        crate::ray_turf::with(on, || {
            each(|kernel, entry, text, _| {
                let buffers = validate(text, entry);
                assert!(buffers <= BUFFERS, "{kernel} {entry}: {buffers} buffers");
                assert!(on && text.contains("fn rt_iv_eval(") || !text.contains("rtu_"), "{kernel}");
                found.set(found.get() + text.matches("face.what ^ rtu_key(lh_ids(at)").count());
                lit.set(lit.get() + text.matches("r.albedo = ray_turf(r.albedo)").count());
            })
        });
        assert_eq!((found.get() > 0, lit.get() > 0), (on, on));
    }
}

/// With `--bounce-by-ray` the kernel that lights the hits validates, with and without the
/// regions and with the wide targets, fits the stage and holds the ray; without it, and in
/// every other kernel, not one word of it.
#[test]
fn bounce_by_ray_kernels_validate_and_fit_the_stage() {
    let seen = std::cell::Cell::new(0);
    crate::bounce_by_ray::with_launched(|| each(|kernel, entry, text, _| {
        if kernel == "light" && text.contains("br_incoming(") {
            let buffers = validate(text, entry);
            assert!(buffers <= BUFFERS, "{kernel} {entry}: {buffers} buffers");
            validate(&wide::source(text, 65_535), entry);
            assert!(text.contains("@binding(32)") && text.contains("if (br_how != 1u) { rc_mb = lh_bounce("));
            seen.set(seen.get() + 1);
        } else {
            assert!(!text.contains("br_"), "{kernel}");
        }
    }));
    assert!(seen.get() >= 6, "{}", seen.get());
    each(|kernel, _, text, _| assert!(!text.contains("br_"), "{kernel}"));
}

/// As a running game has them: the lab builds in every edit a toggle may ask for.
#[test]
fn room_bounce_mean_kernels_validate_in_a_lab() {
    crate::lab::with_lab(room_bounce_mean_kernels_validate_and_add_no_buffer);
}

/// With `--room-bounce-mean` the kernels that find a cell and that light a hit validate with no
/// buffer more; the others, and those with the regions, are as without it.
#[test]
fn room_bounce_mean_kernels_validate_and_add_no_buffer() {
    let texts = |on: bool, by_ray: bool| {
        let seen = std::cell::RefCell::new(vec![]);
        let run = || each(|kernel, entry, text, regions| seen.borrow_mut().push((kernel.to_owned(), entry.to_owned(), text.to_owned(), regions)));
        crate::room_bounce_mean::with(on, || if by_ray { crate::one_light_cache::with_launched(run) } else { run() });
        seen.into_inner()
    };
    for by_ray in [false, true] {
        let mut rooms = 0;
        for ((kernel, entry, was, regions), (_, _, now, _)) in texts(false, by_ray).into_iter().zip(texts(true, by_ray)) {
            assert!(!was.contains("rbm_"), "{kernel}: the switch's code with the switch off");
            // a scene without interior volumes has no room
            if regions || !was.contains("fn rt_iv_eval(") || matches!(kernel.as_str(), "miss" | "finish") {
                assert!(was == now, "{kernel}");
                continue;
            }
            assert!(now.contains("fn rbm_keep()"), "{kernel}");
            assert_eq!(validate(&was, &entry), validate(&now, &entry), "{kernel}: buffers");
            assert_eq!(now.contains("rbm_incoming("), by_ray && kernel == "light" && was.contains("br_incoming("), "{kernel}");
            rooms += 1;
        }
        assert!(rooms > 0);
    }
}

/// With `--one-light-cache` the kernel of the missed rays asks the world probes behind a bit
/// and validates; without it, not one word of it.
#[test]
fn one_light_cache_miss_kernels_validate_and_fit_the_stage() {
    let seen = std::cell::Cell::new(0);
    crate::one_light_cache::with_launched(|| each(|kernel, entry, text, _| {
        if kernel == "miss" {
            let buffers = validate(text, entry);
            assert!(buffers <= BUFFERS, "{kernel} {entry}: {buffers} buffers");
            validate(&wide::source(text, 65_535), entry);
            // only the lighting of `--dynamic-lighting` leaves the hits' sky out, and only
            // there does the set bind the tags (hit_cache.rs `NO_SKY`)
            if text.contains("let hit_sky_eff = 0.0;") {
                assert!(text.contains("if (ol_asks()) { directional = lrc_gather(world,o,d,h);"), "{kernel}");
                seen.set(seen.get() + 1);
            } else {
                assert!(!text.contains("ol_asks"), "{kernel}");
            }
        } else {
            assert!(!text.contains("ol_asks"), "{kernel}");
        }
    }));
    assert!(seen.get() >= 6, "{}", seen.get());
    each(|kernel, _, text, _| assert!(!text.contains("ol_asks"), "{kernel}"));
}

/// With `--bounce-by-ray` alone the lookup counts and tries nothing of `--one-light-cache`.
#[test]
fn one_light_cache_off_leaves_the_bounce_lookup_without_its_tally() {
    for (one_light, want) in [(false, "const BR_ONE_LIGHT: bool = false;"), (true, "const BR_ONE_LIGHT: bool = true;")] {
        let seen = std::cell::Cell::new(0);
        let run = || each(|_, _, text, _| {
            if text.contains("fn br_cell(") {
                assert!(text.contains(want) && text.contains("if (BR_ONE_LIGHT) { br_tally(10u + k); }"));
                seen.set(seen.get() + 1);
            }
        });
        if one_light { crate::one_light_cache::with_launched(run) } else { crate::bounce_by_ray::with_launched(run) }
        assert!(seen.get() > 0, "{one_light}");
    }
}

#[test]
fn lumen_hit_regions_are_off_until_named() {
    assert!(!Experiment::hit_regions().build() || lab::enabled());
    with_hit_regions(|| assert!(Experiment::hit_regions().build() && Experiment::hit_regions().active()));
    let [on, off] = lumen::speed::HIT_REGIONS_SWITCHES;
    assert_eq!((on, off), ("--hit-cache-regions", "--no-hit-cache-regions"));
}

#[test]
fn lumen_hit_regions_sources_validate_and_fit_the_stage() {
    let most = std::cell::Cell::new([0usize; 2]);
    let seen = std::cell::Cell::new(0);
    each(|kernel, entry, text, regions| {
        let buffers = validate(text, entry);
        assert!(buffers <= BUFFERS, "{kernel} {entry}: {buffers} buffers");
        let mut m = most.get();
        m[regions as usize] = m[regions as usize].max(buffers);
        most.set(m);
        // Off: not one word of the regions in any text.
        if !regions { return assert!(!text.contains("lr_"), "{kernel}"); }
        let has = |what: &str| text.contains(what);
        match kernel {
            "find" | "pick" | "sweep" => assert!(has("if (lr_wants(state, p)) {"), "{kernel}"),
            "light" => {
                assert!(has("lr_note(") && has("lr_keep(select(LH_KEEP, LH_KEEP_METAL, toward))"), "{kernel}");
                seen.set(seen.get() + 1);
            }
            "regions-begin" => assert_eq!(entry, "lr_begin"),
            "regions" => assert_eq!(entry, "lr_resolve"),
            _ => {}
        }
        // The wide targets' texts too.
        validate(&wide::source(text, 65_535), entry);
    });
    assert!(seen.get() >= 6, "{}", seen.get());
    let [without, with] = most.get();
    eprintln!("hit regions: most buffers a kernel {without} without, {with} with (of {BUFFERS})");
    assert!(with <= without + 1);
}

/// Only the first set of a frame judges the cubes.
#[test]
fn lumen_hit_regions_are_judged_once_a_frame() {
    let n = std::cell::Cell::new([0; 2]);
    each(|kernel, _, _, regions| {
        if kernel.starts_with("regions") || kernel == "sweep" {
            let mut m = n.get();
            m[usize::from(kernel != "sweep")] += 1;
            assert!(regions || kernel == "sweep");
            n.set(m);
        }
    });
    // three feature sets: one sweep with and without, and two kernels with
    assert_eq!(n.get(), [6, 6]);
}

/// The regions run beside the cache: cells still fill.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_regions_run_gpu() {
    with_hit_regions(|| play(true, 0., |p| {
        let gi = p.gather(Some(h::TestMode::Cells));
        for frame in 1..=40 { p.frame(&gi, Surface::Noise, frame); }
        assert!(table(&p.ctx, gi.hit_cells.as_ref().unwrap()).0.iter().any(|&t| t != 0));
    }));
}

/// A set's kernels bind the cells' tables beside the set's own buffers, so no
/// two tables of group 2 in any of these sources may have one number. (The
/// shaders alone do not show it: a kernel that names only one of the two is valid.)
#[test]
fn lumen_hit_regions_take_a_binding_of_their_own() {
    let table = |source: &str| -> Vec<u32> {
        source.lines().filter_map(|l| {
            let at = l.strip_prefix("@group(2) @binding(")?;
            at[..at.find(')')?].parse().ok()
        }).collect()
    };
    let regions = include_str!("hit_cache.wgsl").split("// hit:regions").nth(1).unwrap();
    let [own] = table(regions)[..] else { panic!("one table") };
    let cells = include_str!("hit_cache.wgsl").split("// hit:regions").next().unwrap();
    for (name, source) in [("the cells", cells), ("the adaptive probes", include_str!("adaptive.wgsl")), ("the waves", include_str!("waves.rs"))] {
        assert!(!table(source).contains(&own), "{own} is {name}'s");
    }
    assert!(!include_str!("waves.rs").contains(&format!("@binding({own})")));
}

#[test]
fn room_diffuse_matches_the_room_cache_and_fits_the_stage() {
    crate::bounce_by_ray::ROOM_TEST.set(true);
    crate::sun_rule::DAYLIGHT_TEST.set(true);
    let seen = std::cell::Cell::new(0);
    let body = || crate::one_light_cache::with_launched(|| each(|kernel, entry, text, _| {
        if text.contains("fn br_indoor_return(") {
            assert!(validate(text, entry) <= BUFFERS, "{kernel} {entry}");
            seen.set(seen.get() + 1);
        }
    }));
    crate::room_sun_patch::with(true, || crate::room_bounce_mean::with(true, body));
    crate::sun_rule::DAYLIGHT_TEST.set(false);
    crate::bounce_by_ray::ROOM_TEST.set(false);
    assert!(seen.get() > 0);
}

#[test]
fn room_sun_patch_kernels_validate_and_fit_the_stage() {
    let seen = std::cell::Cell::new(0);
    crate::room_sun_patch::with(true, || crate::one_light_cache::with_launched(|| each(|kernel, entry, text, _| {
        if text.contains("fn rsp_patch(") {
            assert!(validate(text, entry) <= BUFFERS, "{kernel} {entry}");
            seen.set(seen.get() + 1);
        }
    })));
    assert!(seen.get() > 0, "no kernel took the sun's patch");
}

/// The room rules that write in one another's lines, built together as `--interior-light` builds them.
#[test]
fn room_rules_build_together() {
    let (seen, moved) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
    let body = || crate::one_light_cache::with_launched(|| each(|kernel, entry, text, _| {
        // the blended read names its neighbour as the turf names the cell
        if text.contains("rcb_read(rcb_moved(p, n, size, lh_ray(at)), n, size, face.what ^ rtu_key(") {
            assert!(validate(text, entry) <= BUFFERS, "{kernel} {entry}");
            moved.set(moved.get() + 1);
        }
        if text.contains("fn rsp_patch(") {
            assert!(text.contains("^ rtu_key("), "{kernel} {entry}: the ground's key is lost");
            assert!(validate(text, entry) <= BUFFERS, "{kernel} {entry}");
            seen.set(seen.get() + 1);
        }
    }));
    let body = || crate::room_lamp_limit::with(true, body);
    let body = || crate::room_lamp_body::with(true, body);
    let body = || crate::room_cell_blend::with(true, body);
    let body = || crate::room_bounce_mean::with(true, body);
    let body = || crate::ray_true_albedo::with(true, body);
    let body = || crate::room_cell_memory::with(true, body);
    let body = || crate::ray_turf::with(true, body);
    crate::room_sun_patch::with(true, body);
    assert!(moved.get() > 0, "no kernel moves a ray in its cell and keeps the ground apart");
    assert!(seen.get() > 0, "no kernel took the sun's patch");
}

/// With the base, a moving thing in a room keys its cells in its own frame, within the stage.
#[test]
fn moving_rooms_cells_validate() {
    let seen = std::cell::Cell::new(0);
    each(|kernel, entry, text, _| {
        if !text.contains("fn lh_find(") || !text.contains("fn rt_iv_eval(") {
            return;
        }
        let mut now = text.to_owned();
        crate::room_base::cells(&mut now, true);
        assert_eq!(now.matches("lh_own = lh_kept(at).world_to_object;").count(), 1, "{kernel}");
        // (the rooms' table is one the find reads with `--room-cell-blend` too)
        assert!(validate(&now, entry) <= BUFFERS, "{kernel}: buffers");
        seen.set(seen.get() + 1);
    });
    assert!(seen.get() > 0);
}

#[test]
fn room_cell_blend_kernels_validate() {
    crate::room_cell_blend::with(true, room_bounce_mean_kernels_validate_and_add_no_buffer);
}
