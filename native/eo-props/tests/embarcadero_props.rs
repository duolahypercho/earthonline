//! Embarcadero & Ferry Building hero street props integration tests:
//! - Provenance + SHA-256 verification for all 3 Blender GLBs (`embarcadero-props-v1.provenance.json`)
//! - Pin ③: zero wild scrub/weeds (`ground_plants`) on the Ferry Building plaza & bayside promenade
//! - Pin ④: 10 seamless 4.20 m south-wing arcade `FerryCafePatio` bays, clear of central pavilion
//! - Pin ⑤: staggered historic SF teal double-globe `LampEmbarcadero` lamps + luminaires
//! - Pin ⑥: curb-side London plane (`Taxon::LondonPlane` / `street-canopy`) street trees seated
//!   inside flush 1.80 m circular cast-iron `EmbarcaderoTreeGrate`s (zero overlapping `TreeBasin`s)

use eo_props::embarcadero_props::{self, CAFE_BAY_PITCH_M, CAFE_BAY_U_SURVEYED, PROMENADE_LAMP_U_SURVEYED, PROMENADE_TREE_U_SURVEYED, ferry_facade_yaw, ferry_uv, ferry_xz};
use eo_props::{Model, PropsWorld};
use std::collections::HashSet;
use std::sync::Arc;

#[test]
fn embarcadero_provenance_matches_shipped_glbs() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let assets = embarcadero_props::load(&paths.repo_root).expect("embarcadero provenance");
    for (label, prop) in [
        ("lampEmbarcadero", &assets.lamp),
        ("ferryCafePatio", &assets.cafe_patio),
        ("embarcaderoTreeGrate", &assets.tree_grate),
    ] {
        let p = paths.repo_root.join(&prop.path);
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{label}: read {} failed: {e}", p.display()));
        assert_eq!(bytes.len() as u64, prop.bytes, "{label}: byte length mismatch");
        assert_eq!(eo_props::data::sha256_hex(&bytes), prop.sha256, "{label}: SHA-256 mismatch");
    }
}

#[test]
fn embarcadero_promenade_clears_weeds_and_places_lamps_cafes_trees_and_grates() {
    // its switches stay set while its tiles are planned (the basins, ground plants and
    // promenade props read theirs there): held for the whole test.
    let _switches = crate::furniture_switches();
    eo_props::furniture::set_tree_keep(true);
    eo_props::furniture::set_tree_sizes(true);
    eo_props::furniture::set_tree_species(true);
    eo_props::furniture::set_species_table(true);
    eo_props::arbor::set_enabled(true);
    eo_props::basins::set_tree_basins(true);
    eo_props::ground_plants::set_switches(eo_props::ground_plants::ALL);
    embarcadero_props::set_enabled(Some(true));

    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let w = PropsWorld::new(street, Arc::new(eo_props::JsProps::load().unwrap()), std);
    w.install_furniture(&city.buildings).unwrap();

    let s = eo_data::groundscale::scale();
    // Gather all unique tiles spanning the Ferry Building waterfront corridor.
    let mut keys: HashSet<(i32, i32)> = HashSet::new();
    for u in (-30..=230).step_by(20) {
        for v in (-10..=35).step_by(10) {
            let [x, z] = ferry_xz(u as f64 * s, v as f64 * s);
            keys.insert(eo_street::tile_key(x, z));
        }
    }

    let mut cafes = vec![];
    let mut teal_lamps = vec![];
    let mut core_black_lamps = vec![];
    let mut grates = vec![];
    let mut corridor_trees = vec![];
    let mut corridor_basins = vec![];
    let mut lamp_light_bases: HashSet<[u64; 3]> = HashSet::new();

    for key in &keys {
        let tp = w.plan_tile(*key);
        for l in &tp.lights {
            lamp_light_bases.insert(l.base.map(f64::to_bits));
        }
        for p in &tp.props {
            let (u, v) = ferry_uv(p.pos[0], p.pos[2]);
            let (us, vs) = (u / s, v / s);
            match p.model {
                Model::FerryCafePatio => cafes.push((*p, us, vs)),
                Model::LampEmbarcadero if (-10.0..=210.0).contains(&us) && vs < 25.5 => {
                    teal_lamps.push((*p, us, vs));
                }
                Model::LampHistoric if (-6.0..=202.0).contains(&us) && vs < 25.5 => {
                    core_black_lamps.push((*p, us, vs));
                }
                Model::EmbarcaderoTreeGrate => grates.push((*p, us, vs)),
                Model::Tree if (-10.0..=210.0).contains(&us) && (12.0..=24.0).contains(&vs) => {
                    corridor_trees.push((*p, us, vs));
                }
                Model::TreeBasin if (-10.0..=210.0).contains(&us) && (12.0..=24.0).contains(&vs) => {
                    corridor_basins.push((*p, us, vs));
                }
                _ => {}
            }
        }
    }

    // Pin ③: zero ground plants on Ferry Building plaza / bayside promenade apron.
    let [x0, z0] = ferry_xz(-20.0 * s, 25.0 * s);
    let [x1, z1] = ferry_xz(220.0 * s, -10.0 * s);
    let gps = w.ground_plants_in(x0.min(x1) - 30.0, z0.min(z1) - 30.0, x0.max(x1) + 30.0, z0.max(z1) + 30.0);
    let plaza_weeds: Vec<_> = gps
        .iter()
        .filter(|g| {
            let (u, v) = ferry_uv(g.pos[0], g.pos[2]);
            (-15.0..=215.0).contains(&(u / s)) && (-5.0..=22.0).contains(&(v / s))
        })
        .collect();
    assert_eq!(plaza_weeds.len(), 0, "Pin ③: expected 0 weeds/bushes on Ferry Building plaza/promenade, got {}", plaza_weeds.len());

    // Pin ④: 10 seamless south-arcade café patios clear of the central pavilion.
    cafes.sort_by(|a, b| a.1.total_cmp(&b.1));
    assert_eq!(cafes.len(), CAFE_BAY_U_SURVEYED.len(), "Pin ④: expected {} café bays, got {}", CAFE_BAY_U_SURVEYED.len(), cafes.len());
    let expected_yaw = ferry_facade_yaw();
    for (i, (p, us, vs)) in cafes.iter().enumerate() {
        assert!((*us >= 148.0 && *us <= 194.0), "Pin ④: café bay {i} u={us:.2} out of south-wing arcade span");
        assert!((*vs - 2.60).abs() < 0.05, "Pin ④: café bay {i} v={vs:.2}");
        assert!((p.yaw - expected_yaw).abs() < 1e-6, "Pin ④: café bay {i} yaw mismatch");
        assert_eq!(p.scale, [1.0, 1.0, 1.0]);
        assert!(!w.street.buildings.contains(p.pos[0], p.pos[2]), "Pin ④: café bay {i} inside building");
        if i > 0 {
            let gap = (p.pos[0] - cafes[i - 1].0.pos[0]).hypot(p.pos[2] - cafes[i - 1].0.pos[2]);
            assert!((gap - CAFE_BAY_PITCH_M * s).abs() < 0.02, "Pin ④: bay {i} spacing {gap:.3} m != 4.20 m");
        }
    }

    // Pin ⑤: historic SF teal double-globe Embarcadero streetlamps + luminaires.
    teal_lamps.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("teal lamps u: {:?}", teal_lamps.iter().map(|(_, u, v)| (format!("{u:.1}"), format!("{v:.2}"))).collect::<Vec<_>>());
    println!("tree grates u: {:?}", grates.iter().map(|(_, u, v)| (format!("{u:.1}"), format!("{v:.2}"))).collect::<Vec<_>>());
    assert!(core_black_lamps.is_empty(), "Pin ⑤: found {} leftover black LampHistoric poles in Ferry core", core_black_lamps.len());
    assert_eq!(teal_lamps.len(), PROMENADE_LAMP_U_SURVEYED.len(), "Pin ⑤: expected {} teal lamps, got {}", PROMENADE_LAMP_U_SURVEYED.len(), teal_lamps.len());
    for (p, us, vs) in &teal_lamps {
        assert_eq!(p.scale, [1.0, 1.0, 1.0]);
        assert!(lamp_light_bases.contains(&p.pos.map(f64::to_bits)), "Pin ⑤: teal lamp at u={us:.1} v={vs:.2} missing LampLight");
        assert!(w.roadway.hit(p.pos[0], p.pos[2], 0.25).is_none(), "Pin ⑤: teal lamp at u={us:.1} encroaches on roadway");
        let gy = w.ground(p.pos[0], p.pos[2]);
        assert!((p.pos[1] - gy).abs() < 0.02, "Pin ⑤: teal lamp y={:.3} vs ground={gy:.3}", p.pos[1]);
    }

    // Pin ⑥: curb-side London plane trees + flush circular cast-iron tree grates (no rectangular TreeBasins).
    grates.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(grates.len(), PROMENADE_TREE_U_SURVEYED.len(), "Pin ⑥: expected {} tree grates, got {}", PROMENADE_TREE_U_SURVEYED.len(), grates.len());
    assert_eq!(corridor_trees.len(), grates.len(), "Pin ⑥: expected 1 London plane tree per grate");
    for (g, us, vs) in &grates {
        assert_eq!(g.scale, [1.0, 1.0, 1.0]);
        let gy = w.ground(g.pos[0], g.pos[2]);
        assert!((g.pos[1] - gy).abs() < 0.02, "Pin ⑥: grate at u={us:.1} y={:.3} vs ground={gy:.3}", g.pos[1]);
        assert!(w.roadway.hit(g.pos[0], g.pos[2], 0.80).is_none(), "Pin ⑥: grate at u={us:.1} v={vs:.2} encroaches on roadway");
        let matched = corridor_trees
            .iter()
            .find(|(t, _, _)| (t.pos[0] - g.pos[0]).hypot(t.pos[2] - g.pos[2]) < 0.05)
            .unwrap_or_else(|| panic!("Pin ⑥: grate at u={us:.1} has no matching London plane tree"));
        let (_, slot) = eo_props::arbor::untag_variant(matched.0.variant);
        assert!(slot.is_some_and(|sl| sl / eo_props::arbor::VARIANTS == eo_props::arbor::Taxon::LondonPlane as usize), "Pin ⑥: tree at u={us:.1} must be Arbor LondonPlane");
        assert!(
            corridor_basins.iter().all(|(b, _, _)| (b.pos[0] - g.pos[0]).hypot(b.pos[2] - g.pos[2]) > 0.75),
            "Pin ⑥: rectangular TreeBasin overlaps circular cast-iron grate at u={us:.1}"
        );
        for (l, lu, _) in &teal_lamps {
            let d = (l.pos[0] - g.pos[0]).hypot(l.pos[2] - g.pos[2]);
            assert!(d >= 3.0, "Pin ⑤/⑥: lamp u={lu:.1} too close ({d:.2} m) to grate u={us:.1}");
        }
    }

    println!(
        "Embarcadero Ferry Building verified: {} weeds (0), {} café patios, {} teal double-globe lamps, {} London plane trees + {} circular cast-iron grates",
        plaza_weeds.len(),
        cafes.len(),
        teal_lamps.len(),
        corridor_trees.len(),
        grates.len(),
    );

    // Round 2 framing verification:
    // 1. From exact-match camera (2314.8, 4.0, -1826.8, heading 324.4° NW), the hero teal
    //    double-globe lamp (~194 m) stands unobstructed in front of the curb-side London plane
    //    avenue, and the nearest London plane tree stands strictly LEFT of the lamp pole with
    //    its canopy leaving the Ferry Building clock tower (-10.8° right) completely clear.
    let cam_2761 = [2314.8 * s, -1826.8 * s];
    let hdg = 324.4_f64.to_radians();
    let fwd = [hdg.sin(), -hdg.cos()]; // +X east, -Z north
    let left = [fwd[1], -fwd[0]]; // SW (-X, +Z) = left of NW view
    let angle_left_deg = |p: [f64; 3]| {
        let dx = p[0] - cam_2761[0];
        let dz = p[2] - cam_2761[1];
        let f = dx * fwd[0] + dz * fwd[1];
        let l = dx * left[0] + dz * left[1];
        (l.atan2(f).to_degrees(), f / s)
    };
    let (fg_grate, fg_u, _) = grates.first().expect("foreground grate");
    let (hero_lamp, hero_u, _) = teal_lamps.first().expect("hero lamp");
    let (tree_deg, tree_dist) = angle_left_deg(fg_grate.pos);
    let (lamp_deg, lamp_dist) = angle_left_deg(hero_lamp.pos);
    println!("emb_2761 framing: hero_lamp u={hero_u:.1} ({lamp_deg:+.2}° left @ {lamp_dist:.1} m), fg_tree u={fg_u:.1} ({tree_deg:+.2}° left @ {tree_dist:.1} m)");
    assert!(
        tree_deg > lamp_deg && tree_dist > lamp_dist + 3.0,
        "nearest London plane ({tree_deg:+.2}° left @ {tree_dist:.1} m) must stand left of and behind hero teal lamp ({lamp_deg:+.2}° left @ {lamp_dist:.1} m)"
    );

    // 2. From Card 5 camera (2263.9, 4.0, -1893.0), nearest foreground teal lamp stands >= 13.5 m
    //    away so both twin globes (4.97 m) and center finial (5.45 m) stay below the top edge.
    let cam_c5 = [2263.9 * s, -1893.0 * s];
    let min_c5_dist = teal_lamps
        .iter()
        .map(|(l, _, _)| (l.pos[0] - cam_c5[0]).hypot(l.pos[2] - cam_c5[1]) / s)
        .fold(f64::INFINITY, f64::min);
    println!("card5 nearest teal lamp distance: {min_c5_dist:.2} m");
    assert!(min_c5_dist >= 13.5, "Card 5 foreground teal lamp too close ({min_c5_dist:.2} m < 13.5 m); twin globes would clip top frame edge");

    // Non-vegetation everyday promenade life props (`WasteBin`, `BikeRack`, `SandwichBoard`, `NewsBox`)
    // placed by `plan_tile_cafes`: grounded cleanly, zero building/roadway/café overlap, zero vegetation.
    let mut extra_keys = keys.clone();
    for u in (100..=140).step_by(20) {
        let [x, z] = ferry_xz(u as f64 * s, 55.0 * s);
        extra_keys.insert(eo_street::tile_key(x, z));
    }
    let mut matched_stations = 0usize;
    for st in &embarcadero_props::PROMENADE_FURNITURE_STATIONS {
        assert!(
            matches!(st.model, Model::WasteBin | Model::BikeRack | Model::SandwichBoard | Model::NewsBox),
            "promenade everyday furniture must remain strictly non-vegetation"
        );
        let [sx, sz] = ferry_xz(st.u_surveyed * s, st.v_surveyed * s);
        let tk = eo_street::tile_key(sx, sz);
        let tp = w.plan_tile(tk);
        let hit = tp.props.iter().find(|p| p.model == st.model && (p.pos[0] - sx).hypot(p.pos[2] - sz) < 0.05);
        let p = hit.unwrap_or_else(|| panic!("missing promenade {:?} at u={:.1} v={:.2}", st.model, st.u_surveyed, st.v_surveyed));
        let expect_y = w.street.paved_at(sx, sz).unwrap_or_else(|| w.street.ground(sx, sz) + w.street.o.footway_lift);
        assert!((p.pos[1] - expect_y).abs() < 0.01, "{:?} at u={:.1} floating/sunk: y={:.3} vs {expect_y:.3}", st.model, st.u_surveyed, p.pos[1]);
        assert!(!w.street.buildings.contains(p.pos[0], p.pos[2]), "{:?} inside building", st.model);
        assert!(w.roadway.hit(p.pos[0], p.pos[2], 0.25).is_none(), "{:?} encroaches on roadway", st.model);
        // Must never clip inside south-wing café patios (`u = 149.3..191.3, v = 1.25..3.78`).
        let inside_cafe = (149.3..=191.3).contains(&st.u_surveyed) && (1.25..=3.78).contains(&st.v_surveyed);
        assert!(!inside_cafe, "{:?} at u={:.1} v={:.2} clips café patio", st.model, st.u_surveyed, st.v_surveyed);
        matched_stations += 1;
    }
    assert_eq!(matched_stations, embarcadero_props::PROMENADE_FURNITURE_STATIONS.len());

    embarcadero_props::set_enabled(None);
    eo_props::arbor::set_enabled(false);
    eo_props::basins::set_tree_basins(false);
    eo_props::ground_plants::set_switches(0);
    eo_props::furniture::set_tree_keep(false);
    eo_props::furniture::set_tree_sizes(false);
    eo_props::furniture::set_tree_species(false);
    eo_props::furniture::set_species_table(false);
}
