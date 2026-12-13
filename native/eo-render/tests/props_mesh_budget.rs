//! The play look's props library within the cull pass's mesh limit (props.rs `PROP_MESH_MAX`).
//!
//! It cooks every optional model the play look's library can hold (eo-app props.rs, the props
//! loader): the ez trees with each species' own distant forms (`--species-lod`), the sign
//! atlases and the SFMTA sign models, the overhead, the moored boats, the signal poles with
//! their lamps and far arms, the district lights, the stand-ins for this checkout's absent
//! GLBs, every rear-yard part (`--yard-detail`), the arbor trees with their leaf pipeline
//! (`--arbor`, `--leaf-pbr`), every ground plant (`--basin-plants` .. `--wall-ivy`) and Golden
//! Gate Park's plants and birds (on in the play look since 2026-12-08), and counts its meshes:
//! the play look's library or more. Each feature's own test checks its meshes against the
//! library without it; only this one adds them all up, so a feature that fits alone but not
//! with the others fails here, not in the frame (past the cap `PropsGpu::new` takes the
//! `offsets_large` scan, one thread a view: about 0.45 ms more in each cull pass, city-wide).
//!
//! On 2026-11-29 eo-app's play-look captures of the integration logged 727 meshes before the
//! arbor trees (+216) and the ground plants (+230): 1173 together, over the cap of 1024 then.
//! This test, with every optional part on, counts 766 before them and 1212 with them. On
//! 2026-12-08 the park's plants took eo-app's library to 1294, past the cap of 1280 then;
//! this test counted 1190 without the park and 1272 with it (it leaves out a few of eo-app's
//! optional models), so keep the cap well clear of its count. On 2026-12-09 the rear yards
//! went on through their setter (the `EO_YARD_DETAIL` variable this test set had been read by
//! nothing since the typed setters replaced it): 1269 without the park, 1351 with it.
use eo_render::props_lib::PropLibrary;
use eo_render::props_lib2::{self as lib2, LibExtras};

/// The ground plants' and the rear yards' switches (`eo_props::ground_plants::set_switches`,
/// `eo_props::yards::set_enabled`) are process-wide: a test of this binary that sets them
/// holds this lock (`veg_family.rs` cooks them too).
pub static PROPS_LIBRARY_SWITCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn the_play_look_library_fits_the_mesh_cap() {
    let _switches = PROPS_LIBRARY_SWITCHES.lock().unwrap_or_else(|e| e.into_inner());
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let js = eo_props::JsProps::load().unwrap();
    let ca = eo_data::CaStandards::load(&paths).unwrap();
    let lens = ca.metric_key("signal-lens-size", "circularNewFaces").unwrap();
    let dome = lib2::dome_standards(&ca).unwrap();
    let cache = eo_assets::default_cache_dir();
    let ez = eo_props::eztree::cook_all(Some(&cache)).unwrap();
    let fonts = eo_props::sign_atlas::Fonts::system().unwrap();
    let (signs, _) = eo_props::sign_atlas::load_or_cook(&cache, &js, &fonts, &[], eo_props::sign_atlas::SIGN_FALLBACK_STREETS).unwrap();
    let overhead = eo_props::overhead::OverheadJs::load().unwrap();
    let bodies = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
    let sign_models = eo_props::sign_models::load(&paths.repo_root, &js.signs.faces).unwrap();
    let poles = eo_props::signal_poles::load(&paths.repo_root).unwrap();
    let arbor = eo_props::arbor::cook_all(Some(&cache)).unwrap();
    let base = LibExtras {
        ez: Some(&ez),
        signs: Some(&signs),
        overhead: Some(&overhead),
        stand_ins: true,
        tree_crowns: false,
        species_lod: true,
        boats: Some(&bodies),
        luminaires: true,
        sign_models: Some(&sign_models),
        signal_poles: Some(&poles),
        name_signs: None,
        pole_lamps: true,
        rising_arm_far: true,
        arbor: None,
        leaf_pbr: false,
        tree_impostors: false,
        ..Default::default()
    };
    let with_arbor = LibExtras { arbor: Some(&arbor), leaf_pbr: true, ..base };
    // the rear yards as the play look turns them on (eo-app play.rs `PlayGlobals::apply`,
    // `eo_props::yards::set_enabled`), on for each cook only
    let meshes = |x: &LibExtras, plants: u32| {
        eo_props::yards::set_enabled(true);
        eo_props::ground_plants::set_switches(plants);
        let n = PropLibrary::cook_full(&paths.repo_root, &js, lens, x, dome).unwrap().meshes.len() as u32;
        eo_props::ground_plants::set_switches(0);
        eo_props::yards::set_enabled(false);
        n
    };
    let all = eo_props::ground_plants::ALL;
    let (before, arbor_only, plants_only, play) = (meshes(&base, 0), meshes(&with_arbor, 0), meshes(&base, all), meshes(&with_arbor, all));
    let cap = eo_render::props::PROP_MESH_MAX;
    println!("props library meshes: {before} before the arbor trees and the ground plants, +{} arbor, +{} ground plants, {play} in the play look (cap {cap})", arbor_only - before, plants_only - before);
    assert_eq!(play - before, (arbor_only - before) + (plants_only - before), "the arbor trees and the ground plants add their own meshes");
    // Golden Gate Park's plants and birds, as eo-app's props loader turns them on with the park
    // (the play look's: every park layer on).
    let with_park = LibExtras {
        bedding: true,
        bed_edges: true,
        cycle_verge: true,
        bank_flowers: true,
        polo_hedge: true,
        verge_life: true,
        turf_fibres: true,
        park_birds: true,
        ..with_arbor
    };
    let park_play = meshes(&with_park, all);
    println!("props library meshes: +{} Golden Gate Park, {park_play} in the play look with the park (cap {cap})", park_play - play);
    assert!(park_play > play, "the park adds its own meshes");
    assert!(park_play <= cap, "the play look's props library has {park_play} meshes, over the fast cull's {cap}: each cull pass takes the slow `offsets_large` scan");
}
