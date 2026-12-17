//! fleet-v4 (`--fleet-v4`): ten fleet-v3 bodies rebuilt with photoreal detail
//! (public/assets/vehicles/fleet-v4, scripts/assets/enhance-vehicles). Off,
//! the catalogue and the library are exactly as before and no fleet-v4 file
//! is read; on, each fleet-v4 body draws from its own files and nothing else
//! changes: the same catalogue slot, footprint numbers and paint, the same
//! wheel pivots, driver door and rear lamps as its fleet-v3 namesake. Every
//! file verifies against the overlay's digest and the provenance beside it,
//! whose recipe digests are the committed build scripts'.

use std::collections::BTreeMap;

use eo_agents::catalog::{AgentsJs, read_verified};
use eo_agents::library::{CookOptions, Library, PeopleSource};
use eo_agents::vehicles::{CookedBody, LampColours, cook_body_opts, rear_lamp};

/// The tiers' triangle caps (scripts/assets/export-skill-vehicle-lods.py `CAPS`).
const CAPS: [u32; 3] = [147_000, 22_000, 6_000];

const BODIES: [&str; 10] = ["coupe", "compactSuv", "patrolSuv", "deliveryVan", "sedan", "sedanSport", "sedanLuxe", "compactHatch", "compactHatchCross", "compactHatchSport"];

fn root() -> std::path::PathBuf {
    eo_data::DataPaths::discover().expect("repository root").repo_root
}

#[test]
fn off_is_the_catalogue_as_before_and_on_changes_only_the_files() {
    let base = AgentsJs::load().expect("agents JS export");
    let off = AgentsJs::load_fleet(false).expect("catalogue without fleet-v4");
    assert_eq!(format!("{off:?}"), format!("{base:?}"), "--no-fleet-v4 must be the catalogue as loaded");
    let on = AgentsJs::load_fleet(true).expect("catalogue with fleet-v4");
    assert_eq!(on.vehicles.keys().collect::<Vec<_>>(), base.vehicles.keys().collect::<Vec<_>>(), "the same bodies");
    let mut swapped = vec![];
    for (id, b) in &on.vehicles {
        let was = &base.vehicles[id];
        assert_eq!((b.length_m, b.wheel_radius_m, &b.type_ids), (was.length_m, was.wheel_radius_m, &was.type_ids), "{id}: the catalogue slot");
        assert_eq!(b.lods.len(), was.lods.len(), "{id}");
        if b.lods.iter().zip(&was.lods).all(|(x, y)| (&x.url, &x.sha256, x.bytes) == (&y.url, &y.sha256, y.bytes)) {
            continue;
        }
        for (k, l) in b.lods.iter().enumerate() {
            assert_eq!(l.url, format!("/assets/vehicles/fleet-v4/{id}-lod{k}.glb"), "{id}: every level swapped, in order");
        }
        swapped.push(id.as_str());
    }
    swapped.sort();
    let mut want = BODIES.to_vec();
    want.sort();
    assert_eq!(swapped, want, "fleet-v4 holds exactly the finished bodies");
    // Everything but the bodies' files is as loaded.
    let strip = |js: &AgentsJs| format!("{:?}{:?}{:?}{:?}{:?}{:?}{:?}", js.traffic_kind_map, js.paint_sets, js.specs, js.hero_overlay, js.hero_lamp, js.crowd, js.sources);
    assert_eq!(strip(&on), strip(&base));
}

#[test]
fn every_fleet_v4_file_matches_its_provenance() {
    let root = root();
    let prov: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("public/assets/vehicles/fleet-v4/fleet-v4.provenance.json")).expect("fleet-v4 provenance")).expect("provenance JSON");
    let outputs = prov["outputs"].as_object().expect("outputs");
    let on = AgentsJs::load_fleet(true).expect("catalogue with fleet-v4");
    let mut n = 0;
    for id in BODIES {
        for (k, l) in on.vehicles[id].lods.iter().enumerate() {
            let key = l.url.trim_start_matches('/');
            let o = &outputs[key];
            assert_eq!((o["sha256"].as_str(), o["bytes"].as_u64()), (Some(l.sha256.as_str()), Some(l.bytes)), "{key}: overlay and provenance");
            assert_eq!(prov["bodies"][id]["lods"][k]["sha256"].as_str(), Some(l.sha256.as_str()), "{key}: the body's record");
            read_verified(&root, &l.asset()).unwrap_or_else(|e| panic!("{key}: {e:#}"));
            n += 1;
        }
        // Every body is rebuilt by the scripts the provenance names, with the digests that ran.
        assert_eq!(prov["bodies"][id]["reproducible"].as_bool(), Some(true), "{id}");
        let recipe = prov["bodies"][id]["recipeSha256"].as_object().unwrap_or_else(|| panic!("{id}: recipe"));
        for (script, digest) in recipe {
            let bytes = std::fs::read(root.join(script)).unwrap_or_else(|e| panic!("{id}: {script}: {e}"));
            assert_eq!(Some(eo_assets::glb::sha256_hex(&bytes).as_str()), digest.as_str(), "{id}: {script} is not the script that built it");
        }
    }
    assert_eq!(n, outputs.len(), "every output is a catalogue file");
}

/// Registration (CM8): a fleet-v4 body whose baked masks are not fetched is drawn without
/// them, with a note; with them it is drawn and leaves none; with wrong ones it is not drawn,
/// and says why. The masks' folder is the copy's `external/vehicle-masks`.
#[test]
fn a_fleet_v4_body_draws_without_its_masks_and_refuses_wrong_ones() {
    use eo_agents::automotive::masks::{self, Masks};
    if std::env::var_os(eo_data::external::VEHICLE_MASKS.env).is_some_and(|v| !v.is_empty()) {
        eprintln!("{} is set: the copy's masks' folder would not be read; skipped", eo_data::external::VEHICLE_MASKS.env);
        return;
    }
    let root = root();
    let mut js = AgentsJs::load_fleet(true).expect("catalogue with fleet-v4");
    js.vehicles.retain(|id, _| id == "sedan");
    let copy = std::env::temp_dir().join(format!("eo-agents-cm8-masks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&copy);
    std::fs::create_dir_all(copy.join("public/assets/vehicles/fleet-v4")).unwrap();
    for l in &js.vehicles["sedan"].lods {
        let rel = l.url.trim_start_matches('/');
        std::fs::copy(root.join("public").join(rel), copy.join("public").join(rel)).unwrap();
    }
    let cook = || {
        let opts = CookOptions { fleet_v4: true, ..Default::default() };
        eo_agents::library::cook_opts(&copy, &js, &PeopleSource::Off, &eo_agents::motion::MotionRoots::default(), opts).expect("library")
    };
    // Nothing fetched: drawn, with one masks note and nothing blocked (the copy has no cages
    // or tread maps either: their notes are the CM11 and CM7 tests').
    let masks_notes = |l: &eo_agents::library::Library| l.meta.vehicle_notes.iter().filter(|n| n.starts_with("masks")).cloned().collect::<Vec<_>>();
    let without = cook();
    assert!(without.model("sedan").is_some(), "{:?}", without.meta.missing);
    assert!(without.meta.missing.is_empty(), "{:?}", without.meta.missing);
    assert_eq!(masks_notes(&without).len(), 1, "{:?}", without.meta.vehicle_notes);
    assert!(masks_notes(&without)[0].starts_with("masks not fetched: /assets/vehicles/fleet-v4/sedan-lod0.glb"));
    assert!(
        without.meta.vehicle_notes.iter().any(|n| n.starts_with("treads not fetched: the passenger tyres of 1 body are")),
        "{:?}",
        without.meta.vehicle_notes
    );
    let Some(fetched) = masks::root(&root).filter(|r| r.join("fleet-v4/sedan-lod0.masks.png").is_file() && r.join("fleet-v4/coupe-lod0.masks.png").is_file()) else {
        std::fs::remove_dir_all(&copy).ok();
        eprintln!("vehicle masks are not fetched in this checkout; the present and wrong cases skipped");
        return;
    };
    let list = Masks::compiled().unwrap();
    let to = copy.join("external/vehicle-masks");
    let place = |src: &masks::MaskFile, dst: &masks::MaskFile| {
        let d = dst.at(&to).unwrap();
        std::fs::create_dir_all(d.parent().unwrap()).unwrap();
        std::fs::copy(src.at(&fetched).unwrap(), d).unwrap();
    };
    let mine = &list.bodies[&js.vehicles["sedan"].lods[0].url];
    let theirs = &list.bodies["/assets/vehicles/fleet-v4/coupe-lod0.glb"];
    // Fetched: drawn, no note.
    place(&mine.maps, &mine.maps);
    place(&mine.uv, &mine.uv);
    let with = cook();
    assert!(with.model("sedan").is_some(), "{:?}", with.meta.missing);
    assert!(with.meta.missing.is_empty() && masks_notes(&with).is_empty(), "{:?} {:?}", with.meta.missing, with.meta.vehicle_notes);
    // The coupe's masks under the sedan's names: not drawn, blocked with the reason.
    place(&theirs.maps, &mine.maps);
    place(&theirs.uv, &mine.uv);
    let wrong = cook();
    std::fs::remove_dir_all(&copy).ok();
    assert!(wrong.model("sedan").is_none(), "drawn with another body's masks");
    assert!(
        wrong.meta.missing.iter().any(|m| m.contains("Vehicle registration blocked") && m.contains("/assets/vehicles/fleet-v4/sedan-lod0.glb")),
        "{:?}",
        wrong.meta.missing
    );
    assert!(masks_notes(&wrong).is_empty(), "{:?}", wrong.meta.vehicle_notes);
}

/// Registration (CM11): a fleet-v4 body whose crash cages are not fetched is drawn undented,
/// with a note; with them it is drawn and leaves none; with wrong ones it is not drawn, and
/// says why. The cages' folder is the copy's `external/vehicle-cages`.
#[test]
fn a_fleet_v4_body_draws_without_its_cages_and_refuses_wrong_ones() {
    use eo_agents::automotive::cages::{self, Cages};
    if std::env::var_os(eo_data::external::VEHICLE_CAGES.env).is_some_and(|v| !v.is_empty()) {
        eprintln!("{} is set: the copy's cages' folder would not be read; skipped", eo_data::external::VEHICLE_CAGES.env);
        return;
    }
    let root = root();
    let mut js = AgentsJs::load_fleet(true).expect("catalogue with fleet-v4");
    js.vehicles.retain(|id, _| id == "sedan");
    let copy = std::env::temp_dir().join(format!("eo-agents-cm11-cages-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&copy);
    std::fs::create_dir_all(copy.join("public/assets/vehicles/fleet-v4")).unwrap();
    for l in &js.vehicles["sedan"].lods {
        let rel = l.url.trim_start_matches('/');
        std::fs::copy(root.join("public").join(rel), copy.join("public").join(rel)).unwrap();
    }
    let cook = || {
        let opts = CookOptions { fleet_v4: true, ..Default::default() };
        eo_agents::library::cook_opts(&copy, &js, &PeopleSource::Off, &eo_agents::motion::MotionRoots::default(), opts).expect("library")
    };
    let cages_notes = |l: &eo_agents::library::Library| l.meta.vehicle_notes.iter().filter(|n| n.starts_with("cages")).cloned().collect::<Vec<_>>();
    // Nothing fetched: drawn, with one cages note and nothing blocked.
    let without = cook();
    assert!(without.model("sedan").is_some(), "{:?}", without.meta.missing);
    assert!(without.meta.missing.is_empty(), "{:?}", without.meta.missing);
    assert_eq!(cages_notes(&without).len(), 1, "{:?}", without.meta.vehicle_notes);
    assert!(cages_notes(&without)[0].starts_with("cages not fetched: /assets/vehicles/fleet-v4/sedan-lod0.glb"));
    let list = Cages::compiled().unwrap();
    let Some(fetched) = cages::root(&root).filter(|r| list.bodies.values().flat_map(|b| &b.lods).all(|f| f.at(r).is_some_and(|p| p.is_file()))) else {
        std::fs::remove_dir_all(&copy).ok();
        eprintln!("vehicle cages are not fetched in this checkout; the present and wrong cases skipped");
        return;
    };
    let to = copy.join("external/vehicle-cages");
    let place = |src: &cages::CageFile, dst: &cages::CageFile| {
        let d = dst.at(&to).unwrap();
        std::fs::create_dir_all(d.parent().unwrap()).unwrap();
        std::fs::copy(src.at(&fetched).unwrap(), d).unwrap();
    };
    let mine = &list.bodies[&js.vehicles["sedan"].lods[0].url];
    let theirs = &list.bodies["/assets/vehicles/fleet-v4/coupe-lod0.glb"];
    // Fetched: drawn, no note.
    for f in &mine.lods {
        place(f, f);
    }
    let with = cook();
    assert!(with.model("sedan").is_some(), "{:?}", with.meta.missing);
    assert!(with.meta.missing.is_empty() && cages_notes(&with).is_empty(), "{:?} {:?}", with.meta.missing, with.meta.vehicle_notes);
    // The coupe's cages under the sedan's names: not drawn, blocked with the reason.
    for (t, m) in theirs.lods.iter().zip(&mine.lods) {
        place(t, m);
    }
    let wrong = cook();
    std::fs::remove_dir_all(&copy).ok();
    assert!(wrong.model("sedan").is_none(), "drawn with another body's cages");
    assert!(
        wrong.meta.missing.iter().any(|m| m.contains("Vehicle registration blocked") && m.contains("build_cages.py")),
        "{:?}",
        wrong.meta.missing
    );
    assert!(cages_notes(&wrong).is_empty(), "{:?}", wrong.meta.vehicle_notes);
}

fn cook(root: &std::path::Path, js: &AgentsJs, id: &str, k: usize) -> CookedBody {
    let l = &js.vehicles[id].lods[k];
    let bytes = read_verified(root, &l.asset()).unwrap_or_else(|e| panic!("{}: {e:#}", l.url));
    cook_body_opts(&bytes, &LampColours::from_js(js), true, true).unwrap_or_else(|e| panic!("{}: {e:#}", l.url))
}

fn has_rear_lamp(b: &CookedBody) -> bool {
    let parts = b.opaque.iter().chain(&b.glass).map(|&i| {
        let v = &b.vertices[i as usize];
        (v, b.materials[(v.tag & 0xffff) as usize].flags)
    });
    rear_lamp(parts, (b.min[2] + b.max[2]) / 2.0).is_some()
}

#[test]
fn fleet_v4_bodies_keep_their_rig_and_tier_caps() {
    let root = root();
    let v3 = AgentsJs::load().expect("agents JS export");
    let v4 = AgentsJs::load_fleet(true).expect("catalogue with fleet-v4");
    for id in BODIES {
        let old = cook(&root, &v3, id, 0);
        for k in 0..3 {
            let new = cook(&root, &v4, id, k);
            let was = cook(&root, &v3, id, k);
            println!("{id} LOD {k}: {} -> {} triangles, {} -> {} vertices, {} -> {} materials", was.triangles, new.triangles, was.vertices.len(), new.vertices.len(), was.materials.len(), new.materials.len());
            assert!(new.triangles <= CAPS[k], "{id} LOD {k}: {} triangles over the cap {}", new.triangles, CAPS[k]);
            assert!(new.min[1] > -0.02, "{id} LOD {k}: below the ground ({})", new.min[1]);
            // the same wheels, where fleet-v3's are (the rig the traffic and the player drive).
            for (w, (a, b)) in new.pivots.iter().zip(&old.pivots).enumerate() {
                let (a, b) = (a.unwrap_or_else(|| panic!("{id} LOD {k}: no wheel {w}")), b.expect("fleet-v3 wheel"));
                let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                assert!(d < 0.01, "{id} LOD {k}: wheel {w} moved {d:.3} m");
            }
            // the driver's door and the rear lamps whenever fleet-v3's body has them.
            assert_eq!(new.driver_door.is_some(), old.driver_door.is_some(), "{id} LOD {k}: driver door");
            if k == 0 {
                assert_eq!(has_rear_lamp(&new), has_rear_lamp(&old), "{id}: rear lamps");
            }
            let roles: Vec<u32> = new.materials.iter().map(|m| eo_agents::vehicles::role_of_flags(m.flags)).collect();
            for want in [eo_agents::vehicles::ROLE_GLASS, eo_agents::vehicles::ROLE_TYRE, eo_agents::vehicles::ROLE_PLATE] {
                assert!(roles.contains(&want), "{id} LOD {k}: no material of role {want} ({:?})", new.material_names);
            }
            // the paint the instance colour reads, where fleet-v3's body has it (a livery body has none).
            let paint = |b: &CookedBody| b.opaque.iter().any(|&i| b.materials[(b.vertices[i as usize].tag & 0xffff) as usize].flags & eo_agents::M_PAINT != 0);
            assert_eq!(paint(&new), paint(&was), "{id} LOD {k}: paint");
        }
    }
}

#[test]
fn the_library_draws_fleet_v4_only_with_the_switch() {
    let root = root();
    let off = Library::load_opts(&root, None, &PeopleSource::Off, CookOptions::default()).expect("library");
    let on = Library::load_opts(&root, None, &PeopleSource::Off, CookOptions { fleet_v4: true, ..Default::default() }).expect("library with fleet-v4");
    // (a body kept outside the repository is missing either way)
    assert_eq!(on.meta.missing, off.meta.missing, "fleet-v4 files missing");
    assert!(!on.meta.missing.iter().any(|m| m.contains("fleet-v4")), "{:?}", on.meta.missing);
    assert_eq!(on.meta.vehicle_models.keys().collect::<Vec<_>>(), off.meta.vehicle_models.keys().collect::<Vec<_>>(), "the same bodies drawn");
    let tris = |lib: &Library, id: &str| -> Vec<u32> {
        let m = lib.model(id).expect("body");
        lib.models[m as usize].meshes.iter().map(|&mesh| lib.triangles(mesh)).collect()
    };
    let mut changed = BTreeMap::new();
    for id in off.meta.vehicle_models.keys() {
        let (a, b) = (tris(&off, id), tris(&on, id));
        if a != b {
            changed.insert(id.as_str(), (a, b));
        }
    }
    for (id, (a, b)) in &changed {
        println!("{id}: LOD triangles {a:?} -> {b:?}");
    }
    let mut want = BODIES.to_vec();
    want.sort();
    assert_eq!(changed.keys().copied().collect::<Vec<_>>(), want, "only the fleet-v4 bodies change");
}
