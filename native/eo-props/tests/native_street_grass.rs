//! City placements, isolated from the legacy ground plant switches.
use eo_props::ground_plants as gp;

#[test]
fn native_street_grass_stays_on_soil_and_agrees_across_cells() {
    eo_props::basins::set_tree_basins(true);
    eo_landmarks::ground_cover::set_corridor_grass(true);
    gp::set_switches(gp::ALL);
    gp::set_native_grass(true);
    let paths = eo_data::DataPaths::discover().unwrap();
    let cover = eo_landmarks::ground_cover::GroundCover::load(&paths.repo_root).unwrap();
    eo_landmarks::ground_cover::install(std::sync::Arc::new(cover));
    let world = eo_props::load_world(&paths).unwrap();
    let species = gp::table();
    let mut kinds = std::collections::BTreeSet::new();
    let mut count = 0;
    // Stockton, Lower Market, Inner Sunset, Alamo Square and the Panhandle.
    for (x, z) in [(1088., -1344.), (2048., -1696.), (-3872., 2912.), (-1120., 224.), (-2816., 544.), (1776., -1472.), (-1088., 128.), (-2976., 576.)] {
        let select = |lo, hi| {
            world.ground_plants_in(lo, z - 32., hi, z + 32.).into_iter()
                .filter(|p| species[p.species as usize].form == gp::Form::Tuft)
                .collect::<Vec<_>>()
        };
        let all = select(x - 32., x + 32.);
        for (lo, hi) in [(x - 32., x), (x, x + 32.)] {
            let expected: Vec<_> = all.iter().copied().filter(|p| p.pos[0] >= lo && p.pos[0] < hi).collect();
            assert_eq!(select(lo, hi), expected);
        }
        let radius = |p: &gp::GroundPlant| {
            f64::from(species[p.species as usize].spread_m[1] * p.scale[0].max(p.scale[2])) * 0.5
        };
        for (i, p) in all.iter().enumerate() {
            let sp = &species[p.species as usize];
            assert!(sp.native_grass(), "{}", sp.id);
            kinds.insert(sp.latin.as_str());
            let [px, _, pz] = p.pos;
            if p.site == gp::Site::Crack {
                let cover = eo_landmarks::ground_cover::installed().unwrap();
                assert!(cover.tone_name_at(px, pz).is_some());
                assert!(!matches!(cover.tone_name_at(px, pz), Some("lotAsphalt" | "yardHard" | "court" | "water")));
                assert!(matches!(world.street.paved_layer_at(px, pz),
                    None | Some(eo_street::Layer::Ground | eo_street::Layer::Verge)));
                assert!(world.roadway.hit(px, pz, radius(p)).is_none());
            }
            for q in &all[..i] {
                assert!((px - q.pos[0]).hypot(pz - q.pos[2]) >= radius(p) + radius(q), "{p:?} overlaps {q:?}");
            }
        }
        if x == 2048.0 {
            assert!(all.iter().all(|p| p.site != gp::Site::Crack), "paved forecourt near the Ferry Building");
        }
        eprintln!("({x},{z}) {} native grass clumps", all.len());
        count += all.len();
    }
    assert_eq!(kinds, ["Danthonia californica", "Festuca rubra"].into());
    eprintln!("checked {count} clumps");
}
