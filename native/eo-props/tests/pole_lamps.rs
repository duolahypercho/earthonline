//! The streets lit from their utility poles. The walk stands no lamps on a distribution way
//! (`Furniture::lamp_spacing`): its timber poles carry the cobra heads, so each head has to be
//! a light of its own or the street is dark at night (35th Avenue in the Sunset was, with some
//! 5,000 other ways).
use eo_props::overhead::{self, COBRA_LENS_M, PoleKind};
use eo_props::{Model, PropsWorld};
use std::sync::Arc;

/// 35th Avenue at the spot the dark street was reported from (world x, z), and its way there.
const SPOT: [f64; 2] = [-6532.0, 2695.0];
const WAY: &str = "437541662";

/// The world, and the avenue's centre line there (one straight run, 3 degrees off the z axis).
fn world() -> (Arc<PropsWorld>, [[f64; 2]; 2]) {
    let paths = eo_data::DataPaths::discover().unwrap();
    let w = Arc::new(eo_props::load_world(&paths).unwrap());
    let city = eo_data::City::load(&paths).unwrap();
    crate::installing(|| w.install_furniture(&city.buildings)).unwrap();
    overhead::install(&w, overhead::DropBuilding::from_city(&city.buildings)).unwrap();
    let way = city.roads.iter().find(|r| r.id == WAY).unwrap();
    assert_eq!((way.name.as_str(), way.points64.len()), ("35th Avenue", 2));
    (w, [way.points64[0], way.points64[1]])
}

#[test]
fn a_utility_pole_street_is_lit_by_its_poles() {
    let (w, [a, b]) = world();
    let f = w.furniture();
    // metres off the avenue's centre line
    let off = |p: [f64; 3]| ((b[0] - a[0]) * (p[2] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])).abs() / (b[0] - a[0]).hypot(b[1] - a[1]);
    let c = eo_street::tile_key(SPOT[0], SPOT[1]);
    let (mut near, mut walk_lamps) = (vec![], 0);
    for dz in -1..=1 {
        for dx in -1..=1 {
            let key = (c.0 + dx, c.1 + dz);
            walk_lamps += w.plan_tile(key).lights.iter().filter(|l| off(l.pos) < 15.0).count();
            for p in overhead::plan_tile(&w, key).poles {
                let lamp = p.lamp(f);
                assert_eq!(lamp.is_some(), p.arm.is_some(), "{}: a lamp for every arm and only there", p.id);
                let Some(l) = lamp else { continue };
                assert_eq!(p.kind, PoleKind::Distribution);
                // the street light's own record, on this pole, at the arm's lens
                assert_eq!((l.kind, l.base), (Model::LampCobra, p.pos));
                assert!(l.intensity > 0.0 && l.range_m > 0.0 && l.source_lift_m > 0.0, "{}: {l:?}", p.id);
                let arm = p.arm.unwrap();
                let out = (l.pos[0] - arm.pos[0]).hypot(l.pos[2] - arm.pos[2]);
                assert!((out - COBRA_LENS_M[0]).abs() < 1e-9, "{}: the lens {out} m along its arm", p.id);
                assert!((7.0..9.0).contains(&(l.pos[1] - p.pos[1])), "{}: a residential mounting height", p.id);
                if off(p.pos) < 15.0 && p.id.contains(WAY) {
                    // over the street, not over the houses behind the pole
                    assert!(off(l.pos) < off(p.pos) - 1.0, "{}: the arm points at the avenue", p.id);
                    near.push(l.pos[2]);
                }
            }
        }
    }
    near.sort_by(f64::total_cmp);
    eprintln!("35th Avenue, 3 x 3 tiles: {} pole lamps, {walk_lamps} from the walk, at z {near:.0?}", near.len());
    assert_eq!(walk_lamps, 0, "the walk leaves this street to its poles");
    // 384 m of avenue at the planner's 31.3 m spacing, less its junctions
    assert!(near.len() >= 8, "35th Avenue has only {} lamps", near.len());
}
