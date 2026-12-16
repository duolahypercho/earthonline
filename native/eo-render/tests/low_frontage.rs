//! `--low-frontage-floor` (off by default) at the south approach to the
//! Stockton Street Tunnel, where the corner building at Bush and Stockton
//! (OSM way 260175878, assessor parcel 0285001: three storeys, four ground
//! floor units) had its front chosen on Bush, over the portal, and stood on a
//! skirt wall six to nine metres tall above the Stockton walk its shopfronts
//! open onto. No GPU. The switch is a process-wide static: the test puts it
//! back as it found it.
//!
//! Off, the floor stands at the Bush walk and the front is the Bush edge. On,
//! the front is the Stockton edge and the floor stands within a step of the
//! Stockton walk; the McAlpin next door (already fronted on Stockton) and the
//! corner's neighbours up Bush keep their floors; no floor rises; off again
//! restores the corner's floor to the bit.

use eo_kit::city::KitCity;
use eo_render::kit::kit_floor;
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

/// The Stockton walk at the corner's south face: no lower than this under it (m).
const STOCKTON_WALK_MIN_M: f64 = 27.0;
/// ... and no higher (the Bush walk over the portal is ~37 m).
const STOCKTON_WALK_MAX_M: f64 = 32.0;
/// A floor "moved" by less than this is float noise.
const NOISE_M: f64 = 1e-6;

#[test]
fn low_frontage_floor_stands_the_tunnel_corner_on_stockton_and_off_restores_it() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = Arc::new(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings)));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let find = |id: &str| city.buildings.iter().position(|b| b.id == id).unwrap_or_else(|| panic!("building {id} not in the city"));
    let corner = find("260175878");
    let near: Vec<usize> = {
        let c = &kc.records[corner].polygon;
        let (cx, cz) = c.iter().fold((0.0, 0.0), |a, p| (a.0 + p.x, a.1 + p.z));
        let (cx, cz) = (cx / c.len() as f64, cz / c.len() as f64);
        (0..kc.records.len())
            .filter(|&i| i != corner && !kc.excluded.contains(&i) && kc.records[i].polygon.len() >= 3)
            .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 80.0 && (p.z - cz).abs() < 80.0))
            .collect()
    };
    assert!(near.len() > 10, "{} buildings round the corner", near.len());

    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            eo_render::low_frontage::set(self.0);
        }
    }
    let _restore = Restore(eo_render::low_frontage::on());
    eo_render::low_frontage::install(sw.clone(), &city);
    let read = |b: usize| {
        let (floor, fnd, front) = kit_floor(&kc, &sw, b as u32);
        (floor.y, fnd.bottom_y, front)
    };

    eo_render::low_frontage::set(false);
    let (off_floor, off_bottom, off_front) = read(corner);
    let off_front = off_front.expect("the corner has a street front");
    let off_near: Vec<f64> = near.iter().map(|&b| read(b).0).collect();
    assert!(off_front.u[0].abs() > off_front.u[1].abs(), "off, the front runs east-west (Bush): {off_front:?}");
    assert!(off_floor > STOCKTON_WALK_MAX_M, "off, the floor stands at the Bush walk: {off_floor:.2}");

    eo_render::low_frontage::set(true);
    let (on_floor, on_bottom, on_front) = read(corner);
    let on_front = on_front.expect("the corner still has a street front");
    eprintln!("corner floor off {off_floor:.2} (bottom {off_bottom:.2}, front {off_front:?}); on {on_floor:.2} (bottom {on_bottom:.2}, front {on_front:?})");
    assert!(on_front.u[1].abs() > on_front.u[0].abs(), "on, the front runs north-south (Stockton): {on_front:?}");
    assert!(on_front.n[0] > 0.5, "on, the front faces east, onto Stockton: {on_front:?}");
    assert!((STOCKTON_WALK_MIN_M..=STOCKTON_WALK_MAX_M).contains(&on_floor), "on, the floor stands at the Stockton walk: {on_floor:.2} (off {off_floor:.2})");
    assert!(off_floor - on_floor > 4.0, "on, the skirt under the floor is gone: floor {off_floor:.2} -> {on_floor:.2}");
    assert!(on_bottom <= off_bottom + 0.5, "the foundation still reaches the low ground: {off_bottom:.2} -> {on_bottom:.2}");
    for (k, &b) in near.iter().enumerate() {
        let f = read(b).0;
        assert!(f <= off_near[k] + NOISE_M, "building {} rose with the switch: {:.2} -> {f:.2}", city.buildings[b].id, off_near[k]);
    }
    // the Mc Alpin Apartments (OSM way 260175857, 427 Stockton), fronted on Stockton already, keeps its floor
    let mcalpin = find("260175857");
    let k = near.iter().position(|&b| b == mcalpin).expect("the Mc Alpin stands next door");
    assert!((read(mcalpin).0 - off_near[k]).abs() < NOISE_M, "the Mc Alpin keeps its floor");

    // The Masonic (OSM way 32947040, "1111 California Street") meets Taylor Street some nine
    // metres under its California front, and its lidar ground lies down there, but its address
    // puts its door on California: the address outranks the survey, so it keeps front and floor
    let masonic = find("32947040");
    eo_render::low_frontage::set(false);
    let (m_off, _, m_front_off) = read(masonic);
    eo_render::low_frontage::set(true);
    let (m_on, _, m_front_on) = read(masonic);
    assert_eq!(m_on.to_bits(), m_off.to_bits(), "the Masonic keeps its floor on California: {m_off:.2} -> {m_on:.2}");
    assert_eq!(m_front_on.map(|e| e.start), m_front_off.map(|e| e.start), "the Masonic keeps its California front");

    eo_render::low_frontage::set(false);
    let (again, _, front_again) = read(corner);
    assert_eq!(again.to_bits(), off_floor.to_bits(), "off again restores the floor");
    assert_eq!(front_again.map(|e| e.start), Some(off_front.start), "off again restores the front");
}
