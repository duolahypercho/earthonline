//! (`--market-brick`, eo-street `special_paving`) Market Street's footways
//! between The Embarcadero and Octavia Boulevard are laid in the surveyed red
//! brick (standards table `sidewalk-paving-sf-market-street`, HALS CA-164
//! p. 50): the runs between the two cross streets carry the brick tint with no
//! kerb distance, the runs past Octavia keep their concrete, no other street
//! changes, and no vertex moves (the switch is colour and shading only). Its
//! own test binary: the switch is process-wide (`options::set_market_brick`).

use eo_data::{City, DataPaths, ElevationGrid};
use eo_street::special_paving::{Extent, meets};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

fn world(brick: bool) -> Option<StreetWorld> {
    let paths = DataPaths::discover().ok()?;
    let city = City::load(&paths).ok()?;
    let elev = ElevationGrid::load(&paths).ok()?;
    let mut o = StreetOptions::load().unwrap();
    o.market_brick = brick;
    let lift = o.open_ground_lift;
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    Some(StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev), carpet_lift: lift }, BuildingIndex::new(rings)))
}

/// The run of `name` with a footway nearest the city point (x, z) (city metres, before the ground-plan scale).
fn nearest(w: &StreetWorld, name: &str, x: f64, z: f64) -> usize {
    let s = eo_data::groundscale::scale();
    let (x, z) = (x * s, z * s);
    (0..w.plan.entries.len())
        .filter(|&ei| w.city.segments[w.plan.entries[ei].road].street_name == name && w.plan.entries[ei].walks.iter().any(|&k| k > 0.0))
        .min_by(|&a, &b| {
            let d = |ei: usize| w.plan.entries[ei].points.iter().map(|p| (p[0] - x).hypot(p[1] - z)).fold(f64::MAX, f64::min);
            d(a).total_cmp(&d(b))
        })
        .unwrap()
}

#[test]
fn the_cited_extent_is_read_from_the_standards_table() {
    let ca = eo_data::CaStandards::bundled().unwrap();
    let e = Extent::load(&ca).unwrap();
    assert_eq!(e, Extent { street: "Market Street".into(), from: "The Embarcadero".into(), to: "Octavia Boulevard".into() });
}

#[test]
fn market_street_walks_are_brick_between_the_embarcadero_and_octavia() {
    let Some(on) = world(true) else { return };
    let Some(off) = world(false) else { return };
    let s = eo_data::groundscale::scale();
    // where the cross streets meet Market (city metres: Octavia's junction cluster, The Embarcadero past Steuart)
    let oct = meets(&on.city, "Market Street", "Octavia Boulevard").unwrap();
    assert!((oct[0] / s + 352.0).abs() < 20.0 && (oct[1] / s - 675.0).abs() < 20.0, "Octavia meets Market at {oct:?}");
    let emb = meets(&on.city, "Market Street", "The Embarcadero").unwrap();
    assert!(emb[0] / s > 2161.0 && emb[1] / s < -1819.0, "The Embarcadero meets Market past Steuart: {emb:?}");

    let brick: Vec<usize> = (0..on.plan.entries.len()).filter(|&ei| on.brick_walk(ei)).collect();
    assert!(brick.len() > 50, "{} brick runs", brick.len());
    for &ei in &brick {
        assert_eq!(on.city.segments[on.plan.entries[ei].road].street_name, "Market Street", "run {ei} is not on Market");
    }
    assert!((0..off.plan.entries.len()).all(|ei| !off.brick_walk(ei)), "off: no brick");
    // inside the extent: the Embarcadero station block (Davis to Spear), 4th to 5th, 9th; past Octavia: Church, Castro
    for (what, x, z) in [("Davis-Spear", 2010.0, -1672.0), ("4th-5th", 1092.0, -759.0), ("9th", 272.0, 55.0)] {
        assert!(on.brick_walk(nearest(&on, "Market Street", x, z)), "Market at {what} is brick");
    }
    for (what, x, z) in [("Church", -846.0, 1160.0), ("Castro", -1390.0, 1695.0)] {
        assert!(!on.brick_walk(nearest(&on, "Market Street", x, z)), "Market at {what} keeps its concrete");
    }

    // the Embarcadero station tile: the same geometry both ways; the brick walk's vertices
    // carry the brick tone with no kerb distance, every other vertex as with the switch off.
    let key = eo_street::tile_key(2010.0 * s, -1672.0 * s);
    let (a, b) = (on.tile_mesh(key), off.tile_mesh(key));
    assert_eq!(a.positions, b.positions, "no vertex moves");
    assert_eq!(a.indices, b.indices);
    assert_eq!(a.layers, b.layers);
    let m = eo_street::material::StreetMaterial::get();
    let warm = |c: u32| (c & 0xff) as i32 - ((c >> 16) & 0xff) as i32;
    let brick_tone = m.tint("plazaBrick");
    // the layers each vertex is drawn in (none: a walk quad's vertex whose faces were clipped away)
    let mut used: Vec<Vec<Layer>> = vec![vec![]; a.positions.len()];
    for (t, l) in a.layers.iter().enumerate() {
        for &i in &a.indices[3 * t..3 * t + 3] {
            used[i as usize].push(*l);
        }
    }
    let laid: Vec<usize> = (0..a.positions.len()).filter(|&i| a.colors[i] != b.colors[i]).collect();
    assert!(laid.iter().any(|&i| !used[i].is_empty()), "the station tile draws brick footway");
    for &i in &laid {
        assert!(used[i].iter().all(|l| *l == Layer::Sidewalk), "vertex {i} laid in brick is drawn only as footway: {:?}", used[i]);
        assert!(warm(a.colors[i]) > (brick_tone[0] as i32 - brick_tone[2] as i32) / 2, "vertex {i} brick-toned: {:#08x}", a.colors[i]);
        assert!(warm(b.colors[i]).abs() < 8, "vertex {i} was the grey walk: {:#08x}", b.colors[i]);
        assert_eq!(a.kerb[i], -1.0, "a laid walk has no kerb distance");
    }
    for i in (0..a.positions.len()).filter(|i| !laid.contains(i)) {
        assert_eq!(a.kerb[i].to_bits(), b.kerb[i].to_bits(), "vertex {i} off the brick walk: kerb distance unchanged");
    }
}
