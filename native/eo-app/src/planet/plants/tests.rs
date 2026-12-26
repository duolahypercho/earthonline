use super::*;
use serde_json::Value;

/// A made-up block at a survey origin: a building, a road with a width, a road
/// outline, a parking stall, and trees in each of them and beside them.
fn extract(lat: f64, lon: f64, species: &str) -> (Vec<u8>, LocalFrame) {
    let frame = LocalFrame::at(GeoPos::new(lat, lon, 0.).unwrap());
    let mut elements: Vec<Value> = Vec::new();
    let mut id = 100u64;
    let mut node = |elements: &mut Vec<Value>, x: f64, z: f64, tags: Value| {
        id += 1;
        let p = frame.world([x, 0., z]).geodetic().unwrap();
        elements.push(json!({"type":"node","id":id,"lat":p.lat(),"lon":p.lon(),"tags":tags}));
        id
    };
    let mut ways = Vec::new();
    let mut way = 1u64;
    let mut add = |elements: &mut Vec<Value>, node: &mut dyn FnMut(&mut Vec<Value>, f64, f64, Value) -> u64, points: &[[f64; 2]], closed: bool, tags: Value| {
        let mut nodes: Vec<u64> = points.iter().map(|p| node(elements, p[0], p[1], json!({}))).collect();
        if closed {
            nodes.push(nodes[0]);
        }
        way += 1;
        ways.push(json!({"type":"way","id":way,"nodes":nodes,"tags":tags}));
    };
    let square = |x: f64, z: f64, r: f64| [[x - r, z - r], [x + r, z - r], [x + r, z + r], [x - r, z + r]];
    add(&mut elements, &mut node, &square(0., 0., 5.), true, json!({"building":"yes"}));
    add(&mut elements, &mut node, &[[-40., 20.], [40., 20.]], false, json!({"highway":"residential","width":"8"}));
    add(&mut elements, &mut node, &square(30., -30., 5.), true, json!({"area:highway":"primary"}));
    add(&mut elements, &mut node, &square(-30., -30., 3.), true, json!({"amenity":"parking_space"}));
    add(&mut elements, &mut node, &square(-30., 0., 4.), true, json!({"natural":"water"}));
    // inside: building, road strip, road outline, stall, water. outside: three.
    let tree = json!({"natural":"tree","species":species});
    for [x, z] in [[1., 1.], [0., 22.], [30., -30.], [-30., -30.], [-30., 0.], [12., 0.], [0., 27.], [-20., -10.]] {
        node(&mut elements, x, z, tree.clone());
    }
    elements.extend(ways);
    (serde_json::to_vec(&json!({"elements":elements})).unwrap(), frame)
}

#[test]
fn planet_trees_stand_at_their_place_and_outside_buildings_and_roads() -> Result<()> {
    // Berlin and Canberra: cool temperate and the southern hemisphere, from the data alone.
    for (lat, lon, species, region, row) in [
        (52.52, 13.405, "Tilia cordata", "berlin", "Tilia cordata"),
        (-35.278, 149.1186, "Eucalyptus melliodora", "australia", "Eucalyptus melliodora"),
    ] {
        let (bytes, frame) = extract(lat, lon, species);
        let plants = Plants::read(&bytes, frame)?;
        // the cut's frame is elsewhere and the ground is 100 m up.
        let cut = LocalFrame::at(GeoPos::new(lat + 0.002, lon - 0.003, 0.).unwrap());
        let (placed, report) = plants.stand(cut, |_| Some(100.));
        assert_eq!(report["region"], region);
        assert_eq!(report["mapped_trees"], 8);
        assert_eq!(report["in_water"], 1);
        assert_eq!(
            (&report["in_a_building"], &report["in_a_carriageway"], &report["in_a_parking_stall"]),
            (&json!(1), &json!(2), &json!(1)),
            "{report}"
        );
        assert_eq!(placed.len(), 3);
        let table = eo_props::arbor::species::SpeciesTable::get()?;
        for (p, [x, z]) in placed.iter().zip([[12.0f64, 0.], [0., 27.], [-20., -10.]]) {
            assert_eq!(table.rows[p.survey_row.unwrap()].key, row);
            assert!(p.height_m > 2. && p.crown_m > 0., "{p:?}");
            let at = cut.world(p.pos.map(f64::from)).geodetic().unwrap();
            assert!((at.height() - 100.).abs() < 0.01, "{}", at.height());
            let [sx, _, sz] = frame.local(GeoPos::new(at.lat(), at.lon(), 0.).unwrap().ecef());
            assert!((sx - x).hypot(sz - z) < 0.01, "{sx} {sz} for {x} {z}");
        }
        // dry land at and below the datum keeps its trees; off the resident tiles none stand.
        for h in [0., -4.] {
            let (low, report) = plants.stand(cut, |_| Some(h));
            assert_eq!((low.len(), &report["in_water"]), (3, &json!(1)), "ground at {h} m");
        }
        assert_eq!(plants.stand(cut, |_| None).1["no_resident_ground"], 3);
    }
    Ok(())
}
