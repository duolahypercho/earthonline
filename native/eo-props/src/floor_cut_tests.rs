//! No street under a walk-in house's floor (`eo_street::floor_openings`).
#[test]
fn walk_in_floor_has_no_street_in_it() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let street = crate::load_street_world(&paths).unwrap();
    let b = city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == "266146886").unwrap();
    let ring: Vec<[f64; 2]> = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
    let inside = |x: f64, z: f64| {
        let mut c = false;
        for i in 0..ring.len() {
            let (a, d) = (ring[i], ring[(i + ring.len() - 1) % ring.len()]);
            if (a[1] > z) != (d[1] > z) && x < (d[0] - a[0]) * (z - a[1]) / (d[1] - a[1]) + a[0] {
                c = !c;
            }
        }
        // (a sliver lying on the wall line is not inside: 5 cm in from it)
        c && (0..ring.len()).all(|i| {
            let (a, d) = (ring[i], ring[(i + 1) % ring.len()]);
            let (dx, dz) = (d[0] - a[0], d[1] - a[1]);
            let t = (((x - a[0]) * dx + (z - a[1]) * dz) / (dx * dx + dz * dz)).clamp(0.0, 1.0);
            (x - a[0] - dx * t).hypot(z - a[1] - dz * t) > 0.05
        })
    };
    let t = eo_street::STREET_TILE_M as f64;
    let keys: std::collections::BTreeSet<(i32, i32)> = ring.iter().map(|p| ((p[0] / t).floor() as i32, (p[1] / t).floor() as i32)).collect();
    let count = || {
        let mut n = 0;
        for &k in &keys {
            let m = street.tile_mesh(k);
            for f in m.indices.chunks_exact(3) {
                let c = [0, 2].map(|a| f.iter().map(|&i| m.positions[i as usize][a] as f64).sum::<f64>() / 3.0);
                n += inside(c[0], c[1]) as usize;
            }
        }
        n
    };
    let before = count();
    eo_street::set_site_openings(eo_street::floor_openings(&ring));
    street.refresh_site_openings();
    let after = count();
    eo_street::set_site_openings(vec![]);
    println!("21 Beaver: street triangles inside the walls before {before}, after {after}");
    assert!(before > 0);
    assert_eq!(after, 0);
}
