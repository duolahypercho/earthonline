use eo_data::{
    lidar_buildings::{BuildingMassing, RoofForm},
    osm_buildings::{Footprint, Tags},
};
use eo_kit::{
    city::KitCity,
    elevation::Plan,
    frame::P2,
    pcg,
    pipeline::{self, KitWorld, LoadedRecord, Planned, SourceRecord},
    street::{OcclusionIndex, StreetIndex},
};

fn city_fixture(neighbor: bool) -> (LoadedRecord, KitWorld) {
    // Outside the SF classifier prior, so this fixture has the explicit
    // residential program and era rather than an unrelated surveyed record.
    let (x, z) = (80_000.0, 75_000.0);
    let points = [x, z, x + 22.0, z, x + 22.0, z + 16.0, x, z + 16.0];
    let mut rec = pipeline::loaded_record(
        &SourceRecord {
            key: "98765432109",
            points: &points,
            building: "apartments",
            amenity: "",
            name: "",
            levels: Some(5.0),
            height_raw: Some(16.0),
            area_raw: None,
            height: 16.0,
        },
        vec![],
    );
    rec.year_built = 1972.0;
    let mut footprints = vec![(0, rec.polygon.clone(), rec.height)];
    if neighbor {
        // A slim neighbour just outside the rear wall, well between the
        // seven point probes used by the stock lot-line opening pass.
        footprints.push((
            1,
            vec![
                P2::new(x + 7.11, z + 16.8),
                P2::new(x + 7.18, z + 16.8),
                P2::new(x + 7.18, z + 19.0),
                P2::new(x + 7.11, z + 19.0),
            ],
            3.0,
        ));
    }
    let road = [[x - 25.0, z - 8.0], [x + 45.0, z - 8.0]];
    let world = KitWorld {
        streets: StreetIndex::build([("residential", road.as_slice())]),
        occlusion: OcclusionIndex::build(footprints),
    };
    (rec, world)
}

fn city_plan(rec: &LoadedRecord, world: &KitWorld, on: bool) -> Planned {
    pcg::with_city_infill(on, || pipeline::plan_building(rec, world, 0, 12.0).unwrap())
}

fn openings(plan: &Plan, edge: usize) -> Vec<(String, usize, [f64; 4])> {
    plan.edges
        .iter()
        .find(|e| e.index == edge)
        .unwrap()
        .openings
        .iter()
        .map(|o| (o.type_.clone(), o.storey, [o.s0, o.s1, o.y0, o.y1]))
        .collect()
}

fn check_added_openings(stock: &Planned, new: &Planned) {
    assert_eq!(stock.plan.id, new.plan.id);
    assert_eq!(stock.plan.base_y, new.plan.base_y);
    assert_eq!(stock.plan.envelope.roof_top, new.plan.envelope.roof_top);
    assert_eq!(
        stock
            .plan
            .storeys
            .iter()
            .map(|s| s.height)
            .collect::<Vec<_>>(),
        new.plan
            .storeys
            .iter()
            .map(|s| s.height)
            .collect::<Vec<_>>()
    );
    let selected = new.plan.extra["pcgCityInfill"]["edges"].as_array().unwrap();
    for edge in &stock.frame.edges {
        let before = openings(&stock.plan, edge.index);
        let after = openings(&new.plan, edge.index);
        if !selected
            .iter()
            .any(|v| v.as_u64() == Some(edge.index as u64))
        {
            assert_eq!(before, after, "existing openings on edge {}", edge.index);
            continue;
        }
        assert!(before.is_empty() && !after.is_empty());
        assert_ne!(edge.index, stock.frame.front_edge_index);
        assert!(!edge.party);
        for (kind, storey, [s0, s1, y0, y1]) in &after {
            assert_eq!(kind, "punched");
            assert!(*storey > 0 && *s0 >= 0.0 && *s1 <= edge.length && s1 > s0 && y1 > y0);
            let crosses = |p: &eo_kit::elevation::Part| {
                p.s0 < *s1 - 1e-4 && p.s1 > *s0 + 1e-4 && p.y0 < *y1 - 1e-4 && p.y1 > *y0 + 1e-4
            };
            assert!(new.plan.parts.iter().any(|p| p.edge == Some(edge.index)
                && p.kind == "glass"
                && crosses(p)
                && pipeline::kit_spec_is_glass(new.plan.material(&p.slot).unwrap()) == Some(true)));
            // Apertures are cut from the wall and occupied by a physical pane.
            assert!(!new.plan.parts.iter().any(|p| p.edge == Some(edge.index)
                && p.kind == "wall"
                && p.is_box()
                && crosses(p)));
        }
    }
}

fn mesh_receipt(p: &Planned) -> Vec<u8> {
    let mesh = pipeline::build_rung_with(p, 0, 0);
    let mut bytes = Vec::new();
    for (name, tint, sink) in mesh.groups {
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&tint.unwrap_or(u32::MAX).to_le_bytes());
        for p in sink.positions {
            for n in p {
                bytes.extend_from_slice(&n.to_le_bytes());
            }
        }
        for p in sink.normals {
            for n in p {
                bytes.extend_from_slice(&n.to_le_bytes());
            }
        }
        for i in sink.indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn pcg_city_infill_opens_the_real_envelope_preserves_fronts_and_rolls_back() {
    let _settings = crate::facade_settings();
    let (rec, world) = city_fixture(false);
    let stock = city_plan(&rec, &world, false);
    let detailed = city_plan(&rec, &world, true);
    assert_eq!(pcg::city_infill_coverage(&stock.plan), Default::default());
    let coverage = pcg::city_infill_coverage(&detailed.plan);
    assert!(
        coverage.edges > 0 && coverage.openings >= 2 && coverage.glass_parts >= coverage.openings
    );
    check_added_openings(&stock, &detailed);
    let original = mesh_receipt(&stock);
    let changed = mesh_receipt(&detailed);
    assert_ne!(original, changed);
    assert_eq!(original, mesh_receipt(&city_plan(&rec, &world, false)));
    let repeated = std::thread::scope(|s| {
        s.spawn(|| mesh_receipt(&city_plan(&rec, &world, true)))
            .join()
            .unwrap()
    });
    assert_eq!(changed, repeated);
    assert!(
        !pcg::with_city_infill(false, || eo_kit::rules_cache_tag()).contains("pcg-city-infill")
    );
    assert!(pcg::with_city_infill(true, || eo_kit::rules_cache_tag()).contains("pcg-city-infill"));
}

#[test]
fn pcg_city_infill_rejects_a_narrow_neighbor_and_protected_record() {
    let _settings = crate::facade_settings();
    let (rec, world) = city_fixture(true);
    let stock = city_plan(&rec, &world, false);
    let detailed = city_plan(&rec, &world, true);
    assert_eq!(
        pcg::city_infill_coverage(&detailed.plan),
        Default::default()
    );
    assert_eq!(mesh_receipt(&stock), mesh_receipt(&detailed));
    let (mut rec, world) = city_fixture(false);
    rec.name = "Documented facade".into();
    assert_eq!(
        pcg::city_infill_coverage(&city_plan(&rec, &world, true).plan),
        Default::default()
    );
}

#[test]
fn pcg_city_infill_emits_existing_sf_kit_geometry() {
    let _settings = crate::facade_settings();
    let (_, city) = KitCity::load(&eo_kit::repo_root().unwrap()).unwrap();
    let mut tested = 0;
    let mut actual = 0;
    let mut opened = 0;
    let mut glass = 0;
    // A bounded deterministic sample of the existing mid-rise and mixed-use
    // source records, with the actual SF street and footprint indexes.
    for (i, rec) in city
        .records
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            !city.excluded.contains(i)
                && (3.0..=8.0).contains(&r.stories)
                && r.name.is_empty()
                && r.amenity.is_empty()
                && (110.0..=950.0).contains(&r.footprint_area)
        })
        .step_by(17)
        .take(450)
    {
        let Some(new) = pcg::with_city_infill(true, || {
            pipeline::plan_building(rec, &city.world, i as u32, 0.0)
        }) else {
            continue;
        };
        tested += 1;
        let coverage = pcg::city_infill_coverage(&new.plan);
        if coverage.openings == 0 {
            continue;
        }
        let stock = pcg::with_city_infill(false, || {
            pipeline::plan_building(rec, &city.world, i as u32, 0.0)
        })
        .unwrap();
        check_added_openings(&stock, &new);
        if actual < 6 {
            eprintln!(
                "pcg city infill {} {:?} at ({:.2},{:.2}): {:?}",
                rec.id,
                new.classified.archetype,
                new.frame.centroid.x,
                new.frame.centroid.z,
                coverage
            );
        }
        actual += 1;
        opened += coverage.openings;
        glass += coverage.glass_parts;
    }
    eprintln!(
        "pcg city infill sampled {tested}, affected {actual}, upper openings {opened}, physical glass {glass}"
    );
    assert!(tested > 50 && actual > 0 && opened >= actual && glass >= opened);
}

fn region_feature(use_: &str) -> Footprint {
    Footprint {
        source: "osm/way".into(),
        key: 41,
        outer: vec![[0., 0.], [24., 0.], [24., 18.], [0., 18.]],
        holes: vec![],
        parent: None,
        tags: Tags::from([
            ("building".into(), use_.into()),
            ("building:levels".into(), "3".into()),
            ("height".into(), "12".into()),
            ("roof:shape".into(), "gabled".into()),
            ("roof:height".into(), "2.5".into()),
        ]),
    }
}

#[test]
fn pcg_region_neighborhood_preserves_source_envelope_uv_glass_and_stock_pin() {
    let _settings = crate::facade_settings();
    let mut f = region_feature("apartments");
    f.tags.insert("building:material".into(), "brick".into());
    let survey = Some(BuildingMassing {
        form: RoofForm::Gable,
        eave_h: 9.5,
        ridge_h: 12.5,
        axis_rad: 0.,
        ..Default::default()
    });
    let stock = pcg::record(f.clone(), pcg::BERLIN, None, survey).unwrap();
    let detailed = pcg::record_with_neighborhood(f.clone(), pcg::BERLIN, None, survey).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([(0, stock.polygon.clone(), stock.height)]),
    };
    let old = pcg::cook_package(&stock, &world, 0).unwrap();
    let new = pcg::cook_package(&detailed, &world, 0).unwrap();
    assert_eq!(old.key, new.key);
    assert_eq!(old.source, new.source);
    assert_eq!(old.origin, new.origin);
    assert_eq!(old.local_bounds[1][1], new.local_bounds[1][1]);
    assert_ne!(old.revision, new.revision);
    assert_eq!(
        new.revision,
        pcg::cook_package(&detailed, &world, 0).unwrap().revision
    );
    assert_eq!(
        old.revision,
        pcg::with_city_infill(true, || pcg::cook_package(&stock, &world, 0).unwrap()).revision
    );
    let plan = pipeline::plan_building(&detailed, &world, 0, 0.).unwrap();
    assert_eq!(
        plan.plan.extra["pcg"]["neighborhoodFamily"],
        "multi-unit-dwelling"
    );
    assert_eq!(plan.plan.material("wall"), Some("brick-running-bond"));
    assert_eq!(plan.classified.height_source, "lidar");
    assert_eq!(plan.plan.storeys.len(), 3);
    let mut glass = 0;
    for (i, (name, _, group)) in new.mesh.groups.iter().enumerate() {
        assert!(eo_kit::kit_material_kinds().contains_key(pipeline::base_material_name(name)));
        for t in 0..group.triangles() {
            let [a, b, c] = new.uv0(i, t).expect("nondegenerate projected UV0");
            assert!(((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() > 1e-12);
        }
        if pipeline::kit_spec_is_glass(pipeline::base_material_name(name)) == Some(true) {
            assert!(
                new.parts
                    .iter()
                    .filter(|p| p.group == i)
                    .all(|p| !p.collision)
            );
            glass += group.triangles();
        }
    }
    assert!(glass > 0 && new.collision().count() < new.mesh.triangles());
    let mut office = f;
    office.tags.remove("building:material");
    office.tags.insert("building".into(), "office".into());
    let office = pcg::record_with_neighborhood(office, pcg::BERLIN, None, survey).unwrap();
    let office = pipeline::plan_building(&office, &world, 0, 0.).unwrap();
    assert_eq!(office.plan.extra["pcg"]["neighborhoodFamily"], "workplace");
    assert_eq!(office.plan.material("frame"), Some("anodized-aluminium"));
    assert_eq!(office.plan.material("wall"), Some("concrete-precast"));
    assert_ne!(
        plan.plan.edges[0].bays.len(),
        office.plan.edges[0].bays.len()
    );
}

#[test]
fn pcg_region_neighborhood_uses_full_bay_clearance() {
    let f = region_feature("apartments");
    let record = pcg::record_with_neighborhood(f, pcg::BERLIN, None, None).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([
            (0, record.polygon.clone(), record.height),
            (
                1,
                vec![
                    P2::new(6.1, -1.2),
                    P2::new(6.16, -1.2),
                    P2::new(6.16, -0.5),
                    P2::new(6.1, -0.5),
                ],
                4.,
            ),
        ]),
    };
    let plan = pipeline::plan_building(&record, &world, 0, 0.).unwrap();
    let edge = plan
        .frame
        .edges
        .iter()
        .find(|e| e.start.z == 0. && e.end.z == 0.)
        .unwrap();
    let s = (6.13 - edge.start.x) * edge.u.x;
    let ep = &plan
        .plan
        .edges
        .iter()
        .find(|e| e.index == edge.index)
        .unwrap();
    let obstructed = ep.bays.iter().find(|b| b.s0 < s && b.s1 > s).unwrap();
    assert!(!ep.openings.iter().any(|o| o.bay == obstructed.index));
    assert!(plan.plan.edges.iter().flat_map(|e| &e.openings).count() > 0);
}
