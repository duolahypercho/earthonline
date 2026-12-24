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
fn pcg_city_infill_coarse_glass_fills_the_openings_when_frames_drop() {
    let _settings = crate::facade_settings();
    let (rec, world) = city_fixture(false);
    let plan = city_plan(&rec, &world, true);
    let selected = plan.plan.extra["pcgCityInfill"]["edges"]
        .as_array()
        .unwrap();
    let near = pipeline::rung_parts(&plan, 0);
    let mid = pipeline::rung_parts(&plan, 2);
    let mut filled = 0;
    for p in near.iter().filter(|p| p.kind == "glass") {
        let Some(id) = p.meta["opening"].as_str() else {
            continue;
        };
        let Some(q) = mid
            .iter()
            .find(|q| q.kind == "glass" && q.meta["opening"].as_str() == Some(id))
        else {
            continue;
        };
        let is_infill = p
            .edge
            .is_some_and(|edge| selected.iter().any(|e| e.as_u64() == Some(edge as u64)));
        if is_infill {
            let opening = plan
                .plan
                .edges
                .iter()
                .flat_map(|e| &e.openings)
                .find(|o| o.id == id)
                .unwrap();
            assert!(
                p.s0 > opening.s0 && p.s1 < opening.s1 && p.y0 > opening.y0 && p.y1 < opening.y1
            );
            assert_eq!(
                [q.s0, q.s1, q.y0, q.y1],
                [opening.s0, opening.s1, opening.y0, opening.y1]
            );
            assert_eq!([q.w0, q.w1], [p.w0, p.w1]);
            assert_eq!(q.slot, p.slot);
            filled += 1;
        } else {
            assert_eq!([q.s0, q.s1, q.y0, q.y1], [p.s0, p.s1, p.y0, p.y1]);
        }
    }
    assert_eq!(filled, pcg::city_infill_coverage(&plan.plan).openings);
    assert!(filled > 0);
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

// Opt-in area survey, run from native/:
// EO_PCG_CITY_CENSUS_BATCH=0 cargo test --release -p eo-kit --test integration \
//     pcg_city_infill_area_census -- --ignored --nocapture
// Repeat with each batch in the reported range. Four interleaved 1 km cells
// per batch, at most 16 source records per cell, actual meshes only for
// winners. The CPU elevation estimate excludes app frontage fitting. Check
// runtime landmark claims, actual floor and visibility in the app separately.
#[test]
#[ignore = "bounded SF census; select EO_PCG_CITY_CENSUS_BATCH"]
fn pcg_city_infill_area_census() {
    use serde_json::json;
    use std::collections::BTreeMap;

    const CELL_M: f64 = 1000.;
    const CELLS_PER_BATCH: usize = 4;
    const LIMIT: usize = 16;
    let batch: usize = std::env::var("EO_PCG_CITY_CENSUS_BATCH")
        .expect("select a census batch (start with 0)")
        .parse()
        .expect("batch must be a nonnegative integer");
    let _settings = crate::facade_settings();
    let root = eo_kit::repo_root().unwrap();
    let (source, city) = KitCity::load(&root).unwrap();
    let elevation = eo_data::ElevationGrid::load(&eo_data::DataPaths { repo_root: root }).unwrap();

    assert_eq!(source.buildings.len(), city.records.len());
    let rules = pcg::with_city_infill(true, || {
        assert!(pcg::city_infill_enabled());
        eo_kit::rules_cache_tag()
    });
    let stock_rules = pcg::with_city_infill(false, eo_kit::rules_cache_tag);
    assert_ne!(rules, stock_rules);

    // Use bounding-box centres in the existing world-metre frame, including
    // irregular footprints. The cell coordinates identify areas independently
    // of their names, source ordering and archetype.
    let mut cells = BTreeMap::<(i64, i64), Vec<usize>>::new();
    let mut no_location = 0;
    for (i, rec) in city.records.iter().enumerate() {
        if rec.polygon.len() < 3 || rec.polygon.iter().any(|p| !p.x.is_finite() || !p.z.is_finite()) {
            no_location += 1;
            continue;
        }
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for p in &rec.polygon {
            lo[0] = lo[0].min(p.x);
            lo[1] = lo[1].min(p.z);
            hi[0] = hi[0].max(p.x);
            hi[1] = hi[1].max(p.z);
        }
        let key = (
            ((lo[0] + hi[0]) * 0.5 / CELL_M).floor() as i64,
            ((lo[1] + hi[1]) * 0.5 / CELL_M).floor() as i64,
        );
        cells.entry(key).or_default().push(i);
    }
    assert_eq!(cells.values().map(Vec::len).sum::<usize>() + no_location, city.records.len());
    let batches = cells.len().div_ceil(CELLS_PER_BATCH);
    assert!(batch < batches, "batch {batch} outside range 0..{batches}");
    eprintln!("{}", json!({
        "pcg_city_census": {
            "cell_metres": CELL_M, "all_cells": cells.len(), "batch": batch,
            "batch_count": batches, "records_without_location": no_location,
            "loaded_height_story_estimate_bands": ["2", "3-5", "6-8", "other"],
            "ranking": "first 16 by salted stable ID hash in each cell, no story quotas",
            "scope": "CPU only, no app landmark claims, GPU residency, visibility or area-wide rate",
            "limit": LIMIT, "rules": rules, "stock_rules": stock_rules,
            "kit_source": eo_kit::KIT_SOURCE_HASH, "clutter": 0, "rungs": [0, 2],
            "floor_source": "minimum_surface_elevation_of_source_ring",
        }
    }));

    let mut batch_sampled = 0usize;
    let mut batch_generated = 0usize;
    let mut visited = 0;
    for (cell, records) in cells.into_iter().skip(batch).step_by(batches) {
        let mut population = BTreeMap::<&str, usize>::new();
        visited += 1;
        let mut ranked = Vec::new();
        let mut candidates_by_band = [0usize; 4];
        for &i in &records {
            let rec = &city.records[i];
            let bucket = if city.excluded.contains(&i) {
                "kit_exclusion_registry"
            } else if rec.presidio {
                "presidio"
            } else if !rec.name.is_empty() {
                "named"
            } else if !rec.amenity.is_empty() {
                "amenity"
            } else if eo_kit::fillmore_geary_buildings::is_corridor_building(&rec.id) {
                "documented_corridor"
            } else {
                let band = if (2.0..3.0).contains(&rec.stories) {
                    0
                } else if (3.0..6.0).contains(&rec.stories) {
                    1
                } else if (6.0..=8.0).contains(&rec.stories) {
                    2
                } else {
                    3
                };
                candidates_by_band[band] += 1;
                // Independent of the unprefixed appearance seed and edge grammar seed.
                let rank = eo_kit::rng::hash_seed(&format!("sf-area-survey-v1|{}", rec.id));
                ranked.push((rank, rec.id.as_str(), i, band));
                "remaining"
            };
            *population.entry(bucket).or_default() += 1;
        }
        assert_eq!(population.values().sum::<usize>(), records.len());
        ranked.sort_unstable();
        assert_eq!(ranked.len(), candidates_by_band.iter().sum::<usize>());
        let mut generated_by_band = [0usize; 4];
        let mut unplanned_by_band = [0usize; 4];
        let mut sample = Vec::new();
        let mut sampled_by_band = [0usize; 4];
        let mut results = BTreeMap::<&str, BTreeMap<&str, usize>>::new();
        let mut unplanned = 0usize;
        let mut views = BTreeMap::new();
        let mut substrates: [BTreeMap<String, usize>; 2] = std::array::from_fn(|_| BTreeMap::new());
        for &(_, _, i, band) in ranked.iter().take(LIMIT) {
            sampled_by_band[band] += 1;
            let rec = &city.records[i];
            assert_eq!(source.buildings[i].id, rec.key);
            let ground = source.buildings[i].ring.iter()
                .map(|p| {
                    let y = elevation.ground(f64::from(p[0]), f64::from(p[1]));
                    assert!(y.is_finite(), "bad elevation for {}", rec.id);
                    y
                })
                .fold(f64::INFINITY, f64::min);
            assert!(ground.is_finite(), "no terrain floor for {}", rec.id);
            let mut receipt = json!({
                "id": rec.key, "band": band, "estimated_storeys": rec.stories,
                "height_guessed": rec.height_guessed, "recorded_storeys": rec.recorded_storeys,
            });
            let self_id = u32::try_from(i).unwrap();
            let Some(new) = pcg::with_city_infill(true, || {
                pipeline::plan_building(rec, &city.world, self_id, ground)
            }) else {
                unplanned += 1;
                unplanned_by_band[band] += 1;
                receipt["outcome"] = json!("unplanned");
                sample.push(receipt);
                continue;
            };
            receipt["archetype"] = json!(new.classified.archetype);
            receipt["classified_storeys"] = json!(new.classified.storeys);
            let stats = results.entry(new.classified.archetype).or_default();
            let coverage = pcg::city_infill_coverage(&new.plan);
            if coverage.openings == 0 {
                assert!(new.plan.extra.get("pcgCityInfill").is_none(),
                    "{} recorded infill but produced no openings", rec.id);
                let reason = if new.frame.source_polygon.is_some() {
                    "regularized_footprint"
                } else if !(2.0..=8.0).contains(&new.classified.storeys) {
                    "classified_outside_2_to_8_storeys"
                } else if new.classified.civic.as_ref().is_some_and(|p| {
                    p.accessory || p.secondary || p.district.as_deref() == Some("Chinatown")
                }) {
                    "protected_civic"
                } else {
                    // The planner exposes no specific reason for failed
                    // rhythm, edge, clearance or grammar eligibility.
                    "no_infill_selected"
                };
                *stats.entry(reason).or_default() += 1;
                receipt["outcome"] = json!(reason);
                sample.push(receipt);
                continue;
            }

            let stock = pcg::with_city_infill(false, || {
                pipeline::plan_building(rec, &city.world, self_id, ground)
            }).unwrap();
            assert_eq!(pcg::city_infill_coverage(&stock.plan), Default::default());
            assert!(stock.plan.extra.get("pcgCityInfill").is_none());
            assert_eq!(new.plan.id, rec.id);
            assert!(new.frame.source_polygon.is_none());
            assert!((2.0..=8.0).contains(&new.classified.storeys));
            assert!(!new.classified.civic.as_ref().is_some_and(|p| {
                p.accessory || p.secondary || p.district.as_deref() == Some("Chinatown")
            }));
            check_added_openings(&stock, &new);
            assert!(coverage.glass_parts >= coverage.openings);
            let selected = census_selected(&new);
            assert_eq!(selected.len(), coverage.edges);
            let mut areas = [0.; 2];
            pcg::with_city_infill(true, || {
                for (at, rung) in [0, 2].into_iter().enumerate() {
                    let (materials, area) = census_infill_rung(&new, &selected, rung, coverage.openings);
                    areas[at] = area;
                    for (material, count) in materials {
                        *substrates[at].entry(material).or_default() += count;
                    }
                }
            });
            assert!(areas[1] > areas[0] && areas[0] > 0.);
            generated_by_band[band] += 1;
            receipt["outcome"] = json!("generated");
            receipt["verified_glazed_apertures_each_rung"] = json!(coverage.openings);
            receipt["edges"] = json!(selected);
            receipt["pane_front_area_m2_rung_0_2"] = json!(areas);
            sample.push(receipt);
            *stats.entry("generated").or_default() += 1;
            *stats.entry("openings").or_default() += coverage.openings;
            *stats.entry("glass_parts").or_default() += coverage.glass_parts;
            views.entry(new.classified.archetype).or_insert_with(|| {
                let i = selected[0];
                let edge = new.frame.edges.iter().find(|e| e.index == i).unwrap();
                let opening = new.plan.edges.iter().find(|e| e.index == i).unwrap().openings
                    .iter().filter(|o| o.storey > 0 && o.type_ == "punched")
                    .min_by_key(|o| (o.storey, o.bay)).unwrap();
                let (s, y) = ((opening.s0 + opening.s1) * 0.5, (opening.y0 + opening.y1) * 0.5);
                let (x, z) = edge.basis.at(s, 0.);
                let (ex, ez) = edge.basis.at(s, 3.2);
                let (ox, oz) = edge.basis.at((s + 1.8).min(edge.length), 3.2);
                json!({
                    "source_key": rec.key, "plan_id": rec.id, "edge": i,
                    "openings": coverage.openings, "edge_role": edge.role,
                    "center_xz_m": [new.frame.centroid.x, new.frame.centroid.z],
                    "base_y_m": new.plan.base_y, "estimated_look_at": [x, y, z],
                    "estimated_close_eye": [ex, y + 0.3, ez],
                    "estimated_oblique_eye": [ox, y + 0.3, oz],
                })
            });
        }
        let generated = generated_by_band.iter().sum::<usize>();
        assert_eq!(sample.len(), ranked.len().min(LIMIT));
        assert_eq!(sampled_by_band.iter().sum::<usize>(), sample.len());
        assert!(generated + unplanned <= sample.len());
        batch_sampled += sample.len();
        batch_generated += generated;
        eprintln!("{}", json!({
            "pcg_city_cell": [cell.0, cell.1], "population": population,
            "candidates_by_band": candidates_by_band, "sampled_by_band": sampled_by_band,
            "unplanned_by_band": unplanned_by_band, "generated_by_band": generated_by_band,
            "unplanned": unplanned, "sample": sample, "unsampled": ranked.len() - sample.len(),
            "result": if generated == 0 { "inconclusive_no_example" } else { "sampled_panes_only" },
            "sample_results_by_archetype": results, "representative_views": views,
            "near_selected_edge_material_triangles": substrates[0],
            "mid_selected_edge_material_triangles": substrates[1],
        }));
    }
    assert!((1..=CELLS_PER_BATCH).contains(&visited));
    eprintln!("{}", json!({
        "pcg_city_batch": batch, "visited_cells": visited,
        "sampled": batch_sampled, "generated": batch_generated,
        "result": if batch_generated == 0 { "inconclusive_no_example" } else { "sampled_panes_only" },
    }));
}

fn census_selected(planned: &Planned) -> Vec<usize> {
    let selected: Vec<_> = planned.plan.extra["pcgCityInfill"]["edges"]
        .as_array().unwrap().iter().map(|e| usize::try_from(e.as_u64().unwrap()).unwrap()).collect();
    assert!((1..=2).contains(&selected.len()));
    assert_eq!(selected.iter().collect::<std::collections::BTreeSet<_>>().len(), selected.len());
    selected
}

// Match the two triangles on the outward plane of this specific box in
// the final indexed material group. End caps, backs, zero-area faces and
// two copies of the same triangle cannot fill a missing half. Either
// diagonal and any cyclic rotation of each face are equivalent.
fn census_pane_area(p: &eo_kit::elevation::Part, sink: &eo_kit::mesh::Sink) -> Option<f64> {
    if !(p.is_box() && p.s0 < p.s1 && p.y0 < p.y1 && p.w0 < p.w1) {
        return None;
    }
    let corners = [(p.s0, p.y0), (p.s1, p.y0), (p.s1, p.y1), (p.s0, p.y1)].map(|(s, y)| {
        let (x, z) = p.basis.at(s, p.w1);
        [x, y, z]
    });
    let [nx, nz] = p.basis.n;
    let mut masks = Vec::new();
    let mut area = 0.;
    for tri in sink.indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|i| sink.positions[tri[i] as usize]);
        let mut mask = 0u8;
        for q in [a, b, c] {
            // Both positions are f64 world metres. Allow arithmetic roundoff,
            // far below either the 12 mm pane thickness or a frame inset.
            if let Some(k) = corners.iter().position(|corner| {
                (0..3).all(|i| (q[i] - corner[i]).abs() <= 1e-7)
            }) {
                mask |= 1u8 << k;
            }
        }
        if mask.count_ones() != 3 { continue; }
        let along = |q: [f64; 3]| (q[0] - a[0]) * nz - (q[2] - a[2]) * nx;
        let twice = along(b) * (c[1] - a[1]) - along(c) * (b[1] - a[1]);
        if !(twice > 0. && tri.iter().all(|&i| {
            let n = sink.normals[i as usize];
            f64::from(n[0]) * nx + f64::from(n[2]) * nz > 0.99999
        })) {
            return None;
        }
        masks.push(mask);
        area += 0.5 * twice;
    }
    masks.sort_unstable();
    let expected = (p.s1 - p.s0) * (p.y1 - p.y0);
    (matches!(masks.as_slice(), [7, 13] | [11, 14])
        && (area - expected).abs() <= 1e-7 * expected).then_some(area)
}

// A registered substrate and a CPU mesh do not establish visibility or
// texture residency. Inspect the final groups from one split per rung.
fn census_infill_rung(
    planned: &Planned,
    selected: &[usize],
    rung: u32,
    opening_count: usize,
) -> (std::collections::BTreeMap<String, usize>, f64) {
    let parts = pipeline::rung_parts(planned, rung);
    let drawn = pipeline::drawn_materials(planned, rung);
    let (_, emitted) = pipeline::build_rung_split(planned, rung, 0, &|p| {
        p.edge.is_some_and(|edge| selected.contains(&edge))
    });
    let registry = eo_kit::kit_material_kinds();
    let mut materials = std::collections::BTreeMap::new();
    let mut glass = 0;
    let mut solid = 0;
    for (name, _, sink) in &emitted.groups {
        if sink.indices.is_empty() { continue; }
        assert_eq!(sink.positions.len(), sink.normals.len());
        assert_eq!(sink.indices.len() % 3, 0);
        assert!(sink.indices.iter().all(|&i| (i as usize) < sink.positions.len()));
        assert!(sink.positions.iter().flatten().all(|v| v.is_finite()));
        assert!(sink.normals.iter().flatten().all(|v| v.is_finite()));
        let base = pipeline::base_material_name(name);
        let kind = registry.get(base).unwrap_or_else(|| {
            panic!("{} rung {rung}: unregistered emitted material {name}", planned.plan.id)
        });
        assert!(!kind.is_empty(), "{} rung {rung}: material {name} has no substrate", planned.plan.id);
        *materials.entry(format!("{kind}/{base}")).or_default() += sink.triangles();
        if kind == "glass" {
            glass += sink.indices.chunks_exact(3).filter(|tri| {
                let [a, b, c] = [0, 1, 2].map(|k| sink.positions[tri[k] as usize]);
                let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                let cross = [
                    ab[1] * ac[2] - ab[2] * ac[1],
                    ab[2] * ac[0] - ab[0] * ac[2],
                    ab[0] * ac[1] - ab[1] * ac[0],
                ];
                cross.iter().any(|v| *v != 0.)
            }).count();
        } else {
            solid += sink.triangles();
        }
    }
    assert!((1..=44).contains(&opening_count) && glass >= opening_count * 2 && solid > 0,
        "{} rung {rung}: {glass} glass triangles, {solid} solid, {opening_count} apertures",
        planned.plan.id);
    let mut ids = std::collections::BTreeSet::new();
    let mut area = 0.;
    for &index in selected {
        let frame = planned.frame.edges.iter().find(|e| e.index == index).unwrap();
        let edge = planned.plan.edges.iter().find(|e| e.index == index).unwrap();
        assert_ne!(frame.index, planned.frame.front_edge_index);
        assert!(!frame.party && frame.convex_start && frame.convex_end);
        assert!((1..=22).contains(&edge.openings.len()));
        for (at, o) in edge.openings.iter().enumerate() {
            assert!(edge.openings[..at].iter().all(|q| {
                q.s1 <= o.s0 || o.s1 <= q.s0 || q.y1 <= o.y0 || o.y1 <= q.y0
            }), "overlapping apertures on {} edge {index}", planned.plan.id);
            assert!(o.type_ == "punched" && o.storey > 0 && o.storey < planned.plan.storeys.len());
            assert!(!o.id.is_empty() && ids.insert(o.id.as_str()));
            let mut panes = parts.iter().filter(|p| p.kind == "glass"
                && p.meta.get("opening").and_then(|v| v.as_str()) == Some(o.id.as_str()));
            let p = panes.next().unwrap_or_else(|| panic!(
                "{} rung {rung} lost aperture {}", planned.plan.id, o.id));
            assert!(panes.next().is_none() && p.edge == Some(index) && p.basis == frame.basis
                && p.storey == Some(o.storey as i64) && p.bay == Some(o.bay as i64));
            if rung == 2 {
                assert_eq!([p.s0, p.s1, p.y0, p.y1], [o.s0, o.s1, o.y0, o.y1]);
            } else {
                assert!(p.s0 > o.s0 && p.s1 < o.s1 && p.y0 > o.y0 && p.y1 < o.y1);
            }
            let name = drawn.materials.get(&p.slot).unwrap();
            assert_eq!(pipeline::kit_spec_is_glass(pipeline::base_material_name(name)), Some(true));
            let (_, _, sink) = emitted.groups.iter().find(|g| &g.0 == name).unwrap();
            area += census_pane_area(p, sink).unwrap_or_else(|| panic!(
                "{} rung {rung} edge {index} aperture {} missing outward {name} face",
                planned.plan.id, o.id));
        }
    }
    assert_eq!(ids.len(), opening_count);
    (materials, area)
}

#[test]
fn pcg_city_infill_census_distinguishes_missing_pane_from_extra_glass() {
    use eo_kit::mesh::{Clamp, Sink, emit_part};
    let _settings = crate::facade_settings();
    let (rec, world) = city_fixture(false);
    let plan = city_plan(&rec, &world, true);
    let selected = census_selected(&plan);
    let count = pcg::city_infill_coverage(&plan.plan).openings;
    let mut areas = [0.; 2];
    for (i, rung) in [0, 2].into_iter().enumerate() {
        areas[i] = census_infill_rung(&plan, &selected, rung, count).1;
        let parts = pipeline::rung_parts(&plan, rung);
        let mut panes = parts.iter().filter(|p| p.kind == "glass"
            && p.edge.is_some_and(|e| selected.contains(&e)));
        let a = panes.next().unwrap();
        let b = panes.next().unwrap();
        let mut sink = Sink::default();
        let mut clamp = Clamp::new(&plan.plan, &plan.frame);
        emit_part(&mut sink, a, &mut clamp);
        assert!(census_pane_area(a, &sink).is_some());
        assert!(census_pane_area(b, &sink).is_none());
        let first_len = sink.indices.len();
        emit_part(&mut sink, b, &mut clamp);
        assert!(census_pane_area(b, &sink).is_some());
        // Replace one outward triangle of the first pane with the other
        // while preserving the number of glass faces and all other panes.
        let front: Vec<_> = sink.indices[..first_len].chunks_exact(3).enumerate().filter_map(|(k, tri)| {
            let n = sink.normals[tri[0] as usize];
            let [nx, nz] = a.basis.n;
            (f64::from(n[0]) * nx + f64::from(n[2]) * nz > 0.99999).then_some(3 * k)
        }).collect();
        assert_eq!(front.len(), 2);
        sink.indices.copy_within(front[0]..front[0] + 3, front[1]);
        assert!(census_pane_area(a, &sink).is_none());
        assert!(census_pane_area(b, &sink).is_some());
    }
    assert!(areas[1] > areas[0] && areas[0] > 0.);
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
fn pcg_region_neighborhood_exposes_only_windows_above_a_shared_roof() {
    let _settings = crate::facade_settings();
    let part = |key, levels: &str, parent| {
        let mut f = region_feature("apartments");
        f.key = key;
        f.parent = Some(("osm/way".into(), parent));
        f.tags.remove("height");
        f.tags.remove("roof:height");
        f.tags.insert("building:part".into(), "yes".into());
        f.tags.insert("building:levels".into(), levels.into());
        f.tags.insert("roof:shape".into(), "flat".into());
        f
    };
    let tower = part(41, "13", 100);
    let mut wing = part(42, "2", 100);
    // The joint closes the wing ring. Both parts have the same ground datum.
    wing.outer = vec![[0., 0.], [0., -5.], [24., -5.], [24., 0.]];
    let plan = |features: &[Footprint], range: Option<[i32; 2]>, measured_wing: bool| {
        let records: Vec<_> = std::iter::once(&tower)
            .chain(features)
            .cloned()
            .map(|f| pcg::record_with_neighborhood(f, pcg::BERLIN, None, None).unwrap())
            .collect();
        let ranges = range.map(|wing_y| {
            std::iter::once((tower.key, [0, 0]))
                .chain(features.iter().map(|f| (f.key, wing_y)))
                .collect()
        });
        let measured = [41, 42, 43].into_iter().filter(|&k| measured_wing || k != 42).collect();
        let world = KitWorld {
            streets: StreetIndex::build([]),
            occlusion: pcg::regional_occlusion(&records, ranges.as_ref(), &measured).unwrap(),
        };
        pipeline::plan_building(&records[0], &world, 0, 0.).unwrap()
    };
    let joined = std::slice::from_ref(&wing);
    let flat = Some([0, 0]);
    let exposed = plan(joined, flat, true);
    let edge = exposed.frame.edges.iter().find(|e| e.start.z == 0. && e.end.z == 0.).unwrap().index;
    let panes = openings(&exposed.plan, edge);
    assert_eq!(exposed.plan.envelope.roof_top, 39.);
    for row in 2..13 {
        assert!(panes.iter().any(|p| p.1 == row), "missing exposed row {row}");
    }
    for (kind, row, [s0, s1, y0, y1]) in &panes {
        assert!(kind == "punched" && *row >= 2 && *y0 >= 6.3);
        let crosses = |p: &eo_kit::elevation::Part| {
            p.edge == Some(edge) && p.s0 < *s1 - 1e-4 && p.s1 > *s0 + 1e-4
                && p.y0 < *y1 - 1e-4 && p.y1 > *y0 + 1e-4
        };
        assert!(exposed.plan.parts.iter().any(|p| p.kind == "glass" && crosses(p)));
        assert!(!exposed.plan.parts.iter().any(|p| p.kind == "wall" && p.is_box() && crosses(p)));
    }
    assert!(!exposed.plan.parts.iter().any(|p| p.edge == Some(edge) && p.kind.starts_with("balcony")));

    // Even when the lowest stitch is flush, +0.56 m at another
    // stitch leaves just 0.29 m from the upper window to the roof.
    let raised = openings(&plan(joined, Some([0, 560]), true).plan, edge);
    assert!(raised.iter().all(|p| p.1 > 2 && p.2[2] >= 6.56 + 0.3));
    assert!(raised.iter().any(|p| p.1 == 3));
    assert!(openings(&plan(joined, flat, false).plan, edge).is_empty());
    assert!(openings(&plan(joined, None, true).plan, edge).is_empty());

    let mut high = wing.clone();
    high.tags.insert("building:levels".into(), "13".into());
    let mut unknown = wing.clone();
    unknown.tags.remove("building:levels");
    let mut other = wing.clone();
    other.parent = Some(("osm/way".into(), 101));
    let mut detached = wing.clone();
    for p in &mut detached.outer {
        p[1] -= 0.5;
    }
    for blocked in [high, unknown, other, detached] {
        assert!(openings(&plan(&[blocked], flat, true).plan, edge).is_empty());
    }

    // A thin, taller part between probes must still shield the whole bay.
    let (_, _, [a, b, ..]) = panes[0];
    let x = exposed.frame.edges[edge].basis.at(a + (b - a) * 0.2, 0.).0;
    let mut cap = part(43, "5", 100);
    cap.outer = vec![[x, -0.9], [x + 0.02, -0.9], [x + 0.02, -0.5], [x, -0.5]];
    let capped = plan(&[wing, cap], flat, true);
    let limited = openings(&capped.plan, edge);
    let here = |p: &(String, usize, [f64; 4])| p.2[0] == a && p.2[1] == b;
    assert!(!limited.iter().any(here));
    assert!(limited.iter().any(|p| !here(p) && p.1 == 2));
}

#[test]
fn pcg_region_neighborhood_uses_full_bay_clearance() {
    let _still = crate::settings_still();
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

#[test]
fn pcg_region_neighborhood_clearance_uses_centered_rigid_bay() {
    let _still = crate::settings_still();
    let mut f = region_feature("office");
    f.outer = vec![[0., 0.], [5.6, 0.], [5.6, 9.], [0., 9.]];
    let record = pcg::record_with_neighborhood(f, pcg::BERLIN, None, None).unwrap();
    let road = [[-5., -4.], [12., -4.]];
    let world = |neighbor: Option<f64>| {
        let mut shapes = vec![(0, record.polygon.clone(), record.height)];
        if let Some(s) = neighbor {
            // The road anchors the front's orientation; use a tiny adjacent
            // footprint between the street-front probe points.
            shapes.push((
                1,
                vec![
                    P2::new(s - 0.03, -0.55),
                    P2::new(s + 0.03, -0.55),
                    P2::new(s + 0.03, -0.45),
                    P2::new(s - 0.03, -0.45),
                ],
                3.0,
            ));
        }
        KitWorld {
            streets: StreetIndex::build([("residential", road.as_slice())]),
            occlusion: OcclusionIndex::build(shapes),
        }
    };
    let clean = pipeline::plan_building(&record, &world(None), 0, 0.).unwrap();
    let front = clean.frame.front_edge_index;
    let edge = &clean.frame.edges[front];
    assert!(edge.start.z == 0. && edge.end.z == 0.);
    let entrance = clean.plan.edges.iter().find(|e| e.index == front).unwrap();
    assert_eq!(entrance.bays.len(), 1);
    assert!((entrance.bays[0].s0 - 1.625).abs() < 1e-6);
    assert!((entrance.bays[0].s1 - 3.975).abs() < 1e-6);
    assert!(entrance.openings.iter().any(|o| o.type_ == "entrance"));
    let world_s = |s: f64| edge.basis.at(s, 0.).0;
    let blocked = pipeline::plan_building(&record, &world(Some(world_s(3.2))), 0, 0.).unwrap();
    let margin = pipeline::plan_building(&record, &world(Some(world_s(0.8))), 0, 0.).unwrap();
    assert_eq!(blocked.frame.front_edge_index, front);
    assert_eq!(margin.frame.front_edge_index, front);
    assert!(openings(&blocked.plan, front).is_empty());
    assert_eq!(openings(&clean.plan, front), openings(&margin.plan, front));
}

#[test]
fn pcg_region_neighborhood_rejects_its_own_opposite_courtyard_wing() {
    let _still = crate::settings_still();
    let mut f = region_feature("apartments");
    f.outer = vec![
        [0., 0.],
        [8., 0.],
        [8., 8.],
        [4.8, 8.],
        [4.8, 2.],
        [3., 2.],
        [3., 8.],
        [0., 8.],
    ];
    f.tags.insert("roof:shape".into(), "flat".into());
    f.tags.remove("roof:height");
    let record = pcg::record_with_neighborhood(f, pcg::BERLIN, None, None).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([(0, record.polygon.clone(), record.height)]),
    };
    let plan = pipeline::plan_building(&record, &world, 0, 0.).unwrap();
    let inner: Vec<_> = plan
        .frame
        .edges
        .iter()
        .filter(|e| [3.0, 4.8].contains(&e.start.x) && e.start.x == e.end.x)
        .collect();
    assert_eq!(inner.len(), 2);
    for edge in inner {
        assert!(
            openings(&plan.plan, edge.index).is_empty(),
            "the opposite wing is less than 2m away"
        );
        assert!(
            !plan
                .plan
                .parts
                .iter()
                .any(|p| p.edge == Some(edge.index) && p.kind.starts_with("balcony"))
        );
    }
    assert!(plan.plan.edges.iter().any(|e| !e.openings.is_empty()));
}

#[test]
fn pcg_region_neighborhood_canberra_uses_recorded_campus_programs() {
    let _still = crate::settings_still();
    let raw = include_bytes!("../../eo-app/tests/osm-derived/v1/canberra.json");
    let features = eo_data::osm_buildings::read(raw, |lat, lon| {
        [(lon - 149.1186) * 90_800., (lat + 35.278) * 111_000.]
    })
    .unwrap();
    let profile = pcg::Profile {
        name: "Canberra",
        wall: "brick-running-bond",
        facade_rule: "Window+",
        ..pcg::SAN_FRANCISCO
    };
    let records: Vec<_> = features
        .into_iter()
        .map(|f| pcg::record_with_neighborhood(f, profile, None, None).unwrap())
        .collect();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build(
            records
                .iter()
                .enumerate()
                .map(|(i, r)| (i as u32, r.polygon.clone(), r.height)),
        ),
    };
    assert_eq!(records.len(), 4);
    for (i, rec) in records.iter().enumerate() {
        let plan = pipeline::plan_building(rec, &world, i as u32, 0.).unwrap();
        let expected = match rec.name.as_str() {
            "Hancock Library East Wing" => "campus-library",
            "FSES Field Services" | "Central Plant Building" => "campus-services",
            "Sports Centre and Pool" => "sports-hall",
            name => panic!("unknown fixture {name}"),
        };
        assert_eq!(plan.plan.extra["pcg"]["neighborhoodFamily"], expected);
        assert_eq!(plan.plan.material("wall"), Some("brick-running-bond"));
        let cooked = pcg::cook_package(rec, &world, i as u32).unwrap();
        assert_eq!(cooked.key.to_string(), rec.key);
        assert!(cooked.mesh.triangles() > 12 && cooked.collision().count() > 0);
        eprintln!(
            "canberra {expected}: {} triangles {} openings",
            cooked.mesh.triangles(),
            plan.plan.edges.iter().flat_map(|e| &e.openings).count()
        );
    }
}
