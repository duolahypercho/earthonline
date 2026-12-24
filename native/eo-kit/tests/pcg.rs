use eo_data::{
    lidar_buildings::{BuildingMassing, RoofForm},
    osm_buildings::{Footprint, Tags},
};
use eo_kit::{
    grammar::{Error, Grammar, Module},
    pcg,
    pipeline::{self, KitWorld},
    street::{OcclusionIndex, StreetIndex},
};

#[test]
fn pcg_expansion_reserves_minima_competes_in_rounds_and_only_scales_flexible_symbols() {
    let _still = crate::settings_still();
    let modules = [
        Module {
            symbol: "A",
            size: 2.,
            scalable: true,
        },
        Module {
            symbol: "B",
            size: 3.,
            scalable: false,
        },
        Module {
            symbol: "Gate",
            size: 5.,
            scalable: false,
        },
    ];
    let fit = |s: &str, len| Grammar::compile(s, &modules).unwrap().fit(len, 42);
    let symbols = |s: &str, len| {
        fit(s, len)
            .unwrap()
            .spans
            .iter()
            .map(|m| m.symbol)
            .collect::<String>()
    };
    assert_eq!(symbols("A*, Gate, B*", 16.), "AAGateBB");
    assert_eq!(symbols("[A,B]2, <Gate,B,A>", 13.), "ABABB");
    assert_eq!(symbols("{Gate:127,[A,B]:2,A:1}+", 2.), "A");
    let f = fit("[A,B]+", 6.25).unwrap();
    assert_eq!(
        (
            f.spans[0].end,
            f.spans[1].start,
            f.spans[1].end,
            f.remaining
        ),
        (3.25, 3.25, 6.25, 0.)
    );
    assert_eq!(fit("B+", 7.).unwrap().remaining, 1.);
    assert_eq!(fit("[A,B]+", 4.), Err(Error::TooShort));
    for bad in ["[A", "A,", "{B:128}", "Missing", "[B]9999999", "A**", "{}"] {
        assert!(Grammar::compile(bad, &modules).is_err(), "{bad}");
    }
    assert_eq!(fit("[[A]4096]4096", 1e10), Err(Error::Limit));
}

#[test]
fn pcg_weighted_stream_is_stable_and_fit_aware() {
    let _still = crate::settings_still();
    let modules = ["A", "B"].map(|symbol| Module {
        symbol,
        size: 1.,
        scalable: false,
    });
    let g = Grammar::compile("{A:1,B:1}*", &modules).unwrap();
    let f = g.fit(8., 42).unwrap();
    assert_eq!(
        f.spans.iter().map(|s| s.symbol).collect::<String>(),
        "AABBBABB"
    );
    assert_ne!(f, g.fit(8., 43).unwrap());
}

fn courtyard() -> Footprint {
    Footprint {
        source: "osm/relation".into(),
        key: 17,
        outer: vec![[0., 0.], [24., 0.], [24., 18.], [0., 18.]],
        holes: vec![vec![[9., 6.], [15., 6.], [15., 12.], [9., 12.]]],
        tags: Tags::from([
            ("building".into(), "apartments".into()),
            ("building:material".into(), "brick".into()),
            ("building:levels".into(), "3".into()),
            ("height".into(), "12 m".into()),
            ("roof:shape".into(), "gabled".into()),
            ("roof:height".into(), "3".into()),
        ]),
        parent: None,
    }
}

fn plan(f: Footprint, ground: f64, survey: Option<BuildingMassing>) -> pipeline::Planned {
    let record = pcg::record(f, pcg::BERLIN, None, survey).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([(0, record.polygon.clone(), record.height)]),
    };
    pipeline::plan_building(&record, &world, 0, ground).unwrap()
}

#[test]
fn pcg_keeps_local_trade_and_distinguishes_an_unsupported_roof_from_a_mapped_flat() {
    let _still = crate::settings_still();
    let mut f = courtyard();
    f.source = "osm/way".into();
    f.holes.clear();
    f.tags.insert("roof:shape".into(), "mansard".into());
    f.tags.remove("roof:height");
    let mut local = pcg::record(f.clone(), pcg::SAN_FRANCISCO, None, None).unwrap();
    local.shop = "bakery".into();
    let record = pcg::record(f.clone(), pcg::SAN_FRANCISCO, Some(&local), None).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([(0, record.polygon.clone(), record.height)]),
    };
    let p = pipeline::plan_building(&record, &world, 0, 0.).unwrap();
    assert_eq!(p.classified.trade_tag, "bakery");
    assert_eq!(p.plan.extra["pcg"]["roofSource"], "inferred-flat");
    assert_eq!(p.plan.extra["pcg"]["tags"]["roof:shape"], "mansard");
    let g = pcg::cook("osm/way", f.key, &p).unwrap();
    let mut shades = 0;
    for part in p.plan.parts.iter().filter(|p| p.kind == "awning") {
        shades += 1;
        assert!(g.parts.iter().any(|r| r.id == part.id && !r.collision));
        let front = &p.plan.edges[p.frame.front_edge_index];
        assert!(
            front
                .openings
                .iter()
                .any(|op| op.type_ == "storefront" && op.s0 >= part.s0 && op.s1 <= part.s1)
        );
        assert!(
            front
                .openings
                .iter()
                .filter(|op| op.type_ == "entrance")
                .all(|op| op.s0 >= part.s1 || op.s1 <= part.s0)
        );
    }
    assert!(shades > 0);
    f.tags.insert("roof:shape".into(), "flat".into());
    assert_eq!(
        plan(f, 0., None).plan.extra["pcg"]["roofSource"],
        "osm-shape"
    );
}

#[test]
fn pcg_courtyard_roof_respects_area_height_normals_ranges_and_glass() {
    let _still = crate::settings_still();
    let p = plan(courtyard(), 107., None);
    assert_eq!(p.plan.storeys.len(), 3);
    assert_eq!(p.plan.material("wall"), Some("brick-running-bond"));
    assert_eq!(p.classified.height_source, "osm-height");
    assert!(p.plan.parts.iter().any(|part| part.kind == "balcony-slab"));
    let g = pcg::cook("osm/relation", 17, &p).unwrap();
    assert!(pcg::cook("osm/way", 17, &p).is_err());
    assert_eq!(g.origin[1], 107.);
    assert!((g.local_bounds[1][1] - 12.).abs() < 1e-6);
    let mut area = 0.;
    let mut glass = 0;
    for (i, (name, _, group)) in g.mesh.groups.iter().enumerate() {
        let mut start = 0;
        for part in g.parts.iter().filter(|p| p.group == i) {
            assert_eq!(part.indices.start, start);
            start = part.indices.end;
            if pipeline::kit_spec_is_glass(name) == Some(true) {
                assert!(!part.collision);
                glass += 1;
            }
        }
        assert_eq!(start, group.indices.len());
        for t in 0..group.triangles() {
            let [a, b, c] = g.uv0(i, t).expect("nondegenerate UV0");
            assert!(((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() > 1e-12);
        }
        if name != "composition-shingle" {
            continue;
        }
        for tri in group.indices.chunks_exact(3) {
            let n = group.normals[tri[0] as usize];
            if n[1] < 0. {
                continue;
            }
            let [a, b, c] = [0, 1, 2].map(|i| group.positions[tri[i] as usize]);
            let signed = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
            assert!(signed > 0. && n[1] > 0. && n[1] < 1.);
            area += 0.5 * signed;
            let x = (a[0] + b[0] + c[0]) / 3.;
            let z = (a[2] + b[2] + c[2]) / 3.;
            assert!(!((9.0..15.).contains(&x) && (6.0..12.).contains(&z)));
        }
    }
    assert!(glass > 0);
    assert!((area - 396.).abs() < 1e-6, "roof area {area}");
    assert!(g.collision().count() > 0 && g.collision().count() < g.mesh.triangles());
    for e in &p.plan.edges {
        for a in &e.openings {
            assert!(a.s0 >= 0. && a.s1 <= e.length && a.s0 < a.s1 && a.y0 < a.y1);
            for b in &e.openings {
                if a.id != b.id {
                    assert!(a.s1 <= b.s0 || b.s1 <= a.s0 || a.y1 <= b.y0 || b.y1 <= a.y0);
                }
            }
        }
    }
}

#[test]
fn pcg_survey_overrides_tags_and_raised_parts_keep_the_ground_datum() {
    let _still = crate::settings_still();
    let mut f = courtyard();
    f.tags.insert("min_height".into(), "3".into());
    f.tags.insert("building:min_level".into(), "1".into());
    let p = plan(
        f.clone(),
        -25.,
        Some(BuildingMassing {
            form: RoofForm::Gable,
            eave_h: 10.,
            ridge_h: 13.,
            axis_rad: 0.,
            ..Default::default()
        }),
    );
    assert_eq!(p.classified.height_source, "lidar");
    assert_eq!(p.plan.base_y, -22.);
    assert_eq!(p.plan.storeys.len(), 2);
    let g = pcg::cook("osm/relation", 17, &p).unwrap();
    assert!((g.local_bounds[1][1] - 13.).abs() < 1e-5);
    assert!(g.local_bounds[0][1] >= 2.88 - 1e-6);
    let inferred = plan(
        {
            f.tags.remove("height");
            f
        },
        -25.,
        None,
    );
    assert_eq!(inferred.classified.height_source, "inferred-levels");
    assert_ne!(
        g.revision,
        pcg::cook("osm/relation", 17, &inferred).unwrap().revision
    );
}

#[test]
fn pcg_package_preserves_pins_while_the_city_changes_detail() {
    let _guard = crate::facade_settings();
    let record = pcg::record(courtyard(), pcg::BERLIN, None, None).unwrap();
    let world = KitWorld {
        streets: StreetIndex::build([]),
        occlusion: OcclusionIndex::build([(0, record.polygon.clone(), record.height)]),
    };
    let package = || pcg::cook_package(&record, &world, 0).unwrap();
    let ordinary = || {
        let p = pipeline::plan_building(&record, &world, 0, 0.).unwrap();
        pcg::cook("osm/relation", 17, &p).unwrap()
    };
    eo_kit::typology::set_detail(false);
    let low = ordinary();
    let pinned = package();
    eo_kit::typology::set_detail(true);
    let (high, streamed) = std::thread::scope(|scope| {
        let worker = scope.spawn(package);
        (ordinary(), worker.join().unwrap())
    });
    assert!(high.mesh.triangles() > low.mesh.triangles());
    assert_eq!(pinned.revision, streamed.revision);
    assert_eq!(pinned.origin, streamed.origin);
    assert_eq!(pinned.mesh.triangles(), streamed.mesh.triangles());
    assert!(pinned.collision().eq(streamed.collision()));
    assert!(eo_kit::typology::detail_enabled());
}
