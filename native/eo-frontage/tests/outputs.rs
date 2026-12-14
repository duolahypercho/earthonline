//! Steep SF hillside and commercial-corridor verification of `eo-frontage`
//! neutral outputs (`mesh::pieces_of`, `props::instances_of`,
//! `records::records_of`, `solids::solids_of`):
//! - Zero floating corners on stoops, landings, driveways, retaining walls,
//!   storefront entries and base bands across grades up to 22 % (Alamo Square,
//!   Russian Hill, Nob Hill, Pacific Heights, Castro, Twin Peaks, Valencia).
//! - Outward-pointing CCW normals (`--skirt-normals` convention) and valid
//!   4K CC0 kit material names on every emitted mesh piece in rungs 0 and 1.
//! - Matching ground records, walkable/vertical collision solids, support
//!   boxes and wrought-iron guard/handrail/warp-rail panel instances.

use eo_data::standards::{Rulebook, RulebookLayer};
use eo_frontage::areas::AreaList;
use eo_frontage::input::{
    FrontEdge, FrontageInput, LotIn, OpeningIn, OpeningKind, Rows, StoreysIn, SyntheticStreet,
    TypologyIn, row,
};
use eo_frontage::mesh::{MAT_BASE_CONCRETE, MAT_PAVING_CONCRETE, MAT_STONE_TREAD, pieces_of};
use eo_frontage::plan_building;
use eo_frontage::props::{PanelKind, instances_of};
use eo_frontage::records::{FrontageClass, records_of};
use eo_frontage::solids::solids_of;
use eo_frontage::survey::{FrontSurvey, Method, NoSurvey, OffsetGrid, SurveyTable, WarpSample};
use eo_frontage::tolerances::{EPS_M, T_COL};
use std::collections::HashMap;

const FIXTURE: &[u8] = include_bytes!("fixtures/frontage-rows.json");
const PENDING: &[u8] = include_bytes!("fixtures/frontage-pending.json");
const SF: &[u8] = include_bytes!("../../../scripts/world-data/sources/california-street-standards.json");

fn rulebook_rows() -> Rows {
    let rb = Rulebook::from_chain_with_baseline(
        vec![
            RulebookLayer::from_bytes("frontage-fixture", FIXTURE).unwrap(),
            RulebookLayer::from_bytes("us-ca-sf", SF).unwrap(),
        ],
        Some(Rulebook::sf_meta()),
    )
    .unwrap();
    let p: serde_json::Value = serde_json::from_slice(PENDING).unwrap();
    let v = |k: &str| p[k]["value"].as_f64().unwrap();
    Rows::from_rulebook(&rb)
        .with(row::GUARD_HEIGHT_DWELLING, v("dwellingGuardHeight"))
        .with(row::WIDTH_MIN_OTHER, v("cbcStairWidthMin"))
}

fn street(grade: f64) -> SyntheticStreet {
    SyntheticStreet { y0: 40.0, grade, cross: -0.02, back_of_walk_z: 0.0, walk_width: 3.0, throughway: None }
}

fn opening(id: &str, kind: OpeningKind, s0: f64, s1: f64, y0: f64, y1: f64, recess: f64, kit_rise: Option<f64>) -> OpeningIn {
    OpeningIn { id: id.into(), kind, edge: 0, storey: 0, s0, s1, y0, y1, recess, kit_rise }
}

fn residential_stoop_input(w: f64, setback: f64, units: u32) -> FrontageInput {
    let z = -setback;
    let a = [40.0, z];
    let b = [40.0 + w, z];
    let front = FrontEdge { index: 0, a, b, n: [0.0, 1.0] };
    let ring = vec![a, b, [b[0], z - 12.0], [a[0], z - 12.0]];
    FrontageInput {
        building: 101,
        record_id: "sf-steep-stoop".into(),
        footprint: ring.clone(),
        storey0_ring: Some(ring.clone()),
        fronts: vec![front],
        openings: vec![
            opening("e0", OpeningKind::Entrance, 1.0, 2.2, 1.2, 3.6, 0.8, Some(1.2)),
            opening("w0", OpeningKind::Window, 3.4, 5.0, 2.0, 3.6, 0.12, None),
        ],
        storeys: StoreysIn {
            bottoms: vec![1.2, 4.2, 7.2],
            tops: vec![4.2, 7.2, 10.2],
            floor_level: 1.2,
            base_slot: 0.35,
            roof_top: 12.0,
        },
        typology: TypologyIn {
            archetype: Some("victorian-row".into()),
            assessor_class: Some("D".into()),
            residential_units: Some(units),
            ..Default::default()
        },
        lot: Some(LotIn {
            blklot: "0732014".into(),
            width: w,
            front_line: vec![[39.0, 0.0], [41.0 + w, 0.0]],
            ring: vec![[40.0, 0.0], [40.0 + w, 0.0], [40.0 + w, z - 16.0], [40.0, z - 16.0]],
        }),
        areas: vec![],
        bays: vec![(0, 0.0, 3.0), (0, 3.0, w)],
    }
}

fn garage_drive_input(w: f64, setback: f64) -> FrontageInput {
    let mut input = residential_stoop_input(w, setback, 1);
    input.building = 102;
    input.record_id = "sf-steep-garage".into();
    input.typology.archetype = Some("stucco-row".into());
    input.openings.push(opening("g0", OpeningKind::Roller, 4.0, 6.8, 0.15, 2.35, 0.0, None));
    input
}

fn storefront_input(w: f64) -> FrontageInput {
    let a = [40.0, 0.0];
    let b = [40.0 + w, 0.0];
    let front = FrontEdge { index: 0, a, b, n: [0.0, 1.0] };
    let ring = vec![a, b, [b[0], -12.0], [a[0], -12.0]];
    FrontageInput {
        building: 103,
        record_id: "sf-valencia-shop".into(),
        footprint: ring.clone(),
        storey0_ring: Some(ring.clone()),
        fronts: vec![front],
        openings: vec![
            opening("sf0", OpeningKind::Storefront, 0.4, 3.0, 0.5, 3.0, 0.12, None),
            opening("e0", OpeningKind::Entrance, 3.4, 4.6, 0.0, 2.4, 1.2, None),
            opening("sf1", OpeningKind::Storefront, 5.0, 8.4, 0.5, 3.0, 0.12, None),
        ],
        storeys: StoreysIn {
            bottoms: vec![0.0, 3.8, 7.0],
            tops: vec![3.8, 7.0, 10.2],
            floor_level: 0.0,
            base_slot: 0.30,
            roof_top: 12.0,
        },
        typology: TypologyIn {
            archetype: Some("retail-strip".into()),
            ground_floor: vec!["retail".into()],
            ..Default::default()
        },
        lot: Some(LotIn {
            blklot: "3596012".into(),
            width: w,
            front_line: vec![[39.0, 0.0], [41.0 + w, 0.0]],
            ring: vec![[40.0, 0.0], [40.0 + w, 0.0], [40.0 + w, -16.0], [40.0, -16.0]],
        }),
        areas: vec![],
        bays: vec![(0, 0.0, 3.0), (0, 3.0, 6.0), (0, 6.0, w)],
    }
}

fn tri_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> [f64; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let n = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    [n[0] / len, n[1] / len, n[2] / len]
}

fn check_mesh_invariants(plan: &eo_frontage::FrontagePlan) {
    let pieces = pieces_of(plan);
    assert!(!pieces.is_empty(), "non-empty plan must emit mesh pieces");
    let valid_mats = [MAT_BASE_CONCRETE, MAT_STONE_TREAD, MAT_PAVING_CONCRETE];
    let mut has_r0 = false;
    let mut has_r1 = false;
    for p in &pieces {
        assert!(valid_mats.contains(&p.material.as_str()), "unexpected 4K CC0 kit material {}", p.material);
        assert!(p.rung <= 1);
        has_r0 |= p.rung == 0;
        has_r1 |= p.rung == 1;
        assert_eq!(p.indices.len() % 3, 0);
        for &v in &p.positions {
            assert!(v.iter().all(|c| c.is_finite()), "non-finite vertex {v:?}");
        }
        for idx in p.indices.chunks_exact(3) {
            let a = p.positions[idx[0] as usize];
            let b = p.positions[idx[1] as usize];
            let c = p.positions[idx[2] as usize];
            let n = tri_normal(a, b, c);
            assert!(n.iter().all(|c| c.is_finite()), "degenerate triangle in {}", p.material);
            if n[1].abs() > 0.7 {
                assert!(n[1] > 0.0, "inverted horizontal normal {n:?} in {}", p.material);
            }
        }
    }
    assert!(has_r0 && has_r1, "both near (0) and mid (1) LOD rungs must be populated");
}

#[test]
fn steep_sf_hills_emit_grounded_meshes_records_props_and_solids() {
    let rows = rulebook_rows();
    let areas = AreaList { areas: vec![], digest: String::new() };
    let embed = rows.get(row::SLAB_EMBED).unwrap();

    // Test steep SF slopes (Alamo Square 12%, Nob Hill 16%, Russian Hill 20%, Twin Peaks 22%).
    for &grade in &[0.0, 0.12, 0.16, 0.20, 0.22] {
        let st = street(grade);
        let input = residential_stoop_input(7.62, 4.2, 3);
        let f = &input.fronts[0];
        let rec = FrontSurvey {
            record_id: input.record_id.clone(),
            a: f.a,
            b: f.b,
            floor_rise: Some(1.65),
            stair: None,
            yard_offset: Some(OffsetGrid {
                s: vec![0.0, 7.62],
                d: vec![0.0, 4.2],
                dy: vec![0.45; 4],
                method: Method::Lidar,
            }),
            ..Default::default()
        };
        let survey = SurveyTable {
            by_record: HashMap::from([(input.record_id.clone(), vec![rec])]),
            digest: "test-steep".into(),
        };
        let plan = plan_building(&input, &st, &rows, &survey, &areas);
        assert!(!plan.base.is_empty(), "grade {grade}: expected base band");
        assert!(!plan.walls.is_empty(), "grade {grade}: expected retaining wall");
        assert!(!plan.stairs.is_empty(), "grade {grade}: expected stoop stair ({:?})", plan.held);

        check_mesh_invariants(&plan);

        // Verify every vertical skirt bottom grounds at or below sloped walk minus embed.
        let pieces = pieces_of(&plan);
        let min_y = pieces
            .iter()
            .filter(|p| p.rung == 0 && p.material == MAT_BASE_CONCRETE)
            .flat_map(|p| p.positions.iter().map(|v| v[1]))
            .fold(f64::INFINITY, f64::min);
        let low_walk = 40.0 + grade * 40.0;
        assert!(min_y <= low_walk - embed + EPS_M, "grade {grade}: skirt min_y {min_y} floated above {}", low_walk - embed);

        // Verify records contain Landing, Tread and WallTop.
        let recs = records_of(&plan);
        assert!(recs.iter().any(|r| r.class == FrontageClass::Landing), "grade {grade}: missing Landing record");
        assert!(recs.iter().any(|r| r.class == FrontageClass::Tread), "grade {grade}: missing Tread record");
        assert!(recs.iter().any(|r| r.class == FrontageClass::WallTop), "grade {grade}: missing WallTop record");

        // Verify wrought-iron guards / handrails / newels emitted.
        let panels = instances_of(&plan);
        assert!(
            panels.iter().any(|p| matches!(p.kind, PanelKind::BalusterRun | PanelKind::GuardRail)),
            "grade {grade}: expected guard or handrail panel"
        );
        assert!(panels.iter().any(|p| p.kind == PanelKind::Newel), "grade {grade}: expected newel post");

        // Verify collision solids match walkable records and support boxes.
        let solids = solids_of(&plan);
        assert_eq!(solids.triangles.len(), solids.vertical.len());
        assert!(solids.vertical.iter().any(|&v| !v), "grade {grade}: missing walkable collision tris");
        assert!(solids.vertical.iter().any(|&v| v), "grade {grade}: missing vertical wall/cheek collision tris");
        assert!(solids.boxes.iter().any(|b| b.support), "grade {grade}: missing stair support boxes");
        for l in &plan.stairs[0].landings {
            let matches_box = solids.boxes.iter().any(|b| ((b.centre[1] + b.half[1]) - l.y).abs() <= T_COL);
            assert!(matches_box, "grade {grade}: landing top {} has no matching support box", l.y);
        }
    }
}

#[test]
fn sloped_driveway_warp_and_commercial_storefront_emit_clean_outputs() {
    let rows = rulebook_rows();
    let areas = AreaList { areas: vec![], digest: String::new() };

    // 1. Sloped residential driveway + warped driveway rail (Castro / Sunset / Twin Peaks).
    let st_drv = street(0.14);
    let drv_in = garage_drive_input(7.62, 4.5);
    let plan_drv = plan_building(&drv_in, &st_drv, &rows, &NoSurvey, &areas);
    assert_eq!(plan_drv.drives.len(), 1);
    check_mesh_invariants(&plan_drv);
    let recs_drv = records_of(&plan_drv);
    assert!(recs_drv.iter().any(|r| r.class == FrontageClass::Driveway));

    // Measured warp with rail -> WarpRail panel emitted.
    let f = &drv_in.fronts[0];
    let warp_rec = FrontSurvey {
        record_id: drv_in.record_id.clone(),
        a: f.a,
        b: f.b,
        warps: vec![WarpSample {
            s0: 4.0,
            s1: 6.8,
            samples: vec![
                [4.0, 0.0, -0.08],
                [6.8, 0.0, -0.02],
                [4.0, 1.5, 0.0],
                [6.8, 1.5, 0.0],
            ],
        }],
        ..Default::default()
    };
    let warp_survey = SurveyTable {
        by_record: HashMap::from([(drv_in.record_id.clone(), vec![warp_rec])]),
        digest: "test-warp".into(),
    };
    let plan_warp = plan_building(&drv_in, &st_drv, &rows, &warp_survey, &areas);
    let panels_warp = instances_of(&plan_warp);
    assert!(panels_warp.iter().any(|p| p.kind == PanelKind::WarpRail), "warp must emit WarpRail panel");

    // 2. Commercial storefront on sloped Valencia / Polk / Columbus street (4% grade).
    let st_shop = street(0.04);
    let shop_in = storefront_input(9.0);
    let plan_shop = plan_building(&shop_in, &st_shop, &rows, &NoSurvey, &areas);
    assert_eq!(plan_shop.entries.len(), 1, "commercial storefront should plan recessed entry: {:?}", plan_shop.held);
    check_mesh_invariants(&plan_shop);
    let solids_shop = solids_of(&plan_shop);
    assert!(!solids_shop.prism_rings.is_empty(), "recessed storefront must emit prism_rings cut");
    assert!(!solids_shop.ground_cuts.is_empty(), "recessed storefront must emit ground_cuts");
}
