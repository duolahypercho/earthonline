//! Stage F0 from the kit's own plans (design 3.2): real buildings of every
//! archetype, planned at base 0, read into `FrontageInput`, planned on a test
//! ground, and the fit handed back to the kit. The ground is a test double
//! (the street core's `ground_at_base` lands with the ground track, I1).

use eo_data::standards::{Rulebook, RulebookLayer};
use eo_frontage::areas::AreaList;
use eo_frontage::input::{PlaneGround, Rows, from_kit};
use eo_frontage::survey::NoSurvey;
use eo_kit::city::KitCity;
use eo_kit::frontage_fit::with_fit;
use eo_kit::pipeline::plan_building;

const FIXTURE: &[u8] = include_bytes!("fixtures/frontage-rows.json");
const SF: &[u8] = include_bytes!("../../../scripts/world-data/sources/california-street-standards.json");
/// Sample every n-th record (test input: about a thousand buildings).
const STEP: usize = 97;

#[test]
fn frontage_from_kit_plans_real_buildings_and_the_kit_takes_the_fit() {
    let rb = Rulebook::from_chain_with_baseline(vec![RulebookLayer::from_bytes("frontage-fixture", FIXTURE).unwrap(), RulebookLayer::from_bytes("us-ca-sf", SF).unwrap()], Some(Rulebook::sf_meta())).unwrap();
    let rows = Rows::from_rulebook(&rb);
    let t_lvl = rows.get(eo_frontage::input::row::LEVEL_CHANGE_MAX).unwrap();
    let root = eo_kit::repo_root().expect("repo root");
    let (_city, kc) = KitCity::load(&root).expect("city");
    // a 10 % slope across the city and a 1.5 m setback everywhere (test inputs)
    let ground = PlaneGround { y0: 20.0, gx: 0.1, gz: 0.0, setback: 1.5, walk_width: 3.0 };
    let areas = AreaList { areas: vec![], digest: String::new() };
    // the typology fields from building-metadata/v1 (assessor class, units, ground-floor uses)
    let meta = metadata(&root);
    let (mut planned, mut with_front, mut fits, mut roofs) = (0, 0, 0, 0);
    let mut kinds: std::collections::BTreeMap<String, usize> = Default::default();
    let mut why_tg: std::collections::HashMap<String, usize> = Default::default();
    for i in (0..kc.records.len()).step_by(STEP) {
        if kc.excluded.contains(&i) {
            continue;
        }
        let rec = &kc.records[i];
        let Some(f0) = plan_building(rec, &kc.world, i as u32, 0.0) else { continue };
        let fields = meta.get(&rec.key).map(eo_frontage::typology::fields_from_metadata).unwrap_or_default();
        let input = from_kit(i as u32, &f0, fields);
        planned += 1;
        // the storey-0 openings it read are the kit's, on its front edges, at base 0
        for o in &input.openings {
            assert!(input.fronts.iter().any(|f| f.index == o.edge));
            assert!(o.s1 > o.s0 && o.y1 > o.y0, "{}: opening {:?} has no extent", rec.id, o);
        }
        if input.fronts.is_empty() {
            continue;
        }
        with_front += 1;
        let plan = eo_frontage::plan_building(&input, &ground, &rows, &NoSurvey, &areas);
        *kinds.entry(format!("{:?}", plan.typology)).or_default() += 1;
        if plan.typology == eo_frontage::typology::Typology::Tg {
            let t = &input.typology;
            let roller = input.openings.iter().any(|o| o.kind == eo_frontage::input::OpeningKind::Roller);
            *why_tg.entry(format!("{}/{}/{:?}/roller={roller}", t.archetype.as_deref().unwrap_or("-"), t.assessor_class.as_deref().unwrap_or("-"), t.residential_units)).or_default() += 1;
        }
        let Some(fit) = &plan.fit else { continue };
        fits += 1;
        // the kit plans with the fit: the roof moves only by y_d (gate G13; today's base here is 0)
        let today = plan_building(rec, &kc.world, i as u32, 0.0).unwrap();
        let p = with_fit(&rec.id, fit, || plan_building(rec, &kc.world, i as u32, fit.y_d)).expect("plans with the fit");
        let moved = (p.plan.base_y + p.plan.envelope.roof_top) - (today.plan.base_y + today.plan.envelope.roof_top);
        assert!((moved - fit.y_d).abs() <= t_lvl, "{}: roof moved {moved:.4} m for y_d {:.4}", rec.id, fit.y_d);
        roofs += 1;
    }
    let mut why: Vec<_> = why_tg.into_iter().collect();
    why.sort_by(|a, b| b.1.cmp(&a.1));
    eprintln!("TG by archetype/class/units/roller: {:?}", &why[..why.len().min(12)]);
    eprintln!("from_kit: {planned} planned, {with_front} with a front, {fits} fits, {roofs} roofs checked; typologies {kinds:?}");
    assert!(with_front > 300, "{with_front} buildings with a street front");
    assert!(roofs > 300);
}

/// `building-metadata/v1` records by building key.
fn metadata(root: &std::path::Path) -> std::collections::HashMap<String, serde_json::Value> {
    let dir = root.join("public/data/sf/building-metadata/v1");
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("index.json")).expect("metadata index")).unwrap();
    let mut out = std::collections::HashMap::new();
    for t in index["tiles"].as_object().unwrap().values() {
        let file = t["file"].as_str().unwrap();
        let tile: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join(file)).unwrap()).unwrap();
        if let Some(b) = tile["buildings"].as_object() {
            for (k, v) in b {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    out
}
