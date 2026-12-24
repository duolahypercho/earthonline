use super::*;
use crate::arbor::species::SpeciesTable;
use crate::veg_region::{MapTree, MapTreeRow};

fn tags(v: &[(&str, &str)]) -> Tags {
    v.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn key(s: &StandIn) -> Option<&'static str> {
    s.row.map(|r| SpeciesTable::get().unwrap().rows[r].key.as_str())
}

/// Every plant of the list: a model and how it was found, or "not drawn".
#[test]
fn every_listed_plant_has_a_model_or_is_reported() {
    let c = Catalog::get();
    let street = &crate::eztree::EzData::get().unwrap().street.species;
    let mut count = BTreeMap::new();
    for p in &c.plants {
        let s = of_plant(p);
        *count.entry(s.step).or_insert(0) += 1;
        println!("{:28} {:10} {}", p.id, s.step.name(), key(&s).or(s.street.as_deref()).unwrap_or("-"));
        assert_eq!(s, of_plant(p), "{} is stable", p.id);
        match s.step {
            Step::Ground => assert!(matches!(p.draw, Draw::Ground(_)) && s.row.is_none(), "{}", p.id),
            Step::NotDrawn => assert!(!p.form.is_tree() && s.row.is_none() && s.street.is_none(), "{}", p.id),
            _ => {
                let form = s.street.as_deref().unwrap_or_else(|| panic!("{} has no street form", p.id));
                assert!(form == "palm" || street.iter().any(|x| x == form), "{}: {form}", p.id);
                assert!(s.row.is_some() || form == "palm", "{}", p.id);
                assert!(s.row.is_none_or(|r| survey_models::index(r).is_some()), "{}", p.id);
            }
        }
        if p.form == Form::Palm {
            assert_eq!((s.street.as_deref(), s.row), (Some("palm"), None), "{}", p.id);
        }
    }
    println!("{count:?}");
    let of = |id: &str| of_plant(c.plants.iter().find(|p| p.id == id).unwrap());
    let has = |id: &str, step: Step, row: &str| assert_eq!((of(id).step, key(&of(id))), (step, Some(row)), "{id}");
    has("tilia-cordata", Step::Species, "Tilia cordata");
    has("platanus-x-hispanica", Step::Species, "Platanus x hispanica");
    has("arbutus-marina", Step::Species, "Arbutus 'Marina'");
    // no spruce model: the family's nearest conifer.
    assert_eq!(of("picea-abies").step, Step::Family);
    assert!(key(&of("picea-abies")).is_some_and(|k| family_of(k) == Some("Pinaceae")));
    assert_eq!(of("ceiba-pentandra").step, Step::Genus);
}

#[test]
fn every_listed_genus_has_a_family() {
    for p in &Catalog::get().plants {
        assert!(family_of(&p.latin).is_some(), "{}", p.latin);
    }
}

#[test]
fn a_mapped_name_chooses_the_model_in_any_city() {
    let c = Catalog::get();
    let one = |t: &[(&str, &str)], region: &str| {
        let survey = TreeSurvey { trees: vec![MapTree { key: 7, pos: [1.0, 2.0], tags: tags(t) }], rows: vec![] };
        planted(c, &survey, region).remove(0)
    };
    // not in Berlin's list, but the map says what it is.
    let t = one(&[("species", "Robinia pseudoacacia")], "berlin");
    assert_eq!((t.stand_in.step, key(&t.stand_in), t.mapped_name), (Step::Species, Some("Robinia pseudoacacia"), true));
    let t = one(&[("genus", "Ulmus")], "australia");
    assert_eq!(t.stand_in.step, Step::Genus);
    assert!(key(&t.stand_in).unwrap().starts_with("Ulmus "));
    let t = one(&[("species", "Washingtonia robusta")], "berlin");
    assert_eq!(t.stand_in.street.as_deref(), Some("palm"));
    // mapped sizes stay.
    let t = one(&[("species", "Robinia pseudoacacia"), ("height", "7"), ("diameter_crown", "3")], "berlin");
    assert_eq!((t.height_m, t.crown_m), (7.0, 3.0));
    // a name no data knows falls back to the region's pick.
    let t = one(&[("species", "Nullus nullus")], "berlin");
    assert!(!t.mapped_name && t.stand_in.row.is_some());
}

#[test]
fn rows_and_nodes_with_one_id_keep_their_own_tags() {
    let c = Catalog::get();
    let survey = TreeSurvey {
        trees: vec![MapTree { key: 5, pos: [500.0, 0.0], tags: tags(&[("species", "Tilia cordata")]) }],
        rows: vec![MapTreeRow { key: 5, line: vec![[0.0, 0.0], [40.0, 0.0]], tags: tags(&[("species", "Ginkgo biloba")]) }],
    };
    let got = planted(c, &survey, "berlin");
    assert_eq!(key(&got[0].stand_in), Some("Tilia cordata"));
    assert!(got.len() > 2 && got[1..].iter().all(|t| key(&t.stand_in) == Some("Ginkgo biloba")));
}

#[test]
fn a_mapped_species_with_a_height_keeps_its_own_proportions() {
    let c = Catalog::get();
    let survey = TreeSurvey {
        trees: vec![MapTree { key: 7, pos: [1.0, 2.0], tags: tags(&[("species", "Liquidambar styraciflua"), ("height", "30")]) }],
        rows: vec![],
    };
    let t = planted(c, &survey, "berlin").remove(0);
    let row = &kinship().rows[t.stand_in.row.unwrap()];
    assert_eq!((t.stand_in.step, key(&t.stand_in)), (Step::Species, Some("Liquidambar styraciflua")));
    let want = 30.0 * mid(row.spread_m.unwrap()) / mid(row.height_m.unwrap());
    assert_eq!(t.height_m, 30.0);
    assert!((t.crown_m - want).abs() < 1e-3, "{} against {want}", t.crown_m);
}
