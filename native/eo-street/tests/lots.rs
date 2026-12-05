//! (`--lot-surface`) The city's open-air car parks laid out from the shipped
//! data: every lot loads, the stalls stand inside their lots, and where OSM
//! records a lot's capacity the laid stalls come near it once the ground
//! plan's area factor is allowed for (stalls are real size on a scaled plan).

use eo_street::lots::{LotSet, StallKind};

#[test]
fn the_city_lots_lay_out_near_their_recorded_capacity() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").unwrap();
    let s = eo_data::groundscale::scale();
    let set = LotSet::load(&paths, &rb, s).expect("lots load");
    assert!(set.lots.len() > 1000, "{} lots", set.lots.len());
    let total = set.stall_count();
    let accessible = set.lots.iter().flat_map(|l| &l.layout.stalls).filter(|st| st.kind != StallKind::Regular).count();
    eprintln!("{} lots, {} stalls ({} accessible), plan scale {s}", set.lots.len(), total, accessible);
    assert!(total > 20_000, "{total} stalls");
    // CBC Table 11B-208.2: the lots that could not take their whole accessible count
    let short: Vec<&str> = set
        .lots
        .iter()
        .filter(|l| l.layout.required.is_some_and(|r| (l.layout.stalls.iter().filter(|st| st.kind != StallKind::Regular).count() as u32) < r.accessible))
        .map(|l| l.osm.as_str())
        .collect();
    eprintln!("{} of {} laid lots short of their CBC accessible count: {:?}", short.len(), set.lots.iter().filter(|l| !l.layout.stalls.is_empty()).count(), &short[..short.len().min(10)]);
    assert!(short.len() * 50 <= set.lots.len(), "{} lots short of the CBC count", short.len());
    // capacity: OSM `capacity` where tagged
    let parks: serde_json::Value = serde_json::from_slice(&eo_data::read_maybe_gzip(&paths.sf("sf-lots-parks.json.gz")).unwrap()).unwrap();
    let cap: std::collections::HashMap<String, f64> = parks["lots"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|l| Some((l["osm"].as_str()?.to_string(), l["capacity"].as_f64().filter(|c| *c >= 10.0)?)))
        .collect();
    let mut ratios: Vec<f64> = set
        .lots
        .iter()
        .filter_map(|l| cap.get(&l.osm).map(|c| l.layout.stalls.len() as f64 / (c * s * s)))
        .collect();
    ratios.sort_by(f64::total_cmp);
    assert!(ratios.len() >= 20, "{} lots with a capacity", ratios.len());
    let median = ratios[ratios.len() / 2];
    eprintln!("laid / (recorded capacity x plan area factor) over {} lots: median {median:.2}, quartiles {:.2} {:.2}", ratios.len(), ratios[ratios.len() / 4], ratios[3 * ratios.len() / 4]);
    assert!((0.7..=1.3).contains(&median), "median {median}");
}
