use eo_data::osm_buildings::read;
use serde_json::json;

#[test]
fn osm_buildings_associate_a_survey_chord_without_snapping_its_vertices() {
    let point = |x, z| json!({"lat":z,"lon":x});
    let data = json!({"elements":[
        {"type":"way","id":100,"tags":{"building":"apartments"},
            "geometry":[point(0.,0.),point(10.,0.),point(10.,8.),point(0.,8.),point(0.,0.)]},
        {"type":"way","id":101,"tags":{"building:part":"yes"},
            "geometry":[point(0.,0.),point(5.,-0.018),point(10.,0.),point(0.,8.),point(0.,0.)]},
        {"type":"way","id":102,"tags":{"building:part":"yes"},
            "geometry":[point(0.,0.),point(5.,-0.25),point(10.,0.),point(5.,-2.),point(0.,0.)]}
    ]});
    let parts = read(&serde_json::to_vec(&data).unwrap(), |lat, lon| [lon, lat]).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].parent, Some(("osm/way".into(), 100)));
    assert_eq!(parts[0].outer[1], [5., -0.018]);
    assert_eq!(parts[1].parent, None);
}

#[test]
fn osm_buildings_join_reversed_ways_retain_holes_and_reject_missing_members() {
    let point = |x, z| json!({"lat":z,"lon":x});
    let mut input = json!({"elements":[
        {"type":"way","id":2,"tags":{"building":"yes"},"geometry":[point(0,0),point(8,0),point(8,8)]},
        {"type":"relation","id":7,"tags":{"type":"multipolygon","building":"retail","height":"40 ft"},
         "members":[
            {"type":"way","ref":3,"role":"outer","geometry":[point(0,0),point(0,8),point(8,8)]},
            {"type":"way","ref":2,"role":"outer"},
            {"type":"way","ref":4,"role":"inner","geometry":[point(2,2),point(4,4),point(4,2),point(2,2)]}
         ]}
    ]});
    let parse =
        |v: &serde_json::Value| read(&serde_json::to_vec(v).unwrap(), |lat, lon| [lon, -lat]);
    let out = parse(&input).unwrap();
    assert_eq!(out.len(), 1);
    let b = &out[0];
    assert_eq!(b.source, "osm/relation");
    assert_eq!(b.key, 7);
    assert_eq!(b.outer.len(), 4);
    assert_eq!(b.holes[0].len(), 3);
    assert_eq!(b.tag("building"), "retail");
    assert!((b.metres("height").unwrap() - 12.192).abs() < 1e-9);
    input["elements"][1]["members"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert_eq!(parse(&input).unwrap()[0].outer, b.outer);
    input["elements"][1]["members"]
        .as_array_mut()
        .unwrap()
        .pop();
    assert!(parse(&input).is_err());
}

#[test]
fn osm_buildings_source_qualified_parts_inherit_use_without_extruding_the_outline() {
    let input = json!({"elements":[
        {"type":"node","id":1,"lat":1.,"lon":1.},
        {"type":"node","id":2,"lat":1.,"lon":2.},
        {"type":"node","id":3,"lat":2.,"lon":2.},
        {"type":"node","id":4,"lat":2.,"lon":1.},
        {"type":"way","id":9,"nodes":[1,2,3,4,1],"tags":{"building":"office","height":"28","building:material":"concrete"}},
        {"type":"way","id":10,"nodes":[1,2,3,1],"tags":{"building:part":"yes","building:levels":"3","min_height":"3m"}},
        {"type":"way","id":11,"nodes":[3,4,1,3],"tags":{"building:part":"yes","height":"32","building:material":"brick"}}
    ]});
    let parts = read(&serde_json::to_vec(&input).unwrap(), |lat, lon| [lon, -lat]).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].parent, Some(("osm/way".into(), 9)));
    assert_eq!(parts[0].tag("building"), "office");
    assert_eq!(parts[0].metres("height"), None);
    assert_eq!(parts[0].metres("min_height"), Some(3.));
    assert_eq!(parts[1].tag("building:material"), "brick");
}
