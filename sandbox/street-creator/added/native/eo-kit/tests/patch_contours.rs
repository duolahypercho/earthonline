use eo_kit::{
    elevation::plan_elevation,
    frame::{footprint_frame, FrameOptions, P2},
};
use serde_json::{json, Value};
fn pipes(
    points: &[[f64; 2]],
    patch: bool,
    party: Option<usize>,
    choice: Value,
) -> Vec<(usize, f64)> {
    let p = points
        .iter()
        .map(|v| P2::new(v[0], v[1]))
        .collect::<Vec<_>>();
    let mut frame = footprint_frame(&p, 0, &FrameOptions::default()).unwrap();
    if let Some(i) = party {
        frame.edges[i].party = true;
    }
    let mut spec =
        json!({"height":7,"elevations":{"default":{"downpipes":choice,"window":"blind"}}});
    if patch {
        spec["patchBuilding"] = json!("proof");
    }
    plan_elevation(&spec, &frame, 0.)
        .parts
        .iter()
        .filter(|part| part.kind == "downpipe")
        .map(|part| (part.edge.unwrap(), (part.s0 + part.s1) * 0.5))
        .collect()
}
const RECT: [[f64; 2]; 4] = [[0., 0.], [10., 0.], [10., 7.], [0., 7.]];
#[test]
fn preserves_right_angle_and_party() {
    assert_eq!(pipes(&RECT, true, None, json!("corners")).len(), 8);
    let a = pipes(&RECT, true, Some(1), json!(true));
    assert_eq!(a.len(), 6);
    assert!(!a.iter().any(|(e, _)| *e == 1));
}
#[test]
fn preserves_authored_positions() {
    let source = json!([0.123,{"at":0.412}]);
    let a = pipes(&RECT, true, Some(1), source.clone());
    let b = pipes(&RECT, false, Some(1), source);
    assert_eq!(a, b);
    assert!(!a.is_empty());
}
#[test]
fn removes_subdivision_pipes() {
    let split = [[0., 0.], [5., 0.], [10., 0.], [10., 7.], [0., 7.]];
    assert_eq!(pipes(&split, true, None, json!("corners")).len(), 8);
    assert_eq!(pipes(&split, false, None, json!("corners")).len(), 10);
}
#[test]
fn fitted_chords_and_winding() {
    let points = [
        [0., 0.],
        [9., 0.],
        [9.25, 0.05],
        [9.50, 0.25],
        [9.75, 0.50],
        [10., 1.],
        [10., 7.],
        [0., 7.],
    ];
    let a = pipes(&points, true, None, json!("corners"));
    assert!(!a.iter().any(|(e, _)| *e > 0 && *e < 5));
    let mut reverse = points;
    reverse.reverse();
    assert_eq!(pipes(&reverse, true, None, json!("corners")).len(), a.len());
}
