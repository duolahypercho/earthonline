//! `--row-front-floor` (on by default): every planned frame's archetype front is
//! found by the frame's own `front_edge_index`, also for a stucco row whose frame
//! `row_house_front` rebuilt with an edge numbering of its own; off, the
//! chooser's outline index is looked up as before, and in the rebuilt rows it
//! names another edge (a side or rear wall) or none. Keyed into the kit tile
//! cache. One test in its own binary: the switch is a process-wide static.

use eo_kit::city::KitCity;
use eo_kit::pipeline::{classify_loaded, front_edge_index, resolve_frame, row_front_floor, set_row_front_floor};

/// Every `STEP`-th kit record (a citywide sample).
const STEP: usize = 9;

/// (stucco rows with a rebuilt street frame, of them the ones whose front lookup
/// finds the frame's own front edge, rows of any other kind with a street front,
/// of them the same)
fn tally(kc: &KitCity) -> (usize, usize, usize, usize) {
    let (mut rows, mut rows_ok, mut other, mut other_ok) = (0, 0, 0, 0);
    for b in (0..kc.records.len()).step_by(STEP) {
        if kc.excluded.contains(&b) {
            continue;
        }
        let rec = &kc.records[b];
        let Some(c) = classify_loaded(rec) else { continue };
        let Some((frame, front, _)) = resolve_frame(rec, &c, &kc.world, b as u32) else { continue };
        if front.source != "street" {
            continue;
        }
        let fi = front_edge_index(&frame, &front);
        let ok = frame.edges.iter().find(|e| e.index == fi).is_some_and(|e| e.index == frame.front_edge_index && e.role == "front");
        if frame.row_house.is_some() {
            rows += 1;
            rows_ok += ok as usize;
        } else {
            other += 1;
            other_ok += ok as usize;
        }
    }
    (rows, rows_ok, other, other_ok)
}

#[test]
fn row_front_floor_finds_the_frames_own_front_is_keyed_and_off_restores_the_lookup() {
    let _settings = crate::facade_settings();
    let root = eo_kit::repo_root().expect("repo root");
    let (_, kc) = KitCity::load(&root).expect("city");
    assert!(row_front_floor(), "on by default");
    assert!(eo_kit::rules_cache_tag().contains("row-front-floor-v1"));
    let (rows, rows_ok, other, other_ok) = tally(&kc);
    eprintln!("on: rebuilt stucco rows {rows_ok}/{rows} find their front; other houses {other_ok}/{other}");
    assert!(rows > 500 && other > 1000, "{rows} rebuilt rows, {other} other fronts");
    assert_eq!(rows_ok, rows, "every rebuilt row's front is its frame's own");
    assert_eq!(other_ok, other, "every other front as the frame has it");

    set_row_front_floor(false);
    assert!(!eo_kit::rules_cache_tag().contains("row-front-floor"), "off, the key is as before");
    let (rows_off, rows_ok_off, other_off, other_ok_off) = tally(&kc);
    eprintln!("off: rebuilt stucco rows {rows_ok_off}/{rows_off} find their front; other houses {other_ok_off}/{other_off}");
    // off, the defect the switch mends is there: the outline index misses the rebuilt front in
    // a large share of the rows (48.9 % in the 2026-12-03 diagnosis), and in no other frame.
    assert_eq!((rows_off, other_off), (rows, other));
    assert!((rows_off - rows_ok_off) as f64 > 0.2 * rows_off as f64, "off, {rows_ok_off} of {rows_off} rows find their front");
    assert_eq!(other_ok_off, other, "off, every other front is unchanged");
    set_row_front_floor(true);
}
