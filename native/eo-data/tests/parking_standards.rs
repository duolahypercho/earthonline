//! The off-street parking entries of the standards table (CBC Chapter 11B and
//! the SF Planning Code) read through the rulebook, and the accessible-space
//! count of CBC Table 11B-208.2 at every band edge.

use eo_data::standards::{AccessibleCount, Rulebook};

const INCH: f64 = 0.0254;

fn sf() -> Rulebook {
    Rulebook::bundled("us-ca-sf").expect("bundled SF rulebook")
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 0.001
}

#[test]
fn accessible_space_aisle_and_marking_match_cbc_11b() {
    let rb = sf();
    let s = rb.parking_accessible_space().unwrap();
    assert!(close(s.car_width, 108.0 * INCH), "{s:?}");
    assert!(close(s.van_width, 144.0 * INCH), "{s:?}");
    assert!(close(s.length, 216.0 * INCH), "{s:?}");
    assert!(close(s.van_width_with_wide_aisle, 108.0 * INCH), "{s:?}");
    assert!(close(s.wide_aisle_width, 96.0 * INCH), "{s:?}");
    let a = rb.parking_accessible_aisle().unwrap();
    assert!(close(a.width, 60.0 * INCH), "{a:?}");
    assert!(close(a.hatch_spacing_max, 36.0 * INCH), "{a:?}");
    assert!(close(a.no_parking_letter_height_min, 12.0 * INCH), "{a:?}");
    let (isa, offset) = rb.parking_accessible_isa().unwrap();
    assert!(close(isa, 36.0 * INCH) && close(offset, 6.0 * INCH), "{isa} {offset}");
    assert!((rb.parking_accessible_max_slope().unwrap() - 1.0 / 48.0).abs() < 1e-3);
    assert!(close(rb.parking_vertical_clearance_accessible().unwrap(), 98.0 * INCH));
    // An accessible space is wider than an ordinary off-street stall, and as long.
    let (w, l) = rb.parking_offstreet_stall().unwrap();
    assert!(s.car_width > w && close(s.length, l), "{s:?} vs {w} x {l}");
    let (cw, cl) = rb.parking_offstreet_compact_stall().unwrap();
    assert!(cw < w && cl < l, "compact {cw} x {cl} vs {w} x {l}");
}

#[test]
fn accessible_count_follows_table_11b_208_2_at_every_band_edge() {
    let rb = sf();
    let want = |total: u32, accessible: u32, van: u32| {
        assert_eq!(rb.parking_accessible_required(total).unwrap(), AccessibleCount { accessible, van }, "{total} spaces");
    };
    want(0, 0, 0);
    want(1, 1, 1);
    want(25, 1, 1);
    want(26, 2, 1);
    want(50, 2, 1);
    want(51, 3, 1);
    want(100, 4, 1);
    want(101, 5, 1);
    want(150, 5, 1);
    want(151, 6, 1);
    want(200, 6, 1);
    want(201, 7, 2);
    want(300, 7, 2);
    want(400, 8, 2);
    want(500, 9, 2);
    // 501 to 1000: 2 percent, rounded up (11B-104).
    want(501, 11, 2);
    want(750, 15, 3);
    want(1000, 20, 4);
    // Over 1000: 20 plus 1 for each 100 or fraction over 1000.
    want(1001, 21, 4);
    want(1100, 21, 4);
    want(1101, 22, 4);
    // The Fifth and Mission garage's 2,585 spaces.
    want(2585, 36, 6);
}

#[test]
fn unsourced_off_street_values_stay_errors() {
    let rb = sf();
    for id in ["parking-lot-aisle-width-sf", "parking-lot-stall-marking", "parking-garage-clear-height", "parking-wheel-stop-accessible"] {
        assert!(rb.knows(id), "{id} is in the table");
        assert!(rb.metric(id).is_err(), "{id} has no verified number and must not read as one");
    }
}

/// The garages' lighting floor (CBC 2025 Sec. 1008.2.1): 1 footcandle at the walking surface,
/// its exact metric value, read through the rulebook.
#[test]
fn egress_illumination_is_one_footcandle() {
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").unwrap();
    let lux = rb.egress_illumination_min().unwrap();
    assert!((lux - 10.764).abs() < 1e-9, "{lux}");
    assert!((lux / 10.763_910_4 - 1.0).abs() < 1e-4, "1 footcandle is 10.7639 lux");
}

/// (P10) The on-street stall marks: 4 to 6 in white lines, a T's arm 12 in, an interior stall
/// 22 to 26 ft and an end stall 20 ft (CA MUTCD 3B.27, Figure 3B-23).
#[test]
fn on_street_stall_marks_are_the_mutcd_s() {
    let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").expect("rulebook");
    let (w, arm) = rb.parking_space_marking().expect("marks");
    assert_eq!(w, [0.1016, 0.1524]);
    assert_eq!(arm, 0.3048);
    let (interior, end) = rb.parking_parallel_marked_lengths().expect("lengths");
    assert_eq!(interior, [6.706, 7.925]);
    assert_eq!(end, 6.096);
}
