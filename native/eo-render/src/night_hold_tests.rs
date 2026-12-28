//! (`--night-exposure`) A night picture does not burn: cine_camera.wgsl `cam_night_hold`,
//! mirrored, over histograms of frames of the city.
//!
//! Display luminance of real San Francisco night photographs, measured by work/ENGINE/tools/
//! nightcheck.py (p50, p90, share over .80): Sansome and Sutter 2023 .11 .36 0.3 %; Stockton Tunnel
//! portal .16 .55 3.0 %; night traffic .20 .54 4.2 %; Market Street from Twin Peaks .12 .42 1.9 %;
//! Twin Peaks at dusk .15 .28 0.8 %. Limits at every night place: p50 <= .22, p90 <= .56, over .80
//! <= 4.3 %, all-channel white <= 1.7 %, and p50 not under .08.

/// The curve's input (log2, after the gain) to display luminance: medians measured on the frame
/// w-28-reveal-100 (its .scene.pfm against its .png), Hyper, at night.
const CURVE: [(f64, f64); 10] = [(-8.0, 0.015), (-7.0, 0.035), (-6.0, 0.073), (-5.0, 0.132), (-4.0, 0.225), (-3.0, 0.365), (-2.0, 0.555), (-1.0, 0.758), (0.0, 0.831), (1.0, 0.855)];

fn display(x: f64) -> f64 {
    let i = CURVE.iter().position(|c| c.0 > x).unwrap_or(CURVE.len()).clamp(1, CURVE.len() - 1);
    let (a, b) = (CURVE[i - 1], CURVE[i]);
    (a.1 + (b.1 - a.1) * ((x - a.0) / (b.0 - a.0))).clamp(0.0, b.1.max(a.1))
}

/// A frame: the ground rule's median (lower 45 %), whether it is a lit street (else the gain it
/// was taken at, log2), and its blocks' light before the gain, per mille in half stops from -11.
struct Frame {
    name: &'static str,
    ground: f64,
    lit_street: Option<f64>,
    bins: [u32; 28],
}

const FRAMES: [Frame; 9] = [
    // night-check stills; the answer before the hold is the gain plus the display's long exposure
    Frame { name: "37th Avenue homes 20 h", ground: -5.2, lit_street: Some(-0.91), bins: [1, 0, 1, 9, 39, 48, 43, 23, 16, 17, 108, 72, 36, 30, 45, 69, 133, 108, 69, 56, 36, 18, 9, 2, 10, 3, 0, 0] },
    Frame { name: "row houses 20 h", ground: -5.2, lit_street: Some(2.75), bins: [4, 5, 4, 6, 26, 18, 27, 27, 38, 60, 220, 205, 95, 65, 57, 55, 33, 18, 13, 9, 8, 4, 2, 1, 0, 0, 0, 0] },
    Frame { name: "Ferry Building, Embarcadero 18.4 h", ground: -5.60, lit_street: None, bins: [0, 0, 1, 1, 2, 1, 95, 71, 52, 46, 60, 62, 72, 102, 124, 97, 67, 25, 21, 22, 25, 23, 19, 7, 2, 1, 0, 1] },
    Frame { name: "hill view 18.2 h", ground: -7.46, lit_street: Some(-0.56), bins: [1, 8, 23, 14, 17, 57, 96, 55, 29, 24, 24, 56, 156, 158, 169, 74, 16, 9, 5, 3, 2, 2, 1, 1, 1, 0, 0, 0] },
    Frame { name: "Market Street, telephoto", ground: -4.31, lit_street: None, bins: [0, 0, 0, 0, 0, 1, 5, 48, 106, 186, 80, 63, 72, 73, 84, 79, 66, 55, 39, 20, 10, 6, 2, 1, 1, 1, 0, 1] },
    Frame { name: "downtown canyon", ground: -8.53, lit_street: None, bins: [30, 42, 83, 164, 163, 172, 128, 55, 38, 14, 9, 8, 8, 9, 10, 11, 10, 10, 14, 9, 3, 3, 2, 2, 2, 1, 0, 0] },
    Frame { name: "Embarcadero promenade", ground: -5.87, lit_street: None, bins: [0, 1, 5, 14, 30, 59, 83, 89, 79, 78, 76, 105, 88, 34, 49, 62, 61, 24, 12, 11, 4, 3, 5, 8, 12, 3, 1, 3] },
    Frame { name: "pyramid at dusk", ground: -4.73, lit_street: Some(1.07), bins: [0, 0, 0, 0, 0, 0, 1, 3, 9, 21, 67, 112, 157, 212, 188, 163, 44, 8, 6, 4, 2, 2, 1, 0, 0, 0, 0, 0] },
    Frame { name: "North Beach, residential street", ground: -5.52, lit_street: None, bins: [1, 0, 1, 5, 12, 15, 24, 140, 181, 127, 129, 117, 98, 45, 29, 20, 19, 12, 9, 5, 3, 1, 1, 0, 1, 2, 1, 1] },
];

/// The light (log2) under which `share` of the blocks lie.
fn at(bins: &[u32; 28], share: f64) -> f64 {
    let total: u32 = bins.iter().sum();
    let (want, mut under) = (share * f64::from(total), 0.0);
    for (b, &v) in bins.iter().enumerate() {
        if under + f64::from(v) >= want && v > 0 {
            return -11.0 + 0.5 * (b as f64 + (want - under) / f64::from(v));
        }
        under += f64::from(v);
    }
    3.0
}

const HOLD: [(f64, f64); 4] = [(0.5, -4.1), (0.9, -2.15), (0.96, -0.7), (0.985, 0.9)];
const FLOOR_X: f64 = -5.8;

/// `cam_night_hold`, mirrored.
fn held(bins: &[u32; 28], corr: f64) -> f64 {
    let cap: [f64; 4] = std::array::from_fn(|k| HOLD[k].1 - at(bins, HOLD[k].0));
    let lit = cap[1].min(cap[2]).min(cap[3]);
    corr.min(cap[0].min(lit)).max((FLOOR_X - at(bins, 0.5)).min(lit))
}

/// 207a29d83's answer: by a lit street the ground at -5.2.
fn before(f: &Frame) -> f64 {
    f.lit_street.unwrap_or_else(|| (-5.2 - f.ground).clamp(-4.0, 2.0))
}

/// (p50, p90, per cent over .80) of the frame at the correction.
fn picture(bins: &[u32; 28], corr: f64) -> (f64, f64, f64) {
    // display .80 on CURVE
    let over = -0.42 - corr;
    let mut share = 0.0;
    while share < 1.0 && at(bins, 1.0 - share - 0.001) > over {
        share += 0.001;
    }
    (display(at(bins, 0.5) + corr), display(at(bins, 0.9) + corr), 100.0 * share)
}

#[test]
fn no_night_frame_burns_under_the_hold() {
    let mut burnt = 0;
    for f in &FRAMES {
        let was = picture(&f.bins, before(f));
        let corr = held(&f.bins, before(f));
        let is = picture(&f.bins, corr);
        println!("{}: {:+.2} -> {corr:+.2}; p50 {:.2} -> {:.2}, p90 {:.2} -> {:.2}, over .80 {:.1} -> {:.1} %", f.name, before(f), was.0, is.0, was.1, is.1, was.2, is.2);
        burnt += u32::from(was.0 > 0.22 || was.1 > 0.56 || was.2 > 4.3);
        assert!(is.0 <= 0.22 && is.1 <= 0.56 && is.2 <= 4.3, "{}: {is:?}", f.name);
        // under .08 only where the lit surfaces leave no room
        let lit_cap = HOLD[1..].iter().map(|h| h.1 - at(&f.bins, h.0)).fold(f64::MAX, f64::min);
        assert!(is.0 >= 0.08 || corr >= lit_cap - 1e-9, "{}: too dark, {is:?}", f.name);
    }
    assert!(burnt >= 1, "the rule before the hold burns at least one");
    // a frame that was inside the limits keeps its exposure
    assert!((held(&FRAMES[0].bins, -0.91) - -0.91).abs() < 0.1);
    assert!(held(&FRAMES[1].bins, 2.75) < 1.5);
    let shader = crate::wgsl!("cine_camera.wgsl");
    for line in [
        "const CAM_NIGHT_HOLD_AT: vec4<f32> = vec4<f32>(0.5, 0.9, 0.96, 0.985);",
        "const CAM_NIGHT_HOLD_X: vec4<f32> = vec4<f32>(-4.1, -2.15, -0.7, 0.9);",
        "const CAM_NIGHT_HOLD_FLOOR_X: f32 = -5.8;",
        "let held = cam_night_hold(corr + long_ev);",
    ] {
        assert!(shader.contains(line), "{line}");
    }
}
