//! (`--platform-riders`) How riders stand along a station platform's edge as
//! they wait (eo-app subway_life.rs places them on the built platforms).

/// (`--platform-riders`) Riders waiting a metre of platform edge at the peak
/// hour (times the hour's footfall). A model value: about two dozen along one
/// edge at midday, as between trains a few minutes apart.
pub const WAITING_PER_EDGE_M: f64 = 0.16;

/// One waiting rider of an edge: metres along it, metres back from it, and
/// the heading off square-on to the track, radians (at most 100 degrees, so
/// nobody faces away from the track toward the wall).
pub struct Waiting {
    pub u: f64,
    pub back: f64,
    pub off: f64,
    /// The second of a pair: it stands by the rider before it.
    pub with_last: bool,
}

/// The strip either side of the platform's middle left for walking, m.
pub const WALKWAY_HALF_M: f64 = 1.2;

/// The riders along one platform edge from `lo` to `hi`: unevenly spaced,
/// about a quarter of them in pairs turned to each other.
pub fn edge_riders(lo: f64, hi: f64, per_m: f64, seed: u64) -> Vec<Waiting> {
    let draw = |k: u64| {
        let mut x = (seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 29)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    // a party is 1.25 riders on average.
    let mean = 1.25 / per_m.max(1e-3);
    let mut out = vec![];
    let (mut u, mut k) = (lo, 0u64);
    loop {
        u += (-(1.0 - draw(k)).ln() * mean).clamp(2.2, 3.0 * mean);
        if u >= hi {
            return out;
        }
        // near the doors, not out in the walkway down the middle.
        let back = 1.65 + 0.65 * draw(k + 1);
        if draw(k + 2) < 0.25 {
            let turn = 1.2 + 0.4 * draw(k + 3);
            out.push(Waiting { u, back, off: turn, with_last: false });
            out.push(Waiting { u: u + 0.75 + 0.2 * draw(k + 4), back: back + 0.3 * (draw(k + 5) - 0.5), off: -turn, with_last: true });
            // the next party is spaced from the second of this one.
            u += 0.95;
        } else {
            // most watch the track; some look along it for the train.
            let off = if draw(k + 3) < 0.2 { 1.45 } else { 1.1 * draw(k + 4) };
            out.push(Waiting { u, back, off: if draw(k + 5) < 0.5 { -off } else { off }, with_last: false });
        }
        k += 8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--platform-riders`) An edge's riders are unevenly spaced, some in
    /// pairs, back from the edge, and none turned to the wall.
    #[test]
    fn platform_riders_stand_as_people_wait() {
        let riders = edge_riders(0.0, 2000.0, WAITING_PER_EDGE_M, 7);
        let per_m = riders.len() as f64 / 2000.0;
        assert!((per_m - WAITING_PER_EDGE_M).abs() < 0.03, "{per_m} a metre");
        assert!(riders.iter().all(|w| w.back >= 1.45 && w.back <= 3.4 && w.off.abs() <= 100f64.to_radians()));
        let gaps: Vec<f64> = riders.windows(2).map(|w| (w[1].u - w[0].u).abs()).collect();
        let pairs = riders.iter().filter(|w| w.with_last).count() as f64 / riders.len() as f64;
        // parties stand apart: only the second of a pair is within 2 m.
        assert!(riders.windows(2).all(|w| w[1].with_last || w[1].u - w[0].u >= 2.2 - 1e-9));
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let spread = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64).sqrt();
        eprintln!("platform riders: {per_m:.2} a metre, gap {mean:.1} +- {spread:.1} m, {:.0} % close pairs", 100.0 * pairs);
        assert!(spread > 0.5 * mean && pairs > 0.1 && pairs < 0.35);
    }
}
