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
    /// Not the first of its party: it stands by the rider before it.
    pub with_last: bool,
}

/// Whether `--platform-riders` is on the command line.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::args().rev().find(|a| a == "--platform-riders" || a == "--no-platform-riders").is_some_and(|a| a == "--platform-riders"))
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
    // a party is 1.55 riders on average: most come alone, some two to four.
    let mean = 1.55 / per_m.max(1e-3);
    let mut out = vec![];
    let (mut u, mut k) = (lo, 0u64);
    loop {
        u += (-(1.0 - draw(k)).ln() * mean).clamp(2.2, 3.0 * mean);
        if u >= hi {
            return out;
        }
        // anywhere between the warning strip and the walkway.
        let back = 1.6 + 1.6 * draw(k + 1) * draw(k + 1).sqrt();
        let size = match (draw(k + 2) * 100.0) as u32 {
            0..62 => 1,
            62..86 => 2,
            86..95 => 3,
            _ => 4,
        };
        if size == 1 {
            // most watch the track; some look along it for the train.
            let off = if draw(k + 3) < 0.3 { 1.45 } else { 1.2 * draw(k + 4) };
            out.push(Waiting { u, back, off: if draw(k + 5) < 0.5 { -off } else { off }, with_last: false });
        } else {
            // turned to each other round the party's middle.
            let mut last = u;
            for m in 0..size {
                let j = 16 + 4 * m as u64;
                if m > 0 {
                    last += 0.55 + 0.3 * draw(k + j);
                }
                let toward = if 2 * m < size { 1.0 } else { -1.0 };
                let off = toward * (0.7 + 0.9 * draw(k + j + 1));
                let back = (back + 0.7 * (draw(k + j + 2) - 0.5)).clamp(1.45, 3.4);
                out.push(Waiting { u: last, back, off, with_last: m > 0 });
            }
            // the next party is spaced from the last of this one.
            u = last;
        }
        k += 64;
    }
}

/// (`--platform-riders`) Riders are seen from across the platform, never in the
/// lens: no place within this of where the eye starts is taken.
pub const EYE_CLEAR_M: f32 = 5.0;
/// An eye that moves this far between two frames has been cut to a new start.
const CUT_M: f32 = 30.0;

/// Where the eye started, and what that start left out. Decided once a start, so
/// nobody appears or vanishes as the eye moves.
#[derive(Debug, Default)]
pub struct StartClear(std::sync::Mutex<Option<Start>>);

#[derive(Debug)]
struct Start {
    eye: [f32; 2],
    last: [f32; 2],
    hidden: Option<std::sync::Arc<Vec<usize>>>,
}

fn within(a: [f32; 2], b: [f32; 2], r: f32) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < r
}

impl StartClear {
    fn with<T>(&self, eye: [f32; 2], f: impl FnOnce(&mut Start) -> T) -> T {
        let mut slot = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.as_ref().is_none_or(|s| !within(s.last, eye, CUT_M)) {
            *slot = Some(Start { eye, last: eye, hidden: None });
        }
        let start = slot.as_mut().expect("just set");
        start.last = eye;
        f(start)
    }

    /// Whether a fixed place `p` stays empty for the eye now at `eye`.
    pub fn keeps_empty(&self, eye: [f32; 2], p: [f32; 2]) -> bool {
        self.with(eye, |s| within(s.eye, p, EYE_CLEAR_M))
    }

    /// Of people who move, those (by index) who were within reach at the start.
    pub fn hidden(&self, eye: [f32; 2], at_start: impl FnOnce() -> Vec<[f32; 2]>) -> std::sync::Arc<Vec<usize>> {
        self.with(eye, |s| {
            let from = s.eye;
            s.hidden.get_or_insert_with(|| std::sync::Arc::new(at_start().iter().enumerate().filter(|(_, p)| within(from, **p, EYE_CLEAR_M)).map(|(i, _)| i).collect())).clone()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--platform-riders`) Places near the start stay empty as the eye moves
    /// on, people who were near stay out, and a cut starts again.
    #[test]
    fn platform_riders_keep_off_the_starting_eye() {
        let clear = StartClear::default();
        assert!(clear.keeps_empty([0.0, 0.0], [3.0, 0.0]) && !clear.keeps_empty([0.0, 0.0], [6.0, 0.0]));
        assert!(clear.keeps_empty([6.0, 0.0], [3.0, 0.0]) && !clear.keeps_empty([6.0, 0.0], [8.0, 0.0]));
        assert_eq!(*clear.hidden([7.0, 0.0], || vec![[1.0, 1.0], [20.0, 0.0]]), vec![0]);
        assert_eq!(*clear.hidden([19.0, 0.0], Vec::new), vec![0]);
        assert!(!clear.keeps_empty([90.0, 0.0], [3.0, 0.0]) && clear.keeps_empty([90.0, 0.0], [88.0, 0.0]));
    }

    /// (`--platform-riders`) An edge's riders are unevenly spaced, some in
    /// parties of two to four, back from the edge, and none turned to the wall.
    #[test]
    fn platform_riders_stand_as_people_wait() {
        let riders = edge_riders(0.0, 2000.0, WAITING_PER_EDGE_M, 7);
        let per_m = riders.len() as f64 / 2000.0;
        assert!((per_m - WAITING_PER_EDGE_M).abs() < 0.03, "{per_m} a metre");
        assert!(riders.iter().all(|w| w.back >= 1.45 && w.back <= 3.4 && w.off.abs() <= 100f64.to_radians()));
        let gaps: Vec<f64> = riders.windows(2).map(|w| (w[1].u - w[0].u).abs()).collect();
        let pairs = riders.iter().filter(|w| w.with_last).count() as f64 / riders.len() as f64;
        // parties stand apart: only those of one party are within 2 m.
        assert!(riders.windows(2).all(|w| w[1].with_last || w[1].u - w[0].u >= 2.2 - 1e-9));
        let mean = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let spread = (gaps.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / gaps.len() as f64).sqrt();
        eprintln!("platform riders: {per_m:.2} a metre, gap {mean:.1} +- {spread:.1} m, {:.0} % close pairs", 100.0 * pairs);
        assert!(spread > 0.5 * mean && pairs > 0.2 && pairs < 0.5);
        let mut sizes = vec![0usize];
        for w in &riders {
            if w.with_last { *sizes.last_mut().unwrap() += 1 } else { sizes.push(1) }
        }
        assert!((2..=4).all(|n| sizes.contains(&n)) && sizes.iter().all(|&n| n <= 4));
    }
}
