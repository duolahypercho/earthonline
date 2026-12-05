//! (`--kerb-stalls`, parking plan P10) The marked parallel stalls of the city's metered kerbs.
//!
//! The game marks on-street stalls only on a kerb the meter inventory says is metered
//! (`parking-space-markings-use`): each single-space meter on the street, in service or out for a
//! while (eo-data `parking_census`, the SFMTA inventory), stands on the footway beside its stall.
//! Its stall is laid along the kerb side it stands on, centred on it (INFERRED: the inventory
//! gives the post, not the stall), and the stalls of meters near each other meet halfway between
//! them. A run of stalls ends a half stall past its last meter (an end stall's length at least,
//! an interior stall's most at most). The lengths are CA MUTCD Figure 3B-23's
//! (`parking-space-marking-layout`: interior 22 to 26 ft, end 20 ft; the desirable meter stall
//! 24 ft, `parking-stall-desirable-size`), on the scaled plan as the parking lane is
//! (`ground-plan-parking-lanes`, approved). The marks (Section 3B.27, `parking-space-markings`):
//! white, the narrower of the 4 to 6 in lines; where two stalls meet a T on the parking lane's
//! line, its bar along the line and its stem toward the kerb, each arm 12 in; at a run's ends an
//! L, its bar into the stall alone. The paint is not scaled (the standards' own values).

use eo_data::parking_census::MeterUse;

/// A meter stands on the footway beside the kerb: within the run's half width and its footway on
/// that side (as drawn), and this far past the footway's outer edge (m, the scaled plan). The
/// scale carries a post out from the centreline with the rest of the plan, the footways' drawn
/// widths do not keep pace, and the inventory's points scatter: of its 26,166 single-space street
/// meters, 89.0 % stand within the footway beside their nearest kerb, 94.6 % within 1 m past
/// it, 96.7 % within 2 m (a flat 5 m past the kerb held 88.7 %). INFERRED from that spread.
pub const METER_PAST_WALK_M: f64 = 2.0;
/// A meter in the middle of the carriageway is not a kerb's: at least this share of the half
/// width out (as `--survey-parking` reads the survey's points). INFERRED.
pub const METER_LAT_MIN: f64 = 0.4;

/// One marked stall along a run's kerb side: from `s0` to `s1` along the run, for `use_`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KerbStall {
    pub s0: f64,
    pub s1: f64,
    pub use_: MeterUse,
}

/// The stalls' lengths (on the scaled plan) and the marks' sizes (not scaled), metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StallDims {
    pub interior: [f64; 2],
    pub end: f64,
    pub desirable: f64,
    pub lane: f64,
    pub line: f64,
    pub arm: f64,
}

impl StallDims {
    /// From the standards, the lengths and the lane's width times `scale` (the ground plan's).
    pub fn load(rb: &eo_data::standards::Rulebook, scale: f64) -> anyhow::Result<Self> {
        let (interior, end) = rb.parking_parallel_marked_lengths()?;
        let (line, arm) = rb.parking_space_marking()?;
        Ok(Self {
            interior: [interior[0] * scale, interior[1] * scale],
            end: end * scale,
            desirable: rb.parking_parallel_length()? * scale,
            lane: rb.parking_parallel_width()? * scale,
            line: line[0],
            arm,
        })
    }
}

/// A mark where a stall begins or ends: a T where two stalls meet, an L at a run's end (its bar
/// into the stall: +1 along the run, -1 against it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    T(f64),
    L(f64, f64),
}

/// The stalls of one kerb side's meters (their stations along the run and uses), inside
/// `[lo, hi]` (the run's kerb between its junctions' clearances). See the module.
pub fn lay(meters: &[(f64, MeterUse)], d: &StallDims, lo: f64, hi: f64) -> Vec<KerbStall> {
    let mut m: Vec<(f64, MeterUse)> = meters.to_vec();
    m.sort_by(|a, b| a.0.total_cmp(&b.0));
    m.dedup_by(|a, b| (a.0 - b.0).abs() < 0.5);
    let mut out = vec![];
    let mut i = 0;
    while i < m.len() {
        let mut j = i + 1;
        while j < m.len() && m[j].0 - m[j - 1].0 <= d.interior[1] {
            j += 1;
        }
        let run = &m[i..j];
        let end_len = |gap: f64| gap.clamp(d.end, d.interior[1]);
        let (first, last) = if run.len() == 1 { (d.desirable, d.desirable) } else { (end_len(run[1].0 - run[0].0), end_len(run[run.len() - 1].0 - run[run.len() - 2].0)) };
        let mut bounds = vec![run[0].0 - first / 2.0];
        for w in run.windows(2) {
            bounds.push((w[0].0 + w[1].0) / 2.0);
        }
        bounds.push(run[run.len() - 1].0 + last / 2.0);
        for (k, (a, b)) in bounds.windows(2).map(|w| (w[0], w[1])).enumerate() {
            if a >= lo && b <= hi {
                out.push(KerbStall { s0: a, s1: b, use_: run[k].1 });
            }
        }
        i = j;
    }
    out
}

/// The marks of one kerb side's stalls (sorted along the run): a T where two meet, an L at a
/// run's ends.
pub fn marks(stalls: &[KerbStall]) -> Vec<Mark> {
    let mut out = vec![];
    for (k, st) in stalls.iter().enumerate() {
        let joined_before = k > 0 && (stalls[k - 1].s1 - st.s0).abs() < 1e-6;
        let joined_after = k + 1 < stalls.len() && (stalls[k + 1].s0 - st.s1).abs() < 1e-6;
        out.push(if joined_before { Mark::T(st.s0) } else { Mark::L(st.s0, 1.0) });
        if !joined_after {
            out.push(Mark::L(st.s1, -1.0));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> StallDims {
        let rb = eo_data::standards::Rulebook::bundled("us-ca-sf").unwrap();
        StallDims::load(&rb, 1.25).unwrap()
    }

    /// Meters a stall apart make a run of stalls meeting halfway between them: T's between, an L
    /// at each end; a lone meter its desirable stall; a run broken where meters stand farther
    /// apart than an interior stall's most; nothing past the kerb's ends.
    #[test]
    fn meters_lay_stalls_that_meet_halfway() {
        let d = dims();
        let g = d.desirable;
        let meters: Vec<(f64, MeterUse)> = [10.0, 10.0 + g, 10.0 + 2.0 * g, 100.0].iter().map(|s| (*s, MeterUse::General)).collect();
        let st = lay(&meters, &d, 0.0, 200.0);
        assert_eq!(st.len(), 4);
        assert!((st[0].s1 - (10.0 + g / 2.0)).abs() < 1e-9 && st[0].s1 == st[1].s0 && st[1].s1 == st[2].s0, "{st:?}");
        assert!((st[3].s1 - st[3].s0 - g).abs() < 1e-9, "a lone meter's stall");
        let mk = marks(&st);
        assert_eq!(mk.iter().filter(|m| matches!(m, Mark::T(_))).count(), 2);
        assert_eq!(mk.iter().filter(|m| matches!(m, Mark::L(..))).count(), 4);
        // the kerb's ends
        assert!(lay(&meters, &d, 0.0, 99.0).iter().all(|s| s.s1 <= 99.0));
        assert!((d.lane - 2.438 * 1.25).abs() < 1e-3 && (d.line - 0.1016).abs() < 1e-9 && (d.arm - 0.3048).abs() < 1e-9);
    }
}
