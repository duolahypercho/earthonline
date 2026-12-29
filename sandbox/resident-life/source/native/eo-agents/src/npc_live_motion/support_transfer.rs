//! Optional local CPU evidence for a resident's support transfer.
//! No asset, game, clock or pose state is written by a trace.
use super::{BipPose, LiveMotionInput, J_PELVIS};
use glam::Vec3;
use std::sync::OnceLock;

#[derive(Default)]
pub(super) struct Options {
    pub hold_pivot: bool,
    pub defer_pending_pivot: bool,
    pub retain_landing: bool,
    pub ease_rise: bool,
    pub forecast: bool,
    pub departure: bool,
    pub early_landing: bool,
    range: Option<(u64, u64)>,
}

pub(super) fn options() -> &'static Options {
    static OPTIONS: OnceLock<Options> = OnceLock::new();
    OPTIONS.get_or_init(|| {
        let range = std::env::var("EO_SUPPORT_TRACE").ok().and_then(|s| {
            let (first, last) = s.split_once(':')?;
            let first = first.parse::<u64>().ok()?;
            let last = last.parse::<u64>().ok()?;
            (first <= last).then_some((first, last))
        });
        let mode = std::env::var("EO_SUPPORT_TRANSFER").ok();
        Options {
            range,
            hold_pivot: matches!(mode.as_deref(), Some("4" | "5" | "6")),
            defer_pending_pivot: matches!(mode.as_deref(), Some("2" | "3" | "4" | "5" | "6")),
            retain_landing: matches!(mode.as_deref(), Some("3" | "5")),
            ease_rise: matches!(mode.as_deref(), Some("6" | "8")),
            forecast: matches!(mode.as_deref(), Some("7" | "8")),
            departure: matches!(mode.as_deref(), Some("9" | "10")),
            early_landing: mode.as_deref() == Some("10"),
        }
    })
}

/// A stance request can survive the fallback pivot even when the material
/// tread missed the floor on its first frame. That request has no recorded
/// touchdown yet. Wait for the final heel/toe solve to acquire its anchor.
pub(super) fn fresh_pivot(was_stance: bool, awaiting_floor: bool, defer: bool) -> bool {
    !was_stance || (defer && awaiting_floor)
}

/// The leg slew cap can leave the incoming shoe above the floor. The
/// final contact solve lowers the body to meet that shoe. Carry the
/// settled height into the next hip-reach solve so the knee absorbs
/// the landing rather than immediately returning to the old hip height.
/// This changes the next IK seed only, never the accepted contact.
pub(super) fn landed_drop(
    old: f32,
    downward_m: f32,
    scale: f32,
    contacts: [bool; 2],
    fresh: [bool; 2],
) -> f32 {
    if contacts[0] == contacts[1] || contacts != fresh || downward_m <= 0.003 {
        return old;
    }
    (old - (downward_m / scale).min(0.04)).max(-0.36)
}

/// The clock selects the stepping side during a stationary pivot. Keep a
/// real support through the short interval in which its replacement is
/// still in the air. Normal reach and drift guards can still release it.
pub(super) fn stepping_side(planned: usize, planted: bool, incoming_gap: f32) -> usize {
    if planted && incoming_gap > 0.015 {
        1 - planned
    } else {
        planned
    }
}

/// Reserve enough knee flexion for the first rise after loading a heel.
/// Work in body space, before leg IK. The actual plant and the angular
/// limits remain authoritative. No bone is translated after the solve.
pub(super) fn rise_drop(
    prior: Option<f32>, base: f32, drop: f32, scale: f32, dt: f32,
) -> f32 {
    let Some(last) = prior else { return drop; };
    if !(scale > 0. && dt > 0. && dt <= 0.1 && last.is_finite()) { return drop; }
    let reach = last + 0.72 * dt / scale - base;
    drop.min(reach.max(-0.36)).min(0.)
}

#[test]
fn fitted_arrival_rise_preserves_deeper_reach_and_handles_resets() {
    assert_eq!(rise_drop(None, 1., -0.02, 1., 0.016), -0.02);
    assert_eq!(rise_drop(Some(0.9), 1., -0.12, 1., 0.016), -0.12);
    assert_eq!(rise_drop(Some(0.9), 1., -0.06, 1., 0.), -0.06);
    for (dt, scale) in [(1./30., 0.90), (1./60., 1.), (1./90., 1.12)] {
        let drop = rise_drop(Some(0.9), 1., -0.04, scale, dt);
        assert!((((1. + drop) - 0.9) * scale - 0.72 * dt).abs() < 1e-6);
    }
}

pub(super) struct Trace {
    tick: u64,
    pub pre: Vec3,
    pub after_ik: Vec3,
    pub after_slew: Vec3,
    pub after_anchor: Vec3,
    pub after_floor: Vec3,
    pub requested_shift: Vec3,
    pub applied_shift: Vec3,
    pub before_contact: [bool; 2],
    pub pending: [bool; 2],
    pub landing_drop_m: f32,
    pub anchor_contact: [bool; 2],
    pub gaps: [f32; 2],
}

impl Trace {
    pub fn new(options: &Options, inp: &LiveMotionInput<'_>, pose: &BipPose) -> Option<Self> {
        let (first, last) = options.range?;
        let tick = (inp.time * 60.).round() as u64;
        if !(first..=last).contains(&tick) {
            return None;
        }
        Some(Self {
            tick,
            pre: pose.pos[J_PELVIS],
            after_ik: Vec3::ZERO,
            after_slew: Vec3::ZERO,
            after_anchor: Vec3::ZERO,
            after_floor: Vec3::ZERO,
            requested_shift: Vec3::ZERO,
            applied_shift: Vec3::ZERO,
            before_contact: [false; 2],
            pending: [false; 2],
            landing_drop_m: 0.,
            anchor_contact: [false; 2],
            gaps: [0.; 2],
        })
    }

    pub fn report(
        self,
        inp: &LiveMotionInput<'_>,
        pose: &BipPose,
        scale: f32,
        contacts: [bool; 2],
        fresh: [bool; 2],
        near: [bool; 2],
    ) {
        let world = |p: Vec3| (inp.world_rot * (p * scale)).to_array();
        let receipt = serde_json::json!({
            "tick":self.tick,"key":inp.citizen_key,"speed":inp.speed,
            "before_contact":self.before_contact,"anchor_contact":self.anchor_contact,
            "pending_before":self.pending,
            "landing_drop_m":self.landing_drop_m,
            "new":fresh,"near":near,"final_contact":contacts,"gaps":self.gaps,
            "pre":world(self.pre),"after_ik":world(self.after_ik),"after_slew":world(self.after_slew),
            "after_anchor":world(self.after_anchor),"after_floor":world(self.after_floor),
            "final":world(pose.pos[J_PELVIS]),"requested_shift":self.requested_shift.to_array(),
            "applied_shift":self.applied_shift.to_array(),
        });
        eprintln!("EO_SUPPORT {receipt}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_support_transfer_carries_only_a_settled_single_landing() {
        let old = -0.059;
        let landed = [false, true];
        let corrected = landed_drop(old, 0.030, 0.95, landed, landed);
        assert!((corrected - old + 0.030 / 0.95).abs() < 1e-6);
        assert_eq!(landed_drop(old, 0.030, 0.95, [false; 2], landed), old);
        assert_eq!(landed_drop(old, 0.030, 0.95, [true; 2], landed), old);
        assert_eq!(landed_drop(old, 0.030, 0.95, landed, [false; 2]), old);
        assert_eq!(landed_drop(old, -0.020, 0.95, landed, landed), old);
        assert_eq!(landed_drop(-0.35, 0.08, 0.95, landed, landed), -0.36);
    }

    #[test]
    fn generated_support_transfer_pending_pivot_waits_for_real_touchdown() {
        // A request failing the floor test is not an old plant even when
        // the pivot guard chooses the same stance leg on the next tick.
        assert!(fresh_pivot(true, true, true));
        assert!(!fresh_pivot(true, false, true));
        assert!(!fresh_pivot(true, true, false));
        assert!(fresh_pivot(false, false, false));
        assert!(fresh_pivot(false, false, true));
    }

    #[test]
    fn generated_support_transfer_holds_the_pivot_until_the_replacement_lands() {
        for old in [0, 1] {
            assert_eq!(stepping_side(old, true, 0.052), 1 - old);
            assert_eq!(stepping_side(old, true, 0.015), old);
            assert_eq!(stepping_side(old, false, 0.052), old);
            assert_eq!(stepping_side(old, true, f32::NAN), old);
        }
    }
}
