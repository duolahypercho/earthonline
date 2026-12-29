// SPDX-License-Identifier: Apache-2.0
//! Rehearse recorded walking in the existing pose pool. The recording
//! owns translation and heading. Optional reaction inputs never steer it.

use anyhow::{Result, ensure};
use eo_sim::output::{NpcReactionKind, NpcRichState};
use serde::Deserialize;

// Preserve the engine's variants. No byte ordinals or sandbox
// translation into substitute animation names.
#[derive(Deserialize)]
#[serde(remote = "NpcReactionKind")]
enum Reaction {
    None,
    WarmGreet,
    BriefNod,
    IgnoreRushed,
    WarySidestep,
    CrossStreetAvoid,
    VerbalSnap,
    PauseInspectOrFilm,
    ConfrontOrFlee,
    RainShelter,
}

/// An independent, scripted input to the NPC pose layers. It never
/// changes the measured controller, the path or the chosen partner.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct Cue {
    #[serde(with = "Reaction")]
    kind: NpcReactionKind,
    begin: u32,
    end: u32,
    target: Option<usize>,
}

impl Cue {
    // The same timed input also drives a single fitted walk. There is
    // no invisible partner. No target means this cue owns no gaze point.
    pub(in super::super) fn solo_interval(&self) -> Result<()> {
        self.validate(0, 1, 900)
    }

    pub(in super::super) fn solo(
        &self, tick: i32, key: u64, proof: Option<&mut serde_json::Value>,
    ) -> Result<NpcRichState> {
        let id = u32::try_from(key).map_err(|_|anyhow::anyhow!("NPC reaction needs a native citizen ID"))?;
        let rich = self.drive(tick, 0, id, &[])?;
        if let Some(output) = proof {
            let mut record = self.proof(tick, &rich);
            record["requested_kind"] = format!("{:?}", self.kind).into();
            record["begin"] = self.begin.into();
            record["end"] = self.end.into();
            output["scripted_reaction"] = record;
        }
        Ok(rich)
    }

    pub(super) fn validate(&self, slot: usize, n: usize, last: u32) -> Result<()> {
        ensure!(
            self.begin < self.end && self.end <= last
                && self.target.is_none_or(|j| j != slot && j < n),
            "invalid reaction interval or target for slot {slot}"
        );
        Ok(())
    }

    pub(super) fn drive(
        &self, tick: i32, slot: usize, id: u32, eyes: &[Option<[f32; 3]>],
    ) -> Result<NpcRichState> {
        let mut rich = NpcRichState {
            walker_id: slot as u32, citizen_id: id, ..Default::default()
        };
        if (self.begin as i32..=self.end as i32).contains(&tick) {
            rich.behavior.reaction = self.kind;
            if let Some(j) = self.target {
                // Use the previous solved partner, independent of cast order.
                // Cue strength eases across a fifth of a second on either edge.
                let edge = (tick - self.begin as i32).min(self.end as i32 - tick);
                let u = (edge as f32 / 12.).min(1.);
                let weight = u * u * (3. - 2. * u);
                if weight > 0. {
                    let Some(target) = eyes.get(j).copied().flatten() else {
                        anyhow::bail!("missing partner for slot {slot} at tick {tick}");
                    };
                    rich.behavior.alert_target = target;
                    rich.behavior.alert_weight = weight;
                }
            }
        }
        Ok(rich)
    }

    pub(super) fn proof(&self, tick: i32, rich: &NpcRichState) -> serde_json::Value {
        let sample = &rich.behavior;
        let target = self.target.filter(|_| sample.alert_weight > 0.);
        serde_json::json!({
            "kind":format!("{:?}", sample.reaction), "weight":sample.alert_weight,
            "partner":target, "target":target.map(|_|sample.alert_target),
            "target_tick":target.map(|_|tick-1)
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Encounter {
    source_tick: u32,
    source_actor: u32,
    pub(super) partner: usize,
    /// Metres X,Z, unwrapped yaw radians from +Z, m/s, gaze weight.
    samples: Vec<[f64; 5]>,
    /// Optional sandbox inputs at 60 Hz, not observations from the route.
    /// Signed sidestep and unsigned startle. A zero track is the control.
    reaction: Option<Vec<[f32; 2]>>,
}

impl Encounter {
    pub(super) fn validate(&self, i: usize, people: usize, end: u32) -> Result<()> {
        ensure!(
            self.partner < people
                && self.partner != i
                && end <= 900
                && self.samples.len() == end as usize + 1
                && self.source_tick.checked_add(end).is_some(),
            "expected one sample per native tick and a different partner"
        );
        for (k, &[x, z, yaw, v, look]) in self.samples.iter().enumerate() {
            ensure!(
                x.abs() <= 128.
                    && z.abs() <= 128.
                    && yaw.is_finite()
                    && (0. ..=1.6).contains(&v)
                    && (0. ..=1.).contains(&look),
                "invalid walking sample at tick {k}"
            );
            if k > 0 {
                let [px, pz, before, ..] = self.samples[k - 1];
                let (s, c) = yaw.sin_cos();
                let mismatch = (60. * (x - px) - s * v).hypot(60. * (z - pz) - c * v);
                ensure!(
                    mismatch < 1e-5 && (yaw - before).abs() < std::f64::consts::PI,
                    "recorded velocity or heading differs from realized travel at tick {k}"
                );
            }
        }
        if let Some(r) = &self.reaction {
            ensure!(
                r.len() == self.samples.len()
                    && r.iter()
                        .all(|[side, shock]| (-1. ..=1.).contains(side)
                            && (0. ..=1.).contains(shock)),
                "invalid experimental reaction"
            );
        }
        Ok(())
    }

    pub(super) fn mark(&self, tick: i32) -> ([f64; 3], f64, f64) {
        let [mut x, mut z, yaw, v, _] = self.samples[tick.max(0) as usize];
        // Preroll only. Extend the incoming velocity so that the first
        // evaluated stride is underway. Never extrapolate a displayed pose.
        if tick < 0 {
            let (s, c) = yaw.sin_cos();
            let d = f64::from(tick) * v / 60.;
            x += s * d;
            z += c * d;
        }
        ([x, 0., z], v, yaw)
    }

    pub(super) fn gaze(&self, tick: i32) -> f32 {
        if tick < 0 {
            0.
        } else {
            self.samples[tick as usize][4] as f32
        }
    }

    /// The replay may know when attention ends. Bound each sample by
    /// nearby cue strengths. Leave gradual changes and actual targets
    /// alone. A single hard impulse cannot recruit a full shoulder turn.
    pub(super) fn attention(&self, tick: i32) -> f32 {
        const FADE: i32 = 15;
        let cue = |i: i32| self.samples.get(i as usize).map_or(0., |s| s[4]);
        let mut fraction = cue(tick);
        for d in 1..FADE {
            let reach = f64::from(d) / f64::from(FADE);
            if reach >= fraction { break; }
            fraction = fraction.min(cue(tick - d).min(cue(tick + d)) + reach);
        }
        fraction as f32
    }

    /// Fade the directed part of the wave *inside* the recorded look.
    /// Only the scalar look envelope is read ahead. The target remains
    /// the partner's previous measured eyes. Never bridge a zero sample.
    pub(super) fn greeting_weight(&self, tick: i32) -> f32 {
        const FADE: i32 = 15; // 250 ms at the recorded 60 Hz
        let look = |i: i32| self.samples.get(i as usize).map_or(0., |r| r[4]);
        let mut floor = look(tick);
        let mut weight = 0.;
        let mut previous = 0.;
        for radius in 0..FADE {
            floor = floor.min(look(tick - radius)).min(look(tick + radius));
            if floor <= 0. { break; }
            // Each level of sustained attention eases in and out separately.
            let u = f64::from(radius + 1) / f64::from(FADE);
            let ease = u * u * (3. - 2. * u);
            weight += (ease - previous) * floor;
            previous = ease;
        }
        weight as f32
    }

    pub(super) fn response(&self, tick: i32, i: usize) -> Option<NpcRichState> {
        let input = self.reaction.as_ref()?;
        let [side, startle] = if tick < 0 {
            [0.; 2]
        } else {
            input[tick as usize]
        };
        let mut rich = NpcRichState {
            walker_id: i as u32,
            citizen_id: self.source_actor,
            ..Default::default()
        };
        rich.behavior.sidestep_bias = side;
        rich.behavior.startle = startle;
        Some(rich)
    }

    pub(super) fn proof(&self, tick: i32) -> serde_json::Value {
        serde_json::json!({
            "actor":self.source_actor,
            "tick": self.source_tick + tick.max(0) as u32,
            "gaze":self.gaze(tick),
            "experimental_reaction":self.reaction.as_ref().map(|r|r[tick.max(0) as usize])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Encounter {
        Encounter {
            partner: 1,
            source_tick: 17,
            source_actor: 7,
            samples: vec![
                [1., 0., 0., 1., 0.],
                [1., 1. / 60., 0., 1., 0.4],
                [1., 1. / 60., 0., 0., 0.],
            ],
            reaction: Some(vec![[0.; 2], [0.3, 0.2], [0.; 2]]),
        }
    }
    #[test]
    fn bounded_attention_preserves_the_observation_and_previous_peer_clock() {
        let mut a = sample();
        a.samples = vec![[0.; 5]; 51];
        for s in &mut a.samples[1..49] { s[4] = 1.; }
        a.samples[31][4] = 0.;
        a.samples[50][4] = 0.9;
        assert_eq!(a.attention(0), 0.);
        assert_eq!(a.attention(15), 1.);
        assert_eq!(a.attention(31), 0.);
        assert_eq!(a.attention(50), 1. / 15.);
        assert_eq!(a.gaze(50), 0.9);
        for i in 0..51 {
            assert!(a.attention(i) <= a.gaze(i));
            assert!((a.attention(i) - a.attention(i - 1)).abs() < 0.067);
        }
    }

    #[test]
    fn recorded_greeting_respects_gaze_strength_and_zero_boundaries() {
        let mut a = sample();
        a.samples = vec![[0.; 5]; 83];
        for row in &mut a.samples[1..41] { row[4] = 1.; }
        for row in &mut a.samples[42..82] { row[4] = 0.4; }
        assert_eq!(a.greeting_weight(-1), 0.);
        assert_eq!(a.greeting_weight(20), 1.);
        assert_eq!(a.greeting_weight(41), 0.);
        assert_eq!(a.greeting_weight(62), 0.4);
        assert!(a.greeting_weight(1) < 0.014 && a.greeting_weight(40) < 0.014);
        for i in 1..=82 {
            let w = a.greeting_weight(i);
            assert!(w <= a.gaze(i) && w >= 0.);
            assert!((w - a.greeting_weight(i - 1)).abs() < 0.101);
        }
    }

    #[test]
    fn native_reactions_own_only_the_selected_interval() {
        let eyes = [None, Some([1., 1.68, 2.])];
        let cue: Cue = serde_json::from_value(serde_json::json!({
            "kind":"WarmGreet", "begin":10, "end":60, "target":1
        })).unwrap();
        cue.validate(0, 2, 60).unwrap();
        assert!(cue.validate(1, 2, 60).is_err());
        assert!(cue.validate(0, 2, 59).is_err());
        assert!(cue.drive(24, 0, 77, &[None; 2]).is_err());
        for t in [-95, 9, 10, 16, 23, 54, 60, 61] {
            let r = cue.drive(t, 0, 77, &eyes).unwrap();
            assert_eq!(r.citizen_id, 77);
            assert_eq!(r.behavior.reaction == NpcReactionKind::WarmGreet, (10..=60).contains(&t));
            let w = match t { 16 | 54 => 0.5, 23 => 1., _ => 0. };
            assert_eq!(r.behavior.alert_weight, w);
            let proof = cue.proof(t, &r);
            assert_eq!(proof["target_tick"].as_i64(), (w > 0.).then_some(i64::from(t - 1)));
        }
        assert!(serde_json::from_value::<Cue>(serde_json::json!({
            "kind":"unregistered", "begin":2, "end":24
        })).is_err());
    }

    #[test]
    fn preroll_and_reaction_do_not_change_foot_marks() {
        let mut a = sample();
        a.validate(0, 2, 2).unwrap();
        assert_eq!(a.mark(-60).0, [1., 0., -1.]);
        assert_eq!(a.gaze(-1), 0.);
        assert_eq!(a.gaze(1), 0.4);
        let r = a.response(1, 0).unwrap();
        assert_eq!(r.behavior.sidestep_bias, 0.3);
        assert_eq!(r.behavior.startle, 0.2);
        assert_eq!(a.mark(1).0, a.mark(2).0);
        assert_eq!(a.mark(2).1, 0.);
        let m = a.mark(1);
        a.reaction = None;
        assert!(a.response(1, 0).is_none());
        assert_eq!(a.mark(1), m);
    }
    #[test]
    fn rejects_in_place_walking_and_bad_clocks() {
        let mut a = sample();
        assert!(a.validate(1, 2, 2).is_err());
        assert!(a.validate(0, 2, 1).is_err());
        a.samples[2][3] = 1.;
        assert!(a.validate(0, 2, 2).is_err());
        a.samples[2][3] = 0.;
        a.samples[2][2] = std::f64::consts::TAU;
        assert!(a.validate(0, 2, 2).is_err());
    }
}
