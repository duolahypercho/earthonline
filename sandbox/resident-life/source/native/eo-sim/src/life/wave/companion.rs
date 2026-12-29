//! A listener may notice an interruption without becoming its addressee.
//! Keep this private cue out of speech, memory, consent and hand ownership.
use super::*;
use crate::interaction::{Use, fixture};
use crate::rng::Key;
use crate::social::in_vision_cone;

const HOLD_S: f64 = 2.4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chair {
    id: CitizenId,
    walker: u32,
    venue: VenueId,
    slot: SlotId,
}

impl Chair {
    fn current(life: &LifeSim, c: &Citizen, paused: bool) -> Option<Self> {
        let CitizenLeg::InVenue {
            venue_id, place_id, stage: VenueStage::CafeSeated, slot_id: Some(slot), ..
        } = c.leg else { return None };
        let room = life.venues.get(venue_id)?;
        let mark = room.slots.get(slot as usize)?;
        let claim = life.interactions.get(fixture(venue_id, slot))?;
        if !c.materialized || life.is_boarding(c.id) || life.cycle_busy(c.id)
            || !c.y.is_finite() || (c.y - room.floor_y).abs() > 0.30
            || !(c.speed.abs() <= 0.08) || !c.pos.iter().all(|v| v.is_finite())
            || life.places.get(place_id)?.kind != PlaceKind::Bar
            || mark.kind != SmartSlotKind::CafeSeat || mark.occupant != c.id
            || (c.pos[0] - mark.pos[0]).hypot(c.pos[1] - mark.pos[2]) > 0.08
            || claim.action != Use::Sit || claim.reserved != Some(c.id)
            || !(claim.occupant == Some(c.id) && !claim.suspended
                || paused && life.resident_interrupted(c.id) && claim.suspended)
        {
            return None;
        }
        Some(Self { id: c.id, walker: c.walker_id, venue: venue_id, slot })
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::life) struct Glance {
    listener: Chair,
    speaker: Chair,
    player: [f64; 3],
    began: f64,
    delay: f64,
    duration: f64,
    visible: bool,
}

/// Resolve the actual listener while the line still exists. A cut removes
/// the exchange before the next simulation step reaches any gaze logic.
pub(super) fn observe(life: &LifeSim, net: &Network, index: usize, player: [f64; 3], now: f64) -> Option<Glance> {
    let speaker = life.citizens.get(index)?;
    let id = life.dialogue.active_listener(speaker.id, now)?;
    if !life.enable_behavior || life.dialogue.exchange_partner(id) != Some(speaker.id) {
        return None;
    }
    let listener = life.citizens.iter().find(|c| c.id == id)?;
    let a = Chair::current(life, speaker, false)?;
    let b = Chair::current(life, listener, false)?;
    if a.venue != b.venue || a.slot == b.slot || life.resident_interrupted(id) {
        return None;
    }
    let point = [player[0], player[2]];
    let visible = in_range(listener, player) && listener.yaw.is_finite()
        && in_vision_cone(listener.pos, listener.yaw, point)
        && !net.occluded_2d(listener.pos, point);
    let variation = Key::new().str("wave-listener").int(u64::from(id)).draw();
    Some(Glance {
        listener: b, speaker: a, player, began: now,
        delay: 0.14 + 0.10 * variation,
        duration: 0.42 + 0.23 * (1. - variation),
        visible,
    })
}

impl Glance {
    pub(super) fn listener(self) -> CitizenId {
        self.listener.id
    }

    fn participants<'a>(self, life: &'a LifeSim, now: f64) -> Option<(&'a Citizen, &'a Citizen)> {
        if !(0. ..HOLD_S).contains(&(now - self.began)) || life.player_pos != Some(self.player)
            || life.resident_interrupted(self.listener.id)
            || life.dialogue.exchange_partner(self.listener.id).is_some()
            || life.dialogue.is_citizen_speaking(self.listener.id, now)
        {
            return None;
        }
        let listener = life.citizens.iter().find(|c| c.id == self.listener.id)?;
        let speaker = life.citizens.iter().find(|c| c.id == self.speaker.id)?;
        (Chair::current(life, listener, false) == Some(self.listener)
            && Chair::current(life, speaker, true) == Some(self.speaker))
            .then_some((listener, speaker))
    }

    fn aim(self, elapsed: f64, partner: [f64; 3]) -> ([f64; 3], f32) {
        let progress = elapsed - self.delay;
        if self.visible && (0. ..self.duration).contains(&progress) {
            let ease = (progress.min(self.duration - progress) / 0.12).clamp(0., 1.);
            let weight = 0.36 + 0.26 * ease * ease * (3. - 2. * ease);
            ([self.player[0], self.player[1] + 1.62, self.player[2]], weight as f32)
        } else {
            (partner, 0.72)
        }
    }
}

impl LifeSim {
    pub(in crate::life) fn update_wave_glances(&mut self, net: &Network, now: f64) {
        if self.wave_glances.is_empty() {
            return;
        }
        let mut glances = std::mem::take(&mut self.wave_glances);
        glances.retain(|_, glance| {
            let Some((listener, _)) = glance.participants(self, now) else { return false };
            if glance.visible && net.occluded_2d(listener.pos, [glance.player[0], glance.player[2]]) {
                glance.visible = false;
            }
            true
        });
        self.wave_glances = glances;
    }

    /// The general nearby-player scan also produces a greeting or nod.
    /// Replace only that passive attention, and only for this listener.
    /// A genuine threat or a distinct acoustic target owns the gaze first.
    pub(in crate::life) fn wave_glance(
        &self, cid: CitizenId, origin: P2, cue: &mut NpcBehaviorCue,
    ) -> Option<([f32; 3], f32)> {
        let glance = *self.wave_glances.get(&cid)?;
        let (listener, speaker) = glance.participants(self, self.last_time)?;
        let social = &listener.last_social;
        if social.state != SocialState::None
            || (social.partner_id != ID_NONE && social.partner_id != speaker.id)
            || !matches!(cue.reaction, NpcReactionKind::None | NpcReactionKind::WarmGreet
                | NpcReactionKind::BriefNod | NpcReactionKind::IgnoreRushed)
            || cue.is_speaking || cue.action_cue != NpcActionCue::None
            || cue.startle > 0.15 || cue.glance_back > 0.15 || cue.fear_terror > 0. || cue.shove_pain > 0.
            || self.behavior.directive_for(cid).threat_pos.is_some()
        {
            return None;
        }
        let local = |p: [f64; 3]| [(p[0] - origin[0]) as f32, p[1] as f32, (p[2] - origin[1]) as f32];
        let player_eye = [glance.player[0], glance.player[1] + 1.62, glance.player[2]];
        if cue.alert_weight > 0. && cue.alert_target != local(player_eye) {
            return None;
        }
        if matches!(cue.reaction, NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod) {
            cue.reaction = NpcReactionKind::None;
        }
        cue.alert_target = [f32::NAN; 3];
        cue.alert_weight = 0.;
        cue.listening_nod = 0.;
        let partner = crate::cafe_life::partner_eye(speaker, speaker.y);
        if social.look_at_weight > 0. && social.look_at_world != player_eye
            && social.look_at_world != partner
        {
            return None;
        }
        if listener.held_prop != HeldPropKind::None || self.meal_in_progress(cid) {
            // Leave the existing hand and task gaze to the interaction pose.
            return Some(([f32::NAN; 3], 0.));
        }
        let (point, weight) = glance.aim(self.last_time - glance.began, partner);
        Some((local(point), weight))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::{ExchangeTopic, ExchangeTurn};
    use crate::network::NetworkBuild;

    const PLAYER: [f64; 3] = [0., 0., -1.5];
    const WAVE: f64 = 1.6;

    fn speaking_pair() -> (Network, LifeSim, u32, u32) {
        let (net, mut life) = super::super::tests::lounge();
        life.enable_behavior = true;
        life.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
        let a = life.citizens[0].id;
        let b = life.citizens[1].id;
        let actors = life.citizens.iter().map(|c| life.dialogue_actor_input(c, 1.))
            .collect::<Vec<_>>();
        for i in 0..2 {
            assert!(life.dialogue.offer_exchange(ExchangeTurn {
                speaker: &actors[i], listener: &actors[1 - i],
                topic: ExchangeTopic::Conversation, item: "", revision: 1,
            }, 1.));
        }
        life.dialogue.meeting_audience(a, b);
        life.dialogue.step_exchange_only(&actors, PLAYER, 1.5);
        assert_eq!(life.dialogue.active_listener(a, WAVE), Some(b));
        (net, life, a, b)
    }

    fn target(life: &mut LifeSim, net: &Network, id: u32, elapsed: f64) -> Option<[f32; 3]> {
        life.last_time = WAVE + elapsed;
        life.update_wave_glances(net, life.last_time);
        let mut cue = NpcBehaviorCue::default();
        life.wave_glance(id, [0.; 2], &mut cue).map(|(pos, _)| pos)
    }

    #[test]
    fn companion_glance_is_delayed_brief_and_independent_of_the_greeting() {
        let (net, mut life, a, b) = speaking_pair();
        assert!(life.player_wave_in_room(&net, a, PLAYER, WAVE));
        assert_eq!(life.behavior_stats().player_waves, 1);
        assert!(life.resident_interrupted(a) && !life.resident_interrupted(b));
        assert!(life.citizen_memories(b).is_empty());
        assert!(life.dialogue.exchange_partner(a).is_none());
        assert!(life.wave_glances.get(&a).is_none());
        let peer_eye = crate::cafe_life::partner_eye(&life.citizens[0], 0.).map(|v| v as f32);
        assert_eq!(target(&mut life, &net, b, 0.), Some(peer_eye));
        assert_eq!(target(&mut life, &net, b, 0.35), Some([0., 1.62, -1.5]));
        assert_eq!(target(&mut life, &net, b, 1.1), Some(peer_eye));
        assert!(target(&mut life, &net, b, 2.5).is_none());
        assert!(life.wave_glances.is_empty());
        assert_eq!(life.interactions.get(fixture(0, 1)).unwrap().occupant, Some(b));
    }

    #[test]
    fn companion_glance_requires_the_listeners_own_sightline() {
        for blocked in [false, true] {
            let (mut net, mut life, a, b) = speaking_pair();
            if blocked {
                net.add(NetworkBuild {
                    occluders: vec![[[0.45, -2.35], [0.85, -2.35]]],
                    ..Default::default()
                });
                assert!(net.occluded_2d(life.citizens[1].pos, [PLAYER[0], PLAYER[2]]));
            } else {
                life.citizens[1].yaw = std::f64::consts::FRAC_PI_2;
            }
            assert!(life.player_wave_in_room(&net, a, PLAYER, WAVE));
            let partner = crate::cafe_life::partner_eye(&life.citizens[0], 0.).map(|v| v as f32);
            assert_eq!(target(&mut life, &net, b, 0.35), Some(partner));
        }
    }

    #[test]
    fn companion_glance_is_not_armed_by_a_cancelled_or_unspoken_wave() {
        let (net, mut life, a, b) = speaking_pair();
        assert!(!life.player_wave_in_room(&net, a, [0., 2., -1.5], WAVE));
        assert!(life.wave_glances.is_empty());
        assert_eq!(life.dialogue.active_listener(a, WAVE), Some(b));
        assert!(life.dialogue.interrupt_exchange(a, WAVE));
        assert!(life.player_wave_in_room(&net, a, PLAYER, WAVE + 0.1));
        assert!(life.wave_glances.is_empty());
    }

    #[test]
    fn companion_glance_loses_ownership_when_a_chair_or_resident_disappears() {
        for mode in 0..4 {
            let (net, mut life, a, b) = speaking_pair();
            assert!(life.player_wave_in_room(&net, a, PLAYER, WAVE));
            match mode {
                0 => life.venues.get_mut(0).unwrap().slots[1].occupant = ID_NONE,
                1 => life.citizens[0].materialized = false,
                2 => life.interactions.cancel(b),
                _ => life.player_pos = None,
            }
            assert!(target(&mut life, &net, b, 0.35).is_none());
            assert!(life.wave_glances.is_empty());
        }
    }

    #[test]
    fn companion_glance_retires_only_the_incidental_nod_and_preserves_other_cues() {
        let (net, mut life, a, b) = speaking_pair();
        assert!(life.player_wave_in_room(&net, a, PLAYER, WAVE));
        life.last_time = WAVE + 0.35;
        let origin = [100., -20.];
        let mut cue = NpcBehaviorCue {
            reaction: NpcReactionKind::BriefNod,
            alert_target: [-100., 1.62, 18.5],
            alert_weight: 0.8,
            ..Default::default()
        };
        assert_eq!(life.wave_glance(b, origin, &mut cue).unwrap().0, [-100., 1.62, 18.5]);
        assert_eq!(cue.reaction, NpcReactionKind::None);
        assert_eq!(cue.alert_weight, 0.);
        cue.alert_target = [0., 1.62, 1.];
        cue.alert_weight = 0.9;
        assert!(life.wave_glance(b, origin, &mut cue).is_none());
        assert_eq!(cue.alert_weight, 0.9);
        life.citizens[1].held_prop = HeldPropKind::CoffeeCup;
        let mut cue = NpcBehaviorCue::default();
        assert_eq!(life.wave_glance(b, origin, &mut cue).unwrap().1, 0.);
        assert_eq!(life.citizens[1].held_prop, HeldPropKind::CoffeeCup);
        assert_eq!(life.interactions.get(fixture(0, 1)).unwrap().occupant, Some(b));
    }
}
