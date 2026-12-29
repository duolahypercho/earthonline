//! Small upper-body responses around a fixed chair contact. The caller
//! supplies the current frame's pose and the partner selected by attention.
//! Eye aim and palm support run afterwards.
use super::{
    BipPose, J_L_CLAV, J_NECK, J_R_CLAV, J_SPINE, J_SPINE1, J_SPINE2,
    LiveCitizenSpeechCue, LiveHeroRequest,
};
use crate::npc_live_motion::conversational_gesture_profile;
use eo_sim::output::{
    HeldPropKind, ID_NONE, NpcActionCue, NpcActivityHint, NpcBodyKind, NpcReactionKind, SocialState,
};
use glam::{Quat, Vec3, Vec4};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub(super) struct State {
    identity: Option<(u32, u32)>,
    // Forward lean, turn, lateral lean and collar lift in radians.
    response: Vec4,
    cadence: f32,
    release_delay: f32,
    turn: Turn,
}

/// A partner's gaze can remain through the gap between lines. Require
/// a reciprocal speaker and an actual voice or dialogue frame instead.
pub(super) fn speaking_partner(
    req: &LiveHeroRequest<'_>, requests: &[LiveHeroRequest<'_>],
    cues: &HashMap<u64, LiveCitizenSpeechCue>,
) -> bool {
    let Some(listener) = req.rich else { return false };
    let peer = listener.social_partner;
    if peer == ID_NONE || peer == listener.citizen_id { return false; }
    requests.iter().any(|other| {
        let Some(rich) = other.rich else { return false };
        if rich.citizen_id != peer || rich.social_partner != listener.citizen_id
            || !matches!(rich.social_state, SocialState::None | SocialState::ChatTalk)
            || rich.held_prop != HeldPropKind::None || rich.anger > 0.55
        {
            return false;
        }
        rich.behavior.is_speaking || cues.get(&other.citizen_key)
            .or_else(|| cues.get(&u64::from(peer)))
            .and_then(|cue| cue.speech_viseme).is_some_and(|voice| voice.is_speaking)
    })
}

#[derive(Clone, Debug, Default)]
struct Turn {
    peer: Option<u32>,
    heard: f32,
    silence: f32,
    responded: bool,
    pulse: Option<f32>,
}

impl Turn {
    fn advance(&mut self, peer: u32, speaking: bool, directed: bool, dt: f32, cadence: f32) -> f32 {
        if self.peer != Some(peer) {
            // Silence can expire an existing turn, but another silent
            // sample must not start a new one for the same partner.
            if !speaking {
                *self = Self::default();
                return 0.;
            }
            *self = Self { peer: Some(peer), ..Self::default() };
        }
        if speaking {
            self.heard += dt;
            self.silence = 0.;
        } else {
            self.silence += dt;
            if self.silence > 1.10 {
                *self = Self::default();
                return 0.;
            }
        }
        // A delivered nod owns this response. Never add another stroke
        // to an explicit nod or restart on a gap between spoken words.
        if directed {
            self.responded = true;
            self.pulse = None;
        } else if speaking && !self.responded && self.heard * cadence >= 0.52 {
            self.responded = true;
            self.pulse = Some(0.);
        }
        let Some(age) = &mut self.pulse else { return 0. };
        *age += dt;
        let u = (*age * cadence / 0.56).min(1.);
        if u >= 1. {
            self.pulse = None;
            return 0.;
        }
        (u * std::f32::consts::PI).sin().powi(2)
    }
}

fn unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0., 1.) } else { 0. }
}

fn response(
    req: &LiveHeroRequest<'_>, cue: LiveCitizenSpeechCue, partner: Vec3,
) -> Option<(Vec4, f32)> {
    let rich = req.rich?;
    let input = rich.interaction?;
    let rotation = Quat::from_array(req.agent.rot);
    if !rotation.is_normalized() { return None; }
    let ray = rotation.inverse() * (partner - Vec3::from(req.agent.pos));
    let distance = ray.x.hypot(ray.z);
    if !ray.is_finite() || !(0.35..=3.5).contains(&distance)
        || ray.z <= 0. || ray.y.abs() > 2.5
    {
        return None;
    }
    let behavior = rich.behavior;
    let voice = cue.speech_viseme.filter(|v| v.is_speaking);
    let talking = voice.is_some() || behavior.is_speaking;
    let nod = unit(behavior.listening_nod).max(unit(cue.listening_nod));
    let listening = unit(cue.listening_engagement)
        .max(if rich.social_state == SocialState::ChatListen { 0.88 } else { 0. });
    if !talking && listening == 0. && nod == 0. { return None; }

    let (amplitude, cadence) = conversational_gesture_profile(
        req.citizen_key, Some(unit(input.sociability)), unit(rich.arousal),
    );
    let (lean, lift) = if talking {
        let energy = voice.map_or(0.65, |v| unit(v.vocal_energy));
        let beat = unit(behavior.speaking_emphasis).max(voice.map_or(0., |v| unit(v.stress_beat)));
        (0.036 + 0.025 * energy + 0.032 * beat, 0.018 + 0.020 * energy + 0.050 * beat)
    } else {
        // A listener settles forward. A nod moves the collar a little,
        // leaving the actual head beat to the gaze controller.
        (0.038 * listening + 0.019 * nod, 0.010 * listening + 0.023 * nod)
    };
    // Keep each resident's preferred shoulder on a centred exchange.
    // A partner on one side draws the response toward that side instead.
    let side = if req.citizen_key.wrapping_mul(0x9e3779b97f4a7c15) >> 63 == 0 {
        1.
    } else {
        -1.
    };
    let direction = ray.x / distance;
    let lateral = (0.64 * direction + 0.24 * side).clamp(-0.7, 0.7);
    let turn = direction * 0.032 + lateral * 0.018;
    let signal = if talking { 1. } else { listening.max(nod) };
    let target = Vec4::new(lean, turn * signal, lateral * lean * 0.48, lift) * amplitude;
    Some((target, cadence))
}

impl State {
    /// Call on every frame. An absent partner releases the last response;
    /// a new owner, interrupted sample or competing contact clears it.
    pub(super) fn step(
        &mut self, pose: &mut BipPose, req: &LiveHeroRequest<'_>,
        cue: Option<LiveCitizenSpeechCue>, partner: Option<Vec3>, elapsed: f64, eligible: bool,
        partner_speaking: bool,
    ) -> f32 {
        let Some(rich) = req.rich.filter(|r| {
            eligible && r.citizen_id != ID_NONE && r.body_kind == NpcBodyKind::Adult
                && r.held_prop == HeldPropKind::None && req.agent.speed.abs() < 0.12
                && matches!(r.social_state, SocialState::None | SocialState::ChatTalk | SocialState::ChatListen)
                && matches!(r.behavior.reaction, NpcReactionKind::None | NpcReactionKind::BriefNod)
                && r.behavior.action_cue == NpcActionCue::None
                && r.interaction.is_some_and(|p| {
                    p.seat.is_some_and(|s| (0.98..=1.).contains(&s.weight))
                        && p.hand.is_none() && p.carry.is_none() && p.bag.is_none()
                        && p.bed.is_none() && p.cart.is_none() && p.sweep_footprint.is_none()
                        && !p.paired_cups && p.hand_mass_kg == [0.; 2] && p.meal_bite == 0.
                })
        }) else {
            *self = Self::default();
            return 0.;
        };
        let identity = Some((rich.citizen_id, req.agent.model));
        if identity != self.identity || !(elapsed > 0. && elapsed <= 0.1) {
            *self = Self { identity, ..Self::default() };
            return 0.;
        }
        let dt = elapsed as f32;
        let mut cue = cue.unwrap_or_default();
        let behavior = rich.behavior;
        let receptive = matches!(rich.social_state, SocialState::None | SocialState::ChatListen)
            && matches!(rich.activity_hint, NpcActivityHint::SitCafe | NpcActivityHint::SitOffice)
            && !behavior.is_speaking && !cue.speech_viseme.is_some_and(|v| v.is_speaking)
            && rich.valence >= -0.25 && rich.anger <= 0.55
            && behavior.reaction == NpcReactionKind::None;
        let listening = receptive && rich.social_partner != ID_NONE
            // The ambient gaze solver has its own free-running nod
            // when a live partner position isn't present.
            && behavior.conversation_partner_pos.iter().all(|v| v.is_finite());
        // A directed exchange can carry partner IDs and a voice without
        // the ambient ChatListen flag. Keep that person's inclination
        // through the gap between words, then let it settle.
        if listening && (partner_speaking || self.turn.peer == Some(rich.social_partner)) {
            cue.listening_engagement = unit(cue.listening_engagement).max(0.88);
        }
        let mut acknowledgement = 0.;
        let target = partner.and_then(|p| response(req, cue, p));
        let directed = unit(behavior.listening_nod).max(unit(cue.listening_nod)) > 0.;
        if !receptive {
            self.turn = Turn::default();
        } else if (!listening || target.is_none()) && let Some(peer) = self.turn.peer {
            // A word gap can temporarily remove the partner cue. Age the
            // turn without animating an absent speaker or repeating it.
            self.turn.advance(peer, false, directed, dt, self.cadence);
        }
        if let Some((mut target, cadence)) = target {
            if listening && (partner_speaking || self.turn.peer == Some(rich.social_partner)) {
                let pulse = self.turn.advance(rich.social_partner, partner_speaking, directed, dt, cadence);
                let social = unit(rich.interaction.unwrap().sociability);
                acknowledgement = pulse * (0.28 + 0.18 * social);
                target.x += 0.012 * acknowledgement;
                target.w += 0.007 * acknowledgement;
            }
            self.cadence = cadence;
            self.release_delay = 0.10 / cadence;
            self.response += (target - self.response) * (1. - (-dt * cadence / 0.19).exp());
        } else if self.response != Vec4::ZERO {
            // Let the last phrase settle before withdrawing. A new turn
            // interrupts the release without restarting from neutral.
            let off = (dt - self.release_delay).max(0.);
            self.release_delay = (self.release_delay - dt).max(0.);
            self.response *= (-off * self.cadence / 0.32).exp();
            if self.response.length_squared() < 1e-8 {
                self.response = Vec4::ZERO;
            }
        }
        if self.response == Vec4::ZERO { return 0.; }
        let [lean, turn, tilt, lift] = self.response.to_array();
        for (joint, share) in [(J_SPINE, 0.44), (J_SPINE1, 0.34), (J_SPINE2, 0.22)] {
            let swing = Quat::from_rotation_y(share * turn)
                * Quat::from_rotation_z(-share * tilt)
                * Quat::from_rotation_x(share * lean);
            pose.rotate_subtree(joint, swing);
        }
        // Preserve most of the head's elevation while the chest advances.
        pose.rotate_subtree(J_NECK, Quat::from_rotation_x(-0.70 * lean));
        for (joint, sign) in [(J_L_CLAV, 1.), (J_R_CLAV, -1.)] {
            let raise = lift * (1. + sign * (tilt * 8.).clamp(-0.35, 0.35));
            pose.rotate_subtree(joint, Quat::from_rotation_y(-sign * lift * 0.52)
                * Quat::from_rotation_z(sign * raise));
        }
        acknowledgement
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{J_HEAD, J_L_THIGH, J_PELVIS, J_R_THIGH};
    use crate::{GpuAgent, morphs::SpeechVisemeInput};
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
    use eo_sim::interaction::{HandTarget, InteractionPose, SeatTarget};
    use eo_sim::output::NpcRichState;

    fn resident(id: u32) -> NpcRichState {
        NpcRichState {
            citizen_id: id,
            interaction: Some(InteractionPose {
                seat: Some(SeatTarget { weight: 1., ..Default::default() }),
                sociability: 0.6,
                ..Default::default()
            }),
            social_state: SocialState::ChatListen,
            ..Default::default()
        }
    }

    fn request<'a>(agent: &'a GpuAgent, rich: &'a NpcRichState) -> LiveHeroRequest<'a> {
        LiveHeroRequest {
            citizen_key: u64::from(rich.citizen_id), agent_index: 0, agent, rich: Some(rich),
            region_origin: [0.; 2], dist_to_cam: 2., seated_wheel_local: None,
            seated_steer_rad: 0., ev100: 12., cold_fog: 0., rain_wetness: 0.,
            wind_world: Vec3::ZERO, dna: None, emit_strands: false, pose_override: None,
        }
    }

    #[test]
    fn attentive_turns_advance_the_chest_without_moving_the_seat() {
        let bind = canonical_bip_bind();
        let mut seated = BipPose::bind(&bind);
        for thigh in [J_L_THIGH, J_R_THIGH] {
            seated.rotate_subtree(thigh, Quat::from_rotation_x(-1.4));
        }
        let agent = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut rich = resident(8);
        let partner = Some(Vec3::new(0.23, 1.22, 2.));
        let mut state = State::default();
        let mut previous = seated.pos[J_HEAD];
        let mut listener = 0.;
        let mut speaker = 0.;
        for tick in 0..540 {
            rich.social_state = if tick < 120 { SocialState::ChatListen } else { SocialState::ChatTalk };
            let cue = LiveCitizenSpeechCue {
                speech_viseme: (tick >= 120).then_some(SpeechVisemeInput {
                    is_speaking: true, vocal_energy: 0.8, stress_beat: 0.9,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut pose = seated.clone();
            state.step(&mut pose, &request(&agent, &rich), Some(cue),
                if tick < 240 { partner } else { None }, 1. / 60., true, false);
            assert_eq!(pose.pos[J_PELVIS], seated.pos[J_PELVIS]);
            assert_eq!(pose.pos[J_L_THIGH..], seated.pos[J_L_THIGH..]);
            assert_eq!(pose.dq[J_L_THIGH..], seated.dq[J_L_THIGH..]);
            assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
            assert!(pose.pos[J_HEAD].distance(previous) < 0.01);
            previous = pose.pos[J_HEAD];
            let shift = pose.pos[J_SPINE2].z - seated.pos[J_SPINE2].z;
            assert!((0. ..0.05).contains(&shift));
            if tick == 119 { listener = shift; }
            if tick == 239 { speaker = shift; }
        }
        assert!(listener > 0.004 && speaker > listener * 1.5);
        assert_eq!(state.response, Vec4::ZERO);
    }

    #[test]
    fn attentive_requires_partner_and_yields_to_contact_or_a_new_actor() {
        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let agent = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut rich = resident(8);
        rich.behavior.is_speaking = true;
        let partner = Some(Vec3::new(0., 1.2, 2.));
        let mut state = State::default();
        for target in [None, Some(Vec3::NAN), Some(Vec3::NEG_Z), Some(Vec3::ZERO)] {
            let mut pose = base.clone();
            state.step(&mut pose, &request(&agent, &rich), None, target, 1. / 60., true, false);
            assert_eq!(pose.pos, base.pos);
        }
        for tick in 0..3 {
            let mut pose = base.clone();
            state.step(&mut pose, &request(&agent, &rich), None, partner, 1. / 60., true, false);
            if tick > 0 { assert_ne!(pose.pos, base.pos); }
        }
        let mut blocked = rich.clone();
        blocked.interaction.as_mut().unwrap().hand = Some(HandTarget::default());
        for (other, eligible, dt) in [
            (&blocked, true, 1. / 60.), (&rich, false, 1. / 60.),
            (&rich, true, 0.2), (&resident(9), true, 1. / 60.),
        ] {
            let mut trial = state.clone();
            let mut pose = base.clone();
            trial.step(&mut pose, &request(&agent, other), None, partner, dt, eligible, false);
            assert_eq!(pose.pos, base.pos);
            assert_eq!(trial.response, Vec4::ZERO);
        }
    }

    #[test]
    fn attentive_response_requires_a_real_reciprocal_speaker() {
        let actor = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut listener = resident(8);
        listener.social_partner = 547;
        let mut speaker = resident(547);
        speaker.social_state = SocialState::None;
        speaker.social_partner = 8;
        let req = request(&actor, &listener);
        let peer = request(&actor, &speaker);
        let mut cues = HashMap::new();
        assert!(!speaking_partner(&req, &[peer], &cues));
        cues.insert(547, LiveCitizenSpeechCue {
            speech_viseme: Some(SpeechVisemeInput { is_speaking: true, ..Default::default() }),
            ..Default::default()
        });
        assert!(speaking_partner(&req, &[peer], &cues));
        assert!(!speaking_partner(&req, &[], &cues));
        speaker.behavior.is_speaking = true;
        assert!(speaking_partner(&req, &[request(&actor, &speaker)], &HashMap::new()));
        speaker.social_partner = 22;
        assert!(!speaking_partner(&req, &[request(&actor, &speaker)], &cues));
        speaker.social_partner = 8;
        speaker.social_state = SocialState::ArgueTalk;
        assert!(!speaking_partner(&req, &[request(&actor, &speaker)], &cues));
    }

    #[test]
    fn attentive_one_acknowledgement_survives_pauses_and_yields_to_direction() {
        for hz in [30, 60, 120] {
            let dt = 1. / hz as f32;
            for pause in [0.3, 0.65, 1.] {
                let mut turn = Turn::default();
                let mut strokes = 0;
                let mut last = 0.;
                for i in 0..hz * 6 {
                    let speaking = i < hz * 2 || i >= hz * 2 + (pause * hz as f32) as i32;
                    let pulse = turn.advance(547, speaking, false, dt, 1.);
                    if pulse > 0. && last == 0. { strokes += 1; }
                    last = pulse;
                }
                assert_eq!(strokes, 1);
                for _ in 0..hz * 2 { turn.advance(547, false, false, dt, 1.); }
                assert!(turn.peer.is_none());
                for i in 0..hz * 2 {
                    assert_eq!(turn.advance(547, true, i == hz / 4, dt, 1.), 0.);
                }
            }
        }
    }

    #[test]
    fn attentive_directed_listener_inclines_only_while_free() {
        let bind = canonical_bip_bind();
        let agent = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut rich = resident(8);
        rich.activity_hint = NpcActivityHint::SitCafe;
        rich.social_state = SocialState::None;
        rich.social_partner = 547;
        rich.behavior.conversation_partner_pos = [0., 1.2, 2.];
        let partner = Some(Vec3::new(0., 1.2, 2.));
        let mut state = State::default();
        let mut peak = 0_f32;
        for _ in 0..90 {
            let mut pose = BipPose::bind(&bind);
            peak = peak.max(state.step(&mut pose, &request(&agent, &rich), None,
                partner, 1. / 60., true, true));
        }
        assert!(peak > 0.3 && peak < 0.5);
        for i in 0..4 {
            let mut blocked = rich.clone();
            match i {
                0 => blocked.held_prop = HeldPropKind::Phone,
                1 => blocked.interaction.as_mut().unwrap().meal_bite = 0.1,
                2 => blocked.social_state = SocialState::ArgueListen,
                _ => blocked.interaction.as_mut().unwrap().hand = Some(HandTarget::default()),
            }
            let mut trial = state.clone();
            let mut pose = BipPose::bind(&bind);
            assert_eq!(trial.step(&mut pose, &request(&agent, &blocked), None,
                partner, 1. / 60., true, true), 0.);
            assert_eq!(pose.pos, BipPose::bind(&bind).pos);
            assert_eq!(trial.response, Vec4::ZERO);
        }
    }

    #[test]
    fn attentive_listening_nods_and_personal_timing_are_not_synchronized() {
        let bind = canonical_bip_bind();
        let agent = GpuAgent { rot: Quat::IDENTITY.to_array(), scale: 1., ..Default::default() };
        let mut timing = Vec::new();
        for id in 1..=8 {
            let rich = resident(id);
            let req = request(&agent, &rich);
            let partner = Vec3::new(0., 1.2, 2.);
            let cue = LiveCitizenSpeechCue { listening_nod: 1., ..Default::default() };
            let plain = response(&req, LiveCitizenSpeechCue::default(), partner).unwrap().0;
            let nod = response(&req, cue, partner).unwrap().0;
            assert!(nod.x > plain.x && nod.w > plain.w);
            let mut state = State::default();
            for _ in 0..90 {
                state.step(&mut BipPose::bind(&bind), &req, Some(cue), Some(partner), 1. / 60., true, false);
            }
            let start = state.response.length();
            for _ in 0..24 {
                state.step(&mut BipPose::bind(&bind), &req, None, None, 1. / 60., true, false);
            }
            timing.push(state.response.length() / start);
        }
        assert!(timing.iter().any(|&v| (v - timing[0]).abs() > 0.02));
    }
}
