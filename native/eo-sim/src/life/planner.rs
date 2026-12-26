//! Optional local inference for existing residents. Only snapshots leave the
//! simulation thread. Results are suggestions tied to a particular walking leg.
use super::*;
use crate::world_mind::{
    EARSHOT_NORMAL_M, MindAction, MindPromptPayload, ResidentChoices, Urgency, WorldMindConfig,
    WorldMindWorker, map_emotion_to_static_tag,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct PlannerStats {
    pub requests: u64,
    pub replies: u64,
    pub rejected: u64,
    pub errors: u64,
    pub parse_errors: u64,
    pub last_request_ms: f64,
    pub detours: u64,
    pub spoken: u64,
}

struct Request {
    cancelled: bool,
    time: f64,
    block: usize,
    purpose: WalkPurpose,
    nearby: Vec<CitizenId>,
    places: Vec<PlaceId>,
}

pub(super) struct ResidentPlanner {
    worker: WorldMindWorker,
    pending: HashMap<CitizenId, Request>,
    next: HashMap<CitizenId, f64>,
    visited: HashMap<CitizenId, usize>,
    next_scan: f64,
    limit: usize,
    interval: f64,
    stats: PlannerStats,
}

impl LifeSim {
    /// Enabling this is explicit. The normal scheduler remains active even
    /// when the local model is busy, returns an invalid action or is offline.
    pub fn enable_planner(&mut self, config: WorldMindConfig) -> anyhow::Result<()> {
        let worker = WorldMindWorker::residents(&config)?;
        self.planner = Some(Box::new(ResidentPlanner {
            worker,
            pending: HashMap::new(),
            next: HashMap::new(),
            visited: HashMap::new(),
            next_scan: 0.,
            limit: config.worker_threads.clamp(1, 4),
            interval: config.routine_interval_s.clamp(5., 120.),
            stats: PlannerStats::default(),
        }));
        Ok(())
    }

    pub fn planner_limits(&mut self, limit: usize, interval: f64) {
        if let Some(p) = self.planner.as_mut() {
            p.limit = limit.min(4);
            p.interval = interval.clamp(5., 120.);
            if p.limit == 0 {
                // The worker keys completions by resident ID. Retain the
                // slot until its cancelled reply arrives, even after re-enable.
                for request in p.pending.values_mut() {
                    request.cancelled = true;
                }
                p.next.clear();
            }
        }
    }

    pub fn planner_stats(&self) -> Option<PlannerStats> {
        self.planner.as_ref().map(|p| p.stats)
    }
}

fn distance(a: P2, b: P2) -> f64 {
    geom::hypot(a[0] - b[0], a[1] - b[1])
}

fn walking_purpose(life: &LifeSim, c: &Citizen, focus: P2, now: f64) -> Option<WalkPurpose> {
    let CitizenLeg::Walking {
        purpose,
        crossing_leg: None,
        kerb_wait: None,
        ..
    } = c.leg
    else {
        return None;
    };
    if !c.materialized
        || distance(c.pos, focus) > MATERIALIZE_RADIUS_M
        || matches!(purpose, WalkPurpose::DetourPoint(_))
        || c.profile.age_group == AgeGroup::Child
        || c.last_social.hold_position
        || !matches!(
            c.last_social.state,
            SocialState::None | SocialState::Greeting
        )
        || life.behavior.on_detour(c.id)
        || life.dialogue.is_citizen_speaking(c.id, now)
        || life.last_crime_directives.contains_key(&c.id)
        || life.last_story_directives.contains_key(&c.id)
        || life.boarding.values().any(|owner| *owner == Some(c.id))
        || c.schedule.get(c.active_block)?.is_cashier_shift
    {
        return None;
    }
    Some(purpose)
}

fn detour_destination(life: &LifeSim, c: &Citizen, purpose: WalkPurpose) -> Option<PlaceId> {
    let WalkPurpose::ToPlace(id) = purpose else {
        return None;
    };
    let fixed = |kind| matches!(kind, PlaceKind::Workplace | PlaceKind::School);
    if fixed(c.schedule.get(c.active_block)?.place_kind) || fixed(life.places.get(id)?.kind) {
        return None;
    }
    Some(id)
}

fn can_hear(a: &Citizen, b: &Citizen) -> bool {
    a.id != b.id
        && b.materialized
        && matches!(b.leg, CitizenLeg::Walking { .. })
        && distance(a.pos, b.pos) <= EARSHOT_NORMAL_M
        && (!a.y.is_finite() || !b.y.is_finite() || (a.y - b.y).abs() < 2.)
}

impl ResidentPlanner {
    pub(super) fn step(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        focus: P2,
        hour: f64,
        time: f64,
    ) {
        while let Some(result) = self.worker.try_decision() {
            let id = result.citizen_id;
            let Some(request) = self.pending.remove(&id) else {
                continue;
            };
            if !request.cancelled {
                self.next.insert(id, time + self.interval);
            }
            self.stats.last_request_ms = result.llm_ms;
            self.stats.parse_errors += u64::from(result.parse_failed);
            let Some(reply) = result.decision else {
                self.stats.errors += 1;
                continue;
            };
            self.stats.replies += 1;
            if request.cancelled
                || !life.enable_behavior
                || self.limit == 0
                || time < request.time
                || time - request.time > self.interval
                || !self.apply(life, net, focus, hour, time, id, &request, reply.steps)
            {
                self.stats.rejected += 1;
            }
        }
        if !life.enable_behavior || self.pending.len() >= self.limit || time < self.next_scan {
            return;
        }
        // One submission per scan keeps a crowded street from filling the
        // worker queue in one frame. No network calls run on this thread.
        self.next_scan = time + 0.25;
        let Some((c, purpose)) = life
            .citizens
            .iter()
            .filter_map(|c| {
                if self.pending.contains_key(&c.id)
                    || self.next.get(&c.id).is_some_and(|&t| t > time)
                {
                    return None;
                }
                walking_purpose(life, c, focus, time).map(|d| (c, d))
            })
            .min_by(|(a, _), (b, _)| {
                distance(a.pos, focus)
                    .total_cmp(&distance(b.pos, focus))
                    .then(a.id.cmp(&b.id))
            })
        else {
            return;
        };
        if self
            .visited
            .get(&c.id)
            .is_some_and(|&b| b != c.active_block)
        {
            self.visited.remove(&c.id);
        }
        let mut nearby: Vec<_> = life
            .citizens
            .iter()
            .filter(|b| {
                can_hear(c, b)
                    && life.dialogue.pair_available(c.id, b.id, time)
                    && !life.dialogue.is_citizen_speaking(b.id, time)
            })
            .collect();
        nearby.sort_by(|a, b| distance(a.pos, c.pos).total_cmp(&distance(b.pos, c.pos)));
        nearby.truncate(4);
        let trip = match purpose {
            WalkPurpose::ToPlace(id) | WalkPurpose::ToCar { dest_place: id, .. } => {
                life.places.get(id).map(|place| place.kind)
            }
            _ => None,
        };
        let heading = trip.map_or_else(
            || "out for a walk".to_owned(),
            |kind| format!("headed to {kind:?}"),
        );
        let mut places = Vec::new();
        let destination =
            detour_destination(life, c, purpose).filter(|_| !self.visited.contains_key(&c.id));
        if let Some(dest) = destination {
            for kind in [
                PlaceKind::Cafe,
                PlaceKind::Restaurant,
                PlaceKind::ParkPlaza,
                PlaceKind::Convenience,
            ] {
                if let Some(id) = life.places.nearest_open_of_kind(
                    kind,
                    c.pos[0],
                    c.pos[1],
                    hour,
                    FOLLOW_PIN_RADIUS_M,
                ) && id != dest
                {
                    places.push(id);
                }
            }
        }
        // Do not spend a model slot when there is no decision to make.
        if places.is_empty() && nearby.is_empty() {
            self.next.insert(c.id, time + self.interval);
            return;
        }
        let listeners: Vec<_> = nearby.iter().map(|b| b.id).collect();
        let mut context = format!(
            "YOU: id={} {:?}, {heading}, time {hour:.2}, rain {:.1}, sociability {:.1}. ",
            c.id, c.profile.occupation, life.rain_intensity, c.personality.sociability
        );
        if destination.is_none() {
            context.push_str("Stay on this trip. Only speak or reflect. ");
        }
        if let Some(d) = life.citizen_drives(c.id) {
            context.push_str(&format!(
                "Hunger {:.1}, stress {:.1}, energy {:.1}. ",
                d.hunger, d.stress, d.energy
            ));
        }
        if let Some(m) = life.behavior.strongest_player_memory(c.id, time) {
            context.push_str(&format!("Remembered {:?}. ", m.kind));
        }
        let mut passing_friend = None;
        for b in &nearby {
            let edge = life.social.graph.get(c.id, b.id);
            let relation = edge.map_or(crate::social::RelationKind::Stranger, |e| e.kind);
            context.push_str(&format!(
                "Nearby id={} {:?}, {:?}, {:.1} metres away. ",
                b.id,
                b.profile.occupation,
                relation,
                distance(c.pos, b.pos)
            ));
            if edge.is_some_and(|e| {
                e.effective_affinity() >= crate::social::FRIENDLY_AFFINITY_THRESHOLD
            }) {
                context.push_str("You recognize each other and are on good terms. ");
                passing_friend.get_or_insert(b.id);
            }
        }
        for id in &places {
            if let Some(p) = life.places.get(*id) {
                context.push_str(&format!(
                    "Place {:?} x={:.1} z={:.1}. ",
                    p.kind, p.door.pos[0], p.door.pos[1]
                ));
            }
        }
        if let Some(e) = life
            .dialogue
            .recent_events()
            .filter(|e| {
                !e.lookahead_prebuffer
                    && e.listener_id == Some(c.id)
                    && listeners.contains(&e.speaker_id)
            })
            .last()
        {
            context.push_str(&format!(
                "Heard from {}: {:?}. Answer briefly as you pass.",
                e.speaker_id, e.text
            ));
        } else if let Some(id) = passing_friend {
            context.push_str(&format!(
                "Greet your friend (id={id}) in passing while continuing on your way."
            ));
        }
        let job = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: format!("Resident {}", c.id),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "walking".into(),
            system_prompt: concat!(
                "Choose one action. You can speak without stopping. Reply if addressed, or greet ",
                "a passing friend with a short, natural line. Otherwise reflect to continue quietly, ",
                "approach someone, or walk to a listed place. Use only listed IDs or coordinates. JSON only."
            ).into(),
            user_prompt: context,
            choices: Some(ResidentChoices {
                listeners: listeners.clone(),
                allow_approach: destination.is_some(),
                allow_walk: !places.is_empty(),
            }),
        };
        if self.worker.submit(job) {
            self.pending.insert(
                c.id,
                Request {
                    cancelled: false,
                    time,
                    block: c.active_block,
                    purpose,
                    nearby: listeners,
                    places,
                },
            );
            self.stats.requests += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        focus: P2,
        hour: f64,
        time: f64,
        id: CitizenId,
        request: &Request,
        mut steps: Vec<MindAction>,
    ) -> bool {
        let Some(i) = life.citizens.iter().position(|c| c.id == id) else {
            return false;
        };
        let c = &life.citizens[i];
        if c.active_block != request.block
            || walking_purpose(life, c, focus, time) != Some(request.purpose)
            || steps.len() != 1
        {
            return false;
        }
        let listener = |target| {
            life.citizens
                .iter()
                .find(|b| b.id == target && request.nearby.contains(&target) && can_hear(c, b))
        };
        let goal = match steps.pop().unwrap() {
            MindAction::Reflect { .. } => return true,
            MindAction::Speak {
                target_id,
                line,
                emotion,
                volume,
            } => {
                let Some(other) = target_id.and_then(listener) else {
                    return false;
                };
                if line.is_empty()
                    || life.dialogue.is_citizen_speaking(other.id, time)
                    || !life.dialogue.pair_available(id, other.id, time)
                {
                    return false;
                }
                let pos = [
                    other.pos[0],
                    if other.y.is_finite() {
                        other.y + 1.56
                    } else {
                        1.56
                    },
                    other.pos[1],
                ];
                let actor = life.dialogue_actor_input(c, time);
                let voice = life.citizen_voice_profile(id);
                life.dialogue.say_planned(
                    &actor,
                    (other.id, pos),
                    voice,
                    line,
                    map_emotion_to_static_tag(&emotion, false, false, volume),
                    time,
                );
                self.stats.spoken += 1;
                return true;
            }
            MindAction::WalkTo { x, z, .. } => {
                // Only accept a door actually offered in this request. The
                // model's coordinates are never applied to the resident.
                let Some(p) = request
                    .places
                    .iter()
                    .filter_map(|id| life.places.get(*id))
                    .find(|p| p.is_open(hour) && distance(p.door.pos, [x, z]) < 0.5)
                else {
                    return false;
                };
                p.door.pos
            }
            MindAction::ApproachCitizen { target_id, .. } => {
                let Some(other) = listener(target_id) else {
                    return false;
                };
                other.pos
            }
            _ => return false,
        };
        let Some(destination) = detour_destination(life, c, request.purpose) else {
            return false;
        };
        if self.visited.get(&id) == Some(&request.block)
            || distance(c.pos, goal) > FOLLOW_PIN_RADIUS_M
        {
            return false;
        }
        let (Some(start), Some(end)) = (
            nearest_footway(net, c.pos, 4.),
            nearest_footway(net, goal, 8.),
        ) else {
            return false;
        };
        if distance(start.pos, end.pos) < 2. {
            return false;
        }
        let Some(route) = find_footway_route(
            net,
            start.footway,
            start.arc,
            end.footway,
            end.arc,
            DEFAULT_MAX_EXPANSIONS,
        )
        .filter(|r| !r.steps.is_empty()) else {
            return false;
        };
        life.install_walk_leg(
            i,
            end.pos,
            WalkPurpose::DetourPoint(destination),
            Some(route),
        );
        self.visited.insert(id, request.block);
        self.stats.detours += 1;
        true
    }
}
