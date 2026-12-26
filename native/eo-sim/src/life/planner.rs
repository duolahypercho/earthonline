//! Optional local inference for existing residents. Only snapshots leave the
//! simulation thread. Results are suggestions tied to a particular walking leg.
use super::*;
use crate::cafe::decision::MenuOffer;
use crate::routing::offer_footway;
use crate::world_mind::ChoiceResult;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::Duration;
use crate::world_mind::{
    EARSHOT_NORMAL_M, MindAction, MindPromptPayload, ResidentChoices, Urgency, WorldMindConfig,
    WorldMindWorker, map_emotion_to_static_tag,
};

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PlannerStats {
    pub requests: u64,
    pub replies: u64,
    pub rejected: u64,
    pub walking_rejections: WalkRejections,
    pub errors: u64,
    pub parse_errors: u64,
    pub last_request_ms: f64,
    pub detours: u64,
    pub spoken: u64,
    pub choice_requests: u64,
    pub choice_replies: u64,
    pub choice_selected: u64,
    pub choice_abstained: u64,
    pub choice_rejected: u64,
    pub choice_errors: u64,
    pub choice_busy: u64,
    pub choice_orders: u64,
    pub short_replies: crate::world_mind::ShortReplyStats,
}

/// Why a valid model response could not be used at delivery. These are
/// distinct from transport and parsing errors. Each reply counts once.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct WalkRejections {
    pub cancelled: u64,
    pub expired: u64,
    pub changed_trip: u64,
    pub invalid_action: u64,
    pub listener_unavailable: u64,
    pub unavailable_destination: u64,
    pub no_footway: u64,
    pub already_there: u64,
    pub no_route: u64,
}

enum Rejected {
    Cancelled,
    Expired,
    ChangedTrip,
    InvalidAction,
    Listener,
    Destination,
    Footway,
    AlreadyThere,
    NoRoute,
}

impl PlannerStats {
    fn reject(&mut self, why: Rejected) {
        let causes = &mut self.walking_rejections;
        let count = match why {
            Rejected::Cancelled => &mut causes.cancelled,
            Rejected::Expired => &mut causes.expired,
            Rejected::ChangedTrip => &mut causes.changed_trip,
            Rejected::InvalidAction => &mut causes.invalid_action,
            Rejected::Listener => &mut causes.listener_unavailable,
            Rejected::Destination => &mut causes.unavailable_destination,
            Rejected::Footway => &mut causes.no_footway,
            Rejected::AlreadyThere => &mut causes.already_there,
            Rejected::NoRoute => &mut causes.no_route,
        };
        *count += 1;
        self.rejected += 1;
    }
}

struct Request {
    // The worker sees only a weak owner and cannot keep a stale walk alive.
    owner: Option<Arc<()>>,
    seq: u64,
    index: usize,
    time: f64,
    block: usize,
    purpose: WalkPurpose,
    nearby: Vec<CitizenId>,
    places: Vec<PlaceId>,
}

struct PendingChoice {
    // Dropping the offer also releases a queued or in-flight inference.
    _owner: Arc<()>,
    offer: MenuOffer,
    requested_at: f64,
    receiver: Mutex<Receiver<ChoiceResult>>,
}

const CHOICE_WINDOW: Duration = Duration::from_millis(2500);

pub(super) struct ResidentPlanner {
    choice: Option<PendingChoice>,
    next_choice_scan: f64,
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
        self.clear_menu_choices();
        self.cafe_decisions.model_orders = 0;
        self.planner = Some(Box::new(ResidentPlanner {
            choice: None,
            next_choice_scan: 0.,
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

    /// Leave the scheduler and factual dialogue available. Dropping the worker
    /// discards stale actions and stopping its exchange lane restores offline turns.
    pub fn disable_planner(&mut self) {
        self.planner = None;
        self.clear_menu_choices();
        self.dialogue.cancel_planner_exchanges();
    }

    pub fn planner_limits(&mut self, limit: usize, interval: f64) {
        if let Some(p) = self.planner.as_mut() {
            p.limit = limit.min(4);
            p.worker.set_resident_limit(p.limit);
            p.interval = interval.clamp(5., 120.);
            if p.limit == 0 {
                p.choice = None;
                self.dialogue.cancel_planner_exchanges();
                // Revoke the socket immediately, even if controls are
                // restored before the next simulation step.
                for request in p.pending.values_mut() {
                    request.owner = None;
                }
                p.next.clear();
            }
        }
        if limit == 0 {
            self.clear_menu_choices();
        }
    }

    pub fn planner_stats(&self) -> Option<PlannerStats> {
        self.planner.as_ref().map(|p| PlannerStats {
            choice_orders: self.cafe_decisions.model_orders,
            short_replies: p.worker.short_stats(),
            ..p.stats
        })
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
        || distance(c.pos, focus) > MATERIALIZE_RADIUS_M && life.followed_citizen() != Some(c.id)
        || matches!(purpose, WalkPurpose::DetourPoint(_))
        || c.profile.age_group == AgeGroup::Child
        || c.last_social.hold_position
        || !matches!(
            c.last_social.state,
            SocialState::None | SocialState::Greeting
        )
        || life.enable_cafe_life && (life.cafe_active(c.id) || life.resident_interrupted(c.id))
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
    // A visit already has a return trip. A second stop would overwrite it.
    if life.after_exit.contains_key(&c.id) {
        return None;
    }
    let fixed = |kind| matches!(kind, PlaceKind::Workplace | PlaceKind::School);
    if fixed(c.schedule.get(c.active_block)?.place_kind) || fixed(life.places.get(id)?.kind) {
        return None;
    }
    Some(id)
}

fn can_hear(life: &LifeSim, a: &Citizen, b: &Citizen) -> bool {
    a.id != b.id
        && b.materialized
        && !(life.enable_cafe_life && life.resident_interrupted(b.id))
        && matches!(b.leg, CitizenLeg::Walking { .. })
        && distance(a.pos, b.pos) <= EARSHOT_NORMAL_M
        && (!a.y.is_finite() || !b.y.is_finite() || (a.y - b.y).abs() < 2.)
}

impl ResidentPlanner {
    fn poll_choice(&mut self, life: &mut LifeSim, hour: f64, time: f64) {
        if let Some(mut pending) = self.choice.take() {
            if !life.enable_cafe_life || self.limit == 0 || time < pending.requested_at
                || life.current_menu(pending.offer.cid) != Some(pending.offer)
                || time - pending.requested_at >= CHOICE_WINDOW.as_secs_f64()
            {
                self.stats.choice_rejected += 1;
            } else {
                let receiver = pending.receiver.get_mut().unwrap_or_else(|e| e.into_inner());
                match receiver.try_recv() {
                    Err(TryRecvError::Empty) => self.choice = Some(pending),
                    Err(TryRecvError::Disconnected) | Ok(ChoiceResult::Failed) => {
                        self.stats.choice_errors += 1;
                    }
                    Ok(ChoiceResult::Late) => self.stats.choice_rejected += 1,
                    Ok(ChoiceResult::Abstained) => {
                        self.stats.choice_replies += 1;
                        self.stats.choice_abstained += 1;
                    }
                    Ok(ChoiceResult::Selected(index)) => {
                        self.stats.choice_replies += 1;
                        if life.accept_menu_choice(pending.offer, index) {
                            self.stats.choice_selected += 1;
                        } else {
                            self.stats.choice_rejected += 1;
                        }
                    }
                }
            }
        }
        if !life.enable_cafe_life || self.limit == 0 || self.choice.is_some()
            || time < self.next_choice_scan
        {
            return;
        }
        self.next_choice_scan = time + 0.25;
        let Some((offer, prompt)) = life.next_menu_offer(hour) else { return };
        let payload = MindPromptPayload {
            citizen_id: offer.cid,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "visit_preference".into(),
            system_prompt: String::new(),
            user_prompt: prompt,
            choices: None,
        };
        // Social turns get the first chance at a slot. A busy queue or an
        // unavailable worker leaves the usual order calculation in charge.
        let owner = Arc::new(());
        let Some(receiver) = self.worker.submit_choice(
            payload, &MenuOffer::LABELS, CHOICE_WINDOW, Arc::downgrade(&owner),
        ) else {
            self.stats.choice_busy += 1;
            return;
        };
        life.mark_menu_attempt(offer);
        self.stats.choice_requests += 1;
        self.choice = Some(PendingChoice { _owner: owner, offer, requested_at: time, receiver: Mutex::new(receiver) });
    }

    fn take_walk(&mut self, id: CitizenId, seq: u64) -> Option<Request> {
        // A completed answer may have been buffered before revocation.
        if self.pending.get(&id)?.seq != seq {
            return None;
        }
        self.pending.remove(&id)
    }

    pub(super) fn step(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        focus: P2,
        hour: f64,
        time: f64,
    ) {
        // Only inspect the handful of pending walks. A slot may have been
        // recycled or its occupant may already be on a different trip.
        let before = self.pending.len();
        self.pending.retain(|&id, request| {
            let reason = if request.owner.is_none() || !life.enable_behavior || self.limit == 0
                || life.enable_cafe_life && life.resident_interrupted(id)
            {
                Rejected::Cancelled
            } else if time < request.time || time - request.time > self.interval {
                Rejected::Expired
            } else if !life.citizens.get(request.index).is_some_and(|c| {
                c.id == id && c.active_block == request.block
                    && matches!(c.leg, CitizenLeg::Walking { purpose, .. } if purpose == request.purpose)
            }) {
                Rejected::ChangedTrip
            } else {
                return true;
            };
            self.stats.reject(reason);
            false
        });
        if self.pending.len() < before {
            // Let the next normal scan select a fresh prompt. Do not
            // resubmit a cancelled action in the same simulation step.
            self.next_scan = time + 0.25;
        }
        if life.enable_cafe_life && self.limit != 0 {
            let followed = life.followed_citizen();
            life.dialogue.poll_exchanges_following(&self.worker, time, followed);
        }
        self.poll_choice(life, hour, time);
        while let Some(result) = self.worker.try_decision() {
            let id = result.citizen_id;
            let Some(request) = self.take_walk(id, result.seq) else { continue };
            self.next.insert(id, time + self.interval);
            self.stats.last_request_ms = result.llm_ms;
            self.stats.parse_errors += u64::from(result.parse_failed);
            let Some(reply) = result.decision else {
                self.stats.errors += 1;
                continue;
            };
            self.stats.replies += 1;
            let result = self.apply(life, net, focus, hour, time, id, &request, reply.steps);
            if let Err(reason) = result {
                self.stats.reject(reason);
            }
        }
        // Walking requests can occupy a worker for several seconds. Leave
        // room for dialogue or a menu choice without raising the shared cap.
        let reserve_short = life.enable_cafe_life && self.limit > 1;
        let walking_limit = self.limit - usize::from(reserve_short);
        if !life.enable_behavior || self.pending.len() >= walking_limit || time < self.next_scan {
            return;
        }
        // One submission per scan keeps a crowded street from filling the
        // worker queue in one frame. No network calls run on this thread.
        self.next_scan = time + 0.25;
        let Some((index, c, purpose)) = life
            .citizens
            .iter()
            .enumerate()
            .filter_map(|(index, c)| {
                if self.pending.contains_key(&c.id)
                    || self.next.get(&c.id).is_some_and(|&t| t > time)
                {
                    return None;
                }
                walking_purpose(life, c, focus, time).map(|d| (index, c, d))
            })
            .min_by(|(_, a, _), (_, b, _)| {
                let followed = life.followed_citizen();
                (followed != Some(a.id)).cmp(&(followed != Some(b.id)))
                    .then_with(|| distance(a.pos, focus).total_cmp(&distance(b.pos, focus)))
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
                can_hear(life, c, b)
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
            || "walking".to_owned(),
            |kind| format!("to {kind:?}"),
        );
        let mut places = Vec::new();
        let destination =
            detour_destination(life, c, purpose).filter(|_| !self.visited.contains_key(&c.id));
        let start = destination.and_then(|_| offer_footway(net, c.pos, 4.));
        if let (Some(dest), Some(start)) = (destination, start) {
            for kind in [
                PlaceKind::Cafe,
                PlaceKind::Restaurant,
                PlaceKind::ParkPlaza,
                PlaceKind::Convenience,
            ] {
                // Stop at the nearest usable door of this kind. A closer
                // mapped place can be closed or have no usable footway.
                for id in life.places.places_of_kind_in_radius(
                    kind, c.pos[0], c.pos[1], FOLLOW_PIN_RADIUS_M,
                ) {
                    let Some(p) = life.places.get(id) else { continue };
                    if id == dest || !p.is_open(hour) || !life.permits_planned_stop(c, id, hour, time) {
                        continue;
                    }
                    let goal = life.fitted_entrance(id).unwrap_or(p.door.pos);
                    if distance(c.pos, goal) <= FOLLOW_PIN_RADIUS_M
                        && net.walk_map.as_ref().is_none_or(|m| m.clear(goal, goal))
                        && offer_footway(net, goal, 8.).is_some_and(|end| distance(start.pos, end.pos) >= 2.)
                    {
                        places.push(id);
                        break;
                    }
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
            "id={} {:?} {heading} {hour:.1}h rain {:.1} sociability {:.1}. ",
            c.id, c.profile.occupation, life.rain_intensity, c.personality.sociability
        );
        if start.is_none() {
            context.push_str("Stay on this trip. Only speak or reflect. ");
        }
        if let Some(d) = life.citizen_drives(c.id) {
            context.push_str(&format!(
                "Hunger {:.1} stress {:.1} energy {:.1}. ",
                d.hunger, d.stress, d.energy
            ));
        }
        if let Some(m) = life.behavior.strongest_player_memory(c.id, time) {
            context.push_str(&format!("Remembered {:?}. ", m.kind));
        }
        if life.enable_cafe_life {
            if let Some(d) = life.cafe_decision(c.id) {
                context.push_str(&format!("Cash {} cents. ", d.balance_cents));
                if let Some(item) = d.item && d.outcome == crate::cafe::CafeOutcome::Departed {
                    context.push_str(&format!("Last cafe order {}. ", item.name()));
                }
            }
            if let Some(m) = life.citizen_memories(c.id).into_iter()
                .filter(|m| m.kind == crate::behavior::MemoryKind::FriendlyChat)
                .max_by(|a, b| a.time.total_cmp(&b.time))
            {
                context.push_str(&format!("Friendly chat with id={}. ", m.actor_id));
            }
        }
        let mut passing_friend = None;
        for b in &nearby {
            let edge = life.social.graph.get(c.id, b.id);
            let relation = edge.map_or(crate::social::RelationKind::Stranger, |e| e.kind);
            context.push_str(&format!(
                "Nearby id={} {:?} {:?} {:.1}m. ",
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
                    "Place {:?} {:.0}m. ",
                    p.kind, distance(c.pos, life.fitted_entrance(*id).unwrap_or(p.door.pos))
                ));
            }
        }
        let heard = life
            .dialogue
            .recent_events()
            .filter(|e| {
                !e.lookahead_prebuffer
                    && e.listener_id == Some(c.id)
                    && listeners.contains(&e.speaker_id)
            })
            .last();
        let voluntary = start.is_some() && heard.is_none() && passing_friend.is_none();
        if let Some(e) = heard {
            context.push_str(&format!(
                "Heard from {}: {:?}. Answer briefly as you pass.",
                e.speaker_id, e.text
            ));
        } else if let Some(id) = passing_friend {
            context.push_str(&format!(
                "Greet your friend (id={id}) in passing while continuing on your way."
            ));
        }
        if voluntary {
            context.push_str(r#"Choose "continue" to keep walking."#);
            if !places.is_empty() {
                context.push_str(" Or choose a Place name for a stop.");
            }
            if !listeners.is_empty() {
                context.push_str(r#" Or "approach ID" or {"choice":"say ID","line":"brief greeting"} in passing."#);
            }
        }
        let job = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: format!("Resident {}", c.id),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: if voluntary { "walking" } else { "walking_reply" }.into(),
            system_prompt: if start.is_none() {
                "Speak briefly to a listed listener while walking, or reflect quietly. JSON only."
            } else {
                concat!(
                    "Choose one action. You can speak without stopping. Reply if addressed, or greet ",
                    "a passing friend with a short, natural line. Otherwise reflect to continue quietly, ",
                    "approach someone, or walk to a listed place. Use listed IDs and place names only. JSON only."
                )
            }.into(),
            user_prompt: context,
            choices: Some(ResidentChoices {
                listeners: listeners.clone(),
                allow_approach: start.is_some(),
                destinations: places.iter()
                    .filter_map(|id| life.places.get(*id).map(|p| (format!("{:?}", p.kind), p.door.pos)))
                    .collect(),
            }),
        };
        let owner = Arc::new(());
        if let Some(seq) = self.worker.submit_walk(job, Arc::downgrade(&owner)) {
            self.pending.insert(
                c.id,
                Request {
                    owner: Some(owner),
                    seq,
                    index,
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
    ) -> Result<(), Rejected> {
        let i = request.index;
        let Some(c) = life.citizens.get(i) else {
            return Err(Rejected::ChangedTrip);
        };
        if c.id != id || c.active_block != request.block
            || walking_purpose(life, c, focus, time) != Some(request.purpose)
        {
            return Err(Rejected::ChangedTrip);
        }
        if steps.len() != 1 {
            return Err(Rejected::InvalidAction);
        }
        let listener = |target| {
            life.citizens
                .iter()
                .find(|b| b.id == target && request.nearby.contains(&target) && can_hear(life, c, b))
        };
        let mut stop = None;
        let goal = match steps.pop().unwrap() {
            MindAction::Reflect { .. } => return Ok(()),
            MindAction::Speak {
                target_id,
                line,
                emotion,
                volume,
            } => {
                if DialogueDirector::mentions_transaction(&line) {
                    return Err(Rejected::InvalidAction);
                }
                let Some(other) = target_id.and_then(listener) else {
                    return Err(Rejected::Listener);
                };
                if line.is_empty()
                    || life.dialogue.is_citizen_speaking(other.id, time)
                    || !life.dialogue.pair_available(id, other.id, time)
                {
                    return Err(Rejected::Listener);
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
                return Ok(());
            }
            MindAction::WalkTo { place, x, z, .. } => {
                // Only accept a door actually offered in this request. The
                // model's coordinates are never applied to the resident.
                let Some(p) = request
                    .places
                    .iter()
                    .filter_map(|id| life.places.get(*id))
                    .find(|p| {
                        p.is_open(hour)
                            && place == format!("{:?}", p.kind)
                            && distance(p.door.pos, [x, z]) < 0.5
                    })
                else {
                    return Err(Rejected::Destination);
                };
                if let Some(entrance) = life.fitted_entrance(p.id) {
                    stop = Some(p.id);
                    entrance
                } else {
                    p.door.pos
                }
            }
            MindAction::ApproachCitizen { target_id, .. } => {
                let Some(other) = listener(target_id) else {
                    return Err(Rejected::Listener);
                };
                other.pos
            }
            _ => return Err(Rejected::InvalidAction),
        };
        let Some(destination) = detour_destination(life, c, request.purpose) else {
            return Err(Rejected::ChangedTrip);
        };
        if self.visited.get(&id) == Some(&request.block)
            || distance(c.pos, goal) > FOLLOW_PIN_RADIUS_M
            || net.walk_map.as_ref().is_some_and(|m| !m.clear(goal, goal))
        {
            return Err(Rejected::Destination);
        }
        let (Some(start), Some(end)) = (
            offer_footway(net, c.pos, 4.),
            offer_footway(net, goal, 8.),
        ) else {
            return Err(Rejected::Footway);
        };
        if distance(start.pos, end.pos) < 2. {
            return Err(Rejected::AlreadyThere);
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
            return Err(Rejected::NoRoute);
        };
        if let Some(place) = stop {
            if !life.begin_planned_stop(i, place, destination, hour, time) {
                return Err(Rejected::Destination);
            }
            life.install_walk_leg(i, goal, WalkPurpose::ToPlace(place), Some(route));
        } else {
            life.install_walk_leg(
                i,
                end.pos,
                WalkPurpose::DetourPoint(destination),
                Some(route),
            );
        }
        self.visited.insert(id, request.block);
        self.stats.detours += 1;
        Ok(())
    }
}


#[cfg(test)]
mod choice_tests {
    use super::*;
    use crate::cafe::decision::queued_guest;
    use crate::world_mind::DEFAULT_LLM_ENDPOINT_URL;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::time::Instant;

    fn stub(
        answer: String,
        check: impl FnOnce(&serde_json::Value) + Send + 'static,
    ) -> (String, std::thread::JoinHandle<()>) {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/chat/completions", server.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = server.accept().unwrap();
            stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut size = 0;
            loop {
                let mut line = String::new();
                assert!(reader.read_line(&mut line).unwrap() > 0);
                if line == "\r\n" { break; }
                if let Some(value) = line.strip_prefix("Content-Length: ") {
                    size = value.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; size];
            reader.read_exact(&mut body).unwrap();
            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
            check(&request);
            let body = serde_json::json!({"choices":[{"message":{"content":answer}}]}).to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        });
        (url, handle)
    }

    fn ask(url: &str) -> PlannerStats {
        let (mut life, offer) = queued_guest();
        let mut cfg = WorldMindConfig::with_endpoint(url);
        cfg.worker_threads = 1;
        life.enable_planner(cfg).unwrap();
        let mut planner = life.planner.take().unwrap();
        let started = Instant::now();
        // Only the test harness waits. The simulation polls once per step
        // and is free to reach the till before the worker returns.
        while started.elapsed() < CHOICE_WINDOW + Duration::from_millis(100) {
            planner.poll_choice(&mut life, 9., started.elapsed().as_secs_f64());
            if planner.stats.choice_requests > 0 && planner.choice.is_none() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(planner.stats.choice_requests, 1);
        assert_eq!(life.cafe_decision(offer.cid).unwrap().balance_cents, 900);
        assert_eq!(life.cafe_diagnostics().orders, 0);
        planner.stats
    }

    fn walking_fixture(cafe: bool) -> (Network, LifeSim) {
        let (net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_behavior = true;
        life.enable_cafe_life = cafe;
        for c in &mut life.citizens {
            c.materialized = true;
            c.profile.age_group = AgeGroup::Adult;
            c.schedule[c.active_block].is_cashier_shift = false;
            c.last_social = Default::default();
            c.pos = [0.; 2];
            c.y = 0.;
            c.leg = CitizenLeg::Walking {
                goal: [1., 0.],
                purpose: WalkPurpose::Stroll,
                route: None,
                step_idx: 0,
                footway: 0,
                arc: 0.,
                dir: 1,
                kerb_wait: None,
                crossing_leg: None,
            };
        }
        (net, life)
    }

    #[test]
    fn walking_saturation_leaves_one_short_request_slot_only_during_cafe_life() {
        use crate::dialogue::{ExchangeTopic, ExchangeTurn};
        for (cafe, limit, expected) in [(true, 4, 3), (true, 2, 1), (true, 1, 1), (false, 4, 4)] {
            let (net, mut life) = walking_fixture(cafe);
            let cfg = WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL);
            life.enable_planner(cfg).unwrap();
            life.planner_limits(limit, 10.);
            let mut planner = life.planner.take().unwrap();
            planner.worker.hold_jobs();
            for tick in 0..8 {
                planner.step(&mut life, &net, [0.; 2], 9., tick as f64 * 0.25);
            }
            assert_eq!(planner.pending.len(), expected);
            let mut free = life.citizens.iter().filter(|c| !planner.pending.contains_key(&c.id));
            let a = life.dialogue_actor_input(free.next().unwrap(), 2.);
            let b = life.dialogue_actor_input(free.next().unwrap(), 2.);
            assert!(life.dialogue.offer_exchange(ExchangeTurn {
                speaker: &a,
                listener: &b,
                topic: ExchangeTopic::Conversation,
                item: "",
                revision: 1,
            }, 2.));
            life.dialogue.poll_exchanges(&planner.worker, 2.);
            assert_eq!(life.dialogue_stats().exchange_requests, u64::from(cafe && limit > 1));
        }
    }

    #[test]
    fn changed_walk_releases_queued_slot_and_cannot_consume_a_later_trip() {
        let (net, mut life) = walking_fixture(true);
        let id = life.citizens[0].id;
        assert!(life.follow_citizen(Some(id)));
        life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL)).unwrap();
        life.planner_limits(1, 10.);
        let mut planner = life.planner.take().unwrap();
        planner.worker.hold_jobs();
        planner.step(&mut life, &net, [0.; 2], 9., 0.);
        let old = planner.pending[&id].seq;
        let CitizenLeg::Walking { purpose, .. } = &mut life.citizens[0].leg else {
            panic!("expected a walking resident");
        };
        *purpose = WalkPurpose::ToPlace(41);
        planner.step(&mut life, &net, [0.; 2], 9., 0.1);
        assert_eq!(planner.stats.walking_rejections.changed_trip, 1);
        assert!(planner.pending.is_empty());
        planner.step(&mut life, &net, [0.; 2], 9., 0.4);
        let fresh = planner.pending[&id].seq;
        assert_ne!(fresh, old);
        assert!(planner.take_walk(id, old).is_none());
        assert_eq!(planner.pending[&id].seq, fresh);
        assert_eq!(planner.stats.requests, 2);
        assert_eq!(planner.stats.rejected, 1);
        assert_eq!(planner.stats.errors, 0);
        assert_eq!(planner.worker.short_stats().cancelled, 0);
    }

    #[test]
    fn walking_speech_rejects_invented_transactions_but_keeps_social_lines() {
        for (line, allowed) in [
            ("I PAID for your coffee.", false),
            ("I ordered us two drinks!", false),
            ("I reserved a table.", false),
            ("Want to grab a coffee?", true),
            ("What a lovely morning!", true),
        ] {
            let (net, mut life) = walking_fixture(true);
            life.citizens.truncate(2);
            life.citizens[1].pos = [1., 0.];
            let target = life.citizens[1].id;
            let answer = serde_json::json!({
                "emotion":"warm", "steps":[{"action":"speak","target_id":target,"line":line}]
            });
            let (url, server) = stub(answer.to_string(), move |request| {
                let prompt = request["messages"][1]["content"].as_str().unwrap();
                assert!(prompt.contains(&format!("Nearby id={target} ")));
            });
            let mut config = WorldMindConfig::with_endpoint(url);
            config.worker_threads = 1;
            life.enable_planner(config).unwrap();
            let mut planner = life.planner.take().unwrap();
            planner.step(&mut life, &net, [0.; 2], 9., 0.);
            assert_eq!(planner.stats.requests, 1);
            let started = Instant::now();
            while planner.stats.replies == 0 && planner.stats.errors == 0
                && started.elapsed() < Duration::from_secs(2)
            {
                planner.step(&mut life, &net, [0.; 2], 9., 0.1);
                std::thread::yield_now();
            }
            assert_eq!(planner.stats.replies, 1);
            server.join().unwrap();
            assert_eq!(planner.stats.spoken, u64::from(allowed));
            assert_eq!(planner.stats.walking_rejections.invalid_action, u64::from(!allowed));
            assert_eq!(life.dialogue.recent_events().any(|event| event.text == line), allowed);
            assert_eq!(life.cafe_diagnostics().payments, 0);
        }
    }

    #[test]
    fn queued_guest_uses_a_bounded_local_choice_or_abstains() {
        for (answer, selected, abstained, errors) in [
            (r#"{"choice":"cappuccino"}"#, 1, 0, 0),
            (r#"{"choice":"abstain"}"#, 0, 1, 0),
            (r#"{"choice":"tea"}"#, 0, 0, 1),
        ] {
            let (url, server) = stub(answer.to_owned(), |request| {
                let prompt = request["messages"][0]["content"].as_str().unwrap();
                assert!(prompt.contains("Wallet 900 cents") && prompt.contains("milk preference"));
                assert!(prompt.contains("Fatigue") && prompt.contains("hunger") && prompt.contains("/10"));
                assert!(prompt.contains("cappuccino 450 cents") && prompt.contains("abstain"));
                assert_eq!(request["max_tokens"], 16);
                assert_eq!(request["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"],
                    serde_json::json!(["espresso", "cappuccino", "abstain"]));
            });
            let stats = ask(&url);
            server.join().unwrap();
            assert_eq!((stats.choice_selected, stats.choice_abstained, stats.choice_errors),
                (selected, abstained, errors));
        }
    }

    #[test]
    fn stale_offer_releases_the_worker_slot_before_the_deadline() {
        let (mut life, offer) = queued_guest();
        life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL)).unwrap();
        let mut planner = life.planner.take().unwrap();
        planner.worker.hold_jobs();
        planner.worker.set_resident_limit(1);
        planner.poll_choice(&mut life, 9., 0.);
        assert_eq!(planner.stats.choice_requests, 1);
        assert!(life.set_cafe_balance(offer.cid, 0));
        planner.poll_choice(&mut life, 9., 0.1);
        assert_eq!(planner.stats.choice_rejected, 1);
        let (mut next, _) = queued_guest();
        planner.poll_choice(&mut next, 9., 0.3);
        assert_eq!(planner.stats.choice_requests, 2);
        assert_eq!(planner.worker.short_stats().cancelled, 1);
        assert_eq!(life.cafe_diagnostics().orders, 0);
    }

    #[test]
    fn a_late_or_cancelled_preference_cannot_reach_the_till() {
        let (mut life, offer) = queued_guest();
        life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL)).unwrap();
        let mut planner = life.planner.take().unwrap();
        let (send, receiver) = std::sync::mpsc::sync_channel(1);
        send.try_send(ChoiceResult::Selected(1)).unwrap();
        life.mark_menu_attempt(offer);
        planner.choice = Some(PendingChoice { _owner: Arc::new(()), offer, requested_at: 0., receiver: Mutex::new(receiver) });
        planner.poll_choice(&mut life, 9., CHOICE_WINDOW.as_secs_f64());
        assert_eq!(planner.stats.choice_rejected, 1);
        assert_eq!(planner.stats.choice_selected, 0);
        let (send, receiver) = std::sync::mpsc::sync_channel(1);
        planner.choice = Some(PendingChoice { _owner: Arc::new(()), offer, requested_at: 3., receiver: Mutex::new(receiver) });
        life.planner = Some(planner);
        life.planner_limits(0, 10.);
        assert!(send.try_send(ChoiceResult::Selected(1)).is_err());
        assert_eq!(life.cafe_decision(offer.cid).unwrap().item, None);
    }

    #[test]
    #[ignore = "requires a local Qwen3 server on 127.0.0.1:8088"]
    fn live_qwen3_queued_guest_choice() {
        let config = WorldMindConfig::default();
        let stats = ask(config.endpoint_url.as_deref().expect("local planner endpoint"));
        println!("grounded guest preference {stats:?}");
        assert_eq!(stats.choice_selected + stats.choice_abstained, 1);
        assert_eq!(stats.choice_errors + stats.choice_rejected, 0);
    }
}
