//! Opt-in observations of the normal planner and movement loop. No worker
//! polling, private prompt fields, dialogue text or model-supplied coordinates.
use super::*;
use serde_json::{Value, json};
use std::time::Instant;

const MAX_EVENTS: usize = 256;
const MAX_TRIPS: usize = 64;
const MAX_TRACK_S: f64 = 1800.;

#[derive(Clone, Copy)]
struct Trip {
    citizen: CitizenId,
    walker: u32,
    index: usize,
    block: usize,
    purpose: WalkPurpose,
    original_goal: P2,
}

impl Trip {
    fn current<'a>(&self, life: &'a LifeSim) -> Option<&'a Citizen> {
        life.citizens.get(self.index).filter(|c| {
            c.id == self.citizen && c.walker_id == self.walker && c.active_block == self.block
                && c.materialized
        })
    }

    fn event(&self, kind: &str, seq: Option<u64>, time: f64) -> Value {
        let (purpose, destination) = match self.purpose {
            WalkPurpose::ToPlace(id) => ("to_place", Some(id)),
            WalkPurpose::ToCar { dest_place, .. } => ("to_car", Some(dest_place)),
            WalkPurpose::Stroll => ("stroll", None),
            WalkPurpose::DetourPoint(id) => ("detour", Some(id)),
        };
        json!({"event":kind,"time":time,"seq":seq,"citizen":self.citizen,"walker":self.walker,
            "index":self.index,"block":self.block,"purpose":purpose,
            "destination":destination,"original_goal":self.original_goal})
    }
}

pub(super) struct Receipt {
    trip: Trip,
    issued: f64,
    deadline: f64,
    sent: Instant,
    origin: P2,
    labels: Vec<String>,
    places: Vec<PlaceId>,
}

impl Receipt {
    pub(super) fn new(
        c: &Citizen, index: usize, purpose: WalkPurpose, time: f64, interval: f64,
        choices: &ResidentChoices, places: &[PlaceId],
    ) -> Self {
        let sent = Instant::now();
        let original_goal = match c.leg {
            CitizenLeg::Walking { goal, .. } => goal,
            _ => c.pos,
        };
        let mut labels = vec!["continue".to_owned()];
        labels.extend(choices.destinations.iter().map(|(name, _)| name.clone()));
        if choices.allow_approach {
            labels.extend(choices.listeners.iter().map(|id| format!("approach {id}")));
        }
        labels.extend(choices.listeners.iter().map(|id| format!("say {id}")));
        Self {
            trip: Trip { citizen: c.id, walker: c.walker_id, index, block: c.active_block,
                purpose, original_goal },
            issued: time, deadline: time + interval, sent, origin: c.pos,
            labels, places: places.to_vec(),
        }
    }
}

// Only echo a label from the actual offered menu. Never log a free-form
// response, including when a legacy provider sends an unoffered action.
pub(super) fn choice(life: &LifeSim, request: &Request, steps: &[MindAction]) -> Value {
    let selected = match steps {
        [MindAction::Reflect { .. }] => json!({"label":"continue"}),
        [MindAction::Speak { target_id: Some(id), .. }] if request.nearby.contains(id) => {
            json!({"label":format!("say {id}"),"listener":id})
        }
        [MindAction::ApproachCitizen { target_id, .. }] if request.nearby.contains(target_id) => {
            json!({"label":format!("approach {target_id}"),"listener":target_id})
        }
        [MindAction::WalkTo { place, x, z, .. }] => {
            let selected = request.places.iter().filter_map(|&id| life.places.get(id)).find(|p| {
                format!("{:?}", p.kind) == *place && distance(p.door.pos, [*x, *z]) < 0.5
            });
            selected.map(|p| json!({"label":format!("{:?}",p.kind),"place":p.id}))
                .unwrap_or(Value::Null)
        }
        _ => Value::Null,
    };
    let Some(label) = selected["label"].as_str() else { return Value::Null };
    if request.receipt.as_ref().is_some_and(|r| r.labels.iter().any(|s| s == label)) {
        selected
    } else {
        Value::Null
    }
}

fn rejection(reason: Rejected) -> &'static str {
    match reason {
        Rejected::Cancelled => "cancelled",
        Rejected::Expired => "expired",
        Rejected::ChangedTrip => "changed_trip",
        Rejected::InvalidAction => "invalid_action",
        Rejected::Listener => "listener_unavailable",
        Rejected::Destination => "unavailable_destination",
        Rejected::Footway => "no_footway",
        Rejected::AlreadyThere => "already_there",
        Rejected::NoRoute => "no_route",
    }
}

struct Movement {
    trip: Trip,
    seq: u64,
    started: f64,
    goal: P2,
    visit: Option<PlaceId>,
    entered: bool,
    resumed: bool,
}

#[derive(Default)]
pub(super) struct WalkLog {
    events: Vec<Value>,
    movements: HashMap<CitizenId, Movement>,
    dropped: usize,
    last_time: f64,
}

impl WalkLog {
    fn record(&mut self, event: Value, time: f64) {
        self.last_time = time;
        if self.events.len() < MAX_EVENTS {
            self.events.push(event);
        } else {
            self.dropped += 1;
        }
    }

    pub(super) fn drain(&mut self) -> Vec<Value> {
        let mut events = std::mem::take(&mut self.events);
        if self.dropped != 0 {
            events.push(json!({"event":"walk_log_overflow","time":self.last_time,
                "citizen":0,"seq":null,"dropped":std::mem::take(&mut self.dropped)}));
        }
        events
    }

    pub(super) fn issue(&mut self, receipt: &Receipt, seq: Option<u64>) {
        let kind = if seq.is_some() { "walk_issued" } else { "walk_busy" };
        let mut event = receipt.trip.event(kind, seq, receipt.issued);
        event["origin"] = json!(receipt.origin);
        event["labels"] = json!(receipt.labels);
        event["places"] = json!(receipt.places);
        if seq.is_some() {
            event["deadline"] = json!(receipt.deadline);
        }
        self.record(event, receipt.issued);
    }

    fn terminal(
        life: &LifeSim, request: &Request, time: f64, llm_ms: Option<f64>,
    ) -> Option<Value> {
        let receipt = request.receipt.as_ref()?;
        let mut event = receipt.trip.event("walk_result", Some(request.seq), time);
        event["issued"] = json!(receipt.issued);
        event["deadline"] = json!(receipt.deadline);
        event["sim_elapsed"] = json!(time - receipt.issued);
        event["elapsed_ms"] = json!(receipt.sent.elapsed().as_secs_f64() * 1000.);
        event["llm_ms"] = json!(llm_ms);
        event["position"] = json!(receipt.trip.current(life).map(|c| c.pos));
        Some(event)
    }

    pub(super) fn error(
        &mut self, life: &LifeSim, request: &Request, time: f64, llm_ms: f64, parse: bool,
    ) {
        let Some(mut event) = Self::terminal(life, request, time, Some(llm_ms)) else { return };
        event["outcome"] = json!("error");
        event["reason"] = json!(if parse { "parse" } else { "worker" });
        self.record(event, time);
    }

    pub(super) fn finish(
        &mut self, life: &LifeSim, request: &Request, time: f64, llm_ms: Option<f64>,
        choice: Option<Value>, result: Result<Applied, Rejected>,
    ) {
        let Some(receipt) = request.receipt.as_ref() else { return };
        let Some(mut event) = Self::terminal(life, request, time, llm_ms) else { return };
        event["choice"] = choice.unwrap_or(Value::Null);
        let outcome = match result {
            Err(reason) => {
                event["reason"] = json!(rejection(reason));
                "rejected"
            }
            Ok(Applied::Continued) => "continued",
            Ok(Applied::Spoke(utterance_id)) => {
                // Admission is the start of a live utterance. A later cut
                // can still prevent the listener from hearing it in full.
                event["source"] = json!("model");
                event["utterance_id"] = json!(utterance_id);
                if let Some(day) = request.previous_chat_day {
                    event["previous_chat_day"] = json!(day);
                }
                "spoken"
            }
            Ok(Applied::Moved { goal, visit }) => {
                let trip = receipt.trip;
                event["goal"] = json!(goal);
                event["visit"] = json!(visit);
                let tracking = self.movements.len() < MAX_TRIPS
                    || self.movements.contains_key(&trip.citizen);
                event["tracking"] = json!(tracking);
                if tracking {
                    let replaced = self.movements.insert(trip.citizen, Movement {
                        trip, seq: request.seq, started: time, goal, visit,
                        entered: false, resumed: false,
                    });
                    if let Some(previous) = replaced {
                        let mut superseded = previous.trip.event("walk_progress", Some(previous.seq), time);
                        superseded["stage"] = json!("superseded");
                        self.record(superseded, time);
                    }
                }
                if visit.is_some() { "visit" } else { "detour" }
            }
        };
        event["outcome"] = json!(outcome);
        self.record(event, time);
    }

    pub(super) fn observe(&mut self, life: &LifeSim, time: f64) {
        if self.movements.is_empty() {
            return;
        }
        let mut changes = Vec::new();
        self.movements.retain(|_, movement| {
            let Some((stage, done)) = movement.progress(life, time) else { return true };
            let mut event = movement.trip.event("walk_progress", Some(movement.seq), time);
            let position = movement.trip.current(life).map(|c| c.pos);
            event["stage"] = json!(stage);
            event["position"] = json!(position);
            event["goal"] = json!(movement.goal);
            event["goal_distance_m"] = json!(position.map(|p| distance(p, movement.goal)));
            event["visit"] = json!(movement.visit);
            changes.push(event);
            !done
        });
        for event in changes {
            self.record(event, time);
        }
    }
}

impl Movement {
    // Observe the installed leg rather than inferring an arrival from a
    // choice. An outer sidewalk waypoint is never an interior visit.
    fn progress(&mut self, life: &LifeSim, time: f64) -> Option<(&'static str, bool)> {
        let changed = Some(("interrupted", true));
        if time < self.started || time - self.started > MAX_TRACK_S {
            return Some(("tracking_ended", true));
        }
        let Some(c) = self.trip.current(life) else { return changed };
        let WalkPurpose::ToPlace(destination) = self.trip.purpose else { return changed };
        match c.leg {
            CitizenLeg::Walking { purpose: WalkPurpose::DetourPoint(id), goal, .. }
                if self.visit.is_none() && !self.resumed && id == destination && goal == self.goal => None,
            CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(id), .. }
                if Some(id) == self.visit && !self.resumed => None,
            CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(id), .. } if id == destination => {
                if self.resumed {
                    return None;
                }
                self.resumed = true;
                Some(("resumed", false))
            }
            CitizenLeg::InVenue { place_id, .. } if Some(place_id) == self.visit && !self.resumed => {
                if self.entered {
                    return None;
                }
                self.entered = true;
                Some(("entered", false))
            }
            CitizenLeg::InVenue { place_id, stage, .. }
                if self.resumed && place_id == destination && stage != VenueStage::ExitVenue => {
                    Some(("returned", true))
                }
            CitizenLeg::EnterBuilding { place_id, .. } if self.resumed && place_id == destination => {
                Some(("returned", true))
            }
            _ => changed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (LifeSim, Request) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let purpose = WalkPurpose::ToPlace(41);
        life.install_walk_leg(0, [12., 3.], purpose, None);
        life.citizens[0].materialized = true;
        let c = &life.citizens[0];
        let target = life.citizens[1].id;
        let choices = ResidentChoices {
            listeners: vec![target],
            allow_approach: false,
            destinations: vec![],
        };
        let request = Request {
            owner: None, seq: 5, index: 0, time: 1., block: c.active_block,
            purpose, nearby: vec![target], previous_chat_day: None, places: vec![],
            receipt: Some(Receipt::new(c, 0, purpose, 1., 10., &choices, &[])),
        };
        (life, request)
    }

    #[test]
    fn only_the_offered_label_survives_a_reply() {
        let (life, request) = fixture();
        let target = request.nearby[0];
        let speech = MindAction::Speak {
            target_id: Some(target), line: "private words".into(),
            emotion: "private mood".into(), volume: Default::default(),
        };
        let label = choice(&life, &request, &[speech]);
        assert_eq!(label, json!({"label":format!("say {target}"),"listener":target}));
        let unoffered = MindAction::ApproachCitizen {
            target_id: target, distance_m: 1., pace: Default::default(),
        };
        assert!(choice(&life, &request, &[unoffered]).is_null());
        let mut log = WalkLog::default();
        log.issue(request.receipt.as_ref().unwrap(), Some(request.seq));
        log.finish(&life, &request, 3., Some(1890.), Some(label), Ok(Applied::Spoke(19)));
        let events = log.drain();
        assert_eq!(events[1]["outcome"], "spoken");
        assert_eq!(events[1]["source"], "model");
        assert_eq!(events[1]["utterance_id"], 19);
        assert!(events[1].get("previous_chat_day").is_none());
        assert!(events[1].get("heard").is_none());
        assert_eq!(events[1]["llm_ms"], 1890.);
        assert!(!json!(events).to_string().contains("private"));
    }

    #[test]
    fn movement_requires_observed_resumption_and_return_for_the_same_walker() {
        let (mut life, request) = fixture();
        let mut log = WalkLog::default();
        let goal = [2., 1.];
        life.install_walk_leg(0, goal, WalkPurpose::DetourPoint(41), None);
        log.finish(&life, &request, 2., Some(900.), None, Ok(Applied::Moved { goal, visit: None }));
        log.observe(&life, 3.);
        let events = log.drain();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["outcome"], "detour");
        life.citizens[0].pos = goal;
        life.install_walk_leg(0, [12., 3.], request.purpose, None);
        log.observe(&life, 4.);
        assert_eq!(log.drain()[0]["stage"], "resumed");
        life.citizens[0].leg = CitizenLeg::EnterBuilding {
            place_id: 41, place_kind: PlaceKind::Workplace,
            door_normal: [0., 1.], timer_s: 0.,
        };
        log.observe(&life, 5.);
        assert_eq!(log.drain()[0]["stage"], "returned");
        log.observe(&life, 6.);
        assert!(log.drain().is_empty());

        life.install_walk_leg(0, goal, WalkPurpose::DetourPoint(41), None);
        log.finish(&life, &request, 7., Some(100.), None, Ok(Applied::Moved { goal, visit: None }));
        life.citizens[0].walker_id += 1;
        log.observe(&life, 8.);
        let events = log.drain();
        assert_eq!(events[1]["stage"], "interrupted");
        assert!(events[1]["position"].is_null());
    }

    #[test]
    fn undrained_receipts_are_bounded_and_report_loss() {
        let (_, request) = fixture();
        let mut log = WalkLog::default();
        for _ in 0..MAX_EVENTS + 3 {
            log.issue(request.receipt.as_ref().unwrap(), None);
        }
        let events = log.drain();
        assert_eq!(events.len(), MAX_EVENTS + 1);
        assert_eq!(events[0]["event"], "walk_busy");
        assert!(events[0]["seq"].is_null());
        assert_eq!(events[MAX_EVENTS]["dropped"], 3);
        assert!(log.drain().is_empty());
    }
}
