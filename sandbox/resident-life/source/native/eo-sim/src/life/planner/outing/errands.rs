//! Discretionary errands. A valid rating belongs to its original person,
//! position, timetable, catalog, and decision window.
use super::{
    sidewalk::{Path, anchor, bounded},
    *,
};
use crate::Network;
use anyhow::{Context, Result, ensure};
use std::{ops::Deref, sync::Weak};
mod footprint;
mod search;
pub(super) mod initiative;
pub use search::{Choices, Search};

const SCALE: [&str; 3] = ["eager", "open", "pass"];
const STOP: u32 = 180;
type Point = [f64; 2];

#[derive(Clone)]
pub struct Window {
    details: Arc<WindowDetails>,
    roster: Weak<()>,
    schedule: Vec<ScheduleBlock>,
    speed: f64,
    previous: PlaceKind,
}
pub struct WindowDetails {
    pub id: u32,
    pub day: u32,
    pub origin: u32,
    pub scheduled: Option<u32>,
    pub start: u32,
    pub deadline: u32,
    pub pos: Point,
}
impl Deref for Window {
    type Target = WindowDetails;
    fn deref(&self) -> &Self::Target {
        &self.details
    }
}

/// Only a completed probe can issue a stop. Expose the surveyed paths
/// for reading without letting callers replace a route or its endpoints.
pub struct Stop {
    details: StopDetails,
    window: Weak<WindowDetails>,
    from: Point,
    closed: Option<u32>,
    checked_at: f64,
}
pub struct StopDetails {
    pub id: u32,
    pub pos: Point,
    pub out: Path,
    pub back: Path,
}
impl Deref for Stop {
    type Target = StopDetails;
    fn deref(&self) -> &Self::Target {
        &self.details
    }
}
pub struct Rating {
    owner: Arc<()>,
    reply: Receiver<ChoiceResult>,
    sent: Instant,
    pub prompt: String,
    pub site: u32,
    recall: Vec<Value>,
    at: Point,
    until: f64,
    from: f64,
    window: Window,
}
pub enum Reply {
    Waiting,
    Expired,
    Rated(&'static str),
}

fn citizen(life: &LifeSim, id: u32) -> Result<&Citizen> {
    let o = life.outing_memory()?;
    let r = o
        .residents
        .iter()
        .find(|c| c.cid == id)
        .context("unregistered shopper")?;
    ensure!(Arc::ptr_eq(&o.catalog, &life.places), "catalog changed");
    life.citizens
        .get(r.index)
        .filter(|c| r.matches(c) && c.profile.age_group == AgeGroup::Adult)
        .context("errand identity changed")
}

fn purpose(k: PlaceKind) -> &'static str {
    match k {
        PlaceKind::Supermarket => "pick up groceries at the supermarket",
        PlaceKind::Convenience => "get a few supplies at the corner shop",
        PlaceKind::Restaurant => "get a meal at a restaurant",
        PlaceKind::Cafe => "take a break at a cafe",
        PlaceKind::ParkPlaza => "get some fresh air in the park",
        _ => "",
    }
}
impl LifeSim {
    /// Lunch bounded by actual work blocks, or a free stretch after getting home.
    pub fn errand_window(
        &self,
        net: &Network,
        id: u32,
        day: u32,
        work_break: bool,
    ) -> Result<Window> {
        let c = citizen(self, id)?;
        let sec = |s: ScheduleBlock| (s.start_hour * 3600.).ceil() as u32;
        let (origin, scheduled, start, limit, previous) = if work_break {
            let b = c
                .schedule
                .windows(3)
                .find(|b| {
                    b[0].place_id == c.work_place
                        && b[2].place_id == c.work_place
                        && matches!(b[1].place_kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                        && !b[1].is_cashier_shift
                        && !b[1].is_dog_walk
                })
                .context("no lunch break")?;
            (
                c.work_place,
                Some(b[1].place_id),
                sec(b[1]),
                sec(b[2]),
                b[0].place_kind,
            )
        } else {
            let b = *c.schedule.last().context("no way home")?;
            ensure!(
                b.place_id == c.home_place
                    && b.place_kind == PlaceKind::Home
                    && !b.is_cashier_shift
                    && !b.is_dog_walk,
                "protected time"
            );
            let previous = c.schedule.iter().rev().nth(1).unwrap_or(&b).place_kind;
            (c.home_place, None, sec(b) + 720, 86400, previous)
        };
        ensure!(
            day > 0 && start + 1200 <= limit && self.errand_history(id).iter().all(|m| m.day < day),
            "no current errand window"
        );
        let door = self.places.get(origin).context("missing origin")?.door.pos;
        Ok(Window {
            details: Arc::new(WindowDetails {
                id,
                day,
                origin,
                scheduled,
                start,
                deadline: start + 1200,
                pos: anchor(net, door, 5.).context("missing pavement")?,
            }),
            roster: Arc::downgrade(&self.outing_memory()?.session),
            schedule: c.schedule.clone(),
            speed: c.cruise_speed,
            previous,
        })
    }
}

impl Window {
    fn validate<'a>(&self, life: &'a LifeSim) -> Result<&'a Citizen> {
        let c = citizen(life, self.id)?;
        ensure!(
            self.roster
                .ptr_eq(&Arc::downgrade(&life.outing_memory()?.session))
                && self.schedule == c.schedule
                && self.speed == c.cruise_speed
                && life
                    .errand_history(self.id)
                    .iter()
                    .all(|m| m.day < self.day),
            "stale opportunity"
        );
        Ok(c)
    }
    fn eligible(&self, kind: PlaceKind) -> bool {
        !purpose(kind).is_empty()
            && (self.scheduled.is_none() || matches!(kind, PlaceKind::Restaurant | PlaceKind::Cafe))
    }

    fn fits(&self, place: &eo_data::places::Place, now: f64, meters: f64) -> bool {
        if !now.is_finite()
            || now < self.start as f64
            || !self.speed.is_finite()
            || self.speed <= 0.
        {
            return false;
        }
        let budget = (meters / self.speed).ceil() + STOP as f64 + 60.;
        let end = now + budget;
        end <= self.deadline as f64
            && place.is_open(now / 3600.)
            && place.is_open(end / 3600.)
            && (now as u32..=end as u32)
                .step_by(30)
                .all(|s| place.is_open(s as f64 / 3600.))
    }
    /// Cheap spatial pass. Probe each candidate separately so route checks can
    /// be spread over ticks. No study IDs or route coordinates select the stops.
    pub fn nearby(&self, life: &LifeSim, from: Point, closed: Option<u32>) -> Result<Vec<u32>> {
        self.validate(life)?;
        ensure!(distance(from, self.pos) < 120., "out of district");
        let mut ids = vec![];
        for kind in [
            PlaceKind::Supermarket,
            PlaceKind::Convenience,
            PlaceKind::Restaurant,
            PlaceKind::Cafe,
            PlaceKind::ParkPlaza,
        ] {
            if !self.eligible(kind) {
                continue;
            }
            ids.extend(
                life.places
                    .places_of_kind_in_radius(kind, from[0], from[1], 72.)
                    .into_iter()
                    .filter(|&k| Some(k) != closed),
            );
        }
        ids.sort_by(|&a, &b| {
            distance(from, life.places.get(a).unwrap().door.pos)
                .total_cmp(&distance(from, life.places.get(b).unwrap().door.pos))
                .then_with(|| a.cmp(&b))
        });
        Ok(ids)
    }
    pub fn probe(
        &self,
        life: &LifeSim,
        net: &Network,
        from: Point,
        id: u32,
        now: f64,
        closed: Option<u32>,
    ) -> Option<Stop> {
        self.validate(life).ok()?;
        let p = life.places.get(id)?;
        if Some(id) == closed
            || id == self.origin
            || !self.eligible(p.kind)
            || distance(from, self.pos) >= 120.
            || distance(p.door.pos, from) > 72.
            || !now.is_finite()
            || now < self.start as f64
        {
            return None;
        }
        let pos = anchor(net, p.door.pos, 5.)?;
        let out = bounded(net, from, pos, 80.)?;
        if out.meters < if closed.is_some() { 2. } else { 9. } || out.meters > 80. {
            return None;
        }
        let back = bounded(net, pos, self.pos, 80.)?;
        if back.meters > 80. {
            return None;
        }
        if !self.fits(p, now, out.meters + back.meters) {
            return None;
        }
        Some(Stop {
            details: StopDetails { id, pos, out, back },
            window: Arc::downgrade(&self.details),
            from,
            closed,
            checked_at: now,
        })
    }
    pub fn prompt(
        &self,
        life: &LifeSim,
        option: &Stop,
        closed: Option<u32>,
        history: bool,
    ) -> Result<String> {
        self.prompt_with_recall(life, option, closed, history).map(|(text, _)| text)
    }

    // Capture only the facts used in this prompt, without adding another
    // address or resident identifier to the rating trace.
    fn prompt_with_recall(
        &self,
        life: &LifeSim,
        option: &Stop,
        closed: Option<u32>,
        history: bool,
    ) -> Result<(String, Vec<Value>)> {
        let c = self.validate(life)?;
        let p = life.places.get(option.id).context("lost destination")?;
        ensure!(
            option.window.ptr_eq(&Arc::downgrade(&self.details))
                && option.closed == closed
                && Some(p.id) != closed
                && self.eligible(p.kind),
            "ineligible destination"
        );
        let routine = if self.scheduled.is_some() {
            "You have a break at work before returning to your job."
        } else if closed.is_some() {
            "You have time for a short local errand before going home."
        } else {
            "You are home after your day. You have enough time for a short local errand and to return."
        };
        let context = if let Some(id) = closed {
            format!(
                "You were on your way to place {id} but just learned it is closed. You can return now instead."
            )
        } else if self.scheduled == Some(option.id) {
            "This is your usual stop.".to_owned()
        } else {
            "This place is nearby.".to_owned()
        };
        // Relate the remembered fact to this specific venue. Nearby places
        // of the same kind do not share a closure or a visit.
        let remembered = |id| -> Result<String> {
            let k = life.places.get(id).context("lost errand landmark")?.kind;
            let kind = match k {
                PlaceKind::Supermarket => "supermarket",
                PlaceKind::Convenience => "corner shop",
                PlaceKind::Restaurant => "restaurant",
                PlaceKind::Cafe => "cafe",
                PlaceKind::ParkPlaza => "park",
                _ => "place",
            };
            let which = if id == p.id { "this same" } else { "the" };
            Ok(format!("{which} {kind} (place {id})"))
        };
        let mut memory = String::new();
        let mut recall = Vec::new();
        let relation = |id| if id == p.id { "same" } else { "other" };
        if history {
            for e in life
                .errand_history(self.id)
                .iter()
                .rev()
                .filter(|e| e.day < self.day && self.day - e.day <= 7)
                .take(2)
            {
                if let Some(k) = e.closed {
                    memory += &format!(
                        " On day {} you had to change plans when you learned {} was closed on your way there.",
                        e.day,
                        remembered(k)?
                    );
                }
                if let Some(k) = e.visited {
                    memory += &format!(" On day {} you stopped outside {}.", e.day, remembered(k)?);
                }
                if e.returned {
                    memory.push_str(" You got back.");
                }
                if e.closed.is_some() || e.visited.is_some() || e.returned {
                    recall.push(json!({
                        "day":e.day, "closure":e.closed.map(relation),
                        "visit":e.visited.map(relation), "returned":e.returned
                    }));
                }
            }
        }
        let role = match c.profile.occupation {
            Occupation::OfficeWorker => "an office worker",
            Occupation::DeliveryDriver => "a delivery driver",
            Occupation::Retiree => "retired",
            Occupation::Homemaker => "a homemaker",
            _ => "a local resident",
        };
        let text = format!(
            "At {:02}:{:02} your free time starts. Your previous scheduled stop was {:?}. You are {role}. {routine}{memory} {context} Place {} is listed open. You could {} after a {:.0} meter walk. Decide for yourself. Choose eager if you want this stop, open if you would like it, or pass if you would skip it.",
            self.start / 3600,
            self.start % 3600 / 60,
            self.previous,
            p.id,
            purpose(p.kind),
            option.out.meters
        );
        Ok((text, recall))
    }
    pub fn ask(
        &self,
        life: &LifeSim,
        from: Point,
        option: &Stop,
        closed: Option<u32>,
        history: bool,
        now: f64,
    ) -> Result<Rating> {
        let (prompt, recall) = self.prompt_with_recall(life, option, closed, history)?;
        let place = life.places.get(option.id).context("lost destination")?;
        // The walking study may translate a surveyed path within its lane.
        // Its controller independently checks the translated body sweep.
        ensure!(
            now >= option.checked_at
                && now + 300. < self.deadline as f64
                && distance(self.pos, from) <= 100.
                && distance(option.from, from) <= 0.6 + 1e-8
                && self.fits(place, now, option.out.meters + option.back.meters),
            "stale or displaced stop"
        );
        let payload = MindPromptPayload {
            citizen_id: self.id,
            citizen_name: String::new(),
            submitted_at_sim_s: now,
            urgency: Urgency::Routine,
            trigger: "errand".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let owner = Arc::new(());
        let sent = Instant::now();
        let reply = life
            .planner
            .as_ref()
            .context("missing planner")?
            .worker
            .submit_choice(
                payload,
                &SCALE,
                Duration::from_secs(22),
                Arc::downgrade(&owner),
            )
            .context("busy planner")?;
        Ok(Rating {
            owner,
            reply,
            sent,
            prompt,
            recall,
            site: option.id,
            at: from,
            from: now,
            until: (now + 180.).min(self.deadline as f64 - 300.),
            window: self.clone(),
        })
    }
}

impl Rating {
    /// A response is a one-shot suggestion. The caller re-probes the route
    /// and newly reported closures before committing to the trip.
    pub fn poll(&mut self, life: &LifeSim, at: Point, now: f64) -> Result<Reply> {
        if self.until == 0. {
            return Ok(Reply::Expired);
        }
        let active = self.window.validate(life).is_ok()
            && distance(at, self.at) < 0.02
            && now >= self.from
            && now < self.until
            && self.sent.elapsed() < Duration::from_secs(22);
        let v = if active {
            match self.reply.try_recv() {
                Err(TryRecvError::Empty) => return Ok(Reply::Waiting),
                Ok(ChoiceResult::Selected(n)) if n < SCALE.len() => Reply::Rated(SCALE[n]),
                Ok(ChoiceResult::Abstained) => Reply::Rated("abstain"),
                _ => Reply::Expired,
            }
        } else {
            Reply::Expired
        };
        self.owner = Arc::new(());
        self.until = 0.;
        Ok(v)
    }
}
/// Resolve independent assessments, using the shorter walk only for
/// equivalent positive ratings. A pass never becomes a fallback request.
pub fn preferred(scores: &[(u32, f64, &str)]) -> Option<u32> {
    let rank = |s: &str| match s {
        "eager" => 2,
        "open" => 1,
        _ => 0,
    };
    scores
        .iter()
        .filter(|q| rank(q.2) > 0 && q.1.is_finite() && q.1 > 0.)
        .min_by(|a, b| {
            rank(b.2)
                .cmp(&rank(a.2))
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.0.cmp(&b.0))
        })
        .map(|x| x.0)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        navigation::WalkMap,
        network::{FootEndBuild, FootwayBuild, NetworkBuild},
    };
    use eo_data::places::PlaceIndex;

    pub(super) fn district() -> (LifeSim, Network, u32) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        places[0].door.pos = [40., 14.];
        places[1].door.pos = [0., 14.];
        let mut park = places[0].clone();
        park.kind = PlaceKind::ParkPlaza;
        park.building_id = "park".into();
        park.door.pos = [50., 14.];
        places.push(park);
        life.places = Arc::new(PlaceIndex::from_places(places));
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.cruise_speed = 1.;
        c.home_place = 1;
        c.work_place = 41;
        let block = |start_hour, place_id, place_kind| ScheduleBlock {
            start_hour,
            place_id,
            place_kind,
            is_cashier_shift: false,
            is_dog_walk: false,
        };
        c.schedule = vec![
            block(8., 41, PlaceKind::Workplace),
            block(12., 0, PlaceKind::Cafe),
            block(13., 41, PlaceKind::Workplace),
            block(14., 1, PlaceKind::Home),
        ];
        let id = c.id;
        life.enable_planner(WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        ))
        .unwrap();
        life.set_invitation_residents(&[id]).unwrap();
        let mut map = WalkMap::default();
        map.sidewalk = Some(Arc::new(|_| true));
        map.pavement = Some(Arc::new(|_| true));
        map.elevation = Some(Arc::new(|_| 0.));
        map.blocked = Some(Arc::new(|_| false));
        net.walk_map = Some(Arc::new(map));
        let end = FootEndBuild {
            kerb_trim: 0.,
            crossing_arc: 0.,
            no_crossing: true,
            zebra_only: true,
        };
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[0., 14.], [60., 14.]],
                highway: "residential".into(),
                segment: "street".into(),
                road_side: 1,
                node_keys: Some(["a".into(), "b".into()]),
                normal: [0., 1.],
                cross_index: [None; 2],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            }],
            ..Default::default()
        });
        (life, net, id)
    }

    #[test]
    fn a_lunch_probe_cannot_bypass_the_narrower_menu() {
        let (life, net, id) = district();
        let lunch = life.errand_window(&net, id, 1, true).unwrap();
        let home = life.errand_window(&net, id, 1, false).unwrap();
        assert!(
            lunch
                .probe(&life, &net, lunch.pos, 42, lunch.start as f64, None)
                .is_none()
        );
        assert!(
            home.probe(&life, &net, home.pos, 42, home.start as f64, None)
                .is_some()
        );
        let stop = lunch
            .probe(&life, &net, lunch.pos, 0, lunch.start as f64, None)
            .unwrap();
        let prompt = lunch.prompt(&life, &stop, None, true).unwrap();
        assert!(prompt.starts_with(
            "At 12:00 your free time starts. Your previous scheduled stop was Workplace. You are "
        ));
        assert!(home.prompt(&life, &stop, None, true).is_err());
        assert!(lunch.prompt(&life, &stop, Some(42), true).is_err());
        assert!(
            lunch
                .ask(&life, [21., 14.], &stop, None, true, lunch.start as f64)
                .is_err()
        );
        assert!(
            lunch
                .ask(&life, lunch.pos, &stop, None, true, lunch.start as f64 - 1.)
                .is_err()
        );
    }

    #[test]
    fn a_recovery_prompt_uses_the_original_clock_and_the_previous_block() {
        let (life, net, id) = district();
        let home = life.errand_window(&net, id, 1, false).unwrap();
        let stop = home
            .probe(
                &life,
                &net,
                [15., 14.],
                42,
                home.start as f64 + 90.,
                Some(0),
            )
            .unwrap();
        let prompt = home.prompt(&life, &stop, Some(0), true).unwrap();
        assert!(prompt.starts_with(
            "At 14:12 your free time starts. Your previous scheduled stop was Workplace. You are "
        ));
        assert!(prompt.contains("You have time for a short local errand before going home."));
        assert!(!prompt.contains("You are home"));
        assert!(home.prompt(&life, &stop, None, true).is_err());
    }

    #[test]
    fn rating_recall_matches_only_the_visible_prompt_facts() {
        let (mut life, net, id) = district();
        for (day, target, closed, visited) in [
            (1, 42, None, Some(42)),
            (2, 0, Some(0), Some(42)),
            (3, 42, Some(42), None),
        ] {
            life.remember_errand(errand_log::Errand {
                day, id, origin: 1, target: Some(target), closed, visited, returned: true,
            }).unwrap();
        }
        let w = life.errand_window(&net, id, 4, false).unwrap();
        let stop = w.probe(&life, &net, w.pos, 42, w.start as f64, None).unwrap();
        let (text, recall) = w.prompt_with_recall(&life, &stop, None, true).unwrap();
        assert_eq!(text, w.prompt(&life, &stop, None, true).unwrap());
        assert!(text.contains("this same park (place 42) was closed"));
        assert!(text.contains("stopped outside this same park (place 42)"));
        assert!(!text.contains("On day 1"));
        assert_eq!(recall, vec![
            json!({"day":3,"closure":"same","visit":null,"returned":true}),
            json!({"day":2,"closure":"other","visit":"same","returned":true}),
        ]);
        let (hidden, recall) = w.prompt_with_recall(&life, &stop, None, false).unwrap();
        assert!(recall.is_empty());
        assert!(!hidden.contains("On day") && !hidden.contains("You got back."));
        assert_eq!(life.errand_history(id).len(), 3);
    }

    #[test]
    fn recording_the_day_expires_even_a_ready_rating() {
        let (mut life, net, id) = district();
        let w = life.errand_window(&net, id, 1, true).unwrap();
        let now = w.start as f64;
        let stop = w.probe(&life, &net, w.pos, 0, now, None).unwrap();
        let (tx, reply) = std::sync::mpsc::channel();
        let mut rating = Rating {
            owner: Arc::new(()),
            reply,
            sent: Instant::now(),
            prompt: w.prompt(&life, &stop, None, true).unwrap(),
            recall: Vec::new(),
            site: stop.id,
            at: w.pos,
            until: now + 180.,
            from: now,
            window: w.clone(),
        };
        tx.send(ChoiceResult::Selected(0)).unwrap();
        life.remember_errand(errand_log::Errand {
            day: w.day,
            id,
            origin: w.origin,
            target: None,
            closed: None,
            visited: None,
            returned: false,
        })
        .unwrap();
        assert!(matches!(
            rating.poll(&life, w.pos, now + 1.).unwrap(),
            Reply::Expired
        ));
        assert!(w.nearby(&life, w.pos, None).is_err());
        assert!(w.probe(&life, &net, w.pos, 0, now, None).is_none());
        assert!(w.prompt(&life, &stop, None, true).is_err());
        assert!(life.errand_window(&net, id, 2, true).is_ok());
    }

    #[test]
    fn assessment_order_cannot_select_the_trip() {
        let mut row = [(1, 50., "eager"), (2, 12., "open"), (3, 1., "pass")];
        for _ in 0..3 {
            assert_eq!(preferred(&row), Some(1));
            row.rotate_left(1);
        }
        row[0].2 = "open";
        assert_eq!(preferred(&row), Some(2));
        assert_eq!(preferred(&[(1, 10., "pass"), (2, 1., "abstain")]), None);
    }
}
