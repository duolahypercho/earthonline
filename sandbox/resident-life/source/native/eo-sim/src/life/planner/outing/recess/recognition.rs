//! Quiet recognition while eating. Ownership of a seat, a remembered
//! exchange, an independent wish to look up and a safe pause in eating
//! are separate conditions. No meal clock changes and no implied reply.
use super::*;

const STRENGTH: f32 = 0.81;
const NOTICE_S: f64 = 1.65;
const REMEMBER_S: f64 = 35.;
const SUBMIT_PERIOD: u64 = 30;

#[derive(Default)]
pub(super) struct Notices(BTreeMap<u32, Notice>);

struct Notice {
    peer: u32,
    visit: Visit,
    theirs: Visit,
    talked: Day,
    offered: f64,
    phase: State,
}

struct Waiting {
    since: Instant,
    retry: f64,
    attempts: u32,
    labels: &'static [&'static str],
    prompt: String,
}
impl Waiting {
    fn remaining(&self, now: Instant) -> Duration {
        WALL.saturating_sub(now.saturating_duration_since(self.since))
    }

    fn expired(&self, offered: f64, now: f64) -> bool {
        !now.is_finite()
            || now < offered
            || now - offered >= WAIT_S * 0.5
            || self.since.elapsed() >= WALL
    }
}

enum State {
    Waiting(Waiting),
    Asking(Question),
    Ready(f64),
    Looking(f64),
    Clear,
    Done,
}

fn same_table(life: &LifeSim, a: Visit, b: Visit) -> bool {
    if a.venue != b.venue || a.place != b.place || a.slot == b.slot || a.object == b.object {
        return false;
    }
    let Some(room) = life.venues.get(a.venue) else {
        return false;
    };
    let Some((x, y)) = room
        .slots
        .get(a.slot as usize)
        .zip(room.slots.get(b.slot as usize))
    else {
        return false;
    };
    if x.group != y.group || x.kind != SmartSlotKind::CafeSeat || y.kind != SmartSlotKind::CafeSeat
    {
        return false;
    }
    let delta = [y.pos[0] - x.pos[0], y.pos[2] - x.pos[2]];
    let meters = delta[0].hypot(delta[1]);
    // A seat at the same cluster behind the diner is out of view.
    let forward = x.heading.sin() * delta[0] + x.heading.cos() * delta[1];
    (0.5..=2.5).contains(&meters) && forward >= meters * 0.17
}

// On the daily meal clock chewing spans the entire rest after contact.
// Require a lowered hand, past the swallow and before the next lift.
// Looking is silent, and never starts during the reach or a bite.
fn safe_pause(cue: crate::interaction::meal::Cue, floor: f64) -> bool {
    cue.paid
        && cue.served
        && !cue.unavailable
        && !cue.done
        && cue.chewing
        && cue.mouthfuls > 0
        && cue.held
        && cue.hand.is_some_and(|h| {
            h.action == "Grip"
                && h.bite == 0.
                && h.weight >= 0.98
                && h.object == cue.object
                && (0.55..=0.93).contains(&(h.point[1] - floor))
        })
}

fn release(c: &mut Citizen, peer: u32) {
    let s = &mut c.last_social;
    if s.partner_id == peer && s.look_at_weight == STRENGTH && s.state == SocialState::None {
        s.partner_id = ID_NONE;
        s.look_at_weight = 0.;
        s.look_at_world = [f64::NAN; 3];
    }
}

fn record(o: &mut Outings, id: u32, n: &Notice, time: f64, action: &str, details: Value) {
    let r = &mut o.recess;
    if r.events.len() == 128 {
        r.events.pop_front();
    }
    let mut event = json!({
        "event": "table_notice", "action":action, "time":time, "citizen":id,
        "companion":n.peer,"place":n.visit.place,"object":n.visit.object,"peer_object":n.theirs.object,
        "day": n.visit.day.saturating_add(o.day_offset), "previous_chat_day":n.talked,
        "elapsed_s":time-n.offered,"tick":r.tick,
    });
    if let Value::Object(extra) = details {
        event.as_object_mut().unwrap().extend(extra);
    }
    r.events.push_back(event);
}

impl Notices {
    pub(super) fn pending(&self) -> bool {
        self.0
            .values()
            .any(|n| matches!(n.phase, State::Waiting(_) | State::Asking(_)))
    }

    pub(super) fn cancel(&mut self) {
        for n in self.0.values_mut() {
            n.phase = State::Clear;
        }
    }

    pub(super) fn clear(&mut self, people: &mut [Citizen]) {
        for (&id, n) in &mut self.0 {
            if matches!(n.phase, State::Looking(_) | State::Clear)
                && let Some(c) = people.iter_mut().find(|c| c.id == id)
            {
                release(c, n.peer);
            }
            n.phase = State::Done;
        }
    }

    fn offer(
        life: &LifeSim,
        o: &Outings,
        worker: &WorldMindWorker,
        r: &Resident,
        hour: f64,
        time: f64,
    ) -> Option<(Notice, Value)> {
        let c = life.citizens.get(r.index).filter(|c| r.matches(c))?;
        if !c.materialized || c.profile.age_group != AgeGroup::Adult || life.table_meal(c.id)?.done
        {
            return None;
        }
        let v = seated_visit(life, r, hour, time)?;
        let (meters, peer, theirs, talked) = o
            .residents
            .iter()
            .filter(|b| b.cid != r.cid)
            .filter_map(|b| {
                let p = life.citizens.get(b.index)?;
                if p.profile.age_group != AgeGroup::Adult || !p.materialized {
                    return None;
                }
                let theirs = seated_visit(life, b, hour, time)?;
                if !same_table(life, v, theirs) {
                    return None;
                }
                let when = o.previous_chat(life, c, p, hour, time)?;
                Some((distance(c.pos, p.pos), p.id, theirs, when))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))?;
        let drives = life
            .daily_drives(c.id)
            .or_else(|| life.citizen_drives(c.id))?;
        let ago = v.day.saturating_add(o.day_offset).saturating_sub(talked);
        let labels: &'static [&'static str] =
            if crate::rng::keyed_random(&format!("{}/{talked}", c.id), "table-notice") < 0.5 {
                &["glance", "eat"]
            } else {
                &["eat", "glance"]
            };
        let prompt = format!(
            "You are eating lunch. A neighbor you spoke with {ago} day(s) ago is also eating at your table. You feel {:.0}% hungry, {:.0}% energetic and {:.0}% sociable. Would you rather glance up briefly between bites or keep your attention on lunch? Either is fine. No conversation or change of plans.",
            100. * drives.hunger,
            100. * drives.energy,
            100. * c.personality.sociability
        );
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "table_notice".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let sent = Instant::now();
        let reply = worker.submit_choice(payload, labels, WALL, Arc::downgrade(&owner));
        let submitted = reply.is_some();
        let phase = if let Some(reply) = reply {
            State::Asking(Question {
                _owner: owner,
                reply: Mutex::new(reply),
                sent,
                labels,
            })
        } else {
            // A busy worker has not expressed this resident's preference.
            // Retry the same private question only while both seats, both
            // meals and the conversation memory still describe the visit.
            State::Waiting(Waiting {
                since: sent,
                retry: time + 1.,
                attempts: 1,
                labels,
                prompt: prompt.clone(),
            })
        };
        Some((
            Notice {
                peer,
                visit: v,
                theirs,
                talked,
                offered: time,
                phase,
            },
            json!({
                "meters":meters,"prompt":prompt,"offered":labels,"submitted":submitted
            }),
        ))
    }

    pub(super) fn step(
        &mut self,
        life: &mut LifeSim,
        o: &mut Outings,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        let today = day(hour, time);
        for index in 0..o.residents.len() {
            let r = &o.residents[index];
            let id = r.cid;
            if self.0.get(&id).is_none_or(|n| n.visit.day != today) {
                // Reading a current seat is cheap. A full table lookup and a
                // possible request are staggered, at most once a half second.
                if o.recess.tick % SUBMIT_PERIOD != u64::from(id) % SUBMIT_PERIOD {
                    continue;
                }
                if let Some((notice, details)) = Self::offer(life, o, worker, r, hour, time) {
                    record(o, id, &notice, time, "offer", details);
                    self.0.insert(id, notice);
                }
                continue;
            }
            let n = self.0.get_mut(&id).unwrap();
            if matches!(n.phase, State::Done) {
                continue;
            }
            let valid = seated_visit(life, r, hour, time) == Some(n.visit)
                && life.table_meal(id).is_some_and(|v| !v.done)
                && !matches!(n.phase, State::Clear)
                && same_table(life, n.visit, n.theirs);
            let peer = o
                .residents
                .iter()
                .find(|p| p.cid == n.peer)
                .filter(|p| valid && seated_visit(life, p, hour, time) == Some(n.theirs))
                .map(|p| p.index);
            let i = r.index;
            let Some(j) = peer else {
                if let Some(c) = life.citizens.get_mut(i).filter(|c| r.matches(c)) {
                    release(c, n.peer);
                }
                n.phase = State::Done;
                record(o, id, n, time, "revoked", Value::Null);
                continue;
            };
            if let State::Waiting(wait) = &mut n.phase {
                if wait.expired(n.offered, time) {
                    let attempts = wait.attempts;
                    n.phase = State::Done;
                    record(
                        o,
                        id,
                        n,
                        time,
                        "admission_expired",
                        json!({"attempts":attempts}),
                    );
                    continue;
                }
                if time < wait.retry {
                    continue;
                }
                let remembered =
                    o.previous_chat(life, &life.citizens[i], &life.citizens[j], hour, time);
                if remembered != Some(n.talked) {
                    n.phase = State::Done;
                    record(
                        o,
                        id,
                        n,
                        time,
                        "revoked",
                        json!({"reason":"changed_conversation"}),
                    );
                    continue;
                }
                wait.attempts += 1;
                wait.retry = time + 1.;
                let payload = MindPromptPayload {
                    citizen_id: id,
                    citizen_name: String::new(),
                    submitted_at_sim_s: time,
                    urgency: Urgency::Routine,
                    trigger: "table_notice".into(),
                    system_prompt: String::new(),
                    user_prompt: wait.prompt.clone(),
                    choices: None,
                };
                let owner = Arc::new(());
                // Account for time behind the other diner. Admission must
                // never create a new deadline or a second full inference window.
                let sent = wait.since;
                let budget = wait.remaining(Instant::now());
                if budget.is_zero() { continue; }
                let Some(reply) =
                    worker.submit_choice(payload, wait.labels, budget, Arc::downgrade(&owner))
                else {
                    continue;
                };
                let attempts = wait.attempts;
                let wall_ms = wait.since.elapsed().as_secs_f64() * 1e3;
                n.phase = State::Asking(Question {
                    _owner: owner,
                    reply: Mutex::new(reply),
                    sent,
                    labels: wait.labels,
                });
                record(
                    o,
                    id,
                    n,
                    time,
                    "admitted",
                    json!({"attempts":attempts,"queue_ms":wall_ms,
                        "remaining_ms":budget.as_secs_f64()*1000.}),
                );
            }
            if let State::Asking(q) = &mut n.phase {
                let elapsed = q.sent.elapsed();
                let answer = if !time.is_finite() || time < n.offered
                    || time - n.offered >= WAIT_S || elapsed >= WALL {
                    "timeout"
                } else {
                    match q
                        .reply
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner())
                        .try_recv()
                    {
                        Err(TryRecvError::Empty) => continue,
                        Ok(ChoiceResult::Selected(k)) if k < q.labels.len() => q.labels[k],
                        Ok(ChoiceResult::Abstained) => "abstain",
                        _ => "unavailable",
                    }
                };
                n.phase = if answer == "glance" {
                    State::Ready(time + REMEMBER_S)
                } else {
                    State::Done
                };
                record(
                    o,
                    id,
                    n,
                    time,
                    "reply",
                    json!({"answer":answer,"elapsed_ms":elapsed.as_secs_f64()*1000.}),
                );
            }
            if matches!(n.phase, State::Done) {
                continue;
            }
            let social = &life.citizens[i].last_social;
            let available = (social.partner_id == ID_NONE && social.look_at_weight <= 0.)
                || (matches!(n.phase, State::Looking(_))
                    && social.partner_id == n.peer
                    && social.look_at_weight == STRENGTH);
            let safe = available
                && life
                    .table_meal(id)
                    .is_some_and(|cue| safe_pause(cue, life.citizens[i].y));
            let eye = crate::cafe_life::partner_eye(
                &life.citizens[j],
                life.venues.get(n.visit.venue).unwrap().floor_y,
            );
            match n.phase {
                State::Ready(expiry) if time >= expiry => {
                    n.phase = State::Done;
                    record(o, id, n, time, "no_pause", Value::Null);
                    continue;
                }
                State::Ready(_) if safe => {
                    n.phase = State::Looking(time + NOTICE_S);
                    record(o, id, n, time, "look", json!({"target":eye}));
                }
                State::Looking(until) if !safe || time >= until => {
                    release(&mut life.citizens[i], n.peer);
                    n.phase = State::Done;
                    record(o, id, n, time, "release", json!({"interrupted":time<until}));
                    continue;
                }
                State::Looking(_) => (),
                _ => continue,
            }
            let s = &mut life.citizens[i].last_social;
            s.partner_id = n.peer;
            s.look_at_world = eye;
            s.look_at_weight = STRENGTH;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_neighbor_never_extends_the_deadline_or_becomes_a_preference() {
        let mut n = Waiting {
            since: Instant::now(),
            retry: 11.,
            attempts: 1,
            labels: &["eat", "glance"],
            prompt: "".into(),
        };
        assert!(!n.expired(10., 11.));
        assert_eq!(n.remaining(n.since + Duration::from_secs(5)), WALL - Duration::from_secs(5));
        assert_eq!(n.remaining(n.since + WALL), Duration::ZERO);
        assert_eq!(n.remaining(n.since + WALL + Duration::from_millis(1)), Duration::ZERO);
        for t in 11..100 {
            n.retry = t as f64 + 1.;
            n.attempts += 1;
        }
        assert!(n.expired(10., 10. + 0.5 * WAIT_S));
        assert!(n.expired(10., 9.));
        assert!(n.expired(10., f64::NAN));
        n.since = Instant::now() - WALL;
        assert!(n.expired(10., 11.));
    }

    #[test]
    fn notice_waits_for_a_stable_hold_away_from_the_mouth() {
        let (mut life, _, id) = super::super::tests::seated(800);
        let mut cue = life.table_meal(id).unwrap();
        let safe_pause = |c| safe_pause(c, 0.);
        assert!(!safe_pause(cue));
        cue.done = false;
        cue.held = true;
        cue.chewing = true;
        cue.mouthfuls = 1;
        cue.hand = Some(crate::interaction::meal::Reach {
            point: [0., 0.79, 0.],
            normal: [0., 1., 0.],
            left: false,
            weight: 1.,
            action: "Grip",
            object: cue.object,
            bite: 0.,
            mass_kg: 0.18,
            radius_m: 0.04,
        });
        assert!(safe_pause(cue));
        cue.hand.as_mut().unwrap().bite = 0.02;
        assert!(!safe_pause(cue));
        cue.hand.as_mut().unwrap().bite = 0.;
        cue.hand.as_mut().unwrap().point[1] = 1.14;
        assert!(!safe_pause(cue));
        cue.hand.as_mut().unwrap().point[1] = 0.79;
        cue.chewing = false;
        assert!(!safe_pause(cue));
        cue.chewing = true;
        cue.hand.as_mut().unwrap().action = "Release";
        assert!(!safe_pause(cue));
        let person = &mut life.citizens[0];
        person.last_social.partner_id = 71;
        person.last_social.look_at_weight = STRENGTH;
        release(person, 72);
        assert_eq!(person.last_social.partner_id, 71);
        release(person, 71);
        assert_eq!(person.last_social.partner_id, ID_NONE);
    }
}
