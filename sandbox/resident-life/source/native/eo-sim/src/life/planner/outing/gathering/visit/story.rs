//! A private lunch decision can become a piece of local knowledge. Only
//! completed speech can turn it into something the other resident heard.
use super::*;
use std::sync::mpsc::TryRecvError;
mod reaction;
mod switch;
#[cfg(test)]
mod tests;

const WALL: Duration = Duration::from_secs(6);
type Seat = (VenueId, PlaceId, SlotId);

#[derive(Clone, Copy, Debug, PartialEq)]
enum News {
    Closed { direction: &'static str, alternative: bool },
    Full { fallback: PlaceId },
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Account {
    side: usize,
    ids: [u32; 2],
    seats: [Seat; 2],
    place: PlaceId,
    news: News,
    day: Day,
}

impl Account {
    fn present(self, life: &LifeSim, members: [&Citizen; 2]) -> bool {
        let pair = [members[self.side], members[1 - self.side]];
        pair.map(|p| p.id) == self.ids
            && pair.map(|p| talk::seat(life, p)) == self.seats.map(Some)
    }

    fn get(
        life: &LifeSim,
        o: &Outings,
        members: [&Citizen; 2],
        day: Day,
        side: usize,
    ) -> Option<Self> {
        let pair = [members[side], members[1 - side]];
        let closed = o
            .closed_lunch
            .records
            .iter()
            .rev()
            .find_map(|v| v.tellable(life, pair[0], pair[1], day));
        let (place, news) = if let Some((place, direction, alternative)) = closed {
            (place, News::Closed { direction, alternative })
        } else {
            switch::observed(life, o, pair, day)?
        };
        let seats = [talk::seat(life, pair[0])?, talk::seat(life, pair[1])?];
        if seats[0].0 != seats[1].0 || seats[0].1 != seats[1].1 || seats[0].2 == seats[1].2 {
            return None;
        }
        Some(Self {
            side,
            ids: pair.map(|a| a.id),
            seats,
            place,
            news,
            day,
        })
    }

    fn words(&self, person: &Citizen) -> String {
        let News::Closed { direction, alternative } = self.news else {
            return format!(
                "You and a coworker are talking after work. No seats were left at your planned lunch spot when you left work. You finished lunch somewhere else. Your sociability is {:.0}%. Tell them about the change (share) or keep it private (keep)? Choose for yourself.",
                person.personality.sociability * 100.
            );
        };
        let later = if alternative {
            "You went to another place before returning to work."
        } else {
            "You got back to work."
        };
        format!(
            "You and a coworker have been talking after work. On your lunch walk today you found the first restaurant on the {} outside work closed. {later} You don't know whether it will open tomorrow. Your sociability is {:.0}%. Bring this up with your coworker (share) or leave it private (keep)? Choose for yourself.",
            direction,
            person.personality.sociability * 100.
        )
    }
}

struct Request {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    account: Account,
    start: Instant,
    time: f64,
    labels: [&'static str; 2],
}

impl Request {
    fn resolve(&mut self, time: f64) -> Option<(&'static str, Option<&'static str>)> {
        if self.start.elapsed() >= WALL || !(0. ..=8.).contains(&(time - self.time)) {
            return Some(("expired", None));
        }
        let response = self
            .reply
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv();
        Some(match response {
            Err(TryRecvError::Empty) => return None,
            Ok(ChoiceResult::Selected(i)) if i < 2 => ("selected", Some(self.labels[i])),
            Ok(ChoiceResult::Abstained) => ("abstained", None),
            Ok(ChoiceResult::Late) => ("late", None),
            _ => ("unavailable", None),
        })
    }
}

#[derive(Default)]
pub(super) struct Stories {
    ask: Option<Request>,
    ready: Option<Account>,
    playing: Option<Account>,
    reaction: Option<reaction::Ballot>,
    // The listener may speak in turn. A choice is not yet a delivered meal report.
    reciprocal: Option<(Account, u64, PlaceId)>,
    // This is a pending question, not evidence of a completed reply.
    // The director must still certify the listener's actual playback.
    followup: Option<(Account, u64)>,
    question_ended: Option<f64>,
    // A successful admission still needs a completed, directed answer.
    answer_playing: Option<(Account, u64, u64)>,
    attempted: [bool; 2],
    next: f64,
}

impl Stories {
    /// A provisional "ask" ballot is never enough. Only the completed
    /// second utterance in the live pair can open a short reply window.
    pub(super) fn finish_exchange(&mut self, life: &LifeSim, start: f64, time: f64, complete: bool) {
        self.question_ended = None;
        let Some((a, source)) = self.followup else { return };
        if complete && life.dialogue.heard_lunch_question(
            a.ids[0], a.ids[1], start, a.place, source,
        ).is_some() {
            self.question_ended = Some(time);
        } else {
            self.followup = None;
        }
    }

    pub(super) fn answering(&mut self, time: f64, remaining: f64) -> Option<usize> {
        let (a, _) = self.followup?;
        let ended = self.question_ended?;
        if !(0. ..=8.).contains(&(time - ended)) || remaining <= 60. {
            self.followup = None;
            self.question_ended = None;
            return None;
        }
        Some(a.side)
    }

    pub(super) fn pending(&self) -> bool {
        self.ask.is_some() || self.reaction.is_some()
    }

    pub(super) fn cancel(&mut self, o: &mut Outings, time: f64, reason: &'static str) {
        self.reaction = None;
        self.followup = None;
        self.question_ended = None;
        let account = self.ask.take().map(|q| q.account).or(self.ready.take());
        if let Some(v) = account {
            o.log(
                json!({"event":"lunch_story_cancelled","time":time,"citizen":v.ids[0],
                "guest":v.ids[1],"place":v.place,"reason":reason}),
            );
        }
    }

    /// A cancellation or private decision cannot be heard. The same applies
    /// to an utterance which has started but has not yet finished playing.
    pub(super) fn listen(
        &mut self,
        life: &mut LifeSim,
        o: &mut Outings,
        indices: [usize; 2],
        start: f64,
        time: f64,
    ) {
        if let Some((a, source, question)) = self.answer_playing
            && let Some(answer) = life.dialogue.heard_lunch_followup(
                a.ids[0], a.ids[1], start, a.place, source, question,
            )
        {
            self.answer_playing = None;
            if a.present(life, indices.map(|i| &life.citizens[i])) {
                o.log(json!({"event":"lunch_followup_heard","time":time,"day":a.day,
                    "citizen":a.ids[0],"guest":a.ids[1],"source":source,"question":question,
                    "id":answer,"wording":"native"}));
            }
        }
        if let Some((a, source, other)) = self.reciprocal
            && let Some(answer) = life.dialogue.heard_lunch_across(
                a.ids[0], a.ids[1], start, a.place, source, other,
            )
        {
            self.reciprocal = None;
            let members = indices.map(|i| &life.citizens[i]);
            if a.present(life, members)
                && o.closed_lunch.records.iter_mut().rev().any(|r| r.record_answer(
                    life, &o.meals, members[a.side], members[1 - a.side], a.day, a.place,
                    source, other, answer,
                ))
            {
                o.log(json!({"event":"lunch_reply_heard","citizen":a.ids[1],"guest":a.ids[0],
                    "day":a.day,"time":time,"place":other,"source":source,"id":answer}));
            }
        }
        let Some(a) = self.playing else { return };
        if let News::Full { fallback } = a.news {
            let Some(id) = life.dialogue.heard_lunch_switch(
                a.ids[0], a.ids[1], start, a.place, fallback,
            ) else { return };
            self.playing = None;
            let members = indices.map(|i| &life.citizens[i]);
            if a.present(life, members) {
                o.log(json!({"event":"lunch_switch_heard","citizen":a.ids[0],"guest":a.ids[1],
                    "day":a.day,"time":time,"place":a.place,"fallback":fallback,"id":id,
                    "reason":"no_free_seat","wording":"native"}));
            }
            return;
        }
        let News::Closed { direction, .. } = a.news else { return };
        let Some(id) = life
            .dialogue
            .heard_lunch_account(a.ids[0], a.ids[1], start, a.place)
        else {
            return;
        };
        self.playing = None;
        let members = indices.map(|i| &life.citizens[i]);
        if !a.present(life, members) {
            self.reaction = None;
            return;
        }
        if o.closed_lunch
            .records
            .iter_mut()
            .rev()
            .any(|r| r.heard(life, members[a.side], members[1 - a.side], a.day, id))
        {
            o.log(
                json!({"event":"lunch_story_heard","citizen":a.ids[0],"guest":a.ids[1],
                "day":a.day,"time":time,"place":a.place,"id":id,"side":direction}),
            );
            if let Some(ballot) = self.reaction.take() {
                let other = ballot.meal;
                let (status, choice) = ballot.take(time);
                let applied = match (choice, other) {
                    (Some("share"), Some(place)) => {
                        let valid = o.closed_lunch.records.iter().rev().any(|r| {
                            r.opposite_meal(life, &o.meals, members[a.side], members[1 - a.side],
                                a.day, a.place).is_some_and(|m| m.0 == place)
                                && r.heard_destination(life, members[a.side], members[1 - a.side],
                                    a.day, a.place, id).is_some()
                        });
                        let accepted = valid && life.dialogue.allow_lunch_across(
                            a.ids[0], a.ids[1], start, a.place, id, place,
                        );
                        if accepted {
                            self.reciprocal = Some((a, id, place));
                        }
                        accepted
                    }
                    (Some(label), _) => life.dialogue.allow_lunch_reaction(
                        a.ids[0], a.ids[1], start, a.place, id, label,
                    ),
                    _ => false,
                };
                if applied && choice == Some("ask") {
                    self.question_ended = None;
                    self.followup = Some((a, id));
                }
                o.log(json!({"event":"lunch_reaction_decision","day":a.day,"time":time,
                    "citizen":a.ids[1],"guest":a.ids[0],"source":id,"choice":choice,
                    "status":status,"applied":applied,"wording":"native"}));
            }
        } else {
            self.reaction = None;
        }
    }

    /// Returns true only while a possible disclosure occupies the writing
    /// opportunity. It does not reserve a speech turn or choose its speaker.
    pub(super) fn prepare(&mut self, o: &mut Outings, x: draft::Opportunity<'_>) -> bool {
        let draft::Opportunity {
            life,
            worker,
            members,
            cadence,
            today,
            remaining,
            time,
        } = x;
        if !o.accepting
            || !o.history
            || remaining <= 60.
        {
            if self.ask.is_some() || self.ready.is_some() || self.followup.is_some() {
                self.cancel(o, time, "window_closed");
            }
            return false;
        }
        if let Some((a, _)) = self.followup {
            // During playback the ballot is provisional. The cadence
            // report, not the listener's selection, starts the answer clock.
            if self.question_ended.is_none() {
                return false;
            }
            if a.day == today && a.present(life, members) && self.answering(time, remaining).is_some() {
                return true;
            }
            self.followup = None;
            self.question_ended = None;
        }
        if !cadence.writing_window(remaining) {
            if self.ask.is_some() || self.ready.is_some() {
                self.cancel(o, time, "window_closed");
            }
            return false;
        }
        if self.ask.is_none() && self.ready.is_none() {
            if self.attempted == [true, true] || time < self.next {
                return false;
            }
            self.next = time + 0.25;
        }
        let side = cadence.possible_opener(life, members, time);
        if let Some(a) = self.ask.as_ref().map(|q| q.account).or(self.ready) {
            if side != Some(a.side) || !a.present(life, members)
            {
                self.cancel(o, time, "opportunity_changed");
                return false;
            }
            let Some(q) = self.ask.as_mut() else {
                return true;
            };
            let Some((status, choice)) = q.resolve(time) else {
                return true;
            };
            o.log(
                json!({"event":"lunch_story_answer","day":today,"time":time,"citizen":a.ids[0],
                "guest":a.ids[1],"place":a.place,"status":status,"choice":choice,
                "elapsed_ms":q.start.elapsed().as_millis() as u64}),
            );
            self.ask = None;
            self.ready = (choice == Some("share")).then_some(a);
            return self.ready.is_some();
        }
        let Some(side) = side else { return false };
        if self.attempted[side] {
            return false;
        }
        self.attempted[side] = true;
        let Some(account) = Account::get(life, o, members, today, side) else {
            return false;
        };
        let words = account.words(members[side]);
        let labels = if (today as u32 ^ account.ids[0] ^ account.ids[1]) & 1 == 0 {
            ["share", "keep"]
        } else {
            ["keep", "share"]
        };
        let payload = MindPromptPayload {
            citizen_id: account.ids[0],
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "lunch_story".into(),
            system_prompt: String::new(),
            user_prompt: words.clone(),
            choices: None,
        };
        let owner = Arc::new(());
        let job = worker.submit_choice(payload, &labels, WALL, Arc::downgrade(&owner));
        o.log(
            json!({"event":"lunch_story_offer","day":today,"time":time,"citizen":account.ids[0],
            "guest":account.ids[1],"place":account.place,"options":labels,"queued":job.is_some(),
            "prompt":words}),
        );
        let Some(reply) = job else { return false };
        self.ask = Some(Request {
            _owner: owner,
            reply: Mutex::new(reply),
            account,
            start: Instant::now(),
            time,
            labels,
        });
        true
    }

    pub(super) fn admit(
        &mut self,
        life: &mut LifeSim,
        o: &mut Outings,
        worker: &WorldMindWorker,
        indices: [usize; 2],
        day: Day,
        side: usize,
        start: f64,
        time: f64,
    ) {
        if let Some((a, source)) = self.followup.take() {
            let ended = self.question_ended.take();
            let members = indices.map(|i| &life.citizens[i]);
            if !o.accepting || !o.history || day != a.day || side != a.side
                || !ended.is_some_and(|end| (0. ..=8.).contains(&(time - end)))
                || !a.present(life, members)
            {
                return;
            }
            let Some(question) = life.dialogue.heard_lunch_question(
                a.ids[0], a.ids[1], start, a.place, source,
            ) else { return };
            let Some(destination) = o.closed_lunch.records.iter().find_map(|r| {
                r.heard_destination(life, members[a.side], members[1 - a.side], day, a.place, source)
            }) else { return };
            let meal = destination.and_then(|place| o.meals.iter().find(|m| {
                m.cid == a.ids[0] && m.day == day && m.place == place
                    && life.places.get(place).is_some_and(|p| p.building_id == m.building)
            }));
            let accepted = if meal.is_some_and(|m| m.completed) {
                life.dialogue.allow_finished_lunch_followup(a.ids[0], a.ids[1], start, a.place, source)
            } else {
                life.dialogue.allow_lunch_followup(a.ids[0], a.ids[1], start, a.place, source, meal.is_some())
            };
            if accepted {
                self.answer_playing = Some((a, source, question));
            }
            o.log(json!({"event":"lunch_followup_admission","time":time,"day":day,
                "citizen":a.ids[0],"guest":a.ids[1],"source":source,"question":question,
                "accepted":accepted,"wording":"native"}));
            return;
        }
        let Some(a) = self.ready.take() else { return };
        let same = a.side == side
            && Account::get(life, o, indices.map(|i| &life.citizens[i]), day, side) == Some(a);
        let ok = same && match a.news {
            News::Closed { direction, alternative } => life.dialogue.allow_lunch_account(
                a.ids[0], a.ids[1], start, a.place, direction, alternative,
            ),
            News::Full { fallback } => life.dialogue.allow_lunch_switch(
                a.ids[0], a.ids[1], start, a.place, fallback,
            ),
        };
        if ok {
            self.playing = Some(a);
        }
        if ok && matches!(a.news, News::Closed { .. }) {
            let members = indices.map(|i| &life.citizens[i]);
            let other = o.closed_lunch.records.iter().rev().find_map(|r| r.opposite_meal(
                life, &o.meals, members[side], members[1 - side], a.day, a.place,
            ));
            self.reaction = reaction::Ballot::submit(
                worker, o, a, members[1 - side], time, other,
            );
        }
        o.log(
            json!({"event":"lunch_story_admission","time":time,"day":day,
            "citizen":a.ids[0],"guest":a.ids[1],"place":a.place,"accepted":ok,
            "wording":"native"}),
        );
    }

    pub(super) fn close(&mut self) {
        self.playing = None;
        self.reaction = None;
        self.reciprocal = None;
        self.answer_playing = None;
    }
}
