//! The social plan is an interruption with a physical homeward leg. No
//! change to a shift, participant, daily commute, wallet or schedule.
use super::*;
use crate::behavior::{MemoryEntry, MemoryKind};
use crate::output::ID_NONE;
use crate::social::{RelationKind, RelationshipEdge};
use cadence::{Cadence, Report};
use discovery::Window;
mod closing;
mod story;
mod conversation;
pub(super) mod reservation;
pub(in crate::life::planner::outing) use reservation::Reservation;

const WAIT: u32 = 120;
const GAZE: f32 = 0.72;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Ready,
    Going,
    Seated,
    Returning,
    Home,
    Missed,
}

struct Traveler {
    cid: CitizenId,
    walker: u32,
    index: usize,
    home: PlaceId,
    work: PlaceId,
    leave: u32,
    stage: Stage,
    seat: Option<SlotId>,
}
impl Traveler {
    fn current<'a>(&self, life: &'a LifeSim) -> Option<&'a Citizen> {
        life.citizens.get(self.index).filter(|c| {
            c.id == self.cid
                && c.walker_id == self.walker
                && c.home_place == self.home
                && c.work_place == self.work
                && c.materialized
        })
    }
    fn active(&self) -> bool {
        matches!(self.stage, Stage::Going | Stage::Returning | Stage::Seated)
    }
    fn mark(
        &mut self,
        life: &LifeSim,
        o: &mut Outings,
        time: f64,
        stage: Stage,
        place: PlaceId,
        reason: &'static str,
    ) {
        self.stage = stage;
        let c = self.current(life);
        o.log(
            json!({"event":"social_trip","citizen":self.cid,"time":time,"walker":self.walker,
            "reason":reason,"stage":format!("{stage:?}"),"place":place,"slot":self.seat,
            "position":c.map(|p|p.pos),"block":c.map(|p|p.active_block)}),
        );
    }
    fn send(&self, life: &mut LifeSim, net: &Network, dest: PlaceId) -> bool {
        let Some(p) = life.places.get(dest) else {
            return false;
        };
        let (kind, door) = (p.kind, p.door.pos);
        let leaving_portal = self.current(life).is_some_and(|c|
            matches!(c.leg,CitizenLeg::InsidePortal{place_id,macro_dest:None,..} if place_id==self.home));
        life.begin_trip_to(net, self.index, dest, kind, door);
        if leaving_portal && self.current(life).is_some_and(|c|
            matches!(c.leg,CitizenLeg::InsidePortal{place_id,macro_dest:None,..} if place_id==self.home))
        {
            // The social calendar owns the retry. A stale deferred exit
            // must not reappear after the invitation lapses or is cancelled.
            if life.pending_exit(self.cid).is_some_and(|(place,_)|place==dest) {
                life.pending_exits.remove(&self.cid);
            }
            return false;
        }
        true
    }
}

pub(super) struct Meeting {
    restored: bool,
    day: Day,
    host: u32,
    dest: PlaceId,
    building: String,
    window: Window,
    group: Vec<Traveler>,
    witnesses: Vec<Pair>,
    end: bool,
    extra_s: u32,
    goodbye: Option<closing::Goodbye>,
}

struct Pair {
    a: usize,
    b: usize,
    shared: f64,
    turns: [u16; 2],
    delivered: [u32; 2],
    completed: u16,
    cuts: u16,
    interrupted: bool,
    current: bool,
    cursor: u64,
    remembered: bool,
    cadence: Cadence,
    draft: draft::Draft,
    stories: story::Stories,
    meal_question: conversation::Conversation,
    lunch_chat: Option<memory::LunchChat>,
    topics: memory::topics::Topics,
    follow_up: Option<memory::Interest>,
    spoken: [u64; 2],
}
impl Pair {
    fn new(a: usize, b: usize, cadence: Cadence) -> Self {
        Self {
            a,
            b,
            shared: 0.,
            turns: [0, 0],
            delivered: [0, 0],
            completed: 0,
            cuts: 0,
            interrupted: false,
            current: false,
            cursor: 0,
            remembered: false,
            cadence,
            draft: draft::Draft::default(),
            stories: story::Stories::default(),
            meal_question: conversation::Conversation::default(),
            lunch_chat: None,
            topics: Default::default(), follow_up: None,
            spoken: [0; 2],
        }
    }

    fn record(&mut self, report: Report, witnessed_interrupt: bool) {
        // A durable Talked record requires both sides of the same exchange.
        // Preserve a single orphaned opener until there is a full conversation.
        // The event stream carries all delivered turns, including cut replies.
        if report.cut {
            self.cuts = self.cuts.saturating_add(1);
            self.interrupted |= witnessed_interrupt && report.lines[report.first] != 0;
            if self.turns == [0, 0] && report.lines[report.first] != 0 {
                self.turns[report.first] = 1;
            }
        } else {
            self.completed = self.completed.saturating_add(1);
            // The existing snapshot validator allows up to 500 lines per side.
            self.turns = [self.completed.min(500); 2];
        }
    }
}

fn home_now(life: &LifeSim, c: &Citizen) -> bool {
    discovery::settled(life, c)
        && matches!(c.schedule.get(c.active_block), Some(block) if block.place_id==c.home_place && !block.is_cashier_shift && !block.is_dog_walk)
}

pub(super) fn gaze(life: &mut LifeSim, i: usize, j: usize, started: f64) {
    let peer = &life.citizens[j];
    let id = peer.id;
    let owner = life.citizens[i].id;
    let talking = life.dialogue.exchange_partner(owner) == Some(id);
    let at = crate::cafe_life::partner_eye(peer, peer.y);
    let a = &mut life.citizens[i].last_social;
    // Brief mutual acknowledgement followed by intermittent attention.
    // Preserve the social director's own turn and reaction weights.
    let looking =
        started < 2.8 || talking || (started + 0.49 * f64::from(id % 7)).rem_euclid(11.4) < 2.6;
    let passive = a.state == SocialState::None
        && a.partner_id == ID_NONE
        && life
            .behavior
            .passive_lounge_look(owner, life.last_time, a.look_at_world);
    if looking
        && (a.partner_id == ID_NONE && (a.look_at_weight <= 0. || passive)
            || (a.partner_id == id && a.look_at_weight == GAZE))
    {
        a.partner_id = id;
        a.look_at_world = at;
        a.look_at_weight = GAZE;
    } else if !looking && (passive || a.partner_id == id && a.look_at_weight == GAZE) {
        a.partner_id = ID_NONE;
        a.look_at_weight = 0.;
        a.look_at_world = [f64::NAN; 3];
    }
}
impl Meeting {
    pub(super) fn new(
        life: &LifeSim,
        roster: &[Resident],
        op: &Opportunity,
        dest: PlaceId,
        day: Day,
        window: Window,
        people: &[u32],
    ) -> Option<Self> {
        if !(2..=3).contains(&people.len())
            || people.first() != Some(&op.host)
            || !op.windows.contains(&window)
        {
            return None;
        }
        let p = life.places.get(dest)?;
        let v = life.venues.get(life.venues.by_building(&p.building_id)?)?;
        if v.slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .count()
            < people.len()
        {
            return None;
        }
        let mut group = Vec::new();
        for (k, &cid) in people.iter().enumerate() {
            if people[..k].contains(&cid) {
                return None;
            }
            let r = roster.iter().find(|r| r.cid == cid)?;
            let i = op.members.iter().position(|x| *x == cid)?;
            group.push(Traveler {
                cid,
                walker: r.walker,
                index: r.index,
                home: r.home,
                work: r.workplace,
                leave: window.start.checked_sub(*op.departures.get(i)?)?,
                stage: Stage::Ready,
                seat: None,
            });
        }
        let mut witnesses = Vec::new();
        for i in 0..people.len() {
            for j in i + 1..people.len() {
                witnesses.push(Pair::new(
                    i,
                    j,
                    Cadence::new(life.seed, day, [people[i], people[j]]),
                ));
            }
        }
        Some(Self {
            restored: false,
            day,
            host: op.host,
            dest,
            building: p.building_id.clone(),
            window,
            group,
            witnesses,
            end: false,
            extra_s: 0,
            goodbye: None,
        })
    }
    pub(super) fn demand(&self) -> Option<capacity::Demand> {
        if self.end {
            return None;
        }
        let seats = self.group.iter()
            .filter(|m| matches!(m.stage, Stage::Ready | Stage::Going | Stage::Seated))
            .count();
        (seats > 0).then_some(capacity::Demand {
            destination: self.dest, window: self.window, seats,
        })
    }
    pub(super) fn traveling(&self, id: CitizenId) -> bool {
        self.group.iter().any(|a| a.cid == id && a.active())
    }
    pub(super) fn ready_departure(&self, cid: u32) -> Option<u32> {
        self.group.iter().find(|a| a.cid == cid && a.stage == Stage::Ready).map(|a| a.leave)
    }
    fn step_trip(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        o: &mut Outings,
        h: f64,
        time: f64,
        now: u32,
    ) {
        for member in &mut self.group {
            if matches!(member.stage, Stage::Home | Stage::Missed) {
                continue;
            }
            let Some(c) = member.current(life) else {
                member.mark(
                    life,
                    o,
                    time,
                    Stage::Missed,
                    self.dest,
                    "identity_or_presence_lost",
                );
                continue;
            };
            match member.stage {
                Stage::Ready => {
                    if self.restored && now > member.leave {
                        member.mark(life, o, time, Stage::Missed, self.dest, "restored_departure_missed");
                        continue;
                    }
                    if self.end || now > self.window.start + WAIT {
                        member.mark(life, o, time, Stage::Missed, self.dest, "unavailable");
                        continue;
                    }
                    if now < member.leave
                        || !home_now(life, c)
                        || life.resident_interrupted(c.id)
                        || life.household_asleep(c, h)
                    {
                        continue;
                    }
                    if !usable(life, net, self.dest)
                        || !life.places.get(self.dest).is_some_and(|p| p.is_open(h))
                    {
                        member.mark(life, o, time, Stage::Missed, self.dest, "closed_or_blocked");
                        continue;
                    }
                    if matches!(c.leg,CitizenLeg::InsidePortal{..})
                        && (life.exact_resident_lounge(self.dest).is_none()
                            || discovery::walk(life,net,c,self.dest)
                                .is_none_or(|lead| lead > self.window.start.saturating_sub(member.leave)))
                    {
                        member.mark(life,o,time,Stage::Missed,self.dest,"home_route_changed");
                        continue;
                    }
                    if self.restored && !member.restored_departure_valid(
                        life, net, self.dest, &self.building, self.window, now,
                    ) {
                        member.mark(life, o, time, Stage::Missed, self.dest, "restored_route_changed");
                        continue;
                    }
                    if member.send(life, net, self.dest) {
                        member.mark(
                            life,
                            o,
                            time,
                            Stage::Going,
                            self.dest,
                            "accepted_invitation",
                        );
                    }
                }
                Stage::Going | Stage::Seated => {
                    if life.resident_interrupted(c.id) {
                        continue;
                    }
                    // House lights or a schedule change can still end a visit immediately.
                    let own_turn = self.goodbye.is_none_or(|g| g.due(member.cid, time))
                        || now >= self.window.end
                        || !life.places.get(self.dest).is_some_and(|p| p.is_open(h));
                    if self.end && own_turn && member.send(life, net, member.home) {
                        member.mark(life, o, time, Stage::Returning, member.home, "go_home");
                        continue;
                    }
                    let Some(c) = member.current(life) else {
                        continue;
                    };
                    if let Some((_, p, s)) = talk::seat(life, c)
                        && p == self.dest
                    {
                        if member.stage != Stage::Seated {
                            member.seat = Some(s);
                            member.mark(life, o, time, Stage::Seated, self.dest, "claimed_chair");
                        }
                    } else if member.stage == Stage::Seated {
                        member.seat = None;
                        member.mark(life, o, time, Stage::Going, self.dest, "left_chair");
                    }
                }
                Stage::Returning => {
                    if discovery::settled(life, c) {
                        member.mark(life, o, time, Stage::Home, member.home, "confirmed_return")
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn suspend_drafts(&mut self, o: &mut Outings, time: f64) {
        for p in &mut self.witnesses {
            p.draft.cancel(o, time, "inference_paused");
            p.stories.cancel(o, time, "inference_paused");
            p.meal_question.cancel(o,time,"inference_paused");
            p.draft.rearm();
        }
    }
    pub(super) fn draft_pending(&self) -> bool {
        self.witnesses.iter().any(|p| p.draft.pending() || p.stories.pending() || p.meal_question.pending())
    }

    fn attend(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        o: &mut Outings,
        worker: &WorldMindWorker,
        time: f64,
        dt: f64,
        remaining: f64,
        others: impl Iterator<Item = capacity::Demand> + Clone,
    ) {
        let mut proposed = false;
        let start = (time + remaining).round() - f64::from(self.window.end - self.window.start);
        for pair in &mut self.witnesses {
            let a = &self.group[pair.a];
            let b = &self.group[pair.b];
            let ids = [a.cid, b.cid];
            let mut interrupted = None;
            // A final line or interruption can arrive in the same step a
            // resident leaves. Read only the owned exchange before deciding
            // whether this pair is still available for another invitation.
            if pair.cadence.active() {
                let cursor = pair.cursor;
                for line in life
                    .dialogue
                    .recent_events()
                    .filter(|e| e.utterance_id >= cursor)
                {
                    pair.cursor = line.utterance_id.saturating_add(1);
                    if line.lookahead_prebuffer
                        || !line.exchange
                        || line.started_at_s > time + 0.001
                    {
                        continue;
                    }
                    let side = match (line.speaker_id, line.listener_id) {
                        (x, Some(y)) if x == a.cid && y == b.cid => 0,
                        (x, Some(y)) if x == b.cid && y == a.cid => 1,
                        _ => continue,
                    };
                    if line.interrupt_speaker {
                        interrupted = Some(side);
                        pair.cadence.pause();
                        break;
                    }
                    if line.text.trim().is_empty() || !pair.cadence.line(side) {
                        continue;
                    }
                    pair.delivered[side] = pair.delivered[side].saturating_add(1);
                    pair.spoken[side] = line.utterance_id;
                    o.log(json!({"event":"social_line","time":time,"citizen":line.speaker_id,
                        "guest":line.listener_id,"id":line.utterance_id,"model":line.pre_authored_by_llm,
                        "recovery_of":life.dialogue.recovery_source(line),"text":line.text}));
                }
            }
            let valid = !self.end
                && a.stage == Stage::Seated
                && b.stage == Stage::Seated
                && a.seat != b.seat
                && a.current(life)
                    .zip(b.current(life))
                    .is_some_and(|(ca, cb)| {
                        talk::seat(life, ca).is_some_and(|(_, p, _)| p == self.dest)
                            && talk::seat(life, cb).is_some_and(|(_, p, _)| p == self.dest)
                            && distance(ca.pos, cb.pos) < 3.
                            && !net.occluded_2d(ca.pos, cb.pos)
                    });
            if !valid {
                if pair.cadence.active() && life.dialogue.exchange_partner(a.cid) == Some(b.cid) {
                    life.dialogue.interrupt_exchange(a.cid, time);
                }
                pair.cadence.pause();
                pair.current = false;
                pair.draft.cancel(o, time, "left_or_interrupted");
                pair.stories.cancel(o, time, "left_or_interrupted");
                pair.meal_question.cancel(o,time,"left_or_interrupted");
                pair.stories.close();
            } else {
                o.gathering.audience.push((a.cid, b.cid));
                if !pair.current {
                    pair.current = true;
                    o.log(json!({"event":"social_shared","citizen":a.cid,"guest":b.cid,"place":self.dest,"time":time,
                        "seats":[a.seat,b.seat],"distance":distance(life.citizens[a.index].pos,life.citizens[b.index].pos)}))
                }
                pair.shared += dt.min(1.);
                gaze(life, a.index, b.index, pair.shared);
                gaze(life, b.index, a.index, pair.shared);
                // A trio shares one proposal budget per frame. Idle pairs
                // retain their readiness, and the director owns busy checks.
                let indices = [a.index, b.index];
                pair.stories.listen(life, o, indices, start, time);
                if o.accepting && o.gathering.drafts && interrupted.is_none() {
                    let opportunity = || draft::Opportunity {
                        life: &*life,
                        worker,
                        members: indices.map(|i| &life.citizens[i]),
                        cadence: &pair.cadence,
                        today: self.day,
                        remaining,
                        time,
                    };
                    // A possible personal update uses the same quiet writing
                    // window as an ordinary greeting. It can't book a turn.
                    let lunch_update = pair.completed > 0
                        && pair.stories.prepare(o, opportunity());
                    if lunch_update {
                        pair.meal_question.cancel(o,time,"personal_update");
                    } else if pair.completed == 0 || !pair.meal_question.prepare(o,opportunity()) {
                        pair.draft.prepare(o, opportunity());
                    }
                } else {
                    pair.meal_question.cancel(o,time,"interrupted_or_paused");
                    pair.stories.cancel(o, time, "interrupted_or_paused");
                }
                let closing_pair = self.group.len() == 2
                    && pair.completed > 0
                    && remaining <= 52.
                    && indices
                        .iter()
                        .all(|&i| life.flexible_evening(&life.citizens[i]));
                if closing_pair {
                    pair.cadence.approaching_end();
                }
                pair.cadence.directed_answer(pair.stories.answering(time, remaining));
                if !proposed
                    && interrupted.is_none()
                    && let Some(side) = pair.cadence.step(
                        life,
                        indices.map(|i| &life.citizens[i]),
                        time,
                        dt,
                        remaining,
                    )
                {
                    proposed = true;
                    let draft =
                        pair.draft
                            .take(o, life, indices.map(|i| &life.citizens[i]), side, time);
                    let supplied = draft.is_some();
                    let (accepted, phrased) = talk::chat_with_draft(
                        life,
                        indices[side],
                        indices[1 - side],
                        time,
                        draft,
                        Some((start, remaining)),
                    );
                    if accepted && !phrased && !closing_pair {
                        if o.history && let Some(previous) = memory::topics::previous(
                            &o.socials, self.day, a.cid, b.cid,
                        ) {
                            life.dialogue.prefer_fresh_lounge_topic(a.cid, b.cid, start, previous);
                        }
                        if !pair.meal_question.admit(life,o,indices,self.day,side,start,time) {
                            pair.stories.admit(life, o, worker, indices, self.day, side, start, time);
                        }
                        if let Some(yesterday) = memory::topics::conversation_context::returning_comfort(
                            life, o, indices, self.day,
                        ) {
                            life.dialogue.recognize_returning_comfort(
                                ids[side], ids[1 - side], start, yesterday,
                            );
                        }
                    } else {
                        pair.meal_question.cancel(o,time,"other_turn");
                        pair.stories.cancel(o, time, "other_turn");
                    }
                    if supplied {
                        o.log(
                            json!({"event":"social_draft_checked","time":time,"citizen":ids[side],
                            "guest":ids[1-side],"admitted":accepted,"accepted":phrased}),
                        );
                    }
                    pair.cadence.admit(accepted);
                    if accepted {
                        pair.spoken = [0; 2];
                        if closing_pair
                            && self.extra_s == 0
                            && let Some(s) = closing::allowance(
                                life,
                                net,
                                [a, b],
                                self.dest,
                                self.window,
                                pair.shared,
                                remaining,
                                others.clone().chain(o.gathering.pending_seats()),
                            )
                            && life.dialogue.allow_meeting_extension(
                                ids[side],
                                ids[1 - side],
                                start,
                                f64::from(s),
                            )
                        {
                            o.log(json!({"event":"social_more_time_offered","time":time,
                                "citizen":ids[side],"guest":ids[1-side],"extra_s":s}));
                        }
                        pair.cursor = life.dialogue.transcript_cursor();
                        let reason = if pair.cuts > 0 && pair.completed == 0 {
                            "retry"
                        } else if pair.completed > 0 {
                            "after_pause"
                        } else {
                            "opening"
                        };
                        o.log(json!({"event":"social_dialogue_offered","time":time,
                            "citizen":ids[side],"guest":ids[1-side],"reason":reason}));
                    }
                }
            }
            if let Some(report) = pair.cadence.take_report() {
                pair.stories.finish_exchange(life, start, time, valid && !report.cut);
                pair.stories.close();
                pair.draft.rearm();
                pair.record(report, interrupted.is_some());
                if valid && !report.cut
                    && let Some(subject) = life.dialogue.completed_lounge_topic(
                        ids, start, pair.spoken,
                    )
                {
                    if subject=="lunch_chat" {
                        if pair.lunch_chat.is_none()
                            && let Some((asker,respondent,restaurant,disclosed)) =
                                life.dialogue.completed_lunch_chat(ids,start,pair.spoken)
                        {
                            let shared=disclosed.then_some(restaurant);
                            pair.lunch_chat=Some(memory::LunchChat{asker,respondent,shared});
                            pair.topics.add(subject);
                            o.log(json!({"event":"lunch_chat_heard","time":time,"day":self.day,
                                "citizen":asker,"guest":respondent,"place":shared,
                                "spoken":pair.spoken,"disclosed":disclosed,"wording":"native"}));
                        }
                    } else {
                        pair.topics.add(subject);
                    }
                    if subject=="again" && pair.follow_up.is_none()
                        && let Some((asked,replied,open))=life.dialogue.completed_return_interest(ids,start)
                    {
                        pair.follow_up=Some(memory::Interest{asked,replied,open});
                        o.log(json!({"event":"social_follow_up","time":time,"citizen":asked,
                            "guest":replied,"interested":open,"booked":false,
                            "wording":"native","completed":true}));
                    }
                }
                if valid && !report.cut && self.group.len() == 2 && remaining <= 60. {
                    if self.extra_s == 0
                        && let Some(seconds) =
                            life.dialogue.take_meeting_extension(a.cid, b.cid, start)
                    {
                        let applied = closing::allowance(
                            life,
                            net,
                            [a, b],
                            self.dest,
                            self.window,
                            pair.shared,
                            remaining,
                            others.clone().chain(o.gathering.pending_seats()),
                        )
                        .is_some_and(|grant| f64::from(grant) == seconds);
                        if applied {
                            self.extra_s = seconds as u32;
                            self.window.end += self.extra_s;
                        }
                        o.log(json!({"event":if applied {"social_more_time_agreed"}else{"social_more_time_withdrawn"},
                            "citizen":ids[report.first],"guest":ids[1-report.first],"time":time,
                            "extra_s":seconds,"depart_by":self.window.end}));
                    } else if let Some(order) = life.dialogue.meeting_farewell(a.cid, b.cid, start)
                        && let Some(g) = closing::goodbye(life, [a, b], order, time, remaining)
                    {
                        self.goodbye = Some(g);
                        self.end = true;
                        o.log(
                            json!({"event":"social_goodbye","time":time,"citizen":g.first,
                            "guest":g.other,"stands_at":g.leaves,"follows_at":g.follows}),
                        );
                    }
                }
                let side = interrupted.unwrap_or(report.first);
                let reason = if !report.cut {
                    "two_sides"
                } else if interrupted.is_some() {
                    "interrupted"
                } else if self.end {
                    "visit_ended"
                } else if !valid {
                    "contact_lost"
                } else {
                    "reply_lost"
                };
                o.log(json!({"event":if report.cut {"social_dialogue_cut"} else {"social_dialogue_complete"},
                    "time":time,"citizen":ids[side],"guest":ids[1-side],"initiator":ids[report.first],
                    "reason":reason,"lines":report.lines,"members":ids}));
            }
            if valid && !pair.remembered && pair.completed > 0 && pair.shared > 15. {
                pair.remembered = true;
                recall_chat(life, a.cid, b.cid, self.dest, time);
                o.log(
                    json!({"event":"social_memory","citizen":a.cid,"guest":b.cid,"place":self.dest,
                    "time":time,"lines":pair.turns,"shared_s":pair.shared}),
                );
            }
        }
    }
    fn finish(&self, o: &mut Outings, time: f64) {
        for pair in &self.witnesses {
            let (a, b) = (self.group[pair.a].cid, self.group[pair.b].cid);
            // If the host never reached both guests they still know each
            // other only when they actually met.
            if a != self.host && pair.shared == 0. {
                continue;
            }
            let result = if pair.completed > 0 {
                Experience::Talked
            } else if pair.shared >= 1. || pair.turns != [0, 0] {
                Experience::Together
            } else {
                Experience::Missed
            };
            let record = Record {
                host: a,
                guest: b,
                day: self.day,
                destination: self.dest,
                building: self.building.clone(),
                starts: self.window.start,
                result,
                together_s: pair.shared.floor() as u32,
                lines: pair.turns,
                interrupted: pair.interrupted,
                topics: pair.topics.clone(),
                follow_up: pair.follow_up,
                lunch_chat: pair.lunch_chat.clone(),
            };
            o.log(json!({"event":"social_result","citizen":a,"guest":b,"time":time,"record":record,
                "delivered":pair.delivered,"completed":pair.completed,"cuts":pair.cuts,
                "returned":[self.group[pair.a].stage==Stage::Home,self.group[pair.b].stage==Stage::Home]}));
            memory::add(&mut o.socials, record)
        }
    }

    pub(super) fn step(
        &mut self,
        life: &mut LifeSim,
        net: &Network,
        o: &mut Outings,
        worker: &WorldMindWorker,
        h: f64,
        time: f64,
        dt: f64,
        others: impl Iterator<Item = capacity::Demand> + Clone,
    ) -> bool {
        let now = (h.rem_euclid(24.) * 3600.).floor() as u32;
        if now
            < self
                .group
                .iter()
                .map(|m| m.leave)
                .min()
                .unwrap_or(self.window.start)
        {
            return false;
        }
        if !self.end
            && (now >= self.window.end
                || now > self.window.start + WAIT && self.witnesses.iter().all(|p| p.shared <= 0.)
                || !life.places.get(self.dest).is_some_and(|p| p.is_open(h)))
        {
            self.end = true;
        }
        self.step_trip(life, net, o, h, time, now);
        let remaining = f64::from(self.window.end) - h.rem_euclid(24.) * 3600.;
        self.attend(life, net, o, worker, time, dt, remaining, others);
        if self
            .group
            .iter()
            .all(|m| matches!(m.stage, Stage::Home | Stage::Missed))
        {
            self.finish(o, time);
            return true;
        }
        false
    }
}

fn recall_chat(life: &mut LifeSim, a: u32, b: u32, place: PlaceId, time: f64) {
    // A shared conversation can increase familiarity. It cannot approve
    // a future invitation, make strangers instant friends or erase a grievance.
    if !life.enable_behavior {
        return;
    }
    for (id, peer) in [(a, b), (b, a)] {
        life.inject_citizen_memory(
            id,
            MemoryEntry {
                time,
                actor_id: peer,
                kind: MemoryKind::FriendlyChat,
                place_id: place,
                salience: 0.5,
                confidence: 1.,
                valence: 0.25,
            },
        );
    }
    let mut edge = life
        .social
        .graph
        .get(a, b)
        .copied()
        .unwrap_or(RelationshipEdge {
            familiarity: 0.,
            affinity: 0.,
            grievance: 0.,
            kind: RelationKind::Stranger,
            last_interaction_s: f64::NEG_INFINITY,
        });
    edge.familiarity += 0.12 * (1. - edge.familiarity);
    edge.last_interaction_s = time;
    life.social.graph.set_edge(a, b, edge);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_cancellation_releases_only_the_abandoned_places() {
        let (mut life, _, _) = attendance_tests::accepted();
        let meeting = &mut life.planner.as_mut().unwrap().outings.as_mut().unwrap()
            .gathering.calendar[0];
        assert_eq!(meeting.demand().unwrap().seats, meeting.group.len());
        assert!(meeting.group.iter().all(|member| member.seat.is_none()));
        meeting.group[0].stage = Stage::Missed;
        assert_eq!(meeting.demand().unwrap().seats, meeting.group.len() - 1);
        meeting.end = true;
        assert!(meeting.demand().is_none());
    }


    #[test]
    fn witnessed_interruption_survives_another_completed_exchange() {
        let mut pair = Pair::new(0, 1, Cadence::new(5, 9, [8, 42]));
        let opener = Report {
            first: 1,
            lines: [0, 1],
            cut: true,
        };
        pair.record(opener, true);
        assert!(pair.interrupted);
        assert_eq!(pair.turns, [0, 1]);
        assert_eq!(pair.completed, 0);
        pair.record(
            Report {
                first: 0,
                lines: [1, 1],
                cut: false,
            },
            false,
        );
        assert!(pair.interrupted);
        assert_eq!(pair.turns, [1, 1]);
        assert_eq!((pair.cuts, pair.completed), (1, 1));

        let mut other = Pair::new(0, 1, Cadence::new(5, 9, [8, 42]));
        other.record(opener, false);
        assert!(!other.interrupted);
        other.record(
            Report {
                first: 0,
                lines: [0, 0],
                cut: true,
            },
            true,
        );
        assert!(!other.interrupted);
    }

    #[test]
    fn separate_cut_conversations_do_not_make_a_completed_one() {
        let mut pair = Pair::new(0, 1, Cadence::new(5, 9, [8, 42]));
        pair.record(
            Report {
                first: 0,
                lines: [1, 0],
                cut: true,
            },
            false,
        );
        pair.record(
            Report {
                first: 1,
                lines: [0, 1],
                cut: true,
            },
            false,
        );
        assert_eq!(pair.completed, 0);
        assert_eq!(pair.cuts, 2);
        assert_eq!(pair.turns, [1, 0]);
        let complete = Report {
            first: 1,
            lines: [1, 1],
            cut: false,
        };
        pair.record(complete, false);
        pair.record(complete, false);
        assert_eq!(pair.turns, [2, 2]);
        pair.record(
            Report {
                first: 1,
                lines: [1, 1],
                cut: true,
            },
            false,
        );
        assert_eq!(pair.turns, [2, 2]);
        assert_eq!(pair.cuts, 3);
        pair.completed = u16::MAX;
        pair.record(complete, false);
        assert_eq!(pair.turns, [500, 500]);
    }
}
