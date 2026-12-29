//! Individual ratings use one frozen survey. A partial set cannot change a trip.
use super::*;

const LEVELS: [&str; 4] = ["eager", "willing", "reluctant", "avoid"];
const BUDGET: Duration = Duration::from_secs(8);
type Outcome = Result<usize, &'static str>;

struct Call {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
}

/// Balance the first request independently of presentation order.
fn request_order(labels: [&str; 2], citizen: CitizenId, day: Day, block: usize) -> [usize; 2] {
    let home = usize::from(labels[1] == "home");
    let home_first = (u64::from(citizen) ^ day as u64 ^ block as u64) & 1 == 0;
    let first = if home_first { home } else { 1 - home };
    [first, 1 - first]
}

fn preference(ratings: [Option<usize>; 2]) -> (Outcome, &'static str) {
    let [Some(a), Some(b)] = ratings else {
        return (Err("incomplete"), "incomplete");
    };
    if a >= LEVELS.len() || b >= LEVELS.len() {
        return (Err("failed"), "invalid_rating");
    }
    if a == b {
        return (Err("no_preference"), "equal");
    }
    if a.min(b) >= 2 {
        return (Err("no_preference"), "low_interest");
    }
    (Ok(usize::from(b < a)), "clear_preference")
}

pub(super) struct Ballot {
    pub plan: Plan,
    receipt_day: Day,
    prompts: [String; 2],
    facts: Value,
    order: [usize; 2],
    identity: Option<(CitizenId, u32, u32)>,
    ratings: [Option<usize>; 2],
    submitted_at_ms: [Option<f64>; 2],
    rated_at_ms: [Option<f64>; 2],
    count: usize,
    call: Option<Call>,
    start: Instant,
    reason: Option<&'static str>,
}

impl Ballot {
    pub(super) fn new(plan: Plan, prompts: [String; 2], facts: Value, receipt_day: Day) -> Self {
        Self {
            plan,
            receipt_day,
            prompts,
            facts,
            order: [0, 1],
            identity: None,
            ratings: [None; 2],
            submitted_at_ms: [None; 2],
            rated_at_ms: [None; 2],
            count: 0,
            call: None,
            start: Instant::now(),
            reason: None,
        }
    }

    pub(super) fn receipt(&self) -> Value {
        let rated = &self.order[..self.count];
        json!({
            "method":"individual_ratings",
            "labels":self.plan.labels,
            "prompts":self.prompts,
            "facts":self.facts,
            "ratings":self.ratings.map(|r| r.map(|i| LEVELS[i])),
            "rated_actions":rated.iter().map(|&i| self.plan.labels[i]).collect::<Vec<_>>(),
            "rated_places":rated.iter().map(|&i| self.plan.selected(i)).collect::<Vec<_>>(),
            "submitted_at_ms":self.submitted_at_ms,
            "rated_at_ms":self.rated_at_ms,
            "budget_ms":BUDGET.as_millis() as u64,
            "elapsed_ms":self.start.elapsed().as_secs_f64() * 1000.,
            "reason":self.reason,
        })
    }

    fn finish(&mut self, outcome: Outcome, reason: &'static str) -> Poll<Outcome> {
        self.call = None;
        self.reason = Some(reason);
        Poll::Ready(outcome)
    }

    pub(super) fn poll(
        &mut self,
        worker: &WorldMindWorker,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        hour: f64,
        time: f64,
    ) -> Poll<Outcome> {
        if self.reason.is_some() {
            return Poll::Ready(Err("closed"));
        }
        let identity = (c.id, c.walker_id, c.profile.household_id);
        if self.identity.is_some_and(|id| id != identity)
            || !self.plan.valid(life, net, c, hour, time, false)
        {
            return self.finish(Err("stale"), "changed_resident_or_window");
        }
        if self.start.elapsed() >= BUDGET {
            return self.finish(Err("expired"), "wall_budget");
        }
        if self.call.is_some() && !self.plan.account_current(life, c) {
            return self.finish(Err("changed"), "options_no_longer_available");
        }
        // Recheck the full stock and route at each decision boundary,
        // without rescanning the shelves on every empty worker poll.
        let result = if let Some(call) = &mut self.call {
            match call
                .reply
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv()
            {
                Err(TryRecvError::Empty) => return Poll::Pending,
                Err(TryRecvError::Disconnected) => {
                    return self.finish(Err("failed"), "disconnected");
                }
                Ok(result) => Some(result),
            }
        } else {
            None
        };
        if !self.plan.available(life, net, c, hour) {
            return self.finish(Err("changed"), "options_no_longer_available");
        }
        if let Some(result) = result {
            if self.start.elapsed() >= BUDGET {
                return self.finish(Err("expired"), "wall_budget");
            }
            return self.record(result);
        }
        if self.identity.is_none() {
            self.identity = Some(identity);
            self.order = request_order(self.plan.labels, c.id, self.receipt_day, self.plan.block);
            if self.prompts.iter().any(|p| p.trim().is_empty())
                || self.prompts[0] == self.prompts[1]
            {
                return self.finish(Err("failed"), "invalid_prompts");
            }
        }
        let payload = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "after_work".into(),
            system_prompt: String::new(),
            user_prompt: self.prompts[self.order[self.count]].clone(),
            choices: None,
        };
        let owner = Arc::new(());
        // The survey and prompt copy consume the same wall budget. Sample
        // immediately before admission so they cannot extend the second call.
        let elapsed = self.start.elapsed();
        let remaining = BUDGET.saturating_sub(elapsed);
        if remaining.is_zero() {
            return self.finish(Err("expired"), "wall_budget");
        }
        let Some(reply) = worker.submit_choice(payload, &LEVELS, remaining, Arc::downgrade(&owner))
        else {
            return if self.count == 0 {
                self.finish(Err("worker_busy"), "worker_busy")
            } else {
                self.finish(Err("incomplete"), "second_worker_busy")
            };
        };
        self.submitted_at_ms[self.count] = Some(elapsed.as_secs_f64() * 1000.);
        self.call = Some(Call {
            _owner: owner,
            reply: Mutex::new(reply),
        });
        Poll::Pending
    }

    /// The next submission waits for a later tick so the worker can release
    /// its permit. A failed or late channel cannot revive an earlier vote.
    fn record(&mut self, result: ChoiceResult) -> Poll<Outcome> {
        self.call = None;
        match result {
            ChoiceResult::Selected(i) if i < LEVELS.len() => {
                self.ratings[self.order[self.count]] = Some(i);
                self.rated_at_ms[self.count] = Some(self.start.elapsed().as_secs_f64() * 1000.);
                self.count += 1;
                if self.count == 2 {
                    let (outcome, reason) = preference(self.ratings);
                    self.finish(outcome, reason)
                } else {
                    Poll::Pending
                }
            }
            ChoiceResult::Abstained => self.finish(Err("abstained"), "abstained"),
            ChoiceResult::Late => self.finish(Err("late"), "late"),
            _ => self.finish(Err("failed"), "invalid_rating"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{fixture, ready};
    use super::*;
    use std::sync::mpsc;

    fn study(dinner: bool, reverse: bool) -> (LifeSim, Network, Ballot, f64) {
        let (mut life, net) = fixture(dinner);
        let hour = if dinner { 18.8 } else { 16.8 };
        let plan = ready(&life, &net, hour, reverse);
        life.planner.as_mut().unwrap().worker.hold_jobs();
        let me = &life
            .planner
            .as_ref()
            .unwrap()
            .outings
            .as_ref()
            .unwrap()
            .residents[0];
        let (prompts, facts) = plan
            .rating_prompts(&life, &life.citizens[0], true, me, hour)
            .unwrap();
        let receipt_day = plan.day;
        (life, net, Ballot::new(plan, prompts, facts, receipt_day), hour)
    }

    fn step(b: &mut Ballot, life: &LifeSim, net: &Network, hour: f64) -> Poll<Outcome> {
        let worker = &life.planner.as_ref().unwrap().worker;
        b.poll(worker, life, net, &life.citizens[0], hour, hour * 3600.)
    }

    // Inject one worker result through the same nonblocking channel as
    // production. The real queued request loses its owner immediately.
    fn deliver(b: &mut Ballot, result: ChoiceResult) {
        drop(b.call.take().unwrap());
        let (sender, reply) = mpsc::sync_channel(1);
        sender.send(result).unwrap();
        b.call = Some(Call {
            _owner: Arc::new(()),
            reply: Mutex::new(reply),
        });
    }

    #[test]
    fn separate_ratings_return_the_same_physical_choice_in_either_order() {
        for dinner in [false, true] {
            let mut reference = None;
            for reverse in [false, true] {
                let (life, net, mut b, hour) = study(dinner, reverse);
                assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
                assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
                let prompts = b.order.map(|i| b.prompts[i].clone());
                if let Some(expected) = &reference {
                    assert_eq!(expected, &prompts);
                }
                reference = Some(prompts);
                for i in b.order {
                    let rating = if b.plan.labels[i] == "home" { 0 } else { 1 };
                    deliver(&mut b, ChoiceResult::Selected(rating));
                    let result = step(&mut b, &life, &net, hour);
                    if b.count == 1 {
                        assert_eq!(result, Poll::Pending);
                        assert!(b.call.is_none());
                        assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
                    } else {
                        let home = usize::from(b.plan.labels[1] == "home");
                        assert_eq!(result, Poll::Ready(Ok(home)));
                        assert_eq!(b.plan.selected(home), Some(b.plan.home));
                    }
                }
                let receipt = b.receipt();
                assert_eq!(receipt["reason"], "clear_preference");
                assert_eq!(receipt["rated_actions"].as_array().unwrap().len(), 2);
                assert_eq!(receipt["budget_ms"], 8000);
                let times = receipt["rated_at_ms"].as_array().unwrap();
                let sent = receipt["submitted_at_ms"].as_array().unwrap();
                assert!(sent[0].as_f64().unwrap() <= times[0].as_f64().unwrap());
                assert!(times[0].as_f64().unwrap() <= sent[1].as_f64().unwrap());
                assert!(sent[1].as_f64().unwrap() <= times[1].as_f64().unwrap());
                assert!(times[0].as_f64().unwrap() <= times[1].as_f64().unwrap());
                assert_eq!(step(&mut b, &life, &net, hour), Poll::Ready(Err("closed")));
            }
        }
    }

    #[test]
    fn independent_dinner_prompts_distinguish_the_actual_walk_and_price() {
        let (_, _, ballot, _) = study(true, false);
        let [out, home] = &ballot.prompts;
        assert!(home.contains("Eat one portion if hungry. Free."));
        assert!(out.contains("Meal: 450 cents."));
        assert!(out.contains("m to a restaurant"));
        assert!(out.contains("m home."));
        assert!(!home.contains("450 cents"));
        assert!(!out.contains("Free."));
        for prompt in [out, home] {
            assert!(prompt.contains("2 portions"));
            assert!(prompt.contains("1400 cents"));
        }
        let shared = "Rate interest: eager, willing, reluctant, avoid. Abstain if unsure.";
        assert_eq!(out.split_once(shared).unwrap().0, home.split_once(shared).unwrap().0);
        assert!(out.split_once(shared).unwrap().1.contains("restaurant"));
        assert!(home.split_once(shared).unwrap().1.contains("stay in"));
    }

    #[test]
    fn restored_days_rotate_action_order_without_reanchoring_the_live_vote() {
        let (life, net, mut ballot, hour) = study(true, false);
        let c = &life.citizens[0];
        let raw = ballot.plan.day;
        ballot.receipt_day = raw + 3;
        assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Pending);
        assert_eq!(
            ballot.order,
            request_order(ballot.plan.labels, c.id, raw + 3, ballot.plan.block)
        );
        assert_ne!(
            ballot.order,
            request_order(ballot.plan.labels, c.id, raw, ballot.plan.block)
        );
        deliver(&mut ballot, ChoiceResult::Selected(1));
        assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Pending);
        ballot.start -= BUDGET;
        assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Ready(Err("expired")));
        let receipt = ballot.receipt();
        assert!(receipt["rated_at_ms"][0].is_number());
        assert!(receipt["rated_at_ms"][1].is_null());
        assert!(receipt["submitted_at_ms"][0].is_number());
        assert!(receipt["submitted_at_ms"][1].is_null());
        assert!(ballot.call.is_none());
        assert_eq!(receipt["reason"], "wall_budget");
        assert_eq!(receipt["rated_actions"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_changed_account_revokes_an_unanswered_call_without_a_second_submission() {
        for dinner in [false, true] {
            let (mut life, net, mut ballot, hour) = study(dinner, false);
            assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Pending);
            let owner = Arc::downgrade(&ballot.call.as_ref().unwrap()._owner);
            assert!(life.set_cafe_balance(life.citizens[0].id, 1300));
            assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Ready(Err("changed")));
            assert!(owner.upgrade().is_none());
            assert_eq!(ballot.count, 0);
            assert!(ballot.submitted_at_ms[0].is_some());
            assert!(ballot.submitted_at_ms[1].is_none());
            assert_eq!(step(&mut ballot, &life, &net, hour), Poll::Ready(Err("closed")));
        }
    }

    #[test]
    fn busy_worker_never_uses_one_rating_as_a_vote() {
        for second in [false, true] {
            let (life, net, mut b, hour) = study(false, false);
            if second {
                assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
                deliver(&mut b, ChoiceResult::Selected(0));
                assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
            }
            life.planner.as_ref().unwrap().worker.set_resident_limit(0);
            let status = if second { "incomplete" } else { "worker_busy" };
            assert_eq!(step(&mut b, &life, &net, hour), Poll::Ready(Err(status)));
            assert_eq!(b.count, usize::from(second));
            assert!(b.call.is_none());
        }
    }

    #[test]
    fn stale_or_late_results_revoke_the_pending_owner() {
        for mode in ["map", "balance", "clock", "expiry"] {
            let (mut life, mut net, mut b, hour) = study(true, false);
            assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
            deliver(&mut b, ChoiceResult::Selected(0));
            assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
            assert_eq!(step(&mut b, &life, &net, hour), Poll::Pending);
            deliver(&mut b, ChoiceResult::Selected(1));
            let owner = Arc::downgrade(&b.call.as_ref().unwrap()._owner);
            let mut now = hour;
            let expected = match mode {
                "map" => {
                    net.walk_map = None;
                    "stale"
                }
                "balance" => {
                    assert!(life.set_cafe_balance(life.citizens[0].id, 1200));
                    "changed"
                }
                "clock" => {
                    now = 19.;
                    "stale"
                }
                _ => {
                    b.start -= Duration::from_secs(9);
                    "expired"
                }
            };
            assert_eq!(step(&mut b, &life, &net, now), Poll::Ready(Err(expected)));
            assert_eq!(b.count, 1);
            assert!(owner.upgrade().is_none());
        }
    }

    #[test]
    fn action_order_is_balanced_and_independent_of_display_order() {
        for away in ["shop", "out"] {
            let labels = [away, "home"];
            let reversed = ["home", away];
            for citizen in [8, 547] {
                let order = request_order(labels, citizen, 0, 4);
                assert_eq!(
                    order.map(|i| labels[i]),
                    request_order(reversed, citizen, 0, 4).map(|i| reversed[i])
                );
                assert_eq!(order, request_order(labels, citizen, 1, 4).map(|i| 1 - i));
                assert_eq!(order, request_order(labels, citizen, 0, 5).map(|i| 1 - i));
            }
        }
    }

    #[test]
    fn only_two_complete_ratings_with_a_clear_positive_preference_select() {
        assert_eq!(preference([Some(0), None]).0, Err("incomplete"));
        assert_eq!(preference([None, Some(0)]).0, Err("incomplete"));
        assert_eq!(preference([Some(0), Some(4)]).0, Err("failed"));
        for a in 0..LEVELS.len() {
            for b in 0..LEVELS.len() {
                let (outcome, reason) = preference([Some(a), Some(b)]);
                if a == b {
                    assert_eq!((outcome, reason), (Err("no_preference"), "equal"));
                } else if a.min(b) >= 2 {
                    assert_eq!((outcome, reason), (Err("no_preference"), "low_interest"));
                } else {
                    assert_eq!(outcome, Ok(usize::from(b < a)));
                    assert_eq!(preference([Some(b), Some(a)]).0, Ok(usize::from(a < b)));
                }
            }
        }
    }
}
