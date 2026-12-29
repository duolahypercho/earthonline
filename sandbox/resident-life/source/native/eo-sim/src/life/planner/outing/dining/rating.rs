//! Compare lunch interest without revealing the display order or other venues.
//! Each answer belongs to the same frozen survey. A partial set can never
//! select a destination. Departure still checks the physical offer again.
use super::*;
mod admission;
mod comparison;
mod ballot;

const LEVELS: [&str; 4] = ["excellent", "good", "fair", "poor"];
const CLAIM_S: u64 = 14;

struct Request {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    sent: Instant,
}

pub(in crate::life::planner::outing) struct Trial {
    resident: usize,
    offer: Offer,
    order: Vec<usize>,
    prompts: Vec<String>,
    facts: Option<Value>,
    comparison: Option<comparison::Comparison>,
    ballot: Option<ballot::Ballot>,
    ratings: Vec<usize>,
    job: Option<Request>,
    admission: admission::Admission,
    start: Instant,
}

mod interest;

fn make_prompt(c: &Citizen, offer: &Offer, item: &Value) -> String {
    if item.get("direction").is_some() {
        return preferences::question(c, offer, item);
    }
    let mut history = match item["prior"].as_u64() {
        None => String::new(),
        Some(0) => " You have no recent visit here.".to_owned(),
        Some(n) => format!(
            " You visited on {n} recent break(s), last {} day(s) ago.",
            item["days_ago"]
        ),
    };
    if let Some(note) = item["past_closure"].as_str() {
        history.push(' ');
        history.push_str(note);
    }
    let return_to = if from_school(offer) { "class" } else { "work" };
    format!(
        "Rate this lunch for yourself today on your {:.0}-minute break. You are a {:?}. Your wallet holds USD {:.2}. Hunger {:.0}%, energy {:.0}%, punctuality {:.0}%, patience {:.0}%. \
         A {} offers a sandwich for USD {:.2}, {} free seats, {} seconds of outdoor walking round trip. You must return to {return_to}.{} \
         Rate only this option. Excellent means you especially want it, good means it suits you, fair means you would settle, poor means it is a bad fit. Choose excellent, good, fair or poor in JSON.",
        (offer.back.start_hour - offer.lunch.start_hour) * 60.,
        c.profile.occupation,
        item["balance_cents"].as_u64().unwrap() as f64 / 100.,
        item["hunger"].as_f64().unwrap() * 100.,
        item["energy"].as_f64().unwrap() * 100.,
        c.personality.punctuality * 100.,
        c.personality.patience * 100.,
        item["kind"].as_str().unwrap(),
        item["price_cents"].as_u64().unwrap() as f64 / 100.,
        item["seats"],
        item["round_trip_s"],
        history
    )
}

fn request_order(offer: &Offer) -> Vec<usize> {
    let mut order: Vec<_> = (0..offer.options.len()).collect();
    if offer.menu.as_ref().is_some_and(|m| m.context.is_some()) {
        // Presentation labels can rotate independently of model request
        // order, including for a worker that holds state between calls.
        order.sort_unstable_by_key(|&i| offer.options[i].place);
    }
    order
}

// No table indices as tiebreakers. Same seed, person and day produce
// the same draw for each physical place, in any survey permutation.
fn select(t: &Trial, seed: u32, cid: u32, day: Day) -> Option<(usize, &'static str)> {
    let menu = t.offer.menu.as_ref()?;
    if t.ratings.len() != t.offer.options.len()
        || menu.details.len() != t.ratings.len()
        || t.ratings.iter().any(|&v| v >= LEVELS.len())
    {
        return None;
    }
    let best = t.ratings.iter().min()?;
    // A uniformly poor menu does not justify changing a schedule. Preserve
    // legacy rating controls, including the seeded tie experiment.
    if menu.context.is_some() && *best == LEVELS.len() - 1 {
        return None;
    }
    let mut pool: Vec<_> = (0..t.ratings.len())
        .filter(|&i| t.ratings[i] == *best)
        .collect();
    if pool.len() == 1 {
        return Some((pool[0], "model_rating"));
    }
    let price = pool.iter().map(|&i| menu.details[i].0).min()?;
    pool.retain(|&i| menu.details[i].0 == price);
    if pool.len() == 1 {
        return Some((pool[0], "tied_lower_price"));
    }
    let seconds = pool.iter().map(|&i| menu.details[i].2).min()?;
    pool.retain(|&i| menu.details[i].2 == seconds);
    if pool.len() == 1 {
        return Some((pool[0], "tied_shorter_trip"));
    }
    if menu.context.is_some() {
        return None;
    }
    let chosen = pool.into_iter().min_by_key(|&i| {
        let place = t.offer.options[i].place;
        let draw = Key::new()
            .str("meal tie")
            .int(u64::from(seed))
            .sep()
            .int(u64::from(cid))
            .sep()
            .int(day as u64)
            .sep()
            .int(u64::from(place))
            .draw();
        (draw.to_bits(), place)
    })?;
    Some((chosen, "tied_seeded_draw"))
}

impl Outings {
    pub(in crate::life::planner::outing) fn pending_offer(&self) -> Option<&Offer> {
        self.pending
            .as_ref()
            .map(|p| &p.offer)
            .or_else(|| self.dining.as_ref()?.trial.as_ref().map(|q| &q.offer))
    }
    pub(in crate::life::planner::outing) fn has_lunch_request(&self) -> bool {
        self.pending_offer().is_some()
    }
    pub(in crate::life::planner::outing) fn begin_ratings(
        &mut self,
        c: &Citizen,
        index: usize,
        offer: Offer,
        mut options: Value,
        time: f64,
    ) {
        // The shared report's bearings are relative to a workplace door.
        // Keep them out of the school survey receipt as well as its prompts.
        if from_school(&offer) && let Some(rows) = options.as_array_mut() {
            for row in rows {
                if let Some(fields) = row.as_object_mut() {
                    fields.remove("heard_lunch");
                }
            }
        }
        self.recall_crowding(c, offer.day.saturating_add(self.day_offset), &mut options);
        let prompts = self.dining.as_ref()
            .filter(|d| d.interest && d.grounded && d.independent)
            .and_then(|_| interest::prompts(c, &offer, &options))
            .unwrap_or_else(|| options.as_array().unwrap().iter()
                .map(|item| make_prompt(c, &offer, item)).collect());
        let grounded = offer.menu.as_ref().is_some_and(|m| m.context.is_some());
        let order = request_order(&offer);
        let deliberate = grounded && self.dining.as_ref().is_some_and(|m| m.compare);
        let ballot = grounded && self.dining.as_ref().is_some_and(|m| m.ballot && m.independent);
        let description = if ballot {
            "Rate each venue once. For equal top ratings, compare venues again with each address in every position. A consistent preference can decide. Otherwise use price and walking time or keep the original schedule."
        } else if deliberate {
            "One rating per venue. Ties favor price, then walking time. A personal choice between equally rated left and right options must survive both presentations."
        } else if grounded {
            "One independent rating per venue. Ties use price, then walking time. No override for unresolved ties or all poor ratings."
        } else {
            "One independent rating per venue. Tied ratings use price, then walking time, then a seeded draw."
        };
        self.residents[index].asked = Some(offer.day);
        self.log(json!({"event":"outing_offer","method":"individual_ratings","citizen":c.id,
            "day":offer.day.saturating_add(self.day_offset),"time":time,"history":self.history,"block":offer.block,"options":options,
            "prompt":description}));
        self.dining.as_mut().unwrap().trial = Some(Trial {
            resident: index,
            offer,
            order,
            prompts,
            facts: (deliberate || ballot).then_some(options),
            comparison: None,
            ballot: None,
            ratings: Vec::new(),
            job: None,
            admission: Default::default(),
            start: Instant::now(),
        });
    }
    pub(in crate::life::planner::outing) fn poll_ratings(
        &mut self,
        life: &LifeSim,
        worker: &WorldMindWorker,
        hour: f64,
        time: f64,
    ) {
        let Some(mut trial) = self.dining.as_mut().and_then(|d| d.trial.take()) else {
            return;
        };
        let r = &self.residents[trial.resident];
        let cid = r.cid;
        if !Arc::ptr_eq(&life.places, &self.catalog)
            || !life
                .citizens
                .get(r.index)
                .is_some_and(|c| r.matches(c) && trial.offer.valid(life, c, hour, time))
        {
            self.log(
                json!({"event":"outing_cancelled","citizen":cid,"day":trial.offer.day.saturating_add(self.day_offset),
                "time":time,"method":"individual_ratings","completed":trial.ratings.len()}),
            );
            return;
        }
        let today = trial.offer.day.saturating_add(self.day_offset);
        let citizen = &life.citizens[r.index];
        if trial.ballot.is_some() {
            self.poll_ballot(trial, citizen, worker, time, life.seed);
            return;
        }
        if trial.comparison.is_some() {
            self.poll_comparison(trial, citizen, worker, time);
            return;
        }
        if let Some(mut job) = trial.job.take() {
            let i = trial.order[trial.ratings.len()];
            let result = job
                .reply
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv();
            let (status, rating) = match result {
                Err(TryRecvError::Empty) => {
                    trial.job = Some(job);
                    self.dining.as_mut().unwrap().trial = Some(trial);
                    return;
                }
                Ok(ChoiceResult::Selected(n)) if n < LEVELS.len() => ("selected", Some(n)),
                Ok(ChoiceResult::Abstained) => ("abstained", None),
                Ok(ChoiceResult::Late) => ("late", None),
                _ => ("failed", None),
            };
            self.log(json!({"event":"outing_rating","citizen":cid,"day":trial.offer.day.saturating_add(self.day_offset),"time":time,
              "place":trial.offer.options[i].place,"status":status,"prompt":trial.prompts[i],
              "rating":rating.map(|n|LEVELS[n]),"elapsed_ms":job.sent.elapsed().as_secs_f64()*1000.}));
            if let Some(n) = rating {
                trial.ratings.push(n);
            } else {
                self.finish_ratings(trial, cid, time, status, None);
                return;
            }
        }
        if trial.ratings.len() == trial.prompts.len() {
            let mut ratings = vec![0; trial.ratings.len()];
            for (&i, &rating) in trial.order.iter().zip(&trial.ratings) {
                ratings[i] = rating;
            }
            trial.ratings = ratings;
            if self.dining.as_ref().is_some_and(|d| d.ballot)
                && let Some(facts) = trial.facts.as_ref()
                && let Some(vote) = ballot::Ballot::tied(citizen, &trial, facts)
            {
                trial.ballot = Some(vote);
                self.poll_ballot(trial, citizen, worker, time, life.seed);
                return;
            }
            let winner = select(&trial, life.seed, cid, today);
            if winner.is_none() && self.dining.as_ref().is_some_and(|d| d.compare)
                && let Some(rows) = trial.facts.take()
                && let Some(pair) = comparison::Comparison::tied(&trial, &rows)
            {
                trial.comparison = Some(pair);
                self.poll_comparison(trial, citizen, worker, time);
                return;
            }
            let status = if winner.is_some() {
                "selected"
            } else {
                "no_preference"
            };
            self.finish_ratings(trial, cid, time, status, winner);
            return;
        }
        let now = Instant::now();
        let budget = match trial.admission.slot(now, Duration::from_secs(CLAIM_S)) {
            admission::Slot::Wait => {
                self.dining.as_mut().unwrap().trial = Some(trial);
                return;
            }
            admission::Slot::Expired => {
                self.finish_ratings(trial, cid, time, "worker_busy", None);
                return;
            }
            admission::Slot::Try(remaining) => remaining,
        };
        let i = trial.order[trial.ratings.len()];
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: cid,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "lunch_outing".into(),
            system_prompt: String::new(),
            user_prompt: trial.prompts[i].clone(),
            choices: None,
        };
        if let Some(reply) = worker.submit_choice(
            payload,
            &LEVELS,
            budget,
            Arc::downgrade(&owner),
        ) {
            trial.admission.submitted();
            trial.job = Some(Request {
                _owner: owner,
                reply: Mutex::new(reply),
                sent: Instant::now(),
            });
            self.dining.as_mut().unwrap().trial = Some(trial);
        } else {
            trial.admission.blocked(now);
            self.dining.as_mut().unwrap().trial = Some(trial);
        }
    }
    fn finish_ratings(
        &mut self,
        t: Trial,
        cid: u32,
        time: f64,
        status: &str,
        win: Option<(usize, &str)>,
    ) {
        let order = if t.ratings.len() == t.order.len() {
            (0..t.order.len()).collect::<Vec<_>>()
        } else {
            t.order[..t.ratings.len()].to_vec()
        };
        self.log(
            json!({"event":"outing_reply","method":"individual_ratings","citizen":cid,
          "time":time,"day":t.offer.day.saturating_add(self.day_offset),"status":status,"choice":win.map(|(i,_)|LETTERS[i]),
          "place":win.map(|(i,_)|t.offer.options[i].place),"selection":win.map(|(_,s)|s),
          "ratings":t.ratings.iter().map(|&v|LEVELS[v]).collect::<Vec<_>>(),
          "rated_places":order.iter().map(|&i| t.offer.options[i].place).collect::<Vec<_>>(),
          "admission_retries":t.admission.retries,"elapsed_ms":t.start.elapsed().as_secs_f64()*1000.}),
        );
        if let Some((i, _)) = win {
            self.residents[t.resident].plan = Some((t.offer, i));
        }
    }
}

impl LifeSim {
    /// Evaluate each surveyed meal independently, before the first step.
    /// Any missing or late grade leaves the ordinary timetable in effect.
    pub fn set_independent_dining(&mut self, enabled: bool) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .filter(|o| !o.started && o.lunch_enabled)
            .and_then(|o| o.dining.as_mut())
            .ok_or_else(|| anyhow::anyhow!("configure a dining survey before stepping"))?;
        o.independent = enabled;
        if !enabled {
            o.grounded = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{finish, survey, town};
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn school_and_office_wording_differ_only_at_the_surveyed_origin() {
        for grounded in [false, true] {
            let (mut life, net) = town();
            life.set_dining_choices(0).unwrap();
            if grounded {
                life.set_grounded_dining_preferences(true).unwrap();
            }
            // Keep the exact same sampled venues and prices. Only change
            // the scheduled origin, independently of the occupant's job.
            let mut offer = make(&life, &net, 1, false).offer;
            let citizen = &life.citizens[0];
            let resident = &life.planner.as_ref().unwrap().outings.as_ref().unwrap().residents[0];
            let prompt = |o: &Offer| o.menu.as_ref().unwrap().prompt(citizen, resident, o, 1, None);
            let (office, data) = prompt(&offer);
            let order = request_order(&offer);
            let ratings: Vec<_> = data.as_array().unwrap().iter()
                .map(|row| make_prompt(citizen, &offer, row)).collect();
            offer.work.place_kind = PlaceKind::School;
            offer.back.place_kind = PlaceKind::School;
            let (school, school_data) = prompt(&offer);
            assert_eq!(data, school_data);
            assert_eq!(order, request_order(&offer));
            assert_eq!(school, office.replace("work break", "school break")
                .replace("get back to work.", "get back to class."));
            if !grounded {
                assert!(school.contains("school break") && school.contains("get back to class."));
            }
            for (office, row) in ratings.iter().zip(school_data.as_array().unwrap()) {
                let school = make_prompt(citizen, &offer, row);
                assert!(office.contains("return to work."));
                assert_eq!(school, office.replace("office exit", "school exit")
                    .replace("return to work.", "return to class."));
                assert!(school.contains("return to class."));
                if grounded {
                    assert!(school.contains("school exit"));
                    let mut with_report = row.clone();
                    with_report["heard_lunch"] = json!("Yesterday your coworker finished lunch outside work.");
                    assert_eq!(make_prompt(citizen, &offer, &with_report), school);
                }
            }
        }
    }

    #[test]
    fn earlier_closure_is_private_to_the_witness_and_the_affected_choice() {
        for grounded in [false, true] {
            let (mut life, net) = town();
            life.set_dining_choices(0).unwrap();
            if grounded {
                life.set_grounded_dining_preferences(true).unwrap();
            }
            let c = &life.citizens[0];
            let record = closed_lunch::Record::new(&life, c, 42, 0, 12.).unwrap();
            life.planner.as_mut().unwrap().outings.as_mut().unwrap()
                .closed_lunch.records.push(record);
            for visible in [true, false] {
                let trial = make(&life, &net, 1, visible);
                assert!(trial.offer.options.iter().any(|a| a.place == 42));
                for (item, prompt) in trial.offer.options.iter().zip(&trial.prompts) {
                    assert_eq!(
                        prompt.contains("found this place closed"),
                        item.place == 42 && visible,
                    );
                }
            }
        }
    }

    fn make(life: &LifeSim, net: &Network, rotation: usize, visible: bool) -> Trial {
        let mut offer = finish(survey(life, net), life, net, rotation).unwrap();
        let c = &life.citizens[0];
        let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let r = &o.residents[0];
        if o.dining.as_ref().is_some_and(|d| d.grounded) {
            let facts = preferences::capture(life, c, &offer, &o.meals, 1).unwrap();
            offer.menu.as_mut().unwrap().context = Some(facts);
        }
        let (_, data) = offer
            .menu
            .as_ref()
            .unwrap()
            .prompt(c, r, &offer, 1, visible.then_some(o.closed_lunch.records.as_slice()));
        let prompts: Vec<_> = data
            .as_array()
            .unwrap()
            .iter()
            .map(|v| make_prompt(c, &offer, v))
            .collect();
        let order = request_order(&offer);
        Trial {
            offer,
            order,
            prompts,
            facts: None,
            comparison: None,
            ballot: None,
            resident: 0,
            job: None,
            admission: Default::default(),
            ratings: vec![],
            start: Instant::now(),
        }
    }
    #[test]
    fn an_interrupted_purchase_keeps_the_previous_finished_lunch_private_and_distinct() {
        let (mut life, net) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(true).unwrap();
        let c = &life.citizens[0];
        let mut offer = finish(survey(&life, &net), &life, &net, 0).unwrap();
        let meal = |cid, day, completed| MealExperience {
            cid,
            day,
            place: 42,
            building: life.places.get(42).unwrap().building_id.clone(),
            completed,
        };
        let rows = [
            meal(c.id, 1, true),
            meal(c.id, 3, false),
            meal(life.citizens[1].id, 4, true),
            meal(c.id, 5, true),
        ];
        let facts = preferences::capture(&life, c, &offer, &rows, 5).unwrap();
        offer.menu.as_mut().unwrap().context = Some(facts);
        let r = &life
            .planner
            .as_ref()
            .unwrap()
            .outings
            .as_ref()
            .unwrap()
            .residents[0];
        for history in [true, false] {
            let (_, options) = offer
                .menu
                .as_ref()
                .unwrap()
                .prompt(c, r, &offer, 5, history.then_some(&[]));
            let item = options
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["place"] == 42)
                .unwrap();
            let words = make_prompt(c, &offer, item);
            if history {
                assert_eq!(item["last_meal"], json!({"days_ago":2,"completed":false}));
                assert_eq!(item["prior_finished_days_ago"], 4);
                assert!(words.contains("finished a lunch here 4 day(s) ago"));
                assert!(!words.contains("You finished it."));
            } else {
                assert!(
                    item.get("last_meal").is_none()
                        && item.get("prior_finished_days_ago").is_none()
                );
                assert!(!words.contains("finished") && !words.contains("paid for"));
            }
        }
    }

    #[test]
    fn grounded_requests_follow_the_place_not_the_label_and_hide_private_facts() {
        let (mut life, net) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(true).unwrap();
        let pair = |life: &LifeSim, rotation, visible| {
            let t = make(life, &net, rotation, visible);
            t.order
                .iter()
                .map(|&i| (t.offer.options[i].place, t.prompts[i].clone()))
                .collect::<Vec<_>>()
        };
        let hidden = pair(&life, 0, false);
        let c = &life.citizens[0];
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.residents[0].visits.push_back(Visit { day: 0, place: 42 });
        o.meals.push(MealExperience {
            cid: c.id,
            day: 0,
            place: 42,
            building: life.places.get(42).unwrap().building_id.clone(),
            completed: true,
        });
        let visible = pair(&life, 0, true);
        for rotation in 0..3 {
            assert_eq!(pair(&life, rotation, false), hidden);
            assert_eq!(pair(&life, rotation, true), visible);
        }
        assert!(
            visible
                .iter()
                .all(|(_, s)| !s.contains("seats") && !s.contains("queue"))
        );
        assert!(
            hidden
                .iter()
                .all(|(_, s)| !s.contains("visited") && !s.contains("paid"))
        );
        let (_, paid) = visible.iter().find(|(place, _)| *place == 42).unwrap();
        assert!(paid.contains("paid for a sandwich") && paid.contains("finished it"));
        assert!(
            visible
                .iter()
                .filter(|(id, _)| *id != 42)
                .all(|(_, s)| !s.contains("paid"))
        );
        let room = life.venues.by_building("lunch-42").unwrap();
        let seat = life
            .venues
            .get_mut(room)
            .unwrap()
            .slots
            .iter_mut()
            .find(|s| s.kind == SmartSlotKind::CafeSeat)
            .unwrap();
        seat.occupant = life.citizens[1].id;
        assert_eq!(pair(&life, 0, true), visible);
    }

    #[test]
    fn an_unresolved_or_unwanted_menu_does_not_force_a_grounded_choice() {
        let (mut life, net) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(true).unwrap();
        let mut t = make(&life, &net, 1, true);
        t.ratings = vec![3; 3];
        assert!(select(&t, 2, 4, 1).is_none());
        t.ratings.fill(1);
        t.offer.menu.as_mut().unwrap().details.fill((475, 2, 30));
        assert!(select(&t, 2, 4, 1).is_none());
        let best = t
            .offer
            .options
            .iter()
            .position(|opt| opt.place == 43)
            .unwrap();
        t.ratings[best] = 0;
        assert_eq!(select(&t, 2, 4, 1), Some((best, "model_rating")));
    }
    #[test]
    fn no_menu_position_or_fellow_offer_leaks_into_a_rating() {
        let (mut life, net) = town();
        life.planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .residents[0]
            .visits
            .push_back(Visit { day: 0, place: 42 });
        let map = |rot, visible| {
            let t = make(&life, &net, rot, visible);
            t.offer
                .options
                .iter()
                .map(|o| o.place)
                .zip(t.prompts)
                .collect::<BTreeMap<_, _>>()
        };
        let a = map(0, true);
        for n in 1..=3 {
            assert_eq!(map(n, true), a)
        }
        assert!(a[&42].contains("You visited"));
        assert!(!a[&42].contains("6.00"));
        assert!(map(0, false).values().all(|s| !s.contains("visit")));
    }
    #[test]
    fn a_partial_or_malformed_ballot_never_overrides_lunch() {
        let (life, net) = town();
        let mut t = make(&life, &net, 0, true);
        for grades in [vec![], vec![0], vec![0, 0], vec![1, 2, 9], vec![0; 4]] {
            t.ratings = grades;
            assert!(select(&t, 5, 4, 2).is_none());
        }
    }
    #[test]
    fn stronger_interest_beats_cost_and_ties_are_order_independent() {
        let (life, net) = town();
        let mut ties = Vec::new();
        for rot in 0..3 {
            let mut t = make(&life, &net, rot, true);
            t.ratings = t
                .offer
                .options
                .iter()
                .map(|o| usize::from(o.place != 43))
                .collect();
            let winner = |t: &Trial| {
                let (i, how) = select(t, 4524, 8, 3).unwrap();
                (t.offer.options[i].place, how)
            };
            assert_eq!(winner(&t), (43, "model_rating"));
            t.ratings.fill(1);
            assert_eq!(winner(&t), (0, "tied_lower_price"));
            for row in &mut t.offer.menu.as_mut().unwrap().details {
                row.0 = 475;
            }
            assert_eq!(winner(&t), (0, "tied_shorter_trip"));
            t.offer.menu.as_mut().unwrap().details.fill((475, 3, 24));
            let win = winner(&t);
            assert_eq!(win.1, "tied_seeded_draw");
            ties.push(win.0)
        }
        assert!(ties.iter().all(|v| *v == ties[0]))
    }
}
