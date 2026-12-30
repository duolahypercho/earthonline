//! When the resident gave two near places the same grade and pays and
//! walks the same amount either way, ask whether a personal preference
//! survives reversing the presentation. Neither names nor prices are invented.
use super::*;
mod reconsider;
use reconsider::Reconsider;

const WALL: Duration = Duration::from_secs(8);
pub(super) struct Comparison {
    school: bool,
    indices: [usize; 2],
    facts: [String; 2],
    terms: String,
    familiar_and_new: bool,
    reconsider: Option<Reconsider>,
    first: Option<usize>,
    start: Instant,
}

fn describe(row: &Value, school: bool) -> Option<String> {
    let mut s = format!("{} {}", row["direction"].as_str()?, row["kind"].as_str()?);
    if let Some(n) = row["prior"].as_u64() {
        if n == 0 {
            s.push_str(", new to you")
        } else {
            s.push_str(&format!(", {n} recent visit(s)"));
            match row["days_ago"].as_u64() {
                Some(1) => s.push_str(", last there yesterday"),
                Some(d) if d > 1 => s.push_str(&format!(", last there {d} days ago")),
                _ => {}
            }
        }
    }
    if row["last_meal"]["completed"].as_bool() == Some(true) {
        s.push_str(&format!(
            ", finished your lunch here {} day(s) ago",
            row["last_meal"]["days_ago"].as_u64()?
        ));
    }
    if !school && let Some(text) = row["heard_lunch"].as_str() {
        s.push_str(". ");
        s.push_str(text.trim_end_matches('.'))
    }
    if let Some(text) = row["past_closure"].as_str() {
        s.push_str(". ");
        s.push_str(text.trim_end_matches('.'))
    }
    Some(s)
}

impl Comparison {
    pub(super) fn tied(trial: &Trial, rows: &Value) -> Option<Self> {
        let menu = trial.offer.menu.as_ref()?;
        let _ = menu.context.as_ref()?;
        let data = rows.as_array()?;
        if trial.ratings.len() != data.len()
            || data.len() != trial.offer.options.len()
            || menu.details.len() != data.len()
        {
            return None;
        }
        let rank = |i: usize| (trial.ratings[i], menu.details[i].0, menu.details[i].2);
        let best = (0..data.len()).map(rank).min()?;
        if best.0 >= LEVELS.len() - 1 {
            return None;
        }
        let mut picks = [None; 2];
        for (i, row) in data.iter().enumerate() {
            if rank(i) != best {
                continue;
            }
            let side = match row["direction"].as_str()? {
                "left" => 0,
                "right" => 1,
                _ => return None,
            };
            if picks[side].replace(i).is_some() || row["place"] != trial.offer.options[i].place {
                return None;
            }
        }
        let indices = [picks[0]?, picks[1]?];
        let prior = indices.map(|i| data[i]["prior"].as_u64());
        // Only contrast a return with trying somewhere new if the resident
        // actually has both pieces of information in this presentation.
        let familiar_and_new = matches!(prior, [Some(0), Some(1..)] | [Some(1..), Some(0)]);
        let [left, right] = indices.map(|i| &data[i]);
        if left["price_cents"] != right["price_cents"]
            || left["round_trip_s"] != right["round_trip_s"]
        {
            return None;
        }
        let terms = format!(
            "Both ${:.2}, {}s round trip.",
            left["price_cents"].as_u64()? as f64 / 100.,
            left["round_trip_s"].as_u64()?
        );
        let school = from_school(&trial.offer);
        Some(Self {
            school,
            indices,
            terms,
            facts: [describe(left, school)?, describe(right, school)?],
            familiar_and_new,
            reconsider: Reconsider::from_memory([left, right]),
            first: None,
            start: Instant::now(),
        })
    }

    fn order(&self) -> [usize; 2] {
        let anchor = self.reconsider.as_ref().map_or(0, |r| r.anchor);
        let first = anchor ^ usize::from(self.first.is_some());
        [first, 1 - first]
    }

    fn method(&self) -> &'static str {
        if self.reconsider.is_some() {
            "complementary_questions"
        } else {
            "reversed_sides"
        }
    }

    fn labels(&self) -> [&'static str; 3] {
        if self.reconsider.is_some() {
            ["yes", "no", "either"]
        } else if self.first.is_none() {
            ["left", "right", "either"]
        } else {
            ["right", "left", "either"]
        }
    }

    fn choice(&self, label: usize) -> Option<usize> {
        let k = *self.order().get(label)?;
        Some(self.indices[k])
    }

    fn wording(&self) -> String {
        if let Some(reconsider) = &self.reconsider {
            return reconsider.wording(self.first.is_some(), self.school);
        }
        let [a, b] = self.order();
        let question = if self.familiar_and_new {
            "Return or try somewhere new? "
        } else {
            ""
        };
        let origin = if self.school { "school" } else { "work" };
        format!(
            "Lunch from {origin}. {} {}. {}. {question}Pick left, right or either if indifferent.",
            self.terms, self.facts[a], self.facts[b]
        )
    }
}

impl Outings {
    pub(super) fn poll_comparison(
        &mut self,
        mut trial: Trial,
        c: &Citizen,
        worker: &WorldMindWorker,
        time: f64,
    ) {
        let day = trial.offer.day.saturating_add(self.day_offset);
        let cid = c.id;
        let comparison = trial.comparison.as_mut().unwrap();
        let Some(remaining) = WALL
            .checked_sub(comparison.start.elapsed())
            .filter(|t| !t.is_zero())
        else {
            self.finish_ratings(trial, cid, time, "comparison_expired", None);
            return;
        };
        if let Some(mut job) = trial.job.take() {
            let reply = job
                .reply
                .get_mut()
                .unwrap_or_else(|e| e.into_inner())
                .try_recv();
            let answer = match &reply {
                Ok(ChoiceResult::Selected(i)) => comparison.labels().get(*i).copied(),
                _ => None,
            };
            let (status, pick) = match reply {
                Err(TryRecvError::Empty) => {
                    trial.job = Some(job);
                    self.dining.as_mut().unwrap().trial = Some(trial);
                    return;
                }
                Ok(ChoiceResult::Selected(i)) if i < 2 => ("selected", comparison.choice(i)),
                Ok(ChoiceResult::Selected(2)) => ("indifferent", None),
                Ok(ChoiceResult::Abstained) => ("abstained", None),
                Ok(ChoiceResult::Late) => ("late", None),
                _ => ("invalid", None),
            };
            self.log(
                json!({"event":"lunch_comparison_reply","time":time,"day":day,"citizen":cid,
                "reversed":comparison.first.is_some(),"status":status,
                "method":comparison.method(),"answer":answer,
                "place":pick.map(|i|trial.offer.options[i].place),
                "elapsed_ms":job.sent.elapsed().as_secs_f64()*1000.}),
            );
            let Some(index) = pick else {
                self.finish_ratings(trial, cid, time, status, None);
                return;
            };
            if let Some(first) = comparison.first {
                if first == index {
                    self.finish_ratings(
                        trial,
                        cid,
                        time,
                        "selected",
                        Some((index, "model_reversed_comparison")),
                    );
                } else {
                    self.finish_ratings(trial, cid, time, "order_sensitive", None);
                }
                return;
            }
            comparison.first = Some(index);
        }
        // The comparison wall clock above already includes the time waiting
        // for the permit. Never give a re-submission a fresh duration.
        let now = Instant::now();
        match trial.admission.slot(now, WALL) {
            admission::Slot::Wait => {
                self.dining.as_mut().unwrap().trial = Some(trial);
                return;
            }
            admission::Slot::Expired => {
                self.finish_ratings(trial, cid, time, "comparison_unavailable", None);
                return;
            }
            admission::Slot::Try(_) => {}
        }
        let prompt = comparison.wording();
        let labels = comparison.labels();
        let owner = Arc::new(());
        let payload = MindPromptPayload {
            citizen_id: cid,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "lunch_comparison".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let Some(reply) = worker.submit_choice(payload, &labels, remaining, Arc::downgrade(&owner))
        else {
            trial.admission.blocked(now);
            self.dining.as_mut().unwrap().trial = Some(trial);
            return;
        };
        trial.admission.submitted();
        self.log(
            json!({"event":"lunch_comparison_offer","citizen":cid,"time":time,"day":day,
            "version":if comparison.reconsider.is_some() {4} else {3},"method":comparison.method(),
            "reversed":comparison.first.is_some(),"labels":labels,"prompt":prompt,
            "places":comparison.order().map(|k|trial.offer.options[comparison.indices[k]].place)}),
        );
        trial.job = Some(Request {
            _owner: owner,
            reply: Mutex::new(reply),
            sent: Instant::now(),
        });
        self.dining.as_mut().unwrap().trial = Some(trial);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_presentations_must_identify_the_same_door_not_the_same_slot() {
        for indices in [[1, 2], [2, 0], [0, 1]] {
            let mut v = Comparison {
                school: false,
                indices,
                facts: ["left".into(), "right".into()],
                terms: "same terms".into(),
                familiar_and_new: false,
                reconsider: None,
                first: None,
                start: Instant::now(),
            };
            assert_eq!(v.choice(0), Some(indices[0]));
            assert_eq!(v.choice(1), Some(indices[1]));
            let first = v.wording();
            assert_eq!(first, "Lunch from work. same terms left. right. Pick left, right or either if indifferent.");
            v.school = true;
            assert_eq!(v.wording(), first.replace("from work", "from school"));
            v.first = v.choice(0);
            assert_eq!(v.wording(), "Lunch from school. same terms right. left. Pick left, right or either if indifferent.");
            assert_eq!(v.choice(1), v.first);
            assert_ne!(v.choice(0), v.first);
            assert_eq!(v.choice(2), None);
        }
    }
    #[test]
    fn an_unseen_record_does_not_suggest_familiarity() {
        let mut v =
            json!({"direction":"left","kind":"Restaurant","price_cents":475,"round_trip_s":30});
        assert_eq!(describe(&v, false).unwrap(), "left Restaurant");
        v["days_ago"] = json!(1);
        assert!(!describe(&v, false).unwrap().contains("yesterday"));
        v["prior"] = json!(2);
        assert!(describe(&v, false).unwrap().contains("last there yesterday"));
        v["days_ago"] = json!(3);
        assert!(describe(&v, false).unwrap().contains("last there 3 days ago"));
        v["past_closure"] = json!("A coworker mentioned the closure.");
        assert!(describe(&v, false).unwrap().contains("2 recent visit"));
        assert!(describe(&v, false).unwrap().contains("A coworker"));
        v["heard_lunch"] = json!("A bearing outside work.");
        assert!(describe(&v, false).unwrap().contains("outside work"));
        assert!(!describe(&v, true).unwrap().contains("outside work"));
    }
}
