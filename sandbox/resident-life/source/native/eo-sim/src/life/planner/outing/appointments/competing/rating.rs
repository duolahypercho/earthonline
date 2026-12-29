//! When two trips fit, the resident evaluates each in isolation. A stable
//! tie draw uses guest and day, never the order the offers were processed.
use super::*;

pub(super) const SCALE: [&str; 3] = ["eager", "open", "pass"];

fn pick(seed: u32, m: &Meeting, scores: [u8; 2]) -> (Option<usize>, bool) {
    match scores {
        [0, 0] => (None, false),
        [a, b] if a != b => (Some(usize::from(b > a)), false),
        _ => {
            let x = seed ^ m.guest.wrapping_mul(0x9e3779b9) ^ m.day.wrapping_mul(0x85ebca6b);
            let x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
            let x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
            let higher = (x ^ (x >> 16)) & 1 != 0;
            (Some(usize::from((m.hosts[1] > m.hosts[0]) == higher)), true)
        }
    }
}

impl Competition {
    fn rating_prompt(&self, i: usize) -> String {
        let m = &self.result;
        let pref = if self.view == GuestView::Neutral {
            ""
        } else {
            preference(self.social[2])
        };
        let recall = self.recall(m.guest, Some(m.hosts[i]));
        format!(
            "You are a delivery driver planning your time after work. {pref} {recall} Neighbor {} invited you to {}. You can leave at {} for 45 minutes. How much would you like this outing compared with keeping your own plans? Pick eager if you really want to go, open if happy to go, or pass if you would prefer your own plans.",
            m.hosts[i],
            ACTIVITY[i],
            time(m.starts[i])
        )
    }
    pub(super) fn advance_rating(&mut self, life: &LifeSim, now: u32) -> Result<()> {
        self.guard_turn(life, now, false)?;
        self.last = now;
        let order = if self.view == GuestView::Reverse {
            [1, 0]
        } else {
            [0, 1]
        };
        let i = order
            .into_iter()
            .find(|&k| self.ratings[k].is_none())
            .context("no unscored offer")?;
        let Some(turn) = &self.pending else {
            ensure!(
                self.feasible(life) == [true, true],
                "offers changed during ratings"
            );
            return self.ask(
                life,
                self.result.guest,
                now,
                self.rating_prompt(i),
                SCALE.to_vec(),
            );
        };
        let (choice, score) = match turn.reply.rx.try_recv() {
            Err(TryRecvError::Empty) => return Ok(()),
            Ok(ChoiceResult::Selected(j)) if j < SCALE.len() => (SCALE[j], 2 - j as u8),
            Ok(ChoiceResult::Abstained) => ("abstain", 0),
            _ => anyhow::bail!("invalid or late rating"),
        };
        let turn = self.pending.take().unwrap();
        ensure!(
            turn.who == self.result.guest
                && turn.reply.prompt == self.rating_prompt(i)
                && turn.labels == SCALE
                && self.feasible(life) == [true, true],
            "stale rating"
        );
        self.ratings[i] = Some(score);
        self.decisions.push(json!({"id":turn.who,"source":"model","slot":i,"role":"rate",
          "prompt":turn.reply.prompt,"offered":SCALE,"choice":choice,"s":turn.at,"done":now,"steps":now-turn.at,
          "ms":turn.reply.sent.elapsed().as_secs_f64()*1000.}));
        if let [Some(a), Some(b)] = self.ratings {
            let (winner, tie) = pick(life.seed, &self.result, [a, b]);
            let choice = winner.map_or("solo", |k| LABELS[k]);
            self.record(
                life,
                choice,
                String::new(),
                vec![LABELS[0], LABELS[1], "solo"],
                "resolve",
                now,
                now,
                0.,
            );
            let receipt = self.decisions.last_mut().unwrap();
            receipt["tie"] = json!(tie);
            receipt["scores"] = json!([a, b]);
        }
        Ok(())
    }

    /// Controlled trial with two rule-generated offers, then a real guest.
    pub fn guest_after_fixed_offers(&mut self, life: &LifeSim, now: u32) -> Result<()> {
        self.guard_turn(life, now, false)?;
        ensure!(
            self.policy == Policy::Rules
                && self.next == 2
                && self.result.sent == [true, true]
                && self.decisions.iter().all(|d| d["source"] == "rules")
                && !self.pending(),
            "not a fixed pair"
        );
        self.policy = Policy::Model;
        self.last = now;
        Ok(())
    }

    /// Revisit an already accepted historical invitation to study a later
    /// interruption. The archived choice is never counted as a new model turn.
    pub fn replay_acceptance(&mut self, life: &LifeSim, record: &Value, now: u32) -> Result<()> {
        let result = self.acceptance_inner(life, record, now);
        self.cancel_on_error(result)
    }
    fn acceptance_inner(&mut self, life: &LifeSim, d: &Value, now: u32) -> Result<()> {
        self.guard_turn(life, now, false)?;
        ensure!(
            self.next == 2
                && self.policy == Policy::Model
                && self.view == GuestView::Full
                && !self.pending()
                && self.decisions.len() == 2
                && self.decisions.iter().all(|v| v["source"] == "recorded"),
            "unmatched hosts"
        );
        let (prompt, labels) = self.question(life);
        let choice = d["choice"].as_str().context("no accepted choice")?;
        let s = d["s"].as_u64().context("no original clock")?;
        ensure!(
            d["role"] == "reply"
                && d["source"] == "model"
                && d["id"] == self.result.guest
                && s >= self.last as u64
                && s <= now as u64
                && d["done"] == now
                && d["steps"] == now as u64 - s
                && d["prompt"] == prompt
                && d["offered"] == json!(labels)
                && LABELS.contains(&choice)
                && labels.contains(&choice),
            "archived reply no longer matches"
        );
        self.record(life, choice, prompt, labels, "recorded", s as u32, now, 0.);
        self.last = now;
        Ok(())
    }

    /// Matched, explicitly rule-driven response to the archived agreement.
    pub fn disrupt_with_rules(&mut self, life: &LifeSim, now: u32, until: u32) -> Result<()> {
        ensure!(
            self.complete()
                && self
                    .decisions
                    .last()
                    .is_some_and(|d| d["source"] == "recorded"),
            "expected a recorded agreement"
        );
        self.policy = Policy::Rules;
        self.disrupt(life, now, until)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::competition;
    use super::*;
    #[test]
    fn queued_rating_cannot_cross_the_response_deadline() {
        let (life, mut q) = competition();
        q.result.sent = [true, true];
        q.next = 2;
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(ChoiceResult::Selected(0)).unwrap();
        q.pending = Some(Turn {
            who: q.result.guest,
            at: q.start,
            labels: SCALE.to_vec(),
            reply: Question {
                _owner: Arc::new(()),
                rx,
                sent: Instant::now() - Duration::from_secs(23),
                prompt: q.rating_prompt(0),
            },
        });
        assert!(q.advance(&life, q.start + 1).is_err());
        assert!(q.closed && !q.pending() && q.ratings == [None, None]);
    }

    #[test]
    fn matching_scores_and_reversed_residents_agree_in_every_case() {
        let (_, q) = competition();
        let m = &q.result;
        let mut flipped = m.clone();
        flipped.hosts.reverse();
        let mut wins = [0; 2];
        for seed in 0..64 {
            for a in 0..=2 {
                for b in 0..=2 {
                    let (j, tie) = pick(seed, m, [a, b]);
                    assert_eq!(tie, a == b && a != 0);
                    let (k, _) = pick(seed, &flipped, [b, a]);
                    assert_eq!(j.map(|i| m.hosts[i]), k.map(|i| flipped.hosts[i]));
                    if let Some(i) = j {
                        assert_eq!([a, b][i], a.max(b));
                        if tie {
                            wins[i] += 1
                        }
                    } else {
                        assert_eq!(a + b, 0);
                    }
                }
            }
        }
        assert!(wins.iter().all(|&n| n > 0));
    }

    #[test]
    fn hidden_changes_leave_only_the_shared_outcome() {
        let (_, mut q) = competition();
        let mut m = q.result.clone();
        m.sent = [true, true];
        m.selected = Some(0);
        m.change = Some(reunions::Change {
            announced: 46800,
            until: 59700,
            later: Some(61200),
            host: "later".into(),
            guest: Some("no".into()),
        });
        q.prior.push(m.clone());
        let a = q.rating_prompt(0);
        assert!(a.contains("Your shift") && a.contains("declined") && !a.contains("restaurant"));
        assert!(!q.rating_prompt(1).contains("Your shift"));
        assert!(!q.recall(m.hosts[1], None).contains("shift"));
        q.view = GuestView::Reverse;
        assert_eq!(q.rating_prompt(0), a);
        q.view = GuestView::WithoutChange;
        assert!(
            !q.rating_prompt(0).contains("Your shift")
                && q.rating_prompt(0).contains("did not spend time")
        );
    }
}
