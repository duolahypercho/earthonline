//! A withdrawn commitment can be replaced only by a new agreement
//! between the same two neighbors, at the original destination.
use super::*;

const SHIFT: u32 = 16 * 3600;
const STEP: u32 = 5 * 60;
const LIMIT: u32 = 90 * 60;

impl Competition {
    fn conflict(&self, life: &LifeSim, now: u32, until: u32) -> Result<usize> {
        ensure!(self.last <= now, "late shift notice");
        self.verify_shift(life, now, until)
    }
    pub(super) fn verify_shift(&self, life: &LifeSim, now: u32, until: u32) -> Result<usize> {
        self.check(life)?;
        let m = &self.result;
        let i = m.selected.context("no accepted invitation")?;
        ensure!(
            i < 2 && m.sent[i] && !self.blocked && self.next == 3,
            "invalid commitment"
        );
        let original = m.starts[i];
        ensure!(
            now < original
                && SHIFT <= original
                && until >= original
                && until > SHIFT
                && until < 86400
                && until % 60 == 0,
            "invalid disruption time"
        );
        let guest = life
            .citizens
            .iter()
            .find(|c| c.id == m.guest)
            .context("missing guest")?;
        let workplace = life
            .places
            .get(guest.work_place)
            .context("missing workplace")?;
        ensure!(
            workplace.kind == PlaceKind::Workplace
                && guest.schedule.windows(2).any(|pair| {
                    let duty = pair[0];
                    duty.place_kind == PlaceKind::Workplace
                        && duty.place_id == guest.work_place
                        && !duty.is_cashier_shift
                        && !duty.is_dog_walk
                        && transition(duty) == SHIFT
                        && transition(pair[1]) == until
                }),
            "missing revised shift"
        );
        ensure!(
            venues::host_feasible(life, m.hosts[i], m.venues[i], original)
                && !venues::feasible(life, m.hosts[i], m.guest, m.venues[i], original),
            "original plan was not displaced by the guest's shift"
        );
        Ok(i)
    }

    /// The caller has removed the original booking from both timetables.
    /// Keep the first choice in history, even if both neighbors later cancel.
    pub fn disrupt(&mut self, life: &LifeSim, now: u32, until: u32) -> Result<()> {
        let result = self.begin_repair(life, now, until);
        self.cancel_on_error(result)
    }

    fn begin_repair(&mut self, life: &LifeSim, now: u32, until: u32) -> Result<()> {
        ensure!(
            self.complete()
                && !self.repairing
                && self.pending.is_none()
                && self.result.change.is_none(),
            "no outstanding commitment to revise"
        );
        let i = self.conflict(life, now, until)?;
        let m = &self.result;
        let decision = self.decisions.last().context("missing acceptance")?;
        ensure!(
            decision["role"] == "reply"
                && decision["id"] == m.guest
                && decision["choice"] == LABELS[i]
                && decision["done"]
                    .as_u64()
                    .is_some_and(|done| done <= u64::from(self.last) && done < u64::from(now)),
            "acceptance must precede the shift notice"
        );
        let later = (until + STEP..=until + LIMIT)
            .step_by(STEP as usize)
            .find(|&start| venues::feasible(life, m.hosts[i], m.guest, m.venues[i], start));
        let host = m.hosts[i];
        self.last = now;
        self.repairing = later.is_some();
        self.result.change = Some(reunions::Change {
            announced: now,
            until,
            later,
            host: if later.is_some() {
                String::new()
            } else {
                "no_slot".into()
            },
            guest: None,
        });
        if later.is_none() {
            self.decisions.push(json!({
                "id":host, "role":"repair", "choice":"no_slot", "source":"calendar",
                "prompt":"", "s":now, "done":now, "steps":0, "ms":0., "offered":[]
            }));
        }
        Ok(())
    }

    fn repair_prompt(&self, i: usize) -> Result<(u32, String, Vec<&'static str>)> {
        let m = &self.result;
        let change = m.change.as_ref().context("missing change")?;
        let later = time(change.later.context("missing alternative")?);
        let original = time(m.starts[i]);
        let activity = ACTIVITY[i];
        let host = m.hosts[i];
        let guest = m.guest;
        if change.host.is_empty() {
            Ok((
                host,
                format!(
                    "Neighbor {guest} accepted your invitation for {activity} at {original}. Their shift now runs until {}, so that visit is canceled. You are both free for the same 45-minute outing at {later}. Choose later to suggest that time, or cancel to end the plan.",
                    time(change.until)
                ),
                vec!["later", "cancel"],
            ))
        } else {
            ensure!(
                change.host == "later" && change.guest.is_none(),
                "unexpected confirmation"
            );
            Ok((
                guest,
                format!(
                    "Your shift now runs until {}, so your plan with neighbor {host} for {activity} at {original} was canceled. {host} suggests the same 45-minute outing at {later}. You have time for it. Choose yes to accept this new time, or no to decline.",
                    time(change.until)
                ),
                vec!["yes", "no"],
            ))
        }
    }

    pub(super) fn repair_turn(&mut self, life: &LifeSim, now: u32) -> Result<()> {
        let change = self.result.change.as_ref().context("missing change")?;
        let i = self.conflict(life, now, change.until)?;
        let m = &self.result;
        ensure!(
            self.repairing
                && venues::feasible(
                    life,
                    m.hosts[i],
                    m.guest,
                    m.venues[i],
                    change.later.context("missing alternative")?
                ),
            "alternative no longer feasible"
        );
        let (who, prompt, labels) = self.repair_prompt(i)?;
        let (choice, source, prompt, at, ms) = if self.policy == Policy::Rules {
            ensure!(self.pending.is_none(), "unexpected pending reply");
            (labels[0], "rules", String::new(), now, 0.)
        } else if let Some(turn) = self.pending.as_ref() {
            ensure!(
                turn.who == who
                    && turn.at <= now
                    && turn.labels == labels
                    && turn.reply.prompt == prompt
                    && turn.reply.sent.elapsed() < Duration::from_secs(22),
                "stale repair reply"
            );
            let choice = match turn.reply.rx.try_recv() {
                Err(TryRecvError::Empty) => {
                    self.last = now;
                    return Ok(());
                }
                Ok(ChoiceResult::Selected(index)) => {
                    *labels.get(index).context("invalid repair choice")?
                }
                Ok(ChoiceResult::Abstained) => "abstain",
                _ => anyhow::bail!("expired or invalid repair reply"),
            };
            let at = turn.at;
            let ms = turn.reply.sent.elapsed().as_secs_f64() * 1000.;
            self.pending = None;
            (choice, "model", prompt, at, ms)
        } else {
            self.ask(life, who, now, prompt, labels)?;
            self.last = now;
            return Ok(());
        };
        let change = self.result.change.as_mut().context("missing change")?;
        let role = if change.host.is_empty() {
            change.host = choice.into();
            self.repairing = choice == "later";
            "repair"
        } else {
            change.guest = Some(choice.into());
            self.repairing = false;
            "confirm"
        };
        self.last = now;
        self.decisions.push(json!({
            "id":who, "role":role, "choice":choice, "source":source, "prompt":prompt,
            "s":at, "done":now, "steps":now-at, "ms":ms, "offered":labels
        }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    const NOTICE: u32 = 15 * 3600;
    const UNTIL: u32 = 17 * 3600;

    fn accepted(until: u32) -> (LifeSim, Competition) {
        let (mut life, mut q) = super::super::tests::competition();
        q.policy = Policy::Rules;
        for now in q.start..q.start + 3 {
            q.advance(&life, now).unwrap();
        }
        assert_eq!(q.result.selected, Some(0));
        let c = &mut life.citizens[2];
        let home = c.schedule[0];
        c.schedule.extend([
            ScheduleBlock {
                start_hour: 16.,
                place_id: c.work_place,
                place_kind: PlaceKind::Workplace,
                ..home
            },
            ScheduleBlock {
                start_hour: f64::from(until) / 3600.,
                ..home
            },
        ]);
        (life, q)
    }

    #[test]
    fn rescheduling_requires_two_turns_and_keeps_the_original_venue() {
        let (life, mut q) = accepted(UNTIL);
        let original = q.result.starts;
        q.disrupt(&life, NOTICE, UNTIL).unwrap();
        assert!(!q.complete());
        assert_eq!(q.result.active_start(), None);
        let later = q.result.change.as_ref().unwrap().later.unwrap();
        assert!(later >= UNTIL + STEP && later <= UNTIL + LIMIT);
        assert_eq!((later - UNTIL) % STEP, 0);
        q.advance(&life, NOTICE + 1).unwrap();
        assert!(!q.complete());
        assert_eq!(q.result.active_start(), None);
        q.advance(&life, NOTICE + 2).unwrap();
        assert!(q.complete());
        assert_eq!(q.result.starts, original);
        assert_eq!(q.result.active_start(), Some(later));
        assert_eq!(q.decisions[3]["choice"], "later");
        assert_eq!(q.decisions[4]["choice"], "yes");
        assert_eq!(q.decisions[4]["id"], q.result.guest);
    }

    #[test]
    fn no_slot_is_a_calendar_outcome_and_cannot_be_reopened() {
        let until = 21 * 3600 + 30 * 60;
        let (life, mut q) = accepted(until);
        q.disrupt(&life, NOTICE, until).unwrap();
        assert!(q.complete());
        assert_eq!(q.result.active_start(), None);
        assert_eq!(q.decisions[3]["source"], "calendar");
        assert_eq!(q.decisions[3]["choice"], "no_slot");
        assert!(q.disrupt(&life, NOTICE + 1, until).is_err());
    }

    #[test]
    fn a_shift_must_match_the_notice_and_follow_the_acceptance() {
        let (life, mut q) = accepted(UNTIL);
        assert!(q.disrupt(&life, NOTICE, UNTIL + STEP).is_err());
        let (life, mut q) = accepted(UNTIL);
        assert!(q.disrupt(&life, q.last, UNTIL).is_err());
        let (life, mut q) = accepted(UNTIL);
        assert!(q.disrupt(&life, q.result.starts[0], UNTIL).is_err());
    }

    fn submit(q: &mut Competition, at: u32) -> mpsc::Sender<ChoiceResult> {
        let (who, prompt, labels) = q.repair_prompt(0).unwrap();
        assert!(!prompt.contains("dinner"));
        let (tx, rx) = mpsc::channel();
        q.pending = Some(Turn {
            who,
            at,
            labels,
            reply: Question {
                _owner: Arc::new(()),
                rx,
                sent: Instant::now(),
                prompt,
            },
        });
        tx
    }

    #[test]
    fn either_resident_can_decline_without_reopening_a_different_invitation() {
        for later in [false, true] {
            let (life, mut q) = accepted(UNTIL);
            q.policy = Policy::Model;
            q.disrupt(&life, NOTICE, UNTIL).unwrap();
            submit(&mut q, NOTICE)
                .send(ChoiceResult::Selected(usize::from(!later)))
                .unwrap();
            q.advance(&life, NOTICE + 1).unwrap();
            if later {
                assert!(!q.complete());
                submit(&mut q, NOTICE + 1)
                    .send(ChoiceResult::Selected(1))
                    .unwrap();
                q.advance(&life, NOTICE + 2).unwrap();
            }
            assert!(q.complete());
            assert_eq!(q.result.active_start(), None);
            assert_eq!(
                q.decisions.last().unwrap()["choice"],
                if later { "no" } else { "cancel" }
            );
        }
    }

    #[test]
    fn an_invalid_reply_or_late_confirmation_closes_the_exchange() {
        for (choice, at) in [
            (ChoiceResult::Selected(2), NOTICE + 1),
            (ChoiceResult::Selected(0), 59400),
        ] {
            let (life, mut q) = accepted(UNTIL);
            q.policy = Policy::Model;
            q.disrupt(&life, NOTICE, UNTIL).unwrap();
            submit(&mut q, NOTICE).send(choice).unwrap();
            assert!(q.advance(&life, at).is_err());
            assert!(q.closed && !q.pending());
            assert_eq!(q.result.active_start(), None);
        }
    }

    #[test]
    fn no_longer_present_shift_prevents_persisting_the_wrong_reason() {
        let (mut life, mut q) = accepted(UNTIL);
        q.disrupt(&life, NOTICE, UNTIL).unwrap();
        q.advance(&life, NOTICE + 1).unwrap();
        q.advance(&life, NOTICE + 2).unwrap();
        assert!(q.booking(&life).unwrap().is_some());
        life.citizens[2].schedule.truncate(1);
        assert!(q.booking(&life).is_err());
        assert!(q.finish(&mut life, 0).is_err());
    }

    #[test]
    fn either_side_can_abstain_and_preserve_the_interrupted_outing() {
        for guest in [false, true] {
            let (mut life, mut q) = accepted(UNTIL);
            q.policy = Policy::Model;
            q.disrupt(&life, NOTICE, UNTIL).unwrap();
            if guest {
                submit(&mut q, NOTICE)
                    .send(ChoiceResult::Selected(0))
                    .unwrap();
                q.advance(&life, NOTICE + 1).unwrap();
            }
            submit(&mut q, NOTICE + 1)
                .send(ChoiceResult::Abstained)
                .unwrap();
            q.advance(&life, NOTICE + 2).unwrap();
            assert!(q.complete() && q.booking(&life).unwrap().is_none());
            assert_eq!(q.decisions.last().unwrap()["choice"], "abstain");
            assert!(describe(&[q.result.clone()], q.result.guest, None, true).contains("no reply"));
            q.finish(&mut life, 0).unwrap();
        }
    }

    #[test]
    fn an_in_flight_reply_cannot_rebook_after_another_conflict() {
        let (mut life, mut q) = accepted(UNTIL);
        q.policy = Policy::Model;
        q.disrupt(&life, NOTICE, UNTIL).unwrap();
        let tx = submit(&mut q, NOTICE);
        q.advance(&life, NOTICE + 1).unwrap();
        assert!(q.pending());
        tx.send(ChoiceResult::Selected(0)).unwrap();
        life.citizens[2].schedule[2].is_dog_walk = true;
        assert!(q.advance(&life, NOTICE + 2).is_err());
        assert!(!q.pending() && q.closed);
        assert_eq!(q.result.active_start(), None);
    }
}
