//! The listener may consider a hypothetical response while the speaker
//! has the floor. Only a verified, completed disclosure can use it.
use super::*;

pub(super) struct Ballot {
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    labels: Vec<&'static str>,
    pub(super) meal: Option<PlaceId>,
    started: Instant,
    time: f64,
}

impl Ballot {
    pub(super) fn submit(
        worker: &WorldMindWorker, o: &mut Outings, a: Account, listener: &Citizen, time: f64,
        other: Option<(PlaceId, &'static str)>,
    ) -> Option<Self> {
        let mut labels = vec!["ask", "thanks", "sympathy"];
        let personal = if let Some((_, side)) = other {
            labels.push("share");
            format!(" You ate lunch today at the first restaurant on the {side} as you leave work. You could also tell them where you ate (share).")
        } else {
            String::new()
        };
        let n = labels.len();
        labels.rotate_left((listener.id as usize + a.day.rem_euclid(n as Day) as usize) % n);
        if !matches!(a.news, News::Closed { .. }) { return None; }
        // No private itinerary of the coworker is disclosed. The premise
        // stays conditional until playback. Only the listener knows their meal.
        let prompt = format!(
            "If your coworker mentions a lunch spot was closed, how would you respond? You're sitting together after work. \
             Your sociability is {:.0}%. Ask what happened next (ask), thank them for the warning \
             (thanks), or express sympathy (sympathy).{personal} Choose for yourself.",
            listener.personality.sociability * 100.
        );
        let payload = MindPromptPayload {
            citizen_id: listener.id, citizen_name: String::new(), submitted_at_sim_s: time,
            urgency: Urgency::Routine, trigger: "lunch_story_reaction".into(),
            system_prompt: String::new(), user_prompt: prompt.clone(), choices: None,
        };
        let owner = Arc::new(());
        let job = worker.submit_choice(payload, &labels, WALL, Arc::downgrade(&owner));
        o.log(json!({"event":"lunch_reaction_offer","time":time,"day":a.day,
            "citizen":listener.id,"guest":a.ids[0],"options":labels,
            "queued":job.is_some(),"prompt":prompt}));
        Some(Self {
            _owner: owner, reply: Mutex::new(job?), labels, meal: other.map(|m| m.0),
            started: Instant::now(), time,
        })
    }

    /// Take once at the playback boundary. A slow, revoked or abstaining
    /// ballot leaves the existing native acknowledgement in place.
    pub(super) fn take(self, time: f64) -> (&'static str, Option<&'static str>) {
        if !(0. ..=8.).contains(&(time - self.time)) || self.started.elapsed() >= WALL {
            return ("expired", None);
        }
        let reply = self.reply.into_inner().unwrap_or_else(|e| e.into_inner());
        match reply.try_recv() {
            Ok(ChoiceResult::Selected(i)) if i < self.labels.len() => ("selected", Some(self.labels[i])),
            Ok(ChoiceResult::Abstained) => ("abstained", None),
            Ok(ChoiceResult::Late) => ("late", None),
            Ok(_) => ("failed", None),
            Err(TryRecvError::Empty) => ("pending", None),
            Err(TryRecvError::Disconnected) => ("unavailable", None),
        }
    }

    #[cfg(test)]
    pub(super) fn ask_at(time: f64) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.try_send(ChoiceResult::Selected(0)).unwrap();
        Self {
            _owner: Arc::new(()), reply: Mutex::new(rx), labels: vec!["ask"],
            meal: None, started: Instant::now(), time,
        }
    }

    #[cfg(test)]
    pub(super) fn share_with(meal: PlaceId, time: f64) -> Self {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        tx.try_send(ChoiceResult::Selected(0)).unwrap();
        Self {
            _owner: Arc::new(()), reply: Mutex::new(rx), labels: vec!["share"],
            meal: Some(meal), started: Instant::now(), time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn ballot() -> (Ballot, mpsc::SyncSender<ChoiceResult>) {
        let (tx, rx) = mpsc::sync_channel(1);
        (Ballot {
            _owner: Arc::new(()), reply: Mutex::new(rx), labels: vec!["thanks", "ask", "sympathy"], meal: None,
            started: Instant::now(), time: 12.,
        }, tx)
    }

    #[test]
    fn lunch_reaction_is_bounded_and_never_waits_for_a_late_choice() {
        let (b, tx) = ballot();
        let owner = Arc::downgrade(&b._owner);
        assert_eq!(b.take(17.), ("pending", None));
        assert!(owner.upgrade().is_none());
        assert!(tx.send(ChoiceResult::Selected(1)).is_err());
        for (reply, at, result) in [
            (ChoiceResult::Selected(1), 17., ("selected", Some("ask"))),
            (ChoiceResult::Selected(0), 17., ("selected", Some("thanks"))),
            (ChoiceResult::Selected(2), 17., ("selected", Some("sympathy"))),
            (ChoiceResult::Selected(3), 17., ("failed", None)),
            (ChoiceResult::Selected(1), 21., ("expired", None)),
            (ChoiceResult::Abstained, 17., ("abstained", None)),
            (ChoiceResult::Late, 17., ("late", None)),
            (ChoiceResult::Failed, 17., ("failed", None)),
        ] {
            let (b, tx) = ballot();
            tx.send(reply).unwrap();
            assert_eq!(b.take(at), result);
        }
        let (b, tx) = ballot();
        drop(tx);
        assert_eq!(b.take(17.), ("unavailable", None));
    }
}
