//! One invitation, at most one counteroffer, and explicit consent for one
//! exact interval. The caller owns the clock, eligibility and model requests.
use super::super::*;
use super::discovery::{Opportunity, Window};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    Invite,
    Reply(usize),
    ConfirmHost,
    ConfirmGuest(usize),
    Agreed,
    Closed(&'static str),
}

#[derive(Clone, Copy, Debug)]
struct Member {
    id: CitizenId,
    departure: u32,
    active: bool,
}

#[derive(Clone, Debug)]
pub(super) struct Ballot {
    members: Vec<Member>,
    place: PlaceId,
    early: Window,
    late: Option<Window>,
    proposed: Option<Window>,
    turn: Turn,
}

fn clock(s: u32) -> String {
    format!("{:02}:{:02}", s / 3600, s / 60 % 60)
}

impl Ballot {
    pub(super) fn new(op: &Opportunity) -> Option<Self> {
        Self::from_parts(op.host, op.place, &op.members, &op.departures, &op.windows)
    }

    fn from_parts(
        host: CitizenId,
        place: PlaceId,
        members: &[CitizenId],
        departures: &[u32],
        windows: &[Window],
    ) -> Option<Self> {
        if !(2..=LIMIT).contains(&members.len())
            || members.first() != Some(&host)
            || members.len() != departures.len()
            || members
                .iter()
                .enumerate()
                .any(|(i, id)| members[..i].contains(id))
            || windows.iter().any(|w| w.start >= w.end || w.end > 86400)
            || windows.windows(2).any(|w| w[0].start >= w[1].start)
        {
            return None;
        }
        let early = *windows.first()?;
        if departures.iter().any(|&lead| lead > early.start) {
            return None;
        }
        // Avoid presenting adjacent five-minute slots as a large difference.
        // If time is tight, the latest feasible slot is the only alternative.
        let late = windows
            .iter()
            .copied()
            .find(|w| w.start >= early.start + 1800)
            .or_else(|| windows.last().copied().filter(|w| *w != early));
        let members = members
            .iter()
            .zip(departures)
            .take(3)
            .map(|(&id, &departure)| Member {
                id,
                departure,
                active: true,
            })
            .collect();
        Some(Self {
            members,
            place,
            early,
            late,
            proposed: None,
            turn: Turn::Invite,
        })
    }

    fn speaker(&self) -> Option<usize> {
        match self.turn {
            Turn::Invite | Turn::ConfirmHost => Some(0),
            Turn::Reply(i) | Turn::ConfirmGuest(i) => Some(i),
            Turn::Agreed | Turn::Closed(_) => None,
        }
    }

    pub(super) fn ask(&self) -> Option<(CitizenId, Vec<&'static str>)> {
        let i = self.speaker()?;
        let labels = match self.turn {
            Turn::Invite if self.late.is_some() => vec!["early", "late", "pass"],
            Turn::Invite => vec!["early", "pass"],
            Turn::Reply(_) if self.late.is_some() => vec!["yes", "no", "change"],
            _ => vec!["yes", "no"],
        };
        Some((self.members[i].id, labels))
    }

    fn other_time(&self) -> Option<Window> {
        if self.proposed == Some(self.early) {
            self.late
        } else {
            Some(self.early)
        }
    }

    fn advance(&mut self, after: usize, changed: bool) {
        let next = (after + 1..self.members.len()).find(|&i| self.members[i].active);
        self.turn = match next {
            Some(i) if changed => Turn::ConfirmGuest(i),
            Some(i) => Turn::Reply(i),
            None if self.members[1..].iter().any(|m| m.active) => Turn::Agreed,
            None => Turn::Closed("no_guests"),
        };
    }

    /// The worker can explicitly abstain. A missing, stale or unoffered
    /// answer never moves the ballot. A counter resets every active vote,
    /// including the requester's, and cannot reopen a previous refusal.
    pub(super) fn answer(&mut self, cid: CitizenId, choice: &str) -> bool {
        let Some((speaker, offered)) = self.ask() else {
            return false;
        };
        if cid != speaker || (choice != "abstain" && !offered.contains(&choice)) {
            return false;
        }
        match self.turn {
            Turn::Invite => match choice {
                "pass" => self.turn = Turn::Closed("host_pass"),
                "abstain" => self.turn = Turn::Closed("host_abstain"),
                _ => {
                    self.proposed = if choice == "early" {
                        Some(self.early)
                    } else {
                        self.late
                    };
                    self.advance(0, false);
                }
            },
            Turn::Reply(_) if choice == "change" => {
                self.proposed = self.other_time();
                self.turn = Turn::ConfirmHost;
            }
            Turn::ConfirmHost if choice != "yes" => {
                self.turn = Turn::Closed(if choice == "abstain" {
                    "host_abstain"
                } else {
                    "host_declined_change"
                });
            }
            Turn::ConfirmHost => self.advance(0, true),
            Turn::Reply(i) | Turn::ConfirmGuest(i) => {
                self.members[i].active = choice == "yes";
                self.advance(i, matches!(self.turn, Turn::ConfirmGuest(_)));
            }
            Turn::Agreed | Turn::Closed(_) => return false,
        }
        true
    }

    pub(super) fn resolve(&self) -> Option<(Window, Vec<CitizenId>)> {
        if self.turn != Turn::Agreed {
            return None;
        }
        Some((
            self.proposed?,
            self.members
                .iter()
                .filter(|m| m.active)
                .map(|m| m.id)
                .collect(),
        ))
    }

    pub(super) fn outcome(&self) -> &'static str {
        match self.turn {
            Turn::Agreed => "agreed",
            Turn::Closed(reason) => reason,
            _ => "pending",
        }
    }

    /// Retain the last actual proposal for receipts, even after rejection.
    pub(super) fn when(&self) -> Option<Window> {
        self.proposed
    }

    pub(super) fn prompt(&self, life: &LifeSim, destination: PlaceId, history: &str) -> String {
        let Some(i) = self.speaker() else {
            return String::new();
        };
        let me = self.members[i];
        let Some(c) = life.citizens.iter().find(|c| c.id == me.id) else {
            return String::new();
        };
        let Some(target) = life.places.get(destination) else {
            return String::new();
        };
        let Some(source) = life.places.get(self.place) else {
            return String::new();
        };
        let peers = self
            .members
            .iter()
            .filter(|m| m.active && m.id != me.id)
            .map(|m| format!("resident {}", m.id))
            .collect::<Vec<_>>()
            .join(" and ");
        let mut prompt = format!(
            "You are resident {}. Today you spent at least five minutes near {peers} at the {:?}. You could meet at the neighborhood {:?} (place {destination}) after going home. Your sociability is {:.0}%.",
            me.id,
            source.kind,
            target.kind,
            c.personality.sociability * 100.
        );
        if let Some(d) = life
            .daily_drives(me.id)
            .or_else(|| life.citizen_drives(me.id))
        {
            prompt.push_str(&format!(
                " Right now your energy is {:.0}%, hunger {:.0}% and stress {:.0}%.",
                d.energy * 100.,
                d.hunger * 100.,
                d.stress * 100.
            ));
        }
        let history = history.trim().chars().take(320).collect::<String>();
        if !history.is_empty() {
            prompt.push_str(" Your past experience: ");
            prompt.push_str(&history);
        }
        let interval = |w: Window| {
            format!(
                "{}–{} (leave home at {})",
                clock(w.start),
                clock(w.end),
                clock(w.start - me.departure)
            )
        };
        match self.turn {
            Turn::Invite => {
                prompt.push_str(&format!(
                    " Choose early to invite them for {}",
                    interval(self.early)
                ));
                if let Some(late) = self.late {
                    prompt.push_str(&format!(" or late at {}", interval(late)));
                }
                prompt.push_str(", or choose pass to keep your evening free.");
            }
            Turn::Reply(_) => {
                prompt.push_str(&format!(
                    " Resident {} invites you for {}. Choose yes to join, no to decline",
                    self.members[0].id,
                    interval(self.proposed.unwrap())
                ));
                if self.late.is_some() {
                    prompt.push_str(&format!(
                        ", or change to request {} instead",
                        interval(self.other_time().unwrap())
                    ));
                }
                prompt.push('.');
            }
            Turn::ConfirmHost | Turn::ConfirmGuest(_) => {
                prompt.push_str(&format!(
                    " The proposed time changed to {}. Please decide again. Choose yes to agree or no to decline.",
                    interval(self.proposed.unwrap())
                ));
            }
            Turn::Agreed | Turn::Closed(_) => {}
        }
        prompt.push_str(" Choose according to your own preferences, or abstain.");
        prompt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EARLY: Window = Window {
        start: 64800,
        end: 65700,
    };
    const LATE: Window = Window {
        start: 66600,
        end: 67500,
    };

    fn ballot() -> Ballot {
        Ballot::from_parts(17, 41, &[17, 3, 99], &[90, 60, 45], &[EARLY, LATE]).unwrap()
    }

    #[test]
    fn stale_and_invalid_answers_leave_the_turn_and_time_unchanged() {
        let mut b = ballot();
        assert_eq!(b.ask(), Some((17, vec!["early", "late", "pass"])));
        assert!(!b.answer(3, "early"));
        assert!(!b.answer(17, "yes"));
        assert!(b.when().is_none() && b.resolve().is_none());
        assert!(b.answer(17, "late"));
        assert_eq!(b.when(), Some(LATE));
        assert!(!b.answer(17, "pass"));
        assert!(!b.answer(3, "YES"));
        assert!(b.answer(3, "yes"));
        assert!(b.resolve().is_none());
        assert!(b.answer(99, "no"));
        assert_eq!(b.resolve(), Some((LATE, vec![17, 3])));
        assert!(!b.answer(99, "yes"));
        assert_eq!(b.outcome(), "agreed");
        assert!(b.ask().is_none());
    }

    #[test]
    fn a_counter_requires_fresh_consent_even_from_the_requester() {
        let mut b = ballot();
        assert!(b.answer(17, "early"));
        assert!(b.answer(3, "yes"));
        assert!(b.answer(99, "change"));
        assert_eq!(b.when(), Some(LATE));
        for id in [17, 3, 99] {
            assert_eq!(b.ask(), Some((id, vec!["yes", "no"])));
            assert!(!b.answer(id, "change"));
            assert!(b.resolve().is_none());
            assert!(b.answer(id, "yes"));
        }
        assert_eq!(b.resolve(), Some((LATE, vec![17, 3, 99])));
    }

    #[test]
    fn a_counter_does_not_reopen_a_decline_or_bypass_a_host_veto() {
        let mut b = ballot();
        assert!(b.answer(17, "late"));
        assert!(b.answer(3, "no"));
        assert!(b.answer(99, "change"));
        let mut veto = b.clone();
        assert!(veto.answer(17, "no"));
        assert_eq!(veto.outcome(), "host_declined_change");
        assert_eq!(veto.when(), Some(EARLY));
        assert!(veto.resolve().is_none() && veto.ask().is_none());
        assert!(b.answer(17, "yes"));
        assert_eq!(b.ask().unwrap().0, 99);
        assert!(b.answer(99, "yes"));
        assert_eq!(b.resolve(), Some((EARLY, vec![17, 99])));
    }

    #[test]
    fn solitary_windows_abstentions_and_passes_never_force_a_reply() {
        let mut b = Ballot::from_parts(17, 41, &[17, 3], &[90, 60], &[EARLY]).unwrap();
        assert_eq!(b.ask(), Some((17, vec!["early", "pass"])));
        assert!(!b.answer(17, "late"));
        let mut skip = b.clone();
        assert!(skip.answer(17, "pass"));
        assert_eq!(skip.outcome(), "host_pass");
        assert!(skip.when().is_none() && skip.resolve().is_none());
        assert!(b.answer(17, "early"));
        assert!(!b.answer(3, "change"));
        assert!(b.answer(3, "abstain"));
        assert_eq!(b.outcome(), "no_guests");
        assert!(b.resolve().is_none() && b.ask().is_none());
    }

    #[test]
    fn only_three_distinct_members_can_participate() {
        let mut b = Ballot::from_parts(17, 41, &[17, 3, 99, 42], &[90; 4], &[EARLY]).unwrap();
        for (id, vote) in [(17, "early"), (3, "yes"), (99, "yes")] {
            assert!(b.answer(id, vote));
        }
        assert_eq!(b.resolve(), Some((EARLY, vec![17, 3, 99])));
        assert!(Ballot::from_parts(17, 41, &[17, 17], &[90; 2], &[EARLY]).is_none());
        assert!(Ballot::from_parts(17, 41, &[17, 3], &[90; 2], &[]).is_none());
    }
}
