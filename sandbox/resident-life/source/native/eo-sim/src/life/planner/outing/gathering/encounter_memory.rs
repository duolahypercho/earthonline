//! Short-lived, pair-private context for a later invitation. This is not
//! a relationship edge, a visit, a booking, or a reason to create an offer.
//! The caller validates public presence and delivery before recording.

use super::{Citizen, Day, LifeSim, Resident};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
type Time = (Day, f64);

// The existing calendar permits a starting day of -1.
pub(super) fn stamp(day: Day, hour: f64) -> f64 {
    (day as f64 + 1.) * KEEP_SECONDS + hour.rem_euclid(24.) * 3600.
}

const MAX_PAIRS: usize = 64;
const KEEP_SECONDS: f64 = 24. * 3600.;
const MAX_REPLY_GAP: f64 = 30.;
const REMINDER: &str = "You spoke briefly with this person earlier. ";

/// Bind both actors to their live identities, not their roster indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Person {
    pub id: u32,
    pub walker: u32,
    pub household: u32,
    pub home: u32,
    pub work: u32,
}

impl From<&Citizen> for Person {
    fn from(c: &Citizen) -> Self {
        Self {
            id: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: c.home_place,
            work: c.work_place,
        }
    }
}

/// One completed, uninterrupted, spontaneous public exchange. Both
/// directions must be confirmed by the dialogue owner, not merely queued.
#[derive(Clone, Copy)]
pub(super) struct Turn {
    pub speaker: Person,
    pub listener: Person,
    pub started: f64,
    pub finished: f64,
}

#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Entry {
    pair: [Person; 2],
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    heard: f64,
    used: bool,
}

#[derive(Default)]
pub(in crate::life::planner::outing) struct EncounterMemory {
    clock: Option<(u32, f64)>,
    entries: VecDeque<Entry>,
}

impl EncounterMemory {
    pub(in crate::life::planner::outing) fn snapshot(
        &self,
        calendar: Option<Time>,
    ) -> Result<Vec<Entry>> {
        if self.entries.is_empty() {
            return Ok(Vec::new());
        }
        let (day, hour) =
            calendar.ok_or_else(|| anyhow::anyhow!("no calendar for passing conversations"))?;
        let now = stamp(day, hour);
        ensure!(
            self.entries.iter().all(|e| e.heard <= now),
            "future passing conversation"
        );
        Ok(self
            .entries
            .iter()
            .copied()
            .filter(|e| now - e.heard < KEEP_SECONDS)
            .collect())
    }

    pub(in crate::life::planner::outing) fn restore(
        life: &LifeSim,
        residents: &[Resident],
        calendar: Option<Time>,
        entries: Vec<Entry>,
    ) -> Result<Self> {
        if entries.is_empty() {
            return Ok(Self::default());
        }
        ensure!(entries.len() <= MAX_PAIRS, "too many neighbor reminders");
        let (day, hour) = calendar.ok_or_else(|| anyhow::anyhow!("undated neighbor reminder"))?;
        let now = stamp(day, hour);
        let mut prior = None;
        for (i, entry) in entries.iter().enumerate() {
            let [a, b] = entry.pair;
            ensure!(
                a.id < b.id
                    && a.walker != b.walker
                    && a.household != b.household
                    && a.home != b.home
                    && super::passing::members(life, residents, &[a.id, b.id]) == Some(entry.pair)
                    && !entries[..i].iter().any(|other| other.pair == entry.pair)
                    && entry.heard >= 0.
                    && (0. ..KEEP_SECONDS).contains(&(now - entry.heard))
                    && prior.is_none_or(|prev| prev <= entry.heard),
                "invalid neighbor identity or encounter date"
            );
            prior = Some(entry.heard);
        }
        Ok(Self {
            clock: Some((life.seed, now)),
            entries: entries.into(),
        })
    }

    /// Advance at observation and lookup, never on a per-citizen tick.
    /// Also call on history policy changes and when replacing the catalog.
    pub(super) fn advance(&mut self, seed: u32, now: f64, history: bool) -> bool {
        if !history || !now.is_finite() || now < 0. {
            *self = Self::default();
            return false;
        }
        if self
            .clock
            .is_some_and(|(world, last)| seed != world || now < last)
        {
            self.entries.clear();
        }
        self.clock = Some((seed, now));
        self.entries
            .retain(|entry| now - entry.heard < KEEP_SECONDS);
        true
    }

    /// Call only on completion of a public conversation outside a planned
    /// visit. A sighting or a single delivered line has no ingestion path.
    pub(super) fn remember(
        &mut self,
        seed: u32,
        now: f64,
        history: bool,
        first: Turn,
        reply: Turn,
    ) -> bool {
        if !self.advance(seed, now, history) {
            return false;
        }
        let a = first.speaker;
        let b = first.listener;
        if a.id == b.id
            || a.walker == b.walker
            || a.household == b.household
            || a.home == b.home
            || reply.speaker != b
            || reply.listener != a
            || !(first.started >= 0.
                && first.started < first.finished
                && first.finished <= reply.started
                && reply.started < reply.finished
                && reply.finished <= now
                && reply.started - first.finished <= MAX_REPLY_GAP
                && now - reply.finished < KEEP_SECONDS)
        {
            return false;
        }
        let pair = [a.min(b), a.max(b)];
        // Repeated contact does not refresh expiry or undo consumption.
        if self.entries.iter().any(|entry| entry.pair == pair) {
            return false;
        }
        if self.entries.len() == MAX_PAIRS {
            self.entries.pop_front();
        }
        self.entries.push_back(Entry {
            pair,
            heard: reply.finished,
            used: false,
        });
        true
    }

    /// Query only the already-eligible private ballot. No cohort-wide
    /// lookup, and no hint for a group even if it includes both residents.
    /// The host prompt may be retried before worker admission.
    pub(super) fn hint(
        &mut self,
        seed: u32,
        now: f64,
        history: bool,
        members: &[Person],
    ) -> Option<&'static str> {
        self.pending(seed, now, history, members).map(|_| REMINDER)
    }

    /// Consume only after the host prompt carrying the hint was admitted.
    /// Retain the cooldown until expiration to suppress repeated encounters.
    pub(super) fn admitted(&mut self, seed: u32, now: f64, history: bool, members: &[Person]) {
        if let Some(entry) = self.pending(seed, now, history, members) {
            entry.used = true;
        }
    }

    fn pending(
        &mut self,
        seed: u32,
        now: f64,
        history: bool,
        members: &[Person],
    ) -> Option<&mut Entry> {
        if !self.advance(seed, now, history) {
            return None;
        }
        let [a, b] = members else { return None };
        let pair = [*a.min(b), *a.max(b)];
        self.entries
            .iter_mut()
            .find(|entry| entry.pair == pair && !entry.used && entry.heard < now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn person(id: u32) -> Person {
        Person {
            id,
            walker: id + 100,
            household: id + 200,
            home: id + 300,
            work: 4,
        }
    }

    fn exchange(a: Person, b: Person, start: f64) -> (Turn, Turn) {
        (
            Turn {
                speaker: a,
                listener: b,
                started: start,
                finished: start + 1.,
            },
            Turn {
                speaker: b,
                listener: a,
                started: start + 2.,
                finished: start + 3.,
            },
        )
    }

    #[test]
    fn reversed_pair_recalls_once_only_after_admission() {
        let mut notes = EncounterMemory::default();
        let (a, b) = (person(8), person(547));
        let (first, reply) = exchange(a, b, 12.);
        assert!(notes.remember(4, 15., true, first, reply));
        assert_eq!(notes.hint(4, 15., true, &[a, b]), None);
        assert_eq!(notes.hint(4, 16., true, &[b, a]), Some(REMINDER));
        assert_eq!(notes.hint(4, 17., true, &[a, b]), Some(REMINDER));
        notes.admitted(4, 17., true, &[a, b]);
        assert_eq!(notes.hint(4, 18., true, &[b, a]), None);
        let (first, reply) = exchange(a, b, 19.);
        assert!(!notes.remember(4, 22., true, first, reply));
        assert_eq!(notes.hint(4, 23., true, &[a, b]), None);
        assert_eq!(notes.hint(4, 15. + KEEP_SECONDS, true, &[a, b]), None);
        assert!(notes.entries.is_empty());
    }

    #[test]
    fn no_context_for_bystanders_reused_ids_or_groups() {
        let mut notes = EncounterMemory::default();
        let (a, b, c) = (person(8), person(547), person(1));
        let (first, reply) = exchange(a, b, 1.);
        assert!(notes.remember(5, 4., true, first, reply));
        assert_eq!(notes.hint(5, 5., true, &[a, b, c]), None);
        assert_eq!(notes.hint(5, 5., true, &[a, c]), None);
        assert_eq!(
            notes.hint(5, 5., true, &[a, Person { walker: 17, ..b }]),
            None
        );
        assert_eq!(
            notes.hint(5, 5., true, &[a, Person { home: 17, ..b }]),
            None
        );
        assert_eq!(notes.hint(5, 5., true, &[a, b]), Some(REMINDER));
    }

    #[test]
    fn invalid_or_unrelated_turns_cannot_create_a_contact() {
        let mut notes = EncounterMemory::default();
        let (a, b) = (person(2), person(3));
        let (first, reply) = exchange(a, b, 2.);
        assert!(!notes.remember(1, 5., true, first, first));
        assert!(!notes.remember(
            1,
            5.,
            true,
            first,
            Turn {
                listener: person(9),
                ..reply
            }
        ));
        assert!(!notes.remember(
            1,
            5.,
            true,
            first,
            Turn {
                started: 2.5,
                ..reply
            }
        ));
        assert!(!notes.remember(
            1,
            5.,
            true,
            first,
            Turn {
                finished: f64::NAN,
                ..reply
            }
        ));
        assert!(!notes.remember(
            1,
            5.,
            true,
            first,
            Turn {
                finished: 6.,
                ..reply
            }
        ));
        assert!(!notes.remember(
            1,
            90.,
            true,
            first,
            Turn {
                started: 70.,
                finished: 71.,
                ..reply
            }
        ));
        let (first, reply) = exchange(
            a,
            Person {
                household: a.household,
                ..b
            },
            90.,
        );
        assert!(!notes.remember(1, 93., true, first, reply));
        assert!(notes.entries.is_empty());
    }

    #[test]
    fn expiry_and_policy_changes_clear_private_state() {
        let (a, b) = (person(10), person(11));
        let (first, reply) = exchange(a, b, 10.);
        for (seed, now, history) in [
            (1, 13. + KEEP_SECONDS, true),
            (2, 14., true),
            (1, 12., true),
            (1, 14., false),
            (1, f64::NAN, true),
        ] {
            let mut notes = EncounterMemory::default();
            assert!(notes.remember(1, 13., true, first, reply));
            assert_eq!(notes.hint(seed, now, history, &[a, b]), None);
            assert!(notes.entries.is_empty());
        }
    }

    #[test]
    fn capacity_evicts_oldest_pair_in_admission_order() {
        let mut notes = EncounterMemory::default();
        for i in 0..=MAX_PAIRS as u32 {
            let start = f64::from(i) * 4.;
            let (first, reply) = exchange(person(1), person(i + 2), start);
            assert!(notes.remember(9, start + 3., true, first, reply));
        }
        assert_eq!(notes.entries.len(), MAX_PAIRS);
        assert_eq!(notes.hint(9, 300., true, &[person(1), person(2)]), None);
        assert_eq!(
            notes.hint(9, 300., true, &[person(1), person(3)]),
            Some(REMINDER)
        );
    }
}
