//! Recorder history for competing invitations. An unsent offer is private.
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceIndex, PlaceKind};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

const VISIT_SECONDS: u32 = 45 * 60;
const SHIFT_START: u32 = 16 * 3600;
const REPAIR_STEP: u32 = 5 * 60;
const REPAIR_LIMIT: u32 = 90 * 60;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub announced: u32,
    pub until: u32,
    pub later: Option<u32>,
    pub host: String,
    pub guest: Option<String>,
}

/// Each parallel array is ordered park, then restaurant. Selection is the index
/// of the accepted offer. Shared attendance may be shorter than the booking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Meeting {
    pub day: u32,
    pub guest: u32,
    pub hosts: [u32; 2],
    pub venues: [u32; 2],
    pub starts: [u32; 2],
    #[serde(deserialize_with = "crate::life::saved_number::points")]
    pub doors: [[f64; 2]; 2],
    pub sent: [bool; 2],
    pub selected: Option<usize>,
    pub seconds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub change: Option<Change>,
}

fn valid_start(s: u32) -> bool {
    s > 0 && s % 60 == 0 && s < 86400 - VISIT_SECONDS
}

impl Meeting {
    /// The accepted invitation stays in history even if the trip is canceled.
    pub fn active_start(&self) -> Option<u32> {
        let i = self.selected?;
        let original = *self.starts.get(i)?;
        match &self.change {
            None => Some(original),
            Some(c) if c.host == "later" && c.guest.as_deref() == Some("yes") => c.later,
            Some(_) => None,
        }
    }

    fn validate_change(&self, places: &PlaceIndex, change: &Change) -> Result<()> {
        let i = self
            .selected
            .context("change without an accepted invitation")?;
        let original = *self.starts.get(i).context("invalid selected offer")?;
        ensure!(
            change.announced < original
                && original >= SHIFT_START
                && change.until >= original
                && change.until > SHIFT_START
                && change.until < 86400
                && change.until % 60 == 0,
            "invalid shift notification"
        );
        ensure!(
            match (change.host.as_str(), change.guest.as_deref()) {
                ("later", Some("yes" | "no" | "abstain")) | ("cancel" | "abstain", None) => {
                    change.later.is_some()
                }
                ("no_slot", None) => change.later.is_none(),
                _ => false,
            },
            "invalid response to changed shift"
        );
        if let Some(start) = change.later {
            let delay = start.saturating_sub(change.until);
            ensure!(
                valid_start(start)
                    && (REPAIR_STEP..=REPAIR_LIMIT).contains(&delay)
                    && delay % REPAIR_STEP == 0,
                "invalid alternative departure"
            );
            let place = places
                .get(self.venues[i])
                .context("missing reunion venue")?;
            ensure!(
                (start..=start + VISIT_SECONDS)
                    .step_by(60)
                    .all(|s| place.is_open(f64::from(s) / 3600.)),
                "reunion venue closed during alternative visit"
            );
        }
        ensure!(
            self.active_start().is_some() || self.seconds == 0,
            "attendance after canceled visit"
        );
        Ok(())
    }
}

pub(in crate::life::planner::outing) fn validate(
    entries: &[Meeting],
    ids: &[u32],
    places: &PlaceIndex,
) -> Result<()> {
    let last = entries.last().map_or(0, |m| m.day);
    let mut previous = 0;
    let mut seen = HashSet::new();
    for m in entries {
        ensure!(
            m.day > 0 && m.day >= previous && m.day <= last && last - m.day < super::KEEP,
            "invalid reunion day sequence"
        );
        previous = m.day;
        ensure!(
            [m.guest, m.hosts[0], m.hosts[1]]
                .into_iter()
                .all(|id| ids.contains(&id) && seen.insert((m.day, id))),
            "unknown or double-booked reunion resident"
        );
        ensure!(
            m.starts.into_iter().all(valid_start)
                && m.starts[0].abs_diff(m.starts[1]) < VISIT_SECONDS,
            "invalid competing visit times"
        );
        ensure!(
            match m.selected {
                Some(i) => m.sent.get(i) == Some(&true) && m.seconds <= VISIT_SECONDS,
                None => m.seconds == 0,
            },
            "attendance without a matching invitation"
        );
        for (i, kind) in [PlaceKind::ParkPlaza, PlaceKind::Restaurant]
            .into_iter()
            .enumerate()
        {
            let place = places.get(m.venues[i]).context("missing reunion venue")?;
            ensure!(
                place.kind == kind
                    && place
                        .door
                        .pos
                        .iter()
                        .zip(m.doors[i])
                        .all(|(x, y)| (x - y).abs() < 1e-6),
                "changed reunion venue"
            );
            let start = m.starts[i];
            ensure!(
                (start..start + VISIT_SECONDS)
                    .step_by(60)
                    .all(|s| place.is_open(f64::from(s) / 3600.)),
                "reunion venue closed during visit"
            );
        }
        if let Some(change) = &m.change {
            m.validate_change(places, change)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (PlaceIndex, Meeting) {
        let (_, life, _, _) = crate::cafe::tests::town(9.);
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Restaurant;
        places[1].kind = PlaceKind::ParkPlaza;
        let meeting = Meeting {
            day: 1,
            guest: 1,
            hosts: [2, 3],
            venues: [1, 0],
            starts: [59400, 61200],
            doors: [places[1].door.pos, places[0].door.pos],
            sent: [true, false],
            selected: Some(0),
            seconds: 2010,
            change: None,
        };
        (PlaceIndex::from_places(places), meeting)
    }

    #[test]
    fn restore_preserves_private_passes_and_requires_a_sent_offer() {
        let (places, mut m) = fixture();
        let ids = [1, 2, 3];
        assert_eq!(m.active_start(), Some(59400));
        assert!(serde_json::to_value(&m).unwrap().get("change").is_none());
        let bytes = serde_json::to_vec(&m).unwrap();
        let restored: Meeting = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(m, restored);
        validate(&[restored], &ids, &places).unwrap();
        m.selected = Some(1);
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.selected = Some(usize::MAX);
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.selected = None;
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.seconds = 0;
        m.sent = [false, false];
        validate(&[m], &ids, &places).unwrap();
    }

    fn shifted() -> (PlaceIndex, Meeting) {
        let (places, mut m) = fixture();
        m.change = Some(Change {
            announced: 32305,
            until: 59700,
            later: Some(62400),
            host: "later".into(),
            guest: Some("yes".into()),
        });
        (places, m)
    }

    #[test]
    fn active_departure_requires_mutual_agreement_after_a_shift() {
        let (places, mut m) = shifted();
        let ids = [1, 2, 3];
        let bytes = serde_json::to_vec(&m).unwrap();
        let restored: Meeting = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored, m);
        assert_eq!(restored.active_start(), Some(62400));
        validate(&[restored], &ids, &places).unwrap();

        m.change.as_mut().unwrap().guest = Some("no".into());
        assert_eq!(m.active_start(), None);
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.seconds = 0;
        validate(&[m.clone()], &ids, &places).unwrap();
        let change = m.change.as_mut().unwrap();
        change.host = "cancel".into();
        change.guest = None;
        validate(&[m.clone()], &ids, &places).unwrap();
        assert_eq!(m.active_start(), None);
        m.change.as_mut().unwrap().later = None;
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.change.as_mut().unwrap().later = Some(62400);
        m.change.as_mut().unwrap().host = "no_slot".into();
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.change.as_mut().unwrap().later = None;
        validate(&[m.clone()], &ids, &places).unwrap();
        assert_eq!(m.active_start(), None);
        m.selected = None;
        assert!(validate(&[m], &ids, &places).is_err());
    }

    #[test]
    fn abstentions_preserve_the_original_choice_without_authorizing_attendance() {
        let (places, mut m) = shifted();
        let ids = [1, 2, 3];
        for (host, guest) in [("abstain", None), ("later", Some("abstain"))] {
            let change = m.change.as_mut().unwrap();
            change.host = host.into();
            change.guest = guest.map(str::to_owned);
            change.later = Some(62400);
            assert_eq!(m.selected, Some(0));
            assert_eq!(m.active_start(), None);
            m.seconds = 1;
            assert!(validate(&[m.clone()], &ids, &places).is_err());
            m.seconds = 0;
            validate(&[m.clone()], &ids, &places).unwrap();
            m.change.as_mut().unwrap().later = None;
            assert!(validate(&[m.clone()], &ids, &places).is_err());
        }
    }

    #[test]
    fn repair_window_limits_apply_to_the_notice_and_shift_end() {
        let (places, mut m) = shifted();
        let ids = [1, 2, 3];
        for delay in [300, 5400] {
            m.change.as_mut().unwrap().later = Some(59700 + delay);
            validate(&[m.clone()], &ids, &places).unwrap();
        }
        for delay in [60, 360, 5700, 6000] {
            m.change.as_mut().unwrap().later = Some(59700 + delay);
            assert!(validate(&[m.clone()], &ids, &places).is_err(), "{delay}");
        }
        m.starts = [57600, 59400];
        let change = m.change.as_mut().unwrap();
        change.until = 57660;
        change.later = Some(57960);
        validate(&[m.clone()], &ids, &places).unwrap();
        m.starts[0] = 57540;
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.starts[0] = 57600;
        let change = m.change.as_mut().unwrap();
        change.until = 57600;
        change.later = Some(57900);
        assert!(validate(&[m], &ids, &places).is_err());
    }

    #[test]
    fn reject_bad_change_times_and_unconfirmed_alternatives() {
        let (places, m) = shifted();
        let ids = [1, 2, 3];
        for (field, value) in [
            ("announced", serde_json::json!(59400)),
            ("until", serde_json::json!(59340)),
            ("until", serde_json::json!(59701)),
            ("later", serde_json::json!(59700)),
            ("later", serde_json::json!(62401)),
            ("later", serde_json::json!(83700)),
            ("later", serde_json::json!(u32::MAX)),
            ("later", serde_json::Value::Null),
            ("guest", serde_json::Value::Null),
            ("guest", serde_json::json!("maybe")),
            ("host", serde_json::json!("cancel")),
        ] {
            let mut raw = serde_json::to_value(&m).unwrap();
            raw["change"][field] = value;
            let bad: Meeting = serde_json::from_value(raw).unwrap();
            assert!(validate(&[bad], &ids, &places).is_err(), "{field}");
        }
        let mut raw = serde_json::to_value(m).unwrap();
        raw["change"]["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<Meeting>(raw).is_err());
    }

    #[test]
    fn alternative_must_fit_the_selected_venue_even_when_declined() {
        let (places, mut m) = shifted();
        let mut venues = places.all().to_vec();
        venues[1].open_hours = [6., 18.];
        let places = PlaceIndex::from_places(venues);
        m.seconds = 0;
        m.change.as_mut().unwrap().guest = Some("no".into());
        assert!(validate(&[m.clone()], &[1, 2, 3], &places).is_err());
        m.change.as_mut().unwrap().later = Some(61800);
        validate(&[m], &[1, 2, 3], &places).unwrap();
    }

    #[test]
    fn reject_duplicate_residents_and_expired_or_reordered_days() {
        let (places, m) = fixture();
        let ids = [1, 2, 3];
        let mut later = m.clone();
        assert!(validate(&[m.clone(), later.clone()], &ids, &places).is_err());
        later.day = 7;
        validate(&[m.clone(), later.clone()], &ids, &places).unwrap();
        assert!(validate(&[later.clone(), m.clone()], &ids, &places).is_err());
        later.day = 8;
        assert!(validate(&[m, later.clone()], &ids, &places).is_err());
        later.hosts[1] = later.guest;
        assert!(validate(&[later], &ids, &places).is_err());
    }

    #[test]
    fn reject_disjoint_windows_and_stale_doors() {
        let (places, mut m) = fixture();
        let ids = [1, 2, 3];
        m.starts.swap(0, 1);
        validate(&[m.clone()], &ids, &places).unwrap();
        m.starts[1] = m.starts[0] + VISIT_SECONDS;
        assert!(validate(&[m.clone()], &ids, &places).is_err());
        m.starts[1] = m.starts[0];
        validate(&[m.clone()], &ids, &places).unwrap();
        m.doors[0][0] += 0.1;
        assert!(validate(&[m], &ids, &places).is_err());
    }
}
