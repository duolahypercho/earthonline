//! A witnessed closure is a dated experience, not a permanent blacklist.
use super::*;
use serde::{Deserialize, Serialize};

mod sharing;
pub(in crate::life::planner::outing) use sharing::{employee, first};

fn is_false(value: &bool) -> bool {
    !*value
}

fn return_at(life: &LifeSim, c: &Citizen, hour: f64) -> Option<ScheduleBlock> {
    (1..c.schedule.len()).find_map(|block| {
        let [_, meal, back] = lunch(c, block)?;
        if !(meal.start_hour..back.start_hour).contains(&hour) {
            return None;
        }
        return_block(life, c, block)
    })
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Address {
    place: PlaceId,
    building: String,
    #[serde(deserialize_with = "crate::life::saved_number::point")]
    door: [f64; 2],
}

impl Address {
    fn get(life: &LifeSim, place: PlaceId) -> Option<Self> {
        let p = life.places.get(place)?;
        (!p.building_id.is_empty() && p.door.pos.into_iter().all(f64::is_finite)).then(|| Self {
            place,
            building: p.building_id.clone(),
            door: p.door.pos,
        })
    }
    fn matches(&self, life: &LifeSim) -> bool {
        Self::get(life, self.place).is_some_and(|other| other == *self)
    }
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing) struct Record {
    pub(in crate::life::planner::outing) day: Day,
    pub(super) id: CitizenId,
    walker: u32,
    household: u32,
    // Keep the established work key for older archives. School rows bind the
    // same address to the scheduled classroom, never a generated employer.
    work: Address,
    #[serde(default, skip_serializing_if = "is_false")]
    school: bool,
    closed: Address,
    #[serde(deserialize_with = "crate::life::saved_number::point")]
    notice: [f64; 2],
    #[serde(deserialize_with = "crate::life::saved_number::scalar")]
    hour: f64,
    alternative: Option<Address>,
    visited: bool,
    returned: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    heard: Option<sharing::Receipt>,
}

impl Record {
    pub(in crate::life::planner::outing) fn new(
        life: &LifeSim,
        c: &Citizen,
        target: PlaceId,
        day: Day,
        hour: f64,
    ) -> Option<Self> {
        let back = return_at(life, c, hour)?;
        Some(Self {
            day,
            id: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            work: Address::get(life, back.place_id)?,
            school: back.place_kind == PlaceKind::School,
            closed: Address::get(life, target)?,
            notice: c.pos,
            hour,
            alternative: None,
            visited: false,
            returned: false,
            heard: None,
        })
    }
    pub(super) fn redirect(&mut self, life: &LifeSim, id: PlaceId) -> bool {
        if self.alternative.is_some() || self.returned || id == self.closed.place {
            return false;
        }
        self.alternative = Address::get(life, id);
        self.alternative.is_some()
    }
    pub(super) fn arrive(&mut self, place: PlaceId) -> bool {
        if self.visited
            || self.returned
            || !self.alternative.as_ref().is_some_and(|a| a.place == place)
        {
            return false;
        }
        self.visited = true;
        true
    }
    pub(super) fn return_to_work(&mut self) -> bool {
        if self.returned {
            return false;
        }
        self.returned = true;
        true
    }
}

pub(in crate::life::planner::outing) fn validate(
    life: &LifeSim,
    ids: &[CitizenId],
    rows: &[Record],
) -> Result<()> {
    ensure!(
        rows.len() <= ids.len() * VISIT_LIMIT,
        "too many lunch notices"
    );
    let mut dates = BTreeMap::new();
    let mut disclosures = std::collections::BTreeSet::new();
    for row in rows {
        let c = life
            .citizens
            .iter()
            .find(|c| c.id == row.id)
            .context("missing diner")?;
        ensure!(
            ids.contains(&row.id)
                && row.walker == c.walker_id
                && row.household == c.profile.household_id
                && return_at(life, c, row.hour).is_some_and(|back|
                    row.work.place == back.place_id && row.school == (back.place_kind == PlaceKind::School))
                && (!row.school || row.heard.is_none())
                && row.work.matches(life)
                && row.closed.matches(life)
                && restaurant(life, row.closed.place)
                && row
                    .alternative
                    .as_ref()
                    .is_none_or(|a| a.place != row.closed.place
                        && a.matches(life)
                        && restaurant(life, a.place))
                && (!row.visited || row.alternative.is_some()),
            "changed lunch closure identity or address"
        );
        ensure!(
            (-1..=i64::from(u32::MAX)).contains(&row.day)
                && dates.insert(row.id, row.day).is_none_or(|d| d < row.day)
                && row.notice.into_iter().all(f64::is_finite)
                && distance(row.notice, row.closed.door) <= SIGN_M
                && (0. ..24.).contains(&row.hour),
            "invalid lunch notice or date"
        );
        if let Some(receipt) = &row.heard {
            receipt.validate(life, ids, row, c)?;
            ensure!(
                disclosures.insert((row.day, receipt.utterance)),
                "duplicate lunch disclosure"
            );
            if let Some(answer) = receipt.answer_id() {
                ensure!(
                    disclosures.insert((row.day, answer)),
                    "duplicate lunch reply"
                );
            }
        }
    }
    Ok(())
}

/// Provenance for a restaurant memory. A visit to the backup restaurant
/// does not mean its door was closed too.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(in crate::life::planner::outing) enum Observation {
    ClosedHere,
    HeardClosed,
    HeardMeal,
    BackupVisit,
}

/// Keep a direct observation and yesterday's conversation distinct. In
/// particular a past backup visit must not erase a more recent spoken report.
#[derive(Serialize)]
pub(in crate::life::planner::outing) struct Fact {
    text: String,
    kind: Observation,
    day: Day,
    days_ago: Day,
    returned_to_work: bool,
    #[serde(skip_serializing_if = "is_false")]
    returned_to_class: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<CitizenId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    utterance: Option<u64>,
}

pub(in crate::life::planner::outing) struct Recollection {
    pub(in crate::life::planner::outing) text: String,
    pub(in crate::life::planner::outing) facts: Vec<Fact>,
}

impl Recollection {
    pub(in crate::life::planner::outing) fn primary(&self) -> Value {
        let key = &self.facts[0];
        if key.returned_to_class {
            json!({"kind":key.kind,"days_ago":key.days_ago,"returned_to_class":true})
        } else {
            json!({"kind":key.kind,"days_ago":key.days_ago,"returned_to_work":key.returned_to_work})
        }
    }
}

pub(in crate::life::planner::outing) fn recall(
    rows: &[Record],
    citizen: CitizenId,
    today: Day,
    place: PlaceId,
) -> Option<String> {
    recollect(rows, citizen, today, place).map(|e| e.text)
}

#[cfg(test)]
pub(in crate::life::planner::outing) fn observation(
    rows: &[Record],
    citizen: CitizenId,
    today: Day,
    place: PlaceId,
) -> Option<(String, Observation, Day, bool)> {
    let e = recollect(rows, citizen, today, place)?;
    let primary = e.facts.first()?;
    Some((
        e.text,
        primary.kind,
        primary.days_ago,
        primary.returned_to_work || primary.returned_to_class,
    ))
}

pub(in crate::life::planner::outing) fn recollect(
    rows: &[Record],
    citizen: CitizenId,
    today: Day,
    place: PlaceId,
) -> Option<Recollection> {
    let direct = rows
        .iter()
        .rev()
        .find(|r| {
            r.id == citizen
                && r.day < today
                && today.saturating_sub(r.day) <= VISIT_LIMIT as Day
                && (r.closed.place == place
                    || r.visited && r.alternative.as_ref().is_some_and(|a| a.place == place))
        })
        .map(|r| personal(r, today, place));
    let reported = rows.iter().rev().find_map(|r| {
        let heard = r.heard.as_ref()?;
        if heard.day.checked_add(1) != Some(today) {
            return None;
        }
        let (kind, words, speaker, utterance) =
            if citizen == r.id && heard.answer_place() == Some(place) {
                (
                    Observation::HeardMeal,
                    "they ate lunch here.",
                    heard.id,
                    heard.answer_id()?,
                )
            } else if heard.id == citizen && r.closed.place == place {
                (
                    Observation::HeardClosed,
                    "this place was closed at lunch.",
                    r.id,
                    heard.utterance,
                )
            } else {
                return None;
            };
        Some(Fact {
            text: format!("Yesterday a coworker told you {words}"),
            kind,
            day: heard.day,
            days_ago: 1,
            returned_to_work: false,
            returned_to_class: false,
            speaker: Some(speaker),
            utterance: Some(utterance),
        })
    });
    let mut facts: Vec<_> = direct.into_iter().chain(reported).collect();
    if facts.is_empty() {
        return None;
    }
    // When both occurred yesterday, the resident's own experience leads.
    facts.sort_by_key(|f| f.days_ago);
    let text = facts
        .iter()
        .map(|f| f.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Some(Recollection { text, facts })
}

fn personal(row: &Record, today: Day, place: PlaceId) -> Fact {
    let age = today - row.day;
    let mut text = if row.closed.place == place {
        let mut note = format!("{age} day(s) ago you found this place closed on your lunch walk.");
        if row.visited {
            note.push_str(" You visited another place instead.");
        }
        note
    } else {
        format!(
            "{age} day(s) ago you went here after finding another place closed on your lunch walk."
        )
    };
    if row.returned {
        text.push_str(if row.school { " You got back to class." } else { " You got back to work." });
    }
    let source = if row.closed.place == place {
        Observation::ClosedHere
    } else {
        Observation::BackupVisit
    };
    Fact {
        text,
        kind: source,
        day: row.day,
        days_ago: age,
        returned_to_work: row.returned && !row.school,
        returned_to_class: row.returned && row.school,
        speaker: None,
        utterance: None,
    }
}
