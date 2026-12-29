//! A witness and one listener can remember the same event differently.
//! The dialogue owner verifies completion before passing the spoken ID.
use super::*;

const MAX_FRONTAGE: f64 = 45.;
const ALIGNMENT: f64 = 0.35;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Receipt {
    pub(super) id: CitizenId,
    walker: u32,
    household: u32,
    home: Address,
    pub(super) day: Day,
    pub(super) utterance: u64,
    side: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    answer: Option<Answer>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    utterance: u64,
    place: Address,
}

mod across;

pub(in crate::life::planner::outing) fn employee(life: &LifeSim, c: &Citizen, work: PlaceId) -> bool {
    c.profile.age_group == AgeGroup::Adult
        && c.work_place == work
        && c.schedule.iter().any(|b| {
            b.place_id == work
                && b.place_kind == PlaceKind::Workplace
                && !b.is_cashier_shift
                && !b.is_dog_walk
        })
        && life
            .citizens
            .iter()
            .filter(|person| person.id == c.id)
            .count()
            == 1
        && life.citizens.iter().any(|person| {
            person.id == c.id
                && person.walker_id == c.walker_id
                && person.profile.household_id == c.profile.household_id
                && person.home_place == c.home_place
                && person.work_place == c.work_place
                && person.schedule == c.schedule
        })
}

/// A bare direction can only identify a restaurant when the two entrance
/// faces agree and there is a unique first restaurant on the same frontage.
pub(in crate::life::planner::outing) fn first(life: &LifeSim, work: PlaceId, target: PlaceId) -> Option<&'static str> {
    let office = life.places.get(work)?;
    let venue = life.places.get(target)?;
    if office.kind != PlaceKind::Workplace || venue.kind != PlaceKind::Restaurant {
        return None;
    }
    let [x, z] = office.door.pos;
    let [nx, nz] = office.door.normal;
    if ![x, z, nx, nz].into_iter().all(f64::is_finite) || (nx.hypot(nz) - 1.).abs() > 0.01 {
        return None;
    }
    let project = |p: &eo_data::places::Place| {
        let dx = p.door.pos[0] - x;
        let dz = p.door.pos[1] - z;
        (dx * nz - dz * nx, dx * nx + dz * nz)
    };
    let (lateral, depth) = project(venue);
    let [vx, vz] = venue.door.normal;
    if ![lateral, depth, vx, vz].into_iter().all(f64::is_finite)
        || (vx.hypot(vz) - 1.).abs() > 0.01
        || vx * nx + vz * nz < 0.99
        || lateral.abs() <= 1.
        || depth.abs() > ALIGNMENT
        || distance(venue.door.pos, office.door.pos) > MAX_FRONTAGE
    {
        return None;
    }
    for id in life
        .places
        .places_of_kind_in_radius(PlaceKind::Restaurant, x, z, MAX_FRONTAGE)
    {
        if id == target {
            continue;
        }
        let other = life.places.get(id)?;
        let (side, offset) = project(other);
        if side.abs() <= 1.
            || side.signum() == lateral.signum()
                && offset.abs() <= ALIGNMENT
                && side.abs() <= lateral.abs() + ALIGNMENT
        {
            return None;
        }
    }
    Some(if lateral > 0. { "right" } else { "left" })
}

impl Record {
    /// A reply may disclose the original diner's own next stop only to
    /// the coworker who heard this exact report. None inside the outer
    /// option means no verified alternate arrival, not a failed meal.
    pub(in crate::life::planner::outing) fn heard_destination(
        &self, life: &LifeSim, speaker: &Citizen, friend: &Citizen, today: Day,
        place: PlaceId, source: u64,
    ) -> Option<Option<PlaceId>> {
        let heard = self.heard.as_ref()?;
        if self.closed.place != place || heard.utterance != source
            || heard.id != friend.id || heard.day != today
            || heard.validate(life, &[speaker.id, friend.id], self, speaker).is_err()
        {
            return None;
        }
        Some(self.alternative.as_ref().filter(|_| self.visited).map(|a| a.place))
    }

    fn account(
        &self,
        life: &LifeSim,
        speaker: &Citizen,
        friend: &Citizen,
        today: Day,
    ) -> Option<(PlaceId, &'static str, bool)> {
        if self.school || !self.returned
            || self.day != today
            || !(-1..=i64::from(u32::MAX)).contains(&today)
            || self.id != speaker.id
            || self.walker != speaker.walker_id
            || self.household != speaker.profile.household_id
            || speaker.id == friend.id
            || speaker.walker_id == friend.walker_id
            || !employee(life, speaker, self.work.place)
            || !employee(life, friend, self.work.place)
            || !self.work.matches(life)
            || !self.closed.matches(life)
            || !restaurant(life, self.closed.place)
            || distance(self.notice, self.closed.door) > SIGN_M
            || !self.notice.into_iter().all(f64::is_finite)
            || !speaker.schedule.windows(3).any(|w| {
                w[0].place_id == self.work.place
                    && w[2].place_id == self.work.place
                    && (w[1].start_hour..w[2].start_hour).contains(&self.hour)
                    && matches!(w[1].place_kind, PlaceKind::Restaurant | PlaceKind::Cafe)
            })
            || self.visited
                && !self.alternative.as_ref().is_some_and(|a| {
                    a.matches(life) && a.place != self.closed.place && restaurant(life, a.place)
                })
        {
            return None;
        }
        let side = first(life, self.work.place, self.closed.place)?;
        Some((self.closed.place, side, self.visited))
    }

    pub(in crate::life::planner::outing) fn tellable(
        &self,
        life: &LifeSim,
        speaker: &Citizen,
        friend: &Citizen,
        today: Day,
    ) -> Option<(PlaceId, &'static str, bool)> {
        if self.heard.is_some() {
            return None;
        }
        self.account(life, speaker, friend, today)
    }

    pub(in crate::life::planner::outing) fn heard(
        &mut self,
        life: &LifeSim,
        speaker: &Citizen,
        friend: &Citizen,
        today: Day,
        utterance: u64,
    ) -> bool {
        if utterance == 0 || utterance >= life.dialogue.transcript_cursor() {
            return false;
        }
        // The completed opener is certified by the exchange owner. Check
        // the live receipt when retained. Long spoken lines can age out
        // of the two-second delivery ring as the turn finishes.
        if let Some(event) = life
            .dialogue
            .recent_events()
            .find(|e| e.utterance_id == utterance)
            && (event.speaker_id != speaker.id
                || event.listener_id != Some(friend.id)
                || event.lookahead_prebuffer
                || event.interrupt_speaker
                || !event.exchange
                || event.text.trim().is_empty()
                || !event.started_at_s.is_finite()
                || !event.est_duration_s.is_finite()
                || event.est_duration_s <= 0.
                || life.resident_clock() + 1e-6
                    < event.started_at_s + f64::from(event.est_duration_s))
        {
            return false;
        }
        self.record_listener(life, speaker, friend, today, utterance)
    }

    fn record_listener(
        &mut self,
        life: &LifeSim,
        speaker: &Citizen,
        friend: &Citizen,
        today: Day,
        utterance: u64,
    ) -> bool {
        let Some((_, side, _)) = self.tellable(life, speaker, friend, today) else {
            return false;
        };
        let Some(home) = Address::get(life, friend.home_place) else {
            return false;
        };
        self.heard = Some(Receipt {
            id: friend.id,
            walker: friend.walker_id,
            household: friend.profile.household_id,
            home,
            day: today,
            utterance,
            side: side.to_owned(),
            answer: None,
        });
        true
    }
}

impl Receipt {
    pub(super) fn validate(
        &self,
        life: &LifeSim,
        ids: &[CitizenId],
        row: &Record,
        speaker: &Citizen,
    ) -> Result<()> {
        let friend = life
            .citizens
            .iter()
            .find(|c| c.id == self.id)
            .context("missing lunch listener")?;
        ensure!(
            ids.contains(&self.id)
                && self.day == row.day
                && self.utterance > 0
                && self.walker == friend.walker_id
                && self.household == friend.profile.household_id
                && self.home.place == friend.home_place
                && self.home.matches(life)
                && row
                    .account(life, speaker, friend, self.day)
                    .is_some_and(|(_, side, _)| side == self.side),
            "invalid lunch disclosure receipt"
        );
        if let Some(answer) = &self.answer {
            ensure!(
                answer.utterance > self.utterance
                    && answer.place.matches(life)
                    && answer.place.place != row.closed.place
                    && first(life, row.work.place, answer.place.place)
                        .is_some_and(|d| d != self.side),
                "invalid lunch answer"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
