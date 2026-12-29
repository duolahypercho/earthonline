//! A completed dinner conversation may carry one fact about lunch. An
//! unanswered question or a private answer cannot identify a restaurant.
use super::*;
use crate::life::planner::outing::{closed_lunch, dining::MealExperience};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life::planner::outing::gathering) struct LunchChat {
    pub(in crate::life::planner::outing::gathering) asker: u32,
    pub(in crate::life::planner::outing::gathering) respondent: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(in crate::life::planner::outing::gathering) shared: Option<PlaceId>,
}

impl LunchChat {
    /// The respondent can be either participant. Their roles are fixed by
    /// the heard exchange, independently of who sent the invitation.
    pub(super) fn participants(self, record: &Record, life: &LifeSim) -> Option<PlaceId> {
        let pair = (self.asker, self.respondent);
        if record.result != Experience::Talked || !record.topics.has_lunch_chat()
            || !record.topics.valid(record) || self.asker == self.respondent
            || (pair != (record.host, record.guest) && pair != (record.guest, record.host))
        {
            return None;
        }
        let work = |id| life.citizens.iter().find(|c| c.id == id).map(|c| c.work_place);
        let office = work(self.asker)?;
        if work(self.respondent) != Some(office)
            || !life.places.get(office).is_some_and(|p| p.kind == PlaceKind::Workplace)
        {
            return None;
        }
        Some(office)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disclosure_is_private_to_the_listener_and_expires_with_its_source() {
        let (mut life, _) = dining::tests::town();
        let asker = life.citizens[0].id;
        let respondent = life.citizens[1].id;
        life.citizens[1].work_place = 41;
        let mut row = Record {
            day: 2, host: respondent, guest: asker, destination: 0, building: "bar".into(),
            starts: 77400, result: Experience::Talked, together_s: 800, lines: [2, 2],
            interrupted: false, topics: Default::default(), follow_up: None,
            lunch_chat: Some(LunchChat { asker, respondent, shared: Some(42) }),
        };
        row.topics.add("thanks");
        row.topics.add("lunch_chat");
        let mut records = [row];
        let recall = |day, cid, venue| heard_lunch(&life, &records, day, cid, venue);
        assert!(recall(3, asker, 42).unwrap().contains("right"));
        assert!(recall(2, asker, 42).is_none());
        assert!(recall(4, asker, 42).is_none());
        assert!(recall(3, respondent, 42).is_none());
        assert!(recall(3, life.citizens[2].id, 42).is_none());
        assert!(recall(3, asker, 43).is_none());
        forget_lunch(&mut records, asker, 2);
        forget_lunch(&mut records, respondent, 1);
        assert!(records[0].lunch_chat.is_some());
        forget_lunch(&mut records, respondent, 2);
        assert!(records[0].lunch_chat.is_none());
        assert_eq!(serde_json::to_value(&records[0].topics).unwrap(), json!(["thanks"]));
        assert!(heard_lunch(&life, &records, 3, asker, 42).is_none());
    }

    #[test]
    fn private_reply_serializes_neither_a_place_nor_a_meal_claim() {
        let answer = LunchChat { asker: 8, respondent: 547, shared: None };
        let data = serde_json::to_value(answer).unwrap();
        assert_eq!(data, json!({"asker":8,"respondent":547}));
        assert_eq!(serde_json::from_value::<LunchChat>(data).unwrap(), answer);
    }
}

/// The enclosing snapshot already validates resident identities, meal
/// sequence, actual visits and building IDs. Require a same-day match too.
pub(in crate::life::planner::outing) fn validate_lunch(
    life: &LifeSim, records: &[Record], meals: &[MealExperience],
) -> Result<()> {
    for record in records {
        let Some(chat) = record.lunch_chat else { continue };
        let Some(place) = chat.shared else { continue };
        let office = chat.participants(record, life)
            .ok_or_else(|| anyhow::anyhow!("invalid lunch participants"))?;
        ensure!(closed_lunch::first(life, office, place).is_some()
            && meals.iter().any(|m| m.cid == chat.respondent && m.day == record.day
                && m.place == place && m.completed), "unverified lunch disclosure");
    }
    Ok(())
}

/// The seven-visit window can expire before a social record does. Remove
/// only the source-dependent topic, retaining the rest of the conversation.
pub(in crate::life::planner::outing) fn forget_lunch(
    records: &mut [Record], respondent: CitizenId, day: Day,
) {
    for record in records.iter_mut().filter(|r| r.day == day) {
        if record.lunch_chat.is_some_and(|chat| chat.respondent == respondent && chat.shared.is_some()) {
            record.lunch_chat = None;
            record.topics.forget_lunch();
        }
    }
}

/// Only the person who heard the answer can use it, and only tomorrow.
/// No judgement about quality, opening hours or a future visit is implied.
pub(in crate::life::planner::outing) fn heard_lunch(
    life: &LifeSim, records: &[Record], today: Day, cid: u32, target: PlaceId,
) -> Option<String> {
    let yesterday = today.checked_sub(1)?;
    records.iter().rev().find_map(|record| {
        let chat = record.lunch_chat?;
        if record.day != yesterday || chat.asker != cid || chat.shared != Some(target) {
            return None;
        }
        let office = chat.participants(record, life)?;
        let side = closed_lunch::first(life, office, target)?;
        Some(format!("Yesterday your coworker said they finished lunch at the first restaurant on the {side} outside work."))
    })
}
