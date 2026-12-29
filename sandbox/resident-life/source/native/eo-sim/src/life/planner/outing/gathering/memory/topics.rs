//! The social visit already binds both residents and the place. Retain
//! only the subjects of completed reciprocal exchanges, in spoken order.
use super::*;
pub(in crate::life::planner::outing::gathering) mod conversation_context;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Subject {
    CheckIn,
    Energy,
    Time,
    Arrival,
    Comfort,
    Quiet,
    Again,
    Thanks,
    LunchChat,
}

impl Subject {
    fn label(self) -> &'static str {
        match self {
            Self::CheckIn => "check_in",
            Self::Energy => "energy",
            Self::Time => "time",
            Self::Arrival => "arrival",
            Self::Comfort => "comfort",
            Self::Quiet => "quiet",
            Self::Again => "again",
            Self::Thanks => "thanks",
            Self::LunchChat => "lunch_chat",
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub(in crate::life::planner::outing::gathering) struct Topics(Vec<Subject>);

impl Topics {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(in crate::life::planner::outing::gathering) fn add(&mut self, label: &str) {
        let subject = match label {
            "check_in" => Subject::CheckIn,
            "energy" => Subject::Energy,
            "time" => Subject::Time,
            "arrival" => Subject::Arrival,
            "comfort" => Subject::Comfort,
            "quiet" => Subject::Quiet,
            "again" => Subject::Again,
            "thanks" => Subject::Thanks,
            "lunch_chat" => Subject::LunchChat,
            _ => return,
        };
        if !self.0.contains(&subject) {
            self.0.push(subject);
        }
    }

    pub(super) fn has_return_question(&self)->bool {self.0.contains(&Subject::Again)}

    pub(super) fn has_lunch_chat(&self) -> bool {
        self.0.contains(&Subject::LunchChat)
    }

    pub(super) fn forget_lunch(&mut self) {
        self.0.retain(|subject| *subject != Subject::LunchChat);
    }

    pub(super) fn valid(&self, record: &Record) -> bool {
        self.is_empty() || (record.result == Experience::Talked
            && self.0.len() <= 9
            && self.0.len() <= usize::from(record.lines[0].min(record.lines[1]))
            && self.0.iter().enumerate().all(|(i, t)| !self.0[..i].contains(t)))
    }
}

/// Only the latest actual conversation is relevant. A legacy visit
/// without topic evidence cannot inherit a still older conversation.
pub(in crate::life::planner::outing::gathering) fn previous(
    records: &[Record], day: Day, a: u32, b: u32,
) -> Option<&'static str> {
    records.iter().rev().find(|r| {
        r.day < day && r.result == Experience::Talked
            && ((r.host, r.guest) == (a, b) || (r.host, r.guest) == (b, a))
    })?.topics.0.first().map(|subject| subject.label())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Record {
        Record {
            day: 3, host: 8, guest: 547, destination: 4, building: "bar".into(),
            starts: 77400, result: Experience::Talked, together_s: 900,
            lines: [2, 2], interrupted: true, topics: Default::default(), follow_up: None,
            lunch_chat: None,
        }
    }

    #[test]
    fn lounge_history_is_bounded_private_and_legacy_compatible() {
        let mut row = record();
        let legacy = serde_json::to_value(&row).unwrap();
        assert!(legacy.get("topics").is_none());
        row.topics.add("energy");
        row.topics.add("check_in");
        row.topics.add("energy");
        assert!(row.topics.valid(&row));
        let value = serde_json::to_value(&row).unwrap();
        assert_eq!(value["topics"], json!(["energy", "check_in"]));
        let restored: Record = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(restored, row);
        assert_eq!(previous(&[restored.clone()], 4, 547, 8), Some("energy"));
        assert_eq!(previous(&[restored.clone()], 3, 8, 547), None);
        assert_eq!(previous(&[restored.clone()], 4, 8, 999), None);
        let mut later: Record = serde_json::from_value(legacy).unwrap();
        later.day = 4;
        assert_eq!(previous(&[restored, later], 5, 8, 547), None);
        for invalid in [json!(["time","time"]), json!(["time","energy","quiet"])] {
            let mut damaged = value.clone();
            damaged["topics"] = invalid;
            let bad: Record = serde_json::from_value(damaged).unwrap();
            assert!(!bad.topics.valid(&bad));
        }
        let mut damaged = value;
        damaged["topics"] = json!(["private_words"]);
        assert!(serde_json::from_value::<Record>(damaged).is_err());
        row.result = Experience::Together;
        assert!(!row.topics.valid(&row));
    }
}
