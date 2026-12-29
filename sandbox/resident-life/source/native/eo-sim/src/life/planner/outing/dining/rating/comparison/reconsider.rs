//! A previous failed trip is a reason to ask, never an instruction to avoid a venue.
//! Both questions refer to the same two real tied doors. "No" on a question
//! alone cannot select a venue. Only an affirmative on its complement can.
use super::*;

pub(super) struct Reconsider {
    pub(super) anchor: usize,
    past: &'static str,
    other_meal: &'static str,
}

impl Reconsider {
    pub(super) fn from_memory(pair: [&Value; 2]) -> Option<Self> {
        // The compact wording refers to one dated episode per door.
        // Multiple sources stay together in the full comparison.
        if pair.iter().any(|v| {
            v["kind"] != "Restaurant"
                || v["lunch_facts"]
                    .as_array()
                    .is_some_and(|facts| facts.len() > 1)
        }) {
            return None;
        }
        // If multiple stories compete, let the general comparison display both.
        // A fallback visit is positive knowledge about the second restaurant.
        let anchor = match pair
            .map(|v| !v["lunch_event"].is_null() && v["lunch_event"]["kind"] != "heard_meal")
        {
            [true, false] => 0,
            [false, true] => 1,
            _ => return None,
        };
        let venue = pair[anchor];
        let event = &venue["lunch_event"];
        if event["days_ago"].as_u64() != Some(1)
            || (venue["last_meal"]["completed"] == true
                && venue["last_meal"]["days_ago"]
                    .as_u64()
                    .is_none_or(|days| days <= 1))
        {
            return None;
        }
        let past = match event["kind"].as_str()? {
            "heard_closed" => "Yesterday my coworker told me a lunch spot had closed for lunch.",
            "closed_here" if event["returned_to_class"] == true => {
                "Yesterday I found a lunch spot closed. I went back to class."
            }
            "closed_here" if event["returned_to_work"] == true => {
                "Yesterday I found a lunch spot closed. I went back to work."
            }
            "closed_here" => "Yesterday I found a lunch spot closed.",
            _ => return None,
        };
        let other = pair[1 - anchor];
        let firsthand = other["last_meal"]["completed"] == true
            && other["last_meal"]["days_ago"].as_u64() == Some(1);
        let heard = other["lunch_event"]["kind"] == "heard_meal"
            && other["lunch_event"]["days_ago"].as_u64() == Some(1);
        let other_meal = match (firsthand, heard) {
            (true, true) => " I ate there yesterday and a coworker told me they ate there too.",
            (true, false) => " I ate there yesterday.",
            (false, true) => " Yesterday my coworker told me they ate there.",
            (false, false) => "",
        };
        Some(Self {
            anchor,
            past,
            other_meal,
        })
    }

    pub(super) fn wording(&self, ask_other: bool, school: bool) -> String {
        let question = if ask_other {
            "Will I go to the other restaurant instead today?"
        } else {
            "Will I go to the first spot today?"
        };
        let resumes = if school { "class" } else { "work" };
        let prompt = format!(
            "{} I need to get lunch before {resumes} resumes. There is another restaurant nearby for the same price.{} {question}",
            self.past, self.other_meal
        );
        if school {
            // A report may come from an earlier workplace conversation.
            // Do not infer a classmate or employer from a school schedule.
            prompt.replace("my coworker", "another resident")
                .replace("a coworker", "another resident")
        } else {
            prompt
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn restaurant() -> Value {
        json!({"kind":"Restaurant"})
    }

    #[test]
    fn classroom_return_is_not_a_workplace_return() {
        let mut closed = restaurant();
        closed["lunch_event"] = json!({"kind":"closed_here","days_ago":1,"returned_to_class":true});
        let other = restaurant();
        for sides in [[&closed, &other], [&other, &closed]] {
            let pair = Reconsider::from_memory(sides).unwrap();
            for ask in [false, true] {
                let prompt = pair.wording(ask, true);
                assert!(prompt.contains("I went back to class."));
                assert!(prompt.contains("before class resumes."));
                assert!(!prompt.contains("work"));
            }
        }
        closed["lunch_event"] = json!({"kind":"heard_closed","days_ago":1});
        let prompt = Reconsider::from_memory([&closed, &other]).unwrap().wording(false, true);
        assert!(prompt.contains("another resident told me"));
        assert!(!prompt.contains("I went back"));
    }

    #[test]
    fn a_pair_requires_opposite_answers_for_one_destination_on_either_side() {
        for anchor in 0..=1 {
            for first in 0..=1 {
                let mut pair = [restaurant(), restaurant()];
                pair[anchor]["lunch_event"] = json!({
                    "kind":"closed_here", "days_ago":1, "returned_to_work":true
                });
                let mut request = Comparison {
                    school: false,
                    indices: [5, 3],
                    terms: "same cost".into(),
                    facts: ["left".into(), "right".into()],
                    familiar_and_new: false,
                    first: None,
                    start: Instant::now(),
                    reconsider: Reconsider::from_memory([&pair[0], &pair[1]]),
                };
                assert_eq!(request.labels(), ["yes", "no", "either"]);
                assert!(request.wording().contains("I went back to work."));
                assert!(request.wording().contains("first spot today?"));
                request.first = request.choice(first);
                assert_eq!(request.first, Some(request.indices[anchor ^ first]));
                assert!(
                    request
                        .wording()
                        .contains("other restaurant instead today?")
                );
                assert_eq!(request.labels(), ["yes", "no", "either"]);
                assert_eq!(request.choice(1 - first), request.first);
                assert_ne!(request.choice(first), request.first);
                assert_eq!(request.choice(2), None);
            }
        }
    }

    #[test]
    fn both_complementary_questions_keep_personal_and_reported_meals_distinct() {
        let mut closed = restaurant();
        closed["lunch_event"] = json!({"kind":"closed_here","days_ago":1});
        let mut other = restaurant();
        other["lunch_event"] = json!({"kind":"heard_meal","days_ago":1});
        for sides in [[&closed, &other], [&other, &closed]] {
            let pair = Reconsider::from_memory(sides).unwrap();
            for ask in [true, false] {
                let prompt = pair.wording(ask, false);
                assert!(prompt.contains("coworker told me they ate there"));
                assert!(!prompt.contains("I ate there"));
            }
        }
        other["lunch_facts"] = json!([{"kind":"heard_meal","days_ago":1},
            {"kind":"backup_visit","days_ago":3}]);
        assert!(Reconsider::from_memory([&closed, &other]).is_none());
        other["lunch_facts"] = Value::Null;
        other["lunch_event"] = Value::Null;
        other["last_meal"] = json!({"days_ago":1,"completed":true});
        closed["lunch_event"]["kind"] = json!("heard_closed");
        let pair = Reconsider::from_memory([&closed, &other]).unwrap();
        for ask in [true, false] {
            let prompt = pair.wording(ask, false);
            assert!(prompt.contains("coworker told me a lunch spot"));
            assert!(prompt.contains("I ate there yesterday."));
            assert!(!prompt.contains("I found"));
        }
    }

    #[test]
    fn direct_evidence_never_leaks_to_a_listener_or_hidden_menu() {
        let mut a = restaurant();
        let b = restaurant();
        a["past_closure"] = json!("yesterday");
        assert!(Reconsider::from_memory([&a, &b]).is_none());
        a["lunch_event"] = json!({"kind":"heard_closed","days_ago":1,"returned_to_work":true});
        let question = Reconsider::from_memory([&a, &b]).unwrap().wording(false, false);
        assert!(question.contains("my coworker told me"));
        assert!(!question.contains("I went back"));
        assert!(Reconsider::from_memory([&a, &a]).is_none());
        a["lunch_event"]["kind"] = json!("backup_visit");
        assert!(Reconsider::from_memory([&a, &b]).is_none());
        a["lunch_event"] = json!({"kind":"closed_here","days_ago":2});
        assert!(Reconsider::from_memory([&a, &b]).is_none());
        a["lunch_event"]["days_ago"] = json!(1);
        assert!(
            !Reconsider::from_memory([&a, &b])
                .unwrap()
                .wording(true, false)
                .contains("I went back")
        );
        a["last_meal"] = json!({"completed":true,"days_ago":1});
        assert!(Reconsider::from_memory([&a, &b]).is_none());
    }
}
