//! Wording-only experiment for the existing two independent ratings.
//! Both variants use the same frozen descriptions. Optional local receipts
//! keep the two prompts in offered-action order, never in submission order.
use serde_json::{Value, json};

const ORIGINAL: &str = "Rate interest: eager, willing, reluctant, avoid. Abstain if unsure.";
const ACTION_FIRST: &str = "How do you feel about this plan? Choose one: eager (I want to), willing (fine with it), reluctant (only if needed), avoid (I'd rather not), abstain (I can't judge).";

pub(super) fn prompts(base: &str, actions: [String; 2], facts: &mut Value) -> [String; 2] {
    let action_first = std::env::var("EO_EVENING_ACTION_FIRST").as_deref() == Ok("1");
    let capture = std::env::var("EO_EVENING_PROMPT_PAIRS").as_deref() == Ok("1");
    render(base, actions, facts, action_first, capture)
}

fn render(
    base: &str,
    actions: [String; 2],
    facts: &mut Value,
    action_first: bool,
    capture: bool,
) -> [String; 2] {
    let action = actions.each_ref().map(|line| {
        line.split_once(" means ").map_or(line.as_str(), |(_, text)| text)
    });
    let original = || action.map(|text| format!("{base}{ORIGINAL} {text}"));
    let revised = || action.map(|text| format!("{base}{text} {ACTION_FIRST}"));
    if capture {
        // Only after_work_offer/reply receive this metadata. The worker
        // sees one user prompt, never the other action or the control.
        let legacy = original();
        let variant = revised();
        facts["prompt_study"] = json!({
            "original": legacy, "action_first": variant,
            "active": if action_first { "action_first" } else { "original" }
        });
        return if action_first { variant } else { legacy };
    }
    if action_first { revised() } else { original() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::tests::{fixture, ready};

    #[test]
    fn evening_wording_preserves_facts_and_action_order_in_both_surveys() {
        for dinner in [false, true] {
            let (life, net) = fixture(dinner);
            let hour = if dinner { 18.8 } else { 16.8 };
            let me = &life.planner.as_ref().unwrap().outings.as_ref().unwrap().residents[0];
            let mut first = None;
            for reverse in [false, true] {
                let plan = ready(&life, &net, hour, reverse);
                for history in [false, true] {
                    let (base, actions, facts) = plan.descriptions(
                        &life, &life.citizens[0], history, me, hour,
                    ).unwrap();
                    let mut observed = facts.clone();
                    let legacy = render(&base, actions.clone(), &mut observed, false, false);
                    assert_eq!(observed, facts);
                    let variant = render(&base, actions.clone(), &mut observed, true, false);
                    assert_eq!(observed, facts);
                    for i in 0..2 {
                        let text = actions[i].split_once(" means ").unwrap().1;
                        assert_eq!(legacy[i], format!("{base}{ORIGINAL} {text}"));
                        assert_eq!(variant[i], format!("{base}{text} {ACTION_FIRST}"));
                        assert_ne!(variant[i], variant[1 - i]);
                        assert!(!variant[i].contains(" means "));
                        assert!(!variant[i].contains(actions[1 - i].split_once(" means ").unwrap().1));
                    }
                    if history {
                        if let Some(previous) = &first {
                            assert_eq!(&variant, previous);
                        } else {
                            first = Some([variant[1].clone(), variant[0].clone()]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn evening_wording_capture_is_local_and_preserves_the_exact_active_pair() {
        let actions = ["shop means walk to the market.".into(), "home means go home.".into()];
        for active in [false, true] {
            let mut facts = json!({"history":false,"balance":1400});
            let before = facts.clone();
            let selected = render("Off work. ", actions.clone(), &mut facts, active, true);
            let study = facts.as_object_mut().unwrap().remove("prompt_study").unwrap();
            assert_eq!(facts, before);
            let field = if active { "action_first" } else { "original" };
            assert_eq!(study["active"], field);
            assert_eq!(study[field], json!(selected));
            assert_eq!(study["original"], json!(render("Off work. ", actions.clone(), &mut facts, false, false)));
            assert_eq!(study["action_first"], json!(render("Off work. ", actions.clone(), &mut facts, true, false)));
        }
    }

    #[test]
    fn evening_wording_keeps_one_short_choice_and_all_five_labels() {
        // Only the prompt changes. No explanation, second field or extra
        // output tokens are requested. Bound the extra prompt bytes.
        for name in ["eager", "willing", "reluctant", "avoid", "abstain"] {
            assert_eq!(ACTION_FIRST.matches(name).count(), 1);
        }
        assert!(ACTION_FIRST.len() <= ORIGINAL.len() + 110);
        assert!(!ACTION_FIRST.contains("explain"));
    }
}
