//! Optional, menu-relative wording for the existing individual lunch ratings.
//! No scores, rankings, choice labels, schedules or memory are changed here.
//! Build once from the frozen grounded survey, before the first request.
//! All three offers share the same public price and walking-time ranges.
//! A first visit remains unknown when the history control hides it.

use super::*;

#[derive(Clone, Copy)]
struct Range {
    min: u64,
    max: u64,
}

impl Range {
    fn from(rows: &[Value], key: &str) -> Option<Self> {
        let mut values = rows.iter().map(|r| r[key].as_u64());
        let first = values.next()??;
        let mut range = Self { min: first, max: first };
        for value in values {
            let value = value?;
            range.min = range.min.min(value);
            range.max = range.max.max(value);
        }
        Some(range)
    }
}

fn money(cents: u64) -> String {
    format!("${}.{:02}", cents / 100, cents % 100)
}

fn context(rows: &[Value]) -> Option<String> {
    let prices = Range::from(rows, "price_cents")?;
    let times = Range::from(rows, "round_trip_s")?;
    let price = if prices.min == prices.max {
        format!("all cost {}", money(prices.min))
    } else {
        format!("prices range from {} to {}", money(prices.min), money(prices.max))
    };
    let walk = if times.min == times.max {
        format!("all take {}s of round-trip walking", times.min)
    } else {
        format!("round-trip walks range from {} to {}s", times.min, times.max)
    };
    Some(format!("For today's available lunches, {price} and {walk}."))
}

fn personal(c: &Citizen, item: &Value) -> Option<String> {
    let bill = item["price_cents"].as_u64()?;
    let left = item["balance_cents"].as_u64()?.checked_sub(bill)?;
    let mut note = format!("You would have {} left after this lunch.", money(left));
    if item["kind"] == "Cafe" && item["place"].as_u64() == Some(u64::from(c.favorite_cafe)) {
        note.push_str(" This is your favorite cafe.");
    }
    // A zero means only that this resident has no recent record here. Do
    // not infer a first-ever visit, enjoyment, or a preference for novelty.
    if item["prior"].as_u64() == Some(0) {
        note.push_str(" Would trying somewhere different appeal today?");
    } else if item["prior"].as_u64().is_some_and(|n| n > 0) {
        note.push_str(" Would returning appeal today?");
    }
    Some(note)
}

/// Only use these words for a complete grounded survey. The original
/// prompt supplies current needs, service, calendar and private history.
/// The same facts appear in the receipt and stay attached to each place.
pub(super) fn prompts(c: &Citizen, offer: &Offer, options: &Value) -> Option<Vec<String>> {
    let menu = offer.menu.as_ref()?;
    menu.context.as_ref()?;
    let rows = options.as_array()?;
    if rows.len() != offer.options.len() || rows.len() != menu.details.len()
        || rows.len() < 2 || rows.len() > LETTERS.len()
    {
        return None;
    }
    let basis = context(rows)?;
    rows.iter().enumerate().map(|(i, item)| {
        let (price, _, seconds) = menu.details[i];
        if item["place"] != offer.options[i].place
            || item["price_cents"].as_u64() != Some(u64::from(price))
            || item["round_trip_s"].as_u64() != Some(u64::from(seconds))
            || item["balance_cents"].as_u64() != Some(u64::from(menu.balance))
            || item["direction"].as_str().is_none()
        {
            return None;
        }
        let note = personal(c, item)?;
        let facts = preferences::facts(c, offer, item);
        Some(format!(
            "{basis} {facts} {note} Rate this place. Excellent is worth a special trip, good is appealing, fair is acceptable, poor is unappealing. Equal ratings are fine. If unsure, abstain."
        ))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::tests::{finish, survey, town};

    fn survey_words(rotation: usize, history: bool) -> Vec<(u32, String)> {
        let (mut life, net) = town();
        life.set_dining_choices(0).unwrap();
        life.set_grounded_dining_preferences(true).unwrap();
        let mut offer = finish(survey(&life, &net), &life, &net, rotation).unwrap();
        let c = &life.citizens[0];
        let outings = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let facts = preferences::capture(&life, c, &offer, &outings.meals, 1).unwrap();
        let menu = offer.menu.as_mut().unwrap();
        menu.context = Some(facts);
        let (_, rows) = offer.menu.as_ref().unwrap().prompt(
            c, &outings.residents[0], &offer, 1, history.then_some(&[]),
        );
        let words = prompts(c, &offer, &rows).unwrap();
        let mut mismatch = rows.clone();
        mismatch[0]["price_cents"] = json!(1);
        assert!(prompts(c, &offer, &mismatch).is_none());
        let mut result: Vec<_> = offer.options.iter().map(|o| o.place).zip(words).collect();
        result.sort_by_key(|(place, _)| *place);
        result
    }

    #[test]
    fn lunch_interest_keeps_rotation_private_history_and_prices() {
        let visible = survey_words(0, true);
        assert_eq!(visible, survey_words(1, true));
        assert_eq!(visible, survey_words(2, true));
        let hidden = survey_words(0, false);
        for ((_, a), (_, b)) in visible.iter().zip(hidden.iter()) {
            assert!(a.contains("prices range from $3.00 to $6.00"));
            assert!(a.contains("left after this lunch"));
            assert!(a.contains("trying somewhere different"));
            assert!(!b.contains("trying somewhere different"));
            assert!(!b.contains("recent lunch visit"));
            assert!(!a.contains("free seats"));
            assert!(a.contains("abstain"));
        }
    }

    #[test]
    fn lunch_interest_equal_offers_are_not_given_artificial_differences() {
        let rows = vec![json!({"price_cents":475,"round_trip_s":33}); 2];
        let summary = context(&rows).unwrap();
        assert!(summary.contains("all cost $4.75"));
        assert!(summary.contains("all take 33s"));
        let (life, _) = town();
        let c = &life.citizens[0];
        let mut row = json!({"kind":"Cafe","place":c.favorite_cafe,
            "price_cents":475,"balance_cents":866,"prior":0});
        let note = personal(c, &row).unwrap();
        assert!(note.contains("$3.91") && note.contains("favorite cafe"));
        row["kind"] = json!("Restaurant");
        row["prior"] = json!(2);
        let note = personal(c, &row).unwrap();
        assert!(!note.contains("favorite cafe") && note.contains("returning"));
        row["balance_cents"] = json!(474);
        assert!(personal(c, &row).is_none());
    }
}
