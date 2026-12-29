//! A frozen view of what a diner can know before leaving for lunch. Door
//! bearings are relative to the origin exit, not claims about route turns.
use super::*;

pub(super) struct Facts {
    side: &'static str,
    hours: [f32; 2],
    pickup: bool,
    scheduled: bool,
    last_meal: Option<(Day, bool)>,
    prior_finished: Option<Day>,
}

fn side(door: P2, normal: P2, target: P2) -> &'static str {
    let dx = target[0] - door[0];
    let dz = target[1] - door[1];
    let lateral = dx * normal[1] - dz * normal[0];
    let ahead = dx * normal[0] + dz * normal[1];
    if lateral.abs() > ahead.abs() {
        if lateral > 0. { "right" } else { "left" }
    } else if ahead > 0. {
        "ahead"
    } else {
        "behind"
    }
}

pub(super) fn capture(
    life: &LifeSim,
    c: &Citizen,
    offer: &Offer,
    meals: &[MealExperience],
    today: Day,
) -> Option<Vec<Facts>> {
    let origin = &life.places.get(offer.work.place_id)?.door;
    if !origin.normal.iter().all(|x| x.is_finite())
        || origin.normal[0].hypot(origin.normal[1]) < 0.01
    {
        return None;
    }
    offer
        .options
        .iter()
        .map(|option| {
            let place = life.places.get(option.place)?;
            let venue = life.venues.by_building(&place.building_id)?;
            let mut personal = meals.iter().rev().filter(|m| {
                m.cid == c.id
                    && m.day < today
                    && m.place == place.id
                    && m.building == place.building_id
            });
            let last_meal = personal.next().map(|m| (today - m.day, m.completed));
            let prior_finished = if matches!(last_meal, Some((_, false))) {
                personal.find(|m| m.completed).map(|m| today - m.day)
            } else {
                None
            };
            Some(Facts {
                side: side(origin.pos, origin.normal, place.door.pos),
                hours: place.open_hours,
                pickup: life.lunch_uses_pickup(venue),
                scheduled: offer.lunch.place_id == place.id,
                last_meal,
                prior_finished,
            })
        })
        .collect()
}

impl Facts {
    pub(super) fn describe(&self, row: &mut Value, history: bool) {
        row["direction"] = json!(self.side);
        row["open_hours"] = json!(self.hours);
        row["pickup"] = json!(self.pickup);
        row["scheduled"] = json!(self.scheduled);
        if history && let Some((days, completed)) = self.last_meal {
            row["last_meal"] = json!({"days_ago":days,"completed":completed});
            if let Some(days) = self.prior_finished {
                row["prior_finished_days_ago"] = json!(days);
            }
        }
    }
}

fn clock(hour: f64) -> String {
    let minutes = (hour * 60.).round() as u32;
    format!("{:02}:{:02}", minutes / 60, minutes % 60)
}

pub(super) fn question(c: &Citizen, offer: &Offer, item: &Value) -> String {
    let mut prompt = facts(c, offer, item);
    prompt.push_str(" Rate this one lunch for yourself. Choose excellent if you especially want it, good if it suits you, fair if acceptable, or poor if you would skip it. You can abstain.");
    prompt
}

pub(super) fn facts(c: &Citizen, offer: &Offer, item: &Value) -> String {
    let money = |key: &str| item[key].as_u64().unwrap() as f64 / 100.;
    let percent = |key: &str| item[key].as_f64().unwrap() * 100.;
    let minutes = (offer.back.start_hour - offer.lunch.start_hour) * 60.;
    let direction = item["direction"].as_str().unwrap();
    let service = if item["pickup"] == true {
        "collect it yourself"
    } else {
        "served at the table"
    };
    let (origin, return_to) = if from_school(offer) { ("school", "class") } else { ("office", "work") };
    let mut prompt = format!(
        "You have a {minutes:.0}-minute lunch break. Your wallet holds USD {:.2}. Your hunger is {:.0}% and energy {:.0}%. Your patience is {:.0}% and punctuality {:.0}%. The {} is {direction} of your {origin} exit when facing outside. It opens {} to {}. A sandwich costs USD {:.2}; {}. Walking there and back outdoors takes about {} seconds. You must return to {return_to}.",
        money("balance_cents"),
        percent("hunger"),
        percent("energy"),
        c.personality.patience * 100.,
        c.personality.punctuality * 100.,
        item["kind"].as_str().unwrap(),
        clock(item["open_hours"][0].as_f64().unwrap()),
        clock(item["open_hours"][1].as_f64().unwrap()),
        money("price_cents"),
        service,
        item["round_trip_s"]
    );
    if item["scheduled"] == true {
        prompt.push_str(" This is the place on today's calendar.");
    }
    if let Some(n) = item["prior"].as_u64() {
        if n == 0 {
            prompt.push_str(" You have no recent lunch visit here.");
        } else {
            prompt.push_str(&format!(
                " You visited {n} time(s) recently, last {} day(s) ago.",
                item["days_ago"]
            ));
        }
    }
    // This report describes a bearing from a coworker's office.
    if !from_school(offer) && let Some(note) = item["heard_lunch"].as_str() {
        prompt.push(' ');
        prompt.push_str(note);
    }
    if let Some(days) = item["full_days_ago"].as_u64() {
        prompt.push_str(&format!(" When you checked {days} day(s) ago they had no free seats. That was then."));
    }
    if let Some(note) = item["past_closure"].as_str() {
        prompt.push(' ');
        prompt.push_str(note);
    }
    if let Some(meal) = item.get("last_meal") {
        let days = meal["days_ago"].as_u64().unwrap();
        prompt.push_str(&format!(" You paid for a sandwich here {days} day(s) ago."));
        if meal["completed"] == true {
            prompt.push_str(" You finished it.");
        } else if let Some(days) = item["prior_finished_days_ago"].as_u64() {
            prompt.push_str(&format!(" You finished a lunch here {days} day(s) ago."));
        }
    }
    prompt
}
