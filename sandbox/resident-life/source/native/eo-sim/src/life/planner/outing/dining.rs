//! Ground the lunch menu in a walking survey, a price and available chairs.
//! A choice holds neither a chair nor money. Recheck both at departure.
use super::*;
use crate::navigation::WalkMap;
use std::{sync::Weak, task::Poll};

mod experience;
mod preferences;
pub(super) mod rating;
pub(super) use experience::{MealExperience, validate_meals};
#[cfg(test)]
pub(super) mod tests;

pub(super) const LETTERS: [&str; 3] = ["A", "B", "C"];
pub(super) const SURVEY_LIMIT: usize = 8;

// Use the actual surveyed origin. An adult student's generated work ID
// and occupation do not establish which block they are leaving.
fn from_school(offer: &Offer) -> bool {
    offer.work.place_kind == PlaceKind::School
}

#[derive(Default)]
pub(super) struct Dining {
    rotation: usize,
    grounded: bool,
    interest: bool,
    ballot: bool,
    compare: bool,
    // Object IDs are process-local. Keep one live payment per diner to
    // match completion, without reviving a half-eaten meal at restart.
    payments: std::collections::BTreeMap<CitizenId, (Day, u64)>,
    pub(super) independent: bool,
    pub(super) trial: Option<rating::Trial>,
    pub(super) survey: Option<Survey>,
}
struct Checked {
    option: Candidate,
    price: u32,
    seats: usize,
    seconds: u32,
}
struct Leg {
    option: Candidate,
    path: sidewalk::Probe,
    links_m: f64,
}
pub(super) struct Survey {
    resident: usize,
    offer: Offer,
    generation: Weak<()>,
    map: Weak<WalkMap>,
    start: [f64; 2],
    link_m: f64,
    queue: VecDeque<Candidate>,
    current: Option<Leg>,
    checked: Vec<Checked>,
}

pub(super) fn link(net: &Network, p: [f64; 2]) -> Option<([f64; 2], f64)> {
    let anchor = sidewalk::local_anchor(net, p, 5.)?;
    net.walk_map
        .as_ref()?
        .entrance_link(p, anchor)
        .then(|| (anchor, distance(p, anchor)))
}
pub(super) fn current(net: &Network, g: &Weak<()>, map: &Weak<WalkMap>) -> bool {
    g.ptr_eq(&Arc::downgrade(&net.walk_delivery))
        && net
            .walk_map
            .as_ref()
            .is_some_and(|m| map.ptr_eq(&Arc::downgrade(m)))
}

impl Survey {
    pub(super) fn new(
        life: &LifeSim,
        net: &Network,
        resident: usize,
        mut offer: Offer,
    ) -> Option<Self> {
        let (start, link_m) = link(net, life.places.get(offer.work.place_id)?.door.pos)?;
        let queue = std::mem::take(&mut offer.options).into();
        Some(Self {
            resident,
            offer,
            generation: Arc::downgrade(&net.walk_delivery),
            map: Arc::downgrade(net.walk_map.as_ref()?),
            start,
            link_m,
            queue,
            current: None,
            checked: Vec::new(),
        })
    }
    fn begin(&self, life: &LifeSim, net: &Network, c: &Citizen, option: Candidate) -> Option<Leg> {
        let (price, _) = life.posted_meal(option.place)?;
        if price > life.resident_balance_cents(c.id)? {
            return None;
        }
        let (end, last) = link(net, life.places.get(option.place)?.door.pos)?;
        let links_m = self.link_m + last;
        Some(Leg {
            option,
            path: sidewalk::Probe::new(net, self.start, end, 600. - links_m)?,
            links_m,
        })
    }
    // At most one route search or five metres of support checks per tick.
    fn advance(&mut self, life: &LifeSim, net: &Network, c: &Citizen) -> Poll<()> {
        if self.checked.len() == LETTERS.len() {
            return Poll::Ready(());
        }
        if let Some(mut leg) = self.current.take() {
            match leg.path.advance(net) {
                Poll::Ready(Some(path)) => {
                    let m = path.meters + leg.links_m;
                    let seconds = (2. * m / c.cruise_speed.max(0.5)).ceil() as u32;
                    let id = leg.option.place;
                    let lunch = self.offer.lunch.start_hour;
                    if f64::from(seconds) + 900. <= (self.offer.back.start_hour - lunch) * 3600.
                        && let Some(p) = life.places.get(id)
                        && p.is_open(lunch + (f64::from(seconds) * 0.5 + 420.) / 3600.)
                        && let Some((price, seats)) = life.posted_meal(id)
                        && life
                            .resident_balance_cents(c.id)
                            .is_some_and(|v| v >= price)
                    {
                        leg.option.meters = m;
                        self.checked.push(Checked {
                            option: leg.option,
                            price,
                            seats,
                            seconds,
                        });
                    }
                }
                Poll::Ready(None) => {}
                Poll::Pending => self.current = Some(leg),
            }
        } else if let Some(option) = self.queue.pop_front() {
            self.current = self.begin(life, net, c, option);
        } else {
            return Poll::Ready(());
        }
        Poll::Pending
    }
    fn finish(mut self, life: &LifeSim, c: &Citizen, rotation: usize) -> Option<Offer> {
        let balance = life.resident_balance_cents(c.id)?;
        self.checked.retain_mut(|row| {
            let Some((price, seats)) = life.posted_meal(row.option.place) else {
                return false;
            };
            row.seats = seats;
            price == row.price && price <= balance
        });
        let count = self.checked.len();
        if count < 2 {
            return None;
        }
        let offset = (c.id as usize % count + rotation % count) % count;
        self.checked.rotate_left(offset);
        let mut details = Vec::with_capacity(count);
        for row in self.checked {
            self.offer.options.push(row.option);
            details.push((row.price, row.seats, row.seconds));
        }
        let d = life.daily_drives(c.id)?;
        self.offer.menu = Some(Menu {
            generation: self.generation,
            map: self.map,
            details,
            balance,
            hunger: d.hunger,
            energy: d.energy,
            context: None,
        });
        Some(self.offer)
    }
}

pub(super) struct Menu {
    generation: Weak<()>,
    map: Weak<WalkMap>,
    details: Vec<(u32, usize, u32)>,
    balance: u32,
    hunger: f32,
    energy: f32,
    context: Option<Vec<preferences::Facts>>,
}
impl Menu {
    pub(super) fn price(&self, selected: usize) -> Option<u32> {
        self.details.get(selected).map(|&(price, _, _)| price)
    }

    pub(super) fn current(
        &self,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        id: PlaceId,
        selected: usize,
    ) -> bool {
        current(net, &self.generation, &self.map)
            && self.details.get(selected).is_some_and(|&(price, _, _)| {
                life.resident_balance_cents(c.id)
                    .is_some_and(|v| v >= price)
                    && life
                        .posted_meal(id)
                        .is_some_and(|(now, n)| now == price && n > 0)
            })
    }
    pub(super) fn prompt(
        &self,
        c: &Citizen,
        r: &Resident,
        o: &Offer,
        today: Day,
        memories: Option<&[closed_lunch::Record]>,
    ) -> (String, Value) {
        let history = memories.is_some();
        let mut lines = Vec::new();
        let mut data = Vec::new();
        for (i, item) in o.options.iter().enumerate() {
            let (price, seats, seconds) = self.details[i];
            let choice = LETTERS[i];
            let episode = memories.filter(|_| history).and_then(|rows| {
                closed_lunch::recollect(rows, c.id, today, item.place)
            });
            let disruption = episode.as_ref().map(|e| e.text.as_str());
            let prior = r
                .visits
                .iter()
                .filter(|v| v.place == item.place && v.day < today);
            let n = prior.clone().count();
            let age = prior.last().map(|v| today.saturating_sub(v.day));
            if let Some(facts) = &self.context {
                // Private capacity checks belong to the departure gate. A
                // resident at the origin cannot inspect the room remotely.
                let mut row = json!({
                    "choice":choice,"place":item.place,"kind":format!("{:?}",item.kind),
                    "price_cents":price,"round_trip_s":seconds,"meters":item.meters,
                    "prior":history.then_some(n),"days_ago":history.then_some(age).flatten(),
                    "balance_cents":self.balance,"hunger":self.hunger,"energy":self.energy,
                });
                facts[i].describe(&mut row, history);
                if let Some(e) = &episode {
                    row["past_closure"] = json!(e.text);
                    row["lunch_event"] = e.primary();
                    row["lunch_facts"] = json!(e.facts);
                }
                data.push(row);
                continue;
            }
            let mut recall = if history {
                age.map(|days| format!(", {n} recent visits, last {days} day(s) ago"))
                    .unwrap_or_else(|| ", no recent visits".into())
            } else {
                String::new()
            };
            if let Some(note) = &disruption {
                recall.push_str(". ");
                recall.push_str(note);
            }
            lines.push(format!("{choice} {:?} USD {:.2}, {seconds}s walking there and back, {seats} seats free{recall}",
                item.kind, f64::from(price)/100.));
            data.push(
                json!({"choice":choice,"place":item.place,"kind":format!("{:?}",item.kind),
                "price_cents":price,"seats":seats,"round_trip_s":seconds,"meters":item.meters,
                "prior":history.then_some(n),"days_ago":history.then_some(age).flatten(),
                "balance_cents":self.balance,"hunger":self.hunger,"energy":self.energy}),
            );
            if let Some(e) = &episode {
                data[i]["past_closure"] = json!(e.text);
                data[i]["lunch_facts"] = json!(e.facts);
            }
        }
        if self.context.is_some() {
            return (
                "Evaluate each lunch separately. Decline a poor fit or an unresolved tie.".into(),
                Value::Array(data),
            );
        }
        let (break_kind, return_to) = if from_school(o) { ("school", "class") } else { ("work", "work") };
        let prompt = format!(
            "Choose where to eat on your {:.0} minute {break_kind} break. Occupation {:?}. \
            Wallet USD {:.2}. Hunger {:.0}%, energy {:.0}%, punctuality {:.0}%, patience {:.0}%. \
            Each serves a sandwich. Walking times exclude indoor paths. You must get back to {return_to}. \
            {}. Pick one letter or abstain in JSON.",
            (o.back.start_hour - o.lunch.start_hour) * 60.,
            c.profile.occupation,
            f64::from(self.balance) / 100.,
            self.hunger * 100.,
            self.energy * 100.,
            c.personality.punctuality * 100.,
            c.personality.patience * 100.,
            lines.join(". ")
        );
        (prompt, Value::Array(data))
    }
}

impl Outings {
    pub(super) fn survey_next(
        &mut self,
        life: &LifeSim,
        net: &Network,
        hour: f64,
        time: f64,
    ) -> Option<(usize, Offer)> {
        let dining = self.dining.as_mut()?;
        let mut survey = dining.survey.take()?;
        let k = survey.resident;
        let r = self.residents.get(k)?;
        let c = life.citizens.get(r.index)?;
        if !(r.matches(c)
            && survey.offer.valid(life, c, hour, time)
            && current(net, &survey.generation, &survey.map))
        {
            return None;
        }
        if survey.advance(life, net, c).is_pending() {
            dining.survey = Some(survey);
            return None;
        }
        if let Some(mut offer) = survey.finish(life, c, dining.rotation) {
            if dining.grounded {
                let facts = preferences::capture(
                    life,
                    c,
                    &offer,
                    &self.meals,
                    offer.day.saturating_add(self.day_offset),
                )?;
                offer.menu.as_mut()?.context = Some(facts);
            }
            return Some((k, offer));
        }
        let today = day(hour, time);
        self.residents[k].asked = Some(today);
        self.log(
            json!({"event":"outing_no_choice","citizen":c.id,"day":today.saturating_add(self.day_offset),
            "time":time,"reason":"fewer than two affordable supported options"}),
        );
        None
    }
}

impl LifeSim {
    /// Ask about each publicly posted lunch independently. Private service
    /// capacity stays in the native feasibility check. Only confirmed meal
    /// experiences may influence subsequent questions.
    pub fn set_grounded_dining_preferences(&mut self, enabled: bool) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .filter(|o| !o.started && o.lunch_enabled)
            .and_then(|o| o.dining.as_mut())
            .ok_or_else(|| anyhow::anyhow!("configure a dining survey before stepping"))?;
        o.grounded = enabled;
        if enabled {
            o.independent = true;
        }
        Ok(())
    }

    /// Add the same verified price and walking ranges to each independent rating.
    pub fn set_lunch_interest(&mut self, enabled: bool) -> anyhow::Result<()> {
        let d = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .filter(|o| !o.started && o.lunch_enabled)
            .and_then(|o|o.dining.as_mut())
            .filter(|d| !enabled || d.grounded && d.independent)
            .ok_or_else(||anyhow::anyhow!("set up independent grounded meals before interest"))?;
        d.interest = enabled;
        Ok(())
    }

    /// When top ratings tie, compare the same lunch addresses in every letter position.
    pub fn set_lunch_ballot(&mut self, enabled: bool) -> anyhow::Result<()> {
        let d = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .filter(|o| !o.started && o.lunch_enabled)
            .and_then(|o|o.dining.as_mut())
            .filter(|d| !enabled || d.grounded && d.independent)
            .ok_or_else(||anyhow::anyhow!("set up independent grounded meals before ballot"))?;
        d.ballot = enabled;
        Ok(())
    }

    /// Optional second look at genuinely tied, equally close places on
    /// opposite sides of the office. Never change an accepted rating.
    pub fn set_lunch_comparison(&mut self, enabled: bool) -> anyhow::Result<()> {
        let d = self.planner.as_mut().and_then(|p| p.outings.as_mut())
            .filter(|o| !o.started && o.lunch_enabled)
            .and_then(|o|o.dining.as_mut())
            .filter(|d| !enabled || d.grounded && d.independent)
            .ok_or_else(||anyhow::anyhow!("set up independent grounded meals before comparison"))?;
        d.compare = enabled;
        Ok(())
    }

    /// Use posted table meals for lunch offers. The optional cyclic offset
    /// provides a presentation-order control without changing any walk.
    pub fn set_dining_choices(&mut self, rotation: usize) -> anyhow::Result<()> {
        let o = self
            .planner
            .as_mut()
            .and_then(|p| p.outings.as_mut())
            .ok_or_else(|| anyhow::anyhow!("missing lunch roster"))?;
        anyhow::ensure!(
            !o.started && o.lunch_enabled,
            "configure before stepping lunch residents"
        );
        o.dining = Some(Dining {
            rotation,
            ..Default::default()
        });
        Ok(())
    }
}
