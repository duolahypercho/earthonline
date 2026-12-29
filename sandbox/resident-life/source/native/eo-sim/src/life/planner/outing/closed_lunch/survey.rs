//! Hold only geometry receipts and weak network identity across ticks.
use super::*;
use crate::navigation::WalkMap;
use std::{sync::Weak, task::Poll};

const MAX_OPTIONS: usize = 2;
const LABELS: [&str; 2] = ["A", "B"];
const RADIUS: f64 = 72.;
const RESERVE: f64 = 900.;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct OptionRow {
    pub(super) id: PlaceId,
    pub(super) price: u32,
    out: f64,
    back: f64,
}

enum Stage {
    Next,
    Out {
        id: PlaceId,
        end: [f64; 2],
        door: f64,
        probe: sidewalk::Probe,
    },
    Back {
        id: PlaceId,
        out: f64,
        door: f64,
        probe: sidewalk::Probe,
    },
}

pub(super) struct Survey {
    generation: Weak<()>,
    map: Weak<WalkMap>,
    from: [f64; 2],
    back: ScheduleBlock,
    return_point: [f64; 2],
    return_link: f64,
    queue: std::vec::IntoIter<PlaceId>,
    stage: Stage,
    rows: Vec<OptionRow>,
}

fn available(life: &LifeSim, net: &Network, c: &Citizen, id: PlaceId, hour: f64) -> Option<u32> {
    let p = life.places.get(id)?;
    if !restaurant(life, id) || closed(life, id, hour) || !usable(life, net, id) || !p.is_open(hour)
    {
        return None;
    }
    let (price, _) = life.posted_meal(id)?;
    (life.resident_balance_cents(c.id)? >= price).then_some(price)
}

fn fits(
    life: &LifeSim,
    net: &Network,
    c: &Citizen,
    row: OptionRow,
    hour: f64,
    deadline: f64,
) -> bool {
    let speed = c.cruise_speed.min(1.4);
    if !speed.is_finite() || speed < 0.5 {
        return false;
    }
    let leave = hour + (row.out / speed + RESERVE) / 3600.;
    leave + row.back / speed / 3600. <= deadline
        && available(life, net, c, row.id, hour) == Some(row.price)
        && life.places.get(row.id).is_some_and(|p| p.is_open(leave))
}

impl Survey {
    pub(super) fn new(
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        closed: PlaceId,
        only: Option<PlaceId>,
    ) -> Option<Self> {
        let back = return_block(life, c, c.active_block)?;
        let (return_point, return_link) = dining::link(net, life.places.get(back.place_id)?.door.pos)?;
        let from = c.pos;
        let mut ids = if let Some(id) = only {
            vec![id]
        } else {
            [PlaceKind::Restaurant, PlaceKind::Cafe]
                .into_iter()
                .flat_map(|k| {
                    life.places
                        .places_of_kind_in_radius(k, from[0], from[1], RADIUS)
                })
                .filter(|&id| id != closed)
                .collect::<Vec<_>>()
        };
        ids.sort_by(|&a, &b| {
            let d = |id| distance(from, life.places.get(id).unwrap().door.pos);
            d(a).total_cmp(&d(b)).then(a.cmp(&b))
        });
        ids.truncate(8);
        Some(Self {
            generation: Arc::downgrade(&net.walk_delivery),
            map: Arc::downgrade(net.walk_map.as_ref()?),
            from,
            back,
            return_point,
            return_link,
            queue: ids.into_iter(),
            stage: Stage::Next,
            rows: Vec::new(),
        })
    }

    fn current(&self, life: &LifeSim, net: &Network, c: &Citizen) -> bool {
        dining::current(net, &self.generation, &self.map)
            && return_block(life, c, c.active_block) == Some(self.back)
            && distance(c.pos, self.from) < 0.02
    }

    fn return_label(&self) -> &'static str {
        if self.back.place_kind == PlaceKind::School { "class" } else { "work" }
    }

    pub(super) fn advance(
        &mut self,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        hour: f64,
        deadline: f64,
    ) -> Poll<Vec<OptionRow>> {
        if !self.current(life, net, c) {
            return Poll::Ready(Vec::new());
        }
        match std::mem::replace(&mut self.stage, Stage::Next) {
            Stage::Next => {
                if self.rows.len() == MAX_OPTIONS || self.queue.len() == 0 {
                    self.rows.retain(|&r| fits(life, net, c, r, hour, deadline));
                    return Poll::Ready(std::mem::take(&mut self.rows));
                }
                let id = self.queue.next().unwrap();
                if available(life, net, c, id, hour).is_some()
                    && let Some(p) = life.places.get(id)
                    && distance(self.from, p.door.pos) <= RADIUS
                    && let Some((end, door)) = dining::link(net, p.door.pos)
                    && let Some(probe) = sidewalk::Probe::new(net, self.from, end, 80.)
                {
                    self.stage = Stage::Out {
                        id,
                        end,
                        door,
                        probe,
                    };
                }
            }
            Stage::Out {
                id,
                end,
                door,
                mut probe,
            } => match probe.advance(net) {
                Poll::Pending => {
                    self.stage = Stage::Out {
                        id,
                        end,
                        door,
                        probe,
                    }
                }
                Poll::Ready(Some(path)) => {
                    if let Some(probe) = sidewalk::Probe::new(net, end, self.return_point, 80.) {
                        self.stage = Stage::Back {
                            id,
                            out: path.meters + door,
                            door,
                            probe,
                        };
                    }
                }
                Poll::Ready(None) => {}
            },
            Stage::Back {
                id,
                out,
                door,
                mut probe,
            } => match probe.advance(net) {
                Poll::Pending => {
                    self.stage = Stage::Back {
                        id,
                        out,
                        door,
                        probe,
                    }
                }
                Poll::Ready(Some(path)) => {
                    if let Some(price) = available(life, net, c, id, hour) {
                        let row = OptionRow {
                            id,
                            price,
                            out,
                            back: path.meters + door + self.return_link,
                        };
                        if fits(life, net, c, row, hour, deadline) {
                            self.rows.push(row);
                        }
                    }
                }
                Poll::Ready(None) => {}
            },
        }
        Poll::Pending
    }
}

pub(super) struct Reply {
    pub row: Option<OptionRow>,
    pub status: &'static str,
    pub choice: Option<&'static str>,
    pub elapsed_ms: u64,
}

pub(super) struct Decision {
    survey: Survey,
    rows: Vec<OptionRow>,
    _owner: Arc<()>,
    reply: Mutex<Receiver<ChoiceResult>>,
    sent: Instant,
}

#[cfg(test)]
pub(super) fn test_decision(
    survey: Survey,
    row: OptionRow,
    reply: Receiver<ChoiceResult>,
) -> Decision {
    Decision {
        survey,
        rows: vec![row],
        _owner: Arc::new(()),
        reply: Mutex::new(reply),
        sent: Instant::now(),
    }
}

impl Decision {
    pub(super) fn ask(
        survey: Survey,
        rows: Vec<OptionRow>,
        worker: &WorldMindWorker,
        life: &LifeSim,
        c: &Citizen,
        target: PlaceId,
        day: Day,
        deadline: f64,
        hour: f64,
        time: f64,
        history: &[Record],
    ) -> Option<(Self, Value)> {
        if rows.is_empty() {
            return None;
        }
        let activity = survey.return_label();
        let single = ["A", activity];
        let both = ["A", "B", activity];
        let labels = if rows.len() == 1 {
            &single[..]
        } else {
            &both[..]
        };
        let balance = life.resident_balance_cents(c.id)?;
        let needs = life.daily_drives(c.id).or_else(|| life.citizen_drives(c.id));
        let mut prompt = format!(
            "Your lunch place is closed. You have {:.0} minutes until {activity} and ${:.2} in your wallet. ",
            (deadline - hour) * 60.,
            f64::from(balance) / 100.
        );
        if let Some(d) = &needs {
            prompt.push_str(&format!(
                "Hunger {:.0}% (100% means very hungry), energy {:.0}%. ",
                d.hunger * 100., d.energy * 100.
            ));
        }
        let mut options = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let p = life.places.get(r.id)?;
            let info = recall(history, c.id, day, r.id);
            let label = labels[i];
            prompt.push_str(&format!(
                "{label} offers a ${:.2} sandwich at a {:?}, {:.0} m away and {:.0} m back to {activity}. ",
                f64::from(r.price) / 100., p.kind, r.out, r.back
            ));
            if let Some(note) = &info {
                prompt.push_str(note);
                prompt.push(' ');
            }
            options.push(json!({"choice":label,"place":r.id,"price_cents":r.price,
                "out_m":r.out,"return_m":r.back,"memory":info}));
        }
        prompt.push_str(&format!("Or choose {activity} to head back now without lunch. What would you do?"));
        let payload = MindPromptPayload {
            citizen_id: c.id,
            citizen_name: String::new(),
            submitted_at_sim_s: time,
            urgency: Urgency::Routine,
            trigger: "lunch_recovery".into(),
            system_prompt: String::new(),
            user_prompt: prompt.clone(),
            choices: None,
        };
        let owner = Arc::new(());
        let reply = worker.submit_choice(
            payload,
            labels,
            Duration::from_secs(12),
            Arc::downgrade(&owner),
        )?;
        let event = json!({"event":"lunch_recovery_offer","citizen":c.id,"day":day,"time":time,
            "closed":target,"options":options,"return_to":survey.back.place_id,"prompt":prompt,
            "balance_cents":balance,"remaining_s":(deadline-hour)*3600.,
            "hunger":needs.as_ref().map(|d|d.hunger),"energy":needs.as_ref().map(|d|d.energy)});
        Some((
            Self {
                survey,
                rows,
                _owner: owner,
                reply: Mutex::new(reply),
                sent: Instant::now(),
            },
            event,
        ))
    }

    pub(super) fn poll(
        &mut self,
        life: &LifeSim,
        net: &Network,
        c: &Citizen,
        hour: f64,
        deadline: f64,
    ) -> Poll<Reply> {
        let elapsed = self.sent.elapsed();
        let done = |status, choice, row| Poll::Ready(Reply {
            row, status, choice, elapsed_ms: elapsed.as_millis() as u64,
        });
        if !self.survey.current(life, net, c) {
            return done("stale", None, None);
        }
        if elapsed >= Duration::from_secs(12) {
            return done("late", None, None);
        }
        let response = self
            .reply
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv();
        match response {
            Err(TryRecvError::Empty) => Poll::Pending,
            Ok(ChoiceResult::Selected(i)) if i == self.rows.len() => {
                done("selected", Some(self.survey.return_label()), None)
            }
            Ok(ChoiceResult::Selected(i)) => {
                let Some(&row) = self.rows.get(i) else {
                    return done("invalid", None, None);
                };
                if fits(life, net, c, row, hour, deadline) {
                    done("selected", Some(LABELS[i]), Some(row))
                } else {
                    done("stale", Some(LABELS[i]), None)
                }
            }
            Ok(ChoiceResult::Abstained) => done("abstain", None, None),
            Ok(ChoiceResult::Late) => done("late", None, None),
            _ => done("invalid", None, None),
        }
    }
}
