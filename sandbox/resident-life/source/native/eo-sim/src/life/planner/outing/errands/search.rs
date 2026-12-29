//! Incremental site discovery. The simulation lends the network for one poll.
//! No request owns the city or depends on wall time to choose a destination.
use super::{
    footprint::{Sweep, offsets},
    *,
};
use crate::{navigation::WalkMap, routing::offer_footway};
use sidewalk::{Probe, local_anchor};
use std::task::Poll;

struct Delivery {
    network: Weak<()>,
    map: Weak<WalkMap>,
}

impl Delivery {
    fn new(net: &Network) -> Option<Self> {
        let map = net.walk_map.as_ref()?;
        map.sidewalk.as_ref()?;
        map.elevation.as_ref()?;
        map.pavement.as_ref()?;
        map.blocked.as_ref()?;
        Some(Self {
            network: Arc::downgrade(&net.walk_delivery),
            map: Arc::downgrade(map),
        })
    }

    fn matches(&self, net: &Network) -> bool {
        self.network.ptr_eq(&Arc::downgrade(&net.walk_delivery))
            && net
                .walk_map
                .as_ref()
                .is_some_and(|m| self.map.ptr_eq(&Arc::downgrade(m)))
    }
}

/// Both the visible and return routes have passed the body survey.
/// The real pedestrian must still pass the ordinary collision checks.
pub struct Choices {
    delivery: Delivery,
    options: Vec<Stop>,
    lane: Point,
}

impl Choices {
    pub fn options(&self) -> &[Stop] {
        &self.options
    }
    pub fn offset(&self) -> Point {
        self.lane
    }
    pub fn current(&self, net: &Network) -> bool {
        self.delivery.matches(net)
    }
}

enum Stage {
    Next,
    Outbound {
        id: u32,
        pos: Point,
        probe: Probe,
    },
    Return {
        id: u32,
        pos: Point,
        out: Path,
        probe: Probe,
    },
    Screen,
    Body {
        sweep: Sweep,
        returning: bool,
    },
    Done,
}

pub struct Search {
    window: Window,
    spontaneous: bool,
    delivery: Delivery,
    from: Point,
    checked_at: f64,
    closed: Option<u32>,
    stage: Stage,
    ids: std::vec::IntoIter<u32>,
    valid: Vec<Stop>,
    lanes: std::vec::IntoIter<Point>,
    lane: Point,
    index: usize,
    available: Vec<u32>,
    best: Vec<u32>,
    best_lane: Point,
}

impl Window {
    /// Native home departures can use the actual route only. Filter out
    /// unavailable services before the survey ranks its two choices.
    /// This is also the read-only screen used by the district trial.
    pub fn search_spontaneous(&self, life: &LifeSim, net: &Network, now: f64) -> Result<Search> {
        ensure!(self.scheduled.is_none(), "spontaneous errands require free time at home");
        let mut survey = self.search(life, net, self.pos, [0.; 2], None, now)?;
        survey.spontaneous = true;
        survey.lanes = Vec::new().into_iter();
        Ok(survey)
    }

    /// Start from the original sidewalk mark, or the actual stopped position
    /// when a closure is reported. On a redirect, keep the same lateral offset.
    pub fn search(
        &self,
        life: &LifeSim,
        net: &Network,
        at: Point,
        lane: Point,
        closed: Option<u32>,
        now: f64,
    ) -> Result<Search> {
        ensure!(
            now.is_finite() && now >= self.start as f64 && now < self.deadline as f64,
            "outside window"
        );
        let delivery = Delivery::new(net).context("missing walking layers")?;
        ensure!(distance(lane, [0., 0.]) <= 0.60000001, "invalid lane");
        let from = [at[0] - lane[0], at[1] - lane[1]];
        ensure!(
            closed.is_some() || (lane == [0., 0.] && distance(from, self.pos) < 1e-5),
            "not at origin"
        );
        let ids = self.nearby(life, from, closed)?;
        ensure!(
            !net.tiles.is_empty() || net.footways.len() < 512,
            "unindexed walking network"
        );
        let way = offer_footway(net, self.pos, 1.).context("lost origin")?;
        let mut lanes = offsets(net, way.footway);
        ensure!(lanes.contains(&lane), "lane not on this street");
        if closed.is_some() {
            lanes = vec![lane];
        }
        let mut lanes = lanes.into_iter();
        Ok(Search {
            window: self.clone(),
            spontaneous: false,
            delivery,
            from,
            checked_at: now,
            closed,
            stage: Stage::Next,
            ids: ids.into_iter(),
            valid: Vec::new(),
            lane: lanes.next().context("no lane")?,
            lanes,
            index: 0,
            available: vec![],
            best: vec![],
            best_lane: lane,
        })
    }
}

impl Search {
    /// One candidate, one graph query, one pavement section or one group of
    /// body samples. A caller may perform more than one poll in its work budget.
    pub fn advance(&mut self, life: &LifeSim, net: &Network, now: f64) -> Result<Poll<Choices>> {
        let stage = std::mem::replace(&mut self.stage, Stage::Done);
        ensure!(self.delivery.matches(net), "walking network changed");
        ensure!(
            now.is_finite() && now >= self.checked_at && now < self.window.deadline as f64,
            "decision expired"
        );
        self.window.validate(life)?;
        self.checked_at = now;
        let w = &self.window;
        match stage {
            Stage::Done => anyhow::bail!("survey already finished"),
            Stage::Next => {
                self.stage = Stage::Next;
                if let Some(id) = self.ids.next() {
                    let p = life.places.get(id).context("site removed")?;
                    if id != w.origin
                        && Some(id) != self.closed
                        && w.eligible(p.kind)
                        && (!self.spontaneous || initiative::public_portal(life, p))
                        && distance(p.door.pos, self.from) <= 72.
                        && let Some(pos) = local_anchor(net, p.door.pos, 5.)
                        && w.fits(p, now, distance(pos, self.from) + distance(pos, w.pos))
                        && (!self.spontaneous || initiative::public_approach(net, p, pos))
                        && let Some(probe) = Probe::new(net, self.from, pos, 80.)
                    {
                        self.stage = Stage::Outbound { id, pos, probe };
                    }
                } else {
                    self.valid.sort_by(|a, b| {
                        a.out.meters.total_cmp(&b.out.meters).then(a.id.cmp(&b.id))
                    });
                    self.stage = Stage::Screen;
                }
            }
            Stage::Outbound { id, pos, mut probe } => {
                self.stage = match probe.advance(net) {
                    Poll::Pending => Stage::Outbound { id, pos, probe },
                    Poll::Ready(Some(out))
                        if out.meters >= if self.closed.is_some() { 2. } else { 9. } =>
                    {
                        if let Some(probe) = Probe::new(net, pos, w.pos, 80.) {
                            Stage::Return {
                                id,
                                pos,
                                out,
                                probe,
                            }
                        } else {
                            Stage::Next
                        }
                    }
                    _ => Stage::Next,
                };
            }
            Stage::Return {
                id,
                pos,
                out,
                mut probe,
            } => {
                self.stage = match probe.advance(net) {
                    Poll::Pending => Stage::Return {
                        id,
                        pos,
                        out,
                        probe,
                    },
                    Poll::Ready(back) => {
                        if let Some(back) = back
                            && let Some(p) = life.places.get(id)
                            && w.fits(p, now, out.meters + back.meters)
                        {
                            self.valid.push(Stop {
                                details: StopDetails { id, pos, out, back },
                                window: Arc::downgrade(&w.details),
                                from: self.from,
                                closed: self.closed,
                                checked_at: now,
                            });
                        }
                        Stage::Next
                    }
                };
            }
            Stage::Screen => {
                if let Some(o) = self.valid.get(self.index) {
                    if (self.lane == [0., 0.]
                        || (o.out.ways.len() == 1 && o.out.ways == o.back.ways))
                        && let Some(sweep) = Sweep::new(net, self.from, &o.out.goals, self.lane)
                    {
                        self.stage = Stage::Body {
                            sweep,
                            returning: false,
                        };
                    } else {
                        self.index += 1;
                        self.stage = Stage::Screen;
                    }
                } else {
                    if self.available.len() > self.best.len() {
                        self.best_lane = self.lane;
                        self.best = std::mem::take(&mut self.available);
                    }
                    if self.best.len() < 2
                        && let Some(lane) = self.lanes.next()
                    {
                        self.available.clear();
                        self.lane = lane;
                        self.index = 0;
                        self.stage = Stage::Screen;
                    } else {
                        let mut options = std::mem::take(&mut self.valid);
                        options.retain(|o| {
                            self.best.contains(&o.id)
                                && life
                                    .places
                                    .get(o.id)
                                    .is_some_and(|p| w.fits(p, now, o.out.meters + o.back.meters))
                        });
                        let kind = |i| life.places.get(i).unwrap().kind;
                        options.sort_by_key(|o| {
                            (
                                Some(o.id) != w.scheduled,
                                !matches!(
                                    kind(o.id),
                                    PlaceKind::Convenience | PlaceKind::Supermarket
                                ),
                            )
                        });
                        if options.len() > 2 {
                            let first = kind(options[0].id);
                            if let Some(i) = options.iter().position(|o| kind(o.id) != first) {
                                options.swap(1, i);
                            }
                        }
                        options.truncate(2);
                        return Ok(Poll::Ready(Choices {
                            delivery: Delivery::new(net).context("lost survey")?,
                            options,
                            lane: self.best_lane,
                        }));
                    }
                }
            }
            Stage::Body {
                mut sweep,
                returning,
            } => {
                let o = &self.valid[self.index];
                match sweep.advance(net) {
                    Poll::Pending => self.stage = Stage::Body { sweep, returning },
                    Poll::Ready(ok) => {
                        if ok
                            && !returning
                            && let Some(next) = Sweep::new(net, o.pos, &o.back.goals, self.lane)
                        {
                            self.stage = Stage::Body {
                                sweep: next,
                                returning: true,
                            };
                        } else {
                            if returning && ok {
                                self.available.push(o.id);
                            }
                            self.index += 1;
                            self.stage = Stage::Screen;
                        }
                    }
                }
            }
        }
        Ok(Poll::Pending)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::district;
    use super::*;
    #[test]
    fn completion_preserves_measured_choices_and_cannot_be_reused() {
        let (life, mut net, id) = district();
        let w = life.errand_window(&net, id, 1, false).unwrap();
        let now = w.start as f64;
        let mut job = w.search(&life, &net, w.pos, [0.; 2], None, now).unwrap();
        let mut count = 0;
        let choices = loop {
            count += 1;
            assert!(count < 1000);
            if let Poll::Ready(v) = job.advance(&life, &net, now).unwrap() {
                break v;
            }
        };
        assert!(count > 20 && choices.current(&net));
        assert_eq!(
            choices.options().iter().map(|s| s.id).collect::<Vec<_>>(),
            [0, 42]
        );
        for o in choices.options() {
            let other = w.probe(&life, &net, w.pos, o.id, now, None).unwrap();
            assert_eq!((&o.out, &o.back), (&other.out, &other.back));
        }
        assert!(job.advance(&life, &net, now).is_err());
        net.add(Default::default());
        assert!(!choices.current(&net));
    }
    #[test]
    fn changing_schedule_day_network_and_time_expire_in_progress_search() {
        let (life, mut net, id) = district();
        let w = life.errand_window(&net, id, 1, false).unwrap();
        let now = w.start as f64;
        let make =
            |life: &LifeSim, net: &Network| w.search(life, net, w.pos, [0.; 2], None, now).unwrap();
        let mut old = make(&life, &net);
        assert!(old.advance(&life, &net, now).unwrap().is_pending());
        net.add(Default::default());
        assert!(old.advance(&life, &net, now).is_err());
        let mut late = make(&life, &net);
        assert!(late.advance(&life, &net, now + 1.).is_ok());
        assert!(late.advance(&life, &net, now).is_err());
        let mut gone = make(&life, &net);
        net.walk_map = None;
        assert!(gone.advance(&life, &net, now).is_err());
        let mut stale = district();
        let w = stale.0.errand_window(&stale.1, stale.2, 1, false).unwrap();
        let mut q = w
            .search(&stale.0, &stale.1, w.pos, [0.; 2], None, w.start as f64)
            .unwrap();
        stale.0.citizens[0].schedule[0].start_hour += 0.1;
        assert!(q.advance(&stale.0, &stale.1, w.start as f64).is_err());
    }
}
