//! Walkers on the footway network: a port of TrafficSim's ambient walker
//! (src/citygen/traffic.js `updatePedestrian`, `updateKerbWait`,
//! `considerCrossing`, `continueAlongFootway`, `routeAtPathEnd`,
//! `adoptFootwayPath`, `beginFootwayLink`, `advancePedestrianActivity`,
//! `ambulatoryActivityFor`, `pausedFacing`, `crossingIsClearOfTraffic`,
//! `signalCrossingMayStart`).
//!
//! Every choice a walker makes - which corner to take, whether to cross, how
//! long to pause and doing what - is `keyedRandom` of the walker's own key and
//! its own leg counters, exactly as in JS, so a walker's schedule is the same
//! whatever order or thread steps it. In crowd mode, a walker following a
//! stranger on the same footway chooses its pace from their previous-step
//! positions. Activity and kerb timers keep running while it waits.
//!
//! A walker on a footway reads its polyline from the network; a corner or
//! crossing leg (two or three points) is held inline, so a walker owns no heap
//! memory.

use crate::consts::*;
use crate::geom::{self, P2, js_clamp, normalize_angle};
use crate::grid::Grid;
use crate::network::{FootwayId, JunctionId, NONE, Network};
use crate::rng::{walker_draw, walker_draw_salt};
use crate::vehicles::{Fleet, TrafficObservation, TrafficObstacle};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegKind {
    Corner,
    Cross,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing {
    Keep,
    Across,
    Inward,
    Partner,
}

#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub pts: [P2; 3],
    pub n: u8,
    pub cum: [f64; 3],
    pub total: f64,
    pub kind: LegKind,
    pub next: FootwayId,
    pub next_end: u8,
    pub arc: f64,
    pub dir: i8,
    /// Origin footway, arc, lateral offset, and retreat direction, so a walker deadlocked
    /// against a stopped vehicle mid-leg can reverse cleanly without ever teleporting.
    origin_fw: FootwayId,
    origin_end: u8,
    origin_arc: f64,
    origin_lateral: f64,
    origin_dir: i8,
    /// True once reversed mid-leg to step back onto the origin kerb (not counted as a completed crossing).
    retreating: bool,
}

impl Leg {
    /// Construct a direct two-point crossing leg with default origin-kerb retreat state.
    pub fn new_crossing(from: P2, to: P2, next: FootwayId, next_end: u8, arc: f64, dir: i8) -> Self {
        let len = geom::hypot(to[0] - from[0], to[1] - from[1]);
        Self {
            pts: [from, to, to],
            n: 2,
            cum: [0.0, len, len],
            total: len,
            kind: LegKind::Cross,
            next,
            next_end,
            arc,
            dir,
            origin_fw: next,
            origin_end: next_end,
            origin_arc: 0.0,
            origin_lateral: 0.0,
            origin_dir: -dir,
            retreating: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct KerbWait {
    pub signal: JunctionId,
    pub link: [P2; 2],
    pub walk: Option<[P2; 3]>,
    pub next: FootwayId,
    pub next_end: u8,
    pub arc: f64,
    pub dir: i8,
    pub lateral: f64,
    pub length: f64,
    pub elapsed: f64,
}

/// (`--people-groups`) A member of a social group that keeps together: the
/// group's anchor is its leader's place on the walk (the leader keeps the
/// schedule; the others are stepped as copies of it), and each member stands
/// at its own place about that anchor.
#[derive(Clone, Copy, Debug)]
pub struct Party {
    /// The leader's key (this walker's own when it leads).
    pub leader: u32,
    /// Its place in the group (0 the leader) and the group's size.
    pub slot: u8,
    pub size: u8,
    /// Where it stands about the anchor now, in the anchor's frame (across
    /// to the right, along ahead), metres; NaN until first placed.
    pub at: [f64; 2],
    /// The heading the group's frame keeps (the leader's while walking,
    /// held while the group stands), and this member's own drawn heading.
    pub frame: f64,
    pub yaw: f64,
}

#[derive(Clone, Debug)]
pub struct Walker {
    visit_leg: Option<(FootwayId, u32)>,
    visit: Option<crate::navigation::Visit>,
    dwell: f64,
    /// Transient offset from the walking line while passing oncoming people.
    passing_offset: f64,
    /// Seconds spent blocked at zero speed by a vehicle while walking a `Leg` or waiting at a corner.
    leg_blocked: f64,
    /// (`squeeze_deadlocks`) Seconds spent blocked at low speed by other pedestrians while trying to walk.
    blocked_s: f64,
    /// (`squeeze_deadlocks`) 0..=1 compression of a walking party from abreast into single file to squeeze past crowds.
    party_squeeze: f64,
    /// (`--npc-life`) True while held stationary by a social encounter so walking resumes cleanly on release.
    social_held: bool,
    /// `ambient-<key>`: the walker's identity for every keyed draw.
    pub key: u32,
    pub footway: FootwayId,
    pub leg: Option<Leg>,
    pub s: f64,
    pub dir: i8,
    pub speed: f64,
    pub lateral: f64,
    pub lateral_hold: Option<f64>,
    pub road_side: i8,
    pub group: bool,
    pub activity: Activity,
    pub ambulatory: Option<Activity>,
    ambulatory_hour: i32,
    ambulatory_draw: Option<Activity>,
    pub activity_timer: f64,
    pub activity_leg: u32,
    pub facing: Facing,
    pub kerb: Option<KerbWait>,
    pub cross_node: u32,
    pub cross_leg: u32,
    pub route_leg: u32,
    pub ground_speed: f64,
    pub yaw: f64,
    pub gait: f64,
    pub gait_freq: f64,
    pub far: bool,
    pub lod_debt: f64,
    /// (`--people-groups`; None as before) the social group it keeps with.
    pub party: Option<Party>,
}

#[derive(Clone, Debug, Default)]
pub struct CrowdStats {
    pub crossings_started: u64,
    pub crossings_completed: u64,
    pub kerb_waits: u64,
    pub kerb_waits_abandoned: u64,
    pub continuations: u64,
    pub reversals: u64,
    pub declined_off_band: u64,
    /// Signalised crossings started while the crossing's indication was not WALK (must stay 0).
    pub starts_outside_walk: u64,
    pub spawned: u64,
    pub retired: u64,
}

#[derive(Default)]
pub struct Crowd {
    pub walkers: Vec<Walker>,
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    pub stats: CrowdStats,
    pub next_key: u32,
}

/// The forward space and lateral passing target sensed before this step.
#[derive(Clone, Copy)]
pub struct WalkClearance {
    gap: f64,
    passing_offset: f64,
    /// (`squeeze_deadlocks`) True when nearby footway crowding calls for single-file group compression.
    squeeze: bool,
    /// (`squeeze_deadlocks`) True when pedestrians ahead constrain forward speed.
    ped_blocked: bool,
}

impl Default for WalkClearance {
    fn default() -> Self {
        Self { gap: f64::INFINITY, passing_offset: 0.0, squeeze: false, ped_blocked: false }
    }
}

/// What a walker's step reads from the world.
pub struct WalkCtx<'a> {
    pub net: &'a Network,
    pub time: f64,
    pub hour: f64,
    pub fleet: &'a Fleet,
    pub(crate) obstacle_grid: Option<(&'a Grid, f64)>,
    pub vehicle: Option<TrafficObstacle>,
    pub on_foot_player: Option<TrafficObstacle>,
    pub traffic_observations: &'a [TrafficObservation],
    /// (`--people-groups`, `RegionConfig::groups`; false as before) social
    /// groups keep together, and window-shopping stops only at shop fronts.
    pub groups: bool,
    /// (`--people-windows`, `RegionConfig::windows`; false as before) a
    /// window-shopping stop only in front of a shop's window.
    pub windows: bool,
    /// (`--people-stagger`, `RegionConfig::stagger`; false as before) a
    /// walking group's line turned by its own keyed angle.
    pub stagger: bool,
    /// (`--people-loose`, `RegionConfig::loose`; false as before).
    pub loose: bool,
    /// Clear distance to the pedestrian ahead at the start of the tick.
    /// Empty for the independent ambient pool.
    pub following_gaps: &'a [WalkClearance],
    /// (`--npc-life`; None by default) Per-walker social directives for chats,
    /// heated confrontations, cold avoidance, and bystander look-at.
    pub social: Option<&'a HashMap<u32, crate::social::SocialDirective>>,
    /// (`--npc-life`; false when off) Multi-obstacle squeeze-over passing,
    /// single-file group compression, and corner/vehicle deadlock recovery.
    pub squeeze_deadlocks: bool,
}

/// `cadenceForSpeed(speed)` at the reference height, steps/s (gait-activity-contract.js).
pub fn cadence_for_speed(speed: f64) -> f64 {
    // GAIT_CADENCE: intercept 1.02, slope 0.62, clamp [0.70, 3.20]; reference leg = 1.75 * 0.526.
    js_clamp(1.02 + 0.62 * speed.max(0.0), 0.70, 3.20)
}

impl Walker {
    pub(crate) fn crossing(&self) -> bool {
        self.leg.is_some_and(|leg| leg.kind == LegKind::Cross)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(key: u32, footway: FootwayId, s: f64, dir: i8, speed: f64, lateral: f64, road_side: i8, group: bool, gait: f64) -> Self {
        Walker {
            visit_leg: None,
            visit: None,
            dwell: 0.0,
            passing_offset: 0.0,
            leg_blocked: 0.0,
            blocked_s: 0.0,
            party_squeeze: 0.0,
            social_held: false,
            key,
            footway,
            leg: None,
            s,
            dir,
            speed,
            lateral,
            lateral_hold: None,
            road_side,
            group,
            activity: Activity::Walk,
            ambulatory: None,
            ambulatory_hour: -1,
            ambulatory_draw: None,
            activity_timer: f64::NAN,
            activity_leg: 0,
            facing: Facing::Keep,
            kerb: None,
            cross_node: NONE,
            cross_leg: 0,
            route_leg: 0,
            ground_speed: 0.0,
            yaw: f64::NAN,
            gait,
            gait_freq: std::f64::consts::PI * cadence_for_speed(speed),
            far: false,
            lod_debt: 0.0,
            party: None,
        }
    }

    #[inline]
    fn total(&self, net: &Network) -> f64 {
        match &self.leg {
            Some(l) => l.total,
            None => net.footways[self.footway as usize].length,
        }
    }

    /// Position and segment direction at arc `s` of the current path.
    #[inline]
    fn at(&self, net: &Network, s: f64) -> (f64, f64, f64, f64) {
        match &self.leg {
            Some(l) => {
                let (x, z, dx, dz, _) = geom::at_arc(&l.pts[..l.n as usize], &l.cum[..l.n as usize], s);
                (x, z, dx, dz)
            }
            None => {
                let f = &net.footways[self.footway as usize];
                let (x, z, dx, dz, _) = geom::at_arc(&f.pts, &f.cum, s);
                (x, z, dx, dz)
            }
        }
    }

    fn keeps_walking(&self) -> bool {
        self.activity == Activity::Walk || (self.ambulatory.is_some() && Some(self.activity) == self.ambulatory)
    }

    /// `ambulatoryActivityFor`.
    fn ambulatory_for(&mut self, hour: f64) -> Option<Activity> {
        let bucket = if hour.is_finite() { (((hour % 24.0) + 24.0) % 24.0).floor() as i32 } else { 12 };
        if self.ambulatory_hour == bucket {
            return self.ambulatory_draw;
        }
        let mut roll = walker_draw(self.key, "ambulatory-", bucket as u32);
        let mut drawn = None;
        for &(activity, weight, needs_company) in AMBULATORY_TABLE.iter() {
            if needs_company && !self.group {
                continue;
            }
            roll -= weight;
            if roll <= 0.0 {
                drawn = Some(activity);
                break;
            }
        }
        self.ambulatory_hour = bucket;
        self.ambulatory_draw = drawn;
        drawn
    }

    // Make a choice once per leg. Approaching someone, stopping and
    // looking at the destination must not change the next random draw.
    fn visit_place(&mut self, net: &Network, hour: f64, dt: f64) -> bool {
        use crate::navigation::Action;
        use eo_data::places::PlaceKind;
        let path = &net.footways[self.footway as usize];
        let leg = (self.footway, self.route_leg);
        if self.visit_leg != Some(leg) {
            self.visit_leg = Some(leg);
            self.dwell = 0.0;
            self.visit = None;
            let mut best = 0.0;
            for (i, &v) in path.visits.iter().enumerate() {
                let ahead = (v.arc - self.s) * f64::from(self.dir);
                if ahead < 1.0 || v.arc < path.ends[0].kerb_trim || path.length-v.arc < path.ends[1].kerb_trim
                    || !PlaceKind::is_open_hours(v.stop.hours, hour) { continue; }
                let interest = match v.stop.action {
                    Action::Transit if (7.0..10.0).contains(&hour) || (16.0..19.0).contains(&hour) => 0.65,
                    Action::Cafe if (6.0..14.0).contains(&hour) => 0.50,
                    Action::Shop if (15.0..20.0).contains(&hour) => 0.48,
                    Action::Park if (10.0..17.0).contains(&hour) => 0.42,
                    _ => 0.22,
                };
                let score = interest - walker_draw(self.key, "visit-", self.route_leg.wrapping_mul(31).wrapping_add(i as u32));
                if score > best {self.visit = Some(v); best = score;}
            }
        }
        let Some(v) = self.visit else { return false };
        if (v.arc - self.s) * f64::from(self.dir) > self.speed * dt {return false;}
        let transit = v.stop.action == Action::Transit;
        if self.dwell == 0.0 {
            let draw = walker_draw(self.key, "pause-", self.route_leg);
            self.dwell = if transit { 8.0 + 26.0 * draw } else { 2.0 + 6.0 * draw };
            self.ambulatory = None;
            self.activity = if self.group { Activity::Talk } else if transit && draw > 0.46 {Activity::Phone} else {Activity::Stand};
        }
        let [x,z] = position_at(net,self,self.s);
        let yaw = (v.stop.at[0]-x).atan2(v.stop.at[1]-z);
        let turn = PEDESTRIAN_TURN_RATE*dt;
        self.yaw = if self.yaw.is_finite() { self.yaw + normalize_angle(yaw-self.yaw).clamp(-turn,turn) } else { yaw };
        self.ground_speed = 0.0;
        self.dwell -= dt;
        if self.dwell <= 0.0 {
            self.visit = None;
            self.activity = Activity::Walk;
            self.activity_timer = 0.0;
        }
        true
    }

    /// `advancePedestrianActivity`: returns whether the walker moves this step.
    fn advance_activity(&mut self, net: &Network, hour: f64, dt: f64, groups: bool, windows: bool, loose: bool) -> bool {
        let fw_act = net.footways[self.footway as usize].activity;
        if self.activity_timer.is_nan() {
            self.activity_leg = 0;
            match fw_act.role {
                WalkwayRole::TransitPlatform => {
                    // Most riders arriving on a rail boarding island wait patiently facing
                    // the tracks instead of all marching end-to-end in lockstep.
                    if walker_draw_salt(self.key, "transit-init") < 0.65 {
                        let r = walker_draw_salt(self.key, "transit-act");
                        self.activity = if r < 0.55 {
                            Activity::Wait
                        } else if r < 0.80 {
                            Activity::Phone
                        } else if r < 0.95 && self.group {
                            Activity::Talk
                        } else {
                            Activity::Stand
                        };
                        self.ambulatory = None;
                        self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Across };
                        self.activity_timer = 6.0 + walker_draw_salt(self.key, "seed") * 28.0;
                        return false;
                    }
                    self.activity_timer = 2.5 + walker_draw_salt(self.key, "seed") * 6.5;
                    self.ambulatory = self.ambulatory_for(hour);
                    self.activity = self.ambulatory.unwrap_or(Activity::Walk);
                    self.facing = Facing::Keep;
                }
                WalkwayRole::ScenicWaterfront => {
                    if walker_draw_salt(self.key, "waterfront-init") < 0.36 {
                        let r = walker_draw_salt(self.key, "waterfront-act");
                        self.activity = if r < 0.42 {
                            Activity::Browse
                        } else if r < 0.66 {
                            Activity::Stand
                        } else if r < 0.84 && self.group {
                            Activity::Talk
                        } else {
                            Activity::Phone
                        };
                        self.ambulatory = None;
                        self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
                        self.activity_timer = 5.0 + walker_draw_salt(self.key, "seed") * 18.0;
                        return false;
                    }
                    self.activity_timer = 4.0 + walker_draw_salt(self.key, "seed") * 20.0;
                    self.ambulatory = self.ambulatory_for(hour);
                    self.activity = self.ambulatory.unwrap_or(Activity::Walk);
                    self.facing = Facing::Keep;
                }
                WalkwayRole::CivicMarketplace if fw_act.shops >= 0.80 && walker_draw_salt(self.key, "market-init") < 0.22 => {
                    let r = walker_draw_salt(self.key, "market-act");
                    self.activity = if r < 0.45 {
                        Activity::Browse
                    } else if r < 0.72 && self.group {
                        Activity::Talk
                    } else if r < 0.88 {
                        Activity::Phone
                    } else {
                        Activity::Stand
                    };
                    self.ambulatory = None;
                    self.facing = match self.activity {
                        Activity::Browse => Facing::Inward,
                        Activity::Talk => Facing::Partner,
                        _ => Facing::Keep,
                    };
                    self.activity_timer = 4.0 + walker_draw_salt(self.key, "seed") * 12.0;
                    return false;
                }
                WalkwayRole::MarketCounter => {
                    if walker_draw_salt(self.key, "counter-init") < 0.48 {
                        let r = walker_draw_salt(self.key, "counter-act");
                        self.activity = if r < 0.50 {
                            Activity::Browse
                        } else if r < 0.78 {
                            Activity::Wait
                        } else if r < 0.92 && self.group {
                            Activity::Talk
                        } else {
                            Activity::Stand
                        };
                        self.ambulatory = None;
                        self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
                        self.activity_timer = 5.0 + walker_draw_salt(self.key, "seed") * 18.0;
                        return false;
                    }
                    self.activity_timer = 3.0 + walker_draw_salt(self.key, "seed") * 12.0;
                    self.ambulatory = self.ambulatory_for(hour);
                    self.activity = self.ambulatory.unwrap_or(Activity::Walk);
                    self.facing = Facing::Keep;
                }
                WalkwayRole::MezzanineGallery => {
                    if walker_draw_salt(self.key, "mezz-init") < 0.52 {
                        let r = walker_draw_salt(self.key, "mezz-act");
                        self.activity = if r < 0.42 {
                            Activity::Browse
                        } else if r < 0.72 && self.group {
                            Activity::Talk
                        } else if r < 0.88 {
                            Activity::Stand
                        } else {
                            Activity::Phone
                        };
                        self.ambulatory = None;
                        self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
                        self.activity_timer = 6.0 + walker_draw_salt(self.key, "seed") * 20.0;
                        return false;
                    }
                    self.activity_timer = 5.0 + walker_draw_salt(self.key, "seed") * 15.0;
                    self.ambulatory = self.ambulatory_for(hour);
                    self.activity = self.ambulatory.unwrap_or(Activity::Walk);
                    self.facing = Facing::Keep;
                }
                WalkwayRole::Standard | WalkwayRole::CivicMarketplace => {
                    // (`--people-loose`) a street is met already going on: some
                    // people have stopped, to talk, look at a phone or wait.
                    if loose && walker_draw_salt(self.key, "loose-init") < LOOSE_STOPPED_SHARE {
                        let r = walker_draw_salt(self.key, "loose-act");
                        self.activity = if self.group {
                            Activity::Talk
                        } else if r < 0.45 {
                            Activity::Phone
                        } else {
                            Activity::Stand
                        };
                        self.ambulatory = None;
                        self.facing = if self.group { Facing::Partner } else { Facing::Across };
                        self.activity_timer = 4.0 + walker_draw_salt(self.key, "seed") * 18.0;
                        return false;
                    }
                    self.activity_timer = 4.0 + walker_draw_salt(self.key, "seed") * 24.0;
                    self.ambulatory = self.ambulatory_for(hour);
                    self.activity = self.ambulatory.unwrap_or(Activity::Walk);
                    self.facing = Facing::Keep;
                }
            }
        }
        self.activity_timer -= dt;
        if self.activity_timer > 0.0 {
            if self.activity == Activity::Walk && self.ambulatory.is_some() {
                self.activity = self.ambulatory.unwrap();
                self.facing = Facing::Keep;
            }
            return self.keeps_walking();
        }
        self.activity_leg += 1;
        let leg = self.activity_leg;
        if !self.keeps_walking() {
            let [lo, hi] = match fw_act.role {
                WalkwayRole::Standard => WALK_LEG_SECONDS,
                WalkwayRole::TransitPlatform => TRANSIT_WALK_LEG_SECONDS,
                WalkwayRole::ScenicWaterfront => WATERFRONT_WALK_LEG_SECONDS,
                WalkwayRole::CivicMarketplace => MARKETPLACE_WALK_LEG_SECONDS,
                WalkwayRole::MarketCounter => MARKET_COUNTER_WALK_LEG_SECONDS,
                WalkwayRole::MezzanineGallery => MEZZANINE_WALK_LEG_SECONDS,
            };
            self.activity_timer = lo + walker_draw(self.key, "walk-", leg) * (hi - lo);
            self.ambulatory = self.ambulatory_for(hour);
            self.activity = self.ambulatory.unwrap_or(Activity::Walk);
            self.facing = Facing::Keep;
            return true;
        }
        self.ambulatory = None;
        // Citywide transit boarding island waiting & scenic waterfront gazing pauses.
        if fw_act.role == WalkwayRole::TransitPlatform {
            let r = walker_draw(self.key, "transit-pause-", leg);
            self.activity = if r < 0.52 {
                Activity::Wait
            } else if r < 0.74 {
                Activity::Phone
            } else if r < 0.90 && self.group {
                Activity::Talk
            } else {
                Activity::Stand
            };
            self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Across };
            let [lo, hi] = TRANSIT_WAIT_SECONDS;
            self.activity_timer = lo + walker_draw(self.key, "transit-dur-", leg) * (hi - lo);
            return false;
        }
        if fw_act.role == WalkwayRole::ScenicWaterfront {
            let r = walker_draw(self.key, "waterfront-pause-", leg);
            self.activity = if r < 0.40 {
                Activity::Browse
            } else if r < 0.62 {
                Activity::Stand
            } else if r < 0.82 && self.group {
                Activity::Talk
            } else {
                Activity::Phone
            };
            self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
            let [lo, hi] = WATERFRONT_GAZE_SECONDS;
            self.activity_timer = lo + walker_draw(self.key, "waterfront-dur-", leg) * (hi - lo);
            return false;
        }
        if fw_act.role == WalkwayRole::MarketCounter {
            let r = walker_draw(self.key, "counter-pause-", leg);
            self.activity = if r < 0.48 {
                Activity::Browse
            } else if r < 0.76 {
                Activity::Wait
            } else if r < 0.92 && self.group {
                Activity::Talk
            } else {
                Activity::Stand
            };
            self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
            let [lo, hi] = MARKET_COUNTER_PAUSE_SECONDS;
            self.activity_timer = lo + walker_draw(self.key, "counter-dur-", leg) * (hi - lo);
            return false;
        }
        if fw_act.role == WalkwayRole::MezzanineGallery {
            let r = walker_draw(self.key, "mezz-pause-", leg);
            self.activity = if r < 0.42 {
                Activity::Browse
            } else if r < 0.72 && self.group {
                Activity::Talk
            } else if r < 0.88 {
                Activity::Stand
            } else {
                Activity::Phone
            };
            self.facing = if self.activity == Activity::Talk { Facing::Partner } else { Facing::Inward };
            let [lo, hi] = MEZZANINE_PAUSE_SECONDS;
            self.activity_timer = lo + walker_draw(self.key, "mezz-dur-", leg) * (hi - lo);
            return false;
        }
        // (`--crowd`) at a nightlife front in its hours, a walk often ends at
        // the doors: a group stands talking, facing each other; one alone
        // stands or takes a call with their back to the front, looking out
        // at the street, as people outside a bar do (not at its door)
        // (zero without the frontage survey: no draw, the JS pause below).
        let night = fw_act.night as f64 * night_footfall(hour);
        if night > 0.0 && walker_draw(self.key, "door-", leg) < night * DOOR_GATHER_SHARE {
            self.activity = if self.group {
                Activity::Talk
            } else if walker_draw(self.key, "door-call-", leg) < 0.5 {
                Activity::Phone
            } else {
                Activity::Stand
            };
            self.facing = if self.group { Facing::Partner } else { Facing::Across };
            let [lo, hi] = DOOR_GATHER_SECONDS;
            self.activity_timer = lo + walker_draw(self.key, "door-dur-", leg) * (hi - lo);
            return false;
        }
        let total = self.total(net);
        let near_corner = self.s.min(total - self.s) <= 6.0;
        // (`--people-groups`) a window is looked into where the walk has
        // windows: the browsing stop's weight is taken by the share of the
        // walk's frontage that is walk-in shops (none beside a blank wall, a
        // car park or houses; with the frontage survey, `--crowd`).
        let shops = fw_act.shops as f64;
        // (`--people-windows`) and only in front of a shop's window: the front
        // at the walker's own stretch of the walk, not the walk's share (a
        // walk half shops, half houses had people looking into the houses'
        // fronts and blank walls, standing with their faces to them).
        let window = if windows { fw_act.shop_front_at(self.s, total) as u8 as f64 } else { 1.0 };
        let browse_boost = if fw_act.role == WalkwayRole::CivicMarketplace { 1.6 } else { 1.0 };
        let weight = |e: &(Activity, f64, f64, f64, bool)| {
            if e.0 != Activity::Browse {
                e.1
            } else if windows {
                e.1 * window * browse_boost
            } else if groups {
                e.1 * shops.clamp(0.0, 1.0) * browse_boost
            } else {
                e.1 * browse_boost
            }
        };
        let mut weight_total = 0.0;
        for e in PAUSE_TABLE.iter() {
            if !e.4 || near_corner {
                weight_total += weight(e);
            }
        }
        let mut roll = walker_draw(self.key, "act-", leg) * weight_total;
        let mut chosen = PAUSE_TABLE[PAUSE_TABLE.len() - 1];
        for e in PAUSE_TABLE.iter() {
            if e.4 && !near_corner {
                continue;
            }
            roll -= weight(e);
            if roll <= 0.0 && weight(e) > 0.0 {
                chosen = *e;
                break;
            }
        }
        // `pool[pool.length - 1]` is the last ADMITTED entry; Carry is never corner-only, so it is the same.
        self.activity = chosen.0;
        self.facing = match chosen.0 {
            Activity::Wait => Facing::Across,
            Activity::Talk => Facing::Partner,
            Activity::Browse => Facing::Inward,
            _ => Facing::Keep,
        };
        self.activity_timer = chosen.2 + walker_draw(self.key, "dur-", leg) * (chosen.3 - chosen.2);
        false
    }
}

impl Crowd {
    /// Sense neighbours before any walker moves. Use actual positions so
    /// strangers walking abreast and members of the same party can keep pace.
    /// `extra_people`: (`--npc-life`) the residents on foot, kept clear of like the player; empty without it.
    pub(crate) fn following_gap(
        &self,
        i: usize,
        net: &Network,
        grid: &crate::grid::Grid,
        player: Option<crate::vehicles::TrafficObstacle>,
        extra_people: &[crate::vehicles::TrafficObstacle],
    ) -> WalkClearance {
        let w = &self.walkers[i];
        if w.leg.is_some() || !net.footways[w.footway as usize].alive {
            return WalkClearance::default();
        }
        let (_, _, tx, tz) = w.at(net, w.s);
        let (x, z) = (self.x[i], self.z[i]);
        let reach = WALKER_LEN_M + WALKER_SLOW_GAP_M + WALKER_WIDTH_M;
        let mut clearance = WalkClearance::default();
        let mut closest = (f64::INFINITY, u32::MAX);
        let mut cross_people: Vec<crate::vehicles::TrafficObstacle> = Vec::new();
        let cross_avoid = net.has_contract();
        let w_deck_h = net.footways[w.footway as usize].activity.deck_height_m;
        grid.query(x - reach, z - reach, x + reach, z + reach, |j| {
            let other = &self.walkers[j as usize];
            if other.key == w.key || other.leg.is_some()
                || w.party.zip(other.party).is_some_and(|(a, b)| a.leader == b.leader) {
                return;
            }
            if other.footway != w.footway {
                let other_deck_h = net.footways[other.footway as usize].activity.deck_height_m;
                if cross_avoid && (w_deck_h - other_deck_h).abs() <= 1.5 {
                    cross_people.push(crate::vehicles::TrafficObstacle {
                        pos: [self.x[j as usize], self.z[j as usize]],
                        yaw: 0.0,
                        length: WALKER_LEN_M,
                        width: WALKER_WIDTH_M,
                        level: 0,
                    });
                }
                return;
            }
            let (dx, dz) = (self.x[j as usize] - x, self.z[j as usize] - z);
            let ahead = (dx * tx + dz * tz) * f64::from(w.dir);
            let abreast = (dx * tz - dz * tx).abs();
            if w.dir != other.dir {
                if ahead < -WALKER_LEN_M || ahead > reach { return; }
                // Keep this target through the encounter, even once the two
                // actual bodies have already moved sideways far enough to pass.
                let separation = WALKER_WIDTH_M + 0.10;
                if w.keeps_walking() && (w.lateral - other.lateral).abs() < separation
                    && (ahead.abs(), other.key) < closest {
                    closest = (ahead.abs(), other.key);
                    let side = f64::from(w.dir);
                    let target = if other.keeps_walking() {
                        let half = separation * 0.55;
                        let mid = (0.5 * (w.lateral + other.lateral))
                            .clamp(-WALKER_LATERAL_LIMIT_M + half, WALKER_LATERAL_LIMIT_M - half);
                        mid + side * half
                    } else {
                        let preferred = other.lateral + side * separation;
                        if preferred.abs() <= WALKER_LATERAL_LIMIT_M { preferred } else { other.lateral - side * separation }
                    };
                    clearance.passing_offset = target - w.lateral;
                }
                if ahead >= 0.0 && abreast < WALKER_WIDTH_M {
                    clearance.gap = clearance.gap.min(0.5 * (ahead - WALKER_LEN_M).max(0.0));
                }
            } else if (ahead > 0.0 || (ahead == 0.0 && other.key < w.key)) && abreast < WALKER_WIDTH_M {
                clearance.gap = clearance.gap.min((ahead - WALKER_LEN_M).max(0.0));
            }
        });
        let mut apply_person = |person: crate::vehicles::TrafficObstacle| {
            if person.level != 0 {
                return;
            }
            let (dx, dz) = (person.pos[0] - x, person.pos[1] - z);
            let ahead = (dx*tx + dz*tz) * f64::from(w.dir);
            let lateral = dz*tx - dx*tz;
            let radius = 0.5 * (WALKER_WIDTH_M + person.width);
            if ahead >= -WALKER_LEN_M && ahead < reach && lateral.abs() < radius + 0.3 {
                let other_lane = w.lateral + w.passing_offset + lateral;
                let side = if lateral.abs() > 0.05 { -lateral.signum() } else { f64::from(w.dir) };
                let mut target = other_lane + side * (radius + 0.12);
                if target.abs() > WALKER_LATERAL_LIMIT_M { target = other_lane - side * (radius + 0.12); }
                clearance.passing_offset = target.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M) - w.lateral;
                if ahead >= 0.0 && lateral.abs() < radius {
                    clearance.gap = clearance.gap.min((ahead - (WALKER_LEN_M + person.length)*0.5).max(0.0));
                }
            }
        };
        if w_deck_h <= 1.5 {
            if let Some(player) = player {
                apply_person(player);
            }
            for &person in extra_people {
                apply_person(person);
            }
        }
        for &person in &cross_people {
            apply_person(person);
        }
        clearance
    }

    /// Multi-obstacle lateral squeeze-over clearance (`--npc-life`).
    /// Considers actual footway-frame positions of every nearby walker (ambient, player, and
    /// resident), anchors party leaders at their path point to avoid talking-circle self-locks,
    /// overtakes stopped/slow same-direction walkers, and smoothly compresses shoulders if a
    /// narrow sidewalk chokepoint remains blocked so opposing streams never deadlock.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn following_gap_squeeze(
        &self,
        i: usize,
        net: &Network,
        grid: &crate::grid::Grid,
        player: Option<crate::vehicles::TrafficObstacle>,
        vehicle: Option<crate::vehicles::TrafficObstacle>,
        extra_people: &[crate::vehicles::TrafficObstacle],
        social_avoid_m: f64,
    ) -> WalkClearance {
        let w = &self.walkers[i];
        if w.leg.is_some() || !net.footways[w.footway as usize].alive {
            return WalkClearance::default();
        }
        let (cx, cz, tx, tz) = w.at(net, w.s);
        let dir_f = f64::from(w.dir);
        let (wx, wz, cur_lat) = if w.party.is_some_and(|p| p.slot == 0) {
            let [ax, az] = position_at(net, w, w.s);
            let lat = (w.lateral + w.passing_offset).clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M);
            (ax, az, lat)
        } else {
            let (x, z) = (self.x[i], self.z[i]);
            let lat = (z - cz) * tx - (x - cx) * tz;
            (x, z, lat)
        };
        let reach = WALKER_LEN_M + WALKER_SLOW_GAP_M + WALKER_WIDTH_M + 0.6;

        struct PedObs {
            ahead: f64,
            lat: f64,
            half_w: f64,
            half_len: f64,
            same_dir: bool,
            moving: bool,
            is_ahead_block: bool,
            is_player: bool,
        }

        let mut obs: Vec<PedObs> = Vec::with_capacity(12);
        grid.query(wx - reach, wz - reach, wx + reach, wz + reach, |j| {
            let other = &self.walkers[j as usize];
            if other.key == w.key
                || other.footway != w.footway
                || other.leg.is_some()
                || w.party.zip(other.party).is_some_and(|(a, b)| a.leader == b.leader)
            {
                return;
            }
            let (ox, oz) = (self.x[j as usize], self.z[j as usize]);
            let ahead = ((ox - wx) * tx + (oz - wz) * tz) * dir_f;
            if ahead < -WALKER_LEN_M || ahead > reach {
                return;
            }
            let obs_lat = (oz - cz) * tx - (ox - cx) * tz;
            let same_dir = w.dir == other.dir;
            let moving = other.keeps_walking()
                && other.ground_speed > 0.15
                && !other.social_held
                && other.kerb.is_none();
            let is_ahead_block = if same_dir {
                ahead > 0.0 || (ahead == 0.0 && other.key < w.key)
            } else {
                ahead >= 0.0
            };
            obs.push(PedObs {
                ahead,
                lat: obs_lat,
                half_w: WALKER_WIDTH_M,
                half_len: WALKER_LEN_M,
                same_dir,
                moving,
                is_ahead_block,
                is_player: false,
            });
        });

        let mut push_person = |person: crate::vehicles::TrafficObstacle, is_player: bool| {
            if person.level != 0 {
                return;
            }
            let ahead = ((person.pos[0] - wx) * tx + (person.pos[1] - wz) * tz) * dir_f;
            if ahead < -WALKER_LEN_M || ahead > reach {
                return;
            }
            let obs_lat = (person.pos[1] - cz) * tx - (person.pos[0] - cx) * tz;
            let half_w = 0.5 * (WALKER_WIDTH_M + person.width);
            let half_len = 0.5 * (WALKER_LEN_M + person.length);
            if obs_lat.abs() > WALKER_LATERAL_LIMIT_M + half_w + 0.6 {
                return;
            }
            obs.push(PedObs {
                ahead,
                lat: obs_lat,
                half_w,
                half_len,
                same_dir: false,
                moving: false,
                is_ahead_block: ahead >= 0.0,
                is_player,
            });
        };
        let w_elevated = net.footways[w.footway as usize].activity.deck_height_m > 1.5;
        if !w_elevated {
            if let Some(p) = player {
                push_person(p, true);
            }
            for &person in extra_people {
                push_person(person, false);
            }
        }
        // Treat a kerb-clipping vehicle obstacle in the footway frame as an impassable
        // lateral barrier so all 17 squeeze slots steer cleanly into the clear sidewalk corridor.
        if !w_elevated && let Some(v) = vehicle.filter(|v| v.level == 0) {
            let ahead = ((v.pos[0] - wx) * tx + (v.pos[1] - wz) * tz) * dir_f;
            let (vs, vc) = v.yaw.sin_cos();
            let along_cos = (vs * tx + vc * tz).abs();
            let across_cos = (vc * tx - vs * tz).abs();
            let v_half_len = 0.5 * (v.length * along_cos + v.width * across_cos) + PERSON_CAPSULE_R_M;
            let v_half_w = 0.5 * (v.length * across_cos + v.width * along_cos) + PERSON_CAPSULE_R_M;
            if ahead >= -v_half_len - 0.5 && ahead <= reach + v_half_len {
                let obs_lat = (v.pos[1] - cz) * tx - (v.pos[0] - cx) * tz;
                if obs_lat.abs() <= WALKER_LATERAL_LIMIT_M + v_half_w + 0.5 {
                    obs.push(PedObs {
                        ahead,
                        lat: obs_lat,
                        half_w: v_half_w,
                        half_len: v_half_len,
                        same_dir: false,
                        moving: false,
                        is_ahead_block: ahead + v_half_len >= 0.0,
                        is_player: true,
                    });
                }
            }
        }

        let want_lat = (w.lateral + social_avoid_m).clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M);
        if obs.is_empty() {
            return WalkClearance {
                gap: f64::INFINITY,
                passing_offset: want_lat - w.lateral,
                squeeze: false,
                ped_blocked: false,
            };
        }

        // Progressive shoulder-squeeze width relaxation when blocked in a tight crowd.
        let squeeze_t = ((w.blocked_s - 1.2) / 3.0).clamp(0.0, 1.0);
        let width_scale = 1.0 - 0.34 * squeeze_t;

        let gap_at = |cand_lat: f64, scale: f64| -> f64 {
            let mut g = f64::INFINITY;
            for o in &obs {
                if !o.is_ahead_block {
                    continue;
                }
                let eff_scale = if o.is_player { 1.0 } else { scale };
                if (cand_lat - o.lat).abs() < o.half_w * eff_scale {
                    let raw = (o.ahead - o.half_len).max(0.0);
                    let d = if o.same_dir { raw } else { 0.5 * raw };
                    g = g.min(d);
                }
            }
            g
        };

        let mut cur_gap = gap_at(cur_lat, width_scale);
        let need_pass = w.keeps_walking()
            && obs.iter().any(|o| {
                let near_lat = (want_lat - o.lat).abs() < o.half_w + 0.16
                    || (cur_lat - o.lat).abs() < o.half_w + 0.16;
                if !o.same_dir {
                    near_lat
                } else {
                    o.is_ahead_block
                        && near_lat
                        && (!o.moving || w.blocked_s >= 1.0 || cur_gap < WALKER_SLOW_GAP_M * 0.75)
                }
            });

        // If paused while mid-pass alongside an obstacle (especially the player), hold current lateral
        // offset instead of sliding sideways back into whoever we were passing.
        let blocked_at_want = obs.iter().any(|o| {
            o.ahead >= -(o.half_len + 0.25)
                && o.ahead <= o.half_len + 0.45
                && (want_lat - o.lat).abs() < o.half_w + 0.14
        });
        let mut best_lat = if !w.keeps_walking() && blocked_at_want {
            cur_lat.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M)
        } else {
            want_lat
        };
        if need_pass {
            let mut best_score = f64::NEG_INFINITY;
            const SLOTS: usize = 17;
            let mut candidates = [0.0_f64; SLOTS + 2];
            for (k, slot) in candidates[..SLOTS].iter_mut().enumerate() {
                let frac = (k as f64) / ((SLOTS - 1) as f64);
                *slot = -WALKER_LATERAL_LIMIT_M + 2.0 * WALKER_LATERAL_LIMIT_M * frac;
            }
            candidates[SLOTS] = cur_lat.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M);
            candidates[SLOTS + 1] = want_lat;

            for &cand in &candidates {
                let fwd_clear = gap_at(cand, width_scale).min(reach);
                let mut side_pen = 0.0;
                let mut cross_pen = 0.0;
                let lo = cur_lat.min(cand);
                let hi = cur_lat.max(cand);
                for o in &obs {
                    let eff_scale = if o.is_player { 1.0 } else { width_scale };
                    let weight = if o.is_player { 3.0 } else { 1.0 };
                    if o.ahead >= -WALKER_LEN_M && o.ahead <= 0.75 {
                        let req = o.half_w * eff_scale + if o.is_player { 0.16 } else { 0.08 };
                        let sep = (cand - o.lat).abs();
                        if sep < req {
                            side_pen += (req - sep) * 4.2 * weight;
                        }
                    }
                    if o.ahead >= -0.35 && o.ahead <= 0.65 && o.lat > lo + 0.04 && o.lat < hi - 0.04 {
                        cross_pen += if o.is_player { 100.0 } else { 0.45 };
                    }
                }
                let right_bonus = 0.34 * (cand * dir_f);
                let move_cost = 0.08 * (cand - cur_lat).abs() + 0.06 * (cand - want_lat).abs();
                let score = fwd_clear * 2.2 - side_pen - cross_pen + right_bonus - move_cost;
                if score > best_score {
                    best_score = score;
                    best_lat = cand;
                }
            }
        }

        // Last-resort shoulder-creep when the entire sidewalk width is walled off for > 3.8 s
        // (never creeps through the player).
        let ped_blocked = cur_gap < 0.45;
        if w.keeps_walking() && w.blocked_s >= 3.8 && cur_gap < 0.25 {
            let player_blocking = obs.iter().any(|o| {
                o.is_player
                    && o.ahead >= -o.half_len
                    && o.ahead < o.half_len + 0.60
                    && ((cur_lat - o.lat).abs() < o.half_w + 0.22 || (best_lat - o.lat).abs() < o.half_w + 0.22)
            });
            let dead_center_npc = obs.iter().any(|o| {
                !o.is_player
                    && o.is_ahead_block
                    && o.same_dir
                    && (cur_lat - o.lat).abs() < 0.16
                    && o.ahead < 0.32
            });
            if !player_blocking && !dead_center_npc {
                cur_gap = cur_gap.max(0.28);
            }
        }

        WalkClearance {
            gap: cur_gap,
            passing_offset: best_lat - w.lateral,
            squeeze: need_pass || cur_gap < WALKER_SLOW_GAP_M,
            ped_blocked,
        }
    }

    pub fn push(&mut self, w: Walker) {
        self.walkers.push(w);
        self.x.push(0.0);
        self.z.push(0.0);
    }

    pub fn remove(&mut self, i: usize) {
        self.walkers.swap_remove(i);
        self.x.swap_remove(i);
        self.z.swap_remove(i);
        self.stats.retired += 1;
    }

    /// hand walker `i` off to another region (not counted as retired):
    /// its state and position; the last walker takes its index.
    pub fn take(&mut self, i: usize) -> (Walker, f64, f64) {
        let w = self.walkers.swap_remove(i);
        (w, self.x.swap_remove(i), self.z.swap_remove(i))
    }

    /// take in a walker handed off by another region on the same
    /// network, keeping its key (so its keyed draws carry on) and its leg.
    /// Keys stay unique only if the regions number from disjoint bases
    /// (`Region::with_id_base`).
    pub fn adopt(&mut self, w: Walker, x: f64, z: f64) {
        self.walkers.push(w);
        self.x.push(x);
        self.z.push(z);
    }

    /// The occupied crosswalks (walkers on a crossing leg), for the cars.
    pub fn bands(&self, out: &mut Vec<crate::vehicles::Band>) {
        out.clear();
        for w in &self.walkers {
            if let Some(l) = &w.leg {
                if l.kind == LegKind::Cross {
                    out.push(crate::vehicles::Band { a: l.pts[l.n as usize - 2], b: l.pts[l.n as usize - 1] });
                }
            }
        }
    }

    /// A new vehicle must leave room for any pedestrian at its landing pose AND
    /// inside its forward spawn braking corridor (spawn speeds reach up to 4.5 m/s).
    pub(crate) fn traffic_landing_clear(&self, body: TrafficObstacle, player: Option<TrafficObstacle>) -> bool {
        let [x, z] = body.pos;
        let (fx, fz) = body.yaw.sin_cos();
        let chassis = (x, z, body.yaw, body.length, body.width);
        let spawn_stop_m = 4.5 * 4.5 / (2.0 * PERSON_DECEL) + PERSON_STOP_MARGIN_M + 1.0;
        let max_ahead = body.length * 0.5 + spawn_stop_m;
        let half_w = body.width * 0.5 + PERSON_SIDE_MARGIN_M + PERSON_CAPSULE_R_M;
        let reach = max_ahead.hypot(half_w) + PERSON_CAPSULE_R_M;
        let overlaps = |px: f64, pz: f64| {
            let dx = px - x;
            let dz = pz - z;
            if dx.abs() > reach || dz.abs() > reach {
                return false;
            }
            if geom::obb_clearance(px, pz, chassis) < PERSON_CAPSULE_R_M {
                return true;
            }
            let fwd = dx * fx + dz * fz;
            let lat = (dx * fz - dz * fx).abs();
            fwd >= 0.0 && fwd <= max_ahead && lat <= half_w
        };
        if player.is_some_and(|p| p.level == body.level && overlaps(p.pos[0], p.pos[1])) {
            return false;
        }
        // Ambient walkers use the surface footway network.
        body.level != 0 || !self.x.iter().zip(&self.z).any(|(&px, &pz)| overlaps(px, pz))
    }

    /// One fixed step of every walker (`updatePedestrians`).
    pub fn step(&mut self, ctx: &WalkCtx, dt: f64, parity: u64) {
        let mut stats = std::mem::take(&mut self.stats);
        // (`--people-groups`) each group's leader by its key: a member whose
        // leader is here is not stepped on its own but as a copy of it, after it.
        let leaders = if ctx.groups { self.leader_index() } else { HashMap::new() };
        for i in 0..self.walkers.len() {
            if self.walkers[i].party.is_some_and(|p| p.slot > 0 && leaders.contains_key(&p.leader)) {
                continue;
            }
            let w = &mut self.walkers[i];
            let mut step_dt = dt;
            if w.far {
                w.lod_debt += dt;
                if (i as u64 + parity) % SIM_TIER_FAR_EVERY as u64 != 0 {
                    continue;
                }
                step_dt = w.lod_debt;
                w.lod_debt = 0.0;
            } else {
                step_dt += w.lod_debt;
                w.lod_debt = 0.0;
            }
            if !ctx.net.footways[w.footway as usize].alive {
                continue;
            }
            let mut clearance = ctx.following_gaps.get(i).copied().unwrap_or_default();
            let social_dir = ctx.social.and_then(|m| m.get(&w.key).copied());
            if !ctx.squeeze_deadlocks {
                if let Some(dir) = social_dir {
                    if dir.avoidance_shift_m.abs() > 1e-4 {
                        clearance.passing_offset = (clearance.passing_offset + dir.avoidance_shift_m)
                            .clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M);
                    }
                }
            }
            let sidestep_rate = if ctx.squeeze_deadlocks && (w.blocked_s > 0.4 || clearance.squeeze) {
                GROUP_STEP_ASIDE_MPS * 1.75
            } else {
                GROUP_STEP_ASIDE_MPS
            };
            let sidestep = sidestep_rate * step_dt;
            let offset = w.passing_offset;
            let shift = (clearance.passing_offset - offset).clamp(-sidestep, sidestep);
            if shift != 0.0 {
                let elevated = ctx.net.footways[w.footway as usize].activity.deck_height_m > 1.5;
                let start = position_at(ctx.net, w, w.s);
                w.passing_offset += shift;
                let end = position_at(ctx.net, w, w.s);
                let mut clear = if elevated {
                    1.0
                } else {
                    vehicle_hit_fraction(ctx, start, end, PERSON_CAPSULE_R_M, true)
                };
                if !elevated && ctx.squeeze_deadlocks && clear > 0.0 {
                    if let Some(pl) = ctx.on_foot_player.filter(|p| p.level == 0) {
                        let min_r = 0.5 * (WALKER_WIDTH_M + pl.width) + 0.06;
                        let d0 = (start[0] - pl.pos[0]).hypot(start[1] - pl.pos[1]);
                        let d1 = (end[0] - pl.pos[0]).hypot(end[1] - pl.pos[1]);
                        if d1 < min_r && d1 < d0 {
                            clear = 0.0;
                        }
                    }
                    // Don't let pedestrian-passing sidesteps drift into a kerb-clipping vehicle ahead
                    // (only reject shifts that strictly worsen forward vehicle clearance).
                    if clear > 0.0 && w.leg.is_none() && w.keeps_walking() {
                        let look_s = (w.s + f64::from(w.dir) * 1.6).clamp(0.0, w.total(ctx.net));
                        let end_ahead = position_at(ctx.net, w, look_s);
                        let end_clear = vehicle_hit_fraction(ctx, end, end_ahead, PERSON_CAPSULE_R_M, false);
                        if end_clear < 1.0 {
                            w.passing_offset = offset;
                            let start_ahead = position_at(ctx.net, w, look_s);
                            let start_clear = vehicle_hit_fraction(ctx, start, start_ahead, PERSON_CAPSULE_R_M, false);
                            w.passing_offset = offset + shift;
                            if end_clear < start_clear - 1e-3 {
                                clear = 0.0;
                            }
                        }
                    }
                }
                w.passing_offset = offset + shift * clear.clamp(0.0, 1.0);
            }
            // (`--npc-life`) held in a chat or a confrontation: stand, turned to the other. A walker
            // whose heading is NaN (the crowd has standing walkers with one, as on main) is not held:
            // held, it keeps the NaN, and a group it leads then places its members at NaN.
            if let Some(dir) = social_dir.filter(|d| d.hold_position && w.leg.is_none() && w.kerb.is_none() && w.yaw.is_finite()) {
                w.social_held = true;
                w.blocked_s = 0.0;
                w.ground_speed = 0.0;
                w.activity = match dir.state {
                    crate::output::SocialState::ChatTalk
                    | crate::output::SocialState::ChatListen
                    | crate::output::SocialState::ArgueTalk
                    | crate::output::SocialState::ArgueListen
                    | crate::output::SocialState::Laugh => Activity::Talk,
                    _ => Activity::Stand,
                };
                if dir.desired_yaw.is_finite() {
                    let step = PEDESTRIAN_TURN_RATE * step_dt.max(0.0);
                    let diff = normalize_angle(dir.desired_yaw - w.yaw);
                    w.yaw = normalize_angle(w.yaw + js_clamp(diff, -step, step));
                }
            } else {
                if w.social_held {
                    w.social_held = false;
                    w.activity = w.ambulatory.unwrap_or(Activity::Walk);
                    w.facing = Facing::Keep;
                }
                step_walker(ctx, w, step_dt, clearance.gap, &mut stats);
                if ctx.squeeze_deadlocks {
                    let trying_to_walk = w.leg.is_none() && w.kerb.is_none() && w.keeps_walking();
                    if trying_to_walk && clearance.ped_blocked && w.ground_speed < 0.20 * w.speed {
                        w.blocked_s = (w.blocked_s + step_dt).min(12.0);
                    } else if !trying_to_walk || w.ground_speed >= 0.35 * w.speed {
                        w.blocked_s = (w.blocked_s - 2.5 * step_dt).max(0.0);
                    }
                    if trying_to_walk && (clearance.squeeze || w.blocked_s > 0.25) {
                        w.party_squeeze = (w.party_squeeze + 1.8 * step_dt).min(1.0);
                    } else {
                        w.party_squeeze = (w.party_squeeze - 0.8 * step_dt).max(0.0);
                    }
                }
            }
            let (x, z) = position(ctx.net, w);
            self.x[i] = x;
            self.z[i] = z;
        }
        self.stats = stats;
        if ctx.groups {
            self.keep_parties(ctx.net, dt, &leaders, ctx.stagger, ctx.loose.then_some(ctx.time), ctx.squeeze_deadlocks, ctx.on_foot_player);
        }
    }

    /// (`--people-groups`) Each group's leader (a walker leading a party of
    /// two or more) by its key.
    fn leader_index(&self) -> HashMap<u32, usize> {
        let mut m = HashMap::new();
        for (i, w) in self.walkers.iter().enumerate() {
            if let Some(p) = w.party {
                if p.slot == 0 && p.size > 1 {
                    m.insert(w.key, i);
                }
            }
        }
        m
    }

    /// (`--people-groups`) Keep each social group together after a step: a
    /// member takes its leader's state (where it is on its walk or leg, its
    /// activity and its schedule: they walk, wait, cross and stop together),
    /// keeping its own key, gait and place; a member whose leader is gone
    /// walks on alone from there. Then every member, the leader too, is drawn
    /// at its place about the anchor (the leader's point on the walk): abreast
    /// (three in a V) while the group walks, side by side along the kerb or
    /// the window while it waits or looks in, on a circle facing its middle
    /// while it stands talking; each place reached at a side step's pace and
    /// each heading at a walker's turning rate.
    fn keep_parties(
        &mut self,
        net: &Network,
        dt: f64,
        leaders: &HashMap<u32, usize>,
        stagger: bool,
        loose: Option<f64>,
        squeeze_deadlocks: bool,
        player: Option<TrafficObstacle>,
    ) {
        let n = self.walkers.len();
        // The leaders' frames: their heading while they walk, held while they stand.
        for &li in leaders.values() {
            let w = &mut self.walkers[li];
            let moving = w.ground_speed > 0.0
                || w.leg.is_some()
                || (squeeze_deadlocks && w.keeps_walking() && w.kerb.is_none() && !w.social_held);
            if let Some(p) = w.party.as_mut() {
                if moving || p.frame.is_nan() {
                    p.frame = w.yaw;
                }
            }
        }
        // The members take their leader's state.
        for i in 0..n {
            let Some(p) = self.walkers[i].party else { continue };
            if p.slot == 0 {
                continue;
            }
            let Some(&li) = leaders.get(&p.leader) else {
                self.walkers[i].party = None;
                continue;
            };
            let lead = self.walkers[li].clone();
            let role = if lead.leg.is_none_or(|l| l.kind == LegKind::Corner) {
                net.footways[lead.footway as usize].activity.role
            } else {
                WalkwayRole::Standard
            };
            let w = &mut self.walkers[i];
            let (key, gait, gait_freq, yaw) = (w.key, w.gait, w.gait_freq, w.yaw);
            *w = lead;
            w.key = key;
            w.party = Some(p);
            w.yaw = yaw;
            w.gait_freq = gait_freq;
            w.gait = gait + if w.ground_speed > 0.0 { gait_freq * dt * (w.ground_speed / w.speed) } else { 0.0 };
            w.lod_debt = 0.0;
            // On semantic promenade/waterfront/marketplace roles (keeping `Standard` bit-identical),
            // avoid cloning a single leader's phone call onto every companion simultaneously.
            if role != WalkwayRole::Standard && w.activity == Activity::Phone {
                w.activity = if w.ground_speed > 0.0 || w.leg.is_some() {
                    Activity::Walk
                } else if matches!(role, WalkwayRole::ScenicWaterfront | WalkwayRole::MarketCounter | WalkwayRole::MezzanineGallery) {
                    Activity::Browse
                } else {
                    Activity::Stand
                };
            }
        }
        // Every member at its place about the anchor.
        let turn = PEDESTRIAN_TURN_RATE * dt.max(0.0);
        for i in 0..n {
            let Some(mut p) = self.walkers[i].party else { continue };
            if p.size < 2 {
                continue;
            }
            let li = if p.slot == 0 { i } else { leaders[&p.leader] };
            let lead = &self.walkers[li];
            let frame = lead.party.map(|q| q.frame).filter(|f| f.is_finite()).unwrap_or(lead.yaw);
            let (ax, az) = position(net, lead);
            let moving = lead.ground_speed > 0.0 || lead.leg.is_some();
            let walking_form = moving
                || (squeeze_deadlocks && lead.keeps_walking() && lead.kerb.is_none() && !lead.social_held);
            let line = !walking_form && (lead.kerb.is_some() || matches!(lead.facing, Facing::Across | Facing::Inward));
            let (k, size) = (p.slot as f64, p.size as f64);
            let mid = k - (size - 1.0) / 2.0;
            let role = if lead.leg.is_none_or(|l| l.kind == LegKind::Corner) {
                net.footways[lead.footway as usize].activity.role
            } else {
                WalkwayRole::Standard
            };
            let on_platform = role == WalkwayRole::TransitPlatform;
            let on_counter = role == WalkwayRole::MarketCounter;
            let on_mezzanine = role == WalkwayRole::MezzanineGallery;
            let mut abreast_m = if on_platform { 0.68 } else if on_counter { 0.72 } else if on_mezzanine { 0.74 } else { GROUP_ABREAST_M };
            let line_m = if on_platform || on_counter {
                0.76
            } else if on_mezzanine {
                0.78
            } else if !walking_form && p.size == 2 && lead.kerb.is_none() {
                0.84
            } else {
                GROUP_ABREAST_M
            };
            let talk_gap_m = if on_platform || on_counter { 0.88 } else if on_mezzanine { 0.92 } else { GROUP_TALK_GAP_M };
            // (`--people-loose`) each group walks as close as it likes, and each
            // member stands a little off its exact place (-0.5..0.5, keyed).
            let key = self.walkers[i].key;
            let off = |salt| if loose.is_some() { walker_draw_salt(key, salt) - 0.5 } else { 0.0 };
            let (jx, jz) = (off("loose-x"), off("loose-z"));
            if loose.is_some() {
                abreast_m *= 0.88 + 0.45 * walker_draw_salt(p.leader, "loose-abreast");
            }
            let sq = if squeeze_deadlocks { lead.party_squeeze.clamp(0.0, 1.0) } else { 0.0 };
            let target = if walking_form {
                let back = if p.size == 3 && p.slot == 1 { -GROUP_V_BACK_M } else { 0.0 };
                let abreast = if stagger {
                    // (`--people-stagger`) the abreast line turned by the group's
                    // own angle (keyed by its leader), the V's middle still back.
                    let turn = (2.0 * walker_draw_salt(p.leader, "stagger") - 1.0) * GROUP_STAGGER_RAD;
                    let (ts, tc) = turn.sin_cos();
                    [mid * abreast_m * tc, mid * abreast_m * ts + back]
                } else {
                    [mid * abreast_m, back]
                };
                let abreast = [abreast[0] + jx * 0.16, abreast[1] + jz * 0.6];
                if sq > 1e-4 {
                    let single_file = [0.0, -k * (WALKER_LEN_M + 0.14)];
                    [
                        abreast[0] + (single_file[0] - abreast[0]) * sq,
                        abreast[1] + (single_file[1] - abreast[1]) * sq,
                    ]
                } else {
                    abreast
                }
            } else if line && lead.kerb.is_some() {
                // at the kerb the leader stands at the crossing's foot; the
                // others along the kerb behind it, none past it into the junction.
                [jx * 0.2, -k * line_m + jz * 0.2]
            } else if line {
                [jx * 0.5, mid * line_m + jz * 0.3]
            } else {
                let grown = if loose.is_some() { 0.85 + 0.4 * walker_draw_salt(p.leader, "loose-circle") } else { 1.0 };
                let r = grown * talk_gap_m / (2.0 * (std::f64::consts::PI / size).sin());
                let a = std::f64::consts::PI + std::f64::consts::TAU * k / size + jx * 0.7;
                [r * a.cos(), r * a.sin()]
            };
            if p.at[0].is_nan() || p.at[1].is_nan() {
                p.at = target;
            } else {
                let (dx, dz) = (target[0] - p.at[0], target[1] - p.at[1]);
                let d = dx.hypot(dz);
                let step_rate = if sq > 0.1 { GROUP_STEP_ASIDE_MPS * 1.75 } else { GROUP_STEP_ASIDE_MPS };
                let reach = step_rate * dt.max(0.0);
                if d <= reach {
                    p.at = target;
                } else {
                    p.at = [p.at[0] + dx * reach / d, p.at[1] + dz * reach / d];
                }
                // Keep a 2-person party from pinching through its midpoint along a straight
                // chord while pivoting between walking abreast and stopping in line/talk.
                if p.size == 2 && !lead.kerb.is_some() && sq <= 1e-4 {
                    let r_cur = p.at[0].hypot(p.at[1]);
                    let r_min = (0.5 * abreast_m).min(target[0].hypot(target[1]));
                    if r_cur > 1e-4 && r_cur < r_min {
                        p.at = [p.at[0] * (r_min / r_cur), p.at[1] * (r_min / r_cur)];
                    }
                }
            }
            // forward (sin, cos) of the frame's heading, across (cos, -sin).
            let (fs, fc) = frame.sin_cos();
            let (mut x, mut z) = (ax + fc * p.at[0] + fs * p.at[1], az - fs * p.at[0] + fc * p.at[1]);
            if squeeze_deadlocks {
                if let Some(pl) = player {
                    let min_r = 0.5 * (WALKER_WIDTH_M + pl.width) + 0.12;
                    let (pdx, pdz) = (x - pl.pos[0], z - pl.pos[1]);
                    let pd = pdx.hypot(pdz);
                    if pd < min_r {
                        let (ux, uz) = if pd > 1e-4 { (pdx / pd, pdz / pd) } else { (fc, -fs) };
                        x = pl.pos[0] + ux * min_r;
                        z = pl.pos[1] + uz * min_r;
                    }
                }
            }
            let want = if walking_form {
                lead.yaw
            } else if line {
                if p.slot > 0 && lead.leg.is_none() && net.footways[lead.footway as usize].activity.view_side != 0 {
                    normalize_angle(lead.yaw + (walker_draw_salt(self.walkers[i].key, "line-yaw") - 0.5) * 0.28)
                } else {
                    lead.yaw
                }
            } else {
                (ax - x).atan2(az - z)
            };
            // (`--people-loose`) standing people look about; talkers less.
            let want = match loose {
                Some(time) if !walking_form => {
                    let share = if line { 1.0 } else { 0.35 };
                    want + share * glance(key, time)
                }
                _ => want,
            };
            let from = if p.yaw.is_nan() { lead.yaw } else { p.yaw };
            p.yaw = normalize_angle(from + js_clamp(normalize_angle(want - from), -turn, turn));
            let w = &mut self.walkers[i];
            w.yaw = p.yaw;
            w.party = Some(Party { frame, ..p });
            self.x[i] = x;
            self.z[i] = z;
        }
    }

    /// Recompute positions without stepping (after spawning).
    pub fn refresh_positions(&mut self, net: &Network) {
        for i in 0..self.walkers.len() {
            let (x, z) = position(net, &self.walkers[i]);
            self.x[i] = x;
            self.z[i] = z;
        }
    }
}

/// (`--people-loose`) Where a standing person looks, radians off their resting
/// heading: each holds a look for 4 to 9 s, then takes another (nearly half
/// the time straight ahead), at most 0.6 rad either way.
fn glance(key: u32, time: f64) -> f64 {
    let period = 4.0 + 5.0 * walker_draw_salt(key, "glance-period");
    let n = (time.max(0.0) / period + walker_draw_salt(key, "glance-phase")) as u32;
    let u = walker_draw(key, "glance-", n);
    if u < 0.45 { 0.0 } else { ((u - 0.45) / 0.55 - 0.5) * 1.2 }
}

/// The drawn ground position: path position, lane offset and crosswalk keep-right.
pub(crate) fn position_at(net: &Network, w: &Walker, arc: f64) -> P2 {
    let (mut x, mut z, dx, dz) = w.at(net, arc);
    let centre = [x,z];
    let keep_side = w.leg.filter(|l| l.kind == LegKind::Cross)
        .map_or(0.0, |l| {
            let sign = if l.retreating { -1.0 } else { 1.0 };
            crossing_offset(arc, l.total) * f64::from(w.dir) * sign
        });
    if w.lateral != 0.0 || keep_side != 0.0 || w.passing_offset != 0.0 {
        let lat_limit = if w.leg.is_none() {
            match net.footways[w.footway as usize].activity.role {
                WalkwayRole::TransitPlatform => PLATFORM_LATERAL_LIMIT_M,
                WalkwayRole::MarketCounter => MARKET_COUNTER_LATERAL_LIMIT_M,
                WalkwayRole::MezzanineGallery => MEZZANINE_LATERAL_LIMIT_M,
                WalkwayRole::ScenicWaterfront => WATERFRONT_LATERAL_LIMIT_M,
                WalkwayRole::Standard | WalkwayRole::CivicMarketplace => WALKER_LATERAL_LIMIT_M,
            }
        } else {
            WALKER_LATERAL_LIMIT_M
        };
        let lat = (w.lateral + keep_side + w.passing_offset)
            .clamp(-lat_limit, lat_limit);
        // `at` returns the unit direction; the JS offsets along (-dz, dx) of the segment.
        x += -dz * lat;
        z += dx * lat;
    }
    if let Some(map) = net.walk_map.as_ref().filter(|_| net.footways[w.footway as usize].activity.deck_height_m <= 0.05) {
        if !map.clear(centre, [x,z]) {return map.outside(centre);}
    }
    [x, z]
}

fn crossing_offset(arc: f64, total: f64) -> f64 {
    if total <= 2.0 * CROSS_KEEP_RAMP_M { return 0.0; }
    let ramp = (arc / CROSS_KEEP_RAMP_M).min((total - arc) / CROSS_KEEP_RAMP_M).clamp(0.0, 1.0);
    CROSS_KEEP_SIDE_M * ramp
}

fn position(net: &Network, w: &Walker) -> (f64, f64) {
    let [x, z] = position_at(net, w, w.s);
    (x, z)
}

fn foot_end_arc(net: &Network, f: FootwayId, end: usize) -> f64 {
    net.footways[f as usize].ends[end].kerb_trim
}

/// `signalCrossingMayStart`: Some(may start) at a signal that serves this crossing, None to take a gap.
fn signal_may_start(ctx: &WalkCtx, junction: JunctionId, link: &[P2; 2], own_seconds: f64) -> Option<bool> {
    let j = &ctx.net.junctions[junction as usize];
    let bearing = (link[1][1] - link[0][1]).atan2(link[1][0] - link[0][0]);
    let axis = j.crossing_axis(bearing)?;
    let remaining = j.ped_remaining(axis, ctx.time);
    if !(remaining > 0.0) {
        return Some(false);
    }
    let t = &ctx.net.timing;
    let link_length = geom::hypot(link[1][0] - link[0][0], link[1][1] - link[0][1]);
    let crosswalk = j.ped_crossing_length(axis, link_length);
    let clearance = crosswalk / t.ped_speed_mps;
    let own_full = own_seconds.max(0.0);
    let own = if link_length > crosswalk && link_length > 0.0 { own_full * (crosswalk / link_length) } else { own_full };
    Some(remaining >= clearance.max(own) + t.ped_buffer_s)
}

/// `crossingIsClearOfTraffic(link, crossingSeconds)`.
fn clear_of_traffic(ctx: &WalkCtx, link: &[P2; 2], crossing_seconds: f64) -> bool {
    let mx = (link[0][0] + link[1][0]) / 2.0;
    let mz = (link[0][1] + link[1][1]) / 2.0;
    let exposure = crossing_seconds.max(0.0) + ctx.net.timing.ped_buffer_s;
    let half_span = geom::hypot(link[1][0] - link[0][0], link[1][1] - link[0][1]) / 2.0;
    for (k, &speed) in ctx.fleet.spd.iter().enumerate() {
        if speed <= 1.0 || ctx.fleet.level[k] != 0 {
            continue;
        }
        let dx = mx - ctx.fleet.x[k];
        let dz = mz - ctx.fleet.z[k];
        let range = geom::hypot(dx, dz);
        if range <= MIN_BUMPER_GAP * 2.0 {
            return false;
        }
        let (fx, fz) = ctx.fleet.yaw[k].sin_cos();
        let closing = (dx * fx + dz * fz) / (if range == 0.0 { 1.0 } else { range }) * speed;
        if closing <= 0.5 {
            continue;
        }
        let miss = (dx * fz - dz * fx).abs();
        if miss > half_span + CROSSING_MISS_MARGIN_M {
            continue;
        }
        if range / closing <= exposure {
            return false;
        }
        if range <= CROSSING_GAP_M {
            return false;
        }
    }
    true
}

fn vehicle_hit_fraction(ctx: &WalkCtx, start: P2, end: P2, radius: f64, allow_escape: bool) -> f64 {
    let [dx, dz] = [end[0] - start[0], end[1] - start[1]];
    let span = dx.hypot(dz);
    if span == 0.0 { return f64::INFINITY; }
    let centre = [start[0] + dx / 2.0, start[1] + dz / 2.0];
    let mut hit = f64::INFINITY;
    let mut check = |c: TrafficObstacle| {
        let reach = span / 2.0 + radius + c.length.hypot(c.width) / 2.0;
        if c.level == 0 && (c.pos[0] - centre[0]).powi(2) + (c.pos[1] - centre[1]).powi(2) <= reach * reach {
            let body = (c.pos[0], c.pos[1], c.yaw, c.length, c.width);
            if let Some(fraction) = geom::disc_sweep_hit(start, end, radius, body, allow_escape) {
                hit = hit.min(fraction);
            }
        }
    };
    let mut fleet_car = |i: usize| {
        let car = &ctx.fleet.cars[i];
        if ctx.fleet.level[i] == 0 && !ctx.traffic_observations.iter().any(|o| o.fleet_id == Some(car.id)) {
            check(TrafficObstacle {
                pos: [ctx.fleet.x[i], ctx.fleet.z[i]], yaw: ctx.fleet.yaw[i],
                length: car.len, width: car.wid, level: 0,
            });
        }
    };
    if let Some((grid, reach)) = ctx.obstacle_grid {
        let r = reach + radius;
        grid.query(start[0].min(end[0]) - r, start[1].min(end[1]) - r,
            start[0].max(end[0]) + r, start[1].max(end[1]) + r, |i| fleet_car(i as usize));
    } else {
        (0..ctx.fleet.cars.len()).for_each(fleet_car);
    }
    ctx.vehicle.into_iter().chain(ctx.traffic_observations.iter().map(|o| o.obstacle)).for_each(check);
    hit
}

fn crossing_route_clear(ctx: &WalkCtx, wait: &KerbWait) -> bool {
    let route = wait.walk.as_ref().map_or(wait.link.as_slice(), |points| points.as_slice());
    let length = |a: P2, b: P2| (b[0] - a[0]).hypot(b[1] - a[1]);
    let total = wait.length + wait.walk.map_or(0.0, |p| length(p[0], p[1]));
    let mut start_arc = 0.0;
    let mut previous = route[0];
    for edge in route.windows(2) {
        let [a, b] = [edge[0], edge[1]];
        let span = length(a, b);
        if span == 0.0 { continue; }
        let end_arc = start_arc + span;
        let (dx, dz) = ((b[0] - a[0]) / span, (b[1] - a[1]) / span);
        let at = |arc: f64| {
            let keep = crossing_offset(arc, total);
            let along = arc - start_arc;
            [a[0] + dx * along - dz * keep, a[1] + dz * along + dx * keep]
        };
        // Include the direction change at the kerb and the two points at
        // which the keep-side offset starts or stops changing.
        let bends = [CROSS_KEEP_RAMP_M, total - CROSS_KEEP_RAMP_M];
        for arc in std::iter::once(start_arc)
            .chain(bends.into_iter().filter(|&s| total > 2.0 * CROSS_KEEP_RAMP_M && start_arc < s && s < end_arc))
            .chain(std::iter::once(end_arc))
        {
            let next = at(arc);
            if vehicle_hit_fraction(ctx, previous, next, PERSON_CAPSULE_R_M, false).is_finite() {
                return false;
            }
            previous = next;
        }
        start_arc = end_arc;
    }
    true
}

fn begin_leg(net: &Network, w: &mut Walker, pts: &[P2], next: FootwayId, next_end: u8, kind: LegKind, arc: f64, dir: i8) {
    let n = pts.len().min(3);
    let mut leg_pts = [[0.0; 2]; 3];
    leg_pts[..n].copy_from_slice(&pts[..n]);
    let mut cum = [0.0; 3];
    for i in 1..n {
        cum[i] = cum[i - 1] + geom::hypot(leg_pts[i][0] - leg_pts[i - 1][0], leg_pts[i][1] - leg_pts[i - 1][1]);
    }
    let total = cum[n - 1];
    if !(total > 0.05) {
        adopt(net, w, next, next_end, arc, dir);
        return;
    }
    let origin_fw = w.footway;
    let origin_arc = w.s;
    let origin_lateral = w.lateral;
    let origin_dir = if w.dir == 0 { 1 } else { -w.dir };
    w.leg = Some(Leg { pts: leg_pts, n: n as u8, cum, total, kind, next, next_end, arc, dir, origin_fw, origin_end: 0, origin_arc, origin_lateral, origin_dir, retreating: false });
    w.s = 0.01;
    w.dir = 1;
    w.leg_blocked = 0.0;
    w.activity = Activity::Walk;
    w.facing = Facing::Keep;
}

/// `adoptFootwayPath(pedestrian, index, end, arc, dir)`.
fn adopt(net: &Network, w: &mut Walker, index: FootwayId, end: u8, arc: f64, dir: i8) -> bool {
    let f = &net.footways[index as usize];
    if !f.alive {
        return false;
    }
    let total = if f.length > 0.0 { f.length } else { 0.01 };
    let previous_side = w.road_side;
    w.footway = index;
    w.road_side = f.road_side;
    w.leg = None;
    w.leg_blocked = 0.0;
    if let Some(h) = w.lateral_hold.take() {
        w.lateral = h;
    } else if w.road_side != previous_side && w.lateral != 0.0 {
        w.lateral = -w.lateral;
    }
    if !arc.is_nan() {
        w.s = js_clamp(arc, 0.01, (total - 0.01).max(0.01));
        if dir != 0 {
            w.dir = dir;
        }
        return true;
    }
    if end == 0 {
        w.dir = 1;
        w.s = total.min(f.ends[0].kerb_trim + 0.01);
    } else {
        w.dir = -1;
        w.s = (total - f.ends[1].kerb_trim - 0.01).max(0.0);
    }
    true
}

/// `considerCrossing(pedestrian, end)`.
fn consider_crossing(net: &Network, w: &mut Walker, end: usize, stats: &mut CrowdStats) {
    let f = &net.footways[w.footway as usize];
    let far = f.cross[end];
    if !f.routable || far == NONE {
        return;
    }
    let node_id = f.ends[end].node;
    if w.cross_node == node_id {
        return;
    }
    w.cross_node = node_id;
    if node_id == NONE {
        return;
    }
    let node = &net.foot_nodes[node_id as usize];
    let junction = node.ends.len() > 2;
    let signal = node.signal;
    if signal == NONE && !junction {
        return;
    }
    // (`--crowd`) no crosswalk mapped at this band: crossed only on a signal;
    // (`--people-crosswalks`) no zebra drawn: not crossed, signal or not.
    if f.ends[end].no_crossing && (signal == NONE || f.ends[end].zebra_only) {
        return;
    }
    w.cross_leg += 1;
    let share = if signal != NONE { CROSSING_SHARE } else { UNSIGNALLED_CROSSING_SHARE };
    if walker_draw(w.key, "cross-", w.cross_leg) >= share {
        return;
    }
    let other = &net.footways[far as usize];
    if !other.alive {
        return;
    }
    let band_arc = f.ends[end].crossing_arc;
    let band_s = if end == 1 { f.length - band_arc } else { band_arc };
    let off = (w.s - band_s).abs();
    if off > CROSSING_BAND_REACH_M {
        stats.declined_off_band += 1;
        return;
    }
    let mut station = if off > CROSSING_BAND_SNAP_M { js_clamp(band_s, 0.0, f.length) } else { w.s };
    let offset = f.original_arc_start.unwrap_or(0.0) - other.original_arc_start.unwrap_or(0.0);
    if f.original_arc_start.is_some() || other.original_arc_start.is_some() {
        let far_walk = other.ends[0].kerb_trim..=other.length - other.ends[1].kerb_trim;
        if !far_walk.contains(&(station + offset)) {
            let near_walk = f.ends[0].kerb_trim..=f.length - f.ends[1].kerb_trim;
            if !near_walk.contains(&band_s) || !far_walk.contains(&(band_s + offset)) {
                return;
            }
            station = band_s;
        }
    }
    let far_station = station + offset;
    let (hx, hz, _, _, _) = geom::at_arc(&f.pts, &f.cum, station);
    let (tx, tz, _, _, _) = geom::at_arc(&other.pts, &other.cum, js_clamp(far_station, 0.0, other.length));
    let lateral = w.lateral;
    let (nx, nz) = (f.normal[0], f.normal[1]);
    let far_lateral = -lateral;
    let from = [hx + nx * lateral, hz + nz * lateral];
    let to = [tx + nx * far_lateral, tz + nz * far_lateral];
    let length = geom::hypot(to[0] - from[0], to[1] - from[1]);
    if !(length > 1.0) {
        return;
    }
    let walk = if station != w.s {
        let (sx, sz, _, _, _) = geom::at_arc(&f.pts, &f.cum, w.s);
        Some([[sx + nx * lateral, sz + nz * lateral], from, to])
    } else {
        None
    };
    w.kerb = Some(KerbWait {
        signal,
        link: [from, to],
        walk,
        next: far,
        next_end: end as u8,
        arc: far_station,
        dir: w.dir,
        lateral: far_lateral,
        length,
        elapsed: 0.0,
    });
    stats.kerb_waits += 1;
}

/// Where a footway's walking line meets its end's kerb (its kerb trim in from the end).
fn kerb_point(net: &Network, fw: FootwayId, end: u8) -> P2 {
    let f = &net.footways[fw as usize];
    let arc = if end == 1 { f.length - f.ends[1].kerb_trim } else { f.ends[0].kerb_trim };
    let (x, z, _, _, _) = geom::at_arc(&f.pts, &f.cum, arc.clamp(0.0, f.length));
    [x, z]
}

/// Whether footway end `b` is on the same corner of
/// foot node `node` as end `a`: no street leg of the node (a footway's own
/// direction out of it) points between their kerb points, as seen from the
/// node. The JS joins every footway end at a junction's node, so a corner
/// leg could take a walker off one corner and across the road to another,
/// with no crosswalk or signal.
fn same_corner(net: &Network, node: &crate::network::FootNode, a: (FootwayId, u8), b: (FootwayId, u8)) -> bool {
    let c = node.pos;
    let angle = |p: P2| (p[1] - c[1]).atan2(p[0] - c[0]);
    let ta = angle(kerb_point(net, a.0, a.1));
    let arc = normalize_angle(angle(kerb_point(net, b.0, b.1)) - ta);
    for &(fw, e) in &node.ends {
        let f = &net.footways[fw as usize];
        if !f.alive || f.pts.len() < 2 {
            continue;
        }
        let n = f.pts.len();
        let (p, q) = if e == 0 { (f.pts[0], f.pts[1]) } else { (f.pts[n - 1], f.pts[n - 2]) };
        let x = normalize_angle((q[1] - p[1]).atan2(q[0] - p[0]) - ta);
        let inside = if arc >= 0.0 { x > 1e-3 && x < arc - 1e-3 } else { x < -1e-3 && x > arc + 1e-3 };
        if inside {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PathEnd { Continued, Wait, Reverse }

/// `continueAlongFootway(pedestrian, node, fromIndex, fromEnd)`.
fn continue_along(ctx: &WalkCtx, w: &mut Walker, node_id: u32, from_end: usize, stats: &mut CrowdStats) -> PathEnd {
    let net = ctx.net;
    let node = &net.foot_nodes[node_id as usize];
    let from = w.footway;
    let from_way = &net.footways[from as usize];
    let from_segment = from_way.segment;
    let corner_only = net.contain_walk_corners || from_way.ends[from_end].zebra_only;
    let admitted = |fw: FootwayId, e: u8| {
        !corner_only || (fw != from_way.cross[from_end] && same_corner(net, node, (from, from_end as u8), (fw, e)))
    };
    let weight = |fw: FootwayId| {
        let path = &net.footways[fw as usize];
        let mut w = path.weight;
        if path.segment == from_segment { w *= 0.05; }
        if path.visits.iter().any(|v| eo_data::places::PlaceKind::is_open_hours(v.stop.hours, ctx.hour)) {
            w *= 2.0;
        }
        w.max(0.01)
    };
    let mut total_weight = 0.0;
    let mut count = 0;
    for &(fw, e) in &node.ends {
        if fw == from || !net.footways[fw as usize].alive || !admitted(fw, e) {
            continue;
        }
        total_weight += weight(fw);
        count += 1;
    }
    if count == 0 {
        return PathEnd::Reverse;
    }
    let next_leg = w.route_leg + 1;
    let mut roll = walker_draw(w.key, "route-", next_leg) * total_weight;
    let mut chosen = None;
    let mut last = None;
    for &(fw, e) in &node.ends {
        if fw == from || !net.footways[fw as usize].alive || !admitted(fw, e) {
            continue;
        }
        last = Some((fw, e));
        roll -= weight(fw);
        if roll <= 0.0 && chosen.is_none() {
            chosen = Some((fw, e));
        }
    }
    let (mut to_fw, mut to_end) = chosen.or(last).unwrap();
    let f = &net.footways[from as usize];
    let from_arc = if from_end == 1 { f.length - foot_end_arc(net, from, 1) } else { foot_end_arc(net, from, 0) };
    let (fx, fz, fdx, fdz, _) = geom::at_arc(&f.pts, &f.cum, from_arc);
    let out_from = if from_end == 1 { [fdx, fdz] } else { [-fdx, -fdz] };
    let lateral = w.lateral;
    let build_corner = |cand_fw: FootwayId, cand_end: u8| -> (f64, [P2; 3], usize) {
        let t = &net.footways[cand_fw as usize];
        let to_arc = if cand_end == 1 { t.length - foot_end_arc(net, cand_fw, 1) } else { foot_end_arc(net, cand_fw, 0) };
        let (tx, tz, tdx, tdz, _) = geom::at_arc(&t.pts, &t.cum, to_arc);
        let lateral_to = if w.road_side == t.road_side { lateral } else { -lateral };
        let p0 = [fx + f.normal[0] * lateral, fz + f.normal[1] * lateral];
        let p1 = [tx + t.normal[0] * lateral_to, tz + t.normal[1] * lateral_to];
        if ctx.squeeze_deadlocks {
            // Smooth 3-point rounded corner fillet bent toward the sidewalk tangent apex so walkers
            // arc naturally around street corners instead of cutting sharp straight diagonals.
            let back_to = if cand_end == 0 { [-tdx, -tdz] } else { [tdx, tdz] };
            let chord = geom::hypot(p1[0] - p0[0], p1[1] - p0[1]);
            let turn_cos = out_from[0] * (-back_to[0]) + out_from[1] * (-back_to[1]);
            if chord > 1.2 && chord < 14.0 && turn_cos > -0.75 && turn_cos < 0.85 {
                let det = out_from[0] * (-back_to[1]) - out_from[1] * (-back_to[0]);
                if det.abs() > 0.18 {
                    let rx = p1[0] - p0[0];
                    let rz = p1[1] - p0[1];
                    let a = (rx * (-back_to[1]) - rz * (-back_to[0])) / det;
                    let b = (out_from[0] * rz - out_from[1] * rx) / det;
                    if a > 0.25 && b > 0.25 && a < chord * 0.90 && b < chord * 0.90 {
                        let apex = [p0[0] + out_from[0] * a, p0[1] + out_from[1] * a];
                        let mid = [
                            0.25 * p0[0] + 0.50 * apex[0] + 0.25 * p1[0],
                            0.25 * p0[1] + 0.50 * apex[1] + 0.25 * p1[1],
                        ];
                        let chord_mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
                        if geom::hypot(mid[0] - chord_mid[0], mid[1] - chord_mid[1]) <= 2.4
                            && !vehicle_hit_fraction(ctx, p0, mid, PERSON_CAPSULE_R_M, false).is_finite()
                            && !vehicle_hit_fraction(ctx, mid, p1, PERSON_CAPSULE_R_M, false).is_finite()
                        {
                            return (lateral_to, [p0, mid, p1], 3);
                        }
                    }
                }
            }
        }
        (lateral_to, [p0, p1, [0.0; 2]], 2)
    };
    let from_elevated = from_way.activity.deck_height_m > 1.5;
    let corner_blocked = |pts: &[P2; 3], n: usize| {
        !from_elevated && pts[..n].windows(2).any(|e| net.walk_map.as_ref().is_some_and(|m| !m.clear(e[0], e[1])) || vehicle_hit_fraction(ctx, e[0], e[1], PERSON_CAPSULE_R_M, false).is_finite())
    };
    let (mut lateral_to, mut pts, mut pts_n) = build_corner(to_fw, to_end);
    if corner_blocked(&pts, pts_n) {
        if !ctx.squeeze_deadlocks {
            return PathEnd::Wait;
        }
        let mut found = None;
        for &(fw, e) in &node.ends {
            if fw == from || (fw == to_fw && e == to_end) || !net.footways[fw as usize].alive || !admitted(fw, e) {
                continue;
            }
            let (lt, p, pn) = build_corner(fw, e);
            if !corner_blocked(&p, pn) {
                found = Some((fw, e, lt, p, pn));
                break;
            }
        }
        if let Some((fw, e, lt, p, pn)) = found {
            to_fw = fw;
            to_end = e;
            lateral_to = lt;
            pts = p;
            pts_n = pn;
        } else {
            return PathEnd::Wait;
        }
    }
    w.route_leg = next_leg;
    w.lateral_hold = Some(lateral_to);
    w.lateral = 0.0;
    w.cross_node = NONE;
    w.leg_blocked = 0.0;
    stats.continuations += 1;
    begin_leg(net, w, &pts[..pts_n], to_fw, to_end, LegKind::Corner, f64::NAN, 0);
    PathEnd::Continued
}

/// `routeAtPathEnd(pedestrian, end)`.
fn route_at_end(ctx: &WalkCtx, w: &mut Walker, end: usize, stats: &mut CrowdStats) -> PathEnd {
    let net = ctx.net;
    if w.kerb.is_some() { return PathEnd::Wait; }
    if let Some(leg) = w.leg {
        if leg.kind == LegKind::Cross && !leg.retreating {
            stats.crossings_completed += 1;
        }
        if leg.retreating {
            w.lateral_hold.get_or_insert(leg.origin_lateral);
            w.passing_offset = 0.0;
        }
        return if adopt(net, w, leg.next, leg.next_end, leg.arc, leg.dir) { PathEnd::Continued } else { PathEnd::Reverse };
    }
    let f = &net.footways[w.footway as usize];
    if !f.routable {
        return PathEnd::Reverse;
    }
    let node = f.ends[end].node;
    if node == NONE {
        return PathEnd::Reverse;
    }
    let result = continue_along(ctx, w, node, end, stats);
    if result == PathEnd::Reverse {
        stats.reversals += 1;
    }
    result
}

#[cfg(test)]
mod corner_tests {
    use super::*;
    use crate::network::{FootEndBuild, FootNodeBuild, FootwayBuild, NetworkBuild};
    use crate::standards::{SignalTiming, Standards};

    fn walk_context<'a>(net: &'a Network, fleet: &'a Fleet, vehicle: Option<TrafficObstacle>) -> WalkCtx<'a> {
        WalkCtx {
            net, fleet, obstacle_grid: None, vehicle, on_foot_player: None, time: 0.0, hour: 12.0,
            traffic_observations: &[], groups: false, windows: false, stagger: false, loose: false, following_gaps: &[],
            social: None, squeeze_deadlocks: false,
        }
    }

    #[test]
    fn a_corner_leg_stays_on_the_sidewalk_in_the_paved_preview() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let make_way = |x, a, b, side, cross_index, keys: [&str; 2]| {
            let end = FootEndBuild {
                kerb_trim: 0.0,
                crossing_arc: 2.0,
                no_crossing: false,
                zebra_only: false,
            };
            FootwayBuild {
                points: vec![[x, a], [x, b]],
                highway: "residential".into(),
                segment: if a == 0.0 { "north" } else { "south" }.into(),
                road_side: side,
                node_keys: Some(keys.map(str::to_owned)),
                normal: [1.0, 0.0],
                cross_index: [cross_index; 2],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            }
        };
        for (strict, continuation, expected) in [
            (false, false, Some(1)),
            (true, false, None),
            (true, true, Some(2)),
        ] {
            let mut net = Network::new(timing.clone());
            let mut footways = vec![
                make_way(-4.0, -20.0, 0.0, -1, Some(1), ["south", "junction"]),
                make_way(4.0, -20.0, 0.0, 1, Some(0), ["south", "junction"]),
            ];
            if continuation {
                footways.push(make_way(-5.0, 0.0, 20.0, -1, None, ["junction", "north"]));
            }
            net.add(NetworkBuild {
                footways,
                foot_nodes: vec![FootNodeBuild { key: "junction".into(), pos: [0.0, 0.0], signal: None }],
                contain_walk_corners: strict,
                ..Default::default()
            });
            let mut walker = Walker::new(1, 0, 20.0, 1, 1.0, 0.0, -1, false, 0.0);
            let fleet = Fleet::default();
            let ctx = walk_context(&net, &fleet, None);
            if continuation {
                let car = TrafficObstacle { pos: [-4.5, 0.0], yaw: 0.0, length: 4.0, width: 2.0, level: 0 };
                let occupied = walk_context(&net, &fleet, Some(car));
                assert_eq!(route_at_end(&occupied, &mut walker, 1, &mut CrowdStats::default()), PathEnd::Wait);
                assert!(walker.leg.is_none());
                assert_eq!(walker.route_leg, 0);
            }
            assert_eq!(route_at_end(&ctx, &mut walker, 1, &mut CrowdStats::default()) == PathEnd::Continued, expected.is_some());
            assert_eq!(walker.leg.map(|leg| (leg.kind, leg.next)), expected.map(|path| (LegKind::Corner, path)));
        }
    }

    #[test]
    fn a_cut_sidewalk_can_use_a_crossing_band_that_both_kerbs_still_reach() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        let walk = |x, from, trim, cross, side| FootwayBuild {
            points: vec![[x, from], [x, 20.0]], highway: "residential".into(), segment: "street".into(),
            road_side: side, normal: [1.0, 0.0], node_keys: Some(["node".into(), format!("end-{x}")]),
            cross_index: [cross, None], original_arc_start: Some(from), tile: None,
            ends: [
                FootEndBuild { kerb_trim: trim, crossing_arc: 5.0 - from, no_crossing: false, zebra_only: false },
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
            ],
        };
        net.add(NetworkBuild {
            footways: vec![walk(0.0, 0.0, 3.0, Some(1), 1), walk(8.0, 4.8, 0.0, Some(0), -1), walk(16.0, 0.0, 0.0, None, 1)],
            foot_nodes: vec![FootNodeBuild { key: "node".into(), pos: [4.0, 0.0], signal: None }],
            ..Default::default()
        });
        let key = (0..64).find(|&key| walker_draw(key, "cross-", 1) < UNSIGNALLED_CROSSING_SHARE).unwrap();
        let walker_at_kerb = || Walker::new(key, 0, 4.4, -1, 1.2, 0.0, 1, false, 0.0);
        let mut walker = walker_at_kerb();
        consider_crossing(&net, &mut walker, 0, &mut CrowdStats::default());
        let wait = walker.kerb.expect("the two sidewalks meet the crossing band");
        assert_eq!(wait.link, [[0.0, 5.0], [8.0, 5.0]]);
        assert!(wait.walk.is_some(), "first walk along the intact sidewalk to the band");

        net.footways[1].ends[0].kerb_trim = 0.4;
        let mut walker = walker_at_kerb();
        consider_crossing(&net, &mut walker, 0, &mut CrowdStats::default());
        assert!(walker.kerb.is_none(), "the far kerb no longer reaches the band");
    }

    #[test]
    fn a_walker_holds_at_an_occupied_crossing_and_stops_short_of_a_new_obstruction() {
        use crate::signals::{AxisInput, JunctionInput, MemberInput, SignalJunction};
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        let footway = |x| FootwayBuild {
            points: vec![[x, -20.0], [x, 0.0]], highway: "residential".into(), segment: "street".into(),
            road_side: 1, normal: [1.0, 0.0], cross_index: [None; 2], original_arc_start: None,
            node_keys: Some([format!("start-{x}"), "crossing".into()]), tile: None,
            ends: std::array::from_fn(|_| FootEndBuild { kerb_trim: 0.0, crossing_arc: 2.0, no_crossing: false, zebra_only: false }),
        };
        net.add(NetworkBuild { footways: vec![footway(0.0), footway(8.0)], ..Default::default() });
        let signal = SignalJunction::build(&JunctionInput {
            signal_ids: vec!["signal".into()], centre: [4.0, 0.0], phase_offset: 0.0, orphan: false,
            axes: [0.0, std::f64::consts::FRAC_PI_2].into_iter().enumerate().map(|(lane, bearing)| AxisInput {
                bearing, members: vec![MemberInput { lane: lane as u32, highway: "residential".into(),
                    posted_mps: 11.0, recorded_mps: None, stop_offset_m: 6.0, carriageway_half_m: Some(4.0) }],
            }).collect(), crossing_m: vec![8.0; 2], tile: None,
        }, &net.timing);
        let axis = signal.crossing_axis(0.0).unwrap();
        let walk_time = signal.offset_s + signal.axes[axis].ped.as_ref().unwrap().walk_start_s + 0.001;
        net.junctions.push(signal);
        let fleet = Fleet::default();
        for (signal, time) in [(NONE, 0.0), (0, walk_time)] {
            let mut car = TrafficObstacle { pos: [4.0, 0.0], yaw: 0.0, length: 4.0, width: 2.0, level: 0 };
            let mut walker = Walker::new(1, 0, 20.0, 1, 1.2, 0.0, 1, false, 0.0);
            let link = [[0.0, 0.0], [8.0, 0.0]];
            walker.kerb = Some(KerbWait {
                signal, link, walk: None, next: 1, next_end: 1, arc: 20.0,
                dir: -1, lateral: 0.0, length: 8.0, elapsed: 0.0,
            });
            let mut ctx = walk_context(&net, &fleet, Some(car));
            ctx.time = time;
            if signal != NONE { assert_eq!(signal_may_start(&ctx, signal, &link, 8.0 / walker.speed), Some(true)); }
            let mut stats = CrowdStats::default();
            step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            assert!(walker.kerb.is_some() && walker.leg.is_none());
            assert_eq!((walker.s, walker.dir, walker.ground_speed), (20.0, 1, 0.0));

            car.level = 1;
            ctx.vehicle = Some(car);
            step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            assert_eq!(walker.leg.map(|leg| leg.kind), Some(LegKind::Cross));
            assert!(walker.kerb.is_none());
            assert_eq!(stats.crossings_started, 1);
            assert_eq!(stats.starts_outside_walk, 0);

            let before = walker.s;
            car.level = 0;
            car.yaw = std::f64::consts::FRAC_PI_2;
            car.pos[0] = position_at(&net, &walker, before)[0] + car.length / 2.0 + PERSON_CAPSULE_R_M + 0.005;
            ctx.vehicle = Some(car);
            step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            assert!(walker.s > before && walker.s < before + 0.01, "the stride should stop short of the chassis");
        }
    }

    #[test]
    fn daily_walk_follows_the_detour_waits_at_the_stop_and_walks_on() {
        use crate::navigation::{Action, Stop, WalkMap};
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        let mut map = WalkMap::default();
        map.add_barrier(&[[-1., 5.], [1., 5.], [1., 8.], [-1., 8.]], 0.8);
        map.add_stop(Stop { at: [0.5, 15.], action: Action::Transit, hours: [6., 22.] });
        net.walk_map = Some(std::sync::Arc::new(map));
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[0., 0.], [0., 6.], [0., 25.]],
                highway: "residential".into(), segment: "street".into(),
                road_side: 1, normal: [1., 0.], cross_index: [None; 2],
                original_arc_start: None, node_keys: None, tile: None,
                ends: std::array::from_fn(|_| FootEndBuild {
                    kerb_trim: 0., crossing_arc: 0., no_crossing: true, zebra_only: false,
                }),
            }],
            ..Default::default()
        });
        let make = |id| Walker::new(id, 0, 1., 1, 1.3, 0., 1, false, 0.);
        let dt = 1. / 30.;
        let mut w = (0..100).map(make).find_map(|mut w| {
            w.visit_place(&net, 8., dt);
            w.visit.is_some().then_some(w)
        }).unwrap();
        let mut closed = make(w.key);
        closed.visit_place(&net, 23., dt);
        assert!(closed.visit.is_none());
        let fleet = Fleet::default();
        let mut ctx = walk_context(&net, &fleet, None);
        ctx.hour = 8.;
        let mut stats = CrowdStats::default();
        let mut waiting = 0.;
        let mut prev = position_at(&net, &w, w.s);
        for _ in 0..3000 {
            ctx.time += dt;
            step_walker(&ctx, &mut w, dt, f64::INFINITY, &mut stats);
            let now = position_at(&net, &w, w.s);
            assert!(net.walk_map.as_ref().unwrap().clear(prev, now));
            assert!((now[0]-prev[0]).hypot(now[1]-prev[1]) <= w.speed * dt + 1e-6);
            if w.dwell > 0. {
                assert_eq!(w.ground_speed, 0.);
                assert!((now[1]-15.).abs() < 0.3);
                waiting += dt;
            }
            prev = now;
            if now[1] > 19. { break; }
        }
        assert!(waiting >= 7.9 && prev[1] > 19.);
    }

    #[test]
    fn a_walker_on_a_sidewalk_stops_short_of_a_vehicle() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[0.0, 0.0], [0.0, 20.0]],
                highway: "residential".into(), segment: "street".into(),
                road_side: 1, normal: [1.0, 0.0], cross_index: [None; 2],
                original_arc_start: None, node_keys: None, tile: None,
                ends: std::array::from_fn(|_| FootEndBuild {
                    kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false,
                }),
            }],
            ..Default::default()
        });
        let mut walker = Walker::new(1, 0, 8.0, 1, 1.2, 0.0, 1, false, 0.0);
        let [x, z] = position_at(&net, &walker, walker.s);
        let mut vehicle = TrafficObstacle {
            pos: [x, z + 2.0 + PERSON_CAPSULE_R_M + 0.005], yaw: 0.0,
            length: 4.0, width: 2.0, level: 0,
        };
        let fleet = Fleet::default();
        let mut ctx = walk_context(&net, &fleet, Some(vehicle));
        let mut stats = CrowdStats::default();
        step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
        assert!(walker.leg.is_none());
        assert!(walker.s > 8.0 && walker.s < 8.01);

        let before = walker.s;
        vehicle.level = 1;
        ctx.vehicle = Some(vehicle);
        step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
        assert!((walker.s - before - walker.speed * FIXED_STEP_S).abs() < 1e-9);
    }

    #[test]
    fn a_retreating_crossing_walker_preserves_world_position_and_never_clips_vehicle() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        net.add(NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[0.0, 0.0], [0.0, 20.0]],
                highway: "residential".into(), segment: "street".into(),
                road_side: 1, normal: [1.0, 0.0], cross_index: [None; 2],
                original_arc_start: None, node_keys: None, tile: None,
                ends: std::array::from_fn(|_| FootEndBuild {
                    kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false,
                }),
            }],
            ..Default::default()
        });
        let mut walker = Walker::new(1, 0, 10.0, 1, 1.2, 0.25, 1, false, 0.0);
        let kerb = position_at(&net, &walker, walker.s);
        walker.lateral_hold = Some(walker.lateral);
        walker.lateral = 0.0;
        begin_leg(&net, &mut walker, &[kerb, [10.0, kerb[1]]], 0, 0, LegKind::Cross, 10.0, 1);
        walker.s = 3.0;
        let [px, pz] = position_at(&net, &walker, walker.s);
        // Place a stopped truck directly in front of the walker AND just beside the reversed normal.
        let truck = TrafficObstacle {
            pos: [px + 3.81 + PERSON_CAPSULE_R_M + 0.01, pz - 0.1],
            yaw: std::f64::consts::FRAC_PI_2,
            length: 7.62,
            width: 2.44,
            level: 0,
        };
        let fleet = Fleet::default();
        let ctx = walk_context(&net, &fleet, Some(truck));
        let mut stats = CrowdStats::default();
        let mut prev_pos = [px, pz];
        let mut retreated = false;
        for _ in 0..600 {
            step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            let cur = position_at(&net, &walker, walker.s);
            let step_dist = geom::hypot(cur[0] - prev_pos[0], cur[1] - prev_pos[1]);
            assert!(step_dist < 0.15, "walker jumped {step_dist:.3} m during leg retreat");
            assert!(
                geom::obb_clearance(cur[0], cur[1], (truck.pos[0], truck.pos[1], truck.yaw, truck.length, truck.width)) >= PERSON_CAPSULE_R_M - 0.02,
                "retreating walker clipped stopped vehicle at {cur:?}"
            );
            if walker.leg.is_some_and(|l| l.retreating) {
                retreated = true;
            }
            prev_pos = cur;
        }
        assert!(
            retreated,
            "blocked crossing walker should initiate retreat after 5 s (s={:.3}, blocked={:.3}, leg={:?}, pos={:?})",
            walker.s, walker.leg_blocked, walker.leg.map(|l| (l.retreating, l.total)), prev_pos
        );
    }

    #[test]
    fn a_walker_trapped_inside_a_stopped_car_steps_clear_cleanly() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let timing = SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap();
        let mut net = Network::new(timing);
        net.add(NetworkBuild {
            lanes: vec![crate::network::LaneBuild {
                key: "road".into(),
                segment: "street".into(),
                street: "street".into(),
                highway: "residential".into(),
                role: crate::geom::LaneRole::Through,
                painted_through_mapped: false,
                width: 3.6,
                points: vec![[0.0, 0.0], [0.0, 40.0]],
                start_node: [0.0, 0.0],
                end_node: [0.0, 40.0],
                max_speed: 10.0,
                control: crate::network::ControlKind::None,
                outgoing: None,
                legal: None,
                tile: None,
                level: 0,
            }],
            footways: vec![FootwayBuild {
                points: vec![[0.0, 0.0], [0.0, 40.0]],
                highway: "residential".into(),
                segment: "street".into(),
                road_side: 1,
                normal: [1.0, 0.0],
                cross_index: [None; 2],
                original_arc_start: None,
                node_keys: None,
                tile: None,
                ends: std::array::from_fn(|_| FootEndBuild {
                    kerb_trim: 0.0,
                    crossing_arc: 0.0,
                    no_crossing: true,
                    zebra_only: false,
                }),
            }],
            ..Default::default()
        });
        let mut fleet = Fleet::default();
        let mut rng = crate::rng::Mulberry32::new(91);
        assert!(fleet.spawn(&net, &[0], &mut rng, 91));
        fleet.cars[0].kind = 0;
        fleet.cars[0].len = f64::from(PRESENTED_LENGTH[0]);
        fleet.cars[0].wid = f64::from(PRESENTED_WIDTH[0]);
        fleet.place(&net, 0, 0, 20.0, 0.0);
        let car_body = (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid);

        // Case A: Walker trapped inside stopped car's side footprint steps smoothly out.
        let mut walker = Walker::new(1, 0, 22.0, -1, 1.2, 0.55, 1, false, 0.0);
        let start = position_at(&net, &walker, walker.s);
        assert!(geom::obb_clearance(start[0], start[1], car_body) <= 0.0, "test must start inside car OBB");
        let ctx = walk_context(&net, &fleet, None);
        let mut stats = CrowdStats::default();
        let mut prev = start;
        let mut cleared_step = None;
        for step in 1..=180 {
            step_walker(&ctx, &mut walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            let cur = position_at(&net, &walker, walker.s);
            let moved = geom::hypot(cur[0] - prev[0], cur[1] - prev[1]);
            assert!(moved < 0.15, "escape step must stay smooth (jumped {moved:.3} m on step {step})");
            if geom::obb_clearance(cur[0], cur[1], car_body) > 0.0 {
                cleared_step = Some(step);
                break;
            }
            prev = cur;
        }
        assert!(cleared_step.is_some(), "walker trapped inside stopped car must step clear");

        // Case B: Walker pinned at footway end (`s = 40.0`) inside a stopped car walks backward clear.
        fleet.place(&net, 0, 0, 38.5, 0.0);
        let end_body = (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid);
        let mut end_walker = Walker::new(2, 0, 40.0, 1, 1.2, 0.0, 1, false, 0.0);
        let end_start = position_at(&net, &end_walker, end_walker.s);
        assert!(geom::obb_clearance(end_start[0], end_start[1], end_body) <= 0.0, "Case B must start inside car");
        let ctx_b = walk_context(&net, &fleet, None);
        let mut prev_b = end_start;
        let mut cleared_b = None;
        for step in 1..=480 {
            step_walker(&ctx_b, &mut end_walker, FIXED_STEP_S, f64::INFINITY, &mut stats);
            let cur = position_at(&net, &end_walker, end_walker.s);
            let moved = geom::hypot(cur[0] - prev_b[0], cur[1] - prev_b[1]);
            assert!(moved < 0.15, "path-exit escape jumped {moved:.3} m on step {step}");
            if geom::obb_clearance(cur[0], cur[1], end_body) > 0.0 {
                cleared_b = Some(step);
                break;
            }
            prev_b = cur;
        }
        assert!(cleared_b.is_some(), "walker pinned at footway end inside stopped car must clear backward");
    }
}

/// `updateKerbWait`: true while the walker stands at the kerb.
fn update_kerb_wait(ctx: &WalkCtx, w: &mut Walker, dt: f64, stats: &mut CrowdStats) -> bool {
    let Some(mut wait) = w.kerb else { return false };
    wait.elapsed += dt.max(0.0);
    w.activity = Activity::Wait;
    w.facing = Facing::Across;
    let crossing_seconds = wait.length / w.speed.max(0.4);
    let walk = if wait.signal != NONE { signal_may_start(ctx, wait.signal, &wait.link, crossing_seconds) } else { None };
    let clear = walk.unwrap_or_else(|| clear_of_traffic(ctx, &wait.link, crossing_seconds))
        && crossing_route_clear(ctx, &wait);
    if clear {
        if walk.is_some() {
            // The indication a pedestrian head beside this kerb shows right now.
            let j = &ctx.net.junctions[wait.signal as usize];
            let bearing = (wait.link[1][1] - wait.link[0][1]).atan2(wait.link[1][0] - wait.link[0][0]);
            if let Some(axis) = j.crossing_axis(bearing) {
                let length = j.ped_crossing_length(axis, wait.length);
                if crate::signals::ped_indication(j, axis, ctx.time, length, &ctx.net.timing) != 3 {
                    stats.starts_outside_walk += 1;
                }
            }
        }
        w.kerb = None;
        w.activity = Activity::Walk;
        w.facing = Facing::Keep;
        w.lateral_hold = Some(wait.lateral);
        w.lateral = 0.0;
        match &wait.walk {
            Some(pts) => begin_leg(ctx.net, w, pts, wait.next, wait.next_end, LegKind::Cross, wait.arc, wait.dir),
            None => begin_leg(ctx.net, w, &wait.link, wait.next, wait.next_end, LegKind::Cross, wait.arc, wait.dir),
        }
        stats.crossings_started += 1;
        return false;
    }
    if wait.elapsed >= ctx.net.kerb_wait_max_s {
        w.kerb = None;
        w.activity = Activity::Walk;
        w.facing = Facing::Keep;
        stats.kerb_waits_abandoned += 1;
        return false;
    }
    w.kerb = Some(wait);
    true
}

/// If a walker is already trapped inside a stopped vehicle's footprint
/// (`car.speed <= STALL_SPEED_MS`), step smoothly out toward the nearest clear
/// side (lateral first when clearance increases, falling back along the path
/// when lateral room saturates) rather than mutually freezing inside the car.
fn escape_stopped_vehicle(ctx: &WalkCtx, w: &mut Walker, dt: f64, walk_end0: f64, walk_end1: f64) -> bool {
    let net = ctx.net;
    let start = position_at(net, w, w.s);
    let mut trap: Option<(f64, usize, (f64, f64, f64, f64, f64))> = None;
    let mut check_stopped = |i: usize| {
        let car = &ctx.fleet.cars[i];
        let stopped_or_crawling_brake = car.speed <= STALL_SPEED_MS || (car.braking && car.speed <= 1.5);
        if ctx.fleet.level[i] != 0
            || !stopped_or_crawling_brake
            || ctx.traffic_observations.iter().any(|o| o.fleet_id == Some(car.id))
        {
            return;
        }
        let body = (ctx.fleet.x[i], ctx.fleet.z[i], ctx.fleet.yaw[i], car.len, car.wid);
        let reach = car.len.hypot(car.wid) * 0.5 + 0.1;
        if (body.0 - start[0]).powi(2) + (body.1 - start[1]).powi(2) > reach * reach {
            return;
        }
        let clr = geom::obb_signed_clearance(start[0], start[1], body);
        if clr <= 0.05 && trap.is_none_or(|(best, _, _)| clr < best) {
            trap = Some((clr, i, body));
        }
    };
    if let Some((grid, reach)) = ctx.obstacle_grid {
        let r = reach + 0.1;
        grid.query(start[0] - r, start[1] - r, start[0] + r, start[1] + r, |i| check_stopped(i as usize));
    } else {
        (0..ctx.fleet.cars.len()).for_each(check_stopped);
    }
    let Some((_, trap_idx, trap_body)) = trap else {
        return false;
    };

    let min_other_clearance = |p: P2| -> f64 {
        let mut best = f64::INFINITY;
        let mut check_other = |c: TrafficObstacle| {
            if c.level != 0 {
                return;
            }
            let reach = c.length.hypot(c.width) * 0.5 + PERSON_CAPSULE_R_M + 0.5;
            if (c.pos[0] - p[0]).powi(2) + (c.pos[1] - p[1]).powi(2) <= reach * reach {
                let body = (c.pos[0], c.pos[1], c.yaw, c.length, c.width);
                best = best.min(geom::obb_signed_clearance(p[0], p[1], body));
            }
        };
        let mut fleet_car = |i: usize| {
            if i == trap_idx || ctx.fleet.level[i] != 0 {
                return;
            }
            let car = &ctx.fleet.cars[i];
            if !ctx.traffic_observations.iter().any(|o| o.fleet_id == Some(car.id)) {
                check_other(TrafficObstacle {
                    pos: [ctx.fleet.x[i], ctx.fleet.z[i]],
                    yaw: ctx.fleet.yaw[i],
                    length: car.len,
                    width: car.wid,
                    level: 0,
                });
            }
        };
        if let Some((grid, reach)) = ctx.obstacle_grid {
            let r = reach + PERSON_CAPSULE_R_M + 0.5;
            grid.query(p[0] - r, p[1] - r, p[0] + r, p[1] + r, |i| fleet_car(i as usize));
        } else {
            (0..ctx.fleet.cars.len()).for_each(fleet_car);
        }
        ctx.vehicle.into_iter().chain(ctx.traffic_observations.iter().map(|o| o.obstacle)).for_each(check_other);
        best
    };

    let start_other_clr = min_other_clearance(start);
    let score = |p: P2| -> (f64, f64) {
        let clr = geom::obb_signed_clearance(p[0], p[1], trap_body);
        let (dx, dz) = (p[0] - trap_body.0, p[1] - trap_body.1);
        let (s, c) = trap_body.2.sin_cos();
        let df = (dx * s + dz * c).abs() - trap_body.3 * 0.5;
        let dl = (dx * c - dz * s).abs() - trap_body.4 * 0.5;
        (clr, df + dl)
    };
    let start_score = score(start);

    let step_m = w.speed.max(GROUP_STEP_ASIDE_MPS) * dt;
    let diag = step_m * std::f64::consts::FRAC_1_SQRT_2;
    let keep_side = w.leg.filter(|l| l.kind == LegKind::Cross)
        .map_or(0.0, |l| {
            let sign = if l.retreating { -1.0 } else { 1.0 };
            crossing_offset(w.s, l.total) * f64::from(w.dir) * sign
        });
    let lat_lo = -WALKER_LATERAL_LIMIT_M - keep_side - w.passing_offset;
    let lat_hi = WALKER_LATERAL_LIMIT_M - keep_side - w.passing_offset;
    let (lat_min, lat_max) = (lat_lo.min(lat_hi), lat_lo.max(lat_hi));
    let (s_min, s_max) = if walk_end0 <= walk_end1 {
        (walk_end0, walk_end1)
    } else {
        (0.0, w.total(net).max(0.0))
    };

    let prev_s = w.s;
    let prev_lat = w.lateral;
    let mut best_choice: Option<((f64, f64), f64, f64, P2)> = None;

    // 1. Check whether pure lateral stepping within `[lat_min, lat_max]` reaches
    // clearance > 0.05 at the current `s` (monotonic toward nearest clear side).
    let mut best_lat_exit: Option<(f64, f64)> = None;
    for dir in [1.0_f64, -1.0_f64] {
        let mut off = 0.25_f64;
        while off <= WALKER_LATERAL_LIMIT_M * 2.0 + 0.25 {
            let cand_lat = (prev_lat + dir * off).clamp(lat_min, lat_max);
            w.s = prev_s;
            w.lateral = cand_lat;
            let pos = position_at(net, w, prev_s);
            if geom::obb_signed_clearance(pos[0], pos[1], trap_body) > 0.05 {
                let other_clr = min_other_clearance(pos);
                if other_clr >= PERSON_CAPSULE_R_M || other_clr >= start_other_clr - 1e-9 {
                    let dist = (cand_lat - prev_lat).abs();
                    if best_lat_exit.is_none_or(|(d, _)| dist < d) {
                        best_lat_exit = Some((dist, cand_lat));
                    }
                    break;
                }
            }
            if (cand_lat - lat_min).abs() < 1e-6 && dir < 0.0
                || (cand_lat - lat_max).abs() < 1e-6 && dir > 0.0
            {
                break;
            }
            off += 0.25;
        }
    }
    w.s = prev_s;
    w.lateral = prev_lat;
    if let Some((_, target_lat)) = best_lat_exit {
        let cand_lat = prev_lat + (target_lat - prev_lat).clamp(-step_m, step_m);
        w.s = prev_s;
        w.lateral = cand_lat;
        let pos = position_at(net, w, prev_s);
        w.lateral = prev_lat;
        if geom::hypot(pos[0] - start[0], pos[1] - start[1]) > 1e-6 {
            best_choice = Some((score(pos), prev_s, cand_lat, pos));
        }
    }

    // 2. If lateral room alone cannot clear the car at `prev_s`, scan both
    // directions along `s` within `[s_min, s_max]` for the shortest clear exit
    // along the path (monotonic — prevents local-maximum ping-pong at footway ends).
    if best_choice.is_none() {
        let scan_max = trap_body.3 + trap_body.4 + 2.0;
        let scan_step = 0.5_f64;
        let mut best_exit: Option<(f64, i8, f64)> = None;
        for dir in [1i8, -1i8] {
            let mut dist = scan_step;
            while dist <= scan_max {
                let raw_s = prev_s + f64::from(dir) * dist;
                if raw_s < s_min - 1e-6 || raw_s > s_max + 1e-6 {
                    break;
                }
                let cand_s = raw_s.clamp(s_min, s_max);
                for cand_lat in [prev_lat, lat_min, lat_max] {
                    let cand_lat = cand_lat.clamp(lat_min, lat_max);
                    w.s = cand_s;
                    w.lateral = cand_lat;
                    let pos = position_at(net, w, cand_s);
                    if geom::obb_signed_clearance(pos[0], pos[1], trap_body) > 0.05 {
                        let other_clr = min_other_clearance(pos);
                        if other_clr >= PERSON_CAPSULE_R_M || other_clr >= start_other_clr - 1e-9 {
                            if best_exit.is_none_or(|(d, _, _)| dist < d) {
                                best_exit = Some((dist, dir, cand_lat));
                            }
                            break;
                        }
                    }
                }
                if best_exit.is_some_and(|(d, _, _)| d <= dist) {
                    break;
                }
                dist += scan_step;
            }
        }
        w.s = prev_s;
        w.lateral = prev_lat;
        if let Some((_, dir, target_lat)) = best_exit {
            let cand_s = (prev_s + f64::from(dir) * step_m).clamp(s_min, s_max);
            let cand_lat = prev_lat + (target_lat - prev_lat).clamp(-step_m, step_m);
            w.s = cand_s;
            w.lateral = cand_lat;
            let pos = position_at(net, w, cand_s);
            w.s = prev_s;
            w.lateral = prev_lat;
            if geom::hypot(pos[0] - start[0], pos[1] - start[1]) > 1e-6 {
                best_choice = Some((score(pos), cand_s, cand_lat, pos));
            }
        }
    }

    // 3. Fallback when the whole reachable path lies inside the footprint:
    // take any local 8-direction step that increases signed clearance.
    if best_choice.is_none() {
        for (ds, dlat) in [
            (0.0, step_m),
            (0.0, -step_m),
            (step_m, 0.0),
            (-step_m, 0.0),
            (diag, diag),
            (diag, -diag),
            (-diag, diag),
            (-diag, -diag),
        ] {
            let cand_s = (prev_s + ds).clamp(s_min, s_max);
            let cand_lat = (prev_lat + dlat).clamp(lat_min, lat_max);
            w.s = cand_s;
            w.lateral = cand_lat;
            let pos = position_at(net, w, cand_s);
            let moved = geom::hypot(pos[0] - start[0], pos[1] - start[1]);
            if moved <= 1e-6 {
                continue;
            }
            let other_clr = min_other_clearance(pos);
            if other_clr < PERSON_CAPSULE_R_M && other_clr < start_other_clr - 1e-9 {
                continue;
            }
            let sc = score(pos);
            let improves = sc.0 > start_score.0 + 1e-9
                || ((sc.0 - start_score.0).abs() <= 1e-9 && sc.1 > start_score.1 + 1e-9);
            if !improves {
                continue;
            }
            let better = best_choice.is_none_or(|(bsc, ..)| {
                sc.0 > bsc.0 + 1e-9 || ((sc.0 - bsc.0).abs() <= 1e-9 && sc.1 > bsc.1)
            });
            if better {
                best_choice = Some((sc, cand_s, cand_lat, pos));
            }
        }
        w.s = prev_s;
        w.lateral = prev_lat;
    }

    let Some((_, best_s, best_lat, best_pos)) = best_choice else {
        return false;
    };
    let moved = geom::hypot(best_pos[0] - start[0], best_pos[1] - start[1]);
    w.s = best_s;
    w.lateral = best_lat;
    if w.leg.is_none() && (best_s - prev_s).abs() > 1e-6 {
        w.dir = if best_s > prev_s { 1 } else { -1 };
    }
    w.ground_speed = moved / dt;
    w.gait += w.gait_freq * dt * (w.ground_speed / w.speed.max(0.4));
    let target = (best_pos[0] - start[0]).atan2(best_pos[1] - start[1]);
    if w.yaw.is_nan() {
        w.yaw = target;
    } else {
        let turn = PEDESTRIAN_TURN_RATE * dt.max(0.0);
        let diff = normalize_angle(target - w.yaw);
        w.yaw = normalize_angle(w.yaw + js_clamp(diff, -turn, turn));
    }
    true
}

/// `updatePedestrian` for an ambient walker.
fn step_walker(ctx: &WalkCtx, w: &mut Walker, dt: f64, gap: f64, stats: &mut CrowdStats) {
    let net = ctx.net;
    let total = w.total(net);
    let routed = w.leg.is_none();
    let (walk_end0, walk_end1) = if routed {
        (foot_end_arc(net, w.footway, 0), total - foot_end_arc(net, w.footway, 1))
    } else {
        (0.0, total)
    };
    let elevated = net.footways[w.footway as usize].activity.deck_height_m > 1.5;
    if dt > 0.0 && !elevated && escape_stopped_vehicle(ctx, w, dt, walk_end0, walk_end1) {
        return;
    }
    let waiting = update_kerb_wait(ctx, w, dt, stats);
    let on_leg = w.leg.is_some();
    if !waiting && !on_leg && net.walk_map.is_some() && w.visit_place(net, ctx.hour, dt) { return; }
    let scheduled = if waiting || on_leg { false } else { w.advance_activity(net, ctx.hour, dt, ctx.groups, ctx.windows, ctx.loose) };
    if on_leg {
        w.activity = Activity::Walk;
        w.facing = Facing::Keep;
    }
    let moving = on_leg || scheduled;
    let total = w.total(net);
    let routed = w.leg.is_none();
    let (walk_end0, walk_end1) = if routed {
        (foot_end_arc(net, w.footway, 0), total - foot_end_arc(net, w.footway, 1))
    } else {
        (0.0, total)
    };
    // Shorten the stride as the gap closes, and never consume more clear
    // distance than is available (including a far walker's batched steps).
    let stride = (gap / WALKER_SLOW_GAP_M).min(1.0);
    let end_gap = if w.dir > 0 { walk_end1 - w.s } else { w.s - walk_end0 };
    let mut pace = (w.speed * stride).min(gap.min(end_gap.max(0.0)) / dt.max(f64::EPSILON));
    if moving && pace > 0.0 && dt > 0.0 {
        let start = position_at(net, w, w.s);
        let next = w.s + f64::from(w.dir) * pace * dt;
        let end = position_at(net, w, next);
        let mut clear = if elevated { 1.0 } else { vehicle_hit_fraction(ctx, start, end, PERSON_CAPSULE_R_M, true) };
        if routed && clear < 1.0 {
            // A vehicle may occupy the kerb side while leaving room farther
            // from the road. Only step sideways when that line is clear.
            let lateral = w.lateral;
            let raw_outward = -f64::from(w.road_side) * WALKER_LATERAL_LIMIT_M - w.passing_offset;
            let raw_inward = f64::from(w.road_side) * WALKER_LATERAL_LIMIT_M - w.passing_offset;
            let outward = if ctx.squeeze_deadlocks {
                raw_outward.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M)
            } else {
                raw_outward
            };
            let inward = if ctx.squeeze_deadlocks {
                raw_inward.clamp(-WALKER_LATERAL_LIMIT_M, WALKER_LATERAL_LIMIT_M)
            } else {
                raw_inward
            };
            let try_side = |w: &mut Walker, target_lat: f64| -> Option<f64> {
                w.lateral = target_lat;
                let s0 = position_at(net, w, w.s);
                let s1 = position_at(net, w, next);
                w.lateral = lateral;
                if vehicle_hit_fraction(ctx, s0, s1, PERSON_CAPSULE_R_M, false) >= 1.0 {
                    let step = GROUP_STEP_ASIDE_MPS * dt;
                    let shift = (target_lat - lateral).clamp(-step, step);
                    w.lateral += shift;
                    let shifted = position_at(net, w, w.s);
                    let side = vehicle_hit_fraction(ctx, start, shifted, PERSON_CAPSULE_R_M, true);
                    w.lateral = lateral + shift * side.clamp(0.0, 1.0);
                    Some(vehicle_hit_fraction(ctx, position_at(net, w, w.s), position_at(net, w, next), PERSON_CAPSULE_R_M, true))
                } else {
                    None
                }
            };
            if let Some(c) = try_side(w, outward) {
                clear = c;
            } else if ctx.squeeze_deadlocks {
                if let Some(c) = try_side(w, inward) {
                    clear = c;
                }
            }
        } else if !routed && ctx.squeeze_deadlocks && clear < 1.0 {
            // A stopped car nose may protrude into a crosswalk/corner leg while leaving clear room
            // beside its bumper; only apply a sidestep if it materially clears forward progress so
            // micro-creep cannot reset `leg_blocked` and block retreat.
            let lateral = w.lateral;
            let mut best_clear = clear;
            let mut best_lat = lateral;
            for delta in [0.65_f64, -0.65, 1.3, -1.3, 1.9, -1.9] {
                let target_lat = (lateral + delta).clamp(-2.0, 2.0);
                if (target_lat - lateral).abs() < 0.05 {
                    continue;
                }
                w.lateral = target_lat;
                let s0 = position_at(net, w, w.s);
                let s1 = position_at(net, w, next);
                w.lateral = lateral;
                if vehicle_hit_fraction(ctx, s0, s1, PERSON_CAPSULE_R_M, false) >= 1.0 {
                    let step = GROUP_STEP_ASIDE_MPS * 1.5 * dt;
                    let shift = (target_lat - lateral).clamp(-step, step);
                    w.lateral = lateral + shift;
                    let shifted = position_at(net, w, w.s);
                    let side = vehicle_hit_fraction(ctx, start, shifted, PERSON_CAPSULE_R_M, true);
                    let applied = lateral + shift * side.clamp(0.0, 1.0);
                    w.lateral = applied;
                    let c = vehicle_hit_fraction(ctx, position_at(net, w, w.s), position_at(net, w, next), PERSON_CAPSULE_R_M, true);
                    w.lateral = lateral;
                    if c > best_clear {
                        best_clear = c;
                        best_lat = applied;
                    }
                    if best_clear >= 1.0 {
                        break;
                    }
                }
            }
            if best_clear >= 0.5 && best_clear > clear {
                w.lateral = best_lat;
                clear = best_clear;
            }
        }
        pace *= clear.clamp(0.0, 1.0);
        let stalled_on_vehicle = if ctx.squeeze_deadlocks {
            pace < 0.15 * w.speed && clear < 0.5
        } else {
            pace <= 1e-6 && clear <= 1e-6
        };
        if routed && ctx.squeeze_deadlocks && stalled_on_vehicle {
            w.leg_blocked += dt;
            if w.leg_blocked >= 4.0 {
                w.dir = -w.dir;
                w.leg_blocked = 0.0;
                stats.reversals += 1;
            }
        } else if !routed && stalled_on_vehicle {
            w.leg_blocked += dt;
            // A walker frozen mid-leg against a stopped car (which is also
            // yielding to the walker) retreats smoothly back to its origin kerb
            // when the retreat direction is clear, breaking mutual deadlocks
            // without ever clipping a vehicle.
            let retreat_wait = if ctx.squeeze_deadlocks { 4.0 } else { 5.0 };
            if w.leg_blocked >= retreat_wait {
                if let Some(mut leg) = w.leg.filter(|l| !l.retreating || ctx.squeeze_deadlocks) {
                    let n = leg.n as usize;
                    let mut rev_pts = leg.pts;
                    rev_pts[..n].reverse();
                    let mut rev_cum = [0.0; 3];
                    for k in 1..n {
                        rev_cum[k] = rev_cum[k - 1] + geom::hypot(rev_pts[k][0] - rev_pts[k - 1][0], rev_pts[k][1] - rev_pts[k - 1][1]);
                    }
                    let rev_s = (leg.total - w.s).clamp(0.01, (leg.total - 0.01).max(0.01));
                    let rev_next = (rev_s + w.speed * dt).min(leg.total);
                    leg.pts = rev_pts;
                    leg.cum = rev_cum;
                    std::mem::swap(&mut leg.next, &mut leg.origin_fw);
                    std::mem::swap(&mut leg.next_end, &mut leg.origin_end);
                    std::mem::swap(&mut leg.arc, &mut leg.origin_arc);
                    std::mem::swap(&mut leg.dir, &mut leg.origin_dir);
                    leg.retreating = !leg.retreating;
                    // Negate lateral & passing offsets when reversing the polyline
                    // normal so `position_at` stays on the exact same world point
                    // with zero sideways jump into an adjacent stopped vehicle.
                    let mut candidate = w.clone();
                    candidate.leg = Some(leg);
                    candidate.s = rev_s;
                    candidate.dir = 1;
                    candidate.lateral = -w.lateral;
                    candidate.passing_offset = -w.passing_offset;
                    candidate.leg_blocked = 0.0;
                    let p0 = position_at(net, &candidate, rev_s);
                    let p1 = position_at(net, &candidate, rev_next);
                    if vehicle_hit_fraction(ctx, p0, p1, PERSON_CAPSULE_R_M, true) > 0.0 {
                        *w = candidate;
                    } else if ctx.squeeze_deadlocks {
                        // Sandwiched between two stopped vehicles: sidestep perpendicularly
                        // away from the vehicle envelope (`allow_escape = true`) to open an exit.
                        let orig_lat = w.lateral;
                        let step = GROUP_STEP_ASIDE_MPS * 1.5 * dt;
                        for sign in [1.0_f64, -1.0] {
                            let cand_lat = (orig_lat + sign * step).clamp(-2.5, 2.5);
                            w.lateral = cand_lat;
                            let shifted = position_at(net, w, w.s);
                            let side = vehicle_hit_fraction(ctx, start, shifted, PERSON_CAPSULE_R_M, true);
                            if side >= 0.99 {
                                break;
                            }
                            w.lateral = orig_lat;
                        }
                    }
                }
            }
        } else if !ctx.squeeze_deadlocks || pace >= 0.30 * w.speed {
            w.leg_blocked = 0.0;
        }
    } else if !routed {
        w.leg_blocked = 0.0;
    }
    if ctx.squeeze_deadlocks && dt > 0.0 {
        if moving {
            // Subtle per-walker natural cadence breathing (<= 4.5 % below cruise, never exceeding safe `pace`)
            // plus smooth acceleration ramp from standstill (~0.5 s to cruise).
            let breath_phase = (w.key as f64) * 1.618_033_988_75;
            let breath = 1.0 - 0.045 * (0.5 + 0.5 * (w.gait * 0.075 + breath_phase).sin());
            let target_pace = (pace * breath).min(pace);
            let ramped = target_pace.min(w.ground_speed + 2.6 * dt);
            w.ground_speed = ramped;
            w.s += w.dir as f64 * ramped * dt;
            if ramped > 0.0 { w.gait += w.gait_freq * dt * (ramped / w.speed); }
        } else if routed && w.kerb.is_none() && w.ground_speed > 0.02 {
            // Gentle stop deceleration (~0.3 s glide) when entering a sidewalk pause, never stepping past kerb/gap/car.
            let decel = (w.ground_speed - 4.2 * dt).max(0.0);
            let step_dist = (decel * dt).min(end_gap.min(gap).max(0.0));
            let start = position_at(net, w, w.s);
            let next_s = w.s + f64::from(w.dir) * step_dist;
            let end = position_at(net, w, next_s);
            if step_dist > 1e-4 && (elevated || vehicle_hit_fraction(ctx, start, end, PERSON_CAPSULE_R_M, true) >= 0.99) {
                let eff = step_dist / dt;
                w.ground_speed = eff;
                w.s = next_s;
                w.gait += w.gait_freq * dt * (eff / w.speed);
            } else {
                w.ground_speed = 0.0;
            }
        } else {
            w.ground_speed = 0.0;
        }
    } else {
        w.ground_speed = if moving { pace } else { 0.0 };
        if moving {
            w.s += w.dir as f64 * pace * dt;
            if pace > 0.0 { w.gait += w.gait_freq * dt * (pace / w.speed); }
        }
    }
    if moving && routed && w.kerb.is_none() {
        let toward = if w.dir > 0 { 1 } else { 0 };
        let to_end = if w.dir > 0 { total - w.s } else { w.s };
        if to_end <= net.footways[w.footway as usize].ends[toward].crossing_arc {
            consider_crossing(net, w, toward, stats);
        }
    }
    if w.s >= walk_end1 {
        let snap_ok = elevated
            || (walk_end1 - w.s).abs() <= 1e-3
            || vehicle_hit_fraction(ctx, position_at(net, w, w.s), position_at(net, w, walk_end1), PERSON_CAPSULE_R_M, false) >= 1.0;
        if snap_ok {
            w.s = walk_end1;
            match route_at_end(ctx, w, 1, stats) {
                PathEnd::Reverse => w.dir = -1,
                PathEnd::Wait if ctx.squeeze_deadlocks && moving && w.kerb.is_none() => {
                    w.leg_blocked += dt;
                    if w.leg_blocked >= 3.5 {
                        w.dir = -1;
                        w.leg_blocked = 0.0;
                        stats.reversals += 1;
                    }
                }
                _ => {}
            }
        } else {
            w.dir = -1;
        }
    } else if w.s <= walk_end0 {
        let snap_ok = elevated
            || (walk_end0 - w.s).abs() <= 1e-3
            || vehicle_hit_fraction(ctx, position_at(net, w, w.s), position_at(net, w, walk_end0), PERSON_CAPSULE_R_M, false) >= 1.0;
        if snap_ok {
            w.s = walk_end0;
            match route_at_end(ctx, w, 0, stats) {
                PathEnd::Reverse => w.dir = 1,
                PathEnd::Wait if ctx.squeeze_deadlocks && moving && w.kerb.is_none() => {
                    w.leg_blocked += dt;
                    if w.leg_blocked >= 3.5 {
                        w.dir = 1;
                        w.leg_blocked = 0.0;
                        stats.reversals += 1;
                    }
                }
                _ => {}
            }
        } else {
            w.dir = 1;
        }
    }
    // Heading: a body turns at a walking rate.
    let (_, _, dx, dz) = w.at(net, w.s);
    let (fx, fz) = if w.dir > 0 { (dx, dz) } else { (-dx, -dz) };
    let travel_yaw = fx.atan2(fz);
    let fw_act = net.footways[w.footway as usize].activity;
    let target = if moving {
        travel_yaw
    } else if fw_act.view_side != 0 && matches!(w.facing, Facing::Across | Facing::Inward) {
        // Citywide role-aware viewing/boarding orientation: face `view_side * normal`
        // (toward the track on a TransitPlatform, out toward the Bay on a ScenicWaterfront,
        // or into marketplace storefronts/cafés on a CivicMarketplace), with subtle natural
        // per-person body-angle variation (±15°).
        let s = f64::from(fw_act.view_side);
        let base_yaw = (s * dz).atan2(-s * dx);
        let jitter = (walker_draw(w.key, "view-yaw-", w.activity_leg) - 0.5) * 0.52;
        normalize_angle(base_yaw + jitter)
    } else {
        let across = (-dz).atan2(dx);
        match w.facing {
            Facing::Keep => travel_yaw,
            Facing::Across => {
                if w.road_side < 0 { across + std::f64::consts::PI } else { across }
            }
            Facing::Inward => {
                if w.road_side < 0 { across } else { across + std::f64::consts::PI }
            }
            Facing::Partner => {
                travel_yaw + if w.lateral >= 0.0 { -std::f64::consts::FRAC_PI_2 } else { std::f64::consts::FRAC_PI_2 }
            }
        }
    };
    let target = if ctx.loose && !moving && w.facing != Facing::Partner {
        normalize_angle(target + glance(w.key, ctx.time))
    } else {
        target
    };
    if w.yaw.is_nan() {
        w.yaw = target;
    }
    let step = PEDESTRIAN_TURN_RATE * dt.max(0.0);
    let diff = normalize_angle(target - w.yaw);
    w.yaw = normalize_angle(w.yaw + js_clamp(diff, -step, step));
}
