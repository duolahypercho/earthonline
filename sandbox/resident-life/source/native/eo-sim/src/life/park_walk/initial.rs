//! One-time setup survey for a private district before the first clock tick.
//! This does not advance a citizen, reserve a destination, or create a trip.
use super::*;

const SEARCH_RADIUS: f64 = 35.;
const MAX_ALTERNATIVES: usize = 12;
const BODY_GRID: f64 = 0.20;

#[derive(serde::Serialize)]
pub struct InitialSurvey {
    pub citizen: CitizenId,
    pub vehicle: u32,
    pub home: PlaceId,
    pub original: Candidate,
    pub alternatives: Vec<Candidate>,
    /// A verified slot, even in survey-only mode.
    pub verified: Option<StallId>,
    pub assigned: StallId,
    pub outcome: &'static str,
}

#[derive(serde::Serialize)]
pub struct Candidate {
    pub stall: StallId,
    pub pos: P2,
    pub stand: P2,
    pub lane: LaneId,
    pub body: Option<BodyFault>,
    pub walk: &'static str,
    pub turn: Option<P2>,
    pub landing: Option<P2>,
    pub samples: usize,
    pub frontage: Option<Survey>,
}

#[derive(serde::Serialize)]
pub struct BodyFault {
    pub(super) reason: &'static str,
    pub at: P2,
}

impl Ground<'_> {
    /// Check the parked rectangle, including the interior, against the
    /// actual building mask and road layer. This is a bounded sampled
    /// coverage test, not a continuous proof of the underlying mesh.
    pub(super) fn body_fault(&self, stall: &ParkingStall, road: &Surface) -> Option<BodyFault> {
        let b = self.bay;
        let fault = |reason, at| Some(BodyFault { reason, at });
        if !b.pos.into_iter().all(f64::is_finite) || !b.heading.is_finite()
            || !(0.1..=8.).contains(&b.len) || !(0.1..=3.).contains(&b.wid)
            || stall.length < b.len || stall.width < b.wid
        {
            return fault("vehicle_does_not_fit", b.pos);
        }
        if !self.net.lanes.get(stall.lane as usize).is_some_and(|l| {
            l.alive && l.level == 0 && (0. ..=l.length).contains(&stall.lane_arc)
        }) {
            return fault("missing_lane", b.pos);
        }
        let car = (b.pos[0], b.pos[1], b.heading, b.len, b.wid);
        // The first obstacle is the candidate itself.
        for other in self.cars.iter().skip(1) {
            let pose = (other.pos[0], other.pos[1], other.yaw, other.length, other.width);
            if geom::obb_penetration(car, pose) > 0. {
                return fault("vehicle_overlap", other.pos);
            }
        }
        let Some(blocked) = self.map.blocked.as_ref() else {
            return fault("missing_map", b.pos);
        };
        let rows = (b.wid / BODY_GRID).ceil() as usize;
        let cols = (b.len / BODY_GRID).ceil() as usize;
        let mut missing_road = None;
        for i in 0..=rows {
            let lateral = b.wid * (i as f64 / rows as f64 - 0.5);
            let a = b.at(-b.len * 0.5, lateral);
            let z = b.at(b.len * 0.5, lateral);
            if !self.map.clear(a, z) || self.net.occluded_2d(a, z) {
                return fault("vehicle_wall", a);
            }
            for j in 0..=cols {
                let p = b.at(b.len * (j as f64 / cols as f64 - 0.5), lateral);
                if blocked(p) {
                    return fault("vehicle_building", p);
                }
                if missing_road.is_none() && !road(p).is_some_and(f64::is_finite) {
                    missing_road = Some(p);
                }
            }
        }
        missing_road.and_then(|p| fault("vehicle_off_road", p))
    }
}

impl LifeSim {
    fn initial_candidate(
        &self, net: &Network, idx: usize, stall: &ParkingStall, road: &Surface,
    ) -> Candidate {
        let c = &self.citizens[idx];
        let car = c.owned_car.as_ref().unwrap();
        let bay = Bay::new(stall, car);
        // The incumbent is provisional at this point. The proposed pose
        // replaces that same car, while every other car stays in the audit.
        let replaced = car.current_stall;
        let body = self.parking_ground_except(net, bay, replaced)
            .map_or(Some(BodyFault { reason: "missing_map", at: bay.pos }), |g| g.body_fault(stall, road));
        let mut result = Candidate {
            stall: stall.id, pos: bay.pos, stand: bay.stand, lane: stall.lane,
            body, walk: "unverified", turn: None, landing: None, samples: 0,
            frontage: self.park_survey(net, c.home_place, bay.stand),
        };
        let purpose = WalkPurpose::ToCar { stall_id: stall.id, dest_place: c.home_place };
        match self.parking_plan_except(net, idx, c.home_place, stall.id, purpose, replaced) {
            Ok(plan) => {
                result.walk = "verified";
                result.turn = plan.turn;
                result.landing = Some(plan.landing);
                result.samples = plan.samples;
            }
            Err(reason) => result.walk = reason,
        }
        result
    }

    /// Run after population, before any step or presentation. In audit
    /// mode the same search leaves the stalls and vehicle records untouched.
    pub fn survey_initial_parking(
        &mut self, net: &Network, road: Surface, allocate: bool,
    ) -> Result<Vec<InitialSurvey>, &'static str> {
        if !self.park_walk.enabled || self.park_walk.surface.is_none()
            || self.park_walk.vehicle_surface.is_some() || self.last_time != 0.
            || self.stats.trips_started != 0 || self.stats.drive_legs_started != 0
            || !self.park_walk.reports.is_empty()
        {
            return Err("initial parking requires a fresh surveyed population");
        }
        // Validate the entire set before claiming anything.
        for c in &self.citizens {
            let Some(car) = &c.owned_car else { continue };
            let stall = car.current_stall.and_then(|id| self.stalls.get(id))
                .ok_or("missing initial stall")?;
            if !car.parked || car.speed != 0. || car.travelled != 0.
                || car.home_stall != Some(stall.id) || car.pos != stall.pos || car.heading != stall.heading
                || stall.status != (StallStatus::Occupied { citizen_id: c.id, vehicle_id: car.vehicle_id })
                || self.places.get(c.home_place).is_none()
                || !matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
                    if place_id == c.home_place)
            {
                return Err("initial parking requires parked home owners");
            }
        }
        let mut receipts = Vec::new();
        for idx in 0..self.citizens.len() {
            let c = &self.citizens[idx];
            let Some(car) = &c.owned_car else { continue };
            let home = self.places.get(c.home_place).unwrap().door.pos;
            let original = self.initial_candidate(net, idx, self.stalls.get(car.current_stall.unwrap()).unwrap(), &road);
            let mut receipt = InitialSurvey {
                citizen: c.id, vehicle: car.vehicle_id, home: c.home_place,
                assigned: original.stall, verified: None, outcome: "deferred",
                original, alternatives: Vec::new(),
            };
            if receipt.original.walk == "verified" && receipt.original.body.is_none() {
                receipt.verified = Some(receipt.original.stall);
            } else if !matches!(receipt.original.walk, "unsupported_threshold" | "unsupported_origin" | "missing_map") {
                for _ in 0..MAX_ALTERNATIVES {
                    let Some(id) = self.stalls.find_nearest_free_where(home, SEARCH_RADIUS, car.len, |s| {
                        !receipt.alternatives.iter().any(|a| a.stall == s.id)
                    }) else { break };
                    let candidate = self.initial_candidate(net, idx, self.stalls.get(id).unwrap(), &road);
                    if candidate.walk == "verified" && candidate.body.is_none() {
                        receipt.verified = Some(id);
                    }
                    receipt.alternatives.push(candidate);
                    if receipt.verified.is_some() { break; }
                }
            }
            if let Some(id) = receipt.verified {
                if id == receipt.assigned {
                    receipt.outcome = "retained";
                } else if !allocate {
                    receipt.outcome = "survey_only";
                } else {
                    let stall = self.stalls.get(id).unwrap().clone();
                    // Claim first. A failed claim keeps the original owner
                    // and pose, with no transient orphaned vehicle.
                    if self.stalls.occupy(id, receipt.citizen, receipt.vehicle) {
                        if self.stalls.release(receipt.assigned, receipt.citizen) {
                            let car = self.citizens[idx].owned_car.as_mut().unwrap();
                            car.pos = stall.pos;
                            car.heading = stall.heading;
                            car.lane = stall.lane;
                            car.arc = stall.lane_arc;
                            car.home_stall = Some(id);
                            car.current_stall = Some(id);
                            receipt.assigned = id;
                            receipt.outcome = "allocated";
                        } else {
                            self.stalls.release(id, receipt.citizen);
                            receipt.outcome = "release_failed";
                        }
                    } else {
                        receipt.outcome = "claim_failed";
                    }
                }
            }
            receipts.push(receipt);
        }
        if allocate {
            self.park_walk.vehicle_surface = Some(road);
        }
        Ok(receipts)
    }
}
