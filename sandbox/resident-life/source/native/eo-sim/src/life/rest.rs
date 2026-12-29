//! Sleep windows for residents with a household. The timetable still owns
//! trips. Being in this window does not put anyone in bed from a distance.
use super::*;

/// Hours of the day on the resident's own clock.
#[derive(Clone, Copy, Debug)]
pub struct RestHours {
    pub bedtime: f64,
    pub wake: f64,
    pub breakfast: f64,
}

impl RestHours {
    pub fn includes(self, hour: f64) -> bool {
        (hour - self.bedtime).rem_euclid(24.) < (self.wake - self.bedtime).rem_euclid(24.)
    }
}

impl Citizen {
    /// Day workers allow time for breakfast and getting ready before the
    /// first morning trip. A change to that trip shifts the alarm. There is
    /// no shared morning bell. A person with no morning trip can sleep in.
    pub fn rest_hours(&self) -> RestHours {
        let early = self
            .schedule
            .iter()
            .filter(|b| {
                (b.place_id != self.home_place || b.is_cashier_shift || b.is_dog_walk)
                    && (4.0..12.).contains(&b.start_hour)
            })
            .map(|b| b.start_hour)
            .min_by(f64::total_cmp);
        let punctual = f64::from(self.personality.punctuality.clamp(0., 1.));
        let patient = f64::from(self.personality.patience.clamp(0., 1.));
        let social = f64::from(self.personality.sociability.clamp(0., 1.));
        let routine = Key::new().str("alarm").int(self.walker_id.into()).draw();
        let lead = (32. + 30. * punctual + 9. * patient + 11. * routine) / 60.;
        let natural = 7. + routine + 0.50 * social;
        let wake = early.map_or(natural, |t| natural.min(t - lead));
        let breakfast = wake + (5. + 8. * patient + 6. * (1. - punctual)) / 60.;
        let bedtime = (wake - (7.5 + 0.75 * patient - 0.33 * social)).rem_euclid(24.);
        RestHours {
            bedtime,
            wake,
            breakfast,
        }
    }
}

impl LifeSim {
    /// Night-time recovery requires a resident actually home at rest.
    pub fn household_asleep(&self, c: &Citizen, hour: f64) -> bool {
        if !matches!(
            c.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::HomeRest,
                ..
            } | CitizenLeg::InsidePortal {
                macro_dest: None,
                ..
            }
        ) || !c.rest_hours().includes(hour)
            || self.household(c.id).is_none()
            || self.kitchen_action(c.id).is_some()
            || c.held_prop != HeldPropKind::None
        {
            return false;
        }
        match &c.leg {
            CitizenLeg::InsidePortal { place_id, .. } => *place_id == c.home_place,
            CitizenLeg::InVenue {
                venue_id,
                place_id,
                slot_id: Some(s),
                nav_idx,
                nav_path,
                ..
            } => {
                *place_id == c.home_place
                    && *nav_idx >= nav_path.len()
                    && self
                        .venues
                        .get(*venue_id)
                        .and_then(|v| v.slots.get(*s as usize))
                        .is_some_and(|slot| {
                            slot.kind == SmartSlotKind::HomeBed && slot.occupant == c.id
                        })
                    && c.speed.abs() < 0.02
            }
            _ => false,
        }
    }
}

use crate::interaction::BedTarget;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct Bed {
    foot: [f64; 3],
    yaw: f64,
    width_m: f32,
    length_m: f32,
}
#[derive(Default)]
pub(super) struct Beds {
    pub(super) local_hour: f64,
    rooms: BTreeMap<(VenueId, SlotId), Bed>,
    pending: BTreeMap<CitizenId, BedResume>,
}

const TRANSFER_S: f64 = 6.;

/// Only an actual, occupied bed can contribute a sleep pose. Venue indices
/// are transient, so rebind through the saved resident's verified home.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life) struct BedResume {
    resident: CitizenId,
    walker: u32,
    home: PlaceId,
    slot: SlotId,
    #[serde(deserialize_with = "crate::life::saved_number::point3")]
    foot: [f64; 3],
    yaw: f64,
    width_m: f32,
    length_m: f32,
    hour: f64,
    progress: f32,
}

impl BedResume {
    pub(in crate::life) fn mark(self) -> (PlaceId, SlotId) {
        (self.home, self.slot)
    }

    fn fixture(self, life: &LifeSim, c: &Citizen) -> Option<(VenueId, u32)> {
        let home = life.places.get(c.home_place)?;
        let venue = life.venues.by_building(&home.building_id)?;
        let v = life.venues.get(venue)?;
        let slot = v.slots.get(self.slot as usize)?;
        let bed = life.beds.rooms.get(&(venue, self.slot))?;
        if self.resident != c.id
            || self.walker != c.walker_id
            || self.home != c.home_place
            || home.kind != PlaceKind::Home
            || v.kind != VenueKind::House
            || slot.kind != SmartSlotKind::HomeBed
            || slot.id != self.slot
            || bed.width_m != self.width_m
            || bed.length_m != self.length_m
            || (bed.yaw - self.yaw).abs() > 1e-7
            || (slot.heading - bed.yaw).abs() > 1e-7
            || !self.yaw.is_finite()
            || !self
                .foot
                .iter()
                .zip(bed.foot)
                .all(|(x, y)| (x - y).abs() <= 1e-7)
        {
            return None;
        }
        Some((venue, slot.occupant))
    }

    fn adjacent(self, life: &LifeSim, c: &Citizen, time: f64) -> bool {
        let hour = life.resident_hour(time / 3600., time).rem_euclid(24.);
        c.rest_hours().includes(hour) && (hour - self.hour).rem_euclid(24.) * 3600. <= 1.
    }
}

impl LifeSim {
    pub(in crate::life) fn saved_bed(&self, c: &Citizen) -> Option<BedResume> {
        // An immediate save before the first tick must round-trip pending
        // sleep without pretending that the fresh room is already occupied.
        if let Some(saved) = self.beds.pending.get(&c.id).copied()
            && !self.residents_have_ticked()
            && saved
                .fixture(self, c)
                .is_some_and(|(_, owner)| owner == ID_NONE)
        {
            return Some(saved);
        }
        let target = self.resident_bed(c, [0.; 2])?;
        let CitizenLeg::InVenue {
            venue_id,
            slot_id: Some(slot),
            ..
        } = c.leg
        else {
            return None;
        };
        let bed = self.beds.rooms.get(&(venue_id, slot))?;
        let saved = BedResume {
            resident: c.id,
            walker: c.walker_id,
            home: c.home_place,
            slot,
            foot: bed.foot,
            yaw: bed.yaw,
            width_m: bed.width_m,
            length_m: bed.length_m,
            hour: self.beds.local_hour,
            progress: target.progress,
        };
        (target.progress > 0. && saved.fixture(self, c) == Some((venue_id, c.id))).then_some(saved)
    }

    pub(in crate::life) fn validate_bed(
        &self,
        c: &Citizen,
        saved: BedResume,
        now: f64,
    ) -> anyhow::Result<bool> {
        use anyhow::ensure;
        let rest = c.rest_hours();
        ensure!(
            (0. ..24.).contains(&saved.hour)
                && rest.includes(saved.hour)
                && (0. ..=1.).contains(&saved.progress)
                && saved.progress > 0.
                && f64::from(saved.progress) * TRANSFER_S
                    <= (saved.hour - rest.bedtime).rem_euclid(24.) * 3600. + 1e-6
                && f64::from(saved.progress) * TRANSFER_S
                    <= (rest.wake - saved.hour).rem_euclid(24.) * 3600. + 1e-6,
            "invalid sleep checkpoint"
        );
        ensure!(
            saved
                .fixture(self, c)
                .is_some_and(|(_, owner)| owner == ID_NONE),
            "sleep checkpoint bed changed or occupied"
        );
        ensure!(
            self.beds
                .pending
                .get(&c.id)
                .is_none_or(|prior| *prior == saved),
            "different pending sleep checkpoint"
        );
        Ok(saved.adjacent(self, c, now))
    }

    pub(in crate::life) fn stage_bed(&mut self, saved: BedResume) {
        self.beds.pending.insert(saved.resident, saved);
    }

    /// Called only after ordinary settlement has claimed and positioned the
    /// resident at their own mark. Restore transfer time, never a root pose.
    pub(super) fn resume_household_bed(&mut self, id: CitizenId) {
        let Some(saved) = self.beds.pending.remove(&id) else {
            return;
        };
        let Some(index) = self.citizens.iter().position(|c| c.id == id) else {
            return;
        };
        let c = &self.citizens[index];
        let Some((venue, owner)) = saved.fixture(self, c) else {
            return;
        };
        let time = self.resident_clock();
        let hour = self.resident_hour(time / 3600., time).rem_euclid(24.);
        if owner != id
            || !saved.adjacent(self, c, time)
            || !self.household_asleep(c, hour)
            || self.resident_interrupted(id)
            || !matches!(c.leg, CitizenLeg::InVenue { venue_id, slot_id: Some(slot), .. }
                if venue_id == venue && slot == saved.slot)
        {
            return;
        }
        if let CitizenLeg::InVenue { dwell_s, .. } = &mut self.citizens[index].leg {
            *dwell_s = f64::from(saved.progress) * TRANSFER_S;
        }
    }
}

impl LifeSim {
    /// Register an unobstructed bed at an existing rest mark. The foot
    /// must be behind the outward-facing standing position.
    pub fn register_resident_bed(
        &mut self,
        venue: VenueId,
        slot: SlotId,
        foot: [f64; 3],
        width_m: f32,
        length_m: f32,
    ) -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        let v = self.venues.get(venue).context("unknown bedroom")?;
        let s = v.slots.get(slot as usize).context("missing bed")?;
        let yaw = s.heading;
        let (sn, cs) = yaw.sin_cos();
        let dx = s.pos[0] - foot[0];
        let dz = s.pos[2] - foot[2];
        ensure!(
            v.kind == VenueKind::House
                && s.kind == SmartSlotKind::HomeBed
                && slot == s.id
                && foot.into_iter().all(f64::is_finite)
                && (0.90..=2.40).contains(&width_m)
                && (1.90..=2.40).contains(&length_m)
                && (0.38..=0.65).contains(&(foot[1] - v.floor_y))
                && (0.23..=0.46).contains(&(sn * dx + cs * dz))
                && (cs * dx - sn * dz).abs() < 0.04
                && !self.beds.rooms.contains_key(&(venue, slot)),
            "bed does not meet the rest mark"
        );
        self.beds.rooms.insert(
            (venue, slot),
            Bed {
                foot,
                yaw,
                width_m,
                length_m,
            },
        );
        Ok(())
    }

    /// A bed never teleports a resident or moves a controller root. Emit
    /// only from an occupied rest mark, using the resident's actual dwell.
    pub fn resident_bed(&self, c: &Citizen, origin: [f64; 2]) -> Option<BedTarget> {
        let CitizenLeg::InVenue {
            venue_id,
            slot_id: Some(s),
            dwell_s,
            ..
        } = c.leg
        else {
            return None;
        };
        let bed = self.beds.rooms.get(&(venue_id, s))?;
        let h = self.beds.local_hour;
        if !self.household_asleep(c, h)
            || self.resident_interrupted(c.id)
            || (c.yaw - bed.yaw).cos() < 0.996
            || !dwell_s.is_finite()
            || origin.iter().any(|v| !v.is_finite())
        {
            return None;
        }
        let slot = self.venues.get(venue_id)?.slots.get(s as usize)?;
        if (c.pos[0] - slot.pos[0]).hypot(c.pos[1] - slot.pos[2]) > 0.10 {
            return None;
        }
        let rest = c.rest_hours();
        let since = (h - rest.bedtime).rem_euclid(24.) * 3600.;
        let until = (rest.wake - h).rem_euclid(24.) * 3600.;
        let next = c
            .schedule
            .iter()
            .filter(|b| b.place_id != c.home_place || b.is_cashier_shift || b.is_dog_walk)
            .map(|b| (b.start_hour - h).rem_euclid(24.) * 3600.)
            .fold(until, f64::min);
        let seconds = since.min(dwell_s).min(next);
        Some(BedTarget {
            point: [
                (bed.foot[0] - origin[0]) as f32,
                bed.foot[1] as f32,
                (bed.foot[2] - origin[1]) as f32,
            ],
            yaw: bed.yaw as f32,
            width_m: bed.width_m,
            length_m: bed.length_m,
            progress: (seconds / TRANSFER_S).clamp(0., 1.) as f32,
            breath_s: (self.last_time + f64::from(c.id % 67) * 0.61).rem_euclid(360.) as f32,
        })
    }
}
