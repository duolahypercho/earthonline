//! A registered handset keeps the same owner and object ID while hidden.
//! The driven hand pose and rendered phone are separate from intent.
use super::*;
use crate::life::{AgeGroup, LeisureAction};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, Debug)]
pub(super) struct Handset {
    walker: u32,
    home: u32,
    active: Option<UseTime>,
}
#[derive(Clone, Copy, Debug)]
struct UseTime {
    venue: u32,
    started: f64,
    returning: Option<f64>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PersonalPhone {
    pub object: u64,
    pub state: &'static str,
    pub elapsed: f64,
}

impl LifeSim {
    /// Use only for an equipped personal item. No public prop is taken.
    pub fn register_personal_phone(&mut self, id: u32) -> Result<u64> {
        ensure!(
            self.daily_resident(id),
            "phone owner is not in the daily cohort"
        );
        self.bind_handset(id)
    }
    pub(crate) fn check_handset_cohort(&self, ids: &[u32]) -> Result<()> {
        ensure!(
            ids.len() <= 16 && self.interactions.handsets.keys().all(|id| ids.contains(id)),
            "phone inventory not bound to the same residents"
        );
        Ok(())
    }
    pub(crate) fn check_handset_owner(&self, id: u32, object: u64) -> Result<()> {
        ensure!(
            object == belonging(id, Use::Read),
            "item belongs to someone else"
        );
        let c = self
            .citizens
            .iter()
            .find(|c| c.id == id)
            .context("unknown phone owner")?;
        ensure!(
            c.profile.age_group == AgeGroup::Adult
                && c.walker_id != ID_NONE
                && self.citizens.iter().filter(|c| c.id == id).count() == 1,
            "ineligible phone owner"
        );
        if let Some(record) = self.interactions.handsets.get(&id) {
            ensure!(
                record.walker == c.walker_id && record.home == c.home_place,
                "phone owner changed"
            );
            return Ok(());
        }
        ensure!(
            self.interactions.handsets.len() < 16
                && self
                    .interactions
                    .get(object)
                    .is_none_or(|o| o.action == Use::Read && o.owner == Some(id)),
            "no free personal phone"
        );
        Ok(())
    }
    pub(crate) fn bind_handset(&mut self, id: u32) -> Result<u64> {
        let object = belonging(id, Use::Read);
        self.check_handset_owner(id, object)?;
        let c = self.citizens.iter().find(|c| c.id == id).unwrap();
        if self.interactions.handsets.contains_key(&id) {
            return Ok(object);
        }
        self.interactions.handsets.insert(
            id,
            Handset {
                walker: c.walker_id,
                home: c.home_place,
                active: None,
            },
        );
        Ok(object)
    }
    pub fn personal_phone(&self, id: u32) -> Option<u64> {
        let p = self.interactions.handsets.get(&id)?;
        self.citizens
            .iter()
            .find(|c| c.id == id && c.walker_id == p.walker && c.home_place == p.home)?;
        Some(belonging(id, Use::Read))
    }
    pub fn personal_phone_action(&self, id: u32) -> Option<PersonalPhone> {
        let u = self.interactions.handsets.get(&id)?.active?;
        let object = self.personal_phone(id)?;
        let elapsed = (self.last_time - u.returning.unwrap_or(u.started)).max(0.);
        Some(PersonalPhone {
            object,
            elapsed,
            state: if u.returning.is_some() {
                "stow"
            } else if elapsed < 0.72 {
                "draw"
            } else {
                "read"
            },
        })
    }
    pub(crate) fn advance_personal_phones(&mut self, time: f64) {
        if self.interactions.handsets.is_empty() {
            return;
        }
        // Avoid a per-frame allocation and release the map borrow before
        // revoking a planner action. Only enrolled people are eligible.
        let mut owners = [ID_NONE; 16];
        let n = self.interactions.handsets.len();
        for (slot, &cid) in owners.iter_mut().zip(self.interactions.handsets.keys()) {
            *slot = cid
        }
        for &id in &owners[..n] {
            let record = self.interactions.handsets[&id];
            let active = record.active;
            let Some(i) = self.citizens.iter().position(|c| {
                c.id == id && c.walker_id == record.walker && c.home_place == record.home
            }) else {
                continue;
            };
            let object = belonging(id, Use::Read);
            if let Some(used) = active {
                if let Some(start) = used.returning {
                    if time < start || time - start >= 1.5 {
                        self.interactions.handsets.get_mut(&id).unwrap().active = None;
                    }
                    continue;
                }
                let c = &self.citizens[i];
                if c.held_prop == HeldPropKind::Phone
                    && c.materialized
                    && matches!(c.leg,CitizenLeg::InVenue{venue_id,stage:VenueStage::HomeRest,..} if venue_id==used.venue)
                    && self.home_leisure(id).is_some_and(|u| {
                        u.action == LeisureAction::Phone && u.phone_object == Some(object)
                    })
                    && !self.resident_interrupted(id)
                    && self.interactions.get(object).is_some_and(|o| {
                        o.action == Use::Read
                            && o.occupant == Some(id)
                            && o.owner == Some(id)
                            && !o.suspended
                    })
                {
                    continue;
                }
                if c.held_prop == HeldPropKind::Phone && !self.cafe_active(id) {
                    self.citizens[i].held_prop = HeldPropKind::None;
                }
                if self.interactions.get(object).is_some_and(|o| {
                    o.action == Use::Read && o.venue == used.venue && o.owner == Some(id)
                }) {
                    self.interactions.release(id, object);
                    self.interactions.remove_contact(object);
                }
                self.interactions.handsets.get_mut(&id).unwrap().active = Some(UseTime {
                    returning: Some(time),
                    ..used
                });
                self.abort_home_leisure(id);
                continue;
            }
            let Some(intent) = self.take_home_leisure(id) else {
                continue;
            };
            if intent.action == LeisureAction::Rest {
                continue;
            }
            if intent.phone_object != Some(object) || !self.draw_phone(i, object, time) {
                self.abort_home_leisure(id);
            }
        }
    }
    fn draw_phone(&mut self, index: usize, object: u64, time: f64) -> bool {
        let c = &self.citizens[index];
        let id = c.id;
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            stage: VenueStage::HomeRest,
            slot_id: Some(slot),
            ..
        } = c.leg
        else {
            return false;
        };
        if c.held_prop != HeldPropKind::None
            || !c.materialized
            || c.home_place != place_id
            || self.personal_phone(id) != Some(object)
            || self.interactions.get(object).is_some()
            || self.resident_interrupted(id)
            || self.cafe_active(id)
            || self.resident_bed(c, [0., 0.]).is_some()
            || self.kitchen_action(id).is_some()
            || !self
                .interactions
                .get(fixture(venue_id, slot))
                .is_some_and(|o| o.action == Use::Rest && o.occupant == Some(id) && !o.suspended)
        {
            return false;
        }
        let Some(v) = self.venues.get(venue_id) else {
            return false;
        };
        let hand = grip(c, v.floor_y, false, true);
        let shoulder = standing_right_shoulder(c.pos, c.yaw, v.floor_y);
        let mut item = Contact::new(object, venue_id, Use::Read, hand, [0., 1., 0.], 0.018, 0.8);
        item.owner = Some(id);
        self.interactions.advertise(item);
        if self.interactions.request(id, object, Use::Read) != Claim::Ready
            || self.interactions.engage(id, object, shoulder) != Claim::Ready
        {
            self.interactions.remove_contact(object);
            return false;
        }
        self.citizens[index].held_prop = HeldPropKind::Phone;
        self.interactions.handsets.get_mut(&id).unwrap().active = Some(UseTime {
            venue: venue_id,
            started: time,
            returning: None,
        });
        true
    }
    pub(super) fn phone_pose(
        &self,
        c: &Citizen,
        origin: [f64; 2],
        pose: &mut Option<InteractionPose>,
    ) {
        if c.held_prop != HeldPropKind::Phone {
            return;
        }
        let Some(u) = self.interactions.handsets.get(&c.id).and_then(|p| p.active) else {
            return;
        };
        if u.returning.is_some()
            || !matches!(c.leg,CitizenLeg::InVenue{venue_id,stage:VenueStage::HomeRest,..} if venue_id==u.venue)
        {
            return;
        }
        let object = belonging(c.id, Use::Read);
        let Some(phone) = self.interactions.get(object).filter(|o| {
            o.venue == u.venue
                && o.action == Use::Read
                && o.owner == Some(c.id)
                && o.occupant == Some(c.id)
                && !o.suspended
        }) else {
            return;
        };
        let p = pose.get_or_insert_default();
        if p.hand.is_some() || p.carry.is_some() || p.cart.is_some() || p.bed.is_some() {
            return;
        }
        let point = [
            (phone.point[0] - origin[0]) as f32,
            phone.point[1] as f32,
            (phone.point[2] - origin[1]) as f32,
        ];
        p.hand = Some(HandTarget {
            point,
            normal: [0., 1., 0.],
            up: [0., 1., 0.],
            left: false,
            radius_m: 0.018,
            action: HandAction::Carry,
            weight: 1.,
            object_id: object,
        });
        p.hand_mass_kg[1] = 0.18;
        p.look_at = Some(point);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_belonging_needs_its_own_enrolled_owner_and_is_not_a_cup() {
        let (_, mut s, _, _) = crate::cafe::tests::town_seed(9., 5);
        let id = s.citizens[0].id;
        s.enable_behavior = true;
        assert!(s.register_personal_phone(id).is_err());
        s.set_daily_residents(&[id]).unwrap();
        let phone = s.register_personal_phone(id).unwrap();
        assert_eq!(phone, belonging(id, Use::Read));
        assert_ne!(phone, belonging(id, Use::Carry));
        assert_eq!(s.register_personal_phone(id).unwrap(), phone);
        assert!(s.personal_phone_action(id).is_none() && s.interactions.get(phone).is_none());
        s.citizens[0].walker_id ^= 64;
        assert!(s.personal_phone(id).is_none());
        assert!(s.register_personal_phone(id).is_err());
    }
}
