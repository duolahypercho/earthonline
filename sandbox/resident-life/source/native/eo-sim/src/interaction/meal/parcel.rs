//! One exclusive food object travels between two temporary supports.
//! Keep the item's ID across placement, retrieval and table service.
use super::*;
use crate::{interaction::Placement, life::Citizen};

fn support(id: u32, venue: u32, object: u64, point: [f64; 3]) -> Contact {
    let mut surface = Contact::new(
        object + 1,
        venue,
        Use::SetDown,
        point,
        [0., 1., 0.],
        GRIP_RADIUS_M as f32,
        REACH_M as f32,
    );
    surface.owner = Some(id);
    surface.reserved = Some(id);
    surface.occupant = Some(id);
    surface
}

fn owns(item: &Contact, id: u32, venue: u32, use_kind: Use) -> bool {
    item.venue == venue
        && item.action == use_kind
        && item.owner == Some(id)
        && item.reserved == Some(id)
        && !item.suspended
        && item.waiting.is_empty()
}

impl LifeSim {
    /// Advertise the prepared food resting on the board. A reservation alone
    /// does not put it in the hand or consume the corresponding serving.
    pub(crate) fn prepare_kitchen_food(
        &mut self,
        id: u32,
        venue: u32,
        point: [f64; 3],
        shoulder: [f64; 3],
    ) -> Option<u64> {
        let object = FOOD_ID.checked_add(self.tables.sequence)?;
        let next = self.tables.sequence.checked_add(2)?;
        FOOD_ID.checked_add(next)?;
        let book = &mut self.interactions;
        let mut item = Contact::new(
            object,
            venue,
            Use::Carry,
            point,
            [0., 1., 0.],
            GRIP_RADIUS_M as f32,
            REACH_M as f32,
        );
        item.owner = Some(id);
        if id == ID_NONE
            || !item.reachable(shoulder)
            || book.get(object).is_some()
            || book.get(object + 1).is_some()
            || !book.advertise(item)
        {
            return None;
        }
        if book.request(id, object, Use::Carry) != Claim::Ready
            || !book.advertise(support(id, venue, object, point))
        {
            release(self, id, object);
            return None;
        }
        book.supports.insert(object, Placement::resting(object + 1));
        self.tables.sequence = next;
        Some(object)
    }

    pub(crate) fn kitchen_food_contact(
        &self,
        id: u32,
        venue: u32,
        object: u64,
    ) -> Option<([f64; 3], bool)> {
        let book = &self.interactions;
        let item = book.get(object)?;
        if !owns(item, id, venue, Use::Carry) {
            return None;
        }
        if item.occupant == Some(id) && book.on_surface(object).is_none() {
            return Some((item.point, true));
        }
        let surface = book.get(object + 1)?;
        (item.occupant.is_none()
            && book.on_surface(object) == Some(surface.id)
            && owns(surface, id, venue, Use::SetDown)
            && surface.occupant == Some(id)
            && surface.point == item.point)
            .then_some((item.point, false))
    }

    pub(crate) fn take_kitchen_food(
        &mut self,
        id: u32,
        venue: u32,
        object: u64,
        point: [f64; 3],
        shoulder: [f64; 3],
    ) -> bool {
        if self.kitchen_food_contact(id, venue, object) != Some((point, false))
            || !self.interactions.retrieve(id, object, shoulder)
        {
            return false;
        }
        self.interactions.remove_contact(object + 1);
        true
    }

    pub(crate) fn move_kitchen_food(
        &mut self,
        id: u32,
        venue: u32,
        object: u64,
        point: [f64; 3],
    ) -> bool {
        if !point.iter().all(|x| x.is_finite())
            || !self
                .kitchen_food_contact(id, venue, object)
                .is_some_and(|(_, held)| held)
        {
            return false;
        }
        self.interactions.objects.get_mut(&object).unwrap().point = point;
        true
    }

    pub(crate) fn place_kitchen_food(
        &mut self,
        id: u32,
        venue: u32,
        object: u64,
        point: [f64; 3],
        shoulder: [f64; 3],
    ) -> bool {
        if self.kitchen_food_contact(id, venue, object) != Some((point, true))
            || self.interactions.get(object + 1).is_some()
            || !self
                .interactions
                .advertise(support(id, venue, object, point))
        {
            return false;
        }
        if !self.interactions.place(id, object, object + 1, shoulder) {
            self.interactions.remove_contact(object + 1);
            return false;
        }
        true
    }

    pub(crate) fn discard_kitchen_food(&mut self, id: u32, venue: u32, object: u64) {
        let book = &mut self.interactions;
        for (key, action) in [(object, Use::Carry), (object + 1, Use::SetDown)] {
            if book.get(key).is_some_and(|item| {
                item.owner == Some(id) && item.venue == venue && item.action == action
            }) {
                book.remove_contact(key);
            }
        }
        if book.on_surface(object) == Some(object + 1) {
            book.supports.remove(&object);
        }
    }

    pub(crate) fn kitchen_grip(&self, c: &Citizen, venue: u32) -> Option<[f64; 3]> {
        let floor = self.venues.get(venue)?.floor_y;
        Some(crate::interaction::grip(c, floor, false, false))
    }
}
