//! CPU views of the shop-light buffer, indexed by the same slots used for
//! interactive writes. Coincident lamps must remain independently switchable.
use super::InteriorShadowLights;
use crate::probe_grid::LampPoint;
use crate::shop_lights::{GpuShopLight, INTERIOR_SHADOW_FLAG, gathers_interior};
use std::{collections::BTreeSet, sync::Arc};

type RoomLamp = ([f32; 3], [f32; 3], f32);

/// Keep a compact, contiguous input for the existing consumers. A change
/// in brightness usually overwrites one row without moving any neighbours.
#[derive(Default)]
struct Slots<T> {
    slots: Vec<u32>,
    values: Vec<T>,
}

impl<T> Slots<T> {
    fn set(&mut self, slot: u32, value: Option<T>, same: impl FnOnce(&T, &T) -> bool) -> bool {
        match (self.slots.binary_search(&slot), value) {
            (Ok(i), None) => {
                self.slots.remove(i);
                self.values.remove(i);
            }
            (Ok(i), Some(v)) => {
                let changed = !same(&self.values[i], &v);
                self.values[i] = v;
                return changed;
            }
            (Err(i), Some(v)) => {
                self.slots.insert(i, slot);
                self.values.insert(i, v);
            }
            _ => return false,
        }
        true
    }
}

#[derive(Default)]
pub(super) struct RoomLights {
    pub(super) points: Arc<Vec<LampPoint>>,
    // The interactive patch is replayed in fixture order after a streamed
    // rebuild, sometimes at a different buffer offset. Only compare power
    // to the last visible patch in that case, never to a transient base.
    replay: bool,
    fixtures: Vec<([f32; 3], u32, bool)>,
    pub(super) switch_revision: u64,
    white: Slots<RoomLamp>,
    mapped: Slots<GpuShopLight>,
    garages: BTreeSet<u32>,
    pub(super) shadows: Option<InteriorShadowLights>,
    pub(super) practicals: Vec<crate::lamp_maps_rest::Practical>,
}

impl RoomLights {
    pub(super) fn new(shadows: Option<InteriorShadowLights>) -> Self {
        Self {
            shadows,
            ..Self::default()
        }
    }

    pub(super) fn has_interior(&self) -> bool {
        !self.white.values.is_empty()
    }

    pub(super) fn has_garage(&self) -> bool {
        !self.garages.is_empty()
    }

    pub(super) fn colour(
        &self,
        lights_on: bool,
        eye: [f32; 3],
        inside: impl Fn([f32; 3]) -> bool,
    ) -> Option<[f32; 3]> {
        if !lights_on {
            return None;
        }
        crate::indoor_white::lamps_colour(&self.white.values, eye, inside)
    }

    fn note_switch(&mut self) {
        self.switch_revision = self.switch_revision.wrapping_add(1);
    }

    pub(super) fn replace(&mut self, lights: &[GpuShopLight], source: bool, plan_lamps_changed: bool) {
        if plan_lamps_changed {
            self.note_switch();
        }
        self.replay = true;
        self.points = Arc::new(lights.iter().map(LampPoint::of).collect());
        self.white = Slots::default();
        self.mapped = Slots::default();
        self.garages.clear();
        self.update(0, lights, source, true);
    }

    /// A deliberate switch-off can drain the frame list. Do not confuse
    /// it with a transient empty gather, which still merits a one-frame hold.
    pub(super) fn patch(&mut self, first: u32, lights: &[GpuShopLight], source: bool) -> bool {
        let mut retired = false;
        let mut switched = false;
        for (slot, light) in lights.iter().enumerate() {
            let i = first as usize + slot;
            let new = LampPoint::of(light);
            let old = self.points[i];
            let powered = new.output > 0. && new.range > 0.;
            let was = match self.fixtures.get(slot) {
                Some(&(pos, kind, on)) if self.replay && pos == light.pos && kind == light.kind => on,
                _ => old.output > 0. && old.range > 0.,
            };
            switched |= was != powered;
            retired |= was && !powered;
            let fixture = (light.pos, light.kind, powered);
            if let Some(previous) = self.fixtures.get_mut(slot) {
                *previous = fixture;
            } else {
                self.fixtures.push(fixture);
            }
            if new.output != old.output || new.pos != old.pos || new.range != old.range {
                Arc::make_mut(&mut self.points)[i] = new;
            }
        }
        self.replay = false;
        self.fixtures.truncate(lights.len());
        if switched {
            self.note_switch();
        }
        self.update(first, lights, source, false);
        retired
    }

    fn update(&mut self, first: u32, lights: &[GpuShopLight], source: bool, mut refresh_maps: bool) {
        for (slot, l) in (first..).zip(lights) {
            let interior = gathers_interior(l, source);
            self.white
                .set(slot, interior.then_some((l.pos, l.colour, l.candela)), PartialEq::eq);
            if matches!(
                l.kind,
                crate::garage_lights::ENTRY_KIND | crate::garage_lights::DECK_ENTRY_KIND
            ) {
                self.garages.insert(slot);
            } else {
                self.garages.remove(&slot);
            }
            // In source mode only a powered practical can take a map. Keep
            // the older gather's conservative flag test in legacy mode.
            let mapped = l.kind & INTERIOR_SHADOW_FLAG != 0 && (!source || interior);
            // A lit hearth can change intensity every frame. Neither colour
            // nor brightness moves a powered fixture between shadow cells.
            refresh_maps |= self.mapped.set(slot, mapped.then_some(*l), |a, b| {
                a.pos == b.pos && a.range == b.range && a.security == b.security
            });
        }
        if refresh_maps {
            self.practicals = crate::lamp_maps_rest::practicals(&self.mapped.values);
            if let Some(index) = &mut self.shadows {
                index.replace(&self.mapped.values);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::shop_lights::{INTERIOR_TUBE_Z_KIND, interior_practical};

    fn lamp(cd: f32, colour: [f32; 3]) -> GpuShopLight {
        interior_practical(
            [0., 3., -4.],
            [0., -1., 0.],
            colour,
            cd,
            12.,
            0.4,
            INTERIOR_TUBE_Z_KIND,
            true,
        )
    }

    fn casts(room: &RoomLights) -> bool {
        let eye = Camera::new(glam::vec3(0., 2., 0.), 0., 0., 16. / 9.);
        room.shadows.as_ref().unwrap().visible(&eye, 1., 0.)
    }

    #[test]
    fn room_white_follows_master_without_losing_live_lamp_changes() {
        let mut room = RoomLights::default();
        let green = lamp(420., [0., 1., 0.]);
        let blue = lamp(420., [0., 0., 1.]);
        room.replace(&[green], true, false);
        assert_eq!(room.colour(true, green.pos, |_| true), Some(green.colour));
        assert_eq!(room.colour(false, green.pos, |_| panic!("muted lamp sampled")), None);
        assert_eq!(room.colour(true, green.pos, |_| true), Some(green.colour));
        room.patch(0, &[blue], true);
        assert_eq!(room.colour(false, blue.pos, |_| true), None);
        assert_eq!(room.colour(true, blue.pos, |_| true), Some(blue.colour));
    }

    #[test]
    fn first_powered_fixture_opens_the_gather_and_switch_off_retires_its_light() {
        let mut room = RoomLights::new(Some(InteriorShadowLights::default()));
        let off = lamp(0., [1.; 3]);
        let on = lamp(420., [1.; 3]);
        room.replace(&[off], true, false);
        assert!(!room.has_interior() && !casts(&room) && room.practicals.is_empty());
        assert_eq!(room.colour(true, on.pos, |_| true), None);
        let dark = room.points.clone();
        assert!(!room.patch(0, &[on], true));
        assert!(room.has_interior() && casts(&room));
        assert_eq!(room.practicals, [(on.pos, on.security)]);
        assert_eq!(room.colour(true, on.pos, |_| true), Some(on.colour));
        let lit = room.points.clone();
        assert_eq!(dark[0].output, 0.);
        assert_eq!(lit[0].output, LampPoint::of(&on).output);

        assert!(room.patch(0, &[off], true));
        assert!(!room.has_interior() && !casts(&room) && room.practicals.is_empty());
        assert_eq!(room.colour(true, on.pos, |_| true), None);
        assert_eq!(room.points[0].output, 0.);
        assert_eq!(lit[0].output, LampPoint::of(&on).output);
        // A repeated dark upload and ordinary flicker keep dropout protection.
        assert!(!room.patch(0, &[off], true));
        assert!(!room.patch(0, &[on], true));
        room.shadows.as_mut().unwrap().live = true;
        assert!(!room.patch(0, &[lamp(390., [1.; 3])], true));
        assert!(room.shadows.as_ref().unwrap().live);
    }

    #[test]
    fn room_switch_in_a_streamed_plan_retires_light_even_after_the_last_lamp_leaves() {
        let mut room = RoomLights::default();
        let plan = lamp(300., [0., 1., 0.]);
        let fixed = lamp(420., [1.; 3]);
        let off = lamp(0., [1.; 3]);
        room.replace(&[fixed, plan], true, true);
        assert!(room.patch(0, &[off], true));
        let before = room.switch_revision;
        // The streamed list drops the only powered fixture. Replaying the
        // other room's existing override must not charge another switch.
        room.replace(&[fixed], true, true);
        assert!(!room.patch(0, &[off], true));
        assert_eq!(room.switch_revision, before + 1);
        assert_eq!(room.colour(true, plan.pos, |_| true), None);
        room.replace(&[fixed, plan], true, true);
        assert!(!room.patch(0, &[off], true));
        assert_eq!(room.switch_revision, before + 2);
        assert_eq!(room.colour(true, plan.pos, |_| true), Some(plan.colour));
        room.replace(&[fixed, plan], true, false);
        assert!(!room.patch(0, &[off], true));
        assert_eq!(room.switch_revision, before + 2);
    }

    #[test]
    fn room_switches_follow_the_live_patch_across_streaming_and_flicker() {
        let mut room = RoomLights::default();
        let on = lamp(420., [1.; 3]);
        let off = lamp(0., [1.; 3]);
        room.replace(&[on, off], true, false);
        assert!(!room.patch(0, &[on, off], true));
        assert_eq!(room.switch_revision, 0);
        // Switch two coincident fixtures in opposite directions. The net
        // output stays unchanged, but their actual ownership has changed.
        assert!(room.patch(0, &[off, on], true));
        assert_eq!(room.switch_revision, 1);
        for cd in [390., 465., 340.] {
            let moving = GpuShopLight {
                pos: [cd, 0., 1.],
                ..on
            };
            room.replace(&[moving, on, off], true, false);
            assert!(!room.patch(1, &[off, lamp(cd, [1.; 3])], true));
            assert_eq!(room.switch_revision, 1);
        }
        // Restoring the initial power after another rebase is still an
        // edit, even though it now exactly matches the uploaded base.
        room.replace(&[on, off], true, false);
        assert!(room.patch(0, &[on, off], true));
        assert_eq!(room.switch_revision, 2);
        assert!(!room.patch(0, &[on, off], true));
        assert_eq!(room.switch_revision, 2);
        let mut first = RoomLights::default();
        first.replace(&[on], true, false);
        assert!(first.patch(0, &[off], true));
        assert_eq!(first.switch_revision, 1);
    }

    #[test]
    fn coincident_lamps_keep_distinct_white_balance_probe_and_map_ownership() {
        let mut room = RoomLights::new(Some(InteriorShadowLights::default()));
        let red = lamp(20., [1., 0., 0.]);
        let green = lamp(60., [0., 1., 0.]);
        let off = lamp(0., [1.; 3]);
        let garage = GpuShopLight {
            kind: crate::garage_lights::ENTRY_KIND,
            ..red
        };
        room.replace(&[garage, red, green, off], true, false);
        let before = room.points.clone();
        assert_eq!(room.practicals.len(), 2);
        assert_eq!(room.colour(true, red.pos, |_| true), Some([0.25, 0.75, 0.]));
        assert!(room.patch(1, &[off], true));
        assert!(room.has_garage() && room.has_interior() && casts(&room));
        assert_eq!(room.practicals.len(), 1);
        assert_eq!(room.colour(true, red.pos, |_| true), Some(green.colour));
        assert_eq!(room.points[0].output, before[0].output);
        assert_eq!(room.points[1].output, 0.);
        assert_eq!(room.points[2].output, before[2].output);
        let blue = lamp(60., [0., 0., 1.]);
        assert!(!room.patch(1, &[red, blue], true));
        assert_eq!(room.colour(true, red.pos, |_| true), Some([0.25, 0., 0.75]));
        assert_eq!(room.points[2].output, LampPoint::of(&blue).output);
        assert_eq!(room.practicals.len(), 2);
        assert!(room.patch(1, &[off, off], true));
        assert!(room.has_garage() && !room.has_interior() && !casts(&room));
        room.replace(&[], true, false);
        assert!(!room.has_garage() && !room.has_interior() && room.points.is_empty());
    }

    #[test]
    fn moving_and_unmapping_one_practical_retires_only_its_old_candidate() {
        let mut room = RoomLights::new(Some(InteriorShadowLights::default()));
        let on = lamp(240., [1.; 3]);
        let far = GpuShopLight {
            pos: [0., 3., -500.],
            ..on
        };
        let plain = GpuShopLight {
            kind: INTERIOR_TUBE_Z_KIND,
            ..on
        };
        room.replace(&[on, far], true, false);
        assert!(casts(&room));
        room.patch(0, &[far], true);
        assert!(!casts(&room));
        assert_eq!(room.points[0].pos, glam::Vec3::from(far.pos));
        room.patch(1, &[plain], true);
        assert!(room.has_interior() && !casts(&room));
        assert_eq!(room.practicals, [(far.pos, far.security)]);
        // Legacy gather still uses the original conservative mapped flag.
        room.replace(&[lamp(0., [1.; 3])], false, false);
        assert_eq!(room.practicals.len(), 1);
    }
}
