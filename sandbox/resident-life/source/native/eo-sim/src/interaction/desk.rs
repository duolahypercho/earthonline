//! Registered standing desks. The fixture remains the exclusive claim;
//! a key target is a pose request, not evidence of a solved touch.
use super::*;
use crate::{rng::Key, venues::VenueKind};
use anyhow::{Context, Result, ensure};
use eo_data::places::PlaceKind;
use std::f64::consts::PI;

/// World coordinates match Life47/decor.rs: the center of a key's upper
/// face and the center of the display's front face, not the desk surface.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct OfficeWork {
    pub object: u64,
    pub venue: u32,
    pub slot: u32,
    pub elapsed_s: f64,
    pub on_break: bool,
    pub phase: &'static str,
    pub left: bool,
    pub column: u8,
    pub row: u8,
    pub key: Point,
    pub point: Point,
    pub screen: Point,
    pub gaze: Point,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub(super) struct Desk {
    mark: Point,
    occupant: Option<u32>,
    settle_s: f64,
    elapsed: f64,
    work: Option<OfficeWork>,
}

fn ease(time: f64) -> f64 {
    let u = time.clamp(0., 1.);
    u * u * (3. - 2. * u)
}

fn request(mark: Point, object: u64, seed: u32, id: u32, elapsed: f64) -> OfficeWork {
    let draw = |index: u64, channel: &str| {
        Key::new()
            .int(seed as u64)
            .str("-desk-")
            .int(id as u64)
            .sep()
            .int(index)
            .str(channel)
            .draw()
    };
    let interval = 0.92 + 0.34 * draw(0, "tempo");
    let keys = 6 + (draw(0, "burst") * 6.) as u64;
    let typing = interval * keys as f64;
    let period = typing + 1.7 + 2.5 * draw(0, "read");
    let cycle = (elapsed / period).floor() as u64;
    let at = elapsed.rem_euclid(period);
    let reading = at >= typing;
    let index = ((at / interval).floor() as u64).min(keys - 1);
    let stroke = cycle * keys + index;
    let left = stroke % 2 == 0;
    // The resident faces -Z. Their left side is -X.
    let position = |n: u64| {
        let column = (if left { 2 } else { 8 }) + (draw(n, "column") * 3.) as u8;
        let row = (draw(n, "row") * 4.) as u8;
        let point = [
            mark[0] - 0.181 + f64::from(column) * 0.03,
            mark[1] + 1.009 + 0.011 / 2.,
            mark[2] - 0.62 + 0.138 + f64::from(row) * 0.029,
        ];
        (column, row, point)
    };
    let (column, row, key) = position(stroke);
    let screen = [mark[0], mark[1] + 1.365, mark[2] - 0.62 - 0.122 + 0.005];
    let t = (at / interval - index as f64).min(1.);
    let reach = ease(t / 0.30) * ease((1. - t) / 0.32);
    let press = ease((t - 0.22) / 0.16) * ease((0.77 - t) / 0.16);
    let mut point = key;
    // Each hand starts its next stroke above its own previous key. Travel
    // laterally before lowering the finger onto the new face.
    if stroke >= 2 && t < 0.22 {
        let previous = position(stroke - 2).2;
        let slide = ease(t / 0.22);
        for axis in [0, 2] {
            point[axis] = previous[axis] + (key[axis] - previous[axis]) * slide;
        }
    }
    point[1] += 0.037 * (1. - press);
    let phase = if reading {
        "read"
    } else if press == 1. {
        "press"
    } else if t < 0.38 {
        "reach"
    } else {
        "lift"
    };
    // A short glance down precedes a new run of keys. Read the screen
    // between bursts, with the outgoing hand already eased away.
    let look = ease((at - typing + 0.28) / 0.38) * ease((period - at) / 0.38);
    let gaze = std::array::from_fn(|i| key[i] + (screen[i] - key[i]) * look);
    OfficeWork {
        object,
        venue: (object >> 32) as u32,
        slot: object as u32,
        elapsed_s: elapsed,
        on_break: false,
        phase,
        left,
        column,
        row,
        key,
        point,
        screen,
        gaze,
        weight: reach as f32,
    }
}

impl Desk {
    pub(super) fn pose(&self, actor: &Citizen, origin: [f64; 2]) -> Option<InteractionPose> {
        let work = self.work.filter(|_| self.occupant == Some(actor.id))?;
        let local = |p: Point| {
            [
                (p[0] - origin[0]) as f32,
                p[1] as f32,
                (p[2] - origin[1]) as f32,
            ]
        };
        let hand = (work.weight > 0.).then_some(HandTarget {
            point: local(work.point),
            normal: [0., 1., 0.],
            up: [0., 1., 0.],
            left: work.left,
            radius_m: 0.012,
            action: HandAction::Press,
            weight: work.weight,
            object_id: work.object,
        });
        Some(InteractionPose {
            hand,
            look_at: Some(local(work.gaze)),
            sociability: actor.personality.sociability,
            ..Default::default()
        })
    }
}

impl Interactions {
    /// Advance only the registered stations, never the output or replay
    /// clock. Interruptions pause the current stroke; a new user starts fresh.
    pub(super) fn advance_desks(&mut self, life: &LifeSim, dt: f64) {
        if self.desks.is_empty() || !dt.is_finite() || dt <= 0. {
            return;
        }
        for (&object, desk) in &mut self.desks {
            desk.work = None;
            let claim = self.objects.get(&object);
            let occupant = claim.and_then(|o| o.occupant);
            if desk.occupant != occupant {
                desk.occupant = occupant;
                desk.settle_s = 0.;
                desk.elapsed = 0.;
            }
            let Some(id) = occupant else { continue };
            if life.work_case_waiting(id) {
                // Let the owner withdraw their fingers before the first
                // keystroke. No clocks run for typing during a transfer.
                desk.settle_s = 0.45;
                continue;
            }
            if desk.settle_s > 0. {
                desk.settle_s = (desk.settle_s - dt).max(0.);
                continue;
            }
            if !claim
                .is_some_and(|o| o.action == Use::Handle && o.reserved == Some(id) && !o.suspended)
                || life.resident_interrupted(id)
                || life.is_boarding(id)
            {
                continue;
            }
            let Some(c) = life.citizens.iter().find(|c| c.id == id) else {
                continue;
            };
            let CitizenLeg::InVenue {
                venue_id,
                place_id,
                slot_id: Some(slot),
                stage: VenueStage::LeisureSeat,
                nav_path,
                nav_idx,
                ..
            } = &c.leg
            else {
                continue;
            };
            let on_break = life.on_break_at_own_desk(c);
            if !c.materialized
                || c.held_prop != HeldPropKind::None
                || !on_break && !c.schedule.get(c.active_block).is_some_and(|b| {
                    b.place_id == *place_id
                        && b.place_kind == PlaceKind::Workplace
                        && !b.is_cashier_shift
                        && !b.is_dog_walk
                })
                || *place_id != c.work_place
                || *nav_idx < nav_path.len()
                || fixture(*venue_id, *slot) != object
                || !(c.speed.abs() <= 0.08 && (c.y - desk.mark[1]).abs() <= 0.08)
                || !((c.pos[0] - desk.mark[0]).hypot(c.pos[1] - desk.mark[2]) <= 0.08)
                || (c.yaw - PI).cos() < 0.99
            {
                continue;
            }
            desk.elapsed += dt;
            let mut work = request(desk.mark, object, life.seed, id, desk.elapsed);
            work.on_break = on_break;
            desk.work = Some(work);
        }
    }
}

impl LifeSim {
    /// Opt in only for the standard standing desk. Other rooms, modified
    /// headings and occupied marks retain their existing fixture behavior.
    pub fn register_office_equipment(&mut self, venue: u32, slot: u32) -> Result<()> {
        let room = self.venues.get(venue).context("unknown office")?;
        let mark = room
            .slots
            .get(slot as usize)
            .context("unknown office station")?;
        let object = fixture(venue, slot);
        ensure!(
            room.kind == VenueKind::Office
                && room.counter.is_none()
                && mark.kind == Slot::OfficeDesk
                && mark.id == slot
                && mark.is_free()
                && mark.pos.iter().all(|p| p.is_finite())
                && (room.floor_y - mark.pos[1]).abs() <= 0.001
                && (mark.heading - PI).abs() <= 1e-6
                && !self.interactions.desks.contains_key(&object),
            "invalid office equipment station"
        );
        self.interactions.desks.insert(
            object,
            Desk {
                mark: mark.pos,
                occupant: None,
                settle_s: 0.,
                elapsed: 0.,
                work: None,
            },
        );
        Ok(())
    }

    /// The current work request, without advancing the station or creating
    /// an observation of physical contact.
    pub fn office_work(&self, id: u32) -> Option<OfficeWork> {
        self.interactions
            .desks
            .values()
            .find(|d| d.occupant == Some(id))
            .and_then(|d| d.work)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{life::ScheduleBlock, venues::house_layout};

    fn office() -> (LifeSim, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let mut layout = house_layout("office", "Studio", [20., 14.], [0., 1.], 0.);
        layout.kind = VenueKind::Office;
        layout.slots.retain(|s| s.kind == Slot::OfficeDesk);
        layout.slots[0].heading = PI;
        let vid = life.venues.register(layout);
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.active_block = 0;
        c.work_place = 41;
        c.schedule = vec![ScheduleBlock {
            start_hour: 8.,
            place_id: 41,
            place_kind: PlaceKind::Workplace,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        let [x, y, z] = life.venues.get(vid).unwrap().slots[0].pos;
        c.pos = [x, z];
        c.y = y;
        c.yaw = PI;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 41,
            stage: VenueStage::LeisureSeat,
            slot_id: Some(0),
            nav_path: vec![[x, y, z]],
            nav_idx: 0,
            dwell_s: 0.,
            checkout_lane: None,
            shelves_left: 0,
        };
        (life, vid)
    }

    #[test]
    fn only_the_present_worker_can_request_keys_and_a_pause_stops_time() {
        let (mut life, vid) = office();
        let id = life.citizens[0].id;
        assert!(life.register_office_equipment(vid, 0).is_ok());
        assert!(life.register_office_equipment(vid, 0).is_err());
        assert!(life.register_office_equipment(vid, 1).is_err());
        life.venues.get_mut(vid).unwrap().slots[0].occupant = id;
        life.sync_interactions(0.1);
        assert!(life.office_work(id).is_none());
        let CitizenLeg::InVenue {
            ref mut nav_idx, ..
        } = life.citizens[0].leg
        else {
            unreachable!()
        };
        *nav_idx = 1;
        life.sync_interactions(0.1);
        let work = life.office_work(id).unwrap();
        assert_eq!(work.elapsed_s, 0.1);
        let pose = life.interaction_pose(&life.citizens[0], [0.; 2]).unwrap();
        assert_eq!(pose.hand.unwrap().object_id, fixture(vid, 0));
        assert_eq!(pose.hand.unwrap().action, HandAction::Press);
        assert_eq!(pose.look_at, Some(work.gaze.map(|x| x as f32)));
        life.citizens[0].held_prop = HeldPropKind::Phone;
        life.sync_interactions(0.1);
        assert!(life.office_work(id).is_none());
        life.citizens[0].held_prop = HeldPropKind::None;
        life.sync_interactions(0.1);
        assert_eq!(life.office_work(id).unwrap().elapsed_s, 0.2);
        life.venues.get_mut(vid).unwrap().slots[0].occupant = ID_NONE;
        life.sync_interactions(0.1);
        assert!(life.office_work(id).is_none());
        life.venues.get_mut(vid).unwrap().slots[0].occupant = id;
        life.sync_interactions(0.1);
        assert_eq!(life.office_work(id).unwrap().elapsed_s, 0.1);
    }

    #[test]
    fn contact_requests_alternate_real_key_faces_and_rest_at_the_monitor() {
        let mut previous = None;
        let mut press = [0; 2];
        let mut reads = 0;
        for tick in 0..1800 {
            let q = request([1., 0., -4.15], fixture(3, 1), 5, 8, f64::from(tick) / 60.);
            assert!((0. ..=1.).contains(&q.weight));
            assert!(q.column < 13 && q.row < 4);
            assert!((q.key[1] - 1.0145).abs() < 1e-8);
            assert!((q.screen[2] + 4.887).abs() < 1e-8);
            if q.phase == "press" {
                assert_eq!(q.point, q.key);
                assert_eq!(q.weight, 1.);
                press[usize::from(q.left)] += 1;
            }
            if q.phase == "read" {
                assert_eq!(q.weight, 0.);
                reads += usize::from(q.gaze == q.screen);
            }
            if let Some(before) = previous
                && q.left != before
            {
                assert!(q.weight < 0.02);
            }
            previous = Some(q.left);
        }
        assert!(reads > 0 && press.iter().all(|&n| n > 0));
    }

    #[test]
    fn each_hand_travels_between_its_own_keys_before_pressing() {
        let mut previous = [None; 2];
        let mut switches = 0;
        for tick in 0..3600 {
            let q = request([1., 0., -4.15], fixture(3, 1), 5, 8, f64::from(tick) / 60.);
            let side = usize::from(q.left);
            if let Some((p, k)) = previous[side] {
                let [x, y, z]: Point = p;
                let delta = (q.point[0] - x).hypot(q.point[1] - y).hypot(q.point[2] - z);
                assert!(delta < 0.016, "tick {tick}: {delta}");
                if q.key != k {
                    switches += 1;
                    assert!(q.point[1] > q.key[1] + 0.036);
                }
            }
            previous[side] = Some((q.point, q.key));
        }
        assert!(switches > 10);
    }
}
