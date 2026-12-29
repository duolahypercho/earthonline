//! Opt-in chair access for an authored, north-facing school room.
//! The walking graph ends in front of each chair. The existing sit/rise
//! controller owns the last step between that stance and the actual seat.
use super::*;

const WIDTH: f64 = 0.41;
const BACK: f64 = 0.25451;
const FRONT: f64 = 0.21410;
const BODY: f64 = 0.42;
const STEP_BACK: f64 = 0.64;
const ENTRY: f64 = 0.80;

impl Venue {
    /// The final walking node must be clear of the entire chair envelope.
    pub fn classroom_entry([x, y, z]: [f64; 3]) -> [f64; 3] {
        [x, y, z - ENTRY]
    }

    pub(crate) fn classroom_access(&self) -> bool {
        self.kind == VenueKind::Office
            && self.cafe.is_none()
            && !self.cafe_floor.transfers.is_empty()
    }

    /// Register once, before any seat can be claimed. Reject incomplete
    /// graphs atomically: an empty path is never a successful seat arrival.
    pub fn install_classroom(&mut self) -> bool {
        if self.kind != VenueKind::Office
            || self.cafe.is_some()
            || self.counter.is_some()
            || self.market_floor.is_some()
            || !self.cafe_floor.solids.is_empty()
            || !self.cafe_floor.transfers.is_empty()
            || self.slots.is_empty()
            || self.door_normal != [0., 1.]
            || !self.floor_y.is_finite()
            || self
                .nav_nodes
                .iter()
                .any(|n| n.pos[1] != self.floor_y || !n.pos.iter().all(|v| v.is_finite()))
        {
            return false;
        }
        let mut floor = CafeFloor::default();
        // The cafe sweep uses the smaller cafe radius. Expand the furniture
        // once so its ordinary walking test reserves the school's full body.
        let extra = 2. * (BODY - CAFE_RADIUS);
        for s in &self.slots {
            if s.kind != SmartSlotKind::CafeSeat
                || !s.is_free()
                || s.heading != std::f64::consts::PI
                || s.pos[1] != self.floor_y
                || !s.pos.iter().all(|v| v.is_finite())
                || !self
                    .nav_nodes
                    .iter()
                    .any(|n| n.pos == Self::classroom_entry(s.pos))
                || self.slots.iter().any(|other| {
                    s.id != other.id
                        && (other.pos[0] - s.pos[0]).hypot(other.pos[2] - s.pos[2]) < 2. * BODY
                })
            {
                return false;
            }
            let [x, y, z] = s.pos;
            floor.solids.push((
                x,
                z + (BACK - FRONT) * 0.5,
                0.,
                FRONT + BACK + extra,
                WIDTH + extra,
            ));
            floor.transfers.push(BenchTransfer {
                seat: s.pos,
                entry: Self::classroom_entry(s.pos),
                mark: [x, y, z - STEP_BACK],
                heading: s.heading,
            });
        }
        // No ordinary graph edge may enter a chair, even if it is empty.
        if self.nav_adj.iter().enumerate().any(|(i, edges)| {
            let a = xz(self.nav_nodes[i].pos);
            !floor.clear(a, a)
                || edges
                    .iter()
                    .any(|&(j, _)| !floor.clear(a, xz(self.nav_nodes[j].pos)))
        }) {
            return false;
        }
        if floor.transfers.iter().enumerate().any(|(i, t)| {
            !floor.clear(xz(t.entry), xz(t.mark))
                || floor.solids.iter().enumerate().any(|(j, &other)| {
                    i != j
                        && geom::disc_sweep_hit(xz(t.mark), xz(t.seat), CAFE_RADIUS, other, false)
                            .is_some()
                })
                || [self.entrance_outside, self.entrance_inside]
                    .iter()
                    .any(|&door| {
                        let route = self.walk_path(door, t.entry);
                        route.last() != Some(&t.entry)
                            || !floor.clear(xz(door), xz(route[0]))
                            || route
                                .windows(2)
                                .any(|leg| !floor.clear(xz(leg[0]), xz(leg[1])))
                    })
        }) {
            return false;
        }
        self.cafe_floor = floor;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> VenueLayout {
        let seat = [0., 0., -4.15];
        let points = [
            [0., 0., 1.45],
            [0.; 3],
            [0., 0., -1.1],
            [0., 0., -2.65],
            [0.70, 0., -2.65],
            [0.70, 0., -4.95],
            Venue::classroom_entry(seat),
        ];
        VenueLayout {
            building_id: "class".into(),
            name: "Class".into(),
            kind: VenueKind::Office,
            floor_y: 0.,
            entrance_outside: points[0],
            entrance_inside: points[2],
            door_center: points[1],
            door_normal: [0., 1.],
            radius_m: 8.,
            slots: vec![SlotSpec {
                kind: SmartSlotKind::CafeSeat,
                pos: seat,
                heading: std::f64::consts::PI,
                group: 0,
                queue_order: 0,
                duration_s: 300.,
            }],
            nav_nodes: points
                .into_iter()
                .map(|pos| InteriorNavNode { pos })
                .collect(),
            nav_edges: (0..6).map(|i| (i, i + 1)).collect(),
            cafe: None,
        }
    }

    fn room() -> Venue {
        Venue::from_layout(0, layout())
    }

    #[test]
    fn front_stance_and_exit_use_the_same_fixed_chair() {
        let mut v = room();
        let seat = v.slots[0].pos;
        assert!(v.install_classroom());
        assert!(!v.install_classroom());
        let path = v.find_path(v.entrance_inside, seat);
        let mark = *path.last().unwrap();
        assert_eq!(mark, [seat[0], seat[1], seat[2] - STEP_BACK]);
        assert!(path.iter().any(|p| p[0] == 0.70 && p[2] < seat[2]));
        assert!(!v.route_clear(xz(v.entrance_inside), xz(seat)));
        assert!(v.route_clear(xz(mark), xz(seat)));
        assert_eq!(
            v.bench_heading(xz(seat), xz(mark)),
            Some(std::f64::consts::PI)
        );
        assert!(STEP_BACK <= crate::cafe_life::SIT_S * crate::cafe_life::LAST_STEP_MPS);
        assert_eq!(v.claim_free_slot(SmartSlotKind::CafeSeat, 5, 0), Some(0));
        let out = v.find_path(seat, v.entrance_outside);
        assert_eq!(out[0], mark);
        assert_eq!(out[1], Venue::classroom_entry(seat));
        assert_eq!(out.last(), Some(&v.entrance_outside));
        assert_eq!(v.slots[0].occupant, 5);
        assert_eq!(v.slots[0].pos, seat);
    }

    #[test]
    fn refuses_backrest_shortcuts_and_late_installation_without_changing_the_room() {
        let mut v = room();
        v.nav_adj[3].push((6, 2.3));
        assert!(!v.install_classroom());
        assert!(!v.classroom_access());
        assert!(v.cafe_floor.solids.is_empty());
        let mut v = room();
        v.claim_free_slot(SmartSlotKind::CafeSeat, 7, 0);
        assert!(!v.install_classroom());
        assert_eq!(v.slots[0].occupant, 7);
    }

    #[test]
    fn claimed_chair_walk_sit_rise_and_exit_keep_support_and_bounded_steps() {
        use crate::life::{CitizenLeg, ScheduleBlock, VenueStage};
        use crate::vehicles::Fleet;
        use eo_data::places::PlaceKind;

        let (net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.citizens.truncate(1);
        life.enable_cafe_life = true;
        let mut room = layout();
        room.building_id = "office".into();
        let shift = |p: &mut [f64; 3]| {
            p[0] += 20.;
            p[2] += 14.;
        };
        shift(&mut room.door_center);
        shift(&mut room.entrance_inside);
        shift(&mut room.entrance_outside);
        shift(&mut room.slots[0].pos);
        for node in &mut room.nav_nodes {
            shift(&mut node.pos);
        }
        // Recompute the exact final node after translating the local frame.
        room.nav_nodes.last_mut().unwrap().pos = Venue::classroom_entry(room.slots[0].pos);
        let vid = life.venues.register(room);
        let v = life.venues.get_mut(vid).unwrap();
        assert!(v.install_classroom());
        let transfer = v.cafe_floor.transfers[0];
        let c = &mut life.citizens[0];
        let home = c.home_place;
        let id = c.id;
        c.materialized = true;
        c.pos = xz(v.entrance_inside);
        c.speed = 0.;
        c.active_block = 0;
        c.schedule = vec![ScheduleBlock {
            start_hour: 0.,
            place_id: 41,
            place_kind: PlaceKind::Workplace,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 41,
            stage: VenueStage::LeisureSeat,
            nav_path: Vec::new(),
            nav_idx: 0,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let fleet = Fleet::default();
        let mut last = c.pos;
        let mut sat = false;
        let mut saw_early_support = false;
        let mut stood = false;
        for tick in 0..1800 {
            let time = tick as f64 / 60.;
            life.step(
                &net,
                &fleet,
                [20., 14.],
                9. + time / 3600.,
                time,
                1. / 60.,
                &[],
            );
            let c = &life.citizens[0];
            let v = life.venues.get(vid).unwrap();
            let dist = (last[0] - c.pos[0]).hypot(last[1] - c.pos[1]);
            assert!(dist <= 0.05, "discontinuous transfer at {tick}");
            if dist > 1e-6 {
                assert!(v.route_clear(last, c.pos), "chair shortcut at {tick}");
            }
            last = c.pos;
            let CitizenLeg::InVenue { stage, .. } = c.leg else {
                break;
            };
            if stage == VenueStage::CafeSitDown {
                assert_eq!(v.slots[0].occupant, id);
                if (c.pos[1] - transfer.seat[2]).abs() > 0.32 {
                    let pose = life
                        .interaction_pose(c, [0.; 2])
                        .and_then(|p| p.seat)
                        .unwrap();
                    assert!(pose.weight < 0.5);
                    saw_early_support = true;
                }
            }
            if stage == VenueStage::CafeSeated && !sat {
                assert!(saw_early_support);
                assert_eq!(c.pos, xz(transfer.seat));
                let pose = life.interaction_pose(c, [0.; 2]).unwrap();
                assert_eq!(pose.seat.unwrap().weight, 1.);
                assert!(pose.table.is_none());
                sat = true;
                assert!(life.dispatch_citizen_to(&net, id, home));
            } else if stage == VenueStage::CafeStandUp {
                stood = true;
                assert_eq!(v.slots[0].occupant, id);
            } else if stage == VenueStage::ExitVenue && c.pos == xz(transfer.entry) {
                assert!(sat && stood && v.slots[0].is_free());
                assert!((c.yaw - transfer.heading).cos() > 0.999);
                return;
            }
        }
        panic!("school seat transfer failed: sat={sat}, stood={stood}");
    }
}
