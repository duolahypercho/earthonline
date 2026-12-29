//! Explicit <plan>.lounge.json beside house-plans.json. This binds two
//! existing chairs to one fixed public room. No counter, meal or opening
//! hours are inferred. The resident planner still requires a matching Bar.
use super::*;
use crate::house_items::{HouseItems, Thing, item_transform, resolve, thing_name};
use eo_kit::house_plans::{Door, Placement};
use eo_player::solids::SolidBox;
use eo_sim::venues::{SlotSpec, SmartSlotKind, VenueKind};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Lounge {
    schema: String,
    pub(super) plan: String,
    building: String,
    seats: [String; 2],
}

impl Lounge {
    fn parse(plan: &HousePlan, text: &str) -> Option<Self> {
        let spec: Self = serde_json::from_str(text).ok()?;
        if spec.schema != "eo-lounge/1"
            || spec.plan != plan.id
            || spec.building.trim().is_empty()
            || !plan.fixed
            || !plan.needs.as_ref()?.records.contains(&spec.building)
            || spec.seats[0] == spec.seats[1]
            || !plan.parts.is_empty()
        {
            return None;
        }
        let entry = entrance(plan)?;
        for name in &spec.seats {
            let mut placements = plan.placements.iter().filter(|p| p.id == *name);
            let seat = placements.next()?;
            if placements.next().is_some()
                || seat.level != 0
                || seat.room != entry.to
                || !matches!(seat.asset.as_str(), "cafe_chair" | "items/cafe_chair")
                || *name != format!("seat-{}", crate::house_items::seat_ordinal(seat)?)
                || seat.state == "waiting"
                || seat.at[2] != 0.
                || seat.roll_deg != 0.
                || seat.pitch_deg != 0.
                || !seat.yaw_deg.is_finite()
            {
                return None;
            }
        }
        Some(spec)
    }
}

fn entrance(plan: &HousePlan) -> Option<&Door> {
    let level = plan.levels.first()?;
    let mut entries = level
        .doors
        .iter()
        .filter(|d| d.from == "outside" && d.kind == "entry");
    let door = entries.next()?;
    let room = level.rooms.iter().find(|r| r.id == door.to)?;
    let [x0, z0, x1, z1] = room.rect;
    let [x, z] = door.at;
    if entries.next().is_some()
        || door.axis != "y"
        || !door.swings()
        || !room.extra_rects.is_empty()
        || room.is_void()
        || room.is_open_sky()
        || !level.stairs.is_empty()
        || !room.rect.into_iter().chain(door.at).all(f64::is_finite)
        || door.width_m < 0.9
        || (z - z0).abs() > 0.05
        || x - door.width_m / 2. < x0
        || x + door.width_m / 2. > x1
        || z1 - z < 1.
        || x0 < 0.
        || z0 < 0.
        || x1 > plan.front_width_m
        || z1 > plan.depth_m
        || !plan.front_width_m.is_finite()
        || !plan.depth_m.is_finite()
    {
        return None;
    }
    Some(door)
}

pub(super) fn records() -> &'static [Lounge] {
    static ROOMS: OnceLock<Vec<Lounge>> = OnceLock::new();
    ROOMS.get_or_init(|| {
        let files = eo_kit::house_plans::files();
        let plans = eo_kit::house_plans::all();
        plans
            .iter()
            .filter_map(|plan| {
                if plan.id.is_empty()
                    || plan.id.contains(['/', '\\', '.'])
                    || plans.iter().filter(|p| p.id == plan.id).count() != 1
                    || files
                        .iter()
                        .any(|f| f.with_file_name(format!("{}.json", plan.id)).is_file())
                {
                    return None;
                }
                let mut found = files
                    .iter()
                    .map(|f| f.with_file_name(format!("{}.lounge.json", plan.id)))
                    .filter(|f| f.is_file());
                let path = found.next()?;
                if found.next().is_some() || path.metadata().ok()?.len() > 4096 {
                    return None;
                }
                let text = std::fs::read_to_string(&path).ok()?;
                Lounge::parse(plan, &text)
            })
            .collect()
    })
}

pub(super) fn find(plan: &str, building: &str) -> Option<&'static Lounge> {
    records()
        .iter()
        .find(|spec| spec.plan == plan && spec.building == building)
}

pub(super) fn fitted(e: &KitEntry, items: &HouseItems) -> Option<VenueLayout> {
    let id = e.interior.template?;
    let spec = find(id, &e.id)?;
    let plan = items.plan(id)?;
    let pose = e.interior.plan_pose.as_ref()?;
    let door = entrance(plan)?;
    let center = pose.to_world(0, [door.at[0], door.at[1], 0.]);
    let normal = pose.world_dir([0., -1., 0.]);
    if !e.leaf_mid.into_iter().all(f64::is_finite)
        || !e.normal.into_iter().all(f64::is_finite)
        || (e.normal[0] - normal[0]).hypot(e.normal[1] - normal[2]) > 0.01
        || !e.sill.is_finite()
        || (center[0] - e.leaf_mid[0]).hypot(center[2] - e.leaf_mid[1]) > 0.05
        || (center[1] - e.sill).abs() > 0.05
        || !e.leaf_half[0].is_finite()
        || e.leaf_half[0] * 2. < door.width_m - 0.05
    {
        return None;
    }
    let solids = items.colliders(plan, &e.id, pose);
    layout(plan, spec, pose, &solids, |seat| {
        let state = resolve(&thing_name(&e.id, &seat.id), Thing::Item(seat));
        if !state.visible
            || state.at != seat.at
            || state.yaw_deg != seat.yaw_deg
            || state.pitch_deg != 0.
            || state.roll_deg != 0.
        {
            return None;
        }
        items.chair_bounds(seat)
    })
}

// Only straight, clear approaches in a single rectangular room are
// supported. Keep the seat's own chair out of its approach, never its neighbour.
fn clear(start: [f64; 3], end: [f64; 3], solids: &[SolidBox], own: usize) -> bool {
    let distance = (start[0] - end[0]).hypot(start[2] - end[2]);
    if !distance.is_finite() || distance > 32. {
        return false;
    }
    let steps = (distance / 0.05).ceil().max(1.) as usize;
    (0..=steps).all(|i| {
        let t = i as f64 / steps as f64;
        let x = start[0] + (end[0] - start[0]) * t;
        let z = start[2] + (end[2] - start[2]) * t;
        solids.iter().enumerate().all(|(j, b)| {
            j == own
                || eo_sim::geom::obb_clearance(
                    x,
                    z,
                    (
                        b.center[0],
                        b.center[2],
                        b.yaw,
                        2. * b.half[2],
                        2. * b.half[0],
                    ),
                ) >= 0.35
        })
    })
}

fn layout(
    plan: &HousePlan,
    spec: &Lounge,
    pose: &PlanPose,
    solids: &[SolidBox],
    bounds: impl Fn(&Placement) -> Option<([f64; 3], [f64; 3])>,
) -> Option<VenueLayout> {
    let door = entrance(plan)?;
    let [x, z] = door.at;
    let room = plan.levels[0].rooms.iter().find(|r| r.id == door.to)?;
    let [x0, z0, x1, z1] = room.rect;
    if !pose.floors.first()?.is_finite()
        || pose.width != plan.front_width_m
        || solids.iter().any(|b| {
            !b.center
                .into_iter()
                .chain(b.half)
                .chain([b.yaw])
                .all(f64::is_finite)
                || b.half.into_iter().any(|s| s <= 0.)
        })
    {
        return None;
    }
    let center = pose.to_world(0, [x, z, 0.]);
    let outside = pose.to_world(0, [x, z - 1.2, 0.]);
    let inside = pose.to_world(0, [x, z + 0.55, 0.]);
    let normal = pose.world_dir([0., -1., 0.]);
    if !center.into_iter().chain(normal).all(f64::is_finite)
        || (normal[0].hypot(normal[2]) - 1.).abs() > 0.001
    {
        return None;
    }
    let mut slots = Vec::with_capacity(2);
    for name in &spec.seats {
        let seat = plan.placements.iter().find(|p| p.id == *name)?;
        let [u, v, _] = seat.at;
        if !(x0 + 0.35..=x1 - 0.35).contains(&u) || !(z0 + 0.55..=z1 - 0.35).contains(&v) {
            return None;
        }
        // The interaction box is x, back, up. The loaded mesh and
        // item_transform use x, up, front.
        let ([left, back_min, bottom], [right, back_max, top]) = bounds(seat)?;
        let lo = [left, bottom, -back_max];
        let hi = [right, top, -back_min];
        let state = crate::house_items::State {
            at: seat.at,
            yaw_deg: seat.yaw_deg,
            ..Default::default()
        };
        let (turn, at) = item_transform(&state, seat, pose);
        let front = turn * glam::Vec3::Z;
        let pos = pose.to_world(0, seat.at);
        let half = (glam::DVec3::from_array(hi) - glam::DVec3::from_array(lo)) * 0.5;
        let local = glam::DVec3::from_array(lo) + half;
        let expected = at.as_dvec3() + turn.as_dmat3() * local;
        let mut matching = solids.iter().enumerate().filter(|(_, b)| {
            expected.distance(glam::DVec3::from_array(b.center)) <= 0.03
                && half.distance(glam::DVec3::from_array(b.half)) <= 0.03
        });
        let (own, _) = matching.next()?;
        if matching.next().is_some()
            || !clear(inside, pos, solids, own)
            || !clear(outside, pos, solids, own)
        {
            return None;
        }
        slots.push(SlotSpec {
            kind: SmartSlotKind::CafeSeat,
            pos,
            heading: f64::from(front.x).atan2(f64::from(front.z)),
            group: 0,
            queue_order: 0,
            duration_s: 120.,
        });
    }
    let [a, b] = [slots[0].pos, slots[1].pos];
    if !(0.75..3.).contains(&(a[0] - b[0]).hypot(a[2] - b[2])) {
        return None;
    }
    Some(VenueLayout {
        building_id: spec.building.clone(),
        name: plan.id.clone(),
        kind: VenueKind::Cafe,
        floor_y: center[1],
        entrance_outside: outside,
        entrance_inside: inside,
        door_center: center,
        door_normal: [normal[0], normal[2]],
        radius_m: plan.front_width_m.hypot(plan.depth_m),
        slots,
        nav_nodes: Vec::new(),
        nav_edges: Vec::new(),
        cafe: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::venues::VenueRegistry;
    use serde_json::json;

    const RECORD: &str =
        r#"{"schema":"eo-lounge/1","plan":"studio","building":"b","seats":["seat-0","seat-1"]}"#;

    // A small independent fixture, including the interaction-frame chair
    // bounds and resolved furniture solids. No files or live settings.
    fn plan() -> HousePlan {
        serde_json::from_value(json!({
            "id":"studio", "archetype":"shop", "storeys":1, "fixed":true,
            "front_width_m":6., "depth_m":5., "needs":{"records":["b"]},
            "levels":[{"height_m":3., "rooms":[{"id":"main","kind":"shop","rect":[0.2,0.2,5.8,4.8]}],
                "doors":[{"from":"outside","to":"main","type":"entry","at":[3.,0.2],"width_m":1.}]}],
            "placements":[
                {"id":"seat-0","room":"main","asset":"items/cafe_chair","at":[2.2,3.,0.],"yaw_deg":90.},
                {"id":"seat-1","room":"main","asset":"items/cafe_chair","at":[3.8,3.,0.],"yaw_deg":270.}
            ]
        })).unwrap()
    }

    fn pose(mirror: bool) -> PlanPose {
        PlanPose {
            basis: eo_kit::frame::Basis {
                origin: [15., -3.],
                u: [0., 1.],
                n: [-1., 0.],
            },
            shift: 1.,
            mirror,
            width: 6.,
            floors: vec![12.],
        }
    }

    fn chairs(plan: &HousePlan, pose: &PlanPose) -> Vec<SolidBox> {
        plan.placements
            .iter()
            .map(|p| SolidBox {
                center: pose.to_world(0, [p.at[0], p.at[1], 0.45]),
                half: [0.25, 0.45, 0.25],
                yaw: 0.,
                support: false,
            })
            .collect()
    }

    fn bounds(_: &Placement) -> Option<([f64; 3], [f64; 3])> {
        Some(([-0.25, -0.25, 0.], [0.25, 0.25, 0.9]))
    }

    #[test]
    fn lounge_registers_only_the_two_fitted_chairs_and_real_door() {
        let plan = plan();
        let spec = Lounge::parse(&plan, RECORD).unwrap();
        for mirror in [false, true] {
            let pose = pose(mirror);
            let furniture = chairs(&plan, &pose);
            let layout = layout(&plan, &spec, &pose, &furniture, bounds).unwrap();
            let mut venues = VenueRegistry::new();
            let id = venues.register(layout);
            let room = venues.get(id).unwrap();
            assert_eq!(room.building_id, "b");
            assert_eq!(room.door_center, pose.to_world(0, [3., 0.2, 0.]));
            assert!(
                room.counter.is_none() && room.cafe.is_none() && room.checkout_lanes.is_empty()
            );
            assert_eq!(room.slots.len(), 2);
            for (slot, p) in room.slots.iter().zip(&plan.placements) {
                assert_eq!(slot.kind, SmartSlotKind::CafeSeat);
                assert_eq!(slot.pos, pose.to_world(0, p.at));
                assert_eq!(room.find_path(room.entrance_inside, slot.pos), [slot.pos]);
                assert_eq!(
                    room.find_path(slot.pos, room.entrance_outside),
                    [room.entrance_outside]
                );
            }
        }
    }

    #[test]
    fn lounge_rejects_wrong_identity_duplicate_chairs_extra_fields_and_ambiguous_entries() {
        let mut plan = plan();
        for bad in [
            RECORD.replace("eo-lounge/1", "eo-lounge/2"),
            RECORD.replace("studio", "other"),
            RECORD.replace("\"b\"", "\"other\""),
            RECORD.replace("seat-1", "seat-0"),
            RECORD.replace("seat-1", "seat-9"),
            RECORD.replace("\"seats\"", "\"price\":9,\"seats\""),
        ] {
            assert!(Lounge::parse(&plan, &bad).is_none());
        }
        let duplicate = plan.levels[0].doors[0].clone();
        plan.levels[0].doors.push(duplicate);
        assert!(Lounge::parse(&plan, RECORD).is_none());
    }

    #[test]
    fn lounge_rejects_missing_chair_support_and_a_blocked_approach() {
        let plan = plan();
        let spec = Lounge::parse(&plan, RECORD).unwrap();
        let pose = pose(false);
        let mut furniture = chairs(&plan, &pose);
        assert!(layout(&plan, &spec, &pose, &furniture, |_| None).is_none());
        assert!(layout(&plan, &spec, &pose, &furniture[..1], bounds).is_none());
        furniture.push(SolidBox {
            center: pose.to_world(0, [3., 1., 0.5]),
            half: [0.2, 0.5, 0.2],
            yaw: 0.,
            support: false,
        });
        assert!(layout(&plan, &spec, &pose, &furniture, bounds).is_none());
    }

    #[test]
    fn lounge_never_overrides_cafe_01() {
        let (id, cafe) = super::super::records()
            .iter()
            .find(|r| r.0 == "cafe-01")
            .unwrap();
        assert!(!records().iter().any(|r| r.plan == *id));
        let at = Placing {
            origin: [0.; 3],
            into: [0., 1.],
            mirrored: false,
        };
        let mut venues = VenueRegistry::new();
        let id = venues.register(cafe.layout("shop", id, &at));
        let room = venues.get(id).unwrap();
        assert!(room.counter.is_some() && room.cafe.is_some());
        assert_eq!(
            room.slots
                .iter()
                .filter(|s| s.kind == SmartSlotKind::CafeCounter)
                .count(),
            eo_sim::cafe::Work::ALL.len()
        );
        assert_eq!(
            room.slots
                .iter()
                .filter(|s| s.kind == SmartSlotKind::CafeSeat)
                .count(),
            cafe.seats.len()
        );
    }
}
