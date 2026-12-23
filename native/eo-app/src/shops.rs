//! (`--walk-in-shops`) Shops people walk into: a floor plan (`--house-plans`) whose id has a record
//! of where its staff and guests go, `public/data/<place>/<plan id>.json`. Once the kit has fitted
//! such a plan to a building near the player, the residents' simulation is told of it
//! (`LifeShared::shops`) and staffs it. A new shop of the kind is a plan and a record, no code.

use eo_kit::house_plans::HousePlan;
use eo_render::enterable::{KitEntry, PlanPose};
use eo_sim::cafe::{CafeRecord, Placing};
use eo_sim::venues::VenueLayout;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// `--walk-in-shops` (off by default), beside `--enterable-houses --house-plans` and `--npc-life`.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
    eo_agents::motion::set_walk_in_shops(on);
    ask();
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Adds the shops' plans to those asked for, or takes them out again.
pub fn ask() {
    let asked = eo_kit::house_plans::asked_plan().unwrap_or_default();
    let shops: Vec<&str> = records().iter().map(|r| r.0).collect();
    let mut ids: Vec<&str> = eo_kit::house_plans::asked_ids(&asked).filter(|id| !shops.contains(id)).collect();
    if on() {
        // a plan that names no building would go into any it fits, homes too
        let placed = |id: &&str| eo_kit::house_plans::all().iter().any(|p| p.id == *id && p.needs.as_ref().is_some_and(|n| !n.records.is_empty()));
        ids.extend(shops.iter().copied().filter(placed));
    }
    let ids = ids.join(",");
    eo_kit::house_plans::set_asked_plan((!ids.is_empty()).then_some(&*ids));
}

/// The records beside the plan files, by plan id.
fn records() -> &'static [(&'static str, CafeRecord)] {
    static RECORDS: OnceLock<Vec<(&'static str, CafeRecord)>> = OnceLock::new();
    RECORDS.get_or_init(|| {
        let files = eo_kit::house_plans::files();
        let beside = |id: &str| files.iter().map(|f| f.with_file_name(format!("{id}.json"))).find(|f| f.is_file());
        eo_kit::house_plans::all()
            .iter()
            .filter_map(|p| {
                let path = beside(&p.id)?;
                match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| CafeRecord::parse(&s)) {
                    Ok(r) => Some((p.id.as_str(), r)),
                    Err(e) => {
                        eprintln!("walk-in shops: {}: {e}; left out", path.display());
                        None
                    }
                }
            })
            .collect()
    })
}

/// Whether the plan fitted to `e` is a shop's.
pub fn is_shop(e: &KitEntry) -> bool {
    on() && e.interior.template.is_some_and(|id| records().iter().any(|r| r.0 == id))
}

/// The venue the shop fitted to `e` is for the residents.
pub fn venue(e: &KitEntry) -> Option<VenueLayout> {
    let (id, r) = records().iter().find(|r| Some(r.0) == e.interior.template)?;
    let plan = eo_kit::house_plans::all().iter().find(|p| p.id == *id)?;
    Some(r.layout(&e.id, id, &placing(plan, e.interior.plan_pose.as_ref()?)))
}

/// Where the record stands: its frame starts at the middle of the glass, on the inside of the front wall.
fn placing(plan: &HousePlan, pose: &PlanPose) -> Placing {
    let origin = pose.to_world(0, [plan.front_width_m / 2.0, plan.exterior_wall_m, 0.0]);
    let into = pose.world_dir([0.0, 1.0, 0.0]);
    Placing { origin, into: [into[0], into[2]], mirrored: pose.mirror }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::venues::SmartSlotKind;

    /// The people sit on the chairs that are drawn, facing the way each chair does, in a shop
    /// turned to any street and mirrored or not.
    #[test]
    fn guests_sit_on_the_drawn_chairs_and_enter_at_the_drawn_door() {
        let (id, record) = records().iter().find(|r| r.0 == "cafe-01").expect("the cafe's record beside its plan");
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == *id).unwrap();
        for (degrees, mirror) in [(0.0f64, false), (0.0, true), (37.0, false), (37.0, true), (200.0, true)] {
            let (s, c) = degrees.to_radians().sin_cos();
            let basis = eo_kit::frame::Basis { origin: [120.0, -45.0], u: [c, s], n: [-s, c] };
            let pose = PlanPose { basis, shift: 1.7, mirror, width: plan.front_width_m, floors: vec![12.0] };
            let v = record.layout("b", id, &placing(plan, &pose));
            let seats: Vec<_> = v.slots.iter().filter(|s| matches!(s.kind, SmartSlotKind::CafeSeat)).collect();
            assert_eq!(seats.len(), record.seats.len());
            let mut chairs = 0;
            for p in plan.placements.iter().filter(|p| p.id.starts_with("seat-")) {
                let seat = seats[p.id[5..].parse::<usize>().unwrap()];
                let state = crate::house_items::State { at: p.at, yaw_deg: p.yaw_deg, visible: true, ..Default::default() };
                let (turn, at) = crate::house_items::item_transform(&state, p, &pose);
                let off = (f64::from(at.x) - seat.pos[0]).hypot(f64::from(at.z) - seat.pos[2]);
                assert!(off < 0.02 && (f64::from(at.y) - seat.pos[1]).abs() < 0.02, "{} is {off:.2} m off (turned {degrees}, mirrored {mirror})", p.id);
                let front = turn * glam::Vec3::Z;
                let along = f64::from(front.x) * seat.heading.sin() + f64::from(front.z) * seat.heading.cos();
                assert!(along > 0.99, "{} faces away from its guest: {along:.2} (turned {degrees}, mirrored {mirror})", p.id);
                chairs += 1;
            }
            assert!(chairs >= 6, "{chairs} chairs");
            let door = &plan.levels[0].doors[0];
            let at = pose.to_world(0, [door.at[0], door.at[1], 0.0]);
            assert!((at[0] - v.door_center[0]).hypot(at[2] - v.door_center[2]) < 0.05, "the door people use is not the plan's");
        }
    }
}
