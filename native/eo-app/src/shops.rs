//! (`--walk-in-shops`) Shops people walk into: a floor plan (`--house-plans`) whose id has a record
//! of where its staff and guests go, `public/data/<place>/<plan id>.json`. Once the kit has fitted
//! such a plan to a building near the player, the residents' simulation is told of it
//! (`LifeShared::shops`) and staffs it. A new shop of the kind is a plan and a record, no code.

use crate::house_settings;
use eo_assets::material_record::Value;
use eo_data::scoped::Here;
use eo_kit::house_plans::HousePlan;
use eo_render::enterable::{KitEntry, PlanPose};
use eo_sim::cafe::{CafeRecord, Day, Placing};
use eo_sim::venues::VenueLayout;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

/// The live settings of a shop: how busy, how long people sit, open or shut.
const RECORD: &str = "interior/shop";

static ON: AtomicBool = AtomicBool::new(false);

/// `--walk-in-shops` (off by default), beside `--enterable-houses --house-plans` and `--npc-life`.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
    eo_agents::motion::set_walk_in_shops(on);
    ask();
    if on {
        house_settings::drawn(RECORD);
    }
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What a cafe's guests do besides queueing and drinking (eo-sim cafe_life.rs), and the form that
/// takes it out again.
pub const LIFE_SWITCHES: [&str; 2] = ["--cafe-life", "--no-cafe-life"];

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn life_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| LIFE_SWITCHES.contains(&a.as_str())).is_some_and(|a| a == LIFE_SWITCHES[0])
}

/// `--cafe-life` (off by default), or a live A/B job's `cafe_life` (eo-render lab.rs).
pub fn life() -> bool {
    static LIFE: OnceLock<bool> = OnceLock::new();
    let on = *LIFE.get_or_init(|| life_in(&std::env::args().collect::<Vec<_>>()));
    eo_render::lab::toggle_bool("cafe_life", on)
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

/// Runs each shop as the live settings have it now. `seen`: the settings' revision last read.
pub fn follow_settings(venues: &mut eo_sim::venues::VenueRegistry, shops: &[VenueLayout], seen: &mut u64) {
    let now = house_settings::revision();
    if std::mem::replace(seen, now) == now {
        return;
    }
    for s in shops {
        let Some(own) = &s.cafe else { continue };
        let Some(id) = venues.all().iter().position(|v| v.building_id == s.building_id) else { continue };
        if let Some(v) = venues.get_mut(id as eo_sim::venues::VenueId) {
            v.cafe = Some(edited(&s.building_id, own));
        }
    }
}

/// The buildings whose shop has closed for the day, as the simulation last left them.
static SHUT: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Takes each shop's day from the simulation, for its lamps and its door.
pub fn report(venues: &eo_sim::venues::VenueRegistry) {
    let Ok(mut shut) = SHUT.lock() else { return };
    for v in venues.all() {
        match v.counter.as_ref().map(|c| c.day) {
            Some(Day::Shut) if !shut.contains(&v.building_id) => {
                shut.insert(v.building_id.clone());
            }
            Some(Day::Open | Day::Closing(_)) => {
                shut.remove(&v.building_id);
            }
            _ => {}
        }
    }
}

/// Whether the shop in `building` is closed: its staff have gone, its lamps are off, its door is locked.
pub fn shut(building: &str) -> bool {
    SHUT.lock().is_ok_and(|s| s.contains(building))
}

/// `own` with what the settings say of the shop in `building`.
fn edited(building: &str, own: &Arc<CafeRecord>) -> Arc<CafeRecord> {
    let (busy, sit, open) = house_settings::read(|s| {
        let here = Here { building: Some(building), ..crate::scoped_settings::in_city(s) };
        let get = |name: &str| s.resolve(&format!("{RECORD}.{name}"), &here, &Value::Own).ok().map(|got| got.value);
        (house_settings::number(get("busy")), house_settings::number(get("sit_minutes")), house_settings::on(get("open")))
    })
    .unwrap_or_default();
    if busy.is_none() && sit.is_none() && open.is_none() {
        return own.clone();
    }
    let mut r = CafeRecord::clone(own);
    if let Some(times) = busy {
        r.busy.iter_mut().for_each(|b| *b = (*b * times).min(1.0));
    }
    if let Some(minutes) = sit {
        r.sit_minutes = [minutes; 2];
    }
    match open {
        Some(true) => r.hours = [0.0, 24.0],
        Some(false) => r.hours = [24.0, 25.0], // no hour of the day
        None => {}
    }
    Arc::new(r)
}

/// Where the record stands: its frame starts at the middle of the glass, on the inside of the front wall.
pub(crate) fn placing(plan: &HousePlan, pose: &PlanPose) -> Placing {
    let origin = pose.to_world(0, [plan.front_width_m / 2.0, plan.exterior_wall_m, 0.0]);
    let into = pose.world_dir([0.0, 1.0, 0.0]);
    Placing { origin, into: [into[0], into[2]], mirrored: pose.mirror }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::venues::SmartSlotKind;

    #[test]
    fn the_guests_life_is_opt_in_and_the_last_switch_wins() {
        let a = |s: &[&str]| life_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--cafe-life"]) && !a(&["--cafe-life", "--no-cafe-life"]));
    }

    /// A shop is shut once its staff have gone, and until they are back; one not come upon yet says nothing.
    #[test]
    fn a_shop_is_shut_as_the_simulation_leaves_it() {
        let mut venues = eo_sim::venues::VenueRegistry::new();
        let record = &records().iter().find(|r| r.0 == "cafe-01").unwrap().1;
        let at = Placing { origin: [0.0; 3], into: [0.0, 1.0], mirrored: false };
        let id = venues.register(record.layout("test-shut", "cafe-01", &at));
        for (day, want) in [(Day::Unseen, false), (Day::Open, false), (Day::Closing(9.0), false), (Day::Shut, true), (Day::Unseen, true), (Day::Open, false)] {
            venues.get_mut(id).unwrap().counter.as_mut().unwrap().day = day;
            report(&venues);
            assert_eq!(shut("test-shut"), want, "{day:?}");
        }
        assert!(!shut("another"));
    }

    /// One shop's settings change that shop as it runs, and clearing them gives its record back.
    #[test]
    fn a_shops_settings_are_its_own() {
        let own = Arc::new(records().iter().find(|r| r.0 == "cafe-01").unwrap().1.clone());
        assert!(Arc::ptr_eq(&edited("a", &own), &own));
        house_settings::test_edit(r#"{"building/a": {"interior/shop.busy": 0.5, "interior/shop.sit_minutes": 3, "interior/shop.open": false}, "world": {"interior/shop.busy": 4}}"#);
        let (a, b) = (edited("a", &own), edited("b", &own));
        for h in 0..24 {
            assert!((a.busy[h] - own.busy[h] * 0.5).abs() < 1e-9);
            assert!((b.busy[h] - (own.busy[h] * 4.0).min(1.0)).abs() < 1e-9);
            assert!(!eo_data::places::PlaceKind::is_open_hours([a.hours[0] as f32, a.hours[1] as f32], h as f64));
        }
        assert_eq!((a.sit_minutes, b.sit_minutes, b.hours), ([3.0; 2], own.sit_minutes, own.hours));
        house_settings::test_edit("{}");
        assert!(Arc::ptr_eq(&edited("a", &own), &own));
    }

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
