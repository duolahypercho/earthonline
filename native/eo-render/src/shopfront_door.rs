//! (`--enterable-houses`) A shop's street door. The shop ground floor already hangs a glazed leaf
//! in its entrance (eo-kit `shop_ground`), but a building with flats over the shop has the flats'
//! door too, and `doors::front_door` takes whichever comes first. This asks for the shop's.

use eo_kit::doors::{FrontDoor, front_door};
use eo_kit::elevation::{Part, Plan};
use eo_kit::house_plans::EntryDoor;
use eo_kit::pipeline::Planned;
use eo_kit::shop_ground::{SHOP_DETAIL_KIND, SHOP_GLASS_SLOTS};

/// The street door a walk-in building is entered by: its front door, or its shop's when a plan
/// in play that goes into this building asks for that one (`needs.entry`).
pub fn street_door(planned: &Planned) -> Option<FrontDoor> {
    let kind = &planned.classified;
    let by_shop = crate::enterable_plans::fixed_plans().iter().any(|p| p.entry_door() == EntryDoor::Shop && p.goes_into(kind.archetype, &kind.record_id));
    by_shop.then(|| shopfront_door(&planned.plan)).flatten().or_else(|| front_door(&planned.plan))
}

fn shop_leaf(p: &Part) -> bool {
    p.kind == "door-leaf" && SHOP_GLASS_SLOTS.contains(&p.slot.as_str()) && p.meta.get("hinge").is_some()
}

/// The door of the shop on the plan's ground floor, or None for a building without one.
/// A double door swings as one leaf, as every other door here.
pub fn shopfront_door(plan: &Plan) -> Option<FrontDoor> {
    let aperture = plan.parts.iter().find(|p| shop_leaf(p))?.meta.get("aperture")?.as_str()?;
    let of_door = |p: &&Part| p.meta.get("aperture").and_then(|a| a.as_str()) == Some(aperture);
    let mut only = Plan::empty();
    only.parts = plan.parts.iter().filter(|p| if p.kind == "door-leaf" { of_door(p) } else { matches!(p.kind.as_str(), "door-frame" | "stoop-step") }).cloned().collect();
    only.stoop_parts = plan.stoop_parts.clone();
    front_door(&only)
}

/// Whether `p` swings with `door`: its leaf, and the pull and kick plate a shop's has on it.
pub fn swings_with(door: &FrontDoor, p: &Part) -> bool {
    let on_leaf = p.edge == door.edge && p.s0 >= door.s0 - 0.02 && p.s1 <= door.s1 + 0.02 && p.y0 >= door.y0 - 0.02 && p.y1 <= door.y1 + 0.02;
    door.is_door_part(p) || (on_leaf && p.kind == SHOP_DETAIL_KIND && matches!(p.meta.get("part").and_then(|v| v.as_str()), Some("door-pull" | "door-kick")))
}
