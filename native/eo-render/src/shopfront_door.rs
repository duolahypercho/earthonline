//! (`--enterable-houses`) A shop's street door. The shop ground floor already hangs a glazed leaf
//! in its entrance (eo-kit `shop_ground`), but a building with flats over the shop has the flats'
//! door too, and `doors::front_door` takes whichever comes first. This asks for the shop's.

use eo_kit::doors::{FrontDoor, front_door};
use eo_kit::elevation::{Part, Plan};
use eo_kit::shop_ground::{SHOP_DETAIL_KIND, SHOP_GLASS_SLOTS};

/// The street door the kit opens: the shop's in a building a shop's plan goes into, else the
/// building's front door as before.
pub fn street_door(planned: &eo_kit::pipeline::Planned) -> Option<FrontDoor> {
    let c = &planned.classified;
    let shop = crate::enterable_plans::fixed_plans().iter().any(|p| p.needs.is_some() && p.levels[0].rooms.iter().any(|r| r.kind == "shop") && p.goes_into(&c.archetype, &c.record_id));
    shop.then(|| shopfront_door(&planned.plan)).flatten().or_else(|| front_door(&planned.plan))
}

/// Hangs the street door from its other side, for a plan fitted mirrored.
pub fn hang_from_other_side(planned: &mut eo_kit::pipeline::Planned) {
    let Some(door) = street_door(planned) else { return };
    if front_door(&planned.plan).is_some_and(|f| f.aperture == door.aperture && f.edge == door.edge) {
        return eo_kit::doors::hang_from_other_side(&mut planned.plan);
    }
    let across = door.s0 + door.s1;
    for p in planned.plan.parts.iter_mut().filter(|p| swings_with(&door, p)) {
        (p.s0, p.s1) = (across - p.s1, across - p.s0);
        if let Some(s) = p.meta.get_mut("hinge").and_then(|h| h.get_mut("s"))
            && let Some(at) = s.as_f64()
        {
            *s = (across - at).into();
        }
    }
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
