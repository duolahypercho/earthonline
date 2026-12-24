//! (`--enterable-houses`) A shop's street door. The shop ground floor already hangs a glazed leaf
//! in its entrance (eo-kit `shop_ground`), but a building with flats over the shop has the flats'
//! door too, and `doors::front_door` takes whichever comes first. This asks for the shop's, and,
//! where the city records which shops a building has, for the door of the shop the plan is.

use eo_kit::classify::ShopUnit;
use eo_kit::clutter::sign_family;
use eo_kit::doors::{FrontDoor, front_door};
use eo_kit::elevation::{Part, Plan};
use eo_kit::house_plans::{EntryDoor, HousePlan};
use eo_kit::pipeline::Planned;
use eo_kit::shop_ground::{SHOP_DETAIL_KIND, SHOP_GLASS_SLOTS};
use std::sync::OnceLock;

/// How far a recorded unit may stand off a wall and still be a shop in it (m): the kit's own
/// reach when it letters the units' signs (eo-kit `shop_ground::assign_shop_identities`).
const UNIT_OFF_WALL_M: f64 = 2.5;

/// What a walk-in shop is, from `"trade"` in the record beside its plan
/// (`public/data/<place>/<plan id>.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct Trade {
    /// The recorded units that are this trade: a category (`cafe`), or one with its subtype
    /// (`retail:bakery`), as `ShopUnit` has them.
    pub recorded_as: Vec<String>,
    /// The word its sign is lettered from (eo-kit `clutter::sign_family`).
    pub sign: String,
}

impl Trade {
    fn parse(record: &serde_json::Value) -> Option<Self> {
        let t = record.get("trade")?;
        let recorded_as = t.get("recorded_as")?.as_array()?.iter().filter_map(|v| v.as_str().map(String::from)).collect();
        Some(Self { recorded_as, sign: t.get("sign")?.as_str()?.to_string() })
    }

    fn is(&self, unit: &ShopUnit) -> bool {
        self.recorded_as.iter().any(|t| *t == unit.category || t.split_once(':') == Some((&*unit.category, &*unit.subtype)))
    }
}

/// The trade of the shop plan `id`, or None for a plan without a record of one.
pub fn trade(id: &str) -> Option<&'static Trade> {
    static TRADES: OnceLock<Vec<(&'static str, Trade)>> = OnceLock::new();
    let trades = TRADES.get_or_init(|| {
        let files = eo_kit::house_plans::files();
        let record = |id: &str| files.iter().find_map(|f| std::fs::read(f.with_file_name(format!("{id}.json"))).ok());
        let shops = eo_kit::house_plans::all().iter().filter(|p| p.entry_door() == EntryDoor::Shop);
        shops.filter_map(|p| Some((p.id.as_str(), Trade::parse(&serde_json::from_slice(&record(&p.id)?).ok()?)?))).collect()
    });
    trades.iter().find(|t| t.0 == id).map(|t| &t.1)
}

/// The walk-in shop in play that goes into this building.
fn shop_plan(planned: &Planned) -> Option<&'static HousePlan> {
    let kind = &planned.classified;
    crate::enterable_plans::fixed_plans().into_iter().find(|p| p.entry_door() == EntryDoor::Shop && p.goes_into(kind.archetype, &kind.record_id))
}

/// The street door a walk-in building is entered by: its front door, or its shop's when a plan
/// in play that goes into this building asks for that one (`needs.entry`).
pub fn street_door(planned: &Planned) -> Option<FrontDoor> {
    walk_in_door(planned).or_else(|| front_door(&planned.plan))
}

/// The door the walk-in shop in play is entered by, or None for a building without one.
pub fn walk_in_door(planned: &Planned) -> Option<FrontDoor> {
    door_for(shop_plan(planned)?, planned)
}

/// The shop door the plan `hp` goes in behind: the nearest to where a unit of its own trade is
/// recorded, on that unit's wall, if the plan fits there. A building with no such unit, no shop
/// door in the unit's wall or no room behind one gives its first shop door.
pub fn door_for(hp: &'static HousePlan, planned: &Planned) -> Option<FrontDoor> {
    let units: Vec<&ShopUnit> = trade(&hp.id).map_or_else(Vec::new, |t| planned.classified.shop_units.iter().filter(|u| t.is(u)).collect());
    let doors: Vec<FrontDoor> = if units.is_empty() { vec![] } else { shop_doors(&planned.plan).collect() };
    let own = nearest_to(&doors, &units).into_iter().find(|d| crate::enterable_plans::fits_behind(hp, planned, d)).cloned();
    own.or_else(|| shopfront_door(&planned.plan))
}

/// The doors in the walls the units stand in, the nearest to its unit first.
pub fn nearest_to<'a>(doors: &'a [FrontDoor], units: &[&ShopUnit]) -> Vec<&'a FrontDoor> {
    let off = |d: &FrontDoor| {
        let (b, middle) = (d.basis, (d.s0 + d.s1) / 2.0);
        let from = |u: &&ShopUnit| {
            let (dx, dz) = (u.x - b.origin[0], u.z - b.origin[1]);
            let (along, out) = (dx * b.u[0] + dz * b.u[1], (dx * b.n[0] + dz * b.n[1]).abs());
            (out <= UNIT_OFF_WALL_M).then(|| (along - middle).abs() + out)
        };
        units.iter().filter_map(from).min_by(f64::total_cmp)
    };
    let mut near: Vec<(f64, &FrontDoor)> = doors.iter().filter_map(|d| Some((off(d)?, d))).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.into_iter().map(|d| d.1).collect()
}

/// Letters the sign over the walk-in shop's door for the shop that is inside, where the kit gave
/// that front another trade: it letters each recorded unit over the nearest free front, and a
/// front without one by a draw. Call it before the building is cooked.
pub fn letter_sign(planned: &mut Planned) {
    if !crate::kit::enterable_houses() {
        return;
    }
    let Some(hp) = shop_plan(planned) else { return };
    if let (Some(trade), Some(door)) = (trade(&hp.id), door_for(hp, planned)) {
        letter(&mut planned.plan, &door, &trade.sign);
    }
}

/// Puts `word` on the sign band over `door` and on the shop front under that band, unless the
/// band already names a trade `word` covers.
pub fn letter(plan: &mut Plan, door: &FrontDoor, word: &str) {
    let middle = (door.s0 + door.s1) / 2.0;
    let gap = |p: &Part| (p.s0 - middle).max(middle - p.s1).max(0.0);
    // a door at the end of its shop stands just outside the glass its band is as wide as
    let bands = plan.parts.iter_mut().filter(|p| p.kind == "signband" && p.edge == door.edge && gap(p) <= door.s1 - door.s0);
    let Some(band) = bands.min_by(|a, b| gap(a).total_cmp(&gap(b))) else { return };
    let trade = sign_family(Some(word), "");
    let says = band.meta.get("text").and_then(|t| t.as_str());
    if says.is_some_and(|t| sign_family(Some(t), "").iter().all(|phrase| trade.contains(phrase))) {
        return;
    }
    let (s0, s1) = (band.s0, band.s1);
    if let Some(meta) = band.meta.as_object_mut() {
        meta.insert("text".into(), word.into());
    }
    for bay in plan.extra.get_mut("shopBays").and_then(|b| b.as_array_mut()).into_iter().flatten().filter_map(|b| b.as_object_mut()) {
        let at = |k: &str| bay.get(k).and_then(|v| v.as_f64());
        if at("edge") == door.edge.map(|e| e as f64) && at("s0").is_some_and(|s| s >= s0 - 0.01) && at("s1").is_some_and(|s| s <= s1 + 0.01) {
            bay.insert("text".into(), word.into());
        }
    }
}

fn shop_leaf(p: &Part) -> bool {
    p.kind == "door-leaf" && SHOP_GLASS_SLOTS.contains(&p.slot.as_str()) && p.meta.get("hinge").is_some()
}

/// The doors of the shops on the plan's ground floor, in the plan's order.
/// A double door swings as one leaf, as every other door here.
pub fn shop_doors(plan: &Plan) -> impl Iterator<Item = FrontDoor> {
    let mut apertures: Vec<&str> = vec![];
    for a in plan.parts.iter().filter(|p| shop_leaf(p)).filter_map(|p| p.meta.get("aperture")?.as_str()) {
        if !apertures.contains(&a) {
            apertures.push(a);
        }
    }
    apertures.into_iter().filter_map(move |aperture| {
        let of_door = |p: &&Part| p.meta.get("aperture").and_then(|a| a.as_str()) == Some(aperture);
        let mut only = Plan::empty();
        only.parts = plan.parts.iter().filter(|p| if p.kind == "door-leaf" { of_door(p) } else { matches!(p.kind.as_str(), "door-frame" | "stoop-step") }).cloned().collect();
        only.stoop_parts = plan.stoop_parts.clone();
        front_door(&only)
    })
}

/// The first shop's door, or None for a building without one.
pub fn shopfront_door(plan: &Plan) -> Option<FrontDoor> {
    shop_doors(plan).next()
}

/// Whether `p` swings with `door`: its leaf, and the pull and kick plate a shop's has on it.
pub fn swings_with(door: &FrontDoor, p: &Part) -> bool {
    let on_leaf = p.edge == door.edge && p.s0 >= door.s0 - 0.02 && p.s1 <= door.s1 + 0.02 && p.y0 >= door.y0 - 0.02 && p.y1 <= door.y1 + 0.02;
    door.is_door_part(p) || (on_leaf && p.kind == SHOP_DETAIL_KIND && matches!(p.meta.get("part").and_then(|v| v.as_str()), Some("door-pull" | "door-kick")))
}
