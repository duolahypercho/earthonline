//! (`--house-plans`) The live settings of a walk-in house's items and doors, `interior/item` and
//! `interior/door` (eo-data `scoped`). A thing is `<building record id>/<plan item id>`; a null
//! or unset value leaves the plan's own. With no edit anywhere a read costs one atomic load.
//!
//! Not reached: the block and drawn-area scopes (a house's ground point is not passed here), and
//! the front door the kit swings (`kit_doors`).

use anyhow::{Context, Result, ensure};
use eo_assets::material_live::LiveRecords;
use eo_assets::material_record::{Reach, Value};
use eo_data::scoped::{Here, Scope};
use eo_kit::house_plans::{HousePlan, Motion};

use crate::house_items::thing_name;

pub(crate) const ITEM: &str = "interior/item";
pub(crate) const DOOR: &str = "interior/door";

/// What the settings say of one item or lamp; None: as the plan has it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ItemEdit {
    pub at: [Option<f64>; 3],
    pub turn: Option<f64>,
    pub pitch: Option<f64>,
    pub roll: Option<f64>,
    pub open: Option<f64>,
    pub visible: Option<bool>,
    pub lamp_on: Option<bool>,
    pub lamp_intensity: Option<f64>,
    pub lamp_kelvin: Option<f64>,
}

impl ItemEdit {
    /// The set coordinates, over `at`.
    pub fn place(&self, at: &mut [f64; 3]) {
        for (v, set) in at.iter_mut().zip(self.at) {
            *v = set.unwrap_or(*v);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DoorEdit {
    pub open: Option<f64>,
    pub locked: Option<bool>,
}

/// 0 while nothing is set, else another number after each change.
#[cfg(not(test))]
pub(crate) fn revision() -> u64 {
    eo_assets::material_live::scoped_revision()
}

#[cfg(not(test))]
pub(crate) fn read<T>(f: impl FnOnce(&LiveRecords) -> T) -> Option<T> {
    crate::scoped_settings::store().ok().map(|s| f(&s))
}

// A test's edits are its thread's own: the process's store is every test's.
#[cfg(test)]
thread_local!(static TEST: std::cell::RefCell<LiveRecords> = Default::default());

#[cfg(test)]
pub(crate) fn revision() -> u64 {
    TEST.with(|s| s.borrow().scoped_revision())
}

#[cfg(test)]
pub(crate) fn read<T>(f: impl FnOnce(&LiveRecords) -> T) -> Option<T> {
    Some(TEST.with(|s| f(&s.borrow())))
}

/// Make `at` (scope to values) every edit this test's thread sees.
#[cfg(test)]
pub(crate) fn test_edit(at: &str) {
    TEST.with(|s| {
        let mut s = s.borrow_mut();
        s.add_settings().expect("settings");
        let at = serde_json::from_str(at).expect("edits");
        s.set_layer(eo_data::scoped::Layer { at, ..Default::default() }).expect("layer");
    });
}

/// Tell the editor that this run reads `record`.
pub(crate) fn drawn(record: &str) {
    match crate::scoped_settings::store() {
        Ok(mut s) => s.set_drawn(record),
        Err(e) => eprintln!("house settings: {e:#}"),
    }
}

/// An asset's id at `asset/<id>`: `items/<name>`.
pub(crate) fn asset_key(asset: &str) -> String {
    format!("items/{}", asset.strip_prefix("items/").unwrap_or(asset))
}

/// `setting` for the thing that goes by `ids`, the narrowest first: the first of them set as an
/// object wins, else what the asset, building and wider give.
fn value(s: &LiveRecords, setting: &str, building: &str, ids: &[&str], asset: Option<&str>) -> Option<Value> {
    let got = resolved(s, setting, building, ids, asset)?;
    (got.value != Value::Own).then_some(got.value)
}

pub(crate) fn resolved(s: &LiveRecords, setting: &str, building: &str, ids: &[&str], asset: Option<&str>) -> Option<eo_data::scoped::Final> {
    for (n, id) in ids.iter().enumerate() {
        let object = thing_name(building, id);
        let here = Here { object: Some(&object), asset, building: Some(building), ..crate::scoped_settings::in_city(s) };
        let got = s.resolve(setting, &here, &Value::Own).ok()?;
        let own = got.from.as_deref().and_then(|f| f.strip_prefix("object/")) == Some(object.as_str());
        if own || n + 1 == ids.len() {
            return Some(got);
        }
    }
    None
}

pub(crate) fn number(v: Option<Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => Some(n),
        _ => None,
    }
}

pub(crate) fn on(v: Option<Value>) -> Option<bool> {
    match v {
        Some(Value::Flag(f)) => Some(f),
        _ => None,
    }
}

/// An item's or lamp's edits in one building. An empty `building` (the slot's sizing) takes none.
pub(crate) fn item(building: &str, ids: &[&str], asset: Option<&str>) -> ItemEdit {
    if building.is_empty() || revision() == 0 {
        return ItemEdit::default();
    }
    let asset = asset.map(asset_key);
    read(|s| {
        let get = |name: &str| value(s, &format!("{ITEM}.{name}"), building, ids, asset.as_deref());
        ItemEdit {
            at: ["x", "y", "z"].map(|n| number(get(n))),
            turn: number(get("turn")),
            pitch: number(get("pitch")),
            roll: number(get("roll")),
            open: number(get("open")),
            visible: on(get("visible")),
            lamp_on: on(get("lamp_on")),
            lamp_intensity: number(get("lamp_intensity")),
            lamp_kelvin: number(get("lamp_colour")),
        }
    })
    .unwrap_or_default()
}

pub(crate) fn door(building: &str, part: &str) -> DoorEdit {
    if revision() == 0 {
        return DoorEdit::default();
    }
    read(|s| {
        let get = |name: &str| value(s, &format!("{DOOR}.{name}"), building, &[part], None);
        DoorEdit { open: number(get("open")), locked: on(get("locked")) }
    })
    .unwrap_or_default()
}

/// Whether `plan` has something that reads `name` for the id `id`.
fn reads(plan: &HousePlan, name: &str, id: &str) -> bool {
    let movable = |p: &&eo_kit::house_plans::PartSpec| !matches!(p.motion, Motion::Press { .. });
    if name.starts_with(DOOR) {
        return plan.parts.iter().any(|p| p.id == id && p.placement.is_none());
    }
    let placed = plan.placements.iter().any(|p| p.id == id);
    match name.rsplit('.').next().unwrap_or_default() {
        "open" => plan.parts.iter().filter(movable).any(|p| p.placement.as_deref().is_some_and(|at| at == id || p.id == id)),
        n if n.starts_with("lamp_") => plan.lamps.iter().any(|l| {
            let part = plan.parts.iter().find(|p| p.id == l.belongs_to);
            l.id == id || l.belongs_to == id || part.and_then(|p| p.placement.as_deref()) == Some(id)
        }),
        _ => placed,
    }
}

/// Refuse an `interior/...` edit at a scope nothing in `plans` would read. Other settings pass.
/// The building's own id is not checked: a house is known only once it is planned.
pub(crate) fn check_in(plans: &[HousePlan], scope: &str, name: &str) -> Result<()> {
    if !name.starts_with("interior/") {
        return Ok(());
    }
    match Scope::parse(scope)?.of {
        Some((Reach::Object, object)) => {
            let (_, id) = object.rsplit_once('/').with_context(|| format!("{scope}: a house's thing is object/<building id>/<plan item id>"))?;
            ensure!(plans.iter().any(|p| reads(p, name, id)), "{scope}: no house plan has a thing {id:?} that takes {name}");
        }
        Some((Reach::Asset, asset)) => {
            let used = |p: &HousePlan| p.placements.iter().any(|i| asset_key(&i.asset) == asset);
            ensure!(plans.iter().any(used), "{scope}: no house plan places that asset (items/<name>)");
        }
        _ => {}
    }
    Ok(())
}

/// [`check_in`] the plans of this run.
pub(crate) fn check(scope: &str, name: &str) -> Result<()> {
    check_in(eo_kit::house_plans::all(), scope, name)
}
