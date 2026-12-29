//! (CM2 of Docs/CAR-MATERIALS-PLAN.md) The cars' finishes as records:
//! `eo-agents/data/car-finishes.json`, in the material library's shape
//! (eo-assets `material_record`, contract 6).
//!
//! - `car/finish/<name>`, the reference library's 164 instances, and
//!   `car/finish-extra/<name>`, seven more: what the roles bind (`SLOTS` maps each
//!   role to its default one). Colour (sRGB), roughness and metalness, and the detail
//!   by master: a paint's `finish` (1 metallic, 2 gloss, 3 pearl, 4 satin), glass and
//!   tint `absorption`, a rotor's `rings`, opaque `grain`, textile `weave`, emissive and
//!   additive `gain`, decal `coverage`, masked `open_area` (fractions, two decimals: the
//!   GPU row carries percent).
//! - `car/master/<master>` and `car/look/<topic>`: each master's shared look, the
//!   constants agents_draw.wgsl draws with (eo-render `car_records` sets them).
//!
//! A finish that is the same material on anything (chrome, tyre rubber, clear glass) says
//! `uses` and has its values from the shared table (`eo-assets/data/materials.json`). It
//! keeps its own id and place here: a cooked binding indexes them.
//!
//! Read once, at first use, through `eo_data::tables` (inside the build's folder the
//! checkout's file, else the binary's copy in eo-builtin). [`reload`] swaps in an edited
//! table after the same checks; it may change values, not which instances there are or
//! their order (a cooked binding indexes them). What reads the table after a reload
//! sees it (the car shader's constants when its pipelines are next built). An edit in the
//! running game goes through eo-assets `material_live` instead ([`join_live`]), which
//! `rebind` puts on the rows an already-cooked library bound. The live
//! preview reads a watched copy instead (eo-render `car_records`).

use super::{Instance, Master, SLOTS};
use anyhow::{Context, Result, anyhow, bail, ensure};
use eo_assets::material_record::{Record, RecordSet};
use std::sync::RwLock;

/// The table, under `native/`.
pub const PATH: &str = "eo-agents/data/car-finishes.json";

/// The other car record sets whose `wgsl` parameters set agents_draw.wgsl's constants
/// (eo-render `car_records`), besides this table: (the file's name, which is also its
/// live-preview module name, and its text as this run reads it). CM6's lamps
/// (`car-lamps.json`) and CM9's stickers (`car-decals.json`) join here as they merge.
/// A constant such a set names that the shader does not declare yet is left for its
/// step's shader pass; one it declares is set from the record, as the finishes' are,
/// and no constant may be set by two sets.
pub static SHADER_SETS: &[(&str, fn() -> &'static str)] = &[
    // (CM5) the glass by window position and body type (`car-glass.json`)
    ("car-glass.json", super::glass::text),
    // (CM6) the lamps' photometry: `AG_CAR_*_CD`, `AG_CAR_REAR_LENS_M2`, `AG_CAR_PLATE_LX`
    // (declared in agents_draw.wgsl's `--car-lamp-master` blocks only)
    ("car-lamps.json", crate::car_lamps::text),
    // (CM7) the wheels' rubber, bloom and brake discs, and the floating calipers: `AG_CM7_*`
    // (declared in agents_draw.wgsl's `--car-wheel-master` blocks only)
    ("car-wheels.json", super::treads::wheels_text),
    ("car-calipers.json", super::treads::calipers_text),
    // (CM9) the stickers: `AG_CAR_DECAL_*` (declared in car_decals.wgsl, appended with `--car-decals` alone)
    ("car-decals.json", || super::decals::CAR_DECALS),
    // (CM3) the age and dirt: `AG_WEAR_*` (declared in car_age.wgsl, appended with `--car-wear` alone)
    ("car-age.json", || super::wear::CAR_AGE),
    // (CM4, `--car-paint-master`) the layered paint's AG_CP_ constants
    ("car-paint.json", crate::car_paint::text),
    // the rain drops on paint (`AG_BEAD_*`), and the trains' station light levels (`AG_RAIL_*`, not car paint)
    ("car-beads.json", || include_str!("../../data/car-beads.json")),
    ("rail-levels.json", || include_str!("../../data/rail-levels.json")),
];

/// A checked table: its text, its records and the instances they give.
#[derive(Debug)]
pub struct Loaded {
    pub text: String,
    pub set: RecordSet,
    /// The 164 library instances, then the extras.
    pub catalog: Vec<Instance>,
    /// How many of `catalog` are library instances.
    pub library: usize,
}

static CURRENT: RwLock<Option<&'static Loaded>> = RwLock::new(None);

/// The table this run reads. For one that fails its checks the binary's own copy stands in
/// (eo-agents tests check that it passes), and so it does for the shared table when that is
/// what the finishes are refused for.
pub fn current() -> &'static Loaded {
    if let Some(l) = *CURRENT.read().unwrap_or_else(|e| e.into_inner()) {
        return l;
    }
    let mut w = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = *w {
        return l;
    }
    let read = || eo_data::tables::parsed("eo-agents/data/car-finishes.json", load);
    let read = read().or_else(|e| if eo_assets::material_record::shared_from_build(&e) { read() } else { Err(e) });
    let l: &'static Loaded = Box::leak(Box::new(read.unwrap_or_else(|e| panic!("car records ({PATH}): {e:#}"))));
    *w = Some(l);
    l
}

/// Check `text` and make it the table from now on. The instances must be the same, in
/// the same order, as the current table's: a reload changes values only.
pub fn reload(text: &str) -> Result<&'static Loaded> {
    let next = load(text)?;
    let now = current();
    let names = |l: &Loaded| l.catalog.iter().map(|i| (i.name, i.master)).collect::<Vec<_>>();
    ensure!(names(&next) == names(now), "a reload changes the records' values, not which instances there are or their order (restart for that)");
    let l: &'static Loaded = Box::leak(Box::new(next));
    *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = Some(l);
    Ok(l)
}

/// The text's records, checked: the shape's rules (eo-assets `RecordSet::check`), every
/// instance a whole record, and every role's default finish recorded.
pub fn load(text: &str) -> Result<Loaded> {
    let set = RecordSet::parse(text)?;
    ensure!(set.set == "car", "car records: the set is {:?}", set.set);
    let (catalog, count) = catalog_of(&set)?;
    Ok(Loaded { text: text.to_owned(), set, catalog, library: count })
}

/// The instances a set gives, checked as [`load`] checks them, and how many are the library's.
pub fn catalog_of(set: &RecordSet) -> Result<(Vec<Instance>, usize)> {
    let mut library = vec![];
    let mut extras = vec![];
    for r in &set.records {
        if r.id.starts_with("car/finish/") {
            library.push(instance(r).with_context(|| r.id.clone())?);
        } else if r.id.starts_with("car/finish-extra/") {
            extras.push(instance(r).with_context(|| r.id.clone())?);
        } else {
            ensure!(r.id.starts_with("car/master/") || r.id.starts_with("car/look/"), "{}: a car record is car/finish/, car/finish-extra/, car/master/ or car/look/", r.id);
        }
    }
    let count = library.len();
    let catalog: Vec<Instance> = library.into_iter().chain(extras).collect();
    let mut seen = std::collections::BTreeSet::new();
    for i in &catalog {
        ensure!(seen.insert(i.name), "car records: two finishes named {}", i.name);
    }
    ensure!(
        catalog[..count].iter().take(super::PAINT_COUNT).all(|i| i.master == Master::Paint)
            && catalog.iter().skip(super::PAINT_COUNT).all(|i| i.master != Master::Paint)
            && count >= super::PAINT_COUNT,
        "car records: the first {} library finishes are the paints, and only they",
        super::PAINT_COUNT
    );
    // The registry refuses a role with no record.
    let missing: Vec<String> = SLOTS
        .iter()
        .filter(|(_, default)| !catalog.iter().any(|i| i.name == *default))
        .map(|(role, default)| format!("{role} (its finish {default})"))
        .collect();
    ensure!(missing.is_empty(), "car records: no record for role {}", missing.join(", "));
    Ok((catalog, count))
}

/// The tables whose records the running game can edit (eo-assets `material_live`), by path
/// under `native/`: the finishes, and the look records eo-render `car_records` puts in its
/// live table.
pub const LIVE_SETS: &[&str] = &["car-glass.json", "car-wheels.json", "car-calipers.json", "car-paint.json"];

/// Put the cars' records and the shared ones in `store`, as this run read them. Again:
/// nothing changes.
pub fn join_live(store: &mut eo_assets::material_live::LiveRecords) -> Result<()> {
    store.add_shared()?;
    store.add(PATH, current().set.clone(), |s| catalog_of(s).map(|_| ()))?;
    for (name, text) in SHADER_SETS.iter().filter(|(n, _)| LIVE_SETS.contains(n)) {
        store.add(&format!("eo-agents/data/{name}"), RecordSet::parse(text())?, |_| Ok(()))?;
    }
    Ok(())
}

fn master(name: &str) -> Result<Master> {
    use Master::*;
    Ok(match name {
        "paint" => Paint,
        "glass" => Glass,
        "tint" => Tint,
        "rotor" => Rotor,
        "opaque" => Opaque,
        "textile" => Textile,
        "emissive" => Emissive,
        "decal" => Decal,
        "masked" => Masked,
        "additive" => Additive,
        other => bail!("unknown master {other:?}"),
    })
}

/// The detail parameter's name for a master.
pub fn detail_name(m: Master) -> &'static str {
    use Master::*;
    match m {
        Paint => "finish",
        Glass | Tint => "absorption",
        Rotor => "rings",
        Opaque => "grain",
        Textile => "weave",
        Emissive | Additive => "gain",
        Decal => "coverage",
        Masked => "open_area",
    }
}

/// `s`, kept for the process's life, once however often it is read again.
fn leak(s: &str) -> &'static str {
    static KEPT: std::sync::Mutex<std::collections::BTreeSet<&'static str>> = std::sync::Mutex::new(std::collections::BTreeSet::new());
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = kept.get(s) {
        return k;
    }
    let k: &'static str = Box::leak(s.to_owned().into_boxed_str());
    kept.insert(k);
    k
}

/// A fraction with two decimals as the percent the GPU row carries.
fn percent(r: &Record, key: &str, most: f64) -> Result<u8> {
    let v = r.param(key)?.number()?;
    let p = (v * 100.0).round();
    ensure!((v * 100.0 - p).abs() < 1e-6, "{key} {v}: two decimals (the GPU row carries percent)");
    ensure!((0.0..=most).contains(&p), "{key} {v}: 0 to {}", most / 100.0);
    Ok(p as u8)
}

fn instance(r: &Record) -> Result<Instance> {
    let m = master(&r.master)?;
    let name = r.id.rsplit('/').next().filter(|n| !n.is_empty()).ok_or_else(|| anyhow!("no name"))?;
    let detail = detail_name(m);
    for key in r.params.keys() {
        let surface = key == "surface" && m != Master::Paint;
        ensure!(surface || ["color", "roughness", "metalness", detail].contains(&key.as_str()), "a {} finish has color, roughness, metalness and {detail}, not {key}", r.master);
    }
    let surface = match r.params.get("surface") {
        None => "",
        Some(p) => match &p.value {
            eo_assets::material_record::Value::Text(t) if super::surfaces::NAMES.contains(&t.as_str()) => leak(t),
            v => bail!("surface {v:?}: one of {}", super::surfaces::NAMES.join(", ")),
        },
    };
    ensure!(r.wet.is_empty() && r.age.is_empty(), "a finish's wet and age are its master's (car/master/{})", r.master);
    let detail = if m == Master::Paint {
        let f = r.param("finish")?.number()?;
        ensure!(f.fract() == 0.0 && (1.0..=4.0).contains(&f), "finish {f}: 1 metallic, 2 gloss, 3 pearl, 4 satin");
        f as u8
    } else {
        percent(r, detail, 255.0)?
    };
    Ok(Instance {
        master: m,
        name: leak(name),
        color: leak(r.param("color")?.colour()?),
        roughness: percent(r, "roughness", 100.0)?,
        metalness: percent(r, "metalness", 100.0)?,
        detail,
        surface,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shipped() -> String {
        std::fs::read_to_string(eo_data::native_dir().join(PATH)).unwrap()
    }

    #[test]
    fn car_records_load_and_name_every_role() {
        let l = load(&shipped()).unwrap();
        assert_eq!(l.text, shipped());
        for (role, default) in SLOTS {
            assert!(l.catalog.iter().any(|i| i.name == default), "{role}");
        }
    }

    /// The shared materials the finishes use: each finish's values are the shared record's,
    /// and every surface in the shared table is used by one.
    #[test]
    fn car_records_take_shared_materials_by_id() {
        let l = load(&shipped()).unwrap();
        let shared = eo_assets::material_record::shared().unwrap();
        let mut used = std::collections::BTreeSet::new();
        for r in l.set.records.iter().filter(|r| r.uses.is_some()) {
            let s = shared.get(r.uses.as_ref().unwrap()).unwrap();
            assert_eq!(r.taken.len(), s.all().count(), "{} sets a value of its own", r.id);
            assert!(s.all().all(|(_, k, p)| r.params[k].value == p.value), "{}", r.id);
            used.insert(s.id.as_str());
        }
        assert_eq!(used.len(), 19);
        for s in shared.records.iter().filter(|s| s.params.contains_key("color")) {
            assert!(used.contains(s.id.as_str()), "{} is used by no finish", s.id);
        }
        let i = l.catalog.iter().find(|i| i.name == "chrome").unwrap();
        assert_eq!((i.color, i.roughness, i.metalness, i.detail), ("#D3D4D6", 15, 100, 0));
    }

    /// A role whose finish has no record is refused, by name; so are a finish with a
    /// parameter it cannot carry, and a value the GPU row cannot hold.
    #[test]
    fn car_records_refuse_a_role_with_no_record() {
        let text = shipped();
        let set: serde_json::Value = serde_json::from_str(&text).unwrap();
        let without = |id: &str| {
            let mut s = set.clone();
            s["records"].as_array_mut().unwrap().retain(|r| r["id"] != id);
            s.to_string()
        };
        let e = load(&without("car/finish/windscreen")).unwrap_err().to_string();
        assert!(e.contains("no record for role VehicleGlass (its finish windscreen)"), "{e}");
        let with = |id: &str, key: &str, value: serde_json::Value| {
            let mut s = set.clone();
            for r in s["records"].as_array_mut().unwrap() {
                if r["id"] == id {
                    r["params"][key] = value.clone();
                }
            }
            s.to_string()
        };
        for (key, value, says) in [
            ("gloss", serde_json::json!(0.5), "not gloss"),
            ("roughness", serde_json::json!(0.395), "two decimals"),
            ("metalness", serde_json::json!(1.2), "0 to 1"),
            ("color", serde_json::json!("red"), "#RRGGBB"),
        ] {
            let e = format!("{:#}", load(&with("car/finish/caliper", key, value)).unwrap_err());
            assert!(e.contains(says), "{key}: {e}");
        }
    }
}
