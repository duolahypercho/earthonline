//! (`--inventory-trees`, eo-app; opt-in in every mode until its play-look captures and
//! bench are taken, `--no-inventory-trees` and `--no-street-trees` restore the list as
//! exported) The trees of the current
//! DataSF Street Tree List (eo-data `tree_sizes`, `public/data/sf/sf-tree-sizes.json.gz`)
//! that the game's list (`props-js.json.gz` `trees`, exported 2026-10-20 by the earlier
//! browser version) does not carry, appended to it.
//!
//! A record is missing when no list tree stands within `tree_survey::JOIN_M` of its
//! point. On the files shipped that is 6,471 of 136,595 records: 1,389 New Zealand
//! cabbage trees (Cordyline australis, every one the export skipped by name), and about
//! 5,000 trees planted 2023-2026 with a recorded trunk of 3 in or less (the export skipped
//! 5,038 rows as "sapling"; its rule is not in this repository, so that these are those
//! rows is INFERRED from their planting dates and trunks), among them the European
//! hornbeam on Valencia Street between 20th and 21st (DataSF 235591, planted 2025-06-12).
//!
//! An appended tree stands at its record's point, and is a list tree in every other way:
//! - its form and genus class are those most list trees of its raw species name have (the
//!   export's own classification, read off the list's join to the records), else of its
//!   genus (the first word of the name), else the list's defaults: form "tall"
//!   (`trees::record`), the genus class named as its genus where the list has one, else
//!   "other";
//! - its crown and height are those the Urban Tree Database allometry gives for its
//!   recorded trunk (`TreeSizes::size`), else none (the walk's own size).
//!
//! Left out, as the export left them:
//! - a name the export skipped in whole: a `source.skipped` key whose count is at least the
//!   records named with it now (Cordyline australis: 1,438 skipped, 1,438 records). A key
//!   counting a few of a taxon's many records ("Agonis flexuosa": 2 of 941) skipped rows,
//!   not the taxon, and leaves the rest in. The key `unknown` names the records whose
//!   scientific name is blank (`::` and `:: To Be Determine`: 17 and 67 records, the 84 it
//!   counts); every other key, the names that begin with it;
//! - a name with no list precedent whose species-table row draws as no street form
//!   (`arbor::species::SpeciesTable::street_form`: a palm row), or that is not in the
//!   table: no model draws it.
//!
//! The appended trees follow the export's, so every list id stays as it was
//! (`TreeSurvey::exported` is the first appended id). The furniture walk seats them by the
//! same tests as any list tree, each side's after the export's own, so no listed tree loses
//! its seat to one; `tree_survey` joins them to their own records, and the far cards
//! (eo-render `hlod_trees::street_trees_with`) read the same list.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use eo_data::tree_sizes::TreeSizes;

use crate::data::TreeSurvey;
use crate::tree_survey::JOIN_M;

static ON: AtomicBool = AtomicBool::new(false);

/// Set before any `JsProps::load` (eo-app `load_world`, from `--inventory-trees`).
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What [`append`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Appended {
    /// The list's trees before.
    pub listed: usize,
    /// The records no list tree stands within `JOIN_M` of.
    pub missing: usize,
    /// Of those, appended.
    pub appended: usize,
    /// Of those, left out: a name the export skipped in whole.
    pub export_skipped: usize,
    /// Of those, left out: a name with no list precedent and no street form.
    pub no_model: usize,
}

/// The list's columns (`trees::record`): x, z (dm), form, crown (dm), height (dm), genus class.
const COLUMNS: usize = 6;

/// The grid the list's points are indexed on (m): any size of at least `JOIN_M` finds every
/// list tree within `JOIN_M` among a cell and its eight neighbours.
const CELL_M: f64 = 4.0;

/// The export's `source.skipped` key for the records it could not name.
pub const UNKNOWN_KEY: &str = "unknown";

/// Whether the export's `source.skipped` key `key` names the record named `name` (the
/// inventory's "Scientific :: Common"): `unknown` a blank scientific name (`::`,
/// `:: To Be Determine`), any other key the names that begin with it.
pub fn skip_key_names(key: &str, name: &str) -> bool {
    if key == UNKNOWN_KEY {
        return name.split_once("::").is_some_and(|(sci, _)| sci.trim().is_empty());
    }
    name.starts_with(key)
}

/// The keys the export skipped in whole: each `source.skipped` key whose count is at least
/// the records of `table` it names (`skip_key_names`).
pub fn skipped_in_whole(list: &TreeSurvey, table: &TreeSizes) -> Vec<String> {
    let Some(skipped) = list.source.get("skipped").and_then(|s| s.as_object()) else {
        return vec![];
    };
    let mut named = vec![0usize; table.species.len()];
    for r in &table.trees {
        named[r.species as usize] += 1;
    }
    skipped
        .iter()
        .filter_map(|(key, n)| {
            let records: usize = table.species.iter().zip(&named).filter(|(s, _)| skip_key_names(key, s)).map(|(_, c)| c).sum();
            (records > 0 && n.as_u64().is_some_and(|n| n as usize >= records)).then(|| key.clone())
        })
        .collect()
}

/// Append the records of `table` no tree of `list` stands within `JOIN_M` of (city data
/// metres, before the ground-plan scale: the list as packed).
pub fn append(list: &mut TreeSurvey, table: &TreeSizes) -> Appended {
    let st = list.stride;
    let listed = if st > 0 { list.data.len() / st } else { 0 };
    let mut out = Appended { listed, ..Default::default() };
    if st < COLUMNS {
        return out;
    }
    let skipped = skipped_in_whole(list, table);
    let cell = |x: f64, z: f64| ((x / CELL_M).floor() as i32, (z / CELL_M).floor() as i32);
    let mut cells: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
    // the export's form and genus class per raw species name and per genus, counted over the
    // list trees joined to a record (as `tree_survey` joins them).
    let mut by_name: HashMap<u32, HashMap<(i32, i32), usize>> = HashMap::new();
    let mut by_genus: HashMap<String, HashMap<(i32, i32), usize>> = HashMap::new();
    for i in 0..listed {
        let o = i * st;
        let (x, z) = (list.data[o] as f64 / 10.0, list.data[o + 1] as f64 / 10.0);
        cells.entry(cell(x, z)).or_default().push([x, z]);
        if let Some(k) = table.nearest(x, z, JOIN_M) {
            let class = (list.data[o + 2], list.data[o + 5]);
            *by_name.entry(table.trees[k].species).or_default().entry(class).or_default() += 1;
            *by_genus.entry(table.genus(k).to_string()).or_default().entry(class).or_default() += 1;
        }
    }
    // the most common class, the lower index first among equals (a stable choice).
    let most = |m: &HashMap<(i32, i32), usize>| m.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))).map(|(c, _)| *c);
    let tall = list.forms.iter().position(|f| f == "tall").unwrap_or(0) as i32;
    let other = list.species.iter().position(|g| g == "other").unwrap_or(0) as i32;
    let species = crate::arbor::species::SpeciesTable::get().ok();
    for (k, r) in table.trees.iter().enumerate() {
        let (cx, cz) = cell(r.x, r.z);
        let listed_near = (cx - 1..=cx + 1).any(|gx| (cz - 1..=cz + 1).any(|gz| cells.get(&(gx, gz)).is_some_and(|v| v.iter().any(|p| (p[0] - r.x).hypot(p[1] - r.z) <= JOIN_M))));
        if listed_near {
            continue;
        }
        out.missing += 1;
        let raw = table.species.get(r.species as usize).map(|s| s.as_str()).unwrap_or("");
        if skipped.iter().any(|key| skip_key_names(key, raw)) {
            out.export_skipped += 1;
            continue;
        }
        let genus = table.genus(k);
        let precedent = by_name.get(&r.species).and_then(most).or_else(|| by_genus.get(genus).and_then(most));
        let (form, class) = match precedent {
            Some(c) => c,
            None => {
                if species.is_none_or(|t| t.street_form(raw).is_none()) {
                    out.no_model += 1;
                    continue;
                }
                (tall, list.species.iter().position(|g| g == genus).map_or(other, |i| i as i32))
            }
        };
        let (crown, height) = table.size(k).map_or((0, 0), |(c, h)| ((c * 10.0).round() as i32, (h * 10.0).round() as i32));
        list.data.extend_from_slice(&[(r.x * 10.0).round() as i32, (r.z * 10.0).round() as i32, form, crown, height, class]);
        // a stride wider than the columns read: the rest zero.
        list.data.extend(std::iter::repeat_n(0, st - COLUMNS));
        out.appended += 1;
    }
    list.exported = Some(listed);
    out
}

/// [`append`] with the shipped records (`tree_survey::shared_records`), to the list compiled into
/// the crate (`JsProps::load`, before its ground-plan scale). The rows are worked out once
/// a process and copied onto every later load; the first call reports what was done and
/// what it took (reading the records, and appending).
pub fn apply(list: &mut TreeSurvey) -> anyhow::Result<Appended> {
    static ROWS: std::sync::OnceLock<Result<(Vec<i32>, Appended), String>> = std::sync::OnceLock::new();
    let (rows, a) = ROWS
        .get_or_init(|| {
            let t0 = std::time::Instant::now();
            // (read once a process, shared with the ground plants' kerb sites)
            let table = crate::tree_survey::shared_records()?;
            let t1 = std::time::Instant::now();
            let before = list.data.len();
            let mut probe = list.clone();
            let a = append(&mut probe, table);
            eprintln!(
                "inventory trees: {} of {} records have no list tree within {JOIN_M} m; {} appended to the {} list trees, {} left out as the export skipped their name, {} with no street model; records read {:.0} ms, appended {:.0} ms",
                a.missing,
                table.trees.len(),
                a.appended,
                a.listed,
                a.export_skipped,
                a.no_model,
                (t1 - t0).as_secs_f64() * 1e3,
                t1.elapsed().as_secs_f64() * 1e3
            );
            Ok((probe.data.split_off(before), a))
        })
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    anyhow::ensure!(list.data.len() == a.listed * list.stride, "inventory trees: the list is not the export's ({} values, {} expected)", list.data.len(), a.listed * list.stride);
    list.data.extend_from_slice(rows);
    list.exported = Some(a.listed);
    Ok(*a)
}
