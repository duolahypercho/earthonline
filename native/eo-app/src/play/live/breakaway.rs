//! What street furniture gives way to a car, in the live editor: `breakaway.<name>` holds the
//! numbers an edit changed for that kind of prop anywhere (eo-player `breakaway`), null for none.
//! `breakaway.all` is what every hit shares. The next hit uses them.
use super::materials::{parse, save_records};
use super::*;
use eo_player::breakaway as table;

pub(super) const KEY: &str = "breakaway.";
/// The field that writes the edits to a checkout's table. It changes no scene value.
pub(super) const SAVE: &str = "breakaway.save";

fn id(key: &str) -> String {
    match &key[KEY.len()..] {
        "all" => "breakaway/all".to_owned(),
        kind => format!("prop/{kind}"),
    }
}

fn key(id: &str) -> String {
    format!("{KEY}{}", id.split_once('/').map_or(id, |(_, name)| name))
}

pub(super) fn check(key: &str, value: &Value) -> Result<()> {
    table::records().check(&id(key), &parse(value).with_context(|| key.to_owned())?)
}

pub(super) fn send(key: &str, value: &Value) {
    match parse(value).and_then(|f| table::replace(&id(key), &f)) {
        Ok(_) => eprintln!("live breakaway: {key} = {value}, table revision {}", table::table_revision()),
        Err(e) => eprintln!("live breakaway: {key}: {e:#}"),
    }
}

pub(super) fn page(prefix: &str, offset: usize) -> Result<Value> {
    vehicles::page_of(&table::records(), key, "props", prefix, offset)
}

/// What `earth_features` says.
pub(super) fn features() -> Value {
    let s = table::records();
    let records = || s.sets().flat_map(|(_, set)| &set.records);
    json!({
        "breakaway.<name>": "object of numbers to change for one kind of street furniture, e.g. breakaway.wasteBin {\"force_n\":20000,\"mass_kg\":90}. A null number, or null for the kind, goes back to the table's value. The next hit uses it; what is loose already keeps its mass.",
        "names": records().map(|r| key(&r.id)).collect::<Vec<_>>(),
        "holds": records().filter(|r| r.master == "holds").map(|r| key(&r.id)).collect::<Vec<_>>(),
        "list": "earth_assets with prefix breakaway.wasteBin gives that kind's numbers: value, bounds, unit and source",
        "on": table::breakaway_props(), "needs": "a game started with --breakaway-props",
        "save": {SAVE: {"worktree": "absolute path of a registered checkout"}, "how": "the only change in an earth_apply; writes each edited value into native/eo-player/data/breakaway.json of that checkout"},
        "revision": table::table_revision(), "unsaved": s.unsaved(),
    })
}

pub(super) fn save(host: &std::path::Path, managed: &std::path::Path, request: &Patch, preview: bool) -> Result<Value> {
    save_records(&mut table::records(), SAVE, host, managed, request, preview)
}
