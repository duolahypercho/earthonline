//! Material records in the live editor: `material.<record id>` holds the fields an edit
//! changed (eo-assets `material_live`), null for none. The records' own checks decide what
//! is allowed; the renderer takes the changes at its next upload.
use super::*;
use eo_assets::material_live::{self, Fields, LiveRecords, Store};
use eo_assets::material_record::Record;
use std::path::PathBuf;

pub(super) const KEY: &str = "material.";
/// The field that writes the edits to a checkout's tables. It changes no scene value.
pub(super) const SAVE: &str = "material.save";
const PAGE: usize = 32;

fn store() -> Result<Store> {
    let mut s = material_live::store();
    if !s.sets().any(|(path, _)| path == eo_agents::automotive::records::PATH) {
        eo_agents::automotive::records::join_live(&mut s)?;
    }
    Ok(s)
}

/// Whether an edit to a field shows in this run, or why not.
fn reach(s: &Store, r: &Record, field: &str) -> &'static str {
    if s.is_drawn(&r.id) {
        "live"
    } else if s.is_shared(&r.id) {
        // It shows where a record that has this value from it does.
        let mut users = s.users(&r.id).filter(|u| u.taken.contains(field)).map(|u| reach(s, u, field)).peekable();
        let first = users.peek().copied().unwrap_or("launch only, nothing this run draws live uses it");
        if users.any(|how| how == "live") { "live" } else { first }
    } else if r.id.starts_with("car/finish") {
        // A car's body colour and coat are its own, not its paint record's.
        if r.master == "paint" && matches!(field, "color" | "finish") { "launch only, each car has its own body colour (object.<id>.color)" } else { "live" }
    } else if eo_render::car_records::is_live(&r.id, field) {
        "live"
    } else if eo_render::car_records::can_be_live(&r.id, field) {
        "launch only without --car-live-look"
    } else {
        "launch only"
    }
}

pub(super) fn parse(value: &Value) -> Result<Fields> {
    if value.is_null() {
        return Ok(Fields::new());
    }
    serde_json::from_value(value.clone()).context("give an object of fields, each a number, numbers or \"#RRGGBB\"")
}

/// `edit` over what `values` already holds for `key`: a null field goes back to the
/// table's value, and nothing left is null.
pub(super) fn merge(values: &Patch, key: &str, edit: &Value) -> Result<Value> {
    let Some(edit) = edit.as_object() else {
        ensure!(edit.is_null(), "{key} needs an object of fields, or null for the table's values");
        return Ok(Value::Null);
    };
    let mut all = values.get(key).and_then(Value::as_object).cloned().unwrap_or_default();
    for (field, value) in edit {
        if value.is_null() {
            all.remove(field);
        } else {
            all.insert(field.clone(), value.clone());
        }
    }
    Ok(if all.is_empty() { Value::Null } else { Value::Object(all) })
}

pub(super) fn check(key: &str, value: &Value) -> Result<()> {
    let id = &key[KEY.len()..];
    let fields = parse(value).with_context(|| key.to_owned())?;
    let s = store()?;
    s.check(id, &fields)?;
    let r = s.get(id).expect("checked");
    for field in fields.keys() {
        let how = reach(&s, r, field);
        ensure!(how == "live", "{id}.{field} is {how}");
    }
    Ok(())
}

pub(super) fn send(key: &str, value: &Value) {
    let done = parse(value).and_then(|f| store()?.replace(&key[KEY.len()..], &f));
    if let Err(e) = done {
        eprintln!("live materials: {key}: {e:#}");
    }
}

/// A record's fields with what an edit needs to know. `live`: whether an edit shows.
pub(super) fn values(r: &Record, edits: &Fields, live: impl Fn(&str) -> &'static str) -> serde_json::Map<String, Value> {
    material_live::fields(r)
        .map(|(name, p)| {
            let mut v = json!({"value": p.value, "live": live(&name)});
            if let Some(b) = p.bounds {
                v["bounds"] = json!(b);
            }
            if let Some(u) = &p.unit {
                v["unit"] = json!(u);
            }
            if edits.contains_key(&name) {
                v["edited"] = json!(true);
            }
            if r.taken.contains(&name) {
                v["shared"] = json!(true);
            }
            (name, v)
        })
        .collect()
}

fn describe(s: &Store, r: &Record) -> Value {
    let fields = values(r, &s.edits(&r.id), |name| reach(s, r, name));
    let mut out = json!({"field": format!("{KEY}{}", r.id), "master": r.master, "values": fields});
    if let Some(id) = &r.uses {
        out["uses"] = json!(id);
    }
    if s.is_shared(&r.id) {
        out["used_by"] = json!(s.users(&r.id).map(|u| &u.id).collect::<Vec<_>>());
    }
    out
}

/// The records under `prefix`, a page of them.
pub(super) fn page(prefix: &str, offset: usize) -> Result<Value> {
    let s = store()?;
    let all: Vec<&Record> = s.sets().flat_map(|(_, set)| &set.records).filter(|r| format!("{KEY}{}", r.id).starts_with(prefix)).collect();
    let start = offset.min(all.len());
    let end = (start + PAGE).min(all.len());
    let page: Vec<Value> = all[start..end].iter().map(|r| describe(&s, r)).collect();
    Ok(json!({"materials": page, "total": all.len(), "next": (end < all.len()).then_some(end)}))
}

/// What `earth_features` says: how to use the fields, and the records edited now. The
/// whole list is long; `page` gives it.
pub(super) fn features() -> Value {
    let s = match store() {
        Ok(s) => s,
        Err(e) => return json!({"unavailable": format!("{e:#}")}),
    };
    let sets: Vec<Value> = s.sets().map(|(path, set)| json!({"table": format!("native/{path}"), "records": set.records.len()})).collect();
    let edited: Vec<Value> = s.sets().flat_map(|(_, set)| &set.records).filter(|r| !s.edits(&r.id).is_empty()).map(|r| describe(&s, r)).collect();
    json!({
        "material.<record id>": "object of fields to change, e.g. material.car/finish/windscreen {\"roughness\":0.05}. A null field, or null for the record, goes back to the table's value. No compile.",
        "list": "earth_assets with prefix material. gives every record: its fields with value, bounds, unit and whether an edit shows in this run",
        "shared": "glass/, metal/, rubber/, paint/ and lamp/ records are for any car or building: an edit changes every record that uses it (earth_assets: uses, used_by; a value marked shared comes from there). An edit to such a value on the record that uses it makes it that record's own.",
        "finish": {
            "color": "\"#RRGGBB\" (sRGB)", "roughness": "0 to 1, steps of 0.01", "metalness": "0 to 1, steps of 0.01",
            "one more by master": "glass and tint absorption, rotor rings, opaque grain, textile weave, emissive and additive gain, decal coverage, masked open_area: 0 to 1, steps of 0.01",
        },
        "live_look": eo_render::car_records::live_look(),
        "look": "car/master, car/look, car/paint, car-glass, car/tyre and car/brake records (coat, flakes, glass transmission): live when the game was started with --car-live-look",
        "save": {SAVE: {"worktree": "absolute path of a registered checkout"}, "how": "the only change in an earth_apply; writes each edited value into the table of that checkout that defines it and nothing else. earth_preview lists them."},
        "sets": sets, "edited": edited, "unsaved": s.unsaved(),
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SaveTo {
    worktree: PathBuf,
}

/// Write the edits to the tables of the checkout `request` names (`preview`: only say what
/// would be written). `managed`: the engine's own checkout, which syncs overwrite.
pub(super) fn save(host: &std::path::Path, managed: &std::path::Path, request: &Patch, preview: bool) -> Result<Value> {
    save_records(&mut *store()?, SAVE, host, managed, request, preview)
}

/// [`save`] for any records: `key` is their save field.
pub(super) fn save_records(s: &mut LiveRecords, key: &str, host: &std::path::Path, managed: &std::path::Path, request: &Patch, preview: bool) -> Result<Value> {
    ensure!(request.len() == 1, "{key} is a change of its own");
    let to: SaveTo = serde_json::from_value(request[key].clone()).with_context(|| format!("{key} needs {{\"worktree\": \"/absolute/path\"}}"))?;
    let root = hot::trusted_root(host, &to.worktree)?;
    ensure!(
        managed.canonicalize().ok().is_none_or(|m| !root.starts_with(m)),
        "that is the engine's managed checkout, which the next sync replaces: name the worktree that owns the records"
    );
    for (path, _) in s.sets() {
        hot::file(&root, &format!("native/{path}"))?;
    }
    if preview {
        return Ok(json!({"valid": true, "would_save": s.unsaved(), "worktree": root}));
    }
    let saved = s.save(&root.join("native"))?;
    for t in &saved {
        eprintln!("live records: saved {} to {}", t.fields.join(", "), t.path.display());
    }
    Ok(json!({"saved": saved.iter().map(|t| json!({"file": t.path, "fields": t.fields})).collect::<Vec<_>>()}))
}

/// The last edit's upload, until the frame it is drawn in has been presented.
pub(super) struct Upload {
    pub written: eo_render::materials_live::Written,
    pub pipelines: usize,
}

impl Upload {
    pub fn finish(self) -> Value {
        let built = eo_render::pipeline_threads::built().saturating_sub(self.pipelines);
        let n = self.written;
        eprintln!("live materials: {} finish rows and {} look rows written, {built} pipelines built", n.rows, n.look_rows);
        json!({"rows_written": n.rows, "look_rows_written": n.look_rows, "pipelines_built": built})
    }
}
