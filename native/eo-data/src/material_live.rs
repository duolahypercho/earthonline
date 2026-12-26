//! The material records a running game may change: one store for every record set
//! (`material_record`), whoever draws it. Nothing here knows about cars, buildings or
//! the GPU.
//!
//! A set joins with [`LiveRecords::add`]: its table as this run read it, where that table
//! lives under `native/`, and its owner's own check. A record's id is its address, in
//! every set at once. An editor calls [`LiveRecords::set`] or [`LiveRecords::replace`]; a
//! renderer keeps the revision it last drew and asks [`LiveRecords::changed_since`] for
//! the ids to upload.
//!
//! Records that use a shared one (`material_record`, `uses`) follow it: an edit to
//! `metal/chrome` changes every record that has the value from there, in every set, and each
//! of them counts as changed. An edit to a value a record has from the shared one makes that
//! value its own from then on, and is saved into its own table. The same goes for a record
//! that uses one of its own set.
//!
//! An edit changes a parameter's value only. Its bounds, unit, shader constant, note and
//! source stay the record's, and the edited record passes the same checks as at start-up.
//! Nothing reaches a disk until [`LiveRecords::save`], which writes the changed values
//! into the text of the table that defines them, under the folder the caller names, and
//! leaves every other byte of it alone.
//!
//! A parameter that names scopes is a live setting (`scoped`): it is set at a scope, not on its
//! record, and the store holds those edits too ([`LiveRecords::set_layer`]). Its owner calls
//! [`LiveRecords::set_drawn`] for the record, compares [`scoped_revision`] each frame, and asks
//! [`LiveRecords::resolve`] for the value of each thing it places or that an edit may reach.

use crate::material_record::{Param, Record, RecordSet, SHARED, Value, field_name, shared};
use crate::scoped::{Final, Find, Here, Layer, Scoped};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Values by field: a parameter of `params` by its name, one of `wet` or `age` as `wet.<name>`
/// or `age.<name>`.
pub type Fields = BTreeMap<String, Value>;

/// The owner's rules for its set, beyond `RecordSet::check`.
pub type Check = fn(&RecordSet) -> Result<()>;

/// The live settings' table, under `native/`.
pub const SETTINGS: &str = "eo-assets/data/settings.json";

/// How many edits [`LiveRecords::undo`] can take back.
const HISTORY: usize = 256;

struct Set {
    /// The table's path under `native/`.
    path: String,
    /// The table as this run read it.
    base: RecordSet,
    now: RecordSet,
    check: Check,
    /// What `save` last left in the table, where that differs from `base`: a value, or none
    /// where the record has it from the shared one.
    saved: BTreeMap<(String, String), Option<Value>>,
}

/// A field whose value in the table is not the one now.
struct Pending {
    id: String,
    field: String,
    /// The table's own value as this run knows it; none: the record has the shared one.
    known: Option<Value>,
    now: Option<Param>,
}

impl Set {
    fn pending(&self) -> Vec<Pending> {
        let mut out = vec![];
        for (base, now) in self.base.records.iter().zip(&self.now.records) {
            for (field, p) in fields(now) {
                let known = match self.saved.get(&(now.id.clone(), field.clone())) {
                    Some(v) => v.clone(),
                    None => own(base, &field).map(|p| p.value.clone()),
                };
                let now_own = own(now, &field);
                if known.as_ref() != now_own.map(|p| &p.value) {
                    out.push(Pending { id: now.id.clone(), field, known, now: now_own.map(|_| p.clone()) });
                }
            }
        }
        out
    }
}

struct Change {
    id: String,
    before: Fields,
    after: Fields,
}

/// Every record set the running game can edit.
#[derive(Default)]
pub struct LiveRecords {
    sets: Vec<Set>,
    revision: u64,
    touched: BTreeMap<String, u64>,
    drawn: BTreeSet<String>,
    undo: Vec<Change>,
    redo: Vec<Change>,
    scoped: Scoped,
    /// Counts up at each change to `scoped`.
    scoped_changes: u64,
    find: Option<Find>,
}

/// A table [`LiveRecords::save`] wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Saved {
    pub path: PathBuf,
    /// The fields written, `<id>.<field>`.
    pub fields: Vec<String>,
}

static STORE: Mutex<Option<LiveRecords>> = Mutex::new(None);

/// The process's store's [`LiveRecords::scoped_revision`], read without its lock.
static SCOPED: AtomicU64 = AtomicU64::new(0);

/// 0 while no setting is set at any scope of the process's store, else another number after each
/// change to one. An owner compares it with the one it last resolved at.
pub fn scoped_revision() -> u64 {
    SCOPED.load(Ordering::Acquire)
}

/// The process's store.
pub struct Store(MutexGuard<'static, Option<LiveRecords>>);

impl std::ops::Deref for Store {
    type Target = LiveRecords;
    fn deref(&self) -> &LiveRecords {
        self.0.as_ref().expect("made by `store`")
    }
}
impl std::ops::DerefMut for Store {
    fn deref_mut(&mut self) -> &mut LiveRecords {
        self.0.as_mut().expect("made by `store`")
    }
}
impl Drop for Store {
    fn drop(&mut self) {
        SCOPED.store(self.scoped_revision(), Ordering::Release);
    }
}

/// The process's store. Hold it briefly: a renderer polls it every frame.
pub fn store() -> Store {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    s.get_or_insert_default();
    Store(s)
}

fn group<'a>(r: &'a mut Record, field: &str) -> (&'a mut BTreeMap<String, Param>, String) {
    match field.split_once('.') {
        Some(("wet", name)) => (&mut r.wet, name.to_owned()),
        Some(("age", name)) => (&mut r.age, name.to_owned()),
        _ => (&mut r.params, field.to_owned()),
    }
}

/// A record's parameters as the store names them.
pub fn fields(r: &Record) -> impl Iterator<Item = (String, &Param)> {
    r.all().map(|(g, k, p)| (field_name(g, k), p))
}

/// A field the record sets itself, not one it has from the shared record.
fn own<'a>(r: &'a Record, field: &str) -> Option<&'a Param> {
    fields(r).find(|(k, _)| k == field && !r.taken.contains(k)).map(|(_, p)| p)
}

/// The fields `to` sets itself and `from` does not set to the same value.
fn differing(from: &Record, to: &Record) -> Fields {
    fields(to).filter(|(k, p)| !to.taken.contains(k) && own(from, k).map(|f| &f.value) != Some(&p.value)).map(|(k, p)| (k, p.value.clone())).collect()
}

fn overlay(r: &mut Record, edits: &Fields) -> Result<()> {
    for (field, value) in edits {
        let id = r.id.clone();
        let (params, name) = group(r, field);
        let p = params.get_mut(&name).with_context(|| format!("{id}: no field {field}"))?;
        ensure!(p.scopes.is_empty(), "{id}.{field} is a live setting: set it at a scope, at.world for everywhere");
        let (old, new) = (p.value.components()?, value.components().with_context(|| format!("{id}.{field}"))?);
        let fits = p.count.map_or(old.len() == new.len(), |[lo, hi]| (lo..=hi).contains(&new.len()));
        ensure!(
            fits && std::mem::discriminant(&p.value) == std::mem::discriminant(value),
            "{id}.{field} is {}",
            match &p.value {
                Value::Number(_) => "a number".to_owned(),
                Value::Vector(v) => p.count.map_or_else(|| format!("{} numbers", v.len()), |[lo, hi]| format!("{lo} to {hi} numbers")),
                Value::Text(_) => "a #RRGGBB colour".to_owned(),
                Value::Flag(_) => "true or false".to_owned(),
                Value::Own => "each thing's own".to_owned(),
            }
        );
        ensure!(new.iter().all(|v| (*v as f32).is_finite()), "{id}.{field}: a value outside what the GPU holds");
        p.value = value.clone();
        r.taken.remove(field);
    }
    Ok(())
}

impl LiveRecords {
    /// Take a set in. `path` is its table's place under `native/`. A set already in is left
    /// as it is (its edits stay); an id another set has is refused. The shared table joins
    /// with the first set that uses it.
    pub fn add(&mut self, path: &str, set: RecordSet, check: Check) -> Result<()> {
        if self.sets.iter().any(|s| s.path == path) {
            return Ok(());
        }
        set.check()?;
        check(&set).with_context(|| path.to_owned())?;
        if path != SHARED && set.uses_shared() {
            self.add_shared()?;
        }
        let mut now = set.clone();
        for r in &mut now.records {
            ensure!(self.get(&r.id).is_none(), "{path}: another record set has {}", r.id);
            if let Some(id) = &r.uses {
                let shared = set.get(id).or_else(|| self.get(id)).with_context(|| format!("{} uses {id}, which is not in its own table or the shared table", r.id))?.clone();
                r.take(&shared);
            }
        }
        self.sets.push(Set { path: path.to_owned(), base: set, now, check, saved: BTreeMap::new() });
        Ok(())
    }

    /// Take the shared table in, as this run read it. Again: nothing changes.
    pub fn add_shared(&mut self) -> Result<()> {
        if self.sets.iter().any(|s| s.path == SHARED) {
            return Ok(());
        }
        self.add(SHARED, shared()?.clone(), |_| Ok(()))
    }

    /// Take the table of the live settings in (`scoped`). Again: nothing changes.
    pub fn add_settings(&mut self) -> Result<()> {
        if self.sets.iter().any(|s| s.path == SETTINGS) {
            return Ok(());
        }
        let set = crate::tables::parsed("eo-assets/data/settings.json", |text| RecordSet::whole(text, crate::tables::builtin(SETTINGS))).context(SETTINGS)?;
        self.add(SETTINGS, set, |_| Ok(()))
    }

    /// Whether `id` is in the shared table.
    pub fn is_shared(&self, id: &str) -> bool {
        self.find(id).is_some_and(|(s, _)| self.sets[s].path == SHARED)
    }

    /// The records that use the record `id`, in every set.
    pub fn users<'a>(&'a self, id: &'a str) -> impl Iterator<Item = &'a Record> {
        self.sets.iter().flat_map(|s| &s.now.records).filter(move |r| r.uses.as_deref() == Some(id))
    }

    /// A renderer that draws `id` from this store itself says so, and an editor can tell
    /// that an edit to it shows.
    pub fn set_drawn(&mut self, id: &str) {
        if !self.drawn.contains(id) {
            self.drawn.insert(id.to_owned());
        }
    }

    pub fn is_drawn(&self, id: &str) -> bool {
        self.drawn.contains(id)
    }

    /// The sets as they are now: (path under `native/`, set).
    pub fn sets(&self) -> impl Iterator<Item = (&str, &RecordSet)> {
        self.sets.iter().map(|s| (s.path.as_str(), &s.now))
    }

    /// Every live setting: its name, its record and its parameter.
    pub fn settings(&self) -> impl Iterator<Item = (String, &Record, &Param)> {
        self.sets.iter().flat_map(|s| &s.now.records).flat_map(|r| fields(r).filter(|(_, p)| !p.scopes.is_empty()).map(move |(field, p)| (format!("{}.{field}", r.id), r, p)))
    }

    /// The parameter `<record id>.<field>`, a live setting or not.
    pub fn setting(&self, name: &str) -> Option<(&Record, &Param)> {
        name.match_indices('.').find_map(|(dot, _)| {
            let r = self.get(&name[..dot])?;
            fields(r).find(|(field, _)| *field == name[dot + 1..]).map(|(_, p)| (r, p))
        })
    }

    /// How the outline of a building, block or city is found from its id.
    pub fn set_find(&mut self, find: Find) {
        self.find = Some(find);
    }

    fn scoped(&self, layer: Layer) -> Result<Scoped> {
        Scoped::new(layer, |name| self.setting(name).map(|(_, p)| p), self.find.as_ref())
    }

    /// Every scoped edit.
    pub fn layer(&self) -> &Layer {
        self.scoped.layer()
    }

    /// Whether [`set_layer`](Self::set_layer) would take it; nothing changes.
    pub fn check_layer(&self, layer: Layer) -> Result<()> {
        self.scoped(layer).map(|_| ())
    }

    /// Make `layer` every scoped edit there is. Returns whether anything changed. An editor keeps
    /// their history: [`undo`](Self::undo) is the records'.
    pub fn set_layer(&mut self, layer: Layer) -> Result<bool> {
        if layer.at == self.layer().at {
            return Ok(false);
        }
        self.scoped = self.scoped(layer)?;
        self.scoped_changes += 1;
        Ok(true)
    }

    /// 0 while nothing is scoped, else another number after each change.
    pub fn scoped_revision(&self) -> u64 {
        if self.scoped.is_empty() { 0 } else { self.scoped_changes }
    }

    /// `setting` for one thing (`scoped`), which has `own` where nothing sets it and the table
    /// leaves it to each thing.
    pub fn resolve(&self, setting: &str, here: &Here, own: &Value) -> Result<Final> {
        let (_, param) = self.setting(setting).with_context(|| format!("no setting {setting}"))?;
        Ok(self.scoped.resolve(setting, param, here, own))
    }

    /// [`resolve`](Self::resolve) for a number.
    pub fn resolve_number(&self, setting: &str, here: &Here, own: f64) -> Result<f64> {
        match self.resolve(setting, here, &Value::Number(own))?.value {
            Value::Number(v) => Ok(v),
            other => bail!("{setting} is {other:?}, not a number"),
        }
    }

    fn find(&self, id: &str) -> Option<(usize, usize)> {
        self.sets.iter().enumerate().find_map(|(s, set)| set.now.records.iter().position(|r| r.id == id).map(|r| (s, r)))
    }

    /// A record as it is now.
    pub fn get(&self, id: &str) -> Option<&Record> {
        self.find(id).map(|(s, r)| &self.sets[s].now.records[r])
    }

    /// The fields an edit set on `id`: its own that differ from the table this run read.
    pub fn edits(&self, id: &str) -> Fields {
        self.find(id).map(|(s, r)| differing(&self.sets[s].base.records[r], &self.sets[s].now.records[r])).unwrap_or_default()
    }

    /// Counts up at each change.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The ids changed after `revision` (0: every id ever changed).
    pub fn changed_since(&self, revision: u64) -> Vec<&str> {
        self.touched.iter().filter(|(_, r)| **r > revision).map(|(id, _)| id.as_str()).collect()
    }

    /// What `replace(id, edits)` would leave, checked; nothing changes.
    pub fn check(&self, id: &str, edits: &Fields) -> Result<()> {
        self.edited(id, edits).map(|_| ())
    }

    /// Every record `replace(id, edits)` would change, as it would be: (set, record, what).
    /// `id`'s own comes first; the ones that use it follow.
    fn edited(&self, id: &str, edits: &Fields) -> Result<Vec<(usize, usize, Record)>> {
        let (s, r) = self.find(id).with_context(|| format!("no material record {id}"))?;
        let mut record = self.sets[s].base.records[r].clone();
        if let Some(shared) = &record.uses {
            let shared = self.get(shared).with_context(|| format!("no material record {shared}"))?.clone();
            record.take(&shared);
        }
        overlay(&mut record, edits)?;
        let mut all = vec![(s, r, record)];
        for (k, set) in self.sets.iter().enumerate() {
            for (n, user) in set.now.records.iter().enumerate().filter(|(_, u)| u.uses.as_deref() == Some(id)) {
                let mut next = user.clone();
                next.take(&all[0].2);
                if next != *user {
                    all.push((k, n, next));
                }
            }
        }
        for (k, set) in self.sets.iter().enumerate() {
            let mine: Vec<_> = all.iter().filter(|(at, ..)| *at == k).collect();
            if mine.is_empty() {
                continue;
            }
            let check = || -> Result<()> {
                RecordSet { records: mine.iter().map(|(_, _, r)| r.clone()).collect(), ..set.now.clone_head() }.check()?;
                let mut whole = set.now.clone();
                for (_, n, r) in &mine {
                    whole.records[*n] = r.clone();
                }
                (set.check)(&whole)
            };
            if k == s { check()? } else { check().with_context(|| format!("native/{} uses {id}", set.path))? }
        }
        Ok(all)
    }

    fn put(&mut self, id: &str, edits: &Fields) -> Result<bool> {
        let mut all = self.edited(id, edits)?;
        all.retain(|(s, r, record)| self.sets[*s].now.records[*r] != *record);
        if all.is_empty() {
            return Ok(false);
        }
        self.revision += 1;
        for (s, r, record) in all {
            self.touched.insert(record.id.clone(), self.revision);
            self.sets[s].now.records[r] = record;
        }
        Ok(true)
    }

    /// Make `id` the table's record with exactly `edits` over it (empty: as the table has
    /// it). Returns whether anything changed.
    pub fn replace(&mut self, id: &str, edits: &Fields) -> Result<bool> {
        let before = self.edits(id);
        let changed = self.put(id, edits)?;
        if changed {
            self.redo.clear();
            self.undo.push(Change { id: id.to_owned(), before, after: self.edits(id) });
            if self.undo.len() > HISTORY {
                self.undo.remove(0);
            }
        }
        Ok(changed)
    }

    /// Change some fields of `id`, over the edits it has.
    pub fn set(&mut self, id: &str, edits: &Fields) -> Result<bool> {
        let mut all = self.edits(id);
        all.extend(edits.iter().map(|(k, v)| (k.clone(), v.clone())));
        self.replace(id, &all)
    }

    /// Take the last change back. Returns the record's id.
    pub fn undo(&mut self) -> Result<Option<String>> {
        let Some(c) = self.undo.pop() else { return Ok(None) };
        self.put(&c.id, &c.before)?;
        let id = c.id.clone();
        self.redo.push(c);
        Ok(Some(id))
    }

    /// Make the last change taken back again. Returns the record's id.
    pub fn redo(&mut self) -> Result<Option<String>> {
        let Some(c) = self.redo.pop() else { return Ok(None) };
        self.put(&c.id, &c.after)?;
        let id = c.id.clone();
        self.undo.push(c);
        Ok(Some(id))
    }

    /// Write every changed value into its table under `native` (a checkout's `native/`
    /// folder). A value someone else changed in that file since this run read it stops the
    /// save before any file is written. Each file is replaced whole or not at all.
    pub fn save(&mut self, native: &Path) -> Result<Vec<Saved>> {
        let read = |path: &str| {
            let at = native.join(path);
            std::fs::read_to_string(&at).with_context(|| at.display().to_string()).map(|text| (at, text))
        };
        // The checkout's shared table, as it is and as this save leaves it.
        let mut shared: Option<(RecordSet, RecordSet)> = None;
        let mut shared_moves = false;
        let mut writes = vec![];
        let mut order: Vec<usize> = (0..self.sets.len()).collect();
        order.sort_by_key(|&s| self.sets[s].path != SHARED);
        for s in order {
            let set = &self.sets[s];
            let is_shared = set.path == SHARED;
            let pending = set.pending();
            // Tables that use a shared record this save changes must still pass their checks.
            if pending.is_empty() && !(shared_moves && set.now.uses_shared()) {
                continue;
            }
            if !is_shared && shared.is_none() && set.now.uses_shared() {
                let (at, text) = read(SHARED)?;
                let there = RecordSet::parse(&text).with_context(|| at.display().to_string())?;
                shared = Some((there.clone(), there));
            }
            let (path, text) = read(&set.path)?;
            let parse = |text: &str, after: bool| {
                RecordSet::parse_with(text, || shared.as_ref().map(|(b, a)| if after { a } else { b }).context("this table did not use the shared one when the game read it"))
            };
            let on_disk = parse(&text, false).with_context(|| path.display().to_string())?;
            let mut out = text;
            for p in &pending {
                let (id, field) = (&p.id, &p.field);
                let r = on_disk.get(id).with_context(|| format!("{}: no record {id}", path.display()))?;
                let there = own(r, field).map(|p| &p.value);
                let new = p.now.as_ref().map(|p| &p.value);
                ensure!(there == p.known.as_ref() || there == new, "{}: {id}.{field} was changed there since this game read it; nothing saved", path.display());
                if there == new {
                    continue;
                }
                match (&p.now, there) {
                    (Some(now), Some(_)) => {
                        let span = value_span(&out, id, field)?;
                        let literal = written(&now.value, &out[span.clone()]);
                        out.replace_range(span, &literal);
                    }
                    (Some(now), None) => insert(&mut out, id, field, now)?,
                    (None, _) => remove(&mut out, id, field)?,
                }
            }
            let after = parse(&out, true).with_context(|| format!("{}: the edited table", path.display()))?;
            (set.check)(&after).with_context(|| format!("{}: the edited table", path.display()))?;
            if is_shared {
                shared_moves = true;
                shared = Some((on_disk, after));
            }
            if !pending.is_empty() {
                writes.push((s, path, out, pending));
            }
        }
        let mut done = vec![];
        for (s, path, out, pending) in writes {
            write_whole(&path, &out)?;
            let mut names = vec![];
            for p in pending {
                names.push(format!("{}.{}", p.id, p.field));
                self.sets[s].saved.insert((p.id, p.field), p.now.map(|p| p.value));
            }
            done.push(Saved { path, fields: names });
        }
        Ok(done)
    }

    /// The fields whose value now is in no table yet, `<id>.<field>`.
    pub fn unsaved(&self) -> Vec<String> {
        self.sets.iter().flat_map(Set::pending).map(|p| format!("{}.{}", p.id, p.field)).collect()
    }
}

impl RecordSet {
    fn clone_head(&self) -> RecordSet {
        RecordSet { schema: self.schema.clone(), set: self.set.clone(), about: String::new(), records: vec![] }
    }
}

/// Replace `path` in one step: a file beside it, flushed, then renamed over it.
fn write_whole(path: &Path, text: &str) -> Result<()> {
    use std::io::Write;
    let name = path.file_name().and_then(|n| n.to_str()).context("a file name")?;
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    let write = || -> Result<()> {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.set_permissions(std::fs::metadata(path)?.permissions())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    };
    write().inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| format!("write {}", path.display()))
}

/// `v` as JSON, a whole number without a point where the old text had none.
fn written(v: &Value, old: &str) -> String {
    let number = |n: f64, point: bool| if n.fract() == 0.0 && n.abs() < 1e15 && !point { format!("{n:.0}") } else { format!("{n:?}") };
    match v {
        Value::Number(n) => number(*n, old.contains(['.', 'e', 'E'])),
        Value::Vector(v) => format!("[{}]", v.iter().map(|n| number(*n, old.contains(['.', 'e', 'E']))).collect::<Vec<_>>().join(", ")),
        Value::Text(t) => format!("\"{t}\""),
        Value::Flag(on) => on.to_string(),
        Value::Own => "null".to_owned(),
    }
}

/// A field's group and name in its record.
fn place(field: &str) -> (&str, &str) {
    match field.split_once('.') {
        Some((g @ ("wet" | "age"), n)) => (g, n),
        _ => ("params", field),
    }
}

fn member(text: &str, span: Range<usize>, key: &str) -> Result<Option<Range<usize>>> {
    Ok(Json(text).members(span)?.into_iter().rev().find(|m| m.key == key).map(|m| m.value))
}

/// Where the record `id` stands in a table's text. The text has already parsed.
fn record_span(text: &str, id: &str) -> Result<Range<usize>> {
    let records = member(text, 0..text.len(), "records")?.context("no records in the table")?;
    let wanted = serde_json::to_string(id)?;
    for r in Json(text).elements(records)? {
        if member(text, r.clone(), "id")?.is_some_and(|v| text[v] == wanted) {
            return Ok(r);
        }
    }
    bail!("no record {id} in the table")
}

/// Where a parameter's value stands in a table's text.
fn value_span(text: &str, id: &str, field: &str) -> Result<Range<usize>> {
    let (group, name) = place(field);
    let missing = || format!("{id}.{field} is not in the table");
    let group = member(text, record_span(text, id)?, group)?.with_context(missing)?;
    let v = member(text, group, name)?.with_context(missing)?;
    if text[v.clone()].starts_with('{') { member(text, v, "value")?.with_context(missing) } else { Ok(v) }
}

/// Put a parameter its record had from the shared one into the record's own text, with the
/// bounds, unit, source and note it has there.
fn insert(text: &mut String, id: &str, field: &str, p: &Param) -> Result<()> {
    let (group, name) = place(field);
    let mut full = format!("{{\"value\": {}", written(&p.value, "."));
    if let Some([lo, hi]) = p.bounds {
        full += &format!(", \"bounds\": {}", written(&Value::Vector(vec![lo, hi]), ""));
    }
    if let Some([lo, hi]) = p.count {
        full += &format!(", \"count\": [{lo}, {hi}]");
    }
    for (key, v) in [("unit", &p.unit), ("source", &p.source), ("note", &p.note)] {
        if let Some(v) = v {
            full += &format!(", \"{key}\": {}", serde_json::to_string(v)?);
        }
    }
    let entry = format!("{}: {full}}}", serde_json::to_string(name)?);
    let record = record_span(text, id)?;
    let (into, entry) = match member(text, record.clone(), group)? {
        Some(g) => (g, entry),
        None => (record, format!("\"{group}\": {{{entry}}}")),
    };
    match Json(text).members(into.clone())?.last() {
        Some(last) => {
            // one a line, as its neighbours are
            let line = text[..last.key_at].rfind('\n').map_or(0, |n| n + 1);
            let lead = &text[line..last.key_at];
            let between = if lead.trim().is_empty() { format!(",\n{lead}") } else { ", ".to_owned() };
            text.insert_str(last.value.end, &(between + &entry));
        }
        None => text.insert_str(into.start + 1, &entry),
    }
    Ok(())
}

/// Take a parameter out of its record's text: the record has the shared one's again.
fn remove(text: &mut String, id: &str, field: &str) -> Result<()> {
    let (group, name) = place(field);
    let missing = || format!("{id}.{field} is not in the table");
    let record = record_span(text, id)?;
    let inside = member(text, record.clone(), group)?.with_context(missing)?;
    let cut = |all: Vec<Member>, key: &str| -> Result<Range<usize>> {
        let k = all.iter().position(|m| m.key == key).with_context(missing)?;
        Ok(match (k.checked_sub(1), all.get(k + 1)) {
            (Some(before), _) => all[before].value.end..all[k].value.end,
            (None, Some(next)) => all[k].key_at..next.key_at,
            (None, None) => all[k].key_at..all[k].value.end,
        })
    };
    let params = Json(text).members(inside)?;
    let span = if params.len() == 1 { cut(Json(text).members(record)?, group)? } else { cut(params, name)? };
    text.replace_range(span, "");
    Ok(())
}

/// One entry of a JSON object, or an element of an array (no key).
struct Member {
    key: String,
    key_at: usize,
    value: Range<usize>,
}

/// Spans in a JSON text already known to parse.
struct Json<'a>(&'a str);

impl Json<'_> {
    fn space(&self, mut i: usize) -> usize {
        while self.0.as_bytes().get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        i
    }

    /// The end of the value starting at `i`.
    fn end(&self, i: usize) -> Result<usize> {
        let b = self.0.as_bytes();
        let (mut at, mut depth) = (i, 0usize);
        while at < b.len() {
            match b[at] {
                b'"' => {
                    at += 1;
                    while *b.get(at).context("an unclosed string")? != b'"' {
                        at += if b[at] == b'\\' { 2 } else { 1 };
                    }
                    at += 1;
                    if depth == 0 {
                        return Ok(at);
                    }
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' if depth > 0 => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(at + 1);
                    }
                }
                b',' | b'}' | b']' if depth == 0 => return Ok(at),
                c if depth == 0 && c.is_ascii_whitespace() => return Ok(at),
                _ => {}
            }
            at += 1;
        }
        Ok(at)
    }

    fn parts(&self, span: Range<usize>, keyed: bool) -> Result<Vec<Member>> {
        let b = self.0.as_bytes();
        let mut at = self.space(self.space(span.start) + 1);
        let mut out = vec![];
        while at < span.end && !matches!(b[at], b'}' | b']') {
            let mut key = String::new();
            let key_at = at;
            if keyed {
                let end = self.end(at)?;
                key = serde_json::from_str(&self.0[at..end])?;
                at = self.space(self.space(end) + 1);
            }
            let end = self.end(at)?;
            out.push(Member { key, key_at, value: at..end });
            at = self.space(end);
            if b.get(at) == Some(&b',') {
                at = self.space(at + 1);
            }
        }
        Ok(out)
    }

    fn members(&self, span: Range<usize>) -> Result<Vec<Member>> {
        self.parts(span, true)
    }

    fn elements(&self, span: Range<usize>) -> Result<Vec<Range<usize>>> {
        Ok(self.parts(span, false)?.into_iter().map(|m| m.value).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TABLE: &str = r##"{
  "schema": "eo-material-records/1", "set": "test",
  "about": "braces } and \"quotes\" , [ in a string",
  "records": [
    {"id": "a/one", "master": "paint", "source": "derived: test",
     "params": {"color": "#CF353B", "roughness": 0.39,
                "coat":   {"note": "value: {", "value": 0.04,  "bounds": [0.03, 0.05], "wgsl": "AG_X", "source": "derived: kept"}},
     "age": {"chalk": [0.9,0.8 , 0.7], "steps": 6}},
    {"id": "a/two", "master": "glass", "source": "derived: test", "params": {"roughness": 0.39}}
  ]
}
"##;

    fn store() -> LiveRecords {
        let mut s = LiveRecords::default();
        s.add("x/data/t.json", RecordSet::parse(TABLE).unwrap(), |_| Ok(())).unwrap();
        s
    }
    fn f(v: &[(&str, Value)]) -> Fields {
        v.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect()
    }

    #[test]
    fn material_live_edits_undo_redo_and_name_what_changed() {
        let mut s = store();
        assert!(s.set("a/two", &f(&[("roughness", Value::Number(0.05))])).unwrap());
        let first = s.revision();
        assert!(s.set("a/one", &f(&[("age.chalk", Value::Vector(vec![0.1, 0.2, 0.3])), ("coat", Value::Number(0.05))])).unwrap());
        assert_eq!(s.changed_since(first), ["a/one"]);
        assert_eq!(s.changed_since(0), ["a/one", "a/two"]);
        assert!(!s.set("a/one", &f(&[("coat", Value::Number(0.05))])).unwrap(), "no change, no revision");
        let r = s.get("a/one").unwrap();
        let coat = r.param("coat").unwrap();
        assert_eq!((r.source_of(coat), coat.bounds, coat.wgsl.as_deref()), (Some("derived: kept"), Some([0.03, 0.05]), Some("AG_X")));
        assert_eq!(s.undo().unwrap().as_deref(), Some("a/one"));
        assert!(s.edits("a/one").is_empty());
        assert_eq!(s.redo().unwrap().as_deref(), Some("a/one"));
        assert_eq!(s.edits("a/one").len(), 2);
        s.replace("a/one", &Fields::new()).unwrap();
        assert_eq!(s.sets().next().unwrap().1.get("a/one"), RecordSet::parse(TABLE).unwrap().get("a/one"));
    }

    #[test]
    fn material_live_refuses_what_a_record_cannot_hold() {
        let mut s = store();
        for (id, field, v, says) in [
            ("a/none", "roughness", Value::Number(0.1), "no material record"),
            ("a/one", "gloss", Value::Number(0.1), "no field gloss"),
            ("a/one", "coat", Value::Number(0.2), "outside its bounds"),
            ("a/one", "coat", Value::Vector(vec![0.04]), "is a number"),
            ("a/one", "age.chalk", Value::Vector(vec![0.1, 0.2]), "3 numbers"),
            ("a/one", "color", Value::Text("red".into()), "a/one.color"),
            ("a/one", "roughness", Value::Number(1e300), "GPU"),
        ] {
            let e = format!("{:#}", s.set(id, &f(&[(field, v)])).unwrap_err());
            assert!(e.contains(says), "{says}: {e}");
        }
        assert_eq!(s.revision(), 0);
        let mut picky = LiveRecords::default();
        picky.add("t", RecordSet::parse(TABLE).unwrap(), |set| {
            ensure!(set.get("a/two").unwrap().param("roughness")?.number()? < 0.5, "too rough");
            Ok(())
        }).unwrap();
        assert!(picky.set("a/two", &f(&[("roughness", Value::Number(0.6))])).is_err(), "the owner's check");
        assert!(picky.add("other", RecordSet::parse(TABLE).unwrap(), |_| Ok(())).is_err(), "an id in two sets");
    }

    /// Only the changed values' bytes change; a value changed on disk by someone else is not
    /// overwritten; an edit taken back after a save can be saved back.
    #[test]
    fn material_live_saves_values_and_leaves_the_rest_of_the_file() {
        let dir = std::env::temp_dir().join(format!("eo-material-live-{}", std::process::id()));
        let file = dir.join("x/data/t.json");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&file, TABLE).unwrap();
        let mut s = store();
        assert!(s.save(&dir).unwrap().is_empty(), "nothing to write");
        s.set("a/two", &f(&[("roughness", Value::Number(0.05))])).unwrap();
        s.set("a/one", &f(&[("color", Value::Text("#010203".into())), ("coat", Value::Number(0.05)), ("age.chalk", Value::Vector(vec![1.0, 0.5, 0.25])), ("age.steps", Value::Number(7.0))])).unwrap();
        assert_eq!(s.unsaved().len(), 5);
        let saved = s.save(&dir).unwrap();
        assert_eq!((saved.len(), saved[0].fields.len()), (1, 5));
        let want = TABLE
            .replacen("#CF353B", "#010203", 1)
            .replacen("\"value\": 0.04", "\"value\": 0.05", 1)
            .replacen("[0.9,0.8 , 0.7]", "[1.0, 0.5, 0.25]", 1)
            .replacen("\"steps\": 6", "\"steps\": 7", 1)
            .replacen("\"params\": {\"roughness\": 0.39}", "\"params\": {\"roughness\": 0.05}", 1);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), want);
        assert!(s.unsaved().is_empty() && s.save(&dir).unwrap().is_empty());

        s.undo().unwrap();
        s.undo().unwrap();
        s.save(&dir).unwrap();
        let back = std::fs::read_to_string(&file).unwrap();
        assert_eq!(RecordSet::parse(&back).unwrap(), RecordSet::parse(TABLE).unwrap());

        std::fs::write(&file, TABLE.replacen("{\"roughness\": 0.39}", "{\"roughness\": 0.2}", 1)).unwrap();
        s.set("a/two", &f(&[("roughness", Value::Number(0.05))])).unwrap();
        let e = format!("{:#}", s.save(&dir).unwrap_err());
        assert!(e.contains("a/two.roughness was changed there"), "{e}");
        assert_eq!(std::fs::read_dir(file.parent().unwrap()).unwrap().count(), 1, "no temporary file left");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    const SHARED_TABLE: &str = r##"{
  "schema": "eo-material-records/1", "set": "shared",
  "records": [
    {"id": "metal/chrome", "master": "opaque", "source": "derived: shared",
     "params": {"color": "#D3D4D6", "roughness": {"value": 0.15, "bounds": [0, 1], "source": "derived: polished"}}}
  ]
}
"##;
    const CARS: &str = r##"{
  "schema": "eo-material-records/1", "set": "car",
  "records": [
    {
      "id": "car/a",
      "master": "opaque",
      "uses": "metal/chrome"
    },
    {"id": "car/b", "master": "opaque", "uses": "metal/chrome", "source": "derived: own", "params": {"roughness": 0.3}}
  ]
}
"##;
    const HOUSES: &str = r#"{"schema": "eo-material-records/1", "set": "house", "records": [
    {"id": "house/tap", "master": "opaque", "uses": "metal/chrome"},
    {"id": "house/door", "master": "opaque", "source": "derived: own", "params": {"roughness": 0.6}}]}
"#;

    fn sharing() -> LiveRecords {
        let shared = RecordSet::parse(SHARED_TABLE).unwrap();
        let mut s = LiveRecords::default();
        s.add(SHARED, shared.clone(), |_| Ok(())).unwrap();
        for (path, text) in [("cars.json", CARS), ("houses.json", HOUSES)] {
            s.add(path, RecordSet::parse_with(text, || Ok(&shared)).unwrap(), |set| {
                ensure!(set.records.iter().all(|r| r.params["roughness"].number().unwrap() <= 0.8), "too rough");
                Ok(())
            })
            .unwrap();
        }
        s
    }
    fn rough(s: &LiveRecords, id: &str) -> f64 {
        s.get(id).unwrap().param("roughness").unwrap().number().unwrap()
    }
    fn number(v: f64) -> Fields {
        f(&[("roughness", Value::Number(v))])
    }

    #[test]
    fn material_live_shared_edit_reaches_every_set_that_uses_it() {
        let mut s = sharing();
        assert_eq!(s.users("metal/chrome").map(|r| r.id.as_str()).collect::<Vec<_>>(), ["car/a", "car/b", "house/tap"]);
        s.set("metal/chrome", &number(0.2)).unwrap();
        assert_eq!(s.changed_since(0), ["car/a", "house/tap", "metal/chrome"], "car/b has its own");
        assert_eq!((rough(&s, "car/a"), rough(&s, "car/b"), rough(&s, "house/tap")), (0.2, 0.3, 0.2));
        assert!(s.edits("car/a").is_empty(), "the edit is the shared record's");
        assert_eq!(s.unsaved(), ["metal/chrome.roughness"]);

        // a local edit wins over the shared one, before and after, also at the same value
        s.set("car/a", &number(0.2)).unwrap();
        let at = s.revision();
        s.set("metal/chrome", &number(0.4)).unwrap();
        assert_eq!(s.changed_since(at), ["house/tap", "metal/chrome"]);
        assert_eq!((rough(&s, "car/a"), rough(&s, "house/tap")), (0.2, 0.4));
        s.replace("car/a", &Fields::new()).unwrap();
        assert_eq!(rough(&s, "car/a"), 0.4, "given up, it has the shared value of now");

        // a user's own rule refuses a shared edit, and nothing changes
        let at = s.revision();
        let e = format!("{:#}", s.set("metal/chrome", &number(0.9)).unwrap_err());
        assert!(e.contains("cars.json uses metal/chrome") && e.contains("too rough"), "{e}");
        assert_eq!((s.revision(), rough(&s, "metal/chrome")), (at, 0.4));

        for _ in 0..4 {
            s.undo().unwrap();
        }
        let first = sharing();
        assert!(s.sets().map(|(_, set)| set).eq(first.sets().map(|(_, set)| set)), "taken back");
        s.redo().unwrap();
        assert_eq!((rough(&s, "car/a"), rough(&s, "house/tap")), (0.2, 0.2));

        // a set that joins later has the shared record of now
        let shared = RecordSet::parse(SHARED_TABLE).unwrap();
        let late = HOUSES.replace("house/", "late/");
        s.add("later.json", RecordSet::parse_with(&late, || Ok(&shared)).unwrap(), |_| Ok(())).unwrap();
        assert_eq!(rough(&s, "late/tap"), 0.2);
        assert!(!s.is_drawn("metal/chrome"));
        s.set_drawn("metal/chrome");
        assert!(s.is_drawn("metal/chrome") && s.is_shared("metal/chrome") && !s.is_shared("car/a"));
    }

    /// A record used by others of its own set: they follow it, and one that is given a value
    /// or a longer list of its own keeps that, through a save.
    #[test]
    fn material_live_edit_reaches_the_records_of_its_own_set_that_use_it() {
        const FLEET: &str = r#"{
  "schema": "eo-material-records/1", "set": "vehicle",
  "records": [
    {"id": "v/sedan", "master": "vehicle", "source": "derived: x", "params": {"mass": 2.0, "gears": {"value": [3.0, 2.0], "count": [1, 4]}}},
    {"id": "v/taxi", "master": "vehicle", "uses": "v/sedan", "source": "derived: own", "params": {"mass": 3.0}}
  ]
}
"#;
        let dir = std::env::temp_dir().join(format!("eo-material-own-set-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("fleet.json"), FLEET).unwrap();
        let mut s = LiveRecords::default();
        s.add("fleet.json", RecordSet::parse(FLEET).unwrap(), |_| Ok(())).unwrap();
        assert!(!s.sets().any(|(path, _)| path == SHARED), "the shared table is not needed");
        let gears = |s: &LiveRecords, id: &str| s.get(id).unwrap().param("gears").unwrap().value.components().unwrap();
        s.set("v/sedan", &f(&[("gears", Value::Vector(vec![4.0, 2.0, 1.0])), ("mass", Value::Number(2.5))])).unwrap();
        assert_eq!((gears(&s, "v/taxi"), s.changed_since(0)), (vec![4.0, 2.0, 1.0], vec!["v/sedan", "v/taxi"]));
        assert_eq!(s.get("v/taxi").unwrap().param("mass").unwrap().number().unwrap(), 3.0);
        assert!(s.set("v/taxi", &f(&[("gears", Value::Vector(vec![1.0; 5]))])).is_err(), "too many");
        s.set("v/taxi", &f(&[("gears", Value::Vector(vec![5.0]))])).unwrap();
        s.set("v/sedan", &f(&[("gears", Value::Vector(vec![3.5]))])).unwrap();
        assert_eq!((gears(&s, "v/sedan"), gears(&s, "v/taxi")), (vec![3.5], vec![5.0]));
        s.save(&dir).unwrap();
        let saved = RecordSet::parse(&std::fs::read_to_string(dir.join("fleet.json")).unwrap()).unwrap();
        assert!(s.sets().next().unwrap().1.records.iter().zip(&saved.records).all(|(a, b)| a.params == b.params && a.taken == b.taken));
        for _ in 0..3 {
            s.undo().unwrap();
        }
        s.save(&dir).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("fleet.json")).unwrap(), FLEET);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A shared edit goes to the shared table alone; a local one into the record's own text
    /// with its bounds and source, and out again when it is taken back.
    #[test]
    fn material_live_saves_a_value_where_it_is_defined() {
        let dir = std::env::temp_dir().join(format!("eo-material-shared-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(SHARED).parent().unwrap()).unwrap();
        let files = [(SHARED, SHARED_TABLE), ("cars.json", CARS), ("houses.json", HOUSES)];
        for (path, text) in files {
            std::fs::write(dir.join(path), text).unwrap();
        }
        let now = |path: &str| std::fs::read_to_string(dir.join(path)).unwrap();
        let mut s = sharing();
        s.set("metal/chrome", &number(0.2)).unwrap();
        let saved = s.save(&dir).unwrap();
        assert_eq!(saved.iter().map(|t| t.fields.clone()).collect::<Vec<_>>(), [["metal/chrome.roughness"]]);
        assert_eq!(now(SHARED), SHARED_TABLE.replacen("0.15", "0.2", 1));
        assert_eq!((now("cars.json"), now("houses.json")), (CARS.to_owned(), HOUSES.to_owned()));

        s.set("car/a", &f(&[("roughness", Value::Number(0.05)), ("color", Value::Text("#010203".into()))])).unwrap();
        s.set("house/tap", &number(0.1)).unwrap();
        assert_eq!(s.save(&dir).unwrap().len(), 2);
        let own = r##""uses": "metal/chrome",
      "params": {"color": {"value": "#010203", "source": "derived: shared"}, "roughness": {"value": 0.05, "bounds": [0, 1], "source": "derived: polished"}}
    }"##;
        assert_eq!(now("cars.json"), CARS.replacen("\"uses\": \"metal/chrome\"\n    }", own, 1));
        assert!(s.unsaved().is_empty() && s.save(&dir).unwrap().is_empty());

        s.undo().unwrap();
        s.undo().unwrap();
        s.undo().unwrap();
        assert_eq!(s.save(&dir).unwrap().len(), 3);
        for (path, text) in files {
            assert_eq!(now(path), text, "{path}");
        }

        // someone else gave the record its own value: not written over
        std::fs::write(dir.join("houses.json"), HOUSES.replacen("\"uses\": \"metal/chrome\"", "\"uses\": \"metal/chrome\", \"source\": \"derived: x\", \"params\": {\"roughness\": 0.7}", 1)).unwrap();
        s.set("house/tap", &number(0.1)).unwrap();
        s.set("metal/chrome", &number(0.3)).unwrap();
        let e = format!("{:#}", s.save(&dir).unwrap_err());
        assert!(e.contains("house/tap.roughness was changed there"), "{e}");
        assert_eq!(now(SHARED), SHARED_TABLE, "no file written");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_live_setting_is_set_at_a_scope_and_read_back_through_it() {
        let wall = r#"{"schema": "eo-material-records/1", "set": "wall", "records": [
            {"id": "wall/weather", "master": "setting", "source": "derived: a test", "params": {
                "wear": {"value": null, "kind": "number", "bounds": [0, 1], "scopes": ["building", "world"]},
                "bond_mm": 10}, "wet": {"dark": {"value": 0.5, "bounds": [0, 1], "scopes": ["world"]}}}]}"#;
        let mut s = LiveRecords::default();
        s.add("w/data/wall.json", RecordSet::parse(wall).unwrap(), |_| Ok(())).unwrap();
        assert_eq!(s.settings().map(|(n, ..)| n).collect::<Vec<_>>(), ["wall/weather.wear", "wall/weather.wet.dark"]);
        assert_eq!(s.scoped_revision(), 0);
        let b = Here { building: Some("b1"), ..Default::default() };
        assert_eq!(s.resolve_number("wall/weather.wear", &b, 0.3).unwrap(), 0.3, "its own");
        let layer = |at: &str| Layer { at: serde_json::from_str(at).unwrap(), ..Default::default() };
        assert!(s.set_layer(layer(r#"{"world": {"wall/weather.wear": 0.6, "wall/weather.wet.dark": 0.1}, "building/b1": {"wall/weather.wear": 0.9}}"#)).unwrap());
        let first = s.scoped_revision();
        assert!(first != 0 && s.revision() == 0, "no record changed");
        assert_eq!(s.resolve_number("wall/weather.wear", &b, 0.3).unwrap(), 0.9);
        assert_eq!(s.resolve_number("wall/weather.wear", &Here::default(), 0.3).unwrap(), 0.6);
        assert_eq!(s.resolve_number("wall/weather.wet.dark", &b, 0.0).unwrap(), 0.1);
        let same = s.layer().clone();
        assert!(!s.set_layer(same).unwrap(), "no change, no revision");
        assert!(s.set_layer(layer(r#"{"world": {"wall/weather.wear": 2}}"#)).is_err());
        assert_eq!((s.scoped_revision(), s.layer().at.len()), (first, 2), "a refused layer changes nothing");
        let e = format!("{:#}", s.set("wall/weather", &f(&[("wear", Value::Number(0.2))])).unwrap_err());
        assert!(e.contains("at.world"), "{e}");
        assert!(s.set("wall/weather", &f(&[("bond_mm", Value::Number(12.0))])).unwrap(), "a plain parameter is still the record's");
        assert!(s.set_layer(Layer::default()).unwrap());
        assert_eq!((s.scoped_revision(), s.resolve_number("wall/weather.wear", &b, 0.3).unwrap()), (0, 0.3));
        assert!(s.resolve("wall/weather.shine", &b, &Value::Own).is_err());
    }

    #[test]
    fn the_live_settings_table_loads_and_leaves_each_thing_its_own() {
        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        s.add_settings().unwrap();
        for name in ["wall/weather.wear", "wall/weather.paint_fade"] {
            assert_eq!(s.resolve_number(name, &Here::default(), 0.42).unwrap(), 0.42);
        }
    }
}
