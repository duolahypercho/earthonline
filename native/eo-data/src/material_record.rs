//! The material library's record (engine plan part 4, contract 6, built by SU1 and SU5):
//! one record per material, read from a JSON table, with every number's source.
//!
//! A record names its master (the shading family that draws it), an optional SU1
//! validator class (eo-render `surface_ranges::PBR_CLASSES`), and three groups of
//! parameters: `params` (the finish), `wet` (how it changes when wet) and `age` (how
//! it ages). A parameter is a number, a vector or an sRGB `#RRGGBB` colour, with optional
//! measured `bounds`, a `unit`, the shader constant it sets (`wgsl`) and its `source`.
//! A parameter without a source takes its record's.
//!
//! Every source is one of:
//! - `estimate, measured in CM<n>` (optionally followed by `: <note>`): a design figure,
//!   with the step of Docs/CAR-MATERIALS-PLAN.md (or the plan named in the set) that
//!   measures it;
//! - `estimate: <reason>`: a design figure no plan step measures yet, with why it is what
//!   it is (the reason is required: a bare `estimate` is refused);
//! - `measured: <what and where>`: read from data or a photograph;
//! - `derived: <how>`: worked out from other recorded numbers or from physics;
//! - anything else: a citation (a standard, a paper, a publisher's page).
//!
//! The first set is the cars' (`eo-agents/data/car-finishes.json`, CM2). SU1 and SU5
//! adopt the shape for every other material: SU5's friction, sound and map fields join
//! the record here when that step lands.
//!
//! A material more than one kind of thing is made of is recorded once, in the shared
//! table ([`SHARED`]: `metal/chrome`, `glass/home`). A record of any other set may say
//! `"uses": "metal/chrome"`: it has that record's parameters, with their sources, and its
//! own over them. It may use a record of its own set the same way (`vehicle/taxi` uses
//! `vehicle/sedan`). The two must have the same master. A record that is used uses no other,
//! so a chain or a cycle is refused, and a shared one names no shader constant, which belongs
//! to one shader.
//!
//! The shape is not only for materials: the cars' driving settings are a set too
//! (`eo-player/data/vehicles.json`). A list that may grow or shrink there, such as a gearbox's
//! ratios, says how many numbers it holds (`count`).
//!
//! A parameter that may be set for one thing, material or place alone says where (`scopes`)
//! and whether an edit shows at once (`apply`): it is a live setting (`scoped`). Its value may
//! be null, each thing's own, and then it says what kind of value it takes (`kind`).

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::RwLock;

/// The schema every record table names.
pub const SCHEMA: &str = "eo-material-records/1";

/// The shared table, under `native/`: ids are `<family>/<name>`, for any car or building.
pub const SHARED: &str = "eo-assets/data/materials.json";

/// The shared table's set name.
pub const SHARED_SET: &str = "shared";

static SHARED_NOW: RwLock<Option<&'static RecordSet>> = RwLock::new(None);

/// The shared table as this run read it, checked.
pub fn shared() -> Result<&'static RecordSet> {
    if let Some(set) = *SHARED_NOW.read().unwrap_or_else(|e| e.into_inner()) {
        return Ok(set);
    }
    let set = crate::tables::parsed("eo-assets/data/materials.json", |text| shared_of(text, SHARED)).context(SHARED)?;
    Ok(SHARED_NOW.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| Box::leak(Box::new(set))))
}

fn shared_of(text: &str, path: &str) -> Result<RecordSet> {
    let set = RecordSet::whole(text, crate::tables::builtin(path))?;
    ensure!(set.set == SHARED_SET, "the set is {:?}, not {SHARED_SET:?}", set.set);
    Ok(set)
}

/// A table that uses the shared one was refused for `why`: from now on the shared table is the
/// copy built into the binary. False when it is already, or there is none: the fault is the
/// table's own.
pub fn shared_from_build(why: &anyhow::Error) -> bool {
    let Some(set) = crate::tables::builtin(SHARED).and_then(|copy| shared_of(copy, SHARED).ok()) else { return false };
    if shared().is_ok_and(|now| *now == set) {
        return false;
    }
    eprintln!("data: {SHARED} is not used: {why:#}; the copy built into this binary stands");
    *SHARED_NOW.write().unwrap_or_else(|e| e.into_inner()) = Some(Box::leak(Box::new(set)));
    true
}

/// One table of records.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RecordSet {
    pub schema: String,
    /// What the set covers (`car`).
    pub set: String,
    #[serde(default)]
    pub about: String,
    pub records: Vec<Record>,
}

/// One material.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Record {
    /// Unique in its set (`car/paint/metallic-ruby`).
    pub id: String,
    /// The shading family that draws it (`paint`, `glass`, ...).
    pub master: String,
    /// SU1's validator class (eo-render `surface_ranges::PBR_CLASSES`), when the record
    /// is a surface the validator ranges.
    #[serde(default)]
    pub class: Option<String>,
    /// The record, shared or of its own set, whose parameters this one has where it sets
    /// none itself.
    #[serde(default)]
    pub uses: Option<String>,
    /// The source of every parameter that names none.
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub params: BTreeMap<String, Param>,
    /// How it changes when wet.
    #[serde(default)]
    pub wet: BTreeMap<String, Param>,
    /// How it ages.
    #[serde(default)]
    pub age: BTreeMap<String, Param>,
    /// The parameters that came from `uses`, as [`field_name`] names them.
    #[serde(skip)]
    pub taken: BTreeSet<String>,
}

/// A parameter's name in its record: one of `params` its own, others `wet.<name>`, `age.<name>`.
pub fn field_name(group: &str, name: &str) -> String {
    if group == "params" { name.to_owned() } else { format!("{group}.{name}") }
}

/// A parameter: a bare value, or the value with its bounds, unit, shader constant and source.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub value: Value,
    /// Measured or physical bounds every component lies in.
    pub bounds: Option<[f64; 2]>,
    /// How many numbers a list may hold, for one an edit may lengthen or shorten.
    pub count: Option<[usize; 2]>,
    pub unit: Option<String>,
    /// The shader constant this value sets (`AG_CAR_COAT_NEW`).
    pub wgsl: Option<String>,
    pub source: Option<String>,
    pub note: Option<String>,
    /// What it holds, where the value alone does not say.
    pub kind: Option<Kind>,
    /// The names a `name` may be; none: any.
    pub choices: Vec<String>,
    /// Where a live setting may be set (`scoped`). None: the record's value holds everywhere.
    pub scopes: Vec<Reach>,
    /// When an edit to a live setting shows.
    pub apply: Apply,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Value {
    Number(f64),
    Vector(Vec<f64>),
    /// An sRGB colour, `#RRGGBB`, or a name (`Kind::Name`).
    Text(String),
    Flag(bool),
    /// Null: each thing's own.
    Own,
}

/// What a parameter holds.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Number,
    Numbers,
    Color,
    Flag,
    Name,
}

/// Where a live setting may be set. `Place` is every kind of place.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Reach {
    Object,
    Asset,
    Material,
    Place,
    Building,
    Block,
    Area,
    City,
    Climate,
    World,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Apply {
    /// The running game takes an edit.
    #[default]
    Live,
    /// The value is read once, at start.
    Restart,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FullParam {
    value: Value,
    #[serde(default)]
    bounds: Option<[f64; 2]>,
    #[serde(default)]
    count: Option<[usize; 2]>,
    #[serde(default)]
    unit: Option<String>,
    #[serde(default)]
    wgsl: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    note: Option<String>,
    #[serde(default)]
    kind: Option<Kind>,
    #[serde(default)]
    choices: Vec<String>,
    #[serde(default)]
    scopes: Vec<Reach>,
    #[serde(default)]
    apply: Apply,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ParamRepr {
    Full(FullParam),
    Bare(Value),
}

impl<'de> Deserialize<'de> for Param {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        Ok(match ParamRepr::deserialize(d)? {
            ParamRepr::Full(f) => Param {
                value: f.value,
                bounds: f.bounds,
                count: f.count,
                unit: f.unit,
                wgsl: f.wgsl,
                source: f.source,
                note: f.note,
                kind: f.kind,
                choices: f.choices,
                scopes: f.scopes,
                apply: f.apply,
            },
            ParamRepr::Bare(value) => Param {
                value,
                bounds: None,
                count: None,
                unit: None,
                wgsl: None,
                source: None,
                note: None,
                kind: None,
                choices: vec![],
                scopes: vec![],
                apply: Apply::Live,
            },
        })
    }
}

/// What a source string says about its number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// A standard, paper or publisher's page.
    Cited,
    /// Read from data or a photograph.
    Measured,
    /// Worked out from other numbers or physics.
    Derived,
    /// A design figure, measured in the plan's step `CM<step>`.
    Estimate { step: u32 },
    /// A design figure no plan step measures yet; its source says why it was chosen.
    OpenEstimate,
}

/// The status a source string names, or why it names none.
pub fn status(source: &str) -> Result<Status> {
    let s = source.trim();
    ensure!(!s.is_empty(), "an empty source");
    if let Some(reason) = s.strip_prefix("estimate:") {
        ensure!(reason.trim().chars().count() >= 8, "an estimate no step measures says why: \"estimate: <reason>\", not {s:?}");
        return Ok(Status::OpenEstimate);
    }
    if let Some(rest) = s.strip_prefix("estimate") {
        let rest = rest
            .strip_prefix(", measured in CM")
            .ok_or_else(|| anyhow!("an estimate says where it is measured: \"estimate, measured in CM<n>\" (or, with no step, why: \"estimate: <reason>\"), not {s:?}"))?;
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        ensure!(!digits.is_empty(), "an estimate names its step's number: {s:?}");
        let tail = &rest[digits.len()..];
        ensure!(tail.is_empty() || tail.starts_with(':') || tail.starts_with(';') || tail.starts_with(' '), "an estimate's step is a number: {s:?}");
        return Ok(Status::Estimate { step: digits.parse()? });
    }
    if let Some(rest) = s.strip_prefix("measured:") {
        ensure!(!rest.trim().is_empty(), "a measurement says what was measured: {s:?}");
        return Ok(Status::Measured);
    }
    if let Some(rest) = s.strip_prefix("derived:") {
        ensure!(!rest.trim().is_empty(), "a derivation says how: {s:?}");
        return Ok(Status::Derived);
    }
    ensure!(s.chars().count() >= 8, "a citation names its source: {s:?}");
    Ok(Status::Cited)
}

impl Value {
    /// Its components: a number is one, a colour three (byte / 255, as sRGB), on or off 1 or 0.
    pub fn components(&self) -> Result<Vec<f64>> {
        Ok(match self {
            Value::Number(n) => vec![*n],
            Value::Vector(v) => v.clone(),
            Value::Text(t) => hex(t)?.iter().map(|&b| f64::from(b) / 255.0).collect(),
            Value::Flag(on) => vec![f64::from(u8::from(*on))],
            Value::Own => bail!("null, each thing's own"),
        })
    }
}

/// `#RRGGBB` as bytes.
pub fn hex(text: &str) -> Result<[u8; 3]> {
    let h = text.strip_prefix('#').ok_or_else(|| anyhow!("a colour is #RRGGBB: {text:?}"))?;
    ensure!(h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit()), "a colour is #RRGGBB: {text:?}");
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap();
    Ok([byte(0), byte(2), byte(4)])
}

impl Param {
    /// What it holds.
    pub fn kind(&self) -> Option<Kind> {
        self.kind.or(match &self.value {
            Value::Number(_) => Some(Kind::Number),
            Value::Vector(_) => Some(Kind::Numbers),
            Value::Text(_) => Some(Kind::Color),
            Value::Flag(_) => Some(Kind::Flag),
            Value::Own => None,
        })
    }

    /// Whether `value` is one this parameter may hold: its kind, how many, and its bounds.
    pub fn accepts(&self, value: &Value) -> Result<()> {
        let kind = self.kind().ok_or_else(|| anyhow!("null, with no kind"))?;
        let numbers = match (kind, value) {
            (Kind::Number, Value::Number(n)) => std::slice::from_ref(n),
            (Kind::Numbers, Value::Vector(v)) => {
                match (self.count, &self.value) {
                    (Some([lo, hi]), _) => ensure!((lo..=hi).contains(&v.len()), "{lo} to {hi} numbers, not {}", v.len()),
                    (None, Value::Vector(own)) => ensure!(own.len() == v.len(), "{} numbers, not {}", own.len(), v.len()),
                    _ => {}
                }
                v
            }
            (Kind::Color, Value::Text(t)) => return hex(t).map(drop),
            (Kind::Flag, Value::Flag(_)) => return Ok(()),
            (Kind::Name, Value::Text(t)) => {
                ensure!(!t.trim().is_empty(), "a name is empty");
                ensure!(self.choices.is_empty() || self.choices.contains(t), "{t:?} is not one of {}", self.choices.join(", "));
                return Ok(());
            }
            _ => bail!(
                "it is {}",
                match kind {
                    Kind::Number => "a number",
                    Kind::Numbers => "a list of numbers",
                    Kind::Color => "a #RRGGBB colour",
                    Kind::Flag => "true or false",
                    Kind::Name => "a name",
                }
            ),
        };
        ensure!(!numbers.is_empty() && numbers.iter().all(|v| (*v as f32).is_finite()), "no value, or one the GPU cannot hold");
        if let Some([lo, hi]) = self.bounds {
            ensure!(numbers.iter().all(|v| (lo..=hi).contains(v)), "outside its bounds {lo}..{hi}");
        }
        Ok(())
    }

    pub fn number(&self) -> Result<f64> {
        match &self.value {
            Value::Number(n) => Ok(*n),
            v => bail!("a number, not {v:?}"),
        }
    }
    pub fn colour(&self) -> Result<&str> {
        match &self.value {
            Value::Text(t) => hex(t).map(|_| t.as_str()),
            v => bail!("a #RRGGBB colour, not {v:?}"),
        }
    }
}

impl Record {
    /// Every parameter, with its group (`params`, `wet`, `age`) and name.
    pub fn all(&self) -> impl Iterator<Item = (&'static str, &String, &Param)> {
        self.params
            .iter()
            .map(|(k, p)| ("params", k, p))
            .chain(self.wet.iter().map(|(k, p)| ("wet", k, p)))
            .chain(self.age.iter().map(|(k, p)| ("age", k, p)))
    }

    /// A parameter of `params` by name.
    pub fn param(&self, name: &str) -> Result<&Param> {
        self.params.get(name).with_context(|| format!("{}: no parameter {name}", self.id))
    }

    /// The source a parameter answers to: its own, else its record's.
    pub fn source_of<'a>(&'a self, p: &'a Param) -> Option<&'a str> {
        p.source.as_deref().or(self.source.as_deref())
    }

    /// Have `shared`'s parameters, as they are now, where this record sets none itself.
    pub fn take(&mut self, shared: &Record) {
        for (group, name, p) in shared.all() {
            let to = match group {
                "params" => &mut self.params,
                "wet" => &mut self.wet,
                _ => &mut self.age,
            };
            let field = field_name(group, name);
            if !to.contains_key(name) || self.taken.contains(&field) {
                to.insert(name.clone(), Param { source: shared.source_of(p).map(str::to_owned), ..p.clone() });
                self.taken.insert(field);
            }
        }
    }
}

impl RecordSet {
    /// Parse and check a table. Records that use a shared one get its parameters.
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_with(text, shared)
    }

    /// [`parse`](Self::parse) against another shared table, asked for only when a record uses one.
    pub fn parse_with<'a>(text: &str, shared: impl FnOnce() -> Result<&'a RecordSet>) -> Result<Self> {
        let mut set: RecordSet = serde_json::from_str(text).context("material records")?;
        if set.set != SHARED_SET {
            let shared = if set.uses_shared() { Some(shared()?) } else { None };
            set.resolve(shared)?;
        }
        set.check()?;
        Ok(set)
    }

    /// [`parse`](Self::parse), and nothing of `copy` (the table as the program was built with it)
    /// is gone: the program reads its records and values by name.
    pub fn whole(text: &str, copy: Option<&str>) -> Result<Self> {
        let set = Self::parse(text)?;
        if let Some(copy) = copy.filter(|c| *c != text) {
            let copy: RecordSet = serde_json::from_str(copy).context("the built-in copy")?;
            let has = |id: &str, group: &str, name: &str| set.get(id).is_some_and(|r| r.all().any(|(g, k, _)| g == group && k == name));
            let gone: Vec<String> = copy
                .records
                .iter()
                .flat_map(|r| r.all().filter(|(g, k, _)| !has(&r.id, g, k)).map(|(g, k, _)| format!("{}.{g}.{k}", r.id)))
                .collect();
            ensure!(gone.is_empty(), "missing: {}", gone.join(", "));
        }
        Ok(set)
    }

    /// Whether any record uses one that is not in this set.
    pub fn uses_shared(&self) -> bool {
        self.records.iter().filter_map(|r| r.uses.as_deref()).any(|id| self.get(id).is_none())
    }

    fn resolve(&mut self, shared: Option<&RecordSet>) -> Result<()> {
        let mut errors = vec![];
        let used: BTreeSet<_> = self.records.iter().filter_map(|r| r.uses.clone()).collect();
        let own: Vec<Record> = used.iter().filter_map(|id| self.get(id)).cloned().collect();
        for r in &mut self.records {
            let Some(id) = r.uses.clone() else { continue };
            match own.iter().find(|r| r.id == id).or_else(|| shared.and_then(|s| s.get(&id))) {
                None => errors.push(format!("{} uses {id}, which is not in its own table or the shared table ({SHARED})", r.id)),
                Some(s) if s.uses.is_some() => errors.push(format!("{} uses {id}, which uses {}: a record that is used uses no other", r.id, s.uses.as_deref().unwrap_or_default())),
                Some(s) if s.master != r.master => errors.push(format!("{} (master {}) uses {id} (master {})", r.id, r.master, s.master)),
                Some(s) => r.take(s),
            }
        }
        ensure!(errors.is_empty(), "material records ({}): {}", self.set, errors.join("; "));
        Ok(())
    }

    /// The shared table's own rules.
    fn check_shared(&self, errors: &mut Vec<String>) {
        for r in &self.records {
            if r.id.split('/').count() != 2 || r.id.split('/').any(|p| p.is_empty()) {
                errors.push(format!("{}: a shared record is <family>/<name>", r.id));
            }
            if let Some(next) = &r.uses {
                let mut path = vec![r.id.as_str()];
                let mut at = Some(next.as_str());
                while let Some(id) = at {
                    let seen = path.contains(&id);
                    path.push(id);
                    if seen {
                        break;
                    }
                    at = self.get(id).and_then(|r| r.uses.as_deref());
                }
                errors.push(format!("{}: a shared record uses no other", path.join(" uses ")));
            }
            for (group, name, p) in r.all() {
                if let Some(w) = &p.wgsl {
                    errors.push(format!("{}.{group}.{name}: a shared record sets no shader constant ({w})", r.id));
                }
            }
            // A pane (`tv_<product>`, `reflect_<product>`) passes and mirrors at most the light there is.
            for (name, tv) in &r.params {
                if let Some(product) = name.strip_prefix("tv_")
                    && let Some(reflect) = r.params.get(&format!("reflect_{product}"))
                    && let (Ok(tv), Ok(reflect)) = (tv.number(), reflect.number())
                    && !(tv + reflect <= 1.0)
                {
                    errors.push(format!("{}: {name} {tv} and reflect_{product} {reflect} add up to more than 1", r.id));
                }
            }
        }
    }

    /// The record `id`.
    pub fn get(&self, id: &str) -> Option<&Record> {
        self.records.iter().find(|r| r.id == id)
    }

    /// Every parameter that sets a shader constant: (constant, record, parameter).
    pub fn shader_constants(&self) -> impl Iterator<Item = (&str, &Record, &Param)> {
        self.records.iter().flat_map(|r| r.all().filter_map(move |(_, _, p)| p.wgsl.as_deref().map(|w| (w, r, p))))
    }

    /// The table's rules: its schema; unique ids; every parameter sourced (its own source or
    /// its record's, by [`status`]); values inside their bounds; each shader constant set once.
    pub fn check(&self) -> Result<()> {
        ensure!(self.schema == SCHEMA, "material records: schema {:?}, expected {SCHEMA:?}", self.schema);
        ensure!(!self.set.trim().is_empty(), "material records: the set has no name");
        let mut ids = BTreeSet::new();
        let mut constants = BTreeSet::new();
        let mut errors = vec![];
        for r in &self.records {
            if r.id.trim().is_empty() || !ids.insert(r.id.as_str()) {
                errors.push(format!("record id {:?} is empty or used twice", r.id));
            }
            if r.master.trim().is_empty() {
                errors.push(format!("{}: no master", r.id));
            }
            if let Some(s) = &r.source
                && let Err(e) = status(s)
            {
                errors.push(format!("{}: {e}", r.id));
            }
            for (group, name, p) in r.all() {
                let at = format!("{}.{group}.{name}", r.id);
                match r.source_of(p) {
                    None => errors.push(format!("{at}: no source (its own or its record's)")),
                    Some(s) => {
                        if let Err(e) = status(s) {
                            errors.push(format!("{at}: {e}"));
                        }
                    }
                }
                if p.value == Value::Own || p.kind.is_some() || !p.choices.is_empty() {
                    // Only a setting's: a shader constant and a cooked value are numbers.
                    let own = p.value == Value::Own;
                    if p.scopes.is_empty() || p.wgsl.is_some() {
                        errors.push(format!("{at}: null, a kind or choices are for a live setting (scopes), which sets no shader constant"));
                    } else if own && p.kind.is_none() {
                        errors.push(format!("{at}: null, so its kind must be given"));
                    } else if own && matches!(p.kind, Some(Kind::Number | Kind::Numbers)) && p.bounds.is_none() {
                        errors.push(format!("{at}: null, so its bounds must be given"));
                    } else if !own && let Err(e) = p.accepts(&p.value) {
                        errors.push(format!("{at}: {e}"));
                    }
                    continue;
                }
                let values = match p.value.components() {
                    Ok(v) => v,
                    Err(e) => {
                        errors.push(format!("{at}: {e}"));
                        continue;
                    }
                };
                if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
                    errors.push(format!("{at}: no value, or one not finite"));
                }
                if let Some([lo, hi]) = p.count
                    && !(matches!(p.value, Value::Vector(_)) && (lo..=hi).contains(&values.len()))
                {
                    errors.push(format!("{at}: not a list of {lo} to {hi} numbers"));
                }
                if let Some([lo, hi]) = p.bounds {
                    if !(lo <= hi) {
                        errors.push(format!("{at}: bounds {lo}..{hi}"));
                    } else if let Some(v) = values.iter().find(|v| !(lo..=hi).contains(*v)) {
                        errors.push(format!("{at}: {v} outside its bounds {lo}..{hi}"));
                    }
                }
                if let Some(w) = &p.wgsl
                    && !constants.insert(w.as_str())
                {
                    errors.push(format!("{at}: shader constant {w} set twice"));
                }
            }
        }
        if self.set == SHARED_SET {
            self.check_shared(&mut errors);
        }
        ensure!(errors.is_empty(), "material records ({}): {}", self.set, errors.join("; "));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(records: &str) -> String {
        format!("{{\"schema\": \"{SCHEMA}\", \"set\": \"test\", \"records\": [{records}]}}")
    }

    #[test]
    fn material_record_sources_name_a_citation_a_measurement_or_the_step_that_measures_them() {
        assert_eq!(status("estimate, measured in CM4").unwrap(), Status::Estimate { step: 4 });
        assert_eq!(status("estimate, measured in CM11: the crash fixture").unwrap(), Status::Estimate { step: 11 });
        assert_eq!(status("estimate: dark tint with a solar film").unwrap(), Status::OpenEstimate);
        assert_eq!(status("measured: Commons photo, the lower band's mean").unwrap(), Status::Measured);
        assert_eq!(status("derived: sqrt(1e5)").unwrap(), Status::Derived);
        assert_eq!(status("49 CFR 571.205 (FMVSS 205), 70 % light through").unwrap(), Status::Cited);
        for bad in ["", "  ", "estimate", "estimate, measured later", "estimate, measured in CM", "estimate, measured in CMx", "estimate:", "estimate: ", "estimate: tbd", "measured:", "derived: ", "tbd"] {
            assert!(status(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn material_record_parses_bare_and_full_parameters() {
        let set = RecordSet::parse(&table(
            r##"{"id": "a", "master": "paint", "source": "estimate, measured in CM4",
                "params": {"color": "#CF353B", "roughness": 0.39, "tint": [0.1, 0.2, 0.3],
                           "coat": {"value": 0.04, "bounds": [0.03, 0.05], "wgsl": "AG_X", "source": "derived: test"}},
                "age": {"coat_old": {"value": 0.12, "wgsl": "AG_Y"}}}"##,
        ))
        .unwrap();
        let r = set.get("a").unwrap();
        assert_eq!(r.param("color").unwrap().colour().unwrap(), "#CF353B");
        assert_eq!(r.param("roughness").unwrap().number().unwrap(), 0.39);
        assert_eq!(r.param("tint").unwrap().value.components().unwrap(), vec![0.1, 0.2, 0.3]);
        assert_eq!(r.source_of(r.param("coat").unwrap()), Some("derived: test"));
        assert_eq!(r.source_of(&r.age["coat_old"]), Some("estimate, measured in CM4"));
        let mut consts: Vec<_> = set.shader_constants().map(|(w, _, _)| w).collect();
        consts.sort();
        assert_eq!(consts, ["AG_X", "AG_Y"]);
        assert_eq!(Value::Text("#FF0080".into()).components().unwrap(), vec![1.0, 0.0, 128.0 / 255.0]);
    }

    /// The checks are checked: each planted fault is refused, naming the parameter.
    #[test]
    fn material_record_refuses_unsourced_unbounded_and_duplicate_entries() {
        for (records, says) in [
            (r#"{"id": "a", "master": "paint", "params": {"r": 0.4}}"#, "a.params.r: no source"),
            (r#"{"id": "a", "master": "paint", "params": {"r": {"value": 0.4, "source": "estimate"}}}"#, "a.params.r: an estimate says"),
            (r#"{"id": "a", "master": "paint", "source": "derived: x", "params": {"r": {"value": 0.4, "bounds": [0.5, 1]}}}"#, "outside its bounds"),
            (r##"{"id": "a", "master": "paint", "source": "derived: x", "params": {"c": "#12345"}}"##, "#RRGGBB"),
            (r#"{"id": "a", "master": "paint", "source": "derived: x"}, {"id": "a", "master": "glass", "source": "derived: x"}"#, "used twice"),
            (r#"{"id": "a", "master": "paint", "source": "derived: x", "params": {"p": {"value": 1, "wgsl": "AG_X"}}, "wet": {"q": {"value": 2, "wgsl": "AG_X"}}}"#, "AG_X set twice"),
            (r#"{"id": "a", "master": "", "source": "derived: x"}"#, "a: no master"),
        ] {
            let e = RecordSet::parse(&table(records)).unwrap_err().to_string();
            assert!(e.contains(says), "{says}: {e}");
        }
        assert!(RecordSet::parse(&table(r#"{"id": "a", "master": "paint", "colour": 1}"#)).is_err(), "unknown fields are refused");
        assert!(RecordSet::parse(&format!("{{\"schema\": \"other/1\", \"set\": \"t\", \"records\": []}}")).is_err());
    }

    fn shared_table(records: &str) -> Result<RecordSet> {
        RecordSet::parse(&table(records).replacen("\"test\"", "\"shared\"", 1))
    }

    /// A record has the shared parameters and sources, and its own over them.
    #[test]
    fn material_record_uses_a_shared_record_under_its_own_fields() {
        let shared = shared_table(
            r##"{"id": "metal/chrome", "master": "opaque", "source": "derived: shared",
                "params": {"color": "#D3D4D6", "roughness": {"value": 0.15, "bounds": [0, 1], "source": "derived: polished"}}, "wet": {"roughness": 0.1}}"##,
        )
        .unwrap();
        let set = RecordSet::parse_with(
            &table(r#"{"id": "a", "master": "opaque", "uses": "metal/chrome"},
                      {"id": "b", "master": "opaque", "uses": "metal/chrome", "source": "derived: own", "params": {"roughness": 0.3, "grain": 0.1}}"#),
            || Ok(&shared),
        )
        .unwrap();
        let (a, b, chrome) = (set.get("a").unwrap(), set.get("b").unwrap(), shared.get("metal/chrome").unwrap());
        assert_eq!(a.param("roughness").unwrap(), chrome.param("roughness").unwrap());
        assert_eq!(a.source_of(a.param("color").unwrap()), Some("derived: shared"));
        assert_eq!(a.taken.iter().collect::<Vec<_>>(), ["color", "roughness", "wet.roughness"]);
        assert_eq!((b.param("roughness").unwrap().number().unwrap(), b.source_of(b.param("roughness").unwrap())), (0.3, Some("derived: own")));
        assert_eq!(b.source_of(b.param("color").unwrap()), Some("derived: shared"), "a taken value keeps its own source");
        assert_eq!(b.taken.iter().collect::<Vec<_>>(), ["color", "wet.roughness"]);
        // no `uses`: the shared table is not even asked for
        RecordSet::parse_with(&table(r#"{"id": "a", "master": "paint", "source": "derived: x"}"#), || bail!("read")).unwrap();
    }

    #[test]
    fn material_record_refuses_a_missing_target_another_master_a_chain_and_a_cycle() {
        let shared = shared_table(r#"{"id": "metal/chrome", "master": "opaque", "source": "derived: x", "params": {"r": 0.1}}"#).unwrap();
        for (record, says) in [
            (r#"{"id": "a", "master": "opaque", "uses": "metal/none"}"#, "a uses metal/none, which is not in its own table or the shared table"),
            (r#"{"id": "b", "master": "opaque", "uses": "metal/chrome"}, {"id": "a", "master": "opaque", "uses": "b"}"#, "a uses b, which uses metal/chrome: a record that is used uses no other"),
            (r#"{"id": "a", "master": "opaque", "uses": "a"}"#, "a uses a, which uses a"),
            (r#"{"id": "a", "master": "glass", "uses": "metal/chrome"}"#, "a (master glass) uses metal/chrome (master opaque)"),
            (r#"{"id": "a", "master": "opaque", "uses": "metal/chrome", "params": {"r": 0.2}}"#, "a.params.r: no source"),
        ] {
            let e = RecordSet::parse_with(&table(record), || Ok(&shared)).unwrap_err().to_string();
            assert!(e.contains(says), "{says}: {e}");
        }
        for (records, says) in [
            (r#"{"id": "m/a", "master": "x", "uses": "m/b"}, {"id": "m/b", "master": "x"}"#, "m/a uses m/b: a shared record uses no other"),
            (r#"{"id": "m/a", "master": "x", "uses": "m/b"}, {"id": "m/b", "master": "x", "uses": "m/a"}"#, "m/a uses m/b uses m/a"),
            (r#"{"id": "m/a", "master": "x", "uses": "m/a"}"#, "m/a uses m/a"),
            (r#"{"id": "car/finish/a", "master": "x"}"#, "<family>/<name>"),
            (r#"{"id": "m/a", "master": "x", "source": "derived: x", "params": {"r": {"value": 1, "wgsl": "AG_X"}}}"#, "AG_X"),
            (r#"{"id": "glass/a", "master": "glass", "source": "derived: x", "params": {"tv_a": 0.95, "reflect_a": 0.08}}"#, "add up to more than 1"),
        ] {
            let e = shared_table(records).unwrap_err().to_string();
            assert!(e.contains(says), "{says}: {e}");
        }
        assert!(RecordSet::parse(&table(r#"{"id": "a", "master": "x", "taken": ["r"]}"#)).is_err(), "`taken` is worked out, never written");
    }

    /// A record of its own set is used as a shared one is, and the shared table is not asked for.
    #[test]
    fn material_record_uses_a_record_of_its_own_set() {
        let set = RecordSet::parse_with(
            &table(r#"{"id": "taxi", "master": "vehicle", "uses": "sedan", "source": "derived: own", "params": {"mass": 3}},
                      {"id": "sedan", "master": "vehicle", "source": "derived: x", "params": {"mass": 2, "gears": {"value": [3, 2, 1], "count": [1, 4]}}}"#),
            || bail!("read"),
        )
        .unwrap();
        let taxi = set.get("taxi").unwrap();
        assert_eq!(taxi.param("mass").unwrap().number().unwrap(), 3.0);
        assert_eq!(taxi.param("gears").unwrap().value, Value::Vector(vec![3.0, 2.0, 1.0]));
        assert_eq!(taxi.taken.iter().collect::<Vec<_>>(), ["gears"]);
        let e = RecordSet::parse(&table(r#"{"id": "a", "master": "x", "source": "derived: x", "params": {"g": {"value": [1, 2, 3], "count": [1, 2]}}}"#)).unwrap_err().to_string();
        assert!(e.contains("a.params.g: not a list of 1 to 2 numbers"), "{e}");
    }

    /// The table that ships, and the six window glasses' numbers as the windows were made with.
    #[test]
    fn material_record_shared_table_loads_with_the_window_glasses() {
        let set = shared().unwrap();
        for (id, a, b, dirt, tint) in [
            ("glass/home", [0.89, 0.08], [0.78, 0.14], 1.0, [1.0, 1.0, 1.0]),
            ("glass/shop", [0.91, 0.08], [0.78, 0.14], 0.5, [1.0, 1.0, 1.0]),
            ("glass/market", [0.98, 0.01], [0.92, 0.02], 0.5, [1.0, 1.0, 1.0]),
            ("glass/office", [0.63, 0.15], [0.47, 0.32], 1.0, [0.97, 1.0, 1.0]),
            ("glass/office_tinted", [0.40, 0.07], [0.30, 0.07], 1.0, [1.0, 1.0, 1.0]),
            ("glass/office_mirror", [0.46, 0.36], [0.25, 0.36], 1.0, [1.0, 1.0, 1.0]),
        ] {
            let r = set.get(id).unwrap_or_else(|| panic!("{id}"));
            let n = |k: &str| r.param(k).unwrap().number().unwrap();
            assert_eq!(([n("tv_a"), n("reflect_a")], [n("tv_b"), n("reflect_b")], n("dirt")), (a, b, dirt), "{id}");
            assert_eq!(r.param("tint").unwrap().value, Value::Vector(tint.to_vec()), "{id}");
        }
        let estimate = |id: &str, field: &str| {
            let r = set.get(id).unwrap();
            status(r.source_of(r.param(field).unwrap()).unwrap()).unwrap() == Status::OpenEstimate
        };
        for (id, field) in [("glass/shop", "dirt"), ("glass/market", "dirt"), ("glass/office", "tint"), ("glass/office_tinted", "tv_b"), ("glass/office_mirror", "reflect_b")] {
            assert!(estimate(id, field), "{id}.{field} is marked an estimate");
        }
        assert!(!estimate("glass/home", "tv_a"));
    }
}
