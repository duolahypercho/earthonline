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
//! - `measured: <what and where>`: read from data or a photograph;
//! - `derived: <how>`: worked out from other recorded numbers or from physics;
//! - anything else: a citation (a standard, a paper, a publisher's page).
//!
//! The first set is the cars' (`eo-agents/data/car-finishes.json`, CM2). SU1 and SU5
//! adopt the shape for every other material: SU5's friction, sound and map fields join
//! the record here when that step lands.

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// The schema every record table names.
pub const SCHEMA: &str = "eo-material-records/1";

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
}

/// A parameter: a bare value, or the value with its bounds, unit, shader constant and source.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub value: Value,
    /// Measured or physical bounds every component lies in.
    pub bounds: Option<[f64; 2]>,
    pub unit: Option<String>,
    /// The shader constant this value sets (`AG_CAR_COAT_NEW`).
    pub wgsl: Option<String>,
    pub source: Option<String>,
    pub note: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum Value {
    Number(f64),
    Vector(Vec<f64>),
    /// An sRGB colour, `#RRGGBB`.
    Text(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FullParam {
    value: Value,
    #[serde(default)]
    bounds: Option<[f64; 2]>,
    #[serde(default)]
    unit: Option<String>,
    #[serde(default)]
    wgsl: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    note: Option<String>,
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
            ParamRepr::Full(f) => Param { value: f.value, bounds: f.bounds, unit: f.unit, wgsl: f.wgsl, source: f.source, note: f.note },
            ParamRepr::Bare(value) => Param { value, bounds: None, unit: None, wgsl: None, source: None, note: None },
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
}

/// The status a source string names, or why it names none.
pub fn status(source: &str) -> Result<Status> {
    let s = source.trim();
    ensure!(!s.is_empty(), "an empty source");
    if let Some(rest) = s.strip_prefix("estimate") {
        let rest = rest
            .strip_prefix(", measured in CM")
            .ok_or_else(|| anyhow!("an estimate says where it is measured: \"estimate, measured in CM<n>\", not {s:?}"))?;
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
    /// Its components: a number is one, a colour three (byte / 255, as sRGB).
    pub fn components(&self) -> Result<Vec<f64>> {
        Ok(match self {
            Value::Number(n) => vec![*n],
            Value::Vector(v) => v.clone(),
            Value::Text(t) => hex(t)?.iter().map(|&b| f64::from(b) / 255.0).collect(),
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
}

impl RecordSet {
    /// Parse and check a table.
    pub fn parse(text: &str) -> Result<Self> {
        let set: RecordSet = serde_json::from_str(text).context("material records")?;
        set.check()?;
        Ok(set)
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
        assert_eq!(status("measured: Commons photo, the lower band's mean").unwrap(), Status::Measured);
        assert_eq!(status("derived: sqrt(1e5)").unwrap(), Status::Derived);
        assert_eq!(status("49 CFR 571.205 (FMVSS 205), 70 % light through").unwrap(), Status::Cited);
        for bad in ["", "  ", "estimate", "estimate, measured later", "estimate, measured in CM", "estimate, measured in CMx", "measured:", "derived: ", "tbd"] {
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
}
