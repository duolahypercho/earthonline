//! The vegetation programme's one trait database for every plant (spec 4.1-4.4):
//! a global `taxon` record and a local `taxon@city` record, resolved in one
//! order, read by the tree generator and the ground-plant generator alike.
//! So far the global record only: the plants of `data/regional-plants-v1.json`
//! (each cites its sources there). A plant added to that file needs an `id`,
//! a `latin` name and a `form`; what it omits is derived from the file's other
//! plants, never from a constant here.

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Form {
    Broadleaf,
    Conifer,
    Palm,
    Shrub,
    Herb,
}

impl Form {
    pub fn is_tree(self) -> bool {
        matches!(self, Form::Broadleaf | Form::Conifer | Form::Palm)
    }
}

/// The season habit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cycle {
    Deciduous,
    Evergreen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Leaves {
    Broadleaved,
    Needleleaved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Light {
    FullSun,
    PartShade,
}

/// What draws the plant: a street-tree form (the SF table's `streetForm` names),
/// a ground-plant species id, or nothing yet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Draw {
    Street(String),
    Ground(String),
    None,
}

/// A plant as the file states it.
#[derive(Clone, Debug, Deserialize)]
pub struct RawPlant {
    pub id: String,
    pub latin: String,
    pub form: Form,
    /// Its native range, as its source gives it.
    pub native: Option<String>,
    #[serde(default)]
    pub aka: Vec<String>,
    pub cycle: Option<Cycle>,
    pub leaves: Option<Leaves>,
    /// The mature range; either end may be null.
    pub height_m: Option<[Option<f32>; 2]>,
    pub crown_m: Option<[Option<f32>; 2]>,
    pub leaf_len_cm: Option<[Option<f32>; 2]>,
    #[serde(default)]
    pub light: Vec<Light>,
    pub draw: Option<String>,
}

#[derive(Clone, Debug)]
pub struct PlantType {
    pub id: String,
    pub latin: String,
    pub aka: Vec<String>,
    pub form: Form,
    pub native: Option<String>,
    /// None: the sources read do not say.
    pub cycle: Option<Cycle>,
    pub leaves: Leaves,
    pub height_m: [f32; 2],
    pub crown_m: [f32; 2],
    pub leaf_len_cm: [Option<f32>; 2],
    pub light: Vec<Light>,
    /// Leaf transmittance over reflectance per band (the file's `meta`).
    pub leaf_t_over_r: [f32; 3],
    pub draw: Draw,
}

fn both(r: Option<[Option<f32>; 2]>) -> Option<[f32; 2]> {
    match r {
        Some([Some(lo), Some(hi)]) => Some([lo, hi]),
        _ => None,
    }
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied()
}

/// The median of `f` over the plants of `form`, else over all plants.
fn typical(raw: &[RawPlant], form: Form, f: impl Fn(&RawPlant) -> Option<f32>) -> Option<f32> {
    median(raw.iter().filter(|p| p.form == form).filter_map(&f).collect())
        .or_else(|| median(raw.iter().filter_map(&f).collect()))
}

/// A range from what the file gives: a missing end by the usual low/high ratio,
/// a missing range by the usual range.
fn range(raw: &[RawPlant], form: Form, own: Option<[Option<f32>; 2]>, pick: fn(&RawPlant) -> Option<[Option<f32>; 2]>) -> Option<[f32; 2]> {
    let ratio = || typical(raw, form, |p| both(pick(p)).map(|[lo, hi]| lo / hi));
    match own.unwrap_or([None, None]) {
        [Some(lo), Some(hi)] => Some([lo, hi]),
        [None, Some(hi)] => Some([hi * ratio()?, hi]),
        [Some(lo), None] => Some([lo, lo / ratio()?]),
        [None, None] => Some([
            typical(raw, form, |p| both(pick(p)).map(|r| r[0]))?,
            typical(raw, form, |p| both(pick(p)).map(|r| r[1]))?,
        ]),
    }
}

/// Every plant with every trait the drawing needs. What a plant omits is derived
/// from the plants `typical_from` names (all of them when it names none), so a
/// plant added later never moves another's size.
pub fn resolve(raw: &[RawPlant], typical_from: &[String], leaf_t_over_r: [f32; 3]) -> Result<Vec<PlantType>> {
    let named: Vec<RawPlant> = raw.iter().filter(|p| typical_from.contains(&p.id)).cloned().collect();
    let basis = if named.is_empty() { raw } else { &named };
    raw.iter()
        .map(|p| {
            let height_m = range(basis, p.form, p.height_m, |p| p.height_m)
                .with_context(|| format!("{}: no height and none to derive one from", p.id))?;
            let crown_m = match (p.crown_m, p.form, p.leaf_len_cm) {
                (Some([Some(_), _] | [_, Some(_)]), ..) => range(basis, p.form, p.crown_m, |p| p.crown_m),
                // a palm's crown spans at most two fronds.
                (_, Form::Palm, Some([lo, Some(hi)])) => Some([lo.unwrap_or(hi) * 0.02, hi * 0.02]),
                _ => typical(basis, p.form, |p| {
                    let (h, c) = (both(p.height_m)?, both(p.crown_m)?);
                    Some((c[0] + c[1]) / (h[0] + h[1]))
                })
                .map(|k| [height_m[0] * k, height_m[1] * k]),
            }
            .with_context(|| format!("{}: no crown and none to derive one from", p.id))?;
            let draw = match p.draw.as_deref().and_then(|d| d.split_once(':')) {
                Some(("street", form)) => Draw::Street(form.into()),
                Some(("ground", id)) => Draw::Ground(id.into()),
                _ => match p.form {
                    // the SF table's form for an unnamed tree, and for its conifers.
                    Form::Broadleaf => Draw::Street("street-full".into()),
                    Form::Conifer => Draw::Street("street-high".into()),
                    Form::Palm => Draw::Street("palm".into()),
                    Form::Shrub | Form::Herb => Draw::None,
                },
            };
            Ok(PlantType {
                id: p.id.clone(),
                latin: p.latin.clone(),
                aka: p.aka.clone(),
                form: p.form,
                native: p.native.clone(),
                cycle: p.cycle,
                leaves: p.leaves.unwrap_or(if p.form == Form::Conifer { Leaves::Needleleaved } else { Leaves::Broadleaved }),
                height_m,
                crown_m,
                leaf_len_cm: p.leaf_len_cm.unwrap_or([None, None]),
                light: p.light.clone(),
                leaf_t_over_r,
                draw,
            })
        })
        .collect()
}
