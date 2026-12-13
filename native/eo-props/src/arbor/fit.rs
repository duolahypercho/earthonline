//! (`--arbor-fit`, with `--arbor2`; off by default, `--arbor-fit` turns it on) Each placed arbor
//! tree drawn by a grown variant of its own size class planned at the sizes of the trees it stands
//! for, stretched at most the lane brief's window (`FIT_RANGE`; the vegetation plan's section 4.7
//! asks for about 10 %, `PLAN_STRETCH`), at true leaf size.
//!
//! Without it a placed street tree takes the variant the furniture walk tagged it with and is
//! scaled uniformly to the height its street form draws at (`place`: `sy = scale[1] x street
//! height / grown height`). A young plane's variant (8.5 m x 0.62, a pollard x 0.74-0.84 of that)
//! drawn at its record's 9-12 m was stretched 1.7-2.5 times, leaves, limbs and trunk with it.
//!
//! With it, for every taxon alike (nothing here names a species):
//! * each variant keeps its size class and its maintenance history (`grow2::plan`: the same
//!   pollards, sheared domes and cut-back crowns, in the same shares), and is grown at the sizes of
//!   the inventory's trees of its class it stands for (`FitTable`, `grow2::plan_fit`): the drawn
//!   height, sizing diameter and drawn crown of the class's trees at the variant's place among
//!   them (`class_places`), each history spread over the class, so every class covers the heights
//!   its trees draw at;
//! * the walk gives a tree a variant of its own sizing diameter's size class first (as
//!   `--arbor2`), and among those one grown to about the height it is estimated to draw at
//!   (`super::assign_variants_fit`, `fitting_variants`), those planned for its own place first,
//!   its neighbours of its species still unlike it; `place` keeps that variant at every level
//!   (the far impostor's too) and stretches it from the height it stands for to the drawn height,
//!   held inside `FIT_RANGE` on every axis, so it draws at its own grown height against those
//!   trees (every history within 0.92-1.06 of them, the pollard's cut head 0.65-0.96);
//! * the near level's cards are never larger than the species' true leaf (`card_geo`: a card
//!   whose largest leaf would draw longer than the species table's longest leaf is held at that
//!   size), so with the stretch every drawn near leaf is within `FIT_RANGE[1]` of its true length.

use super::budget::SizeClass;
use super::cards::CardOptics;
use super::hero::{ArborSpecies, TAXA, Taxon};
use super::{VARIANTS, instance_hash, untag_variant};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// (`--arbor-fit`) The most a near card of species `sp` may draw at (its own size times the
/// level's leaf scale): the species table's longest leaf (`sf-tree-species-v1.json` `leaf.lengthCm`,
/// the row of the species' Latin name) over the longest leaf the card was baked with (the cards'
/// provenance `leafLengthM`). None where either is missing (no hold).
pub fn true_leaf_scale(sp: &ArborSpecies, optics: &CardOptics) -> Option<f64> {
    let table = super::species::SpeciesTable::get().ok()?.longest_leaf_m(sp.latin)?;
    let baked = optics.leaf_length_m[1];
    (baked > 0.0).then(|| table / baked)
}

/// The most a placed arbor instance is stretched from its grown variant, either way, on any axis:
/// the lane brief's window (`trees-v0-plan.md` T2: every placed instance's `sy` in [0.82, 1.22]).
/// The vegetation plan's section 4.7 asks for less (neighbouring size classes at most 1.22 apart
/// in height, so an instance scaled at most about 10 % from its template: `PLAN_STRETCH`), which
/// the census reports (`examples/arbor_fit.rs`) but does not enforce.
pub const FIT_RANGE: [f32; 2] = [0.82, 1.22];

/// The vegetation plan's section 4.7 stretch, either way: the square root of its 1.22 between
/// neighbouring size classes (an instance halfway between two classes is scaled this much from
/// either), about its "at most about 10 %".
pub const PLAN_STRETCH: f32 = 1.1045;

/// The furniture walk's own random part of a placed tree's height (`furniture` `seat`:
/// `0.95 + rng x 0.1`), either way: the walk's variant choice keeps this far inside `FIT_RANGE`,
/// so the height the walk then draws still fits.
pub const WALK_HEIGHT_JITTER: f32 = 0.05;

/// `place`'s own random part of a placed tree's height (+-5 %), either way: the walk's variant
/// choice keeps this far inside `FIT_RANGE` too.
pub const PLACE_HEIGHT_JITTER: f32 = 0.05;

/// (`--arbor`) How far a placed arbor tree's crown may be stretched across against its height (its
/// trunk and limbs stretch with it: their girths are the survey's medians at the grown size).
pub const ARBOR_SPREAD: f32 = 1.15;

/// (`--arbor-fit`) The height (m) each variant stands for, by slot (`super::slot`): its fitted
/// plan's (`grow2::plan_fit`: the inventory's trees of its class at its place). The walk fits a
/// tree's drawn height to it and `place` stretches the variant from it, so a variant keeps its own
/// grown height against the trees it stands for: within 0.92-1.06 of it for every history but
/// the pollard, whose cut head grows 0.65-0.96 of it (`tests_fit::report_fit`), and draws so.
pub fn planned_heights() -> &'static [f32] {
    static P: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    P.get_or_init(|| TAXA.iter().flat_map(|&t| (0..VARIANTS).map(move |v| super::grow2::plan_fit(t, v).height_m as f32)).collect())
}

/// (`--arbor-fit`) The fewest variants a tree chooses among, so it can differ from its neighbours
/// of its species. INFERRED: a tree in a planted row has two nearest neighbours of its species,
/// one each side; three variants let it differ from both.
pub const MIN_CHOICES: u32 = 3;

/// Every variant of a pool (bit per variant).
pub const ALL_VARIANTS: u32 = (1 << VARIANTS) - 1;

/// The variants of size class `c` (bit per variant, `grow2::size_class`).
pub fn class_mask(c: SizeClass) -> u32 {
    (0..VARIANTS).filter(|&v| super::grow2::size_class(v) == c).fold(0, |m, v| m | 1 << v)
}

/// The variants (bit per variant) among `among` of `grown` (a taxon's `VARIANTS` heights, m) a
/// tree `drawn` metres tall is stretched inside `[lo, hi]` from.
fn within(grown: &[f32], drawn: f32, lo: f32, hi: f32, among: u32) -> u32 {
    grown.iter().take(VARIANTS).enumerate().filter(|&(v, &g)| among & (1 << v) != 0 && g > 0.0 && (lo..=hi).contains(&(drawn / g))).fold(0, |m, (v, _)| m | 1 << v)
}

/// `mask` with the variants among `among` nearest `drawn` in height (|ln| of the ratio) added
/// until it holds `MIN_CHOICES` (or every one of them grown).
fn fill_nearest(grown: &[f32], drawn: f32, mut mask: u32, among: u32) -> u32 {
    let off = |g: f32| (drawn / g.max(1e-3)).ln().abs();
    let mut rest: Vec<usize> = (0..grown.len().min(VARIANTS)).filter(|&v| among & (1 << v) != 0 && grown[v] > 0.0 && mask & (1 << v) == 0).collect();
    rest.sort_by(|&a, &b| off(grown[a]).total_cmp(&off(grown[b])));
    for v in rest {
        if mask.count_ones() >= MIN_CHOICES {
            break;
        }
        mask |= 1 << v;
    }
    mask
}

/// (`--arbor-fit`) The variants (bit per variant) among `among` (a tree's size class,
/// `class_mask`; `ALL_VARIANTS` where it has none) of a taxon whose grown heights `grown` (its
/// `VARIANTS`, m) a tree estimated to draw `drawn` metres tall may take: those inside `FIT_RANGE`
/// with the walk's and `place`'s own random parts to spare, where there are `MIN_CHOICES`; else
/// those inside `FIT_RANGE`, with the nearest in height to make `MIN_CHOICES` (`place` holds a
/// tree drawn by one of those not inside `FIT_RANGE` to it).
pub fn fitting_variants(grown: &[f32], drawn: f32, among: u32) -> u32 {
    let spare = (1.0 + WALK_HEIGHT_JITTER) * (1.0 + PLACE_HEIGHT_JITTER);
    let tight = within(grown, drawn, FIT_RANGE[0] * spare, FIT_RANGE[1] / spare, among);
    if tight.count_ones() >= MIN_CHOICES {
        return tight;
    }
    fill_nearest(grown, drawn, within(grown, drawn, FIT_RANGE[0], FIT_RANGE[1], among), among)
}

/// A placed street tree's arbor slot, scale and tint word (eo-app `ArborFacts::place`), or None
/// (untagged, or a size missing). `grown`: by slot, the near form's leaf width and height (m);
/// `street`: by street variant, the street form's; `variant` the prop's tagged variant, `scale`
/// the street form's instance scale, `pos` its foot.
///
/// The slot is the tagged one, with the fit or without (the walk's choice, the same at every
/// level and for the far impostor). The size is the street form's drawn size, then the tree's own
/// from its position (`arbor::instance_hash`): its crown +-6 % across and along independently,
/// its height +-5 %, and a tint word in -1..1 (the leaf pipeline's +-6 %, props_leaf_pbr.wgsl).
/// Without `fit` the variant is stretched from its grown height to the street form's, as before.
/// With it, from the height it stands for (`planned_heights`, which the walk fitted the tree's to)
/// to the street form's, so it draws at its own grown height against those trees (a pollard
/// shorter than an unpruned tree of its size), and every axis is held inside `FIT_RANGE` (the
/// walk tagged a variant planned for about this height, so the hold rarely bites).
pub fn place(grown: &[[f32; 2]], street: &[[f32; 2]], variant: u16, scale: [f32; 3], pos: [f64; 3], fit: bool) -> Option<(usize, [f32; 3], f32)> {
    let (st, slot) = untag_variant(variant);
    let slot = slot?;
    let a = grown.get(slot)?;
    let s = street.get(st as usize % street.len().max(1))?;
    if !(a[0] > 0.0 && a[1] > 0.0 && s[0] > 0.0 && s[1] > 0.0) {
        return None;
    }
    let h = instance_hash(pos[0], pos[2]);
    let u = |k: u32| ((h >> (k * 16)) & 0xffff) as f32 / 65535.0 * 2.0 - 1.0;
    // the height the street form draws; the crown's width toward its own, its spread over its
    // height kept within ARBOR_SPREAD of the grown tree's (a crown stretched wider than it
    // grew would thicken its trunk and limbs with it)
    // (`--arbor-fit`) from the height the variant stands for
    let from = if fit { planned_heights().get(slot).copied().filter(|p| *p > 0.0).unwrap_or(a[1]) } else { a[1] };
    let sy = scale[1] * s[1] / from;
    let spread = |w: f32| (w * s[0] / a[0] / sy).clamp(1.0 / ARBOR_SPREAD, ARBOR_SPREAD) * sy;
    let sx = spread(scale[0]) * (1.0 + 0.06 * u(0));
    let sz = spread(scale[2]) * (1.0 + 0.06 * u(1));
    if !fit {
        return Some((slot, [sx, sy * (1.0 + 0.05 * u(2)), sz], u(3)));
    }
    // (`--arbor-fit`) no axis stretched outside FIT_RANGE: a leaf is drawn no longer on any axis
    let inside = |v: f32| v.clamp(FIT_RANGE[0], FIT_RANGE[1]);
    Some((slot, [inside(sx), inside(sy * (1.0 + 0.05 * u(2))), inside(sz)], u(3)))
}

/// Whether a variant `grown_h` tall drawn `drawn_h` tall is stretched inside `FIT_RANGE`.
pub fn fits(drawn_h: f32, grown_h: f32) -> bool {
    grown_h > 0.0 && (FIT_RANGE[0]..=FIT_RANGE[1]).contains(&(drawn_h / grown_h))
}

/// (`--arbor-fit`) The inventory's trees the grown variants stand for (`data/arbor-fit-plan.json`
/// and its notice, written by `cargo run --release -p eo-props --example arbor_fit -- --plan`
/// from the play look's list trees, never by hand; its digest is in the arbor cook's key).
pub const FIT_PLAN_JSON: &str = include_str!("../../data/arbor-fit-plan.json");

/// The places a class row holds: 0, 1/QUANTILE_STEPS, .., 1.
pub const QUANTILE_STEPS: usize = 20;

/// The fewest trees a class row needs for the plan to follow it (else the variant keeps the
/// species' typical sizes, `grow2::plan`). INFERRED: two trees a place, so no held size is a
/// single tree's.
pub const MIN_CLASS_TREES: u32 = 2 * QUANTILE_STEPS as u32;

/// One list tree for the table: its taxon, its sizing diameter (inches at breast height,
/// `Furniture::arbor_sizing_dbh`), its drawn height and crown (m, `Furniture::drawn_size_estimate`),
/// and its position hash (`super::instance_hash`, which orders trees of one size).
pub type FitSample = (Taxon, f64, f64, f64, u64);

/// Each of a species' trees' place among the trees of one size class (`trees`: each one's drawn
/// height, sizing diameter and position hash), 0..1: the mean of its height's and its diameter's
/// ranks among them, ranked again (so the places spread evenly over 0..1 as the variants'
/// `grow2::fit_position`s do), trees of one size (young trees drawn at one height, diameters
/// recorded to the inch) in their hash's order. The walk (`super::assign_variants_fit`) and the
/// table (`FitTable::rows`) place trees alike, so a variant is planned at the sizes of the trees
/// that then prefer it.
pub fn class_places(trees: &[(f64, f64, u64)]) -> Vec<f64> {
    let rank = |key: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let mut m: Vec<usize> = (0..trees.len()).collect();
        m.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(trees[a].2.cmp(&trees[b].2)).then(a.cmp(&b)));
        let mut out = vec![0.0; trees.len()];
        for (k, &i) in m.iter().enumerate() {
            out[i] = (k as f64 + 0.5) / trees.len() as f64;
        }
        out
    };
    let h = rank(&|i| trees[i].0);
    let d = rank(&|i| trees[i].1);
    rank(&|i| h[i] + d[i])
}

/// One size class of one taxon: how many list trees it holds, and at each place 0,
/// 1/QUANTILE_STEPS, .., 1 among them (`class_places`) the median drawn height, sizing diameter
/// and drawn crown of the trees placed within one step of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitClass {
    pub trees: u32,
    pub height_m: Vec<f64>,
    pub dbh_in: Vec<f64>,
    pub crown_m: Vec<f64>,
}

impl FitClass {
    /// The class's height, diameter and crown at place `p` (0..1), linear between the places held.
    pub fn at(&self, p: f64) -> [f64; 3] {
        let q = |v: &[f64]| -> f64 {
            if v.is_empty() {
                return f64::NAN;
            }
            let x = p.clamp(0.0, 1.0) * (v.len() - 1) as f64;
            let (i, f) = (x.floor() as usize, x.fract());
            let j = (i + 1).min(v.len() - 1);
            v[i] + (v[j] - v[i]) * f
        };
        [q(&self.height_m), q(&self.dbh_in), q(&self.crown_m)]
    }

}

/// The fitted plan's table: where it came from and, per taxon (its `ArborSpecies::key`) and size
/// class (`SizeClass::name`, by each tree's sizing diameter: `grow2::size_class_of_dbh`), its
/// class row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitTable {
    pub version: u32,
    pub about: String,
    /// The switches the list trees were sized and drawn under (the play look's).
    pub switches: String,
    /// The inputs that set the drawn sizes, by repo path: their SHA-256.
    pub inputs: BTreeMap<String, String>,
    pub licence: String,
    pub taxa: BTreeMap<String, BTreeMap<String, FitClass>>,
}

/// `FitTable::about`.
pub const FIT_TABLE_ABOUT: &str = "The arbor street trees' fitted plan (eo-props --arbor-fit, arbor::fit::FitTable, grow2::plan_fit): per arbor taxon and size class (by each list tree's sizing diameter: a recorded DBH over the list's 3.0 in placeholder, or the one --young-trees gives a placeholder; small under 6.5 in, medium under 12 in, large from 12 in), the play look's list trees' drawn height (their street form's height times its height scale by the walk's rules at the middle of their random spans), sizing diameter and drawn crown (the street form's leaf width times its scale) at the places 0, 0.05, .., 1 among the class's trees (arbor::fit::class_places: each tree's height and diameter ranks together, ranked again), each the median of the trees placed within 0.05 of it. A grown variant is planned at its class's sizes at its place, and the walk gives a tree the variants nearest its own place first. Written by examples/arbor_fit.rs --plan; never edit by hand.";

/// `FitTable::licence`.
pub const FIT_TABLE_LICENCE: &str = "Derived facts (sizes) from the DataSF Street Tree List (tkzw-k3nq, San Francisco Public Works, Open Data Commons PDDL 1.0) through sf-tree-sizes.json.gz, and the USDA Forest Service Urban Tree Database allometry (RDS-2016-0005, a U.S. Government work) through sf-tree-allometry.json; see their NOTICE files.";

/// The switches `FitTable` is built under (the play look's street-tree switches; eo-app
/// `play_look_defaults`).
pub const FIT_TABLE_SWITCHES: &str = "--tree-keep --tree-sizes --tree-species --species-table --allometry-fix --young-trees --arbor --arbor2";

impl FitTable {
    /// The table compiled in (`FIT_PLAN_JSON`); an empty one where it does not parse (the plan
    /// then keeps every species' typical sizes).
    pub fn get() -> &'static FitTable {
        static T: std::sync::OnceLock<FitTable> = std::sync::OnceLock::new();
        T.get_or_init(|| {
            serde_json::from_str(FIT_PLAN_JSON).unwrap_or_else(|e| {
                eprintln!("arbor fit: data/arbor-fit-plan.json unreadable ({e}); the species' typical sizes");
                FitTable { version: 0, about: String::new(), switches: String::new(), inputs: BTreeMap::new(), licence: String::new(), taxa: BTreeMap::new() }
            })
        })
    }

    /// Taxon `t`'s row for size class `c`, where it holds at least `MIN_CLASS_TREES` trees.
    pub fn class(&self, t: Taxon, c: SizeClass) -> Option<&FitClass> {
        self.taxa.get(super::hero::species(t).key)?.get(c.name()).filter(|r| r.trees >= MIN_CLASS_TREES && !r.height_m.is_empty())
    }

    /// The rows of `samples` (those with a finite, positive diameter, height and crown), per taxon
    /// and size class, every taxon and class named (a class with no tree holds none).
    pub fn rows(samples: &[FitSample]) -> BTreeMap<String, BTreeMap<String, FitClass>> {
        let mut out = BTreeMap::new();
        for t in TAXA {
            let mut classes = BTreeMap::new();
            for c in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
                let ok = |x: f64| x.is_finite() && x > 0.0;
                let of: Vec<&FitSample> = samples.iter().filter(|s| s.0 == t && ok(s.1) && ok(s.2) && ok(s.3) && super::grow2::size_class_of_dbh(s.1) == c).collect();
                let places = class_places(&of.iter().map(|s| (s.2, s.1, s.4)).collect::<Vec<_>>());
                // the median of the trees within one step of each place
                let at = |f: &dyn Fn(&FitSample) -> f64| -> Vec<f64> {
                    if of.is_empty() {
                        return vec![];
                    }
                    (0..=QUANTILE_STEPS)
                        .map(|k| {
                            let p = k as f64 / QUANTILE_STEPS as f64;
                            let mut v: Vec<f64> = of.iter().zip(&places).filter(|(_, q)| (*q - p).abs() <= 1.0 / QUANTILE_STEPS as f64).map(|(s, _)| f(s)).collect();
                            if v.is_empty() {
                                // (a class of a tree or two: its nearest)
                                let i = (0..of.len()).min_by(|&a, &b| (places[a] - p).abs().total_cmp(&(places[b] - p).abs())).unwrap();
                                v.push(f(of[i]));
                            }
                            v.sort_by(f64::total_cmp);
                            let m = v.len();
                            let y = if m % 2 == 1 { v[m / 2] } else { 0.5 * (v[m / 2 - 1] + v[m / 2]) };
                            // to the millimetre (and the thousandth of an inch): a stable file
                            (y * 1000.0).round() / 1000.0
                        })
                        .collect()
                };
                let row = FitClass { trees: of.len() as u32, height_m: at(&|s| s.2), dbh_in: at(&|s| s.1), crown_m: at(&|s| s.3) };
                classes.insert(c.name().to_string(), row);
            }
            out.insert(super::hero::species(t).key.to_string(), classes);
        }
        out
    }
}

/// The files whose contents set the list trees' drawn sizes (`FitTable::inputs`), by repo path.
pub const FIT_TABLE_INPUTS: &[&str] = &[
    "public/data/sf/sf-tree-sizes.json.gz",
    "public/data/sf/sf-tree-allometry.json",
    "native/eo-props/data/props-js.json.gz",
    "native/eo-props/data/furniture-js.json.gz",
    "native/eo-props/data/sf-tree-species-v1.json",
    "native/eo-props/data/eztree-js.json.gz",
];

/// `FIT_TABLE_INPUTS`' SHA-256 under `repo_root` (an input not read: "missing").
pub fn table_inputs(repo_root: &std::path::Path) -> BTreeMap<String, String> {
    use sha2::{Digest, Sha256};
    FIT_TABLE_INPUTS
        .iter()
        .map(|p| {
            let d = std::fs::read(repo_root.join(p)).map(|b| Sha256::digest(&b).iter().map(|x| format!("{x:02x}")).collect::<String>()).unwrap_or_else(|_| "missing".into());
            (p.to_string(), d)
        })
        .collect()
}

/// One arbor tree for `census`: its taxon, the variant it draws, its sizing diameter where it has
/// one (`Furniture::arbor_sizing_dbh`), and its stretch across and in height.
#[derive(Clone, Copy, Debug)]
pub struct CensusTree {
    pub taxon: Taxon,
    pub variant: usize,
    pub dbh_in: Option<f64>,
    pub sx: f32,
    pub sy: f32,
}

/// The fit's measures for one taxon's trees (`census`).
#[derive(Clone, Debug)]
pub struct Census {
    pub taxon: Taxon,
    pub trees: usize,
    /// Variants drawn at least once, the share of the trees the three most drawn draw, and that
    /// share were each size class's trees spread evenly over its variants (the least a rule that
    /// keeps each tree to its class can reach).
    pub variants_used: usize,
    pub top3: f64,
    pub top3_even: f64,
    /// Trees per variant, and the most any variant draws over the share its size class's trees
    /// would give it spread evenly over the class's variants (1 is even).
    pub uses: [usize; VARIANTS],
    pub peak: f64,
    /// Per maintenance history of the species: its share of the trees, and the share it holds of
    /// the variants of the classes the trees draw from (each tree's class's share of it).
    pub regimes: Vec<(super::grow2::Regime, f64, f64)>,
    /// Trees with a sizing diameter; of them, the share drawn by a variant of that diameter's size
    /// class, and the share whose drawn trunk (the variant's planned diameter x `sx`) is under 0.6
    /// of the sizing diameter, or over 1/0.6.
    pub classed: usize,
    pub class_match: f64,
    pub trunk_thin: f64,
    pub trunk_thick: f64,
    /// The share stretched inside `FIT_RANGE` in height, and inside `PLAN_STRETCH`.
    pub sy_in_range: f64,
    pub sy_in_plan: f64,
}

/// The fit's measures per taxon, for every taxon with a tree in `trees` (each variant's diameter
/// and history from `grow2::plan_fit` with `fit`, else `grow2::plan`).
pub fn census(trees: &[CensusTree], fit: bool) -> Vec<Census> {
    use super::grow2::{self, size_class, size_class_of_dbh};
    let mut out = vec![];
    for t in TAXA {
        let rs: Vec<&CensusTree> = trees.iter().filter(|r| r.taxon == t).collect();
        if rs.is_empty() {
            continue;
        }
        let plans: Vec<grow2::Plan> = (0..VARIANTS).map(|v| if fit { grow2::plan_fit(t, v) } else { grow2::plan(t, v) }).collect();
        let n = rs.len() as f64;
        let mut uses = [0usize; VARIANTS];
        for r in &rs {
            uses[r.variant % VARIANTS] += 1;
        }
        let mut sorted = uses;
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let members = |v: usize| (0..VARIANTS).filter(|&w| size_class(w) == size_class(v)).count();
        let mut even: Vec<f64> = (0..VARIANTS).map(|v| (0..VARIANTS).filter(|&w| size_class(w) == size_class(v)).map(|w| uses[w]).sum::<usize>() as f64 / members(v) as f64 / n).collect();
        let peak = (0..VARIANTS).filter(|&v| even[v] > 0.0).map(|v| uses[v] as f64 / n / even[v]).fold(0.0, f64::max);
        even.sort_by(|a, b| b.total_cmp(a));
        let regimes = grow2::growth(t)
            .regimes
            .iter()
            .map(|&(g, _)| {
                let drawn = rs.iter().filter(|r| plans[r.variant % VARIANTS].regime == g).count() as f64 / n;
                let pool = rs
                    .iter()
                    .map(|r| {
                        let c = size_class(r.variant);
                        let m: Vec<usize> = (0..VARIANTS).filter(|&v| size_class(v) == c).collect();
                        m.iter().filter(|&&v| plans[v].regime == g).count() as f64 / m.len() as f64
                    })
                    .sum::<f64>()
                    / n;
                (g, drawn, pool)
            })
            .collect();
        let classed: Vec<(&CensusTree, f64)> = rs.iter().filter_map(|r| r.dbh_in.filter(|d| d.is_finite() && *d > 0.0).map(|d| (*r, d))).collect();
        let k = classed.len().max(1) as f64;
        let trunk = |r: &CensusTree, d: f64| plans[r.variant % VARIANTS].dbh_in * r.sx as f64 / d;
        out.push(Census {
            taxon: t,
            trees: rs.len(),
            variants_used: uses.iter().filter(|&&u| u > 0).count(),
            top3: sorted[..3].iter().sum::<usize>() as f64 / n,
            top3_even: even[..3].iter().sum(),
            uses,
            peak,
            regimes,
            classed: classed.len(),
            class_match: classed.iter().filter(|(r, d)| size_class(r.variant) == size_class_of_dbh(*d)).count() as f64 / k,
            trunk_thin: classed.iter().filter(|(r, d)| trunk(r, *d) < 0.6).count() as f64 / k,
            trunk_thick: classed.iter().filter(|(r, d)| trunk(r, *d) > 1.0 / 0.6).count() as f64 / k,
            sy_in_range: rs.iter().filter(|r| (FIT_RANGE[0]..=FIT_RANGE[1]).contains(&r.sy)).count() as f64 / n,
            sy_in_plan: rs.iter().filter(|r| (1.0 / PLAN_STRETCH..=PLAN_STRETCH).contains(&r.sy)).count() as f64 / n,
        });
    }
    out
}

impl Census {
    /// One line: the measures in percent.
    pub fn line(&self) -> String {
        let reg: Vec<String> = self.regimes.iter().map(|(g, d, p)| format!("{} {:.1} % (pool {:.1} %)", g.name(), d * 100.0, p * 100.0)).collect();
        format!(
            "{:<18} n {:>5}  variants {:>2}  top-3 {:>5.1} % (even {:>4.1} %)  peak x{:.2}  {}  class match {:>6.2} % of {}  trunk <0.6 {:>5.1} % >1/0.6 {:>5.1} %  sy in [0.82,1.22] {:>5.1} %  within 10 % {:>5.1} %",
            super::hero::species(self.taxon).key,
            self.trees,
            self.variants_used,
            self.top3 * 100.0,
            self.top3_even * 100.0,
            self.peak,
            reg.join(", "),
            self.class_match * 100.0,
            self.classed,
            self.trunk_thin * 100.0,
            self.trunk_thick * 100.0,
            self.sy_in_range * 100.0,
            self.sy_in_plan * 100.0
        ) + &format!("  per variant {:?}", self.uses)
    }
}
