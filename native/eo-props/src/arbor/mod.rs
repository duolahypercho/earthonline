//! Arbor: the in-repo street-tree generator (`--arbor`, off by default;
//! `--no-arbor`). It grows each hero street-tree species of San Francisco
//! from its own habit (`hero.rs`): a trunk that flares into buttress lobes
//! where it meets the ground (and runs on under it, so it stands in the
//! sidewalk on any grade), a branch hierarchy shaped by the species' crown
//! (a pollard's knuckled head for the London plane, a central leader with
//! whorled or spiral limbs for the Brisbane box and the magnolia, a low fork
//! into spreading scaffolds for the gum, the Christmas tree and the fig), and
//! leaf-cluster cards from the species' own baked spray
//! (`scripts/vegetation/bake-twig-cards.py`; `cards.rs`), folded along their
//! stems so a crown has depth from the side.
//!
//! Every tree its own shape: each species grows a pool of `VARIANTS` trees,
//! each from its own seed (height, spread, outline, lobes, lean and sweep,
//! stems, limbs, gaps and tints within the species' habit: `skeleton.rs`,
//! `foliage.rs`), each in three levels: near, mid and far, inside the
//! programme's triangle budgets (`budget.rs` over `data/veg-budget.json`; the
//! far form shared by `FAR_SHARE` variants: at 200 m and more a crown is a few
//! dozen pixels). A tree takes its variant from its position (`instance_hash`), never
//! one a tree of its species within `NEIGHBOUR_M` already has
//! (`assign_variants`, over the whole street-tree list once), and the renderer
//! adds its own scale and tint jitter from the same hash (eo-app
//! `ArborFacts::place`).
//!
//! What it reuses of the ez-tree port (`crate::eztree`), which it leaves as it
//! is (so `--no-arbor` draws today's trees exactly): the mesh type (`EzMesh`,
//! so the renderer's tree path uploads it unchanged), the crown-cover rule and
//! its search (`EzData::crown_cover`: a level's leaf cards are scaled, within a
//! cap, until their opaque area over the crown's side silhouette reaches the
//! rule's minimum; `card_geo.rs` `crown_search`), the crown-normal weights
//! (`EzData::crown_normal`), the bark cell of the vegetation atlas, the walk's
//! leaf clearance (`street_tree_min_leaf_clearance_m`) and the cook's cached
//! file (`cook.rs`, the same scheme: a key over the sources, a digest-checked
//! payload, an atomic write).
//!
//! A placed street tree is tagged for its arbor model in the furniture walk
//! (`furniture`, only with the switch on): its genus class from the survey
//! picks the species (`routing.rs` `taxon_for_genus`), `assign_variants` the variant, and
//! the prop's `variant` carries both above the street form's index
//! (`tag_variant`; eo-app reads them back with `untag_variant`). Off, no prop
//! is tagged and nothing here runs.
//!
//! `species`: the San Francisco street-tree species table (`--species-table`,
//! `--allometry-fix`), the vegetation plan's tree data; the generator does not read it.
//!
//! The modules, one owner each (the AAA vegetation programme's file seams):
//! `skeleton` (the crown envelope, trunks and branch hierarchy, each branch's
//! parent and junction), `foliage` (where the cards stand), `clumps` (the
//! foliage hierarchy's clumps; empty), `mesh` (the wood's tubes and flare, its
//! bark colour, the level loop), `card_geo` (the leaf half of a level: the card
//! pool, the crown search, the clearance filter, the cards' geometry),
//! `crown_bake` (the crown's light at each card), `form` (`ArborForm` and its
//! per-vertex side channels), `budget` (the levels' triangle budgets),
//! `hero` (the species' crowns), `trunk_params` (their trunks), `routing`
//! (which species a surveyed tree draws as), `variety` (placement variety;
//! its switches), `cards` (the leaf cards' provenance and its accessor),
//! `cook` (the cache, its key and the cook's flags).

pub mod budget;
mod card_geo;
mod cards;
mod clumps;
mod cook;
mod crown_bake;
pub mod fit;
mod foliage;
mod form;
pub mod grow2;
pub mod grow3;
pub mod shape;
pub mod weld3;
pub mod hero3;
mod hero;
mod mesh;
mod routing;
mod skeleton;
pub mod species;
mod trunk_params;
pub mod variety;

pub use cards::{CARDS_PROVENANCE, CARDS2_PROVENANCE, CardClass, CardFile, CardOptics, CardRole, Cards, provenance as cards_provenance};
pub use cook::{ArborLibrary, CookFlags, cook_all, cook_all_with, cook_flags, flags, set_arbor2, set_arbor_fit, set_cook_flags};
pub use form::{ArborForm, LEVELS, Level, NO_CARD, SideChannels};
pub use hero::{ArborSpecies, Habit, TAXA, Taxon, species};
pub use mesh::{build_forms, build_forms_with};
pub use routing::{taxon_for, taxon_for_genus};
pub use trunk_params::{SLENDER_RANGE, TrunkParams, slenderness, trunk};

use std::sync::atomic::{AtomicBool, Ordering};

/// Variants (seeds) grown per species.
pub const VARIANTS: usize = 16;
/// Variants sharing one far form (the first of each group of this many grows it).
pub const FAR_SHARE: usize = 4;
/// The radius `assign_variants` keeps a species' variants apart in (m, survey positions).
pub const NEIGHBOUR_M: f64 = 20.0;
/// Trees of one species nearer than this (m) never share a variant (a planted row's and the
/// opposite kerb's neighbours; in the densest clusters of the list, more than the pool's 16 of a
/// species stand within `NEIGHBOUR_M`).
pub const ADJACENT_M: f64 = 12.0;
/// List records nearer than this (m) are one planting slot (the list repeats some trees; the
/// walk seats one tree a slot).
pub const SAME_SLOT_M: f64 = 1.0;
/// A street tree prop's `variant`: the street form's index below this bit, the arbor slot
/// (1 + taxon x VARIANTS + variant) from it (`tag_variant`).
pub const TAG_SHIFT: u16 = 8;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--arbor`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// The arbor model slot of a species' variant (`0 .. TAXA.len() * VARIANTS`).
pub fn slot(taxon: Taxon, variant: usize) -> usize {
    taxon as usize * VARIANTS + variant % VARIANTS
}

/// A street tree prop's variant with its arbor species and variant above the street form's index.
pub fn tag_variant(street: u16, taxon: Taxon, variant: usize) -> u16 {
    debug_assert!(street < (1 << TAG_SHIFT));
    street | ((slot(taxon, variant) as u16 + 1) << TAG_SHIFT)
}

/// `tag_variant` read back: the street form's index, and the arbor slot where tagged.
pub fn untag_variant(v: u16) -> (u16, Option<usize>) {
    let tag = v >> TAG_SHIFT;
    let street = v & ((1 << TAG_SHIFT) - 1);
    if tag == 0 || tag as usize > TAXA.len() * VARIANTS { (v, None) } else { (street, Some(tag as usize - 1)) }
}

/// A tree's seed from its position (x, z in metres, to the centimetre): the same tree the same
/// every run, two trees two seeds. The convention for per-instance variety (splitmix64 of the
/// packed position).
pub fn instance_hash(x: f64, z: f64) -> u64 {
    let (ix, iz) = ((x * 100.0).round() as i64 as u64, (z * 100.0).round() as i64 as u64);
    let mut v = ix.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ iz.rotate_left(32) ^ 0xA5A5_5A5A_C3C3_3C3C;
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

/// One tree for `assign_variants`: its place, its species (None: not a hero species), and its
/// trunk's slenderness where the survey gives it (its breast-height diameter over its height).
pub type TreePoint = ([f64; 2], Option<Taxon>, Option<f64>);

/// Each tree's variant (its species' pool index; trees with no species get 0), in list order:
/// of the variants no earlier tree of its species within `radius` has, the one whose trunk's
/// slenderness (`slenderness`) is nearest the tree's own where the survey gives it, else the
/// first in its position hash's order of the pool (`instance_hash`: a start and an odd stride);
/// where a cluster is denser than the pool (more than 16 of a species within `radius`), the
/// same among those none within `ADJACENT_M` has, else the one whose nearest use is farthest, so
/// a tree's nearest neighbours of its species never share its variant.
pub fn assign_variants(points: &[TreePoint], radius: f64) -> Vec<u8> {
    assign_among(points, radius, &|_, _| true, None)
}

/// (`--arbor2`) `assign_variants` among the variants of each tree's own size class
/// (`grow2::size_class_of_dbh` of its recorded diameter, `dbh_in` in list order; a tree with none
/// may take any): a young street tree draws as a young tree, a mature one as a mature one, and
/// its neighbours of its species and size still unlike it.
pub fn assign_variants_sized(points: &[TreePoint], dbh_in: &[Option<f64>], radius: f64) -> Vec<u8> {
    let class: Vec<Option<budget::SizeClass>> = (0..points.len()).map(|i| dbh_in.get(i).copied().flatten().filter(|d| d.is_finite() && *d > 0.0).map(grow2::size_class_of_dbh)).collect();
    assign_among(points, radius, &|i, v| class[i].is_none_or(|c| grow2::size_class(v) == c), None)
}

/// (`--arbor-fit`) `assign_variants` among the variants of each tree's own size class (as
/// `assign_variants_sized`: `grow2::size_class_of_dbh` of its sizing diameter, `dbh_in` in list
/// order) planned for about the height it is estimated to draw at (`drawn_m` in list order;
/// `planned_m` the heights the variants stand for, by slot, `fit::planned_heights`): those
/// `fit::fitting_variants` passes, so a tree's variant is of its own size class, stretched inside
/// `fit::FIT_RANGE`, and its neighbours of its species still unlike it. Of those it prefers the
/// ones standing nearest its own place among the trees of its species and class
/// (`fit::class_places`: its height's and diameter's ranks together, against each variant's
/// `grow2::fit_position`), so each variant draws about the trees it was planned for, a tree's
/// trunk follows its own, and the classes' histories keep their shares (a tree choosing evenly
/// among those that fit took the class's middle variants about twice as often as its ends). A
/// tree with no diameter fits among all its species' variants, in its position hash's order; one
/// with no height estimate takes any of its class.
pub fn assign_variants_fit(points: &[TreePoint], dbh_in: &[Option<f64>], drawn_m: &[Option<f64>], planned_m: &[f32], radius: f64) -> Vec<u8> {
    let ok = |x: Option<f64>| x.filter(|d| d.is_finite() && *d > 0.0);
    let positions: Vec<[f64; VARIANTS]> = TAXA.iter().map(|&t| std::array::from_fn(|v| grow2::fit_position(t, v))).collect();
    let dbh: Vec<Option<f64>> = (0..points.len()).map(|i| ok(dbh_in.get(i).copied().flatten())).collect();
    let drawn: Vec<Option<f64>> = (0..points.len()).map(|i| ok(drawn_m.get(i).copied().flatten())).collect();
    let mask: Vec<u32> = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let Some(t) = p.1 else { return fit::ALL_VARIANTS };
            let among = dbh[i].map_or(fit::ALL_VARIANTS, |d| fit::class_mask(grow2::size_class_of_dbh(d)));
            let base = t as usize * VARIANTS;
            match (drawn[i], planned_m.get(base..base + VARIANTS)) {
                (Some(d), Some(g)) => fit::fitting_variants(g, d as f32, among),
                _ => among,
            }
        })
        .collect();
    let rank = class_ranks(points, &dbh, &drawn);
    let prefer = |i: usize, v: usize| -> f64 {
        match (rank[i], points[i].1) {
            (Some(r), Some(t)) => (positions[t as usize][v] - r).abs(),
            _ => 0.0,
        }
    };
    assign_among(points, radius, &|i, v| mask[i] & (1 << v) != 0, Some(&prefer))
}

/// (`--arbor-fit`) Each tree's place among the trees of its species and size class
/// (`fit::class_places`; None without a species, a diameter or a height).
fn class_ranks(points: &[TreePoint], dbh: &[Option<f64>], drawn: &[Option<f64>]) -> Vec<Option<f64>> {
    use std::collections::HashMap;
    let mut groups: HashMap<(usize, &'static str), Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        if let (Some(t), Some(d), Some(_)) = (p.1, dbh[i], drawn[i]) {
            groups.entry((t as usize, grow2::size_class_of_dbh(d).name())).or_default().push(i);
        }
    }
    let mut out = vec![None; points.len()];
    for members in groups.values() {
        let trees: Vec<(f64, f64, u64)> = members.iter().map(|&i| (drawn[i].unwrap_or(0.0), dbh[i].unwrap_or(0.0), instance_hash(points[i].0[0], points[i].0[1]))).collect();
        for (&i, p) in members.iter().zip(fit::class_places(&trees)) {
            out[i] = Some(p);
        }
    }
    out
}

/// `assign_variants`, each tree choosing only among the variants `allowed(tree, variant)` passes
/// (where none passes, among all), those with the least `prefer(tree, variant)` first where given
/// (ties in the position hash's order).
fn assign_among(points: &[TreePoint], radius: f64, allowed: &dyn Fn(usize, usize) -> bool, prefer: Option<&dyn Fn(usize, usize) -> f64>) -> Vec<u8> {
    use std::collections::HashMap;
    let cell = |p: [f64; 2]| ((p[0] / radius).floor() as i64, (p[1] / radius).floor() as i64);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut out = vec![0u8; points.len()];
    for (i, &(p, taxon, slender)) in points.iter().enumerate() {
        let Some(t) = taxon else { continue };
        let (cx, cz) = cell(p);
        // the nearest earlier tree of the species with each variant, within `radius` (a list
        // record under 1 m away is the same planting slot: the walk seats one tree there)
        let mut nearest = [f64::INFINITY; VARIANTS];
        for dz in -1..=1 {
            for dx in -1..=1 {
                for &j in grid.get(&(cx + dx, cz + dz)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let (q, tj, _) = points[j];
                    let d = (q[0] - p[0]).hypot(q[1] - p[1]);
                    if tj == Some(t) && d < radius && d >= SAME_SLOT_M {
                        let k = out[j] as usize;
                        nearest[k] = nearest[k].min(d);
                    }
                }
            }
        }
        let h = instance_hash(p[0], p[1]);
        let start = (h % VARIANTS as u64) as usize;
        let stride = 1 + 2 * ((h >> 24) % (VARIANTS as u64 / 2)) as usize;
        // the first free one in the hash's order; in a cluster denser than the pool, the one
        // whose nearest use is farthest (so the nearest neighbours still differ)
        let mut order: Vec<usize> = (0..VARIANTS).map(|k| (start + k * stride) % VARIANTS).collect();
        if order.iter().any(|&v| allowed(i, v)) {
            order.retain(|&v| allowed(i, v));
        }
        if let Some(p) = prefer {
            order.sort_by(|&a, &b| p(i, a).total_cmp(&p(i, b)));
        }
        // among the allowed, the trunk nearest the tree's own (or the hash's first)
        let best = |ok: &dyn Fn(usize) -> bool| -> Option<usize> {
            let mut c = order.iter().copied().filter(|&v| ok(v));
            match slender.filter(|k| k.is_finite() && *k > 0.0) {
                Some(k) => c.min_by(|&a, &b| (slenderness(t, a) / k).ln().abs().total_cmp(&(slenderness(t, b) / k).ln().abs())),
                None => c.next(),
            }
        };
        let pick = best(&|v| nearest[v].is_infinite())
            .or_else(|| best(&|v| nearest[v] >= ADJACENT_M))
            .unwrap_or_else(|| order.iter().copied().fold(order[0], |b, v| if nearest[v] > nearest[b] { v } else { b }));
        out[i] = pick as u8;
        grid.entry((cx, cz)).or_default().push(i);
    }
    out
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cards;
#[cfg(test)]
mod tests_crown;
#[cfg(test)]
mod tests_trunk;
#[cfg(test)]
mod tests_variety;
#[cfg(test)]
mod tests_arbor2;
#[cfg(test)]
mod tests_fit;
#[cfg(test)]
mod tests_arbor3;
