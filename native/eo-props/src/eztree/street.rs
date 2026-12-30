//! street-furniture.js's street-tree table, ported: `STREET_TREE_SPECIES`,
//! `streetTreeVariantCount`, `streetTreeSpeciesId`, `streetTreeSilhouetteFor`,
//! `streetTreeVariantFor`, `streetTreeTrunkRadius`, `surveyedTreeVariant` /
//! `surveyedFormVariant`, and `buildStreetTreeGeometry` (the near / window /
//! far forms: `pruneUprightStreetStem` from surveyed-alley-tree.js,
//! `keepTrunkAndCards`, the facade pruning and street lean).
//!
//! Where the JS has model modes (`?streetTrees=`, device-tier.js
//! `streetTreeModelMode` / `streetTreeDrawCost`), they are page state there and
//! a parameter here (`StreetTreeMode`, default: what the export saw). Where it
//! has none (the export's silhouette tables are empty, `has_modes()` false),
//! the mode is ignored: every ring draws `STREET_TREE_SPECIES[variant % n]`
//! and the rings past the near one carry one variant, as that JS does.

use super::generator::{V3, js_hypot, js_max, js_min, js_round};
use super::geometry::Box3;
use super::{EzData, EzMesh, build_ez_tree};
use anyhow::{Result, anyhow};

/// The street pass's tree model mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreetTreeMode {
    /// 'legacy': one window species (street-ash) at every distance past the near ring.
    pub legacy: bool,
    /// 'genus' window/far silhouettes: 2 (broad-leaved, conifer) or 4.
    pub silhouettes: u8,
}

impl Default for StreetTreeMode {
    fn default() -> Self {
        let d = EzData::get().ok();
        StreetTreeMode {
            legacy: d.and_then(|d| d.street.default_mode.as_deref()).map(|m| m == "legacy").unwrap_or(false),
            silhouettes: d.and_then(|d| d.street.default_silhouettes).unwrap_or(2) as u8,
        }
    }
}

impl StreetTreeMode {
    fn silhouettes<'a>(&self, d: &'a EzData) -> &'a [String] {
        if self.silhouettes == 4 { &d.street.silhouettes4 } else { &d.street.silhouettes2 }
    }
}

/// `STREET_TREE_SPECIES`: ez species ids in street variant order.
pub fn street_tree_species() -> Result<&'static [String]> {
    Ok(&EzData::get()?.street.species)
}

/// `streetTreeVariantCount(lod)`.
pub fn street_tree_variant_count(lod: u32, mode: StreetTreeMode) -> Result<usize> {
    let d = EzData::get()?;
    Ok(if lod > 0 {
        if mode.legacy || !d.street.has_modes() { 1 } else { mode.silhouettes(d).len() }
    } else {
        d.street.species.len()
    })
}

/// `streetTreeSpeciesId(variant, lod)`: a species index near, a silhouette index
/// past it. Without model modes (`StreetTables::has_modes`), the species index
/// at every ring, as that JS's `buildStreetTreeGeometry` takes it.
pub fn street_tree_species_id(variant: usize, lod: u32, mode: StreetTreeMode) -> Result<&'static str> {
    let d = EzData::get()?;
    if lod > 0 && d.street.has_modes() {
        let s = mode.silhouettes(d);
        let n = street_tree_variant_count(lod, mode)?;
        return Ok(&s[variant % n]);
    }
    Ok(&d.street.species[variant % d.street.species.len()])
}

/// `streetTreeSilhouetteFor(variant)`: the window/far silhouette index for a near variant.
/// Without model modes the window/far rings draw variant 0: 0.
pub fn street_tree_silhouette_for(variant: usize, mode: StreetTreeMode) -> Result<usize> {
    let d = EzData::get()?;
    if mode.legacy || !d.street.has_modes() {
        return Ok(0);
    }
    let id = &d.street.species[variant % d.street.species.len()];
    let four = &d.street.silhouettes4[d.street.silhouette_by_species.get(id).copied().unwrap_or(0)];
    Ok(mode.silhouettes(d).iter().position(|s| s == four).unwrap_or(0))
}

/// `streetTreeVariantFor(draw, variants, footwayM, frontageYear, streetHalfM)`.
pub fn street_tree_variant_for(draw: f64, variants: usize, footway_m: Option<f64>, frontage_year: Option<f64>, street_half_m: Option<f64>) -> Result<usize> {
    let d = EzData::get()?;
    let species = &d.street.species;
    let find = |id: &str| species.iter().position(|s| s == id);
    let small = find("street-round");
    let mature = find("street-mature");
    let tall: Vec<usize> = species
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            Some(*i) != small
                && Some(*i) != mature
                && !d.species.get(*s).map(|x| x.observed_only || x.surveyed_only).unwrap_or(false)
                && *i < variants
        })
        .map(|(i, _)| i)
        .collect();
    let v = variants as f64;
    let fallback = || ((draw * v).floor() % js_max(1.0, v)) as usize;
    let Some(small) = small else { return Ok(fallback()) };
    if !(variants > 1) || small >= variants || tall.is_empty() {
        return Ok(fallback());
    }
    let finite = |x: Option<f64>| x.filter(|v| v.is_finite());
    let young = match finite(frontage_year) {
        Some(y) => y >= d.street.young_frontage_year,
        None => finite(footway_m).is_some_and(|f| f < d.street.small_footway_m),
    };
    if young {
        return Ok(small);
    }
    if let Some(m) = mature {
        if m < variants && finite(frontage_year).is_some() && finite(street_half_m).is_some_and(|h| h >= d.street.mature_min_half_m) {
            return Ok(m);
        }
    }
    let n = tall.len() as f64;
    Ok(tall[((draw * n).floor() % n) as usize])
}

/// `surveyedFormVariant(form, variants, station)`.
pub fn surveyed_form_variant(form: &str, variants: usize, station: f64) -> Result<usize> {
    if !(variants > 1) {
        return Ok(0);
    }
    let d = EzData::get()?;
    let species = &d.street.species;
    let by_id = |id: &str| species.iter().position(|s| s == id);
    let plain = |id: &str| by_id(id);
    let bounded = |id: &str| by_id(id).filter(|&i| i < variants);
    let hit = match form {
        "mature" => plain("street-mature"),
        "round" => plain("street-round"),
        "pollard" => plain("street-pollard"),
        "elm" => plain("street-elm"),
        "canopy" => bounded("street-canopy"),
        "dome" => bounded("street-dome"),
        "high" => bounded("street-high"),
        "full" | "full-s" => bounded("street-full"),
        "full-wrap" => bounded("street-full-wrap"),
        _ => None,
    };
    if let Some(i) = hit {
        return Ok(i);
    }
    let tall: Vec<usize> = species.iter().enumerate().filter(|(_, s)| *s == "street-ash" || *s == "street-oak").map(|(i, _)| i).collect();
    if tall.is_empty() {
        return Ok(0);
    }
    let k = js_round(station * 7.0).abs();
    Ok(tall[(k % tall.len() as f64) as usize])
}

/// `surveyedTreeVariant(form, variants, station, leaf)`: the form's variant in
/// the leaf state an overlay observed (`leaf`, e.g. "bare"; None = in leaf).
pub fn surveyed_tree_variant(form: &str, variants: usize, station: f64, leaf: Option<&str>) -> Result<usize> {
    let base = surveyed_form_variant(form, variants, station)?;
    let d = EzData::get()?;
    let alt = leaf.and_then(|l| d.street.species.get(base).and_then(|id| d.species.get(id)).and_then(|s| s.leaf_states.get(l)));
    let alt_index = alt.and_then(|a| d.street.species.iter().position(|s| s == a));
    Ok(match alt_index {
        Some(i) if i < variants => i,
        _ => base,
    })
}

/// (`--tree-species`) The street form each of the survey's genus classes
/// (`props-js.json.gz` `trees.species`) draws as: the nearest of the twelve
/// street forms (`STREET_TREE_SPECIES`) by the genus's habit as SF plants it.
/// "other" has no form of its own (`SPECIES_MODELS` or the survey's form).
pub const GENUS_MODELS: &[(&str, &str, &str)] = &[
    ("Platanus", "street-canopy", "London plane: broad, open spreading canopy"),
    ("Pittosporum", "street-round", "Victorian box: small dense rounded crown"),
    ("Ficus", "street-full", "Indian laurel fig: dense broad dome"),
    ("Tristaniopsis", "street-ash", "water gum: narrow upright, fine leaves"),
    ("Metrosideros", "street-full", "New Zealand Christmas tree: broad dense crown"),
    ("Magnolia", "street-full", "southern magnolia: dense dark rounded crown"),
    ("Lophostemon", "street-oak", "Brisbane box: upright oval"),
    ("Prunus", "street-round", "flowering cherry and plum: small rounded"),
    ("Eucalyptus", "street-high", "gum: tall, crown held high"),
    ("PrunusPurple", "street-round", "purple-leaf plum: small rounded"),
    ("Arbutus", "street-dome", "strawberry tree: small dense dome"),
    ("Pyrus", "street-oak", "pear: upright oval"),
    ("Olea", "street-round", "olive: small rounded"),
    ("Ulmus", "street-elm", "Chinese elm: vase, arching"),
    ("Ginkgo", "street-ash", "ginkgo: upright, sparse"),
    ("Acer", "street-oak", "maple: upright oval"),
    ("Ligustrum", "street-round", "privet: small rounded"),
    ("Liquidambar", "street-high", "sweet gum: tall, pyramidal"),
    ("Ceratonia", "street-dome", "carob: dense dome"),
];

/// (`--tree-species`) Full species (a prefix of the DataSF species name) whose habit
/// differs from their genus class's form, or of the "other" class: checked first.
pub const SPECIES_MODELS: &[(&str, &str, &str)] = &[
    ("Magnolia grandiflora 'Little Gem'", "street-dome", "compact cultivar"),
    ("Magnolia grandiflora 'Saint Mary'", "street-dome", "compact cultivar"),
    ("Pittosporum crassifolium", "street-ash", "karo: narrow upright"),
    ("Acacia melanoxylon", "street-high", "blackwood: tall, dense upright"),
    ("Maytenus boaria", "street-round", "mayten: small weeping rounded"),
    ("Corymbia ficifolia", "street-full", "red flowering gum: dense rounded"),
    ("Eriobotrya", "street-dome", "loquat: dense dome"),
    ("Cupressus", "street-high", "cypress: tall"),
    ("Pinus", "street-high", "pine: tall, crown held high"),
    ("Sequoia", "street-high", "redwood: tall"),
    ("Callistemon", "street-round", "bottlebrush: small rounded, weeping"),
    ("Melaleuca", "street-ash", "paperbark: upright"),
    ("Lagunaria", "street-oak", "primrose tree: upright pyramidal"),
    ("Myoporum", "street-dome", "myoporum: dense dome"),
    ("Laurus", "street-dome", "bay laurel: dense dome"),
    ("Jacaranda", "street-canopy", "jacaranda: open spreading"),
    ("Schinus", "street-canopy", "pepper tree: spreading, weeping"),
    ("Agonis", "street-round", "peppermint willow: weeping rounded"),
    ("Quercus", "street-full", "oak: broad dense"),
    ("Cinnamomum", "street-full", "camphor: broad dense"),
    ("Geijera", "street-round", "Australian willow: small rounded"),
    ("Leptospermum", "street-round", "tea tree: small rounded"),
    ("Lagerstroemia", "street-round", "crape myrtle: small rounded"),
    ("Crataegus", "street-round", "hawthorn: small rounded"),
    ("Robinia", "street-ash", "locust: upright open"),
    ("Fraxinus", "street-ash", "ash: upright open"),
    ("Gleditsia", "street-ash", "honey locust: upright open"),
    ("Tilia", "street-oak", "linden: upright oval"),
    ("Juniperus", "street-ash", "juniper: narrow upright"),
    ("Podocarpus", "street-ash", "fern pine: narrow upright"),
];

/// (`--tree-species`) The street form a surveyed tree draws as, by its full species
/// (`SPECIES_MODELS`) or its genus class (`GENUS_MODELS`); None: by the survey's form.
pub fn species_model(genus: &str, species: Option<&str>) -> Option<&'static str> {
    if let Some(s) = species {
        if let Some(m) = SPECIES_MODELS.iter().find(|(p, _, _)| s.starts_with(p)) {
            return Some(m.1);
        }
    }
    GENUS_MODELS.iter().find(|(g, _, _)| *g == genus).map(|m| m.1)
}

/// (`--tree-species`) `species_model`'s street variant, in the leaf state an overlay
/// observed (`surveyed_tree_variant`); None where it names no model or one past `variants`.
pub fn species_tree_variant(genus: &str, species: Option<&str>, variants: usize, leaf: Option<&str>) -> Option<usize> {
    let d = EzData::get().ok()?;
    let model = species_model(genus, species)?;
    let base = d.street.species.iter().position(|s| s == model).filter(|&i| i < variants)?;
    let alt = leaf.and_then(|l| d.species.get(&d.street.species[base]).and_then(|s| s.leaf_states.get(l)));
    Some(alt.and_then(|a| d.street.species.iter().position(|s| s == a)).filter(|&i| i < variants).unwrap_or(base))
}

/// (`--tree-sizes`) The width of each street form's crown as drawn (its near form's leaves,
/// the mean of their extent across x and z, metres at scale 1), in variant order: what
/// a surveyed crown diameter divides by to give the drawn crown that diameter. The
/// walk's own rule divides by `2 maxHalfCrownM`, wider than the leaves of every form
/// (street-elm 8.6 m nominal, its leaves 5.9 m). Built once, on first use.
pub fn street_crown_widths() -> &'static [f64] {
    static W: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    W.get_or_init(|| street_form_dims().iter().map(|d| d[0]).collect())
}

/// (`--arbor-fit`) The height of each street form as drawn (its near form's top, metres at scale
/// 1), in variant order: what a placed tree's height scale multiplies to give the height it draws
/// at (eo-app `ArborFacts`'s street form height). Built once, on first use.
pub fn street_form_heights() -> &'static [f64] {
    static H: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
    H.get_or_init(|| street_form_dims().iter().map(|d| d[1]).collect())
}

/// Each street form's near form, built once: its leaves' mean extent across x and z (NaN where it
/// does not build) and its top (0 where it does not build), metres at scale 1.
fn street_form_dims() -> &'static [[f64; 2]] {
    static D: std::sync::OnceLock<Vec<[f64; 2]>> = std::sync::OnceLock::new();
    D.get_or_init(|| {
        let n = street_tree_species().map(|s| s.len()).unwrap_or(0);
        (0..n)
            .map(|v| {
                // Instance sizing stays independent of the visual leaf switch.
                let Ok(id) = street_tree_species_id(v, 0, StreetTreeMode::default()) else { return [f64::NAN, 0.0] };
                let Ok(source) = super::geometry::build_with_leaves(id, "near", 0, false) else { return [f64::NAN, 0.0] };
                let Ok(m) = street_form_of(id, &source, false, false) else { return [f64::NAN, 0.0] };
                let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
                let mut top = 0.0f64;
                for (q, &part) in m.mesh.positions.iter().zip(&m.mesh.part) {
                    top = top.max(q[1] as f64);
                    if part != 0 {
                        lo = [lo[0].min(q[0] as f64), lo[1].min(q[2] as f64)];
                        hi = [hi[0].max(q[0] as f64), hi[1].max(q[2] as f64)];
                    }
                }
                [0.5 * ((hi[0] - lo[0]) + (hi[1] - lo[1])), top]
            })
            .collect()
    })
}

/// `streetTreeTrunkRadius(variant, lod)`: root radius of a species' trunk
/// (its near tier), metres, before the instance scale. Builds the tree; the
/// cooked library answers the same from its cache (`EzLibrary::street_tree_trunk_radius`).
pub fn street_tree_trunk_radius(variant: usize, lod: u32, mode: StreetTreeMode) -> Result<f64> {
    let id = street_tree_species_id(variant, lod, mode)?;
    Ok(build_ez_tree(id, "near", 0)?.user.trunk_radius_m)
}

/// One street form as `buildStreetTreeGeometry` returns it. `mesh.part` is
/// kept (the JS deletes `plantPart` after use; the split is also in the UV).
/// A far form keeps the vertices its dropped limbs used (unreferenced), as the JS does.
#[derive(Clone, Debug)]
pub struct StreetTreeMesh {
    pub species: String,
    pub mesh: EzMesh,
    /// The bounding sphere radius the JS sets: the geometry's, plus the wind envelope pad.
    pub bounding_radius_m: f64,
    /// `userData.streetPruned`: (facadeReachM, streetLeanM) where the species is facade-pruned.
    pub street_pruned: Option<(f64, f64)>,
}

/// `pruneUprightStreetStem` (surveyed-alley-tree.js): cap the wood below the
/// crown to a 0.125 m stem, smoothly between 3.3 m and 3.9 m; bark normals recomputed.
fn prune_upright_street_stem(m: &mut EzMesh) {
    // surveyed-alley-tree.js's own shape constants.
    const PLANE: f64 = 3.3;
    const TOP: f64 = 3.9;
    const BAND: f64 = 0.6;
    const STEM: f64 = 0.125;
    let n = m.positions.len();
    let mut protected = vec![false; n];
    for t in m.indices.chunks_exact(3) {
        if t.iter().any(|&v| m.part[v as usize] != 0) || t.iter().all(|&v| m.positions[v as usize][1] as f64 >= PLANE) {
            continue;
        }
        for &v in t {
            protected[v as usize] = true;
        }
    }
    let mut changed = false;
    for i in 0..n {
        if m.part[i] != 0 {
            continue;
        }
        let y = m.positions[i][1] as f64;
        if y >= TOP && !protected[i] {
            continue;
        }
        let (x, z) = (m.positions[i][0] as f64, m.positions[i][2] as f64);
        let radius = js_hypot(&[x, z]);
        let t = js_max(0.0, js_min(1.0, (y - PLANE) / BAND));
        let blend = t * t * (3.0 - 2.0 * t);
        let limit = if protected[i] { STEM } else { STEM + js_max(0.0, radius - STEM) * blend };
        if radius <= limit {
            continue;
        }
        m.positions[i][0] = (x * limit / radius) as f32;
        m.positions[i][2] = (z * limit / radius) as f32;
        changed = true;
    }
    if changed {
        let original = m.normals.clone();
        compute_vertex_normals(m);
        for i in 0..n {
            if m.part[i] != 0 {
                m.normals[i] = original[i];
            }
        }
    }
}

/// three's `computeVertexNormals` (indexed): area-weighted, accumulated in f32, normalized.
fn compute_vertex_normals(m: &mut EzMesh) {
    for nrm in m.normals.iter_mut() {
        *nrm = [0.0; 3];
    }
    let p = |v: u32| {
        let q = m.positions[v as usize];
        V3::new(q[0] as f64, q[1] as f64, q[2] as f64)
    };
    for t in m.indices.chunks_exact(3) {
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let cb = V3::new(c.x - b.x, c.y - b.y, c.z - b.z);
        let ab = V3::new(a.x - b.x, a.y - b.y, a.z - b.z);
        let n = V3::new(cb.y * ab.z - cb.z * ab.y, cb.z * ab.x - cb.x * ab.z, cb.x * ab.y - cb.y * ab.x);
        for &v in t {
            let o = &mut m.normals[v as usize];
            *o = [(o[0] as f64 + n.x) as f32, (o[1] as f64 + n.y) as f32, (o[2] as f64 + n.z) as f32];
        }
    }
    for o in m.normals.iter_mut() {
        let (x, y, z) = (o[0] as f64, o[1] as f64, o[2] as f64);
        let l = (x * x + y * y + z * z).sqrt();
        let l = if l == 0.0 || l.is_nan() { 1.0 } else { l };
        let s = 1.0 / l;
        *o = [(x * s) as f32, (y * s) as f32, (z * s) as f32];
    }
}

/// `keepTrunkAndCards`: a far tree keeps its leaf cards and the clear stem under them.
fn keep_trunk_and_cards(m: &mut EzMesh, clearance: f64) {
    let mut kept = Vec::with_capacity(m.indices.len());
    for t in m.indices.chunks_exact(3) {
        let leaf = t.iter().any(|&v| m.part[v as usize] as f64 > 0.5);
        let stem = t.iter().all(|&v| {
            let q = m.positions[v as usize];
            (q[1] as f64) < clearance && js_hypot(&[q[0] as f64, q[2] as f64]) < 0.3
        });
        if leaf || stem {
            kept.extend_from_slice(t);
        }
    }
    m.indices = kept;
}

/// three's `computeBoundingSphere` radius (box centre, farthest vertex).
fn bounding_radius(m: &EzMesh) -> f64 {
    let flat: Vec<f32> = m.positions.iter().flatten().copied().collect();
    let c = Box3::of(&flat).center();
    let mut max_sq = 0.0f64;
    for q in &m.positions {
        let (dx, dy, dz) = (c[0] - q[0] as f64, c[1] - q[1] as f64, c[2] - q[2] as f64);
        max_sq = js_max(max_sq, dx * dx + dy * dy + dz * dz);
    }
    max_sq.sqrt()
}

/// The street form of an already-built ez mesh (`buildStreetTreeGeometry`
/// after its `buildEzTreeGeometry` call). `species` is the id the mesh was built for.
pub(crate) fn street_form_of(species: &str, source: &EzMesh, coarse: bool, distant: bool) -> Result<StreetTreeMesh> {
    let d = EzData::get()?;
    let mut m = source.clone();
    if species == "street-oak" || (coarse && species == "street-ash") {
        prune_upright_street_stem(&mut m);
    }
    if distant {
        keep_trunk_and_cards(&mut m, d.street.min_leaf_clearance_m);
    }
    let sp = d.species(species)?;
    let mut street_pruned = None;
    if let Some(reach) = sp.facade_reach_m.filter(|r| r.is_finite() && *r > 0.0) {
        let mut max_z = 0.0f64;
        let mut top = 1e-3f64;
        for q in &m.positions {
            max_z = js_max(max_z, q[2] as f64);
            top = js_max(top, q[1] as f64);
        }
        let squeeze = if max_z > reach { reach / max_z } else { 1.0 };
        let lean = sp.street_lean_m.filter(|v| !v.is_nan()).unwrap_or(0.0);
        for q in m.positions.iter_mut() {
            let y = q[1] as f64;
            let mut z = q[2] as f64;
            if z > 0.0 {
                z *= squeeze;
            }
            z -= lean * (js_max(0.0, y) / top).powf(1.4);
            q[2] = z as f32;
        }
        street_pruned = Some((reach, lean));
    }
    let bounding_radius_m = bounding_radius(&m) + d.street.wind_bound_pad_m;
    Ok(StreetTreeMesh { species: species.to_string(), mesh: m, bounding_radius_m, street_pruned })
}

/// `buildStreetTreeGeometry(variant, coarse, distant)`: the form the street
/// pass draws for a variant (a species index near, a silhouette index past the
/// near ring). The window ring draws (coarse, !distant), the far ring
/// (coarse, distant), the near ring (!coarse, !distant); the near trees'
/// shadow proxies are the window forms.
pub fn build_street_tree_geometry(variant: usize, coarse: bool, distant: bool, mode: StreetTreeMode) -> Result<StreetTreeMesh> {
    let id = street_tree_species_id(variant, if coarse || distant { 1 } else { 0 }, mode)?;
    let tier = if distant { "distant" } else if coarse { "coarse" } else { "near" };
    let source = build_ez_tree(id, tier, 0).map_err(|e| anyhow!("{id} {tier}: {e:#}"))?;
    street_form_of(id, &source, coarse, distant)
}

/// The share of the sun's beam each street form lets through its crown, as the shadow paths draw
/// it: every leaf triangle passes what its atlas cell leaves open, wood stops all. Run by name:
/// `cargo test -p eo-props --lib crown_beam -- --nocapture`.
#[cfg(test)]
mod crown_beam_tests {
    use super::*;

    fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

    /// (mean share, share of rays nothing touched, share of rays under 1 % through)
    fn beam(m: &EzMesh, altitude_deg: f64, leaves: bool) -> (f64, f64, f64) {
        let d = EzData::get().unwrap();
        let at = |i: u32| m.positions[i as usize].map(f64::from);
        // each triangle with the share it passes
        let tris: Vec<([f64; 3], [f64; 3], [f64; 3], f64)> = m.indices.chunks_exact(3).filter_map(|t| {
            let leaf = t.iter().any(|&v| m.part[v as usize] == 1);
            if leaf && !leaves { return None; }
            let pass = if leaf {
                let uv = t.iter().fold([0.0, 0.0], |a, &v| [a[0] + f64::from(m.uvs[v as usize][0]) / 3.0, a[1] + f64::from(m.uvs[v as usize][1]) / 3.0]);
                let cell = d.cells.iter().find(|(_, r)| uv[0] >= r.u0.min(r.u1) && uv[0] <= r.u0.max(r.u1) && uv[1] >= r.v0.min(r.v1) && uv[1] <= r.v0.max(r.v1));
                1.0 - cell.and_then(|(id, _)| d.leaf_opaque_fraction.get(id)).copied().unwrap_or(0.5)
            } else { 0.0 };
            Some((at(t[0]), sub(at(t[1]), at(t[0])), sub(at(t[2]), at(t[0])), pass))
        }).collect();
        // the crown's core, from the leaves' own bounds
        let leaf_points: Vec<[f64; 3]> = m.indices.iter().filter(|&&v| m.part[v as usize] == 1).map(|&v| at(v)).collect();
        let bound = |k: usize| leaf_points.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p[k]), a.1.max(p[k])));
        let (x, y, z) = (bound(0), bound(1), bound(2));
        let centre = [(x.0 + x.1) / 2.0, (y.0 + y.1) / 2.0, (z.0 + z.1) / 2.0];
        let radius = [(x.1 - x.0) / 2.0, (y.1 - y.0) / 2.0, (z.1 - z.0) / 2.0];
        let (mut sum, mut clear, mut dark, mut n) = (0.0, 0usize, 0usize, 0usize);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut draw = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 11) as f64 / (1u64 << 53) as f64 };
        for azimuth in [0.3f64, 1.9, 3.5, 5.1] {
            let h = altitude_deg.to_radians();
            let dir = [h.cos() * azimuth.cos(), h.sin(), h.cos() * azimuth.sin()];
            let mut taken = 0;
            while taken < 300 {
                // a point in the inner 70 % of the crown: the ray through it is one "under the crown"
                let q = [2.0 * draw() - 1.0, 2.0 * draw() - 1.0, 2.0 * draw() - 1.0];
                if dot(q, q) > 1.0 { continue; }
                taken += 1;
                let p = [centre[0] + 0.7 * radius[0] * q[0], centre[1] + 0.7 * radius[1] * q[1], centre[2] + 0.7 * radius[2] * q[2]];
                let o = [p[0] - 100.0 * dir[0], p[1] - 100.0 * dir[1], p[2] - 100.0 * dir[2]];
                let mut through = 1.0;
                let mut touched = false;
                for &(a, e1, e2, pass) in &tris {
                    let pv = cross(dir, e2);
                    let det = dot(e1, pv);
                    if det.abs() < 1e-12 { continue; }
                    let tv = sub(o, a);
                    let u = dot(tv, pv) / det;
                    if !(0.0..=1.0).contains(&u) { continue; }
                    let qv = cross(tv, e1);
                    let v = dot(dir, qv) / det;
                    if v < 0.0 || u + v > 1.0 { continue; }
                    touched = true;
                    through *= pass;
                    if through < 1e-4 { break; }
                }
                sum += through;
                clear += usize::from(!touched);
                dark += usize::from(through < 0.01);
                n += 1;
            }
        }
        (sum / n as f64, clear as f64 / n as f64, dark as f64 / n as f64)
    }

    #[test]
    fn crown_beam_shares_of_the_street_forms() {
        let mode = StreetTreeMode::default();
        let count = street_tree_variant_count(0, mode).unwrap();
        for variant in 0..count {
            let near = build_street_tree_geometry(variant, false, false, mode).unwrap();
            let window = build_street_tree_geometry(variant, true, false, mode).unwrap();
            let far = build_street_tree_geometry(variant, true, true, mode).unwrap();
            // (noon on 27 December stands at 29 degrees in San Francisco; 5 is the last low sun)
            for altitude in [29.0, 5.0] {
                let [a, b, c] = [&near, &window, &far].map(|t| beam(&t.mesh, altitude, true));
                let bare = beam(&near.mesh, altitude, false).0;
                println!("{variant} {} {altitude} deg: near {:.1} % (clear {:.1}), window/shadow {:.1} % (clear {:.1}), far {:.1} % (clear {:.1}), bare {:.0} %",
                    near.species, 100.0 * a.0, 100.0 * a.1, 100.0 * b.0, 100.0 * b.1, 100.0 * c.0, 100.0 * c.1, 100.0 * bare);
            }
        }
    }
}
