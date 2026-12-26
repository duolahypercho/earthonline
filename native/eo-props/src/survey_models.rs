//! Photoreal Trees' offline growth records. One reusable mesh per eligible
//! catalogue row and distance, independent of the number of placed trees.
//! The manifest maps rows to dense slots even when the prop cache is warm.

use crate::arbor::species::{SPECIES_TABLE_JSON, SpeciesTable};
use crate::eztree::{AtlasRect, EzData, EzMesh};
use anyhow::{Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

mod box_wood;
pub mod collection;
mod foliage;
pub mod forms; // (`--tree-forms`) each species' own proportions and shapes
pub use foliage::canopy::grove::{Attachment, GroveCook, GroveFit, GroveKind};
pub mod leaf_relief; // (`--leaf-relief`) its drawn leaves' relief and optics
pub mod leaf_shapes; // (`--leaf-shapes`) what a close blade polygon draws
pub mod stem; // (`--species-bark`) swept close wood and each species' bark

pub const WIDTH: f32 = 6.;
pub const HEIGHT: f32 = 10.;
const DATA: &[u8] = include_bytes!("../data/survey-models-v1.json.gz");
const NOTICE: &str = include_str!("../data/survey-models-v1.json.NOTICE.txt");
static NATURAL_LEAVES: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set_natural_leaves(on: bool) {
    NATURAL_LEAVES.store(on, Ordering::Relaxed);
}

pub fn natural_leaves() -> bool {
    NATURAL_LEAVES.load(Ordering::Relaxed)
}

// This switch is configured once at startup, before any prop workers start.
static BOX_GROWTH: AtomicBool = AtomicBool::new(false);

pub fn set_box_growth(on: bool) {
    BOX_GROWTH.store(on, Ordering::Relaxed);
}

pub fn box_growth() -> bool {
    BOX_GROWTH.load(Ordering::Relaxed) && botanical_box()
}

static BOTANICAL_BOX: AtomicBool = AtomicBool::new(false);

pub fn set_botanical_box(on: bool) {
    BOTANICAL_BOX.store(on, Ordering::Relaxed);
}

pub fn botanical_box() -> bool {
    BOTANICAL_BOX.load(Ordering::Relaxed) && leaf_geometry()
}

pub fn brisbane_box_row() -> Result<usize> {
    static ROW: OnceLock<usize> = OnceLock::new();
    if let Some(&row) = ROW.get() {
        return Ok(row);
    }
    let row = SpeciesTable::get()?.rows.iter().position(|s| s.key == "Lophostemon confertus")
        .ok_or_else(|| anyhow::anyhow!("Brisbane box survey row missing"))?;
    Ok(*ROW.get_or_init(|| row))
}

static LEAF_GEOMETRY: AtomicBool = AtomicBool::new(false);

pub fn set_leaf_geometry(on: bool) {
    LEAF_GEOMETRY.store(on, Ordering::Relaxed);
}

pub fn leaf_geometry() -> bool {
    LEAF_GEOMETRY.load(Ordering::Relaxed) && natural_leaves() && enabled()
}

pub fn model_count() -> Result<usize> {
    if forms::active() {
        return forms::count();
    }
    Ok(manifest()?.rows.len())
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static SURVEY: AtomicBool = AtomicBool::new(false);

pub fn configure(near: bool, far: bool) {
    ENABLED.store(near, Ordering::Relaxed);
    SURVEY.store(near || far, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}
pub fn survey_required() -> bool {
    SURVEY.load(Ordering::Relaxed)
}

#[derive(Deserialize)]
struct Manifest {
    sha256: String,
    table: String,
    placements: String,
    rows: Vec<usize>,
    vacant: Vec<u32>,
}

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn manifest() -> Result<&'static Manifest> {
    static META: OnceLock<Result<Manifest, String>> = OnceLock::new();
    let result = META.get_or_init(|| {
        let read = || -> Result<Manifest> {
            let m: Manifest = serde_json::from_str(NOTICE)?;
            ensure!(
                digest(DATA) == m.sha256
                    && digest(SPECIES_TABLE_JSON.as_bytes()) == m.table
                    && digest(crate::data::PROPS_JS_GZ) == m.placements,
                "survey model data or source changed; rebuild survey models"
            );
            ensure!(
                m.rows.windows(2).all(|p| p[0] < p[1]) && m.vacant.windows(2).all(|p| p[0] < p[1]),
                "unordered survey model manifest"
            );
            Ok(m)
        };
        read().map_err(|e| e.to_string())
    });
    result.as_ref().map_err(|e| anyhow::anyhow!("{e}"))
}

pub fn source_hash() -> &'static str {
    static HASH: [OnceLock<String>; 320] = [const { OnceLock::new() }; 320];
    let natural = natural_leaves();
    let close = leaf_geometry();
    let botanical = botanical_box();
    let growth = box_growth();
    // (`--leaf-shapes`) the close polygons' own outline, width and cells: a library of its own
    let shapes = leaf_shapes::enabled();
    let reshaped = forms::active();
    let measured = leaf_shapes::measured();
    let full = leaf_shapes::full();
    HASH[natural as usize + close as usize + botanical as usize + growth as usize + 5 * shapes as usize + 10 * collection::active() as usize + 20 * reshaped as usize + 40 * stem::species_bark() as usize + 80 * measured as usize + 160 * full as usize].get_or_init(|| {
        let mut sha = Sha256::new();
        sha.update(NOTICE.as_bytes());
        collection::source_hash(&mut sha);
        if natural {
            sha.update(foliage::NOTICE.as_bytes());
            sha.update(include_bytes!("survey_models/foliage.rs"));
        }
        if close {
            sha.update(b"close-leaves-v1");
            sha.update(include_bytes!("survey_models/foliage/canopy.rs"));
        }
        if shapes {
            sha.update(b"leaf-shapes-v1");
            sha.update(include_bytes!("survey_models/leaf_shapes.rs"));
        }
        if growth {
            sha.update(include_bytes!("survey_models/box_wood.rs"));
        }
        if botanical {
            sha.update(include_bytes!("survey_models/foliage/canopy/box_tree.rs"));
            sha.update(include_bytes!("survey_models/foliage/box_lods.rs"));
        }
        if reshaped {
            sha.update(b"tree-forms-v1");
            sha.update(forms::NOTICE.as_bytes());
            sha.update(include_bytes!("survey_models/forms.rs"));
        }
        if measured {
            sha.update(b"measured-leaves-v1");
            sha.update(include_bytes!("survey_models/foliage/canopy/measured.rs"));
            sha.update(include_bytes!("survey_models/foliage/canopy/measured_table.rs"));
        }
        if full {
            sha.update(b"full-crowns-v1");
            sha.update(include_bytes!("survey_models/foliage/canopy/ramify.rs"));
            sha.update(forms::FORKS);
        }
        stem::hash(&mut sha);
        sha.update(include_bytes!("survey_models.rs"));
        sha.finalize().iter().map(|b| format!("{b:02x}")).collect()
    })
}

pub fn index(row: usize) -> Option<usize> {
    if row >= forms::SHAPE_REF {
        let slot = row - forms::SHAPE_REF;
        return (forms::active() && slot < forms::count().ok()?).then_some(slot);
    }
    manifest().ok()?.rows.binary_search(&row).ok()
}

/// (`--measured-leaves`) The measured one-sided leaf area of a species' crown, in the model's square
/// metres. None: the switch is off, or the tree is built from its own leaves (`--botanical-box`).
pub fn leaf_area(row: usize) -> Option<f32> {
    let own = botanical_box() && brisbane_box_row().ok() == Some(row);
    (leaf_shapes::measured() && !own).then(|| foliage::canopy::measured::leaf_area(row)).flatten()
}

/// Every slot that holds a model of a species-table row: its shapes with `--tree-forms`, else its
/// one model. Reads no mesh.
pub fn slots_of(row: usize) -> Vec<usize> {
    if forms::active() { forms::slots_of(row) } else { index(row).into_iter().collect() }
}

pub fn vacant_ids() -> Result<&'static [u32]> {
    Ok(&manifest()?.vacant)
}

pub struct SurveyModel {
    pub row: usize,
    /// 0 for the old atlas. Increasing values from dense needles to thin blades.
    pub transmission_class: u8,
    pub lods: [EzMesh; 3],
}

#[derive(Deserialize)]
struct Growth {
    row: usize,
    key: String,
    rgb: [u8; 3],
    // Parent, x, y, z and radius in millimetres.
    wood: [Vec<[i16; 5]>; 3],
    leaves: Vec<[i16; 3]>,
}

pub fn models() -> Result<&'static [SurveyModel]> {
    static FORMS: [OnceLock<Result<Vec<SurveyModel>, String>>; 256] = [const { OnceLock::new() }; 256];
    let natural = natural_leaves();
    // (`--leaf-shapes`) the closest level's blades are its canvases: forms of their own
    FORMS[natural as usize + botanical_box() as usize + box_growth() as usize + 4 * leaf_shapes::enabled() as usize + 8 * collection::active() as usize + 16 * forms::active() as usize + 32 * stem::species_bark() as usize + 64 * leaf_shapes::measured() as usize + 128 * leaf_shapes::full() as usize]
        .get_or_init(|| cook(natural).map_err(|e| e.to_string()))
        .as_deref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// The close tier is a transient iterator. Only the packed GPU vertices
/// survive the cook, and a warm prop library needs no generation at all.
pub fn close_meshes() -> Result<impl Iterator<Item = Result<(usize, EzMesh)>>> {
    close_tier(false)
}

/// The close tier and its key without `--leaf-shapes`' canvases, whatever the
/// switch. The distant impostors bake these, so a bake and its cache are the
/// same with the switch on and off.
pub fn close_meshes_plain() -> Result<impl Iterator<Item = Result<(usize, EzMesh)>>> {
    close_tier(true)
}

pub fn source_hash_plain() -> &'static str {
    leaf_shapes::plain(source_hash)
}

fn close_tier(plain: bool) -> Result<impl Iterator<Item = Result<(usize, EzMesh)>>> {
    let meta = manifest()?;
    let ez = EzData::get()?;
    let (records, foliage, bases) = if forms::active() {
        forms::records(botanical_box())?
    } else {
        let mut records: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
        let mut foliage = foliage::load(meta)?;
        ensure!(records.len() == meta.rows.len(), "wrong close tree count");
        collection::replace(&mut records, &mut foliage)?;
        let bases = vec![None; records.len()];
        (records, foliage, bases)
    };
    Ok(records.into_iter().zip(foliage).zip(bases).map(move |((g, crown), base)| {
        let grow = || g.mesh_with_detail(0, ez.bark, ez.bark, Some(&crown), true);
        let mut mesh = if plain { leaf_shapes::plain(grow) } else { grow() }?;
        if let Some(base) = base {
            let near = leaf_shapes::plain(|| g.mesh(0, ez.bark, ez.bark, Some(&crown)))?;
            forms::Reshape::of(&near, base)?.apply(&mut mesh);
        }
        Ok((g.row, mesh))
    }))
}

fn cook(natural: bool) -> Result<Vec<SurveyModel>> {
    let meta = manifest()?;
    let table = SpeciesTable::get()?;
    let ez = EzData::get()?;
    let (records, foliage, bases) = if natural && forms::active() {
        let (records, foliage, bases) = forms::records(botanical_box())?;
        (records, Some(foliage), bases)
    } else {
        let mut records: Vec<Growth> = serde_json::from_reader(flate2::read::GzDecoder::new(DATA))?;
        ensure!(records.len() == meta.rows.len(), "wrong survey model count");
        let mut foliage = natural.then(|| foliage::load(meta)).transpose()?;
        if let Some(crowns) = &mut foliage {
            collection::replace(&mut records, crowns)?;
        }
        ensure!(records.iter().zip(&meta.rows).all(|(g, &row)| g.row == row), "survey row order changed");
        let bases = vec![None; records.len()];
        (records, foliage, bases)
    };
    records
        .iter()
        .zip(bases)
        .enumerate()
        .map(|(slot, (g, base))| {
            let row = g.row;
            let crown = foliage.as_ref().map(|data| &data[slot]);
            let profile = table
                .rows
                .get(row)
                .ok_or_else(|| anyhow::anyhow!("unknown survey row {row}"))?;
            ensure!(
                g.key == profile.key
                    && matches!(profile.rank.as_str(), "species" | "cultivar")
                    && profile.archetype != "palm",
                "invalid survey row {row}"
            );
            let cell = match profile.archetype.as_str() {
                "conifer" => "pine",
                "weeping" | "eucalypt" | "vase" => "ash",
                "flowering-deciduous" | "columnar" => "aspen",
                _ => "oak",
            };
            let leaf = *ez
                .cells
                .get(cell)
                .ok_or_else(|| anyhow::anyhow!("missing leaf atlas cell {cell}"))?;
            let mut lods = [
                g.mesh(0, ez.bark, leaf, crown)?,
                g.mesh(1, ez.bark, leaf, crown)?,
                g.mesh(2, ez.bark, leaf, crown)?,
            ];
            if let Some(base) = base {
                let near = leaf_shapes::plain(|| g.mesh(0, ez.bark, leaf, crown))?;
                let reshape = forms::Reshape::of(&near, base)?;
                lods.iter_mut().for_each(|m| reshape.apply(m));
            }
            let transmission_class = crown.map_or(0, |c| c.transmission(&g.key));
            Ok(SurveyModel {
                row,
                lods,
                transmission_class,
            })
        })
        .collect()
}

type V = [f32; 3];
fn add(a: V, b: V) -> V {
    std::array::from_fn(|k| a[k] + b[k])
}
fn mul(a: V, f: f32) -> V {
    a.map(|x| x * f)
}
fn unit(a: V) -> V {
    let len = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    if len > 1e-6 {
        mul(a, len.recip())
    } else {
        [0., 1., 0.]
    }
}
fn cross([x, y, z]: V, [a, b, c]: V) -> V {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
fn vertex(m: &mut EzMesh, p: V, n: V, color: V, part: u8, cell: AtlasRect, u: f32, v: f32) {
    m.positions.push(p);
    m.normals.push(n);
    m.colors.push(color);
    m.part.push(part);
    m.uvs.push([
        cell.u0 as f32 + u * (cell.u1 - cell.u0) as f32,
        cell.v0 as f32 + v * (cell.v1 - cell.v0) as f32,
    ]);
}

impl Growth {
    fn mesh(
        &self,
        level: usize,
        bark: AtlasRect,
        leaf: AtlasRect,
        crown: Option<&foliage::Crown>,
    ) -> Result<EzMesh> {
        self.mesh_with_detail(level, bark, leaf, crown, false)
    }

    fn mesh_with_detail(
        &self,
        level: usize,
        bark: AtlasRect,
        leaf: AtlasRect,
        crown: Option<&foliage::Crown>,
        close: bool,
    ) -> Result<EzMesh> {
        let mut m = EzMesh::default();
        let mut lifted;
        let mut nodes = &self.wood[level];
        // A few four-segment skeletons stop below the clearance plane.
        // Continue the existing leader into the crown using the nearest
        // higher joint from the middle level, without adding another ring.
        if level == 2
            && crown.is_some()
            && let Some((tip, top)) = nodes.iter().enumerate().max_by_key(|(_, n)| n[2])
            && top[2] < 4800
        {
            let next = self.wood[1]
                .iter()
                .filter(|n| n[2] >= 4800)
                .min_by_key(|n| {
                    let dx = i32::from(n[1]) - i32::from(top[1]);
                    let dz = i32::from(n[3]) - i32::from(top[3]);
                    let dy = i32::from(n[2]) - 4800;
                    dx * dx + dy * dy + dz * dz
                })
                .ok_or_else(|| anyhow::anyhow!("missing crown leader for {}", self.key))?;
            lifted = nodes.clone();
            lifted[tip][1..4].copy_from_slice(&next[1..4]);
            nodes = &lifted;
        }
        ensure!(
            nodes.len() > 1 && nodes[0][0] == -1 && !self.leaves.is_empty(),
            "empty survey tree"
        );
        // (`--full-crowns`) the shoots' own wood, and the skeleton as thick as they ask
        let net = match crown {
            Some(crown) => foliage::canopy::measured::net(crown, self, level, close, nodes)?,
            None => None,
        };
        if let Some(net) = &net {
            nodes = &net.nodes;
        }
        let shaped;
        let stem_segments = if box_growth() && self.key == "Lophostemon confertus" {
            shaped = box_wood::shape(nodes, &self.wood[0])?;
            nodes = &shaped;
            box_wood::stem(&mut m, nodes, level, bark)?
        } else {
            0
        };
        let point = |n: [i16; 5]| mul([n[1] as f32, n[2] as f32, n[3] as f32], 0.001);
        let sides = [6, 4, 3][level];
        // (`--species-bark`) the species' bark colour and scan height, and the
        // close wood swept a limb at a time in place of the tubes
        let barked = (stem::species_bark() && crown.is_some())
            .then(|| (stem::vertex_colour(&self.key), stem::tile_height(&self.key)));
        let swept = close && barked.is_some();
        if swept {
            stem::sweep(&mut m, nodes, stem_segments, &self.key, bark)?;
        }
        let tubes = if swept { nodes.len() } else { 1 + stem_segments };
        for (i, &node) in nodes.iter().enumerate().skip(tubes) {
            let parent = node[0] as usize;
            ensure!(parent < i, "unrooted survey branch");
            let base = nodes[parent];
            let a = point(base);
            let b = point(node);
            let axis = unit(add(b, mul(a, -1.)));
            let right = unit(cross(
                axis,
                if axis[0].abs() < 0.9 {
                    [1., 0., 0.]
                } else {
                    [0., 0., 1.]
                },
            ));
            let across = cross(axis, right);
            let r = node[4] as f32 * 0.001;
            let r0 = (base[4] as f32 * 0.001).min(r * 1.8);
            // Spend the near budget on the stem, then taper the rings as the
            // branches narrow to free triangles for the terminal leaves.
            let sides = if crown.is_some() && level == 0 {
                if r0 > 0.09 {
                    8
                } else if r0 > 0.047 {
                    6
                } else if r0 > 0.024 {
                    4
                } else {
                    3
                }
            } else {
                sides
            };
            // Overlap successive rings slightly to close bends.
            let first = m.positions.len() as u32;
            let (stem, twig) = if let Some((colour, _)) = barked {
                (colour, colour)
            } else if crown.is_some() {
                (
                    foliage::wood(&self.key, r0, a[1]),
                    foliage::wood(&self.key, r, b[1]),
                )
            } else {
                ([0.78, 0.74, 0.7], [0.87, 0.83, 0.8])
            };
            // metres along the bark, as far as one scan's height
            let top = barked.map_or(1., |(_, tall)| {
                let d = add(b, mul(a, -1.));
                (d.iter().map(|x| x * x).sum::<f32>().sqrt() / tall).min(1.)
            });
            for j in 0..=sides {
                let u = j as f32 / sides as f32;
                let (s, c) = (std::f32::consts::TAU * u).sin_cos();
                let n = add(mul(right, c), mul(across, s));
                let p = add(add(a, mul(axis, -0.32 * r0)), mul(n, r0));
                let q = add(add(b, mul(axis, 0.32 * r)), mul(n, r));
                vertex(&mut m, p, n, stem, 0, bark, u, 0.);
                vertex(&mut m, q, n, twig, 0, bark, u, top);
                if j > 0 {
                    let k = first + 2 * j;
                    m.indices.extend([k - 2, k, k + 1, k - 2, k + 1, k - 1]);
                }
            }
        }
        m.user.wood_vertex_count = m.positions.len() as u32;
        m.user.wood_triangles = m.triangles() as u32;
        if let Some(crown) = crown {
            if close {
                crown.grow_individual(self, &mut m, nodes, bark, net.as_ref())?;
            } else {
                crown.grow(self, &mut m, level, nodes, net.as_ref())?;
            }
        } else {
            self.flat_leaves(&mut m, level, leaf);
        }
        m.user.leaf_triangles = m.triangles() as u32 - m.user.wood_triangles;
        m.user.height_m = HEIGHT as f64;
        m.user.half_crown_m = (WIDTH / 2.) as f64;
        Ok(m)
    }

    fn flat_leaves(&self, m: &mut EzMesh, level: usize, leaf: AtlasRect) {
        // The atlas already contains green leaves. Apply the catalogue's colour
        // relative to the mid-green reference, with a crown-interior shadow.
        let tint: V = std::array::from_fn(|i| {
            let ratio = self.rgb[i] as f32 / [70., 88., 64.][i];
            ([0.68, 0.62, 0.95][i] * ratio.powf(1.45)).min(1.)
        });
        for (i, &xyz) in self.leaves.iter().take([650, 138, 28][level]).enumerate() {
            let mut p = mul(xyz.map(f32::from), 0.001);
            let h = crate::arbor::instance_hash(self.row as f64, i as f64);
            let rand = |k: u32| ((h >> (k * 16)) & 65535) as f32 / 65535.;
            let (s, c) = (rand(0) * std::f32::consts::TAU).sin_cos();
            let (pitch, up) = ((rand(1) - 0.5) * 2.35).sin_cos();
            let span = [0.56, 1.14, 1.95][level] * (0.8 + 0.4 * rand(2));
            let right = mul([c, 0., s], span);
            let vertical = mul([-s * pitch, up, c * pitch], span);
            let radial = p[0].hypot(p[2]);
            let factor = ((WIDTH / 2. - span * 0.87) / radial.max(0.001)).min(1.);
            p[0] *= factor;
            p[2] *= factor;
            p[1] = p[1].clamp(4.3 + span * up, HEIGHT - span * up);
            let normal = unit([p[0] - s * 0.4, p[1] - 6.2, p[2] + c * 0.4]);
            let color = mul(
                tint,
                (0.54 + 0.048 * (p[1] - 4.) + 0.08 * radial + rand(3) * 0.12).min(1.),
            );
            let k = m.positions.len() as u32;
            for (u, v) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
                let mut q = add(add(p, mul(right, u * 2. - 1.)), mul(vertical, v * 2. - 1.));
                let f = ((WIDTH / 2.) / q[0].hypot(q[2]).max(0.001)).min(1.);
                q[0] *= f;
                q[2] *= f;
                vertex(m, q, normal, color, 1, leaf, u, v);
            }
            m.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn survey_models_are_bounded_and_identified() {
        let m = models().unwrap();
        assert!(!m.is_empty());
        for (slot, model) in m.iter().enumerate() {
            assert_eq!(index(model.row), Some(slot));
            for (mesh, cap) in model.lods.iter().zip([2500, 420, 80]) {
                assert!(mesh.triangles() <= cap);
                assert!(mesh.user.wood_triangles > 0 && mesh.user.leaf_triangles > 0);
                assert!(
                    mesh.indices
                        .iter()
                        .all(|&i| (i as usize) < mesh.positions.len())
                );
                for (i, &[x, y, z]) in mesh.positions.iter().enumerate() {
                    assert!(
                        x.hypot(z) <= WIDTH * 0.5 + 0.001 && y <= HEIGHT + 0.001,
                        "{}",
                        model.row
                    );
                    if mesh.part[i] == 1 {
                        assert!(y >= 4.299);
                    }
                }
            }
        }
        for i in [16, 66, 169, 236, 423, 427] {
            assert_eq!(index(i), None);
        }
    }
}
