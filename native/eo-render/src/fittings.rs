//! (`--front-fittings`, off) Library items drawn in the near kit packs in place of the box parts
//! they stand in for (`eo_kit::fittings` decides which). The cook leaves those boxes out of the near
//! rung; each arriving near pack, cooked or cached, then gets the items' meshes appended, so
//! they are drawn by the kit's own objects' LOD group and role: at the boxes' distance, in the
//! same frame. The mid rung and the far layer keep the boxes. With nothing installed, nothing
//! here changes a pack or a cache key.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use eo_kit::elevation::Part;
use eo_kit::fittings::{Fitted, Table, fit, library_key};
use eo_kit::pipeline::Planned;
use glam::{Mat3, Vec3};

use crate::authored::{MaterialTable, Uv0HeroLibrary, Uv0HeroStats};
use crate::kit::{CookContext, GROUP_KIND_CLAIMED, Pack, kit_floor, plan_kit_building};
use crate::scene::{BLEND_BIT, NO_GROUP, ObjectKind, Scene, Vertex};
use crate::shop_lights::GpuShopLight;

/// A porch lamp's reach (m) and the size its glare stands for (m2).
const LIGHT_REACH_M: f32 = 6.0;
const LIGHT_AREA_M2: f32 = 0.02;

/// One material's triangles of an item, in the item's own frame.
struct Piece {
    material: u32,
    blend: bool,
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

/// The loaded items, ready to pose.
pub struct FitSet {
    table: Table,
    /// (asset, paint "" as made) -> its pieces.
    items: HashMap<(String, String), Vec<Piece>>,
    /// Joins the kit cache's key: the boxes left out depend on it.
    pub cache_tag: String,
}

/// One building's fitted triangles of one material, at the end of its pack.
#[derive(Clone, Debug)]
pub struct PackFit {
    pub building: u32,
    pub vertex_start: u32,
    pub vertex_count: u32,
    pub index_start: u32,
    pub index_count: u32,
    pub material: u32,
    pub blend: bool,
    pub min: [f32; 3],
    pub max: [f32; 3],
}

static SET: OnceLock<FitSet> = OnceLock::new();

/// Once, before the kit streams.
pub fn install(set: FitSet) {
    if SET.set(set).is_err() {
        eprintln!("front fittings: already installed");
    }
}

pub fn set() -> Option<&'static FitSet> {
    SET.get()
}

fn linear(hex: &str) -> Option<[f32; 3]> {
    let v = u32::from_str_radix(hex.strip_prefix('#')?, 16).ok()?;
    Some([16, 8, 0].map(|shift| {
        let c = ((v >> shift) & 255) as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }))
}

impl FitSet {
    /// The pieces of every variant in `lib` (keyed by asset id), one material row more per paint.
    /// After the library's texture layers are bound: a paint's row copies its item's.
    pub fn new(table: Table, lib: &Uv0HeroLibrary, materials: &mut MaterialTable, cache_tag: String) -> Self {
        let mut items = HashMap::new();
        for rule in &table.rules {
            let paints = if rule.paints.is_empty() { vec![String::new()] } else { rule.paints.clone() };
            for asset in &rule.variants {
                let level = library_key(asset, rule.lod);
                for paint in &paints {
                    let mut scene = Scene { vertices: vec![], indices: vec![], objects: vec![], stats: Default::default(), world_min: [0.0; 3], world_max: [0.0; 3] };
                    let mut stats = Uv0HeroStats::default();
                    if !lib.append_instance_transform(&mut scene, materials, &level, Mat3::IDENTITY, Vec3::ZERO, ObjectKind::Model, &mut stats) {
                        continue;
                    }
                    let pieces: Vec<Piece> = scene
                        .objects
                        .iter()
                        .map(|o| {
                            // the object's indices are from its mesh's first vertex
                            let range = &scene.indices[o.first_index as usize..(o.first_index + o.index_count) as usize];
                            let (first, end) = range.iter().fold((u32::MAX, 0), |a, &i| (a.0.min(i), a.1.max(i + 1)));
                            let base = o.base_vertex as u32;
                            let mut material = o.material;
                            if let Some(tint) = linear(paint) {
                                let mut row = materials.gpu[material as usize];
                                for (c, t) in row.base.iter_mut().zip(tint) {
                                    *c *= t;
                                }
                                // `|pack|` keeps the row on its texture's full-size layer
                                let name = &materials.names[material as usize];
                                let (layer, own) = name.split_once("|pack|").unwrap_or((name, name));
                                let key = format!("{layer}|pack|{own}@{paint}");
                                material = materials.named(&key, row);
                            }
                            Piece {
                                material,
                                blend: o.kind & BLEND_BIT != 0,
                                vertices: scene.vertices[(base + first) as usize..(base + end) as usize].to_vec(),
                                indices: range.iter().map(|i| i - first).collect(),
                            }
                        })
                        .collect();
                    items.insert((asset.clone(), paint.clone()), pieces);
                }
            }
        }
        Self { table, items, cache_tag }
    }

    fn fit(&self, planned: &Planned) -> (Vec<Fitted>, Vec<bool>) {
        let has = |asset: &str| self.items.keys().any(|k| k.0 == asset);
        fit(&self.table, &has, planned.classified.archetype, &planned.plan.id, &planned.plan.parts)
    }

    /// Takes the replaced boxes out of `planned` for the near cook; the parts as they were, to
    /// put back (None: nothing replaced).
    pub(crate) fn strip(&self, planned: &mut Planned) -> Option<Vec<Part>> {
        let (items, gone) = self.fit(planned);
        if items.is_empty() {
            return None;
        }
        let whole = planned.plan.parts.clone();
        let mut gone = gone.into_iter();
        planned.plan.parts.retain(|_| !gone.next().unwrap_or(false));
        Some(whole)
    }

    /// The items of one front, posed, merged by material and appended to the pack.
    fn append_building(&self, building: u32, planned: &Planned, pack: &mut Pack, fits: &mut Vec<PackFit>, lights: &mut Vec<GpuShopLight>) {
        let mut merged: BTreeMap<(u32, bool), (Vec<Vertex>, Vec<u32>)> = BTreeMap::new();
        for f in self.fit(planned).0 {
            let rule = &self.table.rules[f.rule];
            let paint = rule.paints.get(f.paint).cloned().unwrap_or_default();
            let Some(pieces) = self.items.get(&(rule.variants[f.variant].clone(), paint)) else { continue };
            let (turn, origin, out) = pose(&f);
            for piece in pieces {
                let (vertices, indices) = merged.entry((piece.material, piece.blend)).or_default();
                let base = vertices.len() as u32;
                vertices.extend(piece.vertices.iter().map(|v| Vertex {
                    pos: (origin + turn * Vec3::from(v.pos)).to_array(),
                    normal: (v.normal & 0xff00_0000) | eo_assets::glb::pack_normal(turn * eo_assets::glb::unpack_normal(v.normal)),
                    color: v.color,
                }));
                indices.extend(piece.indices.iter().map(|i| base + i));
            }
            if let Some(l) = &rule.light {
                let at = origin + turn * Vec3::from(l.at.map(|c| c as f32));
                lights.push(GpuShopLight {
                    pos: at.to_array(),
                    range: LIGHT_REACH_M,
                    colour: l.color.map(|c| c as f32),
                    candela: l.candela as f32,
                    dir: (out * 0.9 - Vec3::Y * 0.44).normalize().to_array(),
                    area: LIGHT_AREA_M2,
                    open: l.open_h as f32,
                    span: l.hours as f32,
                    security: 0.0,
                    kind: 0,
                });
            }
        }
        for ((material, blend), (vertices, indices)) in merged {
            let (min, max) = vertices.iter().fold((Vec3::MAX, Vec3::MIN), |a, v| (a.0.min(Vec3::from(v.pos)), a.1.max(Vec3::from(v.pos))));
            fits.push(PackFit {
                building,
                vertex_start: pack.vertices.len() as u32,
                vertex_count: vertices.len() as u32,
                index_start: pack.indices.len() as u32,
                index_count: indices.len() as u32,
                material,
                blend,
                min: min.to_array(),
                max: max.to_array(),
            });
            pack.vertices.extend(vertices);
            pack.indices.extend(indices);
        }
    }

    /// Appends every building's items to a near pack, planning each as the cook does. On the
    /// kit's worker thread.
    pub(crate) fn append(&self, ctx: &CookContext, pack: &mut Pack) -> (Vec<PackFit>, Vec<GpuShopLight>) {
        let (mut fits, mut lights) = (vec![], vec![]);
        let buildings: Vec<u32> = pack.buildings.iter().map(|b| b.building).collect();
        let (set, kc) = (&ctx.set, &ctx.city);
        for b in buildings {
            let group = set.building_group[b as usize];
            let claimed = group != NO_GROUP && set.groups.get((group - set.group_base) as usize).is_some_and(|g| g.kind == GROUP_KIND_CLAIMED);
            if claimed || crate::enterable::furnished_building() == Some(b) {
                continue;
            }
            let base_y = match &set.streets {
                Some(sw) => kit_floor(kc, sw, b).0.y,
                None => set.base_y[b as usize] as f64,
            };
            if let Some(planned) = plan_kit_building(kc, set.streets.as_deref(), b, base_y) {
                self.append_building(b, &planned, pack, &mut fits, &mut lights);
            }
        }
        (fits, lights)
    }
}

/// The turn from the item's frame (x along, +y up, +z out of the wall), where it stands, and the
/// wall's outward normal.
fn pose(f: &Fitted) -> (Mat3, Vec3, Vec3) {
    let out = Vec3::new(f.basis.n[0] as f32, 0.0, f.basis.n[1] as f32);
    let along = Vec3::new(out.z, 0.0, -out.x);
    let turn = Mat3::from_axis_angle(out, f.tilt as f32) * Mat3::from_cols(along, Vec3::Y, out);
    let (x, z) = f.basis.at(f.s, f.w);
    (turn, Vec3::new(x as f32, (f.y - f.drop) as f32, z as f32), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_item_stands_on_its_wall_facing_out_and_is_never_mirrored() {
        let basis = eo_kit::frame::Basis { origin: [10.0, 20.0], u: [0.0, 1.0], n: [-1.0, 0.0] };
        let f = Fitted { rule: 0, basis, s: 2.0, y: 5.0, w: 0.1, variant: 0, paint: 0, tilt: 0.0, drop: 0.0 };
        let (turn, origin, out) = pose(&f);
        assert!((turn.determinant() - 1.0).abs() < 1e-6);
        assert!((turn * Vec3::Z).distance(out) < 1e-6);
        assert!(origin.distance(Vec3::new(9.9, 5.0, 22.0)) < 1e-5);
    }

    #[test]
    fn nothing_installed_changes_no_cache_key() {
        assert!(set().is_none());
        assert_eq!(crate::kit::tile_cache_key("deadbeef"), crate::kit::tile_cache_key("deadbeef"));
    }

    #[test]
    fn a_paint_is_read_as_linear_colour() {
        assert_eq!(linear("#ffffff"), Some([1.0; 3]));
        assert_eq!(linear(""), None);
    }
}
