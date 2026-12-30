//! (`--front-fittings`, off) Library items drawn in the near kit packs in place of the box parts
//! they stand in for (`eo_kit::fittings` decides which). The cook leaves those boxes out of the near
//! rung; each arriving near pack, cooked or cached, then gets the items' meshes appended, so
//! they are drawn by the kit's own objects' LOD group and role: at the boxes' distance, in the
//! same frame. The mid rung and the far layer keep the boxes. With nothing installed, nothing
//! here changes a pack or a cache key. A run's piece is cut (and a rail's sheared to its pitch,
//! never scaled), and a number plate's digits are flat strokes made here.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use eo_kit::elevation::Part;
use eo_kit::fittings::{Cut, Digits, Fitted, Rule, RunKind, Table, fit, library_key};
use eo_kit::pipeline::Planned;
use glam::{Mat3, Vec3};

use crate::authored::{GpuMaterial, MaterialTable, Uv0HeroLibrary, Uv0HeroStats, pack_uv0_f16};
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
    /// The house numbers' dark glaze.
    digit_material: u32,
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
    /// Part of the front door's leaf: the game turns its vertices about the hinge.
    pub swings: bool,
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
                            if let Some(tint) = linear(paint).filter(|_| rule.paints_material(&materials.names[o.material as usize])) {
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
        let glaze = GpuMaterial { base: [0.015, 0.018, 0.03, 1.0], params: [0.25, 0.0, 0.0, 0.0], flags: 0, ..GpuMaterial::vertex_colour() };
        let digit_material = materials.named("fittings|digit", glaze);
        Self { table, items, cache_tag, digit_material }
    }

    fn fit(&self, planned: &Planned) -> (Vec<Fitted>, Vec<bool>) {
        let has = |asset: &str| self.items.keys().any(|k| k.0 == asset);
        fit(&self.table, &has, planned.classified.archetype, &planned.plan.id, &planned.plan.parts)
    }

    /// Whether a rule that `asks` has one of its items loaded.
    fn has_rule(&self, asks: impl Fn(&Rule) -> bool) -> bool {
        self.table.rules.iter().any(|r| asks(r) && r.variants.iter().any(|v| self.items.keys().any(|k| k.0 == *v)))
    }

    /// Takes the replaced boxes out of `planned` for the near cook; the parts as they were, to
    /// put back (None: nothing replaced).
    pub(crate) fn strip(&self, planned: &mut Planned) -> Option<Vec<Part>> {
        let (items, gone) = self.fit(planned);
        if items.is_empty() {
            return None;
        }
        let whole = planned.plan.parts.clone();
        let (removed, kept) = whole.iter().cloned().zip(gone).partition::<Vec<_>, _>(|(_, gone)| *gone);
        planned.plan.parts = kept.into_iter().map(|(p, _)| p).collect();
        // the wall still wears what they cause (`--wall-condition`)
        planned.stripped = removed.into_iter().map(|(p, _)| p).collect();
        Some(whole)
    }

    /// The items of one front, posed, merged by material and appended to the pack.
    fn append_building(&self, building: u32, planned: &Planned, pack: &mut Pack, fits: &mut Vec<PackFit>, lights: &mut Vec<GpuShopLight>) {
        let mut merged: BTreeMap<(u32, bool, bool), (Vec<Vertex>, Vec<u32>)> = BTreeMap::new();
        for f in self.fit(planned).0 {
            let rule = &self.table.rules[f.rule];
            let paint = rule.paints.get(f.paint).cloned().unwrap_or_default();
            let Some(pieces) = self.items.get(&(rule.variants[f.variant].clone(), paint)) else { continue };
            let (turn, origin, out) = pose(&f);
            let mut add = |material: u32, blend: bool, from: &[Vertex], tris: &[u32]| {
                let (vertices, indices) = merged.entry((material, blend, rule.swings)).or_default();
                let base = vertices.len() as u32;
                vertices.extend(from.iter().map(|v| Vertex {
                    pos: (origin + turn * Vec3::from(v.pos)).to_array(),
                    normal: (v.normal & 0xff00_0000) | eo_assets::glb::pack_normal(turn * eo_assets::glb::unpack_normal(v.normal)),
                    color: v.color,
                }));
                indices.extend(tris.iter().map(|i| base + i));
            };
            for piece in pieces {
                match &f.cut {
                    Some(cut) => {
                        let (vertices, indices) = cut_piece(&piece.vertices, &piece.indices, cut);
                        add(piece.material, piece.blend, &vertices, &indices);
                    }
                    None => add(piece.material, piece.blend, &piece.vertices, &piece.indices),
                }
            }
            if let Some(d) = &rule.digits {
                let (vertices, indices) = number_strokes(d, f.number);
                add(self.digit_material, false, &vertices, &indices);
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
        for ((material, blend, swings), (vertices, indices)) in merged {
            if indices.is_empty() {
                continue;
            }
            let (min, max) = vertices.iter().fold((Vec3::MAX, Vec3::MIN), |a, v| (a.0.min(Vec3::from(v.pos)), a.1.max(Vec3::from(v.pos))));
            // (an open leaf stands across the way it lies closed: it is seen as far as it sweeps)
            let sweep = if swings { Vec3::new(1.0, 0.0, 1.0) * (max - min).with_y(0.0).max_element() } else { Vec3::ZERO };
            let (min, max) = (min - sweep, max + sweep);
            fits.push(PackFit {
                building,
                vertex_start: pack.vertices.len() as u32,
                vertex_count: vertices.len() as u32,
                index_start: pack.indices.len() as u32,
                index_count: indices.len() as u32,
                material,
                blend,
                swings,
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
            if let Some(mut planned) = plan_kit_building(kc, set.streets.as_deref(), b, base_y) {
                // as the cook leaves the plan: the steps down to the street, and the door's hinge side
                if self.has_rule(|r| r.run.as_ref().is_some_and(|run| run.kind == RunKind::Step)) && let Some(sw) = &set.streets {
                    planned = crate::front_fit::with_foot_steps(planned, sw, b, base_y);
                }
                if self.has_rule(|r| r.swings) && let Some(door) = crate::shopfront_door::street_door(&planned) {
                    crate::kit::hang_as_the_home_wants(ctx, b, base_y, &door, &mut planned);
                }
                self.append_building(b, &planned, pack, &mut fits, &mut lights);
            }
        }
        (fits, lights)
    }
}

/// A point of an edge cut at `t` from `a` to `b`. `u32::MAX` is a vertex without UVs.
fn between(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    let normal = eo_assets::glb::unpack_normal(a.normal).lerp(eo_assets::glb::unpack_normal(b.normal), t);
    let uv = |c: u32| [c as u16, (c >> 16) as u16].map(|bits| eo_farshore::half::f16::from_bits(bits).to_f32());
    let color = if a.color == u32::MAX || b.color == u32::MAX {
        a.color
    } else {
        let (p, q) = (uv(a.color), uv(b.color));
        pack_uv0_f16([p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t])
    };
    Vertex {
        pos: Vec3::from(a.pos).lerp(Vec3::from(b.pos), t).to_array(),
        normal: (a.normal & 0xff00_0000) | eo_assets::glb::pack_normal(normal),
        color,
    }
}

/// The triangles of an item between `cut.lo` and `cut.hi` on its x (or y), then sheared:
/// horizontal and vertical lengths stay as modelled.
fn cut_piece(vertices: &[Vertex], indices: &[u32], cut: &Cut) -> (Vec<Vertex>, Vec<u32>) {
    let axis = usize::from(cut.up);
    let (lo, hi) = (cut.lo as f32, cut.hi as f32);
    let (mut out, mut tris) = (Vec::<Vertex>::new(), Vec::<u32>::new());
    let mut kept: HashMap<u32, u32> = HashMap::new();
    for tri in indices.chunks_exact(3) {
        let corners = [tri[0], tri[1], tri[2]].map(|i| vertices[i as usize]);
        if corners.iter().all(|v| v.pos[axis] >= lo - 1e-5 && v.pos[axis] <= hi + 1e-5) {
            for &i in tri {
                let at = *kept.entry(i).or_insert_with(|| {
                    out.push(vertices[i as usize]);
                    out.len() as u32 - 1
                });
                tris.push(at);
            }
            continue;
        }
        // one half-space at a time
        let mut poly = corners.to_vec();
        for (limit, sign) in [(lo, 1.0f32), (hi, -1.0)] {
            let mut next = vec![];
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (da, db) = ((a.pos[axis] - limit) * sign, (b.pos[axis] - limit) * sign);
                if da >= 0.0 {
                    next.push(a);
                }
                if (da >= 0.0) != (db >= 0.0) {
                    next.push(between(&a, &b, da / (da - db)));
                }
            }
            poly = next;
        }
        if poly.len() < 3 {
            continue;
        }
        let first = out.len() as u32;
        let count = poly.len() as u32;
        out.extend(poly);
        for i in 1..count - 1 {
            tris.extend([first, first + i, first + i + 1]);
        }
    }
    let (k, pivot) = (cut.shear as f32, cut.pivot as f32);
    if k != 0.0 {
        for v in &mut out {
            v.pos[1] += k * (v.pos[0] - pivot);
            let n = eo_assets::glb::unpack_normal(v.normal);
            v.normal = (v.normal & 0xff00_0000) | eo_assets::glb::pack_normal(Vec3::new(n.x - k * n.y, n.y, n.z));
        }
    }
    (out, tris)
}

/// Each digit's strokes in a unit cell (x right, y up).
const DIGIT_STROKES: [&[&[[f32; 2]]]; 10] = [
    &[&[[0.3, 0.0], [0.7, 0.0], [1.0, 0.2], [1.0, 0.8], [0.7, 1.0], [0.3, 1.0], [0.0, 0.8], [0.0, 0.2], [0.3, 0.0]]],
    &[&[[0.2, 0.75], [0.55, 1.0], [0.55, 0.0]], &[[0.2, 0.0], [0.9, 0.0]]],
    &[&[[0.0, 0.8], [0.3, 1.0], [0.7, 1.0], [1.0, 0.8], [1.0, 0.65], [0.0, 0.0], [1.0, 0.0]]],
    &[&[[0.0, 0.85], [0.3, 1.0], [0.7, 1.0], [1.0, 0.82], [1.0, 0.68], [0.65, 0.52], [1.0, 0.36], [1.0, 0.18], [0.7, 0.0], [0.3, 0.0], [0.0, 0.15]], &[[0.35, 0.52], [0.65, 0.52]]],
    &[&[[0.75, 0.0], [0.75, 1.0], [0.0, 0.3], [1.0, 0.3]]],
    &[&[[0.95, 1.0], [0.1, 1.0], [0.05, 0.55], [0.65, 0.6], [1.0, 0.4], [1.0, 0.2], [0.7, 0.0], [0.3, 0.0], [0.0, 0.15]]],
    &[&[[0.85, 1.0], [0.35, 0.9], [0.0, 0.5], [0.0, 0.2], [0.3, 0.0], [0.7, 0.0], [1.0, 0.2], [1.0, 0.4], [0.7, 0.58], [0.3, 0.58], [0.0, 0.4]]],
    &[&[[0.0, 1.0], [1.0, 1.0], [0.4, 0.0]]],
    &[&[[0.3, 0.52], [0.05, 0.68], [0.05, 0.84], [0.3, 1.0], [0.7, 1.0], [0.95, 0.84], [0.95, 0.68], [0.7, 0.52], [0.3, 0.52], [0.0, 0.35], [0.0, 0.17], [0.3, 0.0], [0.7, 0.0], [1.0, 0.17], [1.0, 0.35], [0.7, 0.52]]],
    &[&[[0.15, 0.0], [0.65, 0.1], [1.0, 0.5], [1.0, 0.8], [0.7, 1.0], [0.3, 1.0], [0.0, 0.8], [0.0, 0.6], [0.3, 0.42], [0.7, 0.42], [1.0, 0.6]]],
];
/// A digit's drawn size and stroke width (m), inside its cell.
const DIGIT_W_M: f32 = 0.028;
const DIGIT_H_M: f32 = 0.048;
const DIGIT_STROKE_M: f32 = 0.006;

/// The number as flat strokes facing +z just over the plate's digit field.
fn number_strokes(d: &Digits, number: u32) -> (Vec<Vertex>, Vec<u32>) {
    let text = format!("{number:0width$}", width = d.cells as usize);
    let cell = d.width as f32 / d.cells.max(1) as f32;
    let [cx, cy, cz] = d.centre.map(|c| c as f32);
    let normal = eo_assets::glb::pack_normal(Vec3::Z);
    let (mut vertices, mut indices) = (vec![], vec![]);
    for (i, digit) in text.bytes().take(d.cells as usize).enumerate() {
        let left = cx - d.width as f32 / 2.0 + cell * (i as f32 + 0.5) - DIGIT_W_M / 2.0;
        let at = |p: [f32; 2]| Vec3::new(left + p[0] * DIGIT_W_M, cy + (p[1] - 0.5) * DIGIT_H_M, cz + 0.0003);
        for line in DIGIT_STROKES[usize::from(digit - b'0')] {
            for pair in line.windows(2) {
                let (p, q) = (at(pair[0]), at(pair[1]));
                let along = (q - p).normalize_or(Vec3::X) * (DIGIT_STROKE_M / 2.0);
                let side = Vec3::new(-along.y, along.x, 0.0);
                let base = vertices.len() as u32;
                for corner in [p - along - side, q + along - side, q + along + side, p - along + side] {
                    vertices.push(Vertex { pos: corner.to_array(), normal, color: u32::MAX });
                }
                indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }
    (vertices, indices)
}

/// The turn from the item's frame (x along, +y up, +z out of the wall), where it stands, and the
/// wall's outward normal.
fn pose(f: &Fitted) -> (Mat3, Vec3, Vec3) {
    let out = Vec3::new(f.basis.n[0] as f32, 0.0, f.basis.n[1] as f32);
    let along = Vec3::new(out.z, 0.0, -out.x);
    let way = if f.turned { -1.0 } else { 1.0 };
    let turn = Mat3::from_axis_angle(out, f.tilt as f32) * Mat3::from_cols(along * way, Vec3::Y, out * way);
    let (x, z) = f.basis.at(f.s, f.w);
    (turn, Vec3::new(x as f32, (f.y - f.drop) as f32, z as f32), out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_item_stands_on_its_wall_facing_out_and_is_never_mirrored() {
        let basis = eo_kit::frame::Basis { origin: [10.0, 20.0], u: [0.0, 1.0], n: [-1.0, 0.0] };
        let f = Fitted { rule: 0, basis, s: 2.0, y: 5.0, w: 0.1, variant: 0, paint: 0, tilt: 0.0, drop: 0.0, cut: None, number: 0, turned: false };
        let (turn, origin, out) = pose(&f);
        assert!((turn.determinant() - 1.0).abs() < 1e-6);
        assert!((turn * Vec3::Z).distance(out) < 1e-6);
        assert!(origin.distance(Vec3::new(9.9, 5.0, 22.0)) < 1e-5);
        // a leaf hung from the other side runs back along the wall, its other face to the street
        let (round, there, out) = pose(&Fitted { turned: true, ..f });
        assert!((round.determinant() - 1.0).abs() < 1e-6 && there == origin);
        assert!((round * Vec3::Z).distance(-out) < 1e-6 && (round * Vec3::X).distance(-(turn * Vec3::X)) < 1e-6);
    }

    #[test]
    fn nothing_installed_changes_no_cache_key() {
        assert!(set().is_none());
        assert!(!crate::kit::tile_cache_key("deadbeef").contains("fittings"));
    }

    fn quad(x0: f32, x1: f32) -> (Vec<Vertex>, Vec<u32>) {
        let normal = eo_assets::glb::pack_normal(Vec3::Z);
        let v = [[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]].map(|[x, y]| Vertex { pos: [x, y, 0.0], normal, color: pack_uv0_f16([x, y]) });
        (v.to_vec(), vec![0, 1, 2, 0, 2, 3])
    }

    fn area(v: &[Vertex], i: &[u32]) -> f32 {
        i.chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|k| Vec3::from(v[k as usize].pos));
                (b - a).cross(c - a).z / 2.0
            })
            .sum()
    }

    #[test]
    fn a_cut_piece_ends_on_the_cut_with_its_uvs_and_a_shear_scales_nothing() {
        let (v, i) = quad(-0.5, 0.5);
        let cut = Cut { up: false, lo: -0.5, hi: 0.2, shear: 0.7, pivot: -0.5 };
        let (cv, ci) = cut_piece(&v, &i, &cut);
        assert!(cv.iter().all(|p| p.pos[0] >= -0.5 - 1e-6 && p.pos[0] <= 0.2 + 1e-6));
        // a shear keeps area in its own plane; the cut leaves 0.7 of it
        assert!((area(&cv, &ci) - 0.7).abs() < 1e-5);
        // on the cut: the two edges and the triangles' shared diagonal, each 0.7 * 0.7 m up from where its uv was
        let on_cut: Vec<_> = cv.iter().filter(|p| (p.pos[0] - 0.2).abs() < 1e-6).collect();
        for p in &on_cut {
            let [u, v] = [p.color as u16, (p.color >> 16) as u16].map(|h| eo_farshore::half::f16::from_bits(h).to_f32());
            assert!((u - 0.2).abs() < 1e-3);
            assert!((p.pos[1] - v - 0.49).abs() < 1e-3, "y {} v {v}", p.pos[1]);
        }
        for y in [0.49, 1.19, 1.49] {
            assert!(on_cut.iter().any(|p| (p.pos[1] - y).abs() < 1e-5), "no point at {y}");
        }
    }

    #[test]
    fn a_house_numbers_strokes_face_out_and_stay_in_the_field() {
        let d = Digits { centre: [0.0, -0.006, 0.0166], width: 0.208, height: 0.072, cells: 4, numbers: [8500, 9999] };
        for n in [8500, 9999, 8647, 9123] {
            let (v, i) = number_strokes(&d, n);
            assert!(!i.is_empty() && i.chunks_exact(3).all(|t| area(&v, t) > 0.0));
            assert!(v.iter().all(|p| p.pos[0].abs() <= 0.104 && (p.pos[1] + 0.006).abs() <= 0.036 && p.pos[2] > 0.0166));
        }
        assert!(number_strokes(&d, 8500).0 != number_strokes(&d, 8005).0);
    }

    #[test]
    fn a_paint_is_read_as_linear_colour() {
        assert_eq!(linear("#ffffff"), Some([1.0; 3]));
        assert_eq!(linear(""), None);
    }
}
