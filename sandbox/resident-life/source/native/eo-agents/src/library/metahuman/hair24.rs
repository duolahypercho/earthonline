// SPDX-License-Identifier: Apache-2.0
//! Attach a cut after the source pack, bind, scalp and morphs are verified.
//! The ordered facial surface and all measured root barycentrics stay fixed.
mod cut;
use super::{CookedTier, Library, Mesh, fit, smaller};
use crate::vehicles::pack_normal;
use crate::{AgentVertex, HERO_GROOM_FLYAWAY, HERO_GROOM_LOCK, HeroStrandGroom, HeroVertexExtra};
use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Style {
    Lob,
    Ponytail,
    Waves,
}

impl Style {
    pub(super) fn source(self) -> (usize, &'static str) {
        match self {
            Self::Lob => (1, "lob"),
            Self::Ponytail => (3, "ponytail"),
            Self::Waves => (5, "waves"),
        }
    }
}

#[derive(Clone, Copy)]
struct Scalp {
    center: Vec3,
    radii: Vec3,
    atlas_min: Vec2,
    atlas_max: Vec2,
    root: AgentVertex,
}

impl Scalp {
    fn bind(vertices: &[AgentVertex], extra: &[HeroVertexExtra]) -> Option<Self> {
        let mut low = Vec3::splat(f32::MAX);
        let mut high = -low;
        let mut min = Vec2::ONE;
        let mut max = Vec2::ZERO;
        let mut root = None;
        for (&v, e) in vertices.iter().zip(extra) {
            if !matches!(e.attrs, [0xfd, _, _, 6 | 0x16]) {
                continue;
            }
            let p = Vec3::from(v.pos);
            let uv = Vec2::from(v.uv.map(|c| c as f32 / 65535.));
            low = low.min(p);
            high = high.max(p);
            min = min.min(uv);
            max = max.max(uv);
            root = Some(v);
        }
        let radii = (high - low) * 0.5;
        if radii.min_element() < 0.05
            || radii.max_element() > 0.2
            || (max - min).min_element() < 0.005
        {
            return None;
        }
        Some(Self {
            center: (low + high) * 0.5,
            radii,
            atlas_min: min,
            atlas_max: max,
            root: root?,
        })
    }

    // Pin each leading row to its own face. A single ellipsoid misses the
    // temples by several millimetres even when the forehead depth matches.
    fn fit_edge(self, mesh: &Mesh, cut: &mut cut::Cut) {
        let skin = &mesh.tier.vertices;
        // A direction projected onto the front plane lies inside the
        // triangle's X/Z interval. Bin the planes once so the short
        // fibres can sample every row without scanning the entire face.
        const COLUMNS: usize = 32;
        let column = |p: Vec3| {
            let x = p.x / (p.x.abs() + p.z);
            (((0.5 + 0.5 * x) * COLUMNS as f32) as usize).min(COLUMNS - 1)
        };
        let mut surface: [Vec<_>; COLUMNS] = std::array::from_fn(|_| Vec::new());
        for tri in mesh.tier.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| skin[tri[i] as usize]);
            if [a, b, c]
                .iter()
                .any(|v| crate::vertex_role(v.tag) != crate::M_ROLE_FACE_SKIN)
            {
                continue;
            }
            let [a, b, c] = [a, b, c].map(|v| (Vec3::from(v.pos) - self.center) / self.radii);
            if a.z.min(b.z).min(c.z) < 0.15 || a.y.max(b.y).max(c.y) < -0.4 {
                continue;
            }
            // A ray from the origin lies inside the triangle when all
            // three directed edge planes have the same sign.
            let sides = [a.cross(b), b.cross(c), c.cross(a)];
            let [i, j, k] = [a, b, c].map(column);
            for bin in &mut surface[i.min(j).min(k)..=i.max(j).max(k)] {
                bin.push((sides, a.dot(sides[1])));
            }
        }
        let offset = |p: Vec3, limit: f32| {
            if p.z <= 0.0 {
                return Vec3::ZERO;
            }
            let mut hit = 0_f32;
            for &(sides, volume) in &surface[column(p)] {
                let [a, b, c] = sides.map(|plane| plane.dot(p));
                if a * b >= 0. && a * c >= 0. && b * c >= 0. && a + b + c != 0. {
                    hit = hit.max(volume / (a + b + c));
                }
            }
            if (0.80..limit).contains(&hit) {
                p * (hit - 1.) + p.normalize_or(Vec3::Z) * 0.006
            } else {
                Vec3::ZERO
            }
        };
        let end = cut.vertices.len();
        let crown_fit = cut.crown_fit;
        let tied = cut.tied;
        let fit_edge_rows = tied || cut.fit_edge_rows;
        let mut pin = |start: usize, across: usize, along: usize, fringe: bool| {
            let width = across + 1;
            let rows = &mut cut.vertices[start..start + width * (along + 1)];
            let mut moved = false;
            if fringe && fit_edge_rows {
                // A shared radial displacement preserves the cross-section of
                // each narrow shaft as it follows the curve of the forehead.
                for pair in rows.chunks_exact_mut(2) {
                    let ray = (pair[0].p + pair[1].p).normalize_or(Vec3::Z);
                    // The ray is unit length, so the forehead can exceed
                    // the relative limit used for the pre-scaled guides.
                    let shift = offset(ray, 1.32) - ray * 0.006;
                    pair[0].p += shift;
                    pair[1].p += shift;
                }
                moved = true;
            } else {
                for i in 0..width {
                    let p = rows[i].p;
                    let crown = crown_fit && !fringe && p.y >= 0.69 && p.z > 0.19;
                    if !crown && (p.z < 0.28 || !(-0.35..0.69).contains(&p.y)) {
                        continue;
                    }
                    let shift = offset(p, if tied { 1.32 } else { 1.13 });
                    moved |= shift != Vec3::ZERO;
                    for j in 0..=along {
                        let row = &mut rows[j * width + i];
                        let weight = if crown {
                            // Continue the fitted leading line over the crown.
                            // Fade out before the comb turns towards the ears.
                            let h = (1. - 3.2 * row.root_to_tip).max(0.);
                            let front = ((p.z - 0.19) / 0.12).clamp(0., 1.);
                            h * h * (3. - 2. * h) * front
                        } else if fringe {
                            1.
                        } else {
                            (1. - 5. * row.root_to_tip).max(0.)
                        };
                        row.p += shift * weight;
                    }
                }
            }
            if !moved {
                return;
            }
            let last = if fringe {
                along
            } else if crown_fit {
                (along / 3 + 1).min(along)
            } else {
                (along / 5 + 1).min(along)
            };
            for j in 0..=last {
                for i in 0..width {
                    let k = j * width + i;
                    let tangent = rows[j.saturating_add(1).min(along) * width + i].p
                        - rows[j.saturating_sub(1) * width + i].p;
                    let side = rows[j * width + (i + 1).min(across)].p
                        - rows[j * width + i.saturating_sub(1)].p;
                    let v = &mut rows[k];
                    v.along = tangent.normalize_or(v.along);
                    v.normal = v.along.cross(side).normalize_or(v.normal);
                }
            }
        };
        for &(start, [across, along]) in &cut.sheets {
            pin(start as usize, across, along, false);
        }
        if let Some((start, steps)) = cut.edge {
            for i in (start..end).step_by(2 * (steps + 1)) {
                pin(i, 1, steps, true);
            }
        }
    }

    fn vertex(self, s: cut::Sample) -> (AgentVertex, HeroVertexExtra) {
        let normal = (s.normal / self.radii).normalize_or(Vec3::Y);
        let along = (s.along * self.radii).normalize_or(Vec3::X);
        let side = normal.cross(along).normalize_or(Vec3::Z);
        let axis = if s.wisp { side } else { along };
        let mut tangent = pack_normal(axis);
        tangent[3] = if s.wisp { -127 } else { 127 };
        let pack = |uv: Vec2| uv.to_array().map(|q| (q * 65535.).round() as u16);
        let layer =
            self.atlas_min + (self.atlas_max - self.atlas_min) * (s.uv * 0.94 + Vec2::splat(0.03));
        let v = AgentVertex {
            pos: (self.center + s.p * self.radii).to_array(),
            normal: pack_normal(normal),
            uv: pack(layer),
            ..self.root
        };
        let ex = HeroVertexExtra {
            tangent,
            attrs: [
                if s.wisp {
                    HERO_GROOM_FLYAWAY
                } else {
                    HERO_GROOM_LOCK
                },
                (s.free * 255.).round() as u8,
                s.seed,
                0x86,
            ],
            hd_uv: pack(s.uv),
            morph_vertex: u32::MAX,
        };
        (v, ex)
    }
}

// Keep the measured scalp's root triangles and radii. Reuse the face-triangle frames
// consumed by the GPU skin pass and by the density bake. The long section
// beyond each root is supplied by the combed sheets at every distance.
fn comb(mesh: &Mesh, groom: &mut HeroStrandGroom, scalp: Scalp, style: Style) -> Vec<cut::Lead> {
    let mut leads = Vec::new();
    let knots = groom.verts_per_strand as usize;
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = -lo;
    for (index, (strand, control)) in groom
        .strands
        .iter()
        .zip(groom.control_verts.chunks_exact_mut(knots))
        .enumerate()
    {
        let base = strand.tri_idx as usize * 3;
        let [a, b, c] = [0, 1, 2]
            .map(|i| Vec3::from(mesh.tier.vertices[mesh.tier.indices[base + i] as usize].pos));
        let root = a * strand.bary_u + b * strand.bary_v + c * (1. - strand.bary_u - strand.bary_v);
        let x = (b - a).normalize_or(Vec3::X);
        let n = x.cross(c - a).normalize_or(Vec3::Y);
        let y = n.cross(x);
        let local = (root - scalp.center) / scalp.radii;
        // Sample the source chord and bend before the long guide replaces
        // control positions. Root triangles, radii and order are untouched.
        if index < 4608 && knots == 16 && matches!(style, Style::Lob | Style::Ponytail)
            && local.y >= 0.20 && local.z >= 0.15
        {
            let sample = |j: usize| {
                let p = Vec3::from_slice(&control[j]);
                (x * p.x + y * p.y + n * p.z) / scalp.radii
            };
            let departure = sample(8);
            let bend = departure - sample(15) * 0.53;
            leads.push(cut::Lead {
                root: local,
                departure,
                bend,
            });
        }
        // The file is sorted by draw priority. Mix the strand id so the
        // first few thousand fibres also span the full range of departures.
        let bits = strand.clump_seed_mel.wrapping_mul(0x7feb_352d);
        let turn = (bits >> 16) as f32 / 65536. - 0.5;
        let phase = (bits & 65535) as f32 / 65536.;
        // Only a sparse subset of the portrait prefix needs the longer
        // trajectory. The source's draw order and all roots stay intact.
        if index < 4608 && matches!(style, Style::Waves | Style::Lob)
            && local.y > 0.40 && local.z > 0.03 && local.x.abs() < 0.65 && phase > 0.28
        {
            let first = if style == Style::Lob { 1 } else { 2 };
            for (j, knot) in control.iter_mut().enumerate().skip(first) {
                let t = j as f32 / (knots - 1) as f32;
                let p = if style == Style::Lob {
                    cut::strand_guide(local, phase, turn, t)
                } else {
                    cut::wave_guide(local, false, phase, turn, t)
                };
                let offset = (p - local) * scalp.radii;
                *knot = [x.dot(offset), y.dot(offset), n.dot(offset), knot[3]];
                let next = root + offset;
                lo = lo.min(next);
                hi = hi.max(next);
            }
            // Interpolate the first departure from the measured root for waves.
            if first == 2 {
                for axis in 0..3 {
                    control[1][axis] = 0.5 * control[2][axis];
                }
            }
            continue;
        }
        let part = local.x + 0.13 + 0.13 * local.z;
        let edge = local.z > 0.50 && (0.03..0.64).contains(&local.y);
        let baby = edge && phase < 0.28;
        let loose = phase > 0.94;
        let aim = if baby {
            // A few fine hairs at the forehead sweep down and out from
            // the hairline. Leave the remaining fibres combed into the cut.
            Vec3::new(local.x * 0.7 + turn, -1., 0.)
        } else if style == Style::Ponytail {
            Vec3::new(-0.045, 0.782, -0.668) - local
        } else {
            // Sweep across the part first, then down towards the ear.
            let drop = (1. - local.y).clamp(0., 1.);
            Vec3::new(part.signum(), -0.15 - drop, -0.28)
        };
        let forward = (aim - n * aim.dot(n)).normalize_or(y);
        let across = n.cross(forward);
        let tip = Vec3::from_slice(&control[knots - 1]);
        let length = if baby {
            0.006 + 0.012 * phase / 0.28
        } else if loose {
            0.028 + 0.016 * turn
        } else {
            tip.length().clamp(0.006, 0.028)
        };
        let rise = if baby {
            0.11
        } else if loose {
            0.65
        } else {
            0.29
        };
        let spread = if baby || loose { 0.56 } else { 0.24 };
        let side = Vec3::new(x.dot(across), y.dot(across), 0.);
        for (j, knot) in control.iter_mut().enumerate() {
            // Retain the local bend around the source chord. A monotone
            // distance avoids bunching consecutive knots at the length cap.
            let t = j as f32 / (knots - 1) as f32;
            let bend = (Vec3::from_slice(knot) - tip * t).clamp_length_max(0.005);
            let along = length * t;
            let sweep = along * turn * (spread + 0.45 * (1. - t)) + 0.16 * bend.dot(side);
            // A raised wisp bends back into the mass instead of ending in a
            // straight spike. Keep every knot outside the tangent plane.
            let arc = if loose { 0.28 * t * t } else { 0. };
            let lift =
                along * (rise + 0.22 * turn - arc - along / (2. * scalp.radii.x)) + 0.08 * bend.z;
            let lift = lift.max(0.036 * along);
            let p = forward * along + across * sweep + n * lift;
            *knot = [x.dot(p), y.dot(p), n.dot(p), knot[3]];
            let next = root + p;
            lo = lo.min(next);
            hi = hi.max(next);
        }
    }
    groom.aabb_min = lo.to_array();
    groom.aabb_max = hi.to_array();
    leads
}

// The same fitted upper sheets serve as the guide bank. Only the visible
// source prefix is transported. Unassigned hairs keep the original comb.
fn primary(mesh: &Mesh, groom: &mut HeroStrandGroom, scalp: Scalp, cut: &cut::Cut) {
    let routes = cut::Routes::new(cut);
    let mut lo = Vec3::from(groom.aabb_min);
    let mut hi = Vec3::from(groom.aabb_max);
    for (strand, controls) in groom
        .strands
        .iter()
        .zip(groom.control_verts.chunks_exact_mut(16))
        .take(4608)
    {
        let base = strand.tri_idx as usize * 3;
        let [a, b, c] = [0, 1, 2]
            .map(|i| Vec3::from(mesh.tier.vertices[mesh.tier.indices[base + i] as usize].pos));
        let root = a * strand.bary_u + b * strand.bary_v + c * (1. - strand.bary_u - strand.bary_v);
        let local = (root - scalp.center) / scalp.radii;
        let bits = strand.clump_seed_mel.wrapping_mul(0x7feb_352d);
        let turn = (bits >> 16) as f32 / 65536. - 0.5;
        let seed = (bits & 65535) as f32 / 65536.;
        let Some(points) = routes.trace(local, seed, turn, scalp.radii) else {
            continue;
        };
        let x = (b - a).normalize_or(Vec3::X);
        let n = x.cross(c - a).normalize_or(Vec3::Y);
        let y = n.cross(x);
        for (knot, p) in controls.iter_mut().zip(points).skip(1) {
            let offset = (p - local) * scalp.radii;
            *knot = [x.dot(offset), y.dot(offset), n.dot(offset), knot[3]];
            lo = lo.min(root + offset);
            hi = hi.max(root + offset);
        }
    }
    groom.aabb_min = lo.to_array();
    groom.aabb_max = hi.to_array();
}

// Project the fitted underlay onto the actual face and cut along the
// original chart rays. Bin by X/Y, which is monotone along every upper
// hemisphere edge. The chart is already baked when this is called.
fn seat_shell(mesh: &mut Mesh, cut: &cut::Cut, center: Vec3, radii: Vec3) {
    const COLUMNS: usize = 32;
    let column = |p: Vec3| (((p.x / p.y + 2.) * 8.) as usize).min(COLUMNS - 1);
    let mut skin: [Vec<_>; COLUMNS] = std::array::from_fn(|_| Vec::new());
    let mut locks: [Vec<_>; COLUMNS] = std::array::from_fn(|_| Vec::new());
    let add = |surface: &mut [Vec<([Vec3; 3], f32)>; COLUMNS], [a, b, c]: [Vec3; 3]| {
        if a.y.min(b.y).min(c.y) <= 0.1 || a.z.max(b.z).max(c.z) <= 0. {
            return;
        }
        let [i, j, k] = [a, b, c].map(column);
        let sides = [a.cross(b), b.cross(c), c.cross(a)];
        let volume = a.dot(sides[1]);
        for bin in &mut surface[i.min(j).min(k)..=i.max(j).max(k)] {
            bin.push((sides, volume));
        }
    };
    let local = |v: &AgentVertex| (Vec3::from(v.pos) - center) / radii;
    for tri in mesh.tier.indices.chunks_exact(3) {
        let vertices = [0, 1, 2].map(|i| &mesh.tier.vertices[tri[i] as usize]);
        if vertices
            .iter()
            .all(|v| crate::vertex_role(v.tag) == crate::M_ROLE_FACE_SKIN)
        {
            add(&mut skin, vertices.map(local));
        }
    }
    for tri in &cut.triangles {
        let vertices = tri.map(|i| &cut.vertices[i as usize]);
        if !vertices[0].wisp {
            add(&mut locks, vertices.map(|v| v.p));
        }
    }
    let hit = |surface: &[Vec<([Vec3; 3], f32)>; COLUMNS], p: Vec3| {
        let mut depth = 0_f32;
        for &(sides, volume) in &surface[column(p)] {
            let [a, b, c] = sides.map(|plane| plane.dot(p));
            let sum = a + b + c;
            if a * b >= 0. && a * c >= 0. && b * c >= 0. && sum != 0. {
                depth = depth.max(volume / sum);
            }
        }
        depth
    };
    let mut skin_gap = vec![0.; mesh.extra.len()];
    let mut travel = vec![0.; mesh.extra.len()];
    for (i, e) in mesh.extra.iter().enumerate() {
        if !matches!(e.attrs, [0xfd, _, _, 0x16]) {
            continue;
        }
        let p = local(&mesh.tier.vertices[i]);
        if p.y <= 0.35 || p.z <= 0. {
            continue;
        }
        let face = hit(&skin, p);
        if face == 0. {
            continue;
        }
        let length = (p * radii).length();
        skin_gap[i] = (1. - face) * length;
        // Keep the original chart extrema and the exposed hairline.
        if p.y <= 0.48 || p.z <= 0.01 || p.abs().max_element() >= 0.9999 {
            continue;
        }
        let cover = hit(&locks, p);
        if cover != 0. {
            let inset = (1. - cover) * length + 0.0012;
            travel[i] = inset.min(skin_gap[i] - 0.00085).clamp(0., 0.007);
        }
    }
    // Keep the full one-ring still where a neighbouring corner is already
    // close to the face. A vertex-only clamp could bury the middle of a face.
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|i| tri[i] as usize);
        if ids.iter().any(|&i| skin_gap[i] <= 0.00065) {
            for i in ids {
                travel[i] = 0.;
            }
        }
    }
    // Reject a folded shell before committing any positions. Preserve
    // the original winding and area on every touching triangle.
    let seated = |p: Vec3, d: f32| p - (p - center).normalize_or_zero() * d;
    for tri in mesh.tier.indices.chunks_exact(3) {
        let ids = [0, 1, 2].map(|i| tri[i] as usize);
        if ids.iter().all(|&i| travel[i] == 0.) {
            continue;
        }
        let [a, b, c] = ids.map(|i| Vec3::from(mesh.tier.vertices[i].pos));
        let [x, y, z] = ids.map(|i| seated(Vec3::from(mesh.tier.vertices[i].pos), travel[i]));
        let before = (b - a).cross(c - a);
        let after = (y - x).cross(z - x);
        if before.dot(after) <= 0.5 * before.length_squared() {
            return;
        }
    }
    for (v, d) in mesh.tier.vertices.iter_mut().zip(travel) {
        if d > 0. {
            v.pos = seated(Vec3::from(v.pos), d).to_array();
        }
    }
}

pub(super) struct Bound {
    base: u32,
    vertices: Vec<AgentVertex>,
    extra: Vec<HeroVertexExtra>,
    cut: cut::Cut,
}

impl Bound {
    fn grid([across, along]: [usize; 2], level: usize) -> [usize; 2] {
        let [width, length] = [[2, 8], [1, 6], [1, 4], [1, 2]][level];
        [across.min(width), along.min(length)]
    }

    // At the last tier a 1?2 strip costs four triangles. Keep the
    // overlapping guides evenly spaced across each cut and leave at
    // least half the 900 triangles for the head and body.
    fn sheets(&self, level: usize) -> impl Iterator<Item = (u32, [usize; 2])> + '_ {
        let count = self.cut.sheets.len();
        let keep = if level == 3 {
            count.min(900 / 2 / 4)
        } else {
            count
        };
        (0..keep).map(move |i| self.cut.sheets[(i * count + count / 2) / keep])
    }

    fn grids(&self, level: usize) -> impl Iterator<Item = (u32, [usize; 2], [usize; 2])> + '_ {
        let plan = if level == 0 {
            self.cut.portrait.as_slice()
        } else {
            &[]
        };
        plan.iter().copied().chain(
            self.sheets(level)
                .take(if plan.is_empty() { usize::MAX } else { 0 })
                .map(move |(start, grid)| (start, grid, Self::grid(grid, level))),
        )
    }

    /// Reserve space inside the same triangle target as a source head.
    /// Preserve at least half the budget for anatomy even at the last tier.
    fn body_budget(&self, level: usize, target: usize) -> usize {
        let locks = self
            .grids(level)
            .map(|(_, _, [w, h])| 2 * w * h)
            .sum::<usize>();
        target - locks.min(target / 2)
    }

    pub(super) fn full(&self, mesh: &mut Mesh) {
        let tier = &mut mesh.tier;
        mesh.extra.extend_from_slice(&self.extra);
        mesh.morphs.vertex_header.resize(mesh.extra.len(), u32::MAX);
        debug_assert_eq!(self.base as usize, tier.vertices.len());
        tier.vertices.extend_from_slice(&self.vertices);
        for tri in &self.cut.triangles {
            tier.indices.extend(tri.map(|i| self.base + i));
        }
    }

    /// Open sheets can collapse to nothing under a general surface
    /// simplifier. Keep their two edges and sample along their original flow.
    /// Each emitted point has an exact LOD0 source for ray and pose gathers.
    fn reduced(
        &self,
        tier: &mut super::CookedTier,
        level: usize,
        mut sources: Option<&mut Vec<u32>>,
    ) {
        // Level zero is the reduced live portrait. Its neighbours are the
        // ordinary 1..3 person tiers with no individual stray hairs.
        for (offset, [across, along], [w, h]) in self.grids(level) {
            let first = tier.vertices.len() as u32;
            for row in 0..=h {
                let y = (row * along + h / 2) / h;
                for col in 0..=w {
                    let x = (col * across + w / 2) / w;
                    let i = offset + (y * (across + 1) + x) as u32;
                    tier.vertices.push(self.vertices[i as usize]);
                    if let Some(out) = sources.as_deref_mut() {
                        out.push(self.base + i);
                    }
                    if col > 0 && row > 0 {
                        let a = first + ((row - 1) * (w + 1) + col - 1) as u32;
                        let b = a + w as u32 + 1;
                        tier.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
                    }
                }
            }
        }
    }
}

fn attach(mesh: &mut Mesh, scalp: Scalp, mut cut: cut::Cut, groom: &mut HeroStrandGroom) -> Bound {
    scalp.fit_edge(mesh, &mut cut);
    // The tied cut retains its combed roots without loose primary routes.
    if !cut.tied {
        primary(mesh, groom, scalp, &cut);
    }
    seat_shell(mesh, &cut, scalp.center, scalp.radii);
    let base = mesh.tier.vertices.len() as u32;
    let mut low = Vec3::from(mesh.tier.min);
    let mut high = Vec3::from(mesh.tier.max);
    let mut vertices = Vec::with_capacity(cut.vertices.len());
    let mut extra = Vec::with_capacity(cut.vertices.len());
    for &s in &cut.vertices {
        let (v, ex) = scalp.vertex(s);
        low = low.min(Vec3::from(v.pos));
        high = high.max(Vec3::from(v.pos));
        vertices.push(v);
        extra.push(ex);
    }
    mesh.tier.min = low.to_array();
    mesh.tier.max = high.to_array();
    Bound {
        base,
        vertices,
        extra,
        cut,
    }
}

/// Explicitly request the handoff's lob for the first actor. The ordinary
/// fitted actor and measured walk keep their verified source scalp.
impl Library {
    pub fn with_lob_actor(self, root: &Path, profile: &Path, slot: usize) -> Result<Self> {
        ensure!(slot == 1, "the 24b lob belongs to slot one");
        self.with_fitted_actor_style(root, profile, slot, false, true)
    }
}

// The released rig has an opaque underlay and an independent ribbon mesh.
// Remove only the latter. A mixed triangle, a live morph on a removed row,
// or any change to the verified attachment prefix invalidates the style.
fn remove_ribbons(mesh: &mut Mesh, attachment: usize, knees: &fit::KneeBinding) -> Result<()> {
    let n = mesh.tier.vertices.len();
    ensure!(
        n == mesh.extra.len() && n == mesh.morphs.vertex_header.len(),
        "incomplete fitted hair binding"
    );
    let mut map = Vec::with_capacity(n);
    let mut next = 0u32;
    for (i, e) in mesh.extra.iter().enumerate() {
        if matches!(e.attrs, [HERO_GROOM_FLYAWAY, _, _, 0x86]) {
            ensure!(
                e.morph_vertex == u32::MAX
                    && mesh.morphs.vertex_header[i] == u32::MAX
                    && crate::vertex_role(mesh.tier.vertices[i].tag) == crate::M_ROLE_HAIR,
                "animated or mixed source flyaway"
            );
            map.push(u32::MAX);
        } else {
            map.push(next);
            next += 1;
        }
    }
    ensure!(
        (next as usize) < n && map.get(knees.offset) == Some(&(knees.offset as u32)),
        "source hair missing or overlaps the knee payload"
    );
    for (face, tri) in mesh.tier.indices.chunks_exact(3).enumerate() {
        let removed = tri.iter().filter(|&&i| map[i as usize] == u32::MAX).count();
        ensure!(
            (removed == 0 || removed == 3)
                && (face >= attachment || tri.iter().all(|&i| map[i as usize] == i)),
            "mixed source ribbon or changed scalp root"
        );
    }
    mesh.tier.indices.retain_mut(|i| {
        *i = map[*i as usize];
        *i != u32::MAX
    });
    for (i, &dst) in map.iter().enumerate() {
        if dst != u32::MAX {
            let j = dst as usize;
            mesh.tier.vertices[j] = mesh.tier.vertices[i];
            mesh.extra[j] = mesh.extra[i];
            mesh.morphs.vertex_header[j] = mesh.morphs.vertex_header[i];
        }
    }
    mesh.tier.vertices.truncate(next as usize);
    mesh.extra.truncate(next as usize);
    mesh.morphs.vertex_header.truncate(next as usize);
    Ok(())
}

pub(super) fn bind(
    mesh: &mut Mesh,
    groom: &mut HeroStrandGroom,
    knees: &mut Option<fit::KneeBinding>,
    index: usize,
    style: Style,
) -> Result<Bound> {
    let knees = knees
        .as_ref()
        .context("the cut requires the calibrated 24b fit")?;
    ensure!(
        groom.verts_per_strand == 16
            && groom.strands.len() == groom.strand_count as usize
            && groom.control_verts.len() == 16 * groom.strands.len()
            && groom.attach_tri_count as usize * 3 <= mesh.tier.indices.len()
            && groom
                .strands
                .iter()
                .all(|s| s.tri_idx < groom.attach_tri_count),
        "incompatible fitted scalp"
    );
    let scalp =
        Scalp::bind(&mesh.tier.vertices, &mesh.extra).context("no compatible scalp for the cut")?;
    remove_ribbons(mesh, groom.attach_tri_count as usize, knees)?;
    let leads = comb(mesh, groom, scalp, style);
    let mut cut = cut::styled(style, index);
    cut::follow_roots(&mut cut, &leads);
    let bound = attach(mesh, scalp, cut, groom);
    super::scalp::check_attachment(mesh, groom)?;
    ensure!(
        !bound.vertices.is_empty()
            && !bound.cut.triangles.is_empty()
            && bound.cut.triangles.iter().flatten().all(|&i| (i as usize) < bound.vertices.len())
            && bound.grids(0).chain(bound.grids(1)).all(|(start, [w, h], [rw, rh])| {
                rw > 0 && rh > 0 && rw <= w && rh <= h
                    && start as usize + (w + 1) * (h + 1) <= bound.vertices.len()
            })
            && bound.vertices.iter().all(|v| Vec3::from(v.pos).is_finite())
            && groom.control_verts.iter().flatten().all(|x| x.is_finite()),
        "invalid fitted cut"
    );
    Ok(bound)
}

impl Bound {
    /// Reduce anatomy alone with the native fitted constraints. Each tier
    /// then samples the same strips from LOD0, preserving the source map.
    pub(super) fn reduce(
        &self,
        lod: &CookedTier,
        budget: usize,
        tolerance: f32,
        extra: &[HeroVertexExtra],
        fitted: Option<(&fit::Fit, usize)>,
        mut sources: Option<&mut Vec<u32>>,
    ) -> Result<CookedTier> {
        let (_, level) = fitted.context("cut requires fitted reductions")?;
        ensure!((1..=3).contains(&level), "invalid cut reduction level");
        let hair = if level == 1 {
            self.vertices.len()
        } else {
            self.grids(level - 1)
                .map(|(_, _, [w, h])| (w + 1) * (h + 1))
                .sum()
        };
        let count = lod
            .vertices
            .len()
            .checked_sub(hair)
            .context("incomplete cut tier")?;
        let split = lod
            .indices
            .chunks_exact(3)
            .position(|tri| tri.iter().any(|&i| i as usize >= count))
            .context("missing cut geometry")?
            * 3;
        ensure!(
            lod.indices[split..].iter().all(|&i| i as usize >= count)
                && (level != 1 || count == self.base as usize && extra.len() == lod.vertices.len()),
            "mixed fitted and cut geometry"
        );
        let body = CookedTier {
            vertices: lod.vertices[..count].to_vec(),
            indices: lod.indices[..split].to_vec(),
            min: lod.min,
            max: lod.max,
        };
        let extra = if level == 1 { &extra[..count] } else { &[] };
        let mut out = smaller(
            &body,
            self.body_budget(level, budget),
            tolerance,
            extra,
            fitted,
            sources.as_deref_mut(),
        )?;
        self.reduced(&mut out, level, sources);
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
