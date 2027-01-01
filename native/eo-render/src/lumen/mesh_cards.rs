// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// MeshUtilities/Private/MeshCardRepresentationUtilities.cpp:127–249,
// 351–599,600–686,690–747,809–960,965–1014. MeshCardRepresentation.cpp:55–66.
// Earth rasterizes the same 32 parallel samples per column analytically on
// CPU instead of querying Embree. Four diagonal visibility queries reuse
// those sample masks. Capture still verifies the instance and primitive.
use glam::{IVec3, Vec3};

pub(super) const MAX_CARDS: usize = 24;
const MAX_VOXELS: usize = 64;
const SAMPLES: u32 = 32;
const MAX_SURFELS: usize = 10_000;

#[derive(Debug, Clone, Copy)]
pub(super) struct Card {
    pub center: Vec3,
    pub extent: Vec3,
    pub face: u32,
    pub score: f32,
    pub near: u32,
}
#[derive(Clone, Copy, Default)]
struct Cell {
    occupied: u32,
    facing: [u32; 2],
}
struct Surfel {
    coord: IVec3,
    near: i32,
    coverage: f32,
    visible: f32,
}
struct Cluster {
    min: IVec3,
    max: IVec3,
    near: i32,
    weight: f32,
    visible: f32,
}
impl Cluster {
    fn from(surfels: &[Surfel], near: i32) -> Self {
        let mut c = Self {
            min: IVec3::splat(i32::MAX),
            max: IVec3::splat(i32::MIN),
            near,
            weight: 0.,
            visible: 0.,
        };
        for s in surfels
            .iter()
            .filter(|s| s.near <= near && near <= s.coord.z)
        {
            c.min = c.min.min(s.coord);
            c.max = c.max.max(s.coord);
            c.weight += s.coverage;
            c.visible += s.visible;
        }
        c
    }
    fn valid(&self, min_outer: f32) -> bool {
        let limit = if self.near == 0 { min_outer } else { 15. };
        if self.weight < limit {
            return false;
        }
        let span = self.max - self.min + IVec3::ONE;
        self.weight / (span.x * span.y) as f32 > 0.2 / 3.
    }
}

// Project each independent triangle onto the plane normal to axis w. Each
// mask bit corresponds to one fixed parallel ray through its column.
fn raster(cells: &mut [Cell], dim: IVec3, p: [Vec3; 3], facing: f32, work: &mut u64) -> Option<()> {
    let [a, b, c] = p;
    let e = b - a;
    let f = c - a;
    let det = e.x * f.y - e.y * f.x;
    if det.abs() < 1e-12 {
        return Some(());
    }
    let lo = a.min(b).min(c).floor().as_ivec3().max(IVec3::ZERO);
    let hi = a.max(b).max(c).floor().as_ivec3().min(dim - IVec3::ONE);
    if hi.x < lo.x || hi.y < lo.y {
        return Some(());
    }
    let count = (hi.x - lo.x + 1) * (hi.y - lo.y + 1);
    *work = work.checked_sub(count as u64)?;
    for v in lo.y..=hi.y {
        for u in lo.x..=hi.x {
            let at = ((u + v * dim.x) * dim.z) as usize;
            for i in 0..SAMPLES {
                let x = u as f32 + (i as f32 + 0.5) / SAMPLES as f32 - a.x;
                let y = v as f32 + (i.reverse_bits() >> 27) as f32 / SAMPLES as f32 - a.y;
                let l = (x * f.y - y * f.x) / det;
                let m = (y * e.x - x * e.y) / det;
                if l < 0. || m < 0. || l + m > 1. {
                    continue;
                }
                let z = (a.z + l * e.z + m * f.z).floor() as i32;
                let h = &mut cells[at + z.clamp(0, dim.z - 1) as usize];
                h.occupied |= 1u32 << i;
                if facing.abs() >= 0.25 {
                    h.facing[usize::from(facing > 0.)] |= 1u32 << i;
                }
            }
        }
    }
    Some(())
}

/// One straight view and four at 45 degrees, weighted by projected
/// area. Every step tests all 32 sample positions with one mask lookup.
/// Preserve geometric coverage for admission, visibility for ranking.
fn visibility(cells: &[Cell], dim: IVec3, side: usize, origin: IVec3, bits: u32) -> f32 {
    let front = bits.count_ones() as f32;
    if origin.z == 0 {
        return front / SAMPLES as f32;
    }
    let mut open = 0;
    for turn in [IVec3::X, -IVec3::X, IVec3::Y, -IVec3::Y] {
        let mut mask = bits;
        let mut p = origin;
        for _ in 0..origin.z {
            p += turn - IVec3::Z;
            if p.x < 0 || p.y < 0 || p.x >= dim.x || p.y >= dim.y {
                break;
            }
            let z = if side == 0 { p.z } else { dim.z - 1 - p.z };
            mask &= !cells[((p.x + p.y * dim.x) * dim.z + z) as usize].occupied;
            if mask == 0 {
                break;
            }
        }
        open += mask.count_ones();
    }
    let cosine = std::f32::consts::FRAC_1_SQRT_2;
    (front + cosine * open as f32) / ((1. + 4. * cosine) * SAMPLES as f32)
}

fn samples(cells: &[Cell], dim: IVec3, side: usize, limit: usize) -> Vec<Surfel> {
    let mut out = Vec::new();
    for (i, column) in cells.chunks_exact(dim.z as usize).enumerate() {
        let mut previous = [-2i32; SAMPLES as usize];
        for z in 0..dim.z {
            let cell = column[if side == 0 { z } else { dim.z - 1 - z } as usize];
            if cell.occupied == 0 {
                continue;
            }
            let mut bins = [0u32; MAX_VOXELS];
            let mut mask = cell.occupied;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let last = previous[bit];
                if z > last + 1 && cell.facing[side] & (1 << bit) != 0 {
                    bins[(last + 1).max(0) as usize] |= 1u32 << bit;
                }
                previous[bit] = z;
            }
            for (near, &n) in bins[..=z as usize]
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, n)| **n > 0)
            {
                let coord = IVec3::new(i as i32 % dim.x, i as i32 / dim.x, z);
                out.push(Surfel {
                    coord,
                    near: near as i32,
                    coverage: n.count_ones() as f32 / SAMPLES as f32,
                    visible: visibility(cells, dim, side, coord, n),
                });
                if out.len() > limit {
                    return out;
                }
            }
        }
    }
    out
}

struct Axis {
    lo: Vec3,
    hi: Vec3,
    origin: Vec3,
    dim: IVec3,
    cell: f32,
    xyz: [usize; 3],
}
impl Axis {
    fn project(&self, p: Vec3) -> Vec3 {
        let [i, j, k] = self.xyz;
        (Vec3::new(p[i], p[j], p[k]) - self.origin) / self.cell
    }
    fn card(&self, c: &Cluster, side: usize) -> Card {
        let mut lo = (c.min.as_vec3() - Vec3::new(0., 0., 0.5)) * self.cell;
        let mut hi = (c.max.as_vec3() + Vec3::new(1., 1., 1.5)) * self.cell;
        if side == 1 {
            let end = self.dim.z as f32 * self.cell;
            (lo.z, hi.z) = (end - hi.z, end - lo.z);
        }
        lo = (lo + self.origin).max(self.lo - 0.1 * Vec3::Z);
        hi = (hi + self.origin).min(self.hi + 0.1 * Vec3::Z);
        let mut center = Vec3::ZERO;
        let mut extent = Vec3::ZERO;
        for (a, &b) in self.xyz.iter().enumerate() {
            center[b] = (lo[a] + hi[a]) * 0.5;
            extent[b] = ((hi[a] - lo[a]) * 0.5).max(0.01);
        }
        Card {
            center,
            extent,
            face: (self.xyz[2] * 2 + side) as u32,
            score: c.visible,
            near: c.near as u32,
        }
    }

    fn cluster(&self, mut s: Vec<Surfel>, side: usize, cards: &mut Vec<Card>) {
        let d = self.dim;
        let average_area = (d.x * d.y + d.x * d.z + d.y * d.z) as f32 / 3.;
        let outer = (0.5 * average_area).min(15.);
        let mut count = 0;
        while !s.is_empty() && count < MAX_CARDS {
            // The exterior card is selected first. Every other card covers
            // the greatest remaining visible area at an admissible depth.
            let mut best = if count == 0 {
                let zero = Cluster::from(&s, 0);
                zero.valid(outer).then_some(zero)
            } else {
                None
            };
            if best.is_none() {
                for near in 1..d.z {
                    let c = Cluster::from(&s, near);
                    if c.valid(outer) && best.as_ref().is_none_or(|b| b.visible < c.visible) {
                        best = Some(c);
                    }
                }
            }
            let Some(c) = best else { break };
            s.retain(|s| s.near > c.near || s.coord.z < c.near);
            cards.push(self.card(&c, side));
            count += 1;
        }
    }
}

/// The caller lends the indexed triangles. No vertex or triangle copy
/// survives registration. A work budget failure rejects the whole source.
pub(super) fn build(
    lo: Vec3,
    hi: Vec3,
    triangles: impl Fn(&mut dyn FnMut([Vec3; 3]) -> Option<()>) -> Option<()>,
    work: &mut u64,
) -> Option<(Vec<Card>, usize)> {
    if !lo.is_finite() || !hi.is_finite() || !lo.cmple(hi).all() {
        return None;
    }
    let mut grid = MAX_VOXELS;
    loop {
        let span = hi - lo;
        let cell = (span.max_element() / grid as f32).max(0.1);
        let mut sets = Vec::with_capacity(6);
        let mut n = 0;
        for w in 0..3 {
            let x = (w + 1) % 3;
            let y = (w + 2) % 3;
            let rotate = |p: Vec3| Vec3::new(p[x], p[y], p[w]);
            let dim = (rotate(span) / cell)
                .round()
                .as_ivec3()
                .clamp(IVec3::ONE, IVec3::splat(grid as i32));
            let origin = (rotate(lo + hi) - dim.as_vec3() * cell) * 0.5;
            let axis = Axis {
                lo: rotate(lo),
                hi: rotate(hi),
                origin,
                dim,
                cell,
                xyz: [x, y, w],
            };
            let mut cells = vec![Cell::default(); (dim.x * dim.y * dim.z) as usize];
            triangles(&mut |p| {
                let [a, b, c] = p;
                let n = (b - a).cross(c - a).normalize_or_zero();
                if n[w].abs() > 0. {
                    raster(&mut cells, dim, p.map(|v| axis.project(v)), n[w], work)?;
                }
                Some(())
            })?;
            let mut directions = vec![];
            for side in 0..2 {
                let surfels = samples(&cells, dim, side, MAX_SURFELS - n);
                n += surfels.len();
                directions.push(surfels);
                if n > MAX_SURFELS {
                    break;
                }
            }
            sets.push((axis, directions));
            if n > MAX_SURFELS {
                break;
            }
        }
        if n > MAX_SURFELS && grid > 2 {
            grid /= 2;
            continue;
        }
        let mut cards = vec![];
        for (axis, dirs) in sets {
            for (side, s) in dirs.into_iter().enumerate() {
                axis.cluster(s, side, &mut cards);
            }
        }
        cards.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.face.cmp(&b.face))
        });
        let dropped = cards.len().saturating_sub(MAX_CARDS);
        cards.truncate(MAX_CARDS);
        return Some((cards, dropped));
    }
}

#[test]
fn lumen_mesh_card_visibility_ranks_open_surfaces_without_rejecting_recesses() {
    let dim = IVec3::splat(5);
    let mut cells = vec![Cell::default(); 125];
    let index = |x: usize, y: usize, z: usize| (x + 5 * y) * 5 + z;
    cells[index(2, 2, 2)] = Cell {
        occupied: u32::MAX,
        facing: [u32::MAX; 2],
    };
    let center = |cells: &[Cell], side| {
        let surfels = samples(cells, dim, side, MAX_SURFELS);
        assert_eq!(surfels.len(), 1);
        Cluster::from(&surfels, 0)
    };
    let open = center(&cells, 0);
    for (x, y) in [(1, 2), (3, 2), (2, 1), (2, 3)] {
        cells[index(x, y, 1)].occupied = u32::MAX;
    }
    let recessed = center(&cells, 0);
    assert!(recessed.valid(1.) && open.valid(1.));
    assert_eq!(open.weight, recessed.weight);
    assert!(recessed.visible > 0. && recessed.visible < open.visible);
    assert_eq!(open.visible, center(&cells, 1).visible);
    cells[index(1, 2, 1)].occupied = u32::MAX >> 1;
    let partial = center(&cells, 0);
    assert!(recessed.visible < partial.visible && partial.visible < open.visible);
}
