// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Optical samples and PBR inputs for an already selected fig surface.
//! These records have no visibility IDs or lighting policy of their own.
use super::{
    Triangle,
    sampling::{self, Sampling, SurfaceVoxel},
};
use crate::rigid_vegetation::{
    assembly::Packed,
    source::{SourceStreams, VerifiedFig},
};
use anyhow::{Context, Result, ensure};
use glam::{DMat3, Vec2, Vec3, Vec4};

/// Baked shader for offline checks. Live composition uses hit_wgsl.
pub const HIT_WGSL: &str = include_str!("hit.wgsl");
pub fn hit_wgsl() -> &'static str {
    crate::wgsl!("hit.wgsl")
}

#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct FigVoxSample {
    /// Triangle, role | planar << 6 | source joint << 16, two UNORM16
    /// barycentrics, and hits | valid rays << 16.
    pub ids: [u32; 4],
    /// The optical axis and its ratio are distinct from a geometric normal.
    pub distribution: [f32; 4],
    pub hit_normal: [f32; 4],
}
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C, align(16))]
pub struct FigVoxMapped {
    /// Unbounded UV0, metres per UV, tangent handedness.
    pub uv_meta: [f32; 4],
    pub normal: [f32; 4],
    pub tangent: [f32; 4],
    /// Raw linear vertex tint. The registered prop material already supplies
    /// the mapped gain. Do not apply that multiplier a second time.
    pub tint: [f32; 4],
}
const _: () =
    assert!(std::mem::size_of::<FigVoxSample>() == 48 && std::mem::size_of::<FigVoxMapped>() == 64);

/// All three streams use the sampler's original order. For a cluster over a
/// contiguous slice, add its slice origin to ClusterBricks.sources[attribute].
#[derive(Debug)]
pub struct BakedSurfaces {
    pub surfaces: Vec<SurfaceVoxel>,
    pub samples: Vec<FigVoxSample>,
    pub mapped: Vec<FigVoxMapped>,
}

impl FigVoxSample {
    fn from_surface(s: &SurfaceVoxel) -> Result<Self> {
        let [a, b] = s.barycentric.map(u32::from);
        let (hits, valid) = (u32::from(s.hits), u32::from(s.valid_rays));
        ensure!(
            hits > 0
                && hits <= valid
                && valid <= 1024
                && s.cell.material < 6
                && a + b <= 65535
                && s.coverage == hits as f32 / valid as f32
                && (0.0..=1.).contains(&s.axis_ratio)
                && Vec3::from(s.axis).is_normalized()
                && Vec3::from(s.hit_normal).is_normalized(),
            "invalid optical sample"
        );
        let id = s.cell.material | u32::from(s.rank_one) << 6 | u32::from(s.cell.bone) << 16;
        Ok(Self {
            ids: [s.source_triangle, id, a | (b << 16), hits | (valid << 16)],
            distribution: Vec3::from(s.axis).extend(s.axis_ratio).to_array(),
            hit_normal: Vec3::from(s.hit_normal).extend(0.).to_array(),
        })
    }
}

/// Bake once from the verified tree and its indexed stream. No triangle or
/// source buffers are retained. The hit weights reach UVs and tangent frames
/// before the independent UNORM16 source link is packed.
pub fn bake(fig: &VerifiedFig, triangles: &[Triangle], cfg: Sampling) -> Result<BakedSurfaces> {
    let src = Source::new(fig)?;
    ensure!(
        triangles
            .iter()
            .enumerate()
            .all(|(i, t)| t.source_triangle as usize == i),
        "invalid mapped face order"
    );
    let mut samples = Vec::new();
    let mut mapped = Vec::new();
    let surfaces = sampling::surfaces_with(triangles, cfg, |s, weights| {
        let t = &triangles[s.source_triangle as usize];
        let a = src.mapped(t, weights)?;
        samples.push(FigVoxSample::from_surface(s)?);
        mapped.push(a);
        Ok(())
    })?;
    ensure!(
        surfaces.len() == samples.len() && surfaces.len() == mapped.len(),
        "sample stream mismatch"
    );
    Ok(BakedSurfaces {
        surfaces,
        samples,
        mapped,
    })
}

// The upstream tables use centimetres. Missing and empty channels have distinct defaults.
fn density_m(source_cm: Option<f32>) -> Result<f32> {
    let cm = source_cm.unwrap_or(1.);
    ensure!(
        cm.is_finite() && cm >= 0.,
        "invalid material channel density"
    );
    let v = if cm == 0. { 0.20 } else { cm * 0.01 };
    ensure!(v.is_normal() && v > 0., "out of range UV density");
    Ok(v)
}
fn affine(a: [[f64; 4]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&a.map(|r| [r[0], r[1], r[2]])).transpose()
}
// Return weighted density and total weight, in centimetres at unit part scale.
fn group_density(indices: &[u32], p: &[[f32; 3]], uv: &[[f32; 2]]) -> Result<[f32; 2]> {
    let mut terms = Vec::with_capacity(indices.len() / 3);
    ensure!(
        indices.len().is_multiple_of(3) && uv.len() == p.len(),
        "invalid material faces"
    );
    for f in indices.chunks_exact(3) {
        let tri = [f[0] as usize, f[1] as usize, f[2] as usize];
        ensure!(tri.iter().all(|&v| v < p.len()), "foreign density indices");
        let [a, b, c] = tri.map(|i| Vec3::from(p[i]) * 100.);
        let [s, t, r] = tri.map(|i| Vec2::from(uv[i]));
        let area = (b - a).cross(c - a).length();
        let tex = (t - s).perp_dot(r - s).abs();
        ensure!(
            area.is_finite() && tex.is_finite(),
            "nonfinite source surface"
        );
        if area > 1.0e-8 && tex > 1.0e-8 {
            terms.push(((area / tex).sqrt(), area.sqrt()));
        }
    }
    terms.sort_by(|a, b| a.0.total_cmp(&b.0));
    let drop = (0.10 * terms.len() as f32).floor() as usize;
    let mut accum = [0.; 2];
    for &(density, weight) in &terms[drop..terms.len() - drop] {
        accum[0] += density * weight;
        accum[1] += weight;
    }
    Ok(accum)
}
fn material_density(fig: &VerifiedFig) -> Result<[f32; 6]> {
    let wood = fig.wood.model();
    let leaf = fig.leaves.model();
    let mut d = [[0.; 2]; 6];
    for (role, p) in wood.parts.iter().enumerate() {
        ensure!(
            role < 5 && p.material as usize == role,
            "invalid source slot"
        );
        let first = p.first_index as usize;
        d[role] = group_density(
            &wood.indices[first..first + p.index_count as usize],
            &wood.positions,
            &wood.uv0,
        )?;
    }
    // Accumulate by material after trimming prototype-local area outliers.
    let mut scales = vec![Vec::<f32>::new(); fig.prototypes.len()];
    for instance in &fig.instances {
        let linear = affine(instance.local);
        let s = linear
            .x_axis
            .length()
            .max(linear.y_axis.length())
            .max(linear.z_axis.length()) as f32;
        ensure!(s.is_normal() && s > 0., "invalid source scale");
        scales[instance.prototype as usize].push(s);
    }
    for (i, s) in scales.iter().enumerate() {
        let [numerator, weight] = group_density(
            &leaf.indices[i * 60..(i + 1) * 60],
            &leaf.positions,
            &leaf.uv0,
        )?;
        for &scale in s {
            d[5][0] += numerator * scale * scale;
            d[5][1] += weight * scale;
        }
    }
    let mut result = [0.; 6];
    for (v, [sum, w]) in result.iter_mut().zip(d) {
        *v = density_m(Some(if w > 1.0e-4 { sum / w } else { 0. }))?;
    }
    Ok(result)
}
struct Source<'a> {
    fig: &'a VerifiedFig,
    slots: Vec<usize>,
    packed: Packed,
    density: [f32; 6],
}
impl<'a> Source<'a> {
    fn new(fig: &'a VerifiedFig) -> Result<Self> {
        let packed = fig.packed_leaves(5)?;
        let mut slots = vec![usize::MAX; fig.instances.len()];
        for (index, &id) in packed.ids().iter().enumerate() {
            let slot = slots.get_mut(id as usize).context("bad packet id")?;
            ensure!(*slot == usize::MAX, "repeated blade");
            *slot = index;
        }
        ensure!(
            slots.iter().all(|&slot| slot != usize::MAX),
            "missing blade"
        );
        Ok(Self {
            fig,
            slots,
            packed,
            density: material_density(fig)?,
        })
    }
    fn corner_stream(&self, tri: &Triangle) -> Result<(&[[f32; 2]], &SourceStreams, DMat3)> {
        if let Some(b) = tri.source_blade {
            let ins = self
                .fig
                .instances
                .get(b as usize)
                .context("unknown blade")?;
            ensure!(
                tri.material == 5
                    && tri.prototype == Some(ins.prototype)
                    && tri.joints == [ins.joint as u16; 3],
                "invalid folded leaf source"
            );
            let slot = self.slots[b as usize];
            let m = affine(self.packed.local(slot).context("missing blade matrix")?);
            Ok((&self.fig.leaves.model().uv0, &self.fig.leaf_streams, m))
        } else {
            ensure!(
                tri.material < 5 && tri.prototype.is_none(),
                "invalid stem source"
            );
            Ok((
                &self.fig.wood.model().uv0,
                &self.fig.wood_streams,
                DMat3::IDENTITY,
            ))
        }
    }
    fn mapped(&self, t: &Triangle, w: [f32; 3]) -> Result<FigVoxMapped> {
        let (uv, s, m) = self.corner_stream(t)?;
        let m = m.as_mat3();
        ensure!(
            w.iter()
                .all(|&x| x.is_finite() && (-1.0e-6..=1.000001).contains(&x))
                && (w.iter().sum::<f32>() - 1.).abs() < 1.0e-6,
            "invalid interpolant"
        );
        ensure!(
            m.is_finite() && m.determinant().is_normal(),
            "invalid part frame"
        );
        let inv_t = m.inverse().transpose();
        let mut n = Vec3::ZERO;
        let mut tangent = n;
        let mut color = n;
        let mut tex = Vec2::ZERO;
        let mut sign = 0.;
        for (&v, weight) in t.vertices.iter().zip(w) {
            let i = v as usize;
            ensure!(
                i < uv.len() && i < s.normals.len() && i < s.tangents.len() && i < s.colors.len(),
                "unknown source corner"
            );
            let dir = Vec4::from(s.tangents[i]);
            ensure!(dir.w.abs() == 1., "invalid winding sign");
            tex += Vec2::from(uv[i]) * weight;
            color += Vec3::from(s.colors[i]) * weight;
            n += (inv_t * Vec3::from(s.normals[i])).normalize() * weight;
            tangent += (m * dir.truncate()).normalize() * weight;
            sign += dir.w * weight;
        }
        n = n.try_normalize().context("singular vertex normal")?;
        tangent = (tangent - n * n.dot(tangent))
            .try_normalize()
            .context("singular tangent")?;
        ensure!(
            sign.abs() > 1.0e-7 && tex.is_finite() && color.is_finite(),
            "ambiguous parity, UV or pigment"
        );
        let h = sign.signum() * m.determinant().signum();
        Ok(FigVoxMapped {
            uv_meta: [tex.x, tex.y, self.density[t.material as usize], h],
            normal: n.extend(0.).to_array(),
            tangent: tangent.extend(h).to_array(),
            tint: color.extend(1.).to_array(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::Cell;
    use super::*;

    #[test]
    fn preserves_coverage_and_planar_normal_as_distinct_quantities() -> Result<()> {
        let v = SurfaceVoxel {
            cell: Cell {
                position: [-1, 2, 4],
                material: 5,
                bone: 516,
            },
            source_triangle: 427,
            barycentric: [8100, 42155],
            coverage: 1. / 16.,
            axis: [0., 1., 0.],
            axis_ratio: 0.5,
            hit_normal: [-1., 0., 0.],
            rank_one: true,
            hits: 1,
            valid_rays: 16,
        };
        let a = FigVoxSample::from_surface(&v)?;
        assert_eq!(
            a.ids,
            [427, (516 << 16) + 69, (42155 << 16) + 8100, 0x100001]
        );
        assert_eq!(a.distribution, [0., 1., 0., 0.5]);
        assert_eq!(a.hit_normal, [-1., 0., 0., 0.]);
        for bad in [
            SurfaceVoxel { coverage: 0., ..v },
            SurfaceVoxel { valid_rays: 0, ..v },
            SurfaceVoxel {
                barycentric: [65535, 1],
                ..v
            },
            SurfaceVoxel {
                axis_ratio: f32::NAN,
                ..v
            },
            SurfaceVoxel {
                hit_normal: [0.; 3],
                ..v
            },
            SurfaceVoxel {
                cell: Cell {
                    material: 6,
                    ..v.cell
                },
                ..v
            },
        ] {
            assert!(FigVoxSample::from_surface(&bad).is_err());
        }
        Ok(())
    }
    #[test]
    fn uv_density_tracks_world_scale_and_degenerate_charts() -> Result<()> {
        let uv = [[0., 0.], [2., 0.], [0., 2.]];
        let p = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let [sum, weight] = group_density(&[0, 1, 2], &p, &uv)?;
        assert_eq!(density_m(Some(sum / weight))?, 0.5);
        assert_eq!(group_density(&[0, 1, 2], &p, &[[0.; 2]; 3])?, [0.; 2]);
        assert!(group_density(&[0, 1, 3], &p, &uv).is_err());
        assert_eq!(density_m(None)?, 0.01);
        assert_eq!(density_m(Some(0.))?, 0.20);
        assert!(density_m(Some(f32::NAN)).is_err());
        Ok(())
    }
    #[test]
    fn mapped_hit_shader_validates() {
        use wgpu::naga;
        let src = hit_wgsl();
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    }
}

#[cfg(test)]
#[path = "material_gpu.rs"]
mod gpu;

#[cfg(test)]
#[path = "visible_tests.rs"]
mod visible;
