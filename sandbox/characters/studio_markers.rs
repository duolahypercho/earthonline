// SPDX-License-Identifier: Apache-2.0
//! Track the same surface sites through the final native skinning pass.
//! Depth evidence is separate from projection. Never paint the clean plate.
use super::{
    anchors::{self, Anchor},
    lod,
};
use anyhow::{Context, Result, ensure};
use eo_agents::{HeroFrameOutput, M_ROLE_CLOTH, library::Library, vertex_role};
use eo_render::{GpuContext, camera::Camera, people_hero::HeroSkinnedVertex, read_mapped, wgpu};
use glam::{Vec2, Vec3};
use serde_json::{Value, json};

struct Tier {
    id: u32,
    base: u32,
    points: Vec<Anchor>,
}

pub(crate) struct Layout([Tier; 2], Option<Value>);
pub(crate) fn prepare(
    lib: &mut Library,
    suit: bool,
    finish: super::fabric::Finish,
) -> Result<Layout> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted marker actor")?;
    ensure!(
        cast.models.len() == 1,
        "marker sessions take one actor per library"
    );
    let model = cast.models[0];
    let mut markers = Layout::new(lib, model)?;
    if suit {
        let [a, b] = &markers.0;
        let clothing = super::chart::paint(lib, model, &a.points, &b.points, finish)?;
        let footwear = super::shoe_marks::paint(lib, model, &a.points, &b.points)?;
        markers.1 = Some(json!({"clothing":clothing,"footwear":footwear}));
    }
    Ok(markers)
}

fn vertices(
    ctx: &GpuContext,
    vb: &wgpu::Buffer,
    slice: [u32; 4],
    anchors: &[Anchor],
) -> Result<Vec<HeroSkinnedVertex>> {
    let stride = std::mem::size_of::<HeroSkinnedVertex>() as u64;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("fitted surface anchors"),
        size: 3 * stride * anchors.len() as u64,
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    for (i, vertex) in anchors.iter().flat_map(|a| a.indices).enumerate() {
        let source = (u64::from(slice[2]) + u64::from(vertex)) * stride;
        ensure!(
            vertex < slice[1] && source + stride <= vb.size(),
            "marker outside the uploaded mesh"
        );
        enc.copy_buffer_to_buffer(vb, source, &staging, i as u64 * stride, stride);
    }
    ctx.queue.submit([enc.finish()]);
    let mapped = read_mapped(ctx, &staging)?;
    Ok(mapped
        .chunks_exact(stride as usize)
        .map(bytemuck::pod_read_unaligned)
        .collect())
}

fn project(cam: &Camera, p: Vec3) -> Result<Vec3> {
    let clip = cam.view_proj_rel() * (p - cam.eye).extend(1.);
    ensure!(
        clip.w > 0. && clip.is_finite(),
        "marker outside camera range"
    );
    let ndc = clip.truncate() / clip.w;
    Ok(Vec3::new(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y, ndc.z))
}

fn at(p: Vec2, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let (u, v, w) = ((b - a).truncate(), (c - a).truncate(), p - a.truncate());
    let det = u.perp_dot(v);
    if det.abs() < 1e-6 {
        return None;
    }
    let y = w.perp_dot(v) / det;
    let z = u.perp_dot(w) / det;
    let x = 1. - y - z;
    (x.min(y).min(z) >= -1e-5).then_some(x * a.z + y * b.z + z * c.z)
}

// Both live tiers share the accepted body stamps and checked shoe charts.
// This records atlas membership, independent of visibility and mip filtering.
fn painted(treatment: Option<&Value>, name: &str) -> bool {
    let Some(report) = treatment else {
        return false;
    };
    report["clothing"]["sites"].as_array().is_some_and(|sites| {
        sites.iter().any(|s| s["name"].as_str() == Some(name))
    }) || report["footwear"]["markers"].as_array().is_some_and(|feet| {
        feet.iter()
            .filter_map(Value::as_array)
            .flatten()
            .any(|s| s.as_str() == Some(name))
    })
}

// The last field is a zero-based PNG pixel in the original top-left grid.
// An occluded sample witnesses the depth gap only. Never label its occluder.
type MarkerVisibility = (&'static str, Option<f32>, Option<[u32; 2]>);

// Use the sampled triangle's depth at pixel centres, never the joint
// centre inside the limb. A small projected triangle can cover no pixel.
fn visibility(
    cam: &Camera,
    depth: &[u8],
    size: (u32, u32),
    corners: [Vec3; 3],
    site: Vec3,
) -> Result<MarkerVisibility> {
    let (w, h) = (size.0 as i32, size.1 as i32);
    let screen = Vec3::new(w as f32, h as f32, 1.);
    let [a, b, c] = corners;
    let tri = [
        project(cam, a)? * screen,
        project(cam, b)? * screen,
        project(cam, c)? * screen,
    ];
    let uv = project(cam, site)? * screen;
    let (cx, cy) = (uv.x.floor() as i32, uv.y.floor() as i32);
    if !(0..w).contains(&cx) || !(0..h).contains(&cy) {
        return Ok(("outside", None, None));
    }
    let projection = cam.proj();
    let distance = |d: f32| projection.w_axis.z / (projection.z_axis.z + d);
    let mut nearest = None;
    let mut pixel = None;
    for y in (cy - 2).max(0)..=(cy + 2).min(h - 1) {
        for x in (cx - 2).max(0)..=(cx + 2).min(w - 1) {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let Some(z) = at(p, tri) else { continue };
            let k = ((y * w + x) * 4) as usize;
            let actual = f32::from_le_bytes(depth[k..k + 4].try_into()?);
            if !actual.is_finite() || actual <= 0. {
                continue;
            }
            let gap = 1000. * (distance(z) - distance(actual));
            if gap.is_finite() && nearest.is_none_or(|d: f32| gap.abs() < d.abs()) {
                nearest = Some(gap);
                pixel = Some([x as u32, y as u32]);
            }
        }
    }
    let status = match nearest {
        Some(mm) if mm.abs() < 1. => "visible",
        Some(mm) if mm >= 1. => "occluded",
        _ => "unresolved",
    };
    Ok((status, nearest, pixel))
}

impl Layout {
    pub(crate) fn new(lib: &Library, model: u32) -> Result<Self> {
        let cast = lib
            .meta
            .metahuman_actor
            .as_ref()
            .context("missing marker actor")?;
        let actor = lib
            .models
            .get(model as usize)
            .context("missing marker model")?;
        let tier = |id: u32| -> Result<Tier> {
            let mesh = lib.meshes.get(id as usize).context("missing marker mesh")?;
            Ok(Tier {
                id,
                base: u32::try_from(mesh.base_vertex)?,
                points: anchors::bind(lib, model, id)?,
            })
        };
        Ok(Self(
            [
                tier(actor.meshes[0])?,
                tier(
                    cast.portrait_mesh_for(model)
                        .context("missing marker tier")?,
                )?,
            ],
            None,
        ))
    }

    pub(crate) fn observe(
        &self,
        ctx: &GpuContext,
        vb: &wgpu::Buffer,
        lib: &Library,
        slice: [u32; 4],
        frame: &HeroFrameOutput,
        cam: &Camera,
        jitter: [f32; 2],
        depth: &[u8],
        size: (u32, u32),
    ) -> Result<Value> {
        ensure!(
            depth.len() == 4 * size.0 as usize * size.1 as usize && slice[3] == 0,
            "invalid marker surface"
        );
        let (tier, mesh) = self
            .0
            .iter()
            .enumerate()
            .find(|(_, v)| v.base == slice[0])
            .context("unexpected live marker mesh")?;
        let sampled = Camera {
            jitter: [cam.jitter[0] + jitter[0], cam.jitter[1] + jitter[1]],
            ..*cam
        };
        let skinned = vertices(ctx, vb, slice, &mesh.points)?;
        let mut rows = Vec::with_capacity(mesh.points.len());
        let mut maximum = 0f32;
        for (a, tri) in mesh.points.iter().zip(skinned.chunks_exact(3)) {
            let mut xyz = Vec3::ZERO;
            let mut corners = [Vec3::ZERO; 3];
            for i in 0..3 {
                let v = &lib.vertices[mesh.base as usize + a.indices[i] as usize];
                let p = Vec3::from_slice(&tri[i].world_thick);
                ensure!(p.is_finite(), "invalid skinned anchor");
                // Knee expansion and skin corrective deformations run in
                // the shader. Only ordinary cloth has a rigid CPU witness.
                if vertex_role(v.tag) == M_ROLE_CLOTH {
                    maximum = maximum.max(1000. * p.distance(lod::skin(v, frame)?));
                }
                xyz += a.bary[i] * p;
                corners[i] = p;
            }
            let uv = project(cam, xyz)?.truncate();
            let (status, gap, pixel) = visibility(&sampled, depth, size, corners, xyz)?;
            rows.push(
                json!({"name":a.name,"joint":a.joint,"indices":a.indices,"bary":a.bary,
                "bind_xyz":a.rest.to_array(),"xyz":xyz.to_array(),"uv":uv.to_array(),
                "visibility":status,"depth_gap_mm":gap,
                "pixel":pixel,"painted":painted(self.1.as_ref(), a.name)}),
            );
        }
        ensure!(
            rows.len() == mesh.points.len() && maximum < 0.1,
            "invalid cloth vertex mapping ({maximum} mm)"
        );
        Ok(
            json!({"treatment":self.1,"mesh_id":mesh.id,"tier":tier,"source":mesh.base,"destination":slice[2],
            "jitter":jitter,"cloth_max_error_mm":maximum,"sites":rows}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn triangle_depth_is_winding_independent() {
        let a = Vec3::new(0., 0., 0.6);
        let b = Vec3::new(2., 0., 0.2);
        let c = Vec3::new(0., 2., 0.2);
        for t in [[a, b, c], [a, c, b]] {
            assert!((at(Vec2::splat(0.5), t).unwrap() - 0.4).abs() < 1e-6);
            assert!(at(Vec2::splat(1.5), t).is_none());
        }
        assert!(at(Vec2::ZERO, [a, a, a]).is_none());
    }
    #[test]
    fn visible_sample_can_be_beside_the_projected_anchor() {
        let cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
        let xyz = Vec3::new(0., 0., -2.);
        let tri = [
            Vec3::new(-0.4, -0.4, -2.),
            Vec3::new(0.4, -0.4, -2.),
            Vec3::new(0., 0.4, -2.),
        ];
        let mut depth = vec![0u8; 64 * 64 * 4];
        let read = |pixels: &[u8]| visibility(&cam, pixels, (64, 64), tri, xyz).unwrap();
        assert_eq!(read(&depth), ("unresolved", None, None));
        // The anchor projects to (32, 32), a background pixel. A nearer
        // occluder on the left loses to the triangle's sample on the right.
        let left = 4 * (32 * 64 + 31);
        let right = 4 * (32 * 64 + 33);
        let near = project(&cam, xyz * 0.8).unwrap().z;
        depth[left..left + 4].copy_from_slice(&near.to_le_bytes());
        assert_eq!(read(&depth).0, "occluded");
        let home = project(&cam, xyz).unwrap().z;
        depth[right..right + 4].copy_from_slice(&home.to_le_bytes());
        let (status, gap, pixel) = read(&depth);
        assert_eq!(status, "visible");
        assert!(gap.unwrap().abs() < 1.);
        assert_eq!(pixel, Some([33, 32]));
    }

    #[test]
    fn paint_uses_accepted_sites_and_both_shoes_only() {
        let receipt = json!({
            "clothing":{"sites":[{"name":"CLAV"}],"skipped":[{"name":"RKNE"}]},
            "footwear":{"markers":[["LANK","LHEE","LTOE"],["RANK","RHEE","RTOE"]]}
        });
        assert!(painted(Some(&receipt), "CLAV"));
        assert!(painted(Some(&receipt), "LANK"));
        assert!(painted(Some(&receipt), "RTOE"));
        assert!(!painted(Some(&receipt), "RKNE"));
        assert!(!painted(None, "CLAV"));
    }

    #[test]
    fn nearer_actor_hides_the_marker() {
        let cam = Camera::new(Vec3::ZERO, 0., 0., 1.);
        let xyz = Vec3::new(0., 0., -2.);
        let tri = [
            Vec3::new(-0.4, -0.4, -2.),
            Vec3::new(0.4, -0.4, -2.),
            Vec3::new(0., 0.4, -2.),
        ];
        let check = |point| {
            let z = project(&cam, point).unwrap().z;
            let depth = z.to_le_bytes().repeat(64 * 64);
            visibility(&cam, &depth, (64, 64), tri, xyz).unwrap().0
        };
        assert_eq!(check(xyz), "visible");
        assert_eq!(check(xyz * 0.8), "occluded");
    }
}
