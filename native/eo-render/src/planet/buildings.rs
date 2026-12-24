//! An OSM cut uses the active world's kit palette. Every group has one
//! material and one draw. The kit shader reads tint and palette from color,
//! so keep exact producer UV0 in parallel, indexed by the same vertices.
use super::*;
use crate::{
    authored::{F_GLASS, MaterialTable},
    cluster_geometry::submission::{self, Key, Primitive},
    kit::{GLASS_PART_MARK, KitSet},
    scene::{GpuObject, ObjectKind, Vertex as KitVertex},
};
use anyhow::{Context, Result, ensure};
use eo_assets::glb::{pack_normal, unpack_normal};

pub(super) mod spans;

#[derive(Default)]
pub struct Buildings {
    pub vertices: Vec<KitVertex>,
    pub uv0: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub objects: Vec<GpuObject>,
    pub primitives: Vec<Primitive>,
    /// Aligned with Scene::objects, whose placements carry the model digest.
    pub producer_revisions: Vec<[u8; 32]>,
    /// One local facade row per placement. Never index city appearance data.
    pub appearances: Vec<[f32; 4]>,
    /// Whose windows each row is, `<source>/<key>`, for the live glass settings (glass_settings.rs).
    pub owners: Vec<crate::glass_settings::Owner>,
    /// (`--real-windows`) The glass carries its windows' frames (`window_frames`), so its panes
    /// draw rooms. Without them their bytes are paint and the rooms stay off (`surface_flags`).
    pub rooms: bool,
}

/// A region's glass gets its window frames as the city kit's does (`rooms::bake`): where each
/// vertex sits in its window, the window's size and its kind, by its size and height over
/// `ground` (the building's use is not in the extract). In the colour's rgb and the normal's w;
/// the palette slot stays.
fn window_frames(vertices: &mut [KitVertex], indices: &[u32], ground: f64) {
    let mut ids = indices.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let positions: Vec<[f64; 3]> = ids.iter().map(|&i| vertices[i as usize].pos.map(f64::from)).collect();
    let normals: Vec<[f32; 3]> = ids.iter().map(|&i| unpack_normal(vertices[i as usize].normal).to_array()).collect();
    let local: Vec<u32> = indices.iter().map(|i| ids.binary_search(i).unwrap() as u32).collect();
    for (&i, ([r, g, b], w)) in ids.iter().zip(crate::rooms::bake(&positions, &normals, &local, Some(ground), None)) {
        let v = &mut vertices[i as usize];
        v.color = u32::from_le_bytes([r, g, b, (v.color >> 24) as u8]);
        v.normal = (v.normal & 0x00ff_ffff) | (u32::from(w) << 24);
    }
}

impl Buildings {
    pub(super) fn push(
        &mut self,
        exterior: &Exterior,
        frame: LocalFrame,
        kit: &KitSet,
        materials: &MaterialTable,
    ) -> Result<()> {
        let m = &exterior.model;
        let placement = &exterior.placement;
        let source = exterior
            .collision
            .as_ref()
            .context("missing generated groups")?;
        ensure!(
            m.uv0.len() == m.positions.len()
                && m.normals.len() == m.positions.len()
                && source.kit_paint.len() == m.parts.len(),
            "incomplete registered geometry"
        );
        self.producer_revisions.push(source.producer_revision);
        self.rooms = crate::rooms::real_windows_at_start();
        let revision = eo_data::tables::sha256(
            &[placement.resource.revision, source.producer_revision].concat(),
        );
        let pose = placement.in_frame(frame);
        let transform = DMat3::from_cols_array_2d(&pose.basis);
        let origin = DVec3::from_array(pose.translation);
        let group = self.appearances.len() as u32;
        // Only the packed wear, paint and seed are used. These extracts
        // contain no historic finish or building-age survey.
        let neutral = eo_kit::appearance::Appearance {
            year_built: 0.,
            year_source: "unknown",
            age_years: 0.,
            maintenance: 0.5,
            coastal: false,
            grime_seed: u32::from(revision[0] & 63),
            wear: 0.5,
            paint: 0.5,
        };
        self.appearances.push(eo_kit::appearance::pack_appearance(
            &neutral,
            origin.y,
            [origin.x, origin.z],
            eo_kit::appearance::APPEARANCE_FIRST_SILL.0,
            eo_kit::appearance::APPEARANCE_PITCH.0,
        ));
        self.owners.push(crate::glass_settings::Owner {
            group,
            id: format!("{}/{}", placement.object.source, placement.object.key).into(),
            at: [placement.anchor.lat(), placement.anchor.lon()],
        });
        // A site fit changes the triangles but never the building's paint seed.
        let revision = if exterior.geometry_revision() == placement.resource.revision {
            revision
        } else {
            eo_data::tables::sha256(&[revision, exterior.geometry_revision()].concat())
        };
        let base = i32::try_from(self.vertices.len())?;
        self.uv0.extend_from_slice(&m.uv0);
        self.vertices
            .extend(
                exterior
                    .positions()
                    .iter()
                    .zip(exterior.normals())
                    .map(|(&p, &n)| KitVertex {
                        pos: (origin + transform * Vec3::from_array(p).as_dvec3())
                            .as_vec3()
                            .to_array(),
                        normal: pack_normal(
                            (transform * unpack_normal(n).as_dvec3())
                                .as_vec3()
                                .normalize(),
                        ),
                        color: 0,
                    }),
            );
        let vertices = &mut self.vertices[base as usize..];
        let (mut glazing, mut solid) = (vec![], vec![]);
        for (part_id, part) in m.parts.iter().enumerate() {
            let material = m
                .materials
                .get(part.material as usize)
                .context("missing source material")?;
            let name = eo_kit::pipeline::base_material_name(&material.name);
            let slot = *kit
                .palette_index
                .get(name)
                .with_context(|| format!("missing kit material {name}"))?;
            let resolved = kit.palette_base + u32::from(slot);
            ensure!(
                materials
                    .names
                    .get(resolved as usize)
                    .is_some_and(|n| n == name),
                "stale kit palette for {name}"
            );
            let glass = materials.gpu[resolved as usize].flags & F_GLASS != 0;
            let color = crate::kit::pack_palette_color(source.kit_paint[part_id], slot);
            let first = part.first_index as usize;
            let indices = m
                .indices
                .get(first..first + part.index_count as usize)
                .context("incomplete kit group")?;
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &index in indices {
                let v = vertices
                    .get_mut(index as usize)
                    .context("kit vertex outside building")?;
                v.color = color;
                min = min.min(Vec3::from(v.pos));
                max = max.max(Vec3::from(v.pos));
            }
            if self.rooms && glass && crate::rooms::kit_glass_room(name) != 0 {
                window_frames(vertices, indices, origin.y);
                glazing.extend_from_slice(indices);
            } else {
                solid.extend_from_slice(indices);
            }
            let mut object = GpuObject::new(
                ObjectKind::Kit,
                min.to_array(),
                max.to_array(),
                self.indices.len() as u32,
                part.index_count,
                base,
            );
            object.material = kit.palette_base;
            object.lod_group = group;
            // As in the city kit, opaque glazing keeps its ordinary glass
            // pass. This producer does not emit transparent Tier A interiors.
            if glass {
                object.far_index_count = GLASS_PART_MARK;
            } else {
                // Always-resident kit groups have no far index span. Signal
                // metre UV0 in the cut's own facade binding (draw.wgsl).
                object.far_first_index = u32::MAX;
            }
            self.primitives.push(Primitive {
                key: Key {
                    source: placement.object.source.clone(),
                    object: placement.object.key,
                    part: part_id as u32,
                },
                revision,
                scene_id: self.objects.len() as u32,
                original_material: part.material,
                resolved_material: resolved,
                rigid: true,
            });
            self.objects.push(object);
            self.indices.extend_from_slice(indices);
        }
        if crate::tower_glass::at_start() {
            let mut owner = std::hash::DefaultHasher::new();
            std::hash::Hash::hash(&self.owners[group as usize].id, &mut owner);
            crate::tower_glass::stamp(vertices, &glazing, &solid, std::hash::Hasher::finish(&owner));
        }
        Ok(())
    }

    pub(super) fn validate(&self, materials: &MaterialTable) -> Result<()> {
        submission::validate(
            &self.vertices,
            &self.indices,
            &self.objects,
            materials,
            &self.primitives,
        )
        .map_err(anyhow::Error::msg)?;
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.vertices[..])
            + std::mem::size_of_val(&self.uv0[..])
            + std::mem::size_of_val(&self.indices[..])
            + std::mem::size_of_val(&self.objects[..])
            + std::mem::size_of_val(&self.appearances[..])
            + std::mem::size_of_val(&self.owners[..])
    }
}


#[cfg(test)]
mod window_frame_tests {
    use super::*;

    /// Two windows of one facade, 1.5 x 2 m a storey up and a 4 x 3 m shop front at the ground:
    /// each vertex says where it is in its own window, and the palette slot survives.
    #[test]
    fn regional_glass_carries_each_windows_frame() {
        let mut v = vec![];
        let mut ix = vec![];
        for (x, y, w, h) in [(0.0f32, 14.0f32, 1.5f32, 2.0f32), (6.0, 10.2, 4.0, 3.0)] {
            let base = v.len() as u32;
            for (a, b) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                v.push(KitVertex { pos: [x + a * w, y + b * h, 5.0], normal: pack_normal(Vec3::Z), color: 0x2a11_2233 });
            }
            ix.extend([0, 1, 2, 0, 2, 3].map(|i| i + base));
        }
        window_frames(&mut v, &ix, 10.0);
        for (k, (w, h, shop)) in [(1.5, 2.0, false), (4.0, 3.0, true)].into_iter().enumerate() {
            let quad = &v[k * 4..k * 4 + 4];
            for p in quad {
                let [_, _, b, slot] = p.color.to_le_bytes();
                assert_eq!(slot, 0x2a, "the palette slot");
                assert_eq!(f32::from(b & 127) / 8.0, w, "width");
                assert_eq!(b >> 7 == 1, shop, "a shop front at the ground only");
                assert_eq!(f32::from((p.normal >> 24) as u8 as i8).abs() / 8.0, h, "height");
                assert!((unpack_normal(p.normal).z - 1.0).abs() < 0.01, "the normal");
            }
            let xs: Vec<u8> = quad.iter().map(|p| p.color as u8).collect();
            assert!(xs.contains(&0) && xs.contains(&255), "{xs:?}");
        }
    }
}

#[cfg(test)]
mod depth_projection_tests {
    use super::*;
    use crate::camera::Camera;
    use crate::scene::BLEND_BIT;
    use wgpu::util::DeviceExt;

    // Isolate the actual shared vertex projection block, including its
    // complete object hash/rank/slot selection. Other parts of draw.wgsl
    // (textures and lighting) are not dependencies of the depth factor.
    fn projection_shader(stabilized: bool) -> String {
        const DRAW: &str = include_str!("../draw.wgsl");
        const COMMON: &str = include_str!("../look_common.wgsl");
        let object = DRAW.split_once("struct Object {").unwrap().1.split_once("};").unwrap().0;
        let projection = DRAW.split_once("    if (SF_Z_STABILIZE) {").unwrap().1
            .split_once("    out.world = pos;").unwrap().0;
        let helper = COMMON.split_once("const ZSTAB_MAX_RANK:").unwrap().1
            .split_once("// ---- Glass panes:").unwrap().0;
        let street_classes = DRAW.lines().filter(|line| line.starts_with("const SC_"))
            .collect::<Vec<_>>().join("\n");
        format!(r#"
const SF_Z_STABILIZE: bool = {stabilized};
struct Object {{{object}}};
{street_classes}
const ZSTAB_MAX_RANK:{helper}
struct Projection {{
    view_proj: mat4x4<f32>,
    view_proj_rel: mat4x4<f32>,
    cam_pos: vec4<f32>,
    copy_step: vec4<f32>,
}};
struct ClipOutput {{ clip: vec4<f32>, }};
@group(0) @binding(0) var<storage, read> objects: array<Object>;
@group(0) @binding(1) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> matrices: Projection;
@group(0) @binding(3) var<storage, read_write> results: array<vec4<f32>>;

@compute @workgroup_size(1)
fn evaluate(@builtin(global_invocation_id) invocation: vec3<u32>) {{
    let index = invocation.x;
    let o = objects[index / 3u];
    let pos = points[index].xyz;
    let color = vec4f(0.);
    let frame = matrices;
    let look = matrices;
    var out: ClipOutput;
    if (SF_Z_STABILIZE) {{{projection}
    results[index] = vec4f(out.clip.xyz / out.clip.w, out.clip.w);
}}
"#)
    }

    fn evaluate_projection(
        ctx: &GpuContext, objects: &wgpu::Buffer, points: &wgpu::Buffer,
        matrices: &wgpu::Buffer, count: u32, stabilized: bool,
    ) -> Result<Vec<[f32; 4]>> {
        let d = &ctx.device;
        let label = Some("regional kit camera depth projection test");
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(projection_shader(stabilized).into()),
        });
        // Disabled specialization may remove the object lookup entirely.
        // Both variants use the same explicit input/output binding contract.
        let entries = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupLayoutEntry {
            binding: i as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: i != 3 },
                has_dynamic_offset: false, min_binding_size: None,
            },
            count: None,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label, entries: &entries,
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label, bind_group_layouts: &[Some(&layout)], immediate_size: 0,
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label, layout: Some(&pipeline_layout), module: &shader, entry_point: Some("evaluate"),
            compilation_options: Default::default(), cache: None,
        });
        let size = u64::from(count) * 16;
        let result = d.create_buffer(&wgpu::BufferDescriptor {
            label, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label, size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers = [objects, points, matrices, &result];
        let bindings = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32, resource: buffers[i].as_entire_binding(),
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label, layout: &layout, entries: &bindings,
        });
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label, timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        }
        enc.copy_buffer_to_buffer(&result, 0, &read, 0, size);
        ctx.queue.submit([enc.finish()]);
        Ok(bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &read)?))
    }

    #[test]
    fn regional_kit_camera_depth_rejects_invalid_raw_samples_and_non_kit() {
        let kit = GpuObject::new(ObjectKind::Kit, [-1.; 3], [1.; 3], 0, 3, 0);
        for raw in [0., -0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.01] {
            assert_eq!(kit.kit_camera_depth(raw, true), None);
            assert_eq!(kit.kit_camera_depth(raw, false), None);
        }
        assert_eq!(kit.kit_camera_depth(0.5, false), Some(0.5));
        let terrain = GpuObject::new(ObjectKind::Terrain, [-1.; 3], [1.; 3], 0, 3, 0);
        assert_eq!(terrain.kit_camera_depth(0.5, true), None);
    }

    #[test]
    #[ignore = "optional native GPU check of the shared kit camera projection"]
    fn regional_kit_camera_depth_undoes_gpu_z_stabilization() -> Result<()> {
        let camera = Camera {
            near: 0.125, far: 80_000_000.,
            ..Camera::new(Vec3::new(-19.75, 2.25, 11.5), 0., 0., 16. / 9.)
        };
        // Several actual triangle bounds and palette bases, on both sides
        // of the origin. Each opaque triangle has a blend-bit counterpart
        // with the same vertices and hash; blend uses rank 5, slot zero.
        let mut objects = Vec::new();
        let mut points = Vec::new();
        for (distance, x, material) in [
            (3., -0.5, 2u32), (15., 2.5, 7), (50., -4.5, 53), (220., 24.5, 91),
            (23., 2.25, 1_024), (79., -28.25, 511), (117., 32.5, 9_999),
        ] {
            let center = camera.eye + Vec3::new(x, 0., -distance);
            let vertices = [
                center + Vec3::new(-0.25, -0.125, 0.),
                center + Vec3::new(0.5, -0.125, 0.),
                center + Vec3::new(0.125, 0.375, 0.),
            ];
            let min = vertices.into_iter().reduce(Vec3::min).unwrap();
            let max = vertices.into_iter().reduce(Vec3::max).unwrap();
            let mut object = GpuObject::new(ObjectKind::Kit, min.to_array(), max.to_array(),
                0, 3, 0);
            object.material = material;
            objects.push(object);
            object.kind |= BLEND_BIT;
            objects.push(object);
            points.extend(vertices.map(|p| p.extend(1.).to_array()));
            points.extend(vertices.map(|p| p.extend(1.).to_array()));
        }
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts)?;
        let storage = |bytes: &[u8]| ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kit projection inputs"), contents: bytes, usage: wgpu::BufferUsages::STORAGE,
        });
        let object_buffer = storage(bytemuck::cast_slice(&objects));
        let point_buffer = storage(bytemuck::cast_slice(&points));
        let mut matrices = camera.view_proj().to_cols_array_2d().to_vec();
        matrices.extend(camera.view_proj_rel().to_cols_array_2d());
        matrices.push(camera.eye.extend(0.).to_array());
        matrices.push([0.; 4]); // ordinary camera, not an environment probe
        let matrix_buffer = storage(bytemuck::cast_slice(&matrices));
        let count = points.len() as u32;
        let off = evaluate_projection(&ctx, &object_buffer, &point_buffer, &matrix_buffer, count, false)?;
        let on = evaluate_projection(&ctx, &object_buffer, &point_buffer, &matrix_buffer, count, true)?;
        assert_eq!(off.len(), points.len());
        assert_eq!(on.len(), points.len());

        let close = |actual: f32, expected: f32, description: &str| {
            // 3e-7 relative is well below one nonzero opaque slot step
            // (1.2e-6), while allowing f32 projection/readback rounding.
            assert!((actual - expected).abs() <= expected.abs() * 3e-7,
                "{description}: {actual} != {expected}");
        };
        let mut opaque_slots = std::collections::HashSet::new();
        for (i, point) in points.iter().enumerate() {
            let pos = Vec3::new(point[0], point[1], point[2]);
            let object = &objects[i / 3];
            let central = camera.view_proj_rel().project_point3(pos - camera.eye);
            let ordinary = camera.view_proj().project_point3(pos);
            let raw = on[i][2];
            assert!(raw.is_finite() && raw > 0. && raw < central.z);
            assert!(off[i][3] > 0. && on[i][3] > 0.);
            close(off[i][2], ordinary.z, "unbiased shader path");
            let corrected = object.kit_camera_depth(raw, true).context("invalid stabilized depth")?;
            close(corrected, central.z, "CPU correction of exact WGSL hash/rank/slot");
            close(corrected, off[i][2], "CPU correction agrees with disabled shader path");
            assert_eq!(object.kit_camera_depth(off[i][2], false), Some(off[i][2]));
            // The z-stabilization block modifies z only.
            close(on[i][0], central.x, "unchanged clip x");
            close(on[i][1], central.y, "unchanged clip y");
            if object.kind & BLEND_BIT != 0 {
                close(raw, central.z * (1.0 - 3.0 * 4.5e-5), "blend slot zero");
                assert!(raw > on[i - 3][2], "opaque counterpart must use a nonzero slot");
            } else {
                let slot = ((1.0 - raw / central.z - 3.0 * 4.5e-5) / 1.2e-6).round() as u32;
                assert!((1..=31).contains(&slot), "bad opaque depth factor");
                opaque_slots.insert(slot);
            }
        }
        assert!(opaque_slots.len() > 1, "fixture must exercise distinct opaque hash slots");
        Ok(())
    }
}
