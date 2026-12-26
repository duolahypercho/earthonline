//! Hardware contract for Earth's packed normal tags. Keep upstream port files
//! untouched. Run the production probe and receiver pipelines, before temporal
//! filtering could conceal either a stale atlas or a rejected stencil.
use crate::look::{self, ShaderFeatures};
use crate::rt_gi::{self, RtGi, RtTrace};
use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
use crate::scene::{ObjectKind, Vertex};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

const SIZE: (u32, u32) = (16, 16);
const DONOR: usize = 8 * 16 + 2; // Frame one, Hammersley offset (2, 8).
const RECEIVER: usize = 8 * 16 + 8;
const HALF: usize = 4 * 8 + 4;
const STRIPE: u64 = 8 * 256;

#[derive(Debug, PartialEq)]
struct Raw {
    atlas: [[f32; 4]; 64],
    gather: [[f32; 4]; 64],
    geometry: [[f32; 4]; 64],
    support: Option<[[f32; 2]; 64]>,
}

// The rear triangle hits the negative-Z probe rays, leaving positive-Z
// transport open. The two hemispheres have deliberately distinct chroma.
fn scene(ctx: &crate::GpuContext, vp: Mat4) -> RtScene {
    use wgpu::BufferUsages as U;
    let (d, q) = (&ctx.device, &ctx.queue);
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
    uniform[0..4].copy_from_slice(&[0., 1., 0., 0.]); // key direction
    uniform[7] = 1.; // exposure
    uniform[16..20].copy_from_slice(&[0.75, 0.125, 0.125, 0.]); // hemi_sky
    uniform[20..24].copy_from_slice(&[0.125, 0.125, 0.75, 0.]); // hemi_ground
    let inv = look::SAMPLE_INV_VP as usize / 4;
    uniform[inv..inv + 16].copy_from_slice(&vp.inverse().to_cols_array());
    let look_buf = upload(bytemuck::cast_slice(&uniform), U::UNIFORM);
    let vertices = [[-32., -32., -6.], [32., -32., -6.], [0., 32., -6.]]
        .map(|pos| Vertex { pos, normal: 0x7f0000, color: 0xffffff });
    let vb = upload(bytemuck::cast_slice(&vertices), U::STORAGE | U::BLAS_INPUT);
    let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2]), U::STORAGE | U::BLAS_INPUT);
    let mat = upload(&[0; 256], U::STORAGE);
    let scene = RtScene::new(d, q, RtSceneInit {
        vertex_buf: &vb, index_buf: &ib, material_buf: &mat, look_buf: &look_buf,
        kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
    });
    scene.add(RtKey::Cell(0, 0), vec![RtGeom {
        base_vertex: 0, first_index: 0, vertex_count: 3, index_count: 3,
        material: 0, kind: ObjectKind::Terrain as u32,
    }], Vec3::new(-32., -32., -6.), Vec3::new(32., 32., -6.));
    let mut enc = d.create_command_encoder(&Default::default());
    scene.update(&mut enc, Vec3::ZERO);
    q.submit([enc.finish()]);
    assert!(scene.live(), "a live hardware scene is required");
    scene
}

fn read(bytes: &[u8], guard: bool) -> Raw {
    let pixel = |stripe: usize, i: usize, size: usize| {
        let p = stripe * STRIPE as usize + (i / 8) * 256 + (i % 8) * size;
        &bytes[p..p + size]
    };
    let half = |stripe| std::array::from_fn(|i| {
        bytemuck::pod_read_unaligned::<[u16; 4]>(pixel(stripe, i, 8)).map(crate::scene_light::f16_to_f32)
    });
    Raw {
        atlas: half(0),
        gather: half(1),
        geometry: std::array::from_fn(|i| bytemuck::pod_read_unaligned(pixel(2, i, 16))),
        support: guard.then(|| std::array::from_fn(|i| bytemuck::pod_read_unaligned(pixel(3, i, 8)))),
    }
}

fn check(ctx: &crate::GpuContext, scene: &RtScene, vp: Mat4, guard: bool, isolated: bool) {
    use wgpu::{BindingResource::TextureView as T, TextureFormat as F, TextureUsages as U};
    let (d, q) = (&ctx.device, &ctx.queue);
    let gi = RtGi::new(d, q, scene);
    assert_eq!(gi.lumen_probe_visibility_active(), guard);
    assert_eq!(gi.lumen_isolated_gather_active(), isolated);
    let pass = gi.probes.as_ref().expect("production screen probes");
    let probes = pass.targets(d, SIZE);
    let gn = rt_gi::target(d, "packed normal", SIZE, F::Rgb10a2Unorm, U::COPY_DST);
    let depth = rt_gi::target(d, "plane", SIZE, crate::DEPTH_FORMAT, U::RENDER_ATTACHMENT);
    let output = |label, format| rt_gi::target(d, label, (8, 8), format, U::STORAGE_BINDING);
    let gather = output("GI sample", rt_gi::GI_FORMAT);
    let geometry = output("GI geometry", rt_gi::G_FORMAT);
    let support = guard.then(|| output("GI support", F::Rg32Float));
    let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
    let frame = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &gi.bgl_frame,
        entries: &[entry(0, gi.trace_buf.as_entire_binding()), entry(1, T(&depth)), entry(2, T(&gn))],
    });
    let mut entries = vec![entry(0, T(&probes.atlas)), entry(4, T(&gather)), entry(5, T(&geometry))];
    if let Some(view) = &support {
        entries.push(entry(13, T(view)));
    }
    let receiver = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &gi.bgl_trace, entries: &entries,
    });
    let readback = d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: 4 * STRIPE, mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut enc = d.create_command_encoder(&Default::default());
    let z = vp.project_point3(Vec3::new(0., 0., -2.)).z;
    assert!(z > 0. && z < 1.);
    drop(enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None, color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth, stencil_ops: None,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(z), store: wgpu::StoreOp::Store }),
        }),
        timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
    }));
    q.submit([enc.finish()]);
    let c = gi.config;
    let trace = RtTrace {
        cam: [0., 0., 0., 1.], fwd: [0., 0., -1., c.reach_m],
        cur_vp: vp.to_cols_array_2d(), prev_vp: vp.to_cols_array_2d(),
        prev_cam: [0.; 4], prev_fwd: [0., 0., -1., 0.],
        params: [c.origin_m, c.origin_per_m, c.hit_sky, c.max_frames],
        fade: [c.fade_start_m, c.fade_end_m, c.normal_power, c.plane_m],
        size: [8, 8, 16, 16],
        jitter: [0.5, 0.5, 0.0, 0.0],
    };
    q.write_buffer(&gi.trace_buf, 0, bytemuck::bytes_of(&trace));
    let draw = |tags: [u32; 256]| {
        let words = tags.map(|a| 512 | (512 << 10) | (1023 << 20) | (a << 30));
        q.write_texture(gn.texture().as_image_copy(), bytemuck::cast_slice(&words),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(64), rows_per_image: None },
            gn.texture().size());
        let mut enc = d.create_command_encoder(&Default::default());
        for (pipeline, outputs) in [(&pass.trace, &probes.trace), (&gi.trace, &receiver)] {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(pipeline);
            cp.set_bind_group(0, scene.bind_group(), &[]);
            cp.set_bind_group(1, &frame, &[]);
            cp.set_bind_group(2, outputs, &[]);
            cp.dispatch_workgroups(1, 1, 1);
        }
        for (i, view) in [&probes.atlas, &gather, &geometry].into_iter().chain(support.iter()).enumerate() {
            enc.copy_texture_to_buffer(view.texture().as_image_copy(), wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: (i as u64) * STRIPE, bytes_per_row: Some(256), rows_per_image: None,
                },
            }, view.texture().size());
        }
        q.submit([enc.finish()]);
        read(&crate::read_mapped(ctx, &readback).unwrap(), guard)
    };

    // A single unguarded fallback sample is exclusively red or blue.
    // Only a real angular integral on this plane has both lobes.
    let generic = draw([2; 256]);
    let person = draw([1; 256]);
    for i in 0..64 {
        let [r, g, b, open] = person.gather[i];
        assert!(person.gather[i].iter().all(|v| v.is_finite() && *v > 0.));
        assert!(r > 2. * g && b > 2. * g && open > 0.5, "unmixed GI at {i}: {:?}", person.gather[i]);
        assert!((person.geometry[i][3] - 2.).abs() < 1e-4);
        if let Some(mask) = &person.support {
            // Four replicated corners and all four full-rate owners.
            assert_eq!(mask[i], [15., 27.], "support at {i}");
        }
        assert_eq!(person.atlas[i], generic.atlas[i], "trace at {i}");
        assert_eq!(person.gather[i], generic.gather[i], "gather at {i}");
        assert_eq!(person.geometry[i], generic.geometry[i], "geometry at {i}");
    }
    assert_eq!(person.support, generic.support);
    let misses = person.atlas.iter().filter(|ray| ray[3] == 1.).count();
    let hits = person.atlas.iter().filter(|ray| ray[3] == 0.).count();
    assert!(misses > 0 && hits > 0 && hits + misses == 64, "need both hardware routes");
    for [r, g, b, open] in person.atlas {
        if open == 1. {
            assert!(g > 0. && (r > 2. * g || b > 2. * g));
        }
    }

    let mut tags = [1; 256];
    tags[RECEIVER + 1] = 0;
    let edge = draw(tags);
    assert_eq!(edge.atlas, person.atlas);
    assert_eq!(edge.gather, person.gather);
    if let Some(mask) = edge.support {
        assert_eq!(mask[HALF], [15., 25.], "empty subpixel must not borrow");
    }
    tags[RECEIVER] = 0;
    let hole = draw(tags);
    assert_eq!(hole.atlas, person.atlas);
    assert_eq!(hole.gather[HALF], [0.; 4]);
    assert_eq!(hole.geometry[HALF][3], -1.);
    assert_eq!(hole.gather[HALF - 1], person.gather[HALF - 1]);
    if let Some(mask) = hole.support {
        assert_eq!(mask[HALF], [0.; 2]);
    }

    // A person donor can serve a generic receiver and vice versa.
    for (donor, receiver) in [(1, 2), (2, 1)] {
        let mut tags = [receiver; 256];
        tags[DONOR] = donor;
        assert_eq!(draw(tags), generic, "mixed tags with donor {donor}");
    }

    // Reject only the donor. The valid receiver keeps the per-receiver
    // fallback, including the optional isolated sampler.
    let mut tags = [1; 256];
    tags[DONOR] = 0;
    let fallback = draw(tags);
    assert_eq!(fallback.atlas, [[0.; 4]; 64]);
    assert!(fallback.gather[HALF].iter().all(|v| v.is_finite() && *v > 0.));
    assert!((fallback.geometry[HALF][3] - 2.).abs() < 1e-4);
    if let Some(mask) = fallback.support {
        assert_eq!(mask[HALF], [0., 27.]);
    }
    let [r, g, b, _] = fallback.gather[HALF];
    if isolated {
        // Opposite azimuths span the sky and ground even without a donor.
        assert!(r > 2. * g && b > 2. * g, "isolated proposal mixture");
    } else {
        assert!((r > 2. * g) ^ (b > 2. * g), "one-ray negative control");
    }
    // Prime the same targets immediately before checking complete rejection.
    assert_eq!(draw([2; 256]), generic);
    let empty = draw([0; 256]);
    assert_eq!(empty.atlas, [[0.; 4]; 64]);
    assert_eq!(empty.gather, [[0.; 4]; 64]);
    assert!(empty.geometry.iter().all(|v| v[3] == -1.));
    if let Some(mask) = empty.support {
        assert_eq!(mask, [[0.; 2]; 64]);
    }
    eprintln!("GN visibility={guard} isolated={isolated} hits={hits} misses={misses} person={:?} fallback={:?}",
        person.gather[HALF], fallback.gather[HALF]);
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_person_tag_trace_and_gather_gpu() {
    let ctx = crate::rt_scene::test_context().expect("Lumen GN probe requires hardware ray queries");
    let vp = crate::camera::Camera::new(Vec3::ZERO, 0., 0., 1.).view_proj_rel();
    let run = || {
        let scene = scene(&ctx, vp);
        for (guard, isolated) in [(false, false), (true, false), (true, true)] {
            rt_gi::with_lumen_probe_visibility(guard, || {
                super::with_test_samples(isolated, || check(&ctx, &scene, vp, guard, isolated));
            });
        }
    };
    let f = ShaderFeatures { rt_gi: true, rt_refine: true, ..ShaderFeatures::NONE };
    look::with_shader_features(f, || {
        rt_gi::with_lumen_screen_probes(true, || {
            rt_gi::with_rt_screen_trace(false, || {
                rt_gi::with_lumen_screen_trace(false, || {
                    rt_gi::with_lumen_surface_cache(false, || rt_gi::with_lumen_radiosity(false, run))
                })
            })
        })
    });
}
