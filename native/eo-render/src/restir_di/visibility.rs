//! Reproject one clear frame across a newly blocking triangle. Supply the
//! receiver inputs and a one-lamp list. All three reservoir kernels, scene
//! queries, light evaluation and the pre-bilateral half output are native.

use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use wgpu::util::DeviceExt;

fn scene_source(check: bool) -> String {
    fixture_source(check, r#"
            let world = vec3f(2. * (f32(hp.x) - 1.), 0., 0.);
            return RdiSurface(world, vec3f(0.,1.,0.), distance(world, rdi.cam_pos_valid.xyz), .5, true);
        "#)
}

fn fixture_source(check: bool, surface: &str) -> String {
    let features = ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE };
    let mut src = with_shader_features(features, || visibility_source(check));
    for (name, body) in [
        ("rdi_light_count", "return arrayLength(&rt_local_lights);"),
        ("rdi_load_surface", surface),
    ] {
        let pos = src.find(&format!("fn {name}(")).unwrap();
        let start = pos + src[pos..].find('{').unwrap() + 1;
        let end = start + src[start..].find("\n}").unwrap();
        src.replace_range(start..end, body);
    }
    src
}

#[test]
fn final_visibility_requires_explicit_request_and_honors_last_override() {
    let [on, off] = FINAL_VISIBILITY_SWITCHES;
    let enabled = |args: &[&str]| final_requested(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert!(!enabled(&[]));
    assert!(!enabled(&["--restir-di", "--lumen"]));
    assert!(enabled(&[on]));
    assert!(enabled(&[off, on, "--rt-local-lights"]));
    assert!(!enabled(&[on, "--lumen", off]));
}

#[test]
fn final_visibility_permutations() {
    for check in [false, true] {
        let production = |base| {
            let features = ShaderFeatures { restir_di: true, ..base };
            with_shader_features(features, || visibility_source(check))
        };
        for src in [production(ShaderFeatures::NONE), production(ShaderFeatures::ALL), scene_source(check)] {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all(),
            ).validate(&module).unwrap();
        }
    }
}

#[test]
fn final_visibility_rechecks_same_light_after_blocker_enters_gpu() {
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    // The lamp is at (0,4,0). The three receivers at X=-2,0,2 and Y=0
    // cross Y=2 near X=-1,0,1. Only the center hits the triangle.
    let vertices = [[-0.4f32,2.,-0.5], [0.4,2.,-0.5], [0.,2.,0.5]];
    let vb = init(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::BLAS_INPUT);
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: 3,
        index_format: None, index_count: None, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
    let blas = d.create_blas(
        &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let [clear, blocked] = [10., 0.].map(|x| {
        let mut scene = d.create_tlas(&wgpu::CreateTlasDescriptor { label: None, max_instances: 1, flags, update_mode });
        scene[0] = Some(wgpu::TlasInstance::new(&blas, [1.,0.,0.,x, 0.,1.,0.,0., 0.,0.,1.,0.], 0, 0xff));
        scene
    });
    let entry = wgpu::BlasBuildEntry {
        blas: &blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12,
            index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
        }]),
    };
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::once(&entry), [&clear, &blocked].into_iter());
    ctx.queue.submit([enc.finish()]);

    let lamp = crate::sky::GpuLight {
        pos: [0.,4.,0.], intensity: 64., color: [1.,0.5,0.25], range: 12.,
        dir: [0.,-1.,0.], cos_inner: 0.8, cos_outer: 0.2, ..Default::default()
    };
    let lights = init(bytemuck::bytes_of(&lamp), wgpu::BufferUsages::STORAGE);
    // Orthographic projection onto the three texel centers. Zero spatial
    // neighbors forces center ownership, so a different lamp cannot rescue it.
    let vp = glam::Mat4::from_scale(Vec3::new(1. / 3., 1., 1.)).to_cols_array_2d();
    let uniforms = RestirUniform {
        cur_vp: vp, prev_vp: vp, cam_pos_valid: [0.,0.,4.,1.], size: [3,1,6,2],
        params: [1,M_INIT,MAX_TEMPORAL_M,0],
        tuning: [SPATIAL_RADIUS_PX,DEPTH_REL_TOL,NORMAL_DOT_MIN,NORMAL_BIAS_M],
    };
    let u = init(bytemuck::bytes_of(&uniforms), wgpu::BufferUsages::UNIFORM);

    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    let render = |check| {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("same lamp history"), source: wgpu::ShaderSource::Wgsl(scene_source(check).into()),
        });
        let [initial, temporal, spatial] = ["restir_initial", "restir_temporal", "restir_spatial"].map(|name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name), layout: None, module: &module, entry_point: Some(name),
                compilation_options: Default::default(), cache: None,
            })
        });
        let mut enc = d.create_command_encoder(&Default::default());
        let mut dispatch = |pipe: &wgpu::ComputePipeline, scene: Option<&wgpu::Tlas>, inputs: &[wgpu::BindGroupEntry<'_>]| {
            let bind = |index, entries: &[wgpu::BindGroupEntry<'_>]| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(index), entries,
            });
            let mut frame = vec![be(16, lights.as_entire_binding())];
            if let Some(scene) = scene {
                frame.push(be(1, scene.as_binding()));
            }
            let groups = [bind(0, &frame), bind(1, &[be(0, u.as_entire_binding())]), bind(2, inputs)];
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            for (i, bg) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, bg, &[]);
            }
            pass.dispatch_workgroups(1, 1, 1);
        };

        const BYTES: u64 = 3 * std::mem::size_of::<DiReservoir>() as u64;
        let [history, current, merged] = ["clear", "occluded", "temporal"].map(|label| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label), size: BYTES, mapped_at_creation: false,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
        });
        use wgpu::BindingResource::TextureView as T;
        let prev = make_tex(d, "previous", (3,1), SURF_FORMAT);
        let cur = make_tex(d, "current", (3,1), SURF_FORMAT);
        let raw = make_tex(d, "before bilateral", (3,1), RestirDi::FORMAT);
        dispatch(&initial, Some(&clear), &[be(2, history.as_entire_binding()), be(5, T(&prev))]);
        dispatch(&initial, Some(&blocked), &[be(2, current.as_entire_binding()), be(5, T(&cur))]);
        dispatch(&temporal, None, &[
            be(0, current.as_entire_binding()), be(1, history.as_entire_binding()),
            be(2, merged.as_entire_binding()), be(3, T(&cur)), be(4, T(&prev)),
        ]);
        dispatch(&spatial, Some(&blocked), &[be(0, merged.as_entire_binding()), be(3, T(&cur)), be(7, T(&raw))]);

        let dst = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: 256 + 3 * BYTES, mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        enc.copy_texture_to_buffer(
            raw.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &dst, layout: Default::default() },
            raw.texture().size(),
        );
        for (i, src) in [&history, &current, &merged].into_iter().enumerate() {
            enc.copy_buffer_to_buffer(src, 0, &dst, 256 + i as u64 * BYTES, BYTES);
        }
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &dst).unwrap();
        let [a,b,c] = [0,1,2].map(|i| {
            let start = 256 + i * BYTES as usize;
            bytemuck::pod_read_unaligned::<[DiReservoir; 3]>(&bytes[start..start + BYTES as usize])
        });
        assert!(a.iter().chain(&b).chain(&c).all(|r| r.light_idx == 0 && r.p_hat > 0.));
        assert!(a.iter().all(|r| r.w > 0.) && b[0].w > 0. && b[2].w > 0.);
        assert_eq!(b[1].w, 0., "current blocker missed");
        assert!(c[1].w > 0. && c[1].m == 2 * M_INIT, "same-light history was not reused");
        let rgb = bytemuck::pod_read_unaligned::<[[u16;4];3]>(&bytes[..24]);
        (rgb, bytes[256..].to_vec())
    };
    let (old, a) = render(false);
    let (fixed, b) = render(true);
    assert_eq!(a, b, "reservoirs changed before final visibility");
    for i in 0..3 {
        assert!(old[i].iter().all(|w| (1..0x7c00).contains(w)), "missing positive legacy control {i}");
        assert_eq!(old[i][3], fixed[i][3], "confidence changed");
        if i == 1 {
            assert_eq!(fixed[i][..3], [0;3], "blocked history leaked");
        } else {
            assert_eq!(old[i], fixed[i], "clear receiver changed");
        }
    }
    eprintln!("ReSTIR DI same-light visibility verified on {}", ctx.info.name);
}

#[test]
fn final_visibility_rechecks_same_index_spatial_neighbor_gpu() {
    // A single frame, no temporal pass. With three neighbors and radius 14,
    // all possible offsets from the central texel fit inside this stencil.
    // The receiver is a horizontal plane viewed from above.
    const SIDE: u32 = 33;
    const CENTER: u32 = SIDE / 2;
    const PIXELS: u64 = SIDE as u64 * SIDE as u64;
    const RES_BYTES: u64 = PIXELS * std::mem::size_of::<DiReservoir>() as u64;
    // Rgba16Float has eight bytes per pixel. Pad each row to 256 bytes.
    const ROW_BYTES: u32 = 512;
    const IMAGE_BYTES: u64 = ROW_BYTES as u64 * SIDE as u64;
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });

    // Occlude the center, while the finite blocker leaves the adjacent
    // same-plane receivers and the more distant disk samples clear.
    let vertices = [[-0.4f32,2.,-0.5], [0.4,2.,-0.5], [0.,2.,0.5]];
    let vb = init(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::BLAS_INPUT);
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3, vertex_count: 3,
        index_format: None, index_count: None, flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let flags = wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    let update_mode = wgpu::AccelerationStructureUpdateMode::Build;
    let blas = d.create_blas(
        &wgpu::CreateBlasDescriptor { label: None, flags, update_mode },
        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![size.clone()] },
    );
    let mut scene = d.create_tlas(&wgpu::CreateTlasDescriptor {
        label: None, max_instances: 1, flags, update_mode,
    });
    scene[0] = Some(wgpu::TlasInstance::new(
        &blas, [1.,0.,0.,0., 0.,1.,0.,0., 0.,0.,1.,0.], 0, 0xff,
    ));
    let entry = wgpu::BlasBuildEntry {
        blas: &blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size: &size, vertex_buffer: &vb, first_vertex: 0, vertex_stride: 12,
            index_buffer: None, first_index: None, transform_buffer: None, transform_buffer_offset: None,
        }]),
    };
    let mut enc = d.create_command_encoder(&Default::default());
    enc.build_acceleration_structures(std::iter::once(&entry), std::iter::once(&scene));
    ctx.queue.submit([enc.finish()]);

    let lamp = crate::sky::GpuLight {
        pos: [0.,4.,0.], intensity: 64., color: [1.,0.5,0.25], range: 12.,
        dir: [0.,-1.,0.], cos_inner: 0.8, cos_outer: 0.2, ..Default::default()
    };
    let lights = init(bytemuck::bytes_of(&lamp), wgpu::BufferUsages::STORAGE);
    // The nearly equal view distances of the overhead camera pass the
    // production spatial rejection threshold for this single flat plane.
    let identity = glam::Mat4::IDENTITY.to_cols_array_2d();
    let uniforms = RestirUniform {
        cur_vp: identity, prev_vp: identity, cam_pos_valid: [0.,100.,0.,0.],
        size: [SIDE,SIDE,2*SIDE,2*SIDE], params: [1,M_INIT,MAX_TEMPORAL_M,3],
        tuning: [SPATIAL_RADIUS_PX,DEPTH_REL_TOL,NORMAL_DOT_MIN,NORMAL_BIAS_M],
    };
    let u = init(bytemuck::bytes_of(&uniforms), wgpu::BufferUsages::UNIFORM);
    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }

    let render = |check| {
        let source = fixture_source(check, r#"
            let world = vec3f(.25 * (f32(hp.x) - 16.), 0., .25 * (f32(hp.y) - 16.));
            return RdiSurface(world, vec3f(0.,1.,0.), distance(world, rdi.cam_pos_valid.xyz), .5, true);
        "#);
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("same-index spatial"), source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let [initial, spatial] = ["restir_initial", "restir_spatial"].map(|name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name), layout: None, module: &shader, entry_point: Some(name),
                compilation_options: Default::default(), cache: None,
            })
        });
        let current = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("current visibility"), size: RES_BYTES, mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let surf = make_tex(d, "current", (SIDE,SIDE), SURF_FORMAT);
        let raw = make_tex(d, "spatial before bilateral", (SIDE,SIDE), RestirDi::FORMAT);
        let mut enc = d.create_command_encoder(&Default::default());
        let mut dispatch = |pipe: &wgpu::ComputePipeline, inputs: &[wgpu::BindGroupEntry<'_>]| {
            let bind = |index, entries: &[wgpu::BindGroupEntry<'_>]| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(index), entries,
            });
            let groups = [
                bind(0, &[be(16, lights.as_entire_binding()), be(1, scene.as_binding())]),
                bind(1, &[be(0, u.as_entire_binding())]),
                bind(2, inputs),
            ];
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            for (i, bg) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, bg, &[]);
            }
            pass.dispatch_workgroups(SIDE.div_ceil(8), SIDE.div_ceil(8), 1);
        };
        use wgpu::BindingResource::TextureView as T;
        dispatch(&initial, &[be(2, current.as_entire_binding()), be(5, T(&surf))]);
        dispatch(&spatial, &[be(0, current.as_entire_binding()), be(3, T(&surf)), be(7, T(&raw))]);

        let dst = d.create_buffer(&wgpu::BufferDescriptor {
            label: None, size: IMAGE_BYTES + RES_BYTES, mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        enc.copy_texture_to_buffer(
            raw.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &dst,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(ROW_BYTES), rows_per_image: Some(SIDE),
                },
            },
            raw.texture().size(),
        );
        enc.copy_buffer_to_buffer(&current, 0, &dst, IMAGE_BYTES, RES_BYTES);
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &dst).unwrap();
        let mut rgb = Vec::with_capacity(PIXELS as usize);
        for y in 0..SIDE {
            for x in 0..SIDE {
                let offset = (y * ROW_BYTES + x * 8) as usize;
                rgb.push(bytemuck::pod_read_unaligned::<[u16;4]>(&bytes[offset..offset + 8]));
            }
        }
        (rgb, bytes[IMAGE_BYTES as usize..].to_vec())
    };

    let (legacy, a) = render(false);
    let (corrected, b) = render(true);
    assert_eq!(a, b, "current visibility changed before spatial reuse");
    let reservoirs: Vec<DiReservoir> = a.chunks_exact(std::mem::size_of::<DiReservoir>())
        .map(bytemuck::pod_read_unaligned).collect();
    assert_eq!(reservoirs.len(), PIXELS as usize);
    let hidden = (CENTER * SIDE + CENTER) as usize;
    let clear = hidden + 6; // same plane, 1.5 m to the side of the blocked receiver
    let positive = |v: &[u16]| v.iter().all(|w| (1..0x7c00).contains(w));

    // Every selected candidate is the SAME light from the CURRENT initial
    // dispatch. A positive center in the legacy spatial output therefore
    // requires a neighbor, since its own unbiased weight is zero and no
    // history or temporal kernel was supplied anywhere.
    assert!(reservoirs.iter().all(|r| r.light_idx == 0 && r.p_hat > 0. && r.m == M_INIT));
    assert_eq!(reservoirs[hidden].w, 0., "current center missed its blocker");
    assert_eq!(reservoirs[hidden].weight_sum, 0.);
    assert!(reservoirs[clear].w > 0., "adjacent admitted plane missing");
    assert!(positive(&legacy[hidden]), "no same-index spatial reuse reached the blocked center");
    assert_eq!(corrected[hidden][..3], [0;3], "same-index spatial shadow leaked");
    assert!(positive(&legacy[clear]), "unlit adjacent control");
    assert_eq!(legacy[clear], corrected[clear], "clear control regressed");

    let mut leaking = 0;
    for (i, r) in reservoirs.iter().enumerate() {
        assert_eq!(legacy[i][3], corrected[i][3], "confidence changed at {i}");
        if r.w == 0. {
            assert_eq!(corrected[i][..3], [0;3], "blocked reservoir lit after recheck at {i}");
            leaking += usize::from(positive(&legacy[i][..3]));
        } else {
            assert!(r.w > 0.);
            assert_eq!(legacy[i], corrected[i], "clear receiver changed at {i}");
        }
    }
    assert!(leaking > 0);
    eprintln!("ReSTIR DI same-index spatial visibility verified at {leaking} blocked texels on {}", ctx.info.name);
}
