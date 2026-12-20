//! Device-only proof for plant shadow ownership. Keep the receiver, exposure,
//! wind phases and scene fixed across the CSM, VSM and ordinary controls.
use super::*;
use eo_render::look::{LookOptions, ShaderFeatures, with_shader_features};
use eo_render::props::{F_PLANT_CAST, F_WIND};
use eo_render::props_lib::{
    BIG_RES, GpuPropMesh, GpuPropModel, NONE, P_BIG, P_CUT, P_LEAF, PropVertex,
};
use lib2::vegetation_models::{V_GRASS, V_SHRUB, V_TREE};

#[path = "receiver_metrics.rs"]
mod metrics;

struct Sample {
    z: Vec<f32>,
    light: Vec<f32>,
}

fn sample(ctx: &GpuContext, r: &Renderer, cam: &Camera, time: f64, frames: usize) -> Sample {
    let d = &ctx.device;
    let size = wgpu::Extent3d {
        width: W,
        height: H,
        depth_or_array_layers: 1,
    };
    let depth = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("plant receiver mask"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: eo_render::DEPTH_FORMAT,
        usage: wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    r.props.get().unwrap().set_time(time);
    let view = depth.create_view(&Default::default());
    let rgb = frame_at_depth(ctx, r, cam, frames, &view);
    let scene = r.scene_depth(&view);
    let stored = scene.texture();
    assert_eq!(
        stored.size(),
        size,
        "the receiver mask must match the HDR pixels"
    );
    assert_eq!(stored.format(), eo_render::DEPTH_FORMAT);
    assert_eq!(stored.sample_count(), 1);
    assert!(stored.usage().contains(wgpu::TextureUsages::COPY_SRC));
    assert!(rgb.iter().all(|x| x.is_finite()));
    let light = rgb
        .chunks_exact(3)
        .map(|c| c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722)
        .collect();
    assert_eq!((W * 4) % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(W * H * 4),
        mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    let mut src = stored.as_image_copy();
    src.aspect = wgpu::TextureAspect::DepthOnly;
    encoder.copy_texture_to_buffer(
        src,
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(W * 4),
                rows_per_image: Some(H),
            },
        },
        size,
    );
    ctx.queue.submit([encoder.finish()]);
    let z: Vec<f32> = bytemuck::pod_collect_to_vec(&read_mapped(ctx, &buf).unwrap());
    assert_eq!(z.len(), (W * H) as usize);
    assert!(
        z.iter().all(|d| (0.0..=1.0).contains(d)),
        "invalid reversed depth"
    );
    Sample { z, light }
}

// One known quad over a real alpha-tested atlas cell. Only the unused
// fixture slot is changed. The tested tree, shrub and clump are unmodified.
const PROBE: u32 = V_SHRUB + 1;
fn atlas_plane(lib: &mut PropLibrary) {
    let mask = P_BIG | P_LEAF | P_CUT;
    let material = lib
        .materials
        .iter()
        .position(|m| m.flags & mask == mask && m.layer == 0)
        .unwrap() as u32;
    let base_vertex = lib.vertices.len() as i32;
    let first = lib.indices.len() as u32;
    for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 1.)] {
        lib.vertices.push(PropVertex {
            pos: [2. * x - 1., 2. * y, 0.],
            normal: [0, 0, 127, 0],
            uv: [0.752 + 0.246 * x, 0.248 - 0.246 * y].map(|v| (v * 65535.).round() as u16),
            color: [255; 4],
            material,
            pad: 0,
        });
    }
    lib.indices.extend([0, 1, 2, 0, 2, 3]);
    let id = lib.meshes.len() as u32;
    lib.meshes.push(GpuPropMesh {
        first,
        cut_first: first,
        cut_count: 6,
        base_vertex,
        ..Default::default()
    });
    lib.sources.push("fixture grass alpha".into());
    lib.models[PROBE as usize] = GpuPropModel {
        meshes: [id, id, id, NONE],
        center: [0., 1., 0.],
        radius: 1.5,
        lod: [9., 22., 0., 60.],
        cast: [0; 4],
    };
}

fn place(ctx: &GpuContext, r: &Renderer, model: u32, scale: f32) {
    let inst = inst_id(model, Vec3::ZERO, [scale; 3], 0);
    r.write(
        &ctx.queue,
        Target::PropInstances,
        0,
        bytemuck::bytes_of(&inst),
    );
    r.props.get().unwrap().set_high_water(1);
}

fn check_holes(ctx: &GpuContext, r: &Renderer, lib: &PropLibrary) {
    let props = r.props.get().unwrap();
    props.set_features(0);
    let cam = Camera::new(Vec3::new(0., 1., 3.), 0., 0., W as f32 / H as f32);
    place(ctx, r, PROBE, 1.);
    props.set_enabled(false);
    let clear = sample(ctx, r, &cam, 1., 2);
    props.set_enabled(true);
    let card = sample(ctx, r, &cam, 1., 3);
    let counts = props.stats_readback(ctx).unwrap();
    // The lower quarter looks into the slab, well in front of the wall.
    let floor = &clear.z[(3 * H / 4 * W) as usize..];
    let slab = floor.iter().filter(|&&z| z > 0.).count();
    let drawn = card.z.iter().filter(|&&z| z > 0.).count();
    let changed = clear
        .light
        .iter()
        .zip(&card.light)
        .filter(|(a, b)| (**a - **b).abs() > 0.002)
        .count();
    eprintln!(
        "atlas depth: slab={slab}/{} nonzero_after={drawn} camera_instances={} camera_triangles={} luminance_changes={changed}",
        floor.len(),
        counts[0],
        counts[1]
    );
    let half = H as f32 * 0.5 / (3. * (cam.fov_y_deg.to_radians() * 0.5).tan());
    let mut holes = 0;
    let mut leaks = 0;
    let mut hits = 0;
    let mut edges = 0;
    let res = BIG_RES as usize;
    let alpha = &lib.big_layers[0];
    for y in 0..H {
        let mut previous = None;
        for x in 0..W {
            let u = 0.5 + (x as f32 + 0.5 - W as f32 * 0.5) / (2. * half);
            let v = 0.5 + (y as f32 + 0.5 - H as f32 * 0.5) / (2. * half);
            if !(0.02..0.98).contains(&u) || !(0.02..0.98).contains(&v) {
                continue;
            }
            let i = (y * W + x) as usize;
            let covered = card.z[i] > clear.z[i];
            hits += usize::from(covered);
            edges += usize::from(previous.is_some_and(|p| p != covered));
            previous = Some(covered);
            // Ignore the antialiasing footprint. A fully transparent 9x9
            // source neighborhood must still reveal the exact backdrop.
            let [a, b] = [0.752 + 0.246 * u, 0.002 + 0.246 * v].map(|s| (s * res as f32) as usize);
            if (b - 4..=b + 4).all(|j| (a - 4..=a + 4).all(|i| alpha[4 * (j * res + i) + 3] == 0)) {
                holes += 1;
                leaks += usize::from(
                    card.z[i] != clear.z[i] || (card.light[i] - clear.light[i]).abs() > 0.002,
                );
            }
        }
    }
    eprintln!("grass atlas: {holes} holes, {leaks} leaks, {hits} covered, {edges} transitions");
    assert_eq!(
        slab,
        floor.len(),
        "missing background depth on the bare slab"
    );
    assert_eq!(
        (counts[0], counts[1]),
        (1, 2),
        "expected the single cutout quad"
    );
    assert!(holes > 300 && hits > 200 && edges > 100);
    assert_eq!(leaks, 0);
}

// Feedback describes the mesh bound at submission. Consuming a cold
// sample installs its indices for the next draw, never retroactively.
// Keep the original five A draws, but map each before the next update.
fn resident_a(
    ctx: &GpuContext,
    r: &Renderer,
    cam: &Camera,
    lib: &PropLibrary,
    model: u32,
    lane: usize,
) -> Sample {
    let props = r.props.get().unwrap();
    let [near, mid, _, close] = lib.models[model as usize].meshes;
    assert_eq!(close, NONE);
    let triangles = |id: u32| {
        let mesh = lib.meshes[id as usize];
        assert_eq!(mesh.glass_count, 0);
        assert_eq!(mesh.pad & 0x2000_0000, 0, "unexpected leaf repeats");
        (mesh.count + mesh.cut_count) / 3
    };
    let detail = triangles(near);
    let parent = triangles(mid);
    assert!(detail > 0 && parent > 0);
    if model == V_SHRUB {
        assert_ne!(parent, detail, "cannot distinguish shrub parent");
    }
    let start = props.foliage_diagnostics().unwrap();
    let floor = start["update_serial"].as_u64().unwrap();
    let uploaded = start["feedback"]["upload_bytes_total"]
        .as_u64()
        .unwrap_or(0);
    let mut previous = [0u32; 4];
    for draw in 1..=5 {
        let image = sample(ctx, r, cam, 1., 1);
        let counts = props.stats_readback(ctx).unwrap();
        let info = props.foliage_diagnostics().unwrap();
        let serial = floor + draw;
        let fb = &info["feedback"];
        eprintln!(
            "model={model} draw={draw} update={} counts={:?} detail={detail} parent={parent} feedback={fb}",
            info["update_serial"],
            &counts[..4],
        );
        assert_eq!(info["update_serial"], serial);
        assert_ne!(r.look.encoded_shadow_mask() & 1, 0);
        assert_eq!((counts[0], counts[2]), (1, 1));
        if draw > 1 {
            assert_eq!(fb["submitted_serial"], serial - 1);
            assert_eq!(fb["eye"], serde_json::json!(cam.eye.to_array()));
            assert_ne!(fb["refreshed_cascades"].as_u64().unwrap() & 1, 0);
            assert_eq!(fb["camera_instances"][lane], 1);
            assert_eq!(fb["c0_casters"][lane], 1);
            let cold = fb["camera_parent_fallback"][lane].as_u64().unwrap();
            assert!(cold <= 1);
            let issued = if cold == 1 {
                assert_eq!(draw, 2, "repeated fallback after synchronous upload");
                assert_eq!(fb["upload_bytes_total"], uploaded + u64::from(detail) * 12);
                parent
            } else {
                detail
            };
            assert_eq!(previous, [1, issued, 1, issued], "recorded camera/C0");
            assert_eq!(counts[..4], [1, detail, 1, detail], "current camera/C0");
        }
        if draw == 5 {
            return image;
        }
        previous.copy_from_slice(&counts[..4]);
    }
    unreachable!()
}

fn check_receivers(ctx: &GpuContext, paged: bool, virtual_maps: bool) {
    eo_render::rigid_vegetation::set_foliage_enabled(paged);
    let opts = LookOptions {
        virtual_shadow_maps: virtual_maps,
        ao: false,
        ..Default::default()
    };
    with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let (mut r, lib) = setup2_configured(ctx, false, atlas_plane);
        r.look.set_options(
            &ctx.device,
            LookOptions {
                sky: r.look.options.sky,
                ..opts
            },
        );
        r.look.set_time_of_day(15.);
        r.set_occlusion(false);
        // COPY_SRC alone cannot preserve a discarded depth attachment. The
        // fixture reads it even when no screen-space pass needs it.
        r.set_keep_depth(true);
        let [x, _, z] = r.look.frame().key_dir.map(|v| v as f32);
        let away = -Vec3::new(x, 0., z).normalize();
        let props = r.props.get().unwrap();
        assert_eq!(props.foliage_diagnostics().is_some(), paged);
        check_holes(ctx, &r, &lib);
        for (lane, model, height) in [(0usize, V_TREE, 4.5), (1, V_SHRUB, 2.2), (2, V_GRASS, 1.8)] {
            let source = lib.models[model as usize];
            let h = f32::from_bits(source.cast[3]);
            assert!(h.is_finite() && h > 0.);
            let eye = away * (height * 1.25) + Vec3::Y * (height * 1.6);
            let cam = Camera::new(eye, (-away.x).atan2(away.z), -1.08, W as f32 / H as f32);
            props.set_features(F_PLANT_CAST | F_WIND);
            place(ctx, &r, model, height / h);
            props.set_enabled(false);
            let base = sample(ctx, &r, &cam, 1., 3);
            let slab = base.z.iter().filter(|&&z| z > 0.).count();
            eprintln!("paged={paged} vsm={virtual_maps} model={model} bare_slab={slab}");
            assert!(slab > 1000, "missing bare receiver depth");
            props.set_enabled(true);
            let a = if paged {
                let a = resident_a(ctx, &r, &cam, &lib, model, lane);
                let visible =
                    a.z.iter()
                        .zip(&base.z)
                        .filter(|(z, ground)| z > ground)
                        .count();
                eprintln!("model={model} visible_depth_pixels={visible}");
                assert!(visible > 0, "resident plant did not cover the slab");
                a
            } else {
                sample(ctx, &r, &cam, 1., 5)
            };
            let (_, texel) = r.look.cascade_summary()[0];
            let threshold = lib2::plant_cast_h0(texel, r.look.frame().model.sun.altitude_deg);
            assert!(height > threshold && threshold > 0.);
            let casts = lane != 2 || paged;
            if lane == 2 {
                assert_eq!(source.cast[0], 0);
            }
            let counts = props.stats_readback(ctx).unwrap();
            assert_eq!(counts[0], 1);
            assert_eq!(counts[2], u32::from(casts));
            if paged {
                let info = props.foliage_diagnostics().unwrap();
                let fb = &info["feedback"];
                eprintln!("model={model} height={height} h0={threshold} {fb}");
                assert_eq!(fb["camera_instances"][lane], 1);
                assert_eq!(fb["c0_casters"][lane], 1);
                assert_eq!(fb["camera_parent_fallback"][lane], 0);
            }
            // One frame each: a delayed shadow cannot pass by settling.
            let b = sample(ctx, &r, &cam, 5., 1);
            let repeat = sample(ctx, &r, &cam, 1., 1);
            let st = r.virtual_shadow_stats();
            assert_eq!(st["active"], virtual_maps, "{st}");
            if virtual_maps {
                assert!(st["mapped"].as_u64().unwrap() > 0);
                assert_eq!(st["posed_redraws"], st["mapped"], "{st}");
            }
            props.set_features(F_PLANT_CAST);
            let still_a = sample(ctx, &r, &cam, 1., 2);
            let still_b = sample(ctx, &r, &cam, 5., 1);
            let stats = metrics::compare(
                [&base, &a, &b, &repeat, &still_a, &still_b]
                    .map(|f| (f.z.as_slice(), f.light.as_slice())),
            );
            eprintln!(
                "paged={paged} vsm={virtual_maps} model={model} counts={counts:?} ground={stats:?} maps={st}"
            );
            assert!(stats.shared > 1000);
            assert_eq!(stats.unrestored, 0);
            assert_eq!(stats.static_drift, 0);
            if casts {
                assert!(stats.darkened > 10 && stats.moved > 3, "{stats:?}");
            } else {
                // The ordinary clump uses its old card/table policy.
                assert_eq!(stats.darkened, 0);
                assert_eq!(stats.moved, 0);
            }
            if lane == 2 && paged {
                props.set_features(0);
                sample(ctx, &r, &cam, 1., 2);
                assert_eq!(props.stats_readback(ctx).unwrap()[2], 0);
                props.set_features(F_PLANT_CAST);
                place(ctx, &r, model, 0.5 * threshold / h);
                sample(ctx, &r, &cam, 1., 3);
                assert_eq!(
                    props.stats_readback(ctx).unwrap()[2],
                    0,
                    "sub-threshold clump cast"
                );
            }
        }
    });
}

#[test]
#[ignore = "requires exclusive device and isolated process-wide shader selection"]
fn nanite_foliage_ground_only_csm_vsm_and_rollback() {
    let ctx = ctx();
    check_receivers(&ctx, true, false);
    check_receivers(&ctx, true, true);
    check_receivers(&ctx, false, false);
}
