//! Read spatial RGB before the bilateral filter or compositor. Fixtures supply
//! only receivers and an uploaded list. Rank, tile cull, sampling, history,
//! spatial reuse and inline ray queries use the specialized production kernels.

use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::sky::GpuLight;
use wgpu::util::DeviceExt;

const WH: (u32, u32) = (32, 16);
const ROW: u32 = WH.0 * 8;
const RGB: u64 = ROW as u64 * WH.1 as u64;
const BANK: u64 = WH.0 as u64 * WH.1 as u64 * std::mem::size_of::<DiReservoir>() as u64;
const STEP: u64 = RGB + BANK * 2;

fn source() -> String {
    let features = ShaderFeatures { restir_di: true, ..ShaderFeatures::NONE };
    let mut src = with_shader_features(features, || specialized_source(true, true, true));
    for (name, body) in [
        // wgpu requires a nonempty binding. One unreachable record stands
        // for the removed roster. All nonempty cases include padding.
        ("rdi_light_count", "let n = arrayLength(&rt_local_lights); return select(n, 0u, n == 1u);"),
        ("rdi_load_surface", r#"
            let eye = rdi.cam_pos_valid.xyz;
            let near_lamp = eye.z >= 1. || (eye.z > 0. && (hp.x & 1) == 1);
            let p = vec3f(0., 0., select(0., 1., near_lamp));
            return RdiSurface(p, vec3f(0.,1.,0.), distance(p, eye), .5, true);
        "#),
    ] {
        let pos = src.find(&format!("fn {name}(")).unwrap();
        let start = pos + src[pos..].find('{').unwrap() + 1;
        let end = start + src[start..].find("\n}").unwrap();
        src.replace_range(start..end, body);
    }
    src
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Sequence,
    Dense,
    Doorway,
    Distribution,
    Seed,
    ControlSeed,
    Stable,
    ChangeRed,
    ChangeBlue,
    Swap,
    Reset,
}

struct Frame {
    case: Case,
    name: &'static str,
    lamps: Vec<GpuLight>,
    eye_z: f32,
    blocker: bool,
    tied: bool,
}

fn frames() -> Vec<Frame> {
    let lamp = |x, z, intensity, color| GpuLight {
        pos: [x, 4., z], intensity, color, range: 10., kind: 2,
        dir: [0., -1., 0.], cos_inner: 0.8, cos_outer: 0.2, ..Default::default()
    };
    let red = lamp(3., 0., 128., [1., 0., 0.]);
    let blue = lamp(-3., 0., 384., [0., 0., 1.]);
    let green = lamp(0., 3., 4096., [0., 1., 0.]);
    let weak = GpuLight { intensity: 0.25, ..blue };
    let axial = lamp(0., 0., 8192., [1., 0.75, 0.]);
    // The high-power red emitter reaches z=1 but not z=0. Both receivers
    // in a mixed tile share its AABB proposal, valid depths and normals.
    let edge = GpuLight { range: 4.6, ..lamp(0., 2.5, 16000., [1., 0., 0.]) };
    let back = GpuLight { dir: [0., 1., 0.], ..axial };
    let short = GpuLight { range: 1., ..axial };
    let cut = |name, mut lamps: Vec<GpuLight>, eye_z, blocker| {
        // Sixteen range overlaps before cone rejection except when the
        // edge light misses. One additional light always misses.
        lamps.resize(TILE_EXACT_MAX as usize, back);
        lamps.push(short);
        Frame { case: Case::Sequence, name, lamps, eye_z, blocker, tied: false }
    };
    let mut frames = vec![
        cut("three clear, fresh", vec![red, green, blue], 0., false),
        cut("strong prior", vec![red, green, edge, blue], 1., false),
        cut("same ranks, new support", vec![red, green, edge, blue], 0.5, false),
        cut("reordered support", vec![blue, edge, green, red], 0.5, false),
        cut("retired edge", vec![blue, green, red], 0.5, false),
        cut("two clear", vec![red, blue], 0.5, false),
        cut("one clear", vec![weak], 0.5, false),
        cut("bright plus weak", vec![axial, weak], 0.5, false),
        cut("bright blocked, weak visible", vec![axial, weak], 0.5, true),
        cut("blocked after permutation", vec![weak, axial], 0.5, true),
        cut("only bright, blocked", vec![axial], 0.5, true),
        cut("bright revealed", vec![axial], 0.5, false),
        cut("no positive", vec![], 0.5, false),
    ];
    // Tile count and roster count deliberately differ. Equal red lights
    // at ±3 have identical irradiance at both receivers. Unsigned ABI
    // words rank all x=0 records first, then +3 and finally -3. At 65+
    // overlaps BOTH tied lamps are beyond a truncated 64-rank prefix.
    let opposite = GpuLight { pos: [-3., 4., 0.], ..red };
    for n in [17, 64, 65, 129] {
        for (name, pair, tied) in [
            ("tie", [opposite, red], true),
            ("blocked bright", [weak, axial], false),
        ] {
            let mut lamps = vec![back; n - pair.len()];
            lamps.push(short);
            lamps.extend(pair);
            for _ in 0..2 {
                frames.push(Frame { case: Case::Sequence, name, lamps: lamps.clone(), eye_z: 0.5, blocker: !tied, tied });
                lamps.reverse();
            }
        }
    }
    // Reverse the earlier blocked-leader case. The z=3 green light
    // clears the triangle and dominates. Its only residual is axial red.
    let small = lamp(0., 0., 128., [1., 0., 0.]);
    frames.extend([
        cut("residual lit", vec![green, small], 0.5, false),
        cut("residual hidden", vec![green, small], 0.5, true),
        cut("residual revealed", vec![green, small], 0.5, false),
    ]);

    // Equal radiant power and distance, unequal Y. A uniform residual
    // selector or one stuck on a colour cannot satisfy this distribution.
    let blue = GpuLight { intensity: red.intensity, ..blue };
    for _ in 0..8 {
        frames.push(Frame { case: Case::Distribution,
            ..cut("skewed fresh", vec![red, green, blue], 0., false) });
    }

    // All pairs replay identical seeds and a single previous texel.
    // Tilting one emitter changes its payload and places it just inside
    // the cone's penumbra. Swapping sides changes both ranked payloads,
    // preserving each colour's irradiance.
    let tilt = [0., -0.96, 0.28];
    for (case, a, b) in [
        (Case::Stable, red, blue),
        (Case::ChangeRed, GpuLight { dir: tilt, ..red }, blue),
        (Case::ChangeBlue, red, GpuLight { dir: tilt, ..blue }),
        (Case::Swap, GpuLight { pos: blue.pos, ..red }, GpuLight { pos: red.pos, ..blue }),
        (Case::Reset, red, blue),
    ] {
        // A tilt changes the proposal probabilities, even before reuse.
        // Pair each changed cone with an unchanged replay at that same
        // angle. Restore the straight control for the swap and reset.
        if matches!(case, Case::ChangeRed | Case::ChangeBlue | Case::Swap) {
            let (left, right) = if case == Case::Swap { (red, blue) } else { (a, b) };
            frames.push(Frame { case: Case::ControlSeed,
                ..cut("seed matched beam", vec![left, green, right], 0., false) });
            frames.push(Frame { case: Case::Stable,
                ..cut("stable matched beam", vec![right, green, left], 0., false) });
        }
        frames.push(Frame { case: Case::Seed,
            ..cut("seed previous", vec![red, green, blue], 0., false) });
        frames.push(Frame { case,
            ..cut("replay permutation", vec![b, green, a], 0., false) });
    }
    // Both lamps see the same cosine. At z=1 the signal is just outside
    // its flat core, while the broad roof beacon is still at full power.
    let beacon = GpuLight { cos_outer: -0.35, ..red };
    frames.push(cut("authored signal cone", vec![red], 0.5, false));
    frames.push(cut("broad roof beacon", vec![beacon], 0.5, false));

    // Every cone reaches every receiver. Identical distance and power
    // put the whole set in one brightness bin, forcing the roster path.
    // Keep green dominant even at capacity. A truncated prefix cannot
    // account for all the red and blue energy, in either upload order.
    for n in [65, 129, 1023] {
        let mut lamps = vec![GpuLight { intensity: red.intensity, ..green }];
        for j in 1..n {
            let mut side = if j % 2 == 0 { red } else { blue };
            side.color = side.color.map(|c| c / 512.);
            lamps.push(side);
        }
        lamps.push(short);
        for _ in 0..2 {
            frames.push(Frame { case: Case::Dense, name: "all contributing", lamps: lamps.clone(),
                eye_z: 0., blocker: false, tied: false });
            lamps.reverse();
        }
    }
    // A single bright green lamp fits the leading bin. The other 64
    // all tie in a dimmer bin. Keeping just the brightest bin would
    // erase the entire red residual, even though all 65 lights reach
    // every receiver. Check the same analytic RGB in both upload orders.
    let mut mixed = vec![GpuLight { intensity: 4., ..red }; 64];
    mixed.extend([green, short]);
    for _ in 0..2 {
        frames.push(Frame { case: Case::Dense, name: "mixed power overflow", lamps: mixed.clone(),
            eye_z: 0., blocker: false, tied: false });
        mixed.reverse();
    }
    // The same emitter moves left to right across the fixed triangle at
    // half distance. The middle pair must be black on the first frame.
    // Then switch emitters, turn the supply off, remove it and restore it.
    let restored = lamp(3., 0., 96., [0., 0., 1.]);
    for lights in [
        vec![blue], vec![blue],
        vec![lamp(0., 0., 128., [0., 0., 1.])],
        vec![lamp(0., 0., 128., [0., 0., 1.])],
        vec![red], vec![red],
        vec![restored], vec![GpuLight { intensity: 0., ..restored }],
        vec![], vec![restored], vec![restored],
    ] {
        let removed = lights.is_empty();
        frames.push(Frame { case: Case::Doorway, ..cut("moving past occluder", lights, 0., true) });
        if removed {
            frames.push(Frame { case: Case::Doorway, lamps: vec![short], ..cut("empty roster", vec![], 0., true) });
        }
    }
    frames
}

// Closed-form spot irradiance, calculated independently in f64.
// At y=2 the axial rays cross the inside of the triangle, the side rays
// have |x| > 1 and the remaining lamps are beyond its z=1 edge.
fn expected(frame: &Frame, x: usize) -> (usize, [f64; 3]) {
    let z = if frame.eye_z == 1. || (frame.eye_z == 0.5 && x % 2 == 1) { 1. } else { 0. };
    let mut positive = 0;
    let mut rgb = [0.; 3];
    for li in &frame.lamps {
        let [lx, ly, lz] = li.pos.map(f64::from);
        let dist = (lx * lx + ly * ly + (lz - z).powi(2)).sqrt();
        let range = f64::from(li.range);
        let cosine = ly / dist;
        assert!(cosine > 0.65);
        if dist >= range || li.dir[1] > 0. || li.intensity <= 0. { continue; }
        // Kind 2 signals use the authored cone. A negative outer cosine
        // selects the roof beacon's broader lobe. The surface cosine and
        // the emitter's direction cosine differ for a tilted signal.
        assert_eq!(li.kind, 2);
        let [dx, dy, dz] = li.dir.map(f64::from);
        let axis = (-lx * dx - ly * dy + (z - lz) * dz) / dist;
        let (outer, inner) = if li.cos_outer < 0. {
            (-0.35, 0.65)
        } else {
            (f64::from(li.cos_outer), f64::from(li.cos_inner))
        };
        let t = ((axis - outer) / (inner - outer)).clamp(0., 1.);
        let cone = t * t * (3. - 2. * t);
        positive += 1;
        if frame.blocker && lx == 0. && lz == 0. { continue; }
        let gain = f64::from(li.intensity) * cosine * cone * (1. - (dist / range).powi(4)).powi(2)
            / dist.powi(2);
        for (out, color) in rgb.iter_mut().zip(li.color) {
            *out += gain * f64::from(color);
        }
    }
    (positive, rgb)
}

fn verify(frames: &[Frame], data: &[u8]) {
    // Including a possible FP16 truncation, very slightly above one ulp
    // at the start of a binade. An absent channel must stay exactly zero.
    let close = |a: f64, b: f64| (a - b).abs() <= 0.0011 * b;
    let mut seen = [false; 3];
    let mut red_draws = [0usize; 2];
    let mut samples = 0usize;
    let mut previous_center = None;
    let mut original_center = None;
    let mut stable_draws = Vec::new();
    let mut stable_changes = Vec::new();
    let mut repeated = [0usize; 4];
    let mut residual = [false; 2];
    assert_eq!(data.len(), frames.len() * STEP as usize);
    for (i, (frame, block)) in frames.iter().zip(data.chunks_exact(STEP as usize)).enumerate() {
        let name = frame.name;
        let admitted = frame.lamps.len() - 1;
        let (colors, reservoirs) = block.split_at(RGB as usize);
        let record = |bank: usize, pixel: usize| {
            let size = std::mem::size_of::<DiReservoir>();
            let start = bank * BANK as usize + pixel * size;
            bytemuck::pod_read_unaligned::<DiReservoir>(&reservoirs[start..start + size])
        };
        if frame.case == Case::Stable {
            stable_changes.clear();
            stable_draws.clear();
        }
        if matches!(frame.case, Case::Seed | Case::ControlSeed) {
            // prev_vp is identity, all z=0 receivers project to (0.5, 0.5).
            let centre = ((WH.1 / 2) * WH.0 + WH.0 / 2) as usize;
            let v = record(1, centre);
            assert_eq!(v, record(0, centre));
            if frame.case == Case::Seed {
                if let Some(before) = original_center { assert_eq!(v, before); }
                original_center = Some(v);
            }
            previous_center = Some(v);
        }
        for (p, rgba) in colors.chunks_exact(8).enumerate() {
            let [r,g,b,a] = bytemuck::pod_read_unaligned::<[u16; 4]>(rgba)
                .map(crate::scene_light::f16_to_f32).map(f64::from);
            assert!([r,g,b,a].iter().all(|v| v.is_finite() && *v >= 0.) && a <= 1.,
                "{name} pixel {p}: invalid RGBA {:?}", [r,g,b,a]);
            let (positive, truth) = expected(frame, p % WH.0 as usize);
            if frame.case == Case::Dense { assert_eq!(positive, admitted); }
            if frame.tied {
                assert_eq!(positive, 2);
                for (pass, bank) in reservoirs.chunks_exact(BANK as usize).enumerate() {
                    let size = std::mem::size_of::<DiReservoir>();
                    let v = bytemuck::pod_read_unaligned::<DiReservoir>(&bank[p*size..(p+1)*size]);
                    assert!(v.m > 0 && v.w == (admitted - 1) as f32
                        && v.light_idx == admitted as u32 && v.p_hat > 0. && v.weight_sum == v.p_hat,
                        "tie {admitted} frame {i} stage {pass} pixel {p}: {v:?}");
                }
            }
            if positive <= 2 {
                seen[positive] = true;
                assert!([r,g,b].into_iter().zip(truth).all(|(v,t)| close(v,t)),
                    "{name} {admitted} frame {i} pixel {p}: {:?} != {truth:?}", [r,g,b]);
                continue;
            }
            // Only the dominant lamp is green. In this all-clear case
            // its RGB contribution must survive every residual draw.
            let [tr,tg,tb] = truth;
            let bound = 0.2126 * tr + 0.0722 * tb;
            let mass = 0.2126 * r + 0.0722 * b;
            assert!(0.7152 * tg > bound && close(g, tg),
                "{name} pixel {p}: dominant {g}, expected {tg}");
            assert!(mass <= bound * 1.0011,
                "{name} pixel {p}: residual {mass} exceeds present mass {bound}");
            // Every fixture with three or more contributors is clear.
            // The residual must carry *all* current Y across the changing
            // support boundary too, regardless of the selected colour.
            assert!(!frame.blocker && close(mass, bound) && ((r > 0.) != (b > 0.)),
                "{name} frame {i} pixel {p}: residual {mass}, expected {bound}, RGB {:?}", [r,g,b]);
            let fresh = record(0, p);
            let temporal = record(1, p);
            for v in [fresh, temporal] {
                assert!(v.m > 0 && v.p_hat > 0. && close(f64::from(v.weight_sum), bound)
                    && v.light_idx != v.w as u32 && (v.light_idx as usize) < frame.lamps.len(),
                    "{name} frame {i} pixel {p}: invalid or stale residual {v:?}");
            }
            match frame.case {
                Case::Distribution => {
                    // 17 submitted including the short light. Only the
                    // ±3 lamps have nonzero x; positive x ranks first.
                    assert_eq!(fresh, temporal);
                    assert!(matches!(fresh.light_idx, 15 | 16));
                    red_draws[0] += usize::from(fresh.light_idx == 15);
                    red_draws[1] += usize::from(r > 0.);
                    samples += 1;
                }
                Case::Stable => {
                    stable_draws.push(fresh);
                    let donor = previous_center.expect("seed before positive control");
                    if temporal.light_idx != fresh.light_idx {
                        assert_eq!(temporal.light_idx, donor.light_idx);
                        assert!(temporal.m > fresh.m);
                        stable_changes.push((p, fresh.light_idx, donor.light_idx));
                    }
                }
                Case::ChangeRed | Case::ChangeBlue | Case::Swap | Case::Reset => {
                    // The previous leader is unchanged. Any transition
                    // between residual ranks now involves a changed endpoint
                    // (or an explicit cut). M records proposals, not accepts.
                    if frame.case != Case::Swap {
                        assert_eq!(fresh, stable_draws[p], "unpaired fresh draw at {p}");
                    }
                    assert_eq!(fresh.light_idx, temporal.light_idx, "{:?} pixel {p}", frame.case);
                    assert_eq!(fresh.p_hat, temporal.p_hat);
                    if frame.case == Case::Reset { assert_eq!(fresh, temporal); }
                }
                Case::Seed | Case::ControlSeed | Case::Dense => assert_eq!(fresh, temporal),
                Case::Sequence | Case::Doorway => {}
            }
            if i == 0 {
                // No prior and identical receiver support. A reservoir
                // estimates the whole remainder from one of two emitters.
                assert!(close(mass, bound) && ((r > 0.) != (b > 0.)),
                    "{name} pixel {p}: {:?} expected one residual of mass {bound}", [r,g,b]);
                residual[0] |= r > 0.;
                residual[1] |= b > 0.;
            }
        }
        if frame.case == Case::Stable {
            assert!(!stable_changes.is_empty(), "no donor challenge for {name}");
        }
        let negative = match frame.case {
            Case::ChangeRed => Some(0),
            Case::ChangeBlue => Some(1),
            Case::Swap => Some(2),
            Case::Reset => Some(3),
            _ => None,
        };
        if let Some(k) = negative {
            for &(p, old, new) in &stable_changes {
                let x = record(0, p).light_idx;
                let donor = previous_center.unwrap().light_idx;
                // Swapping colours between ranks changes the fresh random
                // threshold; unchanged proposals provide the paired control.
                if frame.case == Case::Swap && x != old { continue; }
                assert_eq!((x, donor), (old, new));
                repeated[k] += 1;
            }
        }
    }
    assert!(!stable_changes.is_empty() && repeated.iter().all(|&n| n > 0),
        "missing paired temporal challenge: stable={} negatives={repeated:?}", stable_changes.len());
    assert_eq!(samples, 8 * WH.0 as usize * WH.1 as usize);
    let expected_red = 0.2126 / (0.2126 + 0.0722);
    let n = samples as f64;
    let sigma = (expected_red * (1. - expected_red) / n).sqrt();
    for (stage, count) in red_draws.into_iter().enumerate() {
        let p = count as f64 / n;
        // Deterministic regression bounds, not a statistical confidence
        // claim. Allow shared spatial donors wider dispersion than fresh
        // draws. Both envelopes exclude uniform sampling by a wide margin.
        let margin = [6., 12.][stage] * sigma;
        assert!((p - expected_red).abs() < margin,
            "stage {stage}: red {count}/{samples}, expected {expected_red} ± {margin}");
        eprintln!("stage {stage}: red {count}/{samples}, blue {}, indicator variance {}",
            samples - count, p * (1. - p));
    }
    eprintln!("positive temporal swaps {}, repeated negatives {repeated:?}", stable_changes.len());
    assert_eq!(seen, [true; 3]);
    assert_eq!(residual, [true; 2], "a residual emitter was never sampled");
}

#[test]
#[ignore = "requires a native inline ray-query GPU"]
fn split_direct_spatial_rgb_and_current_support_gpu() {
    let ctx = crate::rt_scene::test_context().expect("a ray-query GPU adapter is required");
    let d = &ctx.device;
    let init = |contents: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None, contents, usage,
    });
    let buf = |size, usage| d.create_buffer(&wgpu::BufferDescriptor {
        label: None, size, usage, mapped_at_creation: false,
    });
    let vertices = [[-0.5f32,2.,-1.], [0.5,2.,-1.], [0.,2.,1.]];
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

    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("split direct fixture"), source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    let [rank, initial, temporal, spatial] =
        ["restir_order", "restir_initial", "restir_temporal", "restir_spatial"].map(|name| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name), layout: None, module: &module, entry_point: Some(name),
                compilation_options: Default::default(), cache: None,
            })
        });
    let filter = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("doorway bilateral"), layout: None, module: &module,
        entry_point: Some("restir_bilateral"), compilation_options: Default::default(), cache: None,
    });
    let cuts = frames();
    let moving = cuts.iter().filter(|f| f.case == Case::Doorway).count();
    let filtered = make_tex(d, "doorway filtered", WH, RestirDi::FORMAT);
    let filtered_read = buf(RGB * moving as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let mut sample = 0;
    let dst = buf(STEP * cuts.len() as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let order = buf(ORDER_BUFFER_BYTES, wgpu::BufferUsages::STORAGE);
    let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let fresh = buf(BANK, storage);
    let hist = [buf(BANK, storage), buf(BANK, storage)];
    let surf = ["surface0", "surface1"].map(|label| make_tex(d, label, WH, SURF_FORMAT));
    let raw = make_tex(d, "pre-bilateral", WH, RestirDi::FORMAT);
    fn be(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource }
    }
    use wgpu::BindingResource::TextureView as T;
    let mut enc = d.create_command_encoder(&Default::default());
    for (i, frame) in cuts.iter().enumerate() {
        let cur = i % 2;
        let prev = 1 - cur;
        let lights = init(bytemuck::cast_slice(&frame.lamps), wgpu::BufferUsages::STORAGE);
        // Both receivers project to the previous frame's center. Their
        // depths differ by less than the production reprojection guard.
        let vp = glam::Mat4::IDENTITY.to_cols_array_2d();
        let (seed, history) = match frame.case {
            Case::Sequence | Case::Doorway => (i as u32, i > 0),
            Case::Distribution | Case::Dense => (1000 + i as u32, false),
            Case::Seed | Case::ControlSeed => (2000, false),
            Case::Reset => (2001, false),
            Case::Stable | Case::ChangeRed | Case::ChangeBlue | Case::Swap => (2001, true),
        };
        let params = RestirUniform {
            cur_vp: vp, prev_vp: vp, cam_pos_valid: [0.,4.,frame.eye_z, if history { 1. } else { 0. }],
            size: [WH.0,WH.1,2 * WH.0,2 * WH.1],
            params: [seed, M_INIT, MAX_TEMPORAL_M, SPATIAL_NEIGHBORS],
            tuning: [SPATIAL_RADIUS_PX, DEPTH_REL_TOL, NORMAL_DOT_MIN, NORMAL_BIAS_M],
        };
        let u = init(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
        let scene = if frame.blocker { &blocked } else { &clear };
        let mut run = |pipe: &wgpu::ComputePipeline, trace, inputs: &[wgpu::BindGroupEntry<'_>]| {
            let bind = |index, entries: &[wgpu::BindGroupEntry<'_>]| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipe.get_bind_group_layout(index), entries,
            });
            let mut resources = vec![be(16, lights.as_entire_binding())];
            if trace { resources.push(be(1, scene.as_binding())); }
            let g0 = bind(0, &resources);
            let g1 = bind(1, &[be(0, u.as_entire_binding()), be(5, order.as_entire_binding())]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &g0, &[]);
            pass.set_bind_group(1, &g1, &[]);
            if inputs.is_empty() {
                pass.dispatch_workgroups(16, 1, 1);
            } else {
                let g2 = bind(2, inputs);
                pass.set_bind_group(2, &g2, &[]);
                pass.dispatch_workgroups(WH.0.div_ceil(8), WH.1.div_ceil(8), 1);
            }
        };
        run(&rank, false, &[]);
        run(&initial, true, &[be(2, fresh.as_entire_binding()), be(5, T(&surf[cur]))]);
        run(&temporal, false, &[
            be(0, fresh.as_entire_binding()), be(1, hist[prev].as_entire_binding()),
            be(2, hist[cur].as_entire_binding()), be(3, T(&surf[cur])), be(4, T(&surf[prev])),
        ]);
        run(&spatial, true, &[
            be(0, hist[cur].as_entire_binding()), be(1, fresh.as_entire_binding()),
            be(3, T(&surf[cur])), be(7, T(&raw)),
        ]);
        enc.copy_texture_to_buffer(
            raw.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &dst,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: STEP * i as u64, bytes_per_row: Some(ROW), rows_per_image: None,
                },
            },
            raw.texture().size(),
        );
        if frame.case == Case::Doorway {
            let group = |index, entries: &[wgpu::BindGroupEntry<'_>]| d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &filter.get_bind_group_layout(index), entries,
            });
            let roster = group(0, &[be(16, lights.as_entire_binding())]);
            let params = group(1, &[be(0, u.as_entire_binding())]);
            let images = group(2, &[be(3, T(&surf[cur])), be(6, T(&raw)), be(7, T(&filtered))]);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&filter);
                pass.set_bind_group(0, &roster, &[]);
                pass.set_bind_group(1, &params, &[]);
                pass.set_bind_group(2, &images, &[]);
                pass.dispatch_workgroups(WH.0.div_ceil(8), WH.1.div_ceil(8), 1);
            }
            enc.copy_texture_to_buffer(
                filtered.texture().as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &filtered_read,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: RGB * sample, bytes_per_row: Some(ROW), rows_per_image: None,
                    },
                },
                filtered.texture().size(),
            );
            sample += 1;
        }
        let at = STEP * i as u64 + RGB;
        enc.copy_buffer_to_buffer(&fresh, 0, &dst, at, BANK);
        enc.copy_buffer_to_buffer(&hist[cur], 0, &dst, at + BANK, BANK);
    }
    ctx.queue.submit([enc.finish()]);
    verify(&cuts, &crate::read_mapped(&ctx, &dst).unwrap());
    let data = crate::read_mapped(&ctx, &filtered_read).unwrap();
    let images: Vec<_> = data.chunks_exact(RGB as usize).collect();
    assert_eq!(images.len(), 12);
    let mut peak_error = 0f64;
    for (i, (image, frame)) in images.iter().zip(cuts.iter().filter(|f| f.case == Case::Doorway)).enumerate() {
        let (_, rgb) = expected(frame, 0);
        for (p, pixel) in image.chunks_exact(8).enumerate() {
            let actual = bytemuck::pod_read_unaligned::<[u16; 4]>(pixel)
                .map(crate::scene_light::f16_to_f32).map(f64::from);
            if frame.name == "empty roster" {
                assert_eq!(actual, [0., 0., 0., 1.], "empty roster pixel {p}");
            }
            for (got, target) in actual.into_iter().zip(rgb) {
                if target == 0. {
                    assert_eq!(got, 0., "history leak frame {i} pixel {p}");
                } else {
                    let error = (got / target - 1.).abs();
                    assert!(error <= 0.0011, "doorway frame {i} pixel {p}: {got} != {target}");
                    peak_error = peak_error.max(error);
                }
            }
        }
    }
    for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 10), (10, 11)] {
        assert_eq!(images[a], images[b], "filtered replay drifted between {a} and {b}");
    }
    eprintln!("12 filtered lamp frames, peak relative error {peak_error:.6}, zero stale RGB in dark channels");
}
