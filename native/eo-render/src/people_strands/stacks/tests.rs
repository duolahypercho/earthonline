//! The scalp drawn by stacks against the ordered draw, byte for byte, with the real shaders.
use super::super::core_skip_tests::{HEAD, Rig, SIZE};
use super::super::*;
use super::*;
use crate::people_hero::f32_to_f16_bits;
use crate::{GpuContext, GpuOptions, read_mapped};
use glam::Vec3;

/// As many curves as the pinned groom.
pub(in crate::people_strands) const CURVES: usize = 111_789;

mod curve_tiles;
mod replay;

struct Random(u64);

impl Random {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Log-uniform over `2^low .. 2^high`, zero now and then.
    fn wide(&mut self, low: f32, high: f32) -> f32 {
        if self.next() < 0.02 { 0.0 } else { (low + (high - low) * self.next()).exp2() }
    }
}

/// Short curls over the upper part of a head, as dense as the pinned groom.
pub(in crate::people_strands) fn scalp(curves: usize) -> StrandGroomInput {
    let mut rng = Random(3);
    let mut strands = Vec::with_capacity(curves);
    let mut control_verts = Vec::with_capacity(curves * 16);
    for _ in 0..curves {
        let y = 1.0 - 1.2 * rng.next();
        let (sin, cos) = (std::f32::consts::TAU * rng.next()).sin_cos();
        let s = (1.0 - y * y).max(0.0).sqrt();
        let n = Vec3::new(s * cos, y, s * sin);
        let t = n.cross(Vec3::new(rng.next() - 0.5, rng.next() - 0.5, rng.next() - 0.5)).normalize_or(Vec3::X);
        let mut p = n * 0.095;
        let mut dir = (n * 0.6 + t * 0.8).normalize();
        let step = 0.012 / 15.0 * (0.7 + 0.6 * rng.next());
        for k in 0..16 {
            control_verts.push([p.x, p.y, p.z, 0.045 * (1.0 - 0.03 * k as f32)]);
            dir = (dir - n * 0.06 + t * 0.03).normalize();
            p += dir * step;
        }
        let seed = (rng.next() * 65_535.0) as u32 * 65_537;
        strands.push(EoHairStrand { bary_u: 1.0, root_radius: 0.000_045, tip_radius: 0.000_025, stiffness: 1.0, clump_seed_mel: seed, ..Default::default() });
    }
    StrandGroomInput { kind: STRAND_KIND_SCALP, flags: 3, verts_per_strand: 16, default_color_lin: [0.05, 0.04, 0.03], strands, control_verts }
}

/// The picture under the hair: no two pixels alike.
fn noise() -> Vec<u8> {
    let mut rng = Random(11);
    let mut out = Vec::with_capacity((SIZE.0 * SIZE.1 * 8) as usize);
    for _ in 0..SIZE.0 * SIZE.1 {
        for value in [rng.wide(-14.0, 5.0), rng.wide(-14.0, 5.0), rng.wide(-14.0, 5.0), 100.0 * rng.next()] {
            out.extend_from_slice(&f32_to_f16_bits(value).to_le_bytes());
        }
    }
    out
}

fn stage(d: &wgpu::Device, size: u64) -> wgpu::Buffer {
    d.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: U::MAP_READ | U::COPY_DST, mapped_at_creation: false })
}

type Draw<'a> = &'a dyn Fn(&mut wgpu::CommandEncoder, &wgpu::TextureView, &wgpu::TextureView);

/// `under`, a depth plane, then `draw`: the target's bytes.
fn picture(rig: &Rig, under: &[u8], plane: f32, draw: Draw<'_>) -> Vec<u8> {
    let d = &rig.ctx.device;
    let row = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE.0 * 8), rows_per_image: Some(SIZE.1) };
    rig.ctx.queue.write_texture(rig.color.as_image_copy(), under, row, rig.color.size());
    let (color, depth) = (rig.color.create_view(&Default::default()), rig.depth.create_view(&Default::default()));
    let mut enc = d.create_command_encoder(&Default::default());
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(plane), store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    draw(&mut enc, &color, &depth);
    let out = stage(d, under.len() as u64);
    enc.copy_texture_to_buffer(rig.color.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &out, layout: row }, rig.color.size());
    rig.ctx.queue.submit([enc.finish()]);
    read_mapped(&rig.ctx, &out).unwrap()
}

/// Draws the depth `plane` over the left `width` pixels, whatever is there.
fn later(rig: &Rig, plane: f32, width: u32) -> impl Fn(&mut wgpu::CommandEncoder, &wgpu::TextureView) + use<> {
    let d = &rig.ctx.device;
    let source = format!(
        "@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
            return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, {plane:?}, 1.0);
        }}"
    );
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: None, compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    });
    move |enc, depth| {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipe);
        pass.set_scissor_rect(0, 0, width, SIZE.1);
        pass.draw(0..3, 0..1);
    }
}

/// The quietest of a few GPU runs of `draw` alone, in milliseconds of wall time.
pub(in crate::people_strands) fn least_ms(rig: &Rig, draw: Draw<'_>) -> f64 {
    let (color, depth) = (rig.color.create_view(&Default::default()), rig.depth.create_view(&Default::default()));
    (0..10)
        .map(|_| {
            let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
            draw(&mut enc, &color, &depth);
            let start = std::time::Instant::now();
            rig.ctx.queue.submit([enc.finish()]);
            rig.ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            start.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Pixels whose bytes differ, and the largest step between two channel values.
fn difference(a: &[u8], b: &[u8]) -> (usize, i32) {
    let step = |a: &[u8], b: &[u8]| i32::from(i16::from_le_bytes([a[0], a[1]])) - i32::from(i16::from_le_bytes([b[0], b[1]]));
    let pixels = a.chunks_exact(8).zip(b.chunks_exact(8)).filter(|(a, b)| a != b);
    pixels.fold((0, 0), |(n, most), (a, b)| {
        let worst = a.chunks_exact(2).zip(b.chunks_exact(2)).map(|(a, b)| step(a, b).abs()).max().unwrap();
        (n + 1, most.max(worst))
    })
}

fn stacks(rig: &Rig, list: u32) -> Stacks {
    let sources = (stacks_draw_source(HeroPeopleFeatures::ALL, list), stacks_order_source(list));
    Stacks::new(&rig.ctx.device, &rig.ctx.queue, sources, &rig.hero_bgl, rig.look.main_bind_group_layout(), list)
}

/// Fragments blended, fragments found, triangles rasterised.
fn totals(rig: &Rig, stacks: &Stacks) -> [u32; 3] {
    let d = &rig.ctx.device;
    let out = stage(d, 12);
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&stacks.args, u64::from(TOTAL) * 4, &out, 0, 8);
    enc.copy_buffer_to_buffer(&stacks.draw, 0, &out, 8, 4);
    rig.ctx.queue.submit([enc.finish()]);
    let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
    [words[0], words[1], words[2] / 3]
}

fn draw_ordered(rig: &Rig, enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, depth: &wgpu::TextureView) {
    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: None, stencil_ops: None }),
        ..Default::default()
    });
    rig.strands.draw_resolved(&mut pass, &rig.hero_bg, &rig.look, None);
}

// Coverage here means the final pixel differs from the original background.
// Equal coverage alone cannot rule out a different fragment order.
fn scalp_mismatch(under: &[u8], ordered: &[u8], tiled: &[u8], worst: i32) {
    let rgba = |pixel: &[u8]| -> [u16; 4] {
        std::array::from_fn(|i| u16::from_le_bytes([pixel[i * 2], pixel[i * 2 + 1]]))
    };
    let mut lost = 0;
    let mut gained = 0;
    let mut one_step = 0;
    let mut changed = [0usize; 4];
    let mut printed = 0;
    let mut printed_worst = false;
    for (index, (a, b)) in ordered.chunks_exact(8).zip(tiled.chunks_exact(8)).enumerate() {
        if a == b { continue; }
        let base = &under[index * 8..][..8];
        lost += usize::from(b == base);
        gained += usize::from(a == base);
        let (_, step) = difference(a, b);
        one_step += usize::from(step == 1);
        let (old, new) = (rgba(a), rgba(b));
        for c in 0..4 {
            changed[c] += usize::from(old[c] != new[c]);
        }
        if printed < 4 || (step == worst && !printed_worst) {
            let (x, y) = (index as u32 % SIZE.0, index as u32 / SIZE.0);
            eprintln!("scalp ({x},{y}) step={step} under={:04x?} ordered={old:04x?} tiled={new:04x?}", rgba(base));
            printed += 1;
            printed_worst |= step == worst;
        }
    }
    eprintln!("scalp pixels lost={lost} gained={gained} max_step={worst} one_step={one_step} changed_rgba={changed:?}");
}

#[test]
#[ignore = "GPU measured scalp against the complete ordered draw"]
fn nanite_tiled_curve_gameplay_tracks_motion_and_overflow_gpu() {
    let rig = Rig::new().expect("GPU required");
    rig.strands.upload_grooms(&rig.ctx.device, &rig.ctx.queue, &[scalp(CURVES)]);
    let tiled = stacks(&rig, LIST);
    let cramped = stacks(&rig, 64);
    let under = noise();
    let near = crate::camera::GAME_NEAR_M;
    let mut previous = None;
    for distance in [1.0, 2.0] {
        rig.prepare_near(distance, near);
        let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
        rig.strands.encode_sim_and_dom(&mut enc);
        rig.ctx.queue.submit([enc.finish()]);
        let plane = near / distance;
        let reference = picture(&rig, &under, plane, &|enc, c, d| draw_ordered(&rig, enc, c, d));
        let (covered, _) = difference(&reference, &under);
        assert!(covered > 1000);
        for (stacks, fallback) in [(&tiled, false), (&cramped, true)] {
            let actual = picture(&rig, &under, plane, &|enc, c, d| {
                assert!(rig.strands.draw_stacks_with(stacks, enc, &rig.hero_bg, &rig.frame, &rig.look, c, d, None));
            });
            let out = stage(&rig.ctx.device, 20);
            let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&stacks.args, u64::from(TOTAL) * 4, &out, 0, 20);
            rig.ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
            let [used, found, tiles, frame, capacity] = words[..] else { unreachable!() };
            let (pixels, worst) = difference(&reference, &actual);
            if pixels != 0 {
                eprintln!("scalp distance={distance}m expected_fallback={fallback} frame={frame} tiles={tiles}/{capacity} fragments={used}/{found} ordered_pixels={covered} different_pixels={pixels}");
                scalp_mismatch(&under, &reference, &actual, worst);
                replay::first_pixel(&rig, stacks, used, &under, &reference, &actual);
            }
            assert_eq!(pixels, 0);
            assert_eq!(frame, rig.strands.state.lock().unwrap().frame_index);
            assert!(found > 0);
            assert_eq!(capacity, SIZE.0.div_ceil(8) * SIZE.1.div_ceil(8));
            if fallback {
                assert_eq!((used, tiles), (0, 0));
            } else {
                assert_eq!(used, found);
                assert!(tiles > 0 && tiles < capacity && covered <= (tiles * 64) as usize);
                if let Some(prev) = previous { assert_ne!(tiles, prev); }
                previous = Some(tiles);
            }
            eprintln!("scalp frame={frame} tiles={tiles}/{capacity} fragments={used}/{found}");
        }
    }
}

#[test]
fn nanite_tiled_curve_partial_rows_preserve_each_screen_lane() {
    assert_eq!(tile_area(9, 17), Some(6 * 64));
    assert_eq!(tile_area(1, 1), Some(64));
    assert_eq!(tile_area(u32::MAX, 1), None);
}

#[test]
fn stacked_scalp_is_the_ordered_draw_byte_for_byte() {
    let Some(rig) = Rig::new() else { return };
    rig.strands.upload_grooms(&rig.ctx.device, &rig.ctx.queue, &[scalp(CURVES)]);
    let roomy = stacks(&rig, LIST);
    let cramped = stacks(&rig, 64);
    let under = noise();
    let near = crate::camera::GAME_NEAR_M;
    let mut wrong = vec![];
    for distance in [0.7f32, 1.0, 2.0, 3.0] {
        rig.prepare_near(distance, near);
        let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
        rig.strands.encode_sim_and_dom(&mut enc);
        rig.ctx.queue.submit([enc.finish()]);

        let ordered = |enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, depth: &wgpu::TextureView| draw_ordered(&rig, enc, color, depth);
        let stacked = |stacks: &Stacks, enc: &mut wgpu::CommandEncoder, color: &wgpu::TextureView, depth: &wgpu::TextureView| {
            assert!(rig.strands.draw_stacks_with(stacks, enc, &rig.hero_bg, &rig.frame, &rig.look, color, depth, None));
        };
        // A plane through the middle of the head hides its far side.
        let plane = near / distance;
        let old = picture(&rig, &under, plane, &ordered);
        let (again, _) = difference(&old, &picture(&rig, &under, plane, &ordered));
        assert_eq!(again, 0, "the ordered draw does not repeat");
        let (drawn, _) = difference(&old, &under);
        eprintln!("{distance} m: {drawn} pixels drawn; ordered {:.2} ms", least_ms(&rig, &ordered));
        // In one layer, then (`--strand-spread`) as the head asks for, in two and in eight.
        let mut seen = vec![];
        for asked in [0, 1, 2, 8] {
            ASKED.set(Some(asked));
            let new = picture(&rig, &under, plane, &|enc, color, depth| stacked(&roomy, enc, color, depth));
            let [blended, found, triangles] = totals(&rig, &roomy);
            let (pixels, step) = difference(&old, &new);
            assert!(drawn > 1000 && blended == found, "{distance} m: {drawn} pixels drawn, {blended} of {found} fragments blended");
            eprintln!(
                "  spread {asked}: {found} fragments from {triangles} triangles in {} layers; {pixels} pixels differ, by {step} at most; {:.2} ms",
                spread_layers(&rig, &roomy),
                least_ms(&rig, &|enc, color, depth| stacked(&roomy, enc, color, depth)),
            );
            seen.push((found, triangles));
            if pixels > 0 {
                wrong.push((distance, pixels, step));
            }
        }
        let found = seen[0].0;
        assert!(seen.iter().all(|s| *s == seen[0]), "{distance} m: {seen:?}");

        // Lists too short: the GPU falls back to the ordered draw by itself.
        let fallback = picture(&rig, &under, plane, &|enc, color, depth| stacked(&cramped, enc, color, depth));
        let [blended, again, _] = totals(&rig, &cramped);
        assert!(blended == 0 && again == found, "{distance} m: {blended} blended, {again} of {found} found");
        assert_eq!(difference(&old, &fallback).0, 0, "the fallback differs at {distance} m");

        // (`--strand-record-early`) Recorded against an empty depth, then against one that a
        // later draw brings nearer in half the picture. The next distance finds the last record
        // still there and must not use it.
        let half = (near / (distance + 0.05), near / (distance - 0.03), SIZE.0 / 2);
        for (asked, (first, then, width)) in [(0, (0.0, plane, SIZE.0)), (0, half), (8, half)] {
            ASKED.set(Some(asked));
            let later = later(&rig, then, width);
            let record = |stacks: &Stacks, enc: &mut wgpu::CommandEncoder, depth: &wgpu::TextureView| {
                rig.strands.record_stacks_with(stacks, enc, &rig.frame, &rig.look, depth);
                assert!(stacks.early.lock().unwrap().is_some());
            };
            let old = picture(&rig, &under, first, &|enc, color, depth| {
                later(enc, depth);
                ordered(enc, color, depth);
            });
            let early = |stacks: &Stacks| {
                let picture = picture(&rig, &under, first, &|enc, color, depth| {
                    record(stacks, enc, depth);
                    later(enc, depth);
                    stacked(stacks, enc, color, depth);
                });
                (difference(&old, &picture), totals(&rig, stacks))
            };
            let ((pixels, step), [blended, more, _]) = early(&roomy);
            assert!(blended == more && more > found, "{distance} m: {blended} of {more} blended, {found} visible");
            eprintln!("  recorded early: {more} fragments, {pixels} pixels differ, by {step} at most");
            if pixels > 0 {
                wrong.push((distance, pixels, step));
            }
            let ((pixels, _), [blended, ..]) = early(&cramped);
            assert_eq!((blended, pixels), (0, 0), "the fallback after an early record differs at {distance} m");
            let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
            record(&roomy, &mut enc, &rig.depth.create_view(&Default::default()));
            rig.ctx.queue.submit([enc.finish()]);
        }
    }
    assert!(wrong.is_empty(), "(distance, pixels, largest step): {wrong:?}");
    eprintln!("head at {HEAD}, {} MB of buffers", roomy.bytes() >> 20);
}

/// Layers the last record used, 1 without `--strand-spread`.
fn spread_layers(rig: &Rig, stacks: &Stacks) -> u32 {
    let d = &rig.ctx.device;
    let out = stage(d, 4);
    let mut enc = d.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&stacks.draw, 20, &out, 0, 4);
    rig.ctx.queue.submit([enc.finish()]);
    bytemuck::pod_read_unaligned::<u32>(&read_mapped(&rig.ctx, &out).unwrap()).max(1)
}

/// What steps 1 to 3 take on an idle GPU, by distance and layers. Nothing is asserted.
#[test]
#[ignore = "prints times; needs a quiet machine"]
fn spread_record_times() {
    let Some(rig) = Rig::new() else { return };
    rig.strands.upload_grooms(&rig.ctx.device, &rig.ctx.queue, &[scalp(CURVES)]);
    let roomy = stacks(&rig, LIST);
    let near = crate::camera::GAME_NEAR_M;
    let under = noise();
    eprintln!("metres   side px  fragments     none        2        4        8 layers, ms");
    // Farther heads are not drawn this way.
    for distance in [0.7f32, 1.0, 1.4, 2.0, 2.5, 3.0, 3.5] {
        rig.prepare_near(distance, near);
        let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
        rig.strands.encode_sim_and_dom(&mut enc);
        rig.ctx.queue.submit([enc.finish()]);
        let record = |enc: &mut wgpu::CommandEncoder, _: &wgpu::TextureView, depth: &wgpu::TextureView| {
            rig.strands.record_stacks_with(&roomy, enc, &rig.frame, &rig.look, depth);
        };
        // The plane through the head's middle, for all rounds.
        picture(&rig, &under, near / distance, &|_, _, _| {});
        let mut least = [f64::INFINITY; 4];
        for _ in 0..4 {
            for (asked, least) in [0, 2, 4, 8].into_iter().zip(&mut least) {
                ASKED.set(Some(asked));
                *least = least.min(least_ms(&rig, &record));
            }
        }
        let out = stage(&rig.ctx.device, 16);
        let mut enc = rig.ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&roomy.draw, 32, &out, 0, 16);
        rig.ctx.queue.submit([enc.finish()]);
        let at: Vec<u32> = bytemuck::pod_collect_to_vec(&read_mapped(&rig.ctx, &out).unwrap());
        let side = (at[0] + at[2] - SIZE.0).max(at[1] + at[3] - SIZE.1);
        let [_, found, _] = totals(&rig, &roomy);
        eprintln!("{distance:6.1} {side:9} {found:10} {:8.2} {:8.2} {:8.2} {:8.2}", least[0], least[1], least[2], least[3]);
    }
}

/// A vertex function's location 15 is the layer of its triangle (wgpu-hal `layer_output.rs`).
#[cfg(target_vendor = "apple")]
#[test]
fn layer_output_draws_each_quad_into_its_own_layer() {
    assert_eq!(LAYER_MARK, wgpu_hal::metal::LAYER_OUTPUT_LABEL_MARK);
    const LAYERS: u32 = 8;
    const SIDE: u32 = 256;
    const WGSL: &str = "
struct Out { @builtin(position) at: vec4<f32>, @location(0) @interpolate(flat) value: f32, @location(15) @interpolate(flat) layer: u32 }
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) quad: u32) -> Out {
    let at = vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
    return Out(at, f32(quad + 1u) / 255.0, 7u - quad);
}
@fragment fn fs(@location(0) @interpolate(flat) value: f32) -> @location(0) vec4<f32> { return vec4<f32>(value); }";
    let opt = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opt), None, opt) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP layer output GPU test: {e}");
            return;
        }
        Err(e) => panic!("GPU context: {e}"),
    };
    let d = &ctx.device;
    assert_eq!(layers(d, (1920, 1080), 1), (LAYERS, REACH));
    assert_eq!(layers(d, (3840, 2160), 1), (4, REACH));
    assert_eq!(layers(d, (1920, 1080), 0), (0, 0));
    let target = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: LAYERS },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: T::RENDER_ATTACHMENT | T::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let mut wanted: Vec<u8> = (0..LAYERS as u8).map(|layer| LAYERS as u8 - layer).collect();
    for label in [LAYER_MARK, "no mark"] {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: None, compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(target.format().into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipe);
            pass.draw(0..3, 0..LAYERS);
        }
        let area = (SIDE * SIDE) as usize;
        let out = stage(d, (area * LAYERS as usize) as u64);
        let row = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE), rows_per_image: Some(SIDE) };
        enc.copy_texture_to_buffer(target.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &out, layout: row }, target.size());
        ctx.queue.submit([enc.finish()]);
        let bytes = read_mapped(&ctx, &out).unwrap();
        for (layer, (bytes, value)) in bytes.chunks_exact(area).zip(&wanted).enumerate() {
            assert!(bytes.iter().all(|b| b == value), "{label}: layer {layer} holds {} where {value} belongs", bytes[0]);
        }
        // Without the mark all go into the first layer, the last one on top.
        wanted = vec![LAYERS as u8, 0, 0, 0, 0, 0, 0, 0];
    }
}

/// `over` is what the blend unit writes, for any source and target.
#[test]
fn the_compute_blend_is_the_blend_units() {
    const SIDE: u32 = 1024;
    const PASS: &str = "
@group(2) @binding(0) var t_source: texture_2d<f32>;
@group(2) @binding(1) var t_below: texture_2d<f32>;
@group(2) @binding(2) var t_out: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn t_over(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<i32>(id.xy);
    let below = textureLoad(t_below, at, 0);
    textureStore(t_out, at, vec4<f32>(over(textureLoad(t_source, at, 0), below.rgb), below.a));
}
@vertex fn t_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn t_fs(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(t_source, vec2<i32>(at.xy), 0);
}";
    let opt = GpuOptions::default();
    let ctx = match GpuContext::new(GpuContext::create_instance(&opt), None, opt) {
        Ok(ctx) => ctx,
        Err(e) if e.to_string().contains("no GPU adapter") => {
            eprintln!("SKIP strand blend GPU test: {e}");
            return;
        }
        Err(e) => panic!("GPU context: {e}"),
    };
    let d = &ctx.device;
    let texture = |format, bytes: &[u8]| {
        use wgpu::util::DeviceExt;
        d.create_texture_with_data(
            &ctx.queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: T::TEXTURE_BINDING | T::STORAGE_BINDING | T::RENDER_ATTACHMENT | T::COPY_SRC,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            bytes,
        )
    };
    let mut rng = Random(5);
    let (mut source, mut below) = (Vec::<f32>::new(), Vec::<u16>::new());
    for _ in 0..SIDE * SIDE {
        source.extend([rng.wide(-26.0, 12.0), rng.wide(-26.0, 12.0), rng.wide(-26.0, 12.0)]);
        source.push(if rng.next() < 0.5 { 0.99 * rng.next() } else { rng.wide(-20.0, -0.02) });
        below.extend([rng.wide(-26.0, 12.0), rng.wide(-26.0, 12.0), rng.wide(-26.0, 12.0), 100.0 * rng.next()].map(f32_to_f16_bits));
    }
    let source = texture(wgpu::TextureFormat::Rgba32Float, bytemuck::cast_slice(&source));
    let [below, blended, computed] = [(); 3].map(|_| texture(wgpu::TextureFormat::Rgba16Float, bytemuck::cast_slice(&below)));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(format!("{}{PASS}", stacks_order_source(LIST)).into()),
    });
    let raster = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("t_vs"), compilation_options: Default::default(), buffers: &[] },
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("t_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::COLOR,
            })],
        }),
        multiview_mask: None,
        cache: None,
    });
    let compute = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("t_over"),
        compilation_options: Default::default(),
        cache: None,
    });
    let views = [&source, &below, &blended, &computed].map(|t| t.create_view(&Default::default()));
    let view = wgpu::BindingResource::TextureView;
    let raster_bg = bind(d, &raster.get_bind_group_layout(2), &[(0, view(&views[0]))]);
    let compute_bg = bind(d, &compute.get_bind_group_layout(2), &[(0, view(&views[0])), (1, view(&views[1])), (2, view(&views[3]))]);
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &views[2],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&raster);
        pass.set_bind_group(2, &raster_bg, &[]);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&compute);
        pass.set_bind_group(2, &compute_bg, &[]);
        pass.dispatch_workgroups(SIDE / 8, SIDE / 8, 1);
    }
    let [hardware, shader] = [&blended, &computed].map(|t| {
        let out = stage(d, u64::from(SIDE * SIDE) * 8);
        let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE * 8), rows_per_image: Some(SIDE) };
        enc.copy_texture_to_buffer(t.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &out, layout }, t.size());
        out
    });
    ctx.queue.submit([enc.finish()]);
    let [hardware, shader] = [hardware, shader].map(|b| read_mapped(&ctx, &b).unwrap());
    let (pixels, step) = difference(&hardware, &shader);
    assert_eq!(pixels, 0, "of {} pixels, by {step} at most", SIDE * SIDE);
}

#[test]
fn stack_shaders_validate_and_the_switch_is_registered() {
    for source in [stacks_draw_source(HeroPeopleFeatures::ALL, LIST), stacks_order_source(LIST), replay::source(LIST)] {
        let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap();
    }
    assert!(SWITCHES.iter().chain(&EARLY_SWITCHES).chain(&SPREAD_SWITCHES).all(|s| accepts(s)));
    // Every texel of the shaded records is in the texture, and the argument blocks do not overlap.
    assert_eq!(rows(LIST) * WIDTH, LISTS * LIST);
    assert!(PLACE + 3 <= RANK && RANK + 3 <= TEXELS && TEXELS + 4 <= BLEND && BLEND + 3 <= ORDERED && ORDERED + 4 <= TOTAL && FOUND < ARGS);
}
