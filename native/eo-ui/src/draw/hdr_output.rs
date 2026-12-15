//! Exercise the production draw pipeline before any frame has warmed it.
use super::*;

fn ready<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(result) = future.as_mut().poll(&mut cx) {
            return result;
        }
        std::thread::yield_now();
    }
}

#[test]
fn hdr_ui_first_frame_blends_in_linear_light_and_preserves_the_preview() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = ready(instance.request_adapter(&Default::default())) else {
        eprintln!("skipping HDR UI test, no GPU adapter");
        return;
    };
    let (device, queue) = ready(adapter.request_device(&Default::default())).unwrap();
    let mut gpu = UiGpu::new(&device, &queue);
    let format = wgpu::TextureFormat::Rgba16Float;
    let size = wgpu::Extent3d { width: 32, height: 8, depth_or_array_layers: 1 };
    let scene = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("HDR UI test"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = scene.create_view(&Default::default());
    let mut enc = device.create_command_encoder(&Default::default());
    let background = wgpu::Color { r: 4.0, g: 0.25, b: 0.5, a: 1.0 };
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(background), store: wgpu::StoreOp::Store },
        })],
        ..Default::default()
    });
    assert!(gpu.blur_from_texture(&device, &queue, &mut enc, &scene, Some(&view)));
    let mut list = DrawList::default();
    let mut text = TextSystem::new(None);
    let mut scratch = Scratch::default();
    let mut paint = Painter::new(&mut list, &mut text, &mut scratch);
    let strip = |x| Rect::new(x, 0.0, 6.0, 8.0);
    paint.rect(strip(0.0), crate::theme::WHITE);
    paint.rect(strip(6.0), rgba(128, 128, 128, 0.5));
    paint.image(strip(12.0), gpu.preview_image, [0.0, 0.0, 1.0, 1.0], 0.0, 1.0);
    paint.glass(strip(18.0), 0.0, crate::theme::TRANSPARENT, 0.0, 0.0);
    gpu.globals.screen = [size.width as f32, size.height as f32, 0.0, 1.0];
    gpu.write_globals(&queue);
    gpu.upload(&device, &queue, &list, &mut text);
    gpu.encode(&device, &mut enc, &view, format, None, None);

    // A single row of 32 half-float RGBA pixels fits one aligned copy.
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("HDR UI readback"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut source = scene.as_image_copy();
    source.origin.y = 4;
    enc.copy_texture_to_buffer(
        source,
        wgpu::TexelCopyBufferInfo { buffer: &read, layout: Default::default() },
        wgpu::Extent3d { height: 1, ..size },
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..).map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap();
    let check = |x: usize, expected: [f32; 4], tolerance: f32| {
        for (i, value) in expected.into_iter().enumerate() {
            let start = x * 8 + i * 2;
            let bits = u16::from_le_bytes([bytes[start], bytes[start + 1]]);
            // All expected components are positive normal binary16 values.
            assert!((0x0400..0x7c00).contains(&bits), "pixel {x} channel {i}: {bits:#x}");
            let got = f32::from_bits((u32::from(bits) << 13) + ((127 - 15) << 23));
            assert!((got - value).abs() <= tolerance, "pixel {x} channel {i}: got {got}, expected {value}");
        }
    };
    check(3, [1.0; 4], 0.001);
    // At 50% opacity the packed sRGB channels are 64, with alpha 128.
    let alpha = 128.0 / 255.0;
    let blend = |dst| eo_data::roof_colours::srgb_to_linear(64.0 / 128.0) * alpha + dst * (1.0 - alpha);
    check(9, [blend(4.0), blend(0.25), blend(0.5), 1.0], 0.003);
    // The preview and glass pass through 8-bit sRGB, the latter with dither.
    check(15, [1.0, 0.25, 0.5, 1.0], 0.005);
    check(21, [1.0, 0.25, 0.5, 1.0], 0.012);
    check(27, [4.0, 0.25, 0.5, 1.0], 0.001);
}

#[test]
fn hdr_clock_stays_legible_over_peak_white_in_play_and_preview() {
    use crate::contrast::{WCAG_TEXT_MIN, measure_text, preview_luminance};

    let Some((device, queue)) = crate::tests::test_device() else {
        eprintln!("skipping HDR clock test, no GPU adapter");
        return;
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut ui = crate::Ui::new(&device, &queue, Some(&root), None, None);
    ui.set_screen(crate::Screen::Hud);
    ui.settings.player.hud_visibility = "minimal".into();
    ui.hud.hour = 12.0;

    // Keep the same HUD and change only display conditions between frames.
    // Use the viewport where the bottom clock margin failed and read just
    // the top right corner, including the unshaded white around the clock.
    let (w, h) = (3840, 2160);
    let (cw, ch) = (256, 128);
    for (peak, white) in [(0.0_f32, 1.0), (1.0, 1.0), (4.0, 1.0), (4.0, 0.5), (16.0, 0.5)] {
        let (format, stride) = if peak == 0.0 {
            (wgpu::TextureFormat::Rgba8Unorm, 4)
        } else {
            (wgpu::TextureFormat::Rgba16Float, 8)
        };
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("clock over white"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        // HDR must protect the clock even without an explicit halo request.
        ui.text_halo = peak == 0.0;
        ui.set_hdr_output(peak, white);
        ui.prepare(&device, &queue, &mut enc, w, h, &Default::default());
        let view = target.create_view(&Default::default());
        let v = f64::from(peak.max(1.0));
        ui.gpu.encode(&device, &mut enc, &view, format, Some(wgpu::Color { r: v, g: v, b: v, a: 1.0 }), None);
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clock and margin"),
            size: u64::from(cw * ch * stride),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut source = target.as_image_copy();
        source.origin.x = w - cw;
        enc.copy_texture_to_buffer(
            source,
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout { bytes_per_row: Some(cw * stride), ..Default::default() },
            },
            wgpu::Extent3d { width: cw, height: ch, depth_or_array_layers: 1 },
        );
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let bytes = read.slice(..).get_mapped_range().unwrap();
        let mut bounds = ui.hud_readout().clock_box;
        bounds[0] -= (w - cw) as f32;
        for preview in [false, true] {
            let pixels = if stride == 4 {
                bytes.to_vec()
            } else {
                bytes.chunks_exact(8).flat_map(|px| {
                    let channel = |i: usize| {
                        let bits = u16::from_le_bytes([px[i], px[i + 1]]);
                        assert!(bits < 0x7c00);
                        // Values too small for a normal binary16 round to black in the probe.
                        if bits < 0x400 { 0.0 } else { f32::from_bits((u32::from(bits) << 13) + ((127 - 15) << 23)) }
                    };
                    let y = 0.2126 * channel(0) + 0.7152 * channel(2) + 0.0722 * channel(4);
                    let luma = if preview { preview_luminance(y) } else { y };
                    let byte = (eo_data::roof_colours::linear_to_srgb(luma) * 255.0).round() as u8;
                    [byte, byte, byte, 255]
                }).collect::<Vec<_>>()
            };
            let result = measure_text(&pixels, cw as usize, ch as usize, bounds).expect("visible clock");
            assert!(result.passes(WCAG_TEXT_MIN), "peak {peak}, white {white}, preview {preview}: {result:?}");
            assert!(result.glyph <= f64::from(white) + 0.01, "HUD brightness setting ignored: {result:?}");
            if stride == 4 { break; }
        }
    }
}
