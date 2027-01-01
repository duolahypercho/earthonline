//! Run from native with `cargo run --release -p eo-app --example editor_studio`.
//! An optional directory receives the three native frames as PNGs.
//! No city, player save, live socket or window is needed.
use anyhow::{Context, Result, ensure};
use eo_render::{
    GpuContext, GpuOptions, Renderer, Targets,
    camera::Camera,
    read_mapped,
    scene::{GpuObject, ObjectKind, Vertex},
    wgpu,
};
use eo_ui::{
    Input, Screen, Ui,
    photo::{EditorProject, PanelHit, PhotoPanel, PhotoRow},
};
use glam::Vec3;
use std::path::PathBuf;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

struct Studio {
    camera: Camera,
    open: bool,
}

impl EditorProject for Studio {
    fn editor_panel(&mut self) -> Option<PhotoPanel> {
        if !self.open {
            return None;
        }
        PhotoPanel::editor(
            ["Camera"],
            0,
            vec![
                PhotoRow::new(
                    "Vertical field of view",
                    format!("{} deg", self.camera.fov_y_deg),
                    None,
                )
                .note("Click left to zoom in or right to zoom out"),
                PhotoRow::new("Return to play", "Close".into(), None),
            ],
            0,
            "Sculpture studio".into(),
            None,
        )
    }

    fn editor_event(&mut self, page: usize, hit: PanelHit, wheel: Option<f64>) {
        if !self.open || page != 0 || wheel.is_some() {
            return;
        }
        match hit {
            PanelHit::Row { index: 0, side } => {
                self.camera.fov_y_deg =
                    (self.camera.fov_y_deg + 24. * f32::from(side)).clamp(25., 110.);
            }
            PanelHit::Row { index: 1, .. } => self.open = false,
            _ => {}
        }
    }
}

impl Studio {
    // Three painted forms on a plinth. The project's entire world consists
    // of these ordinary indexed meshes and a neutral floor and backdrop.
    fn renderer(&self, ctx: &GpuContext) -> Result<Renderer> {
        let (mut vertices, mut indices, mut objects) = (Vec::new(), Vec::new(), Vec::new());
        let mut block = |min: [f32; 3], max: [f32; 3], rgb: [u8; 3]| {
            let base = vertices.len() as i32;
            let first = indices.len() as u32;
            for i in 0..8 {
                let pos = std::array::from_fn(|k| if i & (1 << k) == 0 { min[k] } else { max[k] });
                let color = u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 255]);
                vertices.push(Vertex {
                    pos,
                    normal: 0,
                    color,
                });
            }
            for [a, b, c, d] in [
                [0, 2, 3, 1],
                [4, 5, 7, 6],
                [0, 1, 5, 4],
                [2, 6, 7, 3],
                [0, 4, 6, 2],
                [1, 3, 7, 5],
            ] {
                indices.extend([a, b, c, a, c, d]);
            }
            objects.push(GpuObject::new(
                ObjectKind::Landmark,
                min,
                max,
                first,
                36,
                base,
            ));
        };
        block([-20., -0.2, -8.], [20., 0., 10.], [155, 154, 148]);
        block([-20., 0., -8.], [20., 12., -7.8], [193, 206, 212]);
        block([-1.8, 0., -1.], [1.8, 0.3, 0.8], [63, 64, 69]);
        block([-1.45, 0.3, -0.4], [-0.65, 1.8, 0.4], [23, 116, 159]);
        block([-0.45, 0.3, -0.8], [0.45, 2.65, 0.1], [220, 63, 31]);
        block([0.65, 0.3, -0.25], [1.45, 1.2, 0.55], [236, 178, 31]);
        Renderer::from_parts(ctx, &vertices, &indices, &objects, FORMAT, 1)
    }
}

// Count pixels with an appreciable colour change inside the requested rectangle.
fn changed(a: &[u8], b: &[u8], [left, top, right, bottom]: [usize; 4]) -> usize {
    (top..bottom)
        .map(|y| {
            (left..right)
                .filter(|&x| {
                    let start = 4 * (y * WIDTH as usize + x);
                    (start..start + 3).any(|i| a[i].abs_diff(b[i]) > 12)
                })
                .count()
        })
        .sum()
}

fn main() -> Result<()> {
    eo_builtin::install();
    let output = std::env::args_os().nth(1).map(PathBuf::from);
    if let Some(path) = &output {
        std::fs::create_dir_all(path)?;
    }
    let options = GpuOptions::default();
    let ctx = GpuContext::new(GpuContext::create_instance(&options), None, options)?;
    ensure!(
        ctx.info.backend != wgpu::Backend::Noop,
        "GPU adapter required"
    );
    let (d, q) = (&ctx.device, &ctx.queue);
    let mut camera = Camera::new(
        Vec3::new(0., 1.6, 5.),
        0.,
        -0.05,
        WIDTH as f32 / HEIGHT as f32,
    );
    camera.fov_y_deg = 72.;
    let mut project = Studio { camera, open: true };
    let mut renderer = project.renderer(&ctx)?;
    let mut look = renderer.look.options;
    look.sky.taa = false;
    renderer.look.set_options(d, look);
    renderer.look.set_time_of_day(14.);
    let mut ui = Ui::new(d, q, None, None, None);
    ui.settings.player.hud_visibility = "off".into();
    ui.set_screen(Screen::Hud);
    let targets = Targets::new(d, WIDTH, HEIGHT, FORMAT, 1);
    let color = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("studio viewport"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = color.create_view(&Default::default());
    let bytes = u64::from(WIDTH * HEIGHT * 4);
    let read = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("studio before and after UI"),
        size: 2 * bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let copy = |encoder: &mut wgpu::CommandEncoder, offset| {
        encoder.copy_texture_to_buffer(
            color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(4 * WIDTH),
                    rows_per_image: Some(HEIGHT),
                },
            },
            color.size(),
        );
    };
    let mut present = |project: &mut Studio, name: &str| -> Result<(Option<PhotoPanel>, Vec<u8>)> {
        ui.photo = project.editor_panel();
        renderer.look.sky.set_clock(0., 0.);
        renderer.look.sky.align_frame_phase(1 << 14);
        renderer.look.sky.snap_adaptation();
        renderer.update(q, &project.camera);
        let mut enc = d.create_command_encoder(&Default::default());
        renderer.encode(&mut enc, &view, None, &targets.depth, None);
        copy(&mut enc, 0);
        ui.prepare(d, q, &mut enc, WIDTH, HEIGHT, &Input::default());
        ui.draw(d, &mut enc, &view, FORMAT, None);
        copy(&mut enc, bytes);
        q.submit([enc.finish()]);
        let pixels = read_mapped(&ctx, &read)?;
        let (scene, displayed) = pixels.split_at(bytes as usize);
        ensure!(
            changed(scene, displayed, [200, 70, 900, 650]) == 0,
            "dock covered the scene"
        );
        let dock = changed(scene, displayed, [960, 60, 1260, 650]);
        if project.open {
            ensure!(dock > 10_000, "no editor over the viewport");
        } else {
            ensure!(
                scene == displayed,
                "closing the editor left a visible overlay"
            );
        }
        if let Some(dir) = &output {
            let file = std::fs::File::create(dir.join(format!("{name}.png")))?;
            let mut png = png::Encoder::new(std::io::BufWriter::new(file), WIDTH, HEIGHT);
            png.set_color(png::ColorType::Rgba);
            png.set_depth(png::BitDepth::Eight);
            let mut writer = png.write_header()?;
            writer.write_image_data(displayed)?;
            writer.finish()?;
        }
        println!(
            "{name}  lens {} deg  dock pixels {dock}",
            project.camera.fov_y_deg
        );
        Ok((ui.photo.clone(), displayed.to_vec()))
    };

    let viewport = [WIDTH, HEIGHT];
    let (panel, wide) = present(&mut project, "01-wide")?;
    let panel = panel.context("missing camera dock")?;
    ensure!(
        !project.editor_pointer(&panel, viewport, [640., 360.], None),
        "dock captured play input"
    );
    ensure!(
        project.editor_pointer(&panel, viewport, [980., 105.], None),
        "missed lens"
    );
    ensure!(
        project.camera.fov_y_deg == 48.,
        "camera edit did not reach the project"
    );
    let (panel, close) = present(&mut project, "02-close")?;
    let panel = panel.context("missing edited dock")?;
    let scene_change = changed(&wide, &close, [300, 100, 900, 640]);
    let row_change = changed(&wide, &close, [1110, 86, 1210, 129]);
    ensure!(
        scene_change > 5000 && row_change > 8,
        "missing scene or lens change ({scene_change}, {row_change})"
    );
    ensure!(
        project.editor_pointer(&panel, viewport, [1240., 155.], None),
        "missed close"
    );
    let (closed, play) = present(&mut project, "03-play")?;
    ensure!(
        closed.is_none() && project.camera.fov_y_deg == 48.,
        "close lost the edited lens"
    );
    let drift = changed(&close, &play, [300, 100, 900, 640]);
    ensure!(
        drift < scene_change / 4,
        "scene changed on closing the dock ({drift})"
    );
    println!(
        "{}  changed scene pixels {scene_change}  lens row {row_change}  restored view drift {drift}",
        ctx.info.name
    );
    Ok(())
}
