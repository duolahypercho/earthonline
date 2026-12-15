//! A white emitter behind the camera crosses horizontal material samples.
//! Read the production G-buffer, raw reflections, and linear composite separately.
//! Set EO_METAL_CAPTURE_DIR to a scratch directory to export fixed-exposure
//! PNGs and linear motion CSVs. The rear-wall test also saves the incoming
//! irradiance and raw reflected radiance before receiver shading.
use eo_render::ambient_bake::f16_value;
use eo_render::authored::GpuMaterial;
use eo_render::camera::Camera;
use eo_render::look::{LightingOptions, LookOptions, ShaderFeatures, with_shader_features};
use eo_render::rt_composite::GSlot;
use eo_render::rt_scene::{self, RtGeom, RtKey};
use eo_render::scene::{GpuObject, ObjectKind, Vertex};
use eo_render::shop_lights::{INTERIOR_TUBE_X_KIND, interior_practical};
use eo_render::sky::SkyOptions;
use eo_render::{GpuContext, GpuOptions, Renderer, RendererInit, Targets, read_mapped, wgpu};
use glam::{Vec3, Vec4};
use std::{io::Write, path::PathBuf};

const W: u32 = 384;
const H: u32 = 240;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const PANEL: RtKey = RtKey::Model(20);
const SHUTTER: RtKey = RtKey::Model(21);
const COPPER: [f32; 3] = [0.955, 0.638, 0.538];
const NEUTRAL: [f32; 3] = [0.80; 3];
// Paired materials are at symmetric incidence angles about the optical axis.
// Two close steps may round to the same binary16 roughness in C.a.
const SAMPLES: [(&str, [f32; 3], f32, f32); 10] = [
    ("rough", NEUTRAL, 0.90, 1.0),
    ("above", NEUTRAL, 0.62, 1.0),
    ("near_low", NEUTRAL, 0.5999, 1.0),
    ("copper", COPPER, 0.12, 1.0),
    ("polished", NEUTRAL, 0.04, 1.0),
    ("brushed", NEUTRAL, 0.38, 1.0),
    ("paint", COPPER, 0.12, 0.0),
    ("near_high", NEUTRAL, 0.6001, 1.0),
    ("below", NEUTRAL, 0.58, 1.0),
    ("wall", [0.50; 3], 0.90, 0.0),
];
const N: usize = SAMPLES.len();
const CU: usize = 3;
const POLISHED: usize = 4;
const BRUSHED: usize = 5;
const PAINT: usize = 6;
const WALL: usize = 9;
const NEAR_LOW: usize = 2;
const NEAR_HIGH: usize = 7;
// The first three fields are the original motion CSV's reflected red samples.
const TRACKED: [usize; 6] = [POLISHED, BRUSHED, CU, NEAR_LOW, NEAR_HIGH, 0];
const CHANNELS: [&str; 3] = ["red", "gi_red", "hdr_red"];
type Motion = [[f32; TRACKED.len()]; CHANNELS.len()];

#[derive(Clone, Copy)]
struct Plane {
    geom: RtGeom,
    lo: Vec3,
    hi: Vec3,
}

impl Plane {
    fn insert(self, r: &Renderer, key: RtKey) {
        r.rt_add(key, vec![self.geom], self.lo, self.hi);
    }
}

fn vertex_colour([r, g, b]: [f32; 3]) -> u32 {
    let srgb = |x: f32| ((1.055 * x.powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8;
    u32::from_le_bytes([srgb(r), srgb(g), srgb(b), 255])
}

const BACK_ROUGHNESS: f32 = 0.28;
fn scene(ctx: &GpuContext, secondary: bool) -> (Renderer, [Plane; 3]) {
    room(ctx, secondary, None)
}

fn room(ctx: &GpuContext, secondary: bool, finishes: Option<(f32, f32)>) -> (Renderer, [Plane; 3]) {
    let (renderer, panels, _) = build_room(ctx, secondary, finishes, &[]);
    (renderer, panels)
}

fn build_room(
    ctx: &GpuContext,
    secondary: bool,
    finishes: Option<(f32, f32)>,
    path: &[f32],
) -> (Renderer, [Plane; 3], Vec<Plane>) {
    panel_room(ctx, secondary, finishes, path, true)
}

fn panel_room(
    ctx: &GpuContext,
    secondary: bool,
    finishes: Option<(f32, f32)>,
    path: &[f32],
    back_wall: bool,
) -> (Renderer, [Plane; 3], Vec<Plane>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut objects = Vec::new();
    let mut quad = |points: [Vec3; 4], material: u32, colour: u32, resident: bool| {
        let lo = points.into_iter().reduce(Vec3::min).unwrap() - Vec3::splat(0.001);
        let hi = points.into_iter().reduce(Vec3::max).unwrap() + Vec3::splat(0.001);
        let first_index = indices.len() as u32;
        let base_vertex = vertices.len() as u32;
        let kind = ObjectKind::Landmark; // exact sRGB on secondary rays, no tower windows
        vertices.extend(points.map(|p| Vertex {
            pos: p.to_array(),
            normal: 0,
            color: colour,
        }));
        indices.extend([0, 1, 2, 0, 2, 3]);
        if resident {
            let mut o = GpuObject::new(
                kind,
                lo.to_array(),
                hi.to_array(),
                first_index,
                6,
                base_vertex as i32,
            );
            o.material = material;
            objects.push(o);
        }
        Plane {
            geom: RtGeom {
                base_vertex,
                vertex_count: 4,
                first_index,
                index_count: 6,
                material,
                kind: kind as u32,
            },
            lo,
            hi,
        }
    };
    let black = GpuMaterial {
        flags: 0,
        base: [0.0, 0.0, 0.0, 1.0],
        ..GpuMaterial::vertex_colour()
    };
    let light = GpuMaterial {
        emissive: [4.0, 4.0, 4.0, 0.0],
        ..black
    };
    let mut materials = vec![black, light];
    let half_height = 5.0 * 30_f32.to_radians().tan();
    let y = |i: usize| 10.0 + half_height * (1.0 - 2.0 * i as f32 / N as f32);
    let p = Vec3::new;
    for (i, &sample) in SAMPLES.iter().enumerate() {
        // The second room has a fixed, neutral front wall. A narrow mirror
        // crosses eye level, with matte receivers above and below.
        let (_, [r, g, b], rough, metal) = if secondary {
            SAMPLES[if i == POLISHED || i == BRUSHED {
                POLISHED
            } else {
                WALL
            }]
        } else {
            sample
        };
        let rough = match finishes {
            Some((receiver, _)) if i == NEAR_LOW => receiver,
            Some((_, surround)) if i.abs_diff(NEAR_LOW) == 1 => surround,
            _ => rough,
        };
        let mut m = GpuMaterial {
            base: [r, g, b, 1.0],
            params: [rough, metal, 0.0, 0.0],
            ..black
        };
        if i == BRUSHED && !secondary && eo_render::look::shader_features().brushed_metal_active() {
            eo_render::finish::mark_brushed(&mut m);
        }
        let colour = vertex_colour([r, g, b]);
        let face = [
            p(-10.0, y(i + 1), -5.0),
            p(10.0, y(i + 1), -5.0),
            p(10.0, y(i), -5.0),
            p(-10.0, y(i), -5.0),
        ];
        quad(face, materials.len() as u32, colour, true);
        materials.push(m);
    }
    // The closed room intercepts rays missing the source, including grazing GGX rays.
    let front_z = if secondary { -5.1 } else { -5.0 };
    let corners: [_; 8] = std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { -10.0 } else { 10.0 },
            if i & 2 == 0 { -3.0 } else { 23.0 },
            if i & 4 == 0 { front_z } else { 4.0 },
        )
    });
    for face in [[0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] {
        quad(face.map(|i| corners[i]), 0, 0xff00_0000, true);
    }
    if back_wall {
        quad([4, 6, 7, 5].map(|i| corners[i]), 0, 0xff00_0000, true);
    }
    let mut sweep = Vec::new();
    let panels = if secondary {
        // Seal the front beyond the camera frustum. No environment should
        // enter the reflected conductor's continuation ray.
        quad([0, 1, 3, 2].map(|i| corners[i]), 0, 0xff00_0000, true);
        // Reuse the very same triangle buffer and vertex tint. Only the
        // material index changes between the two measurements.
        let paint = quad(
            [
                p(-5., 4., 3.),
                p(-5., 10.24, 3.),
                p(5., 10.24, 3.),
                p(5., 4., 3.),
            ],
            materials.len() as u32,
            vertex_colour(COPPER),
            false,
        );
        let mut copper = paint;
        copper.geom.material += 1;
        for metal in [0., 1.] {
            materials.push(GpuMaterial {
                base: [COPPER[0], COPPER[1], COPPER[2], 1.],
                params: [BACK_ROUGHNESS, metal, 0., 0.],
                ..black
            });
        }
        let blocker = quad(
            [
                p(-10., -3., 1.),
                p(-10., 23., 1.),
                p(10., 23., 1.),
                p(10., -3., 1.),
            ],
            0,
            0xff00_0000,
            false,
        );
        [paint, copper, blocker]
    } else {
        let mut strip = |x: f32, w: f32, z: f32, m| {
            quad(
                [
                    p(x - w, -3.0, z),
                    p(x - w, 23.0, z),
                    p(x + w, 23.0, z),
                    p(x + w, -3.0, z),
                ],
                m,
                0xff00_0000,
                false,
            )
        };
        sweep.extend(path.iter().map(|&x| strip(x, 0.65, 3.0, 1)));
        [
            strip(-3.0, 0.65, 3.0, 1),
            strip(3.0, 0.65, 3.0, 1),
            strip(0.0, 10.0, 1.5, 0),
        ]
    };
    let mut r = Renderer::from_init(
        ctx,
        &RendererInit {
            vertices: &vertices,
            indices: &indices,
            objects: &objects,
            materials: &materials,
            extra_vertices: 0,
            extra_indices: 0,
            groups: &[],
            hlod_enter_m: 0.0,
            hlod_exit_m: 0.0,
            kit_layers: 0,
            kit_res: 1,
            color_format: FORMAT,
            sample_count: 1,
            multiplier: 1,
            debug_ids: false,
            blend_first_object: 0,
        },
    )
    .unwrap();
    let sky = SkyOptions {
        clouds: false,
        fog: false,
        shafts: false,
        bloom: false,
        taa: false,
        lights: secondary,
        ..SkyOptions::default()
    };
    let lighting = LightingOptions {
        rt_gi: true,
        rt_reflect: true,
        ..LightingOptions::OFF
    };
    let opts = LookOptions {
        sky,
        lighting,
        ao: false,
        rt_shadows: true,
        rt_refine: true,
        rt_local_lights: secondary || r.look.options.rt_local_lights,
        radiance_cache: secondary,
        dynamic_lighting: secondary,
        interior_volumes: secondary,
        ..r.look.options
    };
    r.look.set_options(&ctx.device, opts);
    r.look.set_time_of_day(12.0);
    (r, panels, sweep)
}

struct Image {
    data: Vec<u8>,
    row: usize,
    fmt: wgpu::TextureFormat,
    w: usize,
    h: usize,
}

fn capture_dir() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("EO_METAL_CAPTURE_DIR")?);
    std::fs::create_dir_all(&path).unwrap();
    Some(path)
}

impl Image {
    // Fixed per-channel Reinhard and sRGB transfer for inspection only.
    // All assertions and CSV samples use the untouched linear textures.
    fn save(&self, name: &str) {
        let Some(dir) = capture_dir() else { return };
        let output = std::fs::File::create(dir.join(format!("{name}.png"))).unwrap();
        let mut enc = png::Encoder::new(output, self.w as u32, self.h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut bytes = Vec::with_capacity(self.w * self.h * 3);
        for y in 0..self.h {
            for x in 0..self.w {
                bytes.extend(self.pixel(x, y).truncate().to_array().map(|c| {
                    let v = c.max(0.) / (1. + c.max(0.));
                    let s = if v < 0.0031308 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    };
                    (255. * s).round() as u8
                }));
            }
        }
        enc.write_header()
            .unwrap()
            .write_image_data(&bytes)
            .unwrap();
    }

    fn region(&self, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) -> Vec3 {
        let count = xs.len() * ys.len();
        let mut sum = Vec3::ZERO;
        for y in ys {
            for x in xs.clone() {
                sum += self.pixel(x, y).truncate();
            }
        }
        sum / count as f32
    }
    fn read(ctx: &GpuContext, view: wgpu::TextureView) -> Self {
        let tex = view.texture();
        let (w, h, fmt) = (tex.width(), tex.height(), tex.format());
        let stride = if fmt == wgpu::TextureFormat::Rgba16Float {
            8
        } else {
            4
        };
        let row = (w * stride).div_ceil(256) * 256;
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * h),
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        ctx.queue.submit([enc.finish()]);
        Self {
            data: read_mapped(ctx, &buf).unwrap(),
            row: row as usize,
            fmt,
            w: w as usize,
            h: h as usize,
        }
    }

    fn pixel(&self, x: usize, y: usize) -> Vec4 {
        let l = &self.data[y * self.row..];
        use wgpu::TextureFormat::*;
        let c = match self.fmt {
            Rgba16Float => Vec4::from_array(
                [0, 2, 4, 6]
                    .map(|j| f16_value(u16::from_le_bytes([l[x * 8 + j], l[x * 8 + j + 1]]))),
            ),
            Rgb10a2Unorm => {
                let bits = u32::from_le_bytes(l[x * 4..x * 4 + 4].try_into().unwrap());
                let channel = |shift: u32| ((bits >> shift) & 1023) as f32 / 1023.;
                Vec4::new(channel(0), channel(10), channel(20), (bits >> 30) as f32 / 3.)
            }
            Rgba8Unorm => Vec4::from_array([0, 1, 2, 3].map(|j| l[x * 4 + j] as f32 / 255.0)),
            R32Float => Vec4::splat(f32::from_le_bytes(l[x * 4..x * 4 + 4].try_into().unwrap())),
            _ => panic!("unexpected attachment format {:?}", self.fmt),
        };
        assert!(c.is_finite(), "non-finite {:?} ({x}, {y})", self.fmt);
        c
    }

    fn center(&self, i: usize, right: bool) -> (usize, usize) {
        // Eye to virtual emitter = 2 * 5 m + 3 m. Project its center at ±3 m.
        let dx = (self.h as f32 * 1.5 / (30_f32.to_radians().tan() * 13.0)).round() as usize;
        let x = if right {
            self.w / 2 + dx
        } else {
            self.w / 2 - dx
        };
        (x, (2 * i + 1) * self.h / (2 * N))
    }

    fn patch(&self, i: usize, right: bool) -> Vec4 {
        let (x, y) = self.center(i, right);
        let mut sum = Vec4::ZERO;
        for yy in y - 3..y + 3 {
            for xx in x - 2..x + 2 {
                sum += self.pixel(xx, yy);
            }
        }
        sum / 24.0
    }

    // RMS distance in reflection pixels from the virtual emitter's center.
    fn width(&self, i: usize) -> f32 {
        let (x0, y0) = self.center(i, true);
        let (mut energy, mut moment) = (0.0, 0.0);
        for y in y0 - 3..y0 + 3 {
            for x in 0..self.w {
                let red = self.pixel(x, y).x.max(0.0);
                energy += red;
                moment += red * (x as f32 - x0 as f32).powi(2);
            }
        }
        (moment / energy.max(1e-8)).sqrt()
    }
}

struct Frame {
    ray: Image,
    z: Image,
    hdr: Image,
    indirect: [[f32; 3]; N],
    traced_return: [Vec4; N],
    incident: [Vec4; N],
    response: Vec<[f32; 3]>,
    motion: Vec<Motion>,
}

// Reopen and then switch off with the panel stationary. Measure the first
// frame that holds the threshold through the rest of the observation. Both
// thresholds use the same independent dark reading, so persistent ghosts
// cannot redefine the baseline. A missing ray has no meaningful T90.
fn ghost_time(
    samples: &[Motion],
    channel: usize,
    strip: usize,
    dark: f32,
    lit: f32,
    on: bool,
) -> String {
    let rise = lit - dark;
    if rise <= 1e-6 {
        return "NA".into();
    }
    let settled = samples
        .iter()
        .rposition(|sample| {
            let signal = (sample[channel][strip] - dark) / rise;
            if on { signal < 0.9 } else { signal.abs() > 0.1 }
        })
        .map_or(1, |last| last + 2);
    if settled > samples.len() {
        format!(">{}", samples.len())
    } else {
        settled.to_string()
    }
}

fn render_frame<'a>(ctx: &'a GpuContext, r: &'a Renderer) -> impl Fn() -> wgpu::TextureView + 'a {
    let mut cam = Camera::new(Vec3::new(0.0, 10.0, 0.0), 0.0, 0.0, W as f32 / H as f32);
    cam.fov_y_deg = 60.0;
    let targets = Targets::new(&ctx.device, W, H, FORMAT, 1);
    let out = ctx
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    move || {
        r.update(&ctx.queue, &cam);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        r.encode(&mut enc, &out, None, &targets.depth, None);
        ctx.queue.submit([enc.finish()]);
        targets.depth.clone()
    }
}

// Re-run only the composite over the exact same full-resolution G-buffer.
// Debug 1 returns B * E * AO. On a conductor B is the broad multiple-
// scattering return, and on the adjacent wall it is diffuse reflectance.
// Debug 3 returns the spatially upsampled traced irradiance. Each replay
// owns a fresh target and a separate submit for the shared view uniform.
fn measure_gi(ctx: &GpuContext, r: &Renderer, depth: &wgpu::TextureView, debug: u32) -> [Vec4; N] {
    let view = ctx
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("panel component"),
            size: wgpu::Extent3d {
                width: W,
                height: H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let gi = r.rt_gi().unwrap();
    let (light, z) = gi.result_views().unwrap();
    let mut input = gi.composite_input(&light, &z);
    input.debug = debug;
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    r.rt_composite()
        .unwrap()
        .encode(&mut enc, depth, &view, Some(input), None, None, None);
    ctx.queue.submit([enc.finish()]);
    let image = Image::read(ctx, view);
    std::array::from_fn(|i| {
        let sample = image.patch(i, true);
        assert!(
            sample.is_finite() && sample.w > 0.99,
            "missing GI at strip {i}"
        );
        sample
    })
}

fn exercise(ctx: &GpuContext, enabled: bool) -> (f32, f32) {
    let (r, [left, right, shutter]) = scene(ctx, false);
    let rt = r.rt_reflect().unwrap();
    let render = render_frame(ctx, &r);
    let diagnostics = capture_dir();
    let capture = || {
        let mut response = vec![];
        let mut motion = vec![];
        let mut last = None;
        const FRAMES: usize = 24;
        for frame in 1..=FRAMES {
            let frame_depth = render();
            let (rgb, depth) = rt.result_views().unwrap();
            let ray = Image::read(ctx, rgb);
            response.push([POLISHED, BRUSHED, CU].map(|i| ray.patch(i, true).x));
            if diagnostics.is_some() || frame == FRAMES {
                let hdr = Image::read(ctx, r.look.hdr_target(W, H));
                let gi = Image::read(ctx, r.rt_gi().unwrap().result_views().unwrap().0);
                if diagnostics.is_some() {
                    motion.push([&ray, &gi, &hdr].map(|img| TRACKED.map(|i| img.patch(i, true).x)));
                }
                if frame == FRAMES {
                    last = Some((ray, depth, hdr, gi, frame_depth));
                }
            }
        }
        let (ray, z, hdr, gi, frame_depth) = last.unwrap();
        let traced_return = measure_gi(ctx, &r, &frame_depth, 1);
        let incident = measure_gi(ctx, &r, &frame_depth, 3);
        let [a, c] = [GSlot::A, GSlot::C]
            .map(|slot| Image::read(ctx, r.rt_composite().unwrap().view(slot).unwrap()));
        let indirect = std::array::from_fn(|i| [&gi, &a, &c].map(|img| img.patch(i, true).x));
        Frame {
            indirect,
            traced_return,
            incident,
            ray,
            z: Image::read(ctx, z),
            hdr,
            response,
            motion,
        }
    };
    let mut off = right;
    off.geom.material = 0;
    off.insert(&r, PANEL);
    let dark = capture();
    left.insert(&r, PANEL);
    let a = capture();
    right.insert(&r, PANEL);
    let b = capture();
    let read = |slot| Image::read(ctx, r.rt_composite().unwrap().view(slot).unwrap());
    let [diffuse, response, specular, fresnel, sun] =
        [GSlot::A, GSlot::B, GSlot::C, GSlot::D, GSlot::K].map(read);
    shutter.insert(&r, SHUTTER);
    let hidden = capture();
    r.rt_remove(SHUTTER);
    let restored = capture();
    off.insert(&r, PANEL);
    let end = capture();
    if let Some(dir) = diagnostics {
        let profile = if enabled { "surface" } else { "legacy" };
        let mut file = std::fs::File::create(dir.join(format!("{profile}-motion.csv"))).unwrap();
        write!(file, "state,frame").unwrap();
        for channel in CHANNELS {
            for i in TRACKED {
                write!(file, ",{}_{channel}", SAMPLES[i].0).unwrap();
            }
        }
        writeln!(file).unwrap();
        let mut ghost = std::fs::File::create(dir.join(format!("{profile}-ghost.csv"))).unwrap();
        writeln!(
            ghost,
            "strip,channel,dark_red,restored_red,t90_on_frames,t90_off_frames"
        )
        .unwrap();
        for (j, i) in TRACKED.into_iter().enumerate() {
            let name = SAMPLES[i].0;
            for (k, channel) in CHANNELS.into_iter().enumerate() {
                let dark_red = dark.motion.last().unwrap()[k][j];
                let lit = restored.motion.last().unwrap()[k][j];
                let on = ghost_time(&restored.motion, k, j, dark_red, lit, true);
                let off = ghost_time(&end.motion, k, j, dark_red, lit, false);
                writeln!(ghost, "{name},{channel},{dark_red},{lit},{on},{off}").unwrap();
                if i == NEAR_LOW || i == NEAR_HIGH {
                    eprintln!("metal_panel {profile} {name} {channel} t90_on={on} t90_off={off}");
                }
            }
        }
        let mut patches =
            std::fs::File::create(dir.join(format!("{profile}-patches.csv"))).unwrap();
        writeln!(patches,"state,strip,roughness,ray_depth,ray_red,gi_red,pre_diffuse_red,pre_specular_red,hdr_red,delta_gi,delta_hdr,delta_full_gi,delta_return,delta_directional,delta_directional_g,delta_directional_b").unwrap();
        for (label, state) in [
            ("dark", &dark),
            ("left", &a),
            ("right", &b),
            ("hidden", &hidden),
            ("restored", &restored),
            ("off", &end),
        ] {
            for (i, &(name, _, rough, _)) in SAMPLES.iter().enumerate() {
                let [gi, a, c] = state.indirect[i];
                let [z, ray, hdr] =
                    [&state.z, &state.ray, &state.hdr].map(|img| img.patch(i, true).x);
                let broad = state.traced_return[i] - dark.traced_return[i];
                let direct = state.hdr.patch(i, true) - dark.hdr.patch(i, true) - broad;
                writeln!(
                    patches,
                    "{label},{name},{rough},{z},{ray},{gi},{a},{c},{hdr},{},{},{},{},{},{},{}",
                    gi - dark.indirect[i][0],
                    hdr - dark.hdr.patch(i, true).x,
                    state.incident[i].x - dark.incident[i].x,
                    broad.x,
                    direct.x,
                    direct.y,
                    direct.z
                )
                .unwrap();
            }
            state.hdr.save(&format!("{profile}-{label}"));
            state.ray.save(&format!("{profile}-{label}-reflected"));
            for (n, sample) in state.motion.iter().enumerate() {
                write!(file, "{label},{}", n + 1).unwrap();
                for value in sample.iter().flatten() {
                    write!(file, ",{value}").unwrap();
                }
                writeln!(file).unwrap();
            }
        }
    }

    eprintln!(
        "metal_panel surface_lighting={enabled} reflected_frames={} gi_frames={} shadow_frames={}",
        rt.stats().traced_frames,
        r.rt_gi().unwrap().stats().traced_frames,
        r.rt_shadow().unwrap().stats().traced_frames
    );
    for (i, &(name, _, rough, metal)) in SAMPLES.iter().enumerate() {
        let [a0, b0, c, d, k] =
            [&diffuse, &response, &specular, &fresnel, &sun].map(|img| img.patch(i, true));
        let z = b.z.patch(i, true).x;
        let ray = b.ray.patch(i, true).truncate();
        let hdr = b.hdr.patch(i, true).truncate();
        eprintln!(
            "metal_panel {name} rough={rough} metal={metal} diffuse={a0:?} factor={b0:?} specular={c:?} fresnel={d:?} sun={k:?} z={z:.3} reflected={ray:?} hdr={hdr:?}"
        );
        let gi = b.indirect[i][0];
        eprintln!(
            "metal_panel {name} gi_red={gi} delta_gi={} delta_hdr={}",
            gi - dark.indirect[i][0],
            hdr.x - dark.hdr.patch(i, true).x
        );
        assert!((c.w - rough).abs() < 0.002, "{name} roughness {}", c.w);
        assert!(a0.min_element() >= 0.0 && b0.min_element() >= 0.0 && c.min_element() >= 0.0);
        if rough < 0.5 {
            assert!((z - 5.0).abs() < 0.02, "{name}: mirror depth {z}");
        }
        if rough > 0.8 {
            assert!(
                z < 0.0 && c.truncate().max_element() > 0.0,
                "{name}: missing environment fallback"
            );
        }
    }
    for (j, i) in [POLISHED, BRUSHED, CU].into_iter().enumerate() {
        let right_red = |f: &Frame| f.ray.patch(i, true).x;
        let rise = right_red(&b) - right_red(&a);
        let fall = right_red(&restored) - right_red(&end);
        let t90 = |f: &Frame, start: f32, delta: f32| {
            f.response
                .iter()
                .rposition(|x| (x[j] - start) / delta < 0.90)
                .map_or(1, |k| k + 2)
        };
        let up = t90(&b, right_red(&a), rise);
        let down = t90(&end, right_red(&restored), -fall);
        let values = [&dark, &a, &b, &hidden, &restored, &end].map(right_red);
        eprintln!(
            "metal_panel {} raw_red={values:?} width_px={:.3} t90_move={up} t90_off={down}",
            SAMPLES[i].0,
            b.ray.width(i)
        );
        assert!(
            rise > 0.05 && fall > 0.05 && a.ray.patch(i, false).x > b.ray.patch(i, false).x + 0.05
        );
        assert!(right_red(&hidden) < 0.1 * right_red(&b) && right_red(&dark) < 0.1 * right_red(&b));
        assert!(
            b.hdr.patch(i, true).x > dark.hdr.patch(i, true).x + 0.02,
            "reflection missing in the composite"
        );
    }
    assert!(
        b.ray.width(BRUSHED) > 1.3 * b.ray.width(POLISHED),
        "brushing must broaden the reflection"
    );
    let copper = fresnel.patch(CU, true);
    let plastic = fresnel.patch(PAINT, true);
    assert!(
        copper.x > 1.35 * copper.z && copper.x > 5.0 * plastic.x,
        "copper's coloured specular must differ from paint"
    );
    assert!(
        (plastic.x - plastic.z).abs() < 0.01
            && response.patch(PAINT, true).x > response.patch(CU, true).x
    );
    assert!(
        b.hdr.patch(WALL, true).truncate().min_element() > 0.0,
        "untraced matte neighbor should retain light"
    );
    let unshadowed = sun.patch(PAINT, true);
    assert!(
        unshadowed.truncate().min_element() > 0.0 && unshadowed.w == 0.0,
        "closed room should occlude the direct sun, got {unshadowed:?}"
    );

    // Prefer the nearest two encoded roughnesses, but use the wider pair on
    // hardware that rounds both close samples to the same side of the cap.
    let (lo, hi) = [(NEAR_LOW, NEAR_HIGH), (8, 1)]
        .into_iter()
        .find(|&(lo, hi)| {
            specular.patch(lo, true).w <= rt.config.max_rough
                && specular.patch(hi, true).w > rt.config.max_rough
        })
        .expect("no measured roughness pair crosses the trace cap");
    assert!(b.z.patch(lo, true).x > 0.0 && b.z.patch(hi, true).x < 0.0);
    let gap = (b.hdr.patch(lo, true).x - b.hdr.patch(hi, true).x).abs();
    eprintln!(
        "metal_panel cutoff {:.7} / {:.7} red_gap={gap:.7}",
        specular.patch(lo, true).w,
        specular.patch(hi, true).w
    );
    (response.patch(BRUSHED, true).x, gap)
}

fn gpu() -> GpuContext {
    let opts = GpuOptions::default();
    let prev = rt_scene::wanted();
    rt_scene::set_wanted(true);
    let gpu = GpuContext::new(GpuContext::create_instance(&opts), None, opts);
    rt_scene::set_wanted(prev);
    gpu.expect("a GPU adapter is required")
}

// Compare finishes at the same camera ray and frame seeds. The row of
// interest and its two neighbours are coplanar. No light path from one
// row to the next exists in the black room.
#[derive(Clone, Copy, Debug)]
struct BoundarySample {
    dark: f32,
    incident: f32,
    directional: f32,
    rough: f32,
    ray_depth: f32,
}

fn boundary_sample(ctx: &GpuContext, receiver: f32, surround: f32) -> BoundarySample {
    let (r, [_, panel, _]) = room(ctx, false, Some((receiver, surround)));
    let render = render_frame(ctx, &r);
    let measure = |active: bool| {
        let mut light = panel;
        if !active {
            light.geom.material = 0;
        }
        light.insert(&r, PANEL);
        for _ in 0..23 {
            render();
        }
        let depth = render();
        let hdr = Image::read(ctx, r.look.hdr_target(W, H))
            .patch(NEAR_LOW, true)
            .x;
        let ret = measure_gi(ctx, &r, &depth, 1)[NEAR_LOW].x;
        let incident = measure_gi(ctx, &r, &depth, 3)[NEAR_LOW].x;
        (hdr, ret, incident)
    };
    let off = measure(false);
    let on = measure(true);
    let finish = Image::read(ctx, r.rt_composite().unwrap().view(GSlot::C).unwrap());
    let z = Image::read(ctx, r.rt_reflect().unwrap().result_views().unwrap().1);
    for i in [NEAR_LOW - 1, NEAR_LOW + 1] {
        assert!((finish.patch(i, true).w - surround).abs() < 0.002);
    }
    let sample = BoundarySample {
        dark: off.0,
        incident: on.2 - off.2,
        directional: on.0 - off.0 - (on.1 - off.1),
        rough: finish.patch(NEAR_LOW, true).w,
        ray_depth: z.patch(NEAR_LOW, true).x,
    };
    eprintln!("panel receiver={receiver} surround={surround} dark={off:?} lit={on:?} {sample:?}");
    assert!((sample.rough - receiver).abs() < 0.002);
    sample
}

fn panel_features(enclosed_light: bool) -> ShaderFeatures {
    ShaderFeatures {
        surface_lighting: true,
        enclosed_light,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        rt_refine: true,
        ..ShaderFeatures::NONE
    }
}

/// Toggle each class in front of a stationary wall. Opaque instances must
/// supply their own roughness and reflection response at the same pixels
/// before the shared trace, including with two-phase occlusion culling.
#[test]
fn physical_materials_receive_on_instanced_geometry() {
    use eo_agents::library::{CookOptions, Library, PeopleSource};
    use eo_render::props::GpuPropInstance;
    use eo_render::props_lib::{
        P_GLB_MAPS, P_TEX, PropLibrary, SURFACE_TAG_BARE_METAL, surface_tag_flags,
    };
    use eo_render::upload::Target;

    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let features = ShaderFeatures {
        physical_materials: true,
        stable_reflections: true,
        photoreal: true,
        aaa_buildings: eo_render::look::AAA_DETAIL,
        car_materials: true,
        car_finish: true,
        ..panel_features(false)
    };
    with_shader_features(features, || {
        let (mut r, [left, _, _]) = room(&ctx, false, None);
        left.insert(&r, PANEL);
        let options = LookOptions {
            physical_materials: true,
            stable_reflections: true,
            photoreal: true,
            aaa_buildings: eo_render::look::AAA_DETAIL,
            car_materials: 1,
            car_finish: 1,
            ..r.look.options
        };
        r.look.set_options(&ctx.device, options);

        let paths = eo_data::DataPaths::discover().expect("repo data");
        let js = eo_props::JsProps::load().unwrap();
        let ca = eo_data::CaStandards::load(&paths).unwrap();
        let lens = ca
            .metric_key("signal-lens-size", "circularNewFaces")
            .unwrap();
        use eo_render::props_lib2::{BOAT_BASE, LibExtras, dome_standards};
        let boats = eo_props::boats::load_bodies(&paths.repo_root).unwrap();
        let extras = LibExtras {
            boats: Some(&boats),
            ..Default::default()
        };
        let mut props = PropLibrary::cook_full(
            &paths.repo_root,
            &js,
            lens,
            &extras,
            dome_standards(&ca).unwrap(),
        )
        .unwrap();
        // A single tagged shaft with two finishes. The polished and oxidized
        // halves use the same mesh, material, light, normal and view angle.
        let model = eo_props::Model::SignPost as usize;
        let mesh = props.meshes[props.models[model].meshes[0] as usize];
        let vertex = mesh.base_vertex as usize + props.indices[mesh.first as usize] as usize;
        let mat = &mut props.materials[props.vertices[vertex].material as usize];
        mat.flags |= P_TEX | P_GLB_MAPS | surface_tag_flags(SURFACE_TAG_BARE_METAL);
        mat.params = [1., 1., 1., 0.];
        mat.layer = props.layers.len() as i32;
        let mut layer = props.layers[0].clone();
        let half = layer[2].len() / 8;
        for (i, texel) in layer[2].chunks_exact_mut(4).enumerate() {
            texel.copy_from_slice(if i < half {
                &[255, 84, 255, 255]
            } else {
                &[255, 210, 0, 255]
            });
        }
        props.layers.push(layer);
        r.attach_props(&ctx, &props).unwrap();
        let pole = GpuPropInstance {
            pos: [0., 8., -3.2],
            scale: [4., 4., 4.],
            model: model as u32,
            yaw: 0.,
            variant: 0,
            lamp: 0,
            slope: 0.,
            pad: 0,
        };
        let boat = GpuPropInstance {
            model: BOAT_BASE + 2,
            yaw: std::f32::consts::FRAC_PI_2,
            pos: [0., 9.45, -3.2],
            scale: [0.35; 3],
            ..pole
        };
        let p = r.props.get().unwrap();
        p.set_high_water(1);

        let cars = Library::load_opts(
            &paths.repo_root,
            Some(&eo_assets::default_cache_dir()),
            &PeopleSource::Off,
            CookOptions {
                car_materials: true,
                ..Default::default()
            },
        )
        .expect("vehicle library");
        r.attach_agents(&ctx, &cars).unwrap();
        let a = r.agents.get().unwrap();
        a.upload(
            &ctx.queue,
            &[eo_agents::GpuAgent {
                pos: [0., 9.2, -3.3],
                model: cars.model("sedan").unwrap(),
                rot: glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(),
                color: 0xff2b33a8,
                scale: 1.,
                ..Default::default()
            }],
        );
        let render = render_frame(&ctx, &r);
        let sample = |prop: Option<&GpuPropInstance>, car| {
            if let Some(instance) = prop {
                r.write(
                    &ctx.queue,
                    Target::PropInstances,
                    0,
                    bytemuck::bytes_of(instance),
                );
            }
            p.set_enabled(prop.is_some());
            a.set_enabled(car);
            render();
            render();
            [GSlot::C, GSlot::D]
                .map(|slot| Image::read(&ctx, r.rt_composite().unwrap().view(slot).unwrap()))
        };
        let limit = eo_render::rt_reflect::RtReflectConfig::default().max_rough;
        for occlusion in [false, true] {
            r.set_occlusion(occlusion);
            let [empty, _] = sample(None, false);
            for (kind, [surface, weight]) in [
                ("pole", sample(Some(&pole), false)),
                ("car", sample(None, true)),
                ("boat", sample(Some(&boat), false)),
            ] {
                if kind == "pole" {
                    let x = W as usize / 2;
                    let mut samples = [H as usize / 3, 2 * H as usize / 3]
                        .map(|y| (surface.pixel(x, y).w, weight.pixel(x, y).x));
                    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let [(metal_r, metal_w), (oxide_r, oxide_w)] = samples;
                    assert!((metal_r - 84. / 255.).abs() < 0.04, "{samples:?}");
                    assert!((oxide_r - 210. / 255.).abs() < 0.04, "{samples:?}");
                    assert!(metal_w > 2. * oxide_w, "metallic map ignored: {samples:?}");
                }
                let mut count = 0;
                for y in 0..H as usize {
                    for x in 0..W as usize {
                        let roughness = surface.pixel(x, y).w;
                        if (roughness - empty.pixel(x, y).w).abs() > 0.01
                            && (0.01..=limit).contains(&roughness)
                            && weight.pixel(x, y).truncate().max_element() >= 1e-3
                        {
                            count += 1;
                        }
                    }
                }
                eprintln!("{kind} (occlusion={occlusion}): {count} reflection pixels");
                assert!(
                    count > 50,
                    "{kind} missing from the shared reflection inputs"
                );
            }
        }
    });
}

#[test]
fn coplanar_finish_cannot_relight_the_receiver() {
    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let [satin, matte, positive] = with_shader_features(panel_features(true), || {
        [(0.62, 0.50), (0.62, 0.90), (0.90, 0.50)].map(|(r, s)| boundary_sample(&ctx, r, s))
    });
    // Finite panel quadrature at this fixed receiver, row 2, x=238..242.
    for (s, reference) in [(satin, 0.270563), (matte, 0.270563), (positive, 0.090191)] {
        assert!(s.dark.abs() < 1e-3, "synthetic fill {s:?}");
        assert!((s.incident / 0.872458 - 1.).abs() < 0.20, "{s:?}");
        assert!((s.directional / reference - 1.).abs() < 0.20, "{s:?}");
    }
    assert!((satin.incident - matte.incident).abs() < 0.001);
    assert!((satin.directional - matte.directional).abs() < 0.001);
    assert!(positive.directional < 0.5 * satin.directional);
}

#[test]
fn same_receiver_across_ray_cutoff() {
    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let [lo, hi] = with_shader_features(panel_features(true), || {
        // Use the adjacent binary16 values. Rounding both decimal probes
        // to nearest can otherwise select the same side of the boundary.
        [1228. / 2048., 1229. / 2048.].map(|r| boundary_sample(&ctx, r, 0.90))
    });
    assert!(lo.rough < 0.60 && hi.rough > 0.60);
    assert!(lo.ray_depth > 0. && hi.ray_depth < 0.);
    assert!((lo.incident - hi.incident).abs() < 0.001);
    assert!((lo.directional - hi.directional).abs() < 0.01);
    for s in [lo, hi] {
        assert!((s.directional / 0.294 - 1.).abs() < 0.20, "{s:?}");
    }
}

// Move the actual off-screen emitter every frame. The mirror image
// lies 5 + 8 metres from the camera. Track its centroid in linear HDR
// before display mapping, including the shutter and power transitions.
#[test]
fn reflection_follows_a_moving_panel() {
    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let path = (0..=48).map(|i| (i as f32 - 24.) / 8.).collect::<Vec<_>>();
    for enabled in [false, true] {
        let name = if enabled { "surface" } else { "legacy" };
        let features = ShaderFeatures {
            surface_lighting: enabled,
            ..panel_features(true)
        };
        with_shader_features(features, || {
            let (r, [_, right, shutter], panels) = build_room(&ctx, false, None, &path);
            let render = render_frame(&ctx, &r);
            panels[0].insert(&r, PANEL);
            for _ in 0..12 {
                render();
            }
            let mut csv = capture_dir().map(|d| {
                let mut f = std::fs::File::create(d.join(format!("{name}-sweep.csv"))).unwrap();
                writeln!(f, "frame,state,panel_m,expected_px,measured_px,mirror_peak,brushed_red,copper_red,paint_red").unwrap();
                f
            });
            let focal = H as f32 * 0.5 / 30f32.to_radians().tan();
            let mut worst = 0.0f32;
            let mut blocked = 0.0f32;
            for i in 0..72 {
                let state = match i {
                    0..=48 => "moving",
                    49..=54 => "blocked",
                    55..=65 => "restored",
                    _ => "off",
                };
                match i {
                    0..=48 => panels[i].insert(&r, PANEL),
                    49 => shutter.insert(&r, SHUTTER),
                    55 => r.rt_remove(SHUTTER),
                    66 => {
                        let mut off = right;
                        off.geom.material = 0;
                        off.insert(&r, PANEL);
                    }
                    _ => {}
                }
                render();
                let img = Image::read(&ctx, r.look.hdr_target(W, H));
                let x = path[i.min(48)];
                let expected = W as f32 * 0.5 + x * focal / 13.;
                let (_, y) = img.center(POLISHED, true);
                let (mut moment, mut sum, mut peak) = (0., 0., 0.0f32);
                for col in 0..img.w {
                    let red = img.pixel(col, y).x.max(0.);
                    peak = peak.max(red);
                    moment += (col as f32 + 0.5) * red;
                    sum += red;
                }
                let centroid = moment / sum.max(1e-6);
                if matches!(state, "moving" | "restored") {
                    assert!(peak > 1.0, "{name} frame {i} peak {peak}");
                    worst = worst.max((centroid - expected).abs());
                } else {
                    blocked = blocked.max(peak);
                }
                if let Some(file) = &mut csv {
                    let [b, c, p] = [BRUSHED, CU, PAINT].map(|k| img.patch(k, true).x);
                    writeln!(
                        file,
                        "{i},{state},{x},{expected},{centroid},{peak},{b},{c},{p}"
                    )
                    .unwrap();
                    img.save(&format!("{name}-sweep-{i:03}"));
                }
            }
            eprintln!("sweep {name} worst_px={worst} blocked_peak={blocked}");
            // A half-resolution ray texel spans two full-resolution pixels.
            assert!(worst <= 2.0, "{name} worst error {worst} px");
            assert!(blocked < 0.01, "{name} residual {blocked}");
        });
    }
}

// Hold a source still behind the camera, then move it across a brushed
// conductor. The interior is sealed, but the secondary mesh lacks its back
// wall. A ray missing the emitter must fall back to indoor light.
#[test]
fn physical_reflection_stability_preserves_motion() {
    check_reflection_motion(false);
}

#[test]
fn brushed_reflection_stability_preserves_motion() {
    check_reflection_motion(true);
}

fn check_reflection_motion(brushed_metal: bool) {
    use eo_render::interior_volumes::{IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume};

    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let [(before, old_strip), (after, new_strip)] = [false, true].map(|stable_reflections| {
        let features = ShaderFeatures {
            physical_materials: true,
            stable_reflections,
            brushed_metal,
            interior_volumes: true,
            ..panel_features(true)
        };
        with_shader_features(features, || {
            let (mut r, [left, right, _], _) = panel_room(&ctx, false, None, &[], false);
            let options = LookOptions {
                interior_volumes: true,
                physical_materials: true,
                stable_reflections,
                brushed_metal,
                ..r.look.options
            };
            r.look.set_options(&ctx.device, options);
            let room = InteriorVolume::from_basis(
                [-11., -6.],
                [1., 0.],
                [0., 1.],
                [22., 11.],
                -4.,
                24.,
                IV_SEAL_SKY | IV_SEAL_SUN,
            )
            .unwrap();
            r.set_interior_volumes(&ctx.queue, &[room]);
            let render = render_frame(&ctx, &r);
            left.insert(&r, PANEL);
            for _ in 0..16 {
                render();
            }
            if brushed_metal && stable_reflections {
                // A flat panel has the same macro normal from either side.
                // A view-dependent bend here also steers GI and shadow rays.
                let normals = Image::read(&ctx, r.rt_composite().unwrap().view(GSlot::N).unwrap());
                for side in [false, true] {
                    let pixel = normals.patch(BRUSHED, side);
                    let normal = pixel.truncate() * 2. - Vec3::ONE;
                    assert!(pixel.w > 0.5 && normal.distance(Vec3::Z) < 0.01,
                        "flat brushed receiver changed orientation across the frame {normal:?}");
                }
            }
            // Linear HDR before tone mapping, with TAA off. Measure temporal
            // variance per pixel so opposite errors cannot cancel spatially.
            let capture = || {
                render();
                Image::read(&ctx, r.look.hdr_target(W, H))
            };
            let frames: Vec<_> = (0..12).map(|_| capture()).collect();
            if capture_dir().is_some() {
                let mode = if stable_reflections {
                    "stable"
                } else {
                    "original"
                };
                for (i, image) in frames.iter().enumerate() {
                    image.save(&format!("brushed-{mode}-{i:02}"));
                }
            }
            let (cx, cy) = frames[0].center(BRUSHED, false);
            let variance = |xs: std::ops::Range<usize>, ys: std::ops::Range<usize>| {
                let count = xs.len() * ys.len() * frames.len();
                let mut sum = 0.;
                for y in ys {
                    for x in xs.clone() {
                        let red = |img: &Image| img.pixel(x, y).x;
                        let mean = frames.iter().map(red).sum::<f32>() / frames.len() as f32;
                        sum += frames
                            .iter()
                            .map(|img| (red(img) - mean).powi(2))
                            .sum::<f32>();
                    }
                }
                sum / count as f32
            };
            let highlight = variance(cx - 12..cx + 12, cy - 6..cy + 6);
            // Include the dark tails of the lobe, excluding the seams between finishes.
            let strip = variance(12..frames[0].w - 12, cy - 10..cy + 10);
            if stable_reflections {
                // Balance comes from opposite patches of the same receiver.
                // A flat, frozen or heavily delayed result cannot pass.
                let balance =
                    |img: &Image| img.patch(BRUSHED, true).x - img.patch(BRUSHED, false).x;
                let still = frames.iter().map(balance).sum::<f32>() / frames.len() as f32;
                right.insert(&r, PANEL);
                for _ in 0..4 {
                    render();
                }
                let moved = (5..=8)
                    .map(|frame| {
                        let image = capture();
                        image.save(&format!("brushed-moved-{frame:02}"));
                        balance(&image)
                    })
                    .sum::<f32>()
                    / 4.;
                eprintln!("brushed right minus left, stationary {still}, moved {moved}");
                assert!(
                    still < -0.05 && moved > -0.5 * still,
                    "stale or missing reflection"
                );
            }
            (highlight, strip)
        })
    });
    eprintln!("brushed strip variance, off {old_strip}, on {new_strip}");
    assert!(
        new_strip < 0.5 * old_strip,
        "unstable reflection across the brushed strip"
    );
    eprintln!("brushed temporal variance, off {before}, on {after}");
    assert!(
        after < 0.5 * before,
        "expected at least a halving of temporal variance"
    );
}

#[test]
fn materials_follow_an_offscreen_panel() {
    let ctx = gpu();
    if !ctx.ray_query {
        eprintln!("SKIP: {} has no inline ray queries", ctx.info.name);
        return;
    }
    let [(legacy, old_gap), (corrected, new_gap)] = [false, true].map(|surface_lighting| {
        let features = ShaderFeatures {
            surface_lighting,
            rt_gi: true,
            rt_reflect: true,
            rt_shadows: true,
            rt_refine: true,
            ..ShaderFeatures::NONE
        };
        with_shader_features(features, || exercise(&ctx, surface_lighting))
    });
    assert!(
        corrected > legacy + 1e-4,
        "brushed-metal multiple scattering did not reach the G-buffer"
    );
    assert!(
        new_gap < 0.5 * old_gap,
        "reflection transition still discontinuous: {old_gap} to {new_gap}"
    );
}

// Each result measures the secondary surface, before multiplying by the
// observer's own BRDF. Top and bottom are the neutral wall's GI irradiance.
struct Secondary {
    axis: Vec3,
    wing: Vec3,
    top: Vec3,
    bottom: Vec3,
}

fn reflected_finish(ctx: &GpuContext) {
    let (r, [paint, copper, blocker]) = scene(ctx, true);
    let render = render_frame(ctx, &r);
    let rt = r.rt_reflect().unwrap();
    let gi = r.rt_gi().unwrap();
    let cache = r.radiance_cache().unwrap();
    let measure = |name: &str, count: u64| {
        let before = (
            rt.stats().traced_frames,
            gi.stats().traced_frames,
            cache.stats().probes_updated,
        );
        for _ in 0..count {
            render();
        }
        assert_eq!(rt.stats().traced_frames - before.0, count);
        assert_eq!(gi.stats().traced_frames - before.1, count);
        assert!(cache.stats().probes_updated > before.2);
        let (rgb, z) = rt.result_views().unwrap();
        let ray = Image::read(ctx, rgb);
        let depth = Image::read(ctx, z);
        let bounce = Image::read(ctx, gi.result_views().unwrap().0);
        let (x, y) = (ray.w / 2, ray.h / 2);
        assert_eq!((ray.w, ray.h), (bounce.w, bounce.h));
        // The mirror image of the rear wall is 13 m away. 1/6 image
        // height sideways at 60 degrees puts the second patch 2.50 m
        // off axis on that wall. Both rays must start at the mirror.
        let wing_x = x + ray.h / 6;
        for u in [x, wing_x] {
            assert!((depth.pixel(u, y).x - 5.).abs() < 0.02);
        }
        let result = Secondary {
            axis: ray.pixel(x, y).truncate(),
            wing: ray.region(wing_x - 1..wing_x + 2, y..y + 3),
            // The image of the light in the rear plane falls above the
            // panel's top edge for the upper patch but inside for the lower.
            top: bounce.region(x / 2..3 * x / 2, 3..y / 4),
            bottom: bounce.region(x / 2..3 * x / 2, 2 * y - y / 4..2 * y - 3),
        };
        eprintln!(
            "metal_panel secondary {name} axis={:?} wing={:?} top={:?} bottom={:?} probes={}",
            result.axis,
            result.wing,
            result.top,
            result.bottom,
            cache.stats().probes_updated - before.2
        );
        if capture_dir().is_some() {
            ray.save(&format!("secondary-{name}-reflected"));
            bounce.save(&format!("secondary-{name}-irradiance"));
            Image::read(ctx, r.look.hdr_target(W, H)).save(&format!("secondary-{name}"));
        }
        result
    };

    copper.insert(&r, PANEL);
    let dark = measure("dark", 4);
    // The interior gather accepts down-aimed practicals (dir.y < -0.5).
    // The rear wall's center is well inside the flat cone (0.8 > 0.45).
    let lamp = interior_practical(
        [0., 10., -3.],
        [0., -0.6, 0.8],
        [1.; 3],
        160.,
        14.,
        0.1,
        INTERIOR_TUBE_X_KIND,
        true,
    );
    r.look.sky.set_shop_lights(&ctx.queue, &[lamp]);
    let metal = measure("copper", 20);
    let (lights, _) = r.look.sky.lights_readback(ctx).unwrap();
    assert_eq!(lights.len(), 1);
    let light = lights[0];
    assert!(light.dir[2] > light.cos_inner && light.intensity > 0.);
    paint.insert(&r, PANEL);
    let painted = measure("paint", 20);
    copper.insert(&r, PANEL);
    blocker.insert(&r, SHUTTER);
    let blocked = measure("blocked", 10);

    // Independent normal-incidence limits. At 6 m the lamp irradiance
    // is I / d² times the range window. A Lambert reflector returns
    // rho E / pi. The peak GGX return at V=L=N is F0 E / (4 pi r^4).
    // Allow for the shader's origin offset, quantized normals, the finite
    // texel footprint, and some diffuse interreflection on the paint.
    let e = light.intensity / 36. * (1. - (6. / light.range).powi(4)).powi(2);
    let lambert = Vec3::from_array(COPPER) * (e / std::f32::consts::PI);
    let peak = lambert / (4. * BACK_ROUGHNESS.powi(4));
    let peak_fraction = (metal.axis - dark.axis) / peak;
    let paint_fraction = painted.axis / lambert;
    eprintln!(
        "metal_panel secondary E={e:.6} peak_ratio={peak_fraction:?} lambert_ratio={paint_fraction:?}"
    );
    assert!(
        peak_fraction.min_element() > 0.75 && peak_fraction.max_element() < 1.10,
        "directional copper energy {peak_fraction:?}"
    );
    assert!(
        paint_fraction.min_element() > 0.90 && paint_fraction.max_element() < 1.25,
        "paint energy {paint_fraction:?}"
    );
    assert!(
        metal.wing.x < 0.5 * painted.wing.x && painted.wing.x > 0.5 * painted.axis.x,
        "lost directional response"
    );
    assert!(
        dark.axis.max_element() < 1e-4 && blocked.axis.max_element() < 1e-4,
        "reflections leak with the lamp off or the panel covered"
    );
    assert!(
        painted.top.x > dark.top.x + 1e-4 && metal.top.x < 0.8 * painted.top.x,
        "bare metal must not return the paint's diffuse lobe"
    );
    assert!(
        metal.bottom.x > metal.top.x + 1e-4 && metal.bottom.x > blocked.bottom.x + 1e-4,
        "directional lamp response did not reach the neutral receiver via GI"
    );
}

#[test]
fn secondary_copper_preserves_directional_light() {
    let ctx = gpu();
    assert!(
        ctx.ray_query,
        "GPU adapter {} needs inline ray queries",
        ctx.info.name
    );
    let features = ShaderFeatures {
        surface_lighting: true,
        dynamic_lighting: true,
        radiance_cache: true,
        interior_volumes: true,
        rt_gi: true,
        rt_reflect: true,
        rt_shadows: true,
        rt_refine: true,
        ..ShaderFeatures::NONE
    };
    with_shader_features(features, || reflected_finish(&ctx));
}
