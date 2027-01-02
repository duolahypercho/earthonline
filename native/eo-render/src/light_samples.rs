//! Opt-in readback of matching image patches across the actual frame graph.
//! The capture driver maps a single buffer after the frame has finished.
//! Normal gameplay has no sample allocation, copies, mapping, or waits.
use crate::{GpuContext, ambient_bake::f16_value, restir_di::evidence::motion, rt_composite::receiver_counts};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::Mutex;
use wgpu::{BufferUsages, TextureFormat as F};

const SIDE: u32 = 31;
const PITCH: u32 = 256;
const BYTES: u64 = (SIDE * PITCH) as u64;
// Raster + six G-buffer views + two reflection inputs + three GI
// inputs + composite, scene, resolved and display. Cache-only omits GI.
// Scene or wall probes include one DI input. Wall probes also capture two sun inputs.
// Preserve the original layout, including both AO banks. The optional
// tail follows AO and adds room for five sun, four lens and one depth view.
const MAX_LAYERS: usize = 19;
const GOLD_LAYERS: usize = 10;

fn sample_bytes(points: usize, gold: bool) -> u64 {
    let layers = MAX_LAYERS + if gold { GOLD_LAYERS } else { 0 };
    STATE + (BYTES * layers as u64 + ao::EXTRA_PER_POINT) * points as u64
}

fn layer_offset(layer: usize, points: usize, point: usize) -> u64 {
    let skip = if layer >= MAX_LAYERS { ao::EXTRA_PER_POINT * points as u64 } else { 0 };
    STATE + skip + BYTES * (layer * points + point) as u64
}

pub(crate) fn moving_gold_requested() -> bool {
    std::env::var("EO_WALL_LIGHT_TAPS").as_deref() == Ok("1")
        && std::env::var("EO_MOVING_GOLD_TAPS").as_deref() == Ok("1")
}
mod gi;
pub(crate) mod lamp_receivers;
pub(crate) mod clustered;
mod reflection;
pub(crate) mod ao;
const STATE: u64 = 256;

// Reuse the padding after the metering state for the actual uniforms
// consumed by the shadow composite. No extra allocation or submission.
const SUN: u64 = 96;
const _: () = assert!(crate::cine_post::CAM_STATE_BYTES <= SUN && SUN + 160 <= STATE);

pub(crate) fn sample_usage(usage: BufferUsages) -> BufferUsages {
    if moving_gold_requested() { usage | BufferUsages::COPY_SRC } else { usage }
}

fn sun_values(bytes: &[u8], serial: u64, shade_fix: bool, regional: bool) -> Result<Value> {
    let a: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes[SUN as usize..(SUN + 160) as usize]);
    ensure!(a.iter().flatten().all(|x| x.is_finite()), "invalid sun uniform");
    let debug = a[7][2] > 0. || a[7][3] > 0. || a[9][0] > 0. || a[9][3] > 0.;
    Ok(json!({"frame":serial, "key_dir":a[0], "key_strength":a[0][3], "cam_fwd":a[1],
        "inv_view_proj_cols":&a[2..6], "size":a[6], "shadow":a[8], "reach_m":a[9][1],
        "debug":debug, "shade_fix":shade_fix, "regional":regional}))
}

struct Layer {
    name: &'static str,
    format: F,
    size: [u32; 2],
    side: u32,
}
#[derive(Default)]
struct Frame {
    layers: Vec<Layer>,
    camera: bool,
    serial: u64,
    gold: bool,
    sun: Option<Value>,
    post: Option<Value>,
    composite: Option<(bool, bool)>,
    gi: Option<gi::Capture>,
    reflection: Option<reflection::Capture>,
    di: Option<motion::Capture>,
    di_extent: Option<[u32; 2]>,
    lamp_issue: Option<&'static str>,
    ao: Box<[Option<ao::Producer>; 2]>,
}
impl Frame {
    fn start(&mut self, gold: bool) {
        self.layers.clear();
        self.gi = None;
        self.reflection = None;
        self.di = None;
        self.di_extent = None;
        self.lamp_issue = None;
        self.camera = false;
        self.serial += 1;
        self.ao[(self.serial & 1) as usize] = None;
        self.gold = gold;
        self.sun = None;
        self.post = None;
        self.composite = None;
    }
}

pub struct Samples {
    uv: Vec<[f32; 2]>,
    wall_taps: bool,
    moving_gold_taps: bool,
    moving_gold_capture: std::sync::atomic::AtomicBool,
    buffer: wgpu::Buffer,
    clip_base: Option<u64>,
    lamp_base: Option<u64>,
    contact_base: Option<u64>,
    clustered_issue: Option<Mutex<Option<&'static str>>>,
    frame: Mutex<Frame>,
}

pub(crate) fn bytes_per_pixel(f: F) -> Option<usize> {
    match f {
        F::Rgba32Float => Some(16),
        F::Rgba16Float | F::Rg32Float => Some(8),
        F::R32Float
        | F::Rgb10a2Unorm
        | F::Rgba8Unorm
        | F::Rgba8UnormSrgb
        | F::Bgra8Unorm
        | F::Bgra8UnormSrgb => Some(4),
        _ => None,
    }
}

pub(crate) fn decode(f: F, p: &[u8]) -> [f32; 4] {
    match f {
        F::Rgba16Float => [0, 2, 4, 6].map(|i| f16_value(u16::from_le_bytes([p[i], p[i + 1]]))),
        F::Rgba32Float | F::Rg32Float | F::R32Float => {
            let mut v = [0., 0., 0., 1.];
            for (x, raw) in v.iter_mut().zip(p[..bytes_per_pixel(f).unwrap()].chunks_exact(4)) {
                *x = f32::from_le_bytes(raw.try_into().unwrap());
            }
            v
        }
        F::Rgb10a2Unorm => {
            let v = u32::from_le_bytes(p[..4].try_into().unwrap());
            [
                (v & 1023) as f32 / 1023.,
                ((v >> 10) & 1023) as f32 / 1023.,
                ((v >> 20) & 1023) as f32 / 1023.,
                (v >> 30) as f32 / 3.,
            ]
        }
        F::Bgra8Unorm | F::Bgra8UnormSrgb => [2, 1, 0, 3].map(|i| p[i] as f32 / 255.),
        _ => [0, 1, 2, 3].map(|i| p[i] as f32 / 255.),
    }
}
fn linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

impl Layer {
    // Both the patch statistics and its center pixel use linear light. SDR
    // display bytes carry an sRGB curve even on a plain Unorm surface.
    fn linear_sample(&self, bytes: &[u8]) -> [f32; 4] {
        let mut rgba = decode(self.format, bytes);
        if self.name == "display" && !matches!(self.format, F::Rgba16Float | F::R32Float) {
            for channel in &mut rgba[..3] {
                *channel = linear(*channel);
            }
        }
        rgba
    }
}

// Keep the same field of view for quarter/half-rate shading and full-rate
// color. Round to a physical texel, with one sample at the smallest mip.
fn patch_side(full: [u32; 2], size: [u32; 2]) -> u32 {
    let scale = (size[0] as f32 / full[0] as f32).min(size[1] as f32 / full[1] as f32);
    ((SIDE as f32 * scale).round() as u32).clamp(1, SIDE.min(size[0]).min(size[1]))
}

fn pixel(uv: [f32; 2], size: [u32; 2]) -> [u32; 2] {
    [0, 1].map(|i| ((uv[i] * size[i] as f32).round() as u32).min(size[i] - 1))
}

impl Layer {
    fn location(&self, uv: [f32; 2], full: [u32; 2]) -> ([u32; 2], [u32; 2]) {
        self.location_for(uv, full, true)
    }

    fn location_for(&self, uv: [f32; 2], full: [u32; 2], gold: bool) -> ([u32; 2], [u32; 2]) {
        // Match the composite's floor(p / 2) on an already addressed
        // raster pixel. Rounding the UV again moves odd pixels one texel.
        let half = full.map(|d| (d / 2).max(1));
        let half_sun = gold && self.name.starts_with("sun_") && self.size == half;
        let center = if gi::NAMES.contains(&self.name) || half_sun {
            let p = pixel(uv, full);
            [0, 1].map(|i| (p[i] / 2).min(self.size[i] - 1))
        } else {
            pixel(uv, self.size)
        };
        let origin = [0, 1].map(|i| center[i].saturating_sub(self.side / 2).min(self.size[i] - self.side));
        (origin, center)
    }

    // A one-pixel axis limits the square mean to one texel even when the
    // other axis has multiple donors. Include those in the same DI copy,
    // retaining the original patch origin and center for saved receipts.
    fn copy_rect(&self, origin: [u32; 2], uv: [f32; 2], full: [u32; 2], wall: bool) -> ([u32; 2], [u32; 2]) {
        if !wall || self.name != "restir_diffuse" {
            return (origin, [self.side; 2]);
        }
        let p = pixel(uv, full);
        let donor = [0, 1].map(|i| (p[i] / 2).min(self.size[i] - 1));
        let start = [0, 1].map(|i| origin[i].min(donor[i].saturating_sub(1)));
        let extent = [0, 1].map(|i| {
            (origin[i] + self.side).max((donor[i] + 2).min(self.size[i])) - start[i]
        });
        debug_assert!(extent[0] * bytes_per_pixel(self.format).unwrap() as u32 <= PITCH && extent[1] <= SIDE);
        (start, extent)
    }

    // Existing capture patches already cover every tap of the 2x2
    // composite footprint. Keep their addressed texels rather than
    // averaging a silhouette or silently rounding an odd full-rate pixel.
    fn wall_grid(&self, uv: [f32; 2], full: [u32; 2], bytes: &[u8], start: usize, gold: bool) -> Result<Value> {
        let full_pixel = pixel(uv, full);
        let (origin, usual) = self.location_for(uv, full, gold);
        let (origin, extent) = self.copy_rect(origin, uv, full, true);
        let half = full.map(|d| (d / 2).max(1));
        let center = if self.size == full {
            full_pixel
        } else if self.size == half {
            [0, 1].map(|i| (full_pixel[i] / 2).min(self.size[i] - 1))
        } else {
            usual
        };
        // A donor normal/finish at q*2 can be two full pixels away.
        let radius = if self.size == full && matches!(self.name, "normal" | "environment") {
            2
        } else {
            1
        };
        let bpp = bytes_per_pixel(self.format).unwrap();
        let mut rows = Vec::new();
        for y in center[1].saturating_sub(radius)..=center[1].saturating_add(radius).min(self.size[1]-1) {
            for x in center[0].saturating_sub(radius)..=center[0].saturating_add(radius).min(self.size[0]-1) {
                ensure!(x >= origin[0] && x < origin[0] + extent[0]
                    && y >= origin[1] && y < origin[1] + extent[1],
                    "wall donor outside captured patch: {}", self.name);
                let at = start + (y-origin[1]) as usize * PITCH as usize + (x-origin[0]) as usize * bpp;
                let rgba = self.linear_sample(bytes.get(at..at+bpp).ok_or_else(|| anyhow::anyhow!("wall donor bounds"))?);
                ensure!(rgba.iter().all(|x| x.is_finite()), "nonfinite wall donor: {}", self.name);
                rows.push(json!({"pixel":[x,y],"rgba":rgba}));
            }
        }
        Ok(json!({"full_pixel":full_pixel,"center":center,"rows":rows}))
    }
}

impl Samples {
    /// Normalized UVs in the same order as the readback patches.
    pub fn sample_coordinates(&self) -> &[[f32; 2]] {
        &self.uv
    }

    pub(crate) fn wall_diagnostics(&self) -> bool {
        self.wall_taps
    }

    pub(crate) fn moving_gold_diagnostics(&self) -> bool {
        self.moving_gold_taps && self.moving_gold_capture.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn moving_gold_configured(&self) -> bool {
        self.moving_gold_taps
    }

    // The play thread selects the submitted frame before encode. Other
    // entry points retain the explicit, always-on stage diagnostic.
    pub fn set_moving_gold_capture(&self, enabled: bool) {
        self.moving_gold_capture.store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn wall_pixels(&self, size: [u32; 2]) -> Vec<[u32; 2]> {
        if self.wall_taps {
            self.uv.iter().map(|&uv| pixel(uv, size)).collect()
        } else {
            Vec::new()
        }
    }

    pub fn new(d: &wgpu::Device, uv: Vec<[f32; 2]>) -> Result<Self> {
        ensure!(
            (1..=32).contains(&uv.len()) && uv.iter().flatten().all(|x| (0.0..=1.).contains(x)),
            "light samples need 1..32 normalized UV pairs"
        );
        let moving_gold_taps = moving_gold_requested();
        let base = sample_bytes(uv.len(), moving_gold_taps);
        let clip_base = motion::enabled().then_some(base.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64));
        let end = clip_base.map_or(base, |offset| offset + motion::bytes(uv.len()));
        let lamp_base = (clip_base.is_some() && lamp_receivers::requested()).then_some(end);
        let reference = clip_base.is_none() && clustered::requested() && !clustered::retained();
        let end = if reference { end + clustered::READBACK }
            else { lamp_base.map_or(end, |offset| offset + lamp_receivers::BYTES) };
        let contact_base = (!reference && receiver_counts::contact::requested()).then_some(end);
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear lighting samples"),
            size: contact_base.map_or(end, |offset| offset + receiver_counts::BYTES),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self {
            uv,
            wall_taps: std::env::var("EO_WALL_LIGHT_TAPS").as_deref() == Ok("1"),
            moving_gold_taps,
            moving_gold_capture: std::sync::atomic::AtomicBool::new(true),
            buffer,
            clip_base,
            lamp_base,
            contact_base,
            clustered_issue: reference.then(|| Mutex::new(Some("not_armed"))),
            frame: Mutex::new(Frame::default()),
        })
    }
    pub(crate) fn arm_contact(&self, renderer: &crate::Renderer) {
        if self.contact_base.is_some()
            && let Some(counts) = renderer.rt_composite.as_ref().and_then(|c| c.receiver_counts.as_ref())
            && let Some(frame) = crate::scene_light::recorded_frame().and_then(|n| n.checked_add(1))
        {
            counts.arm(frame, &self.buffer, &self.uv);
        }
    }

    /// Called on a saved clip draw after the renderer, before submission.
    /// These copies share the ordinary samples map and leave all other taps in place.
    pub fn capture_clip_di(&self, enc: &mut wgpu::CommandEncoder, renderer: &crate::Renderer) {
        self.stamp_clip_gi(renderer);
        if let Some(base) = self.clip_base {
            let capture = motion::capture(renderer, enc, &self.buffer, base, &self.uv);
            let mut frame = self.frame.lock().unwrap();
            frame.di = Some(capture);
            if let Some(offset) = self.lamp_base {
                if let Some(source) = &renderer.look.lamp_receivers {
                    enc.copy_buffer_to_buffer(source, 0, &self.buffer, offset, lamp_receivers::BYTES);
                } else {
                    frame.lamp_issue = renderer.look.lamp_receivers_unavailable.or(Some("no_lamp_binding"));
                }
            }
        }
    }

    pub(crate) fn begin(&self) {
        self.frame.lock().unwrap().start(self.moving_gold_diagnostics());
    }

    pub fn moving_gold_serial(&self) -> u64 {
        self.frame.lock().unwrap().serial
    }

    pub(crate) fn composite(&self, enc: &mut wgpu::CommandEncoder, look: &wgpu::Buffer,
        view: &wgpu::Buffer, shade_fix: bool, regional: bool) {
        use crate::rt_composite::RtCompositeView as View;
        let mut f = self.frame.lock().unwrap();
        if !f.gold || ![look,view].iter().all(|b| b.usage().contains(BufferUsages::COPY_SRC)) {
            return;
        }
        enc.copy_buffer_to_buffer(look, crate::look::SAMPLE_KEY, &self.buffer, SUN, 16);
        enc.copy_buffer_to_buffer(look, crate::look::SAMPLE_FORWARD, &self.buffer, SUN + 16, 16);
        enc.copy_buffer_to_buffer(look, crate::look::SAMPLE_INV_VP, &self.buffer, SUN + 32, 64);
        for (i, src) in [std::mem::offset_of!(View, size), std::mem::offset_of!(View, misc),
            std::mem::offset_of!(View, shadow), std::mem::offset_of!(View, shadow_dbg)].into_iter().enumerate() {
            enc.copy_buffer_to_buffer(view, src as u64, &self.buffer, SUN + 96 + i as u64 * 16, 16);
        }
        f.composite = Some((shade_fix, regional));
    }

    pub(crate) fn record_sun(&self, dispatch: u32, history_eligible: bool, contact: bool) {
        let mut f = self.frame.lock().unwrap();
        if f.gold {
            let serial = f.serial;
            f.sun = Some(json!({"frame":serial, "dispatch":dispatch, "bank":dispatch & 1,
                "history_eligible":history_eligible, "contact":contact}));
        }
    }

    pub(crate) fn record_post(&self, resolve: bool, wires: bool, cmaa2: bool, dof: bool, motion_blur: bool) {
        let mut f = self.frame.lock().unwrap();
        if f.gold {
            let serial = f.serial;
            f.post = Some(json!({"frame":serial, "resolve":resolve, "wires":wires,
                "cmaa2":cmaa2, "dof":dof, "motion_blur":motion_blur}));
        }
    }
    pub(crate) fn camera(&self, enc: &mut wgpu::CommandEncoder, state: &wgpu::Buffer) {
        enc.copy_buffer_to_buffer(state, 0, &self.buffer, 0, crate::cine_post::CAM_STATE_BYTES);
        self.frame.lock().unwrap().camera = true;
    }
    pub(crate) fn capture_di(
        &self,
        enc: &mut wgpu::CommandEncoder,
        view: Option<&wgpu::TextureView>,
        scene_capture: bool,
        active: (u32, u32),
    ) {
        if (scene_capture || self.wall_diagnostics()) && let Some(view) = view {
            // Match RestirDi::encode. The other parity regions are edge
            // irradiance and the rest of a DRS allocation can be stale.
            let tex = view.texture();
            let full = [active.0.clamp(1, tex.width()), active.1.clamp(1, tex.height())];
            self.capture_layer(enc, "restir_diffuse", view, Some(full));
        }
    }

    pub(crate) fn capture(
        &self,
        enc: &mut wgpu::CommandEncoder,
        name: &'static str,
        src: &wgpu::TextureView,
    ) {
        self.capture_layer(enc, name, src, None);
    }

    fn capture_layer(
        &self,
        enc: &mut wgpu::CommandEncoder,
        name: &'static str,
        src: &wgpu::TextureView,
        di_extent: Option<[u32; 2]>,
    ) {
        let tex = src.texture();
        if tex.sample_count() != 1
            || !tex.usage().contains(wgpu::TextureUsages::COPY_SRC)
            || bytes_per_pixel(tex.format()).is_none()
        {
            return;
        }
        let mut f = self.frame.lock().unwrap();
        let layer = f.layers.len();
        assert!(layer < MAX_LAYERS || (f.gold && layer < MAX_LAYERS + GOLD_LAYERS));
        // gi::Capture reads the original contiguous prefix directly.
        assert!(layer < MAX_LAYERS || !gi::NAMES.contains(&name));
        let allocation = [tex.width(), tex.height()];
        let (full, size) = if let Some(full) = di_extent {
            f.di_extent = Some(full);
            (full, full.map(|n| (n / 2).max(1)))
        } else {
            (f.layers.first().map_or(allocation, |raster| raster.size), allocation)
        };
        let side = patch_side(full, size).min(PITCH / bytes_per_pixel(tex.format()).unwrap() as u32);
        let info = Layer { name, format: tex.format(), size, side };
        for (i, &uv) in self.uv.iter().enumerate() {
            let (origin, _) = info.location_for(uv, full, f.gold);
            let ([x, y], [width, height]) = info.copy_rect(origin, uv, full, self.wall_taps);
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &self.buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: layer_offset(layer, self.uv.len(), i),
                        bytes_per_row: Some(PITCH),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        f.layers.push(info);
    }

    pub fn read(&self, ctx: &GpuContext) -> Result<Value> {
        let f = self.frame.lock().unwrap();
        let bytes = crate::read_mapped(ctx, &self.buffer)?;
        let mut result = json!({"frame":f.serial,"uv":self.uv,"layers":{}});
        let bytes = if let Some(at) = self.contact_base {
            let (ordinary, taps) = bytes.split_at(at as usize);
            let size = f.layers.first().map_or([0, 0], |l| l.size);
            result["contact_composite"] = receiver_counts::contact::decode(taps, f.serial, &self.uv, size)?;
            ordinary
        } else { &bytes[..] };
        if f.gold {
            result["sun_dispatch"] = json!(f.sun);
            result["post_stages"] = json!(f.post);
            if let Some((shade_fix, regional)) = f.composite {
                result["sun_composite"] = sun_values(&bytes, f.serial, shade_fix, regional)?;
            }
        }
        if f.camera {
            let s: Vec<f32> =
                bytemuck::pod_collect_to_vec(&bytes[..crate::cine_post::CAM_STATE_BYTES as usize]);
            result["meter"] = json!({"ev":s[0],"gain":s[1],"mean":s[2],"sun_e":s[3],"init":s[4],"k_shadow":s[5],"k_high":s[6],"lo":s[7],"held":s[10],"shade_k":s[11],"outdoor_held":s[16]});
        }
        for (j, l) in f.layers.iter().enumerate() {
            let mut patches = vec![];
            let full = if l.name == "restir_diffuse" {
                f.di_extent.ok_or_else(|| anyhow::anyhow!("missing active DI viewport"))?
            } else {
                f.layers[0].size
            };
            for (i, &uv) in self.uv.iter().enumerate() {
                let copied = layer_offset(j, self.uv.len(), i) as usize;
                let (start_xy, center) = l.location_for(uv, full, f.gold);
                let (origin, _) = l.copy_rect(start_xy, uv, full, self.wall_taps);
                let start = copied + (start_xy[1] - origin[1]) as usize * PITCH as usize
                    + (start_xy[0] - origin[0]) as usize * bytes_per_pixel(l.format).unwrap();
                let mut sums = [0f64; 4];
                let mut valid = 0;
                let mut y_sum = 0.;
                let mut y2 = 0.;
                for r in 0..l.side as usize {
                    for c in 0..l.side as usize {
                        let o = start + r * PITCH as usize + c * bytes_per_pixel(l.format).unwrap();
                        let rgba = l.linear_sample(&bytes[o..]);
                        ensure!(
                            rgba.iter().all(|x| x.is_finite()),
                            "nonfinite {} sample at {uv:?}",
                            l.name
                        );
                        if l.format == F::R32Float && rgba[0] > 0. {
                            valid += 1
                        }
                        for (sum, v) in sums.iter_mut().zip(rgba) {
                            *sum += v as f64
                        }
                        let y = 0.2126 * rgba[0] as f64
                            + 0.7152 * rgba[1] as f64
                            + 0.0722 * rgba[2] as f64;
                        y_sum += y;
                        y2 += y * y;
                    }
                }
                let n = (l.side * l.side) as f64;
                // Keep the addressed texel too. A 31-pixel mean can hide
                // a 2-pixel silhouette or mix different compact HDR scales.
                let at = start + (center[1] - start_xy[1]) as usize * PITCH as usize
                    + (center[0] - start_xy[0]) as usize * bytes_per_pixel(l.format).unwrap();
                let pixel = l.linear_sample(&bytes[at..]);
                let mut patch = json!({"origin":start_xy,"mean":sums.map(|s|s/n),"pixel":center,"rgba":pixel});
                if l.format == F::Rgba16Float {
                    let bits = [0, 2, 4, 6].map(|k| u16::from_le_bytes([bytes[at+k], bytes[at+k+1]]));
                    patch["rgba_f16_bits"] = json!(bits);
                }
                if l.name == "gi_depth" {
                    // Averaging packed donor keys or ownership bits is meaningless.
                    patch.as_object_mut().unwrap().remove("mean");
                } else if l.format == F::R32Float {
                    patch["valid_fraction"] = json!(valid as f64 / n);
                } else if matches!(
                    l.name,
                    "raster"
                        | "composite"
                        | "scene"
                        | "resolved"
                        | "post_resolve"
                        | "pre_dof"
                        | "pre_motion_blur"
                        | "post_motion_blur"
                        | "display"
                        | "environment"
                        | "direct"
                        | "ray_radiance"
                        | "gi_irradiance"
                ) {
                    patch["y"] = json!(y_sum / n);
                    patch["sigma"] = json!((y2 / n - (y_sum / n).powi(2)).max(0.).sqrt());
                }
                if self.wall_taps && matches!(l.name,
                    "raster" | "normal" | "indirect" | "diffuse_factor" | "environment" | "specular_factor"
                    | "direct" | "gi_irradiance" | "gi_depth" | "gi_moments" | "ray_radiance" | "ray_depth"
                    | "sun_visibility" | "sun_depth" | "restir_diffuse" | "cache_irradiance" | "cache_depth"
                    | "composite" | "scene" | "resolved" | "post_resolve" | "pre_dof"
                    | "pre_motion_blur" | "post_motion_blur" | "sun_trace_raw" | "sun_contact"
                    | "sun_temporal" | "sun_moments" | "sun_geometry" | "receiver_depth") {
                    patch["wall_grid"] = l.wall_grid(uv, full, &bytes, copied, f.gold)?;
                }
                patches.push(patch);
            }
            result["layers"][l.name] = json!({"size":l.size,"side":l.side,"format":format!("{:?}",l.format),"patches":patches});
        }
        if let Some(gi) = &f.gi {
            result["gi_route"] = gi.read(&f.layers, &self.uv, &bytes)?;
        }
        if let Some(r) = &f.reflection {
            result["reflection_filter"] = r.read(f.serial, &f.layers, &self.uv, &bytes)?;
        }
        if let (Some(base), Some(capture)) = (self.clip_base, &f.di) {
            let end = self.lamp_base.map_or(bytes.len(), |at| at as usize);
            result["di_clip"] = capture.read(f.serial, &self.uv, &bytes[base as usize..end])?;
            if self.lamp_base.is_some() {
                result["lamp_receivers"] = match f.lamp_issue {
                    Some(reason) => json!({"state":"unavailable","reason":reason,"frame":f.serial}),
                    None => lamp_receivers::decode(&bytes[end..], f.serial)?,
                };
            }
        }
        if let Some(issue) = &self.clustered_issue {
            let key = if clustered::sun::requested() { "sun_receivers" } else { "clustered_receivers" };
            result[key] = match *issue.lock().unwrap() {
                Some(reason) => json!({"state":"unavailable","scene_frame":f.serial,"reason":reason}),
                None => clustered::decode(&bytes[bytes.len() - clustered::READBACK as usize..],
                    f.serial, &self.uv, f.layers.first().map_or([0,0], |l| l.size))?,
            };
        }
        result["ao_producers"] = ao::report(&f, &self.uv, &bytes);
        Ok(result)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_gold_recovers_bound_sun_and_never_treats_cache_sampling_as_debug() {
        let mut bytes = [0u8; STATE as usize];
        let mut rows = [[0f32; 4]; 10];
        rows[0] = [0., 1., 0., 0.75];
        rows[4] = [3., 4., 5., 6.];
        rows[8] = [1., 0.5, 82., 127.];
        rows[9] = [0., 380., 1., -1.];
        bytes[SUN as usize..].copy_from_slice(bytemuck::cast_slice(&rows));
        let v = sun_values(&bytes, 29, true, false).unwrap();
        assert_eq!(v["frame"], 29);
        assert_eq!(v["shadow"], json!(rows[8]));
        assert_eq!(v["inv_view_proj_cols"][2], json!(rows[4]));
        assert_eq!(v["key_strength"], 0.75);
        assert_eq!(v["debug"], false);
        rows[9][3] = 1.;
        bytes[SUN as usize..].copy_from_slice(bytemuck::cast_slice(&rows));
        assert_eq!(sun_values(&bytes, 30, false, false).unwrap()["debug"], true);
        rows[8][1] = f32::NAN;
        bytes[SUN as usize..].copy_from_slice(bytemuck::cast_slice(&rows));
        assert!(sun_values(&bytes, 31, false, false).is_err());
    }

    #[test]
    fn light_samples_di_follows_the_current_scene_draw_without_wall_taps_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let device = &ctx.device;
        let mut samples = Samples::new(device, vec![[0.5, 0.5]]).unwrap();
        samples.wall_taps = false;
        let size = wgpu::Extent3d { width: 2, height: 2, depth_or_array_layers: 1 };
        let src = device.create_texture(&wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: F::Rgba16Float, view_formats: &[],
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        });
        let color = [0x4000u16, 0x3c00, 0x3800, 0x3c00];
        ctx.queue.write_texture(src.as_image_copy(), bytemuck::cast_slice(&[color; 4]),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: None }, size);
        let view = src.create_view(&Default::default());
        for (scene, current) in [(true, true), (true, false), (false, true)] {
            samples.begin();
            let mut enc = device.create_command_encoder(&Default::default());
            samples.capture(&mut enc, "raster", &view);
            samples.capture_di(&mut enc, current.then_some(&view), scene, (2, 2));
            ctx.queue.submit([enc.finish()]);
            let result = samples.read(&ctx).unwrap();
            let layers = result["layers"].as_object().unwrap();
            assert_eq!(layers.contains_key("restir_diffuse"), scene && current);
            if scene && current {
                assert_eq!(layers["restir_diffuse"]["size"], json!([1, 1]));
                let patch = &layers["restir_diffuse"]["patches"][0];
                assert_eq!(patch["rgba"], json!([2.0, 1.0, 0.5, 1.0]));
                assert!(patch.get("wall_grid").is_none());
            }
        }
    }

    #[test]
    fn light_samples_di_active_anchors_exclude_edges_and_stale_drs_texels_gpu() {
        use crate::ambient_bake::f16_bits;
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let device = &ctx.device;
        let uv = [[0., 0.], [0.25, 0.25], [0.5, 0.5], [0.75, 0.75], [1., 1.]];
        let mut samples = Samples::new(device, uv.to_vec()).unwrap();
        let size = wgpu::Extent3d { width: 7, height: 7, depth_or_array_layers: 1 };
        let src = device.create_texture(&wgpu::TextureDescriptor {
            label: None, size, mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2, format: F::Rgba16Float, view_formats: &[],
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        });
        let view = src.create_view(&Default::default());
        // Keep the same allocation as the viewport changes. Only the upper
        // left anchors have blue = 1. A packed edge or stale texel is bright.
        for (full, half) in [
            ([5, 5], [2, 2]), ([1, 1], [1, 1]), ([7, 1], [3, 1]),
            ([1, 7], [1, 3]), ([6, 5], [3, 2]), ([7, 7], [3, 3]),
        ] {
            let mut data = Vec::new();
            for y in 0..7 {
                for x in 0..7 {
                    let blue = if x < half[0] && y < half[1] { 1. }
                        else if x < full[0] && y < full[1] { 16. } else { 64. };
                    data.push([x as f32, y as f32, blue, 1.].map(f16_bits));
                }
            }
            ctx.queue.write_texture(src.as_image_copy(), bytemuck::cast_slice(&data),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(7 * 8), rows_per_image: None }, size);
            for wall in [false, true] {
                samples.wall_taps = wall;
                samples.begin();
                let mut enc = device.create_command_encoder(&Default::default());
                samples.capture(&mut enc, "raster", &view);
                samples.capture_di(&mut enc, Some(&view), !wall, (full[0], full[1]));
                ctx.queue.submit([enc.finish()]);
                let result = samples.read(&ctx).unwrap();
                let layers = &result["layers"];
                assert_eq!(layers["raster"]["size"], json!([7, 7]));
                let di = &layers["restir_diffuse"];
                assert_eq!(di["size"], json!(half));
                assert_eq!(di["side"], half[0].min(half[1]));
                for (i, point) in uv.into_iter().enumerate() {
                    let patch = &di["patches"][i];
                    let [x, y] = pixel(point, half);
                    assert_eq!(patch["pixel"], json!([x, y]));
                    assert_eq!(patch["rgba"], json!([x as f32, y as f32, 1., 1.]), "{full:?} {point:?}");
                    assert_eq!(patch["mean"][2], 1., "edge in patch at {full:?} {point:?}");
                    assert_eq!(patch.get("wall_grid").is_some(), wall);
                    if !wall { continue; }
                    let grid = &patch["wall_grid"];
                    let p = pixel(point, full);
                    let center = [0, 1].map(|k| (p[k] / 2).min(half[k] - 1));
                    assert_eq!(grid["full_pixel"], json!(p));
                    assert_eq!(grid["center"], json!(center));
                    let rows = grid["rows"].as_array().unwrap();
                    let mut next = 0;
                    for y in 0..half[1] {
                        for x in 0..half[0] {
                            if x.abs_diff(center[0]) <= 1 && y.abs_diff(center[1]) <= 1 {
                                assert_eq!(rows[next]["pixel"], json!([x, y]));
                                assert_eq!(rows[next]["rgba"], json!([x as f32, y as f32, 1., 1.]));
                                next += 1;
                            }
                        }
                    }
                    assert_eq!(next, rows.len());
                }
            }
        }
    }

    #[test]
    fn light_samples_wall_grid_uses_exact_odd_full_pixel_and_half_donors() {
        let layer = Layer { name: "ray_radiance", format: F::Rgba32Float, size: [6,6], side: 6 };
        let mut bytes = vec![0u8; BYTES as usize];
        for y in 0..6u32 {
            for x in 0..6u32 {
                let at = (y * PITCH + x * 16) as usize;
                let rgba = [(x + 10*y) as f32, 0., 0., 1.];
                bytes[at..at+16].copy_from_slice(bytemuck::bytes_of(&rgba));
            }
        }
        let grid = layer.wall_grid([5./12.,7./12.], [12,12], &bytes, 0, false).unwrap();
        assert_eq!(grid["full_pixel"], json!([5,7]));
        assert_eq!(grid["center"], json!([2,3]));
        let rows=grid["rows"].as_array().unwrap();
        assert_eq!(rows.len(),9);
        assert_eq!(rows[0]["pixel"], json!([1,2]));
        assert_eq!(rows[0]["rgba"], json!([21.,0.,0.,1.]));
        assert_eq!(rows[4]["rgba"], json!([32.,0.,0.,1.]));
        assert_eq!(rows[8]["rgba"], json!([43.,0.,0.,1.]));
    }

    #[test]
    fn moving_gold_tail_preserves_legacy_ao_and_rejects_stale_stages() {
        for n in [1, 32] {
            let legacy = STATE + (19 * BYTES + ao::EXTRA_PER_POINT) * n as u64;
            assert_eq!(sample_bytes(n, false), legacy);
            assert_eq!(layer_offset(18, n, n-1) + BYTES, legacy - ao::EXTRA_PER_POINT * n as u64);
            assert_eq!(layer_offset(19, n, 0), legacy);
            assert_eq!(layer_offset(28, n, n-1) + BYTES, sample_bytes(n, true));
        }
        let sun = Layer { name:"sun_depth", format:F::R32Float, size:[960,540], side:16 };
        let uv = [5./1920., 7./1080.];
        assert_eq!(sun.location_for(uv, [1920,1080], false).1, pixel(uv, sun.size));
        assert_eq!(sun.location_for(uv, [1920,1080], true).1, [2,3]);
        let mut f = Frame::default();
        f.start(true);
        f.sun = Some(json!({"frame":1}));
        f.post = Some(json!({"frame":1}));
        f.start(true);
        assert!(f.gold && f.sun.is_none() && f.post.is_none());
        f.start(false);
        assert!(!f.gold && f.serial == 3);
    }

    #[test]
    fn moving_gold_sun_geometry_keeps_the_exact_half_rate_donor_quad() {
        // Odd full-rate coordinates address the preceding half-rate ray.
        let g = Layer { name: "sun_geometry", format: F::Rgba32Float, size: [6, 6], side: 6 };
        let mut bytes = vec![0u8; BYTES as usize];
        for y in 0..6u32 {
            for x in 0..6u32 {
                let at = (y * PITCH + x * 16) as usize;
                let value = [0., 1., 0., (x + 10 * y) as f32];
                bytes[at..at + 16].copy_from_slice(bytemuck::bytes_of(&value));
            }
        }
        let uv = [5. / 12., 7. / 12.];
        assert_eq!(g.location(uv, [12, 12]).1, [2, 3]);
        let grid = g.wall_grid(uv, [12, 12], &bytes, 0, true).unwrap();
        assert_eq!(grid["full_pixel"], json!([5, 7]));
        let rows = grid["rows"].as_array().unwrap();
        for (pixel, z) in [([2, 3], 32.), ([3, 3], 33.), ([2, 4], 42.), ([3, 4], 43.)] {
            let row = rows.iter().find(|row| row["pixel"] == json!(pixel)).unwrap();
            assert_eq!(row["rgba"], json!([0., 1., 0., z]));
        }
    }

    #[test]
    fn light_samples_display_preserves_linear_hdr_highlights_and_shadows() {
        let layer = Layer { name: "display", format: F::Rgba16Float, size: [1, 1], side: 1 };
        assert_eq!(layer.linear_sample(&[0, 64, 0, 56, 0, 52, 0, 56]), [2., 0.5, 0.25, 0.5]);
    }

    #[test]
    fn light_samples_display_decodes_sdr_rgb_once_and_leaves_alpha_and_scene_alone() {
        for format in [F::Rgba8UnormSrgb, F::Bgra8UnormSrgb, F::Rgba8Unorm, F::Bgra8Unorm] {
            let layer = Layer { name: "display", format, size: [1, 1], side: 1 };
            let bytes = [128; 4];
            let rgba = layer.linear_sample(&bytes);
            assert!(rgba[..3].iter().all(|c| (*c - 0.2158605).abs() < 1e-6));
            assert_eq!(rgba[3], 128. / 255.);
            let scene = Layer { name: "scene", ..layer };
            assert_eq!(scene.linear_sample(&bytes), [128. / 255.; 4]);
        }
    }

    #[test]
    fn light_samples_clip_at_edges_and_decode_hdr_and_gbuffer() {
        let full = [1920, 1080];
        assert_eq!(patch_side(full, full), 31);
        assert_eq!(patch_side(full, [960, 540]), 16);
        assert_eq!(patch_side(full, [480, 270]), 8);
        assert_eq!(patch_side(full, [1, 1]), 1);
        let raster = Layer { name: "raster", format: F::Rgba16Float, size: full, side: 31 };
        assert_eq!(raster.location([1., 0.], full).0, [1889, 0]);
        assert_eq!(raster.location([0.5, 0.5], full).0, [945, 525]);
        assert_eq!(
            decode(F::Rgba16Float, &[0, 60, 0, 64, 0, 56, 0, 0]),
            [1., 2., 0.5, 0.]
        );
        assert_eq!(
            decode(F::Rgb10a2Unorm, &0xc00003ffu32.to_le_bytes()),
            [1., 0., 0., 1.]
        );
        assert!((linear(0.5) - 0.21404114).abs() < 1e-6);
    }
}
