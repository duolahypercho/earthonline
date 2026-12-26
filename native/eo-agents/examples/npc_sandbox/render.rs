//! Pure-CPU 3D analytical software renderer, contact-sheet compositor,
//! top-down block detour map renderer, and 1600x1000 cohort dashboard charts.
//!
//! Strictly CPU-only software renderer: uses exact ray-capsule, ray-sphere, ray-box, and
//! sloped curb/ground plane intersections with 2x2 supersampling (SSAA) for
//! razor-sharp silhouettes, studio lighting, expressive facial features driven
//! by `FacialController`, soft drop shadows, planted-foot contact rings, and
//! 3-tier gaze/heading vectors.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result};
use eo_agents::morphs::{
    AK_BROW_DOWN_L, AK_BROW_DOWN_R, AK_BROW_INNER_UP, AK_BROW_OUTER_UP_L, AK_BROW_OUTER_UP_R,
    AK_CHEEK_SQUINT_L, AK_CHEEK_SQUINT_R, AK_EYE_BLINK_L, AK_EYE_BLINK_R, AK_EYE_SQUINT_L,
    AK_EYE_SQUINT_R, AK_EYE_WIDE_L, AK_EYE_WIDE_R, AK_JAW_OPEN, AK_MOUTH_CLOSE, AK_MOUTH_FROWN_L,
    AK_MOUTH_FROWN_R, AK_MOUTH_FUNNEL, AK_MOUTH_PRESS_L, AK_MOUTH_PRESS_R, AK_MOUTH_PUCKER,
    AK_MOUTH_ROLL_LOWER, AK_MOUTH_SMILE_L, AK_MOUTH_SMILE_R, AK_MOUTH_STRETCH_L,
    AK_MOUTH_STRETCH_R, AK_NOSE_SNEER_L, AK_NOSE_SNEER_R, FacialOutput, VI_AA, VI_FF, VI_O, VI_PP,
    VI_U,
};
use eo_agents::pose_pool::{
    J_HEAD, J_L_CALF, J_L_CLAV, J_L_FARM, J_L_FOOT, J_L_HAND, J_L_THIGH, J_L_TOE, J_L_UARM,
    J_LEYE, J_NECK, J_PELVIS, J_R_CALF, J_R_CLAV, J_R_FARM, J_R_FOOT, J_R_HAND, J_R_THIGH,
    J_R_TOE, J_R_UARM, J_REYE, J_SPINE, J_SPINE1, J_SPINE2,
};
use eo_sim::output::{HeldPropKind, NpcReactionKind};
use glam::{Quat, Vec3};

use crate::font::{draw_pill_label, draw_text, draw_text_shadow, text_width};
use crate::rig::RenderedActor;
use crate::world::{CURB_HEIGHT_M, ROAD_HALF_W, SandboxWorld, SurfaceKind};

/// Distinct muted editorial color palette for tracked pedestrians (P1..P5).
pub const CITIZEN_PALETTE: [[f32; 3]; 6] = [
    [0.29, 0.51, 0.68], // P1 muted slate blue
    [0.74, 0.45, 0.34], // P2 muted terracotta
    [0.36, 0.60, 0.47], // P3 muted sage green
    [0.64, 0.46, 0.68], // P4 muted plum
    [0.72, 0.59, 0.32], // P5 muted ochre
    [0.44, 0.56, 0.62], // P6 muted steel teal
];

/// High-contrast accent palette for the scripted player/subject actor.
pub const PLAYER_ACCENT: [f32; 3] = [0.92, 0.24, 0.26];

/// Stylized 3D car rendered in street-incident & emergency scenarios (S2, S9).
#[derive(Clone, Copy, Debug)]
pub struct SceneCar {
    pub pos: Vec3,
    pub heading: f32,
    pub len: f32,
    pub wid: f32,
    pub color: [f32; 3],
    pub door_open: f32,
    pub passenger_door_open: f32,
    pub driver_seated: Option<[f32; 3]>,
    pub passenger_seated: Option<[f32; 3]>,
    pub is_police: bool,
    pub lightbar_phase: f32,
    pub headlights_on: bool,
    pub horn_ring: bool,
}

impl Default for SceneCar {
    fn default() -> Self {
        Self {
            pos: Vec3::ZERO,
            heading: 0.0,
            len: 4.5,
            wid: 1.9,
            color: [0.30, 0.37, 0.48],
            door_open: 0.0,
            passenger_door_open: 0.0,
            driver_seated: None,
            passenger_seated: None,
            is_police: false,
            lightbar_phase: 0.0,
            headlights_on: false,
            horn_ring: false,
        }
    }
}

/// Stylized 3D street & retail props rendered cleanly in real-earth scenarios (S9, S10).
#[derive(Clone, Copy, Debug)]
pub enum SceneProp {
    /// Metallic wire shopping cart with caster wheels, handle, and optional packed belongings.
    ShoppingCart {
        pos: Vec3,
        heading: f32,
        has_belongings: bool,
        accent: [f32; 3],
    },
    /// Bay Market retail checkout counter with glowing POS cash register, sliding cash drawer,
    /// and silent-alarm indicator.
    CheckoutCounter {
        pos: Vec3,
        heading: f32,
        register_open: bool,
        alarm_flash: bool,
    },
    /// Retail aisle shelving backdrop with colorful packaged goods blocks.
    StoreShelving {
        pos: Vec3,
        heading: f32,
        length: f32,
    },
}

/// Complete 3D frame payload captured at one timestamp for a panel.
#[derive(Clone, Debug)]
pub struct FrameScene {
    pub time_s: f32,
    pub camera_eye: Vec3,
    pub camera_target: Vec3,
    pub fov_y_deg: f32,
    pub rain_intensity: f32,
    pub actors: Vec<RenderedActor>,
    pub cars: Vec<SceneCar>,
    pub props: Vec<SceneProp>,
}

/// Simple RGB8 canvas for contact sheets, top-down maps, and dashboard charts.
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl Canvas {
    pub fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px[0] = bg[0];
            px[1] = bg[1];
            px[2] = bg[2];
        }
        Self { w, h, rgb }
    }

    #[inline]
    pub fn set_px(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.rgb[i] = c[0];
            self.rgb[i + 1] = c[1];
            self.rgb[i + 2] = c[2];
        }
    }

    #[inline]
    pub fn blend_px(&mut self, x: i32, y: i32, c: [u8; 3], a: f32) {
        if a <= 0.002 || x < 0 || y < 0 || (x as usize) >= self.w || (y as usize) >= self.h {
            return;
        }
        let a = a.clamp(0.0, 1.0);
        let inv = 1.0 - a;
        let i = (y as usize * self.w + x as usize) * 3;
        self.rgb[i] = (self.rgb[i] as f32 * inv + c[0] as f32 * a).round() as u8;
        self.rgb[i + 1] = (self.rgb[i + 1] as f32 * inv + c[1] as f32 * a).round() as u8;
        self.rgb[i + 2] = (self.rgb[i + 2] as f32 * inv + c[2] as f32 * a).round() as u8;
    }

    pub fn fill_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        let rx0 = x0.max(0);
        let ry0 = y0.max(0);
        let rx1 = (x0 + w).min(self.w as i32);
        let ry1 = (y0 + h).min(self.h as i32);
        for y in ry0..ry1 {
            for x in rx0..rx1 {
                self.set_px(x, y, c);
            }
        }
    }

    pub fn stroke_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, c: [u8; 3]) {
        self.fill_rect(x0, y0, w, 1, c);
        self.fill_rect(x0, y0 + h - 1, w, 1, c);
        self.fill_rect(x0, y0, 1, h, c);
        self.fill_rect(x0 + w - 1, y0, 1, h, c);
    }

    /// Anti-aliased thick 2D line segment using signed distance to segment.
    pub fn draw_line_aa(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, c: [u8; 3], alpha: f32) {
        let min_x = (x0.min(x1) - thickness - 2.0).floor() as i32;
        let max_x = (x0.max(x1) + thickness + 2.0).ceil() as i32;
        let min_y = (y0.min(y1) - thickness - 2.0).floor() as i32;
        let max_y = (y0.max(y1) + thickness + 2.0).ceil() as i32;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        let half = thickness * 0.5;
        for py in min_y.max(0)..=max_y.min(self.h as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(self.w as i32 - 1) {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let t = if len2 > 1e-6 {
                    (((fx - x0) * dx + (fy - y0) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = x0 + t * dx;
                let cy = y0 + t * dy;
                let dist = (fx - cx).hypot(fy - cy);
                let cov = (half + 0.75 - dist).clamp(0.0, 1.0);
                if cov > 0.01 {
                    self.blend_px(px, py, c, cov * alpha);
                }
            }
        }
    }

    pub fn draw_arrow_2d(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, thickness: f32, head_len: f32, c: [u8; 3]) {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len = dx.hypot(dy);
        if len < 2.0 {
            return;
        }
        let ux = dx / len;
        let uy = dy / len;
        let px = -uy;
        let py = ux;
        let shaft_end_x = x1 - ux * (head_len * 0.65).min(len * 0.45);
        let shaft_end_y = y1 - uy * (head_len * 0.65).min(len * 0.45);
        self.draw_line_aa(x0, y0, shaft_end_x, shaft_end_y, thickness, c, 0.96);
        let hl = head_len.min(len * 0.55);
        let hw = hl * 0.48;
        let b1x = x1 - ux * hl + px * hw;
        let b1y = y1 - uy * hl + py * hw;
        let b2x = x1 - ux * hl - px * hw;
        let b2y = y1 - uy * hl - py * hw;
        self.fill_triangle(x1, y1, b1x, b1y, b2x, b2y, c);
    }

    pub fn fill_circle_aa(&mut self, cx: f32, cy: f32, r: f32, c: [u8; 3], alpha: f32) {
        let x0 = (cx - r - 1.5).floor() as i32;
        let x1 = (cx + r + 1.5).ceil() as i32;
        let y0 = (cy - r - 1.5).floor() as i32;
        let y1 = (cy + r + 1.5).ceil() as i32;
        for py in y0.max(0)..=y1.min(self.h as i32 - 1) {
            for px in x0.max(0)..=x1.min(self.w as i32 - 1) {
                let d = (px as f32 + 0.5 - cx).hypot(py as f32 + 0.5 - cy);
                let cov = (r + 0.6 - d).clamp(0.0, 1.0);
                if cov > 0.01 {
                    self.blend_px(px, py, c, cov * alpha);
                }
            }
        }
    }

    pub fn fill_triangle(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, x2: f32, y2: f32, c: [u8; 3]) {
        let min_x = x0.min(x1).min(x2).floor() as i32;
        let max_x = x0.max(x1).max(x2).ceil() as i32;
        let min_y = y0.min(y1).min(y2).floor() as i32;
        let max_y = y0.max(y1).max(y2).ceil() as i32;
        let edge = |ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32| (px - ax) * (by - ay) - (py - ay) * (bx - ax);
        let area = edge(x0, y0, x1, y1, x2, y2);
        if area.abs() < 1e-4 {
            return;
        }
        let sign = area.signum();
        for py in min_y.max(0)..=max_y.min(self.h as i32 - 1) {
            for px in min_x.max(0)..=max_x.min(self.w as i32 - 1) {
                let fx = px as f32 + 0.5;
                let fy = py as f32 + 0.5;
                let w0 = edge(x1, y1, x2, y2, fx, fy) * sign;
                let w1 = edge(x2, y2, x0, y0, fx, fy) * sign;
                let w2 = edge(x0, y0, x1, y1, fx, fy) * sign;
                if w0 >= -0.2 && w1 >= -0.2 && w2 >= -0.2 {
                    self.set_px(px, py, c);
                }
            }
        }
    }

    pub fn blit(&mut self, dst_x: usize, dst_y: usize, src: &Canvas) {
        for y in 0..src.h {
            if dst_y + y >= self.h {
                break;
            }
            let row_w = src.w.min(self.w.saturating_sub(dst_x));
            let src_i = y * src.w * 3;
            let dst_i = ((dst_y + y) * self.w + dst_x) * 3;
            self.rgb[dst_i..dst_i + row_w * 3].copy_from_slice(&src.rgb[src_i..src_i + row_w * 3]);
        }
    }

    pub fn save_png(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        let mut encoder = png::Encoder::new(BufWriter::new(file), self.w as u32, self.h as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&self.rgb)?;
        Ok(())
    }
}

/// Perspective 3D camera with precomputed view basis.
#[derive(Clone, Copy, Debug)]
struct Camera3D {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    tan_half_x: f32,
    tan_half_y: f32,
    w: usize,
    h: usize,
}

impl Camera3D {
    fn new(eye: Vec3, target: Vec3, fov_y_deg: f32, w: usize, h: usize) -> Self {
        let forward = (target - eye).normalize_or(Vec3::Z);
        let right = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
        let aspect = w as f32 / h.max(1) as f32;
        let tan_half_x = tan_half_y * aspect;
        Self { eye, forward, right, up, tan_half_x, tan_half_y, w, h }
    }

    #[inline]
    fn ray_dir(&self, px: f32, py: f32) -> Vec3 {
        let sx = (px / self.w as f32) * 2.0 - 1.0;
        let sy = 1.0 - (py / self.h as f32) * 2.0;
        (self.forward + self.right * (sx * self.tan_half_x) + self.up * (sy * self.tan_half_y)).normalize()
    }

    #[inline]
    fn project(&self, p: Vec3) -> Option<(f32, f32, f32)> {
        if !p.is_finite() {
            return None;
        }
        let d = p - self.eye;
        let z = d.dot(self.forward);
        if !z.is_finite() || z <= 0.12 {
            return None;
        }
        let sx = d.dot(self.right) / (z * self.tan_half_x);
        let sy = d.dot(self.up) / (z * self.tan_half_y);
        let px = (sx * 0.5 + 0.5) * self.w as f32;
        let py = (0.5 - sy * 0.5) * self.h as f32;
        if !px.is_finite() || !py.is_finite() {
            return None;
        }
        Some((px, py, z))
    }

    /// Tight 2D screen-space bounding box of a world AABB `(bmin, bmax)`.
    fn project_aabb(&self, bmin: Vec3, bmax: Vec3) -> Option<(usize, usize, usize, usize)> {
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        let mut any_front = false;
        let mut any_behind = false;
        for ix in 0..2 {
            let x = if ix == 0 { bmin.x } else { bmax.x };
            for iy in 0..2 {
                let y = if iy == 0 { bmin.y } else { bmax.y };
                for iz in 0..2 {
                    let z = if iz == 0 { bmin.z } else { bmax.z };
                    let p = Vec3::new(x, y, z);
                    if let Some((px, py, _)) = self.project(p) {
                        any_front = true;
                        x0 = x0.min(px);
                        y0 = y0.min(py);
                        x1 = x1.max(px);
                        y1 = y1.max(py);
                    } else {
                        any_behind = true;
                    }
                }
            }
        }
        if !any_front {
            return None;
        }
        if any_behind {
            return Some((0, 0, self.w - 1, self.h - 1));
        }
        let ix0 = (x0.floor() as i32 - 2).clamp(0, self.w as i32 - 1) as usize;
        let iy0 = (y0.floor() as i32 - 2).clamp(0, self.h as i32 - 1) as usize;
        let ix1 = (x1.ceil() as i32 + 2).clamp(0, self.w as i32 - 1) as usize;
        let iy1 = (y1.ceil() as i32 + 2).clamp(0, self.h as i32 - 1) as usize;
        if ix0 > ix1 || iy0 > iy1 {
            None
        } else {
            Some((ix0, iy0, ix1, iy1))
        }
    }
}

struct FrameBuf {
    w: usize,
    h: usize,
    rgb: Vec<[f32; 3]>,
    zbuf: Vec<f32>,
}

impl FrameBuf {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            rgb: vec![[0.0; 3]; w * h],
            zbuf: vec![f32::INFINITY; w * h],
        }
    }

    fn downsample_2x(&self) -> Canvas {
        let ow = self.w / 2;
        let oh = self.h / 2;
        let mut out = Canvas::new(ow, oh, [0, 0, 0]);
        for y in 0..oh {
            for x in 0..ow {
                let i00 = (y * 2) * self.w + (x * 2);
                let i10 = i00 + 1;
                let i01 = i00 + self.w;
                let i11 = i01 + 1;
                let mut acc = [0.0f32; 3];
                for c in 0..3 {
                    acc[c] = 0.25 * (self.rgb[i00][c] + self.rgb[i10][c] + self.rgb[i01][c] + self.rgb[i11][c]);
                }
                let oi = (y * ow + x) * 3;
                out.rgb[oi] = linear_to_srgb_u8(acc[0]);
                out.rgb[oi + 1] = linear_to_srgb_u8(acc[1]);
                out.rgb[oi + 2] = linear_to_srgb_u8(acc[2]);
            }
        }
        out
    }
}

#[inline]
fn linear_to_srgb_u8(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Three-point studio daylight shading (key sun + cool sky hemisphere + subtle rim & ground bounce).
#[inline]
fn shade_surface(n: Vec3, view_dir: Vec3, albedo: [f32; 3], rain: f32, spec_strength: f32) -> [f32; 3] {
    let sun_dir = Vec3::new(-0.46, 0.78, -0.42).normalize();
    let ndl = n.dot(sun_dir).max(0.0);
    let wrap_ndl = ((n.dot(sun_dir) + 0.28) / 1.28).clamp(0.0, 1.0);
    let hemi = 0.5 * (n.y + 1.0);
    let sun_scale = 1.0 - 0.42 * rain;
    let sun_col = [1.05 * sun_scale, 0.99 * sun_scale, 0.91 * sun_scale];
    let sky_col = [0.34 - 0.05 * rain, 0.43 - 0.05 * rain, 0.56 - 0.04 * rain];
    let gnd_col = [0.24, 0.22, 0.20];

    // Subtle rim lighting for silhouette separation against concrete & sky
    let rim = (1.0 - n.dot(view_dir).max(0.0)).powf(2.6) * 0.16;
    let half_v = (sun_dir + view_dir).normalize_or(Vec3::Y);
    let spec = n.dot(half_v).max(0.0).powf(28.0) * spec_strength * sun_scale;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let amb = gnd_col[c] * (1.0 - hemi) + sky_col[c] * hemi;
        let diff = sun_col[c] * (0.68 * ndl + 0.22 * wrap_ndl);
        out[c] = (albedo[c] * (amb * 0.78 + diff) + spec + rim * sky_col[c]).clamp(0.0, 1.0);
    }
    out
}

/// Exact ray-sphere intersection returning `(t, outward_normal)`.
#[inline]
fn intersect_sphere(ro: Vec3, rd: Vec3, center: Vec3, r: f32) -> Option<(f32, Vec3)> {
    let oc = ro - center;
    let b = oc.dot(rd);
    let c = oc.dot(oc) - r * r;
    let h = b * b - c;
    if h < 0.0 {
        return None;
    }
    let t = -b - h.sqrt();
    if t <= 0.08 {
        return None;
    }
    let p = ro + rd * t;
    Some((t, (p - center) / r))
}

/// Exact ray-capsule intersection returning `(t, outward_normal)` with seamless endcap transitions.
#[inline]
fn intersect_capsule(ro: Vec3, rd: Vec3, pa: Vec3, pb: Vec3, r: f32) -> Option<(f32, Vec3)> {
    let ba = pb - pa;
    let baba = ba.dot(ba);
    if baba < 1e-6 {
        return intersect_sphere(ro, rd, 0.5 * (pa + pb), r);
    }
    let oa = ro - pa;
    let bard = ba.dot(rd);
    let baoa = ba.dot(oa);
    let rdoa = rd.dot(oa);
    let oaoa = oa.dot(oa);

    let mut best: Option<(f32, Vec3)> = None;
    let a = baba - bard * bard;
    let b = baba * rdoa - baoa * bard;
    let c = baba * oaoa - baoa * baoa - r * r * baba;
    let h = b * b - a * c;
    if h >= 0.0 && a > 1e-7 {
        let t = (-b - h.sqrt()) / a;
        if t > 0.08 {
            let y = baoa + t * bard;
            if y >= -1e-4 && y <= baba + 1e-4 {
                let u = (y / baba).clamp(0.0, 1.0);
                let n = (oa + rd * t - ba * u).normalize_or(Vec3::Y);
                best = Some((t, n));
            }
        }
    }
    for center in [pa, pb] {
        if let Some((ts, ns)) = intersect_sphere(ro, rd, center, r) {
            if best.is_none_or(|b| ts < b.0) {
                best = Some((ts, ns));
            }
        }
    }
    best
}

/// Exact ray-AABB intersection returning `(t, outward_normal)`.
#[inline]
fn intersect_aabb(ro: Vec3, rd: Vec3, bmin: Vec3, bmax: Vec3) -> Option<(f32, Vec3)> {
    let inv = Vec3::new(
        if rd.x.abs() > 1e-7 { 1.0 / rd.x } else { 1e7 * rd.x.signum() },
        if rd.y.abs() > 1e-7 { 1.0 / rd.y } else { 1e7 * rd.y.signum() },
        if rd.z.abs() > 1e-7 { 1.0 / rd.z } else { 1e7 * rd.z.signum() },
    );
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let t_enter = tmin.x.max(tmin.y).max(tmin.z);
    let t_exit = tmax.x.min(tmax.y).min(tmax.z);
    if t_exit < t_enter || t_enter <= 0.08 {
        return None;
    }
    let n = if t_enter == tmin.x {
        Vec3::new(-rd.x.signum(), 0.0, 0.0)
    } else if t_enter == tmin.y {
        Vec3::new(0.0, -rd.y.signum(), 0.0)
    } else {
        Vec3::new(0.0, 0.0, -rd.z.signum())
    };
    Some((t_enter, n))
}

/// Render one 3D perspective panel at 2x2 SSAA with full articulated capsules,
/// facial morphs, props, ground grid, curb, drop shadows, contact rings, and 3-tier gaze arrows.
pub fn render_panel_3d(world: &SandboxWorld, scene: &FrameScene, out_w: usize, out_h: usize) -> Canvas {
    let sw = out_w * 2;
    let sh = out_h * 2;
    let cam = Camera3D::new(scene.camera_eye, scene.camera_target, scene.fov_y_deg, sw, sh);
    let mut fb = FrameBuf::new(sw, sh);

    // Precompute actor shadow & foot contact descriptors for fast ground shading
    struct GroundDisc {
        pelvis_xz: [f32; 2],
        l_xz: [f32; 2],
        l_lift: f32,
        l_planted: bool,
        l_warn: bool,
        r_xz: [f32; 2],
        r_lift: f32,
        r_planted: bool,
        r_warn: bool,
    }
    let discs: Vec<GroundDisc> = scene
        .actors
        .iter()
        .map(|a| {
            let rot = Quat::from_rotation_y(a.heading);
            let pw = a.world_pos + rot * (a.pose.pos[J_PELVIS] * a.scale);
            let lw = a.world_pos + rot * (a.pose.pos[J_L_FOOT] * a.scale);
            let rw = a.world_pos + rot * (a.pose.pos[J_R_FOOT] * a.scale);
            let lgy = world.ground_height_m(f64::from(lw.x), f64::from(lw.z)) as f32;
            let rgy = world.ground_height_m(f64::from(rw.x), f64::from(rw.z)) as f32;
            GroundDisc {
                pelvis_xz: [pw.x, pw.z],
                l_xz: [lw.x, lw.z],
                l_lift: (lw.y - 0.08 * a.scale - lgy).max(0.0),
                l_planted: a.telemetry.l_foot_planted,
                l_warn: a.telemetry.l_foot_slide_cm > 1.5 || a.telemetry.l_ground_err_cm > 1.5,
                r_xz: [rw.x, rw.z],
                r_lift: (rw.y - 0.08 * a.scale - rgy).max(0.0),
                r_planted: a.telemetry.r_foot_planted,
                r_warn: a.telemetry.r_foot_slide_cm > 1.5 || a.telemetry.r_ground_err_cm > 1.5,
            }
        })
        .collect();

    // 1. Sky gradient + sloped SF street/curb/sidewalk ground plane + drop shadows + contact rings
    let slope = world.hill_slope_x as f32;
    let rain = scene.rain_intensity.clamp(0.0, 1.0);
    let plane_n = Vec3::new(-slope, 1.0, 0.0).normalize();
    let sky_top = [0.22 - 0.06 * rain, 0.42 - 0.14 * rain, 0.72 - 0.24 * rain];
    let sky_hor = [0.78 - 0.20 * rain, 0.85 - 0.22 * rain, 0.92 - 0.20 * rain];

    for py in 0..sh {
        let fy = py as f32 + 0.5;
        for px in 0..sw {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            let idx = py * sw + px;

            // Sky gradient fallback
            let sky_t = rd.y.clamp(0.0, 1.0).powf(0.55);
            let mut col = [
                sky_hor[0] * (1.0 - sky_t) + sky_top[0] * sky_t,
                sky_hor[1] * (1.0 - sky_t) + sky_top[1] * sky_t,
                sky_hor[2] * (1.0 - sky_t) + sky_top[2] * sky_t,
            ];

            // Intersect elevated sidewalk plane (`y = (x - 40)*slope + CURB_HEIGHT_M`) and road plane (`y = (x - 40)*slope`)
            let denom = rd.y - slope * rd.x;
            let mut hit: Option<(f32, Vec3, Vec3)> = None;
            if denom < -1e-5 {
                let curb_h = CURB_HEIGHT_M as f32;
                let t_sw = ((cam.eye.x - 40.0) * slope + curb_h - cam.eye.y) / denom;
                if t_sw > 0.1 && t_sw < 160.0 {
                    let p = cam.eye + rd * t_sw;
                    if p.z.abs() >= ROAD_HALF_W as f32 {
                        hit = Some((t_sw, p, plane_n));
                    }
                }
                // Check vertical curb wall faces at z = +-ROAD_HALF_W
                if rd.z.abs() > 1e-5 {
                    for &cz in &[-(ROAD_HALF_W as f32), ROAD_HALF_W as f32] {
                        let tc = (cz - cam.eye.z) / rd.z;
                        if tc > 0.1 && tc < hit.map_or(160.0, |h| h.0) {
                            let p = cam.eye + rd * tc;
                            let base_y = (p.x - 40.0) * slope;
                            if p.y >= base_y && p.y <= base_y + curb_h {
                                let cn = Vec3::new(0.0, 0.0, -cz.signum());
                                hit = Some((tc, p, cn));
                            }
                        }
                    }
                }
                let t_rd = ((cam.eye.x - 40.0) * slope - cam.eye.y) / denom;
                if t_rd > 0.1 && t_rd < hit.map_or(160.0, |h| h.0) {
                    let p = cam.eye + rd * t_rd;
                    hit = Some((t_rd, p, plane_n));
                }
            }

            if let Some((t_hit, p, n)) = hit {
                fb.zbuf[idx] = t_hit;
                let surf = world.surface_kind(f64::from(p.x), f64::from(p.z));
                let mut albedo = match surf {
                    SurfaceKind::Asphalt => [0.22 - 0.05 * rain, 0.23 - 0.05 * rain, 0.25 - 0.04 * rain],
                    SurfaceKind::RoadCenterLine => [0.85, 0.68, 0.18],
                    SurfaceKind::CrosswalkStripe => [0.86, 0.87, 0.88],
                    SurfaceKind::Curb => [0.58, 0.58, 0.56],
                    SurfaceKind::Sidewalk => [0.64 - 0.08 * rain, 0.63 - 0.08 * rain, 0.60 - 0.07 * rain],
                    SurfaceKind::ParkGrass => [0.26, 0.45, 0.24],
                    SurfaceKind::MarketTile => {
                        let tx = (p.x * 1.45).floor() as i32;
                        let tz = (p.z * 1.45).floor() as i32;
                        if (tx + tz) & 1 == 0 {
                            [0.80, 0.79, 0.75]
                        } else {
                            [0.72, 0.72, 0.68]
                        }
                    }
                };
                // 1 m diagnostic grid lines on sidewalk & asphalt (distance-faded for zero moire)
                let grid_fade = (1.0 - (t_hit / 42.0).clamp(0.0, 1.0)).powf(1.4);
                if grid_fade > 0.02 && !matches!(surf, SurfaceKind::Curb) {
                    let gx = (p.x - p.x.round()).abs();
                    let gz = (p.z - p.z.round()).abs();
                    let lw = (0.018 + t_hit * 0.0012).min(0.055);
                    let line = ((lw - gx.min(gz)) / lw).clamp(0.0, 1.0) * grid_fade;
                    let strength = if matches!(surf, SurfaceKind::Sidewalk) { 0.26 } else { 0.14 };
                    for c in 0..3 {
                        albedo[c] *= 1.0 - line * strength;
                    }
                }
                // Subtle curb face darkening
                if n.z.abs() > 0.5 {
                    albedo = [0.46, 0.47, 0.48];
                }

                // Soft elliptical drop shadows under every character & car
                let mut shadow = 1.0f32;
                for d in &discs {
                    let dp = (p.x - d.pelvis_xz[0]).hypot(p.z - d.pelvis_xz[1]);
                    if dp < 0.68 {
                        let s = (1.0 - dp / 0.68).powf(1.8) * 0.34;
                        shadow *= 1.0 - s;
                    }
                    let dl = (p.x - d.l_xz[0]).hypot(p.z - d.l_xz[1]);
                    if dl < 0.20 {
                        let a = (1.0 - d.l_lift / 0.28).clamp(0.0, 1.0);
                        shadow *= 1.0 - (1.0 - dl / 0.20).powf(1.6) * 0.42 * a;
                    }
                    let dr = (p.x - d.r_xz[0]).hypot(p.z - d.r_xz[1]);
                    if dr < 0.20 {
                        let a = (1.0 - d.r_lift / 0.28).clamp(0.0, 1.0);
                        shadow *= 1.0 - (1.0 - dr / 0.20).powf(1.6) * 0.42 * a;
                    }
                }
                for car in &scene.cars {
                    let dc = (p.x - car.pos.x).hypot(p.z - car.pos.z);
                    if dc < 2.8 {
                        let s = (1.0 - dc / 2.8).powf(1.4) * 0.48;
                        shadow *= 1.0 - s;
                    }
                }
                for prop in &scene.props {
                    let (pxz, rad, str_s) = match *prop {
                        SceneProp::ShoppingCart { pos, .. } => ([pos.x, pos.z], 0.75f32, 0.34f32),
                        SceneProp::CheckoutCounter { pos, .. } => ([pos.x, pos.z], 1.55f32, 0.30f32),
                        SceneProp::StoreShelving { pos, .. } => ([pos.x, pos.z], 1.70f32, 0.28f32),
                    };
                    let dp = (p.x - pxz[0]).hypot(p.z - pxz[1]);
                    if dp < rad {
                        shadow *= 1.0 - (1.0 - dp / rad).powf(1.5) * str_s;
                    }
                }

                let mut shaded = shade_surface(n, -rd, albedo, rain, if rain > 0.3 { 0.18 } else { 0.04 });
                for c in 0..3 {
                    shaded[c] *= shadow;
                }

                // Crisp planted-foot contact rings directly on the ground plane!
                for d in &discs {
                    for &(fxz, planted, warn) in &[
                        (d.l_xz, d.l_planted, d.l_warn),
                        (d.r_xz, d.r_planted, d.r_warn),
                    ] {
                        let dist = (p.x - fxz[0]).hypot(p.z - fxz[1]);
                        if (0.11..=0.19).contains(&dist) {
                            let ring_cov = (1.0 - ((dist - 0.15).abs() / 0.036)).clamp(0.0, 1.0);
                            if planted {
                                let rc = if warn { [0.98, 0.42, 0.04] } else { [0.08, 0.86, 0.30] };
                                let a = ring_cov * 0.88;
                                for c in 0..3 {
                                    shaded[c] = shaded[c] * (1.0 - a) + rc[c] * a;
                                }
                            } else {
                                let rc = [0.40, 0.55, 0.65];
                                let a = ring_cov * 0.25;
                                for c in 0..3 {
                                    shaded[c] = shaded[c] * (1.0 - a) + rc[c] * a;
                                }
                            }
                        }
                    }
                }

                // Atmospheric distance mist
                let fog = ((t_hit - 22.0) / 88.0).clamp(0.0, 0.65);
                for c in 0..3 {
                    col[c] = shaded[c] * (1.0 - fog) + sky_hor[c] * fog;
                }
            }
            fb.rgb[idx] = col;
        }
    }

    // 2. Architectural backdrops (Café, Café Awning, Bay Market, Homes)
    for b in &world.backdrops {
        let bmin = Vec3::from(b.min);
        let bmax = Vec3::from(b.max);
        if let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) {
            for py in iy0..=iy1 {
                let fy = py as f32 + 0.5;
                for px in ix0..=ix1 {
                    let fx = px as f32 + 0.5;
                    let rd = cam.ray_dir(fx, fy);
                    if let Some((t, n)) = intersect_aabb(cam.eye, rd, bmin, bmax) {
                        let idx = py * sw + px;
                        if t < fb.zbuf[idx] {
                            fb.zbuf[idx] = t;
                            let hit_p = cam.eye + rd * t;
                            let mut alb = b.color;
                            // Subtle architectural window bays on building facades (not canopies)
                            if !b.is_canopy && n.z.abs() > 0.5 {
                                let rel_y = hit_p.y - bmin.y;
                                let wx = (hit_p.x * 0.45).fract();
                                let wy = (rel_y * 0.36).fract();
                                if rel_y > 0.9 && rel_y < (bmax.y - bmin.y - 0.6) && (0.22..0.78).contains(&wx) && (0.28..0.78).contains(&wy) {
                                    alb = [0.24, 0.31, 0.39];
                                }
                            }
                            let shaded = shade_surface(n, -rd, alb, rain, 0.05);
                            let fog = ((t - 22.0) / 88.0).clamp(0.0, 0.65);
                            for c in 0..3 {
                                fb.rgb[idx][c] = shaded[c] * (1.0 - fog) + sky_hor[c] * fog;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Street & Bay Market 3D props (shopping carts, checkout counters, retail shelving)
    for prop in &scene.props {
        draw_scene_prop(&cam, &mut fb, prop, rain, scene.time_s);
    }

    // 3b. Stylized 3D vehicles (curb sedans, opening doors, seated occupants, police cruisers)
    for car in &scene.cars {
        draw_scene_car(&cam, &mut fb, car, rain);
    }

    // 4. Full 55-joint articulated 3D shaded characters + faces + held props (collect smoke & 911 cues)
    let mut smoke_emitters: Vec<(Vec3, Option<Vec3>, f32)> = Vec::new();
    let mut call_911_cues: Vec<(Vec3, f32)> = Vec::new();
    for actor in &scene.actors {
        let (smoke_opt, call_opt) = draw_actor_3d(&cam, &mut fb, actor, rain);
        if let Some(se) = smoke_opt {
            smoke_emitters.push(se);
        }
        if let Some(ce) = call_opt {
            call_911_cues.push(ce);
        }
    }

    // Downsample 2x2 SSAA -> crisp final panel canvas
    let mut panel = fb.downsample_2x();
    let cam_out = Camera3D::new(scene.camera_eye, scene.camera_target, scene.fov_y_deg, out_w, out_h);

    // 4b. Translucent depth-checked rising cigarette smoke wisps, 911 ear-level acoustic rings,
    //     and police cruiser lightbar bloom glows!
    for (cig_tip, exhale_opt, s_phase) in smoke_emitters {
        draw_smoke_wisps(&cam_out, &fb, &mut panel, cig_tip, exhale_opt, s_phase, scene.time_s);
    }
    for (ear_pos, dial_phase) in call_911_cues {
        draw_911_acoustic_ring(&cam_out, &fb, &mut panel, ear_pos, dial_phase, scene.time_s);
    }
    for car in &scene.cars {
        if car.is_police {
            draw_police_lightbar_glow(&cam_out, &fb, &mut panel, car);
        }
        if car.horn_ring {
            let hood = car.pos + Quat::from_rotation_y(car.heading) * Vec3::new(0.0, 1.05, car.len * 0.42);
            if let Some((px, py, z)) = cam_out.project(hood) {
                if z < sample_zbuf(&fb, px, py) + 0.6 {
                    draw_ring_aa(&mut panel, px, py, 14.0, 2.0, [252, 214, 72], 0.78);
                    draw_ring_aa(&mut panel, px, py, 22.0, 1.5, [252, 214, 72], 0.45);
                }
            }
        }
    }

    // 5. Crisp 3-tier gaze & heading vectors (torso gray -> head yellow -> eye cyan)
    for actor in &scene.actors {
        let rot = Quat::from_rotation_y(actor.heading);
        let to_w = |p: Vec3| actor.world_pos + rot * (p * actor.scale);
        let chest = to_w(actor.pose.pos[J_SPINE2]);
        let head = to_w(actor.pose.pos[J_HEAD]) + Vec3::new(0.0, 0.04, 0.0);
        let eye_mid = 0.5 * (to_w(actor.pose.pos[J_LEYE]) + to_w(actor.pose.pos[J_REYE]));

        let dist_cam = (head - scene.camera_eye).length();
        let close_up = dist_cam < 3.0;
        let arr_scale = if close_up { 0.62 } else { 1.0 };
        let thick_scale = if close_up { 0.78 } else { 1.0 };
        draw_3d_vector_arrow(
            &cam_out,
            &mut panel,
            chest + actor.torso_fwd_world * 0.13,
            chest + actor.torso_fwd_world * (0.13 + 0.44 * arr_scale),
            2.2 * thick_scale,
            6.5 * thick_scale,
            [148, 160, 176], // muted gray = torso forward
        );
        draw_3d_vector_arrow(
            &cam_out,
            &mut panel,
            head + Vec3::new(0.0, if close_up { 0.04 } else { -0.02 }, 0.0) + actor.head_fwd_world * 0.13,
            head + Vec3::new(0.0, if close_up { 0.04 } else { -0.02 }, 0.0) + actor.head_fwd_world * (0.13 + 0.55 * arr_scale),
            2.2 * thick_scale,
            7.0 * thick_scale,
            [250, 212, 48], // yellow = head forward
        );
        draw_3d_vector_arrow(
            &cam_out,
            &mut panel,
            eye_mid + Vec3::new(0.0, if close_up { 0.055 } else { 0.02 }, 0.0) + actor.eye_gaze_world * 0.12,
            eye_mid + Vec3::new(0.0, if close_up { 0.055 } else { 0.02 }, 0.0) + actor.eye_gaze_world * (0.12 + 0.72 * arr_scale),
            1.6 * thick_scale,
            6.0 * thick_scale,
            [36, 236, 255], // cyan = eye gaze
        );

        // Clean compact neutral actor ID tag above head (`P1`..`P5`, `SUBJ`).
        // Guard strictly against non-finite / off-screen projections so labels NEVER snap to top-left!
        let tag_world = head + Vec3::new(0.0, 0.28, 0.0);
        if let Some((px, py, _)) = cam_out.project(tag_world) {
            if px >= -8.0 && px <= out_w as f32 + 8.0 && py >= 6.0 && py <= out_h as f32 {
                let tw = text_width(&actor.tag, 1) as i32;
                let lx = (px as i32 - tw / 2).clamp(4, out_w as i32 - tw - 6);
                let ly = (py as i32 - 8).clamp(24, out_h as i32 - 14);
                let bg = if actor.is_player { [150, 32, 36] } else { [24, 30, 40] };
                draw_pill_label(&mut panel.rgb, out_w, out_h, lx, ly, &actor.tag, 1, bg, 0.80, [242, 246, 252]);
            }
        }
    }

    // 6. Subtle slanted rain streaks in S4 when raining
    if rain > 0.2 {
        let count = (rain * 95.0) as usize;
        let phase_seed = (scene.time_s * 30.0) as u32;
        for i in 0..count {
            let h = hash_u32(i as u32 ^ phase_seed.wrapping_mul(0x9e37_79b9));
            let x = (h % out_w as u32) as f32;
            let y = ((h >> 12) % out_h as u32) as f32;
            let len = 14.0 + ((h >> 22) % 14) as f32;
            panel.draw_line_aa(x, y, x - len * 0.22, y + len, 1.0, [215, 228, 242], 0.34 * rain);
        }
    }

    // 7. Minimal neutral frame timestamp pill (`t = 0.75 s`)
    let ts = format!("t = {:.2} s", scene.time_s);
    draw_pill_label(&mut panel.rgb, out_w, out_h, 10, 9, &ts, 1, [16, 21, 28], 0.78, [238, 244, 250]);

    // Crisp 1 px dark frame border
    panel.stroke_rect(0, 0, out_w as i32, out_h as i32, [42, 50, 62]);
    panel
}

fn draw_3d_vector_arrow(
    cam: &Camera3D,
    canvas: &mut Canvas,
    start: Vec3,
    end: Vec3,
    thickness: f32,
    head_len: f32,
    color: [u8; 3],
) {
    if !start.is_finite() || !end.is_finite() {
        return;
    }
    if let (Some((x0, y0, _)), Some((x1, y1, _))) = (cam.project(start), cam.project(end)) {
        // Subtle dark outline for high contrast over light sidewalk/sky
        canvas.draw_line_aa(x0, y0, x1, y1, thickness + 1.4, [14, 18, 24], 0.55);
        canvas.draw_arrow_2d(x0, y0, x1, y1, thickness, head_len, color);
    }
}

fn draw_actor_3d(
    cam: &Camera3D,
    fb: &mut FrameBuf,
    actor: &RenderedActor,
    rain: f32,
) -> (Option<(Vec3, Option<Vec3>, f32)>, Option<(Vec3, f32)>) {
    let rot = Quat::from_rotation_y(actor.heading);
    let to_w = |j: usize| actor.world_pos + rot * (actor.pose.pos[j] * actor.scale);

    let jacket = actor.color;
    let pants = [
        (jacket[0] * 0.42 + 0.10).clamp(0.10, 0.38),
        (jacket[1] * 0.42 + 0.11).clamp(0.10, 0.38),
        (jacket[2] * 0.46 + 0.13).clamp(0.12, 0.42),
    ];
    let skin = [0.78, 0.62, 0.51];
    let shoes = [0.16, 0.17, 0.19];

    let p_pelvis = to_w(J_PELVIS);
    let p_spine = to_w(J_SPINE);
    let p_spine1 = to_w(J_SPINE1);
    let p_spine2 = to_w(J_SPINE2);
    let p_neck = to_w(J_NECK);
    let p_head = to_w(J_HEAD);

    let p_lc = to_w(J_L_CLAV);
    let p_lu = to_w(J_L_UARM);
    let p_lf = to_w(J_L_FARM);
    let p_lh = to_w(J_L_HAND);
    let p_rc = to_w(J_R_CLAV);
    let p_ru = to_w(J_R_UARM);
    let p_rf = to_w(J_R_FARM);
    let p_rh = to_w(J_R_HAND);

    let p_lt = to_w(J_L_THIGH);
    let p_lk = to_w(J_L_CALF);
    let p_la = to_w(J_L_FOOT);
    let p_lto = to_w(J_L_TOE);
    let p_rt = to_w(J_R_THIGH);
    let p_rk = to_w(J_R_CALF);
    let p_ra = to_w(J_R_FOOT);
    let p_rto = to_w(J_R_TOE);

    // Torso, pelvis, shoulders & neck capsules
    draw_capsule_prim(cam, fb, p_pelvis, p_spine, 0.108, pants, rain, 0.06);
    draw_capsule_prim(cam, fb, p_spine, p_spine1, 0.104, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_spine1, p_spine2, 0.118, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_lc, p_lu, 0.056, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_rc, p_ru, 0.056, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_spine2, p_neck, 0.052, skin, rain, 0.08);

    // Arms & hands
    draw_capsule_prim(cam, fb, p_lu, p_lf, 0.044, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_lf, p_lh, 0.036, jacket, rain, 0.06);
    draw_sphere_prim(cam, fb, p_lh, 0.034, skin, rain, 0.08);
    draw_capsule_prim(cam, fb, p_ru, p_rf, 0.044, jacket, rain, 0.06);
    draw_capsule_prim(cam, fb, p_rf, p_rh, 0.036, jacket, rain, 0.06);
    draw_sphere_prim(cam, fb, p_rh, 0.034, skin, rain, 0.08);

    // Legs & directional feet/toes
    draw_capsule_prim(cam, fb, p_pelvis, p_lt, 0.072, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_pelvis, p_rt, 0.072, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_lt, p_lk, 0.062, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_lk, p_la, 0.046, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_la, p_lto, 0.036, shoes, rain, 0.12);
    draw_sphere_prim(cam, fb, p_lto, 0.034, [0.24, 0.25, 0.28], rain, 0.14);

    draw_capsule_prim(cam, fb, p_rt, p_rk, 0.062, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_rk, p_ra, 0.046, pants, rain, 0.05);
    draw_capsule_prim(cam, fb, p_ra, p_rto, 0.036, shoes, rain, 0.12);
    draw_sphere_prim(cam, fb, p_rto, 0.034, [0.24, 0.25, 0.28], rain, 0.14);

    // Expressive head sphere with directional face features driven by `FacialController` 67 morphs!
    // Strictly guard head quaternion against non-finite/zero-norm degeneracy.
    let raw_hq = rot * actor.pose.dq[J_HEAD];
    let head_rot = if raw_hq.is_finite() && raw_hq.length_squared() > 1e-6 {
        raw_hq.normalize()
    } else {
        rot
    };
    let head_center = if p_head.is_finite() {
        p_head + head_rot * Vec3::new(0.0, 0.045, 0.01)
    } else {
        actor.world_pos + Vec3::new(0.0, 1.64, 0.0)
    };
    let hair_col = if actor.is_player {
        [0.14, 0.13, 0.14]
    } else {
        match actor.citizen_id % 4 {
            0 => [0.16, 0.13, 0.11],
            1 => [0.36, 0.24, 0.15],
            2 => [0.12, 0.12, 0.14],
            _ => [0.48, 0.42, 0.34],
        }
    };
    draw_head_with_face(
        cam,
        fb,
        head_center,
        0.106,
        head_rot,
        skin,
        hair_col,
        &actor.facial,
        actor.fear_level,
        rain,
    );

    let mut smoke_emitter: Option<(Vec3, Option<Vec3>, f32)> = None;
    let mut call_911_cue: Option<(Vec3, f32)> = None;

    // 911 phone-to-ear indicator: sleek glowing smartphone positioned cleanly outside right ear
    // (`>= 1.8 cm` outside head sphere radius `0.106`, zero face/ear clipping!).
    if actor.is_dialing_911 {
        let ear_pos = head_center + head_rot * Vec3::new(-0.128, -0.016, 0.028);
        let phone_rot = (head_rot * Quat::from_rotation_y(std::f32::consts::FRAC_PI_2 - 0.14) * Quat::from_rotation_x(0.24)).normalize();
        draw_oriented_box(
            cam,
            fb,
            ear_pos,
            phone_rot,
            Vec3::new(0.034, 0.072, 0.009),
            [0.10, 0.12, 0.16],
            Some([0.46, 0.90, 1.0]),
            rain,
        );
        let ring_origin = head_center + head_rot * Vec3::new(-0.175, 0.020, 0.032);
        call_911_cue = Some((ring_origin, actor.dial_911_phase));
    }

    // Cigarette + rising smoke wisps (zero clipping into hand or face!)
    if actor.is_smoking {
        let hand_out = (p_rh - p_rf).normalize_or(rot * Vec3::Z);
        let side_out = (rot * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
        let mut cig_base = p_rh + hand_out * 0.044 + side_out * 0.016;
        // Hard clearance guard from head sphere (r = 0.106) so cigarette NEVER clips cheek/mouth!
        let from_head = cig_base - head_center;
        let hd = from_head.length();
        if hd < 0.155 && hd > 1e-4 {
            cig_base = head_center + (from_head / hd) * 0.155;
        }
        let cig_dir = ((rot * Vec3::Z) * 0.65 + side_out * 0.55 + Vec3::Y * 0.28).normalize_or(Vec3::Z);
        let cig_mid = cig_base + cig_dir * 0.026;
        let cig_tip = cig_base + cig_dir * 0.088;
        // Tan filter + crisp white cigarette paper + glowing orange ember tip
        draw_capsule_prim(cam, fb, cig_base, cig_mid, 0.0055, [0.84, 0.56, 0.28], rain, 0.06);
        draw_capsule_prim(cam, fb, cig_mid, cig_tip, 0.0052, [0.96, 0.95, 0.93], rain, 0.08);
        draw_emissive_sphere(cam, fb, cig_tip + cig_dir * 0.004, 0.0075, [1.0, 0.36, 0.08]);
        let exhale_opt = if (0.56..0.88).contains(&actor.smoke_phase) {
            Some(head_center + head_rot * Vec3::new(0.0, -0.042, 0.145))
        } else {
            None
        };
        smoke_emitter = Some((cig_tip, exhale_opt, actor.smoke_phase));
    }

    // Socketed handheld prop silhouettes (including phone prop when PauseInspectOrFilm / filming!)
    let effective_prop = if actor.is_dialing_911 {
        HeldPropKind::None
    } else if actor.is_filming || (actor.held_prop == HeldPropKind::None && actor.reaction == NpcReactionKind::PauseInspectOrFilm) {
        HeldPropKind::Phone
    } else {
        actor.held_prop
    };
    match effective_prop {
        HeldPropKind::Phone => {
            // Crisp dark rectangular smartphone + glowing screen highlight held upright in right hand
            let phone_center = p_rh + (rot * Vec3::Z) * 0.055 + Vec3::Y * 0.065;
            let phone_rot = (rot * Quat::from_rotation_x(-0.18)).normalize();
            draw_oriented_box(
                cam,
                fb,
                phone_center,
                phone_rot,
                Vec3::new(0.040, 0.078, 0.010),
                [0.10, 0.12, 0.16],
                Some([0.62, 0.88, 0.99]),
                rain,
            );
        }
        HeldPropKind::CoffeeCup => {
            let sock = actor.pose.hand_socket_world(actor.world_pos, rot, actor.scale, true);
            let c0 = sock.wrist + sock.palm_normal * 0.04 - Vec3::Y * 0.04;
            let c1 = c0 + Vec3::Y * 0.12;
            draw_capsule_prim(cam, fb, c0, c1, 0.036, [0.88, 0.83, 0.75], rain, 0.10);
            draw_sphere_prim(cam, fb, c1 + Vec3::Y * 0.01, 0.038, [0.95, 0.95, 0.94], rain, 0.15);
        }
        HeldPropKind::GroceryBag | HeldPropKind::Briefcase => {
            let col = if effective_prop == HeldPropKind::Briefcase {
                [0.24, 0.17, 0.12]
            } else {
                [0.74, 0.58, 0.40]
            };
            // Push bag cleanly outward from right arm & right thigh + apply damped turn pendulum swing
            let right_out = (rot * Vec3::NEG_X).normalize_or(Vec3::NEG_X);
            let mut top = p_rh + right_out * 0.095 - Vec3::Y * 0.05;
            let thigh_mid = 0.5 * (p_rt + p_rk);
            let mut bottom = top - Vec3::Y * 0.27 + actor.bag_swing_world;
            // Hard lateral thigh clearance guard so bag NEVER clips right thigh during 180-deg pivots
            let bag_mid = 0.5 * (top + bottom);
            let horiz_from_thigh = Vec3::new(bag_mid.x - thigh_mid.x, 0.0, bag_mid.z - thigh_mid.z);
            let hdist = horiz_from_thigh.length();
            let min_clear = 0.22f32;
            if hdist < min_clear {
                let push_dir = if hdist > 1e-4 { horiz_from_thigh / hdist } else { right_out };
                let shift = push_dir * (min_clear - hdist);
                top += shift * 0.6;
                bottom += shift;
            }
            // Slender top handle strap connecting hand to bag top
            draw_capsule_prim(cam, fb, p_rh, top, 0.012, [0.46, 0.36, 0.26], rain, 0.05);
            draw_capsule_prim(cam, fb, bottom, top, 0.088, col, rain, 0.05);
        }
        HeldPropKind::Umbrella => {
            // Elevated canopy strictly +24 cm clear above head crown & gaze arrows, with 0.35 s smooth open blend
            let open = actor.umbrella_open.clamp(0.15, 1.0);
            let crown_y = (head_center.y + 0.36).max(p_rh.y + 0.68);
            let shaft_top = Vec3::new(p_rh.x, crown_y, p_rh.z);
            draw_capsule_prim(cam, fb, p_rh - Vec3::Y * 0.06, shaft_top, 0.012, [0.16, 0.16, 0.18], rain, 0.25);
            let ucol = [
                (jacket[0] * 0.68 + 0.14).min(0.86),
                (jacket[1] * 0.68 + 0.16).min(0.86),
                (jacket[2] * 0.68 + 0.24).min(0.94),
            ];
            let canopy_r = 0.12 + 0.42 * open;
            let canopy_drop = 0.04 + 0.11 * open;
            draw_sphere_prim(cam, fb, shaft_top + Vec3::Y * 0.02, 0.07 + 0.06 * open, ucol, rain, 0.22);
            for k in 0..8 {
                let ang = k as f32 * std::f32::consts::TAU / 8.0;
                let rim = shaft_top + Vec3::new(ang.cos() * canopy_r, -canopy_drop, ang.sin() * canopy_r);
                draw_capsule_prim(cam, fb, shaft_top + Vec3::Y * 0.03, rim, 0.045 + 0.025 * open, ucol, rain, 0.22);
            }
        }
        _ => {}
    }

    (smoke_emitter, call_911_cue)
}

/// Draw an oriented 3D box (used for crisp smartphone prop silhouettes with lit screen face).
#[allow(clippy::too_many_arguments)]
fn draw_oriented_box(
    cam: &Camera3D,
    fb: &mut FrameBuf,
    center: Vec3,
    rot: Quat,
    half_extents: Vec3,
    body_col: [f32; 3],
    screen_col: Option<[f32; 3]>,
    rain: f32,
) {
    let r = half_extents.length() + 0.02;
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(center - Vec3::splat(r), center + Vec3::splat(r)) else {
        return;
    };
    let inv_rot = rot.inverse();
    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            let lro = inv_rot * (cam.eye - center);
            let lrd = inv_rot * rd;
            if let Some((t, ln)) = intersect_aabb(lro, lrd, -half_extents, half_extents) {
                let idx = py * fb.w + px;
                if t < fb.zbuf[idx] {
                    fb.zbuf[idx] = t;
                    let hit_l = lro + lrd * t;
                    let is_screen = screen_col.is_some()
                        && ln.z.abs() > 0.5
                        && hit_l.x.abs() < half_extents.x * 0.80
                        && hit_l.y.abs() < half_extents.y * 0.82;
                    if let (true, Some(sc)) = (is_screen, screen_col) {
                        fb.rgb[idx] = sc;
                    } else {
                        fb.rgb[idx] = shade_surface(rot * ln, -rd, body_col, rain, 0.28);
                    }
                }
            }
        }
    }
}

fn draw_capsule_prim(
    cam: &Camera3D,
    fb: &mut FrameBuf,
    pa: Vec3,
    pb: Vec3,
    r: f32,
    albedo: [f32; 3],
    rain: f32,
    spec: f32,
) {
    let bmin = pa.min(pb) - Vec3::splat(r);
    let bmax = pa.max(pb) + Vec3::splat(r);
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) else { return };
    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            if let Some((t, n)) = intersect_capsule(cam.eye, rd, pa, pb, r) {
                let idx = py * fb.w + px;
                if t < fb.zbuf[idx] {
                    fb.zbuf[idx] = t;
                    fb.rgb[idx] = shade_surface(n, -rd, albedo, rain, spec);
                }
            }
        }
    }
}

fn draw_sphere_prim(
    cam: &Camera3D,
    fb: &mut FrameBuf,
    center: Vec3,
    r: f32,
    albedo: [f32; 3],
    rain: f32,
    spec: f32,
) {
    let bmin = center - Vec3::splat(r);
    let bmax = center + Vec3::splat(r);
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) else { return };
    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            if let Some((t, n)) = intersect_sphere(cam.eye, rd, center, r) {
                let idx = py * fb.w + px;
                if t < fb.zbuf[idx] {
                    fb.zbuf[idx] = t;
                    fb.rgb[idx] = shade_surface(n, -rd, albedo, rain, spec);
                }
            }
        }
    }
}

fn draw_emissive_sphere(cam: &Camera3D, fb: &mut FrameBuf, center: Vec3, r: f32, emissive: [f32; 3]) {
    let bmin = center - Vec3::splat(r);
    let bmax = center + Vec3::splat(r);
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) else { return };
    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            if let Some((t, _)) = intersect_sphere(cam.eye, rd, center, r) {
                let idx = py * fb.w + px;
                if t < fb.zbuf[idx] {
                    fb.zbuf[idx] = t;
                    fb.rgb[idx] = emissive;
                }
            }
        }
    }
}

/// Analytical head sphere shading with directional face mask, eyes (with vergence/blink),
/// eyebrows, and mouth driven live by `FacialController` 67-morph weights.
#[allow(clippy::too_many_arguments)]
fn draw_head_with_face(
    cam: &Camera3D,
    fb: &mut FrameBuf,
    center: Vec3,
    r: f32,
    head_rot: Quat,
    skin_base: [f32; 3],
    hair_col: [f32; 3],
    facial: &FacialOutput,
    fear_level: f32,
    rain: f32,
) {
    let bmin = center - Vec3::splat(r);
    let bmax = center + Vec3::splat(r);
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) else { return };
    let inv_head = head_rot.inverse();

    let w = &facial.weights;
    let smile = 0.5 * (w[AK_MOUTH_SMILE_L] + w[AK_MOUTH_SMILE_R]);
    let smile_asym = 0.5 * (w[AK_MOUTH_SMILE_L] - w[AK_MOUTH_SMILE_R]);
    let frown = 0.5 * (w[AK_MOUTH_FROWN_L] + w[AK_MOUTH_FROWN_R]);
    let mouth_press = 0.5 * (w[AK_MOUTH_PRESS_L] + w[AK_MOUTH_PRESS_R]);
    let nose_sneer = 0.5 * (w[AK_NOSE_SNEER_L] + w[AK_NOSE_SNEER_R]);
    let cheek_squint = 0.5 * (w[AK_CHEEK_SQUINT_L] + w[AK_CHEEK_SQUINT_R]);
    let jaw_open = w[AK_JAW_OPEN];
    let pp_seal = w[VI_PP].max(w[AK_MOUTH_CLOSE]).clamp(0.0, 1.0);
    let ff_tuck = w[VI_FF].max(w[AK_MOUTH_ROLL_LOWER]).clamp(0.0, 1.0);
    let lip_round = w[AK_MOUTH_FUNNEL]
        .max(w[AK_MOUTH_PUCKER])
        .max(w[VI_O] * 0.85)
        .max(w[VI_U])
        .clamp(0.0, 1.0);
    let lip_stretch = 0.5 * (w[AK_MOUTH_STRETCH_L] + w[AK_MOUTH_STRETCH_R]);
    let vi_aa = w[VI_AA];
    let brow_dn_l = w[AK_BROW_DOWN_L];
    let brow_dn_r = w[AK_BROW_DOWN_R];
    let brow_up_in = w[AK_BROW_INNER_UP];
    let brow_up_l = w[AK_BROW_OUTER_UP_L];
    let brow_up_r = w[AK_BROW_OUTER_UP_R];
    let blink_l = w[AK_EYE_BLINK_L];
    let blink_r = w[AK_EYE_BLINK_R];
    let wide_l = w[AK_EYE_WIDE_L];
    let wide_r = w[AK_EYE_WIDE_R];
    let squint_l = w[AK_EYE_SQUINT_L];
    let squint_r = w[AK_EYE_SQUINT_R];
    let flush = facial.flush.clamp(0.0, 1.0);
    let iris_col = match facial.eye_color_idx {
        1 => [0.34, 0.28, 0.16], // hazel
        2 => [0.22, 0.38, 0.52], // blue
        3 => [0.22, 0.36, 0.24], // green
        _ => [0.25, 0.19, 0.14], // brown
    };

    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            if let Some((t, n)) = intersect_sphere(cam.eye, rd, center, r) {
                let idx = py * fb.w + px;
                if t >= fb.zbuf[idx] {
                    continue;
                }
                fb.zbuf[idx] = t;
                let ln = inv_head * n; // head-local unit normal (+Z nose, +Y crown, +X left cheek)
                let mut alb = skin_base;

                // Hair cap over top & back of cranium so head heading reads clearly from every angle
                let hair_line = 0.45 - 0.55 * (-ln.z).max(0.0);
                if ln.y > hair_line || ln.z < -0.18 {
                    alb = hair_col;
                } else if ln.z > 0.20 {
                    // Physiological cheek flush + warm Duchenne/stress cheek-squint highlight vs fear pallor
                    let cheek = (1.0 - ((ln.x.abs() - 0.36).abs() / 0.28)).clamp(0.0, 1.0)
                        * (1.0 - ((ln.y + 0.08).abs() / 0.24)).clamp(0.0, 1.0);
                    let pallor = fear_level.clamp(0.0, 1.0);
                    if pallor > 0.25 {
                        let p_amt = (pallor - 0.25) * 0.20;
                        alb[0] = (alb[0] - p_amt * 0.45).clamp(0.0, 1.0);
                        alb[1] = (alb[1] + p_amt * 0.20).clamp(0.0, 1.0);
                        alb[2] = (alb[2] + p_amt * 0.35).clamp(0.0, 1.0);
                    } else {
                        let flush_vis = (flush * 0.22 + 0.04 + cheek_squint * 0.06).min(0.28);
                        alb[0] = (alb[0] + flush_vis * cheek).min(1.0);
                        alb[1] = (alb[1] - flush * cheek * 0.09 + cheek_squint * cheek * 0.03).clamp(0.0, 1.0);
                        alb[2] = (alb[2] - flush * cheek * 0.09).max(0.0);
                    }

                    // Sculpted nose bridge & subtle nostril shadow (gives clear 3D facial readability!)
                    if ln.x.abs() < 0.075 && (-0.16..0.08).contains(&ln.y) {
                        let ridge = 1.0 - (ln.x.abs() / 0.075);
                        alb = [
                            (alb[0] * (1.0 - 0.12 * ridge)).max(0.0),
                            (alb[1] * (1.0 - 0.14 * ridge)).max(0.0),
                            (alb[2] * (1.0 - 0.15 * ridge)).max(0.0),
                        ];
                    }
                    if ln.x.abs() < 0.11 && (-0.19..-0.12).contains(&ln.y) {
                        let sneer_sh = 0.14 + 0.18 * nose_sneer;
                        alb = [alb[0] * (1.0 - sneer_sh), alb[1] * (1.0 - sneer_sh), alb[2] * (1.0 - sneer_sh)];
                    }

                    // Left (+X) and right (-X) eyes: bright sclera, upper eyelid lash arc, colored iris, pupil & corneal catchlight
                    for &(ex, blink, wide, squint, eye_yp) in &[
                        (0.30f32, blink_l, wide_l, squint_l, facial.eye_left_yaw_pitch),
                        (-0.30f32, blink_r, wide_r, squint_r, facial.eye_right_yaw_pitch),
                    ] {
                        let dx = ln.x - ex;
                        let dy = ln.y - 0.12;
                        let rx = 0.148f32;
                        let ry = (0.092 * (1.0 - 0.84 * blink) * (1.0 + 0.36 * wide - 0.30 * squint)).max(0.016);
                        let ed2 = (dx / rx).powi(2) + (dy / ry).powi(2);
                        // Crisp dark upper eyelid/lash contour directly above eye opening
                        let lid_y = 0.12 + ry * (1.0 - (dx / (rx * 1.15)).powi(2)).max(0.0).sqrt();
                        if dx.abs() < rx * 1.08 && (ln.y - lid_y).abs() < 0.026 {
                            alb = [0.16, 0.13, 0.12];
                        } else if ed2 < 1.0 {
                            alb = [0.96, 0.97, 0.98]; // bright sclera
                            let ix = dx - eye_yp[0] * 0.42;
                            let iy = dy - eye_yp[1] * 0.34;
                            let ir2 = ix * ix + iy * iy;
                            let pupil_r = 0.028 + 0.016 * facial.pupil_dilation;
                            if ir2 < 0.066 * 0.066 {
                                // Colored iris + dark limbal ring + physical pupil + crisp corneal catchlight glint
                                let glint = (ix - 0.022).powi(2) + (iy - 0.024).powi(2) < 0.017 * 0.017;
                                if glint {
                                    alb = [0.99, 0.99, 1.0];
                                } else if ir2 < pupil_r * pupil_r {
                                    alb = [0.05, 0.06, 0.08];
                                } else if ir2 > 0.056 * 0.056 {
                                    alb = [iris_col[0] * 0.55, iris_col[1] * 0.55, iris_col[2] * 0.55];
                                } else {
                                    alb = iris_col;
                                }
                            }
                        }
                    }

                    // Bold, expressive eyebrows driven cleanly by ARKit brow morphs
                    if (0.10..0.49).contains(&ln.x.abs()) {
                        let is_left = ln.x > 0.0;
                        let u = (ln.x.abs() - 0.10) / 0.39; // 0 = inner, 1 = outer
                        let dn = if is_left { brow_dn_l } else { brow_dn_r };
                        let up_out = if is_left { brow_up_l } else { brow_up_r };
                        let arch = (u * std::f32::consts::PI).sin() * 0.035;
                        let y_inner = 0.28 - 0.11 * dn + 0.10 * brow_up_in;
                        let y_outer = 0.29 - 0.02 * dn + 0.09 * up_out;
                        let brow_y = y_inner * (1.0 - u) + y_outer * u + arch;
                        let dist = (ln.y - brow_y).abs();
                        if dist < 0.046 {
                            let bcol = [
                                (hair_col[0] * 0.55).min(0.22),
                                (hair_col[1] * 0.55).min(0.18),
                                (hair_col[2] * 0.55).min(0.16),
                            ];
                            let cov = (1.0 - (dist / 0.046).powi(2)).clamp(0.0, 1.0);
                            for c in 0..3 {
                                alb[c] = alb[c] * (1.0 - cov * 0.92) + bcol[c] * (cov * 0.92);
                            }
                        }
                    }

                    // Co-articulated 15-viseme + ARKit expressive mouth:
                    // - VI_PP / mouthClose: crisp sealed bilabial lip line
                    // - VI_O / VI_U / mouthFunnel / mouthPucker: narrow rounded O/OO funnel
                    // - VI_FF / mouthRollLower: visible upper-teeth-on-lower-lip labiodental tuck
                    // - VI_AA / jawOpen: wide open oral cavity with teeth & tongue hint
                    // - Smile/frown + subtle asymmetric micro-smirk
                    let half_w = (0.290 - 0.120 * lip_round + 0.042 * lip_stretch + 0.020 * pp_seal).clamp(0.155, 0.335);
                    if ln.x.abs() < half_w {
                        let u = ln.x / half_w; // -1..+1
                        let corner_lift = (smile * 0.130 + smile_asym * 0.075 * u.signum() - frown * 0.115) * (u * u - 0.45);
                        let mouth_y = -0.34 + corner_lift * (1.0 - 0.55 * lip_round) - 0.02 * frown;
                        let closed_h = (0.042 - 0.015 * mouth_press.max(pp_seal * 0.85) + 0.016 * lip_round).max(0.024);
                        let eff_open = (jaw_open * (1.0 - 0.90 * pp_seal)).clamp(0.0, 1.0);
                        let open_h = closed_h + eff_open * (0.125 + 0.032 * vi_aa) + lip_round * 0.022;
                        let dy = ln.y - mouth_y;
                        let md2 = u * u + (dy / open_h).powi(2);
                        if md2 < 1.0 {
                            let dark = 0.28 * frown + 0.18 * mouth_press;
                            let lip_col = [
                                (0.58 - dark * 0.4).clamp(0.24, 0.68),
                                (0.24 - dark * 0.3).clamp(0.10, 0.34),
                                (0.23 - dark * 0.3).clamp(0.10, 0.32),
                            ];
                            if pp_seal > 0.42 && eff_open < 0.12 {
                                // Crisp bilabial VI_PP closure: pressed lips with tight dark seam line
                                alb = if dy.abs() < closed_h * 0.22 {
                                    [0.24, 0.11, 0.11]
                                } else {
                                    lip_col
                                };
                            } else if ff_tuck > 0.35 && eff_open < 0.24 && md2 < 0.72 {
                                // Labiodental VI_FF: upper teeth visibly resting against rolled-in lower lip
                                alb = if dy > 0.0 {
                                    [0.90, 0.89, 0.86]
                                } else {
                                    [lip_col[0] * 0.82, lip_col[1] * 0.78, lip_col[2] * 0.78]
                                };
                            } else if (eff_open > 0.12 || (lip_round > 0.48 && eff_open > 0.07))
                                && md2 < (if lip_round > 0.45 { 0.54 } else { 0.68 })
                            {
                                // Open speaking/rounded mouth cavity with upper teeth edge & subtle tongue
                                alb = if dy > open_h * 0.22 && lip_round < 0.65 {
                                    [0.88, 0.87, 0.84]
                                } else if dy < -open_h * 0.38 && eff_open > 0.28 {
                                    [0.44, 0.18, 0.18]
                                } else {
                                    [0.16, 0.04, 0.05]
                                };
                            } else {
                                alb = lip_col;
                            }
                        }
                    }
                }
                fb.rgb[idx] = shade_surface(n, -rd, alb, rain, 0.08);
            }
        }
    }
}

fn draw_scene_car(cam: &Camera3D, fb: &mut FrameBuf, car: &SceneCar, rain: f32) {
    let rot = Quat::from_rotation_y(car.heading);
    let inv_rot = rot.inverse();
    let half_l = car.len * 0.5;
    let half_w = car.wid * 0.5;

    // Conservative world AABB for car bounding volume
    let r_bound = half_l.hypot(half_w) + 0.55;
    let bmin = Vec3::new(car.pos.x - r_bound, car.pos.y, car.pos.z - r_bound);
    let bmax = Vec3::new(car.pos.x + r_bound, car.pos.y + 1.75, car.pos.z + r_bound);
    let Some((ix0, iy0, ix1, iy1)) = cam.project_aabb(bmin, bmax) else { return };

    // Lower body box, roof slab, front windshield & rear window deck in car-local space.
    // Leaving the side greenhouse open around A/B/C pillars lets seated occupants read crisply!
    let body_min = Vec3::new(-half_w, 0.24, -half_l);
    let body_max = Vec3::new(half_w, 0.90, half_l);
    let roof_min = Vec3::new(-half_w * 0.84, 1.38, -half_l * 0.46);
    let roof_max = Vec3::new(half_w * 0.84, 1.48, half_l * 0.24);
    let dash_min = Vec3::new(-half_w * 0.80, 0.84, half_l * 0.14);
    let dash_max = Vec3::new(half_w * 0.80, 1.08, half_l * 0.28);
    let rear_win_min = Vec3::new(-half_w * 0.82, 0.88, -half_l * 0.50);
    let rear_win_max = Vec3::new(half_w * 0.82, 1.39, -half_l * 0.36);

    for py in iy0..=iy1 {
        let fy = py as f32 + 0.5;
        for px in ix0..=ix1 {
            let fx = px as f32 + 0.5;
            let rd = cam.ray_dir(fx, fy);
            let lro = inv_rot * (cam.eye - car.pos);
            let lrd = inv_rot * rd;
            let mut best: Option<(f32, Vec3, [f32; 3], f32, bool)> = None;

            if let Some((t, ln)) = intersect_aabb(lro, lrd, body_min, body_max) {
                let hit_l = lro + lrd * t;
                let mut alb = if car.is_police {
                    // SFPD-inspired black-and-white panda cruiser livery
                    if (-half_l * 0.44..=half_l * 0.34).contains(&hit_l.z) {
                        if ln.x.abs() > 0.5 && (0.58..0.65).contains(&hit_l.y) {
                            [0.14, 0.34, 0.72] // crisp blue livery stripe
                        } else {
                            [0.92, 0.93, 0.95]
                        }
                    } else {
                        [0.10, 0.12, 0.16]
                    }
                } else {
                    car.color
                };
                let mut emissive = false;
                // Warm headlights on front bumper (+Z) and crimson brake lamps on rear (-Z)
                if ln.z > 0.5 && hit_l.y > 0.52 && hit_l.y < 0.78 && hit_l.x.abs() > half_w * 0.52 {
                    alb = if car.headlights_on || car.is_police {
                        emissive = true;
                        [1.0, 0.96, 0.82]
                    } else {
                        [0.84, 0.86, 0.88]
                    };
                } else if ln.z < -0.5 && hit_l.y > 0.54 && hit_l.y < 0.80 && hit_l.x.abs() > half_w * 0.52 {
                    alb = [0.88, 0.16, 0.14];
                    emissive = car.headlights_on || car.is_police;
                }
                best = Some((t, rot * ln, alb, 0.30, emissive));
            }
            if let Some((t, ln)) = intersect_aabb(lro, lrd, roof_min, roof_max) {
                if best.is_none_or(|b| t < b.0) {
                    let c = if car.is_police { [0.92, 0.93, 0.95] } else { car.color };
                    best = Some((t, rot * ln, c, 0.34, false));
                }
            }
            if let Some((t, ln)) = intersect_aabb(lro, lrd, dash_min, dash_max) {
                if best.is_none_or(|b| t < b.0) {
                    best = Some((t, rot * ln, [0.16, 0.20, 0.25], 0.40, false));
                }
            }
            if let Some((t, ln)) = intersect_aabb(lro, lrd, rear_win_min, rear_win_max) {
                if best.is_none_or(|b| t < b.0) {
                    let c = if ln.z < -0.5 { [0.20, 0.26, 0.34] } else { [0.14, 0.17, 0.22] };
                    best = Some((t, rot * ln, c, 0.45, false));
                }
            }

            if let Some((t, n, alb, spec, emissive)) = best {
                let idx = py * fb.w + px;
                if t < fb.zbuf[idx] {
                    fb.zbuf[idx] = t;
                    fb.rgb[idx] = if emissive {
                        alb
                    } else {
                        shade_surface(n, -rd, alb, rain, spec)
                    };
                }
            }
        }
    }

    // Crisp A, B, C greenhouse pillars so the cabin reads unmistakably as an open-window car!
    let pillar_col = if car.is_police { [0.16, 0.18, 0.22] } else { [car.color[0] * 0.72, car.color[1] * 0.72, car.color[2] * 0.72] };
    for &sx in &[-1.0f32, 1.0f32] {
        let px_bot = sx * half_w * 0.88;
        let px_top = sx * half_w * 0.80;
        let a0 = car.pos + rot * Vec3::new(px_bot, 0.90, half_l * 0.30);
        let a1 = car.pos + rot * Vec3::new(px_top, 1.40, half_l * 0.20);
        let b0 = car.pos + rot * Vec3::new(px_bot, 0.90, -half_l * 0.14);
        let b1 = car.pos + rot * Vec3::new(px_top, 1.40, -half_l * 0.14);
        let c0 = car.pos + rot * Vec3::new(px_bot, 0.90, -half_l * 0.46);
        let c1 = car.pos + rot * Vec3::new(px_top, 1.40, -half_l * 0.42);
        draw_capsule_prim(cam, fb, a0, a1, 0.036, pillar_col, rain, 0.25);
        draw_capsule_prim(cam, fb, b0, b1, 0.032, [0.14, 0.15, 0.17], rain, 0.25);
        draw_capsule_prim(cam, fb, c0, c1, 0.042, pillar_col, rain, 0.25);
    }

    // Seated driver (+X left US seat) & passenger (-X right seat) silhouettes visible through cabin!
    let draw_occupant = |fb: &mut FrameBuf, seat_x: f32, jacket: [f32; 3], is_driver: bool| {
        let torso_b = car.pos + rot * Vec3::new(seat_x, 0.82, -0.10);
        let torso_t = car.pos + rot * Vec3::new(seat_x, 1.14, -0.06);
        let head_p = car.pos + rot * Vec3::new(seat_x, 1.29, -0.04);
        let sh_l = car.pos + rot * Vec3::new(seat_x + 0.16, 1.12, -0.05);
        let sh_r = car.pos + rot * Vec3::new(seat_x - 0.16, 1.12, -0.05);
        draw_capsule_prim(cam, fb, torso_b, torso_t, 0.125, jacket, rain, 0.08);
        draw_capsule_prim(cam, fb, sh_l, sh_r, 0.068, jacket, rain, 0.08);
        draw_sphere_prim(cam, fb, head_p, 0.098, [0.76, 0.60, 0.49], rain, 0.08);
        // Dark hair crown
        draw_sphere_prim(cam, fb, head_p + rot * Vec3::new(0.0, 0.035, -0.02), 0.092, [0.16, 0.13, 0.12], rain, 0.06);
        if is_driver {
            // Arms forward gripping steering wheel + dark steering wheel rim
            let wheel_c = car.pos + rot * Vec3::new(seat_x, 1.03, 0.22);
            draw_capsule_prim(cam, fb, sh_l, wheel_c + rot * Vec3::new(0.11, 0.0, 0.0), 0.036, jacket, rain, 0.06);
            draw_capsule_prim(cam, fb, sh_r, wheel_c + rot * Vec3::new(-0.11, 0.0, 0.0), 0.036, jacket, rain, 0.06);
            draw_sphere_prim(cam, fb, wheel_c, 0.06, [0.10, 0.11, 0.13], rain, 0.18);
        }
    };
    if let Some(jcol) = car.driver_seated {
        draw_occupant(fb, half_w * 0.40, jcol, true);
    }
    if let Some(jcol) = car.passenger_seated {
        draw_occupant(fb, -half_w * 0.40, jcol, false);
    }

    // Hinged opening driver (+X) and passenger (-X) doors with window sill frames!
    let door_col = if car.is_police { [0.92, 0.93, 0.95] } else { car.color };
    let draw_hinged_door = |fb: &mut FrameBuf, side_x: f32, open: f32| {
        let open = open.clamp(0.0, 1.0);
        if open < 0.03 {
            return;
        }
        // Hinge anchored at front A-pillar (`z = +0.26 * half_l`).
        // Left (+X) door rotates by `-angle` around +Y so its rear edge swings outward (+X).
        // Right (-X) door rotates by `+angle` around +Y so its rear edge swings outward (-X).
        let swing = open * 1.16 * (-side_x.signum());
        let hinge_local = Vec3::new(side_x * half_w, 0.62, half_l * 0.24);
        let door_rot = (rot * Quat::from_rotation_y(swing)).normalize();
        let door_len = 0.98f32;
        let center_world = car.pos + rot * hinge_local + door_rot * Vec3::new(0.0, 0.0, -door_len * 0.5);
        // Main lower door panel (realistic thickness + crisp dark interior trim lining)
        draw_oriented_box(
            cam,
            fb,
            center_world,
            door_rot,
            Vec3::new(0.065, 0.29, door_len * 0.5),
            door_col,
            None,
            rain,
        );
        let trim_offset = door_rot * Vec3::new(-side_x.signum() * 0.042, 0.0, 0.0);
        draw_oriented_box(
            cam,
            fb,
            center_world + trim_offset,
            door_rot,
            Vec3::new(0.032, 0.25, door_len * 0.44),
            [0.16, 0.18, 0.22],
            None,
            rain,
        );
        // Upper door window frame bars (front, top, rear) so the swinging door silhouette is crisp!
        let f_bot = center_world + door_rot * Vec3::new(0.0, 0.29, door_len * 0.46);
        let f_top = center_world + door_rot * Vec3::new(0.0, 0.72, door_len * 0.34);
        let r_bot = center_world + door_rot * Vec3::new(0.0, 0.29, -door_len * 0.46);
        let r_top = center_world + door_rot * Vec3::new(0.0, 0.72, -door_len * 0.44);
        draw_capsule_prim(cam, fb, f_bot, f_top, 0.022, [0.16, 0.18, 0.22], rain, 0.25);
        draw_capsule_prim(cam, fb, f_top, r_top, 0.022, [0.16, 0.18, 0.22], rain, 0.25);
        draw_capsule_prim(cam, fb, r_bot, r_top, 0.022, [0.16, 0.18, 0.22], rain, 0.25);
    };
    draw_hinged_door(fb, 1.0, car.door_open);
    draw_hinged_door(fb, -1.0, car.passenger_door_open);

    // Police cruiser push-bumper & roof red/blue lightbar
    if car.is_police {
        let push_c = car.pos + rot * Vec3::new(0.0, 0.52, half_l + 0.08);
        draw_oriented_box(cam, fb, push_c, rot, Vec3::new(0.42, 0.20, 0.06), [0.10, 0.11, 0.13], None, rain);
        let flash = (car.lightbar_phase * std::f32::consts::TAU).sin() >= 0.0;
        let red_col = if flash { [1.0, 0.12, 0.12] } else { [0.55, 0.10, 0.10] };
        let blue_col = if !flash { [0.12, 0.46, 1.0] } else { [0.10, 0.22, 0.55] };
        let lb_red = car.pos + rot * Vec3::new(0.32, 1.54, -0.06);
        let lb_mid = car.pos + rot * Vec3::new(0.0, 1.54, -0.06);
        let lb_blue = car.pos + rot * Vec3::new(-0.32, 1.54, -0.06);
        draw_oriented_box(cam, fb, lb_red, rot, Vec3::new(0.22, 0.065, 0.12), red_col, Some(red_col), rain);
        draw_oriented_box(cam, fb, lb_mid, rot, Vec3::new(0.10, 0.065, 0.12), [0.92, 0.96, 1.0], Some([0.96, 0.99, 1.0]), rain);
        draw_oriented_box(cam, fb, lb_blue, rot, Vec3::new(0.22, 0.065, 0.12), blue_col, Some(blue_col), rain);
    }

    // 4 wheels as dark rubber spheres + metallic hubcaps
    for &(wx, wz) in &[
        (-half_w * 0.86, half_l * 0.62),
        (half_w * 0.86, half_l * 0.62),
        (-half_w * 0.86, -half_l * 0.62),
        (half_w * 0.86, -half_l * 0.62),
    ] {
        let wpos = car.pos + rot * Vec3::new(wx, 0.34, wz);
        draw_sphere_prim(cam, fb, wpos, 0.34, [0.11, 0.12, 0.13], rain, 0.10);
        let hub = car.pos + rot * Vec3::new(wx * 1.14, 0.34, wz);
        draw_sphere_prim(cam, fb, hub, 0.16, [0.64, 0.66, 0.70], rain, 0.42);
    }
}

/// Draw stylized 3D street & Bay Market props (`ShoppingCart`, `CheckoutCounter`, `StoreShelving`).
fn draw_scene_prop(cam: &Camera3D, fb: &mut FrameBuf, prop: &SceneProp, rain: f32, time_s: f32) {
    match *prop {
        SceneProp::ShoppingCart {
            pos,
            heading,
            has_belongings,
            accent,
        } => {
            let rot = Quat::from_rotation_y(heading);
            let to_w = |v: Vec3| pos + rot * v;
            let steel = [0.68, 0.71, 0.75];
            let wire = 0.014f32;
            let hw = 0.27f32;
            let hl = 0.44f32;

            // 4 caster wheels + lower tubular frame
            for &(sx, sz) in &[(-hw, -hl), (hw, -hl), (-hw, hl), (hw, hl)] {
                draw_sphere_prim(cam, fb, to_w(Vec3::new(sx, 0.06, sz)), 0.055, [0.14, 0.15, 0.17], rain, 0.15);
            }
            let b_fl = to_w(Vec3::new(hw, 0.14, hl));
            let b_fr = to_w(Vec3::new(-hw, 0.14, hl));
            let b_rl = to_w(Vec3::new(hw, 0.14, -hl));
            let b_rr = to_w(Vec3::new(-hw, 0.14, -hl));
            draw_capsule_prim(cam, fb, b_fl, b_rl, wire * 1.2, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_fr, b_rr, wire * 1.2, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_fl, b_fr, wire * 1.2, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_rl, b_rr, wire * 1.2, steel, rain, 0.42);

            // Rear upright posts up to push handle (`y = 0.94`), front angled struts
            let h_l = to_w(Vec3::new(hw, 0.94, -hl - 0.04));
            let h_r = to_w(Vec3::new(-hw, 0.94, -hl - 0.04));
            let f_tl = to_w(Vec3::new(hw, 0.84, hl));
            let f_tr = to_w(Vec3::new(-hw, 0.84, hl));
            let f_bl = to_w(Vec3::new(hw, 0.44, hl));
            let f_br = to_w(Vec3::new(-hw, 0.44, hl));
            let r_bl = to_w(Vec3::new(hw, 0.46, -hl + 0.04));
            let r_br = to_w(Vec3::new(-hw, 0.46, -hl + 0.04));
            let r_tl = to_w(Vec3::new(hw, 0.86, -hl + 0.02));
            let r_tr = to_w(Vec3::new(-hw, 0.86, -hl + 0.02));

            draw_capsule_prim(cam, fb, b_rl, h_l, wire * 1.2, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_rr, h_r, wire * 1.2, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_fl, f_bl, wire * 1.1, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, b_fr, f_br, wire * 1.1, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, f_bl, f_tl, wire, steel, rain, 0.42);
            draw_capsule_prim(cam, fb, f_br, f_tr, wire, steel, rain, 0.42);
            // Push handle grip bar
            draw_capsule_prim(cam, fb, h_l, h_r, 0.024, accent, rain, 0.22);

            // Wire basket rails (bottom, mid, top)
            for &y_lvl in &[0.45f32, 0.65, 0.85] {
                let p1 = to_w(Vec3::new(hw, y_lvl, hl));
                let p2 = to_w(Vec3::new(-hw, y_lvl, hl));
                let p3 = to_w(Vec3::new(-hw, y_lvl, -hl + 0.03));
                let p4 = to_w(Vec3::new(hw, y_lvl, -hl + 0.03));
                draw_capsule_prim(cam, fb, p1, p2, wire, steel, rain, 0.42);
                draw_capsule_prim(cam, fb, p2, p3, wire, steel, rain, 0.42);
                draw_capsule_prim(cam, fb, p3, p4, wire, steel, rain, 0.42);
                draw_capsule_prim(cam, fb, p4, p1, wire, steel, rain, 0.42);
            }
            // Cross ribs on side panels
            for &z_rib in &[-0.18f32, 0.14] {
                draw_capsule_prim(cam, fb, to_w(Vec3::new(hw, 0.45, z_rib)), to_w(Vec3::new(hw, 0.85, z_rib)), wire * 0.8, steel, rain, 0.40);
                draw_capsule_prim(cam, fb, to_w(Vec3::new(-hw, 0.45, z_rib)), to_w(Vec3::new(-hw, 0.85, z_rib)), wire * 0.8, steel, rain, 0.40);
            }
            let _ = (r_bl, r_br, r_tl, r_tr);

            // Packed personal belongings neatly nested inside the basket (zero clipping through rails!)
            if has_belongings {
                // Rolled navy blanket along front of basket
                draw_capsule_prim(
                    cam,
                    fb,
                    to_w(Vec3::new(-0.18, 0.66, 0.20)),
                    to_w(Vec3::new(0.18, 0.68, 0.20)),
                    0.125,
                    [0.24, 0.35, 0.48],
                    rain,
                    0.06,
                );
                // Canvas backpack / duffle in center-back
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(0.02, 0.72, -0.14)),
                    (rot * Quat::from_rotation_y(0.14)).normalize(),
                    Vec3::new(0.19, 0.21, 0.16),
                    [0.48, 0.40, 0.30],
                    None,
                    rain,
                );
                // Cardboard supply box on lower shelf + bright canvas tote peeking up
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(0.0, 0.27, 0.04)),
                    rot,
                    Vec3::new(0.20, 0.12, 0.24),
                    [0.68, 0.56, 0.40],
                    None,
                    rain,
                );
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(-0.08, 0.82, 0.05)),
                    (rot * Quat::from_rotation_z(0.12)).normalize(),
                    Vec3::new(0.11, 0.14, 0.11),
                    [0.72, 0.36, 0.26],
                    None,
                    rain,
                );
            }
        }
        SceneProp::CheckoutCounter {
            pos,
            heading,
            register_open,
            alarm_flash,
        } => {
            let rot = Quat::from_rotation_y(heading);
            let to_w = |v: Vec3| pos + rot * v;
            // Counter cabinet body (`2.5 m` wide along X, `0.78 m` deep along Z, `0.90 m` tall)
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(0.0, 0.45, 0.0)),
                rot,
                Vec3::new(1.25, 0.45, 0.39),
                [0.22, 0.34, 0.29], // Bay Market deep pine cabinet
                None,
                rain,
            );
            // Crisp warm stone countertop (`y = 0.90..0.96`)
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(0.0, 0.93, 0.0)),
                rot,
                Vec3::new(1.29, 0.035, 0.43),
                [0.84, 0.82, 0.77],
                None,
                rain,
            );
            // Dark rubber conveyor belt on right half of counter
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(0.56, 0.965, 0.0)),
                rot,
                Vec3::new(0.58, 0.015, 0.26),
                [0.14, 0.15, 0.17],
                None,
                rain,
            );
            // Grocery items sitting on conveyor belt (milk carton + produce bag)
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(0.66, 1.07, 0.04)),
                rot,
                Vec3::new(0.06, 0.10, 0.06),
                [0.90, 0.92, 0.94],
                None,
                rain,
            );
            draw_sphere_prim(cam, fb, to_w(Vec3::new(0.42, 1.04, -0.02)), 0.075, [0.84, 0.48, 0.18], rain, 0.10);

            // Cash register base + sliding cash drawer (`register_open`)
            let reg_x = -0.36f32;
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(reg_x, 1.03, 0.02)),
                rot,
                Vec3::new(0.24, 0.07, 0.22),
                [0.18, 0.20, 0.24],
                None,
                rain,
            );
            if register_open {
                // Open sliding cash drawer with crisp green currency bills!
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(reg_x, 1.01, -0.26)),
                    rot,
                    Vec3::new(0.21, 0.045, 0.18),
                    [0.24, 0.26, 0.30],
                    None,
                    rain,
                );
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(reg_x, 1.055, -0.26)),
                    rot,
                    Vec3::new(0.17, 0.012, 0.13),
                    [0.32, 0.68, 0.38],
                    None,
                    rain,
                );
            }
            // Angled POS monitor stand + GLOWING cash register display screen!
            let flash_on = alarm_flash && ((time_s * 5.0).sin() >= -0.25);
            let screen_col = if flash_on {
                [1.0, 0.24, 0.18] // pulsing silent-alarm crimson screen!
            } else {
                [0.26, 0.92, 0.72] // crisp glowing emerald POS display
            };
            draw_capsule_prim(
                cam,
                fb,
                to_w(Vec3::new(reg_x, 1.10, 0.06)),
                to_w(Vec3::new(reg_x, 1.24, 0.06)),
                0.025,
                [0.14, 0.16, 0.19],
                rain,
                0.28,
            );
            let scr_rot = (rot * Quat::from_rotation_x(-0.22)).normalize();
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(reg_x, 1.28, 0.05)),
                scr_rot,
                Vec3::new(0.20, 0.13, 0.022),
                [0.12, 0.14, 0.17],
                Some(screen_col),
                rain,
            );
            // Under-counter silent-alarm pulsing beacon when triggered
            if alarm_flash {
                let led_col = if flash_on { [1.0, 0.14, 0.12] } else { [0.52, 0.10, 0.10] };
                draw_emissive_sphere(cam, fb, to_w(Vec3::new(reg_x + 0.30, 0.85, 0.42)), 0.036, led_col);
            }
        }
        SceneProp::StoreShelving { pos, heading, length } => {
            let rot = Quat::from_rotation_y(heading);
            let to_w = |v: Vec3| pos + rot * v;
            let hl = (length * 0.5).max(0.8);
            // Back panel + 3 horizontal shelf decks + colorful retail product boxes
            draw_oriented_box(
                cam,
                fb,
                to_w(Vec3::new(0.0, 0.92, -0.20)),
                rot,
                Vec3::new(hl, 0.92, 0.04),
                [0.78, 0.77, 0.74],
                None,
                rain,
            );
            let item_cols = [
                [0.82, 0.30, 0.24],
                [0.24, 0.56, 0.38],
                [0.86, 0.68, 0.24],
                [0.26, 0.46, 0.72],
            ];
            for (si, &sy) in [0.36f32, 0.86, 1.36].iter().enumerate() {
                draw_oriented_box(
                    cam,
                    fb,
                    to_w(Vec3::new(0.0, sy, 0.0)),
                    rot,
                    Vec3::new(hl, 0.025, 0.22),
                    [0.64, 0.66, 0.68],
                    None,
                    rain,
                );
                let n_boxes = ((length * 1.6) as usize).clamp(3, 7);
                for bi in 0..n_boxes {
                    let frac = (bi as f32 + 0.5) / n_boxes as f32;
                    let bx = -hl * 0.86 + frac * hl * 1.72;
                    let col = item_cols[(bi + si) % item_cols.len()];
                    draw_oriented_box(
                        cam,
                        fb,
                        to_w(Vec3::new(bx, sy + 0.14, 0.02)),
                        rot,
                        Vec3::new(0.14, 0.12, 0.12),
                        col,
                        None,
                        rain,
                    );
                }
            }
        }
    }
}

#[inline]
fn sample_zbuf(fb: &FrameBuf, px_out: f32, py_out: f32) -> f32 {
    let sx = (px_out * 2.0).round() as i32;
    let sy = (py_out * 2.0).round() as i32;
    if sx >= 0 && sy >= 0 && (sx as usize) < fb.w && (sy as usize) < fb.h {
        fb.zbuf[sy as usize * fb.w + sx as usize]
    } else {
        f32::INFINITY
    }
}

fn draw_ring_aa(canvas: &mut Canvas, cx: f32, cy: f32, r: f32, thickness: f32, c: [u8; 3], alpha: f32) {
    let x0 = (cx - r - thickness - 2.0).floor() as i32;
    let x1 = (cx + r + thickness + 2.0).ceil() as i32;
    let y0 = (cy - r - thickness - 2.0).floor() as i32;
    let y1 = (cy + r + thickness + 2.0).ceil() as i32;
    let half = thickness * 0.5;
    for py in y0.max(0)..=y1.min(canvas.h as i32 - 1) {
        for px in x0.max(0)..=x1.min(canvas.w as i32 - 1) {
            let d = ((px as f32 + 0.5 - cx).hypot(py as f32 + 0.5 - cy) - r).abs();
            let cov = (half + 0.7 - d).clamp(0.0, 1.0);
            if cov > 0.01 {
                canvas.blend_px(px, py, c, cov * alpha);
            }
        }
    }
}

/// Draw soft rising cigarette smoke wisps (plus optional gentle exhale plume), depth-tested
/// against foreground geometry so smoke never draws over occluders.
fn draw_smoke_wisps(
    cam: &Camera3D,
    fb: &FrameBuf,
    panel: &mut Canvas,
    cig_tip: Vec3,
    exhale_opt: Option<Vec3>,
    smoke_phase: f32,
    time_s: f32,
) {
    // 7 delicate rising wisps from the lit cigarette ember tip
    for k in 0..7 {
        let u = (k as f32 + (time_s * 1.4).fract()) / 7.0;
        let drift_x = (time_s * 1.9 + u * 5.2 + smoke_phase * 4.0).sin() * (0.018 + 0.075 * u);
        let drift_z = (time_s * 1.5 + u * 4.1).cos() * (0.015 + 0.055 * u);
        let p = cig_tip + Vec3::new(drift_x, 0.04 + u * 0.46, drift_z);
        if let Some((px, py, z)) = cam.project(p) {
            if z < sample_zbuf(fb, px, py) + 0.35 {
                let rad_px = ((0.022 + 0.058 * u) * panel.h as f32 / (z * 1.25)).clamp(2.2, 16.0);
                let alpha = (0.34 * (1.0 - u).powf(0.85)).clamp(0.04, 0.36);
                panel.fill_circle_aa(px, py, rad_px, [224, 232, 240], alpha);
            }
        }
    }
    // Gentle mouth exhale cloud during exhale portion of `SmokePuffIdle`
    if let Some(mouth_p) = exhale_opt {
        for k in 0..5 {
            let u = (k as f32 + 0.35) / 5.0;
            let p = mouth_p + Vec3::new((u * 3.8).sin() * 0.04, 0.06 + u * 0.34, 0.08 + u * 0.20);
            if let Some((px, py, z)) = cam.project(p) {
                if z < sample_zbuf(fb, px, py) + 0.45 {
                    let rad_px = ((0.036 + 0.072 * u) * panel.h as f32 / (z * 1.25)).clamp(3.0, 20.0);
                    let alpha = (0.30 * (1.0 - u * 0.78)).clamp(0.05, 0.32);
                    panel.fill_circle_aa(px, py, rad_px, [230, 236, 244], alpha);
                }
            }
        }
    }
}

/// Subtle ear-level pulsing 911 acoustic ring beside phone-to-ear indicator.
fn draw_911_acoustic_ring(
    cam: &Camera3D,
    fb: &FrameBuf,
    panel: &mut Canvas,
    ear_pos: Vec3,
    dial_phase: f32,
    time_s: f32,
) {
    if let Some((px, py, z)) = cam.project(ear_pos) {
        if z < sample_zbuf(fb, px, py) + 0.45 {
            let p1 = (time_s * 1.7 + dial_phase).fract();
            let p2 = (p1 + 0.5).fract();
            for &(u, col) in &[(p1, [76, 224, 255]), (p2, [255, 202, 74])] {
                let r = 5.0 + u * 10.5;
                let a = (1.0 - u).powf(0.8) * 0.78;
                draw_ring_aa(panel, px, py, r, 1.6, col, a);
            }
        }
    }
}

/// Subtle emissive red/blue strobe bloom around an arriving police cruiser roof lightbar.
fn draw_police_lightbar_glow(cam: &Camera3D, fb: &FrameBuf, panel: &mut Canvas, car: &SceneCar) {
    let rot = Quat::from_rotation_y(car.heading);
    let flash = (car.lightbar_phase * std::f32::consts::TAU).sin() >= 0.0;
    let red_p = car.pos + rot * Vec3::new(0.32, 1.56, -0.06);
    let blue_p = car.pos + rot * Vec3::new(-0.32, 1.56, -0.06);
    if let Some((px, py, z)) = cam.project(red_p) {
        if z < sample_zbuf(fb, px, py) + 0.55 {
            let a = if flash { 0.44 } else { 0.16 };
            panel.fill_circle_aa(px, py, if flash { 15.0 } else { 8.0 }, [255, 48, 48], a);
            panel.fill_circle_aa(px, py, if flash { 6.5 } else { 4.0 }, [255, 195, 195], a * 1.4);
        }
    }
    if let Some((px, py, z)) = cam.project(blue_p) {
        if z < sample_zbuf(fb, px, py) + 0.55 {
            let a = if !flash { 0.44 } else { 0.16 };
            panel.fill_circle_aa(px, py, if !flash { 15.0 } else { 8.0 }, [48, 138, 255], a);
            panel.fill_circle_aa(px, py, if !flash { 6.5 } else { 4.0 }, [195, 224, 255], a * 1.4);
        }
    }
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Render a 1920x1080 2x5 filmstrip contact sheet for S1, S2, S3, or S5.
pub fn render_contact_sheet_1920x1080(
    world: &SandboxWorld,
    header_title: &str,
    frames: &[FrameScene],
    actor_legend: &[(String, [f32; 3])],
) -> Canvas {
    let mut sheet = Canvas::new(1920, 1080, [16, 20, 26]);
    // Header bar (42 px)
    sheet.fill_rect(0, 0, 1920, 42, [22, 28, 36]);
    sheet.fill_rect(0, 41, 1920, 1, [48, 58, 72]);
    draw_text_shadow(&mut sheet.rgb, 1920, 1080, 16, 14, header_title, 2, [240, 246, 252]);

    // 2 rows x 5 columns = 10 panels (`376 x 492` each)
    let pw = 376usize;
    let ph = 492usize;
    let x_pad = 8usize;
    let x_gap = 6usize;
    let y_top = 48usize;
    let y_gap = 8usize;

    for (idx, frame) in frames.iter().take(10).enumerate() {
        let row = idx / 5;
        let col = idx % 5;
        let dst_x = x_pad + col * (pw + x_gap);
        let dst_y = y_top + row * (ph + y_gap);
        let panel = render_panel_3d(world, frame, pw, ph);
        sheet.blit(dst_x, dst_y, &panel);
    }

    // Footer legend bar (32 px at bottom: y = 1048..1080)
    draw_footer_legend(&mut sheet, 1048, actor_legend);
    sheet
}

/// Top-down citizen trail for S4 rain detour map.
#[derive(Clone, Debug)]
pub struct TopDownTrail {
    pub tag: String,
    pub color: [f32; 3],
    pub points_xz: Vec<([f32; 2], bool)>, // (pos_xz, is_raining)
}

/// Render a 1920x1080 sheet for S4: 2x5 = 10 sequential 3D perspective frames on top
/// PLUS a dedicated full-width top-down block & shelter detour map at the bottom!
pub fn render_s4_rain_sheet_1920x1080(
    world: &SandboxWorld,
    header_title: &str,
    frames: &[FrameScene],
    trails: &[TopDownTrail],
    actor_legend: &[(String, [f32; 3])],
) -> Canvas {
    let mut sheet = Canvas::new(1920, 1080, [16, 20, 26]);
    sheet.fill_rect(0, 0, 1920, 40, [22, 28, 36]);
    sheet.fill_rect(0, 39, 1920, 1, [48, 58, 72]);
    draw_text_shadow(&mut sheet.rgb, 1920, 1080, 16, 13, header_title, 2, [240, 246, 252]);

    // 2x5 = 10 3D perspective panels (`376 x 370` each)
    let pw = 376usize;
    let ph = 370usize;
    let x_pad = 8usize;
    let x_gap = 6usize;
    let y_top = 46usize;
    let y_gap = 6usize;

    for (idx, frame) in frames.iter().take(10).enumerate() {
        let row = idx / 5;
        let col = idx % 5;
        let dst_x = x_pad + col * (pw + x_gap);
        let dst_y = y_top + row * (ph + y_gap);
        let panel = render_panel_3d(world, frame, pw, ph);
        sheet.blit(dst_x, dst_y, &panel);
    }

    // Bottom dedicated Top-Down Block & Shelter Detour Map (y = 798..1046, 1904 x 248)
    let map_x = 8i32;
    let map_y = 798i32;
    let map_w = 1904i32;
    let map_h = 246i32;
    sheet.fill_rect(map_x, map_y, map_w, map_h, [28, 34, 42]);
    sheet.stroke_rect(map_x, map_y, map_w, map_h, [60, 72, 88]);

    // Map world window: x in [12, 118], z in [-14, +14]
    let x_min = 12.0f32;
    let x_max = 118.0f32;
    let z_min = -14.0f32;
    let z_max = 14.0f32;
    let to_px = |wx: f32, wz: f32| -> (f32, f32) {
        let sx = map_x as f32 + 12.0 + ((wx - x_min) / (x_max - x_min)) * (map_w as f32 - 24.0);
        let sy = map_y as f32 + 28.0 + ((wz - z_min) / (z_max - z_min)) * (map_h as f32 - 40.0);
        (sx, sy)
    };

    // Draw sidewalks, asphalt street, crosswalk at x = 80, Park, Cafe, Bay Market
    let (_, sy_sw_n0) = to_px(x_min, -7.8);
    let (_, sy_road_n) = to_px(x_min, -3.6);
    let (_, sy_road_s) = to_px(x_min, 3.6);
    let (_, sy_sw_s1) = to_px(x_min, 7.8);
    sheet.fill_rect(map_x + 12, sy_sw_n0 as i32, map_w - 24, (sy_sw_s1 - sy_sw_n0) as i32, [74, 78, 84]);
    sheet.fill_rect(map_x + 12, sy_road_n as i32, map_w - 24, (sy_road_s - sy_road_n) as i32, [42, 46, 52]);
    // Dashed center line
    let (_, sy_mid) = to_px(x_min, 0.0);
    for gx in (16..114).step_by(4) {
        let (x0, _) = to_px(gx as f32, 0.0);
        let (x1, _) = to_px((gx + 2) as f32, 0.0);
        sheet.draw_line_aa(x0, sy_mid, x1, sy_mid, 1.5, [190, 160, 62], 0.85);
    }
    // Crosswalk bars at x = 80
    let (cx80, _) = to_px(80.0, 0.0);
    for k in -3..=3 {
        let (_, cy) = to_px(80.0, k as f32 * 0.95);
        sheet.fill_rect((cx80 - 10.0) as i32, cy as i32 - 2, 20, 4, [200, 206, 212]);
    }
    // Cafe box (north), Bay Market box (north), Pocket Park box (south)
    let draw_zone = |sheet: &mut Canvas, x0: f32, z0: f32, x1: f32, z1: f32, col: [u8; 3], label: &str| {
        let (px0, py0) = to_px(x0, z0);
        let (px1, py1) = to_px(x1, z1);
        sheet.fill_rect(px0 as i32, py0 as i32, (px1 - px0) as i32, (py1 - py0) as i32, col);
        sheet.stroke_rect(px0 as i32, py0 as i32, (px1 - px0) as i32, (py1 - py0) as i32, [190, 200, 210]);
        let tw = text_width(label, 1) as i32;
        draw_text_shadow(
            &mut sheet.rgb,
            sheet.w,
            sheet.h,
            ((px0 + px1) * 0.5) as i32 - tw / 2,
            ((py0 + py1) * 0.5) as i32 - 4,
            label,
            1,
            [244, 248, 252],
        );
    };
    draw_zone(&mut sheet, 35.0, -13.2, 58.0, -7.8, [132, 68, 56], "CAFE (SHELTER)");
    draw_zone(&mut sheet, 88.0, -13.2, 114.0, -7.8, [64, 108, 78], "BAY MARKET (SHELTER)");
    draw_zone(&mut sheet, 30.0, 7.8, 62.0, 13.2, [52, 110, 62], "POCKET PARK (EXPOSED)");

    // Draw trajectories: muted dashed-style before rain, bright thick solid after rain onset
    for trail in trails {
        let c = rgb_f32_to_u8(trail.color);
        let c_dry = [(c[0] as f32 * 0.55) as u8, (c[1] as f32 * 0.55) as u8, (c[2] as f32 * 0.55) as u8];
        for win in trail.points_xz.windows(2) {
            let (p0, rain0) = win[0];
            let (p1, rain1) = win[1];
            let (x0, y0) = to_px(p0[0], p0[1]);
            let (x1, y1) = to_px(p1[0], p1[1]);
            if rain0 || rain1 {
                sheet.draw_line_aa(x0, y0, x1, y1, 2.8, c, 0.95);
            } else {
                sheet.draw_line_aa(x0, y0, x1, y1, 1.8, c_dry, 0.70);
            }
        }
        // Mark rain onset point & end arrow
        if let Some((onset_pt, _)) = trail.points_xz.iter().find(|(_, r)| *r) {
            let (ox, oy) = to_px(onset_pt[0], onset_pt[1]);
            sheet.fill_circle_aa(ox, oy, 4.5, [76, 188, 255], 0.95);
        }
        if let Some((end_pt, _)) = trail.points_xz.last() {
            let (ex, ey) = to_px(end_pt[0], end_pt[1]);
            sheet.fill_circle_aa(ex, ey, 5.0, c, 1.0);
            draw_text_shadow(&mut sheet.rgb, sheet.w, sheet.h, ex as i32 + 7, ey as i32 - 4, &trail.tag, 1, [242, 246, 252]);
        }
    }

    draw_text_shadow(
        &mut sheet.rgb,
        1920,
        1080,
        map_x + 14,
        map_y + 8,
        "TOP-DOWN BLOCK & RAIN DETOUR MAP  |  BLUE DOT = RAIN ONSET  |  THICK LINE = POST-RAIN PATH",
        1,
        [226, 234, 244],
    );

    draw_footer_legend(&mut sheet, 1048, actor_legend);
    sheet
}

fn draw_footer_legend(sheet: &mut Canvas, y0: i32, actor_legend: &[(String, [f32; 3])]) {
    let w = sheet.w;
    let h = sheet.h;
    sheet.fill_rect(0, y0, w as i32, h as i32 - y0, [20, 25, 32]);
    sheet.fill_rect(0, y0, w as i32, 1, [46, 56, 70]);

    let mut cx = 16i32;
    let cy = y0 + 11;
    let item = |sheet: &mut Canvas, cx: &mut i32, col: [u8; 3], label: &str| {
        sheet.fill_rect(*cx, cy - 1, 10, 10, col);
        *cx += 14;
        draw_text(&mut sheet.rgb, w, h, *cx, cy, label, 1, [218, 226, 236]);
        *cx += text_width(label, 1) as i32 + 18;
    };
    item(sheet, &mut cx, [36, 236, 255], "EYE GAZE");
    item(sheet, &mut cx, [250, 212, 48], "HEAD FWD");
    item(sheet, &mut cx, [148, 160, 176], "TORSO FWD");
    item(sheet, &mut cx, [20, 218, 76], "PLANTED FOOT");
    item(sheet, &mut cx, [250, 108, 12], "FOOT SLIDE/ERR");
    cx += 12;
    for (tag, col) in actor_legend {
        item(sheet, &mut cx, rgb_f32_to_u8(*col), tag);
    }
}

#[inline]
fn rgb_f32_to_u8(c: [f32; 3]) -> [u8; 3] {
    [
        (c[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (c[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

// ------------------------------------------------------------------ S6 1600x1000 Dashboard

/// Data structure rendered into the S6 `1600 x 1000` Cohort & Causality Lab PNG.
#[derive(Clone, Debug)]
pub struct S6DashboardData {
    pub title: String,
    pub witness_trails: Vec<([f32; 2], [f32; 2], [u8; 3])>, // (start_xz, end_xz, reaction color)
    pub incident_xz: [f32; 2],
    pub reaction_counts: Vec<(String, usize, [u8; 3])>,
    pub shannon_entropy_bits: f32,
    pub distinct_reactions: usize,
    pub max_share_pct: f32,
    /// Four ablation bar panels: `(panel_title, metric_unit, bars: Vec<(label, value, max_val, color)>)`
    pub ablations: Vec<(String, String, Vec<(String, f32, f32, [u8; 3])>)>,
}

/// Render the crisp `1600 x 1000` S6 Cohort Lab dashboard PNG (2D trajectory map +
/// 50-witness reaction distribution + 4 controlled causal ablation bar charts).
pub fn render_s6_dashboard_1600x1000(data: &S6DashboardData) -> Canvas {
    let mut c = Canvas::new(1600, 1000, [16, 20, 26]);
    c.fill_rect(0, 0, 1600, 48, [22, 28, 36]);
    c.fill_rect(0, 47, 1600, 1, [50, 62, 78]);
    draw_text_shadow(&mut c.rgb, 1600, 1000, 18, 16, &data.title, 2, [242, 248, 255]);

    // Top-left panel (x=16..792, y=64..536): 50-Witness Top-Down 2D Trajectory Map
    let mx = 16i32;
    let my = 64i32;
    let mw = 776i32;
    let mh = 472i32;
    c.fill_rect(mx, my, mw, mh, [24, 30, 38]);
    c.stroke_rect(mx, my, mw, mh, [56, 68, 84]);
    draw_text_shadow(
        &mut c.rgb,
        1600,
        1000,
        mx + 14,
        my + 12,
        "50-WITNESS INCIDENT TRAJECTORY MAP (TOP-DOWN XZ, METRES)",
        1,
        [232, 238, 246],
    );
    // Grid lines centered on incident
    let cx = mx as f32 + mw as f32 * 0.5;
    let cy = my as f32 + mh as f32 * 0.53;
    let scale_px_m = 13.5f32; // +/- 26 m horizontal, +/- 15 m vertical
    for m in -24..=24 {
        if m % 4 == 0 {
            let gx = cx + m as f32 * scale_px_m;
            if gx > (mx + 10) as f32 && gx < (mx + mw - 10) as f32 {
                c.draw_line_aa(gx, (my + 34) as f32, gx, (my + mh - 14) as f32, 1.0, [36, 44, 54], 0.9);
            }
        }
    }
    for m in -12..=12 {
        if m % 4 == 0 {
            let gy = cy + m as f32 * scale_px_m;
            if gy > (my + 34) as f32 && gy < (my + mh - 14) as f32 {
                c.draw_line_aa((mx + 10) as f32, gy, (mx + mw - 10) as f32, gy, 1.0, [36, 44, 54], 0.9);
            }
        }
    }
    // Incident marker
    let ix = cx;
    let iy = cy;
    c.fill_circle_aa(ix, iy, 8.0, [238, 66, 68], 0.95);
    draw_text_shadow(&mut c.rgb, 1600, 1000, ix as i32 + 10, iy as i32 - 4, "INCIDENT", 1, [252, 180, 180]);

    for &(p0, p1, col) in &data.witness_trails {
        let sx0 = cx + (p0[0] - data.incident_xz[0]) * scale_px_m;
        let sy0 = cy + (p0[1] - data.incident_xz[1]) * scale_px_m;
        let sx1 = cx + (p1[0] - data.incident_xz[0]) * scale_px_m;
        let sy1 = cy + (p1[1] - data.incident_xz[1]) * scale_px_m;
        c.fill_circle_aa(sx0, sy0, 2.5, [120, 132, 148], 0.75);
        if (sx1 - sx0).hypot(sy1 - sy0) > 2.5 {
            c.draw_arrow_2d(sx0, sy0, sx1, sy1, 2.0, 6.0, col);
        } else {
            c.fill_circle_aa(sx1, sy1, 4.5, col, 0.95);
        }
    }

    // Top-right panel (x=808..1584, y=64..536): 50-Witness Reaction Distribution Bar Chart
    let rx = 808i32;
    let ry = 64i32;
    let rw = 776i32;
    let rh = 472i32;
    c.fill_rect(rx, ry, rw, rh, [24, 30, 38]);
    c.stroke_rect(rx, ry, rw, rh, [56, 68, 84]);
    draw_text_shadow(
        &mut c.rgb,
        1600,
        1000,
        rx + 14,
        ry + 12,
        "50-WITNESS REACTION DISTRIBUTION & DIVERSITY ENTROPY",
        1,
        [232, 238, 246],
    );
    let stats_line = format!(
        "DISTINCT: {}   |   SHANNON H: {:.2} BITS   |   MAX SHARE: {:.1}%",
        data.distinct_reactions, data.shannon_entropy_bits, data.max_share_pct
    );
    draw_pill_label(&mut c.rgb, 1600, 1000, rx + 18, ry + 34, &stats_line, 1, [34, 44, 58], 0.95, [196, 224, 248]);

    let total_w: usize = data.reaction_counts.iter().map(|x| x.1).sum::<usize>().max(1);
    let max_cnt = data.reaction_counts.iter().map(|x| x.1).max().unwrap_or(1).max(1);
    let bar_x0 = rx + 195;
    let bar_max_w = rw - 285;
    let row_h = ((rh - 84) / data.reaction_counts.len().max(1) as i32).clamp(24, 42);
    for (i, (label, cnt, col)) in data.reaction_counts.iter().enumerate() {
        let by = ry + 66 + i as i32 * row_h;
        draw_text(&mut c.rgb, 1600, 1000, rx + 16, by + 6, label, 1, [215, 224, 236]);
        let bw = ((*cnt as f32 / max_cnt as f32) * bar_max_w as f32).round() as i32;
        c.fill_rect(bar_x0, by + 3, bar_max_w, row_h - 10, [34, 40, 48]);
        if bw > 0 {
            c.fill_rect(bar_x0, by + 3, bw, row_h - 10, *col);
        }
        let pct = *cnt as f32 * 100.0 / total_w as f32;
        let val_str = format!("{} ({:.0}%)", cnt, pct);
        draw_text(&mut c.rgb, 1600, 1000, bar_x0 + bar_max_w + 10, by + 6, &val_str, 1, [232, 240, 248]);
    }

    // Bottom row (y=552..984): 4 Controlled Causal Ablation Charts side-by-side (`380 x 432` each)
    let aw = 380i32;
    let ah = 432i32;
    let ay = 552i32;
    for (idx, (title, unit, bars)) in data.ablations.iter().take(4).enumerate() {
        let ax = 16 + idx as i32 * (aw + 16);
        c.fill_rect(ax, ay, aw, ah, [24, 30, 38]);
        c.stroke_rect(ax, ay, aw, ah, [56, 68, 84]);
        draw_text_shadow(&mut c.rgb, 1600, 1000, ax + 12, ay + 12, title, 1, [236, 242, 250]);
        draw_text(&mut c.rgb, 1600, 1000, ax + 12, ay + 28, unit, 1, [156, 170, 188]);

        let plot_x = ax + 36;
        let plot_y = ay + 54;
        let plot_w = aw - 52;
        let plot_h = ah - 118;
        c.fill_rect(plot_x, plot_y, plot_w, plot_h, [19, 24, 31]);
        c.stroke_rect(plot_x, plot_y, plot_w, plot_h, [46, 56, 68]);

        // Horizontal reference lines (25%, 50%, 75%)
        for frac in [0.25f32, 0.50, 0.75] {
            let gy = plot_y + plot_h - (plot_h as f32 * frac) as i32;
            c.fill_rect(plot_x + 1, gy, plot_w - 2, 1, [34, 42, 52]);
        }

        let n = bars.len().max(1);
        let slot_w = plot_w / n as i32;
        let bar_w = (slot_w - 18).clamp(18, 64);
        for (bi, (blabel, val, vmax, bcol)) in bars.iter().enumerate() {
            let vmax = vmax.max(1e-4);
            let frac = (*val / vmax).clamp(0.0, 1.0);
            let bh = (frac * (plot_h as f32 - 22.0)).round() as i32;
            let bx = plot_x + bi as i32 * slot_w + (slot_w - bar_w) / 2;
            let by = plot_y + plot_h - bh;
            if bh > 0 {
                c.fill_rect(bx, by, bar_w, bh, *bcol);
            }
            let vtxt = if blabel.ends_with('+') && *val > 0.005 {
                format!("+{:.2}", val)
            } else {
                format!("{:.2}", val)
            };
            let vtw = text_width(&vtxt, 1) as i32;
            draw_text(&mut c.rgb, 1600, 1000, bx + bar_w / 2 - vtw / 2, (by - 12).max(plot_y + 4), &vtxt, 1, [240, 246, 252]);
            let ltw = text_width(blabel, 1) as i32;
            draw_text(&mut c.rgb, 1600, 1000, bx + bar_w / 2 - ltw / 2, plot_y + plot_h + 10, blabel, 1, [202, 212, 224]);
        }
    }
    c
}

// ------------------------------------------------------------------ S10 1920x1080 Real-Earth Stories & Causality Lab

/// One quantitative chart card in S10's bottom dashboard row.
#[derive(Clone, Debug)]
pub struct S10ChartCard {
    pub title: String,
    pub subtitle: String,
    pub badge: String,
    /// `(label, value, max_val, suffix, color)`
    pub bars: Vec<(String, f32, f32, String, [u8; 3])>,
}

/// Complete payload for S10 (`1920 x 1080`): 5 top 3D real-earth street story panels +
/// 5 aligned bottom quantitative causality lab dashboards + legend.
pub struct S10ShowcaseData {
    pub title: String,
    pub frames: Vec<(String, FrameScene)>,
    pub charts: Vec<S10ChartCard>,
    pub actor_legend: Vec<(String, [f32; 3])>,
}

/// Render S10 (`1920 x 1080`): top row = 5 crisp 3D street-story panels (corner hangout,
/// smoke exhale, unhoused cart dry, unhoused rain awning shelter, autonomous NPC bump->argument);
/// bottom row = 5 aligned 100-citizen causality lab charts.
pub fn render_s10_earth_showcase_1920x1080(world: &SandboxWorld, data: &S10ShowcaseData) -> Canvas {
    let mut sheet = Canvas::new(1920, 1080, [16, 20, 26]);
    sheet.fill_rect(0, 0, 1920, 42, [22, 28, 36]);
    sheet.fill_rect(0, 41, 1920, 1, [48, 58, 72]);
    draw_text_shadow(&mut sheet.rgb, 1920, 1080, 16, 14, &data.title, 2, [240, 246, 252]);

    // Top row: 5 3D panels (`376 x 476` each, y = 48..524)
    let pw = 376usize;
    let ph = 476usize;
    let x_pad = 8usize;
    let x_gap = 6usize;
    let y_top = 48usize;
    for (col, (caption, frame)) in data.frames.iter().take(5).enumerate() {
        let dst_x = x_pad + col * (pw + x_gap);
        let mut panel = render_panel_3d(world, frame, pw, ph);
        // Clean bottom caption pill on each top-row 3D story beat
        let cw = text_width(caption, 1) as i32;
        let cx = ((pw as i32 - cw) / 2).max(8);
        draw_pill_label(&mut panel.rgb, pw, ph, cx, ph as i32 - 18, caption, 1, [16, 21, 28], 0.84, [236, 244, 252]);
        sheet.blit(dst_x, y_top, &panel);
    }

    // Bottom row: 5 aligned Causality Lab charts (`376 x 506` each, y = 534..1040)
    let cy = 534i32;
    let ch = 506i32;
    for (col, card) in data.charts.iter().take(5).enumerate() {
        let cx = (x_pad + col * (pw + x_gap)) as i32;
        let cw = pw as i32;
        sheet.fill_rect(cx, cy, cw, ch, [24, 30, 38]);
        sheet.stroke_rect(cx, cy, cw, ch, [56, 68, 84]);
        draw_text_shadow(&mut sheet.rgb, 1920, 1080, cx + 12, cy + 12, &card.title, 1, [238, 244, 252]);
        draw_text(&mut sheet.rgb, 1920, 1080, cx + 12, cy + 28, &card.subtitle, 1, [156, 170, 188]);
        if !card.badge.is_empty() {
            draw_pill_label(&mut sheet.rgb, 1920, 1080, cx + 14, cy + 46, &card.badge, 1, [34, 44, 58], 0.95, [196, 226, 250]);
        }

        let plot_x = cx + 18;
        let plot_y = cy + 72;
        let plot_w = cw - 36;
        let plot_h = ch - 122;
        sheet.fill_rect(plot_x, plot_y, plot_w, plot_h, [19, 24, 31]);
        sheet.stroke_rect(plot_x, plot_y, plot_w, plot_h, [46, 56, 68]);

        for frac in [0.25f32, 0.50, 0.75] {
            let gy = plot_y + plot_h - (plot_h as f32 * frac) as i32;
            sheet.fill_rect(plot_x + 1, gy, plot_w - 2, 1, [34, 42, 52]);
        }

        let n = card.bars.len().max(1);
        let slot_w = plot_w / n as i32;
        let bar_w = (slot_w - 14).clamp(16, 60);
        for (bi, (blabel, val, vmax, suffix, bcol)) in card.bars.iter().enumerate() {
            let vmax = vmax.max(1e-4);
            let frac = (*val / vmax).clamp(0.0, 1.0);
            let bh = (frac * (plot_h as f32 - 26.0)).round() as i32;
            let bx = plot_x + bi as i32 * slot_w + (slot_w - bar_w) / 2;
            let by = plot_y + plot_h - bh;
            if bh > 0 {
                sheet.fill_rect(bx, by, bar_w, bh, *bcol);
            }
            let vtxt = if suffix.is_empty() {
                format!("{:.2}", val)
            } else {
                format!("{:.1}{}", val, suffix)
            };
            let vtw = text_width(&vtxt, 1) as i32;
            draw_text(&mut sheet.rgb, 1920, 1080, bx + bar_w / 2 - vtw / 2, (by - 12).max(plot_y + 4), &vtxt, 1, [242, 246, 252]);
            let ltw = text_width(blabel, 1) as i32;
            draw_text(&mut sheet.rgb, 1920, 1080, bx + bar_w / 2 - ltw / 2, plot_y + plot_h + 10, blabel, 1, [202, 212, 224]);
        }
    }

    draw_footer_legend(&mut sheet, 1048, &data.actor_legend);
    sheet
}
