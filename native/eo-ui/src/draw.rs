//! The 2D layer: a draw list of rounded SDF quads, analytic drop shadows,
//! frosted-glass panels, circular arcs, glyphs, images and fans, built by a
//! `Painter` and drawn by `UiGpu` in one render pass with one pipeline.

use crate::text::{ATLAS_SIZE, TextStyle, TextSystem};
use crate::theme::{Color, rgba};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;

#[cfg(test)]
mod hdr_output;

pub const MODE_FILL: u32 = 0;
pub const MODE_GLYPH: u32 = 1;
pub const MODE_IMAGE: u32 = 2;
pub const MODE_RADAR: u32 = 3;
pub const MODE_ELLIPSE: u32 = 4;
pub const MODE_SHADOW: u32 = 5;
pub const MODE_GLASS: u32 = 6;
pub const MODE_RRECT_STROKE: u32 = 7;
pub const MODE_ARC: u32 = 8;
/// (`--car-hud`) An instrument's glass plate (`Painter::pane`).
pub const MODE_PANE: u32 = 9;

/// The pane's cool tint and how much of it lies over the picture: thin over a dark one, more
/// over a pale one, so that its ink keeps 4.5:1 over white (ui.wgsl `MODE_PANE`).
pub const PANE_TINT: [u8; 3] = [12, 24, 50];
pub const PANE_OVER_PALE: f32 = 0.55;
pub const PANE_OVER_DARK: f32 = 0.16;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub local: [f32; 2],
    pub half: [f32; 2],
    pub color: u32,
    pub radius: f32,
    pub q: f32,
    pub mode: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }
    pub fn right(&self) -> f32 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn contains(&self, p: [f32; 2]) -> bool {
        p[0] >= self.x && p[0] < self.x + self.w && p[1] >= self.y && p[1] < self.y + self.h
    }
    pub fn inset(&self, l: f32, t: f32, r: f32, b: f32) -> Rect {
        Rect::new(self.x + l, self.y + t, (self.w - l - r).max(0.0), (self.h - t - b).max(0.0))
    }
    pub fn translate(&self, dx: f32, dy: f32) -> Rect {
        Rect::new(self.x + dx, self.y + dy, self.w, self.h)
    }
}

/// Images the list can reference; 0 is "none" (a 1x1 white texel).
pub type ImageId = u16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cmd {
    pub image: ImageId,
    pub scissor: Option<[u32; 4]>,
    pub start: u32,
    pub count: u32,
}

/// A gradient direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dir {
    /// `0deg`, `to top`
    ToTop,
    /// `90deg`, `to right`
    ToRight,
    /// `180deg`, `to bottom`
    ToBottom,
    /// `270deg`, `to left`
    ToLeft,
}

#[derive(Default)]
pub struct DrawList {
    pub verts: Vec<Vertex>,
    pub idx: Vec<u32>,
    pub cmds: Vec<Cmd>,
    image: ImageId,
    scissor: Option<[u32; 4]>,
    force_new_cmd: bool,
    /// Command count at the backdrop split boundary (for Title self-blur).
    pub backdrop_split: Option<usize>,
    /// The panes' rectangles (x, y, w, h, px): the only parts of the picture to blur for them.
    pub panes: Vec<[f32; 4]>,
}

impl DrawList {
    pub fn clear(&mut self) {
        self.verts.clear();
        self.idx.clear();
        self.cmds.clear();
        self.image = 0;
        self.scissor = None;
        self.force_new_cmd = false;
        self.backdrop_split = None;
        self.panes.clear();
    }

    /// Mark the boundary between background commands (to blur into `mip1`) and
    /// foreground frosted-glass commands.
    pub fn mark_backdrop_split(&mut self) {
        self.backdrop_split = Some(self.cmds.iter().filter(|c| c.count > 0).count());
        self.force_new_cmd = true;
    }

    fn begin(&mut self, image: ImageId) {
        let start = self.idx.len() as u32;
        let same = !self.force_new_cmd
            && matches!(self.cmds.last(), Some(c) if (c.image == image || image == 0 || c.image == 0) && c.scissor == self.scissor);
        if same {
            let c = self.cmds.last_mut().unwrap();
            if image != 0 {
                c.image = image;
            }
            return;
        }
        self.force_new_cmd = false;
        self.cmds.push(Cmd { image, scissor: self.scissor, start, count: 0 });
        self.image = image;
    }

    fn end(&mut self) {
        let n = self.idx.len() as u32;
        if let Some(c) = self.cmds.last_mut() {
            c.count = n - c.start;
        }
    }

    pub fn set_scissor(&mut self, s: Option<[u32; 4]>) {
        self.scissor = s;
    }

    fn quad(&mut self, image: ImageId, v: [Vertex; 4]) {
        self.begin(image);
        let b = self.verts.len() as u32;
        self.verts.extend_from_slice(&v);
        self.idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        self.end();
    }

    fn tris(&mut self, image: ImageId, v: &[Vertex], idx: impl Iterator<Item = u32>) {
        self.begin(image);
        let b = self.verts.len() as u32;
        self.verts.extend_from_slice(v);
        self.idx.extend(idx.map(|i| b + i));
        self.end();
    }
}

/// Reused buffers so a rebuild allocates nothing once warm.
#[derive(Default)]
pub struct Scratch {
    verts: Vec<Vertex>,
    tri: Vec<u32>,
    pts: Vec<(f32, Color)>,
    ring: Vec<[f32; 2]>,
    ear: Option<earcut::Earcut<f32>>,
}

/// Builds a draw list: crisp SDF primitives at an opacity and offset.
pub struct Painter<'a> {
    pub list: &'a mut DrawList,
    pub text: &'a mut TextSystem,
    pub opacity: f32,
    pub dx: f32,
    pub dy: f32,
    scratch: &'a mut Scratch,
}

fn v(pos: [f32; 2], color: u32) -> Vertex {
    Vertex { pos, color, q: 1.0, ..Default::default() }
}

fn v_dither(pos: [f32; 2], color: u32, dither: bool) -> Vertex {
    Vertex { pos, uv: [if dither { 1.0 } else { 0.0 }, 0.0], color, q: 1.0, ..Default::default() }
}

impl<'a> Painter<'a> {
    pub fn new(list: &'a mut DrawList, text: &'a mut TextSystem, scratch: &'a mut Scratch) -> Self {
        Self { list, text, opacity: 1.0, dx: 0.0, dy: 0.0, scratch }
    }

    fn c(&self, c: Color) -> u32 {
        c.premul(self.opacity)
    }

    /// A rounded rectangle antialiased by its SDF.
    pub fn rrect(&mut self, r: Rect, radius: f32, color: Color) {
        if color.a * self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let col = self.c(color);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let e = 1.0;
        let rad = radius.min(half[0]).min(half[1]).max(0.0);
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], local: [px - cx, py - cy], half, color: col, radius: rad, q: 1.0, mode: MODE_FILL, uv: [0.0; 2] };
        self.list.quad(0, [mk(x - e, y - e), mk(x + r.w + e, y - e), mk(x + r.w + e, y + r.h + e), mk(x - e, y + r.h + e)]);
    }

    /// A pixel-snapped hard-edged rectangle.
    pub fn rect(&mut self, r: Rect, color: Color) {
        if color.a * self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let col = self.c(color);
        let x0 = (r.x + self.dx).round();
        let y0 = (r.y + self.dy).round();
        let x1 = (r.x + r.w + self.dx).round().max(x0 + 1.0);
        let y1 = (r.y + r.h + self.dy).round().max(y0 + 1.0);
        self.list.quad(0, [v([x0, y0], col), v([x1, y0], col), v([x1, y1], col), v([x0, y1], col)]);
    }

    /// A 1-px-style border box: four edges of the given widths.
    pub fn border(&mut self, r: Rect, w: [f32; 4], color: Color) {
        let [t, rt, b, l] = w;
        if t > 0.0 {
            self.rect(Rect::new(r.x, r.y, r.w, t), color);
        }
        if b > 0.0 {
            self.rect(Rect::new(r.x, r.bottom() - b, r.w, b), color);
        }
        if l > 0.0 {
            self.rect(Rect::new(r.x, r.y + t, l, r.h - t - b), color);
        }
        if rt > 0.0 {
            self.rect(Rect::new(r.right() - rt, r.y + t, rt, r.h - t - b), color);
        }
    }

    /// Analytic AA SDF rounded-rect outline of width `w` (4 vertices).
    pub fn rrect_stroke(&mut self, r: Rect, radius: f32, w: f32, color: Color) {
        if color.a * self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 || w <= 0.0 {
            return;
        }
        let col = self.c(color);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let rad = radius.min(half[0]).min(half[1]).max(0.0);
        let e = 1.0;
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], local: [px - cx, py - cy], half, color: col, radius: rad, q: w, mode: MODE_RRECT_STROKE, uv: [0.0; 2] };
        self.list.quad(0, [mk(x - e, y - e), mk(x + r.w + e, y - e), mk(x + r.w + e, y + r.h + e), mk(x - e, y + r.h + e)]);
    }

    /// Analytic Gaussian-erf rounded-box drop shadow or ambient glow (4 vertices).
    pub fn shadow(&mut self, r: Rect, radius: f32, offset_y: f32, sigma: f32, color: Color) {
        if color.a * self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 || sigma <= 0.0 {
            return;
        }
        let col = self.c(color);
        let sigma = sigma.max(1.0);
        let pad = (sigma * 3.0).ceil();
        let (x, y) = (r.x + self.dx, r.y + self.dy + offset_y);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let rad = radius.min(half[0]).min(half[1]).max(0.0);
        let mk = |px: f32, py: f32| Vertex {
            pos: [px, py],
            local: [px - cx, py - cy],
            half,
            color: col,
            radius: rad,
            q: sigma,
            mode: MODE_SHADOW,
            uv: [0.0; 2],
        };
        self.list.quad(0, [
            mk(x - pad, y - pad),
            mk(x + r.w + pad, y - pad),
            mk(x + r.w + pad, y + r.h + pad),
            mk(x - pad, y + r.h + pad),
        ]);
    }

    /// Frosted-glass panel sampling the blurred backdrop, with top specular light catch
    /// and subtle outer hairline rim (4 vertices). Respects `self.opacity` smoothly.
    pub fn glass(&mut self, r: Rect, radius: f32, tint: Color, top_specular: f32, rim_alpha: f32) {
        if self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        // Pack straight glass tint premultiplied WITHOUT self.opacity; self.opacity travels in uv.x
        // so fading a glass panel smoothly reveals the sharp backdrop without double-multiplying.
        let col = tint.premul(1.0);
        let panel_alpha = self.opacity.clamp(0.0, 1.0);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let rad = radius.min(half[0]).min(half[1]).max(0.0);
        let e = if rad > 0.0 || rim_alpha > 0.0 || top_specular > 0.0 { 1.0 } else { 0.0 };
        let mk = |px: f32, py: f32| Vertex {
            pos: [px, py],
            uv: [panel_alpha, top_specular],
            local: [px - cx, py - cy],
            half,
            color: col,
            radius: rad,
            q: rim_alpha,
            mode: MODE_GLASS,
        };
        self.list.quad(0, [mk(x - e, y - e), mk(x + r.w + e, y - e), mk(x + r.w + e, y + r.h + e), mk(x - e, y + r.h + e)]);
    }

    /// (`--car-hud`) An instrument's glass plate: the blurred picture, lifted and richer, under
    /// a cool tint, bent at the rim, with a lit edge. A circle where `radius` is half its side.
    pub fn pane(&mut self, r: Rect, radius: f32) {
        if self.opacity <= 0.0 || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let [cr, cg, cb] = PANE_TINT;
        let col = crate::theme::rgba(cr, cg, cb, PANE_OVER_PALE).premul(1.0);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let rad = radius.min(half[0]).min(half[1]).max(0.0);
        let uv = [self.opacity.clamp(0.0, 1.0), (r.h * 0.075).max(5.0)];
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], uv, local: [px - cx, py - cy], half, color: col, radius: rad, q: PANE_OVER_DARK, mode: MODE_PANE };
        self.list.quad(0, [mk(x - 1.0, y - 1.0), mk(x + r.w + 1.0, y - 1.0), mk(x + r.w + 1.0, y + r.h + 1.0), mk(x - 1.0, y + r.h + 1.0)]);
        self.list.panes.push([x, y, r.w, r.h]);
    }

    /// A line of one piece along `pts` with a cross section: each row is an offset from the
    /// middle (px) and the colour there. Joints are mitred, so a glow does not clot at them.
    pub fn ribbon(&mut self, pts: &[[f32; 2]], rows: &[(f32, Color)]) {
        let (n, k) = (pts.len(), rows.len());
        if n < 2 || k < 2 || self.opacity <= 0.0 {
            return;
        }
        let normal = |a: [f32; 2], b: [f32; 2]| {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dy).max(1e-4);
            [-dy / l, dx / l]
        };
        let mut verts = std::mem::take(&mut self.scratch.verts);
        verts.clear();
        for i in 0..n {
            let u = normal(pts[i.saturating_sub(1)], pts[i.max(1)]);
            let w = normal(pts[i.min(n - 2)], pts[(i + 1).min(n - 1)]);
            let m = [u[0] + w[0], u[1] + w[1]];
            let l = m[0].hypot(m[1]);
            let m = if l < 1e-3 { w } else { [m[0] / l, m[1] / l] };
            let reach = 1.0 / (m[0] * w[0] + m[1] * w[1]).max(0.5);
            for &(off, c) in rows {
                let q = [pts[i][0] + m[0] * off * reach + self.dx, pts[i][1] + m[1] * off * reach + self.dy];
                verts.push(v(q, self.c(c)));
            }
        }
        let k32 = k as u32;
        let idx = (0..n as u32 - 1).flat_map(move |i| {
            (0..k32 - 1).flat_map(move |j| {
                let a = i * k32 + j;
                [a, a + 1, a + k32 + 1, a, a + k32 + 1, a + k32]
            })
        });
        self.list.tris(0, &verts, idx);
        self.scratch.verts = verts;
    }

    /// (`--car-hud`) A ring sector from angle `a0` to `a1` (0 is 12 o'clock, clockwise) whose
    /// colour changes along it: `colour(t)`, `t` from 0 at `a0` to 1 at `a1`. `rows` are radii
    /// from the inside out, each with a share of that colour's alpha. Its ends fade over a
    /// pixel; so do its two rims.
    pub fn sector(&mut self, cx: f32, cy: f32, rows: &[(f32, f32)], a0: f32, a1: f32, colour: impl Fn(f32) -> Color) {
        let n = rows.len();
        if n < 2 || a1 - a0 <= 1e-3 || self.opacity <= 0.0 {
            return;
        }
        let (cx, cy) = (cx + self.dx, cy + self.dy);
        let (first, last) = (rows[0], rows[n - 1]);
        let soft = std::iter::once((first.0 - 0.5, 0.0))
            .chain(rows.iter().enumerate().map(|(i, &(r, k))| (r + if i == 0 { 0.5 } else if i == n - 1 { -0.5 } else { 0.0 }, k)))
            .chain(std::iter::once((last.0 + 0.5, 0.0)));
        // the columns: a step about every 2.5 degrees, and a clear one half a pixel past each end
        let steps = ((a1 - a0) / 0.044).ceil().max(1.0) as u32;
        let end = if a1 - a0 < std::f32::consts::TAU - 1e-3 { 0.7 / last.0.max(1.0) } else { 0.0 };
        let column = |i: u32| match i {
            0 => (a0 - end, 0.0, 0.0),
            i if i == steps + 2 => (a1 + end, 1.0, 0.0),
            i => {
                let t = (i - 1) as f32 / steps as f32;
                (a0 + (a1 - a0) * t, t, 1.0)
            }
        };
        let mut verts = std::mem::take(&mut self.scratch.verts);
        verts.clear();
        for i in 0..steps + 3 {
            let (a, t, fade) = column(i);
            let (s, c) = a.sin_cos();
            let col = colour(t);
            for (r, k) in soft.clone() {
                verts.push(v([cx + s * r, cy - c * r], self.c(col.alpha(k * fade))));
            }
        }
        let k = n as u32 + 2;
        let idx = (0..steps + 2).flat_map(move |i| {
            (0..k - 1).flat_map(move |j| {
                let a = i * k + j;
                [a, a + 1, a + k + 1, a, a + k + 1, a + k]
            })
        });
        self.list.tris(0, &verts, idx);
        self.scratch.verts = verts;
    }

    /// (`--car-hud`) Shadowed text leaning forward: each point of it moved right by `lean` of
    /// its height over the baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn text_leaning(&mut self, x: f32, baseline: f32, s: &str, style: TextStyle, color: Color, shadow_alpha: f32, lean: f32) {
        let from = self.list.verts.len();
        self.text_shadowed(x, baseline, s, style, color, shadow_alpha);
        let base = (baseline + self.dy).round();
        for v in &mut self.list.verts[from..] {
            v.pos[0] += (base - v.pos[1]) * lean;
        }
    }

    /// (`--car-hud`) The car's solid map filling `r`, a touch see-through, its camera's middle
    /// `shift` px below the middle of `r`, its colours times `light`. Only the two upper corners
    /// are rounded.
    pub fn radar_solid(&mut self, r: Rect, radius: f32, image: ImageId, shift: f32, light: f32) {
        let col = crate::theme::WHITE.premul(self.opacity);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], local: [px - cx, py - cy], half, color: col, radius, q: light, mode: MODE_RADAR, uv: [2.0, shift] };
        self.list.quad(image, [mk(x, y), mk(x + r.w, y), mk(x + r.w, y + r.h), mk(x, y + r.h)]);
    }

    /// Analytic AA circular arc (4 vertices). `start_rad = 0` is 12 o'clock (-Y),
    /// sweeping clockwise by `sweep_rad` (radians).
    #[allow(clippy::too_many_arguments)]
    pub fn arc(&mut self, cx: f32, cy: f32, r_outer: f32, r_inner: f32, start_rad: f32, sweep_rad: f32, round_caps: bool, color: Color) {
        if color.a * self.opacity <= 0.0 || r_outer <= r_inner || sweep_rad <= 1e-4 {
            return;
        }
        let col = self.c(color);
        let (cx, cy) = (cx + self.dx, cy + self.dy);
        let ex = r_outer + 2.0;
        let half = [r_outer, r_inner.max(0.0)];
        let rad = if round_caps { 1.0 } else { 0.0 };
        let uv = [start_rad, sweep_rad];
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], uv, local: [px - cx, py - cy], half, color: col, radius: rad, q: 1.0, mode: MODE_ARC };
        self.list.quad(0, [mk(cx - ex, cy - ex), mk(cx + ex, cy - ex), mk(cx + ex, cy + ex), mk(cx - ex, cy + ex)]);
    }

    fn linear_impl(&mut self, r: Rect, dir: Dir, stops: &[(f32, Color)], dither: bool) {
        if stops.is_empty() || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let slice = |t0: f32, t1: f32| -> ([f32; 2], [f32; 2], [f32; 2], [f32; 2]) {
            match dir {
                Dir::ToBottom => ([x, y + r.h * t0], [x + r.w, y + r.h * t0], [x + r.w, y + r.h * t1], [x, y + r.h * t1]),
                Dir::ToTop => ([x, y + r.h * (1.0 - t0)], [x + r.w, y + r.h * (1.0 - t0)], [x + r.w, y + r.h * (1.0 - t1)], [x, y + r.h * (1.0 - t1)]),
                Dir::ToRight => ([x + r.w * t0, y], [x + r.w * t0, y + r.h], [x + r.w * t1, y + r.h], [x + r.w * t1, y]),
                Dir::ToLeft => ([x + r.w * (1.0 - t0), y], [x + r.w * (1.0 - t0), y + r.h], [x + r.w * (1.0 - t1), y + r.h], [x + r.w * (1.0 - t1), y]),
            }
        };
        let mut pts = std::mem::take(&mut self.scratch.pts);
        pts.clear();
        if stops[0].0 > 0.0 {
            pts.push((0.0, stops[0].1));
        }
        pts.extend_from_slice(stops);
        if pts.last().unwrap().0 < 1.0 {
            pts.push((1.0, pts.last().unwrap().1));
        }
        for w in pts.windows(2) {
            let (t0, c0) = (w[0].0.clamp(0.0, 1.0), w[0].1);
            let (t1, c1) = (w[1].0.clamp(0.0, 1.0), w[1].1);
            if t1 <= t0 || (c0.a <= 0.0 && c1.a <= 0.0) {
                continue;
            }
            let (a, b, cc, d) = slice(t0, t1);
            let (k0, k1) = (self.c(c0), self.c(c1));
            self.list.quad(0, [v_dither(a, k0, dither), v_dither(b, k0, dither), v_dither(cc, k1, dither), v_dither(d, k1, dither)]);
        }
        self.scratch.pts = pts;
    }

    /// `linear-gradient(dir, stops...)` over a rectangle.
    pub fn linear(&mut self, r: Rect, dir: Dir, stops: &[(f32, Color)]) {
        self.linear_impl(r, dir, stops, false);
    }

    /// Band-free dithered linear gradient (for large dark scrims and full-screen vignettes).
    pub fn linear_dithered(&mut self, r: Rect, dir: Dir, stops: &[(f32, Color)]) {
        self.linear_impl(r, dir, stops, true);
    }

    /// Radial gradient as rings of a fan, with optional anti-banding dither.
    pub fn radial(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, stops: &[(f32, Color)]) {
        const SEG: u32 = 48;
        let (cx, cy) = (cx + self.dx, cy + self.dy);
        let c0 = self.c(stops[0].1);
        let mut verts = std::mem::take(&mut self.scratch.verts);
        verts.clear();
        verts.push(v_dither([cx, cy], c0, true));
        let mut rings = 0u32;
        for (t, c) in stops.iter() {
            if *t <= 0.0 {
                continue;
            }
            let col = self.c(*c);
            for k in 0..SEG {
                let a = std::f32::consts::TAU * k as f32 / SEG as f32;
                verts.push(v_dither([cx + rx * t * a.cos(), cy + ry * t * a.sin()], col, true));
            }
            rings += 1;
        }
        let idx = (0..SEG).flat_map(|k| [0, 1 + k, 1 + (k + 1) % SEG]).chain((1..rings).flat_map(|ring| {
            let (a, b) = (1 + (ring - 1) * SEG, 1 + ring * SEG);
            (0..SEG).flat_map(move |k| {
                let k1 = (k + 1) % SEG;
                [a + k, a + k1, b + k1, a + k, b + k1, b + k]
            })
        }));
        self.list.tris(0, &verts, idx);
        self.scratch.verts = verts;
    }

    /// Smoothly feathered directional vision cone (radial + lateral vertex alpha fade, dithered).
    /// `heading = 0` points up (`-Y`), sweeping `+-spread_rad`.
    pub fn cone_gradient(&mut self, cx: f32, cy: f32, heading: f32, spread_rad: f32, radius: f32, color: Color) {
        if color.a * self.opacity <= 0.0 || radius <= 0.5 || spread_rad <= 1e-3 {
            return;
        }
        const SEG: u32 = 24;
        const STOPS: [(f32, f32); 5] = [(0.14, 0.78), (0.34, 0.48), (0.58, 0.22), (0.80, 0.07), (1.0, 0.0)];
        let (cx, cy) = (cx + self.dx, cy + self.dy);
        let mut verts = std::mem::take(&mut self.scratch.verts);
        verts.clear();
        verts.push(v_dither([cx, cy], self.c(color), true));
        let cols = SEG + 1;
        for &(rt, ra) in &STOPS {
            let r = radius * rt;
            for k in 0..=SEG {
                let u = (k as f32 / SEG as f32) * 2.0 - 1.0;
                let a = heading + u * spread_rad;
                let (sa, ca) = a.sin_cos();
                let lat = (1.0 - u * u).max(0.0).powf(1.35);
                let vc = self.c(color.alpha(ra * lat));
                verts.push(v_dither([cx + sa * r, cy - ca * r], vc, true));
            }
        }
        let rings = STOPS.len() as u32;
        let idx = (0..SEG).flat_map(|k| [0, 1 + k, 2 + k]).chain((1..rings).flat_map(|ring| {
            let (a, b) = (1 + (ring - 1) * cols, 1 + ring * cols);
            (0..SEG).flat_map(move |k| [a + k, a + k + 1, b + k + 1, a + k, b + k + 1, b + k])
        }));
        self.list.tris(0, &verts, idx);
        self.scratch.verts = verts;
    }

    /// A filled ellipse (or a ring of width `ring`).
    pub fn ellipse(&mut self, cx: f32, cy: f32, rx: f32, ry: f32, ring: f32, color: Color) {
        if color.a * self.opacity <= 0.0 {
            return;
        }
        let col = self.c(color);
        let (cx, cy) = (cx + self.dx, cy + self.dy);
        let half = [rx, ry];
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], local: [px - cx, py - cy], half, color: col, radius: ring, q: 1.0, mode: MODE_ELLIPSE, uv: [0.0; 2] };
        let (ex, ey) = (rx + 1.0, ry + 1.0);
        self.list.quad(0, [mk(cx - ex, cy - ey), mk(cx + ex, cy - ey), mk(cx + ex, cy + ey), mk(cx - ex, cy + ey)]);
    }

    /// A filled polygon (any simple ring), triangulated with earcut.
    pub fn polygon(&mut self, pts: &[[f32; 2]], color: Color) {
        if pts.len() < 3 || color.a * self.opacity <= 0.0 {
            return;
        }
        let col = self.c(color);
        let mut tri = std::mem::take(&mut self.scratch.tri);
        let ear = self.scratch.ear.get_or_insert_with(earcut::Earcut::<f32>::new);
        ear.earcut(pts.iter().copied(), &[] as &[u32], &mut tri);
        let mut verts = std::mem::take(&mut self.scratch.verts);
        verts.clear();
        for p in pts {
            verts.push(v([p[0] + self.dx, p[1] + self.dy], col));
        }
        self.list.tris(0, &verts, tri.iter().copied());
        self.scratch.verts = verts;
        self.scratch.tri = tri;
    }

    /// A straight line of width `w` at any angle, square ended, its edges smooth.
    pub fn line(&mut self, a: [f32; 2], b: [f32; 2], w: f32, color: Color) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        if l < 1e-3 || color.a * self.opacity <= 0.0 {
            return;
        }
        let col = self.c(color);
        let (ux, uy) = (dx / l, dy / l);
        let half = [l * 0.5, w * 0.5];
        let (cx, cy) = ((a[0] + b[0]) * 0.5 + self.dx, (a[1] + b[1]) * 0.5 + self.dy);
        let mk = |x: f32, y: f32| {
            let (x, y) = (x * (half[0] + 1.0), y * (half[1] + 1.0));
            Vertex { pos: [cx + ux * x - uy * y, cy + uy * x + ux * y], local: [x, y], half, color: col, radius: 0.0, q: 1.0, mode: MODE_FILL, uv: [0.0; 2] }
        };
        self.list.quad(0, [mk(-1.0, -1.0), mk(1.0, -1.0), mk(1.0, 1.0), mk(-1.0, 1.0)]);
    }

    /// A filled polygon (any simple ring) whose edge fades over one pixel instead of stepping.
    pub fn outline(&mut self, pts: &[[f32; 2]], color: Color) {
        let n = pts.len();
        if n < 3 || color.a * self.opacity <= 0.0 {
            return;
        }
        let area: f32 = (0..n).map(|i| pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]).sum();
        let side = area.signum();
        // each corner moved half a pixel in and out, along both its edges' normals
        let moved = |i: usize, by: f32| {
            let normal = |a: [f32; 2], b: [f32; 2]| {
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = dx.hypot(dy).max(1e-4);
                [dy / l * side, -dx / l * side]
            };
            let (u, w) = (normal(pts[(i + n - 1) % n], pts[i]), normal(pts[i], pts[(i + 1) % n]));
            let k = by / (1.0 + u[0] * w[0] + u[1] * w[1]).max(0.25);
            [pts[i][0] + (u[0] + w[0]) * k + self.dx, pts[i][1] + (u[1] + w[1]) * k + self.dy]
        };
        let inner: Vec<[f32; 2]> = (0..n).map(|i| moved(i, -0.5)).collect();
        let mut tri = std::mem::take(&mut self.scratch.tri);
        let ear = self.scratch.ear.get_or_insert_with(earcut::Earcut::<f32>::new);
        ear.earcut(inner.iter().copied(), &[] as &[u32], &mut tri);
        let col = self.c(color);
        let mut verts: Vec<Vertex> = inner.iter().map(|q| v(*q, col)).collect();
        verts.extend((0..n).map(|i| v(moved(i, 0.5), 0)));
        let m = n as u32;
        let rim = (0..m).flat_map(|i| {
            let j = (i + 1) % m;
            [i, j, m + j, i, m + j, m + i]
        });
        self.list.tris(0, &verts, tri.iter().copied().chain(rim));
        self.scratch.tri = tri;
    }

    /// Scratch point buffer for building a polygon without allocating.
    pub fn take_points(&mut self) -> Vec<[f32; 2]> {
        let mut p = std::mem::take(&mut self.scratch.ring);
        p.clear();
        p
    }
    pub fn give_points(&mut self, p: Vec<[f32; 2]>) {
        self.scratch.ring = p;
    }

    /// A stroked polyline of width `w`.
    pub fn polyline(&mut self, pts: &[[f32; 2]], w: f32, closed: bool, color: Color) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let (a, b) = (pts[i], pts[(i + 1) % n]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l = (dx * dx + dy * dy).sqrt().max(1e-4);
            let (nx, ny) = (-dy / l * w * 0.5, dx / l * w * 0.5);
            let (ex, ey) = (dx / l * w * 0.5, dy / l * w * 0.5);
            let q = [[a[0] + nx - ex, a[1] + ny - ey], [b[0] + nx + ex, b[1] + ny + ey], [b[0] - nx + ex, b[1] - ny + ey], [a[0] - nx - ex, a[1] - ny - ey]];
            self.polygon(&q, color);
        }
    }

    /// An image (`ImageId`) over a rectangle with texture coordinates `uv` (0..1), rounded corners and opacity.
    pub fn image(&mut self, r: Rect, image: ImageId, uv: [f32; 4], radius: f32, alpha: f32) {
        let col = Color { r: 255, g: 255, b: 255, a: alpha }.premul(self.opacity);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let mk = |px: f32, py: f32, u: f32, vv: f32| Vertex {
            pos: [px, py],
            local: [px - cx, py - cy],
            half: if radius > 0.0 { half } else { [0.0; 2] },
            color: col,
            radius,
            q: 1.0,
            mode: MODE_IMAGE,
            uv: [u, vv],
        };
        self.list.quad(image, [mk(x, y, uv[0], uv[1]), mk(x + r.w, y, uv[2], uv[1]), mk(x + r.w, y + r.h, uv[2], uv[3]), mk(x, y + r.h, uv[0], uv[3])]);
    }

    /// An image on a projected quad: four screen corners, their texture coordinates and 1/w.
    pub fn image_projective(&mut self, corners: [[f32; 2]; 4], uvs: [[f32; 2]; 4], inv_w: [f32; 4], image: ImageId, alpha: f32) {
        let col = Color { r: 255, g: 255, b: 255, a: alpha }.premul(self.opacity);
        let mut q = [Vertex::default(); 4];
        for i in 0..4 {
            q[i] = Vertex {
                pos: [corners[i][0] + self.dx, corners[i][1] + self.dy],
                uv: [uvs[i][0] * inv_w[i], uvs[i][1] * inv_w[i]],
                q: inv_w[i],
                color: col,
                mode: MODE_IMAGE,
                ..Default::default()
            };
        }
        self.list.quad(image, q);
    }

    /// The radar plate: every pixel back-projected to the ground with a subtle inner edge vignette;
    /// `gain` brightens the map's colours.
    pub fn radar(&mut self, r: Rect, radius: f32, image: ImageId, gain: f32) {
        let col = crate::theme::WHITE.premul(self.opacity);
        let (x, y) = (r.x + self.dx, r.y + self.dy);
        let half = [r.w * 0.5, r.h * 0.5];
        let (cx, cy) = (x + half[0], y + half[1]);
        let mk = |px: f32, py: f32| Vertex { pos: [px, py], local: [px - cx, py - cy], half, color: col, radius, q: gain, mode: MODE_RADAR, uv: [1.0, 0.0] };
        self.list.quad(image, [mk(x, y), mk(x + r.w, y), mk(x + r.w, y + r.h), mk(x, y + r.h)]);
    }

    /// Text with its pen at `(x, baseline)`; returns the advance width.
    pub fn text(&mut self, x: f32, baseline: f32, s: &str, style: TextStyle, color: Color) -> f32 {
        if s.is_empty() {
            return 0.0;
        }
        let col = self.c(color);
        let ox = (x + self.dx).round();
        let oy = (baseline + self.dy).round();
        let _ = ATLAS_SIZE;
        let run = self.text.run(s, style);
        let width = run.width;
        if color.a * self.opacity <= 0.0 {
            return width;
        }
        self.list.begin(0);
        for gl in &run.glyphs {
            let (x0, y0) = (ox + gl.x, oy + gl.y);
            let (x1, y1) = (x0 + gl.w, y0 + gl.h);
            let b = self.list.verts.len() as u32;
            let [u0, v0, u1, v1] = gl.uv;
            let mk = |px: f32, py: f32, u: f32, vv: f32| Vertex { pos: [px, py], uv: [u, vv], color: col, q: 1.0, mode: MODE_GLYPH, ..Default::default() };
            self.list.verts.extend_from_slice(&[mk(x0, y0, u0, v0), mk(x1, y0, u1, v0), mk(x1, y1, u1, v1), mk(x0, y1, u0, v1)]);
            self.list.idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        self.list.end();
        width
    }

    /// Text with a crisp drop shadow for legibility over bright skies and streets.
    pub fn text_shadowed(&mut self, x: f32, baseline: f32, s: &str, style: TextStyle, color: Color, shadow_alpha: f32) -> f32 {
        if s.is_empty() {
            return 0.0;
        }
        if shadow_alpha > 0.005 {
            self.text(x, baseline + 1.25, s, style, rgba(2, 5, 10, (shadow_alpha * 0.85).clamp(0.0, 1.0)));
        }
        self.text(x, baseline, s, style, color)
    }

    pub fn text_width(&mut self, s: &str, style: TextStyle) -> f32 {
        self.text.width(s, style)
    }

    pub fn set_scissor(&mut self, r: Option<Rect>, screen: [f32; 2]) {
        self.list.set_scissor(r.map(|r| {
            let x0 = (r.x + self.dx).max(0.0).floor();
            let y0 = (r.y + self.dy).max(0.0).floor();
            let x1 = (r.right() + self.dx).min(screen[0]).ceil();
            let y1 = (r.bottom() + self.dy).min(screen[1]).ceil();
            [x0 as u32, y0 as u32, (x1 - x0).max(0.0) as u32, (y1 - y0).max(0.0) as u32]
        }));
    }
}

/// Per-frame uniforms (see `Globals` in ui.wgsl).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct Globals {
    pub screen: [f32; 4],
    pub radar0: [f32; 4],
    pub radar1: [f32; 4],
    pub radar2: [f32; 4],
    pub radar3: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct BlurUniform {
    step: [f32; 4],
}

struct Image {
    bind: wgpu::BindGroup,
}

const BLUR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// How far round a pane each step of its blur reaches, px of the frame: what is shown (with
/// the rim's bend), the half step, the first step and the copy, each wider than the next
/// reads from it.
const OUT_PAD: f32 = 20.0;
const HALF_PAD: f32 = 64.0;
const DOWN_PAD: f32 = 80.0;
const COPY_PAD: f32 = 96.0;

/// `pane` grown by `pad` and cut to the frame `size`, whole pixels.
fn pane_region([x, y, w, h]: [f32; 4], pad: f32, size: [u32; 2]) -> [u32; 4] {
    let x0 = ((x - pad).floor().max(0.0) as u32).min(size[0]);
    let y0 = ((y - pad).floor().max(0.0) as u32).min(size[1]);
    let x1 = ((x + w + pad).ceil().max(0.0) as u32).min(size[0]);
    let y1 = ((y + h + pad).ceil().max(0.0) as u32).min(size[1]);
    [x0, y0, x1 - x0, y1 - y0]
}

/// Self-contained 1/4-res Dual-Kawase backdrop blur + 1/2-res sharp scene preview.
struct BackdropBlur {
    layout: wgpu::BindGroupLayout,
    down_pipe: wgpu::RenderPipeline,
    up_pipe: wgpu::RenderPipeline,
    copy_pipe: wgpu::RenderPipeline,
    ubuf_down1: wgpu::Buffer,
    ubuf_down2: wgpu::Buffer,
    ubuf_up: wgpu::Buffer,
    size: (u32, u32),
    linear_scene: bool,
    mip1_size: (u32, u32),
    mip2_size: (u32, u32),
    mip1: Option<(wgpu::Texture, wgpu::TextureView)>,
    mip2: Option<(wgpu::Texture, wgpu::TextureView)>,
    preview_size: (u32, u32),
    preview_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    bg_down2: Option<wgpu::BindGroup>,
    bg_up: Option<wgpu::BindGroup>,
    ui_bg: Option<wgpu::BindGroup>,
    copy_key: Option<(u32, u32, wgpu::TextureFormat)>,
    copy_tex: Option<(wgpu::Texture, wgpu::TextureView)>,
    bg_down1_copy: Option<wgpu::BindGroup>,
}

impl BackdropBlur {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eo-ui blur"),
            source: wgpu::ShaderSource::Wgsl(include_str!("blur.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eo-ui blur"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eo-ui blur"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let mk_pipe = |fs: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("eo-ui blur"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_tri"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: BLUR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mk_ubuf = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<BlurUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            layout,
            down_pipe: mk_pipe("fs_down"),
            up_pipe: mk_pipe("fs_up"),
            copy_pipe: mk_pipe("fs_copy"),
            ubuf_down1: mk_ubuf("eo-ui blur down1"),
            ubuf_down2: mk_ubuf("eo-ui blur down2"),
            ubuf_up: mk_ubuf("eo-ui blur up"),
            size: (0, 0),
            linear_scene: false,
            mip1_size: (0, 0),
            mip2_size: (0, 0),
            mip1: None,
            mip2: None,
            preview_size: (0, 0),
            preview_tex: None,
            bg_down2: None,
            bg_up: None,
            ui_bg: None,
            copy_key: None,
            copy_tex: None,
            bg_down1_copy: None,
        }
    }

    fn ensure_mips(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, ui_backdrop_layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, w: u32, h: u32, linear_scene: bool) {
        let w = w.max(4);
        let h = h.max(4);
        if self.size == (w, h) && self.linear_scene == linear_scene && self.mip1.is_some() {
            return;
        }
        let m1 = ((w / 4).max(1), (h / 4).max(1));
        let m2 = ((w / 8).max(1), (h / 8).max(1));
        let mk_tex = |label, tw, th| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: tw, height: th, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLUR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            (tex, view)
        };
        let (t1, v1) = mk_tex("eo-ui blur mip1", m1.0, m1.1);
        let (t2, v2) = mk_tex("eo-ui blur mip2", m2.0, m2.1);

        let u1 = BlurUniform { step: [1.5 / w as f32, 1.5 / h as f32, f32::from(linear_scene), 0.0] };
        let u2 = BlurUniform { step: [1.5 / m1.0 as f32, 1.5 / m1.1 as f32, 0.0, 0.0] };
        let uu = BlurUniform { step: [1.25 / m2.0 as f32, 1.25 / m2.1 as f32, 0.0, 0.0] };
        queue.write_buffer(&self.ubuf_down1, 0, bytemuck::bytes_of(&u1));
        queue.write_buffer(&self.ubuf_down2, 0, bytemuck::bytes_of(&u2));
        queue.write_buffer(&self.ubuf_up, 0, bytemuck::bytes_of(&uu));

        let mk_bg = |ubuf: &wgpu::Buffer, view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eo-ui blur bg"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        };
        self.bg_down2 = Some(mk_bg(&self.ubuf_down2, &v1));
        self.bg_up = Some(mk_bg(&self.ubuf_up, &v2));
        self.ui_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eo-ui backdrop"),
            layout: ui_backdrop_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&v1) }],
        }));
        self.mip1 = Some((t1, v1));
        self.mip2 = Some((t2, v2));
        self.size = (w, h);
        self.linear_scene = linear_scene;
        self.mip1_size = m1;
        self.mip2_size = m2;
    }

    fn ensure_preview(&mut self, device: &wgpu::Device, w: u32, h: u32) -> bool {
        let pw = (w / 2).clamp(320, 960).min(w.max(4));
        let ph = (h / 2).clamp(180, 540).min(h.max(4));
        if self.preview_size == (pw, ph) && self.preview_tex.is_some() {
            return false;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eo-ui scene preview"),
            size: wgpu::Extent3d { width: pw, height: ph, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: BLUR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        self.preview_tex = Some((tex, view));
        self.preview_size = (pw, ph);
        true
    }

    fn ensure_copy_src(&mut self, device: &wgpu::Device, sampler: &wgpu::Sampler, w: u32, h: u32, format: wgpu::TextureFormat) {
        let key = (w, h, format);
        if self.copy_key == Some(key) && self.copy_tex.is_some() {
            return;
        }
        let plain = format.remove_srgb_suffix();
        let view_formats = if plain != format { vec![plain] } else { vec![] };
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eo-ui blur copy src"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &view_formats,
        });
        let view = if plain != format {
            tex.create_view(&wgpu::TextureViewDescriptor { format: Some(plain), ..Default::default() })
        } else {
            tex.create_view(&Default::default())
        };
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eo-ui blur copy bg"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ubuf_down1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        self.copy_tex = Some((tex, view));
        self.bg_down1_copy = Some(bg);
        self.copy_key = Some(key);
    }

    fn run_pass(enc: &mut wgpu::CommandEncoder, label: &str, target: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// `run_pass` over `cuts` alone (the rest of the target is left black and unused).
    fn run_cut(
        enc: &mut wgpu::CommandEncoder, label: &str, target: &wgpu::TextureView,
        pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup, cuts: &[[u32; 4]],
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        for &[x, y, w, h] in cuts {
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..3, 0..1);
        }
    }

    fn run_down2_up(&self, enc: &mut wgpu::CommandEncoder) {
        let (_, v1) = self.mip1.as_ref().unwrap();
        let (_, v2) = self.mip2.as_ref().unwrap();
        Self::run_pass(enc, "eo-ui blur down2", v2, &self.down_pipe, self.bg_down2.as_ref().unwrap());
        Self::run_pass(enc, "eo-ui blur up", v1, &self.up_pipe, self.bg_up.as_ref().unwrap());
    }
}

/// GPU side of the 2D layer.
pub struct UiGpu {
    layout: wgpu::BindGroupLayout,
    backdrop_layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    shader: wgpu::ShaderModule,
    pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    ubuf: wgpu::Buffer,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    vcap: u64,
    icap: u64,
    atlas: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    images: Vec<Image>,
    _white: wgpu::Texture,
    _fallback_backdrop: wgpu::Texture,
    default_backdrop_bg: wgpu::BindGroup,
    blur: BackdropBlur,
    pub preview_image: ImageId,
    pub has_preview: bool,
    /// The uploaded list's panes (`DrawList::panes`).
    pub panes: Vec<[f32; 4]>,
    pub cmds: Vec<Cmd>,
    pub backdrop_split: Option<usize>,
    pub globals: Globals,
    last_globals: Option<Globals>,
    pub bytes_uploaded: u64,
}

impl UiGpu {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("eo-ui"),
            source: wgpu::ShaderSource::Wgsl(include_str!("ui.wgsl").into()),
        });
        let tex_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eo-ui"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                tex_entry(1),
                tex_entry(2),
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let backdrop_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("eo-ui backdrop"),
            entries: &[tex_entry(0)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("eo-ui"),
            bind_group_layouts: &[Some(&layout), Some(&backdrop_layout)],
            immediate_size: 0,
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("eo-ui globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mk_buf = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let vcap = 64 * 1024 * std::mem::size_of::<Vertex>() as u64;
        let icap = 96 * 1024 * 4;
        let vbuf = mk_buf("eo-ui vertices", vcap, wgpu::BufferUsages::VERTEX);
        let ibuf = mk_buf("eo-ui indices", icap, wgpu::BufferUsages::INDEX);
        let atlas = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("eo-ui glyph atlas"),
            size: wgpu::Extent3d { width: ATLAS_SIZE, height: ATLAS_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let atlas_view = atlas.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("eo-ui"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let mk_1x1 = |label, pixel: [u8; 4]| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                tex.as_image_copy(),
                &pixel,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
            tex
        };
        let white = mk_1x1("eo-ui white", [255, 255, 255, 255]);
        let white_view = white.create_view(&Default::default());
        let fallback_backdrop = mk_1x1("eo-ui fallback backdrop", [6, 9, 15, 255]);
        let fallback_backdrop_view = fallback_backdrop.create_view(&Default::default());
        let default_backdrop_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eo-ui fallback backdrop bg"),
            layout: &backdrop_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&fallback_backdrop_view) }],
        });
        let blur = BackdropBlur::new(device);
        let mut s = Self {
            layout,
            backdrop_layout,
            pipeline_layout,
            shader,
            pipelines: HashMap::new(),
            ubuf,
            vbuf,
            ibuf,
            vcap,
            icap,
            atlas,
            atlas_view,
            sampler,
            images: vec![],
            _white: white,
            _fallback_backdrop: fallback_backdrop,
            default_backdrop_bg,
            blur,
            preview_image: 0,
            has_preview: false,
            panes: Vec::new(),
            cmds: vec![],
            backdrop_split: None,
            globals: Globals::default(),
            last_globals: None,
            bytes_uploaded: 0,
        };
        s.add_image(device, &white_view);
        s.preview_image = s.add_image(device, &white_view);
        s
    }

    /// Register a texture the draw list can reference; returns its id.
    pub fn add_image(&mut self, device: &wgpu::Device, view: &wgpu::TextureView) -> ImageId {
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eo-ui image"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.atlas_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.images.push(Image { bind });
        (self.images.len() - 1) as ImageId
    }

    /// Replace a registered image's texture (same id).
    pub fn set_image(&mut self, device: &wgpu::Device, id: ImageId, view: &wgpu::TextureView) {
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("eo-ui image"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.atlas_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        });
        self.images[id as usize] = Image { bind };
    }

    /// Blur an external framebuffer texture into the 1/4-res backdrop mip for `MODE_GLASS`.
    /// Returns `true` when the blurred backdrop is ready, `false` if unsupported.
    pub fn blur_from_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        src_view: Option<&wgpu::TextureView>,
    ) -> bool {
        let (w, h) = (src.width(), src.height());
        if w < 4 || h < 4 {
            return false;
        }
        let usage = src.usage();
        if let Some(view) = src_view.filter(|_| usage.contains(wgpu::TextureUsages::TEXTURE_BINDING)) {
            self.blur.ensure_mips(device, queue, &self.backdrop_layout, &self.sampler, w, h, src.format() == wgpu::TextureFormat::Rgba16Float);
            let resized = self.blur.ensure_preview(device, w, h);
            if resized {
                let pv_view = &self.blur.preview_tex.as_ref().unwrap().1;
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("eo-ui preview image"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.atlas_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(pv_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                self.images[self.preview_image as usize] = Image { bind };
            }
            let bg_down1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("eo-ui blur down1 direct"),
                layout: &self.blur.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.blur.ubuf_down1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            let (_, pv) = self.blur.preview_tex.as_ref().unwrap();
            BackdropBlur::run_pass(enc, "eo-ui scene preview", pv, &self.blur.copy_pipe, &bg_down1);
            let (_, v1) = self.blur.mip1.as_ref().unwrap();
            BackdropBlur::run_pass(enc, "eo-ui blur down1", v1, &self.blur.down_pipe, &bg_down1);
            self.blur.run_down2_up(enc);
            self.has_preview = true;
            true
        } else if usage.contains(wgpu::TextureUsages::COPY_SRC) {
            self.blur.ensure_mips(device, queue, &self.backdrop_layout, &self.sampler, w, h, src.format() == wgpu::TextureFormat::Rgba16Float);
            let resized = self.blur.ensure_preview(device, w, h);
            if resized {
                let pv_view = &self.blur.preview_tex.as_ref().unwrap().1;
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("eo-ui preview image"),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.ubuf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.atlas_view) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(pv_view) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    ],
                });
                self.images[self.preview_image as usize] = Image { bind };
            }
            self.blur.ensure_copy_src(device, &self.sampler, w, h, src.format());
            let (copy_tex, _) = self.blur.copy_tex.as_ref().unwrap();
            enc.copy_texture_to_texture(
                src.as_image_copy(),
                copy_tex.as_image_copy(),
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            let (_, pv) = self.blur.preview_tex.as_ref().unwrap();
            BackdropBlur::run_pass(enc, "eo-ui scene preview", pv, &self.blur.copy_pipe, self.blur.bg_down1_copy.as_ref().unwrap());
            let (_, v1) = self.blur.mip1.as_ref().unwrap();
            BackdropBlur::run_pass(enc, "eo-ui blur down1", v1, &self.blur.down_pipe, self.blur.bg_down1_copy.as_ref().unwrap());
            self.blur.run_down2_up(enc);
            self.has_preview = true;
            true
        } else {
            false
        }
    }

    /// Blur only what lies under `panes` (x, y, w, h, px) into the backdrop: the same quarter
    /// size, scissored, twice down and up for a frosted look. The frame's other parts are not
    /// read. `false` where the frame cannot be read.
    pub fn blur_panes(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture, panes: &[[f32; 4]], timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) -> bool {
        let (w, h) = (src.width(), src.height());
        if w < 16 || h < 16 || panes.is_empty() || !src.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return false;
        }
        self.blur.ensure_mips(device, queue, &self.backdrop_layout, &self.sampler, w, h, src.format() == wgpu::TextureFormat::Rgba16Float);
        self.blur.ensure_copy_src(device, &self.sampler, w, h, src.format());
        for &pane in panes {
            let [x, y, rw, rh] = pane_region(pane, COPY_PAD, [w, h]);
            if rw == 0 || rh == 0 {
                continue;
            }
            let (copy_tex, _) = self.blur.copy_tex.as_ref().unwrap();
            let origin = wgpu::Origin3d { x, y, z: 0 };
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo { origin, ..src.as_image_copy() },
                wgpu::TexelCopyTextureInfo { origin, ..copy_tex.as_image_copy() },
                wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            );
        }
        let cut = |pad: f32, div: u32, size: (u32, u32)| -> Vec<[u32; 4]> {
            panes
                .iter()
                .map(|&p| {
                    let [x, y, rw, rh] = pane_region(p, pad, [w, h]);
                    let (x0, y0) = ((x / div).min(size.0), (y / div).min(size.1));
                    let (x1, y1) = ((x + rw).div_ceil(div).min(size.0), (y + rh).div_ceil(div).min(size.1));
                    [x0, y0, x1 - x0, y1 - y0]
                })
                .filter(|r| r[2] > 0 && r[3] > 0)
                .collect()
        };
        let first = cut(DOWN_PAD, 4, self.blur.mip1_size);
        let half = cut(HALF_PAD, 8, self.blur.mip2_size);
        let last = cut(OUT_PAD, 4, self.blur.mip1_size);
        let (_, v1) = self.blur.mip1.as_ref().unwrap();
        let (_, v2) = self.blur.mip2.as_ref().unwrap();
        let b = &self.blur;
        // One interval covers all five passes, including both trips through mip2.
        let begin = timestamps.map(|(query_set, i)| wgpu::RenderPassTimestampWrites {
            query_set, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: None,
        });
        let end = timestamps.map(|(query_set, i)| wgpu::RenderPassTimestampWrites {
            query_set, beginning_of_pass_write_index: None, end_of_pass_write_index: Some(i + 1),
        });
        BackdropBlur::run_cut(enc, "eo-ui pane down1", v1, &b.down_pipe, b.bg_down1_copy.as_ref().unwrap(), &first, begin);
        for stop in [None, end] {
            BackdropBlur::run_cut(enc, "eo-ui pane down2", v2, &b.down_pipe, b.bg_down2.as_ref().unwrap(), &half, None);
            BackdropBlur::run_cut(enc, "eo-ui pane up", v1, &b.up_pipe, b.bg_up.as_ref().unwrap(), &last, stop);
        }
        true
    }

    /// Render commands `0..split` (the Title screen's full-bleed background) directly
    /// into the 1/4-res `mip1` target and run Dual-Kawase down2 + up for self-contained
    /// Title frosted glass.
    pub fn blur_self_background(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        w: u32,
        h: u32,
        cmd_count: usize,
    ) -> bool {
        if cmd_count == 0 || cmd_count > self.cmds.len() || w < 4 || h < 4 {
            return false;
        }
        self.blur.ensure_mips(device, queue, &self.backdrop_layout, &self.sampler, w, h, false);
        self.pipeline(device, BLUR_FORMAT);
        let pipeline = &self.pipelines[&BLUR_FORMAT];
        let (_, v1) = self.blur.mip1.as_ref().unwrap();
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("eo-ui title bg mip1"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: v1,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.024, g: 0.035, b: 0.059, a: 1.0 }), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &self.default_backdrop_bg, &[]);
            pass.set_vertex_buffer(0, self.vbuf.slice(..));
            pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            let mut bound: Option<ImageId> = None;
            for c in &self.cmds[..cmd_count] {
                if bound != Some(c.image) {
                    pass.set_bind_group(0, &self.images[c.image as usize].bind, &[]);
                    bound = Some(c.image);
                }
                pass.draw_indexed(c.start..c.start + c.count, 0, 0..1);
            }
        }
        self.blur.run_down2_up(enc);
        true
    }

    fn pipeline(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.pipelines.entry(format).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("eo-ui"),
                layout: Some(&self.pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &self.shader,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x2, 1 => Float32x2, 2 => Float32x2, 3 => Float32x2,
                            4 => Unorm8x4, 5 => Float32, 6 => Float32, 7 => Uint32
                        ],
                    })],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.shader,
                    entry_point: Some(if format.is_srgb() || format == wgpu::TextureFormat::Rgba16Float { "fs_linear" } else { "fs" }),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }

    /// Create the pipeline for a target format ahead of the first frame.
    pub fn warm(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        let _ = self.pipeline(device, format);
        let _ = self.pipeline(device, BLUR_FORMAT);
    }

    /// Upload a draw list (only call when it changed) and new atlas rows.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, list: &DrawList, text: &mut TextSystem) {
        let vbytes = (list.verts.len() * std::mem::size_of::<Vertex>()) as u64;
        let ibytes = (list.idx.len() * 4) as u64;
        if vbytes > self.vcap {
            self.vcap = vbytes.next_power_of_two();
            self.vbuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("eo-ui vertices"), size: self.vcap, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if ibytes > self.icap {
            self.icap = ibytes.next_power_of_two();
            self.ibuf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("eo-ui indices"), size: self.icap, usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        if vbytes > 0 {
            queue.write_buffer(&self.vbuf, 0, bytemuck::cast_slice(&list.verts));
        }
        if ibytes > 0 {
            queue.write_buffer(&self.ibuf, 0, bytemuck::cast_slice(&list.idx));
        }
        self.bytes_uploaded += vbytes + ibytes;
        self.cmds.clear();
        self.cmds.extend(list.cmds.iter().filter(|c| c.count > 0).copied());
        self.backdrop_split = list.backdrop_split;
        self.panes.clone_from(&list.panes);
        self.upload_atlas(queue, text);
    }

    pub fn upload_atlas(&mut self, queue: &wgpu::Queue, text: &mut TextSystem) {
        if let Some((y0, y1)) = text.atlas.dirty.take() {
            let rows = y1 - y0;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &self.atlas, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: y0, z: 0 }, aspect: wgpu::TextureAspect::All },
                &text.atlas.pixels[(y0 * ATLAS_SIZE) as usize..(y1 * ATLAS_SIZE) as usize],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(ATLAS_SIZE), rows_per_image: Some(rows) },
                wgpu::Extent3d { width: ATLAS_SIZE, height: rows, depth_or_array_layers: 1 },
            );
            self.bytes_uploaded += (rows * ATLAS_SIZE) as u64;
        }
    }

    /// Write the uniforms if they changed.
    pub fn write_globals(&mut self, queue: &wgpu::Queue) {
        if self.last_globals != Some(self.globals) {
            queue.write_buffer(&self.ubuf, 0, bytemuck::bytes_of(&self.globals));
            self.last_globals = Some(self.globals);
        }
    }

    /// Draw the uploaded list over `view` (loaded, not cleared).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        format: wgpu::TextureFormat,
        clear: Option<wgpu::Color>,
        timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.pipeline(device, format);
        let pipeline = &self.pipelines[&format];
        let backdrop_bg = if self.globals.screen[3] > 0.5 {
            self.blur.ui_bg.as_ref().unwrap_or(&self.default_backdrop_bg)
        } else {
            &self.default_backdrop_bg
        };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("eo-ui"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: clear.map(wgpu::LoadOp::Clear).unwrap_or(wgpu::LoadOp::Load), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timestamps.map(|(q, i)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: Some(i + 1) }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if self.cmds.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, backdrop_bg, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.set_index_buffer(self.ibuf.slice(..), wgpu::IndexFormat::Uint32);
        let size = [self.globals.screen[0] as u32, self.globals.screen[1] as u32];
        let mut bound: Option<ImageId> = None;
        let mut sc: Option<Option<[u32; 4]>> = None;
        for c in &self.cmds {
            if bound != Some(c.image) {
                pass.set_bind_group(0, &self.images[c.image as usize].bind, &[]);
                bound = Some(c.image);
            }
            if sc != Some(c.scissor) {
                let [x, y, w, h] = c.scissor.unwrap_or([0, 0, size[0], size[1]]);
                let (x, y) = (x.min(size[0]), y.min(size[1]));
                let (w, h) = (w.min(size[0] - x), h.min(size[1] - y));
                if w == 0 || h == 0 {
                    sc = Some(c.scissor);
                    continue;
                }
                pass.set_scissor_rect(x, y, w, h);
                sc = Some(c.scissor);
            }
            if let Some([_, _, w, h]) = c.scissor {
                if w == 0 || h == 0 {
                    continue;
                }
            }
            pass.draw_indexed(c.start..c.start + c.count, 0, 0..1);
        }
    }
}

#[cfg(test)]
mod pane_tests {
    use super::*;

    #[test]
    fn a_panes_blur_reaches_round_it_and_stays_on_the_frame() {
        assert_eq!(pane_region([40.0, 820.0, 259.0, 259.0], 20.0, [1920, 1080]), [20, 800, 299, 280]);
        assert_eq!(pane_region([1900.0, -40.0, 100.0, 20.0], 0.0, [1920, 1080]), [1900, 0, 20, 0]);
        // each step reaches further than the one that reads from it
        assert!(OUT_PAD < HALF_PAD && HALF_PAD < DOWN_PAD && DOWN_PAD < COPY_PAD);
    }

    #[test]
    fn the_interface_shaders_are_valid() {
        for (name, source) in [("ui", include_str!("ui.wgsl")), ("map", include_str!("map.wgsl")), ("blur", include_str!("blur.wgsl"))] {
            let module = wgpu::naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            wgpu::naga::valid::Validator::new(Default::default(), Default::default()).validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        }
    }
}
