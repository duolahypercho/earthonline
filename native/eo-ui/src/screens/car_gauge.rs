//! (`--car-hud`) The driver's two instruments, our own design, of one height and sharing the
//! bottom line: bottom left a wide, solid, matte map that turns with the car, the street and the
//! next turn on a dark strip under it; bottom right a round dial on glass (ui.wgsl `MODE_PANE`),
//! the revs as a ring with a needle round the speed, the gear and the lamps in the ring's
//! opening. Every edge is drawn by the interface's own smooth shapes, so nothing steps.

use super::*;
use crate::{DriveHud, lamp};
use crate::route::{Turn, say};

/// The rev ring opens downward: from 8 o'clock over the top to 4 o'clock.
const START: f32 = -TAU / 3.0;
const SWEEP: f32 = TAU * 2.0 / 3.0;
const IVORY: Color = theme::hex(0xfbfaf6);
const PALE: Color = theme::hex(0xdce5f0);
/// The figures in the red zone: pale enough to be read on glass over white.
const RED_INK: Color = theme::hex(0xffd8d0);
const GREEN: Color = theme::hex(0x5cf08c);
const BLUE: Color = theme::hex(0x8fb4ff);
/// The marked way: a clear sea green-blue, the brightest thing on the map.
const WAY: Color = theme::hex(0x35f2d0);
const WAY_DARK: Color = theme::hex(0x04201c);
pub(super) const AMBER: Color = theme::hex(0xffa31a);
/// The map's solid surfaces (its strip, the car HUD's plain labels): nearly opaque, so they
/// read the same over a sunlit dash, a white wall and at night.
const PLAIN: (u8, u8, u8, f32) = (18, 21, 27, 0.95);
/// The dial's face: how much darker than the pane's glass.
const STRIP: (u8, u8, u8, f32) = (5, 9, 16, 0.40);
const FACE: f32 = 0.34;

/// An instrument's height: the map panel's and the dial's diameter.
pub(super) fn size(vp: Viewport) -> f32 {
    (vp.h * 0.22).min(vp.w * 0.2).max(150.0).round()
}

/// The map panel's width over its height. From the seat at 16:9 a wider one would lie over the
/// driver's left hand.
const WIDE: f32 = 1.42;

/// The map panel's width for the height `s`.
fn width(s: f32) -> f32 {
    (s * WIDE).round()
}

/// The strip under the map.
fn strip_h(s: f32) -> f32 {
    (s * 0.180).round()
}

/// The map inside the panel of height `s` whose left top is `x`, `y`: to its edges.
fn map_rect(x: f32, y: f32, s: f32) -> Rect {
    Rect::new(x, y, width(s), s - strip_h(s))
}

/// How far below the map's middle its camera's middle stands, of the map's height: the car
/// low in the frame, more road ahead.
const LOW: f32 = 0.06;

/// How much of the night's dimming the map takes at this hour, so that it does not glare.
fn lit_by(hour: f32) -> f32 {
    let h = hour.rem_euclid(24.0);
    let night = ((6.75 - h) / 1.25).max((h - 18.75) / 1.25).clamp(0.0, 1.0);
    1.0 - 0.26 * night
}

fn dimmed(c: Color, k: f32) -> Color {
    let f = |v: u8| (f32::from(v) * k).round() as u8;
    Color { r: f(c.r), g: f(c.g), b: f(c.b), a: c.a }
}

/// A plain solid plate with a thin dark edge: the map's look, for the labels that go with it.
pub(super) fn plate(p: &mut Painter, r: Rect, radius: f32) {
    p.rrect(r, radius, rgba(PLAIN.0, PLAIN.1, PLAIN.2, PLAIN.3));
    p.rrect_stroke(r, radius, 1.0, rgba(0, 0, 0, 0.60));
}

/// The corners of the map and its plates.
pub(super) fn corner(vp: Viewport) -> f32 {
    (vp.h / 216.0).round().max(4.0)
}

/// How much further the map looks than on foot: the next two crossings at rest, and at
/// 110 km/h as far as its picture allows.
pub(super) fn zoom(speed_kph: f32) -> f32 {
    let t = ((speed_kph - 25.0) / 85.0).clamp(0.0, 1.0);
    1.2 + 0.45 * t * t * (3.0 - 2.0 * t)
}

/// The driving map's plate height, for the ground's projection (`radar` in ui.wgsl).
pub(super) fn map_side(vp: Viewport) -> f32 {
    map_rect(0.0, 0.0, size(vp)).h
}

/// Where the ring stands for `value` of `full`, radians from 12 o'clock.
pub(super) fn ring_angle(value: f32, full: f32) -> f32 {
    START + SWEEP * (value / full.max(1.0)).clamp(0.0, 1.0)
}

/// The revs' full scale: the car's own engine dial's where it has one, so that the two agree,
/// else a whole thousand above the red line.
pub(super) fn full_scale(d: &DriveHud, red: f32) -> f32 {
    if d.dial_full_rpm > 0.0 { d.dial_full_rpm } else { car_hud::rev_full(red) }
}

/// The needle `dt` seconds on, from angle `a` turning at `v` toward `target`: a critically
/// damped spring, solved exactly, so that it moves the same at every frame rate and never
/// swings past.
pub(super) fn swing(a: f32, v: f32, target: f32, dt: f32) -> (f32, f32) {
    const W: f32 = 18.0;
    let x = a - target;
    let (k, b) = ((-W * dt).exp(), v + W * x);
    (target + (x + b * dt) * k, (v - W * b * dt) * k)
}

/// The revs at which the dial flashes to shift.
pub(super) fn shift_now(rpm: f32, redline: f32) -> bool {
    rpm >= redline.max(1.0) * 0.97
}

fn at(cx: f32, cy: f32, r: f32, a: f32) -> [f32; 2] {
    [cx + a.sin() * r, cy - a.cos() * r]
}

/// A mark across the ring at angle `a`, from radius `r0` to `r1`, `w` wide.
#[allow(clippy::too_many_arguments)]
fn mark(p: &mut Painter, cx: f32, cy: f32, r0: f32, r1: f32, a: f32, w: f32, col: Color) {
    let sweep = w / (0.5 * (r0 + r1));
    p.arc(cx, cy, r1, r0, a - sweep * 0.5, sweep, false, col);
}

/// The soft shadow an instrument's glass casts, and the glass itself.
fn glass(p: &mut Painter, r: Rect, radius: f32) {
    p.shadow(r, radius, r.h * 0.028, r.h * 0.052, rgba(2, 4, 9, 0.46));
    p.pane(r, radius);
}

fn centred(p: &mut Painter, cx: f32, cy: f32, text: &str, s: TextStyle, col: Color) {
    let w = p.text_width(text, s);
    let b = p.text.baseline(s, cy - s.size * 0.55, 1.1);
    p.text_shadowed(cx - w * 0.5, b, text, s, col, 0.6);
}

/// Digits each in a cell of the widest digit's width, so a changing speed does not shake.
fn digits(p: &mut Painter, cx: f32, baseline: f32, text: &str, s: TextStyle, col: Color) {
    let cell = ["0", "4", "8"].iter().map(|d| p.text_width(d, s)).fold(0.0, f32::max) * 0.97;
    let mut x = cx - cell * text.len() as f32 * 0.5;
    for i in 0..text.len() {
        let d = &text[i..i + 1];
        let w = p.text_width(d, s);
        p.text_shadowed(x + (cell - w) * 0.5, baseline, d, s, col, 0.7);
        x += cell;
    }
}

/// What the revs' ring is coloured by: calm, near the red line, or in it.
pub(super) fn ring_colour(rpm: f32, redline: f32) -> Color {
    let k = rpm / redline.max(1.0);
    if k >= 0.97 {
        ds::CAUTION
    } else {
        lerp_c(IVORY, ds::ACCENT_BRIGHT, ((k - 0.72) / 0.18).clamp(0.0, 1.0))
    }
}

/// The revs, speed, gear and lamps. `gear_age` is the time since the gear changed, s, `needle`
/// the needle's angle, `shown` how far the glass is in.
#[allow(clippy::too_many_arguments)]
pub(super) fn dial(p: &mut Painter, c: &mut Ctx, d: &DriveHud, speed: i32, mph: bool, gear: &str, gear_age: f64, engine: bool, needle: f32, shown: f32, ex: f32, ey: f32) {
    let side = size(c.vp);
    let r = side * 0.5;
    let (cx, cy) = (c.vp.w - ex - r, c.vp.h - ey - r);
    let ink = p.opacity;
    p.opacity = shown;
    glass(p, Rect::new(cx - r, cy - r, side, side), r);
    p.opacity = ink;
    // a face a shade darker than the pane, so the figures keep their contrast over white
    let k = |a: f32| rgba(STRIP.0, STRIP.1, STRIP.2, a);
    p.radial(cx, cy, r * 0.93, r * 0.93, &[(0.0, k(FACE)), (0.88, k(FACE)), (1.0, k(0.0))]);

    let red = d.redline_rpm.max(1000.0);
    let full = full_scale(d, red);
    let red_a = ring_angle(red, full);
    let end = START + SWEEP;
    let hot = ring_colour(d.rpm, red);
    // near the red line the glass takes a slight red glow round its rim
    let shifting = shift_now(d.rpm, red);
    if shifting {
        p.radial(cx, cy, r * 0.99, r * 0.99, &[(0.0, ds::CAUTION.alpha(0.0)), (0.66, ds::CAUTION.alpha(0.0)), (0.93, ds::CAUTION.alpha(0.22)), (1.0, ds::CAUTION.alpha(0.0))]);
    }
    let lit = !shifting || (c.now * 8.0) as i64 % 2 == 0;
    // the track, and the red zone: a fine dim line until the revs come near it
    let (k1, k0) = (r * 0.895, r * 0.845);
    let near = ((d.rpm / red - 0.60) / 0.30).clamp(0.0, 1.0);
    p.arc(cx, cy, k1, k0, START, end - START, false, rgba(226, 232, 240, 0.20));
    p.arc(cx, cy, k0 + r * (0.012 + 0.038 * near), k0, red_a, end - red_a, false, ds::CAUTION.alpha(0.55 + 0.20 * near));
    // the revs, up to the needle: the one ring that flashes to shift
    let swept = needle - START;
    if swept > 0.005 {
        p.arc(cx, cy, k1 + r * 0.028, k0 - r * 0.028, START, swept, false, hot.alpha(0.14));
        p.arc(cx, cy, k1, k0, START, swept, false, hot.alpha(if lit { 0.95 } else { 0.40 }));
    }
    // a mark each thousand with its figure, a short one between
    let ns = st(Stack::HudSans, 700, (r * 0.108).max(10.0));
    const N: [&str; 13] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"];
    for half in 0..=(full / 500.0) as usize {
        let v = half as f32 * 500.0;
        let a = ring_angle(v, full);
        let col = if v >= red { RED_INK } else { IVORY.alpha(0.94) };
        if half % 2 == 1 {
            mark(p, cx, cy, r * 0.790, r * 0.825, a, r * 0.012, col.alpha(0.6));
            continue;
        }
        mark(p, cx, cy, r * 0.760, r * 0.825, a, r * 0.018, col);
        let [x, y] = at(cx, cy, r * 0.655, a);
        centred(p, x, y, N[(half / 2).min(N.len() - 1)], ns, col);
    }

    // the needle: seated broad on the ring and tapering inward, never as far as a figure,
    // a soft light at its head
    let head = at(cx, cy, r * 0.905, needle);
    let glow = r * 0.11;
    let tint = if shifting { ds::CAUTION } else { hot };
    p.radial(head[0], head[1], glow, glow, &[(0.0, tint.alpha(0.55)), (0.45, tint.alpha(0.18)), (1.0, tint.alpha(0.0))]);
    let blade = |grow: f32| {
        let (from, to) = (r * 0.718 - grow, r * 0.930 + grow);
        let (fine, wide) = (r * 0.004 + grow, r * 0.026 + grow);
        let (s, c) = needle.sin_cos();
        let q = |along: f32, over: f32| [cx + s * along + c * over, cy - c * along + s * over];
        [q(from, -fine), q(to, -wide), q(to, wide), q(from, fine)]
    };
    p.outline(&blade(r * 0.011), rgba(4, 7, 12, 0.70));
    p.outline(&blade(0.0), if shifting { RED_INK } else { theme::hex(0xffffff) });
    p.ellipse(head[0], head[1], r * 0.030, r * 0.030, 0.0, if shifting { RED_INK } else { theme::hex(0xffffff) });

    // the speed
    let big = st(Stack::HudDisplay, 700, r * 0.56).stretch(84);
    c.fmt.clear();
    let _ = write!(c.fmt, "{speed}");
    let value = std::mem::take(c.fmt);
    digits(p, cx, cy + r * 0.165, &value, big, IVORY);
    *c.fmt = value;
    let us = st(Stack::HudSans, 600, (r * 0.108).max(10.0)).tracking(0.14);
    centred(p, cx, cy + r * 0.325, if mph { "MPH" } else { "KM/H" }, us, PALE);

    // the gear in its own small glass key: it flashes copper on the frame it changes
    let k = (1.0 - gear_age as f32 / GEAR_S as f32).clamp(0.0, 1.0);
    let (gy, key) = (cy + r * 0.610, r * (0.27 + 0.03 * k));
    let g = Rect::new(cx - key * 0.5, gy - key * 0.5, key, key);
    p.shadow(g, key * 0.28, key * 0.08, key * 0.12, rgba(2, 4, 9, 0.40));
    p.rrect(g, key * 0.28, lerp_c(rgba(255, 255, 255, 0.10), ds::ACCENT_BRIGHT.alpha(0.95), k));
    p.rrect_stroke(g, key * 0.28, 1.2, lerp_c(rgba(255, 255, 255, 0.42), ds::ACCENT_BRIGHT, k));
    p.rect(Rect::new(g.x + key * 0.26, g.y + 1.2, key * 0.48, 1.0), rgba(255, 255, 255, 0.55));
    centred(p, cx, gy, gear, st(Stack::HudDisplay, 700, key * 0.70), gear_ink(k, d.reverse));

    // one row under the ring's opening, evenly spaced: head lamps, left, gear, right, engine
    let flash = d.lamps & lamp::FLASH != 0;
    for (bit, dir) in [(lamp::LEFT, -1.0f32), (lamp::RIGHT, 1.0)] {
        let col = if d.lamps & bit != 0 && flash { GREEN } else { IVORY.alpha(0.24) };
        turn_arrow(p, cx + dir * r * 0.29, gy, r * 0.082, dir, col);
    }
    let beam = match d.lamps {
        l if l & lamp::HIGH != 0 => Some((BLUE, 0.0)),
        l if l & (lamp::LOW | lamp::SIDE) != 0 => Some((GREEN, 0.35)),
        _ => None,
    };
    if let Some((col, slant)) = beam {
        beam_sign(p, cx - r * 0.50, gy, r * 0.065, slant, col);
    }
    if engine {
        let e = r * 0.115;
        engine_icon(p, cx + r * 0.50 - e * 0.76, gy - e * 0.55, e, AMBER);
    }
}

/// How long the gear's box glows after a change, s.
pub(super) const GEAR_S: f64 = 0.35;

/// The gear's figure over its box, `glow` of the way to copper: dark on a bright box, pale
/// on a dim one, never the grey between that neither box carries.
fn gear_ink(glow: f32, reverse: bool) -> Color {
    match (glow > 0.6, reverse) {
        (true, _) => theme::hex(0x14100b),
        (false, true) => ds::ACCENT_BRIGHT,
        (false, false) => IVORY,
    }
}

fn turn_arrow(p: &mut Painter, x: f32, y: f32, k: f32, dir: f32, col: Color) {
    // one outline, so that nothing is laid twice where head and tail meet
    let q = [[1.05, 0.0], [0.0, -0.95], [0.0, -0.40], [-0.85, -0.40], [-0.85, 0.40], [0.0, 0.40], [0.0, 0.95]].map(|q: [f32; 2]| [x + dir * q[0] * k, y + q[1] * k]);
    p.outline(&q, col);
}

/// The head lamps' sign: a lamp facing left with its rays, level (high) or dipped (low).
fn beam_sign(p: &mut Painter, x: f32, y: f32, k: f32, slant: f32, col: Color) {
    p.arc(x + k * 0.15, y, k, 0.0, 0.0, PI, false, col);
    for i in -1..=1 {
        let y0 = y + i as f32 * k * 0.62;
        let (a, b) = ([x - k * 0.10, y0], [x - k * 1.25, y0 + slant * k]);
        p.line(a, b, k * 0.26, col);
    }
}

/// The engine sign's outline (ISO 2575) with its left top at `x`, `y`.
pub(super) fn engine_icon(p: &mut Painter, x: f32, y: f32, size: f32, col: Color) {
    let q = |a: f32, b: f32, wide: f32, high: f32| Rect::new(x + size * a, y + size * b, size * wide, size * high);
    for part in [q(0.3, 0.4, 0.9, 0.6), q(0.5, 0.1, 0.5, 0.12), q(0.68, 0.2, 0.14, 0.22), q(0.0, 0.45, 0.14, 0.5), q(0.1, 0.62, 0.22, 0.14), q(1.2, 0.55, 0.18, 0.14), q(1.34, 0.42, 0.18, 0.6)] {
        p.rect(part, col);
    }
}

/// The part of `a`-`b` inside `r`.
pub(super) fn clip(a: [f32; 2], b: [f32; 2], r: Rect) -> Option<([f32; 2], [f32; 2])> {
    let d = [b[0] - a[0], b[1] - a[1]];
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (p, q) in [(-d[0], a[0] - r.x), (d[0], r.right() - a[0]), (-d[1], a[1] - r.y), (d[1], r.bottom() - a[1])] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else if p < 0.0 {
            t0 = t0.max(q / p);
        } else {
            t1 = t1.min(q / p);
        }
    }
    let on = |t: f32| [a[0] + d[0] * t, a[1] + d[1] * t];
    (t1 > t0).then(|| (on(t0), on(t1)))
}

/// The runs of a line (with its gaps) that lie inside `r`.
fn runs(line: &[Option<[f32; 2]>], r: Rect) -> Vec<Vec<[f32; 2]>> {
    let mut out: Vec<Vec<[f32; 2]>> = Vec::new();
    let mut open = false;
    for s in line.windows(2) {
        let cut = match (s[0], s[1]) {
            (Some(a), Some(b)) => clip(a, b, r),
            _ => None,
        };
        let Some((a, b)) = cut else {
            open = false;
            continue;
        };
        match out.last_mut() {
            Some(run) if open && run.last() == Some(&a) => run.push(b),
            _ => out.push(vec![a, b]),
        }
        // a segment cut at its far end leaves the box: the next starts a new run
        open = s[1] == Some(b);
    }
    out
}

/// A line with its corners cut round: twice over, at most `reach` px from each corner.
fn rounded(mut pts: Vec<[f32; 2]>, reach: f32) -> Vec<[f32; 2]> {
    for round in 0..3 {
        let reach = reach / (1 << round) as f32;
        let mut out = vec![pts[0]];
        for w in pts.windows(3) {
            for to in [w[0], w[2]] {
                let d = [to[0] - w[1][0], to[1] - w[1][1]];
                let l = d[0].hypot(d[1]).max(1e-4);
                let k = (reach / l).min(0.45);
                out.push([w[1][0] + d[0] * k, w[1][1] + d[1] * k]);
            }
        }
        out.push(pts[pts.len() - 1]);
        pts = out;
    }
    pts.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 0.5);
    pts
}

/// Where the ray from `from` (inside `r`) at angle `a` (clockwise from up) meets `r`'s edge.
pub(super) fn on_edge(from: [f32; 2], r: Rect, a: f32) -> [f32; 2] {
    let d = [a.sin(), -a.cos()];
    let reach = |d: f32, p: f32, lo: f32, hi: f32| match d {
        d if d > 1e-5 => (hi - p) / d,
        d if d < -1e-5 => (lo - p) / d,
        _ => f32::INFINITY,
    };
    let t = reach(d[0], from[0], r.x, r.right()).min(reach(d[1], from[1], r.y, r.bottom())).max(0.0);
    [from[0] + d[0] * t, from[1] + d[1] * t]
}

/// `on_edge` on a panel whose two upper corners are round.
fn on_round(from: [f32; 2], r: Rect, radius: f32, a: f32) -> [f32; 2] {
    let q = on_edge(from, r, a);
    let cx = q[0].clamp(r.x + radius, r.right() - radius);
    let cy = r.y + radius;
    if q[1] >= cy || cx == q[0] {
        return q;
    }
    let d = (q[0] - cx).hypot(q[1] - cy).max(1e-3);
    [cx + (q[0] - cx) / d * radius, cy + (q[1] - cy) / d * radius]
}

/// The edge point toward `a`, slid along the edge until it is `clear` of `other`.
fn beside(from: [f32; 2], r: Rect, radius: f32, a: f32, other: [f32; 2], clear: f32) -> [f32; 2] {
    let far = |q: [f32; 2]| (q[0] - other[0]).hypot(q[1] - other[1]) >= clear;
    (0..90)
        .flat_map(|i| [a + i as f32 * 0.02, a - i as f32 * 0.02])
        .map(|a| on_round(from, r, radius, a))
        .find(|q| far(*q))
        .unwrap_or_else(|| on_round(from, r, radius, a))
}

/// A stripe along `pts`, `w` wide with smooth edges.
fn stripe(p: &mut Painter, pts: &[[f32; 2]], w: f32, col: Color) {
    let h = w * 0.5;
    let clear = col.with_a(0.0);
    p.ribbon(pts, &[(-h - 0.6, clear), (-h + 0.4, col), (h - 0.4, col), (h + 0.6, clear)]);
    for end in [pts.first(), pts.last()].into_iter().flatten() {
        if col.a >= 1.0 {
            p.ellipse(end[0], end[1], h, h, 0.0, col);
        }
    }
}

/// The next turn's arrow: a stem and a head, turned the way to go, `k` to a side.
pub(super) fn way_arrow(p: &mut Painter, turn: Turn, mx: f32, my: f32, k: f32, w: f32, col: Color) {
    let pts: &[[f32; 2]] = match turn {
        Turn::Left => &[[0.6, 0.8], [0.6, -0.2], [-0.8, -0.2], [-0.2, -0.8], [-0.8, -0.2], [-0.2, 0.4]],
        Turn::Right => &[[-0.6, 0.8], [-0.6, -0.2], [0.8, -0.2], [0.2, -0.8], [0.8, -0.2], [0.2, 0.4]],
        Turn::Back => &[[0.5, 0.8], [0.5, -0.5], [-0.4, -0.5], [-0.4, 0.5], [-0.8, 0.1], [-0.4, 0.5], [0.0, 0.1]],
        Turn::Arrive => &[[0.0, 0.8], [-0.6, -0.1], [0.0, -0.8], [0.6, -0.1], [0.0, 0.8]],
    };
    let line: Vec<[f32; 2]> = pts.iter().map(|q| [mx + q[0] * k, my + q[1] * k]).collect();
    p.polyline(&line, w, false, col);
}

/// A rectangle with only its two lower corners rounded.
fn foot_plate(p: &mut Painter, r: Rect, radius: f32, col: Color) {
    let mut pts = vec![[r.x, r.y], [r.right(), r.y]];
    for (cx, from) in [(r.right() - radius, 0.25f32), (r.x + radius, 0.5)] {
        for i in 0..=8 {
            let a = (from + i as f32 / 32.0) * TAU;
            pts.push([cx + a.sin() * radius, r.bottom() - radius - a.cos() * radius]);
        }
    }
    p.outline(&pts, col);
}

/// The map: the streets round the car, the marked way, north, and under it a dark strip with
/// the street's name (`place`), the next turn and the driver's health and armour. `shown` is how
/// far the panel is in. On foot the same panel, at `speed_kph` 0.
#[allow(clippy::too_many_arguments)]
pub(super) fn map(p: &mut Painter, c: &mut Ctx, speed_kph: f32, place: &str, mph: bool, shown: f32, ex: f32, ey: f32) {
    let hs = c.hud;
    let s = size(c.vp);
    let wide = width(s);
    let (x, y) = (ex, c.vp.h - ey - s);
    let radius = corner(c.vp);
    let ink = p.opacity;
    let dim = lit_by(hs.hour);
    let mr = map_rect(x, y, s);
    let shift = mr.h * LOW;
    p.opacity = shown;
    match c.map.as_ref() {
        Some(m) => p.radar_solid(mr, radius, m.hud_image, shift, dim),
        None => p.rrect(mr, radius, rgba(PLAIN.0, PLAIN.1, PLAIN.2, PLAIN.3)),
    }
    let strip = Rect::new(x, mr.bottom(), wide, y + s - mr.bottom());
    foot_plate(p, strip, radius, rgba(PLAIN.0, PLAIN.1, PLAIN.2, PLAIN.3));
    p.opacity = ink;

    // the camera's middle, and the car where that camera has it
    let (mid, z) = ([mr.x + mr.w * 0.5, mr.y + mr.h * 0.5 + shift], zoom(speed_kph));
    let below = (hud::CAM_HEIGHT_M / hud::CAM_BACK_M).atan() - hud::CAM_PITCH_DEG.to_radians();
    let car_at = [mid[0], mid[1] + hud::FOCAL_RATIO * mr.h * below.tan()];
    if let Some(route) = c.route {
        let line = minimap_points(&route.points, mid, mr.h, z, hs.player, hs.heading);
        let w = s * 0.046;
        for run in runs(&line, mr.inset(3.0, 3.0, 3.0, 0.0)) {
            let run = rounded(run, w * 3.2);
            // the way, crisp in its dark edge
            stripe(p, &run, w + 3.5, WAY_DARK);
            stripe(p, &run, w, dimmed(WAY, dim.max(0.90)));
        }
    }

    let k = s * 0.052;
    let car = |g: f32| [[0.0, -1.0 - g], [0.76 + g, 0.80 + g], [0.0, 0.38 + g * 0.8], [-0.76 - g, 0.80 + g]].map(|q| [car_at[0] + q[0] * k, car_at[1] + q[1] * k]);
    p.outline(&car(0.26), rgba(5, 9, 15, 0.95));
    p.outline(&car(0.0), dimmed(theme::hex(0xffffff), dim.max(0.86)));

    // north rides the panel's edge line (under the map, the strip's line)
    let edge = mr;
    let nr = (s * 0.043).max(7.5);
    let turned = -hs.heading;
    let north = on_round(mid, edge, radius, turned);
    // the marked place: on the ground when it is in sight, else pinned to the same edge toward
    // it, giving way to north
    if let Some(to) = c.destination {
        let gr = s * 0.040;
        let room = mr.inset(gr + 3.0, gr + 3.0, gr + 3.0, gr + 3.0);
        let seen = minimap_points(&[to], mid, mr.h, z, hs.player, hs.heading)[0].filter(|q| room.contains(*q));
        let a = (to[0] - hs.player[0]).atan2(hs.player[1] - to[1]) - hs.heading;
        let [gx, gy] = seen.unwrap_or_else(|| beside(mid, edge, radius, a, north, gr + nr + 2.0));
        for (q, col) in [(1.0, WAY_DARK), (0.84, dimmed(IVORY, dim.max(0.86))), (0.58, dimmed(WAY, dim))] {
            p.ellipse(gx, gy, gr * q, gr * q, 0.0, col);
        }
    }
    p.ellipse(north[0], north[1], nr, nr, 0.0, rgba(PLAIN.0, PLAIN.1, PLAIN.2, 1.0));
    p.ellipse(north[0], north[1], nr, nr, 1.4, dimmed(rgba(255, 255, 255, 0.85), dim));
    centred(p, north[0], north[1], "N", st(Stack::HudSans, 700, (nr * 1.25).max(9.0)), ds::ACCENT_BRIGHT);
    // one thin dark line round the whole panel
    p.rrect_stroke(Rect::new(x, y, wide, s), radius, 1.2, rgba(0, 0, 0, 0.65));

    // the strip's words
    let pad = (s * 0.062).round();
    let bar_h = (s * 0.030).round().max(5.0);
    let bar_y = y + s - bar_h - (s * 0.022).round().max(3.0);
    let ty = (strip.y + bar_y) * 0.5 + 0.5;
    let t = (s * 0.064).max(12.0);
    let ts = st(Stack::HudSans, 600, t);
    // the next turn, right
    let mut right = x + wide - pad;
    if let Some(route) = c.route {
        let (turn, metres, _) = route.next_turn(hs.player);
        let (value, unit) = say(metres, mph);
        let far = format!("{value} {unit}");
        let w = p.text_width(&far, ts);
        let b = p.text.baseline(ts, ty - t * 0.55, 1.1);
        p.text_shadowed(right - w, b, &far, ts, IVORY, 0.5);
        right -= w + t * 0.95;
        way_arrow(p, turn, right, ty, t * 0.50, (t * 0.14).max(1.8), WAY);
        right -= t * 1.0;
    }
    // the street's name, left: a little smaller where it is long, then cut
    if !place.is_empty() {
        let room = right - (x + pad);
        let mut name = crate::nav::short(place);
        let mut fit = ts;
        let w = p.text_width(&name, fit);
        fit.size *= (room / w.max(1.0)).clamp(0.84, 1.0);
        if p.text_width(&name, fit) > room {
            while name.pop().is_some() && p.text_width(&format!("{name}\u{2026}"), fit) > room {}
            name = format!("{}\u{2026}", name.trim_end());
        }
        let b = p.text.baseline(fit, ty - fit.size * 0.55, 1.1);
        p.text_shadowed(x + pad, b, &name, fit, IVORY, 0.5);
    }
    // health on the left of the bottom edge, armour on the right, each with its sign (a cross,
    // a shield) and only while it says something
    let icon = bar_h * 1.45;
    let half = (wide - pad * 2.0 - pad * 0.6) * 0.5;
    let health = (hs.health < 0.999).then_some((x + pad, hs.health, if hs.health < 0.25 { ds::CAUTION } else { theme::hex(0x6fe3b6) }, false));
    let armour = (hs.armour > 0.0).then_some((x + pad + half + pad * 0.6, hs.armour, ds::ARMOUR, true));
    for (bx, frac, col, shield) in [health, armour].into_iter().flatten() {
        let (ix, iy) = (bx + icon * 0.5, bar_y + bar_h * 0.5);
        if shield {
            let k = icon * 0.5;
            p.outline(&[[ix - k * 0.85, iy - k], [ix + k * 0.85, iy - k], [ix + k * 0.85, iy + k * 0.10], [ix, iy + k], [ix - k * 0.85, iy + k * 0.10]], col);
        } else {
            let (k, w) = (icon * 0.5, icon * 0.17);
            p.rect(Rect::new(ix - w, iy - k, w * 2.0, k * 2.0), col);
            p.rect(Rect::new(ix - k, iy - w, k * 2.0, w * 2.0), col);
        }
        let track = Rect::new(bx + icon + 4.0, bar_y, half - icon - 4.0, bar_h);
        p.rrect(track, bar_h * 0.5, rgba(226, 232, 240, 0.22));
        p.rrect(Rect::new(track.x, track.y, track.w * frac.clamp(0.0, 1.0), bar_h), bar_h * 0.5, col);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contrast::{ratio, relative_luminance};

    #[test]
    fn the_ring_runs_from_eight_to_four_oclock_and_never_past_its_end() {
        assert!((ring_angle(0.0, 7000.0).to_degrees() + 120.0).abs() < 1e-3);
        assert!(ring_angle(3500.0, 7000.0).abs() < 1e-5, "half the revs stand at the top");
        assert!((ring_angle(9000.0, 7000.0).to_degrees() - 120.0).abs() < 1e-3);
        assert_eq!(ring_colour(1500.0, 6400.0), IVORY);
        assert_eq!(ring_colour(6400.0, 6400.0), ds::CAUTION);
        assert!(shift_now(6300.0, 6400.0) && !shift_now(6000.0, 6400.0));
    }

    #[test]
    fn the_ring_ends_where_the_cars_own_dial_ends_and_reds_at_the_same_revs() {
        for red in [2200.0, 3800.0, 5550.0, 7600.0] {
            let d = DriveHud { redline_rpm: red, dial_full_rpm: 8000.0, ..Default::default() };
            assert_eq!(full_scale(&d, red), 8000.0);
            // the dial prints red from the same share of its 8000 (eo-agents cockpit.rs)
            let share = (ring_angle(red, 8000.0) - START) / SWEEP;
            assert!((share - red / 8000.0).abs() < 1e-5);
            // a car with no engine dial keeps a ring of its own engine's size
            assert_eq!(full_scale(&DriveHud { dial_full_rpm: 0.0, ..d }, red), car_hud::rev_full(red));
        }
        assert_eq!(gear_ink(1.0, false), theme::hex(0x14100b));
        assert_eq!(gear_ink(0.5, false), IVORY);
    }

    #[test]
    fn the_needle_reaches_its_revs_without_passing_them_at_any_frame_rate() {
        for hz in [30.0, 60.0, 144.0] {
            let (mut a, mut v, mut before) = (-2.0f32, 0.0, -2.0f32);
            for i in 0..hz as usize {
                (a, v) = swing(a, v, 1.0, 1.0 / hz);
                assert!(a >= before - 1e-5 && a <= 1.0 + 1e-5, "{hz} Hz frame {i}: {a}");
                before = a;
            }
            assert!((a - 1.0).abs() < 1e-3 && v.abs() < 1e-2);
        }
        // the same place after the same time
        let a = swing(0.0, 0.0, 1.0, 0.1).0;
        let (mut b, mut v) = (0.0, 0.0);
        for _ in 0..10 {
            (b, v) = swing(b, v, 1.0, 0.01);
        }
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }

    #[test]
    fn a_way_across_the_square_map_ends_at_its_edges() {
        let r = Rect::new(0.0, 0.0, 100.0, 80.0);
        assert_eq!(clip([-50.0, 40.0], [150.0, 40.0], r), Some(([0.0, 40.0], [100.0, 40.0])));
        assert!(clip([-50.0, 90.0], [150.0, 90.0], r).is_none());
        let line = [Some([50.0, 70.0]), Some([50.0, 40.0]), Some([150.0, 40.0]), Some([150.0, 10.0]), Some([60.0, 10.0]), Some([50.0, 10.0])];
        let got = runs(&line, r);
        assert_eq!(got.len(), 2, "{got:?}");
        assert_eq!(got[0], vec![[50.0, 70.0], [50.0, 40.0], [100.0, 40.0]]);
        assert_eq!(got[1], vec![[100.0, 10.0], [60.0, 10.0], [50.0, 10.0]]);
        // north and the marked place on the edge, the way they lie
        assert_eq!(on_edge([50.0, 40.0], r, 0.0), [50.0, 0.0]);
        let east = on_edge([50.0, 40.0], r, TAU * 0.25);
        assert!((east[0] - 100.0).abs() < 1e-3 && (east[1] - 40.0).abs() < 1e-3);
        let corner = on_edge([50.0, 70.0], r, TAU * 0.5);
        assert!((corner[1] - 80.0).abs() < 1e-3);
    }

    /// The pane over a flat grey `bg` (ui.wgsl `MODE_PANE`, the lit corner at its most), then
    /// the darker face or strip over it.
    fn under_ink(bg: f32, more: f32) -> [u8; 3] {
        let [r, g, b] = crate::draw::PANE_TINT;
        let lifted = (bg * 1.22 + 0.050).min(1.0);
        let step = ((bg - 0.22) / 0.50).clamp(0.0, 1.0);
        let over = crate::draw::PANE_OVER_DARK + (crate::draw::PANE_OVER_PALE - crate::draw::PANE_OVER_DARK) * step * step * (3.0 - 2.0 * step);
        [(r, STRIP.0, 0.030), (g, STRIP.1, 0.045), (b, STRIP.2, 0.075)].map(|(tint, dark, lit)| {
            let glass = lifted + (f32::from(tint) / 255.0 - lifted) * over + lit;
            let under = glass + (f32::from(dark) / 255.0 - glass) * more;
            (under.clamp(0.0, 1.0) * 255.0).round() as u8
        })
    }

    #[test]
    fn every_ink_keeps_four_and_a_half_to_one_on_the_glass_over_any_picture() {
        let lum = |c: Color| relative_luminance([c.r, c.g, c.b]);
        // the map's solid strip and labels over anything
        for bg in [0.0f32, 1.0] {
            let under = [PLAIN.0, PLAIN.1, PLAIN.2].map(|v| (f32::from(v) * PLAIN.3 + bg * 255.0 * (1.0 - PLAIN.3)).round() as u8);
            assert!(ratio(lum(IVORY), relative_luminance(under)) >= 4.5);
        }
        for i in 0..=20 {
            let bg = i as f32 / 20.0;
            for (name, ink, more) in [("figures", IVORY, FACE), ("unit", PALE, FACE), ("red figures", RED_INK, FACE)] {
                let got = ratio(lum(ink), relative_luminance(under_ink(bg, more)));
                assert!(got >= 4.5, "{name} over {bg}: {got:.2}");
            }
        }
    }

    #[test]
    fn the_map_looks_further_at_speed_and_stays_on_its_picture() {
        assert!(zoom(60.0) > zoom(40.0) && zoom(300.0) == zoom(110.0));
        // the far corners of the wide map, at any heading, against the picture round the car
        // between redraws (the picture is square: its nearest side is half its width)
        for (w, h) in [(1920.0, 1080.0), (1280.0, 720.0), (3840.0, 2160.0)] {
            let vp = Viewport { w, h };
            let mr = map_rect(0.0, 0.0, size(vp));
            let (s, c) = hud::CAM_PITCH_DEG.to_radians().sin_cos();
            let focal = hud::FOCAL_RATIO * mr.h;
            let (a, b) = (mr.w * 0.5 / focal, -mr.h * (0.5 + LOW) / focal);
            let t = hud::CAM_HEIGHT_M / (s + b * c);
            let far = (t * a).hypot(t * (c - b * s) - hud::CAM_BACK_M);
            let half = crate::HUD_MAP_SIZE as f32 / crate::HUD_MAP_CAR_S * 0.5;
            // driving at its furthest, and on foot with its longer way between redraws
            for (speed, moved) in [(300.0, crate::HUD_MAP_RECENTRE_DRIVE_M), (0.0, crate::HUD_MAP_RECENTRE_M)] {
                let reach = zoom(speed) * far;
                assert!(reach < half - moved, "{reach} m to the corner, {} m of map", half - moved);
            }
        }
    }

    #[test]
    fn the_instruments_fit_every_window() {
        for (w, h) in [(1280.0, 720.0), (1920.0, 1080.0), (1920.0, 1200.0), (3440.0, 1440.0), (3840.0, 2160.0), (1024.0, 768.0), (800.0, 600.0)] {
            let vp = Viewport { w, h };
            let s = size(vp);
            assert!(s >= 150.0 && s <= h * 0.26 && width(s) + s < w * 0.62, "{w}x{h}: {s}");
            let mr = map_rect(0.0, 0.0, s);
            assert!(mr.bottom() <= s - strip_h(s) + 0.5 && mr.h > s * 0.8 && map_side(vp) == mr.h);
            assert!(mr.w == width(s) && mr.w > mr.h * 1.6, "{w}x{h}: {mr:?}");
        }
        // at 1080p the panel ends left of the driver's left hand (x 385 from the seat)
        let vp = Viewport { w: 1920.0, h: 1080.0 };
        assert!(super::super::edges(vp).0 + width(size(vp)) <= 382.0);
        assert!(lit_by(12.0) == 1.0 && lit_by(23.0) < 0.8 && lit_by(2.0) < 0.8);
    }
}
