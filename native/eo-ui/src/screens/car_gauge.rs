//! (`--car-hud`) The driver's two instruments, our own design, of one height and sharing the
//! bottom line: bottom left a wide, solid, matte map that turns with the car, the street and the
//! next turn on a dark strip under it; bottom right a round dial on glass (ui.wgsl `MODE_PANE`):
//! a machined rim, the revs as a lit sweep with a needle, shift lights over a large leaning
//! speed, the gear, the pedals and the lamps in the ring's opening. Every edge is drawn by the
//! interface's own smooth shapes, so nothing steps.
//! With the contextual HUD the dial opens onto the scene and the map only reserves
//! space below the streets when there is a route or a status bar to display.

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
const STRIP: (u8, u8, u8, f32) = (5, 9, 16, 0.40);
/// The dial's face: how much darker than the pane's glass, where ink stands on it at its least
/// and in its middle.
const FACE: f32 = 0.46;
const FACE_DEEP: f32 = 0.58;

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

/// The speed's three figures, and how many leading ones are only ghosted zeros.
pub(super) fn speed_cells(speed: i32) -> ([u8; 3], usize) {
    let v = speed.clamp(0, 999);
    let cells = [v / 100, v / 10 % 10, v % 10].map(|d| b'0' + d as u8);
    (cells, if v >= 100 { 0 } else if v >= 10 { 1 } else { 2 })
}

/// The speed in three fixed cells of the widest figure's width, so it never moves sideways.
fn figures(p: &mut Painter, cx: f32, baseline: f32, speed: i32, s: TextStyle, col: Color) {
    let cell = ["0", "4", "8"].iter().map(|d| p.text_width(d, s)).fold(0.0, f32::max) * 0.985;
    let (cells, ghosts) = speed_cells(speed);
    for (i, d) in cells.iter().enumerate() {
        let d = std::str::from_utf8(std::slice::from_ref(d)).unwrap_or("0");
        let x = cx + (i as f32 - 1.0) * cell - p.text_width(d, s) * 0.5;
        let (ink, shadow) = if i < ghosts { (col.alpha(0.085), 0.0) } else { (col, 0.75) };
        p.text_leaning(x, baseline, d, s, ink, shadow, LEAN);
    }
}

/// How far the dial's large figures lean forward.
const LEAN: f32 = 0.12;

/// `text` leaning, its middle at `cx`.
fn leaning(p: &mut Painter, cx: f32, baseline: f32, text: &str, s: TextStyle, col: Color, shadow: f32) {
    let w = p.text_width(text, s);
    p.text_leaning(cx - w * 0.5, baseline, text, s, col, shadow, LEAN);
}

/// How many shift lights stand over the speed.
pub(super) const SHIFT_LIGHTS: usize = 7;

/// The shift lights: none at all in calm driving, else how many are lit, filling toward the
/// shift point and all of them there.
pub(super) fn shift_lights(rpm: f32, redline: f32) -> Option<usize> {
    let k = rpm / redline.max(1.0);
    if shift_now(rpm, redline) {
        Some(SHIFT_LIGHTS)
    } else if k < 0.70 {
        None
    } else {
        let n = (k - 0.78) / (0.97 - 0.78) * SHIFT_LIGHTS as f32 + 1.0;
        Some((n.max(0.0) as usize).min(SHIFT_LIGHTS - 1))
    }
}

/// The peak marker's revs, `age` seconds after `held` was reached: it lingers, then falls,
/// never under the revs now.
pub(super) fn peak(held: f32, age: f64, rpm: f32) -> f32 {
    const LINGER_S: f64 = 1.0;
    const FALL_RPM_S: f32 = 3500.0;
    (held - (age - LINGER_S).max(0.0) as f32 * FALL_RPM_S).max(rpm)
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

/// A machined rim: a lit chamfer (key light from the upper left, a bounce from the lower
/// right), a bright edge, and a dark groove with a fine line inside it.
fn rim(p: &mut Painter, cx: f32, cy: f32, r: f32) {
    let lit = |t: f32| {
        let a = -PI + TAU * t;
        (a + 0.66).cos().max(0.0).powi(3) + 0.55 * (a - 2.48).cos().max(0.0).powi(4)
    };
    p.sector(cx, cy, &[(r * 0.945, 1.0), (r * 0.990, 1.0)], -PI, PI, |t| theme::hex(0xd6e2f0).alpha(0.07 + 0.34 * lit(t)));
    p.sector(cx, cy, &[(r * 0.986, 1.0), (r * 0.998, 1.0)], -PI, PI, |t| rgba(255, 255, 255, 0.18 + 0.60 * lit(t)));
    p.arc(cx, cy, r * 0.947, r * 0.931, 0.0, TAU, false, rgba(2, 4, 9, 0.62));
    p.arc(cx, cy, r * 0.931, r * 0.922, 0.0, TAU, false, rgba(255, 255, 255, 0.09));
}

/// The pedals as two short arcs in the ring's opening, throttle right and brake left, each
/// filling upward from the bottom.
fn pedals(p: &mut Painter, cx: f32, cy: f32, r: f32, throttle: f32, brake: f32, ink: Color, red: Color) {
    let span = 28f32.to_radians();
    let (right, left) = (154f32.to_radians(), 206f32.to_radians());
    let track = rgba(210, 222, 240, 0.13);
    let (r1, r0) = (r * 0.900, r * 0.864);
    p.arc(cx, cy, r1, r0, right - span, span, false, track);
    p.arc(cx, cy, r1, r0, left, span, false, track);
    let t = span * throttle.clamp(0.0, 1.0);
    p.arc(cx, cy, r1, r0, right - t, t, false, ink);
    p.arc(cx, cy, r1, r0, left, span * brake.clamp(0.0, 1.0), false, red);
}

/// A soft backing for the open dial. The active arc, peak and red zone use
/// the same scale as the cockpit tachometer. Each long tick is 1,000 rpm.
fn open_arc(p: &mut Painter, cx: f32, cy: f32, r: f32, d: &DriveHud, needle: f32, peak: f32, night: f32) {
    let shade = |a| rgba(5, 10, 16, a);
    p.radial(cx, cy, r * 1.45, r * 1.45, &[
        (0.0, shade(0.86)), (0.44, shade(0.81)), (0.62, shade(0.69)),
        (0.72, shade(0.38)), (0.84, shade(0.12)), (1.0, shade(0.0)),
    ]);
    let red = d.redline_rpm.max(1000.0);
    let full = full_scale(d, red);
    let limit = ring_angle(red, full);
    let end = START + SWEEP;
    let hot = ((d.rpm / red - 0.76) / 0.20).clamp(0.0, 1.0);
    let accent = dimmed(lerp_c(WAY, ds::ACCENT_BRIGHT, hot), night);
    let coral = dimmed(ds::CAUTION, night);
    let fill = if shift_now(d.rpm, red) { coral } else { accent };
    let ink = dimmed(IVORY, night);
    p.arc(cx, cy, r * 0.919, r * 0.849, START, SWEEP, false, shade(0.52));
    p.arc(cx, cy, r * 0.895, r * 0.873, START, limit - START, false, ink.alpha(0.48));
    p.arc(cx, cy, r * 0.906, r * 0.862, limit, end - limit, false, coral);
    if needle > START {
        p.arc(cx, cy, r * 0.910, r * 0.858, START, needle - START, false, fill);
    }
    for i in 0..=(full / 500.0) as usize {
        let rpm = i as f32 * 500.0;
        let angle = ring_angle(rpm, full);
        let tick = if rpm >= red { coral } else { ink };
        if i % 2 == 0 {
            mark(p, cx, cy, r * 0.933, r, angle, r * 0.017, tick);
        } else {
            mark(p, cx, cy, r * 0.933, r * 0.964, angle, r * 0.011, tick.alpha(0.65));
        }
    }
    if peak > d.rpm + 150.0 {
        mark(p, cx, cy, r * 0.846, r * 0.922, ring_angle(peak, full), r * 0.018, ink);
    }
    mark(p, cx, cy, r * 0.805, r * 0.955, needle, r * 0.035, ink);
}

/// Speed has no leading zeros. The gear and units keep their positions
/// through changes in the number of digits, including a two-digit gear.
fn readout(p: &mut Painter, cx: f32, cy: f32, r: f32, speed: i32, mph: bool, gear: &str, glow: f32, ink: Color) {
    let digits = speed.clamp(0, 999).to_string();
    let mut big = st(Stack::HudDisplay, 800, r * 0.75).stretch(82);
    big.size *= (r * 1.44 / p.text_width(&digits, big).max(1.0)).min(1.0);
    leaning(p, cx, cy + big.size * 0.33, &digits, big, ink, 0.85);

    let gy = cy + r * 0.51;
    let gx = cx - r * 0.25;
    let badge = Rect::new(gx - r * 0.155, gy - r * 0.14, r * 0.31, r * 0.28);
    let tint = if gear == "R" { AMBER } else { WAY };
    p.rrect(badge, r * 0.048, lerp_c(tint, ink, glow));
    let mut gs = st(Stack::HudDisplay, 850, r * 0.27).stretch(90);
    gs.size *= (r * 0.265 / p.text_width(gear, gs).max(1.0)).min(1.0);
    leaning(p, gx, gy + gs.size * 0.36, gear, gs, WAY_DARK, 0.0);
    let us = st(Stack::HudSans, 750, (r * 0.124).max(10.0)).tracking(0.12);
    centred(p, cx + r * 0.21, gy, if mph { "MPH" } else { "KM/H" }, us, ink);
}

fn glass_arc(p: &mut Painter, cx: f32, cy: f32, r: f32, now: f64, d: &DriveHud, needle: f32, peak: f32, night: f32) {
    let red = d.redline_rpm.max(1000.0);
    let full = full_scale(d, red);
    let red_a = ring_angle(red, full);
    let end = START + SWEEP;
    // at night the light inks come down a little, so that the dial does not glare
    let dim = |col: Color| dimmed(col, night);
    let (ink, amber, coral) = (dim(IVORY), dim(ds::ACCENT_BRIGHT), dim(ds::CAUTION));
    let hot = dim(ring_colour(d.rpm, red));
    let shifting = shift_now(d.rpm, red);
    let lit = !shifting || (now * 8.0) as i64 % 2 == 0;
    // at the limiter the needle trembles faintly
    let needle = needle + if shifting { 0.009 * (now * 145.0).sin() as f32 } else { 0.0 };
    // near the red line the glass takes a slight red glow round its rim
    if shifting {
        p.radial(cx, cy, r * 0.99, r * 0.99, &[(0.0, ds::CAUTION.alpha(0.0)), (0.66, ds::CAUTION.alpha(0.0)), (0.93, ds::CAUTION.alpha(0.22)), (1.0, ds::CAUTION.alpha(0.0))]);
    }

    // the track: a sunk channel with a lit lower lip; the red zone in segments of 250 revs,
    // thin until the revs come near
    p.arc(cx, cy, r * 0.915, r * 0.825, START, SWEEP, false, rgba(1, 3, 8, 0.55));
    p.arc(cx, cy, r * 0.826, r * 0.817, START, SWEEP, false, rgba(255, 255, 255, 0.16));
    let near = ((d.rpm / red - 0.60) / 0.30).clamp(0.0, 1.0);
    let mut v = red;
    while v < full - 1.0 {
        let (a, b) = (ring_angle(v, full) + 0.009, ring_angle((v + 250.0).min(full), full) - 0.009);
        p.arc(cx, cy, r * (0.845 + 0.062 * near), r * 0.825, a, b - a, false, coral.alpha(0.55 + 0.30 * near));
        v += 250.0;
    }
    p.arc(cx, cy, r * 0.915, r * 0.905, red_a, end - red_a, false, coral.alpha(0.9));

    // the revs up to the needle: dimmer at the tail, white at the head, and the light they
    // throw on the ticks and the rim, more with the throttle
    let throttle = d.throttle.clamp(0.0, 1.0);
    if needle - START > 0.005 {
        let tail = (needle - 1.22).max(START);
        let g = 0.22 + 0.36 * throttle;
        p.sector(cx, cy, &[(r * 0.66, 0.0), (r * 0.825, 1.0)], tail, needle, |t| hot.alpha(g * t * t));
        p.sector(cx, cy, &[(r * 0.915, 1.0), (r * 0.990, 0.0)], tail, needle, |t| hot.alpha((g + 0.18) * t * t));
        let on = if lit { 1.0 } else { 0.40 };
        p.sector(cx, cy, &[(r * 0.838, 1.0), (r * 0.902, 1.0)], START, needle, |t| hot.alpha((0.84 + 0.16 * t) * on));
        p.sector(cx, cy, &[(r * 0.886, 1.0), (r * 0.902, 1.0)], START, needle, |t| rgba(255, 255, 255, 0.55 * t * t * on));
    }
    // a tick every 200 revs and a figure each thousand; those by the needle are lit
    let ns = st(Stack::HudSans, 760, (r * 0.124).max(10.0)).stretch(86);
    const N: [&str; 13] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"];
    for i in 0..=(full / 200.0) as usize {
        let v = i as f32 * 200.0;
        let a = ring_angle(v, full);
        let by = (1.0 - (a - needle).abs() / 0.70).max(0.0);
        let col = if v >= red { dim(RED_INK) } else { ink };
        if i % 5 != 0 {
            mark(p, cx, cy, r * 0.778, r * 0.802, a, r * 0.008, col.alpha(0.45 + 0.50 * by));
            continue;
        }
        mark(p, cx, cy, r * 0.746, r * 0.802, a, r * 0.016, col);
        let [x, y] = at(cx, cy, r * 0.655, a);
        leaning(p, x, y + r * 0.044, N[(i / 5).min(N.len() - 1)], ns, col.alpha(0.94 + 0.06 * by), 0.6);
    }
    // where the revs were a moment ago
    if peak > d.rpm + 150.0 {
        p.arc(cx, cy, r * 0.925, r * 0.818, ring_angle(peak, full) - 0.012, 0.024, false, amber);
    }

    // the needle: a short broad blade over the ticks, a light at its head
    let head = at(cx, cy, r * 0.870, needle);
    let glow = r * 0.17;
    let tint = if shifting { coral } else { hot };
    p.radial(head[0], head[1], glow, glow, &[(0.0, tint.alpha(0.55 + 0.20 * throttle)), (0.35, tint.alpha(0.22)), (1.0, tint.alpha(0.0))]);
    let blade = |grow: f32| {
        let (from, to) = (r * 0.735 - grow, r * 0.945 + grow);
        let (fine, wide) = (r * 0.006 + grow, r * 0.022 + grow);
        let (s, c) = needle.sin_cos();
        let q = |along: f32, over: f32| [cx + s * along + c * over, cy - c * along + s * over];
        [q(from, -fine), q(to, -wide), q(to, wide), q(from, fine)]
    };
    p.outline(&blade(r * 0.012), rgba(4, 7, 12, 0.75));
    p.outline(&blade(0.0), dim(if shifting { RED_INK } else { theme::hex(0xffffff) }));
}

/// The revs, speed, gear and lamps. `gear_age` is the time since the gear changed, s, `needle`
/// the needle's angle, `peak` the marker's revs, `shown` how far the glass is in.
#[allow(clippy::too_many_arguments)]
pub(super) fn dial(p: &mut Painter, c: &mut Ctx, d: &DriveHud, speed: i32, mph: bool, gear: &str, gear_age: f64, engine: bool, needle: f32, peak: f32, shown: f32, ex: f32, ey: f32) {
    let side = size(c.vp);
    let r = side * 0.5;
    let (cx, cy) = (c.vp.w - ex - r, c.vp.h - ey - r);
    let night = lit_by(c.hud.hour).max(NIGHT_LEAST);
    if c.context_hud {
        open_arc(p, cx, cy, r, d, needle, peak, night);
    } else {
        let opacity = p.opacity;
        p.opacity = shown;
        glass(p, Rect::new(cx - r, cy - r, side, side), r);
        p.opacity = opacity;
        // a dish darker than the pane, deepest in the middle, so the figures keep their contrast
        let k = |a: f32| rgba(STRIP.0, STRIP.1, STRIP.2, a);
        p.radial(cx, cy, r * 0.945, r * 0.945, &[(0.0, k(FACE_DEEP)), (0.72, k(0.52)), (0.96, k(FACE)), (1.0, k(0.20))]);
        rim(p, cx, cy, r);

    }
    let red = d.redline_rpm.max(1000.0);
    let dim = |col: Color| dimmed(col, night);
    let (ink, amber, coral) = (dim(IVORY), dim(ds::ACCENT_BRIGHT), dim(ds::CAUTION));
    let shifting = shift_now(d.rpm, red);
    let lit = !shifting || (c.now * 8.0) as i64 % 2 == 0;
    let throttle = d.throttle.clamp(0.0, 1.0);
    if !c.context_hud {
        glass_arc(p, cx, cy, r, c.now, d, needle, peak, night);
    }

    // the shift lights, an arc of slashes over the speed: only near the red line
    if let Some(n) = shift_lights(d.rpm, red) {
        for i in 0..SHIFT_LIGHTS {
            let a = (-36.0 + 12.0 * i as f32).to_radians();
            let col = match i {
                _ if shifting => coral,
                0..=2 => ink,
                3..=4 => amber,
                _ => coral,
            };
            let on = i < n && lit;
            if on {
                let q = at(cx, cy, r * 0.475, a);
                p.radial(q[0], q[1], r * 0.085, r * 0.085, &[(0.0, col.alpha(0.5)), (1.0, col.alpha(0.0))]);
            }
            p.arc(cx, cy, r * 0.508, r * 0.442, a - 0.063, 0.126, false, if on { col } else { rgba(150, 165, 190, 0.24) });
        }
    } else if c.context_hud {
        let rpm = format!("{:.0} RPM", d.rpm);
        centred(p, cx, cy - r * 0.52, &rpm, st(Stack::HudSans, 650, (r * 0.105).max(9.0)).tracking(0.06), dim(PALE));
    }

    let k = (1.0 - gear_age as f32 / GEAR_S as f32).clamp(0.0, 1.0);
    if c.context_hud {
        readout(p, cx, cy, r, speed, mph, gear, k, ink);
    } else {
        // the speed, large, heavy and leaning; the unit small under it
        let big = st(Stack::HudDisplay, 830, r * 0.60).stretch(76);
        figures(p, cx, cy + r * 0.185, speed, big, ink);
        let us = st(Stack::HudSans, 700, (r * 0.100).max(10.0)).tracking(0.16);
        centred(p, cx, cy + r * 0.310, if mph { "MPH" } else { "KM/H" }, us, dim(PALE));

        // the gear in a cut key: on the frame it changes it jumps larger and flashes copper
        let gy = cy + r * 0.600;
        let snap = 1.0 + 0.22 * k;
        let (hw, hh, cut) = (r * 0.160 * snap, r * 0.180 * snap, r * 0.065 * snap);
        let key = [[cx - hw + cut, gy - hh], [cx + hw, gy - hh], [cx + hw, gy + hh - cut], [cx + hw - cut, gy + hh], [cx - hw, gy + hh], [cx - hw, gy - hh + cut]];
        p.outline(&key, lerp_c(rgba(235, 242, 252, 0.13), amber.alpha(0.95), k));
        p.polyline(&key, 1.3, true, lerp_c(rgba(210, 222, 240, 0.60), amber, k));
        let gs = st(Stack::HudDisplay, 850, r * 0.37 * snap).stretch(90);
        let gc = dim(gear_ink(k, d.reverse));
        leaning(p, cx, gy + r * 0.130 * snap, gear, gs, gc, if k > 0.6 { 0.0 } else { 0.6 });
    }

    let gy = cy + r * if c.context_hud { 0.51 } else { 0.60 };
    let offset = if c.context_hud { 0.56 } else { 0.305 };
    // one row beside the gear: head lamps, left, right, engine
    let flash = d.lamps & lamp::FLASH != 0;
    for (bit, dir) in [(lamp::LEFT, -1.0f32), (lamp::RIGHT, 1.0)] {
        let col = if d.lamps & bit != 0 && flash { GREEN } else { IVORY.alpha(0.22) };
        if !c.context_hud || (d.lamps & bit != 0 && flash) {
            turn_arrow(p, cx + dir * r * offset, gy, r * 0.078, dir, col);
        }
    }
    let (outer, lamp_y) = if c.context_hud { (0.55, cy - r * 0.455) } else { (0.465, gy) };
    let beam = match d.lamps {
        l if l & lamp::HIGH != 0 => Some((BLUE, 0.0)),
        l if l & (lamp::LOW | lamp::SIDE) != 0 => Some((GREEN, 0.35)),
        _ => None,
    };
    if let Some((col, slant)) = beam {
        beam_sign(p, cx - r * outer, lamp_y - r * 0.02, r * 0.062, slant, col);
    }
    if engine {
        let e = r * 0.110;
        engine_icon(p, cx + r * outer - e * 0.76, lamp_y - e * 0.55, e, AMBER);
    }

    pedals(p, cx, cy, r, throttle, d.brake, ink, coral);
}

/// The handbrake and slip warnings keep their position with or without the dial.
pub(super) fn tyre_warning(p: &mut Painter, c: &Ctx, d: &DriveHud, ex: f32, ey: f32) {
    let r = size(c.vp) * 0.5;
    let cx = c.vp.w - ex - r;
    let fy = c.vp.h - ey - r * 0.138;
    let night = lit_by(c.hud.hour).max(NIGHT_LEAST);
    if d.handbrake {
        let coral = dimmed(ds::CAUTION, night);
        p.ellipse(cx, fy, r * 0.068, r * 0.068, 1.6, coral);
        let s = st(Stack::HudSans, 850, (r * 0.095).max(8.0));
        let w = p.text_width("P", s);
        p.text(cx - w * 0.5, fy + r * 0.034, "P", s, coral);
    } else if d.slip {
        leaning(p, cx, fy + r * 0.036, "SLIP", st(Stack::HudSans, 850, (r * 0.108).max(9.0)), dimmed(AMBER, night), 0.6);
    }
}

/// The least the night leaves of the dial's light inks.
const NIGHT_LEAST: f32 = 0.86;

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

/// Keep the whole marker on the map, including at a rounded corner.
fn marker_bounds(map: Rect, radius: f32, inset: f32) -> (Rect, f32) {
    (map.inset(inset, inset, inset, inset), (radius - inset).max(0.0))
}

fn header_line(s: f32) -> f32 {
    (s * 0.15).round()
}

/// The map stays at the free-driving position. Extra rows grow away from its top edge.
fn header_layout(vp: Viewport, ex: f32, ey: f32, labels: bool, bars: bool) -> (Rect, Rect, Rect) {
    let s = size(vp);
    let bottom = vp.h - ey;
    let map = map_rect(ex, bottom - corner(vp) - map_side(vp), s);
    let line = if labels { header_line(s) } else { 0.0 };
    let status = if bars { (s * 0.09).round() } else { 0.0 };
    let strip = Rect::new(ex, map.y - line - status, map.w, line + status);
    let panel = Rect::new(ex, strip.y, map.w, bottom - strip.y);
    (panel, map, strip)
}

/// The street and next turn share one line. On foot the route keeps its existing footer.
#[allow(clippy::too_many_arguments)]
pub(super) fn map(p: &mut Painter, c: &mut Ctx, speed_kph: f32, place: &str, mph: bool, shown: f32, ex: f32, ey: f32) {
    let hs = c.hud;
    let walking = c.context_hud && matches!(hs.mode, HudMode::OnFoot);
    let s = size(c.vp);
    let wide = width(s);
    let radius = corner(c.vp);
    let has_bars = hs.health < 0.999 || hs.armour > 0.0;
    let header = c.car_map_header && matches!(hs.mode, HudMode::Drive { .. });
    let route = c.route.filter(|_| c.destination.is_some());
    let labels = !place.is_empty() || route.is_some();
    let (panel, mr, strip) = if header {
        header_layout(c.vp, ex, ey, labels, has_bars)
    } else {
        let footer = if c.context_hud && c.destination.is_none() {
            if has_bars { (s * 0.10).round() } else { radius }
        } else {
            strip_h(s)
        };
        let h = map_side(c.vp) + footer;
        let panel = Rect::new(ex, c.vp.h - ey - h, wide, h);
        let mr = map_rect(ex, panel.y, s);
        (panel, mr, Rect::new(ex, mr.bottom(), wide, footer))
    };
    let x = panel.x;
    let ink = p.opacity;
    let dim = lit_by(hs.hour);
    let shift = mr.h * LOW;
    p.opacity = shown;
    if c.context_hud && !walking {
        p.shadow(panel, radius, s * 0.015, s * 0.035, rgba(0, 0, 0, 0.42));
    }
    let surface = rgba(PLAIN.0, PLAIN.1, PLAIN.2, PLAIN.3);
    let map_radius = if header && strip.h > 0.0 {
        // Extend the rounded top under the map so the join is square.
        p.rrect(Rect::new(x, strip.y, wide, strip.h + radius), radius, surface);
        0.0
    } else {
        radius
    };
    match c.map.as_ref() {
        Some(m) => p.radar_solid(mr, map_radius, m.hud_image, shift, dim),
        None => p.rrect(mr, map_radius, surface),
    }
    foot_plate(p, Rect::new(x, mr.bottom(), wide, panel.bottom() - mr.bottom()), radius, surface);
    p.opacity = ink;

    // the camera's middle, and the car where that camera has it
    let (mid, z) = ([mr.x + mr.w * 0.5, mr.y + mr.h * 0.5 + shift], zoom(speed_kph));
    let below = (hud::CAM_HEIGHT_M / hud::CAM_BACK_M).atan() - hud::CAM_PITCH_DEG.to_radians();
    let car_at = [mid[0], mid[1] + hud::FOCAL_RATIO * mr.h * below.tan()];
    if let Some(route) = route {
        let line = minimap_points(&route.points, mid, mr.h, z, hs.player, hs.heading);
        let w = s * if c.context_hud { 0.030 } else { 0.046 };
        for run in runs(&line, mr.inset(3.0, 3.0, 3.0, 0.0)) {
            let run = rounded(run, w * 3.2);
            // the way, crisp in its dark edge
            stripe(p, &run, w + 3.5, WAY_DARK);
            stripe(p, &run, w, dimmed(WAY, dim.max(0.90)));
        }
    }

    let k = s * 0.052;
    let car = |g: f32| [[0.0, -1.0 - g], [0.76 + g, 0.80 + g], [0.0, 0.38 + g * 0.8], [-0.76 - g, 0.80 + g]].map(|q| [car_at[0] + q[0] * k, car_at[1] + q[1] * k]);
    if walking {
        arrow(p, car_at[0], car_at[1], 0.0, k, IVORY, rgba(5, 9, 15, 0.95));
    } else {
        p.outline(&car(0.26), rgba(5, 9, 15, 0.95));
        p.outline(&car(0.0), dimmed(theme::hex(0xffffff), dim.max(0.86)));
    }

    // north rides the panel's edge line (under the map, the strip's line)
    let nr = (s * 0.043).max(7.5);
    let turned = -hs.heading;
    let (edge, round) = marker_bounds(mr, radius, if c.context_hud || header { nr + 2.0 } else { 0.0 });
    let north = on_round(mid, edge, round, turned);
    // the marked place: on the ground when it is in sight, else pinned to the same edge toward
    // it, giving way to north
    if let Some(to) = c.destination {
        let gr = s * 0.040;
        let room = mr.inset(gr + 3.0, gr + 3.0, gr + 3.0, gr + 3.0);
        let seen = minimap_points(&[to], mid, mr.h, z, hs.player, hs.heading)[0].filter(|q| room.contains(*q));
        let a = (to[0] - hs.player[0]).atan2(hs.player[1] - to[1]) - hs.heading;
        let [gx, gy] = seen.unwrap_or_else(|| beside(mid, edge, round, a, north, gr + nr + 2.0));
        for (q, col) in [(1.0, WAY_DARK), (0.84, dimmed(IVORY, dim.max(0.86))), (0.58, dimmed(WAY, dim))] {
            p.ellipse(gx, gy, gr * q, gr * q, 0.0, col);
        }
    }
    p.ellipse(north[0], north[1], nr, nr, 0.0, rgba(PLAIN.0, PLAIN.1, PLAIN.2, 1.0));
    p.ellipse(north[0], north[1], nr, nr, 1.4, dimmed(rgba(255, 255, 255, 0.85), dim));
    centred(p, north[0], north[1], "N", st(Stack::HudSans, 700, (nr * 1.25).max(9.0)), ds::ACCENT_BRIGHT);
    // one thin dark line round the whole panel
    p.rrect_stroke(panel, radius, 1.2, rgba(0, 0, 0, 0.65));

    // the strip's words
    let pad = (s * 0.062).round();
    let bar_h = (s * 0.030).round().max(5.0);
    let bars_bottom = strip.bottom() - if header && labels { header_line(s) } else { 0.0 };
    let bar_y = bars_bottom - bar_h - (s * 0.022).round().max(3.0);
    let (ty, ts) = if header {
        (strip.bottom() - header_line(s) * 0.5, st(Stack::HudSans, 500, (s * 0.060).round().max(12.0)))
    } else {
        let mid = if c.context_hud && !has_bars { strip.y + strip.h * 0.5 } else { (strip.y + bar_y) * 0.5 + 0.5 };
        (mid, st(Stack::HudSans, 600, (s * 0.064).max(12.0)))
    };
    let t = ts.size;
    // the next turn, right
    let mut right = x + wide - pad;
    if let Some(route) = route {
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
    if c.context_hud && !header && let Some(to) = c.destination {
        let distance = c.route.map_or_else(
            || (to[0] - hs.player[0]).hypot(to[1] - hs.player[1]),
            |route| route.left_m(hs.player),
        );
        let (value, unit) = say(distance, mph);
        let text = format!("{value} {unit} left");
        if p.text_width(&text, ts) <= right - x - pad {
            let b = p.text.baseline(ts, ty - t * 0.55, 1.1);
            p.text_shadowed(x + pad, b, &text, ts, IVORY, 0.5);
        }
    } else if (header || !c.context_hud) && !place.is_empty() {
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
    // Health on the left of the strip, armour on the right, each with its sign (a cross,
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
    fn the_shift_lights_stay_away_until_near_the_red_line_then_fill_to_the_shift() {
        assert_eq!(shift_lights(3000.0, 6000.0), None);
        assert_eq!(shift_lights(4300.0, 6000.0), Some(0), "the dark sockets first");
        let mut before = 0;
        for rpm in (4200..5820).step_by(20) {
            let n = shift_lights(rpm as f32, 6000.0).unwrap();
            assert!(n >= before && n < SHIFT_LIGHTS, "{rpm}: {n}");
            before = n;
        }
        assert_eq!(before, SHIFT_LIGHTS - 1);
        assert_eq!(shift_lights(5830.0, 6000.0), Some(SHIFT_LIGHTS));
    }

    #[test]
    fn the_peak_marker_lingers_then_falls_to_the_revs() {
        assert_eq!(peak(6000.0, 0.5, 2000.0), 6000.0);
        let falling = peak(6000.0, 1.5, 2000.0);
        assert!(falling < 6000.0 && falling > 2000.0, "{falling}");
        assert_eq!(peak(6000.0, 9.0, 2000.0), 2000.0);
        assert_eq!(peak(3000.0, 0.1, 4000.0), 4000.0);
    }

    #[test]
    fn the_speed_keeps_three_cells_and_ghosts_its_leading_zeros() {
        assert_eq!(speed_cells(0), (*b"000", 2));
        assert_eq!(speed_cells(36), (*b"036", 1));
        assert_eq!(speed_cells(104), (*b"104", 0));
        assert_eq!(speed_cells(4000), (*b"999", 0));
    }

    #[test]
    fn walking_map_keeps_the_entire_marker_inside_at_every_heading() {
        let map = map_rect(0.0, 0.0, 238.0);
        let mid = [map.w * 0.5, map.h * 0.56];
        let (edge, round) = marker_bounds(map, 5.0, 12.0);
        for degrees in 0..360 {
            let point = on_round(mid, edge, round, (degrees as f32).to_radians());
            assert!(map.inset(11.0, 11.0, 11.0, 11.0).contains(point));
        }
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
                // by day and dimmed for the night
                for night in [1.0, NIGHT_LEAST] {
                    let got = ratio(lum(dimmed(ink, night)), relative_luminance(under_ink(bg, more)));
                    assert!(got >= 4.5, "{name} at {night} over {bg}: {got:.2}");
                }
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
