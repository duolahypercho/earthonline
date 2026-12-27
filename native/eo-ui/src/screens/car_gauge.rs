//! (`--car-hud`) The driver's two round instruments, our own design: bottom left a map that turns
//! with the car, its health and armour in the rim; bottom right the revs as a ring round the
//! speed, with the gear and the lamps in the ring's opening. Every edge is drawn by the
//! interface's own smooth shapes (`arc`, `ellipse`, `convex`), so nothing steps at any size.

use super::*;
use crate::{DriveHud, lamp};

/// The rev ring opens downward: from 8 o'clock over the top to 4 o'clock.
const START: f32 = -TAU / 3.0;
const SWEEP: f32 = TAU * 2.0 / 3.0;
const IVORY: Color = theme::hex(0xf8f6f1);
const GREEN: Color = theme::hex(0x46e07a);
const BLUE: Color = theme::hex(0x6f9bff);
/// The marked way: a deep blue in a pale edge, clear of the map's own blue.
const WAY: Color = theme::hex(0x1f6bff);
pub(super) const AMBER: Color = theme::hex(0xffa31a);
/// The map inside its rim, of the instrument's radius.
const GLASS: f32 = 0.93;
/// The map's colours are the calm ones of the map on foot; a driver has a glance for them.
const MAP_GAIN: f32 = 1.55;

/// An instrument's diameter.
pub(super) fn size(vp: Viewport) -> f32 {
    Len::Clamp(theme::px(168.0), theme::vw(12.6), theme::px(340.0)).px(vp, 16.0).min(vp.h * 0.27).round()
}

/// How much further the map looks than on foot: the next two crossings at rest, and at
/// 110 km/h as far as its picture allows.
pub(super) fn zoom(speed_kph: f32) -> f32 {
    let t = ((speed_kph - 25.0) / 85.0).clamp(0.0, 1.0);
    1.3 + 0.55 * t * t * (3.0 - 2.0 * t)
}

/// The driving map's plate height, for the ground's projection (`radar` in ui.wgsl).
pub(super) fn map_side(vp: Viewport) -> f32 {
    size(vp) * GLASS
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

/// The ring's outer radius, of the instrument's: inside the dark glass, with a margin.
const RING: f32 = 0.935;

fn at(cx: f32, cy: f32, r: f32, a: f32) -> [f32; 2] {
    [cx + a.sin() * r, cy - a.cos() * r]
}

/// A mark across the ring at angle `a`, from radius `r0` to `r1`, `w` wide.
#[allow(clippy::too_many_arguments)]
fn mark(p: &mut Painter, cx: f32, cy: f32, r0: f32, r1: f32, a: f32, w: f32, col: Color) {
    let sweep = w / (0.5 * (r0 + r1));
    p.arc(cx, cy, r1, r0, a - sweep * 0.5, sweep, false, col);
}

/// The dark, soft-edged ground that keeps an instrument readable over a bright street.
fn shade(p: &mut Painter, cx: f32, cy: f32, r: f32) {
    let k = |a: f32| rgba(5, 8, 13, a);
    p.radial(cx, cy, r * 1.22, r * 1.22, &[(0.0, k(0.62)), (0.55, k(0.58)), (0.80, k(0.44)), (0.90, k(0.18)), (1.0, k(0.0))]);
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

/// The revs, speed, gear and lamps. `gear_age` is the time since the gear changed, s.
#[allow(clippy::too_many_arguments)]
pub(super) fn dial(p: &mut Painter, c: &mut Ctx, d: &DriveHud, speed: i32, mph: bool, gear: &str, gear_age: f64, engine: bool, ex: f32, ey: f32) {
    let r = size(c.vp) * 0.5;
    let (cx, cy) = (c.vp.w - ex - r, c.vp.h - ey - r);
    shade(p, cx, cy, r);
    // the same dark glass and pale rim as the map: the car's lit screen and pale trim lie
    // behind it, and its thin parts were lost on them
    p.ellipse(cx, cy, r, r, 0.0, rgba(8, 12, 18, 0.80));
    p.ellipse(cx, cy, r, r, r * 0.012, rgba(255, 255, 255, 0.34));

    let red = d.redline_rpm.max(1000.0);
    let full = full_scale(d, red);
    let (now, red_a) = (ring_angle(d.rpm, full), ring_angle(red, full));
    let end = START + SWEEP;
    let hot = ring_colour(d.rpm, red);
    // the track, and the red band under it
    let k = r * RING;
    p.arc(cx, cy, k, k * 0.925, START, red_a - START, false, rgba(226, 232, 240, 0.28));
    p.arc(cx, cy, k, k * 0.925, red_a, end - red_a, false, ds::CAUTION.alpha(0.34));
    p.arc(cx, cy, k * 0.907, k * 0.885, red_a, end - red_a, false, ds::CAUTION);
    // the revs: a glow, the band, and a bright tip that leads it, dark-edged so that it stands
    // clear of the pale band
    if d.rpm > 0.0 {
        p.arc(cx, cy, k * 1.035, k * 0.890, START, now - START, false, hot.alpha(0.13));
        p.arc(cx, cy, k, k * 0.925, START, now - START, false, hot.alpha(0.96));
        mark(p, cx, cy, k * 0.80, k * 1.035, now, k * 0.060, rgba(4, 6, 10, 0.80));
        mark(p, cx, cy, k * 0.815, k * 1.025, now, k * 0.032, theme::hex(0xffffff));
    }
    // a mark each thousand with its figure, a short one between
    let ns = st(Stack::HudSans, 700, k * 0.130);
    const N: [&str; 13] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"];
    for half in 0..=(full / 500.0) as usize {
        let v = half as f32 * 500.0;
        let a = ring_angle(v, full);
        let past = d.rpm >= v;
        let col = if v >= red { ds::CAUTION } else { IVORY.alpha(if past { 1.0 } else { 0.80 }) };
        if half % 2 == 1 {
            mark(p, cx, cy, k * 0.855, k * 0.895, a, k * 0.016, col);
            continue;
        }
        mark(p, cx, cy, k * 0.825, k * 0.895, a, k * 0.024, col);
        let [x, y] = at(cx, cy, k * 0.715, a);
        centred(p, x, y, N[(half / 2).min(N.len() - 1)], ns, col);
    }

    // the speed
    let big = st(Stack::HudDisplay, 700, r * 0.62).stretch(84);
    c.fmt.clear();
    let _ = write!(c.fmt, "{speed}");
    let value = std::mem::take(c.fmt);
    digits(p, cx, cy + r * 0.165, &value, big, IVORY);
    *c.fmt = value;
    let us = st(Stack::HudSans, 600, r * 0.120).tracking(0.14);
    centred(p, cx, cy + r * 0.335, if mph { "MPH" } else { "KM/H" }, us, rgba(212, 222, 234, 0.95));

    // the gear in the opening: it flashes copper on the frame it changes
    let k = (1.0 - gear_age as f32 / GEAR_S as f32).clamp(0.0, 1.0);
    let (gy, side) = (cy + r * 0.69, r * (0.36 + 0.05 * k));
    let g = Rect::new(cx - side * 0.5, gy - side * 0.5, side, side);
    p.rrect(g, side * 0.28, lerp_c(rgba(255, 255, 255, 0.12), ds::ACCENT_BRIGHT.alpha(0.95), k));
    p.rrect_stroke(g, side * 0.28, 1.4, lerp_c(rgba(255, 255, 255, 0.50), ds::ACCENT_BRIGHT, k));
    let ink = gear_ink(k, d.reverse);
    centred(p, cx, gy, gear, st(Stack::HudDisplay, 700, side * 0.66), ink);

    // the indicators beside it, flashing with the car's own lamps
    let flash = d.lamps & lamp::FLASH != 0;
    for (bit, dir) in [(lamp::LEFT, -1.0f32), (lamp::RIGHT, 1.0)] {
        let col = if d.lamps & bit != 0 && flash { GREEN } else { IVORY.alpha(0.20) };
        turn_arrow(p, cx + dir * r * 0.40, gy, r * 0.105, dir, col);
    }
    // the head lamps and the engine, only while they have something to say
    let beam = match d.lamps {
        l if l & lamp::HIGH != 0 => Some((BLUE, 0.0)),
        l if l & (lamp::LOW | lamp::SIDE) != 0 => Some((GREEN, 0.35)),
        _ => None,
    };
    if let Some((col, slant)) = beam {
        beam_sign(p, cx - r * 0.60, cy + r * SIGN_Y, r * 0.075, slant, col);
    }
    if engine {
        engine_icon(p, cx + r * 0.60 - r * 0.10, cy + r * (SIGN_Y - 0.055), r * 0.130, AMBER);
    }
}

/// Where the head lamps' and the engine's signs stand: on the glass, over the indicators and
/// under the ring's ends.
const SIGN_Y: f32 = 0.505;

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

/// The part of `a`-`b` inside the circle `r` round `m`.
pub(super) fn inside(a: [f32; 2], b: [f32; 2], m: [f32; 2], r: f32) -> Option<([f32; 2], [f32; 2])> {
    let (d, f) = ([b[0] - a[0], b[1] - a[1]], [a[0] - m[0], a[1] - m[1]]);
    let (qa, qb, qc) = (d[0] * d[0] + d[1] * d[1], f[0] * d[0] + f[1] * d[1], f[0] * f[0] + f[1] * f[1] - r * r);
    if qa < 1e-6 {
        return None;
    }
    let disc = qb * qb - qa * qc;
    if disc <= 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let (t0, t1) = (((-qb - s) / qa).max(0.0), ((-qb + s) / qa).min(1.0));
    let on = |t: f32| [a[0] + d[0] * t, a[1] + d[1] * t];
    (t1 > t0).then(|| (on(t0), on(t1)))
}

/// The map: the streets round the car, the marked way, north, the place, and the driver's
/// health and armour in the rim. `place` is the street's name.
pub(super) fn map(p: &mut Painter, c: &mut Ctx, speed_kph: f32, place: &str, ex: f32, ey: f32) {
    let hs = c.hud;
    let r = size(c.vp) * 0.5;
    let (cx, cy) = (ex + r, c.vp.h - ey - r);
    let glass = r * GLASS;
    shade(p, cx, cy, r);
    p.ellipse(cx, cy, r, r, 0.0, rgba(8, 12, 18, 0.80));
    if let Some(m) = c.map.as_ref() {
        p.radar(Rect::new(cx - glass, cy - glass, glass * 2.0, glass * 2.0), glass, m.hud_image, MAP_GAIN);
    }

    let (mid, side, z) = ([cx, cy], glass * 2.0, zoom(speed_kph));
    if let Some(route) = c.route {
        let line = minimap_points(&route.points, mid, side, z, hs.player, hs.heading);
        for (w, col) in [(r * 0.092, theme::hex(0x0a1c3c)), (r * 0.070, IVORY), (r * 0.046, WAY)] {
            for s in line.windows(2) {
                let (Some(a), Some(b)) = (s[0], s[1]) else { continue };
                let Some((a, b)) = inside(a, b, mid, glass - w * 0.5) else { continue };
                p.line(a, b, w, col);
                p.ellipse(b[0], b[1], w * 0.5, w * 0.5, 0.0, col);
            }
        }
    }
    // the ground falls into the dark toward the rim
    let k = |a: f32| rgba(5, 8, 13, a);
    p.radial(cx, cy, glass, glass, &[(0.0, k(0.0)), (0.70, k(0.0)), (0.90, k(0.30)), (1.0, k(0.62))]);

    // the car, where the map's own camera has it
    let below = (hud::CAM_HEIGHT_M / hud::CAM_BACK_M).atan() - hud::CAM_PITCH_DEG.to_radians();
    let my = cy + hud::FOCAL_RATIO * side * below.tan();
    p.cone_gradient(cx, my, 0.0, 0.52, r * 0.62, IVORY.alpha(0.34));
    let k = r * 0.105;
    let car = |g: f32| [[0.0, -1.0 - g], [0.76 + g, 0.80 + g], [0.0, 0.38 + g * 0.8], [-0.76 - g, 0.80 + g]].map(|q| [cx + q[0] * k, my + q[1] * k]);
    p.outline(&car(0.22), rgba(6, 10, 16, 0.88));
    p.outline(&car(0.0), theme::hex(0xfffdf8));

    // the marked place: on the ground when it is in sight, else on the rim toward it
    if let Some(to) = c.destination {
        let seen = minimap_points(&[to], mid, side, z, hs.player, hs.heading)[0].filter(|q| (q[0] - cx).hypot(q[1] - cy) < glass * 0.92);
        let a = (to[0] - hs.player[0]).atan2(hs.player[1] - to[1]) - hs.heading;
        let [x, y] = seen.unwrap_or_else(|| at(cx, cy, glass * 0.92, a));
        for (q, col) in [(0.092, theme::hex(0x0a1c3c)), (0.078, IVORY), (0.060, WAY), (0.026, IVORY)] {
            p.ellipse(x, y, r * q, r * q, 0.0, col);
        }
    }

    // the rim: health on its left, armour on its right, each only while it says something
    p.ellipse(cx, cy, r, r, r * 0.012, rgba(255, 255, 255, 0.34));
    let (from, over) = (-TAU * 0.42, TAU * 0.34);
    let (r1, r0) = (r * 0.982, r * 0.944);
    if hs.health < 0.999 {
        let col = if hs.health < 0.25 { ds::CAUTION } else { theme::hex(0x63d6aa) };
        p.arc(cx, cy, r1, r0, from, over, true, rgba(226, 232, 240, 0.16));
        p.arc(cx, cy, r1, r0, from, over * hs.health.clamp(0.0, 1.0), true, col);
    }
    if hs.armour > 0.0 {
        let fill = over * hs.armour.clamp(0.0, 1.0);
        p.arc(cx, cy, r1, r0, -from - over, over, true, rgba(226, 232, 240, 0.16));
        p.arc(cx, cy, r1, r0, -from - fill, fill, true, ds::ARMOUR);
    }

    // north, on the rim; at the foot it steps in over the street's name
    let foot = ((-(-hs.heading).cos() - 0.80) / 0.12).clamp(0.0, 1.0);
    let [nx, ny] = at(cx, cy, r * (0.965 - 0.245 * foot * foot * (3.0 - 2.0 * foot)), -hs.heading);
    p.ellipse(nx, ny, r * 0.098, r * 0.098, 0.0, rgba(8, 12, 18, 0.94));
    p.ellipse(nx, ny, r * 0.098, r * 0.098, r * 0.012, rgba(255, 255, 255, 0.34));
    centred(p, nx, ny, "N", st(Stack::HudSans, 700, r * 0.120), ds::ACCENT_BRIGHT);

    // the street's name on a tab over the rim's foot
    if !place.is_empty() {
        let name = crate::nav::short(place);
        let mut s = st(Stack::HudSans, 600, r * 0.150);
        let w = p.text_width(&name, s);
        s.size *= (r * 1.55 / w.max(1.0)).min(1.0);
        let (w, h) = (p.text_width(&name, s) + r * 0.22, r * 0.250);
        let y = cy + r * 0.955;
        let tab = Rect::new(cx - w * 0.5, y - h * 0.5, w, h);
        p.rrect(tab, h * 0.5, rgba(8, 12, 18, 0.92));
        p.rrect_stroke(tab, h * 0.5, 1.0, rgba(255, 255, 255, 0.22));
        centred(p, cx, y, &name, s, IVORY);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_runs_from_eight_to_four_oclock_and_never_past_its_end() {
        assert!((ring_angle(0.0, 7000.0).to_degrees() + 120.0).abs() < 1e-3);
        assert!(ring_angle(3500.0, 7000.0).abs() < 1e-5, "half the revs stand at the top");
        assert!((ring_angle(9000.0, 7000.0).to_degrees() - 120.0).abs() < 1e-3);
        assert_eq!(ring_colour(1500.0, 6400.0), IVORY);
        assert_eq!(ring_colour(6400.0, 6400.0), ds::CAUTION);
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
    fn a_way_across_the_round_map_ends_at_its_glass() {
        let (a, b) = inside([-50.0, 0.0], [50.0, 0.0], [0.0, 0.0], 10.0).unwrap();
        assert!((a[0] + 10.0).abs() < 1e-4 && (b[0] - 10.0).abs() < 1e-4);
        assert_eq!(inside([-1.0, 0.0], [1.0, 0.0], [0.0, 0.0], 10.0), Some(([-1.0, 0.0], [1.0, 0.0])), "all inside stays whole");
        assert!(inside([-50.0, 20.0], [50.0, 20.0], [0.0, 0.0], 10.0).is_none());
        assert!(inside([20.0, 0.0], [50.0, 0.0], [0.0, 0.0], 10.0).is_none(), "past the circle, not through it");
    }

    #[test]
    fn the_map_looks_further_at_speed_and_stays_on_its_picture() {
        assert!(zoom(60.0) > zoom(40.0) && zoom(300.0) == zoom(110.0));
        // the furthest ground the glass shows, against the picture round the car between redraws
        let (s, c) = hud::CAM_PITCH_DEG.to_radians().sin_cos();
        let b = -0.5 / hud::FOCAL_RATIO;
        let ahead = zoom(300.0) * (hud::CAM_HEIGHT_M / (s + b * c) * (c - b * s) - hud::CAM_BACK_M);
        let picture = crate::HUD_MAP_SIZE as f32 / crate::HUD_MAP_S * 0.5 - crate::HUD_MAP_RECENTRE_DRIVE_M;
        assert!(ahead < picture, "{ahead} m ahead, {picture} m of map");
    }

    #[test]
    fn the_instruments_fit_every_window() {
        for (w, h) in [(1280.0, 720.0), (1920.0, 1080.0), (3440.0, 1440.0), (3840.0, 2160.0), (1024.0, 768.0)] {
            let s = size(Viewport { w, h });
            assert!(s >= 160.0 && s <= h * 0.28 && s * 2.0 < w * 0.45, "{w}x{h}: {s}");
        }
    }
}
