//! (`--car-hud`) The HUD while driving: the round map and the rev dial (car_gauge.rs) in the two
//! lower corners, behind the wheel and from outside, with wanted stars, prompts, the next turn
//! and, from outside, the clock. "Minimal" keeps speed, gear and prompts, and behind the wheel
//! only what the car's own dials cannot show; "off" draws nothing (handled by the caller). A part
//! that has not changed fades back, and returns on the frame it changes.

use super::*;
use crate::DriveHud;
use crate::route::{Turn, say};

/// A part stays at full for `hold` seconds after it changed, then goes to `floor` over `over`.
pub(super) fn fade(since: f64, hold: f64, over: f64, floor: f32) -> f32 {
    let k = ((since - hold) / over).clamp(0.0, 1.0) as f32;
    1.0 - k * (1.0 - floor)
}

/// How far the instruments are in, `dt` seconds after they were in by `was`.
pub(super) fn veil(was: f32, dt: f64, away: bool) -> f32 {
    let dt = dt.clamp(0.0, 0.1) as f32;
    if away { (was - dt / 0.25).max(0.0) } else { (was + dt / 0.45).min(1.0) }
}

/// Which parts a view draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Parts {
    pub speed_and_gear: bool,
    pub revs: bool,
    pub map: bool,
    pub clock: bool,
    /// The street line: when true it stays dim after a change, else it goes away.
    pub street_stays: bool,
}

/// `full` is the HUD visibility "full" (else "minimal").
pub(super) fn parts(full: bool, first_person: bool, dials: bool) -> Parts {
    if !full {
        // a car with no speedometer of its own still tells its speed
        return Parts { speed_and_gear: !first_person || !dials, ..Parts::default() };
    }
    Parts { speed_and_gear: true, revs: true, map: true, clock: !first_person, street_stays: !first_person }
}

/// Above every car's idle (700 to 780 rpm, `idle_rpm` and `own_idle_rpm` in vehicles.json): the
/// driver is on the gas.
const ON_THE_GAS_RPM: f32 = 950.0;

/// The gear as shown: R, P while the car stands with its engine idling, else 1, 2, ... (a car held
/// against something with the gas down is in gear).
pub(super) fn gear_label(d: &DriveHud, shown: i32) -> &'static str {
    const N: [&str; 10] = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
    if d.reverse {
        "R"
    } else if shown == 0 && d.rpm < ON_THE_GAS_RPM {
        "P"
    } else {
        N[(d.gear as usize).min(N.len() - 1)]
    }
}

/// The rev bar's full scale: a whole thousand above the red line.
pub(super) fn rev_full(redline_rpm: f32) -> f32 {
    (redline_rpm * 1.12 / 1000.0).ceil().max(1.0) * 1000.0
}

/// The compass point of a heading (0 north, positive east).
pub(super) fn cardinal(heading: f32) -> &'static str {
    const C: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    C[((heading.to_degrees().rem_euclid(360.0) + 22.5) / 45.0) as usize % 8]
}

/// How far a corner instrument falls back once it has nothing new: never while the car moves
/// (a steady speed is still what the driver looks for), to `parked` while it stands.
pub(super) fn rest(speed: i32, parked: f32) -> f32 {
    if speed > 0 { 1.0 } else { parked }
}

/// The small plate of the minimal HUD: its width, and its height.
fn plate_w(c: &Ctx) -> f32 {
    c.len(Len::Clamp(theme::px(260.0), theme::vw(17.0), theme::px(460.0)))
}
fn plate_h(w: f32) -> f32 {
    w * 0.36
}

/// A street is announced once its name has held this long (the nearest road flickers between
/// two names at a junction).
const SETTLE_S: f64 = 1.2;
const HOLD_S: f64 = 4.0;
const OVER_S: f64 = 0.8;

pub(super) fn draw(p: &mut Painter, c: &mut Ctx, d: DriveHud, speed_kph: f32, street: &str) {
    let pl = &c.settings.player;
    // "minimal" set by `--play-hud` for walking is not the driver's choice
    let full = pl.hud_visibility != "minimal" || !c.hud_picked;
    let (compass, minimap, mph) = (!c.context_hud && pl.show_compass, c.minimap, pl.speed_mph);
    let mut show = parts(full, d.first_person, d.dials);
    show.map |= c.context_hud;
    show.clock &= !c.context_hud;
    let (ex, ey) = edges(c.vp);
    let now = c.now;
    let speed = (speed_kph * if mph { 0.621371 } else { 1.0 }).max(0.0).round() as i32;

    // What changed since the last frame. Getting in counts as a change of everything.
    let key = (speed, d.gear, d.reverse, d.first_person);
    let fresh = !c.mem.car.seen;
    c.mem.car.seen = true;
    if fresh || c.mem.car.cluster != key {
        c.mem.car.cluster = key;
        c.mem.car.cluster_at = now;
    }
    if fresh || c.mem.car.gear != (d.gear, d.reverse) {
        c.mem.car.gear = (d.gear, d.reverse);
        c.mem.car.gear_at = if fresh { f64::NEG_INFINITY } else { now };
    }
    let gear_age = now - c.mem.car.gear_at;
    // the instruments come in when the driver sits and leave as they get out
    let shown = if fresh { 0.0 } else { veil(c.mem.car.shown, now - c.mem.car.shown_at, d.away) };
    (c.mem.car.shown, c.mem.car.shown_at) = (shown, now);
    // the street's name alone: a district's edge is no news to a driver
    let name = street.split(" \u{b7} ").next().unwrap_or(street);
    if fresh || c.context_hud {
        c.mem.car.street.clear();
        c.mem.car.street.push_str(name);
        c.mem.car.street_at = if c.context_hud { f64::NEG_INFINITY } else { now };
        c.mem.car.next_street.clear();
    } else if c.mem.car.street == name {
        c.mem.car.next_street.clear();
    } else if c.mem.car.next_street != name {
        c.mem.car.next_street.clear();
        c.mem.car.next_street.push_str(name);
        c.mem.car.next_street_at = now;
    } else if now - c.mem.car.next_street_at >= SETTLE_S {
        c.mem.car.street.clear();
        c.mem.car.street.push_str(name);
        c.mem.car.street_at = now;
        c.mem.car.next_street.clear();
    }
    let shown_street = c.mem.car.street.clone();
    let district = street.split(" \u{b7} ").nth(1);
    let cluster_age = now - c.mem.car.cluster_at;
    let street_age = now - c.mem.car.street_at;
    let clock_age = now - c.mem.clock_at;

    let r = &mut c.mem.readout;
    r.frames_with_radar += u64::from(show.map && minimap);
    r.compass = compass;

    // Street line, top centre, when no map carries the name.
    let map_names_it = show.map && minimap;
    c.mem.readout.frames_with_street_line += u64::from(map_names_it && !shown_street.is_empty());
    let street_a = fade(street_age, HOLD_S, OVER_S, if show.street_stays { 0.55 } else { 0.0 });
    let street = if d.first_person { shown_street.clone() } else { district.map_or(shown_street.clone(), |d| format!("{shown_street} \u{b7} {d}")) };
    let street = street.as_str();
    if compass && !map_names_it && street_a > 0.0 && !street.is_empty() {
        c.mem.readout.frames_with_street_line += 1;
        p.opacity = street_a;
        let size = c.len(Len::Clamp(theme::px(16.0), theme::vw(1.15), theme::px(26.0)));
        let s = st(Stack::HudDisplay, 600, size).tracking(0.08).upper();
        let line = if d.first_person { street.to_string() } else { format!("{} \u{b7} {street}", cardinal(c.hud.heading)) };
        let w = p.text_width(&line, s);
        let x = c.vp.w * 0.5 - w * 0.5;
        car_gauge::plate(p, Rect::new(x - size * 0.7, ey - size * 0.2, w + size * 1.4, size * 1.55), car_gauge::corner(c.vp));
        let b = p.text.baseline(s, ey, 1.15);
        p.text_shadowed(x, b, &line, s, theme::hex(0xf8f6f1), 0.92);
        p.opacity = 1.0;
    }

    // The marked way's next turn, under the street line, while no map carries it on its
    // strip: always from outside, behind the wheel only when near (the car's screen has it too).
    if let Some(route) = c.route.filter(|_| !(show.map && minimap)) {
        let (turn, metres, into) = route.next_turn(c.hud.player);
        if !d.first_person || metres < 160.0 {
            next_turn(p, c, turn, metres, into, mph, ey);
        }
    }

    // The engine lamp stays while the engine is damaged; its line shows for a moment.
    let damaged = d.lamps & ENGINE != 0;
    c.mem.car.engine_at = match (damaged, c.mem.car.engine_at) {
        (false, _) => None,
        (true, at) => Some(at.unwrap_or(now)),
    };
    let engine_age = c.mem.car.engine_at.map_or(f64::INFINITY, |at| now - at);
    if damaged {
        engine_sign(p, c, engine_age < ENGINE_LINE_S, !show.revs, ex, ey);
    }

    // A lamp sign for a moment when the driver changes a lamp, seen from outside (the dial has
    // its own).
    let lamps = d.lamps & !(ENGINE | crate::lamp::FLASH);
    if c.mem.car.lamps != lamps || fresh {
        c.mem.car.lamps = lamps;
        c.mem.car.lamps_at = if fresh { f64::NEG_INFINITY } else { now };
    }
    let lamp_age = now - c.mem.car.lamps_at;
    if !d.first_person && !show.revs {
        let a = fade(lamp_age, 3.0, OVER_S, 0.0);
        if a > 0.0 {
            p.opacity = a;
            lamp_signs(p, c, lamps, ex, ey);
            p.opacity = 1.0;
        }
    }

    // Wanted stars and, from outside, the clock, top right.
    let right = c.vp.w - ex;
    let mut ty = ey + 6.0;
    let wanted = c.hud.wanted;
    if wanted > 0 {
        let star_h = c.len(hud::STAR);
        let unit = star_h * 6.4 / 100.0;
        for i in 0..hud::WANTED_STARS {
            let cx = right - star_h * 6.4 + (10.0 + i as f32 * 20.0) * unit;
            star(p, cx, ty + star_h * 0.5 + 1.0, 6.4 * unit, 2.7 * unit, rgba(4, 6, 10, 0.65));
            star(p, cx, ty + star_h * 0.5, 6.2 * unit, 2.6 * unit, if i < wanted { ds::ACCENT_BRIGHT } else { rgba(244, 242, 237, 0.24) });
        }
        ty += star_h + 8.0;
    }
    let clock_a = fade(clock_age, HOLD_S, OVER_S, 0.55);
    if show.clock {
        p.opacity = clock_a;
        let q = (c.hud.hour * 4.0).floor() as i32;
        let (h, m) = (q / 4, (q % 4) * 15);
        let text = format!("{}:{m:02} {}", (h + 11) % 12 + 1, if h >= 12 { "PM" } else { "AM" });
        let s = st(Stack::HudDisplay, 400, c.len(Len::Clamp(theme::px(15.0), theme::vw(1.15), theme::px(21.0))));
        let w = p.text_width(&text, s);
        let b = p.text.baseline(s, ty, 1.1);
        if c.text_halo {
            PLAY_TEXT_HALO.draw(p, Rect::new(right - w, ty, w, s.size * 1.1), CLOCK_INK, c.hdr);
            c.mem.readout.frames_with_clock_halo += 1;
        }
        c.mem.readout.clock_box = [right - w, ty, w, s.size * 1.1];
        p.text_shadowed(right - w, b, &text, s, CLOCK_INK, 0.78);
        c.mem.readout.clock = text;
        p.opacity = 1.0;
    }

    // Minimap bottom left; a low health bar stands alone when the map is not drawn.
    let map_a = fade(cluster_age, 8.0, 1.5, rest(speed, 0.8)) * shown;
    if show.map && minimap {
        p.opacity = map_a;
        car_gauge::map(p, c, speed_kph, &shown_street, mph, shown, ex, ey);
        p.opacity = 1.0;
    } else if c.hud.health < 0.999 {
        let (mw, _) = hud_map_size(c.vp);
        let r = Rect::new(ex, c.vp.h - ey - 6.5, mw * 0.6, 6.5);
        p.rrect(r, 3.25, rgba(10, 14, 21, 0.58));
        let col = if c.hud.health < 0.25 { ds::CAUTION } else { theme::hex(0x63d6aa) };
        p.rrect(Rect::new(r.x, r.y, r.w * c.hud.health.clamp(0.0, 1.0), r.h), 3.25, col);
    }

    // Speed, gear and revs bottom right.
    let cluster_a = fade(cluster_age, HOLD_S, OVER_S, rest(speed, 0.75)) * shown;
    if show.speed_and_gear {
        p.opacity = cluster_a;
        if show.revs {
            // the needle follows the revs with a little weight
            let red = d.redline_rpm.max(1000.0);
            let target = car_gauge::ring_angle(d.rpm, car_gauge::full_scale(&d, red));
            let dt = now - c.mem.car.needle_at;
            let (needle, turning) = if fresh || !(0.0..0.25).contains(&dt) { (target, 0.0) } else { car_gauge::swing(c.mem.car.needle, c.mem.car.needle_v, target, dt as f32) };
            (c.mem.car.needle, c.mem.car.needle_v, c.mem.car.needle_at) = (needle, turning, now);
            // the highest revs lately stay marked for a moment, then fall back
            let peak = if fresh { d.rpm } else { car_gauge::peak(c.mem.car.peak, now - c.mem.car.peak_at, d.rpm) };
            if fresh || d.rpm >= peak {
                (c.mem.car.peak, c.mem.car.peak_at) = (d.rpm, now);
            }
            c.animating |= (needle - target).abs() > 0.002 || car_gauge::shift_now(d.rpm, red) || peak > d.rpm;
            car_gauge::dial(p, c, &d, speed, mph, gear_label(&d, speed), gear_age, damaged, needle, peak, shown, ex, ey);
        } else {
            cluster(p, c, &d, speed, mph, ex, ey);
        }
        p.opacity = 1.0;
    }

    // A fade under way needs frames though nothing else changes.
    let fading = |age: f64, hold: f64, over: f64| age < hold + over;
    if shown != if d.away { 0.0 } else { 1.0 } || !c.mem.car.next_street.is_empty() || gear_age < car_gauge::GEAR_S + 0.05 || engine_age < ENGINE_LINE_S + 0.1 || fading(lamp_age, 3.0, OVER_S) || fading(cluster_age, 8.0, 1.5) || fading(street_age, HOLD_S, OVER_S) || (show.clock && fading(clock_age, HOLD_S, OVER_S)) {
        c.animating = true;
    }
    hud_prompts(p, c, ey);
}

fn next_turn(p: &mut Painter, c: &mut Ctx, turn: Turn, metres: f32, into: &str, mph: bool, ey: f32) {
    let size = c.len(Len::Clamp(theme::px(18.0), theme::vw(1.25), theme::px(28.0)));
    let s = st(Stack::HudDisplay, 600, size).tracking(0.06).upper();
    let (value, unit) = say(metres, mph);
    let text = match turn {
        Turn::Arrive => format!("{value} {unit} \u{b7} destination"),
        _ if c.context_hud => format!("{value} {unit}"),
        _ => format!("{value} {unit} \u{b7} {}", crate::nav::short(into)),
    };
    let tw = p.text_width(&text, s);
    let (h, pad) = (size * 2.0, size * 0.7);
    let r = Rect::new(c.vp.w * 0.5 - (tw + h + pad) * 0.5, ey + size * 2.0, tw + h + pad, h);
    car_gauge::plate(p, r, car_gauge::corner(c.vp));
    car_gauge::way_arrow(p, turn, r.x + h * 0.55, r.y + h * 0.5, size * 0.55, size * 0.14, ds::ACCENT_BRIGHT);
    let b = p.text.baseline(s, r.y + (h - size * 1.15) * 0.5, 1.15);
    p.text(r.x + h, b, &text, s, theme::hex(0xf8f6f1));
}

/// The engine lamp's bit of `DriveHud::lamps`, and how long its line shows, s.
const ENGINE: u8 = 32;
const ENGINE_LINE_S: f64 = 5.0;

/// While `lamp` (no dial to carry it) the engine lamp left of the instrument plate's place, and
/// while `say` its line.
fn engine_sign(p: &mut Painter, c: &mut Ctx, say: bool, lamp: bool, ex: f32, ey: f32) {
    let size = c.len(Len::Clamp(theme::px(13.0), theme::vw(0.92), theme::px(19.0)));
    let w = plate_w(c);
    let (x, y) = (c.vp.w - ex - w - size * 2.6, c.vp.h - ey - size * 2.0);
    let amber = car_gauge::AMBER;
    if lamp {
        p.rrect(Rect::new(x, y - size * 0.3, size * 2.2, size * 1.8), size * 0.4, rgba(13, 17, 24, 0.64));
        car_gauge::engine_icon(p, x + size * 0.35, y, size, amber);
    }
    if say {
        let s = st(Stack::HudSans, 600, size).tracking(0.06).upper();
        let line = "Engine damaged \u{b7} less power";
        let tw = p.text_width(line, s);
        let r = Rect::new(c.vp.w * 0.5 - tw * 0.5 - size, c.vp.h - ey - size * 3.2, tw + size * 2.0, size * 2.0);
        p.rrect(r, size * 0.5, rgba(13, 17, 24, 0.72));
        let b = p.text.baseline(s, r.y + size * 0.4, 1.15);
        p.text(r.x + size, b, line, s, amber);
    }
}

/// Indicator arrows and the head lamps' state, over the instrument plate.
fn lamp_signs(p: &mut Painter, c: &mut Ctx, lamps: u8, ex: f32, ey: f32) {
    if lamps == 0 {
        return;
    }
    let size = c.len(Len::Clamp(theme::px(13.0), theme::vw(0.92), theme::px(19.0)));
    let w = plate_w(c);
    let (mut x, y) = (c.vp.w - ex - w, c.vp.h - ey - plate_h(w) - size * 1.4);
    let green = theme::hex(0x46e07a);
    let r = Rect::new(x, y - size * 0.3, w, size * 1.6);
    p.rrect(r, size * 0.4, rgba(13, 17, 24, 0.64));
    x += size * 0.6;
    for (bit, dir) in [(crate::lamp::LEFT, -1.0f32), (crate::lamp::RIGHT, 1.0)] {
        let (cx, cy, k) = (x + size * 0.6, y + size * 0.5, size * 0.55);
        let col = if lamps & bit != 0 { green } else { rgba(226, 232, 240, 0.16) };
        p.polygon(&[[cx + dir * k, cy], [cx, cy - k * 0.8], [cx, cy + k * 0.8]], col);
        p.rect(Rect::new(cx - if dir > 0.0 { k * 0.8 } else { 0.0 }, cy - k * 0.28, k * 0.8, k * 0.56), col);
        x += size * 1.5;
    }
    let (word, col) = if lamps & crate::lamp::HIGH != 0 {
        ("high beam", theme::hex(0x5c8dff))
    } else if lamps & crate::lamp::LOW != 0 {
        ("low beam", green)
    } else if lamps & crate::lamp::SIDE != 0 {
        ("side lamps", green)
    } else {
        return;
    };
    let s = st(Stack::HudSans, 600, size).tracking(0.10).upper();
    let b = p.text.baseline(s, y, 1.15);
    p.text(x + size * 0.4, b, word, s, col);
}

/// The minimal HUD's instrument: a low plate with the gear and a large speed.
fn cluster(p: &mut Painter, c: &mut Ctx, d: &DriveHud, speed: i32, mph: bool, ex: f32, ey: f32) {
    let w = plate_w(c);
    let h = plate_h(w);
    let plate = Rect::new(c.vp.w - ex - w, c.vp.h - ey - h, w, h);
    let pad = w * 0.06;
    p.shadow(plate, h * 0.18, 6.0, 18.0, rgba(2, 5, 10, 0.40));
    p.rrect(plate, h * 0.18, rgba(13, 17, 24, 0.64));
    p.rrect_stroke(plate, h * 0.18, 1.0, rgba(255, 255, 255, 0.14));

    let top = plate.y + pad * 0.8;
    let big = st(Stack::HudDisplay, 600, w * 0.245);
    let small = st(Stack::HudSans, 600, w * 0.070).tracking(0.10).upper();
    let base = plate.bottom() - pad * 0.9;
    c.fmt.clear();
    let _ = write!(c.fmt, "{speed}");
    let value = std::mem::take(c.fmt);
    let unit = if mph { "MPH" } else { "KM/H" };
    let uw = p.text_width(unit, small);
    let ux = plate.right() - pad - uw;
    p.text(ux, base, unit, small, rgba(212, 222, 234, 0.90));
    let vw = p.text_width(&value, big);
    p.text_shadowed(ux - pad * 0.6 - vw, base, &value, big, theme::hex(0xf8f6f2), 0.72);
    *c.fmt = value;

    // The gear in its own box at the left.
    let gear = gear_label(d, speed);
    let side = (base - top).max(w * 0.16).min(w * 0.19);
    let g = Rect::new(plate.x + pad, plate.bottom() - pad * 0.6 - side, side, side);
    p.rrect(g, side * 0.2, rgba(255, 255, 255, 0.08));
    p.rrect_stroke(g, side * 0.2, 1.0, rgba(255, 255, 255, 0.20));
    let gs = st(Stack::HudDisplay, 600, side * 0.62);
    let gw = p.text_width(gear, gs);
    let gb = p.text.baseline(gs, g.y + (side - gs.size * 1.1) * 0.5, 1.1);
    p.text(g.x + (side - gw) * 0.5, gb, gear, gs, if d.reverse { ds::ACCENT_BRIGHT } else { theme::hex(0xf6f4ef) });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_holds_then_fades_and_a_change_brings_it_back_at_once() {
        assert_eq!(fade(0.0, 4.0, 1.0, 0.4), 1.0);
        assert_eq!(fade(4.0, 4.0, 1.0, 0.4), 1.0);
        assert!((fade(4.5, 4.0, 1.0, 0.4) - 0.7).abs() < 1e-6);
        assert_eq!(fade(60.0, 4.0, 1.0, 0.0), 0.0);
    }

    #[test]
    fn the_full_hud_has_both_instruments_in_every_view_and_the_minimal_one_trusts_the_dials() {
        assert_eq!(parts(true, true, true), Parts { speed_and_gear: true, revs: true, map: true, ..Parts::default() });
        assert_eq!(parts(false, true, true), Parts::default());
        assert_eq!(parts(false, true, false), Parts { speed_and_gear: true, ..Parts::default() });
        assert_eq!(parts(true, false, true), Parts { speed_and_gear: true, revs: true, map: true, clock: true, street_stays: true });
        assert_eq!(parts(false, false, true), Parts { speed_and_gear: true, ..Parts::default() });
    }

    #[test]
    fn an_instrument_never_dims_while_the_car_moves() {
        assert_eq!(fade(60.0, 4.0, 0.8, rest(40, 0.75)), 1.0);
        assert_eq!(fade(60.0, 4.0, 0.8, rest(0, 0.75)), 0.75);
    }

    #[test]
    fn every_cars_idle_is_under_the_revs_that_read_as_gas() {
        let table: serde_json::Value = serde_json::from_str(include_str!("../../../eo-player/data/vehicles.json")).unwrap();
        let mut seen = 0;
        for record in table["records"].as_array().unwrap() {
            // the first of the pair is the idle, the second what full throttle adds standing
            for name in ["idle_rpm", "own_idle_rpm"] {
                let Some(idle) = record["params"][name]["value"][0].as_f64() else { continue };
                seen += 1;
                assert!((idle as f32) < ON_THE_GAS_RPM, "{} {name} {idle}", record["id"]);
            }
        }
        assert!(seen >= 5, "{seen}");
    }

    #[test]
    fn the_instruments_come_in_with_the_driver_and_go_as_they_get_out() {
        let mut k = 0.0;
        for _ in 0..30 {
            k = veil(k, 1.0 / 60.0, false);
        }
        assert_eq!(k, 1.0);
        assert!(veil(k, 1.0 / 60.0, true) < 1.0);
        for _ in 0..16 {
            k = veil(k, 1.0 / 60.0, true);
        }
        assert_eq!(k, 0.0);
        assert!(veil(0.0, 60.0, false) < 0.5, "a pause does not make them jump in");
    }

    #[test]
    fn the_gear_is_the_cars_own_and_the_revs_end_above_its_red_line() {
        let d = DriveHud { gear: 2, ..Default::default() };
        assert_eq!(gear_label(&d, 0), "P");
        assert_eq!(gear_label(&DriveHud { rpm: 780.0, ..d }, 0), "P");
        assert_eq!(gear_label(&DriveHud { rpm: 2450.0, ..d }, 0), "3", "held at 0 with the gas down");
        assert_eq!(gear_label(&d, 31), "3");
        assert_eq!(gear_label(&DriveHud { reverse: true, ..d }, 5), "R");
        assert_eq!(rev_full(6000.0), 7000.0);
        assert_eq!(rev_full(5500.0), 7000.0);
        assert_eq!(rev_full(4000.0), 5000.0);
        assert_eq!(cardinal(0.0), "N");
        assert_eq!(cardinal(-std::f32::consts::FRAC_PI_2), "W");
    }
}
