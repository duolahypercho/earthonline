//! All five interface screens (Title, Loading, Settings, Pause & Map, HUD)
//! designed 1:1 to the Bay-Slate Nocturne visual specification and references.

use crate::draw::{Dir, ImageId, Painter, Rect};
use crate::icons;
use crate::map::{MapView, StreetIndex};
use crate::settings::{self, PlayerSettingsTab, Settings, StartupSnapshot};
use crate::text::{Stack, TextStyle};
use crate::theme::{self, Bezier, Color, Len, Viewport, ds, hud, pause, rgba, title};
use crate::{Action, DevLogLevel, DevLogsHud, Hit, HudMemory, HudMode, HudState, Loading, NameTag, PauseTab, Screen, TitleView, WeaponKind};
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;

mod car_gauge;
mod car_hud;

pub(crate) struct MapRefs<'a> {
    pub hud_image: ImageId,
    pub pause_image: ImageId,
    pub title_image: ImageId,
    pub streets: &'a StreetIndex,
    pub geo: eo_data::geo::GeoFrame,
    pub pause_view: Option<MapView>,
    pub bounds: [f32; 4],
    /// The marks drawn in the map images (the garages, the stations and the
    /// underground railway's ways), labelled here.
    pub pois: Option<&'a crate::map::MapPois>,
}

pub(crate) struct Ctx<'a> {
    /// (`Ui::text_halo`) the clock's and street line's 4.5:1 halos
    pub text_halo: bool,
    pub context_hud: bool,
    pub car_map_header: bool,
    pub minimap: bool,
    pub hdr: Option<crate::HdrOutput>,
    pub vp: Viewport,
    pub t: f32,
    pub now: f64,
    pub screen: Screen,
    pub title_view: TitleView,
    pub pause_tab: PauseTab,
    pub player_tab: PlayerSettingsTab,
    pub live_scene_bg: bool,
    pub scene_preview: bool,
    pub preview_image: ImageId,
    pub play_defaults: bool,
    pub startup: Option<&'a StartupSnapshot>,
    pub settings: &'a Settings,
    pub loading: &'a Loading,
    pub hud: &'a HudState,
    pub mem: &'a mut HudMemory,
    pub hits: &'a mut Vec<Hit>,
    pub focus: Option<usize>,
    pub hover: Option<usize>,
    pub hover_t: &'a [f32],
    pub scroll: f32,
    pub scroll_max: f32,
    pub ready: bool,
    pub reduced_motion: bool,
    pub map: Option<MapRefs<'a>>,
    pub pause_view: Option<(f32, f32, f32)>,
    /// The pause map teleports (`Ui::map_teleport`): its pin, and the host's note on it.
    pub map_teleport: bool,
    pub map_pin: Option<[f32; 2]>,
    /// (`--car-hud`) The place to drive to and the way there.
    pub destination: Option<[f32; 2]>,
    pub hud_picked: bool,
    pub route: Option<&'a crate::route::Route>,
    /// The places the map pins (`MapPois::places`, `crate::pins`; empty: the map
    /// as before), the one the map pin marks, and where this frame put them
    /// (px), for the clicks.
    pub map_places: &'a [crate::pins::PlaceMark],
    pub map_place: Option<usize>,
    pub map_pin_layout: &'a mut Vec<crate::pins::Placed>,
    /// The layers of marks shown (the pause map's toggles).
    pub map_layers: crate::map::MapLayers,
    pub map_note: Option<&'a str>,
    pub animating: bool,
    pub pause_pane: Rect,
    pub fmt: &'a mut String,
    pub tags: &'a [NameTag],
    pub avoid: &'a [[f32; 4]],
    pub chrome: bool,
    pub devlogs: &'a DevLogsHud,
}

impl Ctx<'_> {
    fn len(&self, l: Len) -> f32 {
        l.px(self.vp, 16.0)
    }

    fn anim(&mut self, delay_ms: f32, dur_ms: f32, curve: Bezier) -> f32 {
        if self.reduced_motion || dur_ms <= 0.0 {
            return 1.0;
        }
        let u = (self.t * 1000.0 - delay_ms) / dur_ms;
        if u < 1.0 {
            self.animating = true;
        }
        curve.at(u.clamp(0.0, 1.0))
    }

    fn hit(&mut self, rect: Rect, action: Action, focusable: bool) -> usize {
        let i = self.hits.iter().filter(|h| h.focusable).count();
        self.hits.push(Hit { rect, action, focusable });
        i
    }

    fn hover(&self, focus_index: usize) -> f32 {
        self.hover_t.get(focus_index).copied().unwrap_or(0.0)
    }

    fn focused(&self, focus_index: usize) -> bool {
        self.focus == Some(focus_index)
    }
}

/// HUD minimap plate size (matches `ref_hud_driving_v2`: sleek 16:10 rounded frame).
pub(crate) fn hud_map_size(vp: Viewport) -> (f32, f32) {
    let w = Len::Clamp(theme::px(196.0), theme::vw(15.2), theme::px(292.0)).px(vp, 16.0).round();
    let h = (w * 0.61).round();
    (w, h)
}

/// The height of the HUD map's plate and how much further than at rest it looks: a driven car's
/// own round map (`--car-hud`), else the plate above.
pub(crate) fn hud_map_view(vp: Viewport, hud: &HudState) -> (f32, f32) {
    match (hud.mode, hud.drive) {
        (HudMode::Drive { speed_kph, .. }, Some(_)) => (car_gauge::map_side(vp), car_gauge::zoom(speed_kph)),
        // (`--car-hud`) on foot the same square panel, so it keeps its shape at the door
        _ if eo_data::drive_next::on("car-hud") => (car_gauge::map_side(vp), car_gauge::zoom(0.0)),
        _ => (hud_map_size(vp).1, 1.0),
    }
}

/// Balanced San Francisco peninsula overview framing for Pause Map (`ref_pause_map` 1:1)
/// so Presidio, Golden Gate Park, SoMa, Financial District & bridges sit framed cleanly at 1080p & 720p.
pub(crate) fn pause_default_view(player: [f32; 2], vp: Viewport, geo: Option<eo_data::geo::GeoFrame>) -> (f32, f32, f32) {
    let s = pause::OPEN_SCALE * (vp.w / 1920.0).clamp(0.55, 1.35);
    if let Some(g) = geo {
        let [ox, oz] = g.plan_xz(37.7768, -122.4395);
        let cx = ox as f32 * 0.78 + player[0] * 0.22;
        let cz = oz as f32 * 0.78 + player[1] * 0.22;
        (cx, cz, s)
    } else {
        (player[0], player[1], s)
    }
}

/// The city point (metres) under a pixel of the full-bleed pause map showing
/// `view` (centre x, z and px per metre) across the viewport: `pause_map_fullbleed`'s `to_px` inverted.
pub(crate) fn pause_world_at(view: (f32, f32, f32), vp: Viewport, px: [f32; 2]) -> [f32; 2] {
    let (cx, cz, s) = view;
    [cx + (px[0] - vp.w * 0.5) / s, cz + (px[1] - vp.h * 0.5) / s]
}

/// Build the current screen into `p`.
pub(crate) fn build(p: &mut Painter, c: &mut Ctx) {
    match c.screen {
        Screen::Title | Screen::Loading => title_screen(p, c),
        Screen::Pause => pause_screen(p, c),
        Screen::Hud => {
            name_tags(p, c);
            if c.chrome {
                hud_screen(p, c);
            } else if c.settings.player.hud_visibility != "off" {
                let (_, ey) = edges(c.vp);
                hud_prompts(p, c, ey);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Online Player Name Tags (unchanged geometry/layout contract)
// ---------------------------------------------------------------------------

const TAG_PLATE: Color = rgba(10, 14, 21, 0.72);
const TAG_EDGE: Color = rgba(214, 228, 245, 0.16);
const TAG_DETAIL: Color = rgba(186, 198, 214, 0.88);
const TAG_LEADER: Color = rgba(244, 242, 237, 0.34);

struct TagBox {
    rect: Rect,
    name_size: f32,
    detail_size: f32,
}

fn radius_of(b: &TagBox) -> f32 {
    (b.name_size * 0.32).clamp(3.0, 6.0)
}

fn tag_box(p: &mut Painter, t: &NameTag) -> TagBox {
    let fs = t.size.clamp(7.0, 40.0);
    let ds_sz = t.detail_size.clamp(7.0, 40.0);
    let ts = st(Stack::HudSans, 600, fs).tracking(0.02);
    let mut w = p.text_width(&t.name, ts);
    if let Some(d) = &t.detail {
        w = w.max(p.text_width(d, st(Stack::HudSans, 500, ds_sz).tracking(0.03)));
    }
    let (padx, pady) = (fs * 0.6, fs * 0.28);
    let h = fs * 1.2 + if t.detail.is_some() { ds_sz * 1.18 } else { 0.0 } + 2.0 * pady;
    TagBox { rect: Rect::new(t.x - w * 0.5 - padx, 0.0, w + 2.0 * padx, h), name_size: fs, detail_size: ds_sz }
}

fn name_tags(p: &mut Painter, c: &mut Ctx) {
    let mut order: Vec<usize> = (0..c.tags.len()).filter(|&i| c.tags[i].alpha > 0.01 && c.tags[i].x.is_finite() && c.tags[i].y.is_finite()).collect();
    order.sort_by(|&a, &b| c.tags[a].depth.total_cmp(&c.tags[b].depth));
    let mut placed: Vec<(usize, TagBox, bool)> = vec![];
    let gap = 2.0;
    let over = |a: &Rect, b: [f32; 4]| a.x < b[2] + gap && b[0] < a.x + a.w + gap && a.y < b[3] + gap && b[1] < a.y + a.h + gap;
    for i in order {
        let t = &c.tags[i];
        let mut b = tag_box(p, t);
        let point = b.name_size * 0.34;
        let home = Rect::new(b.rect.x, t.y - point - b.rect.h, b.rect.w, b.rect.h);
        let (w, h) = (b.rect.w, b.rect.h + gap);
        let mut cands = vec![(0.0, 0.0)];
        for k in 0..4 {
            let up = -(k as f32) * h;
            for dx in [0.0, 0.62 * w + gap, -(0.62 * w + gap)] {
                if k > 0 || dx != 0.0 {
                    cands.push((dx, up));
                }
            }
        }
        cands.sort_by(|a, b| (a.0.hypot(a.1)).total_cmp(&b.0.hypot(b.1)));
        let free_of_tags = |r: &Rect| !placed.iter().any(|(_, q, _)| over(r, [q.rect.x, q.rect.y, q.rect.right(), q.rect.bottom()]));
        let free_of_faces = |r: &Rect| !c.avoid.iter().any(|f| *f != t.head && over(r, *f));
        let at = |d: &(f32, f32)| home.translate(d.0, d.1);
        let Some(d) = cands.iter().find(|d| free_of_tags(&at(d)) && free_of_faces(&at(d))).or_else(|| cands.iter().find(|d| free_of_tags(&at(d)))) else { continue };
        b.rect = at(d);
        placed.push((i, b, d.0 != 0.0 || d.1 != 0.0));
    }
    for (i, b, moved) in placed.iter().rev() {
        let t = &c.tags[*i];
        let r = b.rect;
        p.opacity = t.alpha.min(1.0);
        let point = b.name_size * 0.34;
        if *moved {
            let lx = t.x.clamp(r.x + radius_of(b), r.right() - radius_of(b));
            p.polyline(&[[lx, r.bottom()], [t.x, t.y - 1.0]], 1.0, false, TAG_LEADER);
            p.ellipse(t.x, t.y, 1.6, 1.6, 0.0, TAG_LEADER);
        } else {
            p.polygon(&[[t.x - point, r.bottom() - 0.5], [t.x + point, r.bottom() - 0.5], [t.x, r.bottom() + point]], TAG_PLATE);
        }
        let radius = radius_of(b);
        p.rrect(r, radius, TAG_PLATE);
        p.rrect_stroke(r, radius, 1.0, TAG_EDGE);
        let pady = b.name_size * 0.28;
        let ts = st(Stack::HudSans, 600, b.name_size).tracking(0.02);
        let nw = p.text_width(&t.name, ts);
        let base = p.text.baseline(ts, r.y + pady, 1.2);
        let cx = r.x + r.w * 0.5;
        p.text(cx - nw * 0.5, base, &t.name, ts, hud::INK);
        if let Some(d) = &t.detail {
            let ds_st = st(Stack::HudSans, 500, b.detail_size).tracking(0.03);
            let dw = p.text_width(d, ds_st);
            let base = p.text.baseline(ds_st, r.y + pady + b.name_size * 1.2, 1.18);
            p.text(cx - dw * 0.5, base, d, ds_st, TAG_DETAIL);
        }
        p.opacity = 1.0;
    }
}

// ---------------------------------------------------------------------------
// Shared Primitives, Geography & Controls
// ---------------------------------------------------------------------------

fn st(stack: Stack, weight: u16, size: f32) -> TextStyle {
    TextStyle::new(stack, weight, size)
}

fn lerp_c(a: Color, b: Color, k: f32) -> Color {
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k).round() as u8;
    Color { r: m(a.r, b.r), g: m(a.g, b.g), b: m(a.b, b.b), a: a.a + (b.a - a.a) * k }
}

/// Wrap `text` into lines no wider than `w`, drawing each; returns total height.
fn paragraph(p: &mut Painter, x: f32, top: f32, w: f32, text: &str, style: TextStyle, lh: f32, color: Color) -> f32 {
    let line_h = style.size * lh;
    let space = p.text_width(" ", style);
    let mut y = top;
    let mut line_start = 0usize;
    let mut line_w = 0.0f32;
    let mut last_end = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut lines = 0;
    let flush = |p: &mut Painter, s: usize, e: usize, y: f32| {
        let base = p.text.baseline(style, y, lh);
        p.text(x, base, &text[s..e], style, color);
    };
    while i <= bytes.len() {
        let end = text[i..].find(' ').map(|k| i + k).unwrap_or(bytes.len());
        let word = &text[i..end];
        let ww = p.text_width(word, style);
        let add = if line_w > 0.0 { space + ww } else { ww };
        if line_w > 0.0 && line_w + add > w {
            flush(p, line_start, last_end, y);
            lines += 1;
            y += line_h;
            line_start = i;
            line_w = ww;
        } else {
            line_w += add;
        }
        last_end = end;
        i = end + 1;
    }
    if line_w > 0.0 {
        flush(p, line_start, last_end, y);
        lines += 1;
    }
    lines as f32 * line_h
}

/// San Francisco neighborhoods (`name, lat, lon`) for dynamic Location Card, HUD & Map labels.
const SF_DISTRICTS: &[(&str, f64, f64)] = &[
    ("FINANCIAL DISTRICT", 37.7936, -122.4005),
    ("SOMA", 37.7815, -122.4015),
    ("PRESIDIO", 37.7989, -122.4662),
    ("GOLDEN GATE PARK", 37.7694, -122.4862),
    ("MARINA", 37.8015, -122.4368),
    ("NORTH BEACH", 37.8005, -122.4091),
    ("NOB HILL", 37.7930, -122.4161),
    ("CIVIC CENTER", 37.7793, -122.4193),
    ("MISSION", 37.7599, -122.4148),
    ("PACIFIC HEIGHTS", 37.7925, -122.4382),
    ("RICHMOND", 37.7790, -122.4820),
    ("SUNSET", 37.7540, -122.4920),
    ("EMBARCADERO", 37.7955, -122.3935),
];

fn sf_district_at(lat: f64, lon: f64) -> &'static str {
    SF_DISTRICTS
        .iter()
        .min_by(|a, b| {
            let da = (a.1 - lat).hypot((a.2 - lon) * 0.79);
            let db = (b.1 - lat).hypot((b.2 - lon) * 0.79);
            da.total_cmp(&db)
        })
        .map(|d| d.0)
        .unwrap_or("SAN FRANCISCO")
}

/// Clean outlined keycap pill (`[ESC]`, `[ENTER]`, `[R]`). Returns pill width.
fn keycap_pill(p: &mut Painter, x: f32, y: f32, h: f32, key_text: &str, label: &str) -> f32 {
    let ks = st(Stack::Pause, 500, 12.0).tracking(0.02);
    let text = format!("[{key_text}] {label}");
    let tw = p.text_width(&text, ks);
    let w = tw + 22.0;
    let r = Rect::new(x, y, w, h);
    p.rrect(r, 6.0, rgba(16, 20, 27, 0.72));
    p.rrect_stroke(r, 6.0, 1.0, rgba(255, 255, 255, 0.14));
    let kb = p.text.baseline(ks, r.y + (h - ks.size * 1.15) * 0.5, 1.15);
    let bracket_text = format!("[{key_text}]");
    let bw = p.text_width(&bracket_text, ks);
    p.text(r.x + 11.0, kb, &bracket_text, ks, rgba(232, 238, 245, 0.92));
    p.text(r.x + 11.0 + bw + 5.0, kb, label, ks, rgba(188, 198, 210, 0.84));
    w
}

/// Translucent warm-copper pill toggle switch matching `ref_settings_graphics_v2`.
fn ref_toggle_switch(p: &mut Painter, x: f32, cy: f32, on: bool) {
    let (w, h) = (48.0, 24.0);
    let r = Rect::new(x, cy - h * 0.5, w, h);
    if on {
        p.shadow(r, h * 0.5, 0.0, 7.0, ds::ACCENT.alpha(0.32));
        p.rrect(r, h * 0.5, rgba(229, 154, 75, 0.34));
        p.rrect_stroke(r, h * 0.5, 1.2, ds::ACCENT.alpha(0.85));
        let kx = r.x + w - 12.5;
        p.ellipse(kx, cy + 0.8, 9.0, 9.0, 0.0, rgba(4, 7, 12, 0.34));
        p.ellipse(kx, cy, 8.8, 8.8, 0.0, theme::hex(0xfaf8f3));
    } else {
        p.rrect(r, h * 0.5, rgba(10, 14, 21, 0.72));
        p.rrect_stroke(r, h * 0.5, 1.1, rgba(214, 228, 245, 0.24));
        p.ellipse(r.x + 12.5, cy, 8.2, 8.2, 0.0, theme::hex(0x96a3b3));
    }
}

/// Glowing warm copper-amber slider matching `ref_settings_graphics_v2`.
fn ref_slider(p: &mut Painter, x: f32, cy: f32, w: f32, frac: f32, active: bool) {
    let f = frac.clamp(0.0, 1.0);
    let fx = x + 7.5 + (w - 15.0).max(0.0) * f;
    let tr = Rect::new(x, cy - 2.5, w, 5.0);
    p.rrect(tr, 2.5, rgba(12, 16, 23, 0.76));
    p.rrect_stroke(tr, 2.5, 1.0, rgba(255, 255, 255, 0.12));
    let fw = (fx - x).max(4.0);
    p.shadow(Rect::new(x, cy - 2.5, fw, 5.0), 2.5, 0.0, 6.0, ds::ACCENT.alpha(if active { 0.45 } else { 0.28 }));
    p.rrect(Rect::new(x, cy - 2.2, fw, 4.4), 2.2, ds::ACCENT);
    p.ellipse(fx, cy, 13.0, 13.0, 0.0, ds::ACCENT.alpha(if active { 0.26 } else { 0.14 }));
    p.ellipse(fx, cy + 0.8, 7.6, 7.6, 0.0, rgba(4, 7, 12, 0.45));
    p.ellipse(fx, cy, 7.5, 7.5, 0.0, theme::hex(0xf9f7f2));
}

fn alternate(t: f32, period_s: f32, reverse: bool) -> f32 {
    let cycle = (t / period_s) % 2.0;
    let u = if cycle <= 1.0 { cycle } else { 2.0 - cycle };
    let u = if reverse { 1.0 - u } else { u };
    theme::EASE_IN_OUT.at(u)
}

/// Required third-party attribution line (kept visible on Title per AGENTS.md).
pub const TITLE_CREDIT: &str = "Map data \u{a9} OpenStreetMap contributors \u{b7} DataSF \u{b7} Avatars and motion: Microsoft Rocketbox Avatar Library \u{a9} 2020 Microsoft, MIT \u{b7} Walks: The 100STYLE Dataset - Ian Mason, CC BY 4.0 \u{b7} Sounds: Freesound contributors via FSD50K, CC0 / CC BY (AUDIO-CREDITS.md)";
const UNREAL_CREDITS: [&str; 2] = [
    "Earth Online uses Unreal(R) Engine. Unreal(R) is a trademark or registered trademark of Epic Games, Inc. in the United States of America and elsewhere.",
    "Unreal(R) Engine, Copyright 1998 - 2026, Epic Games, Inc. All rights reserved.",
];

// ---------------------------------------------------------------------------
// 1. Title Screen & Loading Screen (1:1 to `ref_title_screen`)
// ---------------------------------------------------------------------------

fn draw_title_fallback_vista(p: &mut Painter, c: &mut Ctx) {
    let (w, h) = (c.vp.w, c.vp.h);
    let t = c.t;
    let vmax = w.max(h) / 100.0;
    let motion_t = if c.settings.background_motion {
        c.animating = true;
        t
    } else {
        0.0
    };

    p.rect(Rect::new(0.0, 0.0, w, h), ds::CANVAS_DEEP);
    let title_image = c.map.as_ref().map(|m| m.title_image).unwrap_or(0);
    if title_image != 0 {
        let pw = c.len(title::PLATE_W);
        let ph = pw * 10.0 / 16.0;
        let k = alternate(motion_t, title::PLATE_DRIFT_S, false);
        let lerp = |a: f32, b: f32| a + (b - a) * k;
        let (from, to) = (title::PLATE_DRIFT_FROM, title::PLATE_DRIFT_TO);
        let (tx, ty, rx, rz) = (lerp(from[0], to[0]) * pw, lerp(from[1], to[1]) * ph, lerp(from[2], to[2]).to_radians(), lerp(from[3], to[3]).to_radians());
        let d = title::PLATE_PERSPECTIVE_PX;
        let origin = [w * 0.5, h * 0.24];
        let centre = [w * 0.5, h * 0.5];
        let project = |lx: f32, ly: f32| -> ([f32; 2], f32) {
            let (x1, y1) = (lx * rz.cos() - ly * rz.sin(), lx * rz.sin() + ly * rz.cos());
            let (x2, y2, z2) = (x1, y1 * rx.cos(), y1 * rx.sin());
            let (x3, y3, z3) = (centre[0] + x2 + tx, centre[1] + y2 + ty, z2);
            let s = d / (d - z3);
            ([origin[0] + (x3 - origin[0]) * s, origin[1] + (y3 - origin[1]) * s], s)
        };
        let corners = [(-pw / 2.0, -ph / 2.0), (pw / 2.0, -ph / 2.0), (pw / 2.0, ph / 2.0), (-pw / 2.0, ph / 2.0)];
        let mut pos = [[0.0f32; 2]; 4];
        let mut q = [0.0f32; 4];
        for (i, (lx, ly)) in corners.iter().enumerate() {
            let (pt, s) = project(*lx, *ly);
            pos[i] = pt;
            q[i] = s;
        }
        let fade = c.anim(0.0, title::PLATE_FADE_MS, theme::EASE);
        p.image_projective(pos, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], q, title_image, fade);
    }

    let gs = c.len(title::GLOW_SIZE) * 0.5;
    let glow_in = c.anim(200.0, 2200.0, theme::EASE);
    for (warm, period, cx, cy) in [
        (true, title::GLOW_DRIFT_WARM_S, w - 16.0 * vmax, h + 6.0 * vmax),
        (false, title::GLOW_DRIFT_COOL_S, 20.0 * vmax, -6.0 * vmax),
    ] {
        let k = alternate(motion_t, period, !warm);
        let (dx, dy, sc) = (-3.0 + 7.0 * k, 2.0 - 5.0 * k, 1.0 + 0.14 * k);
        let cols = if warm { title::GLOW_WARM } else { title::GLOW_COOL };
        let mid = if warm { 0.52 } else { 0.55 };
        let r = gs * sc;
        p.radial(cx + dx * vmax, cy + dy * vmax, r, r, &[(0.0, cols[0].alpha(glow_in)), (mid, cols[1].alpha(glow_in)), (1.0, cols[1].with_a(0.0))]);
    }
}

fn title_screen(p: &mut Painter, c: &mut Ctx) {
    let (w, h) = (c.vp.w, c.vp.h);
    let starting = c.screen == Screen::Loading;

    // 1. Background: live 3D golden-hour San Francisco skyline (zero opaque clear!) or fallback map vista.
    if !c.live_scene_bg {
        draw_title_fallback_vista(p, c);
    }

    // 2. Settings view over Title: uses exact same full-screen frosted-glass Settings studio as Pause Settings!
    if c.screen == Screen::Title && c.title_view == TitleView::Settings {
        if !c.live_scene_bg {
            // Split draw list so self-blur captures the fallback map cleanly in `--ui-bench`.
            p.list.mark_backdrop_split();
        }
        player_settings_screen(p, c, false);
        return;
    }

    // 3. Asymmetric left-to-right obsidian gradient scrim (smooth multi-stop falloff, zero luminance knee).
    let sh = theme::hex(0x0b1019);
    p.linear_dithered(
        Rect::new(0.0, 0.0, w, h),
        Dir::ToRight,
        &[
            (0.0, sh.with_a(0.94)),
            (0.14, sh.with_a(0.86)),
            (0.28, sh.with_a(0.62)),
            (0.42, sh.with_a(0.24)),
            (0.56, sh.with_a(0.0)),
            (1.0, sh.with_a(0.0)),
        ],
    );
    // Gentle top/bottom atmospheric framing so horizon & bottom credits sit cleanly.
    p.linear_dithered(
        Rect::new(0.0, 0.0, w, h),
        Dir::ToBottom,
        &[
            (0.0, sh.with_a(if c.live_scene_bg { 0.32 } else { 0.92 })),
            (0.18, sh.with_a(0.0)),
            (0.84, sh.with_a(0.0)),
            (1.0, sh.with_a(0.62)),
        ],
    );

    if starting {
        p.linear_dithered(
            Rect::new(0.0, h * 0.52, w, h * 0.48),
            Dir::ToBottom,
            &[(0.0, sh.with_a(0.0)), (0.55, sh.with_a(0.66)), (1.0, sh.with_a(0.94))],
        );
    }

    if c.screen == Screen::Title && c.title_view == TitleView::Exit && !c.live_scene_bg {
        p.list.mark_backdrop_split();
    }

    // 4. Left-Aligned Editorial Composition (`ref_title_screen` 1:1 proportions).
    let x0 = c.len(Len::Clamp(theme::px(54.0), theme::vw(6.1), theme::px(118.0)));
    let y0 = c.len(Len::Clamp(theme::px(64.0), theme::vh(11.4), theme::px(124.0)));
    let brand_alpha = if starting { 0.90 } else { 1.0 };

    // Micro-eyebrow: `SAN FRANCISCO · 37.7749° N, 122.4194° W`
    let eb_sz = c.len(Len::Clamp(theme::px(11.0), theme::vw(0.76), theme::px(14.5)));
    let eb_st = st(Stack::TitleSans, 400, eb_sz).tracking(0.14).upper();
    let rise = c.anim(220.0, 720.0, title::MENU_EASE);
    p.dy = (1.0 - rise) * 10.0;
    p.opacity = rise * brand_alpha;
    let eb_base = p.text.baseline(eb_st, y0, 1.1);
    p.text_shadowed(x0, eb_base, "San Francisco \u{b7} 37.7749\u{b0} N, 122.4194\u{b0} W", eb_st, rgba(196, 208, 222, 0.78), 0.55);
    p.dy = 0.0;

    // Single-line wide-tracked light/regular `EARTH ONLINE` display wordmark.
    let wm_y = y0 + eb_sz * 1.1 + c.len(Len::Clamp(theme::px(12.0), theme::vh(1.8), theme::px(22.0)));
    let wm_sz = c.len(Len::Clamp(theme::px(38.0), theme::vw(3.25), theme::px(64.0)));
    let wm_st = st(Stack::TitleDisplay, 300, wm_sz).tracking(0.22).upper();
    let wm_k = c.anim(120.0, 820.0, title::MENU_EASE);
    p.opacity = wm_k * brand_alpha;
    p.dy = (1.0 - wm_k) * 14.0;
    let wm_base = p.text.baseline(wm_st, wm_y, 1.0);
    let wm_w = p.text_shadowed(x0 - 2.0, wm_base, "Earth Online", wm_st, theme::hex(0xf6f4ef), 0.55);
    p.dy = 0.0;

    // Razor-thin copper-amber horizontal accent rule spanning exact wordmark width.
    let rule_y = wm_y + wm_sz * 1.04 + c.len(Len::Clamp(theme::px(12.0), theme::vh(1.6), theme::px(20.0)));
    let rule_k = c.anim(420.0, 760.0, title::MENU_EASE);
    let rule_w = wm_w.max(c.len(Len::Clamp(theme::px(260.0), theme::vw(28.0), theme::px(540.0)))) * rule_k;
    p.opacity = rule_k * brand_alpha;
    p.linear(
        Rect::new(x0, rule_y, rule_w, 1.6),
        Dir::ToRight,
        &[(0.0, ds::ACCENT), (0.82, ds::ACCENT.alpha(0.75)), (1.0, ds::ACCENT.with_a(0.0))],
    );
    p.opacity = 1.0;

    // 5. Borderless Vertical Menu Rail or Exit Confirmation Card.
    let rail_top = rule_y + c.len(Len::Clamp(theme::px(42.0), theme::vh(7.8), theme::px(92.0)));
    let rail_k = if starting { 1.0 - c.anim(0.0, 280.0, theme::EASE) } else { 1.0 };
    if rail_k > 0.0 {
        p.dx = if starting { (1.0 - rail_k) * -22.0 } else { 0.0 };
        p.opacity = rail_k;
        match c.title_view {
            TitleView::Main => title_menu_rail(p, c, x0, rail_top, !starting),
            TitleView::Exit => {
                let card_w = c.len(Len::Clamp(theme::px(360.0), theme::vw(28.0), theme::px(440.0))).min(w - 2.0 * x0);
                exit_panel(p, c, x0, rail_top, card_w);
            }
            TitleView::Settings => {}
        }
        p.dx = 0.0;
        p.opacity = 1.0;
    }

    // 6. Loading Stage (when starting).
    if starting {
        let stage_bottom = h - 26.0 - c.len(Len::Clamp(theme::px(78.0), theme::vh(9.6), theme::px(108.0)));
        loading_stage(p, c, x0, stage_bottom, w - 2.0 * x0);
    }

    // 7. Bottom Footer Bar (`BUILD 1.0 · OPEN-DATA SAN FRANCISCO` left, `[ENTER] Select` right, legible attribution).
    p.linear_dithered(
        Rect::new(0.0, h - 72.0, w, 72.0),
        Dir::ToTop,
        &[(0.0, rgba(6, 9, 14, 0.68)), (0.55, rgba(6, 9, 14, 0.30)), (1.0, rgba(6, 9, 14, 0.0))],
    );
    let foot_y = h - 26.0 - c.len(Len::Clamp(theme::px(54.0), theme::vh(6.2), theme::px(68.0)));
    let meta_st = st(Stack::TitleSans, 400, c.len(Len::Clamp(theme::px(10.5), theme::vw(0.68), theme::px(12.5)))).tracking(0.08).upper();
    let mb = p.text.baseline(meta_st, foot_y, 1.15);
    p.text_shadowed(x0, mb, "Build 1.0 \u{b7} Open-Data San Francisco", meta_st, rgba(196, 208, 222, 0.68), 0.62);

    if !starting && c.title_view == TitleView::Main {
        let ks = st(Stack::TitleSans, 500, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.72), theme::px(13.0)))).tracking(0.06);
        let sel_st = st(Stack::TitleSans, 400, c.len(Len::Clamp(theme::px(12.0), theme::vw(0.80), theme::px(14.5))));
        let sel_w = p.text_width("Select", sel_st);
        let key_w = p.text_width("ENTER", ks) + 16.0;
        let key_h = 24.0;
        let right = w - x0;
        let sel_x = right - sel_w;
        let key_x = sel_x - 10.0 - key_w;
        let kr = Rect::new(key_x, foot_y - 3.0, key_w, key_h);
        p.rrect(kr, 4.0, rgba(14, 19, 27, 0.56));
        p.rrect_stroke(kr, 4.0, 1.0, rgba(235, 240, 248, 0.54));
        let kb = p.text.baseline(ks, kr.y + (key_h - ks.size * 1.1) * 0.5, 1.1);
        p.text(kr.x + 8.0, kb, "ENTER", ks, rgba(240, 244, 249, 0.92));
        let sb = p.text.baseline(sel_st, kr.y + (key_h - sel_st.size * 1.1) * 0.5, 1.1);
        p.text_shadowed(sel_x, sb, "Select", sel_st, rgba(236, 240, 246, 0.92), 0.62);
    }

    // Legible shadowed provenance attribution along the bottom edge (per AGENTS.md).
    let attr_st = st(Stack::TitleSans, 400, 9.8).tracking(0.02);
    let max_aw = (w - 2.0 * x0).max(240.0);
    let attr_col = rgba(210, 220, 232, 0.68);
    for (row, credit) in [UNREAL_CREDITS[0], UNREAL_CREDITS[1], TITLE_CREDIT]
        .into_iter()
        .enumerate()
    {
        let aw = p.text_width(credit, attr_st);
        let fitted = if aw <= max_aw {
            attr_st
        } else {
            st(Stack::TitleSans, 400, (9.8 * max_aw / aw).max(8.4)).tracking(0.01)
        };
        let fw = p.text_width(credit, fitted);
        let ab = p.text.baseline(fitted, h - 46.0 + row as f32 * 13.0, 1.15);
        p.text_shadowed((w - fw) * 0.5, ab, credit, fitted, attr_col, 0.72);
    }
}

const TITLE_MENU_ITEMS: [(&str, Action); 4] = [
    ("Explore San Francisco", Action::Start),
    ("Settings", Action::TitleSettings),
    ("Photo Mode", Action::Observe),
    ("Quit to Desktop", Action::TitleExit),
];

fn title_menu_rail(p: &mut Painter, c: &mut Ctx, x0: f32, y0: f32, interactive: bool) {
    let row_h = c.len(Len::Clamp(theme::px(44.0), theme::vh(5.4), theme::px(58.0)));
    let gap = c.len(Len::Clamp(theme::px(12.0), theme::vh(2.0), theme::px(22.0)));
    let wash_w = c.len(Len::Clamp(theme::px(340.0), theme::vw(34.0), theme::px(600.0)));
    let fs_active = c.len(Len::Clamp(theme::px(19.0), theme::vw(1.38), theme::px(25.0)));
    let fs_rest = c.len(Len::Clamp(theme::px(18.0), theme::vw(1.32), theme::px(24.0)));

    let mut y = y0;
    for (i, (label, action)) in TITLE_MENU_ITEMS.iter().enumerate() {
        let r = Rect::new(x0, y, wash_w * 0.72, row_h);
        let disabled = !c.ready && matches!(action, Action::Start | Action::Observe);
        let idx = if interactive && !disabled { c.hit(r, *action, true) } else { usize::MAX };
        let focused = idx != usize::MAX && c.focused(idx);
        let h_t = if idx != usize::MAX { c.hover(idx) } else { 0.0 };
        let active_k = if focused { 1.0 } else { h_t };

        let enter = c.anim(240.0 + i as f32 * 55.0, 480.0, title::MENU_EASE);
        let keep_op = p.opacity;
        p.opacity = keep_op * enter * if disabled { 0.36 } else { 1.0 };

        if active_k > 0.01 {
            // Soft horizontal luminous frosted wash fading smoothly to the right (zero closed rectangle).
            let wash_r = Rect::new(x0, y, wash_w, row_h);
            p.linear(
                wash_r,
                Dir::ToRight,
                &[
                    (0.0, rgba(255, 255, 255, 0.20 * active_k)),
                    (0.45, rgba(255, 255, 255, 0.09 * active_k)),
                    (0.85, rgba(255, 255, 255, 0.02 * active_k)),
                    (1.0, rgba(255, 255, 255, 0.0)),
                ],
            );
            // Razor-thin top & bottom fading light catches matching `ref_title_screen`.
            p.linear(
                Rect::new(x0, y, wash_w * 0.92, 1.0),
                Dir::ToRight,
                &[(0.0, rgba(255, 255, 255, 0.32 * active_k)), (0.65, rgba(255, 255, 255, 0.10 * active_k)), (1.0, rgba(255, 255, 255, 0.0))],
            );
            p.linear(
                Rect::new(x0, y + row_h - 1.0, wash_w * 0.92, 1.0),
                Dir::ToRight,
                &[(0.0, rgba(255, 255, 255, 0.22 * active_k)), (0.65, rgba(255, 255, 255, 0.06 * active_k)), (1.0, rgba(255, 255, 255, 0.0))],
            );
            // Glowing 3.5px warm copper-amber vertical left accent bar.
            let bar = Rect::new(x0 - 1.0, y, 3.5, row_h);
            p.shadow(bar, 1.5, 0.0, 6.0, ds::ACCENT.alpha(0.55 * active_k));
            p.rrect(bar, 1.5, ds::ACCENT.alpha(active_k));
        }

        let is_on = active_k > 0.45;
        let ls = st(Stack::TitleDisplay, if is_on { 700 } else { 400 }, if is_on { fs_active } else { fs_rest })
            .tracking(0.06)
            .upper();
        let col = if is_on { theme::hex(0xffffff) } else { rgba(226, 232, 240, 0.86) };
        let b = p.text.baseline(ls, y + (row_h - ls.size * 1.08) * 0.5, 1.08);
        p.text_shadowed(x0 + 22.0, b, label, ls, col, 0.65);

        p.opacity = keep_op;
        y += row_h + gap;
    }
}

fn exit_panel(p: &mut Painter, c: &mut Ctx, x0: f32, y0: f32, w: f32) {
    let pad = 26.0;
    let h = 228.0;
    let r = Rect::new(x0, y0, w, h);
    p.shadow(r, ds::R_SHEET, 12.0, 22.0, ds::SHADOW);
    p.glass(r, ds::R_SHEET, rgba(16, 20, 28, 0.78), 0.14, 0.12);

    let hs = st(Stack::TitleDisplay, 600, 22.0).tracking(0.06).upper();
    let cs = st(Stack::TitleSans, 400, 14.0);
    let mut y = r.y + pad;
    let b = p.text.baseline(hs, y, 1.15);
    p.text(r.x + pad, b, "Quit to Desktop?", hs, ds::INK);
    y += hs.size * 1.15 + 10.0;
    let cb = p.text.baseline(cs, y, 1.35);
    p.text(r.x + pad, cb, "Close Earth Online and return to your desktop.", cs, ds::INK_SEC);
    y += 42.0;

    let bw = w - 2.0 * pad;
    let bh = 44.0;
    let bs = st(Stack::TitleDisplay, 600, 14.0).tracking(0.10).upper();

    let close_r = Rect::new(r.x + pad, y, bw, bh);
    let idx = c.hit(close_r, Action::Close, true);
    let on = c.focused(idx) || c.hover(idx) > 0.35;
    p.rrect(close_r, 8.0, if on { ds::CAUTION.alpha(0.24) } else { rgba(255, 255, 255, 0.05) });
    if on {
        p.rrect(Rect::new(close_r.x, close_r.y + 6.0, 3.0, bh - 12.0), 1.5, ds::CAUTION);
    }
    icons::close_x(p, Rect::new(close_r.x + 16.0, close_r.y + (bh - 12.0) * 0.5, 12.0, 12.0), ds::CAUTION);
    let bb = p.text.baseline(bs, close_r.y + (bh - bs.size * 1.1) * 0.5, 1.1);
    p.text(close_r.x + 38.0, bb, "Quit Game", bs, ds::INK);
    y += bh + 10.0;

    let back_r = Rect::new(r.x + pad, y, bw, bh);
    let idx = c.hit(back_r, Action::Back, true);
    let on = c.focused(idx) || c.hover(idx) > 0.35;
    p.rrect(back_r, 8.0, if on { rgba(255, 255, 255, 0.10) } else { rgba(255, 255, 255, 0.04) });
    if on {
        p.rrect(Rect::new(back_r.x, back_r.y + 6.0, 3.0, bh - 12.0), 1.5, ds::ACCENT);
    }
    icons::back_arrow(p, Rect::new(back_r.x + 16.0, back_r.y + (bh - 12.0) * 0.5, 12.0, 12.0), if on { ds::ACCENT_BRIGHT } else { ds::INK_SEC });
    let bb2 = p.text.baseline(bs, back_r.y + (bh - bs.size * 1.1) * 0.5, 1.1);
    p.text(back_r.x + 38.0, bb2, "Cancel", bs, if on { ds::INK } else { ds::INK_SEC });
}

fn loading_stage(p: &mut Painter, c: &mut Ctx, x0: f32, bottom: f32, width: f32) {
    let frac = c.loading.progress.clamp(0.0, 1.0);
    let pct = (frac * 100.0).round() as i32;
    let phase_st = st(Stack::TitleDisplay, 600, c.len(Len::Clamp(theme::px(14.0), theme::vw(1.05), theme::px(18.0)))).tracking(0.14).upper();
    let pct_st = st(Stack::HudMono, 600, c.len(Len::Clamp(theme::px(14.0), theme::vw(1.05), theme::px(18.0))));
    let detail_st = st(Stack::TitleSans, 400, c.len(Len::Clamp(theme::px(12.5), theme::vw(0.88), theme::px(15.0))));

    let track_h = 4.0;
    let mut y = bottom - (phase_st.size * 1.2 + 12.0 + track_h + 12.0 + detail_st.size * 1.3);
    let pb = p.text.baseline(phase_st, y, 1.15);
    p.text_shadowed(x0, pb, &c.loading.phase, phase_st, ds::INK, 0.65);

    c.fmt.clear();
    let _ = write!(c.fmt, "{pct}%");
    let ptxt = std::mem::take(c.fmt);
    let pw = p.text_width(&ptxt, pct_st);
    p.text_shadowed(x0 + width - pw, pb, &ptxt, pct_st, ds::ACCENT_BRIGHT, 0.65);
    *c.fmt = ptxt;
    y += phase_st.size * 1.2 + 12.0;

    p.rrect(Rect::new(x0, y, width, track_h), 2.0, rgba(255, 255, 255, 0.14));
    let fw = (width * frac).max(6.0);
    p.shadow(Rect::new(x0, y, fw, track_h), 2.0, 0.0, 8.0, ds::ACCENT.alpha(0.55));
    p.rrect(Rect::new(x0, y, fw, track_h), 2.0, ds::ACCENT_BRIGHT);
    y += track_h + 12.0;

    let db = p.text.baseline(detail_st, y, 1.25);
    p.text_shadowed(x0, db, &c.loading.detail, detail_st, ds::INK_SEC, 0.55);
}

// ---------------------------------------------------------------------------
// 2. Streamlined Player Settings Studio (1:1 to `ref_settings_graphics_v2`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum RowKind {
    Preset,
    Cycle,
    Toggle,
    Slider,
}

struct SettingRow {
    label: &'static str,
    value: String,
    kind: RowKind,
    action: Action,
    frac: Option<f32>,
    toggle_on: bool,
    desc: &'static str,
    live: bool,
}

/// The critic-gated lighting switches (light_switches.rs) as toggles, as the Depth of Field
/// and Motion Blur rows are: each on as the player set it or, untouched, as the preset or
/// tier has it from the table. Compiled into the shaders at start, so each asks a restart.
fn light_switch_rows(c: &Ctx) -> Vec<SettingRow> {
    let (s, pd) = (c.settings, c.play_defaults);
    crate::light_switches::LIGHT_SWITCHES
        .iter()
        .map(|sw| {
            let on = s.features.effective_bool(sw.key, &s.performance.lighting, pd);
            SettingRow {
                label: sw.label,
                value: if on { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle(sw.key),
                frac: None,
                toggle_on: on,
                desc: sw.desc,
                live: false,
            }
        })
        .collect()
}

fn player_settings_rows(c: &Ctx) -> Vec<SettingRow> {
    let s = c.settings;
    let pl = &s.player;
    let pd = c.play_defaults;
    let detail = |lvl: usize| settings::DETAIL_TIERS[lvl.min(3)].to_string();

    match c.player_tab {
        // (then the lighting switches' rows, `light_switch_rows`)
        PlayerSettingsTab::Graphics => [vec![
            SettingRow {
                label: "Graphics Quality",
                value: s.graphics_preset_label().to_string(),
                kind: RowKind::Preset,
                action: Action::PlayerCycle("preset", 0),
                frac: None,
                toggle_on: false,
                desc: "Automatically tunes natural lighting, architecture, reflections, shadows, and draw distance to match your computer's performance.",
                live: true,
            },
            SettingRow {
                label: "Display Mode",
                value: pl.display_mode_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("displayMode", 0),
                frac: None,
                toggle_on: false,
                desc: "Choose between exclusive fullscreen, seamless borderless window for fast multitasking, or a standard resizable window.",
                live: true,
            },
            SettingRow {
                label: "Resolution",
                value: pl.resolution_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("resolution", 0),
                frac: None,
                toggle_on: false,
                desc: "Controls the internal rendering resolution cap for the San Francisco viewport. Lowering resolution significantly improves frame rate.",
                live: true,
            },
            SettingRow {
                label: "V-Sync",
                value: if pl.vsync { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("vsync"),
                frac: None,
                toggle_on: pl.vsync,
                desc: "Synchronizes frame presentation with your monitor's refresh rate to eliminate horizontal screen tearing during fast movement.",
                live: true,
            },
            SettingRow {
                label: "Shadow Quality",
                value: detail(s.shadow_quality_level(pd)),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("shadows", 0),
                frac: None,
                toggle_on: false,
                desc: "Adjusts sun shadow sharpness, cascade blending, and soft penumbra filtering across San Francisco streets and towers.",
                live: true,
            },
            SettingRow {
                label: "Reflections & Lighting",
                value: detail(s.lighting_quality_level(pd)),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("lighting", 0),
                frac: None,
                toggle_on: false,
                desc: "Scales natural coastal atmosphere, volumetric cloudscape, bay reflections, and indirect sunlit street bounce.",
                live: false,
            },
            SettingRow {
                label: "World & Building Detail",
                value: detail(s.world_detail_level(pd)),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("world", 0),
                frac: None,
                toggle_on: false,
                desc: "Controls architectural facade depth, weathered asphalt shading, bridge structures, and horizon draw distance across the city.",
                live: false,
            },
            SettingRow {
                label: "Foliage & Street Trees",
                value: detail(s.foliage_detail_level(pd)),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("foliage", 0),
                frac: None,
                toggle_on: false,
                desc: "Sets leaf lighting, park canopy richness, and city-surveyed street tree density along avenues and hillsides.",
                live: false,
            },
            SettingRow {
                label: "Traffic & Crowd Density",
                value: format!("{}%", (pl.traffic_density * 100.0).round() as i32),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("trafficDensity"),
                frac: Some(((pl.traffic_density - 0.20) / 0.80) as f32),
                toggle_on: false,
                desc: "Controls the density of neighborhood pedestrians and moving traffic across San Francisco corridors.",
                live: true,
            },
            SettingRow {
                label: "Field of View",
                value: format!("{}\u{b0}", pl.fov_deg.round() as i32),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("fov"),
                frac: Some(((pl.fov_deg - 60.0) / 45.0) as f32),
                toggle_on: false,
                desc: "Widens or narrows the camera perspective while walking and driving through downtown corridors.",
                live: true,
            },
        ], light_switch_rows(c)].into_iter().flatten().collect(),
        PlayerSettingsTab::Display => vec![
            SettingRow {
                label: "Display Mode",
                value: pl.display_mode_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("displayMode", 0),
                frac: None,
                toggle_on: false,
                desc: "Switch between Fullscreen, Borderless Window, and Windowed presentation.",
                live: true,
            },
            SettingRow {
                label: "Resolution",
                value: pl.resolution_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("resolution", 0),
                frac: None,
                toggle_on: false,
                desc: "Sets the target rendering resolution for crisp skyline silhouettes and street readability.",
                live: true,
            },
            SettingRow {
                label: "HDR Output",
                value: pl.hdr_mode.to_ascii_uppercase(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("hdrMode", 0),
                frac: None,
                toggle_on: false,
                desc: "Auto follows the display. On requests HDR where supported. Off uses SDR. Restart the game to switch output modes.",
                live: false,
            },
            SettingRow {
                label: "HDR Peak Brightness",
                value: if pl.hdr_peak == 0.0 { "Auto".into() } else { format!("{:.1}×", pl.hdr_peak) },
                kind: RowKind::Slider,
                action: Action::PlayerSlider("hdrPeak"),
                frac: Some((pl.hdr_peak_step() / settings::HDR_PEAK_STEPS) as f32),
                toggle_on: false,
                desc: "Limit bright highlights relative to SDR white. Move all the way left for Auto to use the display’s available brightness.",
                live: true,
            },
            SettingRow {
                label: "HDR Paper White",
                value: format!("{:.0}%", pl.hdr_paper_white * 100.0),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("hdrPaperWhite"),
                frac: Some((pl.hdr_paper_white - 0.50) as f32),
                toggle_on: false,
                desc: "Set the brightness of ordinary white surfaces. Start at 100% and adjust until a sunlit wall looks comfortable.",
                live: true,
            },
            SettingRow {
                label: "HDR UI Brightness",
                value: format!("{:.0}%", pl.hdr_ui_brightness * 100.0),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("hdrUiBrightness"),
                frac: Some(((pl.hdr_ui_brightness - 0.50) / 0.50) as f32),
                toggle_on: false,
                desc: "Dim menus and the HUD independently of the scene. At 100%, white text matches SDR white.",
                live: true,
            },
            SettingRow {
                label: "Render Scale",
                value: format!("{}%", (s.performance.resolution_scale * 100.0).round() as i32),
                kind: RowKind::Slider,
                action: Action::ResScale,
                frac: Some(((s.performance.resolution_scale - 0.50) / 1.50).clamp(0.0, 1.0) as f32),
                toggle_on: false,
                desc: "Fine-tunes internal 3D rendering scale (50%\u{2013}200%) independently of the crisp native interface resolution. Values above 100% enable supersampling (SSAA).",
                live: c.startup.is_none_or(|st| st.ssaa_compiled || s.performance.resolution_scale <= 1.001),
            },
            SettingRow {
                label: "Dynamic Resolution",
                value: settings::option_label(&s.performance.dynamic_res).to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("dynamicRes", 0),
                frac: None,
                toggle_on: false,
                desc: "Automatically scales internal 3D resolution without stalling to hold a target frame rate (60\u{2013}120 fps). Off keeps fixed render scale.",
                live: c.startup.is_none_or(|st| st.drs_compiled),
            },
            SettingRow {
                label: "V-Sync",
                value: if pl.vsync { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("vsync"),
                frac: None,
                toggle_on: pl.vsync,
                desc: "Locks swapchain presentation to your display refresh to prevent tearing.",
                live: true,
            },
            SettingRow {
                label: "Frame Rate Cap",
                value: pl.fps_cap_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("fpsCap", 0),
                frac: None,
                toggle_on: false,
                desc: "Limits maximum frame rate to keep GPU temperatures and fan noise steady on laptops and desktops.",
                live: true,
            },
            SettingRow {
                label: "Field of View",
                value: format!("{}\u{b0}", pl.fov_deg.round() as i32),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("fov"),
                frac: Some(((pl.fov_deg - 60.0) / 45.0) as f32),
                toggle_on: false,
                desc: "Adjusts horizontal camera field of view between 60\u{b0} and 105\u{b0}.",
                live: true,
            },
            {
                let metalfx_sup = c.startup.is_none_or(|st| st.metalfx_supported);
                let eff_aa = s.effective_antialiasing_for(pd, metalfx_sup);
                SettingRow {
                    label: "Anti-Aliasing",
                    value: settings::option_label(eff_aa).to_string(),
                    kind: RowKind::Cycle,
                    action: Action::PlayerCycle("antialiasing", 0),
                    frac: None,
                    toggle_on: false,
                    desc: if metalfx_sup {
                        "MetalFX uses Apple hardware temporal upscaling & AA; TSR reconstructs crisp edges, cables, and distant brickwork; TAA uses standard temporal AA; CMAA2 smooths spatially with zero ghosting; Off disables AA."
                    } else {
                        "Temporal Super Resolution (TSR) reconstructs crisp edges, cables, and distant brickwork; TAA uses standard temporal anti-aliasing; CMAA2 smooths edges spatially with zero ghosting; Off disables AA."
                    },
                    live: c.startup.is_none_or(|st| match eff_aa {
                        "tsr" => st.tsr_compiled,
                        "metalfx" => st.metalfx_compiled,
                        _ => true,
                    }),
                }
            },
            SettingRow {
                label: "Brightness",
                value: format!("{}%", (pl.brightness * 100.0).round() as i32),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("brightness"),
                frac: Some(((pl.brightness - 0.50) / 1.0) as f32),
                toggle_on: false,
                desc: "Calibrates overall mid-tone luminance to match your monitor and room lighting.",
                live: true,
            },
            SettingRow {
                label: "Depth of Field",
                value: if s.features.effective_bool("dof", &s.performance.lighting, pd) { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("dof"),
                frac: None,
                toggle_on: s.features.effective_bool("dof", &s.performance.lighting, pd),
                desc: "Adds subtle thin-lens depth separation on close foreground objects and distant backgrounds while keeping streets and the HUD crisp.",
                live: true,
            },
            SettingRow {
                label: "Motion Blur",
                value: if s.features.effective_bool("motionBlur", &s.performance.lighting, pd) { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("motionBlur"),
                frac: None,
                toggle_on: s.features.effective_bool("motionBlur", &s.performance.lighting, pd),
                desc: "Applies subtle per-pixel camera and vehicle motion blur (180\u{b0} shutter, clamped) during fast pans and driving without blurring the HUD.",
                live: true,
            },
        ],
        PlayerSettingsTab::Audio => vec![
            SettingRow {
                label: "Master Volume",
                value: settings::format_audio_volume(s.audio_volume),
                kind: RowKind::Slider,
                action: Action::Volume,
                frac: Some(s.audio_volume as f32),
                toggle_on: false,
                desc: "Controls overall audio output level across the entire San Francisco soundscape.",
                live: true,
            },
            SettingRow {
                label: "City Ambience",
                value: settings::format_audio_volume(pl.ambience_vol),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("ambience"),
                frac: Some(pl.ambience_vol as f32),
                toggle_on: false,
                desc: "Balances coastal bay wind, harbor foghorns, distant city hum, and neighborhood atmosphere.",
                live: true,
            },
            SettingRow {
                label: "Vehicles & Traffic",
                value: settings::format_audio_volume(pl.vehicles_vol),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("vehicles"),
                frac: Some(pl.vehicles_vol as f32),
                toggle_on: false,
                desc: "Adjusts engine acoustics, tyre roll on asphalt, and passing traffic along busy avenues.",
                live: true,
            },
            SettingRow {
                label: "Sound Effects",
                value: settings::format_audio_volume(s.audio_mix.sfx),
                kind: RowKind::Slider,
                action: Action::Mix("sfx"),
                frac: Some(s.audio_mix.sfx as f32),
                toggle_on: false,
                desc: "Footsteps, door latches, impacts, and tactile UI audio feedback.",
                live: true,
            },
            SettingRow {
                label: "Music",
                value: settings::format_audio_volume(s.audio_mix.music),
                kind: RowKind::Slider,
                action: Action::Mix("music"),
                frac: Some(s.audio_mix.music as f32),
                toggle_on: false,
                desc: "Controls ambient music and vehicle radio playback levels.",
                live: true,
            },
            SettingRow {
                label: "Mute When Unfocused",
                value: if pl.mute_unfocused { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("muteUnfocused"),
                frac: None,
                toggle_on: pl.mute_unfocused,
                desc: "Silences game audio automatically when you switch to another desktop window.",
                live: true,
            },
            SettingRow {
                label: "Spatial Audio",
                value: if pl.spatial_audio { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("spatialAudio"),
                frac: None,
                toggle_on: pl.spatial_audio,
                desc: "Enables 3D directional positioning for street traffic, waterfront waves, and urban landmarks.",
                live: true,
            },
        ],
        PlayerSettingsTab::Controls => vec![
            SettingRow {
                label: "Look Sensitivity",
                value: format!("{:.2}x", s.input.look_x),
                kind: RowKind::Slider,
                action: Action::Slider("lookX"),
                frac: Some(((s.input.look_x - settings::LOOK_RANGE.min) / (settings::LOOK_RANGE.max - settings::LOOK_RANGE.min)) as f32),
                toggle_on: false,
                desc: "Adjusts mouse camera turn speed while exploring San Francisco on foot.",
                live: true,
            },
            SettingRow {
                label: "Aim Sensitivity",
                value: format!("{:.2}x", s.input.aim_multiplier),
                kind: RowKind::Slider,
                action: Action::Slider("aimMultiplier"),
                frac: Some(((s.input.aim_multiplier - settings::AIM_RANGE.min) / (settings::AIM_RANGE.max - settings::AIM_RANGE.min)) as f32),
                toggle_on: false,
                desc: "Precision multiplier applied while focusing the camera or aiming.",
                live: true,
            },
            SettingRow {
                label: "Driving Sensitivity",
                value: format!("{:.2}x", pl.drive_sensitivity),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("driveSens"),
                frac: Some(((pl.drive_sensitivity - 0.2) / 2.8) as f32),
                toggle_on: false,
                desc: "Controls steering responsiveness and camera orbit speed while driving vehicles.",
                live: true,
            },
            SettingRow {
                label: "Head Motion",
                value: format!("{:.0} %", pl.head_motion_pct),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("headMotion"),
                frac: Some((pl.head_motion_pct / 100.0) as f32),
                toggle_on: false,
                desc: "How much the driver's head leans and dips in the first-person view. 0 % keeps it still.",
                live: true,
            },
            SettingRow {
                label: "Seat Field of View",
                value: format!("{:.0}\u{b0}", pl.seat_fov_deg),
                kind: RowKind::Slider,
                action: Action::PlayerSlider("seatFov"),
                frac: Some(((pl.seat_fov_deg - 45.0) / 40.0) as f32),
                toggle_on: false,
                desc: "Width of the view from the driver's seat.",
                live: true,
            },
            SettingRow {
                label: "Invert Y-Axis",
                value: if s.input.invert_y { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::InvertY,
                frac: None,
                toggle_on: s.input.invert_y,
                desc: "Reverses vertical camera pitch when moving the mouse up or down.",
                live: true,
            },
            SettingRow {
                label: "Interact",
                value: pl.interaction_key().into(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("interactionKey", 0),
                frac: None,
                toggle_on: false,
                desc: "Use the same key to read signs, use objects, talk, and enter or leave vehicles.",
                live: true,
            },
            SettingRow {
                label: "Sprint Mode",
                value: if pl.sprint_toggle { "Toggle".into() } else { "Hold".into() },
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("sprintToggle", 0),
                frac: None,
                toggle_on: false,
                desc: "Choose whether Shift holds sprint continuously or toggles sprint on press.",
                live: true,
            },
        ],
        PlayerSettingsTab::Interface => vec![
            SettingRow {
                label: "HUD Visibility",
                value: pl.hud_visibility_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("hudVisibility", 0),
                frac: None,
                toggle_on: false,
                desc: "Choose the full interface, minimal prompts and instruments, or a hidden HUD.",
                live: true,
            },
            SettingRow {
                label: if c.context_hud { "Walking minimap" } else { "Minimap" },
                value: if pl.show_minimap { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("showMinimap"),
                frac: None,
                toggle_on: pl.show_minimap,
                desc: if c.context_hud { "Show marked routes on foot. The driving minimap stays on in Full and Minimal." } else { "Show the minimap while exploring." },
                live: true,
            },
            SettingRow {
                label: "Compass Ribbon",
                value: if pl.show_compass { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("showCompass"),
                frac: None,
                toggle_on: pl.show_compass,
                desc: "Displays the top-center translucent compass ribbon and current street name.",
                live: true,
            },
            SettingRow {
                label: "Speed Units",
                value: if pl.speed_mph { "MPH".into() } else { "KM/H".into() },
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("speedMph", 0),
                frac: None,
                toggle_on: false,
                desc: "Selects Miles Per Hour (MPH) or Kilometres Per Hour (KM/H) on the driving speedometer.",
                live: true,
            },
            SettingRow {
                label: "Key Prompts",
                value: if pl.show_prompts { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("showPrompts"),
                frac: None,
                toggle_on: pl.show_prompts,
                desc: "Shows contextual interaction hints like entering vehicles and opening doors.",
                live: true,
            },
            SettingRow {
                label: "Performance Readout",
                value: pl.perf_readout_label().to_string(),
                kind: RowKind::Cycle,
                action: Action::PlayerCycle("perfReadout", 0),
                frac: None,
                toggle_on: false,
                desc: "Overlays a quiet real-time frame rate counter in the corner of the viewport.",
                live: true,
            },
            SettingRow {
                label: "DevLogs Mode",
                value: if pl.devlogs { "ON".into() } else { "OFF".into() },
                kind: RowKind::Toggle,
                action: Action::PlayerToggle("devlogs"),
                frac: None,
                toggle_on: pl.devlogs,
                desc: "Streams all engine debug logs (perf, GPU, streaming, assets, sim, UI) and displays a live log drawer [F9].",
                live: true,
            },
        ],
    }
}

/// Full-screen Frosted-Glass Player Settings screen matching `ref_settings_graphics_v2` 1:1.
fn player_settings_screen(p: &mut Painter, c: &mut Ctx, in_pause: bool) {
    let (w, h) = (c.vp.w, c.vp.h);

    // 1. Full-screen frosted-glass backdrop over blurred 3D golden-hour downtown SF.
    p.glass(Rect::new(0.0, 0.0, w, h), 0.0, rgba(16, 18, 24, 0.56), 0.0, 0.0);
    // Very subtle radial edge darkening for depth and focus.
    p.linear_dithered(
        Rect::new(0.0, 0.0, w, h),
        Dir::ToBottom,
        &[(0.0, rgba(8, 11, 17, 0.34)), (0.18, rgba(8, 11, 17, 0.0)), (0.85, rgba(8, 11, 17, 0.0)), (1.0, rgba(8, 11, 17, 0.38))],
    );

    let mx = c.len(Len::Clamp(theme::px(36.0), theme::vw(4.8), theme::px(92.0)));
    let top = c.len(Len::Clamp(theme::px(22.0), theme::vh(3.8), theme::px(42.0)));
    let content_w = w - 2.0 * mx;

    // 2. Top Header: `SETTINGS` micro-eyebrow + 5 horizontal tabs + `RESUME / CLOSE` (or `BACK`).
    let eb_st = st(Stack::Pause, 500, c.len(Len::Clamp(theme::px(10.5), theme::vw(0.72), theme::px(13.0)))).tracking(0.10).upper();
    let eb_b = p.text.baseline(eb_st, top, 1.1);
    p.text(mx, eb_b, "Settings", eb_st, rgba(182, 192, 204, 0.72));

    let tab_y = top + eb_st.size * 1.1 + c.len(Len::Clamp(theme::px(6.0), theme::vh(1.0), theme::px(10.0)));
    let tab_sz = c.len(Len::Clamp(theme::px(15.5), theme::vw(1.22), theme::px(22.0)));
    let tab_gap = c.len(Len::Clamp(theme::px(20.0), theme::vw(2.2), theme::px(38.0)));
    let header_bottom = tab_y + tab_sz * 1.15 + c.len(Len::Clamp(theme::px(14.0), theme::vh(2.0), theme::px(22.0)));

    let mut tx = mx;
    for tab in PlayerSettingsTab::ALL {
        let on = c.player_tab == tab;
        let ts = st(Stack::PauseCondensed, if on { 600 } else { 400 }, tab_sz).tracking(0.05).upper();
        let tw = p.text_width(tab.label(), ts);
        let tr = Rect::new(tx - 4.0, tab_y - 4.0, tw + 8.0, header_bottom - tab_y + 4.0);
        let idx = c.hit(tr, Action::PlayerTab(tab), true);
        let hv = c.hover(idx) > 0.35 || c.focused(idx);
        let col = if on {
            theme::hex(0xf6f4ef)
        } else if hv {
            rgba(220, 228, 238, 0.90)
        } else {
            rgba(154, 164, 178, 0.76)
        };
        let tb = p.text.baseline(ts, tab_y, 1.12);
        p.text(tx, tb, tab.label(), ts, col);
        if on {
            let ul = Rect::new(tx, header_bottom - 3.5, tw, 3.5);
            p.shadow(ul, 1.5, 0.0, 7.0, ds::ACCENT.alpha(0.65));
            p.rrect(ul, 1.5, ds::ACCENT);
        }
        tx += tw + tab_gap;
    }

    // Far-right header action: `RESUME / CLOSE` (Pause) or `BACK` (Title).
    let close_lbl = if in_pause { "Resume / Close" } else { "Back" };
    let close_st = st(Stack::Pause, 500, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.78), theme::px(14.0)))).tracking(0.08).upper();
    let close_w = p.text_width(close_lbl, close_st);
    let close_r = Rect::new(mx + content_w - close_w - 14.0, top - 4.0, close_w + 18.0, 32.0);
    let close_act = if in_pause { Action::Resume } else { Action::Back };
    let cidx = c.hit(close_r, close_act, true);
    let chv = c.hover(cidx) > 0.35 || c.focused(cidx);
    let cb = p.text.baseline(close_st, top, 1.15);
    p.text(mx + content_w - close_w, cb, close_lbl, close_st, if chv { ds::INK } else { rgba(212, 220, 230, 0.86) });

    // Full-width subtle horizontal hairline beneath header.
    p.rect(Rect::new(0.0, header_bottom, w, 1.0), rgba(255, 255, 255, 0.13));

    // 3. Two-Column Layout: Left Setting Rows (~54.5%), Right Frosted Inspection Card (~41%).
    let body_top = header_bottom + c.len(Len::Clamp(theme::px(18.0), theme::vh(3.6), theme::px(42.0)));
    let foot_h = 30.0;
    let foot_y = h - c.len(Len::Clamp(theme::px(22.0), theme::vh(3.2), theme::px(36.0))) - foot_h;
    let avail_h = (foot_y - 16.0 - body_top).max(260.0);

    let col_gap = c.len(Len::Clamp(theme::px(26.0), theme::vw(3.3), theme::px(60.0)));
    let left_w = ((content_w - col_gap) * 0.56).round();
    let right_x = mx + left_w + col_gap;
    let right_w = (content_w - left_w - col_gap).max(260.0);

    let mut rows = player_settings_rows(c);
    if c.context_hud {
        rows.retain(|row| row.action != Action::PlayerToggle("showCompass"));
    }
    let row_count = rows.len().max(1);
    let visible_slots = (row_count as f32).clamp(10.0, 11.0);
    let row_h = ((avail_h / visible_slots).clamp(44.0, 76.0)).floor();
    let total_h = row_count as f32 * row_h;
    c.scroll_max = (total_h - avail_h).max(0.0);

    // Determine which row is currently inspected (hovered > focused > row 0).
    let first_row_focus_idx = c.hits.iter().filter(|h| h.focusable).count();
    let inspected_row = if let Some(hv) = c.hover {
        if hv >= first_row_focus_idx && hv < first_row_focus_idx + rows.len() {
            hv - first_row_focus_idx
        } else if let Some(fc) = c.focus {
            if fc >= first_row_focus_idx && fc < first_row_focus_idx + rows.len() {
                fc - first_row_focus_idx
            } else {
                0
            }
        } else {
            0
        }
    } else if let Some(fc) = c.focus {
        if fc >= first_row_focus_idx && fc < first_row_focus_idx + rows.len() {
            fc - first_row_focus_idx
        } else {
            0
        }
    } else {
        0
    };

    let lbl_sz = c.len(Len::Clamp(theme::px(14.5), theme::vw(1.08), theme::px(19.5)));
    let val_sz = c.len(Len::Clamp(theme::px(14.0), theme::vw(1.04), theme::px(18.5)));
    let lbl_st = st(Stack::Pause, 400, lbl_sz);
    let val_st = st(Stack::Pause, 500, val_sz);
    let mono_st = st(Stack::HudMono, 500, val_sz * 0.94);

    // Left column: borderless hairline-separated rows, scissored so scrolling tabs stay clear of the footer bar.
    let mut ry = body_top - c.scroll;
    let list_bottom = body_top + avail_h;
    let ctl_center_x = mx + left_w - c.len(Len::Clamp(theme::px(110.0), theme::vw(9.5), theme::px(168.0)));
    let ctl_right_x = mx + left_w - 18.0;
    let screen = [w, h];
    p.set_scissor(Some(Rect::new(mx - 4.0, body_top - 2.0, left_w + 8.0, avail_h + 4.0)), screen);

    for (i, row) in rows.iter().enumerate() {
        let rr = Rect::new(mx, ry, left_w, row_h);
        let visible = ry + row_h > body_top && ry < list_bottom;
        let hit_rr = if visible {
            let y0 = ry.max(body_top);
            let y1 = (ry + row_h).min(list_bottom);
            Rect::new(mx, y0, left_w, (y1 - y0).max(0.0))
        } else {
            Rect::new(0.0, 0.0, 0.0, 0.0)
        };
        let idx = c.hit(hit_rr, row.action, true);
        let active = i == inspected_row;
        if !visible {
            let _ = idx;
            ry += row_h;
            continue;
        }

        // Only the hovered/active row gets a frosted surface wash, subtle outer rim & 3.5px copper left bar.
        if active {
            p.rrect(rr, 7.0, rgba(255, 255, 255, 0.065));
            p.rrect_stroke(rr, 7.0, 1.0, rgba(255, 255, 255, 0.16));
            let bar = Rect::new(rr.x + 0.5, rr.y + 1.0, 3.5, rr.h - 2.0);
            p.shadow(bar, 1.5, 0.0, 8.0, ds::ACCENT.alpha(0.60));
            p.rrect(bar, 1.5, ds::ACCENT);
        } else if i > 0 && i - 1 != inspected_row {
            p.rect(Rect::new(mx, ry, left_w, 1.0), rgba(255, 255, 255, 0.09));
        }
        // Bottom hairline below every non-active row (and below last row).
        if !active && i + 1 == rows.len() {
            p.rect(Rect::new(mx, ry + row_h, left_w, 1.0), rgba(255, 255, 255, 0.09));
        }

        // Left-aligned setting name.
        let lb = p.text.baseline(lbl_st, ry + (row_h - lbl_sz * 1.15) * 0.5, 1.15);
        p.text(mx + 22.0, lb, row.label, lbl_st, if active { theme::hex(0xffffff) } else { rgba(226, 232, 240, 0.90) });

        // Right-side control.
        match row.kind {
            RowKind::Preset => {
                // `< HIGH >` centered in right control zone + 4 horizontal tier pips underneath!
                let chev = 11.0;
                let vw = p.text_width(&row.value, val_st);
                let top_y = ry + (row_h - val_sz * 1.15 - 11.5) * 0.5;
                let vb = p.text.baseline(val_st, top_y, 1.15);
                let vx = ctl_center_x - vw * 0.5;
                let chev_y = top_y + (val_sz * 1.15 - chev) * 0.5;
                let chev_col = if active { rgba(235, 240, 248, 0.88) } else { rgba(176, 186, 198, 0.62) };
                let span_pad = 14.0;
                icons::chevron_left(p, Rect::new(vx - span_pad - chev, chev_y, chev, chev), chev_col);
                p.text(vx, vb, &row.value, val_st, theme::hex(0xf8f6f1));
                icons::chevron_right(p, Rect::new(vx + vw + span_pad, chev_y, chev, chev), chev_col);

                // 4 tiny horizontal tier pips directly beneath the preset value.
                let pip_w = 18.0;
                let pip_h = 3.5;
                let pip_gap = 6.0;
                let pips_total = 4.0 * pip_w + 3.0 * pip_gap;
                let pip_x0 = ctl_center_x - pips_total * 0.5;
                let pip_y = top_y + val_sz * 1.15 + 4.5;
                let active_tier = c.settings.graphics_preset_index();
                for t_i in 0..4 {
                    let pr = Rect::new(pip_x0 + t_i as f32 * (pip_w + pip_gap), pip_y, pip_w, pip_h);
                    let is_cur = active_tier == Some(t_i);
                    if is_cur {
                        p.shadow(pr, 1.75, 0.0, 6.0, ds::ACCENT.alpha(0.70));
                        p.rrect(pr, 1.75, ds::ACCENT);
                    } else {
                        p.rrect(pr, 1.75, rgba(255, 255, 255, 0.22));
                    }
                }
            }
            RowKind::Cycle => {
                let chev = 11.0;
                let vw = p.text_width(&row.value, val_st);
                let top_y = ry + (row_h - val_sz * 1.15) * 0.5;
                let vb = p.text.baseline(val_st, top_y, 1.15);
                let vx = ctl_center_x - vw * 0.5;
                let chev_y = top_y + (val_sz * 1.15 - chev) * 0.5;
                let chev_col = if active { rgba(235, 240, 248, 0.88) } else { rgba(176, 186, 198, 0.58) };
                let span_pad = 14.0;
                icons::chevron_left(p, Rect::new(vx - span_pad - chev, chev_y, chev, chev), chev_col);
                p.text(vx, vb, &row.value, val_st, if active { theme::hex(0xffffff) } else { rgba(226, 232, 240, 0.90) });
                icons::chevron_right(p, Rect::new(vx + vw + span_pad, chev_y, chev, chev), chev_col);
            }
            RowKind::Toggle => {
                let sw_x = ctl_right_x - 48.0;
                let cy = ry + row_h * 0.5;
                ref_toggle_switch(p, sw_x, cy, row.toggle_on);
                let tw = p.text_width(&row.value, val_st);
                let vb = p.text.baseline(val_st, ry + (row_h - val_sz * 1.15) * 0.5, 1.15);
                p.text(sw_x - 14.0 - tw, vb, &row.value, val_st, if row.toggle_on { theme::hex(0xf4f2ed) } else { rgba(176, 186, 198, 0.72) });
            }
            RowKind::Slider => {
                let vw = p.text_width(&row.value, mono_st);
                let vb = p.text.baseline(mono_st, ry + (row_h - mono_st.size * 1.15) * 0.5, 1.15);
                p.text(ctl_right_x - vw, vb, &row.value, mono_st, theme::hex(0xf4f2ed));
                let sl_w = c.len(Len::Clamp(theme::px(136.0), theme::vw(12.2), theme::px(220.0)));
                let sl_x = ctl_right_x - 62.0 - sl_w;
                let sl_r = Rect::new(sl_x, ry, sl_w, row_h);
                // Replace the row's click hit rect for precise mouse slider dragging!
                if let Some(last) = c.hits.last_mut() {
                    last.rect = sl_r;
                }
                ref_slider(p, sl_x, ry + row_h * 0.5, sl_w, row.frac.unwrap_or(0.5), active);
            }
        }
        let _ = idx;
        ry += row_h;
    }
    p.set_scissor(None, screen);

    // 4. Right Column: Elevated Frosted-Glass Inspection & Live Preview Card (consistent height across all 5 tabs).
    let card_h = (visible_slots * row_h).min(avail_h).max(400.0);
    let card = Rect::new(right_x, body_top, right_w, card_h);
    p.shadow(card, 14.0, 10.0, 22.0, rgba(3, 5, 10, 0.52));
    p.glass(card, 14.0, rgba(24, 28, 36, 0.68), 0.16, 0.12);

    let pad = c.len(Len::Clamp(theme::px(16.0), theme::vw(1.4), theme::px(24.0)));
    let ix = card.x + pad;
    let iw = card.w - 2.0 * pad;
    let mut iy = card.y + pad;

    // 4a. Top 16:9 Live Unblurred San Francisco Preview Window (`r = 10`).
    let img_h = (iw * 9.0 / 16.0).min(card.h * 0.49).round();
    let img_r = Rect::new(ix, iy, iw, img_h);
    p.rrect(img_r, 10.0, ds::CANVAS_DEEP);
    if c.scene_preview && c.preview_image != 0 {
        p.image(img_r, c.preview_image, [0.0, 0.0, 1.0, 1.0], 10.0, 1.0);
    } else if let Some(m) = c.map.as_ref() {
        if m.title_image != 0 {
            p.image(img_r, m.title_image, [0.12, 0.12, 0.88, 0.88], 10.0, 1.0);
        }
    }
    p.rrect_stroke(img_r, 10.0, 1.0, rgba(255, 255, 255, 0.14));

    // Bottom-left translucent pill badge inside preview image (e.g. `HIGH PRESET`).
    let badge_text = match c.player_tab {
        PlayerSettingsTab::Graphics => format!("{} PRESET", c.settings.graphics_preset_label()),
        PlayerSettingsTab::Display => match c.hdr {
            Some(hdr) => format!("HDR · {:.2}× SDR WHITE", hdr.peak),
            None => format!("SDR · {}", c.settings.player.resolution_label().to_uppercase()),
        },
        PlayerSettingsTab::Audio => "SAN FRANCISCO AUDIO MIX".to_string(),
        PlayerSettingsTab::Controls => "KEYBOARD & MOUSE".to_string(),
        PlayerSettingsTab::Interface => format!("HUD: {}", c.settings.player.hud_visibility_label().to_uppercase()),
    };
    let bg_st = st(Stack::Pause, 500, c.len(Len::Clamp(theme::px(10.0), theme::vw(0.66), theme::px(11.5)))).tracking(0.06).upper();
    let bg_w = p.text_width(&badge_text, bg_st) + 22.0;
    let bg_h = 24.0;
    let bg_r = Rect::new(img_r.x + 12.0, img_r.bottom() - 12.0 - bg_h, bg_w.min(iw - 24.0), bg_h);
    p.rrect(bg_r, 12.0, rgba(12, 16, 22, 0.72));
    p.rrect_stroke(bg_r, 12.0, 1.0, rgba(255, 255, 255, 0.14));
    let bg_b = p.text.baseline(bg_st, bg_r.y + (bg_h - bg_st.size * 1.1) * 0.5, 1.1);
    p.text(bg_r.x + 11.0, bg_b, &badge_text, bg_st, rgba(236, 240, 246, 0.92));

    iy += img_h + c.len(Len::Clamp(theme::px(16.0), theme::vh(2.2), theme::px(24.0)));

    // 4b. Middle Dynamic Heading & Plain-English Description.
    let active_row = rows.get(inspected_row).unwrap_or(&rows[0]);
    let head_sz = c.len(Len::Clamp(theme::px(19.0), theme::vw(1.55), theme::px(27.0)));
    let head_st = st(Stack::PauseCondensed, 500, head_sz);
    let desc_sz = c.len(Len::Clamp(theme::px(12.5), theme::vw(0.88), theme::px(15.0)));
    let desc_st = st(Stack::Pause, 400, desc_sz);
    let hb = p.text.baseline(head_st, iy, 1.15);
    p.text(ix, hb, active_row.label, head_st, theme::hex(0xf6f4ef));
    iy += head_sz * 1.15 + 10.0;
    let desc_h = paragraph(p, ix, iy, iw, active_row.desc, desc_st, 1.44, rgba(176, 186, 198, 0.86));
    iy += desc_h + 12.0;

    // Contextual live summary block inside the right card so every tab feels balanced and informative.
    let footer_st = st(Stack::Pause, 400, c.len(Len::Clamp(theme::px(11.5), theme::vw(0.80), theme::px(13.5))));
    let footer_y = card.bottom() - pad - footer_st.size * 1.15;
    let fb = p.text.baseline(footer_st, footer_y, 1.15);
    let show_gpu_meter = matches!(c.player_tab, PlayerSettingsTab::Graphics | PlayerSettingsTab::Display);
    let lower_limit = if show_gpu_meter { footer_y - 54.0 } else { footer_y - 22.0 };
    let sec_hdr = st(Stack::Pause, 600, 11.0).tracking(0.10).upper();

    match c.player_tab {
        PlayerSettingsTab::Controls if lower_limit - iy > 96.0 => {
            p.rect(Rect::new(ix, iy, iw, 1.0), rgba(255, 255, 255, 0.08));
            iy += 12.0;
            let kb_b = p.text.baseline(sec_hdr, iy, 1.1);
            p.text(ix, kb_b, "Keybindings", sec_hdr, ds::ACCENT);
            iy += 20.0;
            let bindings = [
                ("WASD", "Move / Drive"),
                ("Shift", "Sprint"),
                (c.settings.player.interaction_key(), "Interact"),
                ("P", "Photo Mode"),
                ("M", "City Map"),
                ("Esc", "Pause Menu"),
            ];
            let half_w = iw * 0.5;
            let row_step = if lower_limit - iy > 102.0 { 28.0 } else { 24.0 };
            let k_st = st(Stack::HudMono, 600, 11.0);
            let l_st = st(Stack::Pause, 400, 12.0);
            for (bi, (k, lbl)) in bindings.iter().enumerate() {
                let bx = ix + (bi % 2) as f32 * half_w;
                let by = iy + (bi / 2) as f32 * row_step;
                let kt_w = p.text_width(k, k_st);
                let kw = (kt_w + 12.0).max(28.0);
                let kr = Rect::new(bx, by, kw, 20.0);
                p.rrect(kr, 4.0, rgba(10, 14, 21, 0.72));
                p.rrect_stroke(kr, 4.0, 1.0, rgba(255, 255, 255, 0.14));
                let b1 = p.text.baseline(k_st, kr.y + (20.0 - k_st.size * 1.1) * 0.5, 1.1);
                p.text(kr.x + (kw - kt_w) * 0.5, b1, k, k_st, ds::INK);
                let b2 = p.text.baseline(l_st, kr.y + (20.0 - l_st.size * 1.1) * 0.5, 1.1);
                p.text(kr.right() + 9.0, b2, lbl, l_st, ds::INK_SEC);
            }
        }
        PlayerSettingsTab::Audio if lower_limit - iy > 96.0 => {
            p.rect(Rect::new(ix, iy, iw, 1.0), rgba(255, 255, 255, 0.08));
            iy += 12.0;
            let hb2 = p.text.baseline(sec_hdr, iy, 1.1);
            p.text(ix, hb2, "Active City Sound Mix", sec_hdr, ds::ACCENT);
            iy += 20.0;
            let s = c.settings;
            let channels: [(&str, f32); 4] = [
                ("Master", s.audio_volume as f32),
                ("Ambience", s.player.ambience_vol as f32),
                ("Vehicles", s.player.vehicles_vol as f32),
                ("Music", s.audio_mix.music as f32),
            ];
            let half_w = (iw - 18.0) * 0.5;
            let l_st = st(Stack::Pause, 400, 11.5);
            let m_st = st(Stack::HudMono, 500, 11.0);
            let step = if lower_limit - iy > 88.0 { 36.0 } else { 30.0 };
            for (ci, (name, frac)) in channels.iter().enumerate() {
                let bx = ix + (ci % 2) as f32 * (half_w + 18.0);
                let by = iy + (ci / 2) as f32 * step;
                let lb = p.text.baseline(l_st, by, 1.1);
                p.text(bx, lb, name, l_st, ds::INK_SEC);
                let pct = format!("{}%", (frac * 100.0).round() as i32);
                let pw = p.text_width(&pct, m_st);
                let pb = p.text.baseline(m_st, by, 1.1);
                p.text(bx + half_w - pw, pb, &pct, m_st, ds::INK);
                let tr = Rect::new(bx, by + 17.0, half_w, 4.0);
                p.rrect(tr, 2.0, rgba(255, 255, 255, 0.12));
                let fw = (half_w * frac.clamp(0.0, 1.0)).max(2.0);
                p.rrect(Rect::new(tr.x, tr.y, fw, tr.h), 2.0, ds::ACCENT.alpha(0.85));
            }
        }
        PlayerSettingsTab::Interface if lower_limit - iy > 96.0 => {
            p.rect(Rect::new(ix, iy, iw, 1.0), rgba(255, 255, 255, 0.08));
            iy += 12.0;
            let hb2 = p.text.baseline(sec_hdr, iy, 1.1);
            p.text(ix, hb2, "Active HUD Modules", sec_hdr, ds::ACCENT);
            iy += 20.0;
            let pl = &c.settings.player;
            let modules: [(&str, &str, bool); 6] = [
                (if c.context_hud { "Walking map" } else { "Minimap" }, if !pl.show_minimap { "Hidden" } else if c.context_hud { "On route" } else { "Visible" }, pl.show_minimap),
                if c.context_hud { ("Clock", "Pause", true) } else { ("Compass", if pl.show_compass { "Visible" } else { "Hidden" }, pl.show_compass) },
                ("Speedometer", if pl.speed_mph { "MPH" } else { "KM/H" }, true),
                ("Key Prompts", if pl.show_prompts { "Enabled" } else { "Hidden" }, pl.show_prompts),
                ("Perf Readout", pl.perf_readout_label(), pl.perf_readout != "off"),
                ("DevLogs Mode", if pl.devlogs { "Active" } else { "Off" }, pl.devlogs),
            ];
            let half_w = (iw - 14.0) * 0.5;
            let show_rows = if lower_limit - iy >= 104.0 { 6 } else { 4 };
            let step = if lower_limit - iy > 116.0 { 32.0 } else { 29.0 };
            let l_st = st(Stack::Pause, 400, 11.5);
            let v_st = st(Stack::Pause, 500, 11.5);
            for (mi, (name, val, on)) in modules.iter().take(show_rows).enumerate() {
                let bx = ix + (mi % 2) as f32 * (half_w + 14.0);
                let by = iy + (mi / 2) as f32 * step;
                let chip = Rect::new(bx, by, half_w, 26.0);
                p.rrect(chip, 6.0, rgba(10, 14, 21, 0.50));
                p.rrect_stroke(chip, 6.0, 1.0, rgba(255, 255, 255, 0.08));
                p.ellipse(chip.x + 11.0, chip.y + 13.0, 3.0, 3.0, 0.0, if *on { ds::LIVE } else { ds::INK_MUTED });
                let lb = p.text.baseline(l_st, chip.y + (26.0 - l_st.size * 1.1) * 0.5, 1.1);
                p.text(chip.x + 20.0, lb, name, l_st, ds::INK_SEC);
                let vw = p.text_width(val, v_st);
                let vb = p.text.baseline(v_st, chip.y + (26.0 - v_st.size * 1.1) * 0.5, 1.1);
                p.text(chip.right() - 10.0 - vw, vb, val, v_st, if *on { ds::INK } else { ds::INK_MUTED });
            }
        }
        PlayerSettingsTab::Display if lower_limit - iy > 76.0 => {
            p.rect(Rect::new(ix, iy, iw, 1.0), rgba(255, 255, 255, 0.08));
            iy += 12.0;
            let hb2 = p.text.baseline(sec_hdr, iy, 1.1);
            p.text(ix, hb2, "Output Summary", sec_hdr, ds::ACCENT);
            iy += 20.0;
            let pl = &c.settings.player;
            let cells: [(&str, &str); 3] = [
                ("Mode", pl.display_mode_label()),
                ("Target", pl.fps_cap_label()),
                ("V-Sync", if pl.vsync { "Enabled" } else { "Off" }),
            ];
            let gap = 10.0;
            let cw = (iw - 2.0 * gap) / 3.0;
            let k_st = st(Stack::Pause, 500, 10.0).tracking(0.08).upper();
            let v_st = st(Stack::Pause, 500, 12.0);
            for (ci, (k, val)) in cells.iter().enumerate() {
                let cr = Rect::new(ix + ci as f32 * (cw + gap), iy, cw, 40.0);
                p.rrect(cr, 6.0, rgba(10, 14, 21, 0.50));
                p.rrect_stroke(cr, 6.0, 1.0, rgba(255, 255, 255, 0.08));
                let kb = p.text.baseline(k_st, cr.y + 6.0, 1.1);
                p.text(cr.x + 10.0, kb, k, k_st, ds::INK_MUTED);
                let vb = p.text.baseline(v_st, cr.y + 20.0, 1.1);
                p.text(cr.x + 10.0, vb, val, v_st, ds::INK);
            }
        }
        _ => {}
    }

    // 4c. Bottom Hardware Impact Meter (on Graphics & Display) + Live/Restart Status Footer.

    if show_gpu_meter {
        let load = c.settings.gpu_load_estimate(c.play_defaults);
        let (load_tier, load_col, fps_target) = if load < 0.36 {
            ("LOW", ds::LIVE, "Target: 120+ FPS at 1080p")
        } else if load < 0.62 {
            ("MODERATE", theme::hex(0xd4b968), "Target: 90+ FPS at 1080p")
        } else if load < 0.84 {
            ("HIGH", ds::ACCENT, "Target: 60+ FPS at 1080p")
        } else {
            ("EXTREME", ds::CAUTION, "Target: 45\u{2013}60 FPS at 1080p")
        };
        let bar_h = 16.0;
        let load_st = st(Stack::Pause, 500, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.76), theme::px(13.0)))).tracking(0.05).upper();
        let bar_y = footer_y - 10.0 - bar_h;
        let lbl_y = bar_y - 8.0 - load_st.size * 1.15;

        let lb_b = p.text.baseline(load_st, lbl_y, 1.15);
        let pre_w = p.text(ix, lb_b, "Estimated GPU load: ", load_st, rgba(168, 178, 190, 0.84));
        p.text(ix + pre_w, lb_b, load_tier, load_st, load_col);

        // 4-segment gradient meter inside sleek rounded recessed trough with silky rounded left & right endcaps.
        let bar_r = Rect::new(ix, bar_y, iw, bar_h);
        p.rrect(bar_r, bar_h * 0.5, rgba(10, 13, 19, 0.78));
        let in_h = bar_h - 4.0;
        let cap_r = in_h * 0.5;
        let fill_w = ((iw - 4.0) * load).clamp(in_h + 4.0, iw - 4.0);
        let bar_cy = bar_y + bar_h * 0.5;
        let fill_x0 = ix + 2.0;
        let fill_x1 = fill_x0 + fill_w;
        // Rounded left cap (seafoam).
        p.ellipse(fill_x0 + cap_r, bar_cy, cap_r, cap_r, 0.0, theme::hex(0x4ec498));
        // Rounded right cap (interpolated active color).
        let tip_col = if load < 0.45 {
            theme::hex(0x88c284)
        } else if load < 0.78 {
            ds::ACCENT
        } else {
            theme::hex(0xe26f55)
        };
        p.ellipse(fill_x1 - cap_r, bar_cy, cap_r, cap_r, 0.0, tip_col);
        // Gradient body between left and right caps.
        let body_r = Rect::new(fill_x0 + cap_r, bar_y + 2.0, (fill_w - in_h).max(1.0), in_h);
        let screen = [w, h];
        p.set_scissor(Some(body_r), screen);
        p.linear(
            Rect::new(fill_x0, bar_y + 2.0, iw - 4.0, in_h),
            Dir::ToRight,
            &[
                (0.0, theme::hex(0x4ec498)),
                (0.45, theme::hex(0xb8c072)),
                (0.76, ds::ACCENT),
                (1.0, theme::hex(0xe26f55)),
            ],
        );
        p.set_scissor(None, screen);
        // 3 crisp vertical dark segment dividers at 25%, 50%, 75%.
        for seg in 1..4 {
            let sx = ix + iw * (seg as f32 / 4.0);
            p.rect(Rect::new(sx - 1.0, bar_y + 1.0, 2.0, bar_h - 2.0), rgba(14, 18, 25, 0.92));
        }
        p.rrect_stroke(bar_r, bar_h * 0.5, 1.0, rgba(255, 255, 255, 0.16));

        p.text(ix, fb, fps_target, footer_st, rgba(168, 178, 190, 0.84));
    } else {
        p.rect(Rect::new(ix, footer_y - 12.0, iw, 1.0), rgba(255, 255, 255, 0.09));
        let note_l = match c.player_tab {
            PlayerSettingsTab::Audio => "Changes update the live city mix immediately",
            PlayerSettingsTab::Controls => "Saved automatically to player profile",
            _ => "HUD layout updates immediately",
        };
        p.text(ix, fb, note_l, footer_st, rgba(168, 178, 190, 0.80));
    }

    let needs_restart = show_gpu_meter && (c.startup.is_some_and(|snap| c.settings.needs_restart(snap, c.play_defaults)) || !active_row.live);
    let (status_txt, status_dot) = if needs_restart {
        ("Restart Required", ds::ACCENT)
    } else if c.hdr.is_none() && matches!(active_row.action, Action::PlayerSlider("hdrPeak" | "hdrPaperWhite" | "hdrUiBrightness")) {
        ("Saved for HDR", ds::INK_SEC)
    } else {
        ("Applied Live", ds::LIVE)
    };
    let st_w = p.text_width(status_txt, footer_st);
    let st_x = card.right() - pad - st_w;
    p.ellipse(st_x - 10.0, footer_y + footer_st.size * 0.56, 3.8, 3.8, 0.0, status_dot);
    p.text(st_x, fb, status_txt, footer_st, rgba(206, 214, 224, 0.90));

    // 5. Bottom-Left Keybind Bar: `[ESC] Back` `[ENTER] Apply` `[R] Reset Defaults`.
    let mut kx = mx;
    let w_esc = keycap_pill(p, kx, foot_y, foot_h, "ESC", "Back");
    c.hit(Rect::new(kx, foot_y, w_esc, foot_h), Action::Back, false);
    kx += w_esc + 10.0;

    let w_ent = keycap_pill(p, kx, foot_y, foot_h, "ENTER", "Apply");
    c.hit(Rect::new(kx, foot_y, w_ent, foot_h), close_act, false);
    kx += w_ent + 10.0;

    let w_rst = keycap_pill(p, kx, foot_y, foot_h, "R", "Reset Defaults");
    c.hit(Rect::new(kx, foot_y, w_rst, foot_h), Action::ResetDefaults, false);
}

// ---------------------------------------------------------------------------
// 3. Pause Shell & Full-Bleed Interactive Map (1:1 to `ref_pause_map`)
// ---------------------------------------------------------------------------

fn game_time(hour: f32) -> String {
    let minute = (hour.rem_euclid(24.0) * 60.0).floor() as u32 % 1440;
    let h = minute / 60;
    format!("{}:{:02} {}", (h + 11) % 12 + 1, minute % 60, if h >= 12 { "PM" } else { "AM" })
}

fn pause_screen(p: &mut Painter, c: &mut Ctx) {
    // Settings inside Pause uses the full-screen frosted-glass Settings studio 1:1.
    if c.pause_tab == PauseTab::Settings {
        player_settings_screen(p, c, true);
        return;
    }

    let (w, h) = (c.vp.w, c.vp.h);
    let enter = c.anim(0.0, pause::OPEN_MS, theme::EASE);
    p.opacity = enter;

    match c.pause_tab {
        PauseTab::Map => pause_map_fullbleed(p, c),
        PauseTab::Quit => {
            p.glass(Rect::new(0.0, 0.0, w, h), 0.0, rgba(12, 16, 23, 0.64), 0.0, 0.0);
            draw_pause_top_nav(p, c);
            pause_quit(p, c, Rect::new(0.0, 96.0, w, h - 128.0));
        }
        PauseTab::Journal | PauseTab::Inventory | PauseTab::Garage => {
            p.glass(Rect::new(0.0, 0.0, w, h), 0.0, rgba(12, 16, 23, 0.64), 0.0, 0.0);
            draw_pause_top_nav(p, c);
            let (eyebrow, title_txt, lead, sub) = match c.pause_tab {
                PauseTab::Journal => ("Your story", "Journal", "Your next chapter is out there.", "Jobs and missions are not yet active in the native build."),
                PauseTab::Inventory => ("What you carry", "Inventory", "Nothing to show yet.", "Items and the city economy are not yet active in the native build."),
                _ => ("Your vehicles", "Garage", "No vehicles stored yet.", "Personal garage storage is not yet active in the native build."),
            };
            pause_sheet_empty(p, c, Rect::new(0.0, 96.0, w, h - 128.0), c.pause_tab, eyebrow, title_txt, lead, sub);
        }
        PauseTab::Settings => {}
    }

    p.opacity = 1.0;
}

/// Floating Rounded Frosted-Glass Top Navigation Bar (`ref_pause_map` 1:1).
fn draw_pause_top_nav(p: &mut Painter, c: &mut Ctx) {
    let w = c.vp.w;
    let margin = c.len(Len::Clamp(theme::px(18.0), theme::vw(1.6), theme::px(30.0)));
    let nav_h = c.len(Len::Clamp(theme::px(54.0), theme::vh(6.0), theme::px(66.0)));
    let nav_r = Rect::new(margin, margin * 0.85, w - 2.0 * margin, nav_h);

    p.shadow(nav_r, 14.0, 8.0, 20.0, rgba(2, 5, 10, 0.48));
    p.glass(nav_r, 14.0, rgba(24, 32, 44, 0.62), 0.16, 0.14);

    // Centered tabs: `MAP`, `GRAPHICS`, `AUDIO`, `CONTROLS` (1:1 to `ref_pause_map`).
    let tab_sz = c.len(Len::Clamp(theme::px(13.5), theme::vw(0.95), theme::px(17.5)));
    let tab_st = st(Stack::PauseCondensed, 500, tab_sz).tracking(0.08).upper();
    let tab_gap = c.len(Len::Clamp(theme::px(24.0), theme::vw(2.6), theme::px(48.0)));
    let tabs: [(&str, Action, bool); 4] = [
        ("Map", Action::Tab(PauseTab::Map), c.pause_tab == PauseTab::Map),
        ("Graphics", Action::PauseSettingsTab(PlayerSettingsTab::Graphics), false),
        ("Audio", Action::PauseSettingsTab(PlayerSettingsTab::Audio), false),
        ("Controls", Action::PauseSettingsTab(PlayerSettingsTab::Controls), false),
    ];
    let mut widths = [0.0f32; 4];
    let mut sum = 0.0;
    for (i, (lbl, _, _)) in tabs.iter().enumerate() {
        widths[i] = p.text_width(lbl, tab_st) + 16.0;
        sum += widths[i];
    }
    let total = sum + 3.0 * tab_gap;
    let mut tx = (nav_r.x + (nav_r.w - total) * 0.5).max(nav_r.x + 24.0);
    if c.context_hud {
        let text = game_time(c.hud.hour);
        let style = st(Stack::HudSans, 600, nav_h * 0.30);
        let width = p.text_width(&text, style);
        let x = nav_r.x + 20.0;
        let y = if x + width + 12.0 <= tx {
            nav_r.y + (nav_h - style.size * 1.15) * 0.5
        } else {
            nav_r.bottom() + 10.0
        };
        let baseline = p.text.baseline(style, y, 1.15);
        p.text_shadowed(x, baseline, &text, style, CLOCK_INK, 0.90);
    }
    for (i, (lbl, act, active)) in tabs.into_iter().enumerate() {
        let tw = widths[i];
        let tr = Rect::new(tx, nav_r.y, tw, nav_h);
        let idx = c.hit(tr, act, true);
        let hv = c.hover(idx) > 0.35 || c.focused(idx);
        let tb = p.text.baseline(tab_st, nav_r.y + (nav_h - tab_sz * 1.15) * 0.5, 1.15);
        let col = if active {
            theme::hex(0xffffff)
        } else if hv {
            rgba(232, 238, 246, 0.94)
        } else {
            rgba(168, 179, 194, 0.84)
        };
        p.text(tx + 8.0, tb, lbl, tab_st, col);
        if active {
            let ul = Rect::new(tx - 4.0, nav_r.bottom() - 3.5, tw + 8.0, 3.5);
            p.shadow(ul, 1.5, 0.0, 6.0, ds::ACCENT.alpha(0.65));
            p.rrect(ul, 1.5, ds::ACCENT);
        }
        tx += tw + tab_gap;
    }

    // Right: Crisp Misty-Ivory `RESUME` pill button + subtle `QUIT` text button (`ref_pause_map` 1:1).
    let act_sz = c.len(Len::Clamp(theme::px(13.0), theme::vw(0.88), theme::px(16.0)));
    let quit_st = st(Stack::PauseCondensed, 500, act_sz).tracking(0.08).upper();
    let res_st = st(Stack::PauseCondensed, 700, act_sz).tracking(0.08).upper();

    let quit_w = p.text_width("Quit", quit_st) + 20.0;
    let quit_r = Rect::new(nav_r.right() - 18.0 - quit_w, nav_r.y + (nav_h - 36.0) * 0.5, quit_w, 36.0);
    let qidx = c.hit(quit_r, Action::Quit, true);
    let qhv = c.hover(qidx) > 0.35 || c.focused(qidx) || c.pause_tab == PauseTab::Quit;
    let qb = p.text.baseline(quit_st, quit_r.y + (36.0 - act_sz * 1.12) * 0.5, 1.12);
    p.text(quit_r.x + 10.0, qb, "Quit", quit_st, if qhv { ds::CAUTION } else { rgba(176, 188, 204, 0.88) });

    let pill_h = c.len(Len::Clamp(theme::px(34.0), theme::vh(3.8), theme::px(42.0)));
    let res_w = p.text_width("Resume", res_st) + 42.0;
    let res_r = Rect::new(quit_r.x - 16.0 - res_w, nav_r.y + (nav_h - pill_h) * 0.5, res_w, pill_h);
    let ridx = c.hit(res_r, Action::Resume, true);
    let rhv = c.hover(ridx) > 0.35 || c.focused(ridx);
    p.shadow(res_r, pill_h * 0.5, 3.0, 10.0, rgba(2, 5, 10, 0.35));
    p.rrect(res_r, pill_h * 0.5, if rhv { theme::hex(0xffffff) } else { theme::hex(0xe4e9f0) });
    let rb = p.text.baseline(res_st, res_r.y + (pill_h - act_sz * 1.12) * 0.5, 1.12);
    p.text(res_r.x + 21.0, rb, "Resume", res_st, theme::hex(0x101620));
}

/// The pin's card (`Ui::map_teleport`): the street there and "Teleport here"
/// (`Action::MapTeleport`), and the host's note when the last teleport could
/// not land. Above the pin, or below it near the top; inside the window. On a
/// pinned place (`crate::pins`), its kind and its name in place of the street.
/// Measured ([`pin_card`]) before the place pins are laid out, which keep
/// clear of it, and drawn ([`map_pin_card`]) over the map. With a walking
/// speed (`MapPois::walk_mps`), the distance from the player and the walking
/// time at that speed, both in a straight line ([`walk_line`]).
struct PinCard<'a> {
    r: Rect,
    eyebrow: &'a str,
    street: &'a str,
    note: Option<&'a str>,
    /// The straight-line distance (m) and the walking speed (m/s).
    walk: Option<(f32, f32)>,
    eb_st: TextStyle,
    str_st: TextStyle,
    btn_st: TextStyle,
    note_st: TextStyle,
    act_sz: f32,
    btn_w: f32,
    btn_h: f32,
}

/// The card's text, styles and box for the pin at `world`, drawn at `at` px.
fn pin_card<'a>(p: &mut Painter, c: &Ctx<'a>, world: [f32; 2], at: [f32; 2]) -> PinCard<'a> {
    let streets = c.map.as_ref().map(|m| m.streets);
    let place = c.map_place.and_then(|i| c.map_places.get(i));
    let street = match place {
        Some(pl) => pl.name.as_str(),
        None => streets.and_then(|s| s.nearest(world[0], world[1], 120.0)).map_or("No street nearby", |(n, _)| n),
    };
    let eyebrow = place.map_or("Marked", |pl| pl.kind.label());
    let note = c.map_note;
    let target = place.map_or(world, |pl| pl.at);
    let walk = c.map.as_ref().and_then(|m| m.pois).map(|q| q.walk_mps).filter(|v| *v > 0.0).map(|v| ((target[0] - c.hud.player[0]).hypot(target[1] - c.hud.player[1]), v));
    let eb_st = st(Stack::Pause, 500, 11.0).tracking(0.10).upper();
    let str_st = st(Stack::Pause, 400, c.len(Len::Clamp(theme::px(13.0), theme::vw(0.90), theme::px(16.0))));
    let act_sz = c.len(Len::Clamp(theme::px(13.0), theme::vw(0.88), theme::px(16.0)));
    let btn_st = st(Stack::PauseCondensed, 700, act_sz).tracking(0.08).upper();
    let note_st = st(Stack::Pause, 400, 12.0);
    let pad = PIN_CARD_PAD;
    let btn_h = c.len(Len::Clamp(theme::px(32.0), theme::vh(3.6), theme::px(40.0)));
    let btn_w = p.text_width("Teleport here", btn_st) + 40.0;
    let mut inner_w = p.text_width(street, str_st).max(btn_w).max(p.text_width(eyebrow, eb_st));
    if let Some(n) = note {
        inner_w = inner_w.max(p.text_width(n, note_st));
    }
    if let Some((d, v)) = walk {
        inner_w = inner_w.max(p.text_width(&walk_line(d, v), note_st));
    }
    let card_w = inner_w + pad * 2.0;
    let note_h = note.map_or(0.0, |_| 8.0 + note_st.size * 1.2);
    let walk_h = walk.map_or(0.0, |_| 4.0 + note_st.size * 1.2);
    let card_h = pad + eb_st.size * 1.1 + 4.0 + str_st.size * 1.15 + walk_h + 10.0 + btn_h + note_h + pad;
    let (w, h) = (c.vp.w, c.vp.h);
    let (edge, top_clear, gap) = (16.0, 96.0, 22.0);
    let above = at[1] - gap - card_h;
    let y = if above >= top_clear { above } else { at[1] + gap };
    let y = y.min(h - edge - card_h).max(0.0);
    let x = (at[0] - card_w * 0.5).min(w - edge - card_w).max(edge);
    let r = Rect::new(x, y, card_w, card_h);
    PinCard { r, eyebrow, street, note, walk, eb_st, str_st, btn_st, note_st, act_sz, btn_w, btn_h }
}

/// The card's distance and walking time: "0.4 mi · 9 min walk" (feet under a
/// tenth of a mile), `d` metres in a straight line at `mps`, the minutes rounded up.
pub(crate) fn walk_line(d: f32, mps: f32) -> String {
    const FT: f32 = 0.3048;
    const MILE: f32 = 1609.344;
    let dist = if d >= 0.1 * MILE { format!("{:.1} mi", d / MILE) } else { format!("{} ft", ((d / FT) / 10.0).round() as i32 * 10) };
    let min = (d / mps.max(0.1) / 60.0).ceil().max(1.0) as i32;
    let time = if min >= 60 { format!("{} h {} min", min / 60, min % 60) } else { format!("{min} min") };
    format!("{dist} \u{b7} {time} walk")
}

/// The pin card's inner margin, px.
const PIN_CARD_PAD: f32 = 16.0;

fn map_pin_card(p: &mut Painter, c: &mut Ctx, card: &PinCard) {
    let PinCard { r, eyebrow, street, note, walk, eb_st, str_st, btn_st, note_st, act_sz, btn_w, btn_h } = *card;
    let pad = PIN_CARD_PAD;
    p.shadow(r, 12.0, 8.0, 20.0, rgba(2, 5, 10, 0.50));
    p.glass(r, 12.0, rgba(24, 32, 44, 0.70), 0.16, 0.14);
    let mut cy = r.y + pad;
    let b0 = p.text.baseline(eb_st, cy, 1.1);
    p.text(r.x + pad, b0, eyebrow, eb_st, rgba(168, 180, 196, 0.84));
    cy += eb_st.size * 1.1 + 4.0;
    let b1 = p.text.baseline(str_st, cy, 1.15);
    p.text(r.x + pad, b1, street, str_st, theme::hex(0xf8f6f2));
    cy += str_st.size * 1.15;
    if let Some((d, v)) = walk {
        cy += 4.0;
        let b = p.text.baseline(note_st, cy, 1.2);
        p.text(r.x + pad, b, &walk_line(d, v), note_st, ds::INK_SEC);
        cy += note_st.size * 1.2;
    }
    cy += 10.0;
    let br = Rect::new(r.x + pad, cy, btn_w, btn_h);
    let idx = c.hit(br, Action::MapTeleport, true);
    let hv = c.hover(idx) > 0.35 || c.focused(idx);
    p.rrect(br, btn_h * 0.5, if hv { theme::hex(0xffffff) } else { theme::hex(0xe4e9f0) });
    let bb = p.text.baseline(btn_st, br.y + (btn_h - act_sz * 1.12) * 0.5, 1.12);
    p.text(br.x + 20.0, bb, "Teleport here", btn_st, theme::hex(0x101620));
    if let Some(n) = note {
        let b = p.text.baseline(note_st, cy + btn_h + 8.0, 1.2);
        p.text(r.x + pad, b, n, note_st, ds::CAUTION);
    }
}

fn map_badge_fits(badge: Rect, drawn: &[Rect], declutter: bool) -> bool {
    !declutter || !drawn.iter().any(|q| crate::pins::overlaps(badge, *q))
}

fn pause_map_fullbleed(p: &mut Painter, c: &mut Ctx) {
    let (w, h) = (c.vp.w, c.vp.h);
    let pane = Rect::new(0.0, 0.0, w, h);
    c.pause_pane = pane;
    c.hit(pane, Action::MapPane, false);
    c.map_pin_layout.clear();

    // 1. Full-bleed edge-to-edge coastal-editorial San Francisco map.
    p.rect(pane, theme::map::WATER_DEEP);
    let Some((pause_image, pause_view_drawn, geo, bounds, street, pois)) = c.map.as_ref().map(|m| {
        let st_name = m.streets.nearest(c.hud.player[0], c.hud.player[1], 160.0).map(|(n, _)| n).unwrap_or("San Francisco");
        (m.pause_image, m.pause_view, m.geo, m.bounds, st_name, m.pois)
    }) else {
        draw_pause_top_nav(p, c);
        return;
    };
    let (cx, cz, s) = c.pause_view.unwrap_or_else(|| pause_default_view(c.hud.player, c.vp, Some(geo)));
    if pause_image != 0 {
        if let Some(drawn) = pause_view_drawn {
            let dx = (drawn.cx - cx) * s;
            let dz = (drawn.cz - cz) * s;
            let k = s / drawn.s;
            let w0 = drawn.w as f32 * k;
            let h0 = drawn.h as f32 * k;
            let dst = Rect::new(w * 0.5 + dx - w0 * 0.5, h * 0.5 + dz - h0 * 0.5, w0, h0);
            p.image(dst, pause_image, [0.0, 0.0, 1.0, 1.0], 0.0, 1.0);
        }
    }

    let to_px = |wx: f32, wz: f32| -> [f32; 2] { [w * 0.5 + (wx - cx) * s, h * 0.5 + (wz - cz) * s] };

    // 2. Cartographic San Francisco District Watermarks (`PRESIDIO`, `GOLDEN GATE PARK`, `SOMA`, etc.).
    let [pl_x, pl_y] = to_px(c.hud.player[0], c.hud.player[1]);
    let dist_st = st(Stack::PauseCondensed, 500, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.86), theme::px(16.0)))).tracking(0.22).upper();
    // the map's own names drawn (these watermarks, and 2b's labels of its marks),
    // which the place pins' names keep clear of.
    let mut map_labels: Vec<Rect> = Vec::new();
    for &(name, lat, lon) in &[
        ("PRESIDIO", 37.7985, -122.4645),
        ("GOLDEN GATE PARK", 37.7694, -122.4820),
        ("SOMA", 37.7785, -122.4045),
        ("FINANCIAL DISTRICT", 37.7965, -122.4005),
        ("MISSION", 37.7595, -122.4165),
        ("NOB HILL", 37.7928, -122.4165),
    ] {
        let [wx, wz] = geo.plan_xz(lat, lon);
        let [px, py] = to_px(wx as f32, wz as f32);
        let clear_of_player = (px - pl_x).hypot(py - pl_y) > 105.0;
        if clear_of_player && px > 80.0 && px < w - 80.0 && py > 96.0 && py < h - 96.0 {
            let tw = p.text_width(name, dist_st);
            let b = p.text.baseline(dist_st, py - dist_st.size * 0.5, 1.1);
            p.text_shadowed(px - tw * 0.5, b, name, dist_st, rgba(208, 220, 234, 0.58), 0.72);
            map_labels.push(Rect::new(px - tw * 0.5, py - dist_st.size * 0.5, tw, dist_st.size * 1.1));
        }
    }

    // The layer toggles and the key (top left, `MapPois::layer_toggles`): laid
    // out now, so the marks' labels and the place pins keep clear of them, and
    // drawn with the other floating chrome.
    let layers = c.map_layers;
    let layer_panel = pois.filter(|q| q.layer_toggles).map(|q| map_layer_panel_layout(c, q));

    // 2b. The labels of the map's marks (`MapPois`): each station with the lines
    // it serves (on its train badge with `station_icons`), and the named garages
    // once the map is zoomed in far enough to tell them apart (the marks
    // themselves are drawn in the map image), each in its layer when shown.
    if let Some(pois) = pois {
        let lab_st = st(Stack::PauseCondensed, 600, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.80), theme::px(14.0)))).tracking(0.10).upper();
        let panel = layer_panel.as_ref().map(|l| grown(l.r, 8.0));
        let in_view = |px: f32, py: f32| {
            px > 90.0 && px < w - 90.0 && py > 100.0 && py < h - 100.0 && (px - pl_x).hypot(py - pl_y) > 46.0 && !panel.is_some_and(|r| r.contains([px, py]))
        };
        let mc = pois.colors();
        let classic = pois.palette == crate::map_palette::MapPalette::Classic;
        let badge_r = theme::map_pins::RADIUS_PX + theme::map_pins::RIM_PX;
        let centre_of = |outline: &[[f32; 2]]| {
            let n = outline.len() as f32;
            outline.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0] / n, a[1] + q[1] / n])
        };
        let mut stations: Vec<_> = pois.stations.iter().filter(|st| layers.stations && !st.outline.is_empty()).collect();
        // the badges first (stations; garages zoomed in, in the new palettes),
        // so the labels after them keep clear of every badge
        let mut badges: Vec<Rect> = Vec::new();
        let garage_badges = !classic && pois.station_icons && s >= 0.9 && layers.parking;
        if pois.station_icons {
            // A hidden badge's label waits for the same zoom as its badge.
            stations.retain(|station| {
                let centre = centre_of(&station.outline);
                let [px, py] = to_px(centre[0], centre[1]);
                let b = Rect::new(px - badge_r, py - badge_r, badge_r * 2.0, badge_r * 2.0);
                if !in_view(px, py) || !map_badge_fits(b, &badges, pois.declutter) {
                    return false;
                }
                if classic {
                    let fills: Vec<Color> = station.lines.iter().map(|l| crate::map::RailLine::named(l).map_or(theme::map_pins::STATION, |l| l.color(&mc))).collect();
                    crate::pins::station_badge_lines(p, [px, py], &fills, theme::map_pins::RADIUS_PX, 1.0);
                } else {
                    crate::pins::place_badge_sized(p, crate::pins::PlaceKind::Station, [px, py], theme::map_pins::RADIUS_PX, 1.0, mc.station);
                }
                badges.push(b);
                true
            });
        }
        if garage_badges {
            let r = theme::map_pins::RADIUS_PX - 2.0;
            for g in &pois.garages {
                let [px, py] = to_px(g.at[0], g.at[1]);
                let b = Rect::new(px - r - 2.0, py - r - 2.0, 2.0 * r + 4.0, 2.0 * r + 4.0);
                // decluttered, a garage whose badge would cover another keeps its dot until a closer zoom
                if in_view(px, py) && map_badge_fits(b, &badges, pois.declutter) {
                    crate::pins::parking_badge(p, [px, py], r, 1.0, mc.parking);
                    badges.push(b);
                }
            }
        }
        // (each label's box joins `map_labels`, which the place pins' names keep
        // clear of; decluttered, a label that would cover another or a badge waits)
        let mut taken: Vec<Rect> = badges.clone();
        let mut label = |p: &mut Painter, at: [f32; 2], dx: f32, text: &str, color: Color| {
            let [px, py] = to_px(at[0], at[1]);
            if !in_view(px, py) {
                return;
            }
            let r = Rect::new(px + dx, py - lab_st.size * 0.6, p.text_width(text, lab_st), lab_st.size * 1.2);
            if pois.declutter && taken.iter().any(|t| crate::pins::overlaps(grown(r, 2.0), *t)) {
                return;
            }
            let b = p.text.baseline(lab_st, py + lab_st.size * 0.36, 1.1);
            p.text_shadowed(px + dx, b, text, lab_st, color, 0.78);
            taken.push(r);
            map_labels.push(r);
        };
        for station in &stations {
            let dx = if pois.station_icons { badge_r + theme::map_pins::LABEL_GAP_PX } else { 11.0 };
            c.fmt.clear();
            let _ = write!(c.fmt, "{} station", station.name);
            for line in &station.lines {
                let _ = write!(c.fmt, " \u{b7} {line}");
            }
            let text = std::mem::take(c.fmt);
            label(p, centre_of(&station.outline), dx, &text, theme::map::STATION);
            *c.fmt = text;
        }
        if s >= 0.9 && layers.parking {
            let dx = if garage_badges { theme::map_pins::RADIUS_PX + theme::map_pins::LABEL_GAP_PX } else { 11.0 };
            for g in &pois.garages {
                let Some(name) = g.name.as_deref() else { continue };
                label(p, g.at, dx, name, theme::map::GARAGE);
            }
        }
        map_labels.extend(badges);
    }

    // The pin a click marked (`Ui::map_teleport`) and its card: on a pinned
    // place's badge where the map shows it, else at the pin.
    let (edge, card_r) = pause_map_location_card(c);
    let hint = pause_map_hint(p, c, edge);
    let column = pause_map_controls_column(hint.2);
    let pins_area = Rect::new(16.0, 96.0, w - 32.0, h - 96.0 - 16.0);
    let mut chrome = vec![card_r, column, hint.2];
    chrome.extend(layer_panel.as_ref().map(|l| l.r));
    let chrome: Vec<Rect> = chrome.into_iter().map(|r| grown(r, 6.0)).collect();
    let place_at = c.map_place.and_then(|i| c.map_places.get(i)).map(|pl| to_px(pl.at[0], pl.at[1])).filter(|&px| crate::pins::shown(px, pins_area, &chrome));
    let pin = c.map_pin.map(|[wx, wz]| ([wx, wz], place_at.unwrap_or_else(|| to_px(wx, wz))));
    let marked_card = pin.map(|(world, at)| pin_card(p, c, world, at));

    // 2c. The places built by hand (`crate::pins`): a badge by kind and a name,
    // a fixed size in pixels at every zoom, clear of the player, the cards and the controls.
    if !c.map_places.is_empty() {
        let mut covered = chrome.clone();
        covered.extend(marked_card.as_ref().map(|k| grown(k.r, 6.0)));
        map_place_pins(p, c, &to_px, [pl_x, pl_y], pins_area, &covered, &map_labels);
    }

    // 3. Glowing Player Vision Cone & Directional Ivory/Amber Chevron (`ref_pause_map` 1:1).
    let (px, py) = (pl_x, pl_y);
    let cone_r = c.len(Len::Clamp(theme::px(90.0), theme::vw(8.5), theme::px(155.0)));
    view_cone_layered(p, px, py, c.hud.heading, cone_r);
    p.radial(px, py, 30.0, 30.0, &[(0.0, ds::ACCENT_BRIGHT.alpha(0.50)), (0.5, ds::ACCENT.alpha(0.18)), (1.0, ds::ACCENT.with_a(0.0))]);
    arrow(p, px, py, c.hud.heading, 15.0, theme::hex(0xfff9ee), rgba(14, 18, 26, 0.85));

    // (`--car-hud`) the way to the marked place, and the place
    if let Some(route) = c.route {
        let line: Vec<[f32; 2]> = route.points.iter().map(|w| { let [x, y] = to_px(w[0], w[1]); [x, y] }).collect();
        p.polyline(&line, 7.0, false, rgba(8, 20, 46, 0.85));
        p.polyline(&line, 4.0, false, ROUTE_INK);
    }
    if let Some([wx, wz]) = c.destination {
        let [x, y] = to_px(wx, wz);
        p.ellipse(x, y, 9.0, 9.0, 0.0, rgba(14, 18, 26, 0.90));
        p.ellipse(x, y, 6.5, 6.5, 0.0, ROUTE_INK);
        p.ellipse(x, y, 2.4, 2.4, 0.0, theme::hex(0xfff9ee));
    }

    // 3b. The pin a click marked: a pinned place is ringed on its badge (`pins::draw`).
    let on_badge = c.map_place.is_some_and(|i| c.map_pin_layout.iter().any(|pl| pl.index == i));
    if let Some((_, [mx, my])) = pin.filter(|_| !on_badge) {
        p.radial(mx, my, 26.0, 26.0, &[(0.0, ds::ACCENT_BRIGHT.alpha(0.45)), (1.0, ds::ACCENT.with_a(0.0))]);
        p.ellipse(mx, my, 8.5, 8.5, 0.0, rgba(14, 18, 26, 0.85));
        p.ellipse(mx, my, 6.5, 6.5, 0.0, ds::ACCENT_BRIGHT);
        p.ellipse(mx, my, 2.4, 2.4, 0.0, theme::hex(0xfff9ee));
    }

    // Split draw list here so all floating frosted-glass chrome blurs the live coastal map behind it!
    p.list.mark_backdrop_split();

    // 4. Floating Rounded Frosted-Glass Top Navigation Bar.
    draw_pause_top_nav(p, c);
    if let (Some(panel), Some(pois)) = (&layer_panel, pois) {
        map_layer_panel(p, c, panel, pois);
    }
    if let Some(card) = &marked_card {
        map_pin_card(p, c, card);
    }

    // 5. Floating Bottom-Left Frosted-Glass Location Card (`ref_pause_map` 1:1).
    p.shadow(card_r, 14.0, 10.0, 22.0, rgba(2, 5, 10, 0.52));
    p.glass(card_r, 14.0, rgba(24, 32, 44, 0.64), 0.16, 0.14);

    let (lat, lon) = geo.lat_lon(c.hud.player[0] as f64, c.hud.player[1] as f64);
    let district = sf_district_at(lat, lon);

    let pad = 20.0;
    let eb_st = st(Stack::Pause, 500, 11.0).tracking(0.10).upper();
    let dist_h_st = st(Stack::PauseCondensed, 700, c.len(Len::Clamp(theme::px(19.0), theme::vw(1.42), theme::px(26.0)))).tracking(0.03).upper();
    let str_st = st(Stack::Pause, 400, c.len(Len::Clamp(theme::px(13.0), theme::vw(0.90), theme::px(16.0))));
    let coord_st = st(Stack::HudMono, 400, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.72), theme::px(13.0))));

    let mut cy = card_r.y + 18.0;
    let b0 = p.text.baseline(eb_st, cy, 1.1);
    p.text(card_r.x + pad, b0, "Current location", eb_st, rgba(168, 180, 196, 0.84));
    cy += eb_st.size * 1.1 + 6.0;

    let b1 = p.text.baseline(dist_h_st, cy, 1.08);
    p.text(card_r.x + pad, b1, district, dist_h_st, theme::hex(0xf8f6f2));
    cy += dist_h_st.size * 1.08 + 5.0;

    let b2 = p.text.baseline(str_st, cy, 1.15);
    p.text(card_r.x + pad, b2, street, str_st, rgba(212, 222, 234, 0.90));
    cy += str_st.size * 1.15 + 10.0;

    c.fmt.clear();
    let _ = write!(c.fmt, "{:.4}\u{b0} N, {:.4}\u{b0} W", lat.abs(), lon.abs());
    let ctxt = std::mem::take(c.fmt);
    let b3 = p.text.baseline(coord_st, cy, 1.1);
    p.text(card_r.x + pad, b3, &ctxt, coord_st, rgba(154, 168, 184, 0.84));
    *c.fmt = ctxt;

    // 6. Floating Bottom-Right Keybind Pill + Stacked Circular Compass & Vertical Zoom Capsule (`ref_pause_map` 1:1).
    let (hint_txt, hint_st, hint_r) = hint;
    let hint_h = hint_r.h;
    p.shadow(hint_r, 10.0, 6.0, 16.0, rgba(2, 5, 10, 0.45));
    p.glass(hint_r, 10.0, rgba(24, 32, 44, 0.62), 0.16, 0.12);
    let hb = p.text.baseline(hint_st, hint_r.y + (hint_h - hint_st.size * 1.15) * 0.5, 1.15);
    p.text(hint_r.x + 16.0, hb, hint_txt, hint_st, rgba(214, 224, 236, 0.90));

    // Vertical Zoom Capsule (`+`, crosshair `Locate`, `-`) stacked cleanly above the keybind pill.
    let (cap_w, cap_h) = (MAP_CAPSULE_W, MAP_CAPSULE_H);
    let cap_x = w - edge - cap_w;
    let cap_y = hint_r.y - MAP_CAPSULE_GAP - cap_h;
    let cap_r = Rect::new(cap_x, cap_y, cap_w, cap_h);
    p.shadow(cap_r, cap_w * 0.5, 8.0, 18.0, rgba(2, 5, 10, 0.48));
    p.glass(cap_r, cap_w * 0.5, rgba(24, 32, 44, 0.66), 0.16, 0.14);

    let min_scale = fit_scale(pane, bounds);
    let in_dis = s >= pause::MAX_SCALE * 0.999;
    let out_dis = s <= min_scale * 1.001;
    let seg_h = cap_h / 3.0;
    for (i, (act, dis)) in [(Action::MapIn, in_dis), (Action::MapPlayer, false), (Action::MapOut, out_dis)].into_iter().enumerate() {
        let sr = Rect::new(cap_x, cap_y + i as f32 * seg_h, cap_w, seg_h);
        let idx = c.hit(sr, act, true);
        let hv = !dis && (c.hover(idx) > 0.35 || c.focused(idx));
        if hv {
            p.ellipse(sr.x + cap_w * 0.5, sr.y + seg_h * 0.5, 16.0, 16.0, 0.0, rgba(255, 255, 255, 0.12));
        }
        if i > 0 {
            p.rect(Rect::new(cap_x + 10.0, sr.y, cap_w - 20.0, 1.0), rgba(255, 255, 255, 0.10));
        }
        let col = if dis {
            rgba(148, 160, 176, 0.40)
        } else if hv {
            ds::ACCENT_BRIGHT
        } else {
            rgba(232, 238, 246, 0.92)
        };
        let ir = Rect::new(sr.x + (cap_w - 15.0) * 0.5, sr.y + (seg_h - 15.0) * 0.5, 15.0, 15.0);
        match act {
            Action::MapIn => icons::plus(p, ir, col),
            Action::MapPlayer => icons::locate_crosshair(p, ir, col),
            _ => icons::minus(p, ir, col),
        }
    }

    // Circular Frosted-Glass Compass Badge (`N` + warm copper North triangle) directly above the zoom capsule.
    let comp_d = MAP_COMPASS_D;
    let comp_r = Rect::new(cap_x, cap_y - MAP_COMPASS_GAP - comp_d, comp_d, comp_d);
    let comp_cx = comp_r.x + comp_d * 0.5;
    let comp_cy = comp_r.y + comp_d * 0.5;
    let fidx = c.hit(comp_r, Action::MapFit, true);
    let fhv = c.hover(fidx) > 0.35 || c.focused(fidx);
    p.shadow(comp_r, comp_d * 0.5, 6.0, 16.0, rgba(2, 5, 10, 0.48));
    p.glass(comp_r, comp_d * 0.5, rgba(24, 32, 44, if fhv { 0.78 } else { 0.66 }), 0.16, 0.14);
    p.polygon(&[[comp_cx, comp_cy - 15.5], [comp_cx + 3.8, comp_cy - 9.5], [comp_cx - 3.8, comp_cy - 9.5]], ds::ACCENT);
    let n_st = st(Stack::PauseCondensed, 600, 15.0);
    let nw = p.text_width("N", n_st);
    let nb = p.text.baseline(n_st, comp_cy - 4.0, 1.1);
    p.text(comp_cx - nw * 0.5, nb, "N", n_st, theme::hex(0xf4f2ed));
}

/// The pause map's margin and its location card (bottom left).
fn pause_map_location_card(c: &Ctx) -> (f32, Rect) {
    let h = c.vp.h;
    let edge = c.len(Len::Clamp(theme::px(22.0), theme::vw(2.0), theme::px(36.0)));
    let card_w = c.len(Len::Clamp(theme::px(270.0), theme::vw(20.5), theme::px(360.0)));
    let card_h = c.len(Len::Clamp(theme::px(116.0), theme::vh(13.2), theme::px(146.0)));
    (edge, Rect::new(edge, h - edge - card_h, card_w, card_h))
}

/// The pause map's key pill (bottom right): its text, style and box.
fn pause_map_hint(p: &mut Painter, c: &Ctx, edge: f32) -> (&'static str, TextStyle, Rect) {
    let hint_st = st(Stack::Pause, 400, c.len(Len::Clamp(theme::px(11.0), theme::vw(0.76), theme::px(13.5))));
    let hint_txt = if c.map_teleport {
        "[ESC] Resume  \u{b7}  [DRAG] Pan  \u{b7}  [SCROLL] Zoom  \u{b7}  [CLICK] Mark  \u{b7}  [DOUBLE-CLICK] Teleport"
    } else {
        "[ESC] Resume  \u{b7}  [DRAG] Pan  \u{b7}  [SCROLL] Zoom"
    };
    let hint_w = p.text_width(hint_txt, hint_st) + 32.0;
    let hint_h = 34.0;
    (hint_txt, hint_st, Rect::new(c.vp.w - edge - hint_w, c.vp.h - edge - hint_h, hint_w, hint_h))
}

/// The pause map's zoom capsule and compass, stacked over the key pill (px).
const MAP_CAPSULE_W: f32 = 46.0;
const MAP_CAPSULE_H: f32 = 132.0;
const MAP_CAPSULE_GAP: f32 = 14.0;
const MAP_COMPASS_D: f32 = 46.0;
const MAP_COMPASS_GAP: f32 = 12.0;

/// The column of the compass and the zoom capsule over the key pill `hint`.
fn pause_map_controls_column(hint: Rect) -> Rect {
    let bottom = hint.y - MAP_CAPSULE_GAP;
    let tall = MAP_CAPSULE_H + MAP_COMPASS_GAP + MAP_COMPASS_D;
    Rect::new(hint.right() - MAP_CAPSULE_W, bottom - tall, MAP_CAPSULE_W, tall)
}

/// `r` grown by `by` px on every side.
fn grown(r: Rect, by: f32) -> Rect {
    Rect::new(r.x - by, r.y - by, r.w + 2.0 * by, r.h + 2.0 * by)
}

/// The pause map's pins (`crate::pins`): laid out in `area` (the map below the
/// top bar), hidden under and named clear of `covered` (the cards and the
/// controls), named clear of the player (at `player` px) and the map's own
/// names drawn (`labels`: the districts, the marks' labels), then drawn. The
/// layout is kept for the clicks on them (`Ui::map_pin_input`).
fn map_place_pins(p: &mut Painter, c: &mut Ctx, to_px: &dyn Fn(f32, f32) -> [f32; 2], player: [f32; 2], area: Rect, covered: &[Rect], labels: &[Rect]) {
    let mut keep_clear = vec![Rect::new(player[0] - 30.0, player[1] - 30.0, 60.0, 60.0)];
    keep_clear.extend(labels.iter().map(|r| grown(*r, 4.0)));
    let style = st(Stack::PauseCondensed, 600, c.len(Len::Clamp(theme::px(11.5), theme::vw(0.78), theme::px(14.0)))).tracking(0.06).upper();
    let pins = c.map_places;
    let layers = c.map_layers;
    let mut size = |i: usize| crate::pins::label_size(p, &pins[i].name, style);
    let shown = |k: crate::pins::PlaceKind| layers.shown(crate::map::MapLayer::of(k));
    let pois = c.map.as_ref().and_then(|m| m.pois);
    let declutter = pois.is_some_and(|q| q.declutter);
    let colors = pois.map_or_else(|| crate::map_palette::MapPalette::Classic.colors(), |q| q.colors());
    let placed = crate::pins::layout_shown(pins, &|[x, z]| to_px(x, z), area, covered, &keep_clear, c.map_place, &mut size, &shown, declutter);
    crate::pins::draw(p, pins, &placed, c.map_place, style, &colors);
    *c.map_pin_layout = placed;
}

/// The pause map's layer panel, laid out: its box, and its rows (a layer
/// toggle, or a key line under the shown transit lines) with their boxes.
pub(crate) struct LayerPanel {
    pub r: Rect,
    rows: Vec<(Rect, LayerRow)>,
}

#[derive(Clone, Copy)]
enum LayerRow {
    Toggle(crate::map::MapLayer),
    Line(crate::map::RailLine),
    Freeway,
}

/// Lay out the layer panel (top left, under the top bar): an eyebrow, a toggle
/// for each layer that has marks, the lines' key under "Transit lines" while
/// they are shown, and the freeways' line, which is no layer but the map's
/// other coloured line.
fn map_layer_panel_layout(c: &Ctx, pois: &crate::map::MapPois) -> LayerPanel {
    let margin = c.len(Len::Clamp(theme::px(18.0), theme::vw(1.6), theme::px(30.0)));
    let nav_h = c.len(Len::Clamp(theme::px(54.0), theme::vh(6.0), theme::px(66.0)));
    let (edge, _) = pause_map_location_card(c);
    let (x, y0) = (edge, margin * 0.85 + nav_h + theme::map_layers::GAP_PX);
    let w = theme::map_layers::WIDTH_PX;
    let pad = theme::map_layers::PAD_PX;
    let mut y = y0 + pad + theme::map_layers::EYEBROW_H;
    let mut rows = Vec::new();
    for l in pois.layers() {
        rows.push((Rect::new(x + 6.0, y, w - 12.0, theme::map_layers::TOGGLE_H), LayerRow::Toggle(l)));
        y += theme::map_layers::TOGGLE_H;
        if l == crate::map::MapLayer::Lines && c.map_layers.lines {
            for line in pois.lines() {
                rows.push((Rect::new(x + pad, y, w - 2.0 * pad, theme::map_layers::KEY_H), LayerRow::Line(line)));
                y += theme::map_layers::KEY_H;
            }
            y += 4.0;
        }
    }
    y += 6.0;
    rows.push((Rect::new(x + pad, y, w - 2.0 * pad, theme::map_layers::KEY_H), LayerRow::Freeway));
    y += theme::map_layers::KEY_H + pad - 4.0;
    LayerPanel { r: Rect::new(x, y0, w, y - y0), rows }
}

/// Draw the layer panel and take its toggles' clicks (`Action::MapLayer`):
/// each layer's badge in the palette, its name, how many marks it holds and
/// its switch.
fn map_layer_panel(p: &mut Painter, c: &mut Ctx, panel: &LayerPanel, pois: &crate::map::MapPois) {
    use crate::map::MapLayer;
    use crate::pins::PlaceKind;
    let r = panel.r;
    c.hit(r, Action::MapLegend, false);
    p.shadow(r, 14.0, 8.0, 20.0, rgba(2, 5, 10, 0.48));
    p.glass(r, 14.0, rgba(24, 32, 44, 0.64), 0.16, 0.14);
    let pad = theme::map_layers::PAD_PX;
    let eb_st = st(Stack::Pause, 500, 11.0).tracking(0.10).upper();
    let b = p.text.baseline(eb_st, r.y + pad, 1.1);
    p.text(r.x + pad, b, "Map layers", eb_st, rgba(168, 180, 196, 0.84));
    let name_st = st(Stack::Pause, 500, 14.0);
    let key_st = st(Stack::Pause, 400, 12.0);
    let count_st = st(Stack::Pause, 500, 12.0);
    let line_swatch = |p: &mut Painter, row: Rect, color: Color, dim: f32| {
        let y = row.y + row.h * 0.5;
        p.polyline(&[[row.x + 8.0, y], [row.x + 26.0, y]], theme::map::RAIL_WIDTH_PX + 0.6, false, color.alpha(dim));
    };
    let mc = pois.colors();
    let classic = pois.palette == crate::map_palette::MapPalette::Classic;
    let ir = theme::map_layers::ICON_R;
    let layers = c.map_layers;
    for &(row, kind) in &panel.rows {
        match kind {
            LayerRow::Toggle(l) => {
                let on = layers.shown(l);
                let idx = c.hit(row, Action::MapLayer(l), true);
                let hv = c.hover(idx) > 0.35 || c.focused(idx);
                if hv {
                    p.rrect(row, 9.0, rgba(255, 255, 255, 0.08));
                }
                let dim = if on { 1.0 } else { 0.42 };
                let icon = [row.x + pad + 2.0, row.y + row.h * 0.5];
                match l {
                    MapLayer::Stations if classic => {
                        let fills: Vec<Color> = pois.lines().into_iter().take(2).map(|l| l.color(&mc).alpha(dim)).collect();
                        crate::pins::station_badge_lines(p, icon, &fills, ir, dim);
                    }
                    MapLayer::Stations => crate::pins::place_badge_sized(p, PlaceKind::Station, icon, ir, dim, mc.station),
                    MapLayer::Landmarks => crate::pins::place_badge_sized(p, PlaceKind::Landmark, icon, ir, dim, mc.landmark),
                    MapLayer::Fuel => crate::pins::place_badge_sized(p, PlaceKind::Fuel, icon, ir, dim, mc.fuel),
                    MapLayer::Parking if classic => {
                        let d = theme::map::GARAGE_DIAMETER_PX * 0.5 + 0.5;
                        p.ellipse(icon[0], icon[1], d + 1.4, d + 1.4, 0.0, theme::map_pins::RIM.alpha(dim));
                        p.ellipse(icon[0], icon[1], d, d, 0.0, mc.garage_dot.alpha(dim));
                    }
                    MapLayer::Parking => crate::pins::parking_badge(p, icon, ir, dim, mc.parking),
                    MapLayer::Lines => {
                        // the lines' badge: the first lines' colours as parallel strokes on the palette's cluster disc
                        let rim = ir + theme::map_pins::RIM_PX;
                        p.ellipse(icon[0], icon[1], rim, rim, 0.0, theme::map_pins::RIM.alpha(dim));
                        p.ellipse(icon[0], icon[1], ir, ir, 0.0, mc.cluster.fill.alpha(dim));
                        for (k, line) in pois.lines().into_iter().take(3).enumerate() {
                            let o = (k as f32 - 1.0) * ir * 0.42;
                            let (a, b) = ([icon[0] - ir * 0.55 + o, icon[1] + ir * 0.55 + o], [icon[0] + ir * 0.55 + o, icon[1] - ir * 0.55 + o]);
                            p.polyline(&[a, b], 1.8, false, line.color(&mc).alpha(dim));
                        }
                    }
                }
                let tb = p.text.baseline(name_st, row.y + (row.h - name_st.size * 1.15) * 0.5, 1.15);
                p.text(row.x + pad + 22.0, tb, l.label(), name_st, rgba(240, 244, 250, 0.94 * dim));
                // the switch: a pill, its knob right and lit when on
                let sw = Rect::new(row.x + row.w - 34.0, row.y + (row.h - 18.0) * 0.5, 30.0, 18.0);
                p.rrect(sw, 9.0, if on { ds::ACCENT } else { rgba(120, 132, 148, 0.45) });
                let kx = if on { sw.x + sw.w - 9.0 } else { sw.x + 9.0 };
                p.ellipse(kx, sw.y + 9.0, 6.5, 6.5, 0.0, theme::hex(0xf8f6f2));
                // how many marks the layer holds, beside its switch
                c.fmt.clear();
                let _ = write!(c.fmt, "{}", pois.count(l));
                let cw = p.text_width(c.fmt, count_st);
                let cb = p.text.baseline(count_st, row.y + (row.h - count_st.size * 1.15) * 0.5, 1.15);
                p.text(sw.x - 8.0 - cw, cb, c.fmt, count_st, ds::INK_SEC.alpha(0.9 * dim));
            }
            LayerRow::Line(line) => {
                line_swatch(p, row, line.color(&mc), 1.0);
                let tb = p.text.baseline(key_st, row.y + (row.h - key_st.size * 1.15) * 0.5, 1.15);
                p.text(row.x + 34.0, tb, line.label(), key_st, rgba(212, 222, 234, 0.88));
            }
            LayerRow::Freeway => {
                p.rect(Rect::new(row.x, row.y - 5.0, row.w, 1.0), rgba(255, 255, 255, 0.10));
                line_swatch(p, row, mc.freeway.unwrap_or(theme::map::ROADS[5]), 1.0);
                let tb = p.text.baseline(key_st, row.y + (row.h - key_st.size * 1.15) * 0.5, 1.15);
                p.text(row.x + 34.0, tb, "Freeway \u{b7} bridge", key_st, rgba(212, 222, 234, 0.88));
            }
        }
    }
}

fn fit_scale(pane: Rect, b: [f32; 4]) -> f32 {
    ((pane.w - 48.0).max(1.0) / (b[2] - b[0]).max(1.0)).min((pane.h - 48.0).max(1.0) / (b[3] - b[1]).max(1.0))
}

fn pause_quit(p: &mut Painter, c: &mut Ctx, body: Rect) {
    let cw = 420.0f32.min(body.w - 48.0);
    let ch = 228.0;
    let card = Rect::new(body.x + (body.w - cw) * 0.5, body.y + (body.h - ch) * 0.5, cw, ch);
    p.shadow(card, ds::R_SHEET, 12.0, 22.0, ds::SHADOW);
    p.glass(card, ds::R_SHEET, rgba(20, 25, 34, 0.78), 0.14, 0.12);

    let pad = 26.0;
    let mut y = card.y + pad;
    let eb_st = st(Stack::PauseCondensed, 600, 11.0).tracking(0.18).upper();
    icons::warning_triangle(p, Rect::new(card.x + pad, y, 13.0, 13.0), ds::CAUTION);
    let eb = p.text.baseline(eb_st, y, 1.15);
    p.text(card.x + pad + 20.0, eb, "Leave the city", eb_st, ds::CAUTION);
    y += 22.0;

    let hs = st(Stack::PauseCondensed, 700, 22.0).tracking(0.06).upper();
    let hb = p.text.baseline(hs, y, 1.15);
    p.text(card.x + pad, hb, "Quit to Title?", hs, ds::INK);
    y += hs.size * 1.15 + 8.0;

    let cs = st(Stack::Pause, 400, 13.5);
    let cb = p.text.baseline(cs, y, 1.3);
    p.text(card.x + pad, cb, "Return to the San Francisco title vista.", cs, ds::INK_SEC);
    y += 34.0;

    let bw = cw - 2.0 * pad;
    let bh = 40.0;
    let bs = st(Stack::PauseCondensed, 600, 13.0).tracking(0.10).upper();

    let qr = Rect::new(card.x + pad, y, bw, bh);
    let qidx = c.hit(qr, Action::QuitConfirm, true);
    let qon = c.focused(qidx) || c.hover(qidx) > 0.35;
    p.rrect(qr, 8.0, if qon { ds::CAUTION.alpha(0.26) } else { rgba(255, 255, 255, 0.05) });
    if qon {
        p.rrect(Rect::new(qr.x, qr.y + 5.0, 3.0, bh - 10.0), 1.5, ds::CAUTION);
    }
    icons::close_x(p, Rect::new(qr.x + 15.0, qr.y + (bh - 12.0) * 0.5, 12.0, 12.0), ds::CAUTION);
    let b1 = p.text.baseline(bs, qr.y + (bh - bs.size * 1.1) * 0.5, 1.1);
    p.text(qr.x + 36.0, b1, "Quit to Title", bs, ds::INK);
    y += bh + 10.0;

    let br = Rect::new(card.x + pad, y, bw, bh);
    let bidx = c.hit(br, Action::Back, true);
    let bon = c.focused(bidx) || c.hover(bidx) > 0.35;
    p.rrect(br, 8.0, if bon { rgba(255, 255, 255, 0.10) } else { rgba(255, 255, 255, 0.04) });
    if bon {
        p.rrect(Rect::new(br.x, br.y + 5.0, 3.0, bh - 10.0), 1.5, ds::ACCENT);
    }
    icons::back_arrow(p, Rect::new(br.x + 15.0, br.y + (bh - 12.0) * 0.5, 12.0, 12.0), if bon { ds::ACCENT_BRIGHT } else { ds::INK_SEC });
    let b2 = p.text.baseline(bs, br.y + (bh - bs.size * 1.1) * 0.5, 1.1);
    p.text(br.x + 36.0, b2, "Stay in City", bs, if bon { ds::INK } else { ds::INK_SEC });
}

fn pause_sheet_empty(p: &mut Painter, _c: &mut Ctx, body: Rect, tab: PauseTab, eyebrow: &str, title_txt: &str, lead: &str, sub: &str) {
    let cx = body.x + body.w * 0.5;
    let cy = body.y + body.h * 0.48;
    p.ellipse(cx, cy - 58.0, 28.0, 28.0, 0.0, rgba(255, 255, 255, 0.05));
    p.ellipse(cx, cy - 58.0, 28.0, 28.0, 1.0, rgba(255, 255, 255, 0.14));
    let ir = Rect::new(cx - 12.0, cy - 70.0, 24.0, 24.0);
    match tab {
        PauseTab::Journal => icons::journal_book(p, ir, ds::ACCENT),
        PauseTab::Inventory => icons::inventory_bag(p, ir, ds::ACCENT),
        _ => icons::garage_car(p, ir, ds::ACCENT),
    }
    let eb_st = st(Stack::PauseCondensed, 600, 11.0).tracking(0.20).upper();
    let h_st = st(Stack::PauseCondensed, 700, 26.0).tracking(0.08).upper();
    let l_st = st(Stack::Pause, 400, 15.0);
    let s_st = st(Stack::Pause, 400, 12.5);
    let eb_w = p.text_width(eyebrow, eb_st);
    let b0 = p.text.baseline(eb_st, cy - 16.0, 1.1);
    p.text(cx - eb_w * 0.5, b0, eyebrow, eb_st, ds::ACCENT);
    let hw = p.text_width(title_txt, h_st);
    let b1 = p.text.baseline(h_st, cy + 4.0, 1.12);
    p.text(cx - hw * 0.5, b1, title_txt, h_st, ds::INK);
    let lw = p.text_width(lead, l_st);
    let b2 = p.text.baseline(l_st, cy + 42.0, 1.3);
    p.text(cx - lw * 0.5, b2, lead, l_st, ds::INK_SEC);
    let sw = p.text_width(sub, s_st);
    let b3 = p.text.baseline(s_st, cy + 68.0, 1.3);
    p.text(cx - sw * 0.5, b3, sub, s_st, ds::INK_MUTED);
}

fn view_cone_layered(p: &mut Painter, x: f32, y: f32, heading: f32, radius: f32) {
    // Continuous radial + lateral vertex-colored beam fade (zero concentric step bands).
    p.cone_gradient(x, y, heading, 36.0f32.to_radians(), radius, ds::ACCENT_BRIGHT.alpha(0.46));
}

fn arrow(p: &mut Painter, x: f32, y: f32, heading: f32, size: f32, fill: Color, stroke: Color) {
    let (s, c) = heading.sin_cos();
    let r = |lx: f32, ly: f32| [x + lx * c - ly * s, y + lx * s + ly * c];
    let back = [r(0.0, -size - 1.6), r(size * 0.80 + 1.4, size * 0.85 + 1.2), r(0.0, size * 0.34 + 1.0), r(-size * 0.80 - 1.4, size * 0.85 + 1.2)];
    p.polygon(&back, stroke);
    let pts = [r(0.0, -size), r(size * 0.74, size * 0.78), r(0.0, size * 0.30), r(-size * 0.74, size * 0.78)];
    p.polygon(&pts, fill);
}

fn star(p: &mut Painter, cx: f32, cy: f32, outer: f32, inner: f32, color: Color) {
    let mut pts = p.take_points();
    for i in 0..10 {
        let r = if i % 2 == 0 { outer } else { inner };
        let a = -FRAC_PI_2 + i as f32 * PI / 5.0;
        pts.push([cx + a.cos() * r, cy + a.sin() * r]);
    }
    p.polygon(&pts, color);
    p.give_points(pts);
}

// ---------------------------------------------------------------------------
// 4. In-Game Driving & On-Foot HUD (1:1 to `ref_hud_driving_v2`, zero blur!)
// ---------------------------------------------------------------------------

fn edges(vp: Viewport) -> (f32, f32) {
    (
        Len::Clamp(theme::px(20.0), theme::vw(2.4), theme::px(42.0)).px(vp, 16.0),
        Len::Clamp(theme::px(18.0), theme::vh(2.8), theme::px(36.0)).px(vp, 16.0),
    )
}

/// Feathered shade for the clock and street line. Its outer extent protects
/// every pixel checked by `contrast::measure_text`, including the four corners
/// of the margin. Its opacity follows the brightest possible background.
pub(crate) struct TextHalo {
    pub rgb: [u8; 3],
    pub sigma: f32,
    pub pad_sigmas: f32,
}

/// The HUD clock's text colour.
const CLOCK_INK: Color = theme::hex(0xf6f4ef);

pub(crate) const PLAY_TEXT_HALO: TextHalo = TextHalo { rgb: [4, 8, 14], sigma: 6.0, pad_sigmas: 2.5 };

impl TextHalo {
    fn draw(&self, p: &mut Painter, line: Rect, text: Color, hdr: Option<crate::HdrOutput>) {
        let pad = self.pad_sigmas * self.sigma;
        let inset = pad + crate::contrast::MARGIN_PX as f32;
        let (x, y) = (line.x.floor() - inset, line.y.floor() - inset);
        let r = Rect::new(x, y, line.right().ceil() + inset - x, line.bottom().ceil() + inset - y);
        let ink = [text.r, text.g, text.b];
        let alpha = match hdr {
            None => self.alpha_for(ink),
            Some(output) => {
                // The preview can dim light ink while leaving a dark backdrop
                // unchanged. Protect that case as well as the linear frame.
                let white = f64::from(output.white);
                let glyph = crate::contrast::relative_luminance(ink) * white;
                let preview = crate::contrast::preview_luminance(glyph as f32);
                self.minimum_alpha(f64::from(output.peak), white, f64::from(preview))
            }
        };
        // The vertex stores alpha in eight bits. Round up to keep the bound.
        let [cr, cg, cb] = self.rgb;
        p.shadow(r, pad, 0.0, self.sigma, rgba(cr, cg, cb, ((alpha * 255.0).ceil() / 255.0) as f32));
    }

    /// Conservative coverage at the margin, even at rounded corners. The
    /// shader's fast path gives full coverage beyond 2.2 sigmas inside.
    pub fn coverage_at_line_box(&self) -> f64 {
        crate::contrast::gauss_cdf(f64::from(self.pad_sigmas))
    }

    /// The least alpha that keeps `text` at 4.5:1 over pure white at the line box's corner,
    /// blended in linear light; at most 1.
    pub fn alpha_for(&self, text: [u8; 3]) -> f64 {
        self.minimum_alpha(1.0, 1.0, crate::contrast::relative_luminance(text))
    }

    fn minimum_alpha(&self, peak: f64, white: f64, glyph: f64) -> f64 {
        let halo = crate::contrast::relative_luminance(self.rgb) * white;
        let need = crate::contrast::max_surround(glyph, crate::contrast::WCAG_TEXT_MIN);
        // peak - alpha * coverage * (peak - halo) <= need
        ((peak - need) / ((peak - halo) * self.coverage_at_line_box())).min(1.0)
    }

    /// The relative luminance of a pixel of `under` luminance with the halo for `text` over it
    /// at `coverage` of its alpha, blended in linear light.
    #[cfg(test)]
    pub fn surround_luminance(&self, text: [u8; 3], under: f64, coverage: f64) -> f64 {
        let halo = crate::contrast::relative_luminance(self.rgb);
        let a = self.alpha_for(text) * coverage;
        under * (1.0 - a) + halo * a
    }
}

fn hud_compass_pill(p: &mut Painter, c: &mut Ctx, ey: f32, street_district: &str) {
    let vp = c.vp;
    let cx = vp.w * 0.5;
    let pw = c.len(Len::Clamp(theme::px(340.0), theme::vw(34.0), theme::px(600.0)));
    let ph = c.len(Len::Clamp(theme::px(42.0), theme::vh(5.0), theme::px(54.0)));
    let x0 = (cx - pw * 0.5).round();
    let y0 = ey.round();
    let pill = Rect::new(x0, y0, pw, ph);

    // Floating translucent stadium pill (NO backdrop blur pass — strictly <= 0.30 ms budget!).
    p.shadow(pill, ph * 0.5, 4.0, 14.0, rgba(3, 6, 12, 0.46));
    p.rrect(pill, ph * 0.5, rgba(14, 20, 30, 0.70));
    p.rrect_stroke(pill, ph * 0.5, 1.0, rgba(255, 255, 255, 0.24));

    // Glowing warm copper-amber downward heading chevron at top center.
    let chev_y = y0 + 2.0;
    p.polygon(&[[cx - 7.5, chev_y], [cx + 7.5, chev_y], [cx, chev_y + 9.0]], ds::ACCENT);

    // Scissored 150-degree compass scale inside pill.
    let heading_deg = c.hud.heading.to_degrees().rem_euclid(360.0);
    let span_deg = 150.0f32;
    let inner_w = pw - 44.0;
    let px_per_deg = inner_w / span_deg;
    let screen = [vp.w, vp.h];
    p.set_scissor(Some(Rect::new(x0 + 18.0, y0 + 2.0, pw - 36.0, ph - 4.0)), screen);

    let card_sz = c.len(Len::Clamp(theme::px(14.5), theme::vw(1.12), theme::px(20.0)));
    let inter_sz = c.len(Len::Clamp(theme::px(11.5), theme::vw(0.84), theme::px(14.5)));
    let card_st = st(Stack::HudDisplay, 600, card_sz).tracking(0.04);
    let inter_st = st(Stack::HudDisplay, 500, inter_sz).tracking(0.04);

    // Fine vertical tick marks every 5 degrees (72 ticks around 360 deg).
    let tick_bottom = y0 + ph - 9.0;
    for k in 0..72 {
        let deg = k as f32 * 5.0;
        let mut diff = deg - heading_deg;
        while diff > 180.0 {
            diff -= 360.0;
        }
        while diff < -180.0 {
            diff += 360.0;
        }
        if diff.abs() > span_deg * 0.54 {
            continue;
        }
        let tx = cx + diff * px_per_deg;
        let edge_fade = (1.0 - (diff.abs() / (span_deg * 0.52)).powf(2.4)).clamp(0.0, 1.0);
        if edge_fade <= 0.02 {
            continue;
        }
        let major_card = k % 18 == 0;
        let inter_card = k % 9 == 0 && !major_card;
        let tick_h = if major_card { 11.0 } else if inter_card { 8.0 } else { 5.0 };
        let tick_w = if major_card { 1.5 } else { 1.0 };
        let tick_a = if major_card { 0.85 } else if inter_card { 0.62 } else { 0.42 };
        p.rect(Rect::new(tx - tick_w * 0.5, tick_bottom - tick_h, tick_w, tick_h), ds::INK.alpha(tick_a * edge_fade));

        let label = match k {
            0 => Some(("N", true)),
            9 => Some(("NE", false)),
            18 => Some(("E", true)),
            27 => Some(("SE", false)),
            36 => Some(("S", true)),
            45 => Some(("SW", false)),
            54 => Some(("W", true)),
            63 => Some(("NW", false)),
            _ => None,
        };
        if let Some((txt, major)) = label {
            let ls = if major { card_st } else { inter_st };
            let tw = p.text_width(txt, ls);
            let center_boost = (1.0 - (diff.abs() / 22.0).clamp(0.0, 1.0)) * 0.25;
            let ty = y0 + if major { 9.0 } else { 12.5 };
            let b = p.text.baseline(ls, ty, 1.05);
            let col = ds::INK.alpha(((if major { 0.85 } else { 0.72 }) + center_boost).min(1.0) * edge_fade);
            p.text_shadowed(tx - tw * 0.5, b, txt, ls, col, 0.55 * edge_fade);
        } else if k % 3 == 0 && k % 9 != 0 && diff.abs() > 14.0 {
            // Subtle dot between cardinal & intercardinal markers (`W · NW · N`).
            p.ellipse(tx, y0 + 18.0, 1.4, 1.4, 0.0, ds::INK.alpha(0.45 * edge_fade));
        }
    }
    p.set_scissor(None, screen);

    // Shadowed street · district whisper cleanly centered directly beneath the compass pill
    // with a feathered dark halo so white text reads effortlessly over sunlit sky & glass.
    if !street_district.is_empty() {
        let loc_sz = c.len(Len::Clamp(theme::px(12.0), theme::vw(0.88), theme::px(16.0)));
        let loc_st = st(Stack::HudDisplay, 600, loc_sz).tracking(0.08).upper();
        let lw = p.text_width(street_district, loc_st);
        let loc_y = pill.bottom() + 9.0;
        if c.text_halo {
            // (`--play-hud`) the street line on the clock's 4.5:1 halo (`PLAY_TEXT_HALO`)
            PLAY_TEXT_HALO.draw(p, Rect::new(cx - lw * 0.5, loc_y, lw, loc_sz * 1.15), theme::hex(0xf8f6f1), c.hdr);
        } else {
            let halo = Rect::new(cx - lw * 0.5 - 12.0, loc_y + 1.0, lw + 24.0, loc_sz + 3.0);
            p.shadow(halo, loc_sz * 0.5, 1.0, 11.0, rgba(4, 8, 14, 0.64));
        }
        let lb = p.text.baseline(loc_st, loc_y, 1.15);
        p.text_shadowed(cx - lw * 0.5, lb, street_district, loc_st, theme::hex(0xf8f6f1), 0.92);
    }
}

/// Bottom-Right Floating Circular Driving Speedometer (`ref_hud_driving_v2` 1:1).
fn hud_driving_speedometer(p: &mut Painter, c: &mut Ctx, speed_kph: f32, ex: f32, ey: f32) {
    let vp = c.vp;
    let mph = c.settings.player.speed_mph;
    let speed = if mph { (speed_kph * 0.621371).max(0.0) } else { speed_kph.max(0.0) };
    let max_speed = 180.0f32;
    let frac = (speed / max_speed).clamp(0.0, 1.0);

    let rad = c.len(Len::Clamp(theme::px(76.0), theme::vw(6.3), theme::px(118.0)));
    let cx = vp.w - ex - rad;
    let cy = vp.h - ey - rad;

    // 1. Floating translucent dark circular plate (NO closed 360-deg rim so bottom D3 gap stays open!).
    let plate_r = Rect::new(cx - rad, cy - rad, rad * 2.0, rad * 2.0);
    p.shadow(plate_r, rad, 8.0, 18.0, rgba(2, 5, 10, 0.44));
    p.ellipse(cx, cy, rad, rad, 0.0, rgba(16, 22, 32, 0.60));

    let start_rad = -125.0f32.to_radians();
    let full_sweep = 250.0f32.to_radians();

    // 2. Outer 250-degree scale arc + glowing active white progress arc + radial ticks (`0, 20, ..., 180`).
    let outer_r = rad - 2.0;
    p.arc(cx, cy, outer_r, outer_r - 2.2, start_rad, full_sweep, true, rgba(255, 255, 255, 0.26));
    if frac > 0.005 {
        let sweep = frac * full_sweep;
        p.arc(cx, cy, outer_r + 1.4, outer_r - 4.4, start_rad, sweep, true, rgba(246, 244, 239, 0.26));
        p.arc(cx, cy, outer_r, outer_r - 3.2, start_rad, sweep, true, rgba(250, 248, 244, 0.94));
    }

    // 37 ticks (every 5 units from 0 to 180) + scale numbers every 20 units.
    let num_st = st(Stack::HudSans, 500, c.len(Len::Clamp(theme::px(9.5), theme::vw(0.68), theme::px(12.5))));
    for ti in 0..=36 {
        let tf = ti as f32 / 36.0;
        let a = start_rad + tf * full_sweep;
        let major = ti % 4 == 0;
        let r0 = outer_r - 3.5;
        let r1 = r0 - if major { 8.0 } else { 4.2 };
        let (sa, ca) = a.sin_cos();
        let p0 = [cx + sa * r0, cy - ca * r0];
        let p1 = [cx + sa * r1, cy - ca * r1];
        let lit = tf <= frac + 0.005;
        let col = if major {
            if lit { theme::hex(0xf8f6f0) } else { rgba(226, 232, 240, 0.65) }
        } else {
            rgba(220, 228, 238, if lit { 0.58 } else { 0.30 })
        };
        p.polyline(&[p0, p1], if major { 1.6 } else { 1.0 }, false, col);

        if major {
            let val = ti * 5;
            c.fmt.clear();
            let _ = write!(c.fmt, "{val}");
            let lbl = std::mem::take(c.fmt);
            let nr = outer_r - c.len(Len::Clamp(theme::px(20.0), theme::vw(1.42), theme::px(26.5)));
            let nx = cx + sa * nr;
            let ny = cy - ca * nr;
            let nw = p.text_width(&lbl, num_st);
            let nb = p.text.baseline(num_st, ny - num_st.size * 0.55, 1.1);
            p.text(nx - nw * 0.5, nb, &lbl, num_st, rgba(224, 232, 242, if lit { 0.94 } else { 0.72 }));
            *c.fmt = lbl;
        }
    }

    // 3. Inner glowing warm copper-amber progress ring + unobstructed outer/inner leading pointers!
    let inner_r = rad * 0.635;
    let ring_w = 5.0;
    p.arc(cx, cy, inner_r, inner_r - ring_w, start_rad, full_sweep, true, rgba(229, 154, 75, 0.24));
    p.arc(cx, cy, inner_r + 3.0, inner_r - ring_w - 3.0, start_rad, full_sweep, true, rgba(229, 154, 75, 0.14));
    if frac > 0.005 {
        let sweep = frac * full_sweep;
        p.arc(cx, cy, inner_r + 3.5, inner_r - ring_w - 3.5, start_rad, sweep, true, ds::ACCENT.alpha(0.32));
        p.arc(cx, cy, inner_r, inner_r - ring_w, start_rad, sweep, true, theme::hex(0xf6d4aa));
    }

    // Precision rim pointer (strictly inside tick band) + glowing inner arc tip (strictly clear of numerals!).
    let needle_a = start_rad + frac * full_sweep;
    let (ns, nc) = needle_a.sin_cos();
    let tip_in = outer_r - (rad * 0.082).clamp(6.0, 10.5);
    let tip_out = outer_r + 1.5;
    let out0 = [cx + ns * tip_in, cy - nc * tip_in];
    let out1 = [cx + ns * tip_out, cy - nc * tip_out];
    p.polyline(&[out0, out1], 4.0, false, ds::ACCENT.alpha(0.45));
    p.polyline(&[out0, out1], 2.0, false, theme::hex(0xffffff));

    let in0 = [cx + ns * (inner_r - ring_w - 1.5), cy - nc * (inner_r - ring_w - 1.5)];
    let in1 = [cx + ns * (inner_r + 1.0), cy - nc * (inner_r + 1.0)];
    p.polyline(&[in0, in1], 3.4, false, ds::ACCENT.alpha(0.50));
    p.polyline(&[in0, in1], 1.8, false, theme::hex(0xffffff));
    let head_r = inner_r - ring_w * 0.5;
    let glow_r = (rad * 0.068).clamp(5.5, 8.5);
    p.radial(
        cx + ns * head_r,
        cy - nc * head_r,
        glow_r,
        glow_r,
        &[(0.0, theme::hex(0xfff4e0).alpha(0.75)), (0.5, ds::ACCENT.alpha(0.32)), (1.0, ds::ACCENT.with_a(0.0))],
    );

    // 4. Center Hero Speed Numeral (`42`) & Unit (`MPH` / `KM/H`).
    let hero_sz = c.len(Len::Clamp(theme::px(36.0), theme::vw(3.05), theme::px(58.0)));
    let hero_st = st(Stack::HudDisplay, 600, hero_sz);
    let unit_sz = c.len(Len::Clamp(theme::px(11.0), theme::vw(0.84), theme::px(15.5)));
    let unit_st = st(Stack::HudSans, 500, unit_sz).tracking(0.10).upper();

    c.fmt.clear();
    let _ = write!(c.fmt, "{}", speed.round() as i32);
    let vtxt = std::mem::take(c.fmt);
    let vw = p.text_width(&vtxt, hero_st);
    let nb = p.text.baseline(hero_st, cy - hero_sz * 0.56, 1.0);
    p.text_shadowed(cx - vw * 0.5, nb, &vtxt, hero_st, theme::hex(0xf8f6f2), 0.72);
    *c.fmt = vtxt;

    let unit_lbl = if mph { "MPH" } else { "KM/H" };
    let uw = p.text_width(unit_lbl, unit_st);
    let ub = p.text.baseline(unit_st, cy + hero_sz * 0.34, 1.1);
    p.text_shadowed(cx - uw * 0.5, ub, unit_lbl, unit_st, rgba(212, 222, 234, 0.88), 0.55);

    // 5. Sleek Bottom Center Gear Pill (`D3`).
    let gear = if speed_kph <= 0.5 {
        "P"
    } else if speed_kph <= 25.0 {
        "D1"
    } else if speed_kph <= 50.0 {
        "D2"
    } else if speed_kph <= 80.0 {
        "D3"
    } else if speed_kph <= 115.0 {
        "D4"
    } else if speed_kph <= 150.0 {
        "D5"
    } else {
        "D6"
    };
    let gw = c.len(Len::Clamp(theme::px(42.0), theme::vw(2.9), theme::px(54.0)));
    let gh = c.len(Len::Clamp(theme::px(22.0), theme::vh(2.6), theme::px(28.0)));
    let gp = Rect::new(cx - gw * 0.5, cy + rad * 0.64 - gh * 0.5, gw, gh);
    p.rrect(gp, 9.0, rgba(12, 16, 23, 0.82));
    p.rrect_stroke(gp, 9.0, 1.0, rgba(255, 255, 255, 0.22));
    let gs = st(Stack::HudMono, 600, c.len(Len::Clamp(theme::px(12.0), theme::vw(0.86), theme::px(16.0))));
    let gtw = p.text_width(gear, gs);
    let gb = p.text.baseline(gs, gp.y + (gh - gs.size * 1.1) * 0.5, 1.1);
    p.text(gp.x + (gw - gtw) * 0.5, gb, gear, gs, theme::hex(0xf6f4ef));
}

fn hud_screen(p: &mut Painter, c: &mut Ctx) {
    let pl = &c.settings.player;
    if pl.hud_visibility == "off" {
        return;
    }
    let minimal = pl.hud_visibility == "minimal";
    let vp = c.vp;
    let (ex, ey) = edges(vp);
    let hs = c.hud;
    let now = c.now;

    // Presentation memory updates.
    if c.mem.cash != Some(hs.cash) {
        c.mem.cash_from = c.mem.cash.unwrap_or(hs.cash);
        c.mem.cash = Some(hs.cash);
        c.mem.cash_changed_at = now;
    }
    let clock_key = (hs.hour * 4.0).floor() as i32;
    if c.mem.clock_key != Some(clock_key) {
        c.mem.clock_key = Some(clock_key);
        c.mem.clock_at = now;
    }
    if c.mem.objective != hs.objective {
        c.mem.objective = hs.objective.clone();
        c.mem.objective_at = now;
    }
    let wkind = hs.weapon.map(|w| w.kind);
    if c.mem.weapon != wkind {
        c.mem.weapon = wkind;
        c.mem.weapon_at = now;
    }
    // The driving header shares the compass's street lookup, but never its district.
    if !c.context_hud || (c.car_map_header && c.minimap && matches!(hs.mode, HudMode::Drive { .. })) {
        let moved = (hs.player[0] - c.mem.street_at[0]).abs() + (hs.player[1] - c.mem.street_at[1]).abs();
        if moved > 4.0 || c.mem.street.is_empty() {
            c.mem.street_at = hs.player;
            let name = c.map.as_ref().and_then(|m| m.streets.nearest(hs.player[0], hs.player[1], 45.0)).map(|(n, _)| n).unwrap_or("");
            if c.mem.street != name {
                c.mem.street.clear();
                c.mem.street.push_str(name);
            }
        }
    }
    let street_district = if c.context_hud {
        String::new()
    } else {
        let district = c
            .map
            .as_ref()
            .map(|m| {
                let (lat, lon) = m.geo.lat_lon(hs.player[0] as f64, hs.player[1] as f64);
                sf_district_at(lat, lon)
            })
            .unwrap_or("SAN FRANCISCO");
        if c.mem.street.is_empty() {
            district.to_string()
        } else {
            format!("{} \u{b7} {}", c.mem.street, district)
        }
    };

    // What this frame draws, for eo-app's play counters (`Ui::hud_readout`).
    let r = &mut c.mem.readout;
    r.frames += 1;
    let compass = !c.context_hud && pl.show_compass;
    r.frames_with_street_line += u64::from(compass && !street_district.is_empty());
    r.compass = compass;
    if c.context_hud {
        r.clock.clear();
        r.clock_box = [0.0; 4];
    }
    if r.street_district != street_district {
        r.street_district.clone_from(&street_district);
    }

    // (`--car-hud`) driving: the car's own set, different behind the wheel and from outside.
    if let (HudMode::Drive { speed_kph, first_person }, Some(drive)) = (hs.mode, hs.drive) {
        car_hud::draw(p, c, drive, speed_kph, first_person, &street_district);
        return;
    }
    c.mem.car.seen = false;

    if compass {
        hud_compass_pill(p, c, ey, &street_district);
    }

    // Wanted stars stay in the upper right even when the clock moves to pause.
    let right = vp.w - ex;
    let mut ty = ey + 6.0;
    if hs.wanted > 0 {
        let star_h = c.len(hud::STAR);
        let sw = star_h * 6.4;
        let sx0 = right - sw;
        let unit = sw / 100.0;
        for i in 0..hud::WANTED_STARS {
            let cx = sx0 + (10.0 + i as f32 * 20.0) * unit;
            let cy = ty + star_h * 0.5;
            star(p, cx, cy + 1.0, 6.4 * unit, 2.7 * unit, rgba(4, 6, 10, 0.65));
            star(p, cx, cy, 6.2 * unit, 2.6 * unit, if i < hs.wanted { ds::ACCENT_BRIGHT } else { rgba(244, 242, 237, 0.24) });
        }
        ty += star_h + 8.0;
    }

    if !c.context_hud {
        let rounded = (hs.hour * 4.0).floor() / 4.0;
        let whole = rounded.floor() as i32;
        let minutes = ((rounded - whole as f32) * 60.0).round() as i32;
        let suffix = if whole >= 12 { "PM" } else { "AM" };
        let display = (whole + 11) % 12 + 1;
        c.fmt.clear();
        let _ = write!(c.fmt, "{display}:{minutes:02} {suffix}");
        let clock = std::mem::take(c.fmt);
        let clk_st = st(Stack::HudDisplay, 400, c.len(Len::Clamp(theme::px(15.0), theme::vw(1.15), theme::px(21.0)))).tracking(0.02);
        let clk_w = p.text_width(&clock, clk_st);
        let clk_b = p.text.baseline(clk_st, ty, 1.1);
        let clk_line = clk_st.size * 1.1;
        if c.text_halo {
            // (`--play-hud`) the clock on its 4.5:1 halo (`PLAY_TEXT_HALO`)
            PLAY_TEXT_HALO.draw(p, Rect::new(right - clk_w, ty, clk_w, clk_line), CLOCK_INK, c.hdr);
            c.mem.readout.frames_with_clock_halo += 1;
        }
        c.mem.readout.clock_box = [right - clk_w, ty, clk_w, clk_line];
        p.text_shadowed(right - clk_w, clk_b, &clock, clk_st, CLOCK_INK, 0.78);
        if c.mem.readout.clock != clock {
            c.mem.readout.clock.clone_from(&clock);
        }
        *c.fmt = clock;
    }

    // 3. Bottom-Left: the minimap and the health bar.
    if c.minimap && (!minimal || (c.context_hud && matches!(hs.mode, HudMode::Drive { .. }))) {
        c.mem.readout.frames_with_radar += 1;
        if eo_data::drive_next::on("car-hud") {
            let place = std::mem::take(&mut c.mem.street);
            car_gauge::map(p, c, 0.0, &place, pl.speed_mph, 1.0, ex, ey);
            c.mem.street = place;
        } else {
            hud_minimap(p, c, ex, ey);
        }
    } else if c.context_hud && !minimal && (hs.health < 0.999 || hs.armour > 0.0) {
        hud_bars(p, hs, ex, vp.h - ey - 6.5, hud_map_size(vp).0, 6.5);
    }

    // 4. Bottom-Right: Circular Speedometer (Driving) or Minimal Shadowed Weapon Whisper (On-Foot).
    match hs.mode {
        HudMode::Drive { first_person: false, .. } => {}
        HudMode::Drive { speed_kph, first_person: true } => {
            hud_driving_speedometer(p, c, speed_kph, ex, ey);
        }
        HudMode::OnFoot => {
            if !minimal {
                if let Some(wp) = hs.weapon {
                    let melee = wp.kind == WeaponKind::Fists;
                    let empty = !melee && wp.magazine == 0;
                    let bottom = vp.h - ey;
                    let ms = st(Stack::HudMono, 600, 19.0);
                    let rs = st(Stack::HudMono, 400, 13.5);
                    let ns = st(Stack::HudSans, 600, 10.5).tracking(0.14).upper();
                    let wname = match wp.kind {
                        WeaponKind::Fists => "Fists",
                        WeaponKind::Pistol => "Pistol",
                        WeaponKind::Smg => "SMG",
                        WeaponKind::Rifle => "Rifle",
                        WeaponKind::Shotgun => "Shotgun",
                        WeaponKind::Thrown => "Grenade",
                    };
                    let mut rx = right;
                    if !melee {
                        c.fmt.clear();
                        let _ = write!(c.fmt, "/ {}", wp.reserve);
                        let res = std::mem::take(c.fmt);
                        let rw = p.text_width(&res, rs);
                        rx -= rw;
                        let b = p.text.baseline(ms, bottom - 26.0, 1.05);
                        p.text_shadowed(rx, b, &res, rs, rgba(206, 216, 228, 0.78), 0.70);
                        *c.fmt = res;

                        c.fmt.clear();
                        let _ = write!(c.fmt, "{}", wp.magazine);
                        let mag = std::mem::take(c.fmt);
                        let mw = p.text_width(&mag, ms);
                        rx -= mw + 6.0;
                        p.text_shadowed(rx, b, &mag, ms, if empty { ds::CAUTION } else { theme::hex(0xf8f6f2) }, 0.78);
                        *c.fmt = mag;
                        rx -= 12.0;
                    }
                    let gr = Rect::new(rx - 32.0, bottom - 23.0, 32.0, 15.0);
                    icons::weapon_silhouette(p, wp.kind, gr.translate(0.0, 1.2), rgba(0, 0, 0, 0.62));
                    icons::weapon_silhouette(p, wp.kind, gr, if empty { ds::CAUTION } else { theme::hex(0xf6f4ef) });

                    let nw = p.text_width(wname, ns);
                    let nb = p.text.baseline(ns, bottom - 42.0, 1.1);
                    p.text_shadowed(right - nw, nb, wname, ns, rgba(206, 216, 228, 0.72), 0.65);
                }
            }
        }
    }

    // 5. The Clipper balance pill and the interaction prompt.
    hud_prompts(p, c, ey);
}

const ROUTE_INK: Color = theme::hex(0x3f8cff);

/// Where the tilted minimap draws the ground points `line` (city metres) on a plate `plate_h`
/// high centred on `mid`: the inverse of the radar's own projection (ui.wgsl). `zoom` as in
/// [`hud_map_view`]. `None` behind the map's camera.
fn minimap_points(line: &[[f32; 2]], mid: [f32; 2], plate_h: f32, zoom: f32, player: [f32; 2], heading: f32) -> Vec<Option<[f32; 2]>> {
    let (s, c) = heading.sin_cos();
    let (sp, cp) = hud::CAM_PITCH_DEG.to_radians().sin_cos();
    let focal = hud::FOCAL_RATIO * plate_h;
    let (back, up) = (hud::CAM_BACK_M * zoom, hud::CAM_HEIGHT_M * zoom);
    line.iter()
        .map(|w| {
            let rel = [w[0] - player[0], w[1] - player[1]];
            let ahead = rel[0] * s - rel[1] * c;
            let right = rel[0] * c + rel[1] * s;
            let q = (ahead + back) / up;
            let den = sp + q * cp;
            let b = (cp - q * sp) / den;
            let under = sp + b * cp;
            (den > 1e-3 && under > 1e-3).then(|| [mid[0] + right * under / up * focal, mid[1] + b * focal])
        })
        .collect()
}

/// The minimap plate bottom left, with the health (and armour) bar under it.
fn hud_minimap(p: &mut Painter, c: &mut Ctx, ex: f32, ey: f32) {
    let vp = c.vp;
    let hs = c.hud;
    let (mw, mh) = hud_map_size(vp);
    let bar_h = 6.5f32;
    let bottom = vp.h - ey;
    let bar_y = bottom - bar_h;
    let map_y = bar_y - 9.0 - mh;
    let x0 = ex;

    let outer = Rect::new(x0, map_y, mw, mh);
    p.shadow(outer, 16.0, 8.0, 18.0, rgba(2, 4, 8, 0.56));
    p.rrect(outer, 16.0, rgba(16, 22, 32, 0.86));
    let inner = outer.inset(3.0, 3.0, 3.0, 3.0);
    p.rrect(inner, 13.0, hud::MAP_GROUND);
    if let Some(m) = c.map.as_ref() {
        p.radar(inner, 13.0, m.hud_image, 1.0);
    }
    p.rrect_stroke(outer, 16.0, 1.2, rgba(255, 255, 255, 0.22));
    if let Some(route) = c.route {
        p.set_scissor(Some(inner), [vp.w, vp.h]);
        let line = minimap_points(&route.points, [outer.x + outer.w * 0.5, outer.y + outer.h * 0.5], mh, 1.0, hs.player, hs.heading);
        for run in line.split(Option::is_none) {
            let run: Vec<[f32; 2]> = run.iter().flatten().copied().collect();
            p.polyline(&run, 6.0, false, rgba(8, 20, 46, 0.80));
            p.polyline(&run, 3.2, false, ROUTE_INK);
        }
        p.set_scissor(None, [vp.w, vp.h]);
    }

    // Player luminous ivory chevron + soft copper forward glow inside minimap.
    let f = hud::FOCAL_RATIO * mh;
    let pitch = hud::CAM_PITCH_DEG.to_radians();
    let below = (hud::CAM_HEIGHT_M / hud::CAM_BACK_M).atan() - pitch;
    let marker_y = outer.y + outer.h * 0.5 + f * below.tan();
    let mx = outer.x + outer.w * 0.5;
    p.radial(mx, marker_y, 20.0, 20.0, &[(0.0, ds::ACCENT.alpha(0.32)), (1.0, ds::ACCENT.with_a(0.0))]);
    arrow(p, mx, marker_y, 0.0, 9.5, theme::hex(0xfffdf8), rgba(6, 10, 16, 0.86));

    hud_bars(p, hs, x0, bar_y, mw, bar_h);
}

fn hud_bars(p: &mut Painter, hs: &HudState, x0: f32, bar_y: f32, mw: f32, bar_h: f32) {
    // Razor-thin segmented seafoam-green health bar (+ blue armor split if armour > 0) flush underneath.
    let has_armour = hs.armour > 0.0;
    let bw = if has_armour { (mw - 6.0) * 0.5 } else { mw };
    for (i, (frac, col)) in [(hs.health, theme::hex(0x63d6aa)), (hs.armour, ds::ARMOUR)].into_iter().enumerate() {
        if i == 1 && !has_armour {
            continue;
        }
        let r = Rect::new(x0 + i as f32 * (bw + 6.0), bar_y, bw, bar_h);
        p.rrect(r, bar_h * 0.5, rgba(10, 14, 21, 0.58));
        let fw = bw * frac.clamp(0.0, 1.0);
        if fw > 1.0 {
            let low = i == 0 && frac < 0.25;
            p.rrect(Rect::new(r.x, r.y, fw, bar_h), bar_h * 0.5, if low { ds::CAUTION } else { col });
        }
        // Crisp segment notches matching `ref_hud_driving_v2`.
        let segs = if has_armour { 2 } else { 4 };
        for seg in 1..segs {
            let sx = r.x + bw * (seg as f32 / segs as f32);
            p.rect(Rect::new(sx - 1.0, r.y - 0.5, 2.0, bar_h + 1.0), rgba(10, 14, 21, 0.82));
        }
    }
}

/// A hold traces the key clockwise from twelve o'clock. Measure both the
/// straight sides and rounded corners in pixels so the speed stays constant.
fn hold_border(p: &mut Painter, key: Rect, radius: f32, progress: f32, color: Color) {
    let scale = key.h / 24.0;
    let width = 2.2 * scale;
    let offset = 3.0 * scale;
    let expand = |d: f32| key.inset(-d, -d, -d, -d);
    let outer = offset + width * 0.5;
    let rim = outer + scale;
    p.rrect_stroke(expand(rim), radius + rim, rim, rgba(8, 12, 17, 0.85));
    p.rrect_stroke(expand(outer), radius + outer, width, color.alpha(0.22));
    if progress <= 0.0 {
        return;
    }

    let path = expand(offset);
    let r = radius + offset;
    let (x, y, right, bottom) = (path.x, path.y, path.right(), path.bottom());
    let mid = x + path.w * 0.5;
    let quarter = FRAC_PI_2 * r;
    let perimeter = 2.0 * (path.w + path.h - 4.0 * r) + 4.0 * quarter;
    let mut left = progress.min(1.0) * perimeter;
    let sides = [
        ([mid, y], [right - r, y], [right - r, y + r]),
        ([right, y + r], [right, bottom - r], [right - r, bottom - r]),
        ([right - r, bottom], [x + r, bottom], [x + r, bottom - r]),
        ([x, bottom - r], [x, y + r], [x + r, y + r]),
    ];
    for (i, (a, b, center)) in sides.into_iter().enumerate() {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.abs() + dy.abs();
        let t = (left / length).min(1.0);
        p.line(a, [a[0] + dx * t, a[1] + dy * t], width, color);
        left -= length;
        if left <= 0.0 {
            return;
        }
        p.arc(center[0], center[1], r + width * 0.5, r - width * 0.5, i as f32 * FRAC_PI_2, left.min(quarter) / r, true, color);
        left -= quarter;
        if left <= 0.0 {
            return;
        }
    }
    p.line([x + r, y], [(x + r + left).min(mid), y], width, color);
}

/// The Clipper balance pill and the interaction prompt over the bottom edge.
fn hud_prompts(p: &mut Painter, c: &mut Ctx, ey: f32) {
    let vp = c.vp;
    let hs = c.hud;
    let pl = &c.settings.player;
    // 5. Center-Bottom Station Clipper Balance Pill (optional) & Contextual Interaction Prompt (`[F] Enter`).
    let prompt_visible = pl.show_prompts && hs.prompt.is_some() && hs.interaction.anchor.is_none();
    if let Some(badge) = hs.clipper_badge.as_deref() {
        crate::clipper::draw_hud_clipper_badge(p, vp, ey, badge, prompt_visible);
    }
    if pl.show_prompts {
        let dot = |p: &mut Painter, x, y| {
            p.ellipse(x, y, 4.1, 4.1, 0.0, rgba(10, 14, 20, 0.58));
            p.ellipse(x, y, 2.6, 2.6, 0.0, rgba(255, 255, 255, 0.96));
        };
        for &[u, v] in &hs.interaction.dots {
            dot(p, u * vp.w, v * vp.h);
        }
        if let Some((key, text)) = &hs.prompt {
            if let Some([u, v]) = hs.interaction.anchor {
                let (x, y) = (u * vp.w, v * vp.h);
                let scale = (vp.h / 960.0).clamp(0.88, 1.35);
                let ks = st(Stack::HudSans, 700, 14.0 * scale);
                let ps = st(Stack::HudSans, 600, 16.0 * scale);
                let h = 23.0 * scale;
                let kt = p.text_width(key, ks);
                let kw = (kt + 12.0).max(h);
                let pad = if hs.interaction.hold.is_some() { 6.0 * scale } else { 0.0 };
                let gap = 7.0 + pad;
                let width = kw + gap + p.text_width(text, ps);
                let left = (x - width * 0.5).clamp(5.0 + pad, (vp.w - width - 5.0).max(5.0 + pad));
                let above = y > h + 24.0;
                let top = if above { y - h - 17.0 } else { y + 17.0 };
                let keycap = Rect::new(left, top, kw, h);
                let white = theme::hex(0xfafaf8);
                let ink = theme::hex(0x12171d);
                p.rrect(Rect::new(x - 0.65, if above { y - 14.0 } else { y }, 1.3, 14.0), 0.5, white.alpha(0.8));
                dot(p, x, y);
                p.shadow(Rect::new(left, top, width, h), 6.0, 2.0, 10.0, ink.alpha(0.55));
                p.rrect(keycap, 4.0, white);
                if let Some(progress) = hs.interaction.hold {
                    hold_border(p, keycap, 4.0, progress, white);
                }
                let kb = p.text.baseline(ks, top + (h - ks.size * 1.1) * 0.5, 1.1);
                p.text(left + (kw - kt) * 0.5, kb, key, ks, ink);
                let pb = p.text.baseline(ps, top + (h - ps.size * 1.1) * 0.5, 1.1);
                p.text_shadowed(keycap.right() + gap, pb, text, ps, white, 0.95);
                return;
            }
            let ps = st(Stack::HudSans, 600, c.len(hud::FS_PROMPT)).tracking(0.06).upper();
            let ks = st(Stack::HudMono, 700, 12.0);
            let kw = (p.text_width(key, ks) + 14.0).max(24.0);
            let kh = 24.0;
            let tw = p.text_width(text, ps);
            // A status line has no input. Leave the keycap and hold
            // indicator to actions that the player can actually take.
            let action = !key.is_empty();
            let pw = if action { 28.0 + kw + 12.0 + tw } else { 28.0 + tw };
            let ph = 38.0;
            let r = Rect::new(vp.w * 0.5 - pw * 0.5, vp.h - ey - 4.0 - ph, pw, ph);
            p.shadow(r, 10.0, 6.0, 16.0, rgba(2, 5, 10, 0.48));
            p.rrect(r, 10.0, rgba(16, 22, 32, 0.76));
            p.rrect_stroke(r, 10.0, 1.0, rgba(255, 255, 255, 0.18));
            let left = if action {
                let kr = Rect::new(r.x + 12.0, r.y + (ph - kh) * 0.5, kw, kh);
                p.rrect(kr, 5.0, ds::ACCENT.alpha(0.22));
                p.rrect_stroke(kr, 5.0, 1.0, ds::ACCENT.alpha(0.65));
                let kt = p.text_width(key, ks);
                let kb = p.text.baseline(ks, kr.y + (kh - ks.size * 1.1) * 0.5, 1.1);
                p.text(kr.x + (kw - kt) * 0.5, kb, key, ks, ds::ACCENT_BRIGHT);
                if let Some(progress) = hs.interaction.hold {
                    hold_border(p, kr, 5.0, progress, ds::ACCENT_BRIGHT);
                }
                kr.right() + 12.0
            } else {
                r.x + 14.0
            };
            let pb = p.text.baseline(ps, r.y + (ph - ps.size * 1.15) * 0.5, 1.15);
            p.text(left, pb, text, ps, theme::hex(0xf6f4ef));
        }
    }

    let _ = (lerp_c, TAU);
}

// ---------------------------------------------------------------------------
// 5. Live DevLogs Drawer Overlay (`--devlogs` / `EO_DEVLOGS=1` / `F9`)
// ---------------------------------------------------------------------------

fn devlog_tag_color(tag: &str, level: DevLogLevel) -> Color {
    match level {
        DevLogLevel::Error => theme::hex(0xf26c5c),
        DevLogLevel::Warn => ds::ACCENT_BRIGHT,
        _ => {
            if tag.starts_with("PERF:GPU") || tag.starts_with("PERF:CPU") || tag.starts_with("PERF:DRAWS") {
                theme::hex(0x6ad6ad)
            } else if tag.starts_with("PERF:SHADER") || tag.starts_with("PERF:CONFIG") || tag.starts_with("PERF:WINDOW") {
                theme::hex(0x7bb4f0)
            } else if tag.starts_with("DEV:STREAM") || tag.starts_with("DEV:ASSETS") {
                theme::hex(0xe6c36c)
            } else if tag.starts_with("DEV:GPU") {
                theme::hex(0x88c8f5)
            } else if tag.starts_with("DEV:SIM") || tag.starts_with("DEV:WORLD") {
                theme::hex(0xb8e0a4)
            } else {
                theme::hex(0xc8d4e3)
            }
        }
    }
}

/// Top-left translucent developer log drawer rendered when DevLogs mode is active.
pub(crate) fn devlogs_overlay(p: &mut Painter, c: &mut Ctx) {
    let dl = c.devlogs;
    if !dl.visible {
        return;
    }
    let vp = c.vp;
    let ex = c.len(Len::Clamp(theme::px(14.0), theme::vw(1.4), theme::px(24.0)));
    let ey = c.len(Len::Clamp(theme::px(14.0), theme::vh(1.8), theme::px(24.0)));
    // Sit cleanly beneath the top-center compass ribbon when HUD chrome is shown so long lines stay wide and never collide.
    let top_y = if c.screen == Screen::Hud && c.chrome && !c.context_hud && c.settings.player.show_compass {
        ey + 78.0
    } else {
        ey
    };
    let panel_w = c.len(Len::Clamp(theme::px(420.0), theme::vw(46.0), theme::px(820.0))).min((vp.w - 2.0 * ex).max(260.0));
    let pad = 10.0f32;
    let hdr_h = 26.0f32;
    let has_out = !dl.output.is_empty();
    let sub_h = if has_out { 15.0 } else { 0.0 };
    let line_h = 15.0f32;

    // Leave room at the bottom for the minimap when in HUD mode.
    let map_h = if eo_data::drive_next::on("car-hud") { car_gauge::size(vp) } else { hud_map_size(vp).1 };
    let bottom_guard = if c.screen == Screen::Hud && c.chrome && c.minimap {
        map_h + ey + 34.0
    } else {
        ey + 18.0
    };
    let max_panel_h = (vp.h - top_y - bottom_guard).max(120.0);
    let max_lines = (((max_panel_h - hdr_h - sub_h - pad * 2.0) / line_h).floor() as usize).clamp(4, 22);
    let shown = dl.lines.len().min(max_lines);
    let body_rows = shown.max(1);
    let panel_h = (hdr_h + sub_h + pad * 2.0 + body_rows as f32 * line_h).min(max_panel_h);

    let panel = Rect::new(ex, top_y, panel_w, panel_h);
    p.shadow(panel, 10.0, 6.0, 18.0, rgba(2, 4, 8, 0.52));
    p.rrect(panel, 10.0, rgba(9, 13, 20, 0.84));
    p.rrect_stroke(panel, 10.0, 1.0, rgba(255, 255, 255, 0.16));

    // Header bar
    let hdr_y = panel.y + pad * 0.6;
    p.ellipse(panel.x + pad + 4.0, hdr_y + 9.0, 3.8, 3.8, 0.0, ds::LIVE);
    let title_st = st(Stack::HudMono, 700, 11.5).tracking(0.06);
    let meta_st = st(Stack::HudMono, 400, 10.5);
    let hint_st = st(Stack::HudMono, 500, 10.0);
    let tb = p.text.baseline(title_st, hdr_y + 2.0, 1.15);
    let mut hx = panel.x + pad + 13.0;
    hx += p.text(hx, tb, "DEVLOGS", title_st, theme::hex(0xf6f4ef)) + 10.0;

    c.fmt.clear();
    let filter = if dl.filter.is_empty() { "ALL" } else { dl.filter.as_str() };
    let _ = write!(c.fmt, "filter={filter}  msgs={}", dl.total);
    let meta = std::mem::take(c.fmt);
    let mb = p.text.baseline(meta_st, hdr_y + 2.5, 1.15);
    p.text(hx, mb, &meta, meta_st, rgba(176, 190, 208, 0.85));
    *c.fmt = meta;

    let hint = "[F9] Hide  [Shift+F9] Clear";
    let hw = p.text_width(hint, hint_st);
    let hb = p.text.baseline(hint_st, hdr_y + 3.0, 1.15);
    p.text(panel.right() - pad - hw, hb, hint, hint_st, rgba(162, 176, 194, 0.72));

    let mut sep_y = panel.y + hdr_h;
    if has_out {
        let out_st = st(Stack::HudMono, 400, 9.5);
        let ob = p.text.baseline(out_st, sep_y, 1.15);
        p.set_scissor(Some(Rect::new(panel.x + pad, sep_y - 1.0, panel_w - pad * 2.0, sub_h + 2.0)), [vp.w, vp.h]);
        p.text(panel.x + pad, ob, &dl.output, out_st, rgba(154, 170, 190, 0.72));
        p.set_scissor(None, [vp.w, vp.h]);
        sep_y += sub_h;
    }
    p.rect(Rect::new(panel.x + pad, sep_y + 1.0, panel_w - pad * 2.0, 1.0), rgba(255, 255, 255, 0.10));

    // Clipped log body
    let body_top = sep_y + 6.0;
    let body_rect = Rect::new(panel.x + pad, body_top, panel_w - pad * 2.0, (panel.bottom() - pad - body_top).max(line_h));
    p.set_scissor(Some(body_rect), [vp.w, vp.h]);

    let ts_st = st(Stack::HudMono, 400, 10.5);
    let tag_st = st(Stack::HudMono, 600, 10.5);
    let msg_st = st(Stack::HudMono, 400, 10.5);

    if dl.lines.is_empty() {
        let b = p.text.baseline(msg_st, body_top, 1.18);
        p.text(body_rect.x, b, "DevLogs active \u{2014} waiting for debug events...", msg_st, rgba(164, 178, 196, 0.72));
    } else {
        let skip = dl.lines.len().saturating_sub(max_lines);
        for (i, line) in dl.lines.iter().skip(skip).enumerate() {
            let y = body_top + i as f32 * line_h;
            if y + line_h > body_rect.bottom() + 2.0 {
                break;
            }
            let b = p.text.baseline(msg_st, y, 1.18);
            let mut lx = body_rect.x;

            c.fmt.clear();
            let _ = write!(c.fmt, "+{:6.1}s ", line.time_s);
            let ts_str = std::mem::take(c.fmt);
            lx += p.text(lx, b, &ts_str, ts_st, rgba(132, 146, 166, 0.78));
            *c.fmt = ts_str;

            c.fmt.clear();
            let _ = write!(c.fmt, "[{}] ", line.tag);
            let tag_str = std::mem::take(c.fmt);
            let tag_col = devlog_tag_color(&line.tag, line.level);
            lx += p.text(lx, b, &tag_str, tag_st, tag_col);
            *c.fmt = tag_str;

            let msg_col = match line.level {
                DevLogLevel::Error => theme::hex(0xffa094),
                DevLogLevel::Warn => theme::hex(0xf4d394),
                DevLogLevel::Debug => rgba(176, 190, 206, 0.84),
                DevLogLevel::Info => rgba(232, 238, 245, 0.92),
            };
            p.text(lx, b, &line.message, msg_st, msg_col);
        }
    }

    p.set_scissor(None, [vp.w, vp.h]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pause_time_uses_game_minutes_and_wraps_at_midnight() {
        assert_eq!(game_time(0.0), "12:00 AM");
        assert_eq!(game_time(12.0), "12:00 PM");
        assert_eq!(game_time(17.58), "5:34 PM");
        assert_eq!(game_time(24.0), "12:00 AM");
    }

    /// (`PLAY_TEXT_HALO`, eo-app `--play-hud`) The halo's alpha is derived, not chosen: at the
    /// line box's corner the clock's and the street line's text keep WCAG 2.2's 4.5:1 over
    /// pure white, in linear light and on sRGB-encoded values; 1 % less alpha would not.
    #[test]
    fn the_play_text_halo_keeps_4_5_to_1_over_white() {
        use crate::contrast::{ratio, relative_luminance, WCAG_TEXT_MIN};
        let to_lin = |v: f64| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        let to_srgb = |l: f64| if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
        let h = &PLAY_TEXT_HALO;
        let cov = h.coverage_at_line_box();
        assert!(cov > 0.99 && cov < 1.0, "coverage {cov}");
        for ink in [CLOCK_INK, theme::hex(0xf8f6f1)] {
            let text = [ink.r, ink.g, ink.b];
            let t = relative_luminance(text);
            let a = h.alpha_for(text);
            assert!(a > 0.8 && a < 0.9, "alpha {a}");
            let linear = h.surround_luminance(text, 1.0, cov);
            assert!(ratio(t, linear) >= WCAG_TEXT_MIN - 1e-9, "linear blend: {:.3}:1", ratio(t, linear));
            let halo_srgb = f64::from(h.rgb[1]) / 255.0; // near black: its green channel stands for it
            let encoded = to_lin(to_srgb(1.0) * (1.0 - a * cov) + halo_srgb * a * cov);
            assert!(ratio(t, encoded) >= WCAG_TEXT_MIN, "sRGB blend: {:.2}:1", ratio(t, encoded));
            assert!(ratio(t, h.surround_luminance(text, 1.0, cov * 0.99)) < WCAG_TEXT_MIN, "the alpha is the least, not a margin");
        }
    }

    #[test]
    fn the_minimap_draws_the_way_where_the_radar_shows_the_ground() {
        // the car itself sits where the chevron is drawn
        let h = 200.0;
        let pts = minimap_points(&[[10.0, 20.0], [10.0, -40.0], [40.0, 20.0]], [0.0, 0.0], h, 1.0, [10.0, 20.0], 0.0);
        let below = (hud::CAM_HEIGHT_M / hud::CAM_BACK_M).atan() - hud::CAM_PITCH_DEG.to_radians();
        let car = pts[0].unwrap();
        assert!(car[0].abs() < 1e-3 && (car[1] - hud::FOCAL_RATIO * h * below.tan()).abs() < 0.1, "{car:?}");
        assert!(pts[1].unwrap()[1] < car[1], "north is up");
        assert!(pts[2].unwrap()[0] > 0.0, "east is right");
        // looking further, the car keeps its place and the way ahead draws in toward it
        let far = minimap_points(&[[10.0, 20.0], [10.0, -40.0]], [0.0, 0.0], h, 1.5, [10.0, 20.0], 0.0);
        assert!((far[0].unwrap()[1] - car[1]).abs() < 0.1);
        assert!(far[1].unwrap()[1] > pts[1].unwrap()[1]);
    }

    #[test]
    fn nearby_map_badges_wait_for_zoom_only_when_decluttered() {
        let here = Rect::new(100.0, 100.0, 24.0, 24.0);
        let near = Rect::new(116.0, 100.0, 24.0, 24.0);
        let apart = Rect::new(132.0, 100.0, 24.0, 24.0);
        assert!(map_badge_fits(here, &[], true));
        assert!(!map_badge_fits(near, &[here], true));
        assert!(map_badge_fits(apart, &[here], true));
        assert!(map_badge_fits(near, &[here], false));
    }

    /// The card's distance and walking time: miles to a tenth, feet under a
    /// tenth of a mile, the minutes rounded up, hours past an hour.
    #[test]
    fn the_card_gives_the_distance_and_the_walking_time() {
        let v = 1.067; // CA MUTCD's walking speed, 3.5 ft/s
        assert_eq!(walk_line(0.4 * 1609.344, v), "0.4 mi \u{b7} 11 min walk");
        assert_eq!(walk_line(30.0, v), "100 ft \u{b7} 1 min walk");
        assert_eq!(walk_line(0.0, v), "0 ft \u{b7} 1 min walk");
        assert_eq!(walk_line(10_000.0, v), "6.2 mi \u{b7} 2 h 37 min walk");
    }

    #[test]
    fn a_pixel_on_the_pause_map_is_the_city_point_drawn_there() {
        let vp = Viewport { w: 1920.0, h: 1080.0 };
        let view = (1500.0, -800.0, 0.25);
        assert_eq!(pause_world_at(view, vp, [960.0, 540.0]), [1500.0, -800.0], "the centre is the view's centre");
        for world in [[1500.0, -800.0], [1700.0, -900.0], [-2000.0, 4000.0]] {
            // `pause_map_fullbleed`'s `to_px`, then back.
            let px = [vp.w * 0.5 + (world[0] - view.0) * view.2, vp.h * 0.5 + (world[1] - view.1) * view.2];
            let back = pause_world_at(view, vp, px);
            assert!((back[0] - world[0]).abs() < 1e-2 && (back[1] - world[1]).abs() < 1e-2, "{world:?} -> {px:?} -> {back:?}");
        }
    }
}
