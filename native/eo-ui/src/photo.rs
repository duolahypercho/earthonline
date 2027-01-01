//! Photo mode overlay: mirrorless optical viewfinder framing, AF reticle pill,
//! floating frosted-glass bottom optical-telemetry bar, and frosted-glass side
//! studio drawer with segmented tabs, procedural chevrons, circular-thumb
//! sliders, and crisp keycap footer.
//!
//! While a panel is set the HUD is hidden (photo mode replaces the HUD).

mod engine;
pub use engine::host::EditorProject;
use crate::draw::{Painter, Rect};
use crate::icons;
use crate::text::{Stack, TextStyle};
use crate::theme::{self, Len, Viewport, ds, pause, px, rgba, vw};

/// One row: a label, its value as text, and where the value sits in its range.
#[derive(Clone, Debug, PartialEq)]
pub struct PhotoRow {
    pub label: String,
    pub value: String,
    /// 0..1 along the row's range (a slider), None for a choice.
    pub frac: Option<f32>,
    /// A small line under the row (for example "Only you see this").
    pub note: Option<String>,
    /// Normalized bars in chronological order. A gap is an unobserved value.
    pub trend: Vec<Option<f32>>,
}

impl PhotoRow {
    pub fn new(label: &str, value: String, frac: Option<f32>) -> Self {
        Self { label: label.to_string(), value, frac, note: None, trend: Vec::new() }
    }
    pub fn note(mut self, n: &str) -> Self {
        self.note = Some(n.to_string());
        self
    }
}

/// Where the focus is taken, on the screen.
#[derive(Clone, Debug, PartialEq)]
pub struct Reticle {
    /// 0..1 across and down the screen.
    pub x: f32,
    pub y: f32,
    /// The lens has reached the distance (the brackets turn warm brass).
    pub locked: bool,
    /// The distance, under the brackets.
    pub label: String,
}

/// What the panel shows this frame.
#[derive(Clone, Debug, PartialEq)]
pub struct PhotoPanel {
    /// Other in-game tools can reuse this drawer in the same viewport.
    pub title: Option<String>,
    /// One line under the title (lens, aperture, focus, exposure).
    pub summary: String,
    /// The pages' names and the one shown.
    pub tabs: Vec<String>,
    pub tab: usize,
    /// The shown page's rows.
    pub rows: Vec<PhotoRow>,
    pub selected: usize,
    /// (key, what it does) along the foot.
    pub hints: Vec<(String, String)>,
    /// A transient line (a saved photo), shown above the bottom optical bar.
    pub toast: Option<String>,
    /// Draw the rule-of-thirds guides.
    pub thirds: bool,
    /// The picture's aspect when letterboxed (the guides fit it), and where its opening sits (-1 top .. 1 bottom).
    pub frame_aspect: Option<f32>,
    pub frame_offset: f32,
    /// The column itself (hidden: only the guides, the reticle and the toast).
    pub visible: bool,
    /// The column at the left edge (else the right).
    pub dock_left: bool,
    /// The column's opacity (it fades back while the camera moves).
    pub alpha: f32,
    pub reticle: Option<Reticle>,
    /// Draw previous/next page arrows in the header (the live editor's drawer).
    pub nav: bool,
}

impl Default for PhotoPanel {
    fn default() -> Self {
        Self {
            title: None,
            summary: String::new(),
            tabs: vec![],
            tab: 0,
            rows: vec![],
            selected: 0,
            hints: vec![],
            toast: None,
            thirds: false,
            frame_aspect: None,
            frame_offset: 0.0,
            visible: true,
            dock_left: false,
            alpha: 1.0,
            reticle: None,
            nav: false,
        }
    }
}

/// What a pointer press on the photo/editor drawer hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelHit {
    /// A row: its index, and -1 on the left half (step back) or 1 on the right
    /// (step forward / toggle / activate).
    Row { index: usize, side: i8 },
    /// A tab in the segmented strip.
    Tab(usize),
    /// The header's previous (-1) or next (1) page arrow.
    Nav(i8),
    /// Inside the drawer, outside a control.
    Blank,
}

/// Hit-test the drawer drawn by [`draw`] at window-pixel `pos`. None when the
/// panel is hidden/closed or the point is outside the drawer.
pub fn hit_test(panel: &PhotoPanel, vp: Viewport, pos: [f32; 2]) -> Option<PanelHit> {
    if !panel.visible || panel.alpha <= 0.0 {
        return None;
    }
    if panel.nav && !panel.tabs.is_empty() { return engine::hit(panel, vp, pos); }
    let edge = (vp.h * 0.042).clamp(16.0, 36.0);
    let w = PANEL_W.px(vp, theme::REM_PX);
    let px0 = if panel.dock_left { edge } else { vp.w - edge - w };
    // (the same constants as `draw`: value 14.5 px, note 11.5 px, one hint line)
    let row_h = |row: &PhotoRow| {
        9.0 + 14.5 * 1.15
            + if row.frac.is_some() { 15.0 } else { 2.0 }
            + if row.note.is_some() { 3.0 + 11.5 * 1.25 } else { 0.0 }
            + 9.0
    };
    let total: f32 = panel.rows.iter().map(row_h).sum();
    let pad = 18.0;
    let iw = w - 2.0 * pad;
    let foot_h = 12.0 + 1.0 * (20.0 + 6.0);
    let head_h = 26.0;
    let tabs_h = if panel.tabs.is_empty() { 0.0 } else { 30.0 + 10.0 };
    let head_total = head_h + 12.0 + tabs_h + 1.0 + 8.0;
    let h = (2.0 * pad + head_total + total + foot_h + 6.0).min(vp.h - 2.0 * edge);
    let drawer = Rect::new(px0, edge, w, h);
    if !drawer.contains(pos) {
        return None;
    }
    let x = drawer.x + pad;
    if panel.nav {
        let cy = drawer.y + pad + (head_h - 18.0) * 0.5;
        let right = Rect::new(x + iw - 18.0, cy, 18.0, 18.0);
        let left = Rect::new(right.x - 26.0, cy, 18.0, 18.0);
        if left.contains(pos) {
            return Some(PanelHit::Nav(-1));
        }
        if right.contains(pos) {
            return Some(PanelHit::Nav(1));
        }
    }
    let tabs_y = drawer.y + pad + head_h + 12.0;
    if !panel.tabs.is_empty() {
        let strip = Rect::new(x, tabs_y, iw, 30.0);
        if strip.contains(pos) {
            let inner_pad = 3.0;
            let seg_w = (iw - 2.0 * inner_pad) / panel.tabs.len() as f32;
            let i = ((pos[0] - strip.x - inner_pad) / seg_w).floor();
            if i >= 0.0 && (i as usize) < panel.tabs.len() {
                return Some(PanelHit::Tab(i as usize));
            }
            return Some(PanelHit::Blank);
        }
    }
    let rows_y = drawer.y + pad + head_h + 12.0 + tabs_h + 9.0;
    let rows_bottom = drawer.bottom() - pad - foot_h;
    let avail = (rows_bottom - rows_y).max(40.0);
    let mut scroll = 0.0;
    if total > avail {
        let before: f32 = panel.rows.iter().take(panel.selected).map(row_h).sum();
        let sel_h = panel.rows.get(panel.selected).map(row_h).unwrap_or(0.0);
        scroll = (before + sel_h * 0.5 - avail * 0.5).clamp(0.0, total - avail);
    }
    if pos[1] >= rows_y && pos[1] < rows_bottom {
        let mut ry = rows_y - scroll;
        for (i, row) in panel.rows.iter().enumerate() {
            let rh = row_h(row);
            let rr = Rect::new(x - 6.0, ry, iw + 12.0, rh - 2.0);
            if rr.contains(pos) {
                let side = if pos[0] < x + iw * 0.5 { -1 } else { 1 };
                return Some(PanelHit::Row { index: i, side });
            }
            ry += rh;
        }
    }
    Some(PanelHit::Blank)
}

/// Side studio drawer width.
pub const PANEL_W: Len = Len::Clamp(px(316.0), vw(21.0), px(396.0));

/// The picture's rectangle: the screen, or the letterbox's opening.
pub fn picture(vp: Viewport, aspect: Option<f32>, offset: f32) -> Rect {
    let o = offset.clamp(-1.0, 1.0);
    match aspect {
        Some(a) if a > vp.w / vp.h => {
            let h = vp.w / a;
            Rect::new(0.0, (vp.h - h) * 0.5 * (1.0 + o), vp.w, h)
        }
        Some(a) => {
            let w = vp.h * a;
            Rect::new((vp.w - w) * 0.5 * (1.0 + o), 0.0, w, vp.h)
        }
        None => Rect::new(0.0, 0.0, vp.w, vp.h),
    }
}

fn st(stack: Stack, weight: u16, size: f32) -> TextStyle {
    TextStyle::new(stack, weight, size)
}

/// Optical viewfinder corner brackets inset inside `pic`, skipping any corner occluded by the drawer.
fn viewfinder_corners(p: &mut Painter, pic: Rect, drawer: Option<Rect>) {
    let inset = 22.0;
    let arm = 20.0;
    let t = 1.5;
    let line = rgba(255, 255, 255, 0.45);
    let under = rgba(0, 0, 0, 0.30);
    let corners = [
        (pic.x + inset, pic.y + inset, 1.0f32, 1.0f32),
        (pic.right() - inset, pic.y + inset, -1.0, 1.0),
        (pic.x + inset, pic.bottom() - inset, 1.0, -1.0),
        (pic.right() - inset, pic.bottom() - inset, -1.0, -1.0),
    ];
    for (cx, cy, sx, sy) in corners {
        if let Some(dr) = drawer {
            let pad_dr = Rect::new(dr.x - 14.0, dr.y - 14.0, dr.w + 28.0, dr.h + 28.0);
            if pad_dr.contains([cx, cy]) || pad_dr.contains([cx + sx * arm, cy]) || pad_dr.contains([cx, cy + sy * arm]) {
                continue;
            }
        }
        let hx = if sx > 0.0 { cx } else { cx - arm };
        let vy = if sy > 0.0 { cy } else { cy - arm };
        for (c, o) in [(under, 1.0), (line, 0.0)] {
            p.rect(Rect::new(hx + o, cy - t * 0.5 + o, arm, t), c);
            p.rect(Rect::new(cx - t * 0.5 + o, vy + o, t, arm), c);
        }
    }
}

/// Refined AF brackets: four thin optical corners, center dot, and glass focus distance pill.
fn reticle(p: &mut Painter, vp: Viewport, r: &Reticle) {
    let (cx, cy) = ((r.x * vp.w).round(), (r.y * vp.h).round());
    let s = (vp.h * 0.03).clamp(18.0, 38.0);
    let arm = (s * 0.40).round();
    let col = if r.locked { ds::ACCENT_BRIGHT } else { rgba(244, 242, 237, 0.88) };
    let under = rgba(0, 0, 0, 0.34);
    for (dx, dy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let x = cx + dx * s;
        let y = cy + dy * s;
        for (c, o) in [(under, 1.0), (col, 0.0)] {
            let hx = if dx < 0.0 { x } else { x - arm };
            let vy = if dy < 0.0 { y } else { y - arm };
            p.rect(Rect::new(hx + o, y - 0.75 + o, arm, 1.5), c);
            p.rect(Rect::new(x - 0.75 + o, vy + o, 1.5, arm), c);
        }
    }
    p.ellipse(cx + 0.5, cy + 0.5, 1.8, 1.8, 0.0, under);
    p.ellipse(cx, cy, 1.5, 1.5, 0.0, col);
    if !r.label.is_empty() {
        let ls = st(Stack::HudMono, 500, 12.0).tracking(0.03);
        let tw = p.text_width(&r.label, ls);
        let pw = tw + 16.0;
        let ph = 22.0;
        let pr = Rect::new(cx - pw * 0.5, cy + s + 8.0, pw, ph);
        p.rrect(pr, ds::R_CONTROL, rgba(8, 12, 18, 0.72));
        p.rrect_stroke(pr, ds::R_CONTROL, 1.0, if r.locked { ds::ACCENT.alpha(0.45) } else { ds::RIM_SUBTLE });
        let b = p.text.baseline(ls, pr.y + (ph - ls.size * 1.15) * 0.5, 1.15);
        p.text(pr.x + 8.0, b, &r.label, ls, col);
    }
}

pub(crate) fn draw(p: &mut Painter, vp: Viewport, panel: &PhotoPanel) {
    if panel.nav && !panel.tabs.is_empty() {
        if panel.visible && panel.alpha > 0.0 { engine::draw(p, vp, panel); }
        return;
    }
    let pic = picture(vp, panel.frame_aspect, panel.frame_offset);
    let edge = (vp.h * 0.042).clamp(16.0, 36.0);
    let w = PANEL_W.px(vp, theme::REM_PX);
    let alpha = panel.alpha.clamp(0.0, 1.0);
    let open = panel.visible && alpha > 0.0;
    let px0 = if panel.dock_left { edge } else { vp.w - edge - w };

    // Precompute drawer rect height so corner brackets and guides respect it accurately.
    let label = st(Stack::PauseCondensed, 600, 12.5).tracking(0.11).upper();
    let value = st(Stack::HudMono, 500, 14.5);
    let note = st(Stack::Pause, 400, 11.5);
    let hint_key = st(Stack::HudMono, 600, 10.5);
    let hint_lbl = st(Stack::Pause, 400, 11.5);
    let tab_st = st(Stack::PauseCondensed, 600, 12.0).tracking(0.16).upper();

    let row_h = |row: &PhotoRow| {
        9.0 + value.size * 1.15
            + if row.frac.is_some() { 15.0 } else { 2.0 }
            + if row.note.is_some() { 3.0 + note.size * 1.25 } else { 0.0 }
            + 9.0
    };
    let total: f32 = panel.rows.iter().map(row_h).sum();
    let pad = 18.0;
    let iw = w - 2.0 * pad;

    // Keycap hint footer line wrapping.
    let kh = 20.0;
    let mut hint_lines = 1usize;
    {
        let mut hx = 0.0;
        for (k, what) in &panel.hints {
            let kw = if k == "Arrows" { 24.0 } else { (p.text_width(k, hint_key) + 12.0).max(22.0) };
            let ww = p.text_width(what, hint_lbl);
            if hx + kw + 6.0 + ww > iw && hx > 0.0 {
                hx = 0.0;
                hint_lines += 1;
            }
            hx += kw + 6.0 + ww + 12.0;
        }
    }
    let foot_h = 12.0 + hint_lines as f32 * (kh + 6.0);
    let head_h = 26.0;
    let tabs_h = if panel.tabs.is_empty() { 0.0 } else { 30.0 + 10.0 };
    let head_total = head_h + 12.0 + tabs_h + 1.0 + 8.0;
    let h = (2.0 * pad + head_total + total + foot_h + 6.0).min(vp.h - 2.0 * edge);
    let drawer_rect = Rect::new(px0, edge, w, h);

    // Unobstructed viewfinder opening.
    let (view_l, view_r) = match (open, panel.dock_left) {
        (true, false) => (pic.x, (px0 - 12.0).min(pic.right())),
        (true, true) => ((px0 + w + 12.0).max(pic.x), pic.right()),
        _ => (pic.x, pic.right()),
    };

    // 1. Optical viewfinder corner brackets & rule-of-thirds guides.
    viewfinder_corners(p, pic, open.then_some(drawer_rect));
    if panel.thirds {
        let line = rgba(255, 255, 255, 0.28);
        let under = rgba(0, 0, 0, 0.18);
        for k in [1.0f32, 2.0] {
            let x = (pic.x + pic.w * k / 3.0).round();
            let y = (pic.y + pic.h * k / 3.0).round();
            if x - 2.0 > view_l && x + 2.0 < view_r {
                p.rect(Rect::new(x + 1.0, pic.y, 1.0, pic.h), under);
                p.rect(Rect::new(x, pic.y, 1.0, pic.h), line);
            }
            if view_r > view_l {
                p.rect(Rect::new(view_l, y + 1.0, view_r - view_l, 1.0), under);
                p.rect(Rect::new(view_l, y, view_r - view_l, 1.0), line);
            }
        }
    }

    // 2. AF focus reticle.
    if let Some(r) = &panel.reticle {
        reticle(p, vp, r);
    }

    // 3. Floating Bottom Optical-Telemetry Bar (when drawer is open & summary present).
    let show_telemetry = open && !panel.summary.is_empty() && (view_r - view_l) > 180.0;
    if show_telemetry {
        let keep = p.opacity;
        p.opacity = keep * alpha;
        let ss = st(Stack::HudMono, 500, 13.0).tracking(0.02);
        let sw = p.text_width(&panel.summary, ss);
        let bar_h = 34.0;
        let bar_y = (pic.bottom() - 52.0).round();
        let clear_below_drawer = bar_y > drawer_rect.bottom() + 14.0;
        let bar_w = if clear_below_drawer {
            (sw + 44.0).min((pic.w - 48.0).max(120.0))
        } else {
            (sw + 44.0).min((view_r - view_l - 24.0).max(120.0))
        };
        let bar_x = if clear_below_drawer {
            (pic.x + (pic.w - bar_w) * 0.5).round()
        } else {
            ((view_l + view_r - bar_w) * 0.5).round()
        };
        let bar_r = Rect::new(bar_x, bar_y, bar_w, bar_h);
        p.shadow(bar_r, ds::R_CARD, 8.0, 18.0, ds::SHADOW);
        p.glass(bar_r, ds::R_CARD, ds::GLASS_ELEVATED, 0.10, 0.12);
        p.ellipse(bar_r.x + 18.0, bar_r.y + bar_h * 0.5, 3.0, 3.0, 0.0, ds::ACCENT);
        let sb = p.text.baseline(ss, bar_r.y + (bar_h - ss.size * 1.15) * 0.5, 1.15);
        p.text(bar_r.x + 30.0, sb, &panel.summary, ss, ds::INK);
        p.opacity = keep;
    }

    // 4. Toast notification (positioned cleanly above the optical-telemetry bar).
    if let Some(t) = &panel.toast {
        let ts = st(Stack::Pause, 500, 13.5).tracking(0.02);
        let tw = p.text_width(t, ts);
        let th = 34.0;
        let ty = if show_telemetry { pic.bottom() - 96.0 } else { pic.bottom() - 68.0 };
        let tr = Rect::new(((view_l + view_r - (tw + 38.0)) * 0.5).round(), ty.round(), tw + 38.0, th);
        p.shadow(tr, ds::R_CARD, 6.0, 16.0, ds::SHADOW);
        p.glass(tr, ds::R_CARD, ds::GLASS_ELEVATED, 0.10, 0.12);
        p.rrect(Rect::new(tr.x + 1.0, tr.y + 6.0, 3.0, tr.h - 12.0), 1.5, ds::ACCENT);
        let b = p.text.baseline(ts, tr.y + (th - ts.size * 1.15) * 0.5, 1.15);
        p.text(tr.x + 19.0, b, t, ts, ds::INK);
    }

    if !open {
        return;
    }

    // 5. Frosted-Glass Side Studio Drawer.
    let keep = p.opacity;
    p.opacity = keep * alpha;
    let r = drawer_rect;
    p.shadow(r, ds::R_SHEET, 12.0, 24.0, ds::SHADOW);
    p.glass(r, ds::R_SHEET, ds::GLASS_SHEET, 0.12, 0.11);

    let x = r.x + pad;
    let mut y = r.y + pad;

    // Header: aperture icon + PHOTO MODE.
    let ts = st(Stack::PauseCondensed, 600, 14.0).tracking(0.22).upper();
    icons::camera_aperture(p, Rect::new(x, y + (head_h - 18.0) * 0.5, 18.0, 18.0), ds::ACCENT);
    let hb = p.text.baseline(ts, y + (head_h - ts.size * 1.15) * 0.5, 1.15);
    p.text(x + 26.0, hb, panel.title.as_deref().unwrap_or("Photo mode"), ts, ds::INK);
    if panel.nav {
        let cy = r.y + pad + (head_h - 18.0) * 0.5;
        let right = Rect::new(x + iw - 18.0, cy, 18.0, 18.0);
        let left = Rect::new(right.x - 26.0, cy, 18.0, 18.0);
        for (box_r, forward) in [(left, false), (right, true)] {
            p.rrect(box_r, 6.0, ds::WELL);
            let chev = Rect::new(box_r.x + 4.0, box_r.y + 3.0, 12.0, 12.0);
            if forward {
                icons::chevron_right(p, chev, ds::INK);
            } else {
                icons::chevron_left(p, chev, ds::INK);
            }
        }
    }
    y += head_h + 12.0;

    // Segmented 3-Tab Strip (CAMERA | LOOK | FRAME).
    if !panel.tabs.is_empty() {
        let strip_r = Rect::new(x, y, iw, 30.0);
        p.rrect(strip_r, 8.0, ds::WELL);
        let n = panel.tabs.len() as f32;
        let inner_pad = 3.0;
        let seg_w = (iw - 2.0 * inner_pad) / n;
        for (i, name) in panel.tabs.iter().enumerate() {
            let sr = Rect::new(strip_r.x + inner_pad + i as f32 * seg_w, strip_r.y + inner_pad, seg_w, strip_r.h - 2.0 * inner_pad);
            let on = i == panel.tab;
            if on {
                p.rrect(sr, ds::R_CONTROL, rgba(229, 154, 75, 0.22));
                p.rrect(Rect::new(sr.x + 8.0, sr.y, sr.w - 16.0, 1.0), 0.5, rgba(255, 244, 224, 0.22));
            }
            let tw = p.text_width(name, tab_st);
            let tb = p.text.baseline(tab_st, sr.y + (sr.h - tab_st.size * 1.15) * 0.5, 1.15);
            p.text(sr.x + (sr.w - tw) * 0.5, tb, name, tab_st, if on { ds::ACCENT_BRIGHT } else { ds::INK_SEC });
        }
        y += tabs_h;
    }

    p.rect(Rect::new(x, y, iw, 1.0), ds::DIVIDER);
    y += 9.0;

    // Borderless scrolled rows.
    let rows_bottom = r.bottom() - pad - foot_h;
    let avail = (rows_bottom - y).max(40.0);
    let mut scroll = 0.0;
    if total > avail {
        let before: f32 = panel.rows.iter().take(panel.selected).map(row_h).sum();
        let sel_h = panel.rows.get(panel.selected).map(row_h).unwrap_or(0.0);
        scroll = (before + sel_h * 0.5 - avail * 0.5).clamp(0.0, total - avail);
    }
    let screen = [vp.w, vp.h];
    p.set_scissor(Some(Rect::new(r.x + 2.0, y, r.w - 4.0, avail)), screen);
    let mut ry = y - scroll;
    let chev_sz = 9.0;
    for (i, row) in panel.rows.iter().enumerate() {
        let rh = row_h(row);
        let sel = i == panel.selected;
        let rr = Rect::new(x - 6.0, ry, iw + 12.0, rh - 2.0);
        if sel {
            p.rrect(rr, 8.0, ds::ROW_ACTIVE);
            p.rrect(Rect::new(rr.x + 1.0, rr.y + 6.0, 2.5, (rr.h - 12.0).max(8.0)), 1.25, ds::ACCENT);
        }
        let yy = ry + 8.0;
        let vb = p.text.baseline(value, yy, 1.15);
        p.text(x + 2.0, vb, &row.label, label, if sel { ds::INK } else { ds::INK_SEC });

        // Right-aligned tabular value flanked by procedural chevrons (no missing glyphs).
        let vw_ = p.text_width(&row.value, value);
        let right = x + iw - 2.0;
        let chev_y = yy + (value.size * 1.15 - chev_sz) * 0.5;
        let ac = if sel { ds::ACCENT } else { ds::INK_MUTED };
        icons::chevron_right(p, Rect::new(right - chev_sz, chev_y, chev_sz, chev_sz), ac);
        let vx = right - chev_sz - 6.0 - vw_;
        p.text(vx, vb, &row.value, value, if sel { ds::ACCENT_BRIGHT } else { ds::INK });
        icons::chevron_left(p, Rect::new(vx - 6.0 - chev_sz, chev_y, chev_sz, chev_sz), ac);

        let mut ly = yy + value.size * 1.15 + 4.0;
        if let Some(f) = row.frac {
            let f = f.clamp(0.0, 1.0);
            let sx = x + 2.0;
            let sw = iw - 4.0;
            let cy = ly + 5.0;
            let fx = sx + 5.5 + (sw - 11.0).max(0.0) * f;
            p.rrect(Rect::new(sx, cy - 1.5, sw, 3.0), 1.5, pause::SLIDER_RULE);
            let fw = (fx - sx).max(2.0);
            if sel {
                p.rrect(Rect::new(sx, cy - 1.5, fw, 3.0), 1.5, ds::ACCENT);
                p.ellipse(fx, cy, 10.5, 10.5, 0.0, ds::ACCENT.alpha(0.22));
                p.ellipse(fx, cy, 5.8, 5.8, 0.0, ds::ACCENT_BRIGHT);
                p.ellipse(fx, cy, 3.8, 3.8, 0.0, theme::hex(0xfaf8f4));
            } else {
                p.rrect(Rect::new(sx, cy - 1.5, fw, 3.0), 1.5, ds::ACCENT.alpha(0.48));
                p.ellipse(fx, cy, 4.8, 4.8, 0.0, ds::INK);
            }
            ly += 13.0;
        }
        if let Some(n) = &row.note {
            let nb = p.text.baseline(note, ly + 1.0, 1.25);
            p.text(x + 2.0, nb, n, note, rgba(154, 168, 186, 0.88));
        }
        if !sel && i + 1 < panel.rows.len() && i + 1 != panel.selected {
            p.rect(Rect::new(x + 2.0, ry + rh - 1.0, iw - 4.0, 1.0), ds::DIVIDER);
        }
        ry += rh;
    }
    p.set_scissor(None, screen);

    // Compact Keycap Footer.
    let fy = rows_bottom + 6.0;
    p.rect(Rect::new(x, fy, iw, 1.0), ds::DIVIDER);
    let mut hx = x;
    let mut hy = fy + 10.0;
    for (k, what) in &panel.hints {
        let is_arrows = k == "Arrows";
        let kw = if is_arrows { 24.0 } else { (p.text_width(k, hint_key) + 12.0).max(22.0) };
        let ww = p.text_width(what, hint_lbl);
        if hx + kw + 6.0 + ww > x + iw + 0.5 && hx > x {
            hx = x;
            hy += kh + 6.0;
        }
        let kr = Rect::new(hx, hy, kw, kh);
        p.rrect(kr, ds::R_KEYCAP, ds::WELL);
        p.rrect_stroke(kr, ds::R_KEYCAP, 1.0, pause::KBD_BORDER);
        if is_arrows {
            icons::key_arrows(p, Rect::new(kr.x + (kr.w - 13.0) * 0.5, kr.y + (kr.h - 13.0) * 0.5, 13.0, 13.0), ds::INK);
        } else {
            let tw = p.text_width(k, hint_key);
            let kb = p.text.baseline(hint_key, kr.y + (kh - hint_key.size * 1.1) * 0.5, 1.1);
            p.text(kr.x + (kw - tw) * 0.5, kb, k, hint_key, ds::INK);
        }
        let lb = p.text.baseline(hint_lbl, kr.y + (kh - hint_lbl.size * 1.15) * 0.5, 1.15);
        p.text(hx + kw + 6.0, lb, what, hint_lbl, ds::INK_SEC);
        hx += kw + 6.0 + ww + 12.0;
    }

    p.opacity = keep;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_test_finds_rows_nav_and_blank_inside_the_drawer() {
        let vp = Viewport { w: 1920.0, h: 1080.0 };
        let panel = PhotoPanel {
            rows: vec![
                PhotoRow::new("first", "On".into(), None),
                PhotoRow::new("second", "Off".into(), None),
            ],
            dock_left: true,
            nav: true,
            ..Default::default()
        };
        assert_eq!(hit_test(&panel, vp, [5.0, 5.0]), None);
        assert_eq!(hit_test(&panel, vp, [100.0, 110.0]), Some(PanelHit::Row { index: 0, side: -1 }));
        assert_eq!(hit_test(&panel, vp, [300.0, 110.0]), Some(PanelHit::Row { index: 0, side: 1 }));
        assert_eq!(hit_test(&panel, vp, [100.0, 150.0]), Some(PanelHit::Row { index: 1, side: -1 }));
        assert_eq!(hit_test(&panel, vp, [405.0, 67.0]), Some(PanelHit::Nav(1)));
        assert_eq!(hit_test(&panel, vp, [379.0, 67.0]), Some(PanelHit::Nav(-1)));
        assert_eq!(hit_test(&panel, vp, [100.0, 200.0]), Some(PanelHit::Blank));
        assert_eq!(hit_test(&panel, vp, [100.0, 1000.0]), None);
        let hidden = PhotoPanel { visible: false, ..panel };
        assert_eq!(hit_test(&hidden, vp, [100.0, 110.0]), None);
    }

    #[test]
    fn the_picture_is_the_letterbox_opening() {
        let vp = Viewport { w: 1920.0, h: 1080.0 };
        assert_eq!(picture(vp, None, 0.0), Rect::new(0.0, 0.0, 1920.0, 1080.0));
        let scope = picture(vp, Some(2.39), 0.0);
        assert!((scope.h - 1920.0 / 2.39).abs() < 1e-3 && (scope.y - (1080.0 - scope.h) * 0.5).abs() < 1e-3);
        let low = picture(vp, Some(2.39), 1.0);
        assert!((low.bottom() - 1080.0).abs() < 1e-3, "{low:?}");
        assert!(picture(vp, Some(2.39), -1.0).y.abs() < 1e-3);
        let square = picture(vp, Some(1.0), 0.0);
        assert!((square.w - 1080.0).abs() < 1e-3 && (square.x - 420.0).abs() < 1e-3);
    }
}
