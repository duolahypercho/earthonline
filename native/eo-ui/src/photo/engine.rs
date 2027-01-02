//! A project-independent editor around the native play viewport. Drawing and
//! hit testing share a layout so a hidden or scrolled row cannot take input.
use super::*;
use theme::Color;
pub(super) mod host;

// Keep the editor independent of the project's color grade and HUD theme.
// Opaque surfaces prevent the game underneath from tinting the controls.
const fn gray(level: u8) -> Color {
    theme::rgb(level, level, level)
}

const PAPER: Color = gray(23);
const TOOLBAR: Color = gray(29);
const CONTROL: Color = gray(49);
const SELECTED: Color = gray(57);
const MUTED: Color = gray(190);
const TEXT: Color = gray(241);
const ACTIVE: Color = gray(255);
const LINE: Color = gray(62);
const BAR: f32 = 38.;
const STEP: f32 = 49.;
const TWO_COLUMNS: f32 = 250.;

struct Layout {
    left: f32,
    right: Rect,
    strip: Rect,
    tabs: Vec<(usize, Rect)>,
    rows: Vec<(usize, Rect)>,
    arrows: [(i8, Rect); 2],
    toolbar_nav: bool,
    header: f32,
}

fn visible(len: usize, pos: usize, count: usize) -> std::ops::Range<usize> {
    let first = pos.saturating_sub(count / 2).min(len.saturating_sub(count));
    first..len.min(first + count)
}

fn layout(panel: &PhotoPanel, vp: Viewport) -> Layout {
    // Keep the camera target clear even at half a laptop window. Give the
    // focused row space before allocating a footer and a panel header.
    let width = (vp.w * 0.27).clamp(295., 414.).min(vp.w * 0.48);
    let footer = if vp.h >= BAR * 2. + STEP { BAR } else { 0. };
    let strip = Rect::new(0., vp.h - footer, vp.w, footer);
    let right = Rect::new(vp.w - width, BAR, width, (strip.y - BAR).max(0.));
    let header = (right.h - STEP).clamp(0., 48.);
    let toolbar_nav = width < TWO_COLUMNS || header < 48.;
    let left = if vp.w >= 890. && !toolbar_nav {
        155.
    } else {
        0.
    };
    let mut tabs = Vec::new();
    if left > 0. {
        let step = (right.h / panel.tabs.len().max(1) as f32).clamp(21., 34.);
        for (i, k) in visible(panel.tabs.len(), panel.tab, (right.h / step) as usize).enumerate() {
            tabs.push((k, Rect::new(0., BAR + i as f32 * step, left, step)));
        }
    }
    let mut rows = Vec::new();
    let count = if right.h < STEP {
        0
    } else {
        (((right.h - header - 8.) / STEP) as usize).max(1)
    };
    for (i, k) in visible(panel.rows.len(), panel.selected, count).enumerate() {
        rows.push((
            k,
            Rect::new(
                right.x + 7.,
                BAR + header + i as f32 * STEP,
                (width - 14.).max(0.),
                STEP - 2.,
            ),
        ));
    }
    let (end, top) = if toolbar_nav {
        (vp.w - 96., 4.)
    } else {
        (vp.w, BAR + 6.)
    };
    let arrows = [
        (-1, Rect::new(end - 73., top, 30., 30.)),
        (1, Rect::new(end - 39., top, 30., 30.)),
    ];
    Layout {
        left,
        right,
        strip,
        tabs,
        rows,
        arrows,
        toolbar_nav,
        header,
    }
}

pub(super) fn hit(panel: &PhotoPanel, vp: Viewport, pos: [f32; 2]) -> Option<PanelHit> {
    let l = layout(panel, vp);
    for (k, r) in l.tabs {
        if r.contains(pos) {
            return Some(PanelHit::Tab(k));
        }
    }
    for (step, r) in l.arrows {
        if r.contains(pos) {
            return Some(PanelHit::Nav(step));
        }
    }
    for (index, r) in l.rows {
        if r.contains(pos) {
            let side = if pos[0] < r.x + r.w * 0.5 { -1 } else { 1 };
            return Some(PanelHit::Row { index, side });
        }
    }
    (l.right.contains(pos) || l.strip.contains(pos) || pos[0] < l.left || pos[1] < BAR)
        .then_some(PanelHit::Blank)
}

fn line(p: &mut Painter, x: f32, y: f32, width: f32, text: &str, size: f32, colour: Color) {
    if width < 12. {
        return;
    }
    let style = st(Stack::Pause, 500, size);
    let flat = text.replace(['\n', '\r', '\t'], " ");
    let mut shown: String = flat.chars().take(160).collect();
    if flat.len() > shown.len() || p.text_width(&shown, style) > width {
        let mut lo = 0;
        let mut hi = shown.chars().count();
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            let s: String = shown.chars().take(mid).chain(['…']).collect();
            if p.text_width(&s, style) <= width {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        shown = shown.chars().take(lo).chain(['…']).collect();
    }
    let baseline = p.text.baseline(style, y, 1.15);
    p.text(x, baseline, &shown, style, colour);
}

pub(super) fn draw(p: &mut Painter, vp: Viewport, panel: &PhotoPanel) {
    let d = layout(panel, vp);
    p.rect(Rect::new(0., 0., vp.w, BAR), TOOLBAR);
    p.rect(d.strip, TOOLBAR);
    p.rect(d.right, PAPER);
    p.rect(Rect::new(d.right.x, BAR, 1., d.right.h), LINE);
    p.rect(Rect::new(0., BAR - 1., vp.w, 1.), LINE);
    p.rect(Rect::new(0., d.strip.y, vp.w, 1.), LINE);
    if d.left > 0. {
        p.rect(Rect::new(0., BAR, d.left, d.right.h), PAPER);
        p.rect(Rect::new(d.left - 1., BAR, 1., d.right.h), LINE);
    }
    let title = panel.title.as_deref().unwrap_or("Inspector");
    // Notes and confirmation messages occupy the footer. Keep the keyboard
    // shortcut visible whenever it is the only alternative to the chevrons.
    if d.left == 0. {
        p.rrect(Rect::new(9., 8., 34., 22.), 6., CONTROL);
        line(p, 15., 11., 26., "Tab", 12., TEXT);
    }
    if d.toolbar_nav {
        line(p, 52., 10., d.arrows[0].1.x - 57., title, 14., ACTIVE);
    } else {
        if d.left == 0. {
            line(p, 49., 11., 43., "Panels", 12., MUTED);
        } else {
            line(p, 15., 10., 74., "Engine", 15., ACTIVE);
        }
        let divider = if d.left == 0. { 94. } else { 88. };
        p.rect(Rect::new(divider, 11., 1., 16.), LINE);
        line(p, 104., 10., vp.w - 208., &panel.summary, 14., TEXT);
    }
    p.rrect(Rect::new(vp.w - 94., 8., 30., 22.), 6., CONTROL);
    line(p, vp.w - 87., 11., 22., "F2", 12., TEXT);
    line(p, vp.w - 56., 10., 48., "Close", 13., MUTED);
    for (idx, r) in d.tabs {
        let on = panel.tab == idx;
        if on {
            p.rrect(Rect::new(r.x + 6., r.y + 2., r.w - 12., r.h - 4.), 7., TEXT);
        }
        line(
            p,
            r.x + 14.,
            r.y + r.h * 0.5 - 8.,
            r.w - 27.,
            &panel.tabs[idx],
            13.,
            if on { PAPER } else { MUTED },
        );
    }
    if !d.toolbar_nav {
        line(
            p,
            d.right.x + 15.,
            BAR + 12.,
            d.right.w - 100.,
            title,
            16.,
            TEXT,
        );
    } else if d.header >= 28. {
        line(
            p,
            d.right.x + 12.,
            BAR + (d.header - 16.) * 0.5,
            d.right.w - 24.,
            &panel.summary,
            13.,
            MUTED,
        );
    }
    for (dir, r) in d.arrows {
        p.rrect(r, 8., CONTROL);
        line(
            p,
            r.x + 10.,
            r.y + 5.,
            18.,
            if dir < 0 { "‹" } else { "›" },
            18.,
            TEXT,
        );
    }
    for (idx, r) in d.rows {
        let active = idx == panel.selected;
        let row = &panel.rows[idx];
        if active {
            p.rrect(r, 9., SELECTED);
            p.rrect(Rect::new(r.x, r.y + 12., 3., r.h - 24.), 1.5, ACTIVE);
        } else {
            p.rect(Rect::new(r.x + 9., r.bottom(), r.w - 18., 1.), LINE);
        }
        let stacked = d.right.w < TWO_COLUMNS;
        let y = r.y
            + if stacked || row.note.is_some() {
                5.
            } else {
                14.
            };
        let value = if active { ACTIVE } else { TEXT };
        if stacked {
            line(p, r.x + 9., y, r.w - 18., &row.label, 13., MUTED);
            line(p, r.x + 9., y + 18., r.w - 18., &row.value, 13., value);
        } else {
            line(p, r.x + 9., y, r.w * 0.54 - 14., &row.label, 13., TEXT);
            line(
                p,
                r.x + r.w * 0.54,
                y,
                r.w * 0.46 - 10.,
                &row.value,
                13.,
                value,
            );
        }
        if !row.trend.is_empty() {
            let step = (r.w - 18.) / row.trend.len() as f32;
            let baseline = r.bottom() - if stacked { 2. } else { 4. };
            for (i, v) in row.trend.iter().enumerate() {
                if let Some(v) = v.filter(|x| x.is_finite()) {
                    let height = (v.clamp(0., 1.) * if stacked { 6. } else { 18. }).max(1.);
                    let x = r.x + 9. + i as f32 * step;
                    p.rect(
                        Rect::new(x, baseline - height, (step - 0.5).max(1.), height),
                        if active { ACTIVE } else { MUTED },
                    );
                }
            }
        } else if !stacked && let Some(note) = &row.note {
            line(p, r.x + 9., y + 19., r.w - 18., note, 11.5, MUTED);
        }
        if let Some(f) = row.frac {
            p.rect(
                Rect::new(r.x + 9., r.bottom() - 3., (r.w - 18.) * f.clamp(0., 1.), 2.),
                ACTIVE,
            );
        }
    }
    if d.strip.h == 0. {
        return;
    }
    let detail = panel
        .rows
        .get(panel.selected)
        .and_then(|r| r.note.as_deref());
    let hints = if vp.w < 640. {
        "↑ ↓ Select   ← → Edit   Enter Apply"
    } else {
        "Tab   Panels      ↑ ↓   Select      ← →   Edit      Enter   Apply      Backspace   Undo"
    };
    let status = panel.toast.as_deref().or(detail).unwrap_or(hints);
    line(
        p,
        14.,
        d.strip.y + 11.,
        vp.w - 120.,
        status,
        13.,
        if panel.toast.is_some() { ACTIVE } else { MUTED },
    );
    line(
        p,
        vp.w - 88.,
        d.strip.y + 11.,
        80.,
        &format!(
            "{} / {}",
            panel.selected.saturating_add(1).min(panel.rows.len()),
            panel.rows.len()
        ),
        13.,
        ACTIVE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn engine_dock_is_neutral_and_keeps_labels_legible_over_selection() {
        for c in [PAPER, TOOLBAR, CONTROL, SELECTED, MUTED, TEXT, ACTIVE, LINE] {
            assert_eq!((c.r, c.g, c.a), (c.b, c.b, 1.));
        }
        let luminance = |color: Color| {
            let v = color.r as f32 / 255.;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        for (label, surface) in [
            (MUTED, SELECTED),
            (TEXT, CONTROL),
            (TEXT, PAPER),
            (MUTED, TOOLBAR),
        ] {
            assert!((luminance(label) + 0.05) / (luminance(surface) + 0.05) >= 4.5);
        }
    }

    #[test]
    fn engine_dock_tracks_keyboard_focus_in_short_and_narrow_windows() {
        let mut panel = PhotoPanel::editor(
            (0..25).map(|i| format!("Panel {i}")),
            17,
            (0..100)
                .map(|i| PhotoRow::new("Event", i.to_string(), None).note("Event detail"))
                .collect(),
            0,
            "Frame".into(),
            Some("View paused".into()),
        )
        .unwrap();
        for w in [320., 480., 520., 521., 640., 800., 889., 890., 1280.] {
            for h in [
                96., 125., 144., 160., 172., 173., 180., 181., 270., 360., 450., 720.,
            ] {
                let vp = Viewport { w, h };
                for selected in [0, 1, 5, 51, 99] {
                    panel.selected = selected;
                    let d = layout(&panel, vp);
                    let click = |x, y| super::super::hit_test(&panel, vp, [x, y]);
                    assert_eq!(click(w * 0.5, h * 0.5), None);
                    if selected == 0 && h >= 160. {
                        assert_eq!(
                            click(w - 60., 108.),
                            Some(PanelHit::Row { index: 0, side: 1 })
                        );
                    }
                    let (_, row) = d
                        .rows
                        .iter()
                        .find(|(i, _)| *i == selected)
                        .expect("the selected control must remain visible");
                    assert!(row.y >= BAR && row.bottom() <= d.strip.y);
                    assert!(row.x > w * 0.5 && row.right() <= w);
                    for (x, side) in [(row.x + 4., -1), (row.right() - 4., 1)] {
                        assert_eq!(
                            click(x, row.y + 8.),
                            Some(PanelHit::Row {
                                index: selected,
                                side
                            })
                        );
                    }
                    for (step, nav) in d.arrows {
                        assert!(nav.bottom() <= d.rows[0].1.y);
                        assert_eq!(click(nav.x + 12., nav.y + 12.), Some(PanelHit::Nav(step)));
                    }
                    if d.left > 0. {
                        assert!(d.tabs.iter().any(|(index, _)| *index == panel.tab));
                    } else {
                        // The Tab keycap stays in the toolbar, clear of any selected row or toast.
                        assert_eq!(click(25., 19.), Some(PanelHit::Blank));
                    }
                }
            }
        }
    }

    #[test]
    fn engine_dock_hits_visible_rows_and_leaves_play_uncovered() {
        let panel = PhotoPanel {
            nav: true,
            tabs: vec!["Assets".into(), "History".into()],
            tab: 1,
            rows: (0..100)
                .map(|i| PhotoRow::new("Record", format!("{i}"), None))
                .collect(),
            selected: 99,
            ..Default::default()
        };
        for vp in [
            Viewport { w: 1280., h: 720. },
            Viewport { w: 800., h: 450. },
        ] {
            let d = layout(&panel, vp);
            let (idx, rect) = d.rows.last().unwrap();
            assert_eq!(*idx, 99);
            let hit = |x, y| super::super::hit_test(&panel, vp, [x, y]);
            assert_eq!(hit(vp.w * 0.44, vp.h * 0.5), None);
            assert_eq!(
                hit(rect.x + 5., rect.y + 8.),
                Some(PanelHit::Row {
                    index: 99,
                    side: -1
                })
            );
            assert_eq!(
                hit(rect.x + rect.w - 4., rect.y + 8.),
                Some(PanelHit::Row { index: 99, side: 1 })
            );
            if vp.w > 900. {
                assert_eq!(hit(10., BAR + 10.), Some(PanelHit::Tab(0)));
            }
        }
    }
}
