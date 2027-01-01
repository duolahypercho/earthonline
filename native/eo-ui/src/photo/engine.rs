//! A project-independent editor around the native play viewport. Drawing and
//! hit testing share a layout so a hidden or scrolled row cannot take input.
use super::*;
use theme::Color;
pub(super) mod host;

const PAPER: Color = rgba(15, 21, 28, 0.97);
const MUTED: Color = rgba(160, 177, 193, 1.);
const TEXT: Color = rgba(237, 244, 251, 1.);
const ACTIVE: Color = rgba(103, 224, 192, 1.);
const LINE: Color = rgba(60, 73, 86, 1.);
const BAR: f32 = 38.;
const STEP: f32 = 49.;

struct Layout {
    left: f32,
    right: Rect,
    strip: Rect,
    tabs: Vec<(usize, Rect)>,
    rows: Vec<(usize, Rect)>,
    arrows: [(i8, Rect); 2],
}

fn visible(len: usize, pos: usize, count: usize) -> std::ops::Range<usize> {
    let first = pos.saturating_sub(count / 2).min(len.saturating_sub(count));
    first..len.min(first + count)
}

fn layout(panel: &PhotoPanel, vp: Viewport) -> Layout {
    let left = if vp.w >= 890. { 155. } else { 0. };
    let width = (vp.w * 0.27).clamp(295., 414.).min(vp.w);
    let right = Rect::new(vp.w - width, BAR, width, (vp.h - BAR * 2.).max(0.));
    let strip = Rect::new(0., vp.h - BAR, vp.w, BAR);
    let mut tabs = Vec::new();
    if left > 0. {
        let step = (right.h / panel.tabs.len().max(1) as f32).clamp(21., 34.);
        for (i, k) in visible(panel.tabs.len(), panel.tab, (right.h / step) as usize).enumerate() {
            tabs.push((k, Rect::new(0., BAR + i as f32 * step, left, step)));
        }
    }
    let mut rows = Vec::new();
    for (i, k) in visible(
        panel.rows.len(),
        panel.selected,
        ((right.h - 56.) / STEP) as usize,
    )
    .enumerate()
    {
        rows.push((
            k,
            Rect::new(
                right.x + 7.,
                BAR + 48. + i as f32 * STEP,
                width - 14.,
                STEP - 2.,
            ),
        ));
    }
    let arrows = [
        (-1, Rect::new(vp.w - 73., BAR + 6., 30., 30.)),
        (1, Rect::new(vp.w - 39., BAR + 6., 30., 30.)),
    ];
    Layout {
        left,
        right,
        strip,
        tabs,
        rows,
        arrows,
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
    p.rect(Rect::new(0., 0., vp.w, BAR), PAPER);
    p.rect(d.strip, PAPER);
    p.rect(d.right, PAPER);
    p.rect(Rect::new(d.right.x, BAR, 1., d.right.h), LINE);
    p.rect(Rect::new(0., BAR - 1., vp.w, 1.), LINE);
    p.rect(Rect::new(0., d.strip.y, vp.w, 1.), LINE);
    if d.left > 0. {
        p.rect(Rect::new(0., BAR, d.left, d.right.h), PAPER);
        p.rect(Rect::new(d.left - 1., BAR, 1., d.right.h), LINE);
    }
    line(p, 14., 10., 112., "ENGINE", 14., ACTIVE);
    line(p, 121., 10., vp.w - 220., &panel.summary, 14., TEXT);
    line(p, vp.w - 88., 10., 80., "F2  Close", 13., MUTED);
    for (idx, r) in d.tabs {
        let on = panel.tab == idx;
        if on {
            p.rect(r, rgba(33, 57, 63, 1.));
            p.rect(Rect::new(r.x, r.y, 3., r.h), ACTIVE);
        }
        line(
            p,
            r.x + 14.,
            r.y + r.h * 0.5 - 8.,
            r.w - 19.,
            &panel.tabs[idx],
            13.,
            if on { ACTIVE } else { MUTED },
        );
    }
    let x = d.right.x;
    line(
        p,
        x + 15.,
        BAR + 12.,
        d.right.w - 100.,
        panel.title.as_deref().unwrap_or("Inspector"),
        16.,
        TEXT,
    );
    for (dir, r) in d.arrows {
        p.rrect(r, 5., rgba(40, 51, 64, 1.));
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
            p.rrect(r, 5., rgba(35, 58, 68, 1.));
            p.rect(Rect::new(r.x, r.y + 4., 2., r.h - 8.), ACTIVE);
        } else {
            p.rect(Rect::new(r.x + 9., r.bottom(), r.w - 18., 1.), LINE);
        }
        let y = r.y + if row.note.is_some() { 5. } else { 14. };
        line(p, r.x + 9., y, r.w * 0.54 - 14., &row.label, 13., TEXT);
        line(
            p,
            r.x + r.w * 0.54,
            y,
            r.w * 0.46 - 10.,
            &row.value,
            13.,
            if active { ACTIVE } else { TEXT },
        );
        if !row.trend.is_empty() {
            let step = (r.w - 18.) / row.trend.len() as f32;
            let baseline = r.bottom() - 4.;
            for (i, v) in row.trend.iter().enumerate() {
                if let Some(v) = v.filter(|x| x.is_finite()) {
                    let height = (v.clamp(0., 1.) * 18.).max(1.);
                    let x = r.x + 9. + i as f32 * step;
                    p.rect(
                        Rect::new(x, baseline - height, (step - 0.5).max(1.), height),
                        if active { ACTIVE } else { MUTED },
                    );
                }
            }
        } else if let Some(note) = &row.note {
            line(p, r.x + 9., y + 19., r.w - 18., note, 11.5, MUTED);
        }
        if let Some(f) = row.frac {
            p.rect(
                Rect::new(r.x + 9., r.bottom() - 3., (r.w - 18.) * f.clamp(0., 1.), 2.),
                ACTIVE,
            );
        }
    }
    let detail = panel
        .rows
        .get(panel.selected)
        .and_then(|r| r.note.as_deref());
    let status = panel.toast.as_deref().or(detail).unwrap_or(
        "Tab   Panels      ↑ ↓   Select      ← →   Edit      Enter   Apply      Backspace   Undo",
    );
    line(
        p,
        14.,
        d.strip.y + 11.,
        vp.w - 120.,
        status,
        13.,
        if panel.toast.is_some() {
            rgba(255, 186, 126, 1.)
        } else {
            MUTED
        },
    );
    line(
        p,
        vp.w - 88.,
        d.strip.y + 11.,
        80.,
        &format!("{} / {}", panel.selected + 1, panel.rows.len()),
        13.,
        ACTIVE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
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
