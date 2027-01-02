//! A kept page against a processor copy of what a redraw would emit: the group
//! pass with its hysteresis (cull.wgsl `lod`), the sun cull and the page bin.

use super::*;
use bytemuck::Zeroable;

#[test]
fn sun_page_status_uses_the_current_table_and_preserves_lifetime_counts() {
    use serde_json::json;

    for (layout, key) in [("clipmap", "clipmap_table"), ("two_level", "c0_table")] {
        let mut pages = json!({
            "active":true, "layout":layout, "static_reuse":5, "static_redraws":3,
            "totals":{"static_reuse":48, "static_redraws":32}
        });
        pages[key] = json!({"serial":31});
        let status = retention_status(&pages, true, true, true, true);
        assert_eq!(status["active"], true);
        assert_eq!(status["current_table"], true);
        assert!(status["fallback_reason"].is_null());
        assert_eq!(status["kept_last_frame"], 5);
        assert_eq!(status["redrawn_last_frame"], 3);

        // Ordinary same-view reuse still works when movement retention is off.
        let fixed = retention_status(&pages, true, false, true, false);
        assert_eq!(fixed["asked"], true);
        assert_eq!(fixed["requested"], false);
        assert_eq!(fixed["active"], false);
        assert_eq!(fixed["fallback_reason"], "disabled");
        assert_eq!(fixed["kept_last_frame"], 5);
        let waiting = retention_status(&pages, false, true, true, false);
        assert_eq!(waiting["active"], false);
        assert_eq!(waiting["fallback_reason"], "awaiting_view_update");
        let missing = retention_status(&pages, false, true, false, false);
        assert_eq!(missing["active"], false);
        assert_eq!(missing["fallback_reason"], "caster_bounds_unavailable");

        pages[key] = json!(null);
        let pending = retention_status(&pages, true, true, true, true);
        assert_eq!(pending["fallback_reason"], "awaiting_page_table");
        assert_eq!(pending["active"], false);
        assert_eq!(pending["kept_last_frame"], 0);
        assert_eq!(pending["redrawn_last_frame"], 0);
        assert_eq!(pending["kept_total"], 48);
        assert_eq!(pending["redrawn_total"], 32);
    }
}

#[test]
fn sun_page_status_drops_the_previous_draw_on_invalidation_or_skip() {
    use serde_json::json;

    let off = retention_status(&json!({"active":false, "fallback_reason":"disabled"}), true, true, true, false);
    assert_eq!(off["fallback_reason"], "virtual_shadow_maps_disabled");
    assert_eq!(off["active"], false);
    for reason in ["source_changed", "regional_view", "no_current_c0", "no_receiver_pass",
                   "awaiting_receiver_pass", "awaiting_feedback", "no_current_requests", "camera cut"] {
        let pages = json!({
            "active":false, "fallback_reason":reason, "layout":"clipmap",
            "clipmap_table":{"serial":30}, "static_reuse":6, "static_redraws":2,
            "totals":{"static_reuse":80, "static_redraws":56}
        });
        let status = retention_status(&pages, true, true, true, true);
        assert_eq!(status["active"], false);
        assert_eq!(status["current_table"], false);
        assert_eq!(status["fallback_reason"], reason);
        assert_eq!(status["kept_last_frame"], 0);
        assert_eq!(status["redrawn_last_frame"], 0);
        assert_eq!(status["kept_total"], 80);
        assert_eq!(status["redrawn_total"], 56);
    }
}

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn f(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32
    }
}

const VIEW: View = View { eye: [0.0; 3], kit: [65.0, 70.2, 470.0, 507.6], street: [220.0, 238.0, 1200.0, 1296.0], hlod: [320.0, 380.0], landmark: [200.0, 20.0] };

/// cull.wgsl `lod` for the group kinds the casters use.
fn lod(groups: &mut [GpuLodGroup], v: &View) {
    for g in groups {
        let d = (distance(v.eye, g.center) - g.radius).max(0.0);
        match g.kind {
            1 => {
                let near = if g.detailed == 0 { v.kit[1] } else { v.kit[0] };
                let mid = if g.detailed <= 1 { v.kit[3] } else { v.kit[2] };
                g.detailed = if d <= near { 0 } else if d <= mid { 1 } else { 2 };
                g.level = g.detailed;
            }
            2 => {
                let near = if g.detailed == 0 { v.street[1] } else { v.street[0] };
                let mid = if g.detailed <= 1 { v.street[3] } else { v.street[2] };
                g.detailed = if d <= near { 0 } else if d <= mid { 1 } else { 2 };
                g.level = g.detailed;
            }
            _ => g.detailed = u32::from(d <= if g.detailed == 1 { v.hlod[1] } else { v.hlod[0] }),
        }
    }
}

/// look_shadow_cull.wgsl cascade 0, then virtual_shadow_cull.wgsl for one page.
fn emitted(objects: &[GpuObject], groups: &[GpuLodGroup], v: &View, planes: &[[f32; 4]], view: &[u32; 17]) -> Vec<(u32, u32)> {
    let m: Mat = std::array::from_fn(|c| std::array::from_fn(|r| f32::from_bits(view[4 * c + r])));
    let mut out = vec![];
    for (i, o) in objects.iter().enumerate() {
        if o.index_count == 0 || o.kind != 0 {
            continue;
        }
        let g = groups[o.lod_group as usize];
        let mut count = o.index_count;
        let casts = match o.lod_role {
            1 | 2 => (o.lod_role == 1) == (g.ready == 1 && g.detailed == 1),
            4..=6 => g.level == o.lod_role - 4,
            7..=9 => g.level == o.lod_role - 7,
            12 => {
                let at: [f32; 3] = std::array::from_fn(|k| v.eye[k].clamp(o.min[k], o.max[k]));
                if distance(v.eye, at) > 120.0 {
                    count = o.far_index_count;
                }
                count > 0
            }
            _ => true,
        };
        let inside = planes.iter().all(|p| {
            let q: [f32; 3] = std::array::from_fn(|k| if p[k] >= 0.0 { o.max[k] } else { o.min[k] });
            !(p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] < 0.0)
        });
        let on_page = (0..2).all(|a| {
            let c: [f32; 3] = std::array::from_fn(|k| (o.min[k] + o.max[k]) * 0.5);
            let e: [f32; 3] = std::array::from_fn(|k| (o.max[k] - o.min[k]) * 0.5);
            let p = m[0][a] * c[0] + m[1][a] * c[1] + m[2][a] * c[2] + m[3][a];
            let r = m[0][a].abs() * e[0] + m[1][a].abs() * e[1] + m[2][a].abs() * e[2];
            p.abs() <= 1.0 + r + 8e-7 * (p.abs() + r + 1.0)
        });
        if casts && inside && on_page {
            out.push((i as u32, count));
        }
    }
    out
}

fn scene(rng: &mut Rng) -> (Vec<GpuObject>, Vec<GpuLodGroup>) {
    let (mut objects, mut groups) = (vec![], vec![]);
    for gi in 0..400u32 {
        // dense enough that the pages hold tens of casters
        let at = [rng.f() * 200.0 - 100.0, 0.0, rng.f() * 200.0 - 100.0];
        let kind = [0, 1, 2][rng.below(3) as usize];
        groups.push(GpuLodGroup { center: at, radius: 4.0 + rng.f() * 12.0, ready: rng.below(2), detailed: 0, kind, level: 0 });
        let roles: &[u32] = match kind { 1 => &[4, 5, 6, 0, 12], 2 => &[7, 8, 9], _ => &[1, 2, 0, 12] };
        for _ in 0..1 + rng.below(6) {
            let min: [f32; 3] = std::array::from_fn(|k| at[k] + rng.f() * 16.0 - 8.0);
            objects.push(GpuObject {
                min,
                max: std::array::from_fn(|k| min[k] + 0.5 + rng.f() * 9.0),
                index_count: 36,
                lod_role: roles[rng.below(roles.len() as u32) as usize],
                lod_group: gi,
                far_index_count: 12,
                ..GpuObject::zeroed()
            });
        }
    }
    (objects, groups)
}

/// A page over a square of half side `h` at `c`, its depth along -y from `top`.
fn page(c: [f32; 2], h: f32, top: f32) -> [u32; 17] {
    let m: Mat = [[1.0 / h, 0.0, 0.0, 0.0], [0.0, 0.0, -0.002, 0.0], [0.0, 1.0 / h, 0.0, 0.0], [-c[0] / h, -c[1] / h, top * 0.002, 1.0]];
    let mut out = [0; 17];
    for col in 0..4 {
        for row in 0..4 {
            out[4 * col + row] = m[col][row].to_bits();
        }
    }
    out
}

/// Cascade 0's stand-in: a box round the eye.
fn volume(eye: [f32; 3], h: f32) -> [[f32; 4]; 6] {
    std::array::from_fn(|i| {
        let (k, s) = (i / 2, if i % 2 == 0 { 1.0 } else { -1.0 });
        let mut p = [0.0; 4];
        p[k] = s;
        p[3] = h - s * eye[k];
        p
    })
}

#[test]
fn a_kept_page_is_what_a_redraw_would_give() {
    let mut rng = Rng(0x1234_5678);
    let (mut kept, mut checked, mut changed) = (0, 0, 0);
    // walk, run, drive, jitter, turn on the spot (the volume breathes), still
    for (round, speed) in [0.023f32, 0.1, 0.22, 0.0005, 0.0, 0.0].into_iter().enumerate() {
        let (objects, mut groups) = scene(&mut rng);
        let mut bounds = ShadowBounds::new(&objects);
        bounds.set_groups(&groups);
        let pages: [[u32; 17]; 8] = std::array::from_fn(|i| page([(i % 4) as f32 * 24.0 - 36.0, (i / 4) as f32 * 40.0 - 20.0], 12.0, 50.0));
        let mut drawn: [Vec<(u32, u32)>; 8] = Default::default();
        let mut v = VIEW;
        for frame in 0..900 {
            v.eye = [frame as f32 * speed - 60.0, 2.0, (frame as f32 * 0.013).sin()];
            bounds.begin_frame();
            bounds.set_view(v);
            lod(&mut groups, &v);
            let wobble = if round == 4 { (frame as f32 * 0.05).sin() * 3.0 } else { 0.0 };
            // smaller than the pages reach, so that casters cross its faces
            let planes = volume(v.eye, 34.0 + wobble);
            for (slot, view) in pages.iter().enumerate() {
                let now = emitted(&objects, &groups, &v, &planes, view);
                if bounds.page_unchanged(slot, *view, false, &planes) {
                    assert_eq!(drawn[slot], now, "round {round} frame {frame} slot {slot}: a kept page differs");
                    kept += 1;
                } else {
                    bounds.page_drawn(slot, *view, false, &planes);
                    changed += usize::from(drawn[slot] != now);
                    drawn[slot] = now;
                }
                checked += 1;
            }
        }
    }
    eprintln!("kept {kept} of {checked}; {changed} redraws differed");
    assert!(kept * 2 > checked && changed > 50, "kept {kept}, changed {changed} of {checked}");
}

#[test]
fn a_returning_sun_page_cannot_borrow_another_slots_lod_history() {
    // Both kit rungs are resident. Place them along the light axis over
    // the same page, plus a continuously requested neighbour to the east.
    let objects = [
        GpuObject { min: [-1., 68., -1.], max: [1., 70., 1.], index_count: 36, lod_role: 4, ..GpuObject::zeroed() },
        GpuObject { min: [-1., 68., -1.], max: [1., 70., 1.], index_count: 12, lod_role: 5, ..GpuObject::zeroed() },
        GpuObject { min: [5., 0., -1.], max: [7., 2., 1.], index_count: 18, ..GpuObject::zeroed() },
    ];
    let pages = [page([0., 0.], 3., 100.), page([6., 0.], 3., 100.)];
    for (start, excursion) in [(0, -3.), (1, 4.)] {
        let mut groups = [GpuLodGroup { center: [0., 69., 0.], radius: 1., ready: 3, detailed: start, kind: 1, level: start }];
        let mut bounds = ShadowBounds::new(&objects);
        bounds.set_groups(&groups);
        let mut drawn: [Vec<(u32, u32)>; 2] = Default::default();
        // 68 m is inside the 65..70.2 m band. The missed view at 71 or
        // 64 m changes LOD in either direction, without a teleport.
        for (frame, y) in [0., excursion, 0., 0.].into_iter().enumerate() {
            let v = View { eye: [0., y, 0.], ..VIEW };
            let planes = volume(v.eye, 100.);
            bounds.begin_frame();
            bounds.set_view(v);
            lod(&mut groups, &v);
            for (slot, &view) in pages.iter().enumerate() {
                if frame == 1 && slot == 0 { continue; }
                let now = emitted(&objects, &groups, &v, &planes, &view);
                assert_eq!(now.len(), 1);
                let kept = bounds.page_unchanged(slot, view, false, &planes);
                if frame == 2 && slot == 0 {
                    assert_ne!(now, drawn[slot], "the reference must change rung");
                    assert!(!kept, "returning slot would display stale depth");
                } else if frame != 0 {
                    assert!(kept, "continuous slot {slot} at frame {frame}");
                }
                if !kept {
                    bounds.page_drawn(slot, view, false, &planes);
                    drawn[slot] = now.clone();
                }
                assert_eq!(drawn[slot], now);
            }
        }
    }
}

#[test]
fn writes_staged_copies_a_moved_sun_an_unwatched_view_and_borders_redraw() {
    let o = GpuObject { min: [1.0; 3], max: [2.0; 3], index_count: 36, lod_role: 4, ..GpuObject::zeroed() };
    let group = GpuLodGroup { center: [0.0, 0.0, 100.0], radius: 1.0, ready: 1, detailed: 1, kind: 1, level: 1 };
    let mut b = ShadowBounds::new(&vec![o; 200]);
    b.set_groups(&[group]);
    let planes = volume([0.0; 3], 50.0);
    let view = page([0.0; 2], 12.0, 50.0);
    let frame = |b: &mut ShadowBounds, v: View| {
        b.begin_frame();
        b.set_view(v);
    };
    let settle = |b: &mut ShadowBounds| {
        for _ in 0..=VOLATILE_FRAMES {
            b.begin_frame();
        }
        b.set_view(VIEW);
        b.page_drawn(0, view, false, &planes);
        frame(b, VIEW);
        assert!(b.page_unchanged(0, view, false, &planes));
    };
    settle(&mut b);
    // the sun or cascade 0's depth step moved: other view bits; another pipeline
    assert!(!b.page_unchanged(0, page([0.0; 2], 12.0, 50.001), false, &planes));
    assert!(!b.page_unchanged(0, view, true, &planes));
    for write in [0, 1, 2, 3] {
        settle(&mut b);
        frame(&mut b, VIEW);
        match write {
            0 => b.write(0, bytemuck::bytes_of(&o)),
            1 => b.staged(0, bytemuck::bytes_of(&o)),
            2 => b.write_groups(16, &1u32.to_le_bytes()),
            _ => b.set_hlod_flags(&[1]),
        }
        assert!(!b.page_unchanged(0, view, false, &planes), "write {write}");
        b.page_drawn(0, view, false, &planes);
        if write < 2 {
            assert!(!b.page_unchanged(0, view, false, &planes), "a fresh or pending block is never kept");
        }
        if write == 1 {
            b.landed(0, 64, false);
        }
    }
    // a view with no check: a group may have flipped and flipped back
    settle(&mut b);
    frame(&mut b, VIEW);
    frame(&mut b, VIEW);
    assert!(!b.page_unchanged(0, view, false, &planes));
    // across and on an LOD radius: 100 - 1 = 99 m, the kit's near band is 65..70.2
    let at = |d: f32| View { eye: [0.0, 0.0, 100.0 - 1.0 - d], ..VIEW };
    settle(&mut b);
    for (d, kept) in [(98.0, true), (80.0, true), (70.22, false), (60.0, false), (66.0, false)] {
        frame(&mut b, at(d));
        assert_eq!(b.page_unchanged(0, view, false, &planes), kept, "d {d}");
    }
    // a volume face on the caster: in doubt
    settle(&mut b);
    frame(&mut b, VIEW);
    assert!(!b.page_unchanged(0, view, false, &volume([0.0; 3], 1.00001)));
    assert!(!b.page_unchanged(0, view, false, &volume([0.0; 3], 0.5)));
}

#[test]
fn a_group_piece_that_lands_after_a_direct_write_wins_and_nothing_is_kept_meanwhile() {
    let group = |z: f32| GpuLodGroup { center: [0.0, 0.0, z], radius: 1.0, ready: 1, detailed: 1, kind: 1, level: 1 };
    let o = GpuObject { min: [1.0; 3], max: [2.0; 3], index_count: 36, lod_role: 4, ..GpuObject::zeroed() };
    let mut b = ShadowBounds::new(&[o]);
    b.set_groups(&[group(0.0)]);
    for _ in 0..=VOLATILE_FRAMES {
        b.begin_frame();
    }
    b.set_view(VIEW);
    let (planes, view) = (volume([0.0; 3], 50.0), page([0.0; 2], 12.0, 50.0));
    b.staged_groups(0, bytemuck::bytes_of(&group(200.0)));
    b.page_drawn(0, view, false, &planes);
    assert!(!b.page_unchanged(0, view, false, &planes), "the card's groups are not yet the copy's");
    b.write_groups(0, bytemuck::bytes_of(&group(100.0)));
    b.landed_groups(0, 32, false);
    assert_eq!(b.keep.groups[0].center[2], 200.0);
}

#[test]
fn the_lod_rules_the_keep_copies_are_the_shaders_in_force() {
    let cull = include_str!("../cull.wgsl");
    for line in [
        "let d = max(0.0, distance(params.cam.xyz, g.center) - g.radius);",
        "let near = select(nearest < lm_near - LM_HYSTERESIS_M, nearest < lm_near + LM_HYSTERESIS_M, g.detailed == 1u);",
        "let near = select(d < max_d - 16.0, d < max_d + 16.0, g.detailed == 1u);",
        "let d_mid = max(0.0, distance(params.cam.xyz, g.center) - 105.0);",
        "let r = select(params.hlod_enter, params.hlod_exit, g.detailed == 1u);",
    ] {
        assert!(cull.contains(line), "cull.wgsl changed: {line}");
    }
}
