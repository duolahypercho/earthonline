//! The bounds against a processor copy of each cull, written from the WGSL.

use super::*;
use bytemuck::Zeroable;

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn f(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

/// A table with every role and kind, groups of neighbouring slots, empty slots
/// and boxes on whole metres (so that views can touch them exactly).
fn table(rng: &mut Rng, n: usize) -> Vec<GpuObject> {
    let mut group = 0;
    let mut left = 0;
    let mut at = [0.0f32; 3];
    (0..n)
        .map(|_| {
            if left == 0 {
                left = 1 + rng.below(12);
                group += 1;
                at = [rng.below(400) as f32 - 200.0, rng.below(20) as f32, rng.below(400) as f32 - 200.0];
            }
            left -= 1;
            let min: [f32; 3] = std::array::from_fn(|k| at[k] + rng.below(8) as f32);
            let max: [f32; 3] = std::array::from_fn(|k| min[k] + 1.0 + rng.below(12) as f32);
            let kinds = [0, 0, 0, 1, 2, 4, 5, 6, 9, 10, 11, 12, 13];
            let mut o = GpuObject { min, max, ..GpuObject::zeroed() };
            o.kind = kinds[rng.below(kinds.len() as u32) as usize] | if rng.below(20) == 0 { BLEND_BIT } else { 0 };
            o.index_count = if rng.below(15) == 0 { 0 } else { 36 };
            o.lod_role = if rng.below(2) == 0 { 0 } else { rng.below(16) };
            o.lod_group = group;
            o.far_first_index = rng.below(4);
            o.far_index_count = if rng.below(3) == 0 { 0 } else { 12 };
            o
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Group {
    ready: u32,
    detailed: u32,
    level: u32,
}

/// look_shadow_cull.wgsl `shadow_cull` for one cascade: the objects it emits.
fn shadow_cull(objects: &[GpuObject], groups: &[Group], eye: [f32; 3], c: usize, planes: &[[f32; 4]]) -> Vec<usize> {
    let mut out = vec![];
    for (i, o) in objects.iter().enumerate() {
        let kind = o.kind & 255;
        let dist = {
            let p: [f32; 3] = std::array::from_fn(|k| eye[k].clamp(o.min[k], o.max[k]));
            (0..3).map(|k| (eye[k] - p[k]).powi(2)).sum::<f32>().sqrt()
        };
        let count = if o.lod_role == 12 && dist > 120.0 { o.far_index_count } else { o.index_count };
        let base_caster = (o.kind & BLEND_BIT) == 0 && kind != 1 && kind != 2 && kind != 3 && kind != 6 && kind != 7 && kind != 11 && count > 0;
        let mut caster = base_caster;
        let mut mid = caster;
        let mut far = caster;
        let g = groups[o.lod_group as usize];
        if kind == 1 && matches!(o.lod_role, 0 | 3) {
            let grid = if o.lod_role == 3 && dist > crate::TERRAIN_LOD_DISTANCE_M {
                o.far_index_count
            } else {
                o.index_count
            };
            caster = grid > 0 && o.kind & BLEND_BIT == 0;
            mid = caster;
            far = caster;
        } else if o.lod_role == 1 || o.lod_role == 2 {
            let near = g.ready == 1 && g.detailed == 1;
            caster = caster && if o.lod_role == 1 { near } else { !near };
            mid = caster;
            far = base_caster && o.lod_role == 2;
        } else if o.lod_role >= 4 && o.lod_role <= 6 {
            let role_level = o.lod_role - 4;
            caster = caster && g.level == role_level;
            mid = base_caster && (if (g.ready & 2) != 0 { 1 } else { 2 }) == role_level;
            far = base_caster && role_level == 2;
        } else if o.lod_role == 3 {
            (caster, mid, far) = (false, false, false);
        } else if o.lod_role >= 7 && o.lod_role <= 9 {
            caster = base_caster && g.level == o.lod_role - 7;
            mid = caster;
            far = caster;
        } else if o.lod_role == 13 || o.lod_role == 14 {
            (caster, mid, far) = (false, false, false);
        } else if o.lod_role == 10 || o.lod_role == 11 {
            caster = base_caster && kind == 9 && o.lod_role == 10 && g.detailed == 1;
            mid = caster;
            far = caster;
            caster = caster && o.far_first_index != 2;
        } else if o.lod_role == 15 {
            let in_dist = o.far_first_index == 0 || dist <= o.far_first_index as f32;
            caster = base_caster && o.far_index_count != 0 && in_dist;
            (mid, far) = (false, false);
        } else if kind == 10 || kind == 13 {
            (caster, mid, far) = (false, false, false);
        }
        let mut inside = [caster, mid, far][c];
        for pl in planes {
            let v: [f32; 3] = std::array::from_fn(|k| if pl[k] >= 0.0 { o.max[k] } else { o.min[k] });
            if pl[0] * v[0] + pl[1] * v[1] + pl[2] * v[2] + pl[3] < 0.0 {
                inside = false;
            }
        }
        if inside {
            out.push(i);
        }
    }
    out
}

/// virtual_shadow_cull.wgsl `bin_pages` for one page.
fn bin_page(objects: &[GpuObject], casters: &[usize], vp: &Mat) -> u32 {
    casters
        .iter()
        .filter(|&&i| {
            let o = &objects[i];
            let center: [f32; 3] = std::array::from_fn(|k| (o.min[k] + o.max[k]) * 0.5);
            let extent: [f32; 3] = std::array::from_fn(|k| (o.max[k] - o.min[k]) * 0.5);
            (0..2).all(|a| {
                let p = vp[0][a] * center[0] + vp[1][a] * center[1] + vp[2][a] * center[2] + vp[3][a];
                let r = vp[0][a].abs() * extent[0] + vp[1][a].abs() * extent[1] + vp[2][a].abs() * extent[2];
                let eps = 8e-7 * ((vp[0][a] * center[0]).abs() + (vp[1][a] * center[1]).abs() + (vp[2][a] * center[2]).abs() + vp[3][a].abs() + r + 1.0);
                !(p.abs() > 1.0 + r + eps)
            })
        })
        .count() as u32
}

/// far_shadow_cull.wgsl `far_cull_objects`: how many it emits.
fn far_cull(objects: &[GpuObject], map: &[u32], flags: &[u32], eye: [f32; 3], lod: f32, planes: &[[f32; 4]]) -> u32 {
    let held = |g: u32| {
        let c = map[g as usize];
        c != u32::MAX && (flags[c as usize] & 3) != 0
    };
    objects
        .iter()
        .filter(|o| {
            let kind = o.kind & 255;
            let mut count = o.index_count;
            let mut casts = (o.kind & BLEND_BIT) == 0;
            let role = o.lod_role;
            if role == 3 {
                let p: [f32; 3] = std::array::from_fn(|k| eye[k].clamp(o.min[k], o.max[k]));
                if (0..3).map(|k| (p[k] - eye[k]).powi(2)).sum::<f32>().sqrt() > lod {
                    count = o.far_index_count;
                }
            } else if role == 2 || role == 6 {
                casts = casts && !held(o.lod_group);
            } else if role == 12 {
                count = o.far_index_count;
                casts = casts && kind == 4;
            } else if role == 9 {
                casts = casts && kind == 12;
            } else if role == 0 {
                casts = casts && (kind == 0 || kind == 1 || kind == 4 || kind == 5 || kind == 9);
            } else if role != 11 {
                casts = false;
            }
            casts && count > 0
                && planes.iter().all(|pl| {
                    let v: [f32; 3] = std::array::from_fn(|k| if pl[k] >= 0.0 { o.max[k] } else { o.min[k] });
                    !(pl[0] * v[0] + pl[1] * v[1] + pl[2] * v[2] + pl[3] < 0.0)
                })
        })
        .count() as u32
}

/// Column-major view-projection, as a WGSL `mat4x4f`.
type Mat = [[f32; 4]; 4];

/// A page's orthographic view: x and z over a square of half side `h`, turned.
fn page_view(rng: &mut Rng, h: f32) -> Mat {
    let c = [rng.below(300) as f32 - 150.0, rng.below(300) as f32 - 150.0];
    let (s, co) = if rng.below(2) == 0 { (0.0, 1.0) } else { (rng.f() * 6.3).sin_cos() };
    let (ax, ay) = ([co / h, 0.0, s / h], [-s / h, 0.0, co / h]);
    let t = [-(ax[0] * c[0] + ax[2] * c[1]), -(ay[0] * c[0] + ay[2] * c[1])];
    [[ax[0], ay[0], 0.0, 0.0], [ax[1], ay[1], 0.001, 0.0], [ax[2], ay[2], 0.0, 0.0], [t[0], t[1], 0.5, 1.0]]
}

/// An axis-aligned box as six planes; whole metres, so faces lie on object faces.
fn slab_box(c: [f32; 3], h: f32) -> [[f32; 4]; 6] {
    std::array::from_fn(|i| {
        let (k, s) = (i / 2, if i % 2 == 0 { 1.0 } else { -1.0 });
        let mut p = [0.0; 4];
        p[k] = s;
        p[3] = h - s * c[k];
        p
    })
}

/// A box, or the same turned about the vertical and tipped.
fn view(rng: &mut Rng) -> [[f32; 4]; 6] {
    let c = [rng.below(300) as f32 - 150.0, rng.below(20) as f32, rng.below(300) as f32 - 150.0];
    let h = 1.0 + rng.below(120) as f32;
    let mut planes = slab_box(c, h);
    if rng.below(2) == 0 {
        let (s, co) = (rng.f() * 6.3).sin_cos();
        for p in &mut planes {
            let (x, z) = (p[0], p[2]);
            (p[0], p[2]) = (x * co - z * s, x * s + z * co);
            p[3] = h - (p[0] * c[0] + p[1] * c[1] + p[2] * c[2]);
        }
    }
    planes
}

fn groups(rng: &mut Rng, n: usize) -> Vec<Group> {
    (0..n).map(|_| Group { ready: rng.below(4), detailed: rng.below(2), level: rng.below(3) }).collect()
}

fn settle(b: &mut ShadowBounds) {
    for _ in 0..=VOLATILE_FRAMES {
        b.begin_frame();
    }
}

#[test]
fn no_cull_emits_more_than_its_bound() {
    let mut rng = Rng(0x9e37_79b9);
    let (mut emitted, mut bounded, mut far_emitted, mut far_bounded) = (0u64, 0u64, 0u64, 0u64);
    for round in 0..12 {
        let n = [0, 1, 63, 64, 65, 700, 3000][round % 7];
        let mut objects = table(&mut rng, n);
        let ng = objects.iter().map(|o| o.lod_group as usize + 1).max().unwrap_or(1);
        let mut bounds = ShadowBounds::new(&objects);
        let map: Vec<u32> = (0..ng as u32).map(|g| if g % 5 == 0 { u32::MAX } else { g % 37 }).collect();
        let mut flags: Vec<u32> = (0..37).map(|_| rng.below(4)).collect();
        bounds.set_hlod_map(&map);
        bounds.set_hlod_flags(&flags);
        settle(&mut bounds);
        for step in 0..60 {
            // stream objects in, directly or through a staged copy
            if step % 10 == 5 && n > 0 {
                let at = rng.below(n as u32) as usize;
                let new = table(&mut rng, (n - at).min(70));
                let fixed: Vec<GpuObject> = new.iter().map(|o| GpuObject { lod_group: o.lod_group.min(ng as u32 - 1), ..*o }).collect();
                let offset = (at * std::mem::size_of::<GpuObject>()) as u64;
                let data: &[u8] = bytemuck::cast_slice(&fixed);
                if step % 20 == 5 {
                    bounds.write(offset, data);
                } else {
                    bounds.staged(offset, data);
                    settle(&mut bounds);
                }
                objects[at..at + fixed.len()].copy_from_slice(&fixed);
                if step % 20 != 5 {
                    let planes = slab_box([0.0; 3], 1.0);
                    assert!(bounds.cascade(0, &planes) >= fixed.len().min(64) as u32, "a staged block is counted whole");
                    bounds.landed(offset, data.len(), false);
                }
            }
            if step % 17 == 3 {
                flags = (0..37).map(|_| rng.below(4)).collect();
                bounds.set_hlod_flags(&flags);
            }
            bounds.begin_frame();
            let gs = groups(&mut rng, ng);
            let planes = view(&mut rng);
            let eye = [planes[0][3], 2.0, planes[4][3]];
            let c0 = shadow_cull(&objects, &gs, eye, 0, &planes);
            for c in 0..3 {
                let got = shadow_cull(&objects, &gs, eye, c, &planes).len() as u32;
                let cap = bounds.cascade(c, &planes);
                assert!(got <= cap && cap <= n as u32, "round {round} step {step} cascade {c}: {got} emitted, bound {cap} of {n}");
                (emitted, bounded) = (emitted + got as u64, bounded + cap as u64);
            }
            for h in [6.0, 12.0, 90.0] {
                let vp = page_view(&mut rng, h);
                let got = bin_page(&objects, &c0, &vp);
                let cap = bounds.cascade(0, &planes);
                assert!(got <= cap, "round {round} step {step} page {h}: {got} binned, bound {cap}");
            }
            let got = far_cull(&objects, &map, &flags, eye, 100.0, &planes);
            let cap = bounds.far(&planes);
            assert!(got <= cap && cap <= n as u32, "round {round} step {step} far: {got} emitted, bound {cap}");
            (far_emitted, far_bounded) = (far_emitted + got as u64, far_bounded + cap as u64);
        }
    }
    eprintln!("cascades: {emitted} emitted, {bounded} bounded; far: {far_emitted} emitted, {far_bounded} bounded");
    assert!(emitted > 1000 && far_emitted > 1000, "the views saw too little to test");
}

#[test]
fn the_switch_is_off_until_named() {
    for (line, want) in [
        (vec![], false),
        (vec!["--vsm"], false),
        (vec!["--shadow-draw-bounds"], true),
        (vec!["--shadow-draw-bounds", "--no-shadow-draw-bounds"], false),
        (vec!["--no-shadow-draw-bounds", "--shadow-draw-bounds"], true),
    ] {
        assert_eq!(requested(line.iter()), want, "{line:?}");
    }
    assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--shadow-draw"));
}

/// A direct write over a queued piece reaches the card before the piece does.
#[test]
fn a_piece_that_lands_after_a_direct_write_is_what_the_card_holds() {
    let o = GpuObject { min: [0.0; 3], max: [1.0; 3], index_count: 36, ..GpuObject::zeroed() };
    let gone = vec![GpuObject::zeroed(); 100];
    let mut bounds = ShadowBounds::new(&gone);
    let staged = vec![o; 100];
    let data: &[u8] = bytemuck::cast_slice(&staged);
    bounds.staged(0, data);
    bounds.write(0, bytemuck::cast_slice(&gone));
    bounds.landed(0, data.len(), false);
    settle(&mut bounds);
    assert_eq!(bounds.cascade(0, &slab_box([0.0; 3], 10.0)), 100);
    // a voided piece never reaches the card: the direct write stands
    bounds.staged(0, data);
    bounds.write(0, bytemuck::cast_slice(&gone));
    bounds.landed(0, data.len(), true);
    settle(&mut bounds);
    assert_eq!(bounds.cascade(0, &slab_box([0.0; 3], 10.0)), 0);
}

#[test]
fn an_object_on_the_edge_is_counted_and_more_than_a_page_holds() {
    let o = GpuObject { min: [10.0, 0.0, 0.0], max: [11.0, 1.0, 1.0], index_count: 36, ..GpuObject::zeroed() };
    let mut bounds = ShadowBounds::new(&vec![o; 1500]);
    settle(&mut bounds);
    // the box's far face lies on the object's near face
    let edge = slab_box([9.0, 0.0, 0.0], 1.0);
    let groups = [Group { ready: 0, detailed: 0, level: 0 }];
    assert_eq!(shadow_cull(&[o], &groups, [0.0; 3], 0, &edge).len(), 1);
    assert_eq!(bounds.cascade(0, &edge), 1500);
    // and more than a page's 512 slots, on the page's edge: x in [-10, 10]
    let vp: Mat = [[0.1, 0.0, 0.0, 0.0], [0.0, 0.0, 0.001, 0.0], [0.0, 0.1, 0.0, 0.0], [0.0, 0.0, 0.5, 1.0]];
    assert_eq!(bin_page(&[o], &[0], &vp), 1);
    assert_eq!(bounds.cascade(0, &slab_box([0.0; 3], 5.0)), 0);
    assert_eq!(ShadowBounds::new(&[]).cascade(0, &edge), 0);
}

#[test]
fn an_lod_group_counts_its_fullest_level_and_non_finite_bounds_are_kept() {
    let object = |role, n: u32| vec![GpuObject { min: [0.0; 3], max: [1.0; 3], index_count: 36, lod_role: role, lod_group: 0, ..GpuObject::zeroed() }; n as usize];
    let mut objects = object(4, 9);
    objects.extend(object(5, 3));
    objects.extend(object(6, 1));
    let mut bounds = ShadowBounds::new(&objects);
    settle(&mut bounds);
    let all = slab_box([0.0; 3], 100.0);
    assert_eq!([0, 1, 2].map(|c| bounds.cascade(c, &all)), [9, 3, 1]);
    objects[0].min[0] = f32::NAN;
    bounds.write(0, bytemuck::bytes_of(&objects[0]));
    settle(&mut bounds);
    assert_eq!(bounds.cascade(2, &slab_box([500.0; 3], 1.0)), 13);
}

#[test]
fn a_prop_list_names_no_mesh_outside_the_models_written() {
    let none = u32::MAX;
    // model 0: three levels and a close mesh; 1: one level, no caster beyond cascade 0; 2: a plant with casts 0
    let models = [([0, 1, 2, 3], [3, 0, 0, 0]), ([4, none, none, none], [1, 0, 0, 0]), ([5, 6, none, none], [0, 1, 0, 0]), ([7, 7, 7, none], [3, 0, 0, 0])];
    let parts = vec![[true, false], [true, false], [true, true], [false, true], [true, false], [true, true], [true, true], [true, true]];
    let mut p = PropCasters::new(models, parts);
    assert_eq!(p.caps(), [[0, 0]; 3]);
    let instance = |model: u32| {
        let mut b = [0u8; 48];
        b[28..32].copy_from_slice(&model.to_le_bytes());
        b
    };
    let data: Vec<u8> = [0, 1, 2, u32::MAX].into_iter().flat_map(instance).collect();
    p.write(96, &data);
    assert_eq!(p.caps(), [[6, 4], [1, 1], [1, 1]]);
    // a write that stops before the model word adds nothing; one that splits it adds all
    p.write(0, &instance(3)[..28]);
    assert_eq!(p.caps()[1], [1, 1]);
    p.write(0, &instance(3)[..30]);
    assert_eq!(p.caps()[1], [2, 2]);
}

/// (`--tree-shadow-detail`) a street tree casts into cascade 1 from level 1 or 2.
#[test]
fn a_street_trees_middle_level_is_covered_in_the_second_cascade() {
    let mut p = PropCasters::new([([0, 1, 2, u32::MAX], [3, 0, 1, 0]), ([3, 4, 5, u32::MAX], [3, 0, 0, 0])], vec![[true, true]; 6]);
    p.write(28, &0u32.to_le_bytes());
    assert_eq!(p.caps(), [[3, 3], [2, 2], [1, 1]]);
    p.write(76, &1u32.to_le_bytes());
    assert_eq!(p.caps(), [[6, 6], [3, 3], [2, 2]]);
}

/// A new way of choosing a caster's level needs the bound to cover it.
#[test]
fn the_prop_cull_chooses_a_casters_level_as_the_bound_knows() {
    let choice = "select(max(lod, min(c + 1u, 2u)), 2u, yard || c >= 1u || d > 10.0);";
    let known = [format!("let shadow_lod = {choice}"), format!("var shadow_lod = {choice}"), "shadow_lod = min(shadow_lod, 1u);".to_string()];
    let cull = crate::wgsl!("props_cull.wgsl");
    let found: Vec<&str> = cull.lines().map(str::trim).filter(|l| l.contains("shadow_lod = ")).collect();
    assert!(!found.is_empty());
    for line in found {
        assert!(known.iter().any(|k| k == line), "props_cull.wgsl changed: {line}");
    }
}

#[test]
fn the_culls_the_bounds_copy_are_the_shaders_in_force() {
    let sun = crate::wgsl!("look_shadow_cull.wgsl");
    let page = crate::wgsl!("virtual_shadow_cull.wgsl");
    let far = crate::wgsl!("far_shadow_cull.wgsl");
    for line in ["kind != 11u && count > 0u", "caster = caster && g.level == role_level;", "far_caster = base_caster && role_level == 2u;", "caster = caster && o.far_first_index != 2u;", "} else if (kind == 10u || kind == 13u) {"] {
        assert!(sun.contains(line), "look_shadow_cull.wgsl changed: {line}");
    }
    assert!(page.contains("if (any(abs(p) > vec2f(1.) + r + epsilon)) { continue; }"), "virtual_shadow_cull.wgsl changed");
    for line in ["casts = casts && !far_held(o.lod_group);", "casts = casts && (kind == 0u || kind == 1u || kind == 4u || kind == 5u || kind == 9u);", "} else if (role != LOD_LANDMARK_FAR) {"] {
        assert!(far.contains(line), "far_shadow_cull.wgsl changed: {line}");
    }
}

/// The processor's cost at the city's size. Printed, not asserted.
#[test]
fn the_cost_of_a_bound_over_the_city() {
    let mut rng = Rng(7);
    let mut objects = table(&mut rng, 213_000);
    // as the tile-sorted table is: neighbours in slot order
    for (i, o) in objects.iter_mut().enumerate() {
        let at = [((i / 640) % 20) as f32 * 200.0 - 2000.0, 0.0, (i / 12800) as f32 * 200.0 - 2000.0];
        let size: [f32; 3] = std::array::from_fn(|k| o.max[k] - o.min[k]);
        o.min = std::array::from_fn(|k| at[k] + if k == 1 { 0.0 } else { rng.f() * 190.0 });
        o.max = std::array::from_fn(|k| o.min[k] + size[k]);
    }
    let mut bounds = ShadowBounds::new(&objects);
    settle(&mut bounds);
    bounds.cascade(0, &slab_box([0.0; 3], 1.0));
    let start = std::time::Instant::now();
    let mut total = 0;
    for h in [30.0, 150.0, 600.0] {
        total += bounds.cascade(0, &slab_box([13.0, 0.0, 7.0], h));
    }
    eprintln!("three cascade bounds over 213000 objects: {:.3} ms ({total} casters)", start.elapsed().as_secs_f64() * 1e3);
}
