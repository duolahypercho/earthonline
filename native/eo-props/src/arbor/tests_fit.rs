//! (`--arbor-fit`) The grown trees planned at the sizes of the trees they stand for and fitted to
//! their drawn height at true leaf size (`fit.rs`, `grow2::plan_fit`), for every taxon alike.
//!
//!   cargo test --release -p eo-props --lib arbor::tests_fit

use super::budget::SizeClass;
use super::cook::{self, CookFlags};
use super::fit::{self, ARBOR_SPREAD, FIT_RANGE};
use super::grow2::{fit_position, plan, plan_fit, size_class};
use super::*;

/// A pool of grown heights by slot: per taxon, 5 young, 6 established and 5 mature variants about
/// `grow2`'s plan (a species' height x 0.62 / 1.0 / 1.3), spread a little within each class.
fn pools() -> Vec<[f32; 2]> {
    let mut g = vec![];
    for (t, _) in TAXA.iter().enumerate() {
        let h = 8.0 + t as f32;
        for v in 0..VARIANTS {
            let class = if v < 5 { 0.62 } else if v < 11 { 1.0 } else { 1.3 };
            g.push([0.45 * h, h * class * (0.94 + 0.012 * (v % 6) as f32)]);
        }
    }
    g
}

/// eo-app's `ArborFacts::place` before the fit (as it stood at 52ad782d), the slot not offset.
fn place_before(arbor: &[[f32; 2]], street: &[[f32; 2]], variant: u16, scale: [f32; 3], pos: [f64; 3]) -> Option<(usize, [f32; 3], f32)> {
    let (st, slot) = untag_variant(variant);
    let slot = slot?;
    let a = arbor.get(slot)?;
    let s = street.get(st as usize % street.len().max(1))?;
    if !(a[0] > 0.0 && a[1] > 0.0 && s[0] > 0.0 && s[1] > 0.0) {
        return None;
    }
    let h = instance_hash(pos[0], pos[2]);
    let u = |k: u32| ((h >> (k * 16)) & 0xffff) as f32 / 65535.0 * 2.0 - 1.0;
    let sy = scale[1] * s[1] / a[1];
    let spread = |w: f32| (w * s[0] / a[0] / sy).clamp(1.0 / 1.15, 1.15) * sy;
    let sx = spread(scale[0]) * (1.0 + 0.06 * u(0));
    let sz = spread(scale[2]) * (1.0 + 0.06 * u(1));
    Some((slot, [sx, sy * (1.0 + 0.05 * u(2)), sz], u(3)))
}

/// A tree at `k`'s place, its street form, scale and tagged variant.
fn case(k: u64) -> ([f64; 3], u16, [f32; 3]) {
    let r = skeleton_rng(k);
    let pos = [r[0] * 4000.0 - 2000.0, 0.0, r[1] * 4000.0 - 2000.0];
    let taxon = TAXA[(r[2] * TAXA.len() as f64) as usize % TAXA.len()];
    let v = (r[3] * VARIANTS as f64) as usize % VARIANTS;
    let street = (r[4] * 12.0) as u16 % 12;
    let w = 0.6 + r[5] as f32 * 0.9;
    let scale = [w, 0.35 + r[6] as f32 * 1.4, w];
    (pos, tag_variant(street, taxon, v), scale)
}

fn skeleton_rng(k: u64) -> [f64; 7] {
    let mut s = k.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5851_f42d_4c95_7f2d;
    std::array::from_fn(|_| {
        s ^= s >> 33;
        s = s.wrapping_mul(0xff51_afd7_ed55_8ccd);
        s ^= s >> 29;
        (s >> 11) as f64 / (1u64 << 53) as f64
    })
}

/// Off restores the placement exactly: the same slot, scale and tint, bit for bit.
#[test]
fn without_the_fit_a_tree_is_placed_as_before() {
    let (grown, street) = (pools(), (0..12).map(|i| [3.0 + 0.4 * i as f32, 6.0 + 0.7 * i as f32]).collect::<Vec<_>>());
    assert_eq!(ARBOR_SPREAD, 1.15);
    for k in 0..20_000 {
        let (pos, v, scale) = case(k);
        let (a, b) = (fit::place(&grown, &street, v, scale, pos, false), place_before(&grown, &street, v, scale, pos));
        assert_eq!(a.map(|(s, sc, t)| (s, sc.map(f32::to_bits), t.to_bits())), b.map(|(s, sc, t)| (s, sc.map(f32::to_bits), t.to_bits())), "case {k}");
    }
    // untagged: nothing either way
    assert_eq!(fit::place(&grown, &street, 3, [1.0; 3], [0.0; 3], true), None);
}

/// With the fit every axis of every instance is inside `FIT_RANGE`, the tree keeps the variant the
/// walk tagged (so its far impostor and every level draw the same one), and it is stretched from
/// the height its variant stands for (`fit::planned_heights`): a tree placed inside `FIT_RANGE` of
/// it draws at exactly its own grown height times the tree's over the planned (its own +-5 % in
/// it), so a variant shorter than the trees it stands for (a pollard) draws as much shorter.
#[test]
fn with_the_fit_every_axis_is_inside_the_range_and_the_slot_is_kept() {
    let (grown, street) = (pools(), (0..12).map(|i| [3.0 + 0.4 * i as f32, 6.0 + 0.7 * i as f32]).collect::<Vec<_>>());
    let planned = fit::planned_heights();
    assert_eq!(planned.len(), TAXA.len() * VARIANTS);
    let (mut fitted, mut held) = (0, 0);
    for k in 0..20_000 {
        let (pos, v, scale) = case(k);
        let (st, slot) = untag_variant(v);
        let (slot1, sc, tint) = fit::place(&grown, &street, v, scale, pos, true).unwrap();
        assert!(sc.iter().all(|s| (FIT_RANGE[0]..=FIT_RANGE[1]).contains(s)), "case {k}: {sc:?}");
        assert_eq!(Some(slot1), slot, "case {k}: the walk's variant");
        let before = place_before(&grown, &street, v, scale, pos).unwrap();
        assert_eq!(tint.to_bits(), before.2.to_bits());
        // the height it is placed at: the street form's, its own +-5 % in it (as `place` reckons it)
        let u2 = ((instance_hash(pos[0], pos[2]) >> 32) & 0xffff) as f32 / 65535.0 * 2.0 - 1.0;
        let want = scale[1] * street[st as usize][1] * (1.0 + 0.05 * u2);
        let p = planned[slot1];
        if fit::fits(want, p) {
            assert!((p * sc[1] / want - 1.0).abs() < 1e-5, "case {k}: placed {want}, planned {p} x {}", sc[1]);
            fitted += 1;
        } else {
            assert!(sc[1] == FIT_RANGE[0] || sc[1] == FIT_RANGE[1], "case {k}: held to the range, {sc:?}");
            held += 1;
        }
    }
    eprintln!("20000 random trees: {fitted} stretched from their planned height, {held} held to the range");
    assert!(fitted > 0 && held > 0, "the sweep covers both");
}

/// `fitting_variants`: among the variants given, those inside the range with both random parts to
/// spare where there are `MIN_CHOICES`, else those inside it, with the nearest to make
/// `MIN_CHOICES`.
#[test]
fn the_fitting_variants_are_those_grown_about_the_drawn_height() {
    let all = fit::ALL_VARIANTS;
    let grown: Vec<f32> = (0..VARIANTS).map(|v| 5.0 + 0.5 * v as f32).collect();
    let spare = (1.0 + fit::WALK_HEIGHT_JITTER) * (1.0 + fit::PLACE_HEIGHT_JITTER);
    // 9 m: 8.5-9.5 m inside the tight window (three or more)
    let m = fit::fitting_variants(&grown, 9.0, all);
    assert!(m.count_ones() >= fit::MIN_CHOICES);
    for (v, g) in grown.iter().enumerate() {
        assert_eq!(m & (1 << v) != 0, (FIT_RANGE[0] * spare..=FIT_RANGE[1] / spare).contains(&(9.0 / g)), "variant {v} ({g} m)");
    }
    // spaced 1 m apart: at 10 m two inside the tight window, so those inside the range
    let wide: Vec<f32> = (0..VARIANTS).map(|v| 5.0 + v as f32).collect();
    let m = fit::fitting_variants(&wide, 10.0, all);
    for (v, g) in wide.iter().enumerate() {
        assert_eq!(m & (1 << v) != 0, (FIT_RANGE[0]..=FIT_RANGE[1]).contains(&(10.0 / g)), "variant {v} ({g} m)");
    }
    assert_eq!(fit::fitting_variants(&wide, 1.0, all), 0b111, "under every variant: the three shortest");
    assert_eq!(fit::fitting_variants(&wide, 60.0, all), 0b111 << (VARIANTS - 3), "over every variant: the three tallest");
    // one inside the range, two nearest added
    assert_eq!(fit::fitting_variants(&wide, 24.0, all), 0b111 << (VARIANTS - 3), "only 20 m fits 24 m; 19 and 18 m the nearest");
    // only among the class given: a small tree drawn 18 m tall takes the three tallest small
    // variants (7-9 m), never a taller class's
    let small = fit::class_mask(SizeClass::Small);
    assert_eq!(small, 0b11111);
    assert_eq!(fit::fitting_variants(&wide, 18.0, small), 0b11100);
    for c in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
        let among = fit::class_mask(c);
        for d in [1.0, 6.0, 9.0, 13.0, 30.0] {
            let m = fit::fitting_variants(&wide, d, among);
            assert!(m & !among == 0 && m.count_ones() >= fit::MIN_CHOICES, "{c:?} {d} m: {m:b}");
        }
    }
}

/// The walk's assignment with the fit: every tree takes a variant of its sizing diameter's size
/// class grown to about its drawn height (`fitting_variants` among the class, at least
/// `MIN_CHOICES`), and two neighbours of a species within `ADJACENT_M` never share one.
#[test]
fn the_walk_assigns_variants_of_the_class_grown_to_the_drawn_height() {
    let grown: Vec<f32> = pools().iter().map(|g| g[1]).collect();
    // a row of planes and gums 6 m apart, 2-20 in at breast height, drawn 5-15 m tall
    let pts: Vec<TreePoint> = (0..400).map(|i| ([i as f64 * 6.0, 0.0], Some(if i % 3 == 0 { Taxon::WaterGum } else { Taxon::LondonPlane }), None)).collect();
    let dbh: Vec<Option<f64>> = (0..400).map(|i| Some(2.0 + (i * 53 % 180) as f64 * 0.1)).collect();
    let drawn: Vec<Option<f64>> = (0..400).map(|i| Some(5.0 + (i * 37 % 100) as f64 * 0.1)).collect();
    let out = assign_variants_fit(&pts, &dbh, &drawn, &grown, NEIGHBOUR_M);
    for (i, p) in pts.iter().enumerate() {
        let t = p.1.unwrap();
        let s = slot(t, out[i] as usize);
        let class = fit::class_mask(grow2::size_class_of_dbh(dbh[i].unwrap()));
        assert!(class & (1 << out[i]) != 0, "tree {i}: {:?} in, variant {} of another class", dbh[i], out[i]);
        let m = fit::fitting_variants(&grown[slot(t, 0)..slot(t, 0) + VARIANTS], drawn[i].unwrap() as f32, class);
        assert!(m & (1 << out[i]) != 0, "tree {i} drawn {:?}: variant {} grown {}", drawn[i], out[i], grown[s]);
    }
    for i in 0..pts.len() {
        for j in i + 1..pts.len() {
            let d = (pts[i].0[0] - pts[j].0[0]).hypot(pts[i].0[1] - pts[j].0[1]);
            // (the later tree chooses, among its own fitting variants)
            if pts[i].1 == pts[j].1 && d < ADJACENT_M && d >= SAME_SLOT_M {
                assert_ne!(out[i], out[j], "trees {i} and {j}, {d} m apart");
            }
        }
    }
    // no diameter and no estimate: as `assign_variants`; a diameter and no estimate: as
    // `assign_variants_sized`
    let none: Vec<Option<f64>> = vec![None; pts.len()];
    assert_eq!(assign_variants_fit(&pts, &none, &none, &grown, NEIGHBOUR_M), assign_variants(&pts, NEIGHBOUR_M));
    assert_eq!(assign_variants_fit(&pts, &dbh, &none, &grown, NEIGHBOUR_M), assign_variants_sized(&pts, &dbh, NEIGHBOUR_M));
}

/// The fitted plan, for every taxon and size class alike: each variant keeps its size class and
/// maintenance history (so the hero pollards and the histories' shares are as before), and where
/// its class's row holds enough trees its height, diameter and crown are the row's at the
/// variant's place; each history is spread over the class (a history with two or more members
/// stands for trees below and above the class's middle); and
/// a tree of the class at any of its places from 0.1 to 0.9 (the median height there) is offered
/// (`fitting_variants`) only variants that draw it within the walk's own 5 % of its height, held
/// to `FIT_RANGE`.
#[test]
fn the_fitted_plan_stands_for_its_class_in_every_taxon() {
    let table = fit::FitTable::get();
    assert!(table.version >= 1, "data/arbor-fit-plan.json written by examples/arbor_fit.rs --plan");
    let mut followed = 0;
    for t in TAXA {
        for c in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
            let members: Vec<usize> = (0..VARIANTS).filter(|&v| size_class(v) == c).collect();
            let mut pos: Vec<f64> = members.iter().map(|&v| fit_position(t, v)).collect();
            pos.sort_by(f64::total_cmp);
            let n = members.len() as f64;
            for (k, p) in pos.iter().enumerate() {
                assert!((p - (k as f64 + 0.5) / n).abs() < 1e-9, "{t:?} {c:?}: places {pos:?}");
            }
            for &v in &members {
                let (a, b) = (plan(t, v), plan_fit(t, v));
                assert_eq!((a.size, a.regime), (b.size, b.regime), "{t:?} v{v}");
            }
            let histories: Vec<_> = members.iter().map(|&v| plan(t, v).regime).collect();
            for r in &histories {
                let of: Vec<f64> = members.iter().zip(&histories).filter(|(_, q)| *q == r).map(|(&v, _)| fit_position(t, v)).collect();
                if of.len() >= 2 {
                    assert!(of.iter().any(|&p| p < 0.5) && of.iter().any(|&p| p > 0.5), "{t:?} {c:?} {}: at {of:?}", r.name());
                }
            }
            let Some(row) = table.class(t, c) else {
                for &v in &members {
                    let (a, b) = (plan(t, v), plan_fit(t, v));
                    assert!(!b.fitted && a.height_m == b.height_m, "{t:?} v{v}: no row, the typical sizes");
                }
                continue;
            };
            followed += 1;
            for &v in &members {
                let b = plan_fit(t, v);
                let [h, d, cr] = row.at(fit_position(t, v));
                assert!(b.fitted && b.height_m == h && b.dbh_in == d && b.crown_m == cr, "{t:?} v{v}: {b:?}");
            }
            let heights: Vec<f32> = (0..VARIANTS).map(|v| plan_fit(t, v).height_m as f32).collect();
            for k in 2..=18 {
                let d = row.height_m[k] as f32;
                let offered = fit::fitting_variants(&heights, d, fit::class_mask(c));
                for v in (0..VARIANTS).filter(|&v| offered & (1 << v) != 0) {
                    let drawn = heights[v] * (d / heights[v]).clamp(FIT_RANGE[0], FIT_RANGE[1]);
                    assert!((drawn / d - 1.0).abs() <= fit::WALK_HEIGHT_JITTER, "{t:?} {c:?}: a tree {d} m tall (place {}) offered v{v} ({} m), drawn {drawn} m", k as f64 / 20.0, heights[v]);
                }
            }
        }
    }
    eprintln!("{followed} of {} taxon size classes follow the inventory", TAXA.len() * 3);
    assert!(followed > 0);
}

/// The fit's cook flag: only with `--arbor2`; on, the cook key covers the species table and the
/// fitted plan's table it reads (so a new leaf length or inventory re-cooks: `cook::cache_key`) and
/// differs from the key without it; off, the key as before.
#[test]
fn the_fit_reaches_the_cook_only_with_the_grown_trees() {
    let fit_only = CookFlags { arbor2: false, arbor_fit: true, ..CookFlags::OFF };
    assert_eq!(fit_only.effective(), CookFlags::OFF);
    let on = CookFlags { arbor_fit: true, ..CookFlags::LIVE }.effective();
    let off = CookFlags { arbor_fit: false, ..CookFlags::LIVE }.effective();
    assert!(on.arbor_fit && !off.arbor_fit);
    assert_ne!(cook::cache_key(on), cook::cache_key(off));
    assert!(on.key_text().ends_with(" arbor_fit=true") && !off.key_text().contains("arbor_fit"));
}

/// Every species' longest true leaf is in the species table, and no near card of a fitted grown
/// tree (one variant of each size class of every species) is drawn larger than it: its longest
/// leaf at most the table's, so stretched at most `FIT_RANGE[1]` by its placement every drawn near
/// leaf is at most 1.22 x the species' leaf length. Without the fit the crown search scales some
/// cards past it (up to 1.5 x their baked size). Each is grown to its fitted plan's height (the
/// near form's top, which the walk fits by, within 10 % of it).
#[test]
fn every_near_leaf_is_at_most_its_true_length() {
    let on = CookFlags { arbor_fit: true, ..CookFlags::LIVE }.effective();
    assert!(on.arbor2 && on.arbor_fit);
    let table = species::SpeciesTable::get().unwrap();
    let cards = Cards::for_flags(&on).unwrap();
    let jobs: Vec<(Taxon, usize)> = TAXA.iter().flat_map(|&t| [0, 7, 15].map(|v| (t, v))).collect();
    let rows: Vec<(Taxon, usize, f64, f64, f64, f64)> = std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .chunks(3)
            .map(|c| {
                s.spawn(move || {
                    c.iter()
                        .map(|&(t, v)| {
                            let optics = Cards::for_flags(&on).unwrap().of(t);
                            let f = &build_forms_with(t, v, &on).unwrap()[0];
                            assert_eq!(f.level, Level::Near);
                            let w0 = f.mesh.user.wood_vertex_count as usize;
                            let leaf = &f.mesh.positions[w0..];
                            assert_eq!(leaf.len() % 4, 0, "flat cards, four corners each");
                            assert_eq!(leaf.len() / 4, f.cards);
                            // a flat card's corners: left foot, right foot, right top, left top
                            let k = leaf
                                .chunks(4)
                                .map(|q| {
                                    let up = [q[3][0] - q[0][0], q[3][1] - q[0][1], q[3][2] - q[0][2]];
                                    (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt() as f64 / optics.card_m[1]
                                })
                                .fold(0.0f64, f64::max);
                            (t, v, k, f.leaf_scale, f.cover, f.height_m)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    for (t, v, k, scale, cover, height) in rows {
        let sp = super::hero::species(t);
        let optics = cards.of(t);
        let true_m = table.longest_leaf_m(sp.latin).unwrap_or_else(|| panic!("{}: no leaf length in the species table", sp.latin));
        let hold = fit::true_leaf_scale(sp, optics).unwrap();
        let longest = k * optics.leaf_length_m[1];
        eprintln!("{:<18} v{v:>2}: largest near card x{k:.3} (hold {hold:.3}, scale {scale:.3}, cover {cover:.2}): longest leaf {:.1} cm, table {:.1} cm, placed at most {:.1} cm", sp.key, longest * 100.0, true_m * 100.0, longest * FIT_RANGE[1] as f64 * 100.0);
        assert!(k <= hold * (1.0 + 1e-4), "{} v{v}: a near card x{k} over the true leaf's x{hold}", sp.key);
        assert!(longest * FIT_RANGE[1] as f64 <= 1.22 * true_m * (1.0 + 1e-4), "{} v{v}", sp.key);
        let planned = plan_fit(t, v).height_m;
        eprintln!("{:<18} v{v:>2}: grown {height:.2} m, planned {planned:.2} m", sp.key);
        assert!((height / planned - 1.0).abs() <= 0.1, "{} v{v}: grown {height} m, planned {planned} m", sp.key);
    }
}

/// One variant's numbers for `report_fit`.
#[derive(Clone, Copy, Debug, Default)]
struct FormNumbers {
    height: f64,
    crown: f64,
    near_tris: usize,
    near_cards: usize,
    /// The drawn cards' size (their own size times the crown search's leaf scale, held to the true
    /// leaf with the fit: the card's height over the card's baked height), mean and largest.
    near_drawn_mean: f64,
    near_drawn_max: f64,
    near_cover: f64,
    mid_tris: usize,
    mid_cover: f64,
    far_tris: usize,
}

fn form_numbers(t: Taxon, v: usize, f: &CookFlags) -> FormNumbers {
    let fs = build_forms_with(t, v, f).unwrap();
    let card_h = Cards::for_flags(f).unwrap().of(t).card_m[1];
    let near = &fs[0];
    let w0 = near.mesh.user.wood_vertex_count as usize;
    // a flat card's corners: left foot, right foot, right top, left top
    let sizes: Vec<f64> = near.mesh.positions[w0..]
        .chunks(4)
        .map(|q| {
            let up = [q[3][0] - q[0][0], q[3][1] - q[0][1], q[3][2] - q[0][2]];
            (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt() as f64 / card_h
        })
        .collect();
    FormNumbers {
        height: near.height_m,
        crown: near.crown_width_m,
        near_tris: near.triangles(),
        near_cards: near.cards,
        near_drawn_mean: sizes.iter().sum::<f64>() / sizes.len().max(1) as f64,
        near_drawn_max: sizes.iter().copied().fold(0.0, f64::max),
        near_cover: near.cover,
        mid_tris: fs[1].triangles(),
        mid_cover: fs[1].cover,
        far_tris: fs[2].triangles(),
    }
}

/// `cargo test --release -p eo-props --lib arbor::tests_fit::report_fit -- --ignored --nocapture`:
/// every grown form without and with the fit: its plan (history, diameter), height and crown, its
/// near level's triangles, cards, the drawn cards' size (mean and largest: their own size times the
/// level's scale, held to the true leaf with the fit) and cover, its mid level's triangles, scale
/// and cover, its far triangles; then per species and size class the means, and the near level's
/// cover against the mid level's (under 1: the crown thickens where the near level hands over).
#[test]
#[ignore]
fn report_fit() {
    let before = CookFlags { arbor2: true, ..CookFlags::OFF };
    let after = CookFlags { arbor2: true, arbor_fit: true, ..CookFlags::OFF };
    let jobs: Vec<(Taxon, usize)> = TAXA.iter().flat_map(|&t| (0..VARIANTS).map(move |v| (t, v))).collect();
    let rows: Vec<(Taxon, usize, [FormNumbers; 2])> = std::thread::scope(|s| {
        let hs: Vec<_> = jobs
            .chunks(jobs.len().div_ceil(6))
            .map(|c| s.spawn(move || c.iter().map(|&(t, v)| (t, v, [form_numbers(t, v, &before), form_numbers(t, v, &after)])).collect::<Vec<_>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    println!("species            v   history    dbh in        height m       crown m     | near tris     cards        drawn card mean / max          cover       | mid tris  mid cover    far tris  (before -> after)");
    for (t, v, [b, a]) in &rows {
        let (p0, p1) = (plan(*t, *v), plan_fit(*t, *v));
        println!(
            "{:<18} v{v:<2} {:<9} {:>5.1} -> {:>5.1}  {:>5.1} -> {:>5.1}  {:>4.1} -> {:>4.1} | {:>4} -> {:>4}  {:>4} -> {:>4}  {:.2}/{:.2} -> {:.2}/{:.2}  {:.2} -> {:.2} | {:>3} -> {:>3}  {:.2} -> {:.2}  {:>3} -> {:>3}",
            super::hero::species(*t).key,
            p0.regime.name(),
            p0.dbh_in,
            p1.dbh_in,
            b.height,
            a.height,
            b.crown,
            a.crown,
            b.near_tris,
            a.near_tris,
            b.near_cards,
            a.near_cards,
            b.near_drawn_mean,
            b.near_drawn_max,
            a.near_drawn_mean,
            a.near_drawn_max,
            b.near_cover,
            a.near_cover,
            b.mid_tris,
            a.mid_tris,
            b.mid_cover,
            a.mid_cover,
            b.far_tris,
            a.far_tris
        );
    }
    println!("\nper species and size class (variants 0-4, 5-10, 11-15), means before -> after");
    for t in TAXA {
        for (name, class) in [("small", 0..5), ("medium", 5..11), ("large", 11..16)] {
            let rs: Vec<_> = rows.iter().filter(|r| r.0 == t && class.contains(&r.1)).collect();
            let m = |k: usize, f: &dyn Fn(&FormNumbers) -> f64| rs.iter().map(|r| f(&r.2[k])).sum::<f64>() / rs.len() as f64;
            println!(
                "{:<18} {:<6} height {:>4.1} -> {:>4.1} m  cards {:>5.0} -> {:>5.0}  near tris {:>5.0} -> {:>5.0}  drawn card {:.2} -> {:.2} (max {:.2} -> {:.2})  near cover {:.2} -> {:.2} ({:+.0} %)  mid cover {:.2} -> {:.2}  near/mid {:.2} -> {:.2}  mid tris {:.0} -> {:.0}  far {:.0} -> {:.0}",
                super::hero::species(t).key,
                name,
                m(0, &|x| x.height),
                m(1, &|x| x.height),
                m(0, &|x| x.near_cards as f64),
                m(1, &|x| x.near_cards as f64),
                m(0, &|x| x.near_tris as f64),
                m(1, &|x| x.near_tris as f64),
                m(0, &|x| x.near_drawn_mean),
                m(1, &|x| x.near_drawn_mean),
                rs.iter().map(|r| r.2[0].near_drawn_max).fold(0.0, f64::max),
                rs.iter().map(|r| r.2[1].near_drawn_max).fold(0.0, f64::max),
                m(0, &|x| x.near_cover),
                m(1, &|x| x.near_cover),
                (m(1, &|x| x.near_cover) / m(0, &|x| x.near_cover) - 1.0) * 100.0,
                m(0, &|x| x.mid_cover),
                m(1, &|x| x.mid_cover),
                m(0, &|x| x.near_cover / x.mid_cover),
                m(1, &|x| x.near_cover / x.mid_cover),
                m(0, &|x| x.mid_tris as f64),
                m(1, &|x| x.mid_tris as f64),
                m(0, &|x| x.far_tris as f64),
                m(1, &|x| x.far_tris as f64)
            );
        }
    }
}

/// The trees' places in a class (`fit::class_places`) are spread evenly over 0..1, a tree no
/// lower than one it is at least as tall and as thick as, and trees of one size spread by their
/// hash, as the variants' `grow2::fit_position`s are.
#[test]
fn the_trees_places_spread_evenly_by_height_and_diameter() {
    let trees: Vec<(f64, f64, u64)> = (0..40u64).map(|i| (6.0 + (i / 10) as f64, 4.0 + (i % 7) as f64, i.wrapping_mul(0x9e37_79b9_7f4a_7c15))).collect();
    let p = fit::class_places(&trees);
    let mut sorted = p.clone();
    sorted.sort_by(f64::total_cmp);
    for (k, q) in sorted.iter().enumerate() {
        assert!((q - (k as f64 + 0.5) / 40.0).abs() < 1e-12, "{sorted:?}");
    }
    for i in 0..40 {
        for j in 0..40 {
            if trees[i].0 > trees[j].0 && trees[i].1 > trees[j].1 {
                assert!(p[i] > p[j], "{i} {:?} at {} under {j} {:?} at {}", trees[i], p[i], trees[j], p[j]);
            }
        }
    }
    let same: Vec<(f64, f64, u64)> = (0..10u64).map(|i| (6.8, 5.0, i.wrapping_mul(0x9e37_79b9_7f4a_7c15))).collect();
    let q = fit::class_places(&same);
    let mut by_hash: Vec<usize> = (0..10).collect();
    by_hash.sort_by_key(|&i| same[i].2);
    assert!(by_hash.windows(2).all(|w| q[w[0]] < q[w[1]]), "{q:?}");
}
