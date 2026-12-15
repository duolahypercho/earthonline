//! (`--arbor2`) The grown trees' tests: the plans, the growth, the wood's joins and tips, the
//! budgets and the placement by size class. They pass the flags (`ARBOR2`) to the cook
//! themselves and never set the cook's global flags (the other test files' forms are the base's).

use super::budget::{self, SizeClass};
use super::form::Level;
use super::grow2::{Regime, plan, size_class, size_class_of_dbh};
use super::skeleton::{V3, len, sub};
use super::*;

const ARBOR2: CookFlags = CookFlags { arbor2: true, ..CookFlags::OFF };

fn skeleton(t: Taxon, v: usize) -> super::skeleton::Skeleton {
    let sp = species(t);
    let card_m = Cards::for_flags(&ARBOR2).unwrap().of(t).card_m;
    let clearance = crate::eztree::EzData::get().unwrap().street.min_leaf_clearance_m;
    grow2::grow(sp, v, card_m, clearance, false)
}

#[test]
fn every_size_class_carries_its_share_of_the_histories() {
    for t in TAXA {
        let plans: Vec<_> = (0..VARIANTS).map(|v| plan(t, v)).collect();
        for size in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
            let of: Vec<_> = plans.iter().filter(|p| p.size == size).collect();
            assert!(of.len() >= 5, "{t:?} {size:?}: {}", of.len());
            let mut seen: Vec<Regime> = of.iter().map(|p| p.regime).collect();
            seen.sort_by_key(|r| r.name());
            seen.dedup();
            assert!(seen.len() >= 2, "{t:?} {size:?}: one history only ({seen:?})");
            for p in &of {
                assert_eq!(size_class_of_dbh(p.dbh_in), size, "{t:?}: a {size:?} variant's {} in trunk", p.dbh_in);
            }
        }
        // the plane: some pollarded in every class (San Francisco's planes)
        if t == Taxon::LondonPlane {
            for size in [SizeClass::Small, SizeClass::Medium, SizeClass::Large] {
                assert!(plans.iter().any(|p| p.size == size && p.regime == Regime::Pollard), "{size:?}");
            }
        }
    }
}

#[test]
fn a_grown_tree_is_the_same_every_time_and_unlike_its_neighbours() {
    let a = build_forms_with(Taxon::LondonPlane, 7, &ARBOR2).unwrap();
    let b = build_forms_with(Taxon::LondonPlane, 7, &ARBOR2).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.mesh.positions, y.mesh.positions);
        assert_eq!(x.mesh.indices, y.mesh.indices);
    }
    let c = build_forms_with(Taxon::LondonPlane, 8, &ARBOR2).unwrap();
    assert_ne!(a[0].mesh.positions.len(), c[0].mesh.positions.len(), "two variants, one tree");
    // and not the base's tree
    let base = build_forms_with(Taxon::LondonPlane, 7, &CookFlags::OFF).unwrap();
    assert_ne!(a[0].mesh.positions, base[0].mesh.positions);
}

#[test]
fn the_trunk_is_its_plans_girth_and_flows_into_its_limbs() {
    for t in TAXA {
        for v in [0, 6, 13] {
            let sk = skeleton(t, v);
            let p = plan(t, v);
            let trunk = &sk.branches[0];
            assert!(trunk.root && trunk.parent.is_none());
            let k = (0..trunk.pts.len()).min_by(|&a, &b| (trunk.pts[a][1] - 1.37).abs().total_cmp(&(trunk.pts[b][1] - 1.37).abs())).unwrap();
            let want = p.dbh_in * 0.0254 * 0.5;
            let r = trunk.radii[k];
            assert!((r / want - 1.0).abs() < 0.12, "{t:?} v{v}: {r:.3} m at breast height, plan {want:.3}");
            // the trunk carries on past its fork (no trunk ending where its limbs start)
            assert!(trunk.pts.last().unwrap()[1] > sk.env.y0, "{t:?} v{v}: the trunk stops under the crown");
            // radii never grow toward a tip by more than the knuckles' club
            for w in trunk.radii.windows(2) {
                assert!(w[1] <= w[0] * 1.8 + 1e-9, "{t:?} v{v}");
            }
        }
    }
}

#[test]
fn every_branch_leaves_from_its_parents_axis_inside_it() {
    for t in TAXA {
        let sk = skeleton(t, 9);
        assert!(sk.branches.len() > 50, "{t:?}: {} branches", sk.branches.len());
        for (i, b) in sk.branches.iter().enumerate() {
            assert!(b.pts.len() >= 2 && b.pts.iter().flatten().all(|c| c.is_finite()));
            let Some(p) = b.parent else { continue };
            assert!(p < i, "parents come first");
            let (at, _, pr) = sk.branches[p].at(b.junction);
            assert!(len(sub(at, b.pts[0])) < 1e-6, "{t:?} branch {i}: starts {:.4} m off its parent", len(sub(at, b.pts[0])));
            assert!(b.radii[0] <= pr * 1.02 + 1e-9, "{t:?} branch {i}: a child wider than its parent there");
        }
        assert!(sk.cards.len() > 400, "{t:?}: {} cards", sk.cards.len());
    }
}

#[test]
fn the_grown_forms_keep_their_budgets() {
    for t in TAXA {
        for v in [1, 8, 14] {
            for f in build_forms_with(t, v, &ARBOR2).unwrap() {
                let b = budget::level(f.level, SizeClass::of_height(f.height_m), &ARBOR2);
                let wood = f.mesh.user.wood_triangles as usize;
                assert!(wood as f64 <= b.wood_limit + 4.0 * 12.0 * 2.0 + 300.0, "{t:?} v{v} {:?}: wood {wood} over {}", f.level, b.wood_limit);
                assert!(f.triangles() <= b.hard_cap() + 600, "{t:?} v{v} {:?}: {} triangles", f.level, f.triangles());
                if f.level == Level::Near {
                    let least = if size_class(v) == SizeClass::Small { 150 } else { 300 };
                    assert!(f.cards > least, "{t:?} v{v}: {} cards near", f.cards);
                }
            }
        }
    }
}

/// The wood's only open edges are a child's first ring, and it lies inside a drawn parent's tube
/// (round the parent's kept points: the axis the parent is drawn round), so it never shows: every
/// tip is closed, no tube ends where another starts, and no branch starts beside its parent.
#[test]
fn the_wood_is_closed_but_inside_its_joins() {
    use super::mesh::{keep2, sides2};
    use super::skeleton::{add, dot, mul};
    use std::collections::HashMap;
    for t in TAXA {
        for v in [2, 9, 13] {
            let sk = skeleton(t, v);
            let f = build_forms_with(t, v, &ARBOR2).unwrap().swap_remove(0);
            let m = &f.mesh;
            let wood_v = m.user.wood_vertex_count as usize;
            // edges by position (a ring's seam column repeats its first vertex for the bark's u)
            let key = |i: u32| {
                let p = m.positions[i as usize];
                ((p[0] * 1e4).round() as i64, (p[1] * 1e4).round() as i64, (p[2] * 1e4).round() as i64)
            };
            let mut edges: HashMap<((i64, i64, i64), (i64, i64, i64)), i32> = HashMap::new();
            for tri in m.indices.chunks_exact(3) {
                if tri.iter().any(|&i| i as usize >= wood_v) {
                    continue;
                }
                for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                    let (ka, kb) = (key(a), key(b));
                    if ka == kb {
                        continue;
                    }
                    *edges.entry(if ka < kb { (ka, kb) } else { (kb, ka) }).or_default() += 1;
                }
            }
            // every drawable branch's tube: its kept axis and its radii there
            // (the trunk's radius with its root flare at its widest lobe, as `wood2` draws it)
            let tp = super::trunk_params::trunk(t);
            let flared = |r: f64, y: f64| r * (1.0 + 1.35 * (tp.flare - 1.0) * (-(y.max(0.0)) / 0.42).exp());
            let tubes: Vec<(V3, V3, f64, f64)> = sk
                .branches
                .iter()
                .filter(|b| sides2(b.radii[0], Level::Near, b.root) >= 3)
                .flat_map(|b| {
                    let k = keep2(b, Level::Near);
                    k.windows(2)
                        .map(|w| {
                            let (a, c) = (b.pts[w[0]], b.pts[w[1]]);
                            let r = |j: usize| super::mesh::drawn_r(b.radii[j], Level::Near);
                            if b.root { (a, c, flared(b.radii[w[0]], a[1]), flared(b.radii[w[1]], c[1])) } else { (a, c, r(w[0]), r(w[1])) }
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            let inside = |p: V3, own_r: f64| {
                tubes.iter().any(|&(a, c, ra, rc)| {
                    let sv = sub(c, a);
                    let u = (dot(sub(p, a), sv) / dot(sv, sv).max(1e-12)).clamp(0.0, 1.0);
                    let r = ra + (rc - ra) * u;
                    // a ring of radius `own_r` round a point of a tube r wide: inside when its
                    // centre's offset plus its own radius stays within the tube (a mm's slack)
                    r > own_r * 1.001 && len(sub(p, add(a, mul(sv, u)))) <= r + 2e-3
                })
            };
            let mut open = 0;
            for ((a, b), n) in &edges {
                if *n != 1 {
                    continue;
                }
                if a.1 < 0 && b.1 < 0 {
                    continue; // the trunk's foot, under the ground
                }
                open += 1;
                for k in [a, b] {
                    let p = [k.0 as f64 * 1e-4, k.1 as f64 * 1e-4, k.2 as f64 * 1e-4];
                    if !inside(p, 0.0) {
                        let near = tubes
                            .iter()
                            .map(|&(a, c, ra, rc)| {
                                let sv = sub(c, a);
                                let u = (dot(sub(p, a), sv) / dot(sv, sv).max(1e-12)).clamp(0.0, 1.0);
                                (len(sub(p, add(a, mul(sv, u)))), ra + (rc - ra) * u, a, c)
                            })
                            .min_by(|x, y| (x.0 - x.1).total_cmp(&(y.0 - y.1)))
                            .unwrap();
                        panic!("{t:?} v{v}: an open wood edge at {p:?} outside every drawn tube (nearest: {:.4} m off an axis {:.4} m wide, {:?}-{:?}): a join shows", near.0, near.1, near.2, near.3);
                    }
                }
            }
            assert!(open > 0, "{t:?} v{v}: no open first ring (the joins are open, hidden in the parent)");
        }
    }
}

#[test]
fn a_tree_takes_a_variant_of_its_own_size_class_unlike_its_neighbours() {
    // a row of planes 7 m apart, young to mature
    let dbh = [4.0, 5.0, 9.0, 14.0, 7.0, 10.0, 16.0, 3.5, 11.0, 13.0, 8.0, 5.5];
    let pts: Vec<TreePoint> = (0..dbh.len()).map(|i| ([i as f64 * 7.0, 0.0], Some(Taxon::LondonPlane), None)).collect();
    let d: Vec<Option<f64>> = dbh.iter().map(|&x| Some(x)).collect();
    let got = assign_variants_sized(&pts, &d, NEIGHBOUR_M);
    for (i, &v) in got.iter().enumerate() {
        assert_eq!(size_class(v as usize), size_class_of_dbh(dbh[i]), "tree {i}: {} in on a {:?} variant", dbh[i], size_class(v as usize));
    }
    for i in 0..got.len() {
        for j in i + 1..got.len() {
            if (j - i) as f64 * 7.0 < ADJACENT_M && size_class_of_dbh(dbh[i]) == size_class_of_dbh(dbh[j]) {
                assert_ne!(got[i], got[j], "trees {i} and {j}");
            }
        }
    }
    // without diameters, the base's choice
    let none = vec![None; pts.len()];
    assert_eq!(assign_variants_sized(&pts, &none, NEIGHBOUR_M), assign_variants(&pts, NEIGHBOUR_M));
}

#[test]
fn the_switch_off_keys_the_cook_as_before() {
    assert_eq!(CookFlags::OFF.key_text(), "crown_v2=false crown_bake=false trunk_base=false cards_v2=false");
    assert_ne!(ARBOR2.effective().key_text(), CookFlags::OFF.key_text());
    assert!(ARBOR2.effective().arbor2, "the grown trees are live");
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::report2 -- --ignored --nocapture`:
/// every grown form's plan, triangles and cards.
#[test]
#[ignore]
fn report2() {
    for t in TAXA {
        for v in 0..VARIANTS {
            let p = plan(t, v);
            let t0 = std::time::Instant::now();
            let fs = build_forms_with(t, v, &ARBOR2).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let near = &fs[0];
            eprintln!(
                "{:<18} v{v:<2} {:<6} {:<9} {:>4.1} in  {:>4.1} m  near {:>5} tris ({:>4} wood) {:>4} cards x{:.2} cover {:.2}  mid {:>4}  far {:>3}  {:.0} ms",
                species(t).key,
                p.size.name(),
                p.regime.name(),
                p.dbh_in,
                near.height_m,
                near.triangles(),
                near.mesh.user.wood_triangles,
                near.cards,
                near.leaf_scale,
                near.cover,
                fs[1].triangles(),
                fs[2].triangles(),
                ms
            );
        }
    }
}

/// `EO_ARBOR_OBJ=<dir> cargo test --release -p eo-props --lib arbor::tests_arbor2::dump_obj2 -- --ignored`:
/// the grown forms as OBJs (as `tests::dump_obj`), to look at outside the game.
#[test]
#[ignore]
fn dump_obj2() {
    let dir = std::path::PathBuf::from(std::env::var("EO_ARBOR_OBJ").expect("EO_ARBOR_OBJ"));
    std::fs::create_dir_all(&dir).unwrap();
    for t in TAXA {
        for v in 0..VARIANTS {
            for f in build_forms_with(t, v, &ARBOR2).unwrap() {
                let m = &f.mesh;
                let mut s = String::new();
                for ((p, c), (n, uv)) in m.positions.iter().zip(&m.colors).zip(m.normals.iter().zip(&m.uvs)) {
                    s += &format!("v {} {} {} {} {} {}\nvn {} {} {}\nvt {} {}\n", p[0], p[1], p[2], c[0], c[1], c[2], n[0], n[1], n[2], uv[0], uv[1]);
                }
                for part in [0u8, 1] {
                    s += if part == 0 { "g wood\n" } else { "g leaves\n" };
                    for tri in m.indices.chunks_exact(3) {
                        if m.part[tri[0] as usize] == part {
                            s += &format!("f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}\n", tri[0] + 1, tri[1] + 1, tri[2] + 1);
                        }
                    }
                }
                std::fs::write(dir.join(format!("{}-v{}-{}.obj", species(f.taxon).key, f.variant, f.level.name())), s).unwrap();
            }
        }
    }
}

#[test]
#[ignore]
fn trunk_probe() {
    let sk = skeleton(Taxon::LondonPlane, 6);
    let p = plan(Taxon::LondonPlane, 6);
    eprintln!("plan {:?}", p);
    let b = &sk.branches[0];
    for (q, r) in b.pts.iter().zip(&b.radii).take(30) {
        eprintln!("y {:.2} r {:.4}", q[1], r);
    }
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::join_probe -- --ignored --nocapture`:
/// how far each drawn child's start lies from its parent's drawn axis (the kept points), in
/// parent radii, by level.
#[test]
#[ignore]
fn join_probe() {
    use super::mesh::{keep2, sides2};
    for level in [Level::Near, Level::Mid] {
        let (mut n, mut out, mut worst) = (0, 0, 0.0f64);
        for t in TAXA {
            for v in [2, 6, 9, 13] {
                let sk = skeleton(t, v);
                for b in &sk.branches {
                    let Some(p) = b.parent else { continue };
                    let pb = &sk.branches[p];
                    if sides2(b.radii[0], level, b.root) < 3 || sides2(pb.radii[0], level, pb.root) < 3 {
                        continue;
                    }
                    let keep = keep2(pb, level);
                    let j = b.pts[0];
                    let (_, _, pr) = pb.at(b.junction);
                    let mut best = f64::INFINITY;
                    for w in keep.windows(2) {
                        let (a, c) = (pb.pts[w[0]], pb.pts[w[1]]);
                        let s = sub(c, a);
                        let l2 = super::skeleton::dot(s, s).max(1e-12);
                        let u = (super::skeleton::dot(sub(j, a), s) / l2).clamp(0.0, 1.0);
                        best = best.min(len(sub(j, super::skeleton::add(a, super::skeleton::mul(s, u)))));
                    }
                    let k = best / pr.max(1e-6);
                    n += 1;
                    if k > 0.8 {
                        out += 1;
                    }
                    worst = worst.max(k);
                }
            }
        }
        eprintln!("{level:?}: {n} joins, {out} start outside 0.8 of the parent's drawn radius, worst {worst:.1} radii");
    }
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::tone_probe -- --ignored --nocapture`:
/// the leaves' vertex green (the crown tone times the tint) of today's forms and the grown ones, by
/// taxon (mean and 10th/50th/90th percentiles over every near card vertex of the 16 variants).
#[test]
#[ignore]
fn tone_probe() {
    let today = CookFlags { arbor2: false, arbor_fit: false, ..CookFlags::LIVE };
    let grown = CookFlags { arbor_fit: false, ..CookFlags::LIVE };
    for t in TAXA {
        let mut line = format!("{:<18}", species(t).key);
        for (name, f) in [("today", today), ("arbor2", grown)] {
            let mut g: Vec<f32> = vec![];
            for v in 0..VARIANTS {
                let fs = build_forms_with(t, v, &f).unwrap();
                let m = &fs[0].mesh;
                g.extend(m.colors.iter().zip(&m.part).filter(|(_, p)| **p == 1).map(|(c, _)| c[1]));
            }
            g.sort_by(f32::total_cmp);
            let q = |p: f64| g[((g.len() - 1) as f64 * p) as usize];
            let mean = g.iter().sum::<f32>() / g.len() as f32;
            line += &format!("  {name} mean {mean:.3} p10 {:.3} p50 {:.3} p90 {:.3}", q(0.1), q(0.5), q(0.9));
        }
        // the grown crowns' sky visibility itself (tone = floor + span x vis, over the variant's tint)
        let mut vis: Vec<f64> = vec![];
        for v in 0..VARIANTS {
            let tint = skeleton(t, v).leaf_tint[1] as f64;
            let fs = build_forms_with(t, v, &grown).unwrap();
            let m = &fs[0].mesh;
            vis.extend(m.colors.iter().zip(&m.part).filter(|(_, p)| **p == 1).map(|(c, _)| ((c[1] as f64 / tint - crown_bake::TONE_FLOOR) / crown_bake::TONE_SPAN).clamp(0.0, 1.0)));
        }
        vis.sort_by(f64::total_cmp);
        let q = |p: f64| vis[((vis.len() - 1) as f64 * p) as usize];
        line += &format!("  vis mean {:.3} p10 {:.3} p50 {:.3} p90 {:.3}", vis.iter().sum::<f64>() / vis.len() as f64, q(0.1), q(0.5), q(0.9));
        eprintln!("{line}");
    }
}

/// The big limbs' shape: a limb at least a third of the trunk's girth at the fork, over 2 m long,
/// whose points stray from its chord by under 3 % of its length is a beam; a bend over 35 degrees
/// within half a metre of a big limb (the trunk's own chain included) is an elbow.
fn limb_shape(sk: &super::skeleton::Skeleton) -> (usize, usize, f64, f64) {
    use super::skeleton::{dot, norm};
    let trunk = &sk.branches[0];
    let r_fork = trunk.radii[trunk.radii.len() / 2];
    let (mut beams, mut elbows, mut worst_sag, mut worst_bend) = (0, 0, f64::INFINITY, 0.0f64);
    for b in &sk.branches {
        if b.radii[0] < 0.33 * r_fork {
            continue;
        }
        // the stout part only (a pollard's upright runs on into a whip, straight as a real one)
        let stout = b.radii.iter().position(|r| *r < 0.33 * r_fork).unwrap_or(b.pts.len()).max(2);
        let b = &super::skeleton::Branch { pts: b.pts[..stout].to_vec(), radii: b.radii[..stout].to_vec(), ..b.clone() };
        let l = b.length();
        if b.parent.is_some() && l > 2.0 {
            let (a, z) = (b.pts[0], *b.pts.last().unwrap());
            let c = norm(sub(z, a));
            let sag = b.pts.iter().map(|p| {
                let v = sub(*p, a);
                let t = dot(v, c);
                len(sub(v, [c[0] * t, c[1] * t, c[2] * t]))
            }).fold(0.0, f64::max) / l;
            worst_sag = worst_sag.min(sag);
            if sag < 0.03 {
                beams += 1;
            }
        }
        // bends: the direction over the half metre before each point against the half metre after
        let mut arc = vec![0.0];
        for w in b.pts.windows(2) {
            arc.push(arc.last().unwrap() + len(sub(w[1], w[0])));
        }
        let mut bent = false;
        for i in 1..b.pts.len() - 1 {
            if b.radii[i] < 0.33 * r_fork {
                break;
            }
            let back = (0..i).rev().find(|&k| arc[i] - arc[k] >= 0.5);
            let fwd = (i + 1..b.pts.len()).find(|&k| arc[k] - arc[i] >= 0.5);
            let (Some(k0), Some(k1)) = (back, fwd) else { continue };
            let d = dot(norm(sub(b.pts[i], b.pts[k0])), norm(sub(b.pts[k1], b.pts[i]))).clamp(-1.0, 1.0).acos().to_degrees();
            worst_bend = worst_bend.max(d);
            bent |= d > 35.0;
        }
        elbows += bent as usize;
    }
    (beams, elbows, worst_sag, worst_bend)
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::limb_probe -- --ignored --nocapture`
#[test]
#[ignore]
fn limb_probe() {
    for t in TAXA {
        let (mut beams, mut elbows, mut trees) = (0, 0, 0);
        let mut line = String::new();
        for v in 0..VARIANTS {
            let (b, e, s, d) = limb_shape(&skeleton(t, v));
            beams += b;
            elbows += e;
            trees += (b + e > 0) as usize;
            line += &format!(" v{v}:{b}/{e}/{s:.3}/{d:.0}");
        }
        eprintln!("{:<18} beams {beams:>3} elbows {elbows:>3} trees with either {trees:>2}/16 |{line}", species(t).key);
    }
}


/// No grown tree has a beam: every stout limb (a third of the trunk's girth or more) over 2.5 m
/// long bows from its chord by at least 2 % of its length (a limb that kept its first heading drew
/// as a straight spar across the street), and at most a few of a species' big limbs bend sharply
/// within half a metre.
#[test]
fn the_big_limbs_are_not_beams() {
    use super::skeleton::{dot, norm};
    for t in TAXA {
        for v in 0..VARIANTS {
            let sk = skeleton(t, v);
            let trunk = &sk.branches[0];
            let r_fork = trunk.radii[trunk.radii.len() / 2];
            for (i, b) in sk.branches.iter().enumerate() {
                if b.parent.is_none() || b.radii[0] < 0.33 * r_fork {
                    continue;
                }
                let stout = b.radii.iter().position(|r| *r < 0.33 * r_fork).unwrap_or(b.pts.len()).max(2);
                let pts = &b.pts[..stout];
                let l: f64 = pts.windows(2).map(|w| len(sub(w[1], w[0]))).sum();
                if l <= 2.5 {
                    continue;
                }
                let (a, z) = (pts[0], pts[pts.len() - 1]);
                let c = norm(sub(z, a));
                let sag = pts.iter().map(|p| {
                    let w = sub(*p, a);
                    let k = dot(w, c);
                    len(sub(w, [c[0] * k, c[1] * k, c[2] * k]))
                }).fold(0.0, f64::max) / l;
                assert!(sag >= 0.02, "{t:?} v{v} branch {i}: a stout limb {l:.2} m long bows {:.1} % of it", 100.0 * sag);
            }
        }
        let elbows: usize = (0..VARIANTS).map(|v| limb_shape(&skeleton(t, v)).1).sum();
        assert!(elbows <= 80, "{t:?}: {elbows} sharp bends in big limbs");
    }
}

/// For each of a grown tree's cards, how far it hangs from the nearest wood the level draws (its
/// distance to a drawn branch's kept axis, less the branch's girth there), m.
fn card_gaps(sk: &super::skeleton::Skeleton, level: Level) -> (Vec<f64>, super::mesh::Sel2) {
    use super::skeleton::dot;
    let size = budget::SizeClass::of_height(sk.env.y1);
    let limit = budget::level(level, size, &ARBOR2).wood_limit;
    let sel = super::mesh::select2(sk, level, limit);
    let mut segs: Vec<(V3, V3, f64)> = vec![];
    for (i, b) in sk.branches.iter().enumerate() {
        if !sel.drawn[i] {
            continue;
        }
        for w in sel.keeps[i].windows(2) {
            segs.push((b.pts[w[0]], b.pts[w[1]], b.radii[w[1]]));
        }
    }
    let hung = super::mesh::rehome(sk, &sel);
    let gaps = hung.iter().map(|c| {
        segs.iter().map(|(a, b, r)| {
            let ab = sub(*b, *a);
            let t = (dot(sub(c.at, *a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
            let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
            (len(sub(c.at, q)) - r).max(0.0)
        }).fold(f64::INFINITY, f64::min)
    }).collect();
    (gaps, sel)
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::connect_probe -- --ignored --nocapture`
#[test]
#[ignore]
fn connect_probe() {
    for t in TAXA {
        let mut line = format!("{:<18}", species(t).key);
        let mut all = vec![];
        let (mut drawn, mut total) = (0, 0);
        let (mut moved, mut spread0, mut spread1) = (vec![], 0.0, 0.0);
        let mut kept = 0.0;
        for v in 0..VARIANTS {
            let sk = skeleton(t, v);
            let (g, sel) = card_gaps(&sk, Level::Near);
            drawn += sel.drawn.iter().filter(|d| **d).count();
            total += sel.drawn.len();
            all.extend(g);
            // how far the cards moved, and the crown's spread (the cards' mean distance off the trunk's axis)
            let hung = super::mesh::rehome(&sk, &sel);
            let off = |p: V3| (p[0] - sk.env.offset[0]).hypot(p[2] - sk.env.offset[1]);
            let (mut s0, mut s1) = (0.0, 0.0);
            for (a, b) in sk.cards.iter().zip(&hung) {
                moved.push(len(sub(a.at, b.at)));
                (s0, s1) = (s0 + off(a.at), s1 + off(b.at));
            }
            spread0 += s0 / sk.cards.len() as f64 / VARIANTS as f64;
            spread1 += s1 / sk.cards.len() as f64 / VARIANTS as f64;
            kept += s1 / s0.max(1e-9) / VARIANTS as f64;
        }
        moved.sort_by(f64::total_cmp);
        line += &format!(" moved p50 {:.2} p90 {:.2} m, spread {spread0:.2} -> {spread1:.2} m (kept {:.0} %) |", moved[moved.len() / 2], moved[moved.len() * 9 / 10], 100.0 * kept);
        all.sort_by(f64::total_cmp);
        let q = |p: f64| all[((all.len() - 1) as f64 * p) as usize];
        let over = |m: f64| 100.0 * all.iter().filter(|g| **g > m).count() as f64 / all.len() as f64;
        line += &format!(" branches drawn {drawn}/{total}  card gap p50 {:.2} p90 {:.2} max {:.2} m  over 0.25 m {:.0} %  over 0.5 m {:.0} %", q(0.5), q(0.9), q(1.0), over(0.25), over(0.5));
        eprintln!("{line}");
    }
}

/// Every card the near level draws hangs on its drawn wood: within a clump's reach
/// (`REHOME_REACH_M`) of a drawn branch's bark, none in the air past it, and the crowns keep at
/// least 85 % of their spread doing it (the cards' mean distance off the trunk's axis). The wood
/// stays inside the level's budget.
#[test]
fn every_near_card_hangs_on_drawn_wood() {
    for t in TAXA {
        let (mut kept, mut n) = (0.0, 0.0);
        for v in 0..VARIANTS {
            let sk = skeleton(t, v);
            let (gaps, sel) = card_gaps(&sk, Level::Near);
            let worst = gaps.iter().copied().fold(0.0, f64::max);
            assert!(worst <= super::mesh::REHOME_REACH_M + 0.05, "{t:?} v{v}: a card hangs {worst:.2} m from the drawn wood");
            let limit = budget::level(Level::Near, budget::SizeClass::of_height(sk.env.y1), &ARBOR2).wood_limit;
            assert!(sel.spent <= limit + 1.0 || sel.drawn.iter().filter(|d| **d).count() == 1, "{t:?} v{v}: wood {} over {limit}", sel.spent);
            let hung = super::mesh::rehome(&sk, &sel);
            let off = |p: V3| (p[0] - sk.env.offset[0]).hypot(p[2] - sk.env.offset[1]);
            let (a, b): (f64, f64) = sk.cards.iter().zip(&hung).map(|(x, y)| (off(x.at), off(y.at))).fold((0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1));
            kept += b / a.max(1e-9);
            n += 1.0;
        }
        assert!(kept / n >= 0.85, "{t:?}: the crowns keep {:.0} % of their spread", 100.0 * kept / n);
    }
}

/// The near level's drawn shoots (under `THIN_R` at their base): (drawn length, longest straight
/// drawn run, the grown path's farthest point off the drawn axis, bare tip past the last card or
/// drawn child hung on it, m) each, and the most drawn shoots leaving within 0.25 m of one
/// another (a fan).
fn twig_shape(sk: &super::skeleton::Skeleton) -> (Vec<[f64; 4]>, usize) {
    use super::skeleton::dot;
    let size = budget::SizeClass::of_height(sk.env.y1);
    let limit = budget::level(Level::Near, size, &ARBOR2).wood_limit;
    let sel = super::mesh::select2(sk, Level::Near, limit);
    let hung = super::mesh::hang_points(sk, &sel);
    let nb = sk.branches.len();
    let mut last_use = vec![0usize; nb];
    for h in hung.iter().flatten() {
        last_use[h.0] = last_use[h.0].max(h.1);
    }
    for (i, b) in sk.branches.iter().enumerate() {
        if let (Some(p), true) = (b.parent, sel.drawn[i]) {
            let pb = &sk.branches[p];
            let k = (0..pb.pts.len()).min_by(|&x, &y| len(sub(pb.pts[x], b.pts[0])).total_cmp(&len(sub(pb.pts[y], b.pts[0])))).unwrap_or(0);
            last_use[p] = last_use[p].max(k);
        }
    }
    let mut out = vec![];
    let mut bases = vec![];
    for (i, b) in sk.branches.iter().enumerate() {
        if !sel.drawn[i] || b.parent.is_none() || b.radii[0] >= 0.025 {
            continue;
        }
        let keep = &sel.keeps[i];
        let arc = |x: usize, y: usize| -> f64 { (x + 1..=y).map(|j| len(sub(b.pts[j], b.pts[j - 1]))).sum() };
        let end = *keep.last().unwrap();
        let drawn = arc(0, end);
        let straight = keep.windows(2).map(|w| len(sub(b.pts[w[1]], b.pts[w[0]]))).fold(0.0, f64::max);
        let mut off: f64 = 0.0;
        for w in keep.windows(2) {
            let (a, z) = (b.pts[w[0]], b.pts[w[1]]);
            let ab = sub(z, a);
            for j in w[0]..=w[1] {
                let t = (dot(sub(b.pts[j], a), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
                off = off.max(len(sub(b.pts[j], [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t])));
            }
        }
        let bare = arc(last_use[i].min(end), end);
        out.push([drawn, straight, off, bare]);
        bases.push(b.pts[0]);
    }
    let fan = bases.iter().map(|p| bases.iter().filter(|q| len(sub(**q, *p)) < 0.25).count()).max().unwrap_or(0);
    (out, fan)
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor2::twig_probe -- --ignored --nocapture`
#[test]
#[ignore]
fn twig_probe() {
    for t in TAXA {
        for pollard in [false, true] {
            let mut all: Vec<[f64; 4]> = vec![];
            let mut fans = vec![];
            for v in 0..VARIANTS {
                if (plan(t, v).regime == Regime::Pollard) != pollard {
                    continue;
                }
                let (s, fan) = twig_shape(&skeleton(t, v));
                all.extend(s);
                fans.push(fan);
            }
            if all.is_empty() {
                continue;
            }
            let q = |c: usize, p: f64| {
                let mut x: Vec<f64> = all.iter().map(|a| a[c]).collect();
                x.sort_by(f64::total_cmp);
                x[((x.len() - 1) as f64 * p) as usize]
            };
            let over = |c: usize, m: f64| 100.0 * all.iter().filter(|a| a[c] > m).count() as f64 / all.len() as f64;
            eprintln!(
                "{:<18}{} twigs {:5}  drawn p50 {:.2} p90 {:.2} max {:.2} | straight run p90 {:.2} max {:.2}, over 1 m {:.0} % | off-path p90 {:.2} max {:.2} | bare tip p50 {:.2} p90 {:.2} max {:.2}, over 0.3 m {:.0} % | fan max {:?}",
                species(t).key,
                if pollard { " pollard" } else { "        " },
                all.len(),
                q(0, 0.5), q(0, 0.9), q(0, 1.0),
                q(1, 0.9), q(1, 1.0), over(1, 1.0),
                q(2, 0.9), q(2, 1.0),
                q(3, 0.5), q(3, 0.9), q(3, 1.0), over(3, 0.3),
                fans.iter().max().unwrap()
            );
        }
    }
}

/// The near level draws every shoot along the path it grew: no straight run longer than
/// `SHOOT_RUN_M` and none off the path past its tolerance (one chord with a bend ran 6-8 m dead
/// straight, 0.6 m off the leaves it carries), and a pollard's knuckles carry fists of wands, not
/// brooms (22-46 wands a knuckle drew up to 73 shoots out of one point).
#[test]
fn the_shoots_are_drawn_along_the_way_they_grew() {
    use super::mesh::{SHOOT_RUN_M, SHOOT_TOL_K, SHOOT_TOL_M};
    for t in TAXA {
        for v in 0..VARIANTS {
            let (shoots, fan) = twig_shape(&skeleton(t, v));
            for [_, straight, off, _] in shoots {
                assert!(straight <= SHOOT_RUN_M + 1e-6, "{t:?} v{v}: a shoot drawn {straight:.2} m straight");
                assert!(off <= SHOOT_TOL_M + SHOOT_TOL_K * SHOOT_RUN_M + 1e-6, "{t:?} v{v}: a shoot drawn {off:.2} m off its path");
            }
            assert!(fan <= 45, "{t:?} v{v}: {fan} shoots drawn out of one point");
        }
    }
}

/// Young (`SizeClass::Small`) grown street trees keep their leaf clusters tightly attached to
/// drawn twigs (no floating leaf cards hanging 35 cm off bare sticks) and carry cohesive
/// inner-and-outer crown cover within budget.
#[test]
fn young_street_trees_keep_cards_snug_and_cohesive() {
    for t in TAXA {
        let mut all_small_gaps: Vec<f64> = vec![];
        for v in 0..VARIANTS {
            if size_class(v) != SizeClass::Small {
                continue;
            }
            let sk = skeleton(t, v);
            let (gaps, _) = card_gaps(&sk, Level::Near);
            let worst = gaps.iter().copied().fold(0.0, f64::max);
            assert!(
                worst <= 0.26,
                "{t:?} small v{v}: card hangs {worst:.3} m from drawn bark (expected <= 0.26 m)"
            );
            all_small_gaps.extend(gaps);
            let near = &build_forms_with(t, v, &ARBOR2).unwrap()[0];
            assert!(
                near.cards >= 120,
                "{t:?} small v{v}: expected cohesive young crown (>= 120 cards), got {}",
                near.cards
            );
        }
        all_small_gaps.sort_by(f64::total_cmp);
        let p90 = all_small_gaps[((all_small_gaps.len() - 1) as f64 * 0.90) as usize];
        assert!(p90 <= 0.20, "{t:?} small trees: p90 card-to-bark gap {p90:.3} m > 0.20 m");
    }
}
