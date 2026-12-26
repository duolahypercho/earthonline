//! (`--arbor3`, stage 1) The pollarded plane grown to the leaf: everything attached by
//! construction, the same tree every time, and a pollard's head in plausible numbers.

use super::grow3::{Hero, LEAF_HUE_SD, LEAF_LEN_M, PlaneLook, Season, grow_pollard, grow_pollard_with, knuckle_depth, leaf_aspect, off_tube};
use super::weld3::{CELL_M, Field, WoodMesh, simplify, weld};

/// Pool variants across the size classes (small, medium, large).
const VS: [usize; 5] = [1, 3, 6, 9, 13];

const LOOK: PlaneLook = PlaneLook { on: true };

/// The default trees and the `--plane-look` ones: the attachment checks hold for both.
fn trees() -> Vec<(usize, Hero)> {
    VS.iter().flat_map(|&v| [(v, grow_pollard(v, Season::May)), (v, grow_pollard_with(v, Season::May, LOOK))]).collect()
}

/// Every leaf's stalk starts on its own shoot: its foot inside the shoot's bark, within 3 mm of
/// the surface (a leaf near its shoot, the cards' 0.35 m, read as not attached).
#[test]
fn every_leaf_hangs_on_its_own_shoots_bark() {
    for (v, h) in trees() {
        for (i, l) in h.leaves.iter().enumerate() {
            let s = &h.shoots[l.shoot];
            let d = off_tube(&s.pts, &s.radii, l.foot);
            assert!((-0.003..=0.0).contains(&d), "v{v} leaf {i}: its stalk's foot {:.1} mm off its shoot's bark", d * 1000.0);
        }
    }
}

/// Every shoot starts inside what it grows from: a wand inside its knuckle, a side shoot inside
/// its wand; and every limb of the framework inside the wood grown before it (the trunk first).
#[test]
fn every_shoot_and_limb_starts_inside_its_parent() {
    for (v, h) in trees() {
        for (i, s) in h.shoots.iter().enumerate() {
            match s.parent {
                None => {
                    let depth = knuckle_depth(&h.knuckles[s.knuckle], s.pts[0]);
                    assert!(depth < 1.0, "v{v} shoot {i}: its foot at {depth:.2} of its knuckle (1 the surface)");
                }
                Some(p) => {
                    let ps = &h.shoots[p];
                    assert!(off_tube(&ps.pts, &ps.radii, s.pts[0]) < 0.0, "v{v} side shoot {i}: its foot outside its wand");
                }
            }
        }
        for (i, limb) in h.wood.iter().enumerate().skip(1) {
            let inside = h.wood[..i].iter().map(|w| off_tube(&w.pts, &w.radii, limb.pts[0])).fold(f64::INFINITY, f64::min);
            assert!(inside < 0.0, "v{v} limb {i}: its foot {:.1} cm outside the wood before it", inside * 100.0);
        }
    }
}

/// No shoot ends bare: its last leaves are round its growing point, within 3 cm of its tip.
#[test]
fn no_shoot_ends_bare() {
    for (v, h) in trees() {
        let mut last = vec![0.0f64; h.shoots.len()];
        for l in &h.leaves {
            let s = &h.shoots[l.shoot];
            last[l.shoot] = last[l.shoot].max(s.arc[l.node]);
        }
        for (i, s) in h.shoots.iter().enumerate() {
            let tip = *s.arc.last().unwrap();
            assert!(tip - last[i] <= 0.03, "v{v} shoot {i}: {:.2} m bare at its tip", tip - last[i]);
        }
    }
}

/// The same tree every time; its neighbours in the pool unlike it.
#[test]
fn a_hero_tree_is_the_same_every_time_and_unlike_its_neighbours() {
    let a = grow_pollard(9, Season::May);
    let b = grow_pollard(9, Season::May);
    assert_eq!(a.leaves.len(), b.leaves.len());
    assert!(a.leaves.iter().zip(&b.leaves).all(|(x, y)| x.foot == y.foot && x.face == y.face));
    let c = grow_pollard(10, Season::May);
    assert_ne!(a.leaves.len(), c.leaves.len());
}

/// A pollard's head in plausible numbers (the prototype: 46-63 knuckles, 400 shoots, 5,600
/// leaves at 16.5 in; a young tree's frame a few knuckles on three scaffolds): knuckles and
/// leaves in range, every knuckle with its fist of shoots, the
/// leaves' widths a plane's in May, August's shoots longer than May's.
#[test]
fn a_pollard_head_in_plausible_numbers() {
    for (v, h) in trees() {
        assert!((6..=160).contains(&h.knuckles.len()), "v{v}: {} knuckles", h.knuckles.len());
        assert!((500..=20000).contains(&h.leaves.len()), "v{v}: {} leaves", h.leaves.len());
        let mut per = vec![0usize; h.knuckles.len()];
        for s in &h.shoots {
            per[s.knuckle] += 1;
        }
        assert!(per.iter().all(|&n| n >= 6), "v{v}: a knuckle with {} shoots", per.iter().min().unwrap());
        assert!(h.leaves.iter().all(|l| (0.03..=0.26).contains(&l.width)), "v{v}: a leaf out of a plane's May widths");
        assert!(h.wood.iter().skip(1).all(|w| w.radii[0] >= 0.028 - 1e-9), "v{v}: a framework limb under 2.8 cm");
    }
    // a young pollard's frame is smaller than an old one's
    let knuckles = |v: usize| grow_pollard(v, Season::May).knuckles.len();
    assert!(knuckles(1) * 2 < knuckles(13), "small v1 {} knuckles, large v13 {}", knuckles(1), knuckles(13));
    let shoot_len = |h: &Hero| h.shoots.iter().filter(|s| s.parent.is_none()).map(|s| *s.arc.last().unwrap()).sum::<f64>() / h.shoots.iter().filter(|s| s.parent.is_none()).count() as f64;
    let (may, aug) = (grow_pollard(9, Season::May), grow_pollard(9, Season::Aug));
    assert!(shoot_len(&aug) > 1.8 * shoot_len(&may), "August's wands {:.2} m, May's shoots {:.2} m", shoot_len(&aug), shoot_len(&may));
    // the leaves face up and out: their faces' mean up component well above zero
    let up = may.leaves.iter().map(|l| l.face[1]).sum::<f64>() / may.leaves.len() as f64;
    assert!(up > 0.5, "the leaves' faces up {up:.2}");
}

/// `EO_HERO3_JSON=/path/to.json cargo test --release -p eo-props --lib arbor::tests_arbor3::dump_hero3 -- --ignored`
/// The grown tree as JSON (y up) for the hero scene's parity render (`hero_plane.py` FROM_JSON).
#[test]
#[ignore]
fn dump_hero3() {
    let path = std::env::var("EO_HERO3_JSON").expect("EO_HERO3_JSON");
    let v: usize = std::env::var("EO_HERO3_VARIANT").ok().and_then(|s| s.parse().ok()).unwrap_or(13);
    let h = grow_pollard(v, Season::May);
    let f = |x: f64| (x * 1e5).round() / 1e5;
    let p3 = |p: [f64; 3]| serde_json::json!([f(p[0]), f(p[1]), f(p[2])]);
    let out = serde_json::json!({
        "variant": v,
        "wood": h.wood.iter().map(|w| serde_json::json!({"pts": w.pts.iter().map(|p| p3(*p)).collect::<Vec<_>>(), "radii": w.radii.iter().map(|r| f(*r)).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "knuckles": h.knuckles.iter().map(|k| serde_json::json!({"c": p3(k.c), "ax": p3(k.ax), "rx": f(k.rx), "rz": f(k.rz), "r": f(k.r)})).collect::<Vec<_>>(),
        "stubs": h.stubs.iter().map(|s| serde_json::json!({"c": p3(s.c), "r": f(s.r)})).collect::<Vec<_>>(),
        "shoots": h.shoots.iter().map(|s| serde_json::json!({"pts": s.pts.iter().map(|p| p3(*p)).collect::<Vec<_>>(), "radii": s.radii.iter().map(|r| f(*r)).collect::<Vec<_>>(), "arc": s.arc.iter().map(|r| f(*r)).collect::<Vec<_>>(), "knuckle": s.knuckle, "parent": s.parent})).collect::<Vec<_>>(),
        "leaves": h.leaves.iter().map(|l| serde_json::json!({"foot": p3(l.foot), "stalk": p3(l.stalk), "axis": p3(l.axis), "face": p3(l.face), "width": f(l.width), "map": l.map, "fold": f(l.fold), "curl": f(l.curl), "twist": f(l.twist), "tint": p3(l.tint), "shoot": l.shoot, "node": l.node})).collect::<Vec<_>>(),
    });
    std::fs::write(&path, serde_json::to_string(&out).unwrap()).unwrap();
    eprintln!("wrote {path}: v{v}, {} limbs, {} knuckles, {} shoots, {} leaves", h.wood.len(), h.knuckles.len(), h.shoots.len(), h.leaves.len());
}

fn welded(v: usize) -> (Hero, Field, WoodMesh) {
    let h = grow_pollard(v, Season::May);
    let f = Field::new(&h);
    let m = weld(&f, CELL_M);
    (h, f, m)
}

/// The welded wood is closed: every edge of its triangles shared by two (its open edges none),
/// before and after it is simplified to the near and mid levels' targets.
#[test]
fn the_welded_wood_is_closed() {
    for v in [1, 13] {
        let (_, _, m) = welded(v);
        for (name, mesh) in [("hero", m.clone()), ("near", simplify(&m, 6000, 0.02)), ("mid", simplify(&m, 1000, 0.1))] {
            let mut edges: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
            for t in mesh.indices.chunks_exact(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((a.min(b), a.max(b))).or_default() += 1;
                }
            }
            let open = edges.values().filter(|n| **n == 1).count();
            assert_eq!(open, 0, "v{v} {name}: {open} open edges of {}", edges.len());
        }
    }
}

/// The weld covers the wood and holds its shape: every limb's axis inside the surface, and the
/// surface on the field's zero (within a cell); the shoots' feet inside it (they leave through
/// its surface), and its normals out of it.
#[test]
fn the_welded_wood_covers_every_limb_and_holds_the_shoots() {
    for v in [1, 6, 13] {
        let (h, f, m) = welded(v);
        for (i, limb) in h.wood.iter().enumerate() {
            for (k, p) in limb.pts.iter().enumerate() {
                if p[1] < 0.0 {
                    continue;
                }
                assert!(f.sdf(*p) < -0.3 * limb.radii[k], "v{v} limb {i}: its axis outside the weld at {p:?}");
            }
        }
        // (above the flat cut under the ground, whose crease no cell's vertex sits on)
        let off: Vec<f64> = m.positions.iter().filter(|p| p[1] as f64 > super::weld3::FOOT_M + 2.0 * CELL_M).map(|p| f.sdf([p[0] as f64, p[1] as f64, p[2] as f64]).abs()).collect();
        let worst = off.iter().copied().fold(0.0, f64::max);
        let far = off.iter().filter(|d| **d > 0.002).count();
        assert!(worst < 0.5 * CELL_M && far * 1000 < off.len(), "v{v}: the surface up to {:.1} mm off the field, {far} of {} vertices past 2 mm", worst * 1000.0, off.len());
        for (i, s) in h.shoots.iter().enumerate().filter(|(_, s)| s.parent.is_none()) {
            assert!(f.sdf(s.pts[0]) < 0.0, "v{v} shoot {i}: its foot outside the welded wood");
        }
        // the normals point out: a step along one leaves the solid
        let out = m.positions.iter().zip(&m.normals).filter(|(p, n)| f.sdf([(p[0] + 0.005 * n[0]) as f64, (p[1] + 0.005 * n[1]) as f64, (p[2] + 0.005 * n[2]) as f64]) > 0.0).count();
        assert!(out as f64 > 0.99 * m.positions.len() as f64, "v{v}: {out} of {} normals out", m.positions.len());
    }
}

/// `cargo test --release -p eo-props --lib arbor::tests_arbor3::weld_probe -- --ignored --nocapture`
#[test]
#[ignore]
fn weld_probe() {
    for v in [1, 6, 13] {
        let t = std::time::Instant::now();
        let (h, _, m) = welded(v);
        let dt = t.elapsed();
        let t2 = std::time::Instant::now();
        let near = simplify(&m, 6000, 0.02);
        let mid = simplify(&m, 1000, 0.1);
        eprintln!("v{v}: {} limbs, {} knuckles -> weld {} tris in {:.0} ms; near {} tris, mid {} tris in {:.0} ms", h.wood.len(), h.knuckles.len(), m.triangles(), dt.as_secs_f64() * 1e3, near.triangles(), mid.triangles(), t2.elapsed().as_secs_f64() * 1e3);
        let f = Field::new(&h);
        let mut bad: Vec<(f64, [f32; 3])> = m.positions.iter().map(|p| (f.sdf([p[0] as f64, p[1] as f64, p[2] as f64]), *p)).filter(|x| x.0.abs() > 0.002).collect();
        bad.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        for (d, p) in bad.iter().take(6) {
            let kn = h.knuckles.iter().map(|k| super::grow3::knuckle_depth(k, [p[0] as f64, p[1] as f64, p[2] as f64])).fold(f64::INFINITY, f64::min);
            eprintln!("   off {:.1} mm at {:?} (nearest knuckle depth {kn:.2}; fork y {:.2})", d * 1000.0, p, h.fork[1]);
        }
    }
}

/// `EO_HERO3_OBJ=/dir cargo test --release -p eo-props --lib arbor::tests_arbor3::dump_weld3 -- --ignored`
/// The welded wood at its levels as OBJ (y up) for the hero scene.
#[test]
#[ignore]
fn dump_weld3() {
    let dir = std::path::PathBuf::from(std::env::var("EO_HERO3_OBJ").expect("EO_HERO3_OBJ"));
    std::fs::create_dir_all(&dir).unwrap();
    let v: usize = std::env::var("EO_HERO3_VARIANT").ok().and_then(|s| s.parse().ok()).unwrap_or(13);
    let (_, _, m) = welded(v);
    for (name, mesh) in [("hero", simplify(&m, 30000, 0.004)), ("near", simplify(&m, 6000, 0.02)), ("mid", simplify(&m, 1000, 0.1))] {
        let mut s = String::new();
        for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
            s += &format!("v {} {} {}\nvn {} {} {}\n", p[0], p[1], p[2], n[0], n[1], n[2]);
        }
        for t in mesh.indices.chunks_exact(3) {
            s += &format!("f {0}//{0} {1}//{1} {2}//{2}\n", t[0] + 1, t[1] + 1, t[2] + 1);
        }
        std::fs::write(dir.join(format!("wood-v{v}-{name}.obj")), s).unwrap();
        eprintln!("wood-v{v}-{name}.obj: {} tris", mesh.triangles());
    }
}

/// The hero level's data: every pollarded pool variant built, its wood inside the hero budget,
/// one leaf instance per grown leaf, its shoots' tubes open only at their feet (inside their
/// knuckles or wands), and the cook's file read back as it was written.
#[test]
fn the_hero_level_is_built_and_cooked_whole() {
    use super::hero3::{HERO_WOOD_TRIS, SHOOT_SIDES, build, decode, encode, hero_variants};
    let vs = hero_variants();
    assert!(vs.len() >= 4 && vs.iter().all(|&v| super::grow2::plan(super::Taxon::LondonPlane, v).regime == super::grow2::Regime::Pollard), "{vs:?}");
    let f = build(vs[vs.len() - 1], Season::May);
    let h = grow_pollard(f.variant, Season::May);
    assert_eq!(f.leaves.len(), h.leaves.len());
    assert!(f.wood.triangles() <= HERO_WOOD_TRIS && f.wood.triangles() > HERO_WOOD_TRIS / 2, "{} wood triangles", f.wood.triangles());
    let mut edges: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
    for t in f.shoots.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    let open = edges.values().filter(|n| **n == 1).count();
    assert_eq!(open, h.shoots.len() * SHOOT_SIDES, "the shoots' tubes open but at their feet");
    let back = decode(&encode(std::slice::from_ref(&f))).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].leaves, f.leaves);
    assert_eq!(back[0].wood.positions, f.wood.positions);
    assert_eq!(back[0].shoots.indices, f.shoots.indices);
}

/// (`--grown-trees`) The drawn hero level: every leaf a mesh of its own whose painted stalk's foot
/// is drawn on its shoot's drawn bark (V0's attachment check, `arbor_attach::check`, on the mesh
/// the renderer draws: no stalk more than 5 mm from drawn wood), its blade at its grown width,
/// its texture inside its tile and its faces toward its upper side.
#[test]
fn the_drawn_hero_leaves_hang_on_the_drawn_wood() {
    use super::hero3::{build_with, draw, hero_variants, leaf_maps, tile_coverage};
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let png = std::fs::read(repo.join("public/assets/vegetation/arbor/leaves/london-plane-leaves-albedo.png")).unwrap();
    let mut dec = png::Decoder::new(std::io::Cursor::new(png));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut r = dec.read_info().unwrap();
    let mut buf = vec![0u8; r.output_buffer_size().unwrap()];
    let info = r.next_frame(&mut buf).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    let tile = info.width as usize / 2;
    let probe = leaf_maps([0.5; 4]).unwrap();
    let cover: [f64; 4] = std::array::from_fn(|k| tile_coverage(&buf, info.width as usize, probe[k].tile, tile));
    assert!(cover.iter().all(|c| (0.1..0.6).contains(c)), "{cover:?}");
    let maps = leaf_maps(cover).unwrap();
    let vs = hero_variants();
    for (v, look) in [(vs[0], PlaneLook::default()), (vs[vs.len() - 1], PlaneLook::default()), (vs[vs.len() - 1], LOOK)] {
        let f = build_with(v, Season::May, look);
        let d = draw(&f, &maps, 1.0);
        assert_eq!(d.leaves, f.leaves.len());
        let rep = crate::arbor_attach::check(&d.mesh, None);
        assert_eq!(rep.cards.len(), f.leaves.len(), "v{v}: one connected leaf mesh a leaf");
        let g = rep.gaps();
        eprintln!(
            "v{v}: {} leaves, {} wood triangles; stalk gap p50 {:.2} mm, p90 {:.2} mm, worst {:.2} mm, {} inside the wood",
            g.len(),
            rep.wood_triangles,
            g[g.len() / 2] * 1000.0,
            g[g.len() * 9 / 10] * 1000.0,
            rep.worst_m() * 1000.0,
            rep.inside()
        );
        assert_eq!(rep.over(crate::arbor_attach::MAX_GAP_M), 0, "v{v}: {} stalks over 5 mm, worst {:.1} mm", rep.over(crate::arbor_attach::MAX_GAP_M), rep.worst_m() * 1000.0);
        assert!(d.mesh.uvs.iter().all(|uv| uv.iter().all(|x| (0.0..=1.0).contains(x))));
        // each leaf's blade drawn at its grown width: its base row's two edges
        for (i, l) in f.leaves.iter().enumerate().step_by(97) {
            let first = d.mesh.positions.len() - (f.leaves.len() - i) * 14;
            let (a, b) = (d.mesh.positions[first + 2], d.mesh.positions[first + 5]);
            let w = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
            let want = l.width * (1.0 / maps[l.map as usize].blade_w as f32);
            assert!((w - want).abs() < 0.02 * want + (l.fold.abs() * want), "v{v} leaf {i}: base row {w} m across, its tile {want} m");
        }
    }
}

/// (`--plane-look`) off, the tree is `grow_pollard`'s; on, the same skeleton and leaf count with
/// the blades at their cited length, falling toward the tips.
#[test]
fn plane_look_keeps_the_skeleton_and_sizes_leaves_by_length() {
    let aspect = leaf_aspect();
    for v in [1, 9] {
        let (a, b) = (grow_pollard(v, Season::May), grow_pollard_with(v, Season::May, PlaneLook::default()));
        assert!(!a.look && a.stubs.len() == b.stubs.len() && a.leaves.iter().zip(&b.leaves).all(|(x, y)| x.foot == y.foot && x.width == y.width && x.tint == y.tint));
        let h = grow_pollard_with(v, Season::May, LOOK);
        assert!(h.look);
        assert_eq!((h.wood.len(), h.shoots.len(), h.leaves.len()), (a.wood.len(), a.shoots.len(), a.leaves.len()));
        assert!(h.wood.iter().zip(&a.wood).all(|(x, y)| x.pts == y.pts), "the limbs as they were");
        let (mut low, mut tip) = (vec![], vec![]);
        for l in &h.leaves {
            let long = l.width / aspect[l.map as usize];
            assert!(long <= LEAF_LEN_M.1 + 1e-9 && l.width <= 0.26, "v{v}: a blade {long:.3} m long, {:.3} wide", l.width);
            let s = &h.shoots[l.shoot];
            let total = *s.arc.last().unwrap();
            let f = s.arc[l.node] / total;
            // (the growing point's small leaves sit within 3 cm of the tip)
            if total - s.arc[l.node] > 0.035 {
                if f < 0.4 {
                    assert!(long >= LEAF_LEN_M.0 - 1e-9, "v{v}: a lower blade {long:.3} m long");
                    low.push(long);
                } else if f > 0.8 {
                    tip.push(long);
                }
            }
        }
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        assert!(mean(&tip) < 0.8 * mean(&low), "v{v}: {:.3} m at the tips, {:.3} m below", mean(&tip), mean(&low));
    }
}

/// (`--plane-look`) burled knuckles, shoots ending more upright, and leaf hues spread about the
/// measured deviation, each shoot with its own.
#[test]
fn plane_look_burls_turns_shoots_up_and_varies_hue() {
    let (a, b) = (grow_pollard(9, Season::May), grow_pollard_with(9, Season::May, LOOK));
    assert!(b.stubs.len() >= a.stubs.len() + 8 * b.knuckles.len(), "{} stubs, {} before", b.stubs.len(), a.stubs.len());
    let up = |h: &Hero| h.shoots.iter().map(|s| super::skeleton::norm(super::skeleton::sub(s.pts[s.pts.len() - 1], s.pts[s.pts.len() - 2]))[1]).sum::<f64>() / h.shoots.len() as f64;
    assert!(up(&b) > up(&a) + 0.03, "shoot tips up {:.2}, {:.2} before", up(&b), up(&a));
    let sd = |x: &[f64]| {
        let m = x.iter().sum::<f64>() / x.len() as f64;
        (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    };
    let turns: Vec<f64> = b.leaves.iter().map(|l| l.tint[0]).collect();
    let want = LEAF_HUE_SD * 2f64.sqrt();
    assert!((sd(&turns) - want).abs() < 0.15 * want, "leaf hue deviation {:.3} rad, {want:.3} measured", sd(&turns));
    let means: Vec<f64> = (0..b.shoots.len()).map(|i| {
        let t: Vec<f64> = b.leaves.iter().filter(|l| l.shoot == i).map(|l| l.tint[0]).collect();
        t.iter().sum::<f64>() / t.len().max(1) as f64
    }).collect();
    assert!(sd(&means) > 0.7 * LEAF_HUE_SD, "the shoots' hues {:.3} rad apart", sd(&means));
}

/// (`--plane-look`) a turned hue: no turn leaves a colour as it is, a turn moves red against green.
#[test]
fn a_hue_turn_keeps_a_colour_at_zero_and_yellows_it_below() {
    use super::hero3::hue_turn;
    let leaf = [0.078, 0.114, 0.040];
    assert!(hue_turn(leaf, 0.0).iter().all(|r| (r - 1.0).abs() < 1e-6));
    let y = hue_turn(leaf, -LEAF_HUE_SD);
    assert!(y[0] / y[1] > 1.02, "{y:?}");
}

/// (`--plane-look`) the hero level: its burled wood closed and inside the budget, and its cook read
/// back as the look's; the default cook's bytes start as before.
#[test]
fn the_plane_look_level_is_built_within_budget_and_cooked_as_its_own() {
    use super::hero3::{HERO_WOOD_TRIS, build_with, decode, encode, hero_variants};
    let vs = hero_variants();
    let f = build_with(vs[vs.len() - 1], Season::May, LOOK);
    assert!(f.look && f.wood.triangles() <= HERO_WOOD_TRIS, "{} wood triangles", f.wood.triangles());
    let mut edges: std::collections::HashMap<(u32, u32), i32> = std::collections::HashMap::new();
    for t in f.wood.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *edges.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    assert_eq!(edges.values().filter(|n| **n == 1).count(), 0, "the burled wood open");
    let bytes = encode(std::slice::from_ref(&f));
    assert_eq!(&bytes[..8], b"EOARBORL");
    let back = decode(&bytes).unwrap();
    assert!(back[0].look && back[0].leaves == f.leaves);
    let mut plain = f.clone();
    plain.look = false;
    assert_eq!(&encode(std::slice::from_ref(&plain))[..8], b"EOARBOR3");
}

/// A fingerprint of everything a grown tree holds (FNV-1a over its debug text).
fn print_of(parts: &str) -> u64 {
    parts.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// (`--plane-look` off) The default trees are what they were before the switch: their fingerprints
/// were taken from the grower as it stood at ff4bf0bf9.
#[test]
fn the_default_tree_is_the_one_before_the_plane_look() {
    for (v, was) in [(1, 0x1adf_7190_65e6_3e68u64), (9, 0x1ef3_741b_ac79_0714)] {
        let h = grow_pollard(v, Season::May);
        let new = print_of(&format!("{:?}{:?}{:?}{:?}{:?}", h.wood, h.knuckles, h.stubs, h.shoots, h.leaves));
        assert_eq!(new, was, "v{v}: {new:#018x}");
    }
}
