//! A skeleton as meshes, three levels (`form::ArborForm`: an `EzMesh`, so the
//! renderer's tree path takes them as it takes the ez forms: part 0 wood, 1
//! leaf, UVs y-up, and its side channels).
//!
//! Wood: each branch a tube on parallel-transported frames, its sides by
//! level and radius; the bark from the vegetation atlas's bark cell, one turn
//! round the tube, `BARK_PERIOD_M` up it (a ring is split where the texture
//! wraps); its colour the species' tint (darker at the foot, the plane's and
//! the gum's mottle, the Brisbane box's fibrous base). A trunk from the
//! ground flares toward its foot (`flare`) and splits there into buttress
//! lobes, and runs on `ROOT_DEPTH_M` under its foot, so it meets a sloping
//! sidewalk without a gap.
//!
//! Leaves: `card_geo::leaves`, in the triangles the level's budget
//! (`budget.rs`) leaves them after the wood.

use super::budget::{self, SizeClass};
use super::card_geo::{self, Crown};
use super::cards::Cards;
use super::cook::CookFlags;
use super::form::{ArborForm, FormOut, LEVELS, Level};
use super::hero::{Habit, Taxon, species};
use super::skeleton::{Branch, V3, add, cross, dot, grow, len, mul, norm, perpendicular, sub};
use super::trunk_params::{TrunkParams, trunk};
use crate::eztree::{EzData, EzUserData};
use anyhow::Result;

/// The bark's period up a branch (m).
const BARK_PERIOD_M: f64 = 1.2;
/// Sides of a branch's tube at a level (0: not drawn). `squeeze` 0.. thins the wood when a
/// level's wood is over its share of the budget (`budget::LevelBudget::wood_fits`): twigs go first, then the
/// branches' sides, then the thin branches.
fn sides(b: &Branch, level: Level, squeeze: u32, leader: bool) -> u32 {
    let r = b.radii[0];
    match level {
        Level::Near => match b.level {
            0 => 12,
            1 => {
                if r > 0.06 { 8 } else { 6 }
            }
            2 => {
                if (squeeze >= 4 && r < 0.03) || (squeeze >= 3 && r < 0.02) {
                    0
                } else if squeeze >= 2 {
                    3
                } else if r > 0.03 {
                    5
                } else if r > 0.012 {
                    4
                } else {
                    3
                }
            }
            _ => {
                if squeeze == 0 && r > 0.006 { 3 } else { 0 }
            }
        },
        Level::Mid => match b.level {
            0 => 6,
            // (a leader's crown of many scaffold limbs, the Brisbane box's, keeps only its
            // stoutest past 70 m, where its leaves hide the rest; a pollard's or a fork's limbs
            // carry its crown)
            1 => {
                if (squeeze >= 2 && r < 0.04) || (leader && ((squeeze >= 3 && r < 0.06) || (squeeze >= 4 && r < 0.08))) {
                    0
                } else if squeeze >= 1 {
                    3
                } else {
                    4
                }
            }
            2 => {
                if squeeze == 0 && r > 0.035 { 3 } else { 0 }
            }
            _ => 0,
        },
        // past 200 m the wood under the crown is a trunk
        Level::Far => {
            if b.level == 0 { 3 + u32::from(squeeze == 0) } else { 0 }
        }
    }
}

/// Value noise in 3D, 0..1 (the bark's mottle).
fn noise3(p: V3) -> f64 {
    let h = |x: i64, y: i64, z: i64| -> f64 {
        let mut n = (x.wrapping_mul(73_856_093) ^ y.wrapping_mul(19_349_663) ^ z.wrapping_mul(83_492_791)) as u64;
        n ^= n >> 13;
        n = n.wrapping_mul(0x5bd1_e995);
        n ^= n >> 15;
        (n & 0xffff) as f64 / 65535.0
    };
    let f = [p[0].floor(), p[1].floor(), p[2].floor()];
    let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
    let s = t.map(|v| v * v * (3.0 - 2.0 * v));
    let (x, y, z) = (f[0] as i64, f[1] as i64, f[2] as i64);
    let mut acc = 0.0;
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let w = (if dx == 1 { s[0] } else { 1.0 - s[0] }) * (if dy == 1 { s[1] } else { 1.0 - s[1] }) * (if dz == 1 { s[2] } else { 1.0 - s[2] });
                acc += w * h(x + dx, y + dy, z + dz);
            }
        }
    }
    acc
}

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The bark tint at a point of the wood.
fn bark_colour(sp: &TrunkParams, p: V3, height: f64) -> [f64; 3] {
    let mut c = sp.bark;
    if let Some((low, share)) = sp.bark_low {
        let k = 1.0 - smooth(share * height - 0.4, share * height + 0.4, p[1]);
        for i in 0..3 {
            c[i] += (low[i] - c[i]) * k;
        }
    }
    if sp.mottle > 0.0 {
        let m = noise3([p[0] / 0.32, p[1] / 0.45, p[2] / 0.32]) * 0.7 + noise3([p[0] / 0.11, p[1] / 0.15, p[2] / 0.11]) * 0.3;
        let k = smooth(0.45, 0.62, m) * sp.mottle;
        for i in 0..3 {
            c[i] += (sp.mottle_tint[i] - c[i]) * k;
        }
    }
    // darker at the foot (soil splash, damp), as the ez forms' `remapBark`
    let root = 0.82 + 0.18 * (p[1].max(0.0) / 1.2).min(1.0);
    c.map(|v| v * root)
}

/// One branch as a tube into `out` (the bark atlas cell `bark`: u0, v0, u1, v1, y-up).
#[allow(clippy::too_many_arguments)]
fn tube(out: &mut FormOut, sp: &TrunkParams, b: &Branch, sides: u32, bark: [f64; 4], height: f64, flare_phase: f64, level: Level, cut_y: f64, squeeze: u32, bark_tint: f64) -> usize {
    if sides < 3 || b.pts.len() < 2 {
        return 0;
    }
    // keep every point near (every other on a thin branch once the wood is squeezed), every
    // other past it; a far trunk ends a little into the crown
    let step = if level != Level::Near || (squeeze >= 1 && b.level >= 2) || (squeeze >= 2 && b.level == 1) { 2 } else { 1 };
    let step = if squeeze >= 3 && b.level >= 2 { 3 } else { step };
    let mut keep: Vec<usize> = (0..b.pts.len()).filter(|&i| i == 0 || i + 1 == b.pts.len() || i % step == 0).collect();
    if let Some(k) = keep.iter().position(|&i| b.pts[i][1] > cut_y) {
        keep.truncate((k + 1).max(2));
    }
    let pts: Vec<V3> = keep.iter().map(|&i| b.pts[i]).collect();
    let radii: Vec<f64> = keep.iter().map(|&i| b.radii[i]).collect();
    // parallel-transported frames
    let tangent = |i: usize| -> V3 {
        let a = pts[i.saturating_sub(1)];
        let c = pts[(i + 1).min(pts.len() - 1)];
        norm(sub(c, a))
    };
    let mut frames = Vec::with_capacity(pts.len());
    let mut n = perpendicular(tangent(0));
    for i in 0..pts.len() {
        let t = tangent(i);
        n = norm(sub(n, mul(t, dot(n, t))));
        if len(n) < 0.5 {
            n = perpendicular(t);
        }
        frames.push((t, n, cross(t, n)));
    }
    // rings at each point, with an extra pair where the bark's v wraps
    struct Ring {
        p: V3,
        r: f64,
        f: usize,
        v: f64,
    }
    let mut rings = vec![];
    let mut s = 0.0;
    for i in 0..pts.len() {
        if i > 0 {
            let seg = len(sub(pts[i], pts[i - 1]));
            let (v0, v1) = (s / BARK_PERIOD_M, (s + seg) / BARK_PERIOD_M);
            let mut k = v0.floor() + 1.0;
            while k < v1 - 1e-6 {
                let u = (k * BARK_PERIOD_M - s) / seg.max(1e-9);
                let p = add(pts[i - 1], mul(sub(pts[i], pts[i - 1]), u));
                let r = radii[i - 1] + (radii[i] - radii[i - 1]) * u;
                rings.push(Ring { p, r, f: i, v: 1.0 });
                rings.push(Ring { p, r, f: i, v: 0.0 });
                k += 1.0;
            }
            s += seg;
        }
        let v = s / BARK_PERIOD_M;
        let fv = v - v.floor();
        rings.push(Ring { p: pts[i], r: radii[i], f: i, v: if fv < 1e-6 && i > 0 { 1.0 } else { fv } });
    }
    let base = out.m.positions.len() as u32;
    let per = sides + 1;
    for ring in &rings {
        let (t, n, bn) = frames[ring.f];
        let y = ring.p[1];
        for k in 0..=sides {
            let a = std::f64::consts::TAU * k as f64 / sides as f64;
            let dir = add(mul(n, a.cos()), mul(bn, a.sin()));
            let mut r = ring.r;
            if b.root {
                // the root flare and its buttress lobes, strongest at (and under) the foot
                let yy = y.max(0.0);
                let swell = (sp.flare - 1.0) * (-yy / 0.42).exp();
                let az = dir[2].atan2(dir[0]);
                let lobe = ((sp.buttress as f64 * az + flare_phase).cos()).max(0.0).powf(1.6);
                r *= 1.0 + swell + 0.35 * swell * lobe;
            }
            let p = add(ring.p, mul(dir, r));
            // the normal leans out where the tube narrows upward (the flare's slope)
            let nrm = norm(add(dir, mul(t, if b.root && y < 1.0 { 0.35 * (sp.flare - 1.0) * (-(y.max(0.0)) / 0.42).exp() } else { 0.0 })));
            let u = k as f64 / sides as f64;
            let uv = [bark[0] + u * (bark[2] - bark[0]), bark[1] + ring.v * (bark[3] - bark[1])];
            out.vert(p, nrm, uv, bark_colour(sp, p, height).map(|c| c * bark_tint), 0);
        }
    }
    let mut tris = 0;
    for j in 0..rings.len() - 1 {
        // a wrap pair shares its place: no triangles between its two rings
        if (rings[j + 1].v - 0.0).abs() < 1e-9 && rings[j].v == 1.0 {
            continue;
        }
        for k in 0..sides {
            let a = base + j as u32 * per + k;
            let b2 = a + per;
            out.m.indices.extend_from_slice(&[a, a + 1, b2 + 1, a, b2 + 1, b2]);
            tris += 2;
        }
    }
    tris
}

/// (`--arbor2`) A branch's sides at a level by its girth (0: not drawn): the grown trees'
/// counterpart of `sides`, which goes by the old skeleton's levels.
pub(super) fn sides2(r: f64, level: Level, root: bool) -> u32 {
    match level {
        Level::Near => {
            if r > 0.1 {
                12
            } else if r > 0.05 {
                9
            } else if r > 0.025 {
                7
            } else if r > 0.012 {
                // (thin wood at fewer sides: the budget then reaches out to the shoots that carry
                // the leaves, `rehome`)
                4
            } else {
                3
            }
        }
        Level::Mid => {
            if r > 0.08 {
                6
            } else if r > 0.035 {
                4
            } else if r > 0.02 {
                3
            } else {
                0
            }
        }
        Level::Far => {
            if root { 4 } else { 0 }
        }
    }
}

/// (`--arbor2`) The bark's period up a branch: one turn of the bark cell round the branch, and
/// as far up it as round it (the cell's texels square on thick and thin wood alike; it was
/// `BARK_PERIOD_M` up any branch).
fn bark_period2(r: f64) -> f64 {
    // (at least 0.35 m, and 1.2 m up a shoot under 2.5 cm: its bark is not seen, and each wrap
    // costs a pair of rings the budget spends better on more shoots)
    (std::f64::consts::TAU * r).clamp(if r < THIN_R { 2.0 } else { 0.35 }, 2.0)
}

/// (`--arbor2`) A near level's shoot thin enough to be drawn as a twig: three sides from its
/// base, along its grown path within `SHOOT_TOL_M` (`keep2`), out of its parent with no collar (a collar on a
/// 5 cm twig is not seen and cost a ring).
fn is_twig(b: &Branch, level: Level) -> bool {
    level == Level::Near && b.parent.is_some() && sides2(b.radii[0], level, false) == 3
}

/// (`--arbor2`) Under this radius (m) a branch is a shoot: fewer sides, longer segments and its
/// bark stretched (`sides2`, `keep2`, `bark_period2`).
const THIN_R: f64 = 0.025;
/// (`--arbor2`) How far a shoot's drawn axis may run off the path it grew (m, and a share of the
/// run between its kept points): its leaves hang along that path.
pub(super) const SHOOT_TOL_M: f64 = 0.05;
pub(super) const SHOOT_TOL_K: f64 = 0.02;
/// (`--arbor2`) The longest straight run a shoot is drawn in (m).
pub(super) const SHOOT_RUN_M: f64 = 1.0;
/// (`--arbor2`) The thinnest the near level draws wood (m of radius): a shoot's 3 mm tip is under
/// a pixel across at 5-10 m and broke into dashes in game (fix3's fork view); at 5 mm it holds a
/// line, and the tips it thickens are mostly in their leaves.
pub(super) const NEAR_WOOD_MIN_R: f64 = 0.005;

/// (`--arbor2`) The radius a level draws a branch at where it is `r` thick.
pub(super) fn drawn_r(r: f64, level: Level) -> f64 {
    if level == Level::Near { r.max(NEAR_WOOD_MIN_R) } else { r }
}

/// (`--arbor2`) A branch's points kept at a level: its first and last, and the others where the
/// branch has run far enough for its girth or turned enough since the last one kept.
pub(super) fn keep2(b: &Branch, level: Level) -> Vec<usize> {
    let n = b.pts.len();
    if level == Level::Near && b.radii[0] < THIN_R && n > 2 {
        // a shoot: its ends and the fewest points between that keep the drawn axis within
        // `SHOOT_TOL_M` (and a share of its chord) of the path it grew (Douglas-Peucker). Drawn
        // round every turn of its growth a shoot cost five times the triangles and the budget
        // stopped short of the leaves it carries; drawn as one chord with at most one bend, long
        // shoots ran up to 6-8 m dead straight and 0.6 m off their leaves (`twig_probe`).
        let mut mark = vec![false; n];
        (mark[0], mark[n - 1]) = (true, true);
        let mut stack = vec![(0usize, n - 1)];
        while let Some((i, j)) = stack.pop() {
            if j <= i + 1 {
                continue;
            }
            let (a, z) = (b.pts[i], b.pts[j]);
            let c = sub(z, a);
            let cl = dot(c, c).max(1e-12);
            let off = |p: V3| {
                let w = sub(p, a);
                len(sub(w, mul(c, (dot(w, c) / cl).clamp(0.0, 1.0))))
            };
            let (far, d) = (i + 1..j).map(|k| (k, off(b.pts[k]))).fold((i, 0.0), |m, x| if x.1 > m.1 { x } else { m });
            // past `SHOOT_RUN_M` a run splits however straight (at its middle, if no point is
            // off it): a wand's slow arch is under the tolerance and drew as a rod
            let split = if d > SHOOT_TOL_M + SHOOT_TOL_K * cl.sqrt() {
                Some(far)
            } else if cl.sqrt() > SHOOT_RUN_M {
                Some((i + j) / 2)
            } else {
                None
            };
            if let Some(k) = split {
                mark[k] = true;
                stack.push((i, k));
                stack.push((k, j));
            }
        }
        return (0..n).filter(|&k| mark[k]).collect();
    }
    let mut keep = vec![0];
    let (mut run, mut turn) = (0.0, 0.0);
    let k = if level == Level::Near { 1.0 } else { 2.2 };
    for i in 1..n - 1 {
        let d0 = norm(sub(b.pts[i], b.pts[i - 1]));
        let d1 = norm(sub(b.pts[i + 1], b.pts[i]));
        run += len(sub(b.pts[i], b.pts[i - 1]));
        turn += dot(d0, d1).clamp(-1.0, 1.0).acos();
        let thin = b.radii[i] < THIN_R;
        let seg = if thin { 0.45 } else { (6.0 * b.radii[i]).clamp(0.2, 0.7) } * k;
        if run >= seg || turn > if thin { 0.4 } else { 0.21 } * k {
            keep.push(i);
            run = 0.0;
            turn = 0.0;
        }
    }
    keep.push(n - 1);
    keep
}

/// (`--arbor2`) A grown tree's wood: each branch a tube, the thickest first until the level's
/// wood budget (`limit` triangles) is spent, a branch only with its parent. A branch carries on
/// through its thickest child (`grow2::chains`), so the trunk runs on into its leading limb. A
/// child starts on its parent's axis, inside it, at its own girth, and leaves through a collar:
/// a ring where its axis comes out of the parent, a third wider than the branch and drawn out
/// along the parent as far as the angle it leaves at stretches the meeting (to 1.8 times), so the
/// two read as grown together and not one pushed through the other. Every tip closes on a point.
/// The trunk flares and splits into buttresses at its foot, as `tube` draws it. The bark goes
/// once round a branch and as far up it (`bark_period2`), carrying on from the parent's at the
/// fork. Returns the wood's triangles.
#[allow(clippy::too_many_arguments)]
/// (`--arbor2`) How far past the drawn bark a re-hung card's base may hang (m): its clump's own
/// stalks bridge that (a v2 clump is 0.35-0.7 m across).
pub(super) const REHOME_REACH_M: f64 = 0.35;

/// (`--arbor2`) Where each of a grown tree's cards hangs on the wood a level draws: the drawn
/// branch, its point, and whether the card moved there (its own shoot, or that shoot's end, left
/// out); `None` for a card on no drawn wood. A card whose shoot the level leaves out hangs where
/// that shoot's first drawn parent gave rise to it; one past the drawn end of its own shoot, at
/// that end.
pub(super) fn hang_points(sk: &super::skeleton::Skeleton, sel: &Sel2) -> Vec<Option<(usize, usize, bool)>> {
    let nb = sk.branches.len();
    // where each branch leaves its parent: the parent's point nearest its first
    let mut at_parent = vec![0usize; nb];
    let leaves_parent = |i: usize| -> usize {
        let b = &sk.branches[i];
        let Some(p) = b.parent else { return 0 };
        let pb = &sk.branches[p];
        (0..pb.pts.len()).min_by(|&x, &y| len(sub(pb.pts[x], b.pts[0])).total_cmp(&len(sub(pb.pts[y], b.pts[0])))).unwrap_or(0)
    };
    let mut known = vec![false; nb];
    (0..sk.cards.len())
        .map(|i| {
            let &(b0, k0) = sk.card_on.get(i)?;
            let (mut b, mut k, mut moved) = (b0 as usize, k0 as usize, false);
            loop {
                if sel.drawn[b] {
                    let last = sel.keeps[b].last().copied().unwrap_or(0);
                    if k > last {
                        (k, moved) = (last, true);
                    }
                    break;
                }
                let p = sk.branches[b].parent?;
                if !known[b] {
                    at_parent[b] = leaves_parent(b);
                    known[b] = true;
                }
                (k, b, moved) = (at_parent[b], p, true);
            }
            Some((b, k, moved))
        })
        .collect()
}

/// (`--arbor2`) A level's cards hung on the wood it draws. A card whose shoot the level draws
/// stays where it grew. One whose shoot it leaves out (the budget draws a few hundred of a crown's
/// thousands of shoots) hangs by the drawn wood that carries it: up its shoot's parents to the
/// first one drawn, at the point the undrawn limb left it (or the drawn branch's last point), its
/// base drawn in along its own direction from there to within `REHOME_REACH_M` of that bark, its
/// turn and face kept. Left where they grew, half the cards hung 0.8-1.4 m from any drawn wood
/// (`tests_arbor2::connect_probe`): leaves in the air over bare limbs.
pub(super) fn rehome(sk: &super::skeleton::Skeleton, sel: &Sel2) -> Vec<super::foliage::Card> {
    let hung = hang_points(sk, sel);
    // Scale bark attachment reach snugly to crown size so young/compact street trees keep every
    // re-hung leaf cluster tight on drawn twigs (~0.10-0.18 m) instead of floating 0.35 m away.
    let reach = (REHOME_REACH_M * (sk.env.radius / 2.8).clamp(0.28, 0.65)).min(REHOME_REACH_M);
    let mut out = Vec::with_capacity(sk.cards.len());
    for (c, h) in sk.cards.iter().zip(&hung) {
        let Some((b, k, moved)) = *h else {
            out.push(c.clone());
            continue;
        };
        // the point `k` of branch `b` on the axis it is drawn round (its kept points: a shoot is
        // drawn along its path within a tolerance, `keep2`)
        let keep = &sel.keeps[b];
        let br = &sk.branches[b];
        let q = keep.partition_point(|&j| j <= k).clamp(1, keep.len().max(2) - 1);
        let (ka, kb) = (keep[q - 1], keep[q.min(keep.len() - 1)]);
        let arc = |x: usize, y: usize| -> f64 { (x + 1..=y).map(|j| len(sub(br.pts[j], br.pts[j - 1]))).sum() };
        let u = (arc(ka, k.clamp(ka, kb)) / arc(ka, kb).max(1e-9)).clamp(0.0, 1.0);
        let on = add(br.pts[ka], mul(sub(br.pts[kb], br.pts[ka]), u));
        if !moved {
            // on drawn wood: carried onto the drawn axis with its shoot
            out.push(super::foliage::Card { at: add(c.at, sub(on, br.pts[k])), ..c.clone() });
            continue;
        }
        let (a, r) = (on, br.radii[k]);
        let o = sub(c.at, a);
        let d = len(o);
        let at = if d > 1e-9 { add(a, mul(o, d.min(r + reach) / d)) } else { a };
        out.push(super::foliage::Card { at, ..c.clone() });
    }
    out
}

/// (`--arbor2`) The bark's v up branch `i` at each of its points (in bark periods,
/// `bark_period2`), carried on from its parent's (`parent_v`, the parent's own) where it leaves
/// it; from 0 on a root or a branch whose parent is not drawn.
fn bark_v(sk: &super::skeleton::Skeleton, i: usize, parent_v: Option<&[f64]>) -> Vec<f64> {
    let b = &sk.branches[i];
    let v0 = match (b.parent, parent_v) {
        (Some(p), Some(pv)) if !pv.is_empty() => {
            let pb = &sk.branches[p];
            let total = pb.length().max(1e-9);
            let want = b.junction * total;
            let (mut s, mut v) = (0.0, pv[0]);
            for k in 1..pb.pts.len() {
                let l = len(sub(pb.pts[k], pb.pts[k - 1]));
                if s + l >= want {
                    v = pv[k - 1] + (pv[k] - pv[k - 1]) * ((want - s) / l.max(1e-9));
                    break;
                }
                s += l;
                v = pv[k];
            }
            v
        }
        _ => 0.0,
    };
    let mut v = vec![v0];
    for k in 1..b.pts.len() {
        let l = len(sub(b.pts[k], b.pts[k - 1]));
        let r = 0.5 * (b.radii[k] + b.radii[k - 1]);
        v.push(v[k - 1] + l / bark_period2(r));
    }
    v
}

/// (`--arbor2`) Which of a grown tree's branches a level draws, and each one's kept points and
/// their sides (`wood2`'s choice, apart so the tests can follow it).
pub(super) struct Sel2 {
    pub keeps: Vec<Vec<usize>>,
    pub sides: Vec<Vec<u32>>,
    pub drawn: Vec<bool>,
    /// the wood's triangles (the tests check it against the budget)
    #[cfg_attr(not(test), allow(dead_code))]
    pub spent: f64,
}

pub(super) fn select2(sk: &super::skeleton::Skeleton, level: Level, limit: f64) -> Sel2 {
    let nb = sk.branches.len();
    let cut_y = if level == Level::Far { sk.env.y0 + 0.5 } else { f64::INFINITY };
    // each branch's kept points and their sides by the girth there (never more than the point
    // before: a branch steps down 12, 9, 7, 5, 4, 3 as it thins), cut where it would take fewer
    // than 3 or rises past the far level's cut
    let mut keeps: Vec<Vec<usize>> = vec![];
    let mut kept_sides: Vec<Vec<u32>> = vec![];
    for b in &sk.branches {
        let mut keep = keep2(b, level);
        if let Some(k) = keep.iter().position(|&j| b.pts[j][1] > cut_y) {
            keep.truncate((k + 1).max(2));
        }
        let mut sides = vec![];
        let mut prev = u32::MAX;
        for (q, &j) in keep.iter().enumerate() {
            let s = sides2(b.radii[j], level, b.root).min(prev);
            if s < 3 {
                keep.truncate(q);
                break;
            }
            sides.push(s);
            prev = s;
        }
        keeps.push(keep);
        kept_sides.push(sides);
    }
    let twig = |i: usize| is_twig(&sk.branches[i], level);
    // the bark's v up each drawn branch, as `wood2` lays it (a branch's cost is known once its
    // parent is drawn: both choices draw a branch only with its parent)
    let mut vs: Vec<Vec<f64>> = vec![vec![]; nb];
    // each segment at its sides, once more for each time the bark's v passes a whole period in it
    // (`wood2`'s wrap pair), the collar and the tip's cap: the triangles `wood2` draws. (Each
    // segment was charged a wrap or more, rounded up: a shoot drawn in 1 m runs was charged 12
    // triangles a run for 9.)
    let cost_of = |i: usize, vs: &[Vec<f64>]| -> f64 {
        let b = &sk.branches[i];
        let (k, sd) = (&keeps[i], &kept_sides[i]);
        let v = bark_v(sk, i, b.parent.map(|p| vs[p].as_slice()));
        let mut cost = 0.0;
        for q in 1..k.len() {
            let (va, vb) = (v[k[q - 1]], v[k[q]]);
            let mut wraps = 0.0;
            let mut w = va.floor() + 1.0;
            while w < vb - 1e-9 {
                wraps += 1.0;
                w += 1.0;
            }
            cost += 2.0 * sd[q] as f64 * (1.0 + wraps);
        }
        if b.parent.is_some() && !twig(i) {
            cost += 2.0 * sd[0] as f64;
        }
        cost + *sd.last().unwrap_or(&0) as f64
    };
    let mut drawn = vec![false; nb];
    let mut spent = 0.0;
    if level == Level::Near && sk.card_on.len() == sk.cards.len() && !sk.cards.is_empty() {
        // (the near level, whose cards hang on its wood: `rehome`) the branch that brings the
        // leaves nearest home for its triangles first: a branch's worth is how far the cards it
        // carries would otherwise hang from the drawn wood (from where it leaves its parent) less
        // how far they hang once it is drawn (from where its own children leave it), so the
        // budget reaches out to the shoots that carry the leaves rather than thickening the
        // middle of the crown (thickest first, a large crown's cards hung 1-2 m in from where
        // they grew). A branch only with its parent.
        let mut reach = vec![0.0f64; nb]; // S: the cards a branch carries, measured from where it leaves its parent
        for (c, &(b0, _)) in sk.cards.iter().zip(&sk.card_on) {
            let mut h = b0 as usize;
            loop {
                reach[h] += len(sub(c.at, sk.branches[h].pts[0]));
                match sk.branches[h].parent {
                    Some(p) => h = p,
                    None => break,
                }
            }
        }
        let mut kids_reach = vec![0.0f64; nb];
        let mut kids: Vec<Vec<usize>> = vec![vec![]; nb];
        for (i, b) in sk.branches.iter().enumerate() {
            if let Some(p) = b.parent {
                kids_reach[p] += reach[i];
                kids[p].push(i);
            }
        }
        #[derive(PartialEq)]
        struct Cand(f64, usize);
        impl Eq for Cand {}
        impl PartialOrd for Cand {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Cand {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                self.0.total_cmp(&o.0).then(o.1.cmp(&self.1))
            }
        }
        let mut heap = std::collections::BinaryHeap::new();
        let push = |heap: &mut std::collections::BinaryHeap<Cand>, i: usize, vs: &[Vec<f64>]| {
            if keeps[i].len() >= 2 {
                let worth = (reach[i] - kids_reach[i]).max(0.0) + 1e-9 * sk.branches[i].radii[0];
                heap.push(Cand(worth / cost_of(i, vs).max(1.0), i));
            }
        };
        for (i, b) in sk.branches.iter().enumerate() {
            if b.root && keeps[i].len() >= 2 {
                drawn[i] = true;
                spent += cost_of(i, &vs);
                vs[i] = bark_v(sk, i, None);
                for &k in &kids[i] {
                    push(&mut heap, k, &vs);
                }
            }
        }
        while let Some(Cand(_, i)) = heap.pop() {
            let cost = cost_of(i, &vs);
            if spent + cost > limit {
                continue;
            }
            drawn[i] = true;
            spent += cost;
            vs[i] = bark_v(sk, i, sk.branches[i].parent.map(|p| vs[p].as_slice()));
            for &k in &kids[i] {
                push(&mut heap, k, &vs);
            }
        }
    } else {
        // the thickest first; a branch only with its parent
        let mut order: Vec<usize> = (0..nb).collect();
        order.sort_by(|&a, &b| sk.branches[b].radii[0].total_cmp(&sk.branches[a].radii[0]).then(a.cmp(&b)));
        for &i in &order {
            let b = &sk.branches[i];
            if keeps[i].len() < 2 || b.parent.is_some_and(|p| !drawn[p]) {
                continue;
            }
            let cost = cost_of(i, &vs);
            if !b.root && spent + cost > limit {
                continue;
            }
            drawn[i] = true;
            spent += cost;
            vs[i] = bark_v(sk, i, b.parent.map(|p| vs[p].as_slice()));
        }
    }
    Sel2 { keeps, sides: kept_sides, drawn, spent }
}

fn wood2(out: &mut FormOut, sk: &super::skeleton::Skeleton, sp: &TrunkParams, bark: [f64; 4], height: f64, flare_phase: f64, level: Level, sel: &Sel2) -> usize {
    let nb = sk.branches.len();
    let Sel2 { keeps, sides: kept_sides, drawn, .. } = sel;
    let (keeps, kept_sides, drawn) = (keeps.as_slice(), kept_sides.as_slice(), drawn.as_slice());
    // the bark's v up each drawn branch (in bark periods), from its parent's at the fork (a parent
    // comes before its children)
    let mut v_at: Vec<Vec<f64>> = vec![vec![]; nb];
    for i in 0..nb {
        if drawn[i] {
            v_at[i] = bark_v(sk, i, sk.branches[i].parent.map(|p| v_at[p].as_slice()));
        }
    }
    let mut tris = 0;
    for i in 0..nb {
        if !drawn[i] {
            continue;
        }
        let b = &sk.branches[i];
        let (keep, ksides) = (&keeps[i], &kept_sides[i]);
        // the rings: centre, radius, frame tangent, v, collar stretch along the parent, sides
        struct Ring {
            p: V3,
            r: f64,
            t: V3,
            v: f64,
            stretch: Option<(V3, f64)>,
            n: u32,
        }
        let tangent = |j: usize| -> V3 {
            let a = b.pts[j.saturating_sub(1)];
            let c = b.pts[(j + 1).min(b.pts.len() - 1)];
            norm(sub(c, a))
        };
        let mut rings: Vec<Ring> = vec![];
        let mut skip_to = 0.0;
        if let Some(p) = b.parent {
            // the branch starts on its parent's drawn axis (the parent's kept points: the axis it
            // is drawn round, which cuts the skeleton's corners), inside the parent, so no join
            // stands beside its parent
            let pb = &sk.branches[p];
            let (j0, pd, pr) = {
                let (mut best, mut at, mut dir, mut rad) = (f64::INFINITY, b.pts[0], [0.0, 1.0, 0.0], pb.radii[0]);
                for w in keeps[p].windows(2) {
                    let (a, c) = (pb.pts[w[0]], pb.pts[w[1]]);
                    let sv = sub(c, a);
                    let u = (dot(sub(b.pts[0], a), sv) / dot(sv, sv).max(1e-12)).clamp(0.0, 1.0);
                    let q = add(a, mul(sv, u));
                    let d = len(sub(b.pts[0], q));
                    if d < best {
                        (best, at, dir, rad) = (d, q, norm(sv), drawn_r(pb.radii[w[0]] + (pb.radii[w[1]] - pb.radii[w[0]]) * u, level));
                    }
                }
                (at, dir, rad)
            };
            // the collar, where the branch's axis comes out of its parent
            let t0 = norm(sub(b.pts[1.min(b.pts.len() - 1)], j0));
            let cos = dot(t0, pd).clamp(-1.0, 1.0);
            let sin = (1.0 - cos * cos).sqrt().max(0.3);
            let exit = (pr / sin).min(0.6 * b.length());
            let cp = add(j0, mul(t0, exit));
            let rc = drawn_r(b.radii[0], level).min(0.95 * pr);
            let m = norm(sub(pd, mul(t0, dot(pd, t0))));
            rings.push(Ring { p: j0, r: rc, t: t0, v: v_at[i][0], stretch: None, n: ksides[0] });
            if !is_twig(b, level) {
                let vc = v_at[i][0] + exit / bark_period2(rc);
                rings.push(Ring { p: cp, r: drawn_r(b.radii[0], level) * 1.33, t: t0, v: vc, stretch: Some((m, (1.0 / sin).min(1.8))), n: ksides[0] });
                skip_to = exit + 0.6 * b.radii[0];
            }
        }
        let mut s = 0.0;
        let mut last = 0;
        for (q, &j) in keep.iter().enumerate() {
            for k in last + 1..=j {
                s += len(sub(b.pts[k], b.pts[k - 1]));
            }
            last = j;
            if b.parent.is_some() && (j == 0 || s < skip_to) && q + 1 < keep.len() {
                continue;
            }
            // (the first ring after a collar keeps the collar's sides: a run never ends on the
            // collar, whose widened ring would stand open outside both tubes)
            let n = if b.parent.is_some() && rings.len() == 2 { ksides[q].max(ksides[0]) } else { ksides[q] };
            rings.push(Ring { p: b.pts[j], r: drawn_r(b.radii[j], level), t: tangent(j), v: v_at[i][j], stretch: None, n });
        }
        // the rings as drawn: where the sides step down, the ring again at the new count (the
        // runs meet at one ring: no gap); where the bark's v passes a whole period between two
        // rings, a pair of rings there, the cell's top then its foot, with no quads between them
        // (as `tube`'s wrap pair). (centre, radius, tangent, v in the cell, stretch, sides, joined
        // to the ring before)
        let mut ex: Vec<(V3, f64, V3, f64, Option<(V3, f64)>, u32, bool)> = vec![];
        for (ri, ring) in rings.iter().enumerate() {
            if ri > 0 {
                let a = &rings[ri - 1];
                if let Some(&(pp, pr2, pt, pv, _, pn, _)) = ex.last()
                    && pn != ring.n
                {
                    ex.push((pp, pr2, pt, pv, None, ring.n, false));
                }
                let mut k = a.v.floor() + 1.0;
                while k < ring.v - 1e-9 {
                    let u = (k - a.v) / (ring.v - a.v).max(1e-12);
                    let p = add(a.p, mul(sub(ring.p, a.p), u));
                    let r = a.r + (ring.r - a.r) * u;
                    let t = norm(add(mul(a.t, 1.0 - u), mul(ring.t, u)));
                    ex.push((p, r, t, 1.0, None, ring.n, true));
                    ex.push((p, r, t, 0.0, None, ring.n, false));
                    k += 1.0;
                }
            }
            let f = ring.v - ring.v.floor();
            let vv = if ri > 0 && f < 1e-9 { 1.0 } else { f };
            ex.push((ring.p, ring.r, ring.t, vv, ring.stretch, ring.n, ri > 0));
        }
        // parallel-transported frames
        let mut nrm = perpendicular(ex[0].2);
        let mut bases = Vec::with_capacity(ex.len());
        for &(rp, rr, rt, vv, stretch, n_s, _) in &ex {
            nrm = norm(sub(nrm, mul(rt, dot(nrm, rt))));
            if len(nrm) < 0.5 {
                nrm = perpendicular(rt);
            }
            let bn = cross(rt, nrm);
            bases.push(out.m.positions.len() as u32);
            for k in 0..=n_s {
                let a = std::f64::consts::TAU * k as f64 / n_s as f64;
                let dir = add(mul(nrm, a.cos()), mul(bn, a.sin()));
                let mut r = rr;
                if let Some((m, e)) = stretch {
                    let c = dot(dir, m);
                    r *= e / (e * e * (1.0 - c * c) + c * c).sqrt();
                }
                if b.root {
                    let yy = rp[1].max(0.0);
                    let swell = (sp.flare - 1.0) * (-yy / 0.42).exp();
                    let az = dir[2].atan2(dir[0]);
                    let lobe = ((sp.buttress as f64 * az + flare_phase).cos()).max(0.0).powf(1.6);
                    r *= 1.0 + swell + 0.35 * swell * lobe;
                }
                let p = add(rp, mul(dir, r));
                let u = k as f64 / n_s as f64;
                let uv = [bark[0] + u * (bark[2] - bark[0]), bark[1] + vv * (bark[3] - bark[1])];
                out.vert(p, dir, uv, bark_colour(sp, p, height).map(|c| c * sk.bark_tint), 0);
            }
        }
        for j in 1..ex.len() {
            if !ex[j].6 || ex[j].5 != ex[j - 1].5 {
                continue;
            }
            for k in 0..ex[j].5 {
                let a = bases[j - 1] + k;
                let b2 = bases[j] + k;
                out.m.indices.extend_from_slice(&[a, a + 1, b2 + 1, a, b2 + 1, b2]);
                tris += 2;
            }
        }
        // the tip closes on a point (the far trunk's cut top too)
        let lr = rings.last().unwrap();
        let apex = add(lr.p, mul(lr.t, 0.8 * lr.r));
        let ai = out.vert(apex, lr.t, [bark[0] + 0.5 * (bark[2] - bark[0]), bark[1] + 0.5 * (bark[3] - bark[1])], bark_colour(sp, apex, height).map(|c| c * sk.bark_tint), 0);
        let (lb, ln) = (*bases.last().unwrap(), ex.last().unwrap().5);
        for k in 0..ln {
            out.m.indices.extend_from_slice(&[lb + k, lb + k + 1, ai]);
            tris += 1;
        }
    }
    tris
}

/// (`--trunk-base`) Trunk-base geometry is built here, from the level's trunk allowance
/// (`budget::LevelBudget::trunk_allowance`, never the leaf room; W1-TRUNK sets this when it
/// lands): until then the switch is carried but inert (`cook::CookFlags::effective`).
pub(super) const TRUNK_BASE_LIVE: bool = false;

/// Grow a species' variant and mesh its three levels, under the cook's flags (`cook::flags`).
pub fn build_forms(taxon: Taxon, variant: usize) -> Result<Vec<ArborForm>> {
    build_forms_with(taxon, variant, &super::cook::flags())
}

/// Grow a species' variant and mesh its three levels under `flags` (effective ones:
/// `CookFlags::effective`).
pub fn build_forms_with(taxon: Taxon, variant: usize, flags: &CookFlags) -> Result<Vec<ArborForm>> {
    let sp = species(taxon);
    let tr = trunk(taxon);
    let cards = Cards::for_flags(flags)?;
    let optics = cards.of(taxon);
    let ez = EzData::get()?;
    let clearance = ez.street.min_leaf_clearance_m;
    let sk = if flags.arbor2 { super::grow2::grow(sp, variant, optics.card_m, clearance, flags.arbor_fit) } else { grow(sp, variant, optics.card_m) };
    let bark = [ez.bark.u0, ez.bark.v0, ez.bark.u1, ez.bark.v1];
    let height = sk.env.y1;
    let flare_phase = (variant as f64) * 1.3 + taxon as usize as f64 * 0.7;
    // (`--arbor-fit`) the near cards no larger than the species' true leaf
    let true_leaf = if flags.arbor_fit { super::fit::true_leaf_scale(sp, optics) } else { None };
    // the leaves' crown: its cards ranked, those under the walk's leaf clearance gone
    let crown = Crown::new(&sk, optics, sp, ez, true_leaf);
    let size = SizeClass::of_height(height);
    let mut forms = vec![];
    for level in LEVELS {
        let b = budget::level(level, size, flags);
        // the wood, thinned until it is inside its share of the budget
        let mut squeeze = 0;
        // (`--arbor2`) the wood the level draws, and at the near level its cards hung on it
        let sel = flags.arbor2.then(|| select2(&sk, level, b.wood_limit));
        let hung = sel.as_ref().filter(|_| level == Level::Near).map(|sel| super::skeleton::Skeleton {
            branches: vec![],
            cards: rehome(&sk, sel),
            env: sk.env.clone(),
            leaf_tint: sk.leaf_tint,
            bark_tint: sk.bark_tint,
            leaf_light: sk.leaf_light,
            card_on: vec![],
        });
        let hung_crown = hung.as_ref().map(|h| Crown::new(h, optics, sp, ez, true_leaf));
        let (mut out, wood) = if let Some(sel) = &sel {
            let mut out = FormOut::default();
            let wood = wood2(&mut out, &sk, tr, bark, height, flare_phase, level, sel);
            (out, wood)
        } else {
            loop {
            let mut out = FormOut::default();
            let mut wood = 0;
            for br in &sk.branches {
                let cut = if level == Level::Far { sk.env.y0 + 0.5 } else { f64::INFINITY };
                wood += tube(&mut out, tr, br, sides(br, level, squeeze, matches!(sp.habit, Habit::Leader { .. })), bark, height, flare_phase, level, cut, squeeze, sk.bark_tint);
            }
            if b.wood_fits(wood) || squeeze >= 4 {
                break (out, wood);
            }
            squeeze += 1;
            }
        };
        let wood_vertices = out.m.positions.len() as u32;
        let leaves = match (&hung, &hung_crown) {
            (Some(h), Some(c)) => card_geo::leaves(&mut out, level, b.leaf_room(wood), c, h, optics),
            _ => card_geo::leaves(&mut out, level, b.leaf_room(wood), &crown, &sk, optics),
        };
        let (n, scale, cover) = (leaves.cards, leaves.scale, leaves.cover);
        let mut m = out.m;
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut top = 0.0f64;
        let mut half = 0.0f64;
        let mut root_r = 0.0f64;
        for (q, &part) in m.positions.iter().zip(&m.part) {
            let (x, y, z) = (q[0] as f64, q[1] as f64, q[2] as f64);
            top = top.max(y);
            half = half.max(x.abs()).max(z.abs());
            if part != 0 {
                lo = [lo[0].min(x), lo[1].min(z)];
                hi = [hi[0].max(x), hi[1].max(z)];
            } else if (-0.01..0.05).contains(&y) {
                root_r = root_r.max(x.hypot(z));
            }
        }
        let leaf_tris = (m.indices.len() / 3 - wood) as u32;
        m.user = EzUserData {
            seed: super::skeleton::hash(&format!("arbor-v1:{}:{variant}", sp.key)) as u32,
            height_m: top,
            half_crown_m: half,
            trunk_radius_m: root_r,
            wood_vertex_count: wood_vertices,
            wood_triangles: wood as u32,
            leaf_triangles: leaf_tris,
            pruned_leaf_triangles: 0,
            lifted_leaf_cards: 0,
            clearance_m: clearance,
            crown_cover: cover,
            crown_leaf_scale: scale,
            crown_cover_before_rule: f64::NAN,
        };
        forms.push(ArborForm {
            taxon,
            variant,
            level,
            side: out.side,
            crown_width_m: if n > 0 { 0.5 * ((hi[0] - lo[0]) + (hi[1] - lo[1])) } else { 0.0 },
            height_m: top,
            cover,
            leaf_scale: scale,
            cards: n,
            mesh: m,
        });
    }
    Ok(forms)
}
