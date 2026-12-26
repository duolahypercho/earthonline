//! (`--full-crowns`) The shoots' own wood: every leafy shoot of a crown hangs on the limbs or on
//! another shoot, so twigs part along the branch and carry each other. Without it each shoot runs
//! straight to the nearest limb; with some 40 limb ends for 540 shoots up to 130 of them leave one
//! point, and their bare lengths show as a fan of sticks (blind review and the owner, 2026-12-24).
//!
//! The network is a minimum spanning tree that also counts the way back to the limb, the rule
//! Cuntz et al. 2010 (PLoS Comput Biol 6(8): e1000877) give for branched structures: a shoot joins
//! where its distance plus `BACK` times that way is least, and turns forward rather than back.
//!
//! Thickness is the pipe model (Shinozaki et al. 1964): a branch is as thick as the shoots it
//! carries ask, `radius = SHOOT_R * shoots^e`, with `e` solved so that the whole crown's shoots
//! give the trunk's own radius (the listed diameter). A limb is thickened to that, never thinned.
use super::*;

/// A leafy shoot's radius where its leaves begin, metres: city trees' shoots of the year are
/// 3 to 10 mm thick by species. INFERRED: one value for all.
const SHOOT_R: f32 = 0.0035;
/// What the way back along the shoots counts against the distance (Cuntz et al.: 0.2 to 0.7 for
/// open branched structures).
const BACK: f32 = 0.3;
/// The pipe model's exponent: area-preserving is 0.5; measured trees run 0.4 to 0.6.
const PIPE: (f32, f32) = (0.40, 0.60);
/// The lowest attachment (foliage.rs `attachment`).
const LOW: f32 = 4.38;

/// A shoot to hang: where its leaves begin, its end, and the way it points.
#[derive(Clone, Copy)]
pub(super) struct Shoot {
    pub joint: V,
    pub tip: V,
}

/// A shoot's wood: from its foot by a bend to the joint.
#[derive(Clone, Copy, Debug)]
pub(in crate::survey_models) struct Limb {
    pub root: V,
    pub bend: V,
    /// At the foot, and where the leaves begin.
    pub radius: [f32; 2],
}

/// What hangs a crown's shoots on its skeleton.
pub(in crate::survey_models) struct Net {
    /// Each shoot's own twig; `None` where the skeleton holds it.
    pub limbs: Vec<Option<Limb>>,
    /// The skeleton with the shoots that carry others as limbs of their own, parents first, and
    /// the radii its shoots ask for.
    pub nodes: Vec<[i16; 5]>,
}

fn length(a: V) -> f32 {
    dot(a, a).sqrt()
}

#[derive(Clone, Copy)]
enum On {
    /// A piece of the skeleton, by its end node, and how far along.
    Wood(usize, f32),
    /// A shoot, and how far along: 0 the foot, 1 the joint, over 1 among its leaves.
    Shoot(usize, f32),
}

#[derive(Clone, Copy)]
struct Best {
    cost: f32,
    at: V,
    along: V,
    /// The way back from `at` to the skeleton.
    back: f32,
    on: On,
}

/// The nearest place to `p` on a piece from `a` to `b`, and how far along it is.
fn nearest(a: V, b: V, p: V) -> (V, f32) {
    let d = sub(b, a);
    let t = (dot(sub(p, a), d) / dot(d, d).max(1e-8)).clamp(0., 1.);
    (add(a, mul(d, t)), t)
}

/// Less for a shoot that goes on the way its bearer goes: 1 straight on, 1.35 square off it, 1.7 back.
fn turn(from: V, along: V, to: V) -> f32 {
    1.35 - 0.35 * dot(unit(sub(to, from)), along)
}

/// `most`: the shoots that may become limbs of the skeleton. `scale`: the size the model is
/// drawn at, so a shoot's thickness is in metres.
pub(super) fn grow(nodes: &[[i16; 5]], shoots: &[Shoot], scale: f32, most: usize) -> Result<Net> {
    let point = |n: &[i16; 5]| mul(read(&n[1..]), 0.001);
    let n = shoots.len();
    let mut best = Vec::with_capacity(n);
    for s in shoots {
        let mut found: Option<Best> = None;
        for (end, node) in nodes.iter().enumerate().skip(1) {
            let (a, b) = (point(&nodes[node[0] as usize]), point(node));
            if a[1].max(b[1]) < LOW {
                continue;
            }
            let (mut at, mut t) = nearest(a, b, s.joint);
            if at[1] < LOW {
                t = ((LOW - a[1]) / (b[1] - a[1])).clamp(0., 1.);
                at = add(a, mul(sub(b, a), t));
            }
            let along = unit(sub(b, a));
            let cost = length(sub(s.joint, at)) * turn(at, along, s.joint);
            if found.is_none_or(|f| cost < f.cost) {
                found = Some(Best { cost, at, along, back: 0., on: On::Wood(end, t) });
            }
        }
        best.push(found.ok_or_else(|| anyhow::anyhow!("no wood over the clearance for a crown's shoots"))?);
    }
    let mut limbs = vec![Limb { root: [0.; 3], bend: [0.; 3], radius: [0.; 2] }; n];
    let mut hung = vec![On::Wood(0, 0.); n];
    let mut order = Vec::with_capacity(n);
    let mut placed = vec![false; n];
    for _ in 0..n {
        let Some(i) = (0..n).filter(|&i| !placed[i]).min_by(|&a, &b| best[a].cost.total_cmp(&best[b].cost)) else { break };
        placed[i] = true;
        order.push(i);
        let (b, s) = (best[i], shoots[i]);
        hung[i] = b.on;
        // It leaves along its bearer and arrives along its own leaves.
        let reach = length(sub(s.joint, b.at));
        let heading = unit(sub(s.tip, s.joint));
        let bend = add(
            mul(add(b.at, s.joint), 0.5),
            mul(sub(unit(add(b.along, unit(sub(s.joint, b.at)))), heading), 0.16 * reach),
        );
        limbs[i] = Limb { root: b.at, bend: inside(bend), radius: [0.; 2] };
        // what it can carry in turn: its bare wood and the inner half of its leafy part
        let pieces = [(b.at, limbs[i].bend, 0., 0.5), (limbs[i].bend, s.joint, 0.5, 0.5), (s.joint, mix(s.joint, s.tip, 0.55), 1., 0.55)];
        let mut before = b.back;
        for (from, to, start, span) in pieces {
            let (along, whole) = (unit(sub(to, from)), length(sub(to, from)));
            for (k, best) in best.iter_mut().enumerate() {
                if placed[k] {
                    continue;
                }
                let joint = shoots[k].joint;
                let (at, t) = nearest(from, to, joint);
                // a foot of its own, off the bearer's
                if start == 0. && t < 0.25 {
                    continue;
                }
                let back = before + whole * t;
                let cost = length(sub(joint, at)) * turn(at, along, joint) + BACK * back;
                if cost < best.cost {
                    *best = Best { cost, at, along, back, on: On::Shoot(i, start + span * t) };
                }
            }
            before += whole;
        }
    }
    // the shoots each carries, itself among them, from the last hung to the first
    let mut carried = vec![1u32; n];
    for &i in order.iter().rev() {
        if let On::Shoot(j, _) = hung[i] {
            carried[j] += carried[i];
        }
    }
    // The shoots that carry the most become limbs. A shoot carries less than its bearer, so a
    // limb's bearer is a limb too.
    let mut heavy: Vec<usize> = order.iter().copied().filter(|&i| carried[i] >= LIMB_SHOOTS).collect();
    heavy.sort_by_key(|&i| std::cmp::Reverse(carried[i]));
    heavy.truncate(most);
    let mut first = vec![None; n];
    let mut tree: Vec<Joint> = nodes
        .iter()
        .map(|q| Joint { at: point(q), r: q[4] as f32 * 0.001, bearer: q[0].max(0) as usize, own: true, shoots: 0 })
        .collect();
    for &i in &heavy {
        let k = tree.len();
        first[i] = Some(k);
        for (step, at) in [limbs[i].bend, shoots[i].joint, shoots[i].tip].into_iter().enumerate() {
            tree.push(Joint { at, r: 0., bearer: k + step.max(1) - 1, own: false, shoots: u32::from(step == 2) });
        }
    }
    // the piece of `tree` (by its end) and how far along it a shoot stands
    let piece = |on: On| match on {
        On::Wood(end, t) => Some((end, t)),
        On::Shoot(j, u) => first[j].map(|k| if u < 0.5 { (k, u * 2.) } else if u < 1. { (k + 1, u * 2. - 1.) } else { (k + 2, u - 1.) }),
    };
    let mut asked: Vec<(usize, f32, usize)> = Vec::new();
    for i in 0..n {
        let Some((end, t)) = piece(hung[i]) else { continue };
        match first[i] {
            Some(k) => asked.push((end, t, k)),
            None => tree[end].shoots += carried[i],
        }
    }
    // A limb leaves from a joint of its own on its bearer, or from one that is there already. A
    // limb's bearer comes before it in `heavy`, so its own foot is set before any limb leaves it.
    asked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut on = usize::MAX;
    let mut from = 0;
    for (end, _, k) in asked {
        if on != end {
            (on, from) = (end, tree[end].bearer);
        }
        let at = limbs[heavy[(k - nodes.len()) / 3]].root;
        let near = |j: usize| length(sub(tree[j].at, at)) < CLOSE_JOINT;
        tree[k].bearer = if near(from) {
            from
        } else if near(end) {
            end
        } else {
            tree.push(Joint { at, r: 0., bearer: from, own: false, shoots: 0 });
            from = tree.len() - 1;
            tree[end].bearer = from;
            from
        };
    }
    // parents first
    let mut kids = vec![Vec::new(); tree.len()];
    for (k, j) in tree.iter().enumerate().skip(1) {
        kids[j.bearer].push(k);
    }
    let mut sorted = vec![0usize];
    let mut next = 0;
    while next < sorted.len() {
        sorted.extend(&kids[sorted[next]]);
        next += 1;
    }
    ensure!(sorted.len() == tree.len(), "a crown's limbs are not one tree");
    for &k in sorted.iter().skip(1).rev() {
        let (shoots, bearer) = (tree[k].shoots, tree[k].bearer);
        tree[bearer].shoots += shoots;
    }
    let foot = SHOOT_R / scale;
    let trunk = nodes.iter().map(|q| q[4]).max().unwrap_or(1) as f32 * 0.001;
    let e = ((trunk / foot).max(1.).ln() / (n.max(2) as f32).ln()).clamp(PIPE.0, PIPE.1);
    let pipe = |shoots: u32| foot * (shoots.max(1) as f32).powf(e);
    let mut place = vec![0usize; tree.len()];
    let mut out = Vec::with_capacity(tree.len());
    for (new, &k) in sorted.iter().enumerate() {
        place[k] = new;
        let (j, bearer) = (tree[k], tree[tree[k].bearer].r);
        // Under the crown the wood keeps the listed diameter (`forms.rs` `fit_trunk`).
        let r = if k == 0 || (j.own && j.at[1] < COOK_FLOOR) { j.r } else { pipe(j.shoots).min(bearer).max(j.r) };
        tree[k].r = r;
        let [x, y, z] = j.at.map(|v| (v * 1000.).round() as i16);
        let parent = if k == 0 { -1 } else { place[j.bearer] as i16 };
        out.push([parent, x, y, z, (r * 1000.).round().clamp(1., i16::MAX as f32) as i16]);
    }
    let mut twigs: Vec<Option<Limb>> = vec![None; n];
    for &i in order.iter().filter(|&&i| first[i].is_none()) {
        let bearer = match (piece(hung[i]), hung[i]) {
            (Some((end, t)), _) => {
                let b = tree[end].r;
                let a = tree[tree[end].bearer].r.min(1.8 * b);
                a + (b - a) * t
            }
            (None, On::Shoot(j, u)) => twigs[j].map_or(foot, |l| l.radius[0] + (l.radius[1] - l.radius[0]) * u.min(1.)),
            (None, On::Wood(..)) => foot,
        };
        let r = pipe(carried[i]).min(bearer).max(0.5 * foot);
        twigs[i] = Some(Limb { radius: [r, r.min(foot)], ..limbs[i] });
    }
    Ok(Net { limbs: twigs, nodes: out })
}

/// A joint of the skeleton while limbs are added to it.
#[derive(Clone, Copy)]
struct Joint {
    at: V,
    r: f32,
    bearer: usize,
    /// A joint the generator made.
    own: bool,
    /// The shoots it carries.
    shoots: u32,
}

/// A shoot that carries at least this many, itself among them, may become a limb.
const LIMB_SHOOTS: u32 = 4;
/// Two limbs leave from one joint when nearer than this (m).
const CLOSE_JOINT: f32 = 0.05;
/// The foliage cook's lowest leaf (foliage.rs `fit`).
const COOK_FLOOR: f32 = 4.3;

impl Limb {
    /// The bare twig to a card's stem at `end`: one tapering triangle.
    pub fn blade(&self, mesh: &mut EzMesh, end: V, normal: V, bark: AtlasRect) {
        let first = mesh.positions.len() as u32;
        let arm = mul(side(normal, unit(sub(end, self.root))), self.radius[0].max(0.006));
        for (p, u, v) in [(sub(self.root, arm), 0., 0.), (add(self.root, arm), 1., 0.), (end, 0.5, 1.)] {
            vertex(mesh, p, normal, [0.57, 0.53, 0.39], 0, bark, u, v);
        }
        mesh.indices.extend([first, first + 1, first + 2]);
    }

    /// The shoot's wood to its tip: rings that turn little about the shoot, more sides on a
    /// thicker one, the bark's colour on old wood and the shoot's own on young.
    pub fn stem(&self, mesh: &mut EzMesh, s: &Shoot, normal: V, bark: AtlasRect, old: V) {
        let end = 0.0016f32.min(self.radius[1]);
        let mut rings = vec![(self.root, self.radius[0])];
        // a short or straight one needs no bend
        let (at, _) = nearest(self.root, s.joint, self.bend);
        if length(sub(at, self.bend)) > 0.01 {
            rings.push((self.bend, 0.5 * (self.radius[0] + self.radius[1])));
        }
        rings.push((s.joint, self.radius[1]));
        rings.push((s.tip, end));
        let sides = if self.radius[0] > 0.022 { 5 } else if self.radius[0] > 0.011 { 4 } else { 3 };
        let first = mesh.positions.len() as u32;
        let last = rings.len() - 1;
        for (j, &(p, r)) in rings.iter().enumerate() {
            let axis = unit(sub(rings[(j + 1).min(last)].0, rings[j.saturating_sub(1)].0));
            let arm = side(normal, axis);
            let around = cross(axis, arm);
            let age = ((r - 0.004) / 0.012).clamp(0., 1.);
            let color = mix([0.57, 0.53, 0.39], old, age);
            for k in 0..sides {
                let (sn, cs) = (std::f32::consts::TAU * k as f32 / sides as f32).sin_cos();
                let n = add(mul(arm, cs), mul(around, sn));
                vertex(mesh, add(p, mul(n, r)), n, color, 0, bark, (k as f32 + 0.5) / sides as f32, j as f32 / last as f32);
                if j > 0 {
                    let a = first + (j as u32 - 1) * sides as u32;
                    let (x, y) = (a + k as u32, a + (k as u32 + 1) % sides as u32);
                    let up = sides as u32;
                    mesh.indices.extend([x, y, x + up, y, y + up, x + up]);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "ramify_tests.rs"]
mod tests;
