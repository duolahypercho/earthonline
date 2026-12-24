//! `grow2`'s grower for a species it is handed as data, not one of the six in `hero.rs`: a
//! trunk that forks into heavy scaffold limbs which curve up and divide again, a crown of
//! rounded lobes filled by space colonization, pipe-model radii and a maintenance history.
//! It gives the wood graph and the leafy shoots, each standing on a joint of the wood;
//! scripts/vegetation/build-survey-forms.py (through the `grow_forms` example) cooks the
//! `--tree-forms` shapes from them. Every number is the caller's: nothing here names a species.

use super::grow2::{Grid, Growth, Nodes, Volume, colonize, gauss, jitter, limb, pipe_radii, smooth};
use super::skeleton::{Rng, UP, V3, add, cross, dot, hash, len, mul, norm, sub};
use serde::{Deserialize, Serialize};

/// One tree to grow. Metres and degrees; `fork` and `base` are shares of the height.
#[derive(Clone, Debug, Deserialize)]
pub struct Shape {
    /// The species (only a seed here).
    pub key: String,
    pub seed: u64,
    pub height_m: f64,
    /// Crown diameter.
    pub crown_m: f64,
    /// Trunk diameter at breast height.
    pub dbh_m: f64,
    /// The lowest leaf, as a share of the height.
    pub base: f64,
    /// "natural", "pollard", "clearance" or "sheared".
    pub regime: String,
    /// Where the trunk forks (None: one leader to the top).
    pub fork: Option<f64>,
    /// Heavy limbs.
    pub scaffolds: u32,
    /// A limb's angle from the vertical (degrees).
    pub rise_deg: [f64; 2],
    /// The chance the trunk also carries on as a leader.
    pub leader_p: f64,
    /// The crown's outline, as `ArborSpecies` uses them.
    pub widest: f64,
    pub bottom_p: f64,
    pub top_p: f64,
    /// Foliage lobes, their radius (m) and their height over their width.
    pub clumps: u32,
    pub clump_m: f64,
    pub flat: f64,
    /// How far the leaves keep to the outside of a lobe (0 all through it, 1 its surface).
    pub shell: f64,
    /// The share of the lobes that stand inside the crown, not on its outline.
    pub inner: f64,
    /// Shoots turn up, and the outer ones sag (per step).
    pub up: f64,
    pub sag: f64,
    pub lift_deg: [f64; 2],
    pub kink_m: [f64; 2],
    pub kink_deg: [f64; 2],
    /// A pollard knuckle's wands.
    pub wands: [u32; 2],
    /// Space colonization: step, reach and kill (m), and points per cubic metre of lobe.
    pub step: f64,
    pub reach: f64,
    pub kill: f64,
    pub points_per_m3: f64,
    /// A shoot's radius at its tip (m).
    pub tip_r: f64,
    /// Leafy shoots to give.
    pub shoots: u32,
}

/// One leafy shoot.
#[derive(Clone, Debug, Serialize)]
pub struct Shoot {
    /// The joint it stands on, and that joint's point.
    pub joint: usize,
    pub foot: V3,
    /// Its leaves' middle.
    pub at: V3,
    pub dir: V3,
    /// The leaves' plane's normal, across `dir`.
    pub side: V3,
}

#[derive(Clone, Debug, Serialize)]
pub struct Grown {
    /// The wood, every parent before its children (`parents[0]` is -1).
    pub joints: Vec<V3>,
    pub parents: Vec<i32>,
    pub radii: Vec<f64>,
    /// 0 trunk, 1 heavy limb, 2 branch or wand.
    pub levels: Vec<u8>,
    /// The joint each foliage lobe stands on.
    pub hubs: Vec<usize>,
    pub shoots: Vec<Shoot>,
}

struct Lobe {
    c: V3,
    r: f64,
    flat: f64,
}

impl Lobe {
    /// A point's distance from the middle in lobe radii.
    fn rho(&self, p: V3) -> f64 {
        let d = sub(p, self.c);
        len([d[0], d[1] / self.flat, d[2]]) / self.r
    }
}

fn unit_random(rng: &mut Rng) -> V3 {
    norm([gauss(rng), gauss(rng), gauss(rng)])
}

/// Walk `node` back to the trunk: the limb's own nodes, its foot first.
fn run_of(nd: &Nodes, from: usize, to: usize) -> Vec<usize> {
    let mut out = vec![to];
    while *out.last().unwrap() != from && nd.par[*out.last().unwrap()] >= 0 {
        out.push(nd.par[*out.last().unwrap()] as usize);
    }
    out.reverse();
    out
}

/// How far along `rise` and `az` from `p` the crown's shell at `share` of its radius is.
fn reach_to(vol: &Volume, p: V3, rise: f64, az: f64, share: f64, at_least: f64) -> f64 {
    let d = [rise.sin() * az.cos(), rise.cos(), rise.sin() * az.sin()];
    let mut s = at_least;
    while s < 30.0 {
        let q = add(p, mul(d, s));
        if q[1] > vol.y0 + 0.75 * (vol.y1 - vol.y0) || (q[1] >= vol.y0 && vol.rho(q) > share && vol.rho(q) < 8.0) {
            break;
        }
        if (q[0] - vol.centre[0]).hypot(q[2] - vol.centre[1]) > vol.radius * share {
            break;
        }
        s += 0.2;
    }
    s
}

/// A straight-bowed branch from `from` to `to`, `level`.
fn bridge(nd: &mut Nodes, rng: &mut Rng, step: f64, from: usize, to: V3, level: u8) -> usize {
    let start = nd.pos[from];
    let d = sub(to, start);
    let n = (len(d) / step).ceil().max(1.0) as usize;
    let bow = add(mul(d, 0.5), [0.0, 0.2 * len(d), 0.0]);
    let mut node = from;
    for i in 1..=n {
        let t = i as f64 / n as f64;
        let p = add(add(start, mul(bow, 2.0 * t * (1.0 - t))), mul(d, t * t));
        let p = if i < n { add(p, jitter(rng, 0.02)) } else { p };
        node = nd.add(p, node as i32, level);
    }
    node
}

pub fn grow(s: &Shape) -> Grown {
    let mut rng = Rng::new(hash(&format!("arbor2-shape:{}:{}", s.key, s.seed)));
    let tau = std::f64::consts::TAU;
    let (h, radius) = (s.height_m, 0.5 * s.crown_m);
    let y0 = s.base * h;
    let pollard = s.regime == "pollard";
    let sheared = s.regime == "sheared";
    let step = s.step;
    let g = Growth {
        regimes: &[],
        fork: (0.0, 0.0),
        scaffolds: (s.scaffolds, s.scaffolds),
        rise_deg: (s.rise_deg[0], s.rise_deg[1]),
        leader_p: s.leader_p,
        clumps: (s.clumps, s.clumps),
        clump_m: (s.clump_m, s.clump_m),
        up: s.up,
        sag: s.sag,
        step,
        reach: s.reach,
        kill: s.kill,
        points_per_m3: s.points_per_m3,
        tip_r: s.tip_r,
        wands: (s.wands[0], s.wands[1]),
        lift_deg: (s.lift_deg[0], s.lift_deg[1]),
        kink_m: (s.kink_m[0], s.kink_m[1]),
        kink_deg: (s.kink_deg[0], s.kink_deg[1]),
    };
    let ragged = if sheared { 0.25 } else { 1.0 };
    let az_sq = rng.range(0.0, tau);
    let vol = Volume {
        y0,
        y1: h,
        radius,
        widest: s.widest,
        bottom_p: s.bottom_p,
        top_p: s.top_p,
        lobes: std::array::from_fn(|_| (ragged * rng.range(0.02, 0.09), rng.int(2, 5) as f64, rng.range(0.0, tau))),
        lumps: std::array::from_fn(|_| (ragged * rng.range(0.02, 0.07), rng.range(2.0, 5.0), rng.range(0.0, tau), rng.range(0.0, tau))),
        centre: [rng.range(-0.05, 0.05) * radius, rng.range(-0.05, 0.05) * radius],
        squeeze: [az_sq.cos(), az_sq.sin()],
        keep: if s.regime == "clearance" { rng.range(0.6, 0.72) } else { rng.range(0.92, 1.0) },
    };

    // the trunk: a slight lean and a slow wobble, to its fork or up as a leader
    let mut nd = Nodes { pos: vec![], par: vec![], lvl: vec![] };
    let leader_only = s.fork.is_none();
    let fork_y = s.fork.map_or(0.0, |f| f * h);
    let trunk_top = if leader_only { y0 + 0.86 * (h - y0) } else { fork_y };
    let tilt = rng.range(0.0, 3.0f64).to_radians();
    let lean_az = rng.range(0.0, tau);
    let wob: [(f64, f64, f64); 2] = std::array::from_fn(|_| (rng.range(0.008, 0.025), rng.range(0.5, 1.4), rng.range(0.0, 6.3)));
    let trunk_at = |y: f64| -> V3 {
        let hh = y.max(0.0);
        let k = tilt.tan() * hh.min(fork_y.max(0.3 * h));
        let mut o = [lean_az.cos() * k, lean_az.sin() * k];
        for (a, f, ph) in wob {
            o[0] += a * ((f * hh + ph).sin() - ph.sin());
            o[1] += a * ((f * 1.3 * hh + ph).cos() - ph.cos());
        }
        [o[0], y, o[1]]
    };
    let mut ys = vec![-0.1, 0.0, 0.3, 0.7, 1.37];
    let mut y = 1.37;
    while y + 1.2 * step < trunk_top {
        y += step;
        ys.push(y);
    }
    ys.retain(|&y| y < trunk_top - 0.5 * step);
    ys.push(trunk_top);
    let mut prev = nd.add(trunk_at(ys[0]), -1, 0);
    let mut trunk = vec![prev];
    for &y in &ys[1..] {
        prev = nd.add(trunk_at(y), prev as i32, 0);
        trunk.push(prev);
    }
    let top = prev;
    let at_height = |nd: &Nodes, y: f64| -> usize {
        *trunk.iter().min_by(|&&a, &&b| (nd.pos[a][1] - y).abs().total_cmp(&(nd.pos[b][1] - y).abs())).unwrap()
    };

    // the heavy limbs
    let n_sc = s.scaffolds.max(1);
    let az0 = rng.range(0.0, tau);
    let mut knuckles = vec![];
    let around = |rng: &mut Rng, k: u32, n: u32| az0 + tau * (f64::from(k) + rng.range(-0.22, 0.22)) / f64::from(n);
    if leader_only {
        let n = (2 * n_sc).max(3);
        // no limb below breast height: the trunk is read there as one
        let lo = (y0 - 0.02 * h).max(0.18 * h).max(1.6).min(trunk_top - 0.3);
        for k in 0..n {
            let f = (f64::from(k) + 0.3) / f64::from(n);
            let start = at_height(&nd, lo + (trunk_top - 0.2 - lo).max(0.0) * f * 0.92);
            let az = az0 + 2.399_963 * f64::from(k) + rng.range(-0.3, 0.3);
            let rise = rng.range(s.rise_deg[0], s.rise_deg[1]).to_radians() * (1.0 - 0.3 * f);
            let p = nd.pos[start];
            let l = reach_to(&vol, p, rise, az, 0.62, 0.4);
            limb(&mut nd, &mut rng, &g, start, p, rise, az, l, l, 1);
        }
    } else {
        for k in 0..n_sc {
            // the first from the trunk's very top, the others staggered just under it
            let drop = if k == 0 { 0.0 } else { rng.range(0.0, 0.09) * h };
            let start = at_height(&nd, (fork_y - drop).max(0.8 * fork_y));
            let az = around(&mut rng, k, n_sc);
            let mut rise = rng.range(s.rise_deg[0], s.rise_deg[1]).to_radians();
            let p = nd.pos[start];
            if pollard {
                // short stout limbs to the knuckles the wands are cut back to
                let knuckle_y = y0 + rng.range(0.10, 0.32) * (h - y0);
                let out = radius * rng.range(0.34, 0.6);
                let up = (knuckle_y - p[1]).max(0.6);
                rise = (out / up).atan().clamp(0.1, 1.2);
                let run = up.hypot(out);
                let (end, ep, _) = limb(&mut nd, &mut rng, &g, start, p, (rise * 1.25).min(1.3), az, run * 0.95, run, 1);
                knuckles.push(end);
                let path = run_of(&nd, start, end);
                if path.len() > 3 {
                    let mid = path[path.len() / 2];
                    let mp = nd.pos[mid];
                    let side = az + if rng.f() < 0.5 { 0.9 } else { -0.9 };
                    let l = len(sub(ep, mp)).max(0.5) * rng.range(0.8, 1.05);
                    let (e2, _, _) = limb(&mut nd, &mut rng, &g, mid, mp, rise, side, l, l, 1);
                    knuckles.push(e2);
                }
                continue;
            }
            let l = reach_to(&vol, p, rise, az, 0.68, 0.8);
            let (end, _, _) = limb(&mut nd, &mut rng, &g, start, p, rise, az, l, l, 1);
            // divide, and divide again
            let path = run_of(&nd, start, end);
            for (share, turn) in [(rng.range(0.3, 0.48), 1.0), (rng.range(0.55, 0.75), -1.0)] {
                let from = path[((path.len() - 1) as f64 * share) as usize];
                let fp = nd.pos[from];
                let side = az + turn * rng.range(0.6, 1.3);
                let r2 = (rise + rng.range(-0.3, 0.25)).clamp(0.1, 1.35);
                let l2 = reach_to(&vol, fp, r2, side, 0.66, 0.4).min(l * 0.8);
                limb(&mut nd, &mut rng, &g, from, fp, r2, side, l2, l2, 1);
            }
        }
        if !pollard && rng.f() < s.leader_p {
            let to = y0 + 0.75 * (h - y0);
            let (mut p, mut node, mut d) = (nd.pos[top], top, UP);
            let mut side = 0;
            while p[1] < to {
                d = add(d, jitter(&mut rng, 0.05));
                d[1] = d[1].max(0.8);
                d = norm(d);
                p = add(p, mul(d, step));
                node = nd.add(p, node as i32, 1);
                side += 1;
                if side % 7 == 4 && p[1] < to - 0.5 {
                    let az = rng.range(0.0, tau);
                    let rise = rng.range(s.rise_deg[0], s.rise_deg[1]).to_radians().max(0.6);
                    let l = reach_to(&vol, p, rise, az, 0.6, 0.4);
                    limb(&mut nd, &mut rng, &g, node, p, rise, az, l, l, 1);
                }
            }
        }
    }

    // the lobes: round the crown's outline, evenly over its surface, and a few inside
    let mut lobes: Vec<Lobe> = vec![];
    let mut wand_nodes = vec![];
    if pollard {
        for &kn in &knuckles {
            let kp = nd.pos[kn];
            let r = s.clump_m * rng.range(0.85, 1.15);
            let out = norm([kp[0] - vol.centre[0], 0.0, kp[2] - vol.centre[1]]);
            let c = add(kp, add(mul(out, 0.35 * r), [0.0, 0.55 * r * s.flat, 0.0]));
            lobes.push(Lobe { c, r, flat: s.flat });
            for _ in 0..rng.int(s.wands[0], s.wands[1]) {
                // a summer's wands: up and out of the knuckle, arching a little
                let mut d = norm(add(add(UP, mul(out, rng.range(-0.1, 0.9))), mul(unit_random(&mut rng), 0.8)));
                d[1] = d[1].max(0.05);
                let l = r * rng.range(0.6, 1.35);
                let (mut p, mut node, mut run) = (kp, kn, 0.0);
                while run < l {
                    d = norm(add(d, add(mul(out, 0.03), [0.0, -s.sag, 0.0])));
                    p = add(p, mul(d, step));
                    node = nd.add(p, node as i32, 2);
                    wand_nodes.push(node);
                    run += step;
                }
            }
        }
    } else {
        // the outline's area by height, so the lobes stand evenly over it
        let area: Vec<f64> = (0..64)
            .map(|i| {
                let t = 0.04 + 0.9 * (f64::from(i) + 0.5) / 64.0;
                radius * vol.profile(t) + 0.12 * radius
            })
            .collect();
        let total: f64 = area.iter().sum();
        let t_at = |share: f64| {
            let mut sum = 0.0;
            for (i, a) in area.iter().enumerate() {
                if sum + a >= share * total {
                    return 0.04 + 0.9 * (i as f64 + (share * total - sum) / a) / 64.0;
                }
                sum += a;
            }
            0.94
        };
        let n_in = (f64::from(s.clumps) * s.inner).round() as u32;
        let n_out = s.clumps.saturating_sub(n_in).max(4);
        let turn = rng.range(0.0, tau);
        for i in 0..n_out + n_in + 1 {
            let outer = i < n_out;
            let apex = i == n_out + n_in;
            let r = s.clump_m * if sheared { rng.range(0.92, 1.08) } else { rng.range(0.78, 1.25) };
            let t = if apex {
                0.97
            } else if outer {
                t_at((f64::from(i) + 0.5) / f64::from(n_out))
            } else {
                rng.range(0.38, 0.75)
            };
            let az = turn + 2.399_963 * f64::from(i) + rng.range(-0.25, 0.25);
            let rim = radius * vol.profile(t);
            let dir = [az.cos(), az.sin()];
            let side = dir[0] * vol.squeeze[0] + dir[1] * vol.squeeze[1];
            let rim = rim * (1.0 - (1.0 - vol.keep) * side.max(0.0));
            let out = if apex {
                0.0
            } else if outer {
                (rim - r * if sheared { 1.0 } else { rng.range(0.65, 1.05) }).max(0.0)
            } else {
                rim * rng.range(0.15, 0.5)
            };
            let half = r * s.flat;
            let y = (y0 + t * (h - y0)).max(y0 + 0.75 * half).min(h - 0.85 * half);
            let c = [vol.centre[0] + dir[0] * out, y, vol.centre[1] + dir[1] * out];
            lobes.push(Lobe { c, r, flat: s.flat });
        }
    }

    // space colonization into the lobes, from the limbs
    if !pollard {
        let mut pts = vec![];
        for l in &lobes {
            let n = (4.19 * l.r.powi(3) * l.flat * s.points_per_m3).clamp(12.0, 400.0) as usize;
            for _ in 0..n {
                let d = unit_random(&mut rng);
                let q = rng.f().powf(1.0 / (3.0 + 6.0 * s.shell)) * l.r;
                let p = add(l.c, [d[0] * q, d[1] * q * l.flat, d[2] * q]);
                if p[1] > y0 {
                    pts.push(p);
                }
            }
        }
        let lvl = nd.lvl.clone();
        let y = nd.pos.iter().map(|p| p[1]).collect::<Vec<_>>();
        colonize(&mut nd, &pts, &g, vol.centre, radius, (y0 - 0.6).min(0.9 * fork_y), |j| lvl[j] > 0 || (leader_only && y[j] > y0));
    }

    // every lobe stands on wood: the joint nearest its middle, else a branch out to it
    let mut hubs = vec![];
    for l in &lobes {
        if pollard {
            break;
        }
        let first = usize::from(nd.lvl.len() > 1);
        let near = (first..nd.pos.len())
            .filter(|&i| nd.lvl[i] > 0 || nd.pos[i][1] > y0 || i == top)
            .min_by(|&a, &b| len(sub(nd.pos[a], l.c)).total_cmp(&len(sub(nd.pos[b], l.c))))
            .unwrap_or(top);
        let hub = if len(sub(nd.pos[near], l.c)) <= 0.45 * l.r {
            near
        } else {
            let to = add(l.c, [0.0, -0.2 * l.r * l.flat, 0.0]);
            bridge(&mut nd, &mut rng, step, near, to, 2)
        };
        hubs.push(hub);
    }

    let n = nd.pos.len();
    let mut kids: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 1..n {
        kids[nd.par[i] as usize].push(i);
    }
    smooth(&mut nd, &kids);

    // pipe-model radii, the exponent solved to the girth at breast height
    let breast = at_height(&nd, 1.37);
    let want = 0.5 * s.dbh_m;
    let (mut lo, mut hi) = (1.6, 3.6);
    for _ in 0..30 {
        let a = 0.5 * (lo + hi);
        if pipe_radii(&kids, s.tip_r, a)[breast] > want {
            lo = a;
        } else {
            hi = a;
        }
    }
    let mut r = pipe_radii(&kids, s.tip_r, 0.5 * (lo + hi));
    let k = want / r[breast];
    for (i, x) in r.iter_mut().enumerate() {
        // the trunk carries the listed girth, its excess tapering out by the fork; the rest
        // scales with it only where the model could not hold it
        if nd.lvl[i] == 0 {
            let u = ((nd.pos[i][1] - 1.37) / (trunk_top - 1.37).max(0.3)).clamp(0.0, 1.0);
            *x *= 1.0 + (k - 1.0) * (1.0 - 0.6 * u * u * (3.0 - 2.0 * u));
        } else if !(0.9..=1.1).contains(&k) {
            *x = (*x * k).max(0.6 * s.tip_r);
        }
    }
    // the heavy limbs are of like weight and stay stout: a share of the trunk under the fork,
    // thinning out into the crown
    let at_fork = r[at_height(&nd, 0.9 * trunk_top)];
    let each = at_fork / f64::from(n_sc.max(2)).sqrt();
    for i in 0..n {
        if nd.lvl[i] == 1 {
            let f = ((nd.pos[i][1] - fork_y) / (h - fork_y).max(0.5)).clamp(0.0, 1.0);
            let floor = if leader_only { at_fork * 0.35 } else { each };
            r[i] = r[i].max(floor * (1.0 - 0.75 * f));
        }
    }
    for &kn in &knuckles {
        let mut j = kn;
        for depth in 0..3 {
            r[j] *= 1.2 + 0.35 * (1.0 - f64::from(depth) / 3.0);
            if nd.par[j] < 0 {
                break;
            }
            j = nd.par[j] as usize;
        }
    }
    // no joint thicker than the one it grows from
    for i in 1..n {
        r[i] = r[i].min(r[nd.par[i] as usize]);
    }

    let shoots = shoots(s, &mut rng, &nd, &vol, &lobes, &knuckles, &wand_nodes, &hubs);
    if pollard {
        hubs = knuckles;
    }
    Grown { joints: nd.pos, parents: nd.par, radii: r, levels: nd.lvl, hubs, shoots }
}

/// Leafy shoots over each lobe's outer surface, each from wood in the lobe, pointing out and up,
/// its leaves turned every way about it, so that no view sees a flat shelf.
#[allow(clippy::too_many_arguments)]
fn shoots(s: &Shape, rng: &mut Rng, nd: &Nodes, vol: &Volume, lobes: &[Lobe], knuckles: &[usize], wands: &[usize], hubs: &[usize]) -> Vec<Shoot> {
    let y0 = vol.y0;
    let cell = s.clump_m.max(0.4);
    let mut grid = Grid::new(cell);
    let wood: Vec<usize> = (1..nd.pos.len()).filter(|&i| nd.lvl[i] > 0 || nd.pos[i][1] > y0).collect();
    for &i in wands.iter().chain(if wands.is_empty() { &wood[..] } else { &[] }).chain(knuckles) {
        grid.insert(nd.pos[i], i as u32);
    }
    let area: f64 = lobes.iter().map(|l| l.r * l.r).sum();
    let mut out = vec![];
    for (li, l) in lobes.iter().enumerate() {
        let want = (f64::from(s.shoots) * l.r * l.r / area).round() as usize;
        let away = norm([l.c[0] - vol.centre[0], (l.c[1] - (y0 + 0.4 * (vol.y1 - y0))) * 1.2, l.c[2] - vol.centre[1]]);
        let (mut got, mut tries) = (0, 0);
        while got < want && tries < 8 * want {
            tries += 1;
            let u = unit_random(rng);
            // a lobe shows its outer side and its top; its underside and its back are bare
            if dot(u, away) < -0.35 || (u[1] < -0.55 && rng.f() < 0.8) {
                continue;
            }
            let depth = l.r * (1.0 - (1.0 - s.shell) * rng.f().powi(2));
            let p = add(l.c, [u[0] * depth, u[1] * depth * l.flat, u[2] * depth]);
            if p[1] < y0 || (lobes.iter().enumerate().any(|(j, o)| j != li && o.rho(p) < 0.62) && rng.f() < 0.85) {
                continue;
            }
            // from the joint nearest a point between the lobe's middle and the leaf
            let from = add(l.c, mul(sub(p, l.c), 0.35));
            let mut best = (f64::INFINITY, hubs.get(li).copied().unwrap_or(1));
            grid.around(from, |i| {
                let d = len(sub(nd.pos[i as usize], from));
                if d < best.0 {
                    best = (d, i as usize);
                }
            });
            let joint = best.1;
            let foot = nd.pos[joint];
            if len(sub(p, foot)) > 1.8 * l.r + 0.5 {
                continue;
            }
            let outward = vol.outward(p);
            let dir = norm(add(add(norm(sub(p, foot)), mul(outward, 0.45)), [0.0, 0.3 - 6.0 * s.sag, 0.0]));
            let face = add(add(mul(outward, 0.5), [0.0, 0.35, 0.0]), mul(unit_random(rng), 1.1));
            let flat = sub(face, mul(dir, dot(face, dir)));
            let side = if len(flat) > 1e-3 { norm(flat) } else { norm(cross(dir, [1.0, 0.0, 0.0])) };
            out.push(Shoot { joint, foot, at: p, dir, side });
            got += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A species no table knows, as its habit would be written.
    fn imaginary(regime: &str, fork: Option<f64>) -> Shape {
        serde_json::from_value(serde_json::json!({
            "key": "Arbor imaginaria", "seed": 3, "height_m": 9.0, "crown_m": 6.0, "dbh_m": 0.3, "base": 0.36,
            "regime": regime, "fork": fork, "scaffolds": 4, "rise_deg": [25.0, 50.0], "leader_p": 0.3,
            "widest": 0.45, "bottom_p": 2.0, "top_p": 2.0, "clumps": 16, "clump_m": 0.9, "flat": 0.8,
            "shell": 0.25, "inner": 0.18, "up": 0.1, "sag": 0.04, "lift_deg": [12.0, 28.0], "kink_m": [0.8, 1.7],
            "kink_deg": [6.0, 14.0], "wands": [14, 22], "step": 0.18, "reach": 1.4, "kill": 0.3,
            "points_per_m3": 30.0, "tip_r": 0.003, "shoots": 2200
        }))
        .unwrap()
    }

    #[test]
    fn arbor_shape_grows_a_made_up_species_on_joined_wood() {
        for (regime, fork) in [("natural", Some(0.28)), ("pollard", Some(0.28)), ("sheared", Some(0.25)), ("clearance", Some(0.3)), ("natural", None)] {
            let s = imaginary(regime, fork);
            let g = grow(&s);
            let n = g.joints.len();
            assert!(n > 20 && g.parents.len() == n && g.radii.len() == n && g.parents[0] == -1, "{regime}");
            for i in 1..n {
                let p = g.parents[i];
                assert!(p >= 0 && (p as usize) < i, "{regime}: joint {i} before its parent");
                assert!(g.radii[i] <= g.radii[p as usize] + 1e-9, "{regime}: joint {i} thickens outward");
                assert!(g.joints[i].iter().all(|x| x.is_finite()) && g.radii[i] > 0.0);
            }
            // breast height holds the diameter asked for
            let breast = (0..n).filter(|&i| g.levels[i] == 0).min_by(|&a, &b| (g.joints[a][1] - 1.37).abs().total_cmp(&(g.joints[b][1] - 1.37).abs())).unwrap();
            assert!((g.radii[breast] / (0.5 * s.dbh_m) - 1.0).abs() < 0.1, "{regime}: {}", g.radii[breast]);
            assert!(g.shoots.len() > 650, "{regime}: {} shoots", g.shoots.len());
            for t in &g.shoots {
                assert!(t.joint < n && t.foot == g.joints[t.joint], "{regime}: a shoot off the wood");
                assert!(t.at[1] >= s.base * s.height_m - 1e-9);
                assert!((len(t.dir) - 1.0).abs() < 1e-6 && (len(t.side) - 1.0).abs() < 1e-6 && dot(t.dir, t.side).abs() < 1e-6);
            }
            // the same data, the same tree
            assert_eq!(grow(&s).joints, g.joints);
        }
    }
}
