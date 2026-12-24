//! Arbor 2 (`--arbor2`, with `--arbor`; off by default, `--no-arbor2`): the street trees grown
//! the way a tree grows, so no two are alike and their wood joins up.
//!
//! Each pool variant of a species is planned (`plan`) as one tree of a size class (young,
//! established, mature: its trunk's diameter at breast height and its height and spread in
//! proportion) and one maintenance history (`Regime`): left natural and crown-raised over the
//! walk, pollarded (a candelabra of stout limbs cut back each winter to knuckles, a fist of
//! this summer's wands on each), cut back on one side for clearance, or sheared into a dense
//! dome. The placement (`super::assign_variants_sized`) gives a surveyed tree a variant of the
//! size class of its own recorded diameter.
//!
//! The tree (`grow`):
//!
//! * a trunk leaning and sweeping a little, forking into scaffold limbs that leave it at
//!   staggered heights (not one point), one of them carrying on from its top;
//! * the crown's volume: a lobed, lumpy solid of revolution, off-centre, with a few clumps of
//!   foliage and hollows between them (a limb lost or shaded out), filled by space
//!   colonization (Runions, Lane and Prusinkiewicz 2007): shoots grow toward the free
//!   attraction points within reach and use up the points they reach, so no two crowns share a
//!   branch;
//! * the wood's radii by the pipe model (a branch's cross-section feeds its children's:
//!   r^a = sum of the children's r^a, with a little secondary growth per internode), the
//!   exponent solved so the trunk at breast height is the plan's diameter; the surveyed girth's
//!   excess over the pipe model tapers out by the fork, so the trunk flows into its limbs;
//!   old scaffold limbs (a pollard's above all) kept stout;
//! * the branches as polylines (`Branch`) that each carry on through their thickest child, so
//!   the trunk continues into its leading limb and a fork is a branch leaving a branch, never a
//!   tube ending where others start (the mesh's collars and closed tips: `mesh.rs` `wood2`);
//! * the leaf-cluster cards on the thin shoots, where the leaves are.
//!
//! Python prototype and its path-traced reel: the owner's 2026-12-01 review
//! (`~/Code/earth/tree-look-1201/gen/arbor2.py`, not shipped).

use super::budget::SizeClass;
use super::foliage::Card;
use super::hero::{ArborSpecies, Taxon};
use super::skeleton::{Branch, Envelope, ROOT_DEPTH_M, Rng, Skeleton, UP, V3, add, dot, hash, len, mul, norm, perpendicular, rotate, sub};
use std::collections::HashMap;

/// A tree's maintenance history.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Regime {
    /// Left to grow, raised over the walk and the roadway.
    Natural,
    /// Cut back to the same knuckles every winter: stout limbs, a fist of wands on each.
    Pollard,
    /// Cut back hard on one side (a building, a wire).
    Clearance,
    /// Sheared into a dense dome.
    Sheared,
}

impl Regime {
    pub fn name(self) -> &'static str {
        match self {
            Regime::Natural => "natural",
            Regime::Pollard => "pollard",
            Regime::Clearance => "clearance",
            Regime::Sheared => "sheared",
        }
    }
}

/// A species' growth (the prototype's values, set by eye against the reel and the species'
/// habits in `hero.rs`).
pub(crate) struct Growth {
    /// Maintenance histories and their shares among the species' variants.
    pub regimes: &'static [(Regime, f64)],
    /// Where the trunk forks, as a share of the height (range).
    pub fork: (f64, f64),
    /// Scaffold limbs (range) and their angle from the vertical (degrees, range).
    pub scaffolds: (u32, u32),
    pub rise_deg: (f64, f64),
    /// The chance a variant keeps a central leader.
    pub leader_p: f64,
    /// Foliage clumps in the crown (range) and their size (m, range, for a 7 m crown).
    pub clumps: (u32, u32),
    pub clump_m: (f64, f64),
    /// Shoots turn up (phototropism) and the outer ones sag (their weight), per step.
    pub up: f64,
    pub sag: f64,
    /// Space colonization: the step (m), the reach of a point, the distance that uses it up,
    /// and the points per cubic metre of crown.
    pub step: f64,
    pub reach: f64,
    pub kill: f64,
    pub points_per_m3: f64,
    /// A shoot's radius at its tip (m).
    pub tip_r: f64,
    /// A pollard knuckle's wands (range). The plane's were 22-46 (fix3: up to 73 drawn shoots
    /// out of one point, a broom); San Francisco's pollards carry a fist of 10-20 a knuckle.
    pub wands: (u32, u32),
    /// A scaffold limb's course: how far it turns up over its length (degrees, range; at most
    /// 0.6 of its rise), and the steps in its heading where a year's tip was lost and a side bud
    /// took over (sympodial growth; metres apart and degrees, ranges), rounded by the smoothing.
    pub lift_deg: (f64, f64),
    pub kink_m: (f64, f64),
    pub kink_deg: (f64, f64),
}

/// A pollard wand's lean further out as it grows (rad a metre, at 30 degrees from the upright;
/// more the more it leans): the weight of its leaves on a one-summer shoot.
const WAND_ARCH: (f64, f64) = (0.10, 0.30);
/// A pollard wand's sway either way (the peak of its turn, rad a metre, over a wave of 0.9-1.7 m):
/// a few centimetres off its line, its flushes' growth, so it reads as a shoot and not a rod.
const WAND_SWAY: (f64, f64) = (0.5, 1.1);

const PLANE_REGIMES: &[(Regime, f64)] = &[(Regime::Natural, 0.45), (Regime::Pollard, 0.35), (Regime::Clearance, 0.2)];
const BROAD_REGIMES: &[(Regime, f64)] = &[(Regime::Natural, 0.75), (Regime::Clearance, 0.25)];
const FIG_REGIMES: &[(Regime, f64)] = &[(Regime::Sheared, 0.65), (Regime::Natural, 0.35)];

/// The species' growth, by taxon.
pub(crate) fn growth(t: Taxon) -> &'static Growth {
    const G: [Growth; 6] = [
        // London plane: broad, open, often pollarded in San Francisco
        Growth { regimes: PLANE_REGIMES, fork: (0.2, 0.32), scaffolds: (3, 5), rise_deg: (28.0, 58.0), leader_p: 0.35, clumps: (10, 22), clump_m: (0.6, 1.3), up: 0.10, sag: 0.12, step: 0.15, reach: 1.3, kill: 0.26, points_per_m3: 34.0, tip_r: 0.0032, wands: (10, 20), lift_deg: (14.0, 30.0), kink_m: (0.6, 1.3), kink_deg: (9.0, 20.0) },
        // water gum: a dense oval, often two stems
        Growth { regimes: BROAD_REGIMES, fork: (0.22, 0.35), scaffolds: (2, 4), rise_deg: (15.0, 35.0), leader_p: 0.5, clumps: (8, 16), clump_m: (0.5, 1.0), up: 0.14, sag: 0.04, step: 0.13, reach: 1.0, kill: 0.18, points_per_m3: 60.0, tip_r: 0.0028, wands: (16, 30), lift_deg: (10.0, 26.0), kink_m: (0.9, 1.9), kink_deg: (5.0, 12.0) },
        // NZ Christmas tree: a broad dome on a low, spreading fork
        Growth { regimes: BROAD_REGIMES, fork: (0.15, 0.28), scaffolds: (3, 6), rise_deg: (35.0, 62.0), leader_p: 0.15, clumps: (10, 20), clump_m: (0.6, 1.2), up: 0.10, sag: 0.06, step: 0.14, reach: 1.1, kill: 0.2, points_per_m3: 55.0, tip_r: 0.003, wands: (16, 30), lift_deg: (10.0, 26.0), kink_m: (0.9, 1.9), kink_deg: (5.0, 12.0) },
        // Indian laurel fig: most sheared into a dense dome
        Growth { regimes: FIG_REGIMES, fork: (0.25, 0.38), scaffolds: (3, 6), rise_deg: (30.0, 60.0), leader_p: 0.2, clumps: (10, 18), clump_m: (0.5, 0.9), up: 0.12, sag: 0.02, step: 0.12, reach: 0.9, kill: 0.14, points_per_m3: 90.0, tip_r: 0.0026, wands: (16, 30), lift_deg: (10.0, 24.0), kink_m: (0.8, 1.6), kink_deg: (6.0, 14.0) },
        // Brisbane box: an upright oval on a central leader
        Growth { regimes: BROAD_REGIMES, fork: (0.25, 0.4), scaffolds: (2, 4), rise_deg: (18.0, 40.0), leader_p: 0.8, clumps: (6, 12), clump_m: (0.7, 1.3), up: 0.16, sag: 0.03, step: 0.14, reach: 1.1, kill: 0.18, points_per_m3: 60.0, tip_r: 0.0028, wands: (16, 30), lift_deg: (10.0, 26.0), kink_m: (0.9, 1.9), kink_deg: (5.0, 12.0) },
        // southern magnolia: a dense, pointed oval on a leader
        Growth { regimes: BROAD_REGIMES, fork: (0.2, 0.3), scaffolds: (3, 5), rise_deg: (40.0, 65.0), leader_p: 0.85, clumps: (8, 16), clump_m: (0.6, 1.1), up: 0.14, sag: 0.04, step: 0.14, reach: 1.1, kill: 0.2, points_per_m3: 50.0, tip_r: 0.0035, wands: (16, 30), lift_deg: (10.0, 26.0), kink_m: (0.9, 1.9), kink_deg: (5.0, 12.0) },
    ];
    &G[t as usize]
}

/// A variant's size class by its index in the pool (5 young, 6 established, 5 mature).
pub fn size_class(variant: usize) -> SizeClass {
    match variant % super::VARIANTS {
        0..=4 => SizeClass::Small,
        5..=10 => SizeClass::Medium,
        _ => SizeClass::Large,
    }
}

/// The size class of a surveyed trunk diameter (inches at breast height).
pub fn size_class_of_dbh(dbh_in: f64) -> SizeClass {
    if dbh_in < 6.5 {
        SizeClass::Small
    } else if dbh_in < 12.0 {
        SizeClass::Medium
    } else {
        SizeClass::Large
    }
}

/// What a variant is to be.
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub size: SizeClass,
    pub regime: Regime,
    /// Its trunk's diameter at breast height (inches).
    pub dbh_in: f64,
    pub height_m: f64,
    pub crown_m: f64,
    /// (`--arbor-fit`) Its sizes are those of the inventory's trees it stands for (`plan_fit`):
    /// grown as they are (a pollard not cut shorter and narrower than them).
    pub fitted: bool,
}

/// The variants of one size class, in pool order.
fn class_members(size: SizeClass) -> Vec<usize> {
    (0..super::VARIANTS).filter(|&v| size_class(v) == size).collect()
}

/// A variant's plan: its size class (`size_class`), its diameter spread across the class's
/// range, its size from the species' typical one in proportion, and a maintenance history by the
/// species' shares within the class (each class carries every history its shares give it).
pub fn plan(t: Taxon, variant: usize) -> Plan {
    let sp = super::species(t);
    let g = growth(t);
    let size = size_class(variant);
    let members = class_members(size);
    let k = members.iter().position(|&v| v == variant % super::VARIANTS).unwrap_or(0);
    let n = members.len();
    // the class's histories by quota, largest remainders first, in a seeded order
    let mut quota: Vec<(Regime, usize, f64)> = g.regimes.iter().map(|&(r, w)| (r, (w * n as f64).floor() as usize, w * n as f64 - (w * n as f64).floor())).collect();
    let left = n - quota.iter().map(|q| q.1).sum::<usize>();
    let mut order: Vec<usize> = (0..quota.len()).collect();
    order.sort_by(|&a, &b| quota[b].2.total_cmp(&quota[a].2));
    for &i in order.iter().cycle().take(left) {
        quota[i].1 += 1;
    }
    let mut list: Vec<Regime> = quota.iter().flat_map(|q| std::iter::repeat_n(q.0, q.1)).collect();
    let mut rng = Rng::new(hash(&format!("arbor2-plan:{}:{}", sp.key, size.name())));
    for i in (1..list.len()).rev() {
        let j = rng.int(0, i as u32) as usize;
        list.swap(i, j);
    }
    let regime = list.get(k).copied().unwrap_or(Regime::Natural);
    let (lo, hi, hf, cf) = match size {
        SizeClass::Small => (3.5, 6.0, 0.62, 0.52),
        SizeClass::Medium => (7.0, 11.0, 1.0, 1.0),
        SizeClass::Large => (12.0, 18.0, 1.3, 1.42),
    };
    let dbh_in = lo + (hi - lo) * (k as f64 + 0.5) / n as f64;
    let mut jr = Rng::new(hash(&format!("arbor2-size:{}:{variant}", sp.key)));
    Plan { size, regime, dbh_in, height_m: sp.height_m * hf * jr.range(0.94, 1.06), crown_m: sp.crown_m * cf * jr.range(0.88, 1.12), fitted: false }
}

/// (`--arbor-fit`) Where a variant stands among its size class's trees (a place, 0..1, as
/// `fit::class_places` places the trees): the class's members ordered so that each maintenance
/// history is spread over the class (a history's j-th of m members at (j + 0.5) / m, ties by the
/// species' order of histories, then by pool index), the k-th of n at (k + 0.5) / n. So the
/// pollards (or the sheared domes) stand for small and large trees of the class alike, never only
/// its smallest.
pub fn fit_position(t: Taxon, variant: usize) -> f64 {
    let size = size_class(variant);
    let members = class_members(size);
    let regimes: Vec<Regime> = members.iter().map(|&v| plan(t, v).regime).collect();
    let order = |r: Regime| growth(t).regimes.iter().position(|q| q.0 == r).unwrap_or(usize::MAX);
    let mut key: Vec<(f64, usize, usize)> = members
        .iter()
        .enumerate()
        .map(|(k, _)| {
            let r = regimes[k];
            let j = regimes[..k].iter().filter(|&&q| q == r).count();
            let m = regimes.iter().filter(|&&q| q == r).count();
            ((j as f64 + 0.5) / m as f64, order(r), k)
        })
        .collect();
    key.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let k = members.iter().position(|&v| v == variant % super::VARIANTS).unwrap_or(0);
    let rank = key.iter().position(|e| e.2 == k).unwrap_or(0);
    (rank as f64 + 0.5) / members.len() as f64
}

/// (`--arbor-fit`) A variant's plan fitted to the trees it stands for: `plan`'s size class and
/// maintenance history, and the height, diameter and crown of its size class's trees in the
/// inventory at its place (`fit_position`; `fit::FitTable`: the drawn height, the sizing
/// diameter and the drawn crown of the play look's list trees of its taxon and class). A class
/// with too few trees (`fit::MIN_CLASS_TREES`) keeps `plan`'s sizes.
pub fn plan_fit(t: Taxon, variant: usize) -> Plan {
    let p = plan(t, variant);
    let Some(row) = super::fit::FitTable::get().class(t, p.size) else { return p };
    let [h, d, c] = row.at(fit_position(t, variant));
    if !(h > 0.0 && d > 0.0 && c > 0.0) {
        return p;
    }
    Plan { height_m: h, dbh_in: d, crown_m: c, fitted: true, ..p }
}

/// The crown's volume: a lobed, lumpy superellipse of revolution about an off-centre axis, one
/// side squeezed.
pub(super) struct Volume {
    pub y0: f64,
    pub y1: f64,
    pub radius: f64,
    pub widest: f64,
    pub bottom_p: f64,
    pub top_p: f64,
    pub lobes: [(f64, f64, f64); 3],
    pub lumps: [(f64, f64, f64, f64); 2],
    pub centre: [f64; 2],
    pub squeeze: [f64; 2],
    pub keep: f64,
}

impl Volume {
    pub fn profile(&self, t: f64) -> f64 {
        if !(0.0..=1.0).contains(&t) {
            return 0.0;
        }
        let (u, p) = if t < self.widest { (0.9 * (self.widest - t) / self.widest.max(1e-6), self.bottom_p) } else { ((t - self.widest) / (1.0 - self.widest).max(1e-6), self.top_p) };
        (1.0 - u.min(1.0).powf(p)).max(0.0).powf(1.0 / p)
    }
    /// A point's normalised radius (under 1 inside).
    pub fn rho(&self, p: V3) -> f64 {
        let t = (p[1] - self.y0) / (self.y1 - self.y0).max(1e-6);
        if !(0.0..=1.0).contains(&t) {
            return 9.0;
        }
        let (dx, dz) = (p[0] - self.centre[0], p[2] - self.centre[1]);
        let d = dx.hypot(dz);
        let az = dz.atan2(dx);
        let mut lob = 1.0;
        for (a, n, ph) in self.lobes {
            lob += a * (n * az + ph).cos();
        }
        for (a, f, ph, ph2) in self.lumps {
            lob += a * (f * std::f64::consts::PI * t + ph).sin() * (az + ph2).cos();
        }
        let side = if d > 1e-6 { (dx * self.squeeze[0] + dz * self.squeeze[1]) / d } else { 0.0 };
        let asym = 1.0 - (1.0 - self.keep) * side.max(0.0);
        let r = self.radius * self.profile(t) * lob * asym;
        if r > 1e-4 { d / r } else { 9.0 }
    }
    pub fn outward(&self, p: V3) -> V3 {
        let hy = 0.5 * (self.y1 - self.y0);
        let yc = self.y0 + hy;
        let r = self.radius.max(1e-6);
        norm([(p[0] - self.centre[0]) / (r * r), (p[1] - yc) / (hy * hy).max(1e-6), (p[2] - self.centre[1]) / (r * r)])
    }
}

/// A uniform hash grid over points (the space colonization's neighbour queries; no crate).
pub(super) struct Grid {
    cell: f64,
    map: HashMap<(i32, i32, i32), Vec<u32>>,
}

impl Grid {
    pub fn new(cell: f64) -> Self {
        Grid { cell, map: HashMap::new() }
    }
    fn key(&self, p: V3) -> (i32, i32, i32) {
        ((p[0] / self.cell).floor() as i32, (p[1] / self.cell).floor() as i32, (p[2] / self.cell).floor() as i32)
    }
    pub fn insert(&mut self, p: V3, i: u32) {
        let k = self.key(p);
        self.map.entry(k).or_default().push(i);
    }
    /// Every index in the cells within one cell of `p`'s (a reach of at most `cell`).
    pub fn around(&self, p: V3, mut f: impl FnMut(u32)) {
        let (x, y, z) = self.key(p);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(v) = self.map.get(&(x + dx, y + dy, z + dz)) {
                        for &i in v {
                            f(i);
                        }
                    }
                }
            }
        }
    }
}

/// The grown wood before it becomes branches: a node graph.
pub(super) struct Nodes {
    pub pos: Vec<V3>,
    pub par: Vec<i32>,
    /// 0 trunk, 1 scaffold limb (or a pollard's), 2 shoot (or a wand), 3 a wand's side shoot.
    pub lvl: Vec<u8>,
}

impl Nodes {
    pub fn add(&mut self, p: V3, parent: i32, level: u8) -> usize {
        self.pos.push(p);
        self.par.push(parent);
        self.lvl.push(level);
        self.pos.len() - 1
    }
    fn truncate(&mut self, n: usize) {
        self.pos.truncate(n);
        self.par.truncate(n);
        self.lvl.truncate(n);
    }
}

/// Space colonization: grow `nd` toward `pts`; of the nodes it starts with, one grows on
/// where it stands at or over `min_sprout` and `may` says so.
pub(super) fn colonize(nd: &mut Nodes, pts: &[V3], g: &Growth, centre: [f64; 2], radius: f64, min_sprout: f64, may: impl Fn(usize) -> bool) {
    let d_step = g.step;
    let (reach, kill) = (g.reach, g.kill);
    let mut alive = vec![true; pts.len()];
    let mut pgrid = Grid::new(kill);
    for (i, p) in pts.iter().enumerate() {
        pgrid.insert(*p, i as u32);
    }
    let mut ngrid = Grid::new(reach);
    for (i, p) in nd.pos.iter().enumerate() {
        ngrid.insert(*p, i as u32);
    }
    let grow_from = nd.pos.len();
    let patience = (reach / d_step).ceil() as usize + 3;
    let (mut stall, mut last_alive) = (0usize, pts.len());
    let mut counts = vec![];
    let mut acc: Vec<(V3, u32)> = vec![];
    for _ in 0..600 {
        counts.push(nd.pos.len());
        acc.clear();
        acc.resize(nd.pos.len(), ([0.0; 3], 0));
        let mut touched = vec![];
        for (i, p) in pts.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            let mut best = (f64::INFINITY, u32::MAX);
            ngrid.around(*p, |j| {
                let d = len(sub(*p, nd.pos[j as usize]));
                if d < best.0 || (d == best.0 && j < best.1) {
                    best = (d, j);
                }
            });
            let (d, j) = best;
            if d > reach || j == u32::MAX {
                continue;
            }
            let j = j as usize;
            if j < grow_from && (nd.pos[j][1] < min_sprout || !may(j)) {
                continue;
            }
            let v = mul(sub(*p, nd.pos[j]), 1.0 / d.max(1e-6));
            if acc[j].1 == 0 {
                touched.push(j);
            }
            acc[j] = (add(acc[j].0, v), acc[j].1 + 1);
        }
        touched.sort_unstable();
        let mut new = vec![];
        for j in touched {
            let (v, c) = acc[j];
            let n = len(v);
            if n < 0.15 * (c as f64).sqrt() {
                continue;
            }
            let pj = nd.pos[j];
            let out_d = (pj[0] - centre[0]).hypot(pj[2] - centre[1]);
            let d = norm(add(add(mul(v, 1.0 / n), [0.0, g.up, 0.0]), [0.0, -g.sag * (out_d / radius.max(1.0)).min(1.0), 0.0]));
            let p = add(pj, mul(d, d_step));
            let ni = nd.add(p, j as i32, 2);
            ngrid.insert(p, ni as u32);
            new.push(ni);
        }
        if new.is_empty() {
            break;
        }
        for &j in &new {
            let pj = nd.pos[j];
            pgrid.around(pj, |i| {
                if alive[i as usize] && len(sub(pts[i as usize], pj)) < kill {
                    alive[i as usize] = false;
                }
            });
        }
        let na = alive.iter().filter(|a| **a).count();
        stall = if na >= last_alive { stall + 1 } else { 0 };
        last_alive = na;
        if na == 0 {
            break;
        }
        if stall >= patience {
            // the stalled tail: shoots circling points they never reach
            if let Some(&keep) = counts.get(counts.len().saturating_sub(patience)) {
                nd.truncate(keep);
            }
            break;
        }
    }
}

/// Smoothing: the foot and the tips stay; a junction is smoothed along its main child (the one
/// carrying the most shoots), so a fork's corner is rounded in the wood that carries on (left
/// sharp, the space colonization's corners drew as elbows) and its other children, which start
/// at its point, move with it.
pub(super) fn smooth(nd: &mut Nodes, kids: &[Vec<usize>]) {
    let n = nd.pos.len();
    let mut carried = vec![1usize; n];
    for i in (1..n).rev() {
        carried[nd.par[i] as usize] += carried[i];
    }
    let main: Vec<Option<usize>> = (0..n).map(|i| kids[i].iter().copied().max_by_key(|&k| (carried[k], std::cmp::Reverse(k)))).collect();
    for _ in 0..4 {
        let q = nd.pos.clone();
        for i in 1..n {
            if let Some(k) = main[i]
                && nd.lvl[i] > 0
            {
                let (a, b) = (q[nd.par[i] as usize], q[k]);
                nd.pos[i] = add(mul(q[i], 0.5), mul(add(a, b), 0.25));
            }
        }
    }
}

/// The pipe model's radii at exponent `a`: a branch's section feeds its children's.
pub(super) fn pipe_radii(kids: &[Vec<usize>], tip_r: f64, a: f64) -> Vec<f64> {
    let n = kids.len();
    let mut r = vec![0.0; n];
    for i in (0..n).rev() {
        r[i] = if kids[i].is_empty() { tip_r } else { kids[i].iter().map(|&k| r[k].powf(a)).sum::<f64>().powf(1.0 / a) * 1.012 };
    }
    r
}

/// Grow a species' variant (its plan, its own seed). `card_m`: the species' card (w, h) at size
/// 1; `clearance`: the walk's leaf clearance (m), under which the crown grows nothing; `fit`
/// (`--arbor-fit`): its plan fitted to the trees it stands for (`plan_fit`).
pub(crate) fn grow(sp: &ArborSpecies, variant: usize, card_m: [f64; 2], clearance: f64, fit: bool) -> Skeleton {
    let pl = if fit { plan_fit(sp.taxon, variant) } else { plan(sp.taxon, variant) };
    let g = growth(sp.taxon);
    let mut rng = Rng::new(hash(&format!("arbor2:{}:{variant}", sp.key)));
    let mut h = pl.height_m;
    let mut radius = 0.5 * pl.crown_m;
    if pl.regime == Regime::Pollard {
        // cut back shorter and narrower than its class's typical tree (drawn either way, so the
        // seed's later draws stay where they were); a fitted plan's sizes are the pruned trees' own
        let (cut_h, cut_r) = (rng.range(0.74, 0.84), rng.range(0.72, 0.84));
        if !pl.fitted {
            h *= cut_h;
            radius *= cut_r;
        }
    }
    // a young tree is pruned up only to about half its height
    let walk = clearance.min(0.5 * h);
    let y0 = (walk + rng.range(0.0, 0.5)).max(h * sp.crown_base * rng.range(0.85, 1.1));
    let az_sq = rng.range(0.0, std::f64::consts::TAU);
    let vol = Volume {
        y0,
        y1: h,
        radius,
        widest: (sp.widest + rng.range(-0.08, 0.08)).clamp(0.2, 0.75),
        bottom_p: sp.bottom_p * rng.range(0.85, 1.15),
        top_p: sp.top_p * rng.range(0.85, 1.15),
        lobes: std::array::from_fn(|_| (rng.range(0.08, 0.22), rng.int(2, 5) as f64, rng.range(0.0, std::f64::consts::TAU))),
        lumps: std::array::from_fn(|_| (rng.range(0.06, 0.16), rng.range(2.0, 5.0), rng.range(0.0, std::f64::consts::TAU), rng.range(0.0, std::f64::consts::TAU))),
        centre: [rng.range(-0.15, 0.15) * radius, rng.range(-0.15, 0.15) * radius],
        squeeze: [az_sq.cos(), az_sq.sin()],
        keep: rng.range(0.55, 0.85),
    };
    let d_step = g.step;
    let mut nd = Nodes { pos: vec![], par: vec![], lvl: vec![] };

    // the trunk: a lean, a sweep and a slow wobble
    let fork_y = (h * rng.range(g.fork.0, g.fork.1)).max(1.9).min(y0 + 0.5);
    let tilt = (rng.range(0.0, 2.5) + rng.range(0.0, 3.0)).to_radians();
    let lean_az = rng.range(0.0, std::f64::consts::TAU);
    let lean = [lean_az.cos(), lean_az.sin()];
    let sweep = rng.range(-0.25, 0.6);
    let wob: [(f64, f64, f64); 2] = std::array::from_fn(|_| (rng.range(0.01, 0.035), rng.range(0.5, 1.4), rng.range(0.0, 6.3)));
    let trunk_at = |y: f64| -> V3 {
        let hh = y.max(0.0);
        let k = tilt.tan() * hh * (1.0 + sweep * hh / fork_y.max(1.0));
        let mut o = [lean[0] * k, lean[1] * k];
        for (a, f, ph) in wob {
            o[0] += a * (f * hh + ph).sin();
            o[1] += a * (f * 1.3 * hh + ph).cos();
        }
        [o[0], y, o[1]]
    };
    let mut prev = nd.add(trunk_at(-ROOT_DEPTH_M), -1, 0);
    let mut trunk = vec![];
    let mut y = 0.0;
    while y < fork_y {
        prev = nd.add(trunk_at(y), prev as i32, 0);
        trunk.push(prev);
        y += d_step;
    }
    let top = prev;
    let leader = rng.f() < g.leader_p && pl.regime != Regime::Pollard;

    // scaffold limbs, staggered up the trunk's last metre, one from its very top
    let n_sc = rng.int(g.scaffolds.0, g.scaffolds.1).max(1);
    let az0 = rng.range(0.0, std::f64::consts::TAU);
    let mut knuckles = vec![];
    let back = ((0.9 / d_step) as usize).max(2);
    for k in 0..n_sc {
        // (no limb from under 1.6 m: the walk's clearance)
        let start = if k == 0 { top } else { trunk[trunk.len().saturating_sub(1 + rng.int(0, back as u32) as usize)] };
        let start = if nd.pos[start][1] < 1.6 { top } else { start };
        let az = az0 + std::f64::consts::TAU * (k as f64 + rng.range(-0.25, 0.25)) / n_sc as f64;
        let hd = [az.cos(), az.sin()];
        let toward = -(hd[0] * vol.squeeze[0] + hd[1] * vol.squeeze[1]);
        let mut rise = rng.range(g.rise_deg.0, g.rise_deg.1).to_radians();
        let p = nd.pos[start];
        let length = if pl.regime == Regime::Pollard {
            // short, steep limbs to the knuckles (a flat one ran out metres as a spar)
            rise = rng.range(24.0, 46.0f64).to_radians();
            (fork_y + rng.range(1.0, 2.1) - p[1]).max(0.6) / rise.cos().max(0.35)
        } else {
            radius * rng.range(0.45, 0.85) * (0.75 + 0.25 * toward)
        };
        let split = if pl.regime == Regime::Pollard { length * rng.range(0.55, 0.75) } else { f64::INFINITY };
        let run = length.min(split);
        let (node, p, d) = limb(&mut nd, &mut rng, g, start, p, rise, hd[1].atan2(hd[0]), run, length, 1);
        if pl.regime == Regime::Pollard {
            // the candelabra: two or three limbs from the fork, each to its own knuckle
            let (fnode, fp, fd) = (node, p, d);
            for _ in 0..rng.int(2, 3) {
                let mut d2 = add(fd, jitter(&mut rng, 0.45));
                d2[1] = d2[1].abs() + 0.5;
                d2 = norm(d2);
                let run2 = ((length - run) * rng.range(0.6, 1.2)).max(2.0 * d_step);
                let (n2, _, _) = limb(&mut nd, &mut rng, g, fnode, fp, d2[1].clamp(-1.0, 1.0).acos(), d2[2].atan2(d2[0]), run2, run2, 1);
                knuckles.push(n2);
            }
        }
    }
    if leader {
        let (mut p, mut node, mut d) = (nd.pos[top], top, UP);
        let to = h * rng.range(0.7, 0.85);
        while p[1] < to {
            d = add(d, jitter(&mut rng, 0.06 * d_step));
            d[1] = d[1].max(0.7);
            d = norm(d);
            p = add(p, mul(d, d_step));
            node = nd.add(p, node as i32, 1);
        }
    }

    // attraction points: clumped, more of them toward the crown's shell, hollows between
    let vol_m3 = std::f64::consts::PI * radius * radius * (h - y0) * 0.6;
    let n_pts = (vol_m3 * g.points_per_m3).clamp(2500.0, 22000.0) as usize;
    let mut pts: Vec<V3> = vec![];
    if pl.regime != Regime::Pollard {
        let k_cl = rng.int(g.clumps.0, g.clumps.1) as usize;
        let mut centres: Vec<V3> = vec![];
        let mut guard = 0;
        while centres.len() < k_cl && guard < 10_000 {
            guard += 1;
            let c = [vol.centre[0] + rng.range(-radius, radius), rng.range(y0, h), vol.centre[1] + rng.range(-radius, radius)];
            if vol.rho(c) < 0.85 {
                centres.push(c);
            }
        }
        if centres.is_empty() {
            centres.push([vol.centre[0], 0.5 * (y0 + h), vol.centre[1]]);
        }
        let scale = (radius / 3.5).min(1.0).sqrt() * 1.3;
        let crad: Vec<f64> = centres.iter().map(|_| rng.range(g.clump_m.0, g.clump_m.1) * scale).collect();
        let mut tries = 0;
        while pts.len() < n_pts && tries < 400_000 {
            tries += 1;
            let ci = rng.int(0, centres.len() as u32 - 1) as usize;
            let q = add(centres[ci], mul([gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)], crad[ci]));
            let r = vol.rho(q);
            if r < 1.12 && rng.f() < 0.15 + 0.85 * r.clamp(0.0, 1.0).powf(1.6) {
                pts.push(q);
            }
        }
        // Mature crowns carry sculptural wind-carved hollows; young (`SizeClass::Small`) street
        // trees keep cohesive interior attraction points so twigs & leaf clusters stay united
        // rather than splitting into bare sticks with hollow gaps.
        let (hole_lo, hole_hi, hole_k, keep_p) = match pl.size {
            SizeClass::Small => (0u32, 1u32, 0.44, 0.55),
            SizeClass::Medium => (1u32, 3u32, 0.78, 0.15),
            SizeClass::Large => (2u32, 5u32, 1.0, 0.0),
        };
        for _ in 0..rng.int(hole_lo, hole_hi) {
            let c = add(centres[rng.int(0, centres.len() as u32 - 1) as usize], mul([gauss(&mut rng), gauss(&mut rng), gauss(&mut rng)], 0.6));
            let hr = rng.range(0.7, 1.4) * (radius / 3.5).min(1.0).sqrt() * hole_k;
            pts.retain(|p| len(sub(*p, c)) > hr || (keep_p > 0.0 && rng.f() < keep_p));
        }
        let floor = walk + 0.2;
        pts.retain(|p| p[1] > floor);
        if pl.regime == Regime::Clearance {
            // cut back on one side
            let cut = rng.range(0.6, 1.4);
            pts.retain(|p| -(p[0] * vol.squeeze[0] + p[2] * vol.squeeze[1]) > -cut);
        }
        if pl.regime == Regime::Sheared {
            pts.retain(|p| vol.rho(*p) < 0.97);
        }
    }

    // pollard heads: a fist of wands on each knuckle, the upper upright, the outer arching out.
    // A wand leans further out as it goes (the weight of its leaves; `WAND_ARCH`, more the more it
    // leans) and sways a little either way with its summer's flushes (`WAND_SWAY`): 22-46 straight
    // wands to a knuckle drew as a broom of rods out of one point (fix3 in-game fork view).
    let mut wand_nodes = vec![];
    // the nodes a pollard grows on from: its wands from 0.3 m out of the knuckle, and their side
    // shoots
    let mut wand_all = vec![];
    if pl.regime == Regime::Pollard {
        for &kn in &knuckles {
            let kp = nd.pos[kn];
            let o = [kp[0] - vol.centre[0], kp[2] - vol.centre[1]];
            let ol = o[0].hypot(o[1]).max(1e-6);
            let out_az = (o[1] / ol).atan2(o[0] / ol);
            for _ in 0..rng.int(g.wands.0, g.wands.1) {
                let a = rng.range(10.0, 78.0f64).to_radians();
                let az = out_az + 1.2 * gauss(&mut rng);
                let mut d = [az.cos() * a.sin(), a.cos(), az.sin() * a.sin()];
                let length = rng.range(0.8, 2.8) * (0.6 + 0.4 * a.cos());
                let st = 0.15;
                let mut node = kn;
                let mut p = add(kp, mul(d, rng.range(0.0, 0.08)));
                let lean = [az.cos(), 0.0, az.sin()];
                let side = [-az.sin(), 0.0, az.cos()];
                let arch = rng.range(WAND_ARCH.0, WAND_ARCH.1) * (0.4 + a.sin());
                let (sway, wave, phase) = (rng.range(WAND_SWAY.0, WAND_SWAY.1), std::f64::consts::TAU / rng.range(0.9, 1.7), rng.range(0.0, std::f64::consts::TAU));
                let mut s = 0.0;
                while s < length {
                    let bend = add(mul(sub(lean, mul(UP, 0.35)), arch * st), mul(side, sway * st * (wave * s + phase).sin()));
                    d = norm(add(add(d, bend), jitter(&mut rng, 0.02)));
                    p = add(p, mul(d, st));
                    node = nd.add(p, node as i32, 2);
                    if s >= 0.3 {
                        wand_nodes.push(node);
                        wand_all.push(node);
                    }
                    s += st;
                    if s > 0.7 && rng.f() < 0.06 {
                        let sd = norm(add(d, jitter(&mut rng, 0.6)));
                        let (mut q, mut n2) = (p, node);
                        for _ in 0..rng.int(2, 4) {
                            q = add(q, mul(sd, st));
                            n2 = nd.add(q, n2 as i32, 3);
                            wand_all.push(n2);
                        }
                    }
                }
            }
        }
    }

    // space colonization
    if !pts.is_empty() {
        // a pollard grows on only along its wands, not out of the knuckles, the limbs or a wand's
        // foot (with them the shoots out of one point were up to 73 drawn; a wand branches along
        // its length)
        let only_wands = pl.regime == Regime::Pollard;
        let mut is_wand = vec![false; nd.pos.len()];
        for &w in &wand_all {
            is_wand[w] = true;
        }
        colonize(&mut nd, &pts, g, vol.centre, radius, y0 - 0.6, |j| !only_wands || is_wand[j]);
    }

    let n = nd.pos.len();
    let mut kids: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 1..n {
        kids[nd.par[i] as usize].push(i);
    }
    smooth(&mut nd, &kids);
    let pipe = |a: f64| pipe_radii(&kids, g.tip_r, a);
    let bh = *trunk.iter().min_by(|&&a, &&b| (nd.pos[a][1] - 1.37).abs().total_cmp(&(nd.pos[b][1] - 1.37).abs())).unwrap_or(&0);
    let want = pl.dbh_in * 0.0254 * 0.5;
    let (mut lo, mut hi) = (1.6, 3.6);
    for _ in 0..30 {
        let a = 0.5 * (lo + hi);
        if pipe(a)[bh] > want {
            lo = a;
        } else {
            hi = a;
        }
    }
    let mut r = pipe(0.5 * (lo + hi));
    if r[bh] > want * 1.1 {
        // more shoots than any exponent in range carries on the plan's girth (a pollard's wands):
        // the whole tree thinner in proportion, its shoots no thinner than a little under a tip
        let k = want / r[bh];
        for x in r.iter_mut() {
            *x = (*x * k).max(g.tip_r * 0.6);
        }
    }
    if r[bh] < want * 0.9 {
        // the surveyed girth at breast height, its excess tapering out by the fork
        let k = want / r[bh];
        let yt = nd.pos[top][1];
        for &i in &trunk {
            let u = ((nd.pos[i][1] - 1.37) / (yt - 1.37).max(0.3)).clamp(0.0, 1.0);
            r[i] *= 1.0 + (k - 1.0) * (1.0 - u * u * (3.0 - 2.0 * u));
        }
        r[0] = r[0].max(r[trunk[0]]);
    }
    // old scaffold wood stays stout
    let rt = trunk[trunk.len().saturating_sub(((1.2 / d_step) as usize).max(2))..].iter().map(|&i| r[i]).fold(0.0, f64::max);
    for i in 0..n {
        if nd.lvl[i] == 1 {
            let f = ((nd.pos[i][1] - nd.pos[top][1]) / (h * 0.6 - nd.pos[top][1]).max(0.5)).clamp(0.0, 1.0);
            let floor = rt * if pl.regime == Regime::Pollard { 0.78 - 0.33 * f } else { 0.42 - 0.3 * f };
            r[i] = r[i].max(floor);
        }
    }
    for i in (1..n).rev() {
        let p = nd.par[i] as usize;
        if r[p] < r[i] {
            r[p] = r[i] * 1.01;
        }
    }
    // knuckles: a club of callus where the wands are cut back to (a local swelling, after the
    // parents are made at least as thick as their children, so it does not thicken the limb)
    for &kn in &knuckles {
        if kn >= n {
            continue;
        }
        let mut j = kn;
        for depth in 0..3 {
            r[j] *= 1.25 + 0.45 * (1.0 - depth as f64 / 3.0);
            if nd.par[j] < 0 {
                break;
            }
            j = nd.par[j] as usize;
        }
        for &c in &kids[kn] {
            r[c] = r[c].min(r[kn] * 0.55);
        }
    }

    let (branches, node_at) = chains(&nd, &kids, &r);
    let env = Envelope { y0, y1: h, radius, widest: vol.widest, bottom_p: vol.bottom_p, top_p: vol.top_p, lobe: 0.0, lobes: 0.0, phase: 0.0, offset: vol.centre };
    let (cards, card_nodes) = cards(&nd, &kids, &r, &vol, g, card_m, &wand_nodes, pl.size, &mut rng);
    // each card's shoot as the chains drew it: the branch and point its node became
    let card_on = card_nodes.iter().map(|j| node_at.get(j).map_or((0, 0), |&(b, k)| (b as u32, k as u32))).collect();
    let leaf_tint = {
        let v = rng.range(0.9, 1.1);
        [v * rng.range(0.96, 1.04), v, v * rng.range(0.95, 1.05)]
    };
    let bark_tint = rng.range(0.9, 1.1);
    Skeleton { branches, cards, env, leaf_tint, bark_tint, leaf_light: true, card_on }
}

/// A limb's course from `node` at `p` (its angle from the vertical `rise` and heading `az`, both
/// radians), `run` metres of a limb `length` long: not a straight spar but turning up as it goes
/// (`Growth::lift_deg`, most of it early), its heading swaying slowly, and stepping a little either
/// way where a year's tip was lost and a side bud took over (`kink_*`, sympodial growth; the
/// smoothing rounds the steps). A limb that kept its first heading for metres drew as a beam.
/// Returns the last node, its point and the direction there.
#[allow(clippy::too_many_arguments)]
pub(super) fn limb(nd: &mut Nodes, rng: &mut Rng, g: &Growth, node: usize, p: V3, rise: f64, az: f64, run: f64, length: f64, level: u8) -> (usize, V3, V3) {
    let lift = rng.range(g.lift_deg.0, g.lift_deg.1).to_radians().min(0.6 * rise);
    let (sway_a, sway_l, sway_ph) = (rng.range(0.06, 0.16), rng.range(1.4, 2.8), rng.range(0.0, std::f64::consts::TAU));
    let (mut kink_at, mut side) = (rng.range(g.kink_m.0, g.kink_m.1), if rng.f() < 0.5 { -1.0 } else { 1.0 });
    let (mut d_az, mut d_rise) = (0.0, 0.0);
    let (mut node, mut p) = (node, p);
    let mut d = [rise.sin() * az.cos(), rise.cos(), rise.sin() * az.sin()];
    let mut s = 0.0;
    while s < run {
        if s >= kink_at {
            side = -side;
            d_az += side * rng.range(g.kink_deg.0, g.kink_deg.1).to_radians();
            d_rise = rng.range(-0.4, 0.4) * g.kink_deg.1.to_radians();
            kink_at += rng.range(g.kink_m.0, g.kink_m.1);
        }
        let u = (s / length.max(1e-6)).min(1.0);
        let th = (rise - lift * (1.0 - (1.0 - u) * (1.0 - u)) + d_rise).clamp(0.05, 1.45);
        let ph = az + d_az + sway_a * (std::f64::consts::TAU * s / sway_l + sway_ph).sin();
        d = norm(add([th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()], jitter(rng, 0.03)));
        p = add(p, mul(d, g.step));
        node = nd.add(p, node as i32, level);
        s += g.step;
    }
    (node, p, d)
}

pub(super) fn jitter(rng: &mut Rng, s: f64) -> V3 {
    [gauss(rng) * s, gauss(rng) * s, gauss(rng) * s]
}

/// A standard normal (Box-Muller).
pub(super) fn gauss(rng: &mut Rng) -> f64 {
    let u = rng.f().max(1e-12);
    let v = rng.f();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The node graph as branches, each carrying on through its thickest child (the trunk into its
/// leading limb), the others leaving it; parents before children. A child's first point is its
/// junction on its parent's axis, at its own radius.
fn chains(nd: &Nodes, kids: &[Vec<usize>], r: &[f64]) -> (Vec<Branch>, HashMap<usize, (usize, usize)>) {
    let mut out: Vec<Branch> = vec![];
    // (first node, parent branch, junction node, level)
    let mut queue: std::collections::VecDeque<(usize, Option<usize>, Option<usize>, u8)> = std::collections::VecDeque::new();
    queue.push_back((0, None, None, 0));
    let mut node_at: HashMap<usize, (usize, usize)> = HashMap::new(); // node -> (branch, point index)
    let mut arcs: Vec<Vec<f64>> = vec![];
    while let Some((first, parent, junction, level)) = queue.pop_front() {
        let bi = out.len();
        let mut pts = vec![];
        let mut radii = vec![];
        let mut nodes = vec![];
        if let Some(j) = junction {
            pts.push(nd.pos[j]);
            radii.push(r[first]);
            nodes.push(j);
        }
        let mut cur = first;
        let mut pending = vec![];
        loop {
            pts.push(nd.pos[cur]);
            radii.push(r[cur]);
            nodes.push(cur);
            node_at.entry(cur).or_insert((bi, pts.len() - 1));
            let ks = &kids[cur];
            if ks.is_empty() {
                break;
            }
            // the branch carries on into the child that turns least of those about as thick as
            // the thickest (a trunk into its leader, else its most upright scaffold), so a fork's
            // turn falls at a collar rather than as an elbow in one tube
            let r_max = ks.iter().map(|&k| r[k]).fold(0.0, f64::max);
            let here = nd.pos[cur];
            let back = if nodes.len() >= 2 { nd.pos[nodes[nodes.len().saturating_sub(4)]] } else { sub(here, UP) };
            let dir = norm(sub(here, back));
            let turn = |k: usize| -> f64 { -dot(dir, norm(sub(nd.pos[k], here))) };
            let lead = *ks.iter().filter(|&&k| r[k] >= 0.8 * r_max).min_by(|&&a, &&b| turn(a).total_cmp(&turn(b)).then(r[b].total_cmp(&r[a])).then(a.cmp(&b))).unwrap();
            for &k in ks {
                if k != lead {
                    pending.push((k, cur));
                }
            }
            cur = lead;
        }
        let mut arc = vec![0.0];
        for w in pts.windows(2) {
            arc.push(arc.last().unwrap() + len(sub(w[1], w[0])));
        }
        let junction_share = match (parent, junction) {
            (Some(p), Some(j)) => {
                let (pb, pi) = node_at[&j];
                debug_assert_eq!(pb, p);
                let total = arcs[pb].last().copied().unwrap_or(0.0).max(1e-9);
                arcs[pb][pi] / total
            }
            _ => 0.0,
        };
        if pts.len() < 2 {
            pts.push(add(pts[0], [0.0, 0.05, 0.0]));
            radii.push(radii[0]);
            arc.push(0.05);
        }
        arcs.push(arc);
        out.push(Branch { pts, radii, level, root: parent.is_none(), parent, junction: junction_share });
        for (k, j) in pending {
            queue.push_back((k, Some(bi), Some(j), (level + 1).min(3)));
        }
    }
    (out, node_at)
}

/// The leaf-cluster cards at the shoots' ends (where a tree's leaves mass: its foliage clumps,
/// the hollows between them left open), laid as `foliage.rs` lays them: each card's axis along its
/// shoot and up, laid into the crown's surface, its face outward and a little up; about as many
/// as the near level draws (`CARD_STEMS`: flat clumps, two triangles each), so the level's spread (`card_geo::spread`) keeps the
/// clumps rather than thinning the crown evenly; ranked outer and higher first. A pollard's wands
/// (`along`) carry theirs all along them as well (`WAND_LEAF_P`): a one-summer shoot is in leaf
/// from its base, and with leaves only at its end the wand below drew bare.
const CARD_STEMS: f64 = 2600.0;
/// The share of a pollard wand's stems (one every 0.15 m, from 0.3 m out of the knuckle) that
/// carry a card.
const WAND_LEAF_P: f64 = 0.45;

#[allow(clippy::too_many_arguments)]
fn cards(nd: &Nodes, kids: &[Vec<usize>], r: &[f64], vol: &Volume, g: &Growth, card_m: [f64; 2], along: &[usize], size_class: SizeClass, rng: &mut Rng) -> (Vec<Card>, Vec<usize>) {
    let n = nd.pos.len();
    let mut nodes = vec![];
    let _ = g;
    let tips: Vec<usize> = (1..n).filter(|&i| kids[i].is_empty() && nd.lvl[i] >= 1).collect();
    let per = (CARD_STEMS / tips.len().max(1) as f64).clamp(0.25, 6.0);
    let mut cards = vec![];
    let mut covered = vec![false; n];
    let is_small = size_class == SizeClass::Small;
    // a card on the stem from node `j`'s parent to `j`
    let lay = |j: usize, inner_fill: bool, cards: &mut Vec<Card>, nodes: &mut Vec<usize>, covered: &mut [bool], rng: &mut Rng| -> Option<usize> {
        let pj = nd.par[j];
        if pj < 0 {
            return None;
        }
        let (a, b) = (nd.pos[pj as usize], nd.pos[j]);
        let d = norm(sub(b, a));
        let p = add(a, mul(sub(b, a), rng.range(0.2, 0.8)));
        // out of its own cluster (the shoot's base a few steps back) more than out of the
        // crown's whole outline: a clump reads as a clump, not a patch of one shell
        let mut anc = pj as usize;
        for _ in 0..4 {
            if nd.par[anc] < 0 || kids[anc].len() > 1 {
                break;
            }
            anc = nd.par[anc] as usize;
        }
        let local = sub(p, nd.pos[anc]);
        let out = if len(local) > 1e-3 { norm(add(mul(norm(local), 0.6), mul(vol.outward(p), 0.4))) } else { vol.outward(p) };
        let tangent = |v: V3| sub(v, mul(out, dot(v, out)));
        let mut up = norm(add(add(mul(tangent(d), 0.6), mul(tangent(UP), 0.45)), mul(perpendicular(out), rng.range(-0.48, 0.48))));
        if len(tangent(d)) < 1e-3 && len(tangent(UP)) < 1e-3 {
            up = perpendicular(out);
        }
        let face0 = if inner_fill {
            add(add(out, [0.0, 0.30, 0.0]), mul(perpendicular(out), rng.range(-0.45, 0.45)))
        } else {
            add(out, [0.0, 0.25, 0.0])
        };
        let mut normal = norm(sub(face0, mul(up, dot(face0, up))));
        let twist = if inner_fill || is_small { 0.68 } else { 0.52 };
        normal = rotate(normal, up, rng.range(-twist, twist));
        let size = if is_small { rng.range(0.94, 1.24) } else { rng.range(0.86, 1.16) };
        let mid = add(p, mul(up, 0.5 * card_m[1] * size));
        let rho = vol.rho(mid).min(1.2);
        let tt = ((mid[1] - vol.y0) / (vol.y1 - vol.y0).max(1e-6)).clamp(0.0, 1.0);
        // Keep interior branch-clothing cards competitive in spread rank on young crowns so
        // twigs, forks, and outer tips read as one continuous living canopy rather than floating tips.
        let rank = if is_small {
            0.65 * rho.min(1.1) + 0.22 * tt + 0.38 * rng.f()
        } else {
            rho.min(1.1) + 0.3 * tt + 0.25 * rng.f()
        };
        let index = cards.len() as u32;
        cards.push(Card { at: p, up, normal, size, card: (rng.f() < 0.5) as u8, rho, rank, jitter: rng.range(-1.0, 1.0), index });
        nodes.push(j);
        // On young (`SizeClass::Small`) crowns, pair ~55% of twig clusters with an interlocking
        // cross-angled companion card on the same stem (flat 4-corner card rotated ~65..95 deg)
        // so twigs & leaf clusters read with true 3D volume from every angle instead of vanishing
        // edge-on like floating stickers.
        if is_small && rng.f() < 0.55 {
            let p2 = add(a, mul(sub(b, a), rng.range(0.25, 0.85)));
            let sign = if rng.f() < 0.5 { -1.0 } else { 1.0 };
            let normal2 = rotate(normal, up, sign * rng.range(1.12, 1.62));
            let size2 = rng.range(0.86, 1.14);
            let index2 = cards.len() as u32;
            cards.push(Card {
                at: p2,
                up,
                normal: normal2,
                size: size2,
                card: (rng.f() < 0.5) as u8,
                rho,
                rank: rank - 0.04,
                jitter: rng.range(-1.0, 1.0),
                index: index2,
            });
            nodes.push(j);
        }
        covered[j] = true;
        Some(pj as usize)
    };
    for &t in &tips {
        let m = per.floor() as usize + usize::from(rng.f() < per - per.floor());
        // the stems one, two, three steps back from the tip along its shoot
        let mut j = t;
        for _ in 0..m {
            match lay(j, false, &mut cards, &mut nodes, &mut covered, rng) {
                Some(pj) => j = pj,
                None => break,
            }
        }
    }
    for &j in along {
        if !kids[j].is_empty() && rng.f() < WAND_LEAF_P {
            lay(j, false, &mut cards, &mut nodes, &mut covered, rng);
        }
    }
    // Clothe secondary twigs and upper scaffold forks inside the crown so young & mid street
    // trees never expose bare inner sticks below detached tip cards.
    let inner_p = match size_class {
        SizeClass::Small => 0.56,
        SizeClass::Medium => 0.28,
        SizeClass::Large => 0.16,
    };
    let inner_y = vol.y0 + 0.14 * (vol.y1 - vol.y0);
    for j in 1..n {
        if covered[j] || kids[j].is_empty() || nd.lvl[j] < 1 {
            continue;
        }
        if r[j] < 0.036 && nd.pos[j][1] >= inner_y && rng.f() < inner_p {
            lay(j, true, &mut cards, &mut nodes, &mut covered, rng);
        }
    }
    (cards, nodes)
}
