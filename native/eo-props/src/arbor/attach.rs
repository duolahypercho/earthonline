//! (V0, structural tools) The attachment check: on a drawn tree mesh, how far each leaf card's
//! stalk point hangs from the nearest drawn wood (Docs/VEGETATION-PLAN.md section 2.2: "every
//! leaf stalk ends on drawn wood within 5 mm at the nearest level"; a signal that can fail a
//! step, never pass one; V3 holds its forms to it).
//!
//! It reads only what is drawn, any `EzMesh` (part 0 wood, 1 leaf; `eztree::EzMesh`):
//!
//! * a card is a connected set of leaf triangles (shared vertex indices; the arbor forms write
//!   each card's own vertices, `form::FormOut::leaf`);
//! * its stalk point is the middle of its lowest edge in texture space: the card's texture runs
//!   up its stem (`cards::CardOptics::card_uv`, y-up; `hull`, "y up its stem"), so the stem
//!   enters at the bottom edge's middle (u halfway between the bottom vertices' least and
//!   greatest u, along that edge);
//! * its gap is the distance from that point to the nearest wood triangle, 0 where the point is
//!   inside the wood. Inside is judged so that it can fail a card, never pass one wrongly: the
//!   point is behind the interpolated vertex normal (which the arbor wood points out of its tube)
//!   of every wood triangle at the nearest distance, that nearest point is not on an open edge or
//!   corner (an edge no other triangle draws, positions welded to `WELD_M`: past a tube's open end
//!   nothing is inside), and the wood's generalized winding number about the point is at least
//!   1/2 (`WoodGrid::winding`; the vertex normals of a thin twig's long, thin triangles point
//!   every way, so their side alone is not trusted). Otherwise the distance is the gap. Cards
//!   judged inside are counted apart (`Report::inside`);
//! * a card longer up its stem (from its stalk point to the middle of its top texture edge) than
//!   the species' longest leaf blade (the species table's `leaf.lengthCm`, cited there), or wider
//!   across its stem than that, is leaves painted on a card: those leaves have no drawn stalk at
//!   all, so a card whose stalk point sits on the wood still does not pass. The table cites the
//!   blade's length only: holding the width to it too is INFERRED (a blade wider than the longest
//!   cited length would read painted, a false fail, never a false pass), and a card that also
//!   draws its petiole is held to the blade alone (no petiole length is cited; V3's card
//!   provenance, leaves per card, replaces this measure).
//!
//! `check` measures a mesh; `arbor2_census` every grown (`--arbor2`) variant's near level at the
//! play look's cook flags. Today's grown trees fail by design: their near cards are clumps
//! re-hung to within `mesh::REHOME_REACH_M` (0.35 m) of the drawn bark (`mesh::rehome`), so the
//! census reports and does not fail until V3 grows leaves on their own twig nodes.
//!
//! Declared in the crate root (`lib.rs`), not in `arbor/mod.rs`: the arbor cook's key hashes
//! `mod.rs` (`cook::SOURCES`), and a check that only reads forms must not re-key their cache.

use crate::arbor::{CookFlags, Level, TAXA, Taxon, VARIANTS, build_forms_with, species};
use crate::eztree::EzMesh;
use anyhow::{Context, Result};
use std::collections::HashMap;

/// The most a stalk may end from drawn wood (m): the plan's 5 mm (VEGETATION-PLAN.md section 2.2).
pub const MAX_GAP_M: f64 = 0.005;
/// The wood grid's cell (m): the nearest-wood search's step.
const GRID_M: f64 = 0.1;
/// Wood triangles this much farther than the nearest still count as nearest (m): the same point
/// reached through two triangles differs by float rounding only.
const TIE_M: f64 = 1e-9;
/// Wood vertices this close are one (m) when finding open edges: a tube's seam repeats its
/// first column for the texture, computed apart (INFERRED: far under any drawn bark's size).
const WELD_M: f64 = 1e-5;
/// The winding number's magnitude from which a point is inside: halfway between outside (0)
/// and inside (1), the threshold Jacobson et al. 2013 start their segmentation from.
const WINDING_INSIDE: f64 = 0.5;
/// A card's length or width may pass the blade by this much (m): the drawn positions are f32,
/// whose step 30 m from the origin is 1.9e-6 m.
const SIZE_TOL_M: f64 = 1e-5;

/// One card's attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CardAttach {
    /// The card's stalk point (the mesh's frame, m).
    pub stalk: [f64; 3],
    /// From the stalk point to the nearest drawn wood (m; 0 inside the wood; infinite with no wood).
    pub gap_m: f64,
    /// The stalk point was judged inside the wood (its gap is then 0).
    pub inside: bool,
    /// The card's length up its stem: the stalk point to the middle of its top texture edge (m).
    pub length_m: f64,
    /// The card's width across its stem: the widest spread of its vertices off the stem line (m).
    pub across_m: f64,
    /// Longer or wider than one leaf blade: leaves painted on a card, with no drawn stalk.
    pub painted: bool,
}

/// What `check` found on one mesh.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub cards: Vec<CardAttach>,
    pub wood_triangles: usize,
}

impl Report {
    /// Cards whose stalk point is more than `max_m` from drawn wood.
    pub fn over(&self, max_m: f64) -> usize {
        self.cards.iter().filter(|c| c.gap_m > max_m).count()
    }
    pub fn painted(&self) -> usize {
        self.cards.iter().filter(|c| c.painted).count()
    }
    /// Cards whose stalk point was judged inside the wood (gap 0).
    pub fn inside(&self) -> usize {
        self.cards.iter().filter(|c| c.inside).count()
    }
    pub fn worst_m(&self) -> f64 {
        self.cards.iter().map(|c| c.gap_m).fold(0.0, f64::max)
    }
    /// The gaps sorted (m).
    pub fn gaps(&self) -> Vec<f64> {
        let mut g: Vec<f64> = self.cards.iter().map(|c| c.gap_m).collect();
        g.sort_by(f64::total_cmp);
        g
    }
    /// Every stalk within `MAX_GAP_M` of drawn wood and no leaves painted on a card.
    pub fn passes(&self) -> bool {
        self.over(MAX_GAP_M) == 0 && self.painted() == 0
    }
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn mul(a: V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn lerp(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}
fn v3(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

/// The point of triangle (a, b, c) nearest `p`, and its barycentric weights (Ericson, Real-Time
/// Collision Detection, 5.1.5).
fn closest_on_triangle(p: V3, a: V3, b: V3, c: V3) -> (V3, [f64; 3]) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (lerp(a, b, v), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (lerp(a, c, w), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (lerp(b, c, w), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    ([a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w], [1.0 - v - w, v, w])
}

/// The wood's triangles in a uniform grid, each with its face normal and its open edges.
struct WoodGrid<'a> {
    m: &'a EzMesh,
    tris: Vec<[u32; 3]>,
    /// Each triangle's open parts: bit k (0-2) the edge from corner k to corner k + 1 when no
    /// other triangle draws it; bit 3 + k corner k when it ends an open edge.
    open: Vec<u8>,
    cells: HashMap<[i32; 3], Vec<u32>>,
    lo: [i32; 3],
    hi: [i32; 3],
}

/// A wood triangle the nearest-wood search reached: the distance, the triangle, the nearest
/// point's corner weights and the point.
#[derive(Clone, Copy)]
struct Near {
    d: f64,
    tri: u32,
    w: [f64; 3],
    on: V3,
}

impl<'a> WoodGrid<'a> {
    fn new(m: &'a EzMesh) -> Self {
        let tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).filter(|t| m.part[t[0] as usize] == 0).map(|t| [t[0], t[1], t[2]]).collect();
        // open edges: drawn by one triangle, its corners welded by position
        let weld = |i: u32| v3(m.positions[i as usize]).map(|v| (v / WELD_M).round() as i64);
        let edge = |a: [i64; 3], b: [i64; 3]| if a <= b { (a, b) } else { (b, a) };
        let mut uses: HashMap<([i64; 3], [i64; 3]), u32> = HashMap::new();
        for t in &tris {
            let k = t.map(weld);
            for e in 0..3 {
                if k[e] != k[(e + 1) % 3] {
                    *uses.entry(edge(k[e], k[(e + 1) % 3])).or_default() += 1;
                }
            }
        }
        let open_corners: std::collections::HashSet<[i64; 3]> = uses.iter().filter(|(_, n)| **n == 1).flat_map(|(e, _)| [e.0, e.1]).collect();
        let open = tris
            .iter()
            .map(|t| {
                let k = t.map(weld);
                (0..3).fold(0u8, |bits, e| {
                    let edge_open = k[e] != k[(e + 1) % 3] && uses[&edge(k[e], k[(e + 1) % 3])] == 1;
                    bits | (edge_open as u8) << e | (open_corners.contains(&k[e]) as u8) << (3 + e)
                })
            })
            .collect();
        let cell = |v: f64| (v / GRID_M).floor() as i32;
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
        for (ti, t) in tris.iter().enumerate() {
            let p = t.map(|i| v3(m.positions[i as usize]));
            let a: [i32; 3] = std::array::from_fn(|k| cell(p[0][k].min(p[1][k]).min(p[2][k])));
            let b: [i32; 3] = std::array::from_fn(|k| cell(p[0][k].max(p[1][k]).max(p[2][k])));
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]);
                hi[k] = hi[k].max(b[k]);
            }
            for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        cells.entry([x, y, z]).or_default().push(ti as u32);
                    }
                }
            }
        }
        WoodGrid { m, tris, open, cells, lo, hi }
    }

    /// The nearest point `n` lies on an open edge or corner of its triangle.
    fn on_open(&self, n: &Near) -> bool {
        let bits = self.open[n.tri as usize];
        match n.w.iter().filter(|w| **w == 0.0).count() {
            // a corner: the one weight left
            2 => (0..3).any(|k| n.w[k] != 0.0 && bits & (1 << (3 + k)) != 0),
            // an edge: the one opposite the zero weight (corner 2's zero is edge 0 -> 1)
            1 => (0..3).any(|k| n.w[(k + 2) % 3] == 0.0 && bits & (1 << k) != 0),
            _ => false,
        }
    }

    /// The distance from `p` to the nearest wood (0 inside it) and whether `p` was judged inside;
    /// infinite with no wood.
    fn gap(&self, p: V3) -> (f64, bool) {
        if self.tris.is_empty() {
            return (f64::INFINITY, false);
        }
        let c: [i32; 3] = std::array::from_fn(|k| (p[k] / GRID_M).floor() as i32);
        // shells of cells round p's, until no unsearched cell can hold a triangle as near
        let reach = (0..3).map(|k| (c[k] - self.lo[k]).abs().max((self.hi[k] - c[k]).abs())).max().unwrap_or(0);
        let mut best = f64::INFINITY;
        let mut near: Vec<Near> = vec![];
        for r in 0..=reach {
            if best + TIE_M <= (r - 1).max(0) as f64 * GRID_M {
                break;
            }
            for x in c[0] - r..=c[0] + r {
                for y in c[1] - r..=c[1] + r {
                    for z in c[2] - r..=c[2] + r {
                        if (x - c[0]).abs().max((y - c[1]).abs()).max((z - c[2]).abs()) != r {
                            continue;
                        }
                        for &ti in self.cells.get(&[x, y, z]).map(Vec::as_slice).unwrap_or(&[]) {
                            let q = self.tris[ti as usize].map(|i| v3(self.m.positions[i as usize]));
                            let (on, w) = closest_on_triangle(p, q[0], q[1], q[2]);
                            let d = len(sub(p, on));
                            if d <= best + TIE_M {
                                best = best.min(d);
                                near.push(Near { d, tri: ti, w, on });
                            }
                        }
                    }
                }
            }
        }
        near.retain(|n| n.d <= best + TIE_M);
        if near.is_empty() {
            return (f64::INFINITY, false);
        }
        if best == 0.0 {
            return (0.0, false);
        }
        // inside only when every nearest triangle's interpolated vertex normal puts p behind it,
        // none of them is open where p is nearest, and the wood winds round p
        for n in &near {
            let nn = self.tris[n.tri as usize].map(|i| v3(self.m.normals[i as usize]));
            let normal = [0, 1, 2].map(|k| nn[0][k] * n.w[0] + nn[1][k] * n.w[1] + nn[2][k] * n.w[2]);
            if self.on_open(n) || dot(sub(p, n.on), normal) >= 0.0 {
                return (best, false);
            }
        }
        if self.winding(p).abs() >= WINDING_INSIDE { (0.0, true) } else { (best, false) }
    }

    /// The wood's generalized winding number about `p` (Jacobson, Kavan and Sorkine-Hornung
    /// 2013, "Robust inside-outside segmentation using generalized winding numbers"): the solid
    /// angle its triangles subtend at `p` over 4 pi (Van Oosterom and Strackee 1983), about 1
    /// inside a closed tube and 0 outside; open ends and overlaps give the fractions between.
    fn winding(&self, p: V3) -> f64 {
        let mut w = 0.0;
        for t in &self.tris {
            let q = t.map(|i| sub(v3(self.m.positions[i as usize]), p));
            let (a, b, c) = (len(q[0]), len(q[1]), len(q[2]));
            let det = dot(q[0], cross(q[1], q[2]));
            let den = a * b * c + dot(q[0], q[1]) * c + dot(q[0], q[2]) * b + dot(q[1], q[2]) * a;
            w += 2.0 * det.atan2(den);
        }
        w / (4.0 * std::f64::consts::PI)
    }
}

/// The middle of a card's texture edge at `v_edge` (its lowest or highest v): u halfway between
/// the edge's least and greatest u, along that edge; the edge's vertices' mean when it is one
/// point.
fn edge_middle(m: &EzMesh, verts: &[u32], v_edge: f32) -> V3 {
    let mut edge: Vec<(f32, V3)> = verts.iter().filter(|&&i| (m.uvs[i as usize][1] - v_edge).abs() <= 1e-5).map(|&i| (m.uvs[i as usize][0], v3(m.positions[i as usize]))).collect();
    edge.sort_by(|a, b| a.0.total_cmp(&b.0));
    edge.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
    let (u0, u1) = (edge[0].0, edge[edge.len() - 1].0);
    if u1 - u0 <= 1e-7 {
        let n = edge.len() as f64;
        edge.iter().fold([0.0; 3], |s, b| [s[0] + b.1[0] / n, s[1] + b.1[1] / n, s[2] + b.1[2] / n])
    } else {
        let um = 0.5 * (u0 + u1);
        let k = edge.windows(2).position(|w| w[0].0 <= um && um <= w[1].0).unwrap_or(0);
        let (a, b) = (edge[k], edge[k + 1]);
        lerp(a.1, b.1, ((um - a.0) / (b.0 - a.0).max(1e-12)) as f64)
    }
}

/// A card's stalk point (the middle of its lowest texture edge), its length up its stem (to the
/// middle of its highest texture edge) and its width across the stem (the widest spread of its
/// vertices off the stem line; across all of them where it has no length).
fn card_shape(m: &EzMesh, verts: &[u32]) -> (V3, f64, f64) {
    let (v_min, v_max) = verts.iter().map(|&i| m.uvs[i as usize][1]).fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
    let stalk = edge_middle(m, verts, v_min);
    let stem = sub(edge_middle(m, verts, v_max), stalk);
    let length = len(stem);
    let s = if length > 1e-12 { mul(stem, 1.0 / length) } else { [0.0; 3] };
    let off: Vec<V3> = verts
        .iter()
        .map(|&i| {
            let d = sub(v3(m.positions[i as usize]), stalk);
            sub(d, mul(s, dot(d, s)))
        })
        .collect();
    let across = off.iter().enumerate().flat_map(|(a, p)| off[a + 1..].iter().map(move |q| len(sub(*p, *q)))).fold(0.0, f64::max);
    (stalk, length, across)
}

/// Every card of `m` (connected leaf triangles) and how far its stalk point hangs from the drawn
/// wood; `leaf_max_m` the species' longest leaf blade (None: no card counted as painted).
pub fn check(m: &EzMesh, leaf_max_m: Option<f64>) -> Report {
    let n = m.positions.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn find(p: &mut [u32], mut i: u32) -> u32 {
        while p[i as usize] != i {
            p[i as usize] = p[p[i as usize] as usize];
            i = p[i as usize];
        }
        i
    }
    let leaf: Vec<&[u32]> = m.indices.chunks_exact(3).filter(|t| m.part[t[0] as usize] == 1).collect();
    for t in &leaf {
        let r = find(&mut parent, t[0]);
        for &v in &t[1..] {
            let s = find(&mut parent, v);
            parent[s as usize] = r;
        }
    }
    // the cards in the order their first triangle is drawn
    let mut order: Vec<u32> = vec![];
    let mut verts: HashMap<u32, Vec<u32>> = HashMap::new();
    for t in &leaf {
        let r = find(&mut parent, t[0]);
        let e = verts.entry(r).or_insert_with(|| {
            order.push(r);
            vec![]
        });
        for &v in t.iter() {
            if !e.contains(&v) {
                e.push(v);
            }
        }
    }
    let wood = WoodGrid::new(m);
    let cards = order
        .iter()
        .map(|r| {
            let (stalk, length_m, across_m) = card_shape(m, &verts[r]);
            let (gap_m, inside) = wood.gap(stalk);
            let painted = leaf_max_m.is_some_and(|l| length_m > l + SIZE_TOL_M || across_m > l + SIZE_TOL_M);
            CardAttach { stalk, gap_m, inside, length_m, across_m, painted }
        })
        .collect();
    Report { cards, wood_triangles: wood.tris.len() }
}

/// The species' longest leaf blade (m): the species table's `leaf.lengthCm` upper value for its
/// scientific name (`data/sf-tree-species-v1.json`, cited per row there).
pub fn leaf_max_m(t: Taxon) -> Option<f64> {
    static TABLE: std::sync::OnceLock<Option<serde_json::Value>> = std::sync::OnceLock::new();
    let v = TABLE.get_or_init(|| serde_json::from_str(crate::arbor::species::SPECIES_TABLE_JSON).ok()).as_ref()?;
    let latin = species(t).latin;
    let row = v["rows"].as_array()?.iter().find(|r| r["key"].as_str() == Some(latin))?;
    row["leaf"]["lengthCm"].as_array()?.iter().filter_map(|x| x.as_f64()).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))).map(|cm| cm / 100.0)
}

/// One grown variant's near level, measured.
#[derive(Clone, Debug)]
pub struct VariantAttach {
    pub taxon: Taxon,
    pub variant: usize,
    pub height_m: f64,
    /// The near level's cards' scale over their true size (the crown search's; a scaled card's
    /// base drops half its added height below its stem, `card_geo::card_geo`).
    pub leaf_scale: f64,
    pub leaf_max_m: Option<f64>,
    pub report: Report,
}

/// The cook flags of the play look (`--crown-v2 --crown-bake --trunk-base --leaf-cards2
/// --arbor2`, eo-app play.rs; `--arbor-fit` is opt-in, so off), as the cook acts on them
/// (`CookFlags::effective`).
pub fn play_look_flags() -> CookFlags {
    CookFlags { crown_v2: true, crown_bake: true, trunk_base: true, cards_v2: true, arbor2: true, arbor_fit: false }.effective()
}

/// Every grown (`--arbor2`) variant's near level at the play look's cook flags, measured (on
/// `threads` worker threads), in species then variant order.
pub fn arbor2_census(threads: usize) -> Result<Vec<VariantAttach>> {
    let flags = play_look_flags();
    let jobs: Vec<(Taxon, usize)> = TAXA.iter().flat_map(|&t| (0..VARIANTS).map(move |v| (t, v))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Option<Result<VariantAttach>>>> = std::sync::Mutex::new((0..jobs.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(t, v)) = jobs.get(i) else { break };
                    let got = build_forms_with(t, v, &flags).with_context(|| format!("{t:?} v{v}")).and_then(|forms| {
                        let near = forms.iter().find(|f| f.level == Level::Near).context("no near level")?;
                        let leaf = leaf_max_m(t);
                        Ok(VariantAttach { taxon: t, variant: v, height_m: near.height_m, leaf_scale: near.leaf_scale, leaf_max_m: leaf, report: check(&near.mesh, leaf) })
                    });
                    out.lock().unwrap()[i] = Some(got);
                }
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|r| r.expect("every job ran")).collect()
}

/// The nearest-rank quantile of sorted `g`, `g[round((n - 1) p)]` (eo-data `veg_cells::quantile`'s
/// rule); NaN when empty. The table and the census JSON both take it.
pub fn quantile(g: &[f64], p: f64) -> f64 {
    if g.is_empty() { f64::NAN } else { g[((g.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize] }
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// The census as a table: per variant and per species, cards, cards judged inside the wood,
/// painted cards, stalks over 5 mm, gap p50 / p90 / worst (mm), the cards' length up and width
/// across their stems (p50) and the near level's leaf scale.
pub fn census_table(rows: &[VariantAttach]) -> String {
    let q = quantile;
    let mut s = String::from("| species | variant | height m | leaf scale | cards | inside | painted | over 5 mm | gap p50 mm | gap p90 mm | worst mm | length p50 m | across p50 m | leaf max m |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    let mut line = |name: &str, v: &str, h: String, scale: String, g: &[f64], counts: [usize; 3], size: [&[f64]; 2], leaf: Option<f64>| {
        let over = g.iter().filter(|x| **x > MAX_GAP_M).count();
        let [cards, inside, painted] = counts;
        s += &format!(
            "| {name} | {v} | {h} | {scale} | {cards} | {inside} | {painted} | {over} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {} |\n",
            1e3 * q(g, 0.5),
            1e3 * q(g, 0.9),
            1e3 * g.last().copied().unwrap_or(f64::NAN),
            q(size[0], 0.5),
            q(size[1], 0.5),
            leaf.map_or("-".into(), |l| format!("{l:.2}"))
        );
    };
    for &t in &TAXA {
        let of: Vec<&VariantAttach> = rows.iter().filter(|r| r.taxon == t).collect();
        let (mut all_g, mut all_l, mut all_a) = (vec![], vec![], vec![]);
        for r in &of {
            let rep = &r.report;
            let g = rep.gaps();
            let length = sorted(rep.cards.iter().map(|c| c.length_m).collect());
            let across = sorted(rep.cards.iter().map(|c| c.across_m).collect());
            let counts = [rep.cards.len(), rep.inside(), rep.painted()];
            line(species(t).key, &format!("v{}", r.variant), format!("{:.1}", r.height_m), format!("{:.2}", r.leaf_scale), &g, counts, [&length, &across], r.leaf_max_m);
            all_g.extend(g);
            all_l.extend(length);
            all_a.extend(across);
        }
        let counts = of.iter().fold([0; 3], |a, r| [a[0] + r.report.cards.len(), a[1] + r.report.inside(), a[2] + r.report.painted()]);
        line(species(t).key, "**all**", "-".into(), "-".into(), &sorted(all_g), counts, [&sorted(all_l), &sorted(all_a)], of.first().and_then(|r| r.leaf_max_m));
    }
    s
}

/// The census by the near level's leaf scale (the crown search's, `card_geo`): true size (1.0),
/// the largest any variant has (where the search stopped at its cap), and between; per group the
/// variants, the range of their gap p50 and their worst gap (mm).
pub fn scale_table(rows: &[VariantAttach]) -> String {
    let top = rows.iter().map(|r| r.leaf_scale).fold(f64::NEG_INFINITY, f64::max);
    let groups: [(String, Box<dyn Fn(f64) -> bool>); 3] = [
        ("1.00 (true size)".into(), Box::new(|s| s <= 1.0 + 1e-9)),
        (format!("over 1.00, under {top:.2}"), Box::new(move |s| s > 1.0 + 1e-9 && s < top - 1e-9)),
        (format!("{top:.2} (the largest)"), Box::new(move |s| s >= top - 1e-9 && s > 1.0 + 1e-9)),
    ];
    let mut s = String::from("| near leaf scale | variants | gap p50 mm, least - most | worst gap mm, least - most |\n|---|---|---|---|\n");
    for (name, keep) in &groups {
        let of: Vec<&VariantAttach> = rows.iter().filter(|r| keep(r.leaf_scale)).collect();
        let p50 = sorted(of.iter().map(|r| quantile(&r.report.gaps(), 0.5)).collect());
        let worst = sorted(of.iter().map(|r| r.report.worst_m()).collect());
        let range = |v: &[f64]| if v.is_empty() { "-".to_string() } else { format!("{:.1} - {:.1}", 1e3 * v[0], 1e3 * v[v.len() - 1]) };
        s += &format!("| {name} | {} | {} | {} |\n", of.len(), range(&p50), range(&worst));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vert(m: &mut EzMesh, p: V3, n: V3, uv: [f64; 2], part: u8) -> u32 {
        m.positions.push(p.map(|v| v as f32));
        m.normals.push(n.map(|v| v as f32));
        m.uvs.push(uv.map(|v| v as f32));
        m.colors.push([1.0; 3]);
        m.part.push(part);
        m.positions.len() as u32 - 1
    }

    /// A card: a flat quad (u across, v up its stem) in the plane z = `at[2]`, its bottom edge's
    /// middle at `at`, `w` wide and `h` tall.
    fn add_card(m: &mut EzMesh, at: V3, w: f64, h: f64) {
        let [x, y, z] = at;
        let base = m.positions.len() as u32;
        for (p, uv) in [([x - w / 2.0, y, z], [0.0, 0.0]), ([x + w / 2.0, y, z], [1.0, 0.0]), ([x + w / 2.0, y + h, z], [1.0, 1.0]), ([x - w / 2.0, y + h, z], [0.0, 1.0])] {
            vert(m, p, [0.0, 0.0, 1.0], uv, 1);
        }
        m.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// A wood tube open at both ends (radius `r`, 16 sides, along y from 0 to 2 m, outward
    /// vertex normals, its seam column repeated for the texture), then each card (x, y, w, h)
    /// standing on (x, y, 0).
    fn tube_with_cards(r: f64, cards: &[(f64, f64, f64, f64)]) -> EzMesh {
        let mut m = EzMesh::default();
        let sides = 16;
        for ring in 0..2 {
            for k in 0..=sides {
                let a = std::f64::consts::TAU * k as f64 / sides as f64;
                let (s, c) = a.sin_cos();
                vert(&mut m, [r * c, 2.0 * ring as f64, r * s], [c, 0.0, s], [k as f64 / sides as f64, ring as f64], 0);
            }
        }
        for k in 0..sides as u32 {
            let (a, b) = (k, k + sides as u32 + 1);
            m.indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
        for &(x, y, w, h) in cards {
            add_card(&mut m, [x, y, 0.0], w, h);
        }
        m
    }

    /// A closed wood cube of half side `h` round the origin, each face its own four vertices with
    /// the face's normal (split normals, as a hard edge is drawn), then each card standing on its
    /// point, 4 x 6 cm.
    fn cube_with_cards(h: f64, cards: &[V3]) -> EzMesh {
        let mut m = EzMesh::default();
        for axis in 0..3 {
            for sign in [-1.0, 1.0] {
                let n: V3 = std::array::from_fn(|k| if k == axis { sign } else { 0.0 });
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                let corner = |a: f64, b: f64| -> V3 { std::array::from_fn(|k| if k == axis { sign * h } else if k == u { a * h } else if k == v { b * h } else { 0.0 }) };
                let q = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
                let i = q.map(|p| vert(&mut m, p, n, [0.0, 0.0], 0));
                // wound counter-clockwise seen from outside
                if dot(cross(sub(q[1], q[0]), sub(q[2], q[0])), n) > 0.0 {
                    m.indices.extend_from_slice(&[i[0], i[1], i[2], i[0], i[2], i[3]]);
                } else {
                    m.indices.extend_from_slice(&[i[0], i[2], i[1], i[0], i[3], i[2]]);
                }
            }
        }
        for &at in cards {
            add_card(&mut m, at, 0.04, 0.06);
        }
        m
    }

    /// Cards whose stalks stand 0, 3 and 10 mm off the bark of a 5 cm tube measure that (the
    /// tube's 16 flat sides are within 0.2 mm of the circle at those points), one inside the wood
    /// measures 0 and is counted inside, and only the 10 mm one is over 5 mm.
    #[test]
    fn stalk_gaps_are_measured_to_the_drawn_bark() {
        let r = 0.05;
        // on the +x side, at a vertex of the 16-gon (angle 0), so the side's flat is not in play
        let cards = [(r, 1.0, 0.04, 0.06), (r + 0.003, 1.0, 0.04, 0.06), (r + 0.010, 1.2, 0.04, 0.06), (0.0, 1.5, 0.04, 0.06)];
        let rep = check(&tube_with_cards(r, &cards), Some(0.18));
        assert_eq!(rep.cards.len(), 4);
        assert_eq!(rep.wood_triangles, 32);
        let g: Vec<f64> = rep.cards.iter().map(|c| c.gap_m).collect();
        assert!(g[0] < 1e-6, "on the bark: {:.4} mm", g[0] * 1e3);
        assert!((g[1] - 0.003).abs() < 2e-4, "3 mm: {:.4} mm", g[1] * 1e3);
        assert!((g[2] - 0.010).abs() < 2e-4, "10 mm: {:.4} mm", g[2] * 1e3);
        assert_eq!(g[3], 0.0, "inside the wood");
        // (the first stalk is on the bark to f32 rounding, a nanometre either side)
        assert_eq!(rep.cards[1..].iter().map(|c| c.inside).collect::<Vec<_>>(), [false, false, true]);
        let s = rep.cards[0].stalk;
        assert!(len(sub(s, [r, 1.0, 0.0])) < 1e-6, "the bottom edge's middle: {s:?}");
        assert_eq!((rep.over(MAX_GAP_M), rep.painted()), (1, 0));
        assert!(!rep.passes());
        let ok = check(&tube_with_cards(r, &cards[..2]), Some(0.18));
        assert!(ok.passes());
    }

    /// Past a tube's open end nothing is inside: a stalk 10 mm beyond the rim and 1 mm in from
    /// the bark measures its distance to the rim, where the vertex normal there (pointing out of
    /// the side) would have put it inside and passed it at 0.
    #[test]
    fn past_an_open_end_is_not_inside() {
        let r = 0.05;
        let rep = check(&tube_with_cards(r, &[(r - 0.001, 2.010, 0.04, 0.06)]), Some(0.18));
        let c = rep.cards[0];
        assert!(!c.inside, "judged inside past the open end");
        // the rim's 16-gon side runs inward from the vertex at angle 0: 0.98 mm off it, 10 mm up
        assert!((c.gap_m - 0.01005).abs() < 1e-4, "{:.3} mm", c.gap_m * 1e3);
        assert_eq!(rep.over(MAX_GAP_M), 1);
        // the same stalk 10 mm below the rim, inside the tube's side, is inside
        let below = check(&tube_with_cards(r, &[(r - 0.001, 1.990, 0.04, 0.06)]), Some(0.18));
        assert!(below.cards[0].inside && below.cards[0].gap_m == 0.0);
    }

    /// A closed box with split normals (a hard edge): stalks outside it near an edge and a corner
    /// measure their distance, stalks inside near an edge and a corner are inside, wound either
    /// way round (the winding number's sign follows the winding, its size does not).
    #[test]
    fn split_normal_edges_and_corners_are_judged_by_their_faces() {
        let h = 0.5;
        let cards = [[h + 0.003, h + 0.004, 0.1], [h + 0.002, h + 0.002, h + 0.001], [h - 0.001, h - 0.002, 0.0], [h - 0.01, h - 0.01, h - 0.01]];
        let mut m = cube_with_cards(h, &cards);
        let rep = check(&m, None);
        let g: Vec<f64> = rep.cards.iter().map(|c| c.gap_m).collect();
        assert!((g[0] - 0.005).abs() < 1e-6, "off the edge: {:.4} mm", g[0] * 1e3);
        assert!((g[1] - 0.003).abs() < 1e-6, "off the corner: {:.4} mm", g[1] * 1e3);
        assert_eq!(rep.cards.iter().map(|c| c.inside).collect::<Vec<_>>(), [false, false, true, true]);
        assert_eq!((g[2], g[3]), (0.0, 0.0));
        // the same box wound the other way round
        for t in m.indices[..36].chunks_exact_mut(3) {
            t.swap(1, 2);
        }
        assert_eq!(check(&m, None).cards.iter().map(|c| (c.inside, (c.gap_m * 1e6).round())).collect::<Vec<_>>(), rep.cards.iter().map(|c| (c.inside, (c.gap_m * 1e6).round())).collect::<Vec<_>>());
    }

    /// Normals that point the wrong way (as a thin twig's long triangles' do) never pass a stalk:
    /// with every vertex normal turned into the tube, a stalk 10 mm outside it is behind them all
    /// but the wood does not wind round it, so it measures its 10 mm; one inside then measures
    /// its depth (a false fail, never a false pass).
    #[test]
    fn wrong_normals_never_pass_an_outside_stalk() {
        let r = 0.05;
        let mut m = tube_with_cards(r, &[(r + 0.010, 1.0, 0.04, 0.06), (r - 0.002, 1.2, 0.04, 0.06)]);
        for (n, part) in m.normals.iter_mut().zip(&m.part) {
            if *part == 0 {
                *n = n.map(|v| -v);
            }
        }
        let rep = check(&m, None);
        let c = rep.cards[0];
        assert!(!c.inside && (c.gap_m - 0.010).abs() < 2e-4, "{:.3} mm, inside {}", c.gap_m * 1e3, c.inside);
        let d = rep.cards[1];
        assert!(!d.inside && (d.gap_m - 0.002).abs() < 2e-4, "{:.3} mm, inside {}", d.gap_m * 1e3, d.inside);
    }

    /// A card 0.5 m wide and 0.4 m tall whose stalk point sits on the bark has no gap but still
    /// reports as leaves painted on a card (longer and wider than the longest leaf); with no leaf
    /// size, it is not judged.
    #[test]
    fn a_wide_card_on_the_wood_is_painted_leaves() {
        let rep = check(&tube_with_cards(0.05, &[(0.05, 1.0, 0.5, 0.4)]), Some(0.18));
        let c = rep.cards[0];
        assert!(c.gap_m < 1e-6 && c.painted);
        assert!((c.length_m - 0.4).abs() < 1e-6 && (c.across_m - 0.5).abs() < 1e-6, "{} x {}", c.length_m, c.across_m);
        assert_eq!(rep.painted(), 1);
        assert!(!rep.passes());
        assert!(!check(&tube_with_cards(0.05, &[(0.05, 1.0, 0.5, 0.4)]), None).cards[0].painted);
    }

    /// One leaf at its true size is not painted: a London plane card as long and as wide as the
    /// longest cited blade (0.18 m; its corner is 0.20 m from the stalk point) passes; one a
    /// centimetre longer, or a centimetre wider, is painted.
    #[test]
    fn a_true_size_leaf_card_is_not_painted() {
        let l = leaf_max_m(Taxon::LondonPlane).unwrap();
        let r = 0.05;
        let rep = check(&tube_with_cards(r, &[(r, 0.5, l, l), (r, 1.0, 0.1, l + 0.01), (r, 1.5, l + 0.01, 0.1)]), Some(l));
        assert_eq!(rep.cards.iter().map(|c| c.painted).collect::<Vec<_>>(), [false, true, true]);
        assert!((rep.cards[0].length_m - l).abs() < 1e-6 && (rep.cards[0].across_m - l).abs() < 1e-6);
        assert!(check(&tube_with_cards(r, &[(r, 0.5, l, l)]), Some(l)).passes());
    }

    /// A card far from any wood measures its true distance (the grid search goes past its first
    /// shells); a mesh with no wood measures infinity.
    #[test]
    fn far_cards_and_no_wood() {
        let rep = check(&tube_with_cards(0.05, &[(1.05, 1.0, 0.04, 0.06)]), None);
        assert!((rep.cards[0].gap_m - 1.0).abs() < 1e-3, "{}", rep.cards[0].gap_m);
        let mut leaves = tube_with_cards(0.05, &[(0.0, 0.0, 0.1, 0.1)]);
        leaves.indices.drain(..32 * 3);
        assert_eq!(check(&leaves, None).cards[0].gap_m, f64::INFINITY);
    }

    #[test]
    fn the_hero_species_have_a_cited_leaf_length() {
        for t in TAXA {
            let l = leaf_max_m(t).unwrap_or_else(|| panic!("{t:?}: no leaf length in the species table"));
            assert!((0.02..0.4).contains(&l), "{t:?}: {l} m");
        }
        assert_eq!(leaf_max_m(Taxon::LondonPlane), Some(0.18));
    }

    /// (`EO_ATTACH_OUT=<dir>` writes the tables and a JSON of every variant there.)
    /// The census of every grown variant's near level: it reports and does not fail on the 5 mm
    /// rule until V3 (today's clump cards hang to within `mesh::REHOME_REACH_M` of the bark and
    /// paint their leaves). It fails only when the check cannot measure: a variant with no
    /// cards, no wood, or a gap it could not find.
    #[test]
    fn arbor2_attachment_census_reports() {
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let rows = arbor2_census(threads).unwrap();
        assert_eq!(rows.len(), TAXA.len() * VARIANTS);
        for r in &rows {
            assert!(!r.report.cards.is_empty() && r.report.wood_triangles > 0, "{:?} v{}", r.taxon, r.variant);
            assert!(r.report.cards.iter().all(|c| c.gap_m.is_finite() && c.length_m > 0.0 && c.across_m > 0.0), "{:?} v{}", r.taxon, r.variant);
        }
        let (cards, over, painted, inside) = rows.iter().fold((0, 0, 0, 0), |a, r| (a.0 + r.report.cards.len(), a.1 + r.report.over(MAX_GAP_M), a.2 + r.report.painted(), a.3 + r.report.inside()));
        let worst = rows.iter().map(|r| r.report.worst_m()).fold(0.0, f64::max);
        let all = |f: fn(&CardAttach) -> f64| sorted(rows.iter().flat_map(|r| r.report.cards.iter().map(f)).collect());
        let (length, across) = (all(|c| c.length_m), all(|c| c.across_m));
        let summary = format!(
            "arbor2 near: {cards} cards, {inside} stalks judged inside the wood, {over} stalks over 5 mm, {painted} painted (length up the stem {:.2} - {:.2} m, across {:.2} - {:.2} m), worst {:.1} mm, {} of {} variants pass",
            length[0],
            length[length.len() - 1],
            across[0],
            across[across.len() - 1],
            worst * 1e3,
            rows.iter().filter(|r| r.report.passes()).count(),
            rows.len()
        );
        let table = format!("{summary}\n\n{}\nBy the near level's leaf scale:\n\n{}", census_table(&rows), scale_table(&rows));
        eprintln!("{table}");
        if let Some(dir) = std::env::var_os("EO_ATTACH_OUT").filter(|v| !v.is_empty()) {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("arbor2-attachment.md"), &table).unwrap();
            let json: Vec<serde_json::Value> = rows
                .iter()
                .map(|r| {
                    let g = r.report.gaps();
                    let length = sorted(r.report.cards.iter().map(|c| c.length_m).collect());
                    let across = sorted(r.report.cards.iter().map(|c| c.across_m).collect());
                    // the table's quantile rule
                    serde_json::json!({
                        "species": species(r.taxon).key, "variant": r.variant, "height_m": r.height_m, "leaf_scale": r.leaf_scale, "leaf_max_m": r.leaf_max_m,
                        "cards": r.report.cards.len(), "inside": r.report.inside(), "painted": r.report.painted(), "over_5mm": r.report.over(MAX_GAP_M),
                        "gap_p50_m": quantile(&g, 0.5), "gap_p90_m": quantile(&g, 0.9), "gap_max_m": r.report.worst_m(),
                        "length_p50_m": quantile(&length, 0.5), "across_p50_m": quantile(&across, 0.5),
                        "wood_triangles": r.report.wood_triangles, "passes": r.report.passes(),
                    })
                })
                .collect();
            std::fs::write(dir.join("arbor2-attachment.json"), serde_json::to_string_pretty(&json).unwrap()).unwrap();
        }
    }

    /// The rule itself: every grown variant's near stalks within 5 mm of drawn wood, no leaves
    /// painted on cards.
    #[test]
    #[ignore = "V3: today's grown trees hang clump cards to within mesh::REHOME_REACH_M (0.35 m) of the bark and paint their leaves on the cards; the 5 mm rule holds from V3 (leaves on their own twig nodes). The census test reports the numbers."]
    fn arbor2_near_stalks_end_on_drawn_wood() {
        let rows = arbor2_census(8).unwrap();
        let fails: Vec<String> = rows
            .iter()
            .filter(|r| !r.report.passes())
            .map(|r| format!("{} v{}: {} of {} stalks over 5 mm (worst {:.0} mm), {} painted", species(r.taxon).key, r.variant, r.report.over(MAX_GAP_M), r.report.cards.len(), r.report.worst_m() * 1e3, r.report.painted()))
            .collect();
        assert!(fails.is_empty(), "{} of {} variants fail:\n{}", fails.len(), rows.len(), fails.join("\n"));
    }

}
