//! (`--lot-surface`, parking plan stages P3-P5) The city's open-air car parks
//! drawn as paving with their stalls, instead of the aerial map's flat
//! asphalt tone on the terrain.
//!
//! Inputs, all in `public/data/sf/`:
//! - `sf-lots-parks.json.gz` `lots`: each car park's outline, holes and
//!   driveway mouths (OSM); garages (`building`, multi-storey, underground,
//!   rooftop) and kerbside bays (`street_side`, `lane`, `layby`) are left out.
//! - `sf-lot-survey.json.gz`: how the city's lots are laid out, measured from
//!   the stalls OSM maps one by one: per stall angle the drive aisle, the
//!   stall depth and the spacing along the row, and for the lots that hold
//!   mapped stalls their row direction and angle. No standard sets a San
//!   Francisco lot's aisle (`parking-lot-aisle-width-sf` is unverified), so
//!   the survey's medians are the layout's dimensions.
//! - The standards table (CBC Chapter 11B): how many accessible spaces a lot
//!   needs and their size and access aisle (`parking-accessible-*`).
//!
//! Layout (`solve`): rows run along the lot's row direction (the survey's,
//! else the long side of its smallest enclosing rectangle). Across the lot,
//! double-loaded aisles (row, aisle, row) repeat back to back, with one
//! single-loaded aisle where the remainder holds a row and an aisle, the
//! pattern centred in the lot. A stall is kept when it lies wholly inside the
//! outline (corners inside, no edge crossing, outside every hole) and clear of
//! every driveway mouth by an aisle width. The accessible spaces the CBC count
//! asks for replace the stalls nearest the first mouth, each with its 60 in
//! access aisle, shared by pairs.
//!
//! Stalls are drawn at their real (surveyed) size, like the cars and
//! buildings; the outline is on the scaled ground plan, so a lot holds more
//! stalls than the real one by the plan's area factor.
//!
//! Drawing (`LotSet::draw`): the outline is triangulated, each triangle cut to
//! the street tile and to the 8 m carpet's own triangles, and laid
//! `ground::SHOW_M` over the carpet (`StreetWorld::carpet_y`), so it follows
//! the drawn ground exactly; it is carriageway (the street asphalt's scans,
//! wear and wetness, walkable). Stall lines are marking strips one
//! `marking_lift` higher, cut the same way.

use crate::mesh::TileMesh;
use crate::{Layer, STREET_TILE_M};
use anyhow::{Context, Result, anyhow};
use eo_data::standards::{AccessibleCount, Rulebook};
use std::collections::HashMap;

type P = [f64; 2];

/// (`--lot-surface`, `--no-lot-oil`) Oil drips under the parked cars: look
/// values for the owner's used, aged look, set against the concept images of
/// SF lots and to be tuned on matched captures and reference photos (not
/// street standards). A stall drips with probability `OIL_SHARE`; its main
/// stain sits `OIL_AT` of the way from the aisle edge to the back (a nose-in
/// car's engine), a smaller one at the middle (the gearbox) half as often.
const OIL_SHARE: f64 = 0.7;
const OIL_AT: f64 = 0.72;
const OIL_RADIUS_M: [f64; 2] = [0.22, 0.55];
/// The stain's centre as a fraction of the asphalt's tint (darker is lower).
const OIL_DARK: [f64; 2] = [0.5, 0.82];
/// Points round a stain's ragged edge.
const OIL_RING: usize = 10;

/// One stall angle's surveyed dimensions, metres (the medians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StallDims {
    pub aisle: f64,
    pub depth: f64,
    /// Along the row.
    pub spacing: f64,
}

/// A lot's own survey (the lots that hold mapped stalls).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LotEvidence {
    pub angle: u32,
    /// The row direction, a unit vector (x east, z south).
    pub row: P,
    pub aisle: Option<f64>,
    pub depth: Option<f64>,
    pub spacing: Option<f64>,
}

/// `sf-lot-survey.json.gz`.
#[derive(Clone, Debug, Default)]
pub struct Survey {
    pub by_angle: HashMap<u32, StallDims>,
    pub lots: HashMap<String, LotEvidence>,
}

impl Survey {
    pub fn from_json(v: &serde_json::Value) -> Result<Self> {
        let median = |q: &serde_json::Value| q.as_array().and_then(|a| a.get(1)).and_then(|x| x.as_f64());
        let mut by_angle = HashMap::new();
        for (k, c) in v["city"].as_object().context("lot survey: no city")? {
            let angle: u32 = k.parse().context("lot survey: angle")?;
            if let (Some(aisle), Some(depth), Some(spacing)) = (median(&c["aisle"]), median(&c["depth"]), median(&c["spacing"])) {
                by_angle.insert(angle, StallDims { aisle, depth, spacing });
            }
        }
        let mut lots = HashMap::new();
        for l in v["lots"].as_array().context("lot survey: no lots")? {
            let (Some(osm), Some(angle), Some(row)) = (l["osm"].as_str(), l["angle"].as_u64(), l["row"].as_array()) else { continue };
            let (Some(rx), Some(rz)) = (row.first().and_then(|x| x.as_f64()), row.get(1).and_then(|x| x.as_f64())) else { continue };
            lots.insert(osm.to_string(), LotEvidence { angle: angle as u32, row: [rx, rz], aisle: l["aisle"].as_f64(), depth: l["depth"].as_f64(), spacing: l["spacing"].as_f64() });
        }
        Ok(Self { by_angle, lots })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StallKind {
    Regular,
    Accessible,
    Van,
}

#[derive(Clone, Debug)]
pub struct Stall {
    /// Front left, front right (on the aisle), back right, back left.
    pub corners: [P; 4],
    pub centre: P,
    /// Unit vector from the aisle line into the stall, perpendicular to the row
    /// (an angled stall's sides lean from it by the stall angle).
    pub inward: P,
    pub kind: StallKind,
}

#[derive(Clone, Debug, Default)]
pub struct LotLayout {
    pub stalls: Vec<Stall>,
    /// The accessible spaces' access aisles (hatched, CBC 11B-502.3).
    pub access_aisles: Vec<[P; 4]>,
    /// The stall angle laid (90, 60 or 45 degrees).
    pub angle: u32,
    /// The access aisles' hatching, at most this far apart along the aisle (CBC 11B-502.3.3), metres.
    pub hatch_spacing: f64,
    /// What the CBC count asked for, from the regular stalls laid.
    pub required: Option<AccessibleCount>,
    /// The drive aisles the rows face (each along the rows, between its rows' fronts).
    pub aisles: Vec<Aisle>,
}

/// A drive aisle: its centre line from `a` to `b` along the rows (the way an angled stall's
/// cars travel, `one_way`), over the stretch its stalls front, and its width. A 90 degree row's
/// aisle is two-way: its traffic keeps to the right half each way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aisle {
    pub a: P,
    pub b: P,
    pub width: f64,
    pub one_way: bool,
}

impl Aisle {
    /// Whether `s` fronts this aisle: the middle of its front a half aisle from the centre line,
    /// the stall on the far side of its front from the aisle.
    pub fn fronted_by(&self, s: &Stall) -> bool {
        let (t, l) = normalized(sub(self.b, self.a));
        if l < 1e-9 {
            return false;
        }
        let n = [-t[1], t[0]];
        let m = [(s.corners[0][0] + s.corners[1][0]) / 2.0, (s.corners[0][1] + s.corners[1][1]) / 2.0];
        let off = dot(sub(m, self.a), n);
        (off.abs() - self.width / 2.0).abs() < 0.05 && dot(s.inward, n) * off > 0.0
    }
}

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

fn normalized(v: P) -> (P, f64) {
    let l = v[0].hypot(v[1]);
    if l < 1e-12 { ([0.0, 0.0], 0.0) } else { ([v[0] / l, v[1] / l], l) }
}

/// The head of a straight lane-use arrow as a share of its length (CA MUTCD Figure 3B-21(CA)
/// gives the arrow's length, width and stem; the head's length INFERRED from the figure's
/// shape, as eo-street `bikeway::arrow`).
pub const ARROW_HEAD_SHARE: f64 = 0.38;

/// A straight arrow's outline, `len` long and `width` wide over its head, its stem `stem` wide:
/// tail at the origin, pointing along +x (the plan's own frame: x along, y across), counter-
/// clockwise.
pub fn arrow_outline(len: f64, width: f64, stem: f64) -> Vec<P> {
    let b = len * (1.0 - ARROW_HEAD_SHARE);
    let (s, h) = (stem / 2.0, width / 2.0);
    vec![[0.0, -s], [b, -s], [b, -h], [len, 0.0], [b, h], [b, s], [0.0, s]]
}

#[derive(Clone, Debug)]
pub struct Lot {
    pub osm: String,
    pub ring: Vec<P>,
    pub holes: Vec<Vec<P>>,
    pub mouths: Vec<P>,
    pub layout: LotLayout,
    /// The outline's triangles (earcut over the ring and holes).
    tris: Vec<[P; 3]>,
}

/// Every drawn car park, by the street tiles it reaches.
#[derive(Clone, Debug, Default)]
pub struct LotSet {
    pub lots: Vec<Lot>,
    by_tile: HashMap<(i32, i32), Vec<u32>>,
}

fn pairs(v: &serde_json::Value, s: f64) -> Vec<P> {
    let f: Vec<f64> = v.as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
    let mut out: Vec<P> = f.chunks_exact(2).map(|c| [c[0] * s, c[1] * s]).collect();
    if out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

impl LotSet {
    /// The car parks of `sf-lots-parks.json.gz` laid out from `sf-lot-survey.json.gz`, on the plan scaled by `s`.
    pub fn load(paths: &eo_data::DataPaths, rb: &Rulebook, s: f64) -> Result<Self> {
        let read = |name: &str| -> Result<serde_json::Value> {
            let p = paths.sf(name);
            serde_json::from_slice(&eo_data::read_maybe_gzip(&p)?).with_context(|| format!("parsing {}", p.display()))
        };
        let survey = Survey::from_json(&read("sf-lot-survey.json.gz")?)?;
        let parks = read("sf-lots-parks.json.gz")?;
        let mut set = LotSet::default();
        for l in parks["lots"].as_array().context("sf-lots-parks: no lots")? {
            let kind = l["parking"].as_str().unwrap_or("");
            if l["building"].as_bool().unwrap_or(false) || matches!(kind, "multi-storey" | "underground" | "rooftop" | "street_side" | "lane" | "layby") {
                continue;
            }
            let ring = pairs(&l["polygon"], s);
            if ring.len() < 3 {
                continue;
            }
            let holes: Vec<Vec<P>> = l["holes"].as_array().map(|a| a.iter().map(|h| pairs(h, s)).filter(|h| h.len() >= 3).collect()).unwrap_or_default();
            let mouths: Vec<P> = l["mouths"].as_array().map(|a| a.iter().filter_map(|m| Some([m["x"].as_f64()? * s, m["z"].as_f64()? * s])).collect()).unwrap_or_default();
            let osm = l["osm"].as_str().unwrap_or("").to_string();
            let layout = solve(&ring, &holes, &mouths, survey.lots.get(&osm), &survey, rb)?;
            let tris = triangulate(&ring, &holes);
            set.push(Lot { osm, ring, holes, mouths, layout, tris });
        }
        Ok(set)
    }

    fn push(&mut self, lot: Lot) {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for p in &lot.ring {
            lo = [lo[0].min(p[0]), lo[1].min(p[1])];
            hi = [hi[0].max(p[0]), hi[1].max(p[1])];
        }
        let id = self.lots.len() as u32;
        for tz in (lo[1] / STREET_TILE_M).floor() as i32..=(hi[1] / STREET_TILE_M).floor() as i32 {
            for tx in (lo[0] / STREET_TILE_M).floor() as i32..=(hi[0] / STREET_TILE_M).floor() as i32 {
                self.by_tile.entry((tx, tz)).or_default().push(id);
            }
        }
        self.lots.push(lot);
    }

    /// Stalls laid in every lot.
    pub fn stall_count(&self) -> usize {
        self.lots.iter().map(|l| l.layout.stalls.len()).sum()
    }

    /// The lots that reach street tile `key`.
    pub fn in_tile(&self, key: (i32, i32)) -> impl Iterator<Item = &Lot> {
        self.by_tile.get(&key).into_iter().flatten().map(|&i| &self.lots[i as usize])
    }

    /// Draw the paving and stall lines of every lot reaching tile `key`, cut to
    /// the tile: `carpet` is the drawn 8 m ground (`StreetWorld::carpet_y`),
    /// `cell` its spacing and `origin` its grid origin; the paving stands
    /// `surface_lift` over it and the paint `paint_lift` over the paving.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&self, key: (i32, i32), m: &mut TileMesh, carpet: &dyn Fn(f64, f64) -> f64, cell: f64, origin: P, surface_lift: f64, paint_lift: f64, line_width: Option<f64>, oil: bool) {
        let tile = [key.0 as f64 * STREET_TILE_M, key.1 as f64 * STREET_TILE_M];
        let paper = crate::material::StreetMaterial::get();
        let white = paper.tint("markingWhite");
        for lot in self.in_tile(key) {
            let asphalt = paper.carriageway_tint(&lot.osm, None, "service");
            for t in &lot.tris {
                for piece in cut_to_carpet(&clip_to_square(t, tile, STREET_TILE_M), cell, origin) {
                    let y = |p: P| carpet(p[0], p[1]) + surface_lift;
                    for k in 1..piece.len() - 1 {
                        let (a, b, c) = (piece[0], piece[k], piece[k + 1]);
                        m.tri(Layer::Carriageway, [[a[0], y(a), a[1]], [b[0], y(b), b[1]], [c[0], y(c), c[1]]], [asphalt; 3]);
                    }
                }
            }
            if oil {
                // half a paint lift over the paving: under the stall lines, over the asphalt
                draw_oil(lot, tile, m, carpet, cell, origin, surface_lift + paint_lift / 2.0, asphalt);
            }
            let Some(w) = line_width else { continue };
            for (a, b) in stall_lines(&lot.layout) {
                let d = [b[0] - a[0], b[1] - a[1]];
                let len = d[0].hypot(d[1]);
                if len < 1e-6 {
                    continue;
                }
                let n = [-d[1] / len * w / 2.0, d[0] / len * w / 2.0];
                let quad = vec![[a[0] - n[0], a[1] - n[1]], [b[0] - n[0], b[1] - n[1]], [b[0] + n[0], b[1] + n[1]], [a[0] + n[0], a[1] + n[1]]];
                let across = |p: P| ((((p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1]) / (w * w / 4.0)) * 0.5 + 0.5) as f32;
                for piece in cut_to_carpet(&clip_poly_to_square(&quad, tile, STREET_TILE_M), cell, origin) {
                    let y = |p: P| carpet(p[0], p[1]) + surface_lift + paint_lift;
                    for k in 1..piece.len() - 1 {
                        let (p0, p1, p2) = (piece[0], piece[k], piece[k + 1]);
                        m.tri_kerb(Layer::Marking, [[p0[0], y(p0), p0[1]], [p1[0], y(p1), p1[1]], [p2[0], y(p2), p2[1]]], [white; 3], [across(p0), across(p1), across(p2)]);
                    }
                }
            }
        }
    }
}

/// A 0..1 draw from a lot's stall and a salt.
fn unit(lot: &str, stall: usize, salt: &str) -> f64 {
    crate::hash32(&format!("{lot}|{stall}|{salt}")) as f64 / 4294967296.0
}

/// The oil stains of every stall of `lot` reaching the tile at `tile`: soft
/// fans, darkest at the centre (`OIL_DARK` of the asphalt tint) and the
/// asphalt's own tint at a ragged rim, cut to the tile and the carpet and laid `lift` over it.
#[allow(clippy::too_many_arguments)]
fn draw_oil(lot: &Lot, tile: P, m: &mut TileMesh, carpet: &dyn Fn(f64, f64) -> f64, cell: f64, origin: P, lift: f64, asphalt: [u8; 3]) {
    let shade = |k: f64| asphalt.map(|v| (v as f64 * k).round().clamp(0.0, 255.0) as u8);
    for (i, st) in lot.layout.stalls.iter().enumerate() {
        if unit(&lot.osm, i, "oil") >= OIL_SHARE {
            continue;
        }
        let [fl, fr, br, bl] = st.corners;
        let front = [(fl[0] + fr[0]) / 2.0, (fl[1] + fr[1]) / 2.0];
        let back = [(bl[0] + br[0]) / 2.0, (bl[1] + br[1]) / 2.0];
        let mut stains = vec![(OIL_AT, 1.0)];
        if unit(&lot.osm, i, "oil-mid") < OIL_SHARE / 2.0 {
            stains.push((0.5, 0.6));
        }
        for (n, (at, size)) in stains.into_iter().enumerate() {
            let jitter = (unit(&lot.osm, i, &format!("oil-at-{n}")) - 0.5) * 0.12;
            let side = (unit(&lot.osm, i, &format!("oil-side-{n}")) - 0.5) * 0.3;
            let t = at + jitter;
            let c0 = [front[0] + (back[0] - front[0]) * t, front[1] + (back[1] - front[1]) * t];
            let across = [fr[0] - fl[0], fr[1] - fl[1]];
            let c = [c0[0] + across[0] * side, c0[1] + across[1] * side];
            let r = size * (OIL_RADIUS_M[0] + (OIL_RADIUS_M[1] - OIL_RADIUS_M[0]) * unit(&lot.osm, i, &format!("oil-r-{n}")));
            let dark = OIL_DARK[0] + (OIL_DARK[1] - OIL_DARK[0]) * unit(&lot.osm, i, &format!("oil-k-{n}"));
            // stretched along the stall (a drip trail under a parked car), ragged at the rim
            let al = (back[0] - front[0]).hypot(back[1] - front[1]).max(1e-9);
            let ax = [(back[0] - front[0]) / al, (back[1] - front[1]) / al];
            let ay = [-ax[1], ax[0]];
            let ring: Vec<P> = (0..OIL_RING)
                .map(|k| {
                    let a = k as f64 / OIL_RING as f64 * std::f64::consts::TAU;
                    let rr = r * (0.7 + 0.6 * unit(&lot.osm, i, &format!("oil-ring-{n}-{k}")));
                    let (u, v) = (a.cos() * rr * 1.25, a.sin() * rr);
                    [c[0] + ax[0] * u + ay[0] * v, c[1] + ax[1] * u + ay[1] * v]
                })
                .collect();
            let colour = |p: P| {
                let q = [p[0] - c[0], p[1] - c[1]];
                let d = (dot(q, ax) / 1.25).hypot(dot(q, ay)) / (r * 1.3);
                let s = d.clamp(0.0, 1.0);
                shade(dark + (1.0 - dark) * s * s * (3.0 - 2.0 * s))
            };
            for k in 0..OIL_RING {
                let tri = [c, ring[k], ring[(k + 1) % OIL_RING]];
                for piece in cut_to_carpet(&clip_to_square(&tri, tile, STREET_TILE_M), cell, origin) {
                    let y = |p: P| carpet(p[0], p[1]) + lift;
                    for j in 1..piece.len() - 1 {
                        let (a, b, d) = (piece[0], piece[j], piece[j + 1]);
                        m.tri(Layer::Carriageway, [[a[0], y(a), a[1]], [b[0], y(b), b[1]], [d[0], y(d), d[1]]], [colour(a), colour(b), colour(d)]);
                    }
                }
            }
        }
    }
}

/// The painted lines of a layout as segments: each stall's two sides (shared
/// sides once), and the border and hatching of each access aisle.
pub fn stall_lines(layout: &LotLayout) -> Vec<(P, P)> {
    let mut out: Vec<(P, P)> = vec![];
    let key = |a: P, b: P| {
        let r = |v: f64| (v * 20.0).round() as i64;
        let (p, q) = ((r(a[0]), r(a[1])), (r(b[0]), r(b[1])));
        if p <= q { (p, q) } else { (q, p) }
    };
    let mut seen = std::collections::HashSet::new();
    for s in &layout.stalls {
        let [fl, fr, br, bl] = s.corners;
        for (a, b) in [(fl, bl), (fr, br)] {
            if seen.insert(key(a, b)) {
                out.push((a, b));
            }
        }
    }
    for q in &layout.access_aisles {
        for k in 0..4 {
            if seen.insert(key(q[k], q[(k + 1) % 4])) {
                out.push((q[k], q[(k + 1) % 4]));
            }
        }
        // diagonal hatching across the aisle, no further apart along it than the CBC's maximum
        let (a, b, c, d) = (q[0], q[1], q[2], q[3]);
        let l = (d[0] - a[0]).hypot(d[1] - a[1]);
        if layout.hatch_spacing <= 0.0 {
            continue;
        }
        let n = (l / layout.hatch_spacing).ceil().max(1.0) as usize;
        for i in 0..n {
            let t0 = i as f64 / n as f64;
            let t1 = (i as f64 + 1.0) / n as f64;
            let p = [a[0] + (d[0] - a[0]) * t0, a[1] + (d[1] - a[1]) * t0];
            let r = [b[0] + (c[0] - b[0]) * t1, b[1] + (c[1] - b[1]) * t1];
            out.push((p, r));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The solver
// ---------------------------------------------------------------------------

fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn inside(p: P, ring: &[P]) -> bool {
    let mut c = false;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
        j = i;
    }
    c
}

fn cross(o: P, a: P, b: P) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Whether segments ab and cd cross (properly or touching).
fn segs_cross(a: P, b: P, c: P, d: P) -> bool {
    let (d1, d2, d3, d4) = (cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d));
    ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0))
}

fn seg_point_dist(p: P, a: P, b: P) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = dot(d, d);
    let t = if l2 > 0.0 { (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - a[0] - d[0] * t).hypot(p[1] - a[1] - d[1] * t)
}

/// A quad wholly inside the outline and outside every hole.
fn quad_fits(q: &[P; 4], ring: &[P], holes: &[Vec<P>]) -> bool {
    if !q.iter().all(|&p| inside(p, ring)) {
        return false;
    }
    if holes.iter().any(|h| q.iter().any(|&p| inside(p, h)) || h.iter().any(|&p| inside(p, &q[..]))) {
        return false;
    }
    for poly in std::iter::once(ring).chain(holes.iter().map(|h| h.as_slice())) {
        for i in 0..poly.len() {
            let (c, d) = (poly[i], poly[(i + 1) % poly.len()]);
            for k in 0..4 {
                if segs_cross(q[k], q[(k + 1) % 4], c, d) {
                    return false;
                }
            }
        }
    }
    true
}

fn quad_dist(p: P, q: &[P; 4]) -> f64 {
    if inside(p, &q[..]) {
        return 0.0;
    }
    (0..4).map(|k| seg_point_dist(p, q[k], q[(k + 1) % 4])).fold(f64::MAX, f64::min)
}

/// The direction of the long side of the smallest rectangle round `ring`.
fn long_axis(ring: &[P]) -> P {
    let mut best = (f64::MAX, [1.0, 0.0]);
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let l = (b[0] - a[0]).hypot(b[1] - a[1]);
        if l < 1e-6 {
            continue;
        }
        let u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
        let v = [-u[1], u[0]];
        let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &p in ring {
            u0 = u0.min(dot(p, u));
            u1 = u1.max(dot(p, u));
            v0 = v0.min(dot(p, v));
            v1 = v1.max(dot(p, v));
        }
        let area = (u1 - u0) * (v1 - v0);
        if area < best.0 {
            best = (area, if u1 - u0 >= v1 - v0 { u } else { v });
        }
    }
    best.1
}

/// Lay out one lot (see the module docs). Deterministic: the same inputs give the same stalls.
pub fn solve(ring: &[P], holes: &[Vec<P>], mouths: &[P], ev: Option<&LotEvidence>, survey: &Survey, rb: &Rulebook) -> Result<LotLayout> {
    let angle = ev.map(|e| e.angle).filter(|a| survey.by_angle.contains_key(a)).unwrap_or(90);
    let city = *survey.by_angle.get(&angle).ok_or_else(|| anyhow!("lot survey has no {angle} degree stalls"))?;
    let dims = StallDims {
        aisle: ev.and_then(|e| e.aisle).unwrap_or(city.aisle),
        depth: ev.and_then(|e| e.depth).unwrap_or(city.depth),
        spacing: ev.and_then(|e| e.spacing).unwrap_or(city.spacing),
    };
    let u = match ev {
        Some(e) if e.row[0].hypot(e.row[1]) > 0.5 => {
            let l = e.row[0].hypot(e.row[1]);
            [e.row[0] / l, e.row[1] / l]
        }
        _ => long_axis(ring),
    };
    let v = [-u[1], u[0]];
    let world = |a: f64, b: f64| [u[0] * a + v[0] * b, u[1] * a + v[1] * b];
    let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for &p in ring {
        u0 = u0.min(dot(p, u));
        u1 = u1.max(dot(p, u));
        v0 = v0.min(dot(p, v));
        v1 = v1.max(dot(p, v));
    }
    // Bands across the lot: (front line, +1 if the stall runs toward +v from its front).
    let module = 2.0 * dims.depth + dims.aisle;
    let width = v1 - v0;
    let doubles = (width / module).floor() as usize;
    let single = width - doubles as f64 * module >= dims.depth + dims.aisle;
    let used = doubles as f64 * module + if single { dims.depth + dims.aisle } else { 0.0 };
    let mut at = v0 + (width - used) / 2.0;
    let mut bands: Vec<(f64, f64)> = vec![];
    let mut centres: Vec<f64> = vec![]; // the aisles' centre lines (v)
    for _ in 0..doubles {
        bands.push((at + dims.depth, -1.0)); // stall from the aisle back toward -v
        bands.push((at + dims.depth + dims.aisle, 1.0)); // across the aisle, back toward +v
        centres.push(at + dims.depth + dims.aisle / 2.0);
        at += module;
    }
    if single {
        bands.push((at + dims.depth, -1.0));
        centres.push(at + dims.depth + dims.aisle / 2.0);
    }
    // An angled stall's back is shifted along the row by depth / tan(angle).
    let shift = if angle >= 90 { 0.0 } else { dims.depth / (angle as f64).to_radians().tan() };
    let mut stalls = vec![];
    for &(front, dir) in &bands {
        let back = front + dir * dims.depth;
        let n = ((u1 - u0) / dims.spacing).floor() as i64 + 2;
        for k in -1..n {
            let a = u0 + k as f64 * dims.spacing;
            let b = a + dims.spacing;
            let corners = [world(a, front), world(b, front), world(b + shift, back), world(a + shift, back)];
            if !quad_fits(&corners, ring, holes) {
                continue;
            }
            if mouths.iter().any(|&m| quad_dist(m, &corners) < dims.aisle) {
                continue;
            }
            let centre = [(corners[0][0] + corners[2][0]) / 2.0, (corners[0][1] + corners[2][1]) / 2.0];
            stalls.push(Stall { corners, centre, inward: [v[0] * dir, v[1] * dir], kind: StallKind::Regular });
        }
    }
    // each aisle over the stretch its stalls front (an angled row's cars travel +u: its stalls'
    // backs lie that way along the row from their fronts)
    let aisles = centres
        .iter()
        .filter_map(|&c| {
            let along = stalls.iter().filter(|s| (dot(s.corners[0], v) - c).abs() <= dims.aisle / 2.0 + 0.01).flat_map(|s| [dot(s.corners[0], u), dot(s.corners[1], u)]);
            let (lo, hi) = along.fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x), hi.max(x)));
            (hi > lo).then(|| Aisle { a: world(lo, c), b: world(hi, c), width: dims.aisle, one_way: angle < 90 })
        })
        .collect();
    let hatch_spacing = rb.parking_accessible_aisle()?.hatch_spacing_max;
    let mut layout = LotLayout { stalls, access_aisles: vec![], angle, hatch_spacing, required: None, aisles };
    if !layout.stalls.is_empty() {
        place_accessible(&mut layout, ring, holes, mouths, &dims, u, shift, rb)?;
    }
    Ok(layout)
}

/// Replace the stalls nearest the first mouth (else the lot's middle) with
/// the CBC count of accessible spaces and their access aisles (one aisle per
/// pair), each space as long as the CBC asks even where the surveyed stall is
/// shorter (its front then stands into the drive aisle).
#[allow(clippy::too_many_arguments)]
fn place_accessible(layout: &mut LotLayout, ring: &[P], holes: &[Vec<P>], mouths: &[P], dims: &StallDims, row_u: P, shift: f64, rb: &Rulebook) -> Result<()> {
    let need = rb.parking_accessible_required(layout.stalls.len() as u32)?;
    layout.required = Some(need);
    let space = rb.parking_accessible_space()?;
    let aisle = rb.parking_accessible_aisle()?.width;
    let sin = (layout.angle as f64).to_radians().sin();
    let target = mouths.first().copied().unwrap_or_else(|| {
        let n = ring.len() as f64;
        [ring.iter().map(|p| p[0]).sum::<f64>() / n, ring.iter().map(|p| p[1]).sum::<f64>() / n]
    });
    // Rows of consecutive stalls: same front line and inward direction, spaced one spacing apart.
    let mut order: Vec<usize> = (0..layout.stalls.len()).collect();
    let row_key = |s: &Stall| {
        let along = [-s.inward[1], s.inward[0]];
        ((dot(s.corners[0], s.inward) * 10.0).round() as i64, (s.inward[0] * 1000.0).round() as i64, (s.inward[1] * 1000.0).round() as i64, (dot(s.corners[0], along) / dims.spacing).round() as i64)
    };
    order.sort_by_key(|&i| row_key(&layout.stalls[i]));
    let mut runs: Vec<Vec<usize>> = vec![];
    for &i in &order {
        let k = row_key(&layout.stalls[i]);
        match runs.last_mut() {
            Some(r) if {
                let p = row_key(&layout.stalls[*r.last().unwrap()]);
                (p.0, p.1, p.2) == (k.0, k.1, k.2) && k.3 - p.3 == 1
            } => r.push(i),
            _ => runs.push(vec![i]),
        }
    }
    let dist = |i: usize| {
        let c = layout.stalls[i].centre;
        (c[0] - target[0]).hypot(c[1] - target[1])
    };
    runs.sort_by(|a, b| {
        let da = a.iter().map(|&i| dist(i)).fold(f64::MAX, f64::min);
        let db = b.iter().map(|&i| dist(i)).fold(f64::MAX, f64::min);
        da.total_cmp(&db)
    });
    // the widths along the row, in order: space, aisle, space, space, aisle, space, ...
    let mut left = need.accessible;
    let mut vans = need.van;
    let mut remove: Vec<usize> = vec![];
    let mut added: Vec<Stall> = vec![];
    let length = space.length.max(dims.depth);
    let front_out = length - dims.depth; // how far a space's front stands into the drive aisle
    for run in &runs {
        if left == 0 {
            break;
        }
        // fill from the run's end nearest the target, group after group along it
        let mut run = run.clone();
        if dist(run[0]) > dist(*run.last().unwrap()) {
            run.reverse();
        }
        let first = &layout.stalls[run[0]];
        let edge = [first.corners[1][0] - first.corners[0][0], first.corners[1][1] - first.corners[0][1]];
        let el = edge[0].hypot(edge[1]);
        let forward = run.len() < 2 || {
            let n = &layout.stalls[run[1]];
            dot([n.centre[0] - first.centre[0], n.centre[1] - first.centre[1]], edge) >= 0.0
        };
        let along = if forward { [edge[0] / el, edge[1] / el] } else { [-edge[0] / el, -edge[1] / el] };
        let inward = first.inward;
        let mut pos = 0;
        while left > 0 {
            // up to two spaces sharing one aisle: space, aisle, space (or space, aisle)
            let mut widths: Vec<(f64, Option<StallKind>)> = vec![];
            let (mut l2, mut v2) = (left, vans);
            for n in 0..2 {
                if l2 == 0 {
                    break;
                }
                let kind = if v2 > 0 { StallKind::Van } else { StallKind::Accessible };
                if n == 1 {
                    widths.push((aisle / sin, None));
                }
                widths.push((if kind == StallKind::Van { space.van_width } else { space.car_width } / sin, Some(kind)));
                if kind == StallKind::Van {
                    v2 -= 1;
                }
                l2 -= 1;
            }
            if widths.len() == 1 {
                widths.push((aisle / sin, None));
            }
            let total: f64 = widths.iter().map(|w| w.0).sum();
            let k = (total / dims.spacing).ceil() as usize;
            if pos + k > run.len() {
                break;
            }
            let here = &layout.stalls[run[pos]];
            let start = if dot(along, edge) >= 0.0 { here.corners[0] } else { here.corners[1] };
            let mut s = 0.0;
            let mut ok = true;
            let mut pieces: Vec<([P; 4], Option<StallKind>)> = vec![];
            for (w, kind) in &widths {
                let a = [start[0] + along[0] * s, start[1] + along[1] * s];
                let b = [a[0] + along[0] * w, a[1] + along[1] * w];
                let out = [-inward[0] * front_out, -inward[1] * front_out];
                let back = [inward[0] * dims.depth + row_u[0] * shift, inward[1] * dims.depth + row_u[1] * shift];
                let q = [[a[0] + out[0], a[1] + out[1]], [b[0] + out[0], b[1] + out[1]], [b[0] + back[0], b[1] + back[1]], [a[0] + back[0], a[1] + back[1]]];
                ok &= quad_fits(&q, ring, holes) && mouths.iter().all(|&m| quad_dist(m, &q) >= dims.aisle);
                pieces.push((q, *kind));
                s += w;
            }
            if !ok {
                pos += 1; // slide one stall along and try again
                continue;
            }
            remove.extend_from_slice(&run[pos..pos + k]);
            pos += k;
            (left, vans) = (l2, v2);
            for (q, kind) in pieces {
                match kind {
                    Some(kind) => {
                        let centre = [(q[0][0] + q[2][0]) / 2.0, (q[0][1] + q[2][1]) / 2.0];
                        added.push(Stall { corners: q, centre, inward, kind });
                    }
                    None => layout.access_aisles.push(q),
                }
            }
        }
    }
    remove.sort_unstable();
    remove.dedup();
    for i in remove.into_iter().rev() {
        layout.stalls.remove(i);
    }
    layout.stalls.extend(added);
    Ok(())
}

// ---------------------------------------------------------------------------
// Triangles and clipping
// ---------------------------------------------------------------------------

fn triangulate(ring: &[P], holes: &[Vec<P>]) -> Vec<[P; 3]> {
    let mut pts: Vec<P> = ring.to_vec();
    let mut starts: Vec<u32> = vec![];
    for h in holes {
        starts.push(pts.len() as u32);
        pts.extend_from_slice(h);
    }
    let mut ear = earcut::Earcut::<f64>::new();
    let mut idx: Vec<u32> = vec![];
    ear.earcut(pts.iter().copied(), &starts, &mut idx);
    idx.chunks_exact(3).map(|t| [pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]]).collect()
}

/// Keep the part of convex polygon `poly` where `f(p) >= 0` (f affine).
fn clip_half(poly: &[P], f: &dyn Fn(P) -> f64) -> Vec<P> {
    let mut out = vec![];
    if poly.is_empty() {
        return out;
    }
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (fa, fb) = (f(a), f(b));
        if fa >= 0.0 {
            out.push(a);
        }
        if (fa >= 0.0) != (fb >= 0.0) {
            let t = fa / (fa - fb);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

fn clip_poly_to_square(poly: &[P], lo: P, size: f64) -> Vec<P> {
    let mut p = poly.to_vec();
    p = clip_half(&p, &|q| q[0] - lo[0]);
    p = clip_half(&p, &|q| lo[0] + size - q[0]);
    p = clip_half(&p, &|q| q[1] - lo[1]);
    clip_half(&p, &|q| lo[1] + size - q[1])
}

fn clip_to_square(t: &[P; 3], lo: P, size: f64) -> Vec<P> {
    clip_poly_to_square(&t[..], lo, size)
}

/// Cut convex polygon `poly` to the carpet's triangles: cell (i, j) spans
/// origin + (i + 0.5, j + 0.5) cell .. one cell on, split along (i + 1, j)-(i, j + 1)
/// as `StreetWorld::carpet_y` interpolates it, so each piece is flat on the carpet.
fn cut_to_carpet(poly: &[P], cell: f64, origin: P) -> Vec<Vec<P>> {
    let mut out = vec![];
    if poly.len() < 3 {
        return out;
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in poly {
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    let fx = |x: f64| (x - origin[0]) / cell - 0.5;
    let fz = |z: f64| (z - origin[1]) / cell - 0.5;
    for j in fz(lo[1]).floor() as i64..=fz(hi[1]).floor() as i64 {
        for i in fx(lo[0]).floor() as i64..=fx(hi[0]).floor() as i64 {
            let x0 = origin[0] + (i as f64 + 0.5) * cell;
            let z0 = origin[1] + (j as f64 + 0.5) * cell;
            let sq = clip_poly_to_square(poly, [x0, z0], cell);
            if sq.len() < 3 {
                continue;
            }
            // u + v <= 1 and u + v >= 1, with u = (x - x0) / cell, v = (z - z0) / cell
            let a = clip_half(&sq, &|q| 1.0 - (q[0] - x0) / cell - (q[1] - z0) / cell);
            let b = clip_half(&sq, &|q| (q[0] - x0) / cell + (q[1] - z0) / cell - 1.0);
            for piece in [a, b] {
                if piece.len() >= 3 {
                    out.push(piece);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn survey() -> Survey {
        let mut by_angle = HashMap::new();
        by_angle.insert(90, StallDims { aisle: 6.94, depth: 5.10, spacing: 2.566 });
        by_angle.insert(60, StallDims { aisle: 5.39, depth: 5.31, spacing: 2.91 });
        Survey { by_angle, lots: HashMap::new() }
    }

    fn rb() -> Rulebook {
        Rulebook::bundled("us-ca-sf").unwrap()
    }

    fn rect(w: f64, h: f64) -> Vec<P> {
        vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
    }

    fn overlap(a: &[P; 4], b: &[P; 4]) -> bool {
        // separating axis on the two quads' edge normals (convex quads)
        for q in [a, b] {
            for k in 0..4 {
                let e = [q[(k + 1) % 4][0] - q[k][0], q[(k + 1) % 4][1] - q[k][1]];
                let n = [-e[1], e[0]];
                let pa: Vec<f64> = a.iter().map(|p| dot(*p, n)).collect();
                let pb: Vec<f64> = b.iter().map(|p| dot(*p, n)).collect();
                let (amin, amax) = (pa.iter().cloned().fold(f64::MAX, f64::min), pa.iter().cloned().fold(f64::MIN, f64::max));
                let (bmin, bmax) = (pb.iter().cloned().fold(f64::MAX, f64::min), pb.iter().cloned().fold(f64::MIN, f64::max));
                let l = dot(n, n).sqrt();
                if amax <= bmin + 1e-6 * l || bmax <= amin + 1e-6 * l {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn a_rectangle_fills_with_double_rows_inside_and_no_overlap() {
        let ring = rect(60.0, 40.0);
        let mouth = [[30.0, 0.0]];
        let l = solve(&ring, &[], &mouth, None, &survey(), &rb()).unwrap();
        assert!(l.stalls.len() > 50, "{} stalls", l.stalls.len());
        for (i, s) in l.stalls.iter().enumerate() {
            assert!(quad_fits(&s.corners, &ring, &[]), "stall {i} outside");
            assert!(quad_dist(mouth[0], &s.corners) >= 6.94 - 1e-9 || s.kind != StallKind::Regular, "stall {i} blocks the mouth");
            for t in &l.stalls[i + 1..] {
                assert!(!overlap(&s.corners, &t.corners), "stalls overlap");
            }
            for q in &l.access_aisles {
                assert!(!overlap(&s.corners, q), "a stall on an access aisle");
            }
        }
    }

    #[test]
    fn accessible_spaces_follow_the_cbc_count_and_size() {
        let ring = rect(60.0, 40.0);
        let l = solve(&ring, &[], &[[30.0, 0.0]], None, &survey(), &rb()).unwrap();
        let need = l.required.unwrap();
        let acc = l.stalls.iter().filter(|s| s.kind != StallKind::Regular).count() as u32;
        let vans = l.stalls.iter().filter(|s| s.kind == StallKind::Van).count() as u32;
        assert_eq!((acc, vans), (need.accessible, need.van), "{need:?}");
        assert!(!l.access_aisles.is_empty());
        let sp = rb().parking_accessible_space().unwrap();
        for s in l.stalls.iter().filter(|s| s.kind != StallKind::Regular) {
            let w = (s.corners[1][0] - s.corners[0][0]).hypot(s.corners[1][1] - s.corners[0][1]);
            let len = (s.corners[3][0] - s.corners[0][0]).hypot(s.corners[3][1] - s.corners[0][1]);
            let want = if s.kind == StallKind::Van { sp.van_width } else { sp.car_width };
            assert!((w - want).abs() < 1e-6 && len >= sp.length - 1e-6, "{w} x {len}");
        }
        let aw = rb().parking_accessible_aisle().unwrap().width;
        for q in &l.access_aisles {
            assert!(((q[1][0] - q[0][0]).hypot(q[1][1] - q[0][1]) - aw).abs() < 1e-6);
        }
    }

    #[test]
    fn facing_rows_keep_a_surveyed_aisle_between_them() {
        let ring = rect(40.0, 2.0 * 5.10 + 6.94 + 0.5);
        let l = solve(&ring, &[], &[], None, &survey(), &rb()).unwrap();
        let fronts: Vec<f64> = l.stalls.iter().filter(|s| s.kind == StallKind::Regular).map(|s| s.corners[0][1]).collect();
        let (lo, hi) = (fronts.iter().cloned().fold(f64::MAX, f64::min), fronts.iter().cloned().fold(f64::MIN, f64::max));
        assert!((hi - lo - 6.94).abs() < 1e-6, "aisle {}", hi - lo);
    }

    #[test]
    fn a_notched_lot_keeps_stalls_out_of_the_notch_and_holes() {
        // an L: 50 x 40 less its top-right 25 x 20
        let ring = vec![[0.0, 0.0], [50.0, 0.0], [50.0, 20.0], [25.0, 20.0], [25.0, 40.0], [0.0, 40.0]];
        let hole = vec![vec![[5.0, 5.0], [10.0, 5.0], [10.0, 10.0], [5.0, 10.0]]];
        let l = solve(&ring, &hole, &[], None, &survey(), &rb()).unwrap();
        assert!(!l.stalls.is_empty());
        for s in &l.stalls {
            assert!(quad_fits(&s.corners, &ring, &hole));
            assert!(!s.corners.iter().any(|p| p[0] > 25.0 + 1e-9 && p[1] > 20.0 + 1e-9), "a stall in the notch");
        }
    }

    #[test]
    fn rows_follow_the_surveyed_direction_and_angle() {
        let ring = vec![[0.0, 0.0], [40.0, 30.0], [10.0, 70.0], [-30.0, 40.0]]; // a 50 x 50 square turned 36.87 degrees
        let ev = LotEvidence { angle: 60, row: [0.8, 0.6], aisle: None, depth: None, spacing: None };
        let l = solve(&ring, &[], &[], Some(&ev), &survey(), &rb()).unwrap();
        assert_eq!(l.angle, 60);
        let s = l.stalls.iter().find(|s| s.kind == StallKind::Regular).unwrap();
        let f = [s.corners[1][0] - s.corners[0][0], s.corners[1][1] - s.corners[0][1]];
        let fl = f[0].hypot(f[1]);
        assert!((dot([f[0] / fl, f[1] / fl], [0.8, 0.6]).abs() - 1.0).abs() < 1e-9, "front edge along the row");
        let side = [s.corners[3][0] - s.corners[0][0], s.corners[3][1] - s.corners[0][1]];
        let a = (dot(side, f) / (side[0].hypot(side[1]) * fl)).acos().to_degrees();
        assert!((a - 60.0).abs() < 1e-6 || (a - 120.0).abs() < 1e-6, "stall angle {a}");
    }

    /// Every aisle lies between the rows it serves: each stall fronts exactly one aisle, the aisle
    /// spans its stalls' fronts, a 90 degree lot's aisles are two-way, and an angled lot's one-way
    /// the way its stalls lean (a car turns into a stall going forward); the arrow's outline
    /// is the figure's length, width and stem.
    #[test]
    fn aisles_lie_between_the_rows_they_serve() {
        let l = solve(&rect(60.0, 40.0), &[], &[], None, &survey(), &rb()).unwrap();
        assert!(l.aisles.len() >= 2 && l.aisles.iter().all(|a| !a.one_way && (a.width - 6.94).abs() < 1e-9), "{:?}", l.aisles);
        for s in l.stalls.iter().filter(|s| s.kind == StallKind::Regular) {
            assert_eq!(l.aisles.iter().filter(|a| a.fronted_by(s)).count(), 1, "a stall fronts one aisle");
            let a = l.aisles.iter().find(|a| a.fronted_by(s)).unwrap();
            let (t, len) = normalized(sub(a.b, a.a));
            for c in &s.corners[..2] {
                let x = dot(sub(*c, a.a), t);
                assert!(x >= -1e-9 && x <= len + 1e-9, "the aisle spans its stalls");
            }
        }
        let ring = vec![[0.0, 0.0], [40.0, 30.0], [10.0, 70.0], [-30.0, 40.0]];
        let ev = LotEvidence { angle: 60, row: [0.8, 0.6], aisle: None, depth: None, spacing: None };
        let l = solve(&ring, &[], &[], Some(&ev), &survey(), &rb()).unwrap();
        assert!(!l.aisles.is_empty() && l.aisles.iter().all(|a| a.one_way));
        for a in &l.aisles {
            let (t, _) = normalized(sub(a.b, a.a));
            for s in l.stalls.iter().filter(|s| s.kind == StallKind::Regular && a.fronted_by(s)) {
                let lean = sub(s.corners[3], s.corners[0]);
                assert!(dot(lean, t) > 0.0, "the stall leans the way the aisle runs");
            }
        }
        let ([len, width], stem) = rb().lane_arrow("typeI_10ft").unwrap();
        assert!((len - 3.048).abs() < 1e-9 && (width - 1.0668).abs() < 1e-9 && (stem - 0.3048).abs() < 1e-9);
        let o = arrow_outline(len, width, stem);
        let (xs, ys): (Vec<f64>, Vec<f64>) = o.iter().map(|p| (p[0], p[1])).unzip();
        assert!((xs.iter().cloned().fold(f64::MIN, f64::max) - len).abs() < 1e-9 && (ys.iter().cloned().fold(f64::MIN, f64::max) * 2.0 - width).abs() < 1e-9);
        let area: f64 = (0..o.len()).map(|i| o[i][0] * o[(i + 1) % o.len()][1] - o[(i + 1) % o.len()][0] * o[i][1]).sum::<f64>() / 2.0;
        assert!(area > 0.0, "counter-clockwise");
    }

    #[test]
    fn the_same_lot_lays_out_the_same() {
        let ring = vec![[3.0, 1.0], [71.0, 9.0], [64.0, 52.0], [-2.0, 47.0]];
        let a = solve(&ring, &[], &[[30.0, 5.0]], None, &survey(), &rb()).unwrap();
        let b = solve(&ring, &[], &[[30.0, 5.0]], None, &survey(), &rb()).unwrap();
        assert_eq!(a.stalls.len(), b.stalls.len());
        assert!(a.stalls.iter().zip(&b.stalls).all(|(x, y)| x.corners == y.corners && x.kind == y.kind));
    }

    #[test]
    fn oil_stains_lie_inside_their_stalls_between_paving_and_paint() {
        let ring = rect(60.0, 40.0);
        let layout = solve(&ring, &[], &[[30.0, 0.0]], None, &survey(), &rb()).unwrap();
        let mut set = LotSet::default();
        set.push(Lot { osm: "test".into(), ring: ring.clone(), holes: vec![], mouths: vec![], layout, tris: triangulate(&ring, &[]) });
        let (lift, paint) = (0.03, 0.012);
        let draw = |oil: bool| {
            let mut m = TileMesh::default();
            set.draw((0, 0), &mut m, &|_, _| 0.0, 8.0, [0.0, 0.0], lift, paint, Some(0.1016), oil);
            m
        };
        let (with, without) = (draw(true), draw(false));
        let at = |m: &TileMesh, y: f64| m.positions.iter().filter(|p| (p[1] as f64 - y).abs() < 1e-4).count();
        assert!(at(&with, lift) > 0 && at(&with, lift + paint) > 0, "paving and paint");
        assert!(at(&with, lift + paint / 2.0) > 0, "oil stains half a paint lift over the paving");
        assert_eq!(at(&without, lift + paint / 2.0), 0, "--no-lot-oil draws none");
        let stalls = &set.lots[0].layout.stalls;
        for p in with.positions.iter().filter(|p| (p[1] as f64 - lift - paint / 2.0).abs() < 1e-4) {
            let q = [p[0] as f64, p[2] as f64];
            assert!(stalls.iter().any(|s| quad_dist(q, &s.corners) < 1e-6), "a stain outside every stall at {q:?}");
        }
        let again = draw(true);
        assert_eq!(again.positions, with.positions, "the same stains every time");
    }

    #[test]
    fn carpet_pieces_cover_the_polygon_and_lie_in_one_carpet_triangle() {
        let tri = [[1.0, 2.0], [37.0, 5.0], [11.0, 29.0]];
        let pieces = cut_to_carpet(&tri[..], 8.0, [0.0, 0.0]);
        let area = |p: &[P]| (1..p.len() - 1).map(|k| cross(p[0], p[k], p[k + 1]) / 2.0).sum::<f64>().abs();
        let total: f64 = pieces.iter().map(|p| area(p)).sum();
        assert!((total - area(&tri[..])).abs() < 1e-6, "{total} vs {}", area(&tri[..]));
        for p in &pieces {
            let c = [p.iter().map(|q| q[0]).sum::<f64>() / p.len() as f64, p.iter().map(|q| q[1]).sum::<f64>() / p.len() as f64];
            let (i, j) = ((c[0] / 8.0 - 0.5).floor(), (c[1] / 8.0 - 0.5).floor());
            let (x0, z0) = ((i + 0.5) * 8.0, (j + 0.5) * 8.0);
            let lower = (c[0] - x0) / 8.0 + (c[1] - z0) / 8.0 <= 1.0;
            for q in p {
                assert!(q[0] >= x0 - 1e-9 && q[0] <= x0 + 8.0 + 1e-9 && q[1] >= z0 - 1e-9 && q[1] <= z0 + 8.0 + 1e-9);
                let s = (q[0] - x0) / 8.0 + (q[1] - z0) / 8.0;
                assert!(if lower { s <= 1.0 + 1e-9 } else { s >= 1.0 - 1e-9 });
            }
        }
    }
}
