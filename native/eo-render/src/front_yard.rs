//! (`--front-yards`, eo-street `grounding::front_yards`; with `--front-walk-floor`)
//! A residential house's front yard, dressed from what the kit planned for its
//! front. The street pass paves the yard at the walk's level from the walk to
//! the facade (eo-street `frontage_depth`: on past the property line to a
//! facade within `FRONT_YARD_REACH_M`); here, on that paving, from the house's
//! own ground storey (the planned frame's front edge and its openings):
//!
//! * a driveway in front of each garage door (a `roller` opening), as wide as
//!   the door and the SF standard driveway's wings (`driveway-width-sf-bsp`
//!   `wingEach`), in a darker concrete;
//! * an entry path in front of each entrance, from the wall (or the stoop's
//!   foot), in a paler concrete;
//! * elsewhere (not before a shop) a planting bed along the wall, raised in a
//!   concrete kerb, and where the yard is deep enough a lawn before it, kept off
//!   the street by a concrete margin.
//!
//! Only on the house's own ground: from its wall to the street's right of way
//! (the surveyed property line, `StreetWorld::in_right_of_way`; without a
//! survey, the walk). The paving between the property line and the walk is the
//! public sidewalk's and stays as the street pass draws it.
//!
//! Every piece lies on the yard paving the street pass draws (its heights read
//! from it, `StreetWorld::paved_at`), only where that paving is sidewalk
//! concrete (not over a bank, the street ground or a building), and nothing is
//! drawn over the parts that stand out of the front at the ground (bays,
//! stoops, porches). Matte, aged finishes from the kit palette. The pieces are
//! drawn on the near rung only; past it the yard is the street pass's paving.
//! The sizes not in the street standards are INFERRED from photographs of
//! Sunset and Richmond row-house fronts (beds about a metre deep along the
//! wall, a kerb a hand high, a path a little wider than its door).

use crate::scene::Vertex;
use eo_kit::pipeline::Planned;
use eo_street::{Layer, StreetWorld};
use glam::Vec3;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The archetypes whose fronts are dressed: the city's houses and flats.
pub const RESIDENTIAL: &[&str] = &["stucco-row", "victorian-row", "edwardian-flats", "cottage-garage", "midcentury-stucco", "period-paint", "bay-window-apartment"];

/// Stations along the front (m) and the march out to the walk (m).
const STATION_M: f64 = 0.5;
const MARCH_M: f64 = 0.1;
/// Past the walk's search the yard is left as it is (m): the street pass's yard
/// reach and the frontage into the outline, with room to spare.
const SEARCH_M: f64 = eo_street::mesh::FRONT_YARD_REACH_M + 8.0;
/// A path is its door's width and this much either side (m).
const PATH_SIDE_M: f64 = 0.3;
/// A bed along the wall: at most this deep (m), its kerb this high and wide (m),
/// and it is drawn only where the yard is at least this deep (m).
const BED_DEPTH_M: f64 = 1.0;
const BED_KERB_H_M: f64 = 0.15;
const BED_KERB_W_M: f64 = 0.1;
const BED_MIN_YARD_M: f64 = 0.8;
/// A lawn before the bed where the yard is at least this deep (m), kept this
/// far off the street's right of way (m), and off the hard pieces either side (m).
const LAWN_MIN_YARD_M: f64 = 2.4;
const LAWN_WALK_MARGIN_M: f64 = 0.3;
const SOFT_INSET_M: f64 = 0.12;
/// The pieces lie this far over the paving (m): above it, never under it.
const PAVE_LIFT_M: f64 = 0.012;
const LAWN_LIFT_M: f64 = 0.025;
/// A part standing out of the front reaches the ground when its foot is within
/// this of the floor (m).
const GROUND_PART_M: f64 = 0.6;
/// The thinnest piece drawn (m).
const MIN_PIECE_M: f64 = 0.3;

/// The kit finish each piece is drawn in, and its tint (multiplied with the
/// finish's own colour): weathered, matte.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Finish {
    /// a driveway: a darker concrete
    Driveway,
    /// an entry path: a paler concrete
    Path,
    /// a bed's kerb: precast concrete
    Kerb,
    /// a bed's fill: low ground cover (the membrane finish's mottle, a dark olive)
    Soil,
    /// a lawn (the same mottle, a dry green)
    Lawn,
}

impl Finish {
    fn material(self) -> &'static str {
        match self {
            Finish::Driveway | Finish::Path | Finish::Kerb => "concrete-precast",
            Finish::Soil | Finish::Lawn => "membrane-roof",
        }
    }
    fn tint(self) -> u32 {
        match self {
            Finish::Driveway => 0xc4c4c0,
            Finish::Path => 0xdedcd6,
            Finish::Kerb => 0xd2d0ca,
            Finish::Soil => 0x5e6e3e,
            Finish::Lawn => 0x7a9050,
        }
    }
}

/// One quad of front-yard dressing: its corners (world x, y, z) and its normal.
#[derive(Clone, Debug)]
pub struct Quad {
    pub finish: Finish,
    pub corners: [[f64; 3]; 4],
    pub normal: [f64; 3],
}

/// A house's front-yard dressing.
#[derive(Clone, Debug, Default)]
pub struct YardDressing {
    pub quads: Vec<Quad>,
    /// garage doors on the front, and those given a driveway
    pub garages: usize,
    pub driveways: usize,
    /// entrances on the front, and those given a path
    pub entries: usize,
    pub paths: usize,
    /// the front's length given a bed, and a lawn (m)
    pub bed_m: f64,
    pub lawn_m: f64,
    /// the front's length with a yard to dress (m)
    pub yard_m: f64,
}

fn wing_m() -> f64 {
    static W: OnceLock<f64> = OnceLock::new();
    *W.get_or_init(|| {
        eo_data::DataPaths::discover().ok().and_then(|p| eo_data::CaStandards::load(&p).ok()).and_then(|ca| ca.metric_key("driveway-width-sf-bsp", "wingEach").ok()).unwrap_or(0.0)
    })
}

/// Whether the street pass paved (x, z) as sidewalk concrete (the walk, the frontage, the yard).
fn yard_paving(sw: &StreetWorld, x: f64, z: f64) -> Option<f64> {
    (sw.paved_layer_at(x, z) == Some(Layer::Sidewalk)).then(|| sw.paved_at(x, z)).flatten()
}

/// The front-yard dressing of planned building `b` (its kit record index, as the
/// street pass's building index numbers it), or None: not a house, no street
/// front, or `--front-yards` off.
pub fn plan(planned: &Planned, sw: &StreetWorld, b: u32) -> Option<YardDressing> {
    if !eo_street::grounding::front_yards() || !RESIDENTIAL.contains(&planned.classified.archetype) {
        return None;
    }
    // (`--ground-level`) the street pass draws the yard from the planned front
    // (eo-render `ground_level`): no kit slabs, kerb boxes or pads
    if crate::ground_level::on() {
        return None;
    }
    if !matches!(planned.front.source, "street" | "service") {
        return None;
    }
    let fi = eo_kit::pipeline::front_edge_index(&planned.frame, &planned.front);
    let e = planned.frame.edges.iter().find(|e| e.index == fi)?;
    let (o, u, n, len) = ([e.start.x, e.start.z], [e.u.x, e.u.z], [e.n.x, e.n.z], e.length);
    if len < 1.0 {
        return None;
    }
    let at = |s: f64, w: f64| [o[0] + u[0] * s + n[0] * w, o[1] + u[1] * s + n[1] * w];
    let plan = &planned.plan;
    let floor = plan.base_y + plan.storeys.first().map_or(0.0, |s| s.y0);

    // What stands out of the front at the ground: the spans it covers and how far out.
    let mut stand: Vec<(f64, f64, f64)> = vec![];
    for p in plan.parts.iter().chain(&plan.stoop_parts) {
        if p.edge != Some(fi) || p.y0 > floor + GROUND_PART_M || p.y1 < floor - 0.5 {
            continue;
        }
        let pts: Vec<[f64; 2]> = match &p.shape {
            eo_kit::elevation::Shape::Prism(q) => q.iter().map(|q| [q.x, q.z]).collect(),
            eo_kit::elevation::Shape::Profile(prof) => {
                let (w0, w1) = prof.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q[0]), b.max(q[0])));
                [(p.s0, w0), (p.s1, w0), (p.s1, w1), (p.s0, w1)].iter().map(|&(s, w)| { let (x, z) = p.basis.at(s, w); [x, z] }).collect()
            }
            _ => [(p.s0, p.w0), (p.s1, p.w0), (p.s1, p.w1), (p.s0, p.w1)].iter().map(|&(s, w)| { let (x, z) = p.basis.at(s, w); [x, z] }).collect(),
        };
        let local: Vec<(f64, f64)> = pts.iter().map(|q| ((q[0] - o[0]) * u[0] + (q[1] - o[1]) * u[1], (q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1])).collect();
        let out = local.iter().map(|l| l.1).fold(f64::MIN, f64::max);
        if out <= 0.02 {
            continue;
        }
        let (s0, s1) = local.iter().fold((f64::MAX, f64::MIN), |(a, b), l| (a.min(l.0), b.max(l.0)));
        stand.push((s0, s1, out));
    }
    // how far out the ground is taken at station s
    let taken = |s0: f64, s1: f64| stand.iter().filter(|t| t.0 < s1 && t.1 > s0).map(|t| t.2).fold(0.0f64, f64::max);

    // The yard at each station: how far out the house's own paving runs, to the street's
    // right of way (its property line, or its walk) (None: no yard).
    let stations = (len / STATION_M).ceil().max(1.0) as usize;
    let ds: Vec<f64> = (0..=stations).map(|k| len * k as f64 / stations as f64).collect();
    let depth: Vec<Option<f64>> = ds
        .iter()
        .map(|&s| {
            let mut w = MARCH_M * 0.5;
            while w < SEARCH_M {
                let [x, z] = at(s, w);
                if sw.in_right_of_way(x, z) {
                    // the last sample outside it
                    return (w - MARCH_M > MIN_PIECE_M).then_some(w - MARCH_M);
                }
                if yard_paving(sw, x, z).is_none() || sw.buildings.at(x, z).is_some_and(|k| k != b) {
                    return None;
                }
                w += MARCH_M;
            }
            None
        })
        .collect();

    let mut d = YardDressing::default();
    // the spans along the front: (s0, s1, what)
    let wing = wing_m();
    let mut hard: Vec<(f64, f64, Finish)> = vec![];
    if let Some(rec) = plan.edges.iter().find(|r| r.index == fi) {
        for op in rec.openings.iter().filter(|op| op.storey == 0) {
            match op.type_.as_str() {
                "roller" => {
                    d.garages += 1;
                    hard.push(((op.s0 - wing).max(0.0), (op.s1 + wing).min(len), Finish::Driveway));
                }
                "entrance" => {
                    d.entries += 1;
                    hard.push(((op.s0 - PATH_SIDE_M).max(0.0), (op.s1 + PATH_SIDE_M).min(len), Finish::Path));
                }
                _ => {}
            }
        }
    }
    hard.sort_by(|a, b| a.0.total_cmp(&b.0));
    // a driveway wins over a path where they meet
    for k in 1..hard.len() {
        if hard[k].0 < hard[k - 1].1 {
            if hard[k - 1].2 == Finish::Driveway {
                hard[k].0 = hard[k - 1].1;
            } else {
                hard[k - 1].1 = hard[k].0;
            }
        }
    }
    let paving = |s: f64, w: f64| -> Option<f64> {
        let [x, z] = at(s, w);
        sw.paved_at(x, z)
    };
    // One flat piece between s0 and s1 from w0 out to the yard's depth less `margin`, lifted.
    let piece = |quads: &mut Vec<Quad>, s0: f64, s1: f64, w0: f64, margin: f64, lift: f64, f: Finish| -> f64 {
        let mut drawn = 0.0;
        for k in 0..stations {
            let (a, b) = (ds[k].max(s0), ds[k + 1].min(s1));
            if b - a < 1e-3 {
                continue;
            }
            let (Some(da), Some(db)) = (depth[k], depth[k + 1]) else { continue };
            let w1 = da.min(db) - margin;
            let w0 = w0.max(taken(a, b) + 0.02);
            if w1 - w0 < MIN_PIECE_M {
                continue;
            }
            let c = [(a, w0), (b, w0), (b, w1), (a, w1)];
            let mut corners = [[0.0; 3]; 4];
            let mut ok = true;
            for (i, &(s, w)) in c.iter().enumerate() {
                let [x, z] = at(s, w);
                match paving(s, w) {
                    Some(y) => corners[i] = [x, y + lift, z],
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            quads.push(Quad { finish: f, corners, normal: [0.0, 1.0, 0.0] });
            drawn += b - a;
        }
        drawn
    };
    let mut quads = vec![];
    for &(s0, s1, f) in &hard {
        let m = piece(&mut quads, s0, s1, 0.0, 0.0, PAVE_LIFT_M, f);
        if m > MIN_PIECE_M {
            if f == Finish::Driveway {
                d.driveways += 1;
            } else {
                d.paths += 1;
            }
        }
    }
    // The soft spans: the front less the hard ones, inset off them (none before a shop:
    // a ground storey in retail use keeps its front paved).
    let mut soft: Vec<(f64, f64)> = vec![];
    let mut s = 0.0;
    for &(a, b, _) in &hard {
        if a - s > MIN_PIECE_M {
            soft.push((s, a));
        }
        s = s.max(b);
    }
    if len - s > MIN_PIECE_M {
        soft.push((s, len));
    }
    if planned.classified.has_retail_ground {
        soft.clear();
    }
    d.yard_m = (0..stations).filter(|&k| depth[k].is_some() && depth[k + 1].is_some()).map(|k| ds[k + 1] - ds[k]).sum();
    for (a, b) in soft {
        let (a, b) = (if a > 0.0 { a + SOFT_INSET_M } else { a }, if b < len { b - SOFT_INSET_M } else { b });
        if b - a < MIN_PIECE_M {
            continue;
        }
        for k in 0..stations {
            let (sa, sb) = (ds[k].max(a), ds[k + 1].min(b));
            if sb - sa < 1e-3 {
                continue;
            }
            let (Some(da), Some(db)) = (depth[k], depth[k + 1]) else { continue };
            let yard = da.min(db);
            if yard < BED_MIN_YARD_M {
                continue;
            }
            let w_in = taken(sa, sb) + 0.02;
            let bed_out = (w_in + BED_DEPTH_M).min(yard - LAWN_WALK_MARGIN_M.max(0.35));
            if bed_out - w_in < MIN_PIECE_M {
                continue;
            }
            // the bed: its fill a little under the kerb's top, the kerb on its outer side and ends
            let fill = [(sa, w_in), (sb, w_in), (sb, bed_out - BED_KERB_W_M), (sa, bed_out - BED_KERB_W_M)];
            let mut fill_c = [[0.0; 3]; 4];
            let mut ok = true;
            for (i, &(s, w)) in fill.iter().enumerate() {
                let [x, z] = at(s, w);
                match paving(s, w) {
                    Some(y) => fill_c[i] = [x, y + BED_KERB_H_M - 0.03, z],
                    None => ok = false,
                }
            }
            if !ok {
                continue;
            }
            quads.push(Quad { finish: Finish::Soil, corners: fill_c, normal: [0.0, 1.0, 0.0] });
            kerb_box(&mut quads, &at, &paving, sa, sb, bed_out - BED_KERB_W_M, bed_out, u, n);
            if (sa - a).abs() < 1e-6 {
                kerb_box(&mut quads, &at, &paving, sa, sa + BED_KERB_W_M, w_in, bed_out - BED_KERB_W_M, u, n);
            }
            if (sb - b).abs() < 1e-6 {
                kerb_box(&mut quads, &at, &paving, sb - BED_KERB_W_M, sb, w_in, bed_out - BED_KERB_W_M, u, n);
            }
            d.bed_m += sb - sa;
            // the lawn before it
            if yard >= LAWN_MIN_YARD_M {
                let m = piece(&mut quads, sa, sb, bed_out + SOFT_INSET_M, LAWN_WALK_MARGIN_M, LAWN_LIFT_M, Finish::Lawn);
                d.lawn_m += m;
            }
        }
    }
    d.quads = quads;
    Some(d)
}

/// A kerb box from s0 to s1 and w0 to w1, BED_KERB_H_M over the paving: its top and four sides.
#[allow(clippy::too_many_arguments)]
fn kerb_box(quads: &mut Vec<Quad>, at: &dyn Fn(f64, f64) -> [f64; 2], paving: &dyn Fn(f64, f64) -> Option<f64>, s0: f64, s1: f64, w0: f64, w1: f64, u: [f64; 2], n: [f64; 2]) {
    if s1 - s0 < 0.02 || w1 - w0 < 0.02 {
        return;
    }
    let c = [(s0, w0), (s1, w0), (s1, w1), (s0, w1)];
    let mut base = [[0.0; 3]; 4];
    for (i, &(s, w)) in c.iter().enumerate() {
        let [x, z] = at(s, w);
        let Some(y) = paving(s, w) else { return };
        base[i] = [x, y - 0.02, z];
    }
    let top = base.map(|p| [p[0], p[1] + 0.02 + BED_KERB_H_M, p[2]]);
    quads.push(Quad { finish: Finish::Kerb, corners: top, normal: [0.0, 1.0, 0.0] });
    // sides: (corner a, corner b, outward normal)
    for (a, b, nn) in [(0usize, 1usize, [-n[0], -n[1]]), (1, 2, [u[0], u[1]]), (2, 3, [n[0], n[1]]), (3, 0, [-u[0], -u[1]])] {
        quads.push(Quad { finish: Finish::Kerb, corners: [base[b], base[a], top[a], top[b]], normal: [nn[0], 0.0, nn[1]] });
    }
}

/// The dressing as kit pack triangles, one split per finish (`(first index,
/// count, palette index)`), its vertices appended to `verts` (indices local to
/// `vertex_start`, the building's first vertex). The bounds grow round it.
pub fn emit(d: &YardDressing, palette_index: &HashMap<String, u8>, vertex_start: u32, verts: &mut Vec<Vertex>, indices: &mut Vec<u32>, splits: &mut Vec<(u32, u32, u8)>, mn: &mut [f32; 3], mx: &mut [f32; 3]) {
    let mut by: std::collections::BTreeMap<Finish, Vec<&Quad>> = std::collections::BTreeMap::new();
    for q in &d.quads {
        by.entry(q.finish).or_default().push(q);
    }
    for (f, qs) in by {
        let Some(&pal) = palette_index.get(f.material()) else { continue };
        // a kit vertex's colour holds red in its low byte (as `cook_tile` packs a tint)
        let rgb = f.tint();
        let color = ((rgb >> 16) & 255) | (((rgb >> 8) & 255) << 8) | ((rgb & 255) << 16) | ((pal as u32) << 24);
        let split_start = indices.len() as u32;
        for q in qs {
            let normal = eo_assets::glb::pack_normal(Vec3::new(q.normal[0] as f32, q.normal[1] as f32, q.normal[2] as f32));
            let first = verts.len() as u32 - vertex_start;
            for c in &q.corners {
                let p = [c[0] as f32, c[1] as f32, c[2] as f32];
                for a in 0..3 {
                    mn[a] = mn[a].min(p[a]);
                    mx[a] = mx[a].max(p[a]);
                }
                verts.push(Vertex { pos: p, normal, color });
            }
            // both faces (the kit's slabs are drawn either way)
            indices.extend_from_slice(&[first, first + 1, first + 2, first, first + 2, first + 3, first, first + 2, first + 1, first, first + 3, first + 2]);
        }
        let count = indices.len() as u32 - split_start;
        if count > 0 {
            splits.push((split_start, count, pal));
        }
    }
}
