//! (`--species-bark`, off by default) Stems and bark for the survey trees.
//!
//! The close level's wood is one swept surface a limb: the thickest child carries
//! a limb on through each node, every other child leaves it as a limb of its own,
//! its first ring laid on the parent's surface with the parent's normals and a
//! concave fillet from the collar's radius, rings turn with the limb (parallel
//! transport), each limb tapers from its last fork to a point, and the trunk
//! flares to the ground. Bark coordinates are metres over the class scan's true
//! size (`public/assets/vegetation/bark/`, CC0 Poly Haven, see its provenance).
//!
//! The coordinates travel in the mesh's bark atlas cell (`layer_uv` undoes it),
//! so the distant impostor bake, which reads the vegetation atlas, still samples
//! bark and nothing else.
//!
//! Root flare: Raile 1982, Estimating stump volume, USDA Forest Service Research
//! Paper NC-224, equation 2 and table 1: d.o.b.(h) = D + B D (4.5 - h) / (h + 1),
//! h in feet. The groups are Lake States forest trees: a genus outside them takes
//! the median of the paper's hardwood or softwood groups.

use super::{AtlasRect, EzMesh, Result, V, add, cross, mul, unit, vertex};
use anyhow::{Context, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

type Node = [i16; 5];

const CLASSES: &str = include_str!("../../../../public/assets/vegetation/bark/bark-classes.json");
pub const DIR: &str = "public/assets/vegetation/bark";

static ON: AtomicBool = AtomicBool::new(false);

/// Set once during argument processing, before any geometry or library jobs.
pub fn set_species_bark(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn species_bark() -> bool {
    ON.load(Ordering::Relaxed)
}

/// One bark scan and its files under `DIR`.
#[derive(Deserialize, Debug)]
pub struct BarkClass {
    pub name: String,
    /// The scan's size in metres, around and along the stem.
    pub tile_m: [f32; 2],
    /// 512 px sRGB colour.
    pub albedo: String,
    pub albedo_sha256: String,
    /// 256 px OpenGL normal, roughness in alpha.
    pub normal_rough: String,
    pub normal_rough_sha256: String,
    pub mean_linear: [f32; 3],
}

#[derive(Deserialize)]
struct Table {
    atlas_bark_mean_linear: V,
    tints: BTreeMap<String, V>,
    fallback: (usize, String),
    classes: Vec<BarkClass>,
    species: BTreeMap<String, (usize, String)>,
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| serde_json::from_str(CLASSES).expect("bark class table (compile-time data)"))
}

pub fn classes() -> &'static [BarkClass] {
    &table().classes
}

/// One species' bark: its scan, and the mean linear colour it is to have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeciesBark {
    pub class: usize,
    pub colour: V,
}

pub fn species(key: &str) -> SpeciesBark {
    let t = table();
    let (class, tint) = t.species.get(key).unwrap_or(&t.fallback);
    SpeciesBark { class: *class, colour: t.tints.get(tint).copied().unwrap_or(t.classes[*class].mean_linear) }
}

pub fn for_row(row: usize) -> Result<SpeciesBark> {
    let rows = &crate::arbor::species::SpeciesTable::get()?.rows;
    Ok(species(&rows.get(row).context("unknown bark species row")?.key))
}

/// The wood's vertex colour while the switch is on. Over the atlas bark (the
/// impostor bake) it gives the species' colour, as far as a factor under 1 can.
pub(super) fn vertex_colour(key: &str) -> V {
    let (c, atlas) = (species(key).colour, table().atlas_bark_mean_linear);
    std::array::from_fn(|k| (c[k] / atlas[k]).min(1.))
}

/// The class scan's height in metres.
pub(super) fn tile_height(key: &str) -> f32 {
    classes()[species(key).class].tile_m[1]
}

/// A wood vertex's mesh coordinates (inside the atlas's bark cell) as the
/// coordinates of its bark layer, rows top first.
pub fn layer_uv(cell: AtlasRect, uv: [f32; 2]) -> [f32; 2] {
    let u = (uv[0] - cell.u0 as f32) / (cell.u1 - cell.u0) as f32;
    let v = (uv[1] - cell.v0 as f32) / (cell.v1 - cell.v0) as f32;
    [u.clamp(0., 1.), (1. - v).clamp(0., 1.)]
}

/// The switch's share of the survey models' source key; nothing while it is off.
pub(super) fn hash(sha: &mut sha2::Sha256) {
    use sha2::Digest;
    if species_bark() {
        sha.update(b"species-bark-v1");
        sha.update(CLASSES.as_bytes());
        sha.update(include_bytes!("stem.rs"));
    }
}

/// Raile 1982 table 1, the d.o.b. parameter B by genus.
pub fn flare_b(key: &str) -> f32 {
    match key.split(' ').next().unwrap_or_default() {
        // means of the paper's groups of the genus
        "Pinus" => 0.0929,
        "Picea" => 0.1452,
        "Quercus" => 0.1383,
        "Betula" => 0.1350,
        "Acer" => 0.1185,
        "Fraxinus" => 0.1507,
        "Populus" => 0.1120,
        "Abies" => 0.1536,
        "Tsuga" => 0.1267,
        "Thuja" => 0.1885,
        "Fagus" => 0.1511,
        "Tilia" => 0.1441,
        "Ulmus" => 0.1664,
        // the median softwood group
        "Sequoia" | "Sequoiadendron" | "Metasequoia" | "Cupressus" | "Hesperocyparis" | "Chamaecyparis"
        | "Juniperus" | "Cedrus" | "Calocedrus" | "Cryptomeria" | "Taxus" | "Taxodium" | "Torreya"
        | "Pseudotsuga" | "Araucaria" | "Podocarpus" | "Afrocarpus" => 0.1241,
        // the median hardwood group
        _ => 0.1361,
    }
}

const BREAST_M: f32 = 4.5 * 0.3048;

/// The trunk's diameter at height `h` over its diameter at breast height.
pub fn flare(b: f32, h: f32) -> f32 {
    let feet = h.max(0.) / 0.3048;
    1. + b * (4.5 - feet).max(0.) / (feet + 1.)
}

/// Sides of a ring of radius `r` m: under 3 mm from the circle on a trunk.
fn sides(r: f32) -> usize {
    match r {
        r if r > 0.09 => 20,
        r if r > 0.05 => 12,
        r if r > 0.025 => 8,
        r if r > 0.012 => 5,
        _ => 3,
    }
}

#[derive(Clone, Copy)]
struct Station {
    p: V,
    r: f32,
    /// Metres of bark from the root to here.
    s: f32,
}

fn sub(a: V, b: V) -> V {
    add(a, mul(b, -1.))
}
fn dot(a: V, b: V) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: V) -> f32 {
    dot(a, a).sqrt()
}
fn lerp(a: Station, b: Station, t: f32) -> Station {
    Station {
        p: add(a.p, mul(sub(b.p, a.p), t)),
        r: a.r + (b.r - a.r) * t,
        s: a.s + (b.s - a.s) * t,
    }
}
fn point(n: Node) -> V {
    [n[1] as f32 * 0.001, n[2] as f32 * 0.001, n[3] as f32 * 0.001]
}

/// The limbs of a node tree, each a chain of node indices from its root. A
/// chain after the first starts at the node it leaves its parent from.
fn chains(nodes: &[Node]) -> Result<Vec<Vec<usize>>> {
    let mut children = vec![Vec::new(); nodes.len()];
    for (i, n) in nodes.iter().enumerate().skip(1) {
        let parent = n[0] as usize;
        ensure!(n[0] >= 0 && parent < i, "unrooted survey branch");
        children[parent].push(i);
    }
    // the thickest child carries its limb on; of equals, the straightest
    let onward: Vec<Option<usize>> = (0..nodes.len())
        .map(|i| {
            let here = point(nodes[i]);
            let back = if i == 0 { [0., 1., 0.] } else { unit(sub(here, point(nodes[nodes[i][0] as usize]))) };
            let ahead = |c: usize| dot(unit(sub(point(nodes[c]), here)), back);
            children[i]
                .iter()
                .copied()
                .max_by(|&a, &b| nodes[a][4].cmp(&nodes[b][4]).then_with(|| ahead(a).total_cmp(&ahead(b))))
        })
        .collect();
    let mut starts = vec![vec![0]];
    for (i, kids) in children.iter().enumerate() {
        starts.extend(kids.iter().filter(|&&c| Some(c) != onward[i]).map(|&c| vec![i, c]));
    }
    for chain in &mut starts {
        while let Some(next) = onward[chain[chain.len() - 1]] {
            chain.push(next);
        }
    }
    Ok(starts)
}

/// Sweep the wood of `nodes` into `m`. Segments ending at nodes `1..=done`
/// are already drawn (the Brisbane box's own stem).
pub(super) fn sweep(m: &mut EzMesh, nodes: &[Node], done: usize, key: &str, bark: AtlasRect) -> Result<()> {
    let tile = classes()[species(key).class].tile_m;
    let colour = vertex_colour(key);
    let limbs = chains(nodes)?;
    let mut run = vec![0f32; nodes.len()];
    for i in 1..nodes.len() {
        let parent = nodes[i][0] as usize;
        run[i] = run[parent] + len(sub(point(nodes[i]), point(nodes[parent])));
    }
    let mut children = vec![0u32; nodes.len()];
    for n in nodes.iter().skip(1) {
        children[n[0] as usize] += 1;
    }
    let forks: Vec<bool> = children.iter().map(|&c| c > 1).collect();
    // each limb's path as drawn, and the limb that carries each node
    let mut drawn: Vec<Vec<Station>> = vec![Vec::new(); limbs.len()];
    let mut owner = vec![0usize; nodes.len()];
    for (number, chain) in limbs.into_iter().enumerate() {
        let trunk = number == 0;
        let skip = chain.iter().skip(1).take_while(|&&i| i <= done).count();
        let mut path: Vec<Station> = chain
            .iter()
            .map(|&i| Station { p: point(nodes[i]), r: nodes[i][4] as f32 * 0.001, s: run[i] })
            .collect();
        // The generator's own rule for a thin child of a thick node (1.8 times
        // the child's radius) is the collar's radius.
        // It is no thicker than the limb carried on, and stays just inside the
        // parent's own, so no lip shows round the fork.
        let junction = (!trunk).then(|| {
            let onward = nodes.iter().skip(1).filter(|n| n[0] as usize == chain[0]).map(|n| n[4]).max();
            let onward = onward.map_or(path[0].r, |r| r as f32 * 0.001);
            (path[0].r * 0.9).min(path[1].r * 1.8).min(onward)
        });
        if let Some(collar) = junction {
            path[0].r = collar;
        }
        let mut path = smooth(&path);
        // A limb's bark starts at its own base: no repeat ends inside its joint.
        let base = if trunk { 0. } else { run[chain[0]] };
        path.iter_mut().for_each(|st| st.s -= base);
        // the drawn parent's surface, for the joint
        let parent = if trunk { Vec::new() } else { drawn[owner[chain[0]]].clone() };
        // where the taper to the tip starts: the last fork on this limb
        let mut taper_from = chain.iter().skip(1).filter(|&&i| forks[i]).map(|&i| run[i] - base).fold(0., f32::max);
        if let Some(collar) = junction {
            let (jointed, settled) = with_joint(path, &parent, collar);
            path = jointed;
            taper_from = taper_from.max(settled);
        }
        taper(&mut path, taper_from);
        for &i in chain.iter().skip(usize::from(!trunk)) {
            owner[i] = number;
        }
        drawn[number] = path.clone();
        if skip + 1 >= chain.len() {
            continue;
        }
        if trunk && done == 0 {
            path = with_flare(path, flare_b(key));
        }
        // A part already drawn is cut off at its last node.
        if skip > 0 {
            let from = run[chain[skip]] - base;
            path.retain(|st| st.s >= from - 1e-5);
        }
        skin(m, &path, tile, colour, bark, &parent);
    }
    Ok(())
}

/// A Catmull-Rom midpoint in each segment beside a bend, held within half the
/// radius of the straight segment so the twigs stay on the wood.
fn smooth(path: &[Station]) -> Vec<Station> {
    let mut out = vec![path[0]];
    for i in 0..path.len() - 1 {
        let (a, b) = (path[i], path[i + 1]);
        let before = if i == 0 { sub(mul(a.p, 2.), b.p) } else { path[i - 1].p };
        let after = path.get(i + 2).map_or_else(|| sub(mul(b.p, 2.), a.p), |st| st.p);
        let mut mid = lerp(a, b, 0.5);
        let curve = mul(add(mul(add(a.p, b.p), 9.), mul(add(before, after), -1.)), 1. / 16.);
        let off = sub(curve, mid.p);
        let d = len(off);
        if d > (0.15 * mid.r).max(0.006) {
            mid.p = add(mid.p, mul(off, (0.5 * mid.r / d).min(1.)));
            out.push(mid);
        }
        out.push(b);
    }
    out
}

/// How far `q` is outside the surface of `parent`'s rings (under it: inside
/// their facets too), and the surface's normal there.
fn outside(parent: &[Station], q: V) -> (f32, V) {
    parent.windows(2).fold((f32::INFINITY, [0., 1., 0.]), |best, w| {
        let along = sub(w[1].p, w[0].p);
        let t = (dot(sub(q, w[0].p), along) / dot(along, along).max(1e-12)).clamp(0., 1.);
        let at = lerp(w[0], w[1], t);
        let from = sub(q, at.p);
        let d = len(from) - at.r * (std::f32::consts::PI / sides(at.r) as f32).cos();
        if d < best.0 { (d, unit(from)) } else { best }
    })
}

/// How far along `axis` from `q`, inside the parent, its surface is: `None` when
/// `q` starts outside. Never past `most`.
fn exit(parent: &[Station], q: V, axis: V, most: f32) -> Option<f32> {
    let inside = |t: f32| outside(parent, add(q, mul(axis, t))).0 < 0.;
    if !inside(0.) {
        return None;
    }
    let (mut low, mut high) = (0., most);
    let step = most / 32.;
    let mut t = step;
    while t < most {
        if !inside(t) {
            high = t;
            break;
        }
        low = t;
        t += step;
    }
    for _ in 0..12 {
        let mid = 0.5 * (low + high);
        if inside(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    Some(low)
}

/// The joint: rings at the parent's surface and past it, their radius running
/// concave from the collar's down to the limb's own over one collar radius.
/// The first ring is laid on the parent by `skin`. Also the metres along the limb
/// where the joint ends.
fn with_joint(path: Vec<Station>, parent: &[Station], collar: f32) -> (Vec<Station>, f32) {
    let first = len(sub(path[1].p, path[0].p));
    // a three-sided twig's collar is thinner than the leaves' own twigs: no rings
    if first < 1e-4 || parent.len() < 2 || sides(collar) == 3 {
        return (path, 0.);
    }
    let axis = unit(sub(path[1].p, path[0].p));
    let side = unit(cross(if axis[2].abs() < 0.9 { [0., 0., 1.] } else { [1., 0., 0.] }, axis));
    let across = cross(axis, side);
    // the farthest the surface is from the limb's start, round the collar
    let surface = (0..12)
        .filter_map(|k| {
            let (s, c) = (std::f32::consts::TAU * k as f32 / 12.).sin_cos();
            exit(parent, add(path[0].p, mul(add(mul(side, c), mul(across, s)), collar)), axis, first * 0.7)
        })
        .fold(0f32, f32::max);
    let own = path[1].r;
    let near = (surface + collar / 3.).min(first * 0.75);
    let end = (surface + collar).min(first * 0.9);
    let at = |d: f32, r: f32| Station { r, ..lerp(path[0], path[1], d / first) };
    let mut out = vec![path[0], at(near, own + (collar - own) * 4. / 9.), at(end, own)];
    let s = out[2].s;
    out.extend_from_slice(&path[1..]);
    (out, s)
}

/// A limb's radius falls evenly from `from` metres along it to a point, as the
/// leaves' own twigs do (`measured.rs` `twig_to`).
fn taper(path: &mut [Station], from: f32) {
    let end = path[path.len() - 1].s;
    let start = path.windows(2).find(|w| w[1].s >= from && w[1].s > w[0].s).map_or(path[0].r, |w| {
        lerp(w[0], w[1], ((from - w[0].s) / (w[1].s - w[0].s)).clamp(0., 1.)).r
    });
    if end - from < 1e-4 {
        return;
    }
    for st in path.iter_mut().filter(|st| st.s > from) {
        st.r = st.r.min(TIP_M + (start - TIP_M).max(0.) * (end - st.s) / (end - from));
    }
}

/// The radius a limb ends at (m): a point, kept wide enough to have a surface.
const TIP_M: f32 = 0.001;

/// Rings down the butt, their radius from the published stump profile.
fn with_flare(path: Vec<Station>, b: f32) -> Vec<Station> {
    let cross_at = |h: f32| {
        path.windows(2)
            .find(|w| w[0].p[1] <= h && h < w[1].p[1])
            .map(|w| lerp(w[0], w[1], (h - w[0].p[1]) / (w[1].p[1] - w[0].p[1])))
    };
    let Some(breast) = cross_at(BREAST_M) else {
        return path;
    };
    let mut out = path.clone();
    out.extend([0., 0.08, 0.18, 0.32, 0.55, 0.9, BREAST_M].into_iter().filter_map(cross_at));
    out.sort_by(|a, b| a.s.total_cmp(&b.s));
    out.dedup_by(|a, b| (a.s - b.s).abs() < 1e-4);
    for st in out.iter_mut().filter(|st| st.p[1] < BREAST_M) {
        st.r = st.r.max(breast.r * flare(b, st.p[1]));
    }
    out
}

/// The bark laid round a stem: `wraps` runs of `0..span` of the layer.
#[derive(Clone, Copy, PartialEq)]
struct Lay {
    wraps: usize,
    span: f32,
}

impl Lay {
    /// Whole repeats round a stem that holds half of one or more, else its true width.
    fn round(r: f32, width: f32) -> Self {
        let turns = std::f32::consts::TAU * r / width;
        if turns >= 0.5 {
            Lay { wraps: turns.round().max(1.) as usize, span: 1. }
        } else {
            Lay { wraps: 1, span: turns }
        }
    }
}

/// One ring of vertices: a run of `per + 1` for each wrap. `frame` is the
/// stem's axis, side and across.
#[allow(clippy::too_many_arguments)]
fn ring(
    m: &mut EzMesh,
    st: Station,
    frame: [V; 3],
    slope: f32,
    lay: Lay,
    v: f32,
    colour: V,
    bark: AtlasRect,
) -> Vec<Vec<u32>> {
    let [axis, side, across] = frame;
    let per = sides(st.r).div_ceil(lay.wraps).max(2);
    (0..lay.wraps)
        .map(|w| {
            (0..=per)
                .map(|j| {
                    let turn = ((w * per + j) % (lay.wraps * per)) as f32 / (lay.wraps * per) as f32;
                    let (s, c) = (std::f32::consts::TAU * turn).sin_cos();
                    let out = add(mul(side, c), mul(across, s));
                    let normal = unit(add(out, mul(axis, -slope)));
                    let k = m.positions.len() as u32;
                    // mesh coordinates run up, the layer's rows down
                    vertex(m, add(st.p, mul(out, st.r)), normal, colour, 0, bark, lay.span * j as f32 / per as f32, 1. - v);
                    k
                })
                .collect()
        })
        .collect()
}

/// Join two rings of any vertex counts along one run of bark.
fn zip(m: &mut EzMesh, a: &[u32], b: &[u32]) {
    let (na, nb) = (a.len() - 1, b.len() - 1);
    let (mut i, mut j) = (0, 0);
    while i < na || j < nb {
        if i < na && (j == nb || (i + 1) * nb <= (j + 1) * na) {
            m.indices.extend([a[i], a[i + 1], b[j]]);
            i += 1;
        } else {
            m.indices.extend([a[i], b[j + 1], b[j]]);
            j += 1;
        }
    }
}

fn skin(m: &mut EzMesh, path: &[Station], tile: [f32; 2], colour: V, bark: AtlasRect, parent: &[Station]) {
    // Rings on the bark's repeats, so no triangle runs over an edge of the layer.
    let mut stations = vec![path[0]];
    for w in path.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b.s - a.s < 1e-4 {
            continue;
        }
        let mut edge = (a.s / tile[1] + 1e-4).floor() + 1.;
        while edge * tile[1] < b.s - 1e-4 {
            stations.push(lerp(a, b, (edge * tile[1] - a.s) / (b.s - a.s)));
            edge += 1.;
        }
        stations.push(b);
    }
    let count = stations.len();
    if count < 2 {
        return;
    }
    let first = unit(sub(stations[1].p, stations[0].p));
    let mut side = unit(cross(if first[2].abs() < 0.9 { [0., 0., 1.] } else { [1., 0., 0.] }, first));
    let mut frames = Vec::with_capacity(count);
    for i in 0..count {
        let into = sub(stations[i].p, stations[i.saturating_sub(1)].p);
        let out = sub(stations[(i + 1).min(count - 1)].p, stations[i].p);
        let into = if len(into) > 1e-5 { unit(into) } else { unit(out) };
        let out = if len(out) > 1e-5 { unit(out) } else { into };
        let axis = unit(add(into, out));
        // parallel transport: take the old side into the new cross section
        side = unit(sub(side, mul(axis, dot(side, axis))));
        // `cross(axis, side)` turns to the right as seen from outside the bark
        frames.push([axis, side, cross(axis, side)]);
    }
    let slope = |i: usize| {
        let (lo, hi) = (stations[i.saturating_sub(1)], stations[(i + 1).min(count - 1)]);
        ((hi.r - lo.r) / (hi.s - lo.s).max(1e-4)).clamp(-1.5, 1.5)
    };
    let mut girth = stations[0].r;
    let mut lay = Lay::round(girth, tile[0]);
    let mut last: Option<(Vec<Vec<u32>>, i32, Lay)> = None;
    let mut joint = None;
    for i in 0..count - 1 {
        let (a, b) = (stations[i], stations[i + 1]);
        // thinner by half: lay the bark round the stem afresh
        if a.r < girth * 0.6 {
            girth = a.r;
            lay = Lay::round(girth, tile[0]);
        }
        let cell = ((a.s + b.s) * 0.5 / tile[1]).floor() as i32;
        // the layer's rows run down, so height runs against them
        let row = |s: f32| (cell + 1) as f32 - s / tile[1];
        let lower = match &last {
            Some((ids, c, l)) if *c == cell && *l == lay => ids.clone(),
            _ => ring(m, a, frames[i], slope(i), lay, row(a.s), colour, bark),
        };
        let upper = ring(m, b, frames[i + 1], slope(i + 1), lay, row(b.s), colour, bark);
        if i == 0 && parent.len() > 1 {
            joint = Some((lower.clone(), upper.clone()));
        }
        for (l, u) in lower.iter().zip(&upper) {
            zip(m, l, u);
        }
        last = Some((upper, cell, lay));
    }
    // The first ring slides along the limb onto the parent and takes its
    // normals, the next one half of them: no hole, lip or crease at the joint.
    if let Some((foot, next)) = joint {
        let axis = frames[0][0];
        let most = len(sub(stations[1].p, stations[0].p)) * 0.95;
        for &k in foot.iter().flatten() {
            let k = k as usize;
            if let Some(t) = exit(parent, m.positions[k], axis, most) {
                m.positions[k] = add(m.positions[k], mul(axis, t));
                // (in a narrow crotch the parent faces the other way: keep the limb's)
                let surface = outside(parent, m.positions[k]).1;
                if dot(surface, m.normals[k]) > 0. {
                    m.normals[k] = surface;
                }
            }
        }
        for &k in next.iter().flatten() {
            let k = k as usize;
            let surface = outside(parent, m.positions[k]).1;
            if dot(surface, m.normals[k]) > 0. {
                m.normals[k] = unit(add(m.normals[k], surface));
            }
        }
    }
    // close the tip
    if let Some((ids, ..)) = last {
        let tip = stations[count - 1];
        let along = frames[count - 1][0];
        let k = m.positions.len() as u32;
        vertex(m, add(tip.p, mul(along, tip.r)), along, colour, 0, bark, 0., 0.);
        m.uvs[k as usize] = m.uvs[ids[0][0] as usize];
        for run in &ids {
            for pair in run.windows(2) {
                m.indices.extend([pair[0], pair[1], k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data() -> Vec<super::super::Growth> {
        serde_json::from_reader(flate2::read::GzDecoder::new(super::super::DATA)).unwrap()
    }

    fn outward(m: &EzMesh) -> f32 {
        // the share of wood triangles wound the way their normals point
        let good = m
            .indices
            .chunks_exact(3)
            .filter(|t| {
                let p: [V; 3] = std::array::from_fn(|k| m.positions[t[k] as usize]);
                let face = cross(sub(p[1], p[0]), sub(p[2], p[0]));
                (0..3).map(|k| dot(face, m.normals[t[k] as usize])).sum::<f32>() > 0.
            })
            .count();
        good as f32 / (m.indices.len() / 3) as f32
    }

    #[test]
    fn species_bark_table_names_every_survey_tree_and_its_files() {
        use sha2::Digest;
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        for c in classes() {
            for (file, sha) in [(&c.albedo, &c.albedo_sha256), (&c.normal_rough, &c.normal_rough_sha256)] {
                let bytes = std::fs::read(repo.join(DIR).join(file)).unwrap();
                let got: String = sha2::Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
                assert_eq!(&got, sha, "{file}");
            }
            assert!(c.tile_m.iter().all(|&t| (0.9..2.3).contains(&t)), "{}", c.name);
        }
        for g in data() {
            assert!(table().species.contains_key(&g.key), "{}", g.key);
            assert!(species(&g.key).class < classes().len());
        }
        assert_eq!(classes()[species("Platanus x hispanica").class].name, "plane");
        assert_eq!(classes()[species("Prunus serrulata").class].name, "cherry");
        assert_ne!(species("Magnolia grandiflora"), species("Platanus x hispanica"));
    }

    #[test]
    fn species_bark_stem_is_round_flared_and_in_metres() {
        // one straight 6 m trunk, 0.15 m in radius, with one side limb
        let nodes: Vec<Node> = vec![
            [-1, 0, -60, 0, 150],
            [0, 0, 3000, 0, 150],
            [1, 0, 6000, 0, 150],
            [1, 1500, 3800, 0, 60],
        ];
        let cell = AtlasRect { u0: 0., u1: 1., v0: 0.004, v1: 0.246 };
        let key = "Platanus x hispanica";
        let mut m = EzMesh::default();
        sweep(&mut m, &nodes, 0, key, cell).unwrap();
        assert!(outward(&m) > 0.99, "{}", outward(&m));
        // ground: Raile's flare over the breast height radius
        let ground: Vec<V> = m.positions.iter().copied().filter(|p| p[1].abs() < 1e-4).collect();
        assert!(ground.len() > 20);
        let want = 0.15 * flare(flare_b(key), 0.);
        for p in &ground {
            assert!((p[0].hypot(p[2]) - want).abs() < 2e-3, "{} {want}", p[0].hypot(p[2]));
        }
        assert!((flare(flare_b(key), BREAST_M) - 1.).abs() < 1e-6);
        // no facet past 3 mm
        assert!(0.21 * (1. - (std::f32::consts::PI / sides(0.21) as f32).cos()) < 0.003);
        // bark runs on in metres up the plain trunk
        let tile = classes()[species(key).class].tile_m;
        let mut checked = 0;
        for t in m.indices.chunks_exact(3) {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (p, q) = (m.positions[a as usize], m.positions[b as usize]);
                if p[1] > 1.5 && q[1] > 1.5 && (p[1] - q[1]).abs() > 0.3 && (p[0] - q[0]).hypot(p[2] - q[2]) < 1e-3 && p[0].hypot(p[2]) < 0.16 {
                    let (s, r) = (layer_uv(cell, m.uvs[a as usize]), layer_uv(cell, m.uvs[b as usize]));
                    let dv = (r[1] - s[1]) * tile[1];
                    assert!((dv + (q[1] - p[1])).abs() < 0.01, "{dv} over {}", q[1] - p[1]);
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
        // the limb leaves through a collar 1.8 times its radius
        assert!(m.positions.iter().any(|p| {
            let d = ((p[1] - 3.0).powi(2) + p[2] * p[2]).sqrt();
            p[0].abs() < 0.3 && p[0] > 0.02 && (d - 0.108).abs() < 0.01
        }));
    }

    #[test]
    fn species_bark_wood_stays_bounded_for_every_species() {
        let cell = crate::eztree::EzData::get().unwrap().bark;
        let (mut worst, mut tris, mut verts) = (0, 0, 0);
        let records = data();
        for g in &records {
            let mut m = EzMesh::default();
            sweep(&mut m, &g.wood[0], 0, &g.key, cell).unwrap();
            let n = m.indices.len() / 3;
            worst = worst.max(n);
            tris += n;
            verts += m.positions.len();
            assert!(m.indices.iter().all(|&i| (i as usize) < m.positions.len()));
            assert!(m.positions.iter().flatten().all(|x| x.is_finite()));
            assert!(m.normals.iter().all(|&n| (len(n) - 1.).abs() < 1e-3));
            assert!(outward(&m) > 0.95, "{}: {}", g.key, outward(&m));
            for uv in &m.uvs {
                assert!(uv[0] >= cell.u0 as f32 - 1e-4 && uv[0] <= cell.u1 as f32 + 1e-4, "{}", g.key);
                assert!(uv[1] >= cell.v0 as f32 - 1e-3 && uv[1] <= cell.v1 as f32 + 1e-3, "{}: {uv:?}", g.key);
            }
        }
        let n = records.len();
        let old: usize = records.iter().map(|g| (g.wood[0].len() - 1) * 2 * 5).sum();
        println!("swept wood: {n} species, {} triangles and {} vertices a species, worst {worst}; tubes about {}", tris / n, verts / n, old / n);
        assert!(worst <= 10_000, "{worst}");
        // (`--tree-forms`) the same bound and the true totals over every shape
        let (forms, ..) = super::super::forms::records(false).unwrap();
        let (mut worst, mut tris, mut verts) = (0, 0, 0);
        for g in &forms {
            let mut m = EzMesh::default();
            sweep(&mut m, &g.wood[0], 0, &g.key, cell).unwrap();
            worst = worst.max(m.indices.len() / 3);
            tris += m.indices.len() / 3;
            verts += m.positions.len();
            assert!(m.positions.iter().flatten().all(|x| x.is_finite()));
            assert!(outward(&m) > 0.95, "{}: {}", g.key, outward(&m));
        }
        println!("swept wood, tree forms: {} models, {tris} triangles, {verts} vertices, {} GPU bytes, worst {worst}", forms.len(), verts * 32 + tris * 12);
        assert!(worst <= 10_000, "{worst}");
    }

    #[test]
    fn species_bark_joint_lies_on_its_parent_and_tips_end_in_points() {
        let nodes: Vec<Node> = vec![[-1, 0, -60, 0, 150], [0, 0, 3000, 0, 150], [1, 0, 6000, 0, 150], [1, 1500, 3800, 0, 60]];
        let cell = AtlasRect { u0: 0., u1: 1., v0: 0.004, v1: 0.246 };
        let mut m = EzMesh::default();
        sweep(&mut m, &nodes, 0, "Platanus x hispanica", cell).unwrap();
        // the limb's foot is on the trunk's surface and takes its normals
        let foot = (0..m.positions.len())
            .filter(|&k| {
                let (p, n) = (m.positions[k], m.normals[k]);
                let r = p[0].hypot(p[2]);
                p[0] > 0.02 && (p[1] - 3.).abs() < 0.2 && (0.13..0.1505).contains(&r) && n[1].abs() < 1e-3 && (n[0] * p[0] + n[2] * p[2]) / r > 0.999
            })
            .count();
        assert!(foot >= 8, "{foot}");
        // the limb ends in a point
        let end = [1.5, 3.8, 0.];
        assert!(m.positions.iter().filter(|&&p| len(sub(p, end)) < 3. * TIP_M).count() >= 3);
    }

    /// `EO_STEM_DUMP=<dir>` writes the close wood of five species as OBJ, its
    /// texture coordinates those of the bark layer, for an offline preview.
    #[test]
    fn species_bark_dump_for_preview() {
        let Ok(dir) = std::env::var("EO_STEM_DUMP") else {
            return;
        };
        use std::fmt::Write;
        let cell = crate::eztree::EzData::get().unwrap().bark;
        let records = data();
        for key in ["Platanus x hispanica", "Ficus microcarpa", "Lophostemon confertus", "Prunus serrulata", "Magnolia grandiflora"] {
            let g = records.iter().find(|g| g.key == key).unwrap();
            let mut m = EzMesh::default();
            sweep(&mut m, &g.wood[0], 0, key, cell).unwrap();
            let mut s = String::new();
            for p in &m.positions {
                writeln!(s, "v {} {} {}", p[0], p[1], p[2]).unwrap();
            }
            for &uv in &m.uvs {
                let t = layer_uv(cell, uv);
                writeln!(s, "vt {} {}", t[0], 1. - t[1]).unwrap();
            }
            for n in &m.normals {
                writeln!(s, "vn {} {} {}", n[0], n[1], n[2]).unwrap();
            }
            for t in m.indices.chunks_exact(3) {
                let [a, b, c] = [t[0] + 1, t[1] + 1, t[2] + 1];
                writeln!(s, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}").unwrap();
            }
            let b = species(key);
            let c = &classes()[b.class];
            let mult: V = std::array::from_fn(|k| b.colour[k] / c.mean_linear[k]);
            let name = key.replace(' ', "_");
            std::fs::write(format!("{dir}/{name}.obj"), s).unwrap();
            std::fs::write(
                format!("{dir}/{name}.json"),
                serde_json::json!({"albedo": c.albedo, "normal_rough": c.normal_rough, "mult": mult}).to_string(),
            )
            .unwrap();
        }
    }
}
