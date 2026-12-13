//! Paved greens laid as paving: a port of src/world/streets/plaza-paving.js
//! `planPavedPlazas` (which greens are plaza paving: a green the source maps
//! as `ground: 'paved'` whose kind is an open space, unless it stands mostly
//! on a building footprint, a roof garden, or over mapped water, a deck; its
//! style from the OSM surface or a hash of its id; its frame along its
//! longest edge; the region: the smallest plaza holding a point, less the
//! other greens mapped inside it and mapped water) and a reduced form of
//! street-surface-v2.js `emitPavedPlazas`: the plaza's bays, in its own frame,
//! cut on the region's mapped edges and on footprints with the module's
//! convex cutting (`cutConvexOnSegments`), laid at the footway datum
//! (`curbTopY(datum) + curbTopFall`), never under the ground. Not ported from
//! the emitter: the brick style's concrete bands, the joints and unit tones,
//! the walks the paving meets at their own height and the closures.

use serde_json::Value;

/// One mapped area: id as the JS carpet receives it (`osm-green-<id>`), kind, ground, surface, rings.
#[derive(Clone, Debug)]
pub struct Area {
    pub id: String,
    pub kind: String,
    pub ground: String,
    pub surface: String,
    pub polygon: Vec<[f64; 2]>,
    pub holes: Vec<Vec<[f64; 2]>>,
}

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min_x: f64,
    pub max_x: f64,
    pub min_z: f64,
    pub max_z: f64,
}

impl Bounds {
    fn of(rings: &[Vec<[f64; 2]>]) -> Self {
        let mut b = Bounds { min_x: f64::INFINITY, max_x: f64::NEG_INFINITY, min_z: f64::INFINITY, max_z: f64::NEG_INFINITY };
        for r in rings {
            for p in r {
                b.min_x = b.min_x.min(p[0]);
                b.max_x = b.max_x.max(p[0]);
                b.min_z = b.min_z.min(p[1]);
                b.max_z = b.max_z.max(p[1]);
            }
        }
        b
    }
    fn overlaps(&self, o: &Bounds) -> bool {
        self.min_x <= o.max_x && self.max_x >= o.min_x && self.min_z <= o.max_z && self.max_z >= o.min_z
    }
    fn holds(&self, x: f64, z: f64) -> bool {
        x >= self.min_x && x <= self.max_x && z >= self.min_z && z <= self.max_z
    }
}

/// plaza-paving.js's constants (read from its source by the export).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PlazaConsts {
    pub plaza_kinds: Vec<String>,
    pub elevated_share: f64,
    pub elevated_sample_count: f64,
    pub styles: Vec<String>,
    pub surface_style: std::collections::BTreeMap<String, Value>,
}

#[derive(Clone, Debug)]
pub struct Plaza {
    pub id: String,
    pub kind: String,
    pub rings: Vec<Vec<[f64; 2]>>,
    pub bounds: Bounds,
    pub area: f64,
    pub frame: [f64; 2],
    pub style: String,
    /// Laid as flat slabs (its record in [`surveys`], by index), not as its style's pavers.
    pub slab_survey: Option<usize>,
}

/// A paved green whose paving was read from an open-licence photograph
/// (data/plaza-surveys.json): its style, how its stone is laid, and the photograph.
#[derive(Clone, Debug, serde::Deserialize)]
pub struct PlazaSurvey {
    pub id: String,
    pub name: String,
    pub style: String,
    /// `slabs`: flat slabs laid as [`PlazaSurvey::slabs`] says (the only laying recorded so far).
    pub laid: String,
    pub shows: String,
    pub source: String,
    pub url: String,
    pub licence: String,
    pub slabs: SlabLaying,
}

/// How a surveyed plaza's slabs are laid, measured from its photograph (its `measured` note).
#[derive(Clone, Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlabLaying {
    /// What the courses run square to: `ferry-building-west-front`.
    pub square_to: String,
    /// Course width (between long joints) and slab length along a course, m.
    pub course_m: f64,
    pub length_m: f64,
    /// Slabs in a course between two bands (a field).
    pub slabs_between_bands: u32,
    /// Some courses set a half slab on (chosen by course).
    pub half_bond: bool,
    /// Width of the bands crossing every course between fields, and of a joint, m.
    pub band_m: f64,
    pub joint_m: f64,
    /// Slab-to-slab tone variation (linear light: the log sd of slab means).
    pub slab_tone_spread: f64,
    /// Band pieces of light and of dark stone, as times the slabs beside them (linear light).
    pub band_light: f64,
    pub band_dark: f64,
    /// The share of a band's length laid in dark and in light pieces (the rest at the field's tone).
    pub band_dark_share: f64,
    pub band_light_share: f64,
    /// A band's runs, in half courses, side by side (a pair repeating across the courses).
    pub band_run_half_courses: [u32; 2],
    /// How a run of the pair's second length is split in some bands, in half courses.
    pub band_split_half_courses: [u32; 2],
    pub measured: String,
}

impl SlabLaying {
    /// The courses' direction (unit world x, z): square to what [`SlabLaying::square_to`] names.
    pub fn along(&self) -> [f64; 2] {
        match self.square_to.as_str() {
            "ferry-building-west-front" => {
                let u = crate::ferry_building::west_front_u();
                [-u[1], u[0]]
            }
            other => panic!("plaza-surveys.json: no frame for squareTo {other}"),
        }
    }
    /// A band and its field of slabs, m.
    pub fn module_m(&self) -> f64 {
        self.band_m + self.slabs_between_bands as f64 * self.length_m
    }
}

/// The surveyed plazas (data/plaza-surveys.json).
pub fn surveys() -> &'static [PlazaSurvey] {
    static S: std::sync::OnceLock<Vec<PlazaSurvey>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let v: Value = serde_json::from_str(include_str!("../data/plaza-surveys.json")).expect("plaza-surveys.json parses");
        serde_json::from_value(v["plazas"].clone()).expect("plaza-surveys.json plazas")
    })
}

/// The structure a surveyed slab plaza is laid in: its record's index in
/// [`surveys`] after the prefix, which the renderer reads back
/// ([`slab_paving_index`]) to lay that record's slabs.
pub const SLAB_PAVING: &str = "plaza-paving-slabs";

/// The slab paving structure's name for survey record `index`.
pub fn slab_paving_name(index: usize) -> String {
    format!("{SLAB_PAVING}:{index}")
}

/// The survey record of a slab paving structure, from its name.
pub fn slab_paving_index(name: &str) -> Option<usize> {
    name.strip_prefix(SLAB_PAVING)?.strip_prefix(':')?.parse::<usize>().ok().filter(|i| *i < surveys().len())
}

pub struct Plan {
    pub plazas: Vec<Plaza>,
    pub skipped: Vec<(String, &'static str, f64)>,
    pub children: Vec<(Vec<Vec<[f64; 2]>>, Bounds)>,
    pub water: Vec<(Vec<Vec<[f64; 2]>>, Bounds)>,
}

/// `inRingsXZ`: even-odd over the outer ring and the holes.
pub fn in_rings(rings: &[Vec<[f64; 2]>], x: f64, z: f64) -> bool {
    let mut inside = false;
    for ring in rings {
        let mut j = ring.len() - 1;
        for i in 0..ring.len() {
            let (a, b) = (ring[i], ring[j]);
            if (a[1] > z) != (b[1] > z) && x < ((b[0] - a[0]) * (z - a[1])) / (b[1] - a[1]) + a[0] {
                inside = !inside;
            }
            j = i;
        }
    }
    inside
}

fn ring_area(r: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    let mut j = r.len() - 1;
    for i in 0..r.len() {
        a += r[j][0] * r[i][1] - r[i][0] * r[j][1];
        j = i;
    }
    a / 2.0
}

fn area_centroid(r: &[[f64; 2]]) -> [f64; 2] {
    let (mut a, mut cx, mut cz) = (0.0, 0.0, 0.0);
    let mut j = r.len() - 1;
    for i in 0..r.len() {
        let f = r[j][0] * r[i][1] - r[i][0] * r[j][1];
        a += f;
        cx += (r[j][0] + r[i][0]) * f;
        cz += (r[j][1] + r[i][1]) * f;
        j = i;
    }
    if !(a.abs() > 1e-9) {
        let (sx, sz) = r.iter().fold((0.0, 0.0), |s, p| (s.0 + p[0], s.1 + p[1]));
        return [sx / r.len() as f64, sz / r.len() as f64];
    }
    [cx / (3.0 * a), cz / (3.0 * a)]
}

/// `plazaFrame`: the longest edge's unit, folded into x > 0, z >= 0.
fn plaza_frame(r: &[[f64; 2]]) -> [f64; 2] {
    let (mut best, mut ux, mut uz) = (0.0, 1.0, 0.0);
    for i in 0..r.len() {
        let (a, b) = (r[i], r[(i + 1) % r.len()]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz);
        if l > best + 1e-9 {
            best = l;
            ux = dx / l;
            uz = dz / l;
        }
    }
    let mut k = 0;
    while k < 4 && !(ux > 0.0 && uz >= 0.0) {
        let t = ux;
        ux = -uz;
        uz = t;
        k += 1;
    }
    [ux, uz]
}

/// FNV-1a over the UTF-16 code units, as the JS's `hash32` (ids are ASCII).
pub fn hash32(s: &str) -> u32 {
    let mut h: u32 = 2166136261;
    for c in s.encode_utf16() {
        h ^= c as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

fn ring_ok(r: &[[f64; 2]]) -> bool {
    r.len() >= 3 && r.iter().all(|p| p[0].is_finite() && p[1].is_finite())
}

/// `planPavedPlazas(city, { buildingAt })`, with the surveyed plazas' records
/// ([`surveys`]; none with `--no-plaza-surveys`).
pub fn plan(k: &PlazaConsts, greens: &[Area], water: &[Area], building_at: Option<&dyn Fn(f64, f64) -> bool>) -> Plan {
    plan_surveyed(k, greens, water, building_at, if crate::features::plaza_surveys() { surveys() } else { &[] })
}

/// [`plan`] with the given survey records (an empty slice: the JS's plan).
pub fn plan_surveyed(k: &PlazaConsts, greens: &[Area], water: &[Area], building_at: Option<&dyn Fn(f64, f64) -> bool>, surveyed: &[PlazaSurvey]) -> Plan {
    let greens: Vec<&Area> = greens.iter().filter(|g| ring_ok(&g.polygon)).collect();
    let water: Vec<(Vec<Vec<[f64; 2]>>, Bounds)> = water
        .iter()
        .filter(|w| w.kind != "beach" && ring_ok(&w.polygon))
        .map(|w| {
            let rings = vec![w.polygon.clone()];
            let b = Bounds::of(&rings);
            (rings, b)
        })
        .collect();
    let in_water = |x: f64, z: f64| water.iter().any(|(r, b)| b.holds(x, z) && in_rings(r, x, z));
    let mut plazas = Vec::new();
    let mut skipped = Vec::new();
    for g in &greens {
        if !(g.ground == "paved" && k.plaza_kinds.contains(&g.kind)) {
            continue;
        }
        let mut rings = vec![g.polygon.clone()];
        rings.extend(g.holes.iter().filter(|h| ring_ok(h)).cloned());
        let bounds = Bounds::of(&rings);
        let area = ring_area(&g.polygon).abs() - g.holes.iter().filter(|h| ring_ok(h)).map(|h| ring_area(h).abs()).sum::<f64>();
        if !(area > 0.0) {
            continue;
        }
        let step = (0.5f64).max((area / k.elevated_sample_count).sqrt());
        let (mut n, mut on_b, mut on_w) = (0usize, 0usize, 0usize);
        let mut z = bounds.min_z + step / 2.0;
        while z < bounds.max_z {
            let mut x = bounds.min_x + step / 2.0;
            while x < bounds.max_x {
                if in_rings(&rings, x, z) {
                    n += 1;
                    if building_at.is_some_and(|f| f(x, z)) {
                        on_b += 1;
                    }
                    if in_water(x, z) {
                        on_w += 1;
                    }
                }
                x += step;
            }
            z += step;
        }
        if n > 0 && on_b as f64 / n as f64 >= k.elevated_share {
            skipped.push((g.id.clone(), "roof", on_b as f64 / n as f64));
            continue;
        }
        if n > 0 && on_w as f64 / n as f64 >= k.elevated_share {
            skipped.push((g.id.clone(), "deck", on_w as f64 / n as f64));
            continue;
        }
        let tagged = k.surface_style.get(&g.surface.to_lowercase()).and_then(|v| v.as_str()).map(|s| s.to_string());
        // Harry Bridges Plaza (`osm-green-r13012670`, immediately east of `osm-green-w27146063` facing
        // the Ferry Building) shares the exact granite slab grid measured from `Ferry_Building_1_2024-02-29.jpeg`
        // when `--corridor-plaza-arch` is active (`--no-corridor-plaza-arch` restores the hash style).
        let survey = surveyed.iter().find(|s| {
            s.id == g.id
                || (crate::features::corridor_plaza_arch()
                    && s.id == "osm-green-w27146063"
                    && g.id == "osm-green-r13012670")
        });
        let style = match survey {
            Some(s) => s.style.clone(),
            None => tagged.unwrap_or_else(|| k.styles[(hash32(&format!("plaza-style:{}", g.id)) as usize) % k.styles.len()].clone()),
        };
        let slab_survey = survey.filter(|s| s.laid == "slabs").and_then(|s| surveys().iter().position(|r| r.id == s.id));
        plazas.push(Plaza { id: g.id.clone(), kind: g.kind.clone(), rings, bounds, area, frame: plaza_frame(&g.polygon), style, slab_survey });
    }
    let owner = |plazas: &Vec<Plaza>, x: f64, z: f64| -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, p) in plazas.iter().enumerate() {
            if !p.bounds.holds(x, z) || !in_rings(&p.rings, x, z) {
                continue;
            }
            best = match best {
                None => Some(i),
                Some(b) if p.area < plazas[b].area || (p.area == plazas[b].area && p.id < plazas[b].id) => Some(i),
                keep => keep,
            };
        }
        best
    };
    let mut children = Vec::new();
    for g in &greens {
        if plazas.iter().any(|p| p.id == g.id) {
            continue;
        }
        let mut rings = vec![g.polygon.clone()];
        rings.extend(g.holes.iter().filter(|h| ring_ok(h)).cloned());
        let b = Bounds::of(&rings);
        if !plazas.iter().any(|p| p.bounds.overlaps(&b)) {
            continue;
        }
        let c = area_centroid(&g.polygon);
        let Some(host) = owner(&plazas, c[0], c[1]) else { continue };
        if !(ring_area(&g.polygon).abs() < plazas[host].area) {
            continue;
        }
        children.push((rings, b));
    }
    Plan { plazas, skipped, children, water }
}

impl Plan {
    /// `regionAt`: the plaza owning the point, unless a child green or water holds it.
    pub fn region_at(&self, x: f64, z: f64) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, p) in self.plazas.iter().enumerate() {
            if !p.bounds.holds(x, z) || !in_rings(&p.rings, x, z) {
                continue;
            }
            best = match best {
                None => Some(i),
                Some(b) if p.area < self.plazas[b].area || (p.area == self.plazas[b].area && p.id < self.plazas[b].id) => Some(i),
                keep => keep,
            };
        }
        let p = best?;
        if self.children.iter().any(|(r, b)| b.holds(x, z) && in_rings(r, x, z)) || self.water.iter().any(|(r, b)| b.holds(x, z) && in_rings(r, x, z)) {
            return None;
        }
        Some(p)
    }
}

// ---- convex cutting (plaza-paving.js `cutConvexOnSegments`) ----

fn convex_area(poly: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        a += p[0] * q[1] - q[0] * p[1];
    }
    a / 2.0
}

pub fn convex_centroid(poly: &[[f64; 2]]) -> [f64; 2] {
    let (mut a, mut cx, mut cz) = (0.0, 0.0, 0.0);
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let f = p[0] * q[1] - q[0] * p[1];
        a += f;
        cx += (p[0] + q[0]) * f;
        cz += (p[1] + q[1]) * f;
    }
    if !(a.abs() > 1e-12) {
        let (sx, sz) = poly.iter().fold((0.0, 0.0), |s, p| (s.0 + p[0], s.1 + p[1]));
        return [sx / poly.len() as f64, sz / poly.len() as f64];
    }
    [cx / (3.0 * a), cz / (3.0 * a)]
}

fn segment_crosses_convex(poly: &[[f64; 2]], ax: f64, az: f64, bx: f64, bz: f64) -> bool {
    let (dx, dz) = (bx - ax, bz - az);
    let len = dx.hypot(dz);
    if !(len > 1e-9) {
        return false;
    }
    let eps = 1e-7 * len.max(1.0);
    let (mut neg, mut pos) = (false, false);
    for p in poly {
        let s = (dx * (p[1] - az) - dz * (p[0] - ax)) / len;
        if s < -1e-6 {
            neg = true;
        } else if s > 1e-6 {
            pos = true;
        }
    }
    if !(neg && pos) {
        return false;
    }
    let sign = if convex_area(poly) >= 0.0 { 1.0 } else { -1.0 };
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let el = (q[0] - p[0]).hypot(q[1] - p[1]);
        if !(el > 1e-9) {
            continue;
        }
        let nx = (-(q[1] - p[1]) * sign) / el;
        let nz = ((q[0] - p[0]) * sign) / el;
        let num = nx * (ax - p[0]) + nz * (az - p[1]);
        let den = nx * dx + nz * dz;
        if den.abs() < 1e-12 * len {
            if num < -1e-9 {
                return false;
            }
            continue;
        }
        let t = -num / den;
        if den > 0.0 {
            t0 = t0.max(t);
        } else {
            t1 = t1.min(t);
        }
        if t0 > t1 {
            return false;
        }
    }
    (t1 - t0) * len > eps + 1e-6
}

fn clip_half(poly: &[[f64; 2]], ax: f64, az: f64, dx: f64, dz: f64, side: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    let push = |out: &mut Vec<[f64; 2]>, p: [f64; 2]| {
        if out.last().is_none_or(|l| (l[0] - p[0]).abs() > 1e-9 || (l[1] - p[1]).abs() > 1e-9) {
            out.push(p);
        }
    };
    let f = |p: [f64; 2]| side * (dx * (p[1] - az) - dz * (p[0] - ax));
    for i in 0..poly.len() {
        let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
        let (fp, fq) = (f(p), f(q));
        if fp >= 0.0 {
            push(&mut out, p);
        }
        if (fp > 0.0 && fq < 0.0) || (fp < 0.0 && fq > 0.0) {
            let t = fp / (fp - fq);
            push(&mut out, [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]);
        }
    }
    while out.len() > 1 && (out[0][0] - out[out.len() - 1][0]).abs() <= 1e-9 && (out[0][1] - out[out.len() - 1][1]).abs() <= 1e-9 {
        out.pop();
    }
    out
}

/// `cutConvexOnSegments`.
pub fn cut_convex(cell: Vec<[f64; 2]>, segments: &[[f64; 4]]) -> Vec<Vec<[f64; 2]>> {
    let mut pieces = vec![cell];
    for &[ax, az, bx, bz] in segments {
        let mut next: Option<Vec<Vec<[f64; 2]>>> = None;
        for k in 0..pieces.len() {
            let piece = &pieces[k];
            if !segment_crosses_convex(piece, ax, az, bx, bz) {
                if let Some(n) = next.as_mut() {
                    n.push(piece.clone());
                }
                continue;
            }
            if next.is_none() {
                next = Some(pieces[..k].to_vec());
            }
            let (dx, dz) = (bx - ax, bz - az);
            for side in [-1.0, 1.0] {
                let part = clip_half(piece, ax, az, dx, dz, side);
                if part.len() >= 3 && convex_area(&part).abs() > 1e-6 {
                    next.as_mut().unwrap().push(part);
                }
            }
        }
        if let Some(n) = next {
            pieces = n;
        }
    }
    pieces
}

/// Distance inward from a sidewalk boundary over which a plaza vertex's
/// elevation blends smoothly from the adjacent sidewalk height back to `level_at`.
pub const WELD_REACH_M: f64 = 1.5;

/// Maximum vertical difference `|plaza_y - walk_y|` welded flush at a
/// plaza-to-sidewalk seam; larger steps remain at `level_at` and receive a
/// vertical curb/skirt face.
pub const WELD_MAX_DELTA_M: f64 = 0.25;

/// Vertical skirt depth dropped below an exposed plaza perimeter edge so it
/// tucks cleanly into lower open ground (`footway_lift - open_ground_lift` is
/// ~0.49 m on flat terrain).
pub const SKIRT_DROP_M: f64 = 0.65;

/// Smooth Hermite falloff: `1.0` at `d <= 0`, `0.0` at `d >= reach`.
fn weld_weight(d: f64, reach: f64) -> f64 {
    if d <= 0.0 {
        1.0
    } else if d >= reach {
        0.0
    } else {
        let t = d / reach;
        1.0 - t * t * (3.0 - 2.0 * t)
    }
}

/// Closest point on segment `[ax, az]..[bx, bz]` to `[px, pz]`, returning
/// `(dist, closest_x, closest_z, unit_nx, unit_nz)` where `(unit_nx, unit_nz)`
/// is a unit normal to the segment.
pub(crate) fn nearest_on_segment(px: f64, pz: f64, seg: [f64; 4]) -> (f64, f64, f64, f64, f64) {
    let (ax, az, bx, bz) = (seg[0], seg[1], seg[2], seg[3]);
    let (dx, dz) = (bx - ax, bz - az);
    let len2 = dx * dx + dz * dz;
    let len = len2.sqrt();
    if !(len > 1e-9) {
        return ((px - ax).hypot(pz - az), ax, az, 1.0, 0.0);
    }
    let t = (((px - ax) * dx + (pz - az) * dz) / len2).clamp(0.0, 1.0);
    let qx = ax + dx * t;
    let qz = az + dz * t;
    let d = (px - qx).hypot(pz - qz);
    (d, qx, qz, -dz / len, dx / len)
}

/// Weld a plaza vertex's elevation flush to an adjacent hard-paved sidewalk
/// when it lies within [`WELD_REACH_M`] of a sidewalk boundary and
/// `|base_y - walk_y| <= WELD_MAX_DELTA_M`.
///
/// When `clip_segs` are supplied (the sidewalk outer-edge segments near this
/// plaza), distance `d` is measured directly to the nearest segment and
/// `paved_hard_at` is probed just across that edge. Otherwise (e.g. when no
/// clip segments are available), concentric 8-direction rings out to
/// [`WELD_REACH_M`] are probed.
pub fn weld_vertex_y(
    x: f64,
    z: f64,
    base_y: f64,
    clip_segs: &[[f64; 4]],
    paved_hard_at: &dyn Fn(f64, f64) -> Option<f64>,
) -> f64 {
    let valid = |h: f64| (h - base_y).abs() <= WELD_MAX_DELTA_M;
    if !clip_segs.is_empty() {
        let mut best: Option<(f64, f64)> = None;
        for &seg in clip_segs {
            let min_x = seg[0].min(seg[2]) - WELD_REACH_M;
            let max_x = seg[0].max(seg[2]) + WELD_REACH_M;
            let min_z = seg[1].min(seg[3]) - WELD_REACH_M;
            let max_z = seg[1].max(seg[3]) + WELD_REACH_M;
            if x < min_x || x > max_x || z < min_z || z > max_z {
                continue;
            }
            let (d, qx, qz, nx, nz) = nearest_on_segment(x, z, seg);
            if d > WELD_REACH_M || best.is_some_and(|(bd, _)| d >= bd) {
                continue;
            }
            let mut found = paved_hard_at(qx, qz).filter(|&h| valid(h));
            if found.is_none() && d > 1e-4 {
                let (ux, uz) = ((qx - x) / d, (qz - z) / d);
                for eps in [0.04, 0.12, 0.28] {
                    if let Some(h) = paved_hard_at(qx + ux * eps, qz + uz * eps).filter(|&h| valid(h)) {
                        found = Some(h);
                        break;
                    }
                }
            }
            if found.is_none() {
                'probe: for eps in [0.04, 0.12, 0.28] {
                    for s in [1.0, -1.0] {
                        if let Some(h) = paved_hard_at(qx + s * nx * eps, qz + s * nz * eps).filter(|&h| valid(h)) {
                            found = Some(h);
                            break 'probe;
                        }
                    }
                }
            }
            if let Some(walk_y) = found {
                best = Some((d, walk_y));
            }
        }
        if let Some((d, walk_y)) = best {
            let w = weld_weight(d, WELD_REACH_M);
            return base_y + (walk_y - base_y) * w;
        }
        if let Some(walk_y) = paved_hard_at(x, z).filter(|&h| valid(h)) {
            return walk_y;
        }
        return base_y;
    }

    if let Some(walk_y) = paved_hard_at(x, z).filter(|&h| valid(h)) {
        return walk_y;
    }
    const DIRS: [[f64; 2]; 8] = [
        [1.0, 0.0],
        [std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
        [0.0, 1.0],
        [-std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2],
        [-1.0, 0.0],
        [-std::f64::consts::FRAC_1_SQRT_2, -std::f64::consts::FRAC_1_SQRT_2],
        [0.0, -1.0],
        [std::f64::consts::FRAC_1_SQRT_2, -std::f64::consts::FRAC_1_SQRT_2],
    ];
    for r in [0.08, 0.35, 0.75, 1.15, WELD_REACH_M] {
        let (mut sum, mut count) = (0.0, 0usize);
        for d in DIRS {
            if let Some(h) = paved_hard_at(x + d[0] * r, z + d[1] * r).filter(|&h| valid(h)) {
                sum += h;
                count += 1;
            }
        }
        if count > 0 {
            let walk_y = sum / count as f64;
            let eff_d = if r <= 0.10 { 0.0 } else { r };
            return base_y + (walk_y - base_y) * weld_weight(eff_d, WELD_REACH_M);
        }
    }
    base_y
}

/// The pieces of every plaza: its bays (`bay` metres in its frame) cut on the
/// region's mapped edges and on footprints, kept where the region holds the
/// piece's centroid and no footprint does. Returns (plaza index, piece).
pub fn pieces(plan: &Plan, bay: f64, footprints: &[(Vec<[f64; 2]>, Bounds)]) -> Vec<(usize, Vec<[f64; 2]>)> {
    pieces_with_segments(plan, bay, footprints, &[])
}

/// Like [`pieces`], additionally splitting each plaza's bays along any
/// external clip segments (such as street/sidewalk outer-edge segments)
/// returned by `clip_segments_for(min_x, min_z, max_x, max_z)`.
pub fn pieces_with_clips(
    plan: &Plan,
    bay: f64,
    footprints: &[(Vec<[f64; 2]>, Bounds)],
    clip_segments_for: Option<&dyn Fn(f64, f64, f64, f64) -> Vec<([f64; 2], [f64; 2])>>,
) -> Vec<(usize, Vec<[f64; 2]>)> {
    let extra: Vec<Vec<[f64; 4]>> = match clip_segments_for {
        Some(f) => plan
            .plazas
            .iter()
            .map(|p| {
                f(p.bounds.min_x, p.bounds.min_z, p.bounds.max_x, p.bounds.max_z)
                    .into_iter()
                    .filter(|(a, b)| (b[0] - a[0]).hypot(b[1] - a[1]) > 1e-6)
                    .map(|(a, b)| [a[0], a[1], b[0], b[1]])
                    .collect()
            })
            .collect(),
        None => Vec::new(),
    };
    pieces_with_segments(plan, bay, footprints, &extra)
}

/// Like [`pieces`], with pre-collected per-plaza external clip segments
/// (`extra_segments[pi]`).
pub fn pieces_with_segments(
    plan: &Plan,
    bay: f64,
    footprints: &[(Vec<[f64; 2]>, Bounds)],
    extra_segments: &[Vec<[f64; 4]>],
) -> Vec<(usize, Vec<[f64; 2]>)> {
    let mut out = Vec::new();
    for (pi, p) in plan.plazas.iter().enumerate() {
        let near_fp: Vec<&(Vec<[f64; 2]>, Bounds)> = footprints.iter().filter(|(_, b)| b.overlaps(&p.bounds)).collect();
        let mut segs: Vec<[f64; 4]> = Vec::new();
        let mut add = |r: &[[f64; 2]]| {
            for i in 0..r.len() {
                let (a, b) = (r[i], r[(i + 1) % r.len()]);
                if (b[0] - a[0]).hypot(b[1] - a[1]) > 1e-6 {
                    segs.push([a[0], a[1], b[0], b[1]]);
                }
            }
        };
        for q in &plan.plazas {
            if q.bounds.overlaps(&p.bounds) {
                q.rings.iter().for_each(|r| add(r));
            }
        }
        for (rings, b) in plan.children.iter().chain(plan.water.iter()) {
            if b.overlaps(&p.bounds) {
                rings.iter().for_each(|r| add(r));
            }
        }
        for (r, _) in &near_fp {
            add(r);
        }
        if let Some(clips) = extra_segments.get(pi) {
            segs.extend_from_slice(clips);
        }
        let (u, v) = (p.frame, [-p.frame[1], p.frame[0]]);
        let (mut a0, mut a1, mut c0, mut c1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for q in &p.rings[0] {
            let (a, c) = (q[0] * u[0] + q[1] * u[1], q[0] * v[0] + q[1] * v[1]);
            a0 = a0.min(a);
            a1 = a1.max(a);
            c0 = c0.min(c);
            c1 = c1.max(c);
        }
        let (ia0, ic0) = ((a0 / bay).floor() as i64, (c0 / bay).floor() as i64);
        let (ia1, ic1) = ((a1 / bay).ceil() as i64, (c1 / bay).ceil() as i64);
        for ia in ia0..ia1 {
            for ic in ic0..ic1 {
                let at = |a: f64, c: f64| [u[0] * a + v[0] * c, u[1] * a + v[1] * c];
                let (a, c) = (ia as f64 * bay, ic as f64 * bay);
                let cell = vec![at(a, c), at(a + bay, c), at(a + bay, c + bay), at(a, c + bay)];
                let cb = Bounds::of(&[cell.clone()]);
                let local: Vec<[f64; 4]> = segs.iter().copied().filter(|s| s[0].max(s[2]) >= cb.min_x && s[0].min(s[2]) <= cb.max_x && s[1].max(s[3]) >= cb.min_z && s[1].min(s[3]) <= cb.max_z).collect();
                for piece in cut_convex(cell, &local) {
                    let m = convex_centroid(&piece);
                    if plan.region_at(m[0], m[1]) != Some(pi) {
                        continue;
                    }
                    if near_fp.iter().any(|(r, b)| b.holds(m[0], m[1]) && in_rings(std::slice::from_ref(r), m[0], m[1])) {
                        continue;
                    }
                    out.push((pi, piece));
                }
            }
        }
    }
    out
}

/// sf-lots-parks's greens and inland water as the JS carpet receives them.
pub fn load_areas(repo_root: &std::path::Path) -> anyhow::Result<(Vec<Area>, Vec<Area>)> {
    use std::io::Read;
    let bytes = std::fs::read(repo_root.join("public/data/sf/sf-lots-parks.json.gz"))?;
    let mut s = String::new();
    flate2::read::GzDecoder::new(&bytes[..]).read_to_string(&mut s)?;
    let v: Value = serde_json::from_str(&s)?;
    let gs = eo_data::groundscale::scale(); // the greens and water at the scaled ground plan
    let ring = |a: &Value| -> Vec<[f64; 2]> { a.as_array().map(|a| a.chunks_exact(2).map(|c| [c[0].as_f64().unwrap_or(f64::NAN) * gs, c[1].as_f64().unwrap_or(f64::NAN) * gs]).collect()).unwrap_or_default() };
    let area = |g: &Value, prefix: &str| Area {
        id: format!("{prefix}{}", g["id"].as_str().map(|s| s.to_string()).unwrap_or_else(|| g["id"].to_string())),
        kind: g["kind"].as_str().unwrap_or("").to_string(),
        ground: g["ground"].as_str().unwrap_or("").to_string(),
        surface: g["surface"].as_str().unwrap_or("").to_string(),
        polygon: ring(&g["polygon"]),
        holes: g["holes"].as_array().map(|h| h.iter().map(ring).filter(|r| r.len() >= 3).collect()).unwrap_or_default(),
    };
    let greens = v["greens"].as_array().map(|a| a.iter().map(|g| area(g, "osm-green-")).filter(|g| g.polygon.len() >= 3).collect()).unwrap_or_default();
    let water = v["water"].as_array().map(|a| a.iter().map(|g| area(g, "osm-water-")).filter(|g| g.polygon.len() >= 3).collect()).unwrap_or_default();
    Ok((greens, water))
}

pub fn footprint_bounds(ring: &[[f64; 2]]) -> Bounds {
    Bounds::of(&[ring.to_vec()])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn test_consts() -> PlazaConsts {
        PlazaConsts {
            plaza_kinds: vec!["common".into()],
            elevated_share: 0.5,
            elevated_sample_count: 16.0,
            styles: vec!["concrete".into()],
            surface_style: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    fn plaza_bay_straddling_sidewalk_edge_is_clipped_cleanly() {
        // 10 m x 10 m square plaza covering x in [0, 10], z in [0, 10].
        // A diagonal sidewalk covers the half-plane x + z < 7.0, with its outer
        // edge running along x + z = 7.0 (from (0, 7) to (7, 0)).
        let area = Area {
            id: "test-plaza".into(),
            kind: "common".into(),
            ground: "paved".into(),
            surface: "concrete".into(),
            polygon: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            holes: vec![],
        };
        let p = plan(&test_consts(), &[area], &[], None);
        assert_eq!(p.plazas.len(), 1);

        let edge_a = [-2.0, 9.0];
        let edge_b = [9.0, -2.0];
        let paved_hard_at = |x: f64, z: f64| -> Option<f64> {
            if x + z < 7.0 { Some(3.08) } else { None }
        };

        let all_pieces = pieces_with_clips(&p, 4.8, &[], Some(&|_, _, _, _| vec![(edge_a, edge_b)]));
        let kept: Vec<Vec<[f64; 2]>> = all_pieces
            .into_iter()
            .filter_map(|(_, piece)| {
                let m = convex_centroid(&piece);
                if paved_hard_at(m[0], m[1]).is_some() {
                    None
                } else {
                    Some(piece)
                }
            })
            .collect();

        assert!(!kept.is_empty(), "expected kept plaza pieces outside the sidewalk");
        let mut touched_edge = false;
        for piece in &kept {
            for v in piece {
                let s = v[0] + v[1];
                assert!(
                    s >= 7.0 - 1e-6,
                    "clipped plaza vertex {:?} extended past sidewalk edge x+z=7.0 (x+z={s})",
                    v
                );
                if (s - 7.0).abs() < 1e-5 {
                    touched_edge = true;
                }
            }
        }
        assert!(touched_edge, "expected clipped plaza vertices lying directly on the sidewalk edge");
    }

    #[test]
    fn surveyed_plazas_cite_a_photo_and_name_a_drawn_style() {
        let os = &crate::data::LandmarksJs::get().open_space;
        assert!(!surveys().is_empty());
        for (i, s) in surveys().iter().enumerate() {
            assert!(s.id.starts_with("osm-green-"), "{}", s.id);
            assert!(os.plaza.styles.contains(&s.style), "{}: style {} is not a plaza style", s.id, s.style);
            let key = format!("plaza{}{}", &s.style[..1].to_uppercase(), &s.style[1..]);
            assert!(os.colors.contains_key(&key), "{}: no {key} tone", s.id);
            assert_eq!(s.laid, "slabs", "{}: the only laying the renderer draws", s.id);
            for (what, v) in [("name", &s.name), ("shows", &s.shows), ("source", &s.source), ("licence", &s.licence), ("measured", &s.slabs.measured)] {
                assert!(!v.trim().is_empty(), "{}: no {what}", s.id);
            }
            assert!(s.url.starts_with("https://commons.wikimedia.org/wiki/File:"), "{}: {}", s.id, s.url);
            // the laying: whole slabs, a band narrower than a course, a joint of millimetres
            let l = &s.slabs;
            assert!(l.course_m > 0.3 && l.length_m > l.course_m && l.length_m < 3.0, "{}: course {} slab {}", s.id, l.course_m, l.length_m);
            assert!(l.slabs_between_bands >= 1 && l.band_m > 0.0 && l.band_m < l.course_m, "{}", s.id);
            assert!(l.joint_m > 0.001 && l.joint_m < 0.03, "{}: joint {}", s.id, l.joint_m);
            assert!(l.band_dark < 1.0 && l.band_light > 1.0 && (0.0..0.3).contains(&l.slab_tone_spread), "{}", s.id);
            assert!(l.band_dark_share > 0.0 && l.band_light_share > 0.0 && l.band_dark_share + l.band_light_share < 1.0, "{}: band shares", s.id);
            let [ra, rb] = l.band_run_half_courses;
            let [sa, sb] = l.band_split_half_courses;
            assert!(ra >= 1 && rb >= 1 && sa >= 1 && sb >= 1 && sa + sb == rb, "{}: band runs {ra} + {rb}, split {sa} + {sb}", s.id);
            let u = l.along();
            assert!((u[0].hypot(u[1]) - 1.0).abs() < 1e-9, "{}", s.id);
            // the renderer finds the record by its structure's name
            assert_eq!(slab_paving_index(&slab_paving_name(i)), Some(i));
        }
        assert_eq!(slab_paving_index("plaza-paving"), None);
        assert_eq!(slab_paving_index(&slab_paving_name(surveys().len())), None);
    }

    #[test]
    fn the_foot_of_market_slabs_run_square_to_the_ferry_building_front() {
        let s = surveys().iter().find(|s| s.id == "osm-green-w27146063").expect("the foot-of-Market record");
        let l = &s.slabs;
        let (u, front) = (l.along(), crate::ferry_building::west_front_u());
        assert!((u[0] * front[0] + u[1] * front[1]).abs() < 1e-9, "the courses square to the front");
        // measured: 0.71-0.72 m courses, 1.02-1.06 m slabs, 0.30-0.33 m bands repeating 2.37-2.39 m (two slabs and a band)
        assert!((0.71..=0.73).contains(&l.course_m) && (1.02..=1.06).contains(&l.length_m) && (0.30..=0.33).contains(&l.band_m));
        assert_eq!(l.slabs_between_bands, 2);
        assert!((2.37..=2.39).contains(&(l.module_m() + 1e-9)), "module {}", l.module_m());
        // measured in linear light against the slabs beside them: dark 0.53-0.61, light 1.61-1.83 (IQR), 27 % each;
        // runs of four and five half courses, a five-run split 2 + 3
        assert!((0.53..=0.61).contains(&l.band_dark) && (1.61..=1.83).contains(&l.band_light), "band {} {}", l.band_dark, l.band_light);
        assert!((l.band_dark_share - 0.27).abs() < 0.02 && (l.band_light_share - 0.27).abs() < 0.02);
        assert_eq!((l.band_run_half_courses, l.band_split_half_courses), ([4, 5], [2, 3]));
    }

    pub(crate) static PLAZA_ARCH_SWITCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_foot_of_market_plaza_is_laid_in_slabs_only_with_its_survey() {
        let _g = PLAZA_ARCH_SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::features::set_corridor_plaza_arch(false);
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let (greens, water) = load_areas(&root).unwrap();
        let k = &crate::data::LandmarksJs::get().open_space.plaza;
        let surveyed = plan_surveyed(k, &greens, &water, None, surveys());
        let before = plan_surveyed(k, &greens, &water, None, &[]);
        let id = "osm-green-w27146063";
        let find = |p: &Plan| p.plazas.iter().find(|p| p.id == id).cloned().expect("the foot-of-Market plaza is planned");
        let (now, was) = (find(&surveyed), find(&before));
        assert_eq!(now.style, "stone");
        assert_eq!(now.slab_survey.map(|i| surveys()[i].id.as_str()), Some(id));
        // off (`--no-plaza-surveys`): the JS's plan, its style the hash of its id (no surface tag)
        assert_eq!(was.slab_survey, None);
        assert_eq!(was.style, k.styles[(hash32(&format!("plaza-style:{id}")) as usize) % k.styles.len()]);
        // every other plaza as before
        assert_eq!(surveyed.plazas.len(), before.plazas.len());
        for (a, b) in surveyed.plazas.iter().zip(&before.plazas) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.frame, b.frame);
            if a.id != id {
                assert_eq!((&a.style, a.slab_survey), (&b.style, None), "{}", a.id);
            }
        }
    }

    #[test]
    fn harry_bridges_plaza_shares_granite_slab_survey_under_corridor_plaza_arch() {
        let _g = PLAZA_ARCH_SWITCH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let (greens, water) = load_areas(&root).unwrap();
        let k = &crate::data::LandmarksJs::get().open_space.plaza;
        let hb_id = "osm-green-r13012670";

        crate::features::set_corridor_plaza_arch(true);
        let on = plan_surveyed(k, &greens, &water, None, surveys());
        crate::features::set_corridor_plaza_arch(false);
        let off = plan_surveyed(k, &greens, &water, None, surveys());

        let hb_on = on.plazas.iter().find(|p| p.id == hb_id).expect("Harry Bridges Plaza planned");
        let hb_off = off.plazas.iter().find(|p| p.id == hb_id).expect("Harry Bridges Plaza planned");
        assert_eq!(hb_on.style, "stone");
        assert_eq!(hb_on.slab_survey, Some(0), "Harry Bridges Plaza must bind plaza-paving-slabs:0 granite bands under --corridor-plaza-arch");
        assert_eq!(hb_off.slab_survey, None, "Harry Bridges Plaza reverts cleanly without --corridor-plaza-arch");
    }

    #[test]
    fn clipped_boundary_vertices_weld_flush_to_adjacent_sidewalk() {
        // Sidewalk covers x < 0.0 at elevation 3.12 m; plaza base datum is 3.00 m (Δ = +0.12 m <= 0.25 m).
        let clip_segs = [[0.0, -10.0, 0.0, 10.0]];
        let paved_hard_at = |x: f64, _z: f64| -> Option<f64> {
            if x < 0.0 { Some(3.12) } else { None }
        };

        // At the clipped edge (d = 0): 100% flush with sidewalk (3.12 m).
        let y_edge = weld_vertex_y(0.0, 0.0, 3.00, &clip_segs, &paved_hard_at);
        assert!((y_edge - 3.12).abs() < 1e-9, "expected 3.12 at seam, got {y_edge}");

        // Halfway through the 1.5 m blend zone (d = 0.75 m): Hermite weight is 0.5 -> 3.06 m.
        let y_mid = weld_vertex_y(0.75, 0.0, 3.00, &clip_segs, &paved_hard_at);
        assert!((y_mid - 3.06).abs() < 1e-9, "expected 3.06 at 0.75 m, got {y_mid}");

        // Beyond WELD_REACH_M (d = 2.0 m): untouched at base_y (3.00 m).
        let y_far = weld_vertex_y(2.0, 0.0, 3.00, &clip_segs, &paved_hard_at);
        assert!((y_far - 3.00).abs() < 1e-9, "expected 3.00 at 2.0 m, got {y_far}");

        // Large step (|Δy| = 0.40 m > WELD_MAX_DELTA_M = 0.25 m): do not weld.
        let high_walk = |x: f64, _z: f64| -> Option<f64> {
            if x < 0.0 { Some(3.40) } else { None }
        };
        let y_step = weld_vertex_y(0.0, 0.0, 3.00, &clip_segs, &high_walk);
        assert!((y_step - 3.00).abs() < 1e-9, "expected no weld for 0.40 m step, got {y_step}");

        // Fallback without clip segments still welds at the boundary.
        let y_fallback = weld_vertex_y(0.02, 0.0, 3.00, &[], &paved_hard_at);
        assert!((y_fallback - 3.12).abs() < 1e-9, "expected radial fallback to weld to 3.12, got {y_fallback}");
    }
}
