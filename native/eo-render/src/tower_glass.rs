//! (`--tower-glass`, off by default; `--no-tower-glass`) A tower's glass in its facade's own grid.
//! The glass of a tower is one sheet, a facade wide and a shaft high, more than a window's frame can
//! say (rooms.rs `bake`: 15.875 m). The shader then counted storeys of 3.6 m and panes of 1.5 m from
//! the world's origin, so ceilings, blinds and the breaks between reflections crossed the real panes.
//!
//! The grid is measured from the facade's own parts, once, when the geometry is loaded: the strips
//! that run along it are the floor bands, the strips that run up it the piers and mullions. It works
//! for any building with such a sheet, in the city or a region; a sheet without floor bands stays as
//! it was. The row of a facade's grid is in the bytes of the glass that a sheet leaves free, and the
//! rows are the last ones of the facades' table (`FacadeGpu::age_buf`, rooms.wgsl `tw_find`).

use crate::scene::Vertex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--tower-glass", "--no-tower-glass"];

/// Facades a table holds, row 0 being none (14 bits of the glass's two bytes).
const FACADES: usize = 1 << 14;
/// The mesh has the floor bands, or the bars, that the grid is of: the shader draws none there.
const BANDS: u16 = 1 << 14;
const BARS: u16 = 1 << 15;

/// Whether `args` turn it on (neither switch: off; the last of the two wins).
fn on_in(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The command line alone: what the loaded geometry carries, which a live toggle cannot redo.
pub fn at_start() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_in(&std::env::args().collect::<Vec<_>>()))
}

/// `--tower-glass`, or a live A/B job's `tower_glass` (lab.rs) in a game started with it.
pub fn on() -> bool {
    crate::lab::toggle_bool("tower_glass", at_start())
}

/// Rows of the facades' table the grids take, two a facade, and facade_sun.rs's after them.
pub fn rows() -> u32 {
    if at_start() { 2 * FACADES as u32 + crate::facade_sun::rows() } else { 0 }
}

pub fn wgsl_constants() -> String {
    let on = on();
    format!(
        "const TW_ROWS: u32 = {}u;\nconst TW_GRID: bool = {};\nconst TW_THROUGH: bool = {};\n",
        rows(),
        on && at_start(),
        on && crate::rooms::real_windows()
    )
}

/// The facade's direction (x, z), its plane's distance and a bar's place along it; a pane's width,
/// the storeys' height, the top of a floor band and the height of the glass over it. Metres.
type Row = [[f32; 4]; 2];

#[derive(Default)]
struct Table {
    /// The facades met so far, by building, plane and corner.
    of: HashMap<(u64, [i32; 4]), u16>,
    rows: Vec<Row>,
    /// How many bands and bars each is from.
    lines: Vec<usize>,
    /// Rows written, in order: a table that has not got them yet starts where it stopped.
    changed: Vec<u16>,
}
static TABLE: Mutex<Option<Table>> = Mutex::new(None);
static CHANGES: AtomicUsize = AtomicUsize::new(0);

impl Table {
    /// The row of a facade. A building's coarser geometry can lack bands or bars that its finer one
    /// has: the grid with more of them stands for all.
    fn add(&mut self, key: (u64, [i32; 4]), grid: Option<&(Row, usize)>) -> Option<u16> {
        let i = match (self.of.get(&key), grid) {
            (Some(&i), None) => return Some(i),
            (Some(&i), Some(g)) if g.1 <= self.lines[usize::from(i) - 1] => return Some(i),
            (Some(&i), Some(_)) => i,
            (None, Some(_)) if self.rows.len() + 1 < FACADES => self.rows.len() as u16 + 1,
            _ => return None,
        };
        let (row, lines) = *grid?;
        if usize::from(i) > self.rows.len() {
            self.rows.push(row);
            self.lines.push(lines);
        } else {
            (self.rows[usize::from(i) - 1], self.lines[usize::from(i) - 1]) = (row, lines);
        }
        self.of.insert(key, i);
        self.changed.push(i);
        CHANGES.store(self.changed.len(), Ordering::Release);
        Some(i)
    }
}

/// The rows one facades' table has not got since `seen`: each one's place after `TW_ROWS`' first.
pub fn flush(seen: &mut usize, mut write: impl FnMut(u64, &[Row])) {
    if *seen == CHANGES.load(Ordering::Acquire) {
        return;
    }
    let table = TABLE.lock().unwrap();
    let Some(t) = table.as_ref() else { return };
    let new = &t.changed[*seen..];
    if new.len() > 32 {
        write(2, &t.rows); // a city block at once, or a region's new table
    } else {
        for &i in new {
            write(2 * u64::from(i), &t.rows[usize::from(i) - 1..usize::from(i)]);
        }
    }
    *seen = t.changed.len();
}

/// A part of the facade as a rectangle on it: along (from, to) and up (from, to).
type Part = [[f64; 2]; 2];

/// Strips that run on across most of the facade, as (from, to) on `axis` (0 along, 1 up): parts no
/// more than `widest` metres wide there, however many make up a strip.
fn strips(parts: &[Part], face: &Part, axis: usize, widest: f64) -> Vec<[f64; 2]> {
    const STEP: f64 = 0.04;
    let ([lo, hi], [r0, r1]) = (face[axis], face[1 - axis]);
    let last = ((hi - lo) / STEP).ceil() as usize;
    let mut run = vec![0.0; last + 1];
    for p in parts.iter().filter(|p| p[axis][1] - p[axis][0] <= widest) {
        let length = p[1 - axis][1].min(r1) - p[1 - axis][0].max(r0);
        let bin = |v: f64| (((v - lo) / STEP).round().max(0.0) as usize).min(last);
        let (from, to) = (bin(p[axis][0]), bin(p[axis][1]));
        if length > 0.0 && from < to {
            run[from] += length;
            run[to] -= length;
        }
    }
    let (mut out, mut sum, mut from) = (vec![], 0.0, None);
    for (i, d) in run.iter().enumerate() {
        sum += d;
        // over half: the piers interrupt a band, the bands a mullion
        match (sum > 0.55 * (r1 - r0), from) {
            (true, None) => from = Some(i),
            (false, Some(f)) => {
                out.push([lo + f as f64 * STEP, lo + i as f64 * STEP]);
                from = None;
            }
            _ => {}
        }
    }
    out.retain(|s| s[1] - s[0] <= widest);
    out
}

/// The first of evenly spaced lines and their spacing, by least squares; some may be missing.
/// None if they are not even to 0.17 m (rms), less than a pier hides.
fn even(at: &[f64]) -> Option<(f64, f64)> {
    let mut gaps: Vec<f64> = at.windows(2).map(|w| w[1] - w[0]).collect();
    if gaps.len() < 2 {
        return None;
    }
    gaps.sort_by(f64::total_cmp);
    let gap = gaps[gaps.len() / 2];
    let mut k = vec![0.0];
    for w in at.windows(2) {
        k.push(k[k.len() - 1] + ((w[1] - w[0]) / gap).round().max(1.0));
    }
    let n = at.len() as f64;
    let (mk, ma) = (k.iter().sum::<f64>() / n, at.iter().sum::<f64>() / n);
    let step = k.iter().zip(at).map(|(k, a)| (k - mk) * (a - ma)).sum::<f64>() / k.iter().map(|k| (k - mk).powi(2)).sum::<f64>();
    let first = ma - step * mk;
    let error = (k.iter().zip(at).map(|(k, a)| (first + step * k - a).powi(2)).sum::<f64>() / n).sqrt();
    (error < 0.17).then_some((first, step))
}

/// What a facade's parts make of its glass: a bar's place, a pane's width, the storeys' height, a
/// band's top and the glass over it, with how many bands and bars say so.
struct Grid {
    bar: f64,
    pane: f64,
    storey: f64,
    top: f64,
    glass: f64,
    bars: usize,
    bands: usize,
}

fn measure(parts: &[Part], face: &Part) -> Option<Grid> {
    // a slab and its sill are under 2.6 m; a louvred plant floor is taller, and is no band
    let bands = strips(parts, face, 1, 2.6);
    let (top, storey) = even(&bands.iter().map(|b| b[1]).collect::<Vec<_>>())?;
    let mut heights: Vec<f64> = bands.iter().map(|b| b[1] - b[0]).collect();
    heights.sort_by(f64::total_cmp);
    let glass = storey - heights[heights.len() / 2];
    if !(2.4..6.5).contains(&storey) || glass < 0.5 {
        return None;
    }
    let middles: Vec<f64> = strips(parts, face, 0, 1.3).iter().map(|b| (b[0] + b[1]) / 2.0).collect();
    let width = face[0][1] - face[0][0];
    // estimate: a unit of a curtain wall is about 1.5 m wide, and no pane is over 3.2 m (float glass
    // is made 3.21 m wide)
    let (bar, spacing, bars) = even(&middles).map_or((face[0][0], width, 0), |(first, step)| (first, step, middles.len()));
    let split = if bars > 0 && spacing <= 3.2 { 1.0 } else { (spacing / 1.5).round().max(1.0) };
    Some(Grid { bar, pane: spacing / split, storey, top, glass, bars: if split == 1.0 { bars } else { 0 }, bands: bands.len() })
}

struct Face {
    /// Outward (x, z), and the plane's distance.
    n: [f64; 2],
    off: f64,
    at: Part,
    verts: Vec<u32>,
}

impl Face {
    fn place(&self, p: [f32; 3]) -> [f64; 2] {
        [f64::from(p[2]) * self.n[0] - f64::from(p[0]) * self.n[1], f64::from(p[1])]
    }

    /// Whether the two are one sheet: in one plane, and no more than `rooms::bake`'s gap apart.
    fn touches(&self, o: &Face) -> bool {
        let near = |k: usize| self.at[k][0] <= o.at[k][1] + crate::rooms::GAP_M && o.at[k][0] <= self.at[k][1] + crate::rooms::GAP_M;
        self.n[0] * o.n[0] + self.n[1] * o.n[1] > 0.9998 && (self.off - o.off).abs() < 0.15 && near(0) && near(1)
    }

    fn join(&mut self, o: Face) {
        for k in 0..2 {
            self.at[k] = [self.at[k][0].min(o.at[k][0]), self.at[k][1].max(o.at[k][1])];
        }
        self.verts.extend(o.verts);
    }
}

/// The rectangle round points on a facade.
fn span(at: &[[f64; 2]; 3]) -> Part {
    [0, 1].map(|k| at.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], a| [lo.min(a[k]), hi.max(a[k])]))
}

fn height_code(v: &Vertex) -> u8 {
    ((v.normal >> 24) as u8 as i8).unsigned_abs()
}

/// The sheets of glass past the frame's limit upwards, each with its plane from its geometry.
fn sheets(vertices: &[Vertex], glass: &[u32]) -> Vec<Face> {
    let mut faces: Vec<Face> = vec![];
    for t in glass.chunks_exact(3) {
        let v = [0, 1, 2].map(|k| &vertices[t[k] as usize]);
        if v.iter().any(|v| height_code(v) < 127) {
            continue;
        }
        let p = v.map(|v| glam::Vec3::from(v.pos).as_dvec3());
        let mut n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        let out = eo_assets::glb::unpack_normal(v[0].normal);
        if n.x * f64::from(out.x) + n.z * f64::from(out.z) < 0.0 {
            n = -n;
        }
        if n.x.hypot(n.z) < 0.999 {
            continue;
        }
        let mut f = Face { n: [n.x, n.z], off: p[0].x * n.x + p[0].z * n.z, at: [[0.0; 2]; 2], verts: t.to_vec() };
        let at = v.map(|v| f.place(v.pos));
        f.at = span(&at);
        // a sheet that has grown may now touch one it did not
        while let Some(i) = faces.iter().position(|o| f.touches(o)) {
            f.join(faces.swap_remove(i));
        }
        faces.push(f);
    }
    faces
}

/// Whose glass it is: what tells buildings apart, its group in the facades' table, and the names of the
/// palette's materials.
pub struct Owner<'a> {
    pub id: u64,
    pub group: u32,
    pub palette: &'a [String],
}

/// Writes into a building's glass which facade grid each sheet is in. `glass` and `solid` are its
/// triangles by the material's kind, over `vertices`.
pub fn stamp(vertices: &mut [Vertex], glass: &[u32], solid: &[u32], owner: &Owner) {
    crate::facade_sun::forget(owner.id);
    for f in sheets(vertices, glass) {
        // rectangles on the facade, by their corners in centimetres: both triangles of one span it
        let mut parts = HashMap::new();
        for t in solid.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| &vertices[t[k] as usize]);
            let out = eo_assets::glb::unpack_normal(v[0].normal);
            // the bands and piers stand up to a deep reveal in front of the glass
            // estimate: 0.9 m, more than any reveal and its fin; and a hand's breadth behind it
            let before = f64::from(v[0].pos[0]) * f.n[0] + f64::from(v[0].pos[2]) * f.n[1] - f.off;
            if f64::from(out.x) * f.n[0] + f64::from(out.z) * f.n[1] < 0.97 || !(-0.1..0.9).contains(&before) {
                continue;
            }
            let at = v.map(|v| f.place(v.pos));
            let part = span(&at);
            parts.insert(part.map(|p| p.map(|v| (v * 100.0).round() as i32)), part);
        }
        let parts: Vec<Part> = parts.into_values().collect();
        let grid = measure(&parts, &f.at);
        let row = grid.as_ref().map(|g| {
            let r = [[-f.n[1], f.n[0], f.off, g.bar], [g.pane, g.storey, g.top, g.glass]];
            (r.map(|r| r.map(|v| v as f32)), g.bands + g.bars)
        });
        let heading = (f.n[1].atan2(f.n[0]).to_degrees() / 2.0).round();
        let key = (owner.id, [heading, (2.0 * f.off).round(), f.at[0][0].round(), f.at[1][0].round()].map(|v| v as i32));
        let found = TABLE.lock().unwrap().get_or_insert_default().add(key, row.as_ref());
        let first = &vertices[f.verts[0] as usize];
        let material = owner.palette.get((first.color >> 24) as usize).map_or("", String::as_str);
        crate::facade_sun::add(owner.id, key.1, mirror(&f, &parts, found, crate::facade_sun::glass_kind(material, (first.normal >> 24) as u8 as i8 <= 0) + 8 * owner.group));
        let own = grid.map_or(0, |g| BANDS | if g.bars > 0 { BARS } else { 0 });
        for &i in &f.verts {
            let v = &mut vertices[i as usize];
            let [r, g, b, slot] = v.color.to_le_bytes();
            let ([r, g], b) = match found {
                Some(i) => ((i | own).to_le_bytes(), b | 127),
                // a sheet both ways has nothing in them: no row
                None if b & 127 == 127 => ([0, 0], b),
                None => ([r, g], b),
            };
            v.color = u32::from_le_bytes([r, g, b, slot]);
        }
    }
}

/// The sheet as a mirror of the sun (facade_sun.rs), its panes those of its row, or without one those
/// that rooms.wgsl `rm_pane_normal` gives a sheet: 1.5 x 1.8 m from the world's origin.
fn mirror(f: &Face, parts: &[Part], row: Option<u16>, glass: u32) -> crate::facade_sun::Mirror {
    let row = row.and_then(|i| TABLE.lock().unwrap().as_ref().map(|t| t.rows[usize::from(i) - 1]));
    let share = if row.is_some() {
        1.0 // (the row has the bands, which are most of what is not glass)
    } else {
        let area = |p: &Part| (p[0][1].min(f.at[0][1]) - p[0][0].max(f.at[0][0])).max(0.0) * (p[1][1].min(f.at[1][1]) - p[1][0].max(f.at[1][0])).max(0.0);
        (1.0 - parts.iter().map(area).sum::<f64>() / area(&f.at)).clamp(0.0, 1.0)
    };
    let [at, size] = row.unwrap_or([[-f.n[1], f.n[0], f.off, 0.0].map(|v| v as f32), [1.5, 1.8, 0.0, 1.8]]);
    crate::facade_sun::Mirror([at, size, [f.at[0][0], f.at[0][1], f.at[1][0], f.at[1][1]].map(|v| v as f32), [glass as f32, share as f32, 0.0, 0.0]])
}

/// `stamp` for the buildings of a loaded kit tile.
pub fn stamp_pack(pack: &mut crate::kit::Pack, set: &crate::kit::KitSet) {
    if !at_start() {
        return;
    }
    for b in &pack.buildings {
        let vertices = &mut pack.vertices[b.vertex_start as usize..][..b.vertex_count as usize];
        if vertices.iter().all(|v| height_code(v) < 127) {
            continue;
        }
        let of = |glass: bool| -> Vec<u32> {
            let kind = |pal: u8| set.palette_glass.get(usize::from(pal)).copied().unwrap_or(false);
            b.splits.iter().filter(|s| kind(s.2) == glass).flat_map(|&(s, c, _)| &pack.indices[s as usize..(s + c) as usize]).copied().collect()
        };
        let group = set.building_group.get(b.building as usize).copied().unwrap_or(0);
        stamp(vertices, &of(true), &of(false), &Owner { id: u64::from(b.building), group, palette: &set.palette });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wgsl_cpu::{Shader, V};
    use glam::Vec3;

    #[test]
    fn the_switch_is_opt_in_and_the_last_one_wins() {
        let a = |s: &[&str]| on_in(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--tower-glass"]) && !a(&["--tower-glass", "--no-tower-glass"]));
        assert!(wgsl_constants().contains("TW_ROWS: u32 = 0u") && wgsl_constants().contains("TW_GRID: bool = false"));
    }

    /// A 24 x 60 m facade turned 30 degrees: storeys of 3.8 m, bands of 1.2 m, mullions every 1.6 m.
    struct Tower {
        v: Vec<Vertex>,
        glass: Vec<u32>,
        solid: Vec<u32>,
        n: Vec3,
        t: Vec3,
    }

    const STOREY: f32 = 3.8;
    const BAND: f32 = 1.2;
    const PANE: f32 = 1.6;
    const CORNER: Vec3 = Vec3::new(1410.0, 9.0, -1015.0);

    impl Tower {
        fn quad(&mut self, a: [f32; 2], y: [f32; 2], out: f32) -> [u32; 6] {
            let base = self.v.len() as u32;
            for (a, y) in [(a[0], y[0]), (a[1], y[0]), (a[1], y[1]), (a[0], y[1])] {
                let normal = eo_assets::glb::pack_normal(self.n);
                self.v.push(Vertex { pos: (CORNER + self.t * a + Vec3::Y * y + self.n * out).into(), normal, color: 0x2a00_0000 });
            }
            [0, 1, 2, 0, 2, 3].map(|i| i + base)
        }

        fn new(bands: bool, bars: bool) -> Self {
            let n = Vec3::new(30f32.to_radians().cos(), 0.0, 30f32.to_radians().sin());
            let mut t = Tower { v: vec![], glass: vec![], solid: vec![], n, t: Vec3::new(-n.z, 0.0, n.x) };
            t.glass = t.quad([0.0, 24.0], [0.0, 60.0], 0.0).to_vec();
            for v in &mut t.v {
                v.normal = (v.normal & 0x00ff_ffff) | (0x81 << 24); // an office's, at the limit
                v.color = 0x2a7f_0000;
            }
            for k in 0..15 {
                if bands && k != 7 {
                    let y = 2.0 + STOREY * k as f32; // a band's top; the eighth is behind a plant floor's louvres
                    let q = t.quad([0.0, 24.0], [y - BAND, y], 0.2);
                    t.solid.extend(q);
                }
            }
            for k in 1..15 {
                if bars {
                    let a = PANE * k as f32;
                    let q = t.quad([a - 0.04, a + 0.04], [0.0, 60.0], 0.12);
                    t.solid.extend(q);
                }
            }
            t
        }

        fn stamped(mut self, owner: u64) -> (Self, [u8; 4]) {
            let (glass, solid) = (self.glass.clone(), self.solid.clone());
            stamp(&mut self.v, &glass, &solid, &Owner { id: owner, group: 0, palette: &[] });
            let c: Vec<_> = glass.iter().map(|&i| self.v[i as usize].color.to_le_bytes()).collect();
            assert!(c.iter().all(|x| *x == c[0]), "one sheet, one row");
            (self, c[0])
        }
    }

    fn row(c: [u8; 4]) -> Row {
        let i = u16::from_le_bytes([c[0], c[1]]) & (BANDS - 1);
        TABLE.lock().unwrap().as_ref().unwrap().rows[usize::from(i) - 1]
    }

    /// The storeys and the panes are the facade's, with a band missing, and the palette slot stays.
    #[test]
    fn a_facades_grid_is_measured_from_its_bands_and_bars() {
        let (_, c) = Tower::new(true, true).stamped(1);
        let [_, [pane, storey, top, glass]] = row(c);
        assert!((pane - PANE).abs() < 0.01 && (storey - STOREY).abs() < 0.01, "{pane} {storey}");
        assert!((glass - (STOREY - BAND)).abs() < 0.05, "{glass}");
        let off = (top - CORNER.y - 2.0) / STOREY;
        assert!((off - off.round()).abs() * STOREY < 0.05, "a band's top at {top}");
        assert_eq!((c[1] >> 6, c[2], c[3]), (3, 127, 0x2a), "bands and bars, at the limit, its slot");
    }

    /// A coarse mesh of the same building with neither takes the grid of the fine one, and says that
    /// it has no bands; a building with none anywhere has no row.
    #[test]
    fn a_coarse_mesh_takes_the_fine_ones_grid() {
        let (_, fine) = Tower::new(true, true).stamped(2);
        let (_, coarse) = Tower::new(false, false).stamped(2);
        assert_eq!(row(fine), row(coarse));
        assert_eq!(coarse[1] >> 6, 0);
        let (_, none) = Tower::new(false, false).stamped(3);
        assert_eq!(none, [0, 0, 127, 0x2a]);
        let (_, painted) = Tower::new(true, false).stamped(4);
        assert!(painted[1] >> 6 == 1 && (row(painted)[1][0] - 1.5).abs() < 1e-3, "24 m without bars: 16 panes");
    }

    /// The shader's own function finds the pane a point is on, for glass with a row and only there.
    #[test]
    fn the_shader_finds_the_pane() {
        let (t, c) = Tower::new(true, true).stamped(5);
        let text = include_str!("rooms.wgsl");
        let from = text.find("struct TwPane {").unwrap();
        let body = &text[from..from + text[from..].find("// (`--facade-glass`) a kit pane's own normal").unwrap()];
        let src = format!(
            "@group(0) @binding(0) var<storage, read> fa_ages: array<vec4<f32>>;\nconst TW_ROWS: u32 = {}u;\nconst TW_GRID: bool = true;\n{body}\n\
             fn probe(c: vec4<f32>, p: vec3<f32>) -> vec4<f32> {{ tw_find(c, p); return vec4<f32>(tw.at, tw.cell) * select(0.0, 1.0, tw.found); }}\n",
            2 * FACADES
        );
        let s = Shader::new(wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src))));
        let mut rows = vec![[0.0f32; 4]; 40 + 2 * FACADES];
        flush(&mut 0, |i, r| rows[40 + i as usize..][..2 * r.len()].copy_from_slice(r.as_flattened()));
        s.store(&s.global("fa_ages"), V::L(rows.iter().map(|r| V::vec(r)).collect()));
        let pane = |c: [u8; 4]| V::vec(&[f32::from(c[0]) / 255.0, f32::from(c[1]) / 255.0, f32::from(c[2]) / 255.0, -1.0]);
        let at = |a: f32, y: f32, out: f32| V::vec(&(CORNER + t.t * a + Vec3::Y * y + t.n * out).to_array());
        let probe = |c: [u8; 4], p: V| s.call("probe", vec![pane(c), p]).unwrap().floats();
        let (p, q) = (probe(c, at(3.0 * PANE + 0.5, 2.0 + 4.0 * STOREY + 0.7, 0.0)), probe(c, at(5.0 * PANE + 0.5, 2.0 + 6.0 * STOREY + 0.7, 0.0)));
        assert!((p[0] - 0.5).abs() < 0.03 && (p[1] - 0.7).abs() < 0.05, "{p:?}");
        assert_eq!((q[2] - p[2], q[3] - p[3]), (2.0, 2.0));
        assert_eq!(probe(c, at(3.0, 5.0, 1.0)), [0.0; 4], "a row of another plane");
        assert_eq!(probe([0, 0, 127, 0], at(3.0, 5.0, 0.0)), [0.0; 4], "no row");
    }
}
