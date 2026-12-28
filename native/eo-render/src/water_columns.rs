//! (`--long-reflections`) Which lamps' columns a pixel of the sea reads.
//!
//! The sea about the eye is cut into [`WEDGES`] wedges of azimuth. A column
//! runs along the line from the eye to its lamp, so a wedge holds the lamps
//! whose columns cross it: the [`KEPT`] that lay the most light in it, one
//! record each, and one record more for the rest of the lamps standing in the
//! wedge (their summed light, at their mean distance and height, spread over
//! the wedge's width). A pixel reads at most [`SLOTS`] records, whatever the
//! far shore holds (sky_fx.wgsl `far_column_*`). The lists depend on where
//! the eye stands, not where it looks; they are made again, on their own
//! thread, when it has moved.

use crate::hlod_lights::FarLamp;
use bytemuck::Zeroable;
use std::sync::{Arc, Mutex};

pub const WEDGES: usize = 1024;
pub const KEPT: usize = 14;
/// The kept lamps and the rest's records (sky_fx.wgsl `FX_SLOTS`): one for
/// each range of distances, so no sum of a near and a far shore stands for a
/// place between them, over open water.
pub const SLOTS: usize = KEPT + BANDS;
const BANDS: usize = 3;
const BAND_M: [f32; BANDS - 1] = [1500.0, 5000.0];

fn band(dist: f32) -> usize {
    BAND_M.iter().filter(|&&edge| dist > edge).count()
}
/// `FarLamp::pad` of a light that shines all ways (no lantern's cut-off).
pub const ALL_ROUND: f32 = 2.0;
/// A summed record's `pad` is negative: -(1 + its mirror points' spread in
/// depression, rad). A kept lamp's `pad` is the
/// half angle (rad) it is listed over: its column is drawn no wider, so no
/// wedge's edge can cut it.
/// The widest a listed column spreads either side of its lamp's bearing (rad).
const WIDEST: f32 = 0.04;
/// The summed rest thins sideways over at least this either side (rad), so a
/// field of lamps ends with its last lamps' fall-off and at no line.
const REST_SPREAD: f32 = 0.035;
/// The eye moves this far (m) before the lists are made again.
const MOVED_M: f32 = 3.0;

pub struct Lists {
    /// `WEDGES` heads (pos: reach, count), then `SLOTS` records a wedge.
    pub records: Vec<FarLamp>,
    /// Lamps whose columns cross each wedge: what a pixel there would read with no cap.
    pub crossing: Vec<u32>,
}

impl Lists {
    /// The median and largest of the reads over the wedges that have any,
    /// uncapped and capped.
    pub fn reads(&self) -> [u32; 4] {
        let mut before: Vec<u32> = self.crossing.iter().copied().filter(|&n| n > 0).collect();
        let mut after: Vec<u32> = (0..WEDGES).map(|w| self.records[w].pos[1] as u32).filter(|&n| n > 0).collect();
        before.sort_unstable();
        after.sort_unstable();
        let at = |v: &[u32]| [v.get(v.len() / 2).copied().unwrap_or(0), v.last().copied().unwrap_or(0)];
        let (b, a) = (at(&before), at(&after));
        [b[0], b[1], a[0], a[1]]
    }
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// sky_fx.wgsl `fx_column_width`: one sigma of a column's half width (rad).
pub fn column_width(across: f32, h: f32, dist: f32) -> f32 {
    (2.0 * across * h / dist.max(1.0)).max(0.0012)
}

/// The lists for an eye at `eye` over a sea at `sea_y`; `wind`: the wind's
/// spread with `--wind-slopes` (long_reflections.rs `spread`).
pub fn build(lamps: &[FarLamp], eye: [f32; 3], sea_y: f32, wind: Option<[f32; 4]>) -> Lists {
    let mut records = vec![FarLamp::zeroed(); WEDGES * (1 + SLOTS)];
    let mut crossing = vec![0u32; WEDGES];
    let he = eye[1] - sea_y;
    if he < 0.3 {
        return Lists { records, crossing };
    }
    let step = std::f32::consts::TAU / WEDGES as f32;
    // every lamp's column as seen from this eye
    let mut columns = Vec::with_capacity(lamps.len());
    for (i, l) in lamps.iter().enumerate() {
        let hl = l.pos[1] - sea_y;
        let (dx, dz) = (l.pos[0] - eye[0], l.pos[2] - eye[2]);
        let dist = dx.hypot(dz);
        if hl < 0.5 || !(2.0..=40_000.0).contains(&dist) || l.candela <= 0.0 {
            continue;
        }
        // a street lantern throws little level with itself; a high lamp (a
        // bridge's string, a tower's) shines all ways; a red beacon flashes
        let up = he + hl;
        let cos_nadir = up / dist.hypot(up);
        let lantern = smooth(0.03, 0.34, cos_nadir).max(0.1);
        // (the far shore's records are drawn at their whole candela: their
        // columns take the same)
        let mut toward = if l.pad == ALL_ROUND || l.pad == crate::far_shore_lights::MARK { 1.0 } else { lantern + (1.0 - lantern) * smooth(12.0, 20.0, hl) };
        if l.color[0] > 3.0 * l.color[1].max(l.color[2]) {
            toward *= 0.15;
        }
        let cd = l.candela * toward;
        // the light of its column at the mirror point, but for the slopes' constant
        let xs = (dist * he / up).max(1.0);
        let sin = up / dist.hypot(up);
        let fresnel = 0.02 + 0.98 * (1.0 - sin).powi(5);
        let d2 = (dist - xs) * (dist - xs) + hl * hl;
        let luma = 0.2126 * l.color[0] + 0.7152 * l.color[1] + 0.0722 * l.color[2];
        let strength = cd * luma * fresnel / (d2.max(1.0) * (sin + 0.05));
        if !(strength > 0.0) {
            continue;
        }
        let slope = crate::long_reflections::slopes([dx / dist, dz / dist], wind);
        // the column's angular half width: the slopes across the view turn the
        // image by 2 sigma h / dist, nearly the same all the way to the eye
        let angle = (4.5 * column_width(slope[1], hl, dist)).clamp(step, WIDEST);
        let az = dz.atan2(dx).rem_euclid(std::f32::consts::TAU);
        let spread = angle.max(REST_SPREAD);
        let first = ((az - spread) / step).floor() as i64;
        let last = ((az + spread) / step).floor() as i64;
        // its light's shares over those wedges: a tent about its bearing
        let tent = |n: i64| (1.0 - ((n as f32 + 0.5) * step - az).abs() / (spread + step)).max(0.0);
        let whole: f32 = (first..=last).map(tent).sum();
        columns.push(Column { lamp: i as u32, cd, strength, angle, az, first, last, whole, dist, hl });
    }
    let wrap = |n: i64| n.rem_euclid(WEDGES as i64) as usize;
    let tent = |c: &Column, n: i64| (1.0 - ((n as f32 + 0.5) * step - c.az).abs() / (c.angle.max(REST_SPREAD) + step)).max(0.0) / c.whole;
    // the columns: in every [`CELL`] wedges the [`PER_CELL`] lamps that lay the
    // most light, chosen by the lamp and not by the wedge, so a column is
    // whole over its width (a choice that differs between neighbouring wedges
    // is a hard edge)
    let mut cells = vec![(0f32, 0u32, [(0f32, usize::MAX); PER_CELL]); WEDGES.div_ceil(CELL)];
    for (i, c) in columns.iter().enumerate() {
        let cell = &mut cells[(c.az / step) as usize % WEDGES.div_ceil(CELL)];
        cell.0 += c.strength;
        cell.1 += 1;
        let low = (0..PER_CELL).min_by(|&a, &b| cell.2[a].0.total_cmp(&cell.2[b].0)).unwrap_or(0);
        if c.strength > cell.2[low].0 {
            cell.2[low] = (c.strength, i);
        }
    }
    // a chosen lamp's column takes what stands out of its cell's crowd: all of
    // it where the cell holds few, its excess over the mean among many
    let mut owns = vec![0f32; columns.len()];
    for &(total, n, top) in &cells {
        for (strength, i) in top {
            if i != usize::MAX {
                let crowd = smooth(PER_CELL as f32, 8.0 * PER_CELL as f32, n as f32);
                owns[i] = (1.0 - crowd * (total / n as f32 / strength).min(1.0)).max(0.0);
            }
        }
    }
    // per wedge: the kept (score, lamp, its candela toward the eye, angle)
    let mut kept: Vec<Vec<(f32, u32, f32, f32)>> = vec![Vec::with_capacity(KEPT); WEDGES];
    // per wedge and range, the rest: summed colour x candela, weight, the
    // mirror point's depression and its square, height
    let mut rest = vec![[0f32; 7]; WEDGES * BANDS];
    for (c, &own) in columns.iter().zip(&owns) {
        let l = &lamps[c.lamp as usize];
        for n in c.first..=c.last {
            let w = wrap(n);
            crossing[w] += 1;
            let share = tent(c, n);
            let mut add_rest = |part: f32, cd: f32, lamp: &FarLamp, strength: f32, dist: f32, hl: f32| {
                let r = &mut rest[w * BANDS + band(dist)];
                let seen = (he + hl).atan2(dist);
                for k in 0..3 {
                    r[k] += lamp.color[k] * cd * part;
                }
                let weight = strength * part;
                r[3] += weight;
                r[4] += weight * seen;
                r[5] += weight * seen * seen;
                r[6] += weight * hl;
            };
            add_rest(share * (1.0 - own), c.cd, l, c.strength, c.dist, c.hl);
            let off = ((n as f32 + 0.5) * step - c.az).abs();
            if own <= 0.0 || n < ((c.az - c.angle) / step).floor() as i64 || n > ((c.az + c.angle) / step).floor() as i64 {
                continue;
            }
            let score = c.strength * own * (-0.5 * (off / (c.angle / 3.0)).powi(2)).exp();
            let mine = (score, c.lamp, c.cd * own, c.angle);
            let list = &mut kept[w];
            let mut out = None;
            if list.len() < KEPT {
                list.push(mine);
            } else {
                let mut low = 0;
                for k in 1..KEPT {
                    if list[k].0 < list[low].0 {
                        low = k;
                    }
                }
                if score > list[low].0 {
                    out = Some(std::mem::replace(&mut list[low], mine));
                } else {
                    out = Some(mine);
                }
            }
            // what the cap turns away joins the shimmer where it was turned away
            if let Some((_, j, cd, angle)) = out {
                let o = &lamps[j as usize];
                let (ox, oz) = (o.pos[0] - eye[0], o.pos[2] - eye[2]);
                let part = step / (2.0 * angle);
                add_rest(part.min(1.0), cd, o, c.strength, ox.hypot(oz), o.pos[1] - sea_y);
            }
        }
    }
    for w in 0..WEDGES {
        let mut n = 0;
        let mut reach = 0f32;
        let base = WEDGES + w * SLOTS;
        for &(_, j, cd, angle) in &kept[w] {
            let l = lamps[j as usize];
            records[base + n] = FarLamp { candela: cd, pad: angle, ..l };
            reach = reach.max((l.pos[0] - eye[0]).hypot(l.pos[2] - eye[2]));
            n += 1;
        }
        let mut rests = 0;
        for r in &rest[w * BANDS..(w + 1) * BANDS] {
            if r[3] <= 0.0 {
                continue;
            }
            // at the distance whose mirror point lies where the sum's do, and
            // as deep in the view as they are spread
            let (seen, h) = (r[4] / r[3], r[6] / r[3]);
            let spread = (r[5] / r[3] - seen * seen).max(0.0).sqrt();
            let d = (he + h) / seen.tan().max(1e-6);
            let az = (w as f32 + 0.5) * step;
            records[base + n] = FarLamp { pos: [eye[0] + d * az.cos(), sea_y + h, eye[2] + d * az.sin()], candela: 1.0, color: [r[0], r[1], r[2]], pad: -(1.0 + spread) };
            reach = reach.max(d);
            n += 1;
            rests += 1;
        }
        records[w].pos = [reach, n as f32, rests as f32];
        if let Some([u, c, x, z]) = wind {
            records[w].color = [u, c, 0.0];
            records[w].candela = x;
            records[w].pad = z;
        }
    }
    // a pixel blends the rest of its own wedge with the nearer neighbour's,
    // so a wedge reaches as far as its neighbours' rests
    let heads: Vec<[f32; 3]> = (0..WEDGES).map(|w| records[w].pos).collect();
    for w in 0..WEDGES {
        for j in [(w + WEDGES - 1) % WEDGES, (w + 1) % WEDGES] {
            if heads[j][2] > 0.0 {
                records[w].pos[0] = records[w].pos[0].max(heads[j][0]);
            }
        }
    }
    Lists { records, crossing }
}

/// Columns are chosen by cells of this many wedges (0.7 deg), this many a cell.
const CELL: usize = 3;
const PER_CELL: usize = 2;

struct Column {
    lamp: u32,
    cd: f32,
    strength: f32,
    angle: f32,
    az: f32,
    first: i64,
    last: i64,
    whole: f32,
    dist: f32,
    hl: f32,
}

struct State {
    /// The eye the lists in the buffer (or in the making) are for.
    eye: Option<[f32; 3]>,
    wind: Option<[f32; 4]>,
    job: Option<std::thread::JoinHandle<Lists>>,
    told: bool,
}

pub struct Columns {
    lamps: Arc<Vec<FarLamp>>,
    pub buffer: wgpu::Buffer,
    state: Mutex<State>,
}

impl Columns {
    pub fn new(device: &wgpu::Device, lamps: Vec<FarLamp>) -> Self {
        let bytes = (WEDGES * (1 + SLOTS) * std::mem::size_of::<FarLamp>()) as u64;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("sky-far-column-lists"), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self { lamps: Arc::new(lamps), buffer, state: Mutex::new(State { eye: None, wind: None, job: None, told: false }) }
    }

    /// Once a frame. The first lists are made at once (a still shot has them
    /// from its first frame); later ones on a thread, written when done.
    pub fn update(&self, queue: &wgpu::Queue, eye: [f32; 3]) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.job.as_ref().is_some_and(|j| j.is_finished()) {
            if let Ok(lists) = s.job.take().expect("a finished job").join() {
                queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&lists.records));
            }
        }
        let sea_y = eo_landmarks::LandmarksJs::get().sea_level_y as f32;
        let moved = |from: [f32; 3]| (eye[0] - from[0]).hypot(eye[2] - from[2]) > MOVED_M || (eye[1] - from[1]).abs() > 0.1 * (from[1] - sea_y).abs().max(1.0);
        let wind = crate::long_reflections::wind().then(|| {
            let [u, dir] = crate::water::bay_wind();
            crate::long_reflections::spread(u, dir)
        });
        // a turn of the switch, or of the wind by enough to see
        let turned = match (wind, s.wind) {
            (Some(a), Some(b)) => (0..4).any(|k| (a[k] - b[k]).abs() > [0.003, 0.003, 0.15, 0.15][k]),
            (a, b) => a.is_some() != b.is_some(),
        };
        if s.job.is_some() || (!turned && !s.eye.is_none_or(moved)) {
            return;
        }
        // a jump (a new shot, a teleport, the wind) does not wait for a thread
        let jumped = turned || s.eye.is_none_or(|from| (eye[0] - from[0]).hypot(eye[2] - from[2]) > 50.0);
        s.eye = Some(eye);
        s.wind = wind;
        if jumped {
            let lists = build(&self.lamps, eye, sea_y, wind);
            if !s.told && eye[1] > sea_y {
                let [b, bm, a, am] = lists.reads();
                eprintln!("long-reflections: {} lamps; reads a sea pixel (median/most over wedges) {b}/{bm} uncapped, {a}/{am} by wedge", self.lamps.len());
                s.told = true;
            }
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&lists.records));
        } else {
            let lamps = self.lamps.clone();
            s.job = std::thread::Builder::new().name("water-columns".into()).spawn(move || build(&lamps, eye, sea_y, wind)).ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A far shore 2 km off: `n` lamps in 600 m of depth over 60 degrees.
    fn shore(n: usize) -> Vec<FarLamp> {
        (0..n)
            .map(|i| {
                let u = |k: u64| (((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(k as u32 * 17) >> 40) as f32) / (1 << 24) as f32;
                let (az, d) = ((u(1) - 0.5) * 1.05, 2000.0 + 600.0 * u(2));
                FarLamp { pos: [d * az.cos(), 8.0 + 30.0 * u(3), d * az.sin()], candela: 500.0 + 1500.0 * u(4), color: [1.0; 3], pad: 0.0 }
            })
            .collect()
    }

    #[test]
    fn a_pixel_reads_at_most_the_kept_and_one_and_no_light_is_lost_from_the_rest() {
        let lamps = shore(20_000);
        let lists = build(&lamps, [0.0, 5.0, 0.0], -0.55, None);
        let [b, bm, a, am] = lists.reads();
        eprintln!("columns: reads uncapped {b}/{bm}, capped {a}/{am}");
        assert!(bm > 100 && am <= SLOTS as u32 && a > 0);
        // the summed records carry the colour x candela of what they stand for
        let rest: f32 = (0..WEDGES).flat_map(|w| (0..SLOTS).map(move |k| WEDGES + w * SLOTS + k)).map(|i| lists.records[i]).filter(|r| r.pad < 0.0).map(|r| r.color[0]).sum();
        let all: f32 = lamps.iter().map(|l| l.candela).sum();
        assert!(rest > 0.2 * all && rest <= all, "{rest} of {all}");
    }

    #[test]
    fn a_lamp_is_listed_in_every_wedge_its_column_is_drawn_in() {
        let lamp = FarLamp { pos: [0.0, 60.0, -800.0], candela: 600.0, color: [1.0; 3], pad: 0.0 };
        let step = std::f32::consts::TAU / WEDGES as f32;
        // due north is three quarters of the way round from east through south
        let home = WEDGES * 3 / 4;
        for he in [2.0, 9.0, 60.0] {
            let lists = build(&[lamp], [0.0, he - 0.55, 0.0], -0.55, None);
            let held: Vec<usize> = (0..WEDGES).filter(|&w| lists.records[w].pos[1] > 0.0).collect();
            let angle = lists.records[WEDGES + home * SLOTS].pad;
            assert!(angle > 0.0 && angle <= WIDEST, "{angle}");
            let reach = (angle / step) as usize;
            assert!(held.contains(&(home - reach)) && held.contains(&(home + reach)) && held.len() <= 2 * reach + 3, "{he}: {angle} {held:?}");
        }
    }

    /// A column keeps one angular width down its length (no point at its
    /// start), and the lists hold the lamps' light whole: what is kept and
    /// what is summed add to what the lamps give.
    #[test]
    fn a_column_is_listed_wide_enough_and_no_light_is_made_or_lost() {
        let lamps: Vec<FarLamp> = (-8..=8).map(|i| FarLamp { pos: [800.0, 70.0, 20.0 * i as f32], candela: 600.0, color: [1.0; 3], pad: ALL_ROUND }).collect();
        let lists = build(&lamps, [0.0, 9.0, 0.0], -0.55, None);
        let mut kept: Vec<FarLamp> = Vec::new();
        let mut summed = 0.0;
        for w in 0..WEDGES {
            let (n, rests) = (lists.records[w].pos[1] as usize, lists.records[w].pos[2] as usize);
            for k in 0..n {
                let r = lists.records[WEDGES + w * SLOTS + k];
                if k >= n - rests {
                    summed += r.color[0] * r.candela;
                } else if !kept.iter().any(|o| o.pos == r.pos) {
                    assert!(r.pad >= 4.5 * column_width(0.05, 70.55, 800.0) - 1e-3, "{}", r.pad);
                    kept.push(r);
                }
            }
        }
        let total = kept.iter().map(|r| r.candela).sum::<f32>() + summed;
        let want = 600.0 * lamps.len() as f32;
        assert!((total / want - 1.0).abs() < 0.02, "{total} of {want}");
    }

    /// A crowded far shore: the brightest lamps of each cell stand as their own
    /// columns, each whole over its width, over one shimmer of all the rest.
    #[test]
    fn a_crowded_shore_has_whole_columns_over_its_shimmer() {
        let step = std::f32::consts::TAU / WEDGES as f32;
        for eye in [[0.0f32, 9.0, 0.0], [0.0, 280.0, 0.0]] {
            let lists = build(&shore(20_000), eye, -0.55, None);
            let records = &lists.records;
            let kept = move |w: usize| (0..records[w].pos[1] as usize - records[w].pos[2] as usize).map(move |k| records[WEDGES + w * SLOTS + k]);
            // away from the shore's ends: columns there, never cut by the cap
            for w in (20..60).chain(WEDGES - 60..WEDGES - 20) {
                assert!(kept(w).count() >= 2 && lists.records[w].pos[2] > 0.0, "{w}");
                for r in kept(w) {
                    let az = (r.pos[2] - eye[2]).atan2(r.pos[0] - eye[0]).rem_euclid(std::f32::consts::TAU);
                    let (first, last) = (((az - r.pad) / step).floor() as i64, ((az + r.pad) / step).floor() as i64);
                    for n in first..=last {
                        let v = n.rem_euclid(WEDGES as i64) as usize;
                        assert!(kept(v).any(|o| o.pos == r.pos), "column cut at wedge {v} (from {w})");
                    }
                }
            }
        }
    }

    #[test]
    fn a_row_of_bridge_lamps_has_a_column_each() {
        // lamps 50 m apart, 800 m off, 70 m up: the deck of a lit bridge
        let lamps: Vec<FarLamp> = (-8..=8).map(|i| FarLamp { pos: [800.0, 70.0, 50.0 * i as f32], candela: 600.0, color: [1.0; 3], pad: 0.0 }).collect();
        let lists = build(&lamps, [0.0, 9.0, 0.0], -0.55, None);
        for l in &lamps {
            let w = ((l.pos[2].atan2(l.pos[0]).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU) * WEDGES as f32) as usize % WEDGES;
            assert!((0..lists.records[w].pos[1] as usize).any(|k| lists.records[WEDGES + w * SLOTS + k].pos == l.pos), "{:?}", l.pos);
        }
    }

    #[test]
    fn an_eye_under_the_sea_reads_nothing() {
        let lists = build(&shore(100), [0.0, -3.0, 0.0], -0.55, None);
        assert!((0..WEDGES).all(|w| lists.records[w].pos[1] == 0.0));
    }

    /// The reads over the far shore as generated, from the Embarcadero
    /// (needs the far terrain: its cooked file or the DEM).
    #[test]
    #[ignore = "reads the far terrain from disk"]
    fn reads_over_the_real_far_shore() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let t = eo_farshore::load_or_bake(&root, Some(&root.join("native/cache"))).unwrap().expect("no far terrain");
        let mut lamps = crate::far_shore_lights::generate(&t, eo_data::groundscale::scale(), eo_data::groundscale::height_scale());
        // the lamps' candela are in city lamps; only their ranking matters here
        for l in &mut lamps {
            l.candela *= 1000.0;
        }
        let (x, z) = eo_data::Frame::sf().to_plan(-122.3905, 37.7935);
        let s = eo_data::groundscale::scale();
        let t0 = std::time::Instant::now();
        let lists = build(&lamps, [(x * s) as f32, 4.45, (z * s) as f32], -0.55, None);
        let [b, bm, a, am] = lists.reads();
        eprintln!("columns: {} far-shore lamps, reads uncapped {b}/{bm}, by wedge {a}/{am}, built in {:.1} ms", lamps.len(), t0.elapsed().as_secs_f64() * 1e3);
    }

    /// (`--true-sources`, NOGLOW.md) no lamp alight, no column: not a record.
    #[test]
    fn with_every_lamp_at_zero_the_columns_are_exactly_nothing() {
        let mut lamps = shore(5_000);
        for l in &mut lamps {
            l.candela = 0.0;
        }
        for eye in [[0.0, 5.0, 0.0], [0.0, 280.0, 0.0]] {
            let lists = build(&lamps, eye, -0.55, None);
            assert!(lists.records.iter().all(|r| bytemuck::bytes_of(r).iter().all(|&b| b == 0)));
        }
    }

    /// The terms of the water's shaders that added light of their own, each
    /// behind `TRUE_SOURCES`, and the columns out with `lights_out`.
    #[test]
    fn the_waters_fixed_terms_are_behind_true_sources() {
        for (text, gated) in [
            (crate::wgsl!("sky_fx.wgsl"), "skyu.more.y * (1.0 - look.sources.x)"),
            (crate::wgsl!("water.wgsl"), "skyu.night.x * select(0.32, 0.0, TRUE_SOURCES)"),
            (crate::wgsl!("water.wgsl"), "let night_floor_on = !TRUE_SOURCES &&"),
            (crate::wgsl!("water.wgsl"), "exp(-d * 0.1) * select(1.0, 0.0, TRUE_SOURCES)"),
            (crate::wgsl!("underwater.wgsl"), "vec3<f32>(select(1e-4, 0.0, TRUE_SOURCES))"),
            (crate::wgsl!("sky_light.wgsl"), "!true_streaks && !TRUE_SOURCES"),
            (crate::wgsl!("sky_light.wgsl"), "skyu.more2.x > 0.0 && !TRUE_SOURCES"),
        ] {
            assert!(text.contains(gated), "{gated}");
        }
    }

    #[test]
    fn the_columns_and_the_wet_road_validate_with_true_sources_on() {
        let on = |src: String| {
            assert!(src.contains("const TRUE_SOURCES: bool = false;"));
            src.replace("const TRUE_SOURCES: bool = false;", "const TRUE_SOURCES: bool = true;")
        };
        for src in [crate::sky::fx_source(&crate::look::look_common_source()), crate::look::city_shader_source()] {
            let m = wgpu::naga::front::wgsl::parse_str(&on(src)).unwrap();
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap();
        }
    }

    /// sky_fx.wgsl `fx_column_light`, down a bearing: the light a record lays
    /// at the depression `a` (rad) below the horizon.
    fn glow(r: &FarLamp, he: f32, sea_y: f32, a: f32) -> f32 {
        let (d, h) = (r.pos[0].hypot(r.pos[2]), r.pos[1] - sea_y);
        let a0 = (he + h).atan2(d);
        let extra = if r.pad < 0.0 { -r.pad - 1.0 } else { 0.0 };
        let mut sig = (2.0 * crate::long_reflections::SET_SLOPE[0] * h / (he + h)).hypot(extra).max(0.0015);
        if a < a0 {
            sig *= 0.5;
        }
        let x0 = d * he / (he + h);
        let near = (d - x0).powi(2) + h * h;
        // (sky_fx.wgsl `fx_smith_beckmann`, of the view and of the lamp: most of
        // a grazing sea is hidden behind its own waves)
        let smith = |c: f32| {
            let m = crate::long_reflections::SET_SLOPE[0].hypot(crate::long_reflections::SET_SLOPE[1]);
            let k = c / (m * (1.0 - c * c).max(1e-8).sqrt());
            if k >= 1.6 { 1.0 } else { (3.535 * k + 2.181 * k * k) / (1.0 + 2.276 * k + 2.577 * k * k) }
        };
        let (nv, nl) = (a0.sin().max(1e-3), a0.sin().max(1e-3));
        let peak = r.candela * r.color[0] * (0.02 + 0.98 * (1.0 - a0.sin()).powi(5)) * smith(nv) * smith(nl) / (near * nv);
        peak * (-0.5 * ((a - a0) / sig).powi(2)).exp()
    }

    #[test]
    fn the_summed_glow_is_brightest_at_the_mirror_point_from_every_height() {
        let sea = -0.55f32;
        // a far shore 6 km off and our own waterfront 900 m off, on one bearing
        let group = |d: f32, n: u64| {
            (0..n).map(move |i| {
                let u = |k: u32| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(k * 17) >> 40) as f32 / (1 << 24) as f32;
                let (az, d) = ((u(1) - 0.5) * 0.3, d + 60.0 * (u(2) - 0.5));
                FarLamp { pos: [d * az.cos(), sea + 9.0, d * az.sin()], candela: 1000.0, color: [1.0; 3], pad: crate::far_shore_lights::MARK }
            })
        };
        for he in [2.0f32, 30.0, 120.0, 270.0] {
            for shores in [&[6000.0f32][..], &[900.0, 6000.0]] {
                let lamps: Vec<FarLamp> = shores.iter().flat_map(|&d| group(d, 4000)).collect();
                let lists = build(&lamps, [0.0, he + sea, 0.0], sea, None);
                let records: Vec<FarLamp> = (0..lists.records[0].pos[1] as usize).map(|k| lists.records[WEDGES + k]).collect();
                let step = 2e-5f32;
                let top = (he + 9.0).atan2(shores[0]) * 1.6;
                let profile: Vec<f32> = (1..(top / step) as usize).map(|i| records.iter().map(|r| glow(r, he, sea, i as f32 * step)).sum()).collect();
                let best = profile.iter().cloned().fold(0.0, f32::max);
                let peaks: Vec<f32> = (1..profile.len() - 1).filter(|&i| profile[i] > profile[i - 1] && profile[i] >= profile[i + 1] && profile[i] > 0.01 * best).map(|i| (i + 1) as f32 * step).collect();
                assert!(best > 0.0 && !peaks.is_empty(), "{he}: {peaks:?}");
                for a in &peaks {
                    // within 30 m of a shore's mirror point, as an angle there,
                    // or no brighter than at that point (from a low eye the
                    // spread is so wide the top is flat to the last bit)
                    let near = shores.iter().any(|&d| {
                        let mirror = (he + 9.0).atan2(d);
                        let at = ((mirror / step) as usize).saturating_sub(1).min(profile.len() - 1);
                        (a - mirror).abs() <= 30.0 / d * mirror + 2.0 * step || profile[(a / step) as usize - 1] <= 1.001 * profile[at]
                    });
                    assert!(near, "eye {he}: a peak at {a} rad, shores {shores:?}");
                }
                // and the top is at a mirror point: nothing anywhere is brighter
                let at_mirrors = shores.iter().map(|&d| profile[(((he + 9.0).atan2(d) / step) as usize).saturating_sub(1)]).fold(0.0, f32::max);
                assert!(best <= 1.03 * at_mirrors, "eye {he}: {best} against {at_mirrors} at the mirror points");
            }
        }
    }

    /// The columns drawn on the CPU (sky_fx.wgsl `far_column_fs` without its
    /// glints) to `$WATER_DRAW/columns-<eye>.pgm`: a row of bridge lamps and a
    /// far shore.
    #[test]
    #[ignore = "writes pictures"]
    fn draw_the_columns_from_two_heights() {
        let sea = -0.55f32;
        let mut lamps: Vec<FarLamp> = (0..24).map(|i| FarLamp { pos: [500.0 + 60.0 * i as f32, sea + 70.0, -330.0 + 28.0 * i as f32], candela: 600.0, color: [1.0; 3], pad: ALL_ROUND }).collect();
        for i in 0..6000u64 {
            let u = |k: u32| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(k * 17) >> 40) as f32 / (1 << 24) as f32;
            let (az, d) = (0.05 + 0.6 * u(1), 7000.0 + 2000.0 * u(2));
            lamps.push(FarLamp { pos: [d * az.cos(), sea + 9.0, d * az.sin()], candela: 2000.0 * u(3), color: [1.0; 3], pad: crate::far_shore_lights::MARK });
        }
        let dir = std::env::var("WATER_DRAW").expect("WATER_DRAW: the folder to write to");
        let step = std::f32::consts::TAU / WEDGES as f32;
        for (he, top, low) in [(2.0f32, 0.0002f32, 0.16f32), (270.0, 0.02, 0.13)] {
            let lists = build(&lamps, [0.0, he + sea, 0.0], sea, None);
            let (wide, tall) = (960usize, 400usize);
            let mut img = vec![0f32; wide * tall];
            for py in 0..tall {
                let a = top + (low - top) * py as f32 / tall as f32;
                let x = he / a.tan();
                for px in 0..wide {
                    let az = -0.5 + 1.1 * px as f32 / wide as f32;
                    let rel = [x * az.cos(), x * az.sin()];
                    let turns = az.rem_euclid(std::f32::consts::TAU) / step;
                    let w = turns as usize % WEDGES;
                    let f = (turns - w as f32 - 0.5).clamp(-0.5, 0.5);
                    let next = (w + if f > 0.0 { 1 } else { WEDGES - 1 }) % WEDGES;
                    let mut sum = 0.0;
                    for (j, share) in [(w, 1.0 - f.abs()), (next, f.abs())] {
                        let (n, rests) = (lists.records[j].pos[1] as usize, lists.records[j].pos[2] as usize);
                        for r in (n - rests..n).map(|k| lists.records[WEDGES + j * SLOTS + k]) {
                            let d = r.pos[0].hypot(r.pos[2]);
                            if x < d - 1.0 {
                                sum += share * glow(&r, he, sea, a) * 2.5066 * column_width(0.05, r.pos[1] - sea, d) / step;
                            }
                        }
                    }
                    let (n, rests) = (lists.records[w].pos[1] as usize, lists.records[w].pos[2] as usize);
                    for r in (0..n - rests).map(|k| lists.records[WEDGES + w * SLOTS + k]) {
                        let d = r.pos[0].hypot(r.pos[2]);
                        let line = [r.pos[0] / d, r.pos[2] / d];
                        let along = rel[0] * line[0] + rel[1] * line[1];
                        if along < 1.0 || along > d - 1.0 {
                            continue;
                        }
                        let base = column_width(0.05, r.pos[1] - sea, d) * along;
                        let wide_m = base.min(r.pad * along / 3.0);
                        let off = -rel[0] * line[1] + rel[1] * line[0];
                        sum += glow(&r, he, sea, (he / along).atan()) * (-0.5 * (off / wide_m).powi(2)).exp();
                    }
                    img[py * wide + px] = sum;
                }
            }
            let mut sorted = img.clone();
            sorted.sort_by(f32::total_cmp);
            let white = sorted[(sorted.len() - 1) * 997 / 1000].max(1e-20);
            let mut out = format!("P5\n{wide} {tall}\n255\n").into_bytes();
            out.extend(img.iter().map(|v| ((v / white).min(1.0).powf(0.45) * 255.0) as u8));
            std::fs::write(format!("{dir}/columns-{he:.0}.pgm"), out).unwrap();
        }
    }
}
