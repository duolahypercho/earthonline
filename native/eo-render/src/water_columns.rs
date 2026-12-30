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
const BANDS: usize = 5;
const BAND_M: [f32; BANDS - 1] = [800.0, 2000.0, 4500.0, 9000.0];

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
const WIDEST: f32 = 0.06;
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
        // a street lantern throws little level with itself, on a hill or a
        // bridge deck as on the shore; a landmark's lamp shines all ways and
        // says so (`ALL_ROUND`); a red beacon flashes
        let up = he + hl;
        let cos_nadir = up / dist.hypot(up);
        let lantern = smooth(0.03, 0.34, cos_nadir).max(0.1);
        // (the far shore's records are drawn at their whole candela: their
        // columns take the same)
        let mut toward = if l.pad == ALL_ROUND || l.pad == crate::far_shore_lights::MARK { 1.0 } else { lantern };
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
        let angle = (6.0 * column_width(slope[1].max(0.08), hl, dist)).clamp(step, WIDEST);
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
    // per wedge and range, the rest: summed colour x candela, weight, distance
    // and its square, height
    let mut rest = vec![[0f32; 7]; WEDGES * BANDS];
    for (c, &own) in columns.iter().zip(&owns) {
        let l = &lamps[c.lamp as usize];
        for n in c.first..=c.last {
            let w = wrap(n);
            crossing[w] += 1;
            let share = tent(c, n);
            let mut add_rest = |part: f32, cd: f32, lamp: &FarLamp, strength: f32, dist: f32, hl: f32| {
                let r = &mut rest[w * BANDS + band(dist)];
                for k in 0..3 {
                    r[k] += lamp.color[k] * cd * part;
                }
                // (by its light: where the sum's light stands, and how deep)
                let weight = cd * part * (lamp.color[0] + lamp.color[1] + lamp.color[2]);
                r[3] += weight;
                r[4] += weight * dist;
                r[5] += weight * dist * dist;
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
            // one record a sum: the middle of its lamps' distances and half the
            // range an even spread of the same variance would cover
            let (mean, h) = (r[4] / r[3], r[6] / r[3]);
            let half = (3.0 * (r[5] / r[3] - mean * mean)).max(0.0).sqrt();
            let az = (w as f32 + 0.5) * step;
            records[base + n] = FarLamp { pos: [eye[0] + mean * az.cos(), sea_y + h, eye[2] + mean * az.sin()], candela: 1.0, color: [r[0], r[1], r[2]], pad: -(1.0 + half) };
            reach = reach.max(mean + half);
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

/// The lists' buffer (bytes).
pub const BYTES: u64 = (WEDGES * (1 + SLOTS) * 32) as u64;

/// water.wgsl `w_lamp_lambda`: Smith's Lambda for a ray `c` (the cosine from
/// the vertical) over a sea of whole mean square slope `mss` (drawn waves and
/// not), by Walter et al. 2007's fit to the Gaussian slopes.
pub fn smith_lambda(c: f32, mss: f32) -> f32 {
    let c = c.clamp(1e-4, 1.0);
    let a = c / (mss * (1.0 - c * c)).max(1e-12).sqrt();
    if a >= 1.6 {
        0.0
    } else {
        (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a)
    }
}

/// water.wgsl `w_erf`.
fn erf(x: f32) -> f32 {
    let y = x * x;
    x.signum() * (1.0 - (-y * (1.273_239_5 + 0.147 * y) / (1.0 + 0.147 * y)).exp()).max(0.0).sqrt()
}

/// water.wgsl `w_lamp_sums`, one record, one channel: a point `x` m from under
/// the eye (depression `th_v` to it), `v` toward the eye, `s_a` the drawn slope
/// along the sight line; the record's lamps `up_h` over the point, spread
/// evenly from `mid - half` to `mid + half` m and over `step` of bearing.
#[allow(clippy::too_many_arguments)]
pub fn sum_light(x: f32, th_v: f32, v: [f32; 3], nv: f32, s_a: f32, var_u: f32, mss: f32, up_h: f32, mid: f32, half: f32, candela: f32, step: f32) -> f32 {
    let half = half.max(0.01 * mid);
    let (lo, hi) = ((mid - half).max(x + 1.0), mid + half);
    if hi <= lo {
        return 0.0;
    }
    let e_at = |d: f32| (0.5 * (up_h.atan2(d - x) - th_v)).tan();
    let z = 1.0 / (2.0 * var_u).sqrt();
    let (near, far) = (lo, hi);
    let share = 0.5 * (erf((e_at(near) - s_a) * z) - erf((e_at(far) - s_a) * z));
    if share <= 1e-6 {
        return 0.0;
    }
    // the rest of the rule at the range's own mean slope under that Gaussian
    let (za, zb) = ((e_at(near) - s_a) * z, (e_at(far) - s_a) * z);
    let mean = s_a + ((-zb * zb).exp() - (-za * za).exp()) * var_u.sqrt() / (std::f32::consts::TAU.sqrt() * share);
    let th = th_v + 2.0 * mean.atan();
    let d = if th > 0.0 { (x + up_h / th.tan()).clamp(near, far) } else { far };
    let len = (d - x).hypot(up_h);
    let ly = up_h / len;
    // toward the lamp lies away from the eye
    let vh = v[0].hypot(v[2]);
    let l = [(d - x) / len, ly];
    let h = [l[0] - vh, v[1] + l[1]];
    let hl = h[0].hypot(h[1]).max(1e-9);
    let hy = (h[1] / hl).max(0.05);
    let cos = ((-vh * h[0] + v[1] * h[1]) / hl).clamp(0.0, 1.0);
    let f = 0.02 + 0.98 * (1.0 - cos).powi(5);
    let g2 = 1.0 / (1.0 + smith_lambda(v[1], mss) + smith_lambda(ly, mss));
    let e = e_at(d);
    let dist = 2.0 * share / (up_h * (1.0 + e * e));
    let across = (v[1] + ly) * (d - x).max(0.0) / d;
    candela * f * g2 * dist * across / (4.0 * hy.powi(4) * nv * (2.0 * half) * step)
}

/// water.wgsl `w_lamp_var`: the slope variance along and across the sight line
/// for a lamp: the unresolved waves', and across as much more as three pixels
/// (`pix` rad each) span there. `up` is `v.y + l.y`, `short` the share of the
/// way from the eye to the lamp still to go.
pub fn lamp_var(var_u: f32, up: f32, short: f32, pix: f32) -> [f32; 2] {
    let least = 3.0 * pix / (up * short).max(1e-6);
    [var_u, var_u + (least * least).min(0.25)]
}

/// water.wgsl `w_lamp_glint`, one channel: toward the eye `v` (unit) from a
/// point with drawn slope `s_d` and unresolved variance `var_u` an axis; `to_l`
/// to the lamp of `candela`.
pub fn glint(v: [f32; 3], nv: f32, s_d: [f32; 2], var: [f32; 2], axis: [f32; 2], mss: f32, to_l: [f32; 3], candela: f32) -> f32 {
    let d2 = (to_l[0] * to_l[0] + to_l[1] * to_l[1] + to_l[2] * to_l[2]).max(1.0);
    let mut h = [v[0] + to_l[0] / d2.sqrt(), v[1] + to_l[1] / d2.sqrt(), v[2] + to_l[2] / d2.sqrt()];
    let len = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1e-9);
    h = h.map(|c| c / len);
    let hy = h[1].max(0.05);
    let e = [-h[0] / hy - s_d[0], -h[2] / hy - s_d[1]];
    // (along the sight line and across it)
    let (ea, ec) = (e[0] * axis[0] + e[1] * axis[1], e[1] * axis[0] - e[0] * axis[1]);
    let prob = (-0.5 * (ea * ea / var[0] + ec * ec / var[1])).exp() / (std::f32::consts::TAU * (var[0] * var[1]).sqrt());
    let vh = (v[0] * h[0] + v[1] * h[1] + v[2] * h[2]).clamp(0.0, 1.0);
    let f = 0.02 + 0.98 * (1.0 - vh).powi(5);
    // Smith's masking and shadowing, G2 = 1 / (1 + L(v) + L(l))
    let g2 = 1.0 / (1.0 + smith_lambda(v[1], mss) + smith_lambda(to_l[1] / d2.sqrt(), mss));
    candela * f * prob * g2 / (4.0 * hy.powi(4) * nv * d2)
}

pub struct Columns {
    lamps: Arc<Vec<FarLamp>>,
    pub buffer: wgpu::Buffer,
    state: Mutex<State>,
}

impl Columns {
    pub fn new(buffer: wgpu::Buffer, lamps: Vec<FarLamp>) -> Self {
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
        // (lamps that shine all ways, so the lists hold their whole light)
        let mut lamps = shore(20_000);
        lamps.iter_mut().for_each(|l| l.pad = ALL_ROUND);
        let lists = build(&lamps, [0.0, 5.0, 0.0], -0.55, None);
        let [b, bm, a, am] = lists.reads();
        eprintln!("columns: reads uncapped {b}/{bm}, capped {a}/{am}");
        assert!(bm > 100 && am <= SLOTS as u32 && a > 0);
        // the summed records carry the colour x candela of what they stand for
        let rest: f32 = (0..WEDGES).flat_map(|w| (0..SLOTS).map(move |k| WEDGES + w * SLOTS + k)).map(|i| lists.records[i]).filter(|r| r.pad < 0.0).map(|r| r.color[0] * r.candela).sum();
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

    /// A lamp's strength toward the sea goes by what it is, not by how high it
    /// stands: a street lantern on a bridge deck or a hill keeps its cutoff.
    #[test]
    fn a_high_street_lantern_throws_no_more_to_the_sea_than_a_low_one() {
        let kept = |h: f32, pad: f32| {
            let lists = build(&[FarLamp { pos: [1500.0, h, 0.0], candela: 1000.0, color: [1.0; 3], pad }], [0.0, 9.0, 0.0], 0.0, None);
            (0..WEDGES).filter(|&w| lists.records[w].pos[1] > 0.0).map(|w| lists.records[WEDGES + w * SLOTS].candela).fold(0.0, f32::max)
        };
        for h in [9.0, 25.0, 70.0] {
            assert!((kept(h, 0.0) - 100.0).abs() < 25.0, "{h} m: {}", kept(h, 0.0));
        }
        assert_eq!(kept(70.0, ALL_ROUND), 1000.0);
        let lamp = |kind| eo_sky::lights::LampLight { pos: [0.0; 3], candela: 1.0, color: [1.0; 3], range: 1.0, dir: [0.0, -1.0, 0.0], cos_outer: 0.0, cos_inner: 0.0, kind };
        let lamps = [lamp(eo_sky::lights::LampKind::Street), lamp(eo_sky::lights::LampKind::Point)];
        let mut list = crate::hlod_lights::far_lamps(&lamps);
        crate::hlod_lights::mark_all_round(&mut list, &lamps);
        assert_eq!([list[0].pad, list[1].pad], [0.0, ALL_ROUND]);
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
            (crate::wgsl!("water.wgsl"), "skyu.more.y * (1.0 - look.sources.x)"),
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

    /// The tests' sea: its whole mean square slope.
    const MSS: f32 = 0.02;

    /// The shader reads the records where the lists put them: a wedge of
    /// another size read other wedges' records (six bars over the bridge view).
    #[test]
    fn the_shader_reads_the_lists_as_they_are_laid_out() {
        let w = crate::wgsl!("water.wgsl");
        for line in [format!("const W_WEDGES: u32 = {WEDGES}u;"), format!("const W_SLOTS: u32 = {SLOTS}u;")] {
            assert!(w.contains(&line), "{line}");
        }
        let m = wgpu::naga::front::wgsl::parse_str("struct WLampRec { pos: vec3<f32>, candela: f32, color: vec3<f32>, pad: f32 }; @group(0) @binding(0) var<storage, read> a: array<WLampRec>;").unwrap();
        let stride = m.types.iter().find_map(|(_, t)| match t.inner {
            wgpu::naga::TypeInner::Array { stride, .. } => Some(stride),
            _ => None,
        });
        assert_eq!(stride, Some(std::mem::size_of::<FarLamp>() as u32));
        assert_eq!(BYTES, (WEDGES * (1 + SLOTS) * std::mem::size_of::<FarLamp>()) as u64);
    }

    #[test]
    fn the_shaders_masking_is_the_cpus() {
        let w = crate::wgsl!("water.wgsl");
        for line in [
            "let a = x / sqrt(max(mss * (1.0 - x * x), 1e-12));",
            "return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);",
            "let g2 = 1.0 / (1.0 + w_lamp_lambda(v.y, mss) + w_lamp_lambda(to_l.y * inverseSqrt(d2), mss));",
            "return vec2<f32>(var_u, var_u + min(least * least, 0.25));",
        ] {
            assert!(w.contains(line), "{line}");
        }
        // none looking down, much at a grazing ray, and never a gain
        assert_eq!(smith_lambda(1.0, MSS), 0.0);
        assert!((smith_lambda(0.001, MSS) - 39.0).abs() < 2.0, "{}", smith_lambda(0.001, MSS));
    }

    /// water.wgsl `w_lamp_light` at `p` (flat water at y 0 but for the slope
    /// `s_d`), the eye `he` over it, from the lists.
    fn water(lists: &Lists, he: f32, p: [f32; 2], s_d: [f32; 2], var_u: f32, pix: f32) -> f32 {
        let dist = p[0].hypot(p[1]);
        let v = {
            let l = (dist * dist + he * he).sqrt();
            [-p[0] / l, he / l, -p[1] / l]
        };
        let nv = v[1].max(1e-4);
        let step = std::f32::consts::TAU / WEDGES as f32;
        let turns = p[1].atan2(p[0]).rem_euclid(std::f32::consts::TAU) / step;
        let w = turns as usize % WEDGES;
        let f = (turns - w as f32 - 0.5).clamp(-0.5, 0.5);
        let next = (w + if f > 0.0 { 1 } else { WEDGES - 1 }) % WEDGES;
        let mut sum = 0.0;
        for k in 0..lists.records[w].pos[1] as usize {
            let l = lists.records[WEDGES + w * SLOTS + k];
            if l.pad < 0.0 {
                continue;
            }
            let off = (p[0] * l.pos[2] - p[1] * l.pos[0]).atan2(p[0] * l.pos[0] + p[1] * l.pos[2]).abs();
            if off < l.pad {
                let to_l = [l.pos[0] - p[0], l.pos[1], l.pos[2] - p[1]];
                let ly = to_l[1] / (to_l[0] * to_l[0] + to_l[1] * to_l[1] + to_l[2] * to_l[2]).sqrt();
                let var = lamp_var(var_u, v[1] + ly, to_l[0].hypot(to_l[2]) / l.pos[0].hypot(l.pos[2]), pix);
                sum += glint(v, nv, s_d, var, [p[0] / dist, p[1] / dist], MSS, to_l, l.candela * l.color[0]) * (1.0 - smooth(0.7 * l.pad, l.pad, off));
            }
        }
        for (j, share) in [(w, 1.0 - f.abs()), (next, f.abs())] {
            let (count, rests) = (lists.records[j].pos[1] as usize, lists.records[j].pos[2] as usize);
            for k in count - rests..count {
                let l = lists.records[WEDGES + j * SLOTS + k];
                let mid = l.pos[0].hypot(l.pos[2]);
                sum += share * sum_light(dist, he.atan2(dist), v, nv, s_d[0] * p[0] / dist + s_d[1] * p[1] / dist, var_u, MSS, l.pos[1].max(0.5), mid, -l.pad - 1.0, l.candela * l.color[0], step);
            }
        }
        sum
    }

    /// Every lamp by itself, with no lists.
    fn direct(lamps: &[FarLamp], he: f32, p: [f32; 2], var_u: f32) -> f32 {
        let dist = p[0].hypot(p[1]);
        let l = (dist * dist + he * he).sqrt();
        let v = [-p[0] / l, he / l, -p[1] / l];
        let nv = v[1].max(1e-4);
        lamps.iter().filter(|o| o.pos[0].hypot(o.pos[2]) > dist + 1.0).map(|o| glint(v, nv, [0.0; 2], [var_u; 2], [p[0] / dist, p[1] / dist], MSS, [o.pos[0] - p[0], o.pos[1], o.pos[2] - p[1]], o.candela)).sum()
    }

    /// A row of bridge lamps 500 to 1900 m off and a shore 3 to 4 km off
    /// (heights over a sea at 0).
    fn scene() -> Vec<FarLamp> {
        let mut lamps: Vec<FarLamp> = (0..24).map(|i| FarLamp { pos: [500.0 + 60.0 * i as f32, 70.0, -330.0 + 28.0 * i as f32], candela: 600.0, color: [1.0; 3], pad: ALL_ROUND }).collect();
        for i in 0..600u64 {
            let u = |k: u32| (i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(k * 17) >> 40) as f32 / (1 << 24) as f32;
            let (az, d) = (0.05 + 0.5 * u(1), 3000.0 + 1000.0 * u(2));
            lamps.push(FarLamp { pos: [d * az.cos(), 9.0, d * az.sin()], candela: 500.0 + 1500.0 * u(3), color: [1.0; 3], pad: ALL_ROUND });
        }
        lamps
    }

    /// The light over the whole sea (W/sr-like: radiance times ground area),
    /// by the lists against every lamp on its own.
    #[test]
    fn the_lists_reflect_within_15_per_cent_of_every_lamp_on_its_own() {
        let lamps = scene();
        let var_u = 0.006;
        for he in [2.0f32, 30.0, 120.0, 270.0] {
            let lists = build(&lamps, [0.0, he, 0.0], 0.0, None);
            let (mut a, mut b) = (0.0f64, 0.0f64);
            for i in 0..500 {
                // bearings across the field and past it; depressions from near the horizon down, even in their log
                let az = -0.8 + 1.6 * (i as f32 + 0.37) / 500.0;
                for j in 0..700 {
                    let dep = 0.0008 * (600.0f32).powf((j as f32 + 0.5) / 700.0);
                    let x = he / dep.tan();
                    // ground area of the cell: x dx daz, dx = he / sin^2(dep) * ddep, ddep = dep dln
                    let area = f64::from(x * he / dep.sin().powi(2) * dep);
                    let p = [x * az.cos(), x * az.sin()];
                    a += f64::from(water(&lists, he, p, [0.0; 2], var_u, 0.0)) * area;
                    b += f64::from(direct(&lamps, he, p, var_u)) * area;
                }
            }
            eprintln!("eye {he}: lists / direct = {:.3}", a / b);
            assert!((a / b - 1.0).abs() < 0.15, "eye {he}: {}", a / b);
        }
    }

    /// On one row of the screen a lamp 300 m off and one 3 km off, as high in
    /// the view, are as wide as each other; the brightest row is the mirror's.
    #[test]
    fn width_is_the_waves_and_the_top_is_at_the_mirror_point() {
        let he = 9.0f32;
        let var_u = 0.002;
        let lamp = |d: f32| FarLamp { pos: [d, 9.0, 0.0], candela: 1000.0, color: [1.0; 3], pad: ALL_ROUND };
        let dep = 0.2f32;
        let x = he / dep.tan();
        let width = |d: f32| {
            let l = [lamp(d)];
            let at = |az: f32| direct(&l, he, [x * az.cos(), x * az.sin()], var_u);
            let top = at(0.0);
            (0..2000).find(|&i| at(i as f32 * 1e-4) < 0.5 * top).unwrap() as f32 * 1e-4
        };
        let (a, b) = (width(300.0), width(3000.0));
        assert!((a / b - 1.0).abs() < 0.2, "{a} {b}");
        for d in [300.0f32, 3000.0] {
            let l = [lamp(d)];
            let mirror = (he + 9.0).atan2(d);
            let sharp = 1e-5;
            let best = (1..2000).map(|i| i as f32 * 1e-4).max_by(|&p, &q| {
                let at = |a: f32| {
                    let x = he / a.tan();
                    direct(&l, he, [x, 0.0], sharp)
                };
                at(p).total_cmp(&at(q))
            }).unwrap();
            assert!((best - mirror).abs() < 0.003, "{d}: {best} against {mirror}");
        }
    }

    /// The water with drawn waves (a sum of sines, 0.3 to 12 m long) as the
    /// eye sees it, to `$WATER_DRAW/lamps-<eye>.pgm`.
    #[test]
    #[ignore = "writes pictures"]
    fn draw_the_lamps_on_wind_rippled_water() {
        let lamps = scene();
        let dir = std::env::var("WATER_DRAW").expect("WATER_DRAW: the folder to write to");
        for (he, low) in [(2.0f32, 0.12f32), (30.0, 0.14), (270.0, 0.14)] {
            let lists = build(&lamps, [0.0, he, 0.0], 0.0, None);
            let (wide, tall) = (640usize, 300usize);
            let pix = (low / tall as f32).max(0.8 / wide as f32);
            let mut img = vec![0f32; wide * tall];
            for py in 0..tall {
                let dep = 0.0008 + low * py as f32 / tall as f32;
                let x = he / dep.tan();
                // the pixel's ground length along the view
                let foot = x * pix / dep.max(1e-3);
                for px in 0..wide {
                    let az = -0.4 + 0.9 * px as f32 / wide as f32;
                    let p = [x * az.cos(), x * az.sin()];
                    let (mut s, mut lost) = ([0.0f32; 2], 0.0f32);
                    for k in 0..24u32 {
                        let len = 0.3 * 1.18f32.powi(k as i32);
                        let turn = 0.35 + 1.9 * ((k as f32 * 0.618_034).fract() - 0.5);
                        let q = std::f32::consts::TAU / len;
                        let amp = 0.022;
                        let keep = smooth(1.0, 3.0, len / foot);
                        let c = (q * (p[0] * turn.cos() + p[1] * turn.sin()) + k as f32 * 2.4).cos() * amp * keep;
                        s = [s[0] + c * turn.cos(), s[1] + c * turn.sin()];
                        lost += 0.5 * amp * amp * (1.0 - keep * keep);
                    }
                    img[py * wide + px] = water(&lists, he, p, s, (0.5 * (MSS - (24.0 * 0.5 * 0.022 * 0.022 - lost))).max(1e-4), 0.9 / wide as f32);
                }
            }
            let mut sorted = img.clone();
            sorted.sort_by(f32::total_cmp);
            let white = sorted[(sorted.len() - 1) * 995 / 1000].max(1e-20);
            let mut out = format!("P5\n{wide} {tall}\n255\n").into_bytes();
            out.extend(img.iter().map(|v| ((v / white).min(1.0).powf(0.45) * 255.0) as u8));
            std::fs::write(format!("{dir}/lamps-{he:.0}.pgm"), out).unwrap();
            // as shown (the picture's own tone): in the far third (top rows)
            // the mean step between neighbours along a row against the row's
            // mean; and every column against the 8 about it
            let shown: Vec<f32> = img.iter().map(|v| (v / white).min(1.0).powf(0.45)).collect();
            let (mut steps, mut all) = (0.0f32, 0.0f32);
            for row in shown.chunks(wide).take(tall / 3) {
                steps = steps.max({
                    let lit: Vec<(f32, f32)> = row.windows(2).filter(|p| p[0] + p[1] > 0.02).map(|p| (p[0], p[1])).collect();
                    let mean = lit.iter().map(|p| p.0).sum::<f32>() / lit.len().max(1) as f32;
                    if lit.len() < 40 { 0.0 } else { lit.iter().map(|p| (p.1 - p.0).abs()).sum::<f32>() / lit.len() as f32 / mean.max(1e-6) }
                });
                all += row.iter().sum::<f32>();
            }
            let columns: Vec<f32> = (0..wide).map(|x| (0..tall).map(|y| img[y * wide + x]).sum()).collect();
            let top = columns.iter().cloned().fold(0.0, f32::max);
            let spike = (4..wide - 4).filter(|&x| columns[x] > 0.05 * top).map(|x| columns[x] / (((x - 4..x).chain(x + 1..x + 5)).map(|i| columns[i]).sum::<f32>() / 8.0).max(1e-20)).fold(0.0, f32::max);
            eprintln!("eye {he}: far third's worst row step {steps:.3}, worst column against its neighbours {spike:.2}, lit {all:.0}");
        }
    }
}
