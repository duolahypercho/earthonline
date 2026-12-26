//! Tailored upper garments. Each row follows the torso from the waistband up.
//! Panels reuse the shell's section and spine weights at each seam.
use super::{Mesh, Paint, Shape, Weight};
use glam::Vec3;
use std::f32::consts::PI;

const SHOULDER_SPANS: [usize; 4] = [8, 4, 2, 2];
const LINEN: Paint = Paint::Solid(Vec3::new(0.93, 0.88, 0.75));
const INK: Paint = Paint::Solid(Vec3::new(0.12, 0.14, 0.17));
const BRASS: Paint = Paint::Solid(Vec3::new(0.88, 0.64, 0.33));

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

// A narrow valley and the rounded fold of cloth pushed up beside it.
fn fold(x: f32) -> f32 {
    0.72 * bell((x - 1.6) * 0.75) - bell(x)
}

// Diagonal tension from the armhole, and excess cloth gathered above
// the waistband. The front fastening and pocket welts stay relatively flat.
fn drape(h: f32, x: f32, z: f32, seed: usize) -> f32 {
    let side = x.abs();
    let phase = seed as f32 * 2.37;
    let pull = fold((h - 0.51 - 0.30 * side - 0.034 * x) / 0.035)
        + 0.57 * fold((h - 0.69 - 0.17 * side + 0.022 * x) / 0.022);
    let gathering = fold((h - 0.228 - 0.121 * side + 0.055 * x) / 0.029)
        + 0.65 * fold((h - 0.454 + 0.154 * side - 0.058 * x) / 0.046);
    let pleats = (x * 18.0 + h * 5.0 + phase).sin() * bell((h - 0.29) / 0.103);
    let welt = bell((side - (0.58 + (h - 0.259) * 1.52).sin()) / 0.18) * bell((h - 0.39) / 0.19);
    let free = if z > 0.0 {
        (1.0 - bell(x / 0.22)) * (1.0 - 0.90 * welt)
    } else {
        1.0
    };
    let slack = ((h - 0.196) * 25.0).clamp(0.0, 1.0);
    free * slack * (0.0043 * pull * side.powi(2) + 0.004 * gathering + 0.003 * pleats)
}

#[derive(Clone, Copy, PartialEq)]
enum Cut {
    Flight,
    Crew,
    Field,
    Polo,
    Track,
    Knit,
    Hood,
    Quilt,
}

impl Cut {
    fn short(self) -> bool {
        matches!(self, Self::Crew | Self::Polo)
    }

    fn zip(self) -> bool {
        matches!(self, Self::Flight | Self::Track | Self::Quilt)
    }

    fn ease(self) -> f32 {
        match self {
            Self::Crew | Self::Polo => 0.0,
            Self::Knit | Self::Track => 0.006,
            Self::Flight => 0.009,
            Self::Field | Self::Hood => 0.015,
            Self::Quilt => 0.025,
        }
    }
}

struct Bodice<'a> {
    s: &'a Shape,
    // Height above the hip in units of the spine length, x radius, z radius, z offset.
    sections: [[f32; 4]; 15],
    definition: f32,
}

impl<'a> Bodice<'a> {
    fn new(s: &'a Shape, cut: Cut) -> Self {
        let e = cut.ease();
        let definition = s.build.filter(|_| cut.short()).map_or(0., |build| {
            let lean = ((0.54 - build.fat) / 0.34).clamp(0., 1.);
            build.definition * lean * lean * (3. - 2. * lean)
        });
        let w = s.waist + e + 0.014;
        let c = s.chest + e;
        let depth = 0.116 + e + (s.waist - 0.155) * 0.22;
        let bust = if s.female { 0.009 } else { 0.0 };
        let hem = match cut {
            Cut::Field => -0.047,
            Cut::Flight => 0.127,
            Cut::Track | Cut::Polo => 0.112,
            _ => 0.055,
        };
        let seat = if hem < 0.1 { 0.021 } else { 0.0 };
        let tuck = if cut == Cut::Flight { 0.008 } else { 0.003 };
        if let Some(body) = s.body {
            let waist = s.waist + e + 0.006;
            let abdomen = if s.build.is_some() {
                s.waist_depth() + e
            } else {
                0.101 + e + 0.021 * body.mass - 0.005 * body.athletic
            };
            let ribs = 0.115
                + e
                + 0.009 * body.mass
                + 0.007 * body.athletic
                + s.build.map_or(0., |b| 0.009 * b.chest);
            // The long hem passes over the seat. A short top still needs
            // room for the trouser rise on a narrow waist with wider hips.
            let hip = s.hip_width();
            let rise = if hem < 0. {
                1.
            } else if hem < 0.1 {
                0.79
            } else {
                0.25
            };
            let clearance = s.waist + 0.012 + (hip - s.waist - 0.006).max(0.) * rise;
            let hem_width = (w + seat + body.hips * 0.009).max(clearance);
            let mut hem_depth = 0.119 + e + seat + 0.012 * body.mass;
            let mut hem_offset = 0.;
            if s.build.is_some() {
                // The long hem clears the seat at the back without
                // adding an equal bulge to the front of the garment.
                let back = 0.133 + 0.001 * body.seat + 0.009 * body.mass + 0.004 * body.athletic;
                let front = abdomen + 0.017;
                let rear = (abdomen + 0.011).max(back + e);
                hem_depth = (front + rear) * 0.5;
                hem_offset = (front - rear) * 0.5;
            }
            let shoulder = 0.185 + 0.014 * body.athletic + 0.005 * body.mass + e * 0.55
                - 0.006 * (1. + body.frame(s.female));
            if s.training {
                let hem = s.waist + 0.013 + (hip - s.waist - 0.043).max(0.) * 0.12;
                let width = s.waist - 0.003;
                let depth = abdomen - 0.005;
                let edge = if s.build.is_some() {
                    s.waist_depth() + 0.013
                } else {
                    (0.118 + 0.010 * body.mass).max(0.115)
                };
                let sections = [
                    [0.137, hem, edge, -0.002],
                    [0.163, hem, edge, -0.002],
                    [0.218, hem - 0.002, edge - 0.001, 0.002],
                    [0.265, hem - 0.005, edge - 0.004, 0.007],
                    [0.325, width + 0.009, depth + 0.013, 0.016],
                    [0.385, width + 0.003, depth + 0.008, 0.017],
                    [0.448, width, depth + 0.004, 0.013],
                    [0.510, width + 0.004, depth + 0.003, 0.008],
                    [
                        0.620,
                        width * 0.60 + c * 0.40,
                        (depth + ribs) * 0.5 - 0.006,
                        0.004,
                    ],
                    [0.725, c - 0.010, ribs - 0.014, 0.001],
                    [0.802, c - 0.007, ribs - 0.015, -0.002],
                    [0.908, shoulder - 0.006, ribs - 0.021, -0.004],
                    [0.986, shoulder - 0.015, ribs - 0.031, -0.007],
                    [1.059, 0.127, 0.079, -0.009],
                    [1.106, 0.066, 0.073, -0.007],
                ];
                return Self {
                    s,
                    sections,
                    definition,
                };
            }
            let sections = [
                [hem, hem_width, hem_depth, hem_offset - 0.004],
                [hem + 0.069, hem_width, hem_depth, hem_offset - 0.003],
                [0.213, w + tuck, abdomen + 0.017, 0.003],
                [0.245, w + tuck, abdomen + 0.016, 0.006],
                [0.280, w + tuck * 0.7, abdomen + 0.014, 0.007],
                [0.320, w, abdomen + 0.011, 0.009],
                [0.388, waist + 0.002, abdomen + 0.005, 0.010],
                [0.493, waist, abdomen + 0.002, 0.008],
                [
                    0.620,
                    waist * 0.51 + c * 0.49,
                    (abdomen + ribs) * 0.5,
                    0.001,
                ],
                [0.725, c - 0.003, ribs, -0.003],
                [0.802, c, ribs, -0.006],
                [0.908, shoulder, ribs - 0.012, -0.010],
                [0.986, shoulder - 0.004, ribs - 0.027, -0.009],
                [1.059, 0.141, 0.077, -0.004],
                [1.106, 0.060, 0.058, 0.003],
            ];
            return Self {
                s,
                sections,
                definition,
            };
        }
        let sections = [
            [hem, w + seat, 0.118 + seat, -0.004],
            [hem + 0.069, w + seat * 0.8, 0.119 + seat * 0.8, -0.003],
            [0.213, w + tuck, depth, 0.0],
            [0.245, w + tuck * 1.2, depth + 0.002, 0.002],
            [0.280, w + tuck, depth + 0.001, 0.001],
            [0.320, w + tuck * 0.56, depth - 0.001, 0.0],
            [0.388, w, depth - 0.005, 0.001],
            [0.493, w + 0.002, depth - 0.005, 0.002],
            [0.620, c - 0.008, depth + 0.001, 0.002],
            [0.725, c, depth + 0.006 + bust, 0.003 + bust],
            [0.802, c + 0.005, depth + 0.005 + bust, 0.001 + bust],
            [0.908, c + 0.015, depth - 0.009, -0.005],
            [0.986, c + 0.006, depth - 0.029, -0.007],
            [1.059, 0.144, 0.078, -0.004],
            [1.106, 0.060, 0.058, 0.003],
        ];
        Self {
            s,
            sections,
            definition,
        }
    }

    fn weight(&self, h: f32) -> Weight {
        let [hip, middle, chest] = self.s.spine;
        if h < 0.49 {
            (hip, middle, ((h - 0.17) / 0.32).clamp(0.0, 1.0))
        } else {
            (middle, chest, ((h - 0.49) / 0.28).min(1.0))
        }
    }

    fn at(&self, h: f32, angle: f32, lift: f32) -> Vec3 {
        let end = self
            .sections
            .partition_point(|row| row[0] < h)
            .clamp(1, self.sections.len() - 1);
        let a = self.sections[end - 1];
        let b = self.sections[end];
        let f = (h - a[0]) / (b[0] - a[0]);
        let mix = |i: usize| {
            if self.s.body.is_none() {
                return a[i] + (b[i] - a[i]) * f;
            }
            // Centred tangents keep the waist and rib cage continuous across rings.
            let before = self.sections[end.saturating_sub(2)];
            let after = self.sections[(end + 1).min(self.sections.len() - 1)];
            let m0 = (b[i] - before[i]) * (b[0] - a[0]) / (b[0] - before[0]);
            let m1 = (after[i] - a[i]) * (b[0] - a[0]) / (after[0] - a[0]);
            a[i] + f * (1. - f) * ((1. - f) * m0 - f * m1) + (b[i] - a[i]) * f * f * (3. - 2. * f)
        };
        let (sn, cs) = angle.sin_cos();
        let lift = if self.s.detail == 0 {
            lift + drape(h, sn, cs, self.s.outfit) * if self.s.training { 0.48 } else { 1.0 }
        } else {
            lift
        };
        // Roll the neck opening down around the throat. The liner, zip
        // tape, stitching and shell all use this same curved section.
        let scoop = if self.s.training { 0.037 } else { 0.022 };
        let drop = scoop * cs.max(0.).powi(2) * ((h - 0.94) / 0.166).clamp(0., 1.);
        let mut point = self.s.hip.lerp(self.s.shoulder, h)
            + Vec3::new(sn * (mix(1) + lift), -drop, mix(3) + cs * (mix(2) + lift));
        if let Some(body) = self.s.body {
            // The fabric bridges the sternum and follows paired masses over
            // the chest. On the back the shoulder blades flank a shallow valley.
            let side = sn.abs();
            let chest = if let Some(build) = self.s.build {
                let contour = h - 0.757 + 0.023 * build.frame;
                let volume =
                    0.021 + 0.011 * build.frame + 0.015 * build.chest + 0.005 * body.athletic;
                volume.max(0.003)
                    * bell(contour / 0.135)
                    * (0.49 + 0.51 * bell((side - 0.47) / 0.34))
            } else if self.s.female {
                0.032 * bell((h - 0.734) / 0.130) * (0.58 + 0.42 * bell((side - 0.46) / 0.34))
            } else {
                (0.010 + 0.008 * body.athletic)
                    * bell((h - 0.78) / 0.136)
                    * (0.45 + 0.55 * bell((side - 0.49) / 0.37))
            };
            // The inferior angle of the scapula sits closer to the spine
            // than its outer edge. Carry the upper back into the neck.
            let shoulder_line = h - 0.003 * sn;
            let blade = 0.014
                * bell((shoulder_line - 0.843) / 0.157)
                * bell((side - 0.54 - 0.58 * (h - 0.84)) / 0.31);
            let traps = 0.009
                * bell((shoulder_line - 1.037 + 0.33 * side) / 0.115)
                * bell((side - 0.22) / 0.42);
            let spine = 0.006 * bell(sn / 0.15) * bell((h - 0.74) / 0.36);
            point.z += chest * cs.max(0.) + (blade + traps - spine) * cs.min(0.);
            point.y -= (0.012 * sn * sn + 0.002 * sn) * bell((h - 1.02) / 0.086);
            // Tuck under the arm rather than carrying the full chest width
            // all the way to the inside face of the biceps.
            let tuck = if self.s.build.is_some() {
                (self.s.chest - 0.143 + 0.006 * body.athletic + 0.004 * body.mass).max(0.014)
            } else {
                0.032
            };
            point.x -= sn.signum() * sn.powi(10) * bell((h - 0.758) / 0.117) * tuck;
            if self.s.sculpt && h > 0.45 {
                // The clavicle rises from the sternum, turns backwards at
                // its outer third and ends just inside the shoulder cap.
                // Keep this field on the shared shell so trim follows it.
                let falloff =
                    ((h - 0.45) / 0.15).clamp(0., 1.) * ((1.084 - h) / 0.05).clamp(0., 1.);
                let fitted = falloff * if self.s.training { 1. } else { 0.46 };
                let load = (0.86 + body.athletic * 0.28 - body.mass * 0.25).clamp(0.35, 1.2);
                let line = shoulder_line - 0.946 - 0.089 * side + 0.024 * (side * PI).sin();
                let clavicle = (0.005 * bell(line / 0.036) - 0.004 * bell((line - 0.055) / 0.052))
                    * bell((side - 0.49) / 0.42);
                let sternum = 0.0045 * bell(side / 0.15) * bell((h - 0.88) / 0.126);
                let chest = 0.009
                    * bell((side - 0.58) / 0.40)
                    * bell((shoulder_line - 0.78 - 0.12 * side * side) / 0.135);
                let scapula =
                    0.006 * bell((side - 0.64) / 0.25) * bell((shoulder_line - 0.866) / 0.099);
                point.z += fitted
                    * load
                    * (cs.max(0.) * (clavicle + chest - sternum) + cs.min(0.) * scapula);
                // Round the rib cage towards the latissimus, leaving
                // clearance at the deepest point of the axilla.
                point.x += fitted * sn * (1. - side.powi(12)) * 0.009 * bell((h - 0.736) / 0.155);
                point.y += fitted
                    * side.powi(4)
                    * (0.005 * bell((h - 1.033) / 0.074) - 0.010 * bell((h - 0.753) / 0.087));
            }
            if self.s.training {
                // Tension smooths the small grooves. Keep the larger planes
                // of the paired rectus muscles, flanks and spinal erectors.
                let tone = (0.58 + 0.61 * body.athletic - 0.47 * body.mass).clamp(0.12, 1.25);
                // Diagonal stretch from each sleeve, with a softer return
                // across the lower ribs and asymmetric gathers at the waist.
                let pull = fold((h - 0.521 - 0.282 * side + 0.012 * sn) / 0.036);
                let gather = fold((h - 0.238 - 0.016 * sn - 0.071 * side * side) / 0.032);
                let cloth = 0.0045 * pull * side * side + 0.0025 * gather;
                point.x += sn * cloth;
                point.z += cs * cloth;
                let abdomen = if self.s.build.is_some() {
                    0.
                } else {
                    bell((side - 0.24) / 0.235)
                        * (0.005 * bell((h - 0.357) / 0.09)
                            + 0.006 * bell((h - 0.484) / 0.067)
                            + 0.007 * bell((h - 0.599) / 0.063))
                };
                let oblique =
                    0.0055 * bell((side - 0.73) / 0.21) * bell((h - 0.21 - side * 0.34) / 0.148);
                // The lower pectoral border sweeps out to the front fold
                // of the axilla. Bridge the central groove with the jersey.
                let contour = shoulder_line - 0.749 - 0.103 * side.powi(2);
                let pec = 0.014 * bell((side - 0.49) / 0.38) * bell(contour / 0.119)
                    - 0.0035 * bell(side / 0.14) * bell(contour / 0.135)
                    - 0.0025 * bell((contour + 0.105) / 0.035) * bell((side - 0.49) / 0.36);
                let clavicle = 0.005
                    * bell((shoulder_line - 0.954 - 0.055 * side) / 0.034)
                    * bell((side - 0.44) / 0.42);
                let ribs =
                    0.004 * bell((side - 0.67) / 0.23) * bell((h - 0.73 + 0.225 * side) / 0.072);
                let back = 0.008 * bell((side - 0.24) / 0.15) * bell((h - 0.50) / 0.26)
                    + 0.007 * bell((side - 0.70) / 0.26) * bell((h - 0.65) / 0.16);
                point.z += tone
                    * ((abdomen + oblique + ribs + pec + clavicle) * cs.max(0.)
                        + back * cs.min(0.));
                point.x += tone * sn * oblique;
            }
        }
        if self.definition > 0. && cs > 0. && self.s.detail < 2 {
            // Paired rectus columns with slightly staggered tendon lines.
            // Jersey softens the transitions and bridges the central groove.
            let x = point.x.abs();
            let y = h + 0.004 * sn;
            let columns = bell((x - 0.036) / 0.032);
            let groove = bell(x / 0.012);
            let planes = 0.006 * bell((y - 0.358) / 0.083)
                + 0.008 * bell((y - 0.473) / 0.062)
                + 0.007 * bell((y - 0.580) / 0.055);
            let cuts = 0.003 * bell((y - 0.423) / 0.020) + 0.003 * bell((y - 0.531) / 0.020);
            let relief = columns * (planes - cuts) - 0.003 * groove * bell((h - 0.48) / 0.155);
            point.z += cs * self.definition * relief * if self.s.training { 1. } else { 0.62 };
        }
        point
    }

    // A strip of fabric between two angular boundaries. Rows run bottom to
    // top. A full turn wraps to the first column, keeping the normal smooth.
    fn strip(&self, m: &mut Mesh, rows: &[[f32; 3]], n: u32, lift: f32, paint: Paint) {
        if self.s.body.is_some() && lift > 0. && self.s.detail == 0 {
            // Re-sample fittings on the curved chest rather than spanning
            // the curve with straight chords which sink into the cloth.
            let mut fitted = Vec::new();
            for span in rows.windows(2) {
                let [a, b] = [span[0], span[1]];
                let steps = ((b[0] - a[0]) / 0.028).ceil().max(1.) as usize;
                for j in 0..steps {
                    fitted.push(std::array::from_fn(|i| {
                        a[i] + (b[i] - a[i]) * (j as f32 / steps as f32)
                    }));
                }
            }
            fitted.push(*rows.last().unwrap());
            self.strip_rows(m, &fitted, n, lift, paint);
        } else {
            self.strip_rows(m, rows, n, lift, paint);
        }
    }
    fn strip_rows(&self, m: &mut Mesh, rows: &[[f32; 3]], n: u32, lift: f32, paint: Paint) {
        let wrap = rows.iter().all(|&[_, a, b]| b - a >= 2.0 * PI);
        let stride = if wrap { n } else { n + 1 };
        for (i, &[h, a, b]) in rows.iter().enumerate() {
            let base = m.points.len() as u32;
            m.weight = self.weight(h);
            for k in 0..stride {
                let angle = a + (b - a) * (k as f32 / n as f32);
                m.point(self.at(h, angle, lift), paint);
                if i > 0 && k < n {
                    let left = base + k;
                    let right = base + (k + 1) % stride;
                    m.indices.extend([
                        left - stride,
                        right - stride,
                        left,
                        right - stride,
                        right,
                        left,
                    ]);
                }
            }
        }
    }

    fn band(&self, m: &mut Mesh, a: f32, b: f32, lift: f32, paint: Paint) {
        let rows = [[a, -PI, PI], [b, -PI, PI]];
        let count = if self.s.body.is_some() {
            [48, 24, 12, 12]
        } else {
            [40, 22, 14, 8]
        };
        self.strip(m, &rows, count[self.s.detail], lift, paint);
    }

    // Leave a pair of openings in the torso. Their boundaries are returned
    // in sleeve order, starting at the front and winding around each arm.
    // Each side of an opening has the same number of edges at every tier.
    fn shell(&self, m: &mut Mesh) -> [Vec<u32>; 2] {
        let span = SHOULDER_SPANS[self.s.detail];
        let n = span * 6;
        let mut heights = Vec::new();
        let mut add = |a: f32, b: f32, steps: usize| {
            for i in 0..steps {
                heights.push(a + (b - a) * (i as f32 / steps as f32));
            }
        };
        let pit = 0.748;
        // Replace the last chest row with the base of the sleeve opening.
        // This keeps a single continuous sweep across the lower ribs.
        for w in self.sections.windows(2) {
            let a = w[0][0];
            if a >= 0.725 {
                break;
            }
            let b = if w[1][0] >= 0.725 { pit } else { w[1][0] };
            let steps = if self.s.detail == 0 {
                ((b - a) / 0.027).ceil() as usize
            } else {
                1
            };
            add(a, b, steps);
        }
        add(pit, 1.059, span);
        let bottom = heights.len() - span;
        let top = heights.len();
        heights.extend([1.059, 1.106]);
        let mut grid = vec![vec![u32::MAX; n]; heights.len()];
        for (i, h) in heights.into_iter().enumerate() {
            m.weight = self.weight(h);
            for j in 0..n {
                let column = j % (3 * span);
                if i > bottom && i < top && column > span && column < 2 * span {
                    continue;
                }
                let theta = j as f32 * 2. * PI / n as f32 - PI;
                // Round the four corners of the sleeve opening. Move the
                // neighbouring rows with them to avoid crossed edges.
                let rim = bell((theta.sin().abs() - 0.866) / 0.092);
                let y = h + rim
                    * (0.029 * bell((h - pit) / 0.081)
                        - 0.033 * bell((h - 1.059) / 0.069) * ((1.106 - h) / 0.047).min(1.));
                let p = self.at(y, theta, 0.);
                grid[i][j] = m.points.len() as u32;
                m.point(p, Paint::Top(1.));
            }
            if i == 0 {
                continue;
            }
            for j in 0..n {
                if i > bottom && i <= top && (span..2 * span).contains(&(j % (3 * span))) {
                    continue;
                }
                let k = (j + 1) % n;
                let (a, b, c, d) = (grid[i - 1][j], grid[i - 1][k], grid[i][j], grid[i][k]);
                m.indices.extend([a, b, c, b, d, c]);
            }
        }
        let (lo, hi) = (&grid[0], grid.last().unwrap());
        for j in 1..n - 1 {
            m.indices
                .extend([lo[0], lo[j + 1], lo[j], hi[0], hi[j], hi[j + 1]]);
        }
        std::array::from_fn(|side| {
            let front = if side == 0 { 4 * span } else { 2 * span };
            (0..4 * span)
                .map(|i| {
                    let t = if side == 0 { i } else { 4 * span - i };
                    let k = (t + span / 2) % (4 * span);
                    let (row, col) = match k / span {
                        0 => (top - k, 0),
                        1 => (bottom, k - span),
                        2 => (bottom + k - 2 * span, span),
                        _ => (top, 4 * span - k),
                    };
                    grid[row][if side == 0 { front + col } else { front - col }]
                })
                .collect()
        })
    }

    fn jacket(&self, m: &mut Mesh, cut: Cut) {
        let hem = self.sections[0][0];
        let close = self.s.detail == 0;
        let zip = if cut == Cut::Track { 0.91 } else { 0.782 };
        let collar = [
            [zip, -0.015, 0.015],
            [0.802, -0.095, 0.095],
            [0.908, -0.21, 0.21],
            [0.986, -0.27, 0.27],
            [1.056, -0.38, 0.38],
            [1.106, -0.86, 0.86],
        ];
        if cut != Cut::Track {
            self.strip(m, &collar, 10, 0.002, LINEN);
        }
        let edges: Vec<_> = self
            .sections
            .iter()
            .filter(|row| row[0] < zip)
            .map(|row| row[0])
            .chain([zip])
            .collect();
        let rail = |width: f32| {
            edges
                .iter()
                .map(|&h| [h, -width, width])
                .collect::<Vec<_>>()
        };
        self.strip(m, &rail(0.059), 2, 0.002, Paint::Top(0.54));
        self.strip(
            m,
            &rail(0.020),
            2,
            0.004,
            if cut == Cut::Flight && !close {
                BRASS
            } else {
                INK
            },
        );
        for side in [-1.0, 1.0] {
            if cut != Cut::Track {
                let rows = collar.map(|[h, _, angle]| {
                    let mid = side * angle;
                    [h, mid - 0.048, mid + 0.048]
                });
                self.strip(m, &rows, 2, 0.005, Paint::Top(0.57));
                if close {
                    let piping = collar.map(|[h, _, angle]| {
                        let edge = side * (angle + 0.034);
                        [h, edge - 0.006, edge + 0.006]
                    });
                    self.strip(m, &piping, 1, 0.0058, Paint::Top(0.89));
                }
            }
            let pocket = |delta: f32, width: f32| {
                [0.259, 0.280, 0.320, 0.388, 0.493, 0.516].map(|h| {
                    let mid = side * (0.58 + (h - 0.259) * 1.52 + delta);
                    [h, mid - width, mid + width]
                })
            };
            self.strip(m, &pocket(0.0, 0.071), 3, 0.003, Paint::Top(0.70));
            self.strip(m, &pocket(0.022, 0.020), 2, 0.005, INK);
            if close {
                self.strip(m, &pocket(-0.052, 0.009), 1, 0.005, Paint::Top(0.48));
                for i in 0..22 {
                    let h = 0.265 + i as f32 * 0.011;
                    let seam = [h, h + 0.006].map(|y| {
                        let angle = side * (0.528 + (y - 0.259) * 1.52);
                        [y, angle - 0.004, angle + 0.004]
                    });
                    self.strip(m, &seam, 1, 0.0055, Paint::Top(1.18));
                }
            }
        }
        if close {
            // Two staggered rows of zipper teeth follow the spine, including
            // the small change of angle where the shell blouses over the hem.
            for i in 0..112 {
                let h = hem + 0.005 + i as f32 * 0.0055;
                if h + 0.006 >= zip {
                    break;
                }
                let (a, b) = if i % 2 == 0 {
                    (-0.021, 0.004)
                } else {
                    (-0.004, 0.021)
                };
                self.strip(m, &[[h, a, b], [h + 0.0045, a, b]], 1, 0.0049, BRASS);
            }
            m.weight = self.weight(zip);
            let p = self.at(zip, 0.0, 0.009);
            m.oval(p, Vec3::new(0.007, 0.010, 0.005), BRASS);
            let tab = p + Vec3::new(0.005, -0.029, 0.009);
            for k in [-1.0, 1.0] {
                let offset = Vec3::X * (0.004 * k);
                m.tube(p + offset, tab + offset, 0.0015, 0.0018, BRASS);
            }
            m.tube(
                tab - Vec3::X * 0.005,
                tab + Vec3::X * 0.005,
                0.002,
                0.002,
                BRASS,
            );
            if cut == Cut::Flight {
                // Sewn chest badge with two folded chevrons.
                self.strip(
                    m,
                    &[
                        [0.674, 0.37, 0.67],
                        [0.725, 0.37, 0.67],
                        [0.758, 0.37, 0.67],
                    ],
                    5,
                    0.003,
                    INK,
                );
                m.weight = self.weight(0.725);
                for (h, color) in [(0.686, BRASS), (0.708, LINEN)] {
                    for (a, b, y0, y1) in [(0.40, 0.52, h, h + 0.019), (0.52, 0.64, h + 0.019, h)] {
                        let p = |y, angle| self.at(y, angle, 0.005);
                        m.panel(
                            [p(y0, a), p(y1, b), p(y1 + 0.012, b), p(y0 + 0.012, a)],
                            color,
                        );
                    }
                }
            }
        }
        if cut == Cut::Flight {
            self.band(m, hem + 0.016, hem + 0.021, 0.003, Paint::Top(0.88));
            self.band(m, hem + 0.030, hem + 0.034, 0.003, Paint::Top(0.86));
        }
    }
}

// Join the opening to the upper sleeve. At the top, ease from the shoulder
// slope onto the deltoid. Below, take the much shorter path into the armpit.
// Both end rings are shared, so lifting the arm cannot open a seam.
fn shoulder(m: &mut Mesh, s: &Shape, side: usize, opening: &[u32], first: u32, paint: Paint) {
    let n = opening.len();
    let [a, b, _] = s.arms[side];
    let upper = s.arm_joints[side][0];
    let along = (b - a).normalize();
    let sign = a.x.signum();
    // Fit the seam in the relaxed stance. Interpolating in the bind pose
    // folds the armpit back on itself when the arm comes down to the ribs.
    let lower = glam::Quat::from_rotation_z(-sign * 0.648);
    let down = lower * along;
    let count = [8, 4, 2, 1][s.detail];
    let mut prev = opening.to_vec();
    if matches!(paint, Paint::Solid(_)) {
        // The contrast sleeve owns its own swatch but follows the same seam.
        for p in &mut prev {
            let from = &m.points[*p as usize];
            m.weight = from.w;
            *p = m.points.len() as u32;
            m.point(from.p, paint);
        }
    }
    for row in 1..=count {
        let mut next = Vec::with_capacity(n);
        let f = row as f32 / count as f32;
        let t = 1. - f;
        for (j, &id) in opening.iter().enumerate() {
            let last = first + j as u32;
            if row == count {
                next.push(last);
                continue;
            }
            let p = m.points[id as usize].p;
            let q = m.points[last as usize].p;
            let (sn, cs) = (2. * PI * j as f32 / n as f32).sin_cos();
            let top = (-sign * sn).max(0.);
            let pit = (sign * sn).max(0.);
            let end = a + lower * (q - a);
            let run = end.x - p.x;
            let entry = p + Vec3::new(
                run * (0.39 + 0.17 * top),
                -0.023 * top + 0.017 * pit - 0.008 * cs * cs,
                -0.014 * cs,
            );
            let drop = 0.39 * (p.y - end.y).max(0.) + 0.016 * pit + 0.009;
            let exit = end - down * drop + Vec3::Z * (0.0025 * cs);
            let mut pos = p * t * t * t
                + entry * (3. * f * t * t)
                + exit * (3. * f * f * t)
                + end * f * f * f;
            // Anterior and posterior deltoid fibres wrap toward a single
            // insertion. The two folds diverge towards the armpit.
            let cap = 0.008 + 0.009 * top + 0.0015 * cs;
            let fold = 0.004 * pit * bell((f - 0.24) / 0.27);
            let arch = (4. * f * t).powi(2);
            pos.z += cs * (cap + fold) * arch;
            // Raise the cap medially and taper it into the upper arm.
            // Preserve both seam tangents and the arm-down pit clearance.
            pos.y += arch * (0.012 * (1.67 - 1.98 * f) * top + 0.003 * pit);
            if s.sculpt {
                // Form the lateral end of the clavicle before dropping
                // around the deltoid. The anterior fibres meet the chest
                // across a shallow groove. The rear head sits lower.
                let crest = top * (0.005 + 0.002 * cs);
                let hollow = pit * (0.012 + 0.020 * (1. - 2. * f));
                pos.y += arch * (crest + hollow);
                let groove = 0.004 * bell((f - 0.24 - 0.12 * top) / 0.20);
                let anterior = cs.max(0.) * (0.003 * bell((f - 0.65) / 0.30) - groove);
                let rear = cs.min(0.) * 0.005 * bell((f - 0.57) / 0.30);
                pos.z += 4. * f * t * (anterior + rear);
                // Carry the chest diagonally into the sleeve at the
                // front fold. The hollow stays between the two folds.
                let underarm = pit * cs * cs;
                pos.y -= 0.008 * underarm * arch;
                pos.z += 0.012 * underarm * cs * arch;
            }
            // Keep the axillary hollow on the chest through the first half
            // of the bridge. Roll the weight across the shoulder earlier.
            let u = f + f * t * (0.16 * top - 0.41 * pit);
            let blend = u * u * (3. - 2. * u);
            // Invert the actual linear blend about the shoulder pivot to
            // recover the A-pose coordinates, including volume lost in skinning.
            let axis = Vec3::X.lerp(lower * Vec3::X, blend);
            let r = (pos - a) / axis.length_squared();
            pos.x = a.x + axis.x * r.x + axis.y * r.y;
            pos.y = a.y + axis.x * r.y - axis.y * r.x;
            // Put the arm first so the clavicle pass on the trunk cannot
            // overwrite these sleeve weights when the arm lifts.
            m.weight = (upper, upper - 1, 1. - blend);
            next.push(m.points.len() as u32);
            m.point(pos, paint);
        }
        for j in 0..n {
            let k = (j + 1) % n;
            m.indices
                .extend([prev[j], prev[k], next[j], prev[k], next[k], next[j]]);
        }
        prev = next;
    }
}

// Continuous tube through the elbow. Blend its section frame as well as its
// weights so there is no internal cap cutting through the bend.
fn sweep(
    m: &mut Mesh,
    s: &Shape,
    i: usize,
    rows: &[[f32; 2]],
    paint: Paint,
    opening: &[u32],
) -> std::ops::Range<usize> {
    let [a, b, c] = s.arms[i];
    let [upper, elbow, wrist] = s.arm_joints[i];
    let q = glam::Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
    let r = glam::Quat::from_rotation_arc(Vec3::Y, (c - b).normalize());
    let n = if opening.is_empty() {
        [32, 12, 8, 6][s.detail]
    } else {
        opening.len() as u32
    };
    let folded = s.detail == 0 && !matches!(paint, Paint::Skin(_)) && !s.training;
    let exposed = s.body.is_some() && matches!(paint, Paint::Skin(_));
    let join_wrist = exposed && s.detail < 2;
    let rows = if join_wrist {
        &rows[..rows.partition_point(|r| r[0] <= 2.)]
    } else {
        rows
    };
    let mut fine = Vec::new();
    if folded || (s.body.is_some() && s.detail == 0) {
        for w in rows.windows(2) {
            let [[t, r], [next, end]] = [w[0], w[1]];
            fine.push([t, r]);
            let steps = ((next - t) / 0.043).ceil() as usize;
            for i in 1..steps {
                let f = i as f32 / steps as f32;
                fine.push([t + (next - t) * f, r + (end - r) * f]);
            }
        }
        fine.push(*rows.last().unwrap());
    }
    let rows = if fine.is_empty() {
        rows
    } else {
        fine.as_slice()
    };
    let start = m.points.len();
    let rings: Vec<_> = rows
        .iter()
        .map(|&[_, rad]| [0., 0., 0., rad, rad])
        .collect();
    m.rings(Vec3::ZERO, glam::Quat::IDENTITY, &rings, &[], paint, n);
    if !opening.is_empty() || join_wrist {
        // Mesh::rings interleaves caps. Leave the end open at a sewn seam.
        m.indices.truncate(m.indices.len() - 6 * (n as usize - 2));
        let end = start as u32 + (rows.len() as u32 - 1) * n;
        if join_wrist {
            m.wrist_rings[i].extend(end..end + n);
            let first = start as u32;
            for j in 1..n - 1 {
                m.indices.extend([first, first + j + 1, first + j]);
            }
        } else {
            for j in 1..n - 1 {
                m.indices.extend([end, end + j, end + j + 1]);
            }
        }
    }
    for (ring, &[t, _]) in m.points[start..].chunks_exact_mut(n as usize).zip(rows) {
        let bend = ((t - 0.77) / 0.46).clamp(0., 1.);
        let shoulder = ((0.31 - t) / 0.43).clamp(0., 1.);
        let mut center = if t < 1. {
            a.lerp(b, t)
        } else {
            b.lerp(c, t - 1.)
        };
        center.y -= 0.035 * shoulder;
        center.x -= a.x.signum() * 0.037 * shoulder;
        // Flatten and rotate into the palm plane in the last 6 cm.
        let align = if exposed {
            ((t - 1.74) / 0.26).clamp(0., 1.)
        } else {
            0.
        };
        let align = align * align * (3. - 2. * align);
        let mut rot = q.slerp(r, bend);
        if exposed {
            let d = Vec3::new(0.68 * a.x.signum(), -0.733212, 0.).normalize();
            rot = rot.slerp(glam::Quat::from_rotation_arc(Vec3::Y, d), align);
            center = center.lerp(c + d * ((t - 2.) * c.distance(b)), align);
        }
        let w = if shoulder > 0. {
            (upper, s.spine[2], shoulder * 0.76)
        } else if t < 1.75 {
            (upper, elbow, bend)
        } else if join_wrist {
            (elbow, wrist, align * 0.71)
        } else {
            (elbow, wrist, ((t - 1.75) * 2.).min(1.).max(align))
        };
        for (index, p) in ring.iter_mut().enumerate() {
            let mut local = p.p;
            p.w = w;
            if exposed {
                local.x *= 1. - 0.23 * align;
                local.z *= 1. + 0.10 * align;
            }
            let mut offset = rot * local;
            if let Some(body) = s.body {
                let dir = offset.normalize();
                let front = dir.z.max(0.);
                let back = (-dir.z).max(0.);
                // Measure the outside in the cross-section, independently
                // of the slope of the bone in the bind pose.
                let outer = -a.x.signum() * local.normalize().x;
                // The elbow point belongs to the ulna. Transferring it
                // earlier keeps it from shrinking at deep flexion. Spread
                // compression across a wider section on the inside.
                if (0.65..1.35).contains(&t) {
                    let half_span = 0.23 + 0.117 * front - 0.06 * back;
                    let d = (t - 1. + 0.104 * back.powi(3)) / half_span;
                    p.w = (upper, elbow, (0.5 + 0.5 * d).clamp(0., 1.));
                }
                let fullness = 0.003 * body.mass + 0.003 * body.athletic;
                let belly = (0.007 + 0.004 * body.athletic) * front * bell((t - 0.61) / 0.25)
                    + 0.006 * back * bell((t - 0.52 + 0.08 * outer) / 0.28);
                // A narrow olecranon behind the two broader epicondyles.
                // Leave space at the inside of the elbow for compression.
                let elbow = 0.007 * back.powi(5) * bell((t - 1.017) / 0.076)
                    + 0.0045 * outer.powi(6) * bell((t - 0.987 - 0.018 * outer) / 0.066)
                    - 0.004 * front.powi(2) * bell((t - 0.96 + 0.025 * outer) / 0.057);
                let forearm = (0.002 + 0.002 * body.athletic)
                    * bell((t - 1.29 + 0.085 * outer) / 0.22)
                    * (0.6 + 0.55 * front + 0.33 * outer);
                let change = if exposed {
                    fullness * bell((t - 1.) / 0.7)
                } else {
                    0.
                };
                // The brachioradialis crosses from the outside of the upper
                // arm towards the thumb. The ulnar border stays flatter.
                let radial = 0.0045
                    * bell((outer - 0.70 + (t - 1.15) * 0.87) / 0.42)
                    * bell((t - 1.22) / 0.34)
                    * front;
                let extensors = 0.0032 * bell((outer - 0.78) / 0.37) * bell((t - 1.38) / 0.29);
                let ulna = 0.003 * back.powi(5) * bell((t - 1.86) / 0.08)
                    - 0.002 * back * bell((t - 1.44) / 0.27);
                let mut relief = belly + elbow + forearm + change + radial + extensors + ulna;
                if s.build.is_some() && exposed {
                    // Match the forearm to the upper arm and taper to
                    // the original wrist ring shared with the hand.
                    relief += (0.005 * body.athletic + 0.004 * body.mass) * bell((t - 1.31) / 0.36);
                }
                offset += dir * relief * (1. - align);
                // The looser sleeves carry their own panels and cuffs.
                if s.sculpt && t < 2. && (s.training || exposed) {
                    // Roll the deltoid into the lateral humerus. Shift
                    // fullness from the biceps to the extensor side across
                    // the elbow, then flatten the forearm into the wrist.
                    let lateral = outer.max(0.);
                    let arm = 0.005 * lateral * bell((t - 0.44) / 0.14)
                        + 0.004 * front * bell((t - 0.66) / 0.19)
                        + 0.003 * back * bell((t - 0.62 + 0.12 * outer) / 0.22);
                    let tendon = 0.003 * lateral * bell((t - 0.895) / 0.084)
                        - 0.0025 * front * bell((t - 1.07) / 0.085);
                    let lower = 0.0038 * (front - 0.46 * outer) * bell((t - 1.27) / 0.22)
                        - 0.002 * outer.powi(2) * bell((t - 1.60) / 0.20);
                    offset += dir * (arm + tendon + lower) * (1. - align);
                    if s.training && !exposed {
                        // Jersey tension runs obliquely from the axilla.
                        // Keep it out of the cuff shared by the trim.
                        let seam = (t - 0.475 - 0.059 * outer + 0.024 * dir.z) / 0.033;
                        let taper = ((0.58 - t) / 0.065).clamp(0., 1.);
                        offset += dir * (0.0027 * taper * fold(seam));
                    }
                }
            }
            if folded {
                let normal = offset.normalize();
                let bias = a.x.signum() * normal.x + normal.z * 0.42;
                // A sewn ridge on the inside of the sleeve. Concentrate
                // tension at the front of the elbow, where cloth compresses.
                let seam = if index == (n as usize * if i == 0 { 1 } else { 3 }) / 4 {
                    0.0015
                } else {
                    0.
                };
                let upper_fold = 0.0028 * fold((t - 0.38 + 0.14 * bias) / 0.049)
                    + 0.0025 * fold((t - 0.68 - 0.10 * bias) / 0.053);
                let elbow = 0.0058 * fold((t - 0.93 + 0.14 * bias) / 0.040)
                    + 0.0034 * fold((t - 1.075 - 0.098 * bias) / 0.042)
                    + 0.0021 * fold((t - 1.20 - 0.15 * bias) / 0.045);
                let cuff = 0.0024 * fold((t - 1.68 + bias * 0.085) / 0.046);
                offset += normal * (upper_fold + elbow * (0.56 + 0.44 * normal.z) + cuff + seam);
            }
            p.p = center + offset;
        }
    }
    if !opening.is_empty() {
        shoulder(m, s, i, opening, start as u32, paint);
        if s.training && s.detail < 3 {
            // Duplicate the two last rings for the contrasting flatlock edge.
            // Copy their skin weights so the band stays flush in flexion.
            let first = start + (rows.len() - 2) * n as usize;
            let cap = m.points.len() as u32;
            for index in 0..2 * n {
                let point = &m.points[first + index as usize];
                let t = rows[rows.len() - 2 + (index / n) as usize][0];
                let center = a.lerp(b, t);
                let normal = (point.p - center).normalize();
                m.weight = point.w;
                m.point(point.p + normal * 0.001, Paint::Top(0.54));
            }
            for j in 0..n {
                let (a, b) = (cap + j, cap + (j + 1) % n);
                m.indices.extend([a, b, a + n, b, b + n, a + n]);
            }
        }
    }
    let end = start + rows.len() * n as usize;
    end - n as usize..end
}

// Four samples per raised knit rib, tapering into the folded edges.
fn ribbing(m: &mut Mesh, start: usize, n: usize, origin: Vec3, axis: Vec3) {
    let rings = (m.points.len() - start) / n;
    for (i, row) in m.points[start..].chunks_exact_mut(n).enumerate() {
        let amplitude = if i == 0 || i + 1 == rings {
            0.00012
        } else {
            0.00067
        };
        for (k, point) in row.iter_mut().enumerate() {
            let d = point.p - origin;
            let radial = (d - axis * d.dot(axis)).normalize_or_zero();
            point.p += radial * (amplitude * [1.0, 0.0, -1.0, 0.0][k % 4]);
        }
    }
}

// The cuff has fewer samples than the shaped sleeve. Follow the edge
// around the arm instead of fitting a second, unshaped cylinder over it.
fn finish_hem(m: &mut Mesh, start: usize, rim: std::ops::Range<usize>, center: Vec3, axis: Vec3) {
    let (sleeve, band) = m.points.split_at_mut(start);
    let rim = &sleeve[rim];
    let n = rim.len();
    let count = band.len() / 2;
    let lift = if m.detail == 0 { 0.002 } else { 0.0055 };
    for (i, point) in band.iter_mut().enumerate() {
        let at = (i % count) * n;
        let j = at / count;
        let p = rim[j]
            .p
            .lerp(rim[(j + 1) % n].p, (at % count) as f32 / count as f32);
        let radial = (p - center).normalize();
        let edge = if i < count { -0.012 } else { 0.001 };
        point.p = p + radial * lift + axis * edge;
    }
}

fn arms(m: &mut Mesh, s: &Shape, cut: Cut, openings: [Vec<u32>; 2]) {
    let fit = (s.chest - 0.183) * 0.24 + cut.ease() * 0.88;
    let (r, end) = if let Some(body) = s.body {
        let upper = 0.051 + body.athletic * 0.005 + body.mass * 0.007 + cut.ease() * 0.83
            - if s.training { 0.003 } else { 0. }
            - 0.0015 * (1. + body.frame(s.female));
        (
            upper,
            0.041 + body.mass * 0.003 + body.athletic * 0.002 + cut.ease() * 0.70,
        )
    } else {
        (0.056 + fit, 0.043 + fit * 0.67)
    };
    for i in 0..2 {
        let [a, b, c] = s.arms[i];
        let [upper, elbow, wrist] = s.arm_joints[i];
        let u = [upper, elbow];
        let f = [elbow, wrist];
        let shoulder = [
            [-0.12, r * 0.25],
            [-0.07, r * 0.55],
            [-0.025, r * 0.69],
            [0.045, r * 0.85],
            [0.116, r * 0.94],
            [0.23, r],
            [0.38, r * 0.98],
        ];
        // A joined arm starts where the interpolated shoulder finishes.
        let shoulder = if s.body.is_some() {
            &shoulder[shoulder.len() - 1..]
        } else {
            &shoulder[..]
        };
        if cut.short() {
            let t = if s.training {
                0.61
            } else if cut == Cut::Crew {
                0.54
            } else {
                0.68
            };
            let mut rows = shoulder.to_vec();
            if s.training {
                rows.extend([[0.45, r * 0.96], [0.53, r * 0.935]]);
            }
            let tailored = s.closeup && !s.training;
            if tailored {
                // The bare arm carries its own muscle relief. Leave room
                // for it inside the turned hem, even on the coarsest ring.
                let flare = if s.detail == 3 { 0.007 } else { 0.004 };
                rows.extend([[t - 0.03, r * 0.97 + flare], [t, r * 0.98 + flare]]);
            } else {
                rows.extend([[t - 0.03, r * 0.91], [t, r * 0.92]]);
            }
            let rim = sweep(m, s, i, &rows, Paint::Top(1.0), &openings[i]);
            if !s.training && (!tailored || s.detail < 2) {
                let start = m.points.len();
                m.sleeve(
                    a,
                    b,
                    &[[t - 0.05, r * 0.93], [t, r * 0.93]],
                    u,
                    Paint::Top(0.78),
                );
                if tailored {
                    finish_hem(m, start, rim, a.lerp(b, t), (b - a).normalize());
                }
            }
            if s.body.is_some() {
                sweep(
                    m,
                    s,
                    i,
                    &[
                        [t - 0.08, r * 0.78],
                        [t, r * 0.84],
                        [0.73, r * 0.83],
                        [0.81, r * 0.76],
                        [0.90, 0.0335],
                        [0.986, 0.0325],
                        [1.04, 0.0335],
                        [1.13, 0.0365],
                        [1.24, 0.0375],
                        [1.35, 0.037],
                        [1.48, 0.0345],
                        [1.67, 0.030],
                        [1.80, 0.028],
                        [1.90, 0.028],
                        [1.96, 0.0278],
                        [2.00, 0.0273],
                        [2.04, 0.0235],
                    ],
                    Paint::Skin(1.),
                    &[],
                );
            } else {
                sweep(
                    m,
                    s,
                    i,
                    &[
                        [t - 0.08, r * 0.81],
                        [0.76, r * 0.78],
                        [0.93, 0.037],
                        [1., 0.036],
                        [1.12, 0.038],
                        [1.25, 0.041],
                        [1.47, 0.037],
                        [1.88, 0.027],
                        [2.04, 0.029],
                    ],
                    Paint::Skin(1.0),
                    &[],
                );
            }
        } else {
            let mut rows = shoulder.to_vec();
            if s.detail < 2 {
                rows.extend([[0.58, r * 0.93], [0.70, r * 0.89], [0.84, r * 0.82]]);
            }
            rows.extend([
                [0.97, end],
                [1.04, end],
                [1.13, end * 1.04],
                [1.26, end * 1.06],
            ]);
            let sleeves = if cut == Cut::Flight && s.outfit % 3 == 0 && s.outfit != 0 {
                LINEN
            } else {
                Paint::Top(0.97)
            };
            if s.detail < 2 {
                rows.extend([
                    [1.45, end],
                    [1.60, end * 0.94],
                    [1.74, end * 0.88],
                    [1.79, end * 0.91],
                ]);
            }
            // Tuck the sleeve cap under the knit. A coarse cuff is
            // inscribed in the same circle, so it needs more clearance.
            let tuck = if s.closeup {
                [0.032, 0.031, 0.030, 0.026][s.detail]
            } else {
                0.035
            };
            rows.extend([[1.827, end * 0.87], [1.855, tuck]]);
            sweep(m, s, i, &rows, sleeves, &openings[i]);
            let cuff = [
                [0.82, 0.036],
                [0.859, 0.038],
                [0.873, 0.0375],
                [0.98, 0.034],
                [1.011, 0.034],
                [1.017, 0.031],
            ];
            if s.detail == 0 {
                let start = m.points.len();
                let axis = (c - b).normalize();
                let rows = cuff.map(|[t, r]| [0., t * c.distance(b), 0., r, r]);
                let weights = cuff.map(|[t, _]| (elbow, wrist, (t - 0.75) * 2.));
                m.rings(
                    b,
                    glam::Quat::from_rotation_arc(Vec3::Y, axis),
                    &rows,
                    &weights,
                    Paint::Top(0.55),
                    80,
                );
                ribbing(m, start, 80, b, axis);
            } else {
                m.sleeve(b, c, &cuff, f, Paint::Top(0.55));
            }
            if cut == Cut::Flight && s.detail < 2 {
                m.sleeve(
                    b,
                    c,
                    &[[0.898, 0.0378], [0.909, 0.0375]],
                    f,
                    Paint::Top(0.88),
                );
                if i == 0 {
                    // Small zipped sleeve pocket. Follow the outside of the
                    // deltoid and biceps to keep the corners against the cloth.
                    let rot = glam::Quat::from_rotation_arc(Vec3::Y, (b - a).normalize());
                    let patch = |m: &mut Mesh, lo: f32, hi: f32, lift: f32, color: Paint| {
                        for (j, (t, radius)) in [(0.38, 0.98), (0.58, 0.93), (0.70, 0.89)]
                            .into_iter()
                            .enumerate()
                        {
                            m.joint(upper);
                            let start = m.points.len() as u32;
                            for k in 0..=8 {
                                let (sn, cs) = (lo + (hi - lo) * k as f32 / 8.).sin_cos();
                                let p = a.lerp(b, t)
                                    + rot * Vec3::new(sn, 0., cs) * (radius * r + lift);
                                m.point(p, color);
                                if k < 8 && j > 0 {
                                    let v = start + k;
                                    m.indices.extend([v - 9, v - 8, v, v - 8, v + 1, v]);
                                }
                            }
                        }
                    };
                    patch(m, -2.09, -0.83, 0.0025, Paint::Top(0.87));
                    patch(m, -1.16, -0.98, 0.004, Paint::Top(0.49));
                    patch(m, -1.10, -1.04, 0.0045, BRASS);
                }
            }
        }
    }
}

// Keep the eight rows of the authored collar, following the individual
// throat on the inside and the garment shoulder on the outside.
fn fit_collar(m: &mut Mesh, body: &Bodice<'_>, cut: Cut, start: usize, count: usize) {
    let s = body.s;
    let Some(frame) = s.body else {
        return;
    };
    let high = matches!(cut, Cut::Track | Cut::Knit);
    let row = if high { 4 } else { 3 };
    for j in 0..count {
        let angle = 2. * PI * j as f32 / count as f32;
        let (sn, cs) = angle.sin_cos();
        let radial = Vec3::new(sn, 0., cs);
        let collar = frame.neck(s.female, row, sn, cs);
        let turn = frame.neck(s.female, row + 1, sn, cs);
        let neck = collar.lerp(turn, 0.24 + 0.40 * (1. - cs.max(0.)));
        // The shoulder's final two loops are joined by chords. Anchor
        // the foot of the collar on the same chord rather than on
        // the smoothed section between them.
        let outer = body.at(1.059, angle, 0.);
        let inner = body.at(1.106, angle, 0.);
        // Leave the rear yoke seam for the hood at the finest tier.
        let hem = if cut == Cut::Hood && s.detail == 0 {
            0.08 * (-cs).max(0.).powi(8)
        } else {
            0.
        };
        let base = outer.lerp(inner, 0.35 * (1. - cs.powi(4)) + hem);
        let rim = neck + radial * if high { 0.014 } else { 0.010 };
        let points = [
            base - Vec3::Y * 0.002,
            base + Vec3::Y * 0.001,
            base.lerp(rim, 0.18) + Vec3::Y * 0.003,
            base.lerp(rim, 0.52) + Vec3::Y * 0.003,
            rim - Vec3::Y * 0.003,
            rim,
            neck + radial * 0.006 + Vec3::Y * 0.001,
            neck + radial * 0.005 - Vec3::Y * 0.003,
        ];
        for (i, p) in points.into_iter().enumerate() {
            m.points[start + i * count + j].p = p;
        }
    }
}

// The hood hangs from the collar as one continuous sheet. Follow the
// yoke over the shoulder and let more fabric drop down the back.
fn hood(m: &mut Mesh, body: &Bodice<'_>, shell_end: usize) {
    let detail = body.s.detail;
    // The last two shell rings span the shoulder to the neck. Copy the
    // outer ring at its exact vertices so both charts stay sewn in motion.
    let sides = 6 * SHOULDER_SPANS[detail];
    let yoke = shell_end - 2 * sides;
    let gap = [2, 1, 1, 1][detail];
    let n = sides - 2 * gap;
    let rows = [7, 7, 6, 4][detail];
    let stride = n + 1;
    let first = m.points.len();
    for row in 0..rows {
        let t = row as f32 / (rows - 1) as f32;
        for j in 0..=n {
            let angle = (gap + j) as f32 * 2. * PI / sides as f32;
            let (sn, cs) = angle.sin_cos();
            let rear = (-cs).max(0.);
            let side = sn.powi(4);
            let drop = 0.035 * side + (0.098 + 0.23 * rear * rear) * (1. - side);
            let h = 1.059 - drop * t;
            let roll = (PI * t).sin();
            let lift = 0.010 + 0.012 * t * (1. - side)
                + (0.029 + 0.035 * rear) * roll * (1. - 0.76 * side);
            let mut p = body.at(h, angle, lift);
            p.y += (0.030 + 0.019 * rear) * roll + 0.035 * side * t;
            m.weight = body.weight(h);
            if row == 0 {
                let index = (gap + j + sides / 2) % sides;
                let seam = &m.points[yoke + index];
                p = seam.p;
                m.weight = seam.w;
            }
            m.point(p, Paint::Top(0.89 + 0.06 * roll));
            if row > 0 && j < n {
                let v = (first + (row - 1) * stride + j) as u32;
                let step = stride as u32;
                m.indices.extend([v, v + step, v + 1, v + 1, v + step, v + step + 1]);
            }
        }
    }
    if detail < 2 {
        // A cord starts at each front edge, following the same chest joint.
        for (j, sign) in [(0, 1.), (n, -1.)] {
            let edge = first + (rows - 1) * stride + j;
            let p = m.points[edge].p;
            let q = body.at(0.796, sign * 0.26, 0.006);
            m.tube(p, q, 0.0025, 0.0025, LINEN);
        }
    }
}

pub(super) fn build(m: &mut Mesh, s: &Shape) {
    let cuts = [
        Cut::Flight,
        Cut::Crew,
        Cut::Field,
        Cut::Polo,
        Cut::Track,
        Cut::Knit,
        Cut::Hood,
        Cut::Quilt,
    ];
    let cut = if s.training {
        Cut::Crew
    } else {
        cuts[(s.outfit + s.outfit / cuts.len()) % cuts.len()]
    };
    let body = Bodice::new(s, cut);
    let sides = [48, 22, 14, 8][s.detail];
    let openings = if s.body.is_some() {
        body.shell(m)
    } else {
        // Follow the same folded surface for both shell and sewn-on panels.
        let mut rows = vec![[body.sections[0][0], -PI, PI]];
        for w in body.sections.windows(2) {
            let span = w[1][0] - w[0][0];
            let n = if s.detail == 0 {
                (span / 0.024).ceil() as usize
            } else {
                1
            };
            for i in 1..=n {
                rows.push([w[0][0] + span * (i as f32 / n as f32), -PI, PI]);
            }
        }
        let base = m.points.len() as u32;
        body.strip(m, &rows, sides, 0., Paint::Top(1.0));
        let top = m.points.len() as u32 - sides;
        for j in 1..sides - 1 {
            m.indices
                .extend([base, base + j + 1, base + j, top, top + j, top + j + 1]);
        }
        [Vec::new(), Vec::new()]
    };
    let shell_end = m.points.len();
    if s.training {
        if s.detail < 3 {
            let hem = body.sections[0][0];
            body.band(m, hem, hem + 0.026, 0.0015, Paint::Top(0.70));
            // Roll the collar over the neckline using three narrower
            // rings within the same vertex allowance as a flat band.
            let n = [24, 12, 6][s.detail];
            for (i, (h, lift)) in [(1.084, 0.002), (1.101, 0.004), (1.106, 0.0)]
                .into_iter()
                .enumerate()
            {
                let start = m.points.len() as u32;
                m.weight = body.weight(h);
                for j in 0..n {
                    let angle = j as f32 * 2. * PI / n as f32;
                    let mut p = body.at(h, angle, lift);
                    p.y += [0.001, 0.004, 0.002][i];
                    m.point(p, Paint::Top(0.54));
                    if i > 0 {
                        let a = start + j;
                        let b = start + (j + 1) % n;
                        m.indices.extend([a - n, b - n, a, b - n, b, a]);
                    }
                }
            }
        }
        arms(m, s, cut, openings);
        return;
    }
    if s.detail < 3 {
        let hem = body.sections[0][0];
        body.band(
            m,
            hem,
            hem + 0.068,
            0.0015,
            Paint::Top(if cut.short() { 0.88 } else { 0.59 }),
        );
        if cut.zip() {
            body.jacket(m, cut);
        }
        if cut == Cut::Quilt {
            for h in [0.32, 0.49, 0.62, 0.79, 0.91] {
                body.band(m, h - 0.008, h + 0.008, 0.0015, Paint::Top(0.71));
            }
        }
        if cut == Cut::Field || cut == Cut::Polo {
            let mut front = Vec::new();
            for [y, ..] in body.sections {
                if cut == Cut::Polo && y < 0.70 {
                    continue;
                }
                front.push([y, -0.084, 0.084]);
                if (0.25..0.99).contains(&y) {
                    m.weight = body.weight(y);
                    m.oval(body.at(y, 0., 0.005), Vec3::new(0.006, 0.006, 0.003), LINEN);
                }
            }
            body.strip(m, &front, 3, 0.002, Paint::Top(0.78));
            if cut == Cut::Field {
                for x in [-0.55, 0.55] {
                    body.strip(
                        m,
                        &[
                            [0.59, x - 0.24, x + 0.24],
                            [0.72, x - 0.24, x + 0.24],
                            [0.78, x - 0.24, x + 0.24],
                        ],
                        6,
                        0.003,
                        Paint::Top(0.94),
                    );
                    body.strip(
                        m,
                        &[[0.735, x - 0.25, x + 0.25], [0.785, x - 0.25, x + 0.25]],
                        6,
                        0.006,
                        Paint::Top(0.68),
                    );
                }
            }
        }
    }
    m.joint(s.spine[2]);
    let collar = if cut == Cut::Knit || cut == Cut::Track {
        0.076
    } else {
        0.059
    };
    let collar_start = m.points.len();
    let count = [192, 24, 14, 8][s.detail];
    m.rings(
        s.shoulder,
        glam::Quat::IDENTITY,
        &[
            [0., 0.026, -0.004, 0.106, 0.078],
            [0., 0.032, -0.003, 0.105, 0.082],
            [0., 0.035, -0.002, 0.104, 0.080],
            [0., 0.043, -0.002, 0.096, 0.077],
            [0., collar - 0.002, 0.003, 0.076, 0.069],
            [0., collar + 0.001, 0.004, 0.071, 0.068],
            [0., collar + 0.002, 0.004, 0.061, 0.061],
            [0., collar - 0.004, 0.004, 0.057, 0.058],
        ],
        &[],
        Paint::Top(0.61),
        count,
    );
    // Ribbed knit wraps the neck with an open throat. Keep the band
    // hollow to avoid a disc passing across the neck as the head turns.
    m.indices
        .truncate(m.indices.len() - 6 * (count as usize - 2));
    if s.closeup {
        fit_collar(m, &body, cut, collar_start, count as usize);
    } else {
        for (j, v) in m.points[collar_start..].iter_mut().enumerate() {
            let a = (j % count as usize) as f32 * 2.0 * PI / count as f32;
            v.p.y -= 0.022 * a.cos().max(0.).powi(2);
        }
    }
    if s.detail == 0 {
        ribbing(m, collar_start, 192, s.shoulder, Vec3::Y);
    }
    if cut == Cut::Hood && s.closeup {
        hood(m, &body, shell_end);
    } else if cut == Cut::Hood {
        m.oval(
            s.shoulder + Vec3::new(0., -0.028, -0.103),
            Vec3::new(0.15, 0.109, 0.081),
            Paint::Top(0.90),
        );
        for k in [-1., 1.] {
            m.oval(
                s.shoulder + Vec3::new(k * 0.092, 0.015, -0.032),
                Vec3::new(0.046, 0.061, 0.115),
                Paint::Top(0.94),
            );
            if s.detail < 2 {
                let p = body.at(0.975, k * 0.19, 0.004);
                let q = body.at(0.796, k * 0.26, 0.006);
                m.tube(p, q, 0.0025, 0.0025, LINEN);
            }
        }
    }
    arms(m, s, cut, openings);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn hood_drops_below_the_neckline_and_faces_outward() {
        use crate::humans::{BodyStyle, CharacterRecipe};
        for detail in 0..4 {
            for body in [0, 1, 6, 13, 20, 23] {
                let recipe = CharacterRecipe::new(body, body, 6, crate::PortraitHair::Source).unwrap();
                let shape = recipe.shape(BodyStyle::Closeup, detail);
                let bodice = Bodice::new(&shape, Cut::Hood);
                let mut m = Mesh { detail, ..Default::default() };
                m.part("coat");
                bodice.shell(&mut m);
                let first = m.points.len();
                let old_faces = m.indices.len();
                hood(&mut m, &bodice, first);
                let panel = &m.points[first..];
                let yoke = &m.points[first - 12 * SHOULDER_SPANS[detail]..first];
                let sewn = panel.iter().filter(|v| {
                    yoke.iter().any(|seam| v.p == seam.p && v.w == seam.w)
                }).count();
                assert!(sewn >= 6);
                let mut front = f32::MAX;
                let mut back = f32::MAX;
                for v in panel {
                    if matches!(v.paint, Paint::Top(_)) {
                        if v.p.z > 0. {
                            front = front.min(v.p.y);
                        } else {
                            back = back.min(v.p.y);
                        }
                    }
                }
                assert!(back + 0.06 < front);
                assert!(panel.iter().all(|v| v.p.is_finite()));
                let mut rear = (f32::MAX, Vec3::ZERO);
                for tri in m.indices[old_faces..].chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|j| &m.points[tri[j] as usize]);
                    let normal = (b.p - a.p).cross(c.p - a.p);
                    assert!(normal.length_squared() > 0.);
                    let depth = (a.p.z + b.p.z + c.p.z) / 3.;
                    if depth < rear.0 {
                        rear = (depth, normal);
                    }
                }
                assert!(rear.1.z < 0.);
            }
        }
    }

    #[test]
    fn sculpt_preserves_upper_body_bindings_and_seams() {
        for detail in 0..4 {
            for (index, training) in [(0, true), (1, true), (0, false)] {
                let mut s = Shape::new(index, detail).fitted();
                s.training = training;
                let upper_body = |s: &Shape| {
                    let mut m = Mesh {
                        detail,
                        ..Default::default()
                    };
                    m.part("coat");
                    build(&mut m, s);
                    m
                };
                let original = upper_body(&s);
                s.sculpt = true;
                let fitted = upper_body(&s);
                assert_eq!(original.indices, fitted.indices);
                assert_eq!(original.points.len(), fitted.points.len());
                assert_eq!(original.wrist_rings, fitted.wrist_rings);
                let mut shifted = false;
                for (before, after) in original.points.iter().zip(&fitted.points) {
                    assert_eq!(before.w, after.w);
                    assert!(after.p.is_finite());
                    shifted |= before.p.distance(after.p) > 0.003;
                }
                assert!(shifted);
                for &v in fitted.wrist_rings.iter().flatten() {
                    assert_eq!(original.points[v as usize].p, fitted.points[v as usize].p);
                }
            }
        }
    }

    #[test]
    fn lowered_arm_leaves_the_axillary_fold_open() {
        for (detail, sculpt) in (0..4).flat_map(|d| [(d, false), (d, true)]) {
            let mut s = Shape::new(0, detail).fitted();
            s.sculpt = sculpt;
            s.training = true;
            let mut m = Mesh {
                detail,
                ..Default::default()
            };
            let openings = Bodice::new(&s, Cut::Crew).shell(&mut m);
            arms(&mut m, &s, Cut::Crew, openings.clone());
            for (i, rim) in openings.iter().enumerate() {
                let [upper, elbow, _] = s.arm_joints[i];
                let pivot = s.arms[i][0];
                let sign = pivot.x.signum();
                let rot = glam::Quat::from_rotation_z(-sign * 0.648);
                // Trace the centre of the hollow from the ribs to the
                // innermost point of the sleeve after lowering the arm.
                let pit = rim.len() * if i == 0 { 1 } else { 3 } / 4;
                let mut last = sign * m.points[rim[pit] as usize].p.x;
                let sleeve = m
                    .points
                    .iter()
                    .position(|v| v.w.0 == upper && v.w.1 == elbow)
                    .unwrap();
                let bridge = m
                    .points
                    .iter()
                    .filter(|v| v.w.0 == upper && v.w.1 == upper - 1)
                    .skip(pit)
                    .step_by(rim.len());
                for v in bridge.chain([&m.points[sleeve + pit]]) {
                    let lowered = pivot + rot * (v.p - pivot);
                    let x = sign * lowered.lerp(v.p, v.w.2).x;
                    assert!(
                        x > last,
                        "fold reversed on side {i} at detail {detail}: {last} to {x}"
                    );
                    last = x;
                }
            }
        }
    }

    #[test]
    fn flexing_the_forearm_preserves_the_elbow_point() {
        for detail in [0, 1] {
            let mut s = Shape::new(0, detail).fitted();
            s.training = true;
            let mut m = Mesh {
                detail,
                ..Default::default()
            };
            let openings = Bodice::new(&s, Cut::Crew).shell(&mut m);
            arms(&mut m, &s, Cut::Crew, openings);
            for i in 0..2 {
                let [_, elbow, wrist] = s.arms[i];
                let arm = wrist - elbow;
                let axis = arm.cross(Vec3::Z).normalize();
                let front = axis.cross(arm).normalize();
                let target = elbow + arm * 0.04 - front * 0.040;
                let distance = |v: &super::super::Point| v.p.distance_squared(target);
                let point = m
                    .points
                    .iter()
                    .filter(|v| matches!(v.paint, Paint::Skin(_)))
                    .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                    .unwrap();
                let delta = point.p - elbow;
                let (_, joint, weight) = point.w;
                assert_eq!(joint, s.arm_joints[i][1]);
                let rotation = glam::Quat::from_axis_angle(axis, 105f32.to_radians());
                let bent = delta.lerp(rotation * delta, weight);
                // The bony point should retain most of its projection even
                // when the palm is close to the face.
                assert!(bent.length() > 0.8 * delta.length());
            }
        }
    }

    #[test]
    fn armholes_and_sleeves_form_one_closed_surface_at_every_detail() {
        // Follow only the shell. Trim, hands and exposed skin are separate.
        for detail in 0..4 {
            for (index, cut, training) in [(0, Cut::Flight, false), (1, Cut::Crew, true)] {
                let mut s = Shape::new(index, detail).fitted();
                s.training = training;
                let mut m = Mesh {
                    detail,
                    ..Default::default()
                };
                m.part("coat");
                let openings = Bodice::new(&s, cut).shell(&mut m);
                arms(&mut m, &s, cut, openings);
                let mut edges = HashMap::new();
                let mut adjacent = vec![Vec::new(); m.points.len()];
                for tri in m.indices.chunks_exact(3) {
                    for i in 0..3 {
                        let a = tri[i] as usize;
                        let b = tri[(i + 1) % 3] as usize;
                        adjacent[a].push(b);
                        *edges.entry((a, b)).or_insert(0) += 1;
                    }
                }
                let mut todo = vec![0];
                let mut visited = vec![false; m.points.len()];
                let mut span = [0f32; 2];
                while let Some(a) = todo.pop() {
                    if std::mem::replace(&mut visited[a], true) {
                        continue;
                    }
                    let x = m.points[a].p.x;
                    let side = usize::from(x < 0.);
                    span[side] = span[side].max(x.abs());
                    for &b in &adjacent[a] {
                        assert_eq!(edges[&(a, b)], 1);
                        assert_eq!(edges.get(&(b, a)), Some(&1), "open seam at {a} to {b}");
                        todo.push(b);
                    }
                }
                let reach = if training { 0.30 } else { 0.54 };
                assert!(span.into_iter().all(|x| x > reach));
            }
        }
    }
}
