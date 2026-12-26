//! Face and hair sculpted on the same cross sections. Dimensions below are
//! millimetres relative to the chin. The export keeps each moving part separate.
use super::{Mesh, Paint, Shape};
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

#[path = "topology.rs"]
mod topology;
use topology::Rim;

// Individual landmark variation is keyed to the face, independent of hair,
// outfit and body slot. All offsets are in the local millimetre frame.
#[derive(Clone, Copy)]
struct Landmarks {
    frame: f32,
    fullness: f32,
    masseter: f32,
    cheekbone: f32,
    chin: f32,
    nose: f32,
    brow: f32,
    lips: f32,
}

impl Landmarks {
    fn new(index: usize, build: super::Build) -> Self {
        let mut seed = index as u64;
        let mut variation = || {
            seed = crate::human_dna::splitmix64(seed);
            (seed >> 40) as f32 * (2. / 16_777_215.) - 1.
        };
        Self {
            frame: build.frame,
            fullness: build.fat - 0.30,
            masseter: build.muscle - 0.32,
            cheekbone: variation(),
            chin: variation(),
            nose: variation(),
            brow: variation(),
            lips: variation(),
        }
    }
}

struct Face {
    landmarks: Option<Landmarks>,
    fitted: bool,
    closeup: bool,
    chin: Vec3,
    width: f32,
    jaw: f32,
    eye: f32,
    nose_width: f32,
    nose_length: f32,
}

// Height, centre depth, half width and half depth.
const SKULL: [[f32; 4]; 17] = [
    [0., 59., 18., 22.],
    [6., 52., 32., 42.],
    [17., 34., 48., 64.],
    [30., 14., 61., 83.],
    [50., 1., 70., 97.],
    [70., -1., 74., 100.],
    [94., -4., 80., 104.],
    [108., -7., 83., 106.],
    [123., -9., 83., 107.],
    [140., -7., 84., 108.],
    [160., -6., 88., 108.],
    [180., -7., 90., 106.],
    [202., -9., 86., 96.],
    [225., -12., 74., 78.],
    [242., -12., 55., 57.],
    [252., -12., 32., 33.],
    [255., -12., 12., 13.],
];

impl Face {
    fn pt(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.chin + Vec3::new(x * self.width, y, z) * 0.001
    }

    fn radius(&self, y: f32, rx: f32) -> f32 {
        if let Some(l) = self.landmarks {
            // Separate the breadth at the jaw angle from the taper of
            // the chin. The upper boundary is continuous at the temples.
            let bell = |center: f32, width: f32| (-((y - center) / width).powi(2)).exp();
            let jaw = self.jaw * bell(46., 30.);
            let chin = (0.061 * l.chin - 0.068 * l.frame) * bell(16., 18.);
            let cheek = (0.018 * l.cheekbone + 0.015 * l.frame) * bell(99., 19.);
            return rx * (1. + jaw + chin + cheek);
        }
        rx * (1.0 + self.jaw * (1.0 - y / 96.0).max(0.0))
    }

    // Cubic interpolation with shared tangents keeps the light continuous
    // across the jaw, cheeks and forehead. Each horizontal section still
    // interpolates its exact prescribed dimensions.
    fn section(&self, y: f32) -> [f32; 3] {
        let i = SKULL
            .partition_point(|r| r[0] < y)
            .clamp(1, SKULL.len() - 1);
        let [a, b, c, d] =
            [i.saturating_sub(2), i - 1, i, (i + 1).min(SKULL.len() - 1)].map(|k| SKULL[k]);
        let h = c[0] - b[0];
        let t = ((y - b[0]) / h).clamp(0., 1.);
        let v = 1. - t;
        [1, 2, 3].map(|k| {
            let m0 = h * (c[k] - a[k]) / (c[0] - a[0]);
            let m1 = h * (d[k] - b[k]) / (d[0] - b[0]);
            b[k] * v * v * (1. + 2. * t) + c[k] * t * t * (1. + 2. * v) + t * v * (v * m0 - t * m1)
        })
    }

    // The contour is one continuous skin surface. Project the cheeks, nose
    // and mouth forward from it, and hollow the orbits and nasolabial folds.
    // Use the same field to fit the eyelids, brows and lips during posing.
    fn relief(&self, x: f32, y: f32) -> f32 {
        let a = x.abs();
        let side = x.signum();
        let g = |u: f32, v: f32| (-(u * u + v * v)).exp();
        let bump = |cx: f32, cy: f32, rx: f32, ry: f32| g((a - cx) / rx, (y - cy) / ry);
        let arch = 138. + 0.68 * side + 2.2 * g((a - 42.) / 16., 0.);
        let ridge = 3.6 * bump(31., arch, 29., 10.) + 3.1 * bump(9., 136., 14., 14.);
        let orbit = -6.9 * bump(self.eye, 124. + 0.4 * side, 22., 13.)
            - 1.9 * bump(23., 115., 11., 12.)
            - 0.7 * bump(35., 108. + (a - self.eye) * 0.19, 15., 4.);
        // A shallow fat pad follows the cheekbone toward the ear. The plane
        // below it grades into the masseter before reaching the jaw angle.
        let cheek = 3.6 * bump(54., 99. + 0.45 * (a - 54.) + side, 21., 22.)
            + 2.1 * bump(29., 91., 24., 20.)
            - 1.7 * bump(53., 64., 19., 23.)
            + 1.5 * bump(63., 49., 12., 19.)
            - 2.9 * bump(71., 136., 15., 24.);
        let line = 18.8 + (83. - y) * 0.52 - 0.0045 * (83. - y).powi(2);
        let folds = -1.08 * bump(line, 69., 3.8, 17.) + 1.1 * bump(line + 6., 70., 9., 24.)
            - 1.3 * bump(27., 50., 4.3, 5.);
        let chin = 3.2 * bump(0., 17., 24., 13.)
            - 2.3 * bump(0., 37., 21., 5.5)
            - 0.7 * bump(0., 15., 4., 7.);
        let muzzle = 5.1 * bump(0., 59., 27., 17.) + 2.1 * bump(0., 46., 24., 11.);
        let philtrum =
            0.95 * bump(4.7 + (66. - y) * 0.12, 65., 2.6, 8.) - 0.96 * bump(0., 65., 3.7, 8.5);
        let nx = (x + 0.78 * g(0., (y - 89.) / 22.)) / self.nose_width;
        let bridge = g(nx / (10.8 + (y - 110.).max(0.) * 0.11), (y - 103.) / 28.) * 16.4;
        let tip =
            g((nx.abs() - 2.1) / 9.1, (y - 88.1) / 9.9) * 13.2 + g(nx / 5.8, (y - 80.) / 6.9) * 6.0;
        let wing = g((nx.abs() - 12.9) / 6.4, (y - 83.) / 7.1) * 10.7
            - g((nx.abs() - 18.7) / 2.8, (y - 82.) / 8.) * 1.7;
        let opening = g(
            (nx.abs() - 9.5) / 4.1,
            (y - 79. - (nx.abs() - 9.) * 0.29) / 1.75,
        );
        let septum = g(nx / 3.6, (y - 77.) / 4.2) * 4.2;
        // The cheek rises into the lower lid. A wider, softer plane over
        // the dental arch turns inward at the corners of the mouth.
        let tissue = if self.fitted {
            1.65 * bump(40., 104. + side + (a - 40.) * 0.22, 23., 13.)
                - 0.92 * bump(27., 107. - (a - 27.) * 0.44, 15., 4.1)
                + 1.32 * bump(49., 83., 20., 24.)
                - 1.12 * bump(54., 66. + 1.5 * side, 15., 22.)
                + 1.37 * bump(59., 47., 15., 18.)
                + 1.96 * bump(19., 50., 21., 14.)
                + 1.12 * bump(0., 44., 22., 8.)
                - 1.36 * bump(27., 48. + side * 0.65, 5., 4.8)
                - 0.64 * bump(21., 37., 6., 11.)
                + 1.58 * bump(0., 27., 21., 10.)
                - 0.86 * bump(0., 9., 20., 7.)
                + 1.25 * bump(13., 81., 9., 5.)
                + 0.89 * bump(9., 89., 7., 10.)
                - 0.52 * bump(0., 97., 7., 10.)
                - 0.49 * folds
                - 0.24 * philtrum
        } else {
            0.
        };
        let tissue = if self.closeup && y < 168. {
            tissue + self.lower_face(x, y, nx) + self.cheek_planes(x, y)
        } else {
            tissue
        };
        let tissue = if let Some(l) = self.landmarks {
            // The brow ridge fades into the forehead. Fill the lower
            // orbital rim and cheek separately from the hollow below it.
            let ridge = (1.45 * l.brow - 2.25 * l.frame) * bump(25., 138., 30., 13.);
            let malar = (1.55 * l.cheekbone + 1.32 * l.frame)
                * bump(44., 99. + (a - 44.) * 0.32, 21., 16.);
            let buccal = (5.6 * l.fullness + 0.94 * l.frame) * bump(41., 74., 24., 23.);
            let muscle = (2.8 * l.masseter - 0.80 * l.frame) * bump(57., 51., 16., 19.);
            let chin = (2.4 * l.chin - 2.3 * l.frame) * bump(0., 19., 20., 13.);
            tissue + ridge + malar + buccal + muscle + chin
        } else {
            tissue
        };
        tissue
            + ridge
            + orbit
            + cheek
            + folds
            + chin
            + muzzle
            + philtrum
            + self.nose_length * (bridge + tip + wing + septum - 4.6 * opening)
    }

    // Anatomy around the oral fissure and the nasal base. Keep this in the
    // skin depth field so the lips, nostril lining and face deform together.
    fn lower_face(&self, x: f32, y: f32, nx: f32) -> f32 {
        let side = x.signum();
        let a = x.abs();
        let g = |u: f32, v: f32| (-(u * u + v * v)).exp();
        let pad = |cx: f32, cy: f32, rx: f32, ry: f32| g((a - cx) / rx, (y - cy) / ry);
        let ala = nx.abs();
        // The alar groove hooks under each wing. The sill is shallower
        // medially where the nostril turns towards the columella.
        let groove = 18.7 - 0.067 * (y - 83.1).powi(2);
        let rim = 79. + (ala - 9.) * 0.29;
        let nares = 1.85 * g((ala - 14.6) / 4.8, (y - 81.9 - 0.31 * side) / 5.6)
            - 1.42 * g((ala - groove) / 2.0, (y - 83.7) / 7.6)
            + 0.84 * g((ala - 10.) / 4.6, (y - rim - 2.2) / 1.85)
            - 1.5 * g((ala - 11.8) / 5.4, (y - rim + 3.3) / 1.55)
            + 1.72 * g(nx / 3.8, (y - 76.2) / 4.3)
            - 1.2 * g(nx / 4.8, (y - 72.4) / 2.)
            + 1.56 * g(nx / 9.4, (y - 86.3) / 6.8);
        // The pad over the canine root flattens towards the mouth. Carry
        // the fold into the cheek without carving a channel to the chin.
        let line = 18.9 + 0.67 * (81. - y) - 0.0074 * (81. - y).powi(2) + 0.35 * side;
        let fold = -1.2 * pad(line, 69., 2.9, 15.)
            + 1.62 * pad(line + 6.4, 70. + side, 9., 19.)
            + 1.38 * pad(40., 89. + side, 20., 17.)
            - 1.37 * pad(48., 67., 15., 18.);
        let columns = 4.1 + 0.17 * (69. - y);
        let lips = 1.05 * pad(columns, 64.2, 2.4, 6.8) - 0.64 * pad(0., 65., 3.6, 7.1)
            + 1.14 * pad(9., 57., 13.2, 5.5)
            + 0.76 * pad(17., 47. - side, 8., 7.)
            - 0.64 * pad(26.7, 48.9 + 0.6 * side, 4.9, 3.7)
            + 0.53 * pad(29.3, 44.8 + side, 6.5, 5.8)
            + 0.45 * pad(11., 42., 13.9, 5.7)
            - 0.43 * pad(1., 36.6, 15., 4.7);
        // The paired domes of the tip project in front of the wings. The
        // soft triangles turn back into the nostril rims, leaving the
        // lower edge of the septum distinct from the upper lip.
        let tip = 1.72 * pad(4.1, 84.8 + side * 0.28, 5.4, 5.4)
            - 1.12 * pad(9.7, 85.1, 3.1, 5.1)
            - 0.96 * pad(1.1, 94.5, 8.8, 5.3)
            + 1.26 * pad(13.9, 82.8, 4.6, 4.7)
            - 1.25 * pad(1.7, 77., 5.4, 2.8);
        let mentalis = 1.82 * pad(9., 20. + side, 15., 10.) - 0.60 * pad(0., 17., 3.5, 7.)
            + 1.52 * pad(15., 29., 12., 9.)
            - 0.71 * pad(10., 37., 15., 4.);
        self.nose_length * (nares + tip) + fold + lips + mentalis
    }

    // Resting pads and bony landmarks in the same field as the lid and
    // lip attachments. The malar eminence rises towards the zygomatic arch.
    fn cheek_planes(&self, x: f32, y: f32) -> f32 {
        let a = x.abs();
        let side = x.signum();
        let pad = |cx: f32, cy: f32, rx: f32, ry: f32| {
            (-((a - cx) / rx).powi(2) - ((y - cy) / ry).powi(2)).exp()
        };
        let cheek = 1.62 * pad(49., 96. + 0.24 * (a - 43.) + side, 22., 16.)
            + 1.27 * pad(32., 87. + side, 12., 17.)
            - 1.10 * pad(48. + side, 69. + 0.28 * (a - 44.), 15., 17.)
            + 1.07 * pad(58., 60. - 1.4 * side, 9., 19.);
        // Fade the tear trough into the cheek below the inner eye. Keep
        // the central opening fixed relative to the eyeball pivot.
        let orbit = -0.91 * pad(25., 110. - 0.51 * (a - 23.), 12., 3.9)
            + 0.74 * pad(18., 116., 6., 10.)
            - 1.34 * pad(56., 123., 11.2, 9.6)
            + 1.72 * pad(26., 137. + side, 21., 7.7)
            + 1.28 * pad(10., 136., 9., 9.)
            - 1.52 * pad(0., 126., 9., 6.5);
        cheek + orbit
    }

    fn depth(&self, x: f32, y: f32) -> f32 {
        let [z, w, d] = self.section(y);
        let u = (x / self.radius(y, w)).clamp(-1., 1.);
        let cs = (1. - u * u).sqrt();
        z + d * cs * (1. + u * u * 0.18) + self.relief(x, y) * (cs * 2.5).min(1.)
    }

    fn front(&self, x: f32, y: f32, relief: f32) -> Vec3 {
        self.pt(x, y, self.depth(x, y) + relief)
    }
}

// A continuous parametric surface. The first parameter travels left to right,
// the second from bottom to top, so the normals point towards the viewer.
fn surface(m: &mut Mesh, nx: u32, ny: u32, point: impl Fn(f32, f32) -> (Vec3, Paint)) {
    patch(m, nx, ny, None, point)
}

fn patch(
    m: &mut Mesh,
    nx: u32,
    ny: u32,
    mut rim: Option<(&mut Rim, bool)>,
    point: impl Fn(f32, f32) -> (Vec3, Paint),
) {
    // Weld the meridian and the poles of a closed section. A shared normal
    // keeps the light continuous over the centre of the forehead.
    let mut last = vec![0u32; nx as usize + 1];
    let mut row = last.clone();
    for j in 0..=ny {
        for i in 0..=nx as usize {
            let (p, paint) = point(i as f32 / nx as f32, j as f32 / ny as f32);
            let coincides = |k: u32| p.distance_squared(m.points[k as usize].p) < 1e-12;
            row[i] = if let Some((rim, false)) = rim.as_ref()
                && (i == 0 || i == nx as usize)
            {
                rim.corner(ny - j, i != 0)
            } else if i > 0 && coincides(row[0]) {
                row[0]
            } else if j > 0 && coincides(last[i]) {
                last[i]
            } else {
                let index = m.points.len() as u32;
                m.point(p, paint);
                index
            };
            if i > 0 && j > 0 {
                let (a, b, c, d) = (last[i - 1], last[i], row[i - 1], row[i]);
                if a != b && a != c {
                    m.indices.extend([a, b, c]);
                }
                if b != d && c != d {
                    m.indices.extend([b, d, c]);
                }
            }
        }
        if let Some((rim, top)) = &mut rim {
            rim.observe(*top, &row, j == if *top { ny } else { 0 });
        }
        std::mem::swap(&mut row, &mut last);
    }
}

// Relax soft tissue over the mandibular edge along each meridian. Integrate
// by actual row spacing because the throat is sampled more sparsely than
// the lips. Keep the vertical landmarks and anterior mouth surface fixed.
fn soften_jaw(points: &mut [super::Point], sides: usize) {
    let rows = points
        .chunks_exact(sides)
        .take_while(|row| row[0].p.y < 1.638)
        .count();
    let rest: Vec<_> = points[..rows * sides].iter().map(|v| v.p).collect();
    let heights: Vec<_> = rest.chunks_exact(sides).map(|row| row[0].y).collect();
    let mut profile = vec![Vec3::ZERO; sides];
    for (row, &h) in heights.iter().enumerate() {
        let fade = ((1.618 - h) / 0.045).clamp(0., 1.) * ((h - 1.487) / 0.039).clamp(0., 1.);
        if fade == 0. {
            continue;
        }
        let mut total = 0.;
        profile.fill(Vec3::ZERO);
        for (k, &y) in heights.iter().enumerate() {
            let delta = (y - h) / 0.009;
            if delta.abs() > 4. {
                continue;
            }
            let lo = k.saturating_sub(1);
            let hi = (k + 1).min(rows - 1);
            let area = (heights[hi] - heights[lo]) / (hi - lo) as f32;
            let weight = area * (-0.5 * delta * delta).exp();
            total += weight;
            for (i, sum) in profile.iter_mut().enumerate() {
                *sum += weight * rest[k * sides + i];
            }
        }
        for (i, sum) in profile.iter().enumerate() {
            let p = &mut points[row * sides + i].p;
            let amount = 0.89 * fade * ((0.121 - p.z) / 0.041).clamp(0., 1.);
            *p = p.lerp(*sum / total, amount);
            p.y = h;
        }
    }
}

// Bind space in millimetres. Keep the eyes, lips, tooth rows and their pivots
// fixed. Apply the outer envelope to ears and hair as well as the skin.
fn sculpt(p: Vec3, f: &Face, skin: bool, female: bool) -> Vec3 {
    let ramp = |a: f32, b: f32, x: f32| {
        let u = ((x - a) / (b - a)).clamp(0., 1.);
        u * u * (3. - 2. * u)
    };
    let bell = |x: f32, center: f32, width: f32| (-((x - center) / width).powi(2)).exp();
    let Vec3 { mut x, y: h, mut z } = p * 1000.;
    let a = x.abs();
    let side = x.signum();
    let height = ramp(1514., 1586., h);
    let outer = ramp(45., 79., a) * height;
    let mut y = h + 6.5 * ramp(1494., 1536., h) * (1. - ramp(1536., 1576., h)) * ramp(-15., 95., z);
    let crest = ramp(1681., 1790., h);
    y -= 12.5 * crest + 4. * ramp(1765., 1808., h);
    x *= 1. - 0.071 * outer - 0.008 * ramp(90., 102., a) * height;
    z += 5.5 * height * (1. - ramp(-96., -24., z));
    if h > 1630. {
        // Bring the broadest point down behind the ears. The parietals turn
        // inward above the temporal lines and the occiput bulges below them.
        let lateral = ramp(35., 78., a);
        let rear = 1. - ramp(-83., -2., z);
        x += side
            * lateral
            * (2.3 * bell(h, 1665., 30.) - 3.4 * bell(h, 1722., 40.))
            * ramp(1630., 1660., h);
        z -= rear * ramp(1630., 1660., h) * 4.8 * bell(h, 1680., 39.);
        if !skin {
            let r2 = (x / (83. * f.width)).powi(2) + ((z - 8.) / 108.).powi(2);
            y -= 5. * ramp(1690., 1750., h) * r2.min(1.);
        }
    }
    if skin && h < 1648. {
        let u = ramp(1439., 1490., h) * (1. - ramp(1562., 1610., h));
        let radial = (x * x + z * z).sqrt().max(1.);
        let front = z / radial;
        let theta = front.clamp(-1., 1.).acos();
        // The two heads of the sternocleidomastoid converge as they travel
        // up and back from the manubrium and medial clavicle to the mastoid.
        let t = ((h - 1465.) / 126.).clamp(0., 1.);
        let tendon = 0.28 + 1.35 * t + 0.034 * side;
        let scm = 3.8 * bell(theta, tendon, 0.14 + t * 0.09)
            + 2.1 * bell(theta, tendon + 0.35 * (1. - t), 0.19)
            - 1.5 * bell(theta, tendon - 0.24, 0.14);
        let trap = 5.2 * bell(h, 1478., 26.) * bell(theta, 2.05, 0.58);
        let recess = 6.8 * bell(h, 1534., 30.) * bell(theta, 1.3, 0.74);
        let nape = 4. * bell(h, 1551., 36.) * bell(theta, 2.93, 0.63);
        let relief = u * (0.62 * scm + 0.74 * trap - 0.72 * recess - nape);
        x += x / radial * relief;
        z += front * relief;
        // Submental plane, thyroid cartilage and the soft groove between
        // the larynx and the sternal head. Leave the chin apex stationary.
        let throat = 1. - ramp(73., 98., z);
        let cartilage = if let Some(l) = f.landmarks {
            0.68 - 0.32 * l.frame
        } else if female {
            0.36
        } else {
            1.
        };
        z += u
            * throat
            * (3.1 * bell(h, 1507., 11.) * bell(a, 0., 11.) * cartilage
                - 1.4 * bell(h, 1513., 23.) * bell(a, 14., 7.)
                - 3.6 * bell(h, 1528., 13.))
            * ramp(0., 0.86, front);
        // The mandibular border sweeps up to the gonion under each ear.
        // A shallow hollow sits immediately beneath the masseter.
        let cheek = ramp(1525., 1552., h) * (1. - ramp(1610., 1648., h));
        let border = 1545. + 24. * (1. - front) + side * 0.85;
        let edge = (4.1 * bell(h, border + 6., 14.) - 2.8 * bell(h, border - 9., 10.))
            * ramp(-0.35, 0.18, front)
            * (1. - ramp(0.82, 1., front));
        let muscle = 1.7 * bell(z, 29., 24.) * bell(h, 1592., 27.)
            - 2.0 * bell(z, 67., 19.) * bell(h, 1609., 22.);
        let taper = 3.5 * bell(h, 1567., 25.) * ramp(30., 59., a);
        let taper = if let Some(l) = f.landmarks {
            taper * (1. + 0.40 * l.frame - 0.61 * l.fullness)
        } else {
            taper
        };
        x += side * ramp(18., 49., a) * cheek * (edge * 0.24 + muscle - taper);
        // Fill the plane between the mental eminence and the body of the
        // mandible. Its breadth falls away before the corner of the mouth.
        let chin = bell(h, 1550., 13.) * bell(a, 26., 14.) * ramp(55., 96., z);
        z += front * cheek * edge * 0.63 + 3.8 * chin;
    }
    if f.closeup && skin {
        // The side of the jaw turns inward below the masseter. A softer
        // change of width continues the chin into the submental plane.
        let lateral = ramp(28., 68., a);
        let jowl = bell(h, 1552. + side * 1.2, 17.) * ramp(-17., 40., z);
        let angle = bell(h, 1578. + side * 1.6, 19.) * bell(z, 37., 32.);
        let arch = bell(h, 1637., 18.) * bell(z, 69., 29.);
        let temple = bell(h, 1666., 21.) * bell(z, 67., 29.);
        let buccal = bell(h, 1602. - side, 16.) * bell(z, 79., 28.);
        x += side
            * lateral
            * (1.67 * angle - 4.7 * jowl + 0.95 * arch - 2.35 * temple - 1.23 * buccal);
        // The septum descends below the wings in front of the philtrum.
        // Deform the nostril lining and bridge in the same coordinates.
        let underside = bell(h, 1617., 12.) * ramp(102., 126., z);
        y -= underside * (1.35 * bell(a, 0., 16.) + 1.1 * bell(a, 0., 6.));
        x += side * underside * ramp(3., 14., a) * bell(a, 14., 8.) * 0.74;
        let pad = ramp(69., 110., z) * bell(h, 1550., 15.);
        y -= pad * (2.67 - 1.67 * ramp(8., 43., a));
        z += pad * (1.8 - 3.1 * ramp(17., 39., a));
    }
    Vec3::new(x, y, z) * 0.001
}

fn face_shape(s: &Shape) -> Face {
    let variant = s.index / 2;
    let landmarks = s.build.map(|build| Landmarks::new(s.index, build));
    let mut face = Face {
        landmarks,
        fitted: s.body.is_some(),
        closeup: s.closeup && s.detail <= 1,
        chin: s.chin,
        width: [1., 0.96, 1.045, 0.98, 1.025][variant % 5],
        jaw: if s.female {
            -0.13
        } else {
            [0., -0.07, 0.06, -0.01][variant % 4]
        },
        eye: [34., 32.5, 35.5, 33.][variant % 4],
        nose_width: [1.0, 0.94, 0.86, 1.08][variant % 4],
        nose_length: if s.female { 0.87 } else { 1.0 },
    };
    if let Some(l) = landmarks {
        let jaw = [0., -0.07, 0.06, -0.01][s.index % 4];
        face.jaw = jaw - 0.083 * l.frame + 0.069 * l.fullness + 0.028 * l.masseter;
        face.nose_length = 0.96 - 0.082 * l.frame + 0.068 * l.nose;
        face.nose_width = [1.0, 0.94, 0.86, 1.08][(s.index * 3 + s.index / 4) % 4]
            - 0.033 * l.frame;
    }
    face
}

pub(super) fn build(m: &mut Mesh, s: &Shape) {
    let variant = s.index / 2;
    let f = face_shape(s);
    m.joint(s.head);
    m.part("head");
    let (sides, rows) = [(156, 104), (68, 44), (28, 20), (12, 10)][s.detail];
    let cap_rows = if s.sculpt { [16, 6, 2, 0][s.detail] } else { 0 };
    let rows_below = (rows * 4) / 5;
    // More rings around the eyes and philtrum, more vertices at the
    // facial midline. A single periodic grid includes the sides and back.
    let base = m.points.len();
    let joined = s.closeup && s.detail == 0;
    let extra = if s.sculpt {
        [25, 17, 7, 4][s.detail]
    } else if f.fitted {
        [9, 9, 6, 4][s.detail]
    } else {
        0
    };
    surface(m, sides, rows + extra + cap_rows, |u, v| {
        let angle = u * TAU;
        let (sn, cs) = (angle - 0.56 * angle.sin() - 0.09 * (2. * angle).sin()).sin_cos();
        let v = if let Some(body) = s.body {
            let ring = (v * (rows + extra + cap_rows) as f32).round() as u32;
            if ring < extra {
                let row = (8 * ring / (extra - 1)) as usize;
                if s.sculpt {
                    let k = row.min(7);
                    let t = ring as f32 * 8. / (extra - 1) as f32 - k as f32;
                    let sample = |i| body.neck(s.female, i, sn, cs);
                    let a = sample(k);
                    let b = sample(k + 1);
                    let m0 = (b - sample(k.saturating_sub(1))) * 0.5;
                    let m1 = (sample((k + 2).min(8)) - a) * 0.5;
                    let p =
                        a.lerp(b, t * t * (3. - 2. * t)) + (m0 * (1. - t) - m1 * t) * t * (1. - t);
                    return (p, Paint::Skin(0.96));
                }
                return (body.neck(s.female, row, sn, cs), Paint::Skin(0.96));
            }
            if cap_rows != 0 && ring - extra > rows_below {
                let start = rows_below as f32 / rows as f32;
                let t = (ring - extra - rows_below) as f32 / (rows + cap_rows - rows_below) as f32;
                start + (1. - start) * t
            } else {
                (ring - extra) as f32 / rows as f32
            }
        } else {
            v
        };
        let y = if v < 0.2 {
            v * 250.
        } else if v < 0.8 {
            50. + (v - 0.2) * 165.
        } else {
            149. + (v - 0.8) * 530.
        };
        let [z, w, d] = f.section(y);
        let x = sn * f.radius(y, w);
        let depth = if cs > 0. { f.depth(x, y) } else { z + d * cs };
        // Sink the underlying face inside the closed lips. Their rolled
        // margins and recessed oral lining cover the opening during speech.
        let depth = if !joined && f.fitted && s.detail <= 1 && cs > 0. && y < 62. && y > 37. {
            let u = x / lip_width(s);
            let aperture = (1. - u * u).max(0.);
            let distance = (y - lip_line(s, u)).abs() / (5.6 * aperture + 0.2);
            depth - 7.8 * aperture * (1. - distance * distance).max(0.).powi(2)
        } else {
            depth
        };
        let p = if let Some(body) = s.body.filter(|_| y < 60.) {
            // A continuous cross section from throat to mandibular angle.
            // The chin projects sooner than the sides of the jaw. The back
            // stays broad below the occiput, including when the head turns.
            let root = body.neck(s.female, 8, sn, cs);
            let t = y / 60.;
            let [cz, w, d] = f.section(60.);
            let back = f.pt(sn * f.radius(60., w), 60., cz + cs * d);
            let [c1, _, d1] = f.section(61.);
            let slope = 0.060 * (c1 - cz + cs * (d1 - d));
            let mut p = root.lerp(back, t * (0.52 + 0.48 * t));
            // Match the tangent where the rear cross section meets the skull.
            p.z += t * t * (t - 1.) * (slope - 1.48 * (back.z - root.z));
            let reach = (1. - cs).max(0.);
            let jaw = (y / (30. + 30. * reach.min(1.))).min(1.);
            let face = f.pt(x, y, depth);
            let edge = ((cs + 0.08) * 1.9).clamp(0., 1.);
            let edge = edge * edge * (3. - 2. * edge);
            let turn = jaw * jaw * (3. - 2. * jaw);
            p.x += (face.x - p.x) * turn;
            let lateral = p.z;
            p.z += (face.z - p.z) * turn * edge;
            let tip = f.chin.z + 0.001 * f.depth(0., y);
            let projection = tip - body.neck(s.female, 8, 0., 1.).z;
            p.z += cs.max(0.).powi(4) * (1. - turn) * (projection - (lateral - root.z));
            // The lower mandibular border rises from the chin toward the ear.
            let angle = 29. - 24. * cs + 0.85 * sn;
            let angle = if let Some(l) = f.landmarks {
                angle + (4.6 * l.frame + 2.1 * l.chin) * reach.min(1.)
            } else {
                angle
            };
            let band = ((cs + 0.44) * 2.6).clamp(0., 1.) * (1. - t.powi(4)).powi(2);
            let edge = |dy: f32| (-((y - angle - dy) / 8.5).powi(2)).exp();
            let contour = (0.0038 * edge(4.) - 0.0026 * edge(-6.)) * band * (y / 9.).min(1.);
            let contour = if let Some(l) = f.landmarks {
                contour * (1. - 0.19 * l.frame - 0.52 * l.fullness)
            } else {
                contour
            };
            p.x += sn * contour;
            p.z += cs * contour * (1. - cs.max(0.).powi(4));
            p.y = f.chin.y + 0.001 * y;
            p
        } else if v == 0. || v == 1. {
            f.pt(0., y, z)
        } else {
            f.pt(x, y, depth)
        };
        // Even angular spacing near the pole avoids a fan of long triangles.
        // Blend from the brow and temporal ridge into the parietal and
        // occipital arcs. Their fore/aft radii differ at the equator.
        if s.sculpt && y >= 149. {
            let t = ((y - 149.) / 106.).clamp(0., 1.);
            let (up, r) = (FRAC_PI_2 * t * (0.80 + 0.20 * t)).sin_cos();
            let depth = 106. + 5. * cs + 10. * sn * sn * cs.max(0.);
            let crown = Vec3::new(
                82. * f.width * r * sn * (1. - 0.04 * cs + 0.006 * sn),
                1684. + 91. * up + 0.75 * sn * r * up,
                8. + r * (2. + depth * cs),
            ) * 0.001;
            let w = (t / 0.43).min(1.);
            let q = sculpt(p, &f, true, s.female).lerp(crown, w * w * (3. - 2. * w));
            return (q, Paint::Skin(1.));
        }
        let shadow = if cs > 0. {
            let socket = ((x.abs() - f.eye) / 23.).powi(2) + ((y - 126.) / 13.).powi(2);
            let chin = ((y - 37.) / 5.).powi(2) + (x / 25.).powi(2);
            0.09 * (-socket).exp() + 0.048 * (-chin).exp()
        } else {
            0.
        };
        (p, Paint::Skin(0.935 + (y / 45.).min(1.) * 0.065 - shadow))
    });
    if f.fitted {
        soften_jaw(&mut m.points[base..], sides as usize);
    }
    for point in &mut m.points[base..] {
        let q = (point.p - s.chin) * 1000.;
        if f.fitted {
            let h = point.p.y;
            if h < s.chin.y {
                point.part = "neck".into();
                let flap = ((point.p.z - 0.067) / 0.021).clamp(0., 1.);
                point.w = if flap > 0. {
                    (5, 6, flap * 0.82)
                } else if h < 1.493 {
                    (3, 4, ((h - 1.429) / 0.064).clamp(0., 1.))
                } else {
                    (
                        4,
                        5,
                        ((h - 1.493) / 0.088 + 0.45 * ((point.p.z - 0.04) / 0.027).clamp(0., 1.))
                            .min(1.),
                    )
                };
            } else if point.p.z <= 0.045 {
                point.w = (
                    4,
                    5,
                    ((h - 1.493) / 0.088 + 0.45 * ((point.p.z - 0.01) / 0.035).clamp(0., 1.))
                        .min(1.),
                );
            }
        }
        if (65.0..144.0).contains(&q.y) && q.z > 70.0 && q.x.abs() < 26.0 {
            point.part = "nose".into();
        }
    }
    if s.detail <= 2 {
        let [left, right, mut lips] = if joined {
            topology::cut(m, base, sides, extra)
        } else {
            Default::default()
        };
        for (side, name, mut rim) in [(1.0, "L", left), (-1.0, "R", right)] {
            m.joint(s.head);
            m.part(&format!("ear.{name}"));
            if f.closeup {
                pinna(m, &f, side, s.index);
            } else {
                ear(m, &f, side);
            }
            eye(m, s, &f, side, name, &mut rim);
            rim.attach(m, &f, side);
        }
        nose_and_mouth(m, s, &f, &mut lips);
        lips.attach(m, &f, 0.);
    }
    m.joint(s.head);
    let hair = m.points.len();
    hairstyle(m, s, &f, variant);
    if s.sculpt {
        for (i, point) in m.points[base..].iter_mut().enumerate() {
            if point.part != "head" || point.p.y < 1.684 {
                point.p = sculpt(point.p, &f, base + i < hair, s.female);
                if f.closeup && point.part == "head" && point.p.x.abs() > 0.055 {
                    // Recess the temporal skin beneath the auditory canal,
                    // leaving the pinna, helix and their attachment intact.
                    let p = &mut point.p;
                    let dy = (p.y - 1.637) / 0.010;
                    let dz = (p.z - 0.024) / 0.009;
                    p.x -= p.x.signum() * 0.0038 * (-dy * dy - dz * dz).exp();
                }
            }
        }
    }
}

// A continuous cartilage shell. In its local frame a increases towards
// the back of the head, b towards the crown, and z out of the concha.
// Matching front and rear grids keep the seam behind the helix.
fn pinna(m: &mut Mesh, f: &Face, side: f32, index: usize) {
    let length = [0.15, -0.74, 0.86, -0.34, 1., -0.65, 0.43][index % 7];
    let flare = [0.52, -0.46, 0.19, 0.78, -0.92][index % 5];
    let lobule = [0.12, 0.86, -0.68, 0.48, -0.35, 0.65][index % 6];
    let height = 31.4 + 2.65 * length + 0.28 * side;
    let width = 16.6 + 0.82 * flare + 0.51 * length;
    let origin = f.pt(
        side * (85.1 + 0.54 * flare),
        106.7 + 1.67 * lobule + side * (0.67 + 0.45 * length),
        -1.4 + 2.1 * length + 0.54 * side,
    );
    let tilt = 0.942 - 0.077 * flare + 0.017 * side;
    let rotation = Quat::from_rotation_z(-side * (0.114 + 0.024 * length))
        * Quat::from_rotation_y(side * tilt);
    let (n, k) = [(64, 56), (24, 16)][m.detail];
    surface(m, n, k, |u, v| {
        let (sx, sy) = (u * TAU).sin_cos();
        let (r, z) = (v * TAU * 0.5).sin_cos();
        let a = side * sx * r;
        let b = sy * r;
        let bell = |t: f32| (-t * t).exp();
        let pad = |x: f32, y: f32, w: f32, h: f32| bell((a - x) / w) * bell((b - y) / h);
        let ramp = |t: f32| {
            let t = t.clamp(0., 1.);
            t * t * (3. - 2. * t)
        };

        // A broader upper third, then a break in the descending rim
        // above a rounded, fleshy lobe. Vary how far the free edge
        // hangs below the attachment and how far it tips forward.
        let lobe = bell((b + 0.78) / 0.22);
        let breadth = width + 2.3 * b + 1.22 * bell((b - 0.54) / 0.33)
            - 1.32 * bell((b + 0.51) / 0.17)
            + (2.38 + 1.17 * lobule) * lobe;
        let root = pad(-0.73, -0.27, 0.32, 0.55);
        let x =
            a * breadth + (2.9 + 0.62 * side) * b + 1.14 * b * b - 1.8 * root - 0.9 * lobule * lobe;
        let y = height * b + 1.05 * a + (2.18 - 0.51 * lobule) * a * lobe - 1.14 * lobule * lobe;

        // Helix and the narrow scaphal groove. The rim descends much
        // farther posteriorly than anteriorly, where it curls into the
        // bowl as the crus of the helix.
        let wrap = ramp((b + 0.23 + 0.5 * a) / 0.33);
        let edge = 0.868 + 0.019 * a - 0.021 * b * b;
        let helix = bell((r - edge) / (0.123 + 0.016 * b)) * wrap;
        let scapha = bell((r - edge + 0.185) / 0.099) * wrap;
        let crus = pad(-0.42, 0.098 - 0.22 * a + 0.12 * a * a, 0.48, 0.072);
        let bowl = pad(-0.06, -0.094 + 0.12 * a, 0.48, 0.308);
        let cymba = pad(-0.145, 0.238 - 0.17 * a, 0.375, 0.118);
        let canal = pad(-0.286, -0.147, 0.166, 0.125);

        // The antihelix rises from the antitragus. Two crura enclose
        // the triangular fossa before tapering into the helix.
        let ridge_x = 0.445 + 0.26 * b - 1.94 * b * b;
        let stem = pad(ridge_x, -0.042, 0.178, 0.348);
        let superior = pad(0.72 - 0.98 * b, 0.454, 0.147, 0.245);
        let inferior = pad(0.018, 0.314 - 0.255 * a, 0.415, 0.087);
        let fossa = pad(-0.092, 0.494 - 0.21 * a, 0.22, 0.098);
        let tragus = pad(-0.572 + 0.34 * b, -0.105, 0.19, 0.187);
        let notch = pad(-0.302, -0.343, 0.15, 0.105);
        let antitragus = pad(0.018, -0.36 + 0.15 * a, 0.199, 0.105);
        let folds = 4.71 * helix - 1.31 * scapha
            + 3.19 * crus
            + 3.89 * stem
            + 2.89 * superior
            + 2.53 * inferior
            - 1.31 * fossa
            + 4.46 * tragus
            + 2.19 * antitragus
            - 2.13 * notch;
        let hollow = 4.65 * bowl + 3.18 * canal + 2.67 * cymba;
        let front = ramp(z / 0.375);
        // Thin the cartilage behind the bowl and carry the rear bulge
        // into the skull. The lobe has no hard cartilage line.
        let depth = z * (6.45 + 2.25 * lobe) + front * (folds - hollow)
            - ramp(-z / 0.42) * (2.08 * bowl + 0.81 * scapha)
            - 0.54 * b
            - 1.64 * root;
        let shade = 0.996
            - front
                * (0.19 * bowl
                    + 0.47 * canal
                    + 0.21 * cymba
                    + 0.17 * scapha
                    + 0.145 * notch
                    + 0.12 * fossa);
        let p = Vec3::new(side * x, y, depth);
        (origin + rotation * p * 0.001, Paint::Skin(shade))
    });
}

// A cupped pinna with one continuous rolled rim. The antihelix forks
// towards the top of the ear and gives way to a soft lobe at the bottom.
fn ear(m: &mut Mesh, f: &Face, side: f32) {
    let tilt = if f.fitted { 1.02 } else { 0.72 };
    let rotation = Quat::from_rotation_z(-0.145 * side) * Quat::from_rotation_y(side * tilt);
    let origin = f.pt(side * 85., 104. + side * 0.8, -4.);
    let (n, k) = [(40, 30), (19, 12), (10, 6)][m.detail];
    surface(m, n, k, |u, v| {
        let (sx, sy) = (u * TAU).sin_cos();
        let (r, z) = (v * TAU * 0.5).sin_cos();
        let a = sx * r * side;
        let b = sy * r;
        let radial = |t: f32| (-t * t).exp();
        let rim = radial((r - 0.86) / 0.1) * (0.5 + (b + 0.42) * 0.98).clamp(0., 1.);
        let bowl = radial((a + 0.08) / 0.44) * radial((b + 0.01) / 0.41);
        let canal = radial((a + 0.27) / 0.24) * radial((b + 0.14) / 0.17);
        let ridge = radial((a - 0.34 + 0.82 * b * b) / 0.175) * radial((b - 0.08) / 0.59);
        let fork = radial((a - 0.73 + b * 1.62) / 0.215) * radial((b - 0.43) / 0.18);
        let tragus = radial((a + 0.55) / 0.19) * radial((b + 0.19) / 0.22);
        let front = (z * 4.).clamp(0., 1.);
        let projection = front
            * (4.5 * rim + 3.3 * ridge + 2.4 * fork + 3.8 * tragus - 5.4 * bowl - 1.8 * canal);
        let p = if f.fitted {
            let notch = radial((a + 0.41) / 0.18) * radial((b + 0.40) / 0.16);
            let crus = radial((a + 0.39) / 0.39) * radial((b - 0.135 + 0.36 * a) / 0.088);
            Vec3::new(
                sx * r * (16.4 + 3.9 * b) + side * (3.3 * b - 1.65 * notch),
                31.8 * b + 0.8 * a,
                8.3 * z + projection + front * (1.6 * rim + 2. * crus - 1.55 * notch - 1.8 * canal),
            )
        } else {
            Vec3::new(sx * r * (15.1 + 2.8 * b), 30.5 * b, 7.8 * z + projection)
        };
        let shade = 0.98 - front * (0.26 * bowl + 0.38 * canal);
        (origin + rotation * p * 0.001, Paint::Skin(shade))
    });
}

// A triangular section lets short curved strands catch light from the side
// while tapering to a fine point. The three knots follow the brow or lid.
fn strand(m: &mut Mesh, root: Vec3, middle: Vec3, tip: Vec3, radius: f32, paint: Paint) {
    hair_sections(m, &[(root, 0.68), (middle, 1.), (tip, 0.12)], radius, paint);
}

fn hair_sections(m: &mut Mesh, knots: &[(Vec3, f32)], radius: f32, paint: Paint) {
    let direction = (knots[knots.len() - 1].0 - knots[0].0).normalize_or_zero();
    let across = direction.cross(Vec3::Z).normalize_or_zero();
    let normal = across.cross(direction);
    let base = m.points.len() as u32;
    for &(axis, weight) in knots {
        for j in 0..3 {
            let (sn, cs) = (TAU * j as f32 / 3.).sin_cos();
            m.point(
                axis + (across * sn + normal * cs) * (weight * radius),
                paint,
            );
        }
    }
    for segment in 0..knots.len() - 1 {
        let row = base + segment as u32 * 3;
        for i in 0..3 {
            let a = row + i;
            let b = row + (i + 1) % 3;
            m.indices.extend([a, b, a + 3, b, b + 3, a + 3]);
        }
    }
}

fn eye(m: &mut Mesh, s: &Shape, f: &Face, side: f32, name: &str, orbit: &mut Rim) {
    if s.body.is_some() {
        fitted_eye(m, s, f, side, name, orbit);
        fitted_brow(m, s, f, side, name);
        return;
    }
    let detail = s.detail;
    let n = [36, 16, 7][detail];
    let cx = side * f.eye;
    let size = if s.female { 1.04 } else { 1.0 };
    let span = 15.5 * size;
    let arc = |u: f32| (1. - u * u).max(0.).powf(0.86);
    let corner = |u: f32| 122.75 + side * (u * 1.37 + 0.26);
    let rim = |u: f32, top: bool| {
        let a = u * side;
        let h = if top {
            5.12 - 1.92 * a - 0.66 * a * a
        } else {
            -4.47 - 1.87 * a + 0.54 * a * a
        };
        corner(u) + arc(u) * h * size - 0.52 * (-((a + 0.86) / 0.105).powi(2)).exp()
    };
    // Put the sclera and iris on a common convex cap. Extending that cap
    // behind both lids lets their edges occlude the top of the iris.
    let cap = |u: f32, y: f32| {
        let z = 0.36 + arc(u) * (6.88 - 0.049 * (y - 123.55).powi(2));
        f.front(cx + u * span, y, z)
    };
    m.joint(if side > 0. { 7 } else { 8 });
    m.part(&format!("eye.{name}"));
    surface(m, n, [12, 6, 3][detail], |t, v| {
        let u = t * 2. - 1.;
        let y = rim(u, false) * (1. - v) + rim(u, true) * v;
        let shade = 1. - 0.38 * v.powi(3) - 0.16 * u.powi(2) - 0.12 * (1. - v).powi(4);
        let c = Vec3::new(0.797, 0.769, 0.725) * shade;
        let pink = Vec3::new(0.60, 0.348, 0.30);
        (
            cap(u, y),
            Paint::Solid(c.lerp(pink, (-side * u).max(0.).powi(7))),
        )
    });
    m.part(&format!("iris.{name}"));
    let iris_color = [
        Vec3::new(0.39, 0.215, 0.084),
        Vec3::new(0.25, 0.32, 0.26),
        Vec3::new(0.21, 0.13, 0.10),
        Vec3::new(0.21, 0.32, 0.40),
    ][s.index % 4];
    let iris = |x: f32, y: f32, z: f32| cap(x / span, 123.55 + y) + Vec3::Z * z * 0.001;
    let dark = Vec3::new(0.097, 0.065, 0.058);
    for (r, z, col) in [
        (6.1, 0.23, dark),
        (5.68, 0.43, iris_color),
        (2.55, 0.62, Vec3::new(0.037, 0.027, 0.029)),
    ] {
        if detail == 2 && z > 0.32 {
            break;
        }
        surface(
            m,
            [68, 16, 8][detail],
            if detail == 0 { 6 } else { 2 },
            |u, v| {
                let angle = u * TAU;
                let (sn, cs) = angle.sin_cos();
                let d = r * v;
                let grain = 0.10 * (angle * 17.).sin() + 0.07 * (angle * 9.).cos();
                let tint = 1. + grain * v - 0.16 * cs * v;
                (iris(sn * d, cs * d, z), Paint::Solid(col * tint))
            },
        );
    }
    if detail == 0 {
        m.oval(
            iris(-2.08, 1.91, 0.83),
            Vec3::new(0.00082, 0.00061, 0.00027),
            Paint::Solid(Vec3::ONE),
        );
        m.oval(
            iris(2.55, -1.32, 0.78),
            Vec3::new(0.00038, 0.00025, 0.00018),
            Paint::Solid(Vec3::splat(0.81)),
        );
    }
    m.joint(s.head);
    if detail <= 1 {
        for (top, slot) in [(true, "T"), (false, "B")] {
            m.part(&format!("eyelid.{slot}.{name}"));
            let lid = |u: f32, r: f32| {
                let a = arc(u);
                let fold = (-((r - 0.60 - 0.07 * u * side) * 8.).powi(2)).exp();
                let y = rim(u, top)
                    + a * (if top {
                        9.8 * r - 0.76
                    } else {
                        -8.85 * r + 0.30
                    });
                let edge = 6.88 - 0.049 * (rim(u, top) - 123.55).powi(2);
                let taper = 1. - r * r * (3. - 2. * r);
                let fold_depth = if top { 1.18 } else { 0.42 };
                let z = 0.45 + a * ((edge + 1.33) * taper - fold_depth * fold) - 0.64 * r;
                f.front(cx + u * (span + r * 2.55), y, z)
            };
            surface(m, n, if detail == 0 { 11 } else { 4 }, |t, v| {
                let u = t * 2. - 1.;
                let r = if top { v } else { 1. - v };
                let tone = if top {
                    0.94 - 0.19 * (-((r - 0.60 - 0.07 * u * side) * 9.).powi(2)).exp()
                } else {
                    0.97 - 0.09 * (1. - r).powi(3)
                };
                (lid(u, r), Paint::Skin(tone))
            });
            // A dark upper lash line and a narrower warm lower tear line.
            surface(m, n, 2, |t, v| {
                let u = t * 2. - 1.;
                let r = if top { 0.063 * v } else { 0.048 * (1. - v) };
                let color = if top {
                    dark
                } else {
                    Vec3::new(0.74, 0.44, 0.35)
                };
                (lid(u, r) + Vec3::Z * 0.0002, Paint::Solid(color))
            });
            if detail == 0 {
                let count = if top { 54 } else { 28 };
                let direction = if top { 1. } else { -1. };
                for i in 0..count {
                    let t = i as f32 / count as f32;
                    let jitter = (i as f32 * 3.82 + side).sin();
                    let u = side * (-0.78 + 1.77 * t + jitter * 0.009);
                    let root = lid(u, 0.041 + jitter * 0.021);
                    let len = (2.0 + 2.1 * t + 0.42 * jitter) * if top { 0.001 } else { 0.00051 };
                    let sweep = side * (0.15 + 0.83 * t + 0.19 * jitter);
                    let mid = root + Vec3::new(sweep * 0.25, direction * 0.12, 0.54) * len;
                    let tip =
                        root + Vec3::new(sweep, direction * (0.56 + 0.14 * jitter), 0.83) * len;
                    strand(
                        m,
                        root,
                        mid,
                        tip,
                        if top { 0.0001 } else { 0.000068 },
                        Paint::Hair(0.86),
                    );
                }
            }
        }
    }
    m.part(&format!("brow.{name}"));
    let brow = |u: f32, v: f32| {
        let a = u * side;
        let x = cx + 2.6 * side + u * 24.8;
        let h = (1. - a.abs().powi(4)).max(0.).sqrt()
            * (if s.female { 2.25 } else { 3.0 })
            * (1. - 0.47 * a);
        let y = 139.5 + 0.7 * side + (if s.female { 2.65 } else { 0. }) - 3.9 * a * a
            + 0.72 * a
            + 2.22 * (-((a - 0.35) * 2.4).powi(2)).exp()
            + (2. * v - 1.) * h;
        f.front(x, y, 0.48 + v * (1. - v) * 1.1)
    };
    surface(m, n, 6, |t, v| {
        let u = t * 2. - 1.;
        let shade = if detail == 0 {
            // Darken just the roots, leaving skin visible between the hairs.
            let density = (1. - u.powi(6)) * 4. * v * (1. - v);
            Paint::Skin(0.96 - 0.51 * density)
        } else {
            Paint::Hair(1.13 + 0.13 * u * side)
        };
        (brow(u, v), shade)
    });
    if detail == 0 {
        // Hairs stand up over the bridge and fan toward the temples. The
        // upper row sweeps down into the longer lower row at the arch.
        for i in 0..218 {
            let t = i as f32 / 218.;
            let j = (i as f32 * 2.41 + side).sin();
            let k = (i as f32 * 4.79 - side).cos();
            let start = -0.985 + t * 1.855 + 0.012 * k;
            let end = (start + 0.045 + 0.20 * (t * 1.8).min(1.) + 0.032 * j).min(0.998);
            let from = if i % 3 == 0 { 0.93 } else { 0.14 } + 0.16 * k;
            let to = if i % 3 == 0 { 0.45 } else { 0.95 - t * 0.47 } + 0.19 * j;
            let a = brow(side * start, from) + 0.00018 * Vec3::Z;
            let b = brow(side * end, to) + 0.00021 * Vec3::Z;
            let mid = brow(side * (start + end) * 0.5, (from + to) * 0.5 + 0.1)
                + Vec3::Z * (0.00051 + 0.00021 * j);
            let dye = [0.86, 1.23, 1., 1.37][i % 4];
            strand(m, a, mid, b, 0.000113 + 0.000021 * k, Paint::Hair(dye));
        }
    }
}

fn lid_opening(s: &Shape, f: &Face) -> f32 {
    if let Some(l) = f.landmarks {
        1.016 + 0.012 * l.frame - 0.009 * l.brow
    } else if s.female {
        1.02
    } else {
        1.
    }
}

pub(super) fn lid_height(s: &Shape) -> f32 {
    lid_opening(s, &face_shape(s))
}

fn lid_span(s: &Shape) -> f32 {
    if let Some(build) = s.build {
        return 15. + 0.15 * build.frame;
    }
    if s.female { 15.15 } else { 14.85 }
}

// Absolute bind-pose coordinates in metres for the expression controls.
pub(super) fn eye_metrics(s: &Shape) -> [f32; 3] {
    let f = face_shape(s);
    [f.eye, lid_span(s), f.eye - 0.60].map(|x| x * f.width * 0.001)
}

#[test]
fn build_shapes_keep_head_attachments_on_the_same_bind() {
    use super::{BodyStyle, Build, CharacterRecipe};

    for index in [0, 1, 12, 23] {
        let recipe = CharacterRecipe::same(index, crate::PortraitHair::Source);
        let shape = |frame, fat| {
            recipe.profile_shape(
                BodyStyle::Closeup,
                0,
                Some(Build {
                    frame,
                    fat,
                    muscle: 0.32,
                    ..Build::default()
                }),
            )
        };
        let wide = shape(-1., 0.30);
        let narrow = shape(1., 0.30);
        let full = shape(1., 1.);
        let jaw = |s: &Shape| {
            let f = face_shape(s);
            f.width * f.radius(46., f.section(46.)[1])
        };
        assert!(jaw(&wide) > jaw(&narrow));
        assert!(jaw(&full) > jaw(&narrow));
        assert_eq!(eye_metrics(&wide)[0], eye_metrics(&narrow)[0]);
        for s in [wide, narrow, full] {
            let mesh = Mesh::build(&s);
            let [center, _, iris] = eye_metrics(&s);
            let mut upper = f32::INFINITY;
            let mut lower = f32::NEG_INFINITY;
            let mut iris_z = f32::NEG_INFINITY;
            let mut white_z = f32::NEG_INFINITY;
            for v in &mesh.points {
                assert!(v.p.is_finite());
                match v.part.as_str() {
                    "lip.T" if v.p.x.abs() < 0.0005 => upper = upper.min(v.p.y),
                    "lip.B" if v.p.x.abs() < 0.0005 => lower = lower.max(v.p.y),
                    "iris.L" if (v.p.x - iris).abs() < 0.0003 => iris_z = iris_z.max(v.p.z),
                    "eye.L" if (v.p.x - center).abs() < 0.0003 => white_z = white_z.max(v.p.z),
                    _ => {}
                }
            }
            assert!((upper - lower).abs() < 0.0002);
            assert!((0.0005..0.0016).contains(&(iris_z - white_z)));
        }
    }
}

#[test]
fn closeup_lash_groom_survives_a_wardrobe_change() {
    use super::BodyStyle;

    let lashes = |style: BodyStyle, index| {
        Mesh::build(&style.shape(index, 0))
            .points
            .into_iter()
            .filter_map(|v| match v.paint {
                Paint::Hair(tone) if v.part.starts_with("eyelid.") => Some((v.p, tone)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    for index in [0, 1, 2, 5, 6] {
        let street = lashes(BodyStyle::Closeup, index);
        let training = lashes(BodyStyle::CloseupTraining, index);
        assert!(!street.is_empty());
        assert!(
            street == training,
            "lash placement and tint for head {index}"
        );
    }
}

#[test]
fn closeup_lids_frame_a_convex_eye_across_head_shapes() {
    for index in [0, 1, 2, 5, 6] {
        let s = super::BodyStyle::CloseupTraining.shape(index, 0);
        let [center, _, iris] = eye_metrics(&s);
        let mesh = Mesh::build(&s);
        for side in [-1., 1.] {
            let mut white = f32::NEG_INFINITY;
            let mut dome = f32::NEG_INFINITY;
            let mut upper = f32::INFINITY;
            let mut lower = f32::NEG_INFINITY;
            for v in &mesh.points {
                let x = side * v.p.x;
                if x <= 0. {
                    continue;
                }
                if v.part.starts_with("eye.") {
                    assert_eq!(v.w.0, s.head);
                    white = white.max(v.p.z);
                } else if v.part.starts_with("iris.") && (x - iris).abs() < 0.0003 {
                    dome = dome.max(v.p.z);
                } else if (x - center).abs() < 0.0003 && matches!(v.paint, Paint::Skin(_)) {
                    if v.part.starts_with("eyelid.T.") {
                        upper = upper.min(v.p.y);
                    } else if v.part.starts_with("eyelid.B.") {
                        lower = lower.max(v.p.y);
                    }
                }
            }
            // A bridge-shaped white can be in front of the corneal pole
            // even when the iris itself is visible from straight ahead.
            assert!((0.0005..0.0016).contains(&(dome - white)), "head {index}");
            assert!((0.009..0.011).contains(&(upper - lower)), "head {index}");
        }
    }
}

#[test]
fn closeup_lids_cover_the_globe_in_profile() {
    // Slice the projected lid and sclera triangles every 0.1 mm. From
    // the centre toward the nose there must be no view into the socket,
    // even without lashes, iris, shadows or the rest of the head.
    let (sin, cos) = 58_f32.to_radians().sin_cos();
    for index in [0, 1, 2, 5, 6] {
        let mesh = Mesh::build(&super::BodyStyle::CloseupTraining.shape(index, 0));
        for side in [-1., 1.] {
            let mut lines = vec![Vec::new(); 121];
            for tri in mesh.indices.chunks_exact(3) {
                let p = &mesh.points[tri[0] as usize];
                if p.p.x * side <= 0.
                    || !(p.part.starts_with("eyelid.") || p.part.starts_with("eye."))
                    || matches!(p.paint, Paint::Hair(_))
                {
                    continue;
                }
                let mut projected = [0, 1, 2].map(|i| {
                    let p = mesh.points[tri[i] as usize].p * 1000.;
                    ((34. - side * p.x) * cos + (p.z - 109.) * sin, p.y - 1658.)
                });
                projected.sort_by(|a, b| a.1.total_cmp(&b.1));
                let [a, b, c] = projected;
                for (i, spans) in lines.iter_mut().enumerate() {
                    let y = i as f32 * 0.1 - 6.;
                    if y < a.1 || y >= c.1 {
                        continue;
                    }
                    let cut = |p: (f32, f32), q: (f32, f32)| {
                        p.0 + (q.0 - p.0) * ((y - p.1) / (q.1 - p.1))
                    };
                    let x = cut(a, c);
                    let z = if y < b.1 { cut(a, b) } else { cut(b, c) };
                    spans.push((x.min(z), x.max(z)));
                }
            }
            for mut spans in lines {
                spans.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut end = 0_f32;
                for (lo, hi) in spans {
                    assert!(
                        lo <= end + 0.01,
                        "head {index} side {side} has a gap from {end} to {lo} mm"
                    );
                    end = end.max(hi);
                }
                assert!(end > 1., "missing medial lid on head {index} side {side}");
            }
        }
    }
}

// Anterior sclera in the local eye frame, millimetres from the chin.
// Continue the circular arc tangentially under the canthi. The medial
// conjunctiva flattens sooner against the tear lake. Return the radial
// gradient as well so split pigment swatches have continuous normals.
fn scleral_cap(x: f32, y: f32) -> (f32, f32) {
    let d = x.hypot(y);
    let foot = d.min(8.5);
    let z = (13.5_f32.powi(2) - foot * foot).sqrt();
    let run = d - foot;
    let ease = 1. + if x < 0. { 0.28 * run } else { 0. };
    let slope = foot / z;
    (78. + z - slope * run / ease, slope / (ease * ease))
}

// The lid, exposed sclera and iris share a convex surface. In the centre
// the cornea faces forward. At the canthi it follows the orbit into skin.
fn fitted_eye(m: &mut Mesh, s: &Shape, f: &Face, side: f32, name: &str, orbit: &mut Rim) {
    let detail = s.detail;
    let n = [52, 20, 8][detail];
    let joined = orbit.joined();
    let cx = side * f.eye;
    let span = lid_span(s);
    let opening = lid_opening(s, f);
    // A fuller upper lid has a shorter exposed pretarsal plate. Match
    // the dimensions used by the exported head to place its fold.
    let fullness = 13. * (f.width - 1.) + if s.female { 0.12 } else { 0. };
    let fullness = if let Some(l) = f.landmarks {
        0.48 * l.brow + 0.27 * l.fullness
    } else {
        fullness
    };
    let bell = |x: f32| (-x * x).exp();
    let arc = |u: f32| (1. - u * u).max(0.).powf(0.77);
    let rim = |u: f32, top: bool| {
        let a = side * u;
        if s.closeup {
            // The nasal lid turns around the tear lake, rises over the
            // superior cornea and hangs a little heavier on the far side.
            // Keep original_eyes._lid_profile on this same resting curve.
            let lake = bell((a + 0.98) / 0.14);
            let corner = 122.53 + 0.94 * a + 0.12 * side - 0.18 * lake;
            let height = if top {
                4.88 - 1.84 * a - 0.68 * a * a - 0.06 * side - 1.46 * bell((a + 0.785) / 0.209)
                    + (0.20 + 0.08 * side) * bell((a + 0.24) / 0.265)
                    - 0.30 * bell((a - 0.52) / 0.255)
            } else {
                -4.21 - 1.32 * a + 0.44 * a * a + 0.03 * side + 0.32 * bell((a + 0.70) / 0.18)
                    - 0.12 * bell((a - 0.43) / 0.31)
            };
            let aperture = (1. - u * u).max(0.).powf(0.70 - 0.115 * a - 0.22 * lake);
            return corner + aperture * height * opening;
        }
        let corner = 122.65 + 1.32 * a + 0.18 * side - 0.48 * bell((a + 0.86) / 0.11);
        let height = if top {
            4.49 - 2.00 * a - 0.70 * a * a - 0.17 * side
        } else {
            -3.89 - 2.10 * a + 0.39 * a * a
        };
        let opening = if let Some(l) = f.landmarks {
            1.03 + 0.038 * l.frame - 0.044 * l.brow
        } else if s.female {
            1.06
        } else {
            1.
        };
        corner + arc(u) * height * opening
    };
    let apex = f.depth(cx, 123.25) + 6.32;
    let projection = |u: f32, y: f32| {
        let dx = span * u;
        if s.closeup {
            // The near mesh has an actual orbital opening. Subtract the
            // facial field even where the bridge stands ahead of the eye.
            // The coarser, uncut mesh still needs a little clearance.
            let depth = scleral_cap(side * dx + 0.60, y - 123.24).0 - f.depth(cx + dx, y);
            return if joined { depth } else { depth.max(0.32) };
        }
        let dz = apex
            - 0.13 * side * dx
            - 0.026 * dx * dx
            - 0.031 * (y - 123.25).powi(2)
            - f.depth(cx + dx, y);
        let centre = (-3.4 * u.powi(4)).exp();
        (0.35 + 4.2 * arc(u)) * (1. - centre) + dz.max(0.30 + 1.28 * arc(u)) * centre
    };
    let cap = |u: f32, y: f32| f.front(cx + span * u, y, projection(u, y));
    // The soft tissue of the inner corner is measured in millimetres from
    // the canthal angle toward the cornea. The conjunctiva sinks into a
    // shallow tear lake there, where the caruncle sits behind the lids.
    let canthal = s.closeup && joined && detail == 0;
    let step = |a: f32, b: f32, x: f32| {
        let t = ((x - a) / (b - a)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    let nasal = |c: f32| -side * (1. - c / span);
    let lacus = |c: f32| 0.32 * step(0., 1.2, c) * (1. - step(2.6, 4.4, c));
    // The visible white is a window cut to the resting aperture.
    // Rotating it would open a slit at the trailing canthus. Keep its
    // edges tucked under the lids while the corneal dome turns freely.
    let eye_joint = if side > 0. { 7 } else { 8 };
    m.joint(if s.closeup { s.head } else { eye_joint });
    m.part(&format!("eye.{name}"));
    // Cover the full travel of the vertical gaze control.
    let overlap = if joined { 2.14 } else { 1.18 };
    // Colour of the conjunctiva over the white, and its baked shading.
    let conjunctiva = |u: f32, v: f32| {
        let shade = 1. - 0.35 * v.powi(3) - 0.13 * u * u - 0.12 * (1. - v).powi(4);
        let shade = if s.closeup {
            // The lids occlude more of the sky toward the canthi.
            let arc_shadow = 0.10 * bell((v - 0.81) / 0.18);
            shade * (0.91 - 0.063 * v - 0.13 * u * u - arc_shadow)
        } else {
            shade
        };
        let sclera = Vec3::new(0.69, 0.665, 0.625) * shade;
        let rose = Vec3::new(0.55, 0.31, 0.27);
        (sclera.lerp(rose, (-side * u).max(0.).powi(5)), shade)
    };
    let white = |t: f32, v: f32| {
        let u = 2. * t - 1.;
        let y = rim(u, false) * (1. - v) + rim(u, true) * v + arc(u) * (v - 0.5) * overlap;
        let (mut tint, shade) = conjunctiva(u, v);
        // Turn the last half millimetre of exposed sclera under each
        // canthus. The lid returns into the skin here, even at rest.
        let mut p = cap(u, y);
        // Keep the terminal point on the welded lid seam. A depth
        // offset there would also pull it sideways in the temple sculpt.
        if s.closeup && detail <= 1 && (!joined || side * u < 1.) {
            p.z -= 0.00065 * bell((1. - u.abs()) / 0.043);
        }
        if canthal {
            // The floor of the lake is deeper, redder conjunctiva.
            let pool = lacus(span * (1. + side * u));
            p.z -= 0.001 * pool;
            tint = tint.lerp(
                Vec3::new(0.56, 0.30, 0.27) * shade.max(0.85),
                (3.2 * pool).min(1.),
            );
        }
        (p, Paint::Solid(tint))
    };
    if s.closeup && detail == 0 {
        // The atlas averages each connected component. Separate the
        // shadow beneath the upper lashes and both pink canthi.
        for (start, end, cols) in [(0., 0.17, 9), (0.17, 0.83, 34), (0.83, 1., 9)] {
            for (bottom, top, rows) in [(0., 0.66, 10), (0.66, 0.88, 4), (0.88, 1., 2)] {
                surface(m, cols, rows, |u, v| {
                    white(start + (end - start) * u, bottom + (top - bottom) * v)
                });
            }
        }
    } else if s.closeup {
        // Keep the upper lid shadow in the same rows at distance. A single
        // connected patch would average it into the lit lower sclera.
        let rows = [16, 7, 3][detail];
        let lower = (rows * 2) / 3;
        let split = lower as f32 / rows as f32;
        surface(m, n, lower, |u, v| white(u, v * split));
        surface(m, n, rows - lower, |u, v| white(u, split + v * (1. - split)));
    } else {
        surface(m, n, [16, 7, 3][detail], white);
    }

    // One dome, split into concentric swatches so the game atlas keeps the
    // pupil, iris and limbus distinct. Reflections come from the lights.
    m.joint(eye_joint);
    m.part(&format!("iris.{name}"));
    let color = iris_color(s);
    if s.closeup {
        let stroma = color * Vec3::new(0.83, 0.76, 0.81);
        let amber = stroma * Vec3::new(1.15, 0.95, 0.81);
        // Share the same profile on both sides of every boundary. Ripple
        // the collarette and radial fibres without distorting the pupil.
        for (inner, outer, tint, rows) in [
            (0., 1.85, Vec3::new(0.038, 0.030, 0.026), 3),
            (1.85, 2.96, amber, 3),
            (2.96, 4.40, stroma, 5),
            (4.40, 5.28, stroma * 0.87, 3),
            (5.28, 5.75, stroma * 0.49, 3),
        ] {
            if outer == 5.75 {
                m.part(&format!("iris.limbus.{name}"));
            }
            let sectors = if detail == 0 && inner > 0. { 16 } else { 1 };
            for sector in 0..sectors {
                let light = if sectors == 1 {
                    1.
                } else {
                    let elevation = ((sector as f32 + 0.5) * TAU / sectors as f32).cos();
                    1.07 - 0.33 * elevation.max(0.).powi(2)
                };
                let cols = [96, 24, 10][detail] / sectors;
                surface(m, cols, if detail == 0 { rows } else { 2 }, |u, v| {
                    let angle = (sector as f32 + u) * TAU / sectors as f32;
                    let (sn, cs) = angle.sin_cos();
                    let fibre = (angle * 19. + side).sin() + 0.56 * (angle * 31.).cos();
                    let edge = |r: f32| {
                        if r > 1.85 && r < 5.75 {
                            r + 0.15 * fibre * bell((r - 2.96) / 0.78)
                        } else {
                            r
                        }
                    };
                    let d = edge(inner) * (1. - v) + edge(outer) * v;
                    let base = cap((sn * d - 0.60 * side) / span, 123.24 + cs * d);
                    // Bring the peripheral cornea into the sclera over
                    // the last quarter millimetre. Retain 90 microns of
                    // separation for a turning iris on a wider face.
                    let rim = ((d - 5.50) / 0.25).clamp(0., 1.);
                    let rise = 0.22 + corneal_lift(d * d) - 0.13 * rim * rim * (3. - 2. * rim);
                    (base + Vec3::Z * (rise * 0.001), Paint::Solid(tint * light))
                });
            }
        }
    } else {
        for (inner, outer, col, rows) in [
            (0., 2.28, Vec3::new(0.047, 0.038, 0.033), 3),
            (2.28, 5.57, color, 10),
            (5.57, 6.08, color * 0.54, 3),
        ] {
            surface(
                m,
                [80, 24, 10][detail],
                if detail == 0 { rows } else { 2 },
                |u, v| {
                    let (sn, cs) = (u * TAU).sin_cos();
                    let d = inner + (outer - inner) * v;
                    let base = cap((sn * d - 0.32 * side) / span, 123.20 + cs * d);
                    let rise = 0.24 + 0.67 * (1. - (d / 6.08).powi(2));
                    (base + Vec3::Z * (rise * 0.001), Paint::Solid(col))
                },
            );
        }
    }
    m.joint(s.head);
    if detail <= 1 {
        for (top, slot) in [(true, "T"), (false, "B")] {
            let dir = if top { 1. } else { -1. };
            let lid = |u: f32, t: f32| {
                let a = arc(u);
                let edge = rim(u, top);
                let depth = projection(u, edge);
                // Turn the lid margin out from the eye, roll over the
                // tarsal plate, then taper the fold into the brow or cheek.
                let roll = (t / 0.105).min(1.);
                let r = ((t - 0.105) / 0.895).max(0.);
                let y = edge
                    + dir * (a * (0.52 * roll + if top { 10.7 * r } else { 11.5 * r }) + r * 0.72);
                let fold = bell((r - 0.43 - 0.062 * u * side) / 0.085);
                let taper = 1. - r * r * (3. - 2. * r);
                let tissue = if top {
                    0.37 * bell((r - 0.12) / 0.16) - 0.81 * fold
                } else {
                    0.43 * bell((r - 0.22) / 0.19) - 0.22 * bell((r - 0.57) / 0.16)
                };
                let lip = 0.34 + 0.67 * (roll * FRAC_PI_2).sin();
                if s.closeup {
                    // Wrap the tarsal plate over the corneal dome, then
                    // blend the infraorbital pad into the cheek tangentially.
                    let d = (u * span + 0.60 * side).powi(2) + (edge - 123.24).powi(2);
                    let dome = corneal_lift(d);
                    let inner = bell((u * side + 0.83) / 0.16);
                    let lip = lip + 0.30 + 0.16 * inner + 0.12 * bell((u * side - 0.68) / 0.23);
                    // A lid margin is a flat shelf about 2 mm deep, from its
                    // sharp edge on the eye to a rounded front border where
                    // the lashes leave. Carry the full thickness of the lid
                    // down to that shelf, and square the front border.
                    let wide = (1. - u * u).max(0.).sqrt();
                    // No lid keeps one depth along its whole length.
                    let phase = 2.39996 * s.index as f32 + 1.3 * side + if top { 0.9 } else { 0. };
                    let wander =
                        1. + 0.07 * (5.3 * u + phase).sin() + 0.04 * (11.7 * u - 1.7 * phase).sin();
                    let slab = |reach: f32| {
                        wander * (0.50 * wide * bell(r / reach) + 0.35 * a * (1. - roll).powi(2))
                    };
                    // Roll the tarsal plate above the lash bed. Measure from
                    // the actual opening so the contact edge stays fixed.
                    let contour = |x: f32, y: f32| {
                        let q = ((x - cx) / span).clamp(-1., 1.);
                        let d = dir * (y - rim(q, top));
                        let relief = if top {
                            // The pretarsal skin rolls under the fold. The
                            // thicker brow tissue hangs over its upper edge.
                            let crease = 4.34 + 0.86 * q * side - 0.56 * q * q + 0.19 * side
                                - 1.35 * fullness;
                            let hood =
                                0.66 + 0.36 * fullness + 0.46 * bell((q * side - 0.41) / 0.43);
                            0.41 * bell((d - 1.72) / 1.27) - 0.38 * bell((d - crease) / 0.85)
                                + hood * bell((d - crease - 1.39) / 2.08)
                        } else {
                            // The lower tarsus wraps the limbus above a
                            // short, softer fold in the orbicularis.
                            let roll = 0.56 + 0.21 * bell((q * side - 0.24) / 0.42);
                            roll * bell((d - 1.61) / 1.21)
                                - 0.31 * bell((d - 3.97 - 0.64 * q * side) / 1.17)
                        };
                        relief * (1. - q * q).powf(0.65) * ((d - 0.57) / 0.52).clamp(0., 1.)
                    };
                    // Meet the cheek tangentially. Both lid strips share
                    // a radial seam extending outwards from each canthus.
                    let k = ((1. - u * u) / (0.05 + 1.12 * r)).clamp(0., 1.);
                    let contact = k * k * (3. - 2. * k);
                    // At each canthus both strips must wrap around the
                    // same globe before they fan out into the orbital rim.
                    // Fade the thickness independently of the socket depth.
                    let join = |x: f32, y: f32, z: f32| {
                        if joined {
                            let t = ((1. - r) / 0.26).clamp(0., 1.);
                            let wrap = (1. - contact) * depth * taper;
                            let relief = wrap + (z + contour(x, y)) * contact;
                            f.front(x, y, relief * t * t * (3. - 2. * t))
                        } else {
                            let relief = (z + contour(x, y)) * contact - 0.24 * (1. - contact);
                            f.front(x, y, relief)
                        }
                    };
                    let edge_fan = (1. - u * u).max(0.).sqrt();
                    let fan_x = cx + u * (span + 5.4 * r);
                    if !top {
                        // Carry the lower lid into the malar plane over a
                        // broad fan rather than pinching it at the corners.
                        // The slope eases to zero at the perimeter.
                        let y = edge
                            - a * (0.82 + 0.14 * inner + 0.10 * u * side) * roll
                            - if joined {
                                19. * edge_fan
                            } else {
                                8.4 + 10.6 * a
                            } * r;
                        let rim = 0.46 * bell((r - 0.08) / 0.14);
                        let pad = depth + a * (dome + 0.98 * lip + rim) + slab(0.03);
                        let fade = (1. - r).powi(3) * (1. + 1.8 * r);
                        let z = pad * fade - 0.06 * r;
                        let x = if joined {
                            fan_x
                        } else {
                            cx + u * (span + 7.2 * r)
                        };
                        return join(x, y, z);
                    }
                    let roll_out = 0.44 * bell((r - 0.08) / 0.17);
                    let bulge = (dome + lip * 0.95 + roll_out) * a + slab(0.05);
                    let y = if joined {
                        edge + a * (0.58 + 0.08 * u * side) * roll + 11.42 * edge_fan * r
                    } else {
                        y + 3.1 * r * (1. - a)
                    };
                    let z = (depth + bulge) * taper.powf(1.28) - 0.12 * r;
                    let x = if joined {
                        fan_x
                    } else {
                        cx + u * (span + 3.5 * r)
                    };
                    return join(x, y, z);
                }
                let z = (depth + a * (lip + tissue)) * taper - 0.19 * r;
                f.front(cx + u * (span + 3.1 * r), y, z)
            };
            m.part(&format!("eyelid.{slot}.{name}"));
            patch(
                m,
                n,
                if detail == 0 { 18 } else { 7 },
                joined.then_some((&mut *orbit, top)),
                |t, v| {
                    let u = t * 2. - 1.;
                    let r = if top { v } else { 1. - v };
                    let tone = if s.closeup && !top {
                        1. - 0.025 * arc(u) * bell((r - 0.20) / 0.12)
                    } else if top {
                        0.98 - 0.13 * bell((r - 0.49 - 0.055 * u * side) / 0.094)
                    } else {
                        0.99 - 0.08 * bell((r - 0.61) / 0.18)
                    };
                    (lid(u, r), Paint::Skin(tone))
                },
            );
            if joined {
                // Use the three tear-film bands for the cross section of the
                // margin. Its front boundary coincides with the skin loop.
                // Its posterior edge tucks into the white even where the
                // medial canthus turns away from a profile view.
                m.part(&format!("eyelid.{slot}.wet.{name}"));
                let wet = |u: f32, row: usize| {
                    let front = lid(u, 0.);
                    let inner = bell((u * side + 0.92) / 0.20);
                    let y = rim(u, top);
                    let globe = cap(u, y);
                    let recess = 0.65 * bell((1. + u * side) / 0.043);
                    let back = globe - Vec3::Z * ((0.42 + recess) * 0.001);
                    // The inner lining lies almost flat on the globe. The
                    // front border turns down into the skin within a third
                    // of a millimetre, and that turn is what catches the
                    // light. Collapse both turns together at the canthi.
                    let width = arc(u).sqrt();
                    let corner = (2. * width).min(1.);
                    let mid = back.lerp(front, 0.5);
                    // The shelf starts just inside the eye and ends at the
                    // rounded front border.
                    let shelf = mid.lerp(back, 0.36 * width) - Vec3::Y * (dir * width * 0.000085);
                    let pool = if top { 0.17 } else { 0.26 + 0.05 * inner };
                    let round = Vec3::new(0., dir * pool, 0.14) * (0.001 * width);
                    let border = mid.lerp(front - round, corner);
                    match row {
                        // The runtime blink carries the lid forward in a
                        // straight line. Extend the concealed lining by
                        // half the upper lid's full 2.9 mm excursion so
                        // oblique views stay covered just before closure.
                        0 => back - Vec3::Z * (0.00145 * arc(u)),
                        1 => shelf,
                        // Where the moist lining gives way to skin.
                        2 => shelf.lerp(border, 0.42),
                        3 => border,
                        _ => front,
                    }
                };
                surface(m, n, 4, |t, v| {
                    let u = 2. * t - 1.;
                    let q = if top { v } else { 1. - v };
                    let inner = bell((u * side + 0.92) / 0.20);
                    let row = (q * 4.).round() as usize;
                    let p = wet(u, row);
                    let shade = if top { 0.65 } else { 0.88 };
                    let mucosa = Vec3::new(0.64, 0.342, 0.295);
                    // Behind the gland line the shelf is pink lining. In
                    // front of it the shelf is skin, as far as the lashes.
                    let dry = [0., 0., 0., 0.8, 1.][row];
                    // That skin is thin over the lid's blood supply. It keeps
                    // the lid's pigment and shows the flush beneath.
                    let flush = s.skin * Vec3::new(0.96, 0.80, 0.78);
                    let tint = mucosa.lerp(flush, (0.32 + 0.44 * dry) * (1. - inner))
                        * (shade + 0.08 * q + 0.09 * inner);
                    (p, Paint::Solid(tint))
                });
                if canthal && s.film {
                    // A clear fillet of tears fills the angle between the
                    // globe and the margin. Its height wanders along the
                    // lid and thins in a few places, so a light draws a
                    // narrow, interrupted line. It deepens at the lake.
                    let mut state = (s.index as u32).wrapping_mul(0x9e3779b9)
                        ^ if side > 0. { 0x1b873593 } else { 0x85ebca6b }
                        ^ if top { 0x27d4eb2f } else { 0x165667b1 };
                    let mut vary = || {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 8) as f32 / 16777216.
                    };
                    let phase = [TAU * vary(), TAU * vary()];
                    let thin = [vary(), vary(), vary()].map(|x| 1.6 * x - 0.8);
                    m.part(&format!("eyelid.{slot}.wet.tear.{name}"));
                    surface(m, 2 * n, 5, |t, v| {
                        let u = 0.985 * (2. * t - 1.);
                        let width = arc(u).sqrt();
                        // Measured menisci stand about 0.27 mm on both
                        // lids, a little taller toward either canthus.
                        let ends =
                            0.063 * step(0.3, 0.9, side * u) + 0.046 * step(0.3, 0.9, -side * u);
                        let mut height = (0.27 + ends)
                            * (1.
                                + 0.14 * (6.1 * u + phase[0]).sin()
                                + 0.05 * (15.7 * u + phase[1]).sin());
                        for at in thin {
                            height *= 1. - 0.45 * bell((u - at) / 0.05);
                        }
                        if !top {
                            height += 0.16 * bell((side * u + 0.84) / 0.07);
                        }
                        // Start above the line where the margin meets the eye.
                        let contact = if top { 0.09 } else { 0.13 };
                        // The film over the eye, white or cornea, at a height.
                        let wetted = |y: f32| {
                            let d = (u * span + 0.60 * side).hypot(y - 123.24);
                            let dome = if d < 5.75 {
                                let rim = ((d - 5.50) / 0.25).clamp(0., 1.);
                                0.22 + corneal_lift(d * d) - 0.13 * rim * rim * (3. - 2. * rim)
                            } else {
                                0.09 * (1. - step(5.75, 6.3, d))
                            };
                            cap(u, y) + Vec3::Z * ((dome + 0.012) * 0.001)
                        };
                        // Tears wet the eye, so the fillet leaves it along
                        // its own surface and only then turns onto the lid.
                        let edge = rim(u, top) - dir * width * contact;
                        let globe = wetted(edge - dir * width * height);
                        let corner = wetted(edge + dir * width * contact * 0.7);
                        // Tears wet the lining of the shelf and stop where
                        // it gives way to skin.
                        let margin = wet(u, 2) - Vec3::Y * (dir * 0.000012);
                        let q = if top { v } else { 1. - v };
                        let p = globe * ((1. - q) * (1. - q))
                            + corner * (2. * q * (1. - q))
                            + margin * (q * q);
                        (p, Paint::Solid(Vec3::splat(0.85)))
                    });
                }
                if top {
                    m.part(&format!("eyelid.T.{name}"));
                }
            } else {
                if !top {
                    m.part(&format!("eyelid.B.wet.{name}"));
                }
                surface(m, n, 3, |t, v| {
                    let u = t * 2. - 1.;
                    let r = if top {
                        if s.closeup {
                            0.068 + 0.043 * v * (1. - 0.79 * bell((u * side - 1.) / 0.25))
                        } else {
                            0.076 + 0.031 * v
                        }
                    } else if s.closeup {
                        0.054 * (1. - v)
                    } else {
                        0.073 * (1. - v)
                    };
                    let inner = bell((u * side + 0.94) / 0.24);
                    let tint = if top {
                        let lash = Vec3::new(0.205, 0.119, 0.088);
                        if s.closeup {
                            lash.lerp(s.skin, 0.42 * bell((u * side - 1.) / 0.19))
                        } else {
                            lash
                        }
                    } else if s.closeup {
                        // A translucent wet margin picks up skin colour,
                        // especially where the lid turns away at the sides.
                        let rim = Vec3::new(0.65, 0.399, 0.346);
                        rim.lerp(s.skin, 0.36 + 0.18 * u * u)
                    } else {
                        Vec3::new(0.71, 0.463, 0.39)
                    };
                    let moist = 0.00007 + 0.000115 * (v * TAU * 0.5).sin();
                    let mut film = lid(u, r) + Vec3::Z * moist;
                    if s.closeup && !top {
                        let d = 0.82 * arc(u) * r / 0.105;
                        let length = (1. - u * u).max(0.).powf(0.65);
                        film.y -= 0.00011 * length * (d / 0.45).min(1.);
                        film.z += 0.00015 * length * bell((d - 0.22) / 0.16);
                    }
                    (
                        film,
                        Paint::Solid(tint.lerp(Vec3::new(0.66, 0.365, 0.30), inner)),
                    )
                });
            }
            if !top && canthal {
                let mut state = (s.index as u32).wrapping_mul(0x9e3779b9)
                    ^ if side > 0. { 0x3c6ef372 } else { 0x7f4a7c15 };
                let mut vary = || {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 8) as f32 / 16777216.
                };
                // The caruncle is a lobed mound of modified skin seated in
                // the tear lake. Its upper and lower ends pass behind the
                // lids. Lobes, glands and outline differ for every eye.
                let centre = 1.22 + 0.20 * (vary() - 0.5);
                let (rx, ry) = (1.30 + 0.16 * (vary() - 0.5), 1.75 + 0.30 * (vary() - 0.5));
                let bulk = 0.38 + 0.10 * vary();
                let lean = 0.22 * (vary() - 0.5);
                let ragged = [TAU * vary(), TAU * vary()];
                let hue = 0.94 + 0.12 * vary();
                // Position in the oval, radius in mm, fullness and gland.
                let lobes: [[f32; 5]; 9] = std::array::from_fn(|i| {
                    let (r, angle) = if i == 0 {
                        (0.14 * vary(), TAU * vary())
                    } else {
                        (0.30 + 0.45 * vary(), TAU * (i as f32 + 0.7 * vary()) / 8.)
                    };
                    let (sin, cos) = angle.sin_cos();
                    [
                        r * cos,
                        r * sin,
                        0.24 + 0.30 * vary(),
                        0.72 + 0.28 * vary(),
                        vary(),
                    ]
                });
                let mid = nasal(centre);
                let level = 0.5 * (rim(mid, true) + rim(mid, false)) - 0.12;
                m.part(&format!("eye.caruncle.{name}"));
                surface(m, 24, 26, |t, v| {
                    // An even disc from the square grid, without a pole.
                    let (p, q) = (2. * t - 1., 2. * v - 1.);
                    let ex = p * (1. - 0.5 * q * q).sqrt();
                    let ey = q * (1. - 0.5 * p * p).sqrt();
                    let edge = 1. - (ex * ex + ey * ey).min(1.);
                    // Toward the cornea on either eye.
                    let out = side * ex;
                    // No two outlines are the same oval.
                    let turn = ey.atan2(out);
                    let wander =
                        0.14 * (3. * turn + ragged[0]).sin() + 0.08 * (5. * turn + ragged[1]).sin();
                    // Only the free side wanders. The oval stays whole in
                    // the angle, where it continues under the skin.
                    let held = wander.max(-0.02);
                    let reach = 1. + held + (wander - held) * step(-0.35, 0.25, out);
                    let c = centre + (rx * out + lean * ey) * reach;
                    let mut gap = 1.;
                    let mut peak = 0_f32;
                    let mut gland = 0.;
                    for [x, y, r, full, sebum] in lobes {
                        let k = full * bell(((out - x) * rx).hypot((ey - y) * ry) / r);
                        gap *= 1. - k;
                        peak = peak.max(k);
                        gland += k * sebum;
                    }
                    let lobe = 0.6 * peak + 0.4 * (1. - gap);
                    let mound = bulk * edge.powf(0.8) * (0.58 + 0.42 * lobe);
                    // Toward the angle the mound passes behind the skin of
                    // the canthus. It never stands in front of the lids.
                    let tuck = step(-0.1, 0.9, c);
                    let lift = mound * tuck - 0.08 * (1. - tuck) - lacus(c) - 0.07;
                    // Paler glandular lobules over redder clefts. The skirt
                    // takes the colour of the lake it rises from.
                    let cleft = Vec3::new(0.54, 0.27, 0.24);
                    let flesh = Vec3::new(0.66, 0.36, 0.33).lerp(s.skin, 0.25);
                    let pale = Vec3::new(0.78, 0.58, 0.50).lerp(s.skin, 0.25);
                    let floor = Vec3::new(0.56, 0.30, 0.27);
                    let body = cleft
                        .lerp(flesh, lobe.powf(0.7))
                        .lerp(pale, (0.40 * gland * lobe).min(0.22));
                    // Above and below, the mound runs into the lining of the
                    // lids and takes its colour, with no border between them.
                    let lining = Vec3::new(0.64, 0.342, 0.295).lerp(s.skin, 0.20);
                    let body = body.lerp(lining, 0.55 * step(0.45, 0.95, ey.abs()));
                    let tint = floor.lerp(body * hue, step(0., 0.35, edge));
                    (
                        cap(nasal(c), level + ry * ey * reach) + Vec3::Z * (lift * 0.001),
                        Paint::Solid(tint),
                    )
                });
                // The plica is a thin fold of conjunctiva beside it. Its free
                // edge is concave toward the cornea and stands clear of the
                // globe. The body slopes back under the caruncle.
                let free = 4.00 + 0.30 * (vary() - 0.5);
                let bow = 1.20 + 0.50 * vary();
                let tilt = 0.24 * (vary() - 0.5);
                let root = 1.35 + 0.20 * vary();
                let fold = 0.04 + 0.02 * vary();
                let wave = TAU * vary();
                let at = nasal(free);
                let (low, high) = (rim(at, false) - 0.9, rim(at, true) + 0.9);
                m.part(&format!("eye.plica.{name}"));
                surface(m, 8, 22, |t, v| {
                    // Closely spaced rows turn the lip of the fold.
                    let across = [0., 0.022, 0.055, 0.105, 0.19, 0.33, 0.52, 0.75, 1.];
                    let w = across[(if side > 0. { 1. - t } else { t } * 8.).round() as usize];
                    let h = 2. * v - 1.;
                    let border = free
                        + bow * h * h
                        + tilt * h
                        + 0.10 * (5. * h + wave).sin()
                        + 0.05 * (11. * h - wave).sin();
                    let c = border + (root - border) * w;
                    let crest = fold
                        * (1. - 0.45 * h * h)
                        * (1. + 0.35 * (7. * h + wave).sin() + 0.2 * (17. * h - wave).sin());
                    let lip = 0.20;
                    let lift = if w < lip {
                        (crest + 0.03) * (1. - (1. - w / lip).powi(2)).sqrt() - 0.03
                    } else {
                        let z = (w - lip) / (1. - lip);
                        crest * (1. - z).powf(1.5) - (lacus(c) + 0.04) * step(0., 1., z)
                    };
                    let vessel = (11. * h + 2.5 * w + wave).sin().max(0.).powi(3);
                    // The fold is the same conjunctiva as the white beside
                    // it, doubled over more blood toward its root.
                    let (u, y) = (nasal(c), low + (high - low) * v);
                    let open = rim(u, true) - rim(u, false) + overlap * arc(u);
                    let at = ((y - rim(u, false) + 0.5 * overlap * arc(u)) / open).clamp(0., 1.);
                    let (membrane, shade) = conjunctiva(u, at);
                    let body = Vec3::new(0.66, 0.42, 0.38) * shade.max(0.85);
                    let root = Vec3::new(0.56, 0.30, 0.27) * shade.max(0.85);
                    let tint = membrane
                        .lerp(body, 0.22 + 0.50 * step(0.05, 0.45, w))
                        .lerp(root, step(0.5, 1., w))
                        * Vec3::new(1., 1. - 0.10 * vessel, 1. - 0.08 * vessel);
                    (cap(u, y) + Vec3::Z * (lift * 0.001), Paint::Solid(tint))
                });
                m.part(&format!("eyelid.B.{name}"));
            } else if !top {
                // Soft caruncle at the inner corner, sitting just in front
                // of the eye and behind the lower lash roots.
                surface(m, 10, 6, |t, v| {
                    let u = if s.closeup {
                        0.208 * (t - 0.5) - 0.889 * side
                    } else {
                        0.19 * (t - 0.5) - 0.90 * side
                    };
                    let q = (4. * t * (1. - t)).sqrt();
                    let y = rim(u, false) + q * (0.16 + 1.34 * v);
                    let (y, lift) = if s.closeup {
                        // The rounded mound and the crescent of conjunctiva
                        // beside it both sink beneath the medial lower lid.
                        let nasal = (-side * u - 0.785) / 0.208;
                        let mound = bell((nasal - 0.59) / 0.34);
                        let fold = bell((nasal - 0.19) / 0.115);
                        let height = (0.94 + 0.68 * mound + 0.29 * fold) * q;
                        let aperture = (rim(u, true) - rim(u, false)).max(0.);
                        let y = rim(u, false) - 0.13 + v * height.min(0.82 * aperture);
                        let fullness = q * (4. * v * (1. - v));
                        let lift = 0.00004 + fullness * (0.00029 * mound + 0.00014 * fold);
                        (y, lift)
                    } else {
                        (y, 0.00016 + 0.00059 * q * (4. * v * (1. - v)))
                    };
                    (
                        cap(u, y) + Vec3::Z * lift,
                        Paint::Solid(Vec3::new(0.62, 0.349, 0.287)),
                    )
                });
                m.part(&format!("eyelid.B.{name}"));
            }
            if detail == 0 {
                let count = match (s.closeup, top) {
                    (true, true) => 103,
                    (true, false) => 54,
                    (false, true) => 73,
                    (false, false) => 37,
                };
                if s.closeup {
                    // A follicle belongs to the rolled lid, just beyond
                    // its wet margin. Interpolate the same triangles as
                    // the patch, including reversed rows on the lower lid.
                    let bed = |u: f32, r: f32| {
                        let x = (u + 1.) * 0.5 * n as f32;
                        let y = (if top { r } else { 1. - r }) * 18.;
                        let (i, j) = (x.floor(), y.floor());
                        let (dx, dy) = (x - i, y - j);
                        let at = |a: f32, b: f32| {
                            let v = b / 18.;
                            lid(2. * a / n as f32 - 1., if top { v } else { 1. - v })
                        };
                        let b = at(i + 1., j);
                        let c = at(i, j + 1.);
                        let p = if dx + dy <= 1. {
                            at(i, j) * (1. - dx - dy) + b * dx + c * dy
                        } else {
                            at(i + 1., j + 1.) * (dx + dy - 1.) + b * (1. - dy) + c * (1. - dx)
                        };
                        p - Vec3::Z * 0.000093
                    };
                    let mut state = (s.index as u32).wrapping_mul(0x9e3779b9)
                        ^ if side > 0. { 8011 } else { 17921 }
                        ^ if top { 13273 } else { 27127 };
                    let mut sample = || {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 8) as f32 / 16777216.
                    };
                    // Both eyes share the overall sweep and curl. The
                    // follicles and small groups vary independently by side.
                    let traits = (s.index as u32).wrapping_mul(0x9e3779b9) ^ 0xa751d831;
                    let upright = 0.27 + 0.18 * (traits & 255) as f32 / 255.;
                    let lift = 0.84 + 0.29 * ((traits >> 8) & 255) as f32 / 255.;
                    let fullness = 0.89 + 0.19 * ((traits >> 16) & 255) as f32 / 255.;

                    // Accumulate positive widths, then normalise once. A
                    // narrow group leaves room for a gap elsewhere without
                    // shifting the ends or reversing adjacent follicles.
                    let mut edges = vec![0.; count + 1];
                    let mut width = 1.;
                    for i in 0..count {
                        if i == 0 || sample() < 0.27 {
                            width = 0.64 + 0.76 * sample();
                        }
                        edges[i + 1] = edges[i] + width;
                    }
                    let mut i = 0;
                    while i < count {
                        let size = if top {
                            2 + (4. * sample()) as usize
                        } else {
                            1 + (3. * sample()) as usize
                        };
                        let size = size.min(count - i);
                        let center = 0.5 * (edges[i] + edges[i + size]) / edges[count];
                        let fan = 0.14 * (sample() - 0.5);
                        let turn = 0.14 * (sample() - 0.5);
                        let group = 0.85 + 0.27 * sample();
                        let bunch = sample() * if top { 0.26 } else { 0.49 };
                        let gather = if top { 0.10 + 0.24 * sample() } else { 0.12 };
                        let young_fraction = if top { 0.13 } else { 0.21 } + 0.22 * sample();
                        for _ in 0..size {
                            let offset = 0.5 + 0.74 * (sample() - 0.5);
                            let pos =
                                (edges[i] + offset * (edges[i + 1] - edges[i])) / edges[count];
                            let pos = pos + bunch * (center - pos);
                            i += 1;
                            // Open up the lower corners, especially by the tear duct.
                            let t = if top {
                                pos
                            } else {
                                pos + 1.15 * pos * (1. - pos) * (0.62 - pos)
                            };
                            let u = side * (-0.736 + 1.669 * t);
                            let row = sample();
                            let margin = if top { 0.096 } else { 0.072 };
                            let root = bed(u, margin + 0.035 * row * row);
                            let grow = bell((t - 0.59) / 0.39);
                            let young = sample() < young_fraction;
                            let growth = if young {
                                0.39 + 0.31 * sample()
                            } else {
                                0.79 + 0.33 * sample()
                            };
                            // Short shafts are finer and less curled. Reduce
                            // pigment towards the inner canthus and at the tips.
                            let length = (2.35 + 4.04 * grow)
                                * group
                                * fullness
                                * growth
                                * if top { 0.001 } else { 0.00051 };
                            let sweep = side
                                * ((t - upright) * (0.54 + 0.41 * t)
                                    + fan
                                    + (if top { 0.108 } else { 0.17 }) * (sample() - 0.5));
                            let drift = side * 0.001 * 1.669 * span * (center - pos) * gather;
                            let rise = if top { 0.074 } else { 0.218 }
                                + 0.05 * row
                                + turn
                                + 0.14 * sample();
                            let curl = (0.098 + 0.24 * sample() - 0.047 * t)
                                * lift
                                * if young { 0.71 } else { 1. };
                            let bow = 0.116 * (sample() - 0.5) - 0.036 * side * t;
                            let point = |q: f32| {
                                root + length
                                    * q
                                    * Vec3::new(
                                        sweep + bow * (1. - q),
                                        dir * (rise + curl * q),
                                        1.01 - 0.21 * q,
                                    )
                                    + Vec3::X * drift * q * q
                            };
                            let radius = if top { 0.000043 } else { 0.000029 }
                                * (0.36 + 0.25 * grow + 0.29 * growth + 0.32 * sample())
                                * if young { 0.79 } else { 1. };
                            // Limit the palette shared by the three roughness levels.
                            let dye = if young || t < 0.1 {
                                1.61
                            } else {
                                [0.91, 1.07, 1.21, 1.39][(sample() * 4.) as usize]
                            };
                            let taper = 0.43 + 0.22 * sample();
                            let tip = if young { 0.079 } else { 0.042 } + 0.044 * sample();
                            hair_sections(
                                m,
                                &[
                                    (root, 0.84),
                                    (point(0.31), 1.),
                                    (point(0.66), taper),
                                    (point(1.), tip),
                                ],
                                radius,
                                Paint::Hair(dye),
                            );
                        }
                    }
                    continue;
                }
                for i in 0..count {
                    let t = i as f32 / count as f32;
                    let jitter = (i as f32 * 3.82 + side).sin();
                    let u = side * (-0.74 + 1.68 * t + 0.012 * jitter);
                    let root = lid(u, 0.097 + 0.012 * jitter);
                    let len = (2.05 + 2.8 * bell((t - 0.65) / 0.35) + 0.7 * jitter)
                        * if top { 0.001 } else { 0.00048 };
                    let sweep = side * (-0.12 + 0.89 * t + 0.14 * jitter);
                    let mid = root + Vec3::new(sweep * 0.27, dir * 0.09, 0.51) * len;
                    let tip = root + Vec3::new(sweep, dir * (0.51 + 0.18 * jitter), 0.89) * len;
                    strand(
                        m,
                        root,
                        mid,
                        tip,
                        if top { 0.000074 } else { 0.000051 },
                        Paint::Hair(1.02 + 0.28 * jitter),
                    );
                }
            }
        }
    }
}

fn fitted_brow(m: &mut Mesh, s: &Shape, f: &Face, side: f32, name: &str) {
    m.part(&format!("brow.{name}"));
    // Vary arch and follicle density independently of hair colour.
    let phase = s.index as f32 * 2.39996;
    let fullness = (phase * 1.37 + 0.8).sin();
    let handedness = if s.closeup && s.detail == 0 {
        (phase + 0.82).sin()
    } else {
        1.
    };
    let peak = 0.66 + 0.056 * phase.sin() + 0.013 * side * handedness;
    let brow = |t: f32, v: f32| {
        let x = side * (f.eye - 22.5 + 48.2 * t);
        let arch = (-((t - 0.66) / 0.32).powi(2)).exp();
        let height = 139.0 + 0.58 * side * handedness + if s.female { 2.1 } else { 0. };
        let width = (1. - 0.72 * t.powi(2)) * (if s.female { 4.8 } else { 6.7 });
        let (height, width, lift) = if let Some(l) = f.landmarks {
            let height = 140. + 0.58 * side * handedness + 1.65 * l.frame + 0.88 * l.brow;
            let width = (1. - 0.72 * t.powi(2)) * (5.8 - 1.25 * l.frame + 0.56 * fullness);
            (height, width, 0.95 * l.frame - 0.75 * l.brow)
        } else {
            (height, width, 0.)
        };
        let y = height + (2.05 + lift) * arch - 1.02 * (1. - t).powi(3) - 4.98 * t.powi(5);
        if s.closeup {
            let arch = (-((t - peak) / 0.31).powi(2)).exp();
            let y = height - 1.63 + (2.25 + 0.94 * (phase + 0.4).sin() + lift) * arch
                - 1.77 * (1. - t).powi(2)
                - (4.19 + 0.70 * phase.cos()) * t.powi(5)
                - 0.25 * side * handedness * (2. * t - 1.)
                + 0.12 * (t * 17.43 + 1.51 * side + phase).sin();
            let width = width * (1.08 + 0.13 * fullness);
            let width = if s.detail == 0 {
                // Carry the fuller belly through the arch. Break up the
                // contour where small groups terminate at the temple.
                let group = (31. * t + phase + side).sin();
                width * (1.05 + 0.20 * t + 0.054 * group) + 0.43 * t
            } else {
                width
            };
            let feather = 1. - 0.35 * (-(t / 0.115).powi(2)).exp() - 0.23 * t.powi(6);
            let root = (4. * v * (1. - v)).max(0.) * feather;
            let y = y + (v - 0.5) * width * feather;
            // Follow the upper lid as it fades into the brow ridge.
            let fold = (-((x.abs() - f.eye) / 10.5).powi(2)).exp();
            let lift = 0.94 * fold * ((138. - y) / 4.).clamp(0., 1.);
            let offset = if s.detail == 0 {
                0.20 * lift
            } else {
                -0.12 + 0.31 * root + lift
            };
            return f.front(x, y, offset);
        }
        f.front(x, y + (v - 0.5) * width, 0.10 + 0.24 * 4. * v * (1. - v))
    };
    if s.closeup && s.detail == 0 {
        // Implant each shaft in the skin. Neighbouring follicles follow
        // the same sweep, with finer, shorter hairs at the margins.
        let mut state =
            (s.index as u32).wrapping_mul(0x9e3779b9) ^ if side > 0. { 1347u32 } else { 9349 };
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16777216.
        };
        // Near the bridge hairs emerge almost vertically. The upper
        // and lower rows then converge, overlapping through the arch.
        // Length, diameter and inclination share a local growth direction.
        let count = (556. + 61. * fullness + 17. * (phase + side).sin()) as usize;
        for i in 0..count {
            let t = (i as f32 + sample()) / count as f32;
            let base = 0.949 * t + 0.082 * (sample() - 0.5);
            let tail = ((base - 0.67) / 0.31).clamp(0., 1.);
            let fan = (-(base / (0.195 + 0.065 * (sample() - 0.5))).powi(2)).exp();
            let swirl = (base * 26. + phase + 0.83 * side).sin();
            let tuft = (base * 70. + 1.5 * phase - side).sin();
            let short = sample() < 0.25;
            let stray = sample() < 0.095;
            let spread = if stray { 1.50 } else { 1.01 };
            let from = 0.45 + (sample() - 0.5) * spread - 0.13 * fan + 0.045 * swirl + 0.037 * tuft;
            let edge = ((from - 0.43).abs() * 1.85).min(1.).powi(3);
            let reach = if short { 0.62 } else { 1. };
            let fine = 1. - 0.30 * edge - 0.17 * tail - 0.09 * fan;
            let span = (0.103 + 0.077 * sample()) * reach * fine;
            let root = brow(base, from);
            let angle = 1.20 * fan
                + 0.45 * (0.5 - from)
                + 0.086 * swirl
                + 0.063 * tuft
                + (sample() - 0.5) * (0.35 + 0.42 * fan + if stray { 0.39 } else { 0. });
            // Curve in the plane of the face. Depth is fitted after sculpting.
            let end = base + span * angle.cos() * (1. - 0.27 * tail);
            let mut tip = brow(end, from);
            tip.y += 0.0482 * span * angle.sin() * (1. - 0.29 * fan) - 0.00022 * tail;
            let chord = tip - root;
            let perp = Vec3::new(-side * chord.y, side * chord.x, 0.);
            let bend = 0.058 + 0.040 * fan + (sample() - 0.5) * 0.12;
            let sweep = |u: f32| root + chord * u + perp * (4. * u * (1. - u) * bend);
            let knots = [
                (root, 0.68),
                (sweep(0.31), 1.),
                (sweep(0.66), 0.73),
                (tip, 0.065),
            ];
            // Use some of the same follicles for short, fine margin hairs.
            let radius = (0.000040 + 0.000027 * sample())
                * fine
                * if short { 0.79 } else { 1. }
                * if stray { 0.64 } else { 1. };
            let dye =
                [0.79, 0.94, 1.09, 1.21, 1.44][if stray { 4 } else { (sample() * 5.) as usize }];
            hair_sections(m, &knots, radius, Paint::Hair(dye));
        }
        return;
    }
    surface(m, [46, 19, 8][s.detail], 5, |u, v| {
        let t = if side > 0. { u } else { 1. - u };
        let density = (1. - (t * 2. - 1.).powi(4)) * 4. * v * (1. - v);
        let paint = if s.detail == 0 {
            Paint::Skin(1. - 0.39 * density)
        } else {
            Paint::Hair(1.15 + 0.29 * t)
        };
        (brow(t, v), paint)
    });
    if s.detail == 0 {
        for i in 0..244 {
            let t = i as f32 / 244.;
            let j = (i as f32 * 2.41 + side).sin();
            let k = (i as f32 * 4.79 - side).cos();
            let base = t * 0.916 + 0.021 * k;
            let end = (base + 0.017 + 0.129 * (t * 2.1).min(1.) + 0.031 * j).min(0.984 + 0.04 * k);
            let upper = i % 4 == 0 && t > 0.23;
            let from = if upper { 0.89 } else { 0.18 } + 0.33 * k;
            let to = if upper { 0.4 } else { 1.12 - 0.64 * t } + 0.32 * j;
            let a = brow(base, from) + Vec3::Z * 0.00004;
            let b = brow(end, to) + Vec3::Z * 0.00030;
            let mid = brow(0.5 * (base + end), 0.5 * (from + to) + 0.10)
                + Vec3::Z * (0.00069 + 0.00023 * j);
            let dye = [0.94, 1.23, 1., 1.42][i % 4];
            let width = 0.000081 + 0.000023 * k;
            strand(m, a, mid, b, width, Paint::Hair(dye));
        }
    }
}

// The optical surface is steeper than the underlying globe. Use
// the difference of spherical caps so the two surfaces meet at the limbus.
fn corneal_lift(distance_sq: f32) -> f32 {
    let sag = |radius: f32| {
        let rim = 5.75_f32.powi(2);
        (radius * radius - distance_sq.min(rim)).sqrt() - (radius * radius - rim).sqrt()
    };
    sag(8.5) - sag(13.5)
}

// Disconnected swatches are useful for pigment, but carry no information
// about the curvature at their shared edges. Continue the dome normal
// across the full pupil, stroma and limbus. Directions are in bind space.
pub(super) fn ocular_normals(s: &Shape, m: &Mesh, normals: &mut [Vec3]) {
    if !s.closeup || s.detail > 2 {
        return;
    }
    let f = face_shape(s);
    for (v, n) in m.points.iter().zip(normals) {
        let iris = v.part.starts_with("iris.");
        // The caruncle and the plica keep the relief of their own surface.
        let tissue = v.part.starts_with("eye.caruncle.") || v.part.starts_with("eye.plica.");
        if !iris && !(v.part.starts_with("eye.") && !tissue) {
            continue;
        }
        let p = (v.p - s.chin) * 1000.;
        let x = p.x / f.width - p.x.signum() * (f.eye - 0.60);
        let y = p.y - 123.24;
        let z = if iris {
            (8.5_f32.powi(2) - x * x - y * y).max(0.).sqrt()
        } else {
            let (_, slope) = scleral_cap(p.x.signum() * x, y);
            x.hypot(y) / slope.max(1e-5)
        };
        *n = Vec3::new(x / f.width, y, z).normalize_or(Vec3::Z);
    }
}

pub(super) fn iris_color(s: &Shape) -> Vec3 {
    if s.closeup {
        // Muted stromal colours in the same sRGB space as the skin
        // swatches. The warm central ring is applied separately below.
        return [
            Vec3::new(0.334, 0.275, 0.207),
            Vec3::new(0.238, 0.181, 0.151),
            Vec3::new(0.282, 0.316, 0.309),
            Vec3::new(0.315, 0.238, 0.174),
            Vec3::new(0.202, 0.164, 0.143),
            Vec3::new(0.266, 0.315, 0.359),
            Vec3::new(0.327, 0.311, 0.242),
        ][s.index % 7];
    }
    [
        Vec3::new(0.395, 0.355, 0.246),
        Vec3::new(0.25, 0.32, 0.26),
        Vec3::new(0.26, 0.16, 0.115),
        Vec3::new(0.25, 0.33, 0.4),
    ][s.index % 4]
}

// Fit the lighting normals along the lip margin to the same field used to
// build the cheek. Keep the contact edge and the inner returns independent.
pub(super) fn lip_normals(s: &Shape, m: &Mesh, normals: &mut [Vec3]) {
    if !s.closeup || s.detail > 1 {
        return;
    }
    let face = face_shape(s);
    for (v, n) in m.points.iter().zip(normals) {
        if !matches!(v.part.as_str(), "lip.T" | "lip.B") {
            continue;
        }
        let local = (v.p - s.chin) * 1000.;
        let (x, y) = (local.x / face.width, local.y);
        let u = (x / lip_width(s)).clamp(-1., 1.);
        let d = (y - lip_line(s, u)).abs();
        let height = if v.part == "lip.T" { 8.3 } else { 10. };
        let blend = ((d / height + u * u - 0.44) / 0.39).clamp(0., 1.);
        if blend > 0. {
            let du = (face.depth(x + 0.5, y) - face.depth(x - 0.5, y)) / face.width;
            let dv = face.depth(x, y + 0.5) - face.depth(x, y - 0.5);
            let skin = Vec3::new(-du, -dv, 1.).normalize();
            *n = n
                .normalize_or_zero()
                .lerp(skin, blend * blend * (3. - 2. * blend));
        }
    }
}

// The lower right of the 256 px wardrobe atlas is otherwise unused. Give
// each eye its own 64 px disk, including a dark border for mip filtering.
// Each sector takes one pigment sample at its bind-space centroid.
pub(super) fn iris_tiles(atlas: &mut super::Atlas, s: &Shape) {
    let pigment = iris_color(s);
    let phase = (s.index % 29) as f32 * 2.39996;
    for (tile, sign) in [(128, -1.), (192, 1.)] {
        for y in 0..64 {
            for x in 0..64 {
                let dx = (x as f32 - 31.5) * 0.25;
                let dy = (y as f32 - 31.5) * 0.25;
                let d = dx.hypot(dy);
                let t = dx.atan2(dy);
                // The pupil and limbus share the fitted eye's radial cuts.
                // The two eyes have different crypts and pigment sectors.
                let warp = (19. * t + sign).sin() + 0.56 * (31. * t).cos();
                let spoke = t + 0.027 * (13. * t + phase + sign).sin();
                let fibre = (31. * spoke + 1.27 * d + 0.5 * warp).sin()
                    + 0.69 * (43. * spoke - 0.82 * d + 0.78 * warp).cos();
                let collar = (-((d - 2.96 - 0.15 * warp) / 0.48).powi(2)).exp();
                let sector = (5. * t + sign + phase).cos() + 0.52 * (13. * t - d).cos();
                let crypt = ((23. * spoke + sign + d).sin() - 0.58).max(0.) * collar;
                let rim = ((d - 4.86 + 0.065 * warp) / 0.89).clamp(0., 1.);
                let ruff = (-((d - 1.85 - 0.055 * warp) / 0.30).powi(2)).exp();
                let shade = (0.96 + 0.08 * fibre + 0.05 * sector - 0.38 * crypt - 0.025 * dy)
                    * (1. - 0.50 * ruff - 0.56 * rim * rim * (3. - 2. * rim));
                let stroma = Vec3::new(1. + 0.19 * collar, 1., 1.03 - 0.21 * collar);
                let iris = pigment * stroma * shade;
                let pupil = Vec3::new(0.038, 0.030, 0.026);
                let color = pupil.lerp(iris, ((d - 1.74) / 0.22).clamp(0., 1.));
                let [r, g, b] = color.to_array().map(|c| (c * 255.).round() as u8);
                let at = 4 * ((y + 128) * 256 + x + tile);
                for (map, rgba) in atlas.maps.iter_mut().zip([
                    [r, g, b, 255],
                    [128, 128, 255, 255],
                    [255, 42, 0, 255],
                ]) {
                    map[at..at + 4].copy_from_slice(&rgba);
                }
            }
        }
    }
}

pub(super) fn iris_uv(s: &Shape, p: Vec3) -> [u16; 2] {
    let f = face_shape(s);
    let q = (p - s.chin) * 1000.;
    let center = if p.x > 0. { 224. } else { 160. };
    let x = (q.x / f.width - p.x.signum() * (f.eye - 0.60)) * 4.;
    let y = (q.y - 123.24) * 4.;
    [center + x, 160. + y].map(|v| (v * 256.).round() as u16)
}

pub(super) fn mouth_radius(s: &Shape) -> f32 {
    face_shape(s).width * lip_width(s) * 0.001
}

fn lip_width(s: &Shape) -> f32 {
    let width = [27.2, 25.5, 28.1, 26.5][(s.index / 2) % 4];
    let width = if let Some(build) = s.build {
        width - 0.70 * build.frame
    } else {
        width
    };
    if s.closeup {
        width + [0., -0.86, 0.43, -0.31, 0.71][s.index % 5]
    } else {
        width
    }
}

// The midline of the wet seal follows the offset tubercle. The two
// lateral peaks and turns at the corners have different lengths and
// heights. Use the same curve for the rolls, oral lining and enamel.
fn lip_line(s: &Shape, u: f32) -> f32 {
    if s.closeup {
        let g = |c: f32, w: f32| (-((u - c) / w).powi(2)).exp();
        return 50.14 - 1.20 * u * u + 0.34 * u + 0.27 * u * u * u - 0.42 * g(-0.027, 0.21)
            + 0.22 * g(0.338, 0.19)
            + 0.16 * g(-0.285, 0.21)
            - 0.14 * g(0.74, 0.18)
            + 0.10 * g(-0.79, 0.16);
    }
    50.6 - 2.3 * u * u + 0.62 * u - 0.81 * (-(u * 4.7).powi(2)).exp()
        + 0.37 * (-((u.abs() - 0.31) * 5.8).powi(2)).exp()
}

// Shape the oral vestibule independently of the lip seal. The anterior
// teeth follow the dental arch, with the lower incisors set behind the
// upper ones. Only the mandibular row and tongue turn with the jaw.
fn oral_cavity(m: &mut Mesh, s: &Shape, f: &Face) {
    let half = lip_width(s);
    let arch = |x: f32| f.depth(0., 50.) - 4.1 - 0.026 * x * x;
    m.joint(s.head);
    m.part("mouth");
    surface(m, 32, 8, |t, v| {
        let u = 2. * t - 1.;
        let x = half * u;
        let y = 47. + (v * 2. - 1.) * (15. - 7. * u * u);
        let z = arch(x) - 24. + 22. * u.powi(4) + 3. * (2. * v - 1.).powi(2);
        (f.pt(x, y, z), Paint::Solid(Vec3::new(0.14, 0.047, 0.054)))
    });
    // A narrow return just behind the upper lip closes the slit at rest.
    // Leave the opening below it clear for the moving jaw.
    m.part("mucosa");
    surface(m, 54, 3, |t, v| {
        let u = 2. * t - 1.;
        let y = lip_line(s, u) - 0.32 + v * 1.3;
        let z = -0.64 - 2.65 * u.powi(4) - 1.6 * (1. - v).powi(2);
        (
            f.front(half * u, y, z),
            Paint::Solid(Vec3::new(0.36, 0.15, 0.14)),
        )
    });
    for upper in [true, false] {
        let direction = if upper { 1. } else { -1. };
        let inset = if upper { 0. } else { 2.45 };
        m.joint(if upper { s.head } else { 6 });
        m.part(if upper { "gingiva.T" } else { "gingiva.B" });
        surface(m, 32, 4, |t, v| {
            let x = 22. * (2. * t - 1.);
            let y = 48. + direction * 6.1 + 5. * (v - 0.5);
            let z = arch(x) - inset - 1.25 - 1.4 * (2. * v - 1.).powi(2);
            (f.pt(x, y, z), Paint::Solid(Vec3::new(0.40, 0.18, 0.17)))
        });
        m.part(if upper { "enamel" } else { "enamel.lower" });
        let crowns = if upper {
            [(4.1, 4.04, 0.0), (11.45, 3.24, 0.51), (17.45, 2.71, 0.29)]
        } else {
            [(2.9, 2.84, 0.0), (8.9, 3.05, 0.27), (15.06, 3.02, 0.48)]
        };
        for side in [-1., 1.] {
            for (cx, w, rise) in crowns {
                // Each crown turns away from the dental midline. Keep a
                // broad incisal edge, with a softer bevel at the distal corner.
                let variance = (cx * 0.42 + side * 1.31 + s.index as f32 * 1.76).sin();
                surface(m, 12, 9, |t, v| {
                    let u = 2. * t - 1.;
                    let r = if upper { v } else { 1. - v };
                    let x = side * cx + u * w * (1. - 0.053 * (2. * r - 1.).powi(4));
                    let tip = if cx > 14. {
                        0.92 * u * u
                    } else {
                        (0.32 + 0.095 * u * side) * u.powi(4)
                    };
                    let y = 48.13
                        + 0.09 * side
                        + direction * (0.12 + 0.17 * variance + rise + tip + 7.1 * r);
                    let z = arch(x) - inset - 0.36 * u * u + 0.09 * variance * u
                        - 0.28 * u.powi(6)
                        - 0.45 * (1. - r).powi(4)
                        - 2.6 * r.powi(4);
                    let tint = (1. - cx * 0.015) * (1. - 0.14 * r - 0.07 * u * u);
                    (
                        f.pt(x, y, z),
                        Paint::Solid(Vec3::new(0.82, 0.77, 0.68) * tint),
                    )
                });
            }
        }
    }
    m.part("tongue");
    surface(m, 24, 8, |t, v| {
        let u = 2. * t - 1.;
        let x = 17. * u;
        let y = 37. + 11. * v - 2.8 * u * u - 0.7 * (-55. * u * u).exp();
        let z = arch(x) - 9.4 - 3.7 * (2. * v - 1.).powi(2);
        (f.pt(x, y, z), Paint::Solid(Vec3::new(0.48, 0.22, 0.22)))
    });
}

// Follow the same curved contact line through the lining and both lips.
// The two inner returns tuck behind the lip rolls. The outer edges meet
// the skin tangentially and disappear into the corners before the smile fold.
fn mouth(m: &mut Mesh, s: &Shape, f: &Face, lips: &mut Rim) {
    let half = lip_width(s);
    let lip_scale = f.landmarks.map_or(1., |l| 1. + 0.085 * l.lips + 0.048 * l.frame);
    let n = [54, 22][s.detail];
    if f.closeup && s.detail == 0 {
        oral_cavity(m, s, f);
    } else {
        m.part("mouth");
        surface(m, n, if f.closeup { 10 } else { 5 }, |t, v| {
            let u = t * 2. - 1.;
            let a = 1. - u * u;
            let y = lip_line(s, u) + (v * 2. - 1.) * 3.7 * a;
            let seal = if f.closeup {
                3.15 * a * (-((v - 0.5) / 0.09).powi(2)).exp()
            } else {
                0.
            };
            (
                f.front(u * half, y, -3.9 * a + 0.24 + seal),
                Paint::Solid(s.skin * Vec3::new(0.29, 0.13, 0.16)),
            )
        });
        if s.detail == 0 {
            // A partial upper arch, ending below the lip seal and behind it.
            // Its lateral teeth turn away and receive less indirect light.
            m.part("enamel");
            for sign in [-1., 1.] {
                for (cx, w, h) in [(4.1, 4.05, 4.8), (11.4, 3.2, 4.2), (17.2, 2.5, 3.5)] {
                    surface(m, 8, 4, |t, v| {
                        let u = 2. * t - 1.;
                        let x = sign * cx + u * w * (0.92 + v * 0.08);
                        let y = lip_line(s, x / half) - h
                            + 0.22 * sign
                            + v * (h + 1.4)
                            + u.powi(4) * 0.51;
                        let z = -1.8 - 0.33 * u * u - 0.29 * (1. - v).powi(3);
                        (
                            f.front(x, y, z),
                            Paint::Solid(Vec3::new(0.68, 0.62, 0.55) * (1. - cx * 0.013)),
                        )
                    });
                }
            }
        }
    }
    for (upper, name) in [(true, "lip.T"), (false, "lip.B")] {
        m.part(name);
        m.joint(if upper { s.head } else { 6 });
        let joined = lips.joined();
        patch(
            m,
            n,
            [16, 7][s.detail],
            joined.then_some((&mut *lips, upper)),
            |t, v| {
                let u = 2. * t - 1.;
                let a = (1. - u * u).max(0.);
                let r = if upper { v } else { 1. - v };
                // Carry the welded side across the full cross section
                // instead of ending all rows at one vertex.
                let x = if joined {
                    half * (u - 0.047 * u.powi(5) * (1. - r))
                } else {
                    half * u
                };
                let roll = ((r - 0.18) / 0.82).max(0.);
                let inner = (1. - r / 0.18).max(0.);
                let pad = |x: f32, w: f32| (-((u.abs() - x) / w).powi(2)).exp();
                let (height, volume, pigment) = if upper {
                    (
                        6.5 + 1.3 * pad(0.24, 0.19) - 0.56 * pad(0., 0.14),
                        2.35 + 0.78 * pad(0., 0.21),
                        Vec3::new(0.84, 0.67, 0.75),
                    )
                } else {
                    (
                        -8.45 + u * 0.48,
                        2.8 + 0.56 * pad(0.29, 0.28),
                        Vec3::new(0.98, 0.78, 0.88),
                    )
                };
                let volume = volume * lip_scale;
                let y =
                    lip_line(s, u) + a * (height * lip_scale * roll + height.signum() * (0.09 - 0.07 * inner));
                let fullness = (1. - roll).powi(2) * (1. + 3.8 * roll);
                let depth = a * (volume * fullness - 4.9 * inner * inner) - 0.15;
                let (y, depth) = if f.closeup {
                    // Vary the bow, corner fullness and paired lower pads
                    // independently. Keep the same anatomical contact line
                    // on each side of the opening.
                    let shape = [0., 0.72, -0.76, 0.34, -0.43, 1., -1.][s.index % 7];
                    let skew = [0.6, -0.5, 0.2, -0.9, 0.9][s.index % 5];
                    let g = |c: f32, w: f32| (-((u - c) / w).powi(2)).exp();
                    let (span, lobe, contact, crest) = if upper {
                        let bow = 0.225 + 0.029 * shape;
                        (
                            7.18 + 0.59 * shape
                                + (1.81 + 0.43 * skew) * g(bow - 0.026, 0.16)
                                + (1.81 - 0.41 * skew) * g(-bow - 0.029, 0.19)
                                - 0.69 * g(-0.03, 0.125)
                                + 0.86 * g(0.54, 0.28)
                                + 1.12 * g(-0.61, 0.23),
                            0.68 * g(-0.02, 0.19) + 0.63 * g(0.47, 0.21) + 0.32 * g(-0.4, 0.24),
                            0.15 + 0.03 * g(0.42, 0.19) - 0.02 * g(-0.18, 0.24),
                            3.46 + 0.36 * g(0.41, 0.26) - 0.24 * g(-0.44, 0.25),
                        )
                    } else {
                        (
                            -10.04 - 0.45 * skew - 0.92 * g(-0.38, 0.26) - 0.52 * g(0.26, 0.25)
                                + 0.78 * g(0.68, 0.18)
                                + 0.53 * g(-0.76, 0.15)
                                + 0.22 * u,
                            (0.56 + 0.23 * skew) * g(-0.36, 0.25)
                                + (0.56 - 0.23 * skew) * g(0.29, 0.23)
                                - 0.31 * g(-0.02, 0.12),
                            -0.21 - 0.04 * g(0.22, 0.28) + 0.03 * g(-0.39, 0.19),
                            4.82 + 0.29 * g(-0.33, 0.28) - 0.28 * g(0.42, 0.27),
                        )
                    };
                    let border = a * (1. + 0.32 * u * u + 0.37 * u.powi(4));
                    let y = lip_line(s, x / half)
                        + border * span * lip_scale * roll
                        + a.sqrt() * contact * (0.59 - 0.28 * inner);
                    let skirt = (1. - roll).powi(2) * (1. + crest * roll + 1.75 * roll * roll);
                    let recess = if upper {
                        0.
                    } else {
                        0.78 * (-11. * roll).exp()
                    };
                    let depth = if joined {
                        // A short, shared crease replaces the pole at each
                        // corner. The upper pad projects over the lower
                        // return and both sink into the same corner pocket.
                        let side = u.powi(4);
                        let pad = if upper { 0.93 } else { 0.78 };
                        let fullness = a * (1. + pad * u * u) * (1. - 0.38 * side);
                        // Sculpt the wet-to-dry turn in depth. It must fade
                        // before the welded margin and the shared corner,
                        // leaving the two contact edges free to articulate.
                        let ramp = 16. * roll.powi(2) * (1. - roll).powi(2);
                        let pads = if upper {
                            let peaks = g(0.20, 0.13) + 0.84 * g(-0.27, 0.15);
                            0.47 * peaks + 0.26 * g(-0.02, 0.12) - 0.21 * g(0.62, 0.18)
                        } else {
                            (0.36 + 0.13 * skew) * g(0.28, 0.21)
                                + (0.36 - 0.13 * skew) * g(-0.36, 0.24)
                                - 0.17 * g(0.01, 0.15)
                        };
                        let crest = if upper { 0.72 } else { 0.63 };
                        let rim = (-((roll - crest) / 0.16).powi(2)).exp();
                        let profile = (volume + lobe + 0.31 * shape) * skirt
                            + (0.29 - recess) * (1. - roll * roll * (3. - 2. * roll))
                            + ramp * (pads + 0.19 * rim);
                        let corner = g(0.89, 0.11) + 0.86 * g(-0.87, 0.14);
                        let pocket = (1. - roll).powi(2) * side * (0.89 + 0.42 * inner)
                            + 0.44 * corner * (1. - roll).powi(3) * (1. - u * u);
                        fullness * (profile - (1.95 - 0.72 * side) * inner * inner) - pocket
                    } else {
                        a * ((volume + lobe) * skirt + 0.31
                            - recess
                            - 4.9 * inner * inner
                            - 1.09 * roll.powi(9))
                            - 0.56 * u.powi(12)
                    };
                    (y, depth)
                } else {
                    (y, depth)
                };
                let tint = pigment.lerp(Vec3::ONE, roll.powi(2)) * (1. - inner * 0.42);
                (f.front(x, y, depth), Paint::Solid(s.skin * tint))
            },
        );
    }
}

// Keep the nasal vestibule a continuous pocket in the facial skin. Work
// after fitting and subdivision so that the tight turn at the alar rim
// cannot shift the septum or fold the projected triangles over each other.
pub(super) fn nasal_width(s: &Shape) -> f32 {
    let f = face_shape(s);
    f.width * f.nose_width
}

pub(super) fn nasal_vaults(s: &Shape, m: &mut Mesh) {
    let f = face_shape(s);
    let phase = s.index as f32 * 2.39996;
    let width = f.width * f.nose_width;
    let contour = |p: Vec3| {
        let x = (p.x * 1000. + 0.64 * f.width) / width;
        let side = x.signum();
        let dx = x.abs() - 9.95 - 0.21 * (phase + side).sin();
        let u = dx / (4.53 + 0.29 * (phase + 0.6 * side).sin());
        // The sill rises towards the outer wing. Pinch the medial
        // corner where it meets the columella, rounding the outer end.
        let y = 1613.12 + side * 0.13 + (0.32 + 0.065 * phase.sin()) * dx - 0.39 * u * u;
        let height = 1.91 + 0.19 * (phase + 0.54 * side).cos() + 0.25 * u;
        (u, (p.y * 1000. - y) / height.max(1.))
    };
    // Split both sides of every long edge crossing the rim. One shared
    // midpoint retains the original head weight and continuous UV surface.
    let mut mids = std::collections::HashMap::new();
    let mut triangles = Vec::with_capacity(m.indices.len() + 3600);
    for tri in m.indices.chunks_exact(3) {
        if m.points[tri[0] as usize].part != "nose" {
            triangles.extend_from_slice(tri);
            continue;
        }
        let corners = [tri[0], tri[1], tri[2]];
        let indices = [0, 1, 2].map(|i| {
            let a = corners[i];
            let b = corners[(i + 1) % 3];
            let l = &m.points[a as usize];
            let r = &m.points[b as usize];
            let p = (l.p + r.p) * 0.5;
            if !(1.606..1.621).contains(&p.y)
                || p.x.abs() > 0.021
                || (l.p - r.p).truncate().length_squared() < 0.00045_f32.powi(2)
            {
                return None;
            }
            let (u, v) = contour(p);
            if u * u + v * v > 3.45 {
                return None;
            }
            let w = l.w;
            Some(*mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                let id = m.points.len() as u32;
                m.points.push(super::Point {
                    p,
                    w,
                    paint: Paint::Skin(1.),
                    part: "nose".into(),
                });
                id
            }))
        });
        super::refine::split(corners, indices, &mut triangles);
    }
    m.indices = triangles;
    for point in &mut m.points {
        if point.part != "nose" || !(1.606..1.621).contains(&point.p.y) {
            continue;
        }
        let (u, v) = contour(point.p);
        let radius = (u * u + v * v).sqrt();
        if radius > 1.9 {
            continue;
        }
        // The superior rim rolls out from the wing. The sill rolls in
        // more gradually, leaving a distinct inner wall in a low view.
        let outer = ((v + 0.9) * 0.52).clamp(0., 1.);
        let lip = (0.21 + 1.13 * outer) * (-((radius - 1.15) / 0.31).powi(2)).exp();
        let t = ((1.11 - radius) / (0.77 - 0.22 * outer)).clamp(0., 1.);
        let pocket = t * t * (3. - 2. * t);
        let depth = (6.62 + 1.32 * v + 0.5 * u) * pocket;
        point.p.z += 0.001 * f.nose_length * (lip - depth);
        // The curved wall already occludes the studio light. Leave a
        // warm bounce at the floor and less pigment on the rolled sill.
        point.paint = Paint::Skin(1. - (0.38 + 0.14 * outer) * pocket * pocket);
    }
}

fn nose_and_mouth(m: &mut Mesh, s: &Shape, f: &Face, lips: &mut Rim) {
    m.joint(s.head);
    m.part("nostril");
    if s.detail <= 1 && !(s.closeup && s.detail == 0) {
        for k in [-1., 1.] {
            // The inner shadow follows the actual depression in the alar rim.
            surface(m, [18, 8][s.detail], [6, 2][s.detail], |t, v| {
                let u = t * 2. - 1.;
                let x = (k * 9.5 + u * 3.71) * f.nose_width - 0.64;
                let y = 79. + k * u * 1.06 + (2. * v - 1.) * (1. - u * u).sqrt() * 1.39;
                (
                    f.front(x, y, if s.detail == 0 { 1.34 } else { 3.6 }),
                    Paint::Skin(0.32 + 0.20 * (u * u + (2. * v - 1.).powi(2))),
                )
            });
        }
    }
    if f.fitted && s.detail <= 1 {
        mouth(m, s, f, lips);
        return;
    }
    let n = [48, 16, 8][s.detail];
    let half = [26., 24., 27., 25.][(s.index / 2) % 4];
    let half = if s.build.is_some() { lip_width(s) } else { half };
    let mid = |u: f32| {
        49.85 + 0.47 * u * u + 0.44 * u - 0.62 * (-(u * 4.).powi(2)).exp()
            + 0.35 * (-((u.abs() - 0.31) * 4.6).powi(2)).exp()
    };
    let edge = |u: f32| (1.0 - u * u).max(0.0).powf(0.89);
    m.part("mouth");
    surface(m, n, 2, |t, v| {
        let u = t * 2. - 1.;
        (
            f.front(
                u * half,
                mid(u) + (v * 2. - 1.) * 2.6 * edge(u),
                1.46 * edge(u) + 0.26,
            ),
            Paint::Solid(s.skin * Vec3::new(0.34, 0.20, 0.21)),
        )
    });
    for (top, name) in [(true, "lip.T"), (false, "lip.B")] {
        m.joint(if top { s.head } else { 6 });
        m.part(name);
        surface(m, n, [10, 4, 2][s.detail], |t, v| {
            let u = t * 2. - 1.;
            let a = edge(u);
            let r = if top { v } else { 1. - v };
            let bow = 5.31 + 0.98 * (-((u.abs() - 0.24) * 5.6).powi(2)).exp()
                - 0.34 * (-(u * 7.).powi(2)).exp();
            let y = mid(u) + a * (if top { 0.24 + r * bow } else { -0.30 - r * 7.1 });
            let volume = if top {
                1.65 + 0.64 * (-(u * 5.).powi(2)).exp()
            } else {
                2.58 - 0.27 * (-(u * 7.).powi(2)).exp()
            };
            let bulge = 2.26 * (1. - r * r) + volume * (r * std::f32::consts::PI).sin();
            let color = if top {
                Vec3::new(0.84, 0.65, 0.79)
            } else {
                Vec3::new(0.98, 0.79, 0.95)
            };
            (
                f.front(half * u, y, 0.41 + bulge * a),
                Paint::Solid(s.skin * color.lerp(Vec3::ONE, 0.41 * r.powi(4))),
            )
        });
    }
}

// The visible surface is the envelope of the overlapping locks. A
// ribbon's own normal can turn into the head as the guide twists. Keep
// its tangential variation without lighting it like a separate tube.
pub(super) fn comb_normals(s: &Shape, m: &Mesh, normals: &mut [Vec3]) {
    if !s.closeup || s.detail > 1 {
        return;
    }
    let locks = s.portrait_hair.resolve(s.index) != crate::PortraitHair::Source;
    if !locks && s.index != 0 {
        return;
    }
    // Approximate the combed crown by an ellipsoid about the parietal
    // section. The gradient scales by the inverse squared radii.
    let center = s.chin + Vec3::new(0., 0.139, -0.009);
    let axes = Vec3::new(0.090, 0.115, 0.112);
    let gradient = (axes * axes).recip();
    for (point, n) in m.points.iter().zip(normals) {
        let relief = match point.part.as_str() {
            "hair.portrait" if point.p.y > 1.67 && point.p.z > 0.04 => 0.44,
            "hair" | "hair.swept" if !locks => 0.18,
            "hair.flow" | "hair.fade" => 0.31,
            // Preserve the separate fine fibres along the hairline.
            _ => continue,
        };
        let outward = ((point.p - center) * gradient).normalize_or_zero();
        let local = n.normalize_or_zero();
        let tangent = local - outward * local.dot(outward);
        *n = (outward + relief * tangent).normalize_or_zero();
    }
}

// These paired vertices are also the editable groom guides. Keep the
// two edges of each ribbon at every sample, even at the tapered ends.
fn hair_ribbon(m: &mut Mesh, kind: &str, tint: f32, at: impl Fn(f32, f32) -> Vec3) {
    m.part(kind);
    let first = m.points.len() as u32;
    for i in 0..=14 {
        let t = i as f32 / 14.;
        for edge in [-1., 1.] {
            m.point(at(edge, t), Paint::Hair(tint * (0.78 + t * 0.32)));
        }
        if i > 0 {
            let a = first + 2 * (i - 1);
            m.indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }
    m.part("hair");
}

// Sweep an oval along a cubic guide. Varying the section along the guide
// lets a curl lift off the scalp, turn and taper into a pointed end.
fn lock(m: &mut Mesh, f: &Face, curve: [[f32; 3]; 4], radius: [f32; 2], tint: f32) {
    let swept = m.part == "hair.swept";
    let [a, b, c, d] = curve.map(Vec3::from);
    let (n, k) = [(12, 14), (8, 8), (6, 5), (4, 3)][m.detail];
    let on_guide = |u: f32, t: f32, lift: f32| {
        let v = 1.0 - t;
        let center = a * v * v * v + b * 3.0 * t * v * v + c * 3.0 * v * t * t + d * t * t * t;
        let tangent = ((b - a) * v * v + (c - b) * 2.0 * t * v + (d - c) * t * t).normalize();
        let normal = tangent.cross(Vec3::Z).normalize();
        let lateral = normal.cross(tangent);
        let twist = if swept {
            0.41 * t + 0.13 * (t * 5. + a.z * 0.07).sin()
        } else {
            0.
        };
        let (sn, cs) = (TAU * u + twist).sin_cos();
        let taper = (std::f32::consts::PI * t).sin().max(0.).sqrt() * (1.0 - 0.47 * t);
        let p =
            center + (normal * sn * (radius[0] + lift) + lateral * cs * (radius[1] + lift)) * taper;
        f.pt(p.x, p.y, p.z)
    };
    surface(m, n, k, |u, t| {
        let streak = 1.0 + 0.12 * (u * TAU * 3.).cos();
        (
            on_guide(u, t, 0.),
            Paint::Hair(tint * streak * (0.80 + 0.30 * t)),
        )
    });
    if swept && m.detail == 0 {
        let count = if radius[0] > 10. { 19 } else { 9 };
        for j in 0..count {
            let phase = j as f32 * 2.399963 + a.z * 0.15;
            let length = 0.82 + 0.14 * phase.cos();
            let loose = j % 8 == 3;
            let value = tint * (0.99 + 0.29 * (phase * 7.).sin());
            hair_ribbon(m, "hair.flow", value, |edge, t| {
                let arch = (t * std::f32::consts::PI).sin().max(0.);
                let half = if loose { 0.004 } else { 0.014 };
                let u = phase / TAU
                    + 0.023 * (t * 4. + phase).sin()
                    + edge * half * (0.13 + 0.87 * arch);
                let loft = if loose { 3.6 } else { 1.5 };
                let lift = loft * arch + 0.75 * (phase + t * 8.).sin();
                on_guide(u, 0.028 + t * length, lift)
            });
        }
        return;
    }
    // Tapered ribbons feather the parting, temples and silhouette at close
    // range. They turn with their guide rather than facing the camera.
    if m.detail == 0 {
        let count = if radius[0] > 15. { 34 } else { 14 };
        for j in 0..count {
            let phase = j as f32 * 2.399963 + a.x * 0.019;
            let flyaway = j % 7 == 0;
            let half = if flyaway { 0.0023 } else { 0.009 };
            let value = [0.74, 1.3, 1.05, 1.59, 0.88, 1.14][j % 6];
            surface(m, 1, 14, |edge, t| {
                let arch = (t * std::f32::consts::PI).sin().max(0.);
                let u =
                    phase / TAU + 0.032 * (phase + t * 3.4).sin() + (edge * 2. - 1.) * half * arch;
                let length = 0.85 + phase.cos() * 0.11;
                let lift = (if flyaway { 7.0 } else { 2.6 }) * arch + (phase + t * 8.0).sin();
                (
                    on_guide(u, 0.035 + t * length, lift),
                    Paint::Hair(tint * value),
                )
            });
        }
    }
}

// Rowan's cut follows the head sections at the temples, occiput and
// nape. Grow the side panels back over the ear and towards the crown.
fn swept_cut(m: &mut Mesh, s: &Shape, f: &Face) {
    let border = |angle: f32| {
        let (sn, cs) = angle.sin_cos();
        let irregular = 1.6 * (angle * 9. + 0.4).sin() + 0.8 * (angle * 17.).cos();
        let line = if cs > 0. {
            137. + 49. * cs.powf(0.6) - 6. * (sn * 5.).cos() + 3. * sn
        } else {
            137. + 67. * cs + 3. * (sn * 6.).sin()
        } + irregular;
        if s.closeup {
            let peak = (-((sn - 0.10) / 0.16).powi(2)).exp();
            line + cs.max(0.) * (5.5 - 2.8 * peak + 1.2 * (angle * 26.).sin())
        } else {
            line
        }
    };
    let scalp = |angle: f32, t: f32, lift: f32| {
        let (sn, cs) = angle.sin_cos();
        let line = border(angle);
        let a = FRAC_PI_2 * t;
        let y = line + (261. - line) * a.sin();
        let [cz, rx, rz] = f.section(y.min(247.));
        let narrowing = if y > 247. {
            ((261. - y) / 14.).max(0.).sqrt()
        } else {
            1.
        };
        let root = ((t * 10.).clamp(0., 1.) * FRAC_PI_2).sin();
        let radius = root
            * (8.8 + 0.54 * (angle * 8. - t * 7.).sin() + 0.31 * (angle * 15. - t * 9.).cos())
            - 1.7
            + lift;
        let radius = if s.closeup {
            // Let the fine roots emerge before the solid undercoat.
            // Recess its lip most at the forehead and side of the part.
            let front = cs.max(0.) * (1. - (t * 5.).clamp(0., 1.)).powi(2);
            radius
                - front * (6.8 + 1.4 * (angle * 23. - 0.7).sin())
                - (1. - (t * 7.).min(1.)) * (2.6 + 1.1 * (angle * 31.).sin())
                - temporal_recess(angle, y) * (1. - (t * 4.).min(1.)).powi(2)
        } else {
            radius
        };
        let x = sn * (rx + radius) * narrowing;
        let bulge = if cs > 0. { 1. + 0.18 * sn * sn } else { 1. };
        let z = cz + cs * (rz + radius) * narrowing * bulge;
        // Recess the undercoat along the curved part to expose its roots.
        let split = ((z - 42.) / 30.).clamp(0., 1.)
            * (-((x - 43. + (y - 190.) * 0.14) / 4.1).powi(2)).exp();
        f.pt(x - 2. * split, y + lift * t * t, z - 5. * split)
    };
    let (n, k) = if s.closeup && s.detail == 0 {
        (128, 23)
    } else {
        [(76, 18), (32, 10), (16, 6), (8, 4)][s.detail]
    };
    surface(m, n, k, |u, t| {
        let a = TAU * u;
        (scalp(a, t, 0.), Paint::Hair(0.68 + 0.29 * t))
    });
    if s.detail == 3 {
        return;
    }
    // Stagger the roots and vary the width, crest and fall of each
    // section. A low front fringe crosses below the main swept wave.
    let waves = [
        (
            [
                [34., 186., 78.],
                [45., 266., 119.],
                [-75., 267., 99.],
                [-87., 157., 39.],
            ],
            [15., 20.],
        ),
        (
            [
                [34., 207., 56.],
                [29., 281., 83.],
                [-81., 275., 69.],
                [-92., 167., -3.],
            ],
            [17., 23.],
        ),
        (
            [
                [31., 221., 31.],
                [15., 275., 47.],
                [-64., 286., 24.],
                [-86., 154., -38.],
            ],
            [16., 22.],
        ),
        (
            [
                [28., 232., 13.],
                [15., 284., 24.],
                [-65., 252., -36.],
                [-76., 139., -72.],
            ],
            [15., 19.],
        ),
        (
            [
                [18., 231., -19.],
                [-7., 273., -36.],
                [-52., 250., -74.],
                [-53., 136., -90.],
            ],
            [13., 20.],
        ),
        (
            [
                [52., 184., 66.],
                [71., 233., 82.],
                [99., 190., 34.],
                [85., 130., 4.],
            ],
            [16., 21.],
        ),
        (
            [
                [51., 199., 54.],
                [81., 239., 51.],
                [101., 178., -2.],
                [86., 119., -43.],
            ],
            [13., 18.],
        ),
        (
            [
                [35., 187., 79.],
                [34., 234., 119.],
                [-74., 228., 96.],
                [-84., 156., 21.],
            ],
            [16., 19.],
        ),
        (
            [
                [37., 189., 80.],
                [26., 217., 119.],
                [-52., 190., 114.],
                [-75., 155., 58.],
            ],
            [10., 11.],
        ),
        (
            [
                [27., 191., 83.],
                [1., 215., 127.],
                [-57., 182., 108.],
                [-71., 166., 67.],
            ],
            [6., 8.],
        ),
        (
            [
                [-39., 202., 83.],
                [-83., 198., 82.],
                [-98., 177., 66.],
                [-84., 131., 32.],
            ],
            [8., 11.],
        ),
        (
            [
                [33., 192., 79.],
                [44., 266., 126.],
                [-42., 285., 113.],
                [-79., 199., 67.],
            ],
            [7., 10.],
        ),
        (
            [
                [39., 196., 74.],
                [51., 247., 115.],
                [2., 251., 128.],
                [-58., 193., 84.],
            ],
            [8., 9.],
        ),
        (
            [
                [54., 183., 62.],
                [69., 218., 82.],
                [94., 190., 62.],
                [84., 141., 26.],
            ],
            [7., 12.],
        ),
        (
            [
                [27., 207., 61.],
                [-5., 273., 99.],
                [-62., 283., 53.],
                [-89., 176., 21.],
            ],
            [9., 10.],
        ),
        // Support the short fringe where it crosses the left temple.
        (
            [
                [35., 185., 76.],
                [25., 228., 112.],
                [-64., 216., 104.],
                [-80., 148., 31.],
            ],
            [14., 18.],
        ),
        (
            [
                [-27., 194., 89.],
                [-57., 209., 98.],
                [-85., 182., 78.],
                [-84., 151., 27.],
            ],
            [9., 11.],
        ),
    ];
    for (i, (curve, radius)) in waves.into_iter().enumerate() {
        if (s.detail == 2 && !matches!(i, 0 | 2 | 5 | 8)) || (s.detail == 1 && i > 10 && i != 15) {
            continue;
        }
        let mut curve: [[f32; 3]; 4] = curve;
        let mut radius = radius;
        if s.closeup {
            // Break up the broad tubular sections. The main wave lies
            // close to the crown and the loose ends cross its direction.
            let fine = radius[0] <= 10.;
            radius[0] *= if fine { 0.66 } else { 0.83 };
            radius[1] *= if fine { 0.74 } else { 0.88 };
            let phase = i as f32 * 2.399963;
            if curve[0][2] > 50. && curve[0][0] > 0. {
                // Fan away from a narrow common part. Leave the front
                // hairline anchored while the two banks lift and turn.
                let bank = if curve[0][0] > 45. { 1. } else { -1. };
                curve[0][0] += (42. + 2.2 * bank - curve[0][0]) * 0.54;
                curve[0][2] -= 4. + 2. * phase.cos();
                curve[1][0] -= 6. * bank;
                curve[1][2] += 3. * bank - 4.6;
                // Stagger the outer arcs so the banks do not form a
                // single raised rim across the forehead.
                curve[1][1] += 3.5 * phase.sin();
                curve[2][1] -= 3. * phase.cos();
            }
            for point in &mut curve[1..3] {
                point[1] -= (point[1] - 235.).max(0.) * 0.16 + 2.2 * phase.cos();
                point[2] += 2.7 * phase.sin() - (point[2] - 100.).max(0.) * 0.17;
            }
        }
        if s.closeup && matches!(i, 8 | 9) {
            // Curl the bottom locks into the hairline at the left temple.
            curve[2][1] += if i == 8 { 12. } else { 5. };
            curve[2][2] -= if i == 8 { 3. } else { 6. };
            curve[3][1] += 10.;
            curve[3][2] -= 9.;
        }
        m.part("hair.swept");
        lock(m, f, curve, radius, [1.05, 1.2, 0.97, 1.12, 0.91][i % 5]);
    }
    for side in [-1., 1.] {
        m.part("hair.swept");
        lock(
            m,
            f,
            [
                [side * 81., 175., 26.],
                [side * 94., 159., 27.],
                [side * 88., 127., 28.],
                [side * 80., 104. + 2. * side, 20.],
            ],
            [6., 10.],
            0.87,
        );
    }
    if s.detail != 0 {
        return;
    }
    if s.closeup {
        hairline(m, f, border);
    }
    // Carry each guide through the whole whorl. Adjacent ribbons share
    // the sweep so short nape tufts can grow in the space between them.
    for i in 0..144 {
        let phase = i as f32 * 2.399963;
        let angle = (i as f32 + 0.08 * phase.sin()) * TAU / 144.;
        let height = 0.987 + 0.009 * phase.sin();
        let fringe = ((angle.cos() - 0.28) * 3.).clamp(0., 1.);
        let end = -0.012 + 0.012 * phase.cos() + 0.21 * fringe;
        hair_ribbon(m, "hair.fade", 0.91 + 0.08 * phase.sin(), |edge, t| {
            let r = height + (end - height) * t;
            let a = angle - r * (0.29 * angle.sin() + 0.7 * r) + 0.013 * (phase + 5. * t).sin()
                - edge * (0.019 - 0.012 * t * t);
            let lift = 0.62 + 0.48 * phase.sin() + 0.68 * (t * 6.1 + phase).sin();
            scalp(a, r, lift)
        });
    }
}

// The fitted parietal arch falls inside the unshaped skull sections.
// Sink the undercoat and its guides together along the temporal line.
fn temporal_recess(angle: f32, y: f32) -> f32 {
    let (sn, cs) = angle.sin_cos();
    let temple = (-((sn.abs() - 0.67) / 0.35).powi(2)).exp();
    (1.2 + 7.5 * temple) * cs.max(0.) * ((y - 146.) / 31.).clamp(0., 1.)
}

// The fine perimeter grows along the same cross sections as the skin.
// Each strip starts below the surface, turns out of it and disappears
// into a thicker lock. Keep the six intervals for the editable groom.
fn hairline(m: &mut Mesh, f: &Face, border: impl Fn(f32) -> f32) {
    m.part("hair.root");
    // Scatter follicles independently in both directions. A regular pitch
    // in either dimension reads as a row of teeth below the side sweep.
    let mut state = 417u32;
    let mut sample = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    for i in 0..320 {
        let phase = TAU * sample();
        let a = (i as f32 + 3. * sample() - 161.) * (2.98 / 320.);
        let side = a.signum();
        let temple = ((a.abs() - 0.85) / 0.56).clamp(0., 1.);
        let short = sample() < 0.21;
        let margin = 1.4 + 1.6 * (a * 18.).sin() + 8.6 * sample() + if short { 2.4 } else { 0. };
        let h = border(a) - margin - 25. * temple.powi(3);
        let span = (if short { 7. } else { 16. }) + 7. * sample() + 17. * temple;
        let spread = ((a - 0.47) * 8.).tanh();
        let comb = (0.08 + 0.17 * sample()) * spread * (1. - temple) + 0.08 * side * temple;
        let width = (0.00044 + 0.00045 * sample()) * if short { 0.68 } else { 1. };
        let dye = 1.15 + 0.63 * sample();
        surface(m, 1, 6, |edge, t| {
            let arch = (t * 2. * FRAC_PI_2).sin();
            let u = a + comb * t + 0.036 * arch * (phase + 2. * t).sin();
            let y = h + span * t;
            let [cz, rx, rz] = f.section(y);
            let depth = -4.1 * (1. - t).powi(6) + arch * (2.7 + 1.13 * phase.sin()) + t
                - temporal_recess(u, y) * (1. - 0.3 * t);
            let half = width * (0.17 + 0.83 * arch);
            let (sn, cs) = (u + (2. * edge - 1.) * half).sin_cos();
            let p = f.pt(
                sn * (rx + depth),
                y,
                cz + cs * (rz + depth) * (1. + 0.18 * sn * sn),
            );
            (p, Paint::Hair(dye))
        });
    }
    m.part("hair");
}

// The guides use the original cap's frame. Seat the first rows on the
// narrower sculpted forehead before applying the common head deformation.
fn seat_locks(
    cut: &mut crate::portrait_hair::Cut,
    mesh: &Mesh,
    s: &Shape,
    f: &Face,
    center: Vec3,
    radii: Vec3,
) {
    let forehead = super::strands::skin_depth(mesh, 1.67, 1.75);
    // Each complete guide starts at zero and ends at one. The reduced
    // strip list omits flyaways and can split a long guide mid-shaft.
    for rows in cut.vertices.chunk_by_mut(|a, b| a.root_to_tip <= b.root_to_tip) {
        let width = rows.iter().take_while(|v| v.root_to_tip == 0.).count();
        // A short fringe follows the same shift all the way to the tip.
        // Let longer locks recover their guide after the first fifth.
        let fringe = rows[0].wisp && rows.last().is_some_and(|v| v.free <= 0.05);
        for i in 0..width {
            let root = rows[i].p;
            if root.z < 0.30 || !(0.14..0.72).contains(&root.y) {
                continue;
            }
            let angle = root.x.atan2(root.z - 0.128);
            let y = 136. + 101. * root.y;
            let [_, rx, _] = f.section(y);
            let sn = angle.sin();
            let x = rx * sn * (1. - 0.16 * sn.powi(4));
            let p = f.front(x, y, 0.);
            let deformed = sculpt(p, f, false, s.female);
            let z = forehead(deformed).map_or(p.z - 0.003, |surface| {
                surface - (deformed.z - p.z) - 0.0006
            });
            let anchor = Vec3::new(x, y, (z - f.chin.z) * 1000.);
            let delta = (anchor - center) / radii - root;
            for row in rows[i..].iter_mut().step_by(width) {
                row.p += delta * if fringe { 1. } else { (1. - 5. * row.root_to_tip).max(0.) };
            }
        }
    }
}

fn portrait_hair(m: &mut Mesh, s: &Shape, f: &Face, style: crate::PortraitHair) {
    m.part("hair.portrait");
    let center = Vec3::new(0., 131., -9.);
    let radii = Vec3::new(99., 137., 127.);
    let mut cut = crate::portrait_hair::build(style, s.index, s.detail, false);
    if s.closeup {
        seat_locks(&mut cut, m, s, f, center, radii);
    }
    let first = m.points.len() as u32;
    for sample in cut.vertices {
        let p = center + radii * sample.p;
        let bank = sample.seed >> 6;
        let uv = [bank & 1, bank >> 1];
        let [u, v] = sample.uv.to_array();
        // Four padded 32px islands in the unused tile beside the shoe.
        // V always points from root to tip, even in the coarsest tier.
        let coord = |base: u16, island: u8, t: f32| {
            (base + 32 * u16::from(island) + 3) * 256 + (t * (26. * 256.)).round() as u16
        };
        let chart = [coord(192, uv[0], u), coord(64, uv[1], v)];
        m.point(f.pt(p.x, p.y, p.z), Paint::Lock(chart));
    }
    for triangle in cut.triangles {
        m.indices.extend(triangle.map(|i| first + i));
    }
}

/// Reuse the existing per-person atlas. Distant passes get the same pigment,
/// root gradient and broad lock breakup without a separate texture array.
pub(super) fn hair_tiles(atlas: &mut super::Atlas, s: &Shape) {
    for y in 0..64 {
        for x in 0..64 {
            let group = (x / 32) + 2 * (y / 32);
            let u = ((x % 32) as f32 - 2.5).clamp(0., 26.) / 26.;
            let v = ((y % 32) as f32 - 2.5).clamp(0., 26.) / 26.;
            let phase = 1.91 * group as f32;
            let flow = u + 0.048 * (7. * v + phase).sin() * v;
            let streak = (51. * flow + phase).cos() + 0.46 * (29. * flow - phase).cos();
            let tint = [0.86, 0.92, 1., 1.07][group];
            let shade = tint * (0.79 + 0.19 * v + streak * 0.06);
            let [r, g, b] = (s.hair * shade).to_array().map(|c| (255. * c).round() as u8);
            let at = 4 * ((64 + y) * 256 + 192 + x);
            for (map, pixel) in atlas.maps.iter_mut().zip([
                [r, g, b, 255],
                [(128. + streak * 7.).round() as u8, 128, 255, 255],
                [255, (182. - 9. * streak).round() as u8, 0, 255],
            ]) {
                map[at..at + 4].copy_from_slice(&pixel);
            }
        }
    }
}

fn hairstyle(m: &mut Mesh, s: &Shape, f: &Face, variant: usize) {
    m.part("hair");
    let style = s.portrait_hair.resolve(s.index);
    let cut = if style != crate::PortraitHair::Source {
        None
    } else if s.index == 0 && s.body.is_some() {
        return swept_cut(m, s, f);
    } else if s.female {
        Some([5, 4, 2, 1, 0, 5][variant % 6])
    } else {
        Some(variant % 6)
    };
    // Sweep, cropped curls, part, close fade, high knot, layered bob.
    let short = cut == Some(3);
    let big = cut == Some(1);
    let height = if short {
        129.
    } else if big {
        149.
    } else {
        137.
    };
    let width = if short {
        94.
    } else if big {
        110.
    } else {
        99.
    };
    let (n, k) = [(64, 16), (28, 10), (16, 6), (8, 4)][s.detail];
    surface(m, n, k, |u, t| {
        let (sn, cs) = (TAU * u).sin_cos();
        let hairline = if cs > 0.0 {
            133. + 60. * cs.powf(0.65) - 10. * (sn * 4.5).cos() + sn * 4.
        } else {
            133. + cs * 61.
        };
        let undercoat = s.closeup && cut.is_none();
        let front = cs.max(0.);
        let hairline = hairline + if undercoat { 11. * front } else { 0. };
        let polar = ((hairline - 131.) / height).asin();
        let (sy, ry) = (polar + (FRAC_PI_2 - polar) * t).sin_cos();
        let border = if t == 0.0 { 0.89 } else { 1.0 };
        let x = width * ry * sn * border;
        let z = -9. + ry * cs * (if short { 121. } else { 127. }) * border;
        let fade = if short || cut == Some(0) {
            0.69 + (t * 2.4).min(1.) * 0.31
        } else {
            1.0
        };
        let y = 131. + height * sy;
        // Follow the cranium where the ellipsoid would cut into a temple.
        let [cz, rx, rz] = f.section(y);
        let fit = border * ((255. - y) / 14.).clamp(0., 1.);
        let x = x.abs().max((rx + 1.8) * sn.abs() * fit).copysign(sn);
        let z = if cs > 0. {
            z.max(cz + (rz + 2.8) * cs * fit)
        } else {
            z.min(cz + (rz + 2.8) * cs * fit)
        };
        if undercoat {
            // Sink the solid layer beneath the locks' first turn. Taper the
            // recess into the crown and keep the nape closed under the hair.
            let recess = (1. - t * 2.5).max(0.) * front;
            return (f.pt(x * (1. - 0.17 * recess), y, z - 22. * recess), Paint::Hair(0.76));
        }
        (f.pt(x, y, z), Paint::Hair(fade))
    });
    if cut.is_none() {
        portrait_hair(m, s, f, style);
    }
    if s.detail == 3 {
        return;
    }
    if let Some(style) = cut {
        source_cut(m, s, f, variant, style);
    }
    beard(m, s, f, variant, n);
}

fn source_cut(m: &mut Mesh, s: &Shape, f: &Face, variant: usize, style: usize) {
    let big = style == 1;
    if style == 0 || style == 2 {
        // Broad, overlapping waves parted above one temple.
        let sign = if variant % 2 == 0 { 1.0 } else { -1.0 };
        let count = [6, 4, 2][s.detail];
        for i in 0..count {
            let t = i as f32 / (count - 1) as f32;
            let z = 82. - 134. * t;
            let h = 19. * t;
            lock(
                m,
                f,
                [
                    [sign * 47., 184. + h, z - 9.],
                    [sign * (62. - t * 54.), 268. + h, z + 42.],
                    [-sign * 82., 275. + h, z + 31.],
                    [-sign * (91. - 12. * t), 155. + h, z - 51.],
                ],
                [29., 36.],
                if i % 2 == 0 { 1.24 } else { 1.06 },
            );
        }
        lock(
            m,
            f,
            [
                [sign * 38., 184., 72.],
                [sign * 67., 247., 89.],
                [sign * 98., 185., 36.],
                [sign * 84., 124., 1.],
            ],
            [26., 34.],
            1.18,
        );
        // Under the front wave, the roots follow the hairline to the temple.
        lock(
            m,
            f,
            [
                [sign * 38., 184., 65.],
                [sign * 34., 240., 117.],
                [-sign * 74., 224., 95.],
                [-sign * 81., 156., 25.],
            ],
            [29., 33.],
            1.02,
        );
        if s.detail <= 1 {
            lock(
                m,
                f,
                [
                    [sign * 42., 195., 81.],
                    [sign * 19., 226., 133.],
                    [-sign * 64., 191., 108.],
                    [-sign * 72., 161., 56.],
                ],
                [17., 22.],
                1.32,
            );
            lock(
                m,
                f,
                [
                    [-sign * 41., 211., 83.],
                    [-sign * 83., 201., 87.],
                    [-sign * 98., 190., 70.],
                    [-sign * 84., 131., 37.],
                ],
                [11., 15.],
                1.12,
            );
        }
    }
    if big {
        // Staggered curl clusters follow the crown rather than a flat fringe.
        for row in 0..if s.detail == 0 { 3 } else { 2 } {
            let count = [15, 11, 7][row];
            for i in 0..count {
                let t = (i as f32 + row as f32 * 0.43) * TAU / count as f32;
                let (sn, cs) = t.sin_cos();
                let r = [0.96, 0.74, 0.39][row];
                let y = [161., 222., 258.][row] + cs * [38., 15., 4.][row] + (t * 5.).sin() * 7.;
                let size = 0.031 + (t * 3. + 1.8).sin() * 0.005;
                m.oval(
                    f.pt(93. * r * sn, y, 114. * r * cs - 11.),
                    Vec3::splat(size),
                    Paint::Hair(1.0 + 0.14 * (t * 4.).cos()),
                );
            }
        }
    }
    if style == 4 {
        m.oval(
            f.pt(0., 253., -77.),
            Vec3::new(0.061, 0.055, 0.065),
            Paint::Hair(1.08),
        );
        m.oval(
            f.pt(0., 233., -61.),
            Vec3::new(0.054, 0.041, 0.051),
            Paint::Hair(0.72),
        );
    }
    if style == 5 || (s.female && style == 2) {
        let end = if style == 5 { 46. } else { -39. };
        m.oval(
            f.pt(0., 114., -79.),
            Vec3::new(0.102, 0.001 * (149. - end), 0.064),
            Paint::Hair(0.93),
        );
        for side in [-1., 1.] {
            lock(
                m,
                f,
                [
                    [side * 20., 235., 36.],
                    [side * 120., 240., 80.],
                    [side * 103., 79., 45.],
                    [side * 78., end, 50.],
                ],
                [33., 54.],
                1.15,
            );
            lock(
                m,
                f,
                [
                    [side * 34., 248., -12.],
                    [side * 118., 236., -27.],
                    [side * 118., 74., -32.],
                    [side * 84., end - 17., -35.],
                ],
                [36., 62.],
                1.,
            );
        }
        if style == 5 {
            for i in -3..=3 {
                let x = i as f32 * 17.;
                lock(
                    m,
                    f,
                    [
                        [x, 228., 41.],
                        [x + 4., 217., 106.],
                        [x + 15., 174., 108.],
                        [x + 7., 157. + i as f32 * 1.7, 94. - x * x * 0.005],
                    ],
                    [17., 18.],
                    1.09,
                );
            }
        }
    }
    if s.detail == 0 && !big {
        for side in [-1., 1.] {
            lock(
                m,
                f,
                [
                    [side * 80., 180., 32.],
                    [side * 96., 161., 24.],
                    [side * 92., 119., 27.],
                    [side * 89., 102., 21.],
                ],
                [8., 13.],
                0.96,
            );
        }
    }
}

fn beard(m: &mut Mesh, s: &Shape, f: &Face, variant: usize, n: u32) {
    // The close-up groom is rooted directly on the weighted skin. The
    // old shell crosses the corner of the mouth and floats off the jaw.
    if !s.closeup && !s.female && matches!(variant % 4, 1 | 3) {
        m.part("beard");
        surface(m, n, 6, |u, v| {
            let a = (u * 2. - 1.) * 1.46;
            let x = (a.sin() * 72.) * (0.64 + 0.36 * v);
            let y = 6. + v * (23. + 58. * (a / 1.46).powi(2)) + 13. * (a / 1.46).powi(2);
            let relief = 2. + (1. - v) * 6.;
            (f.front(x, y, relief), Paint::Hair(0.95 + 0.15 * v))
        });
        if s.detail <= 1 {
            for side in [-1., 1.] {
                lock(
                    m,
                    f,
                    [
                        [0., 66., 100.],
                        [side * 8., 68., 108.],
                        [side * 24., 62., 104.],
                        [side * 31., 49., 94.],
                    ],
                    [6.4, 5.4],
                    0.95,
                );
            }
        }
    }
}

#[test]
fn closeup_hair_lights_follow_the_crown() {
    use super::BodyStyle;

    for style in [BodyStyle::SculptedTraining, BodyStyle::CloseupTraining] {
        let shape = style.shape(0, 0);
        let mesh = Mesh::build(&shape);
        let mut raw = vec![Vec3::ZERO; mesh.points.len()];
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| mesh.points[i as usize].p);
            let n = (b - a).cross(c - a).normalize_or_zero();
            for &i in tri {
                raw[i as usize] += n;
            }
        }
        let mut cooked = raw.clone();
        comb_normals(&shape, &mesh, &mut cooked);
        let mut reversed = 0;
        for ((p, before), after) in mesh.points.iter().zip(raw).zip(cooked) {
            if !shape.closeup
                || !matches!(
                    p.part.as_str(),
                    "hair" | "hair.swept" | "hair.flow" | "hair.fade"
                )
            {
                assert_eq!(before, after);
                continue;
            }
            let radial = (p.p - shape.chin - Vec3::Y * 0.14).normalize();
            reversed += usize::from(radial.dot(before) < 0.);
            assert!(after.is_normalized());
            assert!(radial.dot(after) > 0.8);
        }
        if shape.closeup {
            assert!(reversed > 0, "expected inward-facing ribbon samples");
        }
    }
}

#[test]
fn portrait_roots_follow_the_sculpted_forehead() {
    use super::BodyStyle;
    use crate::PortraitHair;

    for cut in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Waves, PortraitHair::Lob] {
        for index in [1, 6, 9] {
            let mut s = BodyStyle::Closeup.shape(index, 0);
            s.portrait_hair = cut;
            let mesh = Mesh::build(&s);
            let skin = super::strands::skin_depth(&mesh, 1.69, 1.73);
            let mut roots = 0;
            for p in &mesh.points {
                let Paint::Lock([_, v]) = p.paint else { continue };
                if !matches!(v >> 8, 67 | 99)
                    || p.p.x.abs() > 0.05
                    || !(1.69..1.73).contains(&p.p.y)
                    || p.p.z < 0.06
                {
                    continue;
                }
                let gap = p.p.z - skin(p.p).expect("missing forehead");
                assert!(gap.abs() < 0.001, "{cut:?} {index}: {gap} m");
                roots += 1;
            }
            assert!(roots > 0, "{cut:?} {index}");
        }
    }
}

#[test]
fn portrait_locks_follow_each_head_at_all_distances() {
    use super::BodyStyle;
    use crate::PortraitHair;

    for (body, index) in [(BodyStyle::Original, 3), (BodyStyle::CloseupTraining, 0)] {
        for cut in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Waves, PortraitHair::Lob] {
            let mut previous = usize::MAX;
            for detail in 0..4 {
                let mut s = body.shape(index, detail);
                s.portrait_hair = cut;
                let mesh = Mesh::build(&s);
                let mut count = 0;
                for tri in mesh.indices.chunks_exact(3) {
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| &mesh.points[i as usize]);
                    if a.part != "hair.portrait" {
                        continue;
                    }
                    count += 1;
                    for p in [a, b, c] {
                        assert!(p.p.is_finite());
                        assert_eq!(p.w, (s.head, s.head, 0.));
                        let Paint::Lock([u, v]) = p.paint else { panic!("missing hair chart"); };
                        assert_eq!(p.paint.slot().0, "Hair");
                        assert!((192..256).contains(&(u >> 8)) && (64..128).contains(&(v >> 8)));
                    }
                    assert!((b.p - a.p).cross(c.p - a.p).length_squared() > 0.);
                }
                assert!(count > 0 && count <= previous, "{cut:?} tier {detail}");
                previous = count;
                assert!(!mesh.points.iter().any(|p| p.part == "hair.swept"));
            }
        }
    }
}

#[test]
fn changing_the_cut_preserves_authored_skin_triangles() {
    use super::BodyStyle;
    use crate::PortraitHair;

    // The head chart binds by face index. Hands are added after the hair
    // and have no such binding, but they must retain position and weights.
    let corners = |m: &Mesh| {
        m.indices.iter().enumerate().filter_map(|(i, &id)| {
            let v = &m.points[id as usize];
            let part = v.part.split('.').next().unwrap();
            let face = matches!(part, "head" | "neck" | "nose" | "ear" | "nostril" | "eyelid" | "brow" | "lip");
            (matches!(v.paint, Paint::Skin(_)) || part == "lip").then_some((face.then_some(i), v.p, v.w))
        }).collect::<Vec<_>>()
    };
    let mut s = BodyStyle::CloseupTraining.shape(0, 0);
    let original = corners(&Mesh::build(&s));
    assert!(original.iter().any(|(face, _, _)| face.is_some()));
    for cut in [PortraitHair::Bun, PortraitHair::SidePart, PortraitHair::Crop, PortraitHair::Ponytail, PortraitHair::Waves, PortraitHair::Lob] {
        s.portrait_hair = cut;
        let changed = corners(&Mesh::build(&s));
        assert_eq!(original.len(), changed.len());
        for (before, after) in original.iter().zip(&changed) {
            assert_eq!(before, after, "{cut:?}");
        }
    }
}
