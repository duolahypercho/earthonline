//! A continuous trouser surface. The inseams meet at one saddle point.
//! From there the front and back rises are shared by both sides.
use super::*;

const FORK: f32 = 803.;

fn ease(x: f32) -> f32 {
    let t = x.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn bell(x: f32) -> f32 {
    (-x * x).exp()
}

// All section measurements are millimetres. Across a leg the medial
// contour and the lateral contour peak at different heights. In profile
// the calf projects behind the shin and the kneecap reaches forward.
// Each row gives height, inside edge, outside edge, front and rear reach.
fn sections(s: &Shape, hip: f32, waist: f32, cuff: f32) -> [[f32; 5]; 23] {
    let b = s.body.unwrap();
    let (hip, waist, cuff) = (1000. * hip, 1000. * waist, 1000. * cuff);
    if s.training {
        // Compression fabric follows the ankle and tendon closely. The
        // broader knee is independent of the build of the adjacent muscles.
        let ankle = 2. * b.mass + b.athletic;
        let calf = 5. * b.athletic + 4. * b.mass;
        let knee = 3. * b.mass + 1.5 * b.athletic;
        let thigh = 6. * b.athletic + 7. * b.mass + 2. * b.hips;
        let seat = b.seat + 9. * b.mass + 4. * b.athletic;
        let upper = 0.52 * hip + 76. + 0.56 * thigh;
        return [
            [cuff, 77. - ankle, 155. + ankle, 45. + ankle, 50. + ankle],
            [
                cuff + 13.,
                78. - ankle,
                154. + ankle,
                43. + ankle,
                48. + ankle,
            ],
            [147., 84. - ankle, 147. + ankle, 39. + ankle, 44. + ankle],
            [
                212.,
                81. - calf * 0.42,
                153. + calf * 0.5,
                42. + ankle,
                50. + calf * 0.55,
            ],
            [290., 68. - calf, 159. + calf, 48. + calf * 0.6, 60. + calf],
            [347., 59. - calf, 165. + calf, 53. + calf * 0.7, 66. + calf],
            [392., 64. - calf, 167. + calf, 57. + calf * 0.6, 62. + calf],
            [460., 69. - knee, 156. + knee, 68. + knee, 43. + knee],
            [507., 60. - knee, 157. + knee, 76. + knee, 36. + knee],
            [546., 55. - knee, 155. + knee, 76. + knee, 41. + knee],
            [
                584.,
                45. - thigh * 0.46,
                162. + thigh * 0.55,
                76. + thigh * 0.64,
                47. + thigh * 0.61,
            ],
            [
                654.,
                34. - thigh * 0.65,
                169. + thigh * 0.74,
                86. + thigh,
                62. + thigh,
            ],
            [718., 18. - thigh * 0.53, upper, 92. + thigh, 78. + thigh],
            [
                764.,
                7. - thigh * 0.24,
                0.64 * upper + 0.36 * hip,
                95. + thigh * 0.75,
                87. + seat * 0.66,
            ],
            [
                FORK,
                0.,
                0.45 * upper + 0.55 * hip,
                98. + thigh * 0.48,
                96. + seat * 0.77,
            ],
            [819., 0., hip - 3., 100. + thigh * 0.41, 102. + seat * 0.85],
            [848., 0., hip, 103. + b.mass * 7., 113. + seat],
            [888., 0., hip + 2., 105. + b.mass * 7., 120. + seat],
            [923., 0., hip - 2., 107. + b.mass * 6., 117. + seat],
            [
                971.,
                0.,
                waist + 0.5 * (hip - waist),
                106. + b.mass * 4.,
                110. + seat * 0.45,
            ],
            [1007., 0., waist, 105., 105.],
            [1041., 0., waist, 105., 105.],
            [1066., 0., waist - 5., 101., 101.],
        ];
    }
    let cut: f32 = [0., -4., 9., 4., 13., -2., 6.][s.outfit % 7];
    let calf = b.athletic * 5. + b.mass * 4. + cut * 0.72;
    let knee = b.mass * 4. + cut * 0.81;
    let thigh = b.athletic * 6. + b.mass * 8. + cut * 0.56;
    let seat = b.seat + b.mass * 9. + b.athletic * 4.;
    let hem = 62. + (cut * 1.3).max(-1.);
    let thigh_edge = 0.52 * hip + 84. + thigh * 0.55;
    [
        [cuff, 116. - hem, 116. + hem, hem + 9., hem + 9.],
        [cuff + 11., 116. - hem, 116. + hem, hem + 9., hem + 9.],
        [cuff + 33., 117. - hem, 115. + hem, hem + 6., hem + 7.],
        [232., 64. - cut, 167. + cut, 61. + cut, 58. + cut],
        [298., 61. - calf, 169. + calf, 60. + calf, 72. + calf],
        [355., 54. - calf, 173. + calf, 63. + calf, 76. + calf],
        [395., 53. - calf, 170. + calf, 66. + calf, 71. + calf],
        [460., 53. - knee, 165. + knee, 77. + knee, 52. + knee],
        [507., 49. - knee, 167. + knee, 86. + knee, 42. + knee],
        [542., 48. - knee, 165. + knee, 84. + knee, 46. + knee],
        [
            585.,
            36. - thigh * 0.45,
            165. + thigh * 0.61,
            89. + thigh * 0.7,
            57. + thigh * 0.6,
        ],
        [
            654.,
            25. - thigh * 0.65,
            175. + thigh * 0.87,
            98. + thigh,
            76. + thigh,
        ],
        [
            718.,
            14. - thigh * 0.46,
            thigh_edge,
            102. + thigh,
            88. + thigh,
        ],
        [
            764.,
            7. - thigh * 0.25,
            0.65 * thigh_edge + 0.35 * hip,
            104. + thigh * 0.8,
            95. + seat * 0.6,
        ],
        [
            FORK,
            0.,
            0.36 * thigh_edge + 0.64 * hip,
            105. + thigh * 0.6,
            101. + seat * 0.7,
        ],
        [819., 0., hip - 1., 107. + thigh * 0.54, 106. + seat * 0.83],
        [848., 0., hip + 1., 109. + b.mass * 7., 118. + seat],
        [888., 0., hip + 2., 109. + b.mass * 7., 127. + seat],
        [923., 0., hip, 110. + b.mass * 6., 126. + seat],
        [
            971.,
            0.,
            waist + 0.56 * (hip - waist),
            109. + b.mass * 4.,
            115. + seat * 0.45,
        ],
        [1007., 0., waist, 105., 105.],
        [1041., 0., waist, 105., 105.],
        [1066., 0., waist - 5., 101., 101.],
    ]
}

// Shape-preserving cubic interpolation avoids ridges at the section
// boundaries and keeps the two inner edges on their own side of the seam.
fn interpolate(rows: &[[f32; 5]], i: usize, t: f32) -> [f32; 5] {
    let a = rows[i];
    let b = rows[i + 1];
    let span = b[0] - a[0];
    std::array::from_fn(|k| {
        let slope = |j: usize| (rows[j + 1][k] - rows[j][k]) / (rows[j + 1][0] - rows[j][0]);
        let tangent = |j: usize| {
            let left = slope(j.saturating_sub(1));
            let right = slope(j.min(rows.len() - 2));
            if left * right <= 0. {
                0.
            } else {
                span * 2. * left * right / (left + right)
            }
        };
        let u = 1. - t;
        a[k] + (b[k] - a[k]) * ease(t) + u * t * (u * tangent(i) - t * tangent(i + 1))
    })
}

fn crease(t: f32) -> f32 {
    0.65 * bell(0.78 * (t - 1.65)) - bell(t)
}

fn drape(y: f32, side: f32, front: f32, phase: f32, cuff: f32) -> f32 {
    let ankle = y - cuff - 53. + phase * 7.;
    let knee = y - 505. + phase * 9.;
    let front_fold = 6. * crease((ankle + 30. * side * phase) / 11.)
        + 3.8 * crease((ankle - 43. - 21. * side) / 14.)
        + 3. * crease((knee - 62. - 37. * side) / 16.)
        + 4.1 * crease((y - 792. - 43. * side) / 13.)
        + 2.6 * crease((y - 837. - 23. * side) / 12.);
    let back_fold = 3.8 * crease((ankle - 14. * side) / 13.)
        + 6. * crease((knee - 30. * side) / 12.)
        + 4.8 * crease((knee + 42. + 23. * side) / 15.)
        + 3.4 * crease((knee - 51. + 30. * side) / 14.)
        + 4.2 * crease((y - 805. + 24. * side) / 13.);
    let w = ease(0.5 + front * 0.6);
    (front_fold * w + back_fold * (1. - w)) * ease((y - cuff) / 28.) * ease((876. - y) / 45.)
}

// Offsets to the inner edge, outer edge, front and back of the compression
// fabric in millimetres. Edit the control sections before interpolating so
// there is still only one continuous outline per side, including far LODs.
fn fitted_contours(rows: &mut [[f32; 5]; 23]) {
    for [y, inner, outer, front, rear] in rows {
        let [medial, lateral, forward, behind] = match *y as u32 {
            // Keep the cuff seated in the shoe. The lower third of the
            // shin is narrower in profile, especially behind the ankle.
            147 => [1., -1., -2., -4.],
            212 => [1., -1., -2., -3.],
            290 => [1., 1., -1., -1.],
            // Stagger the calf heads and ease the sharp waist directly
            // below the knee. The outer edge carries on up the femur.
            347 => [4., 1., -1., -2.],
            392 => [0., -2., 0., -1.],
            460 => [-4., 3., -1., 1.],
            507 => [0., 2., -2., 1.],
            546 => [2., 5., 0., 0.],
            584 => [3., 2., 1., 1.],
            // Carry the adductors into the upper inseam and lengthen the
            // lateral sweep up to the greater trochanter.
            654 => [-1., 1., 0., 2.],
            718 => [-4., 6., 1., 2.],
            764 => [-1., 8., 2., 2.],
            803 => [0., 8., 1., 1.],
            819 => [0., 7., 0., 0.],
            848 => [0., 4., 0., -1.],
            888 => [0., 3., 0., -3.],
            923 => [0., 2., 0., -2.],
            _ => continue,
        };
        *inner += medial;
        *outer += lateral;
        *front += forward;
        *rear += behind;
    }
}

// Follow the change of cross-section around the skeleton. The long axes
// of the muscles run obliquely, especially where they meet the knee.
fn relief(s: &Shape, x: f32, y: f32, side: f32, front: f32, sign: f32) -> (f32, f32) {
    let b = s.body.unwrap();
    let tone = 0.87 + 0.28 * b.athletic - 0.22 * b.mass;
    let pad = |cx: f32, cy: f32, rx: f32, ry: f32| bell((x - cx) / rx) * bell((y - cy) / ry);
    let mut dx = 0.;
    let mut dz = 0.;
    let anterior = front.max(0.);
    let posterior = (-front).max(0.);
    if y < 270. {
        // A slim tendon between the heel and soleus, flanked by two
        // hollows. The fibular prominence sits lower and farther back.
        let achilles = 4.8 * pad(115., 169., 10., 63.)
            - 2.6 * pad(98., 171., 9., 46.)
            - 2.8 * pad(133., 163., 10., 39.);
        dz -= posterior * achilles;
        dx += side
            * (3.1 * bell((y - 142. + 10. * side) / 17.) * bell((front + 0.22 * side) / 0.47)
                - 1.6 * bell((y - 175.) / 32.));
    }
    if (150. ..520.).contains(&y) {
        // The medial head descends farther. Both heads fan out towards
        // the knee, leaving a narrow oblique interval between them.
        let mid = 114. + 0.068 * (y - 331.);
        let calf = 9.3 * pad(mid - 24., 330. + 3. * sign, 25., 72.)
            + 7.2 * pad(mid + 22., 367. - 2. * sign, 23., 60.)
            - 2.5 * pad(mid, 351., 12., 67.);
        let crest = 111. - 0.035 * (y - 200.);
        let shin = 3.3 * pad(crest, 326., 10., 130.) + tone * 6. * pad(crest + 24., 370., 20., 94.);
        let fade = ease((y - 150.) / 54.) * ease((520. - y) / 56.);
        dz += fade * (anterior * shin - posterior * tone * calf);
        dx += fade
            * side
            * tone
            * (2.8 * bell((y - 352. - 23. * side) / 61.)
                + 1.9 * bell((y - 275. + 24. * side) / 57.));
    }
    if (375. ..850.).contains(&y) {
        // Patellar borders and the patellar tendon carry the change of
        // plane down onto the tibia. Leave the hamstring tendons proud of
        // the hollow on each side at the back of the knee.
        let knee = 108. + 0.065 * (y - 501.);
        let patella = 5.4 * pad(knee, 510., 20., 24.) + 3.3 * pad(106., 467., 11., 18.)
            - 2.4 * pad(knee - 23., 492., 11., 21.)
            - 2.1 * pad(knee + 23., 497., 11., 21.);
        let quad = 8.4 * pad(73. + 0.19 * (y - 575.), 576., 23., 52.)
            + 7.8 * pad(111. + 0.16 * (y - 650.), 663., 29., 102.)
            + 5.3 * pad(149., 638., 25., 84.);
        let rear = 5.6 * pad(73., 657., 36., 112.)
            + 6.8 * pad(139., 640., 29., 100.)
            + 3.7 * pad(79., 512., 16., 53.)
            + 4. * pad(136., 510., 14., 54.)
            - 5.4 * pad(108., 504., 23., 32.);
        let fade = ease((850. - y) / 65.);
        dz += fade * (anterior * (patella + tone * quad) - posterior * tone * rear);
        // The inside teardrop sits below the lateral sweep. Preserve
        // the condyles and the head of the fibula beneath the fabric.
        dx += fade
            * side
            * (tone
                * (3.9 * bell((y - 612. - 38. * side) / 63.)
                    + 2.1 * bell((y - 712.) / 83.) * side.max(0.))
                + 2.8 * bell((y - 513. + 4. * side) / 16.)
                + 2.9 * side.max(0.) * bell((y - 478.) / 17.)
                - 1.6 * bell((y - 542.) / 20.));
    }
    if y > 720. {
        // The seat wraps out towards the hip. Its lower fold fades
        // before reaching the side seam and climbs towards the outside.
        let fold = pad(68., 801. + 0.28 * (x - 70.) + 2. * sign, 54., 18.);
        let seat = pad(79. + 0.18 * (y - 865.), 872., 61., 80.);
        dz -= posterior * (10. * seat - 2.7 * fold) * ease((y - 720.) / 55.);
        dx += 3.1 * side.max(0.) * bell((y - 843.) / 43.) * ease((x - 90.) / 51.);
    }
    if s.sculpt {
        if (125. ..485.).contains(&y) {
            // The inner face of the tibia is broad and almost planar.
            // Its crest twists towards the ankle while the muscle just
            // outside it tapers into a narrow tendon over the instep.
            let fade = ease((y - 125.) / 45.) * ease((485. - y) / 45.);
            let ridge = 111. - 0.026 * (y - 174.);
            let shin = 1.7 * pad(ridge, 292., 9., 120.) - 2.6 * pad(ridge - 19., 345., 21., 90.)
                + 2.9 * pad(ridge + 13. + 0.055 * (y - 210.), 301., 16., 91.);
            // In cross section the calf is fuller behind the fibula,
            // with a slight hollow beside the long heel tendon.
            let heel = 4.1 * pad(115., 212., 12., 66.)
                - 2.5 * pad(94., 226., 12., 56.)
                - 2.1 * pad(135., 222., 12., 52.);
            dz += fade * (anterior * shin - posterior * heel);
            dx -= fade * front * (3.6 * bell((y - 340.) / 93.) + 1.3 * sign);
        }
        if (422. ..838.).contains(&y) {
            let fade = ease((y - 422.) / 45.) * ease((838. - y) / 65.);
            // A narrow patellar tendon gives way to a flatter, wider
            // quadriceps tendon. Break the transverse ridge above the
            // condyles with the lower inside head and long outside head.
            let cap = 109. + 0.065 * (y - 510.) + 1.4 * sign;
            let tendon = 2.8 * pad(cap, 486., 12., 21.)
                - 2.6 * pad(cap - 24., 517., 12., 21.)
                - 2.1 * pad(cap + 22., 516., 11., 22.)
                - 2.8 * pad(cap, 546., 26., 19.);
            let sweep = 4.8 * pad(73. + 0.29 * (y - 577.), 570., 20., 44.)
                - 2.8 * pad(92. + 0.28 * (y - 577.), 604., 13., 65.)
                + 4.1 * pad(144. + 0.08 * (y - 638.), 627., 29., 86.);
            let hamstring = 4.1 * pad(70. + 0.25 * (y - 510.), 582., 17., 89.)
                + 3.6 * pad(142. - 0.15 * (y - 510.), 576., 15., 76.);
            dz += fade * (anterior * (tendon + tone * sweep) - posterior * tone * hamstring);
            dx += fade
                * side
                * (2.5 * anterior * bell((y - 572. - 30. * side) / 56.)
                    - 1.9 * bell((y - 648.) / 82.));
        }
        if y > 730. {
            // Gluteal fold fades towards the side. Above the front
            // crease the fabric runs under tension from hip to inseam.
            let fold = pad(64., 799. + 0.23 * (x - 65.) + 2. * sign, 59., 18.);
            let tension = pad(88., 822. + 0.53 * (x - 75.), 67., 18.);
            dz += (posterior * 2.5 * fold - anterior * 3.9 * tension) * ease((y - 730.) / 46.);
        }
    }
    let fabric = if s.training { 1. } else { 0.32 };
    (fabric * dx * ease(x / 40.), fabric * dz)
}

// With two weights per vertex, a single transition around the whole
// knee makes the back of a bent leg fold through itself. Spread flexion
// along the tendons but keep the kneecap close to the hinge. The seat
// follows the pelvis while the front of the thigh folds into the hip.
fn leg_weight(joint: usize, x: f32, y: f32, z: f32, s: &Shape) -> Weight {
    if y > 710. {
        // The quadriceps must clear the hip before yielding to the
        // pelvis. If the rise pulls on the front of the leg below the
        // saddle, its upper third collapses as soon as the actor sits.
        let front = ease((z + 88.) / 108.);
        let half = 126. - 32. * front;
        let centre = 869. + 25. * front;
        let pelvis = ease(0.5 + 0.5 * (y - centre) / half);
        // The entire centre rise belongs to the pelvis even in a split stride.
        let middle = (1. - ease(x / 57.)) * ease((y - 710.) / (FORK - 710.));
        (joint, 0, pelvis + middle * (1. - pelvis))
    } else if s.training && y < 209. {
        (joint + 2, joint + 1, ease((y - 105.) / 104.))
    } else if s.sculpt {
        // In a bend through angle a, the distance along the bisector is
        // cos(a/2) * (y - 510) - sin(a/2) * (20 - z) * (2w - 1).
        // A linear middle keeps the slope below cot(55°) even where the
        // hamstrings fan out rapidly. Ease to full weight at either end.
        // Looser cloth needs a wider span behind the knee, but its side
        // pleats turn closer to the pivot than the flat elastic panel.
        let (slope, radius) = if s.training { (0.61, 31.) } else { (0.55, 18.) };
        // Extra room for the widened back panel under packed flexion.
        let slope = if s.build.is_some() {
            slope * 0.87
        } else {
            slope
        };
        let u = slope * (y - 510.) / (20. - z).max(radius);
        let arc = u.abs().min(1.2);
        let blend = arc - (arc - 0.8).max(0.).powi(2) / 0.8;
        (joint + 1, joint, 0.5 + 0.5 * u.signum() * blend)
    } else {
        // At the hinge, smoothstep's peak slope is 1.5. To keep a
        // longitudinal strip moving forward along the bend bisector
        // at 110 degrees, its half-span must exceed 1.5*tan(55°)
        // times its distance behind the hinge. Leave a margin for byte
        // packing. Stop where each adjacent joint's envelope begins.
        let span_limit = if y < 510. { 240. } else { 168. };
        let half = (2.4 * (20. - z)).clamp(65., span_limit);
        (joint + 1, joint, ease(0.5 + 0.5 * (y - 510.) / half))
    }
}

pub(super) fn trousers(m: &mut Mesh, s: &Shape, hip: f32, waist: f32, cuff: f32) {
    let n = [40, 20, 10, 6][s.detail];
    let mut profile = sections(s, hip, waist, cuff);
    if s.build.is_some() {
        let depth = s.waist_depth() * 1000.;
        for [y, _, _, front, rear] in &mut profile[16..] {
            // Bring the two rises back to the belt independently, keeping
            // the fullest part of the seat below the waistband.
            let taper = ease((*y - 848.) / 159.);
            let belt = depth - (*y - 1041.).max(0.) * 0.16;
            *front += (belt - *front) * taper;
            *rear += (belt - *rear) * taper;
        }
    }
    if s.sculpt && s.training {
        fitted_contours(&mut profile);
    }
    let mut rows = Vec::new();
    for i in 0..profile.len() - 1 {
        let span = profile[i + 1][0] - profile[i][0];
        let steps = (span / [10., 38., 100., 100.][s.detail]).ceil() as usize;
        for k in 0..steps {
            rows.push(interpolate(&profile, i, k as f32 / steps as f32));
        }
    }
    rows.push(profile[profile.len() - 1]);
    let mut seam = vec![[0; 2]; rows.len()];
    for (sign, joint) in [(1., 47), (-1., 51)] {
        let mut prev = vec![0; n + 1];
        let mut ring = prev.clone();
        for (row, &[y, inner, outer, front, back]) in rows.iter().enumerate() {
            // Spread the upper thigh into the pelvis over a long arc.
            // Only the inseam has to open quickly at the saddle. Moving
            // the whole ring with it leaves a horizontal crease at the hip.
            let pelvis = ease((y - 735.) / 173.);
            let t = ((y - FORK) / 105.).clamp(0., 1.);
            let rise = (t * (2. - t)).sqrt();
            for (i, id) in ring.iter_mut().enumerate() {
                if i == n && y <= FORK {
                    // The closing edge uses the same index as the first.
                    continue;
                }
                let center = i == 0 || i == n;
                if sign < 0. && center && y >= FORK {
                    *id = seam[row][usize::from(i == n)];
                    continue;
                }
                // Put samples either side of the outseam so a narrow
                // folded edge can be sewn directly into the leg surface.
                let mut u = 2. * i as f32 / n as f32 - 1.;
                if s.detail == 0 && i.abs_diff(n / 2) == 1 {
                    u *= 0.29;
                }
                let fly = if s.training {
                    0.
                } else {
                    ease((y - 842.) / 53.) * ease((1020. - y) / 24.)
                };
                if s.training {
                    // Curve the panel seam behind the knee and forward
                    // at the hip. The two centre rises stay coincident.
                    u += (1. - u * u)
                        * (0.079 * bell((y - 493.) / 178.) - 0.080 * bell((y - 814.) / 145.));
                }
                if s.detail == 0 && i == 1 {
                    u -= 0.035 * fly;
                }
                let seam_blend = pelvis + (rise - pelvis) * u.powi(4);
                let (sn, cs) = (u * PI * (1. - 0.5 * seam_blend)).sin_cos();
                let mut x = if center {
                    inner
                } else {
                    let half = (u * PI * 0.5).cos();
                    let weight = pelvis * ease(8. * (1. - u.abs()) + 6. * t);
                    inner + (outer - inner) * half * (half + weight * (1. - half))
                };
                let mut z = (front - back) * 0.5 - sn * (front + back) * 0.5;
                // Patella, oblique quadriceps sweep and two rounded seat
                // planes under tension, fading to the single waistband.
                let seat = bell((y - 886.) / 65.) * sn.max(0.);
                z -= seat * (11. * bell((x - 77.) / 53.) - 9. * bell(x / 32.));
                z += (-sn).max(0.)
                    * (3.5 * bell((y - 509.) / 29.) * bell((x - 109.) / 28.)
                        + 4. * bell((y - 672.) / 85.) * bell((x - 114. - 0.24 * (y - 650.)) / 43.));
                let (dx, dz) = relief(s, x, y, cs, -sn, sign);
                x += dx;
                z += dz;
                let mut shade = 1.;
                if s.training {
                    let panel = i.abs_diff(n / 2);
                    if panel * 10 <= n || y < 115. || y > 1005. {
                        shade = 0.78;
                    }
                    if panel == 0 && s.detail <= 1 {
                        let seam_height = if s.sculpt { 0.42 } else { 0.92 };
                        x += seam_height * cs;
                        z -= seam_height * sn;
                        shade = 1.17;
                    }
                } else if s.detail <= 1 {
                    let phase = sign * (0.7 + 0.14 * (s.outfit % 4) as f32);
                    let amplitude = if s.sculpt { 0.82 } else { 1. };
                    let fold = amplitude * drape(y, cs, -sn, phase, cuff * 1000.) * ease(x / 34.);
                    x += cs * fold;
                    z -= sn * fold;
                    if i == n / 2 {
                        x += 1.2;
                    }
                    if i == 0 {
                        z -= 2.3 * fly;
                    }
                }
                m.weight = leg_weight(joint, x, y, z, s);
                *id = m.points.len() as u32;
                if center {
                    seam[row][usize::from(i == n)] = *id;
                }
                m.point(Vec3::new(x * sign, y, z) * 0.001, Paint::Bottom(shade));
            }
            if y <= FORK {
                ring[n] = ring[0];
            }
            if row > 0 {
                for i in 0..n {
                    let (a, b, c, d) = (prev[i], prev[i + 1], ring[i], ring[i + 1]);
                    if sign > 0. {
                        m.indices.extend([a, b, c, b, d, c]);
                    } else {
                        m.indices.extend([a, c, b, b, c, d]);
                    }
                }
            }
            std::mem::swap(&mut ring, &mut prev);
        }
    }
}

#[test]
fn sitting_keeps_the_top_of_the_thigh_above_the_hip_pivot() {
    for style in [BodyStyle::Training, BodyStyle::SculptedTraining] {
        check_seated_thigh(style.shape(0, 0));
    }
}

#[cfg(test)]
fn check_seated_thigh(s: Shape) {
    let mut m = Mesh::default();
    trousers(&mut m, &s, s.hip_width(), s.waist + 0.006, 0.095);
    let lift = Quat::from_rotation_x(-PI * 0.5);
    for (sign, thigh) in [(1., 47), (-1., 51)] {
        let pivot = Vec3::new(0.092 * sign, 0.910, 0.);
        let mut count = 0;
        for v in &m.points {
            let p = v.p - pivot;
            if (0.72..=0.804).contains(&v.p.y) && p.z > 0.08 && p.x.abs() < 0.03 {
                assert_eq!((v.w.0, v.w.1), (thigh, 0));
                let posed = (lift * p).lerp(p, v.w.2);
                // Allow a small compression at the fold where the thigh
                // meets the torso. The visible panel must retain its depth.
                assert!(posed.y > p.z - 0.005, "thigh sank at {} m", v.p.y);
                count += 1;
            }
        }
        assert!(count > 0);
    }
}

#[test]
fn knee_flexion_preserves_the_order_of_the_back_panel() {
    check_knee_flexion(BodyStyle::Training.shape(0, 0));
    for style in [BodyStyle::Sculpted, BodyStyle::SculptedTraining] {
        for index in 0..24 {
            for detail in 0..4 {
                check_knee_flexion(style.shape(index, detail));
            }
        }
    }
}

#[cfg(test)]
fn check_knee_flexion(s: Shape) {
    // Project the entire sewn mesh through a packed-weight knee bend.
    // Along the bisector of the thigh and shin, adjacent rings should
    // stay in order, including on the compressed side behind the knee.
    let mut m = Mesh::default();
    let cuff = if s.training {
        0.095
    } else if s.outfit % 3 == 2 {
        0.158
    } else {
        0.125
    };
    trousers(&mut m, &s, s.hip_width(), s.waist + 0.006, cuff);
    for side in [1., -1.] {
        let shin = if side > 0. { 48 } else { 52 };
        let region = m
            .points
            .iter()
            .filter(|v| v.w.0 == shin && v.w.1 == shin - 1)
            .collect::<Vec<_>>();
        let n = region.iter().take_while(|v| v.p.y == region[0].p.y).count();
        assert!(n > 0 && region.len() > 2 * n);
        let pivot = Vec3::new(0.109 * side, 0.510, 0.020);
        for angle in [90_f32, 100., 110.] {
            let bend = Quat::from_rotation_x(angle.to_radians());
            let along = Quat::from_rotation_x(0.5 * angle.to_radians()) * Vec3::Y;
            let projection = |v: &Point| {
                let p = v.p - pivot;
                let packed = (v.w.2 * 255.).round() / 255.;
                along.dot((bend * p).lerp(p, packed))
            };
            for (a, b) in region.iter().zip(&region[n..]) {
                assert!(
                    projection(b) > projection(a),
                    "fold at {} m, knee flexion {angle} degrees",
                    a.p.y
                );
            }
        }
    }
}

#[test]
fn trouser_shell_is_sewn_except_at_cuffs_and_waist() {
    use std::collections::HashMap;
    for detail in 0..4 {
        for (index, style) in [0, 1, 2, 4, 7].into_iter().flat_map(|i| {
            [
                BodyStyle::Fitted,
                BodyStyle::Training,
                BodyStyle::Sculpted,
                BodyStyle::SculptedTraining,
            ]
            .map(|style| (i, style))
        }) {
            let s = style.shape(index, detail);
            let mut m = Mesh::default();
            let cuff = if s.training {
                0.095
            } else if index % 3 == 2 {
                0.158
            } else {
                0.125
            };
            trousers(&mut m, &s, s.hip_width(), s.waist + 0.006, cuff);
            assert!(m.points.iter().all(|v| matches!(v.paint, Paint::Bottom(_))));
            for v in m.points.iter().filter(|v| v.p.x == 0.) {
                assert_eq!((v.w.1, v.w.2), (0, 1.), "centre rise moved with a thigh");
            }
            let mut edges = HashMap::new();
            for tri in m.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| m.points[i as usize].p);
                assert!((b - a).cross(c - a).length_squared() > 0.);
                for j in 0..3 {
                    let (a, b) = (tri[j], tri[(j + 1) % 3]);
                    let count = edges.entry((a.min(b), a.max(b))).or_insert([0; 2]);
                    count[usize::from(a > b)] += 1;
                }
            }
            let mut rims = [0; 3];
            for ((a, b), count) in edges {
                if count == [1, 1] {
                    continue;
                }
                assert_eq!(count[0] + count[1], 1);
                let [p, q] = [a, b].map(|i| m.points[i as usize].p);
                assert_eq!(p.y, q.y);
                if (p.y - cuff).abs() < 1e-6 {
                    assert!(p.x * q.x > 0.);
                    rims[usize::from(p.x > 0.)] += 1;
                } else {
                    assert!((p.y - 1.066).abs() < 1e-6);
                    rims[2] += 1;
                }
            }
            assert!(rims[0] > 0 && rims[0] == rims[1] && rims[2] == 2 * rims[0]);
        }
    }
}
