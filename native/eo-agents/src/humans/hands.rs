//! A continuous skin from the forearm to five articulated digits.
//! Positions are in millimetres in the wrist frame until the final transform.
use super::{Mesh, Paint, Shape, TAU, Vec3, Weight};

const SKIN: Paint = Paint::Skin(1.0);

fn bell(t: f32) -> f32 {
    (-t * t).exp()
}

fn add(m: &mut Mesh, p: Vec3, w: Weight) -> u32 {
    let id = m.points.len() as u32;
    m.weight = w;
    m.point(p, SKIN);
    id
}

fn quad(m: &mut Mesh, a: u32, b: u32, c: u32, d: u32) {
    m.indices.extend([a, b, c, b, d, c]);
}

// Cross sections are sampled from the thumb side, around the palm and back.
// Four intervals across the knuckles terminate in shared web edges. Each
// digit then inherits its own boundary without intersecting the palm.
fn palm(m: &mut Mesh, hand: usize, wrist: Vec<u32>, s: &Shape) -> [Vec<u32>; 5] {
    let span = if m.detail == 0 { 3 } else { 1 };
    let height = span + 1;
    let half = height / 2;
    let n = 8 * span + 2 * height;
    let mut roots: [Vec<u32>; 5] = Default::default();
    let mut prev = wrist;
    let mut thumb = Vec::new();
    let mut column = Vec::new();
    // Distance, palm depth, width radius and progression into the knuckle arc.
    let rows = [
        (0., 21., 30., 0.),
        (7., 20.7, 30.4, 0.),
        (17., 20.4, 31.8, 0.),
        (28., 20.2, 34.3, 0.03),
        (41., 19.1, 37.3, 0.11),
        (54., 17.4, 39.6, 0.22),
        (66., 15.6, 41.2, 0.43),
        (78., 14., 42., 0.68),
        (87., 12., 41., 0.87),
        (94., 10.5, 40.5, 1.),
    ];
    for (row, (d, r, w, arc)) in rows.into_iter().enumerate() {
        if row == 0 && !prev.is_empty() {
            assert_eq!(prev.len(), n);
            continue;
        }
        let mut ring = vec![u32::MAX; n];
        for (j, id) in ring.iter_mut().enumerate() {
            // The thumb leaves the radial edge between rows 2 and 5.
            if (3..5).contains(&row) && j.min(n - j) < half {
                continue;
            }
            let (sn, cs) = (TAU * j as f32 / n as f32).sin_cos();
            let u = (j.min(n - j).saturating_sub(half) as f32 / span as f32).min(4.);
            let ray = (u as usize).min(3);
            let t = u - ray as f32;
            let interp = |x: [f32; 5]| x[ray] * (1. - t) + x[ray + 1] * t;
            let knuckle = 4. * t * (1. - t);
            let side = if j < half || j > n - half {
                1.
            } else if j.abs_diff(n / 2) < half {
                -1.
            } else {
                0.
            };
            let face = if side == 0. {
                if j < n / 2 { 1. } else { -1. }
            } else {
                sn / ((TAU * half as f32 / n as f32).sin())
            };
            let rim = 4. * side * (1. - face * face);
            let edge = interp([37.6, 20.5, -0.5, -20.5, -35.8]) + rim;
            let end = interp([92., 94., 96., 88., 82.]) + face * 3.5;
            // Scoop the first web space under the opposing thumb.
            let mut z = (w * cs) * (1. - arc) + edge * arc
                - 9.5 * bell((d - 49.) / 16.) * cs.max(0.).powi(3);
            let mut length = d + (end - 94.) * arc;
            let mut v = r * sn * (1. - arc)
                + arc * (face * (8.6 + 2.0 * knuckle) + 1.8 * (z / 40.).powi(2));
            // Thenar and hypothenar pads surround the central hollow.
            let pad =
                9.0 * bell((z - 19.) / 14.) + 7.5 * bell((z + 23.) / 13.) - 3.0 * bell(z / 12.);
            v += pad * bell((d - 42.) / 22.) * sn.max(0.).sqrt();
            v -= knuckle * bell((d - 72.) / 21.) * (-sn).max(0.) * 1.55;
            if s.sculpt && row > 0 {
                // Bring the first web forward to meet the index metacarpal.
                // The pad of the thumb turns towards the centre of the palm.
                let web = cs.max(0.).powi(5) * bell((d - 53.) / 11.);
                length += 4.2 * web;
                z += 2.9 * web;
                v += 3.5 * web;
                let dorsal = (-sn).max(0.).sqrt();
                let palmar = sn.max(0.).sqrt();
                // Extensor ridges fan out from the carpus towards individual
                // knuckles. The outer two sit lower on the transverse arch.
                for (dist, offset) in [(91., 31.), (96., 10.), (92., -11.), (82., -30.)] {
                    let along = (d / dist).min(1.);
                    let across = z - offset * (0.38 + 0.62 * along);
                    v -= dorsal
                        * (1.5 * bell((d - 53.) / 27.) * bell(across / 4.6)
                            + 2.8 * bell((length - dist + 3.) / 8.) * bell(across / 7.));
                }
                if s.closeup && m.detail == 0 && face < 0. {
                    // The interosseous valleys start shallow near the wrist.
                    // Peaks are staggered across the four metacarpal heads.
                    let shaft = bell((d - 59.) / 30.);
                    let head = bell((length - [86., 89., 86., 78.][ray]) / 9.5);
                    let tendon = bell((t - [0.39, 0.59, 0.61, 0.53][ray]) / 0.25);
                    v += dorsal
                        * (1.45 * (1. - knuckle) * (shaft + 0.54 * head)
                            - 1.30 * tendon * shaft
                            - 1.76 * head * knuckle);
                }
                v += 2.7 * bell((z + 32.) / 13.) * bell((d - 70.) / 28.);
                v += palmar
                    * (2.4 * bell((z - 21.) / 11.) * bell((d - 39.) / 16.)
                        - 2.1 * bell((d - 61. + 0.19 * z) / 7.)
                        + 1.7 * knuckle * bell((d - 80.) / 9.));
                // The skin bridges the fingers beyond the joint line.
                length += arc.powi(3) * (2.1 + 0.8 * (1. - knuckle)) * (1. - side.abs());
            }
            let weight = if row <= 1 {
                (hand - 1, hand, [0.71, 0.89][row])
            } else if row == 9 {
                // The coarse palm omits the extra knuckle loop. Carry its
                // palmar edge further with the proximal phalanx so the web
                // does not fold through the palm during a tight grip.
                let bend = if s.closeup && m.detail > 0 && face > 0.5 {
                    0.56
                } else {
                    0.28 + 0.30 * knuckle + face * 0.08
                };
                (hand, hand + 4 + ray * 3, bend)
            } else if z > 0. && (2..=7).contains(&row) {
                (
                    hand,
                    hand + 1,
                    (0.92 + 0.05 * sn) * bell((d - 39.) / 29.) * bell((z - 30.) / 18.),
                )
            } else {
                (hand, hand, 0.)
            };
            *id = add(m, Vec3::new(length, v, z), weight);
        }
        if !prev.is_empty() {
            for j in 0..n {
                if (3..=5).contains(&row) && (j < half || j >= n - half) {
                    continue;
                }
                let next = (j + 1) % n;
                quad(m, prev[j], prev[next], ring[j], ring[next]);
            }
        } else {
            for j in 1..n - 1 {
                m.indices.extend([ring[0], ring[j + 1], ring[j]]);
            }
        }
        if (2..=5).contains(&row) {
            thumb.push(ring.clone());
        }
        prev = ring;
    }

    for j in 0..half {
        roots[0].push(thumb[0][j]);
    }
    for row in &thumb {
        roots[0].push(row[half]);
    }
    for j in (1..height).rev() {
        roots[0].push(thumb[3][(n + j - half) % n]);
    }
    for row in thumb.iter().rev() {
        roots[0].push(row[n - half]);
    }
    for j in n - half + 1..n {
        roots[0].push(thumb[0][j]);
    }

    // Webbing is thinner and set farther back than the knuckle pads.
    for i in 0..=4 {
        let j = half + i * span;
        let a = m.points[prev[j] as usize].p;
        let b = m.points[prev[n - j] as usize].p;
        let mut edge = vec![prev[j]];
        for k in 1..height {
            edge.push(if i == 0 {
                prev[(n + j - k) % n]
            } else if i == 4 {
                prev[j + k]
            } else {
                let t = k as f32 / height as f32;
                add(
                    m,
                    a.lerp(b, t) - Vec3::X * (10. * t * (1. - t)),
                    (hand, hand + 4 + 3 * i, 0.30),
                )
            });
        }
        edge.push(prev[n - j]);
        if i > 0 {
            let start = j - span;
            let root = &mut roots[i];
            root.extend(column[..=half].iter().rev().copied());
            root.extend_from_slice(&prev[start + 1..j]);
            root.extend(edge.iter().copied());
            root.extend_from_slice(&prev[n - j + 1..n - start]);
            root.extend(column[half + 1..].iter().rev().copied());
        }
        column = edge;
    }
    roots
}

fn chain(f: usize) -> [Vec3; 4] {
    if f == 0 {
        return [
            [24., 5., 21.],
            [43., 11., 43.],
            [63., 18., 57.],
            [82., 24., 62.],
        ]
        .map(Vec3::from_array);
    }
    let [base, z, spread, l1, l2, l3] = [
        [91., 31., 1., 38., 23., 18.],
        [96., 10., 0., 43., 25., 19.],
        [92., -11., -1., 40., 24., 18.],
        [82., -30., -2., 30., 19., 16.],
    ][f - 1];
    std::array::from_fn(|i| {
        Vec3::new(
            base + [0., l1, l1 + l2, l1 + l2 + l3][i],
            [0., 3., 10., 19.][i],
            z + i as f32 * spread,
        )
    })
}

fn digit(m: &mut Mesh, hand: usize, f: usize, mut prev: Vec<u32>, s: &Shape) {
    let sculpt = s.sculpt;
    let joints = chain(f);
    let first = hand + 1 + 3 * f;
    let radius = [11.4, 9.1, 9.45, 8.85, 7.75][f];
    let n = prev.len();
    // Use a moving cross section, rounding the path through each hinge.
    // The thumb's pad faces the other fingers.
    let frame = |t: f32| {
        let seg = (t as usize).min(2);
        let u = t - seg as f32;
        let axis = |i: usize| (joints[i + 1] - joints[i]).normalize();
        let mut dir = axis(seg);
        if u < 0.25 && seg > 0 {
            dir = dir.lerp(axis(seg - 1), 0.5 - u * 2.);
        }
        if u > 0.75 && seg < 2 {
            dir = dir.lerp(axis(seg + 1), u * 2. - 1.5);
        }
        let pad = if f == 0 {
            Vec3::Y - Vec3::Z * (0.36 + 0.46 * (t - 1.))
        } else {
            Vec3::Y
        };
        let side = dir.cross(pad).normalize();
        (
            joints[seg].lerp(joints[seg + 1], u),
            side.cross(dir).normalize(),
            side,
        )
    };
    // Different radii over the shaft, knuckles and distal pad. The palm
    // side compresses at the hinge, the dorsal side wraps over it.
    let rows = [
        (0.48, 1.),
        (0.63, 0.95),
        (0.81, 0.93),
        (0.92, 0.98),
        (1., 1.01),
        (1.11, 0.97),
        (1.24, 0.91),
        (1.49, 0.86),
        (1.73, 0.82),
        (1.89, 0.86),
        (2., 0.88),
        (2.12, 0.85),
        (2.26, 0.80),
        (2.40, 0.795),
        (2.56, 0.79),
        (2.70, 0.77),
        (2.82, 0.70),
        (2.91, 0.57),
        (2.97, 0.34),
        (3., 0.10),
    ];
    for (row, (t, r)) in rows.into_iter().enumerate() {
        if (f == 0 && t < 1.22)
            || (m.detail > 0 && matches!(row, 1 | 3 | 5 | 8 | 9 | 11 | 13 | 15 | 18))
        {
            continue;
        }
        let (p, pad, side) = frame(t);
        let hinge = ((t + 0.5) as usize).min(2);
        let parent = if hinge == 0 { hand } else { first + hinge - 1 };
        // Keep the shaft full between the two hinges. The small changes
        // in radius spread over several loops before the fixed nail bed.
        let r = if sculpt && f == 0 && row == 6 {
            // Tuck the thumb root inside the web during opposition.
            0.875
        } else if sculpt && t < 2.26 {
            [
                1.05, 1.01, 0.985, 0.991, 0.995, 0.97, 0.936, 0.894, 0.861, 0.857, 0.86, 0.835,
            ][row]
        } else {
            r
        };
        let mut next = Vec::with_capacity(n);
        for j in 0..n {
            let (sn, cs) = (TAU * j as f32 / n as f32).sin_cos();
            let flex = sn.max(0.);
            let crease = bell((t - 1.) / 0.08) + bell((t - 2.) / 0.085);
            let dorsal_fold = if sculpt { 0.015 } else { 0.07 };
            let depth = 0.99
                + flex * (0.23 * bell((t - 2.65) / 0.31) - 0.12 * crease)
                + (-sn).max(0.) * dorsal_fold * crease;
            let width = 0.95 + 0.07 * bell((t - 2.6) / 0.38);
            let mut vertex = p + (side * (cs * width) + pad * (sn * depth)) * r * radius;
            if sculpt {
                // Keep the contact pads on the distal phalanges. Shape the
                // condyles, skin folds and taper on the two proximal bones.
                let lateral = 0.02 * bell((t - 0.52) / 0.22)
                    + 0.012 * bell((t - 1.03) / 0.20)
                    + 0.014 * bell((t - 1.38) / 0.31);
                vertex += side * (radius * cs * lateral);
                let dorsal = (-sn).max(0.);
                let ridge = 0.30 * bell((t - 1.03) / 0.23) + 0.18 * bell((t - 2.) / 0.19);
                let saddle = if f == 0 { 0.95 } else { 0.21 };
                vertex -= pad * dorsal * (ridge - saddle * bell((t - 1.42) / 0.35));
                vertex += pad
                    * flex
                    * flex
                    * (0.83 * bell((t - 0.65) / 0.16) + 0.72 * bell((t - 1.35) / 0.17)
                        - 0.66 * crease);
                // Each digit approaches the tip along a slightly different arc.
                vertex += side * [0., 1.35, -0.32, -0.85, -1.55][f] * bell((t - 1.04) / 0.64);
            }
            let weight = if s.closeup && f != 0 && hinge != 0 {
                // The two bones have unequal lengths. Use the distance in
                // millimetres from the pivot to spread compression across
                // the palm side and keep the tendon taut on the other side.
                // The lateral capsules sit closer together during flexion.
                // Ease the taper out before the nail and contact pad.
                if t < 2.26 {
                    let arch = ((t - 0.5) / 1.76 * std::f32::consts::PI).sin();
                    let drift = [0., -1.77, -0.45, 0.45, 1.78][f];
                    vertex += side * arch * (drift + 0.011 * radius * cs);
                }
                let joint = joints[hinge];
                let d = p.distance(joint).copysign(t - hinge as f32);
                let dorsal = (-sn).max(0.);
                let span = if hinge == 1 {
                    radius * (1.24 + 0.57 * flex)
                } else {
                    // End the blend before the nail and fingertip pad.
                    (0.25 * joint.distance(joints[3])).min(radius * 0.60)
                };
                let u = (0.5 + 0.5 * d / span).clamp(0., 1.);
                // Give the dorsal capsule a little extra volume over the
                // hinge where the linear skinning blend pulls inwards.
                if t < 2.26 {
                    let proximal = hinge == 1;
                    let cap = bell((d + 0.38) / (radius * if proximal { 0.91 } else { 0.66 }));
                    let rise = if proximal { 0.091 } else { 0.048 };
                    // A narrow central extensor and paired lateral bands
                    // flatten out over the knuckle and lift off the shaft.
                    let band =
                        dorsal * (0.54 * bell(cs / 0.27) + 0.31 * bell((cs.abs() - 0.69) / 0.19));
                    vertex -=
                        pad * (radius * rise * dorsal.powi(2) * cap + band * (1. - 0.62 * cap));
                    // The heads of the phalanges flare to either side,
                    // slightly proximal to the transverse skin folds.
                    let flare = bell((d + 1.30 - 1.05 * cs) / (0.79 * radius));
                    vertex += side * (0.045 * radius * cs * flare);
                    vertex -= pad * (0.28 * dorsal * flare * bell((cs.abs() - 0.57) / 0.25));
                }
                u * u * (3. - 2. * u)
            } else {
                ((t - hinge as f32) / (0.51 + 0.28 * flex) + 0.5).clamp(0., 1.)
            };
            next.push(add(m, vertex, (parent, first + hinge, weight)));
        }
        if s.closeup && m.detail == 0 && f != 0 && matches!(row, 4 | 5 | 10 | 11) {
            // The skin buckles across the extensor hood, not in a complete
            // ring. Stagger each fold slightly over the two side bands.
            let start = prev.clone();
            for k in 0..2 {
                let mut fold = Vec::with_capacity(n);
                for j in 0..n {
                    let (sn, cs) = (TAU * j as f32 / n as f32).sin_cos();
                    let dorsal = (-sn).max(0.);
                    let u = if k == 0 { 0.33 } else { 0.67 }
                        + dorsal * (0.10 * cs * cs + 0.03 * cs * (f as f32 - 2.5));
                    let near = (k == 0) == (row % 2 == 1);
                    let depth = if near { 0.16 } else { -0.18 };
                    let sweep = (0.24 * cs + 0.13 * (f as f32 - 2.5)) * if near { 1. } else { -1. };
                    let crest = bell((cs + sweep) / 0.78);
                    let a = &m.points[start[j] as usize];
                    let b = &m.points[next[j] as usize];
                    let p = a.p.lerp(b.p, u)
                        - pad * (depth * dorsal * crest * if row < 10 { 1. } else { 0.74 });
                    let w = a.w.2 + (b.w.2 - a.w.2) * u;
                    fold.push(add(m, p, (parent, first + hinge, w)));
                }
                for j in 0..n {
                    let l = (j + 1) % n;
                    quad(m, prev[j], prev[l], fold[j], fold[l]);
                }
                prev = fold;
            }
        }
        if sculpt && m.detail == 0 && (row == 0 || (f == 0 && row == 6)) {
            // A separate loop between the shared web and the first moving
            // section lets the skin fold around the knuckle. On the thumb,
            // run it over the thenar eminence and back into the saddle.
            let mut bridge = Vec::with_capacity(n);
            for j in 0..n {
                let root = &m.points[prev[j] as usize];
                let shaft = &m.points[next[j] as usize];
                let mut q = root.p.lerp(shaft.p, 0.48);
                let (sn, cs) = (TAU * j as f32 / n as f32).sin_cos();
                let w = if f == 0 {
                    q += Vec3::new(-1.3 * cs, 1.8 * sn, 2.8 * cs);
                    (hand, first, 0.72 + 0.24 * cs)
                } else {
                    q += Vec3::new(-0.7 * cs * cs, 0.88 * sn, 0.28 * cs);
                    let wrap = if s.closeup { 0.12 * (-sn).max(0.) } else { 0. };
                    (hand, first, 0.78 + 0.11 * sn - 0.15 * cs * cs + wrap)
                };
                bridge.push(add(m, q, w));
            }
            for j in 0..n {
                let k = (j + 1) % n;
                quad(m, prev[j], prev[k], bridge[j], bridge[k]);
            }
            prev = bridge;
        }
        for j in 0..n {
            let k = (j + 1) % n;
            quad(m, prev[j], prev[k], next[j], next[k]);
        }
        prev = next;
    }
    for j in 1..n - 1 {
        m.indices.extend([prev[0], prev[j], prev[j + 1]]);
    }
    if m.detail > 0 {
        return;
    }
    // The arched nail tapers into the cuticle and ends in a short free edge.
    // All vertices are rigidly anchored to the distal phalanx.
    m.joint(first + 2);
    let start = m.points.len() as u32;
    for (row, (t, r, span)) in [
        (2.26, 0.79, 0.34),
        (2.32, 0.813, 0.60),
        (2.4, 0.82, 0.69),
        (2.56, 0.82, 0.72),
        (2.70, 0.80, 0.72),
        (2.82, 0.74, 0.69),
        (2.87, 0.69, 0.58),
    ]
    .into_iter()
    .enumerate()
    {
        let (p, pad, side) = frame(t);
        for col in 0..=8 {
            let u = col as f32 / 4. - 1.;
            let (sn, cs) = (u * span).sin_cos();
            let position = if s.closeup {
                // Shorter corners at the tip and a shallow curved eponychium.
                // Tuck each lateral nail fold into its bed. The central
                // arch continues beyond the pad as a narrow free edge.
                let arc = [0.041, 0.035, 0.014, 0., -0.011, -0.028, -0.045][row];
                let (p, pad, side) = frame(t + arc * u * u);
                let bed = [0.782, 0.818, 0.828, 0.821, 0.803, 0.757, 0.736][row];
                let pinch = [0.035, 0.046, 0.051, 0.053, 0.05, 0.035, 0.012][row];
                p + (side * sn * [1.05, 0.99, 1.01, 0.97, 0.92][f] - pad * cs)
                    * (radius * (bed - pinch * u.powi(4)))
            } else {
                p + (side * sn - pad * cs) * r * radius
            };
            m.point(position, Paint::Skin(if row == 6 { 1.18 } else { 1.085 }));
            if row > 0 && col < 8 {
                let a = start + (row as u32 - 1) * 9 + col;
                quad(m, a, a + 1, a + 9, a + 10);
            }
        }
    }
}

// Round the saddle and the free edges of the webs where three independently
// oriented rings meet. Use only neighbours already joined by a skin edge.
// The wrist ring belongs to the sleeve and uses world coordinates.
fn fair_webs(m: &mut Mesh, first: usize, faces: usize) {
    let mut samples = vec![(Vec3::ZERO, 0u32); m.points.len() - first];
    for _ in 0..2 {
        samples.fill((Vec3::ZERO, 0));
        for tri in m.indices[faces..].chunks_exact(3) {
            for j in 0..3 {
                let a = tri[j] as usize;
                let b = tri[(j + 1) % 3] as usize;
                if a >= first && b >= first {
                    samples[a - first].0 += m.points[b].p;
                    samples[a - first].1 += 1;
                }
            }
        }
        for (point, &(sum, n)) in m.points[first..].iter_mut().zip(&samples) {
            let p = point.p;
            if n > 0 && p.x > 12. && p.x < 105. && matches!(point.paint, Paint::Skin(1.0)) {
                let thumb = bell((p.x - 42.) / 26.) * bell((p.z - 33.) / 16.);
                let web = bell((p.x - 96. + (-p.z).max(0.) * 0.32) / 10.);
                point.p = p.lerp(sum / n as f32, (0.68 * thumb).max(0.46 * web));
            }
        }
    }
}

pub(super) fn build(m: &mut Mesh, s: &Shape) {
    m.part("hands");
    for (i, k) in [1., -1.].into_iter().enumerate() {
        let hand = s.arm_joints[i][2];
        let first = m.points.len();
        let faces = m.indices.len();
        let mut wrist = std::mem::take(&mut m.wrist_rings[i]);
        if k < 0. && !wrist.is_empty() {
            wrist[1..].reverse();
        }
        let roots = palm(m, hand, wrist, s);
        for (f, root) in roots.into_iter().enumerate() {
            digit(m, hand, f, root, s);
        }
        if s.sculpt && m.detail == 0 {
            fair_webs(m, first, faces);
        }
        let distal = Vec3::new(k * 0.68, -0.733212, 0.);
        let normal = Vec3::new(-k * 0.733212, -0.68, 0.);
        for v in &mut m.points[first..] {
            let p = v.p;
            v.p = s.arms[i][2] + (distal * p.x + normal * p.y + Vec3::Z * p.z) * 0.001;
        }
        if k < 0. {
            for t in m.indices[faces..].chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn wrist_webs_and_digits_make_one_closed_skin_per_hand() {
    use super::BodyStyle;
    use std::collections::HashSet;
    for style in [
        BodyStyle::Fitted,
        BodyStyle::Training,
        BodyStyle::Sculpted,
        BodyStyle::SculptedTraining,
        BodyStyle::Closeup,
        BodyStyle::CloseupTraining,
    ] {
        for detail in 0..2 {
            let shape = style.shape(0, detail);
            let mesh = Mesh::build(&shape);
            let mut edges = HashSet::new();
            let mut adj = vec![vec![]; mesh.points.len()];
            // The nail plates deliberately have an open edge at the tip.
            let skin = |i: usize| {
                let v = &mesh.points[i];
                matches!(v.paint, Paint::Skin(1.0)) && matches!(v.part.as_str(), "hands" | "coat")
            };
            for tri in mesh.indices.chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|k| k as usize);
                if ![a, b, c].into_iter().all(skin) {
                    continue;
                }
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    assert!(edges.insert((u, v)));
                    adj[u].push(v);
                }
            }
            let mut seen = vec![false; mesh.points.len()];
            for hand in [12, 31] {
                let root = mesh
                    .points
                    .iter()
                    .position(|v| v.part == "hands" && v.w.0 == hand)
                    .unwrap();
                let mut stack = vec![root];
                let mut touched = [false; 16];
                let mut wrist = false;
                while let Some(i) = stack.pop() {
                    if std::mem::replace(&mut seen[i], true) {
                        continue;
                    }
                    let p = &mesh.points[i];
                    if p.part == "hands" {
                        let (a, b, w) = p.w;
                        assert!((0.0..=1.0).contains(&w));
                        assert!(a >= hand - 1 && b <= hand + 15 && a <= b);
                        if a > hand {
                            assert_eq!((a - hand - 1) / 3, (b - hand - 1) / 3);
                        }
                        if a >= hand && w < 1. {
                            touched[a - hand] = true;
                        }
                        if w > 0. {
                            touched[b - hand] = true;
                        }
                    } else {
                        wrist = true;
                    }
                    for &j in &adj[i] {
                        assert!(edges.contains(&(j, i)), "open skin at {i} to {j}");
                        stack.push(j);
                    }
                }
                assert!(touched.into_iter().all(|v| v));
                if style.training() {
                    assert!(wrist);
                }
            }
            for (i, v) in mesh.points.iter().enumerate() {
                if v.part == "hands" && skin(i) {
                    assert!(seen[i], "disconnected hand vertex {i}");
                }
            }
        }
    }
}
