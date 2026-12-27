// SPDX-License-Identifier: Apache-2.0
//! Refit the measured EOH2 blink to an edited neutral face. Work in mm
//! around each eye, with the original calibrated closure as the reference.
use crate::{mapping::Head, surface};
use anyhow::{Context, Result, ensure};
use eo_agents::{
    dna::Model,
    morphs::{f16_to_f32, f32_to_f16},
};
use glam::{DVec3, Vec3};
use serde_json::{Value, json};

const STEPS: usize = 100;
const STATIONS: usize = 33;

fn weights(step: usize) -> [f64; 2] {
    let w = step as f64 / STEPS as f64;
    [w, 4. * w * (1. - w)]
}

fn at(base: DVec3, delta: [DVec3; 2], w: [f64; 2]) -> DVec3 {
    base + delta[0] * w[0] + delta[1] * w[1]
}

struct Eye {
    corners: [usize; 2],
    lids: [Vec<usize>; 2],
}

impl Eye {
    fn read(side: &str, marks: &Value, skin: &[usize]) -> Result<Self> {
        let index = |id: &Value| -> Result<usize> {
            let index = id.as_u64().context("invalid eyelid landmark")?;
            skin.get(index as usize).copied().context("eyelid index")
        };
        let corner = |end| index(&marks[format!("pt_eye_corner_{end}_{side}")]["vID"]);
        let curve = |lid| -> Result<Vec<usize>> {
            let key = format!("crv_eyelid_{lid}_{side}");
            let ids = marks[key]["vIDs"].as_array().context("missing lid curve")?;
            ensure!((3..=256).contains(&ids.len()), "invalid lid curve");
            ids.iter().map(index).collect()
        };
        Ok(Self {
            corners: [corner("inner")?, corner("outer")?],
            lids: [curve("upper")?, curve("lower")?],
        })
    }

    fn center(&self, base: &[DVec3]) -> (DVec3, f64) {
        let [a, b] = self.corners.map(|i| base[i]);
        ((a + b) * 0.5, (b.x - a.x).abs() * 0.5)
    }

    // The landmark arrays are sets, not polylines. Compare each eye at
    // equal fractions of its own measured width, away from the canthi.
    fn curves(
        &self,
        base: &[DVec3],
        delta: &[[DVec3; 2]],
        w: [f64; 2],
    ) -> Result<[[DVec3; STATIONS]; 2]> {
        let (center, span) = self.center(base);
        let mut curves = [[DVec3::ZERO; STATIONS]; 2];
        for (ids, points) in self.lids.iter().zip(&mut curves) {
            let mut line: Vec<_> = ids.iter().map(|&i| at(base[i], delta[i], w)).collect();
            line.sort_by(|a, b| a.x.total_cmp(&b.x));
            for (j, point) in points.iter_mut().enumerate() {
                let x = center.x + span * (1.52 * j as f64 / (STATIONS - 1) as f64 - 0.76);
                let k = line.partition_point(|p| p.x < x);
                ensure!(k > 0 && k < line.len(), "eyelid leaves contact interval");
                let (a, b) = (line[k - 1], line[k]);
                *point = a.lerp(b, (x - a.x) / (b.x - a.x));
            }
        }
        Ok(curves)
    }

    fn gaps(&self, base: &[DVec3], delta: &[[DVec3; 2]], w: [f64; 2]) -> Result<[f64; STATIONS]> {
        let [upper, lower] = self.curves(base, delta, w)?;
        Ok(std::array::from_fn(|i| upper[i].y - lower[i].y))
    }
}

// Measure signed clearance against the visible globe, including the
// corneal bulge. The source already has a small underlap on the inside
// of the lid. Preserve its depth rather than introducing a new overlap.
fn clearance(globe: &[[usize; 3]], base: &[DVec3], curves: [[DVec3; STATIONS]; 2]) -> Result<f64> {
    let mut lowest = f64::INFINITY;
    for p in curves.into_iter().flatten() {
        let mut front = f64::NEG_INFINITY;
        for t in globe {
            let [a, b, c] = t.map(|i| base[i]);
            let (u, v, d) = (b - a, c - a, p - a);
            let det = u.x * v.y - u.y * v.x;
            if det.abs() < 1e-10 {
                continue;
            }
            let s = (d.x * v.y - d.y * v.x) / det;
            let t = (u.x * d.y - u.y * d.x) / det;
            if s >= -1e-5 && t >= -1e-5 && s + t <= 1.00001 {
                front = front.max(a.z + s * u.z + t * v.z);
            }
        }
        ensure!(front.is_finite(), "lid station missed its optical surface");
        lowest = lowest.min(p.z - front);
    }
    Ok(lowest)
}

fn fit_depth(
    globe: &[[usize; 3]],
    eye: &Eye,
    old: &[DVec3],
    new: &[DVec3],
    source: &[[DVec3; 2]],
    delta: &mut [[DVec3; 2]],
) -> Result<[f64; 2]> {
    let (center, span) = eye.center(new);
    let mut lift = [0.; 2];
    for (k, s) in [STEPS, STEPS / 2].into_iter().enumerate() {
        let reference = clearance(globe, old, eye.curves(old, source, weights(s))?)?;
        let posed = clearance(globe, new, eye.curves(new, delta, weights(s))?)?;
        // Sub-50 micron differences are below the residual of the
        // registered neutral head and must not drive a new deformation.
        lift[k] = if reference - posed > 0.05 {
            reference - posed
        } else {
            0.
        };
        ensure!(lift[k] < 0.5, "excessive corneal correction");
    }
    let smooth = |x: f64| {
        let t = x.clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    for (i, keys) in delta.iter_mut().enumerate() {
        let amount =
            smooth((1.55 - new[i].distance(center) / span) / 0.4) * smooth(keys[0].length() / 0.5);
        keys[0].z += amount * lift[0];
        if source[i][1] != DVec3::ZERO {
            keys[1].z += amount * (lift[1] - 0.5 * lift[0]);
        }
    }
    Ok(lift)
}

// Small dense least squares system. The fit is in an eye-local frame,
// so a height translation cannot affect the motion or its conditioning.
fn solve<const N: usize>(mut a: [[f64; N]; N], mut b: [DVec3; N]) -> Result<[DVec3; N]> {
    for j in 0..N {
        let scale = a[j][j];
        ensure!(scale > 1e-10, "degenerate eyelid fit");
        for x in &mut a[j] {
            *x /= scale;
        }
        b[j] /= scale;
        for i in 0..N {
            if i == j {
                continue;
            }
            let f = a[i][j];
            for k in j..N {
                a[i][k] -= f * a[j][k];
            }
            b[i] -= f * b[j];
        }
    }
    Ok(b)
}

fn basis(p: DVec3) -> [f64; 10] {
    let (x, y, z) = (p.x, p.y, p.z);
    [1., x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]
}

// Transport the closure through the surrounding rest deformation. A
// scalar gain alone stretches the folded lid and the wet line at different
// rates. Fitting the displacement locally keeps the depth of the arc.
fn transport(
    eye: &Eye,
    skin: &[usize],
    old: &[DVec3],
    new: &[DVec3],
    delta: &mut [[DVec3; 2]],
) -> Result<()> {
    let (center, span) = eye.center(old);
    let mut lhs = [[0.; 10]; 10];
    let mut rhs = [DVec3::ZERO; 10];
    for &i in skin {
        let p = (old[i] - center) / span;
        if p.length_squared() > 1.38f64.powi(2) {
            continue;
        }
        let weight = (-4. * p.length_squared()).exp();
        let v = basis(p);
        for j in 0..10 {
            rhs[j] += (new[i] - old[i]) * (v[j] * weight);
            for k in 0..10 {
                lhs[j][k] += v[j] * v[k] * weight;
            }
        }
    }
    let coeff = solve(lhs, rhs)?;
    let field = |p| {
        basis((p - center) / span)
            .into_iter()
            .zip(coeff)
            .map(|(a, b)| b * a)
            .sum::<DVec3>()
    };
    for (i, keys) in delta.iter_mut().enumerate() {
        if keys[0] == DVec3::ZERO {
            continue;
        }
        let distance = old[i].distance(center) / span;
        if distance > 1.8 {
            continue;
        }
        let blend = ((1.8 - distance) / 0.45).clamp(0., 1.);
        let shift = field(old[i]);
        let move_to = |d: DVec3| {
            let t = (d.length() / 3.).min(1.);
            let correction =
                field(old[i] + d) - shift + (shift - (new[i] - old[i])) * (t * t * (3. - 2. * t));
            d + correction * (blend * blend * (3. - 2. * blend))
        };
        let full = move_to(keys[0]);
        if keys[1] != DVec3::ZERO {
            keys[1] = move_to(keys[0] * 0.5 + keys[1]) - full * 0.5;
        }
        keys[0] = full;
    }
    Ok(())
}

fn rms(a: &[f64; STATIONS], b: &[f64; STATIONS]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / STATIONS as f64).sqrt()
}

// A small, smooth horizontal gain corrects the residual aperture. Fit
// alternate stations and keep the others independent for the final check.
fn gain(
    eye: &Eye,
    base: &[DVec3],
    delta: &mut [[DVec3; 2]],
    target: &[f64; STATIONS],
) -> Result<[f64; 2]> {
    let (center, span) = eye.center(base);
    let profile = |x: f64| {
        let u = (x - center.x) / span;
        let t = u.clamp(-1., 1.);
        let fade = ((1.4 - u.abs()) / 0.4).clamp(0., 1.);
        let f = fade * fade * (3. - 2. * fade);
        [
            1.,
            t * f,
            (2. * t * t - 1.) * f,
            (4. * t * t * t - 3. * t) * f,
            (8. * t.powi(4) - 8. * t * t + 1.) * f,
        ]
    };
    let mut c = [1., 0., 0., 0., 0.];
    let factor = |p: [f64; 5], c: [f64; 5]| p.into_iter().zip(c).map(|(a, b)| a * b).sum::<f64>();
    let residual = |c| -> Result<Vec<f64>> {
        let mut sample = vec![[DVec3::ZERO; 2]; base.len()];
        for &i in eye.lids.iter().flatten() {
            sample[i][0] = delta[i][0] * factor(profile(base[i].x), c);
        }
        let gaps = eye.gaps(base, &sample, weights(STEPS))?;
        let mut values = (0..STATIONS)
            .step_by(2)
            .map(|i| gaps[i] - target[i])
            .collect::<Vec<_>>();
        values.extend((1..5).map(|i| c[i] * [0., 0.6, 1., 1.45, 2.25][i]));
        for side in [-1., 1.] {
            values.push(5. * (factor(profile(center.x + side * span), c) - c[0]));
        }
        Ok(values)
    };
    for _ in 0..5 {
        let r = residual(c)?;
        let mut cols = Vec::new();
        for i in 0..5 {
            let mut d = c;
            d[i] += 0.0001;
            let mut col = residual(d)?;
            for (v, a) in col.iter_mut().zip(&r) {
                *v = (*v - a) * 10_000.;
            }
            cols.push(col);
        }
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let a = std::array::from_fn(|i| std::array::from_fn(|j| dot(&cols[i], &cols[j])));
        let b = std::array::from_fn(|i| DVec3::X * dot(&cols[i], &r));
        let step = solve::<5>(a, b)?;
        for i in 0..5 {
            c[i] -= step[i].x;
        }
    }
    let mut range = [1f64, 1.];
    for (i, keys) in delta.iter_mut().enumerate() {
        if keys[0] == DVec3::ZERO {
            continue;
        }
        let g = factor(profile(base[i].x), c);
        ensure!(
            (0.85..=1.15).contains(&g),
            "excessive residual blink gain {g}"
        );
        range[0] = range[0].min(g);
        range[1] = range[1].max(g);
        keys[0] *= g;
        keys[1] *= g;
    }
    Ok(range)
}

fn area([a, b, c]: [DVec3; 3]) -> DVec3 {
    (b - a).cross(c - a)
}

fn stored(p: DVec3) -> DVec3 {
    DVec3::from_array(
        p.to_array()
            .map(|x| f64::from(f16_to_f32(f32_to_f16((x * 0.001) as f32))) * 1000.),
    )
}

// A normal can legitimately turn through a large angle as the lid rolls.
// Compare to the same source pose, not to the open neutral mesh. Project
// a deficient triangle along its area gradient using only its existing
// sparse keys. The full and half samples are coupled at intermediate w.
fn preserve_area(
    head: &Head,
    old: &[DVec3],
    new: &[DVec3],
    source: &[[DVec3; 2]],
    delta: &mut [[DVec3; 2]],
    rows: &[[Option<usize>; 2]],
) -> Result<usize> {
    let faces: Vec<_> = head
        .triangles
        .iter()
        .copied()
        .filter(|t| head.roles[t[0]][3] != 0x87 && t.iter().any(|&i| rows[i][0].is_some()))
        .collect();
    let reference: Vec<_> = source.iter().map(|v| v.map(stored)).collect();
    let mut packed: Vec<_> = delta.iter().map(|v| v.map(stored)).collect();
    let mut corrected = 0;
    for pass in 0..=32 {
        let mut count = 0;
        for s in 0..=STEPS {
            let w = weights(s);
            for &tri in &faces {
                let a = area(tri.map(|i| at(old[i], reference[i], w)));
                let b = tri.map(|i| at(new[i], packed[i], w));
                let n = a.try_normalize().context("collapsed source blink")?;
                let deficit = 0.12 * a.length() - area(b).dot(n);
                if deficit <= 1e-6 {
                    continue;
                }
                ensure!(
                    s != 0 && pass < 32,
                    "unresolved lid triangle {tri:?} at {s}/{STEPS}"
                );
                let gradient =
                    std::array::from_fn::<_, 3, _>(|j| (b[(j + 1) % 3] - b[(j + 2) % 3]).cross(n));
                let mut norm = 0.;
                for (i, g) in tri.into_iter().zip(gradient) {
                    for k in 0..2 {
                        if rows[i][k].is_some() {
                            norm += g.length_squared() * w[k] * w[k];
                        }
                    }
                }
                ensure!(norm > 1e-12, "immovable eyelid fold");
                for (i, g) in tri.into_iter().zip(gradient) {
                    for k in 0..2 {
                        if rows[i][k].is_some() {
                            delta[i][k] += g * (1.2 * deficit * w[k] / norm);
                            packed[i][k] = stored(delta[i][k]);
                        }
                    }
                }
                count += 1;
            }
        }
        corrected += count;
        if count == 0 {
            break;
        }
    }
    Ok(corrected)
}

pub fn recalibrate(
    data: &mut [u8],
    old: &[Vec3],
    new: &[Vec3],
    model: &Model,
    landmarks: &[u8],
) -> Result<Value> {
    let head = Head::read(data, model)?;
    let n = head.points.len();
    ensure!(
        old.len() == n && new == head.points && old.iter().all(|p| p.is_finite()),
        "wrong blink rest geometry"
    );
    let marks: Value = serde_json::from_slice(landmarks)?;
    let mut skin = vec![usize::MAX; model.meshes()[0].positions.len()];
    for (&i, corner) in head.skin_indices().iter().zip(&model.meshes()[0].corners) {
        skin[corner.position as usize] = i;
    }
    ensure!(!skin.contains(&usize::MAX), "missing skin position");
    let mm = |v: &[Vec3]| v.iter().map(|p| p.as_dvec3() * 1000.).collect::<Vec<_>>();
    let (old, new) = (mm(old), mm(new));
    let mut changes = Vec::new();
    let mut report = json!({});
    let start = 16 + n * 52 + head.triangles.len() * 12;
    for (side, key) in [("l", 23u32), ("r", 24)] {
        let eye = Eye::read(side, &marks, &skin)?;
        let mut rows = vec![[None; 2]; n];
        let mut source = vec![[DVec3::ZERO; 2]; n];
        for (j, row) in data[start..].chunks_exact(32).enumerate() {
            let shape = u32::from_le_bytes(row[4..8].try_into()?);
            let Some(k) = [key, 0x8000 + key * 257].iter().position(|&id| id == shape) else {
                continue;
            };
            let i = u32::from_le_bytes(row[..4].try_into()?) as usize;
            ensure!(
                i < n && rows[i][k].replace(start + j * 32 + 8).is_none(),
                "invalid blink row"
            );
            source[i][k] = surface::xyz(&row[8..]).as_dvec3() * 1000.;
            ensure!(source[i][k].length() < 30., "invalid blink motion");
        }
        ensure!(
            rows.iter().any(|r| r[1].is_some())
                && eye.lids.iter().flatten().all(|&i| rows[i][0].is_some()),
            "missing {side} blink samples"
        );
        let (center, span) = eye.center(&new);
        ensure!(
            (8. ..=20.).contains(&span) && (8. ..=20.).contains(&eye.center(&old).1),
            "invalid eye span"
        );
        let globe: Vec<_> = head
            .triangles
            .iter()
            .copied()
            .filter(|t| matches!(head.roles[t[0]][3], 0x54 | 0x55) && new[t[0]].x * center.x > 0.)
            .collect();
        let target = eye.gaps(&old, &source, weights(STEPS))?;
        let reference: Vec<_> = source.iter().map(|v| v.map(stored)).collect();
        let before = eye.gaps(&new, &reference, weights(STEPS))?;
        // A rigid offset of the head or a brow-only edit does not
        // require refitting the lid. Keep the source samples bit exact.
        let shift = new[eye.corners[0]] - old[eye.corners[0]];
        let unchanged = eye
            .lids
            .iter()
            .flatten()
            .chain(globe.iter().flatten())
            .all(|&i| (new[i] - old[i] - shift).length() < 0.001);
        let mut delta = source.clone();
        let mut range = [1.; 2];
        let mut lift = [0.; 2];
        if !unchanged {
            transport(&eye, &skin, &old, &new, &mut delta)?;
            range = gain(&eye, &new, &mut delta, &target)?;
            lift = fit_depth(&globe, &eye, &old, &new, &source, &mut delta)?;
        }
        let corrected = preserve_area(&head, &old, &new, &source, &mut delta, &rows)?;
        // Follow the fitted support at full and half closure. EOH2 stores
        // the latter as a residual from half the full-strength displacement.
        for k in 0..2 {
            if unchanged && corrected == 0 {
                break;
            }
            let follow = head.offsets(model, |slot, j| {
                if slot != 0 {
                    return Vec3::ZERO;
                }
                at(
                    DVec3::ZERO,
                    delta[skin[j]],
                    weights(if k == 0 { STEPS } else { STEPS / 2 }),
                )
                .as_vec3()
                    * 0.1
            })?;
            let mut start = 0;
            while start < n {
                if head.roles[start][3] != 0x87 {
                    start += 1;
                    continue;
                }
                if rows[start][k].is_some() {
                    // Keep the original tip trajectory relative to the
                    // root. A triangle can turn abruptly as the lid folds.
                    let root = (follow[start] + follow[start + 1]).as_dvec3() * 500.;
                    let previous = (source[start][k] + source[start + 1][k]) * 0.5;
                    let base = (delta[start][0] + delta[start + 1][0]) * (k as f64 * 0.25);
                    for i in start..start + 12 {
                        ensure!(rows[i][k].is_some(), "partial blink ribbon");
                        delta[i][k] = source[i][k] - previous + root - base;
                    }
                }
                start += 12;
            }
        }
        let packed: Vec<_> = delta.iter().map(|v| v.map(stored)).collect();
        let mut last = eye.gaps(&new, &packed, weights(0))?;
        let mut extra_depth = 0f64;
        for s in 1..=STEPS {
            let next = eye.gaps(&new, &packed, weights(s))?;
            ensure!(
                last.iter().zip(next).all(|(a, b)| *a > b),
                "{side} blink opens at step {s}"
            );
            if s % (STEPS / 4) == 0 {
                let old_clearance =
                    clearance(&globe, &old, eye.curves(&old, &reference, weights(s))?)?;
                let new_clearance =
                    clearance(&globe, &new, eye.curves(&new, &packed, weights(s))?)?;
                extra_depth = extra_depth.max(old_clearance - new_clearance);
            }
            last = next;
        }
        ensure!(
            extra_depth < 0.1,
            "{side} extra penetration {extra_depth} mm"
        );
        let target = eye.gaps(&old, &reference, weights(STEPS))?;
        let error = rms(&last, &target);
        let held_out = ((1..STATIONS)
            .step_by(2)
            .map(|i| (last[i] - target[i]).powi(2))
            .sum::<f64>()
            / (STATIONS / 2) as f64)
            .sqrt();
        ensure!(
            held_out < 0.1 && error < 0.1 && last.iter().all(|x| (-0.45..=0.2).contains(x)),
            "{side} excessive closure error {error} mm"
        );
        for (i, keys) in rows.iter().enumerate() {
            for k in 0..2 {
                if let Some(at) = keys[k] {
                    if delta[i][k] == source[i][k] {
                        continue;
                    }
                    let p = (delta[i][k] * 0.001).as_vec3();
                    ensure!(
                        p.is_finite() && p.length() < 0.03,
                        "unsafe blink displacement"
                    );
                    changes.push((at, p));
                }
            }
        }
        report[side] = json!({"gain_range":range, "depth_lift_mm":lift, "max_extra_depth_mm":extra_depth,
            "rms_before_mm":rms(&before,&target), "rms_after_mm":error, "holdout_rms_mm":held_out,
            "closed_mm":[last.iter().copied().fold(f64::INFINITY,f64::min),last.iter().copied().fold(f64::NEG_INFINITY,f64::max)],
            "triangle_corrections":corrected});
    }
    for (at, p) in changes {
        surface::put(&mut data[at..], p);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_uses_the_half_key_and_sorts_each_lid_by_position() {
        let eye = Eye {
            corners: [0, 1],
            lids: [vec![2, 0, 1], vec![1, 3, 0]],
        };
        let points = [
            DVec3::NEG_X * 14.,
            DVec3::X * 14.,
            DVec3::Y * 5.,
            DVec3::NEG_Y * 5.,
        ];
        let mut delta = [[DVec3::ZERO; 2]; 4];
        delta[2] = [DVec3::NEG_Y * 9., DVec3::NEG_Y * 0.25];
        delta[3][0] = DVec3::Y;
        for (step, expected) in [(0, 10.), (50, 4.75), (100, 0.)] {
            let gaps = eye.gaps(&points, &delta, weights(step)).unwrap();
            assert_eq!(gaps[STATIONS / 2], expected);
            let taller = points.map(|p| p + DVec3::Y * 100.);
            let shifted = eye.gaps(&taller, &delta, weights(step)).unwrap();
            assert!(rms(&gaps, &shifted) < 1e-12);
        }
    }

    #[test]
    fn depth_selects_the_front_surface_at_the_same_xy() {
        let triangle = [DVec3::ZERO, DVec3::X, DVec3::Y];
        let mut points = triangle.to_vec();
        points.extend(triangle.map(|p| p + DVec3::Z));
        let globe = [[0, 1, 2], [3, 4, 5]];
        let samples = [[DVec3::new(0.2, 0.3, 0.75); STATIONS]; 2];
        assert_eq!(clearance(&globe, &points, samples).unwrap(), -0.25);
        assert!(clearance(&globe, &points, [[DVec3::ONE; STATIONS]; 2]).is_err());
    }
}
