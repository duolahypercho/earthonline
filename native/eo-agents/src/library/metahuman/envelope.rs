//! Derive the low frequency shape of a verified, fitted outfit and haircut.
//! Preserve indexing: the facial deltas, strand roots and contact solver all
//! refer to the original vertex and triangle numbers.
use super::{AgentVertex, Mesh};
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use crate::vehicles::pack_normal;
use glam::{IVec3, Vec2, Vec3, Vec3Swizzles};
use std::collections::HashMap;

fn normal(v: &AgentVertex) -> Vec3 {
    let [x, y, z, _] = v.normal;
    Vec3::new(x as f32, y as f32, z as f32).normalize_or(Vec3::Y)
}

fn extent(points: impl Iterator<Item = Vec2>) -> Option<(Vec2, Vec2)> {
    let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
    let mut count = 0;
    for p in points {
        lo = lo.min(p);
        hi = hi.max(p);
        count += 1;
    }
    (count >= 8 && (hi - lo).min_element() > 0.025).then(|| ((lo + hi) * 0.5, (hi - lo) * 0.5))
}

/// Taper a loose high-top opening around the measured ankle. The rigid sole,
/// toe, laces and the lower edge of the upper retain their authored shape.
pub(super) fn footwear(mesh: &mut Mesh) {
    let vs = &mut mesh.tier.vertices;
    let extra = &mesh.extra;
    for foot in [J_L_FOOT, J_R_FOOT] {
        let collar = |i: usize, v: &AgentVertex| {
            extra[i].attrs[3] == 9 && v.joints[0] as usize == foot && v.weights[0] == 255
        };
        let top = vs
            .iter()
            .enumerate()
            .filter(|&(i, v)| collar(i, v))
            .map(|(_, v)| v.pos[1])
            .fold(0., f32::max);
        if !(0.11..=0.20).contains(&top) {
            continue;
        }
        let Some((centre, radius)) = extent(vs.iter().enumerate().filter_map(|(i, v)| {
            (collar(i, v) && v.pos[1] > top - 0.003).then(|| Vec3::from(v.pos).xz())
        })) else {
            continue;
        };
        if radius.max_element() > 0.085 {
            continue;
        }
        let Some((ankle, skin)) = extent(vs.iter().zip(extra).filter_map(|(v, e)| {
            let p = Vec3::from(v.pos);
            (e.attrs[3] == 0x52 && (p.y - top).abs() < 0.010 && p.xz().distance(centre) < 0.08)
                .then(|| p.xz())
        })) else {
            continue;
        };
        if ankle.distance(centre) > 0.031 {
            continue;
        }
        let rate = ((skin + Vec2::splat(0.007)) / radius).clamp(Vec2::splat(0.64), Vec2::ONE);
        let taper = 0.047;
        for (i, v) in vs.iter_mut().enumerate() {
            let p = Vec3::from(v.pos);
            if !collar(i, v) || p.y <= top - taper {
                continue;
            }
            let u = ((p.y - top) / taper + 1.).clamp(0., 1.);
            let w = u * u * (3. - 2. * u);
            let delta = ankle - centre + (p.xz() - centre) * (rate - Vec2::ONE);
            let q = p.xz() + delta * w;
            v.pos = [q.x, p.y, q.y];
            // Inverse transpose of the differentiable collar taper.
            let n = normal(v);
            let nxz = n.xz() / Vec2::ONE.lerp(rate, w);
            let ny = n.y - nxz.dot(delta) * (6. * u * (1. - u) / taper);
            v.normal = pack_normal(Vec3::new(nxz.x, ny, nxz.y).normalize());
        }
    }
}

// Around a shared hinge the distance to the tangent plane estimates
// the local radius. The unused second body byte stores half mm.
// Leave hands, shoes and blended shoulder/pelvis regions to their own
// constraints. A rigid vertex has no lost radius to restore.
fn hinge(v: &AgentVertex, bind: &[[f32; 3]]) -> u8 {
    use crate::pose_pool::{J_L_CALF, J_L_FARM, J_R_CALF, J_R_FARM};
    if v.weights[1] == 0 {
        return 0;
    }
    let mut joint = None;
    let mut knee = false;
    let mut coverage = 0;
    for j in [J_L_CALF, J_R_CALF, J_L_FARM, J_R_FARM] {
        let mut w = [0u32; 2];
        for (&bone, &weight) in v.joints.iter().zip(&v.weights) {
            let bone = bone as usize;
            if bone == j || bone + 1 == j {
                w[j - bone] += u32::from(weight);
            }
        }
        if w[0].min(w[1]) > 0 {
            joint = bind.get(j);
            knee = matches!(j, J_L_CALF | J_R_CALF);
            coverage = w[0] + w[1];
            break;
        }
    }
    let Some(&centre) = joint else { return 0 };
    let delta = Vec3::from(v.pos) - Vec3::from(centre);
    let mask = ease((coverage as f32 - 224.) / 31.) * ease((0.135 - delta.length()) / 0.05);
    let n = normal(v);
    let mut radius = n.dot(delta).max(0.);
    if knee && delta.z > 0. {
        // In flexion about X the y-z projection contracts. At the
        // kneecap the surface slopes away from the radius. Solve for
        // the first-order displacement along the actual normal. Fade
        // off laterally and leave the hollow behind the knee free.
        let slope = (1. - n.x * n.x).max(0.08);
        let projected = (delta.y * delta.y + delta.z * delta.z) / (radius.max(0.010) * slope);
        let weight = ease(delta.z / 0.035) * ease(n.z / 0.35);
        radius += weight * (projected.min(0.10) - radius);
    }
    (2000. * radius * mask).round() as u8
}

pub(super) fn hinges(mesh: &mut Mesh, bind: Option<&[[f32; 3]]>) {
    for (v, e) in mesh.tier.vertices.iter().zip(&mut mesh.extra) {
        if matches!(e.attrs, [150, _, _, 0x52]) {
            e.attrs[1] = bind.map_or(0, |b| hinge(v, b));
        }
    }
}

fn ease(t: f32) -> f32 {
    let v = t.clamp(0., 1.);
    v * v * (3. - 2. * v)
}

// The shirt is fitted to the body under the arms. Add slack below those
// anchors, keeping the neckline and the sleeves fixed. Two compression
// folds rise toward the side seams above the waistband.
fn drape(p: Vec3) -> f32 {
    // Distances in shirt lengths, with zero at the lower hem. The smooth
    // field avoids discontinuities at split UVs and vanishes at the sleeves.
    let Vec3 { x, y, z } = p;
    let waist = ease(y / 0.095) * ease((0.65 - y) / 0.35);
    let front = ease((z + 0.14) / 0.30);
    let curve = 0.47 * x * x + 0.018 * (8. * x).sin();
    let fold = |d: f32, width: f32| {
        let q = d / width;
        q * (-q * q).exp()
    };
    let waves = 0.011 * fold(y - 0.124 - curve, 0.047)
        - 0.007 * fold(y - 0.218 - 0.208 * x - curve, 0.056)
        + 0.005 * fold(y - 0.303 + 0.34 * x - 0.32 * x * x, 0.066);
    let fall = (x * 39. + 2. * y + 0.68 * (12. * y + 3. * x).sin()).sin();
    let loose = 0.010 * waist + 0.004 * ease((0.14 - y) / 0.12);
    (loose + waist * (0.43 + 0.57 * front) * (waves + 0.0020 * fall)).max(0.)
}

pub(super) fn garment(mesh: &mut Mesh) {
    let mut hem = f32::MAX;
    let mut collar = f32::MIN;
    for (v, e) in mesh.tier.vertices.iter().zip(&mesh.extra) {
        if matches!(e.attrs, [127, _, _, 0x59]) {
            hem = hem.min(v.pos[1]);
            collar = collar.max(v.pos[1]);
        }
    }
    let length = collar - hem;
    if !(0.35..=0.90).contains(&length) {
        return;
    }
    let slack = |p| drape((p - Vec3::Y * hem) / length) * length;
    for (v, e) in mesh.tier.vertices.iter_mut().zip(&mesh.extra) {
        if !matches!(e.attrs, [127, _, _, 0x59]) {
            continue;
        }
        let p = Vec3::from(v.pos);
        let offset = slack(p);
        if offset <= 0. {
            continue;
        }
        let n = normal(v);
        let radial = Vec3::new(p.x, 0., p.z).normalize_or_zero();
        let slope = |axis: Vec3| (slack(p + axis * 0.001) - slack(p - axis * 0.001)) / 0.002;
        let grad = Vec3::new(slope(Vec3::X), slope(Vec3::Y), slope(Vec3::Z));
        v.pos = (p + radial * offset).to_array();
        v.normal = pack_normal((n - n.dot(radial) * grad).normalize_or(n));
    }
}

// A local sample of each ribbon segment is enough to reconstruct the mass
// beneath the flyaways. Limit the influence of long outliers, keep the fade at
// the temple, and take a short tangential average across the original shell.
pub(super) fn curls(mesh: &mut Mesh) {
    const CELL: f32 = 0.009;
    let vs = &mut mesh.tier.vertices;
    let extra = &mesh.extra;
    let cell = |p: Vec3| (p / CELL).floor().as_ivec3();
    let mut ribbons = HashMap::<IVec3, Vec<Vec3>>::new();
    let mut shell = Vec::new();
    for (i, (v, e)) in vs.iter().zip(extra).enumerate() {
        let [kind, _, coverage, flags] = e.attrs;
        match (kind, flags) {
            (crate::HERO_GROOM_FLYAWAY, 0x86) if i % 2 == 0 => {
                let p = Vec3::from(v.pos);
                ribbons.entry(cell(p)).or_default().push(p);
            }
            (0xfd, 6) if coverage > 0 => shell.push(i),
            _ => (),
        }
    }
    if ribbons.is_empty() || shell.is_empty() {
        return;
    }
    let mut heights = Vec::with_capacity(256);
    let mut mass = vec![0.; vs.len()];
    for &i in &shell {
        let p = Vec3::from(vs[i].pos);
        let n = normal(&vs[i]);
        let mid = cell(p + 0.008 * n);
        heights.clear();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let Some(list) = ribbons.get(&(mid + IVec3::new(x, y, z))) else {
                        continue;
                    };
                    for &sample in list {
                        let d = sample - p;
                        let h = d.dot(n);
                        if (0.0..0.019).contains(&h)
                            && (d - h * n).length_squared() < 0.0075 * 0.0075
                        {
                            heights.push(h);
                        }
                    }
                }
            }
        }
        if heights.len() >= 8 {
            let k = 2 * heights.len() / 3;
            let h = *heights.select_nth_unstable_by(k, f32::total_cmp).1;
            mass[i] = (h * 0.64).min(0.008);
        }
    }
    let mut sum = vec![(0., 0u16); vs.len()];
    for tri in mesh.tier.indices.chunks_exact(3) {
        if extra[tri[0] as usize].attrs[0] != 0xfd {
            continue;
        }
        for j in 0..3 {
            let (total, count) = &mut sum[tri[j] as usize];
            *total += mass[tri[(j + 1) % 3] as usize];
            *count = count.saturating_add(1);
        }
    }
    let mut lo = Vec3::from(mesh.tier.min);
    let mut hi = Vec3::from(mesh.tier.max);
    for i in shell {
        let (sum, count) = sum[i];
        let coverage = extra[i].attrs[2] as f32 / 255.;
        let height = (mass[i] * 0.69 + 0.31 * sum / f32::from(count.max(1))) * coverage;
        let q = Vec3::from(vs[i].pos) + normal(&vs[i]) * height;
        lo = lo.min(q);
        hi = hi.max(q);
        vs[i].pos = q.to_array();
    }
    mesh.tier.min = lo.to_array();
    mesh.tier.max = hi.to_array();
}
