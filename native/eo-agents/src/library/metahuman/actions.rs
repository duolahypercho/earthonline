//! Bounded additional actions for a measured head with sparse expressions.
//! All work here runs once, after integrity, topology and attachment checks.
//! The rest mesh, verified source shapes and their pair correctives stay intact.

use super::expressions::{ACTIONS, PAIR_KEYS, Samples};
use super::{Hero, Mesh};
use crate::HeroMorphDelta;
use crate::morphs::*;
use anyhow::{Result, ensure};
use glam::Vec3;

fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn influence(x: f32, radius: f32) -> f32 {
    ramp(radius, 0., x.abs())
}

fn displacement(row: &[HeroMorphDelta], shape: usize) -> Vec3 {
    row.iter()
        .find(|d| d.shape_and_dx as u16 as usize == shape)
        .map_or(Vec3::ZERO, |d| unpack_morph_delta(*d).1)
}

// Match the position, normal and compression already contributed by the
// two GPU rows at the sampled pose. A diagonal stores a half-strength
// residual. The renderer multiplies it by 4w(1-w), with its peak at 0.5.
fn linear_part(row: &[HeroMorphDelta], pair: usize) -> (Vec3, Vec3, f32) {
    let a = (pair >> 8) & 0x7f;
    let b = pair & 0xff;
    let mut p = Vec3::ZERO;
    let mut n = Vec3::ZERO;
    let mut strain = 0.;
    for d in row {
        let k = d.shape_and_dx as u16 as usize;
        if k == a || k == b {
            let (_, dp, dn) = unpack_morph_delta(*d);
            p += dp;
            n += dn;
            strain += f16_to_f32((d.dnz_pad >> 16) as u16);
        }
    }
    let w = if a == b { 0.5 } else { 1. };
    (p * w, n * w, strain * w)
}

#[derive(Clone, Copy)]
pub(super) struct FaceFrame {
    origin: Vec3,
    pub(super) scale: f32,
}

impl FaceFrame {
    pub(super) fn new(hero: &Hero, offset: Vec3) -> Option<Self> {
        let [a, b] = hero.eyes.map(|p| Vec3::from_slice(&p));
        let spacing = a.distance(b);
        (0.046..=0.086).contains(&spacing).then_some(Self {
            origin: (a + b) * 0.5 + offset,
            scale: spacing / 0.068,
        })
    }

    pub(super) fn mm(&self, p: [f32; 3]) -> Vec3 {
        (Vec3::from(p) - self.origin) * (1000. / self.scale)
    }

    // Preserve the opposing edges that touch. An error small enough for
    // a cheek can leave a slit between the lips or inside a blink.
    pub(super) fn contact(&self, p: [f32; 3]) -> bool {
        let Vec3 { x, y, z } = self.mm(p);
        let lateral = x.abs();
        let lid = (lateral - 34.).abs() < 15. && (-9.0..7.5).contains(&y) && z > 6.;
        let seam = y + 76.5 + 3. * ramp(8., 30., lateral);
        let mouth = lateral < 28. && seam.abs() < 3.5 && z > 17.;
        lid || mouth
    }
}

struct Rest {
    mm: Vec3,
    lower: f32,
    blink: Vec3,
    tag: u8,
    tongue: bool,
}

impl Rest {
    // Eye-relative coordinates in millimetres, normalized by eye spacing.
    // Upper and lower lips coincide in a closed mouth. Their displacement
    // under the verified jaw action distinguishes them at the contact line.
    fn action(&self, key: usize) -> Vec3 {
        let Vec3 { x, y, z } = self.mm;
        let ax = x.abs();
        let left = ramp(-9., 9., x);
        let bilateral = |first: usize| if key == first { left } else { 1. - left };
        let sign = x.signum();
        if matches!(key, AK_EYE_WIDE_L | AK_EYE_WIDE_R) {
            // Move the lid, tear line and lashes as one. Do not move the globe.
            return -0.16 * self.blink * bilateral(AK_EYE_WIDE_L) * 1000.;
        }
        if matches!(key, AK_BROW_DOWN_L | AK_BROW_DOWN_R | AK_BROW_INNER_UP) {
            let brow = influence(y - 21., 20.) * ramp(-8., 8., z) * ramp(65., 39., ax);
            return if key == AK_BROW_INNER_UP {
                Vec3::new(0., 6., 0.7) * (brow * influence(x, 39.))
            } else {
                Vec3::new(-0.091 * x, -4.2, 0.8) * (brow * bilateral(AK_BROW_DOWN_L))
            };
        }
        if key == AK_TONGUE_OUT && self.tongue {
            // The base stays attached. The tip lifts and extends between
            // the arches, with less travel at the lateral borders.
            let tip = ramp(-28., 17., z) * ramp(23., 7., ax) * ramp(-99., -77., y);
            return Vec3::new(-0.18 * x, 6., 17.) * tip;
        }
        if matches!(key, AK_JAW_LEFT | AK_JAW_RIGHT | AK_JAW_FORWARD)
            && matches!(self.tag, 0x58 | 0x11)
        {
            // A lateral excursion or protrusion carries the entire lower
            // dental arch. Skin follows its authored jaw influence.
            let offset = match key {
                AK_JAW_FORWARD => Vec3::Z * 3.5,
                AK_JAW_LEFT => Vec3::X * 4.5,
                _ => Vec3::NEG_X * 4.5,
            };
            return offset * self.lower;
        }
        if self.tag != 0x11 {
            return Vec3::ZERO;
        }
        if key == AK_CHEEK_PUFF {
            let cheek = influence(ax - 44., 26.) * influence(y + 60., 39.) * ramp(-15., 12., z);
            return Vec3::new(sign * 4.4, 0., 4.) * cheek;
        }
        if matches!(key, AK_NOSE_SNEER_L | AK_NOSE_SNEER_R) {
            let ala = influence(ax - 16., 19.) * influence(y + 43., 28.) * ramp(12., 32., z);
            return Vec3::new(sign * 1.2, 3.4, 0.75) * (ala * bilateral(AK_NOSE_SNEER_L));
        }
        let lateral = ramp(47., 21., ax);
        let seam = y + 76.5 + 3. * ramp(8., 30., ax);
        let mouth = lateral * ramp(5., 20., z) * influence(seam, 27.);
        let lip = ramp(33., 15., ax) * ramp(12., 26., z) * influence(seam, 17.);
        let center = influence(x, 27.);
        let corner = influence(ax - 27., 21.) * influence(seam, 19.) * ramp(3., 17., z);
        let lower = self.lower;
        let upper = 1. - lower;
        match key {
            AK_MOUTH_PUCKER => {
                Vec3::new(
                    -0.44 * x,
                    -0.12 * seam + (upper - lower) * (2. * center - 1.),
                    4.3 + 2.5 * center,
                ) * mouth
            }
            AK_MOUTH_FUNNEL => {
                // Roll the upper lip over the incisors as the lower lip
                // rounds up at the sides. The aperture stays open in the
                // middle, even when a smile pulls the corners apart.
                let rim = ramp(12., 27., ax);
                Vec3::new(
                    -0.465 * x,
                    lower * (5.87 * rim - 0.82) + upper * (0.44 - 3.20 * rim),
                    4.5 + (1.6 + lower) * center,
                ) * mouth
            }
            AK_MOUTH_STRETCH_L | AK_MOUTH_STRETCH_R => {
                Vec3::new(0.20 * x, 0.7, -1.25) * (mouth * bilateral(AK_MOUTH_STRETCH_L))
            }
            AK_MOUTH_LEFT | AK_MOUTH_RIGHT => {
                Vec3::X * mouth * if key == AK_MOUTH_LEFT { 5. } else { -5. }
            }
            AK_MOUTH_FROWN_L | AK_MOUTH_FROWN_R => {
                Vec3::new(0.65 * sign, -5., -0.75) * (corner * bilateral(AK_MOUTH_FROWN_L))
            }
            AK_MOUTH_ROLL_LOWER => Vec3::new(0., 1.5, -4.6) * (lip * lower),
            AK_MOUTH_ROLL_UPPER => Vec3::new(0., -1.8, -0.7) * (lip * upper),
            AK_MOUTH_SHRUG_LOWER => Vec3::new(0., 3.8, 1.45) * (mouth * lower),
            AK_MOUTH_SHRUG_UPPER => Vec3::new(0., 2.1, 1.5) * (mouth * upper),
            AK_MOUTH_PRESS_L | AK_MOUTH_PRESS_R => {
                Vec3::new(0., -0.27 * seam, -1.2) * (lip * bilateral(AK_MOUTH_PRESS_L))
            }
            _ => Vec3::ZERO,
        }
    }
}

// The fitted teeth share one mesh. Opposing surface normals across a narrow
// groove catch light from one another and block the open hemisphere. Use the
// strongest such pair within a crown, separately for each dental arch.
fn dental_visibility(
    samples: &mut [(usize, Vec3, Vec3, bool)],
    extra: &mut [crate::HeroVertexExtra],
) {
    samples.sort_unstable_by(|a, b| a.1.x.total_cmp(&b.1.x));
    let mut blocked = vec![0.0f32; samples.len()];
    for (i, &(_, p, normal, lower)) in samples.iter().enumerate() {
        for (j, &(_, other, facing, other_lower)) in samples.iter().enumerate().skip(i + 1) {
            let delta = other - p;
            if delta.x >= 5. {
                break;
            }
            if other_lower != lower {
                continue;
            }
            let r2 = delta.length_squared();
            if !(0.001..25.).contains(&r2) {
                continue;
            }
            let a = normal.dot(delta);
            let b = -facing.dot(delta);
            if a > 0. && b > 0. {
                let response = a * b / r2 * ramp(5., 1., r2.sqrt());
                blocked[i] = blocked[i].max(response);
                blocked[j] = blocked[j].max(response);
            }
        }
    }
    // The existing oral byte is 120 for enamel and 180 for tongue.
    // Preserve the original value outside opposing surfaces.
    for (&(i, _, _, _), visibility) in samples.iter().zip(blocked) {
        extra[i].attrs[1] = (120. * (1. - 0.5 * visibility)).round() as u8;
    }
}

// Signed logarithmic area change of the triangles meeting at one vertex.
// Positive when the surface gathers, zero in a rigid transformation.
fn compression(rest: f32, deformed: f32) -> f32 {
    if rest <= 1e-12 || deformed <= 1e-12 {
        return 0.;
    }
    (rest / deformed).ln().clamp(-0.6, 0.6)
}

pub(super) fn add_actions(
    mesh: &mut Mesh,
    hero: &Hero,
    offset: Vec3,
    source: Option<&Samples>,
) -> Result<bool> {
    let mut authored = [false; crate::HERO_MORPH_COUNT];
    for d in &mesh.morphs.deltas {
        if let Some(v) = authored.get_mut(d.shape_and_dx as u16 as usize) {
            *v = true;
        }
    }
    if !authored[AK_JAW_OPEN] || authored[VI_PP..=VI_U].contains(&true) {
        return Ok(false);
    }
    let Some(frame) = FaceFrame::new(hero, offset) else {
        return Ok(false);
    };
    let scale = frame.scale;
    let src = &mesh.morphs;
    let mut rows = vec![Vec::new(); mesh.tier.vertices.len()];
    let mut points = Vec::new();
    let mut teeth = Vec::new();
    for (i, (v, e)) in mesh.tier.vertices.iter().zip(&mesh.extra).enumerate() {
        if let Some(h) = src.headers.get(src.vertex_header[i] as usize) {
            let base = h.delta_offset as usize;
            rows[i].extend_from_slice(&src.deltas[base..base + h.delta_count as usize]);
        }
        let tag = e.attrs[3];
        if !matches!(tag, 0x11 | 0x87 | 0x75 | 0x58) {
            continue;
        }
        let mm = frame.mm(v.pos);
        let jaw = -displacement(&rows[i], AK_JAW_OPEN).y / scale;
        if matches!(e.attrs, [180, 120, _, 0x58]) {
            let [x, y, z, _] = v.normal;
            let normal = Vec3::new(x as f32, y as f32, z as f32).normalize_or_zero();
            teeth.push((i, mm, normal, jaw > 0.012));
        }
        let blink = displacement(&rows[i], AK_EYE_BLINK_L) + displacement(&rows[i], AK_EYE_BLINK_R);
        points.push((
            i,
            Rest {
                mm,
                lower: if tag == 0x58 {
                    ramp(0.007, 0.012, jaw)
                } else {
                    ramp(0.006, 0.026, jaw)
                },
                tongue: tag == 0x58 && e.attrs[0] == 120 && e.hd_uv[0] < 29491,
                blink: blink / scale,
                tag,
            },
        ));
    }
    dental_visibility(&mut teeth, &mut mesh.extra);
    let pos: Vec<_> = mesh
        .tier
        .vertices
        .iter()
        .map(|v| Vec3::from(v.pos))
        .collect();
    // Estimate the change of the area-weighted normal on the deformed
    // surface. Subtract the same estimate at rest to retain authored normals.
    let mut dp = vec![Vec3::ZERO; pos.len()];
    let mut dn = vec![Vec3::ZERO; pos.len()];
    let mut base = vec![Vec3::ZERO; pos.len()];
    let mut rest_area = vec![0f32; pos.len()];
    let mut area = vec![0f32; pos.len()];
    let tris: Vec<_> = mesh
        .tier
        .indices
        .chunks_exact(3)
        .filter_map(|t| {
            let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
            if !matches!(mesh.extra[ids[0]].attrs[3], 0x11 | 0x87 | 0x75 | 0x58) {
                return None;
            }
            let [a, b, c] = ids.map(|i| pos[i]);
            let n = (b - a).cross(c - a);
            let a = n.length();
            for i in ids {
                base[i] += n;
                rest_area[i] += a;
            }
            Some(ids)
        })
        .collect();
    let controls = authored.iter().copied().enumerate().skip(AK_BROW_DOWN_L);
    let pairs = PAIR_KEYS
        .into_iter()
        .filter(|&key| source.is_some_and(|s| s.get(key).is_some()))
        .map(|key| (key, false));
    for (key, present) in controls.chain(pairs) {
        let pair = key >= 0x8000;
        if !pair && !present && !ACTIONS.contains(&key) {
            continue;
        }
        let sample = source.and_then(|s| s.get(key));
        ensure!(
            !present || sample.is_none(),
            "sampled action duplicates source key {key}"
        );
        for (i, p) in &points {
            dp[*i] = if present {
                displacement(&rows[*i], key)
            } else if sample.is_some() {
                Vec3::ZERO
            } else {
                p.action(key) * (0.001 * scale)
            };
            dn[*i] = Vec3::ZERO;
            area[*i] = 0.;
        }
        if let Some(samples) = sample {
            // The checked head is the first assembled part. The same fitted
            // displacement drives every chart split and each attached strip.
            for &(i, delta) in samples {
                let i = i as usize;
                ensure!(
                    i < dp.len() && matches!(mesh.extra[i].attrs[3], 0x11 | 0x87 | 0x75 | 0x58),
                    "source action outside the assembled head"
                );
                dp[i] = delta;
            }
        }
        if pair {
            // Evaluate the area and normal of the simultaneous pose, not
            // the residual deformed in isolation on a neutral face.
            for &(i, _) in &points {
                dp[i] += linear_part(&rows[i], key).0;
            }
        }
        for &ids in &tris {
            let [a, b, c] = ids.map(|i| pos[i] + dp[i]);
            let n = (b - a).cross(c - a);
            let a = n.length();
            for i in ids {
                dn[i] += n;
                area[i] += a;
            }
        }
        for (i, p) in &points {
            let i = *i;
            let (prior_p, prior_n, prior_strain) = if pair {
                linear_part(&rows[i], key)
            } else {
                (Vec3::ZERO, Vec3::ZERO, 0.)
            };
            let d = if present {
                let Some(d) = rows[i]
                    .iter_mut()
                    .find(|d| d.shape_and_dx as u16 as usize == key)
                else {
                    continue;
                };
                d
            } else {
                let delta = dn[i].normalize_or_zero() - base[i].normalize_or_zero() - prior_n;
                let motion = dp[i] - prior_p;
                let threshold = if sample.is_some() { 0. } else { 1e-10 };
                if motion.length_squared() <= threshold && delta.length_squared() <= 0.0001 {
                    continue;
                }
                rows[i].push(pack_morph_delta(key as u16, motion, delta));
                rows[i].last_mut().unwrap()
            };
            if p.tag == 0x11 {
                // Reuse the spare half-word. The velocity shader still sees
                // exactly the original xyz deltas, including pair residuals.
                let strain = compression(rest_area[i], area[i]) - prior_strain;
                d.dnz_pad |= u32::from(f32_to_f16(strain)) << 16;
            }
        }
    }
    mesh.morphs = finalize_morphs(rows);
    for (e, &h) in mesh.extra.iter_mut().zip(&mesh.morphs.vertex_header) {
        e.morph_vertex = h;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portrait_contact_edges_follow_the_scaled_head() {
        let frame = FaceFrame {
            origin: Vec3::new(0.012, 1.60, -0.04),
            scale: 0.90,
        };
        let at = |p: Vec3| (frame.origin + p * (frame.scale * 0.001)).to_array();
        for side in [-1., 1.] {
            assert!(frame.contact(at(Vec3::new(34. * side, 3.1, 8.))));
            assert!(frame.contact(at(Vec3::new(34. * side, -6.4, 13.))));
            assert!(frame.contact(at(Vec3::new(12. * side, -76.5, 26.))));
            assert!(!frame.contact(at(Vec3::new(34. * side, 20., 12.))));
        }
        assert!(!frame.contact(at(Vec3::new(0., -76.5, -24.))));
    }

    #[test]
    fn portrait_lip_actions_respect_contact_and_preserve_teeth_and_globes() {
        let top = Rest {
            mm: Vec3::new(14., -76., 31.),
            tag: 0x11,
            tongue: false,
            lower: 0.,
            blink: Vec3::ZERO,
        };
        let bottom = Rest { lower: 1., ..top };
        assert_eq!(top.action(AK_MOUTH_ROLL_LOWER), Vec3::ZERO);
        assert!(bottom.action(AK_MOUTH_ROLL_LOWER).z < -2.);
        assert!(top.action(AK_MOUTH_FUNNEL).y > bottom.action(AK_MOUTH_FUNNEL).y);
        assert!(top.action(AK_MOUTH_PUCKER).x < 0.);
        assert!(top.action(AK_MOUTH_STRETCH_L).x > 0.);
        for tag in [0x58, 0x54, 0x55] {
            let rigid = Rest { tag, ..top };
            for &k in ACTIONS {
                assert_eq!(rigid.action(k), Vec3::ZERO);
            }
        }
    }

    #[test]
    fn portrait_pairs_remove_existing_displacement_normal_and_strain_once() {
        let mut a = pack_morph_delta(AK_MOUTH_PRESS_L as u16, Vec3::X, Vec3::Z);
        a.dnz_pad |= u32::from(f32_to_f16(0.125)) << 16;
        let mut b = pack_morph_delta(AK_MOUTH_PRESS_R as u16, Vec3::Y, Vec3::X);
        b.dnz_pad |= u32::from(f32_to_f16(-0.25)) << 16;
        let mut roll = pack_morph_delta(AK_MOUTH_ROLL_UPPER as u16, Vec3::Z, -Vec3::X);
        roll.dnz_pad |= u32::from(f32_to_f16(0.5)) << 16;
        let row = [a, b, roll];
        assert_eq!(
            linear_part(&row, 0xb233),
            (Vec3::X + Vec3::Y, Vec3::Z + Vec3::X, -0.125)
        );
        assert_eq!(
            linear_part(&row, 0xb737),
            (Vec3::Z * 0.5, -Vec3::X * 0.5, 0.25)
        );
        assert_eq!(linear_part(&row, 0xae34), (Vec3::ZERO, Vec3::ZERO, 0.));
    }

    #[test]
    fn portrait_strain_is_signed_and_does_not_change_the_normal() {
        let n = Vec3::new(0.03, -0.02, 0.041);
        let mut d = pack_morph_delta(AK_CHEEK_SQUINT_L as u16, Vec3::Y * 0.003, n);
        let before = unpack_morph_delta(d);
        d.dnz_pad |= u32::from(f32_to_f16(compression(0.8, 0.6))) << 16;
        assert_eq!(before, unpack_morph_delta(d));
        let c = f16_to_f32((d.dnz_pad >> 16) as u16);
        assert!(c > 0.25 && (c + compression(0.6, 0.8)).abs() < 0.001);
        assert_eq!(compression(1., 1.), 0.);
        assert_eq!(compression(0., 0.), 0.);
    }

    #[test]
    fn portrait_dental_contact_requires_opposing_surfaces_on_the_same_arch() {
        let mut extra = vec![crate::HeroVertexExtra::default(); 5];
        let mut samples = [
            (0, Vec3::ZERO, Vec3::X, false),
            (1, Vec3::X, Vec3::NEG_X, false),
            (2, Vec3::Y * 6., Vec3::X, false),
            (3, Vec3::Y * 6. + Vec3::X, Vec3::NEG_X, true),
            (4, Vec3::Y * 6. + Vec3::X * 2., Vec3::X, false),
        ];
        dental_visibility(&mut samples, &mut extra);
        assert_eq!(extra[0].attrs[1], 60);
        assert_eq!(extra[1].attrs[1], 60);
        assert!(extra[2..].iter().all(|v| v.attrs[1] == 120));
    }

    #[test]
    fn portrait_lower_teeth_follow_the_jaw_while_only_the_tip_extends() {
        let arch = Rest {
            mm: Vec3::new(0., -75., 17.),
            tag: 0x58,
            tongue: false,
            lower: 1.,
            blink: Vec3::ZERO,
        };
        assert_eq!(arch.action(AK_TONGUE_OUT), Vec3::ZERO);
        assert_eq!(arch.action(AK_JAW_LEFT), -arch.action(AK_JAW_RIGHT));
        assert!(arch.action(AK_JAW_FORWARD).z > 3.);
        let tip = Rest {
            tongue: true,
            ..arch
        };
        assert!(tip.action(AK_TONGUE_OUT).z > 15.);
        let base = Rest {
            mm: Vec3::new(0., -102., -40.),
            ..tip
        };
        assert_eq!(base.action(AK_TONGUE_OUT), Vec3::ZERO);
    }

    #[test]
    fn portrait_lid_lifts_lashes_with_the_existing_blink() {
        for tag in [0x11, 0x87, 0x75] {
            let p = Rest {
                mm: Vec3::new(34., 4., 14.),
                tag,
                tongue: false,
                lower: 0.,
                blink: -0.01 * Vec3::Y,
            };
            assert!(p.action(AK_EYE_WIDE_L).y > 1.);
            assert_eq!(p.action(AK_EYE_WIDE_R), Vec3::ZERO);
        }
    }
}
