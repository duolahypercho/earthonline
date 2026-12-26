// SPDX-License-Identifier: Apache-2.0
//! Actor-local rest and constrained transfer of Earth Online's 55-joint motion.
//! The source character supplies the rest positions, existing Bip01 order,
//! in metres. The motion library retains its original group and skin table.
//! Do not pass the actor bind to a sampler reading the reference palette.

mod contact;
#[cfg(test)]
pub(super) use contact::shoe_fixture;
pub(super) use contact::Footing;
mod handover;
mod hands;

use super::{BipPose, JOINT_PARENT, LIVE_POSE_JOINTS, sample_baked_frame};
use crate::{
    AgentVertex, CLIP_PHONE, CLIP_WALK, M_ROLE_BODY_SKIN, M_ROLE_CLOTH, library::Library,
    motion::Family,
};
use anyhow::{Context, Result, ensure};
use glam::{Mat3, Quat, Vec3};

const N: usize = LIVE_POSE_JOINTS;
const _: () = assert!(N == 55);

#[derive(Clone, Debug)]
pub(crate) struct ActorRest {
    pub bind: [[f32; 3]; N],
    pub uniform_scale: f32,
    pub translation: Vec3,
    pub head_offset: Vec3,
    offset: [Vec3; N],
    rotate: [Quat; N],
    root_lift: f32,
    shoes: [contact::Shoe; 2],
    hands: hands::Contacts,
}

fn swing(from: Vec3, to: Vec3) -> Result<Quat> {
    let a = from.try_normalize().context("short rest axis")?;
    let b = to.try_normalize().context("short goal axis")?;
    ensure!(a.dot(b) > -0.99999, "ambiguous half turn");
    Ok(Quat::from_rotation_arc(a, b).normalize())
}

fn palm(j: &[Vec3; N], w: usize) -> Result<Mat3> {
    let axis = ((j[w + 4] + j[w + 7] + j[w + 10] + j[w + 13]) * 0.25 - j[w])
        .try_normalize()
        .context("short palm")?;
    let normal = axis
        .cross(j[w + 4] - j[w + 13])
        .try_normalize()
        .context("degenerate palm")?;
    Ok(Mat3::from_cols(axis, normal.cross(axis), normal))
}

impl ActorRest {
    /// Blend actor keys, matching the two ankle targets and keeping each
    /// toe's authored translation in its own ankle frame. Interpolating the
    /// latter in world space instead can halve the foot during a sit blend.
    pub fn blend(&self, left: &BipPose, right: &BipPose, t: f32) -> Result<BipPose> {
        ensure!(t.is_finite(), "nonfinite blend");
        let t = t.clamp(0., 1.);
        if t <= 1.0e-5 {
            return Ok(left.clone());
        }
        if t >= 1. - 1.0e-5 {
            return Ok(right.clone());
        }
        let mut result = left.clone();
        result.blend_uniform(right, &self.bind, t);
        let goal = |i: usize| left.pos[i].lerp(right.pos[i], t);
        let mut lift = 0.0f32;
        for i in [47, 51] {
            lift = lift.min(self.vertical_limit(i, result.pos[i] - goal(i + 2))?);
        }
        for p in &mut result.pos {
            p.y += lift;
        }
        for i in [47, 51] {
            let ankle = i + 2;
            let toe = ankle + 1;
            let pole = Self::knee_pole(&result, i)?;
            self.solve(&mut result, i, goal(ankle), pole)?;
            let offset = |p: &BipPose| p.dq[ankle].inverse() * (p.pos[toe] - p.pos[ankle]);
            let toe_local = result.dq[ankle].inverse() * result.dq[toe];
            let a = left.dq[ankle];
            let b = right.dq[ankle];
            let q = a.slerp(if a.dot(b) < 0. { -b } else { b }, t).normalize();
            result.dq[ankle] = q;
            result.dq[toe] = (q * toe_local).normalize();
            result.pos[toe] = goal(ankle) + q * offset(left).lerp(offset(right), t);
        }
        Ok(result)
    }

    fn vertical_limit(&self, a: usize, d: Vec3) -> Result<f32> {
        let r = self.offset[a + 1].length() + self.offset[a + 2].length() - 0.0005;
        let square = r * r - d.x * d.x - d.z * d.z;
        ensure!(square > 0., "foot beyond lateral reach");
        Ok(square.sqrt() - d.y)
    }

    fn knee_pole(p: &BipPose, a: usize) -> Result<Vec3> {
        let ray = (p.pos[a + 2] - p.pos[a])
            .try_normalize()
            .context("folded leg")?;
        let v = p.pos[a + 1] - p.pos[a];
        let pole = v - ray * ray.dot(v);
        Ok(if pole.length() < 0.002 {
            p.dq[0] * Vec3::Z
        } else {
            pole
        })
    }

    pub fn from_metres(source: [[f32; 3]; N], original: [[f32; 3]; N]) -> Result<Self> {
        let s = source.map(Vec3::from);
        let base = original.map(Vec3::from);
        ensure!(
            s.iter()
                .chain(&base)
                .all(|p| p.is_finite() && p.abs().max_element() < 3.),
            "invalid rest coordinates"
        );
        let ipd = s[7].distance(s[8]);
        ensure!((0.045..0.085).contains(&ipd), "check eye labels and units");
        let uniform_scale = base[7].distance(base[8]) / ipd;
        ensure!((0.75..1.4).contains(&uniform_scale), "unusable motion bind");
        let translation = Vec3::new(
            0.,
            base[49].y - s[49].y * uniform_scale,
            -s[0].z * uniform_scale,
        );
        let mut j = s.map(|p| p * uniform_scale + translation);
        // Preserve the supplied shoe lasts and the authored toe-roll levers.
        // Anatomy beyond the ankle is hidden by this particular shoe.
        for a in [49, 53] {
            j[a + 1] = j[a] + (base[a + 1] - base[a]);
        }
        ensure!(
            j[7].x > j[8].x
                && j[10].x > j[29].x
                && j[47].x > j[51].x
                && j[7].y > j[10].y
                && j[10].y > j[47].y
                && j[47].y > j[48].y
                && j[48].y > j[49].y
                && (j[49].y - j[53].y).abs() < 0.002,
            "source rig requires a standing, Y-up, left-positive rest"
        );
        let head_offset = (j[7] + j[8] - base[7] - base[8]) * 0.5;
        ensure!(
            head_offset.length() < 0.25 && (j[7] - base[7] - head_offset).length() < 0.005,
            "head registration mismatch"
        );
        let offset = std::array::from_fn(|k| j[k] - j[JOINT_PARENT[k].unwrap_or(k)]);
        ensure!(
            offset[1..].iter().all(|v| v.length() > 1.0e-5),
            "collapsed landmark"
        );
        let mut rotate = [Quat::IDENTITY; N];
        for a in [10, 29] {
            for k in [a, a + 1] {
                rotate[k] = swing(offset[k + 1], base[k + 1] - base[k])?;
            }
            let w = a + 2;
            rotate[w] = Quat::from_mat3(&(palm(&base, w)? * palm(&j, w)?.transpose())).normalize();
            for start in [1, 4, 7, 10, 13] {
                let mut r = rotate[w];
                for k in [w + start, w + start + 1] {
                    r = (swing(r * offset[k + 1], base[k + 1] - base[k])? * r).normalize();
                    rotate[k] = r;
                }
                rotate[w + start + 2] = r;
            }
        }
        Ok(Self {
            bind: j.map(|p| p.to_array()),
            uniform_scale,
            translation,
            head_offset,
            offset,
            rotate,
            root_lift: j[0].y - base[0].y,
            shoes: Default::default(),
            hands: Default::default(),
        })
    }

    fn solve(&self, pose: &mut BipPose, start: usize, end: Vec3, pole: Vec3) -> Result<()> {
        let base = pose.pos[start];
        let ray = end - base;
        let d = ray.length();
        let a = self.offset[start + 1].length();
        let b = self.offset[start + 2].length();
        ensure!(
            d > (a - b).abs() + 1.0e-7 && d <= a + b + 1.0e-6,
            "unreachable contact"
        );
        let dir = ray / d;
        let axis = (pole - dir * dir.dot(pole))
            .try_normalize()
            .context("singular pole")?;
        let f = (a * a - b * b + d * d) / (2. * d);
        let middle = base + dir * f + axis * (a * a - f * f).max(0.).sqrt();
        for (j, v) in [(start, middle - base), (start + 1, end - middle)] {
            let q = pose.dq[j];
            pose.dq[j] = (swing(q * self.offset[j + 1], v)? * q).normalize();
        }
        pose.pos[start + 1] = middle;
        pose.pos[start + 2] = end;
        Ok(())
    }

    /// Actor-space pose on the existing joint order. The caller owns the
    /// canonical current/previous pair, phase, sitting weights and any
    /// explicit prop contacts. Clearance distances come from the measured
    /// hand and garment support profiles at the chosen phase.
    pub fn pose(&self, src: &BipPose, seat: f32, clearance_m: [f32; 2]) -> Result<BipPose> {
        ensure!(
            (0.0..=1.0).contains(&seat) && clearance_m.iter().all(|x| x.is_finite() && *x >= 0.),
            "invalid constraint"
        );
        let mut p = src.clone();
        for j in 0..N {
            ensure!(
                src.pos[j].is_finite() && src.dq[j].is_normalized(),
                "invalid input pose"
            );
            p.dq[j] = (src.dq[j] * self.rotate[j]).normalize();
        }
        let mut lift = (1. - seat) * self.root_lift;
        for a in [47, 51] {
            let d = src.pos[0] + p.dq[0] * self.offset[a] - src.pos[a + 2];
            lift = lift.min(self.vertical_limit(a, d)?);
        }
        p.pos[0] = src.pos[0] + Vec3::Y * lift;
        p.solve_fk(&self.bind);
        for a in [47, 51] {
            let pole = Self::knee_pole(src, a)?;
            self.solve(&mut p, a, src.pos[a + 2], pole)?;
            p.pos[a + 3] = src.pos[a + 3];
        }
        for (a, d) in [(10, clearance_m[0]), (29, -clearance_m[1])] {
            let upper = src.pos[a + 1] - src.pos[a];
            let lower = src.pos[a + 2] - src.pos[a + 1];
            let ray = (upper + lower).try_normalize().context("folded arm")?;
            let pole = upper - ray * ray.dot(upper);
            let mut wrist = src.pos[a + 2] + p.dq[0] * Vec3::X * d * (1. - seat);
            let cos = upper.normalize().dot(lower.normalize()).clamp(-1., 0.999);
            let u = self.offset[a + 1].length();
            let v = self.offset[a + 2].length();
            let reach =
                (u * u + v * v + 2. * u * v * cos).sqrt() * (1. - seat) + (u + v - 0.0005) * seat;
            // Hands above the hip carry a phone or a gesture with the arm.
            // Follow the shoulder in that case. The socket travels with the
            // hand. A seated target or a free hand by the shorts stays fixed.
            let raised = super::smoothstep(0., 0.12, src.pos[a + 2].y - src.pos[0].y) * (1. - seat);
            wrist = wrist.lerp(p.pos[a] + ray * reach, raised);
            let offset = wrist - p.pos[a];
            let square = reach * reach - offset.x * offset.x - offset.z * offset.z;
            if square >= 0. && offset.y <= 0. {
                wrist.y = wrist.y.max(p.pos[a].y - square.sqrt());
            } else {
                wrist = p.pos[a] + offset.clamp_length_max(u + v - 0.0005);
            }
            self.solve(&mut p, a, wrist, pole)?;
            for i in a + 3..a + 18 {
                let parent = JOINT_PARENT[i].context("missing hand parent")?;
                p.pos[i] = p.pos[parent] + p.dq[parent] * self.offset[i];
            }
        }
        Ok(p)
    }
}

/// The starting frame and row count of the reference palette are left
/// unchanged. The new table uses the exact same clip offsets and phases.
impl ActorRest {
    pub(crate) fn bake(
        &mut self,
        lib: &mut Library,
        src: u32,
        canonical: &[[f32; 3]],
        mesh: &[AgentVertex],
    ) -> Result<u32> {
        for (shoe, foot) in self.shoes.iter_mut().zip([super::J_L_FOOT, super::J_R_FOOT]) {
            *shoe = contact::Shoe::measured(mesh, foot, Vec3::from(self.bind[foot]))?;
        }
        let starts = lib.meta.clip_base.map(|v| v as usize);
        let counts = lib.meta.clip_frames.map(|v| v as usize);
        let total: usize = counts.iter().sum();
        ensure!(
            starts[0] == 0
                && counts.iter().all(|&n| n > 0)
                && (1..4).all(|i| starts[i] == starts[i - 1] + counts[i - 1])
                && (src as usize + total * N) * 3 <= lib.bones.len()
                && lib.bones.len().is_multiple_of(3),
            "invalid source motion table"
        );
        let phone = CLIP_PHONE as usize;
        let seat = lib.meta.motion.loops[phone]
            .iter()
            .find(|r| r.family == Family::Sit)
            .map(|r| r.first as usize)
            .unwrap_or(counts[phone]);
        ensure!(
            seat >= 2 && seat <= counts[phone],
            "invalid seated frame range"
        );
        let first_seat = starts[phone] + seat;
        let inputs: Vec<_> = (0..total)
            .map(|frame| sample_baked_frame(lib, src as usize, N, frame, canonical))
            .collect();
        let mut clearance = vec![[0.; 2]; total];
        self.hands = hands::Contacts::measure(mesh, self.bind[0][1])?;
        // A packed slot can mix free swings, crossed arms and gestures.
        // A single lateral support fitted over that whole range is not
        // valid for a turning body. Use the per-pose hand tests below.
        let packed = lib.meta.motion.styled();
        if !packed {
            let regress = |prefix: usize| -> Result<_> {
                (0..prefix)
                    .map(|k| {
                        let p = self
                            .pose(&inputs[k], 0., [0.; 2])
                            .with_context(|| format!("initial arm fit on frame {k}"))?;
                        let skin = |&index: &u32| {
                            let v = &mesh[index as usize];
                            let mut point = Vec3::ZERO;
                            for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                                if weight > 0 {
                                    let j = joint as usize;
                                    let offset = Vec3::from(v.pos) - Vec3::from(self.bind[j]);
                                    point += (p.pos[j] + p.dq[j] * offset) * (weight as f32 / 255.);
                                }
                            }
                            point
                        };
                        let palms = self.hands.palms
                            .each_ref()
                            .map(|hand| hand.iter().map(skin).collect::<Vec<_>>());
                        let cloth = self.hands.lower.iter().map(skin).collect::<Vec<_>>();
                        Ok((palms, cloth, p.dq[0] * Vec3::X))
                    })
                    .collect::<Result<Vec<_>>>()
            };
            let samples = regress(first_seat)?;
            let supports = samples
                .iter()
                .map(|(h, c, axis)| Support {
                    hands: [&h[0], &h[1]],
                    lower_garment: c,
                    lateral: *axis,
                })
                .collect::<Vec<_>>();
            // One shared separating direction handles all phases of the free
            // arms. A raised hand already clear of the waist needs no correction.
            let gap = hands::GAP;
            let slopes = Support::fit_slopes(&supports[..starts[2]], gap)?;
            self.hands.slopes = slopes;
            for (slot, &start) in starts.iter().enumerate() {
                let count = if slot == phone { seat } else { counts[slot] };
                let closed = slot != CLIP_WALK as usize;
                let len = count - usize::from(closed);
                ensure!(len > 0, "empty motion cycle");
                let required = supports[start..start + len]
                    .iter()
                    .map(|s| s.wrist_shift(slopes, gap))
                    .collect::<Result<Vec<_>>>()?;
                let curve = loop_clearance(&required);
                clearance[start..start + len].copy_from_slice(&curve);
                if closed {
                    clearance[start + len] = curve[0];
                }
            }
        }
        let base = u32::try_from(lib.bones.len() / 3)?;
        let mut rows = Vec::with_capacity(total * N * 3);
        for (k, frame) in inputs.iter().enumerate() {
            let seated = if k >= first_seat { 1. } else { 0. };
            let mut mapped = self
                .pose(frame, seated, clearance[k])
                .with_context(|| format!("motion transfer at frame {k}"))?;
            if packed && k < starts[1] {
                let style = k / (lib.meta.motion.walk_frames as usize + 1);
                if !lib.meta.motion.styles[style].phone && !lib.meta.motion.is_hands_occupied_style(style) {
                    self.clear_hands(&mut mapped, eo_sim::output::HeldPropKind::None, mesh, Quat::IDENTITY);
                }
            }
            mapped.write_skin_rows(&self.bind, &mut rows);
            rows.truncate((k + 1) * N * 3);
        }
        ensure!(
            rows.len() == total * N * 3 && rows.iter().flatten().all(|x| x.is_finite()),
            "invalid actor palette"
        );
        lib.meta.people_bone_bytes += (rows.len() * 16) as u64;
        lib.bones.extend_from_slice(&rows);
        Ok(base)
    }
}

/// Cooker only. Measure on actual points after the initial wrist solve,
/// before applying any clearance. A common separating direction is used
/// across adjacent frames so linear blending retains their separation.
pub(super) struct Support<'a> {
    pub hands: [&'a [Vec3]; 2],
    pub lower_garment: &'a [Vec3],
    pub lateral: Vec3,
}

impl Support<'_> {
    fn correction(&self, hand: usize, slope: f32, gap: f32) -> Result<f32> {
        if self.hands[hand]
            .iter()
            .map(|p| p.y)
            .fold(f32::INFINITY, f32::min)
            > self
                .lower_garment
                .iter()
                .map(|p| p.y)
                .fold(f32::NEG_INFINITY, f32::max)
                + gap
        {
            return Ok(0.);
        }
        let sign = if hand == 0 { 1. } else { -1. };
        let axis = Vec3::new(sign, 0., slope);
        let rate = sign * self.lateral.dot(axis);
        ensure!(
            rate > 0.5 && gap.is_finite() && gap >= 0.,
            "invalid clearance frame"
        );
        let cloth = self
            .lower_garment
            .iter()
            .map(|p| p.dot(axis))
            .fold(f32::NEG_INFINITY, f32::max);
        let palm = self.hands[hand]
            .iter()
            .map(|p| p.dot(axis))
            .fold(f32::INFINITY, f32::min);
        ensure!(
            cloth.is_finite() && palm.is_finite(),
            "missing hand or garment"
        );
        Ok(((cloth - palm + gap * axis.length()) / rate).max(0.))
    }

    pub fn wrist_shift(&self, slopes: [f32; 2], gap: f32) -> Result<[f32; 2]> {
        Ok([
            self.correction(0, slopes[0], gap)?,
            self.correction(1, slopes[1], gap)?,
        ])
    }

    /// Fit once over the standing and walking poses. Seated contacts
    /// override this free-arm constraint.
    pub fn fit_slopes(frames: &[Self], gap: f32) -> Result<[f32; 2]> {
        ensure!(!frames.is_empty(), "empty support sample");
        let mut result = [0.; 2];
        for (hand, slope) in result.iter_mut().enumerate() {
            let mut best = f64::INFINITY;
            for degree in -40..=40 {
                let t = (degree as f32).to_radians().tan();
                let mut loss = 0.;
                for sample in frames {
                    let d = f64::from(sample.correction(hand, t, gap)?);
                    loss += d * d;
                }
                if loss < best {
                    best = loss;
                    *slope = t;
                }
            }
        }
        Ok(result)
    }
}

/// Supply exactly one period, omitting a duplicated closing sample. Spread
/// the requirement before smoothing so a short peak cannot be lost.
pub(super) fn loop_clearance(values: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = values.len();
    (0..n)
        .map(|i| {
            std::array::from_fn(|h| {
                [1., 4., 6., 4., 1.]
                    .into_iter()
                    .enumerate()
                    .map(|(k, w)| {
                        let peak = (0..5)
                            .map(|j| values[(i + k + j + 4 * n - 4) % n][h])
                            .fold(0.0f32, f32::max);
                        w * peak / 16.
                    })
                    .sum()
            })
        })
        .collect()
}
