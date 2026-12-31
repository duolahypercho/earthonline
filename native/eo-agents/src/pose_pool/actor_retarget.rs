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
mod lounge;
mod phone;

use super::{BipPose, JOINT_PARENT, LIVE_POSE_JOINTS, sample_baked_frame};
use crate::{
    AgentVertex, CLIP_PHONE, CLIP_WALK, M_ROLE_BODY_SKIN, M_ROLE_CLOTH, library::Library,
    motion::{Family, MotionMeta},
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
    root_offset: Vec3,
    authored_ankles: Option<[Vec3; 2]>,
    shoes: [contact::Shoe; 2],
    hands: hands::Contacts,
    pub(crate) phone_depth: [Option<f32>; 2],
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
        Self::new(source, original, false)
    }

    /// Geometry, eye centres and footwear already share this metre-space bind.
    /// The reference bind supplies the motion axes, without defining actor size.
    pub fn from_authored_metres(source: [[f32; 3]; N], reference: [[f32; 3]; N]) -> Result<Self> {
        Self::new(source, reference, true)
    }

    pub(crate) fn is_authored(&self) -> bool {
        self.authored_ankles.is_some()
    }

    fn new(source: [[f32; 3]; N], original: [[f32; 3]; N], authored: bool) -> Result<Self> {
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
        let uniform_scale = if authored {
            1.
        } else {
            base[7].distance(base[8]) / ipd
        };
        ensure!((0.75..1.4).contains(&uniform_scale), "unusable motion bind");
        let translation = if authored {
            Vec3::ZERO
        } else {
            Vec3::new(
                0.,
                base[49].y - s[49].y * uniform_scale,
                -s[0].z * uniform_scale,
            )
        };
        let mut j = s;
        if !authored {
            j = s.map(|p| p * uniform_scale + translation);
            // The earlier fit uses the reference shoe lasts and toe-roll levers.
            for a in [49, 53] {
                j[a + 1] = j[a] + (base[a + 1] - base[a]);
            }
        }
        ensure!(
            j[7].x > j[8].x
                && j[10].x > j[29].x
                && j[47].x > j[51].x
                && j[7].y > j[10].y
                && j[10].y > j[47].y
                && j[47].y > j[48].y
                && j[48].y > j[49].y
                && j[51].y > j[52].y
                && j[52].y > j[53].y
                && (authored || (j[49].y - j[53].y).abs() < 0.002),
            "source rig requires a standing, Y-up, left-positive rest"
        );
        let head_offset = if authored {
            Vec3::ZERO
        } else {
            let head_offset = (j[7] + j[8] - base[7] - base[8]) * 0.5;
            ensure!(
                head_offset.length() < 0.25 && (j[7] - base[7] - head_offset).length() < 0.005,
                "head registration mismatch"
            );
            head_offset
        };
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
            root_offset: if authored {
                j[0] - base[0]
            } else {
                Vec3::Y * (j[0].y - base[0].y)
            },
            authored_ankles: authored.then(|| [49, 53].map(|a| j[a] - base[a])),
            shoes: Default::default(),
            hands: Default::default(),
            phone_depth: [None; 2],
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
        let root = src.pos[0] + (1. - seat) * self.root_offset;
        let legs = [47, 51];
        // Carry the captured displacement from each actor's own neutral ankle.
        let ankles: [Vec3; 2] = std::array::from_fn(|i| {
            src.pos[legs[i] + 2]
                + self.authored_ankles.map_or(Vec3::ZERO, |offset| offset[i])
        });
        let mut drop = 0.0f32;
        for (a, ankle) in legs.into_iter().zip(ankles) {
            let d = root + p.dq[0] * self.offset[a] - ankle;
            drop = drop.min(self.vertical_limit(a, d)?);
        }
        p.pos[0] = root + Vec3::Y * drop;
        p.solve_fk(&self.bind);
        for (a, ankle) in legs.into_iter().zip(ankles) {
            let pole = Self::knee_pole(src, a)?;
            self.solve(&mut p, a, ankle, pole)?;
            let toe = a + 3;
            p.pos[toe] = if self.authored_ankles.is_some() {
                ankle + p.dq[a + 2] * self.offset[toe]
            } else {
                src.pos[toe]
            };
        }
        for (a, d) in [(10, clearance_m[0]), (29, -clearance_m[1])] {
            // Free authored wrists follow their measured arm lengths and the
            // captured elbow angle. Seats and garment clearance give explicit targets.
            if self.authored_ankles.is_some() && seat == 0. && d == 0. {
                continue;
            }
            let upper = src.pos[a + 1] - src.pos[a];
            let lower = src.pos[a + 2] - src.pos[a + 1];
            let ray = (upper + lower).try_normalize().context("folded arm")?;
            let pole = upper - ray * ray.dot(upper);
            let mut wrist = if self.authored_ankles.is_some() {
                p.pos[a + 2].lerp(src.pos[a + 2], seat)
            } else {
                src.pos[a + 2]
            } + p.dq[0] * Vec3::X * d * (1. - seat);
            let cos = upper.normalize().dot(lower.normalize()).clamp(-1., 0.999);
            let u = self.offset[a + 1].length();
            let v = self.offset[a + 2].length();
            let reach =
                (u * u + v * v + 2. * u * v * cos).sqrt() * (1. - seat) + (u + v - 0.0005) * seat;
            if self.authored_ankles.is_none() {
                // A raised legacy hand follows the shoulder and its prop socket.
                let raised = super::smoothstep(0., 0.12, src.pos[a + 2].y - src.pos[0].y) * (1. - seat);
                wrist = wrist.lerp(p.pos[a] + ray * reach, raised);
            }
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
        indices: &[u32],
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
        // Only the four optional lounge loops use blanket contact. Their
        // body and shoe supports belong to the fitted mesh, not the shared
        // reference bind. Leave all other slots on their original path.
        let lounge = lib.meta.motion.loops[phone]
            .iter()
            .filter(|role| lounge::active(role))
            .map(|role| {
                let start = starts[phone] + role.first as usize;
                (start..=start + role.frames as usize, role.family)
            })
            .collect::<Vec<_>>();
        let support = (!lounge.is_empty()).then(|| lounge::Support::measure(mesh, &self.bind));
        let calls = lib.meta.motion.loops[phone].iter()
            .filter(|role| matches!(role.family, Family::Call | Family::Text))
            .map(|role| {
                let start = starts[phone] + role.first as usize;
                (start..=start + role.frames as usize, role.family)
            })
            .collect::<Vec<_>>();
        let mut handset = (!calls.is_empty()).then(|| phone::Contact::measure(mesh, indices, self));
        self.phone_depth = handset.as_ref().map_or([None; 2], |contact| contact.depth);
        let base = u32::try_from(lib.bones.len() / 3)?;
        let mut rows = Vec::with_capacity(total * N * 3);
        let mut cycle = Vec::new();
        for (k, frame) in inputs.iter().enumerate() {
            let (seated, ground) = if self.authored_ankles.is_some() {
                authored_clip_constraints(&lib.meta.motion, starts, k)
            } else {
                (if k >= first_seat { 1. } else { 0. }, false)
            };
            let mut mapped = self
                .pose(frame, seated, clearance[k])
                .with_context(|| format!("motion transfer at frame {k}"))?;
            if ground {
                if packed && k < starts[1] {
                    self.preserve_swing(&mut mapped, frame, canonical);
                }
                // The same shoe may have a different heel and ball from the
                // reference. Close the flat-ground gap before baking so even
                // the tiers without live contact start from the fitted tread.
                mapped = self
                    .grounded(&mapped, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None)
                    .with_context(|| format!("measured sole contact at frame {k}"))?;
            }
            if let Some(handset) = &mut handset
                && let Some((_, role)) = calls.iter().find(|(span, _)| span.contains(&k))
            {
                handset.place(self, &mut mapped, *role);
            }
            if let Some(support) = &support
                && let Some((_, role)) = lounge.iter().find(|(span, _)| span.contains(&k))
            {
                support.settle(self, &mut mapped, *role)
                    .with_context(|| format!("lounge contact at frame {k}"))?;
            }
            if packed && k < starts[1] {
                let count = lib.meta.motion.walk_frames as usize + 1;
                cycle.push(mapped);
                if cycle.len() < count {
                    continue;
                }
                let style = k / count;
                let motion = &lib.meta.motion;
                if free_swing(motion, style) {
                    self.walk_cycle(&mut cycle, mesh, motion.styles[style].stride_scale);
                }
                for sample in cycle.drain(..) {
                    let end = rows.len() + N * 3;
                    sample.write_skin_rows(&self.bind, &mut rows);
                    rows.truncate(end);
                }
                continue;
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

/// The phone slot also contains seats, transitions and vehicles. A flat
/// contact correction belongs to standing poses and level walks. It would
/// erase the original stair elevations and the aerial parts of running.
fn authored_clip_constraints(motion: &MotionMeta, starts: [usize; 4], frame: usize) -> (f32, bool) {
    if frame < starts[1] {
        return (0., level_tread(motion, frame));
    }
    let Some(frame) = frame.checked_sub(starts[CLIP_PHONE as usize]) else {
        return (0., true);
    };
    let role = motion.loops[CLIP_PHONE as usize].iter().find(|r| {
        let first = r.first as usize;
        (first..=first + r.frames as usize).contains(&frame)
    });
    let Some(role) = role else {
        // The unlabelled frames after standing roles are vehicle poses.
        return (1., false);
    };
    match role.family {
        Family::Sit
        | Family::SitBench
        | Family::SitBenchPhone
        | Family::SitDrink
        | Family::SitChair
        | Family::SitTable
        | Family::SitLounge
        | Family::LieBack
        | Family::LieSide
        | Family::LieStomach => (1., false),
        Family::SitDown | Family::StandUp => {
            let t = (frame - role.first as usize) as f32 / role.frames.max(1) as f32;
            let seated = super::smoothstep(0., 1., t);
            (if role.family == Family::SitDown { seated } else { 1. - seated }, false)
        }
        _ => (0., true),
    }
}

// A packed style can occupy the hands even before a prop is attached.
// Use the same rule for the baked clearance pass and live relaxation.
pub(super) fn free_swing(motion: &MotionMeta, style: usize) -> bool {
    motion.styles.get(style).is_some_and(|source| !source.phone)
        && !motion.is_hands_occupied_style(style)
        && !motion.carry_gaits.iter().flatten().any(|ids| ids.contains(&style))
}

pub(super) fn level_tread(motion: &MotionMeta, frame: usize) -> bool {
    let style = frame / (motion.walk_frames as usize + 1);
    motion.styles.get(style)
        .is_none_or(|s| !s.kind.is_run() && !s.kind.is_sloped())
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npc_live_motion::max_bone_length_drift_mm;

    fn reference_bind() -> [[f32; 3]; N] {
        crate::humans::bind().pos.into_iter().map(|p| p.to_array()).collect::<Vec<_>>()
            .try_into().unwrap()
    }

    fn alternate_bind(reference: [[f32; 3]; N]) -> [[f32; 3]; N] {
        // Bind-only proof of proportions without private geometry in CI.
        let mut authored = reference.map(|[x, y, z]| [x * 0.92, y * 0.95, z + 0.02]);
        for (foot, side) in [(49, 1.), (53, -1.)] {
            authored[foot][0] += side * 0.022;
            authored[foot][1] -= 0.014;
            authored[foot + 1][0] += side * 0.038;
            authored[foot + 1][1] -= 0.030;
            authored[foot + 1][2] -= 0.042;
        }
        authored
    }

    #[test]
    fn legacy_and_authored_fits_keep_their_own_bind_conventions() {
        let reference = reference_bind();
        let authored = alternate_bind(reference);
        let v1 = ActorRest::from_metres(authored, reference).unwrap();
        let v2 = ActorRest::from_authored_metres(authored, reference).unwrap();
        assert!(v1.uniform_scale > 1.08);
        assert!(v1.head_offset.length() > 0.01);
        assert_ne!(v1.translation, Vec3::ZERO);
        assert_eq!(v2.uniform_scale, 1.);
        assert_eq!(v2.translation, Vec3::ZERO);
        assert_eq!(v2.head_offset, Vec3::ZERO);
        assert_eq!(v2.bind, authored);
        for foot in [49, 53] {
            let lever = |bind: &[[f32; 3]; N]| Vec3::from(bind[foot + 1]) - Vec3::from(bind[foot]);
            assert!(lever(&v1.bind).abs_diff_eq(lever(&reference), 1.0e-6));
            assert!(!lever(&v2.bind).abs_diff_eq(lever(&reference), 0.01));
        }
        let pose = v2.pose(&BipPose::bind(&reference), 0., [0.; 2]).unwrap();
        for joint in [0, 7, 8, 49, 50, 53, 54] {
            assert!(pose.pos[joint].abs_diff_eq(authored[joint].into(), 1.0e-6));
        }
    }

    #[test]
    fn packed_walks_reserve_occupied_hands_even_without_a_live_prop() {
        use crate::motion::StyleMeta;
        let mut motion = MotionMeta::default();
        motion.styles = ["Neutral", "HandsInPockets", "ArmsFolded", "ArmsBehindBack", "OnPhoneLeft", "Carry"]
            .map(|name| StyleMeta { name: name.into(), phone: name == "OnPhoneLeft", ..Default::default() })
            .to_vec();
        motion.carry_gaits.push(Some([5; 3]));
        assert!(free_swing(&motion, 0));
        for style in 1..motion.styles.len() {
            assert!(!free_swing(&motion, style));
        }
    }

    #[test]
    fn authored_grounding_leaves_flight_stairs_and_occupied_poses_intact() {
        use crate::motion::{GaitKind, LoopMeta, StyleMeta};
        let mut motion = MotionMeta { walk_frames: 10, ..Default::default() };
        motion.styles = [GaitKind::Walk, GaitKind::Run, GaitKind::StairClimb]
            .map(|kind| StyleMeta { kind, ..Default::default() }).to_vec();
        motion.loops[CLIP_PHONE as usize] = [Family::Sit, Family::PhoneBrowse, Family::SitDown]
            .into_iter().enumerate().map(|(i, family)| LoopMeta {
                family, first: i as u32 * 11, frames: 10, ..Default::default()
            }).collect();
        let starts = [0, 33, 44, 55];
        assert_eq!(authored_clip_constraints(&motion, starts, 10), (0., true));
        assert_eq!(authored_clip_constraints(&motion, starts, 11), (0., false));
        assert_eq!(authored_clip_constraints(&motion, starts, 22), (0., false));
        assert_eq!(authored_clip_constraints(&motion, starts, 55), (1., false));
        assert_eq!(authored_clip_constraints(&motion, starts, 66), (0., true));
        assert_eq!(authored_clip_constraints(&motion, starts, 82), (0.5, false));
        assert_eq!(authored_clip_constraints(&motion, starts, 88), (1., false));
    }

    fn fixture_footwear(bind: &[[f32; 3]; N]) -> Vec<AgentVertex> {
        let mut vertices = Vec::new();
        for foot in [49, 53] {
            let mut heel = Vec3::from(bind[foot]);
            heel.y = 0.;
            let lever = (Vec3::from(bind[foot + 1]) - heel).with_y(0.);
            let direction = lever.normalize();
            let across = Vec3::Y.cross(direction);
            for width in [-0.045, 0.045] {
                for (length, toe) in [(-0.075, 0), (lever.length(), 128), (lever.length() + 0.04, 255)] {
                    vertices.push(AgentVertex {
                        pos: (heel + direction * length + across * width).to_array(),
                        joints: [foot as u8, foot as u8 + 1, 0, 0],
                        weights: [255 - toe, toe, 0, 0],
                        tag: crate::tag_with_role(0, 0, crate::M_ROLE_GEAR),
                        ..Default::default()
                    });
                }
            }
        }
        vertices
    }

    fn with_measured_fixture(bind: [[f32; 3]; N]) -> (ActorRest, Vec<AgentVertex>) {
        let reference = reference_bind();
        let mut rest = ActorRest::from_authored_metres(bind, reference).unwrap();
        let vertices = fixture_footwear(&rest.bind);
        for (shoe, foot) in rest.shoes.iter_mut().zip([49, 53]) {
            *shoe = contact::Shoe::measured(&vertices, foot, rest.bind[foot].into()).unwrap();
        }
        (rest, vertices)
    }

    fn verify_authored_contacts(bind: [[f32; 3]; N]) -> (f32, f32) {
        let reference = reference_bind();
        let mut library = Library::default();
        crate::humans::bake(&mut library, false);
        let (rest, vertices) = with_measured_fixture(bind);
        let tilt = 0.11;
        let ground = |x: f64, z: f64| tilt * x - 0.06 * z;
        let rotation = Quat::from_rotation_y(0.4);
        let mut max_ground_error = 0.0_f32;
        let mut max_bone_error = 0.0_f32;
        let mut lifted = [false; 2];
        for frame in 0..library.meta.clip_frames[0] as usize {
            let source = sample_baked_frame(&library, 0, N, frame, &reference);
            let mapped = rest.pose(&source, 0., [0.; 2]).unwrap();
            let mut heel_gaps = [f32::INFINITY; 2];
            let solved = rest.grounded(&mapped, Vec3::ZERO, rotation, 1., ground, None).unwrap();
            let skin = rest.skin_points(&solved, &vertices);
            for (i, vertex) in vertices.iter().enumerate() {
                let p = rotation * skin(&(i as u32));
                let gap = p.y - ground(p.x.into(), p.z.into()) as f32;
                let side = usize::from(vertex.joints[0] == 53);
                heel_gaps[side] = heel_gaps[side].min(gap);
            }
            max_bone_error = max_bone_error.max(max_bone_length_drift_mm(&solved, &bind));
            max_ground_error = max_ground_error.max(heel_gaps[0].min(heel_gaps[1]).abs() * 1000.);
            for i in 0..2 {
                lifted[i] |= heel_gaps[i] > 0.025;
            }
        }
        assert_eq!(lifted, [true, true]);
        assert!(max_ground_error < 0.2, "sole error {max_ground_error} mm");
        assert!(max_bone_error < 0.1, "bone error {max_bone_error} mm");
        (max_ground_error, max_bone_error)
    }

    // A motion delta is relative to the calibrated rest of its own skeleton.
    // Check the recovered motion, not equality of two bind orientations.
    fn verify_authored_rotations(bind: [[f32; 3]; N]) {
        let reference = reference_bind();
        let rest = ActorRest::from_authored_metres(bind, reference).unwrap();
        let mut src = BipPose::bind(&reference);
        let neutral = rest.pose(&src, 0., [0.; 2]).unwrap();
        let travel = Vec3::new(0.048, -0.025, 0.093);
        for pos in &mut src.pos {
            *pos += travel;
        }
        for (j, axis, turn) in [
            (2, Vec3::Y, 0.24), (5, Vec3::X, -0.12), (7, Vec3::Y, -0.18),
            (10, Vec3::Z, 0.29), (11, Vec3::Y, -0.76), (12, Vec3::X, 0.55),
            (13, Vec3::Z, 0.24), (21, Vec3::Y, 0.42), (29, Vec3::Z, -0.51),
            (30, Vec3::X, 0.33), (31, Vec3::Y, -0.65), (37, Vec3::X, -0.32),
            (49, Vec3::X, 0.08), (53, Vec3::Z, -0.09),
        ] {
            src.rotate_subtree(j, Quat::from_axis_angle(axis, turn));
        }
        let dst = rest.pose(&src, 0., [0.; 2]).unwrap();
        for i in 0..N {
            if let Some(parent) = JOINT_PARENT[i] {
                let length = Vec3::from(bind[i]).distance(bind[parent].into());
                assert!((dst.pos[i].distance(dst.pos[parent]) - length).abs() < 1.0e-5, "length {i}");
            }
            // These joints are solved to hit the two ankle targets.
            if matches!(i, 47 | 48 | 51 | 52) {
                continue;
            }
            let motion = dst.dq[i] * neutral.dq[i].inverse();
            for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                assert!((motion * axis).distance(src.dq[i] * axis) < 2.0e-6, "axis {i}");
            }
        }
        for i in [0, 49, 53] {
            assert!((dst.pos[i] - neutral.pos[i]).abs_diff_eq(travel, 2.0e-6), "travel {i}");
        }
    }

    #[test]
    fn authored_rig_keeps_roll_and_motion_relative_to_its_own_bind() {
        verify_authored_rotations(alternate_bind(reference_bind()));
    }

    fn verify_authored_posture(bind: [[f32; 3]; N]) {
        use crate::npc_live_motion::{LiveMotionInput, LiveMotionState, MotionProfile, step_profiled_pose};
        use crate::pose_pool::{J_LEYE, J_PELVIS, J_REYE, posture};
        let reference = reference_bind();
        let (rest, _) = with_measured_fixture(bind);
        let reference_pose = BipPose::bind(&reference);
        let base = rest.pose(&reference_pose, 0., [0.; 2]).unwrap();
        let eye_mid = (base.pos[J_LEYE] + base.pos[J_REYE]) * 0.5;
        let target = eye_mid + Vec3::new(0.39, 0.08, 1.65);
        let floor = |_: f64, _: f64| 0.;
        let mut motion = LiveMotionState::new(18);
        let rich = eo_sim::output::NpcRichState { look_at: target.to_array(), look_at_weight: 1., ..Default::default() };
        let mut input = LiveMotionInput {
            citizen_key: 18, rich: Some(&rich), ..Default::default()
        };
        let mut track = Footing::default();
        let mut breath = 0.0_f32;
        let mut pelvis = (f32::INFINITY, f32::NEG_INFINITY);
        let mut plant = [None; 2];
        for frame in 0..240 {
            input.time = f64::from(frame) / 60.;
            let shift = (input.time * std::f64::consts::TAU / 4.).sin() as f32;
            let (mut pose, telemetry, _) = step_profiled_pose(
                &mut motion, &base, &bind, &input, floor, MotionProfile::RestingPortrait(shift), true,
            );
            for joint in [49, 50, 53, 54] {
                pose.pos[joint] = base.pos[joint];
                pose.dq[joint] = base.dq[joint];
            }
            let loaded = posture::transfer(&pose, shift);
            track.shared_bind_turn(0., input.dt, true);
            let mut solved = rest.grounded(&loaded, Vec3::ZERO, Quat::IDENTITY, 1., floor, Some(&mut track)).unwrap();
            let planted = track.planted(&bind, 1.);
            motion.finish_tread(&solved, &bind, planted, floor, frame == 0);
            motion.ground_gaze(&pose, &mut solved, 1.);
            for (i, points) in planted.into_iter().enumerate() {
                let (accumulated, actual) = points.unwrap();
                let first = *plant[i].get_or_insert(accumulated);
                assert!(accumulated.distance(first) < 0.0005);
                assert!(actual.y.abs() < 0.0001);
            }
            if frame > 60 {
                for eye in [J_LEYE, J_REYE] {
                    let error = (solved.dq[eye] * Vec3::Z).angle_between(target - solved.pos[eye]);
                    assert!(error.to_degrees() < 1.5, "eye {eye} drifted {error} rad at {frame}");
                }
            }
            let x = solved.pos[J_PELVIS].x;
            pelvis = (pelvis.0.min(x), pelvis.1.max(x));
            breath = breath.max(telemetry.breath_chest_lift_mm);
        }
        assert!(pelvis.1 - pelvis.0 > 0.1);
        assert!(breath > 1.);
    }

    #[test]
    fn authored_toe_levers_preserve_bones_and_support_on_a_bank() {
        verify_authored_contacts(alternate_bind(reference_bind()));
    }

    #[test]
    fn authored_weight_shift_keeps_sole_anchors_and_fixation() {
        verify_authored_posture(alternate_bind(reference_bind()));
    }

    #[test]
    fn authored_tread_corrects_the_slide_of_a_foot_without_an_anchor() {
        use crate::{GpuAgent, pose_pool::sample_baked_slot};
        let reference = reference_bind();
        let mut library = Library::default();
        crate::humans::bake(&mut library, false);
        let (rest, vertices) = with_measured_fixture(alternate_bind(reference));
        let speed = 1.95;
        let dt = 1. / 60.;
        let stride = crate::gait::stride(speed.into(), crate::gait::REFERENCE_HEIGHT_M) as f32;
        let floor = |_: f64, _: f64| 0.;
        let measure = |tracked: bool| {
            let mut tracks = Footing::default();
            let mut start = [None; 2];
            let mut max_slide = 0.0_f32;
            for frame in 0..180 {
                let z = frame as f32 * dt * speed;
                let origin = Vec3::Z * z;
                let travel = Vec3::Z * (dt * speed);
                let mut agent = GpuAgent { speed, scale: 1., rot: Quat::IDENTITY.to_array(), anim: (z / stride).fract(), ..Default::default() };
                if tracked {
                    agent.anim = tracks.cadence(&agent, &rest.bind, travel);
                }
                let source = sample_baked_slot(&library, 0, N, CLIP_WALK as usize, agent.anim, &reference);
                let mut pose = rest.pose(&source, 0., [0.; 2]).unwrap();
                if tracked {
                    tracks.turn(0., dt, false);
                    tracks.stride(&mut pose, &agent, 0., 0., travel, dt);
                }
                let grounded = rest.grounded(
                    &pose, origin, Quat::IDENTITY, 1., floor, tracked.then_some(&mut tracks),
                ).unwrap();
                let anchors = tracks.planted(&rest.bind, 1.);
                let skin = rest.skin_points(&grounded, &vertices);
                for i in 0..2 {
                    let phase = (agent.anim + 0.5 * i as f32).fract();
                    if (0.17..0.34).contains(&phase) && (!tracked || anchors[i].is_some()) {
                        let heel = (origin + skin(&(6 * i as u32))).z;
                        let first = *start[i].get_or_insert(heel);
                        max_slide = max_slide.max((heel - first).abs());
                    } else {
                        start[i] = None;
                    }
                }
            }
            max_slide * 100.
        };
        let unlocked = measure(false);
        let anchored = measure(true);
        eprintln!("mid-stance heel drift {unlocked:.2} cm untracked, {anchored:.2} cm tracked");
        assert!(unlocked > 3.);
        assert!(anchored <= crate::npc_live_motion::MAX_FOOT_SLIDE_CM_GATE);
    }

    #[test]
    fn installed_authored_body_studies_keep_measured_contact() {
        let Some(dir) = std::env::var_os("EO_METAHUMAN_REST_STUDIES") else {
            eprintln!("EO_METAHUMAN_REST_STUDIES is unset, skipping the private pivot study");
            return;
        };
        for study in ["male", "female"] {
            let path = std::path::Path::new(&dir).join(study).join("rest-pivots.json");
            let json: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            let pivots: Vec<[f32; 3]> = serde_json::from_value(json["pivots"].clone()).unwrap();
            let bind: [[f32; 3]; N] = pivots.try_into().unwrap();
            let (ground, bone) = verify_authored_contacts(bind);
            verify_authored_posture(bind);
            verify_authored_rotations(bind);
            eprintln!("{study}: maximum support-plane error {ground:.4} mm, bone drift {bone:.4} mm");
        }
    }
}
