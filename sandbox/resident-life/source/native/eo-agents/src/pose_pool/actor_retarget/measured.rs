// SPDX-License-Identifier: Apache-2.0
//! Isolated packed study bake for an authenticated measured actor.
//! The motion donor, clip offsets and the ordinary actor path remain intact.

use super::{
    ActorRest, AgentVertex, BipPose, CLIP_PHONE, Family, Library, N, contact, hands,
    sample_baked_frame,
};
use crate::motion::{GaitKind, MotionMeta};
use crate::pose_pool::{J_L_FOOT, J_R_FOOT, JOINT_PARENT, smoothstep};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};

const FEET: [usize; 2] = [J_L_FOOT, J_R_FOOT];

impl ActorRest {
    /// Keep the motion donor's displacement from neutral, including the
    /// difference between the two ankle heights. The fitted toe rotates
    /// about its own ankle even when a captured toe lever is longer.
    fn measured_pose(&self, src: &BipPose, seat: f32, offsets: [Vec3; 2]) -> Result<BipPose> {
        ensure!((0.0..=1.0).contains(&seat), "invalid seat weight");
        let mut p = src.clone();
        for j in 0..N {
            ensure!(
                src.pos[j].is_finite() && src.dq[j].is_normalized(),
                "invalid input pose"
            );
            p.dq[j] = (src.dq[j] * self.rotate[j]).normalize();
        }
        let root = src.pos[0] + (1. - seat) * self.root_delta;
        let ankles = std::array::from_fn::<_, 2, _>(|i| src.pos[FEET[i]] + offsets[i]);
        let mut drop = 0.0f32;
        for (foot, ankle) in FEET.into_iter().zip(ankles) {
            let hip = foot - 2;
            let d = root + p.dq[0] * self.offset[hip] - ankle;
            drop = drop.min(self.vertical_limit(hip, d)?);
        }
        p.pos[0] = root + Vec3::Y * drop;
        p.solve_fk(&self.bind);
        for (foot, ankle) in FEET.into_iter().zip(ankles) {
            let hip = foot - 2;
            self.solve(&mut p, hip, ankle, Self::knee_pole(src, hip)?)?;
            p.pos[foot + 1] = ankle + p.dq[foot] * self.offset[foot + 1];
        }

        // In a packed free walk the measured arm follows its original
        // rotations. Only a seat blend needs an explicit wrist target.
        if seat != 0. {
            for a in [10, 29] {
                let upper = src.pos[a + 1] - src.pos[a];
                let lower = src.pos[a + 2] - src.pos[a + 1];
                let ray = (upper + lower).try_normalize().context("folded arm")?;
                let pole = upper - ray * ray.dot(upper);
                let mut wrist = p.pos[a + 2].lerp(src.pos[a + 2], seat);
                let cos = upper.normalize().dot(lower.normalize()).clamp(-1., 0.999);
                let u = self.offset[a + 1].length();
                let v = self.offset[a + 2].length();
                let reach = (u * u + v * v + 2. * u * v * cos).sqrt() * (1. - seat)
                    + (u + v - 0.0005) * seat;
                let delta = wrist - p.pos[a];
                let square = reach * reach - delta.x * delta.x - delta.z * delta.z;
                if square >= 0. && delta.y <= 0. {
                    wrist.y = wrist.y.max(p.pos[a].y - square.sqrt());
                } else {
                    wrist = p.pos[a] + delta.clamp_length_max(u + v - 0.0005);
                }
                self.solve(&mut p, a, wrist, pole)?;
                for i in a + 3..a + 18 {
                    let parent = JOINT_PARENT[i].context("missing hand parent")?;
                    p.pos[i] = p.pos[parent] + p.dq[parent] * self.offset[i];
                }
            }
        }
        Ok(p)
    }

    /// Spread a reach-limited landing across neighbouring keys. Derive each
    /// vertical shift from the unfiltered cycle, keeping the ankle and toe
    /// poses fixed and treating the duplicate closing key as the first key.
    fn ease_landings(&self, cycle: &mut [BipPose]) -> Result<()> {
        let n = cycle.len() - 1;
        if n < 5 {
            return Ok(());
        }
        let y: Vec<_> = cycle[..n].iter().map(|p| p.pos[0].y).collect();
        for (i, pose) in cycle[..n].iter_mut().enumerate() {
            let near = y[(i + n - 1) % n] + y[(i + 1) % n];
            let far = y[(i + n - 2) % n] + y[(i + 2) % n];
            let mut shift = (far + 4. * near - 10. * y[i]) / 16.;
            for hip in [47, 51] {
                shift = shift.min(self.vertical_limit(hip, pose.pos[hip] - pose.pos[hip + 2])?);
            }
            let offset = Vec3::Y * shift;
            for p in &mut pose.pos[..47] {
                *p += offset;
            }
            for hip in [47, 51] {
                let pole = Self::knee_pole(pose, hip)?;
                let ankle = pose.pos[hip + 2];
                pose.pos[hip] += offset;
                self.solve(pose, hip, ankle, pole)?;
            }
        }
        cycle[n] = cycle[0].clone();
        Ok(())
    }

    /// Use the donor's complete packed table. Publish only after every key
    /// succeeds. Static and live sampling retain their original clip indices.
    pub(crate) fn bake_measured(
        &mut self,
        lib: &mut Library,
        src: u32,
        canonical: &[[f32; 3]],
        mesh: &[AgentVertex],
    ) -> Result<u32> {
        let motion = &lib.meta.motion;
        let starts = lib.meta.clip_base.map(|v| v as usize);
        let counts = lib.meta.clip_frames.map(|v| v as usize);
        let total: usize = counts.iter().sum();
        let count = motion.walk_frames as usize + 1;
        ensure!(
            self.authored && canonical.len() == N && motion.styled(),
            "expected measured packed motion"
        );
        ensure!(
            starts[0] == 0
                && counts.iter().all(|&n| n > 0)
                && (1..4).all(|i| starts[i] == starts[i - 1] + counts[i - 1])
                && count.checked_mul(motion.styles.len()) == Some(counts[0])
                && (src as usize + total * N) * 3 <= lib.bones.len()
                && lib.bones.len().is_multiple_of(3),
            "invalid source motion table"
        );
        let offsets = FEET.map(|foot| Vec3::from(self.bind[foot]) - Vec3::from(canonical[foot]));
        self.measure_contact(mesh)?;
        for (shoe, foot) in self.shoes.iter_mut().zip(FEET) {
            *shoe = contact::Shoe::measured(mesh, foot, Vec3::from(self.bind[foot]))?;
        }
        self.hands = hands::Contacts::measure(mesh, self.bind[0][1])?;

        let base = u32::try_from(lib.bones.len() / 3)?;
        let mut rows = Vec::with_capacity(total * N * 3);
        let mut cycle = Vec::with_capacity(count);
        for k in 0..total {
            let frame = sample_baked_frame(lib, src as usize, N, k, canonical);
            let (seat, ground) = constraints(motion, starts, k);
            let mut mapped = self
                .measured_pose(&frame, seat, offsets)
                .with_context(|| format!("measured motion transfer at frame {k}"))?;
            if ground {
                if k < starts[1] {
                    self.measured_preserve_swing(&mut mapped, &frame, canonical)?;
                }
                mapped = self
                    .measured_grounded(&mapped, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None)
                    .with_context(|| format!("measured sole contact at frame {k}"))?;
            }
            if k < starts[1] {
                cycle.push(mapped);
                if cycle.len() < count {
                    continue;
                }
                let style = k / count;
                let source = &motion.styles[style];
                if !source.phone
                    && !motion.is_hands_occupied_style(style)
                    && !source.kind.is_carry()
                    && !source.name.contains('+')
                {
                    if source.kind == GaitKind::Walk {
                        self.ease_landings(&mut cycle)?;
                    }
                    self.measured_walk_cycle(&mut cycle, mesh, source.stride_scale);
                }
                for pose in cycle.drain(..) {
                    let end = rows.len() + N * 3;
                    pose.write_skin_rows(&self.bind, &mut rows);
                    rows.truncate(end);
                }
            } else {
                mapped.write_skin_rows(&self.bind, &mut rows);
                rows.truncate((k + 1) * N * 3);
            }
        }
        ensure!(
            rows.len() == total * N * 3 && rows.iter().flatten().all(|x| x.is_finite()),
            "invalid measured palette"
        );
        lib.meta.people_bone_bytes += (rows.len() * 16) as u64;
        lib.bones.extend_from_slice(&rows);
        Ok(base)
    }
}

/// Apply flat contact only to level walks and standing keys. Seated
/// transitions keep their own timing, and running and stairs keep lift.
fn constraints(motion: &MotionMeta, starts: [usize; 4], frame: usize) -> (f32, bool) {
    if frame < starts[1] {
        let style = frame / (motion.walk_frames as usize + 1);
        let kind = motion.styles[style].kind;
        return (0., !kind.is_run() && !kind.is_sloped());
    }
    let Some(frame) = frame.checked_sub(starts[CLIP_PHONE as usize]) else {
        return (0., true);
    };
    let role = motion.loops[CLIP_PHONE as usize].iter().find(|r| {
        let first = r.first as usize;
        (first..=first + r.frames as usize).contains(&frame)
    });
    let Some(role) = role else {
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
            let seated = smoothstep(0., 1., t);
            (
                if role.family == Family::SitDown {
                    seated
                } else {
                    1. - seated
                },
                false,
            )
        }
        _ => (0., true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};

    #[test]
    fn measured_cycle_preserves_displaced_ankles_toes_and_free_arm_rotations() -> Result<()> {
        let donor = canonical_bip_bind();
        let mut actor = donor;
        for (foot, sign) in [(J_L_FOOT, 1.), (J_R_FOOT, -1.)] {
            actor[foot][0] += sign * 0.01;
            actor[foot][1] -= 0.003;
            actor[foot + 1][2] -= 0.02;
        }
        let rest = ActorRest::from_calibrated_metres(actor, donor)?;
        let offsets = FEET.map(|foot| Vec3::from(actor[foot]) - Vec3::from(donor[foot]));
        let mut frames = Vec::new();
        for k in 0..=32 {
            let mut pose = BipPose::bind(&donor);
            let phase = (k % 32) as f32 * std::f32::consts::TAU / 32.;
            pose.pos[0].y -= if k % 32 == 0 { 0.06 } else { 0.02 };
            for (i, foot) in FEET.into_iter().enumerate() {
                pose.dq[foot] = Quat::from_rotation_x(phase.sin() * 0.24);
                pose.pos[foot].z += phase.sin() * 0.06 * if i == 0 { 1. } else { -1. };
            }
            let fitted = rest.measured_pose(&pose, 0., offsets)?;
            for (i, foot) in FEET.into_iter().enumerate() {
                assert_eq!(fitted.pos[foot], pose.pos[foot] + offsets[i]);
                assert_eq!(
                    fitted.pos[foot + 1],
                    fitted.pos[foot] + fitted.dq[foot] * rest.offset[foot + 1]
                );
            }
            for j in 10..47 {
                assert_eq!(fitted.dq[j], (pose.dq[j] * rest.rotate[j]).normalize());
            }
            frames.push(fitted);
        }
        let original = frames.clone();
        rest.ease_landings(&mut frames)?;
        assert_eq!(frames[0].pos, frames[32].pos);
        assert_eq!(frames[0].dq, frames[32].dq);
        assert!(frames[0].pos[0].y > original[0].pos[0].y);
        for (a, b) in frames.iter().zip(original) {
            assert!(max_bone_length_drift_mm(a, &actor) < 0.01);
            for j in [49, 50, 53, 54] {
                assert_eq!(a.pos[j], b.pos[j]);
                assert_eq!(a.dq[j], b.dq[j]);
            }
        }
        Ok(())
    }
}
