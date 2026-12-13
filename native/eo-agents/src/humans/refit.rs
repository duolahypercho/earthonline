//! (`--shared-skeleton`) Put the generated cast on the crowd's own Bip01
//! skeletons, so that every Rocketbox clip and 100STYLE walk plays on them
//! exactly as on a crowd avatar, with no retarget.
//!
//! The cast is built around the generated A-pose bind (`animate::bind`). Each
//! joint gets one move from that bind into the crowd bind of the same sex,
//! and every cooked vertex moves by its own skin weights over those moves
//! (the same blend the GPU skins with). The moves are:
//!
//! - head, jaw and eyes: one translation, eye midpoint onto the crowd's;
//! - pelvis, spine, neck, clavicles: a smooth stretch between the hip,
//!   shoulder and chin heights (width and depth interpolated between those
//!   levels), taken at each vertex's own height. Above the chin it is the
//!   head's translation, so the throat meets the jaw with no step (a map
//!   linearised at the neck joint pushed it into the jaw as a crease);
//! - upper arm, forearm, thigh, shin: swing onto the crowd bone, stretched
//!   along it;
//! - hand and fingers: one rotation and scale fitted to all fifteen finger
//!   joints;
//! - foot and toe: moved to the crowd ankle (kept at its height) and turned to
//!   the crowd's toe-out. The shoe's toe flex is weighted again around the
//!   crowd toe joint, which sits on the ground at the ball.
//!
//! The face moves rigidly, so its shading keeps working in the generated rest
//! frame: the model carries the head translation (`GpuModel::wheel[0]`), and
//! the generated shader subtracts it before reading any rest-space position.
use super::*;
use crate::rocketbox::{self, BipSkeleton, JOINTS};
use glam::{Affine3A, Mat3, Quat, Vec3};

/// The crowd avatars whose binds the cast takes: each is in the largest
/// proportion group of its sex (34 women and 76 men share these binds within
/// 1 mm), so the clips play on the cast as on most of the crowd.
pub(crate) const CROWD_BINDS: [&str; 2] = ["female-adult-01", "male-adult-01"];

const HEAD: [usize; 4] = [5, 6, 7, 8];
const TORSO: [usize; 7] = [0, 1, 2, 3, 4, 9, 28];
/// Half the width of the shoe's toe flex, either side of the toe joint.
const TOE_FLEX: f32 = 0.02;

/// The two crowd binds, women first (`CROWD_BINDS`).
pub(crate) fn crowd_binds() -> anyhow::Result<[BipSkeleton; 2]> {
    let root = rocketbox::root_from_env().ok_or_else(|| {
        anyhow::anyhow!(
            "no Rocketbox people copy at {}",
            eo_data::external::PEOPLE.looked_in()
        )
    })?;
    let manifest = rocketbox::Manifest::load()?;
    let read = |id: &str| -> anyhow::Result<BipSkeleton> {
        let a = manifest
            .avatars
            .iter()
            .find(|a| a.id == id)
            .ok_or_else(|| anyhow::anyhow!("{id} is not in the people manifest"))?;
        // Square to the hips (as `--people-gait`): facing along the left
        // foot would turn the whole body by the bind's 14 degree toe-out.
        let sk = rocketbox::skeleton_only_opts(&root, &manifest, a, true)?;
        anyhow::ensure!(
            sk.present.iter().all(|&p| p),
            "{id} lacks some of the {} joints",
            JOINTS.len()
        );
        Ok(sk)
    };
    Ok([read(CROWD_BINDS[0])?, read(CROWD_BINDS[1])?])
}

/// The generated bind every cast member is skinned to today.
pub(crate) fn generated_bind(style: BodyStyle) -> BipSkeleton {
    let shape = Shape::new(0, 0);
    animate::bind(&if style != BodyStyle::Original {
        shape.fitted()
    } else {
        shape
    })
}

pub(crate) struct Refit {
    /// Per `JOINTS` entry: generated bind to crowd bind.
    maps: Vec<Affine3A>,
    /// The translation of the head, jaw and eyes.
    pub(crate) head: Vec3,
    /// Per foot (left, right): the crowd toe joint and the foot's forward
    /// direction on the ground.
    toe: [(Vec3, Vec3); 2],
    /// Hand scale and toe-out per side, for the cook's note.
    hand_scale: [f32; 2],
    toe_out: [f32; 2],
    /// The torso stretch (rise, width, depth over height). Torso-weighted
    /// skin takes it at its own height: a joint's tangent map would carry
    /// the throat above the chin past the rigidly moved jaw into a crease.
    rise: Levels,
    width: Levels,
    depth: Levels,
}

/// Three heights (hip, shoulder, chin) and a value at each; beyond the ends
/// the value continues at `slope`.
#[derive(Clone, Copy)]
struct Levels([(f32, f32); 3], f32);

impl Levels {
    /// The value and its slope at `y`.
    fn at(&self, y: f32) -> (f32, f32) {
        let t = &self.0;
        if y <= t[0].0 {
            return (t[0].1 + (y - t[0].0) * self.1, self.1);
        }
        for w in t.windows(2) {
            let ((y0, v0), (y1, v1)) = (w[0], w[1]);
            if y <= y1 {
                let k = (v1 - v0) / (y1 - y0);
                return (v0 + (y - y0) * k, k);
            }
        }
        (t[2].1 + (y - t[2].0) * self.1, self.1)
    }
}

fn outer(a: Vec3) -> Mat3 {
    Mat3::from_cols(a * a.x, a * a.y, a * a.z)
}

/// Swing the bone `pa -> pb` onto `qa -> qb`, stretched along its axis.
fn bone(pa: Vec3, pb: Vec3, qa: Vec3, qb: Vec3) -> Affine3A {
    let (o, n) = (pb - pa, qb - qa);
    let axis = o.normalize();
    let swing = Mat3::from_quat(Quat::from_rotation_arc(axis, n.normalize()));
    let linear = swing * (Mat3::IDENTITY + outer(axis) * (n.length() / o.length() - 1.0));
    Affine3A::from_mat3_translation(linear, qa - linear * pa)
}

/// The rotation that best carries `p[i]` onto `q[i]` (Horn's quaternion).
fn best_rotation(p: &[Vec3], q: &[Vec3]) -> Quat {
    let mut s = [[0f64; 3]; 3];
    for (a, b) in p.iter().zip(q) {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += a[i] as f64 * b[j] as f64;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let mut n = [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ];
    // Cyclic Jacobi on the symmetric 4 x 4 matrix.
    let mut v = [[0f64; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..64 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| n[i][j] * n[i][j])
            .sum();
        if off < 1e-24 {
            break;
        }
        for i in 0..4 {
            for j in i + 1..4 {
                if n[i][j].abs() < 1e-30 {
                    continue;
                }
                let theta = (n[j][j] - n[i][i]) / (2.0 * n[i][j]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..4 {
                    let (a, b) = (n[k][i], n[k][j]);
                    n[k][i] = c * a - sn * b;
                    n[k][j] = sn * a + c * b;
                }
                for k in 0..4 {
                    let (a, b) = (n[i][k], n[j][k]);
                    n[i][k] = c * a - sn * b;
                    n[j][k] = sn * a + c * b;
                }
                for row in v.iter_mut() {
                    let (a, b) = (row[i], row[j]);
                    row[i] = c * a - sn * b;
                    row[j] = sn * a + c * b;
                }
            }
        }
    }
    let best = (0..4).max_by(|&a, &b| n[a][a].total_cmp(&n[b][b])).unwrap();
    let e = |k: usize| v[k][best] as f32;
    Quat::from_xyzw(e(1), e(2), e(3), e(0)).normalize()
}

impl Refit {
    /// The maps from the generated bind `old` into the crowd bind `new`.
    pub(crate) fn new(old: &BipSkeleton, new: &BipSkeleton) -> Self {
        let (o, n) = (&old.pos, &new.pos);
        let mid = |p: &[Vec3]| (p[7] + p[8]) * 0.5;
        let head = mid(n) - mid(o);
        let mut maps = vec![Affine3A::IDENTITY; JOINTS.len()];
        for j in HEAD {
            maps[j] = Affine3A::from_translation(head);
        }
        // The torso, from the left side: hip, shoulder and chin heights.
        let ys = [o[47].y, o[10].y, o[5].y];
        let rise = Levels(
            [(ys[0], n[47].y), (ys[1], n[10].y), (ys[2], o[5].y + head.y)],
            1.0,
        );
        let width = Levels(
            [
                (ys[0], n[47].x / o[47].x),
                (ys[1], n[10].x / o[10].x),
                (ys[2], 1.0),
            ],
            0.0,
        );
        let depth = Levels(
            [
                (ys[0], n[47].z - o[47].z),
                (ys[1], n[10].z - o[10].z),
                (ys[2], head.z),
            ],
            0.0,
        );
        for j in TORSO {
            let p = o[j];
            let ((y, ky), (sx, ksx), (dz, kdz)) = (rise.at(p.y), width.at(p.y), depth.at(p.y));
            let linear = Mat3::from_cols(
                Vec3::new(sx, 0.0, 0.0),
                Vec3::new(ksx * p.x, ky, kdz),
                Vec3::Z,
            );
            let to = Vec3::new(sx * p.x, y, p.z + dz);
            maps[j] = Affine3A::from_mat3_translation(linear, to - linear * p);
        }
        let mut toe = [(Vec3::ZERO, Vec3::Z); 2];
        let (mut hand_scale, mut toe_out) = ([1.0; 2], [0.0; 2]);
        for side in 0..2 {
            let (up, fore, wrist) = if side == 0 {
                (10, 11, 12)
            } else {
                (29, 30, 31)
            };
            let (thigh, calf, ankle) = if side == 0 {
                (47, 48, 49)
            } else {
                (51, 52, 53)
            };
            maps[up] = bone(o[up], o[fore], n[up], n[fore]);
            maps[fore] = bone(o[fore], o[wrist], n[fore], n[wrist]);
            let fingers = wrist + 1..wrist + 16;
            let p: Vec<Vec3> = fingers.clone().map(|k| o[k] - o[wrist]).collect();
            let q: Vec<Vec3> = fingers.map(|k| n[k] - n[wrist]).collect();
            let turn = Mat3::from_quat(best_rotation(&p, &q));
            let scale = (q.iter().map(|v| v.length_squared()).sum::<f32>()
                / p.iter().map(|v| v.length_squared()).sum::<f32>())
            .sqrt();
            let linear = turn * scale;
            let hand = Affine3A::from_mat3_translation(linear, n[wrist] - linear * o[wrist]);
            for k in wrist..wrist + 16 {
                maps[k] = hand;
            }
            hand_scale[side] = scale;
            // The foot stays flat at its own height under the crowd ankle.
            let at = Vec3::new(n[ankle].x, o[ankle].y, n[ankle].z);
            let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z).normalize();
            let (from, to) = (flat(o[ankle + 1] - o[ankle]), flat(n[ankle + 1] - n[ankle]));
            let yaw = to.x.atan2(to.z) - from.x.atan2(from.z);
            let linear = Mat3::from_rotation_y(yaw);
            let foot = Affine3A::from_mat3_translation(linear, at - linear * o[ankle]);
            maps[thigh] = bone(o[thigh], o[calf], n[thigh], n[calf]);
            maps[calf] = bone(o[calf], o[ankle], n[calf], at);
            maps[ankle] = foot;
            maps[ankle + 1] = foot;
            toe[side] = (n[ankle + 1], to);
            toe_out[side] = yaw.to_degrees();
        }
        Self {
            maps,
            head,
            toe,
            hand_scale,
            toe_out,
            rise,
            width,
            depth,
        }
    }

    /// The torso stretch at `p` and its Jacobian. Above the chin it is the
    /// head's translation, so neck skin meets the moved jaw with no step.
    fn torso(&self, p: Vec3) -> (Vec3, Mat3) {
        let ((y, ky), (sx, ksx), (dz, kdz)) =
            (self.rise.at(p.y), self.width.at(p.y), self.depth.at(p.y));
        let jacobian = Mat3::from_cols(
            Vec3::new(sx, 0.0, 0.0),
            Vec3::new(ksx * p.x, ky, kdz),
            Vec3::Z,
        );
        (Vec3::new(sx * p.x, y, p.z + dz), jacobian)
    }

    /// Joint `j`'s move of `p`, and its linear part.
    fn carry(&self, j: usize, p: Vec3) -> (Vec3, Mat3) {
        if TORSO.contains(&j) {
            self.torso(p)
        } else {
            (
                self.maps[j].transform_point3(p),
                Mat3::from(self.maps[j].matrix3),
            )
        }
    }

    /// A rest position carried by its skin weights.
    pub(crate) fn point(&self, p: Vec3, joints: [u8; 4], weights: [u8; 4]) -> Vec3 {
        let (sum, _, total) = self.blend(p, joints, weights);
        if total > 0.0 { sum / total } else { p }
    }

    fn blend(&self, p: Vec3, joints: [u8; 4], weights: [u8; 4]) -> (Vec3, Mat3, f32) {
        let (mut sum, mut linear, mut total) = (Vec3::ZERO, Mat3::ZERO, 0.0);
        for (&j, &w) in joints.iter().zip(&weights) {
            if w > 0 {
                let w = w as f32;
                let (q, m) = self.carry(j as usize, p);
                sum += q * w;
                linear += m * w;
                total += w;
            }
        }
        (sum, linear, total)
    }

    /// The blended linear part at `p`, for the normals.
    fn linear(&self, p: Vec3, joints: [u8; 4], weights: [u8; 4]) -> Mat3 {
        let (_, m, total) = self.blend(p, joints, weights);
        if total > 0.0 {
            m * (1.0 / total)
        } else {
            Mat3::IDENTITY
        }
    }

    /// Carry a cooked tier into the crowd bind: positions, normals, the shoe
    /// flex and the bounds.
    pub(crate) fn tier(&self, tier: &mut CookedTier) {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &mut tier.vertices {
            let rest = Vec3::from(v.pos);
            let p = self.point(rest, v.joints, v.weights);
            let cofactor = self.linear(rest, v.joints, v.weights).inverse().transpose();
            let n = Vec3::new(v.normal[0] as f32, v.normal[1] as f32, v.normal[2] as f32) / 127.0;
            let spare = v.normal[3];
            v.normal = crate::vehicles::pack_normal((cofactor * n).try_normalize().unwrap_or(n));
            v.normal[3] = spare;
            v.pos = p.to_array();
            for (side, ankle) in [49u8, 53].into_iter().enumerate() {
                if v.joints[0] == ankle && v.joints[1] == ankle + 1 {
                    let (pivot, forward) = self.toe[side];
                    let along = (p - pivot).dot(forward);
                    let w = ((along + TOE_FLEX) / (2.0 * TOE_FLEX)).clamp(0.0, 1.0);
                    let w = (w * 255.0).round() as u8;
                    v.weights = [255 - w, w, 0, 0];
                }
            }
            lo = lo.min(p);
            hi = hi.max(p);
        }
        tier.min = lo.to_array();
        tier.max = hi.to_array();
    }

    /// The moves for the Blender authoring scene
    /// (`scripts/blender-humans/original_refit.py`), in game axes and metres:
    /// each map is its 3x3 linear part by columns, then its translation (the
    /// torso joints' maps are linearised at the joint, for the bones only;
    /// their skin takes `torso`). `samples` are points this cook moved, for
    /// the script to reproduce.
    pub(crate) fn export(
        &self,
        id: &str,
        old: &BipSkeleton,
        new: &BipSkeleton,
    ) -> serde_json::Value {
        let points = |s: &BipSkeleton| s.pos.iter().map(|p| p.to_array()).collect::<Vec<_>>();
        let maps: Vec<[f32; 12]> = self
            .maps
            .iter()
            .map(|m| {
                let (c, t) = (
                    Mat3::from(m.matrix3).to_cols_array(),
                    Vec3::from(m.translation),
                );
                [
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], t.x, t.y, t.z,
                ]
            })
            .collect();
        let levels =
            |l: &Levels| serde_json::json!({"knots": l.0.map(|(y, v)| [y, v]), "slope": l.1});
        // Through the torso, the neck and the chin, onto limbs and blends.
        let (o, mut samples) = (&old.pos, Vec::new());
        for (p, joints, weights) in [
            (o[0] + Vec3::new(0.05, 0.02, 0.06), [0, 1], [255, 0]),
            (o[3] + Vec3::new(0.09, 0.0, 0.08), [3, 9], [128, 127]),
            (o[4] + Vec3::new(0.03, 0.02, 0.05), [4, 5], [200, 55]),
            (o[5] + Vec3::new(0.02, 0.04, 0.07), [4, 5], [255, 0]),
            (o[5] + Vec3::new(0.02, 0.04, 0.07), [5, 4], [255, 0]),
            (o[10] + Vec3::new(0.02, -0.01, 0.0), [9, 10], [100, 155]),
            (o[12] + Vec3::new(0.05, -0.03, 0.01), [12, 15], [180, 75]),
            (o[48] + Vec3::new(0.01, -0.1, 0.04), [48, 49], [230, 25]),
        ] {
            let q = self.point(
                p,
                [joints[0], joints[1], 0, 0],
                [weights[0], weights[1], 0, 0],
            );
            let w = [weights[0] as f32 / 255.0, weights[1] as f32 / 255.0];
            samples.push(serde_json::json!({"p": p.to_array(), "joints": joints, "weights": w, "out": q.to_array()}));
        }
        serde_json::json!({
            "crowd_bind": id,
            "maps": maps,
            "torso": {"joints": TORSO, "rise": levels(&self.rise), "width": levels(&self.width), "depth": levels(&self.depth)},
            "samples": samples,
            "head": self.head.to_array(),
            "toe": self.toe.map(|(p, f)| [p.to_array(), f.to_array()]),
            "toe_flex": TOE_FLEX,
            "generated": points(old),
            "crowd": points(new),
            "crowd_names": JOINTS.iter().map(|(bip, _)| *bip).collect::<Vec<_>>(),
            "hand_scale": self.hand_scale,
            "toe_out": self.toe_out,
        })
    }

    /// One line on what the refit did, for the cook's notes.
    pub(crate) fn note(&self, who: &str) -> String {
        let mm = self.head * 1000.0;
        format!(
            "shared skeleton {who}: head moved ({:.0}, {:.0}, {:.0}) mm, hands scaled {:.3}/{:.3}, toe-out {:.1}/{:.1} deg",
            mm.x,
            mm.y,
            mm.z,
            self.hand_scale[0],
            self.hand_scale[1],
            self.toe_out[0],
            self.toe_out[1]
        )
    }

    /// Where each crowd joint sits against the refitted body: the generated
    /// joint carried by its own map, from the crowd joint (metres).
    #[cfg(test)]
    pub(crate) fn pivot_shift(&self, old: &BipSkeleton, new: &BipSkeleton) -> Vec<f32> {
        (0..JOINTS.len())
            .map(|j| (new.pos[j] - self.maps[j].transform_point3(old.pos[j])).length())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skeleton(pos: Vec<Vec3>) -> BipSkeleton {
        let n = pos.len();
        BipSkeleton {
            pos,
            rot: vec![Quat::IDENTITY; n],
            present: vec![true; n],
            parent: vec![None; n],
            nodes: Vec::new(),
            node_of: vec![None; n],
            face: Quat::IDENTITY,
        }
    }

    #[test]
    fn identical_binds_leave_the_body_alone() {
        let old = generated_bind(BodyStyle::Fitted);
        let refit = Refit::new(&old, &old);
        assert!(refit.head.length() < 1e-6);
        for j in 0..JOINTS.len() {
            let p = old.pos[j] + Vec3::new(0.01, -0.02, 0.015);
            let q = refit.point(p, [j as u8, 0, 0, 0], [255, 0, 0, 0]);
            assert!((q - p).length() < 1e-4, "joint {j}: {p} -> {q}");
        }
    }

    /// A crowd bind with the head 30 mm higher and 10 mm back, and shoulders
    /// and hips 8% wider: neck skin above the chin lands exactly where head
    /// skin does, and the stretch has no step across the chin height.
    #[test]
    fn the_neck_meets_the_moved_head_with_no_step() {
        let old = generated_bind(BodyStyle::Fitted);
        let mut pos = old.pos.clone();
        for (j, p) in pos.iter_mut().enumerate() {
            if HEAD.contains(&j) {
                *p += Vec3::new(0.0, 0.03, -0.01);
            } else if j != 0 && j != 4 && !(1..4).contains(&j) {
                p.x *= 1.08;
            }
        }
        let refit = Refit::new(&old, &skeleton(pos));
        let chin = old.pos[5].y;
        for (x, dy, z) in [(0.0, 0.01, 0.09), (0.03, 0.04, 0.07), (0.05, 0.02, 0.0)] {
            let p = Vec3::new(x, chin + dy, z);
            let neck = refit.point(p, [4, 0, 0, 0], [255, 0, 0, 0]);
            let head = refit.point(p, [5, 0, 0, 0], [255, 0, 0, 0]);
            assert!(
                (neck - head).length() < 1e-5,
                "{p}: neck {neck} head {head}"
            );
        }
        for x in [0.0, 0.04, 0.06] {
            let below = refit.point(
                Vec3::new(x, chin - 1e-4, 0.05),
                [4, 0, 0, 0],
                [255, 0, 0, 0],
            );
            let above = refit.point(
                Vec3::new(x, chin + 1e-4, 0.05),
                [4, 0, 0, 0],
                [255, 0, 0, 0],
            );
            assert!(
                (above - below).length() < 5e-4,
                "step at the chin: {below} -> {above}"
            );
        }
    }

    #[test]
    fn horn_recovers_a_known_rotation() {
        let turn = Quat::from_euler(glam::EulerRot::YXZ, 0.4, -0.2, 0.3);
        let p = [
            Vec3::X,
            Vec3::new(0.2, 1.0, 0.1),
            Vec3::new(-0.3, 0.2, 0.9),
            Vec3::new(0.5, -0.4, 0.2),
        ];
        let q: Vec<Vec3> = p.iter().map(|v| turn * *v).collect();
        let found = best_rotation(&p, &q);
        assert!(
            found.angle_between(turn) < 1e-4,
            "{found:?} against {turn:?}"
        );
    }

    /// With a copy of the crowd: a man and a woman of the cast land on their
    /// crowd binds, whole and on the ground, with the toe flex at the ball.
    #[test]
    fn cast_lands_on_the_crowd_binds() {
        let Ok(binds) = crowd_binds() else {
            eprintln!("no Rocketbox people copy: skipped");
            return;
        };
        let style = BodyStyle::Fitted;
        let old = generated_bind(style);
        for (index, group) in [(0, 1), (1, 0)] {
            let new = &binds[group];
            let refit = Refit::new(&old, new);
            let (_, mut tiers) = crate::humans::build(index, style);
            let before = tiers[3].clone();
            refit.tier(&mut tiers[3]);
            let t = &tiers[3];
            let mut flexed = 0;
            for (v, was) in t.vertices.iter().zip(&before.vertices) {
                assert!(v.pos.iter().all(|c| c.is_finite()), "vertex off the map");
                if v.joints[0] == 49 && v.joints[1] == 50 && v.weights != was.weights {
                    flexed += 1;
                }
            }
            let shift = refit.pivot_shift(&old, new);
            let worst: Vec<String> = (0..JOINTS.len())
                .filter(|&j| shift[j] > 0.015)
                .map(|j| format!("{} {:.0} mm", JOINTS[j].1, shift[j] * 1e3))
                .collect();
            let height = t.max[1] - t.min[1].min(0.0);
            eprintln!(
                "{} -> {}: height {height:.3} m, {}; pivots over 15 mm: {}",
                index,
                CROWD_BINDS[group],
                refit.note(""),
                worst.join(", ")
            );
            assert!(
                t.min[1] > -0.02 && t.min[1] < 0.02,
                "soles at {:.3} m",
                t.min[1]
            );
            assert!((1.6..1.95).contains(&height), "height {height}");
            assert!(
                flexed > 0,
                "the left shoe's toe flex did not move to the crowd toe joint"
            );
            for j in [7, 8, 10, 11, 12, 29, 30, 31, 47, 48, 51, 52] {
                assert!(
                    shift[j] < 0.006,
                    "{} misses by {:.1} mm",
                    JOINTS[j].1,
                    shift[j] * 1e3
                );
            }
        }
    }

    #[test]
    fn crowd_joints_land_on_the_refitted_body() {
        // A crowd bind that is the generated one moved and stretched: every
        // limb joint must land exactly, the face must move rigidly.
        let old = generated_bind(BodyStyle::Fitted);
        let new = skeleton(
            old.pos
                .iter()
                .map(|p| Vec3::new(p.x * 1.05, p.y * 1.02, p.z - 0.01))
                .collect(),
        );
        let refit = Refit::new(&old, &new);
        let shift = refit.pivot_shift(&old, &new);
        for j in [10, 11, 12, 29, 30, 31, 47, 48, 51, 52, 7, 8] {
            assert!(
                shift[j] < 2e-3,
                "joint {} misses by {:.1} mm",
                JOINTS[j].0,
                shift[j] * 1e3
            );
        }
    }
}
