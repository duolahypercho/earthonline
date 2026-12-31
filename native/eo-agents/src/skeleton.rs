//! Shared 55-joint animation rig, pose retargeting and skinning tables.
//! A model supplies measured pivots. Animation clips supply their own rest nodes.

mod arms;
mod surface;

pub use surface::{ATLAS_LEVELS, ATLAS_RES, bc_format, bc_level_bytes, bc_level_rgba};
pub(crate) use surface::{compress_hd_chain, compute_mikkt_tangents};

use crate::motion::{RbClip, Role, StyleCycle};
use crate::packed_glb::Glb;
use crate::people::RestNode;
use crate::pose_pool::JOINT_PARENT;
use anyhow::{Result, anyhow, bail, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};
use std::collections::HashMap;

/// Joint names in animation clips and their humanoid equivalents.
pub const JOINTS: [(&str, &str); 55] = [
    ("Bip01 Pelvis", "Hips"),
    ("Bip01 Spine", "Spine"),
    ("Bip01 Spine1", "Spine1"),
    ("Bip01 Spine2", "Spine2"),
    ("Bip01 Neck", "Neck"),
    ("Bip01 Head", "Head"),
    ("Bip01 MJaw", "Jaw"),
    ("Bip01 LEye", "LeftEye"),
    ("Bip01 REye", "RightEye"),
    ("Bip01 L Clavicle", "LeftShoulder"),
    ("Bip01 L UpperArm", "LeftArm"),
    ("Bip01 L Forearm", "LeftForeArm"),
    ("Bip01 L Hand", "LeftHand"),
    ("Bip01 L Finger0", "LeftHandThumb1"),
    ("Bip01 L Finger01", "LeftHandThumb2"),
    ("Bip01 L Finger02", "LeftHandThumb3"),
    ("Bip01 L Finger1", "LeftHandIndex1"),
    ("Bip01 L Finger11", "LeftHandIndex2"),
    ("Bip01 L Finger12", "LeftHandIndex3"),
    ("Bip01 L Finger2", "LeftHandMiddle1"),
    ("Bip01 L Finger21", "LeftHandMiddle2"),
    ("Bip01 L Finger22", "LeftHandMiddle3"),
    ("Bip01 L Finger3", "LeftHandRing1"),
    ("Bip01 L Finger31", "LeftHandRing2"),
    ("Bip01 L Finger32", "LeftHandRing3"),
    ("Bip01 L Finger4", "LeftHandPinky1"),
    ("Bip01 L Finger41", "LeftHandPinky2"),
    ("Bip01 L Finger42", "LeftHandPinky3"),
    ("Bip01 R Clavicle", "RightShoulder"),
    ("Bip01 R UpperArm", "RightArm"),
    ("Bip01 R Forearm", "RightForeArm"),
    ("Bip01 R Hand", "RightHand"),
    ("Bip01 R Finger0", "RightHandThumb1"),
    ("Bip01 R Finger01", "RightHandThumb2"),
    ("Bip01 R Finger02", "RightHandThumb3"),
    ("Bip01 R Finger1", "RightHandIndex1"),
    ("Bip01 R Finger11", "RightHandIndex2"),
    ("Bip01 R Finger12", "RightHandIndex3"),
    ("Bip01 R Finger2", "RightHandMiddle1"),
    ("Bip01 R Finger21", "RightHandMiddle2"),
    ("Bip01 R Finger22", "RightHandMiddle3"),
    ("Bip01 R Finger3", "RightHandRing1"),
    ("Bip01 R Finger31", "RightHandRing2"),
    ("Bip01 R Finger32", "RightHandRing3"),
    ("Bip01 R Finger4", "RightHandPinky1"),
    ("Bip01 R Finger41", "RightHandPinky2"),
    ("Bip01 R Finger42", "RightHandPinky3"),
    ("Bip01 L Thigh", "LeftUpLeg"),
    ("Bip01 L Calf", "LeftLeg"),
    ("Bip01 L Foot", "LeftFoot"),
    ("Bip01 L Toe0", "LeftToeBase"),
    ("Bip01 R Thigh", "RightUpLeg"),
    ("Bip01 R Calf", "RightLeg"),
    ("Bip01 R Foot", "RightFoot"),
    ("Bip01 R Toe0", "RightToeBase"),
];

/// Read the local rest transforms of a GLB node hierarchy.
pub(crate) fn rest_nodes(g: &Glb) -> Vec<RestNode> {
    let ns = g.nodes();
    let mut parent = vec![None; ns.len()];
    for (i, n) in ns.iter().enumerate() {
        for c in n.get("children").and_then(|c| c.as_array()).into_iter().flatten() {
            if let Some(c) = c.as_u64().map(|c| c as usize).filter(|&c| c < ns.len()) {
                parent[c] = Some(i);
            }
        }
    }
    let v3 = |n: &serde_json::Value, k: &str, d: [f32; 3]| -> Vec3 {
        n.get(k).and_then(|a| a.as_array()).filter(|a| a.len() == 3).map(|a| Vec3::new(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32)).unwrap_or(Vec3::from(d))
    };
    ns.iter()
        .enumerate()
        .map(|(i, n)| {
            let r = n
                .get("rotation")
                .and_then(|a| a.as_array())
                .filter(|a| a.len() == 4)
                .map(|a| Quat::from_xyzw(a[0].as_f64().unwrap_or(0.0) as f32, a[1].as_f64().unwrap_or(0.0) as f32, a[2].as_f64().unwrap_or(0.0) as f32, a[3].as_f64().unwrap_or(1.0) as f32).normalize())
                .unwrap_or(Quat::IDENTITY);
            RestNode { name: n.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string(), parent: parent[i], t: v3(n, "translation", [0.0; 3]), r, s: v3(n, "scale", [1.0; 3]) }
        })
        .collect()
}

/// Skeleton in the cooked frame, facing +Z with feet on the ground.
#[derive(Clone, Debug)]
pub struct BipSkeleton {
    /// Per `JOINTS` entry: bind position and rotation of the node it reads
    /// (a missing joint reads its listed parent's), and whether it is present.
    pub pos: Vec<Vec3>,
    pub rot: Vec<Quat>,
    pub present: Vec<bool>,
    /// FK parent (index into `JOINTS`) of each entry; the thighs hang from the pelvis.
    pub parent: Vec<Option<usize>>,
    /// Rest transforms, joint mapping and facing rotation for animation sources.
    pub nodes: Vec<RestNode>,
    pub node_of: Vec<Option<usize>>,
    pub face: Quat,
}

/// Two skeletons that bake to the same table within 1 mm and
/// 0.1 degree a joint (the same joints present, under the same parent nodes;
/// other nodes, a ponytail, do not matter).
pub fn same_bind(a: &BipSkeleton, b: &BipSkeleton) -> bool {
    fn parent(s: &BipSkeleton, k: usize) -> Option<&str> {
        s.node_of[k].and_then(|i| s.nodes[i].parent).map(|p| s.nodes[p].name.as_str())
    }
    (0..JOINTS.len()).all(|k| a.present[k] == b.present[k] && (a.pos[k] - b.pos[k]).length() < 1e-3 && a.rot[k].angle_between(b.rot[k]) < 0.1f32.to_radians() && parent(a, k) == parent(b, k))
}


impl BipSkeleton {
    /// A key equal for skeletons that bake to the same table.
    pub fn key(&self) -> Vec<i32> {
        let mut k = vec![];
        for i in 0..JOINTS.len() {
            k.extend(self.pos[i].to_array().map(|x| (x * 2000.0).round() as i32));
            let q = if self.rot[i].w < 0.0 { -self.rot[i] } else { self.rot[i] };
            k.extend(q.to_array().map(|x| (x * 5000.0).round() as i32));
            k.push(self.present[i] as i32);
        }
        k
    }

    /// Build the target rig from measured bind pivots in engine coordinates.
    pub fn from_bind(pivots: &[[f32; 3]]) -> Result<Self> {
        let n = JOINTS.len();
        ensure!(pivots.len() == n, "expected {n} bind pivots");
        let pos: Vec<_> = pivots.iter().copied().map(Vec3::from).collect();
        ensure!(pos.iter().all(|p| p.is_finite()), "invalid bind pivot");
        ensure!(pos[0].y > 0., "expected a pelvis above ground");
        Ok(Self {
            pos,
            rot: vec![Quat::IDENTITY; n],
            present: vec![true; n],
            parent: JOINT_PARENT.to_vec(),
            nodes: vec![],
            node_of: vec![None; n],
            face: Quat::IDENTITY,
        })
    }

    /// Recover the source rig from an animation clip's local rest transforms.
    pub fn from_motion_nodes(nodes: Vec<RestNode>) -> Result<Self> {
        use crate::pose_pool::{J_HEAD, J_L_FOOT, J_L_THIGH, J_L_UARM, J_R_FOOT, J_R_THIGH, J_R_UARM};

        let order = crate::motion::topo_nodes(&nodes);
        ensure!(order.len() == nodes.len(), "cyclic motion node hierarchy");
        let mut world = vec![Mat4::IDENTITY; nodes.len()];
        for i in order {
            let node = &nodes[i];
            let local = Mat4::from_scale_rotation_translation(node.s, node.r, node.t);
            world[i] = match node.parent {
                Some(parent) => *world.get(parent).ok_or_else(|| anyhow!("invalid motion node parent"))? * local,
                None => local,
            };
            ensure!(world[i].is_finite(), "invalid motion node transform");
        }

        let node_of: Vec<_> = JOINTS.iter().map(|(name, _)| nodes.iter().position(|n| n.name == *name)).collect();
        for j in [0, J_HEAD, J_L_FOOT, J_R_FOOT, J_L_THIGH, J_R_THIGH, J_L_UARM, J_R_UARM] {
            ensure!(node_of[j].is_some(), "motion rig lacks {}", JOINTS[j].0);
        }
        // Use both hips so a splayed foot cannot turn the rig away from +Z.
        let hip = |j: usize| world[node_of[j].unwrap()].w_axis.truncate();
        let forward = (hip(J_L_THIGH) - hip(J_R_THIGH)).cross(Vec3::Y);
        ensure!(forward.length_squared() > 1e-8, "degenerate motion hip axis");
        let face = Quat::from_rotation_arc(forward.normalize(), Vec3::Z);
        let mut pos = vec![Vec3::ZERO; JOINTS.len()];
        let mut rot = vec![Quat::IDENTITY; JOINTS.len()];
        for (j, &node) in node_of.iter().enumerate() {
            if let Some(i) = node {
                let (_, r, t) = world[i].to_scale_rotation_translation();
                pos[j] = face * t;
                rot[j] = (face * r).normalize();
                ensure!(rot[j].is_finite(), "invalid rest rotation for {}", JOINTS[j].0);
            } else {
                let parent = JOINT_PARENT[j].unwrap();
                pos[j] = pos[parent];
                rot[j] = rot[parent];
            }
        }
        ensure!(pos[0].y > 0., "expected a motion pelvis above ground");
        let present = node_of.iter().map(Option::is_some).collect();
        Ok(Self { pos, rot, present, parent: JOINT_PARENT.to_vec(), nodes, node_of, face })
    }
}

/// What one stretch of a table is sampled from, in table order.
pub enum BakeSrc<'a> {
    /// A Bip01 clip on the source rig's nodes: a `motion::ROLES` loop,
    /// `frames` stored (closed), its `edit` applied (`layer`: the edit's other
    /// take, `Role::layer`, for this skeleton).
    Clip { clip: &'a RbClip, role: &'a Role, frames: u32, layer: Option<&'a RbClip> },
    /// Vehicle entry and seated poses.
    Vehicle { standing: &'a RbClip, seated: &'a RbClip },
    /// A 100STYLE gait cycle, retargeted (`WALK_FRAMES + 1` stored, closed).
    Style { cycle: &'a StyleCycle },
    /// (`--npc-hero-gait`) A HOLD 120 Hz Vicon NPC gait cycle (`WALK_FRAMES + 1` stored, closed).
    HoldCycle { cycle: &'a crate::npc_gait::HoldNpcCycle },
}

/// A baked table and, per stretch, its lift and (walks) the
/// stride its planted foot covers in a cycle with the median slide left.
pub struct Baked {
    pub rows: Vec<[f32; 4]>,
    pub lifts: Vec<f32>,
    pub strides: Vec<Option<(f32, f32)>>,
    /// (`steady_head`) per stretch: its mean nod before and after, degrees.
    pub nods: Vec<Option<(f32, f32)>>,
}

pub(crate) type Pose = (Vec<Vec3>, Vec<Quat>);

/// The pose of the `JOINTS` from the source rig's node
/// rotations (the root at rest, the pelvis at `pelvis_t`), in the cooked frame.
fn pose_of_nodes(sk: &BipSkeleton, order: &[usize], r: &[Quat], pelvis: usize, pelvis_t: Vec3) -> Pose {
    let nodes = &sk.nodes;
    let mut world = vec![Mat4::IDENTITY; nodes.len()];
    for &i in order {
        let nd = &nodes[i];
        let t = if i == pelvis { pelvis_t } else { nd.t };
        let m = Mat4::from_scale_rotation_translation(nd.s, r[i], t);
        world[i] = match nd.parent {
            Some(p) => world[p] * m,
            None => m,
        };
    }
    let n = JOINTS.len();
    let mut p = vec![Vec3::ZERO; n];
    let mut q = vec![Quat::IDENTITY; n];
    for k in topo(n, |i| sk.parent[i]) {
        match sk.node_of[k] {
            Some(i) => {
                let (_s, rr, t) = world[i].to_scale_rotation_translation();
                p[k] = sk.face * t;
                q[k] = (sk.face * rr).normalize();
            }
            None => {
                let par = sk.parent[k].unwrap_or(0);
                p[k] = p[par];
                q[k] = q[par] * (sk.rot[par].inverse() * sk.rot[k]);
            }
        }
    }
    (p, q)
}

/// A Bip01 clip's `role` loop on this source rig's nodes,
/// `frames` stored (the last a copy of the first).
fn clip_frames(sk: &BipSkeleton, c: &RbClip, role: &Role, frames: u32) -> Result<Vec<Pose>> {
    let index: HashMap<&str, usize> = sk.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let order = crate::motion::topo_nodes(&sk.nodes);
    let pelvis = sk.node_of[0].ok_or_else(|| anyhow!("no pelvis node"))?;
    let mut root = pelvis;
    while let Some(p) = sk.nodes[root].parent {
        root = p;
    }
    let ratio = if c.root_y > 0.1 && root != pelvis { sk.nodes[root].t.y / c.root_y } else { 1.0 };
    if c.clip.duration < c.start + crate::motion::role_needs_s(role, &c.id) - 1e-3 {
        bail!("{} lasts {:.1} s, the {} window needs {:.1} s", c.id, c.clip.duration, role.name, c.start + crate::motion::role_needs_s(role, &c.id));
    }
    let looped = frames.saturating_sub(1).max(1);
    let mut out = Vec::with_capacity(frames as usize);
    for k in 0..looped {
        let u = k as f32 / looped as f32 * role.seconds;
        let (r, pt) = crate::motion::rb_loop_local(c, &sk.nodes, &index, role, u, pelvis, ratio);
        out.push(pose_of_nodes(sk, &order, &r, pelvis, pt));
    }
    out.push(out[0].clone());
    Ok(out)
}

/// One instant of a Bip01 clip on this source nodes, `t` seconds after the take's start.
fn clip_pose_at(sk: &BipSkeleton, c: &RbClip, t: f32) -> Result<Pose> {
    let index: HashMap<&str, usize> = sk.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let order = crate::motion::topo_nodes(&sk.nodes);
    let pelvis = sk.node_of[0].ok_or_else(|| anyhow!("no pelvis node"))?;
    let mut root = pelvis;
    while let Some(p) = sk.nodes[root].parent {
        root = p;
    }
    let ratio = if c.root_y > 0.1 && root != pelvis { sk.nodes[root].t.y / c.root_y } else { 1.0 };
    if c.clip.duration < c.start + t {
        bail!("{} lasts {:.1} s, an edit reads it at {:.1} s", c.id, c.clip.duration, c.start + t);
    }
    let (r, pt) = crate::motion::rb_local(c, &sk.nodes, &index, c.start + t, pelvis, ratio);
    Ok(pose_of_nodes(sk, &order, &r, pelvis, pt))
}

/// The fingers' rotations relative to their parent joint in
/// the first frame of a clip loop (the relaxed hand the walks take).
pub fn relaxed_hands(sk: &BipSkeleton, c: &RbClip, role: &Role) -> Result<Vec<Quat>> {
    let (_, r) = clip_frames(sk, c, role, 2)?.swap_remove(0);
    Ok((0..JOINTS.len()).map(|k| sk.parent[k].map(|p| (r[p].inverse() * r[k]).normalize()).unwrap_or(Quat::IDENTITY)).collect())
}

fn is_finger(k: usize) -> bool {
    JOINTS[k].0.contains("Finger")
}

/// a 100STYLE gait cycle retargeted onto this skeleton
/// (world rotation changes from the source T-pose on the lined-up limbs).
fn style_frames_opts(sk: &BipSkeleton, c: &StyleCycle, relaxed: Option<&[Quat]>, realistic_gait: bool) -> Result<Vec<Pose>> {
    let n = JOINTS.len();
    let sidx: HashMap<&str, usize> = c.nodes.iter().enumerate().map(|(i, nd)| (nd.name.as_str(), i)).collect();
    let sorder = crate::motion::topo_nodes(&c.nodes);
    let rest_r: Vec<Quat> = c.nodes.iter().map(|nd| nd.r).collect();
    let hips = *sidx.get("Hips").ok_or_else(|| anyhow!("{}: no Hips", c.name))?;
    let (rest_p, rest_w) = {
        let mut wp = vec![Vec3::ZERO; c.nodes.len()];
        let mut wr = vec![Quat::IDENTITY; c.nodes.len()];
        for &i in &sorder {
            let nd = &c.nodes[i];
            match nd.parent {
                Some(p) => {
                    wp[i] = wp[p] + wr[p] * (nd.t * c.nodes[p].s);
                    wr[i] = wr[p] * rest_r[i];
                }
                None => {
                    wp[i] = Vec3::new(0.0, nd.t.y, 0.0);
                    wr[i] = rest_r[i];
                }
            }
        }
        (wp, wr)
    };
    // Per joint: the source joint it follows (0 none), whether it keeps the posture, its line-up.
    let mut map: Vec<Option<usize>> = vec![None; n];
    let mut posture = vec![false; n];
    let mut align = vec![Quat::IDENTITY; n];
    let order = topo(n, |i| sk.parent[i]);
    let jidx = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    for (bip, src, child) in crate::motion::STYLE_MAP {
        let k = jidx(bip).ok_or_else(|| anyhow!("no joint {bip}"))?;
        let s = *sidx.get(src).ok_or_else(|| anyhow!("{}: no source joint {src}", c.name))?;
        map[k] = Some(s);
        // (`--people-gait`) Keep feet in posture mode so the target rig's flat bind
        // shoes are not tilted upward (+8.9 deg) or twisted asymmetrically by
        // aligning the target rig's splayed Foot->Toe0 vector to 100STYLE's rest foot.
        if child.is_empty() || (realistic_gait && bip.ends_with("Foot")) {
            posture[k] = true;
            continue;
        }
        let sc = *sidx.get(child).ok_or_else(|| anyhow!("{}: no source joint {child}", c.name))?;
        // The Bip01 bone's direction: to its own child joint (the hand: to the middle finger).
        let bip_child = match bip {
            b if b.ends_with("Clavicle") => b.replace("Clavicle", "UpperArm"),
            b if b.ends_with("UpperArm") => b.replace("UpperArm", "Forearm"),
            b if b.ends_with("Forearm") => b.replace("Forearm", "Hand"),
            b if b.ends_with("Hand") => b.replace("Hand", "Finger2"),
            b if b.ends_with("Thigh") => b.replace("Thigh", "Calf"),
            b if b.ends_with("Calf") => b.replace("Calf", "Foot"),
            b if b.ends_with("Foot") => b.replace("Foot", "Toe0"),
            b => b.to_string(),
        };
        let kc = jidx(&bip_child);
        let db = kc.filter(|&kc| sk.present[kc] && sk.present[k]).map(|kc| (sk.pos[kc] - sk.pos[k]).normalize_or_zero()).unwrap_or(Vec3::ZERO);
        let ds = (rest_p[sc] - rest_p[s]).normalize_or_zero();
        align[k] = if db.length_squared() > 0.5 && ds.length_squared() > 0.5 { Quat::from_rotation_arc(db, ds) } else { Quat::IDENTITY };
    }
    for (bip, src) in crate::motion::STYLE_TOES {
        let k = jidx(bip).ok_or_else(|| anyhow!("no joint {bip}"))?;
        map[k] = Some(*sidx.get(src).ok_or_else(|| anyhow!("{}: no source joint {src}", c.name))?);
        if realistic_gait {
            posture[k] = true;
        } else {
            align[k] = sk.parent[k].map(|p| align[p]).unwrap_or(Quat::IDENTITY);
        }
    }
    let hip_scale = sk.pos[0].y / rest_p[hips].y.max(0.1);
    let mut out = Vec::with_capacity(c.frames.len());
    for (lr, off) in &c.frames {
        let (_, wr) = fk_src(&c.nodes, &sorder, lr);
        let hip_delta = Vec3::new(off.x, off.y - rest_p[hips].y, off.z) * hip_scale;
        let mut p = vec![Vec3::ZERO; n];
        let mut r = vec![Quat::IDENTITY; n];
        for &k in &order {
            r[k] = match (map[k], sk.parent[k]) {
                (Some(s), _) if sk.present[k] => {
                    let delta = wr[s] * rest_w[s].inverse();
                    if posture[k] { delta * sk.rot[k] } else { delta * align[k] * sk.rot[k] }
                }
                (_, Some(q)) => {
                    let rel = match relaxed {
                        Some(rel) if is_finger(k) && sk.present[k] => rel[k],
                        _ => sk.rot[q].inverse() * sk.rot[k],
                    };
                    r[q] * rel
                }
                _ => sk.rot[k],
            };
            p[k] = match sk.parent[k] {
                None => sk.pos[k] + hip_delta,
                Some(q) => p[q] + r[q] * (sk.rot[q].inverse() * (sk.pos[k] - sk.pos[q])),
            };
        }
        out.push((p, r));
    }
    if c.name == "Followed" && out.len() >= 2 {
        // A glance over the shoulder retains the captured heading. Its
        // deep head roll otherwise turns that glance into a look at the
        // ground on the upright target bind.
        let head = crate::pose_pool::J_HEAD;
        let subtree = subtree(sk, head);
        let local = |r: &[Quat]| {
            let rotation = r[head] * sk.rot[head].inverse();
            let forward = rotation * Vec3::Z;
            let heading = Quat::from_rotation_y(forward.x.atan2(forward.z));
            (heading, heading.inverse() * rotation)
        };
        let reference = local(&out[0].1).1;
        let mean = out[..out.len() - 1].iter().fold(Vec4::ZERO, |sum, (_, r)| {
            let (_, q) = local(r);
            sum + Vec4::from(if q.dot(reference) < 0. { -q } else { q })
        });
        let fix = Quat::from_vec4(mean).normalize().inverse();
        for (p, r) in &mut out {
            let (heading, _) = local(r);
            rotate_subtree(&subtree, p, r, heading * fix * heading.inverse());
        }
    }
    if c.kind.is_sloped() || c.kind.is_carry() {
        straighten_heading(&mut out, &c.name);
        scale_stride(sk, &mut out, c.stride_scale);
        ground_stance_feet(sk, &mut out, crate::motion::GaitKind::Walk);
        if c.kind.is_sloped() {
            let lift0 = lift_of(sk, &out);
            for (p, _) in &mut out {
                for q in p.iter_mut() {
                    q.y += lift0;
                }
            }
            apply_slope_or_stair_gait(sk, &mut out, c.kind);
        } else {
            apply_carry_arm_pose(sk, &mut out, c.kind);
        }
    } else if realistic_gait {
        straighten_heading(&mut out, &c.name);
        polish_gait(sk, &mut out, c);
        scale_stride(sk, &mut out, c.stride_scale);
        if c.run_warp > 1e-3 {
            time_warp_cycle(sk, &mut out, c.run_warp);
        }
        ground_stance_feet(sk, &mut out, c.kind);
    } else {
        scale_stride(sk, &mut out, c.stride_scale);
    }
    Ok(out)
}

/// Every joint at or under `top` in `sk`'s hierarchy.
fn subtree(sk: &BipSkeleton, top: usize) -> Vec<usize> {
    (0..JOINTS.len())
        .filter(|&k| {
            let mut j = Some(k);
            let mut guard = 0;
            while let Some(x) = j {
                if x == top {
                    return true;
                }
                j = sk.parent[x];
                guard += 1;
                if guard > JOINTS.len() {
                    break;
                }
            }
            false
        })
        .collect()
}

/// Rotate `sub` (starting with its pivot joint `sub[0]`) rigidly by world rotation `q`.
fn rotate_subtree(sub: &[usize], p: &mut [Vec3], r: &mut [Quat], q: Quat) {
    if sub.is_empty() {
        return;
    }
    let c = p[sub[0]];
    for &k in sub {
        p[k] = c + q * (p[k] - c);
        r[k] = (q * r[k]).normalize();
    }
}

/// Solve two-bone leg IK (hip -> knee -> ankle, keeping knee in its existing
/// bend plane and carrying toe rigidly with ankle) for both legs.
fn solve_legs_ik(p: &mut [Vec3], r: &mut [Quat], legs: &[[usize; 4]], lens: &[(f32, f32)], targets: &[Vec3], max_drop: f32) {
    let mut drop = 0f32;
    for ((l, t), (l1, l2)) in legs.iter().zip(targets).zip(lens) {
        let reach = 0.995 * (l1 + l2);
        let hip = p[l[0]];
        let h2 = (t.x - hip.x).powi(2) + (t.z - hip.z).powi(2);
        if h2 < reach * reach {
            drop = drop.max(hip.y - t.y - (reach * reach - h2).sqrt());
        }
    }
    drop = drop.min(max_drop);
    if drop > 0.0 {
        for q in p.iter_mut() {
            q.y -= drop;
        }
    }
    for ((l, t), (l1, l2)) in legs.iter().zip(targets).zip(lens) {
        let (hip, knee, ankle, toe) = (p[l[0]], p[l[1]], p[l[2]], p[l[3]]);
        let d = *t - hip;
        let dist = d.length().clamp((l1 - l2).abs() + 1e-3, 0.999 * (l1 + l2));
        let dn = d.normalize_or(Vec3::NEG_Y);
        let bend = (knee - hip) - dn * (knee - hip).dot(dn);
        let pole = if bend.length_squared() > 1e-8 { bend.normalize() } else { Vec3::Z };
        let ca = ((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)).clamp(-1.0, 1.0);
        let knee2 = hip + dn * (l1 * ca) + pole * (l1 * (1.0 - ca * ca).max(0.0).sqrt());
        let ankle2 = hip + dn * dist;
        let dthigh = Quat::from_rotation_arc((knee - hip).normalize_or(Vec3::NEG_Y), (knee2 - hip).normalize_or(Vec3::NEG_Y));
        let calf_dir = dthigh * (ankle - knee).normalize_or(Vec3::NEG_Y);
        let dcalf = Quat::from_rotation_arc(calf_dir, (ankle2 - knee2).normalize_or(Vec3::NEG_Y));
        r[l[0]] = (dthigh * r[l[0]]).normalize();
        r[l[1]] = (dcalf * dthigh * r[l[1]]).normalize();
        p[l[1]] = knee2;
        p[l[2]] = ankle2;
        p[l[3]] = ankle2 + (toe - ankle);
    }
}

/// Remove residual constant pelvis-yaw skew from straight cycles so the
/// character faces and travels cleanly along `+Z`.
fn straighten_heading(frames: &mut [Pose], style_name: &str) {
    if frames.len() < 3 || matches!(style_name, "CrowdAvoidance" | "Followed") {
        return;
    }
    let Some(lt) = JOINTS.iter().position(|(x, _)| *x == "Bip01 L Thigh") else { return };
    let Some(rt) = JOINTS.iter().position(|(x, _)| *x == "Bip01 R Thigh") else { return };
    let n = frames.len() - 1;
    let mut sx = 0.0f32;
    let mut sz = 0.0f32;
    for (p, _) in &frames[..n] {
        let lat = p[lt] - p[rt];
        let fwd = Vec3::new(lat.x, 0.0, lat.z).normalize_or_zero().cross(Vec3::Y);
        sx += fwd.x;
        sz += fwd.z;
    }
    let mean_yaw = sx.atan2(sz);
    if !mean_yaw.is_finite() || mean_yaw.abs() < 0.5f32.to_radians() {
        return;
    }
    let fix = Quat::from_rotation_y(-mean_yaw.clamp(-25f32.to_radians(), 25f32.to_radians()));
    for (p, r) in frames.iter_mut() {
        let pivot = Vec3::new(p[0].x, 0.0, p[0].z);
        for q in p.iter_mut() {
            *q = pivot + fix * (*q - pivot);
        }
        for q in r.iter_mut() {
            *q = (fix * *q).normalize();
        }
    }
}

/// Biomechanical gait polish grounded in Perry/Whittle walking and Novacheck
/// running kinematics:
/// - Restores natural relaxed elbow bend (`~14..34 deg`), contralateral arm
///   swing (`~28..32 deg` arc), and subtle thoracic counter-rotation on
///   ordinary walks (`Neutral`, lightly on `Proud`) captured slow in a studio;
///   arm-constrained styles (pockets, folded, behind-back, phone) are untouched.
/// - Enhances trunk lean, aerial buoyancy, swing knee fold, and arm drive on
///   `Run` and `Sprint` cycles (and synthesizes full running/crouch posture
///   when an older asset copy falls back from a walk cycle).
fn polish_gait(sk: &BipSkeleton, frames: &mut [Pose], c: &StyleCycle) {
    let n = frames.len().saturating_sub(1);
    if n < 8 {
        return;
    }
    let jid = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let (Some(lf), Some(rf)) = (jid("Bip01 L Foot"), jid("Bip01 R Foot")) else { return };
    let (Some(lt), Some(rt)) = (jid("Bip01 L Thigh"), jid("Bip01 R Thigh")) else { return };
    let (Some(lc), Some(rc)) = (jid("Bip01 L Calf"), jid("Bip01 R Calf")) else { return };
    let (Some(lu), Some(le), Some(lh)) = (jid("Bip01 L UpperArm"), jid("Bip01 L Forearm"), jid("Bip01 L Hand")) else { return };
    let (Some(ru), Some(re), Some(rh)) = (jid("Bip01 R UpperArm"), jid("Bip01 R Forearm"), jid("Bip01 R Hand")) else { return };
    let (Some(sp0), Some(sp1), Some(sp2), Some(neck)) = (jid("Bip01 Spine"), jid("Bip01 Spine1"), jid("Bip01 Spine2"), jid("Bip01 Neck")) else { return };

    // Anchor contralateral phase to actual peak left-foot-ahead frame.
    let k_lmax = (0..n)
        .max_by(|&a, &b| (frames[a].0[lf].z - frames[a].0[rf].z).total_cmp(&(frames[b].0[lf].z - frames[b].0[rf].z)))
        .unwrap_or(0);
    // Mid-stance anchor for vertical bounce & flight buoyancy (lowest left foot).
    let k_lmid = (0..n)
        .min_by(|&a, &b| frames[a].0[lf].y.total_cmp(&frames[b].0[lf].y))
        .unwrap_or(0);

    let sub_sp0 = subtree(sk, sp0);
    let sub_sp1 = subtree(sk, sp1);
    let sub_sp2 = subtree(sk, sp2);
    let sub_neck = subtree(sk, neck);
    let sub_lu = subtree(sk, lu);
    let sub_le = subtree(sk, le);
    let sub_ru = subtree(sk, ru);
    let sub_re = subtree(sk, re);
    let sub_lc = subtree(sk, lc);
    let sub_rc = subtree(sk, rc);

    let apply_arm = |p: &mut [Vec3], r: &mut [Quat], is_left: bool, contra: f32, swing_deg: f32, target_elbow_deg: f32, inward_deg: f32| {
        let (u, e, h, sub_u, sub_e) = if is_left { (lu, le, lh, &sub_lu, &sub_le) } else { (ru, re, rh, &sub_ru, &sub_re) };
        if swing_deg.abs() > 1e-3 {
            // Negative X rotation swings a hanging arm forward (+Z).
            rotate_subtree(sub_u, p, r, Quat::from_rotation_x(-(contra * swing_deg).to_radians()));
        }
        if target_elbow_deg > 0.0 {
            let ud = (p[e] - p[u]).normalize_or(Vec3::NEG_Y);
            let fd = (p[h] - p[e]).normalize_or(Vec3::NEG_Y);
            let cur_deg = ud.angle_between(fd).to_degrees();
            let add_deg = (target_elbow_deg - cur_deg).max(0.0);
            if add_deg > 0.25 {
                rotate_subtree(sub_e, p, r, Quat::from_axis_angle(Vec3::NEG_X, add_deg.to_radians()));
            }
            if inward_deg > 0.1 {
                let sign = if is_left { -1.0 } else { 1.0 };
                let ang = sign * (inward_deg * (0.4 + 0.6 * (0.5 + 0.5 * contra))).to_radians();
                rotate_subtree(sub_e, p, r, Quat::from_rotation_y(ang));
            }
        }
    };

    match c.kind {
        crate::motion::GaitKind::Walk => {
            if c.name == "Rushed" {
                // Keep Rushed_FW's own vigorous arm swing, only preventing elbow hyper-straightening on backswing.
                for k in 0..n {
                    let (p, r) = &mut frames[k];
                    apply_arm(p, r, true, 0.0, 0.0, 14.0, 0.0);
                    apply_arm(p, r, false, 0.0, 0.0, 14.0, 0.0);
                }
                frames[n] = frames[0].clone();
                return;
            }
            let strength = match c.name.as_str() {
                "Neutral" => 1.0f32,
                "Proud" => 0.35f32,
                _ => 0.0f32,
            };
            if strength <= 0.0 {
                return;
            }
            for k in 0..n {
                let phi = std::f32::consts::TAU * (k as f32 - k_lmax as f32) / n as f32;
                let c_l = -phi.cos();
                let c_r = phi.cos();
                let (p, r) = &mut frames[k];
                // Subtle thoracic counter-rotation (right shoulder forward on left heel strike),
                // counter-rotated at the neck so gaze stays straight ahead.
                let twist = (-2.4 * strength * phi.cos()).to_radians();
                rotate_subtree(&sub_sp1, p, r, Quat::from_rotation_y(twist * 0.4));
                rotate_subtree(&sub_sp2, p, r, Quat::from_rotation_y(twist * 0.6));
                rotate_subtree(&sub_neck, p, r, Quat::from_rotation_y(-twist));
                // Natural relaxed elbow flex (14..34 deg) + subtle everyday arm swing.
                apply_arm(p, r, true, c_l, 6.5 * strength, 24.0 + 10.0 * c_l, 5.0 * strength);
                apply_arm(p, r, false, c_r, 6.5 * strength, 24.0 + 10.0 * c_r, 5.0 * strength);
            }
        }
        crate::motion::GaitKind::Jog | crate::motion::GaitKind::Run | crate::motion::GaitKind::Sprint => {
            let synthetic = c.speed < 1.35;
            let (lean_deg, arm_boost_deg, elbow_floor_deg, knee_fold_deg, flight_lift_m, rev_bob_m): (f32, f32, f32, f32, f32, f32) = match (c.kind, synthetic) {
                (crate::motion::GaitKind::Jog, false) => (1.0, 0.0, 75.0, 4.0, 0.008, 0.0),
                (crate::motion::GaitKind::Run, false) => (3.5, 5.0, 88.0, 11.0, 0.018, 0.0),
                (_, false) => (6.5, 11.0, 94.0, 18.0, 0.032, 0.0),
                (crate::motion::GaitKind::Jog, true) => (7.0, 20.0, 88.0, 26.0, 0.020, 0.035),
                (crate::motion::GaitKind::Run, true) => (10.5, 28.0, 94.0, 38.0, 0.035, 0.045),
                (_, true) => (14.0, 34.0, 98.0, 46.0, 0.048, 0.052),
            };
            let lift0 = lift_of(sk, frames);
            for k in 0..n {
                let phi = std::f32::consts::TAU * (k as f32 - k_lmax as f32) / n as f32;
                let psi = 2.0 * std::f32::consts::TAU * (k as f32 - k_lmid as f32) / n as f32;
                let c_l = -phi.cos();
                let c_r = phi.cos();
                let (p, r) = &mut frames[k];
                // Mid-flight buoyancy (0 at midstance, peak at mid-flight) + reversed bounce for fallback.
                let dy = flight_lift_m * 0.5 * (1.0 - psi.cos()) - rev_bob_m * psi.cos();
                if dy.abs() > 1e-4 {
                    for q in p.iter_mut() {
                        q.y += dy;
                    }
                }
                // Forward athletic trunk lean (positive X rotation pitches +Y toward +Z).
                if lean_deg > 0.1 {
                    let q_lean = Quat::from_rotation_x((lean_deg * 0.5).to_radians());
                    rotate_subtree(&sub_sp0, p, r, q_lean);
                    rotate_subtree(&sub_sp1, p, r, q_lean);
                }
                // Athletic arm drive & bent elbows (~90-100 deg).
                apply_arm(p, r, true, c_l, arm_boost_deg, elbow_floor_deg + 8.0 * c_l, 8.0);
                apply_arm(p, r, false, c_r, arm_boost_deg, elbow_floor_deg + 8.0 * c_r, 8.0);
                // Swing-phase heel recovery knee fold (only when foot is clear of the ground & behind/under hip).
                for (hip, ankle, sub_c) in [(lt, lf, &sub_lc), (rt, rf, &sub_rc)] {
                    let clear = (p[ankle].y + lift0 - sk.pos[ankle].y).max(0.0);
                    let swing_w = ((clear - 0.045) / 0.14).clamp(0.0, 1.0);
                    let rear_w = (0.55 - (p[ankle].z - p[hip].z) / 0.45).clamp(0.0, 1.0);
                    let fold = knee_fold_deg * swing_w * rear_w;
                    if fold > 0.5 {
                        rotate_subtree(sub_c, p, r, Quat::from_rotation_x(fold.to_radians()));
                    }
                }
            }
        }
        crate::motion::GaitKind::Crouch => {
            // Genuine Crouched_FW already lowers the pelvis > 12 cm; only synthesize
            // crouch posture if an older asset copy fell back from a standing walk.
            let mean_drop = sk.pos[0].y - frames[..n].iter().map(|(p, _)| p[0].y).sum::<f32>() / n as f32;
            if mean_drop < 0.12 {
                let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b).unwrap();
                let legs = [
                    [id("Bip01 L Thigh"), id("Bip01 L Calf"), id("Bip01 L Foot"), id("Bip01 L Toe0")],
                    [id("Bip01 R Thigh"), id("Bip01 R Calf"), id("Bip01 R Foot"), id("Bip01 R Toe0")],
                ];
                let lens: Vec<(f32, f32)> = legs.iter().map(|l| ((sk.pos[l[1]] - sk.pos[l[0]]).length(), (sk.pos[l[2]] - sk.pos[l[1]]).length())).collect();
                for k in 0..n {
                    let (p, r) = &mut frames[k];
                    let targets = [p[legs[0][2]], p[legs[1][2]]];
                    for q in p.iter_mut() {
                        q.y -= 0.22;
                    }
                    let q_lean = Quat::from_rotation_x(9.0f32.to_radians());
                    rotate_subtree(&sub_sp0, p, r, q_lean);
                    rotate_subtree(&sub_sp1, p, r, q_lean);
                    solve_legs_ik(p, r, &legs, &lens, &targets, 0.0);
                }
            }
        }
        crate::motion::GaitKind::UphillWalk
        | crate::motion::GaitKind::DownhillWalk
        | crate::motion::GaitKind::StairClimb
        | crate::motion::GaitKind::StairDescend
        | crate::motion::GaitKind::CarryBag
        | crate::motion::GaitKind::CarryCoffee => return,
    }
    frames[n] = frames[0].clone();
}

/// (`--no-corridor-life`) Bake slope- or stair-adapted posture and 2-bone leg IK
/// onto a flat-grounded walk cycle so feet land cleanly on `y(z) = (z - z0) * grade`
/// with zero floating or sinking on steep SF hills (`±20%`) and stairs (`±38%`).
fn apply_slope_or_stair_gait(sk: &BipSkeleton, frames: &mut [Pose], kind: crate::motion::GaitKind) {
    let n = frames.len().saturating_sub(1);
    if n < 8 {
        return;
    }
    let jid = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let (Some(lt), Some(lc), Some(lf), Some(lt0)) = (jid("Bip01 L Thigh"), jid("Bip01 L Calf"), jid("Bip01 L Foot"), jid("Bip01 L Toe0")) else { return };
    let (Some(rt), Some(rc), Some(rf), Some(rt0)) = (jid("Bip01 R Thigh"), jid("Bip01 R Calf"), jid("Bip01 R Foot"), jid("Bip01 R Toe0")) else { return };
    let (Some(sp0), Some(sp1), Some(neck)) = (jid("Bip01 Spine"), jid("Bip01 Spine1"), jid("Bip01 Neck")) else { return };
    let (Some(lu), Some(le), Some(lh)) = (jid("Bip01 L UpperArm"), jid("Bip01 L Forearm"), jid("Bip01 L Hand")) else { return };
    let (Some(ru), Some(re), Some(rh)) = (jid("Bip01 R UpperArm"), jid("Bip01 R Forearm"), jid("Bip01 R Hand")) else { return };

    let grade = kind.slope_grade();
    let is_stair = kind.is_stair();
    let legs = [[lt, lc, lf, lt0], [rt, rc, rf, rt0]];
    let lens: Vec<(f32, f32)> = legs
        .iter()
        .map(|l| ((sk.pos[l[1]] - sk.pos[l[0]]).length(), (sk.pos[l[2]] - sk.pos[l[1]]).length()))
        .collect();

    // Neutral Z pivot where the ground/stair datum passes through local y = 0.
    let z_center = frames[..n].iter().map(|(p, _)| 0.5 * (p[lf].z + p[rf].z)).sum::<f32>() / n as f32;
    let k_lmax = (0..n)
        .max_by(|&a, &b| (frames[a].0[lf].z - frames[a].0[rf].z).total_cmp(&(frames[b].0[lf].z - frames[b].0[rf].z)))
        .unwrap_or(0);

    let sub_sp0 = subtree(sk, sp0);
    let sub_sp1 = subtree(sk, sp1);
    let sub_neck = subtree(sk, neck);
    let sub_lu = subtree(sk, lu);
    let sub_le = subtree(sk, le);
    let sub_ru = subtree(sk, ru);
    let sub_re = subtree(sk, re);
    let sub_lf = subtree(sk, lf);
    let sub_rf = subtree(sk, rf);

    let (lean_deg, neck_deg, arm_swing_deg, elbow_deg, base_drop_m): (f32, f32, f32, f32, f32) = match kind {
        crate::motion::GaitKind::UphillWalk => (9.5, -7.5, 7.0, 32.0, 0.022),
        crate::motion::GaitKind::DownhillWalk => (-4.5, 8.0, 4.0, 26.0, 0.024),
        crate::motion::GaitKind::StairClimb => (13.0, -5.5, 6.0, 40.0, 0.052),
        crate::motion::GaitKind::StairDescend => (-3.5, 15.0, 3.5, 32.0, 0.056),
        _ => return,
    };

    for k in 0..n {
        let phi = std::f32::consts::TAU * (k as f32 - k_lmax as f32) / n as f32;
        let c_l = -phi.cos();
        let c_r = phi.cos();
        let (p, r) = &mut frames[k];

        // Compute world-height foot targets BEFORE dropping pelvis so soles stay locked to y(z) = (z - z0) * grade.
        let mut clears = [0.0f32; 2];
        let mut targets = [Vec3::ZERO; 2];
        for (li, l) in legs.iter().enumerate() {
            let ankle = l[2];
            let a = p[ankle];
            let clear = (a.y - sk.pos[ankle].y).max(0.0);
            clears[li] = clear;
            let y_slope = (a.z - z_center) * grade;
            let stair_lift = if is_stair {
                // Lift the swinging foot cleanly over the riser nose during mid-swing while
                // keeping rear push-off and front landing feet firmly planted on their treads.
                let swing_w = ((clear - 0.014) / 0.045).clamp(0.0, 1.0);
                let z_peak = if grade > 0.0 { z_center + 0.04 } else { z_center };
                let mid_w = (1.0 - ((a.z - z_peak) / 0.20).abs()).clamp(0.0, 1.0);
                let amp = if grade > 0.0 { 0.135 } else { 0.085 };
                swing_w * mid_w * amp
            } else {
                0.0
            };
            targets[li] = Vec3::new(a.x, a.y + y_slope + stair_lift, a.z);
        }

        // Gentle pelvis drop gives knee-bend headroom on steep hills & stairs.
        for q in p.iter_mut() {
            q.y -= base_drop_m;
        }

        // Physiological slope/stair torso pitch + counter-balanced neck gaze.
        rotate_subtree(&sub_sp0, p, r, Quat::from_rotation_x((lean_deg * 0.45).to_radians()));
        rotate_subtree(&sub_sp1, p, r, Quat::from_rotation_x((lean_deg * 0.55).to_radians()));
        rotate_subtree(&sub_neck, p, r, Quat::from_rotation_x(neck_deg.to_radians()));

        // Natural balancing arm swing and elbow bend.
        for (is_left, contra) in [(true, c_l), (false, c_r)] {
            let (u, e, h, sub_u, sub_e) = if is_left { (lu, le, lh, &sub_lu, &sub_le) } else { (ru, re, rh, &sub_ru, &sub_re) };
            rotate_subtree(sub_u, p, r, Quat::from_rotation_x(-(contra * arm_swing_deg).to_radians()));
            let ud = (p[e] - p[u]).normalize_or(Vec3::NEG_Y);
            let fd = (p[h] - p[e]).normalize_or(Vec3::NEG_Y);
            let add_deg = ((elbow_deg + 8.0 * contra) - ud.angle_between(fd).to_degrees()).max(0.0);
            if add_deg > 0.25 {
                rotate_subtree(sub_e, p, r, Quat::from_axis_angle(Vec3::NEG_X, add_deg.to_radians()));
            }
        }

        solve_legs_ik(p, r, &legs, &lens, &targets, 0.22);

        // On paved hills (not horizontal stair treads), pitch planted shoes softly to hug the grade.
        if !is_stair {
            let slope_rad = grade.atan();
            for (li, sub_f) in [(&sub_lf), (&sub_rf)].into_iter().enumerate() {
                let stance_w = (1.0 - (clears[li] / 0.035).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                if stance_w > 0.05 {
                    rotate_subtree(sub_f, p, r, Quat::from_rotation_x(-slope_rad * 0.55 * stance_w));
                }
            }
        }
    }
    frames[n] = frames[0].clone();
}

/// (`--no-corridor-life`) Bake an ergonomic right-arm carry pose (`CarryBag` for
/// briefcase/grocery bag beside the hip; `CarryCoffee` for an upright takeout
/// coffee cup cradled ahead of the torso) with natural left-arm counterbalance.
fn apply_carry_arm_pose(sk: &BipSkeleton, frames: &mut [Pose], kind: crate::motion::GaitKind) {
    use crate::pose_edit::{Side, curl, orient_hand, reach, straighten};
    let n = frames.len().saturating_sub(1);
    if n < 8 {
        return;
    }
    let jid = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let (Some(lf), Some(rf)) = (jid("Bip01 L Foot"), jid("Bip01 R Foot")) else { return };
    let (Some(lu), Some(le), Some(lh)) = (jid("Bip01 L UpperArm"), jid("Bip01 L Forearm"), jid("Bip01 L Hand")) else { return };
    let (ru, re, rh) = (Side::Right.j("UpperArm"), Side::Right.j("Forearm"), Side::Right.j("Hand"));
    let l1 = (sk.pos[re] - sk.pos[ru]).length().max(0.20);
    let l2 = (sk.pos[rh] - sk.pos[re]).length().max(0.18);
    let sub_lu = subtree(sk, lu);
    let sub_le = subtree(sk, le);
    let k_lmax = (0..n)
        .max_by(|&a, &b| (frames[a].0[lf].z - frames[a].0[rf].z).total_cmp(&(frames[b].0[lf].z - frames[b].0[rf].z)))
        .unwrap_or(0);

    for k in 0..n {
        let phi = std::f32::consts::TAU * (k as f32 - k_lmax as f32) / n as f32;
        let c_l = -phi.cos();
        let (p, r) = &mut frames[k];
        // Natural left-arm counterbalance swing.
        rotate_subtree(&sub_lu, p, r, Quat::from_rotation_x(-(c_l * 7.5).to_radians()));
        let ud = (p[le] - p[lu]).normalize_or(Vec3::NEG_Y);
        let fd = (p[lh] - p[le]).normalize_or(Vec3::NEG_Y);
        let add_deg = ((22.0 + 8.0 * c_l) - ud.angle_between(fd).to_degrees()).max(0.0);
        if add_deg > 0.25 {
            rotate_subtree(&sub_le, p, r, Quat::from_axis_angle(Vec3::NEG_X, add_deg.to_radians()));
        }

        let sh = p[ru];
        match kind {
            crate::motion::GaitKind::CarryBag => {
                // Hanging steadily beside right thigh with gentle inertia sway.
                let target = Vec3::new(sh.x - 0.055, sh.y - (l1 + l2) * 0.94, sh.z + 0.035 + 0.022 * phi.cos());
                let pole = Vec3::new(-0.35, -0.15, -1.0);
                reach(sk, p, r, Side::Right, target, pole);
                orient_hand(sk, p, r, Side::Right, Vec3::NEG_Y, Vec3::X);
                for f in 0..5 {
                    straighten(sk, p, r, Side::Right, f);
                }
                curl(sk, p, r, Side::Right, 0, [28.0, 26.0, 14.0]);
                for f in 1..5 {
                    curl(sk, p, r, Side::Right, f, [52.0, 74.0, 38.0]);
                }
            }
            crate::motion::GaitKind::CarryCoffee => {
                // Cradled upright & level ahead of lower ribcage with damped vertical bounce.
                let target = Vec3::new(sh.x + 0.045, sh.y - l1 * 0.95 + 0.008 * (2.0 * phi).sin(), sh.z + l2 * 0.88);
                let pole = Vec3::new(-0.42, -0.58, -0.70);
                reach(sk, p, r, Side::Right, target, pole);
                orient_hand(sk, p, r, Side::Right, Vec3::Z, Vec3::X);
                for f in 0..5 {
                    straighten(sk, p, r, Side::Right, f);
                }
                curl(sk, p, r, Side::Right, 0, [26.0, 22.0, 12.0]);
                for f in 1..5 {
                    curl(sk, p, r, Side::Right, f, [40.0, 56.0, 30.0]);
                }
            }
            _ => {}
        }
    }
    frames[n] = frames[0].clone();
}

/// Time-warp a closed running cycle so stance duty factor compresses while
/// aerial flight expands (`u_src = u + alpha * sin(4*pi*(u - u_contact)) / (4*pi)`),
/// keeping `u -> u_src` strictly monotonic, C-infinity, and left/right symmetric.
fn time_warp_cycle(sk: &BipSkeleton, frames: &mut [Pose], alpha: f32) {
    let n = frames.len().saturating_sub(1);
    if n < 8 || alpha <= 1e-3 {
        return;
    }
    let Some(lf) = JOINTS.iter().position(|(x, _)| *x == "Bip01 L Foot") else { return };
    let Some(lt0) = JOINTS.iter().position(|(x, _)| *x == "Bip01 L Toe0") else { return };
    let k_contact = (0..n)
        .min_by(|&a, &b| {
            let ha = (frames[a].0[lf].y - sk.pos[lf].y).min(frames[a].0[lt0].y - sk.pos[lt0].y);
            let hb = (frames[b].0[lf].y - sk.pos[lf].y).min(frames[b].0[lt0].y - sk.pos[lt0].y);
            ha.total_cmp(&hb)
        })
        .unwrap_or(0);
    let u_contact = k_contact as f32 / n as f32;
    let alpha = alpha.clamp(0.0, 0.48);
    let src = frames.to_vec();
    let jn = JOINTS.len();
    for k in 0..n {
        let u = k as f32 / n as f32;
        let tau4 = 2.0 * std::f32::consts::TAU;
        let u_src = (u + alpha * (tau4 * (u - u_contact)).sin() / tau4).rem_euclid(1.0);
        let f = u_src * n as f32;
        let i0 = (f.floor() as usize) % n;
        let i1 = (i0 + 1) % n;
        let t = f - f.floor();
        let mut p = Vec::with_capacity(jn);
        let mut r = Vec::with_capacity(jn);
        for j in 0..jn {
            p.push(src[i0].0[j].lerp(src[i1].0[j], t));
            let qa = src[i0].1[j];
            let qb = if qa.dot(src[i1].1[j]) < 0.0 { -src[i1].1[j] } else { src[i1].1[j] };
            r.push(qa.slerp(qb, t).normalize());
        }
        frames[k] = (p, r);
    }
    frames[n] = frames[0].clone();
}

/// Two-bone stance foot-grounding IK: pins planted feet smoothly to the bind
/// ground plane and smooths stance backward speed to eliminate hover, ground
/// penetration, and foot skating while leaving swing and running flight phases
/// untouched.
fn ground_stance_feet(sk: &BipSkeleton, frames: &mut [Pose], kind: crate::motion::GaitKind) {
    let n = frames.len().saturating_sub(1);
    if n < 8 {
        return;
    }
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b).unwrap();
    let legs = [
        [id("Bip01 L Thigh"), id("Bip01 L Calf"), id("Bip01 L Foot"), id("Bip01 L Toe0")],
        [id("Bip01 R Thigh"), id("Bip01 R Calf"), id("Bip01 R Foot"), id("Bip01 R Toe0")],
    ];
    let lens: Vec<(f32, f32)> = legs.iter().map(|l| ((sk.pos[l[1]] - sk.pos[l[0]]).length(), (sk.pos[l[2]] - sk.pos[l[1]]).length())).collect();
    let lift0 = lift_of(sk, frames);
    let h_thresh = if kind.is_run() { 0.040 } else { 0.055 };
    let z_lim = if kind.is_run() { 0.085 } else { 0.055 };
    // Estimate travel before grounding from the lower contact. The strict
    // 25 mm validation band used by stride_of misses much of the raw stance.
    let mut speeds = Vec::new();
    let contacts = legs.map(|leg| {
        let (ankle, toe) = (leg[2], leg[3]);
        (0..n).map(|k| {
            let p = &frames[k].0;
            let ha = p[ankle].y + lift0 - sk.pos[ankle].y;
            let ht = p[toe].y + lift0 - sk.pos[toe].y;
            let (joint, height) = if ha <= ht { (ankle, ha) } else { (toe, ht) };
            let travel = (p[joint].z - frames[k + 1].0[joint].z) * n as f32;
            if height < h_thresh && travel > 0.0 {
                speeds.push(travel);
            }
            (joint, height.max(0.0))
        }).collect::<Vec<_>>()
    });
    speeds.sort_by(f32::total_cmp);
    let stride_est = speeds.get(speeds.len() / 2).copied().unwrap_or(1.2).max(0.4);

    // Per leg, per frame: target ankle position.
    let mut leg_targets = [vec![Vec3::ZERO; n], vec![Vec3::ZERO; n]];
    for (li, l) in legs.iter().enumerate() {
        let ankle = l[2];
        let mut in_stance = vec![false; n];
        for k in 0..n {
            let (contact, height) = contacts[li][k];
            let prev = frames[(k + n - 1) % n].0[contact].z;
            let next = frames[k + 1].0[contact].z;
            let dz = (prev - next) * 0.5 * n as f32;
            in_stance[k] = height < h_thresh && dz > 0.25 * stride_est;
            leg_targets[li][k] = frames[k].0[ankle];
        }
        // Locate contiguous stance spans (wrapping around n) and equalize backward velocity.
        let mut visited = vec![false; n];
        for start in 0..n {
            if !in_stance[start] || visited[start] {
                continue;
            }
            // Walk back to the real start of this span.
            let mut s0 = start;
            while in_stance[(s0 + n - 1) % n] && (s0 + n - 1) % n != start {
                s0 = (s0 + n - 1) % n;
            }
            let mut span = vec![];
            let mut cur = s0;
            while in_stance[cur] && !visited[cur] {
                visited[cur] = true;
                span.push(cur);
                cur = (cur + 1) % n;
            }
            if span.len() < 3 {
                continue;
            }
            let dz_step = stride_est / n as f32;
            // Integrate travel on each contact, not the absolute positions
            // of two different points. A heel-to-toe change must not add
            // the length of the shoe to the correction.
            let mut offsets = vec![0.0; span.len()];
            for (i, pair) in span.windows(2).enumerate() {
                let (a, b) = (pair[0], pair[1]);
                let joint = contacts[li][a].0;
                offsets[i + 1] = offsets[i] + frames[a].0[joint].z - frames[b].0[joint].z - dz_step;
            }
            let mean = offsets.iter().sum::<f32>() / span.len() as f32;
            for (pos, &k) in span.iter().enumerate() {
                let a = frames[k].0[ankle];
                let height = contacts[li][k].1;
                let fade = ((h_thresh - height) / (0.25 * h_thresh)).clamp(0.0, 1.0);
                let correction = (offsets[pos] - mean).clamp(-z_lim, z_lim);
                leg_targets[li][k] = Vec3::new(a.x, a.y - fade * height, a.z + 0.95 * fade * correction);
            }
        }
    }
    for k in 0..n {
        let targets = [leg_targets[0][k], leg_targets[1][k]];
        let (p, r) = &mut frames[k];
        solve_legs_ik(p, r, &legs, &lens, &targets, 0.045);
    }
    frames[n] = frames[0].clone();
}

/// lengthen a walk's stride by `k`: each ankle's fore-and-aft
/// travel about its mean scaled, the legs re-solved to reach (two bones, the
/// knee kept in its own bend plane, the feet and toes keep their world
/// rotation), the whole body lowered on a frame where a leg would not reach.
fn scale_stride(sk: &BipSkeleton, frames: &mut [Pose], k: f32) {
    if (k - 1.0).abs() < 1e-3 || frames.len() < 3 {
        return;
    }
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b).unwrap();
    let legs: Vec<[usize; 4]> = ["L", "R"].iter().map(|s| [id(&format!("Bip01 {s} Thigh")), id(&format!("Bip01 {s} Calf")), id(&format!("Bip01 {s} Foot")), id(&format!("Bip01 {s} Toe0"))]).collect();
    let n = frames.len() - 1;
    let lens: Vec<(f32, f32)> = legs.iter().map(|l| ((sk.pos[l[1]] - sk.pos[l[0]]).length(), (sk.pos[l[2]] - sk.pos[l[1]]).length())).collect();
    let zmean: Vec<f32> = legs.iter().map(|l| frames[..n].iter().map(|(p, _)| p[l[2]].z).sum::<f32>() / n as f32).collect();
    for (p, r) in frames.iter_mut() {
        let targets: Vec<Vec3> = legs.iter().zip(&zmean).map(|(l, zm)| { let a = p[l[2]]; Vec3::new(a.x, a.y, zm + k * (a.z - zm)) }).collect();
        solve_legs_ik(p, r, &legs, &lens, &targets, f32::MAX);
    }
}

/// World rotations of a source pose (local rotations; the root's position does not matter here).
fn fk_src(nodes: &[RestNode], order: &[usize], lr: &[Quat]) -> (Vec<Vec3>, Vec<Quat>) {
    let mut wp = vec![Vec3::ZERO; nodes.len()];
    let mut wr = vec![Quat::IDENTITY; nodes.len()];
    for &i in order {
        let nd = &nodes[i];
        match nd.parent {
            Some(p) => {
                wp[i] = wp[p] + wr[p] * (nd.t * nodes[p].s);
                wr[i] = wr[p] * lr[i];
            }
            None => wr[i] = lr[i],
        }
    }
    (wp, wr)
}

const FEET: [&str; 4] = ["Bip01 L Foot", "Bip01 R Foot", "Bip01 L Toe0", "Bip01 R Toe0"];

/// The lift that stands the lowest ankle or toe at its bind height.
fn lift_of(sk: &BipSkeleton, frames: &[Pose]) -> f32 {
    let feet: Vec<usize> = FEET.iter().filter_map(|f| JOINTS.iter().position(|(b, _)| b == f)).collect();
    let mut lowest = f32::MAX;
    for (p, _) in frames {
        for &f in &feet {
            lowest = lowest.min(p[f].y - sk.pos[f].y);
        }
    }
    if lowest.is_finite() { -lowest } else { 0.0 }
}

/// `stride_of`, measuring planted-foot contact against a sloped plane `y(z) = (z - z0) * grade`
/// (`grade = 0.0` matches `stride_of` identically).
pub fn stride_of_sloped(sk: &BipSkeleton, frames: &[Pose], lift: f32, grade: f32) -> Option<(f32, f32)> {
    let n = frames.len().checked_sub(1)?;
    if n < 8 {
        return None;
    }
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let (lf, rf) = (id("Bip01 L Foot")?, id("Bip01 R Foot")?);
    let z_center = if grade.abs() > 1e-4 {
        frames[..n].iter().map(|(p, _)| 0.5 * (p[lf].z + p[rf].z)).sum::<f32>() / n as f32
    } else {
        0.0
    };
    let mut samples = vec![];
    for (ankle, toe) in [(lf, id("Bip01 L Toe0")?), (rf, id("Bip01 R Toe0")?)] {
        let contact = |k: usize| -> Option<usize> {
            let (p, _) = &frames[k];
            let ha = (p[ankle].y + lift - sk.pos[ankle].y) - (p[ankle].z - z_center) * grade;
            let ht = (p[toe].y + lift - sk.pos[toe].y) - (p[toe].z - z_center) * grade;
            let (j, h) = if ha <= ht { (ankle, ha) } else { (toe, ht) };
            (h < 0.032).then_some(j)
        };
        for k in 0..n {
            let (Some(a), Some(b)) = (contact(k), contact(k + 1)) else { continue };
            if a != b {
                continue;
            }
            samples.push(-(frames[k + 1].0[a].z - frames[k].0[a].z) * n as f32);
        }
    }
    if samples.len() < 6 {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    let s = samples[samples.len() / 2];
    let mut off: Vec<f32> = samples.iter().map(|x| (x - s).abs() / s.abs().max(0.1)).collect();
    off.sort_by(f32::total_cmp);
    Some((s, off[off.len() / 2]))
}

/// the metres a closed walk loop's planted foot travels
/// backwards in one cycle (the median over the frames a foot's ankle or toe
/// stands within 2.5 cm of the ground), and the median share it is off by.
pub fn stride_of(sk: &BipSkeleton, frames: &[Pose], lift: f32) -> Option<(f32, f32)> {
    let n = frames.len().checked_sub(1)?;
    if n < 8 {
        return None;
    }
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let mut samples = vec![];
    for (ankle, toe) in [(id("Bip01 L Foot")?, id("Bip01 L Toe0")?), (id("Bip01 R Foot")?, id("Bip01 R Toe0")?)] {
        let contact = |k: usize| -> Option<usize> {
            let (p, _) = &frames[k];
            let ha = p[ankle].y + lift - sk.pos[ankle].y;
            let ht = p[toe].y + lift - sk.pos[toe].y;
            let (j, h) = if ha <= ht { (ankle, ha) } else { (toe, ht) };
            (h < 0.025).then_some(j)
        };
        for k in 0..n {
            let (Some(a), Some(b)) = (contact(k), contact(k + 1)) else { continue };
            if a != b {
                continue;
            }
            samples.push(-(frames[k + 1].0[a].z - frames[k].0[a].z) * n as f32);
        }
    }
    if samples.len() < 6 {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    let s = samples[samples.len() / 2];
    let mut off: Vec<f32> = samples.iter().map(|x| (x - s).abs() / s.abs().max(0.1)).collect();
    off.sort_by(f32::total_cmp);
    Some((s, off[off.len() / 2]))
}

/// (`--people-motion`) Steady heads. In walking the head is held steady in
/// pitch, its swing about the walk's mean within about +-5 degrees, the gaze
/// a little below the horizon (Pozzo, Berthoz and Lefort 1990, "Head
/// stabilization during various locomotor tasks in humans", Exp Brain Res
/// 82; the eyes do the rest of looking down at the path). Several styles and
/// clips carry the head bowed far past that (100STYLE's Depressed about 50
/// degrees past the Neutral take, Rushed and CrowdAvoidance about 23, the
/// texting clip looking at a phone no one is drawn holding), which reads on
/// the street as staring at one's feet. Each loop's mean nod (degrees below
/// the level line the bind pose looks along, + down) is held softly within
/// `NOD_MEAN` (identity up to the knee, compressed toward the limit past
/// it), each frame keeps its own swing about that mean, and the frame is
/// held softly within `NOD_FRAME` (brief looks down stay brief). The neck
/// takes `NOD_NECK_SHARE` of the correction, the head the rest, about the
/// head's lateral axis; the face joints follow the head.
pub const NOD_MEAN: [f32; 4] = [4.0, 10.0, 3.0, 6.0]; // knee down, limit down, knee up, limit up
pub const NOD_FRAME: [f32; 4] = [12.0, 18.0, 6.0, 10.0];
pub const NOD_NECK_SHARE: f32 = 0.4;

fn nod_soft(x: f32, b: [f32; 4]) -> f32 {
    let lim = |x: f32, knee: f32, max: f32| if x <= knee { x } else { knee + (max - knee) * ((x - knee) / (max - knee)).tanh() };
    if x >= 0.0 { lim(x, b[0], b[1]) } else { -lim(-x, b[2], b[3]) }
}

/// The head's nod at a pose (degrees below the bind's level line, + down)
/// and its forward direction.
pub fn head_nod(sk: &BipSkeleton, r: &[Quat]) -> Option<(f32, Vec3)> {
    let head = JOINTS.iter().position(|(b, _)| *b == "Bip01 Head")?;
    let f = (r[head] * sk.rot[head].inverse()) * Vec3::Z;
    (f.y.abs() < 0.97).then(|| ((-f.y).clamp(-1.0, 1.0).asin().to_degrees(), f))
}

/// `NOD_MEAN` and `NOD_FRAME` on one loop's frames (closed or not); the
/// loop's mean nod before and after.
pub fn steady_head(sk: &BipSkeleton, frames: &mut [Pose]) -> Option<(f32, f32)> {
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b);
    let (neck, head) = (id("Bip01 Neck")?, id("Bip01 Head")?);
    if !sk.present[neck] || !sk.present[head] || frames.is_empty() {
        return None;
    }
    let under = |k: usize, top: usize| -> bool {
        let mut j = Some(k);
        let mut guard = 0;
        while let Some(x) = j {
            if x == top {
                return true;
            }
            j = sk.parent[x];
            guard += 1;
            if guard > JOINTS.len() {
                break;
            }
        }
        false
    };
    let neck_sub: Vec<usize> = (0..JOINTS.len()).filter(|&k| under(k, neck)).collect();
    let head_sub: Vec<usize> = (0..JOINTS.len()).filter(|&k| under(k, head)).collect();
    // A closed loop's last frame is its first: the mean over the others.
    let n = frames.len();
    let looped = if n > 2 && frames[n - 1].1 == frames[0].1 { n - 1 } else { n };
    let nods: Vec<Option<(f32, Vec3)>> = frames.iter().map(|(_, r)| head_nod(sk, r)).collect();
    let seen: Vec<f32> = nods[..looped].iter().flatten().map(|(x, _)| *x).collect();
    if seen.is_empty() {
        return None;
    }
    let mean = seen.iter().sum::<f32>() / seen.len() as f32;
    let target = nod_soft(mean, NOD_MEAN);
    let mut after = 0.0;
    let mut count = 0;
    for ((p, r), nod) in frames.iter_mut().zip(&nods) {
        let Some((x, f)) = *nod else { continue };
        let want = nod_soft(target + (x - mean), NOD_FRAME);
        let lift = (x - want).to_radians(); // + raises the face toward the level line
        let axis = f.cross(Vec3::Y);
        if axis.length_squared() > 1e-8 && lift.abs() > 1e-5 {
            let axis = axis.normalize();
            for (sub, share) in [(&neck_sub, NOD_NECK_SHARE), (&head_sub, 1.0 - NOD_NECK_SHARE)] {
                let q = Quat::from_axis_angle(axis, lift * share);
                let c = p[sub[0]];
                for &k in sub.iter() {
                    p[k] = c + q * (p[k] - c);
                    r[k] = (q * r[k]).normalize();
                }
            }
        }
        if count < looped {
            after += want;
            count += 1;
        }
    }
    Some((mean, after / count.max(1) as f32))
}

/// a table of every stretch in `srcs`, in order.
pub fn bake_list(sk: &BipSkeleton, srcs: &[BakeSrc], relaxed: Option<&[Quat]>) -> Result<Baked> {
    bake_list_opts(sk, srcs, relaxed, false)
}

/// `bake_list`, with the heads held steady (`steady_head`) when `steady`.
pub fn bake_list_opts(sk: &BipSkeleton, srcs: &[BakeSrc], relaxed: Option<&[Quat]>, steady: bool) -> Result<Baked> {
    bake_list_all(sk, srcs, relaxed, steady, false, false)
}

/// `bake_list_opts`, with realistic gait retargeting, foot-grounding IK, and
/// biomechanical polish when `realistic_gait` is true.
pub fn bake_list_with(
    sk: &BipSkeleton,
    srcs: &[BakeSrc],
    relaxed: Option<&[Quat]>,
    steady: bool,
    realistic_gait: bool,
) -> Result<Baked> {
    bake_list_all(sk, srcs, relaxed, steady, false, realistic_gait)
}

/// `bake_list_opts`, plus (`--npc-life`, `phone_grip = true`) ergonomic curled
/// finger grips on phone walk styles (`OnPhoneLeft`, `OnPhoneRight`) and
/// standing phone loops (`Family::Call`, `Family::Text`).
pub fn bake_list_rich(sk: &BipSkeleton, srcs: &[BakeSrc], relaxed: Option<&[Quat]>, steady: bool, phone_grip: bool) -> Result<Baked> {
    bake_list_all(sk, srcs, relaxed, steady, phone_grip, false)
}

/// Full option set for `bake_list`: steady heads, `--npc-life` curled phone
/// grips, and `--people-gait` realistic gait retargeting / foot-grounding IK.
pub fn bake_list_all(
    sk: &BipSkeleton,
    srcs: &[BakeSrc],
    relaxed: Option<&[Quat]>,
    steady: bool,
    phone_grip: bool,
    realistic_gait: bool,
) -> Result<Baked> {
    bake_list_on_bind(sk, None, srcs, relaxed, steady, phone_grip, realistic_gait, false)
}

/// Bip01 takes use the original node names. Their world-space joint
/// rotations are transferred to the measured bind before the usual lift,
/// grounding and matrix bake. Gait cycles already accept any Bip01 bind.
pub fn bake_list_on_bind(
    sk: &BipSkeleton,
    standing_source: Option<&BipSkeleton>,
    srcs: &[BakeSrc],
    relaxed: Option<&[Quat]>,
    steady: bool,
    phone_grip: bool,
    realistic_gait: bool,
    profile_arms: bool,
) -> Result<Baked> {
    let n = JOINTS.len();
    let mut out = Baked { rows: vec![], lifts: vec![], strides: vec![], nods: vec![] };
    for src in srcs {
        let mut frames = match src {
            BakeSrc::Clip { clip, role, frames, layer } => {
                let source = standing_source.unwrap_or(sk);
                let mut out = clip_frames(source, clip, role, *frames)?;
                // Absolute lounge and transit edits reset the whole pose. Solve
                // their measured seat, shoe and prop contacts on the destination
                // bind once. Retargeting them as standing takes scales the seat
                // height and rotates the already flat feet away from the floor.
                let absolute = role.edit.is_lounge();
                // The point edit depends on the destination hand axes.
                // Wave still takes its raised arm from a source clip.
                let point = role.edit == crate::motion::Edit::Point;
                if !point && role.edit != crate::motion::Edit::None {
                    // The edit's other take at its instant (the wave's raised arm).
                    let other = match (layer, role.layer(clip.id.starts_with("f-"))) {
                        (Some(c), Some((_, at))) => Some(clip_pose_at(source, c, at)?.1),
                        _ => None,
                    };
                    let n = out.len();
                    let edit_bind = if absolute { sk } else { source };
                    for (i, (p, q)) in out.iter_mut().enumerate() {
                        crate::pose_edit::apply(edit_bind, &role.edit, p, q, i, n, other.as_deref());
                    }
                }
                if let Some(source) = standing_source.filter(|_| !absolute) {
                    retarget_standing(source, sk, &mut out)?;
                }
                if point {
                    let n = out.len();
                    for (i, (p, q)) in out.iter_mut().enumerate() {
                        crate::pose_edit::apply(sk, &role.edit, p, q, i, n, None);
                    }
                }
                if role.family == crate::motion::Family::Call {
                    place_call(sk, &mut out);
                }
                if phone_grip {
                    match role.family {
                        crate::motion::Family::Call => {
                            let lh = crate::pose_edit::Side::Left.j("Hand");
                            let rh = crate::pose_edit::Side::Right.j("Hand");
                            for (p, q) in out.iter_mut() {
                                let side = if p[lh].y > p[rh].y + 0.10 {
                                    crate::pose_edit::Side::Left
                                } else {
                                    crate::pose_edit::Side::Right
                                };
                                crate::pose_edit::apply_phone_call_grip(sk, p, q, side);
                            }
                        }
                        crate::motion::Family::Text => {
                            for (p, q) in out.iter_mut() {
                                crate::pose_edit::apply_phone_text_grip(sk, p, q);
                            }
                        }
                        _ => {}
                    }
                }
                out
            }
            BakeSrc::Style { cycle } => {
                let mut out = style_frames_opts(sk, cycle, relaxed, realistic_gait)?;
                if phone_grip {
                    let side = match cycle.name.as_str() {
                        "OnPhoneLeft" => Some(crate::pose_edit::Side::Left),
                        "OnPhoneRight" => Some(crate::pose_edit::Side::Right),
                        _ => None,
                    };
                    if let Some(side) = side {
                        for (p, q) in out.iter_mut() {
                            crate::pose_edit::apply_phone_call_grip(sk, p, q, side);
                        }
                    }
                }
                out
            }
            BakeSrc::HoldCycle { cycle } => {
                crate::npc_gait::bake_hold_cycle_for_skeleton(sk, cycle)?
            }
            BakeSrc::Vehicle { standing, seated } => {
                let source = standing_source.unwrap_or(sk);
                let mut poses = [clip_pose_at(source, standing, 1.0)?, clip_pose_at(source, seated, 2.0)?];
                if let Some(source) = standing_source {
                    retarget_standing(source, sk, &mut poses)?;
                }
                let [mut stand, seat] = poses;
                let lift = lift_of(sk, std::slice::from_ref(&stand));
                for p in &mut stand.0 { p.y += lift; }
                crate::occupants::bake(sk, stand, seat)
            }
        };
        if profile_arms {
            arms::settle(sk, src, &mut frames);
        }
        if let BakeSrc::Clip { role, .. } = src
            && matches!(role.family, crate::motion::Family::Idle | crate::motion::Family::Wait)
            && role.name != "hips"
        {
            arms::resting_elbows(&mut frames);
        }
        let sloped_style = matches!(src, BakeSrc::Style { cycle } if cycle.kind.is_sloped());
        let retain_root = matches!(src, BakeSrc::Vehicle { .. })
            || matches!(src, BakeSrc::Clip { role, .. } if role.edit.is_lounge())
            || sloped_style;
        let keep_steady = (steady || (realistic_gait && matches!(src, BakeSrc::Style { .. })) || matches!(src, BakeSrc::HoldCycle { .. })) && !retain_root;
        out.nods.push(if keep_steady { steady_head(sk, &mut frames) } else { None });
        let lift = if retain_root { 0.0 } else { lift_of(sk, &frames) };
        out.lifts.push(lift);
        out.strides.push(match src {
            BakeSrc::Style { cycle } if cycle.kind.is_sloped() => stride_of_sloped(sk, &frames, lift, cycle.kind.slope_grade()),
            BakeSrc::Style { .. } | BakeSrc::HoldCycle { .. } => stride_of(sk, &frames, lift),
            _ => None,
        });
        for (p, r) in &frames {
            for k in 0..n {
                let m = Mat4::from_translation(p[k] + Vec3::Y * lift) * Mat4::from_quat(r[k] * sk.rot[k].inverse()) * Mat4::from_translation(-sk.pos[k]);
                let rows = m.transpose().to_cols_array_2d();
                out.rows.push(rows[0]);
                out.rows.push(rows[1]);
                out.rows.push(rows[2]);
            }
        }
    }
    Ok(out)
}

/// Bake the occupied arm onto the cast's faster gaits. Keep the
/// source stride, contact phase and free arm, and reuse the walking grip
/// through the whole speed transition. The standing slots follow slot zero.
pub(crate) fn add_carry_gaits(
    sk: &BipSkeleton,
    motion: &mut crate::motion::MotionMeta,
    rows: &mut Vec<[f32; 4]>,
) {
    use crate::pose_edit::Side;
    let Some(jog) = motion.jog_style else { return };
    let run = motion.run_style.unwrap_or(jog);
    let sprint = motion.sprint_style.unwrap_or(run);
    let frames = motion.walk_frames as usize + 1;
    let frame_rows = JOINTS.len() * 3;
    let styles = motion.styles.len();
    let mut extra = Vec::new();
    for (walk, side) in [
        (motion.style_index("OnPhoneLeft"), Side::Left),
        (motion.style_index("OnPhoneRight"), Side::Right),
        (motion.carry_bag_style, Side::Right),
        (motion.carry_coffee_style, Side::Right),
    ] {
        let Some(walk) = walk else { continue };
        let shoulder = side.j("UpperArm");
        let arm = subtree(sk, shoulder);
        let mut variants = [0; 3];
        for (slot, fast) in [jog, run, sprint].into_iter().enumerate() {
            if slot > 0 && fast == [jog, run][slot - 1] {
                variants[slot] = variants[slot - 1];
                continue;
            }
            let mut style = motion.styles[fast].clone();
            style.phone = motion.styles[walk].phone;
            style.name = format!("{}+{}", motion.styles[walk].name, style.name);
            variants[slot] = motion.styles.len();
            motion.styles.push(style);
            let stride = motion.group_walk[0][fast];
            motion.group_walk[0].push(stride);
            for f in 0..frames {
                let frame = |index: usize| {
                    let i = (index * frames + f) * frame_rows;
                    &rows[i..i + frame_rows]
                };
                let grip = frame(walk);
                let body = frame(fast);
                let start = extra.len();
                extra.extend_from_slice(body);
                let out = &mut extra[start..];
                let matrix = |rows: &[[f32; 4]], j: usize| {
                    Mat4::from_cols(
                        Vec4::from(rows[3 * j]), Vec4::from(rows[3 * j + 1]),
                        Vec4::from(rows[3 * j + 2]), Vec4::W,
                    ).transpose()
                };
                let mut pose = crate::pose_pool::BipPose::default();
                for &j in &arm {
                    let m = matrix(grip, j);
                    pose.pos[j] = m.transform_point3(sk.pos[j]);
                    pose.dq[j] = Quat::from_mat4(&m).normalize();
                }
                let shift = matrix(body, shoulder).transform_point3(sk.pos[shoulder]) - pose.pos[shoulder];
                for &j in &arm {
                    pose.pos[j] += shift;
                }
                // A call follows the ear as the runner leans forward. Solve
                // the elbow once at cook time, preserving the palm and fingers.
                if motion.styles[walk].phone {
                    let wrist = side.j("Hand");
                    let elbow = side.j("Forearm");
                    let head = matrix(body, 5) * matrix(grip, 5).inverse();
                    let target = head.transform_point3(pose.pos[wrist] - shift);
                    let pole = pose.pos[elbow] - pose.pos[shoulder];
                    let hand = Quat::from_mat4(&head) * pose.dq[wrist];
                    crate::pose_pool::solve_two_bone_ik(&mut pose, shoulder, elbow, wrist, target, pole);
                    pose.rotate_subtree(wrist, hand * pose.dq[wrist].inverse());
                }
                for &j in &arm {
                    let m = Mat4::from_rotation_translation(pose.dq[j], pose.pos[j] - pose.dq[j] * sk.pos[j]);
                    let transformed = m.transpose().to_cols_array_2d();
                    out[3 * j..3 * j + 3].copy_from_slice(&transformed[..3]);
                }
            }
        }
        motion.carry_gaits.resize(styles, None);
        motion.carry_gaits[walk] = Some(variants);
    }
    rows.splice(styles * frames * frame_rows..styles * frames * frame_rows, extra);
}

fn place_call(sk: &BipSkeleton, frames: &mut [Pose]) {
    use crate::pose_edit::{self, Side};
    use crate::pose_pool::{J_HEAD, J_LEYE, J_L_HAND, J_REYE, J_R_HAND};
    use crate::rig::PHONE_M;
    let Some((first, _)) = frames.first() else { return };
    let (side, sign) = if first[J_L_HAND].y > first[J_R_HAND].y + 0.10 {
        (Side::Left, 1.0)
    } else {
        (Side::Right, -1.0)
    };
    let hand = side.j("Hand");
    let shoulder = side.j("UpperArm");
    let elbow = side.j("Forearm");
    if ![J_HEAD, J_LEYE, J_REYE, shoulder, elbow, hand].iter().all(|&j| sk.present[j]) {
        return;
    }
    let arm_length = sk.pos[shoulder].distance(sk.pos[elbow]) + sk.pos[elbow].distance(sk.pos[hand]);
    let eyes = 0.5 * (sk.pos[J_LEYE] + sk.pos[J_REYE]);
    // The ear lies just below and behind the eyes. Leave room outside
    // the cranium for a tilted receiver and the fingers around it.
    let ear = eyes - sk.pos[J_HEAD] + Vec3::new(sign * 0.094, -0.020, -0.075);
    // The same arm motion must work with either head setting. Average the
    // receiver offset in head space over the cycle to retain hand gestures.
    let mut level = frames.to_vec();
    steady_head(sk, &mut level);
    let mut shift = Vec3::ZERO;
    let n = frames.len().saturating_sub(1).max(1);
    for ((p, q), (lp, lq)) in frames[..n].iter().zip(&level) {
        let (f, normal, _) = pose_edit::hand_frame(p, side);
        let head = q[J_HEAD] * sk.rot[J_HEAD].inverse();
        // Same socket as person_held_phone_instance for an upright call.
        let receiver = p[hand] + f * (0.076 + 0.055) + normal * (0.021 + PHONE_M[2] + 0.012);
        let level_head = lq[J_HEAD] * sk.rot[J_HEAD].inverse();
        let center = 0.5 * (p[J_HEAD] + head * ear + lp[J_HEAD] + level_head * ear);
        shift += head.inverse() * (center - receiver);
    }
    shift /= n as f32;
    for ((p, q), (lp, lq)) in frames.iter_mut().zip(&level) {
        let rotation = q[hand];
        let target = p[hand] + (q[J_HEAD] * sk.rot[J_HEAD].inverse()) * shift;
        let (f, normal, _) = pose_edit::hand_frame(p, side);
        let reach = target - p[shoulder];
        // Leave about 30 degrees of elbow opening at full flexion.
        let mut target = p[shoulder] + reach.normalize_or(Vec3::Y) * reach.length().max(0.26 * arm_length);
        // Keep the entire screen outside the head for both head poses.
        for (pos, rot) in [(p[J_HEAD], q[J_HEAD]), (lp[J_HEAD], lq[J_HEAD])] {
            let out = (rot * sk.rot[J_HEAD].inverse()) * (sign * Vec3::X);
            let center = target + f * 0.076 + normal * (0.021 + PHONE_M[2]);
            let support = 0.5 * (PHONE_M[0] * out.dot(f.cross(normal)).abs()
                + PHONE_M[1] * out.dot(f).abs());
            target += out * (0.075 + support - out.dot(center - pos)).max(0.0);
        }
        let pole = -f - Vec3::Y;
        pose_edit::reach(sk, p, q, side, target, pole);
        // Reach rotates the whole chain. Restore the authored handset
        // orientation and carry all finger joints with the wrist.
        let wrist = p[hand];
        let restore = rotation * q[hand].inverse();
        pose_edit::rotate(sk, p, q, hand, wrist, restore);
    }
}

fn retarget_standing(source: &BipSkeleton, target: &BipSkeleton, frames: &mut [Pose]) -> Result<()> {
    let bind: Vec<_> = target.pos.iter().map(|p| p.to_array()).collect();
    let scale = target.pos[0].y / source.pos[0].y;
    let mut align = [Quat::IDENTITY; JOINTS.len()];
    // Keep the target spine and head's rest posture, as in the gait bake.
    // Align the limbs to their source axes, using the middle finger for
    // the palm. A jaw offset describes facial proportions, not gaze.
    for (joint, parent) in target.parent.iter().enumerate() {
        let Some(parent) = *parent else { continue };
        match parent {
            0..=5 => continue,
            12 | 31 if joint != parent + 7 => continue,
            _ => {}
        }
        let mut from = target.pos[joint] - target.pos[parent];
        let mut to = source.pos[joint] - source.pos[parent];
        if FEET[..2].contains(&JOINTS[parent].0) {
            // Both binds stand flat on their soles, whatever the height of the ball joint in
            // the shoe (2 mm in the clips, 43 mm in the cast): match the heading alone, or
            // everybody who stands or sits is on tiptoe.
            (from.y, to.y) = (0.0, 0.0);
        }
        if let (Some(a), Some(b)) = (from.try_normalize(), to.try_normalize()) {
            align[parent] = Quat::from_rotation_arc(a, b);
        }
    }
    for (p, q) in frames {
        let mut pose = crate::pose_pool::BipPose::bind(&bind);
        pose.pos[0] += (p[0] - source.pos[0]) * scale;
        for j in 0..JOINTS.len() {
            pose.dq[j] = (q[j] * source.rot[j].inverse() * align[j]).normalize();
        }
        pose.solve_fk(&bind);
        let feet = [47usize, 51].map(|hip| (hip, target.pos[hip + 2] + (p[hip + 2] - source.pos[hip + 2]) * scale));
        // Shorter legs reach the clip's own footing from a lower hip, or the sole floats
        // (somebody who leans on a wall with both feet out in front).
        let drop = feet.map(|(hip, foot)| {
            let leg = target.pos[hip].distance(target.pos[hip + 1]) + target.pos[hip + 1].distance(target.pos[hip + 2]);
            let to = pose.pos[hip] - foot;
            to.y - ((leg * 0.994).powi(2) - to.x * to.x - to.z * to.z).max(0.0).sqrt()
        });
        let drop = drop[0].max(drop[1]).clamp(0.0, 0.04);
        for at in &mut pose.pos {
            at.y -= drop;
        }
        for (hip, foot) in feet {
            let ankle = hip + 2;
            let pole = p[hip + 1] - p[hip];
            let rotation = pose.dq[ankle];
            crate::pose_pool::solve_two_bone_ik(&mut pose, hip, hip + 1, ankle, foot, pole);
            pose.dq[ankle] = rotation;
            pose.pos[ankle + 1] = pose.pos[ankle] + rotation * (target.pos[ankle + 1] - target.pos[ankle]);
        }
        for j in 0..JOINTS.len() {
            anyhow::ensure!(pose.pos[j].is_finite() && pose.dq[j].is_normalized(), "invalid retarget at joint {j}");
            p[j] = pose.pos[j];
            q[j] = pose.dq[j] * target.rot[j];
        }
    }
    Ok(())
}

fn topo(n: usize, parent: impl Fn(usize) -> Option<usize>) -> Vec<usize> {
    let mut order = vec![];
    let mut placed = vec![false; n];
    let mut guard = 0;
    while order.len() < n && guard < n + 2 {
        guard += 1;
        for i in 0..n {
            if !placed[i] && parent(i).is_none_or(|p| p >= n || placed[p]) {
                placed[i] = true;
                order.push(i);
            }
        }
    }
    order
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn retargeting_preserves_joint_lengths_ground_and_hand_gestures() {
        use crate::pose_pool::{BipPose, J_L_HAND, J_L_FOOT, J_R_FOOT};

        let target = test_bind();
        let mut source = target.clone();
        for point in &mut source.pos {
            *point *= 1.12;
        }
        // Change arm proportions independently of stature.
        for point in &mut source.pos[J_L_HAND..28] {
            point.x += 0.03;
        }
        let bind: Vec<_> = source.pos.iter().map(|v| v.to_array()).collect();
        let mut frame = BipPose::bind(&bind);
        frame.pos[0].y -= 0.04;
        for hip in [47, 51] {
            frame.dq[hip] = Quat::from_rotation_x(-0.30);
            frame.dq[hip + 1] = Quat::from_rotation_x(0.30);
        }
        let forearm = source.pos[J_L_HAND] - source.pos[J_L_HAND - 1];
        frame.dq[J_L_HAND - 1] = Quat::from_rotation_arc(forearm.normalize(), Vec3::Z);
        frame.dq[J_L_HAND] = Quat::from_rotation_y(0.38);
        frame.solve_fk(&bind);
        let mut frames = [(frame.pos.to_vec(), frame.dq.to_vec())];
        retarget_standing(&source, &target, &mut frames).unwrap();
        let (positions, rotations) = &frames[0];
        assert!((positions[0].y - (target.pos[0].y - 0.04 / 1.12)).abs() < 1e-5);
        for (joint, parent) in target.parent.iter().enumerate() {
            let Some(parent) = *parent else { continue };
            let offset = target.pos[joint] - target.pos[parent];
            let expected = positions[parent] + rotations[parent] * offset;
            assert!(positions[joint].distance(expected) < 1e-5, "joint {joint}");
        }
        for ankle in [J_L_FOOT, J_R_FOOT] {
            let expected = target.pos[ankle] + (frame.pos[ankle] - source.pos[ankle]) / 1.12;
            assert!(positions[ankle].distance(expected) < 1e-5, "ankle {ankle}");
        }
        let wrist = positions[J_L_HAND] - positions[J_L_HAND - 1];
        let gesture = frame.pos[J_L_HAND] - frame.pos[J_L_HAND - 1];
        assert!(wrist.normalize().dot(gesture.normalize()) > 0.999);
        assert!(positions[J_L_HAND].z > target.pos[J_L_HAND].z + 0.10);
        let finger = J_L_HAND + 7;
        assert!(rotations[J_L_HAND].angle_between(frame.dq[J_L_HAND]) < 1e-4);
        assert!(positions[finger].distance(positions[J_L_HAND]) > 0.05);
    }

    /// The clips' ball joint lies at the sole, the cast's in the shoe: a flat foot stays flat.
    #[test]
    fn a_flat_foot_is_flat_on_the_other_bind() {
        use crate::pose_pool::{BipPose, J_L_FOOT, J_R_FOOT};
        let target = test_bind();
        let mut source = target.clone();
        for ankle in [J_L_FOOT, J_R_FOOT] {
            source.pos[ankle + 1].y = 0.002;
        }
        let bind: Vec<_> = source.pos.iter().map(|v| v.to_array()).collect();
        let stand = BipPose::bind(&bind);
        let mut frames = [(stand.pos.to_vec(), stand.dq.iter().zip(&source.rot).map(|(d, r)| *d * *r).collect::<Vec<_>>())];
        retarget_standing(&source, &target, &mut frames).unwrap();
        for ankle in [J_L_FOOT, J_R_FOOT] {
            let (toe, want) = (frames[0].0[ankle + 1].y, target.pos[ankle + 1].y);
            assert!((toe - want).abs() < 0.005, "the ball of the foot at {toe:.3} m, flat it is {want:.3}");
        }
        assert!(lift_of(&target, &frames).abs() < 0.005, "nobody is lifted onto the toes");
    }

    /// The cast's own clips on the cast's own bind: who stands looks where the clip looks and
    /// has both heels on the floor.
    #[test]
    fn the_cast_stands_flat_and_looks_ahead() {
        use crate::motion::{Manifest, ROLES, clip_file, load_rb_clip, rest_nodes};
        let set = eo_data::external::PEOPLE_MOTIONS;
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let Some(root) = set.installed(std::env::var_os(set.env), Some(&repo)) else {
            eprintln!("no motion clips here, nothing checked");
            return;
        };
        let clips = Manifest::clips().unwrap();
        let rest = clips.read(&root, &clip_file("f-idle-neutral-01")).unwrap();
        let source = BipSkeleton::from_motion_nodes(rest_nodes(&crate::packed_glb::Glb::parse(&rest).unwrap())).unwrap();
        let cast = crate::humans::bind();
        let head = JOINTS.iter().position(|(b, _)| *b == "Bip01 Head").unwrap();
        let down = |frames: &[Pose], sk: &BipSkeleton| {
            let ahead = frames[4].1[head] * sk.rot[head].inverse() * Vec3::Z;
            (-ahead.y).asin().to_degrees()
        };
        for role in ROLES.iter().filter(|r| r.name != "sit") {
            let clip = load_rb_clip(&root, &clips, role.female).unwrap();
            let own = clip_frames(&source, &clip, role, 9).unwrap();
            let mut on_cast = own.clone();
            retarget_standing(&source, &cast, &mut on_cast).unwrap();
            let (want, got, lift) = (down(&own, &source), down(&on_cast, &cast), lift_of(&cast, &on_cast));
            assert!((got - want).abs() < 2.0, "{}: looks {got:.0} degrees down, the clip {want:.0}", role.name);
            assert!(lift.abs() < 0.012, "{}: stands {lift:.3} m up on its toes", role.name);
        }
    }

    pub(crate) fn test_bind() -> BipSkeleton {
        BipSkeleton::from_bind(&crate::npc_gait::canonical_adult_bind()).unwrap()
    }

    #[test]
    fn motion_rest_nodes_recover_the_bind_independently_of_heading() {
        let bind = test_bind();
        let yaw = Quat::from_rotation_y(0.8);
        let nodes = JOINTS.iter().enumerate().map(|(j, (name, _))| {
            let parent = bind.parent[j];
            let origin = parent.map_or(Vec3::ZERO, |k| bind.pos[k]);
            RestNode {
                name: name.to_string(),
                parent,
                t: bind.pos[j] - origin,
                r: if parent.is_some() { Quat::IDENTITY } else { yaw },
                s: Vec3::ONE,
            }
        }).collect();
        let source = BipSkeleton::from_motion_nodes(nodes).unwrap();
        for j in 0..JOINTS.len() {
            assert!(source.pos[j].distance(bind.pos[j]) < 1e-5);
            assert!(source.rot[j].dot(Quat::IDENTITY).abs() > 0.99999);
        }
    }

    #[test]
    fn joint_table_is_a_tree() {
        let sk = test_bind();
        assert_eq!(sk.parent[0], None);
        for k in 1..JOINTS.len() {
            let p = sk.parent[k].unwrap_or_else(|| panic!("{} has no parent", JOINTS[k].0));
            assert!(p < k);
        }
    }

    #[test]
    fn corridor_gaits_preserve_leg_lengths_and_slope_contacts() {
        let motions = crate::motion::MotionRoots::from_env();
        let Some(styles_root) = motions.styles.as_ref() else {
            eprintln!("100style: no copy at {}; skipped", eo_data::external::PEOPLE_STYLES.looked_in());
            return;
        };
        let sk = &test_bind();
        let sm = crate::motion::Manifest::styles().unwrap();
        let neutral_bytes = sm.read(styles_root, &crate::motion::style_file("Neutral")).unwrap();
        let neutral = crate::motion::style_from_bytes_opts(&neutral_bytes, "Neutral", false, crate::motion::GaitKind::Walk, true).unwrap();
        let derived = crate::motion::derive_corridor_cycles(&neutral);
        assert_eq!(derived.len(), 6);
        let jid = |b: &str| JOINTS.iter().position(|(x, _)| *x == b).unwrap();
        let (lt, lc, lf, rf) = (jid("Bip01 L Thigh"), jid("Bip01 L Calf"), jid("Bip01 L Foot"), jid("Bip01 R Foot"));
        let l1_bind = (sk.pos[lc] - sk.pos[lt]).length();
        let l2_bind = (sk.pos[lf] - sk.pos[lc]).length();
        for cyc in &derived {
            let frames = style_frames_opts(sk, cyc, None, true).unwrap();
            assert_eq!(frames.len(), (crate::motion::WALK_FRAMES + 1) as usize);
            // Bone lengths preserved across every frame.
            for (p, _) in &frames {
                let l1 = (p[lc] - p[lt]).length();
                let l2 = (p[lf] - p[lc]).length();
                assert!((l1 - l1_bind).abs() < 2e-3 && (l2 - l2_bind).abs() < 2e-3, "{} leg stretch", cyc.name);
            }
            // Sloped & stair cycles place forward foot higher uphill and lower downhill.
            if cyc.kind.is_sloped() {
                let grade = cyc.kind.slope_grade();
                let k_fwd = (0..frames.len() - 1)
                    .max_by(|&a, &b| (frames[a].0[lf].z - frames[a].0[rf].z).total_cmp(&(frames[b].0[lf].z - frames[b].0[rf].z)))
                    .unwrap();
                let (p, _) = &frames[k_fwd];
                let dy = (p[lf].y - sk.pos[lf].y) - (p[rf].y - sk.pos[rf].y);
                let dz = p[lf].z - p[rf].z;
                assert!(dz > 0.15, "{} stride dz={dz:.3}", cyc.name);
                if grade > 0.0 {
                    assert!(dy > 0.03, "{} uphill front foot should be higher than rear foot (dy={dy:.3})", cyc.name);
                } else {
                    assert!(dy < -0.03, "{} downhill front foot should be lower than rear foot (dy={dy:.3})", cyc.name);
                }
            }
        }
    }
}
