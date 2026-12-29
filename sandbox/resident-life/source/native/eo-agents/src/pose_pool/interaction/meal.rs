//! Resolve a serving's grip target against the resident's current lip skin.
//! A missing or invalid lip patch leaves the ordinary grip target in place.
use super::{BipPose, Body, LIVE_POSE_JOINTS, Library, mesh_vertices};
use crate::pose_pool::{J_HEAD, J_LEYE, J_REYE, J_L_FINGER0, J_R_FINGER0};
use crate::{AgentVertex, GpuMesh, HeroVertexExtra, vertex_role};
use glam::{Mat3, Quat, Vec3};

// The generated fallback has no verified distal skin markers. Keep its
// original offset. For fitted residents the serving has a fixed thickness,
// but the horizontal length changes with the portions left in the grip.
const BITE_OFFSET_M: f32 = 0.095;
const LIP_CLEARANCE_M: f32 = 0.0015;

/// Turn the hand into the lift, bringing the thumb under the serving
/// and the fingers over it. The palm faces the midline and the finger
/// axis follows the raised forearm. Use a single rotation so the two
/// axes stay orthogonal during both halves of the bite.
pub(super) fn grasp_frame(
    body: Body, right: bool, bite: f32, palm: Vec3, fingers: Vec3,
) -> (Vec3, Vec3) {
    let inward = body.rotation * if right { Vec3::X } else { Vec3::NEG_X };
    let raised = body.rotation * Vec3::new(0., 0.95, 0.31).normalize();
    let from = Mat3::from_cols(fingers, palm, fingers.cross(palm));
    let to = Mat3::from_cols(raised, inward, raised.cross(inward));
    let turn = Quat::from_mat3(&(to * from.transpose())).normalize();
    let turn = Quat::IDENTITY.slerp(turn, bite);
    (turn * palm, turn * fingers)
}

#[derive(Debug)]
struct SkinPoint {
    joints: [u8; 4],
    weights: [u8; 4],
    offsets: [Vec3; 4],
}

impl SkinPoint {
    fn new(vertex: &AgentVertex, bind: &[[f32; 3]]) -> Option<Self> {
        if vertex.weights.iter().map(|&w| u16::from(w)).sum::<u16>() != 255 {
            return None;
        }
        let mut offsets = [Vec3::ZERO; 4];
        for (i, offset) in offsets.iter_mut().enumerate() {
            if vertex.weights[i] == 0 {
                continue;
            }
            let j = usize::from(vertex.joints[i]);
            if j >= LIVE_POSE_JOINTS {
                return None;
            }
            *offset = Vec3::from(vertex.pos) - Vec3::from(*bind.get(j)?);
        }
        Some(Self { joints: vertex.joints, weights: vertex.weights, offsets })
    }

    fn skin(&self, pose: &BipPose) -> Vec3 {
        let mut local = Vec3::ZERO;
        for (i, &weight) in self.weights.iter().enumerate() {
            if weight > 0 {
                let j = usize::from(self.joints[i]);
                local += (pose.pos[j] + pose.dq[j] * self.offsets[i]) * (f32::from(weight) / 255.);
            }
        }
        local
    }

    // Match the indexed distal markers audited by the film, including their
    // secondary skin weights. Mesh extrema from an unrelated model or an
    // unindexed vertex must not constrain a hand.
    fn fingertip(
        vertices: &[AgentVertex], indices: &[u32], bind: &[[f32; 3]], base: usize,
    ) -> Option<Self> {
        let distal = base + 2;
        let axis = (Vec3::from(*bind.get(distal)?) - Vec3::from(*bind.get(distal - 1)?))
            .try_normalize()?;
        let vertex = indices.iter().filter_map(|&id| vertices.get(id as usize))
            .filter(|v| v.joints.iter().zip(v.weights).any(|(&j, w)| j as usize == distal && w > 127))
            .max_by(|a, b| Vec3::from(a.pos).dot(axis).total_cmp(&Vec3::from(b.pos).dot(axis)))?;
        if !Vec3::from(vertex.pos).is_finite() {
            return None;
        }
        Self::new(vertex, bind)
    }
}

#[derive(Debug)]
pub(in crate::pose_pool) struct MealFit {
    forward: Vec3,
    lips: Vec<SkinPoint>,
    fingers: [Option<[SkinPoint; 2]>; 2],
}

// The serving is the same horizontal stack of 20-sided prisms as in
// Life47/decor.rs. The first and last faces are at +/-32 mm. Use the
// radius of the layer at the marker, not a generic spherical grip.
fn layer_radius(y: f32) -> f32 {
    match y {
        y if y < -0.016 => 0.088,
        y if y < -0.010 => 0.092,
        y if y < -0.001 => 0.087,
        y if y < 0.005 => 0.089,
        y if y < 0.008 => 0.093,
        y if y < 0.024 => 0.090,
        _ => 0.080,
    }
}

fn serving_surface(point: Vec3, mass_kg: f32) -> Vec3 {
    let portions = (3. - (mass_kg / 0.06).ceil()).clamp(0., 2.);
    let radius = layer_radius(point.y) * (1. - 0.055 * portions);
    let mut closest = Vec3::ZERO;
    let mut distance = f32::INFINITY;
    let mut inside = true;
    let mut a = Vec3::new(radius, point.y, 0.);
    for i in 1..=20 {
        let angle = i as f32 * std::f32::consts::TAU / 20.;
        let b = Vec3::new(radius * angle.cos(), point.y, 0.046 * angle.sin());
        let edge = b - a;
        let delta = point - a;
        inside &= edge.x * delta.z - edge.z * delta.x >= 0.;
        let t = (edge.dot(delta) / edge.length_squared()).clamp(0., 1.);
        let candidate = a + edge * t;
        let d = candidate.distance_squared(point);
        if d < distance {
            closest = candidate;
            distance = d;
        }
        a = b;
    }
    let face = point.with_y(0.032_f32.copysign(point.y));
    if inside && (face.distance_squared(point) <= distance || point.y.abs() >= 0.032) {
        face
    } else {
        closest.with_y(point.y.clamp(-0.032, 0.032))
    }
}

/// The long axis points along the diner, independent of which wall the
/// seat faces. A look towards a friend does not rotate food in the hand.
fn serving_axes(forward: Vec3) -> Mat3 {
    let facing = forward.with_y(0.).normalize_or(Vec3::X);
    Mat3::from_cols(facing, Vec3::Y, facing.cross(Vec3::Y))
}

/// A head can turn independently of the serving. Intersect its approach
/// ray with the actual polygon at the height of each central lip marker.
/// Use the first separating edge for that marker and the farthest such
/// depth across the patch. The sandwich remains in the diner frame.
fn lip_depth(offset: Vec3, forward: Vec3, width: f32) -> f32 {
    let radius = layer_radius(offset.y - LIP_CLEARANCE_M)
        .max(layer_radius(offset.y + LIP_CLEARANCE_M))
        .max(layer_radius(offset.y)) * width;
    let mut depth = f32::INFINITY;
    let mut a = Vec3::X * radius;
    for i in 1..=20 {
        let angle = i as f32 * std::f32::consts::TAU / 20.;
        let b = Vec3::new(radius * angle.cos(), 0., 0.046 * angle.sin());
        let edge = b - a;
        let outward = Vec3::new(edge.z, 0., -edge.x);
        let approach = -outward.dot(forward);
        if approach > 1e-8 {
            let bound = (outward.dot(a - offset) + LIP_CLEARANCE_M * outward.length()) / approach;
            depth = depth.min(bound);
        }
        a = b;
    }
    depth
}

impl MealFit {
    pub(in crate::pose_pool) fn measure(
        lib: &Library, model: u32, mesh: &GpuMesh, bind: &[[f32; 3]],
    ) -> Option<Self> {
        let vertices = mesh_vertices(lib, mesh)?;
        let start = usize::try_from(mesh.base_vertex).ok()?;
        let chart = if lib.meta.metahuman_actor.as_ref().is_some_and(|cast| cast.models.contains(&model)) {
            Some(lib.hero_extra.get(start..start.checked_add(vertices.len())?)?)
        } else {
            None
        };
        let first = mesh.first_index as usize;
        let indices = lib.indices.get(first..first.checked_add(mesh.index_count as usize)?)?;
        Self::from_skin(vertices, indices, bind, chart, lib.generator.is_some())
    }

    fn from_skin(
        vertices: &[AgentVertex], indices: &[u32], bind: &[[f32; 3]],
        chart: Option<&[HeroVertexExtra]>, generated: bool,
    ) -> Option<Self> {
        let left = Vec3::from(*bind.get(J_LEYE)?);
        let right = Vec3::from(*bind.get(J_REYE)?);
        let across = (left - right).try_normalize()?;
        let forward = across.cross(Vec3::Y).try_normalize()?;
        let eye_mid = (left + right) * 0.5;
        let is_lip = |i: usize, vertex: &AgentVertex| {
            if let Some(chart) = chart {
                let Some(extra) = chart.get(i) else { return false };
                let u = f32::from(extra.hd_uv[0]) / 65535.;
                return crate::library::metahuman::lip_surface(extra) && (u - 0.5).abs() < 0.003;
            }
            let role = vertex_role(vertex.tag);
            if role == crate::M_ROLE_LIPS {
                return true;
            }
            // The generated close and ordinary tiers use separate lip
            // swatches in humans.rs, including duplicated UV seam corners.
            let [u, v] = vertex.uv.map(|value| value / 16384);
            generated && matches!((u, v, role),
                (1, 2, crate::M_ROLE_GEAR) | (1, 3, crate::M_ROLE_FACE_SKIN))
        };
        let mut ids = Vec::new();
        for &id in indices {
            let i = id as usize;
            let vertex = vertices.get(i)?;
            let relative = Vec3::from(vertex.pos) - eye_mid;
            if relative.is_finite() && relative.dot(across).abs() < 0.010 && is_lip(i, vertex) {
                ids.push(i);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids.sort_by_key(|&i| vertices[i].pos.map(f32::to_bits));
        ids.dedup_by_key(|i| vertices[*i].pos.map(f32::to_bits));
        if ids.len() < 2 {
            return None;
        }
        let lips = ids.iter().map(|&i| SkinPoint::new(&vertices[i], bind)).collect::<Option<_>>()?;
        let fingers = [J_L_FINGER0, J_R_FINGER0].map(|base| {
            chart?;
            Some([
                SkinPoint::fingertip(vertices, indices, bind, base)?,
                SkinPoint::fingertip(vertices, indices, bind, base + 3)?,
            ])
        });
        Some(Self { forward, lips, fingers })
    }

    /// Fit the two distal markers after the arm blend. Rotate only their
    /// own chains. The solved palm, socket, serving and lip target stay put.
    pub(super) fn grip(
        &self, pose: &mut BipPose, body: Body, right: bool, centre: Vec3,
        bite: f32, mass_kg: f32,
    ) {
        let Some(fingers) = &self.fingers[usize::from(right)] else { return };
        if !centre.is_finite() || !bite.is_finite() || bite <= 0.
            || !mass_kg.is_finite() || mass_kg < 0.
        {
            return;
        }
        // The last 12 g transfer during the dwell, but the last portion
        // remains visible through its final contact sample. Relax on the
        // withdrawal envelope, never on the changing load alone.
        let contact = bite.clamp(0., 1.);
        let axes = serving_axes(body.rotation * self.forward);
        let base = if right { J_R_FINGER0 } else { J_L_FINGER0 };
        for (digit, marker) in fingers.iter().enumerate() {
            let first = base + digit * 3;
            let point = body.world(marker.skin(pose)) - centre;
            if !point.is_finite() || point.length() > 0.16 {
                continue;
            }
            let local_surface = serving_surface(axes.transpose() * point, mass_kg);
            let goal = body.local(centre + axes * local_surface);
            // Small bounded corrections, with a shorter arc at the tip.
            // Limit the accumulated turn, not just the last iteration.
            let mut remaining = [0.65, 0.48, 0.32];
            for _ in 0..4 {
                for i in (0..3).rev() {
                    let joint = first + i;
                    let pivot = pose.pos[joint];
                    let current = marker.skin(pose);
                    if current.distance_squared(goal) < 0.0005_f32.powi(2) {
                        break;
                    }
                    let Some(a) = (current - pivot).try_normalize() else { continue };
                    let Some(b) = (goal - pivot).try_normalize() else { continue };
                    let turn = Quat::from_rotation_arc(a, b);
                    let angle = turn.to_axis_angle().1;
                    if angle < 1e-5 || remaining[i] <= 0. {
                        continue;
                    }
                    let step = (angle * contact).min(remaining[i]);
                    pose.rotate_subtree(joint, Quat::IDENTITY.slerp(turn, step / angle));
                    remaining[i] -= step;
                }
            }
        }
    }

    pub(super) fn target(
        &self, body: Body, pose: &BipPose, hover: Vec3, bite: f32, mass_kg: f32,
    ) -> Vec3 {
        let facing = body.rotation * (pose.dq[J_HEAD] * self.forward);
        let Some(forward) = facing.with_y(0.).try_normalize() else { return hover };
        let mut centre = Vec3::ZERO;
        let mut front = f32::NEG_INFINITY;
        for point in &self.lips {
            let world = body.world(point.skin(pose));
            centre += world;
            front = front.max(world.dot(forward));
        }
        centre /= self.lips.len() as f32;
        let lip = centre + forward * (front - centre.dot(forward));
        let depth = if self.fingers.iter().any(Option::is_some) && mass_kg.is_finite() && mass_kg >= 0. {
            let axes = serving_axes(body.rotation * self.forward).transpose();
            // A mouthful transfers 12 g over the second half of contact.
            // Ease the radius through that transfer instead of jumping at
            // a portion boundary. Even a zero-load final dwell retains
            // the last portion's surface until the hand withdraws.
            let fraction = |boundary: f32| ((boundary - mass_kg) / 0.012_f32).clamp(0., 1.);
            let width = 1. - 0.055 * (fraction(0.132) + fraction(0.072));
            let ray = axes * forward;
            self.lips.iter().map(|point| {
                let offset = axes * (body.world(point.skin(pose)) - lip);
                lip_depth(offset, ray, width)
            }).fold(0., f32::max)
        } else {
            BITE_OFFSET_M
        };
        let target = lip + forward * depth;
        // The controller already eases both halves of the bite. Use the
        // same path in reverse and retain the ordinary hover at zero.
        if target.is_finite() { hover.lerp(target, bite) } else { hover }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npc_live_motion::canonical_bip_bind;
    use crate::pose_pool::{J_JAW, J_NECK};

    #[test]
    fn npc_live_motion_meal_bite_frame_keeps_the_thumb_side_and_reverses() {
        let body = Body {
            origin: Vec3::new(11., 0., -2.),
            rotation: Quat::from_rotation_y(1.3),
            scale: 0.9,
        };
        for right in [true, false] {
            let sign = if right { 1. } else { -1. };
            let palm = body.rotation * Vec3::Z;
            let fingers = body.rotation * Vec3::NEG_X * sign;
            let (end_palm, end_fingers) = grasp_frame(body, right, 1., palm, fingers);
            assert!(end_palm.dot(body.rotation * Vec3::X * sign) > 0.9999);
            assert!(end_fingers.y > 0.94 && end_fingers.dot(palm) > 0.30);
            let mut prior = (palm, fingers);
            for i in 0..=60 {
                let t = i as f32 / 60.;
                let (p, f) = grasp_frame(body, right, t, palm, fingers);
                assert!(p.dot(f).abs() < 1e-5);
                assert!((p.length() - 1.).abs() < 1e-5 && (f.length() - 1.).abs() < 1e-5);
                assert!(p.distance(prior.0) < 0.05 && f.distance(prior.1) < 0.05);
                prior = (p, f);
            }
        }
    }

    #[test]
    fn npc_live_motion_meal_bite_tracks_skin_and_reverses_on_a_turned_head() {
        let mut bind = canonical_bip_bind();
        let eye = Vec3::new(0.01, 1.62, 0.06);
        let across = Quat::from_rotation_y(0.34) * Vec3::X;
        let ahead = across.cross(Vec3::Y);
        bind[J_LEYE] = (eye + across * 0.032).to_array();
        bind[J_REYE] = (eye - across * 0.032).to_array();
        let centre = eye - 0.063 * Vec3::Y + 0.045 * ahead;
        let vertex = |p: Vec3, joint: usize| AgentVertex {
            pos: p.to_array(),
            uv: [20000, 35000],
            tag: crate::tag_with_role(0, 0, crate::M_ROLE_GEAR),
            joints: [joint as u8, J_NECK as u8, 0, 0],
            weights: [240, 15, 0, 0],
            ..Default::default()
        };
        let lower = centre - Vec3::Y * 0.004;
        let upper = centre + Vec3::Y * 0.004 + ahead * 0.002;
        let vertices = [
            vertex(lower, J_JAW), vertex(upper, J_HEAD), vertex(upper, J_HEAD),
            vertex(centre + across * 0.02, J_HEAD), vertex(centre + ahead * 0.06, J_HEAD),
        ];
        let indices = [0, 1, 2, 3, 0, 1];
        let fit = MealFit::from_skin(&vertices, &indices, &bind, None, true).unwrap();
        assert_eq!(fit.lips.len(), 2);
        assert!(MealFit::from_skin(&vertices, &indices, &bind, None, false).is_none());
        let mut pose = BipPose::bind(&bind);
        pose.rotate_subtree(J_NECK, Quat::from_rotation_x(0.17));
        pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(-0.55));
        pose.rotate_subtree(J_JAW, Quat::from_rotation_x(0.21));
        for scale in [0.82, 1.0, 1.2] {
            let body = Body {
                origin: Vec3::new(2., 0.1, -3.), rotation: Quat::from_rotation_y(1.1), scale,
            };
            let skin = |p: Vec3, j: usize| {
                let at = |k: usize| pose.pos[k] + pose.dq[k] * (p - Vec3::from(bind[k]));
                body.world((at(j) * 240. + at(J_NECK) * 15.) / 255.)
            };
            let a = skin(lower, J_JAW);
            let b = skin(upper, J_HEAD);
            let forward = (body.rotation * (pose.dq[J_HEAD] * ahead)).with_y(0.).normalize();
            let hover = body.world(Vec3::new(-0.15, 1.08, 0.31));
            let end = fit.target(body, &pose, hover, 1., 0.18);
            let front = a.dot(forward).max(b.dot(forward));
            assert!((end.dot(forward) - front - BITE_OFFSET_M).abs() < 1e-5);
            assert!((end.y - (a.y + b.y) * 0.5).abs() < 1e-5);
            for t in [0., 0.25, 0.5, 1., 0.5, 0.25, 0.] {
                assert!(fit.target(body, &pose, hover, t, 0.18).distance(hover.lerp(end, t)) < 1e-5);
            }
        }
    }

    #[test]
    fn npc_live_motion_meal_bite_uses_only_valid_fitted_chart_and_weights() {
        let bind = canonical_bip_bind();
        let mut vertices = [AgentVertex {
            pos: [0., 1.55, 0.09], joints: [J_HEAD as u8, 0, 0, 0], weights: [255, 0, 0, 0],
            ..Default::default()
        }; 3];
        vertices[1].pos[1] -= 0.004;
        vertices[2].pos[2] += 0.02;
        let mut chart = [HeroVertexExtra {
            attrs: [0, 0, 0, crate::HERO_ATTR_HAS_HD_UV | crate::M_ROLE_FACE_SKIN as u8],
            hd_uv: [32768, (0.615 * 65535.) as u16],
            ..Default::default()
        }; 3];
        chart[2].hd_uv[1] = (0.50 * 65535.) as u16;
        let fit = MealFit::from_skin(&vertices, &[0, 1, 2], &bind, Some(&chart), false).unwrap();
        assert_eq!(fit.lips.len(), 2);
        vertices[1].joints[0] = 99;
        assert!(MealFit::from_skin(&vertices, &[0, 1, 2], &bind, Some(&chart), false).is_none());
    }

    #[test]
    fn npc_live_motion_meal_grip_uses_the_actual_layer_and_fixed_dimensions() {
        let point = Vec3::new(0.10, 0.006, 0.);
        for (mass, radius) in [(0.18, 0.093), (0.12, 0.093 * 0.945), (0.012, 0.093 * 0.89)] {
            let contact = serving_surface(point, mass);
            assert!((contact.x - radius).abs() < 1e-6 && contact.y == point.y);
        }
        assert_eq!(serving_surface(Vec3::Y * 0.040, 0.18), Vec3::Y * 0.032);
        assert_eq!(serving_surface(Vec3::NEG_Y * 0.040, 0.18), Vec3::NEG_Y * 0.032);
        let marker = Vec3::new(0., 0., -0.072);
        assert!(serving_surface(marker, 0.18).distance(Vec3::NEG_Z * 0.046) < 1e-6);
    }

    #[test]
    fn npc_live_motion_meal_grip_follows_the_diner_across_opposite_and_rotated_seats() {
        for yaw in [0.0_f32, 0.24, 1.57, 2.7, -1.57, -3.14] {
            let front = Quat::from_rotation_y(yaw) * Vec3::Z;
            let axes = serving_axes(front);
            let marker = front * 0.115;
            let near = axes * serving_surface(axes.transpose() * marker, 0.18);
            assert!((near - front * 0.089).length() < 1e-5);
            let marker = axes.z_axis * 0.072;
            let side = axes * serving_surface(axes.transpose() * marker, 0.18);
            assert!((side - axes.z_axis * 0.046).length() < 1e-5);
        }
    }

    #[test]
    fn npc_live_motion_meal_fitted_lips_follow_the_serving_edge_across_turns() {
        let bind = canonical_bip_bind();
        let body = Body { origin: Vec3::new(18., 0., -4.), rotation: Quat::from_rotation_y(1.2), scale: 1. };
        let marker = |pos: Vec3| SkinPoint::new(&AgentVertex {
            pos: pos.to_array(), joints: [J_HEAD as u8, 0, 0, 0],
            weights: [255, 0, 0, 0], ..Default::default()
        }, &bind).unwrap();
        let lip = Vec3::new(0., 1.55, 0.09);
        let fit = MealFit {
            forward: Vec3::Z,
            lips: vec![marker(lip - Vec3::Y * 0.0003), marker(lip + Vec3::Y * 0.0003)],
            fingers: [None, Some([marker(lip), marker(lip)])],
        };
        let axes = serving_axes(body.rotation * Vec3::Z).transpose();
        for yaw in [-0.37, -0.19, 0., 0.19, 0.37] {
            let mut pose = BipPose::bind(&bind);
            pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(yaw));
            let hover = body.world(Vec3::new(-0.14, 1.02, 0.22));
            let mut last = None;
            for mass in [0.18, 0.12, 0.06, 0.012, 0.000001, 0.] {
                let target = fit.target(body, &pose, hover, 1., mass);
                let point = axes * (body.world(fit.lips[0].skin(&pose)) - target);
                let surface = serving_surface(point, mass);
                assert!((0.001..0.003).contains(&point.distance(surface)));
                if mass <= 0.012 && let Some(prev) = last {
                    assert_eq!(target, prev);
                }
                assert_eq!(fit.target(body, &pose, hover, 0., mass), hover);
                last = Some(target);
            }
        }
    }

    #[test]
    fn npc_live_motion_meal_grip_corrects_only_the_indexed_fitted_digits() {
        let mut bind = canonical_bip_bind();
        let body = Body { origin: Vec3::new(1., 0., -2.), rotation: Quat::IDENTITY, scale: 1. };
        let mut vertices = Vec::new();
        for (first, z) in [(J_R_FINGER0, -0.057), (J_R_FINGER0 + 3, 0.040)] {
            for i in 0..3 {
                bind[first + i] = [-0.08 + 0.03 * i as f32, 1., z];
            }
            vertices.push(AgentVertex {
                pos: [0., 1., z], joints: [(first + 2) as u8, 0, 0, 0],
                weights: [255, 0, 0, 0], ..Default::default()
            });
        }
        // A farther but unindexed thumb vertex must not replace the pad.
        vertices.push(AgentVertex { pos: [0.2, 1., -0.057], ..vertices[0] });
        let marker = |base| SkinPoint::fingertip(&vertices, &[0, 1], &bind, base).unwrap();
        let fit = MealFit {
            forward: Vec3::X, lips: Vec::new(),
            fingers: [None, Some([marker(J_R_FINGER0), marker(J_R_FINGER0 + 3)])],
        };
        let mut pose = BipPose::bind(&bind);
        let centre = body.world(Vec3::Y);
        let original = pose.clone();
        fit.grip(&mut pose, body, false, centre, 1., 0.18);
        fit.grip(&mut pose, body, true, centre, 0., 0.18);
        assert_eq!(pose.dq, original.dq);
        fit.grip(&mut pose, body, true, centre, 1., 0.18);
        assert_eq!(pose.pos[..J_R_FINGER0], original.pos[..J_R_FINGER0]);
        assert_eq!(pose.dq[..J_R_FINGER0], original.dq[..J_R_FINGER0]);
        for tip in fit.fingers[1].as_ref().unwrap() {
            let before = body.world(tip.skin(&original)) - centre;
            let after = body.world(tip.skin(&pose)) - centre;
            let goal = serving_surface(before, 0.18);
            assert!(after.distance(goal) < 0.002, "tip {before:?} -> {after:?} wanted {goal:?}");
        }
        let mut held = original.clone();
        fit.grip(&mut held, body, true, centre, 1., 0.012);
        for mass in [0.006, 0.000001, 0.] {
            let mut final_dwell = original.clone();
            fit.grip(&mut final_dwell, body, true, centre, 1., mass);
            assert_eq!(final_dwell.pos, held.pos);
            assert_eq!(final_dwell.dq, held.dq);
        }
    }
}
