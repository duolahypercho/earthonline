//! Optional table servings. The simulation owns the meal and its portions.
//! A served sandwich is either on its registered support or at the final
//! posed grip. It never occupies a generic handheld slot.
use super::{
    AGENT_PLAYER, AgentVertex, CookedBody, GpuAgent, Library, finalize_bounds, mat, pack_normal,
    tag,
};
use crate::pose_pool::InteractionDiagnostics;
use eo_sim::output::ID_NONE;
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

pub use eo_sim::interaction::meal::Serving;

const NAMES: [&str; 3] = [
    "prop-meal-sandwich-full",
    "prop-meal-sandwich-one-eaten",
    "prop-meal-sandwich-two-eaten",
];
const SIDES: u32 = 20;
// Life47/decor.rs and pose_pool/interaction/meal.rs use this same stack.
// Heights and long radii are in metres, tints are authored sRGB.
const LAYERS: [(f32, f32, [u8; 3]); 7] = [
    (0.016, 0.088, [198, 131, 65]),
    (0.006, 0.092, [68, 105, 43]),
    (0.009, 0.087, [165, 56, 34]),
    (0.006, 0.089, [216, 166, 68]),
    (0.003, 0.093, [108, 132, 63]),
    (0.016, 0.090, [212, 151, 71]),
    (0.008, 0.080, [232, 178, 94]),
];

/// Three static variants indexed by the number of portions already eaten.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct Models([u32; 3]);

/// Resolve only a complete set from this library. No per-frame mesh cooking.
pub fn models(lib: &Library) -> Option<Models> {
    let mut ids = [0; 3];
    for (i, name) in NAMES.iter().enumerate() {
        let mut matches = lib
            .meta
            .model_names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.as_str() == *name);
        let (index, _) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        let model = lib.models.get(index)?;
        let mesh = lib.meshes.get(model.meshes[0] as usize)?;
        if mesh.index_count == 0 || model.meshes.iter().any(|&m| m != model.meshes[0]) {
            return None;
        }
        ids[i] = index as u32;
    }
    Some(Models(ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandwich_models_keep_the_exact_layers_and_fixed_short_axis() {
        for portions in 0..3 {
            let body = sandwich(portions);
            assert_eq!(body.materials.len(), 8);
            assert_eq!(body.triangles, 14 * 4 * SIDES);
            assert_eq!(body.opaque.len(), 3 * body.triangles as usize);
            assert!(body.glass.is_empty());
            let size = 1. - 0.055 * f32::from(portions);
            let mut y = -0.032;
            for (layer, (height, radius, _)) in LAYERS.into_iter().enumerate() {
                let start = layer * (4 * SIDES as usize + 2);
                let v = &body.vertices[start..start + 2 * SIDES as usize];
                assert!((v[0].pos[0] - radius * size).abs() < 1e-6);
                assert!((v[0].pos[1] - y).abs() < 1e-6);
                assert!((v[1].pos[1] - y - height).abs() < 1e-6);
                assert!((v[10].pos[2] - 0.046).abs() < 1e-6);
                assert!(v.iter().all(|v| v.tag == tag(layer as u32, 0)));
                y += height;
            }
            assert!((body.min[1] + 0.032).abs() < 1e-6);
            assert!((body.max[1] - 0.0335).abs() < 1e-6);
            assert!((body.max[0] - 0.093 * size).abs() < 1e-6);
            for tri in body.opaque.chunks_exact(3) {
                let [a, b, c] =
                    [tri[0], tri[1], tri[2]].map(|i| Vec3::from(body.vertices[i as usize].pos));
                let normal = (b - a).cross(c - a);
                assert!(normal.length_squared() > 0.);
                if (a.y - b.y).abs() < 1e-7 && (a.y - c.y).abs() < 1e-7 {
                    let offset = tri[0] % (4 * SIDES + 2);
                    assert_eq!(normal.y > 0., offset == 2 * SIDES + 1);
                }
            }
        }
    }

    #[test]
    fn install_is_opt_in_idempotent_and_atomic_at_the_mesh_limit() {
        let mut lib = Library::default();
        assert!(models(&lib).is_none());
        let set = install(&mut lib).unwrap();
        assert_eq!(models(&lib), Some(set));
        assert_eq!(install(&mut lib), Some(set));
        assert_eq!(lib.models.len(), 3);
        assert_eq!(lib.meshes.len(), 3);
        assert!(lib.meta.handheld_prop_models.is_empty());
        let mut full = Library::default();
        full.meshes
            .resize(crate::library::MAX_MESHES - 2, lib.meshes[0]);
        assert!(install(&mut full).is_none());
        assert!(full.models.is_empty() && full.materials.is_empty());
    }

    #[test]
    fn serving_uses_support_heading_or_matching_solved_grip_and_drawn_heading() {
        let models = Models([8, 9, 10]);
        let mut actor = GpuAgent {
            color: 0x7033_4466,
            scale: 1.25,
            rot: Quat::from_rotation_y(0.9).to_array(),
            ..Default::default()
        };
        let origin = [1200., -850.];
        let mut food = Serving {
            object_id: 91,
            citizen_id: 8,
            held: false,
            portions: 1,
            point: [0.5, 0.78, 0.25],
        };
        let mut report = InteractionDiagnostics {
            citizen_id: food.citizen_id,
            object_id: Some(food.object_id),
            hand_weight: 1.,
            hand_world: Some([1200.3, 1.24, -849.5]),
            ..Default::default()
        };
        let plate = emit(models, &actor, origin, 0., food, Some(&report)).unwrap();
        assert_eq!(plate.pos, [1200.5, 0.78, -849.75]);
        assert_eq!(plate.model, 9);
        assert_eq!(plate.scale, 1.);
        assert_eq!(plate.color, 0x70ff_ffff);
        assert!((Quat::from_array(plate.rot) * Vec3::X).distance(Vec3::Z) < 1e-6);
        food.portions = 2;
        food.held = true;
        assert!(emit(models, &actor, origin, 0., food, None).is_none());
        for yaw in [0., 0.5, FRAC_PI_2, -1.7] {
            actor.rot = (Quat::from_rotation_y(yaw) * Quat::from_rotation_x(0.2)).to_array();
            let lifted = emit(models, &actor, origin, yaw + 0.3, food, Some(&report)).unwrap();
            assert_eq!(lifted.pos, report.hand_world.unwrap());
            assert_eq!(lifted.model, 10);
            let long = Quat::from_array(lifted.rot) * Vec3::X;
            assert!(long.distance(Vec3::new(yaw.sin(), 0., yaw.cos())) < 1e-6);
            assert!((Quat::from_array(lifted.rot) * Vec3::Y).distance(Vec3::Y) < 1e-6);
        }
        let rotation = actor.rot;
        actor.rot = [0.; 4];
        assert!(emit(models, &actor, origin, 0., food, Some(&report)).is_none());
        actor.rot = rotation;
        report.object_id = Some(92);
        assert!(emit(models, &actor, origin, 0., food, Some(&report)).is_none());
        report.object_id = Some(food.object_id);
        report.citizen_id += 1;
        assert!(emit(models, &actor, origin, 0., food, Some(&report)).is_none());
        report.citizen_id = food.citizen_id;
        report.hand_world = Some([0., f32::NAN, 0.]);
        assert!(emit(models, &actor, origin, 0., food, Some(&report)).is_none());
        food.held = false;
        food.portions = 3;
        assert!(emit(models, &actor, origin, 0., food, None).is_none());
    }
}

/// Install once, after cache load and before GPU upload. Never install a
/// partial set, even if one or two mesh slots remain.
pub fn install(lib: &mut Library) -> Option<Models> {
    if let Some(existing) = models(lib) {
        return Some(existing);
    }
    if lib.meta.model_names.len() != lib.models.len()
        || lib
            .meta
            .model_names
            .iter()
            .any(|name| NAMES.contains(&name.as_str()))
        || lib.meshes.len() + NAMES.len() > crate::library::MAX_MESHES
    {
        return None;
    }
    let mut ids = [0; 3];
    for (i, name) in NAMES.iter().enumerate() {
        ids[i] = lib.append_static_body(&sandwich(i as u8), name, 0.);
    }
    Some(Models(ids))
}

fn tint(rgb: [u8; 3]) -> crate::AgentMaterial {
    mat(
        rgb.map(|v| crate::srgb_to_linear(f32::from(v) / 255.)),
        0.8,
        0.,
    )
}

fn prism(body: &mut CookedBody, center: Vec3, rx: f32, rz: f32, h: f32, material: u32) {
    let base = body.vertices.len() as u32;
    let dy = Vec3::Y * (0.5 * h);
    let mut vertex = |p: Vec3, normal: Vec3| {
        body.vertices.push(AgentVertex {
            pos: p.to_array(),
            normal: pack_normal(normal),
            tag: tag(material, 0),
            ..Default::default()
        });
    };
    for i in 0..SIDES {
        let (s, c) = (TAU * i as f32 / SIDES as f32).sin_cos();
        let edge = center + Vec3::new(rx * c, 0., rz * s);
        let normal = Vec3::new(c / rx, 0., s / rz).normalize();
        vertex(edge - dy, normal);
        vertex(edge + dy, normal);
    }
    // Separate cap normals so the thin layers retain their crisp edges.
    let caps = base + 2 * SIDES;
    vertex(center - dy, Vec3::NEG_Y);
    vertex(center + dy, Vec3::Y);
    for i in 0..SIDES {
        let (s, c) = (TAU * i as f32 / SIDES as f32).sin_cos();
        let edge = center + Vec3::new(rx * c, 0., rz * s);
        vertex(edge - dy, Vec3::NEG_Y);
        vertex(edge + dy, Vec3::Y);
    }
    for i in 0..SIDES {
        let a = 2 * i;
        let b = 2 * ((i + 1) % SIDES);
        let lo = base + a;
        let next = base + b;
        let cap = caps + 2 + a;
        let next_cap = caps + 2 + b;
        body.opaque.extend_from_slice(&[
            lo,
            lo + 1,
            next + 1,
            lo,
            next + 1,
            next,
            caps,
            cap,
            next_cap,
            caps + 1,
            next_cap + 1,
            cap + 1,
        ]);
    }
    body.triangles += 4 * SIDES;
}

fn sandwich(portions: u8) -> CookedBody {
    let mut body = CookedBody::default();
    let size = 1. - 0.055 * f32::from(portions);
    let mut y = -0.032;
    for (i, (h, radius, color)) in LAYERS.into_iter().enumerate() {
        body.materials.push(tint(color));
        prism(
            &mut body,
            Vec3::Y * (y + h * 0.5),
            radius * size,
            0.046,
            h,
            i as u32,
        );
        y += h;
    }
    body.materials.push(tint([251, 213, 148]));
    for i in 0..7 {
        let t = i as f32 * 1.86;
        let center = Vec3::new(0.055 * size * t.cos(), 0.0327, 0.023 * t.sin());
        prism(
            &mut body,
            center,
            0.003,
            0.0014,
            0.0016,
            LAYERS.len() as u32,
        );
    }
    finalize_bounds(&mut body);
    body
}

/// The caller supplies the current actor's report from this same pose pass,
/// keyed by agent index. The solved grip is already in world coordinates.
/// Never substitute the requested hand target for a missing live grip.
pub fn emit(
    models: Models,
    actor: &GpuAgent,
    origin: [f64; 2],
    yaw: f32,
    serving: Serving,
    report: Option<&InteractionDiagnostics>,
) -> Option<GpuAgent> {
    let model = *models.0.get(usize::from(serving.portions))?;
    if serving.citizen_id == ID_NONE
        || serving.object_id == 0
        || !yaw.is_finite()
        || !serving.point.into_iter().all(f32::is_finite)
    {
        return None;
    }
    let (pos, heading) = if serving.held {
        let report = report?;
        if report.citizen_id != serving.citizen_id
            || report.object_id != Some(serving.object_id)
            || !(0. ..=1.).contains(&report.hand_weight)
            || report.hand_weight == 0.
        {
            return None;
        }
        let rotation = Quat::from_array(actor.rot);
        if !rotation.is_finite() || !rotation.is_normalized() {
            return None;
        }
        let forward = (rotation * Vec3::Z).with_y(0.).try_normalize()?;
        (report.hand_world?, forward.x.atan2(forward.z))
    } else {
        let [x, y, z] = serving.point;
        (
            [
                (origin[0] + f64::from(x)) as f32,
                y,
                (origin[1] + f64::from(z)) as f32,
            ],
            yaw,
        )
    };
    if !pos.into_iter().all(f32::is_finite) {
        return None;
    }
    Some(GpuAgent {
        pos,
        model,
        // Local +X is the long axis. A held portion follows the same
        // horizontal body frame used to place the fingers on its edge.
        rot: Quat::from_rotation_y(heading - FRAC_PI_2).to_array(),
        color: 0x00ff_ffff | (actor.color & 0xff00_0000),
        flags: AGENT_PLAYER | (actor.flags & crate::AGENT_IN_BORE),
        scale: 1.,
        ..Default::default()
    })
}
