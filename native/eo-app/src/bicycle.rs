//! The local commuter and its rider share the rigid body's road datum and crank angle.
use eo_agents::library::Library;
use eo_agents::occupants::{Posture, bicycle_mount_shift};
use eo_agents::{AGENT_PLAYER, GpuAgent};
use eo_player::{Player, bicycle::BicycleRider};
use glam::{DQuat, DVec3};

pub(super) fn saddle_frame(player: &Player, rider: &BicycleRider) -> (DVec3, DQuat) {
    let bicycle = &player.bicycles[rider.index];
    let rot = bicycle.rotation();
    let saddle = bicycle.datum + rot * eo_player::bicycle::SADDLE;
    let t = bicycle_mount_shift(rider.mount_fraction as f32) as f64;
    (
        rider.standing_feet.lerp(saddle, t),
        DQuat::from_rotation_y(rider.standing_yaw).slerp(rot, t),
    )
}

pub fn instances(lib: &Library, player: &Player, visible: bool, out: &mut Vec<GpuAgent>) {
    let Some(model) = lib.meta.bicycle.as_ref() else {
        return;
    };
    let rider = player.bicycle_rider();
    for (index, bike) in player.bicycles.iter().enumerate() {
        let mut body = model.instance(
            bike.datum.as_vec3(),
            bike.rotation().as_quat(),
            bike.paint,
            bike.wheel_angle as f32,
            bike.steer as f32,
            bike.crank_angle as f32,
        );
        if rider.is_some_and(|seated| seated.index == index) {
            body.flags = AGENT_PLAYER;
        }
        out.push(body);
    }
    if !visible || lib.meta.people_models.is_empty() {
        return;
    }
    let Some(rider) = rider else {
        return;
    };
    let bike = &player.bicycles[rider.index];
    let (at, rot) = saddle_frame(player, &rider);
    let mut avatar = GpuAgent {
        pos: at.as_vec3().to_array(),
        rot: rot.as_quat().to_array(),
        model: lib.meta.player_model,
        flags: AGENT_PLAYER,
        scale: 1.0,
        color: u32::MAX,
        ..Default::default()
    };
    if let Some(g) = lib.generator {
        avatar.scale = lib.meta.model_scale(avatar.model) as f32;
        avatar.color = g.player();
    }
    let phase = (bike.crank_angle / std::f64::consts::TAU) as f32;
    let pose = if rider.mount_fraction >= 1.0 {
        Posture::Pedal(phase)
    } else {
        Posture::MountBicycle {
            progress: rider.mount_fraction as f32,
            side: rider.side as f32,
        }
    };
    if pose.apply(lib, &mut avatar) {
        if rider.mount_fraction >= 1.0 {
            model.steer_rider(&mut avatar, bike.steer as f32);
        } else {
            model.mount_rider(lib, &mut avatar, phase, rider.mount_fraction as f32);
        }
        out.push(avatar);
    }
}

pub fn spawn_beside(
    player: &mut Player,
    cw: &mut eo_player::CollisionWorld,
    paint: u32,
) -> anyhow::Result<()> {
    let feet = player.character.feet();
    let facing = DQuat::from_rotation_y(player.yaw);
    for offset in [0.92, -0.92, 1.25, -1.25] {
        let at = feet + facing * DVec3::new(offset, 0.0, 0.24);
        if player.spawn_bicycle(cw, at, player.yaw, paint).is_some() {
            return Ok(());
        }
    }
    anyhow::bail!("no clear space for the bicycle beside the spawn")
}

#[cfg(test)]
mod tests {
    use super::DVec3;
    use eo_player::bicycle as physics;
    use serde_json::Value;

    #[test]
    fn bicycle_contact_points_fit_the_authored_frame() {
        let asset: Value = serde_json::from_str(include_str!(
            "../../../public/assets/bicycles/commuter.provenance.json"
        ))
        .unwrap();
        let point = |name: &str| -> DVec3 {
            let xyz: [f64; 3] = serde_json::from_value(asset["anchors"][name].clone()).unwrap();
            xyz.into()
        };
        assert_eq!(physics::SADDLE, point("saddle"));
        assert_eq!(
            point("frontAxle"),
            DVec3::new(0.0, physics::WHEEL_RADIUS, physics::FRONT_AXLE_Z)
        );
        assert_eq!(
            point("rearAxle"),
            DVec3::new(0.0, physics::WHEEL_RADIUS, physics::REAR_AXLE_Z)
        );
        assert_eq!(physics::WHEELBASE, asset["wheelbaseM"].as_f64().unwrap());
    }
}
