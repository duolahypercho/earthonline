//! Record the published posture, not a target from the motion database.
use super::*;
use eo_agents::pose_pool::{
    InteractionDiagnostics, J_HEAD, J_L_FOOT, J_L_HAND, J_NECK, J_PELVIS, J_R_FOOT, J_R_HAND,
    J_LEYE, J_REYE, J_SPINE, J_SPINE2, live_bind,
};
use eo_sim::output::HeldPropKind;
use std::io::{BufWriter, Write};

pub(super) struct PostureAudit {
    log: BufWriter<std::fs::File>,
    cup: Option<u32>,
    front: Option<[[f32; 5]; 2]>,
}

impl PostureAudit {
    pub fn new(lib: &Library, dir: &Path, front: Option<[[f64; 5]; 2]>) -> Result<Self> {
        Ok(Self {
            front: front.map(|s| s.map(|a| a.map(|v| v as f32))),
            log: BufWriter::new(std::fs::File::create(dir.join("posture.jsonl"))?),
            cup: eo_agents::props::prop_slot(HeldPropKind::CoffeeCup)
                .and_then(|i| lib.meta.handheld_prop_models.get(i))
                .copied(),
        })
    }

    pub fn sample(
        &mut self,
        cast: &Cast,
        frame: &HeroFrameOutput,
        instances: &[GpuAgent],
        pose: &InteractionDiagnostics,
        tick: usize,
        followed: bool,
    ) -> Result<()> {
        let Some(body) = instances.get(pose.agent_index as usize) else {
            return Ok(());
        };
        if !followed && body.speed < 0.10 && pose.object_world.is_none() && pose.gaze_request.is_none() {
            return Ok(());
        }
        let Some(actor) = frame
            .instances
            .iter()
            .find(|h| h.mesh_slice[3] == pose.agent_index)
        else {
            return Ok(());
        };
        let Some(bind) = live_bind(&cast.library, body.model) else {
            return Ok(());
        };
        let origin = Vec3::from_slice(&actor.pos_scale);
        let rot = Quat::from_array(actor.rot);
        let rows = |j: usize, p: Vec4| {
            let start = (actor.rig_info[0] as usize * HERO_MAX_JOINTS + j) * 3;
            Vec3::from_array(std::array::from_fn(|i| {
                Vec4::from(frame.live_bones[start + i]).dot(p)
            }))
        };
        let local = |j: usize| rows(j, Vec3::from(bind[j]).extend(1.)) * actor.pos_scale[3];
        let joint = |j| (origin + rot * local(j)).to_array();
        let gaze = pose.gaze_request.map(|request| {
            let eyes = [J_LEYE, J_REYE];
            serde_json::json!({
                "request":request,
                "shader":actor.eye_target,
                "pivots":eyes.map(joint),
                "directions":eyes.map(|j| (rot*rows(j, Vec4::Z)).to_array()),
                "head":(rot*rows(J_HEAD, Vec4::Z)).to_array(),
            })
        });
        let trunk = local(J_NECK) - local(J_PELVIS);
        let pitch = |v: Vec3| v.z.atan2(v.y).to_degrees();
        let cup = pose.object_world.and_then(|p| {
            instances.iter().find(|a| {
                Some(a.model) == self.cup
                    && Vec3::from(a.pos).distance_squared(p.into()) < 0.002 * 0.002
            })
        });
        // A solved wrist target does not prove the prop reached the draw
        // list. Check the final handset instances independently of the cup.
        let phone = pose.object_world.and_then(|point| {
            let model = cast.library.phone_prop_model()?;
            let mut matches = instances.iter().filter(|a| {
                a.model == model && Vec3::from(a.pos).distance_squared(point.into()) < 0.002 * 0.002
            });
            let first = matches.next()?;
            Some(serde_json::json!({
                "position":first.pos,"rotation":first.rot,"scale":first.scale,
                "instances":1 + matches.count(), "model":model,
                "in_draw_set":cast.library.meta.handheld_prop_models.contains(&model),
            }))
        });
        // Only skin the few actors close enough to touch the wall.
        // These are the same morphs and bone rows used for the image.
        let mut jamb = None;
        if let Some(front) = self.front
            && (origin.z + front[0][3]).abs() <= 1.20
            && let Some(model) = cast.library.models.get(body.model as usize)
        {
            let lib = &cast.library;
            let mesh = &lib.meshes[model.meshes[0] as usize];
            let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
            let n = indices.iter().max().map_or(0, |i| *i as usize + 1);
            let mut closest = f32::INFINITY;
            for absolute in (mesh.base_vertex as usize)..(mesh.base_vertex as usize + n) {
                let pos = origin + rot * (cast.skin(frame, actor, absolute).0 * actor.pos_scale[3]);
                for [left, right, outer, inner, height] in front {
                    if pos.y < 0. || pos.y > height {
                        continue;
                    }
                    let dx = (left - pos.x).max(pos.x - right);
                    let dz = (-inner - pos.z).max(pos.z + outer);
                    let gap = if dx > 0. && dz > 0. { dx.hypot(dz) } else { dx.max(dz) };
                    if gap < closest {
                        closest = gap;
                        let v = &lib.vertices[absolute];
                        let i = (0..v.weights.len()).max_by_key(|&k| v.weights[k]).unwrap();
                        jamb = Some((gap, v.joints[i], pos.to_array()));
                    }
                }
            }
        }
        serde_json::to_writer(
            &mut self.log,
            &serde_json::json!({
                "tick":tick,"cid":pose.citizen_id,"model":body.model,"speed":body.speed,
                "matched":pose.matched_motion,"seat":pose.seat_weight,"gaze":gaze,
                "jamb":jamb,"origin":origin.to_array(),"forward":(rot*Vec3::Z).to_array(),
                "pitch":pitch(trunk),"roll":trunk.x.atan2(trunk.y).to_degrees(),
                "joint_pitch":([J_PELVIS,J_SPINE,J_SPINE2,J_HEAD].map(|j|pitch(rows(j, Vec4::Y)))),
                "pelvis":joint(J_PELVIS),"neck":joint(J_NECK),
                "wrists":[joint(J_L_HAND),joint(J_R_HAND)],"ankles":[joint(J_L_FOOT),joint(J_R_FOOT)],
                "phone":phone, "attached":pose.object_attached,"cup":cup.map(|c| (c.pos,c.rot)), "object":pose.object_id,
            }),
        )?;
        writeln!(self.log)?;
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.log.flush()?;
        Ok(())
    }
}
