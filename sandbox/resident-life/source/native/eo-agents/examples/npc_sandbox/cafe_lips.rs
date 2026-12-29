//! Measure the central lip seam on the published LOD0 skin. The two chart
//! samples are landmarks, not a collision test for the whole mouth.
use super::{Cast, GpuAgent, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, Library, Panel};
use anyhow::{Result, ensure};
use eo_agents::feed::Feeder;
use eo_agents::library::metahuman::lip_surface;
use eo_agents::morphs::{
    AK_JAW_OPEN, AK_MOUTH_LOWER_DOWN_L, AK_MOUTH_LOWER_DOWN_R, AK_MOUTH_UPPER_UP_L, AK_MOUTH_UPPER_UP_R,
    VI_AA, VI_E, VI_I, VI_O, VI_PP, VI_U, unpack_morph_delta,
};
use eo_agents::pose_pool::J_HEAD;
use eo_agents::{HERO_FLAG_MORPHS, HERO_MORPH_COUNT};
use eo_sim::output::{AgentBuffer, ID_NONE};
use glam::{Quat, Vec2, Vec3, Vec4};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Match people_skin_morph.wgsl for the image and the audit. EOH2 keys
/// are not extra channels in the per-actor weight buffer.
pub(super) fn morph_weight(weights: &[f32], key: u16) -> Option<f32> {
    let raw = |i: usize| weights.get(..HERO_MORPH_COUNT)?.get(i).copied();
    if key < 0x8000 {
        return raw(key as usize);
    }
    let a = ((key >> 8) & 0x7f) as usize;
    let b = (key & 0xff) as usize;
    let wa = raw(a)?.clamp(0., 1.);
    Some(if a == b {
        4. * wa * (1. - wa)
    } else {
        wa * raw(b)?.clamp(0., 1.)
    })
}

const CHART: [Vec2; 2] = [Vec2::new(0.5, 0.5746), Vec2::new(0.5, 0.5960)];

fn landmarks(lib: &Library, model: u32) -> Option<[usize; 2]> {
    let hero = lib
        .meta
        .hero_models
        .iter()
        .find(|h| h.model == model && h.has_morphs)?;
    let start = hero.base_vertex as usize;
    let mut nearest = [(f32::INFINITY, 0); 2];
    for i in start..start + hero.vertex_count as usize {
        let extra = lib.hero_extra.get(i)?;
        if !lip_surface(extra) {
            continue;
        }
        let uv = Vec2::from(extra.hd_uv.map(|q| f32::from(q) / 65535.));
        for (target, best) in CHART.into_iter().zip(&mut nearest) {
            let distance = uv.distance_squared(target);
            if distance < best.0 {
                *best = (distance, i);
            }
        }
    }
    // The two landmarks are within one 4096-chart texel on the measured
    // packs. Verify the relative jaw response as well as the UVs.
    if nearest.iter().any(|&(d, _)| d > (1.0f32 / 4096.).powi(2)) {
        return None;
    }
    let pair = nearest.map(|(_, i)| i);
    let jaw_y = |i: usize| {
        let header = lib.morph_headers.get(lib.hero_extra[i].morph_vertex as usize)?;
        let first = header.delta_offset as usize;
        lib.morph_deltas
            .get(first..first + header.delta_count as usize)?
            .iter()
            .copied()
            .map(unpack_morph_delta)
            .find_map(|(key, dp, _)| (key as usize == AK_JAW_OPEN).then_some(dp.y))
    };
    (jaw_y(pair[0])? > jaw_y(pair[1])?).then_some(pair)
}

pub(super) struct LipAudit {
    pairs: BTreeMap<u32, [usize; 2]>,
    log: BufWriter<std::fs::File>,
    recorded: bool,
    saved: [BTreeSet<u32>; 2],
}

impl LipAudit {
    pub fn new(lib: &Library, dir: &Path, recorded: bool) -> Result<Option<Self>> {
        let Some(pack) = &lib.meta.metahuman_actor else {
            return Ok(None);
        };
        let pairs: BTreeMap<_, _> = pack
            .models
            .iter()
            .filter_map(|&model| landmarks(lib, model).map(|pair| (model, pair)))
            .collect();
        ensure!(
            pairs.len() == pack.models.len(),
            "an installed head lacks a validated mouth seam"
        );
        Ok(Some(Self {
            pairs,
            log: BufWriter::new(std::fs::File::create(dir.join("lips.jsonl"))?),
            recorded,
            saved: Default::default(),
        }))
    }

    pub fn flush(&mut self) -> Result<()> {
        self.log.flush()?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        &mut self,
        cast: &Cast,
        feeder: &Feeder,
        buffer: &AgentBuffer,
        instances: &[GpuAgent],
        tick: usize,
        panel: &Panel,
        dir: &Path,
    ) -> Result<()> {
        let frame = &feeder.hero_output;
        for actor in &frame.instances {
            let agent = actor.mesh_slice[3] as usize;
            let model = instances
                .get(agent)
                .ok_or_else(|| anyhow::anyhow!("missing published actor {agent}"))?
                .model;
            let Some(&pair) = self.pairs.get(&model) else {
                continue;
            };
            if actor.rig_info[3] & HERO_FLAG_MORPHS == 0 {
                continue;
            }
            // This visit has one region. Use the feed's identity link even
            // when there is no interaction contact for the speaker.
            let Some(walker) = feeder.walker_slots.iter().find(|w| w.index == agent) else {
                continue;
            };
            let Some(npc) = buffer
                .npc_rich
                .iter()
                .find(|r| r.citizen_id != ID_NONE && u64::from(r.walker_id) == walker.id)
            else {
                continue;
            };
            let cid = npc.citizen_id;
            let Some(cue) = feeder
                .live_speech
                .get(&u64::from(cid))
                .and_then(|c| c.speech_viseme)
                .filter(|v| v.is_speaking)
            else {
                continue;
            };
            let first = actor.mesh_slice[0] as usize;
            let end = first + actor.mesh_slice[1] as usize;
            ensure!(
                pair.iter().all(|i| (first..end).contains(i)),
                "wrong lip mesh for {cid}"
            );

            let slot = actor.rig_info[0] as usize;
            let weights = &frame.morph_weights[slot * HERO_MORPH_WEIGHTS..][..HERO_MORPH_WEIGHTS];
            let scale = actor.pos_scale[3];
            let transform = |j: usize, p: Vec4| {
                let offset = (slot * HERO_MAX_JOINTS + j) * 3;
                let rows = &frame.live_bones[offset..][..3];
                Vec3::from_array(std::array::from_fn(|i| Vec4::from(rows[i]).dot(p)))
            };
            let up = transform(J_HEAD, Vec4::Y).normalize();
            let forward = transform(J_HEAD, Vec4::Z).normalize();
            // Neutral is the same two vertices under this frame's skin
            // matrices, with no morphs. Their neck weights differ slightly.
            let rest = pair.map(|i| {
                let v = &cast.library.vertices[i];
                let mut p = Vec3::ZERO;
                for (joint, w) in v.joints.into_iter().zip(v.weights) {
                    if w != 0 {
                        p += transform(joint as usize, Vec3::from(v.pos).extend(1.)) * (f32::from(w) / 255.);
                    }
                }
                p
            });
            let posed = pair.map(|i| cast.skin(frame, actor, i).0);
            let delta = (posed[0] - posed[1]) * scale;
            let neutral = (rest[0] - rest[1]) * scale;
            ensure!(
                delta.is_finite() && neutral.is_finite() && up.is_finite() && forward.is_finite(),
                "nonfinite lip sample for {cid} at {tick}"
            );

            let pp = cue.visemes[VI_PP];
            let vowel = [VI_AA, VI_E, VI_I, VI_O, VI_U]
                .map(|i| cue.visemes[i])
                .into_iter()
                .fold(0.0f32, f32::max);
            let class = if pp >= 0.8 {
                "bilabial"
            } else if pp <= 0.12 && vowel >= 0.6 {
                "vowel"
            } else {
                "transition"
            };
            let mut image = None;
            if class != "transition" {
                let saved = &mut self.saved[usize::from(class == "vowel")];
                if saved.len() < 3 && saved.insert(cid) {
                    let rot = Quat::from_array(actor.rot);
                    let mouth =
                        Vec3::from_slice(&actor.pos_scale) + rot * ((posed[0] + posed[1]) * (0.5 * scale));
                    let target = mouth + rot * (up * 0.025);
                    let eye = target + rot * (forward * 0.29 + up.cross(forward) * 0.08);
                    let mut detail = panel.detail(eye, target);
                    cast.paint(&mut detail, frame, instances);
                    let name = format!("lips-{cid}-{tick:06}-{class}.png");
                    detail.image().save_png(&dir.join(&name))?;
                    // Keep the actual pose beside these few diagnostic
                    // frames. A rest mesh alone cannot distinguish a skin
                    // break from a hole in the neck of a bent shirt.
                    let begin = slot * HERO_MAX_JOINTS * 3;
                    let end = begin + cast.library.models[model as usize].joints as usize * 3;
                    let palette = dir.join(&name).with_extension("pose.json");
                    serde_json::to_writer(std::fs::File::create(palette)?, &serde_json::json!({
                        "tick":tick, "cid":cid, "model":model, "agent":agent, "slot":slot,
                        "pos_scale":actor.pos_scale, "rotation":actor.rot,
                        "eye":eye.to_array(), "target":target.to_array(),
                        "live_bones":&frame.live_bones[begin..end], "weights":weights,
                    }))?;
                    image = Some(name);
                }
            }
            serde_json::to_writer(
                &mut self.log,
                &serde_json::json!({
                    "tick":tick, "cid":cid, "model":model, "agent":agent, "slot":slot,
                    "walker_id":npc.walker_id, "scale":scale,
                    "source":if self.recorded { "recorded" } else { "text" },
                    "class":class, "image":image, "pp":pp, "vowel":vowel, "visemes":cue.visemes,
                    "cue_jaw":cue.jaw_open, "jaw":weights[AK_JAW_OPEN], "emitted_pp":weights[VI_PP],
                    "upper":[weights[AK_MOUTH_UPPER_UP_L], weights[AK_MOUTH_UPPER_UP_R]],
                    "lower":[weights[AK_MOUTH_LOWER_DOWN_L], weights[AK_MOUTH_LOWER_DOWN_R]],
                    "aperture_m":delta.dot(up), "depth_m":delta.dot(forward), "distance_m":delta.length(),
                    "rest_aperture_m":neutral.dot(up), "rest_depth_m":neutral.dot(forward),
                    "rest_distance_m":neutral.length(),
                    "aperture_delta_m":(delta-neutral).dot(up),
                    "depth_delta_m":(delta-neutral).dot(forward),
                    "distance_delta_m":delta.length()-neutral.length(),
                }),
            )?;
            writeln!(self.log)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lips_follow_single_and_paired_corrective_channels() {
        let mut weights = [0.; HERO_MORPH_WEIGHTS];
        weights[23] = 0.25;
        weights[39] = 0.5;
        assert_eq!(morph_weight(&weights, 23), Some(0.25));
        assert_eq!(morph_weight(&weights, 0x9717), Some(0.75));
        assert_eq!(morph_weight(&weights, 0xa717), Some(0.125));
        assert_eq!(morph_weight(&weights, 0xffff), None);
        weights[23] = -1.;
        assert_eq!(morph_weight(&weights, 0x9717), Some(0.));
        assert_eq!(morph_weight(&weights[..20], 39), None);
    }
}
