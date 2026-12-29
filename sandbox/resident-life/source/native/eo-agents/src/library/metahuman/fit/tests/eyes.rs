//! Evaluate the installed LOD0 eye surfaces using the same packed deltas
//! and live palette as the camera. All distances are in actor-space metres.
use super::{Library, PathBuf, base};
use crate::morphs::{AK_EYE_BLINK_L, AK_EYE_BLINK_R, SpeechVisemeInput, unpack_morph_delta};
use crate::pose_pool::{J_HEAD, J_LEYE, J_REYE, LiveHeroRequest, LivePosePool};
use crate::{AgentVertex, GpuAgent, HeroFrameOutput, HeroMorphDelta, npc_live_motion};
use eo_sim::output::{NpcRichState, SocialState};
use glam::{Quat, Vec3, Vec4};

fn deltas(lib: &Library, vertex: usize) -> &[HeroMorphDelta] {
    let row = lib.hero_extra[vertex].morph_vertex;
    if row == u32::MAX {
        return &[];
    }
    let header = lib.morph_headers[row as usize];
    let start = header.delta_offset as usize;
    &lib.morph_deltas[start..start + header.delta_count as usize]
}

fn transform(frame: &HeroFrameOutput, joint: usize, p: Vec4) -> Vec3 {
    let rows = &frame.live_bones[3 * joint..];
    Vec3::from_array(std::array::from_fn(|i| Vec4::from(rows[i]).dot(p)))
}

fn deform(lib: &Library, frame: &HeroFrameOutput, index: usize) -> Vec3 {
    let vertex = lib.vertices[index];
    let mut point = Vec3::from(vertex.pos);
    for &delta in deltas(lib, index) {
        let (key, dp, _) = unpack_morph_delta(delta);
        let w = if key & 0x8000 == 0 {
            frame.morph_weights[key as usize]
        } else {
            // EOH2 stores the residual at half closure on the diagonal.
            let a = (key >> 8 & 0x7f) as usize;
            let b = (key & 0xff) as usize;
            let wa = frame.morph_weights[a];
            if a == b {
                4.0 * wa * (1.0 - wa)
            } else {
                wa * frame.morph_weights[b]
            }
        };
        point += dp * w;
    }
    vertex
        .joints
        .into_iter()
        .zip(vertex.weights)
        .filter(|&(_, weight)| weight != 0)
        .map(|(joint, weight)| {
            transform(frame, joint as usize, point.extend(1.0)) * (f32::from(weight) / 255.0)
        })
        .sum()
}

struct Eye {
    upper: usize,
    lower: usize,
    pole: usize,
    center: Vec3,
    joint: usize,
}

impl Eye {
    fn gap_mm(&self, lib: &Library, frame: &HeroFrameOutput) -> f32 {
        let up = transform(frame, J_HEAD, Vec3::Y.extend(0.0));
        let gap = deform(lib, frame, self.upper) - deform(lib, frame, self.lower);
        gap.dot(up) * 1_000.0
    }

    fn direction(&self, lib: &Library, frame: &HeroFrameOutput) -> Vec3 {
        let pivot = transform(frame, self.joint, self.center.extend(1.0));
        let offset = deform(lib, frame, self.pole) - pivot;
        let rest = Vec3::from(lib.vertices[self.pole].pos) - self.center;
        assert!((offset.length() - rest.length()).abs() < 0.00001);
        offset.normalize()
    }
}

fn eye(lib: &Library, model: u32, side: usize) -> Eye {
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let hero = lib
        .meta
        .hero_models
        .iter()
        .find(|h| h.model == model)
        .unwrap();
    let mesh = lib.meshes[hero.lod0_mesh as usize];
    let center = Vec3::from_slice(&[hero.eye_left, hero.eye_right][side]);
    let joint = [J_LEYE, J_REYE][side];
    let controls = [AK_EYE_BLINK_L, AK_EYE_BLINK_R];
    let blink = controls[side] as u16;
    let other = controls[1 - side] as u16;
    let corrective = 0x8000 | (blink << 8) | blink;
    let measured = cast.actor_bind(model).is_some();
    let mut upper = None;
    let mut lower = None;
    let mut pole = None;
    let mut lashes = false;
    let mut shell = false;
    let mut margin = false;
    let mut used = vec![false; hero.vertex_count as usize];
    let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
    for &index in indices.iter().chain(cast.eye_overlay(hero.lod0_mesh)) {
        used[index as usize] = true;
    }
    let pos = |i: usize| Vec3::from(lib.vertices[i].pos);
    for (local, drawn) in used.into_iter().enumerate() {
        if !drawn {
            continue;
        }
        let index = hero.base_vertex as usize + local;
        let v: AgentVertex = lib.vertices[index];
        let attrs = lib.hero_extra[index].attrs;
        let p = pos(index) - center;
        if v.joints[0] as usize == joint {
            assert_eq!(v.weights[0], 255);
            assert!(deltas(lib, index).is_empty());
            assert_eq!(attrs[0], if measured { 156 } else { 150 });
            if pole.is_none_or(|i| pos(i).z < pos(index).z) {
                pole = Some(index);
            }
            continue;
        }
        if p.x.abs() > 0.025 || p.y.abs() > 0.025 || p.z < 0.0 {
            continue;
        }
        let rows = deltas(lib, index);
        let Some(delta) = rows.iter().find(|d| d.shape_and_dx as u16 == blink) else {
            continue;
        };
        match attrs {
            [_, _, _, 0x87] => lashes = true,
            [155, _, _, 0x75] => shell = true,
            [153, _, _, 0x75] => margin = true,
            [_, _, _, 0x11] if p.x.abs() < 0.0015 && p.z > 0.010 => {
                // Narrow strip through the globe. Pick the inner edge
                // of each moving lid, excluding the brow and cheek.
                let dy = unpack_morph_delta(*delta).1.y;
                if dy < -0.007 && upper.is_none_or(|i| pos(i).y > pos(index).y) {
                    upper = Some(index);
                }
                if dy > 0.0005 && lower.is_none_or(|i| pos(i).y < pos(index).y) {
                    lower = Some(index);
                }
            }
            _ => {}
        }
    }
    assert!(lashes);
    assert_eq!((shell, margin), (measured, measured));
    let upper = upper.expect("upper lid");
    let lower = lower.expect("lower lid");
    for i in [upper, lower] {
        assert_eq!(lib.vertices[i].joints[0] as usize, J_HEAD);
        assert_eq!(lib.vertices[i].weights[0], 255);
        let rows = deltas(lib, i);
        assert_eq!(
            rows.iter().any(|d| d.shape_and_dx as u16 == corrective),
            measured
        );
        assert!(!rows.iter().any(|d| d.shape_and_dx as u16 == other));
    }
    Eye {
        upper,
        lower,
        pole: pole.expect("globe"),
        center,
        joint,
    }
}

#[test]
#[ignore = "requires the local EO_METAHUMAN_MIXED collection"]
fn metahuman_mixed_eyes_close_and_track_during_rest_and_speech() {
    let root =
        PathBuf::from(std::env::var_os("EO_METAHUMAN_MIXED").expect("supply EO_METAHUMAN_MIXED"));
    let lib = base(true).with_metahuman_crowd(&root).unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    let mut checked = std::collections::BTreeSet::new();
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            npc_live_motion::set_enabled(self.0);
        }
    }
    let _restore = Restore(npc_live_motion::enabled());
    npc_live_motion::set_enabled(true);
    for (slot, &model) in cast.models.iter().enumerate() {
        let target = cast.target_index(slot).unwrap();
        if !checked.insert(target) {
            continue;
        }
        let eyes = [0, 1].map(|side| eye(&lib, model, side));
        let agent = GpuAgent {
            model,
            scale: 1.,
            rot: Quat::IDENTITY.to_array(),
            clip: crate::CLIP_IDLE,
            ..Default::default()
        };
        let mut pool = LivePosePool::new(1);
        let mut state = NpcRichState {
            citizen_id: 19,
            walker_id: 19,
            ..Default::default()
        };
        let mut gap = [[f32::INFINITY; 2]; 2];
        let mut reopened = [f32::INFINITY; 2];
        let mut asymmetry = 0.0f32;
        let mut look = [[0.0f32; 2]; 2];
        for tick in 0..144 {
            // Seed 19 gives a spontaneous blink around 0.65 s, before
            // the voiced onset at 1 s. Then track a changing fixation.
            let speaking = (60..90).contains(&tick);
            state.behavior.is_speaking = speaking;
            state.social_state = if speaking {
                SocialState::ChatTalk
            } else {
                SocialState::None
            };
            state.look_at_weight = if speaking { 0.0 } else { 1.0 };
            let x = if tick < 90 {
                0.0
            } else if tick < 117 {
                -0.6
            } else {
                0.6
            };
            state.look_at = [x, eyes[0].center.y, 1.5];
            if speaking {
                state.behavior.conversation_partner_pos = state.look_at.map(f64::from);
                let mut speech = SpeechVisemeInput {
                    is_speaking: true,
                    vocal_energy: 0.8,
                    ..Default::default()
                };
                speech.visemes[0] = 0.0;
                speech.visemes[10] = 0.8;
                pool.set_speech_viseme(19, speech);
            } else {
                state.behavior.conversation_partner_pos = [f64::NAN; 3];
                pool.clear_live_cues();
            }
            let request = LiveHeroRequest {
                citizen_key: 19,
                agent_index: 0,
                agent: &agent,
                rich: Some(&state),
                region_origin: [0.; 2],
                dist_to_cam: 2.,
                seated_wheel_local: None,
                seated_steer_rad: 0.,
                ev100: 12.,
                cold_fog: 0.,
                rain_wetness: 0.,
                wind_world: Vec3::ZERO,
                dna: None,
                emit_strands: false,
                pose_override: None,
            };
            let (frame, _) = pool.evaluate(&lib, &[request], f64::from(tick) / 60., |_, _| 0.);
            let instance = frame.instances[0];
            assert_ne!(instance.rig_info[3] & crate::HERO_FLAG_MORPHS, 0);
            let weights = &frame.morph_weights;
            assert_eq!(
                instance.eye_target[3],
                weights[AK_EYE_BLINK_L].max(weights[AK_EYE_BLINK_R])
            );
            assert!(
                weights[25..=32].iter().all(|&w| w == 0.0),
                "double eye rotation"
            );
            asymmetry = asymmetry.max((weights[AK_EYE_BLINK_L] - weights[AK_EYE_BLINK_R]).abs());
            if tick == 89 {
                // Measure the optical axes from the final palette. The two
                // pivots are distinct, so parallel rays miss the partner.
                let partner = Vec3::from(state.look_at);
                let axes = eyes.each_ref().map(|eye| transform(&frame, eye.joint, Vec4::Z));
                let wanted = eyes.each_ref().map(|eye| {
                    let pivot = transform(&frame, eye.joint, eye.center.extend(1.0));
                    (partner - pivot).normalize()
                });
                let actual = axes[0].angle_between(axes[1]);
                let expected = wanted[0].angle_between(wanted[1]);
                assert!(expected > 0.03);
                assert!((actual - expected).abs() < 0.012, "target {target}: convergence {actual}, expected {expected}");
                for side in 0..2 {
                    let miss = axes[side].angle_between(wanted[side]);
                    assert!(miss < 0.07, "target {target}, eye {side} miss {miss}");
                }
            }
            for (side, eye) in eyes.iter().enumerate() {
                let value = eye.gap_mm(&lib, &frame);
                assert!(value.is_finite());
                if tick < 90 {
                    let phase = usize::from(speaking);
                    gap[phase][side] = gap[phase][side].min(value);
                    if tick == 59 || tick == 89 {
                        reopened[phase] = reopened[phase].min(value);
                    }
                }
                if tick == 116 || tick == 143 {
                    look[usize::from(tick == 143)][side] = eye.direction(&lib, &frame).x;
                }
            }
        }
        eprintln!("target {target} gap mm [rest, voiced] {gap:?}, gaze {look:?}");
        assert!(gap[0].iter().all(|&g| g.abs() < 0.35));
        assert!(gap[1].iter().all(|&g| g.abs() < 0.9));
        assert!(reopened.iter().all(|&g| g > 6.));
        assert!(asymmetry > 0.01);
        for side in 0..2 {
            assert!(look[0][side] < -0.12 && look[1][side] > 0.12);
        }
    }
    assert_eq!(checked.len(), 11);
}
