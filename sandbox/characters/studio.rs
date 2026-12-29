// SPDX-License-Identifier: Apache-2.0
//! Studio export uses the final opaque reverse-Z buffer. The key never
//! enters the sky, irradiance, reflection probes or exposure history.
use anyhow::{Result, ensure};
use eo_render::{GpuContext, read_mapped, wgpu};

#[path = "studio_floor.rs"]
pub(super) mod floor;
#[path = "studio_treads.rs"]
mod treads;

pub(super) fn install_floor(stage: &mut eo_render::scene::Scene, spec: &super::Session) -> Result<()> {
    let first = spec.shots[0].take.as_ref().context("missing floor profile")?;
    if spec.shots[0].scripted_level() {
        return floor::grid(stage);
    }
    let end = spec.shots.iter().map(|s| s.travel()).fold(0., f64::max);
    treads::install(stage, first, end)
}

// Recenter only the instance and the camera. The fitted skin and local
// joint rotations are identical to a chroma export of the same pose.
pub(super) fn on_floor(
    shot: &super::Shot, agent: &mut GpuAgent, frame: &mut HeroFrameOutput, cam: &mut Camera,
) -> Result<()> {
    let take = shot.take.as_ref().context("missing floor profile")?;
    let travel = shot.travel();
    let delta = [0., take.ground(travel) as f32, travel as f32];
    let actor = &mut frame.instances[0];
    for (i, d) in delta.into_iter().enumerate() {
        agent.pos[i] += d;
        actor.pos_scale[i] += d;
        actor.eye_target[i] += d;
    }
    let y = (take.grade + take.step / RUN) * travel;
    cam.eye += Vec3::new(0., y as f32, travel as f32);
    Ok(())
}

#[path = "studio_switches.rs"]
pub(super) mod switches;
#[path = "studio_anchors.rs"]
mod anchors;
#[path = "studio_fabric.rs"]
pub(super) mod fabric;
#[path = "studio_chart.rs"]
mod chart;
#[path = "studio_shoe_marks.rs"]
mod shoe_marks;
#[path = "studio_markers.rs"]
pub(super) mod markers;

pub struct Matte {
    buffer: wgpu::Buffer,
}

impl Matte {
    pub fn new(device: &wgpu::Device, size: wgpu::Extent3d, depth: &mut wgpu::TextureView) -> Self {
        *depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("studio depth"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: eo_render::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("studio matte"),
                size: u64::from(size.width * size.height * 4),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
        }
    }

    pub fn copy(
        &self,
        enc: &mut wgpu::CommandEncoder,
        depth: &wgpu::TextureView,
        size: wgpu::Extent3d,
    ) {
        enc.copy_texture_to_buffer(
            depth.texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
    }

    pub(super) fn read_depth(&self, ctx: &GpuContext) -> Result<Vec<u8>> {
        read_mapped(ctx, &self.buffer)
    }

    pub fn key(&self, ctx: &GpuContext, rgba: &mut [u8], width: u32) -> Result<()> {
        let depth = self.read_depth(ctx)?;
        apply(rgba, &depth, width as usize)
    }
}

fn apply(rgba: &mut [u8], depth: &[u8], width: usize) -> Result<()> {
    ensure!(rgba.len() == depth.len(), "studio depth size mismatch");
    let height = rgba.len() / (4 * width);
    let mut visible = false;
    for (i, (pixel, z)) in rgba
        .chunks_exact_mut(4)
        .zip(depth.chunks_exact(4))
        .enumerate()
    {
        if f32::from_le_bytes(z.try_into().unwrap()) == 0. {
            pixel.copy_from_slice(&[0, 255, 0, 255]);
        } else {
            visible = true;
            let (x, y) = (i % width, i / width);
            ensure!(
                x >= 2 && y >= 2 && x + 2 < width && y + 2 < height,
                "actor touches frame edge, increase camera distance"
            );
            pixel[3] = 255;
        }
    }
    ensure!(visible, "empty studio frame");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn key_preserves_lit_pixels_and_rejects_clipping() {
        let mut pixels = [81; 100];
        let mut z = [0; 100];
        assert!(apply(&mut pixels.clone(), &z, 5).is_err());
        z[48..52].copy_from_slice(&0.2f32.to_le_bytes());
        apply(&mut pixels, &z, 5).unwrap();
        assert_eq!(&pixels[48..52], &[81, 81, 81, 255]);
        assert_eq!(&pixels[..4], &[0, 255, 0, 255]);
        z[..4].copy_from_slice(&0.2f32.to_le_bytes());
        assert!(apply(&mut pixels, &z, 5).is_err());
    }
}

use anyhow::Context;
#[cfg(test)]
#[path = "studio_blocked.rs"]
mod blocked;
#[path = "studio_film.rs"]
pub(super) mod film;
#[path = "studio_lod.rs"]
mod lod;
#[path = "studio_continuous.rs"]
pub(super) mod continuous;

pub fn skin_geometry(lib: &super::Library, model: u32) -> Result<Value> {
    lod::skin_geometry(lib,model)
}
#[path = "studio_group.rs"]
pub(super) mod group;
#[path = "studio_layer.rs"]
mod layer;
#[path = "studio_level.rs"]
pub(super) mod level;
#[path = "studio_transitions.rs"]
mod transitions;
use eo_agents::{
    GpuAgent, HeroFrameOutput, motion::MotionMeta, pose_pool::JOINT_PARENT, skeleton::JOINTS,
};
use eo_render::camera::Camera;
use glam::{Mat4, Quat, Vec3, Vec4};
use serde_json::{Value, json};

#[path = "studio_cycle_face.rs"]
pub(super) mod cycle_face;

#[derive(Clone, Copy)]
struct StairStop {
    pause: [u32; 3],
    mark: f64,
    free_travel: f64,
}

#[derive(Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Take {
    pub(super) level: Option<level::Route>,
    clip: Option<[usize; 2]>,
    upper: Option<layer::Layer>,
    reaction: Option<group::encounter::Cue>,
    story: Option<Story>,
    pub(super) prop_story: Option<PropStory>,
    // A previous export of this exact performance. Keep file paths in
    // private cards only. The matched pair shares today's GPU resources.
    pub reference_pose: Option<std::path::PathBuf>,
    pub(super) biomechanics: bool,
    pub(super) fit_registered: bool,
    pub(super) cycle: bool,
    // Optional integer 60 Hz period for a repeatable output strip.
    // A contact check at the original sampling rate stays unchanged.
    cycle_ticks: Option<u32>,
    cycle_start: Option<u32>,
    grade: f64,
    pub(super) step: f64,
    source_contact: bool,
    source_brake: bool,
    source_release: bool,
    source_balance: bool,
    // Brake start, ramp length and hold length on the native 60 Hz clock.
    pub(super) pause: Option<[u32; 3]>,
    // A blocked route loses all progress after the last free tick.
    // The ramp then describes recovery, never advance warning.
    pub(super) blocked: bool,
    // Heights in millimetres at 0.25 m intervals, starting at the mark.
    profile_mm: Vec<i16>,
    // Actor-local pitch offsets, left and right, degrees.
    hips: [f32; 2],
    knees: [f32; 2],
    elbows: [f32; 2],
}

// The stage accepts at most 3.6 m/s. Keep the selected stride
// length when viewing a faster recorded run on this stage.
fn base_rate(source:f32, stage:f64)->f64 {
    if source>3.6 { (stage/f64::from(source)).clamp(0.,1.) } else { 1. }
}

pub fn catalogue(m: &MotionMeta) -> Value {
    let mut items = Vec::new();
    for (i, s) in m.styles.iter().enumerate() {
        items.push(
            json!({"name":s.name,"clip":[0,i],"family":"Gait","speed":s.speed,"seconds":s.seconds,
                "base_rate":base_rate(s.speed,3.6),"cycle_frames":m.walk_frames}),
        );
    }
    for (slot, loops) in m.loops.iter().enumerate().skip(1) {
        for (i, l) in loops.iter().enumerate() {
            items.push(
                json!({"name":l.role,"clip":[slot,i],"family":format!("{:?}",l.family),
                "speed":0,"seconds":l.seconds,"transition":l.family.is_transition(),
                "base_rate":1.,"cycle_frames":l.frames}),
            );
        }
    }
    json!(items)
}

const RUN: f64 = 0.32;

#[derive(Clone, Copy, Debug, serde::Deserialize)]
enum PropKind { None, CoffeeSip, CartPush, FilmPhone }

#[derive(Clone, Copy, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct PropStory {
    kind: PropKind,
    begin: u32,
    end: u32,
}

pub(super) fn install_prop_stories(lib: &mut super::Library, spec: &super::Session) -> Result<()> {
    use eo_agents::props;
    let mut checked = [None; props::HANDHELD_PROP_COUNT];
    let root = eo_data::DataPaths::discover()?.repo_root;
    let group_phone = spec.studio_group.as_ref().filter(|group| group.needs_handset())
        .map(|_| eo_sim::output::HeldPropKind::Phone);
    let mut verified_phone = None;
    for kind in spec.shots.iter().filter_map(|s| s.take.as_ref()?.prop_story)
        .map(|cue| cue.held()).chain(group_phone)
    {
        let Some(slot) = props::prop_slot(kind) else { continue };
        if checked[slot].is_some() { continue; }
        // The ordinary installer permits procedural fallbacks. A rehearsal
        // needs the identical verified GLB cook to succeed before installing.
        let name = props::prop_glb_name(kind).context("unregistered rehearsal item")?;
        let body = props::load_prop_glb(&root.join("public/assets/props/handheld").join(name))
            .map_err(|_| anyhow::anyhow!("missing or unverifiable rehearsal item {kind:?}"))?;
        checked[slot] = Some((body.opaque.len(), body.glass.len()));
        if group_phone == Some(kind) { verified_phone = Some((slot, body)); }
    }
    if checked.iter().any(Option::is_some) {
        lib.install_handheld_props(&root);
        if let Some((slot, body)) = verified_phone {
            // append_static_body rebases material IDs. Compare the actual
            // geometry and referenced materials, even on a preinstalled library.
            let id = *lib.meta.handheld_prop_models.get(slot).context("no phone slot")?;
            let model = lib.models.get(id as usize).context("missing registered phone")?;
            let mesh = lib.meshes.get(model.meshes[0] as usize).context("missing phone mesh")?;
            let start = usize::try_from(mesh.base_vertex)?;
            let vertices = lib.vertices.get(start..start + body.vertices.len())
                .context("truncated phone vertices")?;
            let opaque = mesh.first_index as usize;
            let glass = mesh.glass_first as usize;
            ensure!(lib.meta.phone_model == Some(id) && !body.opaque.is_empty()
                && model.meshes.iter().all(|&m| m == model.meshes[0])
                && lib.indices.get(opaque..opaque + body.opaque.len()) == Some(body.opaque.as_slice())
                && lib.indices.get(glass..glass + body.glass.len()) == Some(body.glass.as_slice())
                && vertices.iter().zip(&body.vertices).all(|(&actual, &source)| {
                    let mut expected = source;
                    expected.tag = (source.tag & !0xffff) | (actual.tag & 0xffff);
                    expected == actual && body.materials.get((source.tag & 0xffff) as usize)
                        .is_some_and(|m| Some(m) == lib.materials.get((actual.tag & 0xffff) as usize))
                }), "installed handset differs from verified GLB");
        }
        for (slot, needed) in checked.into_iter().enumerate() {
            if let Some(counts) = needed {
                let mesh = lib.meta.handheld_prop_models.get(slot)
                    .and_then(|&id| lib.models.get(id as usize))
                    .and_then(|model| lib.meshes.get(model.meshes[0] as usize))
                    .context("missing installed rehearsal item")?;
                ensure!((mesh.index_count as usize, mesh.glass_count as usize) == counts
                    && !lib.meta.carry_grip[slot], "mismatched ordinary rehearsal item");
            }
        }
    }
    Ok(())
}

impl PropStory {
    fn held(self) -> eo_sim::output::HeldPropKind {
        use eo_sim::output::HeldPropKind as Held;
        match self.kind {
            PropKind::None => Held::None,
            PropKind::CoffeeSip => Held::CoffeeCup,
            PropKind::CartPush => Held::ShoppingCart,
            PropKind::FilmPhone => Held::Phone,
        }
    }

    fn input(self, key: u64, tick: i64) -> Result<eo_sim::output::NpcRichState> {
        use eo_sim::output::{ID_NONE, NpcActionCue as Cue, NpcActivityHint as Hint,
            NpcReactionKind, NpcRichState};
        let id = u32::try_from(key)?;
        ensure!(id != ID_NONE && self.begin < self.end && self.end <= 900, "invalid prop cue");
        let mut r = NpcRichState { citizen_id: id, walker_id: id, activity_hint: Hint::Idle,
            ..Default::default() };
        if matches!(self.kind, PropKind::None)
            || !(i64::from(self.begin)..=i64::from(self.end)).contains(&tick) { return Ok(r); }
        r.held_prop = self.held();
        r.behavior.action_phase = (tick - i64::from(self.begin)) as f32 / (self.end - self.begin) as f32;
        r.behavior.action_cue = match self.kind {
            PropKind::CoffeeSip => { r.activity_hint = Hint::DrinkCoffee; Cue::CoffeeSip }
            PropKind::CartPush => { r.activity_hint = Hint::ShopPushCart; Cue::CartPush }
            PropKind::FilmPhone => {
                // The feed selects Photo. The raised live arms require the
                // separate reaction, as in the native NPC sandbox.
                r.behavior.reaction = NpcReactionKind::PauseInspectOrFilm;
                Cue::FilmPhone
            }
            PropKind::None => unreachable!(),
        };
        Ok(r)
    }

    pub(super) fn drive(self, m: &MotionMeta, a: &mut GpuAgent, key: u64, tick: i64, time: f64)
        -> Result<eo_sim::output::NpcRichState>
    {
        use eo_agents::motion::{Family, walker_key};
        use eo_sim::output::HeldPropKind;
        let r = self.input(key, tick)?;
        if r.held_prop == HeldPropKind::None { return Ok(r); }
        let family = if matches!(self.kind, PropKind::FilmPhone) {
            Family::Photo
        } else {
            MotionMeta::rich_standing_family(&r).context("unresolved native prop family")?
        };
        // The keyed feed draw without its fallback to an unrelated family.
        // Keep the controller's anim, steer, root and feet for a moving cart.
        let (slot, index) = m.pick_loop(family, &walker_key(r.walker_id))
            .context("required native prop role is absent")?;
        let seconds = m.loop_seconds(slot, index);
        ensure!(seconds.is_finite() && seconds > 0. && m.loops[slot][index].frames > 0
            && m.looped(slot), "invalid native prop clock");
        a.clip = slot as u32;
        a.clip_phase = m.clip_phase(slot, index, time / seconds);
        Ok(r)
    }

    pub(super) fn publish(self, lib: &super::Library, a: &GpuAgent, rich: &eo_sim::output::NpcRichState,
        hands: eo_agents::props::LiveHands, out: &mut Value) -> Result<Option<GpuAgent>>
    {
        use eo_sim::output::HeldPropKind;
        let b = &rich.behavior;
        let held = rich.held_prop;
        let active = held != HeldPropKind::None;
        let mut event = json!({
            "requested_kind":format!("{:?}", self.kind), "kind":format!("{:?}", b.action_cue),
            "begin":self.begin, "end":self.end, "phase":b.action_phase, "active":active,
            "held_prop":format!("{held:?}"), "reaction":format!("{:?}", b.reaction),
            "mode":match self.kind {
                PropKind::CoffeeSip => "carry_only", PropKind::CartPush => "rolling_cart",
                PropKind::FilmPhone => "paired_filming", PropKind::None => "control",
            },
            "item":Value::Null,
        });
        let emitted = if active {
            let prop = eo_agents::props::emit_handheld_prop(lib, a, held, Some(&hands), a.pos[1])
                .context("native prop emission failed")?;
            ensure!(prop.model != eo_agents::NO_MESH && prop.scale.is_finite() && prop.scale > 0.
                && prop.rot.iter().chain(&prop.pos).all(|x| x.is_finite())
                && hands.left.wrist.is_finite() && hands.right.wrist.is_finite(),
                "invalid live prop transform");
            let source = super::baked_source(lib, a.clip as usize, a.clip_phase)?;
            event["role"] = source["loop"].clone();
            event["clip"] = json!(a.clip);
            event["clip_phase"] = json!(a.clip_phase);
            event["wrists_m"] = json!([hands.left.wrist.to_array(), hands.right.wrist.to_array()]);
            event["item"] = json!({
                "model":prop.model, "pos_m":prop.pos, "rot_xyzw":prop.rot, "scale":prop.scale,
                "attachment":if held == HeldPropKind::ShoppingCart { "floor" } else { "live_hands" },
                "gpu_agent_sha256":eo_assets::glb::sha256_hex(bytemuck::bytes_of(&prop)),
            });
            Some(prop)
        } else { None };
        out["scripted_prop"] = event;
        Ok(emitted)
    }
}

// An isolated body rehearsal. The native action layer owns all joint
// motion, its blend-in and the residual movement after release.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Story {
    #[serde(deserialize_with = "story_kind")]
    kind: eo_sim::output::NpcActionCue,
    begin: u32,
    end: u32,
}

fn story_kind<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<eo_sim::output::NpcActionCue, D::Error> {
    use eo_sim::output::NpcActionCue as Cue;
    let label = <String as serde::Deserialize>::deserialize(input)?;
    Ok(match label.as_str() {
        "None" => Cue::None,
        "WallLean" => Cue::WallLean,
        "SmokePuff" => Cue::SmokePuff,
        "UnhousedSit" => Cue::UnhousedSit,
        "BuskerPlay" => Cue::BuskerPlay,
        "AudienceClap" => Cue::AudienceClap,
        "ShoveRecoil" => Cue::ShoveRecoil,
        "PushBack" => Cue::PushBack,
        "BrawlGuard" => Cue::BrawlGuard,
        "BrawlWindup" => Cue::BrawlWindup,
        "BrawlStrike" => Cue::BrawlStrike,
        "HandsUpSurrender" => Cue::HandsUpSurrender,
        "CrouchCover" => Cue::CrouchCover,
        "CarDoorStruggle" => Cue::CarDoorStruggle,
        "CurbTumble" => Cue::CurbTumble,
        "Dial911" => Cue::Dial911,
        "BrandishThreat" => Cue::BrandishThreat,
        "PanicCower" => Cue::PanicCower,
        _ => return Err(serde::de::Error::custom("expected a supported solo body action")),
    })
}

impl Take {
    pub(super) fn uses_story(&self) -> bool {
        self.story.is_some()
    }

    pub(super) fn validate_story_shot(&self, shot: &super::Shot) -> Result<()> {
        if let Some(cue) = self.prop_story {
            let walking = (0.78..=1.54).contains(&shot.speed);
            let pace = match cue.kind {
                PropKind::CartPush => walking,
                PropKind::None => walking || shot.speed == 0.,
                _ => shot.speed == 0.,
            };
            ensure!(pace && shot.heading_deg == 0. && shot.partner.is_none()
                && shot.speech.is_none() && shot.speech_path.is_none() && !shot.follow_eyes
                && shot.diagnostic_weights.is_none(), "invalid solo prop controller or edits");
        }
        if self.uses_story() {
            ensure!(shot.speed == 0. && shot.heading_deg == 0. && shot.partner.is_none()
                    && shot.speech.is_none() && shot.speech_path.is_none() && !shot.follow_eyes
                    && shot.diagnostic_weights.is_none(),
                    "a solo story needs NPC Wait without a partner, speech or facial edits");
        }
        Ok(())
    }

    fn validate_story(&self, spec: &super::Session, story: &Story) -> Result<()> {
        ensure!(story.begin < story.end && story.end <= 900, "invalid solo story interval");
        ensure!(spec.subjects.len() == 1 && spec.live_motion && !spec.hero_locomotion
                && !spec.studio_transitions && spec.studio_group.is_none() && !spec.surface_only
                && spec.subjects[0].performance.citizen_key < u64::from(eo_sim::output::ID_NONE)
                && self.level.is_none() && self.clip.is_none() && self.upper.is_none()
                && self.reaction.is_none() && self.flat_cycle_footing() && !self.blocked
                && !self.source_contact && !self.source_release && !self.source_balance
                && !self.source_brake && !self.fit_registered && !self.cycle
                && self.cycle_ticks.is_none() && self.cycle_start.is_none()
                && self.hips == [0.; 2] && self.knees == [0.; 2] && self.elbows == [0.; 2],
                "a solo story needs one unedited live Resident on flat ground");
        Ok(())
    }

    pub(super) fn drive_story(
        &self, tick: i64, key: u64, rotation: [f32; 4], time: f64, proof: Option<&mut Value>,
    ) -> Result<eo_sim::output::NpcRichState> {
        use eo_sim::output::{ID_NONE, NpcActionCue as Cue, NpcActivityHint, NpcRichState};
        let story = self.story.as_ref().context("missing solo story")?;
        let citizen_id = u32::try_from(key)?;
        ensure!(citizen_id != ID_NONE, "missing solo story citizen");
        // The actor, idle hint and identity persist through warmup, control and release.
        let mut rich = NpcRichState {
            walker_id: 0, citizen_id, activity_hint: NpcActivityHint::Idle,
            ..Default::default()
        };
        let b = &mut rich.behavior;
        let (start, end) = (i64::from(story.begin), i64::from(story.end));
        if story.kind != Cue::None && (start..=end).contains(&tick) {
            // eo-sim stories.rs uses bounded elapsed / stage duration. One interval is
            // one stage. The native resolver still uses continuous time for cyclic poses.
            b.action_cue = story.kind;
            b.action_phase = (tick - start) as f32 / (end - start) as f32;
            match story.kind {
                Cue::SmokePuff => b.smoke_phase = b.action_phase.rem_euclid(1.),
                Cue::ShoveRecoil => {
                    // Fixed backward impulse along world -Z for a +Z facing actor.
                    // Use the story director's floor values in eo-sim life.rs.
                    b.action_dir_xz = [0., -1.];
                    b.shove_pain = 0.75;
                }
                Cue::PanicCower => b.fear_terror = 0.88,
                _ => {}
            }
        }
        if let Some(out) = proof {
            // Resolve the same input, rotation and clock as LivePosePool::evaluate.
            // This is the commanded target. Measure realized motion from the final pose.
            let resolved = eo_agents::pose_pool::action_choreography_from_behavior(
                b, Quat::from_array(rotation).normalize(), time,
            );
            ensure!(resolved.is_active() == (b.action_cue != Cue::None),
                    "unsupported native story action");
            let (variant, parameters) = match serde_json::to_value(resolved)? {
                Value::String(s) if s == "None" => (s, Value::Null),
                Value::Object(map) if map.len() == 1 => {
                    map.into_iter().next().context("missing native action")?
                }
                _ => anyhow::bail!("unknown native action representation"),
            };
            out["scripted_story"] = json!({
                "requested_kind": format!("{:?}", story.kind),
                "kind": format!("{:?}", b.action_cue),
                "begin": story.begin, "end": story.end, "phase": b.action_phase,
                "variant": variant, "parameters": parameters, "smoke_phase": b.smoke_phase,
                "action_dir_xz": b.action_dir_xz, "shove_pain": b.shove_pain,
                "fear_terror": b.fear_terror, "held_prop": format!("{:?}", rich.held_prop),
                "missing_phone": story.kind == Cue::Dial911,
            });
        }
        Ok(rich)
    }
}

#[cfg(test)]
mod story_tests {
    use super::*;

    fn card(kind: &str) -> Value {
        json!({"story":{"kind":kind, "begin":5, "end":11}})
    }

    fn wait() -> super::super::Session {
        serde_json::from_value(json!({
            "studio":true, "live_motion":true, "people_motions":true,
            "width":512,"height":512,
            "subjects":[{"name":"actor-1","actor":"actor","fit":"fit","hair":"test",
                "performance":{"citizen_key":307,"stride_phase":0.2,"start_tick":17}}],
            "shots":[{"name":"s","full":true,"hour":12.0,"side_deg":0.0,
                "distance_m":6.0,"fov_deg":22.0,"tick":8,"speed":0.0}]
        })).unwrap()
    }

    #[test]
    fn prop_cues_use_ordinary_held_items_and_only_film_pairs_a_reaction() {
        use eo_sim::output::{HeldPropKind as Held, NpcReactionKind as Reaction};
        let mut spec = wait();
        spec.studio_activities = true;
        for (kind, held, reaction, speed) in [
            ("CoffeeSip", Held::CoffeeCup, Reaction::None, 0.),
            ("CartPush", Held::ShoppingCart, Reaction::None, 1.05),
            ("FilmPhone", Held::Phone, Reaction::PauseInspectOrFilm, 0.),
            ("None", Held::None, Reaction::None, 0.),
        ] {
            let take: Take = serde_json::from_value(json!({
                "prop_story":{"kind":kind,"begin":5,"end":11}
            })).unwrap();
            spec.shots[0].speed = speed;
            take.validate(&spec).unwrap();
            take.validate_story_shot(&spec.shots[0]).unwrap();
            assert!(!take.uses_story() && !take.batch_inputs(speed));
            let cue = take.prop_story.unwrap();
            for tick in [-1, 4, 5, 8, 11, 12] {
                let r = cue.input(307, tick).unwrap();
                let on = (5..=11).contains(&tick) && held != Held::None;
                assert_eq!(r.held_prop, if on { held } else { Held::None });
                assert_eq!(r.behavior.reaction, if on { reaction } else { Reaction::None });
                assert_eq!(format!("{:?}", r.behavior.action_cue), if on { kind } else { "None" });
                assert_eq!(r.behavior.action_phase, if on { (tick-5) as f32 / 6. } else { 0. });
                assert!(!eo_agents::pose_pool::action_choreography_from_behavior(
                    &r.behavior, Quat::IDENTITY, 1.).is_active());
            }
        }
    }

    #[test]
    fn ordinary_props_emit_from_live_sockets_or_floor_with_verified_models() {
        use eo_agents::{pose_pool::{BipPose, apply_prop_upper_body_layer_with_bind}, props};
        let mut spec = wait();
        let mut lib = super::super::Library::default();
        let bind = eo_agents::npc_live_motion::canonical_bip_bind();
        for kind in ["CartPush", "CoffeeSip", "FilmPhone"] {
            let take: Take = serde_json::from_value(json!({
                "prop_story":{"kind":kind,"begin":5,"end":11}
            })).unwrap();
            let held = take.prop_story.unwrap().held();
            spec.shots[0].take = Some(take);
            install_prop_stories(&mut lib, &spec).unwrap();
            let actor = GpuAgent { scale:1., rot:Quat::IDENTITY.to_array(), color:u32::MAX,
                speed:if kind == "CartPush" { 1.05 } else { 0. }, ..Default::default() };
            let mut pose = BipPose::bind(&bind);
            apply_prop_upper_body_layer_with_bind(&mut pose, Some(&bind), held, actor.speed);
            let hand = |right| pose.hand_socket_world(Vec3::ZERO, Quat::IDENTITY, 1., right);
            let hands = props::LiveHands { left:hand(false), right:hand(true) };
            let item = props::emit_handheld_prop(&lib, &actor, held, Some(&hands), 0.).unwrap();
            assert_eq!(item.model, lib.meta.handheld_prop_models[props::prop_slot(held).unwrap()]);
            assert!(item.pos.iter().chain(&item.rot).all(|n| n.is_finite()));
            if kind == "CartPush" {
                assert_eq!(item.pos, [0., 0., 0.44]);
            } else {
                assert!(Vec3::from(item.pos).distance(hands.right.wrist) < 0.20);
            }
        }
    }

    #[test]
    fn prop_rehearsal_rejects_conflicts_missing_roles_and_wrong_pace() {
        let mut spec = wait();
        let mut row = json!({"prop_story":{"kind":"CartPush","begin":5,"end":11}});
        let take: Take = serde_json::from_value(row.clone()).unwrap();
        assert!(take.validate(&spec).is_err());
        spec.studio_activities = true;
        assert!(take.validate_story_shot(&spec.shots[0]).is_err());
        let cue = take.prop_story.unwrap();
        assert!(cue.drive(&MotionMeta::default(), &mut GpuAgent::default(), 307, 5, 1.).is_err());
        row["story"] = card("WallLean")["story"].clone();
        let conflict: Take = serde_json::from_value(row.clone()).unwrap();
        assert!(conflict.validate(&spec).is_err());
        row["prop_story"]["kind"] = json!("WallLean");
        assert!(serde_json::from_value::<Take>(row).is_err());
    }

    #[test]
    fn story_ids_and_controls_use_the_native_resolver() {
        let spec = wait();
        assert!(!Take::default().uses_story());
        for (name, target) in [
            ("None", "None"),
            ("WallLean", "WallLeanRelaxed"),
            ("SmokePuff", "SmokePuffIdle"),
            ("UnhousedSit", "UnhousedSitRest"),
            ("BuskerPlay", "BuskerPlay"),
            ("AudienceClap", "AudienceClap"),
            ("ShoveRecoil", "ShoveRecoil"),
            ("PushBack", "PushBack"),
            ("BrawlGuard", "BrawlGuard"),
            ("BrawlWindup", "BrawlWindup"),
            ("BrawlStrike", "BrawlStrike"),
            ("HandsUpSurrender", "HandsUpSurrender"),
            ("CrouchCover", "CrouchTakeCover"),
            ("CarDoorStruggle", "CarDoorStruggle"),
            ("CurbTumble", "CurbTumble"),
            ("Dial911", "Dial911Covert"),
            ("BrandishThreat", "BrawlGuard"),
            ("PanicCower", "CrouchTakeCover"),
        ] {
            let take: Take = serde_json::from_value(card(name)).unwrap();
            take.validate(&spec).unwrap();
            take.validate_story_shot(&spec.shots[0]).unwrap();
            assert!(take.uses_story() && !take.uses_reaction() && !take.batch_inputs(0.));
            for tick in [-77_i64, -1, 4, 5, 8, 11, 12, 900] {
                let mut out = json!({});
                let time = (tick + 77) as f64 / 60.;
                let rich = take.drive_story(tick, 307, Quat::IDENTITY.to_array(), time, Some(&mut out)).unwrap();
                let active = name != "None" && (5..=11).contains(&tick);
                let expected = if active { name } else { "None" };
                let p = &out["scripted_story"];
                assert_eq!(rich.citizen_id, 307);
                assert_eq!(rich.activity_hint, eo_sim::output::NpcActivityHint::Idle);
                assert_eq!(format!("{:?}", rich.behavior.action_cue), expected);
                assert_eq!(p["requested_kind"], name);
                assert_eq!(p["kind"], expected);
                assert_eq!(p["variant"], if active { target } else { "None" });
                assert_eq!(p["parameters"].is_object(), active);
                assert_eq!(p["phase"], json!(if active { (tick - 5) as f32 / 6. } else { 0. }));
                assert_eq!(p["held_prop"], "None");
                assert_eq!(p["missing_phone"], name == "Dial911");
                assert!(out.get("scripted_reaction").is_none());
                if active && tick == 8 {
                    match name {
                        "ShoveRecoil" => {
                            assert_eq!(p["parameters"]["dir_local_xz"], json!([0., -1.]));
                            assert_eq!(p["parameters"]["intensity"], json!(0.75));
                        }
                        "SmokePuff" => assert_eq!(p["smoke_phase"], json!(0.5)),
                        "AudienceClap" => assert_eq!(p["parameters"]["phase"], json!(time as f32)),
                        "PanicCower" => assert_eq!(p["fear_terror"], json!(0.88_f32)),
                        _ => {}
                    }
                }
            }
        }
    }

    #[test]
    fn story_rejects_occupied_and_incompatible_inputs() {
        let row = card("AudienceClap");
        let mut spec = wait();
        for (field, value) in [
            ("kind", json!("CoffeeSip")), ("kind", json!("CartPush")),
            ("kind", json!("FilmPhone")), ("kind", json!("WarmGreet")),
            ("kind", json!(7)), ("begin", json!(-1)), ("begin", json!(5.5)),
            ("end", json!(5)), ("end", json!(901)), ("target", json!(1)),
        ] {
            let mut bad = row.clone();
            bad["story"][field] = value;
            if let Ok(take) = serde_json::from_value::<Take>(bad) {
                assert!(take.validate(&spec).is_err(), "{field}");
            }
        }
        for (field, value) in [
            ("reaction", json!({"kind":"None","begin":1,"end":3})),
            ("clip", json!([1,0])), ("level", json!("steady")), ("cycle", json!(true)),
            ("reference_pose", json!("prior")), ("hips", json!([0,1])),
            ("elbows", json!([1,0])), ("knees", json!([1,0])),
            ("source_contact", json!(true)), ("grade", json!(0.12)), ("step", json!(0.15)),
            ("upper", json!({"clip":[3,3],"weight":1.,"rate":1.,"offset":0.,
                   "fade_in":0.,"fade_out":0.,"start_tick":0,"end_tick":90})),
        ] {
            let mut bad = row.clone();
            bad[field] = value;
            let take: Take = serde_json::from_value(bad).unwrap();
            assert!(take.validate(&spec).is_err(), "{field}");
        }
        let take: Take = serde_json::from_value(row).unwrap();
        spec.shots[0].speed = 1.3;
        assert!(take.validate_story_shot(&spec.shots[0]).is_err());
        spec.shots[0].speed = 0.;
        spec.shots[0].partner = Some(super::super::Partner { eye_m: [0.,1.6,1.], engagement: 0. });
        assert!(take.validate_story_shot(&spec.shots[0]).is_err());
        for key in [u64::from(u32::MAX), u64::MAX] {
            spec.subjects[0].performance.citizen_key = key;
            assert!(take.validate(&spec).is_err());
            assert!(take.drive_story(0,key,Quat::IDENTITY.to_array(),0.,None).is_err());
        }
    }
}

impl Take {
    pub(super) fn batch_inputs(&self, speed: f64) -> bool {
        if self.uses_story() || self.prop_story.is_some() { return false; }
        if self.grade != 0. || self.step != 0. || !self.profile_mm.is_empty()
            || self.reference_pose.is_some() || self.pause.is_some() || self.blocked
            || self.source_contact || self.source_brake || self.source_balance || self.source_release
            || self.cycle || self.cycle_ticks.is_some() || self.hips != [0.; 2]
            || self.knees != [0.; 2] || self.elbows != [0.; 2]
        {
            return false;
        }
        match self.level {
            Some(route) => route.scripted() && self.biomechanics && !self.fit_registered
                && self.clip.is_none() && (0.78..=1.54).contains(&speed),
            // fit_registered selects fitting of the registered loop. Either
            // setting is safe when the complete recipe is constant.
            None => speed == 0. && !self.biomechanics
                && self.clip.is_some_and(|[slot, _]| slot != 0),
        }
    }

    pub(super) fn batch_families(&self, m: &MotionMeta, upper: Option<[usize; 2]>) -> bool {
        use eo_agents::motion::Family::*;
        // Slot numbers can address different roles in the expanded palette.
        // Require free body actions, with no props, furniture or transitions.
        let free = |[slot, index]: [usize; 2]| {
            slot != 0 && m.loops.get(slot).and_then(|v| v.get(index)).is_some_and(|lp| {
                lp.frames > 0 && lp.seconds.is_finite() && lp.seconds > 0.
                    && matches!(lp.family,
                        Idle | Wait | Talk | Listen | Wave | Point | Sit | LieBack | LieSide
                        | LieStomach | SitLounge | AngryTalk | AngryListen | AngryIdle
                        | Deny | Accept | Laugh | Shrug | Nervous)
            })
        };
        self.upper.is_some() == upper.is_some()
            && self.clip.is_none_or(free) && upper.is_none_or(free)
    }

    pub(super) fn same_surface(&self, other: &Self) -> bool {
        self.grade == other.grade && self.step == other.step && self.profile_mm == other.profile_mm
            && self.level == other.level
    }

    pub(super) fn face_tail(&self, tick: u32, warmup: u32) -> Option<cycle_face::Tail> {
        cycle_face::Tail::new(self.cycle_start?, self.cycle_ticks?, tick, warmup)
    }

    pub(super) fn uses_reaction(&self) -> bool {
        self.reaction.is_some()
    }

    pub(super) fn drive_reaction(
        &self, tick:i64, key:u64, proof:Option<&mut serde_json::Value>,
    ) -> Result<Option<eo_sim::output::NpcRichState>> {
        self.reaction.as_ref().map(|cue| cue.solo(i32::try_from(tick)?, key, proof)).transpose()
    }

    pub fn validate(&self, spec: &super::Session) -> Result<()> {
        if let Some(cue) = self.prop_story {
            // Reuse the solo restrictions without mapping a prop to a body action.
            self.validate_story(spec, &Story {
                kind: eo_sim::output::NpcActionCue::None, begin: cue.begin, end: cue.end,
            })?;
            ensure!(self.story.is_none() && spec.studio_activities && !spec.studio_floor
                && !spec.studio_markers && !spec.studio_suit,
                "an ordinary prop rehearsal needs an isolated activity take");
        }
        if let Some(story) = &self.story {
            self.validate_story(spec, story)?;
        }
        if let Some(cue) = &self.reaction {
            cue.solo_interval()?;
            ensure!(spec.live_motion && !spec.hero_locomotion && !spec.studio_transitions
                    && spec.studio_group.is_none() && !spec.surface_only
                    && self.biomechanics && self.clip.is_none() && self.upper.is_none()
                    && self.level.is_none_or(|r| !r.scripted()) && self.flat_cycle_footing()
                    && !self.fit_registered && !self.source_contact && !self.source_brake
                    && !self.source_balance && !self.source_release && !self.cycle
                    && self.cycle_ticks.is_none() && self.hips == [0.; 2]
                    && self.knees == [0.; 2] && self.elbows == [0.; 2],
                    "an individual NPC reaction requires a free fitted steady walk");
        }
        ensure!(self.cycle_start.is_none_or(|start| start <= 900
            && self.cycle_ticks.is_some() && spec.studio && !spec.studio_floor),
            "a facial loop requires an aligned chroma cycle");
        if self.level.is_some() {
            ensure!(
                self.biomechanics && spec.live_motion && !spec.hero_locomotion
                    && self.grade == 0. && self.step == 0. && self.profile_mm.is_empty()
                    && self.reference_pose.is_none() && self.clip.is_none()
                    && !self.source_contact && !self.source_brake
                    && !self.source_balance && !self.source_release
                    && self.pause.is_none() && !self.cycle && !self.fit_registered && self.cycle_ticks.is_none() && !self.blocked
                    && self.elbows == [0.;2] && self.hips == [0.;2] && self.knees == [0.;2],
                "a level route uses unedited fitted NPC walking"
            );
        }
        if !self.profile_mm.is_empty() {
            ensure!(self.profile_mm.first() == Some(&0) && (2..=256).contains(&self.profile_mm.len())
                && self.profile_mm.windows(2).all(|p| p[0].abs_diff(p[1]) <= 85)
                && self.step == 0. && self.grade == 0. && self.reference_pose.is_none(),
                "invalid longitudinal walking profile");
        }
        ensure!(!self.cycle || (self.fit_registered && self.upper.is_none()
            && self.grade==0. && self.step==0. && self.profile_mm.is_empty()),
            "a registered cycle requires a flat unlayered motion");
        ensure!(self.cycle_ticks.is_none_or(|n| self.cycle
            && matches!(self.clip,Some([0,_])) && (2..=119).contains(&n)),
            "whole tick playback requires a registered base gait cycle");
        ensure!(!self.fit_registered || self.clip.is_some(),"expected a registered source");
        ensure!(!self.blocked || self.pause.is_some(), "blocked stairs need a stop interval");
        if let Some([start, ramp, hold]) = self.pause {
            ensure!(start <= 900 && (10..=120).contains(&ramp) && (1..=600).contains(&hold)
                && self.step != 0. && self.reference_pose.is_none() && self.clip.is_none()
                && !self.source_contact,
                "pause requires a fitted stair walk and finite braking interval");
        }
        if let Some(upper) = &self.upper {
            ensure!(self.reference_pose.is_none() && !spec.studio_transitions,
                "use a sampled lower motion for an upper-body blend");
            upper.validate()?;
        }
        if self.reference_pose.is_some() {
            ensure!(
                !spec.studio_poses_only
                    && !spec.hero_locomotion
                    && spec.live_motion
                    && self.clip.is_none()
                    && self.grade == 0.
                    && self.step == 0.
                    && self.hips == [0.; 2]
                    && self.knees == [0.; 2]
                    && self.elbows == [0.; 2],
                "replay a saved live walk on a flat studio stage without edits"
            );
        }
        ensure!(
            spec.studio && spec.people_motions && (!spec.hero_locomotion || self.clip.is_none()),
            "take requires the studio and verified palette"
        );
        ensure!(
            self.grade.abs() <= 0.35
                && self.step.abs() <= 0.2
                && self.grade * self.step == 0.
                && self
                    .hips
                    .iter()
                    .chain(&self.knees)
                    .chain(&self.elbows)
                    .all(|x| x.abs() <= 90.),
            "invalid terrain or joint angle"
        );
        Ok(())
    }
    pub(super) fn flat_cycle_footing(&self) -> bool {
        self.grade == 0. && self.step == 0. && self.profile_mm.is_empty()
            && self.pause.is_none() && self.reference_pose.is_none()
    }

    pub(super) fn fit_walk(&self, speed: f64) -> bool {
        !self.source_contact && self.clip.is_none() && (0.15..2.6).contains(&speed)
    }

    pub(super) fn gait(&self, controller: &eo_agents::locomotion::LocomotionState, speed: f64)
        -> eo_agents::pose_pool::biomechanics::Gait
    {
        let mut gait = eo_agents::pose_pool::biomechanics::Gait::for_motion(
            controller, speed, self.grade, (self.step != 0.).then_some((self.step, RUN)), speed >= 2.6,
        );
        if !self.profile_mm.is_empty() {
            gait.movement = "uneven";
            gait.level_walk = false;
        }
        gait
    }

    pub(super) fn valid_stair_cruise(&self, cruise: f64, trial: bool) -> bool {
        if self.pause.is_none() || (cruise - 0.64).abs() < 1e-6 {
            return true;
        }
        trial && (cruise == 1.30 || cruise == 1.35) && self.biomechanics
            && self.step.abs() == 0.15 && self.grade == 0. && self.profile_mm.is_empty()
            && self.clip.is_none() && self.upper.is_none()
            && self.reference_pose.is_none() && !self.cycle && self.cycle_ticks.is_none()
            && !self.source_balance && !self.source_brake && !self.source_release
            && !self.source_contact && !self.fit_registered
            && self.hips == [0.; 2] && self.knees == [0.; 2] && self.elbows == [0.; 2]
    }

    fn stair_stop(&self, cruise: f64) -> Option<StairStop> {
        let pause @ [start, ramp, _] = self.pause?;
        // Take::route is already authoritative for the actual root and the
        // acceleration passed to the controller. Use its plateau for both
        // the landing and the arm phase, including a blocked swing.
        let mark = self.route(i64::from(start + ramp), cruise).0;
        Some(StairStop { pause, mark, free_travel: f64::from(ramp) * cruise / 60. })
    }

    // Blocking freezes travel immediately. The free arm layer can still
    // finish its incoming swing. This cubic adds the pre-stop tangent
    // to the original hanging-pose blend and rejoins it at zero velocity.
    fn stair_arm_carry(&self, elapsed: f64, span: f64, cruise: f64) -> f64 {
        let duration = span.min(8.);
        if !self.blocked || self.source_brake || elapsed <= 0. || elapsed >= duration {
            return 0.;
        }
        // One cycle covers two treads at the pre-interruption speed.
        let cycles_per_tick = cruise / (60. * 2. * RUN);
        let remaining = 1. - elapsed / duration;
        cycles_per_tick * elapsed * remaining * remaining
    }

    pub(super) fn stairs(
        &self,
        pool: &mut eo_agents::pose_pool::LivePosePool,
        lib: &eo_agents::library::Library,
        key: u64,
        distance: f64,
        travel: f64,
        cruise: f64,
        motion: (f64, f64),
        tick: i64,
        receipt: Option<&mut Value>,
    ) -> Result<()> {
        let (speed, accel) = motion;
        if !self.profile_mm.is_empty() && self.fit_walk(speed) {
            if self.source_release {
                pool.fit_walk_profile(key);
            } else {
                pool.fit_walk_grid(key, -travel, 0.25);
            }
        }
        if !self.source_release && (self.pause.is_some() || self.fit_walk(speed)) {
            pool.roll_walk_foot(key);
        }
        if self.step == 0. || (self.pause.is_none() && !self.fit_walk(speed)) {
            return Ok(());
        }
        pool.set_stair_flight(key, distance, RUN, self.step);
        if !self.source_release && !self.source_balance {
            pool.balance_stair_walk(key);
        }
        let stop = self.stair_stop(cruise);
        if let Some(StairStop { pause: [start, ramp, _], mark, free_travel }) = stop {
            let progress = (tick - i64::from(start)) as f64 / f64::from(ramp);
            if !self.blocked || progress > 0. {
                pool.plan_stair_stop(key, mark, progress.clamp(0., 1.));
                if self.blocked {
                    pool.interrupt_stair_step(key, free_travel);
                }
            }
        }
        if self.upper.as_ref().is_none_or(|action| action.fitted_wave(lib)) {
            // A regular flight takes two treads per arm cycle. Use the
            // registered neutral walk for the free hand swing. An explicit upper
            // take always owns its own clock, including the fade edges.
            let m = &lib.meta.motion;
            let style = "Neutral";
            let index = m.styles.iter().position(|s| s.name == style).context("missing stair gait")?;
            // The loop reaches the left-arm maximum near turn
            // 0.44. The lead shoe is on a different tread on the way down.
            let offset = if self.step > 0. { 0.375 } else { 0.195 };
            let mut cycles = distance / (2. * RUN) + offset;
            let mut weight = 1.;
            if let Some(StairStop { pause: [start, ramp, hold], mark, .. }) = stop {
                // Retain the arm layer through the controller's stop match.
                // Let the hands swing toward the next hanging pose during
                // braking. Blend a little of the breathing pose at rest.
                let arrival = mark / (2. * RUN) + offset;
                let hanging = 0.19 + ((arrival - 0.19) * 2.).round() * 0.5;
                let elapsed = (tick - i64::from(start)) as f64;
                let span = f64::from(ramp);
                let rise = if self.blocked {
                    elapsed / span
                } else {
                    elapsed / (span + 0.40 * f64::from(hold))
                };
                let fall = (span * 2. + f64::from(hold) - elapsed) / span;
                let u = rise.min(fall).clamp(0., 1.);
                let blend = u * u * (3. - 2. * u);
                if self.source_brake {
                    // Matched arm comparison on the same fitted steps.
                    let v = (speed / cruise).clamp(0., 1.) as f32;
                    weight = v * v * (3. - 2. * v);
                } else {
                    cycles += (hanging - arrival) * blend;
                    if self.blocked {
                        cycles += self.stair_arm_carry(elapsed, span, cruise);
                    }
                    weight -= (0.14 * blend) as f32;
                }
            }
            let swing = eo_agents::pose_pool::UpperMotion::sample(m, [0, index], 0., cycles, weight)
                .context("invalid stair arm phase")?;
            pool.set_upper_motion(key, Some(swing));
            if let Some(proof) = receipt {
                if let Some(plan) = stop && (cruise - 0.64).abs() >= 1e-6 {
                    let (z, v, a) = self.route(tick, cruise);
                    ensure!((distance-z).abs() < 1e-9 && speed == v && accel == a,
                        "controller and stair route disagree at tick {tick}");
                    proof["stair_clock"] = json!({
                        "tick":tick, "cruise_m_s":cruise, "distance_m":distance,
                        "speed_m_s":speed, "accel_m_s2":accel, "mark_m":plan.mark,
                        "blocked":self.blocked, "ramp_cruise_m":plan.free_travel
                    });
                }
                proof["stair_arms"] = json!({"style":style, "phase":swing.phase(),
                    "source":super::baked_source(lib, 0, swing.phase())?});
            }
        }
        Ok(())
    }

    /// The keyed actor stays at the stage mark. Follow the continuous
    /// slope of the flight as the floor camera does, even when the
    /// contact origin changes by a full riser between adjacent samples.
    pub(super) fn stair_stage_y(&self, travel: f64) -> f32 {
        if self.step == 0. {
            return 0.;
        }
        (self.ground(travel) - (self.grade + self.step / RUN) * travel) as f32
    }

    pub fn ground(&self, z: f64) -> f64 {
        if self.profile_mm.is_empty() {
            self.grade * z + self.step * (z / RUN + 0.5).floor()
        } else {
            self.profile(z)
        }
    }
    pub fn layer(
        &self,
        pool: &mut eo_agents::pose_pool::LivePosePool,
        lib: &eo_agents::library::Library,
        citizen: u64,
        tick: i64,
        receipt: Option<&mut Value>,
    ) -> Result<()> {
        if let Some(upper) = &self.upper {
            upper.update(pool, lib, citizen, tick, receipt)?;
        }
        Ok(())
    }
    pub fn select(
        &self,
        m: &MotionMeta,
        a: &mut GpuAgent,
        t: f64,
        phase: f64,
        elapsed: f64,
    ) -> Result<()> {
        match self.clip {
            None => (),
            Some([0, i]) => {
                let s = m.styles.get(i).context("unknown gait")?;
                a.steer = 2.;
                let cycle = if let Some(n)=self.cycle_ticks {
                    let speed=f64::from(s.speed)*f64::from(s.seconds)*60./f64::from(n);
                    ensure!((speed-f64::from(a.speed)).abs()<1e-5 && speed<=3.60001,
                            "whole tick speed changes the registered stride");
                    t*60./f64::from(n)
                }else{
                    t*base_rate(s.speed, f64::from(a.speed))/f64::from(s.seconds)
                };
                a.anim = m.walk_anim(i, cycle+phase);
            }
            Some([slot, i]) => {
                let l = m
                    .loops
                    .get(slot)
                    .and_then(|v| v.get(i))
                    .context("unknown behavior")?;
                a.steer = 1.;
                a.clip = slot as u32;
                let duration = f64::from(l.seconds);
                a.clip_phase = if l.family.is_transition() {
                    m.clip_phase_clamped(slot, i, elapsed / duration)
                } else {
                    m.clip_phase(slot, i, t / duration)
                };
            }
        }
        Ok(())
    }
    pub(super) fn clock(&self, motion:&MotionMeta, speed:f32) -> Option<Value> {
        let [slot,index]=self.clip?;
        if slot==0 {
            let style=motion.styles.get(index)?;
            let captured=base_rate(style.speed,f64::from(speed));
            let period=self.cycle_ticks.map_or(f64::from(style.seconds)/captured,|n|f64::from(n)/60.);
            let rate=f64::from(style.seconds)/period;
            Some(json!({"source_m_s":style.speed,"stage_m_s":speed,"base_rate":rate,
                "period_s":period,"cycle_ticks":self.cycle_ticks, "cadence_spm":120./period,"travel_per_cycle_m":period*f64::from(speed)}))
        } else {
            let action=motion.loops.get(slot)?.get(index)?;
            Some(json!({"period_s":action.seconds,"transition":action.family.is_transition(),"base_rate":1.}))
        }
    }
    pub fn adjust(&self, bind: &[[f32; 3]], frame: &mut HeroFrameOutput) {
        for (root, angle) in [
            (47, self.hips[0]),
            (51, self.hips[1]),
            (48, self.knees[0]),
            (52, self.knees[1]),
            (11, self.elbows[0]),
            (30, self.elbows[1]),
        ] {
            if angle == 0. {
                continue;
            }
            let pivot = local(bind, frame, root);
            let transform = Mat4::from_translation(pivot)
                * Mat4::from_rotation_x(angle.to_radians())
                * Mat4::from_translation(-pivot);
            let mut affected = [false; 55];
            for j in root..55 {
                affected[j] = j == root || JOINT_PARENT[j].is_some_and(|p| affected[p]);
                if affected[j] {
                    let rows = &mut frame.live_bones[3 * j..3 * j + 3];
                    let old =
                        Mat4::from_cols_array_2d(&[rows[0], rows[1], rows[2], [0., 0., 0., 1.]])
                            .transpose();
                    rows.copy_from_slice(&(transform * old).transpose().to_cols_array_2d()[..3]);
                }
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct Reference {
    tick: u32,
    speed_m_s: f64,
    heading_deg: f32,
    model: u32,
    live_motion: bool,
    fit: String,
    manifest: String,
    rot_xyzw: [f32; 4],
    pos_scale: [f32; 4],
    skin_rows: Vec<[f32; 4]>,
    motion: Value,
}

pub fn replay(
    path: &std::path::Path,
    lib: &super::Library,
    model: u32,
    shot: &super::Shot,
    frame: &mut HeroFrameOutput,
    proof: &mut Value,
) -> Result<()> {
    let cast = lib
        .meta
        .metahuman_actor
        .as_ref()
        .context("missing fitted cast")?;
    let saved: Reference = serde_json::from_slice(&std::fs::read(path)?)?;
    let inst = &frame.instances[0];
    ensure!(
        saved.model == model
            && saved.manifest == cast.manifest_sha256
            && cast.fit_sha256.as_ref() == Some(&saved.fit)
            && saved.tick == shot.tick
            && saved.speed_m_s == shot.speed
            && saved.heading_deg == shot.heading_deg
            && saved.live_motion
            && saved.rot_xyzw == inst.rot
            && saved.pos_scale == inst.pos_scale,
        "reference actor, transform or tick changed"
    );
    ensure!(
        saved.skin_rows.len() == frame.live_bones.len()
            && saved.skin_rows.iter().flatten().all(|v| v.is_finite())
            && saved.motion["pose_rows_sha256"]
                == eo_assets::glb::sha256_hex(bytemuck::cast_slice(&saved.skin_rows)),
        "invalid reference palette"
    );
    // Compare both receipts after the same JSON float round trip.
    let current: Value = serde_json::from_slice(&serde_json::to_vec(proof)?)?;
    for key in [
        "controller",
        "performance",
        "walk_weight",
        "first",
        "second",
    ] {
        ensure!(
            saved.motion.get(key) == current.get(key),
            "reference motion mismatch: {key}"
        );
    }
    frame.live_bones = saved.skin_rows;
    *proof = saved.motion;
    Ok(())
}

fn local(bind: &[[f32; 3]], frame: &HeroFrameOutput, j: usize) -> Vec3 {
    let p = Vec3::from(bind[j]).extend(1.);
    Vec3::from_array(std::array::from_fn(|k| {
        Vec4::from_array(frame.live_bones[3 * j + k]).dot(p)
    }))
}

pub fn trace(
    bind: &[[f32; 3]],
    frame: &HeroFrameOutput,
    cam: &Camera,
    take: Option<&Take>,
    travel: f64,
) -> Value {
    let inst = &frame.instances[0];
    let scale = inst.pos_scale[3];
    let world = |j| {
        Vec3::from_slice(&inst.pos_scale)
            + Quat::from_array(inst.rot) * (local(bind, frame, j) * scale)
    };
    let mut joints = vec![];
    for (j, (_, name)) in JOINTS.iter().enumerate() {
        let p = world(j);
        let q = cam.view_proj() * p.extend(1.);
        let uv = [0.5 + 0.5 * q.x / q.w, 0.5 - 0.5 * q.y / q.w];
        let error = JOINT_PARENT[j].map(|k| {
            p.distance(world(k)) - scale * Vec3::from(bind[j]).distance(Vec3::from(bind[k]))
        });
        let ground = take.map_or(0., |a| a.ground(f64::from(p.z) + travel) - a.ground(travel));
        joints.push(
            json!({"name":name,"parent":JOINT_PARENT[j],"xyz":p.to_array(),"uv":uv,
            "stretch":error,"clearance":p.y-scale*bind[j][1]-ground as f32,"ground":ground}),
        );
    }
    json!(joints)
}

// Use the indexed LOD0 vertices and contact band of eo-agents'
// check_drawn_tread. Joint height relative to bind alone cannot tell
// whether a rolling shoe has a heel or toe touching the ground.
fn tread(
    lib: &super::Library,
    model: u32,
    bind: &[[f32; 3]],
    frame: &HeroFrameOutput,
    take: Option<&Take>,
    travel: f64,
) -> Result<Value> {
    let mesh = lib.meshes[lib.models[model as usize].meshes[0] as usize];
    let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
    let inst = &frame.instances[0];
    let rot = Quat::from_array(inst.rot);
    let origin = Vec3::from_slice(&inst.pos_scale);
    let mut low = [f64::INFINITY; 2];
    let mut touching = [Vec::new(), Vec::new()];
    let mut seen = std::collections::BTreeSet::new();
    for &id in indices {
        let v = &lib.vertices[mesh.base_vertex as usize + id as usize];
        if eo_agents::vertex_role(v.tag) != eo_agents::M_ROLE_CLOTH
            || v.pos[1] >= bind[48][1]
            || !seen.insert(id)
        {
            continue;
        }
        let mut skin = Vec3::ZERO;
        let point = Vec3::from(v.pos).extend(1.);
        for (j, w) in v.joints.into_iter().zip(v.weights) {
            if w == 0 {
                continue;
            }
            let rows = &frame.live_bones[3 * j as usize..];
            let q = Vec3::from_array(std::array::from_fn(|k| Vec4::from(rows[k]).dot(point)));
            skin += q * (f32::from(w) / 255.);
        }
        let p = origin + rot * (skin * inst.pos_scale[3]);
        ensure!(p.is_finite(), "non-finite shoe vertex");
        let ground = take.map_or(0., |a| a.ground(f64::from(p.z) + travel) - a.ground(travel));
        let gap = f64::from(p.y) - ground;
        let side = usize::from(v.pos[0] < 0.);
        low[side] = low[side].min(gap);
        if gap <= 1e-5 {
            touching[side].push((id, p.to_array()));
        }
    }
    ensure!(
        low.iter().all(|x| x.is_finite()),
        "missing indexed fitted footwear"
    );
    Ok(json!({"low_m":low, "touching":touching, "vertices_checked":seen.len()}))
}

/// Record the same final parent-local angles as the ensemble replay.
pub fn local_rotations(bind: &[[f32; 3]], frame: &HeroFrameOutput) -> Result<Value> {
    let pose = transitions::Pose::read(bind, frame)?;
    Ok(json!(pose.relative.map(|q| q.to_array()).to_vec()))
}

/// Read the shoe mesh that the renderer actually selected for this frame.
pub fn drawn_sole(
    lib: &super::Library,
    model: u32,
    bind: &[[f32; 3]],
    frame: &HeroFrameOutput,
    take: Option<&Take>,
    travel: f64,
    base: u32,
) -> Result<Value> {
    let meshes = lod::measure(lib, model, bind, frame, take, travel)?;
    let drawn = ["lod0", "lod1"].into_iter()
        .find(|key| meshes[*key]["base_vertex"] == base)
        .context("studio draw does not match either fitted shoe mesh")?;
    let mesh = &meshes[drawn];
    let mut sole = json!({
        "mesh": drawn, "low_m": mesh["low_m"], "heel_m": mesh["heel_low_m"],
        "surface_low_m": mesh.get("surface_low_m"),
        "placement": mesh.get("placement"),
        "touching": mesh["touching"], "heel_points": mesh["heel_points"],
        "material":mesh["material"], "foot_columns":mesh["foot_columns"],
        "base_vertex":mesh["base_vertex"],"vertex_count":mesh["vertex_count"],
        "vertex_set_sha256":mesh["vertex_set_sha256"],
        "forefoot_points": mesh["forefoot_points"],
        "forefoot_m": mesh["forefoot_low_m"], "posed_sha256": mesh["posed_sha256"]
    });
    if let Some(edges) = mesh.get("edge_contacts") {
        sole["edge_contacts"] = edges.clone();
    }
    Ok(sole)
}

/// Independent simulation replay without a renderer. Include the exact
/// padded palette that the motion hash covers, plus the instance transform.
pub fn export_poses(spec: &super::Session, out: &std::path::Path) -> Result<()> {
    if spec.studio_transitions {
        return transitions::export(spec, out);
    }
    for person in &spec.subjects {
        let lib = person.library(spec)?;
        let cast = lib.meta.metahuman_actor.as_ref().context("missing actor")?;
        let model = *cast.models.first().context("empty cast")?;
        let bind = cast.actor_bind(model).context("missing fitted rest")?;
        let geometry=skin_geometry(&lib,model)?;
        let dir = out.join(&person.name);
        std::fs::create_dir(&dir)?;
        let mut film = super::level_film(spec, &lib, model, person.performance)?.map(Vec::into_iter);
        for shot in &spec.shots {
            let (agent, frame, motion) = if let Some(samples) = &mut film {
                samples.next().context("missing level export frame")?
            } else {
                super::perform(&lib, shot, model, person.performance)?
            };
            let (eyes, _) = super::face_frame(bind, &frame)?;
            let mut cam = super::camera(
                &lib,
                model,
                shot,
                spec.width as f32 / spec.height as f32,
                eyes,
            )?;
            let inst = &frame.instances[0];
            if shot.scripted_level() {
                cam.eye += Vec3::from_slice(&inst.pos_scale);
            }
            let travel = shot.travel();
            let mut meshes = if spec.people_motions
                && (spec.live_motion || spec.hero_locomotion)
                && cast.portrait_mesh_for(model).is_some()
            {
                Some(lod::measure(
                    &lib,
                    model,
                    bind,
                    &frame,
                    shot.take.as_ref(),
                    travel,
                )?)
            } else {
                None
            };
            if let Some(info) = &mut meshes {
                for id in ["lod0","lod1"] {
                    info[id]["skin_geometry_sha256"]=geometry[id].clone();
                }
            }
            let mut receipt = json!({
                "subject":person.name, "name":shot.name, "model":model, "tick":shot.tick,
                "speed_m_s":shot.speed, "heading_deg":shot.heading_deg, "live_motion":spec.live_motion,
                "fit":cast.fit_sha256, "manifest":cast.manifest_sha256, "motion":motion,
                "scale":agent.scale, "pos_scale":inst.pos_scale, "rot_xyzw":inst.rot,
                "skin_rows":frame.live_bones, "pose_rows":frame.live_bones.len(),
                "local_xyzw":transitions::Pose::read(bind,&frame)?.relative.map(|q|q.to_array()).to_vec(),
                "joints":trace(bind,&frame,&cam,shot.take.as_ref(),travel),
                "tread":tread(&lib,model,bind,&frame,shot.take.as_ref(),travel)?,
                "tread_lods":meshes,
            });
            if shot.scripted_level() && let Some(step) = shot.level_sample(i64::from(shot.tick)) {
                receipt["route_offset"] = json!([0., 0., 0.]);
                receipt["camera_heading_deg"] = json!(shot.heading_deg);
                receipt["level_origin_m"] = json!(&inst.pos_scale[..3]);
                receipt["heading_deg"] = json!(step.heading_rad.to_degrees());
                receipt["speed_m_s"] = json!(step.speed_m_s);
            }
            if let Some(take) = &shot.take
                && (take.pause.is_some() || !take.profile_mm.is_empty())
            {
                let (_, speed, accel) = take.route(i64::from(shot.tick), shot.speed);
                receipt["route_offset"] = json!([0., take.ground(travel), travel]);
                receipt["speed_m_s"] = json!(speed);
                receipt["accel_m_s2"] = json!(accel);
            }
            if let Some(take) = &shot.take && take.biomechanics && !shot.scripted_level()
                && receipt.get("route_offset").is_none()
            {
                receipt["route_offset"] = json!([0., take.ground(travel), travel]);
            }
            std::fs::write(
                dir.join(format!("{}.json", shot.name)),
                serde_json::to_vec(&receipt)?,
            )?;
        }
    }
    Ok(())
}

impl super::Shot {
    pub(super) fn level_sample(&self, tick: i64) -> Option<level::Sample> {
        Some(self.take.as_ref()?.level?.sample(tick, self.speed))
    }

    pub(super) fn scripted_level(&self) -> bool {
        self.take.as_ref().and_then(|t| t.level).is_some_and(|r|r.scripted())
    }

    pub(super) fn travel(&self) -> f64 {
        if self.scripted_level() {
            // All route instances and their witnesses are already in world space.
            return 0.;
        }
        if let Some(take) = &self.take && take.pause.is_some() {
            return take.route(i64::from(self.tick), self.speed).0;
        }
        f64::from(self.tick) * self.speed / 60.
    }
}

impl Take {
    /// Travel (m), speed (m/s) and acceleration (m/s²) on the 60 Hz route.
    pub(super) fn route(&self, tick: i64, speed: f64) -> (f64, f64, f64) {
        let t = tick as f64;
        let cruise = |ticks: f64| (ticks * speed / 60., speed, 0.);
        let Some(pause) = self.pause else {
            return cruise(t);
        };
        let [start, ramp, hold] = pause.map(f64::from);
        if t <= start {
            return cruise(t);
        }
        let stop = start + ramp;
        let restart = stop + hold;
        if t >= restart + ramp {
            // Each ramp covers half the distance of cruising for its duration.
            return cruise(t - ramp - hold - if self.blocked { 0.5 * ramp } else { 0. });
        }
        if self.blocked && t < stop {
            return (start * speed / 60., 0., if t == start + 1. { -speed * 60. } else { 0. });
        }
        let mark = start + if self.blocked { 0. } else { 0.5 * ramp };
        if (stop..=restart).contains(&t) {
            return (mark * speed / 60., 0., 0.);
        }

        // Mirror the same quintic speed curve about the pause. Its first two
        // derivatives vanish at both ends. Integrate it exactly for scrubbing.
        let (u, sign) = if t < stop {
            ((stop - t) / ramp, -1.)
        } else {
            ((t - restart) / ramp, 1.)
        };
        let v = u.powi(3) * (10. + u * (6. * u - 15.));
        let dv = 30. * u.powi(2) * (1. - u).powi(2);
        let area = u.powi(4) * (2.5 + u * (u - 3.));
        (
            (mark + sign * ramp * area) * speed / 60.,
            v * speed,
            sign * dv * speed * 60. / ramp,
        )
    }

    /// Piecewise linear elevation in metres relative to the first sample.
    pub(super) fn profile(&self, z: f64) -> f64 {
        let Some(&origin) = self.profile_mm.first() else {
            return 0.;
        };
        let last = self.profile_mm.len() - 1;
        let x = (z / 0.25).clamp(0., last as f64);
        let i = x as usize;
        let a = f64::from(self.profile_mm[i]);
        let b = f64::from(self.profile_mm[(i + 1).min(last)]);
        (a - f64::from(origin) + (b - a) * (x - i as f64)) / 1000.
    }
}

#[cfg(test)]
mod route_tests {
    use super::Take;

    #[test]
    fn interrupted_stair_clock_keeps_the_selected_cruise() {
        let mut take = Take::default();
        take.biomechanics = true;
        for step in [-0.15, 0.15] {
            take.step = step;
            for cruise in [0.64_f64, 1.30, 1.35] {
                for start in [4_u32, 10, 11, 16, 21] {
                    take.pause = Some([start, 18, 24]);
                    for blocked in [false, true] {
                        take.blocked = blocked;
                        let plan = take.stair_stop(cruise).unwrap();
                        let begin = i64::from(start);
                        let expected = (f64::from(start) + if blocked { 0. } else { 9. })
                            * cruise / 60.;
                        assert_eq!(plan.mark, expected);
                        assert_eq!(plan.free_travel, 18. * cruise / 60.);
                        assert_eq!(take.route(begin, cruise), (f64::from(start)*cruise/60., cruise, 0.));
                        for t in begin+18..=begin+42 {
                            assert_eq!(take.route(t, cruise), (plan.mark, 0., 0.));
                        }
                        let (_, v, a) = take.route(begin + 1, cruise);
                        if blocked {
                            assert_eq!((v, a), (0., -cruise * 60.));
                            assert_eq!(take.route(begin+2, cruise), (plan.mark, 0., 0.));
                            let tangent = take.stair_arm_carry(1e-6, 18., cruise) / 1e-6;
                            assert!((tangent - cruise / (60.*2.*super::RUN)).abs() < 1e-7);
                        } else {
                            assert!(v > 0. && v < cruise && a < 0.);
                            let (_, w, b) = take.route(begin + 59, cruise);
                            assert_eq!((v, -a), (w, b));
                            assert_eq!(take.stair_arm_carry(1., 18., cruise), 0.);
                        }
                        assert!(take.route(begin+43, cruise).2 > 0.);
                        assert_eq!(take.route(begin+60, cruise).1, cruise);
                    }
                }
            }
        }
    }

    #[test]
    fn fast_interruptions_stay_in_the_fitted_pose_trial() {
        let mut take = Take::default();
        assert!(take.valid_stair_cruise(1.35, false));
        assert!(take.stair_stop(1.35).is_none());
        take.step = -0.15;
        take.pause = Some([9, 18, 24]);
        assert!(take.valid_stair_cruise(0.64, false));
        assert!(!take.valid_stair_cruise(1.35, true));
        take.biomechanics = true;
        for speed in [1.30, 1.35] {
            assert!(take.valid_stair_cruise(speed, true));
            assert!(!take.valid_stair_cruise(speed, false));
        }
        for speed in [0., 1., 1.36, 2.6, f64::NAN] {
            assert!(!take.valid_stair_cruise(speed, true));
        }
        take.knees[0] = 1.;
        assert!(!take.valid_stair_cruise(1.35, true));
        assert!(take.valid_stair_cruise(0.64, false));
    }

    #[test]
    fn interrupted_stair_swing_keeps_the_incoming_tangent_only_during_braking() {
        let mut take = Take::default();
        take.step = 0.15;
        take.pause = Some([20, 18, 24]);
        assert_eq!(take.stair_arm_carry(1., 18., 0.64), 0.);
        take.blocked = true;
        let rate = take.route(20, 0.64).1 / (60. * 2. * super::RUN);
        let eps = 1e-6;
        for span in [5_f64, 18., 120.] {
            let end = span.min(8.);
            let carry = |t| take.stair_arm_carry(t, span, 0.64);
            assert!((carry(eps) / eps - rate).abs() < 1e-7);
            assert!(carry(end - eps) / eps < 1e-7);
            assert!((carry(1.) - rate * (1. - 1. / end).powi(2)).abs() < 1e-12);
            assert!(carry(end / 3.) < 0.020);
            for tick in [-1., 0., end, span, span + 24., 2. * span + 24.] {
                assert_eq!(carry(tick), 0.);
            }
        }
        take.source_brake = true;
        assert_eq!(take.stair_arm_carry(1., 18., 0.64), 0.);
    }

    #[test]
    fn keyed_flight_matches_floor_height_through_every_origin_change() {
        let mut take = Take::default();
        take.grade = 0.12;
        assert_eq!(take.stair_stage_y(0.325), 0.);
        take.grade = 0.;
        for step in [-0.15, 0.15] {
            take.step = step;
            for pause in [None, Some([20, 18, 24]), Some([9, 18, 24])] {
                take.pause = pause;
                take.blocked = pause.is_some();
                for t in 0..=150 {
                    let z = take.route(t, 0.64).0;
                    let local = 1. - take.ground(z);
                    let projected = local + f64::from(take.stair_stage_y(z));
                    let expected = 1. - step * z / super::RUN;
                    assert!((projected - expected).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn obstruction_uses_no_braking_distance_or_advance_warning() {
        let mut take = Take::default();
        take.pause = Some([20, 18, 24]);
        take.blocked = true;
        for t in -60..=20 {
            assert_eq!(take.route(t, 0.64), Take::default().route(t, 0.64));
        }
        for t in 21..=62 {
            let (z, v, a) = take.route(t, 0.64);
            assert_eq!((z, v), (20. * 0.64 / 60., 0.));
            assert_eq!(a, if t == 21 { -0.64 * 60. } else { 0. });
        }
        assert_eq!(take.route(80, 0.64), (29. * 0.64 / 60., 0.64, 0.));
    }

    #[test]
    fn pause_preserves_cruise_and_mirrors_the_two_ramps() {
        let mut take = Take::default();
        for t in [-90, 0, 59, 60, 61, 300] {
            assert_eq!(take.route(t, 1.3), (t as f64 * 1.3 / 60., 1.3, 0.));
        }
        take.pause = Some([60, 60, 30]);
        assert_eq!(take.route(-30, 2.), (-1., 2., 0.));
        assert_eq!(take.route(60, 2.), (2., 2., 0.));
        assert_eq!(take.route(90, 2.), (2.84375, 1., -3.75));
        for t in 120..=150 {
            assert_eq!(take.route(t, 2.), (3., 0., 0.));
        }
        assert_eq!(take.route(180, 2.), (3.15625, 1., 3.75));
        assert_eq!(take.route(210, 2.), (4., 2., 0.));
        assert_eq!(take.route(270, 2.), (6., 2., 0.));
        for t in 60..120 {
            let (d, v, a) = take.route(t, 2.);
            let (other, w, b) = take.route(270 - t, 2.);
            assert!((d + other - 6.).abs() < 1e-12);
            assert_eq!((v, a), (w, -b));
            assert!(take.route(t + 1, 2.).0 >= d);
        }
    }

    #[test]
    fn quarter_metre_knots_clamp_and_cross_grade_breaks() {
        let mut take = Take::default();
        assert_eq!(take.profile(4.), 0.);
        take.profile_mm = vec![10];
        assert_eq!(take.profile(1.), 0.);
        take.profile_mm = vec![0, 30, -10];
        for (z, y) in [
            (-1., 0.),
            (0., 0.),
            (0.125, 0.015),
            (0.25, 0.03),
            (0.375, 0.01),
            (0.5, -0.01),
            (2., -0.01),
        ] {
            assert_eq!(take.profile(z), y);
        }
    }
}
