//! Animals drawn as agents (`CLASS_CREATURE`): the bulldog the residents walk
//! on a leash (`--npc-life`), the rock pigeons (`--pigeons`), and the American
//! crows (`--crows`), from their shipped GLBs in `public/assets/animals/` (each
//! verified against the provenance beside it; `scripts/assets/animals/build-animals-v1.py`
//! and `build-crow-v1.py` make them).
//!
//! A creature's clips are baked as the people's are (eo-render
//! agents_common.wgsl `ag_pose`): three joint-matrix rows a joint a frame,
//! frames at `FPS`, each loop stored with its closing frame, the loops grouped
//! into the four clip slots. Slot 0 is played by the instance's `anim` and
//! weighted by its `steer`; slots 1..3 by `clip` and `clip_phase`. Unlike the
//! people, each creature has a slot layout of its own, which its model carries
//! (`GpuModel::wheel[0]` the frames of each slot, `wheel[1]` where each
//! starts). The root joint's own channels are left out, so every clip plays in
//! place; how far a loop carries the root is kept as its stride for the feed.

mod skin;

use crate::motion::{read_glb_clip, topo_nodes};
use crate::packed_glb::Glb;
use crate::people::{Atlas, Clip, CookedTier, RestNode};
use crate::{CLIPS, LODS};
use anyhow::{Context, Result, anyhow, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Frames a second of every creature bake.
pub const FPS: f32 = 30.0;
/// Where the shipped creature GLBs are, under the repository root.
pub const DIR: &str = "public/assets/animals";

/// One shipped creature: its files and how its clips fill the four slots.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub name: &'static str,
    /// LOD0..LOD3 (LOD0 holds the clips; every LOD has LOD0's joints).
    pub files: [&'static str; LODS],
    /// The clips of each slot, by name, in order (slot 0 the locomotion loops).
    pub slots: [&'static [&'static str]; CLIPS],
    /// The joint a leash clips to, the first that exists (empty: none).
    pub collar: &'static [&'static str],
}

/// The French bulldog the residents walk (`--npc-life`).
pub const BULLDOG: Spec = Spec {
    name: "bulldog",
    files: ["bulldog-lod0.glb", "bulldog-lod1.glb", "bulldog-lod2.glb", "bulldog-lod3.glb"],
    slots: [&["Walk", "Run"], &["Idle", "Crouch"], &["Bark", "Pee", "Poop"], &["Flip", "SlideDown"]],
    collar: &["neck_02", "neck_01"],
};

/// The rock pigeon with its wings folded: on the ground (`--pigeons`).
pub const PIGEON_CLOSED: Spec = Spec {
    name: "pigeon-closed",
    files: ["pigeon-closed-lod0.glb", "pigeon-closed-lod1.glb", "pigeon-closed-lod2.glb", "pigeon-closed-lod3.glb"],
    slots: [&["Walk"], &["Idle", "Eat"], &["Fly", "TakeOff"], &["Land"]],
    collar: &[],
};

/// The rock pigeon with its wings spread: taking off, flying and landing.
pub const PIGEON_OPEN: Spec = Spec {
    name: "pigeon-open",
    files: ["pigeon-open-lod0.glb", "pigeon-open-lod1.glb", "pigeon-open-lod2.glb", "pigeon-open-lod3.glb"],
    slots: [&["Walk"], &["Idle", "Eat"], &["Fly", "TakeOff"], &["Land"]],
    collar: &[],
};

/// The American crow with its wings folded: on the ground and perched (`--crows`).
pub const CROW_CLOSED: Spec = Spec {
    name: "crow-closed",
    files: ["crow-closed-lod0.glb", "crow-closed-lod1.glb", "crow-closed-lod2.glb", "crow-closed-lod3.glb"],
    slots: [&["Walk"], &["Idle", "Eat"], &["Fly", "TakeOff"], &["Land"]],
    collar: &[],
};

/// The American crow with its wings spread: taking off, flying and landing (`--crows`).
pub const CROW_OPEN: Spec = Spec {
    name: "crow-open",
    files: ["crow-open-lod0.glb", "crow-open-lod1.glb", "crow-open-lod2.glb", "crow-open-lod3.glb"],
    slots: [&["Walk"], &["Idle", "Eat"], &["Fly", "TakeOff"], &["Land"]],
    collar: &[],
};

pub const ALL: [&Spec; 5] = [&BULLDOG, &PIGEON_CLOSED, &PIGEON_OPEN, &CROW_CLOSED, &CROW_OPEN];

/// One loop of a creature's bake.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Loop {
    pub name: String,
    pub slot: u32,
    /// First frame inside its slot, and the frames of the loop (`frames + 1` are stored).
    pub first: u32,
    pub frames: u32,
    pub seconds: f32,
    /// How far the clip carries its root along the body's +z over one loop
    /// (metres in the model's frame, before the instance scale).
    pub stride_m: f32,
}

/// A creature model as the feed drives it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CreatureMeta {
    pub name: String,
    pub model: u32,
    /// The frames each slot holds (the model's `wheel[0]`) and where each
    /// starts in the creature's bake (`wheel[1]`).
    pub slot_frames: [u32; CLIPS],
    pub slot_base: [u32; CLIPS],
    pub loops: Vec<Loop>,
    /// The instance scale that sets the body at its real size (provenance `gameScale`).
    pub game_scale: f32,
    /// The bind pose's bounds in the model's frame (before the instance scale).
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Per baked frame (the slots back to back), where the collar is in the
    /// model's frame (empty: no collar).
    pub collar: Vec<[f32; 3]>,
}

impl CreatureMeta {
    pub fn find(&self, name: &str) -> Option<usize> {
        self.loops.iter().position(|l| l.name == name)
    }

    /// The instance's `anim` (for a loop of slot 0) or `clip_phase` (slots
    /// 1..3) for loop `l` at its phase `u` (0..1): a looping clip wraps, a
    /// one-shot holds its last frame.
    pub fn phase(&self, l: usize, u: f64, wrap: bool) -> f32 {
        let lp = &self.loops[l.min(self.loops.len().saturating_sub(1))];
        let u = if wrap { u.rem_euclid(1.0) } else { u.clamp(0.0, 1.0) };
        let total = self.slot_frames[lp.slot as usize].max(1) as f64;
        // A thousandth of a frame in from each end: the f32 the shader floors stays inside the loop.
        ((lp.first as f64 + 1e-3 + u.min(1.0 - 1e-5) * (lp.frames as f64 - 2e-3)) / total) as f32
    }

    /// Where the collar is in the model's frame for an instance's walk
    /// `anim`, standing `clip` and `clip_phase` and walk weight `walk`, the
    /// frames blended as the shader blends them (None: no collar).
    pub fn collar_at(&self, anim: f32, clip: u32, clip_phase: f32, walk: f32) -> Option<Vec3> {
        if self.collar.is_empty() {
            return None;
        }
        let at = |slot: usize, x: f32| -> Vec3 {
            let n = self.slot_frames[slot].max(1);
            let f = x.rem_euclid(1.0) * n as f32;
            let f0 = (f.floor() as u32) % n;
            let f1 = (f0 + 1) % n;
            let b = self.slot_base[slot];
            let p = |k: u32| Vec3::from(self.collar.get((b + k) as usize).copied().unwrap_or_default());
            p(f0).lerp(p(f1), f.fract())
        };
        let standing = at((clip as usize).min(CLIPS - 1), clip_phase);
        Some(standing.lerp(at(0, anim), walk.clamp(0.0, 1.0)))
    }
}

/// A creature cooked from its GLBs, ready to append to the library.
pub(crate) struct Cooked {
    pub tiers: [CookedTier; LODS],
    pub atlas: Atlas,
    pub normal_strength: f32,
    pub joints: u32,
    /// Joint-matrix rows: the slots' frames back to back, `joints` x 3 rows a frame.
    pub bones: Vec<[f32; 4]>,
    pub meta: CreatureMeta,
    /// A sphere about the body over every baked frame, in the model's frame.
    pub center: [f32; 3],
    pub radius: f32,
}

/// The provenance's `gameScale` beside `glb` (1 without one).
fn game_scale(glb: &Path) -> f32 {
    std::fs::read_to_string(glb.with_extension("provenance.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("gameScale").and_then(|s| s.as_f64()))
        .filter(|s| s.is_finite() && *s > 0.0)
        .map_or(1.0, |s| s as f32)
}

/// The node transforms of `clip` at `t` (the root's own channels left out).
fn pose(nodes: &[RestNode], order: &[usize], clip: &Clip, channels: &[(usize, usize)], root: usize, t: f32, world: &mut Vec<Mat4>) {
    let mut local: Vec<(Vec3, Quat, Vec3)> = nodes.iter().map(|n| (n.t, n.r, n.s)).collect();
    for &(node, c) in channels {
        if node == root {
            continue;
        }
        let ch = &clip.channels[c];
        let v = clip.sample(ch, t);
        match ch.path {
            0 => local[node].0 = Vec3::new(v[0], v[1], v[2]),
            1 => local[node].1 = Quat::from_array(v),
            _ => local[node].2 = Vec3::new(v[0], v[1], v[2]),
        }
    }
    world.resize(nodes.len(), Mat4::IDENTITY);
    for &i in order {
        let (t, r, s) = local[i];
        let m = Mat4::from_scale_rotation_translation(s, r, t);
        world[i] = nodes[i].parent.map_or(m, |p| world[p] * m);
    }
}

/// Cook `spec` from the shipped files under `repo_root`.
pub(crate) fn cook(repo_root: &Path, spec: &Spec) -> Result<Cooked> {
    cook_in(&repo_root.join(DIR), spec)
}

/// Cook `spec` from the files in `dir`.
pub(crate) fn cook_in(dir: &Path, spec: &Spec) -> Result<Cooked> {
    let name = spec.name;
    let path0 = dir.join(spec.files[0]);
    let g = Glb::parse(&crate::props::read_verified_glb(&path0)?).with_context(|| format!("{name}: {}", path0.display()))?;
    let nodes = crate::skeleton::rest_nodes(&g);
    let order = topo_nodes(&nodes);
    ensure!(order.len() == nodes.len(), "{name}: cyclic skeleton");
    let skin = skin::skin(&g, nodes.len()).with_context(|| format!("{name}: skin"))?;
    let joint_names: Vec<String> = skin.iter().map(|&(n, _)| nodes[n].name.clone()).collect();
    let in_skin: HashSet<usize> = skin.iter().map(|&(n, _)| n).collect();
    let root = skin
        .iter()
        .map(|&(n, _)| n)
        .find(|&n| nodes[n].parent.is_none_or(|p| !in_skin.contains(&p)))
        .ok_or_else(|| anyhow!("{name}: the skin has no root joint"))?;
    let by_name: HashMap<&str, usize> = nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
    let mut clips: HashMap<String, (Clip, Vec<(usize, usize)>)> = HashMap::new();
    let count = g.json.get("animations").and_then(|a| a.as_array()).map_or(0, Vec::len);
    for i in 0..count {
        let clip_name = g.json["animations"][i]["name"].as_str().unwrap_or_default().to_string();
        let clip = read_glb_clip(&g, i, &clip_name).with_context(|| format!("{name}: clip {clip_name}"))?;
        let channels: Vec<(usize, usize)> = clip.channels.iter().enumerate().filter_map(|(c, ch)| by_name.get(ch.node.as_str()).map(|&n| (n, c))).collect();
        ensure!(!channels.is_empty(), "{name}: clip {clip_name} moves no joint");
        clips.insert(clip_name, (clip, channels));
    }
    let collar_node = spec.collar.iter().find_map(|c| by_name.get(c).copied());
    ensure!(spec.collar.is_empty() || collar_node.is_some(), "{name}: no collar joint among {:?}", spec.collar);

    let mut world = vec![];
    let mut bones: Vec<[f32; 4]> = vec![];
    let mut collar: Vec<[f32; 3]> = vec![];
    let mut loops = vec![];
    let (mut slot_frames, mut slot_base) = ([0u32; CLIPS], [0u32; CLIPS]);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut total = 0u32;
    for (s, names) in spec.slots.iter().enumerate() {
        ensure!(!names.is_empty(), "{name}: slot {s} holds no clip");
        slot_base[s] = total;
        let mut first = 0u32;
        for &clip_name in names.iter() {
            let (clip, channels) = clips.get(clip_name).ok_or_else(|| anyhow!("{name}: no clip {clip_name}"))?;
            ensure!(clip.duration.is_finite() && clip.duration > 0.0, "{name}: clip {clip_name} has no length");
            let frames = ((clip.duration * FPS).round() as u32).max(1);
            // the root's travel over the loop (the clip plays in place).
            let root_z = |t: f32| {
                channels
                    .iter()
                    .find(|&&(n, c)| n == root && clip.channels[c].path == 0)
                    .map_or(nodes[root].t.z, |&(_, c)| clip.sample(&clip.channels[c], t)[2])
            };
            let stride_m = root_z(clip.duration) - root_z(0.0);
            for k in 0..=frames {
                let t = (k as f32 / FPS).min(clip.duration);
                pose(&nodes, &order, clip, channels, root, t, &mut world);
                for &(j, inverse_bind) in &skin {
                    let rows = (world[j] * inverse_bind).transpose().to_cols_array_2d();
                    bones.extend_from_slice(&rows[..3]);
                    let p = world[j].w_axis.truncate();
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                if let Some(c) = collar_node {
                    collar.push(world[c].w_axis.truncate().to_array());
                }
            }
            loops.push(Loop { name: clip_name.to_string(), slot: s as u32, first, frames, seconds: clip.duration, stride_m });
            first += frames + 1;
        }
        slot_frames[s] = first;
        total += first;
    }

    let mut tiers: [CookedTier; LODS] = Default::default();
    let mut material0 = 0;
    for (i, file) in spec.files.iter().enumerate() {
        let path = dir.join(file);
        let gi = if i == 0 { None } else { Some(Glb::parse(&crate::props::read_verified_glb(&path)?).with_context(|| format!("{name}: {}", path.display()))?) };
        let gl = gi.as_ref().unwrap_or(&g);
        if i > 0 {
            let ni = crate::skeleton::rest_nodes(gl);
            let si = skin::skin(gl, ni.len()).with_context(|| format!("{name}: {file} skin"))?;
            let names: Vec<String> = si.iter().map(|&(n, _)| ni[n].name.clone()).collect();
            ensure!(names == joint_names, "{name}: {file} has other joints than LOD0");
        }
        let (tier, material) = skin::mesh(gl, skin.len()).with_context(|| format!("{name}: {file} mesh"))?;
        if i == 0 {
            material0 = material;
        }
        tiers[i] = tier;
    }
    let (atlas, normal_strength) = skin::atlas(&g, material0).with_context(|| format!("{name}: atlas"))?;
    let (bmin, bmax) = (Vec3::from(tiers[0].min), Vec3::from(tiers[0].max));
    // The sphere: the bind mesh about every joint's reach over the clips.
    let lo = lo.min(bmin);
    let hi = hi.max(bmax);
    let center = (lo + hi) * 0.5;
    let radius = (hi - lo).length() * 0.5 + (bmax - bmin).max_element() * 0.25;
    Ok(Cooked {
        tiers,
        atlas,
        normal_strength,
        joints: skin.len() as u32,
        bones,
        meta: CreatureMeta {
            name: name.to_string(),
            model: 0,
            slot_frames,
            slot_base,
            loops,
            game_scale: game_scale(&path0),
            min: bmin.to_array(),
            max: bmax.to_array(),
            collar,
        },
        center: center.to_array(),
        radius,
    })
}

/// A leash's segment: a hexagonal tube of radius 1 and length 1 along +z
/// from the origin (drawn with `CREATURE_STRETCH`: the instance's scale is
/// its radius in metres and its steer its length), in red nylon webbing.
pub fn leash_segment_body() -> crate::vehicles::CookedBody {
    use crate::{AgentMaterial, AgentVertex};
    let sides = 6;
    let mut b = crate::vehicles::CookedBody {
        materials: vec![AgentMaterial { base: [0.42, 0.05, 0.05, 1.0], params: [0.62, 0.0, 0.0, 0.0], layer: -1, ..Default::default() }],
        material_names: vec!["leash-nylon".into()],
        ..Default::default()
    };
    for k in 0..=sides {
        let a = std::f32::consts::TAU * (k % sides) as f32 / sides as f32;
        let (s, c) = a.sin_cos();
        let normal = crate::vehicles::pack_normal(Vec3::new(c, s, 0.0));
        for z in [0.0, 1.0] {
            b.vertices.push(AgentVertex { pos: [c, s, z], normal, uv: [0, 0], joints: [0; 4], weights: [255, 0, 0, 0], tag: 0 });
        }
    }
    for k in 0..sides as u32 {
        let (a0, a1, b0, b1) = (2 * k, 2 * k + 1, 2 * k + 2, 2 * k + 3);
        b.opaque.extend_from_slice(&[a0, b0, a1, a1, b0, b1]);
    }
    b.min = [-1.0, -1.0, 0.0];
    b.max = [1.0, 1.0, 1.0];
    b.triangles = 2 * sides as u32;
    b
}

/// A tiny synthetic creature for tests (this crate's and the renderer's):
/// two joints, a quad, three textures, two clips.
#[doc(hidden)]
pub mod testing {
    use super::*;
    use serde_json::json;

    fn png(rgba: [u8; 4]) -> Vec<u8> {
        let mut out = vec![];
        let mut e = png::Encoder::new(&mut out, 4, 4);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(&rgba.repeat(16)).unwrap();
        out
    }

    /// A tiny skinned GLB: a root and a neck joint, a quad skinned to the
    /// neck, three textures, and clips `Walk` (the root carried 0.5 m forward,
    /// the neck turning) and `Idle` (the neck nodding).
    pub fn tiny_glb() -> Vec<u8> {
        let mut bin: Vec<u8> = vec![];
        let mut views = vec![];
        let mut acc = vec![];
        let mut push = |bin: &mut Vec<u8>, bytes: &[u8]| -> usize {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
            bin.extend_from_slice(bytes);
            views.len() - 1
        };
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut accessor = |bin: &mut Vec<u8>, bytes: &[u8], ty: &str, comp: u32, count: usize, extra: serde_json::Value| -> usize {
            let view = push(bin, bytes);
            let mut a = json!({"bufferView": view, "componentType": comp, "count": count, "type": ty});
            if let (Some(o), Some(e)) = (a.as_object_mut(), extra.as_object()) {
                o.extend(e.clone());
            }
            acc.push(a);
            acc.len() - 1
        };
        let pos = accessor(&mut bin, &f32s(&[-0.1, 0.2, 0.0, 0.1, 0.2, 0.0, 0.1, 0.4, 0.0, -0.1, 0.4, 0.0]), "VEC3", 5126, 4, json!({"min": [-0.1, 0.2, 0.0], "max": [0.1, 0.4, 0.0]}));
        let nrm = accessor(&mut bin, &f32s(&[0.0, 0.0, 1.0].repeat(4)), "VEC3", 5126, 4, json!({}));
        let uv = accessor(&mut bin, &f32s(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]), "VEC2", 5126, 4, json!({}));
        let jnt = accessor(&mut bin, &[1u8, 0, 0, 0].repeat(4), "VEC4", 5121, 4, json!({}));
        let wgt = accessor(&mut bin, &f32s(&[1.0, 0.0, 0.0, 0.0].repeat(4)), "VEC4", 5126, 4, json!({}));
        let idx = accessor(&mut bin, &[0u16, 1, 2, 0, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(), "SCALAR", 5123, 6, json!({}));
        // inverse binds: the root at the origin, the neck at (0, 0.3, 0.2).
        let ibm = accessor(&mut bin, &f32s(&[Mat4::IDENTITY.to_cols_array(), Mat4::from_translation(Vec3::new(0.0, -0.3, -0.2)).to_cols_array()].concat()), "MAT4", 5126, 2, json!({}));
        let times = accessor(&mut bin, &f32s(&[0.0, 1.0]), "SCALAR", 5126, 2, json!({"min": [0.0], "max": [1.0]}));
        let root_t = accessor(&mut bin, &f32s(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.5]), "VEC3", 5126, 2, json!({}));
        let q = Quat::from_rotation_y(0.5);
        let neck_r = accessor(&mut bin, &f32s(&[0.0, 0.0, 0.0, 1.0, q.x, q.y, q.z, q.w]), "VEC4", 5126, 2, json!({}));
        let q2 = Quat::from_rotation_x(0.3);
        let nod_r = accessor(&mut bin, &f32s(&[0.0, 0.0, 0.0, 1.0, q2.x, q2.y, q2.z, q2.w]), "VEC4", 5126, 2, json!({}));
        let mut images = vec![];
        for c in [[200u8, 150, 100, 255], [128, 128, 255, 255], [255, 200, 0, 255]] {
            let v = push(&mut bin, &png(c));
            images.push(json!({"bufferView": v, "mimeType": "image/png"}));
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                {"name": "root", "children": [1]},
                {"name": "neck_02", "translation": [0.0, 0.3, 0.2]},
                {"name": "body", "mesh": 0, "skin": 0}
            ],
            "skins": [{"joints": [0, 1], "inverseBindMatrices": ibm}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "TEXCOORD_0": uv, "JOINTS_0": jnt, "WEIGHTS_0": wgt}, "indices": idx, "material": 0}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 2}}, "normalTexture": {"index": 1}}],
            "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
            "images": images,
            "animations": [
                {"name": "Walk", "samplers": [{"input": times, "output": root_t}, {"input": times, "output": neck_r}],
                 "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}, {"sampler": 1, "target": {"node": 1, "path": "rotation"}}]},
                {"name": "Idle", "samplers": [{"input": times, "output": nod_r}], "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]}
            ],
            "accessors": acc,
            "bufferViews": views,
            "buffers": [{"byteLength": bin.len()}]
        });
        let mut j = serde_json::to_vec(&doc).unwrap();
        while j.len() % 4 != 0 {
            j.push(b' ');
        }
        let mut out = vec![];
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + j.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(j.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&j);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        out
    }

    pub const TINY: Spec = Spec {
        name: "tiny",
        files: ["tiny-lod0.glb", "tiny-lod1.glb", "tiny-lod2.glb", "tiny-lod3.glb"],
        slots: [&["Walk"], &["Idle"], &["Idle", "Walk"], &["Idle"]],
        collar: &["neck_02"],
    };

    /// `TINY`'s four files (the same GLB) with their provenance in a fresh folder.
    pub fn tiny_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("eo-creatures-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let glb = tiny_glb();
        for f in TINY.files {
            std::fs::write(dir.join(f), &glb).unwrap();
            let prov = json!({"bytes": glb.len(), "sha256": eo_assets::glb::sha256_hex(&glb), "gameScale": 0.5});
            std::fs::write(dir.join(f).with_extension("provenance.json"), prov.to_string()).unwrap();
        }
        dir
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;

    /// The portrait array holds plain 256 px layers. A larger animal
    /// atlas joins it at the matching level from its compressed chain.
    #[test]
    fn a_creature_joins_a_library_of_plain_atlases_at_their_size() -> Result<()> {
        let dir = tiny_dir("plain");
        let cooked = cook_in(&dir, &TINY)?;
        assert!(cooked.atlas.res > 256 && cooked.atlas.bc_levels > 0, "the animal's own atlas is compressed and larger");
        let level = (cooked.atlas.res / 256).trailing_zeros();
        let at: usize = (0..level).map(|m| crate::skeleton::bc_level_bytes(0, cooked.atlas.res >> m)).sum();
        let want = crate::skeleton::bc_level_rgba(0, &cooked.atlas.bc[0][at..at + crate::skeleton::bc_level_bytes(0, 256)], 256);

        let mut lib = crate::library::Library::default();
        lib.meta.atlas_res = 256;
        lib.atlases.push(Atlas { res: 256, maps: std::array::from_fn(|_| vec![255; 256 * 256 * 4]), ..Atlas::default() });
        let model = lib.install_creature_from(&dir, &TINY)?;
        assert_eq!(lib.creature("tiny").map(|c| c.model), Some(model));
        let atlas = &lib.atlases[1];
        assert_eq!((atlas.res, atlas.bc_levels, lib.meta.atlas_res), (256, 0, 256));
        assert!(atlas.bc.iter().all(Vec::is_empty) && atlas.maps.iter().all(|m| m.len() == 256 * 256 * 4));
        assert_eq!(atlas.maps[0], want, "its own mip of that size");
        // a second animal joins the same array
        lib.install_creature_from(&dir, &TINY)?;
        assert_eq!(lib.atlases.len(), 3);
        std::fs::remove_dir_all(dir).ok();
        Ok(())
    }

    /// A fitted library has a recorded texture layout but no private
    /// pixels in its shared cache. The first runtime animal must respect it.
    #[test]
    fn creature_before_portrait_preserves_the_empty_reserved_array() -> Result<()> {
        let dir = tiny_dir("reserved");
        let compressed = cook_in(&dir, &TINY)?.atlas;
        let plain = || Atlas {
            res: 256,
            maps: std::array::from_fn(|_| vec![255; 256 * 256 * 4]),
            ..Atlas::default()
        };
        let mut control = crate::library::Library::default();
        control.join_atlas(plain())?;
        control.join_atlas(compressed.clone())?;

        let mut lib = crate::library::Library::default();
        lib.meta.atlas_res = 256;
        let mut damaged = compressed.clone();
        damaged.bc[1].clear();
        assert!(lib.join_atlas(damaged).is_err());
        let mut incomplete = compressed.clone();
        incomplete.bc_levels = 1;
        assert!(lib.join_atlas(incomplete).is_err());
        let mut wrong = plain();
        wrong.res = 512;
        assert!(lib.join_atlas(wrong).is_err());
        assert!(lib.atlases.is_empty());
        assert_eq!(lib.meta.atlas_res, 256);
        lib.install_creature_from(&dir, &TINY)?;
        assert_eq!(lib.atlases[0].maps, control.atlases[1].maps);
        assert_eq!(lib.atlases[0].bc_levels, 0);
        assert_eq!(lib.join_atlas(plain())?, 1);
        assert_eq!(lib.meta.atlas_res, 256);

        // Without a portrait reservation, preserve original BC storage.
        let mut animals = crate::library::Library::default();
        assert_eq!(animals.join_atlas(compressed.clone())?, 0);
        assert_eq!(animals.meta.atlas_res, compressed.res);
        assert_eq!(animals.atlases[0].bc, compressed.bc);
        std::fs::remove_dir_all(dir).ok();
        Ok(())
    }

    /// A body that cannot fit the shared array must leave it unchanged.
    #[test]
    fn a_later_atlas_takes_the_librarys_size_or_is_refused() -> Result<()> {
        let dir = tiny_dir("join");
        let compressed = cook_in(&dir, &TINY)?.atlas;
        let plain = |res: u32| Atlas { res, maps: std::array::from_fn(|_| vec![255; (res * res * 4) as usize]), ..Atlas::default() };

        // a size already set (the MetaHuman cook) holds for a first animal
        let mut fixed = crate::library::Library::default();
        fixed.meta.atlas_res = 256;
        fixed.join_atlas(compressed.clone())?;
        assert_eq!((fixed.meta.atlas_res, fixed.atlases[0].res), (256, 256));
        let mut lib = crate::library::Library::default();
        assert_eq!(lib.join_atlas(plain(256))?, 0);
        assert_eq!(lib.meta.atlas_res, 256, "the first atlas sets the size");
        assert_eq!(lib.join_atlas(compressed.clone())?, 1);
        assert_eq!((lib.meta.atlas_res, lib.atlases[1].res, lib.atlases[1].bc_levels), (256, 256, 0));
        assert!(lib.join_atlas(plain(512)).is_err());
        assert_eq!((lib.meta.atlas_res, lib.atlases.len()), (256, 2));
        std::fs::remove_dir_all(dir).ok();
        Ok(())
    }

    #[test]
    fn a_creature_bakes_its_slots_and_plays_in_place() -> Result<()> {
        let dir = tiny_dir("bake");
        let c = cook_in(&dir, &TINY)?;
        let m = &c.meta;
        // Walk and Idle are 1 s: 30 frames, 31 stored.
        assert_eq!(m.slot_frames, [31, 31, 62, 31]);
        assert_eq!(m.slot_base, [0, 31, 62, 124]);
        assert_eq!(c.joints, 2);
        assert_eq!(c.bones.len(), 155 * 2 * 3, "frames x joints x rows");
        assert_eq!(m.collar.len(), 155);
        assert_eq!(m.game_scale, 0.5);
        let walk = m.find("Walk").unwrap();
        assert!((m.loops[walk].stride_m - 0.5).abs() < 1e-5, "the root's travel is the stride");
        // In place: the root's rows stay at the bind (identity) in every frame.
        for f in 0..155 {
            let r = &c.bones[f * 6..f * 6 + 3];
            assert!((r[0][3]).abs() < 1e-6 && (r[2][3]).abs() < 1e-6, "frame {f}: root moved");
        }
        // The neck's last walk frame is turned 0.5 rad about y.
        let rows = Mat4::from_cols_array_2d(&[c.bones[30 * 6 + 3], c.bones[30 * 6 + 4], c.bones[30 * 6 + 5], [0.0, 0.0, 0.0, 1.0]]).transpose();
        let want = Mat4::from_translation(Vec3::new(0.0, 0.3, 0.2)) * Mat4::from_quat(Quat::from_rotation_y(0.5)) * Mat4::from_translation(Vec3::new(0.0, -0.3, -0.2));
        assert!(rows.abs_diff_eq(want, 1e-5), "{rows:?} vs {want:?}");
        // The phases stay inside their loop in their slot.
        let second = m.loops.iter().position(|l| l.slot == 2 && l.name == "Walk").unwrap();
        let p0 = m.phase(second, 0.0, true) * m.slot_frames[2] as f32;
        let p1 = m.phase(second, 0.99999, true) * m.slot_frames[2] as f32;
        assert!(p0 >= 31.0 && p1 < 61.0, "{p0} {p1}");
        assert_eq!(m.phase(second, 1.5, false), m.phase(second, 1.0, false), "a one-shot holds its end");
        // The collar rides the neck joint.
        let collar = m.collar_at(0.0, 1, 0.0, 0.0).unwrap();
        assert!((collar - Vec3::new(0.0, 0.3, 0.2)).length() < 1e-5, "{collar}");
        // The sphere holds the mesh.
        assert!(c.radius >= (Vec3::from(c.tiers[0].max) - Vec3::from(c.center)).length());
        std::fs::remove_dir_all(dir).ok();
        Ok(())
    }

    #[test]
    fn a_creature_with_a_changed_file_or_no_provenance_is_refused() {
        let dir = tiny_dir("refuse");
        let mut bytes = std::fs::read(dir.join(TINY.files[2])).unwrap();
        let n = bytes.len() - 1;
        bytes[n] ^= 1;
        std::fs::write(dir.join(TINY.files[2]), &bytes).unwrap();
        assert!(cook_in(&dir, &TINY).is_err(), "a flipped byte in LOD2");
        let dir2 = tiny_dir("noprov");
        std::fs::remove_file(dir2.join(TINY.files[0]).with_extension("provenance.json")).unwrap();
        assert!(cook_in(&dir2, &TINY).is_err(), "no provenance");
        let missing = Spec { slots: [&["Walk"], &["Run"], &["Idle"], &["Idle"]], ..TINY };
        assert!(cook_in(&tiny_dir("noclip"), &missing).is_err(), "a slot's clip the GLB lacks");
        std::fs::remove_dir_all(dir).ok();
        std::fs::remove_dir_all(dir2).ok();
    }

    /// The shipped animals (`public/assets/animals/`, or the folder
    /// `EO_ANIMALS_DIR` names) cook: every slot's clips found, the bulldog's
    /// collar on its neck, the pigeon at its real size. Skipped, and said so,
    /// where the files are absent.
    #[test]
    fn the_shipped_animals_cook() -> Result<()> {
        let dir = std::env::var_os("EO_ANIMALS_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
            eo_data::DataPaths::discover().map(|p| p.repo_root.join(DIR)).unwrap_or_default()
        });
        if !dir.join(BULLDOG.files[0]).is_file() {
            eprintln!("the shipped animals are not at {}: skipped", dir.display());
            return Ok(());
        }
        for spec in ALL {
            let c = cook_in(&dir, spec)?;
            let m = &c.meta;
            let names: Vec<&str> = m.loops.iter().map(|l| l.name.as_str()).collect();
            let want: Vec<&str> = spec.slots.iter().flat_map(|s| s.iter().copied()).collect();
            assert_eq!(names, want, "{}", spec.name);
            let tris: Vec<usize> = c.tiers.iter().map(|t| t.indices.len() / 3).collect();
            let size = Vec3::from(m.max) - Vec3::from(m.min);
            eprintln!(
                "{}: joints {} frames {:?} bake {:.1} MB tris {tris:?} size {:.2} x {:.2} x {:.2} m scale {} radius {:.2} strides {:?}",
                spec.name, c.joints, m.slot_frames, (c.bones.len() * 16) as f64 / 1e6, size.x, size.y, size.z, m.game_scale, c.radius,
                m.loops.iter().map(|l| (l.name.clone(), (l.stride_m * 100.0).round() / 100.0)).collect::<Vec<_>>()
            );
            assert!(tris.windows(2).all(|w| w[0] >= w[1]), "{}: LODs get coarser", spec.name);
            if spec.name == BULLDOG.name {
                assert_eq!(c.joints, 95);
                let collar = m.collar_at(0.0, 1, 0.0, 0.0).unwrap();
                assert!(collar.y > 0.2 && collar.y < 0.45 && collar.z > 0.05, "the collar on the neck: {collar}");
            } else {
                assert_eq!(c.joints, 52);
                if spec.name == PIGEON_CLOSED.name {
                    // a standing rock pigeon is about 0.30 m beak to tail (shorter than the
                    // field guide's 0.30-0.36 m, measured on a bird laid flat).
                    let len = size.z * m.game_scale;
                    assert!((0.28..0.32).contains(&len), "{}: {len} m long in the game", spec.name);
                } else if spec.name == CROW_CLOSED.name {
                    // a standing American crow is about 0.42 m bill tip to tail tip (Cornell Lab: 0.40-0.53 m).
                    let len = size.z * m.game_scale;
                    assert!((0.40..0.44).contains(&len), "{}: {len} m long in the game", spec.name);
                } else if spec.name == CROW_OPEN.name {
                    let span = size.x * m.game_scale;
                    assert!((0.50..0.95).contains(&span), "{}: {span} m wingspan in the game", spec.name);
                } else {
                    // its wings spread about half to two-thirds of a metre; the scan's are short
                    // for its body, about 0.45 m at the standing scale.
                    let span = size.x * m.game_scale;
                    assert!((0.43..0.75).contains(&span), "{}: {span} m wingspan in the game", spec.name);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn the_leash_segment_is_a_closed_unit_tube() {
        let b = leash_segment_body();
        assert_eq!(b.opaque.len(), 36);
        assert!(b.vertices.iter().all(|v| (v.pos[0].hypot(v.pos[1]) - 1.0).abs() < 1e-5 && (v.pos[2] == 0.0 || v.pos[2] == 1.0)));
    }
}
