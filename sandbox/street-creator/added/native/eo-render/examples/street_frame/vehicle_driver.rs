//! Optional drivers for verified motion proofs. Add only the selected LOD0 tier and atlas.
use eo_agents::{AgentMaterial, CLASS_PERSON, GpuAgent, GpuMesh, GpuModel, M_ATLAS};
use eo_agents::{library::Library, occupants::CABIN_CLIP, rocketbox};
use glam::{Quat, Vec3};
use std::{fs, path::Path};

pub const SEDANS: [&str; 2] = ["female-adult-03", "male-adult-11"];
pub const BUS: [&str; 1] = ["business-female-01"];

pub struct Driver {
    model: u32,
    origin: Vec3,
    scale: f32,
}
impl Driver {
    pub fn agent(&self, car: &GpuAgent) -> GpuAgent {
        let pos = Vec3::from_array(car.pos) + Quat::from_array(car.rot) * (self.origin * car.scale);
        GpuAgent {
            pos: pos.to_array(),
            model: self.model,
            rot: car.rot,
            scale: self.scale * car.scale,
            color: u32::MAX,
            clip: CABIN_CLIP,
            clip_phase: 0.0,
            ..Default::default()
        }
    }
}

fn expected(name: &str, suffix: &str) -> Option<&'static str> {
    match (name, suffix) {
        ("female-adult-03", "rows") => {
            Some("244d325ecfa6c68f87457a37fcdefbd2ff6585b27a69dc66e27d17a2c28206fb")
        }
        ("female-adult-03", "origin") => {
            Some("df441d855d64ec7dba02393f0ee1b4294522814e9a09ea051d98bf715a8b5172")
        }
        ("female-adult-03", "bind") => {
            Some("ca37b6d8a49c641f211672deb4558999f7653e090b3c67d6ee194dd1e7b00625")
        }
        ("male-adult-11", "rows") => {
            Some("796e0b809fc1803c9d262a3d35f9bc0441754c63decd0236cce16651e7ca46c2")
        }
        ("male-adult-11", "origin") => {
            Some("cba89c84c9522673b4f6997c558cf9f923b682b3c007b9c952ad0ce30d5f851b")
        }
        ("male-adult-11", "bind") => {
            Some("9bf4e8f4b6fb6d7118deb476244b2de920842b16f464d9b7cc8421f015b0f1a2")
        }
        ("business-female-01", "rows") => {
            Some("0001b72b569666dbd4319f096af4e1948e3f1cf86468f50f7eab128f756a0e1f")
        }
        ("business-female-01", "origin") => {
            Some("af0d31cb840a8cdb8d8f86243ca51a61480c179372d176bed97676c72e3b86e2")
        }
        ("business-female-01", "bind") => {
            Some("5f59b800773df799ffaa554c78a776122a22452e33515da2cae2f168aaccbcee")
        }
        _ => None,
    }
}

fn floats(dir: &Path, name: &str, suffix: &str, n: usize) -> Result<Vec<f32>, String> {
    let data = fs::read(dir.join(format!("{name}.{suffix}"))).map_err(|e| e.to_string())?;
    if expected(name, suffix) != Some(eo_assets::glb::sha256_hex(&data).as_str()) {
        return Err(format!("driver proof digest mismatch: {name}.{suffix}"));
    }
    if data.len() != 4 * n {
        return Err(format!("invalid {name}.{suffix} length"));
    }
    let values = data
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect::<Vec<_>>();
    if !values.iter().all(|x| x.is_finite()) {
        return Err(format!("non-finite {name}.{suffix}"));
    }
    Ok(values)
}

pub fn install(
    lib: &mut Library,
    asset_root: &Path,
    pose_dir: &Path,
    vehicle_name: &str,
) -> Result<Vec<Driver>, String> {
    let names: &[&str] = match vehicle_name {
        "sedan" => &SEDANS,
        "cityBus" => &BUS,
        _ => return Ok(Vec::new()),
    };
    let people_root = eo_data::external::PEOPLE
        .resolve(std::env::var_os("EO_PEOPLE_ROOT"), Some(asset_root))
        .ok_or("No people set location")?;
    if !people_root.join("LICENSES.md").is_file() || !people_root.join("objects").is_dir() {
        return Ok(Vec::new());
    }
    let manifest = rocketbox::Manifest::load().map_err(|e| e.to_string())?;
    let mut prepared = Vec::with_capacity(names.len());
    for &name in names {
        let entry = manifest
            .avatars
            .iter()
            .find(|a| a.id == name && a.pool)
            .ok_or("missing registered avatar")?;
        if entry.files.values().any(|p| !people_root.join(p).is_file()) {
            return Ok(Vec::new());
        }
        let av =
            rocketbox::cook_avatar(&people_root, &manifest, entry).map_err(|e| e.to_string())?;
        let bind = floats(pose_dir, name, "bind", 55 * 3)?;
        if !av.skeleton.pos.iter().flat_map(|p| p.to_array()).eq(bind) {
            return Err("driver rest skeleton mismatch".into());
        }
        let rows = floats(pose_dir, name, "rows", 55 * 3 * 4)?;
        let origin = floats(pose_dir, name, "origin", 4)?;
        prepared.push((av, rows, origin));
    }
    Ok(prepared
        .into_iter()
        .map(|(av, rows, origin)| append(lib, av, rows, origin))
        .collect())
}

fn append(lib: &mut Library, av: rocketbox::RbAvatar, rows: Vec<f32>, origin: Vec<f32>) -> Driver {
    let name = &av.id;
    let layer = lib.atlases.len() as i32;
    lib.meta.atlas_res = av.atlas.res;
    lib.atlases.push(av.atlas);
    let material = lib.materials.len() as u32;
    lib.materials.push(AgentMaterial {
        base: [1.; 4],
        params: [1., 0., 1., 0.],
        flags: M_ATLAS,
        layer,
        ..Default::default()
    });
    let skeleton = (lib.bones.len() / 3) as u32;
    lib.bones
        .extend(rows.chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]));
    let tier = &av.tiers[0];
    let mesh = lib.meshes.len() as u32;
    let first_index = lib.indices.len() as u32;
    let base_vertex = lib.vertices.len() as i32;
    lib.vertices.extend(tier.vertices.iter().map(|v| {
        let mut v = *v;
        v.tag = (v.tag & !0xffff) | material;
        v
    }));
    lib.indices.extend_from_slice(&tier.indices);
    lib.meshes.push(GpuMesh {
        first_index,
        index_count: tier.indices.len() as u32,
        glass_first: lib.indices.len() as u32,
        glass_count: 0,
        base_vertex,
        pad: [skeleton, 55, 1],
    });
    lib.meta.mesh_triangles.push(tier.indices.len() as u32 / 3);
    let model = lib.models.len() as u32;
    lib.models.push(GpuModel {
        meshes: [mesh; 4],
        center: [0., 0.2, 0.25],
        radius: 1.0,
        class: CLASS_PERSON,
        skeleton,
        joints: 55,
        ..Default::default()
    });
    lib.meta.model_names.push(name.to_string());
    lib.meta.people_models.push(model);
    lib.meta.family_heights.push(av.height);
    Driver {
        model,
        origin: Vec3::from_slice(&origin),
        scale: origin[3],
    }
}
