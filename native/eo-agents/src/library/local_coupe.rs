//! Private, opt-in car. Install only after the shared fleet cache has loaded.
use super::{Builder, CookOptions, LampColours, Library, far_body};
use anyhow::{Context, Result, ensure};
use eo_data::external::Set;
use std::path::Path;

pub const SET: Set = Set {
    env: "EO_LOCAL_COUPE_ROOT",
    dir: "local-coupe",
};

mod optics;
pub mod workshop;
pub mod instruments;
pub(crate) use optics::filtered_layer;

#[derive(Clone)]
pub struct LocalCoupe {
    bytes: Vec<u8>,
    /// The GLB's SHA-256, checked as it was read: what its kit is found by (`masks::kit`).
    sha256: String,
    textures: bool,
    optics: bool,
    workshop: Option<String>,
    instruments: bool,
}

// Each part owns 46 consecutive affine transforms in the existing palette.
// Low two part bits select hood, trunk, passenger door or driver linkage.
const FRAMES: usize = 46;
pub(crate) const COUPE_ATLAS: i32 = -2;

struct Panels {
    tags: Vec<u32>,
    rows: Vec<[f32; 4]>,
}

fn panels(g: &gltf::Gltf) -> Result<Panels> {
    use glam::{Mat4, Quat, Vec3};
    use gltf::animation::util::ReadOutputs;

    // A damper can be mounted to another moving node. Compute each pose in
    // vehicle space before taking the delta from the cooked, closed mesh.
    let mut order = Vec::new();
    let mut stack: Vec<_> = g
        .default_scene()
        .context("missing coupe scene")?
        .nodes()
        .map(|n| (n, None))
        .collect();
    while let Some((node, parent)) = stack.pop() {
        order.push((node.index(), parent));
        stack.extend(node.children().map(|n| (n, Some(node.index()))));
    }
    let rest: Vec<_> = g.nodes().map(|n| n.transform().decomposed()).collect();
    let world = |local: &[([f32; 3], [f32; 4], [f32; 3])]| {
        let mut pose = vec![Mat4::IDENTITY; local.len()];
        for &(i, parent) in &order {
            let (t, r, s) = local[i];
            pose[i] = parent.map_or(Mat4::IDENTITY, |p| pose[p])
                * Mat4::from_scale_rotation_translation(
                    Vec3::from(s),
                    Quat::from_array(r).normalize(),
                    Vec3::from(t),
                );
        }
        pose
    };
    let closed = world(&rest);
    let mut tags = vec![0; rest.len()];
    let mut rows = Vec::new();
    let clips = ["Open Hood", "Open Trunk", "Open Door.R", "Open Door.L"];
    for (slot, name) in clips.into_iter().enumerate() {
        let clip = g
            .animations()
            .find(|a| a.name() == Some(name))
            .context("missing coupe clip")?;
        let mut frames = vec![rest.clone(); FRAMES];
        let mut joints = std::collections::BTreeSet::new();
        for channel in clip.channels() {
            let node = channel.target().node();
            let i = node.index();
            // Entry uses the fleet's continuous driver hinge, including its glass.
            if node.name() != Some("Door_FL") {
                joints.insert(i);
            }
            let reader = channel.reader(|_| g.blob.as_deref());
            ensure!(
                channel.sampler().output().count() == FRAMES,
                "unexpected coupe frame count"
            );
            match reader.read_outputs().context("missing coupe keyframes")? {
                ReadOutputs::Translations(it) => {
                    for (f, t) in frames.iter_mut().zip(it) {
                        f[i].0 = t;
                    }
                }
                ReadOutputs::Rotations(it) => {
                    for (f, r) in frames.iter_mut().zip(it.into_f32()) {
                        f[i].1 = r;
                    }
                }
                ReadOutputs::Scales(it) => {
                    for (f, s) in frames.iter_mut().zip(it) {
                        f[i].2 = s;
                    }
                }
                _ => anyhow::bail!("unexpected coupe animation channel"),
            }
        }
        let poses: Vec<_> = frames.iter().map(|f| world(f)).collect();
        for i in joints {
            let part = 32 + 4 * (rows.len() / (3 * FRAMES)) + slot;
            ensure!(part < 256 && tags[i] == 0, "invalid coupe panel tag");
            tags[i] = part as u32;
            let inverse = closed[i].inverse();
            for pose in &poses {
                let transform = pose[i] * inverse;
                ensure!(
                    transform.is_finite() && transform.determinant() > 0.,
                    "invalid coupe pose"
                );
                rows.extend_from_slice(&transform.transpose().to_cols_array_2d()[..3]);
            }
        }
    }
    Ok(Panels { tags, rows })
}

// The six textured finishes share a single Blender UV layout and map set.
// Keep the PNGs compressed until the renderer uploads the mip chains.
fn maps(g: &gltf::Gltf) -> Result<[Vec<u8>; 3]> {
    let mut maps = [None; 3];
    for mat in g.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let Some(base) = pbr.base_color_texture() else {
            continue;
        };
        let sources = [
            base.texture().source().index(),
            mat.normal_texture()
                .context("coupe normals")?
                .texture()
                .source()
                .index(),
            pbr.metallic_roughness_texture()
                .context("coupe ORM")?
                .texture()
                .source()
                .index(),
        ];
        ensure!(
            maps[0].is_none() || maps == sources.map(Some),
            "coupe atlas mismatch"
        );
        maps = sources.map(Some);
    }
    let blob = g.blob.as_deref().context("missing coupe buffer")?;
    let mut pngs = [const { Vec::new() }; 3];
    for (dst, index) in pngs.iter_mut().zip(maps) {
        let image = g
            .images()
            .nth(index.context("missing coupe texture")?)
            .context("invalid coupe image")?;
        let gltf::image::Source::View {
            view,
            mime_type: "image/png",
        } = image.source()
        else {
            anyhow::bail!("expected embedded coupe PNG");
        };
        *dst = blob
            .get(view.offset()..view.offset() + view.length())
            .context("truncated coupe image")?
            .to_vec();
    }
    Ok(pngs)
}

/// What the car's kit (`masks::kit`) gives its library entry.
pub(super) struct Kitted {
    lods: Vec<crate::catalog::Lod>,
    /// The masks' runs (`super::VehicleMasks::opaque`).
    pub(super) opaque: Option<Vec<[u32; 3]>>,
    /// (`--car-damage`) the finest level's cage and every level's weights.
    pub(super) dents: Option<(crate::automotive::cages::Cage, super::LevelWords)>,
}

/// A finest level's opaque runs as its masks' (`super::VehicleMasks::opaque`).
fn mask_runs(body: &crate::vehicles::CookedBody) -> Option<Vec<[u32; 3]>> {
    Some(body.corner_runs.as_ref()?.iter().filter(|r| !r.glass).map(|r| [r.start, r.count, r.corner]).collect())
}

impl Kitted {
    /// The parts of the kit of the GLB `sha256` that this run's switches use. A part that does
    /// not fit is said and left out; the car draws without it.
    pub(super) fn of(sha256: &str, body: &crate::vehicles::CookedBody, levels: &[Option<crate::vehicles::CookedBody>; 3], opts: CookOptions) -> Option<Self> {
        let kit = match crate::automotive::masks::kit::of(sha256) {
            Ok(kit) => kit?,
            Err(e) => {
                eprintln!("agents: the vehicle draws without its kit: {e:#}");
                return None;
            }
        };
        let opaque = kit.mask_files().and_then(|_| mask_runs(body));
        let dents = || -> Result<_> {
            let Some(cage) = kit.read_cage()? else { return Ok(None) };
            let mut finest = crate::automotive::dent_stream::body_words(&cage, &body.prims)?;
            // (a vertex the cook added, `vehicles::mend_normals`, is in no cage file: the file's own weights at its place)
            let own = finest.len().min(body.vertices.len());
            finest.extend(body.vertices[own..].iter().map(|v| crate::automotive::dent_stream::point_words(&cage.points, v.pos.into())));
            let cache = eo_assets::default_cache_dir();
            let coarser = |k: usize| levels[k].as_ref().map_or_else(|| Ok(vec![]), |l| kit.level_words(&cache, &body.vertices, &finest, &l.vertices));
            let (near, far) = (coarser(1)?, coarser(2)?);
            Ok(Some((cage, [finest, near, far])))
        };
        let dents = if opts.car_damage {
            dents().unwrap_or_else(|e| {
                eprintln!("agents: the vehicle draws undented: {e:#}");
                None
            })
        } else {
            None
        };
        Some(Self { lods: kit.lods(), opaque, dents })
    }
}

impl LocalCoupe {
    pub fn for_play(workshop: bool) -> Result<Self> {
        if workshop && let Some(root) = workshop::WORKSHOP.root() && root.join("active.json").is_file() {
            match workshop::read(&root) {
                Ok(car)=>return Ok(car),
                Err(e)=>eprintln!("Vehicle export rejected: {e:#}. Loading the local coupe."),
            }
        }
        Self::load()
    }

    pub fn load() -> Result<Self> {
        let root = SET
            .root()
            .context("local coupe needs external assets or EO_LOCAL_COUPE_ROOT")?;
        Self::read(&root).with_context(|| format!(
            "cannot load local coupe from {}. Run scripts/assets/prepare-local-coupe.py with the Blender GLB",
            root.display()
        ))
    }

    fn read(root: &Path) -> Result<Self> {
        let receipt: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("coupe.provenance.json"))?)?;
        let bytes = std::fs::read(root.join("coupe.glb"))?;
        let sha256 = eo_assets::glb::sha256_hex(&bytes);
        ensure!(
            receipt["bytes"] == bytes.len() && receipt["sha256"] == sha256.as_str(),
            "local coupe digest mismatch"
        );
        Ok(Self {
            bytes,
            sha256,
            textures: true,
            optics: false,
            workshop: None,
            instruments: false,
        })
    }

    pub fn with_instruments(mut self, enabled: bool) -> Self {
        self.instruments = enabled;
        self
    }

    pub fn with_textures(mut self, on: bool) -> Self {
        self.textures = on;
        self
    }

    pub fn with_optics(mut self, on: bool) -> Self {
        self.optics = on;
        self
    }

    pub fn install(self, lib: &mut Library, opts: CookOptions) -> Result<()> {
        let fallback = self.workshop.is_some().then_some((self.textures,self.optics));
        match self.install_checked(lib,opts) {
            Err(e) if fallback.is_some() && SET.root().is_some_and(|p|p.join("coupe.glb").exists()) => {
                eprintln!("Cannot use Blender vehicle: {e:#}. Loading the local coupe.");
                let (textures,optics)=fallback.unwrap();
                Self::load()?.with_textures(textures).with_optics(optics).install_checked(lib,opts)
            }
            result => result,
        }
    }

    fn install_checked(self, lib: &mut Library, opts: CookOptions) -> Result<()> {
        let lamps = LampColours::from_js(&crate::catalog::AgentsJs::load()?);
        let g = gltf::Gltf::from_slice(&self.bytes)?;
        let custom = self.workshop.is_some();
        let mut panels = if custom { workshop::hinges(&g)? } else { panels(&g)? };
        let rig = if custom && self.instruments {
            instruments::Instruments::read(&g, &mut panels.tags, lib.bones.len())?
        } else { None };
        let maps = (self.textures && !custom).then(|| maps(&g)).transpose()?;
        let mut body = if let Some(id) = self.workshop.as_deref() {
            ensure!(opts.vehicle_materials.is_some(), "workshop cars require --vehicle-materials");
            crate::vehicles::cook_workshop(&self.bytes, &lamps, opts, &panels.tags, id)?
        } else { crate::vehicles::cook_with_parts(
            &self.bytes,
            &lamps,
            opts.car_materials,
            opts.car_panels,
            false,
            opts.gltf_transmission,
            &panels.tags,
            opts.vehicle_materials.is_some(),
        )? };
        if custom {
            workshop::check_surfaces(&mut body)?;
        }
        if custom && !self.textures {
            body.extension_maps.clear();
            body.workshop_pigment = false; // use the library pigments without a texture to modulate
        }
        if !self.textures {
            // The original local import used these approximate linear finishes.
            for (m, name) in body.materials.iter_mut().zip(&body.material_names) {
                if m.layer != COUPE_ATLAS {
                    continue;
                }
                m.layer = -1;
                let (rgb, rough, metal) = match name.as_str() {
                    "VehiclePaint" => ([0.342, 0.006, 0.013, 1.], 0.355, 0.42),
                    "VehicleBrakeDisc" => ([0.27, 0.28, 0.30, 1.], 0.39, 0.91),
                    "VehicleTrimSatin" => ([0.03, 0.032, 0.037, 1.], 0.36, 0.3),
                    "VehicleTrimGloss" => ([0.03, 0.032, 0.038, 1.], 0.35, 0.36),
                    _ => ([0.03, 0.032, 0.036, 1.], 0.81, 0.),
                };
                m.base = rgb;
                m.params = [rough, metal, 0., 0.];
            }
        }
        if !opts.gltf_materials && !custom {
            body.extensions.clear();
        }
        crate::vehicles::cabin_windows(&mut body);
        ensure!(
            body.pivots.iter().all(Option::is_some)
                && body.driver_door.is_some()
                && body.driver_seat.is_some()
                && !body.glass.is_empty(),
            "incomplete local coupe rig"
        );
        let paint = if custom {
            let paint = body.materials.iter().find(|m|m.flags & crate::M_PAINT != 0)
                .context("vehicle needs an assigned body paint material")?;
            Some(workshop::pigment(paint.base))
        } else { None };
        if let (true, Some(set)) = (custom, opts.vehicle_materials) {
            for (m, name) in body.materials.iter().zip(&body.material_names) {
                let mut bound = *m;
                set.bind_workshop(name, &mut bound, false);
                ensure!(crate::automotive::slot_of(&bound).is_some(), "unbound workshop material {name:?}");
            }
        }
        let radius = body.pivots[0].unwrap()[1];
        let length = if custom { body.max[2]-body.min[2] } else {4.5};
        ensure!(length.is_finite() && length > 0. && radius > 0. && radius.is_finite(), "invalid vehicle dimensions");
        let lamps = (self.optics && !custom)
            .then(|| optics::Lamps::extract(&mut body))
            .transpose()?;
        // Use the fleet's part-aware reduction. Preserve the hinge axis on
        // simplified meshes as the player walks away from an open door.
        let reduce = |target, error| {
            let mut lod = far_body(&body, target, error);
            lod.driver_door = body.driver_door;
            Some(lod)
        };
        let mut levels = [None, reduce(22_000, 0.035), reduce(6_000, 0.08)];
        // The lamps' strips are cut out of the body and added to it: its kit's parts are for
        // the GLB as it was.
        let mut kit = if lamps.is_some() { None } else { Kitted::of(&self.sha256, &body, &levels, opts) };
        levels[0] = Some(body);
        if let Some(lamps) = lamps {
            // Add the narrow strips after reduction so the clusterer cannot
            // collapse an edge or join a brake segment to the running light.
            for (level, mesh) in levels.iter_mut().flatten().enumerate() {
                lamps.build(mesh, level);
            }
        }
        if opts.high_stop {
            for mesh in levels.iter_mut().flatten() {
                crate::automotive::high_stop::add(mesh);
            }
            if let (Some(k), Some(finest)) = (&mut kit, &levels[0]) {
                k.opaque = k.opaque.take().and_then(|_| mask_runs(finest));
            }
        }
        let mut b = Builder {
            lib: std::mem::take(lib),
            mat_ids: Default::default(),
        };
        // A workshop cockpit needs the seat anchor even with animated entry disabled.
        let vehicle_opts = CookOptions { vehicle_poses: custom || opts.vehicle_poses, ..opts };
        let fleet_meshes = b.lib.meshes.len();
        let dents = kit.as_ref().and_then(|k| k.dents.as_ref());
        b.vehicle_caged("localCoupe", &levels, length, radius, vehicle_opts, true, dents.map(|d| std::slice::from_ref(&d.0)), dents.map(|d| &d.1));
        if custom {
            workshop::group_vehicle_meshes(&mut b.lib, fleet_meshes);
        }
        if let Some(d) = &mut b.lib.dents {
            d.meshes.resize(b.lib.meshes.len(), crate::automotive::dent_stream::NO_STREAM);
        }
        if let Some(k) = kit {
            let model = b.lib.models.len() as u32 - 1;
            if let Some(opaque) = k.opaque {
                b.lib.meta.vehicle_masks.insert("localCoupe".into(), super::VehicleMasks { lod0_url: crate::automotive::masks::kit::url(&self.sha256), model, opaque });
            }
            b.lib.meta.vehicle_lods.insert("localCoupe".into(), k.lods);
        }
        b.lib.meta.workshop_id = self.workshop;
        b.lib.meta.workshop_paint = paint;
        if let Some(rig) = rig {
            // The nine live matrices immediately precede the opening panel clips.
            for _ in 0..9 {
                b.lib.bones.extend_from_slice(&glam::Mat4::IDENTITY.to_cols_array_2d()[..3]);
            }
            b.lib.meta.instruments = Some(rig);
        }
        let model = b.lib.models.last_mut().unwrap();
        model.skeleton = (b.lib.bones.len() / 3) as u32;
        b.lib.bones.extend(panels.rows);
        b.lib.coupe_maps = maps;
        if !b.lib.hero_extra.is_empty() {
            b.lib.hero_extra.resize(
                b.lib.vertices.len(),
                crate::HeroVertexExtra {
                    tangent: [127, 0, 0, 127],
                    attrs: [255, 128, 255, 0],
                    hd_uv: [0, 0],
                    morph_vertex: u32::MAX,
                },
            );
        }
        *lib = b.lib;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        F_BLEND, F_GLASS, F_THIN_GLASS, M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_TAIL,
        PART_DRIVER_DOOR,
    };

    #[test]
    fn local_coupe_rejects_modified_bytes() {
        let root = std::env::temp_dir().join(format!("eo-coupe-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("coupe.glb"), b"car").unwrap();
        let receipt = serde_json::json!({"bytes": 3, "sha256": eo_assets::glb::sha256_hex(b"old")});
        std::fs::write(root.join("coupe.provenance.json"), receipt.to_string()).unwrap();
        let result = LocalCoupe::read(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert!(
            result
                .err()
                .unwrap()
                .to_string()
                .contains("digest mismatch")
        );
    }

    #[test]
    fn local_coupe_optics_align_when_closed_and_split_at_the_trunk() {
        if !SET.root().is_some_and(|p| p.exists()) {
            eprintln!("private coupe absent, skipping GLB check");
            return;
        }
        let mut lib = Library::default();
        LocalCoupe::load()
            .unwrap()
            .with_optics(true)
            .install(
                &mut lib,
                CookOptions {
                    car_materials: true,
                    car_panels: true,
                    vehicle_poses: true,
                    far_body: true,
                    ..Default::default()
                },
            )
            .unwrap();
        let model = &lib.models[lib.model("localCoupe").unwrap() as usize];
        for id in model.meshes {
            let mesh = &lib.meshes[id as usize];
            let mut heights = [Vec::new(), Vec::new(), Vec::new()];
            let mut lenses = [Vec::new(), Vec::new()];
            let mut covers = [false; 2];
            for &index in &lib.indices[mesh.glass_first as usize..(mesh.glass_first + mesh.glass_count) as usize] {
                let v = lib.vertices[mesh.base_vertex as usize + index as usize];
                let mat = lib.materials[(v.tag & 0xffff) as usize];
                if mat.layer == super::optics::COVER {
                    assert_ne!(mat.flags & F_BLEND, 0);
                    assert!(mat.base[3] > 0. && mat.base[3] < 0.2);
                    covers[usize::from(v.pos[2] > 0.)] = true;
                }
            }
            assert_eq!(covers, [true, true], "rear and front shells must draw after the emitters");
            let mut running_cells = [0; 2];
            let mut stop = [false; 2];
            for tri in lib.indices
                [mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize]
                .chunks_exact(3)
            {
                let vertex = |i: usize| lib.vertices[mesh.base_vertex as usize + tri[i] as usize];
                let v = vertex(0);
                let mat = lib.materials[(v.tag & 0xffff) as usize];
                if mat.flags & (M_TAIL | M_BRAKE | M_DRL | M_HEAD) == 0 {
                    continue;
                }
                let uv = |i| glam::Vec2::from_array(vertex(i).uv.map(f32::from));
                assert!((uv(1) - uv(0)).perp_dot(uv(2) - uv(0)).abs() > 0.);
                let part = (v.tag >> 16) & 255;
                let side = usize::from(v.pos[0] > 0.);
                let on_lid = part >= 32 && part & 3 == 1;
                if mat.flags & M_BRAKE != 0 {
                    stop[usize::from(on_lid)] = true;
                }
                for i in 0..3 {
                    let p = vertex(i);
                    if mat.flags & M_HEAD != 0 && p.uv == [32768, 32768] {
                        lenses[side].push(tri[i]);
                    }
                    if mat.flags & M_TAIL == 0 {
                        continue;
                    }
                    if p.pos[1] < 0.8745 {
                        if p.uv == [0, 0] && i == 0 {
                            running_cells[side] += 1;
                        }
                    } else {
                        assert_eq!(on_lid, p.pos[0].abs() < 0.52);
                        heights[if on_lid { 1 } else { side * 2 }].push(p.pos[1]);
                    }
                }
            }
            for mut lens in lenses {
                lens.sort_unstable();
                lens.dedup();
                assert_eq!(lens.len(), 3);
            }
            for h in heights {
                let lo = h.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = h.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!(hi - lo > 0.01 && (hi + lo - 2. * 0.887).abs() < 0.001);
            }
            assert_eq!(running_cells, [6, 6]);
            assert_eq!(stop, [true, true]);
        }
    }

    #[test]
    fn local_coupe_rig_and_surfaces_survive_cooking() {
        if !SET.root().is_some_and(|p| p.exists()) {
            eprintln!("private coupe absent, skipping GLB check");
            return;
        }
        let opts = CookOptions {
            car_materials: true,
            car_panels: true,
            gltf_materials: true,
            gltf_transmission: true,
            vehicle_poses: true,
            far_body: true,
            ..Default::default()
        };
        let mut lib = Library::default();
        LocalCoupe::load().unwrap().install(&mut lib, opts).unwrap();
        let id = lib.model("localCoupe").unwrap();
        let model = &lib.models[id as usize];
        assert!(
            lib.coupe_maps
                .as_ref()
                .unwrap()
                .iter()
                .all(|m| m.starts_with(b"\x89PNG"))
        );
        let cabin = lib.meta.driver_cabins[&id];
        assert!(cabin.seat[0] > 0. && cabin.handle.unwrap()[0] > cabin.seat[0]);
        assert!(model.driver_door[3] < -1.0 && model.driver_door[0] > 0.);
        let sizes = model.meshes.map(|m| lib.triangles(m));
        eprintln!(
            "coupe triangles {sizes:?}, wheels {:?}, cabin {cabin:?}",
            model.wheel
        );
        assert!(sizes.windows(2).all(|s| s[0] > s[1]));
        for mesh in model.meshes {
            let mesh = lib.meshes[mesh as usize];
            let mut wheels = [false; 4];
            let mut flags = 0;
            let mut panels = [false; 3];
            let mut window = false;
            let mut moving_glass = false;
            let mut moving_paint = false;
            for &i in &lib.indices
                [mesh.first_index as usize..(mesh.glass_first + mesh.glass_count) as usize]
            {
                let v = lib.vertices[mesh.base_vertex as usize + i as usize];
                let mat = lib.materials[(v.tag & 0xffff) as usize];
                let part = (v.tag >> 16) & 255;
                flags |= mat.flags;
                if part >= 32 {
                    let slot = (part & 3) as usize;
                    if slot == 2 && mat.flags & F_GLASS != 0 {
                        window = true;
                    }
                    if slot < 3 && mat.flags & M_PAINT != 0 {
                        assert_eq!(mat.layer, COUPE_ATLAS);
                        assert!((mat.params[2] - 0.55).abs() < 1e-5);
                        let joint = (part - 32) as usize / 4;
                        let start = 3 * (model.skeleton as usize + joint * FRAMES);
                        let pos = glam::Vec3::from_array(v.pos).extend(1.);
                        let row = |frame: usize, axis: usize| {
                            glam::Vec4::from_array(lib.bones[start + 3 * frame + axis]).dot(pos)
                        };
                        let axis = if slot == 2 { 0 } else { 1 };
                        assert!((row(0, axis) - pos[axis]).abs() < 0.001);
                        let delta = row(FRAMES - 1, axis) - pos[axis];
                        panels[slot] |= v.uv != [0, 0]
                            && if slot == 2 {
                                delta < -0.55
                            } else {
                                delta > 0.30
                            };
                    }
                }
                if (1..=4).contains(&part) {
                    wheels[part as usize - 1] = true;
                }
                if part == PART_DRIVER_DOOR {
                    moving_paint |= mat.flags & M_PAINT != 0;
                    let glass = F_GLASS | F_BLEND | F_THIN_GLASS;
                    moving_glass |= mat.flags & glass == glass && mat.thin_absorption < 0.2;
                }
            }
            assert!(
                panels == [true; 3] && window,
                "panels {panels:?}, passenger glass {window}"
            );
            assert!(wheels.into_iter().all(|spin| spin) && moving_glass && moving_paint);
            let lamps = M_HEAD | M_DRL | M_TAIL | M_BRAKE | M_INDICATOR;
            assert_eq!(flags & lamps, lamps);
        }
    }
}
