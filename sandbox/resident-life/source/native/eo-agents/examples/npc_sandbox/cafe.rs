//! Optional asset-backed room for the CPU sandbox. No game host or GPU.
//! Only --planner uses loopback. Missing original art is an error.
use crate::render::cafe_mesh::{Light, Panel};
use anyhow::{Context, Result, ensure};
use eo_assets::park_models::{ParkAssetMesh, load_glb_verified};
use eo_data::external::HOUSEHOLD_ITEMS;
use eo_sim::cafe::CafeRecord;
use eo_sim::interaction::{CounterGeometry, SeatSupport, ring_support};
use glam::{Mat3, Vec3};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[path = "cafe_digits.rs"]
mod digits;
#[path = "cafe_lips.rs"]
mod lips;
#[path = "cafe_observer.rs"]
mod observer;
#[path = "cafe_posture.rs"]
mod posture;
#[path = "cafe_sips.rs"]
mod sips;
#[path = "cafe_visit.rs"]
mod visit;

#[derive(Default, PartialEq)]
pub(super) struct Options {
    pub record: bool,
    pub contact_detail: bool,
    pub metahuman_crowd: bool,
    pub people_wardrobe: bool,
    pub mixed_cast: bool,
    pub track: bool,
    pub pan: bool,
    pub survey: bool,
    pub planner: bool,
    pub neural: bool,
    pub follow: Option<u32>,
    pub observe: Option<u32>,
    pub wave_stdin: bool,
    pub seconds: Option<u32>,
    pub speech: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Plan {
    id: String,
    front_width_m: f32,
    exterior_wall_m: f32,
    levels: Vec<Level>,
    placements: Vec<Placement>,
    lamps: Vec<Lamp>,
    finishes: Vec<Palette>,
}

#[derive(Deserialize)]
struct Level {
    doors: Vec<Door>,
}

#[derive(Deserialize)]
struct Door {
    from: String,
    #[serde(rename = "type")]
    kind: String,
    width_m: f64,
}

#[derive(Deserialize)]
struct Palette {
    by_kind: BTreeMap<String, Paint>,
}

#[derive(Deserialize)]
struct Paint {
    wall_color_srgb: String,
    ceiling_color_srgb: String,
}

#[derive(Deserialize)]
struct Placement {
    asset: String,
    id: String,
    at: [f32; 3],
    yaw_deg: f32,
}

#[derive(Deserialize)]
struct Lamp {
    at: [f32; 3],
    color: [f32; 3],
    candela: f32,
}

impl Plan {
    // Unmirrored, flat, at the origin with the front looking along +Z.
    fn world(&self, [x, z, y]: [f32; 3]) -> Vec3 {
        Vec3::new(x - self.front_width_m * 0.5, y, self.exterior_wall_m - z)
    }
}

struct Room {
    plan: Plan,
    meshes: BTreeMap<String, ParkAssetMesh>,
    record: CafeRecord,
    wall: Vec3,
    ceiling: Vec3,
    floor: f32,
}

fn paint(hex: &str) -> Result<Vec3> {
    let hex = hex
        .strip_prefix('#')
        .context("house plan finish must be an sRGB hex color")?;
    ensure!(hex.len() == 6 && hex.is_ascii());
    let get = |i| u8::from_str_radix(&hex[i..i + 2], 16).map(|v| f32::from(v) / 255.);
    Ok(Vec3::new(get(0)?, get(2)?, get(4)?).map(|v| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }))
}

fn fixture(root: &Path, key: &str) -> Result<ParkAssetMesh> {
    let provenance = root.join(format!("public/assets/items/{key}/{key}.provenance.json"));
    let data: serde_json::Value = serde_json::from_slice(&std::fs::read(provenance)?)?;
    let pin = &data["assets"][key];
    let path = HOUSEHOLD_ITEMS
        .file(root, pin["path"].as_str().context("missing path")?)
        .with_context(|| format!("locate {key} in the original household pack"))?;
    let mesh = load_glb_verified(
        &path,
        pin["bytes"].as_u64().context("missing byte count")?,
        pin["sha256"].as_str().context("missing hash")?,
    )?;
    ensure!(
        mesh.has_valid_uvs() && !mesh.parts.is_empty(),
        "missing UVs or geometry on {key}"
    );
    Ok(mesh)
}

impl Room {
    fn load(root: &Path) -> Result<Self> {
        let dir = root.join("public/data/interiors");
        let mut record = CafeRecord::parse(&std::fs::read_to_string(dir.join("cafe-01.json"))?)
            .map_err(anyhow::Error::msg)?;
        let plans: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(dir.join("house-plans.json"))?)?;
        let plan: Plan = serde_json::from_value(
            plans
                .into_iter()
                .find(|p| p["id"] == record.id)
                .context("cafe plan")?,
        )?;
        ensure!(plan.id == record.id);
        let entry = plan.levels.first()
            .and_then(|floor| floor.doors.iter().find(|d| d.from == "outside" && d.kind == "entry"))
            .context("missing shop entry")?;
        record.fit_entry(entry.width_m, f64::from(plan.exterior_wall_m))
            .map_err(anyhow::Error::msg)?;
        let palette = plan
            .finishes
            .iter()
            .find_map(|f| f.by_kind.get("shop"))
            .context("missing shop finishes")?;
        let wall = paint(&palette.wall_color_srgb)?;
        let ceiling = paint(&palette.ceiling_color_srgb)?;
        let mut meshes = BTreeMap::<String, ParkAssetMesh>::new();
        record
            .seat_support
            .resize(record.seats.len(), SeatSupport::Fixed);
        for p in &plan.placements {
            let key = p
                .asset
                .strip_prefix("items/")
                .context("unknown fixture class")?;
            if !meshes.contains_key(&p.asset) {
                meshes.insert(p.asset.clone(), fixture(root, key)?);
            }
            if key == "cafe_stool" {
                let i: usize =
                    p.id.strip_prefix("seat-")
                        .context("stool seat id")?
                        .parse()?;
                let mesh = &meshes[&p.asset];
                let (h, r) =
                    ring_support(&mesh.positions, mesh.max[1]).context("missing stool ring")?;
                record.seat_support[i] = SeatSupport::Footrest {
                    height_m: h + p.at[2],
                    radius_m: r,
                };
            }
        }
        let triangles = plan.placements.iter().flat_map(|p| {
            let mesh = &meshes[&p.asset];
            let turn = Mat3::from_rotation_y(p.yaw_deg.to_radians());
            let origin = plan.world(p.at);
            mesh.indices.chunks_exact(3).map(move |tri| {
                std::array::from_fn(|i| {
                    let v = origin + turn * Vec3::from(mesh.positions[tri[i] as usize]);
                    [f64::from(v.x), f64::from(v.y), -f64::from(v.z)]
                })
            })
        });
        record.counter_geometry = CounterGeometry::measure(&record, false, triangles);
        let g = record
            .counter_geometry
            .as_ref()
            .context("missing measured counter")?;
        ensure!(
            g.preparation.is_some() && !g.pickup_offsets.is_empty(),
            "unusable counter"
        );
        eprintln!(
            "{} original fixtures, {} placements, {} lamps, {} triangles, {g:?}",
            meshes.len(),
            plan.placements.len(),
            plan.lamps.len(),
            plan.placements
                .iter()
                .map(|p| meshes[&p.asset].triangles())
                .sum::<u64>()
        );
        let deck = plan
            .placements
            .iter()
            .find(|p| p.asset.starts_with("items/cafe_floor_"))
            .context("missing furnished floor")?;
        let floor = deck.at[2] + meshes[&deck.asset].max[1];
        Ok(Self {
            plan,
            meshes,
            record,
            wall,
            ceiling,
            floor,
        })
    }

    fn view(&self, eye: Vec3, aim: Vec3, fov: f32, width: usize, height: usize) -> Panel {
        let lights = self
            .plan
            .lamps
            .iter()
            .map(|l| Light {
                point: self.plan.world(l.at),
                intensity: Vec3::from(l.color) * (l.candela / 760.),
            })
            .collect();
        let mut panel = Panel::new(eye, aim, fov, width, height, lights, self.floor);
        panel.enclose(self.record.size.map(|m| m as f32), self.wall, self.ceiling);
        if let Some(front) = self.record.frontage() {
            panel.entrance(front, self.wall);
        }
        for p in &self.plan.placements {
            panel.fixture(
                &self.meshes[&p.asset],
                Mat3::from_rotation_y(p.yaw_deg.to_radians()),
                self.plan.world(p.at),
            );
        }
        panel.contact_shading();
        panel
    }
}

pub(super) fn run(dir: &Path, seed: u64, options: Options) -> Result<()> {
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(dir).with_context(|| {
        format!("The café recording needs a fresh output directory at {}", dir.display())
    })?;
    let paths = eo_data::DataPaths::discover()?;
    let room = Room::load(&paths.repo_root)?;
    if !options.survey {
        let [width, _, depth] = room.record.size.map(|s| s as f32);
        let panel = room.view(
            Vec3::new(0., 1.62, 0.35),
            Vec3::new(0., 1.4, -depth * 0.74),
            66.,
            1280,
            800,
        );
        panel.image().save_png(&dir.join("entrance.png"))?;
        drop(panel);
        let side = room.view(
            Vec3::new(width * 0.34, 1.52, -depth * 0.57),
            Vec3::new(-width * 0.23, 1.1, -depth * 0.71),
            55.,
            1280,
            800,
        );
        side.image().save_png(&dir.join("service.png"))?;
    }
    visit::run(&paths, room, dir, u32::try_from(seed)?, options)
}

use crate::render::cafe_mesh::{Finish, Vertex};
use eo_agents::library::Library;
use eo_agents::{GpuAgent, HERO_MAX_JOINTS, HERO_MORPH_WEIGHTS, HeroFrameOutput};
use eo_assets::park_models::DecodedImage;
use glam::{Quat, Vec2, Vec4};
use std::sync::Arc;

// The 540p study needs a filtered mip, not a resized crowd UV map.
// Select an intact source BC3 level once per layer. Its fourth channel
// stores roughness or a skin mask and must never cut holes in the face.
fn study_albedo(mut bytes: &[u8], mut side: u32) -> Result<Option<DecodedImage>> {
    if bytes.is_empty() { return Ok(None); }
    ensure!(side >= 4 && side.is_power_of_two(), "invalid skin layer");
    while side > 1024 {
        bytes = bytes.get(eo_agents::rocketbox::bc_level_bytes(0, side)..)
            .context("incomplete skin mip chain")?;
        side >>= 1;
    }
    let src = bytes.get(..eo_agents::rocketbox::bc_level_bytes(0, side))
        .context("missing skin mip")?;
    Ok(Some(DecodedImage {
        width: side,
        height: side,
        rgba: eo_agents::rocketbox::bc_level_rgba(0, src, side),
    }))
}

/// MetaHuman collection pages in people_hero_skin.wgsl. The source
/// charts have independent normalized coordinates. Keep both taps of
/// the bilinear filter inside the chart, including at exact UV seams.
fn chart_uv(uv: Vec2, role: u32, region: u8, side: u32) -> Vec2 {
    let (origin, size) = match role {
        eo_agents::M_ROLE_BODY_SKIN => (Vec2::new(0.0, 0.25), 0.25),
        eo_agents::M_ROLE_TEETH => (Vec2::new(0.25, 0.0), 0.25),
        eo_agents::M_ROLE_CLOTH => (Vec2::new(if region >= 128 { 0.5 } else { 0.0 }, 0.5), 0.5),
        _ => (Vec2::ZERO, 1.0),
    };
    let pad = Vec2::splat(0.5 / side as f32);
    origin + (uv * size).clamp(pad, Vec2::splat(size) - pad)
}

#[test]
fn study_body_page_keeps_head_cloth_and_teeth_on_their_own_tiles() {
    use eo_agents::{M_ROLE_BODY_SKIN, M_ROLE_TEETH, M_ROLE_CLOTH, M_ROLE_FACE_SKIN};
    for (role, region, centre) in [
        (M_ROLE_FACE_SKIN, 255, [0.5, 0.5]),
        (M_ROLE_TEETH, 0, [0.375, 0.125]),
        (M_ROLE_BODY_SKIN, 0, [0.125, 0.375]),
        (M_ROLE_CLOTH, 127, [0.25, 0.75]),
        (M_ROLE_CLOTH, 128, [0.75, 0.75]),
    ] {
        assert_eq!(chart_uv(Vec2::splat(0.5), role, region, 1024), Vec2::from(centre));
        let edge = chart_uv(Vec2::ONE,role,region,1024)*1024.;
        assert_eq!(edge.fract(), Vec2::splat(0.5));
    }
}

struct SkinMaps {
    face: Option<DecodedImage>,
    body: Option<DecodedImage>,
}

impl SkinMaps {
    fn map(&self, flags: u8) -> Option<&DecodedImage> {
        use eo_agents::{HERO_ATTR_HAS_HD_UV, HERO_ATTR_IS_HD_BODY, HERO_ATTR_MICRO_GROOM};
        if flags & (HERO_ATTR_HAS_HD_UV | HERO_ATTR_MICRO_GROOM) != HERO_ATTR_HAS_HD_UV {
            return None;
        }
        // The eye shader evaluates a separate optical model. Use the
        // supplied crowd eye chart for a diffuse-only software preview.
        if matches!(u32::from(flags & 15), eo_agents::M_ROLE_SCLERA | eo_agents::M_ROLE_CORNEA_IRIS) {
            return None;
        }
        if flags & HERO_ATTR_IS_HD_BODY != 0 {
            self.body.as_ref()
        } else {
            self.face.as_ref()
        }
    }
}

struct Cast {
    wardrobe: bool,
    skin_maps: Vec<SkinMaps>,
    library: Arc<Library>,
    textures: Vec<DecodedImage>,
}

impl Cast {
    fn load(root: &Path, crowd: bool, wardrobe: bool) -> Result<Self> {
        let library = Arc::new(if crowd {
            let path = eo_agents::library::METAHUMAN_CROWD.root()
                .context("--metahuman-crowd requires a local character collection")?;
            eo_agents::library::cook_crowd_sample(root, &path)
                .with_context(|| format!("loading fitted residents from {}", path.display()))?
        } else {
            eo_agents::library::cook_resident_sample(root, 16)?
        });
        let textures = library
            .atlases
            .iter()
            .map(|atlas| {
                let rgba = if atlas.maps[0].is_empty() {
                    eo_agents::rocketbox::bc_level_rgba(0, &atlas.bc[0], atlas.res)
                } else {
                    atlas.maps[0][..(4 * atlas.res * atlas.res) as usize].to_vec()
                };
                DecodedImage {
                    width: atlas.res,
                    height: atlas.res,
                    rgba,
                }
            })
            .collect();
        eprintln!(
            "{} people, {} morph deltas, {} measured grip models",
            library.meta.people_models.len(),
            library.morph_deltas.len(),
            library.meta.carry_grip.iter().filter(|b| **b).count()
        );
        let skin_maps = library.hd_heads.iter().map(|layer| {
            Ok(SkinMaps {
                face: study_albedo(&layer.head_albedo_bc3,layer.res)?,
                body: study_albedo(&layer.body_albedo_bc3,layer.body_res)?,
            })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { library, textures, skin_maps, wardrobe })
    }

    fn skin(
        &self,
        frame: &HeroFrameOutput,
        actor: &eo_agents::HeroInstanceData,
        absolute: usize,
    ) -> (Vec3, Vec3) {
        let lib = &self.library;
        let v = &lib.vertices[absolute];
        let mut pos = Vec3::from(v.pos);
        let mut normal = Vec3::from_slice(&v.normal.map(|c| f32::from(c) / 127.));
        let slot = actor.rig_info[0] as usize;
        if let Some(h) = lib
            .hero_extra
            .get(absolute)
            .and_then(|v| lib.morph_headers.get(v.morph_vertex as usize))
        {
            let weights = &frame.morph_weights[slot * HERO_MORPH_WEIGHTS..][..HERO_MORPH_WEIGHTS];
            for d in &lib.morph_deltas[h.delta_offset as usize..][..h.delta_count as usize] {
                let (key, dp, dn) = eo_agents::morphs::unpack_morph_delta(*d);
                if let Some(w) = lips::morph_weight(weights, key) {
                    pos += dp * w;
                    normal += dn * w;
                }
            }
        }
        let mut point = Vec3::ZERO;
        let mut direction = Vec3::ZERO;
        for (&j, &weight) in v.joints.iter().zip(&v.weights) {
            if weight == 0 {
                continue;
            }
            let row = (slot * HERO_MAX_JOINTS + j as usize) * 3;
            let rows = &frame.live_bones[row..][..3];
            let apply = |p: Vec4| Vec3::from_array(std::array::from_fn(|k| Vec4::from(rows[k]).dot(p)));
            let w = f32::from(weight) / 255.;
            point += apply(pos.extend(1.)) * w;
            direction += apply(normal.extend(0.)) * w;
        }
        pos = point;
        normal = direction;
        (pos, normal)
    }

    /// Apply the published sparse expressions and palette in the same
    /// order as the hero shader. No interpolated screen-space cutouts.
    fn paint(&self, panel: &mut Panel, frame: &HeroFrameOutput, instances: &[GpuAgent]) {
        use eo_agents::wardrobe::{crowd_fabric, garment_triangle};
        let lib = &self.library;
        for (i, body) in instances.iter().enumerate() {
            let Some(model) = lib.models.get(body.model as usize) else {
                continue;
            };
            let hero = frame
                .instances
                .iter()
                .find(|inst| inst.mesh_slice[3] as usize == i);
            if hero.is_none() && !lib.meta.handheld_prop_models.contains(&body.model) {
                continue;
            }
            let mesh = &lib.meshes[model.meshes[0] as usize];
            let indices = &lib.indices[mesh.first_index as usize..][..mesh.index_count as usize];
            let Some(n) = indices.iter().max().map(|i| *i as usize + 1) else {
                continue;
            };
            let start = mesh.base_vertex as usize;
            let rot = Quat::from_array(hero.map_or(body.rot, |a| a.rot));
            let origin =
                hero.map_or_else(|| Vec3::from(body.pos), |a| Vec3::from_slice(&a.pos_scale));
            let scale = hero.map_or(body.scale, |a| a.pos_scale[3]);
            let maps = hero.and_then(|a| self.skin_maps.get(a.rig_info[2] as usize));
            let source = |index: usize| {
                let extra = maps.and_then(|_| lib.hero_extra.get(start + index))?;
                let image = maps?.map(extra.attrs[3])?;
                let raw = Vec2::from(extra.hd_uv.map(|x| f32::from(x) / 65535.));
                let role = u32::from(extra.attrs[3] & 15);
                Some((chart_uv(raw, role, extra.attrs[0], image.width), image))
            };
            let mut vertices = Vec::with_capacity(n);
            for (relative, v) in lib.vertices[start..][..n].iter().enumerate() {
                let (pos, normal) = if let Some(actor) = hero {
                    self.skin(frame, actor, start + relative)
                } else {
                    (Vec3::from(v.pos),Vec3::from_slice(&v.normal.map(|c| f32::from(c) / 127.)))
                };
                vertices.push(Vertex {
                    pos: origin + rot * (pos * scale),
                    normal: rot * normal,
                    uv: source(relative).map_or_else(
                        || Vec2::from(v.uv.map(|x| f32::from(x) / 65535.)), |v| v.0,
                    ),
                });
            }
            // Shape floor darkening from the animated shoe vertices.
            // No part of this pass can change a joint or a contact test.
            if hero.is_some() {
                use eo_agents::pose_pool::{J_L_FOOT, J_R_FOOT};
                panel.floor_shade(origin, 0.56, 0.18);
                let mut bounds = [(Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)); 2];
                for (point, v) in vertices.iter().zip(&lib.vertices[start..]) {
                    if point.pos.y > origin.y + 0.34 {
                        continue;
                    }
                    for (&j, &w) in v.joints.iter().zip(&v.weights) {
                        if w < 96 {
                            continue;
                        }
                        for (i, foot) in [J_L_FOOT, J_R_FOOT].into_iter().enumerate() {
                            if [foot, foot + 1].contains(&(j as usize)) {
                                bounds[i].0 = bounds[i].0.min(point.pos);
                                bounds[i].1 = bounds[i].1.max(point.pos);
                            }
                        }
                    }
                }
                for (lo, hi) in bounds {
                    if !lo.is_finite() {
                        continue;
                    }
                    let height = (lo.y - origin.y).max(0.);
                    let at = (lo + hi) * 0.5;
                    let strength = 0.55 * (1. - height / 0.31).max(0.);
                    panel.floor_shade(at, 0.18 + height * 0.3, strength);
                }
            }
            let fabric = crowd_fabric(lib, body, self.wardrobe);
            let material = |tri: usize| {
                let offset = indices[tri] as usize;
                let garment = fabric.and_then(|_| {
                    let corners = [tri, tri + 1, tri + 2].map(|i| &lib.vertices[start + indices[i] as usize]);
                    garment_triangle(lib, corners)
                });
                let id = (lib.vertices[start + offset].tag & 0xffff) as usize;
                let flags = maps.map_or(0, |_| lib.hero_extra[start + offset].attrs[3]);
                (id, flags, garment)
            };
            let mut k = 0;
            while k < indices.len() {
                let id = material(k);
                let mut end = k + 3;
                while end < indices.len() && material(end) == id {
                    end += 3;
                }
                let mat = &lib.materials[id.0];
                let hd = source(indices[k] as usize).map(|(_, image)| image);
                panel.triangles(
                    &vertices,
                    &indices[k..end],
                    Finish {
                        base: mat.base.into(),
                        skin: hd.is_some() && matches!(
                            u32::from(id.1 & 15),
                            eo_agents::M_ROLE_FACE_SKIN | eo_agents::M_ROLE_BODY_SKIN
                        ),
                        cloth: fabric.zip(id.2),
                        color: hd.or_else(|| self.textures
                            .get(mat.layer as usize)
                            .filter(|_| hero.is_some())),
                        orm: None,
                        cutoff: if hd.is_some() { 0. } else { 0.42 },
                        roughness: mat.params[0],
                        emission: Vec3::from_slice(&mat.emissive),
                    },
                );
                k = end;
            }
        }
    }
}
