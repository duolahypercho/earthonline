//! One admitted street fig shares the normal prop lists, materials and lighting.
//! Its close slot points at a wood stream and a repeated blade topology. All
//! other levels retain the original survey model, including its proxy handoff.

use super::{
    assembly::{self, Influence, Node, Packed, Part},
    skeleton::{Palette, Skeleton, Wind},
    source::{self, Placement, VerifiedFig},
};
use crate::props_lib::{
    self, ALBEDO_RES, AUX_RES, GpuPropMesh, HeroPbrAsset, NONE, P_GLB_MAPS, P_LEAF, P_TEX,
    PropLibrary, PropMaterial, PropVertex, SURFACE_TAG_FOLIAGE, SURFACE_TAG_WOOD,
    surface_tag_flags,
};
use anyhow::{Context, Result, ensure};
use eo_assets::material_extensions::MapKind;
use glam::Vec3;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

#[path = "draw_bricks.rs"]
mod brick;
pub use brick::BrickView;
use brick::{FrameInput, Resident, Site};

const HEADER: usize = 16;
const WOOD: u32 = 0x5c00_0000;
const BLADE: u32 = 0x5d00_0000;
pub(crate) const MESH: u32 = 0x2000_0000;
const SWEPT: u32 = 0x4000_0000;

#[derive(Clone, Debug)]
pub struct FigSelection {
    model: u32,
    yaw: Arc<AtomicU32>,
    site: Option<Arc<Site>>,
    original: u32,
}

impl FigSelection {
    pub fn model(&self) -> u32 {
        self.model
    }

    /// Called only after the original survey slot and tree ID have matched.
    pub fn at(&self, placement: &Placement) -> u32 {
        if Placement::selected(
            placement.tree_id,
            placement.row,
            placement.origin_m,
            placement.yaw,
            placement.scale,
        )
        .is_none()
        {
            if placement.tree_id == source::TREE_ID
                && let Some(binding) = &self.site
            {
                binding.bind(self, None);
            }
            return self.original;
        }
        if let Some(binding) = &self.site {
            binding.bind(self, Some(*placement));
        } else {
            self.yaw.store(placement.yaw.to_bits(), Ordering::Release);
        }
        self.model
    }
}

pub(crate) struct Draw {
    pub(crate) words: Vec<u32>,
    /// Packed blade instance to the original source order for trace identity.
    pub(crate) source_blades: Vec<u32>,
    pub(crate) visible_normals: bool,
    pub(crate) trace: bool,
    skeleton: Arc<Skeleton>,
    selection: FigSelection,
    bricks: Option<Arc<Resident>>,
}

pub(crate) struct Poses {
    offset: u64,
    selection: FigSelection,
    bricks: Option<Arc<Resident>>,
    skeleton: Arc<Skeleton>,
    palette: std::sync::Mutex<(Palette, Option<(f32, Wind)>, Option<(FrameInput, u64)>)>,
}

impl Draw {
    // Static leaf tracing has no pose or instance decoder. Reuse the
    // original close silhouette only for this admitted tree's RT pick.
    pub(crate) fn rest_proxy(&self, model: u32) -> u32 {
        if model == self.selection.model {
            self.selection.original
        } else {
            model
        }
    }

    pub(crate) fn poses(&self, start: u64) -> Poses {
        Poses {
            offset: start + HEADER as u64 * 4,
            selection: self.selection.clone(),
            skeleton: self.skeleton.clone(),
            palette: std::sync::Mutex::new((self.skeleton.bind_pose(), None, None)),
            bricks: self.bricks.clone(),
        }
    }
}

impl Poses {
    pub(crate) fn diagnostics(&self) -> serde_json::Value {
        let lock = self.palette.lock().expect("fig pose lock");
        let (p, last, _) = &*lock;
        let moving = p
            .current()
            .iter()
            .zip(p.previous())
            .filter(|(a, b)| a != b)
            .count();
        serde_json::json!({
            "admitted": true, "model": self.selection.model(), "joint_count": p.current().len(),
            "rig": p.rig_digest().map(|v| format!("{v:02x}")).concat(),
            "moving_joints": moving, "pose_bytes": std::mem::size_of_val(p.matrices()),
            "air_speed_m_s":last.map(|(_,w)|w.speed_m_s),
        })
    }
    pub(crate) fn update(
        &self,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        now: Wind,
        previous_time: Option<f32>,
    ) {
        self.advance(now, previous_time, |rows| {
            queue.write_buffer(buffer, self.offset, bytemuck::cast_slice(rows))
        });
    }
    fn advance(
        &self,
        now: Wind,
        previous_time: Option<f32>,
        upload: impl FnOnce(&[super::skeleton::Transform]),
    ) {
        let revision = self.selection.site.as_ref().map_or(0, |s| s.revision());
        let yaw = f32::from_bits(self.selection.yaw.load(Ordering::Acquire));
        if !yaw.is_finite() {
            return;
        }
        let mut lock = self.palette.lock().expect("fig pose lock");
        let (p, last, published) = &mut *lock;
        let input = FrameInput::new(revision, now, previous_time);
        if published.is_some_and(|(before, _)| before == input) {
            return;
        }
        if last.is_some_and(|(heading, _)| heading != yaw)
            || published.is_some_and(|(old, _)| old.revision != revision)
        {
            *p = self.skeleton.bind_pose();
            *last = None;
        }
        // Preserve the actual weather sample. Velocity validity comes from
        // the same camera and clock cut logic used by the other prop draws.
        let prior = last
            .map(|(_, wind)| wind)
            .filter(|w| Some(w.seconds) == previous_time);
        if let Err(error) = self.skeleton.update(p, yaw, now, prior) {
            static WARNING: std::sync::Once = std::sync::Once::new();
            WARNING.call_once(|| {
                eprintln!("fig wind history invalid, holding last good pose: {error:#}")
            });
            p.stop_motion();
            *last = None;
        } else {
            *last = Some((yaw, now));
        }
        upload(p.matrices());
        *published = if self.bricks.is_some() && last.is_some() {
            input.publish()
        } else {
            None
        };
    }
}

impl VerifiedFig {
    /// A stable part is one source medoid. Preserve the original blade ID
    /// even when a batch reorders instances for contiguous prototype runs.
    pub fn packed_leaves(&self, material: u32) -> Result<Packed> {
        let remap = [material];
        let parts = self
            .prototypes
            .iter()
            .enumerate()
            .map(|(i, &id)| Part {
                id: i as u32,
                source_id: id,
                material_remap: &remap,
            })
            .collect::<Vec<_>>();
        let weights = self
            .instances
            .iter()
            .map(|n| {
                [Influence {
                    joint: n.joint,
                    weight: 255,
                }]
            })
            .collect::<Vec<_>>();
        let nodes = self
            .instances
            .iter()
            .zip(&weights)
            .map(|(n, w)| Node {
                id: n.source_blade,
                part_id: n.prototype,
                local: n.local,
                influences: w,
            })
            .collect::<Vec<_>>();
        assembly::encode(&parts, &nodes, self.joints.len().try_into()?)
            .map_err(|e| anyhow::anyhow!("fig assembly rejected: {e:?}"))
    }
}

#[derive(Clone, Copy, Debug)]
struct Batch {
    width: u32,
    repeats: u32,
}

impl Batch {
    fn new(n: u32, columns: u32, corners: u32, cap: u32) -> Result<Self> {
        ensure!(
            n > 0 && n <= assembly::MAX_INSTANCES as u32 && columns > 0 && corners > 0 && cap > 0,
            "invalid fig topology or capacity"
        );
        let limit = i32::MAX as u64 / (crate::props::VIEWS * u64::from(cap));
        let width = (1..=n)
            .find(|&k| {
                n.is_multiple_of(k)
                    && u64::from(n / k) <= limit
                    && u64::from(k) * u64::from(columns) <= u64::from(u16::MAX)
            })
            .context("no exact blade batch fits the instance and template index limits")?;
        ensure!(
            n.checked_mul(corners).is_some(),
            "fig triangle counter overflow"
        );
        Ok(Self {
            width,
            repeats: n / width,
        })
    }
}

fn byte_srgb(v: f32) -> u8 {
    (255. * linear_srgb(v)).round() as u8
}

fn linear_srgb(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    }
}

type Layer = [Vec<u8>; 3];
fn maps(name: &str, mat: &eo_assets::CookedMaterial) -> Result<(Layer, HeroPbrAsset)> {
    let manifest: serde_json::Value = serde_json::from_str(source::MANIFEST)?;
    let pin: eo_assets::AssetRef = serde_json::from_value(manifest["files"][name].clone())?;
    let root = source::ROOT
        .root()
        .context("vegetation asset set unavailable")?;
    let path = root.join(&pin.url).canonicalize()?;
    let channel = |k, res| -> Result<Vec<u8>> {
        let m = mat
            .extension_maps
            .iter()
            .find(|m| m.kind == k)
            .context("missing fig PBR channel")?;
        Ok(props_lib::resample(
            m.width as usize,
            m.height as usize,
            &m.rgba,
            4,
            res,
        ))
    };
    Ok((
        [
            channel(MapKind::BaseColor, ALBEDO_RES)?,
            channel(MapKind::Normal, AUX_RES)?,
            channel(MapKind::MetallicRoughness, AUX_RES)?,
        ],
        HeroPbrAsset {
            label: format!("survey-fig-{name}"),
            path: path.to_str().context("invalid vegetation path")?.into(),
            sha256: pin.sha256,
            bytes: pin.bytes,
        },
    ))
}

/// Multiplier for a local role of the verified v1 fig, before material remapping.
/// Pass `None` for an unmapped surface. A registered prop already includes this
/// in its base multiplier. Later users of that record must use it only once.
pub fn v1_map_gain(mapped_role: Option<u32>) -> [f32; 4] {
    // Rachis and petiole COLOR_0 carry absolute pigment. Divide out the
    // calibrated scan's neutral sRGB [153, 149, 139] in linear light, leaving
    // its spatial variation intact. All other colors are relative tints.
    match mapped_role {
        Some(3 | 4) => [1. / 0.318_546_77, 1. / 0.300_543_8, 1. / 0.258_182_85, 1.],
        _ => [1.; 4],
    }
}

fn materials(base_layer: u32, first_hero: u32) -> [PropMaterial; 6] {
    std::array::from_fn(|i| {
        let leaf = i == 5;
        let slot = first_hero + u32::from(leaf) + 1;
        // Negative hero slots distinguish the opaque mapped fig surfaces
        // from the transmission parameters on traditional arbor materials.
        PropMaterial {
            base: v1_map_gain(Some(i as u32)),
            params: [1., 0., if leaf { 1. } else { 0.48 }, -(slot as f32)],
            layer: (base_layer + u32::from(leaf)) as i32,
            flags: P_TEX
                | P_GLB_MAPS
                | if leaf {
                    P_LEAF | surface_tag_flags(SURFACE_TAG_FOLIAGE)
                } else {
                    surface_tag_flags(SURFACE_TAG_WOOD)
                },
            ..PropMaterial::default()
        }
    })
}

struct Prepared {
    vertices: Vec<PropVertex>,
    indices: Vec<u32>,
    wood_indices: u32,
    batch: Batch,
    draw: Draw,
}

impl Prepared {
    fn make(
        f: &VerifiedFig,
        model: u32,
        original: u32,
        first_material: u32,
        cap: u32,
    ) -> Result<Self> {
        let skeleton = Arc::new(Skeleton::from_fig(f)?.prepare_exposure(f)?);
        let leaf_material = first_material
            .checked_add(5)
            .context("material slot overflow")?;
        let packed = f.packed_leaves(leaf_material)?;
        let wood = f.wood.model();
        let leaves = f.leaves.model();
        let prototypes = f.prototypes.len();
        ensure!(
            prototypes > 0
                && leaves.positions.len().is_multiple_of(prototypes)
                && leaves.indices.len().is_multiple_of(prototypes),
            "incomplete prototype table"
        );
        let width = leaves.positions.len() / prototypes;
        let corners = leaves.indices.len() / prototypes;
        let batch = Batch::new(
            packed.ids().len().try_into()?,
            width.try_into()?,
            corners.try_into()?,
            cap,
        )?;
        let topology = &leaves.indices[..corners];
        ensure!(
            topology.iter().all(|&v| (v as usize) < width)
                && leaves
                    .indices
                    .chunks_exact(corners)
                    .enumerate()
                    .all(|(part, ids)| ids
                        .iter()
                        .zip(topology)
                        .all(|(&v, &base)| v as usize == part * width + base as usize)),
            "nonuniform prototype index layout"
        );
        ensure!(
            wood.positions.len() < 1 << 24 && wood.positions.len() == f.wood_joints.len(),
            "wood ownership mismatch"
        );
        let n = packed.ids().len();
        ensure!(
            packed.attachment_words().len() == n
                && packed
                    .attachment_words()
                    .iter()
                    .all(|&v| v >> 24 == 1 && (v & 0xffffff) < f.joints.len() as u32),
            "this blade draw requires one joint per instance"
        );
        let mut words = vec![0; HEADER];
        let palette = skeleton.bind_pose();
        words.extend_from_slice(bytemuck::cast_slice::<_, u32>(palette.matrices()));
        let wood_start = words.len();
        let mut ids = vec![NONE; wood.positions.len()];
        for p in &wood.parts {
            let range = p.first_index as usize..(p.first_index + p.index_count) as usize;
            ensure!(p.material < 5, "unknown wood role");
            for &v in &wood.indices[range] {
                let id = &mut ids[v as usize];
                ensure!(
                    *id == NONE || *id == p.material,
                    "wood vertex crosses material boundaries"
                );
                *id = p.material;
            }
        }
        let mut vertices = Vec::with_capacity(ids.len() + batch.width as usize * width);
        for (i, role) in ids.into_iter().enumerate() {
            let owner = f.wood_joints[i];
            ensure!(
                role != NONE && (owner as usize) < f.joints.len(),
                "orphaned wood vertex {i}"
            );
            // Wood UVs wrap across signed tile boundaries. Preserve the
            // original coordinates until sampling with the repeat sampler.
            words.push(u32::from(owner));
            words.extend(wood.uv0[i].map(f32::to_bits));
            words.extend(f.wood_streams.normals[i].map(f32::to_bits));
            words.extend(f.wood_streams.colors[i].map(f32::to_bits));
            words.extend(f.wood_streams.tangents[i].map(f32::to_bits));
            let [r, g, b] = f.wood_streams.colors[i].map(byte_srgb);
            vertices.push(PropVertex {
                pos: wood.positions[i],
                normal: wood.normals[i].to_le_bytes().map(|v| v as i8),
                uv: wood.uv0[i].map(|v| (v.rem_euclid(1.) * 65535.).round() as u16),
                color: [r, g, b, 255],
                material: first_material + role,
                pad: WOOD | i as u32,
            });
        }
        let prototype_start = words.len();
        for (i, p) in leaves.positions.iter().enumerate() {
            words.extend(p.map(f32::to_bits));
            words.extend(f.leaf_streams.normals[i].map(f32::to_bits));
            words.extend(leaves.uv0[i].map(f32::to_bits));
            words.extend(f.leaf_streams.colors[i].map(f32::to_bits));
            words.extend(f.leaf_streams.tangents[i].map(f32::to_bits));
        }
        let transforms = words.len();
        words.extend_from_slice(bytemuck::cast_slice::<_, u32>(
            packed.packed_transforms_cm(),
        ));
        let attachments = words.len();
        words.extend_from_slice(packed.attachment_words());
        let part_start = words.len();
        for b in packed.batches() {
            ensure!(
                b.material_remap == [leaf_material] && (b.part_id as usize) < prototypes,
                "invalid part or material"
            );
            words.extend(std::iter::repeat_n(b.part_id, b.instances.len()));
        }
        ensure!(words.len() == part_start + n, "incomplete blade batch");
        words[..HEADER].copy_from_slice(&[
            batch.width,
            batch.repeats,
            width as u32,
            n as u32,
            prototypes as u32,
            f.joints.len() as u32,
            HEADER as u32,
            wood_start.try_into()?,
            prototype_start.try_into()?,
            transforms.try_into()?,
            attachments.try_into()?,
            part_start.try_into()?,
            leaf_material,
            wood.positions.len() as u32,
            1,
            model,
        ]);
        // The trailer locates the assembly after any optional plant pages.
        words.push(u32::try_from(words.len() + 1)?);
        let mut indices = wood.indices.clone();
        let wood_indices = indices.len().try_into()?;
        for b in 0..batch.width {
            let base = u32::try_from(vertices.len())?;
            for i in 0..width as u32 {
                vertices.push(PropVertex {
                    material: leaf_material,
                    pad: BLADE | (b * width as u32 + i),
                    ..PropVertex::default()
                });
            }
            indices.extend(topology.iter().map(|&i| base + i));
        }
        let selection = FigSelection {
            model,
            original,
            yaw: Arc::new(AtomicU32::new(f32::NAN.to_bits())),
            site: None,
        };
        Ok(Self {
            vertices,
            indices,
            wood_indices,
            batch,
            draw: Draw {
                words,
                source_blades: packed.ids().to_vec(),
                visible_normals: false,
                trace: false,
                skeleton,
                selection,
                bricks: None,
            },
        })
    }
}

impl PropLibrary {
    /// Whether the optional cut has a verified source. Selection still
    /// requires a settled live instance, valid pose and complete pages.
    pub fn fig_bricks_active(&self) -> bool {
        self.fig.as_ref().is_some_and(|f| f.bricks.is_some())
    }

    /// Choose pipelines before GPU upload. Failed or ordinary admissions
    /// retain the survey representation regardless of the requested flags.
    pub fn configure_fig_bricks(&mut self, visible_normals: bool, trace: bool) {
        if let Some(fig) = self.fig.as_mut().filter(|f| f.bricks.is_some()) {
            fig.visible_normals = visible_normals;
            fig.trace = trace;
        }
    }

    /// Commit only after validation, leaving the active model and all
    /// survey indices untouched when the source or device is unsuitable.
    pub fn admit_fig(
        &mut self,
        source: &VerifiedFig,
        limits: &wgpu::Limits,
        visible_cap: u32,
    ) -> Result<FigSelection> {
        self.admit_fig_with_bricks(source, limits, visible_cap, false)
    }

    /// Build one optional brick source on explicit demand. A failed brick
    /// cook retains the unmodified regular assembly and all fallback levels.
    pub fn admit_fig_with_bricks(
        &mut self,
        source: &VerifiedFig,
        limits: &wgpu::Limits,
        visible_cap: u32,
        enable_bricks: bool,
    ) -> Result<FigSelection> {
        ensure!(
            self.fig.is_none(),
            "only one surveyed fig admission is supported"
        );
        let slot = eo_props::survey_models::index(source::SURVEY_ROW)
            .context("selected survey row was not cooked")?;
        let original = crate::props_lib2::SURVEY_BASE + u32::try_from(slot)?;
        let donor = self
            .models
            .get(original as usize)
            .context("no matching surveyed model")?;
        ensure!(
            donor.meshes[..3]
                .iter()
                .all(|&m| (m as usize) < self.meshes.len())
                && donor.radius.is_finite()
                && donor.radius > 0.,
            "incomplete survey fallback"
        );
        ensure!(self.meshes.len() < 4096, "fig exceeds mesh index limit");
        ensure!(
            self.layers.len() + 2 <= limits.max_texture_array_layers as usize
                && self.hero_pbr.len() + 2 <= limits.max_texture_array_layers as usize,
            "fig PBR layers outside device limits"
        );
        let mut prepared = Prepared::make(
            source,
            self.models.len().try_into()?,
            original,
            self.materials.len().try_into()?,
            visible_cap,
        )?;
        let max = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        for (name, bytes) in [
            (
                "vertices",
                (self.vertices.len() + prepared.vertices.len()) * std::mem::size_of::<PropVertex>(),
            ),
            ("indices", (self.indices.len() + prepared.indices.len()) * 4),
            (
                "payload",
                (prepared.draw.words.len() + crate::props::LAMP_CAPACITY as usize) * 4,
            ),
            (
                "materials",
                (self.materials.len() + 6) * std::mem::size_of::<PropMaterial>(),
            ),
        ] {
            ensure!(
                bytes as u64 <= max,
                "fig {name} need {bytes} B, device limit {max} B"
            );
        }
        let shape = prepared.draw.skeleton.swept()[0].context("empty fig skeleton")?;
        let mesh = GpuPropMesh {
            first: self.indices.len().try_into()?,
            count: prepared.wood_indices,
            cut_first: (self.indices.len() + prepared.wood_indices as usize).try_into()?,
            cut_count: u32::try_from(prepared.indices.len())? - prepared.wood_indices,
            base_vertex: self.vertices.len().try_into()?,
            pad: MESH | prepared.batch.repeats,
            ..GpuPropMesh::default()
        };
        let wood = maps("wood", &source.wood.model().materials[0])?;
        let leaf = maps("leaves", &source.leaves.model().materials[0])?;
        let materials = materials(self.layers.len() as u32, self.hero_pbr.len() as u32);
        if enable_bricks {
            let mut lod = donor.lod;
            lod[2] = crate::props_lib2::survey_models::CLOSE_EDGE_M;
            let first = u32::try_from(self.materials.len())?;
            match Resident::cook(source, first, limits, shape, lod, donor.cast[2] != 0) {
                Ok(data) => {
                    prepared.draw.selection.site = Some(Arc::new(Site::default()));
                    prepared.draw.bricks = Some(Arc::new(data));
                }
                Err(error) => eprintln!(
                    "fig {} brick admission unavailable, retaining normal assembly and donor ({error:#})",
                    source::TREE_ID
                ),
            }
        }
        // Include occupied cell corners in the cull radius, independently
        // of the unchanged donor distance and terminal impostor thresholds.
        let shape = prepared.draw.bricks.as_ref().map_or(shape, |b| b.swept);
        let farthest = Vec3::from_array([0, 1, 2].map(|a| {
            (shape.min[a] - donor.center[a])
                .abs()
                .max((shape.max[a] - donor.center[a]).abs())
        }))
        .length();
        // A separate radius correction affects frustum and depth rejection
        // only. Distance, fade, impostor and shadow gates keep the donor sphere.
        let extra = ((farthest - donor.radius).max(0.) * 1000.).ceil();
        ensure!(
            extra.is_finite() && extra < 65536. && donor.cast[1] & 0x40ffff00 == 0,
            "unrepresentable swept envelope"
        );
        let handle = prepared.draw.selection.clone();
        let at = crate::photoreal_trees::nursery::insert_meshes(self, vec![mesh]);
        let mut model = self.models[original as usize];
        model.meshes[3] = at;
        model.lod[2] = crate::props_lib2::survey_models::CLOSE_EDGE_M;
        model.cast[1] |= SWEPT | ((extra as u32) << 8);
        self.models.push(model);
        self.materials.extend(materials);
        self.layers.extend([wood.0, leaf.0]);
        self.hero_pbr.extend([wood.1, leaf.1]);
        self.vertices.extend(prepared.vertices);
        self.indices.extend(prepared.indices);
        self.sources.push(format!("fig assembly {} close model {}, {} bones, {} parts, {} blades, {}B payload, {} wood triangles, {} leaf triangles, RT leaf rest-pose donor proxy {}",source::TREE_ID,
            handle.model,source.joints.len(),source.prototypes.len(),source.instances.len(),
            prepared.draw.words.len()*4,mesh.count/3,mesh.cut_count/3*prepared.batch.repeats, original));
        self.fig = Some(prepared.draw);
        Ok(handle)
    }
}

#[cfg(test)]
#[path = "draw_gpu.rs"]
mod gpu;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v1_bark_gain_preserves_other_roles_and_layer_mapping() {
        assert_eq!(v1_map_gain(None), [1.; 4]);
        assert_eq!(v1_map_gain(Some(u32::MAX)), [1.; 4]);
        for (layer, hero) in [(0, 0), (17, 11)] {
            for (role, m) in materials(layer, hero).iter().enumerate() {
                let leaf = role == 5;
                let flags = P_TEX
                    | P_GLB_MAPS
                    | if leaf {
                        P_LEAF | surface_tag_flags(SURFACE_TAG_FOLIAGE)
                    } else {
                        surface_tag_flags(SURFACE_TAG_WOOD)
                    };
                let original = PropMaterial {
                    base: [1.; 4],
                    params: [
                        1.,
                        0.,
                        if leaf { 1. } else { 0.48 },
                        -((hero + u32::from(leaf) + 1) as f32),
                    ],
                    layer: (layer + u32::from(leaf)) as i32,
                    flags,
                    ..PropMaterial::default()
                };
                if matches!(role, 3 | 4) {
                    let neutral =
                        [153., 149., 139.].map(|v: f32| ((v / 255. + 0.055) / 1.055).powf(2.4));
                    for (k, reference) in neutral.into_iter().enumerate() {
                        assert!((m.base[k] * reference - 1.).abs() < 1e-6);
                    }
                    assert_eq!(m.base[3], 1.);
                    let channels = PropMaterial {
                        base: [1.; 4],
                        ..*m
                    };
                    assert_eq!(bytemuck::bytes_of(&channels), bytemuck::bytes_of(&original));
                } else {
                    assert_eq!(bytemuck::bytes_of(m), bytemuck::bytes_of(&original));
                }
            }
        }
    }

    #[test]
    fn v1_stems_keep_bark_detail_and_tip_pigment_across_mips() {
        // Two measured v1 samples. RGBs are linear, from the decoded 4096x8192
        // source and the 4x4 BC7 tail. Preserve the authored low blue values.
        let mats = materials(17, 11);
        for (role, pigment, samples) in [
            (
                3usize,
                [0.03713174, 0.04225992, 0.02622684],
                [
                    (
                        [0.30861104, 0.2909494, 0.24572161],
                        [0.03597357, 0.04091084, 0.02496099],
                    ),
                    (
                        [0.32315519, 0.30500104, 0.26226858],
                        [0.03766893, 0.04288666, 0.02664188],
                    ),
                ],
            ),
            (
                4usize,
                [0.0415552, 0.04838005, 0.02811766],
                [
                    (
                        [0.25668585, 0.24085414, 0.20736402],
                        [0.0334853, 0.03877151, 0.02258318],
                    ),
                    (
                        [0.3232492, 0.30509203, 0.26235214],
                        [0.04216865, 0.04911221, 0.02857172],
                    ),
                ],
            ),
        ] {
            for (texture, expected) in samples {
                for i in 0..3 {
                    let albedo = pigment[i] * mats[role].base[i] * texture[i];
                    assert!((albedo - expected[i]).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn batch_preserves_nonzero_base_instances_and_exact_tail() -> Result<()> {
        for (n, columns, corners) in [(1, 1, 3), (87, 7, 9), (65535, 17, 60), (26061, 17, 60)] {
            let cap = crate::props::INSTANCE_CAPACITY;
            let b = Batch::new(n, columns, corners, cap)?;
            assert_eq!(b.width * b.repeats, n);
            for ii in [0, 19, cap, cap * 6 - 1] {
                for group in [0, b.repeats - 1] {
                    let raw = ii * b.repeats + group;
                    assert!(raw <= i32::MAX as u32);
                    assert_eq!(raw / b.repeats, ii);
                    assert_eq!(raw % b.repeats, group);
                    assert!((raw % b.repeats) * b.width + b.width <= n);
                }
            }
        }
        assert!(Batch::new(5, 17, 60, u32::MAX).is_err());
        assert!(Batch::new(0, 17, 60, 1).is_err());
        assert!(Batch::new(65521, 17, 60, 131072).is_err());
        Ok(())
    }
}

// The shared lamp prefix remains writable by the signal update; only the
// indexed assembly uses the immutable source and pose records following it.
pub(crate) fn lamp_buffer(device: &wgpu::Device, fig: &[u32]) -> anyhow::Result<wgpu::Buffer> {
    let prefix = crate::props::LAMP_CAPACITY as usize * 4;
    let extension = bytemuck::cast_slice::<u32, u8>(fig);
    let size = (prefix + extension.len()) as u64;
    let limits = device.limits();
    anyhow::ensure!(
        size <= limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size)),
        "prop lamp and vegetation payload exceeds device limits"
    );
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("prop-lamps"),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: !fig.is_empty(),
    });
    if !fig.is_empty() {
        {
            let mut target = buffer
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| anyhow::anyhow!("map fig data: {e}"))?;
            target.slice(..prefix).fill(0);
            target.slice(prefix..).copy_from_slice(extension);
        }
        buffer.unmap();
    }
    Ok(buffer)
}

pub(crate) fn shader() -> &'static str {
    r#"
@group(2) @binding(3) var<storage, read> pr_lamps: array<u32>;

struct PrPageVertex {
    pos: vec3f,
    normal: vec4f,
    uv: vec2f,
    color: vec4f,
    material: u32,
    sway: f32,
}

"#
}
