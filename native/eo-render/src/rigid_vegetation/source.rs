//! Checked survey-tree pilot payload. Static source geometry and animated
//! instances stay separate. No geometry is claimed until every input is valid.

use super::{
    RigidSource,
    motion::{self, Bounds, Joint},
};
use crate::authored::{GpuMaterial, MaterialTable};
use anyhow::{Context, Result, ensure};
use eo_assets::{AssetRef, CookedMaterial, glb, material_extensions::MapKind};
use glam::{DMat3, DVec3, Vec2, Vec3};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

pub const TREE_ID: u32 = 190157;
pub const SURVEY_ROW: usize = 3;
pub(crate) const ROOT: eo_data::external::Set = eo_data::external::Set {
    env: "EO_VEGETATION_ROOT",
    dir: "vegetation",
};
pub(crate) const MANIFEST: &str = include_str!("../../../assets/fig-manifest.json");
const JOINTS: usize = 637;
const SHOOTS: usize = 97;
const PROTOTYPES: usize = 2964;
const LEAVES: usize = 26061;
const WOOD_VERTICES: usize = 169910;
const BLADE_VERTICES: usize = 17;
const BLADE_INDICES: usize = 60;
const RIG_BYTES: usize = 32 + JOINTS * 32 + PROTOTYPES * 4 + LEAVES * 112 + WOOD_VERTICES * 2;
const ROLES: [&str; 6] = [
    "Trunk:wood",
    "Branch:wood",
    "Twig:wood",
    "Rachis:wood",
    "Petiole:wood",
    "Blade:planting",
];

/// Fields omitted by the geometry cook. The core PBR UVs stay in model.uv0.
pub struct SourceStreams {
    pub uv1: Vec<[f32; 2]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub tangents: Vec<[f32; 4]>,
}

#[derive(Clone, Copy, Debug)]
pub struct LeafInstance {
    pub prototype: u32,
    pub source_blade: u32,
    pub joint: u32,
    /// Tree-local, column-vector affine matrix stored as three rows in metres.
    pub local: [[f64; 4]; 3],
}

pub struct VerifiedFig {
    pub rig_digest: [u8; 32],
    /// Checked geometry measurements for the optional native load analysis.
    pub(crate) rig_metadata: Vec<u8>,
    pub wood: RigidSource,
    pub leaves: RigidSource,
    pub wood_streams: SourceStreams,
    pub leaf_streams: SourceStreams,
    pub joints: Vec<Joint>,
    pub prototypes: Vec<u32>,
    pub instances: Vec<LeafInstance>,
    pub wood_joints: Vec<u16>,
    pub bounds: Vec<Option<Bounds>>,
}

/// The settled tree, in the same east/up/south frame as the survey placement.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub tree_id: u32,
    pub row: usize,
    pub origin_m: [f64; 3],
    pub yaw: f32,
    pub scale: [f32; 3],
}

impl Placement {
    /// Use the authoritative survey ID and resolved collection row. A matching
    /// botanical form or original, unsettled street position is insufficient.
    pub fn selected(
        tree_id: u32,
        row: usize,
        origin_m: [f64; 3],
        yaw: f32,
        scale: [f32; 3],
    ) -> Option<Self> {
        (tree_id == TREE_ID
            && row == SURVEY_ROW
            && origin_m
                .iter()
                .all(|x| x.is_finite() && (*x as f32).is_finite())
            && yaw.is_finite()
            && scale.iter().all(|x| x.is_finite() && *x > 0.))
        .then_some(Self {
            tree_id,
            row,
            origin_m,
            yaw,
            scale,
        })
    }
    pub fn world(&self, point: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = std::array::from_fn(|i| point[i] * f64::from(self.scale[i]));
        let (s, c) = f64::from(self.yaw).sin_cos();
        [
            self.origin_m[0] + x * c + z * s,
            self.origin_m[1] + y,
            self.origin_m[2] - x * s + z * c,
        ]
    }
}

struct FilePin {
    pin: AssetRef,
    data: Vec<u8>,
}

fn checked(root: &Path, pin: AssetRef, cap: u64) -> Result<FilePin> {
    ensure!((1..=cap).contains(&pin.bytes), "unsupported source size");
    let file = File::open(root.join(&pin.url)).with_context(|| format!("opening {}", pin.url))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() == pin.bytes,
        "stale source length"
    );
    let mut data = Vec::with_capacity(usize::try_from(pin.bytes)?);
    file.take(pin.bytes.checked_add(1).context("source size overflow")?)
        .read_to_end(&mut data)?;
    glb::verify_bytes(&data, &pin)?;
    Ok(FilePin { pin, data })
}

fn palette(m: &CookedMaterial, role: usize) -> Result<()> {
    let blade = role == 5;
    ensure!(
        m.name == format!("Ficus_microcarpa.{}", ROLES[role])
            && m.alpha_mode == glb::AlphaMode::Opaque
            && m.double_sided == (role >= 3)
            && m.base_color == [1.; 4]
            && m.metallic == 0.
            && m.roughness == 1.
            && m.emissive == [0.; 3]
            && m.emissive_strength.is_finite()
            && m.alpha_cutoff.is_finite()
            && m.extensions == Default::default(),
        "unexpected material palette in role {role}"
    );
    ensure!(m.extension_maps.len() == 4, "incomplete material maps");
    for kind in [
        MapKind::BaseColor,
        MapKind::Normal,
        MapKind::MetallicRoughness,
        MapKind::Occlusion,
    ] {
        let map = m
            .extension_maps
            .iter()
            .find(|a| a.kind == kind)
            .context("missing PBR channel")?;
        let expected = if !blade && kind == MapKind::Normal {
            0.48
        } else {
            1.
        };
        ensure!(
            map.uv_set == 0
                && map.width >= 4096
                && map.height >= 4096
                && map.width <= 8192
                && map.height <= 8192
                && map.wrap == [0, 0]
                && map.scale == [1.; 2]
                && map.offset == [0.; 2]
                && map.rotation == 0.
                && map.normal_scale == expected
                && map.rgba.len() as u64 == u64::from(map.width) * u64::from(map.height) * 4,
            "invalid material channel for {role}, {kind:?}"
        );
    }
    Ok(())
}

fn checked_mesh(file: FilePin, first_role: usize) -> Result<(RigidSource, SourceStreams)> {
    // FilePin is verified before decoding. Vertex ownership and prototype ranges refer to
    // the authored topology, so use the colour-preserving cook even with edge bevel on.
    let ranges = super::source_ranges(&file.data)?;
    let (model, colors) = glb::cook_glb_with_colors_and_maps(&file.data)
        .with_context(|| format!("cooking {}", file.pin.url))?;
    super::validate(&model, &ranges)?;
    let mut src = RigidSource { model, ranges };
    let model = src.model();
    let n = model.positions.len();
    let blade = first_role == 5;
    let parts = if blade { 1 } else { 5 };
    let expected = if blade {
        (PROTOTYPES * BLADE_VERTICES, PROTOTYPES * BLADE_INDICES)
    } else {
        (WOOD_VERTICES, 357648)
    };
    ensure!(
        (n, model.indices.len()) == expected
            && model.uv0.len() == n
            && model.materials.len() == parts
            && model.parts.len() == parts,
        "incorrect mesh ranges"
    );
    for (i, p) in model.parts.iter().enumerate() {
        ensure!(
            p.material as usize == i,
            "material remap before registration"
        );
        palette(&model.materials[i], first_role + i)?;
    }
    let glb = gltf::binary::Glb::from_slice(&file.data)?;
    let bin = glb.bin.context("missing embedded mesh")?;
    let doc = gltf::Gltf::from_slice(&glb.json)?.document;
    let mut streams = SourceStreams {
        uv1: Vec::with_capacity(n),
        normals: Vec::with_capacity(n),
        colors,
        tangents: Vec::with_capacity(n),
    };
    let mut vertex = 0;
    for p in doc.meshes().next().context("missing mesh")?.primitives() {
        let r = p.reader(|b| (b.index() == 0).then_some(&bin[..]));
        let count = p
            .get(&gltf::Semantic::Positions)
            .context("absent positions")?
            .count();
        let mut uv = r
            .read_tex_coords(1)
            .context("missing atlas UV1")?
            .into_f32();
        let mut rgb = r.read_colors(0).context("missing colour")?.into_rgba_f32();
        let mut normals = r.read_normals().context("missing normal")?;
        let mut tangents = r.read_tangents().context("missing tangent")?;
        ensure!(
            uv.len() == count
                && rgb.len() == count
                && normals.len() == count
                && tangents.len() == count,
            "per-vertex stream mismatch"
        );
        for _ in 0..count {
            let uv1 = uv.next().context("UV1 exhausted")?;
            let rgba = rgb.next().context("colour exhausted")?;
            let normal = Vec3::from(normals.next().context("normal exhausted")?);
            let t = tangents.next().context("tangent exhausted")?;
            let tangent = Vec3::new(t[0], t[1], t[2]);
            ensure!(
                uv1.iter().all(|x| x.is_finite())
                    && rgba.iter().all(|x| (0.0..=1.0).contains(x))
                    && rgba[3] == 1.
                    && normal.is_normalized()
                    && tangent.is_normalized()
                    && normal.dot(tangent).abs() < 0.001
                    && t[3].abs() == 1.,
                "invalid surface frame or colour at vertex {vertex}"
            );
            streams.uv1.push(uv1);
            streams.normals.push(normal.to_array());
            ensure!(
                streams.colors[vertex] == [rgba[0], rgba[1], rgba[2]],
                "cooked colours differ from source at vertex {vertex}"
            );
            streams.tangents.push(t);
            vertex += 1;
        }
    }
    ensure!(vertex == n, "stream count drift");
    for tri in model.indices.chunks_exact(3) {
        let [a, b, c]: [Vec2; 3] = std::array::from_fn(|j| model.uv0[tri[j] as usize].into());
        let signed = (b - a).perp_dot(c - a);
        ensure!(
            signed.is_finite() && signed != 0.,
            "degenerate material UVs"
        );
    }
    if blade {
        verify_winding(&model.indices)?;
    }
    // The articulated palette uses the authored tangent frames. Keep the
    // same surface directions in compact geometry, including under edge bevel.
    for (packed, &normal) in src.model.normals.iter_mut().zip(&streams.normals) {
        *packed = authored_frame_normal(*packed, normal);
    }
    Ok((src, streams))
}

fn authored_frame_normal(cooked: u32, normal: [f32; 3]) -> u32 {
    (cooked & 0xff00_0000) | glb::pack_normal(Vec3::from(normal))
}

fn verify_winding(indices: &[u32]) -> Result<()> {
    const TEMPLATE: [u32; BLADE_INDICES] = [
        0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2, 2, 5, 6, 2, 6, 3, 4, 7, 8, 4, 8, 5, 5, 8, 9, 5, 9, 6,
        7, 10, 11, 7, 11, 8, 8, 11, 12, 8, 12, 9, 10, 13, 14, 10, 14, 11, 11, 14, 15, 11, 15, 12,
        13, 16, 14, 14, 16, 15,
    ];
    ensure!(
        !indices.is_empty() && indices.len().is_multiple_of(BLADE_INDICES),
        "truncated prototype"
    );
    for (i, row) in indices.chunks_exact(BLADE_INDICES).enumerate() {
        let start = u32::try_from(i.checked_mul(BLADE_VERTICES).context("vertex overflow")?)?;
        ensure!(
            row.iter()
                .zip(TEMPLATE)
                .all(|(&actual, k)| actual.checked_sub(start) == Some(k)),
            "incorrect prototype winding or address in blade {i}"
        );
    }
    Ok(())
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (value, rest) = self.0.split_at_checked(N).context("truncated rigid data")?;
        self.0 = rest;
        Ok(value.try_into()?)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn f64(&mut self) -> Result<f64> {
        let x = f64::from_le_bytes(self.array()?);
        ensure!((x as f32).is_finite(), "invalid rigid transform");
        Ok(x)
    }
}

fn orient(local: &[[f64; 4]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&local.map(|r| [r[0], r[1], r[2]])).transpose()
}

fn include(joint: &mut Joint, xyz: [f32; 3]) -> Result<()> {
    ensure!(
        xyz.iter().all(|x| x.is_finite()),
        "non-finite joint geometry"
    );
    let b = joint.geometry.get_or_insert(Bounds { min: xyz, max: xyz });
    for (k, x) in xyz.into_iter().enumerate() {
        b.min[k] = b.min[k].min(x);
        b.max[k] = b.max[k].max(x);
    }
    Ok(())
}

fn read_joints(reader: &mut Reader<'_>) -> Result<Vec<Joint>> {
    let mut joints = Vec::with_capacity(JOINTS);
    for i in 0..JOINTS {
        let parent = i32::from_le_bytes(reader.array()?);
        ensure!(
            (i == 0 && parent == -1) || (parent >= 0 && (parent as usize) < i),
            "invalid joint ordering"
        );
        let pivot = [reader.f64()?, reader.f64()?, reader.f64()?].map(|v| v as f32);
        let angle_limit_rad = f32::from_le_bytes(reader.array()?);
        joints.push(Joint {
            parent: usize::try_from(parent).ok(),
            pivot,
            angle_limit_rad,
            geometry: None,
        });
    }
    let mut has_child = [false; JOINTS];
    for p in joints.iter().filter_map(|j| j.parent) {
        has_child[p] = true;
    }
    for (i, j) in joints.iter().enumerate() {
        let limit: f32 = if i == 0 || j.pivot[1] < 1.9 {
            0.
        } else if has_child[i] {
            0.8
        } else {
            4.
        };
        ensure!(
            j.angle_limit_rad.is_finite()
                && j.angle_limit_rad >= 0.
                && (j.angle_limit_rad - limit.to_radians()).abs() <= f32::EPSILON * limit,
            "invalid motion range for joint {i}"
        );
    }
    Ok(joints)
}

fn read_placement(reader: &mut Reader<'_>, expected: usize) -> Result<LeafInstance> {
    let prototype = reader.u32()?;
    let source_blade = reader.u32()?;
    let joint = reader.u32()?;
    ensure!(
        reader.u32()? == 0
            && (prototype as usize) < PROTOTYPES
            && source_blade as usize == expected
            && (SHOOTS..JOINTS).contains(&(joint as usize)),
        "invalid leaf placement"
    );
    let mut local = [[0.; 4]; 3];
    for x in local.iter_mut().flatten() {
        *x = reader.f64()?;
    }
    let determinant = orient(&local).determinant();
    ensure!(
        determinant.is_finite() && determinant > 0.,
        "mirrored or singular blade"
    );
    Ok(LeafInstance {
        prototype,
        source_blade,
        joint,
        local,
    })
}

fn header(data: &[u8]) -> Result<Reader<'_>> {
    ensure!(data.len() == RIG_BYTES, "unexpected rigid payload length");
    let mut reader = Reader(data);
    ensure!(
        &reader.array::<8>()? == b"EOFIG001",
        "unsupported rigid source"
    );
    for expected in [1, WOOD_VERTICES, JOINTS, PROTOTYPES, LEAVES, 0] {
        ensure!(
            reader.u32()? as usize == expected,
            "unexpected rigid header"
        );
    }
    Ok(reader)
}

impl VerifiedFig {
    /// A missing set is optional. Missing individual files, bad pins and
    /// malformed sources are errors, so the caller can retain the surveyed tree.
    pub fn load() -> Result<Option<Self>> {
        let Some(path) = ROOT.root() else {
            return Ok(None);
        };
        Self::load_from(&path)
    }

    fn load_from(root: &Path) -> Result<Option<Self>> {
        // The configured path can resolve before the optional set is installed.
        // Preserve errors from a dangling directory link and every incomplete set.
        match std::fs::symlink_metadata(root.components().as_path()) {
            Ok(_) => Self::read(root).map(Some),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err).context("checking the optional vegetation root"),
        }
    }

    pub fn read(root: &Path) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_str(MANIFEST)?;
        ensure!(
            config["version"] == 1
                && config["species"] == "Ficus microcarpa"
                && config["row"] == SURVEY_ROW,
            "wrong survey source"
        );
        let file = |key: &str, filename: &str, cap: u64| -> Result<FilePin> {
            let pin: AssetRef = serde_json::from_value(config["files"][key].clone())?;
            ensure!(
                pin.url == format!("ficus-microcarpa/v1/{filename}"),
                "invalid source path"
            );
            checked(root, pin, cap)
        };
        // Hash every input before either model is decoded, including copies of
        // the provenance and group ranges used to reproduce this source.
        let wood_file = file("wood", "wood.glb", 128 << 20)?;
        let leaf_file = file("leaves", "leaves.glb", 32 << 20)?;
        let rigid = file("rigid", "rigid.bin", RIG_BYTES as u64)?;
        let rig_metadata = file("rig", "rig.json", 32 << 20)?.data;
        {
            let rig: serde_json::Value = serde_json::from_slice(&rig_metadata)?;
            ensure!(
                ["version", "row", "species", "source_hash"]
                    .into_iter()
                    .all(|key| rig[key] == config[key])
                    && rig["joints"].as_array().map(Vec::len) == Some(JOINTS),
                "rig metadata does not identify the verified survey source"
            );
            let provenance = file("provenance", "provenance.json", 32 << 20)?;
            let _: serde_json::Value = serde_json::from_slice(&provenance.data)?;
        }
        let mut reader = header(&rigid.data)?;
        let mut joints = read_joints(&mut reader)?;
        let mut seen = vec![false; LEAVES];
        let mut prototypes = Vec::with_capacity(PROTOTYPES);
        for _ in 0..PROTOTYPES {
            let id = reader.u32()?;
            ensure!(
                (id as usize) < LEAVES && !seen[id as usize],
                "invalid or duplicate medoid"
            );
            seen[id as usize] = true;
            prototypes.push(id);
        }
        let instances = (0..LEAVES)
            .map(|i| read_placement(&mut reader, i))
            .collect::<Result<Vec<_>>>()?;
        for (i, &id) in prototypes.iter().enumerate() {
            ensure!(
                instances[id as usize].prototype as usize == i,
                "inconsistent medoid assignment"
            );
        }
        let mut wood_joints = Vec::with_capacity(WOOD_VERTICES);
        for i in 0..WOOD_VERTICES {
            let j = u16::from_le_bytes(reader.array()?);
            let valid = match i {
                0..72 => 0..5,
                72..1238 => 4..SHOOTS,
                _ => SHOOTS..JOINTS,
            };
            ensure!(valid.contains(&(j as usize)), "invalid wood binding");
            wood_joints.push(j);
        }
        ensure!(reader.0.is_empty(), "trailing rigid data");
        let (wood, wood_streams) = checked_mesh(wood_file, 0)?;
        let (leaves, leaf_streams) = checked_mesh(leaf_file, 5)?;
        for (&j, &p) in wood_joints.iter().zip(&wood.model().positions) {
            include(&mut joints[j as usize], p)?;
        }
        for leaf in &instances {
            let first = leaf.prototype as usize * BLADE_VERTICES;
            let basis = orient(&leaf.local);
            let origin = DVec3::from(leaf.local.map(|r| r[3]));
            for &p in &leaves.model().positions[first..first + BLADE_VERTICES] {
                let q = basis * Vec3::from(p).as_dvec3() + origin;
                include(&mut joints[leaf.joint as usize], q.as_vec3().to_array())?;
            }
        }
        let bounds = motion::subtree_bounds(&joints, 0.)?;
        ensure!(bounds.iter().all(Option::is_some), "unattached joint");
        Ok(Self {
            rig_digest: Sha256::digest(&rigid.data).into(),
            rig_metadata,
            wood,
            leaves,
            wood_streams,
            leaf_streams,
            joints,
            prototypes,
            instances,
            wood_joints,
            bounds,
        })
    }

    /// Return local role → scene material slots. The static and posed geometry
    /// must both refer to these slots when registering the corresponding draws.
    pub fn register(&self, table: &mut MaterialTable) -> Result<[u32; 6]> {
        ensure!(
            table.gltf_materials && !table.gltf_factors_only,
            "glTF maps are disabled"
        );
        for source in [&self.wood, &self.leaves] {
            table.register_gltf_uvs(source.model())?;
        }
        let mut slots = [0u32; 6];
        for (slot, m) in slots.iter_mut().zip(
            self.wood
                .model()
                .materials
                .iter()
                .chain(&self.leaves.model().materials),
        ) {
            let gpu = GpuMaterial {
                base: m.base_color,
                emissive: [0.; 4],
                params: [m.roughness, m.metallic, 0., 0.],
                layer: -1,
                flags: 0,
                rough_flatten: 0.,
                thin_absorption: 0.,
            };
            *slot = table.gltf(&m.name, gpu, m);
            ensure!(table.uses_gltf_uv0(*slot as usize), "missing UV0 material");
        }
        Ok(slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_matching_settled_tree_can_be_selected() {
        let origin = [2199.562, 2., -1781.052];
        let pose = |id, row, scale| {
            Placement::selected(id, row, origin, std::f32::consts::FRAC_PI_2, scale)
        };
        let active = pose(190157, 3, [2., 1., 0.75]).unwrap();
        assert_eq!(active.world([0.; 3]), origin);
        let p = active.world([1., 1., 2.]);
        for (actual, want) in p.into_iter().zip([origin[0] + 1.5, 3., origin[2] - 2.]) {
            assert!((actual - want).abs() < 1e-6);
        }
        assert!(pose(190158, 3, [1.; 3]).is_none());
        assert!(pose(190157, 4, [1.; 3]).is_none());
        assert!(pose(190157, 3, [-1., 1., 1.]).is_none());
        assert!(Placement::selected(190157, 3, [f64::NAN; 3], 0., [1.; 3]).is_none());
    }

    #[test]
    fn only_a_missing_vegetation_root_is_optional() -> Result<()> {
        let base = std::env::temp_dir().join(format!("eo-fig-root-{}", std::process::id()));
        std::fs::create_dir(&base)?;
        let root = base.join("vegetation");
        assert!(VerifiedFig::load_from(&root)?.is_none());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(base.join("missing"), &root)?;
            assert!(VerifiedFig::load_from(&root).is_err());
            assert!(VerifiedFig::load_from(&root.join("")).is_err());
            std::fs::remove_file(&root)?;
        }
        std::fs::create_dir(&root)?;
        assert!(VerifiedFig::load_from(&root).is_err());
        let tree = root.join("ficus-microcarpa/v1");
        std::fs::create_dir_all(&tree)?;
        std::fs::write(tree.join("wood.glb"), b"malformed")?;
        assert!(VerifiedFig::load_from(&root).is_err());
        std::fs::remove_dir_all(base)?;
        Ok(())
    }

    #[test]
    fn reject_missing_or_wrong_pin_before_decode() {
        let root = std::env::temp_dir().join(format!("eo-verified-fig-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        assert!(VerifiedFig::read(&root).is_err());
        let p = root.join("probe");
        std::fs::write(&p, b"new").unwrap();
        let pin = AssetRef {
            url: "probe".into(),
            sha256: glb::sha256_hex(b"old"),
            bytes: 3,
            storey: None,
        };
        assert!(checked(&root, pin.clone(), 2).is_err());
        let err = checked(&root, pin, 3).err().unwrap();
        assert!(err.to_string().contains("SHA-256"));
        std::fs::remove_file(p).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn reject_reversed_and_cross_prototype_faces() {
        let mut row = [0u32; BLADE_INDICES];
        assert!(verify_winding(&row).is_err());
        for (i, item) in row.iter_mut().enumerate() {
            *item = i as u32;
        }
        assert!(verify_winding(&row).is_err());
        assert!(verify_winding(&row[1..]).is_err());
    }

    #[test]
    fn compact_authored_normals_preserve_the_cooked_curvature_lane() {
        for lane in 0..=255 {
            let cooked = (lane << 24) | glb::pack_normal(Vec3::X);
            let n = Vec3::new(-2., 3., -5.).normalize();
            let restored = authored_frame_normal(cooked, n.to_array());
            assert_eq!(restored >> 24, lane);
            assert!(glb::unpack_normal(restored).distance(n) <= 3f32.sqrt() / 254.);
        }
    }

    #[test]
    fn rigid_input_has_bounded_counts_and_finite_affines() {
        let mut bytes = vec![0u8; RIG_BYTES];
        bytes[..8].copy_from_slice(b"EOFIG001");
        for (chunk, count) in
            bytes[8..32]
                .chunks_exact_mut(4)
                .zip([1, WOOD_VERTICES, JOINTS, PROTOTYPES, LEAVES, 0])
        {
            chunk.copy_from_slice(&(count as u32).to_le_bytes());
        }
        assert!(header(&bytes).is_ok());
        assert!(header(&bytes[1..]).is_err());
        bytes[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(header(&bytes).is_err());
        let mut raw = [0u8; 112];
        raw[8..12].copy_from_slice(&(SHOOTS as u32).to_le_bytes());
        for k in 0..3 {
            raw[16 + 40 * k..24 + 40 * k].copy_from_slice(&1f64.to_le_bytes());
        }
        assert!(read_placement(&mut Reader(&raw), 0).is_ok());
        raw[16..24].copy_from_slice(&(-1f64).to_le_bytes());
        assert!(read_placement(&mut Reader(&raw), 0).is_err());
        raw[16..24].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(read_placement(&mut Reader(&raw), 0).is_err());
    }

    #[test]
    #[ignore = "requires the optional pinned vegetation set"]
    fn verified_fig_registers_six_surfaces_and_all_source_instances() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified tree source")?;
        for (mesh, streams) in [
            (fig.wood.model(), &fig.wood_streams),
            (fig.leaves.model(), &fig.leaf_streams),
        ] {
            assert_eq!(mesh.normals.len(), streams.normals.len());
            for (&n, &packed) in streams.normals.iter().zip(&mesh.normals) {
                let error = glb::unpack_normal(packed).distance(Vec3::from(n).normalize());
                assert!(error <= 3f32.sqrt() / 254. + 1e-6);
            }
        }
        let rig: serde_json::Value = serde_json::from_slice(&fig.rig_metadata)?;
        assert_eq!(
            rig["joints"].as_array().map(Vec::len),
            Some(fig.joints.len())
        );
        assert_eq!(
            (
                fig.wood.prefix(1)?.indices.len(),
                fig.wood.prefix(3)?.indices.len()
            ),
            (192, 22578)
        );
        assert_eq!(fig.leaves.prefix(1)?.indices.len(), 177840);
        let mut wrong = fig.wood.model().materials[1].clone();
        wrong.name = "Ficus_microcarpa.Blade:planting".into();
        assert!(palette(&wrong, 1).is_err());
        let mut swapped = fig.leaves.model().indices[..60].to_vec();
        swapped.swap(1, 2);
        assert!(verify_winding(&swapped).is_err());
        let mut table = MaterialTable::new();
        assert!(fig.register(&mut table).is_err());
        table.gltf_materials = true;
        let slots = fig.register(&mut table)?;
        assert_eq!(
            slots.iter().collect::<std::collections::HashSet<_>>().len(),
            6
        );
        let len = table.gpu.len();
        assert_eq!(slots, fig.register(&mut table)?);
        assert_eq!(table.gpu.len(), len);
        let root = fig.bounds[0].unwrap();
        assert!(root.min[1] < 0. && root.max[1] >= 9.6);
        assert_eq!(fig.wood_streams.tangents.len(), WOOD_VERTICES);
        assert_eq!(fig.wood_streams.normals.len(), WOOD_VERTICES);
        assert_eq!(fig.leaf_streams.normals.len(), PROTOTYPES * BLADE_VERTICES);
        assert_eq!(fig.leaf_streams.colors.len(), PROTOTYPES * BLADE_VERTICES);
        assert_eq!(fig.instances.len(), LEAVES);
        assert_eq!(fig.joints.len(), JOINTS);
        eprintln!(
            "Verified six materials {slots:?}, {} instances, bounds {root:?}",
            fig.instances.len()
        );
        Ok(())
    }
}
