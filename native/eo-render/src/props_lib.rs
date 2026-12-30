//! the mesh library every street prop instance draws from, cooked
//! once: the JS game's hash-locked street-prop GLBs (`signalHead-v1`,
//! `palm-v1`, `palmFar-v1`; sizes and digests from the JS manifest
//! `STREET_PROP_ASSETS_V1`, read with eo-assets' digest check, never modified)
//! with their baked JPEG maps, and procedural meshes where the JS builds the
//! part in code (signal and sign poles, mast arms, lenses, pedestrian heads,
//! sign plates, tactile pads) or where its generator is not ported (street
//! trees: a trunk and leaf cards on the JS vegetation atlas, three levels down
//! to two crossed cards). Cached under `cache/props/<key>.eopl` (the payload's
//! SHA-256 checked on read).

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use eo_props::{JsProps, MODEL_COUNT, Model};
use crate::props_lib2::survey_models;
use std::path::Path;

pub const PROPS_LIB_VERSION: &str = "eo-props-lib-v2";
/// The vegetation atlas's provenance (its digest, written by its script): in
/// the library's key, so a new atlas re-keys the cache, and the atlas read at
/// load is checked against it (`atlas_digest_note`).
pub(crate) const VEGETATION_PROVENANCE: &str = include_str!("../../../public/assets/vegetation/ez-vegetation-v1.provenance.json");

/// The SHA-256 the provenance records for the atlas file `name`, if it is that file.
fn provenance_atlas_digest(name: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(VEGETATION_PROVENANCE).ok()?;
    let a = &v["atlas"];
    (a["file"].as_str()? == name).then(|| a["sha256"].as_str().map(str::to_string)).flatten()
}

/// A warning when the atlas's bytes are not the ones its provenance records (the
/// cache key follows the provenance, so a stale library would hide the change).
fn atlas_digest_note(path: &Path, bytes: &[u8]) -> Option<String> {
    use sha2::Digest;
    let want = provenance_atlas_digest(path.file_name()?.to_str()?)?;
    let got: String = sha2::Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    (got != want).then(|| format!("vegetation atlas {}: sha256 {got} is not its provenance's {want} (regenerate the provenance with its script)", path.display()))
}

/// A white substitute turns every card into an opaque polygon in colour,
/// depth and traced shadows. Keep the shipped PNG as the one recovery
/// source. Both paths must match the same provenance before decoding.
fn foliage_atlas<'a>(path: &Path, disk: std::result::Result<&'a [u8], &std::io::Error>) -> Result<(&'a [u8], Option<String>)> {
    const NAME: &str = "ez-vegetation-atlas-v1.png";
    const BUILTIN: &[u8] = include_bytes!("../../../public/assets/vegetation/ez-vegetation-atlas-v1.png");
    if path.file_name().and_then(|n| n.to_str()) != Some(NAME) || provenance_atlas_digest(NAME).is_none() {
        bail!("unregistered vegetation atlas {}", path.display());
    }
    let warning = match disk {
        Ok(bytes) => match atlas_digest_note(path, bytes) {
            None => return Ok((bytes, None)),
            Some(note) => note,
        },
        Err(err) => format!("vegetation atlas {}: {err}", path.display()),
    };
    if let Some(note) = atlas_digest_note(path, BUILTIN) {
        bail!("built-in {note}");
    }
    Ok((BUILTIN, Some(format!("{warning}, using the verified built-in copy"))))
}

/// Crown tints, bark cells and the uploaded atlas must use the same copy.
pub(crate) fn read_vegetation_atlas(path: &Path, report: impl FnOnce(String)) -> Result<(usize, usize, Vec<u8>)> {
    let disk = std::fs::read(path);
    if crate::rigid_vegetation::foliage_enabled() {
        let (bytes, warning) = foliage_atlas(path, disk.as_deref())?;
        if let Some(note) = warning {
            report(note);
        }
        return decode_png(bytes);
    }
    let bytes = disk?;
    if let Some(note) = atlas_digest_note(path, &bytes) {
        report(note);
    }
    decode_png(&bytes)
}

#[cfg(test)]
#[test]
fn foliage_cutout_recovers_the_verified_atlas_only() {
    let path = Path::new("ez-vegetation-atlas-v1.png");
    let (bytes, missing) = foliage_atlas(path, Err(&std::io::ErrorKind::NotFound.into())).unwrap();
    assert!(missing.is_some());
    let (recovered, corrupt) = foliage_atlas(path, Ok(b"invalid")).unwrap();
    assert!(corrupt.is_some());
    assert_eq!(recovered, bytes);
    assert_eq!(foliage_atlas(path, Ok(bytes)).unwrap(), (bytes, None));
    assert!(foliage_atlas(Path::new("another.png"), Ok(bytes)).is_err());
    let (width, height, rgba) = decode_png(bytes).unwrap();
    assert_eq!((width, height), (BIG_RES as usize, BIG_RES as usize));
    let alpha = || rgba.chunks_exact(4).map(|p| p[3]);
    assert!(alpha().any(|a| a == 0) && alpha().any(|a| a == 255));
}

/// Texture size of the albedo array: the GLB maps are 512 px (two are 1024 x 512). // props2
pub const ALBEDO_RES: u32 = 512;
/// Normal / ORM arrays. // props2
pub const AUX_RES: u32 = 256;
/// Big array layers 0 vegetation, 1 sign faces, 2 printed faces, 3 optional survey sprays.
pub const BIG_RES: u32 = 2048;
pub const NONE: u32 = u32::MAX;
/// Levels a model can have (the last is its far form).
pub const LODS: usize = 3;

/// One vertex (32 bytes): position, normal, uv, sRGB colour, material.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PropVertex {
    pub pos: [f32; 3],
    pub normal: [i8; 4],
    pub uv: [u16; 2],
    pub color: [u8; 4],
    pub material: u32,
    pub pad: u32,
}
const _: () = assert!(std::mem::size_of::<PropVertex>() == 32);

/// One drawable mesh: an opaque index range and an alpha-tested one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuPropMesh {
    pub first: u32,
    pub count: u32,
    pub cut_first: u32,
    pub cut_count: u32,
    pub base_vertex: i32,
    /// One-based hull slot for the optional transparent camera draw, zero for other meshes.
    pub glass_slot: u32,
    /// Glass indices start at cut_first. A glass hull has no alpha-tested part.
    pub glass_count: u32,
    pub pad: u32,
}

/// One model (64 bytes): its levels, their distances, a bounding sphere in
/// the unit model frame, which cascades it casts into.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuPropModel {
    /// The three distance levels and the optional close-interaction mesh.
    pub meshes: [u32; 4],
    /// Level 0 below x, 1 below y, close interaction below z, nothing from w.
    pub lod: [f32; 4],
    pub center: [f32; 3],
    pub radius: f32,
    /// x: cascades it casts into (0 none, 1 = cascade 0, ...); y: flags.
    /// z: camera hands off to impostors. w: close mesh is camera-only.
    pub cast: [u32; 4],
}

/// The same 64-byte layout as draw.wgsl's `Material`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct PropMaterial {
    pub base: [f32; 4],
    pub emissive: [f32; 4],
    /// roughness, metalness, normal strength, unused
    pub params: [f32; 4],
    pub layer: i32,
    pub flags: u32,
    pub rough_flatten: f32,
    pub thin_absorption: f32,
}

/// Material flags (props_types.wgsl).
pub const P_TEX: u32 = 1 << 8;
pub const P_CUT: u32 = 1 << 9;
/// The tree basin's level-0 fringe past its cut edge (unit panel; props_draw.wgsl `pr_basin_spill`).
pub const BASIN_FRINGE: f32 = 0.1;
pub const P_LENS: u32 = 1 << 10;
pub const P_PED_HAND: u32 = 1 << 11;
pub const P_PED_WALK: u32 = 1 << 12;
pub const P_PLATE: u32 = 1 << 13;
pub const P_GLB_MAPS: u32 = 1 << 14;
/// the layer is in the big array (vegetation atlas, sign faces, printed faces).
pub const P_BIG: u32 = 1 << 15;
/// a leaf (back-lit transmission).
pub const P_LEAF: u32 = 1 << 16;
/// (`--luminaires`) a luminaire's lit glass (props_draw.wgsl `pr_lamp_glass`);
/// its material's `emissive` carries `[kind, area, height, share]` (`luminaire_sockets`).
pub const P_LAMP_GLOW: u32 = 1 << 20;
/// Bits 24..25: the lens index (0 red, 1 amber, 2 green); clear of draw.wgsl's and the facade's flag bits.
pub const P_LENS_SHIFT: u32 = 24;
/// Curated park botanical PBR material (`props_lib2/park_botanical_atlas.rs`: alpha-cutout
/// foliage cards with `P_TEX | P_CUT | P_GLB_MAPS | P_PARK_BOTANICAL`, or seamless PBR bark
/// with `P_TEX | P_GLB_MAPS | P_PARK_BOTANICAL`; omits `P_LEAF` to keep arbor counts intact).
pub const P_PARK_BOTANICAL: u32 = 1 << 27;
/// 4-bit semantic material surface-tag packed in `PropMaterial.flags` bits `28..31`
/// (mirrored in `props_types.wgsl` `PR_SURFACE_TAG_SHIFT`, `PR_TAG_*`, `pr_surface_tag`).
/// Bits `28..31` are completely clear of all existing prop material flags (`<= 1 << 27`).
pub const P_SURFACE_TAG_SHIFT: u32 = 28;
pub const P_SURFACE_TAG_MASK: u32 = 0xf << P_SURFACE_TAG_SHIFT;

pub const SURFACE_TAG_GENERIC: u32 = eo_assets::material_tags::SurfaceTag::Generic as u32;
pub const SURFACE_TAG_PAINTED_METAL: u32 = eo_assets::material_tags::SurfaceTag::PaintedMetal as u32;
pub const SURFACE_TAG_BARE_METAL: u32 = eo_assets::material_tags::SurfaceTag::BareMetal as u32;
pub const SURFACE_TAG_CAST_IRON: u32 = eo_assets::material_tags::SurfaceTag::CastIron as u32;
pub const SURFACE_TAG_EMISSIVE_GLASS: u32 = eo_assets::material_tags::SurfaceTag::EmissiveGlass as u32;
pub const SURFACE_TAG_FABRIC: u32 = eo_assets::material_tags::SurfaceTag::Fabric as u32;
pub const SURFACE_TAG_WOOD: u32 = eo_assets::material_tags::SurfaceTag::Wood as u32;
pub const SURFACE_TAG_FOLIAGE: u32 = eo_assets::material_tags::SurfaceTag::Foliage as u32;
pub const SURFACE_TAG_SOIL_MULCH: u32 = eo_assets::material_tags::SurfaceTag::SoilMulch as u32;
pub const SURFACE_TAG_STONE_CONCRETE: u32 = eo_assets::material_tags::SurfaceTag::StoneConcrete as u32;
pub const SURFACE_TAG_GLASS_BLOCK: u32 = eo_assets::material_tags::SurfaceTag::GlassBlock as u32;
pub const SURFACE_TAG_BRONZE_COPPER: u32 = eo_assets::material_tags::SurfaceTag::BronzeCopper as u32;
pub const SURFACE_TAG_RUSTED_METAL: u32 = eo_assets::material_tags::SurfaceTag::RustedMetal as u32;
pub const SURFACE_TAG_BRICK: u32 = eo_assets::material_tags::SurfaceTag::Brick as u32;
pub const SURFACE_TAG_STUCCO_PLASTER: u32 = eo_assets::material_tags::SurfaceTag::StuccoPlaster as u32;
pub const SURFACE_TAG_RUBBER_PLASTIC: u32 = eo_assets::material_tags::SurfaceTag::RubberPlastic as u32;

/// The four substrate bits are full. Encode brushing on bare metal with
/// lens index 3, unused by red, amber and green (indices 0..=2).
const P_BRUSHED_FINISH: u32 = 3 << P_LENS_SHIFT;
// Only interpreted on non-lens materials. Lenses retain both index bits.
const P_MIRROR_FINISH: u32 = 2 << P_LENS_SHIFT;
pub const SURFACE_TAG_MIRROR: u32 = SURFACE_TAG_BARE_METAL | 0x20;
pub const SURFACE_TAG_BRUSHED_METAL: u32 = SURFACE_TAG_BARE_METAL | 0x10;

/// Parse a glTF material's semantic `:tag` suffix (e.g. `lamp_painted_metal:painted-metal`,
/// `lamp_collar:bronze:aged`, `patio_umbrella_canvas:fabric`) into its surface tag
/// via the shared Earth-wide `eo_assets::material_tags` registry.
pub fn surface_tag_for_material(name: &str) -> u32 {
    if crate::surface_optics::enabled() && eo_assets::material_tags::is_mirror(name) {
        return SURFACE_TAG_MIRROR;
    }
    if crate::finish::is_brushed(name) {
        return SURFACE_TAG_BRUSHED_METAL;
    }
    eo_assets::material_tags::parse_material_tags(name).surface.id()
}

/// Parse an optional wear modifier (`:clean`, `:aged`, `:rusty`) into `0..=3`
/// (`0 = auto outdoor`, `1 = clean/new`, `2 = aged/weathered`, `3 = rusty/heavy`).
pub fn wear_tier_for_material(name: &str) -> u32 {
    eo_assets::material_tags::parse_material_tags(name).wear.id()
}

/// Encode the substrate in bits 28..31 and the optional brushed finish in bits 24..25.
pub const fn surface_tag_flags(tag: u32) -> u32 {
    let finish = if tag == SURFACE_TAG_BRUSHED_METAL { P_BRUSHED_FINISH } else if tag == SURFACE_TAG_MIRROR { P_MIRROR_FINISH } else { 0 };
    ((tag & 0xf) << P_SURFACE_TAG_SHIFT) | finish
}

/// Decode the semantic surface tag and its finish from `PropMaterial.flags`.
pub const fn surface_tag_of(flags: u32) -> u32 {
    let tag = (flags >> P_SURFACE_TAG_SHIFT) & 0xf;
    if tag == SURFACE_TAG_BARE_METAL && flags & P_BRUSHED_FINISH == P_BRUSHED_FINISH {
        SURFACE_TAG_BRUSHED_METAL
    } else if tag == SURFACE_TAG_BARE_METAL && flags & (P_LENS | P_BRUSHED_FINISH) == P_MIRROR_FINISH {
        SURFACE_TAG_MIRROR
    } else {
        tag
    }
}

/// Descriptor of a hero prop GLB whose native 4K PBR textures (albedo, normal, ORM) are
/// cooked to BC7 mip chains on demand under `SF_PHOTOREAL` and cached in `<cache>/props/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeroPbrAsset {
    pub label: String,
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
}

/// Full BC7 mip chains (`res` down to 4x4) for one hero prop's `[albedo, normal, orm]`.
pub struct CookedHeroPbr {
    pub res: u32,
    pub mips: u32,
    /// `[0]=albedo (Bc7RgbaUnormSrgb)`, `[1]=normal (Bc7RgbaUnorm)`, `[2]=orm (Bc7RgbaUnorm)`.
    /// Each entry holds concatenated BC7 mip bytes from mip 0 (`res`) down to mip `mips - 1` (`4x4`).
    pub channels: [Vec<u8>; 3],
}

pub struct PropLibrary {
    pub vertices: Vec<PropVertex>,
    pub indices: Vec<u32>,
    pub meshes: Vec<GpuPropMesh>,
    pub models: Vec<GpuPropModel>,
    pub materials: Vec<PropMaterial>,
    /// Per layer: albedo RGBA at ALBEDO_RES, normal and ORM at AUX_RES.
    pub layers: Vec<[Vec<u8>; 3]>,
    /// Plate faces' sRGB colours (`SIGN_FACE_COLOURS`) by face index, then the plate back.
    pub faces: Vec<[f32; 4]>,
    /// Lens tone inputs (`SIGNAL_LENS_TONE_INPUT`): lit r, a, g then unlit r, a, g; w of [0] the ACES scale.
    pub lens: [[f32; 4]; 6],
    pub alpha_test: f32,
    /// Where each mesh came from (report).
    pub sources: Vec<String>,
    pub missing: Vec<String>,
    /// the big array's layers (RGBA at BIG_RES, rows top first).
    pub big_layers: Vec<Vec<u8>>,
    /// `STREET_TREE_SPECIES` in variant order (render model `TREE_BASE + i`), and per species
    /// (height m, max half crown m) for the card-tree fallback.
    pub tree_species: Vec<String>,
    pub tree_dims: Vec<[f32; 2]>,
    /// sign faces in the faces buffer (tiles follow the colours and the back).
    pub face_count: u32,
    /// detectable-warning domes: base diameter, height, pitch (m), pad depth (`caMetric`).
    pub dome: [f32; 4],
    /// (`--arbor`) the arbor trees' first mesh and kit layers (`props_lib2::arbor_models`); None
    /// without them.
    pub arbor: Option<crate::props_lib2::arbor_models::ArborCooked>,
    /// (`--leaf-pbr`, with `arbor`) the alpha-tested parts of the meshes from `arbor.first_mesh`
    /// draw in the leaf pipeline (props.rs `leaf_pbr_from`).
    pub leaf_pbr: bool,
    /// Hero prop GLBs whose native 4K PBR maps are cooked to cached BC7 texture arrays on demand
    /// when `SF_PHOTOREAL` is active (`PropMaterial.params[3]` carries `(index + 1) as f32`).
    pub hero_pbr: Vec<HeroPbrAsset>,
    /// Runtime repo root (populated by `load_full`/`cook_full`, not serialized in `.eopl`).
    pub hero_repo: Option<std::path::PathBuf>,
    /// Runtime cache root (populated by `load_full`, not serialized in `.eopl`).
    pub hero_cache: Option<std::path::PathBuf>,
    /// Optional runtime assembly. Admitted only after the base cache loads.
    pub(crate) fig: Option<crate::rigid_vegetation::draw::Draw>,
}

pub(crate) struct Builder {
    continuous_surfaces: bool,
    pub(crate) v: Vec<PropVertex>,
    pub(crate) opaque: Vec<u32>,
    pub(crate) cut: Vec<u32>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::with_surfaces(eo_kit::clutter::continuous_surfaces())
    }
}

fn pack_n(n: [f32; 3]) -> [i8; 4] {
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
    [(n[0] / l * 127.0).round() as i8, (n[1] / l * 127.0).round() as i8, (n[2] / l * 127.0).round() as i8, 0]
}

fn uv16(u: f32, v: f32) -> [u16; 2] {
    [(u.clamp(0.0, 1.0) * 65535.0).round() as u16, (v.clamp(0.0, 1.0) * 65535.0).round() as u16]
}

/// Map a pair of metric UV coordinates into `[0, 1]` at `1.0 UV = 1.0 m` without clamping
/// distortion or backwards wrapping inside `Unorm16x2`.
pub(crate) fn metric_uv_span(a: f32, b: f32) -> (f32, f32) {
    let lo = a.min(b);
    let hi = a.max(b);
    let span = hi - lo;
    if span <= 1e-6 {
        let m = lo.rem_euclid(1.0);
        return (m, m);
    }
    if span <= 1.0 {
        let base = lo.floor();
        let shift = if hi - base <= 1.0 { base } else { lo };
        (a - shift, b - shift)
    } else {
        ((a - lo) / span, (b - lo) / span)
    }
}

/// Fit three raw metric coordinates of a triangle into `[0, 1]` at `1.0 UV = 1.0 m`
/// without backwards wrapping across integer boundaries or clamping large triangles.
fn fit_metric_tri_axis(vals: [f32; 3]) -> [f32; 3] {
    let lo = vals[0].min(vals[1]).min(vals[2]);
    let hi = vals[0].max(vals[1]).max(vals[2]);
    let span = hi - lo;
    if span <= 1e-6 {
        let m = lo.rem_euclid(1.0);
        return [m, m, m];
    }
    if span <= 1.0 {
        let base = lo.floor();
        let shift = if hi - base <= 1.0 { base } else { lo };
        [vals[0] - shift, vals[1] - shift, vals[2] - shift]
    } else {
        [(vals[0] - lo) / span, (vals[1] - lo) / span, (vals[2] - lo) / span]
    }
}

/// Uniform metric tri-planar box UVs (`1.0 UV = 1.0 m`) encoded as `Unorm16x2` for one triangle.
fn triplanar_tri_uvs(p: [[f32; 3]; 3], n_hint: [f32; 3]) -> [[u16; 2]; 3] {
    let e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    let e2 = [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]];
    let fnrm = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let flen2 = fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2];
    let n = if flen2 > 1e-12 { fnrm } else { n_hint };
    let (ax, ay, az) = (n[0].abs(), n[1].abs(), n[2].abs());
    let (raw_u, raw_v) = if ax >= ay && ax >= az {
        ([p[0][2], p[1][2], p[2][2]], [p[0][1], p[1][1], p[2][1]])
    } else if ay >= az {
        ([p[0][0], p[1][0], p[2][0]], [p[0][2], p[1][2], p[2][2]])
    } else {
        ([p[0][0], p[1][0], p[2][0]], [p[0][1], p[1][1], p[2][1]])
    };
    let us = fit_metric_tri_axis(raw_u);
    let vs = fit_metric_tri_axis(raw_v);
    let mut out = [uv16(us[0], vs[0]), uv16(us[1], vs[1]), uv16(us[2], vs[2])];
    if out.iter().all(|&uv| uv == [0, 0]) {
        out = [uv16(0.25, 0.25), uv16(0.5, 0.25), uv16(0.25, 0.5)];
    }
    out
}

impl Builder {
    pub(crate) fn continuous_surfaces(&self) -> bool {
        self.continuous_surfaces
    }

    pub(crate) fn with_surfaces(continuous_surfaces: bool) -> Self {
        Self { continuous_surfaces, v: Vec::new(), opaque: Vec::new(), cut: Vec::new() }
    }

    pub(crate) fn vert(&mut self, p: [f32; 3], n: [f32; 3], uv: [f32; 2], c: [u8; 3], m: u32) -> u32 {
        self.v.push(PropVertex { pos: p, normal: pack_n(n), uv: uv16(uv[0], uv[1]), color: [c[0], c[1], c[2], 255], material: m, pad: 0 });
        self.v.len() as u32 - 1
    }
    /// A vertex with its colour's alpha and its normal's w (snorm8) given: the vegetation's
    /// channels (spec 5.5: an arbor leaf's card id in the alpha, 255 for none; its crown bake's
    /// sky visibility in the normal's w, 0 for none). `vert` is this with alpha 255 and w 0.
    pub(crate) fn vert_rgba(&mut self, p: [f32; 3], n: [f32; 3], n_w: i8, uv: [f32; 2], c: [u8; 4], m: u32) -> u32 {
        let mut normal = pack_n(n);
        normal[3] = n_w;
        self.v.push(PropVertex { pos: p, normal, uv: uv16(uv[0], uv[1]), color: c, material: m, pad: 0 });
        self.v.len() as u32 - 1
    }
    pub(crate) fn tri(&mut self, cut: bool, a: u32, b: u32, c: u32) {
        let l = if cut { &mut self.cut } else { &mut self.opaque };
        l.extend_from_slice(&[a, b, c]);
    }
    /// A tapered cylinder along +y with an optional top. The seam needs
    /// distinct U coordinates but exactly the same positions and normals.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cylinder(&mut self, c: [f32; 3], y0: f32, y1: f32, r0: f32, r1: f32, sides: u32, col: [u8; 3], m: u32, cap: bool) {
        let base = self.v.len() as u32;
        let smooth = self.continuous_surfaces;
        if smooth && (sides < 3 || y1 <= y0 || r0 < 0.0 || r1 < 0.0 || r0.max(r1) == 0.0) {
            return;
        }
        // Perpendicular to the generator (dr cos a, dy, dr sin a).
        let (radial, up) = if smooth {
            let (dy, dr) = (y1 - y0, r1 - r0);
            let length = dy.hypot(dr);
            (dy / length, -dr / length)
        } else {
            (1.0, 0.0)
        };
        for i in 0..=sides {
            let u = i as f32 / sides as f32;
            let a = if smooth && i == sides { 0.0 } else { u * std::f32::consts::TAU };
            let (s, co) = a.sin_cos();
            let n = [co * radial, up, s * radial];
            self.vert([c[0] + co * r0, c[1] + y0, c[2] + s * r0], n, [u, 0.0], col, m);
            self.vert([c[0] + co * r1, c[1] + y1, c[2] + s * r1], n, [u, 1.0], col, m);
        }
        for i in 0..sides {
            let (a, b, c2, d) = (base + 2 * i, base + 2 * i + 1, base + 2 * i + 2, base + 2 * i + 3);
            if smooth {
                // Wind outward. At a cone tip only the triangle on the nonzero rim exists.
                if r0 > 0.0 {
                    self.tri(false, a, b, c2);
                }
                if r1 > 0.0 {
                    self.tri(false, b, d, c2);
                }
            } else {
                self.tri(false, a, c2, b);
                self.tri(false, b, c2, d);
            }
        }
        if cap {
            self.cylinder_cap([c[0], c[1] + y1, c[2]], r1, sides, col, m, true);
        }
    }

    /// Separate rims keep the edge hard. Flip V so the two charts both face out.
    pub(crate) fn cylinder_cap(&mut self, center: [f32; 3], r: f32, sides: u32, col: [u8; 3], m: u32, top: bool) {
        if self.continuous_surfaces && r == 0.0 {
            return;
        }
        let sign = if top { 1.0 } else { -1.0 };
        let n = [0.0, sign, 0.0];
        let hub = self.vert(center, n, [0.5, 0.5], col, m);
        for i in 0..=sides {
            let a = if self.continuous_surfaces && i == sides { 0.0 } else { i as f32 / sides as f32 * std::f32::consts::TAU };
            let (x, z) = (a.cos(), a.sin());
            let uv = if self.continuous_surfaces { [0.5 + 0.5 * x, 0.5 - sign * 0.5 * z] } else { [0.5, 0.5] };
            self.vert([center[0] + x * r, center[1], center[2] + z * r], n, uv, col, m);
        }
        for i in 0..sides {
            let k = hub + i + 1;
            if top {
                self.tri(false, hub, k + 1, k);
            } else {
                self.tri(false, hub, k, k + 1);
            }
        }
    }
    /// An axis-aligned box from min to max.
    pub(crate) fn cuboid(&mut self, mn: [f32; 3], mx: [f32; 3], col: [u8; 3], m: u32) {
        let faces: [([f32; 3], [usize; 4]); 6] = [
            ([1.0, 0.0, 0.0], [1, 3, 7, 5]),
            ([-1.0, 0.0, 0.0], [4, 6, 2, 0]),
            ([0.0, 1.0, 0.0], [2, 6, 7, 3]),
            ([0.0, -1.0, 0.0], [0, 1, 5, 4]),
            ([0.0, 0.0, 1.0], [4, 5, 7, 6]),
            ([0.0, 0.0, -1.0], [0, 2, 3, 1]),
        ];
        let corner = |k: usize| [if k & 1 != 0 { mx[0] } else { mn[0] }, if k & 2 != 0 { mx[1] } else { mn[1] }, if k & 4 != 0 { mx[2] } else { mn[2] }];
        for (n, q) in faces {
            let b = self.v.len() as u32;
            for (j, &k) in q.iter().enumerate() {
                self.vert(corner(k), n, [(j == 1 || j == 2) as u8 as f32, (j >= 2) as u8 as f32], col, m);
            }
            self.tri(false, b, b + 1, b + 2);
            self.tri(false, b, b + 2, b + 3);
        }
    }
    /// A quad facing +z (normal +z), centred at c, w x h, with a uv rectangle.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn quad_z(&mut self, c: [f32; 3], w: f32, h: f32, uv: [f32; 4], col: [u8; 3], m: u32, cut: bool) {
        let b = self.v.len() as u32;
        let n = [0.0, 0.0, 1.0];
        self.vert([c[0] - w / 2.0, c[1] - h / 2.0, c[2]], n, [uv[0], uv[1]], col, m);
        self.vert([c[0] + w / 2.0, c[1] - h / 2.0, c[2]], n, [uv[2], uv[1]], col, m);
        self.vert([c[0] + w / 2.0, c[1] + h / 2.0, c[2]], n, [uv[2], uv[3]], col, m);
        self.vert([c[0] - w / 2.0, c[1] + h / 2.0, c[2]], n, [uv[0], uv[3]], col, m);
        self.tri(cut, b, b + 1, b + 2);
        self.tri(cut, b, b + 2, b + 3);
    }

    /// Cook-time geometric curvature + crevice AO bake into `PropVertex.normal[3]` (`snorm8`:
    /// `+1..+127` convex ridge/bevel/rim, `-1..-127` concave groove/crevice, `0` flat/off)
    /// and metric tri-planar box UV fill for any remaining all-zero-UV opaque solid triangles.
    /// Strictly a no-op when both `--edge-bevel` and `--smooth-uv` are off.
    pub(crate) fn bake_solid_prop_mesh(&mut self, materials: Option<&[PropMaterial]>) {
        if !(crate::pbr_pipeline::edge_bevel()
            || crate::pbr_pipeline::smooth_uv()
            || crate::pbr_pipeline::tag_materials())
        {
            return;
        }
        if self.opaque.len() < 3 || self.v.is_empty() {
            return;
        }
        use glam::Vec3;
        use std::collections::HashMap;

        // Material flags that must keep `normal[3]` untouched (foliage/cutout/meadow/lens/glass/plates).
        const SKIP_CURV_FLAGS: u32 = P_LEAF
            | P_CUT
            | P_LENS
            | P_PED_HAND
            | P_PED_WALK
            | P_PLATE
            | P_LAMP_GLOW
            | P_PARK_BOTANICAL
            | crate::props_lib2::P_CROWN
            | crate::authored::F_GLASS
            | (1 << 18) // P_MEADOW
            | (1 << 21); // P_BLADE_PBR

        let nv = self.v.len();
        let mut skip = vec![false; nv];
        for &idx in &self.cut {
            if let Some(s) = skip.get_mut(idx as usize) {
                *s = true;
            }
        }
        let mut any_eligible = false;
        for (i, v) in self.v.iter().enumerate() {
            if skip[i] || v.normal[3] != 0 || v.color[3] < 255 || v.pad != 0 {
                skip[i] = true;
                continue;
            }
            if let Some(mats) = materials {
                if let Some(mat) = mats.get(v.material as usize) {
                    if (mat.flags & SKIP_CURV_FLAGS) != 0
                        || matches!(
                            surface_tag_of(mat.flags),
                            SURFACE_TAG_FOLIAGE | SURFACE_TAG_EMISSIVE_GLASS | SURFACE_TAG_GLASS_BLOCK
                        )
                        || ((mat.flags & !P_SURFACE_TAG_MASK) == 0 && mat.params[0] <= 0.12 && mat.params[1] < 0.01)
                    {
                        skip[i] = true;
                        continue;
                    }
                }
            }
            any_eligible = true;
        }
        if !any_eligible {
            return;
        }

        // 1. Weld eligible opaque vertices on a 0.5 mm grid so split hard-edge seams see neighbors.
        let mut weld_map: HashMap<[i32; 3], u32> = HashMap::with_capacity(nv);
        let mut vert_node = vec![u32::MAX; nv];
        let mut node_pos: Vec<Vec3> = Vec::new();
        let mut node_pos_n: Vec<u32> = Vec::new();
        let mut node_n_sum: Vec<Vec3> = Vec::new();
        let mut node_n_cnt: Vec<u32> = Vec::new();
        let mut edges: Vec<(u32, u32)> = Vec::with_capacity(self.opaque.len() * 2);

        let decode_n = |n: [i8; 4]| -> Vec3 {
            Vec3::new(n[0] as f32, n[1] as f32, n[2] as f32).normalize_or_zero()
        };

        let mut referenced = vec![false; nv];
        for tri in self.opaque.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= nv || b >= nv || c >= nv || skip[a] || skip[b] || skip[c] {
                continue;
            }
            let mut w = [0u32; 3];
            for (slot, &vi) in [a, b, c].iter().enumerate() {
                let mut wid = vert_node[vi];
                if wid == u32::MAX {
                    let p = self.v[vi].pos;
                    let key = [
                        (p[0] * 2000.0).round() as i32,
                        (p[1] * 2000.0).round() as i32,
                        (p[2] * 2000.0).round() as i32,
                    ];
                    wid = *weld_map.entry(key).or_insert_with(|| {
                        let id = node_pos.len() as u32;
                        node_pos.push(Vec3::ZERO);
                        node_pos_n.push(0);
                        node_n_sum.push(Vec3::ZERO);
                        node_n_cnt.push(0);
                        id
                    });
                    vert_node[vi] = wid;
                }
                if !referenced[vi] {
                    referenced[vi] = true;
                    let id = wid as usize;
                    node_pos[id] += Vec3::from(self.v[vi].pos);
                    node_pos_n[id] += 1;
                    let vn = decode_n(self.v[vi].normal);
                    if vn.length_squared() > 0.25 {
                        node_n_sum[id] += vn;
                        node_n_cnt[id] += 1;
                    }
                }
                w[slot] = wid;
            }
            for &(u, v) in &[(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
                if u != v {
                    edges.push((u, v));
                    edges.push((v, u));
                }
            }
        }

        let nw = node_pos.len();
        if nw >= 2 && !edges.is_empty() {
            let mut node_n = vec![Vec3::ZERO; nw];
            let mut node_valid = vec![false; nw];
            let mut node_spread = vec![0.0f32; nw];
            for id in 0..nw {
                if node_pos_n[id] > 0 {
                    node_pos[id] /= node_pos_n[id] as f32;
                }
                if node_n_cnt[id] > 0 {
                    let mean_len = node_n_sum[id].length() / node_n_cnt[id] as f32;
                    node_spread[id] = (1.0 - mean_len).max(0.0);
                    if mean_len >= 0.25 {
                        node_n[id] = node_n_sum[id].normalize();
                        node_valid[id] = true;
                    }
                }
            }

            edges.sort_unstable();
            edges.dedup();

            // 2. Signed discrete curvature across deduplicated adjacent welded edges.
            let mut node_curv = vec![0i8; nw];
            let mut start = 0usize;
            while start < edges.len() {
                let w = edges[start].0 as usize;
                let mut end = start + 1;
                while end < edges.len() && edges[end].0 as usize == w {
                    end += 1;
                }
                if node_valid[w] {
                    let pw = node_pos[w];
                    let nw_v = node_n[w];
                    let spread = node_spread[w];
                    let mut sum = 0.0f32;
                    let mut cnt = 0u32;
                    let mut k_min = 0.0f32;
                    let mut k_max = 0.0f32;
                    for &(_, u_u32) in &edges[start..end] {
                        let u = u_u32 as usize;
                        let delta = node_pos[u] - pw;
                        let dist = delta.length();
                        if dist < 1e-4 {
                            continue;
                        }
                        let e = delta / dist;
                        let c_pos = -delta.dot(nw_v) / dist;
                        let c_edge = if c_pos.abs() < 1e-3 && spread < 0.05 {
                            0.0
                        } else {
                            let c_nrm = if node_valid[u] {
                                0.5 * (node_n[u] - nw_v).dot(e)
                            } else {
                                c_pos
                            };
                            0.55 * c_pos + 0.45 * c_nrm
                        };
                        sum += c_edge;
                        cnt += 1;
                        k_min = k_min.min(c_edge);
                        k_max = k_max.max(c_edge);
                    }
                    if cnt > 0 {
                        let mean = sum / cnt as f32;
                        let conc = (-k_min).max(0.0);
                        let conv = k_max.max(0.0);
                        let dom = if conc >= conv * 0.85 && conc > 0.08 { -conc } else { conv };
                        let val = 0.45 * mean + 0.55 * dom;
                        let q = if val > 0.10 {
                            ((val - 0.10) * 2.2).min(1.0)
                        } else if val < -0.06 {
                            -((-val - 0.06) * 2.4).min(1.0)
                        } else {
                            0.0
                        };
                        if q != 0.0 {
                            node_curv[w] = (q * 127.0).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
                start = end;
            }

            for vi in 0..nv {
                let wid = vert_node[vi];
                if wid != u32::MAX && !skip[vi] {
                    self.v[vi].normal[3] = node_curv[wid as usize];
                }
            }
        }

        // 3. Metric auto-UV fill for any remaining all-zero-UV untextured solid opaque triangles.
        let was_zero: Vec<bool> = self.v.iter().map(|v| v.uv == [0, 0]).collect();
        let mut assigned = vec![false; nv];
        // Protect any vertex belonging to an authored non-zero-UV triangle from in-place UV edits.
        for tri in self.opaque.chunks_exact(3) {
            let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            if a >= nv || b >= nv || c >= nv {
                continue;
            }
            if !(was_zero[a] && was_zero[b] && was_zero[c]) {
                assigned[a] = true;
                assigned[b] = true;
                assigned[c] = true;
            }
        }
        let mut split_map: HashMap<(u32, [u16; 2]), u32> = HashMap::new();
        let tri_count = self.opaque.len() / 3;
        for ti in 0..tri_count {
            let base = ti * 3;
            let ids = [self.opaque[base], self.opaque[base + 1], self.opaque[base + 2]];
            let (a, b, c) = (ids[0] as usize, ids[1] as usize, ids[2] as usize);
            if a >= nv || b >= nv || c >= nv || skip[a] || skip[b] || skip[c] {
                continue;
            }
            if !(was_zero[a] && was_zero[b] && was_zero[c]) {
                continue;
            }
            if let Some(mats) = materials {
                let untextured = [a, b, c].into_iter().all(|k| {
                    mats.get(self.v[k].material as usize)
                        .is_none_or(|m| (m.flags & P_TEX) == 0 && m.params[3] == 0.0)
                });
                if !untextured {
                    continue;
                }
            }
            let p = [self.v[a].pos, self.v[b].pos, self.v[c].pos];
            let nh = [
                self.v[a].normal[0] as f32 + self.v[b].normal[0] as f32 + self.v[c].normal[0] as f32,
                self.v[a].normal[1] as f32 + self.v[b].normal[1] as f32 + self.v[c].normal[1] as f32,
                self.v[a].normal[2] as f32 + self.v[b].normal[2] as f32 + self.v[c].normal[2] as f32,
            ];
            let uvs = triplanar_tri_uvs(p, nh);
            for j in 0..3 {
                let orig = ids[j];
                let oi = orig as usize;
                let uv = uvs[j];
                if !assigned[oi] {
                    self.v[oi].uv = uv;
                    assigned[oi] = true;
                } else if self.v[oi].uv != uv {
                    let new_id = *split_map.entry((orig, uv)).or_insert_with(|| {
                        let mut copy = self.v[oi];
                        copy.uv = uv;
                        self.v.push(copy);
                        self.v.len() as u32 - 1
                    });
                    self.opaque[base + j] = new_id;
                }
            }
        }
    }
}

/// (signal models) The far head's backplate border: the build's `border_yellow` (linear 0.62, 0.42, 0.02), sRGB.
const SIGNAL_BORDER_YELLOW: [u8; 3] = [206, 173, 39];

pub(crate) fn srgb_hex(h: &str) -> [u8; 3] {
    let v = u32::from_str_radix(h.trim_start_matches('#'), 16).unwrap_or(0xffffff);
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub(crate) struct Glb {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) normals: Vec<[f32; 3]>,
    pub(crate) uvs: Vec<[f32; 2]>,
    pub(crate) indices: Vec<u32>,
    // RGB, or RGBA for an explicitly height-bearing ORM atlas.
    pub(crate) maps: [Option<(usize, usize, Vec<u8>)>; 3],
    pub(crate) pom_m: f32,
    /// (`--luminaires`) the vertex ranges (first, count) of the primitives
    /// whose material emits (a luminaire's `lamp_glass`): the glass its lamp
    /// lights. The loader draws them with the rest unless the cook splits them out.
    pub(crate) glow: Vec<(u32, u32)>,
    /// Marine glazing from the close boat export, including its authored transmission coverage.
    pub(crate) glazing: Option<PropMaterial>,
    /// Each primitive's material name and its vertices' range (first, count): the signal
    /// models' lenses and pedestrian face are drawn with their own materials.
    pub(crate) parts: Vec<(String, u32, u32)>,
}

impl Glb {
    /// The vertex range (first, count) of the primitive whose material is `name`.
    pub(crate) fn part(&self, name: &str) -> Option<(u32, u32)> {
        self.parts.iter().find(|p| p.0 == name).map(|p| (p.1, p.2))
    }
}

/// (`--luminaires`) A luminaire's lit glass as separate parts (a twin post's
/// two lanterns, a cobra head's one lens): the glow primitives' vertices
/// gathered into boxes that touch (a lantern's faces each have their own
/// vertices), each part's model-space box (min, max). Its centre is where the
/// lamp's light stands.
pub(crate) fn glow_parts(g: &Glb) -> Vec<([f32; 3], [f32; 3])> {
    const TOUCH_M: f32 = 0.05;
    let mut boxes: Vec<([f32; 3], [f32; 3])> = vec![];
    for &(first, n) in &g.glow {
        // each triangle of the range a box; merged below
        for t in g.indices.chunks_exact(3) {
            if t.iter().all(|&i| i >= first && i < first + n) {
                let mut mn = [f32::MAX; 3];
                let mut mx = [f32::MIN; 3];
                for &i in t {
                    let p = g.positions[i as usize];
                    for a in 0..3 {
                        mn[a] = mn[a].min(p[a]);
                        mx[a] = mx[a].max(p[a]);
                    }
                }
                boxes.push((mn, mx));
            }
        }
    }
    let touch = |a: &([f32; 3], [f32; 3]), b: &([f32; 3], [f32; 3])| (0..3).all(|k| a.0[k] <= b.1[k] + TOUCH_M && b.0[k] <= a.1[k] + TOUCH_M);
    loop {
        let mut merged = false;
        let mut i = 0;
        while i < boxes.len() {
            let mut j = i + 1;
            while j < boxes.len() {
                if touch(&boxes[i], &boxes[j]) {
                    let b = boxes.swap_remove(j);
                    for k in 0..3 {
                        boxes[i].0[k] = boxes[i].0[k].min(b.0[k]);
                        boxes[i].1[k] = boxes[i].1[k].max(b.1[k]);
                    }
                    merged = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !merged {
            break;
        }
    }
    boxes.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    boxes
}

/// (`--luminaires`) A luminaire's glass parts as its lamp's sockets: each
/// part's centre (model metres) and the shading the glass takes (props_draw.wgsl
/// `pr_lamp_glass`): `[kind, area, height, share]`, kind 1 a lantern's frosted
/// panes seen from the side (area its side's projected width x height), kind 2
/// a flat lens facing down (area its plan), the part's centre height, and the
/// part's share of the post's light.
pub fn luminaire_sockets(parts: &[([f32; 3], [f32; 3])]) -> Vec<([f32; 3], [f32; 4])> {
    let n = parts.len().max(1) as f32;
    parts
        .iter()
        .map(|(mn, mx)| {
            let c = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
            let (w, h, d) = (mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]);
            let flat = h < 0.25 * w.min(d);
            let params = if flat { [2.0, (w * d).max(1e-3), c[1], 1.0 / n] } else { [1.0, (w.max(d) * h).max(1e-3), c[1], 1.0 / n] };
            (c, params)
        })
        .collect()
}

/// (`--luminaires`) The sockets of the district lights' GLBs (`lampCobra`,
/// `lampBanner`, `lampHistoric`) present in the checkout, by model (eo-app
/// props: their lights stand at the sockets). A kind without its GLB, or a
/// GLB without lit glass, has none (its light stays at the JS head).
pub fn district_light_sockets(repo: &Path, js: &JsProps) -> Vec<(eo_props::Model, Vec<([f32; 3], [f32; 4])>)> {
    district_light_sockets_with(repo, |name| js.street_prop(name).ok().cloned())
}

/// `district_light_sockets` with the street props read by `prop` (kind -> file).
pub fn district_light_sockets_with(repo: &Path, prop: impl Fn(&str) -> Option<eo_props::data::StreetProp>) -> Vec<(eo_props::Model, Vec<([f32; 3], [f32; 4])>)> {
    use eo_props::Model;
    let mut out: Vec<(Model, Vec<([f32; 3], [f32; 4])>)> = [("lampCobra", Model::LampCobra), ("lampBanner", Model::LampBanner), ("lampHistoric", Model::LampHistoric)]
        .into_iter()
        .filter_map(|(name, model)| {
            let g = read_glb(repo, &prop(name)?).ok()?;
            let s = luminaire_sockets(&glow_parts(&g));
            (!s.is_empty()).then_some((model, s))
        })
        .collect();
    if let Some(p) = prop("lampEmbarcadero").or_else(|| eo_props::embarcadero_props::try_load(repo).map(|a| a.lamp)) {
        if let Ok(g) = read_glb(repo, &p) {
            let s = luminaire_sockets(&glow_parts(&g));
            if !s.is_empty() {
                out.push((Model::LampEmbarcadero, s));
            }
        }
    }
    out
}

/// Read a hash-verified GLB: the default scene's meshes in world frame, and
/// the first material's base colour, normal and metallic-roughness JPEGs.
pub(crate) fn read_glb(repo: &Path, prop: &eo_props::data::StreetProp) -> Result<Glb> {
    let asset = eo_assets::manifest::AssetRef { url: format!("/{}", prop.path.trim_start_matches("public/")), sha256: prop.sha256.clone(), bytes: prop.bytes, storey: None };
    let path = repo.join(&prop.path);
    let bytes = eo_assets::glb::read_verified(&path, &asset)?;
    let gltf = gltf::Gltf::from_slice(&bytes).map_err(|e| anyhow!("glTF parse: {e}"))?;
    let blob = gltf.blob.as_deref().ok_or_else(|| anyhow!("GLB without a binary chunk"))?;
    let mut g = Glb { positions: vec![], normals: vec![], uvs: vec![], indices: vec![], maps: [None, None, None], pom_m: 0., glow: vec![], glazing: None, parts: vec![] };
    let scene = gltf.default_scene().or_else(|| gltf.scenes().next()).ok_or_else(|| anyhow!("no scene"))?;
    let mut stack: Vec<(gltf::Node, glam::Mat4)> = scene.nodes().map(|n| (n, glam::Mat4::IDENTITY)).collect();
    // A v2 file's blended primitives (the shelter's glazing) — and the 4K transit shelter's
    // clear-glass windbreak panes — are left out: this loader draws opaque materials, and an
    // opaque pane would stand as a solid grey wall instead of a see-through glass shelter.
    let skip_blend = eo_props::props_v2::active().is_some_and(|v| v.is_v2(prop));
    let skip_shelter_glass = prop.path.ends_with("transitShelter-4k-v1.glb");
    while let Some((node, parent)) = stack.pop() {
        let m = parent * glam::Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            let nm = glam::Mat3::from_mat4(m).inverse().transpose();
            for prim in mesh.primitives() {
                if skip_blend && prim.material().alpha_mode() == gltf::material::AlphaMode::Blend {
                    continue;
                }
                if skip_shelter_glass && prim.material().name() == Some("shelter_glass:clear-glass") {
                    continue;
                }
                let r = prim.reader(|b| if b.index() == 0 { Some(blob) } else { None });
                let base = g.positions.len() as u32;
                let pos: Vec<[f32; 3]> = r.read_positions().ok_or_else(|| anyhow!("no positions"))?.collect();
                let n = pos.len();
                if prim.material().emissive_factor().iter().any(|e| *e > 0.0) {
                    g.glow.push((base, n as u32)); // (`--luminaires`) a luminaire's lit glass
                }
                g.positions.extend(pos.iter().map(|p| m.transform_point3(glam::Vec3::from(*p)).to_array()));
                match r.read_normals() {
                    Some(it) => g.normals.extend(it.map(|q| (nm * glam::Vec3::from(q)).normalize_or_zero().to_array())),
                    None => g.normals.extend(std::iter::repeat_n([0.0, 1.0, 0.0], n)),
                }
                match r.read_tex_coords(0) {
                    Some(t) => g.uvs.extend(t.into_f32()),
                    None => g.uvs.extend(std::iter::repeat_n([0.0, 0.0], n)),
                }
                match r.read_indices() {
                    Some(ix) => g.indices.extend(ix.into_u32().map(|i| base + i)),
                    None => g.indices.extend(base..base + n as u32),
                }
                g.parts.push((prim.material().name().unwrap_or_default().to_string(), base, n as u32));
            }
        }
        for c in node.children() {
            stack.push((c, m));
        }
    }
    if let Some(mat) = gltf.materials().find(|m| m.name() == Some("Marine glazing")) {
        anyhow::ensure!(mat.alpha_mode() == gltf::material::AlphaMode::Blend, "marine glazing must use blended alpha");
        let pbr = mat.pbr_metallic_roughness();
        g.glazing = Some(PropMaterial {
            base: pbr.base_color_factor(), params: [pbr.roughness_factor(), pbr.metallic_factor(), 1.0, 0.0],
            flags: crate::authored::F_GLASS,
            emissive: [0.0; 4], layer: 0, rough_flatten: 0.0, thin_absorption: 0.0,
        });
    }
    let atlas = if g.glazing.is_some() {
        gltf.materials().find(|mat| mat.name() == Some("BoatAtlas"))
    } else {
        gltf.materials()
            .find(|mat| mat.pbr_metallic_roughness().base_color_texture().is_some())
            .or_else(|| gltf.materials().next())
    };
    if let Some(mat) = atlas {
        let pbr = mat.pbr_metallic_roughness();
        let tex = [pbr.base_color_texture().map(|t| t.texture()), mat.normal_texture().map(|t| t.texture()), pbr.metallic_roughness_texture().map(|t| t.texture())];
        for (k, t) in tex.into_iter().enumerate() {
            let Some(t) = t else { continue };
            if let gltf::image::Source::View { view, .. } = t.source().source() {
                let s = view.offset();
                let data = &blob[s..s + view.length()];
                if k == 2 && mat.alpha_mode() == gltf::material::AlphaMode::Opaque {
                    g.pom_m = eo_assets::material_tags::height_depth_m(mat.name().unwrap_or_default());
                }
                if data.starts_with(b"\x89PNG") {
                    let img = eo_assets::park_models::decode_image_bytes(data)?;
                    let pixels = if k == 2 && g.pom_m > 0. {
                        img.rgba
                    } else {
                        img.rgba.chunks_exact(4).flat_map(|p| [p[0],p[1],p[2]]).collect()
                    };
                    g.maps[k] = Some((img.width as usize, img.height as usize, pixels));
                } else {
                    let (w, h, rgb) = eo_assets::jpeg::decode_rgb(data).with_context(|| format!("{}: image {k}", prop.path))?;
                    g.maps[k] = Some((w, h, rgb));
                    if k == 2 { g.pom_m = 0.; }
                }
            } else {
                bail!("{}: external image refused", prop.path);
            }
        }
    }
    Ok(g)
}

/// Box-filtered / bilinear resample of RGB(A) to `res` x `res` RGBA.
pub(crate) fn resample(w: usize, h: usize, src: &[u8], ch: usize, res: u32) -> Vec<u8> {
    let r = res as usize;
    let mut out = vec![0u8; r * r * 4];
    let (sx, sy) = (w as f32 / r as f32, h as f32 / r as f32);
    for y in 0..r {
        for x in 0..r {
            let (x0, x1) = ((x as f32 * sx) as usize, (((x + 1) as f32 * sx) as usize).max((x as f32 * sx) as usize + 1).min(w));
            let (y0, y1) = ((y as f32 * sy) as usize, (((y + 1) as f32 * sy) as usize).max((y as f32 * sy) as usize + 1).min(h));
            let mut acc = [0u32; 4];
            let mut n = 0u32;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let o = (yy * w + xx) * ch;
                    for c in 0..ch.min(4) {
                        acc[c] += src[o + c] as u32;
                    }
                    if ch == 3 {
                        acc[3] += 255;
                    }
                    n += 1;
                }
            }
            let o = (y * r + x) * 4;
            for c in 0..4 {
                out[o + c] = (acc[c] / n.max(1)) as u8;
            }
        }
    }
    out
}

pub(crate) fn push_mat(v: &mut Vec<PropMaterial>, base: [u8; 3], rough: f32, metal: f32, flags: u32, layer: i32) -> u32 {
    let b = base.map(|c| srgb_to_linear(c as f32 / 255.0));
    v.push(PropMaterial { base: [b[0], b[1], b[2], 1.0], emissive: [0.0; 4], params: [rough, metal, 1.0, 0.0], layer, flags, rough_flatten: 0.0, thin_absorption: 0.0 });
    v.len() as u32 - 1
}

/// (signal models) The share of the lens and face images each lens or face is inset by in its
/// cell (props_draw.wgsl `PR_SIGNAL_INSET`): the provenance's `cellInset` must be it.
pub const SIGNAL_CELL_INSET: f64 = 0.02;

/// (signal models) A lens or face image, hash-verified, as an albedo layer.
fn signal_image(repo: &Path, img: &eo_props::signal_models::SignalImage) -> Result<Vec<u8>> {
    if (img.cell_inset - SIGNAL_CELL_INSET).abs() > 1e-9 {
        bail!("{}: cellInset {} (the shader's PR_SIGNAL_INSET is {SIGNAL_CELL_INSET})", img.file.path, img.cell_inset);
    }
    let asset = eo_assets::manifest::AssetRef { url: format!("/{}", img.file.path.trim_start_matches("public/")), sha256: img.file.sha256.clone(), bytes: img.file.bytes, storey: None };
    let bytes = eo_assets::glb::read_verified(&repo.join(&img.file.path), &asset)?;
    // a PNG: lossless (the lit patterns and masks are packed in its channels, which a JPEG's
    // chroma subsampling would bleed into each other)
    let (w, h, rgba) = decode_png(&bytes).with_context(|| img.file.path.clone())?;
    Ok(if w == ALBEDO_RES as usize && h == ALBEDO_RES as usize { rgba } else { resample(w, h, &rgba, 4, ALBEDO_RES) })
}

pub(crate) fn glb_mat(v: &mut Vec<PropMaterial>, layer: i32, pom_m: f32) -> u32 {
    // Opaque mapped props do not transmit. Their absorption slot holds
    // the physical depth of this atlas (zero for a plain RGB map).
    v.push(PropMaterial { base: [1.0; 4], emissive: [0.0; 4], params: [1.0, 1.0, 1.0, 0.0], layer, flags: P_TEX | P_GLB_MAPS, rough_flatten: 0.0, thin_absorption: pom_m });
    v.len() as u32 - 1
}

/// carry the colour of the opaque texels out into the transparent ones
/// (`passes` rings of 4-neighbour averages, the rest the mean opaque colour), alpha
/// untouched, so the mip chain of an alpha-tested atlas does not average its leaves
/// with the transparent background's colour (pale fringes on every card at distance).
pub(crate) fn dilate_colour(rgba: &mut [u8], res: usize, passes: usize) {
    let n = res * res;
    let mut filled: Vec<bool> = (0..n).map(|i| rgba[i * 4 + 3] >= 128).collect();
    let (mut sum, mut cnt) = ([0u64; 3], 0u64);
    for i in 0..n {
        if filled[i] {
            for c in 0..3 {
                sum[c] += rgba[i * 4 + c] as u64;
            }
            cnt += 1;
        }
    }
    for _ in 0..passes {
        let mut next = filled.clone();
        let mut any = false;
        for y in 0..res {
            for x in 0..res {
                let i = y * res + x;
                if filled[i] {
                    continue;
                }
                let (mut acc, mut k) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= res as i32 || ny >= res as i32 {
                        continue;
                    }
                    let j = ny as usize * res + nx as usize;
                    if filled[j] {
                        for c in 0..3 {
                            acc[c] += rgba[j * 4 + c] as u32;
                        }
                        k += 1;
                    }
                }
                if k > 0 {
                    for c in 0..3 {
                        rgba[i * 4 + c] = (acc[c] / k) as u8;
                    }
                    next[i] = true;
                    any = true;
                }
            }
        }
        filled = next;
        if !any {
            break;
        }
    }
    if cnt > 0 {
        for i in 0..n {
            if !filled[i] {
                for c in 0..3 {
                    rgba[i * 4 + c] = (sum[c] / cnt) as u8;
                }
            }
        }
    }
}

pub(crate) fn flat_layer(rgba: [u8; 4], res: u32) -> Vec<u8> {
    rgba.iter().copied().cycle().take((res * res * 4) as usize).collect()
}

pub(crate) fn decode_png(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = dec.read_info()?;
    let mut buf = vec![0u8; r.output_buffer_size().ok_or_else(|| anyhow!("png too large"))?];
    let info = r.next_frame(&mut buf)?;
    let px = (info.width * info.height) as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..px * 4].to_vec(),
        png::ColorType::Rgb => buf[..px * 3].chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => buf[..px * 2].chunks_exact(2).flat_map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        png::ColorType::Grayscale => buf[..px].iter().flat_map(|&g| [g, g, g, 255]).collect(),
        other => bail!("png colour type {other:?}"),
    };
    Ok((info.width as usize, info.height as usize, rgba))
}

impl PropLibrary {
    /// The cache key of the library: version, the JS export, the GLBs' digests.
    pub fn key(js: &JsProps) -> String {
        Self::key_with(js, &crate::props_lib2::LibExtras::default(), [0.0; 4])
    }

    /// the key over every input (the ez-tree bake's street forms, the sign atlases, the overhead export, the domes).
    pub fn key_with(js: &JsProps, x: &crate::props_lib2::LibExtras, dome: [f32; 4]) -> String {
        Self::key_for_surfaces(js, x, dome, eo_kit::clutter::continuous_surfaces())
    }

    fn key_for_surfaces(js: &JsProps, x: &crate::props_lib2::LibExtras, dome: [f32; 4], continuous: bool) -> String {
        Self::key_for_inputs(
            js,
            x,
            dome,
            continuous,
            eo_props::ground_plants::switches(),
            eo_landmarks::ground_cover::corridor_grass(),
        )
    }

    fn key_for_inputs(
        js: &JsProps,
        x: &crate::props_lib2::LibExtras,
        dome: [f32; 4],
        continuous: bool,
        gp_switches: u32,
        corridor_grass: bool,
    ) -> String {
        use sha2::Digest;
        let mut h = sha2::Sha256::new();
        h.update(PROPS_LIB_VERSION.as_bytes());
        h.update(eo_props::data::PROPS_JS_GZ);
        h.update(include_bytes!("props_lib.rs"));
        h.update(include_bytes!("props_lib2.rs"));
        if continuous {
            h.update(b"continuous-revolved-surfaces");
        }
        if crate::pbr_pipeline::edge_bevel() {
            h.update(b"edge-bevel-props-v2");
        }
        if crate::pbr_pipeline::smooth_uv() {
            h.update(b"smooth-uv-curv-v1");
        }
        if crate::pbr_pipeline::tag_materials() {
            h.update(b"tag-materials-v1");
        }
        if eo_props::overhead::chinatown() {
            h.update(b"grant-lamp");
            h.update(eo_props::furniture::data::FURNITURE_JS_GZ);
        }
        // the procedural furniture kinds (and whether they draw: `--no-furniture-models`).
        h.update(include_bytes!("props_lib2/furniture_models.rs"));
        h.update(include_bytes!("props_lib2/vegetation_models.rs"));
        if crate::rigid_vegetation::foliage_enabled() {
            h.update(b"foliage-clump-blades-v1");
        }
        h.update(include_bytes!("props_lib2/park_botanical_atlas.rs"));
        // the vegetation atlas (big layer 0, cooked into the library): its provenance's digest
        // and the export's entry naming it, so a new atlas re-keys the library.
        h.update(VEGETATION_PROVENANCE.as_bytes());
        h.update(js.consts["vegetationAtlas"].to_string().as_bytes());
        h.update(include_bytes!("props_lib2/conservatory_models.rs"));
        if x.cycle_verge && !x.bed_edges { h.update(b"cycle clipped sod"); }
        if x.polo_hedge { h.update(include_bytes!("props_lib2/tea_tree.rs")); }
        if x.verge_life {
            h.update(include_bytes!("props_lib2/conservatory_models/verge_life.rs"));
            // (its wood is drawn by the one procedural-wood path)
            h.update(include_bytes!("props_lib2/wood.rs"));
            // (`--ivy-albedo`, `--verge-bark`) the ground-plants table's ivy row and the
            // coastal trees' bark tints the verge reads (its bark cell is props-js
            // `vegetationAtlas.bark`, hashed above).
            h.update(eo_props::ground_plants::species::TABLE_JSON.as_bytes());
            h.update(include_bytes!("../../eo-props/src/eztree/coastal.rs"));
        }
        if x.turf_fibres { h.update(b"worn turf clusters"); }
        if x.bank_flowers { h.update(include_bytes!("props_lib2/monkeyflower.rs")); }
        if x.switchback_plants {
            h.update(b"switchback-plants-v1");
            h.update(include_bytes!("props_lib2/switchback_plants.rs"));
            if eo_props::bed_variety::on() {
                h.update(b"bed-variety-heads-v1");
            }
        }
        h.update([x.bedding as u8, x.bed_edges as u8, x.park_birds as u8, x.bank_flowers as u8]);
        h.update(include_bytes!("park_tree_mesh.rs"));
        h.update([crate::park_tree_mesh::wind_forms() as u8]);
        h.update([crate::props_lib2::furniture_models::enabled() as u8]);
        // the meadow's materials follow `--no-blade-shading` (vegetation_models.rs).
        h.update([eo_landmarks::vegetation::grass2().blade_shading as u8]);
        // the near-plant detail pass (`--no-plant-detail` and its parts; vegetation_models.rs, verge_life.rs).
        h.update(eo_landmarks::vegetation::plant_detail().key());
        // (`--plant-bark`, opt-in) the willow's, the verge's and the tea tree's wood on the one
        // wood path and its measured bark classes (off: nothing added here).
        if eo_landmarks::vegetation::plant_detail().plant_bark {
            h.update(b"plant-bark-v1");
            h.update(include_bytes!("props_lib2/wood.rs"));
        }
        // (`--crown-rim`) the trees' opened crowns (off: the key as before).
        if crate::crown_rim::on() {
            h.update(b"crown-rim-v1");
            h.update(include_bytes!("crown_rim.rs"));
        }
        // (`--leaf-size`) the split near cards (off: the key as before).
        if crate::leaf_size::on() {
            h.update(b"leaf-size-v1");
            h.update(include_bytes!("leaf_size.rs"));
        }
        // (`--twig-groups`) the near cards on twigs (off: the key as before).
        if crate::twig_groups::on() {
            h.update(b"twig-groups-v1");
            h.update(include_bytes!("twig_groups.rs"));
        }
        // the Dolores stout fan palms' skirts follow `--no-dolores-palm-records` (vegetation_models.rs; off: the key as before).
        if eo_landmarks::vegetation::dolores_palm_records() {
            h.update(b"dolores-palm-records-v1");
        }
        // (coyote brush's near leaves only with them: off, the key as before. Their colour
        // follows the atlas, already keyed above.)
        if eo_landmarks::vegetation::plant_detail().shrub_leaves {
            h.update(include_bytes!("props_lib2/vegetation_models/shrub_leaves.rs"));
        }
        // (`--open-scrub`, opt-in) off: the key as before.
        if crate::props_lib2::vegetation_models::open_scrub() {
            h.update(b"open-scrub-v1");
        }
        // the scrub's models follow the flora pass (`--no-scrub-species`, vegetation_models.rs).
        h.update([eo_landmarks::flora::flora().species as u8]);
        // (and their species' forms and colours, eo_landmarks::flora::SPECIES).
        h.update(include_bytes!("../../eo-landmarks/src/flora.rs"));
        // the rear-yard fence's model only with `--yard-detail` (off: the key as before).
        if eo_props::yards::enabled() {
            h.update(include_bytes!("props_yards.rs"));
        }
        // the yards' objects only with them (off: the key as before).
        if eo_props::yards::items_enabled() {
            h.update(include_bytes!("props_lib2/yard_items.rs"));
        }
        // the backs' stairs, doors and downspouts only with them (off: the key as before).
        if eo_props::yards::backs_enabled() {
            h.update(include_bytes!("props_lib2/yard_backs.rs"));
        }
        // the ground plants only with one of their switches (off: the key as before): which,
        // and everything that grows them.
        if gp_switches != 0 {
            h.update(b"ground-plants");
            h.update(gp_switches.to_le_bytes());
            if corridor_grass {
                h.update(b"corridor-grass-v1");
            }
            h.update(include_bytes!("props_lib2/ground_plant_models.rs"));
            h.update(include_bytes!("../../eo-props/src/ground_plants/generator.rs"));
            h.update(include_bytes!("../../eo-props/src/ground_plants/mod.rs"));
            h.update(include_bytes!("../../eo-props/src/ground_plants/rng.rs"));
            h.update(include_bytes!("../../eo-props/src/ground_plants/species.rs"));
            h.update(include_bytes!("../../eo-props/src/ground_plants/placement.rs"));
            h.update(eo_props::ground_plants::species::TABLE_JSON.as_bytes());
        }
        for p in js.street_props.values() {
            h.update(p.sha256.as_bytes());
        }
        // (signal models) the lens and face images the signal models' heads are lit through.
        if let Some(s) = js.street_prop("signalHead").ok().and_then(|p| eo_props::signal_models::active().filter(|s| s.is_mine(p))) {
            h.update(s.lenses.file.sha256.as_bytes());
            h.update(s.ped_faces.file.sha256.as_bytes());
        }
        // (`--wall-meter-model`) the Blender PG&E wall meter GLBs (surface + recessed) when enabled.
        if let Some(wm) = eo_props::wall_meter::active() {
            h.update(b"wall-meter-v2");
            h.update(wm.prop.sha256.as_bytes());
            h.update(wm.recessed.sha256.as_bytes());
        }
        // Embarcadero & Ferry Building hero street props (`embarcadero-props-v1.provenance.json`).
        if let Some(emb) = eo_props::embarcadero_props::cached() {
            h.update(b"embarcadero-props-v4-ferry-heroes-4k");
            h.update(emb.lamp.sha256.as_bytes());
            h.update(emb.cafe_patio.sha256.as_bytes());
            h.update(emb.tree_grate.sha256.as_bytes());
            h.update(emb.great_seal.sha256.as_bytes());
            h.update(emb.market_stall.sha256.as_bytes());
            h.update(emb.departures_sign.sha256.as_bytes());
            h.update(emb.bay_patio.sha256.as_bytes());
            h.update(emb.bronze_plaque.sha256.as_bytes());
            h.update(emb.gourmet_counter.sha256.as_bytes());
            h.update(emb.bistro_set.sha256.as_bytes());
        }
        // Chinatown 4K hero dragon streetlight (`chinatown-props-v1.provenance.json`) when enabled.
        if eo_props::overhead::chinatown()
            && (crate::pbr_pipeline::tag_materials() || crate::look::shader_features().photoreal)
        {
            if let Some(lamp) = eo_props::overhead::cached_chinatown_lamp() {
                h.update(b"chinatown-props-v1-4k-hero");
                h.update(lamp.sha256.as_bytes());
            }
        }
        // (`--vlog-street-assets`) SF street-vlog 4K hero props (`sf-vlog-props-v1.provenance.json`),
        // hashed strictly when requested so default `medium` keeps its `.eopl` cache key intact.
        if x.vlog_street_assets {
            h.update(b"vlog-street-assets-v2");
            if let Some(vlog) = eo_assets::vlog_props::cached() {
                for entry in vlog.all_entries() {
                    h.update(entry.sha256.as_bytes());
                }
            }
        }
        // (`--street-props-4k`) 10 Cycles-baked 4K PBR recurring sidewalk hero upgrades,
        // hashed strictly when requested so default `medium` keeps its `.eopl` cache key intact.
        if x.street_props_4k {
            h.update(b"street-props-4k-v2");
            if let Some(p4k) = eo_assets::street_props_4k::cached() {
                for entry in p4k.all_entries() {
                    h.update(entry.sha256.as_bytes());
                }
            }
        }
        h.update(bytemuck::cast_slice(&dome));
        if let Some(ez) = x.ez {
            for ((sp, form), m) in &ez.street {
                h.update(sp.as_bytes());
                h.update(format!("{form:?}").as_bytes());
                h.update(bytemuck::cast_slice(&m.mesh.positions));
                h.update(bytemuck::cast_slice(&m.mesh.colors));
                h.update(bytemuck::cast_slice(&m.mesh.indices));
            }
        }
        if let Some(ez) = x.ez {
            // the coastal species' and the yards' garden species' builds (vegetation_models.rs).
            for id in eo_props::eztree::COASTAL_TREES.iter().chain(eo_props::eztree::COASTAL_SHRUBS.iter()).chain(eo_props::eztree::GARDEN_SHRUBS.iter()).chain(eo_props::eztree::GARDEN_TREES.iter()) {
                for tier in ["near", "coarse", "distant"] {
                    if let Some(m) = ez.get(id, tier, 0) {
                        h.update(id.as_bytes());
                        h.update(bytemuck::cast_slice(&m.positions));
                        h.update(bytemuck::cast_slice(&m.colors));
                        h.update(bytemuck::cast_slice(&m.indices));
                    }
                }
            }
        }
        if x.ez.is_some() && eo_props::crown_light::enabled() {
            // (`--leaf-light`) the parks' and hills' trees carry their crowns' light too.
            h.update(b"woodland-light");
            h.update(include_bytes!("props_lib2/woodland_light.rs"));
            h.update(include_bytes!("props_lib2/leaf_light.rs"));
            h.update(include_bytes!("../../eo-props/src/crown_light.rs"));
        }
        if let Some(s) = x.signs {
            h.update(&s.faces.rgba);
            h.update(bytemuck::cast_slice(&s.faces.tiles));
            h.update(&s.printed.rgba);
        }
        if let Some(oh) = x.overhead {
            h.update(eo_props::overhead::OVERHEAD_JS_GZ);
            // (sign legends, `--no-sign-legends` off) the stacks' faces, sizes and heights
            // (off: the key as before).
            if oh.sign_variants.iter().any(|v| v.plates.iter().any(|p| p.legend.is_some())) {
                h.update(b"sign-legends");
                h.update(format!("{:?}", oh.sign_variants).as_bytes());
            }
        }
        // The stand-ins (`LibExtras::stand_ins`) only when on: off, the key is over the same
        // inputs as before the switch (its source bytes above changed with it anyway).
        if x.stand_ins {
            h.update(b"stand-ins");
            // (the stand-in palm's fronds kept: a library cooked before is stale)
            h.update(b"stand-in-palm-guard");
        }
        // (`--grown-palms`) the records and the grower, only when on.
        if eo_props::palm_kinds::enabled() {
            h.update(b"grown-palms");
            h.update(eo_props::palm_kinds::DATA.as_bytes());
            h.update(include_bytes!("props_lib2/vegetation_models/grown_palm.rs"));
        }
        // (`--luminaires`) the lamps' glass split out only when on (off: the key as before).
        if x.luminaires {
            h.update(b"luminaires");
            // the poles' cobra arms' glass only when given (`--no-pole-lamps`: the key as before)
            if let Some(m) = x.arm_lamp_m {
                h.update(b"arm-lamps");
                h.update(&m.to_le_bytes());
            }
        }
        // The crown cores (`LibExtras::tree_crowns`) likewise only when on, with the code that
        // builds them from the cooked forms (props_lib2.rs `crown_core`, not in the ez cook's key).
        // (`--species-lod`) each species' own window and far forms, only when on.
        if x.species_lod {
            h.update(b"species-lod");
        }
        // (`--canopy-shade`) the street trees' forms carry their covers
        if crate::canopy::measured() {
            h.update(b"sprig-cover");
            h.update(include_bytes!("canopy.rs"));
            h.update(include_bytes!("canopy/sprig_cover.rs"));
        }
        if crate::props_lib2::tree_volume::enabled() {
            h.update(b"tree-volume");
            h.update(include_bytes!("props_lib2/tree_volume.rs"));
        }
        if eo_props::survey_models::natural_leaves() {
            h.update(b"natural-leaves-v1");
            h.update(include_bytes!("../../eo-props/src/eztree/sprigs.rs"));
        }
        if eo_props::survey_models::enabled() {
            // The manifest digest keys the packed models without growing meshes on a cache hit.
            h.update(b"survey-trees");
            h.update(include_bytes!("props_lib2/survey_models.rs"));
            h.update(eo_props::survey_models::source_hash().as_bytes());
            if eo_props::crown_light::enabled() {
                h.update(b"leaf-light");
                h.update(include_bytes!("props_lib2/leaf_light.rs"));
                h.update(include_bytes!("../../eo-props/src/crown_light.rs"));
            }
            if eo_props::survey_models::natural_leaves() {
                h.update(survey_models::SPRAY_PROVENANCE.as_bytes());
            }
        }
        if x.tree_crowns {
            h.update(b"tree-crowns");
            h.update(include_bytes!("../../eo-props/src/eztree/crown.rs"));
        }
        // (`--arbor`) the arbor trees only when given (off: the key as before), with their cards'
        // provenance (the atlases' digests) and their forms; (`--leaf-pbr`) the leaf optics.
        if let Some(a) = x.arbor {
            h.update(b"arbor");
            h.update(include_bytes!("props_lib2/arbor_models.rs"));
            h.update(eo_props::arbor::cards_provenance().as_bytes());
            for f in a.forms.iter().flatten() {
                h.update(bytemuck::cast_slice(&f.mesh.positions));
                h.update(bytemuck::cast_slice(&f.mesh.colors));
                h.update(bytemuck::cast_slice(&f.mesh.uvs));
                h.update(bytemuck::cast_slice(&f.mesh.indices));
                // the side channels the upload writes (card ids, sky visibility, card layers)
                h.update(&f.side.card_id);
                h.update(&f.side.vis_sky);
                h.update(&f.side.layer);
            }
            if x.leaf_pbr {
                h.update(b"leaf-pbr");
            }
            // (`--grown-trees`) the hero levels only when given (off: the key as before)
            if let Some(hs) = x.heroes {
                h.update(b"grown-trees");
                h.update(include_bytes!("props_lib2/arbor_hero.rs"));
                h.update(include_bytes!("../../eo-props/src/arbor/hero3.rs"));
                h.update(include_bytes!("../../eo-props/src/arbor/trunk_params.rs"));
                h.update(eo_props::arbor::hero3::LEAVES_PROVENANCE.as_bytes());
                h.update(eo_props::arbor::hero3::encode(hs));
            }
        }
        // (`--tree-impostors`) the street trees' camera end only when on (off: the key as before).
        if x.tree_impostors {
            h.update(b"tree-impostors");
        }
        // The boats only when drawn (`--no-boats`: the key over the inputs before them).
        if let Some(bodies) = x.boats {
            h.update(b"boat-pbr-atlas-v2");
            for l in bodies.iter().flat_map(|b| b.lods.iter()) {
                h.update(l.sha256.as_bytes());
            }
        }
        if let Some(interiors) = x.boat_interiors {
            h.update(b"boat-interiors-v1");
            for model in interiors {
                h.update(model.sha256.as_bytes());
            }
        }
        // The sign plates' models only when given (`--no-sign-models`: the key as before).
        if let Some(signs) = x.sign_models {
            h.update(b"sign-models");
            h.update(signs.post_radius_m.to_le_bytes());
            for f in &signs.faces {
                h.update(f.face_index.to_le_bytes());
                h.update(bytemuck::cast_slice(&f.frame_m));
                for v in &f.variants {
                    h.update(v.name.as_bytes());
                    for l in &v.lods {
                        h.update(l.sha256.as_bytes());
                    }
                }
            }
        }
        // The arm name signs only when given (`--no-arm-name-signs`: the key as before).
        if let Some(n) = x.name_signs {
            h.update(b"arm-name-signs");
            for l in &n.legends {
                h.update(l.as_bytes());
            }
            h.update(&n.rgba);
            h.update(bytemuck::cast_slice(&n.tiles));
            // (`--no-name-sign-matte` off) the faces' sheeting roughness rides their colours' alpha
            if n.colours.iter().any(|c| c[3] != 1.0) {
                h.update(b"arm-name-signs-matte");
                h.update(bytemuck::cast_slice(&n.colours));
            }
        }
        // The signal poles' models only when given (`--no-signal-poles`: the key as before).
        if let Some(sp) = x.signal_poles {
            h.update(b"signal-poles");
            for l in sp.parts.iter().flatten() {
                h.update(l.sha256.as_bytes());
            }
            // the street lights on the mast poles only when on (`--no-signal-luminaires`: the key as before)
            if x.pole_lamps {
                h.update(b"signal-pole-lamps");
            }
            // the rising arms drawn as far as the poles only when on (`--no-arm-far`: the key as before)
            if x.rising_arm_far {
                h.update(b"signal-rising-arm-far");
            }
        }
        h.finalize().iter().take(12).map(|b| format!("{b:02x}")).collect()
    }

    pub fn load(repo: &Path, js: &JsProps, lens_dia_m: f64, cache_dir: Option<&Path>) -> Result<Self> {
        Self::load_full(repo, js, lens_dia_m, &crate::props_lib2::LibExtras::default(), [0.0; 4], cache_dir)
    }

    /// the library with the furniture kinds, the ez-tree trees, the sign atlases and the overhead.
    /// `dome`: `DETECTABLE_WARNING_PAD` (base diameter, height, pitch max, depth), from `caMetric`.
    pub fn load_full(repo: &Path, js: &JsProps, lens_dia_m: f64, x: &crate::props_lib2::LibExtras, dome: [f32; 4], cache_dir: Option<&Path>) -> Result<Self> {
        // A checkout without some prop files cooks (and caches) a library of its own.
        let boat_files = x.boats.unwrap_or_default().iter().flat_map(|b| b.lods.iter());
        let boat_interiors = x.boat_interiors.unwrap_or_default();
        let sign_files = x.sign_models.iter().flat_map(|s| s.faces.iter().flat_map(|f| f.variants.iter().flat_map(|v| v.lods.iter())));
        let pole_files = x.signal_poles.iter().flat_map(|s| s.parts.iter().flatten());
        let absent: String = js.street_props.values().chain(boat_files).chain(boat_interiors).chain(sign_files).chain(pole_files).map(|p| if repo.join(&p.path).is_file() { '1' } else { '0' }).collect();
        let tag = if absent.contains('0') { format!("-{absent}") } else { String::new() };
        let path = cache_dir.map(|d| d.join("props").join(format!("{}{tag}.eopl", Self::key_with(js, x, dome))));
        if let Some(p) = &path {
            let sprays = eo_props::survey_models::enabled() && eo_props::survey_models::natural_leaves();
            if let Ok(mut l) = Self::read_cache(p)
                && (!sprays || survey_models::has_sprays(&l.big_layers, &l.materials))
                && (!sprays || !eo_props::survey_models::leaf_geometry()
                    || survey_models::complete_close_slots(&l.models, eo_props::survey_models::model_count()?, l.meshes.len()))
            {
                if sprays {
                    survey_models::read_sprays(repo)?;
                }
                l.hero_repo = Some(repo.to_path_buf());
                l.hero_cache = cache_dir.map(Path::to_path_buf);
                return Ok(l);
            }
        }
        let mut lib = Self::cook_full(repo, js, lens_dia_m, x, dome)?;
        lib.hero_cache = cache_dir.map(Path::to_path_buf);
        if let Some(p) = &path {
            if let Err(e) = lib.write_cache(p) {
                eprintln!("props: library cache not written ({e:#})");
            }
        }
        Ok(lib)
    }

    /// Cook the library. `lens_dia_m`: `caMetric('signal-lens-size', 'circularNewFaces')`.
    pub fn cook(repo: &Path, js: &JsProps, lens_dia_m: f64) -> Result<Self> {
        Self::cook_full(repo, js, lens_dia_m, &crate::props_lib2::LibExtras::default(), [0.0; 4])
    }

    /// `cook` with the extras (see `load_full`).
    pub fn cook_full(repo: &Path, js: &JsProps, lens_dia_m: f64, extras: &crate::props_lib2::LibExtras, dome: [f32; 4]) -> Result<Self> {
        let num = |g: &str, k: &str| js.num(g, k) as f32;
        let mut layers: Vec<[Vec<u8>; 3]> = vec![];
        let mut big_layers: Vec<Vec<u8>> = vec![];
        let flat_n = flat_layer([128, 128, 255, 255], AUX_RES);
        let flat_orm = flat_layer([255, 255, 0, 255], AUX_RES);
        layers.push([flat_layer([255, 255, 255, 255], ALBEDO_RES), flat_n.clone(), flat_orm.clone()]);
        let mut materials: Vec<PropMaterial> = vec![];
        let mt = &mut materials;
        let mut mat = |base: [u8; 3], rough: f32, metal: f32, flags: u32, layer: i32| push_mat(mt, base, rough, metal, flags, layer);
        // Base colours are vertex colours (sRGB); the material carries response.
        let white = [255u8, 255, 255];
        // The JS `hardwareMaterial` (traffic-signal-heads.js): roughness 0.62, metalness 0.3.
        let m_metal = mat(white, 0.62, 0.3, 0, 0); // signal poles, arms, sign pipe
        let m_paint = mat(white, 0.6, 0.1, 0, 0); // painted housings
        // Sheeting on the face; the bare sheet behind is coloured in the shader.
        let m_plate = mat(white, 0.5, 0.0, P_PLATE, 0);
        let m_pad = mat(white, 0.8, 0.0, 0, 0);
        let m_bark = mat(white, 0.9, 0.0, P_TEX | P_BIG, -1); // layer set below // props2: big array
        let m_leaf = mat(white, 0.7, 0.0, P_TEX | P_CUT | P_BIG | P_LEAF, -1);
        let m_lens: Vec<u32> = (0..3).map(|k| mat([10, 10, 10], 0.2, 0.0, P_LENS | ((k as u32) << P_LENS_SHIFT), 0)).collect();
        let m_hand = mat([20, 20, 20], 0.3, 0.0, P_PED_HAND, 0);
        let m_walk = mat([20, 20, 20], 0.3, 0.0, P_PED_WALK, 0);
        let mut missing = vec![];
        let mut sources = vec![];
        let glb_layer = |name: &str, layers: &mut Vec<[Vec<u8>; 3]>, sources: &mut Vec<String>, missing: &mut Vec<String>| -> Option<(Glb, i32)> {
            let prop = js.street_prop(name).ok()?;
            match read_glb(repo, prop) {
                Ok(g) => {
                    let map = |k: usize, res: u32, default: &Vec<u8>| match &g.maps[k] {
                        Some((w, h, rgb)) => resample(*w, *h, rgb, rgb.len() / (w * h), res),
                        None => default.clone(),
                    };
                    let white_a = flat_layer([255; 4], ALBEDO_RES);
                    layers.push([map(0, ALBEDO_RES, &white_a), map(1, AUX_RES, &flat_n), map(2, AUX_RES, &flat_orm)]);
                    sources.push(format!("{name}: {} (sha256 {})", prop.path, &prop.sha256[..12]));
                    Some((g, layers.len() as i32 - 1))
                }
                Err(e) => {
                    missing.push(format!("{name}: {} ({e:#})", prop.path));
                    None
                }
            }
        };
        // Vegetation atlas (albedo + alpha) at its own 2048 px: big layer 0. // props2
        let atlas = &js.consts["vegetationAtlas"];
        let atlas_path = repo.join("public").join(atlas["url"].as_str().unwrap_or("assets/vegetation/ez-vegetation-atlas-v1.png"));
        let mut source = atlas_path.display().to_string();
        let decoded = read_vegetation_atlas(&atlas_path, |note| {
            missing.push(note);
            if crate::rigid_vegetation::foliage_enabled() {
                source = format!("built-in {source}");
            }
        });
        let atlas_ok = match decoded {
            Ok((w, h, rgba)) => {
                let mut l = if w == BIG_RES as usize && h == BIG_RES as usize { rgba } else { resample(w, h, &rgba, 4, BIG_RES) };
                dilate_colour(&mut l, BIG_RES as usize, 16); // no pale fringes in the mips
                big_layers.push(l);
                sources.push(format!("vegetation atlas: {source}"));
                true
            }
            Err(e) if crate::rigid_vegetation::foliage_enabled() => return Err(e),
            Err(e) => {
                missing.push(format!("vegetation atlas {} ({e:#}): trees draw untextured", atlas_path.display()));
                big_layers.push(flat_layer([255; 4], BIG_RES));
                false
            }
        };
        materials[m_bark as usize].layer = 0;
        materials[m_leaf as usize].layer = 0;
        if !atlas_ok {
            materials[m_leaf as usize].flags = 0;
            materials[m_bark as usize].flags = 0;
        }
        // the sign faces (big layer 1) and the printed picket faces (big layer 2, at x 0..256).
        match extras.signs {
            Some(s) => {
                let mut f = if s.faces.width == BIG_RES && s.faces.height == BIG_RES { s.faces.rgba.clone() } else { resample(s.faces.width as usize, s.faces.height as usize, &s.faces.rgba, 4, BIG_RES) };
                dilate_colour(&mut f, BIG_RES as usize, 8);
                // (the arm name signs) their cells in the face atlas's free rows
                if let Some(n) = extras.name_signs.filter(|_| s.faces.width == BIG_RES && s.faces.height == BIG_RES) {
                    let row = (BIG_RES * 4) as usize;
                    let start = n.y0 as usize * row;
                    f[start..start + n.rgba.len()].copy_from_slice(&n.rgba);
                    sources.push(format!("arm name signs: {} D3-1 faces in the sign face atlas from row {}", n.legends.len(), n.y0));
                }
                big_layers.push(f);
                let mut p = flat_layer([255; 4], BIG_RES);
                let (pw, ph) = (s.printed.width.min(BIG_RES) as usize, s.printed.height.min(BIG_RES) as usize);
                for y in 0..ph {
                    let src = &s.printed.rgba[y * s.printed.width as usize * 4..][..pw * 4];
                    p[y * BIG_RES as usize * 4..][..pw * 4].copy_from_slice(src);
                }
                big_layers.push(p);
                sources.push("sign faces and printed faces: eo_props::sign_atlas (system fonts at run time)".into());
            }
            None => {
                big_layers.push(flat_layer([255; 4], BIG_RES));
                big_layers.push(flat_layer([255; 4], BIG_RES));
            }
        }
        let head = glb_layer("signalHead", &mut layers, &mut sources, &mut missing);
        let palm = glb_layer("palm", &mut layers, &mut sources, &mut missing);
        let palm_far = glb_layer("palmFar", &mut layers, &mut sources, &mut missing);
        // (eo_props::signal_models, `--no-signal-models`) the modelled heads: their lens and
        // face images as two layers; the lenses and the pedestrian face are lit through them.
        let sig = js.street_prop("signalHead").ok().and_then(|p| eo_props::signal_models::active().filter(|s| s.is_mine(p)));
        let mut sig_layers = None;
        if let Some(s) = sig.filter(|_| head.is_some()) {
            match (signal_image(repo, &s.lenses), signal_image(repo, &s.ped_faces)) {
                (Ok(l), Ok(f)) => {
                    layers.push([l, flat_n.clone(), flat_orm.clone()]);
                    layers.push([f, flat_n.clone(), flat_orm.clone()]);
                    sources.push(format!("signal lenses and pedestrian faces: {}, {}", s.lenses.file.path, s.ped_faces.file.path));
                    sig_layers = Some((layers.len() as i32 - 2, layers.len() as i32 - 1));
                }
                (a, b) => missing.push(format!("signal images ({:#}): the lenses and faces draw flat", a.err().or(b.err()).unwrap_or_else(|| anyhow!("?")))),
            }
        }
        let ped = sig_layers.and_then(|_| glb_layer("pedHead", &mut layers, &mut sources, &mut missing));
        if let Some((lens_layer, _)) = sig_layers {
            for &k in &m_lens {
                materials[k as usize].flags |= P_TEX;
                materials[k as usize].layer = lens_layer;
            }
        }
        let m_ped_face = sig_layers.map(|(_, face_layer)| push_mat(&mut materials, [20, 20, 20], 0.3, 0.0, P_PED_HAND | P_PED_WALK | P_TEX, face_layer));
        let sig_row = |k: &str, f: &str| sig.and_then(|s| s.rows.get(k)).and_then(|r| r[f].as_f64()).map(|v| v as f32);

        let mut b = Builder::default();
        let mut meshes: Vec<GpuPropMesh> = vec![];
        let finish = |b: &mut Builder, materials: &[PropMaterial], meshes: &mut Vec<GpuPropMesh>, all_v: &mut Vec<PropVertex>, all_i: &mut Vec<u32>| -> u32 {
            b.bake_solid_prop_mesh(Some(materials));
            let base_vertex = all_v.len() as i32;
            all_v.append(&mut b.v);
            let first = all_i.len() as u32;
            let count = b.opaque.len() as u32;
            all_i.append(&mut b.opaque);
            let cut_first = all_i.len() as u32;
            let cut_count = b.cut.len() as u32;
            all_i.append(&mut b.cut);
            meshes.push(GpuPropMesh { first, count, cut_first, cut_count, base_vertex, ..Default::default() });
            meshes.len() as u32 - 1
        };
        let mut all_v: Vec<PropVertex> = vec![];
        let mut all_i: Vec<u32> = vec![];
        let hw = js.consts["signalHardwareColour"].as_u64().unwrap_or(0x2f3431) as u32;
        let grey = [(hw >> 16) as u8, (hw >> 8) as u8, hw as u8];
        let back = js.consts["plateBack"].as_u64().unwrap_or(0x9a9d9f) as u32;
        let zinc = [(back >> 16) as u8, (back >> 8) as u8, back as u8];
        let dark = srgb_hex("#2b2d2f");
        let r_top = num("signalHardware", "poleRadiusTopM");
        let r_base = num("signalHardware", "poleRadiusBaseM");
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; crate::props_lib2::RENDER_MODEL_COUNT.max(MODEL_COUNT)];
        let set = |models: &mut Vec<GpuPropModel>, m: Model, meshes: [u32; 3], lod: [f32; 4], center: [f32; 3], radius: f32, cast: u32| {
            models[m as usize] = GpuPropModel { meshes: [meshes[0], meshes[1], meshes[2], NONE], lod, center, radius, cast: [cast, 0, 0, 0] };
        };
        let bevel_on = crate::pbr_pipeline::edge_bevel();
        // Signal pole: unit height, scale.y = height (radii stay).
        for (lod, sides) in [if bevel_on { 24u32 } else { 12 }, 6].into_iter().enumerate() {
            b.cylinder([0.0; 3], 0.0, 1.0, r_base, r_top, sides, grey, m_metal, true);
            if lod == 0 {
                b.cylinder([0.0; 3], 0.0, 0.42 / 6.9, 0.26, 0.2, sides, grey, m_metal, true);
            }
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::SignalPole, [n - 2, n - 1, n - 1], [40.0, 160.0, 400.0, 400.0], [0.0, 0.5, 0.0], 0.6, 2);
        // Mast arm: unit length along +x.
        for sides in [if bevel_on { 24u32 } else { 8 }, 4] {
            let bb = b.v.len();
            b.cylinder([0.0; 3], 0.0, 1.0, 0.09, 0.06, sides, grey, m_metal, false);
            for v in &mut b.v[bb..] {
                // y-up cylinder -> +x arm.
                let [x, y, z] = v.pos;
                v.pos = [y, x, z];
                let [nx, ny, nz, w] = v.normal;
                v.normal = [ny, nx, nz, w];
            }
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::MastArm, [n - 2, n - 1, n - 1], [40.0, 160.0, 400.0, 400.0], [0.5, 0.0, 0.0], 0.6, 2);
        // Vehicle head: the JS GLB body (or a box), three lenses on its face. A modelled head
        // (eo_props::signal_models) draws its own lenses (its `lens_*` primitives) near; far, the
        // box on its backplate with the yellow border, the lens discs on it.
        let sig_head = sig_layers.is_some();
        let lens_r = if sig_head { sig_row("signalHead", "lensRadiusM").unwrap_or((lens_dia_m / 2.0) as f32) } else { (lens_dia_m / 2.0) as f32 };
        // A v2 head (eo_props::props_v2) gives its lens face: its visors reach past the lenses.
        let v2_face = js.street_prop("signalHead").ok().and_then(|p| eo_props::props_v2::active().filter(|v| v.is_v2(p)).and_then(|v| v.lens_face_z()));
        let given_face = if sig_head { sig_row("signalHead", "lensFaceZ").map(f64::from) } else { v2_face };
        let (face_z, mid_y) = match &head {
            Some((g, _)) if given_face.is_some() => {
                let (mut y0, mut y1) = (f32::MAX, f32::MIN);
                for p in &g.positions {
                    y0 = y0.min(p[1]);
                    y1 = y1.max(p[1]);
                }
                (given_face.unwrap_or_default() as f32 + 0.004, (y0 + y1) / 2.0)
            }
            Some((g, _)) => {
                let (mut zmax, mut y0, mut y1) = (f32::MIN, f32::MAX, f32::MIN);
                for p in &g.positions {
                    zmax = zmax.max(p[2]);
                    y0 = y0.min(p[1]);
                    y1 = y1.max(p[1]);
                }
                (zmax + 0.004, (y0 + y1) / 2.0)
            }
            None => (0.158, 0.0),
        };
        const LENS_PARTS: [&str; 3] = ["lens_red", "lens_amber", "lens_green"];
        for lod in 0..2 {
            match (&head, lod) {
                (Some((g, layer)), 0) => {
                    let m = glb_mat(&mut materials, *layer, g.pom_m);
                    let lens_of = |i: u32| if sig_head { LENS_PARTS.iter().position(|n| g.part(n).is_some_and(|(f, c)| i >= f && i < f + c)) } else { None };
                    let base = b.v.len() as u32;
                    for i in 0..g.positions.len() {
                        let mi = lens_of(i as u32).map_or(m, |k| m_lens[k]);
                        b.vert(g.positions[i], g.normals[i], g.uvs[i], white, mi);
                    }
                    for t in g.indices.chunks_exact(3) {
                        b.tri(false, base + t[0], base + t[1], base + t[2]);
                    }
                }
                _ => {
                    b.cuboid([-0.21, -0.56, -0.14], [0.21, 0.56, face_z - 0.004], dark, m_paint);
                    if let (true, Some((g, _))) = (sig_head, &head) {
                        // the backplate (the head's widest and tallest extent) and its border, in front of it
                        let (mut bw, mut bh) = (0.0f32, 0.0f32);
                        for p in &g.positions {
                            bw = bw.max(p[0].abs());
                            bh = bh.max(p[1].abs());
                        }
                        let (z0, z1) = (sig_row("signalHead", "backplateBackZM").unwrap_or(-0.066), sig_row("signalHead", "backplateFrontZM").unwrap_or(-0.06));
                        let bd = sig_row("signalHead", "backplateBorderIn").unwrap_or(2.0) * 0.0254;
                        b.cuboid([-bw, mid_y - bh, z0], [bw, mid_y + bh, z1], dark, m_paint);
                        let y = SIGNAL_BORDER_YELLOW;
                        let zb = [z1, z1 + 0.0015];
                        b.cuboid([-bw, mid_y + bh - bd, zb[0]], [bw, mid_y + bh, zb[1]], y, m_paint);
                        b.cuboid([-bw, mid_y - bh, zb[0]], [bw, mid_y - bh + bd, zb[1]], y, m_paint);
                        b.cuboid([-bw, mid_y - bh + bd, zb[0]], [-bw + bd, mid_y + bh - bd, zb[1]], y, m_paint);
                        b.cuboid([bw - bd, mid_y - bh + bd, zb[0]], [bw, mid_y + bh - bd, zb[1]], y, m_paint);
                    }
                }
            }
            if sig_head && lod == 0 {
                finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                continue;
            }
            for (k, dy) in [0.35f32, 0.0, -0.35].into_iter().enumerate() {
                let sides = if lod == 0 { 16 } else { 8 };
                // mapped 0..1 across the lens (v down, glTF's), as a modelled head's lenses
                let c = b.vert([0.0, mid_y + dy, face_z], [0.0, 0.0, 1.0], [0.5, 0.5], white, m_lens[k]);
                let ring = b.v.len() as u32;
                for i in 0..=sides {
                    let a = i as f32 / sides as f32 * std::f32::consts::TAU;
                    b.vert([a.cos() * lens_r, mid_y + dy + a.sin() * lens_r, face_z], [0.0, 0.0, 1.0], [0.5 + 0.5 * a.cos(), 0.5 - 0.5 * a.sin()], white, m_lens[k]);
                }
                for i in 0..sides {
                    b.tri(false, c, ring + i, ring + i + 1);
                }
            }
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::SignalHead, [n - 2, n - 1, n - 1], [45.0, 220.0, 400.0, 400.0], [0.0, 0.0, 0.0], 0.8, 1);
        // Pedestrian head: housing + hand and person faces side by side (JS PED_HEAD size). A
        // modelled head (eo_props::signal_models): its housing and its face near, lit through
        // the face image; far, the box with that face.
        let (w, h, d) = (num("pedHead", "widthM"), num("pedHead", "heightM"), num("pedHead", "depthM"));
        match (&ped, m_ped_face) {
            (Some((g, layer)), Some(mf)) => {
                let m = glb_mat(&mut materials, *layer, g.pom_m);
                let face = g.part("ped_face");
                let on_face = |i: u32| face.is_some_and(|(f, c)| i >= f && i < f + c);
                let (mut fw, mut fh) = (0.0f32, 0.0f32);
                let base = b.v.len() as u32;
                for i in 0..g.positions.len() {
                    let f = on_face(i as u32);
                    if f {
                        fw = fw.max(g.positions[i][0].abs() * 2.0);
                        fh = fh.max(g.positions[i][1].abs() * 2.0);
                    }
                    b.vert(g.positions[i], g.normals[i], g.uvs[i], white, if f { mf } else { m });
                }
                for t in g.indices.chunks_exact(3) {
                    b.tri(false, base + t[0], base + t[1], base + t[2]);
                }
                finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                b.cuboid([-w / 2.0, -h / 2.0, -d], [w / 2.0, h / 2.0, 0.0], dark, m_paint);
                b.quad_z([0.0, 0.0, 0.003], fw.min(w), fh.min(h), [0.0, 1.0, 1.0, 0.0], white, mf, false);
                finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                let n = meshes.len() as u32;
                set(&mut models, Model::PedHead, [n - 2, n - 1, n - 1], [45.0, 120.0, 220.0, 220.0], [0.0, 0.0, -0.1], 0.4, 1);
            }
            _ => {
                b.cuboid([-w / 2.0, -h / 2.0, -d], [w / 2.0, h / 2.0, 0.0], dark, m_paint);
                b.quad_z([-w / 4.0, 0.0, 0.003], w / 2.0 - 0.04, h - 0.06, [0.0, 0.0, 1.0, 1.0], white, m_hand, false);
                b.quad_z([w / 4.0, 0.0, 0.003], w / 2.0 - 0.04, h - 0.06, [0.0, 0.0, 1.0, 1.0], white, m_walk, false);
                finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                let n = meshes.len() as u32;
                set(&mut models, Model::PedHead, [n - 1, n - 1, n - 1], [45.0, 120.0, 220.0, 220.0], [0.0, 0.0, -0.1], 0.4, 1);
            }
        }
        // Sign post: the JS pipe (manifest shaft radius), unit height.
        let pipe = js.consts["signPostRadiusM"].as_f64().unwrap_or(0.03) as f32;
        for sides in [if bevel_on { 24u32 } else { 10 }, 5] {
            b.cylinder([0.0; 3], 0.0, 1.0, pipe, pipe, sides, zinc, m_metal, true);
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::SignPost, [n - 2, n - 1, n - 1], [35.0, 120.0, 180.0, 180.0], [0.0, 0.5, 0.0], 0.6, 1);
        // Sign plate: a unit quad (front +z, coloured by face in the shader; the back bare sheet), 3 mm thick.
        // alpha-tested (the face atlas's alpha is the outline).
        {
            let bb = b.opaque.len();
            b.cuboid([-0.5, -0.5, -0.003], [0.5, 0.5, 0.0], white, m_plate);
            let moved: Vec<u32> = b.opaque.drain(bb..).collect();
            b.cut.extend(moved);
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::SignPlate, [n - 1, n - 1, n - 1], [60.0, 120.0, 180.0, 180.0], [0.0, 0.0, 0.0], 0.75, 1);
        // Street tree (unit crown diameter 1, height 1): trunk + leaf cards, three levels.
        {
            let cells = &atlas["cells"];
            let cell = |name: &str| -> [f32; 4] {
                let c = &cells[name];
                // Atlas UVs are y-up (three's flipY); the PNG rows are y-down.
                [c["u0"].as_f64().unwrap_or(0.0) as f32, 1.0 - c["v1"].as_f64().unwrap_or(1.0) as f32, c["u1"].as_f64().unwrap_or(1.0) as f32, 1.0 - c["v0"].as_f64().unwrap_or(0.0) as f32]
            };
            let bark = &atlas["bark"];
            let bark_uv = [0.0f32, 1.0 - bark["v1"].as_f64().unwrap_or(0.246) as f32, 0.25, 1.0 - bark["v0"].as_f64().unwrap_or(0.004) as f32];
            let leaf = cell("oak");
            let trunk_col = [255u8, 255, 255];
            let leaf_col = [255u8, 255, 255];
            for (lod, cards) in [(0usize, 36usize), (1, 10), (2, 0)] {
                // Trunk to the crown base.
                if lod < 2 {
                    let bb = b.v.len();
                    b.cylinder([0.0; 3], 0.0, 0.55, 0.035, 0.022, if lod == 0 { 7 } else { 4 }, trunk_col, m_bark, false);
                    for v in &mut b.v[bb..] {
                        let u = v.uv[0] as f32 / 65535.0;
                        let t = v.uv[1] as f32 / 65535.0;
                        v.uv = uv16(bark_uv[0] + (bark_uv[2] - bark_uv[0]) * u, bark_uv[1] + (bark_uv[3] - bark_uv[1]) * t);
                    }
                }
                // Leaf cards: a deterministic Fibonacci shell inside the crown ellipsoid (centre 0.66, half height 0.34, radius 0.5).
                let add_card =|b: &mut Builder, c: [f32; 3], size: f32, yaw: f32, tilt: f32| {
                    let (s, co) = yaw.sin_cos();
                    let (ts, tc) = tilt.sin_cos();
                    let ax = [co * size / 2.0, 0.0, -s * size / 2.0];
                    let ay = [s * ts * size / 2.0, tc * size / 2.0, co * ts * size / 2.0];
                    let nrm = [c[0], (c[1] - 0.66) * 1.5, c[2]];
                    let base = b.v.len() as u32;
                    for (j, (fx, fy)) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().enumerate() {
                        let p = [c[0] + ax[0] * fx + ay[0] * fy, c[1] + ax[1] * fx + ay[1] * fy, c[2] + ax[2] * fx + ay[2] * fy];
                        let uv = [if j == 0 || j == 3 { leaf[0] } else { leaf[2] }, if j < 2 { leaf[3] } else { leaf[1] }];
                        b.vert(p, nrm, uv, leaf_col, m_leaf);
                    }
                    b.tri(true, base, base + 1, base + 2);
                    b.tri(true, base, base + 2, base + 3);
                };
                if lod < 2 {
                    let golden = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());
                    for i in 0..cards {
                        let t = (i as f32 + 0.5) / cards as f32;
                        let yv = 1.0 - 2.0 * t;
                        let r = (1.0 - yv * yv).sqrt();
                        let a = golden * i as f32;
                        let shell = 0.62 + 0.3 * ((i * 7 % 5) as f32 / 4.0);
                        let c = [a.cos() * r * 0.5 * shell, 0.66 + yv * 0.34 * shell, a.sin() * r * 0.5 * shell];
                        let size = if lod == 0 { 0.42 } else { 0.62 };
                        add_card(&mut b, c, size, a + 1.3, (i as f32 * 0.9).sin() * 0.6);
                    }
                } else if eo_props::survey_models::natural_leaves() {
                    // Last-resort distant form without the ez models. Two offset, inclined
                    // sprays keep the original four triangles without crossing at the stem.
                    add_card(&mut b, [-0.11, 0.62, 0.08], 0.80, 0.34, 0.19);
                    add_card(&mut b, [0.14, 0.71, -0.09], 0.73, 2.68, -0.32);
                } else {
                    // Far form: two crossed cards over the whole crown, trunk included.
                    for yaw in [0.0f32, std::f32::consts::FRAC_PI_2] {
                        let (s, co) = yaw.sin_cos();
                        let base = b.v.len() as u32;
                        for (j, (fx, fy)) in [(-1.0f32, 0.0f32), (1.0, 0.0), (1.0, 1.0), (-1.0, 1.0)].iter().enumerate() {
                            let p = [co * 0.5 * fx, 0.32 + 0.68 * fy, -s * 0.5 * fx];
                            let uv = [if j == 0 || j == 3 { leaf[0] } else { leaf[2] }, if j < 2 { leaf[3] } else { leaf[1] }];
                            b.vert(p, [s, 0.3, co], uv, leaf_col, m_leaf);
                        }
                        b.tri(true, base, base + 1, base + 2);
                        b.tri(true, base, base + 2, base + 3);
                    }
                }
                finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
            }
            let n = meshes.len() as u32;
            // JS street trees: near ring 120 m, window 260 m, far silhouettes beyond.
            set(&mut models, Model::Tree, [n - 3, n - 2, n - 1], [60.0, 160.0, 450.0, 450.0], [0.0, 0.6, 0.0], 0.75, 3);
        }
        // Palm: the JS GLBs (palm near, palmFar beyond), unit = 10 m tall.
        {
            let add_glb = |g: &Glb, layer: i32, b: &mut Builder, materials: &mut Vec<PropMaterial>| {
                let m = glb_mat(materials, layer, g.pom_m);
                let base = b.v.len() as u32;
                for i in 0..g.positions.len() {
                    b.vert(g.positions[i], g.normals[i], g.uvs[i], white, m);
                }
                for t in g.indices.chunks_exact(3) {
                    b.tri(false, base + t[0], base + t[1], base + t[2]);
                }
            };
            let near = palm.as_ref().map(|(g, l)| (g, *l));
            let far = palm_far.as_ref().map(|(g, l)| (g, *l)).or(near);
            match (near, far) {
                (Some(nr), Some(fr)) => {
                    add_glb(nr.0, nr.1, &mut b, &mut materials);
                    finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                    add_glb(fr.0, fr.1, &mut b, &mut materials);
                    finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                    let n = meshes.len() as u32;
                    set(&mut models, Model::Palm, [n - 2, n - 1, n - 1], [120.0, 450.0, 450.0, 450.0], [0.0, 5.0, 0.0], 6.5, 3);
                }
                _ => {
                    // Proxy: a trunk; the JS draws palms only from the GLB (`installedOnly`).
                    b.cylinder([0.0; 3], 0.0, 1.0, 0.025, 0.02, 6, srgb_hex("#7a6a55"), m_paint, true);
                    finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
                    let n = meshes.len() as u32;
                    set(&mut models, Model::Palm, [n - 1, n - 1, n - 1], [450.0, 450.0, 450.0, 450.0], [0.0, 0.5, 0.0], 0.6, 2);
                }
            }
        }
        // Tactile pad: ADA/Caltrans unit detectable-warning tile (x -0.5..0.5, z -0.5..0.5),
        // Federal Yellow (`domePadYellow`): raised dome field (`y = +0.006 m`) surrounded by
        // a grounded beveled polymer perimeter lip dropping flush to the ramp (`y = 0`) and a
        // thin bottom tuck skirt (`y = -0.012 m`) so sloped curb ramps never show a floating gap.
        {
            let yellow = srgb_hex(js.consts["domePadYellow"].as_str().unwrap_or("#cda336"));
            let scale_col = |c: [u8; 3], k: f32| [(c[0] as f32 * k).clamp(0.0, 255.0) as u8, (c[1] as f32 * k).clamp(0.0, 255.0) as u8, (c[2] as f32 * k).clamp(0.0, 255.0) as u8];
            let bevel_col = scale_col(yellow, 0.86);
            let skirt_col = scale_col(yellow, 0.54);
            let inner = 0.468f32;
            let outer = 0.5f32;
            let top_y = 0.006f32;
            let foot_y = -0.012f32;
            let ic = [(-inner, -inner), (inner, -inner), (inner, inner), (-inner, inner)];
            let oc = [(-outer, -outer), (outer, -outer), (outer, outer), (-outer, outer)];
            // Top dome field (2 triangles, UV & local coordinates preserved for procedural domes).
            let base = b.v.len() as u32;
            for (x, z) in ic {
                b.vert([x, top_y, z], [0.0, 1.0, 0.0], [x + 0.5, z + 0.5], yellow, m_pad);
            }
            b.tri(false, base, base + 2, base + 1);
            b.tri(false, base, base + 3, base + 2);
            // 4 beveled polymer perimeter lip faces + 4 grounded vertical tuck skirt faces.
            let edge_norms = [[0.0f32, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]];
            for e in 0..4 {
                let next = (e + 1) % 4;
                let (ix0, iz0) = ic[e];
                let (ix1, iz1) = ic[next];
                let (ox0, oz0) = oc[e];
                let (ox1, oz1) = oc[next];
                let en = edge_norms[e];
                let bn = [en[0] * 0.44, 0.898, en[2] * 0.44];
                let b0 = b.v.len() as u32;
                b.vert([ix0, top_y, iz0], bn, [ix0 + 0.5, iz0 + 0.5], yellow, m_pad);
                b.vert([ix1, top_y, iz1], bn, [ix1 + 0.5, iz1 + 0.5], yellow, m_pad);
                b.vert([ox1, 0.0, oz1], bn, [ox1 + 0.5, oz1 + 0.5], bevel_col, m_pad);
                b.vert([ox0, 0.0, oz0], bn, [ox0 + 0.5, oz0 + 0.5], bevel_col, m_pad);
                b.tri(false, b0, b0 + 1, b0 + 2);
                b.tri(false, b0, b0 + 2, b0 + 3);
                let s0 = b.v.len() as u32;
                b.vert([ox0, 0.0, oz0], en, [ox0 + 0.5, oz0 + 0.5], bevel_col, m_pad);
                b.vert([ox1, 0.0, oz1], en, [ox1 + 0.5, oz1 + 0.5], bevel_col, m_pad);
                b.vert([ox1, foot_y, oz1], en, [ox1 + 0.5, oz1 + 0.5], skirt_col, m_pad);
                b.vert([ox0, foot_y, oz0], en, [ox0 + 0.5, oz0 + 0.5], skirt_col, m_pad);
                b.tri(false, s0, s0 + 1, s0 + 2);
                b.tri(false, s0, s0 + 2, s0 + 3);
            }
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::TactilePad, [n - 1, n - 1, n - 1], [60.0, 90.0, 120.0, 120.0], [0.0, 0.0, 0.0], 0.75, 0);
        // Tree basin (eo-props `basins.rs`, `--tree-basins`): a unit panel (x across the walk,
        // z along the kerb, -0.5..0.5) facing up, flush with the walk, drawn by the cutout
        // pipeline: the bed is the shader's (props_draw.wgsl `pr_basin`: soil, clods, grit,
        // roots, leaf litter, the cut edge's shade), and at level 0 a fringe of
        // `BASIN_FRINGE` past the cut edge keeps only the crumbs and leaves spilled onto the
        // walk. Levels 1 and 2 are the bed alone. The vertex colour is the bed's mean.
        {
            let soil = srgb_hex("#4f4a44");
            let up = [0.0f32, 1.0, 0.0];
            let quad = |b: &mut Builder, r: f32| {
                let base = b.v.len() as u32;
                for (x, z) in [(-r, -r), (r, -r), (r, r), (-r, r)] {
                    b.vert([x, 0.0, z], up, [x + 0.5, z + 0.5], soil, m_pad);
                }
                b.tri(true, base, base + 2, base + 1);
                b.tri(true, base, base + 3, base + 2);
            };
            quad(&mut b, 0.5 + BASIN_FRINGE);
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
            quad(&mut b, 0.5);
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
            quad(&mut b, 0.5);
            finish(&mut b, &materials, &mut meshes, &mut all_v, &mut all_i);
        }
        let n = meshes.len() as u32;
        set(&mut models, Model::TreeBasin, [n - 3, n - 2, n - 1], [35.0, 70.0, 110.0, 110.0], [0.0, 0.0, 0.0], (0.5 + BASIN_FRINGE) * std::f32::consts::SQRT_2, 0);

        // the furniture kinds, the ez-tree trees and the overhead.
        let alpha_test = atlas["alphaTest"].as_f64().unwrap_or(0.42) as f32;
        let info = {
            let mut out = crate::props_lib2::Out { b: Builder::default(), meshes: &mut meshes, v: &mut all_v, i: &mut all_i, models: &mut models, materials: &mut materials, layers: &mut layers, sources: &mut sources, missing: &mut missing };
            let info = crate::props_lib2::cook_extras(&mut out, repo, js, extras, m_bark, m_leaf, alpha_test);
            if eo_props::yards::enabled() {
                crate::props_yards::cook_fence(&mut out); // the rear-yard fence (`--yard-detail`; off: the library as before)
            }
            if eo_props::yards::items_enabled() {
                crate::props_lib2::yard_items::cook(&mut out); // the yards' objects (`--no-yard-objects`: the library as before)
            }
            if eo_props::yards::backs_enabled() {
                crate::props_lib2::yard_backs::cook(&mut out); // the houses' backs (`--no-yard-stairs`: the library as before)
            }
            if eo_props::underpass::enabled() {
                // the chain-link fence (`--underpass-dressing`; off: the library as before)
                match eo_props::underpass::ChainLink::bundled() {
                    Ok(spec) => crate::props_lib2::chain_link_models::cook(&mut out, &spec),
                    Err(e) => out.missing.push(format!("chain-link fence: {e:#}")),
                }
            }
            // the ground plants (`--basin-plants` .. `--wall-ivy`; none on: the library as before)
            crate::props_lib2::ground_plant_models::cook(&mut out);
            // (`--switchback-streets`) universal terraced hedges & flowering bushes (0 meshes when off)
            if extras.switchback_plants {
                crate::props_lib2::switchback_plants::cook(&mut out);
            }
            if eo_props::survey_models::enabled() {
                survey_models::cook(&mut out, extras, m_bark, m_leaf, repo, &mut big_layers)?;
            }
            // (`--arbor`) the arbor trees, the library's last meshes (off: the library as before)
            let arbor = crate::props_lib2::arbor_models::cook(&mut out, repo, extras, m_bark);
            // (`--grown-trees`) the pollarded planes' close level, after the arbor meshes (so the leaf
            // pipeline takes its leaves); off: the library as before
            if let (Some(_), Some(lib), Some(hs)) = (&arbor, extras.arbor, extras.heroes) {
                match crate::props_lib2::arbor_hero::bark_cell(repo, js) {
                    Some(bark) => crate::props_lib2::arbor_hero::cook(&mut out, repo, lib, hs, bark, extras.leaf_pbr),
                    None => out.missing.push("grown trees: the vegetation atlas's bark cell did not load; no hero level drawn".into()),
                }
            }
            // (`--grown-palms`) the grown palms, the library's last models (off: none)
            crate::props_lib2::append_grown_palms(&mut out, &info.palms);
            // (G2) every plant model's flags and drawn height for the plant cast rule (the
            // cull reads them only with `--no-plant-cast-rule` off: props.rs `F_PLANT_CAST`)
            out.plant_casters();
            if eo_props::survey_models::enabled() && out.meshes.len() > 1 << 12 {
                // The cull records use twelve bits per mesh. Never cache a truncated catalog.
                bail!("props with survey trees need {} meshes, exceeding the 4096 mesh limit", out.meshes.len());
            }
            (info, arbor)
        };
        let (info, arbor) = info;

        // Plate faces (sRGB linearised in the shader) and the plate back.
        let faces_js = &js.consts["signFaceColours"];
        let mut faces: Vec<[f32; 4]> = js
            .signs
            .faces
            .iter()
            .map(|f| {
                let c = srgb_hex(faces_js[f.as_str()].as_str().unwrap_or("#f4f4f0"));
                [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0]
            })
            .collect();
        // (the arm name signs) their faces after the inventory's, when drawn into the atlas
        let names = extras.name_signs.filter(|_| extras.signs.is_some_and(|s| s.faces.width == BIG_RES && s.faces.height == BIG_RES));
        if let Some(n) = names {
            faces.extend(n.colours.iter().copied());
        }
        let back = js.consts["plateBack"].as_u64().unwrap_or(0x9a9d9f) as u32;
        faces.push([((back >> 16) & 255) as f32 / 255.0, ((back >> 8) & 255) as f32 / 255.0, (back & 255) as f32 / 255.0, 1.0]);
        // then each face's atlas tile ([u0, v0 up, du, dv]; zero where there is no atlas).
        let mut face_count = js.signs.faces.len() as u32;
        for i in 0..face_count as usize {
            let t = extras.signs.and_then(|s| s.faces.tiles.get(i).copied()).unwrap_or([0.0; 4]);
            faces.push(t);
        }
        if let Some(n) = names {
            faces.extend(n.tiles.iter().copied());
            face_count += n.legends.len() as u32;
        }
        let tone = &js.consts["lensTone"];
        let mut lens = [[0.0f32; 4]; 6];
        for k in 0..3 {
            for c in 0..3 {
                lens[k][c] = tone["lit"][k][c].as_f64().unwrap_or(0.0) as f32;
                lens[3 + k][c] = tone["unlit"][k][c].as_f64().unwrap_or(0.0) as f32;
            }
        }
        lens[0][3] = tone["acesScale"].as_f64().unwrap_or(0.6) as f32;
        Ok(PropLibrary {
            vertices: all_v,
            indices: all_i,
            meshes,
            models,
            materials,
            layers,
            faces,
            lens,
            alpha_test,
            sources,
            missing,
            big_layers,
            tree_species: info.tree_species,
            tree_dims: info.tree_dims,
            face_count,
            dome,
            leaf_pbr: extras.leaf_pbr && arbor.is_some(),
            arbor,
            hero_pbr: info.hero_pbr,
            hero_repo: Some(repo.to_path_buf()),
            hero_cache: None, fig: None,
        })
    }

    pub fn triangles(&self, mesh: u32) -> u32 {
        let m = self.meshes[mesh as usize];
        (m.count + m.cut_count + m.glass_count) / 3
    }

    fn write_cache(&self, path: &Path) -> Result<()> {
        use sha2::Digest;
        let mut out: Vec<u8> = vec![];
        let put = |out: &mut Vec<u8>, b: &[u8]| {
            out.extend_from_slice(&(b.len() as u64).to_le_bytes());
            out.extend_from_slice(b);
        };
        put(&mut out, bytemuck::cast_slice(&self.vertices));
        put(&mut out, bytemuck::cast_slice(&self.indices));
        put(&mut out, bytemuck::cast_slice(&self.meshes));
        put(&mut out, bytemuck::cast_slice(&self.models));
        put(&mut out, bytemuck::cast_slice(&self.materials));
        put(&mut out, bytemuck::cast_slice(&self.faces));
        put(&mut out, bytemuck::cast_slice(&self.lens));
        put(&mut out, &self.alpha_test.to_le_bytes());
        put(&mut out, &(self.layers.len() as u64).to_le_bytes());
        for l in &self.layers {
            for m in l {
                put(&mut out, m);
            }
        }
        put(&mut out, self.sources.join("\n").as_bytes());
        put(&mut out, self.missing.join("\n").as_bytes());
        put(&mut out, &(self.big_layers.len() as u64).to_le_bytes());
        for l in &self.big_layers {
            put(&mut out, l);
        }
        put(&mut out, self.tree_species.join("\n").as_bytes());
        put(&mut out, bytemuck::cast_slice(&self.tree_dims));
        put(&mut out, &self.face_count.to_le_bytes());
        put(&mut out, bytemuck::cast_slice(&self.dome));
        // (`--arbor`) the arbor trees' first mesh, the leaf pipeline's switch, their kit layers (empty: none)
        let arbor: Vec<u32> = self.arbor.as_ref().map(|a| [vec![a.first_mesh, self.leaf_pbr as u32], a.layers.clone()].concat()).unwrap_or_default();
        put(&mut out, bytemuck::cast_slice(&arbor));
        put(&mut out, &(self.hero_pbr.len() as u64).to_le_bytes());
        for a in &self.hero_pbr {
            put(&mut out, a.label.as_bytes());
            put(&mut out, a.path.as_bytes());
            put(&mut out, a.sha256.as_bytes());
            put(&mut out, &a.bytes.to_le_bytes());
        }
        let digest = sha2::Sha256::digest(&out);
        out.extend_from_slice(&digest);
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &out)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub(crate) fn read_cache(path: &Path) -> Result<Self> {
        use sha2::Digest;
        let bytes = std::fs::read(path)?;
        if bytes.len() < 32 {
            bail!("short");
        }
        let (body, digest) = bytes.split_at(bytes.len() - 32);
        if sha2::Sha256::digest(body).as_slice() != digest {
            bail!("props library cache digest mismatch");
        }
        let mut at = 0usize;
        let mut take = || -> Result<&[u8]> {
            let n = u64::from_le_bytes(body.get(at..at + 8).ok_or_else(|| anyhow!("truncated"))?.try_into()?) as usize;
            at += 8;
            let s = body.get(at..at + n).ok_or_else(|| anyhow!("truncated"))?;
            at += n;
            Ok(s)
        };
        let vertices = bytemuck::pod_collect_to_vec(take()?);
        let indices = bytemuck::pod_collect_to_vec(take()?);
        let meshes = bytemuck::pod_collect_to_vec(take()?);
        let models = bytemuck::pod_collect_to_vec(take()?);
        let materials = bytemuck::pod_collect_to_vec(take()?);
        let faces = bytemuck::pod_collect_to_vec(take()?);
        let lens_v: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(take()?);
        let alpha_test = f32::from_le_bytes(take()?.try_into()?);
        let nl = u64::from_le_bytes(take()?.try_into()?) as usize;
        let mut layers = vec![];
        for _ in 0..nl {
            layers.push([take()?.to_vec(), take()?.to_vec(), take()?.to_vec()]);
        }
        let s = String::from_utf8(take()?.to_vec())?;
        let m = String::from_utf8(take()?.to_vec())?;
        let nb = u64::from_le_bytes(take()?.try_into()?) as usize;
        let mut big_layers = vec![];
        for _ in 0..nb {
            big_layers.push(take()?.to_vec());
        }
        let species = String::from_utf8(take()?.to_vec())?;
        let tree_dims: Vec<[f32; 2]> = bytemuck::pod_collect_to_vec(take()?);
        let face_count = u32::from_le_bytes(take()?.try_into()?);
        let dome_v: Vec<f32> = bytemuck::pod_collect_to_vec(take()?);
        let mut dome = [0.0f32; 4];
        dome.copy_from_slice(&dome_v[..4]);
        let mut lens = [[0.0f32; 4]; 6];
        lens.copy_from_slice(&lens_v[..6]);
        let arbor_v: Vec<u32> = bytemuck::pod_collect_to_vec(take()?);
        let (arbor, leaf_pbr) = match arbor_v.as_slice() {
            [first, pbr, layers @ ..] => (Some(crate::props_lib2::arbor_models::ArborCooked { first_mesh: *first, layers: layers.to_vec() }), *pbr != 0),
            _ => (None, false),
        };
        let mut hero_pbr = vec![];
        if let Ok(nh_bytes) = take() {
            let nh = u64::from_le_bytes(nh_bytes.try_into()?) as usize;
            for _ in 0..nh {
                let label = String::from_utf8(take()?.to_vec())?;
                let path = String::from_utf8(take()?.to_vec())?;
                let sha256 = String::from_utf8(take()?.to_vec())?;
                let bytes = u64::from_le_bytes(take()?.try_into()?);
                hero_pbr.push(HeroPbrAsset { label, path, sha256, bytes });
            }
        }
        Ok(Self {
            vertices,
            indices,
            meshes,
            models,
            materials,
            layers,
            faces,
            lens,
            alpha_test,
            sources: s.lines().map(String::from).collect(),
            missing: m.lines().filter(|l| !l.is_empty()).map(String::from).collect(),
            big_layers,
            tree_species: species.lines().filter(|l| !l.is_empty()).map(String::from).collect(),
            tree_dims,
            face_count,
            dome,
            arbor,
            leaf_pbr,
            hero_pbr,
            hero_repo: None,
            hero_cache: None, fig: None,
        })
    }

    /// Build a compact dynamic RT model library (trees, palms, streetlamps, poles, shelters,
    /// major street furniture) for `RtScene::set_prop_library`. Picks LOD1 where available for
    /// fast BLAS builds and bakes each layer's opaque-texel mean color into vertex colors.
    pub fn build_rt_library(&self) -> crate::rt_scene::RtDynLibrary {
        use crate::rt_scene::{
            RT_DYN_PART_FOLIAGE, RT_DYN_PART_OPAQUE, RT_DYN_VTAG_FOLIAGE, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_LAMP_GLOW, RT_DYN_VTAG_OPAQUE, RtDynLibrary, RtDynModel,
        };
        use crate::scene::Vertex;
        use std::collections::HashMap;

        fn srgb_to_lin(v: u8) -> f32 {
            let c = v as f32 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        }
        fn lin_to_srgb_u8(v: f32) -> u8 {
            let c = v.clamp(0.0, 1.0);
            let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            (s.clamp(0.0, 1.0) * 255.0).round() as u8
        }
        fn mean_opaque_rgba(rgba: &[u8]) -> [f32; 3] {
            let mut sum = [0.0f64; 3];
            let mut n = 0u64;
            for p in rgba.chunks_exact(4).step_by(4) {
                if p[3] >= 96 {
                    sum[0] += srgb_to_lin(p[0]) as f64;
                    sum[1] += srgb_to_lin(p[1]) as f64;
                    sum[2] += srgb_to_lin(p[2]) as f64;
                    n += 1;
                }
            }
            if n == 0 {
                return [0.45, 0.45, 0.45];
            }
            [(sum[0] / n as f64) as f32, (sum[1] / n as f64) as f32, (sum[2] / n as f64) as f32]
        }

        let features = crate::look::shader_features();
        let surface_lighting = features.surface_lighting;
        let mut orm_tags = HashMap::new();
        let layer_means: Vec<[f32; 3]> = self.layers.iter().map(|l| mean_opaque_rgba(&l[0])).collect();
        let mut big_means: Vec<[f32; 3]> = self.big_layers.iter().map(|l| mean_opaque_rgba(l)).collect();
        // Match pr_shade's luminance normalization for the survey leaves.
        // The species pigment is already present in the vertex colour.
        if survey_models::has_sprays(&self.big_layers, &self.materials) {
            let layer = survey_models::SPRAY_LAYER;
            if let Some(m) = self.materials.iter().find(|m| m.layer == layer as i32 && m.flags & (P_LEAF | P_BIG) == (P_LEAF | P_BIG)) {
                let [r, g, b] = big_means[layer];
                big_means[layer] = [(0.2126 * r + 0.7152 * g + 0.0722 * b) * m.params[3]; 3];
            }
        }

        let mut models = Vec::new();
        for (model_id, m) in self.models.iter().enumerate() {
            let mid = model_id as u32;
            if !is_rt_prop_model(mid) {
                continue;
            }
            // Prefer LOD1 (balanced 3D silhouette & triangle count), falling back to LOD0 then LOD2.
            let mut chosen: Option<&GpuPropMesh> = None;
            // (`--grown-palms`) the rays take a grown palm's far mesh
            let grown = eo_props::palm_kinds::enabled() && mid >= crate::props_lib2::grown_palm_base(self.models.len());
            for &slot in if grown { &[2usize, 1, 0] } else { &[1usize, 0, 2] } {
                let mesh_i = m.meshes[slot];
                if let Some(gm) = self.meshes.get(mesh_i as usize) {
                    if gm.count >= 3 || gm.cut_count >= 3 {
                        chosen = Some(gm);
                        break;
                    }
                }
            }
            let chosen = cabin_mesh(m.meshes[3], &self.meshes, crate::room_base::asked()).or(chosen);
            let Some(gm) = chosen else { continue };
            let is_tree = is_rt_tree_model(mid);
            let use_lightweight_canopy_proxy = is_rt_canopy_proxy_model(mid) && !crate::shade_fix::extra_traced_tree(mid);
            if use_lightweight_canopy_proxy {
                let mut verts: Vec<Vertex> = Vec::new();
                let mut parts = Vec::new();
                let trunk_idx = build_rt_trunk_proxy(&self.vertices, &self.indices, gm, &mut verts);
                if trunk_idx.len() >= 3 {
                    parts.push((trunk_idx, RT_DYN_PART_OPAQUE));
                }
                let crown_idx = build_rt_tree_canopy_ex(
                    &self.vertices,
                    &self.indices,
                    &self.materials,
                    &layer_means,
                    &big_means,
                    gm,
                    mid,
                    &mut verts,
                    8,
                    false,
                    true,
                );
                if crown_idx.len() >= 3 {
                    parts.push((crown_idx, RT_DYN_PART_FOLIAGE));
                }
                if !parts.is_empty() && !verts.is_empty() {
                    models.push(RtDynModel { model_id: mid, vertices: verts, parts, radius: m.radius.max(0.5) });
                }
                continue;
            }
            let mut remap: HashMap<u32, u32> = HashMap::new();
            let mut verts: Vec<Vertex> = Vec::new();
            let mut push_range = |first: u32, count: u32, is_cut: bool| -> Vec<u32> {
                let f = first as usize;
                let c = (count / 3 * 3) as usize;
                let Some(slice) = self.indices.get(f..f + c) else { return Vec::new() };
                let mut out = Vec::with_capacity(c);
                let mut has_mapped_finish = false;
                for &raw in slice {
                    let abs_v = gm.base_vertex + raw as i32;
                    if abs_v < 0 || (abs_v as usize) >= self.vertices.len() {
                        return Vec::new();
                    }
                    let key = ((abs_v as u32) << 1) | u32::from(is_cut);
                    let local = *remap.entry(key).or_insert_with(|| {
                        let pv = self.vertices[abs_v as usize];
                        let mat = self.materials.get(pv.material as usize);
                        let mut lin = [srgb_to_lin(pv.color[0]), srgb_to_lin(pv.color[1]), srgb_to_lin(pv.color[2])];
                        let mut vtag = RT_DYN_VTAG_OPAQUE;
                        if let Some(mat) = mat {
                            lin[0] *= mat.base[0];
                            lin[1] *= mat.base[1];
                            lin[2] *= mat.base[2];
                            if mat.layer >= 0 {
                                let li = mat.layer as usize;
                                if (mat.flags & P_BIG) != 0 {
                                    if let Some(bm) = big_means.get(li) {
                                        lin[0] *= bm[0];
                                        lin[1] *= bm[1];
                                        lin[2] *= bm[2];
                                    }
                                } else if (mat.flags & (P_TEX | P_GLB_MAPS | P_LEAF)) != 0 {
                                    if let Some(lm) = layer_means.get(li) {
                                        lin[0] *= lm[0];
                                        lin[1] *= lm[1];
                                        lin[2] *= lm[2];
                                    }
                                }
                            }
                            if (mat.flags & P_LAMP_GLOW) != 0 {
                                vtag = RT_DYN_VTAG_LAMP_GLOW;
                            } else if (mat.flags & P_LEAF) != 0 || (is_cut && is_tree) {
                                vtag = RT_DYN_VTAG_FOLIAGE;
                            } else if (mat.flags & 8) != 0 {
                                vtag = RT_DYN_VTAG_GLASS;
                            } else if surface_lighting && !is_tree && mat.flags & P_PARK_BOTANICAL == 0 && surface_tag_of(mat.flags) != SURFACE_TAG_FOLIAGE {
                                vtag = if mat.flags & P_GLB_MAPS != 0 {
                                    has_mapped_finish = true;
                                    *orm_tags.entry(mat.layer).or_insert_with(|| {
                                        self.layers.get(mat.layer as usize).map_or(RT_DYN_VTAG_OPAQUE, rt_orm_tag)
                                    })
                                } else {
                                    crate::rt_scene::opaque_material_tag(mat.params[0], mat.params[1])
                                };
                            }
                        } else if is_cut && is_tree {
                            vtag = RT_DYN_VTAG_FOLIAGE;
                        }
                        let idx = verts.len() as u32;
                        verts.push(Vertex {
                            pos: pv.pos,
                            normal: u32::from_le_bytes(pv.normal.map(|b| b as u8)),
                            color: u32::from_le_bytes([lin_to_srgb_u8(lin[0]), lin_to_srgb_u8(lin[1]), lin_to_srgb_u8(lin[2]), vtag]),
                        });
                        idx
                    });
                    out.push(local);
                }
                if features.physical_materials && has_mapped_finish {
                    self.rt_mapped_finishes(gm.base_vertex, slice, &out, &mut verts);
                }
                out
            };
            // (`--shade-fix`) the park specimen palms keep their fronds as foliage too (shade_fix.rs)
            let is_palm = mid == eo_props::Model::Palm as u32 || crate::shade_fix::traced_palm(mid);
            let op_idx = push_range(gm.first, gm.count, false);
            let cut_idx_opt = if gm.cut_count >= 3 && (is_palm || !is_tree) {
                Some(push_range(gm.cut_first, gm.cut_count, true))
            } else {
                None
            };
            drop(push_range);
            let mut parts = Vec::new();
            if op_idx.len() >= 3 {
                // Ensure tree trunks/branches have warm natural bark tones rather than muddy atlas grey.
                // Palms carry both trunk and fronds in their opaque GLB mesh: keep upper fronds green
                // (`RT_DYN_VTAG_FOLIAGE`) instead of painting the entire palm crown bark-brown.
                if is_palm {
                    let (mut y_min, mut y_max) = (f32::MAX, f32::MIN);
                    for v in &verts {
                        y_min = y_min.min(v.pos[1]);
                        y_max = y_max.max(v.pos[1]);
                    }
                    let y_span = (y_max - y_min).max(0.5);
                    let frond_y = y_min + y_span * 0.66;
                    for v in &mut verts {
                        let [r, g, b, tag] = v.color.to_le_bytes();
                        if tag == RT_DYN_VTAG_OPAQUE {
                            let l = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
                            if v.pos[1] >= frond_y {
                                let t = ((v.pos[1] - frond_y) / (y_span * 0.34)).clamp(0.0, 1.0);
                                let s = 0.72 + 0.48 * l;
                                v.color = u32::from_le_bytes([
                                    ((70.0 + 48.0 * t) * s).clamp(28.0, 165.0) as u8,
                                    ((104.0 + 58.0 * t) * s).clamp(48.0, 196.0) as u8,
                                    ((44.0 + 26.0 * t) * s).clamp(20.0, 108.0) as u8,
                                    RT_DYN_VTAG_FOLIAGE,
                                ]);
                            } else {
                                let s = 0.65 + 0.50 * l;
                                v.color = u32::from_le_bytes([
                                    (96.0 * s).clamp(36.0, 152.0) as u8,
                                    (76.0 * s).clamp(28.0, 126.0) as u8,
                                    (58.0 * s).clamp(22.0, 98.0) as u8,
                                    tag,
                                ]);
                            }
                        }
                    }
                } else if is_tree {
                    for v in &mut verts {
                        let [r, g, b, tag] = v.color.to_le_bytes();
                        if tag == RT_DYN_VTAG_OPAQUE {
                            let l = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
                            let s = 0.65 + 0.50 * l;
                            v.color = u32::from_le_bytes([
                                (88.0 * s).clamp(32.0, 145.0) as u8,
                                (68.0 * s).clamp(24.0, 118.0) as u8,
                                (52.0 * s).clamp(18.0, 92.0) as u8,
                                tag,
                            ]);
                        }
                    }
                }
                parts.push((op_idx, RT_DYN_PART_OPAQUE));
            }
            if gm.cut_count >= 3 {
                if let Some(cut_idx) = cut_idx_opt {
                    if cut_idx.len() >= 3 {
                        // Keep palm frond cards verbatim tagged as foliage, and preserve cutout
                        // details on non-tree props (shelters, signs, fences, grates).
                        parts.push((cut_idx, if is_palm { RT_DYN_PART_FOLIAGE } else { RT_DYN_PART_OPAQUE }));
                    }
                } else if is_tree {
                    // Replace raw alpha-cutout billboard leaf quads (which become solid faceted grey
                    // origami shards in an opaque BLAS) with compact spatial bough-cluster foliage tufts
                    // colored from this species' real leaf atlas albedo (paired with candidate-level lacy
                    // twig cutout in `rt_scene.wgsl`).
                    let crown_idx = build_rt_tree_canopy(
                        &self.vertices,
                        &self.indices,
                        &self.materials,
                        &layer_means,
                        &big_means,
                        gm,
                        mid,
                        &mut verts,
                    );
                    if crown_idx.len() >= 3 {
                        parts.push((crown_idx, RT_DYN_PART_FOLIAGE));
                    }
                }
            }
            if !parts.is_empty() && !verts.is_empty() {
                models.push(RtDynModel { model_id: mid, vertices: verts, parts, radius: m.radius.max(0.5) });
            }
        }
        RtDynLibrary { models }
    }

    /// Sample each corner inside its UV chart to avoid the padding on atlas boundaries.
    /// Shared vertices average incident faces. The ray interpolates the decoded finishes
    /// while the proxy keeps the same vertex count, index order and BLAS.
    fn rt_mapped_finishes(&self, base: i32, raw: &[u32], local: &[u32], verts: &mut [crate::scene::Vertex]) {
        use crate::rt_scene::{RT_DYN_VTAG_EMISSIVE, RT_DYN_VTAG_PERSON, opaque_material_tag};
        let mut sums = vec![[0u32; 3]; verts.len()];
        for (source, triangle) in raw.chunks_exact(3).zip(local.chunks_exact(3)) {
            // The remapper checked these indices. A material seam cannot share a vertex.
            let face: [&PropVertex; 3] = std::array::from_fn(|i| &self.vertices[(base + source[i] as i32) as usize]);
            let Some(mat) = self.materials.get(face[0].material as usize) else { continue };
            if mat.flags & (P_GLB_MAPS | P_BIG) != P_GLB_MAPS || face.iter().any(|v| v.material != face[0].material) {
                continue;
            }
            let Some([albedo, _, orm]) = self.layers.get(mat.layer as usize) else { continue };
            if albedo.len() != (ALBEDO_RES * ALBEDO_RES * 4) as usize || orm.len() != (AUX_RES * AUX_RES * 4) as usize {
                continue;
            }
            for (corner, &index) in triangle.iter().enumerate() {
                let tag = verts[index as usize].color.to_le_bytes()[3];
                if tag <= RT_DYN_VTAG_PERSON || tag >= RT_DYN_VTAG_EMISSIVE {
                    continue;
                }
                // Symmetric three-point triangle quadrature (2/3, 1/6, 1/6).
                let axis = |k: usize| {
                    let uv = |i: usize| u32::from(face[i].uv[k]);
                    3 * uv(corner) + uv(0) + uv(1) + uv(2)
                };
                let (u, v) = (axis(0), axis(1));
                let offset = |res: u32| {
                    let at = |t: u32| (t * res / (6 * u32::from(u16::MAX))).min(res - 1);
                    (4 * (at(v) * res + at(u))) as usize
                };
                if albedo[offset(ALBEDO_RES) + 3] < 96 {
                    continue;
                }
                let o = offset(AUX_RES);
                let sum = &mut sums[index as usize];
                sum[0] += u32::from(orm[o + 1]);
                sum[1] += u32::from(orm[o + 2]);
                sum[2] += 1;
            }
        }
        // Corners without opaque samples retain the layer's coverage-aware mean.
        for (vertex, [rough, metal, count]) in verts.iter_mut().zip(sums) {
            if count != 0 {
                let scale = 1.0 / (255.0 * count as f32);
                let tag = opaque_material_tag(rough as f32 * scale, metal as f32 * scale);
                vertex.color = (vertex.color & 0x00ff_ffff) | (u32::from(tag) << 24);
            }
        }
    }
}

/// Mapped props store placeholder factors of (1, 1). Match the proxy's
/// mean base colour with an opaque-texel mean of the linear ORM channels.
fn rt_orm_tag(layer: &[Vec<u8>; 3]) -> u8 {
    use crate::rt_scene::{RT_DYN_VTAG_OPAQUE, opaque_material_tag};
    let [albedo, _, orm] = layer;
    let a = ALBEDO_RES as usize;
    let b = AUX_RES as usize;
    if albedo.len() != a * a * 4 || orm.len() != b * b * 4 {
        return RT_DYN_VTAG_OPAQUE;
    }
    let mut rough = 0u32;
    let mut metal = 0u32;
    let mut count = 0;
    for (i, p) in orm.chunks_exact(4).enumerate() {
        let x = (i % b) * a / b;
        let y = (i / b) * a / b;
        if albedo[4 * (y * a + x) + 3] >= 96 {
            rough += u32::from(p[1]);
            metal += u32::from(p[2]);
            count += 1;
        }
    }
    if count == 0 {
        return RT_DYN_VTAG_OPAQUE;
    }
    let scale = 1.0 / (255.0 * count as f32);
    opaque_material_tag(rough as f32 * scale, metal as f32 * scale)
}

/// Build a compact multi-cluster organic bough-tuft canopy mesh fitted to a tree or shrub's real
/// alpha-cutout crown vertices (`gm.cut_first..+cut_count`). Buckets crown vertices into a 3x3x3
/// spatial grid so irregular branching silhouettes and interior gaps are preserved (rather than
/// inflating giant cartoon marshmallow domes), and derives natural dark-olive foliage colors
/// directly from this species' real leaf texture/vertex albedo so RT reflections match rasterized
/// trees & shoreline bushes without bright lime-green floating pillows.
#[allow(clippy::too_many_arguments)]
fn build_rt_tree_canopy(
    src_verts: &[PropVertex],
    src_indices: &[u32],
    materials: &[PropMaterial],
    layer_means: &[[f32; 3]],
    big_means: &[[f32; 3]],
    gm: &GpuPropMesh,
    model_id: u32,
    out_verts: &mut Vec<crate::scene::Vertex>,
) -> Vec<u32> {
    build_rt_tree_canopy_ex(src_verts, src_indices, materials, layer_means, big_means, gm, model_id, out_verts, 16, true, false)
}

/// Build a tiny 6-sided opaque trunk prism (12 vertices, 12 triangles) from the lower half of a
/// park tree's opaque wood mesh so DDGI probes at pedestrian height under forked grove trees and
/// palms get trunk occlusion without uploading 5k-6.5k LOD1 wood vertices into `rt_dyn`.
fn build_rt_trunk_proxy(
    src_verts: &[PropVertex],
    src_indices: &[u32],
    gm: &GpuPropMesh,
    out_verts: &mut Vec<crate::scene::Vertex>,
) -> Vec<u32> {
    use crate::rt_scene::RT_DYN_VTAG_OPAQUE;
    use crate::scene::Vertex;

    if gm.count < 3 {
        return Vec::new();
    }
    let f = gm.first as usize;
    let c = (gm.count / 3 * 3) as usize;
    let Some(slice) = src_indices.get(f..f + c) else { return Vec::new() };
    let mut y_min = f32::MAX;
    let mut y_max = f32::MIN;
    let mut pts: Vec<[f32; 3]> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for &raw in slice {
        let abs_v = gm.base_vertex + raw as i32;
        if abs_v < 0 || (abs_v as usize) >= src_verts.len() {
            continue;
        }
        if seen.insert(abs_v as u32) {
            let p = src_verts[abs_v as usize].pos;
            y_min = y_min.min(p[1]);
            y_max = y_max.max(p[1]);
            pts.push(p);
        }
    }
    let height = y_max - y_min;
    if pts.len() < 3 || height < 1.5 {
        return Vec::new();
    }
    // Fit the trunk prism to the lower 55% of wood height so spreading upper branches do not bloat trunk radius.
    let y_top = y_min + height * 0.55;
    let mut cx = 0.0f64;
    let mut cz = 0.0f64;
    let mut n = 0u64;
    for p in &pts {
        if p[1] <= y_top {
            cx += p[0] as f64;
            cz += p[2] as f64;
            n += 1;
        }
    }
    if n < 3 {
        return Vec::new();
    }
    let cx = (cx / n as f64) as f32;
    let cz = (cz / n as f64) as f32;
    let mut r_sum = 0.0f64;
    for p in &pts {
        if p[1] <= y_top {
            r_sum += ((p[0] - cx).hypot(p[2] - cz)) as f64;
        }
    }
    let r = ((r_sum / n as f64) as f32 * 0.95).clamp(0.10, 0.55);
    let base = out_verts.len() as u32;
    let bark = u32::from_le_bytes([78, 60, 46, RT_DYN_VTAG_OPAQUE]);
    const SIDES: u32 = 6;
    for ring in 0..2u32 {
        let y = if ring == 0 { y_min } else { y_top };
        let rr = if ring == 0 { r } else { r * 0.78 };
        for s in 0..SIDES {
            let a = (s as f32) * std::f32::consts::TAU / (SIDES as f32);
            let (sn, cs) = a.sin_cos();
            let n_pack = pack_n([cs, 0.0, sn]);
            out_verts.push(Vertex {
                pos: [cx + cs * rr, y, cz + sn * rr],
                normal: u32::from_le_bytes(n_pack.map(|b| b as u8)),
                color: bark,
            });
        }
    }
    let mut out_idx = Vec::with_capacity((SIDES * 6) as usize);
    for s in 0..SIDES {
        let s1 = (s + 1) % SIDES;
        let b0 = base + s;
        let b1 = base + s1;
        let t0 = base + SIDES + s;
        let t1 = base + SIDES + s1;
        out_idx.extend_from_slice(&[b0, b1, t1, b0, t1, t0]);
    }
    out_idx
}

#[allow(clippy::too_many_arguments)]
fn build_rt_tree_canopy_ex(
    src_verts: &[PropVertex],
    src_indices: &[u32],
    materials: &[PropMaterial],
    layer_means: &[[f32; 3]],
    big_means: &[[f32; 3]],
    gm: &GpuPropMesh,
    model_id: u32,
    out_verts: &mut Vec<crate::scene::Vertex>,
    max_lobes: usize,
    subdivide: bool,
    use_opaque_fallback: bool,
) -> Vec<u32> {
    use crate::rt_scene::RT_DYN_VTAG_FOLIAGE;
    use crate::scene::Vertex;

    fn srgb_to_lin(v: u8) -> f32 {
        let c = v as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }
    fn lin_to_srgb_u8(v: f32) -> u8 {
        let c = v.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    }

    let (f, c) = if gm.cut_count >= 3 {
        (gm.cut_first as usize, (gm.cut_count / 3 * 3) as usize)
    } else if use_opaque_fallback && gm.count >= 3 {
        (gm.first as usize, (gm.count / 3 * 3) as usize)
    } else {
        return Vec::new();
    };
    let Some(slice) = src_indices.get(f..f + c) else { return Vec::new() };
    let mut pts: Vec<[f32; 3]> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut col_sum = [0.0f64; 3];
    let mut col_n = 0u64;
    for &raw in slice {
        let abs_v = gm.base_vertex + raw as i32;
        if abs_v < 0 || (abs_v as usize) >= src_verts.len() {
            continue;
        }
        if seen.insert(abs_v as u32) {
            let pv = src_verts[abs_v as usize];
            pts.push(pv.pos);
            let mut lin = [srgb_to_lin(pv.color[0]), srgb_to_lin(pv.color[1]), srgb_to_lin(pv.color[2])];
            if let Some(mat) = materials.get(pv.material as usize) {
                lin[0] *= mat.base[0];
                lin[1] *= mat.base[1];
                lin[2] *= mat.base[2];
                if mat.layer >= 0 {
                    let li = mat.layer as usize;
                    if (mat.flags & P_BIG) != 0 {
                        if let Some(bm) = big_means.get(li) {
                            lin[0] *= bm[0];
                            lin[1] *= bm[1];
                            lin[2] *= bm[2];
                        }
                    } else if (mat.flags & (P_TEX | P_GLB_MAPS | P_LEAF)) != 0 {
                        if let Some(lm) = layer_means.get(li) {
                            lin[0] *= lm[0];
                            lin[1] *= lm[1];
                            lin[2] *= lm[2];
                        }
                    }
                }
            }
            // Accumulate real green/olive leaf samples (ignore white/neutral dummy vertices).
            if lin[1] > lin[0] * 1.03 && lin[1] > lin[2] * 1.05 && lin[1] > 0.008 {
                col_sum[0] += lin[0] as f64;
                col_sum[1] += lin[1] as f64;
                col_sum[2] += lin[2] as f64;
                col_n += 1;
            }
        }
    }
    if pts.len() < 3 {
        return Vec::new();
    }

    let mut cmin = [f32::MAX; 3];
    let mut cmax = [f32::MIN; 3];
    let mut sum = [0.0f64; 3];
    for p in &pts {
        for a in 0..3 {
            cmin[a] = cmin[a].min(p[a]);
            cmax[a] = cmax[a].max(p[a]);
            sum[a] += p[a] as f64;
        }
    }
    let cc = [(sum[0] / pts.len() as f64) as f32, (sum[1] / pts.len() as f64) as f32, (sum[2] / pts.len() as f64) as f32];
    let mut var_all = [0.0f64; 3];
    for p in &pts {
        for a in 0..3 {
            let d = (p[a] - cc[a]) as f64;
            var_all[a] += d * d;
        }
    }
    // Robust crown half-extents: guard against stray outer twig cards stretching the envelope.
    let eff_half = [
        (0.5 * (cmax[0] - cmin[0])).min(((var_all[0] / pts.len() as f64).sqrt() as f32) * 2.05).max(0.22),
        (0.5 * (cmax[1] - cmin[1])).min(((var_all[1] / pts.len() as f64).sqrt() as f32) * 2.05).max(0.20),
        (0.5 * (cmax[2] - cmin[2])).min(((var_all[2] / pts.len() as f64).sqrt() as f32) * 2.05).max(0.22),
    ];
    let span = [(eff_half[0] * 2.0).max(0.45), (eff_half[1] * 2.0).max(0.40), (eff_half[2] * 2.0).max(0.45)];
    let y_bot = cc[1] - eff_half[1];
    let is_low_shrub = span[1] < 2.2 && cc[1] < 1.85;

    // Bucket real crown vertices into a 3x3x3 spatial grid (up to 27 sub-bough cells) so irregular
    // eucalyptus/cypress/oak branching silhouettes keep real gaps instead of smooth inflated domes.
    let mut cells: [Vec<[f32; 3]>; 27] = std::array::from_fn(|_| Vec::new());
    for &p in &pts {
        let nx = (p[0] - cc[0]) / eff_half[0];
        let ny = (p[1] - cc[1]) / eff_half[1];
        let nz = (p[2] - cc[2]) / eff_half[2];
        if nx.abs() > 1.28 || ny.abs() > 1.28 || nz.abs() > 1.28 {
            continue;
        }
        let bin = |v: f32| -> usize {
            if v < -0.30 {
                0
            } else if v > 0.30 {
                2
            } else {
                1
            }
        };
        let ci = bin(nx) + bin(ny) * 3 + bin(nz) * 9;
        cells[ci].push(p);
    }

    let mut lobes: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(20);
    let min_cell = (pts.len() / 55).max(2);
    // Keep top 16 densest spatial sub-boughs so BLAS triangle counts stay lean while capturing true branching.
    let mut ranked: Vec<(usize, usize)> = cells
        .iter()
        .enumerate()
        .filter(|(_, b)| b.len() >= min_cell)
        .map(|(i, b)| (i, b.len()))
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1));
    ranked.truncate(max_lobes.max(1));

    for (ci, _) in ranked {
        let b = &cells[ci];
        let n = b.len() as f32;
        let mut mu = [0.0f32; 3];
        for p in b {
            mu[0] += p[0];
            mu[1] += p[1];
            mu[2] += p[2];
        }
        mu = [mu[0] / n, mu[1] / n, mu[2] / n];
        let mut var = [0.0f32; 3];
        for p in b {
            for a in 0..3 {
                let d = p[a] - mu[a];
                var[a] += d * d;
            }
        }
        let h_var = 0.88 + 0.22 * (((ci as f32) * 2.71 + (model_id as f32) * 1.63).sin().abs());
        let (r_min_xz, r_max_xz, r_min_y, r_max_y) = if is_low_shrub {
            (0.22, 0.38, 0.20, 0.34)
        } else {
            (0.24, 0.40, 0.22, 0.36)
        };
        let rad = [
            ((var[0] / n).sqrt() * 1.05 * h_var).clamp(eff_half[0] * r_min_xz, eff_half[0] * r_max_xz),
            ((var[1] / n).sqrt() * 0.98 * h_var).clamp(eff_half[1] * r_min_y, eff_half[1] * r_max_y),
            ((var[2] / n).sqrt() * 1.05 * h_var).clamp(eff_half[2] * r_min_xz, eff_half[2] * r_max_xz),
        ];
        for a in 0..3 {
            let max_off = (eff_half[a] * 1.02 - rad[a]).max(0.0);
            mu[a] = cc[a] + (mu[a] - cc[a]).clamp(-max_off, max_off);
        }
        lobes.push((mu, rad));
    }

    // Fallback for sparse/tiny crowns: ensure at least 6 compact octant tufts + modest core so
    // silhouettes stay cohesive without inflating oversized balloons.
    if lobes.len() < 6 {
        lobes.clear();
        lobes.push((cc, [eff_half[0] * 0.44, eff_half[1] * 0.44, eff_half[2] * 0.44]));
        let mut buckets: [Vec<[f32; 3]>; 8] = Default::default();
        for &p in &pts {
            let rx = (p[0] - cc[0]).abs() / eff_half[0];
            let ry = (p[1] - cc[1]).abs() / eff_half[1];
            let rz = (p[2] - cc[2]).abs() / eff_half[2];
            if rx > 1.28 || ry > 1.28 || rz > 1.28 {
                continue;
            }
            let oct = (usize::from(p[0] >= cc[0])) | (usize::from(p[1] >= cc[1]) << 1) | (usize::from(p[2] >= cc[2]) << 2);
            buckets[oct].push(p);
        }
        for (oi, b) in buckets.iter().enumerate() {
            if b.len() < 2 {
                continue;
            }
            let n = b.len() as f32;
            let mut mu = [0.0f32; 3];
            for p in b {
                mu[0] += p[0];
                mu[1] += p[1];
                mu[2] += p[2];
            }
            mu = [mu[0] / n, mu[1] / n, mu[2] / n];
            let h_var = 0.90 + 0.18 * (((oi as f32) * 2.71 + (model_id as f32) * 1.63).sin().abs());
            let rad = [eff_half[0] * 0.36 * h_var, eff_half[1] * 0.34 * h_var, eff_half[2] * 0.36 * h_var];
            for a in 0..3 {
                let max_off = (eff_half[a] * 1.02 - rad[a]).max(0.0);
                mu[a] = cc[a] + (mu[a] - cc[a]).clamp(-max_off, max_off);
            }
            lobes.push((mu, rad));
        }
    }

    // Smooth 1-subdivision icosphere (42 vertices, 80 triangles per bough tuft).
    let phi = 0.5 * (1.0 + 5.0f32.sqrt());
    let norm3 = |v: [f32; 3]| -> [f32; 3] {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let mut ico_v: Vec<[f32; 3]> = vec![
        [-1.0, phi, 0.0], [1.0, phi, 0.0], [-1.0, -phi, 0.0], [1.0, -phi, 0.0],
        [0.0, -1.0, phi], [0.0, 1.0, phi], [0.0, -1.0, -phi], [0.0, 1.0, -phi],
        [phi, 0.0, -1.0], [phi, 0.0, 1.0], [-phi, 0.0, -1.0], [-phi, 0.0, 1.0],
    ]
    .into_iter()
    .map(norm3)
    .collect();
    let base_tris: [[u32; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    let ico_tris: Vec<[u32; 3]> = if subdivide {
        let mut mid_cache: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
        let mut mid_of = |a: u32, b: u32, verts: &mut Vec<[f32; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            *mid_cache.entry(key).or_insert_with(|| {
                let va = verts[a as usize];
                let vb = verts[b as usize];
                let idx = verts.len() as u32;
                verts.push(norm3([va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]]));
                idx
            })
        };
        let mut tris = Vec::with_capacity(80);
        for [a, b, c2] in base_tris {
            let ab = mid_of(a, b, &mut ico_v);
            let bc = mid_of(b, c2, &mut ico_v);
            let ca = mid_of(c2, a, &mut ico_v);
            tris.push([a, ab, ca]);
            tris.push([b, bc, ab]);
            tris.push([c2, ca, bc]);
            tris.push([ab, bc, ca]);
        }
        tris
    } else {
        base_tris.to_vec()
    };

    // Calibrated coastal San Francisco olive/cypress/eucalyptus linear foliage palette derived from
    // this species' real leaf texture mean (with deep interior self-occlusion so shoreline shrubs and
    // off-screen treetops match rasterized olive foliage instead of cartoon lime-green balloons).
    let fallback_species = match model_id % 5 {
        0 => [0.044, 0.088, 0.028], // Coastal olive-green
        1 => [0.032, 0.072, 0.026], // Deep Monterey cypress
        2 => [0.046, 0.082, 0.038], // Blue-gum eucalyptus sage
        3 => [0.038, 0.078, 0.028], // Coast live oak
        _ => [0.048, 0.084, 0.026], // Warm olive-green willow
    };
    let measured = if col_n > 0 {
        let m = [(col_sum[0] / col_n as f64) as f32, (col_sum[1] / col_n as f64) as f32, (col_sum[2] / col_n as f64) as f32];
        // Blend measured species leaf albedo with grounded coastal luminance cap (prevents glowing lime).
        let peak = m[1].max(1e-4);
        let scale = (0.105 / peak).min(1.0);
        let scaled = [m[0] * scale, m[1] * scale, m[2] * scale];
        [
            (scaled[0] * 0.70 + fallback_species[0] * 0.30).clamp(0.018, 0.068),
            (scaled[1] * 0.70 + fallback_species[1] * 0.30).clamp(0.042, 0.116),
            (scaled[2] * 0.70 + fallback_species[2] * 0.30).clamp(0.012, 0.046),
        ]
    } else {
        fallback_species
    };
    let shrub_mul = if is_low_shrub { 0.82 } else { 1.0 };
    let bot_lin = [measured[0] * 0.42 * shrub_mul, measured[1] * 0.46 * shrub_mul, measured[2] * 0.42 * shrub_mul];
    let top_lin = [
        (measured[0] * 1.10 * shrub_mul).min(0.072),
        (measured[1] * 1.12 * shrub_mul).min(0.122),
        (measured[2] * 1.04 * shrub_mul).min(0.048),
    ];

    let mut out_idx = Vec::with_capacity(lobes.len() * ico_tris.len() * 3);
    for (li, &(mu, rad)) in lobes.iter().enumerate() {
        let base = out_verts.len() as u32;
        let seed = (model_id as f32) * 1.73 + (li as f32) * 2.41;
        let (sa, ca) = (seed * 0.83).sin_cos();
        for &raw_dir in &ico_v {
            let dir = [raw_dir[0] * ca + raw_dir[2] * sa, raw_dir[1], -raw_dir[0] * sa + raw_dir[2] * ca];
            // Organic twig-cluster irregularity so bough silhouettes break up naturally.
            let bump = (1.0 + 0.14 * (dir[0] * 5.7 + seed).sin() * (dir[1] * 4.9 - seed).cos() + 0.09 * (dir[2] * 6.3 + seed * 1.3).sin()).clamp(0.80, 1.18);
            let pos = [mu[0] + dir[0] * rad[0] * bump, mu[1] + dir[1] * rad[1] * bump, mu[2] + dir[2] * rad[2] * bump];
            let ty = ((pos[1] - y_bot) / span[1]).clamp(0.0, 1.0);
            let dx = (pos[0] - cc[0]) / eff_half[0];
            let dy = (pos[1] - cc[1]) / eff_half[1];
            let dz = (pos[2] - cc[2]) / eff_half[2];
            let outer = (dx * dx + dz * dz).sqrt().clamp(0.0, 1.15);
            let ao_base = if is_low_shrub { 0.44 } else { 0.50 };
            let ao = (ao_base + 0.48 * outer).clamp(0.42, 1.02) * (0.76 + 0.24 * dy.clamp(-1.0, 1.0));
            let lin = [
                (bot_lin[0] + (top_lin[0] - bot_lin[0]) * ty) * ao,
                (bot_lin[1] + (top_lin[1] - bot_lin[1]) * ty) * ao,
                (bot_lin[2] + (top_lin[2] - bot_lin[2]) * ty) * ao,
            ];
            let crown_dir = norm3([dx, dy, dz]);
            let blended_n = norm3([
                dir[0] * 0.62 + crown_dir[0] * 0.38,
                dir[1] * 0.62 + crown_dir[1] * 0.38,
                dir[2] * 0.62 + crown_dir[2] * 0.38,
            ]);
            let n_pack = pack_n(blended_n);
            out_verts.push(Vertex {
                pos,
                normal: u32::from_le_bytes(n_pack.map(|b| b as u8)),
                color: u32::from_le_bytes([lin_to_srgb_u8(lin[0]), lin_to_srgb_u8(lin[1]), lin_to_srgb_u8(lin[2]), RT_DYN_VTAG_FOLIAGE]),
            });
        }
        for [a, b, c2] in &ico_tris {
            out_idx.push(base + *a);
            out_idx.push(base + *b);
            out_idx.push(base + *c2);
        }
    }
    out_idx
}

/// (`--rt-canopy`, default off; enabled automatically with `--radiance-cache` unless
/// `--no-rt-canopy`) Whether `model` is one of the park/canopy tree models (park specimens,
/// forked park grove trees, tea-tree hedges) that joins `RtScene` as a lightweight canopy proxy.
pub fn is_rt_canopy_proxy_model(model: u32) -> bool {
    if !crate::rt_scene::rt_canopy() {
        return false;
    }
    use crate::props_lib2::{
        TEA_TREE_BASE,
        vegetation_models::{V_FORK, V_SPECIMEN, V_SPECIMENS},
    };
    use crate::shade_fix::{FORK_MODELS, TEA_TREE_MODELS};
    (V_SPECIMEN..V_SPECIMEN + V_SPECIMENS).contains(&model)
        || (V_FORK..V_FORK + FORK_MODELS).contains(&model)
        || (TEA_TREE_BASE..TEA_TREE_BASE + TEA_TREE_MODELS).contains(&model)
}

/// Whether a prop render model is a tree / palm / shrub / canopy model (foliage shading in RT).
pub fn is_rt_tree_model(model: u32) -> bool {
    use crate::props_lib2::{
        MAX_TREE_SPECIES, TREE_BASE,
        arbor_models::ARBOR_BASE,
        vegetation_models::{V_GARDEN, V_GARDEN_SHRUBS, V_GARDEN_TREE, V_GARDEN_TREES, V_SHRUB, V_TREE, V_TREES},
    };
    model == eo_props::Model::Tree as u32
        || model == eo_props::Model::Palm as u32
        || (TREE_BASE..TREE_BASE + MAX_TREE_SPECIES).contains(&model)
        || (V_TREE..V_TREE + V_TREES).contains(&model)
        || (V_SHRUB..V_SHRUB + 2).contains(&model)
        || (V_GARDEN..V_GARDEN + V_GARDEN_SHRUBS).contains(&model)
        || (V_GARDEN_TREE..V_GARDEN_TREE + V_GARDEN_TREES).contains(&model)
        || model >= ARBOR_BASE
        // (`--shade-fix`) the park specimens (shade_fix.rs; the forked park trees and tea trees stay out)
        || crate::shade_fix::extra_traced_tree(model)
        // (`--rt-canopy`) lightweight canopy proxies for park specimens, forked grove trees, and tea trees
        || is_rt_canopy_proxy_model(model)
}

/// Whether a prop render model should join the RT TLAS (trees, palms, shrubs, streetlamps,
/// poles, signal arms, signs, transit shelters, hydrants, waste bins, bollards, parking meters,
/// bike racks, news boxes, boats, yard fences/items/backs — skipping only flat ground pads/grass).
pub fn is_rt_prop_model(model: u32) -> bool {
    use crate::props_lib2::{
        BOAT_BASE, FERRY_BAY_PATIO, FERRY_BISTRO_SET, FERRY_BRONZE_PLAQUE, FERRY_CAFE_PATIO, FERRY_DEPARTURES_SIGN,
        FERRY_GOURMET_COUNTER, FERRY_MARKET_STALL, GRANT_LAMP, LAMP_EMBARCADERO, MAX_SIGN_VARIANTS, OH_BASE,
        OH_SIGN_BASE, SIGN_MODEL_BASE, SIGNAL_LAMP_BASE, SIGNAL_LAMP_MODELS, SIGNAL_POLE_BASE, YARD_BACK_BASE,
        YARD_FENCE, YARD_ITEM_BASE, yard_backs,
    };
    use eo_props::Model as M;
    if is_rt_tree_model(model) {
        return true;
    }
    if (OH_BASE..OH_SIGN_BASE + MAX_SIGN_VARIANTS).contains(&model)
        || (BOAT_BASE..SIGN_MODEL_BASE).contains(&model)
        || (SIGN_MODEL_BASE..SIGNAL_POLE_BASE).contains(&model)
        || (SIGNAL_POLE_BASE..SIGNAL_LAMP_BASE + SIGNAL_LAMP_MODELS).contains(&model)
        || model == LAMP_EMBARCADERO
        || model == GRANT_LAMP
        || model == FERRY_CAFE_PATIO
        || model == FERRY_MARKET_STALL
        || model == FERRY_DEPARTURES_SIGN
        || model == FERRY_BAY_PATIO
        || model == FERRY_BRONZE_PLAQUE
        || model == FERRY_GOURMET_COUNTER
        || model == FERRY_BISTRO_SET
        || model == YARD_FENCE
        || (YARD_ITEM_BASE..YARD_BACK_BASE + yard_backs::COUNT).contains(&model)
    {
        return true;
    }
    matches!(
        model,
        m if m == M::SignalPole as u32
            || m == M::MastArm as u32
            || m == M::SignalHead as u32
            || m == M::PedHead as u32
            || m == M::SignPost as u32
            || m == M::SignPlate as u32
            || m == M::Hydrant as u32
            || m == M::ParkingMeter as u32
            || m == M::PayStation as u32
            || m == M::SignPole as u32
            || m == M::Bollard as u32
            || m == M::WasteBin as u32
            || m == M::BikeRack as u32
            || m == M::NewsBox as u32
            || m == M::Mailbox as u32
            || m == M::LampHistoric as u32
            || m == M::LampBanner as u32
            || m == M::LampCobra as u32
            || m == M::Planter as u32
            || m == M::Bench as u32
            || m == M::TransitShelter as u32
            || m == M::BusStopFlag as u32
            || m == M::Standpipe as u32
            || m == M::WallMeter as u32
            || m == M::CafeSet as u32
            || m == M::SandwichBoard as u32
            || m == M::UtilityBox as u32
            || m == M::Scaffold as u32
            || m == M::Barricade as u32
            || m == M::PosterHoarding as u32
            || m == M::PedSignalPost as u32
            || m == M::SignalCabinet as u32
    )
}

const HERO_PBR_MAGIC: &[u8; 8] = b"EOHP0001";

/// Number of BC7 mip levels from `res` down to `4x4` (inclusive; e.g. 11 for 4096, 10 for 2048).
pub fn hero_mip_count(res: u32) -> u32 {
    assert!(res >= 4 && res.is_power_of_two(), "hero BC7 resolution must be a power of 2 >= 4, got {res}");
    res.ilog2() - 1
}

/// Total byte length of one channel's BC7 mip chain from `res` down to `4x4`.
pub fn hero_bc7_chain_bytes(res: u32) -> usize {
    (0..hero_mip_count(res)).map(|m| eo_assets::bc::bc7_bytes(res >> m, res >> m)).sum()
}

fn linear_to_srgb_u8_hero(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// 2x2 box downsample for one hero-prop RGBA8 channel (`0` sRGB albedo, `1` tangent normal, `2` linear ORM).
fn downsample_hero_rgba(src: &[u8], w: usize, channel: usize) -> Vec<u8> {
    let nw = w / 2;
    let mut out = vec![0u8; nw * nw * 4];
    let srgb_lut: [f32; 256] = std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0));
    for y in 0..nw {
        let y0 = y * 2;
        let y1 = y0 + 1;
        for x in 0..nw {
            let x0 = x * 2;
            let x1 = x0 + 1;
            let idx = [
                (y0 * w + x0) * 4,
                (y0 * w + x1) * 4,
                (y1 * w + x0) * 4,
                (y1 * w + x1) * 4,
            ];
            let o = (y * nw + x) * 4;
            match channel {
                0 => {
                    for c in 0..3 {
                        let avg = 0.25 * (srgb_lut[src[idx[0] + c] as usize]
                            + srgb_lut[src[idx[1] + c] as usize]
                            + srgb_lut[src[idx[2] + c] as usize]
                            + srgb_lut[src[idx[3] + c] as usize]);
                        out[o + c] = linear_to_srgb_u8_hero(avg);
                    }
                    // The botanical albedo carries coverage. Opaque hero maps still reduce to 255.
                    out[o + 3] = ((idx.iter().map(|&i| src[i + 3] as u32).sum::<u32>() + 2) / 4) as u8;
                }
                1 => {
                    let mut n = [0.0f32; 3];
                    for &k in &idx {
                        n[0] += src[k] as f32 * (2.0 / 255.0) - 1.0;
                        n[1] += src[k + 1] as f32 * (2.0 / 255.0) - 1.0;
                        n[2] += src[k + 2] as f32 * (2.0 / 255.0) - 1.0;
                    }
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    let [nx, ny, nz] = if len > 1e-6 { [n[0] / len, n[1] / len, n[2] / len] } else { [0.0, 0.0, 1.0] };
                    out[o] = ((nx * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[o + 1] = ((ny * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[o + 2] = ((nz * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[o + 3] = 255;
                }
                _ => {
                    for c in 0..4 {
                        let sum = src[idx[0] + c] as u32
                            + src[idx[1] + c] as u32
                            + src[idx[2] + c] as u32
                            + src[idx[3] + c] as u32;
                        out[o + c] = ((sum + 2) >> 2) as u8;
                    }
                }
            }
        }
    }
    out
}

fn prepare_hero_mip0(map: Option<&(usize, usize, Vec<u8>)>, res: u32, channel: usize) -> Vec<u8> {
    let default_px = match channel {
        0 => [255u8, 255, 255, 255],
        1 => [128u8, 128, 255, 255],
        _ => [255u8, 255, 0, 255],
    };
    let Some((w, h, rgb)) = map else {
        return flat_layer(default_px, res);
    };
    let r = res as usize;
    if rgb.len() == w * h * 4 {
        return resample(*w, *h, rgb, 4, res);
    }
    if *w == r && *h == r {
        let mut out = Vec::with_capacity(r * r * 4);
        for px in rgb.chunks_exact(3) {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return out;
    }
    if *w == *h && *w > r && w.is_power_of_two() {
        let mut cur = Vec::with_capacity((*w) * (*h) * 4);
        for px in rgb.chunks_exact(3) {
            cur.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        let mut side = *w;
        while side > r {
            cur = downsample_hero_rgba(&cur, side, channel);
            side /= 2;
        }
        return cur;
    }
    resample(*w, *h, rgb, 3, res)
}

fn encode_hero_channel_bc7(mip0: Vec<u8>, res: u32, channel: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(hero_bc7_chain_bytes(res));
    let mut rgba = mip0;
    let mut r = res;
    loop {
        out.extend_from_slice(&eo_assets::bc::bc7_rgba(&rgba, r, r));
        if r <= 4 {
            break;
        }
        rgba = downsample_hero_rgba(&rgba, r as usize, channel);
        r >>= 1;
    }
    out
}

fn hero_pbr_cache_path(cache_dir: &Path, asset: &HeroPbrAsset, res: u32) -> std::path::PathBuf {
    let short = &asset.sha256[..16.min(asset.sha256.len())];
    cache_dir.join("props").join(format!("hero-bc7-v1-{short}-{res}.eohp"))
}

fn read_hero_pbr_cache(path: &Path, want_res: u32) -> Result<CookedHeroPbr> {
    use sha2::Digest;
    let bytes = std::fs::read(path)?;
    if bytes.len() < 8 + 8 + 32 {
        bail!("short hero PBR cache");
    }
    let (body, digest) = bytes.split_at(bytes.len() - 32);
    if sha2::Sha256::digest(body).as_slice() != digest {
        bail!("hero PBR cache digest mismatch");
    }
    if &body[..8] != HERO_PBR_MAGIC {
        bail!("hero PBR cache magic mismatch");
    }
    let res = u32::from_le_bytes(body[8..12].try_into()?);
    let mips = u32::from_le_bytes(body[12..16].try_into()?);
    if res != want_res || mips != hero_mip_count(want_res) {
        bail!("hero PBR cache resolution mismatch ({res} != {want_res})");
    }
    let want_len = hero_bc7_chain_bytes(want_res);
    let mut at = 16usize;
    let mut ch = [Vec::new(), Vec::new(), Vec::new()];
    for slot in &mut ch {
        let len = u64::from_le_bytes(body.get(at..at + 8).ok_or_else(|| anyhow!("truncated"))?.try_into()?) as usize;
        at += 8;
        if len != want_len {
            bail!("hero PBR cache channel size mismatch ({len} != {want_len})");
        }
        let slice = body.get(at..at + len).ok_or_else(|| anyhow!("truncated"))?;
        at += len;
        *slot = slice.to_vec();
    }
    Ok(CookedHeroPbr { res, mips, channels: ch })
}

fn write_hero_pbr_cache(path: &Path, cooked: &CookedHeroPbr) -> Result<()> {
    use sha2::Digest;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let mut out = Vec::with_capacity(16 + 3 * (8 + cooked.channels[0].len()) + 32);
    out.extend_from_slice(HERO_PBR_MAGIC);
    out.extend_from_slice(&cooked.res.to_le_bytes());
    out.extend_from_slice(&cooked.mips.to_le_bytes());
    for c in &cooked.channels {
        out.extend_from_slice(&(c.len() as u64).to_le_bytes());
        out.extend_from_slice(c);
    }
    let digest = sha2::Sha256::digest(&out);
    out.extend_from_slice(&digest);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Load a hero prop GLB's native PBR textures (SHA-256 verified) as BC7 mip chains (`res` down to 4x4),
/// reading or populating `<cache_dir>/props/hero-bc7-v1-<sha16>-<res>.eohp`.
pub fn cook_or_load_hero_pbr(repo: &Path, cache_dir: Option<&Path>, asset: &HeroPbrAsset, res: u32) -> Result<CookedHeroPbr> {
    anyhow::ensure!(res >= 4 && res.is_power_of_two(), "hero BC7 resolution must be power-of-2 >= 4, got {res}");
    let cache_path = cache_dir.map(|d| hero_pbr_cache_path(d, asset, res));
    if let Some(p) = &cache_path {
        if let Ok(cached) = read_hero_pbr_cache(p, res) {
            return Ok(cached);
        }
    }
    let prop = eo_props::data::StreetProp {
        path: asset.path.clone(),
        sha256: asset.sha256.clone(),
        bytes: asset.bytes,
        triangles: None,
        dimensions_m: None,
    };
    let (m0, m1, m2) = if asset.path == "external/tree-nursery/trees.eopbr" {
        let mut maps = crate::photoreal_trees::nursery::maps(repo)?;
        for (channel, data) in maps.iter_mut().enumerate() {
            let mut side = 4096;
            while side > res {
                *data = downsample_hero_rgba(data, side as usize, channel);
                side /= 2;
            }
            anyhow::ensure!(side == res, "unsupported tree material resolution");
        }
        let [a, b, c] = maps;
        (a, b, c)
    } else {
        let g = read_glb(repo, &prop)?;
        (prepare_hero_mip0(g.maps[0].as_ref(), res, 0), prepare_hero_mip0(g.maps[1].as_ref(), res, 1), prepare_hero_mip0(g.maps[2].as_ref(), res, 2))
    };
    let (c0, c1, c2) = std::thread::scope(|s| {
        let h0 = s.spawn(move || encode_hero_channel_bc7(m0, res, 0));
        let h1 = s.spawn(move || encode_hero_channel_bc7(m1, res, 1));
        let c2 = encode_hero_channel_bc7(m2, res, 2);
        (h0.join().expect("hero albedo bc7"), h1.join().expect("hero normal bc7"), c2)
    });
    let cooked = CookedHeroPbr { res, mips: hero_mip_count(res), channels: [c0, c1, c2] };
    if let Some(p) = &cache_path {
        if let Err(e) = write_hero_pbr_cache(p, &cooked) {
            eprintln!("props: hero BC7 cache {} not written ({e:#})", p.display());
        }
    }
    Ok(cooked)
}

#[cfg(test)]
mod atlas_tests {
    use super::*;

    #[test]
    fn prop_cylinder_taper_normals_follow_the_surface_through_the_uv_seam() {
        use glam::Vec3;
        let h = 0.42 / 6.9;
        for (bottom, top) in [(0.26, 0.2), (0.2, 0.26), (0.2, 0.2)] {
            let mut b = Builder::with_surfaces(true);
            b.cylinder([0.0; 3], 0.0, h, bottom, top, 12, [128; 3], 2, false);
            for v in &b.v {
                let [x, y, z, _] = v.normal;
                let n = Vec3::new(x as f32, y as f32, z as f32) / 127.0;
                let radial = Vec3::new(v.pos[0], 0.0, v.pos[2]).normalize();
                let generator = (radial * (top - bottom) + Vec3::Y * h).normalize();
                assert!(n.dot(radial) > 0.0);
                // Each component is rounded to the nearest snorm8 step.
                assert!(n.dot(generator).abs() < 0.008);
            }
            for level in [0, u16::MAX] {
                let at = |u| b.v.iter().find(|v| v.uv == [u, level]).unwrap();
                assert_eq!(at(0).pos, at(u16::MAX).pos);
                assert_eq!(at(0).normal, at(u16::MAX).normal);
            }
        }
    }

    #[test]
    fn prop_cylinder_switch_separates_cached_vertices_and_preserves_legacy_geometry() {
        let js = JsProps::load().unwrap();
        let key = |on| PropLibrary::key_for_surfaces(&js, &Default::default(), [0.0; 4], on);
        assert_ne!(key(false), key(true));
        let mut b = Builder::with_surfaces(false);
        b.cylinder([0.0; 3], 0.0, 1.0, 0.5, 0.25, 6, [255; 3], 1, true);
        assert_eq!(b.opaque.len(), 18 * 3);
        assert!(b.v.iter().all(|v| v.normal[1] == 0 || (v.normal[1] == 127 && v.uv == uv16(0.5, 0.5))));
    }

    /// The shipped vegetation atlas is the one its provenance records: the
    /// library's key follows the provenance, so a mismatch would keep a stale
    /// library (the load also warns).
    #[test]
    fn the_shipped_vegetation_atlas_matches_its_provenance() {
        let name = "ez-vegetation-atlas-v1.png";
        assert!(provenance_atlas_digest(name).is_some());
        assert_eq!(provenance_atlas_digest("another-atlas.png"), None);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../public/assets/vegetation").join(name);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(atlas_digest_note(&path, &bytes), None);
        assert!(atlas_digest_note(&path, b"not the atlas").is_some());
    }

    #[test]
    fn material_parallax_prop_heights_survive_resizing_and_hero_mips() {
        let rgba: Vec<_> = [0, 100, 140, 240].into_iter().flat_map(|h| [9u8, 80, 4, h]).collect();
        let mip0 = prepare_hero_mip0(Some(&(2, 2, rgba.clone())), 2, 2);
        assert_eq!(mip0, rgba);
        assert_eq!(downsample_hero_rgba(&mip0, 2, 2), [9, 80, 4, 120]);
        assert_eq!(resample(2, 2, &rgba, 4, 1), [9, 80, 4, 120]);
        assert_eq!(resample(1, 1, &[9, 80, 4], 3, 1), [9, 80, 4, 255]);
    }

    #[test]
    fn opaque_material_tags_prop_proxy_reads_orm_without_reclassifying_special_hits() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::rt_scene::{RT_DYN_VTAG_FOLIAGE, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_LAMP_GLOW};
        use eo_props::Model;

        let mut materials = Vec::new();
        push_mat(&mut materials, [255; 3], 0.4, 0.5, 0, 0);
        glb_mat(&mut materials, 0, 0.);
        for flags in [P_LAMP_GLOW, crate::authored::F_GLASS, P_LEAF, P_PARK_BOTANICAL, surface_tag_flags(SURFACE_TAG_FOLIAGE)] {
            push_mat(&mut materials, [255; 3], 0.2, 1.0, flags, 0);
        }
        let mut vertices = Vec::new();
        for material in 0..materials.len() as u32 {
            for pos in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
                vertices.push(PropVertex { pos, material, color: [120, 80, 50, 255], ..Default::default() });
            }
        }
        let pole = Model::SignalPole as usize;
        let tree = Model::Tree as usize;
        let mut models = vec![GpuPropModel { meshes: [u32::MAX; 4], ..Default::default() }; 1 + pole.max(tree)];
        models[pole].meshes = [0; 4];
        models[tree].meshes = [1; 4];
        let mut albedo = flat_layer([255; 4], ALBEDO_RES);
        let mut orm = flat_layer([255, 51, 255, 255], AUX_RES);
        // The transparent bottom half must not contribute to the linear G/B mean.
        albedo.chunks_exact_mut(4).skip((ALBEDO_RES * ALBEDO_RES / 2) as usize).for_each(|p| p[3] = 0);
        orm.chunks_exact_mut(4).skip((AUX_RES * AUX_RES / 2) as usize).for_each(|p| p.fill(0));
        let mesh = |count| GpuPropMesh { count, ..Default::default() };
        let lib = PropLibrary {
            indices: (0..vertices.len() as u32).collect(),
            meshes: vec![mesh(vertices.len() as u32), mesh(3)],
            vertices, models, materials, layers: vec![[albedo, vec![], orm]],
            faces: vec![], lens: [[0.0; 4]; 6], alpha_test: 0.5, sources: vec![], missing: vec![],
            big_layers: vec![], tree_species: vec![], tree_dims: vec![], face_count: 0, dome: [0.0; 4],
            arbor: None, leaf_pbr: false, hero_pbr: vec![], hero_repo: None, hero_cache: None, fig: None,
        };
        let cook = |surface_lighting| {
            let features = ShaderFeatures { surface_lighting, ..ShaderFeatures::NONE };
            with_shader_features(features, || lib.build_rt_library())
        };
        let off = cook(false);
        let on = cook(true);
        assert_eq!(off.models.len(), 2);
        assert_eq!(on.models.len(), 2);
        // Plain pole (6/15, 7/14) and mapped surface (3/15, 14/14).
        let expected = [126, 235, RT_DYN_VTAG_LAMP_GLOW, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_FOLIAGE, 0, 0];
        for (a, b) in off.models.iter().zip(&on.models) {
            assert_eq!(a.model_id, b.model_id);
            assert_eq!(a.parts, b.parts);
            let is_tree = a.model_id as usize == tree;
            assert_eq!(b.vertices.len(), if is_tree { 3 } else { 3 * expected.len() });
            for (i, (v, w)) in a.vertices.iter().zip(&b.vertices).enumerate() {
                let (before, after) = (v.color.to_le_bytes(), w.color.to_le_bytes());
                assert_eq!(before[..3], after[..3]);
                assert_eq!(before[3], if i < 6 { 0 } else { expected[i / 3] });
                assert_eq!(after[3], if is_tree { 0 } else { expected[i / 3] });
            }
        }
    }

    #[test]
    fn physical_materials_prop_proxy_retains_opaque_finish_regions() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::rt_scene::{RT_DYN_VTAG_FOLIAGE, RT_DYN_VTAG_GLASS, RT_DYN_VTAG_LAMP_GLOW};

        let mut materials = Vec::new();
        for flags in [0, P_LAMP_GLOW, crate::authored::F_GLASS, P_LEAF] {
            let id = glb_mat(&mut materials, 0, 0.);
            materials[id as usize].flags |= flags;
        }
        let mut albedo = flat_layer([255; 4], ALBEDO_RES);
        let mut orm = flat_layer([255, 51, 255, 255], AUX_RES);
        // Satin metal on the left, rough dielectric on the right, empty padding below.
        for row in orm.chunks_exact_mut((4 * AUX_RES) as usize) {
            for p in row.chunks_exact_mut(4).skip((AUX_RES / 2) as usize) {
                p.copy_from_slice(&[255, 204, 0, 255]);
            }
        }
        let bottom = orm.len() / 2;
        orm[bottom..].fill(0);
        let bottom = albedo.len() / 2;
        albedo[bottom..].fill(0);

        // Two triangles share the diagonal of a single mapped quad. The next triangle
        // lands entirely on transparent padding and the others carry special tags.
        let mut vertices = vec![PropVertex::default()];
        for (u, v, material) in [(0., 0., 0), (1., 0., 0), (1., 0.5, 0), (0., 0.5, 0)]
            .into_iter().chain((0..4).flat_map(|m| {
                let y = if m == 0 { 0.6 } else { 0. };
                [(0., y, m), (1., y, m), (0., y + 0.3, m)]
            }))
        {
            vertices.push(PropVertex { pos: [u, v, 0.], uv: uv16(u, v), material, color: [255; 4], ..Default::default() });
        }
        let mut indices = vec![0, 1, 2, 0, 2, 3];
        indices.extend(4..16);
        let id = eo_props::Model::SignalPole as usize;
        let mut models = vec![GpuPropModel { meshes: [NONE; 4], ..Default::default() }; id + 1];
        models[id].meshes = [0; 4];
        let lib = PropLibrary {
            meshes: vec![GpuPropMesh { base_vertex: 1, count: indices.len() as u32, ..Default::default() }],
            indices, vertices, models, materials, layers: vec![[albedo, vec![], orm]],
            faces: vec![], lens: [[0.0; 4]; 6], alpha_test: 0.5, sources: vec![], missing: vec![],
            big_layers: vec![], tree_species: vec![], tree_dims: vec![], face_count: 0, dome: [0.0; 4],
            arbor: None, leaf_pbr: false, hero_pbr: vec![], hero_repo: None, hero_cache: None, fig: None,
        };
        let cook = |surface_lighting, physical_materials| {
            let features = ShaderFeatures { surface_lighting, physical_materials, ..ShaderFeatures::NONE };
            with_shader_features(features, || lib.build_rt_library().models.remove(0))
        };
        let plain = cook(true, false);
        let mapped = cook(true, true);
        assert_eq!(plain.parts, mapped.parts);
        assert_eq!(plain.vertices.len(), mapped.vertices.len());
        let tags = |m: &crate::rt_scene::RtDynModel| {
            m.vertices.iter().map(|v| v.color.to_le_bytes()[3]).collect::<Vec<_>>()
        };
        let before = tags(&plain);
        let after = tags(&mapped);
        assert!(before[..7].iter().all(|&tag| tag == before[0]));
        assert_eq!(&after[..4], &[235, 20, 20, 235]); // (3/15, 14/14) and (12/15, 0/14)
        assert_eq!(&after[4..7], &before[4..7]);
        assert_eq!(&after[7..10], &[RT_DYN_VTAG_LAMP_GLOW; 3]);
        assert_eq!(&after[10..13], &[RT_DYN_VTAG_GLASS; 3]);
        assert_eq!(&after[13..16], &[RT_DYN_VTAG_FOLIAGE; 3]);
        assert_eq!(tags(&cook(false, true)), tags(&cook(false, false)));
    }

    #[test]
    fn rt_tree_canopy_builds_smooth_green_multilobe_crown() {
        // Synthetic tree crown vertices (spread across 8 octants above a 2 m trunk,
        // plus two far-away outlier twig vertices that must NOT spawn detached floating balls).
        let mut src_verts = Vec::new();
        let mut src_indices = Vec::new();
        for &(x, y, z) in &[
            (-2.0, 3.0, -2.0), (2.0, 3.0, -2.0), (-2.0, 3.0, 2.0), (2.0, 3.0, 2.0),
            (-1.8, 6.5, -1.8), (1.8, 6.5, -1.8), (-1.8, 6.5, 1.8), (1.8, 6.5, 1.8),
            (-1.4, 3.6, -1.4), (1.4, 3.6, -1.4), (-1.4, 3.6, 1.4), (1.4, 3.6, 1.4),
            (-1.3, 6.0, -1.3), (1.3, 6.0, -1.3), (-1.3, 6.0, 1.3), (1.3, 6.0, 1.3),
            (0.0, 7.2, 0.0), (6.5, 9.8, 6.5), // outlier stray twig
        ] {
            src_verts.push(PropVertex { pos: [x, y, z], normal: [0, 127, 0, 0], uv: [0, 0], color: [255; 4], material: 0, pad: 0 });
        }
        for i in 0..6u32 {
            src_indices.extend_from_slice(&[i * 3, i * 3 + 1, i * 3 + 2]);
        }
        let gm = GpuPropMesh { first: 0, count: 0, cut_first: 0, cut_count: src_indices.len() as u32, base_vertex: 0, ..Default::default() };
        let mut out_verts = Vec::new();
        let out_idx = build_rt_tree_canopy(&src_verts, &src_indices, &[], &[], &[], &gm, eo_props::Model::Tree as u32, &mut out_verts);
        // 1-subdivision icosphere = 80 tris (240 indices) per bough tuft; multi-cluster crown >= 5 tufts.
        assert!(out_idx.len() >= 240 * 5, "expected multi-cluster 1-subdiv bough tufts, got {} indices", out_idx.len());
        assert!(!out_verts.is_empty());
        for v in &out_verts {
            let [r, g, b, tag] = v.color.to_le_bytes();
            assert_eq!(tag, crate::rt_scene::RT_DYN_VTAG_FOLIAGE);
            assert!(g > r && g > b, "expected natural coastal olive-green foliage, got rgb=({r},{g},{b})");
            assert!(g <= 145, "foliage sRGB green must stay grounded dark olive (no neon lime pillows), got rgb=({r},{g},{b})");
            // Outlier stray twig at (6.5, 9.8, 6.5) must stay clipped so zero lobes float detached.
            assert!(v.pos[0].abs() <= 4.2 && v.pos[2].abs() <= 4.2, "detached canopy vertex xz=({},{})", v.pos[0], v.pos[2]);
            assert!(v.pos[1] >= 1.2 && v.pos[1] <= 8.8, "crown vertex y={} out of cohesive tree bounds", v.pos[1]);
        }
    }

    #[test]
    fn rt_prop_and_tree_filters_cover_street_furniture_signs_boats_and_all_coastal_trees() {
        use crate::props_lib2::{
            BOAT_BASE, EMBARCADERO_TREE_GRATE, FERRY_BAY_PATIO, FERRY_BISTRO_SET, FERRY_BRONZE_PLAQUE, FERRY_CAFE_PATIO,
            FERRY_DEPARTURES_SIGN, FERRY_GOURMET_COUNTER, FERRY_GREAT_SEAL, FERRY_MARKET_STALL, GRANT_LAMP,
            LAMP_EMBARCADERO, MAX_SIGN_VARIANTS, OH_SIGN_BASE, SIGN_MODEL_BASE, YARD_BACK_BASE, YARD_FENCE,
            YARD_ITEM_BASE, arbor_models::ARBOR_BASE,
            vegetation_models::{V_GARDEN, V_GARDEN_TREE, V_GARDEN_TREES, V_GRASS, V_SHRUB, V_TREE, V_TREES},
        };
        use eo_props::Model as M;
        // Street furniture requested in Pillar 4A must all be traced.
        for m in [
            M::Hydrant, M::WasteBin, M::Bollard, M::ParkingMeter, M::PayStation, M::BikeRack,
            M::NewsBox, M::SandwichBoard, M::Barricade, M::Standpipe, M::WallMeter,
            M::LampCobra, M::LampHistoric, M::LampBanner, M::Bench, M::TransitShelter, M::SignalPole,
        ] {
            assert!(is_rt_prop_model(m as u32), "missing prop model {m:?} in RT");
        }
        // Flat ground pads & tiny grass bunches stay out so they don't starve dynamic slots.
        assert!(!is_rt_prop_model(M::TactilePad as u32));
        assert!(!is_rt_prop_model(M::TreeBasin as u32));
        assert!(!is_rt_prop_model(V_GRASS));
        // Overhead sign stacks, Blender street signs, moored boats, yard fences/items/backs.
        assert!(is_rt_prop_model(OH_SIGN_BASE));
        assert!(is_rt_prop_model(OH_SIGN_BASE + MAX_SIGN_VARIANTS - 1));
        assert!(is_rt_prop_model(SIGN_MODEL_BASE));
        assert!(is_rt_prop_model(BOAT_BASE));
        assert!(is_rt_prop_model(LAMP_EMBARCADERO));
        assert!(is_rt_prop_model(GRANT_LAMP));
        assert!(!is_rt_tree_model(GRANT_LAMP));
        assert!(is_rt_prop_model(FERRY_CAFE_PATIO));
        assert!(!is_rt_prop_model(EMBARCADERO_TREE_GRATE));
        assert!(!is_rt_prop_model(FERRY_GREAT_SEAL));
        assert!(is_rt_prop_model(FERRY_MARKET_STALL));
        assert!(is_rt_prop_model(FERRY_DEPARTURES_SIGN));
        assert!(is_rt_prop_model(FERRY_BAY_PATIO));
        assert!(is_rt_prop_model(FERRY_BRONZE_PLAQUE));
        assert!(is_rt_prop_model(FERRY_GOURMET_COUNTER));
        assert!(is_rt_prop_model(FERRY_BISTRO_SET));
        assert!(is_rt_prop_model(YARD_FENCE));
        assert!(is_rt_prop_model(YARD_ITEM_BASE));
        assert!(is_rt_prop_model(YARD_BACK_BASE));
        // All 17 coastal trees (not just 0..8), both coastal shrubs, garden shrubs & all 3 garden trees, arbor trees.
        assert_eq!(V_TREES, 17);
        for k in 0..V_TREES {
            assert!(is_rt_tree_model(V_TREE + k), "coastal tree {k} missing from is_rt_tree_model");
            assert!(is_rt_prop_model(V_TREE + k), "coastal tree {k} missing from is_rt_prop_model");
        }
        assert!(is_rt_tree_model(V_SHRUB));
        assert!(is_rt_tree_model(V_SHRUB + 1));
        assert!(is_rt_tree_model(V_GARDEN));
        for k in 0..V_GARDEN_TREES {
            assert!(is_rt_tree_model(V_GARDEN_TREE + k), "garden tree {k} missing");
        }
        assert!(is_rt_tree_model(ARBOR_BASE));
        assert!(is_rt_tree_model(M::Palm as u32));
    }

    #[test]
    fn embarcadero_lamp_extracts_twin_luminaire_sockets_from_shipped_glb() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let js = eo_props::JsProps::load().expect("js props");
        let sockets = district_light_sockets(&repo, &js);
        let (_, twin) = sockets
            .iter()
            .find(|(m, _)| *m == eo_props::Model::LampEmbarcadero)
            .expect("LampEmbarcadero twin sockets missing");
        assert_eq!(twin.len(), 2, "expected 2 twin globe sockets on lampEmbarcadero-v1.glb, got {}", twin.len());
        let mut xs: Vec<f32> = twin.iter().map(|(c, _)| c[0]).collect();
        xs.sort_by(|a, b| a.total_cmp(b));
        assert!((xs[0] + 0.68).abs() < 0.05 && (xs[1] - 0.68).abs() < 0.05, "unexpected twin arm X centers: {xs:?}");
        for (c, params) in twin {
            assert!((c[1] - 4.975).abs() < 0.12, "unexpected globe height y={}", c[1]);
            assert!((params[3] - 0.5).abs() < 1e-4, "each twin globe must carry 0.5 light share, got {}", params[3]);
        }
    }

    #[test]
    fn semantic_surface_tag_parser_maps_all_round2_material_names() {
        let cases = [
            ("lamp_painted_metal:painted-metal", SURFACE_TAG_PAINTED_METAL),
            ("lamp_zinc_cap:metal", SURFACE_TAG_BARE_METAL),
            ("lamp_fasteners:iron", SURFACE_TAG_CAST_IRON),
            ("lamp_glass:emissive-glass", SURFACE_TAG_EMISSIVE_GLASS),
            ("patio_umbrella_canvas:fabric", SURFACE_TAG_FABRIC),
            ("patio_umbrella_wood:wood", SURFACE_TAG_WOOD),
            ("patio_railing_iron:painted-metal", SURFACE_TAG_PAINTED_METAL),
            ("patio_bistro_metal:painted-metal", SURFACE_TAG_PAINTED_METAL),
            ("patio_planter_soil:soil", SURFACE_TAG_SOIL_MULCH),
            ("patio_planter_foliage:foliage", SURFACE_TAG_FOLIAGE),
            ("grate_cast_iron:cast-iron", SURFACE_TAG_CAST_IRON),
            ("grate_steel_rim:steel", SURFACE_TAG_CAST_IRON),
            ("grate_bark_mulch:organic-mulch", SURFACE_TAG_SOIL_MULCH),
            ("ferry-building:ribbon-concrete:concrete", SURFACE_TAG_STONE_CONCRETE),
            ("ferry-building:ribbon-glass:glass-block", SURFACE_TAG_GLASS_BLOCK),
            ("railing_trim:metallic", SURFACE_TAG_BARE_METAL),
            ("bench_bolt:stainless", SURFACE_TAG_BARE_METAL),
            ("fascia:brushed-stainless", SURFACE_TAG_BRUSHED_METAL),
            ("rack:brushed-metal", SURFACE_TAG_BRUSHED_METAL),
            ("lamp_collar:bronze:aged", SURFACE_TAG_BRONZE_COPPER),
            ("brushed-stainless:painted-metal", SURFACE_TAG_PAINTED_METAL),
            ("handle:chrome", SURFACE_TAG_BARE_METAL),
            ("kiosk_pane:glass", SURFACE_TAG_EMISSIVE_GLASS),
            ("kiosk_pane:clear-glass", SURFACE_TAG_EMISSIVE_GLASS),
            ("untagged_material", SURFACE_TAG_GENERIC),
        ];
        for lens in 0..3 {
            let flags = P_LENS | (lens << P_LENS_SHIFT) | surface_tag_flags(SURFACE_TAG_BARE_METAL);
            assert_eq!(surface_tag_of(flags), SURFACE_TAG_BARE_METAL);
        }
        for (name, want) in cases {
            let got = surface_tag_for_material(name);
            assert_eq!(got, want, "material `{name}` mapped to tag {got}, expected {want}");
            let flags = P_TEX | P_GLB_MAPS | P_PARK_BOTANICAL | P_LAMP_GLOW | surface_tag_flags(got);
            assert_eq!(surface_tag_of(flags), want, "flag roundtrip failed for `{name}`");
            assert_eq!(flags & P_PARK_BOTANICAL, P_PARK_BOTANICAL, "surface tag must not clobber bit 27");
        }
    }

    #[test]
    fn embarcadero_hero_glbs_carry_native_4k_maps_and_semantic_tags() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let emb = eo_props::embarcadero_props::load(&repo).expect("embarcadero provenance");
        let check = |label: &str, prop: &eo_props::data::StreetProp, want_tags: &[u32]| {
            let g = read_glb(&repo, prop).unwrap_or_else(|e| panic!("{label}: read_glb failed: {e:#}"));
            for (k, ch_name) in [(0, "albedo"), (1, "normal"), (2, "orm")] {
                let (w, h, _) = g.maps[k].as_ref().unwrap_or_else(|| panic!("{label}: missing {ch_name} map"));
                assert_eq!((*w, *h), (4096, 4096), "{label}: {ch_name} must be native 4096x4096, got {w}x{h}");
            }
            let got_tags: std::collections::BTreeSet<u32> = g.parts.iter().map(|(n, _, _)| surface_tag_for_material(n)).collect();
            for &t in want_tags {
                assert!(got_tags.contains(&t), "{label}: missing expected semantic surface tag {t} (got {got_tags:?} from parts {:?})", g.parts.iter().map(|p| &p.0).collect::<Vec<_>>());
            }
        };
        check("lampEmbarcadero", &emb.lamp, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS]);
        check("ferryCafePatio", &emb.cafe_patio, &[SURFACE_TAG_FABRIC, SURFACE_TAG_WOOD, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_SOIL_MULCH, SURFACE_TAG_FOLIAGE]);
        check("embarcaderoTreeGrate", &emb.tree_grate, &[SURFACE_TAG_CAST_IRON, SURFACE_TAG_SOIL_MULCH]);
        check("ferryGreatSeal", &emb.great_seal, &[SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BRONZE_COPPER]);
        check("ferryMarketStall", &emb.market_stall, &[SURFACE_TAG_WOOD, SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BARE_METAL, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FABRIC]);
        check("ferryDeparturesSign", &emb.departures_sign, &[SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS]);
        check("ferryBayPatio", &emb.bay_patio, &[SURFACE_TAG_WOOD, SURFACE_TAG_FABRIC, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON]);
        check("ferryBronzePlaque", &emb.bronze_plaque, &[SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_STONE_CONCRETE]);
        check("ferryGourmetCounter", &emb.gourmet_counter, &[SURFACE_TAG_WOOD, SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BARE_METAL, SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FABRIC]);
        check("ferryBistroSet", &emb.bistro_set, &[SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_FABRIC, SURFACE_TAG_WOOD, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FOLIAGE]);
        // Verify `ferryDeparturesSign-v1.glb` LED screen anti-glare roughness (`interior2` C5: rough ~ 0.64, metal == 0).
        let dep = read_glb(&repo, &emb.departures_sign).expect("read ferryDeparturesSign");
        let (ow, oh, orm) = dep.maps[2].as_ref().expect("departures ORM");
        let mid_y = oh / 2; // middle of LED display panel (`v in 0.14..0.72`)
        let mid_x = ow / 2;
        let o = (mid_y * ow + mid_x) * 3;
        let led_r = orm[o + 1] as f32 / 255.0;
        let led_m = orm[o + 2] as f32 / 255.0;
        assert!(led_r >= 0.55 && led_r <= 0.76, "departures LED panel must be matte anti-glare (~0.64), got rough={led_r:.3}");
        assert!(led_m <= 0.05, "departures LED panel must remain dielectric, got metal={led_m:.3}");
    }

    #[test]
    fn hero_pbr_bc7_cook_and_disk_cache_roundtrip() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let emb = eo_props::embarcadero_props::load(&repo).expect("embarcadero provenance");
        let asset = HeroPbrAsset {
            label: "embarcaderoTreeGrate".into(),
            path: emb.tree_grate.path.clone(),
            sha256: emb.tree_grate.sha256.clone(),
            bytes: emb.tree_grate.bytes,
        };
        let tmp_dir = std::env::temp_dir().join(format!("eo-hero-bc7-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        // Cook at 64x64 for fast unit-test BC7 roundtrip while validating full mip chain + cache integrity.
        let cooked = cook_or_load_hero_pbr(&repo, Some(&tmp_dir), &asset, 64).expect("cook bc7");
        assert_eq!(cooked.res, 64);
        assert_eq!(cooked.mips, hero_mip_count(64));
        let want_bytes = hero_bc7_chain_bytes(64);
        for c in &cooked.channels {
            assert_eq!(c.len(), want_bytes);
        }
        let cache_file = hero_pbr_cache_path(&tmp_dir, &asset, 64);
        assert!(cache_file.is_file(), "expected cache file at {}", cache_file.display());
        let warm = cook_or_load_hero_pbr(&repo, Some(&tmp_dir), &asset, 64).expect("warm cache read");
        assert_eq!(warm.channels, cooked.channels);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn embarcadero_cooked_library_assigns_semantic_tags_and_hero_layers_with_zero_extra_meshes() {
        use crate::props_lib2::{
            EMBARCADERO_TREE_GRATE, FERRY_BAY_PATIO, FERRY_BISTRO_SET, FERRY_BRONZE_PLAQUE, FERRY_CAFE_PATIO,
            FERRY_DEPARTURES_SIGN, FERRY_GOURMET_COUNTER, FERRY_GREAT_SEAL, FERRY_MARKET_STALL, LAMP_EMBARCADERO,
            LibExtras,
        };
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let js = eo_props::JsProps::load().expect("js props");
        let extras = LibExtras { luminaires: true, ..Default::default() };
        let lib = PropLibrary::cook_full(&repo, &js, 0.30, &extras, [0.0; 4]).expect("cook library");
        assert_eq!(lib.hero_pbr.len(), 10, "expected 10 Embarcadero/Ferry hero PBR assets, got {}", lib.hero_pbr.len());
        let check_model = |model_id: u32, want_hero_param: f32, want_tags: &[u32], require_glow: bool| {
            let model = lib.models[model_id as usize];
            assert_ne!(model.meshes[0], NONE, "model {model_id} missing LOD0 mesh");
            let gm = lib.meshes[model.meshes[0] as usize];
            let mut got_tags = std::collections::BTreeSet::new();
            let mut saw_glow = false;
            for &idx in &lib.indices[gm.first as usize..(gm.first + gm.count) as usize] {
                let v = lib.vertices[(gm.base_vertex + idx as i32) as usize];
                let mat = lib.materials[v.material as usize];
                assert_eq!(mat.params[3], want_hero_param, "model {model_id} vertex missing hero layer param {want_hero_param}");
                assert!(mat.layer > 0, "model {model_id} must keep valid fallback kit layer for --no-photoreal");
                let tag = surface_tag_of(mat.flags);
                got_tags.insert(tag);
                if (mat.flags & P_LAMP_GLOW) != 0 {
                    saw_glow = true;
                    assert_eq!(tag, SURFACE_TAG_EMISSIVE_GLASS);
                }
            }
            for &t in want_tags {
                assert!(got_tags.contains(&t), "model {model_id} LOD0 missing semantic tag {t}; got {got_tags:?}");
            }
            if require_glow {
                assert!(saw_glow, "model {model_id} missing P_LAMP_GLOW on emissive glass vertices");
            }
        };
        check_model(LAMP_EMBARCADERO, 1.0, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS], true);
        check_model(FERRY_CAFE_PATIO, 2.0, &[SURFACE_TAG_FABRIC, SURFACE_TAG_WOOD, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_SOIL_MULCH, SURFACE_TAG_FOLIAGE], false);
        check_model(EMBARCADERO_TREE_GRATE, 3.0, &[SURFACE_TAG_CAST_IRON, SURFACE_TAG_SOIL_MULCH], false);
        check_model(FERRY_GREAT_SEAL, 4.0, &[SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BRONZE_COPPER], false);
        check_model(FERRY_MARKET_STALL, 5.0, &[SURFACE_TAG_WOOD, SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BARE_METAL, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FABRIC], false);
        check_model(FERRY_DEPARTURES_SIGN, 6.0, &[SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS], false);
        check_model(FERRY_BAY_PATIO, 7.0, &[SURFACE_TAG_WOOD, SURFACE_TAG_FABRIC, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON], false);
        check_model(FERRY_BRONZE_PLAQUE, 8.0, &[SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_STONE_CONCRETE], false);
        check_model(FERRY_GOURMET_COUNTER, 9.0, &[SURFACE_TAG_WOOD, SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_BARE_METAL, SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FABRIC], false);
        check_model(FERRY_BISTRO_SET, 10.0, &[SURFACE_TAG_STONE_CONCRETE, SURFACE_TAG_FABRIC, SURFACE_TAG_WOOD, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS, SURFACE_TAG_FOLIAGE], false);
        // Verify `.eopl` cache serialization roundtrips `hero_pbr` intact.
        let tmp = std::env::temp_dir().join(format!("eo-props-lib-roundtrip-{}.eopl", std::process::id()));
        lib.write_cache(&tmp).expect("write eopl");
        let reloaded = PropLibrary::read_cache(&tmp).expect("read eopl");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(reloaded.hero_pbr, lib.hero_pbr);
        assert_eq!(reloaded.materials.len(), lib.materials.len());
    }

    #[test]
    fn chinatown_dragon_lamp_4k_glb_semantic_tags_and_luminaire_socket() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let prop = eo_props::overhead::try_load_chinatown_lamp(&repo).expect("chinatown lamp provenance");
        let g = read_glb(&repo, &prop).expect("verify SHA-256 and read lampGrantDragon-v1.glb");
        assert!(g.positions.len() > 4000, "hero dragon lamp must carry detailed 3D geometry");
        assert!(g.maps[0].is_some() && g.maps[1].is_some() && g.maps[2].is_some(), "4K albedo/normal/orm maps required");
        assert_eq!(g.maps[0].as_ref().map(|(w, h, _)| (*w, *h)), Some((4096, 4096)));
        let tags: std::collections::BTreeSet<u32> = g.parts.iter().map(|(n, _, _)| surface_tag_for_material(n)).collect();
        for want in [SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS] {
            assert!(tags.contains(&want), "lampGrantDragon missing surface tag {want} (got {tags:?})");
        }
        let sockets = luminaire_sockets(&glow_parts(&g));
        assert_eq!(sockets.len(), 1, "expected 1 centered pagoda lantern glow socket");
        let h_center = sockets[0].1[2];
        assert!((h_center - 5.12).abs() < 0.05, "lantern glow height {h_center} must match LAMP_HEAD.column 5.12 m");
    }

    #[test]
    fn rt_canopy_adds_lightweight_proxies_for_park_specimens_forked_and_tea_trees_and_off_is_baseline() {
        use crate::props_lib2::{
            TEA_TREE_BASE,
            vegetation_models::{V_FORK, V_SPECIMEN, V_SPECIMENS},
        };
        use crate::rt_scene::{RT_DYN_PART_FOLIAGE, RT_DYN_VTAG_FOLIAGE, with_rt_canopy};
        use crate::shade_fix::{FORK_MODELS, TEA_TREE_MODELS, with_enabled as with_shade_fix};

        // Off: zero change to baseline RT tree membership.
        with_shade_fix(false, || {
            with_rt_canopy(false, || {
                for m in (V_SPECIMEN..V_SPECIMEN + V_SPECIMENS)
                    .chain(V_FORK..V_FORK + FORK_MODELS)
                    .chain(TEA_TREE_BASE..TEA_TREE_BASE + TEA_TREE_MODELS)
                {
                    assert!(!is_rt_canopy_proxy_model(m));
                    assert!(!is_rt_tree_model(m));
                    assert!(!is_rt_prop_model(m));
                }
            });
        });

        // On: park specimens, forked grove trees, and tea trees all join as RT canopy proxy models.
        with_shade_fix(false, || {
            with_rt_canopy(true, || {
                for m in (V_SPECIMEN..V_SPECIMEN + V_SPECIMENS)
                    .chain(V_FORK..V_FORK + FORK_MODELS)
                    .chain(TEA_TREE_BASE..TEA_TREE_BASE + TEA_TREE_MODELS)
                {
                    assert!(is_rt_canopy_proxy_model(m), "model {m} should be an RT canopy proxy");
                    assert!(is_rt_tree_model(m), "model {m} should be an RT tree");
                    assert!(is_rt_prop_model(m), "model {m} should be an RT prop");
                }
            });
        });

        // Verify lightweight canopy + trunk proxy vertex count stays ultra-compact (<= 108 verts/model).
        let mut src_verts = Vec::new();
        let mut src_indices = Vec::new();
        // Synthetic trunk (0..6) + crown cutout cards (6..30).
        for i in 0..6u32 {
            let a = i as f32 * std::f32::consts::TAU / 6.0;
            src_verts.push(PropVertex { pos: [a.cos() * 0.25, if i < 3 { 0.0 } else { 4.0 }, a.sin() * 0.25], normal: [0, 127, 0, 0], uv: [0; 2], color: [90, 70, 50, 255], material: 0, pad: 0 });
        }
        src_indices.extend_from_slice(&[0, 1, 2, 3, 4, 5]);
        let cut_first = src_indices.len() as u32;
        for i in 0..24u32 {
            let a = i as f32 * 0.618 * std::f32::consts::TAU;
            let r = 1.5 + (i % 3) as f32 * 0.6;
            let y = 3.5 + (i % 4) as f32 * 0.9;
            src_verts.push(PropVertex { pos: [a.cos() * r, y, a.sin() * r], normal: [0, 127, 0, 0], uv: [0; 2], color: [52, 98, 38, 255], material: 0, pad: 0 });
            src_indices.push(6 + i);
        }
        let gm = GpuPropMesh { first: 0, count: 6, base_vertex: 0, cut_first, cut_count: 24, glass_slot: 0, glass_count: 0, pad: 0 };
        let mats = [PropMaterial { base: [1.0, 1.0, 1.0, 1.0], emissive: [0.0; 4], params: [0.8, 0.0, 0.0, 0.0], layer: -1, flags: P_LEAF, rough_flatten: 0.0, thin_absorption: 0.0 }];
        let mut out_verts = Vec::new();
        let trunk_idx = build_rt_trunk_proxy(&src_verts, &src_indices, &gm, &mut out_verts);
        let trunk_verts = out_verts.len();
        let crown_idx = build_rt_tree_canopy_ex(&src_verts, &src_indices, &mats, &[], &[], &gm, V_FORK, &mut out_verts, 8, false, true);
        let crown_verts = out_verts.len() - trunk_verts;
        assert_eq!(trunk_verts, 12, "6-sided trunk prism should be 12 vertices");
        assert_eq!(trunk_idx.len(), 36, "6-sided trunk prism should be 12 triangles");
        assert!(crown_idx.len() >= 60, "canopy proxy must emit foliage triangles");
        assert!(crown_verts <= 8 * 12, "lightweight canopy proxy must stay <= 96 vertices, got {crown_verts}");
        assert!(out_verts[trunk_verts..].iter().all(|v| v.color.to_le_bytes()[3] == RT_DYN_VTAG_FOLIAGE));
        assert_eq!(RT_DYN_PART_FOLIAGE, 2);
    }

    #[test]
    fn prop_library_cache_key_isolates_corridor_grass_only_when_ground_plants_active() {
        let js = eo_props::JsProps::load().expect("js props");
        let extras = crate::props_lib2::LibExtras::default();
        // When ground_plants is off (e.g. default medium), corridor_grass does not alter the key.
        let k_none_off = PropLibrary::key_for_inputs(&js, &extras, [0.0; 4], false, 0, false);
        let k_none_on = PropLibrary::key_for_inputs(&js, &extras, [0.0; 4], false, 0, true);
        assert_eq!(k_none_off, k_none_on, "default medium cache key must stay unchanged when ground_plants == 0");

        // Under partial or full ground_plants flags, corridor_grass isolates its cooked species cache.
        for bits in [eo_props::ground_plants::BASIN, eo_props::ground_plants::CRACK, eo_props::ground_plants::ALL] {
            let k_off = PropLibrary::key_for_inputs(&js, &extras, [0.0; 4], false, bits, false);
            let k_on = PropLibrary::key_for_inputs(&js, &extras, [0.0; 4], false, bits, true);
            assert_ne!(k_off, k_on, "corridor_grass must salt PropLibrary cache key when ground_plants={bits:#x}");
        }
    }

    #[test]
    fn vlog_street_assets_cook_six_4k_hero_slots_only_when_enabled() {
        use crate::props_lib2::{
            LibExtras, RECOLOGY_CART_CLUSTER, SF_AWSS_HYDRANT, SF_BIGBELLY_BIN, SF_CAFE_PARKLET,
            SF_GAMEWELL_BOX, SF_KIOSK_JCDECAUX,
        };
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let js = eo_props::JsProps::load().expect("js props");

        // Default medium (`vlog_street_assets: false`) isolates its key & cooks 0 vlog slots.
        let extras_off = LibExtras::default();
        let extras_on = LibExtras { vlog_street_assets: true, ..Default::default() };
        let k_off = PropLibrary::key_for_inputs(&js, &extras_off, [0.0; 4], false, 0, false);
        let k_on = PropLibrary::key_for_inputs(&js, &extras_on, [0.0; 4], false, 0, false);
        assert_ne!(k_off, k_on, "vlog_street_assets must isolate PropLibrary cache key");

        let Some(vlog) = eo_assets::vlog_props::try_load(&repo) else {
            eprintln!("vlog_street_assets: provenance not present yet; skipping full 6-GLB cook assertion");
            return;
        };
        let lib = PropLibrary::cook_full(&repo, &js, 0.30, &extras_on, [0.0; 4]).expect("cook vlog library");
        assert_eq!(lib.hero_pbr.len(), 16, "expected 10 Embarcadero + 6 SF vlog hero PBR assets, got {}", lib.hero_pbr.len());
        let slots: &[(u32, &eo_assets::vlog_props::VlogPropEntry, f32, &[u32])] = &[
            (RECOLOGY_CART_CLUSTER, &vlog.recology_cart_cluster, 11.0f32, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON]),
            (SF_GAMEWELL_BOX, &vlog.sf_gamewell_box, 12.0, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_EMISSIVE_GLASS]),
            (SF_KIOSK_JCDECAUX, &vlog.sf_kiosk_jcdecaux, 13.0, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_BRONZE_COPPER, SURFACE_TAG_EMISSIVE_GLASS]),
            (SF_CAFE_PARKLET, &vlog.sf_cafe_parklet, 14.0, &[SURFACE_TAG_WOOD, SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_SOIL_MULCH, SURFACE_TAG_FOLIAGE, SURFACE_TAG_EMISSIVE_GLASS]),
            (SF_AWSS_HYDRANT, &vlog.sf_awss_hydrant, 15.0, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_BRONZE_COPPER]),
            (SF_BIGBELLY_BIN, &vlog.sf_bigbelly_bin, 16.0, &[SURFACE_TAG_PAINTED_METAL, SURFACE_TAG_BARE_METAL, SURFACE_TAG_CAST_IRON, SURFACE_TAG_EMISSIVE_GLASS]),
        ];
        for &(slot, entry, want_hero_param, want_tags) in slots {
            let prop = eo_props::data::StreetProp {
                path: entry.path.clone(),
                sha256: entry.sha256.clone(),
                bytes: entry.bytes,
                triangles: entry.triangles,
                dimensions_m: Some(entry.dimensions_m.to_vec()),
            };
            let g = read_glb(&repo, &prop).unwrap_or_else(|e| panic!("{}: read_glb failed: {e:#}", entry.key));
            for (k, ch_name) in [(0, "albedo"), (1, "normal"), (2, "orm")] {
                let (w, h, _) = g.maps[k].as_ref().unwrap_or_else(|| panic!("{}: missing {ch_name} map", entry.key));
                assert_eq!((*w, *h), (4096, 4096), "{}: {ch_name} must be native 4096x4096, got {w}x{h}", entry.key);
            }
            let model = lib.models[slot as usize];
            assert_ne!(model.meshes[0], NONE, "{} missing LOD0 mesh", entry.key);
            assert_eq!(model.meshes[1], model.meshes[0], "{} LOD1 must retain full m0 geometry to avoid dome/poster shredding", entry.key);
            assert_ne!(model.meshes[2], NONE, "{} missing LOD2 mesh", entry.key);
            assert!(model.lod[3] > 0.0 && model.lod[3] <= 150.0, "{} must enforce distance culling (got {:?})", entry.key, model.lod);
            let gm = lib.meshes[model.meshes[0] as usize];
            let mut got_tags = std::collections::BTreeSet::new();
            for &idx in &lib.indices[gm.first as usize..(gm.first + gm.count) as usize] {
                let v = lib.vertices[(gm.base_vertex + idx as i32) as usize];
                let mat = lib.materials[v.material as usize];
                assert_eq!(mat.params[3], want_hero_param, "{} vertex missing hero BC7 layer param", entry.key);
                assert!(mat.layer > 0, "{} must keep valid fallback kit layer", entry.key);
                got_tags.insert(surface_tag_of(mat.flags));
            }
            for &t in want_tags {
                assert!(got_tags.contains(&t), "{} LOD0 missing semantic tag {t}; got {got_tags:?}", entry.key);
            }
        }
        // Verify `.eopl` cache serialization roundtrips all 9 `hero_pbr` layers intact.
        let tmp = std::env::temp_dir().join(format!("eo-vlog-props-lib-roundtrip-{}.eopl", std::process::id()));
        lib.write_cache(&tmp).expect("write eopl");
        let reloaded = PropLibrary::read_cache(&tmp).expect("read eopl");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(reloaded.hero_pbr, lib.hero_pbr);
        assert_eq!(reloaded.materials.len(), lib.materials.len());
    }

    #[test]
    fn street_props_4k_cook_ten_4k_hero_slots_only_when_enabled() {
        use crate::props_lib2::LibExtras;
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let js = eo_props::JsProps::load().expect("js props");

        let extras_off = LibExtras::default();
        let extras_on = LibExtras { street_props_4k: true, ..Default::default() };
        let k_off = PropLibrary::key_for_inputs(&js, &extras_off, [0.0; 4], false, 0, false);
        let k_on = PropLibrary::key_for_inputs(&js, &extras_on, [0.0; 4], false, 0, false);
        assert_ne!(k_off, k_on, "street_props_4k must isolate PropLibrary cache key");

        let Some(p4k) = eo_assets::street_props_4k::try_load(&repo) else {
            eprintln!("street_props_4k: provenance not present; skipping full 10-GLB cook assertion");
            return;
        };
        let lib = PropLibrary::cook_full(&repo, &js, 0.30, &extras_on, [0.0; 4]).expect("cook 4k props library");
        assert_eq!(lib.hero_pbr.len(), 20, "expected 10 Embarcadero + 10 4K street props, got {}", lib.hero_pbr.len());
        let slots: &[(&str, eo_props::Model)] = &[
            ("transitShelter", eo_props::Model::TransitShelter),
            ("bench", eo_props::Model::Bench),
            ("lampHistoric", eo_props::Model::LampHistoric),
            ("parkingMeter", eo_props::Model::ParkingMeter),
            ("payStation", eo_props::Model::PayStation),
            ("mailbox", eo_props::Model::Mailbox),
            ("newsBox", eo_props::Model::NewsBox),
            ("bikeRack", eo_props::Model::BikeRack),
            ("cafeSet", eo_props::Model::CafeSet),
            ("sandwichBoard", eo_props::Model::SandwichBoard),
        ];
        for &(key, model_id) in slots {
            let entry = p4k.get(key).unwrap_or_else(|| panic!("missing {key} entry"));
            assert!(entry.bytes > 0, "{key} missing positive byte length");
            let model = lib.models[model_id as usize];
            assert_ne!(model.meshes[0], NONE, "{key} missing LOD0 mesh");
            assert_eq!(model.meshes[1], model.meshes[0], "{key} LOD1 must retain full m0 geometry");
            assert_ne!(model.meshes[2], NONE, "{key} missing LOD2 mesh");
            let gm = lib.meshes[model.meshes[0] as usize];
            let v0 = lib.vertices[(gm.base_vertex + lib.indices[gm.first as usize] as i32) as usize];
            let mat = lib.materials[v0.material as usize];
            assert!(mat.params[3] >= 1.0, "{key} missing 4K BC7 hero_pbr layer binding");
            assert!(mat.layer > 0, "{key} must keep valid fallback kit layer");
        }
        let tmp = std::env::temp_dir().join(format!("eo-street-props-4k-roundtrip-{}.eopl", std::process::id()));
        lib.write_cache(&tmp).expect("write eopl");
        let reloaded = PropLibrary::read_cache(&tmp).expect("read eopl");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(reloaded.hero_pbr, lib.hero_pbr);
    }
}

/// (`--interior-light`) The mesh the rays take of a thing one can go into: its inside, when that
/// is a glazed one (`mesh`, the model's near mesh with its panes apart). The far hull is a shell
/// with the windows solid: from inside, every ray met it, no daylight came in, and the walls a
/// ray did meet were not the walls drawn. The panes are left out, as the houses' clear glass is.
pub(crate) fn cabin_mesh<'a>(mesh: u32, meshes: &'a [GpuPropMesh], base: bool) -> Option<&'a GpuPropMesh> {
    meshes.get(mesh as usize).filter(|g| base && g.glass_count >= 3 && g.count >= 3)
}

#[cfg(test)]
mod cabin_tests {
    use super::*;

    #[test]
    fn the_rays_take_a_glazed_inside_with_its_panes_left_out() {
        let mesh = |count, glass_count| GpuPropMesh { count, glass_count, ..Default::default() };
        let meshes = [mesh(9, 0), mesh(30, 6)];
        assert_eq!(cabin_mesh(1, &meshes, true).map(|g| g.count), Some(30));
        assert!(cabin_mesh(0, &meshes, true).is_none() && cabin_mesh(1, &meshes, false).is_none() && cabin_mesh(7, &meshes, true).is_none());
    }
}
