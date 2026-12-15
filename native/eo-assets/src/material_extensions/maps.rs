//! Core glTF maps and optional material layers. Different slots may
//! share one image while assigning different colour spaces, UVs and channels.

use anyhow::{Context, Result, ensure};
use super::MapSource;
use glam::{Vec2, Vec4};
use gltf::texture::WrappingMode;
use serde_json::Value;
use std::{collections::HashMap, path::Path, sync::Arc};

/// The discriminants also identify the texture's role in the shader and cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum MapKind {
    Specular = 0,              // A
    SpecularColor = 1,         // sRGB
    Clearcoat = 2,             // R
    ClearcoatRoughness = 3,    // G
    ClearcoatNormal = 4,       // XYZ
    Anisotropy = 5,            // RG direction, B strength
    SheenColor = 6,            // sRGB
    SheenRoughness = 7,        // A
    Transmission = 8,          // R
    Thickness = 9,             // G
    Iridescence = 10,          // R
    IridescenceThickness = 11, // G
    DiffuseTransmission = 12,  // A
    DiffuseTransmissionColor = 13, // sRGB
    BaseColor = 14, // sRGB, linear alpha
    MetallicRoughness = 15, // G roughness, B metalness
    Normal = 16, // XYZ
    Occlusion = 17, // R
    Emissive = 18, // sRGB
    ScatterStrength = 19, // A
    MultiscatterColor = 20, // sRGB
}

const SLOTS: &[(MapKind, &str, &str)] = &[
    (MapKind::Specular, "KHR_materials_specular", "specularTexture"),
    (MapKind::SpecularColor, "KHR_materials_specular", "specularColorTexture"),
    (MapKind::Clearcoat, "KHR_materials_clearcoat", "clearcoatTexture"),
    (MapKind::ClearcoatRoughness, "KHR_materials_clearcoat", "clearcoatRoughnessTexture"),
    (MapKind::ClearcoatNormal, "KHR_materials_clearcoat", "clearcoatNormalTexture"),
    (MapKind::Anisotropy, "KHR_materials_anisotropy", "anisotropyTexture"),
    (MapKind::SheenColor, "KHR_materials_sheen", "sheenColorTexture"),
    (MapKind::SheenRoughness, "KHR_materials_sheen", "sheenRoughnessTexture"),
    (MapKind::Transmission, "KHR_materials_transmission", "transmissionTexture"),
    (MapKind::Thickness, "KHR_materials_volume", "thicknessTexture"),
    (MapKind::Iridescence, "KHR_materials_iridescence", "iridescenceTexture"),
    (MapKind::IridescenceThickness, "KHR_materials_iridescence", "iridescenceThicknessTexture"),
    (MapKind::DiffuseTransmission, "KHR_materials_diffuse_transmission", "diffuseTransmissionTexture"),
    (MapKind::DiffuseTransmissionColor, "KHR_materials_diffuse_transmission", "diffuseTransmissionColorTexture"),
    (MapKind::ScatterStrength, "KHR_materials_scatter", "scatterStrengthTexture"),
    (MapKind::MultiscatterColor, "KHR_materials_scatter", "multiscatterColorTexture"),
];

impl MapKind {
    pub fn is_srgb(self) -> bool {
        matches!(self, Self::SpecularColor | Self::SheenColor | Self::DiffuseTransmissionColor | Self::BaseColor | Self::Emissive | Self::MultiscatterColor)
    }

    pub(crate) fn from_index(index: u32) -> Option<Self> {
        SLOTS.iter().map(|s| s.0)
            .chain([Self::BaseColor, Self::MetallicRoughness, Self::Normal, Self::Occlusion, Self::Emissive])
            .find(|&kind| kind as u32 == index)
    }
}

/// The gltf crate validates its own extensions. The material extensions
/// decoded here live in its generic extension dictionary, so account for
/// those before validation and still reject any unknown required extension.
pub fn parse_glb(bytes: &[u8]) -> gltf::Result<gltf::Gltf> {
    let mut gltf = gltf::Gltf::from_slice_without_validation(bytes)?;
    let mut root = gltf.document.into_json();
    root.extensions_required.retain(|k| {
        !matches!(k.as_str(), "KHR_materials_ior" | "KHR_materials_dispersion" | "KHR_texture_transform")
            && !SLOTS.iter().any(|(_, ext, _)| k == ext)
    });
    gltf.document = gltf::Document::from_json(root)?;
    Ok(gltf)
}

/// TEXCOORD_0 or TEXCOORD_1, transformed by scale, then rotation about (0,0), then offset.
/// RGB bytes retain their original encoding. Alpha is always linear.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtensionMap {
    pub kind: MapKind,
    pub uv_set: u32,
    /// Base colour alpha handling: -2 opaque, -1 blend, otherwise mask threshold.
    pub alpha_cutoff: f32,
    pub width: u32,
    pub height: u32,
    pub rgba: Arc<[u8]>,
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
    /// Tangent normal scale, or strength for an occlusion map.
    pub normal_scale: f32,
    /// Per-axis addressing: repeat (0), clamp to edge (1), mirrored repeat (2).
    pub wrap: [u32; 2],
}

impl ExtensionMap {
    /// Bilinear level-zero sample in linear space, before applying factors.
    pub fn sample(&self, uv: [f32; 2]) -> [f32; 4] {
        let scaled = Vec2::from(uv) * Vec2::from(self.scale);
        let p = Vec2::from_angle(self.rotation).rotate(scaled) + Vec2::from(self.offset);
        let texel = p * Vec2::new(self.width as f32, self.height as f32) - Vec2::splat(0.5);
        let base = texel.floor();
        let f = texel - base;
        fn address(i: i64, size: u32, mode: u32) -> usize {
            let n = i64::from(size);
            let j = match mode {
                1 => i.clamp(0, n - 1),
                2 => {
                    let j = i.rem_euclid(2 * n);
                    j.min(2 * n - 1 - j)
                }
                _ => i.rem_euclid(n),
            };
            j as usize
        }
        let tap = |x, y| {
            let x = address((base.x + x) as i64, self.width, self.wrap[0]);
            let y = address((base.y + y) as i64, self.height, self.wrap[1]);
            let i = 4 * (y * self.width as usize + x);
            let mut v = Vec4::from_array(std::array::from_fn(|k| self.rgba[i + k] as f32 / 255.));
            if self.kind.is_srgb() {
                let lut = crate::interiors::srgb_to_linear_lut();
                for k in 0..3 { v[k] = lut[self.rgba[i + k] as usize]; }
            }
            v
        };
        tap(0., 0.).lerp(tap(1., 0.), f.x).lerp(tap(0., 1.).lerp(tap(1., 1.), f.x), f.y).to_array()
    }
}

fn wrap(mode: WrappingMode) -> u32 {
    match mode {
        WrappingMode::Repeat => 0,
        WrappingMode::ClampToEdge => 1,
        WrappingMode::MirroredRepeat => 2,
    }
}

fn slots<'a>(m: &'a gltf::Material<'_>) -> impl Iterator<Item = (MapKind, &'a Value)> {
    let extensions = m.extensions();
    SLOTS.iter().filter_map(move |&(kind, ext, key)| {
        Some((kind, extensions?.get(ext)?.get(key)?))
    })
}

pub(crate) fn has_maps(doc: &gltf::Document) -> bool {
    doc.as_json().materials.iter().any(|m| {
        let pbr = &m.pbr_metallic_roughness;
        pbr.base_color_texture.is_some() || pbr.metallic_roughness_texture.is_some()
            || m.normal_texture.is_some() || m.occlusion_texture.is_some() || m.emissive_texture.is_some()
    }) || doc.materials().any(|m| m.extensions().is_some() && slots(&m).next().is_some())
}

fn pair(v: &Value, fallback: f32) -> [f32; 2] {
    [super::number(&v[0], fallback), super::number(&v[1], fallback)]
}

struct Decoded {
    width: u32,
    height: u32,
    rgba: Arc<[u8]>,
}

/// One per GLB. No image is decoded until a material references it.
pub struct MapReader<'a> {
    doc: &'a gltf::Document,
    blob: &'a [u8],
    images: HashMap<usize, Decoded>,
    source: MapSource<'a>,
    include_core: bool,
}

impl<'a> MapReader<'a> {
    pub fn new(doc: &'a gltf::Document, blob: &'a [u8]) -> Self {
        Self::with_source(doc, blob, MapSource::All)
    }

    pub(crate) fn with_source(doc: &'a gltf::Document, blob: &'a [u8], source: MapSource<'a>) -> Self {
        let include_core = !matches!(source, MapSource::ExtensionsOnly);
        Self { doc, blob, images: HashMap::new(), source, include_core }
    }

    /// Resolve pinned relative image URIs beside a verified GLB. The caller
    /// rechecks these dependencies with ExternalImage::read on cache hits.
    pub fn verified(mut self, directory: &'a Path, images: &'a mut Vec<super::ExternalImage>) -> Self {
        self.source = MapSource::Verified(directory, images);
        self
    }

    /// Specialized cooks that already supply their own core maps.
    pub fn extensions_only(mut self) -> Self {
        self.include_core = false;
        self
    }

    fn map(&mut self, kind: MapKind, texture: gltf::Texture<'_>, coord: u32, transform: &Value,
        normal_scale: f32) -> Result<ExtensionMap> {
        let uv_set = match transform.get("texCoord") {
            Some(v) => u32::try_from(v.as_u64().context("invalid transformed texCoord")?)?,
            None => coord,
        };
        ensure!(uv_set <= 1, "{kind:?} requires TEXCOORD_0 or TEXCOORD_1");
        let source = texture.source().index();
        let image = match self.images.entry(source) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let (width, height, pixels) = super::images::decode_image(self.doc, self.blob, source, &mut self.source)
                    .with_context(|| format!("decoding image {source} for {kind:?}"))?;
                e.insert(Decoded { width, height, rgba: pixels.into() })
            }
        };
        let sampler = texture.sampler();
        Ok(ExtensionMap {
            kind, uv_set, alpha_cutoff: 0.,
            width: image.width,
            height: image.height,
            rgba: Arc::clone(&image.rgba),
            offset: pair(&transform["offset"], 0.),
            scale: pair(&transform["scale"], 1.),
            rotation: super::number(&transform["rotation"], 0.),
            normal_scale,
            wrap: [wrap(sampler.wrap_s()), wrap(sampler.wrap_t())],
        })
    }

    pub fn read_extensions(&mut self, m: &gltf::Material<'_>) -> Result<Vec<ExtensionMap>> {
        let mut maps = Vec::new();
        if m.extensions().is_none() { return Ok(maps); }
        for (kind, info) in slots(m) {
            let index = info["index"].as_u64().context("missing extension texture index")?;
            let texture = self.doc.textures().nth(index.try_into()?).context("invalid extension texture index")?;
            let transform = &info["extensions"]["KHR_texture_transform"];
            let coord = match info.get("texCoord") {
                Some(v) => u32::try_from(v.as_u64().context("invalid extension texCoord")?)?,
                None => 0,
            };
            maps.push(self.map(kind, texture, coord, transform, super::number(&info["scale"], 1.))?);
        }
        Ok(maps)
    }

    pub fn read(&mut self, m: &gltf::Material<'_>) -> Result<Vec<ExtensionMap>> {
        let mut maps = self.read_extensions(m)?;
        if !self.include_core { return Ok(maps); }
        const TRANSFORM: &str = "KHR_texture_transform";
        let pbr = m.pbr_metallic_roughness();
        for (kind, info) in [
            (MapKind::BaseColor, pbr.base_color_texture()),
            (MapKind::MetallicRoughness, pbr.metallic_roughness_texture()),
            (MapKind::Emissive, m.emissive_texture()),
        ] {
            if let Some(t) = info {
                let mut map = self.map(kind, t.texture(), t.tex_coord(), t.extension_value(TRANSFORM).unwrap_or(&Value::Null), 1.)?;
                if kind == MapKind::BaseColor {
                    map.alpha_cutoff = match m.alpha_mode() {
                        gltf::material::AlphaMode::Opaque => -2.,
                        gltf::material::AlphaMode::Blend => -1.,
                        gltf::material::AlphaMode::Mask => m.alpha_cutoff().unwrap_or(0.5),
                    };
                }
                maps.push(map);
            }
        }
        if let Some(t) = m.normal_texture() {
            maps.push(self.map(MapKind::Normal, t.texture(), t.tex_coord(), t.extension_value(TRANSFORM).unwrap_or(&Value::Null), t.scale())?);
        }
        if let Some(t) = m.occlusion_texture() {
            maps.push(self.map(MapKind::Occlusion, t.texture(), t.tex_coord(), t.extension_value(TRANSFORM).unwrap_or(&Value::Null), t.strength())?);
        }
        Ok(maps)
    }
}

pub fn read_maps(doc: &gltf::Document, blob: &[u8], m: &gltf::Material<'_>) -> Result<Vec<ExtensionMap>> {
    MapReader::new(doc, blob).read(m)
}
