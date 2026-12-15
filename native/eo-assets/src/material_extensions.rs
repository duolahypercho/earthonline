//! glTF material factors shared by the model and vehicle cooks.
use bytemuck::{Pod, Zeroable};
use serde_json::Value;

mod maps;
mod images;
pub use images::ExternalImage;
pub(crate) use images::MapSource;
pub use maps::{ExtensionMap, MapKind, MapReader, parse_glb, read_maps};
pub(crate) use maps::has_maps;

/// Invalidate the optional vehicle cache whenever the material cook changes.
pub const COOK_SOURCE: &[u8] = concat!(include_str!("material_extensions.rs"), include_str!("material_extensions/maps.rs"), include_str!("material_extensions/images.rs")).as_bytes();

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MaterialExtensions {
    /// Linear specular colour, strength.
    pub specular: [f32; 4],
    /// Clearcoat, coat roughness, anisotropy strength and rotation in radians.
    pub finish: [f32; 4],
    /// Sheen colour, roughness.
    pub sheen: [f32; 4],
    /// Volume attenuation colour and distance in metres (zero for no attenuation).
    pub attenuation: [f32; 4],
    /// IOR, transmission fraction, volume thickness in model units, dispersion.
    pub optics: [f32; 4],
    /// Iridescence, film IOR and thickness range in nanometres.
    pub film: [f32; 4],
    /// Diffuse transmission colour and weight.
    pub diffuse: [f32; 4],
    /// Linear multiscatter colour, scatter strength.
    pub scatter: [f32; 4],
    pub scatter_anisotropy: f32,
}

impl Default for MaterialExtensions {
    fn default() -> Self {
        Self {
            specular: [1.; 4],
            finish: [0.; 4],
            sheen: [0.; 4],
            attenuation: [1., 1., 1., 0.],
            optics: [1.5, 0., 0., 0.],
            film: [0., 1.3, 100., 400.],
            diffuse: [1., 1., 1., 0.],
            scatter: [1., 1., 1., 0.],
            scatter_anisotropy: 0.,
        }
    }
}

fn number(v: &Value, fallback: f32) -> f32 {
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite())
        .unwrap_or(fallback)
}

fn scalar(v: &Value, key: &str, fallback: f32) -> f32 {
    let x = number(&v[key], fallback);
    if x >= 0. { x } else { fallback }
}

fn colour(v: &Value, key: &str, fallback: f32, w: f32) -> [f32; 4] {
    let mut c = [fallback, fallback, fallback, w];
    if let Some(values) = v[key].as_array().filter(|a| a.len() == 3) {
        for (dst, x) in c.iter_mut().zip(values) {
            *dst = number(x, fallback).max(0.);
        }
    }
    c
}

impl MaterialExtensions {
    pub fn read(m: &gltf::Material<'_>) -> Self {
        let mut p = Self::default();
        let Some(e) = m.extensions() else { return p };
        if let Some(v) = e.get("KHR_materials_specular") {
            p.specular = colour(
                v,
                "specularColorFactor",
                1.,
                scalar(v, "specularFactor", 1.).min(1.),
            );
        }
        if let Some(v) = e.get("KHR_materials_ior") {
            let ior = scalar(v, "ior", 1.5);
            if ior == 0. || ior >= 1. {
                p.optics[0] = ior;
            }
        }
        if let Some(v) = e.get("KHR_materials_clearcoat") {
            p.finish[0] = scalar(v, "clearcoatFactor", 0.).min(1.);
            p.finish[1] = scalar(v, "clearcoatRoughnessFactor", 0.).min(1.);
        }
        if let Some(v) = e.get("KHR_materials_anisotropy") {
            p.finish[2] = scalar(v, "anisotropyStrength", 0.).min(1.);
            p.finish[3] = number(&v["anisotropyRotation"], 0.);
        }
        if let Some(v) = e.get("KHR_materials_sheen") {
            p.sheen = colour(
                v,
                "sheenColorFactor",
                0.,
                scalar(v, "sheenRoughnessFactor", 0.).min(1.),
            );
        }
        if let Some(v) = e.get("KHR_materials_transmission") {
            p.optics[1] = scalar(v, "transmissionFactor", 0.).min(1.);
        }
        if let Some(v) = e.get("KHR_materials_volume") {
            p.optics[2] = scalar(v, "thicknessFactor", 0.);
            p.attenuation = colour(
                v,
                "attenuationColor",
                1.,
                scalar(v, "attenuationDistance", 0.),
            );
        }
        if let Some(v) = e.get("KHR_materials_dispersion") {
            p.optics[3] = scalar(v, "dispersion", 0.);
        }
        if let Some(v) = e.get("KHR_materials_iridescence") {
            let lo = scalar(v, "iridescenceThicknessMinimum", 100.);
            p.film = [
                scalar(v, "iridescenceFactor", 0.).min(1.),
                scalar(v, "iridescenceIor", 1.3).max(1.),
                lo,
                scalar(v, "iridescenceThicknessMaximum", 400.).max(lo),
            ];
        }
        if let Some(v) = e.get("KHR_materials_diffuse_transmission") {
            p.diffuse = colour(
                v,
                "diffuseTransmissionColorFactor",
                1.,
                scalar(v, "diffuseTransmissionFactor", 0.).min(1.),
            );
        }
        if let Some(v) = e.get("KHR_materials_scatter") {
            p.scatter = colour(v, "multiscatterColorFactor", 1., scalar(v, "scatterStrengthFactor", 0.).min(1.));
            p.scatter_anisotropy = number(&v["scatterAnisotropy"], 0.).clamp(-1., 1.);
        }
        p
    }

    /// Appended after the texture descriptors only for scattering volumes.
    pub fn scatter_row(self) -> Option<ExtensionRow> {
        (self.scatter[3] > 0.).then_some(ExtensionRow {
            a: self.scatter,
            b: [self.scatter_anisotropy, 0., 0., 21.],
            c: [0.; 4],
            layer: -1,
            flags: 0,
            extra: [0.; 2],
        })
    }

    /// Two consecutive material records. Neither has a texture nor render flags.
    /// The two spare scalars of each hold diffuse transmission.
    pub fn rows(self) -> [ExtensionRow; 2] {
        let [r, g, b, w] = self.diffuse;
        [
            ExtensionRow {
                a: self.specular,
                b: self.finish,
                c: self.sheen,
                layer: -1,
                flags: 0,
                extra: [r, g],
            },
            ExtensionRow {
                a: self.attenuation,
                b: self.optics,
                c: self.film,
                layer: -1,
                flags: 0,
                extra: [b, w],
            },
        ]
    }
}

/// The parent's otherwise unused coat lane holds -(first row + 1).
/// Non-negative values remain available for built-in finishes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ExtensionRow {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub c: [f32; 4],
    pub layer: i32,
    pub flags: u32,
    pub extra: [f32; 2],
}
