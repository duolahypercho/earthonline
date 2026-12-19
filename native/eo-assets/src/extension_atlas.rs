//! Shared material table layout for optional glTF maps. Images are interned
//! separately from sampler transforms so a packed ORM-like image uploads once.
use crate::material_extensions::{ExtensionMap, ExtensionRow, MapKind};
use std::sync::Arc;

/// One-based offset from the second factor row to an opaque glTF height map.
/// The unused second scalar of its ORM descriptor carries the physical depth.
/// Do this before deduplication so separate finishes can share an image.
pub fn set_height(descriptors: &mut [ExtensionRow], depth_m: f32) -> u32 {
    if depth_m <= 0. { return 0; }
    for (i, row) in descriptors.iter_mut().enumerate() {
        if row.b[3] == MapKind::MetallicRoughness as u32 as f32 {
            row.extra[1] = depth_m;
            return i as u32 + 1;
        }
    }
    0
}

#[test]
fn material_parallax_reuses_only_the_metallic_roughness_descriptor() {
    use bytemuck::Zeroable;
    let mut rows = [ExtensionRow::zeroed(); 2];
    rows[0].b[3] = MapKind::BaseColor as u32 as f32;
    rows[0].extra = [0.25, 0.];
    assert_eq!(set_height(&mut rows, 0.006), 0);
    rows[1].b[3] = MapKind::MetallicRoughness as u32 as f32;
    assert_eq!(set_height(&mut rows, 0.), 0);
    assert_eq!(set_height(&mut rows, 0.006), 2);
    assert_eq!(rows[1].extra, [0., 0.006]);
    assert_eq!(rows[0].extra, [0.25, 0.]);
}

pub const COOK_SOURCE: &[u8] = include_bytes!("extension_atlas.rs");

#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
    pub rgba: Arc<[u8]>,
}

#[derive(Default, Debug, Clone)]
pub struct Atlas {
    pub images: Vec<Image>,
    /// Per-vertex UV pairs for the renderer when both authored sets are needed.
    pub uv_pairs: Vec<[f32; 4]>,
}

impl Atlas {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// The first two rows hold factors. A negative layer in the second row
    /// counts subsequent map descriptors, so ordinary materials stay unchanged.
    pub fn descriptors(&mut self, maps: &[ExtensionMap]) -> Vec<ExtensionRow> {
        maps.iter()
            .map(|m| {
                let image = Image {
                    width: m.width,
                    height: m.height,
                    srgb: m.kind.is_srgb(),
                    rgba: m.rgba.clone(),
                };
                let layer = self
                    .images
                    .iter()
                    .position(|i| *i == image)
                    .unwrap_or_else(|| {
                        self.images.push(image);
                        self.images.len() - 1
                    });
                let (s, c) = m.rotation.sin_cos();
                let [u, v] = m.scale;
                ExtensionRow {
                    a: [c * u, -s * v, s * u, c * v],
                    b: [
                        m.offset[0],
                        m.offset[1],
                        m.normal_scale,
                        m.kind as u32 as f32,
                    ],
                    c: [layer as f32, m.wrap[0] as f32, m.wrap[1] as f32, m.uv_set as f32],
                    layer: -1,
                    flags: 0,
                    extra: if m.kind == MapKind::BaseColor { [m.alpha_cutoff, 0.] } else { [0.; 2] },
                }
            })
            .collect()
    }
}
