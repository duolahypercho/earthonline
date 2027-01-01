//! A TAA pixel has one mirror-image position only when one transparent
//! reflection reached it. With several panes the colour is a composition,
//! so use ordinary TAA there instead of the last fragment to reach memory.
use crate::look::ShaderFeatures;
use wgpu::{TextureFormat, TextureUsages, TextureView, TextureViewDimension};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Legacy,
    Counted,
    Unavailable,
}

impl Mode {
    pub(crate) fn select(features: wgpu::Features, f: ShaderFeatures) -> Self {
        if !f.glass_reproject
            || !f.glass_rt
            || !f.rt_reflect
            || f.pt_specular
            || !crate::rt_reflect::lumen_reflections_enabled()
        {
            Self::Legacy
        } else if features.contains(wgpu::Features::TEXTURE_ATOMIC) {
            Self::Counted
        } else {
            Self::Unavailable
        }
    }

    pub(crate) fn counted(self) -> bool {
        self == Self::Counted
    }

    pub(crate) fn writer_type(self) -> wgpu::BindingType {
        use wgpu::StorageTextureAccess as Access;
        wgpu::BindingType::StorageTexture {
            access: if self.counted() {
                Access::Atomic
            } else {
                Access::WriteOnly
            },
            format: if self.counted() {
                TextureFormat::R32Uint
            } else {
                crate::GLASS_HIT_FORMAT
            },
            view_dimension: if self.counted() {
                TextureViewDimension::D2Array
            } else {
                TextureViewDimension::D2
            },
        }
    }

    pub(crate) fn reader_type(self, ordinary: wgpu::BindingType) -> wgpu::BindingType {
        if !self.counted() {
            return ordinary;
        }
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: TextureViewDimension::D2Array,
            multisampled: false,
        }
    }

    pub(crate) fn writer(self, mut source: String) -> String {
        if self == Self::Legacy {
            return source;
        }
        const STORE: &str =
            "textureStore(lk_glass_hit, b_px, vec4<f32>(b_vd + b_img, 0.0, 0.0, 0.0));";
        assert_eq!(source.matches(STORE).count(), 1);
        if self == Self::Unavailable {
            return source.replace(STORE, "");
        }
        source = source.replace(
            "lk_glass_hit: texture_storage_2d<r32float, write>",
            WRITE_TYPE,
        );
        source.replace(STORE, WRITE)
    }

    pub(crate) fn reader(self, source: String) -> String {
        if self == Self::Legacy {
            return source;
        }
        const READ: &str = "dist = textureLoad(rs_glass_hit, p, 0).r;";
        assert_eq!(source.matches(READ).count(), 1);
        if self == Self::Unavailable {
            return source.replace(READ, "");
        }
        source
            .replace("rs_glass_hit: texture_2d<f32>", READ_TYPE)
            .replace(READ, SAMPLE)
    }
}

// The image atomic API has no return value. Keep the number of writers
// independent of the exact positive f32 distance. No writer resets either
// word. Resolve runs after the entire glass draw, including material bins.
const WRITE_TYPE: &str = "lk_glass_hit: texture_storage_2d_array<r32uint, atomic>";
const WRITE: &str = "textureAtomicMax(lk_glass_hit, b_px, 0, bitcast<u32>(b_vd + b_img));
            textureAtomicAdd(lk_glass_hit, b_px, 1, 1u);";
const READ_TYPE: &str = "rs_glass_hit: texture_2d_array<u32>";
const SAMPLE: &str = "let writers = textureLoad(rs_glass_hit, p, 1, 0).r;
        if (writers > 1u) { return vec2f(-1.); }
        if (writers == 1u) { dist = bitcast<f32>(textureLoad(rs_glass_hit, p, 0, 0).r); }";

pub(crate) fn counted_target(device: &wgpu::Device, size: (u32, u32)) -> TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("transparent glass image and coverage"),
            size: wgpu::Extent3d {
                width: size.0.max(1),
                height: size.1.max(1),
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::R32Uint,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::STORAGE_ATOMIC
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub(crate) fn layer(view: &TextureView, index: u32) -> TextureView {
    view.texture().create_view(&wgpu::TextureViewDescriptor {
        base_array_layer: index,
        array_layer_count: Some(1),
        dimension: Some(TextureViewDimension::D2),
        ..Default::default()
    })
}

impl crate::Renderer {
    pub fn glass_history_status(&self) -> serde_json::Value {
        let mode = self.look.sky.glass_history;
        let enabled = self.glass_hit_bgl.is_some();
        let hit = self.glass_hit.lock().unwrap();
        let active = enabled && hit.is_some() && mode.counted();
        let fallback = if active {
            None
        } else if !enabled || mode == Mode::Legacy {
            Some("lumen_glass_reprojection_unavailable")
        } else if mode == Mode::Unavailable {
            Some("texture_atomics_unavailable")
        } else {
            Some("no_current_inline_glass_view")
        };
        serde_json::json!({
            "active": active,
            "fallback_reason":fallback,
            "measurement":"current_frame_target_availability",
            "thin_sheet": "straight_through_transmission",
            "multiple_panes":"ordinary_taa",
            "front_depth_capture": hit.as_ref().is_some_and(|g| g.front.is_some()),
        })
    }
}
