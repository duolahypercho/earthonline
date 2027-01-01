//! Keep the exact single-pane image distance. Two distinct visible panes
//! share one resolved history, selected by their reflected coverage, and
//! transmit the same-frame backing through their authored dielectric paths.
use crate::look::ShaderFeatures;
use wgpu::{TextureFormat, TextureUsages, TextureView, TextureViewDimension};

pub(crate) mod observations;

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
            view_dimension: TextureViewDimension::D2,
        }
    }

    pub(crate) fn reader_type(self, ordinary: wgpu::BindingType) -> wgpu::BindingType {
        if !self.counted() {
            return ordinary;
        }
        wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: TextureViewDimension::D2,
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
        // Material specialization removes this call on sheet-only draws.
        // There is no guessed index or thickness for a zero-volume sheet.
        const PATH: &str = "let path = pbr_path(n, v, pbr_volume);";
        const SHADE: &str = "fn shade(in: VOut) -> vec4<f32> {";
        assert_eq!(source.matches(SHADE).count(), 1);
        // A provider can register two faces of a single dielectric. Leave
        // their existing alpha and mirror depths alone. Only its entering
        // face displaces the background, using the same Fresnel reflectance
        // as the draw. This is separate from authored glTF volume optics.
        let registered = if source.contains(PATH) {
            r#"
            if (PBR_TRANSMISSION && m.flags == (F_VERTEX_COLOUR | F_GLASS | F_BLEND) &&
                m.rough_flatten > 0. && abs(dot(lr_face, v)) > 0. &&
                f0.x > 0. && f0.x < 1. && all(f0 == vec3f(f0.x))) {
                let r = sqrt(f0.x);
                let eta = (1. + r) / (1. - r);
                let side = normalize(lr_face);
                let cosine = dot(side, v);
                if (cosine > 0.) {
                    lr_slab_path = pbr_slab(side, v, m.rough_flatten, eta).xyz;
                    lr_other_depth = b_vd + m.rough_flatten / cosine;
                } else if (cosine < 0.) {
                    // Reserve the reverse path solely for a confirmed second slab.
                    // A single slab still refracts at its entrance only.
                    lr_exit_path = pbr_slab(-side, v, m.rough_flatten, eta).xyz;
                    lr_other_depth = b_vd + m.rough_flatten / cosine;
                }
            }"#
        } else {
            ""
        };
        let mut source = source
            .replace(
                STORE,
                &format!(
                    "{WRITE}\n            lr_pane_hit = vec2f(b_vd, b_vd + b_img);{registered}"
                ),
            )
            .replace(
                PATH,
                &format!("{PATH}\n        lr_slab_path = path.offset;"),
            )
            .replace(SHADE, "fn lr_shade_pane(in: VOut) -> vec4<f32> {");
        source.push_str(crate::wgsl!("glass_history/layers.wgsl"));
        // Keep the depth-tested fragment entry shared with the front
        // receiver. Use the final opacity, after coatings and absorption.
        source.push_str(
            "\nvar<private> lr_face: vec3f;
fn shade(in: VOut) -> vec4<f32> {
    if (in.aux.y > 0.999) { lr_face = in.normal; }
    let pane = lr_shade_pane(in);
    lr_pane_record(vec2i(floor(in.clip.xy)), pane.a);
    return pane;
}\n",
        );
        source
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
        const HDR: &str = "let c = textureLoad(rs_hdr, clamp(p, vec2<i32>(0), dims - 1), 0).rgb;";
        assert_eq!(source.matches(HDR).count(), 1);
        let sample = SAMPLE.replace(
            "if (writers > 1u) { return vec2f(-1.); }",
            "if (writers > 1u) {
                dist = lr_pane_mirror(lr_pane_pair(p, vec2i(textureDimensions(rs_hdr))));
                if (!(dist > 0.)) { return vec2f(-1.); }
            }",
        );
        let mut source = source
            .replace("rs_glass_hit: texture_2d<f32>", READ_TYPE)
            .replace(READ, &sample)
            .replace(HDR, "let px = clamp(p, vec2i(0), dims - 1);
    let c = lr_refract_pair(px, dims, vec2i(textureDimensions(rs_hdr)), textureLoad(rs_hdr, px, 0).rgb);");
        source.push_str(crate::wgsl!("glass_history/resolve.wgsl"));
        source
    }
}

// The image atomic API has no return value. Keep the number of writers
// independent of the exact positive f32 distance. No writer resets either
// word. Resolve runs after the entire glass draw, including material bins.
// Pack the writer counts below the distances. Metal image atomics on
// arrays lose the slice argument in Naga. Both passes use the allocation
// height for the offset, even when the active viewport is smaller.
const WRITE_TYPE: &str = "lk_glass_hit: texture_storage_2d<r32uint, atomic>";
const WRITE: &str = "let hit_rows = i32(textureDimensions(lk_glass_hit).y / 2u);
            if (b_px.y < hit_rows) {
                textureAtomicMax(lk_glass_hit, b_px, bitcast<u32>(b_vd + b_img));
                textureAtomicAdd(lk_glass_hit, b_px + vec2i(0, hit_rows), 1u);
            }";
const READ_TYPE: &str = "rs_glass_hit: texture_2d<u32>";
const SAMPLE: &str = "let hit_rows = i32(textureDimensions(rs_glass_hit).y / 2u);
        if (p.y < hit_rows) {
            let writers = textureLoad(rs_glass_hit, p + vec2i(0, hit_rows), 0).r;
            if (writers > 1u) { return vec2f(-1.); }
            if (writers == 1u) { dist = bitcast<f32>(textureLoad(rs_glass_hit, p, 0).r); }
        }";

fn counted_extent(size: (u32, u32), limit: u32) -> wgpu::Extent3d {
    // A single row keeps the bind group valid on oversized frames.
    // Both shaders see zero usable rows and keep the opaque fallback.
    let (width, height) = if size.0 > 0 && size.1 > 0 && size.0 <= limit / 4 && size.1 <= limit / 4
    {
        (size.0 * 4, size.1 * 4)
    } else if size.0 > 0 && size.1 > 0 && size.0 <= limit / 3 && size.1 <= limit / 4 {
        (size.0 * 3, size.1 * 4)
    } else if size.0 > 0 && size.1 > 0 && size.0 <= limit && size.1 <= limit / 2 {
        // Keep exact single-pane history even when the extra tiles do not fit.
        (size.0, size.1 * 2)
    } else {
        (1, 1)
    };
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

pub(crate) fn counted_target(device: &wgpu::Device, size: (u32, u32)) -> TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("transparent glass image and coverage"),
            size: counted_extent(size, device.limits().max_texture_dimension_2d),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TextureFormat::R32Uint,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::STORAGE_ATOMIC
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::RENDER_ATTACHMENT
                | if cfg!(test) {
                    TextureUsages::COPY_SRC
                } else {
                    TextureUsages::empty()
                },
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl crate::Renderer {
    pub fn glass_history_status(&self) -> serde_json::Value {
        let mode = self.look.sky.glass_history;
        let enabled = self.glass_hit_bgl.is_some();
        let hit = self.glass_hit.lock().unwrap();
        let active = enabled
            && mode.counted()
            && hit.as_ref().is_some_and(|g| g.view.texture().height() > 1);
        let closed = active
            && hit.as_ref().is_some_and(|g| {
                let t = g.view.texture();
                t.width() == g.size.0.saturating_mul(4) && t.height() == g.size.1.saturating_mul(4)
            });
        let layered = closed
            || active
                && hit.as_ref().is_some_and(|g| {
                    let t = g.view.texture();
                    t.width() == g.size.0.saturating_mul(3)
                        && t.height() == g.size.1.saturating_mul(4)
                });
        let fallback = if active {
            None
        } else if !enabled || mode == Mode::Legacy {
            Some("lumen_glass_reprojection_unavailable")
        } else if mode == Mode::Unavailable {
            Some("texture_atomics_unavailable")
        } else if hit.is_some() {
            Some("glass_history_extent_unavailable")
        } else {
            Some("no_current_inline_glass_view")
        };
        serde_json::json!({
            "active": active,
            "fallback_reason":fallback,
            "measurement":"current_frame_target_availability",
            "thin_sheet": "straight_through_transmission",
            "multiple_panes":if layered { "two_ordered_depths_dominant_reflection" } else { "ordinary_taa" },
            "layered_target":layered,
            "double_slab_target":closed,
            "refraction":if layered { "authored_slab_offsets_live_backdrop" } else { "material_fallback" },
            "rear_interface":if layered { "front_exit_projected_at_rear_depth" } else { "material_fallback" },
            "layer_fallback":if closed { "ordinary_unless_ordered_pair_or_two_verified_closed_slabs" } else { "ordinary_for_missing_backing_equal_depth_or_more_than_two" },
            "front_depth_capture": hit.as_ref().is_some_and(|g| g.front.is_some()),
        })
    }
}
