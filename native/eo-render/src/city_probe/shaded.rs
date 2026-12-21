//! Sample the actual early city material pass. A face key shares the
//! fragment's discards, depth test, draw order and stores with HDR. A
//! nearer ordinary surface must overwrite the key with zero. Feedback
//! writers have no color or depth writes, including this extra target.
use crate::{ClassPipelines, Renderer};
use std::sync::{Mutex, OnceLock};
use wgpu::{Device, RenderPipeline, TextureFormat, TextureView};

#[cfg(test)]
mod tests;

pub(super) const NAME: &str = "early_face_key";
pub(crate) const FORMAT: TextureFormat = TextureFormat::R32Uint;
pub(crate) const BYTES: u64 = 1920 * 1080 * 4;
type Pair = (RenderPipeline, RenderPipeline);

pub(super) fn requested() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    super::coverage_enabled()
        && *ENABLED.get_or_init(|| std::env::var("EO_LAB_CITY_PROBE_SHADED").as_deref() == Ok("1"))
}

// Match wgpu's per-component alignment rule. G-buffer storage bytes alone
// undercount formats such as Rgba8Unorm and Rgb10a2Unorm on tile GPUs.
fn fits(limits: &wgpu::Limits, gbuffer: &[TextureFormat]) -> bool {
    if gbuffer.len() + 2 > limits.max_color_attachments as usize {
        return false;
    }
    std::iter::once(crate::look::HDR_FORMAT)
        .chain(gbuffer.iter().copied())
        .chain([FORMAT])
        .try_fold(0u32, |bytes, format| {
            bytes
                .checked_next_multiple_of(format.target_component_alignment()?)?
                .checked_add(format.target_pixel_byte_cost()?)
        })
        .is_some_and(|bytes| bytes <= limits.max_color_attachment_bytes_per_sample)
}

/// One complete build owns its class handles. Independent hot edits never
/// inherit another build's pairs, even with identical layouts and labels.
pub(crate) struct Builder(Mutex<Vec<Pair>>);

impl Builder {
    pub(crate) fn new(device: &Device, gbuffer: &[TextureFormat]) -> Option<Self> {
        if !requested() {
            return None;
        }
        if !fits(&device.limits(), gbuffer) {
            eprintln!("city coverage: no attachment space for early face keys");
            return None;
        }
        Some(Self::empty())
    }

    pub(crate) fn empty() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    pub(crate) fn register(
        &self,
        actual: &RenderPipeline,
        compile: impl FnOnce() -> RenderPipeline,
    ) {
        self.0.lock().unwrap().push((actual.clone(), compile()));
    }

    pub(crate) fn finish(self, device: &Device, target: Option<TextureView>) -> Option<Pipelines> {
        let pairs = self.0.into_inner().unwrap();
        if pairs.is_empty() {
            return None;
        }
        // All serial lab sides can reuse the launch attachment. Only the
        // pipeline handles belong to one side, and each pass clears the view.
        if let Some(view) = target {
            return Some(Pipelines { pairs, view });
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("early opaque city face keys"),
            size: wgpu::Extent3d {
                width: 1920,
                height: 1080,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Some(Pipelines {
            pairs,
            view: texture.create_view(&Default::default()),
        })
    }
}

pub(crate) struct Pipelines {
    pairs: Vec<Pair>,
    view: TextureView,
}

impl Pipelines {
    pub(crate) fn target(&self) -> TextureView {
        self.view.clone()
    }

    pub(super) fn owns(&self, texture: &wgpu::Texture) -> bool {
        self.view.texture() == texture
    }

    fn contains(&self, classes: &ClassPipelines) -> bool {
        [
            Some(&classes.general),
            classes.general_near.as_ref(),
            Some(&classes.street),
            classes.street_near.as_ref(),
            Some(&classes.landmark),
            classes.special.as_ref(),
            classes.glass.as_ref(),
        ]
        .into_iter()
        .flatten()
        .all(|p| self.pairs.iter().any(|(original, _)| original == p))
    }

    pub(crate) fn covers(
        &self,
        rt: &ClassPipelines,
        split: Option<&crate::virtual_texture::split::Active>,
    ) -> bool {
        self.contains(rt) && split.is_none_or(|s| {
            self.contains(&s.pipelines.read)
                && s.pipelines.feedback.as_ref().is_some_and(|writer| self.contains(writer))
        })
    }

    pub(crate) fn for_draw(&self, p: &RenderPipeline) -> &RenderPipeline {
        &self
            .pairs
            .iter()
            .find(|(original, _)| original == p)
            .expect("early opaque pipeline checked before opening the pass")
            .1
    }

    pub(crate) fn attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        wgpu::RenderPassColorAttachment {
            view: &self.view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        }
    }
}

/// Keep depth, HDR, raw geometry and the exact keys. On large scenes only
/// an explicitly requested key sample may drop trailing auxiliary *copies*.
/// The render pass still writes the full set of production attachments.
pub(super) fn fit_snapshot(
    mut total: u64,
    limit: u64,
    surface_sizes: impl Iterator<Item = u64>,
) -> Option<(u64, usize)> {
    let mut omitted = 0;
    for bytes in surface_sizes {
        if total <= limit {
            break;
        }
        total = total.checked_sub(bytes)?;
        omitted += 1;
    }
    (total <= limit).then_some((total, omitted))
}

impl super::Frame {
    pub(crate) fn shaded<'a>(&self, renderer: &'a Renderer) -> Option<&'a Pipelines> {
        let p = renderer.city_shaded.as_ref()?;
        if !self.coverage.as_ref()?.can_measure_faces()
            || !p.covers(renderer.class_rt_pipelines.as_ref()?, renderer.vt_split.as_ref())
        {
            return None;
        }
        Some(p)
    }
}

/// Extend the generated RT output only. Never sample the visibility buffer
/// as a substitute for this fragment's own issued primitive. The original
/// ownership discard already matched this key to the raster at this pixel.
pub(crate) fn source(src: &str, location: usize, routed: bool) -> String {
    const STRUCT: &str = "struct RtgOut {";
    const STORE: &str = "return rtg_pack(shaded);";
    assert_eq!(src.matches(STRUCT).count(), 1);
    assert_eq!(src.matches(STORE).count(), 1);
    let route =
        if routed {
            assert!(src.contains(
                "if (!nanite_owns_fragment(in.object, triangle, in.clip.xy)) { discard; }"
            ));
            r#"
    if (in.object < nanite_owners[0]) {
        let first = nanite_owners[2u + in.object];
        if (first != 0u) {
            result.early_face_key = nanite_owners[first + triangle];
        }
    }"#
        } else {
            ""
        };
    let start = src.find(STRUCT).unwrap();
    let end = start + src[start..].find('}').expect("RT output fields");
    let mut variant = src.to_owned();
    variant.insert_str(
        end,
        &format!("    @location({location}) early_face_key: u32,\n"),
    );
    variant.replacen(
        STORE,
        &format!("var result = rtg_pack(shaded);\n    result.early_face_key = 0u;{route}\n    return result;"),
        1,
    )
}
