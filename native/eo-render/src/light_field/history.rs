//! (`--light-field-link-history`, off by default) The feed's yes/no link answers, kept per
//! half-resolution pixel from one frame to the next (history.wgsl). A still view shoots the
//! same rays every frame; with this, a pixel shoots only the corners it has no answer for, and
//! one pixel in eight shoots all of them, in turn, so what moved is seen within 8 frames.
//!
//! Without the switch nothing here is made: the feed's shader and bindings are unchanged.

use std::cell::Cell;

use glam::{Mat4, Vec3};

use super::support::one;

pub const SWITCHES: [&str; 2] = ["--light-field-link-history", "--no-light-field-link-history"];
/// The rotation's tile, log2 half-resolution pixels (`lf_link_history_tile` in the lab). A
/// whole workgroup re-traces together, so the others' threads do not wait for its rays.
const TILE_SHIFT: u32 = 3;
/// Words a pixel.
const RECORD: u64 = 4;
/// The feed's storage buffers in one stage with the two histories.
const STORAGE_BUFFERS: u32 = 14;

thread_local! { static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) }; }

pub(super) fn requested(args: &[String]) -> bool {
    OVERRIDE.with(Cell::get).unwrap_or_else(|| asked(args))
}

fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

/// The launch switch for the calling thread, in tests.
#[cfg(test)]
pub(crate) fn with_requested<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = OVERRIDE.with(|c| c.replace(Some(on)));
    let out = body();
    OVERRIDE.with(|c| c.set(before));
    out
}

/// Why a requested history is not made.
pub(super) fn unavailable(native: bool, record: bool, limits: &wgpu::Limits) -> Option<&'static str> {
    if !native {
        return Some("requires the native radiance cache (only it shoots link rays)");
    }
    if record {
        return Some("not with the evidence recorder");
    }
    (limits.max_storage_buffers_per_shader_stage < STORAGE_BUFFERS).then_some("too few storage buffers a stage")
}

/// The feed's source with the history spliced in.
pub(super) fn specialize(mut src: String) -> String {
    let guarded = "if(!lrc_connected(world+normal*lf_receiver_start(),pos))";
    if src.contains(guarded) {
        one(&mut src, guarded, "if(!lf_hist_connected(c,i,world+normal*lf_receiver_start(),pos))");
    } else {
        one(&mut src, "if(!lrc_connected(world,pos))", "if(!lf_hist_connected(c,i,world,pos))");
    }
    one(&mut src, "let base=vec3i(floor(g));", "let base=vec3i(floor(g));\n    lf_hist_cascade(c, base + rc.scroll_offset[c].xyz);");
    let sky = "if (c.w <= 0.0 || lf.params.x <= 0.0) {";
    one(&mut src, sky, &format!("{sky}\n        lf_hist_empty(hp);"));
    let normal = "let n = lf_normal(px, c.xyz);";
    one(&mut src, normal, &format!("{normal}\n    lf_hist_begin(hp, c.xyz, n);"));
    let sample = "let e = rc_sample_irradiance(c.xyz + lf.cam.xyz, n, normalize(-c.xyz));";
    one(&mut src, sample, &format!("{sample}\n    lf_hist_store(hp, dot(c.xyz, look.cam_fwd.xyz));"));
    if src.contains(super::posed::PRIMARY) {
        one(&mut src, super::posed::PRIMARY, &format!(
            "{}\n    if (blocker.hit && (blocker.pose.inward > 0. || blocker.pose.owner.y != 0u)) {{ lf_hist_posed = true; }}",
            super::posed::PRIMARY
        ));
    }
    src.push('\n');
    src.push_str(crate::wgsl!("history.wgsl"));
    src
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    prev: [[f32; 4]; 4],
    cur: [[f32; 4]; 4],
    info: [u32; 4],
}

/// The pipeline and layout with the history (made only with the switch).
pub(super) struct Pipeline {
    pub bgl: wgpu::BindGroupLayout,
    pub feed: wgpu::ComputePipeline,
}

impl Pipeline {
    /// `base`: the feed's own four entries; `source`: its assembled shader.
    pub fn new(device: &wgpu::Device, base: &[wgpu::BindGroupLayoutEntry], source: String,
        scene: &wgpu::BindGroupLayout, cache: &wgpu::BindGroupLayout) -> Self {
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let mut entries = base.to_vec();
        entries.push(buffer(7, wgpu::BufferBindingType::Uniform));
        entries.push(buffer(8, wgpu::BufferBindingType::Storage { read_only: true }));
        entries.push(buffer(9, wgpu::BufferBindingType::Storage { read_only: false }));
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("light-field-bgl-history"),
            entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_field.wgsl (link history)"),
            source: wgpu::ShaderSource::Wgsl(specialize(source).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light-field-history"),
            bind_group_layouts: &[Some(scene), Some(&bgl), Some(cache)],
            immediate_size: 0,
        });
        let feed = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lf_feed (link history)"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("lf_feed"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { bgl, feed }
    }
}

/// The view-projection of camera-relative positions. A world one's last column holds the eye
/// against itself, thousands of metres out; a camera-relative one's is the near plane alone,
/// which no reprojection here reads.
fn relative(vp: Mat4) -> Mat4 {
    Mat4::from_cols(vp.x_axis, vp.y_axis, vp.z_axis, glam::Vec4::ZERO)
}

/// The camera and size a kept frame was made with.
#[derive(Clone, Copy)]
struct Made {
    vp: Mat4,
    eye: Vec3,
    size: [u32; 4],
}

impl Made {
    /// This frame's camera-relative position to the kept frame's clip.
    fn reproject(&self, eye: Vec3) -> Mat4 {
        relative(self.vp) * Mat4::from_translation(eye - self.eye)
    }

    fn continues(&self, vp: Mat4, eye: Vec3, size: [u32; 4]) -> bool {
        self.size == size && crate::camera::history_continues(self.vp, self.eye, vp, eye)
    }
}

struct Buffers {
    pixels: (u32, u32),
    uniform: wgpu::Buffer,
    /// Written and read in turn.
    records: [wgpu::Buffer; 2],
    /// `bg[p]` writes `records[p]` and reads the other.
    bg: [Option<wgpu::BindGroup>; 2],
}

/// What is kept between frames.
#[derive(Default)]
pub(super) struct Kept {
    made: Option<Made>,
    buffers: Option<Buffers>,
    /// The record written last.
    at: usize,
    frame: u32,
}

impl Kept {
    /// The next frame shoots every ray.
    pub fn forget(&mut self) {
        self.made = None;
        crate::cache_log::note("light_field_links", "forgotten", 1);
    }

    /// The feed's own textures were replaced.
    pub fn rebind(&mut self) {
        if let Some(b) = &mut self.buffers {
            b.bg = [None, None];
        }
    }

    /// This frame's uniform and the record it writes.
    fn advance(&mut self, vp: Mat4, eye: Vec3, size: [u32; 4], shift: u32) -> (Uniform, usize) {
        let kept = self.made.filter(|m| m.continues(vp, eye, size));
        let uniform = Uniform {
            prev: kept.map_or(Mat4::ZERO, |m| m.reproject(eye)).to_cols_array_2d(),
            cur: relative(vp).to_cols_array_2d(),
            info: [self.frame, u32::from(kept.is_some()), shift, 0],
        };
        self.frame = self.frame.wrapping_add(1);
        self.made = Some(Made { vp, eye, size });
        self.at ^= 1;
        (uniform, self.at)
    }

    /// The bind group of this frame's dispatch. `pixels`: the target's allocation; `base`:
    /// the feed's own four entries.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, pipeline: &Pipeline,
        pixels: (u32, u32), base: &[wgpu::BindGroupEntry<'_>], vp: Mat4, eye: Vec3, size: [u32; 4]) -> wgpu::BindGroup {
        if self.buffers.as_ref().is_none_or(|b| b.pixels != pixels) {
            let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label), size, usage, mapped_at_creation: false,
            });
            let bytes = u64::from(pixels.0) * u64::from(pixels.1) * RECORD * 4;
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
            self.buffers = Some(Buffers {
                pixels,
                uniform: buffer("light-field-history", std::mem::size_of::<Uniform>() as u64,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
                records: [buffer("light-field-links-0", bytes, usage), buffer("light-field-links-1", bytes, usage)],
                bg: [None, None],
            });
            self.made = None;
        }
        let shift = crate::lab::toggle_u32("lf_link_history_tile", TILE_SHIFT).min(TILE_SHIFT);
        let (uniform, at) = self.advance(vp, eye, size, shift);
        let b = self.buffers.as_mut().expect("made above");
        queue.write_buffer(&b.uniform, 0, bytemuck::bytes_of(&uniform));
        b.bg[at].get_or_insert_with(|| {
            let mut entries = base.to_vec();
            entries.push(wgpu::BindGroupEntry { binding: 7, resource: b.uniform.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 8, resource: b.records[1 - at].as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: 9, resource: b.records[at].as_entire_binding() });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("light-field-bg-history"),
                layout: &pipeline.bgl,
                entries: &entries,
            })
        }).clone()
    }
}

#[cfg(test)]
mod tests;
