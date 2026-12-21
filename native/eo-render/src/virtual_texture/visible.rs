//! `--vt-visible-feedback`: only visible pixels ask for texture pages.
//!
//! The ordinary VT shader adds to a counter on every page lookup. The GPU
//! cannot skip a hidden fragment that writes a buffer, so the city pass runs
//! the whole material of every surface behind the front one. Here the opaque
//! G-buffer pass writes no buffer. Each pixel keeps one of its lookups in an
//! extra attachment, each equally likely, with the number it made. A compute
//! pass adds those to the counters the streaming already reads.
//!
//! Over a page's pixels that sum equals the lookups its visible surface made.
//! A page a few pixels wide can still miss a frame, so the streaming looks at
//! several frames together (`Window`).
//!
//! Draws outside that pass keep the counters: glass, cut-out leaves, hero
//! people and any view without the G-buffer.
use super::specialization::{REMEMBER, WRITES};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const SWITCHES: [&str; 2] = ["--vt-visible-feedback", "--no-vt-visible-feedback"];
/// Page + 1 in the low bits, the missing-page bit, then the number of lookups.
pub(crate) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Uint;
const PAGE: u32 = 0x1ffff;
const MISSING: u32 = 0x20000;
const SHIFT: u32 = 18;
const MOST: u32 = u32::MAX >> SHIFT;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub(super) fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--vt-visible-feedback" => true,
        "--no-vt-visible-feedback" => false,
        _ => on,
    })
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

// Set when the device has no room for one more attachment.
static NO_ROOM: AtomicBool = AtomicBool::new(false);

/// Requested, virtual texturing is on, and the attachment fits.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(|f| f.get()) {
        return on && super::enabled();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args())) && !NO_ROOM.load(Ordering::Relaxed) && super::enabled()
}

/// Whether the G-buffer pass can take the attachment. Call it before any
/// pipeline of that pass is made: they all follow `on`.
pub(crate) fn admit(limits: &wgpu::Limits, gbuffer: &[wgpu::TextureFormat]) -> bool {
    if !on() {
        return false;
    }
    if fits(limits, gbuffer) && super::layout().count() < PAGE as usize {
        return true;
    }
    eprintln!("virtual texturing: no room for page requests in the G-buffer, keeping the shader counters");
    NO_ROOM.store(true, Ordering::Relaxed);
    false
}

pub(super) fn fits(limits: &wgpu::Limits, gbuffer: &[wgpu::TextureFormat]) -> bool {
    let formats = std::iter::once(crate::look::HDR_FORMAT).chain(gbuffer.iter().copied()).chain([FORMAT]);
    let bytes = formats.clone().try_fold(0u32, |sum, f| {
        sum.checked_next_multiple_of(f.target_component_alignment()?)?.checked_add(f.target_pixel_byte_cost()?)
    });
    formats.count() <= limits.max_color_attachments as usize
        && bytes.is_some_and(|n| n <= limits.max_color_attachment_bytes_per_sample)
}

const ASK: &str = "        if (mip == level) { vt_ask(id, uv, entry == 0u); }";

fn request() -> String {
    format!(
        r#"
// (`--vt-visible-feedback`; virtual_texture/visible.rs) One of this pixel's page
// lookups, each equally likely, and how many it made. The bits of the UV seed
// the pick: they differ between pixels and move with the camera's jitter.
var<private> vt_kept: u32;
var<private> vt_lookups: u32;
var<private> vt_seed: u32;
fn vt_ask(id: u32, uv: vec2f, missing: bool) {{
    vt_lookups++;
    vt_seed = (vt_seed ^ bitcast<u32>(uv.x)) * 0x9E3779B1u;
    vt_seed = (vt_seed ^ (vt_seed >> 15u) ^ bitcast<u32>(uv.y)) * 0x85EBCA77u;
    vt_seed ^= vt_seed >> 13u;
    // The nth lookup replaces the kept one with a chance of 1 in n.
    if ((vt_seed >> 16u) * vt_lookups < 65536u) {{
        vt_kept = (id + 1u) | select(0u, {MISSING}u, missing);
    }}
}}
"#
    )
}

/// The G-buffer shader `src` with its page counts moved to an attachment after
/// the ones it has. A shader with no page lookups writes "no request", which
/// also clears the request of a surface it covers.
pub(crate) fn source(mut src: String) -> String {
    let lookups = src.matches("fn vt_lookup(").count();
    let counts = src.matches(WRITES).count();
    let remembers = src.matches(REMEMBER).count();
    assert!(lookups <= 1 && counts + remembers == lookups, "unknown page lookup in a G-buffer shader");
    if counts == 1 {
        src = src.replacen(WRITES, ASK, 1);
    }
    if remembers == 1 {
        // Props and agents hold their requests until the fragment survives its
        // own tests. The attachment does that by itself.
        let commit = crate::wgsl!("instance_feedback.wgsl");
        assert_eq!(src.matches(commit).count(), 1, "unknown page requests in a receiver");
        src = src.replacen(REMEMBER, ASK, 1).replacen(commit, "\nfn vt_commit() {}\n", 1);
    }
    let start = src.find("struct RtgOut {").expect("G-buffer outputs");
    let end = start + src[start..].find('}').expect("G-buffer fields");
    let location = src[start..end].matches("@location(").count();
    src.insert_str(end, &format!("    @location({location}) vt_request: u32,\n"));
    if lookups == 1 {
        let pack = src.find("fn rtg_pack(").expect("G-buffer export");
        let at = pack + src[pack..].find("    return out;").expect("G-buffer return");
        src.insert_str(at, &format!("    out.vt_request = vt_kept | (min(vt_lookups, {MOST}u) << {SHIFT}u);\n"));
        src.push_str(&request());
    }
    src
}

/// Checks that `entries` write the G-buffer's attachments and a request, and no
/// buffer. `samples`: they read the page table.
#[cfg(test)]
pub(crate) fn check(source: &str, entries: &[&str], samples: bool) {
    use wgpu::naga::{self, valid::GlobalUse};
    crate::cache_visibility_test::validate(source);
    let module = naga::front::wgsl::parse_str(source).unwrap();
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap();
    let targets = crate::rt_composite::receiver_targets();
    assert_eq!(targets.last().unwrap().as_ref().unwrap().format, FORMAT);
    for name in entries {
        let index = module.entry_points.iter().position(|e| e.name == *name).unwrap_or_else(|| panic!("no {name}"));
        let output = module.entry_points[index].function.result.as_ref().expect("outputs");
        let naga::TypeInner::Struct { members, .. } = &module.types[output.ty].inner else { panic!("{name}: outputs") };
        assert_eq!(members.len(), targets.len(), "{name}");
        for (i, member) in members.iter().enumerate() {
            assert!(matches!(member.binding, Some(naga::Binding::Location { location, .. }) if location as usize == i), "{name}: output {i}");
            let whole = matches!(module.types[member.ty].inner, naga::TypeInner::Scalar(naga::Scalar::U32));
            assert_eq!(whole, i + 1 == members.len(), "{name}: output {i}");
        }
        let uses = info.get_entry_point(index);
        let mut reads = false;
        for (h, var) in module.global_variables.iter().filter(|(_, v)| v.binding.is_some()) {
            assert!(!uses[h].intersects(GlobalUse::WRITE | GlobalUse::ATOMIC), "{name} writes {:?}", var.name);
            reads |= var.name.as_deref() == Some("vt_materials") && uses[h].contains(GlobalUse::READ);
        }
        assert_eq!(reads, samples, "{name}: page table");
    }
}

fn tally_source(pages: usize) -> String {
    format!(
        "const PAGES: u32 = {pages}u;\nconst REQUEST_PAGE: u32 = {PAGE}u;\nconst REQUEST_MISSING: u32 = {MISSING}u;\nconst REQUEST_SHIFT: u32 = {SHIFT}u;\n{}",
        crate::wgsl!("visible.wgsl")
    )
}

/// The attachment and the pass that adds it up.
pub(crate) struct Requests {
    device: wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    counts: u64,
    target: Mutex<Option<Target>>,
    tallies: AtomicU64,
}

struct Target {
    view: wgpu::TextureView,
    group: Option<(wgpu::Buffer, wgpu::BindGroup)>,
}

impl Requests {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let layout = super::layout();
        let label = Some("vt-visible-tally");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(tally_source(layout.count()).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &module,
            entry_point: Some("tally"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            device: device.clone(),
            pipeline,
            counts: layout.feedback(),
            target: Mutex::new(None),
            tallies: AtomicU64::new(0),
        }
    }

    /// The attachment at the G-buffer's size, made again when that changes.
    pub(crate) fn view(&self, (width, height): (u32, u32)) -> wgpu::TextureView {
        let mut target = self.target.lock().unwrap();
        if let Some(t) = target.as_ref().filter(|t| (t.view.texture().width(), t.view.texture().height()) == (width, height)) {
            return t.view.clone();
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vt-page-requests"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        *target = Some(Target { view: view.clone(), group: None });
        view
    }

    /// Adds this frame's requests to `counts`, the start of the VT binding.
    /// Only after a G-buffer pass of the same frame, and before the counters
    /// are copied out and cleared.
    pub(crate) fn tally(&self, enc: &mut wgpu::CommandEncoder, counts: &wgpu::Buffer) {
        let mut target = self.target.lock().unwrap();
        let Some(target) = target.as_mut() else { return };
        let size = target.view.texture().size();
        if target.group.as_ref().is_none_or(|(old, _)| old != counts) {
            let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vt-visible-tally"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&target.view) },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: counts,
                            offset: 0,
                            size: std::num::NonZeroU64::new(self.counts),
                        }),
                    },
                ],
            });
            target.group = Some((counts.clone(), group));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("vt-visible-tally"), timestamp_writes: None });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &target.group.as_ref().unwrap().1, &[]);
        pass.dispatch_workgroups(size.width.div_ceil(8), size.height.div_ceil(8), 1);
        self.tallies.fetch_add(1, Ordering::Relaxed);
    }
}

impl crate::Renderer {
    /// What was asked for, whether this renderer took it, and the frames added up.
    pub fn vt_visible_status(&self) -> serde_json::Value {
        serde_json::json!({
            "requested": on(),
            "active": self.vt_visible.is_some(),
            "frames_tallied": self.vt_visible.as_ref().map(|v| v.tallies.load(Ordering::Relaxed)),
        })
    }
}

/// Frames of requests the streaming sees together.
pub(super) const FRAMES: usize = 8;

/// The last few frames' counts. One frame is a sample: a page behind a dozen
/// pixels can be absent from it, and must not be dropped and loaded again.
pub(super) struct Window {
    frames: VecDeque<Vec<u32>>,
    sum: Vec<u64>,
    demand: Vec<u32>,
}

impl Window {
    pub(super) fn new(words: usize) -> Self {
        Self { frames: VecDeque::with_capacity(FRAMES), sum: vec![0; words], demand: vec![0; words] }
    }

    pub(super) fn clear(&mut self) {
        self.frames.clear();
        self.sum.fill(0);
    }

    /// Adds a frame and gives each page's demand: its total over the window, or
    /// this frame's count at the full rate when that is higher. A page that just
    /// came into view then ranks with those seen for longer.
    pub(super) fn push(&mut self, words: &[u32]) -> &[u32] {
        assert_eq!(words.len(), self.sum.len());
        let mut frame = if self.frames.len() == FRAMES {
            let old = self.frames.pop_front().unwrap();
            for (sum, &n) in self.sum.iter_mut().zip(&old) {
                *sum -= u64::from(n);
            }
            old
        } else {
            vec![0; words.len()]
        };
        frame.copy_from_slice(words);
        for ((sum, demand), &n) in self.sum.iter_mut().zip(&mut self.demand).zip(words) {
            *sum += u64::from(n);
            *demand = (u64::from(n) * FRAMES as u64).max(*sum).min(u64::from(u32::MAX)) as u32;
        }
        self.frames.push_back(frame);
        &self.demand
    }
}
