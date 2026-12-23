//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): an indexed
//! multi-draw as one Metal indirect command buffer (`set_indirect_command_draws`,
//! off unless asked for).
//!
//! Metal has no multi-draw, so `draw_indexed_indirect` is a loop on the CPU of
//! one draw per slot, empty slots included. With this on, a compute kernel
//! encodes the same arguments, slot for slot, into an indirect command buffer
//! and writes the execution range (the last slot that draws anything, plus one);
//! the render pass runs it with one `executeCommandsInBuffer`. The draws and
//! their order are the loop's.
//!
//! The kernel cannot run inside the render pass, so it goes in a command buffer
//! of its own that is committed just before the pass's. wgpu-core records every
//! render pass into a fresh command buffer, after whatever wrote the arguments,
//! so the order holds; a second pass in one buffer keeps the loop.
//!
//! Metal refuses a pipeline for indirect commands if a function takes a texture
//! or a sampler as a direct argument, as naga writes them. So each render
//! pipeline is built a second time with those arguments moved into one argument
//! buffer (`rewrite`), and only the multi-draws run through this use it. Every
//! other draw keeps the pipeline and the bindings it had. A function that traces
//! rays keeps the loop unless `set_indirect_command_ray_draws` asked for it; its
//! command buffers are then made with `supportRayTracing`.
//!
//! Residency and hazards: the index buffer the commands name, the textures in the
//! argument buffers, the commands and the range are declared with `useResource` on
//! the pass; the inherited buffers are the ones bound on it. The commands go back
//! to the pool when the pass's command buffer has completed, so nothing encodes
//! them again while a frame in flight runs them.

use alloc::{collections::BTreeSet, format, string::String, sync::Arc, vec::Vec};
use core::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice,
    MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor, MTLIndirectCommandType,
    MTLLibrary, MTLRenderPipelineState, MTLResourceOptions, MTLResourceUsage,
    MTLSamplerState, MTLSize, MTLTexture,
};
use parking_lot::Mutex;

/// Render pipelines made while this is on get the second, indirect build.
static CREATE: AtomicBool = AtomicBool::new(false);
/// Pipelines with a colour target get the indirect build too.
static COLOUR: AtomicBool = AtomicBool::new(false);
/// Which multi-draws use it (a running process may change it): 0 none, 1 those of
/// pipelines without a colour target, 2 every one that has the build.
static LEVEL: AtomicU8 = AtomicU8::new(2);
/// Pipelines that trace rays get the indirect build too.
static RAYS: AtomicBool = AtomicBool::new(false);
static DRAWS: AtomicU64 = AtomicU64::new(0);

/// Multi-draws shorter than this stay a loop: the dispatch and the execute cost
/// about as much as this many draws.
const MIN_DRAWS: u32 = 64;
/// The most commands Metal allows in one indirect command buffer.
const MAX_COMMANDS: u32 = 16384;
const ARGS_BYTES: u64 = 20;

/// (tests) Only the pipelines whose label is this use the path, and with `by_loop` their
/// second build is drawn by the loop, with no command buffer: what differs then is the
/// compiled shader, not the execution. `None`: all of them.
static PROBING: AtomicBool = AtomicBool::new(false);
static PROBE: Mutex<Option<(Option<String>, bool)>> = Mutex::new(None);
/// The labels of the pipelines whose multi-draws took the path since the last probe.
static RAN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

pub fn probe_indirect_command_draws(only: Option<&str>, by_loop: bool) {
    *PROBE.lock() = Some((only.map(String::from), by_loop));
    PROBING.store(true, Ordering::Relaxed);
}

/// (tests) The labels of the pipelines that took the path since this was last asked.
pub fn indirect_command_pipelines() -> Vec<String> {
    core::mem::take(&mut *RAN.lock()).into_iter().collect()
}

/// Call before the device's pipelines are made. Without
/// `set_indirect_command_colour_draws` only pipelines with no colour target get
/// the indirect build: depth passes, shadows.
pub fn set_indirect_command_draws(on: bool) {
    CREATE.store(on, Ordering::Relaxed);
}

/// The pipelines with a colour target too. Call before the device's pipelines are made.
pub fn set_indirect_command_colour_draws(on: bool) {
    COLOUR.store(on, Ordering::Relaxed);
}

pub(super) fn colour() -> bool {
    COLOUR.load(Ordering::Relaxed)
}

/// Whether pipelines that trace rays get the indirect build too, with command
/// buffers made for ray tracing. Call before the device's pipelines are made.
pub fn set_indirect_command_ray_draws(on: bool) {
    RAYS.store(on, Ordering::Relaxed);
}

pub(super) fn rays() -> bool {
    RAYS.load(Ordering::Relaxed)
}

/// Which multi-draws use the indirect pipelines from now on: 0 none, 1 those
/// without a colour target, 2 all that have the build.
pub fn set_indirect_command_draws_level(level: u8) {
    LEVEL.store(level, Ordering::Relaxed);
}

/// Turns the use of the indirect pipelines off and on again.
pub fn set_indirect_command_draws_active(on: bool) {
    set_indirect_command_draws_level(if on { 2 } else { 0 });
}

/// Multi-draws this process has run through an indirect command buffer (tests).
pub fn indirect_command_draws() -> u64 {
    DRAWS.load(Ordering::Relaxed)
}

pub(super) fn creating() -> bool {
    CREATE.load(Ordering::Relaxed)
}

pub(super) fn active() -> bool {
    CREATE.load(Ordering::Relaxed) && LEVEL.load(Ordering::Relaxed) > 0
}

/// An argument moved from a function's parameters into its argument buffer, in
/// the struct's member order.
#[derive(Clone, Copy, Debug)]
pub(super) enum Direct {
    Texture { slot: u32, writes: bool },
    Sampler { slot: u32 },
}

/// What a function's rewrite needs and gives back.
#[derive(Debug, Default)]
pub(super) struct DirectArgs {
    /// The buffer index the argument buffer takes.
    pub(super) buffer: u32,
    /// Filled by `rewrite`; empty if the function took none.
    pub(super) slots: Vec<Direct>,
    /// Set when the source could not be rewritten.
    pub(super) failed: bool,
    /// Set by the caller: an acceleration structure parameter may stay.
    pub(super) allow_rays: bool,
    /// Filled by `rewrite`: the function takes an acceleration structure.
    pub(super) rays: bool,
}

/// The second build of a render pipeline.
#[derive(Debug)]
pub(super) struct IndirectPipeline {
    pub(super) raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// It has a colour target.
    pub(super) colour: bool,
    pub(super) label: String,
    pub(super) vs: DirectArgs,
    pub(super) fs: DirectArgs,
}

/// `source` (naga's MSL with one vertex or fragment entry) with the entry's
/// direct texture and sampler parameters read from one argument buffer.
pub(super) fn rewrite(source: String, out: &mut DirectArgs) -> String {
    match try_rewrite(&source, out) {
        Some(Some(rewritten)) => rewritten,
        Some(None) => source,
        None => {
            out.failed = true;
            source
        }
    }
}

/// `None`: not understood. `Some(None)`: nothing to move.
fn try_rewrite(source: &str, out: &mut DirectArgs) -> Option<Option<String>> {
    // naga writes one entry point here, its line starting with the stage.
    let mut entries = source
        .match_indices("\nvertex ")
        .chain(source.match_indices("\nfragment "));
    let (entry, _) = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let open = entry + source[entry..].find("(\n")? + 2;
    let close = open + source[open..].find("\n) {\n")?;
    let body = close + "\n) {\n".len();

    let mut kept = Vec::new();
    let mut members = String::new();
    let mut locals = String::new();
    for line in source[open..close].lines() {
        let param = line.strip_prefix("  ").or_else(|| line.strip_prefix(", "))?;
        // An acceleration structure is a buffer binding, inherited like the others.
        if param.contains("acceleration_structure") {
            if !out.allow_rays {
                return None;
            }
            out.rays = true;
        }
        let moved = [" [[texture(", " [[sampler("].iter().enumerate().find_map(|(kind, mark)| {
            let at = param.find(mark)?;
            let slot = param[at + mark.len()..].strip_suffix(")]]")?.parse().ok()?;
            Some((kind, slot, &param[..at]))
        });
        let Some((kind, slot, declared)) = moved else {
            if param.contains("[[texture(") || param.contains("[[sampler(") {
                return None;
            }
            kept.push(param);
            continue;
        };
        let (ty, name) = declared.rsplit_once(' ')?;
        members.push_str(&format!("    {ty} {name};\n"));
        locals.push_str(&format!("    {ty} {name} = eo_direct.{name};\n"));
        out.slots.push(if kind == 0 {
            let writes = ty.contains("access::write") || ty.contains("access::read_write");
            Direct::Texture { slot, writes }
        } else {
            Direct::Sampler { slot }
        });
    }
    if out.slots.is_empty() {
        return Some(None);
    }
    let table = format!("constant EoDirectArgs& eo_direct [[buffer({})]]", out.buffer);
    kept.push(&table);
    let params = kept.join("\n, ");
    Some(Some(format!(
        "{}\nstruct EoDirectArgs {{\n{members}}};{}  {params}\n) {{\n{locals}{}",
        &source[..entry],
        &source[entry..open],
        &source[body..],
    )))
}

/// The argument buffers of the second build, set on the encoder.
fn bind_tables(
    render: &ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
    pipeline: &IndirectPipeline,
    vs: &[objc2_metal::MTLResourceID],
    fs: &[objc2_metal::MTLResourceID],
) {
    use objc2_metal::MTLRenderCommandEncoder as _;
    if !vs.is_empty() {
        let bytes = NonNull::new(vs.as_ptr().cast_mut().cast::<c_void>()).unwrap();
        // SAFETY: Metal copies the bytes during the call.
        unsafe { render.setVertexBytes_length_atIndex(bytes, size_of_val(vs), pipeline.vs.buffer as usize) };
    }
    if !fs.is_empty() {
        let bytes = NonNull::new(fs.as_ptr().cast_mut().cast::<c_void>()).unwrap();
        // SAFETY: as above.
        unsafe { render.setFragmentBytes_length_atIndex(bytes, size_of_val(fs), pipeline.fs.buffer as usize) };
    }
}

/// The textures and samplers last set on a render encoder, per stage (vertex,
/// fragment): what the argument buffers are filled from.
pub(super) struct Tables {
    textures: [[Option<NonNull<ProtocolObject<dyn MTLTexture>>>; 128]; 2],
    samplers: [[Option<NonNull<ProtocolObject<dyn MTLSamplerState>>>; 16]; 2],
}

struct Commands {
    capacity: u32,
    rays: bool,
    buffer: Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>,
    /// The command buffer's resource ID, the kernel's argument.
    id: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// `MTLIndirectCommandBufferExecutionRange`.
    range: Retained<ProtocolObject<dyn MTLBuffer>>,
}

struct Kernels {
    index16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    index32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

// SAFETY: Metal buffers, indirect command buffers and pipeline states may be
// used from any thread; a `Commands` is in one place at a time.
unsafe impl Send for Commands {}
unsafe impl Sync for Commands {}
unsafe impl Send for Kernels {}
unsafe impl Sync for Kernels {}

/// A device's kernels and the command buffers no pass in flight holds.
#[derive(Default)]
pub(super) struct Shared {
    kernels: std::sync::OnceLock<Option<Kernels>>,
    free: Mutex<Vec<Commands>>,
}

impl core::fmt::Debug for Shared {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("indirect_commands::Shared")
    }
}

const KERNEL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Draw { uint index_count; uint instance_count; uint first_index; int base_vertex; uint first_instance; };
struct Args { command_buffer commands; };
template <typename I>
static void encode(device const Draw* draws, device const I* indices, constant Args& args,
                   device atomic_uint* range, uint i) {
    render_command command(args.commands, i);
    Draw d = draws[i];
    if (d.index_count != 0 && d.instance_count != 0) {
        command.draw_indexed_primitives(primitive_type::triangle, d.index_count, indices + d.first_index,
                                        d.instance_count, d.base_vertex, d.first_instance);
        atomic_fetch_max_explicit(&range[1], i + 1, memory_order_relaxed);
    } else {
        command.reset();
    }
}
kernel void index16(device const Draw* draws [[buffer(0)]], device const ushort* indices [[buffer(1)]],
                    constant Args& args [[buffer(2)]], device atomic_uint* range [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) { encode(draws, indices, args, range, i); }
kernel void index32(device const Draw* draws [[buffer(0)]], device const uint* indices [[buffer(1)]],
                    constant Args& args [[buffer(2)]], device atomic_uint* range [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) { encode(draws, indices, args, range, i); }
"#;

fn kernels(device: &ProtocolObject<dyn MTLDevice>) -> Option<Kernels> {
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(KERNEL), Some(&MTLCompileOptions::new()))
        .map_err(|e| log::error!("indirect command kernel: {e}"))
        .ok()?;
    let pipeline = |name: &str| {
        let function = library.newFunctionWithName(&NSString::from_str(name))?;
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| log::error!("indirect command kernel {name}: {e}"))
            .ok()
    };
    Some(Kernels { index16: pipeline("index16")?, index32: pipeline("index32")? })
}

impl Shared {
    fn take(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        commands: u32,
        rays: bool,
    ) -> Option<Commands> {
        let capacity = commands.next_power_of_two().clamp(256, MAX_COMMANDS);
        let mut free = self.free.lock();
        let found = free
            .iter()
            .position(|c| c.capacity == capacity && c.rays == rays);
        if let Some(at) = found {
            return Some(free.swap_remove(at));
        }
        drop(free);
        let descriptor = MTLIndirectCommandBufferDescriptor::new();
        descriptor.setCommandTypes(MTLIndirectCommandType::DrawIndexed);
        descriptor.setInheritPipelineState(true);
        descriptor.setInheritBuffers(true);
        if rays {
            descriptor.setSupportRayTracing(true);
        }
        let buffer = unsafe {
            device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &descriptor,
                capacity as usize,
                MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeTracked,
            )
        }?;
        let id = device.newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked)?;
        let range = device.newBufferWithLength_options(8, MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked)?;
        // SAFETY: an 8-byte shared buffer nothing else holds yet; MTLResourceID is 8 bytes.
        unsafe { id.contents().cast().write(buffer.gpuResourceID()) };
        Some(Commands {
            capacity,
            rays,
            buffer,
            id,
            range,
        })
    }
}

/// What one command buffer's render pass encodes through this.
#[derive(Default)]
pub(super) struct Pass {
    /// The kernel's command buffer and its encoder, made at the first multi-draw.
    prelude: Option<(
        Retained<ProtocolObject<dyn MTLCommandBuffer>>,
        Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    )>,
    used: Vec<Commands>,
    /// Render passes ended in the current command buffer.
    pub(super) passes: u32,
    pub(super) tables: Option<alloc::boxed::Box<Tables>>,
}

/// An indexed multi-draw's inputs.
pub(super) struct Draws<'a> {
    pub(super) args: &'a ProtocolObject<dyn MTLBuffer>,
    pub(super) offset: u64,
    pub(super) count: u32,
    pub(super) indices: &'a ProtocolObject<dyn MTLBuffer>,
    pub(super) index_offset: u64,
    pub(super) wide_indices: bool,
}

impl Pass {
    pub(super) fn set_textures(
        &mut self,
        stage: usize,
        first: usize,
        textures: &[NonNull<ProtocolObject<dyn MTLTexture>>],
    ) {
        for (i, t) in textures.iter().enumerate() {
            if let Some(slot) = self.tables().textures[stage].get_mut(first + i) {
                *slot = Some(*t);
            }
        }
    }

    pub(super) fn set_samplers(
        &mut self,
        stage: usize,
        first: usize,
        samplers: &[NonNull<ProtocolObject<dyn MTLSamplerState>>],
    ) {
        for (i, s) in samplers.iter().enumerate() {
            if let Some(slot) = self.tables().samplers[stage].get_mut(first + i) {
                *slot = Some(*s);
            }
        }
    }

    fn tables(&mut self) -> &mut Tables {
        self.tables.get_or_insert_with(|| {
            alloc::boxed::Box::new(Tables { textures: [[None; 128]; 2], samplers: [[None; 16]; 2] })
        })
    }

    /// The bytes of one stage's argument buffer, its textures made resident.
    /// `None` if a slot it reads was never set.
    fn table(
        &self,
        render: &ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
        stage: usize,
        args: &DirectArgs,
    ) -> Option<Vec<objc2_metal::MTLResourceID>> {
        use objc2_metal::{MTLRenderCommandEncoder as _, MTLRenderStages};
        if args.slots.is_empty() {
            return Some(Vec::new());
        }
        let tables = self.tables.as_ref()?;
        let stages = if stage == 0 { MTLRenderStages::Vertex } else { MTLRenderStages::Fragment };
        args.slots
            .iter()
            .map(|direct| match *direct {
                Direct::Texture { slot, writes } => {
                    // SAFETY: set by this pass's bind groups, which keep it alive.
                    let texture = unsafe { tables.textures[stage].get(slot as usize)?.as_ref()?.as_ref() };
                    let usage = if writes {
                        MTLResourceUsage::Read | MTLResourceUsage::Write
                    } else {
                        MTLResourceUsage::Read
                    };
                    render.useResource_usage_stages(ProtocolObject::from_ref(texture), usage, stages);
                    Some(texture.gpuResourceID())
                }
                Direct::Sampler { slot } => {
                    // SAFETY: as above.
                    let sampler = unsafe { tables.samplers[stage].get(slot as usize)?.as_ref()?.as_ref() };
                    Some(sampler.gpuResourceID())
                }
            })
            .collect()
    }

    /// Encodes `draws` through indirect command buffers, or does nothing and
    /// returns false. `direct` is the pipeline the pass has set, set again here.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &mut self,
        shared: &Arc<Shared>,
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        outstanding: &core::sync::atomic::AtomicUsize,
        render: &ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
        pipeline: &IndirectPipeline,
        direct: &ProtocolObject<dyn MTLRenderPipelineState>,
        draws: Draws<'_>,
    ) -> bool {
        use objc2_metal::{MTLRenderCommandEncoder as _, MTLRenderStages};
        if pipeline.colour && LEVEL.load(Ordering::Relaxed) < 2 {
            return false;
        }
        if draws.count < MIN_DRAWS || self.passes != 0 || draws.index_offset % 4 != 0 {
            return false;
        }
        let Some(kernels) = shared.kernels.get_or_init(|| kernels(device)) else {
            return false;
        };
        let kernel = if draws.wide_indices { &kernels.index32 } else { &kernels.index16 };
        let mut by_loop = false;
        if PROBING.load(Ordering::Relaxed) {
            if let Some((only, looped)) = &*PROBE.lock() {
                if only.as_ref().is_some_and(|label| *label != pipeline.label) {
                    return false;
                }
                by_loop = *looped;
            }
            RAN.lock().insert(pipeline.label.clone());
        }
        let (Some(vs), Some(fs)) =
            (self.table(render, 0, &pipeline.vs), self.table(render, 1, &pipeline.fs))
        else {
            return false;
        };
        if by_loop {
            bind_tables(render, pipeline, &vs, &fs);
            render.setRenderPipelineState(&pipeline.raw);
            let kind = if draws.wide_indices {
                objc2_metal::MTLIndexType::UInt32
            } else {
                objc2_metal::MTLIndexType::UInt16
            };
            for i in 0..u64::from(draws.count) {
                // SAFETY: the loop's own call, with this pass's buffers.
                unsafe {
                    render.drawIndexedPrimitives_indexType_indexBuffer_indexBufferOffset_indirectBuffer_indirectBufferOffset(
                        objc2_metal::MTLPrimitiveType::Triangle,
                        kind,
                        draws.indices,
                        draws.index_offset as usize,
                        draws.args,
                        (draws.offset + i * ARGS_BYTES) as usize,
                    )
                };
            }
            render.setRenderPipelineState(direct);
            return true;
        }

        // Every command buffer is made before anything is encoded, so a
        // failure leaves the loop to draw all of it.
        let chunks = draws.count.div_ceil(MAX_COMMANDS);
        let first_used = self.used.len();
        for chunk in 0..chunks {
            let count = (draws.count - chunk * MAX_COMMANDS).min(MAX_COMMANDS);
            let rays = pipeline.vs.rays || pipeline.fs.rays;
            let Some(commands) = shared.take(device, count, rays) else {
                return false;
            };
            self.used.push(commands);
        }
        if self.prelude.is_none() {
            let Some(buffer) = queue.commandBuffer() else {
                return false;
            };
            buffer.setLabel(Some(&NSString::from_str("(earth) indirect commands")));
            let Some(encoder) = buffer.computeCommandEncoder() else {
                return false;
            };
            outstanding.fetch_add(1, Ordering::AcqRel);
            self.prelude = Some((buffer, encoder));
        }
        let (_, compute) = self.prelude.as_ref().unwrap();

        bind_tables(render, pipeline, &vs, &fs);
        render.setRenderPipelineState(&pipeline.raw);
        render.useResource_usage_stages(
            ProtocolObject::from_ref(draws.indices),
            MTLResourceUsage::Read,
            MTLRenderStages::Vertex,
        );
        for chunk in 0..chunks {
            let commands = &self.used[first_used + chunk as usize];
            let count = (draws.count - chunk * MAX_COMMANDS).min(MAX_COMMANDS);
            let offset = draws.offset + u64::from(chunk * MAX_COMMANDS) * ARGS_BYTES;
            compute.setComputePipelineState(kernel);
            // SAFETY: shared 8-byte buffer, and no command buffer in flight holds these commands.
            unsafe { commands.range.contents().cast::<[u32; 2]>().write([0, 0]) };
            unsafe {
                compute.setBuffer_offset_atIndex(Some(draws.args), offset as usize, 0);
                compute.setBuffer_offset_atIndex(Some(draws.indices), draws.index_offset as usize, 1);
                compute.setBuffer_offset_atIndex(Some(&commands.id), 0, 2);
                compute.setBuffer_offset_atIndex(Some(&commands.range), 0, 3);
            }
            compute.useResource_usage(ProtocolObject::from_ref(&*commands.buffer), MTLResourceUsage::Write);
            let width = kernel.maxTotalThreadsPerThreadgroup().min(64);
            compute.dispatchThreads_threadsPerThreadgroup(
                MTLSize { width: count as usize, height: 1, depth: 1 },
                MTLSize { width, height: 1, depth: 1 },
            );
            // The pass reads the commands and the range the kernel wrote.
            render.useResource_usage_stages(
                ProtocolObject::from_ref(&*commands.buffer),
                MTLResourceUsage::Read,
                MTLRenderStages::Vertex,
            );
            render.useResource_usage_stages(
                ProtocolObject::from_ref(&*commands.range),
                MTLResourceUsage::Read,
                MTLRenderStages::Vertex,
            );
            // SAFETY: the kernel wrote the range and every command inside it; the commands
            // are not encoded or reset again until `main` has completed (`end`).
            unsafe {
                render.executeCommandsInBuffer_indirectBuffer_indirectBufferOffset(&commands.buffer, &commands.range, 0)
            };
        }
        render.setRenderPipelineState(direct);
        DRAWS.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Ends the kernel's encoder; its command buffer, to commit before `main`.
    /// The command buffers it filled return when `main` has run.
    pub(super) fn end(
        &mut self,
        shared: &Arc<Shared>,
        main: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.passes = 0;
        self.tables = None;
        if !self.used.is_empty() {
            let used = Mutex::new(core::mem::take(&mut self.used));
            let shared = Arc::clone(shared);
            let block = block2::RcBlock::new(move |_| shared.free.lock().append(&mut used.lock()));
            // SAFETY: added before the buffer is committed; Metal copies the block.
            unsafe { main.addCompletedHandler(block2::RcBlock::as_ptr(&block)) };
        }
        self.prelude.take().map(|(buffer, encoder)| {
            encoder.endEncoding();
            buffer
        })
    }

    /// Drops an abandoned encoding; true if a command buffer went with it.
    pub(super) fn discard(&mut self) -> bool {
        self.passes = 0;
        self.tables = None;
        self.used.clear();
        match self.prelude.take() {
            Some((_, encoder)) => {
                encoder.endEncoding();
                true
            }
            None => false,
        }
    }
}
