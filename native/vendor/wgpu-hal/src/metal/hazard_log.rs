//! Earth Online change (see vendor/wgpu-hal/EARTH-ONLINE.md): what every pass reads and
//! writes (diagnostic).
//!
//! Metal starts a pass when nothing it uses is still being written and nothing it writes is
//! still in use. It looks at whole buffers and textures. With `EO_HAZARD_LOG=<file>` this
//! module follows what each stage of each encoder uses: the slots its shaders touch (Metal's
//! reflection), and which of them they write (naga's analysis). When `<file>.now` appears, the
//! next [`SUBMITS`] submissions go to `<file>`, one JSON line per encoder in the order Metal
//! gets them. Without the variable nothing is kept.

use super::{
    MTLAccelerationStructure, MTLBuffer, MTLRenderCommandEncoder, MTLRenderStages, MTLResource,
    MTLResourceUsage, MTLTexture, MTLTextureType, ProtocolObject, Retained,
};
use alloc::{
    collections::BTreeMap,
    format,
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::{
    cell::RefCell,
    ptr::NonNull,
    sync::atomic::{AtomicU32, Ordering},
};
use naga::valid::GlobalUse;
use objc2::{msg_send, runtime::NSObject, Message as _};
use parking_lot::Mutex;
use std::{io::Write as _, path::PathBuf, sync::OnceLock};

/// Submissions written for one request.
const SUBMITS: u32 = 12;
const STAGES: usize = 5;
/// The stage of a render pass that reads and writes its attachments.
pub(super) const FRAGMENT: &str = "f";
pub(super) const VERTEX: &str = "v";
pub(super) const COMPUTE: &str = "c";
/// Blits and structure builds have one stage.
pub(super) const COPY: &str = "b";

fn stage_index(stage: naga::ShaderStage) -> usize {
    match stage {
        naga::ShaderStage::Vertex => 0,
        naga::ShaderStage::Fragment => 1,
        naga::ShaderStage::Compute => 2,
        naga::ShaderStage::Task => 3,
        _ => 4,
    }
}
const LETTERS: [&str; STAGES] = [VERTEX, FRAGMENT, COMPUTE, VERTEX, VERTEX];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Access {
    Read,
    /// Atomics that are only loaded. Metal takes this for a write.
    AtomicLoad,
    Write,
}

/// A slot of a stage's argument tables that its shader uses.
#[derive(Clone, Copy, Debug)]
struct Slot {
    texture: bool,
    index: u32,
    access: Access,
}

#[derive(Default, Debug)]
struct Pipeline {
    slots: [Vec<Slot>; STAGES],
    writes_depth: bool,
}

static PIPELINES: Mutex<BTreeMap<usize, Arc<Pipeline>>> = Mutex::new(BTreeMap::new());
static LEFT: AtomicU32 = AtomicU32::new(0);
static WRITTEN: AtomicU32 = AtomicU32::new(0);

std::thread_local! {
    /// The stages of the pipeline this thread builds.
    static BUILT: RefCell<Pipeline> = RefCell::new(Pipeline::default());
}

fn file() -> Option<&'static PathBuf> {
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    FILE.get_or_init(|| std::env::var_os("EO_HAZARD_LOG").map(PathBuf::from))
        .as_ref()
}

pub(super) fn on() -> bool {
    file().is_some()
}

fn holds_atomic(module: &naga::Module, ty: naga::Handle<naga::Type>) -> bool {
    match module.types[ty].inner {
        naga::TypeInner::Atomic(_) => true,
        naga::TypeInner::Array { base, .. } | naga::TypeInner::BindingArray { base, .. } => {
            holds_atomic(module, base)
        }
        naga::TypeInner::Struct { ref members, .. } => {
            members.iter().any(|m| holds_atomic(module, m.ty))
        }
        _ => false,
    }
}

/// One stage of the pipeline this thread builds, from naga.
pub(super) fn stage(
    stage: naga::ShaderStage,
    module: &naga::Module,
    info: &naga::valid::FunctionInfo,
    targets: &naga::back::msl::EntryPointResources,
    vertex_buffers: &[naga::back::msl::VertexBufferMapping],
) {
    let mut slots: Vec<Slot> = vertex_buffers
        .iter()
        .map(|b| Slot {
            texture: false,
            index: b.id,
            access: Access::Read,
        })
        .collect();
    for (handle, var) in module.global_variables.iter() {
        let Some(target) = var.binding.and_then(|b| targets.resources.get(&b)) else {
            continue;
        };
        let used = info[handle];
        if used.is_empty() {
            continue;
        }
        let access = if used.intersects(GlobalUse::WRITE | GlobalUse::ATOMIC) {
            Access::Write
        } else if holds_atomic(module, var.ty) {
            Access::AtomicLoad
        } else {
            Access::Read
        };
        if let Some(index) = target.buffer {
            slots.push(Slot {
                texture: false,
                index: index.into(),
                access,
            });
        }
        if let Some(index) = target.texture {
            slots.push(Slot {
                texture: true,
                index: index.into(),
                access,
            });
        }
    }
    BUILT.with(|b| b.borrow_mut().slots[stage_index(stage)] = slots);
}

/// The slots `reflection` lists as used under `name`: (texture, index).
fn used(bindings: &NSObject) -> Vec<(bool, u32)> {
    // SAFETY: an NSArray of MTLBinding, whose properties have these types.
    unsafe {
        let count: usize = msg_send![bindings, count];
        (0..count)
            .filter_map(|i| {
                let binding: Retained<NSObject> = msg_send![bindings, objectAtIndex: i];
                let kind: isize = msg_send![&*binding, type];
                let index: usize = msg_send![&*binding, index];
                let used: bool = msg_send![&*binding, isUsed];
                // MTLBindingType: 0 a buffer, 2 a texture, 25 and 26 acceleration structures.
                (used && matches!(kind, 0 | 2 | 25 | 26)).then_some((kind == 2, index as u32))
            })
            .collect()
    }
}

fn keep(built: &mut Pipeline, stage: naga::ShaderStage, bindings: Option<Retained<NSObject>>) {
    let Some(bindings) = bindings else { return };
    let used = used(&bindings);
    built.slots[stage_index(stage)].retain(|s| used.contains(&(s.texture, s.index)));
}

/// The render pipeline this thread built, as `raw`.
pub(super) fn render_pipeline(raw: usize, reflection: Option<&NSObject>, writes_depth: bool) {
    let mut built = BUILT.take();
    built.writes_depth = writes_depth;
    if let Some(r) = reflection {
        // SAFETY: MTLRenderPipelineReflection's properties, arrays that may be nil.
        unsafe {
            keep(
                &mut built,
                naga::ShaderStage::Vertex,
                msg_send![r, vertexBindings],
            );
            keep(
                &mut built,
                naga::ShaderStage::Fragment,
                msg_send![r, fragmentBindings],
            );
            keep(
                &mut built,
                naga::ShaderStage::Task,
                msg_send![r, objectBindings],
            );
            keep(
                &mut built,
                naga::ShaderStage::Mesh,
                msg_send![r, meshBindings],
            );
        }
    }
    store(raw, reflection.is_some(), built);
}

/// The compute pipeline this thread built, as `raw`.
pub(super) fn compute_pipeline(raw: usize, reflection: Option<&NSObject>) {
    let mut built = BUILT.take();
    if let Some(r) = reflection {
        // SAFETY: MTLComputePipelineReflection's property.
        unsafe {
            keep(
                &mut built,
                naga::ShaderStage::Compute,
                msg_send![r, bindings],
            )
        };
    }
    store(raw, reflection.is_some(), built);
}

/// A state that was kept (`pipeline_reuse.rs`) comes without a reflection: the first one stays.
fn store(raw: usize, reflected: bool, built: Pipeline) {
    let mut all = PIPELINES.lock();
    if reflected || !all.contains_key(&raw) {
        all.insert(raw, Arc::new(built));
    }
}

#[derive(Debug)]
struct Use {
    name: String,
    /// "B" a buffer, "T" a texture, "S" a structure or something else.
    kind: &'static str,
    how: &'static str,
    /// Bytes of a buffer; levels and layers of a texture: from, to.
    bytes: (u64, u64),
    levels: (u64, u64),
    layers: (u64, u64),
    untracked: bool,
}

#[derive(Debug)]
struct Pass {
    kind: &'static str,
    label: String,
    draws: u32,
    /// A render pass's tile in pixels.
    tile: [usize; 2],
    writes_depth: bool,
    uses: BTreeMap<(&'static str, usize, Access), Use>,
}

/// What one command buffer's encoders used.
#[derive(Debug, Default)]
pub(super) struct Recorded {
    on: bool,
    label: String,
    passes: Vec<Pass>,
}

type Bound = (usize, u64, u64, bool);

/// Follows one command encoder.
#[derive(Debug, Default)]
pub(super) struct Recorder {
    done: Recorded,
    open: Option<Pass>,
    buffers: [BTreeMap<u32, Bound>; STAGES],
    textures: [BTreeMap<u32, usize>; STAGES],
    pipeline: Option<Arc<Pipeline>>,
    changed: bool,
}

fn name(resource: &ProtocolObject<dyn MTLResource>) -> String {
    resource.label().map(|l| l.to_string()).unwrap_or_default()
}

impl Recorder {
    pub(super) fn begin(&mut self, label: Option<&str>) {
        let on = LEFT.load(Ordering::Relaxed) > 0;
        if on || self.done.on {
            *self = Self::default();
            self.done.on = on;
            self.done.label = label.unwrap_or_default().to_string();
        }
    }

    pub(super) fn finish(&mut self) -> Recorded {
        if !self.done.on {
            return Recorded::default();
        }
        self.close();
        core::mem::take(self).done
    }

    pub(super) fn open(&mut self, kind: &'static str, label: Option<&str>) {
        if self.done.on {
            self.close();
            self.open = Some(Pass {
                kind,
                label: label.unwrap_or_default().to_string(),
                draws: 0,
                tile: [0; 2],
                writes_depth: false,
                uses: BTreeMap::new(),
            });
        }
    }

    pub(super) fn close(&mut self) {
        if let Some(pass) = self.open.take() {
            self.done.passes.push(pass);
        }
    }

    /// A new pass has nothing bound.
    pub(super) fn reset(&mut self) {
        if self.done.on {
            self.buffers = Default::default();
            self.textures = Default::default();
            self.pipeline = None;
        }
    }

    /// `size` is a storage binding's; a uniform's end is not known here.
    pub(super) fn buffer(
        &mut self,
        stage: naga::ShaderStage,
        slot: u32,
        buffer: NonNull<ProtocolObject<dyn MTLBuffer>>,
        offset: u64,
        size: Option<u64>,
    ) {
        if self.done.on {
            let end = size.map_or(u64::MAX, |s| offset + s);
            let bound = (buffer.as_ptr() as usize, offset, end, false);
            self.buffers[stage_index(stage)].insert(slot, bound);
            self.changed = true;
        }
    }

    pub(super) fn structure(
        &mut self,
        stage: naga::ShaderStage,
        slot: u32,
        structure: NonNull<ProtocolObject<dyn MTLAccelerationStructure>>,
    ) {
        if self.done.on {
            let bound = (structure.as_ptr() as usize, 0, u64::MAX, true);
            self.buffers[stage_index(stage)].insert(slot, bound);
            self.changed = true;
        }
    }

    pub(super) fn textures(
        &mut self,
        stage: naga::ShaderStage,
        first: u32,
        textures: &[NonNull<ProtocolObject<dyn MTLTexture>>],
    ) {
        if self.done.on {
            for (slot, texture) in (first..).zip(textures) {
                self.textures[stage_index(stage)].insert(slot, texture.as_ptr() as usize);
            }
            self.changed = true;
        }
    }

    pub(super) fn pipeline(&mut self, raw: usize) {
        if self.done.on {
            self.pipeline = PIPELINES.lock().get(&raw).cloned();
            self.changed = true;
        }
    }

    /// A draw or a dispatch: the slots its stages use.
    pub(super) fn draw(&mut self) {
        if !self.done.on {
            return;
        }
        if let Some(pass) = &mut self.open {
            pass.draws += 1;
        }
        if !core::mem::take(&mut self.changed) {
            return;
        }
        let Some(pipeline) = self.pipeline.clone() else {
            return;
        };
        if let Some(pass) = &mut self.open {
            pass.writes_depth |= pipeline.writes_depth;
        }
        for (at, slots) in pipeline.slots.iter().enumerate() {
            for slot in slots {
                // SAFETY: wgpu keeps what is bound alive until the command buffer has run, and
                // the entries hold pointers to the types they were made from.
                unsafe {
                    if slot.texture {
                        if let Some(&raw) = self.textures[at].get(&slot.index) {
                            let texture = &*(raw as *const ProtocolObject<dyn MTLTexture>);
                            self.texture(LETTERS[at], texture, slot.access, "slot");
                        }
                    } else if let Some(&(raw, from, to, structure)) =
                        self.buffers[at].get(&slot.index)
                    {
                        if structure {
                            let s = &*(raw as *const ProtocolObject<dyn MTLAccelerationStructure>);
                            self.resource(
                                LETTERS[at],
                                ProtocolObject::from_ref(s),
                                slot.access,
                                "slot",
                            );
                        } else {
                            let buffer = &*(raw as *const ProtocolObject<dyn MTLBuffer>);
                            self.bytes(LETTERS[at], buffer, slot.access, "slot", from, to);
                        }
                    }
                }
            }
        }
    }

    fn add(
        &mut self,
        key: (&'static str, usize, Access),
        new: impl FnOnce() -> Use,
        widen: impl FnOnce(&mut Use),
    ) {
        if let Some(pass) = &mut self.open {
            match pass.uses.entry(key) {
                alloc::collections::btree_map::Entry::Occupied(mut e) => widen(e.get_mut()),
                alloc::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(new());
                }
            }
        }
    }

    pub(super) fn bytes(
        &mut self,
        stage: &'static str,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        access: Access,
        how: &'static str,
        from: u64,
        to: u64,
    ) {
        if !self.done.on {
            return;
        }
        let to = to.min(buffer.length() as u64);
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(buffer);
        self.add(
            (stage, core::ptr::from_ref(buffer) as usize, access),
            || Use {
                name: name(resource),
                kind: "B",
                how,
                bytes: (from, to),
                levels: (0, 0),
                layers: (0, 0),
                untracked: resource.hazardTrackingMode().0 == 1,
            },
            |u| u.bytes = (u.bytes.0.min(from), u.bytes.1.max(to)),
        );
    }

    /// The texture a view belongs to, with the levels and layers seen through it.
    pub(super) fn texture(
        &mut self,
        stage: &'static str,
        texture: &ProtocolObject<dyn MTLTexture>,
        access: Access,
        how: &'static str,
    ) {
        if !self.done.on {
            return;
        }
        let faces = match texture.textureType() {
            MTLTextureType::TypeCube | MTLTextureType::TypeCubeArray => 6,
            _ => 1,
        };
        let (levels, layers) = (texture.mipmapLevelCount(), texture.arrayLength() * faces);
        let (mut level, mut layer) = (0, 0);
        let mut root = texture.retain();
        while let Some(parent) = root.parentTexture() {
            level += root.parentRelativeLevel();
            layer += root.parentRelativeSlice();
            root = parent;
        }
        let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*root);
        let levels = (level as u64, (level + levels) as u64);
        let layers = (layer as u64, (layer + layers) as u64);
        self.add(
            (stage, Retained::as_ptr(&root) as usize, access),
            || Use {
                name: name(resource),
                kind: "T",
                how,
                bytes: (0, 0),
                levels,
                layers,
                untracked: resource.hazardTrackingMode().0 == 1,
            },
            |u| {
                u.levels = (u.levels.0.min(levels.0), u.levels.1.max(levels.1));
                u.layers = (u.layers.0.min(layers.0), u.layers.1.max(layers.1));
            },
        );
    }

    pub(super) fn resource(
        &mut self,
        stage: &'static str,
        resource: &ProtocolObject<dyn MTLResource>,
        access: Access,
        how: &'static str,
    ) {
        if !self.done.on {
            return;
        }
        self.add(
            (stage, core::ptr::from_ref(resource) as usize, access),
            || Use {
                name: name(resource),
                kind: "S",
                how,
                bytes: (0, 0),
                levels: (0, 0),
                layers: (0, 0),
                untracked: resource.hazardTrackingMode().0 == 1,
            },
            |_| {},
        );
    }

    /// A render pass begins: its attachments.
    pub(super) fn render(
        &mut self,
        desc: &crate::RenderPassDescriptor<super::QuerySet, super::TextureView>,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if !self.done.on {
            return;
        }
        self.open("render", desc.label);
        if let Some(pass) = &mut self.open {
            pass.tile = [encoder.tileWidth(), encoder.tileHeight()];
        }
        let mut attach = |view: &super::TextureView,
                          ops: crate::AttachmentOps,
                          kept: &'static str,
                          dropped: &'static str| {
            if ops.contains(crate::AttachmentOps::LOAD) {
                self.texture(FRAGMENT, &view.raw, Access::Read, "loaded");
            }
            let how = if ops.contains(crate::AttachmentOps::STORE) {
                kept
            } else {
                dropped
            };
            self.texture(FRAGMENT, &view.raw, Access::Write, how);
        };
        for at in desc.color_attachments.iter().flatten() {
            attach(at.target.view, at.ops, "colour", "colour, dropped");
            if let Some(resolve) = &at.resolve_target {
                attach(
                    resolve.view,
                    crate::AttachmentOps::STORE,
                    "resolved",
                    "resolved",
                );
            }
        }
        if let Some(at) = &desc.depth_stencil_attachment {
            attach(at.target.view, at.depth_ops, "depth", "depth, dropped");
        }
    }

    pub(super) fn index(&mut self, index: &super::IndexState) {
        if self.done.on {
            // SAFETY: bound, so alive.
            let buffer = unsafe { index.buffer_ptr.as_ref() };
            self.bytes(
                VERTEX,
                buffer,
                Access::Read,
                "index",
                index.offset,
                u64::MAX,
            );
        }
    }

    pub(super) fn build(
        &mut self,
        build: &crate::BuildAccelerationStructureDescriptor<
            '_,
            super::Buffer,
            super::AccelerationStructure,
        >,
        scratch: &ProtocolObject<dyn MTLBuffer>,
    ) {
        if !self.done.on {
            return;
        }
        let mut input = |buffer: Option<&super::Buffer>| {
            if let Some(b) = buffer {
                self.bytes(COPY, &b.raw, Access::Read, "build input", 0, u64::MAX);
            }
        };
        match build.entries {
            crate::AccelerationStructureEntries::Instances(i) => input(i.buffer),
            crate::AccelerationStructureEntries::Triangles(all) => {
                for t in all {
                    input(t.vertex_buffer);
                    input(t.indices.as_ref().and_then(|i| i.buffer));
                    input(t.transform.as_ref().map(|t| t.buffer));
                }
            }
            crate::AccelerationStructureEntries::AABBs(all) => {
                for a in all {
                    input(a.buffer);
                }
            }
        }
        self.bytes(
            COPY,
            scratch,
            Access::Write,
            "scratch",
            0,
            u64::MAX,
        );
        let to = &build.destination_acceleration_structure.raw;
        self.resource(
            COPY,
            ProtocolObject::from_ref(&**to),
            Access::Write,
            "built",
        );
    }

    /// `useResource`: Metal takes it for a use, whatever the shader does.
    pub(super) fn declared(
        &mut self,
        stages: Option<MTLRenderStages>,
        resource: &ProtocolObject<dyn MTLResource>,
        uses: MTLResourceUsage,
    ) {
        if !self.done.on {
            return;
        }
        let access = if uses.contains(MTLResourceUsage::Write) {
            Access::Write
        } else {
            Access::Read
        };
        match stages {
            None => self.resource(COMPUTE, resource, access, "declared"),
            Some(stages) => {
                if stages.contains(MTLRenderStages::Vertex) {
                    self.resource(VERTEX, resource, access, "declared");
                }
                if stages.contains(MTLRenderStages::Fragment) {
                    self.resource(FRAGMENT, resource, access, "declared");
                }
            }
        }
    }
}

/// Called for each submission, its command buffers in order.
pub(super) fn submitted<'a>(buffers: impl Iterator<Item = &'a Recorded>) {
    let Some(file) = file() else { return };
    let mut now = file.clone().into_os_string();
    now.push(".now");
    if LEFT.load(Ordering::Relaxed) == 0 {
        if std::fs::remove_file(&now).is_ok() {
            LEFT.store(SUBMITS, Ordering::Relaxed);
        }
        return;
    }
    let submit = WRITTEN.fetch_add(1, Ordering::Relaxed);
    LEFT.fetch_sub(1, Ordering::Relaxed);
    let mut text = String::new();
    for (at, buffer) in buffers.enumerate() {
        if !buffer.on {
            text += &format!("{{\"submit\":{submit},\"buffer\":{at},\"missing\":true}}\n");
        }
        for (i, pass) in buffer.passes.iter().enumerate() {
            let uses: Vec<String> = pass
                .uses
                .iter()
                .map(|((stage, id, access), u)| {
                    let access = match access {
                        Access::Read => "r",
                        Access::AtomicLoad => "a",
                        Access::Write => "w",
                    };
                    format!(
                        "[{stage:?},\"{id:x}\",{:?},{:?},{access:?},{:?},{},{},{},{},{},{},{}]",
                        u.name,
                        u.kind,
                        u.how,
                        u.bytes.0,
                        u.bytes.1,
                        u.levels.0,
                        u.levels.1,
                        u.layers.0,
                        u.layers.1,
                        u.untracked
                    )
                })
                .collect();
            text += &format!(
                "{{\"submit\":{submit},\"buffer\":{at},\"of\":{:?},\"pass\":{i},\"kind\":{:?},\"label\":{:?},\
                 \"draws\":{},\"tile\":{:?},\"writes_depth\":{},\"uses\":[{}]}}\n",
                buffer.label,
                pass.kind,
                pass.label,
                pass.draws,
                pass.tile,
                pass.writes_depth,
                uses.join(",")
            );
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(file)
    {
        let _ = f.write_all(text.as_bytes());
    }
}
