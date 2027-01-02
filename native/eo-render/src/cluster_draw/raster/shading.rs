//! Use actual hardware visibility to feed the ordinary opaque material
//! draws. Camera geometry stays independent of shadows and trace inputs.
use super::{Raster, VisibilityView, ownership::Ownership, uv0};
use crate::scene::{GpuObject, ObjectKind};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Mutex,
};

pub(in crate::cluster_draw) mod comparison;
#[cfg(test)]
mod factors;

struct Bindings {
    limits: [u32; 16],
    pixels: Buffer,
    diagnostics: bool,
    audit: Option<Buffer>,
    hardware: Option<Buffer>,
    vertices: Option<Buffer>,
    materials: Option<Buffer>,
    compute: [wgpu::BindGroup; 4],
    camera: wgpu::BindGroup,
}
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

pub(in crate::cluster_draw) struct Shading {
    pub(in crate::cluster_draw) ownership: Ownership,
    bindings: Mutex<Option<Bindings>>,
    audit: Mutex<Option<Buffer>>,
    comparison: std::sync::OnceLock<Mutex<comparison::Capture>>,
    check: wgpu::ComputePipeline,
    mark: wgpu::ComputePipeline,
    maps: std::sync::OnceLock<wgpu::BindGroup>,
    start: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    masks: Buffer,
    material_words: Buffer,
    records: Buffer,
    info: [u32; 3],
    refs: [Buffer; 7],
}

impl Raster {
    /// Read the shortened hardware ranges from the same camera frame as
    /// the winners. No separate copy or readback of the draw list.
    pub(in crate::cluster_draw) fn material_inputs(
        &self,
        diagnostics: bool,
    ) -> Option<(VisibilityView, Option<Buffer>)> {
        let guard = self.frame.lock().unwrap();
        let f = guard.as_ref()?;
        let hardware = if diagnostics {
            f.hybrid
                .get()
                .and_then(Option::as_ref)
                .map(|h| h.indirect.clone())
        } else {
            None
        };
        Some((f.view.clone(), hardware))
    }
}

impl Shading {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster_draw) fn for_scene(
        d: &wgpu::Device,
        raster: &Raster,
        scene: &crate::RendererInit<'_>,
        routes: &Buffer,
        camera: &Buffer,
        indices: &Buffer,
        feedback: &Buffer,
        counters: &Buffer,
        delta: u32,
        count_word: u32,
    ) -> Option<Self> {
        Self::create(d, raster, scene.objects, routes, camera, indices, feedback,
            counters, delta, count_word, uv0::requested(scene))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster_draw) fn new(
        d: &wgpu::Device,
        raster: &Raster,
        objects: &[GpuObject],
        routes: &Buffer,
        camera: &Buffer,
        indices: &Buffer,
        feedback: &Buffer,
        counters: &Buffer,
        delta: u32,
        count_word: u32,
    ) -> Option<Self> {
        Self::create(d, raster, objects, routes, camera, indices, feedback, counters,
            delta, count_word, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn create(
        d: &wgpu::Device,
        raster: &Raster,
        objects: &[GpuObject],
        routes: &Buffer,
        camera: &Buffer,
        indices: &Buffer,
        feedback: &Buffer,
        counters: &Buffer,
        delta: u32,
        count_word: u32,
        maps: bool,
    ) -> Option<Self> {
        let n = (raster.records.size() / 16) as u32;
        if n > d.limits().max_compute_workgroups_per_dimension
            || camera.size() > d.limits().max_storage_buffer_binding_size
        {
            return None;
        }
        // Reserve a contiguous face-ID range per object. The GPU writes
        // each ID at the same rank as its emitted triangle, irrespective
        // of the execution order of workgroups.
        let count = if raster.streamed.is_some() {
            u32::try_from(objects.len()).ok()?
        } else {
            raster.slots.iter().map(|s| s[0]).max()?.checked_add(1)?
        };
        let mut words = count.checked_add(2)?;
        let mut ranges = BTreeMap::<u32, u32>::new();
        for slot in raster.slots.iter() {
            *ranges.entry(slot[0]).or_default() += 128;
        }
        for size in ranges.values_mut() {
            let first = words;
            words = words.checked_add(*size)?;
            *size = first;
        }
        words = words.checked_add((n - raster.slots.len() as u32).checked_mul(128)?)?;
        let ownership = Ownership::for_camera(d, count, words, n, maps)?;
        let mut seen = HashSet::new();
        let mut groups = raster
            .slots
            .iter()
            .map(|s| {
                let kind = objects[s[0] as usize].object_kind();
                let category = if kind == ObjectKind::Model as u32 {
                    4
                } else if kind == ObjectKind::Kit as u32 {
                    7
                } else {
                    0
                };
                [
                    s[0],
                    category | (u32::from(seen.insert(s[0])) << 8),
                    ranges[&s[0]],
                    raster.dynamic().map_or(0, |stream| stream.material_offset(s[0], s[1])),
                ]
            })
            .collect::<Vec<_>>();
        groups.resize(n as usize, [0; 4]);
        let eligible = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite eligible object slots"),
            contents: bytemuck::cast_slice(&groups),
            usage: Usage::STORAGE | Usage::COPY_DST,
        });
        let masks = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite triangle coverage"),
            size: u64::from(n) * 16 + 4,
            usage: Usage::STORAGE | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        let mut source = material_kernel(ownership.factors);
        if ownership.uv_start != 0 {
            source = uv0::compute(source);
        }
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Nanite camera material draws"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let make = |entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Some(Self {
            ownership,
            bindings: Mutex::new(None),
            audit: Mutex::new(None),
            comparison: Default::default(),
            check: make("check_issued"),
            mark: make("mark_faces"),
            maps: Default::default(),
            start: make("start_ranges"),
            emit: make("emit_faces"),
            masks,
            material_words: raster.material_words.clone(),
            records: raster.records.clone(),
            info: [(raster.first / 4) as u32, delta, count_word],
            refs: [
                raster.commands.clone(),
                routes.clone(),
                eligible,
                camera.clone(),
                indices.clone(),
                feedback.clone(),
                counters.clone(),
            ],
        })
    }

    pub(in crate::cluster_draw) fn bind_camera_maps(
        &self,
        d: &wgpu::Device,
        textures: &[wgpu::Texture; 3],
        sampler: &wgpu::Sampler,
    ) {
        if self.ownership.uv_start != 0 {
            // The camera kit arrays are updated in place. Bind the exact
            // same views and sampler, never a copied or streamed substitute.
            self.maps.get_or_init(|| {
                uv0::bind(d, &self.mark, textures, sampler)
            });
        }
    }

    pub(in crate::cluster_draw) fn bytes(&self) -> u64 {
        self.masks.size() + self.refs[2].size() + self.ownership.data.size()
    }

    pub(super) fn publish(&self, queue: &wgpu::Queue, groups: &[[u32; 4]]) {
        if !groups.is_empty() {
            queue.write_buffer(&self.refs[2], 0, bytemuck::cast_slice(groups));
        }
    }

    // Only the original, instrumented camera needs a winner stamp. Retain
    // the same stamps across early and late lists, even if their bounds
    // force a bind group rebuild. The CPU sees only the fixed counters.
    pub(in crate::cluster_draw) fn prepare_audit(
        &self,
        d: &wgpu::Device,
        view: &VisibilityView,
        diagnostics: bool,
    ) {
        if !diagnostics {
            return;
        }
        let mut audit = self.audit.lock().unwrap();
        let bytes = (16 + u64::from(view.width) * u64::from(view.height)) * 4;
        let limits = d.limits();
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let slots = self.records.size() / 16;
        // Two extra tag bits fit below 2^21 slots. Reserve eight counters
        // per non-kit path after the existing stamps, never another image.
        // If either bound fails preserve the full 23-bit kit audit.
        let bytes = if slots < 1 << 21 && bytes + 64 <= limit { bytes + 64 } else { bytes };
        if bytes > limit || slots >= 1 << 23 {
            *audit = None;
        } else if audit.as_ref().is_none_or(|buf| buf.size() != bytes) {
            *audit = Some(d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Nanite diagnostic material winner stamps"),
                size: bytes,
                usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
                mapped_at_creation: false,
            }));
        }
    }

    // Final city bins shade both culls together. Their early face keys and
    // paint eligibility must stay live through late material submission.
    pub(in crate::cluster_draw) fn clear_frame(
        &self,
        enc: &mut wgpu::CommandEncoder,
        diagnostics: bool,
    ) {
        self.ownership.clear(enc);
        if let Some(capture) = self.comparison.get() {
            capture.lock().unwrap().ready = false;
        }
        let mut audit = self.audit.lock().unwrap();
        if !diagnostics {
            *audit = None;
        } else if let Some(buf) = audit.as_ref() {
            enc.clear_buffer(buf, 0, None);
        }
    }

    #[cfg(test)]
    pub(super) fn audit_buffer(&self) -> Buffer {
        self.audit.lock().unwrap().clone().unwrap()
    }

    pub(in crate::cluster_draw) fn copy_audit(&self, enc: &mut wgpu::CommandEncoder, dst: &Buffer) {
        let audit = self.audit.lock().unwrap();
        let Some(src) = audit.as_ref() else { return };
        // Keep the pre-depth count (word 8) in the existing compute
        // readback. Only the original camera updates the fragment counts.
        let start = u64::from(self.info[2]);
        for (from, to, n) in [(1, 7, 1), (3, 9, 3), (0, 16, 1), (6, 17, 10)] {
            enc.copy_buffer_to_buffer(src, 4 * from, dst, 4 * (start + to), 4 * n);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bindings(
        &self,
        d: &wgpu::Device,
        view: &VisibilityView,
        bounds: [u32; 16],
        vertices: Option<&Buffer>,
        diagnostics: bool,
        hardware: Option<&Buffer>,
        audit: Option<&Buffer>,
        materials: Option<&Buffer>,
    ) -> Bindings {
        let [offset, delta, word] = self.info;
        let mut words = [0u32; 24];
        words[..4].copy_from_slice(&[offset, delta, word, view.width]);
        words[4..20].copy_from_slice(&bounds);
        words[20] = self.ownership.object_count;
        let use_factors = self.ownership.factors && materials.is_some() && vertices.is_some();
        words[21] = u32::from(vertices.is_some()) | (u32::from(use_factors) << 1);
        if use_factors {
            words[21] |= self.ownership.uv_start << 2;
        }
        if diagnostics {
            words[22] = word + 7;
            words[23] = u32::from(hardware.is_some()) | (u32::from(audit.is_some()) << 1);
        }
        let info = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite material input ranges"),
            contents: bytemuck::cast_slice(&words),
            usage: Usage::UNIFORM,
        });
        // A missing table (including isolated draw tests) must not cause
        // a read or a binding alias with another storage writer.
        let empty = (self.ownership.factors && materials.is_none()).then(|| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("No authored material factors"),
                size: std::mem::size_of::<crate::GpuMaterial>() as u64,
                usage: Usage::STORAGE,
                mapped_at_creation: false,
            })
        });
        let group = |pipeline: &wgpu::ComputePipeline, indices: &[u32]| {
            let entries = indices
                .iter()
                .map(|&binding| {
                    let b = match binding {
                        0 => &info,
                        1 => &view.pixels,
                        2 => &self.masks,
                        3 => &self.material_words,
                        11 => &self.ownership.data,
                        12 => vertices.unwrap_or(&self.material_words),
                        13 => &self.records,
                        14 => hardware.unwrap_or(&self.records),
                        15 => audit.unwrap_or(&self.ownership.disabled),
                        16 => materials.or(empty.as_ref()).unwrap(),
                        i => &self.refs[(i - 4) as usize],
                    };
                    wgpu::BindGroupEntry {
                        binding,
                        resource: b.as_entire_binding(),
                    }
                })
                .collect::<Vec<_>>();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Nanite shading data"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let check = group(&self.check, &[0, 2, 10]);
        let mark = if self.ownership.uv_start != 0 {
            group(&self.mark, &[0, 1, 2, 3, 4, 5, 6, 9, 11, 13, 14, 15])
        } else {
            group(&self.mark, &[0, 1, 2, 3, 4, 5, 6, 9, 13, 14, 15])
        };
        let start = group(&self.start, &[0, 2, 5, 6, 7, 9, 10, 11]);
        let emit = if self.ownership.factors {
            group(&self.emit, &[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16])
        } else {
            group(&self.emit, &[0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        };
        Bindings {
            pixels: view.pixels.clone(),
            diagnostics,
            hardware: hardware.cloned(),
            audit: audit.cloned(),
            vertices: vertices.cloned(),
            materials: materials.cloned(),
            limits: bounds,
            compute: [check, mark, start, emit],
            camera: self.ownership.bind(
                d,
                &view.pixels,
                audit.or(diagnostics.then_some(&self.refs[5])),
            ),
        }
    }

    pub(in crate::cluster_draw) fn bypass(&self) {
        *self.bindings.lock().unwrap() = None;
    }

    pub(in crate::cluster_draw) fn camera(&self) -> wgpu::BindGroup {
        self.bindings
            .lock()
            .unwrap()
            .as_ref()
            .map_or(&self.ownership.empty, |b| &b.camera)
            .clone()
    }

    #[cfg(test)]
    pub(in crate::cluster_draw) fn encode(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        view: &VisibilityView,
        bounds: [u32; 16],
    ) {
        self.encode_materials(d, enc, view, bounds, None, false, None);
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster_draw) fn encode_materials(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        view: &VisibilityView,
        bounds: [u32; 16],
        vertices: Option<&Buffer>,
        diagnostics: bool,
        hardware: Option<&Buffer>,
    ) {
        self.encode_surfaces(d, enc, view, bounds, vertices, diagnostics, hardware, None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cluster_draw) fn encode_surfaces(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        view: &VisibilityView,
        bounds: [u32; 16],
        vertices: Option<&Buffer>,
        diagnostics: bool,
        hardware: Option<&Buffer>,
        materials: Option<&Buffer>,
    ) {
        let materials = materials.filter(|m| {
            self.ownership.factors
                && m.usage().contains(Usage::STORAGE)
                && m.size() >= std::mem::size_of::<crate::GpuMaterial>() as u64
                && m.size() <= d.limits().max_storage_buffer_binding_size
        });
        let vertices = vertices.filter(|v| {
            v.usage().contains(Usage::STORAGE)
                && v.size() <= d.limits().max_storage_buffer_binding_size
        });
        let active = view.slots.len() as u32;
        let audit = diagnostics
            .then(|| self.audit.lock().unwrap().clone())
            .flatten();
        let mut cached = self.bindings.lock().unwrap();
        if cached.as_ref().is_none_or(|b| {
            b.limits != bounds
                || b.pixels != view.pixels
                || b.vertices.as_ref() != vertices
                || b.materials.as_ref() != materials
                || b.hardware.as_ref() != hardware
                || b.diagnostics != diagnostics
                || b.audit != audit
        }) {
            *cached = Some(self.bindings(
                d,
                view,
                bounds,
                vertices,
                diagnostics,
                hardware,
                audit.as_ref(),
                materials,
            ));
        }
        let [check, mark, start, emit] = &cached.as_ref().unwrap().compute;
        // Candidate masks and overflow are local to this cull.
        enc.clear_buffer(&self.masks, 0, None);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Nanite visible triangle material submission"),
            timestamp_writes: crate::pass_stamps::stamp(
                "Nanite visible triangle material submission",
            )
            .compute(),
        });
        for (pipe, bg, maps, x, y) in [
            (&self.check, check, None, 1, 1),
            (
                &self.mark,
                mark,
                self.maps.get(),
                view.width.div_ceil(8),
                view.height.div_ceil(8),
            ),
            (&self.start, start, None, active.div_ceil(64), 1),
            (&self.emit, emit, None, active, 1),
        ] {
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            if let Some(maps) = maps {
                pass.set_bind_group(1, maps, &[]);
            }
            pass.dispatch_workgroups(x, y, 1);
        }
    }
}

// The channel cache decodes UNORM8. A sign uses explicit division by
// 255 instead. Share only colors whose components round identically
// under both division and reciprocal multiplication. Other fields keep
// the original shader expression, even on a GPU that happens to agree.
fn sign_paint(field: usize) -> u32 {
    let rgb = eo_kit::clutter::sign_field_tint(field);
    if rgb.iter().any(|&v| f32::from(v) / 255.0 != f32::from(v) * (1.0 / 255.0)) {
        return u32::MAX;
    }
    u32::from_le_bytes([rgb[0], rgb[1], rgb[2], 0])
}

#[cfg(test)]
fn source() -> String {
    material_kernel(true)
}

pub(super) fn material_kernel(factors: bool) -> String {
    // Use the camera's own letter decoder and eo-kit's source palette.
    // Material selection and glyph sampling remain in the camera shader.
    let draw = crate::wgsl!("../../draw.wgsl");
    let code = &draw[draw.find("struct SgnCode {").expect("letter code")..];
    let decode = code.find("fn sgn_decode(").expect("letter decoder");
    let code = &code[..decode + code[decode..].find("\n}").expect("decoder end") + 2];
    let fields = eo_kit::clutter::SIGN_FIELD_COUNT;
    let palette = (0..fields)
        .map(|i| format!("{}u", sign_paint(i)))
        .collect::<Vec<_>>()
        .join(",");
    let signs = crate::look::shader_features().facade_clutter;
    let kernel = crate::wgsl!("shading.wgsl");
    let (base, model) = kernel.split_once("// BEGIN FLAT MODELS").unwrap();
    let kernel = if factors {
        let record = |start: &str| {
            let rest = &draw[draw.find(start).unwrap()..];
            &rest[..rest.find("};").unwrap() + 2]
        };
        let shared = draw
            .split_once("// BEGIN OPAQUE FACTORS")
            .unwrap()
            .1
            .split_once("// END OPAQUE FACTORS")
            .unwrap()
            .0;
        let base = base.replace("// PREPARE MODEL", "prepare_factor(slot, base, count);");
        let shared = format!("{shared}\nconst F_UV0_MAPS = {}u;\n{}", crate::authored::F_UV0_MAPS, uv0::SUPPORTED);
        format!(
            "{base}\n{}\n{}\n{shared}\n{model}",
            record("struct Material {"),
            record("struct Surface {")
        )
    } else {
        base.to_owned()
    };
    format!(
        "const SGN_FIELD_COUNT: u32 = {fields}u;\n{code}\n\
         const FIELD_PAINT = array<u32, {fields}>({palette});\n\
         const LETTERS_ENABLED = {signs};\n{}\n{}\n{}",
        crate::wgsl!("../../cluster_geometry/nanite_pages/visibility.wgsl"),
        super::material_source(),
        kernel
    )
}

#[test]
fn nanite_shading_sign_palette_validates_with_or_without_lettering() {
    use wgpu::naga::{front::wgsl, valid::{Capabilities, ValidationFlags, Validator}};

    // Both variants need a valid material kernel even if no signs are
    // currently resident. Check the mixed camera fixture's decisions too.
    for enabled in [false, true] {
        let mut features = crate::look::shader_features();
        features.facade_clutter = enabled;
        let shader = crate::look::with_shader_features(features, source);
        let module = wgsl::parse_str(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&shader)));
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
    }
    for i in [0, 8] {
        assert_eq!(sign_paint(i), u32::MAX);
    }
    for i in [10, 11] {
        let [r, g, b] = eo_kit::clutter::sign_field_tint(i);
        assert_eq!(sign_paint(i).to_le_bytes(), [r, g, b, 0]);
    }
}
