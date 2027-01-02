//! GPU selection of cooked submeshes in the existing city's opaque draws.
//! Shadow and probe passes retain the complete original mesh. Only camera
//! draws for participating, visible parents consume resident packets.
//! Shared packets hold source face offsets and simplified index triples.
pub(crate) mod arena;
pub(crate) mod brick;
mod feedback;
pub use feedback::{CameraSamples, PresentedFrame};
pub(crate) mod raster;
pub(crate) mod regional;
pub use raster::VisibilityView;
mod traversal;
#[cfg(test)]
mod traversal_tests;
pub use traversal::NaniteStats;
use crate::cluster_geometry::nanite_pages::streaming::Streaming;

/// The shared shader addresses the source index stream and the camera
/// output through one binding. Smaller devices can still bind just the
/// output range and use independent packets.
fn output_words(limits: &wgpu::Limits, city_indices: u64) -> Option<u64> {
    let alignment = u64::from(limits.min_storage_buffer_offset_alignment);
    let start = city_indices.checked_mul(4)?.checked_next_multiple_of(alignment)?;
    let bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
        .min(4 * u64::from(u32::MAX));
    Some(bytes.checked_sub(start)? / 4)
}

fn shared_index_capacity(limits: &wgpu::Limits, city_indices: u64) -> Option<u64> {
    output_words(limits, city_indices)?.checked_sub((kit::BANKS * kit::WORDS) as u64)
}

/// Keep the matching shade range when the device supports camera banks.
/// Arena::reserve widens those banks only if both copies still fit.
pub fn city_index_capacity(limits: &wgpu::Limits, city_indices: u64) -> Option<u64> {
    let words = output_words(limits, city_indices)?;
    let banks = (kit::BANKS * kit::WORDS) as u64;
    (words / 2).checked_sub(banks).or_else(|| words.checked_sub(banks))
}

pub fn can_share_indices(limits: &wgpu::Limits, city_indices: u64, selected_indices: u64) -> bool {
    shared_index_capacity(limits, city_indices).is_some_and(|n| selected_indices <= n)
}

#[test]
fn shared_binding_accounts_for_alignment_and_kit_output() {
    let mut limits = wgpu::Limits::default();
    limits.min_storage_buffer_offset_alignment = 256;
    limits.max_storage_buffer_binding_size = 256 + (12 + kit::BANKS * kit::WORDS) as u64 * 4;
    assert!(can_share_indices(&limits, 63, 12));
    assert!(!can_share_indices(&limits, 65, 12));
    assert!(!can_share_indices(&limits, 63, 15));
    assert_eq!(shared_index_capacity(&limits, 63), Some(12));
    limits.max_storage_buffer_binding_size += 3;
    assert_eq!(shared_index_capacity(&limits, 64), Some(12));
    assert_eq!(shared_index_capacity(&limits, 65), None);
    assert_eq!(shared_index_capacity(&limits, u64::MAX), None);
    limits.max_storage_buffer_binding_size -= 51;
    assert_eq!(shared_index_capacity(&limits, 64), Some(0));
    assert_eq!(city_index_capacity(&limits, 64), Some(0));
    limits.max_storage_buffer_binding_size = 256 + 8 * (12 + kit::BANKS * kit::WORDS) as u64;
    assert_eq!(city_index_capacity(&limits, 64), Some(12));
    limits.max_buffer_size = limits.max_storage_buffer_binding_size - 1;
    assert_eq!(city_index_capacity(&limits, 64), Some(11));
}
use crate::cluster_geometry::{Cooked, PAGE_INDICES, Residency};
use crate::{Camera, DRAW_ARGS_BYTES, GpuContext, counted};
use anyhow::{Result, ensure};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU8, Ordering},
};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

const _: () = assert!(PAGE_INDICES <= u16::MAX as usize);
const MAX_SAMPLES: usize = 4096;
const REGIONS: usize = 15;
const HEADER_WORDS: usize = REGIONS + 13;

#[path = "cluster_kit.rs"]
pub(crate) mod kit;
use crate::cluster_geometry::{Cluster, KitConfig};
use bytemuck::Zeroable;
const MASK_BINDING: u32 = 12;

// Keep the parent cull authoritative. Membership is immutable: 0 is a normal
// object and 1 is a clustered parent which has not passed this cull. The
// selected list (2 + region) is consumed only by the immediately next dispatch.
pub(crate) fn cull_source(src: &str, active: bool, paged: bool) -> std::borrow::Cow<'_, str> {
    if !active {
        return src.into();
    }
    let mut src = src.to_owned();
    if paged {
        assert_eq!(src.matches("// VIRTUAL_DRAW").count(), 2);
        assert_eq!(src.matches("// CLUSTER_FIXED").count(), 1);
        assert_eq!(src.matches("// CLUSTER_RESET").count(), 2);
        src = src
            .replace(
                "// CLUSTER_RESET",
                "if (atomicLoad(&cluster_route[i]) > 1u) { atomicStore(&cluster_route[i], 1u); }",
            )
            .replace(
                "// CLUSTER_PARENT_CUT",
                "if (!visible) { parent_cut(i, select(select(1u, 2u, ls.x == 1u), 3u, inside)); }",
            )
            .replace(
                "// CLUSTER_PARENT_DEPTH",
                "if (was == 0u || (o.kind & BLEND_BIT) != 0u) { parent_cut(i, 4u); }",
            )
            .replace(
                "// VIRTUAL_DRAW",
                "if (virtual_draw(i, o, slot, first, count)) { return; }",
            )
            .replace(
                "// CLUSTER_FIXED",
                r#"
        if (visible && virtual_draw(i, o, i, first, count)) {
            if (i >= params.blend_first) {
                write_cmd(params.blend_base + i - params.blend_first, 0u, 0u, 0u, 0, i);
            }
            atomicAdd(&counters[0], 1u);
            atomicAdd(&counters[11], 1u);
            atomicAdd(&counters[12], count / 3u);
            return;
        }"#,
            );
        src.push_str(&format!(
            "const KIT_CAMERA_WORDS: u32 = {}u;\nconst CAMERA_WORDS: u32 = {}u;\n",
            kit::CAMERA_WORDS, kit::WORDS
        ));
        src.push_str(r#"
@group(0) @binding(12) var<storage, read_write> cluster_route: array<atomic<u32>>;
// The optional clip suffix starts after both registration rows and the
// camera bitmap. Each registered parent can reach just one terminal cut:
// LOD/disabled, frustum, size, late HZB, or the retained ordinary draw.
// Defer to the late pass for a first appearance. An early draw stands
// even when that object's new HZB result says to skip it next frame.
fn parent_cut(i: u32, code: u32) {
    let n = params.object_count;
    // Index from the end so cluster traversal needs no object-count binding.
    let word = arrayLength(&cluster_route) - 1u - i / 8u;
    if (arrayLength(&cluster_route) == n * 2u + (n + 31u) / 32u + (n + 7u) / 8u &&
        atomicLoad(&cluster_route[i]) != 0u) {
        atomicOr(&cluster_route[word], code << ((i % 8u) * 4u));
    }
}

fn virtual_draw(i: u32, o: Object, slot: u32, first: u32, count: u32) -> bool {
    if (first != o.first_index || count != o.index_count || (o.kind & BLEND_BIT) != 0u) {
        parent_cut(i, select(5u, 6u, (o.kind & BLEND_BIT) != 0u));
        return false;
    }
    // Only the camera stream allocates this suffix. Include unassigned
    // draws so turning back can rediscover an already resident part.
    let feedback = 2u * params.object_count + i / 32u;
    let limit = select(CAMERA_WORDS, KIT_CAMERA_WORDS, o.kind == 0u || o.kind == 5u || o.kind == 9u);
    if (feedback < arrayLength(&cluster_route) && count >= 12u && count <= limit &&
        (o.kind == 0u || o.kind == 4u || o.kind == 5u || o.kind == 9u)) {
        atomicOr(&cluster_route[feedback], 1u << (i % 32u));
    }
    if (atomicLoad(&cluster_route[i]) == 0u) { return false; }
    // Keep the city's exact list, material and instance. The next dispatch
    // fills only index_count and the reserved range for this object.
    write_cmd(slot, 0u, 1u, atomicLoad(&cluster_route[params.object_count + i]), 0, i);
    atomicStore(&cluster_route[i], 2u + slot);
    count_drawn(o, 0u);
    return true;
}
"#);
        return src.into();
    }
    for (at, count, replacement) in [
        (
            "// CLUSTER_RESET",
            2,
            "if (cluster_route[i] != 0u) { cluster_route[i] = 1u; }",
        ),
        (
            "// CLUSTER_EARLY",
            1,
            "if (cluster_take(i, o, c, false, first, count)) { return; }",
        ),
        (
            "// CLUSTER_LATE",
            1,
            "if (cluster_take(i, o, c, true, first, count)) { return; }",
        ),
        (
            "// CLUSTER_FIXED",
            1,
            r#"if (visible && cluster_take(i, o, 0u, false, first, count)) {
            atomicAdd(&counters[11], 1u);
            atomicAdd(&counters[12], count / 3u);
            visible = false;
        }"#,
        ),
    ] {
        assert_eq!(
            src.matches(at).count(),
            count,
            "missing or duplicated cull hook {at}"
        );
        src = src.replace(at, replacement);
    }
    src.push_str(r#"
@group(0) @binding(12) var<storage, read_write> cluster_route: array<u32>;
fn cluster_take(i: u32, o: Object, c: u32, late: bool, first: u32, count: u32) -> bool {
    if (cluster_route[i] == 0u || first != o.first_index || count != o.index_count || (o.kind & BLEND_BIT) != 0u) {
        return false;
    }
    var region = select(0u, 2u, late);
    if (c != 0u) {
        region = class_base(c, late) / params.blend_base;
    }
    cluster_route[i] = 2u + region;
    count_drawn(o, 0u);
    return true;
}
"#);
    src.into()
}

pub(crate) fn layout_entries(
    entries: &[wgpu::BindGroupLayoutEntry],
    pass: Option<&ClusterDraw>,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut out = entries.to_vec();
    if pass.is_some() {
        out.push(wgpu::BindGroupLayoutEntry {
            binding: MASK_BINDING,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }
    out
}
pub(crate) fn bind_entries<'a>(
    entries: &[wgpu::BindGroupEntry<'a>],
    pass: Option<&'a ClusterDraw>,
) -> Vec<wgpu::BindGroupEntry<'a>> {
    let mut out = entries.to_vec();
    if let Some(c) = pass {
        out.push(wgpu::BindGroupEntry {
            binding: MASK_BINDING,
            resource: c.routes.as_entire_binding(),
        });
    }
    out
}

/// A deterministic diagnostic sample of the most recent completed camera pass.
/// error_px describes the original coarse approximation, before refinement.
#[derive(Debug, Copy, Clone)]
pub struct ClusterSample {
    pub cluster_id: u32,
    pub object_id: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub selected: &'static str,
    pub error_px: f32,
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct RejectedCandidate {
    pub cluster_id: u32,
    pub object_id: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub reason: &'static str,
    pub parent_reason: Option<&'static str>,
}

fn parent_reason(code: u32) -> &'static str {
    match code {
        1 => "object LOD or disabled",
        2 => "object outside frustum",
        3 => "object below pixel threshold",
        4 => "occluded by HZB",
        5 => "ordinary index range",
        6 => "ordinary blend",
        _ => "unknown",
    }
}

#[derive(Debug, Default, Copy, Clone)]
pub struct ClusterStats {
    graph: crate::cluster_geometry::GraphCook,
    pub displacement: crate::authored::DisplacementStats,
    pub page_report: crate::cluster_geometry::PageReport,
    pub nanite: NaniteStats,
    /// Last selection encoded and last selection actually read back.
    pub submitted_serial: u64,
    pub consumed_serial: u64,
    /// Cumulative selections that could not acquire a free readback.
    pub missed_copies: u64,
    retired_through: u64,
    feedback: feedback::Feedback,
    pub objects: u32,
    pub clusters: u32,
    pub pages: u32,
    pub slots: u32,
    pub resident_pages: u32,
    /// High-water mark of occupied detail slots, excluding pinned indices.
    pub peak_resident_pages: u32,
    pub pinned_index_bytes: u64,
    pub shared_geometry: bool,
    pub vertex_capacity_bytes: u64,
    pub pinned_vertex_bytes: u64,
    pub vertex_bytes_streamed: u64,
    pub assembled_index_bytes: u64,
    /// Dedicated GPU buffers, including the readback ring and empty page slots.
    pub buffer_bytes: u64,
    pub requested_pages: u32,
    pub missing_pages: u32,
    pub uploaded_pages: u32,
    pub visible: u32,
    pub fine: u32,
    pub coarse: u32,
    pub fallback: u32,
    pub groups_drawn: u32,
    pub groups_refined: u32,
    pub source_triangles: u32,
    pub triangles: u32,
    pub max_error_millipx: u32,
    pub uploaded_bytes: u64,
    pub cache_hit: bool,
    pub kit_objects: u32,
    pub kit_tiles: u32,
    pub kit_switches: u64,
    pub kit_visible: u32,
    pub kit_fine: u32,
    pub kit_triangles: u32,
    pub kit_source_triangles: u32,
    pub kit_parent_triangles: u32,
    pub kit_coarse_bytes: u64,
    pub kit_cache_hits: u64,
    pub evicted_pages: u64,
}

impl ClusterStats {
    fn read_selection(&mut self, words: &[u32]) {
        self.visible = words[15];
        self.fine = words[16];
        self.coarse = self.visible - self.fine;
        self.fallback = words[17];
        self.triangles = words[18];
        self.max_error_millipx = (f32::from_bits(words[19]) * 1000.0).round() as u32;
        self.kit_visible = words[20];
        self.kit_fine = words[21];
        self.kit_triangles = words[22];
        self.kit_source_triangles = words[23];
        self.kit_parent_triangles = words[24];
        self.groups_drawn = words[25];
        self.groups_refined = words[26];
        self.source_triangles = words[27];
    }
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Projection {
    forward: [f32; 3],
    focal_px: f32,
    near_m: f32,
    tolerance_px: f32,
    pool_first: u32,
    // Low 16 bits hold the page stride. The two high flags stay separate
    // from sample_info.w, the full-width output arena offset.
    page_and_cull: u32,
    sample_info: [u32; 4],
}

const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;
/// Number of outstanding cluster feedback copies the renderer can retain.
pub const FEEDBACK_SLOTS: usize = 3;

struct Readback {
    buf: Buffer,
    state: Arc<AtomicU8>,
    serial: u64,
    origin: feedback::Source,
    bytes: u64,
}
struct Stream {
    parked: bool,
    page_origin: Option<feedback::PageOrigin>,
    residency: Residency,
    fine_reads: Option<crate::cluster_geometry::fine_reads::Reader>,
    stats: ClusterStats,
    reads: [Readback; FEEDBACK_SLOTS],
    snapshot: Vec<ClusterSample>,
    rejected: Vec<RejectedCandidate>,
    samples: Vec<ClusterSample>,
    pages: Vec<Vec<u32>>,
    vertices: Vec<Vec<crate::scene::Vertex>>,
    kit: kit::Roster,
}

pub struct ClusterDraw {
    arena: Option<arena::Arena>,
    routes: Buffer,
    projection: Buffer,
    commands: Buffer,
    feedback: Buffer,
    indices: Buffer,
    slots: Buffer,
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    lists: Option<counted::CountedLists>,
    pub(crate) kit_config: Option<KitConfig>,
    camera_fallback: Option<&'static str>,
    secondary_views: std::sync::OnceLock<Buffer>,
    metadata: Buffer,
    bank_clusters: usize,
    bank_pages: usize,
    static_clusters: usize,
    static_objects: usize,
    static_cache: Option<String>,
    static_pages: usize,
    static_indices: usize,
    page_count: usize,
    stream: Mutex<Stream>,
    cluster_count: u32,
    object_count: u64,
    max_uploads: usize,
    tolerance_px: f32,
    pool_first: u32,
    indirect_count: bool,
    diagnostics: std::sync::atomic::AtomicBool,
    reference_requested: std::sync::atomic::AtomicBool,
    sample_stride: u32,
    parent_causes: bool,
    streaming: Option<Streaming>,
    traversal: Option<traversal::Traversal>,
    pub(crate) raster: Option<raster::Raster>,
    shading: Option<raster::shading::Shading>,
    counter_words: usize,
    adaptive_charts: bool,
}

pub(crate) fn selection_source(nanite_lod: bool, packed: bool, queue: bool, raster: bool) -> String {
    selection_variant(nanite_lod, packed, queue, raster, None)
}

// Keep the spatial reference on the camera's actual cut and packet decoder.
// Its only extra bindings are the read-only source and ownership table.
fn selection_variant(nanite_lod: bool, packed: bool, queue: bool, raster: bool, reference: Option<&str>) -> String {
    let selector = if nanite_lod {
        crate::wgsl!("cluster_geometry/nanite_pages/lod.wgsl")
    } else {
        "fn evaluate_lod(id: u32, c: Cluster) -> LodDecision { return earth_lod(c); }"
    };
    let mut src = format!("const PACKED_PAGES: bool = {packed};\nconst QUEUED: bool = {queue};\n{}\n{selector}\n", crate::wgsl!("cluster_draw.wgsl"));
    src.push_str(reference.unwrap_or(r#"
const UNCULLED: bool = false;
fn source_index(at: u32) -> u32 { return output_indices[at]; }
fn admit_slot(id: u32, dest: u32, count: u32) -> bool { return true; }
"#));
    if raster {
        src.push_str(crate::wgsl!("cluster_draw/visibility_args.wgsl"));
    } else {
        src.push_str("fn record_visibility(id:u32,dest:u32,count:u32) {}\n");
    }
    if packed {
        src.push_str(crate::wgsl!("cluster_geometry/nanite_pages/triangles.wgsl"));
        src.push_str(crate::wgsl!("cluster_geometry/nanite_pages/streaming.wgsl"));
    } else {
        src.push_str("fn nanite_triangle(first:u32,tri:u32,count:u32)->vec3u {return vec3u(0u);} fn request_page(id:u32,priority:f32) {}\n");
    }
    if queue {
        src.push_str(crate::wgsl!("cluster_geometry/nanite_pages/bvh.wgsl"));
        src.push_str(crate::wgsl!("cluster_geometry/nanite_pages/traverse.wgsl"));
    } else if reference.is_none() {
        src.push_str("fn cluster_for_group(group:u32)->u32 {return group;}\n");
    }
    src
}

impl ClusterDraw {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &GpuContext,
        cooked: Cooked,
        objects: &Buffer,
        cull: &Buffer,
        city_counts: &Buffer,
        slot_budget: usize,
        max_uploads: usize,
        tolerance_px: f32,
        counts: Option<&Arc<counted::Counts>>,
        arena: Option<arena::Arena>,
        scene: Option<&crate::RendererInit<'_>>,
    ) -> Result<Self> {
        Self::new_with_clip(ctx, cooked, objects, cull, city_counts, slot_budget, max_uploads,
            tolerance_px, counts, arena, scene, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_clip(
        ctx: &GpuContext,
        mut cooked: Cooked,
        objects: &Buffer,
        cull: &Buffer,
        city_counts: &Buffer,
        slot_budget: usize,
        max_uploads: usize,
        tolerance_px: f32,
        counts: Option<&Arc<counted::Counts>>,
        arena: Option<arena::Arena>,
        scene: Option<&crate::RendererInit<'_>>,
        capture_parents: bool,
    ) -> Result<Self> {
        let paged = arena.is_some();
        ensure!(
            paged == (cooked.shared || !cooked.packets.is_empty())
                && cooked.shared == arena.as_ref().is_some_and(arena::Arena::shared),
            "incompatible virtual geometry buffers"
        );
        let d = &ctx.device;
        let object_count = objects.size() / size_of::<crate::scene::GpuObject>() as u64;
        let static_clusters = cooked.clusters.len();
        ensure!(
            cooked.runtime.is_some() || crate::cluster_geometry::hierarchy::valid(
                &cooked.clusters[..static_clusters],
                cooked.coarse_indices.len(),
                &cooked.pages,
                cooked.shared
            ),
            "invalid cluster ranges"
        );
        let banks = if cooked.stream_kit.is_some() {
            kit::BANKS
        } else {
            0
        };
        let (bank_clusters, bank_pages) = kit::capacity(
            cooked
                .stream_kit
                .as_ref()
                .is_some_and(|k| k.storage != crate::cluster_geometry::Storage::Indices),
        );
        let cluster_count = u32::try_from(static_clusters + banks * bank_clusters)?;
        let capacity = slot_budget.min(cooked.pages.len() + banks * bank_pages);
        let mut prepared = traversal::Prepared::new(&mut cooked, &d.limits(),
            banks * kit::WORDS + capacity * PAGE_INDICES, capacity, max_uploads);
        if let Some(s) = scene {
            crate::cluster_geometry::submission::displacement::install_camera(
                &mut cooked, s.vertices, s.indices, s.objects, s.materials,
            );
        }
        let adaptive_charts = cooked.displacement.adaptive_charts != 0;
        let static_pages = cooked.pages.len();
        let page_count = static_pages + banks * bank_pages;
        let available = capacity.min(page_count);
        let slot_count = if scene.is_some() && cooked.shared && cooked.page_report.applied {
            prepared.page_slots(available, max_uploads)
        } else {
            available
        };
        let packed = prepared.streaming.is_some();
        let shade = arena.as_ref().and_then(arena::Arena::shading).is_some();
        // One bit per scene slot and the same suffix on each readback.
        // Preserve the original layout when there is no room for the bits.
        let bitmap_bytes = object_count.div_ceil(32) * 4;
        let camera = shade && paged && cooked.shared
            && cooked.stream_kit.as_ref().is_some_and(|k| k.camera)
            && object_count * 8 + bitmap_bytes <= d.limits().max_buffer_size
                .min(d.limits().max_storage_buffer_binding_size as u64);
        let mut raster = scene.filter(|s| (prepared.hierarchy.is_some() || camera && static_clusters == 0)
                && (s.debug_ids || shade))
            .and_then(|init| raster::Raster::new(ctx, init, &cooked.clusters,
                cluster_count as usize, camera));
        let counter_words = if packed || raster.is_some() || adaptive_charts { traversal::FEEDBACK } else { 0 };
        let static_indices = cooked.coarse_indices.len();
        ensure!(
            cluster_count > 0 && (static_indices != 0 || banks != 0),
            "no cooked geometry"
        );
        ensure!(
            tolerance_px.is_finite() && tolerance_px > 0.0,
            "invalid pixel tolerance"
        );
        ensure!(
            (if paged {
                cluster_count
            } else {
                cluster_count.div_ceil(64)
            }) <= d.limits().max_compute_workgroups_per_dimension,
            "too many clusters"
        );
        let pool_first = u32::try_from(static_indices + banks * kit::WORDS)?;
        let index_count = u32::try_from(pool_first as usize + slot_count * PAGE_INDICES)?;
        let command_bytes = if paged {
            0
        } else {
            u64::from(cluster_count) * DRAW_ARGS_BYTES * REGIONS as u64
        };
        cooked
            .clusters
            .resize(cluster_count as usize, Cluster::zeroed());
        let stride = cooked.clusters.len().div_ceil(MAX_SAMPLES);
        let samples: Vec<_> = cooked
            .clusters
            .iter()
            .enumerate()
            .step_by(stride)
            .map(|(id, c)| ClusterSample {
                cluster_id: id as u32,
                object_id: c.object_id,
                min: c.min,
                max: c.max,
                selected: "",
                error_px: 0.0,
            })
            .collect();
        let mut feedback_bytes = ((HEADER_WORDS + page_count + counter_words + samples.len() * 2) * 4) as u64;
        let storage_limit = d.limits().max_storage_buffer_binding_size as u64;
        // The optional suffix follows the sampled cluster pairs. The fixed
        // count/demand prefix copied during normal play stays unchanged.
        if camera && let Some(r) = raster.as_mut() {
            let limit = storage_limit.min(d.limits().max_buffer_size.saturating_sub(bitmap_bytes));
            feedback_bytes += r.reserve_cutout_bytes(limit.saturating_sub(feedback_bytes));
        }
        ensure!(
            command_bytes.max(feedback_bytes) <= storage_limit
                && u64::from(index_count) * 4 <= d.limits().max_buffer_size
                && (!paged || u64::from(index_count) * 4 <= storage_limit)
                && (!packed || index_count < 1 << 31),
            "cluster buffers exceed device limits"
        );
        let mut mask = vec![0u32; object_count as usize];
        for &id in &cooked.object_ids {
            ensure!(u64::from(id) < object_count, "invalid cluster parent {id}");
            mask[id as usize] = 2;
        }
        ensure!(
            cooked.pages.iter().all(|p| p.len() <= PAGE_INDICES),
            "invalid index page size"
        );

        for c in &cooked.clusters[..static_clusters] {
            ensure!(
                mask.get(c.object_id as usize).is_some_and(|&v| v != 0),
                "invalid cluster fallback"
            );
            mask[c.object_id as usize] = 1;
        }
        ensure!(!mask.contains(&2), "cluster parent without fallback");
        if let Some(a) = &arena {
            let mut sizes = std::collections::BTreeMap::<u32, u32>::new();
            for c in &cooked.clusters[..static_clusters] {
                if c.parent == 0 {
                    *sizes.entry(c.object_id).or_default() += c.original_count();
                }
            }
            let mut first = a.output();
            mask.resize(object_count as usize * 2, 0);
            for (id, size) in sizes {
                mask[object_count as usize + id as usize] = first;
                first += size;
            }
            ensure!(first == a.kit_output(0), "invalid static output size");
        }
        let buffer = |label: &str, size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let readback = if cfg!(test) {
            Usage::COPY_SRC
        } else {
            Usage::empty()
        };
        let init = |label: &str, contents: &[u8]| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage: Usage::STORAGE | Usage::COPY_DST | readback,
            })
        };
        if camera && raster.is_some() {
            mask.resize(mask.len() + (bitmap_bytes / 4) as usize, 0);
        }
        // No extra binding or readback. One nibble per parent in a diagnostic
        // clip only. Preserve the original route allocation when at capacity.
        let cause_words = object_count.div_ceil(8);
        let parent_causes = capture_parents && camera && raster.is_some()
            && (mask.len() as u64 + cause_words) * 4 <= storage_limit.min(d.limits().max_buffer_size);
        if parent_causes {
            mask.resize(mask.len() + cause_words as usize, 0);
        }
        let routes = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cluster routes"),
            contents: bytemuck::cast_slice(&mask),
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
        });
        let clusters = init("geometry clusters", bytemuck::cast_slice(&cooked.clusters));
        let slots = init(
            "resident cluster pages",
            bytemuck::cast_slice(&vec![u32::MAX; page_count.max(1)]),
        );
        let projection = buffer(
            "cluster projection",
            size_of::<Projection>() as u64,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let indices = buffer(
            "cluster indices",
            u64::from(index_count) * 4,
            (if paged { Usage::STORAGE } else { Usage::INDEX }) | Usage::COPY_DST | readback,
        );
        let mut vertices = Vec::new();
        let mut pinned_vertex_bytes = 0;
        if let Some(a) = &arena
            && !a.shared()
        {
            let mut packets = cooked.packets.into_iter();
            let root = packets.next().unwrap();
            if static_indices > 0 {
                pinned_vertex_bytes = a.upload(
                    &ctx.queue,
                    &indices,
                    0,
                    a.root(),
                    &root.vertices,
                    &root.indices,
                );
            }
            for (page, packet) in cooked.pages.iter_mut().zip(packets) {
                *page = packet.indices;
                vertices.push(packet.vertices);
            }
            vertices.resize_with(page_count, Vec::new);
        } else if static_indices > 0 {
            ctx.queue
                .write_buffer(&indices, 0, bytemuck::cast_slice(&cooked.coarse_indices));
        }
        let indirect = Usage::STORAGE | Usage::INDIRECT | Usage::COPY_DST | Usage::COPY_SRC;
        let commands = arena.as_ref().map_or_else(
            || buffer("cluster draw commands", command_bytes, indirect),
            |a| a.commands.clone(),
        );
        let feedback = buffer("cluster counts and demand", feedback_bytes, indirect);
        let shading = raster.as_ref().and_then(|r| {
            let (ib, delta) = arena.as_ref()?.shading()?;
            raster::shading::Shading::for_scene(d, r, scene?, &routes, &commands, ib,
                &feedback, city_counts, delta, (HEADER_WORDS + page_count) as u32)
        });
        let camera_fallback = if !cooked.stream_kit.as_ref().is_some_and(|k| k.camera) {
            None
        } else if !cooked.shared {
            Some("shared_binding_unavailable")
        } else if !shade {
            Some("no_matching_shading_range")
        } else if !camera {
            Some("feedback_binding_unavailable")
        } else if shading.is_none() {
            Some("visibility_or_material_pass_unavailable")
        } else {
            None
        };
        if let Some(reason) = camera_fallback {
            eprintln!("city camera discovery unavailable ({reason}), retaining ordinary draws");
        }
        let camera = camera && shading.is_some();
        if let Some(config) = &mut cooked.stream_kit {
            config.camera = camera;
        }
        let mut raster = raster.filter(|_| shading.is_some() || scene.is_some_and(|s| s.debug_ids));
        if !camera && let Some(r) = &mut raster {
            r.disable_streamed();
        }
        // An empty startup cell has no packed static pages to report.
        // Camera admission already requires both page and LOD switches.
        let projected = cooked.page_report.nanite_lod || (camera && static_clusters == 0);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cluster selection"),
            source: wgpu::ShaderSource::Wgsl(
                selection_source(projected, packed, prepared.hierarchy.is_some(), raster.is_some()).into(),
            ),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("select clusters"),
            layout: None,
            module: &module,
            entry_point: Some(if cooked.shared {
                "assemble_shared"
            } else if paged {
                "assemble"
            } else {
                "select_clusters"
            }),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffers = [
            cull,
            &projection,
            &clusters,
            objects,
            &routes,
            &slots,
            &commands,
            &feedback,
            city_counts,
        ];
        let mut entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        if let Some(a) = &arena {
            entries.push(wgpu::BindGroupEntry {
                binding: 9,
                resource: indices.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: a.binding(),
            });
        }
        let traversal = prepared.hierarchy.as_ref().map(|forest| {
            traversal::Traversal::new(d, &module, forest, static_clusters as u32,
                cluster_count - static_clusters as u32, &buffers, &indices)
        });
        if let Some(t) = &traversal {
            entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: t.candidates.as_entire_binding(),
            });
        }
        if let Some(r) = &raster {
            entries.push(wgpu::BindGroupEntry {
                binding: 17,
                resource: r.commands.as_entire_binding(),
            });
        }
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cluster selection"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let lists = counts.filter(|_| !paged).map(|counts| {
            let regions = (0..REGIONS)
                .map(|i| counted::List {
                    word: i as u32,
                    draws: commands.clone(),
                    offset: i as u64 * u64::from(cluster_count) * DRAW_ARGS_BYTES,
                    stride: DRAW_ARGS_BYTES,
                    max: cluster_count,
                    floor: match i {
                        2 => Some(0),
                        4 | 6 | 8 | 10 | 12 | 14 => Some(i - 1),
                        _ => None,
                    },
                })
                .collect();
            counts.register("clusters", &feedback, regions)
        });
        let reads = std::array::from_fn(|_| Readback {
            buf: buffer(
                "cluster readback",
                feedback_bytes + if camera { bitmap_bytes } else { 0 },
                Usage::COPY_DST | Usage::MAP_READ,
            ),
            state: Arc::new(AtomicU8::new(FREE)),
            serial: 0,
            origin: feedback::Source::default(),
            bytes: 0,
        });
        let vertex_capacity_bytes = arena.as_ref().map_or(0, arena::Arena::vertex_bytes);
        let assembled_index_bytes = arena.as_ref().map_or(0, arena::Arena::output_bytes);
        let stats = ClusterStats {
            graph: cooked.graph,
            displacement: cooked.displacement,
            page_report: cooked.page_report,
            nanite: prepared.stats,
            feedback: feedback::Feedback::new(counter_words != 0),
            shared_geometry: cooked.shared,
            vertex_capacity_bytes,
            pinned_vertex_bytes,
            assembled_index_bytes,
            objects: cooked.object_ids.len() as u32,
            clusters: static_clusters as u32,
            pages: static_pages as u32,
            slots: slot_count as u32,
            pinned_index_bytes: u64::from(pool_first) * 4 - prepared.stats.hierarchy_bytes,
            buffer_bytes: indices.size()
                + traversal.as_ref().map_or(0, traversal::Traversal::bytes)
                + raster.as_ref().map_or(0, raster::Raster::bytes)
                + shading.as_ref().map_or(0, raster::shading::Shading::bytes)
                + command_bytes
                + vertex_capacity_bytes
                + assembled_index_bytes
                + clusters.size()
                + routes.size()
                + projection.size()
                + slots.size()
                + feedback.size()
                + reads.iter().map(|r| r.buf.size()).sum::<u64>(),
            cache_hit: cooked.cache_hit,
            ..Default::default()
        };
        if prepared.reads.is_some() {
            // All original static words can now be dropped. The pinned cut,
            // immutable recipes and bounded read queue remain.
            cooked.pages.clear();
        }
        cooked.pages.resize_with(page_count, Vec::new);
        let stream = Mutex::new(Stream {
            parked: false,
            page_origin: None,
            residency: Residency::new(page_count, slot_count),
            fine_reads: prepared.reads,
            stats,
            reads,
            snapshot: Vec::new(),
            rejected: Vec::new(),
            kit: kit::Roster::with_camera(&cooked.object_ids, if camera { bitmap_bytes as usize / 4 } else { 0 }),
            samples,
            pages: cooked.pages,
            vertices,
        });
        Ok(Self {
            arena,
            routes,
            projection,
            commands,
            feedback,
            indices,
            slots,
            pipeline,
            group,
            lists,
            kit_config: cooked.stream_kit,
            camera_fallback,
            secondary_views: std::sync::OnceLock::new(),
            metadata: clusters,
            bank_clusters,
            bank_pages,
            static_clusters,
            static_objects: cooked.object_ids.len(),
            static_cache: cooked.cache_id,
            static_indices,
            static_pages,
            page_count,
            stream,
            cluster_count,
            object_count,
            max_uploads,
            tolerance_px,
            pool_first,
            indirect_count: ctx.indirect_count,
            diagnostics: std::sync::atomic::AtomicBool::new(false),
            reference_requested: std::sync::atomic::AtomicBool::new(false),
            sample_stride: stride as u32,
            parent_causes: parent_causes && camera,
            streaming: prepared.streaming,
            traversal,
            raster,
            shading,
            counter_words,
            adaptive_charts,
        })
    }

    /// Keep the resident banks, serials and staging ring. A regional camera
    /// has no selections in this namespace, even if its local eye is near SF.
    pub(crate) fn park(&self) {
        let mut stream = self.stream.lock().unwrap();
        if stream.parked {
            return;
        }
        stream.parked = true;
        Self::retire_camera_feedback(&mut stream);
    }

    fn retire_camera_feedback(stream: &mut Stream) {
        if let Some(reader) = &mut stream.fine_reads {
            stream.stats.nanite.reads = reader.retire();
        }
        stream.page_origin = None;
        stream.stats.retire_feedback();
        stream.kit.retire_camera();
        stream.snapshot.clear();
        stream.rejected.clear();
        let s = &mut stream.stats;
        s.nanite.read(&[0; traversal::FEEDBACK]);
        s.read_selection(&[0; HEADER_WORDS]);
        s.requested_pages = 0;
        s.missing_pages = 0;
        s.uploaded_pages = 0;
    }

    /// After reading a still or clip frame, before encoding the next one.
    /// Gameplay never waits on staging. Its saturated ring can drop the
    /// final copy of a capture, even after every submitted command finished.
    /// Recover that frame from the intact counters, not an older camera.
    pub fn capture_feedback(&self, ctx: &GpuContext) {
        self.finish_capture(ctx, false);
    }

    /// Camera cutout winners before ordinary city depth. Only the final
    /// accepted copy for this shot can supply counts for its static rows.
    pub fn capture_cutouts(&self, ctx: &GpuContext) -> Option<(u64, Vec<[u32; 2]>)> {
        let sample = self.capture_materials(ctx)?;
        sample.cutouts.map(|rows| (sample.serial, rows))
    }

    /// Consume the same diagnostic copy once for all camera materials.
    pub fn capture_materials(&self, ctx: &GpuContext) -> Option<CameraSamples> {
        self.finish_capture(ctx, true)
    }

    fn finish_capture(&self, ctx: &GpuContext, materials: bool) -> Option<CameraSamples> {
        if self.diagnostics.load(Ordering::Relaxed) {
            let mut stream = self.stream.lock().unwrap();
            if stream.parked {
                return None;
            }
            let serial = stream.stats.submitted_serial;
            let ready = |r: &Readback| r.state.load(Ordering::Acquire) == READY;
            if serial > stream.stats.retired_through
                && serial > stream.stats.consumed_serial
                && !stream.reads.iter().any(|r| r.serial == serial && ready(r))
            {
                // Reuse an older staging slot. Do not process its demand or
                // advance the serial, pages or camera a second time.
                let origin = stream.stats.feedback.submitted;
                if let Some(slot) = stream
                    .reads
                    .iter_mut()
                    .find(|r| r.state.load(Ordering::Acquire) != PENDING)
                {
                    if ready(slot) {
                        slot.buf.unmap();
                    }
                    let mut enc = ctx.device.create_command_encoder(&Default::default());
                    self.copy_feedback(&mut enc, slot, serial, origin);
                    ctx.queue.submit([enc.finish()]);
                }
                // A device or map failure leaves the serial stale and is
                // rejected by the capture validator.
                let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        let mut stream = self.stream.lock().unwrap();
        if stream.parked { return None; }
        self.consume_ready(&ctx.queue, &mut stream, materials)
    }

    /// Copy completed frame feedback without stalling the render thread.
    /// Late readbacks may arrive out of order. Never undo more recent demand.
    pub fn take_feedback(&self, queue: &wgpu::Queue) {
        let mut stream = self.stream.lock().unwrap();
        if !stream.parked {
            self.consume_ready(queue, &mut stream, false);
        }
    }

    fn consume_ready(&self, queue: &wgpu::Queue, stream: &mut Stream, materials: bool) -> Option<CameraSamples> {
        let next = stream
            .reads
            .iter()
            .enumerate()
            .filter(|(_, r)| r.state.load(Ordering::Acquire) == READY)
            .max_by_key(|(_, r)| r.serial)
            .map(|(i, _)| i);
        let next = next?;
        let serial = stream.reads[next].serial;
        let slot = &stream.reads[next];
        let words = if serial > stream.stats.consumed_serial
            && let Ok(view) = slot.buf.slice(..slot.bytes).get_mapped_range()
        {
            // A late map still retires the copy. Only post-return culls can
            // publish visibility, wake a bank or change page residency.
            stream.stats.accept_feedback(serial, next, slot.origin)
                .then(|| bytemuck::pod_collect_to_vec::<u8, u32>(&view))
        } else {
            None
        };
        for r in &stream.reads {
            if r.serial <= serial && r.state.load(Ordering::Acquire) == READY {
                r.buf.unmap();
                r.state.store(FREE, Ordering::Release);
            }
        }
        let words = words?;
        let (words, winners) = self.split_comparison(&words);
        stream.stats.feedback.winners = winners;
        let (words, bits) = words.split_at(words.len() - (self.camera_bytes() / 4) as usize);
        if !bits.is_empty() {
            stream.kit.feedback(serial, bits);
        }
        let (priority, rest) = words[HEADER_WORDS..].split_at(self.page_count);
        let (counters, samples) = rest.split_at(self.counter_words);
        if !counters.is_empty() {
            stream.stats.nanite.read(counters);
        }
        stream.snapshot.clear();
        stream.rejected.clear();
        for (index, entry) in samples.chunks_exact(2).take(stream.samples.len()).enumerate() {
            let sample = stream.samples[index];
            if let Some(offset) = (sample.cluster_id as usize).checked_sub(self.static_clusters) {
                if !stream.kit.current(offset / self.bank_clusters, serial) {
                    continue;
                }
            }
            let selected = match entry[0] {
                1 => "coarse",
                2 => "fine",
                3 => "fallback",
                4 => "pinned",
                5 => "split",
                code => {
                    let reason = match code {
                        6 => "inactive object",
                        7 => "outside frustum",
                        8 => "backface cone",
                        9 => "below pixel threshold",
                        10 => "missing ancestor page",
                        11 => "ancestor level selected",
                        _ => continue,
                    };
                    stream.rejected.push(RejectedCandidate {
                        cluster_id: sample.cluster_id,
                        object_id: sample.object_id,
                        min: sample.min,
                        max: sample.max,
                        reason,
                        parent_reason: (code == 6).then(|| parent_reason(entry[1])),
                    });
                    continue;
                }
            };
            stream.snapshot.push(ClusterSample {
                selected,
                error_px: f32::from_bits(entry[1]),
                ..sample
            });
        }
        let mut requests: Vec<_> = priority
            .iter()
            .enumerate()
            .filter(|(id, p)| {
                **p > 0
                    && id
                        .checked_sub(self.static_pages)
                        .is_none_or(|offset| stream.kit.current(offset / self.bank_pages, serial))
            })
            .map(|(i, _)| i as u32)
            .collect();
        if self.streaming.is_none() {
            requests.sort_unstable_by_key(|&id| (std::cmp::Reverse(priority[id as usize]), id));
        }
        let missing = requests
            .iter()
            .filter(|&&id| stream.residency.slots()[id as usize] == u32::MAX)
            .count();
        let uploads = if let Some(manager) = &self.streaming {
            if let Some(reader) = &mut stream.fine_reads {
                let start = std::time::Instant::now();
                reader.begin();
                let uploads = manager.update_available(
                    &mut stream.residency, &requests, priority, self.max_uploads,
                    |page| reader.available(page),
                );
                let mut count = 0;
                for upload in &uploads {
                    if (upload.page as usize) < self.static_pages {
                        stream.pages[upload.page as usize] = reader.take(upload.page)
                            .expect("resident static page must have a completed read");
                        count += 1;
                    }
                }
                stream.stats.nanite.reads = reader.finish(start, count, uploads.len() == self.max_uploads);
                uploads
            } else {
                manager.update(&mut stream.residency, &requests, priority, self.max_uploads)
            }
        } else {
            stream.residency.update(&requests, self.max_uploads)
        };
        for upload in &uploads {
            let offset =
                (self.pool_first as u64 + u64::from(upload.slot) * PAGE_INDICES as u64) * 4;
            let id = upload.page as usize;
            if let Some(a) = &self.arena
                && !a.shared()
            {
                let bytes = a.upload(
                    queue,
                    &self.indices,
                    offset,
                    a.slot(upload.slot),
                    &stream.vertices[id],
                    &stream.pages[id],
                );
                stream.stats.vertex_bytes_streamed += bytes;
            } else {
                queue.write_buffer(
                    &self.indices,
                    offset,
                    bytemuck::cast_slice(&stream.pages[id]),
                );
            }
            stream.stats.uploaded_bytes += (stream.pages[id].len() * 4) as u64;
            if stream.fine_reads.is_some() && id < self.static_pages {
                stream.pages[id] = Vec::new();
            }
        }
        if !uploads.is_empty() {
            queue.write_buffer(
                &self.slots,
                0,
                bytemuck::cast_slice(stream.residency.slots()),
            );
        }
        let resident = stream
            .residency
            .slots()
            .iter()
            .filter(|&&s| s != u32::MAX)
            .count();
        stream.stats.nanite.sample_slots(
            self.diagnostics.load(Ordering::Relaxed), serial, stream.residency.slots(), &uploads,
        );
        let stats = &mut stream.stats;
        stats.evicted_pages +=
            (stats.resident_pages + uploads.len() as u32).saturating_sub(resident as u32) as u64;
        stats.resident_pages = resident as u32;
        stats.read_selection(words);
        stats.peak_resident_pages = stats.peak_resident_pages.max(stats.resident_pages);
        stats.requested_pages = requests.len() as u32;
        stats.missing_pages = missing as u32;
        stats.uploaded_pages = uploads.len() as u32;
        if materials && serial == stats.submitted_serial && stats.accepted_camera_route(serial)?.shading_active {
            return self.camera_materials(serial, words, stream.samples.len(), &stats.nanite);
        }
        None
    }

    pub fn update(&self, queue: &wgpu::Queue, cam: &Camera, height_px: u32) {
        let diagnostics = self.diagnostics.load(Ordering::Relaxed);
        {
            let mut stream = self.stream.lock().unwrap();
            stream.parked = false;
            self.consume_ready(queue, &mut stream, false);
            stream.page_origin = (diagnostics && self.streaming.is_some())
                .then(|| feedback::PageOrigin::new(&stream.stats.nanite));
        }
        if self.kit_config.is_some() {
            self.advance_kit(queue, cam);
        }
        let p = Projection {
            forward: cam.forward().to_array(),
            focal_px: height_px.max(1) as f32 * 0.5 / (cam.fov_y_deg.to_radians() * 0.5).tan(),
            near_m: cam.near.max(f32::EPSILON),
            tolerance_px: self.tolerance_px,
            pool_first: self.pool_first,
            page_and_cull: PAGE_INDICES as u32
                | (u32::from(crate::pbr_pipeline::cluster_hzb()) << 16)
                | (u32::from(crate::pbr_pipeline::screen_cull()) << 17)
                | (u32::from(self.camera_bytes() != 0) << 18)
                | (u32::from(self.adaptive_charts) << 19)
                | (u32::from(diagnostics && self.parent_causes) << 20),
            sample_info: [
                if diagnostics {
                    self.sample_stride
                } else {
                    0
                },
                (HEADER_WORDS + self.page_count + self.counter_words) as u32,
                self.static_clusters as u32,
                self.arena.as_ref().map_or(0, arena::Arena::output),
            ],
        };
        queue.write_buffer(&self.projection, 0, bytemuck::bytes_of(&p));
    }

    /// One sampled frame of an explicit clip only. The renderer also
    /// requires all three diagnostic gates and an active camera export.
    pub fn request_clip_visibility_reference(&self, sampled: bool) {
        self.reference_requested.store(sampled, Ordering::Relaxed);
    }

    /// Enable before update. Without diagnostics, no sample data crosses to the CPU.
    pub fn set_diagnostics(&self, enabled: bool) {
        self.diagnostics.store(enabled, Ordering::Relaxed);
    }
    pub fn snapshot(&self) -> Vec<ClusterSample> {
        self.stream.lock().unwrap().snapshot.clone()
    }

    /// Clip storage was available and candidate readback is enabled.
    pub fn parent_rejection_causes(&self) -> bool {
        self.parent_causes && self.diagnostics.load(Ordering::Relaxed)
    }

    /// Same sampling stride, serial and generation checks as visible samples.
    pub fn rejected_candidates(&self) -> Vec<RejectedCandidate> {
        self.stream.lock().unwrap().rejected.clone()
    }

    pub fn stats(&self) -> ClusterStats {
        self.stream.lock().unwrap().stats
    }

    pub(crate) fn material_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.shading.as_ref().map(|s| &s.ownership.layout)
    }

    pub(crate) fn secondary_shape() -> (usize, usize) {
        (kit::BANKS, kit::capacity(true).0)
    }

    /// The optional table is owned by the shadow/probe bind groups. Only
    /// tables with a reserved bank suffix advertise COPY_DST.
    pub(crate) fn attach_secondary_views(&self, table: &Buffer) {
        if self.model_pages_enabled() && table.usage().contains(Usage::COPY_DST) {
            let _ = self.secondary_views.set(table.clone());
        }
    }

    /// Whether the clusters are drawn through the city's own commands (`draw` adds none).
    pub(crate) fn in_arena(&self) -> bool {
        self.arena.is_some()
    }

    pub(crate) fn material_bindings(&self) -> Option<wgpu::BindGroup> {
        self.shading.as_ref().map(|s| s.camera())
    }

    /// Whether this view binds the camera's filtered face ownership.
    /// None means ordinary two-group pipelines with no visibility layout.
    pub fn material_visibility_active(&self) -> Option<bool> {
        self.shading.as_ref().map(|s| s.camera() != s.ownership.empty)
    }

    /// Existing material header, per-object offsets and face keys. The
    /// diagnostic must copy these before a subsequent cull reuses them.
    pub(crate) fn coverage_ownership(&self) -> Option<(&Buffer, u32)> {
        let owner = &self.shading.as_ref()?.ownership;
        Some((&owner.data, owner.object_count))
    }

    /// Consume visibility before the matching camera draw. A failed or
    /// unavailable attachment leaves the original assembled draw intact.
    pub(crate) fn submit_visible(&self, enc: &mut wgpu::CommandEncoder, draw: &wgpu::BindGroup,
            renderer: &crate::Renderer, size: (u32, u32), last: bool, issued: Option<[u32; 16]>) -> bool {
        let Some(raster) = &self.raster else { return false };
        // Regional draws have their own object namespace and no SF pages.
        // Drop the previous camera binding even for debug ID views, which
        // otherwise rasterize the city on the last pass without issued lists.
        if renderer.planet.is_some() {
            if let Some(shading) = &self.shading { shading.bypass(); }
            return false;
        }
        if issued.is_none() && let Some(shading) = &self.shading { shading.bypass(); }
        if (issued.is_none() || self.shading.is_none()) && (!last || !renderer.debug_ids) { return false; }
        let d = &renderer.look.device;
        let counters = (issued.is_some() && self.shading.is_some()).then_some((
            &self.feedback, (HEADER_WORDS + self.page_count + 2) as u32,
        ));
        raster.encode(d, enc, draw, renderer, counters, size);
        let diagnostics = self.diagnostics.load(Ordering::Relaxed);
        if let (Some(shading), Some(bounds)) = (&self.shading, issued)
            && let Some((view, hardware)) = raster.material_inputs(diagnostics)
        {
            shading.bind_camera_maps(d, &renderer.kit_textures, &renderer.kit_sampler);
            shading.prepare_audit(d, &view, diagnostics);
            shading.encode_surfaces(d, enc, &view, bounds, Some(&renderer.vertex_buf),
                diagnostics, hardware.as_ref(), Some(&renderer._material_buf));
            return true;
        }
        if let Some(shading) = &self.shading { shading.bypass(); }
        false
    }

    /// Most recent opaque static visibility on a supported single-sample camera.
    pub fn visibility(&self) -> Option<VisibilityView> {
        if self.stream.lock().unwrap().parked {
            return None;
        }
        self.raster.as_ref()?.view()
    }

    fn camera_bytes(&self) -> u64 {
        if self.kit_config.as_ref().is_some_and(|c| c.camera) {
            self.object_count.div_ceil(32) * 4
        } else {
            0
        }
    }

    // Clear once for both culls. A late pass writes to distinct regions.
    pub fn clear(&self, enc: &mut wgpu::CommandEncoder) {
        if self.camera_bytes() != 0 {
            enc.clear_buffer(&self.routes, self.object_count * 8, None);
        }
        enc.clear_buffer(&self.feedback, 0, None);
        if let Some(r) = &self.raster { r.clear(enc); }
        if let Some(s) = &self.shading { s.clear_frame(enc, self.diagnostics.load(Ordering::Relaxed)); }
        // Count emulation clears each registered list to its draw bound.
        // Only fixed-count draws require clearing the entire command slab.
        if self.arena.is_none() && !self.indirect_count && self.lists.is_none() {
            enc.clear_buffer(&self.commands, 0, None);
        }
    }
    pub fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        if let Some(t) = &self.traversal {
            t.encode(pass);
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        if let Some(t) = &self.traversal {
            pass.dispatch_workgroups_indirect(&t.candidates, 0);
            return;
        }
        pass.dispatch_workgroups(
            if self.arena.is_some() {
                self.cluster_count
            } else {
                self.cluster_count.div_ceil(64)
            },
            1,
            1,
        );
    }
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, city_offset: u64, original: &Buffer) {
        if self.arena.is_some() {
            return;
        }
        let region = city_offset / (self.object_count * DRAW_ARGS_BYTES);
        if region == 1 {
            return;
        } // glass stays on the original blended path
        let offset = region * u64::from(self.cluster_count) * DRAW_ARGS_BYTES;
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        if self.indirect_count || self.lists.is_some() {
            counted::draw_indexed(
                pass,
                self.lists.as_ref(),
                region as usize,
                &self.commands,
                offset,
                &self.feedback,
                4 * region,
                self.cluster_count,
            );
        } else {
            pass.multi_draw_indexed_indirect(&self.commands, offset, self.cluster_count);
        }
        pass.set_index_buffer(original.slice(..), wgpu::IndexFormat::Uint32);
    }
    pub fn feedback(&self, enc: &mut wgpu::CommandEncoder) {
        self.feedback_for(enc, None, false);
    }

    pub(crate) fn feedback_for(
        &self,
        enc: &mut wgpu::CommandEncoder,
        frame: Option<PresentedFrame>,
        shading_active: bool,
    ) {
        self.camera_feedback(enc, frame, shading_active, None);
    }

    pub(crate) fn camera_feedback(
        &self,
        enc: &mut wgpu::CommandEncoder,
        frame: Option<PresentedFrame>,
        shading_active: bool,
        city_bins: Option<crate::city_bins::CameraDraw>,
    ) {
        // A missing or bypassed audit cannot leave a request for a later view.
        self.reference_requested.store(false, Ordering::Relaxed);
        let mut stream = self.stream.lock().unwrap();
        let origin = feedback::Source {
            frame,
            city_bins,
            pages: stream.page_origin,
            shading_active,
            traversal: self.traversal.is_some(),
            packed: self.streaming.is_some(),
        };
        let slot = stream.reads.iter().position(|r| r.state.load(Ordering::Acquire) == FREE);
        stream.stats.submit_feedback(origin, slot.is_none());
        let serial = stream.stats.submitted_serial;
        if let Some(i) = slot {
            self.copy_feedback(enc, &mut stream.reads[i], serial, origin);
        }
    }

    fn copy_feedback(
        &self,
        enc: &mut wgpu::CommandEncoder,
        r: &mut Readback,
        serial: u64,
        origin: feedback::Source,
    ) {
        r.serial = serial;
        r.origin = origin;
        r.state.store(PENDING, Ordering::Release);
        r.bytes = if self.diagnostics.load(Ordering::Relaxed) {
            self.feedback.size()
        } else {
            ((HEADER_WORDS + self.page_count + self.counter_words) * 4) as u64
        };
        let proof_bytes = if origin.shading_active && self.diagnostics.load(Ordering::Relaxed) {
            self.shading.as_ref().map_or(0, |s| {
                s.append_comparison(enc, &mut r.buf, r.bytes + self.camera_bytes())
            })
        } else { 0 };
        enc.copy_buffer_to_buffer(&self.feedback, 0, &r.buf, 0, r.bytes);
        if origin.shading_active && self.diagnostics.load(Ordering::Relaxed)
            && let Some(s) = &self.shading
        {
            s.copy_audit(enc, &r.buf);
        }
        let bytes = self.camera_bytes();
        if bytes != 0 {
            enc.copy_buffer_to_buffer(&self.routes, self.object_count * 8, &r.buf, r.bytes, bytes);
            r.bytes += bytes;
        }
        r.bytes += proof_bytes;
        let state = Arc::clone(&r.state);
        enc.map_buffer_on_submit(&r.buf, wgpu::MapMode::Read, ..r.bytes, move |res| {
            state.store(if res.is_ok() { READY } else { FREE }, Ordering::Release);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster_geometry::Cluster;
    use crate::scene::GpuObject;
    use bytemuck::Zeroable;

    #[test]
    fn city_cull_and_cluster_shaders_validate() {
        let source = crate::wgsl!("cull.wgsl");
        assert_eq!(cull_source(source, false, false).as_ref(), source);
        let city = |paged| {
            format!(
                "{}\n{}{}{}{}",
                cull_source(source, true, paged),
                crate::occlusion::OCCLUSION_WGSL,
                crate::landmarks::cull_constants_wgsl(),
                crate::hlod::cull_constants_wgsl(),
                crate::CityClasses::cull_wgsl()
            )
        };
        for src in [
            city(false).as_str(),
            city(true).as_str(),
            selection_source(false, false, false, false).as_str(),
            selection_source(false, true, false, false).as_str(),
            selection_source(true, false, false, true).as_str(),
            selection_source(true, true, false, false).as_str(),
            selection_source(true, true, true, false).as_str(),
            selection_source(true, true, true, true).as_str(),
        ] {
            use wgpu::naga;
            let m = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        }
        assert_eq!(size_of::<Cluster>(), 64);
        assert_eq!(size_of::<Projection>(), 48);
    }

    // Two coarse parts exceed one pixel at 100 px height. The third stays
    // below one pixel. A fourth lies behind the eye. The last is pinned.
    fn fixture() -> Cooked {
        let part = |id: u32, z: f32, error_m: f32, page: u32| Cluster {
            min: [-0.25, -0.25, z - 0.5],
            max: [0.25, 0.25, z],
            object_id: 1,
            error_m,
            page,
            coarse_first: id * 3,
            coarse_count: 3,
            fine_first: if page == 1 { 3 } else { 0 },
            fine_count: if page == u32::MAX { 0 } else { 6 },
            parent: 0,
            children: 0,
            source_or_cone: 0,
        };
        Cooked {
            object_ids: vec![1],
            clusters: vec![
                part(0, -4., 0.4, 0),
                part(1, -10., 0.4, 1),
                part(2, -20., 0.1, 0),
                part(3, 5., 1., 1),
                part(4, -5., 0., u32::MAX),
            ],
            coarse_indices: [2, 3, 4].repeat(5),
            pages: vec![vec![2, 3, 4, 4, 3, 5], vec![2, 2, 2, 2, 3, 5, 5, 3, 4]],
            ..Default::default()
        }
    }

    #[test]
    fn nanite_split_groups_select_one_complete_cut_on_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP Nanite split-group GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Inject both orders of partial installation and a slot swap.
        let missing = u32::MAX;
        let states = [[missing, missing], [2, missing], [missing, 3], [2, 3], [3, 2], [2, 2]];
        let mut nodes = Vec::new();
        let mut expected = Vec::new();
        for (i, [a, b]) in states.into_iter().enumerate() {
            let base = Cluster {
                min: [0., 0., 10.],
                max: [0., 0., 10.],
                coarse_count: 3,
                page: missing,
                ..Cluster::zeroed()
            };
            for first in [0x4000_0ffe, 0x4000_0fff, 0] {
                nodes.push(Cluster {
                    parent: 4 * (i as u32 + 1),
                    coarse_first: first,
                    ..base
                });
            }
            nodes.push(Cluster {
                children: 3,
                fine_first: 0x4000_0ffe,
                fine_count: 9,
                coarse_first: 7,
                source_or_cone: 9,
                page: 2 * i as u32 + 1,
                error_m: 1.,
                ..base
            });
            if a == missing || b == missing || a == b {
                expected.extend([0, 0, 0, 0, 0, 0, 3, 7]);
            } else {
                expected.extend([3, 32 + a * 4096 + 4094, 3, 32 + a * 4096 + 4095, 3, 32 + b * 4096, 0, 0]);
            }
        }
        // A second-level page is present in every case. Check that the
        // actual node pass still stops at an incomplete grandparent.
        let mut resident: Vec<u32> = states.iter().flatten().copied().collect();
        let child_page = resident.len() as u32;
        resident.push(4);
        let child_start = nodes.len() as u32;
        for i in 0..states.len() as u32 {
            let base = nodes[(4*i) as usize];
            nodes.push(Cluster { parent: child_start + i*2 + 2, ..base });
            nodes.push(Cluster {
                parent: i*4 + 4, children: 2, page: child_page, error_m: 0.5,
                fine_first: 0, fine_count: 6, source_or_cone: 6, ..base
            });
        }
        let d = &ctx.device;
        let init = |bytes: &[u8], usage| d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None, contents: bytes, usage,
        });
        let proj = Projection {
            forward: [0., 0., 1.], focal_px: 100., near_m: 1., tolerance_px: 1.,
            pool_first: 32, page_and_cull: 4096, sample_info: [0, 64, nodes.len() as u32, 0],
        };
        let buffers = [
            (0, init(&[0; 112], Usage::UNIFORM)),
            (1, init(bytemuck::bytes_of(&proj), Usage::UNIFORM)),
            (2, init(bytemuck::cast_slice(&nodes), Usage::STORAGE)),
            (3, init(&[0; 64], Usage::STORAGE)),
            (4, init(bytemuck::bytes_of(&2u32), Usage::STORAGE)),
            (5, init(bytemuck::cast_slice(&resident), Usage::STORAGE)),
            (7, init(&[0; 512], Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST)),
            (8, init(&[0; 64], Usage::STORAGE)),
        ];
        for queued in [false, true] {
            let mut want = expected.clone();
            let mut source = selection_source(true, true, queued, false) + r#"
                @compute @workgroup_size(1)
                fn probe(@builtin(global_invocation_id) id: vec3u) {
                    let draw = select_one(id.x, true);
                    atomicStore(&feedback[64u + 2u*id.x], draw.x);
                    atomicStore(&feedback[65u + 2u*id.x], draw.y);
                "#;
            if queued {
                let rows = 64 + expected.len();
                source.push_str(&format!(r#"
                    if (id.x % 4u == 0u) {{
                        var s: HierarchySlice;
                        s.lod_bounds = vec4f(0.,0.,10.,0.);
                        s.max_parent_error = .5;
                        s.child_ref = {child_start}u + id.x/2u;
                        s.range_key = 0x40000001u | ({child_page}u << 5u);
                        atomicStore(&feedback[{rows}u + id.x/4u], u32(visit_group(s)));
                    }}"#));
                want.extend([0, 0, 0, 1, 1, 0]);
            }
            source.push('}');
            let count_offset = want.len() as u64 * 4;
            want.extend([2, 4]); // Two complete splits and four fallback cuts.
            let read = d.create_buffer(&wgpu::BufferDescriptor {
                label: None, size: want.len() as u64 * 4,
                usage: Usage::COPY_DST | Usage::MAP_READ, mapped_at_creation: false,
            });
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None, source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: None, module: &module, entry_point: Some("probe"),
                compilation_options: Default::default(), cache: None,
            });
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None, layout: &pipeline.get_bind_group_layout(0),
                entries: &buffers.iter().map(|(binding, buffer)| wgpu::BindGroupEntry {
                    binding: *binding, resource: buffer.as_entire_binding(),
                }).collect::<Vec<_>>(),
            });
            let mut enc = d.create_command_encoder(&Default::default());
            enc.clear_buffer(&buffers[6].1, 0, None);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(child_start, 1, 1);
            }
            enc.copy_buffer_to_buffer(&buffers[6].1, 256, &read, 0, count_offset);
            enc.copy_buffer_to_buffer(&buffers[6].1, 58 * 4, &read, count_offset, 8);
            ctx.queue.submit([enc.finish()]);
            let bytes = crate::read_mapped(&ctx, &read).unwrap();
            let actual: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
            assert_eq!(actual, want, "queued={queued}");
        }
    }

    #[test]
    fn nanite_projected_spheres_match_the_rigid_reference_on_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP Nanite projection GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        // Rigid identity-transform reference from the two pinned shader
        // functions identified in lod.wgsl. Forward +Z, near and scale 1.
        // Bits test parent equality, strict rejection and minimum leaf error.
        let cases: [([f32; 4], [f32; 2], u32); 8] = [
            ([0., 0., 10., 0.], [10., 10.], 1),
            ([0., 0., 10., 2.], [7.838367, 12.], 7),
            ([3., 4., 12., 2.], [8.52916, 13.597628], 7),
            ([12., 0., 5., 4.5], [0.07093675, 6.4634604], 3),
            ([1., 0., 1., 2.], [0.31622776, 3.], 3),
            ([0., 0., 0., 2.], [0.5, 2.], 3),
            ([0., 0., -1., 2.], [0., 0.], 3),
            ([5., 0., 10., 5.], [3., 15.], 7),
        ];
        let d = &ctx.device;
        let data = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&cases.map(|c| c.0)),
            usage: Usage::STORAGE | Usage::COPY_SRC,
        });
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: data.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let source = selection_source(true, true, true, false)
            + r#"
            @group(0) @binding(15) var<storage, read_write> cases: array<vec4f>;
            @compute @workgroup_size(1)
            fn probe(@builtin(global_invocation_id) id: vec3u) {
                let b = cases[id.x];
                let s = projected_edge_scales(b.xyz, b.w, vec3f(0, 0, 1), 1.);
                let bits = select(0., 1., nanite_cut(s, 1., 10., 0.))
                         + select(0., 2., nanite_cut(s, 1., 9., 0.))
                         + select(0., 4., nanite_cut(s, 1., 10., 11.));
                cases[id.x] = vec4f(s, bits, 0.);
            }"#;
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 15,
                resource: data.as_entire_binding(),
            }],
        });
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(cases.len() as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&data, 0, &read, 0, data.size());
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(&ctx, &read).unwrap();
        let output: Vec<[f32; 4]> = bytemuck::pod_collect_to_vec(&bytes);
        assert_eq!(output.len(), cases.len());
        for ((sphere, scale, mask), result) in cases.into_iter().zip(output) {
            for k in 0..2 {
                assert!(
                    (result[k] - scale[k]).abs() < 2e-5,
                    "{sphere:?}: {result:?}"
                );
            }
            assert_eq!(result[2], mask as f32, "{sphere:?}");
        }
    }

    #[test]
    fn gpu_cluster_starvation_mixed_detail_and_recovery() {
        let opts = crate::GpuOptions::default();
        let ctx = match GpuContext::new(GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP cluster GPU readback: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        let mut cam = Camera::new(glam::Vec3::ZERO, 0., 0., 1.);
        cam.fov_y_deg = 90.;
        let mut cull = crate::CullParams::zeroed();
        cull.planes = crate::frustum_planes(cam.view_proj()).map(|v| v.to_array());
        let mut objects = [GpuObject::zeroed(); 2];
        objects[1].base_vertex = -2;
        objects[1].kind = 5;
        let init = |contents: &[u8], usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let ob = init(bytemuck::cast_slice(&objects), Usage::STORAGE);
        let params = init(bytemuck::bytes_of(&cull), Usage::UNIFORM | Usage::COPY_DST);
        let counts = init(
            bytemuck::cast_slice(&[0u32; crate::COUNTER_WORDS]),
            Usage::STORAGE,
        );
        let read = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: DRAW_ARGS_BYTES * 5,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let make = |slots| {
            ClusterDraw::new(
                &ctx,
                fixture(),
                &ob,
                &params,
                &counts,
                slots,
                1,
                1.,
                None,
                None,
                None,
            )
            .unwrap()
        };
        let draw = |pass: &ClusterDraw, route: u32, height: u32, expected: u32| {
            pass.update(&ctx.queue, &cam, height);
            // Inject the parent decision only. Culling, demand, paging and
            // indirect vertices all use the production pipeline.
            ctx.queue
                .write_buffer(&pass.routes, 4, bytemuck::bytes_of(&route));
            let mut enc = d.create_command_encoder(&Default::default());
            pass.clear(&mut enc);
            {
                let mut compute = enc.begin_compute_pass(&Default::default());
                pass.encode(&mut compute);
            }
            pass.feedback(&mut enc);
            let offset = u64::from(route.saturating_sub(2)) * 5 * DRAW_ARGS_BYTES;
            enc.copy_buffer_to_buffer(&pass.commands, offset, &read, 0, read.size());
            ctx.queue.submit([enc.finish()]);
            let mut draws: Vec<[u32; 5]> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &read).unwrap());
            pass.take_feedback(&ctx.queue);
            let stats = pass.stats();
            assert_eq!(stats.submitted_serial, stats.consumed_serial);
            assert_eq!(stats.visible, expected);
            draws.truncate(stats.visible as usize);
            for cmd in &draws {
                assert_eq!((cmd[1], cmd[3] as i32, cmd[4]), (1, -2, 1));
            }
            draws.sort_by_key(|v| v[2]);
            (
                stats,
                draws.into_iter().map(|v| (v[0], v[2])).collect::<Vec<_>>(),
            )
        };

        let frame = |pass: &ClusterDraw, route, height| {
            draw(pass, route, height, if route == 1 { 0 } else { 4 })
        };
        // First observe every instance with the clip planes disabled.
        // The visible and rejected samples must partition that exact set.
        let reference = make(1);
        reference.set_diagnostics(true);
        let mut all = crate::CullParams::zeroed();
        all.planes = [[0., 0., 0., 1.]; 6];
        ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&all));
        let (_, full) = draw(&reference, 2, 100, 5);
        assert_eq!(full.len(), 5);
        assert!(reference.rejected_candidates().is_empty());
        let before: Vec<_> = reference.snapshot().iter().map(|s| s.cluster_id).collect();
        assert_eq!(before, [0, 1, 2, 3, 4]);
        ctx.queue.write_buffer(&params, 0, bytemuck::bytes_of(&cull));
        frame(&reference, 2, 100);
        let rejected = reference.rejected_candidates();
        let bounds = fixture().clusters[3];
        assert_eq!(rejected, [RejectedCandidate {
            cluster_id: 3, object_id: 1, reason: "outside frustum", parent_reason: None,
            min: bounds.min, max: bounds.max,
        }]);
        let mut ids: Vec<_> = reference.snapshot().iter().map(|s| s.cluster_id).collect();
        ids.extend(rejected.iter().map(|s| s.cluster_id));
        ids.sort_unstable();
        assert_eq!(ids, before);
        frame(&reference, 1, 100);
        assert!(reference.snapshot().is_empty());
        let rejected = reference.rejected_candidates();
        assert_eq!(rejected.len(), 5);
        assert!(rejected.iter().all(|s| s.reason == "inactive object"));
        assert!(rejected.iter().all(|s| s.parent_reason == Some("unknown")));
        reference.park();
        assert!(reference.rejected_candidates().is_empty());

        // Two leaves under group 3 and one leaf beside it, all under
        // root 4. Each depth is on a different page. Distinct offsets
        // make a stale lookup or drawing both sides of a cut observable.
        let tree = || {
            let node =
                |parent, children, error_m, coarse_first, page, fine_first, source_count| Cluster {
                    min: [-0.25, -0.25, -11.],
                    max: [0.25, 0.25, -10.],
                    object_id: 1,
                    parent,
                    children,
                    error_m,
                    coarse_first,
                    coarse_count: 3,
                    page,
                    fine_first,
                    fine_count: 6,
                    source_or_cone: source_count,
                };
            Cooked {
                object_ids: vec![1],
                clusters: vec![
                    node(4, 0, 0.1, 0, 0, 0, 0),
                    node(4, 0, 0.1, 3, 0, 6, 0),
                    node(5, 0, 0.1, 0, 0, 12, 0),
                    node(5, 2, 0.4, 3, 1, 0, 12),
                    node(0, 2, 1., 0, 2, 0, 18),
                ],
                coarse_indices: vec![2, 3, 4],
                pages: vec![
                    [2, 3, 4].repeat(6),
                    [2, 3, 4].repeat(2),
                    [2, 3, 4].repeat(2),
                ],
                ..Default::default()
            }
        };
        let vg =
            ClusterDraw::new(&ctx, tree(), &ob, &params, &counts, 3, 1, 1., None, None, None).unwrap();
        vg.set_diagnostics(true);
        let (cold, commands) = draw(&vg, 2, 400, 1);
        assert_eq!(
            (cold.fallback, cold.requested_pages, cold.groups_drawn),
            (1, 1, 1)
        );
        assert_eq!(commands, [(3, 0)]);
        let (middle, commands) = draw(&vg, 2, 400, 2);
        assert_eq!(
            (
                middle.groups_refined,
                middle.fallback,
                middle.source_triangles
            ),
            (1, 2, 6)
        );
        assert_eq!(commands, [(3, 3), (3, 6)]);
        let (leaves, commands) = draw(&vg, 2, 400, 3);
        assert_eq!(
            (leaves.groups_refined, leaves.fallback, leaves.groups_drawn),
            (2, 3, 0)
        );
        let page = PAGE_INDICES as u32;
        assert_eq!(commands, [(3, 3), (3, 3 + page), (3, 6 + page)]);
        let (full, commands) = draw(&vg, 2, 400, 3);
        assert_eq!((full.groups_refined, full.fine, full.triangles), (2, 3, 6));
        assert_eq!(
            commands,
            [(6, 3 + 2 * page), (6, 9 + 2 * page), (6, 15 + 2 * page)]
        );
        assert_eq!(
            vg.snapshot()
                .iter()
                .filter(|s| s.selected == "split")
                .count(),
            2
        );
        let (medium, _) = draw(&vg, 2, 36, 2);
        assert_eq!(
            (
                medium.groups_refined,
                medium.groups_drawn,
                medium.requested_pages
            ),
            (1, 1, 1)
        );
        let (distant, commands) = draw(&vg, 2, 10, 1);
        assert_eq!((distant.groups_drawn, distant.requested_pages), (1, 0));
        assert_eq!(commands, [(3, 0)]);
        // A pool too small for every level must converge on a complete
        // intermediate cut instead of evicting its ancestors.
        let tiny =
            ClusterDraw::new(&ctx, tree(), &ob, &params, &counts, 1, 1, 1., None, None, None).unwrap();
        draw(&tiny, 2, 400, 1);
        for _ in 0..3 {
            let (s, commands) = draw(&tiny, 2, 400, 2);
            assert_eq!((s.groups_refined, s.uploaded_pages, s.fallback), (1, 0, 2));
            assert_eq!(commands, [(3, 3), (3, 6)]);
        }

        // Encode four requests in one submission so all three staging
        // buffers are occupied. A dropped copy must be distinguishable
        // from a fresh selection even if the camera is stationary.
        let saturated = make(0);
        let mut enc = d.create_command_encoder(&Default::default());
        saturated.clear(&mut enc);
        for _ in 0..4 {
            saturated.feedback(&mut enc);
        }
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        saturated.take_feedback(&ctx.queue);
        let late = saturated.stats();
        assert_eq!(
            (
                late.submitted_serial,
                late.consumed_serial,
                late.missed_copies
            ),
            (4, 3, 1)
        );
        let (caught_up, _) = frame(&saturated, 2, 100);
        assert_eq!(
            (
                caught_up.submitted_serial,
                caught_up.consumed_serial,
                caught_up.missed_copies
            ),
            (5, 5, 1)
        );

        // A capture reports the actual missed frame, including its
        // unique demand. The three earlier empty copies cannot stand in
        // for the final selection or consume its single-upload budget.
        let capture = make(1);
        capture.set_diagnostics(true);
        capture.update(&ctx.queue, &cam, 100);
        ctx.queue
            .write_buffer(&capture.routes, 4, bytemuck::bytes_of(&2u32));
        let mut enc = d.create_command_encoder(&Default::default());
        capture.clear(&mut enc);
        for _ in 0..3 {
            capture.feedback(&mut enc);
        }
        {
            let mut compute = enc.begin_compute_pass(&Default::default());
            capture.encode(&mut compute);
        }
        capture.feedback(&mut enc);
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        capture.capture_feedback(&ctx);
        let copied = capture.stats();
        assert_eq!(
            (
                copied.submitted_serial,
                copied.consumed_serial,
                copied.missed_copies
            ),
            (4, 4, 1)
        );
        assert_eq!((copied.visible, copied.uploaded_pages), (4, 1));
        assert_eq!(capture.snapshot().len(), 4);
        capture.capture_feedback(&ctx);
        assert!(capture.capture_cutouts(&ctx).is_none(), "a consumed serial cannot supply a second set of owners");
        assert_eq!(capture.stats().uploaded_bytes, copied.uploaded_bytes);
        frame(&capture, 2, 100);

        // The old camera filled the ring and missed its last copy. Complete
        // the maps only after reentry, before any new city cull. Neither the
        // delayed demand nor the diagnostic recovery may page in the old view.
        let cut = make(1);
        cut.set_diagnostics(true);
        cut.update(&ctx.queue, &cam, 100);
        ctx.queue.write_buffer(&cut.routes, 4, bytemuck::bytes_of(&2u32));
        let mut enc = d.create_command_encoder(&Default::default());
        cut.clear(&mut enc);
        {
            let mut compute = enc.begin_compute_pass(&Default::default());
            cut.encode(&mut compute);
        }
        ctx.queue.submit([enc.finish()]);
        let mut enc = d.create_command_encoder(&Default::default());
        for _ in 0..=FEEDBACK_SLOTS {
            cut.feedback(&mut enc);
        }
        cut.park();
        cut.capture_feedback(&ctx);
        assert_eq!(cut.stats().consumed_serial, 0);
        let away = Camera::new(glam::Vec3::ZERO, std::f32::consts::PI, 0., 1.);
        cut.update(&ctx.queue, &away, 100);
        assert_eq!(cut.stats().consumed_serial, 0);
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        cut.capture_feedback(&ctx);
        let drained = cut.stats();
        assert_eq!(drained.consumed_serial, FEEDBACK_SLOTS as u64);
        assert_eq!(drained.submitted_serial, drained.consumed_serial + 1);
        assert_eq!((drained.visible, drained.requested_pages, drained.uploaded_bytes), (0, 0, 0));
        assert!(cut.snapshot().is_empty());
        let (fresh, _) = frame(&cut, 2, 100);
        assert_eq!((fresh.uploaded_pages, fresh.missed_copies), (1, 1));

        // A tile can complete after launch and the same arena object can
        // be reused at another address in world space after its eviction.
        let kit = ClusterDraw::new(
            &ctx,
            Cooked {
                stream_kit: Some(KitConfig {
                    camera: false,
                    cache_dir: None,
                    storage: crate::cluster_geometry::Storage::Indices,
                }),
                ..Default::default()
            },
            &ob,
            &params,
            &counts,
            2,
            1,
            1.,
            None,
            None,
            None,
        )
        .unwrap();
        kit.set_diagnostics(true);
        let (empty, _) = draw(&kit, 2, 100, 0);
        assert_eq!(
            (empty.kit_objects, empty.kit_visible, empty.objects),
            (0, 0, 0)
        );
        let offer = |tile| {
            kit.offer_kit(
                tile,
                1,
                1,
                vec![kit::Candidate {
                    kind: crate::scene::ObjectKind::Kit,
                    materials: Vec::new(),
                    object: 0,
                    vertex_start: 0,
                    vertex_count: 6,
                    min: glam::Vec3::splat(-1.),
                    max: glam::Vec3::ONE,
                    mesh: Arc::new(fixture()),
                }],
            );
        };
        for tile in [112, 425] {
            offer(tile);
            let (initial, _) = frame(&kit, 2, 100);
            assert_eq!((initial.fallback, initial.missing_pages), (2, 2));
            assert_eq!(
                (initial.kit_objects, initial.kit_tiles, initial.kit_visible),
                (1, 1, 4)
            );
            assert_eq!(initial.kit_parent_triangles, 9);
            assert_eq!(
                (initial.kit_source_triangles, initial.kit_triangles),
                (7, 4)
            );
            let (partial, _) = frame(&kit, 2, 100);
            assert_eq!((partial.kit_fine, partial.fallback), (1, 1));
            let (complete, commands) = frame(&kit, 2, 100);
            assert_eq!(
                (complete.kit_fine, complete.fallback, complete.kit_triangles),
                (2, 0, 6)
            );
            assert!(commands.contains(&(6, (kit::BANKS * kit::WORDS) as u32)));
            assert!(kit.snapshot().iter().all(|s| s.object_id == 1));
            if tile == 112 {
                let cold = kit.cold_camera_banks(&ctx.queue);
                assert_eq!(cold["detached_banks"], 1);
                assert_eq!(cold["active_banks"], 0);
                assert_eq!(cold["retired_through"], complete.submitted_serial);
                assert_eq!(cold["resident_pages_after"], 0);
                assert_eq!(cold["retained_cooked_offers"].as_array().unwrap().len(), 1);
                assert!(kit.snapshot().is_empty());
                // Both arena routes and feedback from the former bank are
                // retired. The original cooked candidate reloads normally.
                kit.take_feedback(&ctx.queue);
                assert_eq!(kit.stats().kit_objects, 0);
                let (fresh, _) = frame(&kit, 2, 100);
                assert_eq!((fresh.kit_objects, fresh.fallback, fresh.missing_pages), (1, 2, 2));
                let _ = frame(&kit, 2, 100);
                let (rewarmed, commands2) = frame(&kit, 2, 100);
                assert_eq!((rewarmed.kit_fine, rewarmed.fallback, rewarmed.kit_triangles),
                           (complete.kit_fine, complete.fallback, complete.kit_triangles));
                assert_eq!(commands2, commands);
                assert!(rewarmed.submitted_serial > complete.submitted_serial);
            }
            kit.remove_kit(&ctx.queue, tile);
            let (removed, _) = draw(&kit, 2, 100, 0);
            assert_eq!(
                (removed.kit_tiles, removed.objects, removed.resident_pages),
                (0, 0, 0)
            );
            assert_eq!(removed.evicted_pages, removed.kit_switches * 2);
            assert!(kit.snapshot().is_empty());
            eprintln!("qualified kit draw {complete:?}, retired tile {tile} {removed:?}");
        }

        let starving = make(0);
        for _ in 0..2 {
            let (s, commands) = frame(&starving, 2, 100);
            assert_eq!(
                (s.requested_pages, s.fallback, s.resident_pages, s.triangles),
                (2, 2, 0, 4)
            );
            assert_eq!(commands, [(3, 0), (3, 3), (3, 6), (3, 12)]);
        }
        assert!(starving.snapshot().is_empty());
        assert!(starving.rejected_candidates().is_empty());
        let stream = make(2);
        stream.set_diagnostics(true);
        let (s, _) = frame(&stream, 2, 100);
        assert_eq!((s.missing_pages, s.uploaded_pages, s.fallback), (2, 1, 2));
        let (s, commands) = frame(&stream, 2, 100);
        assert_eq!((s.fine, s.fallback, s.triangles), (1, 1, 5));
        assert_eq!(commands, [(3, 3), (3, 6), (3, 12), (6, 15)]);
        let samples = stream.snapshot();
        assert_eq!(
            samples
                .iter()
                .map(|s| (s.cluster_id, s.selected))
                .collect::<Vec<_>>(),
            [(0, "fine"), (1, "fallback"), (2, "coarse"), (4, "pinned")]
        );
        assert!((samples[0].error_px - 5.).abs() < 1e-4);
        let (s, commands) = frame(&stream, 4, 100); // late opaque region
        assert_eq!((s.fine, s.coarse, s.fallback, s.triangles), (2, 2, 0, 6));
        assert_eq!(
            commands,
            [(3, 6), (3, 12), (6, 15), (6, 18 + PAGE_INDICES as u32)]
        );
        let (s, _) = frame(&stream, 2, 10);
        assert_eq!((s.visible, s.fine, s.requested_pages), (4, 0, 0));
        let (s, _) = frame(&stream, 1, 100);
        assert!(stream.snapshot().is_empty());
        assert_eq!(s.peak_resident_pages, 2);
        assert_eq!(s.pinned_index_bytes, 15 * 4);
        assert_eq!(
            (s.visible, s.fine, s.requested_pages, s.triangles),
            (0, 0, 0, 0)
        );

        // Evict a physical slot twice. Read its contents and owners back from
        // the GPU, so an unchanged indirect offset cannot mask stale indices.
        let single = make(1);
        let mut beyond = cull;
        beyond.planes[4] = [0., 0., -1., -6.];
        let probe = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster slot and owner readback"),
            size: 32,
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        for (owner, total) in [(0, 24), (1, 60), (0, 84)] {
            let (planes, visible, offset, wanted) = if owner == 1 {
                (&beyond, 2, 18u32, 1)
            } else {
                (&cull, 4, 15u32, 2)
            };
            ctx.queue
                .write_buffer(&params, 0, bytemuck::bytes_of(planes));
            let (miss, original) = draw(&single, 2, 100, visible);
            assert_eq!(miss.requested_pages, wanted);
            assert_eq!(miss.uploaded_pages, 1);
            assert_eq!(miss.uploaded_bytes, total);
            assert_eq!(miss.missing_pages, miss.fallback);
            assert!(original.contains(&(3, owner * 3)));
            assert!(!original.contains(&(6, offset)));
            let (hit, commands) = draw(&single, 2, 100, visible);
            assert_eq!(
                (hit.fine, hit.uploaded_pages, hit.peak_resident_pages),
                (1, 0, 1)
            );
            assert_eq!(hit.fallback, wanted - 1);
            assert!(commands.contains(&(6, offset)));
            let mut copy = d.create_command_encoder(&Default::default());
            copy.copy_buffer_to_buffer(&single.slots, 0, &probe, 0, 8);
            copy.copy_buffer_to_buffer(&single.indices, u64::from(offset) * 4, &probe, 8, 24);
            ctx.queue.submit([copy.finish()]);
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&crate::read_mapped(&ctx, &probe).unwrap());
            assert_eq!(words[owner as usize], 0);
            assert_eq!(words[1 - owner as usize], u32::MAX);
            let first = (offset - 15) as usize;
            assert_eq!(
                words[2..],
                fixture().pages[owner as usize][first..first + 6]
            );
            eprintln!(
                "cluster page {owner}, misses {}, bytes {total}, GPU slot {words:?}",
                miss.missing_pages
            );
        }
    }
}
