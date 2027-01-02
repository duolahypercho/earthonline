//! Static camera traversal. The canonical index stream, object ranges and
//! material table remain available to shadows, reflection probes and rays.
use super::{Buffer, Cluster, Cooked, Usage};
use crate::cluster_geometry::{
    MISSING,
    nanite_pages::{
        bvh,
        streaming::{self, Streaming},
    },
    packed_pages,
};
use eo_farshore::half::f16;
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;

const POOL_RECORD: &str = "geometry/nanite";
const POOL_SETTING: &str = "geometry/nanite.resident_pages";

fn read_pool_setting(store: &mut eo_data::material_live::LiveRecords) -> Result<f64, &'static str> {
    store.add_settings().map_err(|_| "settings unavailable")?;
    let requested = store.resolve_number(
        POOL_SETTING, &eo_data::scoped::Here::default(), super::arena::SLOTS as f64,
    ).map_err(|_| "page setting unavailable")?;
    store.set_drawn(POOL_RECORD);
    Ok(requested)
}

impl super::ClusterDraw {
    // Agent and city indices live in different buffers. Use the same world
    // ceiling and refusal rules for both pools without sharing slot addresses.
    pub(crate) fn skin_page_slots(capacity: usize, graph: &Streaming) -> usize {
        let request = read_pool_setting(&mut eo_data::material_live::store());
        PagePool::default().limit(request, capacity.min(super::arena::SLOTS), graph)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SplitSample {
    parent: u32,
    object: u32,
    page: u32,
    slots: [u32; 2],
    installed: [u64; 2],
}

#[derive(Clone, Copy, Debug, Default)]
struct PagePool {
    requested: Option<f64>,
    effective: u32,
    fallback: Option<&'static str>,
    // The first few split groups in stable cluster order. A frame exposes
    // the whole count even if the diagnostic sample is truncated.
    splits: [Option<SplitSample>; 4],
    after_readback: u64,
}

impl PagePool {
    fn limit(&mut self, request: Result<f64, &'static str>, capacity: usize, graph: &Streaming) -> usize {
        self.requested = request.ok();
        let selected = request.and_then(|n| {
            if !(1.0..=super::arena::SLOTS as f64).contains(&n) || n.fract() != 0.0 {
                return Err("requires whole pages in the supported range");
            }
            let slots = capacity.min(n as usize);
            if slots < capacity && !graph.fits_slots(slots) {
                return Err("page and all prerequisite pages must fit together");
            }
            Ok(slots)
        });
        self.fallback = selected.err();
        let slots = selected.unwrap_or(capacity);
        self.effective = slots as u32;
        slots
    }

    // This is the table published *after* the consumed draw. Its generation
    // is the serial that installed the page, never the draw that used it.
    fn observe(&mut self, serial: u64, slots: &[u32], uploads: &[crate::cluster_geometry::Upload]) {
        for split in self.splits.iter_mut().flatten() {
            for (i, page) in [split.page - 1, split.page].into_iter().enumerate() {
                let slot = slots[page as usize];
                if self.after_readback == 0 || slot != split.slots[i] || slot == MISSING {
                    split.installed[i] = 0;
                }
                if uploads.iter().any(|u| u.page == page && u.slot == slot) {
                    split.installed[i] = serial;
                }
                split.slots[i] = slot;
            }
        }
        self.after_readback = serial;
    }

    fn json(&self) -> serde_json::Value {
        use serde_json::json;
        if self.effective == 0 { return serde_json::Value::Null; }
        let observed = self.after_readback != 0;
        let splits = observed.then(|| {
            self.splits.iter().flatten().map(|s| {
                let pages = [0usize, 1].map(|i| json!({
                    "page": s.page - 1 + i as u32,
                    "slot": (s.slots[i] != MISSING).then_some(s.slots[i]),
                    "installed_after_serial": (s.installed[i] != 0).then_some(s.installed[i]),
                }));
                json!({"parent":s.parent,"object":s.object,"pages":pages})
            }).collect::<Vec<_>>()
        });
        json!({
            "requested_pages": self.requested, "effective_pages": self.effective,
            "fallback": self.fallback, "after_readback_serial": observed.then_some(self.after_readback),
            "split_groups": splits,
        })
    }
}

#[test]
fn nanite_pool_loads_the_shared_startup_layer() {
    let mut records = eo_data::material_live::LiveRecords::default();
    assert_eq!(read_pool_setting(&mut records), Ok(128.0));
    assert!(records.is_drawn(POOL_RECORD));
    let layer = eo_data::scoped::Layer::parse(
        r#"{"schema":"eo-scoped-settings/1","at":{"world":{"geometry/nanite.resident_pages":4}}}"#,
    ).unwrap();
    records.set_layer(layer).unwrap();
    let graph = Streaming::new(6, [(1, 0), (3, 1)]).unwrap();
    let mut pool = PagePool::default();
    assert_eq!(pool.limit(read_pool_setting(&mut records), 128, &graph), 4);
    records.set_layer(Default::default()).unwrap();
    assert_eq!(pool.effective, 4, "an edit must not resize an active pool");
    assert_eq!(pool.limit(read_pool_setting(&mut records), 128, &graph), 128);
}

#[test]
fn nanite_pool_budget_protects_complete_split_dependencies() {
    let graph = Streaming::new(8, [(1, 0), (2, 0), (3, 1), (3, 2)]).unwrap();
    let mut pool = PagePool::default();
    for request in [Ok(0.0), Ok(3.0), Ok(4.5), Ok(129.0), Err("unavailable")] {
        assert_eq!(pool.limit(request, super::arena::SLOTS, &graph), 128);
        assert!(pool.fallback.is_some());
    }
    assert_eq!(pool.limit(Ok(4.0), 128, &graph), 4);
    assert_eq!(pool.json()["effective_pages"], 4);
    assert_eq!(pool.json()["requested_pages"], 4.0);
    assert!(pool.json()["fallback"].is_null());
    assert!(pool.json()["split_groups"].is_null());
    assert_eq!(pool.limit(Ok(128.0), 8, &graph), 8);
    assert_eq!(pool.limit(Ok(128.0), 128, &graph), 128);
}

#[test]
fn nanite_pool_split_residency_distinguishes_reinstallation_in_the_same_slot() {
    use crate::cluster_geometry::Residency;

    let graph = Streaming::new(4, [(1, 0)]).unwrap();
    let mut table = Residency::new(4, 2);
    let mut stats = NaniteStats { cross_page_groups: 1, ..Default::default() };
    stats.pool.splits[0] = Some(SplitSample { parent: 27, object: 9, page: 1, ..Default::default() });
    assert_eq!(stats.pool.limit(Ok(2.0), 128, &graph), 2);
    let mut step = |serial, demand: &[u32], enabled| {
        let uploads = graph.update(&mut table, demand, &[5; 4], 2);
        stats.sample_slots(enabled, serial, table.slots(), &uploads);
        stats.json()["page_pool"].clone()
    };
    let first = step(5, &[1], true);
    let split = &first["split_groups"][0];
    assert_eq!((split["parent"].as_u64(), split["object"].as_u64()), (Some(27), Some(9)));
    let pages = &split["pages"];
    assert_eq!(pages[0]["page"], 0);
    assert_eq!(pages[1]["page"], 1);
    assert_ne!(pages[0]["slot"], pages[1]["slot"]);
    for i in 0..2 { assert_eq!(pages[i]["installed_after_serial"], 5); }
    let away = step(8, &[0, 2], true);
    assert_eq!(away["after_readback_serial"], 8);
    assert_eq!(away["split_groups"][0]["pages"][0], pages[0]);
    assert!(away["split_groups"][0]["pages"][1]["slot"].is_null());
    assert!(away["split_groups"][0]["pages"][1]["installed_after_serial"].is_null());
    let back = step(11, &[1], true);
    assert_eq!(back["split_groups"][0]["pages"][1]["slot"], pages[1]["slot"]);
    assert_eq!(back["split_groups"][0]["pages"][1]["installed_after_serial"], 11);
    assert!(step(12, &[1], false)["split_groups"].is_null());
    let resumed = step(13, &[1], true);
    assert!(resumed["split_groups"][0]["pages"][1]["installed_after_serial"].is_null());
}

// Two material counts, four hybrid raster counts, one slot decode count,
// five optional kit paint diagnostics, two UV0 cutout and two tiny winner diagnostics,
// eleven camera material counters, two adaptive visibility counts,
// five static assembly counts,
// two tessellation counts, two split-group
// counts and four traversal counts. The last thirteen are end-relative.
pub(super) const FEEDBACK: usize = 42;

#[derive(Clone, Copy, Debug, Default)]
pub struct NaniteStats {
    pool: PagePool,
    pub streaming: bool,
    pub reads: crate::cluster_geometry::fine_reads::ReadStats,
    pub compressed_clusters: u32,
    pub logical_bytes: u64,
    pub encoded_bytes: u64,
    pub encoded_page_bytes: u64,
    pub hierarchy_bytes: u64,
    pub nodes: u32,
    pub depth: u32,
    pub dispatches: u32,
    pub visited: u32,
    pub candidates: u32,
    pub decoded: u32,
    pub overflow: u32,
    pub visibility_input: u32,
    pub shading_triangles: u32,
    pub tiny_triangles: u32,
    pub hardware_triangles: u32,
    pub tiny_samples: u32,
    pub hybrid_passes: u32,
    pub kit_paint_decodes: u32,
    pub kit_paint_measured: u32,
    pub kit_visible_samples: u32,
    pub kit_compute_reads: u32,
    pub kit_fragment_decodes: u32,
    pub kit_ordinary_decodes: u32,
    /// Set by start_ranges for a valid camera diagnostic dispatch, even with no winners.
    pub cutout_measured: u32,
    pub cutout_samples: u32,
    pub tiny_measured: u32,
    pub tiny_visible_samples: u32,
    pub kit_audit_measured: u32,
    pub kit_entered: u32,
    pub kit_completed: u32,
    pub kit_duplicate_entries: u32,
    pub kit_replaced_before: u32,
    pub kit_replaced_after: u32,
    pub kit_no_paint: u32,
    pub kit_compared: u32,
    pub kit_mismatches: u32,
    pub kit_wrong_owner: u32,
    pub kit_duplicate_returns: u32,
    pub tessellated_visible_samples: u32,
    pub shortened_visible_samples: u32,
    pub static_pinned_triangles: u32,
    pub static_child_triangles: u32,
    pub static_fine_triangles: u32,
    pub static_fallback_triangles: u32,
    pub static_packed_resident_triangles: u32,
    pub tessellated_patches: u32,
    pub tessellated_triangles: u32,
    pub cross_page_groups: u32,
    pub cross_page_selected: u32,
    pub cross_page_fallback: u32,
    pub fallback: Option<&'static str>,
}

impl NaniteStats {
    pub(super) fn sample_slots(&mut self, enabled: bool, serial: u64, slots: &[u32],
            uploads: &[crate::cluster_geometry::Upload]) {
        if enabled && self.cross_page_groups != 0 {
            self.pool.observe(serial, slots, uploads);
        } else {
            self.pool.after_readback = 0;
        }
    }

    pub(super) fn kit_paint_samples(&self) -> Option<serde_json::Value> {
        self.kit_paint_report(false)
    }

    pub(super) fn kit_paint_report(&self, verified_zero: bool) -> Option<serde_json::Value> {
        let material = (self.kit_audit_measured != 0 || verified_zero).then(|| serde_json::json!({
            "entered": self.kit_entered,
            "completed": self.kit_completed,
            "duplicate_entries": self.kit_duplicate_entries,
            "duplicate_returns": self.kit_duplicate_returns,
            "replaced_before_entry": self.kit_replaced_before,
            "replaced_after_entry": self.kit_replaced_after,
            "never_entered": self.kit_visible_samples.checked_sub(self.kit_entered)
                .and_then(|n| n.checked_sub(self.kit_replaced_before)),
            "no_return": self.kit_entered.checked_sub(self.kit_completed),
            "returned_without_paint": self.kit_no_paint,
            "compute_compared": self.kit_compared,
            "paint_bit_mismatches": self.kit_mismatches,
            "wrong_owner": self.kit_wrong_owner,
            "scope": "Original opaque camera shade entries and returns per pixel and winning face. Never entered includes depth occlusion and culling. Replacement is a later visibility winner. Only compute paint is compared bitwise with the ordinary expression. No final framebuffer comparison."
        }));
        (self.kit_paint_measured != 0 || material.is_some()).then(|| serde_json::json!({
            "material": material,
            "visible": self.kit_visible_samples,
            "compute_reads": self.kit_compute_reads,
            "fragment_decodes": self.kit_fragment_decodes,
            "ordinary_decodes": self.kit_ordinary_decodes,
            "scope": "Routed kit visibility before city depth, paint consumers in the opaque shader and separate unowned paint. Excludes texture and lighting evaluation."
        }))
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "page_pool": self.pool.json(),
            "streaming":self.streaming, "compressed_clusters":self.compressed_clusters,
            "fine_reads": {
                "active":self.reads.active, "fallback":self.reads.fallback,
                "directory_bytes":self.reads.directory_bytes,
                "stored_root_bytes":self.reads.stored_root_bytes, "strip_roots":self.reads.strip_roots,
                "stored_page_bytes":self.reads.stored_page_bytes,
                "strip_pages":self.reads.strip_pages, "raw_pages":self.reads.raw_pages,
                "frame_bytes_read":self.reads.frame_bytes_read,
                "verified_bytes":self.reads.verified_bytes,
                "queue_limit":self.reads.queue_limit, "retries":self.reads.retries,
                "recovered":self.reads.recovered, "degraded_pages":self.reads.degraded_pages,
                "uploaded_pages":self.reads.uploaded_pages,
                "upload_limit":self.reads.upload_limit,
                "peak_uploads_per_update":self.reads.peak_uploads_per_update,
                "depth":self.reads.depth, "peak_depth":self.reads.peak_depth,
                "misses":self.reads.misses, "waiting_frames":self.reads.waiting_frames,
                "stale":self.reads.stale, "failures":self.reads.failures,
                "completed":self.reads.completed, "max_read_us":self.reads.max_read_us,
                "max_schedule_us":self.reads.max_schedule_us,
            },
            "logical_bytes":self.logical_bytes, "encoded_bytes":self.encoded_bytes,
            "encoded_page_bytes":self.encoded_page_bytes, "hierarchy_bytes":self.hierarchy_bytes,
            "nodes":self.nodes, "depth":self.depth, "dispatches":self.dispatches,
            "visited":self.visited, "candidates":self.candidates,
            "decoded":self.decoded, "overflow":self.overflow,"fallback":self.fallback,
            "visibility_input":self.visibility_input, "shading_triangles":self.shading_triangles,
            "tiny_triangles":self.tiny_triangles, "hardware_triangles":self.hardware_triangles,
            "tiny_samples":self.tiny_samples, "hybrid_passes": self.hybrid_passes,
            "kit_paint_decodes":self.kit_paint_decodes,
            "kit_paint_samples":self.kit_paint_samples(),
            "cutout_visible_samples":(self.cutout_measured != 0).then_some(self.cutout_samples),
            "tiny_visible_samples":(self.tiny_measured != 0).then_some(self.tiny_visible_samples),
            "tessellated_visible_samples":(self.cutout_measured != 0).then_some(self.tessellated_visible_samples),
            "shortened_visible_samples":(self.cutout_measured != 0).then_some(self.shortened_visible_samples),
            "tessellated_patches":self.tessellated_patches,
            "tessellated_triangles":self.tessellated_triangles,
            "cross_page_groups":self.cross_page_groups,
            "cross_page_selected":self.cross_page_selected,
            "cross_page_fallback":self.cross_page_fallback,
        })
    }

    pub(super) fn read(&mut self, counts: &[u32]) {
        [self.visibility_input, self.shading_triangles,
            self.tiny_triangles, self.hardware_triangles, self.tiny_samples, self.hybrid_passes,
            self.kit_paint_decodes, self.kit_paint_measured, self.kit_visible_samples,
            self.kit_compute_reads, self.kit_fragment_decodes, self.kit_ordinary_decodes,
            self.cutout_measured, self.cutout_samples, self.tiny_measured, self.tiny_visible_samples,
            self.kit_audit_measured, self.kit_entered, self.kit_completed, self.kit_duplicate_entries,
            self.kit_replaced_before, self.kit_replaced_after, self.kit_no_paint,
            self.kit_compared, self.kit_mismatches, self.kit_wrong_owner, self.kit_duplicate_returns,
            self.tessellated_visible_samples, self.shortened_visible_samples,
            self.static_pinned_triangles, self.static_child_triangles, self.static_fine_triangles,
            self.static_fallback_triangles, self.static_packed_resident_triangles,
            self.tessellated_patches, self.tessellated_triangles,
            self.cross_page_selected, self.cross_page_fallback,
            self.visited, self.candidates, self.decoded, self.overflow] =
            counts.try_into().expect("fixed traversal counters");
    }
}

pub(super) struct Prepared {
    pub streaming: Option<Streaming>,
    pub reads: Option<crate::cluster_geometry::fine_reads::Reader>,
    pub hierarchy: Option<Forest>,
    pub stats: NaniteStats,
}

impl Prepared {
    /// The allocation is fixed at renderer creation. Both interactive and
    /// capture cameras use the same startup layer, never a per-frame override.
    pub(super) fn page_slots(&mut self, capacity: usize, budget: usize) -> usize {
        let Some(graph) = &self.streaming else { return capacity };
        let request = read_pool_setting(&mut eo_data::material_live::store());
        let slots = self.stats.pool.limit(request, capacity, graph);
        if let Some(reason) = self.stats.pool.fallback {
            eprintln!("startup: {POOL_SETTING} {:?} refused ({reason}), keeping {slots} slots", self.stats.pool.requested);
        }
        if slots != capacity && let Some(reader) = &mut self.reads {
            self.stats.reads = reader.configure(slots, budget);
        }
        slots
    }

    pub(super) fn new(mesh: &mut Cooked, limits: &wgpu::Limits, reserved_words: usize, capacity: usize, budget: usize) -> Self {
        let mut out = Self {
            streaming: None,
            reads: None,
            hierarchy: None,
            stats: NaniteStats::default(),
        };
        if !mesh.page_report.applied || !mesh.shared {
            out.stats.reads.fallback = Some(mesh.page_report.fallback.unwrap_or("static pages inactive"));
            return out;
        }
        if let Some(cache) = mesh.runtime.take() {
            out.streaming = Some(cache.streaming);
            out.reads = Some(cache.reader.into_inner().expect("fresh camera cache"));
            out.stats.streaming = true;
            out.stats.compressed_clusters = cache.compressed;
            out.stats.logical_bytes = cache.logical_bytes;
            out.stats.encoded_page_bytes = cache.encoded_page_bytes;
        } else {
            let deps = mesh
                .clusters
                .iter()
                .filter(|c| c.parent != 0 && c.page != MISSING)
                .map(|c| (c.page, mesh.clusters[c.parent as usize - 1].page));
            out.streaming = Streaming::new(mesh.pages.len(), deps);
            if out.streaming.is_none() {
                out.stats.fallback = Some("invalid page dependencies");
                out.stats.reads.fallback = out.stats.fallback;
                return out;
            }
            out.stats.streaming = true;
            out.stats.logical_bytes = 4 * mesh.coarse_indices.len() as u64
                + mesh.pages.iter().map(|p| 4 * p.len() as u64).sum::<u64>();
            if let Some(mut packed) = packed_pages::Payload::compress(mesh) {
                if let Some(streaming) = packed.compact(capacity) {
                    out.streaming = Some(streaming);
                }
                out.reads = crate::cluster_geometry::fine_reads::Reader::start(
                    std::mem::take(&mut mesh.fine_index), &mesh.clusters, &packed.clusters,
                    &packed.pages, capacity, budget,
                );
                out.stats.compressed_clusters = packed.encoded;
                mesh.clusters = packed.clusters;
                mesh.coarse_indices = packed.pinned;
                mesh.pages = packed.pages;
            } else {
                out.stats.fallback = Some("uncompressed page layout");
            }
            out.stats.encoded_page_bytes = mesh.pages.iter().map(|p| 4 * p.len() as u64).sum();
        }
        if let Some(reader) = &mut out.reads {
            out.stats.reads = reader.configure(capacity,budget);
        } else {
            out.stats.reads.fallback = Some(if mesh.pages.is_empty() {
                "pinned geometry only"
            } else if mesh.cache_id.is_none() {
                "cache disabled or unavailable"
            } else {
                "in-memory fallback"
            });
        }
        for (id, c) in mesh.clusters.iter().enumerate() {
            if c.children == 0 || c.fine_first & (1 << 30) == 0 { continue; }
            if let Some(sample) = out.stats.pool.splits.get_mut(out.stats.cross_page_groups as usize) {
                *sample = Some(SplitSample {
                    parent: id as u32,
                    object: c.object_id,
                    page: c.page,
                    ..Default::default()
                });
            }
            out.stats.cross_page_groups += 1;
        }
        out.stats.encoded_bytes =
            4 * mesh.coarse_indices.len() as u64 + out.stats.encoded_page_bytes;
        if mesh.page_report.nanite_lod {
            let forest = Forest::build(&mesh.clusters, mesh.coarse_indices.len());
            match forest {
                Ok(f)
                    if limits.max_storage_buffers_per_shader_stage >= 10
                        && (mesh.coarse_indices.len() + reserved_words + f.words.len()) as u64
                            * 4
                            <= limits
                                .max_storage_buffer_binding_size
                                .min(limits.max_buffer_size) =>
                {
                    out.stats.hierarchy_bytes = f.words.len() as u64 * 4;
                    out.stats.nodes = f.nodes;
                    out.stats.depth = f.depth;
                    out.stats.dispatches = f.passes();
                    mesh.coarse_indices.extend_from_slice(&f.words);
                    out.hierarchy = Some(f);
                }
                Ok(_) => out.stats.fallback = Some("hierarchy exceeds adapter limits"),
                Err(reason) => out.stats.fallback = Some(reason),
            }
        }
        out
    }
}

pub(super) struct Forest {
    words: Vec<u32>,
    root_word: u32,
    roots: u32,
    nodes: u32,
    depth: u32,
}

// Rounding down at a split threshold could reject a child while the
// full-precision parent chooses refinement. The exact test follows on GPU.
fn conservative_half(error: f32) -> f32 {
    let half = f16::from_f32(error);
    if half.to_f32() < error {
        f16::from_bits(half.to_bits() + 1).to_f32()
    } else {
        half.to_f32()
    }
}

impl Forest {
    fn build(clusters: &[Cluster], base: usize) -> Result<Self, &'static str> {
        let mut objects = BTreeMap::<u32, Vec<bvh::Leaf>>::new();
        let mut heights = vec![0; clusters.len()];
        for (id, c) in clusters.iter().enumerate() {
            let (sphere, max_parent_error, range_key) = if c.parent == 0 {
                (c, f32::INFINITY, 0)
            } else {
                let parent = c.parent as usize - 1;
                let p = &clusters[parent];
                heights[parent] = heights[parent].max(heights[id] + 1);
                (
                    p,
                    conservative_half(p.error_m),
                    streaming::range_key(p.page).ok_or("page index outside hierarchy range")?,
                )
            };
            // One Earth cluster per leaf. Root and child fallback cuts are
            // independently drawable, so min error is zero even at a hole.
            let lo = glam::Vec3::from(sphere.min);
            let hi = glam::Vec3::from(sphere.max);
            objects.entry(c.object_id).or_default().push(bvh::Leaf {
                min: c.min,
                max: c.max,
                lod_bounds: ((hi + lo) * 0.5)
                    .extend((hi - lo).length() * 0.5)
                    .to_array(),
                min_error: 0.,
                max_parent_error,
                child_ref: id as u32,
                count: 1,
                range_key,
                mip: heights[id],
            });
        }
        let mut words = vec![0u32; objects.len() * 2];
        let mut depth = 0;
        let mut nodes = 0;
        for (i, (object, leaves)) in objects.iter().enumerate() {
            let h = bvh::build(leaves)?;
            if h.leaf_slots.contains(&MISSING) {
                return Err("unassigned hierarchy leaf");
            }
            depth = depth.max(h.depth);
            nodes += (h.words.len() / bvh::NODE_WORDS) as u32;
            words[i * 2] = *object;
            words[i * 2 + 1] =
                u32::try_from(base + words.len()).map_err(|_| "hierarchy offset overflow")?;
            words.extend_from_slice(&h.words);
        }
        if depth == 0 || depth > 32 || nodes < objects.len() as u32 {
            return Err("unsupported hierarchy depth");
        }
        Ok(Self {
            words,
            root_word: base as u32,
            roots: objects.len() as u32,
            nodes,
            depth,
        })
    }

    // Aim for at most 256 workgroups before the mandatory one-level
    // expansion. This is a scheduling target, never a candidate limit.
    const BUDGET: u32 = 256;

    fn passes(&self) -> u32 {
        let min_depth = if self.nodes <= Self::BUDGET {
            3
        } else if self.nodes <= Self::BUDGET * 4 {
            2
        } else {
            1
        };
        self.depth.div_ceil(min_depth)
    }
}

pub(super) struct Traversal {
    init: wgpu::ComputePipeline,
    init_group: wgpu::BindGroup,
    seed: wgpu::ComputePipeline,
    reset: wgpu::ComputePipeline,
    walk: wgpu::ComputePipeline,
    seed_group: wgpu::BindGroup,
    reset_groups: [wgpu::BindGroup; 2],
    walk_groups: [wgpu::BindGroup; 2],
    nodes: [Buffer; 2],
    pub candidates: Buffer,
    seed_groups: u32,
    passes: u32,
}

impl Traversal {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        d: &wgpu::Device,
        module: &wgpu::ShaderModule,
        f: &Forest,
        static_count: u32,
        kit: u32,
        buffers: &[&Buffer],
        packets: &Buffer,
    ) -> Self {
        let create = |label, size| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                mapped_at_creation: false,
                usage: Usage::STORAGE
                    | Usage::INDIRECT
                    | if cfg!(test) {
                        Usage::COPY_SRC
                    } else {
                        Usage::empty()
                    },
            })
        };
        // A node is reachable by one path, a cluster by one leaf. Size for
        // the entire forest so an all-visible camera cannot truncate a cut.
        let nodes: [Buffer; 2] =
            std::array::from_fn(|_| create("Nanite node queue", 32 + 8 * u64::from(f.nodes)));
        // Static and streamed IDs belong to disjoint ranges. Keep room for
        // every slot even though only routed, occupied slots enter the queue.
        let candidates = create("Nanite candidates", 16 + 4 * u64::from(static_count + kit));
        let info = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite hierarchy config"),
            contents: bytemuck::cast_slice(&[f.roots, f.root_word, Forest::BUDGET, kit]),
            usage: Usage::UNIFORM,
        });
        let make = |entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let init = make("init_frontiers");
        let seed = make("seed_frontier");
        let reset = make("reset_frontier");
        let walk = make("walk_frontier");
        let group = |p: &wgpu::ComputePipeline, bindings: &[(u32, &Buffer)]| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|(binding, b)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: b.as_entire_binding(),
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Nanite hierarchy"),
                layout: &p.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let init_group = group(
            &init,
            &[(13, &nodes[0]), (14, &candidates), (18, &nodes[1])],
        );
        let seed_group = group(
            &seed,
            &[
                (0, buffers[0]),
                (1, buffers[1]),
                (2, buffers[2]),
                (4, buffers[4]),
                (7, buffers[7]),
                (9, packets),
                (13, &nodes[0]),
                (14, &candidates),
                (16, &info),
            ],
        );
        let reset_groups = std::array::from_fn(|i| group(&reset, &[(13, &nodes[1 - i])]));
        let walk_groups = std::array::from_fn(|i| {
            group(
                &walk,
                &[
                    (0, buffers[0]),
                    (1, buffers[1]),
                    (2, buffers[2]),
                    (5, buffers[5]),
                    (7, buffers[7]),
                    (9, packets),
                    (12, &nodes[i]),
                    (13, &nodes[1 - i]),
                    (14, &candidates),
                    (16, &info),
                ],
            )
        });
        Self {
            init,
            init_group,
            seed,
            reset,
            walk,
            seed_group,
            reset_groups,
            walk_groups,
            nodes,
            candidates,
            seed_groups: f.roots.max(kit).div_ceil(64),
            passes: f.passes(),
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        self.nodes[0].size() * 2 + self.candidates.size() + 16
    }

    pub(super) fn encode(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.init);
        pass.set_bind_group(0, &self.init_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.seed);
        pass.set_bind_group(0, &self.seed_group, &[]);
        pass.dispatch_workgroups(self.seed_groups, 1, 1);
        for level in 0..self.passes {
            let i = (level & 1) as usize;
            if level != 0 {
                pass.set_pipeline(&self.reset);
                pass.set_bind_group(0, &self.reset_groups[i], &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            pass.set_pipeline(&self.walk);
            pass.set_bind_group(0, &self.walk_groups[i], &[]);
            pass.dispatch_workgroups_indirect(&self.nodes[i], 0);
        }
    }
}
