//! A completed map can belong to an older camera or a retired city view.
//! Keep its identity with the staging copy, independent of page ownership.
use super::ClusterStats;
use serde_json::{Value, json};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct PresentedFrame {
    pub frame: u64,
    /// Live scene launch time (ns since epoch) and edit version, when available.
    pub revision: Option<(u128, u64)>,
}

impl PresentedFrame {
    fn follows(self, previous: Self) -> bool {
        self.frame > previous.frame
            && match (self.revision, previous.revision) {
                (Some((launch, version)), Some((old_launch, old_version))) => {
                    launch == old_launch && version >= old_version
                }
                (None, None) => true,
                _ => false,
            }
    }

    fn revision_string(self) -> Option<String> {
        self.revision.map(|(launch, version)| format!("{launch:x}-{version}"))
    }
}

/// Snapshot the page supplier before the draw. Reading current residency at
/// consumption would credit uploads scheduled in response to this very draw.
#[derive(Clone, Copy, Debug)]
pub(super) struct PageOrigin {
    supplier: &'static str,
    uploads: Option<u64>,
}

impl PageOrigin {
    pub(super) fn new(n: &super::NaniteStats) -> Self {
        let reads = &n.reads;
        let supplier = if reads.active && reads.directory_bytes != 0 {
            "physical_cache"
        } else if reads.active {
            "repacked_cache"
        } else if reads.directory_bytes != 0 {
            "unavailable"
        } else {
            "memory"
        };
        Self { supplier, uploads: reads.active.then_some(reads.uploaded_pages) }
    }

    fn report(self, n: &super::NaniteStats) -> Value {
        json!({
            "supplier":self.supplier, "verified_uploads_before_draw":self.uploads,
            "pinned_triangles":n.static_pinned_triangles,
            "resident_child_triangles":n.static_child_triangles,
            "resident_leaf_detail_triangles":n.static_fine_triangles,
            "miss_fallback_triangles":n.static_fallback_triangles,
            "packed_resident_triangles":n.static_packed_resident_triangles,
            "scope":"Static camera index assembly before visibility. Pinned, child and leaf detail are disjoint. Miss fallback and packed resident counts are subsets."
        })
    }
}

/// Keep producer flags with the copy through capture recovery. The shading
/// flag records an encoded dispatch. The GPU's issued-list guard can still
/// retain the assembled draw, and later surfaces can occlude emitted faces.
#[derive(Debug, Copy, Clone, Default)]
pub(super) struct Source {
    pub(super) frame: Option<PresentedFrame>,
    pub(super) shading_active: bool,
    pub(super) city_bins: Option<crate::city_bins::CameraDraw>,
    pub(super) traversal: bool,
    pub(super) packed: bool,
    pub(super) pages: Option<PageOrigin>,
}

#[derive(Debug, Copy, Clone)]
struct Sample {
    serial: u64,
    slot: usize,
    origin: Source,
}

#[derive(Debug, Default, Copy, Clone)]
pub(super) struct Feedback {
    counters: bool,
    pub(super) submitted: Source,
    skipped: bool,
    // A presentation clock change retires evidence only, never GPU demand.
    after: u64,
    sample: Option<Sample>,
    pub(super) winners: Option<[u32; super::raster::shading::comparison::WORDS]>,
}

impl super::NaniteStats {
    // Only a kit entry writes the kit marker. An extended diagnostic can
    // separately prove zero kit calls when every surviving kit stamp is
    // behind later depth and another opaque owner actually returned.
    // Call only with the comparison from this same, current mapped draw.
    pub(crate) fn zero_kit_report(&self, w: &[u32]) -> Option<Value> {
        if w.len() < 96 || self.cutout_measured != 1 || self.kit_audit_measured != 0
            || self.kit_compute_reads != 0 || self.kit_fragment_decodes != 0
            || self.kit_entered != 0 || self.kit_completed != 0 || self.kit_wrong_owner != 0
            || self.kit_duplicate_entries != 0 || self.kit_duplicate_returns != 0
            || self.kit_replaced_after != 0 || self.kit_no_paint != 0
            || self.kit_compared != 0 || self.kit_mismatches != 0
            || w[64] != 1 || w[2] != 0 || w[3] == 0 || w[3] != w[4]
            || w[3] > w[0].checked_mul(w[1])? || w[5..13] != [0; 8]
            || w[19..24] != [0; 5] || w[68] != 0 || w[70] != 0
            || w[69].checked_add(self.kit_replaced_before)? != self.kit_visible_samples
            || w[72] > 1 || (w[72] == 1 && (w[73..76] != [0; 3] || w[79..82] != [0; 3]))
        {
            return None;
        }
        let sum = |counts: &[u32]| counts.iter().try_fold(0u32, |a, &b| a.checked_add(b));
        if sum(&w[13..19])? != w[3] { return None; }
        let mut any_return = false;
        for (start, depth, bin) in [(32, 16, 82), (48, 13, 88)] {
            let path = &w[start..start+16];
            let completed = sum(&path[11..14])?;
            if path[3..5] != [0; 2] || path[7] != 0 || path[14..16] != [0; 2]
                || path[1] != path[2] || path[2] != completed.checked_add(path[6])?
                || path[0] != sum(&path[8..11])?.checked_add(path[5])?.checked_add(path[6])?
                || (0..3).any(|i| path[11+i] > path[8+i] || path[8+i] > w[depth+i])
                || (w[72] == 1 && (0..3).any(|i| w[bin+3+i] != path[11+i]
                    || w[bin+3+i] > w[bin+i] || w[bin+i] > path[8+i]))
            {
                return None;
            }
            any_return |= completed != 0;
        }
        if !any_return { return None; }
        for i in 0..3 {
            if w[40+i].checked_add(w[56+i])?.checked_add(w[65+i])?.checked_add(w[68+i])?
                != w[13+i].checked_add(w[16+i])? { return None; }
        }
        let mut report = self.kit_paint_report(true)?;
        report["material"]["zero_from_non_kit"] = Value::Bool(true);
        Some(report)
    }
}

// One invalid mapping elected by the GPU, independent of any disagreement
// with the full hardware replay. The depth delta compares raw nonnegative
// reversed-depth words. It cannot identify a late occluder or a depth tie.
fn invalid_bin_witness(w: &[u32], size: u32) -> Option<Value> {
    if w[73] == 0 || w[109] >= size || w[110] == 0 {
        return None;
    }
    let reason = match w[108] {
        1 => "face_address_out_of_range",
        2 => "missing_live_visibility",
        3 => "object_mismatch",
        4 => "key_mismatch",
        5 => "object_and_key_mismatch",
        _ => return None,
    };
    let key = (w[108] != 1).then_some(w[115]);
    let live = w[116] != 0;
    let depth = live.then(|| match w[120].cmp(&w[117]) {
        std::cmp::Ordering::Equal => "equal",
        std::cmp::Ordering::Greater => "nearer",
        std::cmp::Ordering::Less => "behind",
    });
    Some(json!({
        "reason":reason, "xy":[w[109]%w[0], w[109]/w[0]],
        "bin_object":w[110]-1, "compact_triangle":w[111],
        "first_word":w[112], "face_words_start":w[113], "face_words_end_exclusive":w[114],
        "bin_key":key, "bin_record":(key.is_some() && w[124] != u32::MAX).then(|| json!({
            "object":w[124], "material":w[125], "cluster":w[126],
            "first_triangle":w[127] & 0x7fff_ffff, "hardware_only":w[127] >> 31 != 0,
        })),
        "live_key":w[116], "live_depth_bits":w[117],
        "reference_key":w[118], "reference_depth_bits":w[119],
        "city_depth_bits":w[120], "city_relative_to_live":depth,
        "city_minus_live_depth_bits":live.then(|| i64::from(w[120])-i64::from(w[117])),
        "live_object":live.then_some(w[121]), "live_material":live.then_some(w[122]),
        "stamp":w[123],
    }))
}

// Never infer equality from missing readback, an overflowed list, or an
// empty viewport. Show an exact pixel witness even when all RGB is equal.
fn comparison(words: Option<[u32; super::raster::shading::comparison::WORDS]>) -> Option<Value> {
    let w = words?;
    let size = w[0].checked_mul(w[1])?;
    if size == 0 { return None; }
    let depth = |at:usize| json!({"equal":w[at],"nearer":w[at+1],"behind":w[at+2]});
    let path = |i: usize| json!({
        "visible":w[i], "entered":w[i+1], "completed":w[i+2],
        "duplicate_entries":w[i+3], "duplicate_returns":w[i+4],
        "replaced_before_entry":w[i+5], "replaced_after_entry":w[i+6],
        "wrong_owner":w[i+7], "stamped":depth(i+8), "returned":depth(i+11),
        "stamp_mismatch":w[i+14], "incomplete":w[i+15],
    });
    let non_kit = (w[64] == 1).then(|| json!({
        "retained_hardware":path(32), "tiny":path(48),
        "unstamped":depth(65), "kit_stamped":depth(68), "unstamped_tiny":w[71],
        "scope":"Original opaque shade calls across camera lists. Final stamp bins use post-city depth. Masks and untracked variants receive no return credit. Tiny samples count coverage attempts before depth. No complete compute material or final RGB claim."
    }));
    let owners = (w[72] == 1 && w[64] == 1).then(|| {
        let group = |i: usize| json!({"selected":depth(i),"returned":depth(i+3)});
        json!({
            "kit":group(76), "retained_hardware":group(82), "tiny":group(88),
            "invalid":w[73], "invalid_witness":invalid_bin_witness(&w, size),
            "unstamped":w[74], "unowned_entries":w[75],
            "masked":w[94], "masked_selected":w[95],
            "scope":"Current opaque bin face IDs joined to original material returns. Depth includes later city receivers. Cutouts are excluded. No final RGB claim."
        })
    });
    let factors = (w[96] == 1 && w[64] == 1).then(|| json!({
        "returned":depth(97), "bin_selected":(w[72] == 1).then(|| depth(100)),
        "normal_bit_mismatches":w[103], "invalid":w[104], "tiny":depth(105),
        "scope":"Original returned flat model base surfaces from compute after exact material and normal matching. Tiny and selected bins are subsets. World-space detail and lighting remain in the camera shader."
    }));
    let maps = (w[128] == 1 && w[64] == 1).then(|| json!({
        "evaluated":w[129], "returned":depth(130),
        "bin_selected":(w[72] == 1).then(|| depth(133)),
        "fragment_fallback":w[136], "tiny_fallback":w[137],
        "input_bit_mismatches":w[138], "invalid":w[139],
        "scope":"Resident opaque model UV0 map sets. Evaluated counts compute work over both culls. Returned counts exact-input final camera receipts. Fallback includes address misses and altered gradients. No final RGB claim."
    }));
    let witness = (w[12] != 0 && w[24] < size).then(|| json!({
        "xy":[w[24]%w[0],w[24]/w[0]], "key":[w[25],w[26]],
        "depth_bits":[w[27],w[28]], "material":[w[29],w[30]], "city_depth_bits":w[31]
    }));
    Some(json!({
        "extent":[w[0],w[1]], "issued_overflow":w[2]!=0, "hybrid_covered":w[3],
        "reference_covered":w[4], "missing":w[5], "unexpected":w[6], "invalid":w[7],
        "face_mismatches":w[8], "depth_bit_mismatches":w[9], "object_mismatches":w[10],
        "material_mismatches":w[11], "different_pixels":w[12], "witness":witness,
        "tiny":depth(13), "retained_hardware":depth(16), "kit_completed":depth(19),
        "kit_stamp_mismatch":w[22], "kit_incomplete_at_equal_depth":w[23],
        "non_kit_material":non_kit, "bin_owners":owners, "model_factors":factors, "resident_uv0":maps,
        "scope":"Last visibility list against original hardware commands. Depth bins compare post-city depth to bit-identical winners. Equal depth admits ties. Kit completions require a matching shader stamp. No final RGB claim."
    }))
}

fn unculled(words: Option<[u32; super::raster::shading::comparison::WORDS]>) -> Option<Value> {
    use super::raster::shading::comparison::ORIGINAL;
    let all = words?;
    let w = &all[ORIGINAL..];
    let size = w[0].checked_mul(w[1])?;
    if size == 0 || w[..2] != all[..2] { return None; }
    let witness = w[25].checked_sub(1).filter(|&i| i < size).map(|at| json!({
        "xy":[at%w[0],at/w[0]],
        "live_owner":(w[26] != u32::MAX).then_some(w[26]),
        "reference_owner":(w[27] != u32::MAX).then_some(w[27]),
        "depth_bits":[w[28],w[29]],"city_depth_bits":w[30],
    }));
    Some(json!({
        "extent":[w[0],w[1]],"registered":w[2],"lod_selected":w[3],
        "selected_ranges":w[4],"unsupported_ranges":w[5],"invalid":w[6],
        "issued_overflow":all[2]!=0,
        "raw":{
            "live_pixels":w[7],"reference_pixels":w[8],"same_owner_depth":w[9],
            "different_pixels":w[18],"live_owners":w[34],"reference_owners":w[35],
            "live_only":w[36],"reference_only":w[37],
        },
        "camera":{
            "same_at_depth":w[14],"live_behind":w[10],"reference_behind":w[11],
            "live_in_front":w[12],"reference_in_front":w[13],
            "different_behind":w[15],"different_at_or_in_front":w[38],
            "different_depth_or_missing":w[16],"equal_depth_different_owner":w[17],
            "missing_in_front":w[31],"missing_at_tied_depth":w[32],"unexpected":w[33],
            "live_owners":w[19],"reference_owners":w[20],"live_only":w[21],"reference_only":w[22],
            "live_only_example":w[23].checked_sub(1),"reference_only_example":w[24].checked_sub(1),
        },
        "witness":witness,
        "scope":"Registered Nanite visibility slots at the same group LOD and page residency, without spatial culling. Camera owner sets include reversed-depth ties with ordinary geometry. Unregistered and unsupported draws are outside the comparison.",
    }))
}

impl Feedback {
    pub(super) fn new(counters: bool) -> Self {
        Self { counters, ..Default::default() }
    }
}

// The static row table and sampled cluster pairs share one diagnostic
// copy. A short map is an ordinary demand readback, never a row of zeros.
fn cutout_owners(
    words: &[u32], start: usize, ids: &[u32], expected: u32,
) -> Option<Vec<[u32; 2]>> {
    let counts = words.get(start..)?;
    if ids.is_empty() || ids.len() != counts.len()
        || counts.iter().try_fold(0u32, |sum, &n| sum.checked_add(n))? != expected
    {
        return None;
    }
    Some(ids.iter().zip(counts).map(|(&id, &n)| [id, n]).collect())
}

/// Optional scene-row counts from one completed camera visibility pass.
/// These are winners before ordinary depth, not final color ownership.
pub struct CameraSamples {
    pub(super) serial: u64,
    pub(super) cutouts: Option<Vec<[u32; 2]>>,
    patches: Option<Vec<[u32; 3]>>,
}

impl CameraSamples {
    pub fn attach(self, cluster: &mut Value) {
        if cluster["submitted_serial"] != self.serial || cluster["consumed_serial"] != self.serial
            || cluster["nanite_pages"]["runtime"]["feedback"]["source_serial"] != self.serial {
            return;
        }
        let runtime = &mut cluster["nanite_pages"]["runtime"];
        if let Some(rows) = self.cutouts {
            runtime["cutout_samples_by_scene_row"] = json!(rows);
        }
        if let Some(rows) = self.patches {
            runtime["tessellated_samples_by_scene_row"] = json!(rows);
        }
    }
}

fn patch_owners(counts: &[u32], ids: &[[u32; 2]], expected: u32) -> Option<Vec<[u32; 3]>> {
    if ids.is_empty() || counts.len() != ids.len()
        || counts.iter().try_fold(0u32, |sum, &n| sum.checked_add(n))? != expected {
        return None;
    }
    Some(ids.iter().zip(counts).map(|(&[row, material], &n)| [row, material, n]).collect())
}

impl super::ClusterDraw {
    /// Both live inspection and fixed captures read this table from the
    /// same counter copy. A short demand copy carries no row attribution.
    pub(super) fn camera_materials(
        &self, serial: u64, words: &[u32], samples: usize, n: &super::NaniteStats,
    ) -> Option<CameraSamples> {
        if self.counter_words != super::traversal::FEEDBACK || n.cutout_measured == 0
            || n.overflow != 0 || words.len() as u64 != self.feedback.size() / 4
        {
            return None;
        }
        let camera = self.raster.as_ref()?.dynamic()?;
        let first = super::HEADER_WORDS + self.page_count + self.counter_words + 2 * samples;
        let masks = first + camera.patch_rows.len();
        let cutouts = cutout_owners(words, masks, &camera.cutout_rows, n.cutout_samples);
        let patches = if self.adaptive_charts {
            patch_owners(words.get(first..masks)?, &camera.patch_rows, n.tessellated_visible_samples)
        } else { None };
        Some(CameraSamples { serial, cutouts, patches })
    }

    /// Observe only the presented camera counters already mapped. Keep
    /// the slot mapped for the next update, which still owns page demand.
    pub fn observe_nanite(&self, frame: PresentedFrame) -> Option<Value> {
        use super::{HEADER_WORDS, READY, traversal::FEEDBACK};
        use std::sync::atomic::Ordering;

        let (serial, consumed, retired, slot, source, n, winners, materials) = {
            let stream = self.stream.lock().unwrap();
            if stream.parked || self.counter_words != FEEDBACK {
                return None;
            }
            let serial = stream.stats.pending_observation(frame)?;
            let (slot, r) = stream.reads.iter().enumerate().find(|(_, r)| {
                r.serial == serial && r.origin.frame == Some(frame)
                    && r.state.load(Ordering::Acquire) == READY
            })?;
            // Get the same aligned view as consume_ready. The counter block
            // itself can start on an odd word after the page priorities.
            let view = r.buf.slice(..r.bytes).get_mapped_range().ok()?;
            let start = (HEADER_WORDS + self.page_count) * 4;
            let bytes = view.get(start..start + FEEDBACK * 4)?;
            let mut counts = [0u32; FEEDBACK];
            bytemuck::cast_slice_mut(&mut counts).copy_from_slice(bytes);
            let mut n = super::NaniteStats::default();
            n.read(&counts);
            let (words, winners) = self.split_comparison(bytemuck::cast_slice(&view));
            let full_copy = (self.feedback.size() + self.camera_bytes()) / 4;
            let materials = if r.origin.shading_active && words.len() as u64 == full_copy {
                let end = (self.feedback.size() / 4) as usize;
                self.camera_materials(serial, words.get(..end)?, stream.samples.len(), &n)
            } else { None };
            (serial, stream.stats.consumed_serial, stream.stats.retired_through, slot, r.origin, n, winners, materials)
        };
        let adaptive_winners = self.adaptive_charts && source.shading_active && n.cutout_measured != 0;
        Some(json!({
            "observed_serial": serial,
            "observed_slot": slot,
            "observed_frame": frame.frame,
            "observed_revision": frame.revision_string(),
            "consumed_serial": consumed,
            "retired_through": retired,
            "source_shading_active": source.shading_active,
            "city_bins": source.city_bins.map(crate::city_bins::CameraDraw::report),
            "winner_comparison": source.shading_active.then(|| comparison(winners)).flatten(),
            "unculled_reference": source.shading_active.then(|| unculled(winners)).flatten(),
            "visibility_input": source.shading_active.then_some(n.visibility_input),
            "shading_triangles": source.shading_active.then_some(n.shading_triangles),
            "tiny_triangles": source.shading_active.then_some(n.tiny_triangles),
            "hardware_triangles": source.shading_active.then_some(n.hardware_triangles),
            "tiny_samples": source.shading_active.then_some(n.tiny_samples),
            "tiny_visible_samples": (source.shading_active && n.tiny_measured != 0).then_some(n.tiny_visible_samples),
            "hybrid_passes": source.shading_active.then_some(n.hybrid_passes),
            "kit_paint_decodes": source.shading_active.then_some(n.kit_paint_decodes),
            "kit_paint_samples": source.shading_active.then(|| {
                winners.as_ref().and_then(|w| n.zero_kit_report(w)).or_else(|| n.kit_paint_samples())
            }).flatten(),
            "cutout_visible_samples": (source.shading_active && n.cutout_measured != 0).then_some(n.cutout_samples),
            "cutout_samples_by_scene_row": materials.as_ref().and_then(|rows| rows.cutouts.as_ref()),
            "tessellated_samples_by_scene_row": materials.as_ref().and_then(|rows| rows.patches.as_ref()),
            "tessellated_visible_samples": adaptive_winners.then_some(n.tessellated_visible_samples),
            "shortened_visible_samples": adaptive_winners.then_some(n.shortened_visible_samples),
            "tessellated_patches": self.adaptive_charts.then_some(n.tessellated_patches),
            "tessellated_triangles": self.adaptive_charts.then_some(n.tessellated_triangles),
            "visited": source.traversal.then_some(n.visited),
            "candidates": source.traversal.then_some(n.candidates),
            "overflow": source.traversal.then_some(n.overflow),
            "decoded": source.packed.then_some(n.decoded),
            "static_assembly": source.pages.map(|pages| pages.report(&n)),
            "cross_page_selected": source.packed.then_some(n.cross_page_selected),
            "cross_page_fallback": source.packed.then_some(n.cross_page_fallback),
        }))
    }
}

impl ClusterStats {
    fn pending_observation(&self, frame: PresentedFrame) -> Option<u64> {
        let f = &self.feedback;
        let serial = self.submitted_serial;
        (f.counters && !f.skipped && f.submitted.frame == Some(frame)
            && serial > self.consumed_serial && serial > self.retired_through
            && serial > f.after).then_some(serial)
    }

    pub(super) fn retire_feedback(&mut self) {
        self.retired_through = self.submitted_serial;
        self.feedback = Feedback {
            counters: self.feedback.counters,
            after: self.submitted_serial,
            ..Default::default()
        };
    }

    pub(super) fn submit_feedback(&mut self, origin: Source, skipped: bool) {
        let f = &mut self.feedback;
        let continuous = match (origin.frame, f.submitted.frame) {
            (Some(now), Some(old)) => now.follows(old),
            (None, None) => true,
            _ => false,
        };
        if !continuous {
            f.after = self.submitted_serial;
            f.sample = None;
        }
        self.submitted_serial += 1;
        self.missed_copies += u64::from(skipped);
        f.submitted = origin;
        f.skipped = skipped;
    }

    /// Called only after the range mapped successfully. A retired slot still
    /// drains the ring but must not publish a sample or update residency.
    pub(super) fn accept_feedback(
        &mut self,
        serial: u64,
        slot: usize,
        origin: Source,
    ) -> bool {
        if serial <= self.consumed_serial {
            return false;
        }
        self.consumed_serial = serial;
        if serial <= self.retired_through {
            return false;
        }
        if self.feedback.counters && serial > self.feedback.after {
            self.feedback.sample = Some(Sample { serial, slot, origin });
        }
        true
    }

    pub(super) fn accepted_camera_route(&self, serial: u64) -> Option<Source> {
        self.feedback.sample.filter(|s| s.serial == serial).map(|s| s.origin)
    }

    /// Counter storage is shared. Only expose a number for a mapped source
    /// whose producer ran. Dispatches describe the static forest.
    pub fn nanite_runtime(&self) -> Value {
        let mut runtime = self.nanite.json();
        runtime["graph_partition"] = self.graph.json(self.page_report);
        let f = &self.feedback;
        let sample = f.sample;
        let source = sample.and_then(|s| s.origin.frame);
        let age = source.zip(f.submitted.frame).and_then(|(old, now)| now.frame.checked_sub(old.frame));
        // If a capture recovered the missing serial it is a valid observation.
        // Otherwise retain the older identity but suppress its values for a gap.
        let skipped = f.skipped && sample.is_none_or(|s| s.serial != self.submitted_serial);
        let measured = sample.filter(|_| !skipped).map(|s| s.origin).unwrap_or_default();
        if measured.shading_active && self.consumed_serial == self.submitted_serial
            && sample.is_some_and(|s| s.serial == self.submitted_serial)
            && let Some(zero) = f.winners.as_ref().and_then(|w| self.nanite.zero_kit_report(w))
        {
            runtime["kit_paint_samples"] = zero;
        }
        runtime["city_bins"] = measured.city_bins.map_or(Value::Null, crate::city_bins::CameraDraw::report);
        runtime["winner_comparison"] = if measured.shading_active {
            comparison(f.winners).unwrap_or(Value::Null)
        } else { Value::Null };
        runtime["unculled_reference"] = if measured.shading_active {
            unculled(f.winners).unwrap_or(Value::Null)
        } else { Value::Null };
        let adaptive = self.displacement.adaptive_charts != 0 && sample.is_some() && !skipped;
        if !adaptive || !measured.shading_active {
            runtime["tessellated_visible_samples"] = Value::Null;
            runtime["shortened_visible_samples"] = Value::Null;
        }
        if !adaptive {
            runtime["tessellated_patches"] = Value::Null;
            runtime["tessellated_triangles"] = Value::Null;
        }
        if !measured.shading_active {
            runtime["visibility_input"] = Value::Null;
            runtime["shading_triangles"] = Value::Null;
            runtime["tiny_triangles"] = Value::Null;
            runtime["hardware_triangles"] = Value::Null;
            runtime["tiny_samples"] = Value::Null;
            runtime["tiny_visible_samples"] = Value::Null;
            runtime["hybrid_passes"] = Value::Null;
            runtime["kit_paint_decodes"] = Value::Null;
            runtime["kit_paint_samples"] = Value::Null;
            runtime["cutout_visible_samples"] = Value::Null;
        } else {
            runtime["raster_path"] = json!(if self.nanite.hybrid_passes == 0 {
                "hardware_only"
            } else if self.nanite.tiny_triangles == 0 {
                "hardware_no_eligible_slots"
            } else {
                "hybrid"
            });
        }
        if !measured.traversal {
            for field in ["visited", "candidates", "overflow"] {
                runtime[field] = Value::Null;
            }
        }
        runtime["static_assembly"] = measured.pages.map_or(Value::Null, |pages| pages.report(&self.nanite));
        if !measured.packed {
            runtime["decoded"] = Value::Null;
            runtime["cross_page_selected"] = Value::Null;
            runtime["cross_page_fallback"] = Value::Null;
        }
        runtime["feedback"] = json!({
            "state": if !f.counters { "unavailable" }
                else if skipped { "skipped" }
                else if adaptive || measured.shading_active || measured.traversal || measured.packed { "measured" }
                else { "unmeasured" },
            "source_shading_active": sample.map(|s| s.origin.shading_active),
            "submitted_serial": self.submitted_serial,
            "submitted_frame": f.submitted.frame.map(|s| s.frame),
            "submitted_revision": f.submitted.frame.and_then(PresentedFrame::revision_string),
            "submitted_copy_skipped": f.skipped,
            "consumed_serial": self.consumed_serial,
            "retired_through": self.retired_through,
            "missed_copies": self.missed_copies,
            "source_serial": sample.map(|s| s.serial),
            "source_slot": sample.map(|s| s.slot),
            "source_frame": source.map(|s| s.frame),
            "source_revision": source.and_then(PresentedFrame::revision_string),
            "age_frames": age,
        });
        runtime
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> ClusterStats {
        let mut stats = ClusterStats::default();
        stats.feedback.counters = true;
        stats
    }

    fn frame(n: u64) -> Source {
        Source {
            frame: Some(PresentedFrame { frame: n, revision: Some((0xab, n + 10)) }),
            shading_active: true,
            city_bins: None,
            traversal: true,
            packed: true,
            pages: None,
        }
    }

    #[test]
    fn nanite_winner_comparison_invalid_bin_reports_exact_depth_only_for_live_hits() {
        let mut w = [0; super::super::raster::shading::comparison::WORDS];
        w[..2].copy_from_slice(&[16, 8]);
        w[64] = 1;
        w[72] = 1;
        let z = 0.5f32.to_bits();
        w[108..128].copy_from_slice(&[
            5, 31, 7, 2, 12, 9, 15, 259, 512, z, 512, z, z + 1, 5, 73, 512, 6, 74, 28, 128,
        ]);
        assert!(comparison(Some(w)).unwrap()["bin_owners"]["invalid_witness"].is_null());
        w[73] = 1;
        for (city, label, delta) in [(z, "equal", 0), (z+1, "nearer", 1), (z-1, "behind", -1)] {
            w[120] = city;
            let proof = comparison(Some(w)).unwrap();
            assert!(proof["witness"].is_null());
            let b = &proof["bin_owners"]["invalid_witness"];
            assert_eq!(b["reason"], "object_and_key_mismatch");
            assert_eq!(b["xy"], json!([15, 1]));
            assert_eq!(b["bin_object"], 6);
            assert_eq!(b["bin_record"]["cluster"], 28);
            assert_eq!(b["live_object"], 5);
            assert_eq!(b["city_relative_to_live"], label);
            assert_eq!(b["city_minus_live_depth_bits"], delta);
        }
        w[108] = 2;
        w[116] = 0;
        let proof = comparison(Some(w)).unwrap();
        let miss = &proof["bin_owners"]["invalid_witness"];
        assert!(miss["live_object"].is_null());
        assert!(miss["city_relative_to_live"].is_null());
        assert!(miss["city_minus_live_depth_bits"].is_null());
        w[108] = 1;
        let proof = comparison(Some(w)).unwrap();
        let range = &proof["bin_owners"]["invalid_witness"];
        assert!(range["bin_key"].is_null());
        assert!(range["bin_record"].is_null());
        w[109] = 128;
        assert!(comparison(Some(w)).unwrap()["bin_owners"]["invalid_witness"].is_null());
    }

    #[test]
    fn nanite_winner_comparison_never_reuses_a_retired_or_skipped_receipt() {
        let mut s=stats();
        let mut w=[0;super::super::raster::shading::comparison::WORDS];
        assert!(comparison(Some(w)).is_none());
        w[..5].copy_from_slice(&[16,8,0,8,9]);
        w[12]=1;
        w[24]=19;
        s.submit_feedback(frame(20),false);
        assert!(s.accept_feedback(1,0,frame(20)));
        s.feedback.winners=Some(w);
        assert_eq!(s.nanite_runtime()["winner_comparison"]["witness"]["xy"],json!([3,1]));
        assert!(s.nanite_runtime()["unculled_reference"].is_null());
        assert!(s.nanite_runtime()["winner_comparison"]["non_kit_material"].is_null());
        w[64] = 1;
        w[32..37].copy_from_slice(&[7, 6, 6, 1, 2]);
        w[48..53].copy_from_slice(&[9, 8, 8, 3, 4]);
        w[59] = 5;
        assert!(comparison(Some(w)).unwrap()["bin_owners"].is_null());
        w[72..76].copy_from_slice(&[1, 2, 3, 4]);
        w[76] = 9;
        w[86] = 8;
        w[93..96].copy_from_slice(&[7, 6, 5]);
        assert!(comparison(Some(w)).unwrap()["model_factors"].is_null());
        w[96..108].copy_from_slice(&[1,5,2,0,4,1,0,3,2,1,0,0]);
        let factors = &comparison(Some(w)).unwrap()["model_factors"];
        assert_eq!(factors["returned"]["nearer"], 2);
        assert_eq!(factors["bin_selected"]["equal"], 4);
        assert_eq!(factors["normal_bit_mismatches"], 3);
        assert_eq!(factors["invalid"], 2);
        assert_eq!(factors["tiny"]["equal"], 1);
        assert!(comparison(Some(w)).unwrap()["resident_uv0"].is_null());
        w[128..140].copy_from_slice(&[1,8,5,1,0,4,1,0,7,3,1,2]);
        let maps = &comparison(Some(w)).unwrap()["resident_uv0"];
        assert_eq!(maps["evaluated"], 8);
        assert_eq!(maps["returned"]["equal"], 5);
        assert_eq!(maps["bin_selected"]["equal"], 4);
        assert_eq!(maps["fragment_fallback"], 7);
        assert_eq!(maps["tiny_fallback"], 3);
        assert_eq!(maps["input_bit_mismatches"], 1);
        assert_eq!(maps["invalid"], 2);
        let offset = super::super::raster::shading::comparison::ORIGINAL;
        w[offset..offset+5].copy_from_slice(&[16,8,7,5,4]);
        w[offset+25] = 20;
        s.feedback.winners=Some(w);
        assert_eq!(s.nanite_runtime()["unculled_reference"]["witness"]["xy"],json!([3,1]));
        let other = &s.nanite_runtime()["winner_comparison"]["non_kit_material"];
        assert_eq!(other["retained_hardware"]["entered"], 6);
        assert_eq!(other["retained_hardware"]["duplicate_entries"], 1);
        assert_eq!(other["tiny"]["duplicate_returns"], 4);
        assert_eq!(other["tiny"]["returned"]["equal"], 5);
        let bins = &s.nanite_runtime()["winner_comparison"]["bin_owners"];
        assert_eq!(bins["kit"]["selected"]["equal"], 9);
        assert_eq!(bins["retained_hardware"]["returned"]["nearer"], 8);
        assert_eq!(bins["tiny"]["returned"]["behind"], 7);
        assert_eq!(bins["masked"], 6);
        assert_eq!(bins["masked_selected"], 5);
        assert_eq!(bins["unowned_entries"], 4);
        s.submit_feedback(frame(21),true);
        assert!(s.nanite_runtime()["winner_comparison"].is_null());
        assert!(s.nanite_runtime()["unculled_reference"].is_null());
        s.retire_feedback();
        assert!(s.nanite_runtime()["winner_comparison"].is_null());
        assert!(s.nanite_runtime()["unculled_reference"].is_null());
    }

    #[test]
    fn nanite_feedback_city_bins_follow_the_consumed_camera_not_the_last_request() {
        use crate::city_bins::CameraDraw::{Binned, Bypassed};
        let mut s = stats();
        let active = Source { city_bins: Some(Binned { ownership_binding: true }), ..frame(9) };
        let fallback = Source { city_bins: Some(Bypassed("occlusion disabled")), ..frame(10) };
        s.submit_feedback(active, false);
        assert!(s.nanite_runtime()["city_bins"].is_null());
        s.submit_feedback(fallback, false);
        assert!(s.accept_feedback(1, 0, active));
        assert_eq!(s.nanite_runtime()["city_bins"],
            json!({"active":true, "ownership_binding":true, "fallback":null}));
        assert!(s.accept_feedback(2, 1, fallback));
        assert_eq!(s.nanite_runtime()["city_bins"],
            json!({"active":false, "ownership_binding":false, "fallback":"occlusion disabled"}));
        // The ordinary control can draw bins with no Nanite paint binding.
        let ordinary = Source {
            shading_active: false, city_bins: Some(Binned { ownership_binding: false }), ..frame(11)
        };
        s.submit_feedback(ordinary, true);
        assert!(s.nanite_runtime()["city_bins"].is_null());
        assert!(s.accept_feedback(3, 2, ordinary));
        assert_eq!(s.nanite_runtime()["city_bins"],
            json!({"active":true, "ownership_binding":false, "fallback":null}));
        assert!(s.nanite_runtime()["winner_comparison"].is_null());
    }

    #[test]
    fn nanite_feedback_static_assembly_belongs_to_the_encoded_upload_generation() {
        let mut s = stats();
        s.nanite.reads.active = true;
        s.nanite.reads.directory_bytes = 128;
        s.nanite.reads.uploaded_pages = 7;
        let source = Source {
            pages: Some(PageOrigin::new(&s.nanite)),
            ..frame(9)
        };
        s.submit_feedback(source, false);
        assert!(s.nanite_runtime()["static_assembly"].is_null());
        assert!(s.accept_feedback(1, 0, source));
        let mut counts = [0; super::super::traversal::FEEDBACK];
        let base = counts.len() - 13;
        counts[base..base + 5].copy_from_slice(&[18, 24, 20, 3, 15]);
        s.nanite.read(&counts);
        s.nanite.reads.uploaded_pages += 1;
        let report = s.nanite_runtime();
        let draw = &report["static_assembly"];
        assert_eq!(report["fine_reads"]["uploaded_pages"], 8);
        assert_eq!(draw["verified_uploads_before_draw"], 7);
        assert_eq!(draw["supplier"], "physical_cache");
        assert_eq!(draw["pinned_triangles"], 18);
        assert_eq!(draw["resident_child_triangles"], 24);
        assert_eq!(draw["resident_leaf_detail_triangles"], 20);
        assert_eq!(draw["miss_fallback_triangles"], 3);
        assert_eq!(draw["packed_resident_triangles"], 15);
        s.submit_feedback(frame(10), true);
        assert!(s.nanite_runtime()["static_assembly"].is_null());
        assert!(s.accept_feedback(2, 1, frame(10)));
        assert!(s.nanite_runtime()["static_assembly"].is_null());
    }

    #[test]
    fn nanite_patch_feedback_requires_complete_row_totals_and_the_presented_serial() {
        let ids = [[18, 3], [29, 5]];
        assert_eq!(patch_owners(&[0, 4], &ids, 4), Some(vec![[18, 3, 0], [29, 5, 4]]));
        assert!(patch_owners(&[4], &ids, 4).is_none());
        assert!(patch_owners(&[u32::MAX, 1], &ids, 0).is_none());
        assert!(patch_owners(&[0, 1], &ids, 2).is_none());
        let words = [99, 0, 4, 1];
        let capture = || CameraSamples { serial: 9,
            patches: patch_owners(&words[1..3], &ids, 4),
            cutouts: cutout_owners(&words, 3, &[77], 1) };
        let mut c = json!({"submitted_serial":9, "consumed_serial":9,
            "nanite_pages":{"runtime":{"feedback":{"source_serial":8}}}});
        let old = c.clone();
        capture().attach(&mut c);
        assert_eq!(c, old);
        c["nanite_pages"]["runtime"]["feedback"]["source_serial"] = json!(9);
        capture().attach(&mut c);
        let r = &c["nanite_pages"]["runtime"];
        assert_eq!(r["tessellated_samples_by_scene_row"], json!([[18,3,0],[29,5,4]]));
        assert_eq!(r["cutout_samples_by_scene_row"], json!([[77,1]]));
    }

    #[test]
    fn nanite_cutout_owner_feedback_distinguishes_zero_from_missing_or_incomplete() {
        let ids = [19, 384, 990];
        let mut words = [0xdead_beef, 0xdead_beef, 2, 0, 4];
        assert_eq!(cutout_owners(&words, 2, &ids, 6), Some(vec![[19, 2], [384, 0], [990, 4]]));
        assert!(cutout_owners(&words[..2], 2, &ids, 0).is_none());
        assert!(cutout_owners(&words[..4], 2, &ids, 2).is_none());
        assert!(cutout_owners(&words, 2, &ids, 7).is_none());
        words[2..].fill(0);
        assert_eq!(cutout_owners(&words, 2, &ids, 0), Some(vec![[19, 0], [384, 0], [990, 0]]));
        assert!(cutout_owners(&words, 5, &[], 0).is_none());
    }

    #[test]
    fn nanite_feedback_observation_requires_the_exact_pending_copy() {
        let mut s = stats();
        let camera = frame(9).frame.unwrap();
        s.submit_feedback(frame(9), false);
        assert_eq!(s.pending_observation(camera), Some(1));
        assert_eq!(s.pending_observation(PresentedFrame { frame: 8, ..camera }), None);
        assert_eq!(s.pending_observation(PresentedFrame {
            revision: Some((0xab, 18)), ..camera
        }), None);
        assert!(s.accept_feedback(1, 0, frame(9)));
        assert_eq!(s.pending_observation(camera), None);
        s.submit_feedback(frame(10), true);
        assert_eq!(s.pending_observation(frame(10).frame.unwrap()), None);
        s.submit_feedback(frame(11), false);
        s.retire_feedback();
        assert_eq!(s.pending_observation(frame(11).frame.unwrap()), None);
        let mut unavailable = ClusterStats::default();
        unavailable.submit_feedback(frame(9), false);
        assert_eq!(unavailable.pending_observation(camera), None);
    }

    #[test]
    fn nanite_feedback_adaptive_camera_counts_require_a_complete_sample() {
        let mut s = stats();
        s.displacement.adaptive_charts = 1;
        let source = Source {
            shading_active: false, traversal: false, packed: false, ..frame(9)
        };
        s.submit_feedback(source, false);
        assert!(s.nanite_runtime()["tessellated_triangles"].is_null());
        assert!(s.accept_feedback(1, 0, source));
        let mut counts = [0; super::super::traversal::FEEDBACK];
        let patches = counts.len() - 8;
        counts[patches..patches + 2].copy_from_slice(&[32, 80]);
        s.nanite.read(&counts);
        let sample = s.nanite_runtime();
        assert_eq!(sample["feedback"]["state"], "measured");
        assert_eq!(sample["tessellated_patches"], 32);
        assert_eq!(sample["tessellated_triangles"], 80);
        assert!(sample["shading_triangles"].is_null());
        s.submit_feedback(frame(10), true);
        assert!(s.nanite_runtime()["tessellated_patches"].is_null());
        assert!(s.nanite_runtime()["tessellated_triangles"].is_null());
    }

    #[test]
    fn nanite_feedback_patch_winners_require_current_diagnostics_and_a_chart() {
        let mut s = stats();
        let mut counts = [0; super::super::traversal::FEEDBACK];
        for (i, (charts, marker, shading, samples, measured)) in [
            (0, 1, true, [7, 5], false),
            (1, 0, true, [7, 5], false),
            (1, 1, false, [7, 5], false),
            (1, 1, true, [0, 0], true),
            (1, 1, true, [7, 5], true),
        ].into_iter().enumerate() {
            let n = i as u64 + 1;
            s.displacement.adaptive_charts = charts;
            let source = Source { shading_active: shading, ..frame(n) };
            s.submit_feedback(source, false);
            assert!(s.accept_feedback(n, i % 3, source));
            counts[12] = marker;
            counts[27..29].copy_from_slice(&samples);
            s.nanite.read(&counts);
            let observation = s.nanite_runtime();
            assert_eq!(observation["tessellated_visible_samples"], json!(measured.then_some(samples[0])));
            assert_eq!(observation["shortened_visible_samples"], json!(measured.then_some(samples[1])));
        }
        s.submit_feedback(frame(6), true);
        let stale = s.nanite_runtime();
        assert!(stale["tessellated_visible_samples"].is_null());
        assert!(stale["shortened_visible_samples"].is_null());
    }

    #[test]
    fn nanite_feedback_tiny_winners_require_a_current_hybrid_draw() {
        let mut s = stats();
        let mut counts = [0; super::super::traversal::FEEDBACK];
        counts[4] = 20; // Samples emitted before arbitration.
        for (i, (marker, hits, shading, value)) in [
            (0, 11, true, Value::Null),
            (1, 0, true, json!(0)),
            (1, 11, true, json!(11)),
            (1, 11, false, Value::Null),
        ].into_iter().enumerate() {
            let n = i as u64 + 1;
            let source = Source { shading_active: shading, ..frame(n) };
            s.submit_feedback(source, false);
            assert!(s.accept_feedback(n, i % 3, source));
            counts[14..16].copy_from_slice(&[marker, hits]);
            s.nanite.read(&counts);
            assert_eq!(s.nanite_runtime()["tiny_visible_samples"], value);
        }
        s.submit_feedback(frame(5), true);
        assert!(s.nanite_runtime()["tiny_visible_samples"].is_null());
    }

    #[test]
    fn nanite_feedback_cutout_winners_require_current_diagnostics() {
        let mut s = stats();
        let mut counts = [0; super::super::traversal::FEEDBACK];
        for (i, (marker, hits, shading, value)) in [
            (0, 42, true, Value::Null),
            (1, 0, true, json!(0)),
            (1, 42, true, json!(42)),
            (1, 42, false, Value::Null),
        ].into_iter().enumerate() {
            let n = i as u64 + 1;
            let source = Source { shading_active: shading, ..frame(n) };
            s.submit_feedback(source, false);
            assert!(s.accept_feedback(n, i % 3, source));
            counts[12..14].copy_from_slice(&[marker, hits]);
            s.nanite.read(&counts);
            assert_eq!(s.nanite_runtime()["cutout_visible_samples"], value);
        }
        s.submit_feedback(frame(5), true);
        assert!(s.nanite_runtime()["cutout_visible_samples"].is_null());
    }

    #[test]
    fn nanite_feedback_material_returns_keep_occlusion_replacement_and_bypass_separate() {
        let mut n = super::super::NaniteStats::default();
        let mut counts = [0; super::super::traversal::FEEDBACK];
        counts[7..12].copy_from_slice(&[1, 40, 18, 9, 13]);
        n.read(&counts);
        assert!(n.kit_paint_samples().unwrap()["material"].is_null());
        counts[16..27].copy_from_slice(&[1, 30, 29, 2, 3, 4, 6, 18, 1, 2, 1]);
        n.read(&counts);
        let m = &n.kit_paint_samples().unwrap()["material"];
        assert_eq!(m["never_entered"], 7);
        assert_eq!(m["no_return"], 1);
        assert_eq!(m["replaced_before_entry"], 3);
        assert_eq!(m["replaced_after_entry"], 4);
        assert_eq!(m["duplicate_entries"], 2);
        assert_eq!(m["duplicate_returns"], 1);
        assert_eq!(m["returned_without_paint"], 6);
        assert_eq!(m["compute_compared"], 18);
        assert_eq!(m["paint_bit_mismatches"], 1);
        assert_eq!(m["wrong_owner"], 2);
        counts[8] = 20;
        n.read(&counts);
        assert!(n.kit_paint_samples().unwrap()["material"]["never_entered"].is_null());
        n.read(&[0; super::super::traversal::FEEDBACK]);
        assert!(n.kit_paint_samples().is_none());
    }

    #[test]
    fn nanite_feedback_zero_kit_requires_current_balanced_non_kit_returns() {
        let mut s = stats();
        s.submit_feedback(frame(1), false);
        assert!(s.accept_feedback(1, 0, frame(1)));
        // A measured opaque bin draw. All 26,377 kit stamps lose depth,
        // leaving 30,571 retained non-kit returns and ordinary paint.
        let mut counts = [0; super::super::traversal::FEEDBACK];
        counts[6..13].copy_from_slice(&[18, 1, 26377, 0, 0, 4841, 1]);
        s.nanite.read(&counts);
        let mut w = [0; super::super::raster::shading::comparison::WORDS];
        w[..5].copy_from_slice(&[1920, 1080, 0, 90300, 90300]);
        w[16..19].copy_from_slice(&[15399, 67274, 7627]);
        w[32..35].copy_from_slice(&[63923, 30571, 30571]);
        w[40..46].copy_from_slice(&[15399, 40897, 7627, 15398, 7546, 7627]);
        w[64] = 1;
        w[69] = 26377;
        w[72] = 1;
        w[82..88].copy_from_slice(&[15398, 10459, 7627, 15398, 7546, 7627]);
        let material = |s: &ClusterStats| s.nanite_runtime()["kit_paint_samples"]["material"].clone();
        assert!(material(&s).is_null());
        s.feedback.winners = Some(w);
        let observed = material(&s);
        assert_eq!(observed["zero_from_non_kit"], true);
        assert_eq!(observed["entered"], 0);
        assert_eq!(observed["completed"], 0);
        assert_eq!(observed["never_entered"], 26377);
        assert_eq!(s.nanite.kit_audit_measured, 0);
        assert!(s.nanite.kit_paint_samples().unwrap()["material"].is_null());
        for i in [2, 12, 19, 23, 33, 35, 39, 43, 46, 64, 69, 73, 85] {
            let mut bad = w;
            bad[i] ^= 1;
            s.feedback.winners = Some(bad);
            assert!(material(&s).is_null(), "invalid comparison word {i}");
        }
        let mut idle = w;
        idle[33..35].fill(0);
        idle[43..46].fill(0);
        idle[85..88].fill(0);
        s.feedback.winners = Some(idle);
        assert!(material(&s).is_null(), "no actual non-kit return");
        s.feedback.winners = Some(w);
        for i in [9, 10, 12, 17, 18, 21, 25] {
            let mut bad = counts;
            bad[i] ^= 1;
            s.nanite.read(&bad);
            assert!(material(&s).is_null(), "invalid camera word {i}");
        }
        s.nanite.read(&counts);
        s.submit_feedback(frame(2), false);
        assert!(material(&s).is_null(), "stale sample");
        s.submit_feedback(frame(3), true);
        assert!(material(&s).is_null(), "skipped copy");
        s.retire_feedback();
        assert!(material(&s).is_null());
    }

    #[test]
    fn nanite_feedback_kit_paint_requires_measured_camera() {
        let mut s = stats();
        let mut counts = [0; super::super::traversal::FEEDBACK];
        counts[6..12].copy_from_slice(&[2, 1, 80, 63, 17, 31]);
        s.submit_feedback(frame(1), false);
        assert!(s.accept_feedback(1, 0, frame(1)));
        s.nanite.read(&counts);
        let sample = s.nanite_runtime();
        assert_eq!(sample["kit_paint_decodes"], 2);
        let paint = &sample["kit_paint_samples"];
        assert_eq!(paint["visible"], 80);
        assert_eq!(paint["compute_reads"], 63);
        assert_eq!(paint["fragment_decodes"], 17);
        assert_eq!(paint["ordinary_decodes"], 31);
        s.submit_feedback(frame(2), true);
        assert!(s.nanite_runtime()["kit_paint_samples"].is_null());
        let bypass = Source { shading_active: false, ..frame(3) };
        s.submit_feedback(bypass, false);
        assert!(s.accept_feedback(3, 1, bypass));
        assert!(s.nanite_runtime()["kit_paint_samples"].is_null());
        counts[7] = 0;
        s.submit_feedback(frame(4), false);
        assert!(s.accept_feedback(4, 2, frame(4)));
        s.nanite.read(&counts);
        assert!(s.nanite_runtime()["kit_paint_samples"].is_null());
    }

    #[test]
    fn nanite_feedback_bypass_uses_the_mapped_producers() {
        let mut s = stats();
        let bypass = Source { shading_active: false, ..frame(1) };
        s.submit_feedback(bypass, false);
        s.submit_feedback(frame(2), false);
        assert!(s.accept_feedback(1, 0, bypass));
        s.nanite.candidates = 12;
        s.nanite.decoded = 3;
        let r = s.nanite_runtime();
        assert_eq!(r["feedback"]["source_shading_active"], false);
        assert!(r["visibility_input"].is_null());
        assert!(r["shading_triangles"].is_null());
        assert_eq!(r["candidates"], 12);
        assert_eq!(r["decoded"], 3);
        let packed = Source { frame: frame(3).frame, packed: true, ..Default::default() };
        s.submit_feedback(packed, false);
        assert!(s.accept_feedback(2, 1, frame(2)));
        let r = s.nanite_runtime();
        assert_eq!(r["feedback"]["source_shading_active"], true);
        assert_eq!(r["shading_triangles"], 0);
        assert!(s.accept_feedback(3, 2, packed));
        let r = s.nanite_runtime();
        assert_eq!(r["decoded"], 3);
        assert!(r["candidates"].is_null());
        assert!(r["visibility_input"].is_null());
    }

    #[test]
    fn nanite_feedback_missing_storage_and_delayed_lab_copy() {
        let mut unavailable = ClusterStats::default();
        unavailable.submit_feedback(frame(1), false);
        assert!(unavailable.accept_feedback(1, 0, frame(1)));
        let r = unavailable.nanite_runtime();
        assert_eq!(r["feedback"]["state"], "unavailable");
        assert!(r["feedback"]["source_shading_active"].is_null());
        assert!(r["shading_triangles"].is_null());
        assert!(r["decoded"].is_null());
        let mut s = stats();
        let lab = Source { frame: None, ..frame(2) };
        s.submit_feedback(frame(1), false);
        s.submit_feedback(lab, false);
        s.submit_feedback(frame(3), false);
        assert!(s.accept_feedback(2, 1, lab));
        let r = s.nanite_runtime();
        assert!(r["feedback"]["source_serial"].is_null());
        assert!(r["feedback"]["age_frames"].is_null());
        assert!(r["candidates"].is_null());
        assert!(s.accept_feedback(3, 2, frame(3)));
        assert_eq!(s.nanite_runtime()["feedback"]["source_frame"], 3);
    }

    #[test]
    fn nanite_feedback_out_of_order_and_skipped_slot_preserve_origin() {
        let mut s = stats();
        s.submit_feedback(frame(41), false);
        s.submit_feedback(frame(45), false);
        s.submit_feedback(frame(46), false);
        s.submit_feedback(frame(49), true);
        assert!(s.accept_feedback(2, 1, frame(45)));
        assert!(!s.accept_feedback(1, 0, frame(41)));
        let r = s.nanite_runtime();
        assert!(r["shading_triangles"].is_null());
        assert!(r["candidates"].is_null());
        let f = &r["feedback"];
        assert_eq!(f["state"], "skipped");
        assert_eq!(f["source_frame"], 45);
        assert_eq!(f["source_slot"], 1);
        assert_eq!(f["source_serial"], 2);
        assert_eq!(f["source_revision"], "ab-55");
        assert_eq!(f["submitted_revision"], "ab-59");
        assert_eq!(f["submitted_copy_skipped"], true);
        assert_eq!(f["missed_copies"], 1);
        assert_eq!(f["age_frames"], 4);
        // Still capture can recover a skipped serial without advancing the camera.
        assert!(s.accept_feedback(4, 0, frame(49)));
        assert!(!s.accept_feedback(3, 2, frame(46)));
        let recovered = s.nanite_runtime();
        assert_eq!(recovered["shading_triangles"], 0);
        let f = &recovered["feedback"];
        assert_eq!(f["source_serial"], 4);
        assert_eq!(f["source_slot"], 0);
        assert_eq!(f["age_frames"], 0);
    }

    #[test]
    fn nanite_feedback_park_drains_old_camera_without_claiming_a_zero() {
        let mut s = stats();
        s.submit_feedback(frame(1), false);
        assert!(s.accept_feedback(1, 0, frame(1)));
        s.submit_feedback(frame(2), false);
        s.retire_feedback();
        s.submit_feedback(frame(3019), false);
        assert!(!s.accept_feedback(2, 1, frame(2)));
        let r = s.nanite_runtime();
        assert_eq!(r["feedback"]["consumed_serial"], 2);
        assert_eq!(r["feedback"]["retired_through"], 2);
        assert_eq!(r["feedback"]["state"], "unmeasured");
        assert!(r["feedback"]["age_frames"].is_null());
        assert!(r["shading_triangles"].is_null());
        s.submit_feedback(frame(3020), false);
        assert!(s.accept_feedback(3, 0, frame(3019)));
        let r = s.nanite_runtime();
        assert_eq!(r["feedback"]["source_frame"], 3019);
        assert_eq!(r["feedback"]["age_frames"], 1);
        assert_eq!(r["shading_triangles"], 0);
    }

    #[test]
    fn nanite_feedback_reset_does_not_bridge_clocks_or_invent_a_shot_frame() {
        for current in [
            frame(1).frame, frame(9).frame,
            Some(PresentedFrame { frame: 10, revision: Some((0xcd, 20)) }),
            Some(PresentedFrame { frame: 10, revision: Some((0xab, 1)) }),
            None,
        ] {
            let current = Source { frame: current, ..frame(1) };
            let mut s = stats();
            s.submit_feedback(frame(8), false);
            assert!(s.accept_feedback(1, 0, frame(8)));
            s.submit_feedback(frame(9), false);
            s.submit_feedback(current, false);
            assert!(s.accept_feedback(2, 1, frame(9)));
            let r = s.nanite_runtime();
            assert!(r["feedback"]["source_serial"].is_null());
            assert!(r["visibility_input"].is_null());
            assert!(s.accept_feedback(3, 2, current));
            let r = s.nanite_runtime();
            assert_eq!(r["feedback"]["source_serial"], 3);
            assert_eq!(r["feedback"]["age_frames"], json!(current.frame.map(|_| 0)));
        }
    }
}
