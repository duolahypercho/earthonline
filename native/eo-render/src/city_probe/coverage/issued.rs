//! Join the early pass's live object/argument bytes with *issued* owner
//! keys before comparing reversed depth. Sampled JSON row limits do not
//! affect this join. A D32 match cannot decide equal-depth overdraw.
//! Only the optional material attachment can establish which draw stored
//! this early surface, including on exact ties against ordinary geometry.
use super::{EXTENT, MAX_OWNER_BYTES};
use crate::{
    COUNTER_WORDS, DRAW_ARGS_BYTES,
    scene::{GpuObject, ObjectKind},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

mod objects;
mod stable;

type Check<T> = Result<T, &'static str>;

pub(super) struct CopyPlan {
    pub(super) bytes: u64,
    pub(super) scene: u32,
    pub(super) sparse: Option<Vec<u32>>,
}

impl CopyPlan {
    pub(super) fn new(scene: u32, slots: &[[u32; 4]], source_bytes: u64) -> Check<Self> {
        let suffix = slots.len() as u64 * 128 * 4;
        let size = 8 + u64::from(scene) * 4 + suffix;
        if scene == 0 || size > source_bytes || slots.iter().any(|s| s[0] >= scene) {
            return Err("invalid_owner_arena");
        }
        if size <= MAX_OWNER_BYTES {
            return Ok(Self {
                bytes: size,
                scene,
                sparse: None,
            });
        }
        // At most 128 startup parents plus 16 streamed banks today.
        // Copy only participating pointers if the city prefix would
        // exhaust the budget. Preserve the complete live face suffix.
        let mut ids: Vec<_> = slots.iter().map(|s| s[0]).collect();
        ids.sort_unstable();
        ids.dedup();
        let bytes = 8 + ids.len() as u64 * 4 + suffix;
        if ids.len() > 256 || bytes > MAX_OWNER_BYTES {
            return Err("owner_copy_limit");
        }
        Ok(Self {
            bytes,
            scene,
            sparse: Some(ids),
        })
    }

    pub(super) fn copy(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        dest: &wgpu::Buffer,
        offset: u64,
    ) {
        let Some(ids) = &self.sparse else {
            enc.copy_buffer_to_buffer(src, 0, dest, offset, self.bytes);
            return;
        };
        enc.copy_buffer_to_buffer(src, 0, dest, offset, 8);
        for (i, &id) in ids.iter().enumerate() {
            enc.copy_buffer_to_buffer(
                src,
                8 + 4 * u64::from(id),
                dest,
                offset + 8 + 4 * i as u64,
                4,
            );
        }
        let start = 8 + 4 * ids.len() as u64;
        if start < self.bytes {
            enc.copy_buffer_to_buffer(
                src,
                8 + 4 * u64::from(self.scene),
                dest,
                offset + start,
                self.bytes - start,
            );
        }
    }
}

fn word(src: &[u8], i: usize) -> Check<u32> {
    let bytes = src.get(4 * i..4 * i + 4).ok_or("owner_word_missing")?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

#[derive(Default)]
struct Parent {
    capacity: usize,
    first: usize,
    group: usize,
    ordinal: usize,
    lane: Option<usize>,
    cluster_min: u32,
    cluster_max: u32,
    shaded_slots: Vec<ShadedSlot>,
}

struct ShadedSlot {
    cluster: u32,
    required_triangles: u32,
    pixels: usize,
}

#[derive(Default)]
struct Faces {
    parent: usize,
    issued: u128,
    seen: u128,
    shaded: usize,
}

#[derive(Default)]
struct Counts {
    draws: usize,
    faces: usize,
    unissued: usize,
    equal: usize,
    zero_equal: usize,
    closer: usize,
    farther: usize,
    shaded: usize,
    shaded_depth_matches: usize,
    retained: usize,
}

impl Counts {
    fn issued_pixels(&self) -> usize {
        self.equal + self.closer + self.farther
    }

    fn add(&mut self, other: &Self) {
        self.draws += other.draws;
        self.faces += other.faces;
        self.unissued += other.unissued;
        self.equal += other.equal;
        self.zero_equal += other.zero_equal;
        self.closer += other.closer;
        self.farther += other.farther;
        self.shaded += other.shaded;
        self.shaded_depth_matches += other.shaded_depth_matches;
        self.retained += other.retained;
    }

    fn report(&self, measured: bool) -> Value {
        let mut result = json!({
            "issued_draws":self.draws, "issued_faces":self.faces,
            "issued_winner_pixels":self.issued_pixels(),
            "depth_matched_pixels":self.equal, "zero_depth_matches":self.zero_equal,
            "camera_farther_pixels":self.farther,
            "unissued_winner_pixels":self.unissued
        });
        if measured {
            // Raster and material D32 can differ even for the same surface.
            // Only the key decides whether the issued winner was shaded.
            result["camera_nearer_pixels"] = json!(self.closer);
            result["final_shaded_pixels"] = json!(self.shaded);
            result["issued_minus_shaded_pixels"] = json!(self.issued_pixels() - self.shaded);
            result["shaded_depth_matches"] = json!(self.shaded_depth_matches);
            result["shaded_depth_mismatches"] = json!(self.shaded - self.shaded_depth_matches);
        } else {
            // Legacy name for the depth-only comparison, before key capture.
            result["occluded_pixels"] = json!(self.closer);
        }
        result
    }
}

// A plan identifies a building, never a particular triangle or finish.
// Keep stock near-kit controls eligible for paired shots at the same site.
struct Target {
    source: String,
    group: u32,
    tile: u32,
}

pub(super) struct Selected {
    frame: u64,
    view: Value,
    targets: Vec<Target>,
}

impl Selected {
    pub(super) fn new(sources: &Value, view: Value, frame: u64) -> Option<Self> {
        let rows = sources["rows"].as_array()?;
        if rows.len() > 16 || sources["status"] != "ready" || sources["namespace"] != "sf" {
            return None;
        }
        let mut targets = Vec::<Target>::new();
        for row in rows {
            if row["status"] != "mapped" || row["claimed"] != false
                || row["planner_excluded"] != false || row["plan"]["status"] != "planned"
                || row["kit_group_kind"] != crate::kit::GROUP_KIND_KIT
            {
                continue;
            }
            let source = row["source_id"].as_str()?;
            let group = u32::try_from(row["lod_group"].as_u64()?).ok()?;
            let tile = u32::try_from(row["tile_index"].as_u64()?).ok()?;
            if source.is_empty() || row["requested_id"].as_str()?.trim_start_matches("sf-building-") != source
                || group == crate::scene::NO_GROUP
                || targets.iter().any(|t| t.source == source || t.group == group)
            {
                return None;
            }
            targets.push(Target { source: source.into(), group, tile });
        }
        (!targets.is_empty()).then_some(Self { frame, view, targets })
    }
}

#[derive(Clone, Copy)]
struct Hit {
    distance2: i32,
    xy: [u32; 2],
    key: u32,
    d32: f32,
}

// One byte per parent, at most 16 x 9 hits. No second frame walk.
struct Picks<'a> {
    selected: &'a Selected,
    by_parent: Vec<u8>,
    cells: Vec<[Option<Hit>; 9]>,
}

impl<'a> Picks<'a> {
    fn new(selected: &'a Selected, parents: usize) -> Self {
        Self {
            selected,
            by_parent: vec![u8::MAX; parents],
            cells: vec![[None; 9]; selected.targets.len()],
        }
    }

    fn bind(&mut self, parent: usize, o: &GpuObject) {
        if o.kind == ObjectKind::Kit as u32 && o.lod_role == crate::scene::LOD_KIT_NEAR
            && !crate::kit::is_glass_part(o)
            && let Some(i) = self.selected.targets.iter().position(|t| t.group == o.lod_group)
        {
            self.by_parent[parent] = i as u8;
        }
    }

    fn retain(&mut self, parent: usize, pixel: usize, key: u32, d32: f32) {
        let Some(grid) = self.cells.get_mut(self.by_parent[parent] as usize) else { return };
        let (x, y) = (pixel as u32 % EXTENT.0, pixel as u32 / EXTENT.0);
        let (w, h) = (EXTENT.0 / 3, EXTENT.1 / 3);
        let Some(cell) = grid.get_mut((x / w + 3 * (y / h)) as usize) else { return };
        // Nearest pixel centre in each screen third. Row order breaks ties.
        let dx = (2 * (x % w) + 1) as i32 - w as i32;
        let dy = (2 * (y % h) + 1) as i32 - h as i32;
        let distance2 = dx * dx + dy * dy;
        if cell.is_none_or(|p| distance2 < p.distance2) {
            *cell = Some(Hit { distance2, xy: [x, y], key, d32 });
        }
    }

    fn publish(&self, result: &mut Value, slots: &[[u32; 4]]) {
        let Some(rows) = result["by_object"].as_array() else { return };
        let mut samples = Vec::new();
        for (target, grid) in self.selected.targets.iter().zip(&self.cells) {
            for (cell, hit) in grid.iter().enumerate() {
                let Some(hit) = hit else { continue };
                // Already checked against the issued command and material key.
                let [id, material, cluster, _] = slots[((hit.key >> 8) - 1) as usize];
                let Some(row) = rows.iter().find(|r| r["object_id"] == id) else { continue };
                let source = &row["cluster_source"];
                if row["lod_group"] != target.group || row["role"] != "kit_near"
                    || source["path"] != "camera_bank" || source["roster_owner"] != target.tile
                    || source["selection"]["serial"].as_u64().is_none()
                    || source["selection"]["serial"] != source["capture_serial"]
                {
                    continue;
                }
                samples.push(json!({
                    "source_id":target.source,"lod_group":target.group,"tile_index":target.tile,
                    "object_id":id,"capture_serial":source["capture_serial"],
                    "cell":cell,"xy":hit.xy,"material_key":hit.key,
                    "slot_material_id":material,"cluster":cluster,
                    "camera_d32":hit.d32,"camera_d32_bits":hit.d32.to_bits(),
                }));
            }
        }
        if !samples.is_empty() {
            result["kit_winners"] = json!({
                "state":"measured","scope":"near_kit_early_opaque_camera_d32_retained_after_rest",
                "shot_frame":self.selected.frame,"camera":self.selected.view,
                "grid":[3,3],"origin":"top_left","samples":samples,
                "equal_depth_replacements_excluded":false,
                "source_triangle_or_final_colour_proven":false,
            });
        }
    }
}

#[test]
fn kit_winner_grid_is_bounded_and_excludes_glass() {
    let selected = Selected {
        frame: 96, view: json!({}),
        targets: vec![Target { source: "123".into(), group: 31, tile: 99 }],
    };
    let mut picks = Picks::new(&selected, 2);
    let mut o = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 0, 3, 0);
    o.lod_role = crate::scene::LOD_KIT_NEAR;
    o.lod_group = 31;
    picks.bind(0, &o);
    o.far_index_count = crate::kit::GLASS_PART_MARK;
    picks.bind(1, &o);
    picks.retain(1, 0, 512, 0.5);
    picks.retain(0, 1920 * 400 + 700, 256, 0.4);
    picks.retain(0, 1920 * 540 + 960, 1024, 0.3);
    picks.retain(0, 1920 * 1080 - 1, 1280, 0.2);
    let cells = &picks.cells[0];
    assert_eq!(cells.iter().flatten().count(), 2);
    assert_eq!(cells[4].unwrap().key, 1024);
    assert_eq!(cells[8].unwrap().xy, [1919, 1079]);
}

pub(super) struct Sample<'a> {
    pub(super) slots: &'a [[u32; 4]],
    pub(super) objects: u32,
    pub(super) geometry: &'a Value,
    pub(super) commands: &'a [u8],
    pub(super) plan: &'a CopyPlan,
    pub(super) owners: &'a [u8],
    pub(super) pixels: &'a [u8],
    pub(super) depth: &'a [u8],
}

impl Sample<'_> {
    #[cfg(test)]
    pub(super) fn measure(&self) -> Check<Value> {
        self.measure_with_keys(None, None, &[])
    }

    #[cfg(test)]
    fn measure_with_keys(
        &self,
        keys: Option<&[u8]>,
        roster: Option<&Value>,
        banks: &[crate::cluster_draw::kit::CapturedBank],
    ) -> Check<Value> {
        self.measure_with_depth(keys, roster, banks, None)
    }

    #[cfg(test)]
    fn measure_with_depth(
        &self,
        keys: Option<&[u8]>,
        roster: Option<&Value>,
        banks: &[crate::cluster_draw::kit::CapturedBank],
        post_rest: Option<&[u8]>,
    ) -> Check<Value> {
        self.measure_selected(keys, roster, banks, post_rest, None)
    }

    pub(super) fn measure_selected(
        &self,
        keys: Option<&[u8]>,
        roster: Option<&Value>,
        banks: &[crate::cluster_draw::kit::CapturedBank],
        post_rest: Option<&[u8]>,
        selected: Option<&Selected>,
    ) -> Check<Value> {
        let scene = self.plan.scene;
        let data = self.owners;
        if data.len() as u64 != self.plan.bytes || scene > self.objects {
            return Err("incomplete_owner_readback");
        }
        if [word(data, 0)?, word(data, 1)?] == [0, 0] {
            return Err("visibility_bypassed");
        }
        if [word(data, 0)?, word(data, 1)?] != [scene, EXTENT.0] {
            return Err("invalid_owner_header");
        }
        if self.geometry["counter_above_bound"] != 0 {
            return Err("indirect_limit_exceeded");
        }

        let (counters, rest) = self
            .commands
            .split_at_checked(COUNTER_WORDS * 4)
            .ok_or("missing_counters")?;
        let stride = size_of::<GpuObject>();
        let (objects, mut lists) = rest
            .split_at_checked(self.objects as usize * stride)
            .ok_or("missing_object_table")?;
        let mut parents = BTreeMap::<u32, Parent>::new();
        for slot in self.slots {
            let p = parents.entry(slot[0]).or_insert_with(|| Parent {
                cluster_min: slot[2],
                ..Default::default()
            });
            p.capacity += 128;
            p.cluster_min = p.cluster_min.min(slot[2]);
            p.cluster_max = p.cluster_max.max(slot[2]);
        }
        let prefix = self.plan.sparse.as_ref().map_or(scene as usize, Vec::len);
        let mut logical = 2 + scene as usize;
        let mut physical = 2 + prefix;
        let mut routed = 0;
        let mut groups = Vec::<(u32, u32, Counts)>::new();
        let mut picks = selected
            .filter(|_| keys.is_some() && post_rest.is_some())
            .map(|s| Picks::new(s, parents.len()));
        for (ordinal, (&id, p)) in parents.iter_mut().enumerate() {
            p.ordinal = ordinal;
            let pointer = if let Some(ids) = &self.plan.sparse {
                if ids.get(ordinal) != Some(&id) {
                    return Err("bad_sparse_pointer");
                }
                ordinal
            } else {
                id as usize
            };
            let first = word(data, 2 + pointer)? as usize;
            if first != 0 {
                if first != logical {
                    return Err("wrong_owner_range");
                }
                p.first = physical;
                routed += 1;
            }
            let at = id as usize * stride;
            let o = bytemuck::try_pod_read_unaligned::<GpuObject>(
                objects.get(at..at + stride).ok_or("missing_object")?,
            )
            .map_err(|_| "invalid_object")?;
            if let Some(picks) = &mut picks {
                picks.bind(ordinal, &o);
            }
            p.group = groups
                .iter()
                .position(|(kind, lod, _)| (*kind, *lod) == (o.object_kind(), o.lod_role))
                .unwrap_or_else(|| {
                    groups.push((o.object_kind(), o.lod_role, Counts::default()));
                    groups.len() - 1
                });
            logical += p.capacity;
            physical += p.capacity;
        }
        if physical * 4 != data.len()
            || data[8..8 + prefix * 4]
                .chunks_exact(4)
                .filter(|b| *b != [0; 4])
                .count()
                != routed
        {
            return Err("orphan_owner_pointer");
        }
        let mut faces = self
            .slots
            .iter()
            .map(|slot| Faces {
                parent: parents[&slot[0]].ordinal,
                ..Default::default()
            })
            .collect::<Vec<_>>();
        // Dense counters keep the full-resolution walk free of object-map
        // lookups. Reduce them to totals only after validating every key.
        let mut counts: Vec<Counts> = parents.values().map(|_| Counts::default()).collect();
        let lanes = self.geometry["lanes"].as_array().ok_or("missing_lanes")?;
        for (lane_id, lane) in lanes.iter().enumerate() {
            let number = |name: &str| {
                lane[name]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or("invalid_lane")
            };
            let bound = number("issued_slots")?;
            let counter = word(counters, number("word")?)? as usize;
            if counter > bound
                || bound > self.objects as usize
                || counter != number("counter")?
                || lane["nonempty_after_counter"] != 0
            {
                return Err("unreliable_indirect_count");
            }
            let (commands, tail) = lists
                .split_at_checked(bound * DRAW_ARGS_BYTES as usize)
                .ok_or("short_command_list")?;
            lists = tail;
            for raw in commands
                .chunks_exact(DRAW_ARGS_BYTES as usize)
                .take(counter)
            {
                let [n, instances, first, base, id] =
                    bytemuck::try_pod_read_unaligned::<[u32; 5]>(raw)
                        .map_err(|_| "invalid_command")?;
                if n == 0 || instances == 0 {
                    continue;
                }
                let Some(p) = parents.get_mut(&id).filter(|p| p.first != 0) else {
                    // Stock opaque draws can share a kind and even an object
                    // with the roster. A current nonzero pointer is mandatory.
                    continue;
                };
                let at = id as usize * stride;
                let o = bytemuck::try_pod_read_unaligned::<GpuObject>(&objects[at..at + stride])
                    .map_err(|_| "invalid_object")?;
                let count = (n / 3) as usize;
                if p.lane.is_some()
                    || instances != 1
                    || n % 3 != 0
                    || n > o.index_count
                    || count > p.capacity
                    || o.copy != 0
                    || o.kind != o.object_kind()
                    || base as i32 != o.base_vertex
                    || first
                        < o.first_index
                            .checked_add(o.index_count)
                            .ok_or("source_range_overflow")?
                {
                    return Err("invalid_virtualized_command");
                }
                p.lane = Some(lane_id);
                counts[p.ordinal].draws = 1;
                counts[p.ordinal].faces = count;
                for i in p.first..p.first + count {
                    let key = word(data, i)?;
                    let at = (key >> 8).checked_sub(1).ok_or("empty_face_key")? as usize;
                    let slot = self.slots.get(at).ok_or("invalid_slot")?;
                    let material_ok = if o.kind == ObjectKind::Kit as u32 {
                        slot[1].checked_sub(o.material).is_some_and(|m| m <= 255)
                    } else {
                        slot[1] == o.material
                    };
                    if slot[0] != id || !material_ok || key & 255 >= 128 {
                        return Err("mismatched_face_owner");
                    }
                    let mask = 1u128 << (key & 127);
                    if faces[at].issued & mask != 0 {
                        return Err("duplicate_issued_face");
                    }
                    faces[at].issued |= mask;
                }
            }
        }
        if !lists.is_empty() {
            return Err("unexpected_command_tail");
        }

        if self.pixels.len() % 8 != 0 || self.pixels.len() != self.depth.len() * 2 {
            return Err("bad_depth_extent");
        }
        if keys.is_some_and(|data| data.len() != self.depth.len()) {
            return Err("bad_shaded_extent");
        }
        // Invalid auxiliary evidence must not discard a valid early capture
        // or expose partial retention counts from the start of the image.
        let mut later = match post_rest {
            None => Err("missing_post_rest_depth"),
            Some(d) if d.len() != self.depth.len() => Err("bad_post_rest_extent"),
            Some(d) => Ok(d),
        };
        let mut clear = 0usize;
        for (pixel, (raw, z)) in self
            .pixels
            .chunks_exact(8)
            .zip(self.depth.chunks_exact(4))
            .enumerate()
        {
            let shaded_key = match keys {
                Some(data) => word(data, pixel)?,
                None => 0,
            };
            if raw == [0; 8] {
                if shaded_key != 0 {
                    return Err("shaded_without_raster");
                }
                clear += 1;
                continue;
            }
            let key = u32::from_le_bytes(raw[..4].try_into().unwrap());
            let at = (key >> 8).checked_sub(1).ok_or("bad_pixel_slot")? as usize;
            let f = faces.get_mut(at).ok_or("bad_pixel_slot")?;
            let raster = f32::from_le_bytes(raw[4..].try_into().unwrap());
            let camera = f32::from_le_bytes(z.try_into().unwrap());
            if key & 255 >= 128 || !(0.0..=1.).contains(&raster) || !(0.0..=1.).contains(&camera) {
                return Err("invalid_pixel");
            }
            let mask = 1u128 << (key & 127);
            f.seen |= mask;
            let c = &mut counts[f.parent];
            if shaded_key != 0 {
                if shaded_key != key || f.issued & mask == 0 || camera == 0. {
                    return Err("invalid_shaded_face");
                }
                f.shaded += 1;
                c.shaded += 1;
                c.shaded_depth_matches += usize::from(camera.to_bits() == raster.to_bits());
                if let Ok(data) = later {
                    // Both values come from the camera D32. The virtualized
                    // raster can differ by one ULP even for the winning face.
                    let depth = f32::from_bits(word(data, pixel)?);
                    if !(camera..=1.).contains(&depth) {
                        later = Err("invalid_or_receding_post_rest_depth");
                    } else if depth.to_bits() == camera.to_bits() {
                        c.retained += 1;
                        if let Some(picks) = &mut picks {
                            picks.retain(f.parent, pixel, shaded_key, camera);
                        }
                    }
                }
            }
            if f.issued & mask == 0 {
                c.unissued += 1;
            } else if camera.to_bits() == raster.to_bits() {
                c.equal += 1;
                c.zero_equal += usize::from(camera == 0.);
            } else if camera > raster {
                // Reversed Z. Larger D32 is nearer the eye.
                c.closer += 1;
            } else {
                c.farther += 1;
            }
        }
        if faces.iter().any(|f| f.issued & !f.seen != 0) {
            return Err("issued_face_without_winner");
        }
        let mut totals = Counts::default();
        let mut lane_counts: Vec<_> = lanes.iter().map(|_| Counts::default()).collect();
        for p in parents.values() {
            let c = &counts[p.ordinal];
            if let Some(lane) = p.lane {
                if c.shaded != 0 && !matches!(lanes[lane]["word"].as_u64(), Some(0 | 28 | 22)) {
                    return Err("shaded_outside_ownership_lane");
                }
                lane_counts[lane].add(c);
            } else if c.shaded != 0 {
                return Err("shaded_without_lane");
            }
            totals.add(c);
            groups[p.group].2.add(c);
        }
        groups.sort_unstable_by_key(|(kind, lod, _)| (*kind, *lod));
        let rows = groups
            .into_iter()
            .map(|(kind, lod, c)| {
                let mut row = c.report(keys.is_some());
                row["kind"] = json!(kind);
                row["lod_role"] = json!(lod);
                row["name"] = json!(match kind {
                    x if x == ObjectKind::Kit as u32 => "kit",
                    x if x == ObjectKind::Building as u32 => "building",
                    x if x == ObjectKind::Model as u32 => "model",
                    x if x == ObjectKind::Landmark as u32 => "landmark",
                    _ => "other",
                });
                row
            })
            .collect::<Vec<_>>();
        let mut result = json!({
            "state":"measured", "scope":"early_opaque_city", "by_kind_role":rows,
            "totals":totals.report(keys.is_some()), "clear_pixels":clear, "pixels":self.pixels.len()/8,
            "owner_prefix":if self.plan.sparse.is_some(){"slot_parents"}else{"full_scene"},
            "command_row_export_truncated": self.geometry["coverage"]["overflow"],
            "uses_raw_indirect_commands":true, "final_shaded_pixels":keys.map(|_| totals.shaded),
            "equal_depth_ties_unresolved":keys.is_none() && totals.equal!=0, "late_pass_included":false
        });
        if keys.is_some() {
            result["pixel_source"] = json!("early_opaque_city_material_r32uint");
            result["depth_comparison"] = json!("independent_reversed_d32_histogram");
            result["issued_minus_shaded_pixels"] = json!(totals.issued_pixels() - totals.shaded);
            result["by_lane"] = json!(lanes.iter().zip(lane_counts).map(|(lane,c)| json!({
                "name":lane["name"], "word":lane["word"],
                "issued_draws":c.draws, "issued_faces":c.faces,
                "issued_winner_pixels":c.issued_pixels(),
                "issued_minus_shaded_pixels":c.issued_pixels()-c.shaded,
                "final_shaded_pixels":c.shaded, "shaded_depth_matches":c.shaded_depth_matches,
                "shaded_depth_mismatches":c.shaded-c.shaded_depth_matches,
            })).collect::<Vec<_>>());
            for (slot, face) in self.slots.iter().zip(&faces) {
                if face.shaded == 0 {
                    continue;
                }
                let p = parents.get_mut(&slot[0]).ok_or("missing_shaded_parent")?;
                p.shaded_slots.push(ShadedSlot {
                    cluster: slot[2],
                    required_triangles: slot[3]
                        .checked_add(128 - face.issued.leading_zeros())
                        .ok_or("bad_slot_offset")?,
                    pixels: face.shaded,
                });
            }
            result["post_rest"] = match later {
                Ok(_) => json!({
                    "state":"measured", "scope":"early_shaded_after_city_rest",
                    "comparison":"same_attachment_reversed_d32_bits",
                    "depth_retained_pixels":totals.retained,
                    "depth_occluded_pixels":totals.shaded - totals.retained,
                    "equal_depth_replacements_excluded":false,
                    "final_color_ownership":false,
                }),
                Err(reason) => json!({"state":"unavailable", "reason":reason}),
            };
            objects::export(&mut result, &parents, &counts, objects, lanes, roster, banks, later.is_ok())?;
            if let (Some(keys), Ok(_)) = (keys, later) {
                if let Some(picks) = picks {
                    picks.publish(&mut result, self.slots);
                }
                let extra = stable::describe(&result, keys, self.slots, banks);
                result["replay_identity"] = json!(extra);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::LOD_KIT_MID;

    fn bytes(o: &[GpuObject], draws: &[[u32; 5]]) -> Vec<u8> {
        let mut counters = [0u32; COUNTER_WORDS];
        counters[0] = draws.len() as u32;
        let mut out = bytemuck::cast_slice(&counters).to_vec();
        out.extend_from_slice(bytemuck::cast_slice(o));
        out.extend_from_slice(bytemuck::cast_slice(draws));
        out
    }

    fn report(n: usize) -> Value {
        json!({
            "counter_above_bound":0,
            "coverage":{"overflow":n>4096},
            "lanes":[{"word":0,"counter":n,"issued_slots":n,"nonempty_after_counter":0}],
        })
    }

    #[test]
    fn post_rest_depth_uses_material_winners_and_fails_closed() {
        let kit = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 0, 3, 0);
        let args = bytes(&[kit], &[[3, 1, 100, 0, 0]]);
        let geometry = report(1);
        let slots = [[0, kit.material, 0, 0]];
        let plan = CopyPlan::new(1, &slots, u64::MAX).unwrap();
        let mut owners = [0u32; 3 + 128];
        owners[..4].copy_from_slice(&[1, 1920, 3, 256]);
        let z = 0.5f32;
        let nearer = f32::from_bits(z.to_bits() + 1);
        let pixels = [[256u32, z.to_bits()]; 3];
        let depth = [nearer, z, z];
        let keys = [256u32, 256, 0];
        let sample = Sample {
            slots: &slots,
            objects: 1,
            geometry: &geometry,
            commands: &args,
            plan: &plan,
            owners: bytemuck::cast_slice(&owners),
            pixels: bytemuck::cast_slice(&pixels),
            depth: bytemuck::cast_slice(&depth),
        };
        let compare = |after: Option<&[f32]>| {
            sample.measure_with_depth(
                Some(bytemuck::cast_slice(&keys)), None, &[], after.map(bytemuck::cast_slice),
            ).unwrap()
        };
        // The third pixel has equal depth but no early material key.
        let hit = compare(Some(&[nearer, nearer, z]));
        assert_eq!(hit["post_rest"]["depth_retained_pixels"], 1);
        assert_eq!(hit["post_rest"]["depth_occluded_pixels"], 1);
        assert_eq!(hit["by_object"][0]["post_rest_depth_retained_pixels"], 1);
        assert_eq!(hit["by_object"][0]["post_rest_depth_occluded_pixels"], 1);
        assert_eq!(hit["late_pass_included"], false);
        for invalid in [
            None,
            Some(&[nearer, z][..]),
            Some(&[z, z, z][..]),
            Some(&[nearer, f32::NAN, z][..]),
            Some(&[nearer, 1.1, z][..]),
        ] {
            let v = compare(invalid);
            assert_eq!(v["post_rest"]["state"], "unavailable");
            assert!(v["by_object"][0]["post_rest_depth_retained_pixels"].is_null());
            assert_eq!(v["final_shaded_pixels"], 2);
        }
        assert_eq!(
            sample.measure_with_depth(Some(bytemuck::cast_slice(&[512u32, 256, 0])), None,
                &[], Some(bytemuck::cast_slice(&depth))),
            Err("invalid_shaded_face")
        );
    }

    #[test]
    fn issued_coverage_excludes_stock_draws_and_distinguishes_reverse_depth() {
        let mut kit = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 40, 30, -1);
        kit.lod_role = LOD_KIT_MID;
        kit.material = 700;
        let ordinary = GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 10, 3, 0);
        let slots = [[1, 702, 12, 0], [0, 0, 3, 0]];
        let plan = CopyPlan::new(2, &slots, 1040).unwrap();
        let mut owners = vec![0u32; 4 + 256];
        owners[..4].copy_from_slice(&[2, 1920, 0, 132]);
        owners[4] = 512; // stale data for an ordinary draw
        owners[132] = 256;
        let pixel = |key: u32| [key, 0.5f32.to_bits()];
        let pixels = [pixel(256), pixel(256), pixel(256), pixel(512), [0, 0]];
        let depth = [0.5f32, 0.8, 0.4, 0.5, 0.];
        let args = bytes(
            &[ordinary, kit],
            &[[3, 1, 10, 0, 0], [3, 1, 100, (-1i32) as u32, 1]],
        );
        let geometry = report(2);
        let measure = |owner: &[u32]| {
            Sample {
                plan: &plan,
                owners: bytemuck::cast_slice(owner),
                slots: &slots,
                objects: 2,
                geometry: &geometry,
                commands: &args,
                pixels: bytemuck::cast_slice(&pixels),
                depth: bytemuck::cast_slice(&depth),
            }
            .measure()
        };
        let value = measure(&owners).unwrap();
        let rows = &value["by_kind_role"];
        assert_eq!(rows[0]["name"], "building");
        assert_eq!(rows[0]["issued_winner_pixels"], 0);
        assert_eq!(rows[0]["unissued_winner_pixels"], 1);
        assert_eq!(rows[1]["name"], "kit");
        assert_eq!(rows[1]["lod_role"], LOD_KIT_MID);
        assert_eq!(rows[1]["depth_matched_pixels"], 1);
        assert_eq!(rows[1]["occluded_pixels"], 1);
        assert_eq!(rows[1]["camera_farther_pixels"], 1);
        assert_eq!(value["totals"]["issued_winner_pixels"], 3);
        assert_eq!(value["equal_depth_ties_unresolved"], true);
        assert!(value["final_shaded_pixels"].is_null());
        owners[132] = 512;
        assert_eq!(measure(&owners), Err("mismatched_face_owner"));
        owners[132] = 257;
        assert_eq!(measure(&owners), Err("issued_face_without_winner"));
        owners[..2].fill(0);
        assert_eq!(measure(&owners), Err("visibility_bypassed"));
    }

    #[test]
    fn issued_coverage_survives_winner_and_command_export_limits() {
        let n = 4097u32;
        let slots = (0..n.div_ceil(128))
            .map(|i| [1, 0, i, 0])
            .collect::<Vec<_>>();
        let plan = CopyPlan::new(2, &slots, u64::MAX).unwrap();
        let mut owners = vec![0u32; plan.bytes as usize / 4];
        owners[..4].copy_from_slice(&[2, 1920, 0, 4]);
        let pixels = (0..n)
            .map(|i| {
                let key = ((i / 128 + 1) << 8) | i % 128;
                owners[4 + i as usize] = key;
                [key, 0.5f32.to_bits()]
            })
            .collect::<Vec<_>>();
        let depths = vec![0.5f32; pixels.len()];
        let model = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 3 * n, 0);
        let mut draws = vec![[3, 1, 0, 0, 0]; 4096];
        draws.push([3 * n, 1, 3 * n, 0, 1]);
        let object_count = draws.len() as u32;
        let args = bytes(&vec![model; object_count as usize], &draws);
        let geometry = report(draws.len());
        let value = Sample {
            plan: &plan,
            owners: bytemuck::cast_slice(&owners),
            slots: &slots,
            objects: object_count,
            geometry: &geometry,
            commands: &args,
            pixels: bytemuck::cast_slice(&pixels),
            depth: bytemuck::cast_slice(&depths),
        }
        .measure()
        .unwrap();
        assert_eq!(value["command_row_export_truncated"], true);
        assert_eq!(value["totals"]["issued_draws"], 1);
        assert_eq!(value["totals"]["issued_faces"], n);
        assert_eq!(value["totals"]["depth_matched_pixels"], n);
        assert_eq!(value["by_kind_role"][0]["name"], "model");
    }

    #[test]
    fn issued_coverage_sparse_face_words_remain_in_the_gpu_namespace() {
        let o = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 0, 3, 0);
        let args = bytes(&[o; 20], &[[3, 1, 70, 0, 19]]);
        let plan = CopyPlan {
            scene: 20,
            bytes: (3 + 128) * 4,
            sparse: Some(vec![19]),
        };
        let slots = [[19, o.material, 14, 0]];
        let mut owners = [0u32; 131];
        owners[..4].copy_from_slice(&[20, 1920, 22, 256]);
        let geometry = report(1);
        let data = |words: &[u32]| {
            Sample {
                slots: &slots,
                objects: 20,
                plan: &plan,
                commands: &args,
                geometry: &geometry,
                owners: bytemuck::cast_slice(words),
                pixels: bytemuck::cast_slice(&[256u32, 0]),
                depth: &[0; 4],
            }
            .measure()
        };
        assert_eq!(data(&owners).unwrap()["totals"]["zero_depth_matches"], 1);
        owners[2] = 3;
        assert_eq!(data(&owners), Err("wrong_owner_range"));
    }

    #[test]
    fn issued_coverage_sparse_prefix_has_a_fixed_copy_ceiling() {
        let max = MAX_OWNER_BYTES / 4;
        let scene = max as u32;
        let slots = [[scene - 1, 3, 0, 0], [6, 5, 9, 0], [6, 5, 10, 0]];
        let plan = CopyPlan::new(scene, &slots, MAX_OWNER_BYTES + 8 + 3 * 512).unwrap();
        assert_eq!(plan.sparse, Some(vec![6, scene - 1]));
        assert_eq!(plan.bytes, 16 + 3 * 512);
        assert!(CopyPlan::new(scene, &slots, MAX_OWNER_BYTES).is_err());
        assert!(CopyPlan::new(scene, &vec![[6, 5, 9, 0]; 8192], u64::MAX).is_err());
    }

    #[test]
    fn material_keys_resolve_equal_depth_per_lane_and_kind() {
        let mut kit = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 0, 3, 0);
        kit.lod_role = LOD_KIT_MID;
        let landmark = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 3, 3, 0);
        let slots = [[0, kit.material, 0, 0], [1, landmark.material, 1, 0]];
        let plan = CopyPlan::new(2, &slots, 1040).unwrap();
        let mut owners = [0u32; 260];
        owners[..5].copy_from_slice(&[2, 1920, 4, 132, 256]);
        owners[132] = 512;
        let mut args = bytes(&[kit, landmark], &[[3, 1, 100, 0, 0], [3, 1, 103, 0, 1]]);
        for (word, count) in [(0, 0u32), (28, 1), (22, 1)] {
            args[4 * word..4 * word + 4].copy_from_slice(&count.to_le_bytes());
        }
        let mut geometry = report(1);
        geometry["lanes"] = json!([
            {"word":28,"name":"general_near","counter":1,"issued_slots":1,"nonempty_after_counter":0},
            {"word":22,"name":"landmark","counter":1,"issued_slots":1,"nonempty_after_counter":0},
        ]);
        let hit = |id: u32| [id, 0.5f32.to_bits()];
        let pixels = [hit(256), hit(256), hit(512), hit(512), hit(513), [0, 0]];
        let depth = [0.5f32, 0.5, 0.5, 0.75, 0.5, 0.];
        let sample = Sample {
            slots: &slots,
            objects: 2,
            plan: &plan,
            geometry: &geometry,
            commands: &args,
            owners: bytemuck::cast_slice(&owners),
            pixels: bytemuck::cast_slice(&pixels),
            depth: bytemuck::cast_slice(&depth),
        };
        let measure =
            |keys: &[u32]| sample.measure_with_keys(Some(bytemuck::cast_slice(keys)), None, &[]);
        let result = measure(&[0, 256, 512, 0, 0, 0]).unwrap();
        assert_eq!(result["totals"]["depth_matched_pixels"], 3);
        assert_eq!(result["final_shaded_pixels"], 2);
        assert_eq!(result["equal_depth_ties_unresolved"], false);
        for i in 0..2 {
            assert_eq!(result["by_lane"][i]["final_shaded_pixels"], 1);
            assert_eq!(result["by_kind_role"][i]["final_shaded_pixels"], 1);
        }
        let stock = measure(&[0; 6]).unwrap();
        assert_eq!(stock["final_shaded_pixels"], 0);
        assert_eq!(measure(&[0; 5]), Err("bad_shaded_extent"));
        assert_eq!(measure(&[512, 0, 0, 0, 0, 0]), Err("invalid_shaded_face"));
        assert_eq!(measure(&[0, 0, 0, 0, 513, 0]), Err("invalid_shaded_face"));
        assert_eq!(measure(&[0, 0, 0, 0, 0, 256]), Err("shaded_without_raster"));
    }

    #[test]
    fn rigid_camera_landmark_selection_requires_same_frame_material_winners() {
        use crate::{
            cluster_draw::kit::CapturedBank,
            cluster_geometry::{Cluster, MISSING},
            scene::{LOD_ALWAYS, LOD_LANDMARK_FAR, LOD_LANDMARK_NEAR},
        };
        use bytemuck::Zeroable;

        let mut mark = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        let slots = [[1, mark.material, 40, 0]];
        let plan = CopyPlan::new(2, &slots, u64::MAX).unwrap();
        let mut owners = [0u32; 4 + 128];
        owners[..5].copy_from_slice(&[2, 1920, 0, 4, 256]);
        let z = 0.5f32;
        let pixels = [[256u32, z.to_bits()]; 3];
        let depths = [z; 3];
        let keys = [256u32, 256, 0];
        let lane_word = 22;
        let mut geometry = report(1);
        geometry["lanes"] = json!([
            {"word":lane_word,"name":"landmark","counter":1,"issued_slots":1,"nonempty_after_counter":0}
        ]);
        let mut roster = json!({
            "camera":true, "capture_serial":6, "static_clusters":40, "bank_clusters":176, "banks":1,
            "active":[{"bank":0,"object":1,"source":"Landmark","clusters":1,"pages":0,
                      "tile":1,"first_serial":4}]
        });
        let mut bank = CapturedBank {
            object: 1, first_serial: 4, serial: 6, cluster_base: 40, exact_replay: true,
            exact_order: crate::cluster_draw::kit::ReplayOrder::capture(&[0, 3, 6, 9]),
            clusters: vec![Cluster {
                page: MISSING, coarse_count: 12, ..Cluster::zeroed()
            }].into(),
            slots: Box::default(),
        };
        let read = |o: GpuObject, r: &Value, b: &CapturedBank, keys: &[u32]| {
            let mut args = bytes(&[o; 2], &[[3, 1, 100, 0, 1]]);
            args[..4].fill(0);
            args[4 * lane_word..4 * (lane_word + 1)].copy_from_slice(&1u32.to_le_bytes());
            Sample {
                slots: &slots,
                objects: 2,
                plan: &plan,
                geometry: &geometry,
                commands: &args,
                owners: bytemuck::cast_slice(&owners),
                pixels: bytemuck::cast_slice(&pixels),
                depth: bytemuck::cast_slice(&depths),
            }
            .measure_with_keys(Some(bytemuck::cast_slice(keys)), Some(r), std::slice::from_ref(b))
            .unwrap()
        };
        for role in [LOD_ALWAYS, LOD_LANDMARK_NEAR] {
            mark.lod_role = role;
            let hit = read(mark, &roster, &bank, &keys);
            let row = &hit["by_object"][0];
            let source = &row["cluster_source"];
            assert_eq!(row["object_id"], 1);
            assert_eq!(row["kind"], ObjectKind::Landmark as u32);
            assert_eq!(row["word"], lane_word);
            assert_eq!(row["final_shaded_pixels"], 2);
            assert_eq!(source["path"], "camera_bank");
            assert_eq!(source["selection"]["serial"], 6);
            assert_eq!(source["selection"]["exact_replay_pixels"], 2);
            assert_eq!(source["selection"]["fine_page_pixels"], 0);
            assert_eq!(hit["object_export"]["unresolved_exported_sources"], 0);
            assert_eq!(hit["object_export"]["shaded_camera_bank_objects"], 1);
            assert_eq!(hit["object_export"]["unavailable_camera_selection_objects"], 0);
        }

        // An issued winner can lose every material pixel. Registration
        // alone does not establish selection or shading.
        let stock = read(mark, &roster, &bank, &[0; 3]);
        assert_eq!(stock["by_object"][0]["issued_winner_pixels"], 3);
        assert_eq!(stock["final_shaded_pixels"], 0);
        assert!(stock["by_object"][0]["cluster_source"]["selection"].is_null());
        assert_eq!(stock["object_export"]["shaded_camera_bank_objects"], 0);

        // A stale generation cannot relabel the already-issued draw.
        bank.serial = 5;
        let stale = read(mark, &roster, &bank, &keys);
        assert_eq!(stale["final_shaded_pixels"], 2);
        assert!(stale["by_object"][0]["cluster_source"]["selection"].is_null());
        assert_eq!(stale["object_export"]["unavailable_camera_selection_shaded_pixels"], 2);
        bank.serial = 6;
        bank.exact_replay = false;
        bank.exact_order = None;
        let not_replay = read(mark, &roster, &bank, &keys);
        assert!(not_replay["by_object"][0]["cluster_source"]["selection"].is_null());
        assert_eq!(not_replay["object_export"]["unavailable_camera_selection_objects"], 1);
        bank.exact_replay = true;
        bank.exact_order = crate::cluster_draw::kit::ReplayOrder::capture(&[0, 3, 6, 9]);

        for (field, bad) in [
            ("source", json!("Model")),
            ("object", json!(0)),
            ("tile", json!(0)),
            ("pages", json!(1)),
        ] {
            let current = std::mem::replace(&mut roster["active"][0][field], bad);
            let mismatched = read(mark, &roster, &bank, &keys);
            assert_eq!(mismatched["final_shaded_pixels"], 2);
            assert_eq!(mismatched["by_object"][0]["cluster_source"]["path"], "unavailable");
            assert_eq!(mismatched["object_export"]["unresolved_exported_sources"], 1);
            roster["active"][0][field] = current;
        }
        for unsupported in [
            GpuObject { lod_role: LOD_LANDMARK_FAR, ..mark },
            GpuObject { far_first_index: 1, ..mark },
            GpuObject { kind: ObjectKind::LandmarkNoShadow as u32, ..mark },
        ] {
            let rejected = read(unsupported, &roster, &bank, &keys);
            assert_eq!(
                rejected["by_object"][0]["cluster_source"]["reason"], "invalid_camera_kind"
            );
            assert_eq!(rejected["object_export"]["unresolved_exported_sources"], 1);
        }
    }

    #[test]
    fn one_ulp_nearer_is_still_shaded_and_object_rows_follow_current_banks() {
        // Indirect order, slot ID and GPU object ID intentionally disagree.
        let part = |kind, role, first| {
            let mut o = GpuObject::new(kind, [0.; 3], [1.; 3], first, 6, 0);
            o.lod_role = role;
            o.lod_group = 31;
            o.material = 90;
            o
        };
        let objects = [
            part(ObjectKind::Building, crate::scene::LOD_KIT_BOX, 0),
            part(ObjectKind::Kit, LOD_KIT_MID, 6),
            part(ObjectKind::Kit, crate::scene::LOD_KIT_NEAR, 12),
        ];
        let args = bytes(
            &objects,
            &[[3, 1, 100, 0, 1], [6, 1, 103, 0, 2], [3, 1, 109, 0, 0]],
        );
        let slots = [
            [2, 91, 148, 0],
            [1, 92, 20, 0],
            [0, 90, 8, 0],
            [2, 93, 149, 0],
        ];
        let plan = CopyPlan::new(3, &slots, u64::MAX).unwrap();
        let mut owners = [0u32; 5 + 4 * 128];
        owners[..6].copy_from_slice(&[3, 1920, 5, 133, 261, 768]);
        owners[133] = 512;
        owners[261..263].copy_from_slice(&[256, 1024]);
        let z = 0.5f32;
        let pixels = [256u32, 256, 512, 768, 1024].map(|id| [id, z.to_bits()]);
        let depths = [f32::from_bits(z.to_bits() + 1), z, z, z, z];
        let keys = [256u32, 0, 512, 0, 1024];
        let geometry = report(3);
        let sample = Sample {
            slots: &slots,
            objects: 3,
            plan: &plan,
            geometry: &geometry,
            commands: &args,
            owners: bytemuck::cast_slice(&owners),
            pixels: bytemuck::cast_slice(&pixels),
            depth: bytemuck::cast_slice(&depths),
        };
        let legacy = sample.measure().unwrap();
        assert_eq!(legacy["totals"]["occluded_pixels"], 1);
        assert!(legacy.get("by_object").is_none());
        let mut roster = json!({
            "static_clusters":20, "bank_clusters":128, "banks":2, "camera":true,
            "active":[
                {"bank":0,"object":1,"source":"Kit","clusters":1,"first_serial":7,"tile":87},
                {"bank":1,"object":2,"source":"Kit","clusters":2,"first_serial":9,"tile":99}
            ]
        });
        let read = |roster: &Value| {
            sample
                .measure_with_keys(Some(bytemuck::cast_slice(&keys)), Some(roster), &[])
                .unwrap()
        };
        let result = read(&roster);
        for row in [&result["totals"], &result["by_lane"][0]] {
            assert_eq!(row["issued_winner_pixels"], 5);
            assert_eq!(row["final_shaded_pixels"], 3);
            assert_eq!(row["issued_minus_shaded_pixels"], 2);
            assert_eq!(row["shaded_depth_mismatches"], 1);
            assert!(row.get("occluded_pixels").is_none());
        }
        assert_eq!(result["totals"]["camera_nearer_pixels"], 1);
        let rows = &result["by_object"];
        for (n, (id, name)) in [(2, "kit_near"), (1, "kit_mid"), (0, "kit_box")]
            .into_iter()
            .enumerate()
        {
            assert_eq!(rows[n]["object_id"], id);
            assert_eq!(rows[n]["role"], name);
            assert_eq!(rows[n]["lod_group"], 31);
            assert_eq!(rows[n]["final_shaded_pixels"], id);
            assert_eq!(rows[n]["object_sha256"].as_str().unwrap().len(), 64);
        }
        assert_eq!(rows[0]["cluster_source"]["path"], "camera_bank");
        assert_eq!(rows[0]["cluster_source"]["bank"], 1);
        assert_eq!(rows[0]["cluster_source"]["first_serial"], 9);
        assert_eq!(rows[0]["cluster_source"]["clusters"], 2);
        assert!(rows[0]["cluster_source"]["pages"].is_null());
        assert!(rows[0]["cluster_source"]["selection"].is_null());
        assert_eq!(rows[0]["issued_minus_shaded_pixels"], 1);
        assert_eq!(rows[2]["cluster_source"]["path"], "static");
        assert_eq!(result["object_export"]["unresolved_exported_sources"], 0);
        assert_eq!(result["object_export"]["shaded_camera_bank_objects"], 2);
        assert_eq!(result["object_export"]["unavailable_camera_selection_objects"], 2);
        assert_eq!(result["object_export"]["unavailable_camera_selection_shaded_pixels"], 3);
        // Join the two shaded Kit slots to one source replay. The second
        // pixel of key 256 lost to ordinary geometry and must not count.
        use bytemuck::Zeroable;
        let bank = crate::cluster_draw::kit::CapturedBank {
            object: 2, first_serial: 9, serial: 10, cluster_base: 148, exact_replay: true,
            exact_order: crate::cluster_draw::kit::ReplayOrder::capture(&[0, 3]),
            clusters: vec![crate::cluster_geometry::Cluster {
                page: crate::cluster_geometry::MISSING, coarse_count: 3,
                ..crate::cluster_geometry::Cluster::zeroed()
            }; 2].into(),
            slots: Box::default(),
        };
        roster["active"][1]["pages"] = json!(0);
        roster["active"][1]["kit_cook"] = json!({
            "path":"exact_replay", "worker_result":"raster_slots", "observed":269, "limit":256
        });
        let no_serial = sample.measure_with_keys(
            Some(bytemuck::cast_slice(&keys)), Some(&roster), std::slice::from_ref(&bank),
        ).unwrap();
        assert!(no_serial["by_object"][0]["cluster_source"]["selection"].is_null());
        assert_eq!(no_serial["object_export"]["unavailable_camera_selection_objects"], 2);
        roster["capture_serial"] = json!(10);
        // Keep the first pixel, whose camera D32 differs from the raster,
        // but occlude the other near pixel. Neither the equal-depth mid
        // object nor the unshaded near pixel is an eligible substitute.
        let selected = |tile: u32| Selected::new(&json!({
            "status":"ready","namespace":"sf","rows":[{
                "status":"mapped","requested_id":"sf-building-123","source_id":"123",
                "claimed":false,"planner_excluded":false,"plan":{"status":"planned"},
                "kit_group_kind":crate::kit::GROUP_KIND_KIT,"lod_group":31,"tile_index":tile,
            }],
        }), json!({}), 96).unwrap();
        let probe = |roster: &Value, post: &[f32], tile: u32| {
            sample.measure_selected(
                Some(bytemuck::cast_slice(&keys)), Some(roster), std::slice::from_ref(&bank),
                Some(bytemuck::cast_slice(post)), Some(&selected(tile)),
            ).unwrap()
        };
        let mut post = depths;
        post[4] = 1.;
        let picked = probe(&roster, &post, 99);
        let winners = &picked["kit_winners"]["samples"];
        assert_eq!(winners.as_array().unwrap().len(), 1);
        assert_eq!(winners[0]["source_id"], "123");
        assert_eq!(winners[0]["object_id"], 2);
        assert_eq!(winners[0]["xy"], json!([0, 0]));
        assert_eq!(winners[0]["material_key"], 256);
        assert_eq!(winners[0]["slot_material_id"], 91);
        assert_eq!(winners[0]["camera_d32_bits"], depths[0].to_bits());
        assert!(probe(&roster, &post, 87).get("kit_winners").is_none());
        let mut stale = roster.clone();
        stale["capture_serial"] = json!(11);
        assert!(probe(&stale, &post, 99).get("kit_winners").is_none());
        post[4] = f32::NAN;
        assert!(probe(&roster, &post, 99).get("kit_winners").is_none());
        post[4] = 1.;
        post[0] = 1.;
        assert!(probe(&roster, &post, 99).get("kit_winners").is_none());
        assert!(no_serial.get("kit_winners").is_none());

        let replay = sample.measure_with_keys(
            Some(bytemuck::cast_slice(&keys)), Some(&roster), &[bank],
        ).unwrap();
        let source = &replay["by_object"][0]["cluster_source"];
        assert_eq!(source["pages"], 0);
        assert_eq!(source["kit_cook"], roster["active"][1]["kit_cook"]);
        assert_eq!(source["selection"]["exact_replay_pixels"], 2);
        assert_eq!(source["selection"]["fine_page_pixels"], 0);
        assert_eq!(source["selection"]["page_table_source"], "cpu_mirror");
        assert_eq!(replay["object_export"]["shaded_camera_bank_objects"], 2);
        assert_eq!(replay["object_export"]["unavailable_camera_selection_objects"], 1);
        assert_eq!(replay["object_export"]["unavailable_camera_selection_shaded_pixels"], 1);
        // A new bank owner cannot relabel an earlier GPU result.
        roster["active"][1]["object"] = json!(77);
        let stale = read(&roster);
        assert_eq!(
            stale["by_object"][0]["cluster_source"]["path"],
            "unavailable"
        );
        assert_eq!(stale["object_export"]["unresolved_exported_sources"], 1);
        assert_eq!(stale["object_export"]["unavailable_camera_selection_objects"], 1);
        assert_eq!(stale["final_shaded_pixels"], 3);
    }
}
