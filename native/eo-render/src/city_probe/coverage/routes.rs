//! Audit submitted kit commands before the diagnostic text row cap.
//! Replay here means a camera bank's visibility-filtered index range. It
//! may contain a reduced cut. Pixel and source-face proof stay separate.
use super::{Lane, Snapshot};
use crate::{
    COUNTER_WORDS, DRAW_ARGS_BYTES, Renderer,
    cluster_draw::kit::{BANKS, ShadedBank},
    scene::{BLEND_BIT, GpuObject, LOD_KIT_BOX, LOD_KIT_NEAR, NO_GROUP, ObjectKind},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

const COUNTER_BYTES: usize = COUNTER_WORDS * 4;
const EXAMPLES: usize = 16;
const MAX_LATE_BYTES: u64 = 4 * 1024 * 1024;

fn late_word(word: usize) -> Option<usize> {
    match word {
        0 => Some(10),
        20 | 22 | 24 | 26 | 28 | 30 => Some(word + 1),
        _ => None,
    }
}

pub(super) struct Late {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    lanes: Vec<Lane>,
}

fn late_layout(
    early: &[Lane],
    actual: Vec<(u64, u64, u32)>,
    objects: u32,
    counter_size: u64,
    draw_size: u64,
    budget: u64,
) -> Result<(Vec<Lane>, u64), &'static str> {
    let mut lanes = Vec::with_capacity(actual.len());
    let mut bytes = COUNTER_BYTES as u64;
    if counter_size < bytes || actual.len() != early.len() {
        return Err("invalid_late_lane_set");
    }
    let region = u64::from(objects) * DRAW_ARGS_BYTES;
    for (e, (counter, offset, bound)) in early.iter().zip(actual) {
        let word = (counter / 4) as usize;
        let len = u64::from(bound) * DRAW_ARGS_BYTES;
        let expected = match e.word {
            0 => 0,
            20 | 22 | 24 | 26 | 28 | 30 => (3 + e.word - 20) as u64 * region,
            _ => return Err("invalid_early_lane"),
        };
        if e.offset != expected
            || offset != expected + if e.word == 0 { 2 * region } else { region }
            || late_word(e.word) != Some(word)
            || counter % 4 != 0
            || bound > objects
            || offset.checked_add(len).is_none_or(|end| end > draw_size)
        {
            return Err("invalid_late_lane");
        }
        bytes = bytes.checked_add(len).ok_or("late_size_overflow")?;
        lanes.push(Lane {
            name: e.name,
            word,
            offset,
            bound,
        });
    }
    if bytes > budget.min(MAX_LATE_BYTES) {
        return Err("late_copy_budget");
    }
    Ok((lanes, bytes))
}

impl Late {
    pub(super) fn capture(
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        early: &[Lane],
        actual: Vec<(u64, u64, u32)>,
        budget: u64,
    ) -> Result<Self, &'static str> {
        let (lanes, bytes) = late_layout(
            early,
            actual,
            r.object_count,
            r.counter_buf.size(),
            r.draw_buf.size(),
            budget,
        )?;
        let buffer = r.look.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("late city submitted kit route audit"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(&r.counter_buf, 0, &buffer, 0, COUNTER_BYTES as u64);
        let mut pos = COUNTER_BYTES as u64;
        for l in &lanes {
            let len = u64::from(l.bound) * DRAW_ARGS_BYTES;
            if len != 0 {
                enc.copy_buffer_to_buffer(&r.draw_buf, l.offset, &buffer, pos, len);
            }
            pos += len;
        }
        let state = Arc::new(AtomicU8::new(0));
        let done = state.clone();
        enc.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| {
            done.store(if result.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
        Ok(Self {
            buffer,
            state,
            lanes,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Stock,
    Replay,
    Unknown,
}

#[derive(Clone, Copy)]
struct Row {
    object: u32,
    group: u32,
    copy: u32,
    material: u32,
    role: u32,
    word: usize,
    slot: usize,
    count: u32,
    first: u32,
    source_count: u32,
    source_first: u32,
    route: Route,
}

impl Row {
    fn report(self) -> Value {
        json!({
            "object_id":self.object, "lod_group":self.group, "copy":self.copy,
            "material_base_id":self.material, "lod_role":self.role,
            "counter_word":self.word, "command_slot":self.slot,
            "index_count":self.count, "first_index":self.first,
            "source_index_count":self.source_count, "source_first_index":self.source_first,
            "route":match self.route { Route::Stock => "stock", Route::Replay => "replay", Route::Unknown => "unknown" },
        })
    }
}

// Match the frozen slot table to the camera owners once. Static city
// candidates exclude kit roles 4–6. A non-source command without this
// frame's exact shaded bank is unknown, including unfiltered assembly.
type Inputs<'a> = (&'a [[u32; 4]], &'a [ShadedBank]);

struct Bank<'a> {
    owner: &'a ShadedBank,
    slots: u32,
    material_min: u32,
    material_max: u32,
}

impl Bank<'_> {
    fn matches(&self, o: GpuObject, first: u32, count: u32) -> bool {
        let b = self.owner;
        let material_range = if o.object_kind() == ObjectKind::Kit as u32 {
            255
        } else {
            0
        };
        b.kind == o.kind
            && o.copy == 0
            && self.slots != 0
            && self.material_min >= o.material
            && self
                .material_max
                .checked_sub(o.material)
                .is_some_and(|d| d <= material_range)
            && o.index_count == b.source_count
            && first == b.shaded_first
            && count <= b.source_count
            && count / 3 <= self.slots * 128
    }
}

#[derive(Default)]
struct Overlap {
    mixed: usize,
    multiple: usize,
    mixed_examples: Vec<Value>,
    multiple_examples: Vec<Value>,
}

impl Overlap {
    fn check(&mut self, rows: &[Row]) {
        let mut replays = rows.iter().filter(|r| r.route == Route::Replay);
        let Some(first) = replays.next() else { return };
        let replay_draws = 1 + replays.clone().count();
        if let Some(second) = replays.next() {
            self.multiple += 1;
            if self.multiple_examples.len() < EXAMPLES {
                self.multiple_examples.push(json!({
                    "replay_draws":replay_draws,"first":first.report(),"second":second.report(),
                }));
            }
        }
        let mut stock = rows.iter().filter(|r| r.route == Route::Stock);
        if let Some(s) = stock.next() {
            self.mixed += 1;
            if self.mixed_examples.len() < EXAMPLES {
                self.mixed_examples.push(json!({
                    "stock_draws":1+stock.count(),"replay_draws":replay_draws,
                    "stock":s.report(),"replay":first.report(),
                }));
            }
        }
    }
}

// Sort compact rows in place after both raw scans. Refuse a larger sample
// rather than silently omitting rows from any of the overlap tests.
const ROW_LIMIT: usize = 262_144;

#[derive(Default)]
struct Scan<'a> {
    banks: Option<BTreeMap<u32, Bank<'a>>>,
    rows: Vec<Row>,
    glass_excluded: usize,
    lane_stats: Vec<Value>,
}

impl<'a> Scan<'a> {
    fn new(inputs: Option<Inputs<'a>>) -> Result<Self, &'static str> {
        let Some((slots, owners)) = inputs else {
            return Ok(Self::default());
        };
        let mut banks = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for owner in owners {
            if owner.bank >= BANKS
                || !seen.insert(owner.bank)
                || owner.born == 0
                || owner.born > owner.serial
                || owner.source_limit >= owner.shaded_first
                || owner.shaded_first.checked_add(owner.source_count).is_none()
                || banks
                    .insert(
                        owner.object,
                        Bank {
                            owner,
                            slots: 0,
                            material_min: u32::MAX,
                            material_max: 0,
                        },
                    )
                    .is_some()
            {
                return Err("invalid_shaded_bank");
            }
        }
        let mut occupied = BTreeSet::new();
        for &[id, material, cluster, skip] in slots {
            let Some(bank) = banks.get_mut(&id) else {
                continue;
            };
            if !bank.owner.clusters.contains(&cluster)
                || skip % 128 != 0
                || !occupied.insert((cluster, skip))
                || bank.slots >= u32::MAX / 128
            {
                return Err("invalid_shaded_bank_slot");
            }
            bank.material_min = bank.material_min.min(material);
            bank.material_max = bank.material_max.max(material);
            bank.slots += 1;
        }
        Ok(Self {
            banks: Some(banks),
            ..Default::default()
        })
    }

    fn add(
        &mut self,
        o: GpuObject,
        command: [u32; 5],
        word: usize,
        slot: usize,
    ) -> Result<(), &'static str> {
        if !(LOD_KIT_NEAR..=LOD_KIT_BOX).contains(&o.lod_role)
            || (o.object_kind() != ObjectKind::Building as u32
                && o.object_kind() != ObjectKind::Kit as u32)
        {
            return Ok(());
        }
        if o.kind & BLEND_BIT != 0 || crate::kit::is_glass_part(&o) {
            self.glass_excluded += 1;
            return Ok(());
        }
        if self.rows.len() >= ROW_LIMIT {
            return Err("kit_route_scratch_budget");
        }
        let [count, instances, first, base, id] = command;
        let source_limit = self
            .banks
            .as_ref()
            .and_then(|b| b.first_key_value())
            .map_or(u32::MAX, |(_, b)| b.owner.source_limit);
        let valid = instances == 1
            && count % 3 == 0
            && base as i32 == o.base_vertex
            && o.lod_group != NO_GROUP
            && first.checked_add(count).is_some()
            && o.first_index
                .checked_add(o.index_count)
                .is_some_and(|end| end <= source_limit)
            && (o.lod_role == LOD_KIT_BOX) == (o.object_kind() == ObjectKind::Building as u32);
        let bank = self.banks.as_ref().and_then(|b| b.get(&id));
        let route = if valid && first == o.first_index && count == o.index_count {
            Route::Stock
        } else if valid && bank.is_some_and(|b| b.matches(o, first, count)) {
            Route::Replay
        } else {
            Route::Unknown
        };
        self.rows.push(Row {
            object: id,
            group: o.lod_group,
            copy: o.copy,
            material: o.material,
            role: o.lod_role,
            word,
            slot,
            count,
            first,
            source_count: o.index_count,
            source_first: o.first_index,
            route,
        });
        Ok(())
    }

    fn prefixes(
        &mut self,
        counters: &[u8],
        mut lists: &[u8],
        objects: &[u8],
        lanes: &[Lane],
        phase: &'static str,
    ) -> Result<(), &'static str> {
        let counters = bytemuck::try_pod_read_unaligned::<[u32; COUNTER_WORDS]>(counters)
            .map_err(|_| "invalid_route_counters")?;
        let stride = size_of::<GpuObject>();
        let mut seen = [false; COUNTER_WORDS];
        for lane in lanes {
            let count = *counters.get(lane.word).ok_or("invalid_route_word")?;
            if std::mem::replace(&mut seen[lane.word], true)
                || count > lane.bound
                || lane.bound as usize > objects.len() / stride
            {
                return Err("unreliable_route_count");
            }
            let (commands, tail) = lists
                .split_at_checked(lane.bound as usize * DRAW_ARGS_BYTES as usize)
                .ok_or("short_route_list")?;
            lists = tail;
            let mut nonempty = 0usize;
            for (slot, raw) in commands.chunks_exact(DRAW_ARGS_BYTES as usize).enumerate() {
                let cmd: [u32; 5] =
                    bytemuck::try_pod_read_unaligned(raw).map_err(|_| "invalid_route_command")?;
                if cmd[0] == 0 || cmd[1] == 0 {
                    continue;
                }
                if slot >= count as usize || cmd[1] != 1 {
                    return Err("invalid_submitted_route_prefix");
                }
                let at = (cmd[4] as usize)
                    .checked_mul(stride)
                    .ok_or("route_object_overflow")?;
                let raw = objects
                    .get(at..at.checked_add(stride).ok_or("route_object_overflow")?)
                    .ok_or("missing_route_object")?;
                let object = bytemuck::try_pod_read_unaligned::<GpuObject>(raw)
                    .map_err(|_| "invalid_route_object")?;
                self.add(object, cmd, lane.word, slot)?;
                nonempty += 1;
            }
            self.lane_stats.push(
                json!({"phase":phase, "counter_word":lane.word, "issued_slots":lane.bound,
                "counter":count, "nonempty_slots":nonempty}),
            );
        }
        if !lists.is_empty() {
            return Err("unexpected_route_list_tail");
        }
        Ok(())
    }

    fn report(mut self, late_reason: Option<&str>, late_bytes: Option<u64>) -> Value {
        let rows = &mut self.rows;
        rows.sort_unstable_by_key(|r| {
            (
                r.copy, r.group, r.role, r.material, r.object, r.word, r.slot,
            )
        });
        let mut mixed_roles = 0;
        let mut mixed_groups = 0;
        let mut groups = 0;
        let mut objects = 0;
        let mut role_examples = Vec::new();
        let mut palette = Overlap::default();
        let mut object = Overlap::default();
        for group in rows.chunk_by(|a, b| (a.copy, a.group) == (b.copy, b.group)) {
            groups += 1;
            // The far HLOD dither pass is separate. lod_select picks
            // exactly one kit level, including in the mid fade band.
            if group[0].role != group[group.len() - 1].role {
                mixed_roles += 1;
                if role_examples.len() < EXAMPLES {
                    role_examples.push(
                        group
                            .chunk_by(|a, b| a.role == b.role)
                            .map(|role| role[0].report())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            if group.iter().any(|r| r.route == Route::Stock)
                && group.iter().any(|r| r.route == Route::Replay)
            {
                mixed_groups += 1;
            }
            for pair in group.chunk_by(|a, b| (a.role, a.material) == (b.role, b.material)) {
                palette.check(pair);
                // Fields other than the object ID come from one frozen
                // object table. Equal IDs are contiguous at this point.
                for part in pair.chunk_by(|a, b| a.object == b.object) {
                    objects += 1;
                    object.check(part);
                }
            }
        }
        let count = |route| rows.iter().filter(|r| r.route == route).count();
        let unknown = count(Route::Unknown);
        let unknown_examples = rows
            .iter()
            .filter(|r| r.route == Route::Unknown)
            .take(EXAMPLES)
            .map(|r| r.report())
            .collect::<Vec<_>>();
        let roles = (LOD_KIT_NEAR..=LOD_KIT_BOX).map(|role| {
            let n = |route| rows.iter().filter(|r| r.role == role && r.route == route).count();
            json!({"lod_role":role,"stock_draws":n(Route::Stock),"replay_draws":n(Route::Replay),
                "unclassified_draws":n(Route::Unknown)})
        }).collect::<Vec<_>>();
        let evidence = self.banks.as_ref().map(|banks| {
            banks
                .values()
                .map(|bank| {
                    let b = bank.owner;
                    json!({"bank":b.bank,"object_id":b.object,"first_serial":b.born,
                "capture_serial":b.serial,"expected_first_index":b.shaded_first,
                "source_index_count":b.source_count,"slots":bank.slots})
                })
                .collect::<Vec<_>>()
        });
        let mut out = json!({
            "state":if late_reason.is_none() && unknown == 0 {"measured"} else {"partial"},
            "scope":"submitted_opaque_kit_roles_4_5_6",
            "late_pass_included":late_reason.is_none(), "late_reason":late_reason,
            "late_readback_bytes":late_bytes, "late_copy_cap_bytes":MAX_LATE_BYTES,
            "uses_raw_indirect_commands":true,"independent_of_text_cap":true,
            "final_pixel_ownership":false,"material_id_scope":"kit_palette_base_or_object_material",
            "replay_classification":"exact_shaded_camera_bank_destination_and_current_slots",
            "roster_available":self.banks.is_some(),"camera_banks":evidence,
            "opaque_kit_draws":rows.len(),"raw_row_limit":ROW_LIMIT,
            "lanes":self.lane_stats,"groups":groups,"by_role":roles,
        });
        if let Value::Object(details) = json!({
            "stock_draws":count(Route::Stock),"replay_draws":count(Route::Replay),
            "excluded_glass_draws":self.glass_excluded,
            "unclassified_draws":unknown,"unclassified_examples":unknown_examples,
            "examples_per_kind_limit":EXAMPLES,
            "groups_with_multiple_roles":mixed_roles, "multiple_role_examples":role_examples,
            "groups_with_stock_and_replay":mixed_groups,
            "same_role_material_stock_and_replay":palette.mixed, "mixed_examples":palette.mixed_examples,
            "multiple_replay_commands_for_role_material":palette.multiple, "multiple_replay_examples":palette.multiple_examples,
            "objects":objects,"objects_with_stock_and_replay":object.mixed,
            "mixed_object_examples":object.mixed_examples,
            "objects_with_multiple_replay_commands":object.multiple,
            "multiple_replay_object_examples":object.multiple_examples,
        }) {
            out.as_object_mut().unwrap().extend(details);
        }
        out
    }
}

fn measure(
    early: &[u8],
    count: u32,
    lanes: &[Lane],
    late: Option<(&[u8], &[Lane])>,
    late_reason: Option<&str>,
    slots: Option<Inputs<'_>>,
) -> Result<Value, &'static str> {
    let (counters, rest) = early
        .split_at_checked(COUNTER_BYTES)
        .ok_or("short_early_counters")?;
    let object_bytes = (count as usize)
        .checked_mul(size_of::<GpuObject>())
        .ok_or("route_object_overflow")?;
    let (objects, prefixes) = rest
        .split_at_checked(object_bytes)
        .ok_or("short_early_object_table")?;
    if lanes.is_empty() {
        return Err("missing_early_route_lanes");
    }
    let mut scan = Scan::new(slots)?;
    if late.is_some() == late_reason.is_some() {
        return Err("invalid_late_provenance");
    }
    scan.prefixes(counters, prefixes, objects, lanes, "early")?;
    if let Some((bytes, late_lanes)) = late {
        if late_lanes.len() != lanes.len()
            || !lanes
                .iter()
                .zip(late_lanes)
                .all(|(e, l)| late_word(e.word) == Some(l.word))
        {
            return Err("late_lane_set_changed");
        }
        let (counters, prefixes) = bytes
            .split_at_checked(COUNTER_BYTES)
            .ok_or("short_late_counters")?;
        scan.prefixes(counters, prefixes, objects, late_lanes, "late")?;
    }
    Ok(scan.report(late_reason, late.map(|(raw, _)| raw.len() as u64)))
}

pub(super) fn report(
    snapshot: Option<&Snapshot>,
    lanes: &[Lane],
    late: Option<&Result<Late, &'static str>>,
    slots: Option<Inputs<'_>>,
) -> Value {
    let read = || -> Result<Value, &'static str> {
        let snapshot = snapshot.ok_or("missing_early_snapshot")?;
        if snapshot.state.load(Ordering::Acquire) != 1 {
            return Err("early_snapshot_not_mapped");
        }
        let early = snapshot
            .buf
            .slice(..)
            .get_mapped_range()
            .map_err(|_| "early_route_map")?;
        let early = early
            .get(..snapshot.geometry_bytes)
            .ok_or("short_early_snapshot")?;
        match late {
            Some(Ok(late)) if late.state.load(Ordering::Acquire) == 1 => {
                let data = late
                    .buffer
                    .slice(..)
                    .get_mapped_range()
                    .map_err(|_| "late_route_map")?;
                measure(
                    early,
                    snapshot.objects,
                    lanes,
                    Some((&data, &late.lanes)),
                    None,
                    slots,
                )
            }
            Some(Ok(_)) => measure(
                early,
                snapshot.objects,
                lanes,
                None,
                Some("late_snapshot_not_mapped"),
                slots,
            ),
            Some(Err(reason)) => measure(early, snapshot.objects, lanes, None, Some(reason), slots),
            None => measure(
                early,
                snapshot.objects,
                lanes,
                None,
                Some("missing_late_snapshot"),
                slots,
            ),
        }
    };
    read().unwrap_or_else(
        |reason| json!({"state":"unavailable", "reason":reason, "late_pass_included":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{LOD_FAR, LOD_KIT_MID};

    fn object(kind: ObjectKind, group: u32, role: u32, material: u32, first: u32) -> GpuObject {
        let mut o = GpuObject::new(kind, [0.; 3], [1.; 3], first, 12, 7);
        o.lod_group = group;
        o.lod_role = role;
        o.material = material;
        o
    }

    fn bank(object: u32, first: u32) -> ShadedBank {
        ShadedBank {
            bank: 0,
            object,
            kind: ObjectKind::Kit as u32,
            born: 3,
            serial: 5,
            clusters: 0..1,
            source_limit: 256,
            source_count: 12,
            shaded_first: first,
        }
    }

    fn lane(word: usize, n: usize) -> Lane {
        Lane {
            name: "general",
            word,
            offset: 0,
            bound: n as u32,
        }
    }

    fn bytes(word: usize, objects: &[GpuObject], commands: &[[u32; 5]]) -> Vec<u8> {
        let mut counters = [0u32; COUNTER_WORDS];
        counters[word] = commands.len() as u32;
        let mut data = bytemuck::cast_slice(&counters).to_vec();
        data.extend_from_slice(bytemuck::cast_slice(objects));
        data.extend_from_slice(bytemuck::cast_slice(commands));
        data
    }

    #[test]
    fn detects_stock_replay_after_text_cap_and_across_late_lanes() {
        let filler = object(ObjectKind::Building, 0, LOD_FAR, 0, 0);
        let mut objects = vec![filler; 4096];
        objects.extend([
            object(ObjectKind::Kit, 2, LOD_KIT_NEAR, 33, 40),
            object(ObjectKind::Kit, 2, LOD_KIT_NEAR, 33, 100),
            object(ObjectKind::Building, 2, LOD_KIT_BOX, 9, 120),
        ]);
        let mut early = vec![[12, 1, 0, 7, 0]; 4096];
        early.push([9, 1, 4000, 7, 4096]);
        let late = [[12, 1, 100, 7, 4097], [12, 1, 120, 7, 4098]];
        let out = measure(
            &bytes(0, &objects, &early),
            objects.len() as u32,
            &[lane(0, early.len())],
            Some((&bytes(10, &[], &late), &[lane(10, late.len())])),
            None,
            Some((&[[4096, 33, 0, 0]], &[bank(4096, 4000)])),
        )
        .unwrap();
        assert_eq!(out["state"], "measured");
        assert_eq!(out["objects_with_stock_and_replay"], 0);
        assert_eq!(out["by_role"][0]["replay_draws"], 1);
        assert_eq!(out["by_role"][2]["stock_draws"], 1);
        assert_eq!(out["late_pass_included"], true);
        assert_eq!(out["groups_with_multiple_roles"], 1);
        assert_eq!(out["same_role_material_stock_and_replay"], 1);
        assert_eq!(out["groups_with_stock_and_replay"], 1);
        assert_eq!(out["mixed_examples"][0]["replay"]["command_slot"], 4096);
        assert_eq!(out["mixed_examples"][0]["stock"]["counter_word"], 10);
    }

    #[test]
    fn excludes_glass_hlod_and_distinct_material_parts() {
        let replay = object(ObjectKind::Kit, 1, LOD_KIT_NEAR, 4, 40);
        let mut glass = object(ObjectKind::Kit, 1, LOD_KIT_NEAR, 4, 100);
        glass.far_index_count = crate::kit::GLASS_PART_MARK;
        let mut blend = glass;
        blend.kind |= BLEND_BIT;
        let other_material = object(ObjectKind::Kit, 1, LOD_KIT_NEAR, 7, 112);
        let hlod = object(ObjectKind::Building, 1, LOD_FAR, 4, 124);
        let objects = [replay, glass, blend, other_material, hlod];
        let early = [
            [12, 1, 500, 7, 0],
            [12, 1, 100, 7, 1],
            [12, 1, 100, 7, 2],
            [12, 1, 112, 7, 3],
            [12, 1, 124, 7, 4],
        ];
        let out = measure(
            &bytes(0, &objects, &early),
            5,
            &[lane(0, 5)],
            Some((&bytes(10, &[], &[]), &[lane(10, 0)])),
            None,
            Some((&[[0, 4, 0, 0]], &[bank(0, 500)])),
        )
        .unwrap();
        assert_eq!(out["excluded_glass_draws"], 2);
        assert_eq!(out["stock_draws"], 1);
        assert_eq!(out["replay_draws"], 1);
        assert_eq!(out["groups_with_multiple_roles"], 0);
        assert_eq!(out["same_role_material_stock_and_replay"], 0);
        assert_eq!(out["unclassified_draws"], 0);
    }

    #[test]
    fn counts_every_conflict_and_bounds_examples() {
        let banks = (0..BANKS)
            .map(|i| ShadedBank {
                bank: i,
                clusters: i as u32..i as u32 + 1,
                ..bank(i as u32, 500 + 24 * i as u32)
            })
            .collect::<Vec<_>>();
        let slots = (0..BANKS as u32).map(|i| [i, 4, i, 0]).collect::<Vec<_>>();
        let mut scan = Scan::new(Some((&slots, &banks))).unwrap();
        for group in 0..(EXAMPLES as u32 + 9) {
            let o = object(ObjectKind::Kit, group, LOD_KIT_MID, 4, 40);
            let other = object(ObjectKind::Building, group, LOD_KIT_BOX, 4, 52);
            scan.add(o, [12, 1, 40, 7, group], 0, group as usize)
                .unwrap();
            scan.add(other, [12, 1, 52, 7, group + 100], 0, group as usize + 100)
                .unwrap();
            if let Some(b) = banks.get(group as usize) {
                for slot in 0..2 {
                    scan.add(
                        o,
                        [12, 1, b.shaded_first, 7, group],
                        10,
                        group as usize * 2 + slot,
                    )
                    .unwrap();
                }
            }
        }
        let out = scan.report(None, Some(100));
        assert_eq!(out["groups_with_multiple_roles"], EXAMPLES + 9);
        assert_eq!(
            out["multiple_role_examples"].as_array().unwrap().len(),
            EXAMPLES
        );
        assert_eq!(out["same_role_material_stock_and_replay"], BANKS);
        assert_eq!(out["multiple_replay_commands_for_role_material"], BANKS);
        assert_eq!(out["objects_with_stock_and_replay"], BANKS);
        assert_eq!(out["objects_with_multiple_replay_commands"], BANKS);
        assert_eq!(out["mixed_object_examples"][0]["stock"]["object_id"], 0);
        assert_eq!(
            out["mixed_object_examples"][0]["replay"]["counter_word"],
            10
        );
    }

    #[test]
    fn requires_exact_shaded_destination_and_current_slots() {
        let kit = object(ObjectKind::Kit, 7, LOD_KIT_NEAR, 33, 40);
        let other = object(ObjectKind::Building, 7, LOD_KIT_BOX, 0, 100);
        let late = bytes(10, &[], &[[12, 1, 100, 7, 1]]);
        let run = |first: u32, inputs: Option<Inputs<'_>>| {
            measure(
                &bytes(0, &[kit, other], &[[12, 1, first, 7, 0]]),
                2,
                &[lane(0, 1)],
                Some((&late, &[lane(10, 1)])),
                None,
                inputs,
            )
            .unwrap()
        };
        let owners = [bank(0, 500)];
        let slots = [[0, 34, 0, 0]];
        let active = Some((slots.as_slice(), owners.as_slice()));
        assert_eq!(run(500, active)["replay_draws"], 1);
        // Another stock range, unfiltered assembly, another bank, wrapped end.
        for first in [100, 256, 512, u32::MAX - 2] {
            let out = run(first, active);
            assert_eq!(out["state"], "partial");
            assert_eq!(out["late_pass_included"], true);
            assert_eq!(out["unclassified_draws"], 1);
            assert_eq!(out["groups_with_multiple_roles"], 1);
            assert_eq!(out["replay_draws"], 0);
        }
        assert_eq!(run(500, None)["state"], "partial");
        assert_eq!(run(500, Some((&[], &owners)))["state"], "partial");
        assert_eq!(
            run(500, Some((&[[0, 400, 0, 0]], &owners)))["state"],
            "partial"
        );
        assert_eq!(run(40, None)["state"], "measured");
        assert!(matches!(
            Scan::new(Some((&[[0, 33, 2, 0]], &owners))),
            Err("invalid_shaded_bank_slot")
        ));
        let stale = [ShadedBank {
            born: 6,
            ..bank(0, 500)
        }];
        assert!(matches!(
            Scan::new(Some((&slots, &stale))),
            Err("invalid_shaded_bank")
        ));
    }

    #[test]
    fn exact_object_mixed_across_phases_uses_distinct_counters() {
        let o = object(ObjectKind::Kit, 4, LOD_KIT_MID, 4, 40);
        let early = bytes(28, &[o], &[[12, 1, 40, 7, 0]]);
        let late = bytes(29, &[], &[[9, 1, 500, 7, 0]]);
        let out = measure(
            &early,
            1,
            &[lane(28, 1)],
            Some((&late, &[lane(29, 1)])),
            None,
            Some((&[[0, 4, 0, 0]], &[bank(0, 500)])),
        )
        .unwrap();
        assert_eq!(out["state"], "measured");
        assert_eq!(out["objects_with_stock_and_replay"], 1);
        assert_eq!(out["objects_with_multiple_replay_commands"], 0);
        assert_eq!(out["mixed_object_examples"][0]["stock"]["counter_word"], 28);
        assert_eq!(
            out["mixed_object_examples"][0]["replay"]["counter_word"],
            29
        );
    }

    #[test]
    fn bounded_copy_checks_late_offsets_and_shared_headroom() {
        let n = 231_238u32;
        let region = u64::from(n) * DRAW_ARGS_BYTES;
        let early = [
            lane(0, 1),
            Lane {
                offset: 11 * region,
                ..lane(28, 3)
            },
        ];
        let plan = |general, offset, budget| {
            late_layout(
                &early,
                vec![(40, 2 * region, general), (116, offset, 3)],
                n,
                COUNTER_BYTES as u64,
                15 * region,
                budget,
            )
        };
        let bytes = COUNTER_BYTES as u64 + 4 * DRAW_ARGS_BYTES;
        assert_eq!(plan(1, 12 * region, bytes).unwrap().1, bytes);
        assert_eq!(
            plan(1, 12 * region, bytes - 1).err(),
            Some("late_copy_budget")
        );
        assert_eq!(
            plan(n, 12 * region, u64::MAX).err(),
            Some("late_copy_budget")
        );
        assert_eq!(plan(1, 11 * region, bytes).err(), Some("invalid_late_lane"));
    }

    #[test]
    fn rejects_unreliable_prefix_and_marks_missing_late() {
        let o = object(ObjectKind::Kit, 3, LOD_KIT_NEAR, 4, 40);
        let early = bytes(0, &[o], &[[12, 1, 41, 7, 0]]);
        let out = measure(
            &early,
            1,
            &[lane(0, 1)],
            None,
            Some("late_copy_budget"),
            None,
        )
        .unwrap();
        assert_eq!(out["unclassified_draws"], 1);
        assert_eq!(out["state"], "partial");
        assert_eq!(out["late_pass_included"], false);
        let mut stale = bytes(10, &[], &[[12, 1, 40, 7, 0]]);
        stale[10 * 4..10 * 4 + 4].fill(0);
        assert_eq!(
            measure(
                &early,
                1,
                &[lane(0, 1)],
                Some((&stale, &[lane(10, 1)])),
                None,
                None
            ),
            Err("invalid_submitted_route_prefix")
        );
        assert_eq!(
            measure(
                &early,
                1,
                &[lane(0, 1)],
                Some((&stale, &[lane(11, 1)])),
                None,
                None
            ),
            Err("late_lane_set_changed")
        );
    }
}
