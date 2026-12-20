use super::Lane;
use crate::{COUNTER_WORDS, DRAW_ARGS_BYTES, scene::GpuObject};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, mem::size_of};

const COVERAGE_ROW_LIMIT: usize = 4096;

/// Decode the readback taken after the early city draws and before the late cull.
/// The source offsets are metadata; the staged prefixes are tightly packed.
pub(super) fn describe(lanes: &[Lane], objects: u32, bytes: &[u8]) -> Option<Value> {
    let coverage_limit = super::coverage_enabled().then_some(COVERAGE_ROW_LIMIT);
    describe_with_coverage(lanes, objects, bytes, coverage_limit)
}

fn describe_with_coverage(
    lanes: &[Lane],
    objects: u32,
    bytes: &[u8],
    coverage_limit: Option<usize>,
) -> Option<Value> {
    let (counter_bytes, rest) = bytes.split_at_checked(COUNTER_WORDS * size_of::<u32>())?;
    let counters = bytemuck::try_pod_read_unaligned::<[u32; COUNTER_WORDS]>(counter_bytes).ok()?;
    let object_stride = size_of::<GpuObject>();
    let (object_table, mut prefixes) =
        rest.split_at_checked((objects as usize).checked_mul(object_stride)?)?;
    let command_stride = DRAW_ARGS_BYTES as usize;

    let mut digest = Sha256::new();
    digest.update(b"city-early-opaque-v1");
    let mut lane_reports = Vec::with_capacity(lanes.len());
    let mut seen = [false; COUNTER_WORDS];
    let mut total_issued = 0u64;
    let mut total_nonempty = 0u64;
    let mut total_triangles = 0u64;
    let mut total_above_bound = 0u64;
    let mut coverage_remaining = coverage_limit.unwrap_or(0);

    for lane in lanes {
        let counter = *counters.get(lane.word)?;
        if lane.bound > objects || std::mem::replace(seen.get_mut(lane.word)?, true) {
            return None;
        }
        let (commands, remaining) =
            prefixes.split_at_checked((lane.bound as usize).checked_mul(command_stride)?)?;
        prefixes = remaining;

        // Include lane order and all nonempty commands in submission order.
        // No-op commands, counters and padding bounds are reported separately.
        digest.update([0]);
        digest.update((lane.word as u32).to_le_bytes());
        let mut groups = BTreeMap::<(u32, u32), (u32, u64)>::new();
        let mut nonempty = 0u32;
        let mut triangles = 0u64;
        let mut zero_index_slots = 0u32;
        let mut nonempty_after_counter = 0u32;
        let mut coverage_rows = Vec::new();

        for (slot, command_bytes) in commands.chunks_exact(command_stride).enumerate() {
            let [index_count, instance_count, first_index, base_vertex, first_instance] =
                bytemuck::try_pod_read_unaligned::<[u32; 5]>(command_bytes).ok()?;
            if instance_count == 0 {
                continue;
            }
            if index_count == 0 {
                zero_index_slots += 1;
                continue;
            }
            // Regular city commands draw exactly one object. Never attribute a
            // multi-instance command to just its first object.
            if instance_count != 1 || first_instance >= objects {
                return None;
            }
            let object_offset = (first_instance as usize).checked_mul(object_stride)?;
            let object_bytes =
                object_table.get(object_offset..object_offset.checked_add(object_stride)?)?;
            let object = bytemuck::try_pod_read_unaligned::<GpuObject>(object_bytes).ok()?;
            let command_triangles = u64::from(index_count / 3);
            nonempty += 1;
            triangles = triangles.checked_add(command_triangles)?;
            if slot >= counter as usize {
                // Retain evidence of actual issued commands even if the cull's
                // counter disagrees with the submitted prefix.
                nonempty_after_counter += 1;
            }

            let (draws, group_triangles) = groups
                .entry((object.object_kind(), object.lod_role))
                .or_default();
            *draws += 1;
            *group_triangles = group_triangles.checked_add(command_triangles)?;

            digest.update([1]);
            digest.update(command_bytes);
            digest.update(object_bytes);

            // A row identifies an issued nonempty command, including any beyond
            // the cull counter. It is not a claim that a fragment survived.
            if coverage_remaining > 0 {
                let object_sha256 = Sha256::digest(object_bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                coverage_rows.push(json!([
                    slot,
                    first_instance,
                    index_count,
                    instance_count,
                    first_index,
                    base_vertex as i32,
                    object.object_kind(),
                    object.kind,
                    object.lod_role,
                    object.material,
                    object.lod_group,
                    object.copy,
                    object.first_index,
                    object.index_count,
                    object.base_vertex,
                    object.far_first_index,
                    object.far_index_count,
                    object_sha256,
                ]));
                coverage_remaining -= 1;
            }
        }

        let above_bound = counter.saturating_sub(lane.bound);
        total_issued = total_issued.checked_add(u64::from(lane.bound))?;
        total_nonempty = total_nonempty.checked_add(u64::from(nonempty))?;
        total_triangles = total_triangles.checked_add(triangles)?;
        total_above_bound = total_above_bound.checked_add(u64::from(above_bound))?;
        let by_kind_role = groups.into_iter().map(|((kind, role), (draws, triangles))| {
            json!({"kind": kind, "lod_role": role, "draws": draws, "triangles": triangles})
        }).collect::<Vec<_>>();
        let mut lane_report = json!({
            "name": lane.name,
            "word": lane.word,
            "source_offset": lane.offset,
            "issued_slots": lane.bound,
            "counter": counter,
            "counter_above_bound": above_bound,
            "nonempty_slots": nonempty,
            "zero_index_slots": zero_index_slots,
            "nonempty_after_counter": nonempty_after_counter,
            "triangles": triangles,
            "by_kind_role": by_kind_role,
        });
        if coverage_limit.is_some() {
            lane_report["coverage_omitted_rows"] = json!(nonempty as usize - coverage_rows.len());
            lane_report["coverage_rows"] = json!(coverage_rows);
        }
        lane_reports.push(lane_report);
    }
    if !prefixes.is_empty() {
        return None;
    }

    let digest: [u8; 32] = digest.finalize().into();
    let draw_identity_sha256 = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let mut report = json!({
        "object_count": objects,
        "issued_slots": total_issued,
        "nonempty_slots": total_nonempty,
        "triangles": total_triangles,
        "counter_above_bound": total_above_bound,
        "draw_identity_sha256": draw_identity_sha256,
        "lanes": lane_reports,
    });
    if let Some(limit) = coverage_limit {
        let reported_rows = (limit - coverage_remaining) as u64;
        let omitted_rows = total_nonempty - reported_rows;
        report["coverage"] = json!({
            "scope": "issued_nonempty_indirect_commands",
            "columns": [
                "slot", "object_id", "index_count", "instance_count", "first_index",
                "base_vertex", "kind", "kind_bits", "lod_role", "material_base_id",
                "lod_group", "copy", "source_first_index", "source_index_count",
                "source_base_vertex", "source_far_first_index", "source_far_index_count",
                "object_sha256",
            ],
            "row_limit": limit,
            "reported_rows": reported_rows,
            "omitted_rows": omitted_rows,
            "overflow": omitted_rows != 0,
        });
    }
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{self, ObjectKind};
    use bytemuck::Zeroable;

    fn object(kind: ObjectKind, role: u32) -> GpuObject {
        let mut object = GpuObject::zeroed();
        object.kind = kind as u32 | scene::FLOOR_SCAN_BIT;
        object.lod_role = role;
        // Nanite and terrain LOD can replace this source count.
        object.index_count = 600;
        object
    }

    fn lane(name: &'static str, word: usize, offset: u64, bound: u32) -> Lane {
        Lane {
            name,
            word,
            offset,
            bound,
        }
    }

    fn staging(
        counters: [u32; COUNTER_WORDS],
        objects: &[GpuObject],
        commands: &[[u32; 5]],
    ) -> Vec<u8> {
        let mut bytes = bytemuck::bytes_of(&counters).to_vec();
        bytes.extend_from_slice(bytemuck::cast_slice(objects));
        bytes.extend_from_slice(bytemuck::cast_slice(commands));
        bytes
    }

    #[test]
    fn describes_actual_prefixes_by_lane_kind_and_role() {
        let objects = [
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
            object(ObjectKind::Landmark, scene::LOD_LANDMARK_NEAR),
            object(ObjectKind::Terrain, scene::LOD_TERRAIN),
            object(ObjectKind::Kit, scene::LOD_KIT_MID),
        ];
        let lanes = [lane("general", 0, 0, 3), lane("street", 20, 240, 2)];
        let mut counters = [0; COUNTER_WORDS];
        counters[0] = 4;
        counters[20] = 1;
        let bytes = staging(
            counters,
            &objects,
            &[
                [9, 1, 20, 0, 0],
                [0, 1, 42, 0, 1], // Nanite has no surviving triangles.
                [6, 1, 47, 0, 3],
                [12, 1, 12, 0, 2],
                [1000, 0, 0, 0, u32::MAX], // Inactive padding can contain stale words.
            ],
        );

        let report = describe(&lanes, 4, &bytes).unwrap();
        assert_eq!(report["issued_slots"], 5);
        assert_eq!(report["nonempty_slots"], 3);
        assert_eq!(report["triangles"], 9);
        assert_eq!(report["counter_above_bound"], 1);
        let general = &report["lanes"][0];
        assert_eq!(general["counter"], 4);
        assert_eq!(general["zero_index_slots"], 1);
        assert_eq!(general["triangles"], 5);
        assert_eq!(
            general["by_kind_role"],
            json!([
                {"kind": 5, "lod_role": 4, "draws": 1, "triangles": 3},
                {"kind": 5, "lod_role": 5, "draws": 1, "triangles": 2},
            ])
        );
        let street = &report["lanes"][1];
        assert_eq!(street["source_offset"], 240);
        assert_eq!(
            street["by_kind_role"],
            json!([
                {"kind": 1, "lod_role": 3, "draws": 1, "triangles": 4},
            ])
        );
        assert_eq!(report["draw_identity_sha256"].as_str().unwrap().len(), 64);
    }

    #[test]
    fn identity_tracks_nonempty_order_and_command_and_object_changes() {
        let mut objects = [
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
        ];
        let mut counters = [0; COUNTER_WORDS];
        counters[0] = 2;
        let a = [3, 1, 10, 0, 0];
        let b = [3, 1, 20, 0, 1];
        let report = |bound, commands: &[[u32; 5]], objects: &[GpuObject]| {
            describe(
                &[lane("general", 0, 0, bound)],
                3,
                &staging(counters, objects, commands),
            )
            .unwrap()
        };
        let original = report(2, &[a, b], &objects);
        let identity = &original["draw_identity_sha256"];
        assert_eq!(
            identity,
            &report(3, &[a, [0; 5], b], &objects)["draw_identity_sha256"]
        );
        assert_ne!(
            identity,
            &report(2, &[b, a], &objects)["draw_identity_sha256"]
        );
        assert_ne!(
            identity,
            &report(2, &[[3, 1, 10, (-1i32) as u32, 0], b], &objects)["draw_identity_sha256"]
        );
        objects[1].material = 123;
        assert_ne!(
            identity,
            &report(2, &[a, b], &objects)["draw_identity_sha256"]
        );
    }

    #[test]
    fn reports_actual_nonempty_commands_past_the_cull_counter() {
        let objects = [object(ObjectKind::Building, scene::LOD_ALWAYS)];
        let bytes = staging([0; COUNTER_WORDS], &objects, &[[5, 1, 0, 0, 0]]);
        let report = describe(&[lane("general", 0, 0, 1)], 1, &bytes).unwrap();
        assert_eq!(report["triangles"], 1); // Two trailing indices form no triangle.
        assert_eq!(report["lanes"][0]["nonempty_after_counter"], 1);
    }

    #[test]
    fn coverage_reports_issued_commands_with_lane_slots_and_base_materials() {
        let mut objects = [
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
            object(ObjectKind::Landmark, scene::LOD_LANDMARK_NEAR),
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
            object(ObjectKind::Kit, scene::LOD_KIT_NEAR),
        ];
        objects[0].material = 42;
        objects[0].first_index = 20;
        objects[0].base_vertex = -7;
        objects[0].lod_group = 17;
        objects[0].far_first_index = 800;
        objects[0].far_index_count = 90;
        objects[1].material = 99;
        let lanes = [lane("general", 0, 0, 4), lane("landmark", 22, 80, 1)];
        let mut counters = [0; COUNTER_WORDS];
        counters[0] = 1;
        counters[22] = 1;
        let bytes = staging(
            counters,
            &objects,
            &[
                [9, 1, 105, (-3i32) as u32, 0],
                [0, 1, 0, 0, u32::MAX], // no surviving triangles
                [30, 0, 0, 0, u32::MAX], // inactive padding
                [6, 1, 109, 5, 0], // nonempty command beyond the cull counter
                [12, 1, 35, 0, 1],
            ],
        );
        let legacy = describe_with_coverage(&lanes, objects.len() as u32, &bytes, None).unwrap();
        let mut report = describe_with_coverage(&lanes, objects.len() as u32, &bytes, Some(4)).unwrap();
        let coverage = &report["coverage"];
        assert_eq!(coverage["scope"], "issued_nonempty_indirect_commands");
        assert_eq!(coverage["reported_rows"], 3);
        assert_eq!(coverage["omitted_rows"], 0);
        assert_eq!(coverage["overflow"], false);
        let columns = coverage["columns"].as_array().unwrap();
        let col = |name: &str| columns.iter().position(|v| v.as_str() == Some(name)).unwrap();
        let rows = report["lanes"][0]["coverage_rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].as_array().unwrap().len(), columns.len());
        assert_eq!(rows[0][col("slot")], 0);
        assert_eq!(rows[1][col("slot")], 3);
        assert_eq!(rows[1][col("object_id")], 0);
        assert_eq!(rows[0][col("index_count")], 9);
        assert_eq!(rows[0][col("instance_count")], 1);
        assert_eq!(rows[0][col("first_index")], 105);
        assert_eq!(rows[0][col("base_vertex")], -3);
        assert_eq!(rows[0][col("kind")], objects[0].object_kind());
        assert_eq!(rows[0][col("kind_bits")], objects[0].kind);
        assert_eq!(rows[0][col("lod_role")], objects[0].lod_role);
        assert_eq!(rows[0][col("material_base_id")], 42);
        assert_eq!(rows[0][col("source_first_index")], 20);
        assert_eq!(rows[0][col("source_base_vertex")], -7);
        assert_eq!(rows[0][col("source_far_index_count")], 90);
        let digest = Sha256::digest(bytemuck::bytes_of(&objects[0]))
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(rows[0][col("object_sha256")], digest);
        assert_eq!(rows[1][col("object_sha256")], digest);
        let landmark = &report["lanes"][1]["coverage_rows"][0];
        assert_eq!(landmark[col("slot")], 0);
        assert_eq!(landmark[col("object_id")], 1);
        assert_eq!(landmark[col("material_base_id")], 99);

        // The new metadata is purely additive; all ordinary summaries and the
        // historical identity digest remain exactly the same.
        report.as_object_mut().unwrap().remove("coverage");
        for lane in report["lanes"].as_array_mut().unwrap() {
            let lane = lane.as_object_mut().unwrap();
            lane.remove("coverage_rows");
            lane.remove("coverage_omitted_rows");
        }
        assert_eq!(report, legacy);
    }

    #[test]
    fn coverage_limit_is_global_without_skipping_validation_or_digesting() {
        let objects = [object(ObjectKind::Kit, scene::LOD_KIT_NEAR); 2];
        let lanes = [lane("general", 0, 0, 2), lane("landmark", 22, 40, 2)];
        let commands = [[3, 1, 10, 0, 0], [3, 1, 20, 0, 0], [3, 1, 30, 0, 0], [3, 1, 40, 0, 0]];
        let bytes = staging([0; COUNTER_WORDS], &objects, &commands);
        let too_narrow = staging([0; COUNTER_WORDS], &objects[..1], &commands);
        assert!(describe_with_coverage(&lanes, 1, &too_narrow, Some(4)).is_none());
        let full = describe_with_coverage(&lanes, objects.len() as u32, &bytes, Some(4)).unwrap();
        let capped = describe_with_coverage(&lanes, objects.len() as u32, &bytes, Some(3)).unwrap();
        assert_eq!(capped["coverage"]["reported_rows"], 3);
        assert_eq!(capped["coverage"]["omitted_rows"], 1);
        assert_eq!(capped["coverage"]["overflow"], true);
        assert_eq!(capped["lanes"][0]["coverage_rows"].as_array().unwrap().len(), 2);
        assert_eq!(capped["lanes"][0]["coverage_omitted_rows"], 0);
        assert_eq!(capped["lanes"][1]["coverage_rows"].as_array().unwrap().len(), 1);
        assert_eq!(capped["lanes"][1]["coverage_omitted_rows"], 1);
        assert_eq!(capped["draw_identity_sha256"], full["draw_identity_sha256"]);
        assert_eq!(capped["triangles"], full["triangles"]);

        for invalid in [[3, 1, 40, 0, objects.len() as u32], [3, 2, 40, 0, 0]] {
            let mut commands = commands;
            commands[3] = invalid;
            let bytes = staging([0; COUNTER_WORDS], &objects, &commands);
            // An invalid command after the row limit must still fail.
            assert!(describe_with_coverage(&lanes, objects.len() as u32, &bytes, Some(3)).is_none());
        }
    }

    #[test]
    fn rejects_malformed_layout_and_nonempty_object_references() {
        let objects = [object(ObjectKind::Kit, scene::LOD_KIT_NEAR)];
        let lanes = [lane("general", 0, 0, 1)];
        let bytes = staging([0; COUNTER_WORDS], &objects, &[[3, 1, 0, 0, 0]]);
        assert!(describe(&lanes, 1, &bytes[..bytes.len() - 1]).is_none());
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(describe(&lanes, 1, &extra).is_none());
        assert!(describe(&[lane("general", COUNTER_WORDS, 0, 1)], 1, &bytes).is_none());
        assert!(describe(&[lane("general", 0, 0, 2)], 1, &bytes).is_none());
        for command in [[3, 1, 0, 0, 1], [3, 2, 0, 0, 0]] {
            assert!(
                describe(
                    &lanes,
                    1,
                    &staging([0; COUNTER_WORDS], &objects, &[command])
                )
                .is_none()
            );
        }
    }
}
