use super::Lane;
use crate::{COUNTER_WORDS, DRAW_ARGS_BYTES, scene::GpuObject};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, mem::size_of};

/// Decode the readback taken after the early city draws and before the late cull.
/// The source offsets are metadata; the staged prefixes are tightly packed.
pub(super) fn describe(lanes: &[Lane], objects: u32, bytes: &[u8]) -> Option<Value> {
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

        for (slot, command_bytes) in commands.chunks_exact(command_stride).enumerate() {
            let [index_count, instance_count, _, _, first_instance] =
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
        }

        let above_bound = counter.saturating_sub(lane.bound);
        total_issued = total_issued.checked_add(u64::from(lane.bound))?;
        total_nonempty = total_nonempty.checked_add(u64::from(nonempty))?;
        total_triangles = total_triangles.checked_add(triangles)?;
        total_above_bound = total_above_bound.checked_add(u64::from(above_bound))?;
        let by_kind_role = groups.into_iter().map(|((kind, role), (draws, triangles))| {
            json!({"kind": kind, "lod_role": role, "draws": draws, "triangles": triangles})
        }).collect::<Vec<_>>();
        lane_reports.push(json!({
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
        }));
    }
    if !prefixes.is_empty() {
        return None;
    }

    let digest: [u8; 32] = digest.finalize().into();
    let draw_identity_sha256 = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    Some(json!({
        "object_count": objects,
        "issued_slots": total_issued,
        "nonempty_slots": total_nonempty,
        "triangles": total_triangles,
        "counter_above_bound": total_above_bound,
        "draw_identity_sha256": draw_identity_sha256,
        "lanes": lane_reports,
    }))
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
