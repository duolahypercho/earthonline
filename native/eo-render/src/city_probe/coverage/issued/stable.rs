//! Supplemental evidence only. The original command, D32 and raw key hashes
//! remain strict. Ignore storage addresses only for proven source replays.
//! A paged key does not tell coarse and fine triangle ordinals apart.

use super::EXTENT;
use crate::cluster_draw::kit::CapturedBank;
use crate::cluster_geometry::{Cluster, MISSING};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

// These bounds and counts are for shaded owners only. The slot table
// itself also includes dormant parents, which must never claim a key.
struct Owner<'a> {
    first: u32,
    last: u32,
    remaining: u64,
    exact: Option<&'a [Cluster]>,
}

// cluster_kit::exact partitions the original index buffer in triples.
// Its coarse_first is a triangle ordinal, whereas coarse_count is indices.
fn exact_partition(clusters: &[Cluster], indices: u64) -> bool {
    let mut first = 0u32;
    for c in clusters {
        if c.page != MISSING || c.parent != 0 || c.children != 0 || c.fine_count != 0
            || c.coarse_first != first || c.coarse_count == 0 || c.coarse_count % 3 != 0
        {
            return false;
        }
        let Some(next) = first.checked_add(c.coarse_count / 3) else { return false };
        first = next;
    }
    first > 0 && u64::from(first) * 3 == indices
}

// The existing issued join has already validated every key against the
// exact snapshot, owner buffers, command and winning depth. Missing or stale
// auxiliary evidence never invalidates or substitutes for that result.
pub(super) fn describe(
    result: &Value,
    keys: &[u8],
    slots: &[[u32; 4]],
    banks: &[CapturedBank],
) -> Option<Value> {
    let export = &result["object_export"];
    if keys.len() != (EXTENT.0 * EXTENT.1 * 4) as usize
        || export["omitted_objects"] != 0
        || export["unresolved_exported_sources"] != 0
        || export["unavailable_camera_selection_objects"] != 0
        || result["command_row_export_truncated"] != false
        || result["totals"]["shaded_depth_mismatches"] != 0
        || result["totals"]["unissued_winner_pixels"] != 0
    {
        return None;
    }
    let rows = result["by_object"].as_array()?;
    if export["issued_objects"] != rows.len() { return None; }
    let mut owners = BTreeMap::new();
    let mut signature = Sha256::new();
    signature.update(b"early-material-v2");
    let mut orders = BTreeMap::new();
    let mut expected = 0u64;
    // Export is already sorted by descending pixel count then scene object.
    for row in rows {
        let n = row["final_shaded_pixels"].as_u64()?;
        if n == 0 { continue; }
        let id = u32::try_from(row["object_id"].as_u64()?).ok()?;
        let first = u32::try_from(row["slot_cluster_min"].as_u64()?).ok()?;
        let last = u32::try_from(row["slot_cluster_max"].as_u64()?).ok()?;
        if first > last || owners.insert(id, Owner { first, last, remaining: n, exact: None }).is_some() {
            return None;
        }
        signature.update(id.to_le_bytes());
        signature.update(row["object_sha256"].as_str()?.as_bytes());
        signature.update(row["word"].as_u64()?.to_le_bytes());
        let source = &row["cluster_source"];
        if source["path"] == "static" { continue; }
        if source["path"] != "camera_bank" { return None; }
        let mut matches = banks.iter().filter(|b| b.object == id);
        let bank = matches.next()?;
        let count = u32::try_from(bank.clusters.len()).ok()?;
        let last_allowed = bank.cluster_base.checked_add(count.checked_sub(1)?)?;
        if matches.next().is_some() || source["capture_serial"] != bank.serial
            || bank.first_serial == 0 || bank.first_serial > bank.serial
            || last > last_allowed || source["pages"] != bank.slots.len()
            || source["first_serial"] != bank.first_serial
            || row["slot_cluster_min"] != bank.cluster_base
            || source["clusters"] != bank.clusters.len()
            || source["selection"]["serial"] != bank.serial
        {
            return None;
        }
        // Include the frozen candidate descriptors, not the transient
        // roster serial. The full object record and draw lane are above.
        signature.update(source["roster_owner"].as_u64()?.to_le_bytes());
        signature.update((bank.clusters.len() as u64).to_le_bytes());
        signature.update((bank.slots.len() as u64).to_le_bytes());
        signature.update([u8::from(bank.exact_replay)]);
        signature.update(bytemuck::cast_slice::<_, u8>(bank.clusters.as_ref()));
        if !bank.exact_replay {
            signature.update(bank.cluster_base.to_le_bytes());
            signature.update(bytemuck::cast_slice::<_, u8>(bank.slots.as_ref()));
            continue;
        }
        let order = bank.exact_order?;
        let indices = row["source_index_count"].as_u64()?;
        if !bank.slots.is_empty() || source["selection"]["exact_replay_pixels"] != n
            || u64::from(order.triangles) * 3 != indices
            || !exact_partition(&bank.clusters, indices)
        {
            return None;
        }
        // A change in this CPU candidate sequence can leave both the
        // winning keys and cluster descriptors identical.
        signature.update(order.triangles.to_le_bytes());
        signature.update(order.sha256);
        orders.insert(id, hex(&order.sha256));
        owners.get_mut(&id)?.exact = Some(bank.clusters.as_ref());
        expected = expected.checked_add(n)?;
    }
    let (pixels, normalized, faces) = fingerprint(keys, slots, owners)?;
    if pixels == 0 || result["final_shaded_pixels"] != pixels || normalized != expected {
        return None;
    }
    Some(json!({
        "scope":"early_virtualized_material_keys_v2", "normalized_exact_replay_pixels":normalized,
        "raw_pixels":pixels-normalized, "pixels":pixels,
        "sources_sha256":hex(&signature.finalize()), "pixels_sha256":faces,
        "exact_replay_coarse_indices_sha256":orders,
        "order_source":"coverage_roster_cpu_candidate_u32le",
        "source_triangle_or_final_colour_proven":false,
    }))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn fingerprint(
    keys: &[u8],
    slots: &[[u32; 4]],
    mut owners: BTreeMap<u32, Owner<'_>>,
) -> Option<(u64, u64, String)> {
    if keys.is_empty() || keys.len() % 4 != 0 { return None; }
    let mut digest = Sha256::new();
    digest.update(b"early-keys-v1");
    digest.update(u32::try_from(keys.len()).ok()?.to_le_bytes());
    let mut pixels = 0;
    let mut normalized = 0;
    for (index, word) in keys.chunks_exact(4).enumerate() {
        let key = u32::from_le_bytes(word.try_into().ok()?);
        if key == 0 { continue; }
        let slot = key >> 8;
        let [object, material, cluster, skip] = *slots.get(slot.checked_sub(1)? as usize)?;
        let owner = owners.get_mut(&object)?;
        owner.remaining = owner.remaining.checked_sub(1)?;
        let face = key & 255;
        if face >= 128 || !(owner.first..=owner.last).contains(&cluster) { return None; }
        let required = skip.checked_add(face)?.checked_add(1)?.checked_mul(3)?;
        let (address, logical) = if let Some(exact) = owner.exact {
            let local = cluster.checked_sub(owner.first)?;
            if required > exact.get(local as usize)?.coarse_count { return None; }
            normalized += 1;
            (0, local)
        } else {
            (slot, cluster)
        };
        // Zero only for normalized addresses. Recording the absolute pixel
        // index preserves the full zero mask without hashing the clear runs.
        let sample = [index as u32, object, material, address, logical, skip, key & 255];
        digest.update(bytemuck::cast_slice::<_, u8>(&sample.map(u32::to_le)));
        pixels += 1;
    }
    if owners.values().any(|o| o.remaining != 0) { return None; }
    Some((pixels, normalized, hex(&digest.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::super::{objects, Counts, GpuObject, ObjectKind, Parent, ShadedSlot};
    use bytemuck::Zeroable;
    use crate::cluster_draw::kit::ReplayOrder;

    fn leaf(first: u32, count: u32) -> Cluster {
        Cluster { page: MISSING, coarse_first: first, coarse_count: count, ..Cluster::zeroed() }
    }

    #[test]
    fn relocation_preserves_only_declared_exact_replays() {
        let a = [[42, 10, 81, 0], [73, 11, 101, 0]];
        let b = [[73, 11, 81, 0], [42, 10, 101, 0]];
        let hash = |keys: [u32; 3], slots: &[[u32; 4]], base: Option<u32>| {
            let leaves = [leaf(0, 384), leaf(128, 384), leaf(256, 384)];
            let mut owners = BTreeMap::new();
            for k in keys.into_iter().filter(|&k| k != 0) {
                let [object, _, cluster, _] = slots[(k >> 8) as usize - 1];
                let replay = base.filter(|_| object == 42);
                let first = replay.unwrap_or(cluster);
                owners.entry(object).or_insert(Owner {
                    first, last: first + 2, remaining: 0, exact: replay.map(|_| &leaves[..]),
                }).remaining += 1;
            }
            fingerprint(bytemuck::cast_slice(&keys.map(u32::to_le)), slots, owners).unwrap().2
        };
        let original = hash([259, 0, 258], &a, Some(80));
        assert_eq!(original, hash([515, 0, 514], &b, Some(100)));
        assert_ne!(hash([259, 0, 258], &a, None), hash([515, 0, 514], &b, None));
        assert_ne!(original, hash([259, 0, 258], &b, Some(100)));
        assert_ne!(original, hash([514, 0, 515], &b, Some(100)));
        assert_ne!(original, hash([515, 514, 0], &b, Some(100)));
        assert_ne!(original, hash([515, 0, 514], &b, Some(99)));
        for field in [1, 3] {
            let mut changed = b;
            changed[1][field] += 1;
            assert_ne!(original, hash([515, 0, 514], &changed, Some(100)));
        }
    }

    // Build the source receipt via the real object/roster join. Only the
    // three winning-key buffers below are synthetic. No GPU is required.
    fn fixture(bank_index: u32, serial: u64) -> (Value, CapturedBank) {
        let base = 17 + bank_index * 176;
        let bank = CapturedBank {
            object: 0, first_serial: serial - 1, serial, cluster_base: base, exact_replay: true,
            exact_order: ReplayOrder::capture(&[0, 3, 6, 9]),
            clusters: vec![leaf(0, 12)].into(), slots: vec![].into(),
        };
        let roster = json!({
            "camera":true,"capture_serial":serial,"banks":2,"static_clusters":17,"bank_clusters":176,
            "active":[{"bank":bank_index,"object":0,"tile":0,"source":"Building","clusters":1,
                "pages":0,"first_serial":serial - 1}]
        });
        let object = GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 0, 12, 0);
        let parents = BTreeMap::from([(0, Parent {
            lane: Some(0), cluster_min: base, cluster_max: base,
            shaded_slots: vec![ShadedSlot { cluster: base, required_triangles: 4, pixels: 2 }],
            ..Default::default()
        })]);
        let counts = Counts {
            draws: 1, faces: 2, equal: 2, shaded: 2, shaded_depth_matches: 2, retained: 2,
            ..Default::default()
        };
        let mut result = json!({
            "totals":counts.report(true),"final_shaded_pixels":2,"command_row_export_truncated":false,
        });
        objects::export(&mut result, &parents, &[counts], bytemuck::bytes_of(&object),
            &[json!({"word":0})], Some(&roster), std::slice::from_ref(&bank), true).unwrap();
        (result, bank)
    }

    #[test]
    fn relocation_joins_current_export_and_rejects_stale_or_partial_sources() {
        let (a, bank) = fixture(0, 6);
        let (b, mut moved) = fixture(1, 9);
        let slots_a = [[0, 0, 17, 0]];
        let mut slots_b = [[1, 0, 4, 0], [0, 0, 193, 0]];
        let mut keys = vec![0u32; (EXTENT.0 * EXTENT.1) as usize];
        keys[0] = 259u32.to_le();
        keys[2] = 258u32.to_le();
        let one = describe(&a, bytemuck::cast_slice(&keys), &slots_a, &[bank]).unwrap();
        assert_eq!(one["normalized_exact_replay_pixels"], 2);
        keys[0] = 515u32.to_le();
        keys[2] = 514u32.to_le();
        let data = bytemuck::cast_slice::<_, u8>(&keys);
        let check = |v: &Value, bank: &CapturedBank, slots: &[[u32; 4]]| {
            describe(v, data, slots, std::slice::from_ref(bank))
        };
        assert_eq!(one, check(&b, &moved, &slots_b).unwrap());
        // The winning ordinal 3 now identifies offset 0 instead of 9.
        // Its pixel key, owner, object record and cluster remain unchanged.
        moved.exact_order = ReplayOrder::capture(&[9, 3, 6, 0]);
        let reordered = check(&b, &moved, &slots_b).unwrap();
        assert_eq!(one["pixels_sha256"], reordered["pixels_sha256"]);
        assert_ne!(one["sources_sha256"], reordered["sources_sha256"]);
        let field = "exact_replay_coarse_indices_sha256";
        assert_ne!(one[field]["0"], reordered[field]["0"]);
        moved.exact_order = None;
        assert!(check(&b, &moved, &slots_b).is_none());
        moved.exact_order = ReplayOrder::capture(&[0, 3, 6]);
        assert!(check(&b, &moved, &slots_b).is_none());
        moved.exact_order = ReplayOrder::capture(&[0, 3, 6, 9]);
        assert!(describe(&b, &data[1..], &slots_b, std::slice::from_ref(&moved)).is_none());
        assert!(describe(&b, data, &slots_b, &[]).is_none());
        moved.serial += 1;
        assert!(check(&b, &moved, &slots_b).is_none());
        moved.serial -= 1;
        moved.first_serial += 1;
        assert!(check(&b, &moved, &slots_b).is_none());
        moved.first_serial -= 1;
        moved.clusters[0].coarse_first = 1;
        assert!(check(&b, &moved, &slots_b).is_none());
        moved.clusters[0].coarse_first = 0;
        let mut bad = b.clone();
        bad["by_object"][0]["slot_cluster_max"] = json!(194);
        assert!(check(&bad, &moved, &slots_b).is_none());
        bad = b.clone();
        bad["by_object"][0]["cluster_source"]["selection"]["serial"] = json!(8);
        assert!(check(&bad, &moved, &slots_b).is_none());
        bad = b.clone();
        bad["command_row_export_truncated"] = json!(true);
        assert!(check(&bad, &moved, &slots_b).is_none());
        for invalid in [[0,0,192,0], [0,0,194,0], [0,0,193,1], [1,0,193,0]] {
            slots_b[1] = invalid;
            assert!(check(&b, &moved, &slots_b).is_none());
        }
    }

    #[test]
    fn exact_order_needs_a_bounded_permutation_of_source_offsets() {
        let offsets = [9u32, 3, 6, 0];
        let words = offsets.map(u32::to_le);
        let bytes = bytemuck::cast_slice::<u32, u8>(&words);
        let order = ReplayOrder::capture(&offsets).unwrap();
        assert_eq!(order.triangles, 4);
        assert_eq!(&order.sha256[..], &Sha256::digest(bytes)[..]);
        for invalid in [&[][..], &[0, 0], &[0, 4], &[0, 6], &[0, u32::MAX]] {
            assert!(ReplayOrder::capture(invalid).is_none());
        }
        // Even an identity order must fit in the camera index tail.
        let n = ReplayOrder::MAX_TRIANGLES;
        let offsets = (0..=n as u32).map(|i| 3 * i).collect::<Vec<_>>();
        assert!(ReplayOrder::capture(&offsets[..n]).is_some());
        assert!(ReplayOrder::capture(&offsets).is_none());
    }

    #[test]
    fn malformed_keys_never_alias_a_complete_replay() {
        let leaves = [leaf(0, 390)];
        let check = |bytes: &[u8], skip: u32, n: u64| {
            fingerprint(bytes, &[[7, 0, 100, skip]], BTreeMap::from([(7, Owner {
                first: 100, last: 100, remaining: n, exact: Some(&leaves)
            })]))
        };
        let valid = 257u32.to_le_bytes();
        assert!(check(&valid, 128, 1).is_some());
        assert!(check(&valid, 128, 2).is_none());
        assert!(check(&valid, u32::MAX, 1).is_none());
        assert!(check(&[valid[0], valid[1], valid[2], valid[3], 0], 128, 1).is_none());
        for k in [1u32, 258, 384, 513] {
            assert!(check(&k.to_le_bytes(), 128, 1).is_none());
        }
    }
}
