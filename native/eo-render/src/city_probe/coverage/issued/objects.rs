//! Emit issued parents, including zero-pixel draws. Slot indices and bank
//! numbers are reusable. The object ID is slot[0] in this frame's scene
//! array. Use the GPU record digest to check a same-frame command join.
use super::{Check, Counts, GpuObject, ObjectKind, Parent};
use crate::{cluster_draw::kit::CapturedBank, cluster_geometry::MISSING, scene};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{cmp::Reverse, collections::BTreeMap};

// The current roster has at most 128 static parents and 16 camera banks.
// Keep the report bounded even if those policies change. Aggregates use
// every draw regardless of whether its row is exported.
const LIMIT: usize = 256;

fn role(lod: u32) -> &'static str {
    match lod {
        scene::LOD_ALWAYS => "always",
        scene::LOD_NEAR => "near",
        scene::LOD_FAR => "far",
        scene::LOD_KIT_NEAR => "kit_near",
        scene::LOD_KIT_MID => "kit_mid",
        scene::LOD_KIT_BOX => "kit_box",
        scene::LOD_LANDMARK_NEAR => "landmark_near",
        scene::LOD_LANDMARK_FAR => "landmark_far",
        scene::LOD_AUTHORED_DETAIL => "authored_detail",
        _ => "other",
    }
}

// A visible slot records the ordinal before material compaction. One
// issued ordinal outside the coarse range proves a fine selection for
// that entire slot. Occupancy alone cannot resolve the shared prefix.
fn selection(bank: &CapturedBank, p: &Parent, capture_serial: u64) -> Option<Value> {
    if bank.serial != capture_serial
        || bank.first_serial == 0
        || bank.first_serial > bank.serial
        || p.shaded_slots.is_empty()
    {
        return None;
    }
    let mut fine = BTreeMap::<u32, usize>::new();
    let (mut replay, mut exact, mut coarse, mut ambiguous) = (0, 0, 0, 0);
    for hit in &p.shaded_slots {
        let local = hit.cluster.checked_sub(bank.cluster_base)? as usize;
        let c = bank.clusters.get(local)?;
        let required = hit.required_triangles.checked_mul(3)?;
        if required == 0 || c.coarse_count == 0 || c.coarse_count % 3 != 0 {
            return None;
        }
        // The camera bank path in select_one checks both ancestor pages.
        // The cooker stores one-based, strictly forward parent links.
        // Require a root within two steps. The issued key already witnesses
        // the GPU's projection test, which we need not repeat on the CPU.
        let mut child = local;
        for _ in 0..2 {
            let link = bank.clusters.get(child)?.parent;
            if link == 0 {
                break;
            }
            let index = link as usize - 1;
            let parent = bank.clusters.get(index)?;
            if index <= child
                || parent.children == 0
                || *bank.slots.get(parent.page as usize)? == MISSING
            {
                return None;
            }
            child = index;
        }
        if bank.clusters.get(child)?.parent != 0 {
            return None;
        }
        if c.page == MISSING {
            if c.children != 0 || c.fine_count != 0 || required > c.coarse_count {
                return None;
            }
            if c.parent != 0 {
                coarse += hit.pixels;
            } else if bank.exact_replay {
                replay += hit.pixels;
            } else {
                exact += hit.pixels;
            }
            continue;
        }
        let slot = *bank.slots.get(c.page as usize)?;
        if c.children != 0 || slot == MISSING {
            // A group never emits its own fine range. Its children do.
            if required > c.coarse_count {
                return None;
            }
            coarse += hit.pixels;
        } else if c.fine_count % 3 != 0 || required > c.fine_count || !(c.error_m > 0.) {
            return None;
        } else if required > c.coarse_count {
            *fine.entry(slot).or_default() += hit.pixels;
        } else {
            ambiguous += hit.pixels;
        }
    }
    Some(json!({
        "serial":bank.serial, "page_table_source":"cpu_mirror",
        "resident_pages":bank.slots.iter().filter(|&&s| s != MISSING).count(),
        "fine_page_pixels":fine.values().sum::<usize>(), "fine_pixels_by_physical_slot":fine,
        "exact_replay_pixels":replay, "pinned_exact_pixels":exact,
        "coarse_or_ancestor_pixels":coarse, "ambiguous_pixels":ambiguous,
    }))
}

// The origin of the cluster range is independent of the source object's
// arena. In particular, a static footprint can enter a camera bank.
fn origin(
    roster: Option<&Value>, banks: &[CapturedBank], id: u32, o: &GpuObject, p: &Parent,
) -> Check<Value> {
    let r = roster.ok_or("missing_roster")?;
    let prefix = r["static_clusters"]
        .as_u64()
        .ok_or("missing_static_range")?;
    let active = r["active"].as_array().ok_or("missing_active_banks")?;
    let first = u64::from(p.cluster_min);
    let last = u64::from(p.cluster_max);
    if last < prefix {
        if active.iter().any(|a| a["object"] == id) {
            return Err("ambiguous_static_owner");
        }
        return Ok(json!({"path":"static"}));
    }
    if first < prefix || r["camera"] != true {
        return Err("invalid_camera_range");
    }
    let stride = r["bank_clusters"]
        .as_u64()
        .filter(|&v| v > 0)
        .ok_or("missing_bank_stride")?;
    let bank = (first - prefix) / stride;
    if bank >= r["banks"].as_u64().ok_or("missing_bank_capacity")? {
        return Err("bank_out_of_range");
    }
    let mut owners = active
        .iter()
        .filter(|a| a["bank"] == bank || a["object"] == id);
    let a = owners.next().ok_or("inactive_bank")?;
    let label = match o.kind {
        k if k == ObjectKind::Building as u32 => "Building",
        k if k == ObjectKind::Model as u32 => "Model",
        k if k == ObjectKind::Kit as u32 => "Kit",
        // The city discovery path admits only its rigid landmark rows.
        // Grove owners have a separate residency and ordinary draw contract.
        k if k == ObjectKind::Landmark as u32
            && matches!(o.lod_role, scene::LOD_ALWAYS | scene::LOD_LANDMARK_NEAR)
            && !crate::rigid_vegetation::grove::is_source(o) => "Landmark",
        _ => return Err("invalid_camera_kind"),
    };
    let landmark = label == "Landmark";
    let n = a["clusters"].as_u64().ok_or("missing_cluster_count")?;
    if owners.next().is_some()
        || a["object"] != id
        || a["bank"] != bank
        || a["source"] != label
        // Rigid landmarks are exact source replays keyed by their own
        // object ID. They never allocate a fine-page range.
        || (landmark && (a["tile"] != id || a["pages"] != 0))
        || n > stride
        || last - prefix - bank * stride >= n
    {
        return Err("mismatched_bank_owner");
    }
    let cut = banks.iter().find(|b| {
        b.object == id && a["first_serial"] == b.first_serial
            && u64::from(b.cluster_base) == prefix + bank * stride
            && b.clusters.len() as u64 == n && a["pages"] == b.slots.len() as u64
            && (!landmark || b.exact_replay)
    }).and_then(|b| selection(b, p, r["capture_serial"].as_u64()?));
    // The roster's tile field is an owner key, not necessarily a map tile.
    Ok(json!({
        "path":"camera_bank","bank":bank,"first_serial":a["first_serial"],
        "roster_owner":a["tile"],"cache":a["cache"],
        "clusters":n, "pages":a["pages"], "capture_serial":r["capture_serial"],
        "kit_cook":a["kit_cook"], "selection":cut
    }))
}

pub(super) fn export(
    result: &mut Value,
    parents: &BTreeMap<u32, Parent>,
    counts: &[Counts],
    objects: &[u8],
    lanes: &[Value],
    roster: Option<&Value>,
    banks: &[CapturedBank],
    post_rest: bool,
) -> Check<()> {
    let mut ordered: Vec<_> = parents
        .iter()
        .filter_map(|(&id, p)| Some((id, p, p.lane?, &counts[p.ordinal])))
        .collect();
    ordered.sort_unstable_by_key(|&(id, _, _, c)| (Reverse(c.shaded), id));
    let mut rows = Vec::with_capacity(ordered.len().min(LIMIT));
    let mut unresolved = 0;
    let mut shaded_banks = 0usize;
    let mut unavailable = 0usize;
    let mut unavailable_pixels = 0usize;
    for &(id, p, lane, c) in ordered.iter().take(LIMIT) {
        let stride = size_of::<GpuObject>();
        let start = id as usize * stride;
        let bytes = objects.get(start..start + stride).ok_or("missing_object")?;
        let o =
            bytemuck::try_pod_read_unaligned::<GpuObject>(bytes).map_err(|_| "invalid_object")?;
        let source = origin(roster, banks, id, &o, p).unwrap_or_else(|reason| {
            unresolved += 1;
            json!({"path":"unavailable","reason":reason})
        });
        if c.shaded > 0 && source["path"] == "camera_bank" {
            shaded_banks += 1;
            if source["selection"].is_null() {
                unavailable += 1;
                unavailable_pixels += c.shaded;
            }
        }
        let digest = Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        rows.push(json!({
            "object_id":id, "object_sha256":digest,
            "kind":o.object_kind(), "lod_role":o.lod_role, "role":role(o.lod_role),
            "lod_group":o.lod_group, "material_base_id":o.material, "word":lanes[lane]["word"],
            "source_first_index":o.first_index, "source_index_count":o.index_count,
            "source_base_vertex":o.base_vertex,
            "slot_cluster_min":p.cluster_min, "slot_cluster_max":p.cluster_max,
            "cluster_source":source,
            "post_rest_depth_retained_pixels":post_rest.then_some(c.retained),
            "post_rest_depth_occluded_pixels":post_rest.then_some(c.shaded - c.retained),
            "issued_faces":c.faces, "issued_winner_pixels":c.issued_pixels(),
            "final_shaded_pixels":c.shaded, "issued_minus_shaded_pixels":c.issued_pixels()-c.shaded,
        }));
    }
    result["object_export"] = json!({
        "scope":"issued_early_opaque_parents", "id_namespace":"same_frame_scene_object",
        "selection":"final_shaded_pixels_desc_then_object_id_asc", "limit":LIMIT,
        "issued_objects":ordered.len(), "omitted_objects":ordered.len()-rows.len(),
        "omitted_shaded_pixels":ordered.iter().skip(LIMIT).map(|(_,_,_,c)| c.shaded).sum::<usize>(),
        "unresolved_exported_sources":unresolved,
        "shaded_camera_bank_objects":shaded_banks,
        "unavailable_camera_selection_objects":unavailable,
        "unavailable_camera_selection_shaded_pixels":unavailable_pixels,
    });
    result["by_object"] = Value::Array(rows);
    Ok(())
}

#[test]
fn bank_selection_requires_an_issued_witness_and_matching_generation() {
    use super::ShadedSlot;
    use crate::cluster_geometry::Cluster;
    use bytemuck::Zeroable;

    let mut bank = CapturedBank {
        object: 7, first_serial: 4, serial: 6, cluster_base: 17, exact_replay: false, exact_order: None,
        clusters: vec![Cluster {
            coarse_count: 6, fine_count: 12, page: 0, error_m: 0.5, ..Cluster::zeroed()
        }].into(),
        slots: vec![3].into(),
    };
    let mut p = Parent {
        cluster_min: 17, cluster_max: 17,
        shaded_slots: vec![ShadedSlot { cluster: 17, required_triangles: 2, pixels: 9 }],
        ..Default::default()
    };
    let roster = json!({"camera":true, "capture_serial":6, "banks":1, "static_clusters":17, "bank_clusters":176,
        "active":[{"bank":0,"object":7,"source":"Kit","clusters":1,"pages":1,"first_serial":4}]});
    let kit = GpuObject::new(ObjectKind::Kit, [0.; 3], [1.; 3], 0, 12, 0);
    let read = |b: &CapturedBank, p: &Parent| {
        origin(Some(&roster), std::slice::from_ref(b), 7, &kit, p)
            .unwrap()["selection"].clone()
    };
    assert_eq!(read(&bank, &p)["ambiguous_pixels"], 9);
    assert_eq!(read(&bank, &p)["fine_page_pixels"], 0);
    bank.slots[0] = MISSING;
    assert_eq!(read(&bank, &p)["coarse_or_ancestor_pixels"], 9);
    p.shaded_slots[0].required_triangles = 3;
    assert!(read(&bank, &p).is_null());
    bank.slots[0] = 3;
    assert_eq!(read(&bank, &p)["fine_pixels_by_physical_slot"]["3"], 9);
    bank.first_serial = 5;
    assert!(read(&bank, &p).is_null());
    bank.first_serial = 4;
    bank.serial = 5; // Same allocation, different frame's physical slots.
    assert!(read(&bank, &p).is_null());
    bank.serial = 7;
    assert!(read(&bank, &p).is_null());
    bank.serial = 3;
    assert!(read(&bank, &p).is_null());
    bank.serial = 6;
    bank.clusters[0].page = MISSING;
    bank.clusters[0].coarse_count = 12;
    bank.clusters[0].fine_count = 0;
    bank.slots = Box::default();
    bank.exact_replay = true;
    bank.exact_order = crate::cluster_draw::kit::ReplayOrder::capture(&[0, 3, 6, 9]);
    assert_eq!(selection(&bank, &p, 6).unwrap()["exact_replay_pixels"], 9);
    p.shaded_slots.clear();
    assert!(selection(&bank, &p, 6).is_none());
}

#[test]
fn camera_selection_needs_both_ancestor_pages_and_a_root() {
    use super::ShadedSlot;
    use crate::cluster_geometry::Cluster;
    use bytemuck::Zeroable;

    let leaf = Cluster {
        coarse_count: 6, fine_count: 12, page: 0, parent: 2, error_m: 0.5, ..Cluster::zeroed()
    };
    let group = Cluster { page: 1, children: 2, parent: 3, error_m: 1., ..leaf };
    let root = Cluster { page: 2, parent: 0, error_m: 2., ..group };
    let mut bank = CapturedBank {
        object: 7, first_serial: 4, serial: 6, cluster_base: 17, exact_replay: false, exact_order: None,
        clusters: vec![leaf, group, root].into(),
        slots: vec![3, 7, 11].into(),
    };
    let p = Parent {
        shaded_slots: vec![ShadedSlot { cluster: 17, required_triangles: 3, pixels: 9 }],
        ..Default::default()
    };
    assert_eq!(selection(&bank, &p, 6).unwrap()["fine_page_pixels"], 9);
    bank.slots[2] = MISSING;
    assert!(selection(&bank, &p, 6).is_none());
    bank.slots[2] = 11;
    bank.slots[1] = MISSING;
    assert!(selection(&bank, &p, 6).is_none());
    bank.slots[1] = 7;
    bank.clusters[1].parent = 4; // Missing grandparent.
    assert!(selection(&bank, &p, 6).is_none());
    bank.clusters[1].parent = 2; // Self-cycle.
    assert!(selection(&bank, &p, 6).is_none());
    bank.clusters[1].parent = 3;
    bank.clusters[2].parent = 2; // Cycle from the second ancestor.
    assert!(selection(&bank, &p, 6).is_none());
}

#[test]
fn bounded_rows_keep_largest_shaded_parent_then_lowest_ids_and_report_omissions() {
    let n = LIMIT + 3;
    let parents = (0..n)
        .map(|i| {
            (
                i as u32,
                Parent {
                    ordinal: i,
                    lane: Some(0),
                    ..Default::default()
                },
            )
        })
        .collect();
    let counts: Vec<_> = (0..n)
        .map(|i| Counts {
            draws: 1,
            faces: 1,
            equal: 5,
            shaded: if i == n - 1 { 5 } else { 2 },
            ..Default::default()
        })
        .collect();
    let objects = vec![GpuObject::new(ObjectKind::Building, [0.; 3], [1.; 3], 0, 3, 0); n];
    let mut result = json!({});
    export(
        &mut result,
        &parents,
        &counts,
        bytemuck::cast_slice(&objects),
        &[json!({"word":0})],
        Some(&json!({"static_clusters":1,"active":[]})),
        &[],
        false,
    )
    .unwrap();
    let rows = result["by_object"].as_array().unwrap();
    assert_eq!(rows.len(), LIMIT);
    assert_eq!(rows[0]["object_id"], n - 1);
    assert_eq!(rows[1]["object_id"], 0);
    assert_eq!(rows[LIMIT - 1]["object_id"], LIMIT - 2);
    assert_eq!(result["object_export"]["omitted_objects"], 3);
    assert_eq!(result["object_export"]["omitted_shaded_pixels"], 6);
}
