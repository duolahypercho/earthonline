//! Emit issued parents, including zero-pixel draws. Slot indices and bank
//! numbers are reusable. The object ID is slot[0] in this frame's scene
//! array. Use the GPU record digest to check a same-frame command join.
use super::{Check, Counts, GpuObject, ObjectKind, Parent};
use crate::scene;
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

// The origin of the cluster range is independent of the source object's
// arena. In particular, a static footprint can enter a camera bank.
fn origin(roster: Option<&Value>, id: u32, kind: u32, p: &Parent) -> Check<Value> {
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
    let label = match kind {
        k if k == ObjectKind::Building as u32 => "Building",
        k if k == ObjectKind::Model as u32 => "Model",
        k if k == ObjectKind::Kit as u32 => "Kit",
        _ => return Err("invalid_camera_kind"),
    };
    let n = a["clusters"].as_u64().ok_or("missing_cluster_count")?;
    if owners.next().is_some()
        || a["object"] != id
        || a["bank"] != bank
        || a["source"] != label
        || n > stride
        || last - prefix - bank * stride >= n
    {
        return Err("mismatched_bank_owner");
    }
    // The roster's tile field is an owner key, not necessarily a map tile.
    Ok(json!({
        "path":"camera_bank","bank":bank,"first_serial":a["first_serial"],
        "roster_owner":a["tile"],"cache":a["cache"]
    }))
}

pub(super) fn export(
    result: &mut Value,
    parents: &BTreeMap<u32, Parent>,
    counts: &[Counts],
    objects: &[u8],
    lanes: &[Value],
    roster: Option<&Value>,
) -> Check<()> {
    let mut ordered: Vec<_> = parents
        .iter()
        .filter_map(|(&id, p)| Some((id, p, p.lane?, &counts[p.ordinal])))
        .collect();
    ordered.sort_unstable_by_key(|&(id, _, _, c)| (Reverse(c.shaded), id));
    let mut rows = Vec::with_capacity(ordered.len().min(LIMIT));
    let mut unresolved = 0;
    for &(id, p, lane, c) in ordered.iter().take(LIMIT) {
        let stride = size_of::<GpuObject>();
        let start = id as usize * stride;
        let bytes = objects.get(start..start + stride).ok_or("missing_object")?;
        let o =
            bytemuck::try_pod_read_unaligned::<GpuObject>(bytes).map_err(|_| "invalid_object")?;
        let source = origin(roster, id, o.object_kind(), p).unwrap_or_else(|reason| {
            unresolved += 1;
            json!({"path":"unavailable","reason":reason})
        });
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
    });
    result["by_object"] = Value::Array(rows);
    Ok(())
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
