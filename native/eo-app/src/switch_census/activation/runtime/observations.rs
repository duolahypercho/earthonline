//! Renderer evidence for a single live report. Compilation, attachment,
//! registration and upload each answer a different question.
use serde_json::{Value, json};

pub(super) fn fleet(rows: &mut Value, inventory: crate::boats::Inventory, loaded: bool, revision: &str) {
    for (name, count, measure) in [
        ("boats", inventory.hulls, "uploaded hulls"),
        ("boat-motion", inventory.afloat, "afloat poses"),
        ("boat-interiors", inventory.close, "hulls with a close mesh"),
    ] {
        let Some(row) = rows.get_mut(name) else { continue };
        if row["resolved"] != true || !row["inactive_reason"].is_null() { continue; }
        row["initialized"] = json!(inventory.ready);
        if !inventory.ready {
            row["inactive_reason"] = json!(if loaded && inventory.slots == 0 {
                "no fleet allocated"
            } else { "waiting for the fleet upload" });
            continue;
        }
        row["scene_eligible"] = json!(count > 0);
        if count == 0 {
            row["inactive_reason"] = json!(format!("no {measure}"));
        } else {
            row["last_effect"] = json!({"resident_count":count, "measure":measure, "revision":revision});
        }
    }
}

pub(super) fn record(name: &str, item: &Value, rendering: &Value, revision: &str, row: &mut Value) {
    if item["configured"].is_boolean() {
        if let Some(field) = row["field"].as_str() {
            let key = field.rsplit('.').next().unwrap_or(field);
            if let Some(compiled) = rendering["shader_features"][key].as_bool() {
                row["shader_compiled"] = json!(compiled);
            }
        }
    }
    let pass = match name {
        "rt-shadows" => Some("rt_shadow"),
        "rt-gi" => Some("rt_gi"),
        "rt-reflect" => Some("rt_reflect"),
        "rt-contact" => Some("rt_contact"),
        "restir-di" => Some("restir_di"),
        "restir-final-visibility" => Some("restir_final_visibility"),
        "restir-ordered-proposals" => Some("restir_ordered_proposals"),
        "restir-split-direct" => Some("restir_split_direct"),
        "radiance-cache" => Some("radiance_cache"),
        "sharc" => Some("sharc"),
        "path-trace" => Some("path_trace"),
        "lumen-reflection-hemisphere" => Some("lumen_reflection_hemisphere"),
        _ => None,
    };
    if let Some(attached) = pass.and_then(|k| rendering["gpu_passes"][k].as_bool()) {
        row["pass_attached"] = json!(attached);
        row["observed_revision"] = json!(revision);
        if attached && row["initialized"].is_null() {
            row["initialized"] = json!(true);
        }
    }
    let agents = &rendering["agents"];
    match name {
        "metahuman-actor" => portraits(&agents["metahuman_actor"], "uploaded", agents, revision, row),
        "metahuman-crowd" => portraits(&agents["metahuman_crowd"], "live_slot", agents, revision, row),
        "npc-live-motion" | "npc-realism" => {
            if let Some(enabled) = agents[name.replace('-', "_")].as_bool() {
                row["runtime_enabled"] = json!(enabled);
                row["observed_revision"] = json!(revision);
            }
        }
        "nanite-pages" | "nanite-lod" => pages(&rendering["nanite_pages"], name, revision, row),
        "nanite-displacement" => displacement(&rendering["nanite_pages"], revision, row),
        _ => {}
    }
}

fn portraits(pack: &Value, upload: &str, agents: &Value, revision: &str, row: &mut Value) {
    let Some(pipeline) = agents["pipeline"].as_str() else { return };
    row["agent_pipeline"] = json!(pipeline);
    row["observed_revision"] = json!(revision);
    if !agents["fallback_reason"].is_null() {
        row["pipeline_fallback"] = agents["fallback_reason"].clone();
    }
    let Some(members) = pack["members"].as_array() else { return };
    let models = members.iter().filter(|m| m["model"].is_u64()).count();
    let slots = members.iter().filter(|m| m["model"].is_u64() && match upload {
        "uploaded" => m[upload]["slot"].is_u64(),
        _ => m[upload].is_u64(),
    }).count();
    row["registered_models"] = json!(models);
    row["uploaded_models"] = json!(slots);
    row["initialized"] = json!(models > 0);
}

fn displacement(report: &Value, revision: &str, row: &mut Value) {
    let charts = &report["displacement"];
    let Some(state) = charts["state"].as_str() else { return };
    row["displacement"] = charts.clone();
    row["initialized"] = json!(charts["diced_assets"].as_u64().map(|n| n > 0));
    row["scene_eligible"] = json!(charts["placed"].as_u64().map(|n| n > 0));
    if row["resolved"] == false { return; }
    if !report["fallback"].is_null() {
        row["fallback"] = report["fallback"].clone();
        return;
    }
    if state != "adaptive_patches" {
        // Ordinary draws and the shared hierarchy may still use the cooked surface.
        if state != "disabled" {
            row["fallback"] = json!(state);
        }
        if !matches!(state, "ordinary_draw" | "shared_hierarchy") && row["inactive_reason"].is_null() {
            row["inactive_reason"] = json!(state.replace('_', " "));
        }
        return;
    }
    let runtime = &report["runtime"];
    let feedback = &runtime["feedback"];
    if report["applied"] == true && report["nanite_lod"] == true && feedback["state"] == "measured"
        && feedback["source_revision"] == revision && feedback["source_frame"].is_u64()
        && runtime["tessellated_patches"].is_u64() && runtime["tessellated_triangles"].is_u64()
    {
        row["feedback"] = json!({
            "revision":revision, "frame":feedback["source_frame"],
            "tessellated_patches":runtime["tessellated_patches"],
            "tessellated_triangles":runtime["tessellated_triangles"],
            "pre_depth_samples":runtime["tessellated_visible_samples"],
            "shortened_pre_depth_samples":runtime["shortened_visible_samples"],
        });
    }
}

#[cfg(test)]
#[test]
fn nanite_displacement_launch_evidence_distinguishes_cook_and_current_draw() {
    let observe = |pages: &Value, revision: &str| {
        let mut row = json!({"resolved":true});
        record("nanite-displacement", &Value::Null, &json!({"nanite_pages":pages}), revision, &mut row);
        row
    };
    let mut pages = json!({
        "applied":true, "nanite_lod":true,
        "displacement":{"state":"adaptive_patches", "placed":1, "diced_assets":1},
        "runtime":{"feedback":{"state":"measured", "source_frame":9, "source_revision":"a-2"},
            "tessellated_patches":3, "tessellated_triangles":8, "tessellated_visible_samples":0}
    });
    let active = observe(&pages, "a-2");
    assert_eq!(active["initialized"], true);
    assert_eq!(active["feedback"]["tessellated_triangles"], 8);
    assert_eq!(active["feedback"]["pre_depth_samples"], 0);
    assert!(active["feedback"]["shortened_pre_depth_samples"].is_null());
    assert!(observe(&pages, "a-3")["feedback"].is_null());
    pages["displacement"] = json!({"state":"height_scan_unavailable", "placed":0, "diced_assets":0});
    let missing = observe(&pages, "a-2");
    assert_eq!(missing["fallback"], "height_scan_unavailable");
    assert_eq!(missing["scene_eligible"], false);
    assert!(missing["feedback"].is_null());
}

fn pages(report: &Value, name: &str, revision: &str, row: &mut Value) {
    let Some(applied) = report["applied"].as_bool() else { return };
    let ready = match (name, applied) {
        ("nanite-lod", true) => report["nanite_lod"].as_bool(),
        _ => Some(applied),
    };
    row["initialized"] = json!(ready);
    if !report["fallback"].is_null() {
        row["fallback"] = report["fallback"].clone();
    }
    if ready != Some(true) { return; }
    row["effective_pages"] = report["effective_pages"].clone();
    let feedback = &report["runtime"]["feedback"];
    if feedback["state"] == "measured" && feedback["source_revision"] == revision
        && feedback["source_frame"].is_u64() {
        row["feedback"] = json!({
            "revision":revision, "frame":feedback["source_frame"],
            "shading_active":feedback["source_shading_active"]
        });
    }
}
