//! On-demand CPU streamer state after the city's existing offscreen submission.
//! No extra pumps, polling, GPU waits or changes to admission. The bench
//! predicates take their existing short queue locks only on a requested read.
use super::Command;
use serde_json::{Value, json};

pub(super) fn snapshot(
    frame: u64,
    sources: (&crate::models::ModelRuntime, &crate::props::PropsRuntime),
    renderer: &eo_render::Renderer,
) -> Value {
    let (m, p) = sources;
    // Use the bench predicates directly. They inspect live worker queues, so
    // the properties are point samples, not an atomic snapshot across workers.
    // Disabled props settle trivially. Failed models and deferred packs can
    // also settle. Keep these separate from identity and GPU draw evidence.
    let props = json!({
        "settled": p.settled(),
        "enabled": p.on,
        "gpu_enabled": renderer.props.get().is_some_and(|gpu| gpu.enabled()),
        "evicting": p.pump_bound(),
        "errors": p.errors.len(),
        "breakaway": p.breakaway_coverage(),
        "breakaway_pages": renderer.props.get().map(|gpu| gpu.loose_page_status()),
        "tiles_planned_total": p.stats.tiles_planned,
        "bytes_queued_total": p.stats.bytes_queued,
    });
    let models = json!({
        "settled": m.settled(),
        "view_gated": m.model_gated,
        "kit_maps_ready": m.kit_maps_ready(),
        "resident": m.residency.resident,
        "failed": m.stats.failed.len(),
        "arena_full_total": m.residency.arena_full,
        "stale_models_and_kit": m.stale(),
        "shared_upload_jobs": m.uploads.pending(),
        "bytes_uploaded_total": m.stats.bytes_uploaded,
        "street_tiles_held": crate::startup::street_tiles_held(),
    });
    // Absent runtime components remain null. Report the current deferred
    // counts where exposed, not the cumulative number of failed admissions.
    let kit = m.kit.as_ref().map(|k| json!({
        "updates": k.updates, "requested": k.requested(), "deferred": k.deferred_count(),
        "near": k.stats.resident_near, "mid": k.stats.resident_mid,
        "triangles": k.stats.resident_triangles,
        "demand": k.demand_status(renderer),
    }));
    let street = m.street.as_ref().map(|s| json!({
        "updates": s.updates, "deferred": s.deferred_count(), "resident": s.stats.resident,
    }));
    let structures = m.structures.as_ref().map(|s| json!({
        "updates": s.updates, "resident": s.stats.resident,
    }));
    let cc0 = m.cc0.as_ref().map(|c| json!({
        "settled": c.settled(), "runtime_finished": c.stats.ready_at_ms.is_some(),
        "failed": c.stats.failed.len(), "neutral_scans": c.stats.neutral_scans.len(),
        "neutral_detail": c.stats.neutral_detail.len(), "pinned_only": c.stats.pinned_only_scans.len(),
        "unregistered_uv4k": c.stats.unregistered_uv4k.len(), "unqueued_uv4k": c.stats.unqueued_uv4k_layers,
    }));
    json!({
        "schema": "city-stream-v1", "presented_frame": frame,
        "scope": "CPU work after submit. Disabled, deferred and failed sources may settle. GPU and page feedback are separate.",
        "props": props, "models": models, "kit": kit, "street": street, "structures": structures, "cc0": cc0,
    })
}

// Share one observation within a drained presentation only. A pending edit
// may have superseded the request's revision. The app can still be pumping
// SF assets under a regional view, or be between the two cameras on a jump.
pub(super) fn attach(
    cache: &mut Option<Value>,
    command: &Command,
    reply: &mut Value,
    offscreen_city: bool,
    observe: impl FnOnce() -> Value,
) {
    if !offscreen_city || !matches!(command, Command::Frame { .. } | Command::Status { .. })
        || reply["revision"].as_str().is_none()
        || reply["revision"] != reply["presented_revision"]
        || reply.get("planet").is_some_and(|p| {
            !matches!(p["view"].as_str(), Some("city" | "player")) || p["input_active"] != false
        })
    {
        return;
    }
    reply["rendering"]["city_stream"] = cache.get_or_insert_with(observe).clone();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn city_stream_only_samples_current_city_requests_once_per_presentation() {
        let status = Command::Status { actor: "display".into(), include_features: false };
        let frame = Command::Frame { revision: Some("abc-2".into()), native_frame: true, lamp_edit: None };
        let current = json!({
            "revision": "abc-2", "presented_revision": "abc-2", "rendering": {},
            "planet": {"view": "player", "input_active": false},
        });
        let mut cache = None;
        for (is_city, cmd, path, value) in [
            (false, &status, "/planet/view", json!("city")),
            (true, &Command::Features {}, "/planet/view", json!("city")),
            (true, &frame, "/planet/view", json!("streaming")),
            (true, &status, "/planet/view", json!("walking")),
            (true, &frame, "/planet/input_active", json!(true)),
            (true, &status, "/presented_revision", json!("abc-3")),
            (true, &frame, "/revision", Value::Null),
        ] {
            let mut rejected = current.clone();
            *rejected.pointer_mut(path).unwrap() = value;
            attach(&mut cache, cmd, &mut rejected, is_city, || panic!("ineligible observation"));
            assert!(rejected["rendering"].get("city_stream").is_none());
            assert!(cache.is_none());
        }
        let mut a = current.clone();
        attach(&mut cache, &status, &mut a, true, || json!({"presented_frame": 7}));
        let mut b = current.clone();
        attach(&mut cache, &frame, &mut b, true, || panic!("sampled twice"));
        assert_eq!(a["rendering"]["city_stream"]["presented_frame"], 7);
        assert_eq!(a, b);
        b["revision"] = json!("old");
        b["rendering"] = json!({});
        attach(&mut cache, &frame, &mut b, true, || panic!("stale reply"));
        assert!(b["rendering"].get("city_stream").is_none());

        let mut city = current;
        city["planet"]["view"] = json!("city");
        attach(&mut None, &status, &mut city, true, || json!({"presented_frame": 8}));
        assert_eq!(city["rendering"]["city_stream"]["presented_frame"], 8);
    }
}
