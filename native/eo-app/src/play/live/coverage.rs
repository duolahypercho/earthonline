//! The panel observes the existing camera. An ordinary host exposes residency
//! without GPU observation. An instrumented play host can additionally copy a
//! single bounded counter range, at most once per second while this tab is open.
use super::*;
use eo_render::rt_scene::lumen_evidence::{self as evidence, live::Readback};
use eo_ui::photo::PhotoRow;

#[derive(Default)]
pub(super) struct Coverage {
    next: Option<Instant>,
    pending: Option<(Readback, u64)>,
    pub(super) sample: Value,
}

impl Session {
    pub(in crate::play) fn observe_cards(&mut self, renderer: &eo_render::Renderer) -> bool {
        if !self
            .drawer
            .page(&self.scene)
            .is_some_and(|i| PAGES[i].0 == "Lumen coverage")
        {
            if self.coverage.next.is_some() {
                self.coverage = Coverage::default();
            }
            return false;
        }
        let c = &mut self.coverage;
        c.retain_revision(self.scene.version);
        if let Some((read, revision)) = c.pending.as_ref() {
            match read.try_read(renderer) {
                Ok(None) => return false,
                Ok(Some(mut data)) => {
                    data["revision"] = json!(revision);
                    data["state"] = json!("recorded");
                    c.sample = data;
                }
                Err(error) => c.sample = json!({"state":"unavailable", "revision":revision, "reason":error.to_string()}),
            }
            c.pending = None;
        }
        if c.next.is_some_and(|when| Instant::now() < when) {
            return false;
        }
        c.next = Some(Instant::now() + std::time::Duration::from_secs(1));
        if !evidence::enabled() {
            c.sample = json!({"state":"residency", "revision":self.scene.version,
                "reason":"GPU counters require --devlogs and EO_LUMEN_EVIDENCE=1 at launch",
                "cards":renderer.view_rt_scene().map(|s| s.lumen_surface_cache_stats())});
            return false;
        }
        true
    }

    pub(in crate::play) fn receive_cards(&mut self, read: Result<Readback>) {
        match read {
            Ok(r) => self.coverage.pending = Some((r, self.scene.version)),
            Err(error) => {
                self.coverage.sample = json!({"state":"unavailable","revision":self.scene.version,"reason":error.to_string()})
            }
        }
    }
}

fn pair(label: &str, matched: &Value, total: &Value, note: &str) -> PhotoRow {
    let Some((m, n)) = matched.as_u64().zip(total.as_u64()).filter(|(m, n)| m <= n) else {
        return PhotoRow::new(label, "Unavailable".into(), None).note(note);
    };
    let ratio = (n > 0).then(|| m as f32 / n as f32);
    PhotoRow::new(label, format!("{m} / {n}"), ratio).note(note)
}

impl Coverage {
    /// The inspector is assembled before this frame's readback is serviced.
    /// Keep the rate limit even if a control is being continuously adjusted.
    pub(super) fn retain_revision(&mut self, current: u64) {
        if self.pending.as_ref().is_some_and(|(_, revision)| *revision != current) {
            self.pending = None;
        }
        if !self.sample.is_null() && self.sample["revision"].as_u64() != Some(current) {
            self.sample = Value::Null;
        }
    }

    pub(super) fn rows(&self) -> Vec<PhotoRow> {
        let s = &self.sample;
        let Some(state) = s["state"].as_str() else {
            return vec![
                PhotoRow::new("Lumen", "Waiting".into(), None)
                    .note("Waiting for the first camera sample"),
            ];
        };
        let title = s["frame"].as_u64().map_or_else(
            || "Coverage".into(),
            |f| format!("Frame {f} · r{}", s["revision"]),
        );
        let mut rows = vec![
            PhotoRow::new(&title, state.into(), None).note(
                s["reason"]
                    .as_str()
                    .unwrap_or("Single sampled draw. Counts are lookups, not screen pixels."),
            ),
        ];
        let cards = &s["cards"];
        if cards["bound"] != true {
            rows.push(
                PhotoRow::new("Surface cache", "Unavailable".into(), None)
                    .note("See Technology for ray tracing and GI prerequisites"),
            );
            return rows;
        }
        let life = &cards["lifecycle"];
        let visibility = &life["visibility"];
        rows.push(pair(
            "Resident pages",
            &cards["cards"],
            &cards["page_budget"]["capacity"],
            "Occupied page slots in the surface cache",
        ));
        if let Some(waiting) = life["awaiting_sync"].as_bool() {
            let reason = visibility["fallback"].as_str().map(|s| s.replace('_', " "));
            let state = if waiting {
                "Awaiting sync"
            } else if reason.is_some() {
                "Reuse off"
            } else {
                "Synchronized"
            };
            rows.push(PhotoRow::new("Page state", state.into(), None).note(
                if waiting {
                    "A scene change invalidated these pages. Previous samples cannot describe this draw."
                } else {
                    reason.as_deref().unwrap_or("No scene update pending at the sampled frame")
                },
            ));
            if waiting {
                return rows;
            }
        }
        rows.push(pair(
            "Reused pages",
            &visibility["reused_pages"],
            &cards["cards"],
            "Static intersections retained in this draw. Lighting is refreshed.",
        ));
        rows.push(
            PhotoRow::new(
                "Recaptured",
                visibility["recaptured_pages"].to_string(),
                None,
            )
            .note(&format!(
                "{} evicted · {} invalidations · awaiting sync {}",
                visibility["evicted_pages"], life["invalidations"], life["awaiting_sync"]
            )),
        );
        let c = &s["counters"];
        if !c.is_object() || state != "recorded" {
            return rows;
        }
        let trace = &c["visibility"];
        let raster = &c["multiview"];
        if let (Some(reused), Some(ray), Some(direct)) = (
            trace["reused_texels"].as_u64(),
            trace["retraced_texels"].as_u64(),
            raster["raster_hits"].as_u64(),
        ) {
            rows.push(PhotoRow::new("Card texels", format!("{ray} traced"), None)
                .note(&format!("{direct} rasterized · {reused} reused · confirmed raster hits count as rays")));
        }
        for (name, key) in [("Far diffuse", "diffuse_probes"), ("Far reflections", "reflections")] {
            let lane = &c["far_field"][key];
            if let Some(used) = lane["used"].as_u64() {
                rows.push(pair(name, &lane["changed"], &lane["queries"],
                    &format!("Light changes per far query · {used} walls selected before final shading")));
            }
        }
        rows.push(pair(
            "Matched lookups",
            &c["matched"],
            &c["lookups"],
            "Includes directional cache updates",
        ));
        rows.push(
            PhotoRow::new("Fallback", c["fallback"].to_string(), None).note(&format!(
                "{} unsupported · {} unregistered · {} out of bounds · {} uncovered",
                c["unsupported"], c["unregistered"], c["outside_bounds"], c["no_coverage"]
            )),
        );
        rows.push(
            PhotoRow::new(
                "Stale light words",
                c["direct_lighting"]["stale_words"].to_string(),
                None,
            )
            .note("Nonzero counts invalidate the draw and are reported as an error"),
        );
        for (name, path) in [("Hair · screen", "screen"), ("Hair · traced", "traced")] {
            let lane = &c["groom"][path];
            if let Some(total) = lane["queries"].as_u64().filter(|n| *n > 0) {
                let note = format!(
                    "Probe light changed on {} rays · peak loss {:.1}%",
                    lane["radiance_changed"], 100. * lane["max_loss"].as_f64().unwrap_or_default()
                );
                rows.push(pair(name, &lane["attenuated"], &json!(total), &note));
            }
        }
        let filter = &c["probe_filter"];
        if filter["cells"].as_u64().is_some_and(|n| n > 0) {
            rows.push(pair(
                "Probe filter",
                &filter["radiance_changed"],
                &filter["cells"],
                &format!("Changed light before gather · {} cells used {} neighbour taps",
                    filter["shared"], filter["positive_taps"]),
            ));
        }
        let final_gather = &s["final_gather"];
        for (label, accepted, fallback) in [
            ("Lite gather", "lite_receivers", "lite_fallback"),
            ("ReSTIR gather", "restir_receivers", "restir_fallback"),
        ] {
            if let Some((hit, miss)) = final_gather[accepted]
                .as_u64()
                .zip(final_gather[fallback].as_u64())
            {
                rows.push(pair(label, &json!(hit), &json!(hit + miss),
                    "Accepted / all tested half-rate diffuse receivers. Unaccepted samples use the original path."));
            }
        }
        if let Some(classes) = c["coverage_by_class"].as_object() {
            for (label, class) in classes {
                rows.push(pair(
                    label,
                    &class["matched"],
                    &class["lookups"],
                    &format!(
                        "{} captured texels · {} fallback lookups",
                        class["captured_texels"], class["fallback"]
                    ),
                ));
            }
        }
        if let Some(passes) = s["submissions"]["passes"].as_object() {
            for (name, pass) in passes {
                rows.push(
                    PhotoRow::new(
                        &name.replace('_', " "),
                        pass["status"]
                            .as_str()
                            .unwrap_or("unknown")
                            .replace('_', " "),
                        None,
                    )
                    .note("Submission to the sampled camera, independent of visible coverage"),
                );
            }
        }
        rows
    }
}

#[test]
fn engine_dock_coverage_separates_raster_from_retracing_and_hides_invalidated_counts() {
    let mut c = Coverage::default();
    c.sample = json!({"frame":31, "revision":3, "state":"recorded",
        "cards":{"bound":true, "cards":1, "page_budget":{"capacity":2},
            "lifecycle":{"awaiting_sync":false, "invalidations":0,
                "visibility":{"reused_pages":0,"recaptured_pages":1,"evicted_pages":0}}},
        "counters":{"visibility":{"reused_texels":32, "retraced_texels":160},
            "multiview":{"raster_hits":64, "confirmed_hits":10},
            "far_field":{"diffuse_probes":{"used":5,"queries":8,"changed":3}},
            "groom":{"screen":{"queries":0,"attenuated":0,"radiance_changed":0,"max_loss":null},
                "traced":{"queries":14,"attenuated":5,"radiance_changed":2,"max_loss":0.25}},
            "probe_filter":{"cells":23,"shared":12,"positive_taps":29,"radiance_changed":8},
            "lookups":6,"matched":5}});
    let rows = c.rows();
    assert!(rows.iter().any(|r| r.label == "Card texels" && r.value == "160 traced"));
    assert!(rows.iter().any(|r| r.label == "Far diffuse" && r.value == "3 / 8"));
    assert!(!rows.iter().any(|r| r.label == "Far reflections"));
    let groom = rows.iter().find(|r| r.label == "Hair · traced").unwrap();
    assert!(rows.iter().any(|r| r.label == "Probe filter" && r.value == "8 / 23"));
    assert_eq!(groom.value, "5 / 14");
    assert_eq!(groom.note.as_deref(), Some("Probe light changed on 2 rays · peak loss 25.0%"));
    assert!(!rows.iter().any(|r| r.label == "Hair · screen"));
    c.sample["cards"]["lifecycle"]["awaiting_sync"] = json!(true);
    let rows = c.rows();
    assert!(rows.iter().any(|r| r.label == "Page state" && r.value == "Awaiting sync"));
    assert!(!rows.iter().any(|r| matches!(r.label.as_str(), "Card texels" | "Matched lookups" | "Reused pages" | "Far diffuse" | "Hair · traced" | "Probe filter")));
}

#[test]
fn engine_dock_coverage_distinguishes_cached_metadata_and_measured_hits() {
    let mut c = Coverage::default();
    assert_eq!(c.rows()[0].value, "Waiting");
    c.sample = json!({"frame":44,"revision":7,"state":"residency",
        "cards":{"bound":true,"cards":4,"page_budget":{"capacity":10},"lifecycle":{
            "visibility":{"reused_pages":1,"recaptured_pages":3,"evicted_pages":0},
            "invalidations":1,"awaiting_sync":false}}});
    assert_eq!(c.rows()[1].frac, Some(0.4));
    assert!(!c.rows().iter().any(|r| r.label == "Matched lookups"));
    c.sample["state"] = json!("recorded");
    c.sample["counters"] = json!({"lookups":10,"matched":2,"coverage_by_class":{
        "skinned":{"matched":0,"lookups":0,"fallback":0,"captured_texels":0}}});
    let rows = c.rows();
    assert_eq!(rows[0].label, "Frame 44 · r7");
    assert!(
        rows.iter()
            .any(|r| r.label == "Matched lookups" && r.frac == Some(0.2))
    );
    assert!(
        rows.iter()
            .any(|r| r.label == "skinned" && r.frac.is_none())
    );
    assert_eq!(pair("test", &json!(6), &json!(2), "").value, "Unavailable");
    let deadline = Instant::now() + std::time::Duration::from_secs(1);
    c.next = Some(deadline);
    c.retain_revision(7);
    assert_eq!(c.rows()[0].label, "Frame 44 · r7");
    c.retain_revision(8);
    assert_eq!(c.rows()[0].value, "Waiting");
    assert!(!c.rows().iter().any(|r| r.label == "Matched lookups"));
    assert_eq!(c.next, Some(deadline));
}
