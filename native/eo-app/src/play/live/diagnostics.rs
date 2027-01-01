//! Status comes from the shared presentation and feature reporters, never
//! from launch switches alone. A delayed GPU sample keeps its frame ID.
use super::*;
use eo_ui::photo::PhotoRow;

#[derive(Default)]
pub(super) struct Diagnostics {
    samples: VecDeque<f64>,
    last: Option<u64>,
    last_features: Option<Instant>,
    fields: Vec<PhotoRow>,
    errors: VecDeque<PhotoRow>,
}

fn ms(v: &Value) -> String {
    v.as_f64()
        .filter(|n| n.is_finite() && *n >= 0.)
        .map(|n| format!("{n:.1}"))
        .unwrap_or_else(|| "—".into())
}

fn state(label: &str, active: &Value, reason: &Value) -> PhotoRow {
    let shown = match active.as_bool() {
        Some(true) => "Active",
        Some(false) => "Off",
        None => "Unknown",
    };
    let mut row = PhotoRow::new(label, shown.into(), None);
    if let Some(text) = reason.as_str().filter(|s| !s.is_empty()) {
        row = row.note(&text.replace('_', " "));
    }
    row
}

fn features(v: &Value) -> Vec<PhotoRow> {
    let n = &v["nanite_pages"];
    let shadows = &v["virtual_shadow_maps"];
    let passes = &v["gpu_passes"];
    let local = &passes["restir_receivers"];
    let mut out = vec![
        if n.is_object() {
            state("Nanite pages", &n["applied"], &n["fallback"])
        } else {
            PhotoRow::new("Nanite pages", "Unavailable".into(), None)
                .note("No cluster renderer for this view")
        },
        state(
            "Virtual shadows",
            &shadows["active"],
            &shadows["fallback_reason"],
        ),
        state(
            "MegaLights DI",
            local.get("active").unwrap_or(&passes["restir_di"]),
            &local["fallback_reason"],
        ),
    ];
    if let Some(mode) = local["history_validation"].as_str() {
        out.push(
            PhotoRow::new("DI history", mode.replace('_', " "), None)
                .note("Checks the current emitter before accepting a previous light sample"),
        );
    }
    let far = &v["rt_scene"]["far_tiles"];
    if let Some(available) = far["available"].as_bool() {
        let status = if available { "Resident" } else { "Unavailable" };
        let reason = far["fallback_reason"]
            .as_str()
            .unwrap_or("geometry only")
            .replace('_', " ");
        out.push(
            PhotoRow::new("Far ray geometry", status.into(), None).note(&format!(
                "{} installed · {} pending · {} over limit · {reason}",
                far["installed"], far["pending"], far["over_capacity"]
            )),
        );
    }
    let software = &passes["software_vehicles"];
    if software.is_object() {
        let mut row = state(
            "Vehicle sky blockers",
            &software["active"],
            &software["fallback"],
        );
        if software["active"] == true {
            row = row.note(&format!(
                "{} vehicle models · {} frames · opaque bounds only",
                software["registered_models"], software["frames"]
            ));
        }
        out.push(row);
    }
    let atlas = &passes["local_shadow_receivers"];
    if atlas.is_object() {
        let mut row = state("Lamp shadows", &atlas["active"], &atlas["fallback_reason"]);
        if atlas["active"] == true {
            row = row.note(&format!(
                "{} · {} lamp slots · {} changed caster bounds",
                atlas["owner"]
                    .as_str()
                    .unwrap_or("Unknown owner")
                    .replace('_', " "),
                atlas["lamp_capacity"],
                atlas["parked_changed_bounds"]
            ));
        }
        out.push(row);
    }
    let reads = &n["runtime"]["fine_reads"];
    if reads.is_object() {
        let mut row = state("Fine-page streaming", &reads["active"], &reads["fallback"]);
        if reads["active"] == true && reads["fallback"].is_null() {
            row = row.note(&format!(
                "{} queued · {} misses · {} retries · {} recovered",
                reads["depth"], reads["misses"], reads["retries"], reads["recovered"]
            ));
        }
        out.push(row);
    }
    if let Some(msg) = v["agents"]["fallback_reason"].as_str() {
        out.push(PhotoRow::new("Agents", "Fallback".into(), None).note(msg));
    }
    if let Some(groups) = v["lumen"].as_object() {
        for (name, info) in groups {
            if info["active"].is_boolean() {
                let mut row = state(
                    &format!("Lumen {}", name.replace('_', " ")),
                    &info["active"],
                    &info["reason"],
                );
                if info["active"] == true {
                    match info["submitted_frames"].as_u64() {
                        Some(0) => row.value = "Ready".into(),
                        Some(count) => row = row.note(&format!("{count} submitted frames")),
                        None => row = row.note("Submission count unavailable"),
                    }
                }
                out.push(row);
            }
        }
    }
    for k in [
        "opaque",
        "props",
        "moving",
        "vehicles",
        "people",
        "translucent",
        "fog",
        "hair",
        "reflection",
    ] {
        if let Some(owner) = local[k]["owner"].as_str() {
            out.push(
                PhotoRow::new(&format!("DI {k}"), owner.into(), None)
                    .note(local[k]["reason"].as_str().unwrap_or("")),
            );
        }
    }
    if let Some(group) = passes.as_object() {
        for (name, flag) in group {
            if flag.is_boolean() && name != "restir_di" && !name.starts_with("lumen_") {
                out.push(state(&name.replace('_', " "), flag, &Value::Null));
            }
        }
    }
    out
}

impl Diagnostics {
    fn observe(&mut self, stats: &Value) {
        let Some(id) = stats["frame"].as_u64() else {
            self.samples.clear();
            self.last = None;
            return;
        };
        if self.last == Some(id) {
            return;
        }
        if self.last.and_then(|n| n.checked_add(1)) != Some(id) {
            self.samples.clear();
        }
        self.last = Some(id);
        if let Some(ms) = stats["wall_ms"]
            .as_f64()
            .filter(|x| *x > 0. && x.is_finite())
        {
            self.samples.push_back(ms);
            if self.samples.len() > 120 {
                self.samples.pop_front();
            }
        } else {
            self.samples.clear();
        }
    }

    pub(super) fn presented(
        &mut self,
        stats: &Value,
        renderer: &eo_render::Renderer,
        inspect: bool,
    ) {
        self.observe(stats);
        if inspect
            && self
                .last_features
                .is_none_or(|when| when.elapsed().as_millis() >= 500)
        {
            self.fields = features(&crate::flags::rendering_status(renderer));
            self.last_features = Some(Instant::now());
        }
    }

    pub(super) fn fps(&self) -> String {
        if self.samples.is_empty() {
            return "—".into();
        }
        format!(
            "{:.1}",
            1000. * self.samples.len() as f64 / self.samples.iter().sum::<f64>()
        )
    }

    pub(super) fn summary(&self, stats: &Value, revision: u64) -> String {
        let gpu_frame = stats["gpu"]["frame"]
            .as_u64()
            .map(|n| format!(" #{n}"))
            .unwrap_or_default();
        format!(
            "{} FPS   ·   {} ms   ·   CPU {} ms   ·   GPU {} ms{gpu_frame}   ·   r{revision}",
            self.fps(),
            ms(&stats["wall_ms"]),
            ms(&stats["cpu_work_ms"]),
            ms(&stats["gpu"]["total_ms"])
        )
    }

    pub(super) fn timing(&self) -> Vec<PhotoRow> {
        let mut values: Vec<_> = self.samples.iter().copied().collect();
        values.sort_by(f64::total_cmp);
        let mut rows = vec![
            PhotoRow::new("FPS", self.fps(), None)
                .note(&format!("{} wall intervals including stalls", values.len())),
        ];
        if !values.is_empty() {
            for (title, n) in [("Median", 50), ("p95", 95), ("p99", 99), ("Worst", 100)] {
                let ms = values[(values.len() * n).div_ceil(100) - 1];
                rows.push(PhotoRow::new(title, format!("{ms:.2} ms"), None));
            }
        }
        rows
    }

    pub(super) fn rejection(&mut self, actor: &str, frame: u64, reason: &str) {
        self.errors.push_front(
            PhotoRow::new(&work::label(actor), format!("#{frame} refused"), None)
                .note(&reason.chars().take(320).collect::<String>()),
        );
        self.errors.truncate(32);
    }

    pub(super) fn errors(&self) -> Vec<PhotoRow> {
        self.errors.iter().cloned().collect()
    }
    pub(super) fn features(&self) -> Vec<PhotoRow> {
        self.fields.clone()
    }
}

#[test]
fn engine_dock_distinguishes_lamp_atlas_fallback_from_active_direct_lighting() {
    let rows = features(&json!({"gpu_passes":{
        "local_shadow_receivers":{"active":false, "fallback_reason":"atlas_disabled"},
        "restir_receivers":{"active":true,"history_validation":"raw_slot_payload"},
        "software_vehicles":{"active":false,"fallback":"hardware_queries_enabled"}
    }}));
    assert!(rows.iter().any(|r| r.label == "Lamp shadows"
        && r.value == "Off"
        && r.note.as_deref() == Some("atlas disabled")));
    assert!(
        rows.iter()
            .any(|r| r.label == "MegaLights DI" && r.value == "Active")
    );
    assert!(
        rows.iter()
            .any(|r| r.label == "DI history" && r.value == "raw slot payload")
    );
    assert!(
        rows.iter()
            .any(|r| r.note.as_deref() == Some("hardware queries enabled"))
    );
}

#[test]
fn engine_dock_includes_stalls_avoids_duplicate_samples_and_reports_fallback() {
    let rows = features(&json!({"rt_scene":{"far_tiles":{
        "available":true, "installed":5, "pending":3, "over_capacity":1,
        "fallback_reason":"instance_limit"
    }}}));
    assert!(rows.iter().any(|r| {
        r.value == "Resident"
            && r.note
                .as_deref()
                .is_some_and(|s| s.contains("5 installed") && s.contains("instance limit"))
    }));
    let mut d = Diagnostics::default();
    for (frame, ms) in [(1, 10), (2, 90), (2, 90)] {
        d.observe(&json!({"frame":frame,"wall_ms":ms}));
    }
    assert_eq!(d.fps(), "20.0");
    assert_eq!(d.timing()[3].value, "90.00 ms");
    d.observe(&json!({"frame":7,"wall_ms":20}));
    assert_eq!(d.fps(), "50.0");
    d.observe(&Value::Null);
    assert_eq!(d.fps(), "—");
    let rows = features(
        &json!({"virtual_shadow_maps":{"active":false,"fallback_reason":"atlas_too_small"},
        "lumen":{"surface_cache":{"active":false,"reason":"GI off"}}}),
    );
    assert!(
        rows.iter()
            .any(|r| r.note.as_deref() == Some("atlas too small"))
    );
    assert!(
        rows.iter()
            .any(|r| r.value == "Off" && r.note.as_deref() == Some("GI off"))
    );
    assert!(rows.iter().any(|r| r.value == "Unknown"));
}
