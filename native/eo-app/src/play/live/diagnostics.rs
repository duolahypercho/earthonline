//! Status comes from the shared presentation and feature reporters, never
//! from launch switches alone. A delayed GPU sample keeps its frame ID.
use super::*;
use eo_ui::photo::PhotoRow;

struct FrameTimes {
    wall: f64,
    cpu: Option<f64>,
    present: Option<f64>,
    gpu: Option<f64>,
}

fn duration(v: &Value) -> Option<f64> {
    v.as_f64().filter(|n| n.is_finite() && *n >= 0.)
}

pub(super) fn gpu_rows(stats: &Value) -> Vec<PhotoRow> {
    let gpu = &stats["gpu"];
    let Some(frame) = gpu["frame"].as_u64() else {
        return vec![
            PhotoRow::new("GPU timings", "Unavailable".into(), None)
                .note("No timestamp results received for this session"),
        ];
    };
    let mut rows = vec![
        PhotoRow::new(
            &format!("GPU frame {frame}"),
            format!("{} ms", ms(&gpu["total_ms"])),
            None,
        )
        .note("Measured GPU total. Nested intervals overlap their parent passes."),
    ];
    for (key, label, note) in [
        (
            "passes_ms",
            "Serial passes",
            "Descending duration on the selected GPU frame",
        ),
        (
            "lumen_ms",
            "Lumen detail",
            "Nested inside other passes. Excluded from the serial sum.",
        ),
    ] {
        let mut times = gpu[key]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, value)| duration(value).map(|n| (name, n)))
            .collect::<Vec<_>>();
        times.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        rows.push(PhotoRow::new(label, format!("{} measured", times.len()), None).note(note));
        for (name, time) in times {
            let fraction = duration(&gpu["total_ms"])
                .filter(|total| *total > 0.)
                .map(|total| (time / total) as f32);
            rows.push(
                PhotoRow::new(name, format!("{time:.2} ms"), fraction)
                    .note(&format!("{name} · GPU frame {frame} · {label}")),
            );
        }
    }
    rows
}

#[derive(Default)]
pub(super) struct Diagnostics {
    samples: VecDeque<FrameTimes>,
    last: Option<u64>,
    last_features: Option<Instant>,
    feature_source: Option<(u64, u64)>,
    pub(super) query_device: Value,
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

fn ray_coverage(scene: &Value, out: &mut Vec<PhotoRow>) {
    // The library counters span registrations. A rejected registration does
    // not imply a missing visible object in this particular camera.
    for (key, label, note) in [
        ("dropped_models", "Ray models", "Dynamic model registrations refused by the ray pool"),
        ("dropped_leaf_models", "Ray leaf cards", "Leaf registrations refused by the leaf pool"),
    ] {
        if let Some(count) = scene[key].as_u64() {
            out.push(PhotoRow::new(label, format!("{count} dropped"), None).note(note));
        }
    }
    for (key, label, detail) in [
        ("props_in_reach", "Ray props", "Nearest props in range"),
        ("instances_asked", "Ray instances", "Dynamic instances requested"),
    ] {
        let values = &scene[key];
        let Some((requested, limit)) = values[0].as_u64().zip(values[1].as_u64()) else {
            continue;
        };
        let excess = requested.saturating_sub(limit);
        let note = format!("{detail} · {requested} requested · {limit} slots");
        let status = if excess > 0 { format!("{excess} over limit") } else { "Within limit".into() };
        out.push(PhotoRow::new(label, status, None).note(&note));
    }
}

fn detail(row: &mut PhotoRow, text: String) {
    row.note = Some(match row.note.take() {
        Some(reason) => format!("{reason} · {text}"),
        None => text,
    });
}

// The page layout, camera bank eligibility and asynchronous raster sample
// describe different stages. Ordinary camera draws can use the page layout.
fn camera_rows(n: &Value, sample: Option<CameraSample>, out: &mut Vec<PhotoRow>) {
    let coverage = &n["coverage"];
    if coverage["parked"] == true {
        out.push(PhotoRow::new("Camera banks", "Parked".into(), None));
        return;
    }
    if coverage.is_object() {
        let mut row = state("Camera banks", &coverage["camera"], &coverage["camera_fallback"]);
        if let Some(enabled) = coverage["camera"].as_bool() {
            row.value = if enabled { "Ready" } else { "Ordinary" }.into();
        }
        out.push(row);
    }
    let rt = &n["runtime"];
    let feedback = &rt["feedback"];
    let Some(status) = feedback["state"].as_str() else { return };
    let mut row = PhotoRow::new("Camera feedback", status.replace('_', " "), None);
    if let Some(sample) = sample {
        if feedback["source_shading_active"] == true && let Some(path) = rt["raster_path"].as_str() {
            row.value = path.replace('_', " ");
        }
        row.value = sample.label(row.value);
        detail(&mut row, sample.stamp());
    } else {
        if status == "measured" {
            if feedback["source_frame"].is_null() && feedback["source_revision"].is_string()
                && feedback["source_revision"] == feedback["submitted_revision"]
            {
                row.value = "Unknown frame".into();
            } else {
                row.value = "Unverified".into();
                row = row.note("Missing or inconsistent camera frame or revision");
            }
        }
        if let Some(age) = feedback["age_frames"].as_u64() {
            detail(&mut row, format!("Lag {age} frames"));
        }
    }
    out.push(row);
}

// The renderer returns a completed copy alongside the newest submission.
// Both the clock and opening a panel can advance the revision between them.
#[derive(Clone, Copy)]
struct CameraSample {
    frame: u64,
    version: u64,
    submitted: u64,
    age: u64,
}

impl CameraSample {
    fn read(feedback: &Value, survey: (u64, u64)) -> Option<Self> {
        fn revision(value: &Value) -> Option<(u128, u64)> {
            let text = value.as_str()?;
            let (session, version) = text.split_once('-')?;
            let launch = u128::from_str_radix(session, 16).ok()?;
            let version = version.parse::<u64>().ok()?;
            (format!("{launch:x}-{version}") == text).then_some((launch, version))
        }

        let (launch, version) = revision(&feedback["source_revision"])?;
        let (current, submitted) = revision(&feedback["submitted_revision"])?;
        let frame = feedback["source_frame"].as_u64()?;
        let latest = feedback["submitted_frame"].as_u64()?;
        let age = latest.checked_sub(frame)?;
        (feedback["state"] == "measured"
            && survey == (latest, submitted)
            && launch == current
            && version <= submitted
            && (age > 0 || version == submitted)
            && feedback["age_frames"].as_u64() == Some(age))
            .then_some(Self { frame, version, submitted, age })
    }

    fn label(self, measurement: String) -> String {
        if self.version == self.submitted {
            measurement
        } else {
            format!("History · {measurement}")
        }
    }

    fn stamp(self) -> String {
        let Self { frame, version, submitted, age } = self;
        let unit = if age == 1 { "frame" } else { "frames" };
        if version == submitted {
            format!("Frame {frame} · r{version} · Lag {age} {unit}")
        } else {
            format!("#{frame} r{version} → #{} r{submitted} · Lag {age} {unit}", frame + age)
        }
    }
}

fn sun_page_reuse(pages: &Value) -> Option<PhotoRow> {
    let reuse = &pages["retention"];
    if !reuse.is_object() {
        return None;
    }
    let current = pages["active"] == true && reuse["current_table"] == true;
    let mode = if current {
        if reuse["active"] == true { "Across views" } else { "Fixed view" }
    } else if reuse["requested"] == true {
        "Unavailable"
    } else {
        "Off"
    };
    let mut row = PhotoRow::new("Sun page reuse", mode.into(), None);
    if current {
        let layout = match pages["layout"].as_str() {
            Some("clipmap") => "Clipmap",
            Some("two_level") => "Two levels",
            _ => "Static pages",
        };
        if let Some((kept, drawn)) = reuse["kept_last_frame"].as_u64().zip(reuse["redrawn_last_frame"].as_u64()) {
            detail(&mut row, format!("{layout} · {kept} reused · {drawn} redrawn"));
        }
    }
    if reuse["requested"] == true && let Some(reason) = reuse["fallback_reason"].as_str() {
        detail(&mut row, reason.replace('_', " "));
    }
    Some(row)
}

fn virtual_shadows(s: &Value) -> PhotoRow {
    let mut row = state("Virtual shadows", &s["active"], &s["fallback_reason"]);
    for (part, total, unit) in [
        ("mapped", "requested", "pages"),
        ("covered", "receivers", "receiver votes"),
    ] {
        if let Some((a, b)) = s[part].as_u64().zip(s[total].as_u64()) {
            if s["active"] == true && a < b {
                row.value = "Partial".into();
            }
            detail(&mut row, format!("{a}/{b} {unit}"));
        }
    }
    if let Some(age) = s["feedback_age"].as_u64() {
        detail(&mut row, format!("Lag {age} frames"));
    }
    row
}

// The pass may be configured while clustered or path-traced lighting owns
// all diffuse receivers. Only the receiver report describes the encoded view.
fn direct_lighting(local: &Value) -> PhotoRow {
    let mut row = state("MegaLights DI", &local["active"], &local["fallback_reason"]);
    if let Some(path) = local["path"].as_str() {
        detail(&mut row, path.replace('_', " "));
    }
    if local["active"] == true {
        if let Some(frame) = local["dispatch"].as_u64() {
            detail(&mut row, format!("Dispatch #{frame}"));
        } else {
            detail(&mut row, "Dispatch frame unavailable".into());
        }
        if let Some(bits) = local["eligible_diffuse_routes"]["stochastic"].as_u64() {
            detail(&mut row, format!("{} diffuse classes", bits.count_ones()));
        }
    }
    row
}

fn ray_pass(label: &str, configured: &Value, live: &Value) -> PhotoRow {
    let mut row = state(label, configured, &Value::Null);
    if configured.as_bool() == Some(true) {
        let (status, note) = match live.as_bool() {
            Some(true) => ("Ready", "Pass available with a live ray scene"),
            Some(false) => ("Unavailable", "No live ray scene"),
            None => ("Unknown", "Ray scene status unavailable"),
        };
        row.value = status.into();
        row = row.note(note);
    }
    row
}

fn lumen_pass(label: &str, info: &Value, scope: &str) -> PhotoRow {
    let mut row = state(label, &info["active"], &info["reason"]);
    if info["active"] == true {
        row.value = "Ready".into();
        match info["submitted_frames"].as_u64() {
            Some(0) => {
                row.note = Some(format!("0 submissions · {scope}"));
            }
            Some(count) => {
                row.value = format!("{count} frames");
                detail(&mut row, format!("Submitted · {scope}"));
            }
            None => detail(&mut row, "Submission count unavailable".into()),
        }
    }
    row
}

fn reflection_probes(info: &Value, flag: &Value) -> PhotoRow {
    let label = "Reflection probes";
    if !info.is_object() {
        return state(label, flag, &Value::Null).note("No face details available");
    }
    let mut row = state(label, flag, &info["fallback_reason"]);
    let route = match info["route"].as_str() {
        Some("single") => "Single",
        Some("grid") => "Grid",
        _ => "",
    };
    let active = flag.as_bool() == Some(true);
    let face = &info["submitted"];
    let value = match info["state"].as_str() {
        Some("submitted") if active && !route.is_empty()
            && face["owner"] == info["route"]
            && face["update"].as_u64().is_some_and(|u| u > 0 && info["update"] == u)
            && face["face"].as_u64().is_some_and(|f| f < 6) => {
            let source = if route == "Grid" && face["interior"] == true { "Interior grid" } else { route };
            let mut note = format!("Face {} · probe update {}", face["face"], info["update"]);
            if let (Some(anchor), Some(slot)) = (face["anchor"].as_u64(), face["slot"].as_u64()) {
                note.push_str(&format!(" · anchor {anchor} · slot {slot}"));
            }
            detail(&mut row, note);
            format!("{source} · submitted")
        }
        Some("retained") if active && route == "Grid" && info["grid_entries"].as_u64().is_some_and(|n| n > 0) => {
            detail(&mut row, format!("{} stored · no new face", info["grid_entries"]));
            "Grid · retained".into()
        }
        Some("retained") if active && info["single_retained"] == true => {
            detail(&mut row, "Stored cube · no new face".into());
            "Single · retained".into()
        }
        Some("scheduled") if !route.is_empty() => format!("{route} · scheduled"),
        Some("idle") if !route.is_empty() => format!("{route} · idle"),
        Some("parked") => "Parked".into(),
        Some("off") => "Off".into(),
        _ => "Unavailable".into(),
    };
    row.value = value;
    row
}

#[cfg(test)]
fn features(v: &Value) -> Vec<PhotoRow> {
    features_at(v, (0, 0))
}

fn features_at(v: &Value, survey: (u64, u64)) -> Vec<PhotoRow> {
    let n = &v["nanite_pages"];
    let camera = CameraSample::read(&n["runtime"]["feedback"], survey)
        .filter(|_| n["coverage"]["parked"] != true);
    let masks = &v["sun_cutout_shadows"];
    let mut cutouts = state("Sun cutout shadows", &masks["active"], &masks["fallback"]);
    if let Some(count) = masks["layers"].as_u64() {
        let noun = if count == 1 { "layer" } else { "layers" };
        let mut source = format!("{count} {noun}");
        if let Some(name) = masks["source"].as_str() {
            source.push_str(" · ");
            source.push_str(name);
        }
        detail(&mut cutouts, source);
    }
    let passes = &v["gpu_passes"];
    let local = &passes["restir_receivers"];
    let mut out = vec![
        if n.is_object() {
            let mut row = state("Nanite pages", &n["applied"], &n["fallback"]);
            if n["applied"] == true {
                row.value = "Applied".into();
                detail(&mut row, "Page layout".into());
            }
            row
        } else {
            PhotoRow::new("Nanite pages", "Unavailable".into(), None)
                .note("No city page layout for this view")
        },
        virtual_shadows(&v["virtual_shadow_maps"]),
        cutouts,
        direct_lighting(local),
    ];
    out.extend(sun_page_reuse(&v["virtual_shadow_maps"]));
    camera_rows(n, camera, &mut out);
    let regional = &v["planet"]["clusters"];
    if regional.is_object() {
        let mut row = state("Regional clusters", &regional["active"], &Value::Null);
        if let Some(route) = regional["route"].as_str() {
            detail(&mut row, route.replace('_', " "));
        }
        out.push(row);
    }
    if local["active"] == true && local["dispatch"].as_u64().is_some() {
        for (key, label) in [
            ("ordered", "DI ordered proposals"),
            ("final_visibility", "DI final visibility"),
        ] {
            out.push(state(label, &local[key], &Value::Null));
        }
    }
    let voxels = &v["nanite_foliage"]["groves"]["voxels"];
    if voxels.is_object() {
        let count = |name: &str| voxels[name].as_u64().map(|n| n.to_string()).unwrap_or_else(|| "—".into());
        let camera = voxels["camera_draws"].as_u64();
        let shown = match (voxels["requested"].as_bool(), camera) {
            (Some(false), _) => "Off".into(),
            (Some(true), Some(0)) => "No camera draws".into(),
            (Some(true), Some(n)) => format!("{n} camera draws"),
            _ => "Unknown".into(),
        };
        let mut note = format!(
            "{} prepared · {} near sun · {} velocity",
            count("prepared"), count("c0_draws"), count("velocity_draws"),
        );
        if let Some(reason) = voxels["fallback"].as_str().filter(|s| !s.is_empty()) {
            note.push_str(" · ");
            note.push_str(&reason.replace('_', " "));
        }
        out.push(PhotoRow::new("Grove voxels", shown, None).note(&note));
    }
    if local["active"] == true && let Some(mode) = local["history_validation"].as_str() {
        out.push(
            PhotoRow::new("DI history", mode.replace('_', " "), None)
                .note("Checks the current emitter before accepting a previous light sample"),
        );
    }
    for (label, info, note) in [
        ("Fog volume", &v["lumen_haze"], "Shared integration for thin surfaces"),
        ("Glass history", &passes["glass_history"], "Target installed · overlapping layers reject history"),
        ("Reflection filter", &passes["lumen_denoiser"], "Reflection filter submitted"),
    ] {
        if info.is_object() {
            let mut row = state(label, &info["active"], &info["fallback_reason"]);
            if info["active"] == true {
                row = row.note(note);
            }
            out.push(row);
        }
    }
    let hair = &passes["lumen_hair"];
    if hair.is_object() {
        let mut row = state("Groom GI", &hair["active"], &hair["fallback_reason"]);
        if hair["active"] == true {
            row = row.note("Visible hero hair · four opacity layers on probe rays");
        }
        out.push(row);
    }
    ray_coverage(&v["rt_scene"], &mut out);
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
    let terrain = &passes["terrain_visibility"];
    if terrain.is_object() {
        let mut row = state(
            "Terrain sky visibility",
            &terrain["active"],
            &terrain["fallback_reason"],
        );
        if terrain["active"] == true {
            let reason = row.note.take().unwrap_or_else(|| "resident".into());
            row = row.note(&format!(
                "{reason} · {} / {} tiles · {} cuts · {} from cache",
                terrain["tiles"],
                terrain["capacity"],
                terrain["terrain_cuts"],
                terrain["tiles_from_cache"]
            ));
        }
        out.push(row);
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
                "{} mesh grids · {} box fallbacks · {} frames",
                software["mesh_models"], software["box_fallback_models"], software["frames"]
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
    let relief = &n["displacement"];
    if let Some(route) = relief["state"].as_str() {
        let rt = &n["runtime"];
        let feedback = &rt["feedback"];
        let counts = rt["tessellated_patches"].as_u64()
            .zip(rt["tessellated_triangles"].as_u64())
            .zip(camera)
            .filter(|_| route == "adaptive_patches");
        let (value, detail) = if let Some(((patches, triangles), sample)) = counts {
            let mut note = format!("{} · {patches} camera patches", sample.stamp());
            if sample.version == sample.submitted {
                note.push_str(&format!(" · {} projected charts · {} missing scans",
                    relief["projected_charts"], relief["projected_missing"]));
            }
            (sample.label(format!("{triangles} triangles")), note)
        } else {
            let reason = if feedback["state"] == "measured" && camera.is_none() {
                "unverified (different revision or invalid frame)"
            } else {
                feedback["state"].as_str().unwrap_or("unavailable")
            };
            (route.replace('_', " "), format!(
                "Camera counters {reason} · {} tagged assets · {} projected charts · {} missing scans",
                relief["tagged_assets"], relief["projected_charts"], relief["projected_missing"]))
        };
        out.push(PhotoRow::new("Geometric relief", value, None).note(&detail));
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
    let gather = &v["lumen"]["final_gather"];
    if let Some(owner) = gather["owner"].as_str() {
        out.push(
            PhotoRow::new("Opaque diffuse", owner.into(), None)
                .note("See Lumen coverage for sampled fallback counts."),
        );
        for (label, info) in [
            ("Lite gather", &gather["lite"]),
            ("ReSTIR gather", &gather["restir"]),
        ] {
            if info["active"].is_boolean() {
                out.push(lumen_pass(label, info, "renderer lifetime"));
            }
        }
    }
    if let Some(groups) = v["lumen"].as_object() {
        let counters = v["lumen"]["counter_scope"].as_str().unwrap_or("scope unknown");
        for (name, info) in groups {
            // Screen traces can run on two paths in the same frame. Keep
            // their counts separate instead of inventing a combined total.
            if name == "screen_trace" && info["gi"].is_object() && info["reflections"].is_object() {
                out.push(lumen_pass("GI screen trace", &info["gi"], counters));
                out.push(lumen_pass("Reflection screen trace", &info["reflections"], counters));
            } else if info["active"].is_boolean() {
                let scope = match name.as_str() {
                    "gi_contact" => "GI pass lifetime",
                    "reference" => "consecutive compatible dispatches",
                    _ => counters,
                };
                out.push(lumen_pass(&format!("Lumen {}", name.replace('_', " ")), info, scope));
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
        if k == "fog" && local[k]["active"].is_boolean() {
            out.push(state("Fog lamps", &local[k]["active"], &local[k]["fallback_reason"]));
            continue;
        }
        if let Some(owner) = local[k]["owner"].as_str() {
            out.push(
                PhotoRow::new(&format!("DI {k}"), owner.into(), None)
                    .note(local[k]["reason"].as_str().unwrap_or("")),
            );
        }
    }
    if let Some(group) = passes.as_object() {
        for (name, flag) in group {
            if !flag.is_boolean() || name.starts_with("restir_") || name.starts_with("lumen_") {
                continue;
            }
            let label = name.replace('_', " ");
            match name.as_str() {
                "traced_scene" => {
                    let available = if flag.as_bool() == Some(true) { "Supported" } else { "Unavailable" };
                    out.push(PhotoRow::new("Ray view", available.into(), None));
                }
                "reflection_probes" => out.push(reflection_probes(&v["reflection_probes"], flag)),
                "tlas_live" => out.push(state("Live ray scene", flag, &Value::Null)),
                "rt_gi" => out.push(ray_pass("RT GI", flag, &passes["tlas_live"])),
                "rt_reflect" | "rt_shadow" | "rt_contact" | "radiance_cache" | "sharc" | "path_trace" => {
                    out.push(ray_pass(&label, flag, &passes["tlas_live"]));
                }
                _ => out.push(state(&label, flag, &Value::Null)),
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
            self.record_gpu(stats);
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
            self.samples.push_back(FrameTimes {
                wall: ms,
                cpu: duration(&stats["cpu_work_ms"]),
                present: duration(&stats["present_wait_ms"]),
                gpu: None,
            });
            if self.samples.len() > 120 {
                self.samples.pop_front();
            }
            self.record_gpu(stats);
        } else {
            self.samples.clear();
        }
    }

    // The profiler returns asynchronous timestamps. Attach each value to
    // the submission it measured. Never fill a missing frame with its neighbor.
    fn record_gpu(&mut self, stats: &Value) {
        if let (Some(id), Some(ms), Some(last)) = (
            stats["gpu"]["frame"].as_u64(),
            duration(&stats["gpu"]["total_ms"]),
            self.last,
        ) && let Some(distance) = last.checked_sub(id)
            && distance < self.samples.len() as u64
        {
            let index = self.samples.len() - 1 - distance as usize;
            self.samples[index].gpu = Some(ms);
        }
    }

    pub(super) fn trends(&self, rows: &mut [PhotoRow]) {
        let ceiling = self
            .samples
            .iter()
            .flat_map(|s| [Some(s.wall), s.cpu, s.present, s.gpu])
            .flatten()
            .fold(0.0f64, f64::max);
        if ceiling <= 0. {
            return;
        }
        for row in rows {
            let get: fn(&FrameTimes) -> Option<f64> = match row.label.as_str() {
                "Wall ms" => |v| Some(v.wall),
                "CPU ms" => |v| v.cpu,
                "Present ms" => |v| v.present,
                "GPU ms" => |v| v.gpu,
                _ => continue,
            };
            let measured = self.samples.iter().filter_map(get).count();
            if measured == 0 {
                row.note = Some("No measurements for these frames".into());
                continue;
            }
            row.trend = self
                .samples
                .iter()
                .map(|s| get(s).map(|n| (n / ceiling) as f32))
                .collect();
            row.note = Some(format!(
                "{measured} of {} frames · same 0–{ceiling:.2} ms scale · blanks have no sample · newest at right",
                self.samples.len()
            ));
        }
    }

    pub(super) fn invalidate_features(&mut self, inspect: bool, edit_revision: u64) {
        // The displayed revision includes automatic clock ticks. Only a
        // later edit can invalidate the survey between scheduled samples.
        if !inspect || self.feature_source.is_some_and(|(_, sampled)| sampled < edit_revision) {
            // Preserve the survey cadence during a drag. Show Pending until
            // the next survey instead of attributing the old frame to the edit.
            self.feature_source = None;
        }
    }

    pub(super) fn presented(
        &mut self,
        stats: &Value,
        renderer: &eo_render::Renderer,
        inspect: bool,
        frame: u64,
        revision: u64,
    ) {
        self.observe(stats);
        if inspect
            && self
                .last_features
                .is_none_or(|when| when.elapsed().as_millis() >= 500)
        {
            self.fields = features_at(&crate::flags::rendering_status(renderer), (frame, revision));
            self.last_features = Some(Instant::now());
            self.feature_source = Some((frame, revision));
        }
    }

    pub(super) fn fps(&self) -> String {
        if self.samples.is_empty() {
            return "—".into();
        }
        format!(
            "{:.1}",
            1000. * self.samples.len() as f64 / self.samples.iter().map(|s| s.wall).sum::<f64>()
        )
    }

    pub(super) fn summary(&self, stats: &Value, revision: u64) -> String {
        let gpu_frame = stats["gpu"]["frame"]
            .as_u64()
            .map(|n| format!(" #{n}"))
            .unwrap_or_default();
        let sample = stats["frame"].as_u64().map(|id| format!(" #{id}")).unwrap_or_default();
        format!(
            "{} FPS   ·   {} ms{sample}   ·   CPU {} ms   ·   GPU {} ms{gpu_frame}   ·   r{revision}",
            self.fps(),
            ms(&stats["wall_ms"]),
            ms(&stats["cpu_work_ms"]),
            ms(&stats["gpu"]["total_ms"])
        )
    }

    pub(super) fn timing(&self) -> Vec<PhotoRow> {
        let mut values: Vec<_> = self.samples.iter().map(|s| s.wall).collect();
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
        let Some(((frame, revision), when)) = self.feature_source.zip(self.last_features) else {
            return vec![PhotoRow::new("Feature sample", "Pending".into(), None)];
        };
        let mut rows = vec![PhotoRow::new("Feature sample", format!("#{frame} · r{revision}"), None)
            .note(&format!("{} ms ago · post-presentation survey", when.elapsed().as_millis()))];
        if let Some(backend) = self.query_device["backend"].as_str() {
            let status = match (self.query_device["enabled"] == true, self.query_device["preview"] == true) {
                (true, true) => "Preview",
                (true, false) => "Enabled",
                _ => "Off",
            };
            let note = self.query_device["fallback_reason"].as_str()
                .or_else(|| self.query_device["name"].as_str()).unwrap_or_default();
            rows.push(PhotoRow::new("Inline ray queries", format!("{backend} · {status}"), None).note(note));
        }
        rows.extend(self.fields.iter().cloned());
        rows
    }
}

#[test]
fn engine_dock_reflection_probe_status_keeps_one_row_and_rejects_stale_faces() {
    let read = |v: &Value| {
        let rows: Vec<_> = features(v).into_iter().filter(|r| r.label.eq_ignore_ascii_case("Reflection probes")).collect();
        assert_eq!(rows.len(), 1);
        rows.into_iter().next().unwrap()
    };
    let mut v = json!({"gpu_passes":{"reflection_probes":true}, "reflection_probes":{
        "route":"single", "state":"submitted", "update":9,
        "submitted":{"owner":"single", "face":2, "update":9}
    }});
    assert_eq!(read(&v).value, "Single · submitted");
    v["reflection_probes"]["route"] = json!("grid");
    assert_eq!(read(&v).value, "Unavailable");
    v["reflection_probes"]["submitted"] = json!({"owner":"grid","interior":true,"anchor":7,"slot":1,"face":3,"update":9});
    let row = read(&v);
    assert_eq!(row.value, "Interior grid · submitted");
    assert!(row.note.unwrap().contains("anchor 7 · slot 1"));
    v["reflection_probes"]["update"] = json!(10);
    assert_eq!(read(&v).value, "Unavailable");
    v["reflection_probes"]["state"] = json!("retained");
    v["reflection_probes"]["grid_entries"] = json!(1);
    assert_eq!(read(&v).value, "Grid · retained");
    v["gpu_passes"]["reflection_probes"] = json!(false);
    v["reflection_probes"] = json!({"state":"off","fallback_reason":"Reflection probes disabled"});
    assert_eq!(read(&v).value, "Off");
    v["reflection_probes"] = Value::Null;
    assert_eq!(read(&v).value, "Off");
    assert!(read(&v).note.unwrap().contains("No face details"));
}

#[test]
fn engine_dock_distinguishes_page_layout_camera_and_previous_feedback() {
    let mut v = json!({"nanite_pages":{
        "applied":true,
        "coverage":{"camera":false,"camera_fallback":"shared_binding_unavailable"},
        "runtime":{"raster_path":"hardware_only","feedback":{"state":"measured",
            "source_revision":"ab-21","submitted_revision":"ab-21","age_frames":2,
            "source_frame":125,"submitted_frame":127,"source_shading_active":true}}
    }});
    let read = |v: &Value, label: &str| features_at(v, (127, 21)).into_iter().find(|r| r.label == label).unwrap();
    assert_eq!(read(&v, "Nanite pages").value, "Applied");
    let bank = read(&v, "Camera banks");
    assert_eq!(bank.value, "Ordinary");
    assert_eq!(bank.note.as_deref(), Some("shared binding unavailable"));
    let frame = read(&v, "Camera feedback");
    assert_eq!(frame.value, "hardware only");
    assert_eq!(frame.note.as_deref(), Some("Frame 125 · r21 · Lag 2 frames"));
    v["nanite_pages"]["runtime"]["feedback"]["submitted_revision"] = json!("aa-21");
    assert_eq!(read(&v, "Camera feedback").value, "Unverified");
    v["nanite_pages"]["runtime"]["feedback"]["state"] = json!("skipped");
    assert_eq!(read(&v, "Camera feedback").value, "skipped");
    let regional = json!({"planet":{"clusters":{"active":true, "route":"indirect"}}});
    assert_eq!(read(&regional, "Regional clusters").value, "Active");
    assert_eq!(read(&regional, "Nanite pages").value, "Unavailable");
}

#[test]
fn engine_dock_camera_history_is_labeled_across_panel_edits_and_clock_ticks() {
    let mut report = json!({"nanite_pages":{
        "displacement":{"state":"adaptive_patches","projected_charts":97,"projected_missing":3},
        "runtime":{"raster_path":"hardware_only","tessellated_patches":12,"tessellated_triangles":37,
            "feedback":{"state":"measured","source_shading_active":true,
                "source_revision":"123abc-23","submitted_revision":"123abc-24",
                "source_frame":204,"submitted_frame":206,"age_frames":2}}
    }});
    for version in [24, 25] {
        report["nanite_pages"]["runtime"]["feedback"]["submitted_revision"] =
            json!(format!("123abc-{version}"));
        let rows = features_at(&report, (206, version));
        for (name, value) in [
            ("Camera feedback", "History · hardware only"),
            ("Geometric relief", "History · 37 triangles"),
        ] {
            let row = rows.iter().find(|r| r.label == name).unwrap();
            assert_eq!(row.value, value);
            let note = row.note.as_deref().unwrap();
            assert!(note.contains(&format!("#204 r23 → #206 r{version} · Lag 2 frames")));
            assert!(!note.contains("97 projected"), "Current charts must stay separate from history");
        }
    }
    report["nanite_pages"]["runtime"]["feedback"]["source_shading_active"] = json!(false);
    let rows = features_at(&report, (206, 25));
    let camera = rows.iter().find(|r| r.label == "Camera feedback").unwrap();
    assert_eq!(camera.value, "History · measured");
}

#[test]
fn engine_dock_camera_history_refuses_foreign_missing_and_inconsistent_feedback() {
    let feedback = json!({"state":"measured","source_shading_active":true,
        "source_revision":"ab-23","submitted_revision":"ab-24",
        "source_frame":204,"submitted_frame":206,"age_frames":2});
    let rows = |data: Value| features_at(&json!({"nanite_pages":{
        "displacement":{"state":"adaptive_patches"},
        "runtime":{"raster_path":"hybrid","tessellated_patches":12,"tessellated_triangles":37,
                   "feedback":data}
    }}), (206, 24));
    for (key, bad) in [
        ("source_revision", json!("ac-23")),
        ("source_revision", json!("ab-25")),
        ("source_revision", json!("ab-x")),
        ("source_revision", Value::Null),
        ("submitted_revision", Value::Null),
        ("source_frame", Value::Null),
        ("source_frame", json!(207)),
        ("submitted_frame", json!(205)),
        ("age_frames", json!(1)),
        ("age_frames", Value::Null),
    ] {
        let mut data = feedback.clone();
        data[key] = bad;
        let report = rows(data);
        let read = |name: &str| report.iter().find(|r| r.label == name).unwrap();
        assert_eq!(read("Camera feedback").value, "Unverified", "{key}");
        assert_eq!(read("Geometric relief").value, "adaptive patches", "{key}");
    }
    let mut stale = feedback;
    stale["submitted_revision"] = json!("ab-23");
    assert_eq!(rows(stale.clone()).iter().find(|r| r.label == "Camera feedback").unwrap().value, "Unverified");
    stale["source_frame"] = Value::Null;
    assert_eq!(rows(stale).iter().find(|r| r.label == "Camera feedback").unwrap().value, "Unknown frame");
}

#[test]
fn engine_dock_sun_page_status_separates_fixed_reuse_from_camera_motion() {
    let mut pages = json!({"active":true, "layout":"clipmap",
        "retention":{"active":true, "requested":true, "current_table":true,
                     "kept_last_frame":5, "redrawn_last_frame":3}});
    let rows = features(&json!({"virtual_shadow_maps":pages.clone()}));
    let row = rows.iter().find(|r| r.label == "Sun page reuse").unwrap();
    assert_eq!(row.value, "Across views");
    assert_eq!(row.note.as_deref(), Some("Clipmap · 5 reused · 3 redrawn"));
    pages["retention"]["active"] = json!(false);
    pages["retention"]["fallback_reason"] = json!("caster_bounds_unavailable");
    let fixed = sun_page_reuse(&pages).unwrap();
    assert_eq!(fixed.value, "Fixed view");
    assert!(fixed.note.unwrap().contains("caster bounds unavailable"));
    pages["active"] = json!(false);
    pages["retention"]["fallback_reason"] = json!("no_current_c0");
    let skipped = sun_page_reuse(&pages).unwrap();
    assert_eq!(skipped.value, "Unavailable");
    assert_eq!(skipped.note.as_deref(), Some("no current c0"));
    assert!(sun_page_reuse(&Value::Null).is_none());
}

#[test]
fn engine_dock_reports_partial_page_or_receiver_coverage_with_source_age() {
    let mut data = json!({"active":true,"mapped":8,"requested":16,"feedback_age":2,
        "covered":31006,"receivers":35620,"fallback_reason":"projected_c0_overlap"});
    let row = virtual_shadows(&data);
    assert_eq!(row.value, "Partial");
    let note = row.note.unwrap();
    for text in ["8/16 pages","31006/35620 receiver votes","Lag 2 frames","projected c0 overlap"] {
        assert!(note.contains(text));
    }
    data["mapped"] = json!(16);
    assert_eq!(virtual_shadows(&data).value, "Partial");
    data["covered"] = json!(35620);
    data["fallback_reason"] = Value::Null;
    assert_eq!(virtual_shadows(&data).value, "Active");
    assert_eq!(virtual_shadows(&Value::Null).value, "Unknown");
}

#[test]
fn engine_dock_distinguishes_configured_lights_from_encoded_receivers() {
    let mut v = json!({"gpu_passes":{
        "restir_di":true,"restir_split_direct":true,"restir_ordered_proposals":true,
        "restir_final_visibility":true, "rt_gi":true, "tlas_live":false,
    }});
    let read = |v: &Value, label: &str| features(v).into_iter().find(|r| r.label == label).unwrap();
    assert_eq!(read(&v, "RT GI").value, "Unavailable");
    assert_eq!(read(&v, "MegaLights DI").value, "Unknown");
    v["gpu_passes"]["restir_receivers"] = json!({"active":false,"fallback_reason":"no_live_scene",
        "dispatch":null,"path":"clustered","ordered":false,"final_visibility":false});
    let di = read(&v, "MegaLights DI");
    assert_eq!(di.value, "Off");
    assert_eq!(di.note.as_deref(), Some("no live scene · clustered"));
    assert!(!features(&v).iter().any(|r| r.label.starts_with("restir ") || r.label.starts_with("DI ")));
    v["gpu_passes"]["tlas_live"] = json!(true);
    v["gpu_passes"]["restir_receivers"] = json!({"active":true,"dispatch":42,"path":"stochastic",
        "ordered":false,"final_visibility":true,"eligible_diffuse_routes":{"stochastic":9}});
    assert_eq!(read(&v, "RT GI").value, "Ready");
    assert_eq!(read(&v, "DI ordered proposals").value, "Off");
    assert_eq!(read(&v, "DI final visibility").value, "Active");
    let di = read(&v, "MegaLights DI");
    assert_eq!(di.value, "Active");
    assert_eq!(di.note.as_deref(), Some("stochastic · Dispatch #42 · 2 diffuse classes"));
}

#[test]
fn engine_dock_keeps_lifetime_counts_separate_and_invalidates_stale_surveys() {
    let mut d = Diagnostics::default();
    d.fields = features(&json!({"lumen":{
        "counter_scope":"resident regional cut",
        "screen_trace":{"active":true,
            "gi":{"active":true,"submitted_frames":12},
            "reflections":{"active":true,"submitted_frames":0}},
        "final_gather":{"owner":"screen probes","restir":{"active":true,"submitted_frames":19}}
    }}));
    d.feature_source = Some((20,8));
    d.last_features = Some(Instant::now());
    d.invalidate_features(true, 8);
    let rows = d.features();
    let find = |label: &str| rows.iter().find(|r| r.label == label).unwrap();
    assert_eq!(find("GI screen trace").value, "12 frames");
    assert!(find("GI screen trace").note.as_deref().unwrap().contains("resident regional cut"));
    assert_eq!(find("Reflection screen trace").value, "Ready");
    assert!(find("ReSTIR gather").note.as_deref().unwrap().contains("renderer lifetime"));
    d.invalidate_features(true, 9);
    assert_eq!(d.features().len(), 1);
    assert_eq!(d.features()[0].value, "Pending");
    d.feature_source = Some((21,9));
    d.invalidate_features(false, 9);
    assert_eq!(d.features()[0].value, "Pending");
}

#[test]
fn engine_dock_keeps_the_sample_revision_during_smooth_time_but_retires_edits() {
    let field = |key: &str, value| Patch::from([(key.to_owned(), value)]);
    let mut scene = Scene::new("clock".into());
    scene.sync_fields(field("hour", json!(9.0)));
    scene.apply("player.ui", &scene.revision(), &field("panel", json!("Technology"))).unwrap();
    scene.sync_fields(field("hour", json!(9.1)));
    let sampled = scene.version;
    assert!(scene.edit_revision < sampled);
    let mut d = Diagnostics::default();
    d.feature_source = Some((42, sampled));
    d.last_features = Some(Instant::now());

    for hour in [9.2, 9.3] {
        scene.sync_fields(field("hour", json!(hour)));
        assert!(scene.version > sampled);
        d.invalidate_features(true, scene.edit_revision);
        assert_eq!(d.features()[0].value, format!("#42 · r{sampled}"));
    }
    for patch in [field("hour", json!(16.0)), field("fov", json!(65.0))] {
        scene.apply("player", &scene.revision(), &patch).unwrap();
        d.invalidate_features(true, scene.edit_revision);
        assert_eq!(d.features()[0].value, "Pending");
        d.feature_source = Some((43, scene.version));
    }
}

#[test]
fn engine_dock_reports_library_rejections_separately_from_view_limits() {
    let mut scene = json!({"rt_scene":{
        "dropped_models":44, "dropped_leaf_models":333,
        "props_in_reach":[1029,1024], "instances_asked":[1138,2048]
    }});
    let read = |s: &Value, label: &str| features(s).into_iter()
        .find(|row| row.label == label).map(|row| row.value);
    assert_eq!(read(&scene, "Ray models").as_deref(), Some("44 dropped"));
    assert_eq!(read(&scene, "Ray leaf cards").as_deref(), Some("333 dropped"));
    assert_eq!(read(&scene, "Ray props").as_deref(), Some("5 over limit"));
    assert_eq!(read(&scene, "Ray instances").as_deref(), Some("Within limit"));
    scene["rt_scene"]["props_in_reach"] = json!([1024,1024]);
    scene["rt_scene"]["instances_asked"] = json!([2050,2048]);
    assert_eq!(read(&scene, "Ray props").as_deref(), Some("Within limit"));
    assert_eq!(read(&scene, "Ray instances").as_deref(), Some("2 over limit"));
    assert_eq!(read(&scene, "Ray models").as_deref(), Some("44 dropped"));
    scene["rt_scene"] = Value::Null;
    assert_eq!(read(&scene, "Ray models"), None);
    assert_eq!(read(&scene, "Ray props"), None);
}

#[test]
fn engine_dock_sun_cutout_shadows_follow_the_active_source() {
    let row = |report: &Value| features(report).into_iter()
        .find(|r| r.label == "Sun cutout shadows").unwrap();
    let mut report = json!({"sun_cutout_shadows":{
        "requested":true,"active":true,"layers":1,"source":"kit albedo alpha",
        "fallback":null,"restart":true
    }});
    assert_eq!(row(&report).value, "Active");
    assert_eq!(row(&report).note.as_deref(), Some("1 layer · kit albedo alpha"));
    report["sun_cutout_shadows"]["active"] = json!(false);
    report["sun_cutout_shadows"]["layers"] = json!(2);
    report["sun_cutout_shadows"]["fallback"] = json!("sun shadows inactive");
    assert_eq!(row(&report).value, "Off");
    assert_eq!(row(&report).note.as_deref(), Some("sun shadows inactive · 2 layers · kit albedo alpha"));
    report["sun_cutout_shadows"]["layers"] = json!(0);
    report["sun_cutout_shadows"]["fallback"] = json!("no opaque UV0 mask layers");
    assert!(row(&report).note.unwrap().starts_with("no opaque UV0 mask layers · 0 layers"));
    report["sun_cutout_shadows"]["requested"] = json!(false);
    report["sun_cutout_shadows"]["fallback"] = json!("disabled");
    assert_eq!(row(&report).value, "Off");
    assert!(row(&report).note.unwrap().starts_with("disabled"));
    report["sun_cutout_shadows"] = json!({"requested":true});
    assert_eq!(row(&report).value, "Unknown");
    assert_eq!(row(&report).note, None);
}

#[test]
fn engine_dock_displacement_requires_matching_camera_feedback() {
    let mut state = json!({"nanite_pages":{
        "displacement":{"state":"adaptive_patches","tagged_assets":2,"projected_charts":1,"projected_missing":1},
        "runtime":{"tessellated_triangles":37, "tessellated_patches":12,
            "feedback":{"state":"measured","source_revision":"a-3","submitted_revision":"a-3",
                        "source_frame":22,"submitted_frame":24,"age_frames":2}}
    }});
    let relief = |s: &Value| features_at(s, (24, 3)).into_iter().find(|r| r.label == "Geometric relief").unwrap();
    assert_eq!(relief(&state).value, "37 triangles");
    assert!(relief(&state).note.unwrap().contains("Frame 22"));
    state["nanite_pages"]["runtime"]["feedback"]["submitted_revision"] = json!("a-4");
    assert!(relief(&state).note.unwrap().contains("different revision"));
    state["nanite_pages"]["runtime"]["feedback"]["state"] = json!("skipped");
    assert_eq!(relief(&state).value, "adaptive patches");
    state["nanite_pages"]["displacement"]["state"] = json!("height_scan_unavailable");
    assert_eq!(relief(&state).value, "height scan unavailable");
}

#[test]
fn engine_dock_distinguishes_prepared_grove_sources_from_submitted_draws() {
    let row = |v: &Value| features(v).into_iter().find(|r| r.label == "Grove voxels");
    assert!(row(&json!({})).is_none());
    let mut data = json!({"nanite_foliage":{"groves":{"voxels":{
        "requested":true, "prepared":7, "camera_draws":0, "c0_draws":3, "velocity_draws":0,
        "fallback":"paired_geometry_retained",
    }}}});
    let parked = row(&data).unwrap();
    assert_eq!(parked.value, "No camera draws");
    let note = parked.note.unwrap();
    assert!(note.contains("3 near sun") && note.contains("paired geometry retained"));
    data["nanite_foliage"]["groves"]["voxels"]["camera_draws"] = json!(4);
    data["nanite_foliage"]["groves"]["voxels"]["velocity_draws"] = json!(2);
    data["nanite_foliage"]["groves"]["voxels"]["fallback"] = Value::Null;
    let drawn = row(&data).unwrap();
    assert_eq!(drawn.value, "4 camera draws");
    assert!(drawn.note.unwrap().contains("2 velocity"));
    data["nanite_foliage"]["groves"]["voxels"] = json!({"requested":false});
    assert_eq!(row(&data).unwrap().value, "Off");
}

#[test]
fn engine_dock_distinguishes_lamp_atlas_fallback_from_active_direct_lighting() {
    let mut samples = Diagnostics::default();
    assert_eq!(samples.features()[0].value, "Pending");
    samples.feature_source = Some((21, 9));
    samples.last_features = Some(Instant::now());
    assert_eq!(samples.features()[0].value, "#21 · r9");
    samples.query_device = json!({"backend":"Vulkan","enabled":false,
        "advertised":true,"fallback_reason":"Unverified backend"});
    assert_eq!(samples.features()[1].value, "Vulkan · Off");
    assert_eq!(samples.features()[1].note.as_deref(), Some("Unverified backend"));
    let rows = features(&json!({"gpu_passes":{
        "lumen_hair":{"active":false,"fallback_reason":"no_screen_probe_gather"},
        "local_shadow_receivers":{"active":false, "fallback_reason":"atlas_disabled"},
        "restir_receivers":{"active":true,"history_validation":"raw_slot_payload",
            "fog":{"owner":"atmosphere","active":false,"fallback_reason":"no_local_lights"}},
        "software_vehicles":{"active":false,"fallback":"hardware_queries_enabled"}
    }}));
    assert!(rows.iter().any(|r| r.label == "Fog lamps"
        && r.value == "Off" && r.note.as_deref() == Some("no local lights")));
    assert!(rows.iter().any(|r| r.label == "Groom GI"
        && r.note.as_deref() == Some("no screen probe gather")));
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
fn engine_dock_keeps_delayed_gpu_timings_on_their_frame_and_out_of_the_serial_sum() {
    let mut d = Diagnostics::default();
    d.observe(&json!({"frame":1,"wall_ms":40,"cpu_work_ms":4}));
    d.observe(&json!({"frame":2,"wall_ms":20}));
    let data = json!({"frame":3,"wall_ms":20,"gpu":{"frame":1,"total_ms":20,
        "passes_ms":{"post":4,"sky":16,"unknown":null},"lumen_ms":{"nested":12}}});
    d.observe(&data);
    d.observe(&data);
    let mut rows = vec![PhotoRow::new("GPU ms", String::new(), None)];
    d.trends(&mut rows);
    assert_eq!(rows[0].trend, vec![Some(0.5), None, None]);
    let passes = gpu_rows(&data);
    assert_eq!(passes[0].value, "20.0 ms");
    assert_eq!(passes[2].label, "sky");
    assert_eq!(passes[3].label, "post");
    assert_eq!(passes[4].label, "Lumen detail");
    assert_eq!(passes[5].label, "nested");
    assert_eq!(passes.len(), 6);
    d.observe(&json!({"frame":7,"wall_ms":11,"gpu":{"frame":1,"total_ms":20}}));
    assert_eq!(d.samples.len(), 1);
    assert_eq!(d.samples[0].gpu, None);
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
