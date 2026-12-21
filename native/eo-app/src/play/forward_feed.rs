//! Bounded play diagnostics. The forward feed is produced after opaque
//! receivers and can first influence their next frame.

use eo_render::{GpuContext, Renderer, camera::Camera, cluster_draw::PresentedFrame};
use serde_json::{Value, json};

pub(super) struct Window {
    remaining: u16,
    delayed: Option<Box<Delayed>>,
}

struct Delayed {
    eligible_start: u64,
    eligible_left: u64,
    first: Option<u64>,
    last_seen: Option<u64>,
    count: u16,
    previous: Option<Link>,
}

impl Window {
    pub(super) fn from_env() -> Self {
        let start = std::env::var_os("EO_LIGHT_FIELD_PLAY_START");
        Self::new(
            std::env::var("EO_LIGHT_FIELD_PLAY_FRAMES").ok().as_deref(),
            std::env::var("EO_LIGHT_FIELD_EVIDENCE").as_deref() == Ok("1"),
        ).starting(start.as_ref().map(|s| s.to_str().unwrap_or("")))
    }

    fn new(value: Option<&str>, recording: bool) -> Self {
        let count = value.and_then(|v| v.parse::<u16>().ok()).unwrap_or(0);
        Self {
            remaining: if recording { count.min(240) } else { 0 },
            delayed: None,
        }
    }

    // No START keeps the original eligible-view counter. START denotes the
    // one-based eligible on-foot view that opens an absolute presented window.
    // Once open, skipped presentations count toward its fixed length.
    fn starting(mut self, start: Option<&str>) -> Self {
        if let Some(start) = start {
            self.remaining = self.remaining.min(12);
            let Some(eligible_start) = start.parse::<u64>().ok().filter(|&n| {
                n > 0 && self.remaining != 0 && n.checked_add(u64::from(self.remaining) - 1).is_some()
            }) else {
                self.remaining = 0;
                return self;
            };
            self.delayed = Some(Box::new(Delayed {
                eligible_start, eligible_left: eligible_start, first: None, last_seen: None,
                count: self.remaining, previous: None,
            }));
        }
        self
    }

    fn take(&mut self, eligible: bool) -> bool {
        if self.remaining == 0 || !eligible {
            return false;
        }
        self.remaining -= 1;
        true
    }

    fn take_at(&mut self, presented: u64, eligible: bool, on_foot: bool) -> bool {
        let Some(delay) = &mut self.delayed else { return self.take(eligible) };
        if self.remaining == 0 || presented == 0 || delay.last_seen.is_some_and(|n| presented <= n) {
            return false;
        }
        if delay.first.is_some() && delay.last_seen.and_then(|n| n.checked_add(1)) != Some(presented) {
            delay.previous = None;
        }
        delay.last_seen = Some(presented);
        if delay.first.is_none() {
            if !eligible || !on_foot { return false; }
            delay.eligible_left -= 1;
            if delay.eligible_left != 0 { return false; }
            if presented.checked_add(u64::from(delay.count) - 1).is_none() {
                self.remaining = 0;
                return false;
            }
            delay.first = Some(presented);
        }
        let Some(i) = delay.first.and_then(|first| presented.checked_sub(first)) else { return false };
        let left = u64::from(delay.count).saturating_sub(i) as u16;
        self.remaining = left.saturating_sub(1);
        if left == 0 || !eligible || !on_foot {
            delay.previous = None;
            return false;
        }
        true
    }

    pub(super) fn arm(&mut self, renderer: &Renderer, frame: u64, player: bool, on_foot: bool) -> bool {
        if self.remaining == 0 || !self.take_at(frame, player && renderer.light_samples.get().is_some(), on_foot) {
            return false;
        }
        renderer.prepare_light_field_candidate();
        true
    }
}

// Both the AO producer and the submitted player camera must own the exact
// sampled view. Compare the matrix including authored shift and temporal jitter.
pub(super) fn sampled_projection(
    cam: &Camera,
    temporal: [f32; 2],
    current: Option<(glam::Mat4, glam::Vec3, glam::Vec3, f32)>,
) -> Option<[[f32; 4]; 4]> {
    let sampled = Camera { jitter: [cam.jitter[0] + temporal[0], cam.jitter[1] + temporal[1]], ..*cam };
    let vp = sampled.view_proj();
    let cols = vp.to_cols_array_2d();
    if current != Some((vp, cam.eye, cam.forward(), cam.fov_y_deg.to_radians()))
        || !cols.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    Some(cols)
}

// Keep one bounded producer for the next join. Upload indices, skin slots
// and TLAS instance indices may all change between successive frames.
struct Link {
    stable: Value,
    ticks: [u64; 5],
    upload: [u64; 2],
    cache: u32,
    current: Value,
    scatter: bool,
}

impl Link {
    fn follows(&self, old: &Self, previous: &Value) -> bool {
        self.stable == old.stable && previous == &old.current
            && self.cache == old.cache.wrapping_add(1)
            && old.ticks.iter().zip(self.ticks).all(|(a, b)| a.checked_add(1) == Some(b))
            && old.upload.iter().zip(self.upload).all(|(&a, b)| a <= b)
    }

    fn joined(origin: PresentedFrame, lens: &Value, sampled: Option<[[f32; 4]; 4]>,
              uv: &[[f32; 2]], samples: &Value, field: &Value, player: &Value) -> Option<Self> {
        let (launch, version) = origin.revision?;
        let ao = &samples["ao_producers"]["current"];
        let producer = &field["producer"];
        let support = &producer["support"];
        let cache = u32::try_from(producer["cache_frame"].as_u64()?).ok()?;
        let serial = samples["frame"].as_u64()?;
        let rows = support["samples"].as_array()?;
        if field["status"] != "recorded" || support["status"] != "recorded"
            || samples["uv"] != json!(uv) || uv.is_empty()
            || rows.len() != uv.len()
            || !rows.iter().zip(uv).all(|(row, p)| row["uv"] == json!(p))
            || support["cache_frame"] != cache || ao["lf_cache_frame"] != cache
            || ao["frame"] != serial || ao["full"] != lens["viewport"]
            || ao["eye"] != lens["eye_m"] || ao["forward"] != lens["forward"]
            || ao["view_proj_cols"] != json!(sampled?) {
            return None;
        }

        // Exact equality joins the LF encode-time TLAS copy with the CPU
        // admission for this upload, even if the scatter readback is late.
        let skin = &support["player_skin_witness"];
        let stamp = &skin["stamp"];
        let subject = &skin["player"];
        let trace = &skin["trace"];
        let source = skin["subject_origin"].as_str()?;
        let model = subject["model"].as_u64()?;
        let agent = subject["agent_index"].as_u64()?;
        let rt = skin["rt_scene_frame"].as_u64()?;
        let epoch = stamp["epoch"].as_u64()?;
        let frame = stamp["frame"].as_u64()?;
        let upload = [stamp["upload"].as_u64()?, stamp["palette_upload"].as_u64()?];
        if !matches!(source, "live_palette" | "ordinary_agent_mesh")
            || [rt, epoch, frame, upload[0]].contains(&0) || (source == "live_palette" && upload[1] == 0)
            || skin["last_tlas_frame"] != rt || trace["agent_index"] != agent || trace["model"] != model
            || subject["position"].as_array()?.len() != 3
            || trace["position"] != subject["position"] || trace["triangles"].as_u64()? == 0
            || player["current"] != *stamp || player["current_player"] != *subject
            || player["subject_origin"] != source || player["skin_admission"] != *skin {
            return None;
        }
        // A valid LOD0 draw can have an LOD1 trace. The camera record is
        // a scatter witness, not proof of a winning pixel or identical LOD.
        let scatter = player["state"] == "current" && player["source"] == *stamp
            && player["rt_scene_frame"] == rt && player["model"] == model && player["agent_index"] == agent
            && player["position"] == subject["position"] && player["same_indexed_mesh"].is_boolean()
            && player["camera"]["indices"].as_u64().is_some_and(|n| n > 0);
        Some(Self {
            stable: json!([format!("{launch:x}"), version, lens, uv, epoch, source, model]),
            ticks: [origin.frame, serial, field["feed_dispatches"].as_u64()?, frame, rt],
            upload, cache, current: ao.clone(), scatter,
        })
    }
}

impl Delayed {
    fn metadata(&mut self, origin: PresentedFrame, lens: Value, sampled: Option<[[f32; 4]; 4]>,
                uv: &[[f32; 2]], samples: &Value, field: &Value, player: Value) -> Value {
        let index = self.first.and_then(|first| origin.frame.checked_sub(first))
            .filter(|&i| i < u64::from(self.count) && self.last_seen == Some(origin.frame));
        let link = index.and_then(|_| Link::joined(origin, &lens, sampled, uv, samples, field, &player));
        let pair = link.as_ref().zip(self.previous.as_ref())
            .filter(|(b, a)| b.follows(a, &samples["ao_producers"]["previous"]));
        let result = json!({
            "eligible_start":self.eligible_start, "first_presented":self.first, "count":self.count, "index":index,
            "revision":origin.revision.map(|(launch, version)| format!("{launch:x}-{version}")),
            "lens":lens, "sampled_view_proj_cols":sampled, "player_trace_sample":player,
            "matched_upload":link.is_some(),
            "current_scatter":link.as_ref().is_some_and(|s| s.scatter),
            "consecutive_upload_pair":pair.is_some(),
            "consecutive_scatter_pair":pair.is_some_and(|(b,a)| b.scatter && a.scatter),
        });
        self.previous = link;
        result
    }
}

pub(super) fn record(
    window: &mut Window,
    ctx: &GpuContext,
    renderer: &Renderer,
    origin: PresentedFrame,
    cam: &Camera,
    viewport: [u32; 2],
) {
    let uv = renderer
        .light_samples
        .get()
        .map_or(&[][..], |s| s.sample_coordinates());
    let report = match renderer.light_field_evidence(ctx, uv) {
        Ok(Some(feed)) => feed,
        Ok(None) => json!({"status":"not_recorded"}),
        Err(e) => json!({"status":"read_error","reason":e.to_string()}),
    };
    let samples = renderer.light_samples.get().map(|s| match s.read(ctx) {
        Ok(mut value) => {
            value["drawn_exposure"] = json!(renderer.look.sky.drawn_exposure());
            value
        }
        Err(e) => json!({"status":"read_error","reason":e.to_string()}),
    });
    let cache = renderer
        .radiance_cache()
        .filter(|c| c.lumen_radiance_cache_active())
        .map(|c| c.lumen_radiance_cache_report());
    let mut row = json!({
        "presented":origin.frame, "eye_m":cam.eye.to_array(), "forward":cam.forward().to_array(), "fov_y_deg":cam.fov_y_deg,
        "light_samples":samples, "radiance_coverage":cache, "forward_feed_for_next_frame":report,
    });
    if let Some(delay) = &mut window.delayed {
        // Harvest only after the existing evidence reads. No extra GPU wait.
        let player = renderer.agents.get()
            .filter(|a| a.enabled() && renderer.planet_scene().is_none() && renderer.trace_camera_supported())
            .and_then(|a| a.player_trace_sample()).unwrap_or(Value::Null);
        let lens = json!({
            "eye_m":cam.eye.to_array(), "forward":cam.forward().to_array(), "fov_y_deg":cam.fov_y_deg,
            "aspect":cam.aspect, "near":cam.near, "far":cam.far, "roll":cam.roll,
            "projection_shift_ndc":cam.jitter, "viewport":viewport,
        });
        let sampled = sampled_projection(cam, renderer.look.sky.jitter(), renderer.look.current_camera());
        row["play_window"] = delay.metadata(origin, lens, sampled, uv,
            samples.as_ref().unwrap_or(&Value::Null), &report, player);
        if window.remaining == 0 {
            delay.previous = None;
        }
    }
    eprintln!("forward field {row}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_field_play_window_is_opt_in_and_counts_only_eligible_views() {
        for mut window in [
            Window::new(None, true),
            Window::new(Some("0"), true),
            Window::new(Some("-1"), true),
            Window::new(Some("4"), false),
        ] {
            assert!(!window.take(true));
        }
        let mut window = Window::new(Some("2"), true);
        for (eligible, recorded) in [
            (false, false),
            (true, true),
            (false, false),
            (true, true),
            (true, false),
        ] {
            assert_eq!(window.take(eligible), recorded);
        }
        let mut bounded = Window::new(Some("1200"), true);
        assert_eq!((0..500).filter(|_| bounded.take(true)).count(), 240);
    }

    #[test]
    fn light_field_play_window_waits_for_eligible_on_foot_views_and_never_refills_gaps() {
        let delayed = |start: &str| Window::new(Some("100"), true).starting(Some(start));
        for bad in ["", "0", "-1", "ten", "18446744073709551615"] {
            assert!(!delayed(bad).take_at(1, true, true));
        }
        assert!(!Window::new(Some("5"), false).starting(Some("1")).take_at(1, true, true));
        let mut legacy = Window::new(Some("1"), true).starting(None);
        assert!(legacy.take_at(50, true, false));

        // Long regional boot, then three eligible city views before arming
        // on the fourth. Later ineligible gaps consume presented slots.
        let mut w = delayed("4");
        let frames: Vec<_> = (1..100).filter(|&n| {
            let eligible = n != 33 && n != 42;
            let on_foot = n == 31 || n == 33 || n == 35 || n == 38 || (n >= 40 && n != 44);
            w.take_at(n, eligible, on_foot)
        }).collect();
        assert_eq!(frames, [40, 41, 43, 45, 46, 47, 48, 49, 50, 51]);

        let mut w = delayed("2");
        assert!(!w.take_at(49, true, true));
        assert!(!w.take_at(49, true, true));
        assert!(w.take_at(50, true, true));
        assert!(!w.take_at(50, true, true));
        assert!(w.take_at(61, true, true));
        assert!(!w.take_at(62, true, true));

        let mut w = delayed("1");
        assert!(!w.take_at(u64::MAX - 1, true, true));
    }

    #[test]
    fn light_field_play_window_requires_exact_sampled_camera_tuple() {
        let mut cam = Camera::new(glam::Vec3::new(2., 0., 0.), 0., 0., 16. / 9.);
        cam.jitter = [0.12, -0.08];
        cam.roll = 0.17;
        let temporal = [1. / 1920., -1. / 1080.];
        let sampled = Camera { jitter: [cam.jitter[0] + temporal[0], cam.jitter[1] + temporal[1]], ..cam };
        let stamp = |c: &Camera| Some((c.view_proj(), cam.eye, cam.forward(), cam.fov_y_deg.to_radians()));
        let exact = sampled.view_proj().to_cols_array_2d();
        assert_eq!(sampled_projection(&cam, temporal, stamp(&sampled)), Some(exact));
        assert!(sampled_projection(&cam, temporal, stamp(&cam)).is_none());
        let wrong = Camera { fov_y_deg: cam.fov_y_deg + 1., ..sampled };
        assert!(sampled_projection(&cam, temporal, stamp(&wrong)).is_none());
        assert!(sampled_projection(&cam, temporal, None).is_none());
        let mut wrong_eye = stamp(&sampled).unwrap();
        wrong_eye.1.x += 1.;
        assert!(sampled_projection(&cam, temporal, Some(wrong_eye)).is_none());
    }

    #[test]
    fn light_field_play_window_requires_the_same_uploaded_player_and_consecutive_producers() {
        let mut w = Window::new(Some("12"), true).starting(Some("1"));
        let uv = [[0.5, 0.75]];
        let lens = json!({"eye_m":[2,0,0],"forward":[0,0,-1],"viewport":[1920,1080],"fov_y_deg":52});
        let cam = Camera::new(glam::Vec3::new(2., 0., 0.), 0., 0., 16. / 9.);
        let projection = cam.view_proj().to_cols_array_2d();
        let ao = |n: u64| json!({"frame":n,"full":[1920,1080],"eye":[2,0,0],"forward":[0,0,-1],
            "lf_cache_frame":n,"view_proj_cols":projection});
        let body = json!({"model":59,"agent_index":7,"position":[2,0,-3]});
        let fixture = |n: u64| {
            let stamp = json!({"epoch":2,"frame":n,"upload":10,"palette_upload":n});
            let skin = json!({"stamp":stamp,"rt_scene_frame":n,"last_tlas_frame":n,
                "subject_origin":"live_palette","player":body,
                "trace":{"model":59,"agent_index":7,"position":[2,0,-3],"triangles":4,"lod":1}});
            let field = json!({"status":"recorded","feed_dispatches":n,"producer":{
                "cache_frame":n,"support":{"samples":[{"uv":uv[0]}],"cache_frame":n,
                "status":"recorded","player_skin_witness":skin}}});
            let samples = json!({"frame":n,"uv":uv,"ao_producers":{"current":ao(n),"previous":ao(n-1)}});
            let player = json!({"current":stamp,"source":stamp,"current_player":body,"state":"current",
                "subject_origin":"live_palette","skin_admission":skin,"camera":{"indices":24,"lod":0},
                "rt_scene_frame":n,"model":59,"agent_index":7,"position":[2,0,-3],"same_indexed_mesh":false});
            (PresentedFrame { frame:n, revision:Some((0xab, 2)) }, samples, field, player)
        };
        for n in 40..=42 {
            assert!(w.take_at(n, true, true));
            let (origin, samples, field, mut player) = fixture(n);
            if n == 42 { player["source"]["upload"] = json!(9); }
            let entry = w.delayed.as_mut().unwrap().metadata(origin, lens.clone(), Some(projection),
                &uv, &samples, &field, player);
            assert_eq!(entry["revision"], "ab-2");
            assert_eq!(entry["first_presented"], 40);
            assert_eq!(entry["eligible_start"], 1);
            assert_eq!(entry["index"], n - 40);
            assert_eq!(entry["matched_upload"], true);
            assert_eq!(entry["consecutive_upload_pair"], n > 40);
            assert_eq!(entry["consecutive_scatter_pair"], n == 41);
        }

        let (origin, samples, field, mut player) = fixture(43);
        let old = w.delayed.as_ref().unwrap().previous.as_ref().unwrap();
        let follows = |o, camera: &Value| {
            Link::joined(o, camera, Some(projection), &uv, &samples, &field, &player)
                .is_some_and(|new| new.follows(old, &samples["ao_producers"]["previous"]))
        };
        assert!(follows(origin, &lens));
        assert!(!follows(PresentedFrame { revision:None, ..origin }, &lens));
        assert!(!follows(PresentedFrame { revision:Some((0xac, 2)), ..origin }, &lens));
        assert!(!follows(PresentedFrame { revision:Some((0xab, 3)), ..origin }, &lens));
        assert!(!follows(PresentedFrame { frame:44, ..origin }, &lens));
        let mut changed = lens.clone();
        changed["fov_y_deg"] = json!(49);
        assert!(!follows(origin, &changed));
        assert!(Link::joined(origin, &lens, Some(projection), &[[0.25,0.75]],
            &samples, &field, &player).is_none());
        assert!(Link::joined(origin, &lens, None, &uv, &samples, &field, &player).is_none());
        let mut wrong = projection;
        wrong[0][0] += 0.1;
        assert!(Link::joined(origin, &lens, Some(wrong), &uv, &samples, &field, &player).is_none());
        player["skin_admission"]["trace"]["model"] = json!(21);
        assert!(Link::joined(origin, &lens, Some(projection), &uv, &samples, &field, &player).is_none());
    }
}
