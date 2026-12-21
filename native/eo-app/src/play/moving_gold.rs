//! Opt-in, bounded evidence for the first native walking pulse.
use eo_player::input::InputFrame;
use eo_render::{GpuContext, Renderer, camera::Camera, cluster_draw::PresentedFrame};
use glam::DVec3;
use serde_json::{Value, json};

const NATIVE_REQUESTS_AFTER_START: u8 = 8;

pub(super) struct Cadence {
    requested: bool,
    length: u8,
    first: Option<u64>,
    last: u64,
    baseline_left: bool,
    native_left: u8,
    window: Option<(u64, (u128, u64))>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ticket {
    first: Option<u64>,
    index: Option<u8>,
    native: bool,
}

impl Cadence {
    pub(super) fn from_env() -> Self {
        let raw = std::env::var_os("EO_MOVING_GOLD_FRAMES");
        Self::new(raw.as_ref().map(|s| s.to_str().unwrap_or("")))
    }

    fn new(raw: Option<&str>) -> Self {
        let length = raw.and_then(|s| s.parse().ok())
            .filter(|n| (6..=16).contains(n)).unwrap_or(0);
        Self { requested: raw.is_some(), length, first: None, last: 0, window: None,
            baseline_left: length != 0, native_left: if length != 0 { NATIVE_REQUESTS_AFTER_START } else { 0 } }
    }

    pub(super) fn walk_available(&self) -> bool {
        self.first.is_none() && self.length == 16
    }

    pub(super) fn requested(&self) -> bool { self.requested }
    pub(super) fn enabled(&self) -> bool { self.length != 0 }

    pub(super) fn take(&mut self, frame: u64, eligible: bool, moved: bool, native: bool) -> Option<Ticket> {
        if !self.enabled() || frame <= self.last { return None }
        self.last = frame;
        if self.first.is_none() && eligible && moved {
            self.first = Some(frame);
        }
        let index = self.first.and_then(|start| frame.checked_sub(start))
            .filter(|&n| n < u64::from(self.length)).map(|n| n as u8);
        let requested_native = if !eligible || !native {
            false
        } else if self.first.is_some() {
            // An image already covered by the first-motion window need
            // not consume one of the separate request slots.
            if index.is_some() {
                true
            } else if self.native_left != 0 {
                self.native_left -= 1;
                true
            } else { false }
        } else if self.baseline_left {
            self.baseline_left = false;
            true
        } else { false };
        if eligible && (index.is_some() || requested_native) {
            Some(Ticket { first: self.first, index, native: requested_native })
        } else { None }
    }
}

pub(super) struct Capture {
    ticket: Ticket,
    serial_before: u64,
    before: Value,
    contiguous: bool,
}

impl Cadence {
    fn contiguous(&mut self, ticket: Ticket, origin: PresentedFrame) -> bool {
        let Some(index) = ticket.index else { return true };
        let Some(revision) = origin.revision else { return false };
        if ticket.first.and_then(|first| first.checked_add(index.into())) != Some(origin.frame) {
            return false;
        }
        if index > 0 && self.window != Some((origin.frame - 1, revision)) {
            return false;
        }
        self.window = Some((origin.frame, revision));
        true
    }

    // Agent attachment and light-sample installation can occur many
    // presentations after launch. Bracket this exact encode in both clocks.
    pub(super) fn pre_encode(&mut self, ticket: Ticket, origin: PresentedFrame,
                             renderer: &Renderer, serial_before: u64) -> Capture {
        let player = renderer.agents.get().filter(|a| a.enabled())
            .and_then(|a| a.player_trace_sample()).unwrap_or(Value::Null);
        let before = json!({"current":player["current"], "current_player":player["current_player"],
            "subject_origin":player["subject_origin"]});
        Capture { ticket, serial_before, before, contiguous: self.contiguous(ticket, origin) }
    }
}

pub(super) fn idle_input(frame: &InputFrame) -> bool {
    frame.pressed.is_empty() && frame.just_pressed.is_empty()
        && frame.move_magnitude == 0. && frame.look_yaw == 0. && frame.look_pitch == 0.
        && frame.throttle == 0. && frame.brake == 0. && frame.steer == 0.
}

pub(super) fn forward_input(frame: &InputFrame) -> bool {
    frame.move_magnitude > 0. && frame.move_y > 0. && frame.move_x == 0.
        && frame.look_yaw == 0. && frame.look_pitch == 0.
}

pub(super) fn advanced(before: DVec3, after: DVec3) -> bool {
    let d = after - before;
    d.is_finite() && d.x * d.x + d.z * d.z > 1e-10
}

fn next(previous: &Value, current: &Value) -> bool {
    previous.as_u64().and_then(|v| v.checked_add(1)).is_some_and(|v| current == v)
}

// Current camera scatter and TLAS admission are distinct. A full camera
// draw is still measurable when the skin budget omitted the traced pose.
fn ownership(before: &Value, p: &Value) -> (bool, bool) {
    let s = &p["current"];
    let subject = &p["current_player"];
    let source = p["subject_origin"].as_str();
    let stamp_ok = p["state"] == "current" && p["source"] == *s && p["source_age_frames"] == 0
        && next(&before["current"]["frame"], &s["frame"])
        && ["epoch", "upload", "palette_upload"].iter().all(|k|
            s[*k].is_u64() && before["current"][*k] == s[*k])
        && s["epoch"] != 0 && s["upload"] != 0
        && before["current_player"] == *subject && before["subject_origin"] == p["subject_origin"]
        && matches!(source, Some("ordinary_agent_mesh" | "live_palette"))
        && (source != Some("live_palette") || s["palette_upload"] != 0)
        && subject["agent_index"].is_u64() && subject["model"].is_u64()
        && subject["position"].as_array().is_some_and(|a| a.len() == 3 && a.iter().all(Value::is_number))
        && ["agent_index", "model", "position"].iter().all(|k| p[*k] == subject[*k]);
    if !stamp_ok { return (false, false); }
    let c = &p["camera"];
    let camera = c["indices"].as_u64().is_some_and(|n| n > 0)
        && c["lod"].as_u64().zip(subject["agent_index"].as_u64()).is_some_and(|(lod, agent)|
            lod < 2 && agent < (1 << 28) && c["scatter_entry"] == (agent | (lod << 28)));
    let skin = &p["skin_admission"];
    let admitted = &skin["trace"];
    let trace = &p["trace"];
    let rt = p["rt_scene_frame"].as_u64();
    let traced = rt.is_some_and(|n| n > 0 && skin["rt_scene_frame"] == n && skin["last_tlas_frame"] == n)
        && skin["stamp"] == *s && skin["player"] == *subject && skin["subject_origin"] == p["subject_origin"]
        && ["agent_index", "model", "position"].iter().all(|k| admitted[*k] == subject[*k])
        && ["slot", "lod", "vertices", "indices", "first_index"].iter().all(|k|
            trace[*k].is_u64() && trace[*k] == admitted[*k])
        && admitted["triangles"].as_u64().is_some_and(|n| n > 0 && n.checked_mul(3) == trace["indices"].as_u64());
    (camera, traced)
}

fn stages(samples: &Value, serial_before: u64, half: &Value) -> bool {
    let frame = &samples["frame"];
    let sun = &samples["sun_dispatch"];
    let post = &samples["post_stages"];
    let contact = samples["layers"].get("sun_contact");
    next(&json!(serial_before), frame) && sun["frame"] == *frame && post["frame"] == *frame
        && sun["dispatch"].as_u64().is_some_and(|n| n <= u32::MAX as u64 && sun["bank"] == (n & 1))
        && sun["history_eligible"].is_boolean()
        && sun["contact"].as_bool().is_some_and(|on| match contact {
            Some(layer) => on && layer["size"] == *half, None => !on,
        })
        && ["resolve", "wires", "cmaa2", "dof", "motion_blur"].iter().all(|k| post[*k].is_boolean())
        && samples["layers"]["receiver_depth"]["format"] == "R32Float"
}

pub(super) fn record(
    capture: Capture, ctx: &GpuContext, renderer: &Renderer, origin: PresentedFrame,
    cam: &Camera, viewport: [u32; 2], before: Option<DVec3>, after: DVec3,
    tick: u64, forward_input: bool,
) -> Option<u8> {
    // The caller already retired this exact offscreen submission; sample
    // the current camera and player before Session::presented publishes it.
    let projection = super::forward_feed::sampled_projection(
        cam, renderer.look.sky.jitter(), renderer.look.current_camera());
    let player = renderer.agents.get().filter(|a| a.enabled())
        .and_then(|a| a.player_trace_sample()).unwrap_or(Value::Null);
    let ticket = capture.ticket;
    let (camera, traced) = ownership(&capture.before, &player);
    let samples = renderer.light_samples.get().map(|s| match s.read(ctx) {
        Ok(v) => v,
        Err(e) => json!({"status":"read_error","reason":e.to_string()}),
    }).unwrap_or(Value::Null);
    let full = json!(viewport);
    let half = json!(viewport.map(|d| (d / 2).max(1)));
    let layers = &samples["layers"];
    let full_ok = ["raster", "receiver_depth", "normal", "direct", "composite", "scene", "post_resolve", "pre_dof",
        "pre_motion_blur", "post_motion_blur", "display"].iter().all(|name|
        layers[*name]["size"] == full);
    let half_ok = ["sun_trace_raw", "sun_temporal", "sun_moments", "sun_geometry",
        "sun_visibility", "sun_depth"].iter().all(|name| layers[*name]["size"] == half);
    let contact = layers.get("sun_contact").is_some_and(|layer| layer["size"] == half);
    let stages_ok = stages(&samples, capture.serial_before, &half);
    let complete = camera && projection.is_some() && full_ok && half_ok && stages_ok && capture.contiguous;
    let row = json!({
        "schema":1, "status":if complete { "recorded" } else { "incomplete" },
        "probe_before":capture.before,"sample_serial_before":capture.serial_before,
        "window_contiguous":capture.contiguous,"stages_current":stages_ok,
        "moving":forward_input && before.is_some_and(|p| advanced(p, after)),
        "presented":origin.frame,
        "revision":origin.revision.map(|(launch, rev)| format!("{launch:x}-{rev}")),
        "first":ticket.first, "index":ticket.index, "native_frame_requested":ticket.native,
        "controller":{"feet_before":before.map(|p| p.to_array()), "feet":after.to_array(),
            "tick":tick,"forward_injected":forward_input,"advanced":before.is_some_and(|p| advanced(p, after))},
        "camera":{"eye_m":cam.eye.to_array(),"forward":cam.forward().to_array(),"fov_y_deg":cam.fov_y_deg},
        "lens":{"viewport":viewport,"aspect":cam.aspect,"near":cam.near,"far":cam.far,"roll":cam.roll,
            "projection_shift_ndc":cam.jitter,"sampled_view_proj_cols":projection},
        "current_player_camera":camera,"current_player_trace":traced,"player_trace_sample":player,
        "full_layers":full_ok,"half_layers":half_ok,"contact_layer":contact,
        "lighting_state":renderer.look.sky.lighting_state(),
        "drawn_exposure":renderer.look.sky.drawn_exposure(),"light_samples":samples,
    });
    eprintln!("moving gold {row}");
    ticket.index.filter(|_| complete && traced && forward_input && before.is_some_and(|p| advanced(p, after)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_gold_binds_agent_clock_and_separates_tlas_from_camera() {
        let subject = json!({"agent_index":4,"model":59,"position":[1.,2.,3.]});
        let before = json!({"current":{"epoch":7,"frame":9,"upload":6,"palette_upload":3},
            "current_player":subject,"subject_origin":"live_palette"});
        let mut p = before.clone();
        p["current"]["frame"] = json!(10);
        let stamp = p["current"].clone();
        p["source"] = stamp.clone();
        p["state"] = json!("current");
        p["source_age_frames"] = json!(0);
        p["rt_scene_frame"] = json!(13);
        p["camera"] = json!({"lod":0,"indices":90,"scatter_entry":4});
        for k in ["agent_index", "model", "position"] { p[k] = subject[k].clone(); }
        assert_eq!(ownership(&before, &p), (true, false));
        // A different valid traced LOD cannot establish identical geometry.
        let pick = json!({"slot":2,"lod":1,"vertices":18,"indices":24,"first_index":42});
        p["trace"] = pick.clone();
        p["skin_admission"] = json!({"stamp":stamp,"player":subject,"subject_origin":"live_palette",
            "rt_scene_frame":13,"last_tlas_frame":13,"trace":pick});
        p["skin_admission"]["trace"]["triangles"] = json!(8);
        for k in ["agent_index", "model", "position"] {
            p["skin_admission"]["trace"][k] = subject[k].clone();
        }
        assert_eq!(ownership(&before, &p), (true, true));
        for k in ["epoch", "frame", "upload", "palette_upload"] {
            let mut stale = before.clone();
            stale["current"][k] = json!(77);
            assert_eq!(ownership(&stale, &p), (false, false));
        }
        p["skin_admission"]["trace"]["slot"] = json!(1);
        assert_eq!(ownership(&before, &p), (true, false));
        p["skin_admission"]["trace"]["slot"] = json!(2);
        p["camera"]["scatter_entry"] = json!(3);
        assert_eq!(ownership(&before, &p), (false, true));
        p["camera"] = Value::Null;
        assert_eq!(ownership(&before, &p), (false, true));
    }

    #[test]
    fn moving_gold_rejects_stale_or_partial_dispatches_and_window_gaps() {
        let half = json!([960,540]);
        let mut samples = json!({"frame":99, "layers":{"receiver_depth":{"format":"R32Float"}},
            "sun_dispatch":{"frame":99,"dispatch":17,"bank":1,"history_eligible":false,"contact":false},
            "post_stages":{"frame":99,"resolve":true,"wires":false,"cmaa2":false,"dof":true,"motion_blur":false}});
        assert!(stages(&samples, 98, &half));
        assert!(!stages(&samples, 97, &half));
        samples["sun_dispatch"]["contact"] = json!(true);
        assert!(!stages(&samples, 98, &half));
        samples["layers"]["sun_contact"] = json!({"size":half});
        assert!(stages(&samples, 98, &half));
        for k in ["sun_dispatch", "post_stages"] {
            let mut stale = samples.clone();
            stale[k]["frame"] = json!(98);
            assert!(!stages(&stale, 98, &half));
        }
        samples["sun_dispatch"]["bank"] = json!(0);
        assert!(!stages(&samples, 98, &half));

        let mut w = Cadence::new(Some("6"));
        let origin = |frame, rev| PresentedFrame { frame, revision:Some((7,rev)) };
        let start = w.take(120, true, true, false).unwrap();
        assert!(w.contiguous(start, origin(120, 2)));
        let second = w.take(121, true, true, false).unwrap();
        assert!(!w.contiguous(second, origin(121, 3)));
        let third = w.take(122, true, true, false).unwrap();
        assert!(!w.contiguous(third, origin(122, 2)));
    }

    #[test]
    fn moving_gold_spans_first_real_movement_and_bounds_native_requests() {
        let mut w = Cadence::new(Some("6"));
        // Early native frames may use exactly one baseline. They cannot
        // open the motion window or steal its later image reservations.
        assert_eq!(w.take(1, true, false, true), Some(Ticket { first: None, index: None, native: true }));
        assert_eq!(w.take(2, true, false, true), None);
        assert_eq!(w.take(3, false, true, true), None);
        assert_eq!(w.take(4, true, false, false), None);
        assert_eq!(w.take(5, true, true, false), Some(Ticket { first: Some(5), index: Some(0), native: false }));
        assert_eq!(w.take(6, true, true, true), Some(Ticket { first: Some(5), index: Some(1), native: true }));
        assert_eq!(w.take(6, true, true, true), None);
        assert_eq!(w.take(7, false, true, true), None);
        assert_eq!(w.take(10, true, false, false), Some(Ticket { first: Some(5), index: Some(5), native: false }));
        assert_eq!(w.take(11, true, true, false), None);
        for f in 12..20 {
            assert_eq!(w.take(f, true, true, true), Some(Ticket { first: Some(5), index: None, native: true }));
        }
        assert_eq!(w.take(20, true, true, true), None);
    }

    #[test]
    fn moving_gold_invalid_or_disabled_cannot_arm_and_input_has_to_move() {
        for (value, requested) in [(None, false), (Some(""), true), (Some("17"), true), (Some("5"), true)] {
            let mut w = Cadence::new(value);
            assert_eq!(w.requested(), requested);
            assert!(!w.enabled());
            assert_eq!(w.take(1, true, true, true), None);
        }
        let mut frame = InputFrame::default();
        assert!(idle_input(&frame) && !forward_input(&frame));
        frame.move_y = 0.25;
        frame.move_magnitude = 0.25;
        assert!(!idle_input(&frame) && forward_input(&frame));
        frame.move_x = 0.2;
        assert!(!forward_input(&frame));
        assert!(!advanced(DVec3::ZERO, DVec3::Y));
        assert!(advanced(DVec3::ZERO, DVec3::X * 0.001));
    }
}
