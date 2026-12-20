//! Bounded play diagnostics. The forward feed is produced after opaque
//! receivers and can first influence their next frame.

use eo_render::{GpuContext, Renderer};
use serde_json::json;

pub(super) struct Window {
    remaining: u16,
}

impl Window {
    pub(super) fn from_env() -> Self {
        Self::new(
            std::env::var("EO_LIGHT_FIELD_PLAY_FRAMES").ok().as_deref(),
            std::env::var("EO_LIGHT_FIELD_EVIDENCE").as_deref() == Ok("1"),
        )
    }

    fn new(value: Option<&str>, recording: bool) -> Self {
        let count = value.and_then(|v| v.parse::<u16>().ok()).unwrap_or(0);
        Self {
            remaining: if recording { count.min(240) } else { 0 },
        }
    }

    fn take(&mut self, eligible: bool) -> bool {
        if self.remaining == 0 || !eligible {
            return false;
        }
        self.remaining -= 1;
        true
    }

    pub(super) fn arm(&mut self, renderer: &Renderer, player: bool) -> bool {
        if self.remaining == 0 || !self.take(player && renderer.light_samples.get().is_some()) {
            return false;
        }
        renderer.prepare_light_field_candidate();
        true
    }
}

pub(super) fn record(
    ctx: &GpuContext,
    renderer: &Renderer,
    presented: u64,
    eye: [f32; 3],
    forward: [f32; 3],
    fov_y_deg: f32,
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
    eprintln!(
        "forward field {}",
        json!({
            "presented":presented, "eye_m":eye, "forward":forward, "fov_y_deg":fov_y_deg,
            "light_samples":samples, "radiance_coverage":cache, "forward_feed_for_next_frame":report,
        })
    );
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
}
