//! The play window's counters of the game lane (game_lane.rs `SWITCHES`): what ran in real play,
//! written to `<out>/play-counters.json` when the window closes, if any game switch or
//! `--tap-script` was given. The proof ladder's rung 2 reads these: a unit test or a scripted
//! harness beside the window does not count.

use serde_json::json;

#[derive(Default)]
pub(super) struct PlayCounters {
    /// Drawn frames, and of those the frames of play (not paused, photo or fly mode).
    pub frames: u64,
    pub play_frames: u64,
    /// Frames of play shorter than one fixed step (1/60 s): the frames that can run no step.
    pub short_frames: u64,
    /// Frame times of play, ms, for the report's median and fastest.
    pub frame_ms: Vec<f32>,
    /// Frames of play whose HUD branch ran with a UI, with or without `--play-hud` (the
    /// window's own count, beside the HUD's `HudReadout`).
    pub hud_branch_frames: u64,
    /// Frames that reached the screen, and frames the surface refused (a covered window).
    pub presented_frames: u64,
    pub unpresented_frames: u64,
}

impl PlayCounters {
    pub fn frame(&mut self, dt_s: f64, in_play: bool) {
        let previous = super::resident::abi::Snapshot {
            frames: self.frames,
            play_frames: self.play_frames,
            short_frames: self.short_frames,
        };
        let counts = super::resident::frame(previous, dt_s, in_play, eo_player::tuning::FIXED_STEP_S);
        self.frames = counts.frames;
        self.play_frames = counts.play_frames;
        self.short_frames = counts.short_frames;
        if in_play {
            if self.frame_ms.len() < 1 << 20 {
                self.frame_ms.push((dt_s * 1000.0) as f32);
            }
        }
    }

    /// The report: the switches as parsed, the window's frames, the action map's and the
    /// player's tap counts, the HUD's readout and the script's result.
    pub fn report(
        &self,
        game: crate::game_lane::GameSwitches,
        map: &eo_player::input::ActionMap,
        jumps: eo_player::JumpCounts,
        hud: Option<&eo_ui::HudReadout>,
        script: Option<serde_json::Value>,
    ) -> serde_json::Value {
        let mut ms = self.frame_ms.clone();
        ms.sort_by(f32::total_cmp);
        let median = ms.get(ms.len() / 2).copied();
        let registry: Vec<_> = crate::game_lane::SWITCHES
            .iter()
            .map(|s| json!({ "switch": format!("--{}", s.name), "step": s.step, "on": game.get(s.name), "what": s.what, "counters": s.counters }))
            .collect();
        json!({
            "registry": registry,
            "switches": { "latch_taps": game.latch_taps, "play_hud": game.play_hud, "context_hud": game.context_hud, "jump_assist": game.jump_assist, "tap_script": game.tap_script },
            "frames": self.frames,
            "play_frames": self.play_frames,
            "short_frames": self.short_frames,
            "presented_frames": self.presented_frames,
            "unpresented_frames": self.unpresented_frames,
            "frame_ms": { "median": median, "fastest": ms.first(), "slowest": ms.last() },
            "taps": { "edges_between_redraws": map.edges_between_redraws },
            "player": {
                "jump_inputs": jumps.inputs,
                "jump_inputs_on_stepless_frames": jumps.inputs_on_stepless_frames,
                "jump_latched_on_stepless_frames": jumps.latched_on_stepless_frames,
                "jumps_from_latch": jumps.taken_from_latch,
                "jumps_started": jumps.jumps_started,
                "jumps_from_coyote": jumps.coyote_jumps,
                "jumps_from_buffer": jumps.buffered_jumps,
            },
            "hud": {
                "branch_frames": self.hud_branch_frames,
                "frames_drawn": hud.map_or(0, |h| h.frames),
                "frames_with_street_line": hud.map_or(0, |h| h.frames_with_street_line),
                "frames_with_radar": hud.map_or(0, |h| h.frames_with_radar),
                "frames_with_clock_halo": hud.map_or(0, |h| h.frames_with_clock_halo),
                "last_street_line": hud.map(|h| h.street_district.clone()),
                "last_clock": hud.map(|h| h.clock.clone()),
                "compass": hud.map(|h| h.compass),
            },
            "script": script,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every counter the registry names (game_lane.rs `SWITCHES`) is a key of the report.
    #[test]
    fn every_registered_counter_is_in_the_report() {
        let c = PlayCounters::default();
        let hud = eo_ui::HudReadout::default();
        let r = c.report(Default::default(), &Default::default(), Default::default(), Some(&hud), None);
        for s in crate::game_lane::SWITCHES {
            for key in s.counters {
                let v = key.split('.').fold(&r, |v, k| &v[k]);
                assert!(v.is_u64(), "--{}: {key} is not a count in the report", s.name);
            }
        }
        assert_eq!(r["registry"].as_array().map(Vec::len), Some(crate::game_lane::SWITCHES.len()));
    }
}
