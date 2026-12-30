//! The game lane's switches (GA of the Earth engine plan, section 5.19): one table, one reader.
//!
//! Every command-line parser (`main.rs` `parse_args_from`, `play.rs` `parse_full`, `ui.rs`
//! `Flags::parse_with`) hands each argument to [`GameSwitches::take`] before its own match, so
//! a game switch has one answer wherever it is read: `Args::game`. [`SWITCHES`] is the lane's
//! registry: each row names its switch, its plan step, what it changes and the counter that
//! shows it ran in play (`play-counters.json`, play/counters.rs). The test below checks that
//! every row is taken by every parser and that nothing else is.

use anyhow::{Result, anyhow};

/// One registered switch of the game lane.
#[derive(Clone, Copy, Debug)]
pub struct Switch {
    /// The switch without its dashes: `--NAME` on, `--no-NAME` off; off unless given.
    pub name: &'static str,
    /// The plan step it belongs to.
    pub step: &'static str,
    /// What it changes when on.
    pub what: &'static str,
    /// The `play-counters.json` keys that show the code ran in the play window.
    pub counters: &'static [&'static str],
}

/// The registry. Each switch is off unless given; the last of `--NAME` / `--no-NAME` wins.
pub const SWITCHES: &[Switch] = &[
    Switch {
        name: "latch-taps",
        step: "GA1",
        what: "a Jump, interact or lift-floor tap is kept until a fixed step takes it: a press and release \
               between two redraws (the action map's own bindings), and a tap on a drawn frame that runs no step",
        counters: &["taps.edges_between_redraws", "player.jump_latched_on_stepless_frames", "player.jumps_from_latch"],
    },
    Switch {
        name: "play-hud",
        step: "GA3",
        what: "the HUD on every frame of play, minimal for a player who never set it, its text on a 4.5:1 halo",
        counters: &["hud.frames_drawn", "hud.frames_with_street_line", "hud.frames_with_clock_halo"],
    },
    Switch {
        name: "context-hud",
        step: "HUD",
        what: "driving instruments and minimap, walking map for marked routes, vehicle prompts and clock in pause",
        counters: &["hud.frames_drawn", "hud.frames_with_radar"],
    },
    Switch {
        name: "jump-assist",
        step: "GA2 F4",
        what: "coyote time and a jump buffer on foot (eo-player `Character::jump_assist`, windows in fixed steps \
               from `tuning::jump_assist`): a Jump still starts for a moment in the air after walking off a kerb or \
               ledge, and a Jump pressed just before landing starts on landing; never a second jump in the air",
        counters: &["player.jumps_from_coyote", "player.jumps_from_buffer"],
    },
];

/// (`--play-hud`) What the switch does to the play HUD, in one place: the play window
/// (play.rs `ensure_ui`) and both captures of the HUD (ui.rs `hud-play`, the street bench's UI)
/// call this and nothing else, so a capture draws what play draws.
///
/// On: a player who never set the interface gets the minimal HUD (`PLAY_HUD_VISIBILITY`: no
/// radar, no health bar), and the clock and street line sit on the derived 4.5:1 halo. Off: as
/// main, the player's visibility setting (default "full", with the radar) and the old halo.
pub fn apply_play_hud(ui: &mut eo_ui::Ui, play_hud: bool) {
    if play_hud && ui.settings.player.is_default_except_hdr() {
        ui.settings.player.hud_visibility = eo_ui::settings::PLAY_HUD_VISIBILITY.into();
    }
    ui.text_halo = play_hud;
}

/// Resolve the live override only when the scoped settings revision changes.
pub(crate) fn hud_setting(field: &str, launched: bool) -> bool {
    hud_number(field, f64::from(u8::from(launched))) >= 0.5
}

pub(crate) fn hud_number(field: &str, launched: f64) -> f64 {
    let Ok(mut settings) = crate::scoped_settings::store() else { return launched };
    settings.set_drawn("ui/hud");
    let here = crate::scoped_settings::in_city(&settings);
    settings.resolve_number(field, &here, launched).unwrap_or(launched)
}

/// (`--tap-script N`, a test tool of the play window, not a look) N scripted Jump taps fed
/// through the window's own key handler (play/tap_script.rs), then the counters are written
/// and the window closes.
pub const TAP_SCRIPT: &str = "--tap-script";

/// The game lane's switches as one run reads them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GameSwitches {
    /// (`--latch-taps`) GA1.
    pub latch_taps: bool,
    /// (`--play-hud`) GA3.
    pub play_hud: bool,
    pub context_hud: bool,
    /// (`--jump-assist`) GA2 F4.
    pub jump_assist: bool,
    /// (`--tap-script N`) the scripted taps of the play window; 0: none.
    pub tap_script: u32,
    pub vehicle_materials: bool,
    pub vehicle_workshop: bool,
    pub workshop_instruments: bool,
    pub workshop_cockpit: bool,
    pub finishes: eo_agents::automotive::Bindings,
    pub vehicle_paint: Option<eo_agents::automotive::PaintChoice>,
}

impl GameSwitches {
    /// Takes `flag` if it is a game-lane switch: `Ok(Some(n))` with the number of following
    /// arguments it used (0 or 1), `Ok(None)` if it is not one of the lane's.
    pub fn take(&mut self, flag: &str, next: Option<&str>) -> Result<Option<usize>> {
        if flag == "--vehicle-instance" || flag == "--vehicle-paint" {
            let value = next.ok_or_else(|| anyhow!("{flag} needs a value"))?;
            if flag == "--vehicle-paint" {
                self.vehicle_paint = Some(eo_agents::automotive::PaintChoice::parse(value)?);
            } else {
                self.finishes.assign(value)?;
            }
            self.vehicle_materials = true;
            return Ok(Some(1));
        }
        if flag == TAP_SCRIPT {
            let v = next.ok_or_else(|| anyhow!("{TAP_SCRIPT} needs a number of taps"))?;
            self.tap_script = v.parse().map_err(|e| anyhow!("{TAP_SCRIPT} {v}: {e}"))?;
            return Ok(Some(1));
        }
        let Some(body) = flag.strip_prefix("--") else { return Ok(None) };
        let (name, on) = match body.strip_prefix("no-") {
            Some(n) => (n, false),
            None => (body, true),
        };
        let slot = match name {
            "latch-taps" => &mut self.latch_taps,
            "play-hud" => &mut self.play_hud,
            "context-hud" => &mut self.context_hud,
            "jump-assist" => &mut self.jump_assist,
            "vehicle-materials" => &mut self.vehicle_materials,
            "vehicle-workshop" => &mut self.vehicle_workshop,
            "workshop-instruments" => &mut self.workshop_instruments,
            "workshop-cockpit" => &mut self.workshop_cockpit,
            _ => return Ok(None),
        };
        *slot = on;
        Ok(Some(0))
    }

    /// Whether the registered switch `name` is on.
    pub fn get(&self, name: &str) -> Option<bool> {
        match name {
            "latch-taps" => Some(self.latch_taps),
            "play-hud" => Some(self.play_hud),
            "context-hud" => Some(self.context_hud),
            "jump-assist" => Some(self.jump_assist),
            "vehicle-materials" => Some(self.vehicle_materials),
            "vehicle-workshop" => Some(self.vehicle_workshop),
            "workshop-instruments" => Some(self.workshop_instruments),
            "workshop-cockpit" => Some(self.workshop_cockpit),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    /// Every registered switch is taken, `--NAME` on and `--no-NAME` off, the last winning;
    /// `get` answers for every row and for nothing else.
    #[test]
    fn every_registered_switch_is_taken_and_read() {
        for s in SWITCHES {
            let mut g = GameSwitches::default();
            assert_eq!(g.get(s.name), Some(false), "{} off unless given", s.name);
            assert_eq!(g.take(&format!("--{}", s.name), None).unwrap(), Some(0));
            assert_eq!(g.get(s.name), Some(true), "--{}", s.name);
            assert_eq!(g.take(&format!("--no-{}", s.name), Some("--play")).unwrap(), Some(0));
            assert_eq!(g.get(s.name), Some(false), "--no-{}", s.name);
            assert!(!s.counters.is_empty(), "{} names the counter that shows it ran", s.name);
        }
        let mut g = GameSwitches::default();
        assert_eq!(g.take("--play", None).unwrap(), None);
        assert_eq!(g.take("--no-shadows", None).unwrap(), None);
        assert_eq!(g.get("shadows"), None);
        assert_eq!(g.take(TAP_SCRIPT, Some("24")).unwrap(), Some(1));
        assert_eq!(g.tap_script, 24);
        assert!(g.take(TAP_SCRIPT, None).is_err());
    }

    /// The three parsers take every registered switch into `Args::game`, with one answer: the
    /// same line gives the same `GameSwitches` in each.
    #[test]
    fn the_three_parsers_give_one_answer() {
        for s in SWITCHES {
            for v in [vec!["--NAME"], vec!["--no-NAME", "--NAME"], vec!["--NAME", "--no-NAME"]] {
                let tail: Vec<String> = v.iter().map(|f| f.replace("NAME", s.name)).collect();
                let want = tail.last().is_some_and(|f| !f.starts_with("--no-"));
                let with = |head: &[&str]| {
                    let mut l = line(head);
                    l.extend(tail.iter().cloned());
                    l
                };
                let main = crate::parse_args_from(&with(&[])).unwrap().game;
                let play = crate::play::parse_game(&with(&["--play"])).unwrap();
                let ui = crate::ui::parse_game(&with(&["--ui"])).unwrap();
                assert_eq!(main.get(s.name), Some(want), "main {tail:?}");
                assert_eq!(play, main, "play {tail:?}");
                assert_eq!(ui, main, "ui {tail:?}");
            }
        }
    }
}
