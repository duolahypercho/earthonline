//! `--probe-class-turns` (off by default; lab toggle `probe_class_turns`): a screen probe's
//! direction class turns with the frame, so a pixel's history holds all four classes.
//!
//! A probe's class was its tile's parity for ever (jitter.rs `lp_class`): whatever made the four
//! classes differ stayed on the same pixels, a pattern of 32 px on a wall. The toggle's values:
//! 0 off; 1 `(parity + frame) & 3`; 2 `(parity + frame / 4) & 3`, which is what the switch gives.
//! In the processor's model (pad/turns_model.py) value 1 resonates with `--probe-even-classes`'
//! one point a frame: each tile's points of one class are every fourth point again, and a wall
//! with a window carried 2.8 times the pattern. Value 2 did not, and its frame-to-frame change is
//! today's.
//!
//! The trace, the filter, the integral and the cull all take the class from `lp_class`. The path
//! is built with the switch or in a lab, only where the directions move (jitter.rs); without
//! either, every text is as it was.
pub const SWITCHES: [&str; 2] = ["--probe-class-turns", "--no-probe-class-turns"];
const TOGGLE: &str = "probe_class_turns";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        crate::facade::last_switch(&args, "--probe-class-turns", "--no-probe-class-turns")
    })
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch as `on` inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

fn build() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// What the frame adds to the point's second coordinate (rt_gi.rs): four times the value, a whole
/// number above even_classes.rs's 2, which the point's `fract` drops exactly.
pub(crate) fn code() -> f32 {
    if !build() {
        return 0.0;
    }
    4.0 * crate::lab::toggle_u32(TOGGLE, if asked() { 2 } else { 0 }).min(2) as f32
}

const PARITY: &str = "    return (tile.x & 1u) | ((tile.y & 1u) << 1u);\n";
const TURNED: &str = "    return (((tile.x & 1u) | ((tile.y & 1u) << 1u)) + lp_turn()) & 3u;\n";
const TURN: &str = "
// (`--probe-class-turns`; class_turns.rs)
fn lp_turn() -> u32 {
    let mode = u32(rt.jitter.y) >> 2u;
    if (mode == 0u) { return 0u; }
    let frame = u32(rt.cam.w);
    return select(frame >> 2u, frame, mode == 1u) & 3u;
}
";

/// The composed probe source, after the moving directions. Unchanged without the switch and a
/// lab, and where the directions do not move (there are no classes).
pub(crate) fn specialize(mut s: String) -> String {
    if !build() || !s.contains(PARITY) {
        return s;
    }
    crate::rt_waves::swap(&mut s, PARITY, TURNED);
    s.push_str(TURN);
    s
}

#[cfg(test)]
#[path = "class_turns_tests.rs"]
mod tests;
