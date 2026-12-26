//! `--probe-even-classes` (off by default; lab toggle `probe_even_classes`, with the switch): the
//! screen probes' four classes (a probe tile's parity, so they repeat every 32 px) agree about a
//! wall. They did not, and the walls of rooms carried pale spots in rows 32 px apart. Two causes:
//!
//! - `lp_integral` summed the light times the cosine and took the sum times 2 pi over the number of
//!   directions above the surface. How many of the 64 cells that is, and their mean cosine, turn
//!   with the class's point in its cell, so under perfectly even light the classes differed (3.6 %
//!   rms on a wall facing x). With the switch the sum is divided by the sum of the cosines and
//!   taken times pi, the open share likewise: exact for even light on any surface.
//! - (`--probe-direction-r2`) a class took every fourth point of the sequence, which moves 0.0195 of
//!   a cell a frame: the 16 frames of the history saw a third of each cell, and a window was hit
//!   more by one class than by another. With the switch every class takes one point a frame, moved
//!   by a fixed shift per class.
//!
//! No ray more. The world probes (`rc_blend_irr`) and the close people's bounce light by ray
//! (people_hero_bounce_light_cells.wgsl) already divide by the sum of the cosines; the card
//! radiosity takes a fixed number of samples and is left as it is. The adaptive probes and the
//! probe rest gather through `lp_integral` and follow. The sum is the gather's whether or not the
//! moving directions are on.
use std::sync::atomic::{AtomicU8, Ordering};

pub const SWITCHES: [&str; 2] = ["--probe-even-classes", "--no-probe-even-classes"];
const TOGGLE: &str = "probe_even_classes";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// 0: not read yet, 1: off, 2: on.
static ASKED: AtomicU8 = AtomicU8::new(0);

/// Whether the switch is on the command line: the shaders then hold the path.
pub fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    match ASKED.load(Ordering::Relaxed) {
        0 => {
            let args: Vec<String> = std::env::args().collect();
            let on = crate::facade::last_switch(&args, "--probe-even-classes", "--no-probe-even-classes");
            ASKED.store(1 + u8::from(on), Ordering::Relaxed);
            on
        }
        v => v == 2,
    }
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

/// What the frame adds to the point's second coordinate (rt_gi.rs): a whole number, which the
/// point's `fract` drops exactly; the shader reads it back as `lp_even`.
pub(crate) fn code() -> f32 {
    if asked() && crate::lab::toggle_bool(TOGGLE, true) { 2.0 } else { 0.0 }
}

const EVEN: &str = "
// (`--probe-even-classes`; even_classes.rs)
fn lp_even() -> bool { return (u32(rt.jitter.y) & 2u) != 0u; }
";

/// `lp_integral` as it is written (integrate.wgsl), and with the moving directions (jitter.rs),
/// which keeps a sum a probe.
const FORMS: [[&str; 3]; 2] = [
    ["    var count = 0u;\n", "            count++;\n", "    let factor = 2. * LK_PI / max(1., f32(count));\n"],
    ["    var count: array<u32, 4>;\n", "            count[j]++;\n", "        let factor = 2. * LK_PI / max(1., f32(count[j]));\n"],
];
const EVENED: [[&str; 3]; 2] = [
    [
        "    var count = 0u;\n    var cosines = 0.;\n",
        "            count++;\n            cosines += saturate(nl);\n",
        "    let factor = select(2. * LK_PI / max(1., f32(count)), LK_PI / max(cosines, 1e-4), lp_even());\n",
    ],
    [
        "    var count: array<u32, 4>;\n    var cosines: array<f32, 4>;\n",
        "            count[j]++;\n            cosines[j] += saturate(nl);\n",
        "        let factor = select(2. * LK_PI / max(1., f32(count[j])), LK_PI / max(cosines[j], 1e-4), lp_even());\n",
    ],
];

/// The R2 point of a class (jitter.rs `lp_offset`), and with a point a frame for every class.
const FOURTH: &str = "        let n = (u32(rt.cam.w) % 1024u) * 4u + cls;\n";
const EACH: &str = "        if (lp_even()) {
            var moved = array<vec2f, 4>(vec2f(0.), vec2f(.5, .25), vec2f(.25, .75), vec2f(.75, .5));
            let at = vec2u(0x80000000u) + vec2u(u32(rt.cam.w) % 1024u) * vec2u(3242174889u, 2447445414u);
            return fract(vec2f(at >> vec2u(8u)) / 16777216. + moved[cls]);
        }
        let n = (u32(rt.cam.w) % 1024u) * 4u + cls;\n";

/// The composed probe source (the trace's or the gather's), after the moving directions.
/// Unchanged without the switch.
pub(crate) fn specialize(mut s: String) -> String {
    if !asked() {
        return s;
    }
    let mut used = false;
    for (was, now) in FORMS.iter().zip(EVENED) {
        if s.contains(was[2]) {
            for (was, now) in was.iter().zip(now) {
                crate::rt_waves::swap(&mut s, was, now);
            }
            used = true;
        }
    }
    if s.contains(FOURTH) {
        crate::rt_waves::swap(&mut s, FOURTH, EACH);
        used = true;
    }
    if used {
        s.push_str(EVEN);
    }
    s
}

#[cfg(test)]
mod tests;
