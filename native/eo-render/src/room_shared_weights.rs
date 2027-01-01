//! `--room-shared-weights` (off; lab toggle `room_shared_weights`): in rooms the gather weighs a
//! shared probe cell the way it was shared.
//!
//! With `--probe-spatial-filter` a cell of a probe's map becomes the mean of that cell in the 3 x 3
//! probes round it, each weighted by the cosine of the way it traced: every one of the four classes
//! has a quarter of the share. The gather then took that mean times the cosine of the probe's OWN
//! way. A cell is a fifth of a steradian: where the light comes in low along a wall, the four ways
//! through one cell differ by more than their mean, one of them may lie under the surface, and the
//! cell of that probe was left out. So the classes, which the sharing had made equal, came apart
//! again: a wall beside a window carried pale spots in rows 32 px apart, still ones, since the
//! history holds the same mean for each place.
//!
//! With the switch a receiver in an interior volume weighs each cell by the mean cosine of the four
//! classes' ways: the shared mean times that is the mean of the four probes' own integrals. And the
//! filter fills the cells a probe did not trace itself (they lie under its surface) from the
//! neighbours that did; a cell nobody traced says so, and is left out of light and weight alike.
//!
//! In a model of a dining room's side wall (a window 5 to 9 m off, 160 frames; tools of the house
//! session) the error at 3 to 30 px falls from 3.3 to 1.8 %, all of it from 5.1 to 3.6 %. The wall
//! across from the window stays as it was (1.15 and 1.12 %). No ray more, no pass more. Unchanged:
//! every surface outside the volumes, thin cloth (its two faces read one probe), and a receiver that
//! refuses its probes. Needs the moving directions, `--probe-even-classes` and the 3 x 3 sharing.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-shared-weights", "--no-room-shared-weights"];
const TOGGLE: &str = "room_shared_weights";
/// Its place in the frame's point (rt_gi.rs `jitter`, y), above class_turns.rs's two bits.
const BIT: u32 = 16;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1])
}

fn wanted() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

fn built() -> bool {
    let f = crate::look::shader_features();
    wanted() && f.rt_gi && !f.path_trace && f.interior_volumes_active() && crate::even_classes::asked() && crate::rt_gi::lumen::probe_filter::build()
}

/// Whether the rooms are weighed so this frame.
pub fn on() -> bool {
    code() != 0.
}

fn code() -> f32 {
    for_filter(crate::rt_gi::lumen::probe_filter::startup_code())
}

fn enabled_for(filter: f32) -> bool {
    filter == 2. && built() && crate::lab::toggle_bool(TOGGLE, asked()) && crate::even_classes::code() > 0.
}

/// What the frame adds to the point's second coordinate: a whole number, which its `fract` drops.
pub(crate) fn for_filter(filter: f32) -> f32 {
    if enabled_for(filter) { BIT as f32 } else { 0. }
}

const TURN: &str = "    let mode = u32(rt.jitter.y) >> 2u;\n";
const RECEIVER: &str = "fn lp_receiver(pixel: vec2i, hp: vec2i, c: vec3f, n: vec3f, depth: f32) -> bool {\n";
/// Of `lp_integral` with the moving directions (lumen/jitter.rs), and one of even_classes.rs's lines in it.
const INTEGRAL: &str = "fn lp_integral(";
const CELL: &str = "        let coord = vec2u(i % 8u, i / 8u);\n";
const COSINE: &str = "            let nl = dot(d, n);\n";
const READ: &str = " * stencil.weights[j];\n";
const EVEN: &str = "            cosines[j] += saturate(nl);\n";
const CLOTH: &str = "fn tl_ratio(";

const HELPERS: &str = "
// (`--room-shared-weights`; room_shared_weights.rs) `c`: from the eye
fn rsw_room(c: vec3f) -> bool {
    return (u32(rt.jitter.y) & RSW_BITu) != 0u && rt.jitter.w > 0. && rt_iv_eval(c + rt.cam.xyz).seal_sky > .05;
}
";

/// The composed probe source, the trace's or the gather's, after every other edit of it.
pub(crate) fn specialize(mut s: String) -> String {
    if !built() {
        return s;
    }
    if s.contains(TURN) {
        swap(&mut s, TURN, "    let mode = (u32(rt.jitter.y) >> 2u) & 3u;\n");
    }
    if s.contains(RECEIVER) && s.contains(EVEN) {
        let cloth = if s.contains(CLOTH) { " && !(tl_ratio(pixel) > 0.)" } else { "" };
        swap(&mut s, RECEIVER, &format!("{RECEIVER}    rsw = rsw_room(c){cloth};\n"));
        let from = s.find(INTEGRAL).expect("the integral");
        let end = from + s[from..].find("\n}").expect("its end") + 2;
        let mut integral = s[from..end].to_owned();
        swap(&mut integral, CELL, &format!("{CELL}        var every = 0.;
        if (rsw) {{
            for (var k = 0u; k < 4u; k++) {{ every += .25 * saturate(dot(lp_directions[k * 64u + i], n)); }}
            if (!(every > 0.)) {{ continue; }}
        }}
"));
        swap(&mut integral, COSINE, "            let nl = select(dot(d, n), every, rsw);\n");
        // (alpha under 0: no probe has traced the cell)
        swap(&mut integral, READ, &format!("{READ}            if (rsw && incident.a < 0.) {{ continue; }}\n"));
        s.replace_range(from..end, &integral);
        s.push_str("\nvar<private> rsw: bool;\n");
    }
    s.push_str(&HELPERS.replace("RSW_BIT", &BIT.to_string()));
    s
}

const SKIPPED: &str = "    if (!(centre.w > 0.) || own.a <= LPF_UNTRACED + 1.) {\n";
const REACH: &str = "    let reach = select(1e9, -own.a, own.a < 0.);\n";
const MINE: &str = " * select(1., LPF_BINOMIAL[0], mode == 2u);\n    var sum = ";
const MEAN: &str = "    if (total > 1e-3) { out = sum / total; }\n";

/// The filter (lumen/probe_filter.wgsl) on the probe trace's source `trace`.
pub(crate) fn filter(mut s: String, trace: &str) -> String {
    if !trace.contains("fn rsw_room(") {
        return s;
    }
    swap(&mut s, SKIPPED, "    let untraced = own.a <= LPF_UNTRACED + 1.;
    let fill = untraced && mode == 2u && centre.w > 0. && rsw_room(centre.xyz);
    if (!(centre.w > 0.) || (untraced && !fill)) {\n");
    swap(&mut s, REACH, "    let reach = select(1e9, -own.a, own.a < 0. && !untraced);\n");
    swap(&mut s, MINE, " * select(1., LPF_BINOMIAL[0], mode == 2u) * select(1., 0., untraced);\n    var sum = ");
    swap(&mut s, MEAN, &format!("{MEAN}    else if (fill) {{ out = vec4f(0., 0., 0., -1.); }}\n"));
    s
}

#[cfg(test)]
mod tests;
