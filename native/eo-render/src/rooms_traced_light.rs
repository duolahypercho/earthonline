//! `--rooms-by-traced-light` (off; lab toggle `rooms_by_traced_light`, a sum of bits): a room's
//! light is what the rays bring into it.
//!
//! An interior volume has a fixed light (`ambient_floor`) that stood in for bounced light when
//! none reached a room. The traced light carries every later bounce now (`--lumen-hit-cache`
//! with `--bounce-by-ray`), and the fixed one was still added on top of it at each hit, the same
//! from all sides, more under a ceiling: a home's walls got several hundred lux from nowhere,
//! brighter towards the top, and no lamp or shadow could show against it.
//!
//! 1: a gathering ray's hit in a volume takes no fixed light. 2: nor does its light grow by
//! 1.45 on its way to a face in a volume (`--house-cycles-pbr`). 4: a mirror ray's hit there
//! takes no fixed light either; where the gather has no cell it asks the world's probes, from
//! 2 cm before the face. 8: a mirror ray that leaves a room through an opening finds the sky
//! and the city, as a gathering ray does, not a fixed dim value.
//!
//! The bits hold in every interior volume and nowhere else: a hit or a face outside them reads
//! the light it did. The drawn faces' own fixed light (what shows where no ray was traced), and
//! that of people, props and panes, stays.

pub const SWITCHES: [&str; 2] = ["--rooms-by-traced-light", "--no-rooms-by-traced-light"];
const TOGGLE: &str = "rooms_by_traced_light";
const ALL: u32 = 15;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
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
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Whether the shaders hold it: asked for, or a lab that may turn it on.
fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// The bits in force this frame. The card reads them from `RtWaterParams::lamps[2]`.
pub fn bits() -> u32 {
    if !built() {
        return 0;
    }
    crate::lab::toggle_u32(TOGGLE, if asked() { ALL } else { 0 }) & ALL
}

fn swap(s: &mut String, at: &str, to: &str) {
    assert_eq!(s.matches(at).count(), 1, "--rooms-by-traced-light: missing or ambiguous `{at}`");
    *s = s.replacen(at, to, 1);
}

/// What the scene's text calls. `RT_PASS_GI` parts the gathering passes from the mirrors.
const BITS: &str = "
// (`--rooms-by-traced-light`; rooms_traced_light.rs)
fn rtl_on(bit: u32) -> bool { return (u32(rt_water.lamps.z + .5) & bit) != 0u; }
fn rtl_fixed() -> f32 { return select(1., 0., rtl_on(select(4u, 1u, RT_PASS_GI))); }
";

const FIXED: &str = "        e = e * (1.0 - sky_cut) + iv_rt.ambient * (0.65 + 0.35 * max(-h.n.y, 0.0)) * sky_cut;\n";
const FIXED_ENCLOSED: &str = "        let fill = iv_rt.ambient * mix(0.90, 1.08, h.n.y * 0.5 + 0.5);\n";
const GAIN: &str = "            l = l * mix(1.0, 1.45, hc_in_iv);\n";
const MISS: &str = "    if (iv_m.seal_sky > 0.5) {\n";
const MISS_EDGE: &str = "    if (iv_m.seal_sky > 0.05) {\n";
const MISS_WALL: &str = "            if (iv_tr.seal_sky > 0.5 && n.y < 0.70) {\n";

/// A tracing pass and its scene (rt_scene.rs `module_source`).
pub(crate) fn module(pass: &mut String, scene: &mut String) {
    if !built() || !scene.contains("fn rt_iv_eval(") {
        return;
    }
    // Written so that a cleared bit gives the light of the text without the switch, bit for bit.
    if scene.contains(FIXED) {
        swap(scene, FIXED, &FIXED.replace(" * sky_cut;\n", " * sky_cut * rtl_fixed();\n"));
    } else {
        swap(scene, FIXED_ENCLOSED, &FIXED_ENCLOSED.replace(";\n", " * rtl_fixed();\n"));
    }
    // The world's probes light their hits as a mirror does (`RT_PASS_GI` false), and gather.
    let probes = pass.contains("fn rc_trace(");
    scene.push_str(&if probes { BITS.replace("select(4u, 1u, RT_PASS_GI)", "1u") } else { BITS.to_owned() });
    if pass.contains(GAIN) {
        swap(pass, GAIN, "            l = l * mix(1.0, select(1.45, 1.0, rtl_on(2u)), hc_in_iv);\n");
    }
    for (at, to) in [
        (MISS, "    if (iv_m.seal_sky > 0.5 && !rtl_on(8u)) {\n"),
        (MISS_EDGE, "    if (iv_m.seal_sky > 0.05 && !rtl_on(8u)) {\n"),
        (MISS_WALL, "            if (iv_tr.seal_sky > 0.5 && n.y < 0.70 && !rtl_on(8u)) {\n"),
    ] {
        if pass.contains(at) {
            swap(pass, at, to);
        }
    }
}

/// (`--one-light-cache`) What a mirror ray's hit in a volume asks where the gather has no cell:
/// text after rt_reflect.rs `reads_cells`' own, or nothing.
pub(crate) fn no_cell() -> &'static str {
    let f = crate::look::shader_features();
    if !(built() && f.interior_volumes_active()) {
        return "";
    }
    "    if ((br_bits() & 4u) != 0u && rtl_on(4u) && rt_iv_eval(o + h.t * d + h.n * 0.02).seal_sky > 0.5) {
        bounce = rc_sample_irradiance(o + h.t * d + h.n * 0.02, h.n, -d);
    }
"
}

#[cfg(test)]
mod tests;
