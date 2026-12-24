//! `--one-joint-pattern` (off by default; lab toggle `one_joint_pattern`, with the switch): a
//! street's walk that has a kerb coordinate draws no world-aligned grooves (cc0.wgsl
//! `cc0_promenade_scoring`: a 1.6 m grid on the map's north, which crosses the slabs' own joints).
//! Its wear and grit stay.
//!
//! The call took "the gradient of the kerb coordinate is under 0.3" for "there is no coordinate".
//! The coordinate is distance / 6.35 m clamped at 1 (street.rs), so a wide walk past 6.35 m has
//! one and no gradient. A surface without a coordinate is `in.aux.y < 0.0`: it keeps the grid.
use std::sync::atomic::{AtomicU8, Ordering};

pub const SWITCHES: [&str; 2] = ["--one-joint-pattern", "--no-one-joint-pattern"];

/// The bit of the frame's CC0 switches (cc0.rs `RUN_*`; 12 is the hex skip's).
pub const RUN_ONE_JOINT: u32 = 1 << 13;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// 0: not read yet, 1: off, 2: on.
static ASKED: AtomicU8 = AtomicU8::new(0);

/// Whether the switch is on the command line: the shaders then hold the path.
pub fn asked() -> bool {
    match ASKED.load(Ordering::Relaxed) {
        0 => {
            let args: Vec<String> = std::env::args().collect();
            let on = crate::facade::last_switch(&args, "--one-joint-pattern", "--no-one-joint-pattern");
            ASKED.store(1 + u8::from(on), Ordering::Relaxed);
            on
        }
        v => v == 2,
    }
}

/// Overrides the command line, for tests (`None`: read it again).
#[cfg(test)]
pub(crate) fn set(on: Option<bool>) {
    ASKED.store(on.map_or(0, |on| 1 + u8::from(on)), Ordering::Relaxed);
}

/// The frame's bit.
pub(crate) fn run_bit() -> u32 {
    if asked() && crate::lab::toggle_bool("one_joint_pattern", true) { RUN_ONE_JOINT } else { 0 }
}

const CALL: &str = "cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);";

/// The two calls of draw.wgsl made for a walk that has a kerb coordinate, by the line above them.
const WALKS: [&str; 2] = [
    "if (SF_AAA_DETAIL && length(g) < 0.3 && cc0_p_plaza.w < 0.05) {\n                ",
    "if (SF_AAA_DETAIL && cls == SC_RAMP && in.aux.y >= 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {\n        ",
];

/// What `cc0_promenade_scoring` draws besides its squares: the wear and the grit.
const FINISH: &str = "
// (`--one-joint-pattern`; one_joint.rs)
const CC0_RUN_ONE_JOINT: u32 = 8192u;
fn cc0_walk_finish(s: ptr<function, Surface>, world: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    if (cc0_on(CC0_RUN_WALK_SCORING)) { return; }
    let fw_min = min(abs(dpx.x) + abs(dpy.x), abs(dpx.z) + abs(dpy.z));
    let wear = st_noise(world.xz / 3.4 + vec2<f32>(1.9, 6.4)) * 0.55 + st_noise(world.xz / 0.95 + vec2<f32>(8.3, 2.7)) * 0.45;
    (*s).albedo = (*s).albedo * (0.88 + 0.24 * wear);
    (*s).rough = clamp((*s).rough + (0.5 - wear) * 0.14, 0.58, 0.98);
    let grit_fade = 1.0 - smoothstep(0.010, 0.055, fw_min);
    if (grit_fade > 0.01) {
        let g_fine = st_noise(world.xz * 22.0);
        let g_med = st_noise(world.xz * 6.5);
        (*s).albedo = (*s).albedo * (1.0 + ((g_fine - 0.5) * 0.13 + (g_med - 0.5) * 0.09) * grit_fade);
    }
}
";

/// The city's draw source (look.rs, from draw.wgsl) with the switch; without it, as it was.
pub(crate) fn source(src: String) -> String {
    if !asked() {
        return src;
    }
    let mut src = src;
    for above in WALKS {
        let was = format!("{above}{CALL}");
        assert_eq!(src.matches(&was).count(), 1, "draw.wgsl calls the walk's scoring another way");
        let now = format!("{above}if (cc0_on(CC0_RUN_ONE_JOINT)) {{ cc0_walk_finish(&s, in.world, dpx, dpy); }} else {{ {CALL} }}");
        src = src.replacen(&was, &now, 1);
    }
    src + FINISH
}

#[cfg(test)]
mod tests;
