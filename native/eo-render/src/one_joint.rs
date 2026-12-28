//! `--one-joint-pattern` (off by default; lab toggle `one_joint_pattern`, with the switch): a
//! street's walk draws its own joints and no second grid over them. Two things drew one:
//!
//! - the street pass (street_pbr.wgsl `sp_street`) multiplies the SF sidewalk scan into every
//!   footway: a 4 x 4 grid of joints, 1.2 m, laid on the map's north and, where the hex tiling
//!   (cc0.wgsl `cc0_hex_tap`) turns a cell by 120 or 240 degrees, 30 and 60 degrees off it. The
//!   scan is not read with the switch; `sp_slabs` has laid the walk's slabs before it.
//! - cc0.wgsl `cc0_promenade_scoring`, a 1.6 m grid on the map's north: left out on a walk with a
//!   kerb coordinate, and on a street's footway without one. Its wear and grit stay.
//!
//! The call took "the gradient of the kerb coordinate is under 0.3" for "there is no coordinate".
//! The coordinate is distance / 6.35 m clamped at 1 (street.rs), so a wide walk past 6.35 m has
//! one and no gradient. A surface without a coordinate is `in.aux.y < 0.0`: a plaza, pad or
//! platform keeps the grid.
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
    #[cfg(test)]
    if let Some(on) = TEST.get() {
        return on;
    }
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
    TEST.set(on);
}

/// A test's switch is its own thread's: a build reads it in two places (`source`, `street`), and another
/// test turning it on between them left the street's path in without its constant.
#[cfg(test)]
thread_local!(static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) });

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

/// The call for a footway without a coordinate, by the line above it: left out where it is a
/// street object's footway (`ObjectKind::Street`).
const BARE: &str = "in.aux.y < 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {\n        ";
const BARE_STREET: &str = "cc0_on(CC0_RUN_ONE_JOINT) && cls == SC_FOOTWAY && (objects[in.object].kind & 255u) == 6u";

/// The street pass's read of the sidewalk scan, and the same with the switch.
const SCAN: &str = "let ts = cc0_tap(world.xz * inv_s, dpx.xz * inv_s, dpy.xz * inv_s, ls);";
const SCAN_ONCE: &str = "let ts = cc0_walk_slab(world, rel, kd, dpx, dpy, ls);";

/// The scan's concrete without its joints. The scan is 4.8 m of 4 x 4 slabs of 1.2 m. Each poured
/// slab of the street (the cell `sp_slabs` lays) reads a window of its own size, 0.91 m, inside one
/// of the sixteen, picked by that cell and turned by a half turn or not: the same texels per metre,
/// the joints 0.06 m or more outside the window, and the cell's edges under the street's own joints.
/// The scan's broom lines run along its u, so u is laid across the walk. Far off, the gradients are
/// held to 0.06 m so that the filter does not reach the joints.
/// One read of a cell, without the hex tiling (which would turn the joints back in). A surface
/// with no kerb coordinate has no such cell and reads the scan as before.
const SLAB: &str = "
// (`--one-joint-pattern`; one_joint.rs)
fn cc0_walk_slab(world: vec3<f32>, rel: vec3<f32>, kd: f32, dpx: vec3<f32>, dpy: vec3<f32>, ls: i32) -> Cc0Tap {
    let inv_s = 1.0 / 4.8;
    let g = wx_kerb_grad();
    let gl = length(g);
    let pitch = CC0_SCORING_M;
    if (!cc0_on(CC0_RUN_ONE_JOINT) || gl < 0.3 || pitch <= 0.0 || pitch > 1.0) {
        return cc0_tap(world.xz * inv_s, dpx.xz * inv_s, dpy.xz * inv_s, ls);
    }
    let r = wr_run(world, rel, g, pitch);
    let nrm = g / gl;
    let e_u = vec2<f32>(nrm.y, -nrm.x);
    let cell = floor(vec2<f32>(r.along, kd) / pitch) + vec2<f32>(r.k, 0.0);
    let pick = u32(st_hash(cell + vec2<f32>(19.3, 7.9)) * 16.0) & 15u;
    // a half turn or none: u (the broom lines) stays across the walk
    let turn = select(-1.0, 1.0, st_hash(cell + vec2<f32>(5.7, 33.1)) < 0.5);
    let nudge = (vec2<f32>(st_hash(cell + vec2<f32>(61.9, 2.3)), st_hash(cell + vec2<f32>(3.1, 77.7))) - 0.5) * 0.16;
    // the slab's own frame in metres from its middle (along grows against e_u)
    let l = vec2<f32>(0.5 - fract(r.along / pitch), fract(kd / pitch) - 0.5) * pitch;
    let cu = vec2<f32>(0.0, turn);
    let cv = vec2<f32>(-cu.y, cu.x);
    let middle = (vec2<f32>(f32(pick & 3u), f32(pick >> 2u)) + 0.5) * 0.25;
    let uv = middle + (cu * l.x + cv * l.y + nudge) * inv_s;
    let lx = vec2<f32>(dot(dpx.xz, e_u), dot(dpx.xz, nrm));
    let ly = vec2<f32>(dot(dpy.xz, e_u), dot(dpy.xz, nrm));
    let gx = (cu * lx.x + cv * lx.y) * inv_s;
    let gy = (cu * ly.x + cv * ly.y) * inv_s;
    let most = 0.06 * inv_s;
    var t = cc0_chart(uv, gx * min(1.0, most / max(length(gx), 1e-9)), gy * min(1.0, most / max(length(gy), 1e-9)), ls, Cc0View());
    // the normal back on the map: sp_street leans by (n.x, -n.y)
    let d = vec2<f32>(t.n.x, -t.n.y);
    let lean = e_u * dot(cu, d) + nrm * dot(cv, d);
    t.n = vec2<f32>(lean.x, -lean.y);
    return t;
}
";

/// The street pass's source (look.rs, street_pbr.wgsl) with the switch; without it, as it was.
/// Its bit's constant comes with `source`.
pub(crate) fn street(src: &str) -> std::borrow::Cow<'_, str> {
    if !asked() {
        return src.into();
    }
    assert_eq!(src.matches(SCAN).count(), 1, "street_pbr.wgsl reads the sidewalk scan another way");
    (src.replacen(SCAN, SCAN_ONCE, 1) + SLAB).into()
}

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
    let was = format!("{BARE}{CALL}");
    assert_eq!(src.matches(&was).count(), 1, "draw.wgsl calls a bare walk's scoring another way");
    let now = format!("{BARE}if ({BARE_STREET}) {{ cc0_walk_finish(&s, in.world, dpx, dpy); }} else {{ {CALL} }}");
    src = src.replacen(&was, &now, 1);
    src + FINISH
}

#[cfg(test)]
mod tests;
