//! `--sealed-rooms`: surfaces wholly inside a room that seals the sun and the sky take a shader
//! that does not ask about either.
//!
//! An interior volume (`interior_volumes.rs`) states that it seals outdoor sun and sky. Where the
//! frame's volumes give an object's whole box a seal of at least 0.999, `look_light` takes the
//! same branches for every one of its fragments: no sun, no sky reflection or ambient volume,
//! no traced reflection on a pane. The second shader has those answers written in, so it computes
//! what the first one computes.
//!
//! The proof is by the CPU, over the object's box, against the records the GPU is given this frame.
//! Any doubt keeps the usual shader. A volume that changes, moves or is taken away is seen in the
//! next frame's records; an open door in the world changes nothing until it changes a volume,
//! because the shader itself reads only the volumes.
use crate::interior_volumes::{
    IV_PORTAL_BACK, IV_PORTAL_FRONT, IV_PORTAL_LEFT, IV_PORTAL_RIGHT, IV_PORTAL_TRANSLUCENT_ROOF, IV_SEAL_SKY, IV_SEAL_SUN, InteriorVolume,
};
use std::sync::OnceLock;

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--sealed-rooms", "--no-sealed-rooms"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `sealed_rooms` in a running engine.
pub(crate) fn wanted() -> bool {
    crate::lab::toggle_bool("sealed_rooms", on())
}

/// Roof-and-sides records state their open sides explicitly (`interior_volumes.rs` `IV_ROOF_SIDES`).
const ROOF_SIDES: u32 = 1 << 5;
const SIDES: u32 = IV_PORTAL_FRONT | IV_PORTAL_BACK | IV_PORTAL_LEFT | IV_PORTAL_RIGHT;
/// The box is grown by this much before the test: a fragment's position is interpolated.
const BOX_PAD_M: f32 = 0.01;
/// The widest skin outside a volume's walls that has any weight (`iv_eval` `wall_pad`).
const SKIN_M: f32 = 0.35;
/// What the box's seal has to reach. The shader's branches ask for 0.999.
const SEALED: f32 = 0.9995;

/// GLSL's smoothstep, `e0 < e1`.
fn rise(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fall(e0: f32, e1: f32, x: f32) -> f32 {
    1.0 - rise(e0, e1, x)
}

/// A world box in a volume's own metres: (low, high) across, up and back.
struct Local {
    x: [f32; 2],
    y: [f32; 2],
    z: [f32; 2],
}

fn local(v: &InteriorVolume, min: [f32; 3], max: [f32; 3]) -> Local {
    let mut out = Local { x: [f32::INFINITY, f32::NEG_INFINITY], y: [min[1], max[1]], z: [f32::INFINITY, f32::NEG_INFINITY] };
    // (the map is affine across the ground, so the extremes are at the corners)
    for corner in [[min[0], min[2]], [max[0], min[2]], [min[0], max[2]], [max[0], max[2]]] {
        let [x, z] = v.world_to_local(corner);
        out.x = [out.x[0].min(x), out.x[1].max(x)];
        out.z = [out.z[0].min(z), out.z[1].max(z)];
    }
    out
}

/// The (sun, sky) shares a volume seals at full weight.
fn shares(v: &InteriorVolume) -> (f32, f32) {
    let sides = v.portal_rect[2].max(0.0).round() as u32;
    if sides & IV_PORTAL_TRANSLUCENT_ROOF != 0 {
        return (v.portal_rect[1].clamp(0.0, 1.0), v.portal_rect[0].clamp(0.0, 1.0));
    }
    let has = |bit| if v.flags() & bit != 0 { 1.0 } else { 0.0 };
    (has(IV_SEAL_SUN), has(IV_SEAL_SKY))
}

/// A bound under the volume's weight (`iv_box_weight`) everywhere in the box. Each factor of the
/// weight rises or falls with one local axis, so its least value is at one end of the box.
fn least_weight(v: &InteriorVolume, b: &Local, enclosed: bool) -> f32 {
    let [floor, ceil, _, fade] = v.y_bounds_flags;
    let fade = fade.max(0.05);
    let [w, d] = [v.origin_extent[2], v.origin_extent[3]];
    if !(w > 0.0 && d > 0.0) {
        return 0.0;
    }
    let sides = v.portal_rect[2].max(0.0).round() as u32;
    let both = v.flags() & (IV_SEAL_SUN | IV_SEAL_SKY) == (IV_SEAL_SUN | IV_SEAL_SKY);
    let closed = sides == 0 && both;
    let explicit_roof = sides & ROOF_SIDES != 0;
    let doorway = enclosed && (explicit_roof || (sides & SIDES != 0 && both));
    // the distances from the four walls, inward
    let [left, right, front, back] = [b.x[0], w - b.x[1], b.z[0], d - b.z[1]];
    let base = if closed {
        let top = if enclosed { ceil } else { ceil - 0.04 };
        rise(floor - fade, floor - 0.02, b.y[0])
            * fall(top, ceil + 0.10, b.y[1])
            * [left, right, front, back].map(|s| rise(-SKIN_M, 0.0, s)).iter().product::<f32>()
    } else if doorway {
        let edge = fade.min(w.min(d) * 0.25);
        let side = |open: u32, s: f32| if sides & open != 0 { rise(0.0, edge, s) } else { rise(-0.05, 0.0, s) };
        rise(floor - fade, floor - 0.02, b.y[0])
            * fall(ceil, ceil + 0.05, b.y[1])
            * side(IV_PORTAL_LEFT, left)
            * side(IV_PORTAL_RIGHT, right)
            * side(IV_PORTAL_FRONT, front)
            * side(IV_PORTAL_BACK, back)
    } else {
        let edge = fade.min(w.min(d) * 0.25);
        rise(floor - fade, floor - 0.02, b.y[0])
            * fall(ceil - (fade * 0.5).min(0.14), ceil + 0.05, b.y[1])
            * [left, right, front, back].map(|s| rise(0.0, edge, s)).iter().product::<f32>()
    };
    let open = sides & SIDES;
    if base <= 1e-4 {
        return 0.0;
    }
    if open == 0 || explicit_roof {
        return base;
    }
    // how far in the daylight from the open sides reaches; a door's reach is the longest
    let reach = v.portal_rect[3].max(0.5);
    let mut depth = 1.0;
    for (bit, distance, far) in [
        (IV_PORTAL_FRONT, front, reach),
        (IV_PORTAL_BACK, back, reach),
        (IV_PORTAL_LEFT, left, reach * 0.72),
        (IV_PORTAL_RIGHT, right, reach * 0.72),
    ] {
        if open & bit != 0 {
            depth *= rise(0.12, far.max(0.25), distance);
        }
    }
    base * (0.35 + 0.65 * depth)
}

/// Whether the volume can have any weight in the box.
fn may_reach(v: &InteriorVolume, b: &Local) -> bool {
    let [floor, ceil, _, fade] = v.y_bounds_flags;
    let [w, d] = [v.origin_extent[2], v.origin_extent[3]];
    let meets = |r: [f32; 2], lo: f32, hi: f32| r[1] >= lo && r[0] <= hi;
    w > 0.0 && d > 0.0 && meets(b.y, floor - fade.max(0.05), ceil + 0.10) && meets(b.x, -SKIN_M, w + SKIN_M) && meets(b.z, -SKIN_M, d + SKIN_M)
}

/// Whether `iv_eval` over `volumes` (the frame's records, in their order) seals sun and sky by at
/// least 0.999 at every point of the box. `enclosed`: the shaders were built with
/// `--enclosed-light`. `false` whenever that is not sure.
pub(crate) fn sealed(volumes: &[InteriorVolume], enclosed: bool, min: [f32; 3], max: [f32; 3]) -> bool {
    if !(0..3).all(|a| min[a].is_finite() && max[a].is_finite() && min[a] <= max[a]) {
        return false;
    }
    let (min, max) = (min.map(|x| x - BOX_PAD_M), max.map(|x| x + BOX_PAD_M));
    for v in volumes {
        let b = local(v, min, max);
        if ![b.x, b.z].iter().flatten().all(|x| x.is_finite()) {
            return false;
        }
        let (sun, sky) = shares(v);
        if least_weight(v, &b, enclosed) * sun.min(sky) >= SEALED {
            return true;
        }
        // An earlier volume that can reach the box and does not seal fully could be the one
        // `iv_eval` takes.
        if (sun < 1.0 || sky < 1.0) && may_reach(v, &b) {
            return false;
        }
    }
    false
}

/// `src` (the glass's or the city's composed shader) for surfaces that are sealed: each line is
/// an expression with the value it has at every such fragment (`seal_sun`, `seal_sky` >= 0.999
/// and no deck's own sky). `None` where the text does not have each of them exactly once; the
/// key's one is there with `--one-brdf` alone.
pub(crate) fn source(src: &str) -> Option<String> {
    let mut out = src.to_string();
    for (from, to, always) in [
        // no sun ...
        ("let iv_sun_open = iv_eff_seal_sun < 0.999;", "let iv_sun_open = false;", true),
        // ... so the key stays at its first value, zero
        ("if (any(key > vec3<f32>(0.0))) {", "if (iv_sun_open && any(key > vec3<f32>(0.0))) {", false),
        // no sky probe, probe grid, ambient volume or sky reflection
        ("let iv_sky_open = iv.seal_sky < 0.999;", "let iv_sky_open = false;", true),
        // sealed above 0.05 already: no traced reflection on a pane
        ("var lk_blend_rt_skip = false;", "var lk_blend_rt_skip = true;", true),
    ] {
        match out.matches(from).count() {
            1 => {}
            0 if !always => continue,
            _ => return None,
        }
        out = out.replacen(from, to, 1);
    }
    Some(out)
}
