//! `--room-window-rays` (off; lab toggle `room_window_rays`; follows `--interior-light`): in a room, each screen probe sends
//! one ray more, at a point of a window.
//!
//! A probe looks 64 ways, and each stands for a fifth of a steradian. A window at the far end of a
//! home fills a tenth of that, so a probe meets it in one frame of many, and by chance: the wall
//! carries patches that are others a second later. Where the openings are is known (a floor plan's
//! windows and its open doors), so that light need not be found by chance.
//!
//! With the switch a probe in an interior volume picks one of the openings it faces, by how large
//! each looks, and traces a ray to a point in it. What the ray brings from beyond the opening is
//! kept with its direction, in rows of the probe atlas below the probes, and the gather adds it for
//! each receiver's own normal. The probe's other rays that leave through the same openings bring
//! nothing, so no light counts twice. What stands before the opening, a curtain, a pot, stays with
//! the other rays. An opening that looks larger than `WIDE` is met often enough as it is.
//!
//! Worked out for a wall that sees the front window through two doorways (it adds 54 cd/m2 to the
//! wall's 110): off by 4.7 cd/m2 as it was, 1.9 with `--room-light-frames`, 2.0 with these rays
//! alone, 1.0 with both. One ray for each 64.
//!
//! Outside the volumes, and for a pixel that refuses its probes, nothing changes. Needs `--lumen`
//! with `--probe-spatial-filter` (it notes how far a probe's ray went) and the interior volumes.
use std::sync::Mutex;

use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-window-rays", "--no-room-window-rays"];
const TOGGLE: &str = "room_window_rays";
/// Openings held at once: the near homes' windows and open doors.
pub const MOST: usize = 16;
/// An opening that looks larger than this (steradians) is left to the other rays.
const WIDE: f32 = 1.2;
/// A ray has gone through an opening when it ends this far (m) beyond it, past the pane and its bars.
const PANE_M: f32 = 0.06;

/// An opening: [middle x y z, half its height], [half its width as a vector in the plan (x z), how
/// far the home reaches along that vector to either side of the middle (m)]. The room lies to the
/// side of (vector z, -vector x).
pub type Opening = [[f32; 4]; 2];

static OPENINGS: Mutex<Vec<Opening>> = Mutex::new(Vec::new());

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// The openings of a home that is no floor plan's, from its box and its own glass (`windows`,
/// as `RoomSpec::with_openings` takes them): a storey each, one rectangle a side.
pub fn of_walls(room: &crate::room_base::RoomSpec, windows: &[Vec<[f64; 3]>], storeys: &[[f64; 2]]) -> Vec<Opening> {
    let (o, u, v, [w, d]) = (room.origin, room.across, room.back, room.size);
    let at = |s: f64, t: f64| [o[0] + u[0] * s + v[0] * t, o[1] + u[1] * s + v[1] * t];
    let corners = [at(0.0, 0.0), at(w, 0.0), at(0.0, d), at(w, d)];
    let mut out = vec![];
    for &[floor, top] in storeys {
        let storey = crate::room_base::RoomSpec { floor, top, open: 0, spans: [[0.0; 2]; 4], heights: [0.0; 2], reach: 0.0, ..*room }.with_openings(windows);
        let [low, high] = storey.heights;
        for (side, [a, b]) in storey.spans.into_iter().enumerate() {
            if !(b > a && high > low) { continue; }
            let mid = (a + b) / 2.0;
            let (p, inward) = match side {
                0 => (at(mid, 0.0), v),
                1 => (at(mid, d), [-v[0], -v[1]]),
                2 => (at(0.0, mid), u),
                _ => (at(w, mid), [-u[0], -u[1]]),
            };
            out.push(opening([p[0], (low + high) / 2.0, p[1]], (b - a) / 2.0, (high - low) / 2.0, inward, &corners));
        }
    }
    out
}

/// The openings of the homes about the eye, nearest home first.
pub fn set(openings: Vec<Opening>) {
    let mut held = OPENINGS.lock().unwrap();
    *held = openings;
    held.truncate(MOST);
}

/// An opening from the middle of it, its half sizes, the way into the room (a unit vector in the
/// plan) and the corners of the home it belongs to.
pub fn opening(at: [f64; 3], half_w: f64, half_h: f64, inward: [f64; 2], corners: &[[f64; 2]]) -> Opening {
    let u = [-inward[1], inward[0]];
    let along = corners.iter().map(|c| (c[0] - at[0]) * u[0] + (c[1] - at[2]) * u[1]);
    let (lo, hi) = along.fold((0.0f64, 0.0f64), |(lo, hi), s| (lo.min(s), hi.max(s)));
    [[at[0] as f32, at[1] as f32, at[2] as f32, half_h as f32], [(u[0] * half_w) as f32, (u[1] * half_w) as f32, lo as f32, hi as f32]]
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
    let lab = FORCED.get().is_none() && crate::lab::enabled();
    #[cfg(not(test))]
    let lab = crate::lab::enabled();
    asked() || lab
}

pub(crate) fn built() -> bool {
    let f = crate::look::shader_features();
    wanted() && f.rt_gi && f.surface_lighting && !f.path_trace && f.interior_volumes_active() && crate::rt_gi::lumen::probe_filter::build()
}

/// Whether the rays are sent this frame, were there an opening.
pub fn on() -> bool {
    built() && crate::lab::toggle_u32(TOGGLE, u32::from(asked())) > 0
}

/// What the shaders read: the number of openings, and the openings.
pub(crate) fn uniform() -> ([f32; 4], [Opening; MOST]) {
    let mut table = [Opening::default(); MOST];
    if !on() {
        return ([0.0; 4], table);
    }
    let held = OPENINGS.lock().unwrap();
    for (slot, o) in table.iter_mut().zip(held.iter()) {
        *slot = *o;
    }
    ([held.len().min(MOST) as f32, 0.0, 0.0, 0.0], table)
}

/// The probe atlas with the rows for the openings' light: two texels a probe.
pub(crate) fn atlas_size(size: (u32, u32)) -> (u32, u32) {
    if built() { (size.0, size.1 + size.1 / 8) } else { size }
}

const FIELDS_AT: &str = "    lamps: vec4<f32>,\n};\n";
const STORE_AT: &str = "    textureStore(rt_out_a, hp, vec4f(irr / LK_PI, select(open, ";
const LIGHT_AT: &str = "    textureStore(rt_out_a, hp, vec4f(result.irradiance, result.open));\n";
const ANGULAR_AT: &str = "    textureStore(rt_out_c, hp, vec4f(result.angular, 0., 0.));\n";
const ENTRY_AT: &str = "    let tile = gid.xy / 8u;\n    if (any(tile >= lp_grid(rt.size.zw))) { return; }\n";
const TEXEL_AT: &str = "    let hp = vec2i(gid.xy);\n";
const DIRECTION_AT: &str = "    let d = lp_direction(gid.xy % 8u);\n";
const CLOTH: &str = "fn tl_ratio(";

fn helpers() -> String {
    format!("
// (`--room-window-rays`; room_window_rays.rs)
struct WrSide {{ u: vec3f, half_w: f32, inward: vec3f, sr: f32 }}
// opening k from the point p of a surface: how large it looks (sr), 0 where no ray is aimed at it
fn wr_side(k: u32, p: vec3f) -> WrSide {{
    let a = rt_water.openings[k][0];
    let b = rt_water.openings[k][1];
    let half_w = max(length(b.xy), 1e-3);
    let u = vec3f(b.x, 0., b.y) / half_w;
    let inward = vec3f(u.z, 0., -u.x);
    let r = p - a.xyz;
    let off = dot(r, inward);
    let along = dot(r, u);
    let r2 = dot(r, r);
    let sr = 4. * half_w * a.w * off / max(r2 * sqrt(r2), 1e-6);
    let here = off > .05 && along > b.z && along < b.w && abs(r.y) < 2.4 && r2 < 900. && sr < {WIDE:?};
    return WrSide(u, half_w, inward, select(0., sr, here));
}}
fn wr_inside(p: vec3f) -> bool {{ return rt_iv_eval(p).seal_sky > .05; }}
// whether a ray from the surface p that ends at t (0: nowhere) has left through an opening
fn wr_left(p: vec3f, o: vec3f, d: vec3f, t: f32) -> bool {{
    for (var k = 0u; k < u32(rt_water.openings_n.x); k++) {{
        let s = wr_side(k, p);
        let toward = dot(d, s.inward);
        if (!(s.sr > 0.) || toward > -1e-4) {{ continue; }}
        let a = rt_water.openings[k][0];
        let at = dot(a.xyz - o, s.inward) / toward;
        if (at <= 0. || (t > 0. && t < at + {PANE_M:?})) {{ continue; }}
        let q = o + d * at - a.xyz;
        if (abs(q.y) <= a.w && abs(dot(q, s.u)) <= s.half_w) {{ return wr_inside(p); }}
    }}
    return false;
}}
")
}

const AIM: &str = "
struct WrAim { d: vec3f, weight: f32 }
fn wr_random(tile: vec2u, frame: u32) -> vec3f {
    var h = vec3u((tile.x * 73856093u) ^ (tile.y * 19349663u), (tile.x * 83492791u) ^ (tile.y * 2971215073u + 77u), (tile.x * 2654435769u) ^ (tile.y * 1597334677u));
    for (var i = 0u; i < 2u; i++) { h = (h ^ (h >> vec3u(15u))) * vec3u(2146121005u, 2221713035u, 2146121005u); }
    h = (h ^ (h >> vec3u(16u))) + frame * vec3u(3242174889u, 2447445414u, 2654435769u);
    return vec3f(h >> vec3u(8u)) / 16777216.;
}
// a ray to a point of one of the openings that p sees; its light times `weight` is what they send in
fn wr_aim(p: vec3f, n: vec3f, tile: vec2u) -> WrAim {
    let none = WrAim(vec3f(0., 1., 0.), 0.);
    let count = u32(rt_water.openings_n.x);
    if (count == 0u || !wr_inside(p)) { return none; }
    var looks: array<f32, WR_MOST>;
    var total = 0.;
    for (var k = 0u; k < count; k++) {
        let s = wr_side(k, p);
        looks[k] = select(0., s.sr * (max(0., dot(n, normalize(rt_water.openings[k][0].xyz - p))) + .15), s.sr > 0.);
        total += looks[k];
    }
    if (!(total > 0.)) { return none; }
    let r = wr_random(tile, u32(rt.cam.w));
    var left = r.z * total;
    var pick = WR_MOST;
    for (var k = 0u; k < count; k++) {
        if (!(looks[k] > 0.)) { continue; }
        pick = k;
        left -= looks[k];
        if (left < 0.) { break; }
    }
    let s = wr_side(pick, p);
    let a = rt_water.openings[pick][0];
    let to = a.xyz + s.u * (s.half_w * (2. * r.x - 1.)) + vec3f(0., a.w * (2. * r.y - 1.), 0.) - p;
    let r2 = dot(to, to);
    let d = to / sqrt(r2);
    return WrAim(d, 4. * s.half_w * a.w * max(0., -dot(d, s.inward)) / r2 * total / looks[pick]);
}
";

const LIGHT: &str = "
struct WrLight { rgb: vec3f, angular: vec2f }
fn wr_light(stencil: LpStencil, n: vec3f, v: vec3f, roughness: f32) -> WrLight {
    var sum = WrLight(vec3f(0.), vec2f(0.));
    if (rt_water.openings_n.x < .5) { return sum; }
    let row = lp_grid(rt.size.zw).y * 8u;
    for (var j = 0u; j < 4u; j++) {
        if (!(stencil.weights[j] > 0.)) { continue; }
        let at = vec2i(vec2u(stencil.tile[j].x * 2u, row + stencil.tile[j].y));
        let light = textureLoad(rt_in_a, at, 0);
        if (!(light.a > 0.)) { continue; }
        let d = textureLoad(rt_in_a, at + vec2i(1, 0), 0).xyz;
        let e = light.rgb * (max(0., dot(n, d)) * stencil.weights[j]);
        sum.rgb += e;
        sum.angular += lk_luma(e) * vec2f(rt_broad_weight(n, v, d, roughness), 1.);
    }
    return sum;
}
";

/// The composed probe source, the trace's or the gather's, after every other edit of it.
pub(crate) fn specialize(mut s: String) -> String {
    if !built() {
        return s;
    }
    swap(&mut s, FIELDS_AT, &format!("    lamps: vec4<f32>,\n    openings_n: vec4<f32>,\n    openings: array<array<vec4<f32>, 2>, {MOST}>,\n}};\n"));
    if s.contains(STORE_AT) {
        // (a curtain's rays start behind it: thin_cloth.rs. Its probes are left alone)
        let cloth = if s.contains(CLOTH) { "!(tl_ratio(px) > 0.) && " } else { "" };
        swap(&mut s, STORE_AT, &format!("    if ({cloth}wr_left(world, o, d, lp_hit_t)) {{ irr = vec3f(0.); }}\n{STORE_AT}"));
        s.push_str(&helpers());
        return s;
    }
    // the receiver's weights, as its own integral takes them (probe_rest.rs drops blocked probes)
    let with = if s.contains("lp_integral(lp_used(stencil), n, normalize(-c), roughness)") { "lp_used(stencil)" } else { "stencil" };
    swap(&mut s, LIGHT_AT, &format!("    let wr = wr_light({with}, n, normalize(-c), roughness);\n    textureStore(rt_out_a, hp, vec4f(result.irradiance + wr.rgb, result.open));\n"));
    swap(&mut s, ANGULAR_AT, "    textureStore(rt_out_c, hp, vec4f(result.angular + wr.angular, 0., 0.));\n");
    s.push_str(LIGHT);
    s
}

/// The kernel of the aimed rays (entry `rt_trace`, a lane a probe), from the probe trace's source.
pub(crate) fn kernel(trace: &str) -> String {
    let mut s = trace.to_owned();
    swap(&mut s, ENTRY_AT, "    let tile = gid.xy;\n    if (any(tile >= lp_grid(rt.size.zw))) { return; }\n");
    swap(&mut s, TEXEL_AT, "    let hp = vec2i(vec2u(gid.x * 2u, lp_grid(rt.size.zw).y * 8u + gid.y));\n");
    let cloth = if s.contains(CLOTH) { "tl_ratio(px) > 0. || " } else { "" };
    swap(&mut s, DIRECTION_AT, &format!("    let wr = wr_aim(c.xyz + rt.cam.xyz, normalize(gn.xyz * 2. - 1.), tile);
    if ({cloth}!(wr.weight > 0.)) {{ textureStore(rt_out_a, hp, vec4f(0.)); return; }}
    let d = wr.d;
"));
    let from = s.find("wr_left(world, o, d, lp_hit_t)) { irr = vec3f(0.); }\n").expect("the probe trace has the openings");
    let start = s[..from].rfind("    if (").unwrap();
    let end = from + s[from..].find(STORE_AT).expect("the store") ;
    let end = end + s[end..].find(";\n").unwrap() + 2;
    s.replace_range(start..end, "    irr = select(vec3f(0.), irr, wr_left(world, o, d, lp_hit_t));
    textureStore(rt_out_a, hp, vec4f(irr / LK_PI * wr.weight, 1.));
    textureStore(rt_out_a, hp + vec2i(1, 0), vec4f(d, 1.));
");
    s.push_str(&AIM.replace("WR_MOST", &format!("{MOST}u")));
    s
}

#[cfg(test)]
mod tests;
