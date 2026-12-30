//! `--room-air` (off; lab toggle `room_air`): the air of a room is not the street's.
//!
//! The sky's volume is the outdoor air along each pixel's ray, from the eye to what it sees, lit by
//! the sun and the sky (sky_volume.wgsl). It knows of no walls. From a chair in a room it lay between
//! the eye and the wall 4 m off: in the first walk-in home at half past four, a white patch on
//! the wall towards the sun and a grey veil on all else, 4 of the 9 cd/m2 that the dining room had.
//!
//! With the switch, for an eye in a room, the resolve takes only the part of that air that lies past
//! the room: the ray's way through the interior volumes about the eye that keep the sky out, from one
//! into the next (up a stair, through a door), and from there on the air as it was, thinned to
//! that part of the way. What is seen through a window keeps the air outside. The sky, and all of it
//! for an eye outdoors, is untouched.
use crate::interior_volumes::{IV_PORTAL_TRANSLUCENT_ROOF, IV_SEAL_SKY, InteriorVolume};

pub const SWITCHES: [&str; 2] = ["--room-air", "--no-room-air"];
const TOGGLE: &str = "room_air";
/// Its place in the resolve's group 0.
pub(crate) const BINDING: u32 = 16;
/// The volumes the shader walks, at most: a home has one or two a storey.
const MOST: usize = 8;
/// No farther from the eye than this (m).
const REACH_M: f32 = 40.0;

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

/// The binding and the text are made: asked for, or a lab that may turn it on.
pub(crate) fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

pub fn on() -> bool {
    built() && crate::lab::toggle_bool(TOGGLE, asked())
}

/// What the resolve reads: the volumes about the eye, none for an eye outdoors.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RoomAir {
    /// x their number, y the full-size sun pass supplied the indoor beam.
    count: [f32; 4],
    /// Each: its corner and size (x, z; w, d), its axes, and its floor and top.
    rooms: [[[f32; 4]; 3]; MOST],
}

pub(crate) const TRACED_OFFSET: u64 = std::mem::size_of::<f32>() as u64;
pub(crate) const BYTES: u64 = std::mem::size_of::<RoomAir>() as u64;

fn keeps_the_sky_out(v: &InteriorVolume) -> bool {
    let flags = v.y_bounds_flags[2].max(0.0).round() as u32;
    let open = v.portal_rect[2].max(0.0).round() as u32;
    // (a roof of glass lets its share in; a room under it has a room's air all the same)
    flags & IV_SEAL_SKY != 0 || open & IV_PORTAL_TRANSLUCENT_ROOF != 0
}

/// How far `eye` is from a volume (m; 0 in it).
fn distance(v: &InteriorVolume, eye: [f32; 3]) -> f32 {
    let [x, z] = v.world_to_local([eye[0], eye[2]]);
    let past = |p: f32, lo: f32, hi: f32| (lo - p).max(p - hi).max(0.0);
    let [.., w, d] = v.origin_extent;
    past(x, 0.0, w).hypot(past(z, 0.0, d)).hypot(past(eye[1], v.y_bounds_flags[0], v.y_bounds_flags[1]))
}

/// The volumes about `eye`, the nearest first; none unless it stands in one, or with the switch off.
pub(crate) fn about(eye: [f32; 3], volumes: &[InteriorVolume], on: bool) -> RoomAir {
    let mut out = RoomAir { count: [0.0; 4], rooms: [[[0.0; 4]; 3]; MOST] };
    let rooms = || volumes.iter().filter(|v| keeps_the_sky_out(v));
    if !on || !rooms().any(|v| v.contains(eye)) {
        return out;
    }
    let mut near: Vec<_> = rooms().map(|v| (distance(v, eye), v)).filter(|(m, _)| *m < REACH_M).collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(MOST);
    for (to, (_, v)) in out.rooms.iter_mut().zip(&near) {
        *to = [v.origin_extent, v.inv_basis, [v.y_bounds_flags[0], v.y_bounds_flags[1], 0.0, 0.0]];
    }
    out.count[0] = near.len() as f32;
    out
}

/// The lines where the resolve has a pixel's air whole: its own, and its neighbours' across an edge
/// of the sky (in the resolves that sharpen, some of them in more than one place).
const AIR: [(&str, &str); 3] = [
    ("vol = rs_photo_golden_vol(vol, dist, ray, d, sea_t);\n", "vol = ra_air(rs_photo_golden_vol(vol, dist, ray, d, sea_t), dist, ray, d);\n"),
    ("alt_vol = rs_photo_golden_vol(alt_vol, d_n, ray, dn, sea_t);\n", "alt_vol = ra_air(rs_photo_golden_vol(alt_vol, d_n, ray, dn, sea_t), d_n, ray, dn);\n"),
    ("vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);\n", "vn = ra_air(rs_photo_golden_vol(vn, d_n, ray, dn, sea_t), d_n, ray, dn);\n"),
];

/// The resolve's source with the rooms' part of the air left out.
pub(crate) fn resolve(mut s: String) -> String {
    if !built() {
        return s;
    }
    // The raw resolve has no room uniform. Enable the read only when
    // this pass also supplies the binding through reach_source().
    s = s.replace("// ra:coverage ", "");
    let found = AIR.iter().filter(|(at, to)| {
        // (with the space before it no line is the end of another)
        let at = format!(" {at}");
        let there = s.contains(&at);
        s = s.replace(&at, &format!(" {to}"));
        there
    });
    assert!(found.count() > 0, "--room-air: the resolve has no air");
    if crate::sun_rule::interior_daylight() && crate::lumen_haze::launched() {
        // The near march comes from the primary ray's casters indoors. Keep
        // the sky, the view beyond a window, the fog's lamps and indirect light.
        let beam = "lhz_air += vec4f(rs_lhz_beams(uv, dist, ray), 0.);";
        assert_eq!(s.matches(beam).count(), 1);
        s = s.replace(beam, &format!("if (ra.count.y < .5 || d <= 0. || dist > ra_reach(ray)) {{ {beam} }}"));
    }
    s.push_str(&reach_source());
    s.push_str("
    // Apply outdoor extinction only to the part of the path beyond the room.
fn ra_air(vol: vec4f, dist: f32, ray: vec3f, d: f32) -> vec4f {
    if (ra.count.x < .5 || d <= 0. || dist <= 0.) { return vol; }
    let out = clamp(1. - ra_reach(ray) / dist, 0., 1.);
    if (out >= 1.) { return vol; }
    let through = pow(max(vol.a, 1e-6), out);
    let whole = 1. - vol.a;
    return vec4f(vol.rgb * select((1. - through) / max(whole, 1e-4), out, whole < 1e-3), through);
}
");
    s
}

/// Both passes use the same doorway, wall and window boundaries.
pub(crate) fn reach_source() -> String {
    format!("
// (`--room-air`; room_air.rs)
struct RoomAir {{ count: vec4f, rooms: array<array<vec4f, 3>, {MOST}> }}
@group(0) @binding({BINDING}) var<uniform> ra: RoomAir;

// How far along `ray` the eye's rooms go (m), from one into the next: 0.45 m between them is a
// floor or a wall with a way through it.
fn ra_reach(ray: vec3f) -> f32 {{
    let n = min(u32(ra.count.x + .5), {MOST}u);
    let eye = look.cam_pos.xyz;
    var reach = 0.;
    for (var turn = 0; turn < 4; turn++) {{
        let before = reach;
        for (var i = 0u; i < n; i++) {{
            let plan = ra.rooms[i][0];
            let axes = ra.rooms[i][1];
            let floor_top = ra.rooms[i][2];
            let apart = eye.xz - plan.xy;
            let at = vec3f(dot(apart, axes.xy), eye.y - floor_top.x, dot(apart, axes.zw));
            let size = vec3f(plan.z, floor_top.y - floor_top.x, plan.w);
            let along = vec3f(dot(ray.xz, axes.xy), ray.y, dot(ray.xz, axes.zw));
            let go = select(along, vec3f(1e-6), abs(along) < vec3f(1e-6));
            let a = -at / go;
            let b = (size - at) / go;
            let lo = min(a, b);
            let hi = max(a, b);
            let enter = max(lo.x, max(lo.y, lo.z));
            let leave = min(hi.x, min(hi.y, hi.z));
            if (enter < leave && enter <= reach + .45 && leave > reach) {{ reach = leave; }}
        }}
        if (reach == before) {{ break; }}
    }}
    return reach;
}}

")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};

    fn room(x: f32, z: f32, size: [f64; 2], floor: f64, top: f64) -> InteriorVolume {
        InteriorVolume::from_basis([f64::from(x), f64::from(z)], [1.0, 0.0], [0.0, 1.0], size, floor, top, IV_SEAL_SKY).expect("volume")
    }

    fn features() -> [ShaderFeatures; 4] {
        let play = ShaderFeatures { interior_volumes: true, phys_sky: true, photo_tonemap: true, aaa_buildings: 1, ..ShaderFeatures::NONE };
        [ShaderFeatures::NONE, play, ShaderFeatures { ssaa: true, ..play }, ShaderFeatures { tsr: true, taa_polish: true, ..play }]
    }

    #[test]
    fn room_air_is_in_the_resolve_with_its_switch_alone() {
        for (i, f) in features().into_iter().enumerate() {
            with_shader_features(f, || {
                let common = crate::look::look_common_source();
                let (off, on) = (with(false, || crate::sky::resolve_source(&common)), with(true, || crate::sky::resolve_source(&common)));
                assert!(!off.contains("ra_air("), "{i}");
                let edited = on.split_once("\n// (`--room-air`").expect("the switch's text").0;
                let back = AIR.iter().fold(edited.to_string(), |s, (at, to)| s.replace(to, at));
                assert_eq!(back.trim_end(), off.trim_end(), "{i}: nothing else changes");
                assert_eq!(edited.matches("ra_air(").count(), off.matches("= rs_photo_golden_vol(").count(), "{i}: every pixel's air");
                let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{i}: {}", e.emit_to_string(&on)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{i}: {}", e.emit_to_string(&on)));
            });
        }
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room"));
        assert!(with(true, on) && !with(false, on));
    }

    #[test]
    fn only_an_eye_in_a_room_has_rooms_about_it() {
        let home = [room(0.0, 0.0, [7.0, 13.0], 40.0, 42.6), room(0.0, 0.0, [7.0, 13.0], 42.9, 45.6), room(100.0, 0.0, [7.0, 13.0], 40.0, 42.6)];
        let inside = about([3.0, 44.5, 6.0], &home, true);
        assert_eq!(inside.count[0], 2.0, "its own storey and the one below; not the house across the town");
        assert_eq!(inside.rooms[0][2][0], 42.9, "the nearest first");
        for (eye, on) in [([3.0, 44.5, -0.1], true), ([3.0, 50.0, 6.0], true), ([3.0, 44.5, 6.0], false)] {
            assert_eq!(about(eye, &home, on), <RoomAir as bytemuck::Zeroable>::zeroed(), "{eye:?}");
        }
        let street = InteriorVolume::from_basis([0.0; 2], [1.0, 0.0], [0.0, 1.0], [7.0, 13.0], 40.0, 42.6, 0).expect("volume");
        assert_eq!(about([3.0, 41.0, 6.0], &[street], true).count[0], 0.0, "a volume under the open sky");
    }

    /// `ra_air` for even air: the part of the way that is outdoors has the light and the loss it had.
    #[test]
    fn the_air_past_the_window_is_as_it_was() {
        let (light, loss) = (3.0_f64, 0.002_f64); // per metre
        let air = |m: f64| (light / loss * (1.0 - (-loss * m).exp()), (-loss * m).exp());
        for (dist, room) in [(400.0, 4.0), (60.0, 7.0), (4.2, 4.0), (4.0, 5.0)] {
            let (glow, through) = air(dist);
            let out = (1.0 - room / dist).clamp(0.0, 1.0);
            let t = through.powf(out);
            let whole = 1.0 - through;
            let (want_glow, want_t) = air((dist - room).max(0.0));
            assert!((t - want_t).abs() < 1e-9 && (glow * (1.0 - t) / whole - want_glow).abs() < 1e-6, "{dist} {room}");
        }
    }
}
