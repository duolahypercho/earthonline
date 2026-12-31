//! `--room-contact-shade` (off; lab toggle `room_contact_shade`, per cent): small things in rooms
//! shade the floor they stand on again.
//!
//! The screen probes stand 16 pixels apart, share their light with their neighbours and move each
//! frame, so what they bring is the mean over some 30 pixels: 10 cm across and 25 cm along a floor
//! 3 m away. A sofa's shade is wider than that and stays. A pot's, a shoe's or a chair leg's is not:
//! worked out for a pot 10 cm high, the floor 2 cm before it takes 0.79 of the open floor's light and
//! was drawn with 0.87 to 0.91. Meanwhile `--rt-contact` traces the near field (2 m) at every second
//! pixel, every frame, and with `--light-field` the composite left its answer out, since the
//! probes' rays had met the same things.
//!
//! In a room the near field is the plain share of the cosine-weighted rays that meet nothing within
//! `REACH_M` (not 2 m weighted by nearness), and light between surfaces gives back `BOUNCE` of what
//! they hide. Against a path-traced box room (window, table, chair, shelf, stairs), with probes
//! spread over 0.25 m: 2 cm under the shelf 77 % too bright without any, 50 % with the rule it
//! replaces, 32 % with this; 10 cm and on within a few %. Penumbrae of the window's light 30 cm
//! and more from a thing (up to 30 %) are not its work.
//!
//! With the switch the composite multiplies the probes' light, inside interior volumes, by the near
//! field's openness at the pixel over its mean as far as the probes spread. That is only what the
//! probes lost: where the shade is wider than their spread the two are alike and nothing changes,
//! and beside a thing's foot the mean lies below the pixel, which takes back light that had bled in.
//! For the pot 0.82 to 0.86. No ray more: three passes of a 3 x 3 filter at half resolution over
//! the traced near field, read by the next frame where the surface stood in the last one.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-contact-shade", "--no-room-contact-shade"];
const TOGGLE: &str = "room_contact_shade";
/// Its place in the composite's group 0.
pub(crate) const BINDING: u32 = 20;
/// The filter's steps in half-resolution texels: they only smooth the divisor, which the first pass
/// reads over `FOOTPRINT_M` of the pixel's own surface.
pub(crate) const STEPS: [u32; 3] = [2, 4, 8];
pub(crate) const ENTRY: &str = "rcs_spread";
/// A room's near field (m), and the share of the hidden light that comes back off the surfaces.
pub(crate) const REACH_M: f32 = 0.6;
pub(crate) const BOUNCE: f32 = 0.25;
/// The radius (m) on the surface of what the gathered light is a mean of: probes 16 px apart,
/// their filter and `--room-smooth`. The near field is measured against its mean over this.
pub(crate) const FOOTPRINT_M: f32 = 0.7;
/// Places of the spiral that reads it.
const TAPS: u32 = 32;
/// The trace passes over a face that lies along the surface within this of its plane, as a second
/// copy of it (a coarser ground or wall a little over the drawn one). Outdoors 0.2 m. In a room
/// the traced faces are the drawn ones, and a sofa's or a bed's base, a chair's stretcher or a low
/// shelf stands level 5 to 20 cm over the floor: at 0.2 m the rays went through all of them, and
/// the floor under them got no shade.
pub(crate) const ROOM_LAYER_M: f32 = 0.015;
const OUTDOOR_LAYER_M: f32 = 0.2;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg) || crate::gi_contact::SWITCHES.contains(&arg)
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

/// The passes, the binding and the text are made.
pub(crate) fn built() -> bool {
    #[cfg(test)]
    let lab = FORCED.get().is_none() && crate::lab::enabled();
    #[cfg(not(test))]
    let lab = crate::lab::enabled();
    let f = crate::look::shader_features();
    // Adaptive GI has already integrated the near field. Do not allocate
    // the old spread or multiply the composite by last frame's estimate.
    !crate::gi_contact::active() && (asked() || lab) && f.interior_volumes_active() && f.light_field && f.rt_gi && f.rt_contact
}

/// How much of it is taken, per cent; 0: as without the switch.
pub fn percent() -> u32 {
    crate::lab::toggle_u32(TOGGLE, if asked() { 100 } else { 0 }).min(200)
}

/// `--rt-contact`'s source with the spread's entry point.
pub(crate) fn contact(mut s: String) -> String {
    if built() {
        // the trace: in a room the share of open rays within `REACH_M`
        crate::rt_waves::swap(&mut s, "    let reach = ct.fwd.w;\n    let c = ct_pos(px);\n", "    var reach = ct.fwd.w;\n    let c = ct_pos(px);\n");
        crate::rt_waves::swap(&mut s, "    let world = c.xyz + ct.cam.xyz;\n    // Off the surface", &format!("    let world = c.xyz + ct.cam.xyz;\n    // (`--room-contact-shade`)\n    let rcs_room = rt_iv_eval(world).seal_sky > .05;\n    if (rcs_room) {{ reach = {REACH_M:?}; }}\n    // Off the surface"));
        crate::rt_waves::swap(&mut s, "    if (rcs_room) { reach = 0.6; }\n", &format!("    if (rcs_room) {{ reach = 0.6; rcs_layer = {ROOM_LAYER_M:?}; }} else {{ rcs_layer = {OUTDOOR_LAYER_M:?}; }}\n"));
        crate::rt_waves::swap(&mut s, "return abs(dot(nw, n)) * inverseSqrt(l2) > 0.9 && dot(hit_w - p_surf, n) < 0.2;", "return abs(dot(nw, n)) * inverseSqrt(l2) > 0.9 && dot(hit_w - p_surf, n) < rcs_layer;");
        s.push_str("\nvar<private> rcs_layer: f32;\n");
        // (not with `--contact-visibility`, whose rays are already the share that meet nothing)
        if s.contains("        occ = occ + x * x;") {
            crate::rt_waves::swap(&mut s, "        occ = occ + x * x;\n", "        occ = occ + select(x * x, 1. - smoothstep(.4, .6, t), rcs_room);\n");
        }
        s.push_str(&format!("\nconst RCS_BOUNCE: f32 = {BOUNCE:?};\nconst RCS_FIRST: i32 = {};\nconst RCS_FOOTPRINT: f32 = {FOOTPRINT_M:?};\nconst RCS_TAPS: u32 = {TAPS}u;\n", STEPS[0]));
        s.push_str(SPREAD);
        s.push_str(crate::rooms_traced_light::OUT_OF_DOORS);
    }
    s
}

/// (rt_contact.wgsl's own names.) `ct_step`: x the step, y 1 on the last pass, z the share as bits.
/// Texels: x the pixel's openness, y its mean so far, z the view depth, w 1 inside a room; the last
/// pass leaves x the factor, y the view depth (0: none).
const SPREAD: &str = "
// (`--room-contact-shade`; room_contact_shade.rs)
// what light between the surfaces gives back of what `v` hides
fn rcs_lift(v: f32) -> f32 {
    return v / (1. - RCS_BOUNCE * (1. - v));
}

@compute @workgroup_size(8, 8)
fn rcs_spread(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ct.size.x || gid.y >= ct.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    let last = ct_step.y == 1u;
    let step = i32(ct_step.x);
    let first = step == RCS_FIRST;
    let g0 = textureLoad(ct_in_b, hp, 0);
    var own = textureLoad(ct_in_a, hp, 0);
    if (first) {
        // rooms alone, and as far as a room reaches
        var room = 0.;
        if (g0.w > 0. && g0.w < 40.) {
            let p = ct_rel(hp, g0.w) + ct.cam.xyz;
            // (a garage door set back in its opening is the street's)
            if (rt_iv_eval(p).seal_sky > .05 && !room_faces_out(p, g0.xyz)) { room = 1.; }
        }
        own = vec4f(own.x, own.x, g0.w, room);
    }
    // the divisor: the open share over the light's own footprint on this surface, read by a
    // spiral. (The mean of a few texels round the pixel was the pixel again: the factor 1.)
    var footprint = -1.;
    if (first && own.w > 0.) {
        let here = ct_rel(hp, g0.w);
        let texel = max(length(ct_rel(hp + vec2<i32>(1, 0), g0.w) - here), 1e-5);
        let radius = clamp(RCS_FOOTPRINT / texel, 4., 160.);
        let size = vec2<i32>(ct.size.xy);
        var f_sum = own.x;
        var f_all = 1.;
        for (var k = 0u; k < RCS_TAPS; k++) {
            let r = radius * sqrt((f32(k) + .5) / f32(RCS_TAPS));
            let turn = f32(k) * 2.39996323;
            let q = hp + vec2<i32>(vec2f(cos(turn), sin(turn)) * r);
            if (any(q < vec2<i32>(0)) || any(q >= size)) { continue; }
            let gq = textureLoad(ct_in_b, q, 0);
            if (gq.w < 0.) { continue; }
            let w = pow(max(dot(g0.xyz, gq.xyz), 0.), 8.) * exp(-abs(dot(ct_rel(q, gq.w) - here, g0.xyz)) / .06);
            f_sum += w * textureLoad(ct_in_a, q, 0).x;
            f_all += w;
        }
        footprint = f_sum / f_all;
    }
    if (!(own.w > 0.)) {
        textureStore(ct_out_a, hp, select(own, vec4f(1., 0., 0., 0.), last));
        return;
    }
    let dims = vec2<i32>(ct.size.xy);
    let p0 = ct_rel(hp, g0.w);
    // (never past a chair's seat over its floor, however long the step)
    let tol = min(.12, min(.25, max(.01, g0.w * .02)) * f32(step));
    let kern = array<f32, 3>(.25, .5, .25);
    var sum = 0.;
    var total = 0.;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) { continue; }
            let gq = textureLoad(ct_in_b, q, 0);
            if (gq.w < 0.) { continue; }
            let w = kern[dx + 1] * kern[dy + 1] * pow(max(dot(g0.xyz, gq.xyz), 0.), 32.)
                * exp(-abs(dot(ct_rel(q, gq.w) - p0, g0.xyz)) / tol);
            let t = textureLoad(ct_in_a, q, 0);
            sum += w * select(t.y, t.x, first);
            total += w;
        }
    }
    var mean = own.y;
    if (total > 1e-6) { mean = clamp(sum / total, 0., 1.); }
    if (first) {
        textureStore(ct_out_a, hp, vec4f(own.x, footprint, own.zw));
    } else if (!last) {
        textureStore(ct_out_a, hp, vec4f(own.x, mean, own.zw));
    } else {
        let lost = clamp(rcs_lift(own.x) / max(rcs_lift(mean), .05), .15, 1.15);
        textureStore(ct_out_a, hp, vec4f(mix(1., lost, bitcast<f32>(ct_step.z)), own.z, 0., 0.));
    }
}
";

/// The composite's source with the factor in place of 1.
pub(crate) fn composite(mut s: String) -> String {
    if !built() {
        return s;
    }
    swap(&mut s, "            let ao = 1.0;\n", "            let ao = rcs_factor(rel + look.cam_pos.xyz, inside);\n");
    s.push_str(&format!("
// (`--room-contact-shade`; room_contact_shade.rs)
@group(0) @binding({BINDING}) var rcs_lost: texture_2d<f32>;

// Last frame's factor where this surface stood then; 1 outside rooms and where it was hidden.
fn rcs_factor(world: vec3f, inside: f32) -> f32 {{
    let dims = vec2i(textureDimensions(rcs_lost));
    if (!(inside > 0.) || dims.x < 2 || look.ao_params.x < .5) {{ return 1.; }}
    let clip = look.ao_vp * vec4f(world, 1.);
    if (!(clip.w > 1e-4)) {{ return 1.; }}
    let uv = vec2f(clip.x / clip.w * .5 + .5, .5 - clip.y / clip.w * .5);
    // texel h was traced at full pixel 2 h, whose centre is 2 h + 0.5
    let at = uv * rc_view.size.zw * .5 - .25;
    let base = floor(at);
    let f = at - base;
    let expect = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
    var sum = 0.;
    var total = 0.;
    for (var i = 0; i < 4; i++) {{
        let o = vec2i(i & 1, i >> 1u);
        let q = vec2i(base) + o;
        if (any(q < vec2i(0)) || any(q >= dims)) {{ continue; }}
        let t = textureLoad(rcs_lost, q, 0);
        if (!(t.y > 0.) || abs(t.y - expect) > .02 * expect + .02) {{ continue; }}
        let w = select(1. - f.x, f.x, o.x == 1) * select(1. - f.y, f.y, o.y == 1);
        sum += w * t.x;
        total += w;
    }}
    if (!(total > .01)) {{ return 1.; }}
    return mix(1., sum / total, inside);
}}
"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str, label: &str) -> wgpu::naga::Module {
        let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        m
    }

    /// As a running game has them: the lab builds in every edit a toggle may ask for.
    #[test]
    fn room_contact_shade_text_changes_in_a_lab_alike() {
        crate::lab::with_lab(rooms_take_the_near_field_back_and_without_the_switch_no_text_changes);
    }

    #[test]
    fn rooms_take_the_near_field_back_and_without_the_switch_no_text_changes() {
        let base = crate::look::ShaderFeatures {
            rt_shadows: true,
            rt_contact: true,
            rt_gi: true,
            light_field: true,
            radiance_cache: true,
            interior_volumes: true,
            ..crate::look::ShaderFeatures::NONE
        };
        let sources = |f, on| crate::look::with_shader_features(f, || with(on, || (crate::rt_contact::shader_source(), crate::rt_composite::shader_source())));
        for (rt_reflect, contact_visibility) in [(false, false), (true, false), (true, true)] {
            let f = crate::look::ShaderFeatures { rt_reflect, contact_visibility, ..base };
            let (contact, composite) = sources(f, true);
            assert!(validate(&contact, "contact").entry_points.iter().any(|e| e.name == ENTRY));
            validate(&composite, "composite");
            assert!(contact.contains("if (rcs_room) { reach = 0.6; rcs_layer = 0.015; }") && contact.contains("1. - smoothstep(.4, .6, t), rcs_room)") == !contact_visibility);
            assert!(composite.contains("let traced = gb.rgb * e_eff * ao;") && !composite.contains("let ao = 1.0;"));
            let off = sources(f, false);
            assert!(!off.0.contains("rcs_") && !off.1.contains("rcs_"));
            // what is added is added; the rest is the text it was
            // the trace's own three lines aside
            let was = contact
                .replace("var reach = ct.fwd.w;", "let reach = ct.fwd.w;")
                .replace("    // (`--room-contact-shade`)\n    let rcs_room = rt_iv_eval(world).seal_sky > .05;\n    if (rcs_room) { reach = 0.6; rcs_layer = 0.015; } else { rcs_layer = 0.2; }\n", "")
                .replace("dot(hit_w - p_surf, n) < rcs_layer;", "dot(hit_w - p_surf, n) < 0.2;")
                .replace("occ = occ + select(x * x, 1. - smoothstep(.4, .6, t), rcs_room);", "occ = occ + x * x;");
            assert!(was.starts_with(&off.0));
            assert_eq!(composite.split_once("\n// (`--room-contact-shade`").unwrap().0.replace("let ao = rcs_factor(rel + look.cam_pos.xyz, inside);", "let ao = 1.0;"), off.1);
        }
        // nothing to do without the light field: there the screen's own occlusion stays on
        let (contact, composite) = sources(crate::look::ShaderFeatures { light_field: false, ..base }, true);
        assert!(!contact.contains("rcs_") && !composite.contains("rcs_"));
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-contact"));
        assert_eq!((with(false, percent), with(true, percent)), (0, 100));
    }

    /// The trace's test for a second copy of the surface, on the processor: what lies level over
    /// a floor in a room is a thing.
    #[test]
    fn a_low_level_face_shades_the_floor_in_a_room() {
        let second_copy = |facing: f32, over: f32, layer: f32| facing.abs() > 0.9 && over < layer;
        for (what, over) in [("a sofa's base", 0.12), ("a bed's", 0.18), ("a chair's stretcher", 0.15), ("a low shelf", 0.08), ("a rug's edge", 0.02)] {
            assert!(second_copy(1.0, over, OUTDOOR_LAYER_M), "{what} was passed through");
            assert!(!second_copy(1.0, over, ROOM_LAYER_M), "{what} shades");
        }
        assert!(second_copy(1.0, 0.004, ROOM_LAYER_M), "the floor's own second face");
        assert!(include_str!("rt_contact.wgsl").contains("dot(hit_w - p_surf, n) < 0.2;"));
    }

    /// The numbers the factor comes out with: a sofa's base that the trace reads 0.1 open with
    /// 0.6 open round it, a chair's foot, and a shade as wide as the footprint (left alone).
    #[test]
    fn the_factor_is_the_pixels_open_share_over_the_footprints() {
        let lift = |v: f64| v / (1.0 - f64::from(BOUNCE) * (1.0 - v));
        let factor = |own: f64, mean: f64| (lift(own) / lift(mean).max(0.05)).clamp(0.15, 1.15);
        let (sofa, foot, shelf, wide) = (factor(0.1, 0.6), factor(0.55, 0.9), factor(0.6, 0.92), factor(0.4, 0.4));
        println!("factor: sofa base {sofa:.2}, chair foot {foot:.2}, under a shelf {shelf:.2}, a wide shade {wide:.2}");
        assert!((0.15..0.3).contains(&sofa) && foot < 0.7 && shelf < 0.75 && (wide - 1.0).abs() < 1e-9);
    }

    /// The filter's arithmetic on a line of floor beside a pot 10 cm high, 3 m from the eye: the
    /// probes' mean of the true light, times the factor, lies nearer the truth than the mean alone.
    #[test]
    fn a_pots_foot_gets_half_of_its_lost_shade_back() {
        // the open share before a wall `h` high at `x` before it, and `--rt-contact`'s near field
        let (h, cm) = (0.10_f64, 0.0036 * 2.0); // a half-resolution texel on such a floor (m)
        let floor: Vec<f64> = (0..160).map(|i| (i as f64 + 0.5) * cm).collect();
        let truth: Vec<f64> = floor.iter().map(|x| 1.0 - 0.65 * 0.5 * (1.0 - x / x.hypot(h))).collect();
        let near: Vec<f64> = floor.iter().map(|x| 1.0 - 0.5 * (1.0 - x / x.hypot(h)) * (1.0 - x.min(2.0) / 2.0).powi(2)).collect();
        let step = |v: &[f64], s: usize| -> Vec<f64> {
            (0..v.len()).map(|i| {
                let taps = [(i.checked_sub(s), 0.25), (Some(i), 0.5), (Some(i + s), 0.25)];
                let (sum, w) = taps.iter().filter_map(|&(j, w)| Some((v.get(j?)?, w))).fold((0.0, 0.0), |a, (v, w)| (a.0 + v * w, a.1 + w));
                sum / w
            }).collect()
        };
        let fine = step(&step(&near, 1), STEPS[0] as usize);
        let wide = step(&step(&fine, STEPS[1] as usize), STEPS[2] as usize);
        let drawn = STEPS.iter().fold(step(&truth, 1), |v, &s| step(&v, s as usize)); // the probes' spread
        let lift = |v: f64| v / (1.0 - f64::from(BOUNCE) * (1.0 - v));
        let off = |mended: bool| (0..14).map(|i| {
            let f = if mended { lift(fine[i]) / lift(wide[i]) } else { 1.0 };
            (drawn[i] * f - truth[i]).abs()
        }).sum::<f64>() / 14.0;
        assert!(off(false) > 0.02 && off(true) < 0.7 * off(false), "{} {}", off(false), off(true));
        // the open floor past it stays
        assert!((60..100).all(|i| (lift(fine[i]) / lift(wide[i]) - 1.0).abs() < 0.01));
    }
}
