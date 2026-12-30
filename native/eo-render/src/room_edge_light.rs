//! `--room-edge-light` (off; lab toggle `room_edge_light`, read when the composite is built): a
//! room's thin things and edges take traced light too.
//!
//! The traced light has half the picture's resolution. The composite gives a pixel the samples of
//! the four half-resolution places round it that lie at its own depth; where none does (a chair's
//! rail, a banister's spindle, the top edge of a shelf or a curtain's hem) it adds nothing, and the
//! pixel keeps the drawn face's own fixed room light. Under `--rooms-by-traced-light` that light is
//! several times a dim room's, so such edges printed rows of bright specks that moved with the
//! camera.
//!
//! With the switch such a pixel in an interior volume takes the incident light of places of the
//! same surface within 15 px: on its plane within 2 cm and facing its way within 10 degrees. Never
//! of another surface, whose light is another's, and the light only, so its own albedo is applied
//! once. Where there is none (a slat, leg or spindle thinner than the half-resolution spacing) it
//! takes the places within 0.25 m of it that face within 60 degrees of its way (the rest of the
//! chair, the rail's post), by their distance; a wall or floor further off or turned away gives
//! nothing, and with neither the pixel stays as without the switch. The mirror part is not touched: an earlier form put the gathered
//! light in place of the drawn environment where the mirror ray had no sample, which turned a
//! blind over a window red and speckled a glossy fridge front. No ray and no pass more; up to 225
//! reads for the few pixels that had none.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-edge-light", "--no-room-edge-light"];
const TOGGLE: &str = "room_edge_light";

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

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

/// The gather's choice of probes, with the switch. A probe counts by how far it faces the pixel's
/// way, where the probes so weighed still hold `SUPPORT` of the four: one lamp-lit probe of four,
/// on the pixel's plane by chance, gave a chair's rung its light a tile at a time. Where they hold
/// less, the plane weights decide as they did. In a room a pixel that has no probe on its plane
/// takes the four by their facing: a rod or a moulding then has the light of what stands behind
/// it, which is some hundred rays' worth. Its own trace, a ray or a few, never settled: chairs,
/// shelf edges and the ceiling's cornice were peppered with bright and dark pixels.
pub(crate) fn gather(mut s: String) -> String {
    const VALID: &str = "            distances[i] = abs(dot(c.xyz - position, normal));\n            valid[i] = 1.;\n";
    const TOTAL: &str = "    let total = dot(sample.weights, one);\n    if (total >= .01) {\n        sample.weights /= total;\n";
    const SELECT: &str = "    return lp_resolve(stencil, depth, distances, valid);\n";
    if !(on() && crate::look::shader_features().interior_volumes_active() && s.contains(VALID) && s.contains(TOTAL) && s.contains(SELECT) && s.contains("fn rt_iv_eval(")) {
        return s;
    }
    swap(&mut s, VALID, &format!("            distances[i] = abs(dot(c.xyz - position, normal));\n{FACED}"));
    swap(&mut s, TOTAL, "    var total = dot(sample.weights, one);
    if (total < SUPPORT) {
        // the plane weights as they were: every probe there is counts the same
        let there = stencil.weights * sign(valid);
        sample.weights = there * exp2(-10000. * squared);
        sample.reason = 1u;
        if (dot(sample.weights, one) < .01) {
            sample.weights = there * exp2(-1000. * squared);
            sample.reason = 2u;
        }
        total = dot(sample.weights, one);
        if (total < .01 && lp_in_room) {
            // none on its plane: the four by their facing, and no ray of its own
            sample.weights = there * max(valid, vec4f(.0625));
            sample.reason = 2u;
            total = dot(sample.weights, one);
        }
    }
    if (total >= .01) {
        sample.weights /= total;
");
    swap(&mut s, SELECT, "    lp_in_room = rt_iv_eval(position + rt.cam.xyz).seal_sky > .5;\n    return lp_resolve(stencil, depth, distances, valid);\n");
    s.push_str(&format!("\nconst SUPPORT: f32 = {SUPPORT:?};\nvar<private> lp_in_room: bool;\n"));
    s
}

/// How a probe counts by its facing (`lumen::probe_share` reads the group's own copy of it).
pub(crate) const FACED: &str = "            valid[i] = max(pow(max(dot(normalize(textureLoad(rt_gb_n, p, 0).xyz * 2. - 1.), normal), 0.), 4.), 1e-6);\n";

/// The least share of the four probes' weight a pixel accepts.
pub(crate) const SUPPORT: f32 = 0.35;

/// The weight of one half-resolution place in the composite's upsample, depth alone.
const BILINEAR: &str = "        let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4;\n";
/// The least a place turned from the pixel counts: it still serves where no other is there.
pub(crate) const TURNED: f32 = 1e-3;

/// `BILINEAR` with the facing. Down the corner of two walls the four places round a pixel lie on
/// both at one depth: by depth alone the pixel took the other wall's light, by turns along the
/// half-resolution grid, a chain of bright beads.
fn faced() -> String {
    format!("        let re_n = textureLoad(rc_gb_n, p, 0).xyz * 2.0 - 1.0;
        let re_g = textureLoad(rc_gb_n, min(q * 2, vec2<i32>(rc_view.size.zw) - 1), 0);
        let re_w = select(1.0, max(pow(max(dot(normalize(re_n), normalize(re_g.xyz * 2.0 - 1.0)), 0.0), 6.0), {TURNED:?}), re_g.a >= 0.25);
        let bw = (select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4) * re_w;\n")
}

const CALLS: [&str; 2] = [
    "let s = rc_upsample(rc_gi, rc_gi_z, p, vd, n_up, true);",
    "let s = rc_upsample(rc_gi, rc_gi_z, p, vd, true);",
];
const GUARDED: &str = "var s = rc_value(vec4f(0.), 0.);\n        if (lp_owned) {";
const USE: &str = "        if (s.w > 0.0) {\n            let ga = textureLoad(rc_gb_a, p, 0);\n            let gb = textureLoad(rc_gb_b, p, 0);\n            let n = n_up;\n";

/// The composite's source.
pub(crate) fn composite(s: &mut String) {
    let f = crate::look::shader_features();
    if !(on() && f.rt_gi && !f.path_trace && f.interior_volumes_active()) {
        return;
    }
    // With the probes' visibility the call is already a `var s` inside `if (lp_owned)`
    // (lumen/mod.rs `guarded_composite`, which ran first and counts the call's text). A pixel the
    // half-resolution samples do not own is exactly such an edge: it takes the fill as well.
    match CALLS.into_iter().find(|c| s.contains(c)) {
        Some(call) => swap(s, call, &call.replacen("let s", "var s", 1)),
        None => assert!(s.contains(GUARDED), "--room-edge-light: the composite's upsample of the traced light"),
    }
    // (a build with `--rt-refine` weighs the facing itself)
    if s.contains(BILINEAR) {
        swap(s, BILINEAR, &faced());
    }
    swap(s, USE, &format!("        if (s.w <= 0.0 && in_box > 0.0) {{ s = rc_room_edge(p, rel, n_up); }}\n{USE}"));
    s.push_str(FILL);
}

/// Half-resolution places each way (15 px), the plane's tolerance (m) and the cosine of 10 degrees.
const REACH: i32 = 7;
const PLANE_M: f32 = 0.02;
const FACING: f32 = 0.985;

const FILL: &str = "
// (`--room-edge-light`; room_edge_light.rs) The traced light for a pixel no half-resolution place
// round it shares a depth with: that of the same surface, from a little further. `at` from the eye.
fn rc_room_edge(p: vec2i, at: vec3f, n: vec3f) -> RcSample {
    let hd = vec2i(rc_view.size.xy);
    let fd = vec2i(rc_view.size.zw);
    var sum = vec4f(0.);
    var wsum = 0.;
    var directional = 0.;
    // for a thing too thin to have a place of its own: what is near it and faces its way
    var near = vec4f(0.);
    var near_w = 0.;
    var near_d = 0.;
    for (var dy = -7; dy <= 7; dy++) {
        for (var dx = -7; dx <= 7; dx++) {
            let q = p / 2 + vec2i(dx, dy);
            if (any(q < vec2i(0)) || any(q >= hd)) { continue; }
            let z = textureLoad(rc_gi_z, q, 0);
            if (!(z.r > 0.)) { continue; }
            let full = min(q * 2, fd - 1);
            let g = textureLoad(rc_gb_n, full, 0);
            let facing = dot(n, normalize(g.xyz * 2. - 1.));
            if (g.a < .25 || facing < .5) { continue; }
            let uv = (vec2f(full) + .5) / vec2f(fd);
            let far = look.inv_view_proj * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., 1., 1.);
            let ray = far.xyz / far.w;
            let there = ray * (z.r / max(dot(ray, look.cam_fwd.xyz), 1e-6));
            let light = textureLoad(rc_gi, q, 0);
            if (!(max(light.r, max(light.g, light.b)) > 0.)) { continue; }
            let off = length(there - at);
            if (off < .25) {
                let nw = exp(-off / .06) * facing * facing;
                near += light * nw;
                near_d += z.g * nw;
                near_w += nw;
            }
            if (facing < .985 || abs(dot(there - at, n)) > .02) { continue; }
            let w = exp(-f32(dx * dx + dy * dy) / 18.);
            sum += light * w;
            directional += z.g * w;
            wsum += w;
        }
    }
    if (!(wsum > 0.)) {
        if (!(near_w > 1e-4)) { return rc_value(vec4f(0.), 0.); }
        return RcSample(near / near_w, 1., near_d / near_w);
    }
    return RcSample(sum / wsum, 1., directional / wsum);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    /// The fill on the processor, a picture of surfaces seen straight on: `surface(x, y)` of each
    /// pixel, each surface at its own depth and with its own light. The half-resolution place
    /// `q` holds the light of the pixel `2q`.
    fn filled(surface: &dyn Fn(i32, i32) -> usize, depth: &[f32], light: &[[f32; 3]], x: i32, y: i32) -> Option<[f32; 3]> {
        let at = surface(x, y);
        let (mut sum, mut weight) = ([0.0_f32; 3], 0.0);
        for dy in -REACH..=REACH {
            for dx in -REACH..=REACH {
                let there = surface(2 * (x / 2 + dx), 2 * (y / 2 + dy));
                if (depth[there] - depth[at]).abs() > PLANE_M {
                    continue;
                }
                let w = (-((dx * dx + dy * dy) as f32) / 18.0).exp();
                (0..3).for_each(|k| sum[k] += light[there][k] * w);
                weight += w;
            }
        }
        (weight > 0.0).then(|| sum.map(|c| c / weight))
    }

    #[test]
    fn room_edge_light_copies_a_panel_and_a_blind_from_their_own_surfaces_only() {
        // the wall behind lit red, the blind 8 cm before it in slats 3 px high 7 px apart, a
        // glossy white panel 60 cm before the wall
        let light = [[0.9, 0.2, 0.1], [0.5, 0.5, 0.52], [0.4, 0.41, 0.4]];
        let depth = [3.0, 2.92, 2.4];
        let surface = |x: i32, y: i32| {
            if (20..60).contains(&x) && (10..90).contains(&y) {
                2
            } else if x >= 70 && y.rem_euclid(7) < 3 {
                1
            } else {
                0
            }
        };
        let mut seen = [0usize; 3];
        for y in 0..100 {
            for x in 0..140 {
                let at = surface(x, y);
                let Some(got) = filled(&surface, &depth, &light, x, y) else { continue };
                // brute force: a flat surface under its own light takes exactly that light
                let want = light[at];
                for k in 0..3 {
                    assert!((got[k] / want[k] - 1.0).abs() < 0.10, "surface {at} at {x} {y}: {got:?} for {want:?}");
                    let ratio = (got[k] / got[1]) / (want[k] / want[1]);
                    assert!((ratio - 1.0).abs() < 0.05, "surface {at} at {x} {y}: colour {got:?} for {want:?}");
                }
                seen[at] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n > 500), "{seen:?}");
        assert!(FILL.contains("dy = -7; dy <= 7") && FILL.contains("> .02) { continue; }") && FILL.contains("< .985"), "the shader's numbers");
        assert!(FILL.contains("facing < .5") && FILL.contains("off < .25") && FILL.contains("exp(-off / .06) * facing * facing"), "a thin thing's");
        assert_eq!((REACH, PLANE_M, FACING), (7, 0.02, 0.985));
    }

    /// A chair's spindle no half-resolution place falls on takes the light of its own chair
    /// beside it, not of the wall 0.8 m behind or the floor turned away.
    #[test]
    fn room_edge_light_gives_a_thin_thing_the_light_near_it() {
        // (place from the spindle's pixel in m, its normal . the spindle's, its light)
        let places = [([0.08, 0.02, 0.0], 0.9_f32, 40.0_f32), ([-0.12, 0.0, 0.05], 0.8, 50.0), ([0.0, 0.0, 0.8], 1.0, 400.0), ([0.0, -0.1, 0.0], 0.0, 300.0)];
        let (mut sum, mut weight) = (0.0, 0.0);
        for (at, facing, light) in places {
            let off = at.iter().map(|x: &f32| x * x).sum::<f32>().sqrt();
            if facing >= 0.5 && off < 0.25 {
                let w = (-off / 0.06).exp() * facing * facing;
                sum += light * w;
                weight += w;
            }
        }
        let got = sum / weight;
        assert!((40.0..50.0).contains(&got), "{got}");
    }

    /// The gather's choice on the processor: weights of four probes from their place weights, the
    /// pixel's plane weights and their facings.
    fn chosen(place: [f32; 4], plane: [f32; 4], facing: [f32; 4], room: bool) -> [f32; 4] {
        let faced: [f32; 4] = std::array::from_fn(|i| facing[i].max(0.0).powi(4).max(1e-6));
        let mut w: [f32; 4] = std::array::from_fn(|i| place[i] * faced[i] * plane[i]);
        let sum = |w: [f32; 4]| w.iter().sum::<f32>();
        if sum(w) < SUPPORT {
            w = std::array::from_fn(|i| place[i] * plane[i]);
            if sum(w) < 0.01 && room {
                w = std::array::from_fn(|i| place[i] * faced[i].max(0.0625));
            }
        }
        let t = sum(w);
        if t >= 0.01 { w.map(|x| x / t) } else { [0.0; 4] }
    }

    #[test]
    fn room_edge_light_refuses_no_pixel_the_planes_took() {
        let source = crate::wgsl!("lumen/integrate.wgsl").to_string();
        assert_eq!(with(false, || gather(source.clone())), source);
        let quarter = [0.25; 4];
        // a wall: all four as before
        assert_eq!(chosen(quarter, [1.0; 4], [1.0; 4], true), quarter);
        // a rung with one probe of four on its plane keeps it, as before (no trace of its own)
        assert_eq!(chosen(quarter, [1.0, 0.0, 0.0, 0.0], [0.3, 1.0, 1.0, 1.0], true)[0], 1.0);
        // two that face its way and one turned: the turned one is left out
        assert!(chosen(quarter, [1.0; 4], [1.0, 1.0, 1.0, 0.0], true)[3] < 0.001);
        // a rod with no probe on its plane: the four by facing, in a room; outdoors as before
        let rod = chosen(quarter, [0.0; 4], [1.0, 1.0, 0.0, 0.0], true);
        assert!((rod[0] - 0.47).abs() < 0.01 && (rod.iter().sum::<f32>() - 1.0).abs() < 1e-6, "{rod:?}");
        assert_eq!(chosen(quarter, [0.0; 4], [1.0; 4], false), [0.0; 4]);
    }

    /// The gather's text with the choice of probes in it still builds.
    #[test]
    fn room_edge_light_gather_validates() {
        let features = ShaderFeatures { rt_gi: true, surface_lighting: true, interior_volumes: true, interior_pbr: true, radiance_cache: true, light_field: true, ..ShaderFeatures::NONE };
        with_shader_features(features, || crate::rt_gi::with_lumen_screen_probes(true, || {
            let source = with(true, || crate::rt_gi::lumen_source(false, false));
            assert!(source.contains("if (total < SUPPORT) {") && source.contains("if (total < .01 && lp_in_room) {"), "the gather takes it");
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        }));
    }

    /// The pass that reads each probe once a group (`--lumen-probe-share`) edits the same lines: a
    /// game with both stopped at its start.
    #[test]
    fn room_edge_light_gather_shares_its_probes() {
        use crate::rt_gi::lumen;
        let features = ShaderFeatures { rt_gi: true, surface_lighting: true, interior_volumes: true, interior_pbr: true, radiance_cache: true, light_field: true, ..ShaderFeatures::NONE };
        with_shader_features(features, || crate::rt_gi::with_lumen_screen_probes(true, || crate::rt_gi::with_lumen_probe_visibility(true, || {
            for on in [false, true] {
                let listing = lumen::speed::deferring_integrate(with(on, || crate::rt_gi::lumen_source(false, false)));
                assert_eq!(listing.contains(FACED), on);
                let shared = lumen::probe_share::source(&listing);
                assert_eq!((shared.contains("lg_face[lane] ="), shared.contains(FACED)), (on, false));
                for text in [&shared, &lumen::wide::source(&shared, 64)] {
                    crate::cache_visibility_test::validate(text);
                }
            }
        })));
    }

    /// The upsample on the processor down a slanted corner: one wall lit 1.0, the other 0.5, the
    /// half-resolution places every second pixel. By depth alone a pixel beside the corner takes
    /// up to half the other wall's light and the next one none; with the facing each takes its own.
    #[test]
    fn room_edge_light_leaves_no_beads_down_a_corner() {
        let wall = |x: i32, y: i32| usize::from(x as f32 > 20.0 + 0.11 * y as f32);
        let light = [1.0f32, 0.5];
        let normal = [[1.0f32, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let upsampled = |x: i32, y: i32, faced: bool| {
            let f = [(x as f32 + 0.5) * 0.5 - 0.5, (y as f32 + 0.5) * 0.5 - 0.5];
            let (base, fr) = ([f[0].floor() as i32, f[1].floor() as i32], [f[0] - f[0].floor(), f[1] - f[1].floor()]);
            let (mut sum, mut all) = (0.0, 0.0);
            for k in 0..4 {
                let o = [k & 1, k >> 1];
                let there = wall(2 * (base[0] + o[0]), 2 * (base[1] + o[1]));
                let dot: f32 = (0..3).map(|i| normal[wall(x, y)][i] * normal[there][i]).sum();
                let turn = if faced { dot.max(0.0).powi(6).max(TURNED) } else { 1.0 };
                let w = ((if o[0] == 1 { fr[0] } else { 1.0 - fr[0] }) * (if o[1] == 1 { fr[1] } else { 1.0 - fr[1] }) + 1e-4) * turn;
                sum += w * light[there];
                all += w;
            }
            sum / all
        };
        let off = |faced: bool| (4..200).flat_map(|y| (16..48).map(move |x| (x, y)))
            .map(|(x, y)| (upsampled(x, y, faced) / light[wall(x, y)] - 1.0).abs()).fold(0.0, f32::max);
        let (by_depth, with_facing) = (off(false), off(true));
        println!("a corner's worst pixel: {:.0} % off its wall by depth alone, {:.1} % with the facing", 100.0 * by_depth, 100.0 * with_facing);
        assert!(by_depth > 0.3 && with_facing < 0.05, "{by_depth} {with_facing}");
    }

    #[test]
    fn room_edge_light_is_off_until_named_and_its_composite_validates() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-edge"));
        for (rt_refine, guarded) in [(false, false), (true, false), (false, true), (true, true)] {
            let features = ShaderFeatures {
                rt_gi: true, rt_refine, surface_lighting: true, interior_pbr: true, interior_volumes: true,
                radiance_cache: true, light_field: true, ..ShaderFeatures::NONE
            };
            with_shader_features(features, || crate::rt_gi::with_lumen_screen_probes(guarded, || crate::rt_gi::with_lumen_probe_visibility(guarded, || {
                let off = with(false, crate::rt_composite::shader_source);
                assert!(!off.contains("rc_room_edge"));
                let source = with(true, crate::rt_composite::shader_source);
                assert!(source.contains("{ s = rc_room_edge(p, rel, n_up); }"));
                assert_eq!(source.contains("* re_w;"), !rt_refine, "the facing, once");
                assert_eq!(source.contains("if (lp_owned) {"), guarded);
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            })));
        }
    }
}
