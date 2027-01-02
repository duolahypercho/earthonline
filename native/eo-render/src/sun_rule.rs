//! One sun shadow answer a pixel (both off by default).
//!
//! `--sun-footprint`: the traced sun (`--rt-shadows`, rt_shadow.wgsl) is chosen by how large
//! a thing is on screen (distance and lens together), not by metres:
//!  * its rays are fixed in screen space, so a still camera gets the same answer every frame;
//!  * where the half-resolution answer changes inside a few pixels and the sun's disc blurs
//!    the edge under `SHARP_PX` pixels, each full-resolution pixel is traced again (4 fixed rays,
//!    no history);
//!  * the ray's start stands off by half a pixel, not by a share of the distance;
//!  * it answers as far as the traced scene holds the casters for this sun.
//!
//! `--sun-one-answer`: one blocker darkens a pixel once. Where the far rings answer, the
//! skyline field's march (look_light.wgsl) and `--far-sun-shade`'s sweep stand down; the
//! screen's contact shadow and the shadow map are compared (the darker), not multiplied.

use std::sync::OnceLock;

pub const FOOTPRINT_SWITCHES: [&str; 2] = ["--sun-footprint", "--no-sun-footprint"];
pub const ONE_ANSWER_SWITCHES: [&str; 2] = ["--sun-one-answer", "--no-sun-one-answer"];

/// A penumbra under this many pixels is drawn at full resolution. A choice, not a measurement.
pub const SHARP_PX: f32 = 2.0;
/// A caster height the traced reach is fitted for, metres (estimate: most of the city is under it).
pub const CASTER_HEIGHT_M: f32 = 60.0;
/// The traced answer never ends nearer than the unswitched fade's end.
pub const MIN_REACH_M: f32 = 180.0;
/// Share of the reach where the traced answer starts to hand over to the map.
pub const FADE_SHARE: f32 = 0.85;

/// `--sun-clipmap`: the sun's pages (`--virtual-shadow-maps`) in levels chosen by the pixel's size.
pub const CLIPMAP_SWITCHES: [&str; 2] = ["--sun-clipmap", "--no-sun-clipmap"];

pub fn clipmap_on() -> bool {
    #[cfg(test)]
    if let Some(on) = CLIP_SCOPED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("sun_clipmap", *ON.get_or_init(|| requested(CLIPMAP_SWITCHES, std::env::args())))
}

#[cfg(test)]
thread_local! {
    pub(crate) static CLIP_SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Interior receivers only. This changes the compiled ray-hit and history shaders.
pub const DAYLIGHT_SWITCHES: [&str; 2] = ["--interior-daylight", "--no-interior-daylight"];

pub fn interior_daylight() -> bool {
    #[cfg(test)]
    if DAYLIGHT_TEST.get() { return true; }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(DAYLIGHT_SWITCHES, std::env::args()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static DAYLIGHT_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub fn accepts(arg: &str) -> bool {
    DAYLIGHT_SWITCHES.contains(&arg) || CLIPMAP_SWITCHES.contains(&arg) || FOOTPRINT_SWITCHES.contains(&arg) || ONE_ANSWER_SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(switches: [&str; 2], args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| switches.contains(&a.as_ref())).last().is_some_and(|a| a.as_ref() == switches[0])
}

pub fn footprint_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("sun_footprint", *ON.get_or_init(|| requested(FOOTPRINT_SWITCHES, std::env::args())))
}

pub fn one_answer_on() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("sun_one_answer", *ON.get_or_init(|| requested(ONE_ANSWER_SWITCHES, std::env::args())))
}

/// The clipmap level whose page texel is one pixel: page spans are 1.5 m doubling over
/// `LEVELS` levels, a page `interior` texels across (look_light.wgsl `lk_clip_shadow`).
/// None past the last level: the cascade answers.
pub fn clip_level(distance_m: f32, rad_per_px: f32, interior: u32) -> Option<u32> {
    let span = distance_m * rad_per_px * interior as f32;
    crate::virtual_shadow::CLIP_SPANS
        .iter()
        .position(|&width| span <= width)
        .map(|level| level as u32)
}

/// The penumbra's width in pixels: the sun's disc from a blocker `blocker_m` off, seen at
/// view depth `vd_m` by a lens of `rad_per_px` (rt_shadow.wgsl `rs_penumbra_px`).
pub fn penumbra_px(blocker_m: f32, vd_m: f32, rad_per_px: f32) -> f32 {
    let disc = (0.5 * (eo_look::penumbra::SUN_DIAMETER_DEG as f32).to_radians()).tan() * 2.0;
    blocker_m * disc / (vd_m * rad_per_px).max(1e-6)
}

/// (fade start, fade end) of the traced answer for a traced scene of `scene_radius_m` and a key
/// whose sine of altitude is `sin_alt`: a receiver there still has its casters in the scene.
pub fn traced_fade(scene_radius_m: f32, sin_alt: f32) -> (f32, f32) {
    let s = sin_alt.clamp(0.02, 0.999);
    let shadow_length = CASTER_HEIGHT_M * (1.0 - s * s).sqrt() / s;
    let end = (scene_radius_m - shadow_length).max(MIN_REACH_M).min(scene_radius_m.max(MIN_REACH_M));
    (end * FADE_SHARE, end)
}

#[cfg(test)]
thread_local! {
    static SCOPED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(src: &str) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    }

    #[test]
    fn interior_daylight_is_opt_in_and_reversible() {
        let [on, off] = DAYLIGHT_SWITCHES;
        assert!(accepts(on) && accepts(off));
        assert!(!requested(DAYLIGHT_SWITCHES, std::iter::empty::<&str>()));
        assert!(requested(DAYLIGHT_SWITCHES, [off, on].into_iter()));
        assert!(!requested(DAYLIGHT_SWITCHES, [on, off].into_iter()));
    }

    #[test]
    fn interior_daylight_kernels_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::{rt_gi, rt_shadow};
        DAYLIGHT_TEST.set(true);
        for light_field in [false, true] {
            let f = ShaderFeatures {
                rt_shadows: true, rt_gi: true, interior_volumes: true,
                rt_refine: light_field, light_field, interior_pbr: true, surface_lighting: light_field,
                dynamic_lighting: light_field, enclosed_light: light_field, radiance_cache: light_field,
                ..ShaderFeatures::NONE
            };
            with_shader_features(f, || {
                let shadow = rt_shadow::shader_source();
                assert!(shadow.contains("let stratum = select("));
                valid(&shadow);
                valid(&crate::rt_composite::shader_source());
                let gi = rt_gi::shader_source();
                assert_eq!(gi.contains("fn rt_cloth_daylight("), light_field);
                assert!(gi.contains("let room_history"));
                valid(&gi);
                crate::lab::with_lab(|| {
                    valid(&rt_gi::lumen_source(true, false));
                    valid(&rt_gi::lumen_source(false, false));
                });
            });
        }
        let f = ShaderFeatures {
            interior_volumes: true, aaa_buildings: crate::look::AAA_ALL, lx_bits: u32::MAX,
            camera: true, cinematic: true, hyper_tonemap: true, ..ShaderFeatures::NONE
        };
        with_shader_features(f, || {
            use crate::pbr_pipeline::{BIT_HEX_TILING, BIT_SCAN_COLOUR, with_mask};
            with_mask(BIT_HEX_TILING | BIT_SCAN_COLOUR, || {
                valid(&crate::look::city_shader_source());
                valid(&crate::look::city_shader_source_far());
            });
            crate::lumen_haze::with_launched(true, || {
                for rooms in [false, true] {
                    crate::room_air::with(rooms, || {
                        let prev = crate::agx::TEST_GLOBAL.replace(Some(false));
                        let post = crate::cine_post::shader_source();
                        assert_eq!(post.contains("fn cam_room_agx"), rooms);
                        assert_eq!(post.contains("cam_room_agx(xr)"), rooms);
                        valid(&post);
                        crate::agx::TEST_GLOBAL.set(Some(true));
                        let global = crate::cine_post::shader_source();
                        crate::agx::TEST_GLOBAL.set(prev);
                        assert!(global.contains("fn agx_linear"));
                        assert!(!global.contains("fn cam_room_agx"));
                        valid(&global);
                        valid(&crate::sky::resolve_source(&crate::look::look_common_source()));
                    });
                }
            });
        });
        DAYLIGHT_TEST.set(false);
    }

    /// The city shader and the far layer's, as `--aaa-buildings` with the far rings compiles them.
    fn city(on: bool) -> [String; 2] {
        SCOPED.set(Some(on));
        let f = crate::look::ShaderFeatures { aaa_buildings: crate::look::AAA_ALL, lx_bits: u32::MAX, cinematic: true, ..crate::look::ShaderFeatures::NONE };
        let src = crate::look::with_shader_features(f, || [crate::look::city_shader_source(), crate::look::city_shader_source_far()]);
        SCOPED.set(None);
        src
    }

    #[test]
    fn validate_one_darkening_only() {
        let march = "&& kv.x > 0.02 && nl > 0.01 && dot(ng, l) > 0.02 && sf_ring < 1.0)";
        let contact = "vec3<f32>(min(sun_vis, contact_vis), cloud_t, 1.0)";
        let product = "vec3<f32>(sun_vis, cloud_t, contact_vis)";
        for (off, on) in city(false).iter().zip(city(true)) {
            assert!(off.contains(product) && !off.contains(march) && !off.contains("fn lk_far_cover("));
            assert!(on.contains(contact) && !on.contains(product), "compared, not multiplied");
            assert!(on.contains(march) && on.contains("fn lk_far_cover("), "the march stands down under the rings");
            assert!(!on.contains("// sf:"));
            valid(&on);
        }
    }
}

#[cfg(test)]
mod choice_tests {
    use super::*;

    #[test]
    fn the_last_switch_wins() {
        assert!(!requested(FOOTPRINT_SWITCHES, ["--sun-one-answer"].into_iter()));
        assert!(requested(FOOTPRINT_SWITCHES, ["--sun-footprint"].into_iter()));
        assert!(!requested(FOOTPRINT_SWITCHES, ["--sun-footprint", "--no-sun-footprint"].into_iter()));
    }

    #[test]
    fn the_level_follows_the_pixel_not_the_distance() {
        let rad = |fov_deg: f32, rows: f32| 2.0 * (0.5 * fov_deg.to_radians()).tan() / rows;
        // a near pixel is finer than the finest page: level 0
        assert_eq!(clip_level(1.0, rad(60.0, 1080.0), 1016), Some(0));
        // farther or wider asks coarser; a longer lens or 4K asks finer
        let wide = clip_level(20.0, rad(60.0, 1080.0), 1016).unwrap();
        assert!(clip_level(40.0, rad(60.0, 1080.0), 1016).unwrap() == wide + 1);
        assert!(clip_level(20.0, rad(15.0, 1080.0), 1016).unwrap() < wide);
        assert!(clip_level(20.0, rad(60.0, 2160.0), 1016).unwrap() < wide);
        assert_eq!(clip_level(2000.0, rad(60.0, 1080.0), 1016), None);
    }

    #[test]
    fn the_level_stays_inside_the_resident_sun_table() {
        // At this lens and page size, distance in metres equals the requested page span.
        let level = |t: f32| clip_level(1.5 * t.exp2(), 1. / 1024., 1024);
        for t in [-1., -0.25, -0.125, 0.] {
            assert_eq!(level(t), Some(0));
        }
        for index in 0..6 {
            let t = index as f32;
            assert_eq!(level(t), Some(index));
            assert_eq!(level(t + 0.1), (index < 5).then_some(index + 1));
        }
        assert_eq!(clip_level(48.001, 1. / 1024., 1024), None);
        assert_eq!(level(6.), None);
    }

    /// The city shader reads the clipmap's levels only with the switch, and both forms validate.
    #[test]
    fn validate_the_clipmap_receivers() {
        use wgpu::naga;
        assert_eq!(crate::look::LX_CLIP, 85, "look_light.wgsl and virtual_shadow.wgsl read these rows by number");
        for on in [false, true] {
            CLIP_SCOPED.set(Some(on));
            let f = crate::look::ShaderFeatures { virtual_shadow_maps: true, lx_bits: u32::MAX, ..crate::look::ShaderFeatures::NONE };
            let src = crate::look::with_shader_features(f, crate::look::city_shader_source);
            CLIP_SCOPED.set(None);
            assert_eq!(src.contains("fn lk_clip_shadow("), on);
            assert_eq!(src.contains("look.lx[88u + i / 16u]"), on);
            assert!(!src.contains("// sf:"));
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
    }

    #[test]
    fn a_long_lens_and_a_near_pixel_ask_for_the_same_detail() {
        let rad = |fov_deg: f32, rows: f32| 2.0 * (0.5 * fov_deg.to_radians()).tan() / rows;
        // an eave 0.5 m over its wall, 100 m off: sharp through either lens at 1080 rows
        assert!(penumbra_px(0.5, 100.0, rad(60.0, 1080.0)) < SHARP_PX);
        assert!(penumbra_px(0.5, 100.0, rad(15.0, 1080.0)) < SHARP_PX);
        // a tower's edge 200 m off: soft near the eye, sharp kilometres away
        assert!(penumbra_px(200.0, 50.0, rad(60.0, 1080.0)) > SHARP_PX);
        assert!(penumbra_px(200.0, 2000.0, rad(60.0, 1080.0)) < SHARP_PX);
        // the same pixel size (half the field's tangent, twice the depth) gives the same answer
        let wide = penumbra_px(3.0, 40.0, rad(60.0, 1080.0));
        let long = penumbra_px(3.0, 80.0, rad(60.0, 1080.0) * 0.5);
        assert!((wide - long).abs() < 1e-4);
    }

    #[test]
    fn the_traced_reach_follows_the_sun_and_the_scene() {
        let at = |alt: f32| traced_fade(420.0, alt.to_radians().sin()).1;
        assert!(at(60.0) > at(30.0) && at(30.0) > at(20.0));
        assert!(at(60.0) > 380.0 && at(60.0) <= 420.0);
        assert_eq!(at(2.0), MIN_REACH_M);
        let (a, b) = traced_fade(420.0, 0.8);
        assert!(a < b && a > MIN_REACH_M);
    }
}
