//! `--true-lamp-air`: the lamps light the air that is there.
//!
//! The lit fog (lit_fog.wgsl) adds the weather's veil to the air the lamps
//! light whenever the weather sees less far than a clear day: the look's range
//! fog, 95 % at its far distance (about 5 km on a damp evening). That law is
//! a picture's distance haze, and in a damp or a sun-and-rain weather, whose
//! visibility is within a fifth of clear air's, it put 0.6 /km of fog
//! droplets (HG 0.9, a hard forward glow) over the street's own 0.3 /km of
//! haze: lamps behind a crowd washed it white and stood a veil on the walls.
//! With the switch the veil counts for the lamps only as far as the weather
//! really shortens the view (`droplets_share`): all of it in fog, drizzle and
//! rain, none in damp air. What is left is the street haze, with its grains'
//! wider and weaker lobe. The picture's own distance haze is not touched.
//!
//! The pass's text is patched only with the switch on or in the lab. Lab
//! toggle `true_lamp_air` (percent).

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--true-lamp-air", "--no-true-lamp-air"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]))
}

pub(crate) fn compiled() -> bool {
    launched() || crate::lab::enabled()
}

/// The share of the weather's veil that is droplets the lamps light, by the
/// weather's visibility over clear air's: none within a fifth of clear (damp
/// 0.81, sun and rain 0.80), all from two thirds down (light rain 0.66,
/// drizzle 0.56, rain and fog 0.47).
pub fn droplets_share(vis_far: f64) -> f64 {
    ((0.795 - vis_far / eo_sky::weather::CLEAR.vis_far) / (0.795 - 0.665)).clamp(0.0, 1.0)
}

/// `atmo_g.w`'s bits 9 to 12: how much of the veil is taken from the lamps' air, in fifteenths.
pub(crate) fn code(vis_far: f64) -> f32 {
    let strength = crate::lab::toggle_u32("true_lamp_air", if launched() { 100 } else { 0 }).min(100) as f64 / 100.0;
    ((1.0 - droplets_share(vis_far)) * strength * 15.0).round() as f32 * 512.0
}

const VEIL: &str = "        s = s + (3.0 / max(skyu.atmo3.w, 1.0)) * skyu.atmo3.x * veil_k;";
const VEIL_PATCH: &str = "        // (`--true-lamp-air`, lamp_air.rs) less the share that is no droplets\n        let cut = f32((u32(max(skyu.atmo_g.w, 0.0) + 0.5) >> 9u) & 15u) / 15.0;\n        s = s + (3.0 / max(skyu.atmo3.w, 1.0)) * skyu.atmo3.x * veil_k * (1.0 - cut);";

/// lit_fog.wgsl with the veil's share (`on`), or as it is.
pub(crate) fn patch(text: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(text);
    }
    debug_assert!(text.contains(VEIL), "lit_fog.wgsl lost the true-lamp-air anchor");
    Cow::Owned(text.replacen(VEIL, VEIL_PATCH, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sky::Kind;
    use eo_sky::weather::preset;

    #[test]
    fn true_lamp_air_leaves_fog_and_rain_and_takes_the_veil_from_damp_air() {
        for k in [Kind::Fog, Kind::Drizzle, Kind::LightRain, Kind::Rain, Kind::HeavyRain, Kind::Storm] {
            assert_eq!(droplets_share(preset(k).profile.vis_far), 1.0, "{k:?}");
        }
        for k in [Kind::Damp, Kind::SunRain, Kind::Overcast, Kind::Clear] {
            assert_eq!(droplets_share(preset(k).profile.vis_far), 0.0, "{k:?}");
        }
        let raw = crate::wgsl!("lit_fog.wgsl");
        assert_eq!(patch(raw, false), raw);
        assert_eq!(raw.matches(VEIL).count(), 1);
    }

    /// The film's last shot (18:24, damp): the extinction the lamps lit, per km, and what their
    /// light toward an eye looking at them is per metre of it, before and after.
    #[test]
    fn true_lamp_air_numbers_at_the_ferry_building() {
        let mut f = eo_look::LookFrame::new(18.4);
        let w = preset(Kind::Damp);
        eo_sky::apply(&mut f, &eo_sky::Conditions { hour: 18.4, weather: w, moon_day: 0.0 });
        let veil = 3000.0 / f.aerial.far;
        let street = eo_sky::lit_fog::street_haze_ext_per_km(w.profile.lamp_haze, 0.0);
        let clear = eo_sky::photo::SF_AEROSOL_EXT_PER_KM;
        let (before, after) = (veil + street + clear, street + clear);
        let hg = |g: f64, c: f64| (1.0 - g * g) / (4.0 * std::f64::consts::PI * (1.0 + g * g - 2.0 * g * c).powf(1.5));
        let grains = (street + clear) / before;
        let lobe = |share: f64| (share * hg(0.75, 1.0) + (1.0 - share) * hg(0.9, 1.0).min(10.5)).min(10.5);
        let gain = (before * lobe(grains)) / (after * lobe(1.0));
        println!("far {:.0} m: before {before:.2} /km (veil {veil:.2}, haze {street:.2}), after {after:.2} /km; forward glow down {gain:.1} x", f.aerial.far);
        assert!(after < 0.45 && before > 2.0 * after && gain > 4.0, "{before} {after} {gain}");
    }

    #[test]
    fn true_lamp_air_lit_fog_validates() {
        crate::lab::with_lab(|| {
            let src = crate::lit_fog::shader_source();
            assert!(src.contains("(1.0 - cut)"));
            let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        });
    }
}
