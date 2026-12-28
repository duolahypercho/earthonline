//! `--true-sources` (off; lab toggle `true_sources`), the rooms' share of the owner's rule that
//! nothing glows by itself: a surface gives back the light that reaches it, and only a lamp, a
//! screen or a flame adds its own. In the rooms seen through windows and in the shop bays this
//! takes out the flat fill under the lamps, the floors under dark colours, the day colour emitted
//! as light, the painted sky on the glass at dusk, the glow of a closed shop and the painted
//! glints; indoors it takes out the volumes' ambient floor. Without the switch every text is as
//! before.
//! `lights_out` is on the rooms' real lamps in the shaders themselves (`look.sources.x`), never on
//! a term this file takes out: with the switch off those still show in that test.
#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// The light branch's switch (true_sources.rs).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    crate::true_sources::on()
}

/// Each old term of rooms.wgsl and what stands in its place: the lamps' own part stays.
const ROOMS: &[(&str, &str)] = &[
    // the flat share under every lamp-lit surface
    ("shell.rgb * (0.10 + night_lm * 1.45)", "shell.rgb * (night_lm * 1.45)"),
    ("cc.rgb * (0.10 + card_lm * 1.45)", "cc.rgb * (card_lm * 1.45)"),
    ("cc.rgb * (0.16 + card_lm * 1.98)", "cc.rgb * (card_lm * 1.98)"),
    ("who.alb * (0.10 + lm * 1.45)", "who.alb * (lm * 1.45)"),
    ("who.alb * (0.16 + lm * 1.98)", "who.alb * (lm * 1.98)"),
    // the floor under dark colours in halls and shop windows
    ("night_base = max(night_col, day_alb * 0.34 + vec3<f32>(0.08));", "night_base = night_col;"),
    // a sky painted on the glass at dusk (the glass's own reflection draws the sky)
    ("night_out = night_out * (0.76 - 0.30 * tw_fres) + tw_sky * tw_fres * env.x;", "night_out = night_out * (0.76 - 0.30 * tw_fres);"),
    // the day colour emitted as light
    ("(day_alb * 0.14 + lamp_tint", "(lamp_tint"),
    ("(day_alb * 0.035 + lamp_tint", "(lamp_tint"),
    ("o.night = o.night + min(room.day * vec3<f32>(0.18, 0.16, 0.13), vec3<f32>(0.26)) * (1.0 - fresnel) * day_w;", ""),
    // a closed shop's glow
    ("lit = select(0.46, 0.0, vacant);", "lit = 0.0;"),
    ("lit = select(select(0.46, 0.74, SF_PHOTOREAL), 0.0, vacant);", "lit = 0.0;"),
];

/// The same for the shop bays: a painted floor under the bar's back and painted glints.
const SHOP: &[(&str, &str)] = &[
    ("strip * SR_STRIP + 0.02;", "strip * SR_STRIP;"),
    ("gd.a * SR_GLINT * 1.6 + ", ""),
    ("glow = gd.a * SR_GLINT;", "glow = 0.0;"),
    ("gd.a * SR_GLINT);", "0.0);"),
];

fn apply(mut source: String, table: &[(&str, &str)]) -> String {
    if on() {
        for (old, new) in table {
            // (a build whose rooms draw no people of their own has neither of their lines)
            if old.starts_with("who.") && !source.contains("who.night") {
                continue;
            }
            assert!(source.contains(old), "--true-sources: {old}");
            source = source.replace(old, new);
        }
    }
    source
}

pub(crate) fn rooms(source: String) -> String {
    apply(source, ROOMS)
}

pub(crate) fn shop_rooms(source: String) -> String {
    apply(source, SHOP)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn forced<R>(value: bool, body: impl FnOnce() -> R) -> R {
        let was = FORCED.replace(Some(value));
        let out = body();
        FORCED.set(was);
        out
    }

    #[test]
    fn true_sources_leaves_the_texts_alone_until_named() {
        let text = crate::wgsl!("rooms.wgsl").to_string();
        assert_eq!(forced(false, || rooms(text.clone())), text);
    }

    #[test]
    fn true_sources_takes_every_painted_light_out_of_the_rooms() {
        forced(true, || {
            let text = rooms(crate::wgsl!("rooms.wgsl").to_string());
            for gone in ["(0.10 + ", "(0.16 + card", "(0.16 + lm", "day_alb * 0.34", "day_alb * 0.14 + lamp", "day_alb * 0.035", "tw_sky * tw_fres", "room.day * vec3<f32>(0.18", "select(0.46"] {
                assert!(!text.contains(gone), "{gone}");
            }
            let shop = shop_rooms(crate::wgsl!("shop_rooms.wgsl").to_string());
            assert!(!shop.contains("SR_GLINT *") && !shop.contains("SR_GLINT)") && !shop.contains("+ 0.02;"));
        });
    }

    /// With `lights_out` 1 every lamp of these rooms is zero: the factor is where each is made.
    #[test]
    fn true_sources_lights_out_reaches_every_room_lamp() {
        let rooms = crate::wgsl!("rooms.wgsl");
        assert_eq!(rooms.matches("light_rad = light_rad * (1.0 - look.sources.x);").count(), 2);
        assert!(rooms.contains("return rm_lamp_hue(seed, office, shop, lobby) * (1.0 - look.sources.x);"));
        assert!(rooms.contains("return c / max(c.r, max(c.g, c.b)) * (1.0 - look.sources.x);"));
        // (the two sums, the two lamp colours, the two window-rule rooms, the lantern, the screen)
        assert_eq!(rooms.matches("(1.0 - look.sources.x)").count(), 8);
        assert_eq!(crate::wgsl!("shop_rooms.wgsl").matches("(1.0 - look.sources.x)").count(), 4);
    }

    /// The irradiance on a floor or wall point from a window in the far wall (x = 0): a sum over
    /// 40 x 40 patches of it, the sky behind it of radiance 1.
    fn through_window(at: glam::Vec3, normal: glam::Vec3) -> f32 {
        let mut sum = 0.0;
        for i in 0..40 {
            for j in 0..40 {
                let p = glam::Vec3::new(0.0, 0.9 + 1.4 * (j as f32 + 0.5) / 40.0, 1.0 + 2.0 * (i as f32 + 0.5) / 40.0);
                let d = p - at;
                let r2 = d.length_squared();
                let w = d / r2.sqrt();
                sum += normal.dot(w).max(0.0) * (-w.x).max(0.0) / r2 * (1.4 / 40.0) * (2.0 / 40.0);
            }
        }
        sum
    }

    /// `lf_inside` mirrored on eight probes round a point: the valid ones' own light, weighted
    /// trilinearly and made whole again, and never the ambient the target held before.
    fn feed(at: glam::Vec3, spacing: f32, valid: impl Fn(usize) -> bool, light: impl Fn(glam::Vec3) -> f32) -> (f32, f32) {
        let base = (at / spacing).floor();
        let f = at / spacing - base;
        let (mut sum, mut known) = (0.0, 0.0);
        for k in 0..8usize {
            let c = glam::Vec3::new((k & 1) as f32, (k >> 1 & 1) as f32, (k >> 2) as f32);
            let w = glam::Vec3::select(c.cmpgt(glam::Vec3::ZERO), f, 1.0 - f);
            let w = w.x * w.y * w.z;
            if valid(k) {
                sum += w * light((base + c) * spacing);
                known += w;
            }
        }
        (if known > 0.0 { sum / known } else { 0.0 }, known)
    }

    #[test]
    fn true_sources_a_closed_room_without_a_lamp_is_exactly_black() {
        let at = glam::Vec3::new(2.3, 0.0, 1.7);
        for missing in [0, 3, 8] {
            let (light, known) = feed(at, 1.0, |k| k >= missing, |_| 0.0);
            assert_eq!(light, 0.0);
            // what the old rule put there: the sky-derived ambient over the share not known
            let old = 0.4 * (1.0 - known);
            assert_eq!(old > 0.0, missing > 0);
        }
    }

    #[test]
    fn true_sources_a_window_room_averages_within_15_percent_of_the_reference_sum() {
        let up = glam::Vec3::Y;
        // (with half-metre probes; the far point is 17 % low, and coarser probes are worse)
        let mut mean = 0.0;
        for at in [glam::Vec3::new(2.2, 0.05, 1.6), glam::Vec3::new(2.8, 0.05, 2.4), glam::Vec3::new(3.4, 0.05, 1.2)] {
            let truth = through_window(at, up);
            // half-metre probes, the two below the floor unknown
            let (light, _) = feed(at, 0.5, |k| k >> 1 & 1 == 1, |p| through_window(p.max(glam::Vec3::splat(0.05)), up));
            println!("at {at}: the sum {truth:.4}, the feed {light:.4}, {:+.0} %", 100.0 * (light / truth - 1.0));
            assert!((light / truth - 1.0).abs() < 0.2, "{light} {truth}");
            mean += (light / truth - 1.0) / 3.0;
        }
        assert!(mean.abs() < 0.15, "{mean}");
    }

    /// Grass under a clear high sun, a share of the sunlit grass: a sky that is 12 % of the light
    /// on open level ground (ASSUMED, a clear noon's diffuse share), the crown's measured share of
    /// sun and sky through it, and the sky round it. In a building's shade that hides a fifth of
    /// the sky, and under one dense street crown that hides 60 % of it (both ASSUMED).
    #[test]
    fn true_sources_a_crown_passes_its_measured_share_of_the_sky() {
        let [a, b] = crate::canopy::BEAM_TRANSMISSIVITY_IN_LEAF;
        let t = 0.033f64;
        assert!((t - 0.5 * (a + b)).abs() < 1e-9);
        assert!(crate::wgsl!("rt_scene.wgsl").contains("const RT_CROWN_SKY: f32 = 0.033;"));
        let (sky, sun) = (0.12, 0.88);
        let open_shade = 0.8 * sky;
        let cover = 0.6;
        let under = (1.0 - cover) * sky + cover * t * sky + t * sun;
        println!("open shade {:.1} %, under a crown {:.1} % of sunlit grass", 100.0 * open_shade, 100.0 * under);
        assert!((0.08..=0.12).contains(&open_shade) && (0.05..=0.10).contains(&under));
    }

    #[test]
    fn true_sources_city_shader_validates() {
        for on in [false, true] {
            let source = forced(on, crate::look::city_shader_source);
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        }
    }
}
