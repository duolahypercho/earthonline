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
