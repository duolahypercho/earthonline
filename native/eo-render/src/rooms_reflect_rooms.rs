//! `--rooms-reflect-rooms` (off; lab toggle `rooms_reflect_rooms`): in an interior volume with
//! no probe slot (a home's room), a rough wall or ceiling reflects the room.
//!
//! Without it `look_light`'s environment there is `mix(sky, interior fallback, seal_sky)`, and
//! past `seal_sky` 0.5 no ray is traced for such a face (`lk_iv_skip_rt`; the comment there
//! expects a parallax cubemap, which only a volume with a probe slot has): the sky stays on
//! walls that cannot see it, with a hard line where `seal_sky` crosses 0.5.
//!
//! With it the composite takes that face's environment from the light gathered at the pixel
//! (what the diffuse light reads: the reflectance x E / pi), with weight `rrr_weight(seal_sky)`,
//! 0 at an open volume and 1 from 0.5 on, where the ray stops: the traced reflection below 0.5
//! goes over to the gathered light and nothing steps at 0.5. No ray is added. A raster shader
//! of the physical materials, which hands a skipped face nothing, hands its environment and
//! reflectance over, with D's alpha 0 so that the reflection pass still traces no ray for it.
//! Volumes with a probe slot, glass, people, floors and faces smoother than the skip's limit
//! keep their light bit for bit.

use std::borrow::Cow;

pub const SWITCHES: [&str; 2] = ["--rooms-reflect-rooms", "--no-rooms-reflect-rooms"];
const TOGGLE: &str = "rooms_reflect_rooms";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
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
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// Whether the shaders hold it: asked for, or a lab that may turn it on.
fn built() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// Whether this frame's composite does it.
pub fn active() -> bool {
    crate::lab::toggle_bool(TOGGLE, asked())
}

/// The composite's and the reflection's parts need the traced light's rough-lobe block and
/// the interior volumes.
fn applies(f: &crate::look::ShaderFeatures) -> bool {
    built() && f.surface_lighting && f.interior_volumes_active()
}

fn swap(s: &mut String, at: &str, to: &str) {
    assert_eq!(s.matches(at).count(), 1, "--rooms-reflect-rooms: missing or ambiguous `{at}`");
    *s = s.replacen(at, to, 1);
}

/// `look_light`'s G-buffer hook (rt_composite.rs `HOOK`): with the physical materials a face
/// the room rule skips keeps its environment and reflectance in C and D, and D's alpha 0.
pub(crate) fn hook(source: &str) -> Cow<'_, str> {
    if !built() {
        return Cow::Borrowed(source);
    }
    const COVERAGE: &str = "            let coverage = select(finish_ray_weight, 0., finish_skip_ray);\n";
    const AFTER: &str = "            rtg_d = vec4f(rtg_d.rgb * coverage, rtg_d.a);\n        }\n";
    let mut s = source.to_owned();
    swap(&mut s, COVERAGE, &format!("// sf:INTERIOR_VOLUMES&PHYSICAL_MATERIALS+\n            let rrr_c = rtg_c;\n            let rrr_d = rtg_d;\n// sf:PHYSICAL_MATERIALS+\n{COVERAGE}"));
    swap(&mut s, AFTER, "            rtg_d = vec4f(rtg_d.rgb * coverage, rtg_d.a);\n// sf:INTERIOR_VOLUMES&PHYSICAL_MATERIALS+\n            // (`--rooms-reflect-rooms`) the room rule's skip in a volume with no probe slot\n            if (lk_iv_skip_rt && !gc_wet_film && !rg_gl_skip && iv.seal_sky > 0.5 && iv_probe_min_of(iv, world.y).w < 0.0) {\n                rtg_c = rrr_c;\n                rtg_d = vec4f(rrr_d.rgb, 0.0);\n            }\n// sf:PHYSICAL_MATERIALS+\n        }\n");
    Cow::Owned(s)
}

/// The hook for a receiver's own module (cars, people, props). Cars and people are composed
/// without the interior volumes whatever the pass's features say: their `look_light` has no
/// `iv` and never sets `lk_iv_skip_rt`, so the plain hook is theirs.
pub(crate) fn receiver_hook<'a>(module: &str, source: &'a str) -> Cow<'a, str> {
    if module.contains("\n    let iv = iv_eval(world);\n") { hook(source) } else { Cow::Borrowed(source) }
}

/// The reflection pass: no ray for a face the hook marked (its D is no longer black).
pub(crate) fn reflection(source: String) -> String {
    let f = crate::look::shader_features();
    if !(applies(&f) && f.physical_materials) {
        return source;
    }
    let mut s = source;
    const AT: &str = "    let world = c.xyz + rr.cam.xyz;\n    var sea_up = vec3f(0., 1., 0.);\n";
    swap(&mut s, AT, "    let world = c.xyz + rr.cam.xyz;\n    // (`--rooms-reflect-rooms`) the composite gives this face the room's gathered light\n    if (gd.a == 0.0 && rt_iv_eval(world).seal_sky > 0.5) {\n        textureStore(rr_out_a, hp, vec4<f32>(0.0));\n        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));\n        return;\n    }\n    var sea_up = vec3f(0., 1., 0.);\n");
    s
}

/// The two functions the composite's block is made of.
pub(crate) const MIX: &str = "\n// (`--rooms-reflect-rooms`) 0 in an open volume, 1 from where the room rule stops the ray.\nfn rrr_weight(seal_sky: f32) -> f32 {\n    return clamp(2.0 * seal_sky, 0.0, 1.0);\n}\n// The share of the gathered light in the environment: `today` as without the switch.\nfn rrr_share(today: f32, gathered: f32, weight: f32) -> f32 {\n    return mix(today, gathered, weight);\n}\n";

pub(crate) fn composite(source: String) -> String {
    let f = crate::look::shader_features();
    if !applies(&f) {
        return source;
    }
    let mut s = source;
    let limit = if f.house_cycles_pbr { "select(0.10, 0.18, rel.y + look.cam_pos.y >= 0.0)" } else { "0.10" };
    let skipped = if f.physical_materials { "textureLoad(rc_gb_d, p, 0).a == 0.0" } else { "rc_skip_refl" };
    const READ: &str = "        var s = rc_value(vec4<f32>(0.0), 0.0);\n        var read_trace = fade > 0.0 && !rc_skip_refl;\n";
    swap(&mut s, READ, &format!(
        "        var rrr_w = 0.0;\n        if (fract(rc_view.restir.w * 0.5) > 0.25 && !is_glass && !is_person && in_iv > 0.0 && n_up.y < 0.70) {{\n            let rrr_rough = textureLoad(rc_gb_c, p, 0).a;\n            let rrr_iv = iv_eval(rel + look.cam_pos.xyz);\n            if (rrr_rough >= {limit} && iv_probe_min_of(rrr_iv, rel.y + look.cam_pos.y).w < 0.0\n                && (in_iv <= 0.5 || {skipped})) {{\n                rrr_w = rrr_weight(in_iv);\n            }}\n        }}\n        if (rrr_w >= 1.0) {{\n            rc_skip_refl = true;\n        }}\n{READ}"));
    const BROAD: &str = "        if (!is_glass && !rc_skip_refl && fade > 0. && broad.a > 0.) {
            let env = textureLoad(rc_gb_c, p, 0);
            let limit = rc_view.misc.y - 1.;
            if (limit > 0. && env.a >= max(0., limit - 0.10)) {
                let response = textureLoad(rc_gb_d, p, 0).rgb;
                let share = (1. - rc_ray_weight(env.a, limit)) * clamp(broad.a, 0., 1.);
                add += fade * share * (response * broad.rgb - env.rgb);
                any_term = true;
            }
        }
";
    swap(&mut s, BROAD, "        if (!is_glass && (!rc_skip_refl || rrr_w > 0.) && fade > 0. && broad.a > 0.) {
            let env = textureLoad(rc_gb_c, p, 0);
            let limit = rc_view.misc.y - 1.;
            var today = 0.;
            if (!rc_skip_refl && limit > 0. && env.a >= max(0., limit - 0.10)) {
                today = (1. - rc_ray_weight(env.a, limit)) * clamp(broad.a, 0., 1.);
            }
            let share = rrr_share(today, clamp(broad.a, 0., 1.), rrr_w);
            if (share > 0.) {
                let response = textureLoad(rc_gb_d, p, 0).rgb;
                add += fade * share * (response * broad.rgb - env.rgb);
                any_term = true;
            }
        }
");
    const TRACE: &str = "let trace_fraction = select(rc_ray_weight(gc.a, limit)";
    swap(&mut s, TRACE, "let trace_fraction = (1. - rrr_w) * select(rc_ray_weight(gc.a, limit)");
    s.push_str(MIX);
    s
}

#[cfg(test)]
mod tests;
