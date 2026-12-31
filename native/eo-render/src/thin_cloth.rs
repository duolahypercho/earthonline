//! `--thin-cloth-light` (off; lab toggle `thin_cloth_light`, per cent): a curtain takes light from
//! behind and lets part of it through.
//!
//! A sheet of cloth was drawn as a board: lit by what falls on the side that is seen, dark where
//! only the window behind it is bright. The screen probes (`--lumen`) look the whole way round a
//! point, but the rays that go behind the sheet started before it and met the sheet itself.
//!
//! With the switch those rays start behind the sheet, so they find the sky, the street or the room
//! that is there, and the gather adds their irradiance on the sheet's back times
//! through / back: its diffuse transmittance over its diffuse reflectance. The drawn colour then
//! gives the light its tint, as a dyed thread does. Where a pixel refuses its probes, every second
//! of its eight rays goes behind the sheet instead. No ray more, but one towards the sun where it
//! stands behind the sheet. The light goes through the gather's own averages, as all other light.
//!
//! Which materials are thin cloth, and how much each lets through, is data: an item's provenance
//! names them (`thinCloth`), with measured numbers and their source. The G-buffer carries the ratio
//! above a roughness of 1, which every reader takes as fully rough.
//!
//! With `--interior-daylight`, traced hits also carry transmitted sun and sky back into the room
//! (rt_scene.wgsl `rt_cloth_daylight`). The visible sheet still receives its back light here.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--thin-cloth-light", "--no-thin-cloth-light"];
const TOGGLE: &str = "thin_cloth_light";
/// A material's `thin_absorption` holds -(TAG + ratio) (brushed.wgsl's tags end at -261).
const TAG: f32 = 512.;
/// The most a sheet's transmittance may be over its reflectance. An open weave reaches 2.8, which
/// shows things through it and is no even sheet.
const MOST: f32 = 2.;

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

/// Asked for, or a lab that may turn it on: the materials carry their ratio.
fn wanted() -> bool {
    #[cfg(test)]
    let lab = FORCED.get().is_none() && crate::lab::enabled();
    #[cfg(not(test))]
    let lab = crate::lab::enabled();
    asked() || lab
}

/// The G-buffer and the gather hold it.
fn built() -> bool {
    let f = crate::look::shader_features();
    wanted() && f.rt_gi && f.surface_lighting && !f.path_trace && crate::rt_gi::lumen::isolated::enabled()
}

/// How much of the light behind the sheet comes through, per cent of the measured share; 0: as
/// without the switch.
pub fn percent() -> u32 {
    if !built() {
        return 0;
    }
    crate::lab::toggle_u32(TOGGLE, if asked() { 100 } else { 0 }).min(200)
}

/// What the card reads: added to `RtWaterParams::lamps[2]`, above rooms_traced_light.rs's 4 bits.
pub(crate) fn card_word() -> u32 {
    percent() << 4
}

/// Marks a material as thin cloth with these shares of the light that falls on it. Opaque
/// materials alone: a blended one lets through what stands behind it already.
pub fn mark(material: &mut crate::authored::GpuMaterial, through: f32, back: f32) {
    use crate::authored::{F_BLEND, F_GLASS};
    if wanted() && through > 0. && back > 0. && through + back <= 1. && material.flags & (F_BLEND | F_GLASS) == 0 {
        material.thin_absorption = -(TAG + (through / back).min(MOST));
    }
}

const HOOK_AT: &str = "// sf:RT_SHADOWS+\n        rtg_k = lk_rt_k;\n";

/// The G-buffer hook (rt_composite.rs `HOOK`): thin cloth's ratio above the roughness.
pub(crate) fn hook(mut s: String) -> String {
    if built() {
        swap(&mut s, HOOK_AT, &format!("        // (`--thin-cloth-light`; thin_cloth.rs)
        if (m.thin_absorption <= -512.0 && m.thin_absorption >= -514.0) {{
            rtg_c = vec4<f32>(rtg_c.rgb, 1.0 + 0.25 * (-512.0 - m.thin_absorption));
        }}
{HOOK_AT}"));
    }
    s
}

const HELPERS: &str = "
// (`--thin-cloth-light`; thin_cloth.rs) What the sheet at a pixel lets through over what it sends
// back; 0: no thin cloth there, or none of it asked for.
fn tl_ratio(px: vec2i) -> f32 {
    let a = textureLoad(rt_gb_finish, px, 0).a;
    return select(0., (a - 1.) * 4. * f32((u32(rt_water.lamps.z + .5) >> 4u) & 4095u) * .01, a > 1.002);
}
// The ray at hand starts behind the sheet that is drawn: the screen shows nothing of its way.
var<private> tl_behind: bool;
";

/// The sun's irradiance on a face `n` whose rays start at `o`.
const SUN: &str = "
fn tl_sun(o: vec3f, n: vec3f) -> vec3f {
    let l = look.key_dir.xyz;
    let nl = dot(n, l);
    if (!(nl > 0. && look.sun.y > -.04 && look.key_dir.w > 0.)) { return vec3f(0.); }
    return look.key.xyz * (nl * rt_sun_visible(o, l, rt.fwd.w) * rt_solar_transmission());
}
";

const SCREEN: &str = "fn lumen_trace_screen(eye_origin: vec3f, direction: vec3f, t_max: f32, jitter: f32) -> LumenScreenHit {\n";
const TRACED: &str = "    let d = lp_direction(gid.xy % 8u);\n";
const ORIGIN: &str = "    let o = world + n * (";
/// The receiver's own integral; the second form where a blocked probe may drop out (probe_rest.rs, in every lab).
const STENCILS: [&str; 2] = ["stencil", "lp_used(stencil)"];
const PROPOSALS: &str = "    var multi_total = vec4f(0.);\n";
const PROPOSAL: &str = "        let multi_u = rt_isolated_stratum(multi_base, multi_index);\n";
const GUIDED: &str = "rt_sample_guided(n, g_alpha, u_main, u_aux.y)";
const LIT: &str = "    let y = lk_luma(irr);\n";

/// The composed probe source, the trace's or the gather's, after every other edit of it.
pub(crate) fn specialize(mut s: String) -> String {
    if !built() {
        return s;
    }
    if s.contains(SCREEN) {
        swap(&mut s, SCREEN, &format!("{SCREEN}    if (tl_behind) {{ return ls_reject(2u); }}\n"));
    }
    s.push_str(HELPERS);
    if s.contains(TRACED) {
        // the probe's rays: `d` is known where the origin is made
        let from = s.find("fn rt_trace(").expect("the probe trace");
        let at = from + s[from..].find(ORIGIN).expect("the probe ray's origin");
        s.replace_range(at..at + ORIGIN.len(), "    tl_behind = tl_ratio(px) > 0. && dot(d, n) < 0.;
    let o = world + select(n, -n, tl_behind) * (");
        return s;
    }
    s.push_str(SUN);
    // a receiver that takes its probes: their other half, against the sheet's back
    let accepted = |with: &str| format!("    let result = lp_integral({with}, n, normalize(-c), roughness);\n");
    let with = STENCILS.into_iter().find(|w| s.contains(&accepted(w))).unwrap_or(STENCILS[0]);
    swap(&mut s, &accepted(with), &format!("    var result = lp_integral({with}, n, normalize(-c), roughness);
    let tl_r = tl_ratio(pixel);
    if (tl_r > 0.) {{
        let behind = lp_integral({with}, -n, normalize(-c), roughness).irradiance + tl_sun(lp_origin(c, -n, depth), -n);
        result.irradiance += behind * tl_r;
        result.angular += vec2f(lk_luma(behind) * tl_r);
    }}
"));
    // one that refuses them: each second ray of its own goes behind
    swap(&mut s, PROPOSALS, &format!("{PROPOSALS}    let tl_r = tl_ratio(px);\n"));
    swap(&mut s, PROPOSAL, &format!("{PROPOSAL}        let tl_back = tl_r > 0. && (multi_index & 1u) == 1u;
        tl_behind = tl_back;
        let o = select(o, 2. * world - o, tl_back);
        let n = select(n, -n, tl_back);
"));
    if s.contains(GUIDED) {
        // the lobe is the front's
        swap(&mut s, GUIDED, "rt_sample_guided(n, select(g_alpha, vec4f(0., 1., 0., 0.), tl_back), u_main, u_aux.y)");
    }
    swap(&mut s, LIT, &format!("    if (tl_r > 0.) {{
        irr *= select(2., 2. * tl_r, tl_back);
        open *= select(2., 0., tl_back);
        if (multi_index == 1u) {{ irr += tl_sun(o, n) * (f32(RT_ISOLATED_RAYS) * tl_r); }}
    }}
{LIT}"));
    s
}

const CULLED: &str = "        if (gn.a < .25 || all(n == previous)) { continue; }\n";

/// lumen/probe_cull.wgsl: a receiver on thin cloth reads a probe's every direction.
pub(crate) fn cull(text: &str) -> String {
    let mut s = text.to_owned();
    if built() {
        swap(&mut s, CULLED, &format!("        if (gn.a >= .25 && tl_ratio(min(vec2i(hp) * 2, vec2i(rt.size.zw) - 1)) > 0.) {{ bits = vec2u(0xffffffffu); continue; }}\n{CULLED}"));
    }
    s
}

#[cfg(test)]
mod tests;
