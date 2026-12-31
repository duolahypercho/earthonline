//! (`--drop-replaced-light`) The city's shaders without the light the traced light replaces,
//! and the small pass's that works out that light alone (engine10 reports/old-light-design.md).
//!
//! `look_light` works out an indirect diffuse (`indirect_d + bounce`) and an environment
//! reflection (`indirect_s`), puts them into the colour and writes the same amounts to A and C
//! of the G-buffer, where the composite takes them out again. A **near** shader has them zero
//! just before `lit` is summed, so the compiler drops what led to them.
//!
//! Every stage after the sum is `colour = colour x t + something without old light`, so what
//! the old light would have become is the old light times the product of the t's. The near
//! shader hands that product over in A.rgb, negative (the composite counts it as 0), and in
//! C.r for the lists that drop C. The **old** shader, run by the small pass over the pixels
//! that keep something, works out `indirect_d + bounce` and `indirect_s` as before and adds
//! them times `t - (1 - kept) x share`, `share` the part the composite's own handover held.
//!
//! What `lit` goes through must be known: every line of the rest of `look_light` that names
//! `lit` or one of the values is in `KNOWN`, and a source with any other line stays whole.

/// Which of the values go. Lists an interior volume can reach keep C: a reflection ray that
/// misses inside a sealed volume reads it (rt_reflect.wgsl).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dropped {
    /// The indirect diffuse and the environment reflection.
    Both,
    /// The indirect diffuse alone.
    Diffuse,
}

/// What a line after the sum does with `lit` or the old values.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Line {
    /// Adds light that is none of the four, or passes `lit` on as it is.
    Free,
    /// `lit x t`: the near shader takes this t into the old light's factor.
    Scale(&'static str),
    /// Adds the old diffuse times this (per channel): into the diffuse factor.
    Adds(&'static str),
    /// Behind a test a near triangle never passes: glass, blend, the radiance probe, a car's
    /// coat (agents_draw.wgsl alone sets it), the porch lamp (the sort keeps its triangles far:
    /// its clamp is not of the form).
    Never,
    /// The hook's own handover.
    Hook,
}

/// Every line after the sum that names `lit`, `indirect_d`, `indirect_s`, `bounce` or
/// `lk_cc_ind`, by its start without the indent.
const KNOWN: &[(&str, Line)] = &[
    ("var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + (", Line::Free),
    ("lit = lit + ph_lobby_emit;", Line::Free),
    ("lit = lit + m.emissive.rgb * ((look.fog.z - 1.0) * le_emit);", Line::Free),
    ("lit = porch_lit(lit,world,n,v,diffuse,f0,rough);", Line::Never),
    ("lit = lit + local_lit;", Line::Free),
    // (lab `wet_debug`: the class tags put over `lit`; off outside the lab)
    ("lit = tag * (", Line::Never),
    ("lit = lit * (1.0 - sm_coat * fcc * 0.65) + sm_coat * (", Line::Scale("1.0 - sm_coat * fcc * 0.65")),
    ("lit = lit * (1.0 - hc_w * fcc * 0.65) + hc_w * (", Line::Scale("1.0 - hc_w * fcc * 0.65")),
    ("let sh_irr = max(direct_d + indirect_d + bounce + local_lit, ", Line::Free),
    ("lit = lit + sh_irr * sh_tint * (", Line::Adds("sh_tint * (sh_r * sh_graze * iv.weight * ao * 0.24) / max(diffuse, vec3<f32>(0.15))")),
    ("lit = lit + sp_light * min(sky_rain_spark, 0.45)", Line::Free),
    ("lit += pendant_gloss(", Line::Free),
    ("lit=lit*(1.-m.emissive.w*fresnel)+m.emissive.w*coat;", Line::Scale("1.0 - m.emissive.w * fresnel")),
    ("lit = lit*(1.-finish.y*grazing) + finish.y*wax;", Line::Scale("1.0 - finish.y * grazing")),
    // (no clamp there: `lit` holds `direct_d` and the rest is not negative)
    ("lit = max(lit - w * direct_d, vec3f(0.)) + w * back * colour * diffuse / LK_PI;", Line::Free),
    ("lit = lit * (1. - gain) + fibres.rgb * (", Line::Scale("1.0 - gain")),
    ("var lk_cc_ind = vec3<f32>(0.0);", Line::Free),
    ("lk_cc_ind = cc * cc_ind;", Line::Never),
    ("lit = lit * (1.0 - cc * fcc) + cc * (cc_ind + cc_dir);", Line::Never),
    ("lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (", Line::Never),
    ("lk_cc_ind = rad_c * lk_cc_w;", Line::Never),
    ("let refl_tot = (indirect_s + direct_s) * ", Line::Never),
    ("lit = body_lit + refl_tot + loc_clean + m.emissive.rgb;", Line::Never),
    ("lit = lit + (indirect_s + direct_s) * (1.0 / alpha - 1.0);", Line::Never),
    ("let refl_add = min((indirect_s + direct_s + lk_cc_ind) * refl_gain, ", Line::Never),
    ("lit = lit + refl_add;", Line::Never),
    ("lit = select(indirect_s + direct_s, ", Line::Never),
    // (`--real-windows`: a thin pane's own mirror share)
    ("indirect_s = indirect_s * (whole / max(lk_spec_f, 1e-3));", Line::Never),
    ("let spec_tot = indirect_s + direct_s + loc_iv;", Line::Never),
    ("lit = spec_tot / max(alpha, 0.04) + edge_tint + m.emissive.rgb;", Line::Never),
    ("let glass_result = pbr_glass(", Line::Never),
    ("lit = glass_result.rgb;", Line::Never),
    ("lit = mix(lit, look.fog_color.xyz, fog);", Line::Free),
    ("lit = mix(lit, iv_haze_of(iv, world.y).rgb, clamp(iv_h, 0.0, 0.72));", Line::Scale("1.0 - clamp(iv_h, 0.0, 0.72)")),
    ("lit = lk_probe(channel, lit, direct_d, direct_s, indirect_d, indirect_s, bounce", Line::Never),
    ("if (channel == 19) { lit = ", Line::Never),
    ("if (channel == 20) { lit = ", Line::Never),
    ("if (channel == 21) { lit = ", Line::Never),
    ("if (channel == 22) { lit = ", Line::Never),
    ("if (channel == 23) { lit = ", Line::Never),
    ("if (channel == 24) { lit = ", Line::Never),
    ("if (channel == 25) { lit = ", Line::Never),
    ("let rg_cc_ind = select(lk_cc_ind * (1.0 - fog), ", Line::Hook),
    ("rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, ", Line::Hook),
    ("rtg_c = vec4f(select(indirect_s * rg_keep_s + rg_cc_ind, ", Line::Hook),
    ("rtg_c = vec4<f32>(select(indirect_s * rg_keep_s + rg_cc_ind, ", Line::Hook),
    // The city sort keeps glass and blend out of near lists. Only a pane
    // (or a vehicle in the separate agent shader) can set op_pane_row.
    ("op_face_light = (direct_s + indirect_s) * (1. - lk_fog_out);", Line::Never),
    ("return vec4<f32>(lit, alpha);", Line::Free),
];

/// The same after `look_light` in the city's `shade`: what each line with `lit` does.
const SHADE: &[(&str, Line)] = &[
    ("let lit = look_light(s, m, v, in.world, n_light, in.object);", Line::Free),
    ("return vec4<f32>(lit.rgb / max(lit.a, 0.08), lit.a);", Line::Never),
    ("return op_film(vec4<f32>(lit.rgb / max(lit.a, 0.08), lit.a), in.clip.xy, true);", Line::Never),
    ("return op_film(lit, in.clip.xy, (m.flags & F_BLEND) != 0u);", Line::Never),
    // (a tunnel's mouth)
    ("return mix(bore_interior, lit, bore_mix);", Line::Scale("bore_mix")),
    ("return vec4<f32>(lit.rgb, 0.25);", Line::Free),
    ("return lit;", Line::Free),
];

/// The least factor handed over: the least a half float holds with all its digits, so that
/// a factor of nothing still has its sign.
pub(crate) const LEAST: f32 = 6.2e-5;

/// Whether `line` (no comment) names one of `words` on its own.
fn names(line: &str, words: &[&str]) -> bool {
    let code = line.split("//").next().unwrap_or("");
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).any(|w| words.contains(&w))
}

/// `text` with what each line asks for before it, if every line naming `words` is in `known`.
/// `near`: with the factors; else as it was. The error is the first line that is not known.
fn followed(text: &str, words: &[&str], known: &[(&str, Line)], near: bool) -> Result<String, String> {
    let mut out = String::with_capacity(text.len() + 512);
    for line in text.split_inclusive('\n') {
        if names(line, words) {
            let t = line.trim_start();
            match known.iter().find(|(start, _)| t.starts_with(start)) {
                Some((_, Line::Scale(t))) if near => out.push_str(&format!("lk_old_k({t});\n")),
                Some((_, Line::Adds(a))) if near => out.push_str(&format!("lk_old_d += {a};\n")),
                Some(_) => {}
                None => return Err(t.trim_end().to_string()),
            }
        }
        out.push_str(line);
    }
    Ok(out)
}

/// The range of the function that starts with `head`, to its closing brace.
fn function(src: &str, head: &str) -> Option<std::ops::Range<usize>> {
    let start = src.find(head)? + 1;
    let end = start + src[start..].find("\n}\n")? + 3;
    Some(start..end)
}

fn once(s: &str, needle: &str) -> Result<usize, String> {
    match s.matches(needle).count() {
        1 => Ok(s.find(needle).expect("counted")),
        n => Err(format!("{n} of `{needle}`")),
    }
}

/// The hook's last line before its handover, in both kinds.
const HANDOVER: &str = "        rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, ";

/// `src` (a composed G-buffer shader of the city) with `look_light` and `shade` followed:
/// `at_hook` goes before the handover, `zero` before the sum. Both kinds are refused alike.
fn follow(src: &str, near: bool, zero: &str, at_hook: &str) -> Result<String, String> {
    // the G-buffer's compact diffuse keeps a part of A in the colour and has no sign
    if src.contains("rc_encode_diffuse(rtg_a") {
        return Err("the compact diffuse G-buffer".into());
    }
    let light = function(src, "\nfn look_light(").ok_or("no look_light")?;
    let body = &src[light.clone()];
    let sum = once(body, "    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + (")?;
    let (before, after) = body.split_at(sum);
    let mut after = followed(after, &["lit", "indirect_d", "indirect_s", "bounce", "lk_cc_ind"], KNOWN, near)?;
    let at = once(&after, HANDOVER)?;
    after.insert_str(at, at_hook);
    let body = [before, zero, &after].concat();
    let mut out = [&src[..light.start], &body, &src[light.end..]].concat();

    // the city's own stages after `look_light`
    let shade = function(&out, "\nfn shade(in: VOut)").ok_or("no shade")?;
    let call = once(&out[shade.clone()], "let lit = look_light(")? + shade.start;
    let tail = followed(&out[call..shade.end], &["lit"], SHADE, near)?;
    out.replace_range(call..shade.end, &tail);
    Ok(out)
}

/// What the composite's share of the handover is made of, as the hook has it: the portal's
/// weight, the enclosures without traced light, and (the reflection's) the finishes.
fn shares(src: &str) -> (&'static str, &'static str) {
    if src.contains("var finish_trace_coat = false;") {
        ("finish_trace_coat", "select(select(finish_ray_weight, 0.0, finish_skip_ray), 1.0, lk_rt_is_glass)")
    } else {
        ("false", "1.0")
    }
}

/// The near shader of `src` (a bin's composed shader).
pub(crate) fn try_source(src: &str, dropped: Dropped) -> Result<String, String> {
    let both = dropped == Dropped::Both;
    let mut zero = String::from("    indirect_d = vec3<f32>(0.0);\n    bounce = vec3<f32>(0.0);\n");
    if both {
        zero += "    indirect_s = vec3<f32>(0.0);\n";
    }
    let (trace_coat, coverage) = shares(src);
    // where the composite's share is not the whole, the sort has to know (A.g's sign)
    let part = if both { format!(" || {trace_coat} || {coverage} < 1.0") } else { String::new() };
    let hook = format!("        lk_old_part = rg_gl_skip || lk_portal_weight < 1.0{part};\n        lk_old_ran = true;\n");
    let mut out = follow(src, true, &zero, &hook)?;
    let call = "    let shaded = shade(in);\n";
    once(&out, call)?;
    out = out.replacen(call, &format!("{call}    lk_old_write();\n"), 1);
    let c = if both {
        format!("    rtg_c = select(rtg_c, vec4<f32>(-max(lk_old_s, {LEAST:?}), 0.0, 0.0, rtg_c.a), lk_old_ran);\n")
    } else {
        String::new()
    };
    out.push_str(&format!(
        "\nvar<private> lk_old_d: vec3<f32> = vec3<f32>(1.0);\n\
         var<private> lk_old_s: f32 = 1.0;\n\
         var<private> lk_old_part: bool;\n\
         var<private> lk_old_ran: bool;\n\
         fn lk_old_k(t: f32) {{\n    lk_old_d *= t;\n    lk_old_s *= t;\n}}\n\
         // (`--drop-replaced-light`) what the old light's factor in the colour came to\n\
         fn lk_old_write() {{\n    let t = max(lk_old_d, vec3<f32>({LEAST:?}));\n    \
         let g = select(-t.g, t.g, lk_old_part);\n    \
         rtg_a = select(rtg_a, vec4<f32>(-t.r, g, -t.b, rtg_a.a), lk_old_ran);\n{c}}}\n"
    ));
    Ok(out)
}

/// The old shader of `src` (a list's composed shader): `fs_old` gives what the small pass adds.
pub(crate) fn try_old(src: &str, dropped: Dropped) -> Result<String, String> {
    let both = dropped == Dropped::Both;
    let (trace_coat, coverage) = shares(src);
    // (before the portal's weight, which the composite's share has and the colour does not)
    let hook = format!(
        "        lk_ol_pd = (indirect_d + bounce) * rg_keep;\n        lk_ol_ps = indirect_s * rg_keep;\n        \
         lk_ol_sd = select(lk_portal_weight, 0.0, rg_gl_skip);\n        \
         lk_ol_ss = select(lk_portal_weight * {coverage}, 0.0, rg_gl_skip || {trace_coat});\n        lk_ol_ran = true;\n"
    );
    let mut out = follow(src, false, "", &hook)?;
    let (c, s) = if both {
        ("    let c = textureLoad(lk_ol_c, p, 0).x;\n", "    add += lk_ol_ps * (-c - (1.0 - kept.y) * lk_ol_ss);\n")
    } else {
        ("", "")
    };
    out.push_str(&format!(
        r#"
var<private> lk_ol_pd: vec3<f32>;
var<private> lk_ol_ps: vec3<f32>;
var<private> lk_ol_sd: f32;
var<private> lk_ol_ss: f32;
var<private> lk_ol_ran: bool;
@group(2) @binding(4) var lk_ol_kept: texture_2d<f32>;
@group(2) @binding(5) var lk_ol_a: texture_2d<f32>;
@group(2) @binding(6) var lk_ol_c: texture_2d<f32>;

// (`--drop-replaced-light`) what stays of the old light where a near shader left it out
@fragment
fn fs_old(in: VOut) -> @location(0) vec4<f32> {{
    if (!bin_owns(in.object, in.bin_triangle, in.clip.xy)) {{ discard; }}
    let p = vec2<i32>(in.clip.xy);
    let a = textureLoad(lk_ol_a, p, 0).xyz;
    if (!(a.x < 0.0)) {{ discard; }}
    let kept = textureLoad(lk_ol_kept, p, 0).xy;
{c}    rtg_init();
    let shaded = shade(in);
    let t = vec3<f32>(-a.x, abs(a.y), -a.z);
    var add = lk_ol_pd * (t - (1.0 - kept.x) * lk_ol_sd);
{s}    return vec4<f32>(select(vec3<f32>(0.0), add, lk_ol_ran), 0.0);
}}
"#
    ));
    Ok(out)
}

/// What first kept a shader whole, for `--drop-replaced-light`'s status: the switch does
/// nothing then, and the line on the game's standard error is easily missed.
static KEPT_WHOLE: std::sync::OnceLock<String> = std::sync::OnceLock::new();

pub(crate) fn kept_whole() -> Option<&'static str> {
    KEPT_WHOLE.get().map(String::as_str)
}

/// `try_source` or `try_old`, saying once a process what kept a shader whole.
pub(crate) fn said(result: Result<String, String>) -> Option<String> {
    result.map_err(|why| {
        KEPT_WHOLE.get_or_init(|| {
            eprintln!("--drop-replaced-light: a shader stays whole: {why}");
            why
        });
    }).ok()
}

#[cfg(test)]
pub(crate) mod tests;
