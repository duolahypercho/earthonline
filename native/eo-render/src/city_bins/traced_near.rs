//! (`--drop-replaced-light`) A bin's shader without the light the traced light replaces
//! (Docs: engine10 reports/old-light-design.md, step 1).
//!
//! `look_light` works out an indirect diffuse (`indirect_d + bounce`) and an environment
//! reflection (`indirect_s`), puts them into the colour and writes the same amounts to A and C
//! of the G-buffer, where the composite takes them out again. Here they are zero just before
//! `lit` is summed, so the compiler drops what led to them, and A and C are written zero.
//! What `lit` goes through afterwards must be linear in them and known: every line of the
//! rest of `look_light` that names `lit` or one of the values is in `KNOWN`, and a source
//! with any other line keeps its whole shader. Where a stage scales or adds old light beyond
//! what the hook hands over to A and C (a clear coat, a sheen, a haze), the pixel writes
//! A.rgb = -1: it keeps old light, whatever the composite's weights say.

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
    /// Scales `lit` (old light with it) or adds old light, and the hook does not say so.
    Marks,
    /// Behind a test the bins' near triangles never pass: glass, blend, the radiance probe.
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
    ("lit = porch_lit(lit,world,n,v,diffuse,f0,rough);", Line::Marks),
    ("lit = lit + local_lit;", Line::Free),
    ("lit = lit * (1.0 - sm_coat * fcc * 0.65) + sm_coat * (", Line::Marks),
    ("lit = lit * (1.0 - hc_w * fcc * 0.65) + hc_w * (", Line::Marks),
    ("let sh_irr = max(direct_d + indirect_d + bounce + local_lit, ", Line::Marks),
    ("lit = lit + sh_irr * sh_tint * (", Line::Free),
    ("lit = lit + sp_light * min(sky_rain_spark, 0.45);", Line::Free),
    ("lit += pendant_gloss(", Line::Free),
    ("lit=lit*(1.-m.emissive.w*fresnel)+m.emissive.w*coat;", Line::Marks),
    ("lit = lit*(1.-finish.y*grazing) + finish.y*wax;", Line::Marks),
    // (no clamp there: `lit` holds `direct_d` and the rest is not negative)
    ("lit = max(lit - w * direct_d, vec3f(0.)) + w * back * colour * diffuse / LK_PI;", Line::Free),
    ("lit = lit * (1. - gain) + fibres.rgb * (", Line::Marks),
    ("var lk_cc_ind = vec3<f32>(0.0);", Line::Free),
    ("lk_cc_ind = cc * cc_ind;", Line::Never),
    ("lit = lit * (1.0 - cc * fcc) + cc * (cc_ind + cc_dir);", Line::Never),
    ("lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (", Line::Marks),
    ("lk_cc_ind = rad_c * lk_cc_w;", Line::Never),
    ("let refl_tot = (indirect_s + direct_s) * ", Line::Never),
    ("lit = body_lit + refl_tot + loc_clean + m.emissive.rgb;", Line::Never),
    ("lit = lit + (indirect_s + direct_s) * (1.0 / alpha - 1.0);", Line::Never),
    ("let refl_add = min((indirect_s + direct_s + lk_cc_ind) * refl_gain, ", Line::Never),
    ("lit = lit + refl_add;", Line::Never),
    ("lit = select(indirect_s + direct_s, ", Line::Never),
    ("let spec_tot = indirect_s + direct_s + loc_iv;", Line::Never),
    ("lit = spec_tot / max(alpha, 0.04) + edge_tint + m.emissive.rgb;", Line::Never),
    ("let glass_result = pbr_glass(", Line::Never),
    ("lit = glass_result.rgb;", Line::Never),
    ("lit = mix(lit, look.fog_color.xyz, fog);", Line::Free),
    ("lit = mix(lit, iv_haze_of(iv, world.y).rgb, clamp(iv_h, 0.0, 0.72));", Line::Marks),
    ("lit = lk_probe(channel, lit, direct_d, direct_s, indirect_d, indirect_s, bounce", Line::Never),
    ("if (channel == 20) { lit = ", Line::Never),
    ("if (channel == 23) { lit = ", Line::Never),
    ("if (channel == 19) { lit = ", Line::Never),
    ("if (channel == 21) { lit = ", Line::Never),
    ("if (channel == 22) { lit = ", Line::Never),
    ("if (channel == 24) { lit = ", Line::Never),
    ("if (channel == 25) { lit = ", Line::Never),
    ("let rg_cc_ind = select(lk_cc_ind * (1.0 - fog), ", Line::Hook),
    ("rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, ", Line::Hook),
    ("rtg_c = vec4f(select(indirect_s * rg_keep_s + rg_cc_ind, ", Line::Hook),
    ("rtg_c = vec4<f32>(select(indirect_s * rg_keep_s + rg_cc_ind, ", Line::Hook),
    ("return vec4<f32>(lit, alpha);", Line::Free),
];

/// The same after `look_light` in the city's `shade`: what each line with `lit` does.
const SHADE: &[(&str, Line)] = &[
    ("let lit = look_light(s, m, v, in.world, n_light, in.object);", Line::Free),
    ("return vec4<f32>(lit.rgb / max(lit.a, 0.08), lit.a);", Line::Never),
    ("return mix(bore_interior, lit, bore_mix);", Line::Marks),
    ("return vec4<f32>(lit.rgb, 0.25);", Line::Free),
    ("return lit;", Line::Free),
];

const MARK: &str = "lk_old_mark = true;\n";
const MARKED: &str = "vec4<f32>(-1.0, -1.0, -1.0, rtg_a.a)";

/// Whether `line` (no comment) names one of `words` on its own.
fn names(line: &str, words: &[&str]) -> bool {
    let code = line.split("//").next().unwrap_or("");
    code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).any(|w| words.contains(&w))
}

/// `text` with a mark before each line that needs one, if every line naming `words` is in
/// `known`. The error is the first line that is not.
fn marked(text: &str, words: &[&str], known: &[(&str, Line)]) -> Result<String, String> {
    let mut out = String::with_capacity(text.len() + 256);
    for line in text.split_inclusive('\n') {
        if names(line, words) {
            let t = line.trim_start();
            match known.iter().find(|(start, _)| t.starts_with(start)) {
                Some((_, Line::Marks)) => out.push_str(MARK),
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

/// `src` (a bin's composed shader) without `dropped`; the error says what kept it whole.
pub(crate) fn try_source(src: &str, dropped: Dropped) -> Result<String, String> {
    // the G-buffer's compact diffuse keeps a part of A in the colour and has no sign
    if src.contains("rc_encode_diffuse(rtg_a") {
        return Err("the compact diffuse G-buffer".into());
    }
    let light = function(src, "\nfn look_light(").ok_or("no look_light")?;
    let body = &src[light.clone()];
    let sum = once(body, "    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce + (")?;
    let (before, after) = body.split_at(sum);
    let mut after = marked(after, &["lit", "indirect_d", "indirect_s", "bounce", "lk_cc_ind"], KNOWN)?;

    // what the hook does not hand over
    let at = once(&after, "        rtg_a = vec4<f32>(select((indirect_d + bounce) * rg_keep, ")?;
    let mut hook = String::from("        lk_old_mark = lk_old_mark || rg_gl_skip;\n");
    // (the reflection's: a list that keeps C keeps what C does not say)
    if dropped == Dropped::Both && body.contains("var finish_trace_coat = false;") {
        hook += "        lk_old_mark = lk_old_mark || finish_trace_coat\n            || (!lk_rt_is_glass && (finish_skip_ray || finish_ray_weight < 1.0));\n";
    }
    after.insert_str(at, &hook);

    let end = once(&after, "    return vec4<f32>(lit, alpha);")?;
    after.insert_str(end, &format!("    rtg_a = select(rtg_a, {MARKED}, lk_old_mark || lk_portal_weight < 1.0);\n"));

    let mut zero = String::from("    indirect_d = vec3<f32>(0.0);\n    bounce = vec3<f32>(0.0);\n");
    if dropped == Dropped::Both {
        zero += "    indirect_s = vec3<f32>(0.0);\n";
    }
    let body = [before, &zero, &after].concat();
    let mut out = [&src[..light.start], &body, &src[light.end..]].concat();

    // the city's own stages after `look_light`
    let shade = function(&out, "\nfn shade(in: VOut)").ok_or("no shade")?;
    let call = once(&out[shade.clone()], "let lit = look_light(")? + shade.start;
    let mut tail = marked(&out[call..shade.end], &["lit"], SHADE)?;
    // (a tunnel's mouth mixes `lit` after A was written)
    tail = tail.replace(MARK, &format!("rtg_a = {MARKED};\n"));
    out.replace_range(call..shade.end, &tail);
    out.push_str("\nvar<private> lk_old_mark: bool;\n");
    Ok(out)
}

/// `try_source`, saying once a process what kept a shader whole.
pub(crate) fn source(src: &str, dropped: Dropped) -> Option<String> {
    static SAID: std::sync::Once = std::sync::Once::new();
    try_source(src, dropped)
        .map_err(|why| SAID.call_once(|| eprintln!("--drop-replaced-light: a shader stays whole: {why}")))
        .ok()
}

#[cfg(test)]
mod tests;
