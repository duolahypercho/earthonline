//! (`--drop-replaced-light`, off by default) The near city without the light the traced light
//! replaces (engine10 reports/old-light-design.md).
//!
//! Near triangles run shaders without it (traced_near.rs). The composite says in a target of
//! its own, `kept`, how much of the old light it did not replace. After it a second sort finds
//! the near triangles over pixels that keep something, and one old-light-only shader a list
//! adds that to the colour. Without the switch nothing here is made and every shader, the
//! composite's too, is the text it was.

use super::traced_near::{self, Dropped};
use std::cell::Cell;

pub const SWITCHES: [&str; 2] = ["--drop-replaced-light", "--no-drop-replaced-light"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

thread_local! { static OVERRIDE: Cell<Option<bool>> = const { Cell::new(None) }; }

pub(crate) fn requested() -> bool {
    OVERRIDE.with(Cell::get).unwrap_or_else(|| {
        crate::facade::last_switch(crate::rt_gi::process_args(), "--drop-replaced-light", "--no-drop-replaced-light")
    })
}

/// The launch switch for the calling thread, in tests.
#[cfg(test)]
pub(crate) fn with_requested<R>(on: bool, body: impl FnOnce() -> R) -> R {
    let before = OVERRIDE.with(|c| c.replace(Some(on)));
    let out = body();
    OVERRIDE.with(|c| c.set(before));
    out
}

/// Triangles whose corners are nearer than this run a near shader (the composite's fades
/// start at 280 m). Only the cost hangs on it: `kept` is right at any distance.
pub(crate) const LIMIT_M: f32 = 275.0;
/// What the composite did not replace of A (x) and C (y).
pub(crate) const KEPT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The lists with near shaders: general-free .. landmark (city_bins.rs `LISTS`).
pub(crate) const NEAR_LISTS: usize = 5;
/// The special list, near too while the lab's `drop_replaced_light` is 2: the station, the
/// house, structures, tunnels, the seabed and cut-out leaves. It can lie in a sealed interior,
/// so it drops the diffuse alone.
pub(crate) const SPECIAL: usize = NEAR_LISTS;
/// The lists an old-light shader is made for.
pub(crate) const OLD_LISTS: usize = SPECIAL + 1;
/// The list whose old-light shader ends Apple's compiler as asked and for size, alone in it too
/// (macOS 27.2), and takes the shaders beside it down. It is not asked for: its triangles keep
/// their whole light, as they did when its build had failed.
pub(crate) const NEVER_BUILDS: &str = "landmark";

pub(crate) fn dropped(free: bool) -> Dropped {
    if free { Dropped::Both } else { Dropped::Diffuse }
}

/// Behind the sort's `Params` in its uniform.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Near {
    /// xyz the eye, w `LIMIT_M` (0: no triangle is near)
    pub eye: [f32; 4],
    /// the porch lamp and its reach squared (look.rs `porch_light[0]`)
    pub porch: [f32; 4],
    /// x the last list whose triangles may be near, y the lists up to it that may not (a bit each)
    pub top: [u32; 4],
}

impl Near {
    /// The same with the lists of `whole` (a bit each) kept whole; None if that leaves no list.
    pub(crate) fn without(mut self, whole: u32) -> Option<Self> {
        self.top[1] |= whole;
        let asked = (2u32 << self.top[0]) - 1;
        (asked & !self.top[1] != 0).then_some(self)
    }
}

impl crate::Renderer {
    /// What the near triangles of this frame are, or None where every triangle keeps the old
    /// light: no composite that says what it kept (or one drawing a debug view), wet weather,
    /// a probe view, or the lab's `drop_replaced_light` at 0. That toggle is 1 as launched and
    /// 2 takes the special list too.
    pub(crate) fn old_light_near(&self, traced: bool) -> Option<Near> {
        self.rt_composite.as_ref().filter(|c| traced && c.says_kept() && !c.replacing())?;
        let weather = self.look.sky.weather();
        let reach = crate::lab::toggle_u32("drop_replaced_light", 1);
        if reach == 0 || weather.wetness > 0.0 || weather.rain_mm_h > 0.0
            || crate::look::probe_channel() != 0.0
        {
            return None;
        }
        let (_, eye, _, _) = self.look.current_camera()?;
        Some(Near { eye: [eye.x, eye.y, eye.z, LIMIT_M], porch: self.look.porch_lamp(), top: [last_list(reach), 0, 0, 0] })
    }

    /// After the composite of a frame with near triangles: the old light it kept.
    pub(crate) fn add_old_light(&self, enc: &mut wgpu::CommandEncoder, (bins, frame): (&super::CityBins, &super::Frame),
        composite: &crate::rt_composite::RtComposite, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, draw_bg: &wgpu::BindGroup) {
        use crate::rt_composite::GSlot;
        let (Some(kept), Some(a), Some(c)) = (composite.kept_view(), composite.view(GSlot::A), composite.view(GSlot::C)) else { return };
        bins.old_light(enc, frame, hdr, depth, [&kept, &a, &c], |pass| {
            pass.set_bind_group(0, draw_bg, &[]);
            self.look.bind_main(pass);
        });
    }
}

/// The last list that may be near under the toggle's value `reach` (1 or more).
pub(crate) fn last_list(reach: u32) -> u32 {
    if reach >= 2 { SPECIAL as u32 } else { NEAR_LISTS as u32 - 1 }
}

/// The sort's kernels: city_bins.wgsl; with the switch, with the near key and `mark_old`.
pub(crate) fn kernel(on: bool) -> Option<String> {
    let src = crate::wgsl!("../city_bins.wgsl");
    if !on {
        return Some(src.to_string());
    }
    let mut s = src.to_string();
    for (from, to) in [
        ("    classes: array<vec4<u32>, 4>,\n};", "    classes: array<vec4<u32>, 4>,\n    near: vec4<f32>,\n    porch: vec4<f32>,\n    near_top: vec4<u32>,\n};"),
        // (bit 31: a material no near shader is made for)
        ("let class_ = material_class[min(material, p.records - 1u)];",
            "let word = material_class[min(material, p.records - 1u)];\n    let class_ = word & 0x7fffffffu;"),
        ("return (list * KINDS + known) * p.materials + class_;",
            "var key = (list * KINDS + known) * p.materials + class_;\n    \
             if ((word >> 31u) == 0u && near_ok(object, triangle, kind, list)) { key += 7u * KINDS * p.materials; }\n    \
             return key;"),
    ] {
        if s.matches(from).count() != 1 {
            return None;
        }
        s = s.replacen(from, to, 1);
    }
    s.push_str(crate::wgsl!("old_light.wgsl"));
    Some(s)
}

/// What the composite's lines do, by their start without the indent: the weight they take
/// from `kept` (x: A, y: C).
const COMPOSITE: &[(&str, Option<(&str, &str)>)] = &[
    ("add = fade * s.w * (traced - ga_rgb);", Some(("x", "fade * s.w"))),
    ("add = add + fade * (traced - ga.rgb);", Some(("x", "fade"))),
    ("add = add + blend_w * (traced_rc - ga_rgb);", Some(("x", "blend_w"))),
    ("add += fade * share * (response * broad.rgb - env.rgb);", Some(("y", "fade * share"))),
    ("add += fade * trace_fraction * (traced - gc.rgb);", Some(("y", "fade * trace_fraction"))),
    ("add = add + fade * (traced - gc.rgb);", Some(("y", "fade"))),
];

/// What `composite_source` declares: the sign of a composite that says what it kept.
/// `kept_part`: the share of the reflection's weight that takes the raster's own light off.
const DECLARED: &str = "    var add = vec3<f32>(0.0);\n    var kept = vec2<f32>(1.0);\n    var kept_part = 1.0;\n";

pub(crate) fn says_what_it_kept(src: &str) -> bool {
    src.contains(DECLARED)
}

/// The mirror's block of the composite (rt_mirror.rs `COMPOSITE`) beside `kept`. Where only the
/// mirror ray reached a pixel, it lies over the raster's reflection (C / D) by its share, so the
/// composite takes `weight x share` of C off and the rest stays: `kept.y = 1 - weight x share`.
/// C is read as 0 where a near shader wrote its factor there.
pub(crate) fn mirror_block(block: &str) -> Option<String> {
    let from = "                    under = vec4f(textureLoad(rc_gb_c, p, 0).rgb / ";
    let to = "                    kept_part = min(mirror.a, 1.0);\n                    under = vec4f(max(textureLoad(rc_gb_c, p, 0).rgb, vec3f(0.0)) / ";
    (block.matches(from).count() == 1).then(|| block.replacen(from, to, 1))
}

/// A as the composite reads it. A near shader's A is its factor, red and blue negative and
/// green's sign a flag (traced_near.rs): none of it is light, whatever green's sign.
const READ_A: &str = "select(ga.rgb, vec3<f32>(0.0), ga.r < 0.0)";

/// The composite's source with its `kept` output, a negative A or C (a near shader's factor)
/// counted as 0. None where a line that reads A or C is not known.
pub(crate) fn composite_source(src: &str) -> Option<String> {
    // the cars' mirror block, if it is in already (put in later, rt_mirror.rs adapts it itself)
    let mirror = crate::rt_reflect::mirror::COMPOSITE;
    let src = if src.contains(mirror) {
        src.replacen(mirror, &mirror_block(mirror)?, 1)
    } else {
        src.to_string()
    };
    let mut s = String::with_capacity(src.len() + 1024);
    for line in src.split_inclusive('\n') {
        let t = line.trim_start();
        let indent = &line[..line.len() - t.len()];
        let code = t.split("//").next().unwrap_or("");
        if let Some((_, weight)) = COMPOSITE.iter().find(|(start, _)| t.starts_with(start)) {
            let (to, w) = weight.expect("every listed line takes a weight");
            // (the reflection's own lines, after the mirror's block)
            let part = if code.contains("gc.rgb") { " * kept_part" } else { "" };
            let read = |v: &str| code.replace(v, &format!("max({v}, vec3<f32>(0.0))"));
            let out = match () {
                () if code.contains("ga.rgb") => code.replace("ga.rgb", READ_A),
                () if code.contains("gc.rgb") => read("gc.rgb"),
                () if code.contains("env.rgb") => read("env.rgb"),
                () => code.to_string(),
            };
            s.push_str(&format!("{indent}{}\n{indent}kept.{to} -= {w}{part};\n", out.trim_end()));
            continue;
        }
        // another sum with the old light in it
        if code.starts_with("add") && ["ga.rgb", "ga_rgb", "gc.rgb", "env.rgb"].iter().any(|v| code.contains(v)) {
            return None;
        }
        if code.starts_with("var ga_rgb = ga.rgb;") {
            s.push_str(&format!("{indent}var ga_rgb = {READ_A};\n"));
            continue;
        }
        s.push_str(line);
    }
    for (from, to) in [
        ("    @location(0) color: vec4<f32>,\n};\n\nfn rc_receiver_radius",
            "    @location(0) color: vec4<f32>,\n    @location(1) kept: vec2<f32>,\n};\n\nfn rc_receiver_radius"),
        ("    var add = vec3<f32>(0.0);\n", DECLARED),
        ("        out.color = vec4<f32>(dbg, 1.0);\n", "        out.color = vec4<f32>(dbg, 1.0);\n        out.kept = kept;\n"),
        ("    out.color = vec4<f32>(add, 0.0);\n", "    out.color = vec4<f32>(add, 0.0);\n    out.kept = kept;\n"),
    ] {
        if s.matches(from).count() != 1 {
            return None;
        }
        s = s.replacen(from, to, 1);
    }
    Some(s)
}

/// The near shader of a bin's source, or None to keep its triangles on the whole one.
pub(crate) fn near_source(src: &str, free: bool) -> Option<String> {
    traced_near::said(traced_near::try_source(src, dropped(free)))
}

/// A list's old-light-only shader.
pub(crate) fn old_source(src: &str, free: bool) -> Option<String> {
    traced_near::said(traced_near::try_old(src, dropped(free)))
}

#[cfg(test)]
mod tests;
