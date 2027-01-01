//! Physical finishes for opaque materials. The authored identity selects how a surface
//! weathers. A scan reused for detail cannot change the substrate.

use crate::authored::{F_BLEND, F_GLASS, F_STREET, F_TEXTURED, F_UV0_MAPS, F_VERTEX_COLOUR, GpuMaterial, semantic_material_tag};
use crate::landmarks::{SURFACE_PAINTED_STEEL, surface_flags};
pub use eo_assets::glb::is_brushed;
use eo_assets::glb::BRUSHED_FINISH;

/// Values are shared with finish.wgsl. Unknown surfaces retain their authored response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Finish {
    Unspecified,
    Iron,
    PaintedSteel,
    Stainless,
    Copper,
    Aluminium,
}

impl Finish {
    pub fn from_name(name: &str) -> Self {
        // A library path may contain arbitrary site names. Only the material component
        // and its explicit semantic suffix are meaningful here.
        // A glTF table key may append factors and extension rows after the name.
        let name = if is_brushed(name) { name.split('|').next().unwrap_or(name) } else { name };
        let leaf = name.rsplit('/').next().unwrap_or(name);
        let key = leaf.split(['@', '*', '~']).next().unwrap_or(leaf);
        match semantic_material_tag(key).unwrap_or(key).to_ascii_lowercase().as_str() {
            "cast-iron" | "iron" | "steel" | "bare-steel" | "brushed-steel" | "corrugated-metal" => Self::Iron,
            "painted-steel" | "painted-steel-light" | "painted-steel-mid" => Self::PaintedSteel,
            "stainless" | "brushed-stainless" | "stainless-steel" => Self::Stainless,
            "copper" | "bare-copper" => Self::Copper,
            "anodized-aluminium" | "aluminium" | "aluminum" | "brushed-aluminium" | "brushed-aluminum" => Self::Aluminium,
            _ => Self::Unspecified,
        }
    }

    /// The glass absorption lane is unused on standard opaque surfaces. Reserve
    /// -129..-133 there, away from the existing specialized codes. In particular
    /// leave the coat and glTF extension index in emissive.w intact.
    pub fn apply(self, material: &mut GpuMaterial) {
        if self != Self::Unspecified
            && material.flags & (F_GLASS | F_BLEND | F_STREET) == 0
            && material.thin_absorption == 0.
            && material.emissive[..3] == [0.; 3]
        {
            material.thin_absorption = -128. - self as u8 as f32;
            // Explicit bare substrates without a map may arrive with the generic
            // vertex-colour fallback. Keep authored metal masks authoritative.
            if material.layer < 0 && material.flags & (F_UV0_MAPS | F_TEXTURED) == 0 {
                if self == Self::PaintedSteel {
                    material.params[1] = 0.;
                } else if material.params[1] == 0. {
                    material.params[1] = 0.85;
                    material.params[0] = material.params[0].clamp(0.15, 0.45);
                }
            }
        }
    }
}

/// `--coated-aluminium` (off by default, `--no-coated-aluminium`; lab toggle `coated_aluminium`): no
/// oxide on aluminium whose colour is dark. Aluminium itself reflects about nine tenths of the light, so a
/// dark one wears a dyed anodic coat or a paint, and the coat keeps its colour: AAMA 611 allows an
/// architectural (Class I) one at most 5 Delta E in ten years outdoors. The weathering gave every
/// aluminium light grey spots 4 cm wide, which on the near-black frames of the city's windows read as
/// flaking paint. estimate: the reflectances between which it counts as coated (finish.wgsl
/// `FINISH_COATED`): bronze and black coats lie under them, bare and clear-coated metal over them.
pub const COATED: [&str; 2] = ["--coated-aluminium", "--no-coated-aluminium"];

pub fn coated_in(args: impl Iterator<Item = String>) -> bool {
    args.filter(|a| COATED.contains(&a.as_str())).last().is_some_and(|a| a == COATED[0])
}

/// The switch, or the lab's toggle in a running engine.
pub fn coated_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if let Some(on) = COATED_HERE.get() {
        return on;
    }
    crate::lab::toggle_bool("coated_aluminium", *ON.get_or_init(|| coated_in(std::env::args())))
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds.
    static COATED_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Preserve the original substrate for weathering. Mixed atlases retain
/// their ORM coverage, including nonmetallic gaskets and painted inserts.
pub fn mark_brushed(material: &mut GpuMaterial) {
    if material.flags & (F_GLASS | F_BLEND | F_STREET) != 0 || material.emissive[..3] != [0.; 3] {
        return;
    }
    let lane = &mut material.thin_absorption;
    if *lane == 0. {
        *lane = BRUSHED_FINISH;
    } else if (-133. ..=-129.).contains(lane) && lane.fract() == 0. {
        *lane = BRUSHED_FINISH + (*lane + 128.);
    }
}

/// City materials are uploaded once. Their texture pages can stream in later,
/// so test the profile here, never the current texture residency or metal value.
/// As in cull.wgsl, the dedicated landmark class requires a surface kind.
pub(crate) fn city_uses_brushing(materials: &[GpuMaterial], class: u32) -> bool {
    use crate::look::{CITY_GLASS, CITY_LANDMARK, CITY_STREET};

    let codes = BRUSHED_FINISH - Finish::Aluminium as u8 as f32..=BRUSHED_FINISH;
    class != CITY_GLASS && materials.iter().any(|m| {
        if !codes.contains(&m.thin_absorption) {
            return false;
        }
        let landmark = m.flags & surface_flags(15) != 0;
        match class {
            CITY_LANDMARK => landmark,
            // Roads reject brushing in mark_brushed. The remaining street
            // draws are vertex-colour paint and deck parts. Steel with a
            // landmark surface goes through the landmark or special pass.
            CITY_STREET => !landmark && m.flags & F_VERTEX_COLOUR != 0,
            _ => true,
        }
    })
}

/// The immutable palette is shared by rasterization and every static ray hit.
/// Appended, unnamed materials and explicit overrides pass through unchanged.
pub fn with_profiles(materials: &[GpuMaterial], names: &[String]) -> Vec<GpuMaterial> {
    let mut result = materials.to_vec();
    for (material, name) in result.iter_mut().zip(names) {
        let painted = material.flags & F_VERTEX_COLOUR != 0
            && material.flags & surface_flags(15) == surface_flags(SURFACE_PAINTED_STEEL);
        let finish = if painted { Finish::PaintedSteel } else { Finish::from_name(name) };
        finish.apply(material);
        if !painted && is_brushed(name) {
            mark_brushed(material);
        }
    }
    result
}

#[cfg(test)]
#[path = "finish_tests.rs"]
mod shader_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// (`--coated-aluminium`) The kit's dark frames keep their coat, bare metal still turns grey, the
    /// camera's shader and the rays' both follow, and without it not a letter of them changes.
    #[test]
    fn a_dark_aluminium_keeps_its_coat() {
        let on = |a: &[&str]| coated_in(a.iter().map(|s| s.to_string()));
        assert!(!on(&["--play"]) && on(&["--no-coated-aluminium", "--coated-aluminium"]) && !on(&["--coated-aluminium", "--no-coated-aluminium"]));

        let text = crate::wgsl!("finish.wgsl");
        let at = text.find("FINISH_COATED: vec2f = vec2f(").unwrap() + "FINISH_COATED: vec2f = vec2f(".len();
        let lims: Vec<f32> = text[at..at + text[at..].find(')').unwrap()].split(',').map(|v| v.trim().parse().unwrap()).collect();
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        assert!(luma(crate::window_joinery::ALUMINIUM) < 0.5 * lims[0], "the kit's anodised frame is coated");
        assert!(lims[0] < lims[1] && lims[1] < 0.9, "polished aluminium is bare");

        use crate::look::{self, ShaderFeatures, with_shader_features};
        let f = ShaderFeatures { physical_materials: true, surface_lighting: true, rt_shadows: true, glass_rt: true, ..ShaderFeatures::ALL };
        let build = |coated| {
            COATED_HERE.set(Some(coated));
            let out = with_shader_features(f, || [look::city_shader_source(), look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2)), crate::rt_reflect::shader_source()]);
            COATED_HERE.set(None);
            out
        };
        for (k, (with, without)) in build(true).iter().zip(&build(false)).enumerate() {
            crate::cache_visibility_test::validate(with);
            crate::cache_visibility_test::validate(without);
            assert_eq!([with.matches("saturate(rm.y) * coat").count(), without.matches("saturate(rm.y) * coat").count()], [1, 0], "{k}");
            assert!(!with.contains("COATED_ALUMINIUM"), "{k}: a block left in");
        }
    }

    #[test]
    fn physical_materials_keep_coverage_and_mean_squared_roughness() {
        let tile = [[255u8, 51, 255, 255], [255, 204, 0, 255]].repeat(2);
        let src = bytemuck::cast_slice(&tile);
        let filtered = crate::authored::filtered_mips(src, 2, crate::authored::MipFilter::Orm);
        assert_eq!(filtered[0], src);
        assert_eq!(filtered[1], [255, 149, 128, 255]);
        assert_eq!(crate::authored::mip_chain(src, 2, false)[1], [255, 128, 128, 255]);
    }

    #[test]
    fn brushed_city_specialization_retains_streamed_and_landmark_finishes() {
        use crate::look::{CITY_GENERAL, CITY_GLASS, CITY_LANDMARK, CITY_STREET};
        let mut panel = GpuMaterial { flags: F_UV0_MAPS, ..GpuMaterial::vertex_colour() };
        assert!(!city_uses_brushing(&[panel], 0));
        mark_brushed(&mut panel);
        assert!(city_uses_brushing(&[panel], 0));
        assert!(city_uses_brushing(&[panel], CITY_GENERAL));
        assert!(!city_uses_brushing(&[panel], CITY_GLASS));
        assert!(!city_uses_brushing(&[panel], CITY_LANDMARK));
        assert!(!city_uses_brushing(&[panel], CITY_STREET));
        panel.flags = F_VERTEX_COLOUR;
        assert!(city_uses_brushing(&[panel], CITY_STREET));
        panel.flags |= surface_flags(8);
        assert!(city_uses_brushing(&[panel], CITY_LANDMARK));
        assert!(!city_uses_brushing(&[panel], CITY_STREET));
    }

    #[test]
    fn brushed_tags_keep_material_identity() {
        let steel = GpuMaterial::vertex_colour();
        let glass = GpuMaterial { flags: F_GLASS, ..steel };
        let keys = [
            "kit/0/brushed-stainless*2~0.45", "trim:Brushed-Aluminum@eeeeee|factor",
            "brushed-metal/chrome", "bar:stainless", "painted-metal", "door:brushed-steel",
        ].map(String::from);
        let profiles = with_profiles(&[steel, steel, steel, steel, steel, glass], &keys);
        assert_eq!(profiles[0].thin_absorption, BRUSHED_FINISH - Finish::Stainless as u8 as f32);
        assert_eq!(profiles[1].thin_absorption, BRUSHED_FINISH - Finish::Aluminium as u8 as f32);
        let frame = with_profiles(&[steel], &["beam:brushed-steel|factor".into()]);
        assert_eq!(frame[0].thin_absorption, BRUSHED_FINISH - Finish::Iron as u8 as f32);
        assert_eq!(profiles[2], steel);
        assert_eq!(profiles[3].thin_absorption, -131.);
        assert_eq!(profiles[4], steel);
        assert_eq!(profiles[5], glass);
    }

    #[test]
    fn physical_materials_require_substrate_identity() {
        use Finish::*;
        for (key, expected) in [
            ("hardware:cast-iron@807060", Iron),
            ("roof:steel", Iron),
            ("painted-steel-light*2~0.9", PaintedSteel),
            ("kit/0/brushed-stainless", Stainless),
            ("roof:copper", Copper),
            ("frame:aluminium", Aluminium),
            ("steel/glass", Unspecified),
            ("frame:metallic", Unspecified),
            ("stainless-paint", Unspecified),
            ("painted-metal", Unspecified),
        ] {
            assert_eq!(Finish::from_name(key), expected, "{key}");
        }
        let mut coated = GpuMaterial::vertex_colour();
        coated.thin_absorption = -16.;
        let glass = GpuMaterial { flags: F_GLASS, ..GpuMaterial::vertex_colour() };
        let plain = GpuMaterial { emissive: [0., 0., 0., -3.], ..GpuMaterial::vertex_colour() };
        let source = [plain, coated, glass, plain];
        let mapped = with_profiles(&source, &["iron".into(), "iron".into(), "iron".into()]);
        assert_eq!(&mapped[1..], &source[1..]);
        assert_eq!(mapped[0].thin_absorption, -129.);
        assert_eq!(mapped[0].emissive, source[0].emissive);
        assert_eq!(source[0].thin_absorption, 0.);
        assert_eq!(mapped[0].params[..2], [0.45, 0.85]);

        let bridge = GpuMaterial { flags: F_VERTEX_COLOUR | surface_flags(SURFACE_PAINTED_STEEL), ..plain };
        let texture = GpuMaterial { flags: F_UV0_MAPS, layer: 0, ..plain };
        let result = with_profiles(&[bridge, texture], &["beam:steel".into(), "sheet:iron".into()]);
        assert_eq!(result[0].thin_absorption, -130.);
        assert_eq!(result[0].params[1], 0.);
        assert_eq!(result[1].params, texture.params);
    }
}
