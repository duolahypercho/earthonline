//! Earth-wide unified semantic material tag parser and 4K PBR binding registry.
//!
//! Single source of truth shared across buildings, landmarks, structures, GLBs,
//! street props, and the cook-time asset validator (`Docs/ASSET-PBR-UV-SHADERS.md`).
//!
//! # Tag grammar
//!
//! ```text
//! <part-name>:<substrate>[:<wear>][@rrggbb]
//! ```
//!
//! Examples:
//! - `lamp_shaft:painted-metal` -> 4K `blue_metal_plate`, detail slot 6 (metal), outdoor coastal enamel + seam rust
//! - `lamp_collar:bronze:aged` -> 4K `blue_metal_plate`, detail slot 6, aged warm bronze + green verdigris patina
//! - `hydrant_body:cast-iron:rusty` -> 4K `blue_metal_plate`, detail slot 6, heavy flaky dielectric iron-oxide rust
//! - `bench_slats:wood:aged` -> 4K `Planks010`, detail slot 5 (wood), silvered grain + base damp rot (zero iron rust)
//! - `plaza_bollard:concrete` -> 4K `concrete_wall_008`, detail slot 0 (concrete), rain streaks + mineral grime
//! - `cafe_canopy:fabric:clean` -> 4K `Fabric030` (fallback `white_stucco`), detail slot 2, matte woven canvas
//! - `facade_wall:brick:weathered` -> 4K `red_bricks_04`, detail slot 4 (brick), mortar grime + efflorescence
//! - `storefront_pane:glass@d8ecf4` -> global `F_GLASS` Fresnel clearcoat & reflections

use crate::glb::AlphaMode;

/// Bit shift of the 4-bit `SurfaceTag` ID inside both `GpuMaterial.flags` and `PropMaterial.flags`.
pub const SURFACE_TAG_SHIFT: u32 = 28;
pub const SURFACE_TAG_MASK: u32 = 0xf << SURFACE_TAG_SHIFT;

/// Bit shift of the 2-bit `WearTier` ID inside `GpuMaterial.flags` (bits `26..=27`).
/// (`PropMaterial` carries `WearTier` in its unused `rough_flatten` float `0.0..=3.0`.)
pub const WEAR_TIER_SHIFT: u32 = 26;
pub const WEAR_TIER_MASK: u32 = 0x3 << WEAR_TIER_SHIFT;

/// Canonical 4-bit physical substrate ID (`0..=15`) shared identically by
/// `eo-assets`, `eo-render::authored`, `eo-render::cc0`, `eo-render::props_lib`,
/// `props_types.wgsl`, `draw.wgsl`, `props_draw.wgsl`, and `geom_polish.wgsl`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SurfaceTag {
    #[default]
    Generic = 0,
    PaintedMetal = 1,
    BareMetal = 2,
    CastIron = 3,
    EmissiveGlass = 4,
    Fabric = 5,
    Wood = 6,
    Foliage = 7,
    SoilMulch = 8,
    StoneConcrete = 9,
    GlassBlock = 10,
    BronzeCopper = 11,
    RustedMetal = 12,
    Brick = 13,
    StuccoPlaster = 14,
    RubberPlastic = 15,
}

impl SurfaceTag {
    #[inline]
    pub const fn id(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn from_id(id: u32) -> Self {
        match id & 0xf {
            1 => Self::PaintedMetal,
            2 => Self::BareMetal,
            3 => Self::CastIron,
            4 => Self::EmissiveGlass,
            5 => Self::Fabric,
            6 => Self::Wood,
            7 => Self::Foliage,
            8 => Self::SoilMulch,
            9 => Self::StoneConcrete,
            10 => Self::GlassBlock,
            11 => Self::BronzeCopper,
            12 => Self::RustedMetal,
            13 => Self::Brick,
            14 => Self::StuccoPlaster,
            15 => Self::RubberPlastic,
            _ => Self::Generic,
        }
    }

    #[inline]
    pub const fn flags(self) -> u32 {
        (self as u32) << SURFACE_TAG_SHIFT
    }

    #[inline]
    pub const fn is_glass(self) -> bool {
        matches!(self, Self::EmissiveGlass | Self::GlassBlock)
    }

    /// True for bare metallic substrates whose base reflectance is metallic (`metallic >= 0.85`)
    /// before dielectric oxidation / patina / rust overlays are evaluated.
    #[inline]
    pub const fn is_bare_metal(self) -> bool {
        matches!(self, Self::BareMetal | Self::BronzeCopper)
    }

    /// True for ferrous substrates that develop iron-oxide rust (as opposed to wood/stone/fabric).
    #[inline]
    pub const fn is_ferrous(self) -> bool {
        matches!(self, Self::PaintedMetal | Self::CastIron | Self::RustedMetal)
    }

    /// True for strictly dielectric substrates whose authored glTF `metallicFactor` should be `0.0`.
    #[inline]
    pub const fn is_dielectric(self) -> bool {
        matches!(
            self,
            Self::Fabric
                | Self::Wood
                | Self::Foliage
                | Self::SoilMulch
                | Self::StoneConcrete
                | Self::Brick
                | Self::StuccoPlaster
                | Self::RubberPlastic
        )
    }

    /// Index into `eo_assets::cc0::DETAIL_SOURCES` (`0..=7`):
    /// `0` concrete, `1` asphalt, `2` stucco, `3` stone/granite, `4` brick, `5` wood, `6` metal, `7` organic.
    #[inline]
    pub const fn detail_slot(self) -> u8 {
        match self {
            Self::PaintedMetal | Self::BareMetal | Self::CastIron | Self::BronzeCopper | Self::RustedMetal => 6,
            Self::Wood => 5,
            Self::Brick => 4,
            Self::StoneConcrete => 0,
            Self::StuccoPlaster | Self::Fabric => 2,
            Self::SoilMulch | Self::Foliage => 7,
            Self::RubberPlastic | Self::Generic | Self::EmissiveGlass | Self::GlassBlock => 0,
        }
    }

    /// Expected physical linear roughness `(min, max)` for cook-time validation and calibration.
    #[inline]
    pub const fn roughness_range(self) -> (f32, f32) {
        match self {
            Self::EmissiveGlass => (0.04, 0.55),
            Self::GlassBlock => (0.14, 0.45),
            Self::BareMetal | Self::BronzeCopper => (0.15, 0.65),
            Self::PaintedMetal => (0.30, 0.78),
            Self::CastIron => (0.35, 0.86),
            Self::RustedMetal => (0.72, 0.98),
            Self::RubberPlastic => (0.35, 0.85),
            Self::Wood => (0.55, 0.94),
            Self::StoneConcrete | Self::Brick | Self::StuccoPlaster => (0.62, 0.96),
            Self::Fabric | Self::SoilMulch => (0.80, 0.98),
            Self::Foliage => (0.40, 0.85),
            Self::Generic => (0.04, 0.98),
        }
    }
}

/// 2-bit explicit wear / aging modifier (`0..=3`) parsed from `:new` / `:clean`, `:aged` / `:weathered`,
/// `:rusty` / `:heavy`, or omitted (`Auto` = realistic city outdoor default).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WearTier {
    /// No explicit wear tag: realistic outdoor city weathering for the substrate.
    #[default]
    Auto = 0,
    /// `:new`, `:clean`, `:fresh`, `:mint`, `:interior` — freshly painted / clean maintained finish.
    Clean = 1,
    /// `:aged`, `:weathered`, `:worn`, `:patina`, `:old` — clearly weathered outdoor patina & grime.
    Aged = 2,
    /// `:rusty`, `:heavy`, `:abandoned`, `:corroded`, `:rusted` — heavy corrosion / peeling / deep grime.
    Rusty = 3,
}

impl WearTier {
    #[inline]
    pub const fn id(self) -> u32 {
        self as u32
    }

    #[inline]
    pub const fn from_id(id: u32) -> Self {
        match id & 0x3 {
            1 => Self::Clean,
            2 => Self::Aged,
            3 => Self::Rusty,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub const fn gpu_flags(self) -> u32 {
        (self as u32) << WEAR_TIER_SHIFT
    }
}

/// Automatic 4K CC0 scanned PBR binding derived directly from a semantic material tag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cc0TagBinding {
    /// Preferred 4K CC0 set ID in `native/assets/cc0-manifest.json`.
    pub primary_set: &'static str,
    /// Always-resident 4K fallback set ID when `primary_set` is an optional/gated set (e.g. `Fabric030`).
    pub fallback_set: &'static str,
    /// `true` => `MODE_PAINTED` (preserves asset's own color while binding 4K normal/rough/AO/luminance);
    /// `false` => `MODE_DETAIL` (preserves scan chromatic grain scaled around the asset's tint).
    pub painted_mode: bool,
    pub normal_strength: f32,
    pub pom_m: f32,
    pub grime: f32,
    pub contrast: f32,
}

/// Opaque, single-chart maps may declare linear ORM alpha as height
/// with a `:height-6mm` token before the substrate. Zero and absent
/// declarations leave alpha alone (e.g. foliage uses it for transmission).
pub fn height_depth_m(name: &str) -> f32 {
    name.split('@').next().unwrap_or_default().split(':').skip(1)
        .find_map(|part| part.strip_prefix("height-")?.strip_suffix("mm")?.parse::<f32>().ok())
        .filter(|mm| mm.is_finite() && *mm > 0.0 && *mm <= 100.0)
        .unwrap_or(0.0) * 0.001
}

#[test]
fn material_parallax_requires_explicit_linear_height() {
    assert!((height_depth_m("seat:height-1.5mm:wood@aa5533") - 0.0015).abs() < 1e-7);
    for key in ["wall:brick", "wall:height-0mm", "a:height-NaNmm", "a:height--3mm", "a:height-1m"] {
        assert_eq!(height_depth_m(key), 0.0);
    }
}

/// Complete parsed semantic metadata from a material name (e.g. `lamp_collar:bronze:aged@d8a74d`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedMaterialTags {
    pub surface: SurfaceTag,
    pub wear: WearTier,
    /// Canonical lowercase substrate token that matched (e.g. `"bronze"`, `"granite"`, `"cast-iron"`).
    pub substrate_token: Option<String>,
    /// True when the material had an explicit `:<tag>` that did not match any known substrate or wear modifier
    /// (excluding internal engine prefixes like `structure:` or known structural markers like `flood`).
    pub unknown_trailing_tag: Option<String>,
}

impl ParsedMaterialTags {
    #[inline]
    pub const fn is_tagged(&self) -> bool {
        !matches!(self.surface, SurfaceTag::Generic) || !matches!(self.wear, WearTier::Auto)
    }

    /// Pack `(surface_tag, wear_tier)` into `GpuMaterial.flags` bits `26..=31`.
    #[inline]
    pub const fn gpu_flags(&self) -> u32 {
        self.surface.flags() | self.wear.gpu_flags()
    }

    /// Resolve the shared 4K CC0 PBR scan set for world / building / landmark / GLB rendering.
    /// Returns `None` for glass, foliage, or untagged generic materials.
    pub fn cc0_binding(&self) -> Option<Cc0TagBinding> {
        let tok = self.substrate_token.as_deref().unwrap_or("");
        let (grime_scale, norm_scale) = match self.wear {
            WearTier::Clean => (0.35, 0.85),
            WearTier::Auto => (1.0, 1.0),
            WearTier::Aged => (1.25, 1.08),
            WearTier::Rusty => (1.55, 1.18),
        };
        let b = match self.surface {
            SurfaceTag::Generic
            | SurfaceTag::EmissiveGlass
            | SurfaceTag::GlassBlock
            | SurfaceTag::Foliage => return None,
            SurfaceTag::PaintedMetal => Cc0TagBinding {
                primary_set: "blue_metal_plate",
                fallback_set: "blue_metal_plate",
                painted_mode: true,
                normal_strength: 0.65,
                pom_m: 0.0,
                grime: 0.28,
                contrast: 0.78,
            },
            SurfaceTag::BareMetal => Cc0TagBinding {
                primary_set: if matches!(tok, "stainless" | "chrome" | "aluminum" | "aluminium") {
                    "Metal049A"
                } else {
                    "blue_metal_plate"
                },
                fallback_set: "blue_metal_plate",
                painted_mode: true,
                normal_strength: 0.50,
                pom_m: 0.0,
                grime: 0.18,
                contrast: 0.65,
            },
            SurfaceTag::CastIron => Cc0TagBinding {
                primary_set: "blue_metal_plate",
                fallback_set: "blue_metal_plate",
                painted_mode: true,
                normal_strength: 0.74,
                pom_m: 0.0,
                grime: 0.34,
                contrast: 0.82,
            },
            SurfaceTag::BronzeCopper => Cc0TagBinding {
                primary_set: "blue_metal_plate",
                fallback_set: "blue_metal_plate",
                painted_mode: true,
                normal_strength: 0.58,
                pom_m: 0.0,
                grime: 0.28,
                contrast: 0.72,
            },
            SurfaceTag::RustedMetal => Cc0TagBinding {
                primary_set: if tok == "corrugated" {
                    "corrugated_iron_02"
                } else {
                    "blue_metal_plate"
                },
                fallback_set: "blue_metal_plate",
                painted_mode: true,
                normal_strength: 0.88,
                pom_m: 0.0,
                grime: 0.48,
                contrast: 0.90,
            },
            SurfaceTag::Wood => Cc0TagBinding {
                primary_set: if matches!(self.wear, WearTier::Clean) {
                    "WoodSiding009"
                } else {
                    "Planks010"
                },
                fallback_set: "WoodSiding009",
                painted_mode: false,
                normal_strength: 0.95,
                pom_m: 0.0,
                grime: 0.30,
                contrast: 0.85,
            },
            SurfaceTag::StoneConcrete => {
                let (primary, fallback, norm, grime) = match tok {
                    "granite" => ("granite_wall", "granite_wall", 0.90, 0.35),
                    "marble" => ("Marble012", "white_sandstone_blocks_02", 0.30, 0.12),
                    "stone" | "sandstone" | "limestone" | "aged-stone" => {
                        ("white_sandstone_blocks_02", "white_sandstone_blocks_02", 0.85, 0.32)
                    }
                    "weathered-concrete" | "aged-concrete" => {
                        ("concrete_floor_worn_001", "concrete_wall_008", 0.88, 0.36)
                    }
                    _ => ("concrete_wall_008", "concrete_wall_008", 0.82, 0.30),
                };
                Cc0TagBinding {
                    primary_set: primary,
                    fallback_set: fallback,
                    painted_mode: false,
                    normal_strength: norm,
                    pom_m: 0.0,
                    grime,
                    contrast: 0.82,
                }
            }
            SurfaceTag::Brick => {
                let (primary, fallback) = match tok {
                    "terracotta" | "tile" | "glazed-tile" => {
                        ("rectangular_facade_tiles", "red_bricks_04")
                    }
                    "aged-brick" | "weathered-brick" => ("brick_wall_006", "red_bricks_04"),
                    _ if matches!(self.wear, WearTier::Aged | WearTier::Rusty) => {
                        ("brick_wall_006", "red_bricks_04")
                    }
                    _ => ("red_bricks_04", "red_bricks_04"),
                };
                Cc0TagBinding {
                    primary_set: primary,
                    fallback_set: fallback,
                    painted_mode: false,
                    normal_strength: 1.00,
                    pom_m: 0.006,
                    grime: 0.38,
                    contrast: 0.88,
                }
            }
            SurfaceTag::StuccoPlaster => Cc0TagBinding {
                primary_set: if matches!(tok, "plaster" | "aged-stucco" | "weathered-stucco")
                    || matches!(self.wear, WearTier::Aged | WearTier::Rusty)
                {
                    "plastered_wall_02"
                } else {
                    "white_stucco"
                },
                fallback_set: "white_stucco",
                painted_mode: true,
                normal_strength: 0.85,
                pom_m: 0.0,
                grime: 0.28,
                contrast: 0.85,
            },
            SurfaceTag::Fabric => Cc0TagBinding {
                primary_set: "Fabric030",
                fallback_set: "white_stucco",
                painted_mode: true,
                normal_strength: 0.55,
                pom_m: 0.0,
                grime: 0.16,
                contrast: 0.55,
            },
            SurfaceTag::SoilMulch => Cc0TagBinding {
                primary_set: "park_dirt",
                fallback_set: "park_dirt",
                painted_mode: false,
                normal_strength: 0.92,
                pom_m: 0.0,
                grime: 0.20,
                contrast: 0.88,
            },
            SurfaceTag::RubberPlastic => Cc0TagBinding {
                primary_set: if tok == "rubber" { "Rubber004" } else { "Plastic018B" },
                fallback_set: "concrete_wall_008",
                painted_mode: true,
                normal_strength: 0.42,
                pom_m: 0.0,
                grime: 0.18,
                contrast: 0.55,
            },
        };
        Some(Cc0TagBinding {
            normal_strength: (b.normal_strength * norm_scale).clamp(0.15, 1.35),
            grime: (b.grime * grime_scale).clamp(0.05, 0.72),
            ..b
        })
    }
}

/// Extract the trailing semantic `:tag` segment from a material name
/// (stripping any `@rrggbb` tint suffix, e.g. `window:glass@d8ecf4` -> `"glass"`).
pub fn trailing_tag(name: &str) -> Option<&str> {
    let base = name.split('@').next().unwrap_or(name);
    let (_, tag) = base.rsplit_once(':')?;
    let tag = tag.trim();
    (!tag.is_empty()).then_some(tag)
}

fn match_wear_token(tok: &str) -> Option<WearTier> {
    match tok {
        "new" | "clean" | "fresh" | "mint" | "interior" => Some(WearTier::Clean),
        "aged" | "weathered" | "worn" | "patina" | "old" => Some(WearTier::Aged),
        "rusty" | "heavy" | "abandoned" | "corroded" | "rusted" => Some(WearTier::Rusty),
        _ => None,
    }
}

fn match_substrate_token(tok: &str) -> Option<(SurfaceTag, Option<WearTier>)> {
    let hit = match tok {
        "painted-metal" | "enamel" | "powder-coat" | "painted-steel" | "painted-iron" | "lacquered-metal" => {
            (SurfaceTag::PaintedMetal, None)
        }
        "metal" | "metallic" | "bare-metal" | "chrome" | "stainless" | "zinc" | "aluminum" | "aluminium"
        | "galvanized" | "mirror" | "silvered-glass" => (SurfaceTag::BareMetal, None),
        "cast-iron" | "iron" | "steel" | "wrought-iron" => (SurfaceTag::CastIron, None),
        "bronze" | "brass" | "copper" => (SurfaceTag::BronzeCopper, None),
        "patina-bronze" | "aged-bronze" | "aged-copper" => (SurfaceTag::BronzeCopper, Some(WearTier::Aged)),
        "rusted-metal" | "rust" | "rusty-metal" | "corten" | "weathered-steel" | "oxidized-iron"
        | "rusted-iron" => (SurfaceTag::RustedMetal, Some(WearTier::Rusty)),
        "emissive-glass" | "lamp-glass" | "glass" | "clear-glass" | "frosted-glass" | "window-glass" | "glazing" | "window" => {
            (SurfaceTag::EmissiveGlass, None)
        }
        "glass-block" | "glassblock" => (SurfaceTag::GlassBlock, None),
        "fabric" | "canvas" | "awning" | "cloth" | "umbrella" => (SurfaceTag::Fabric, None),
        "wood" | "timber" | "cedar" | "planks" | "lumber" | "redwood" => (SurfaceTag::Wood, None),
        "aged-wood" | "weathered-wood" => (SurfaceTag::Wood, Some(WearTier::Aged)),
        "foliage" | "leaf" | "leaves" | "plant" => (SurfaceTag::Foliage, None),
        "soil" | "organic-mulch" | "mulch" | "dirt" | "bark-mulch" | "earth" => (SurfaceTag::SoilMulch, None),
        "concrete" | "precast" | "cement" | "stone" | "granite" | "sandstone" | "limestone" | "marble" => {
            (SurfaceTag::StoneConcrete, None)
        }
        "weathered-concrete" | "aged-concrete" | "aged-stone" => {
            (SurfaceTag::StoneConcrete, Some(WearTier::Aged))
        }
        "brick" | "masonry" | "terracotta" | "tile" | "glazed-tile" => (SurfaceTag::Brick, None),
        "aged-brick" | "weathered-brick" => (SurfaceTag::Brick, Some(WearTier::Aged)),
        "stucco" | "plaster" | "render" => (SurfaceTag::StuccoPlaster, None),
        "aged-stucco" | "weathered-stucco" => (SurfaceTag::StuccoPlaster, Some(WearTier::Aged)),
        "rubber" | "plastic" | "polymer" | "vinyl" | "hdpe" => (SurfaceTag::RubberPlastic, None),
        _ => return None,
    };
    Some(hit)
}

/// Parse all semantic `:substrate` and `:wear` tags from a glTF, kit, structure, or prop material name.
///
/// Supports both `<name>:<substrate>[:<wear>][@rrggbb]` and `<name>:<wear>:<substrate>[@rrggbb]`.
/// Names with no `:` return `ParsedMaterialTags::default()` (`Generic`, `Auto`).
pub fn parse_material_tags(name: &str) -> ParsedMaterialTags {
    let base = name.split('@').next().unwrap_or(name);
    let mut parts = base.split(':');
    let _head = parts.next();
    let tail: Vec<&str> = parts.map(str::trim).filter(|s| !s.is_empty()).collect();
    if tail.is_empty() {
        return ParsedMaterialTags::default();
    }

    let mut surface = SurfaceTag::Generic;
    let mut wear = WearTier::Auto;
    let mut implied_wear: Option<WearTier> = None;
    let mut substrate_token: Option<String> = None;
    let mut explicit_wear = false;

    for raw in tail.iter().rev() {
        let tok = raw.to_ascii_lowercase();
        if !explicit_wear {
            if let Some(w) = match_wear_token(&tok) {
                wear = w;
                explicit_wear = true;
                continue;
            }
        }
        if matches!(surface, SurfaceTag::Generic) {
            if let Some((st, iw)) = match_substrate_token(&tok) {
                surface = st;
                implied_wear = iw;
                substrate_token = Some(tok);
            }
        }
    }

    // Bare `:rusty` / `:rusted` / `:corroded` without an explicit substrate implies `RustedMetal`.
    if matches!(surface, SurfaceTag::Generic) && matches!(wear, WearTier::Rusty) {
        if let Some(last) = tail.last() {
            let l = last.to_ascii_lowercase();
            if matches!(l.as_str(), "rusty" | "rusted" | "corroded") {
                surface = SurfaceTag::RustedMetal;
                substrate_token = Some(l);
            }
        }
    }

    if !explicit_wear {
        if let Some(iw) = implied_wear {
            wear = iw;
        }
    }

    let unknown_trailing_tag = if matches!(surface, SurfaceTag::Generic) && !explicit_wear {
        tail.last().map(|s| s.to_ascii_lowercase())
    } else {
        None
    };

    ParsedMaterialTags {
        surface,
        wear,
        substrate_token,
        unknown_trailing_tag,
    }
}

/// A silvered face is opaque. Preserve the existing house mirror convention
/// while avoiding substring matches on frames, housings and lights.
pub fn is_mirror(name: &str) -> bool {
    let parsed = parse_material_tags(name);
    match parsed.substrate_token.as_deref() {
        Some("mirror" | "silvered-glass") => true,
        Some("chrome") => name.split(':').next().is_some_and(|base| base.eq_ignore_ascii_case("mirror")),
        _ => name.eq_ignore_ascii_case("mirror"),
    }
}

/// True when a glTF material should bind the global glass shader (`F_GLASS`).
pub fn is_glass_material_name(name: &str, alpha_mode: AlphaMode) -> bool {
    if is_mirror(name) { return false; }
    let parsed = parse_material_tags(name);
    if parsed.surface.is_glass() {
        return true;
    }
    let name_lc = name.to_ascii_lowercase();
    alpha_mode == AlphaMode::Blend
        && (name_lc.contains("glass")
            || name_lc.contains("polycarb")
            || name_lc.contains("acrylic")
            || name_lc.contains("globe")
            || name_lc.contains("dome")
            || name_lc.contains("lens"))
}

/// True when a glTF material carries an explicit bare-metallic tag
/// (`:metallic`, `:metal`, `:bare-metal`, `:chrome`, `:stainless`, `:brass`,
/// `:copper`, `:bronze`, `:zinc`, `:aluminum`, `:aluminium`).
/// Excludes `:painted-metal` and `:rusted-metal` (dielectric paint / iron-oxide crust).
pub fn is_bare_metallic_tag(name: &str) -> bool {
    parse_material_tags(name).surface.is_bare_metal()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_substrates_wear_modifiers_and_tints() {
        let p = parse_material_tags("lamp_collar:bronze:aged@d8a74d");
        assert_eq!(p.surface, SurfaceTag::BronzeCopper);
        assert_eq!(p.wear, WearTier::Aged);
        assert_eq!(p.substrate_token.as_deref(), Some("bronze"));
        assert!(p.surface.is_bare_metal());
        assert_eq!(p.surface.detail_slot(), 6);

        let p2 = parse_material_tags("hydrant:cast-iron:rusty");
        assert_eq!(p2.surface, SurfaceTag::CastIron);
        assert_eq!(p2.wear, WearTier::Rusty);
        assert!(p2.surface.is_ferrous());

        // Reversed modifier order works too.
        let p3 = parse_material_tags("bench_slat:aged:wood");
        assert_eq!(p3.surface, SurfaceTag::Wood);
        assert_eq!(p3.wear, WearTier::Aged);
        assert_eq!(p3.surface.detail_slot(), 5);
        assert!(!p3.surface.is_ferrous());

        // Compound hyphenated tags imply their wear tier unless overridden.
        let p4 = parse_material_tags("beam:corten");
        assert_eq!(p4.surface, SurfaceTag::RustedMetal);
        assert_eq!(p4.wear, WearTier::Rusty);

        let p5 = parse_material_tags("trim:painted-metal:clean");
        assert_eq!(p5.surface, SurfaceTag::PaintedMetal);
        assert_eq!(p5.wear, WearTier::Clean);

        // Untagged names remain strictly Generic / Auto.
        let p6 = parse_material_tags("plain_wall_mesh");
        assert_eq!(p6.surface, SurfaceTag::Generic);
        assert_eq!(p6.wear, WearTier::Auto);
        assert!(!p6.is_tagged());
    }

    #[test]
    fn cc0_bindings_cover_every_opaque_substrate_and_skip_glass() {
        let cases = [
            ("post:painted-metal", "blue_metal_plate", true),
            ("trim:stainless", "Metal049A", true),
            ("base:cast-iron", "blue_metal_plate", true),
            ("bell:bronze:aged", "blue_metal_plate", true),
            ("girder:corten", "blue_metal_plate", true),
            ("bench:wood", "Planks010", false),
            ("bench:wood:new", "WoodSiding009", false),
            ("pier:concrete", "concrete_wall_008", false),
            ("curb:granite", "granite_wall", false),
            ("facade:brick", "red_bricks_04", false),
            ("wall:stucco", "white_stucco", true),
            ("wall:stucco:aged", "plastered_wall_02", true),
            ("awning:fabric", "Fabric030", true),
            ("planter:soil", "park_dirt", false),
            ("bumper:rubber", "Rubber004", true),
        ];
        for (name, want_set, want_painted) in cases {
            let parsed = parse_material_tags(name);
            let b = parsed
                .cc0_binding()
                .unwrap_or_else(|| panic!("expected CC0 binding for `{name}`"));
            assert_eq!(b.primary_set, want_set, "wrong CC0 set for `{name}`");
            assert_eq!(b.painted_mode, want_painted, "wrong mode for `{name}`");
        }
        assert!(parse_material_tags("window:glass@d8ecf4").cc0_binding().is_none());
        assert!(parse_material_tags("planter:foliage").cc0_binding().is_none());
        assert!(parse_material_tags("untagged").cc0_binding().is_none());
    }

    #[test]
    fn glass_and_bare_metal_helpers_preserve_existing_contracts() {
        for name in ["mirror:chrome", "cabinet:mirror:clean", "lift:silvered-glass", "Mirror"] {
            assert!(is_mirror(name));
            assert!(!is_glass_material_name(name, AlphaMode::Blend));
        }
        for name in ["mirror_frame:chrome", "mirror housing", "mirror:wood", "mirror:glass"] {
            assert!(!is_mirror(name));
        }
        for name in ["roof:glazing", "door:window:aged"] {
            assert!(is_glass_material_name(name, AlphaMode::Opaque));
        }
        assert_eq!(trailing_tag("window:glass@d8ecf4"), Some("glass"));
        assert!(is_glass_material_name("canopy:glass", AlphaMode::Opaque));
        assert!(is_glass_material_name("canopy:glass:clean", AlphaMode::Opaque));
        assert!(!is_glass_material_name("clear_pane", AlphaMode::Blend));
        assert!(is_glass_material_name("clear_glass", AlphaMode::Blend));
        assert!(!is_glass_material_name("glass_frame", AlphaMode::Opaque));
        assert!(is_bare_metallic_tag("trim:metallic"));
        assert!(is_bare_metallic_tag("cap:chrome"));
        assert!(is_bare_metallic_tag("collar:bronze:aged"));
        assert!(!is_bare_metallic_tag("pole:painted-metal"));
        assert!(!is_bare_metallic_tag("beam:rusted-metal"));
    }

    #[test]
    fn gpu_flags_roundtrip_without_colliding_with_existing_bits() {
        let p = parse_material_tags("collar:bronze:rusty");
        let f = p.gpu_flags();
        assert_eq!(SurfaceTag::from_id(f >> SURFACE_TAG_SHIFT), SurfaceTag::BronzeCopper);
        assert_eq!(WearTier::from_id(f >> WEAR_TIER_SHIFT), WearTier::Rusty);
        assert_eq!(f & ((1u32 << 26) - 1), 0, "must leave bits 0..=25 untouched");
    }
}
