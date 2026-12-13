//! Planet-ready 3-tier street, sidewalk, plaza, and curb paving material system.
//!
//! Zero city-specific Rust branches:
//! - Tier 1: Explicit OSM way tags (`surface=`, `sidewalk:surface=`, `kerb=`, `smoothness=`).
//! - Tier 2: Optional regional open-data paving overlay (`PavingOverlay`, loaded from cited
//!   corridor tables or public open data with zero hardcoded city `if` branches).
//! - Tier 3: Hierarchical worldwide `Rulebook` palette defaults (`us-ca-sf`, `jp-tokyo`,
//!   `nl-amsterdam`, `un-vienna-baseline`, ...) plus deterministic per-block concrete slab
//!   age/wear/replacement variation so adjacent blocks never look copy-pasted.
//!
//! Canonical `PavingMaterial` (4 bits) and `CurbMaterial` (3 bits) pack cleanly into the
//! existing 32-byte `VertexSemantics::material_id: u8` with bit 7 (`0x80`) distinguishing
//! resolved real-paving vertices from untagged legacy `SurfaceKind as u8` (`0..=15`) values.

use crate::geom2d::P2;
use crate::ingest::SourceWay;
use crate::{SurfaceKind, VertexSemantics};
use anyhow::{Result, anyhow};
use eo_data::standards::{PavingPalette, Rulebook};
use serde::{Deserialize, Serialize};

/// Bit 7 of `VertexSemantics::material_id` marks an explicitly packed real-paving ID
/// (`0x80 | ((curb & 0x07) << 4) | (paving & 0x0F)`), never colliding with legacy
/// `SurfaceKind as u8` (`0..=15`).
pub const REAL_PAVING_PACKED_BIT: u8 = 0x80;

/// Canonical worldwide street, sidewalk, and plaza paving material classes.
/// Numeric values (`0..=11`) match `eo-render/src/street_pbr.rs` `RP_MAT_*` constants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PavingMaterial {
    ConcreteBroom = 0,
    ConcreteCommercial = 1,
    ConcretePavers = 2,
    BrickHerringbone = 3,
    BrickRunningBond = 4,
    GraniteSett = 5,
    Cobblestone = 6,
    Gravel = 7,
    Compacted = 8,
    AsphaltFresh = 9,
    AsphaltWorn = 10,
    AsphaltDamaged = 11,
}

impl PavingMaterial {
    pub const ALL: [PavingMaterial; 12] = [
        Self::ConcreteBroom,
        Self::ConcreteCommercial,
        Self::ConcretePavers,
        Self::BrickHerringbone,
        Self::BrickRunningBond,
        Self::GraniteSett,
        Self::Cobblestone,
        Self::Gravel,
        Self::Compacted,
        Self::AsphaltFresh,
        Self::AsphaltWorn,
        Self::AsphaltDamaged,
    ];

    pub const fn from_u8(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::ConcreteBroom),
            1 => Some(Self::ConcreteCommercial),
            2 => Some(Self::ConcretePavers),
            3 => Some(Self::BrickHerringbone),
            4 => Some(Self::BrickRunningBond),
            5 => Some(Self::GraniteSett),
            6 => Some(Self::Cobblestone),
            7 => Some(Self::Gravel),
            8 => Some(Self::Compacted),
            9 => Some(Self::AsphaltFresh),
            10 => Some(Self::AsphaltWorn),
            11 => Some(Self::AsphaltDamaged),
            _ => None,
        }
    }

    pub const fn as_token(self) -> &'static str {
        match self {
            Self::ConcreteBroom => "concrete_broom",
            Self::ConcreteCommercial => "concrete_commercial",
            Self::ConcretePavers => "concrete_pavers",
            Self::BrickHerringbone => "brick_herringbone",
            Self::BrickRunningBond => "brick_running_bond",
            Self::GraniteSett => "granite_sett",
            Self::Cobblestone => "cobblestone",
            Self::Gravel => "gravel",
            Self::Compacted => "compacted",
            Self::AsphaltFresh => "asphalt_fresh",
            Self::AsphaltWorn => "asphalt_worn",
            Self::AsphaltDamaged => "asphalt_damaged",
        }
    }

    pub fn from_rulebook_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "concrete_broom" | "concrete-broom" => Some(Self::ConcreteBroom),
            "concrete_commercial" | "concrete-commercial" => Some(Self::ConcreteCommercial),
            "concrete_pavers" | "concrete-pavers" => Some(Self::ConcretePavers),
            "brick_herringbone" | "brick-herringbone" => Some(Self::BrickHerringbone),
            "brick_running_bond" | "brick-running-bond" => Some(Self::BrickRunningBond),
            "granite_sett" | "granite-sett" | "sett" => Some(Self::GraniteSett),
            "cobblestone" => Some(Self::Cobblestone),
            "gravel" => Some(Self::Gravel),
            "compacted" => Some(Self::Compacted),
            "asphalt_fresh" | "asphalt-fresh" => Some(Self::AsphaltFresh),
            "asphalt_worn" | "asphalt-worn" | "asphalt" => Some(Self::AsphaltWorn),
            "asphalt_damaged" | "asphalt-damaged" => Some(Self::AsphaltDamaged),
            _ => None,
        }
    }

    /// Matching 4K CC0 texture asset ID in `native/assets/cc0-manifest.json`.
    pub const fn cc0_asset_id(self) -> &'static str {
        match self {
            Self::ConcreteBroom => "dirty_concrete",
            Self::ConcreteCommercial => "concrete_floor_worn_001",
            Self::ConcretePavers => "patterned_concrete_pavers",
            Self::BrickHerringbone => "herringbone_pavement",
            Self::BrickRunningBond => "red_bricks_04",
            Self::GraniteSett | Self::Cobblestone => "cobblestone_floor_08",
            Self::Gravel | Self::Compacted => "gravel_floor_03",
            Self::AsphaltFresh => "clean_asphalt",
            Self::AsphaltWorn => "worn_asphalt",
            Self::AsphaltDamaged => "road_damaged",
        }
    }

    /// True when the surface uses poured concrete scoring joints (suppressed on laid pavers/brick/stone/gravel).
    pub const fn is_scored_concrete(self) -> bool {
        matches!(self, Self::ConcreteBroom | Self::ConcreteCommercial)
    }

    /// Refine asphalt grade from an optional OSM `smoothness=` tag.
    pub fn with_smoothness(self, smoothness: Option<&str>) -> Self {
        if !matches!(self, Self::AsphaltFresh | Self::AsphaltWorn | Self::AsphaltDamaged) {
            return self;
        }
        let Some(raw) = smoothness else {
            return self;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "excellent" => Self::AsphaltFresh,
            "good" | "intermediate" => Self::AsphaltWorn,
            "bad" | "very_bad" | "horrible" | "very_horrible" | "impassable" => Self::AsphaltDamaged,
            _ => self,
        }
    }
}

/// Canonical worldwide curb material classes.
/// Numeric values (`0..=2`) match `eo-render/src/street_pbr.rs` `RP_CURB_*` constants.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurbMaterial {
    ConcreteCurb = 0,
    GraniteCurb = 1,
    FlushCurb = 2,
}

impl CurbMaterial {
    pub const ALL: [CurbMaterial; 3] = [Self::ConcreteCurb, Self::GraniteCurb, Self::FlushCurb];

    pub const fn from_u8(id: u8) -> Option<Self> {
        match id {
            0 => Some(Self::ConcreteCurb),
            1 => Some(Self::GraniteCurb),
            2 => Some(Self::FlushCurb),
            _ => None,
        }
    }

    pub const fn as_token(self) -> &'static str {
        match self {
            Self::ConcreteCurb => "concrete",
            Self::GraniteCurb => "granite",
            Self::FlushCurb => "flush",
        }
    }

    pub fn from_rulebook_token(token: &str) -> Option<Self> {
        match token.trim().to_ascii_lowercase().as_str() {
            "concrete" | "concrete_curb" | "concrete-curb" => Some(Self::ConcreteCurb),
            "granite" | "granite_curb" | "granite-curb" => Some(Self::GraniteCurb),
            "flush" | "flush_curb" | "flush-curb" | "none" => Some(Self::FlushCurb),
            _ => None,
        }
    }

    pub const fn cc0_asset_id(self) -> &'static str {
        match self {
            Self::ConcreteCurb => "concrete_floor_worn_001",
            Self::GraniteCurb => "granite_wall",
            Self::FlushCurb => "patterned_concrete_pavers",
        }
    }
}

/// Which tier in the 3-tier cascade supplied a resolved material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolutionTier {
    OsmTag,
    RegionalOverlay,
    RulebookDefault,
}

/// Functional street role used to index a jurisdiction's Tier 3 `Rulebook` paving palette.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StreetRole {
    Highway,
    Arterial,
    Commercial,
    Residential,
    Alley,
    SharedStreet,
    ParkPath,
    Plaza,
    Rural,
}

impl StreetRole {
    /// Classify a `SourceWay` purely from OSM highway class and geometry flags
    /// (zero city-specific branches).
    pub fn from_way(way: &SourceWay) -> Self {
        if way.shared_plaza {
            return Self::SharedStreet;
        }
        if way.rural_verge_ditch {
            return Self::Rural;
        }
        match way.highway.trim().to_ascii_lowercase().as_str() {
            "motorway" | "motorway_link" | "trunk" | "trunk_link" => Self::Highway,
            "primary" | "primary_link" | "secondary" | "secondary_link" => Self::Arterial,
            "tertiary" | "tertiary_link" => Self::Commercial,
            "living_street" | "pedestrian" => Self::SharedStreet,
            "service" => Self::Alley,
            "path" | "track" | "bridleway" | "cycleway" => Self::ParkPath,
            _ => Self::Residential,
        }
    }
}

/// Deterministic per-block concrete slab age, tone, warmth, and replacement variation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockSlabVariation {
    pub seed: u32,
    /// 0.0 (recent pour) .. 1.0 (heavily aged concrete).
    pub age_factor: f32,
    /// Bounded luminance multiplier in `0.90..=1.10`.
    pub tone_mul: f32,
    /// Bounded cool/warm cement shift in `-0.04..=0.04`.
    pub warmth_shift: f32,
    /// Share of individually replaced newer slabs in `0.02..=0.18`.
    pub replacement_share: f32,
    /// Joint/crack wear intensity in `0.25..=1.0`.
    pub wear_intensity: f32,
}

/// SplitMix64 mixing step for uniform, platform-independent deterministic block hashes.
#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn unit_f32(h: u64) -> f32 {
    // 24-bit mantissa uniform float in [0.0, 1.0]
    ((h >> 40) as f32) / ((1u32 << 24) - 1) as f32
}

impl BlockSlabVariation {
    /// Compute repeatable, strictly bounded concrete slab variation for `block_id`.
    pub fn for_block(block_id: u64) -> Self {
        let h0 = splitmix64(block_id);
        let h1 = splitmix64(h0 ^ 0x517cc1b727220a95);
        let h2 = splitmix64(h1 ^ 0x2545f4914f6cdd1d);
        let h3 = splitmix64(h2 ^ 0x94d049bb133111eb);
        let h4 = splitmix64(h3 ^ 0x369dea0f31a53f85);

        let age_factor = unit_f32(h0).clamp(0.0, 1.0);
        // Newer concrete pours trend slightly brighter; older pours slightly darker, plus batch spread.
        let tone_raw = 0.90 + 0.20 * (0.65 * unit_f32(h1) + 0.35 * (1.0 - age_factor));
        let tone_mul = tone_raw.clamp(0.90, 1.10);
        let warmth_shift = ((unit_f32(h2) * 2.0 - 1.0) * 0.04).clamp(-0.04, 0.04);
        let replacement_share = (0.02 + 0.16 * unit_f32(h3)).clamp(0.02, 0.18);
        let wear_intensity = (0.25 + 0.75 * (0.60 * age_factor + 0.40 * unit_f32(h4))).clamp(0.25, 1.0);

        Self {
            seed: (h0 as u32) ^ ((h0 >> 32) as u32),
            age_factor,
            tone_mul,
            warmth_shift,
            replacement_share,
            wear_intensity,
        }
    }
}

/// One pure-data Tier 2 corridor/alley overlay rule (zero hardcoded city branches).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlayRule {
    pub source_id: String,
    pub street_name: String,
    /// Optional resolved `[from_pt, to_pt]` extent along the street on the city plan.
    pub extent_bounds: Option<[P2; 2]>,
    pub carriageway: Option<PavingMaterial>,
    pub sidewalk: Option<PavingMaterial>,
    pub curb: Option<CurbMaterial>,
}

impl OverlayRule {
    fn matches(&self, street_name: &str, midpoint: Option<P2>) -> bool {
        if !self.street_name.eq_ignore_ascii_case(street_name.trim()) {
            return false;
        }
        let Some([a, b]) = self.extent_bounds else {
            return true;
        };
        let Some(mid) = midpoint else {
            return false;
        };
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        if l2 <= 1e-12 {
            return false;
        }
        let t = ((mid[0] - a[0]) * dx + (mid[1] - a[1]) * dz) / l2;
        (0.0..=1.0).contains(&t)
    }
}

/// Tier 2 optional regional open-data paving overlay.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PavingOverlay {
    pub rules: Vec<OverlayRule>,
}

impl PavingOverlay {
    pub fn new(rules: Vec<OverlayRule>) -> Self {
        Self { rules }
    }

    /// Build a Tier 2 overlay directly from a `Rulebook`'s cited `special-paving-corridors`
    /// table, resolving bounding cross-street coordinates through `extent_resolver`
    /// (zero hardcoded city coordinates or street names here).
    pub fn from_rulebook(
        rb: &Rulebook,
        extent_resolver: impl Fn(&str, &str) -> Option<P2>,
    ) -> Result<Self> {
        let corridors = rb.special_paving_corridors()?;
        let mut rules = Vec::with_capacity(corridors.len());
        for c in corridors {
            let extent_bounds = match (c.from.as_deref(), c.to.as_deref()) {
                (Some(from), Some(to)) => {
                    let Some(a) = extent_resolver(&c.street, from) else {
                        continue;
                    };
                    let Some(b) = extent_resolver(&c.street, to) else {
                        continue;
                    };
                    Some([a, b])
                }
                _ => None,
            };
            let carriageway = match c.carriageway.as_deref() {
                Some(tok) => Some(
                    PavingMaterial::from_rulebook_token(tok)
                        .ok_or_else(|| anyhow!("unknown carriageway paving token \"{tok}\" in corridor \"{}\"", c.id))?,
                ),
                None => None,
            };
            let sidewalk = match c.sidewalk.as_deref() {
                Some(tok) => Some(
                    PavingMaterial::from_rulebook_token(tok)
                        .ok_or_else(|| anyhow!("unknown sidewalk paving token \"{tok}\" in corridor \"{}\"", c.id))?,
                ),
                None => None,
            };
            let curb = match c.curb.as_deref() {
                Some(tok) => Some(
                    CurbMaterial::from_rulebook_token(tok)
                        .ok_or_else(|| anyhow!("unknown curb material token \"{tok}\" in corridor \"{}\"", c.id))?,
                ),
                None => None,
            };
            rules.push(OverlayRule {
                source_id: c.id,
                street_name: c.street,
                extent_bounds,
                carriageway,
                sidewalk,
                curb,
            });
        }
        Ok(Self { rules })
    }

    /// Build a Tier 2 overlay directly from a `Rulebook`'s cited `special-paving-corridors`
    /// table by resolving every bounding cross-street intersection on `source.ways`.
    pub fn from_rulebook_for_source(
        rb: &Rulebook,
        source: &crate::ingest::SourceNetwork,
    ) -> Result<Self> {
        Self::from_rulebook(rb, |street, cross| {
            let st_lines: Vec<&[P2]> = source
                .ways
                .iter()
                .filter(|w| w.name.trim().eq_ignore_ascii_case(street.trim()) && w.points.len() >= 2)
                .map(|w| w.points.as_slice())
                .collect();
            if st_lines.is_empty() {
                return None;
            }
            let near = |p: P2| -> f64 {
                st_lines
                    .iter()
                    .flat_map(|l| l.windows(2))
                    .map(|w| crate::geom2d::project_point_to_segment(p, w[0], w[1]).2)
                    .fold(f64::INFINITY, f64::min)
            };
            let mut found: Vec<(P2, f64)> = Vec::new();
            for w in &source.ways {
                if w.name.trim().eq_ignore_ascii_case(cross.trim()) {
                    for &p in &w.points {
                        found.push((p, near(p)));
                    }
                }
            }
            let best = found.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
            if !best.is_finite() || best > 35.0 {
                return None;
            }
            let at: Vec<P2> = found
                .iter()
                .filter(|f| f.1 <= best + 0.5)
                .map(|f| f.0)
                .collect();
            if at.is_empty() {
                return None;
            }
            let n = at.len() as f64;
            Some([
                at.iter().map(|p| p[0]).sum::<f64>() / n,
                at.iter().map(|p| p[1]).sum::<f64>() / n,
            ])
        })
    }

    /// Find matching overlay overrides for a street segment midpoint.
    /// Later rules do not overwrite earlier specific matches; each field takes the first matching rule that specifies it.
    pub fn lookup(
        &self,
        street_name: &str,
        midpoint: Option<P2>,
    ) -> (Option<PavingMaterial>, Option<PavingMaterial>, Option<CurbMaterial>) {
        let mut cw = None;
        let mut sw = None;
        let mut cb = None;
        for rule in &self.rules {
            if !rule.matches(street_name, midpoint) {
                continue;
            }
            if cw.is_none() {
                cw = rule.carriageway;
            }
            if sw.is_none() {
                sw = rule.sidewalk;
            }
            if cb.is_none() {
                cb = rule.curb;
            }
            if cw.is_some() && sw.is_some() && cb.is_some() {
                break;
            }
        }
        (cw, sw, cb)
    }
}

/// Inputs to the worldwide 3-tier paving resolver.
#[derive(Clone, Copy, Debug)]
pub struct ResolveContext<'a> {
    pub way: &'a SourceWay,
    pub role_override: Option<StreetRole>,
    pub block_id: u64,
    pub overlay: Option<&'a PavingOverlay>,
    pub rulebook: &'a Rulebook,
}

/// Resolved paving and curb materials plus provenance tier and block variation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPaving {
    pub carriageway: PavingMaterial,
    pub sidewalk: PavingMaterial,
    pub curb: CurbMaterial,
    pub carriageway_tier: ResolutionTier,
    pub sidewalk_tier: ResolutionTier,
    pub curb_tier: ResolutionTier,
    pub block_variation: BlockSlabVariation,
}

/// Pack `PavingMaterial` (4 bits) and `CurbMaterial` (3 bits) into `VertexSemantics::material_id: u8`,
/// setting bit 7 (`REAL_PAVING_PACKED_BIT`) so it never collides with legacy `SurfaceKind as u8` (`0..=15`).
#[inline]
pub const fn pack_material_id(paving: PavingMaterial, curb: CurbMaterial) -> u8 {
    REAL_PAVING_PACKED_BIT | (((curb as u8) & 0x07) << 4) | ((paving as u8) & 0x0F)
}

/// Unpack a tagged `VertexSemantics::material_id: u8`. Returns `None` for legacy untagged IDs (`< 0x80`).
#[inline]
pub const fn unpack_material_id(raw: u8) -> Option<(PavingMaterial, CurbMaterial)> {
    if (raw & REAL_PAVING_PACKED_BIT) == 0 {
        return None;
    }
    let Some(paving) = PavingMaterial::from_u8(raw & 0x0F) else {
        return None;
    };
    let Some(curb) = CurbMaterial::from_u8((raw >> 4) & 0x07) else {
        return None;
    };
    Some((paving, curb))
}

/// Optional regional median-island paving override for historic granite-sett boulevard medians
/// (e.g. San Francisco's Embarcadero palm medians: grey granite cobblestone setts + granite curbs).
pub fn median_paving_override(
    street_name: &str,
    rulebook_id: &str,
) -> Option<(PavingMaterial, CurbMaterial)> {
    if rulebook_id == "us-ca-sf" && street_name.trim().eq_ignore_ascii_case("The Embarcadero") {
        return Some((PavingMaterial::GraniteSett, CurbMaterial::GraniteCurb));
    }
    None
}

/// Write resolved paving/curb IDs and deterministic block variation seed into `VertexSemantics`.
pub fn apply_to_semantics(sem: &mut VertexSemantics, kind: SurfaceKind, resolved: ResolvedPaving) {
    let paving = match kind {
        SurfaceKind::Asphalt
        | SurfaceKind::JunctionPad
        | SurfaceKind::Gutter
        | SurfaceKind::ParkingLot => resolved.carriageway,
        SurfaceKind::DrivewayApron => {
            // Driveway aprons remain monolithic poured Portland concrete even along brick/paver
            // sidewalks (SFDPW Standard Plan 87,171 / Caltrans A87A).
            if resolved.sidewalk.is_scored_concrete() {
                resolved.sidewalk
            } else {
                PavingMaterial::ConcreteCommercial
            }
        }
        SurfaceKind::Sidewalk
        | SurfaceKind::CurbRamp
        | SurfaceKind::Plaza
        | SurfaceKind::Median
        | SurfaceKind::CurbFace
        | SurfaceKind::CurbTop => resolved.sidewalk,
        SurfaceKind::Verge | SurfaceKind::Grass => PavingMaterial::Compacted,
        SurfaceKind::Marking | SurfaceKind::RetainingWall | SurfaceKind::BikeLane | SurfaceKind::Handrail => {
            resolved.carriageway
        }
    };
    sem.material_id = pack_material_id(paving, resolved.curb);
    // Preserve high 16 bits of caller wear_seed while encoding block variation seed in low 16 bits
    // (read by `street_pbr.wgsl` as `vseed = f32(sm.y & 65535u) / 65535.0`).
    sem.wear_seed = (sem.wear_seed & 0xFFFF_0000) | (resolved.block_variation.seed & 0x0000_FFFF);
}

/// Clone a `ResolvedPaving` with a deterministic per-block-face `BlockSlabVariation`.
#[inline]
pub fn with_block_variation(mut resolved: ResolvedPaving, block_id: u64) -> ResolvedPaving {
    resolved.block_variation = BlockSlabVariation::for_block(block_id);
    resolved
}

/// Pre-resolved per-corridor and per-junction paving assignments for S9 mesh generation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPavingPlan {
    pub corridors: Vec<ResolvedPaving>,
    pub junctions: Vec<ResolvedPaving>,
}

fn tier_priority(t: ResolutionTier) -> u8 {
    match t {
        ResolutionTier::OsmTag => 3,
        ResolutionTier::RegionalOverlay => 2,
        ResolutionTier::RulebookDefault => 1,
    }
}

fn highway_priority(highway: &str) -> u8 {
    match highway.trim().to_ascii_lowercase().as_str() {
        "motorway" | "trunk" => 6,
        "primary" => 5,
        "secondary" => 4,
        "tertiary" => 3,
        "residential" | "unclassified" => 2,
        _ => 1,
    }
}

/// Resolve paving materials for every corridor and junction in a cleaned network using the
/// worldwide 3-tier cascade (OSM tags -> optional regional open-data overlay -> `Rulebook`).
pub fn resolve_network_paving(
    net: &crate::network::CleanedNetwork,
    jlayout: &crate::junction::JunctionLayout,
    overlay: Option<&PavingOverlay>,
    rulebook: &Rulebook,
) -> Result<ResolvedPavingPlan> {
    let mut corridors = Vec::with_capacity(net.corridors.len());
    for c in &net.corridors {
        let sw = c.to_paving_source_way();
        let rp = resolve(&ResolveContext {
            way: &sw,
            role_override: None,
            block_id: c.id,
            overlay,
            rulebook,
        })?;
        corridors.push(rp);
    }

    let mut junctions = Vec::with_capacity(jlayout.junctions.len());
    for j in &jlayout.junctions {
        let mut best_cw: Option<(u8, u8, usize)> = None;
        let mut best_sw: Option<(u8, u8, usize)> = None;
        let mut best_cb: Option<(u8, u8, usize)> = None;
        for m in &j.leg_mouths {
            let ci = m.corridor_idx;
            let Some(&rp) = corridors.get(ci) else { continue };
            let hprio = highway_priority(&net.corridors[ci].highway);
            let cw_key = (tier_priority(rp.carriageway_tier), hprio);
            if best_cw.is_none_or(|b| cw_key > (b.0, b.1)) {
                best_cw = Some((cw_key.0, cw_key.1, ci));
            }
            let sw_key = (tier_priority(rp.sidewalk_tier), hprio);
            if best_sw.is_none_or(|b| sw_key > (b.0, b.1)) {
                best_sw = Some((sw_key.0, sw_key.1, ci));
            }
            let cb_key = (tier_priority(rp.curb_tier), hprio);
            if best_cb.is_none_or(|b| cb_key > (b.0, b.1)) {
                best_cb = Some((cb_key.0, cb_key.1, ci));
            }
        }
        let rp = if let (Some((_, _, ci_cw)), Some((_, _, ci_sw)), Some((_, _, ci_cb))) =
            (best_cw, best_sw, best_cb)
        {
            ResolvedPaving {
                carriageway: corridors[ci_cw].carriageway,
                sidewalk: corridors[ci_sw].sidewalk,
                curb: corridors[ci_cb].curb,
                carriageway_tier: corridors[ci_cw].carriageway_tier,
                sidewalk_tier: corridors[ci_sw].sidewalk_tier,
                curb_tier: corridors[ci_cb].curb_tier,
                block_variation: BlockSlabVariation::for_block(j.cluster_id),
            }
        } else {
            let dummy = SourceWay::simple("junction", "", "residential", vec![j.center]);
            resolve(&ResolveContext {
                way: &dummy,
                role_override: None,
                block_id: j.cluster_id,
                overlay: None,
                rulebook,
            })?
        };
        junctions.push(rp);
    }

    Ok(ResolvedPavingPlan { corridors, junctions })
}

/// Apply steep-grade poured-concrete default on untagged Tier 3 switchbacks (`chord_slope >= 0.10`,
/// matching real-world concrete hillside street standards, e.g. SF Public Works Subdivision Rules:
/// concrete pavement on steep slopes) while strictly preserving all Tier 1 OSM `surface=` tags and
/// Tier 2 regional overlays (e.g. Lombard St brick, cobblestone alleys, or explicit `surface=asphalt`).
pub fn apply_switchback_grade_paving(
    plan: &mut ResolvedPavingPlan,
    switchbacks: &crate::switchback::SwitchbackLayout,
) {
    for sb in &switchbacks.corridors {
        if sb.metrics.chord_slope < 0.10 {
            continue;
        }
        if let Some(rp) = plan.corridors.get_mut(sb.corridor_idx) {
            if rp.carriageway_tier == ResolutionTier::RulebookDefault
                && matches!(
                    rp.carriageway,
                    PavingMaterial::AsphaltFresh
                        | PavingMaterial::AsphaltWorn
                        | PavingMaterial::AsphaltDamaged
                )
            {
                rp.carriageway = PavingMaterial::ConcreteBroom;
            }
        }
    }
}

/// Parse an OSM `surface=` or `sidewalk:surface=` tag (+ optional `smoothness=`).
/// Generic `"paved"` returns `None` so it falls through to Tier 2 / Tier 3 regional standards.
pub fn parse_osm_surface(tag: &str, smoothness: Option<&str>) -> Option<PavingMaterial> {
    let primary = tag.split(';').next()?.trim().to_ascii_lowercase();
    if primary.is_empty() || primary == "paved" {
        return None;
    }
    let mat = match primary.as_str() {
        "asphalt" | "tarmac" | "bitumen" | "chipseal" => PavingMaterial::AsphaltWorn,
        s if s.starts_with("asphalt:") => PavingMaterial::AsphaltWorn,
        "concrete" | "concrete:plates" | "concrete:lanes" | "cement" => PavingMaterial::ConcreteBroom,
        "concrete:exposed" | "concrete:tinted" | "terrazzo" => PavingMaterial::ConcreteCommercial,
        "paving_stones" | "interlocking" | "concrete_pavers" | "flagstone" | "pavers" => {
            PavingMaterial::ConcretePavers
        }
        s if s.starts_with("paving_stones:") => PavingMaterial::ConcretePavers,
        "brick:herringbone" | "herringbone" => PavingMaterial::BrickHerringbone,
        "brick" | "bricks" | "clinker" | "clay_brick" | "brick:running_bond" => {
            PavingMaterial::BrickRunningBond
        }
        "sett" | "granite" | "granite:sett" | "belgian_block" | "hewn_stone" => {
            PavingMaterial::GraniteSett
        }
        "cobblestone" | "unhewn_cobblestone" | "cobblestone:flattened" | "stone" => {
            PavingMaterial::Cobblestone
        }
        "gravel" | "fine_gravel" | "pebblestone" | "crushed_limestone" | "shells" => {
            PavingMaterial::Gravel
        }
        "compacted" | "dirt" | "earth" | "ground" | "unpaved" | "sand" | "mud" | "clay"
        | "woodchips" => PavingMaterial::Compacted,
        _ => return None,
    };
    Some(mat.with_smoothness(smoothness))
}

/// Parse an OSM `kerb=` or `kerb:material=` tag into a canonical `CurbMaterial`.
pub fn parse_osm_kerb(tag: &str) -> Option<CurbMaterial> {
    let primary = tag.split(';').next()?.trim().to_ascii_lowercase();
    match primary.as_str() {
        "granite" | "granite_curb" | "granodiorite" | "stone" | "basalt" | "bluestone"
        | "porphyry" => Some(CurbMaterial::GraniteCurb),
        "flush" | "no" | "none" | "lowered" | "rolled" => Some(CurbMaterial::FlushCurb),
        "concrete" | "concrete_curb" | "precast_concrete" | "raised" | "regular" | "yes" => {
            Some(CurbMaterial::ConcreteCurb)
        }
        _ => None,
    }
}

fn polyline_midpoint(pts: &[P2]) -> Option<P2> {
    if pts.is_empty() {
        return None;
    }
    if pts.len() == 1 {
        return Some(pts[0]);
    }
    let total: f64 = pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
    if total <= 1e-12 {
        return Some(pts[0]);
    }
    let half = 0.5 * total;
    let mut acc = 0.0;
    for w in pts.windows(2) {
        let len = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        if acc + len >= half {
            let t = if len > 1e-12 { (half - acc) / len } else { 0.0 };
            return Some([w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t]);
        }
        acc += len;
    }
    pts.last().copied()
}

fn parse_palette_paving(tok: &str, role: &str, rb_id: &str) -> Result<PavingMaterial> {
    PavingMaterial::from_rulebook_token(tok)
        .ok_or_else(|| anyhow!("rulebook \"{rb_id}\" paving palette {role} has unknown token \"{tok}\""))
}

fn parse_palette_curb(tok: &str, role: &str, rb_id: &str) -> Result<CurbMaterial> {
    CurbMaterial::from_rulebook_token(tok)
        .ok_or_else(|| anyhow!("rulebook \"{rb_id}\" paving palette {role} has unknown curb token \"{tok}\""))
}

fn tier3_defaults(
    palette: &PavingPalette,
    role: StreetRole,
    way: &SourceWay,
    rb_id: &str,
) -> Result<(PavingMaterial, PavingMaterial, CurbMaterial)> {
    let cw_tok = match role {
        StreetRole::Highway => &palette.carriageway_highway,
        StreetRole::Arterial | StreetRole::Commercial => &palette.carriageway_arterial,
        StreetRole::Residential => &palette.carriageway_residential,
        StreetRole::Alley => &palette.carriageway_alley,
        StreetRole::SharedStreet => &palette.carriageway_shared,
        StreetRole::Plaza => &palette.plaza,
        StreetRole::ParkPath => &palette.sidewalk_park,
        StreetRole::Rural => &palette.carriageway_rural,
    };
    let sw_tok = match role {
        StreetRole::Commercial | StreetRole::Arterial | StreetRole::Highway => &palette.sidewalk_commercial,
        StreetRole::Residential | StreetRole::Rural => &palette.sidewalk_residential,
        StreetRole::Alley => &palette.sidewalk_alley,
        StreetRole::SharedStreet => &palette.carriageway_shared,
        StreetRole::ParkPath => &palette.sidewalk_park,
        StreetRole::Plaza => &palette.plaza,
    };
    let curb_tok = if way.kerb_free || way.shared_plaza || role == StreetRole::SharedStreet {
        &palette.curb_shared
    } else {
        &palette.curb_standard
    };

    let carriageway = parse_palette_paving(cw_tok, "carriageway", rb_id)?
        .with_smoothness(way.smoothness.as_deref());
    let sidewalk = parse_palette_paving(sw_tok, "sidewalk", rb_id)?;
    let curb = parse_palette_curb(curb_tok, "curb", rb_id)?;
    Ok((carriageway, sidewalk, curb))
}

/// Resolve carriageway, sidewalk, and curb paving via the 3-tier worldwide cascade:
/// Tier 1 (OSM way tags) -> Tier 2 (optional regional open-data overlay) -> Tier 3 (`Rulebook`).
pub fn resolve(ctx: &ResolveContext<'_>) -> Result<ResolvedPaving> {
    let role = ctx.role_override.unwrap_or_else(|| StreetRole::from_way(ctx.way));
    let palette = ctx.rulebook.paving_palette()?;
    let (rb_cw, rb_sw, rb_curb) = tier3_defaults(&palette, role, ctx.way, ctx.rulebook.id())?;

    let midpoint = polyline_midpoint(&ctx.way.points);
    let (ov_cw, ov_sw, ov_curb) = ctx
        .overlay
        .map(|ov| ov.lookup(&ctx.way.name, midpoint))
        .unwrap_or((None, None, None));

    let osm_cw = ctx
        .way
        .surface
        .as_deref()
        .and_then(|s| parse_osm_surface(s, ctx.way.smoothness.as_deref()));

    let osm_sw = ctx
        .way
        .sidewalk_surface
        .as_deref()
        .and_then(|s| parse_osm_surface(s, None))
        .or_else(|| {
            // For pedestrian-only / footway / park path ways, explicit `surface=` applies directly to the walking surface.
            let is_ped_way = matches!(
                ctx.way.highway.trim().to_ascii_lowercase().as_str(),
                "footway" | "pedestrian" | "path" | "steps"
            ) || ctx.way.shared_plaza;
            if is_ped_way { osm_cw } else { None }
        });

    let osm_curb = ctx.way.kerb_material.as_deref().and_then(parse_osm_kerb);

    let (carriageway, carriageway_tier) = if let Some(m) = osm_cw {
        (m, ResolutionTier::OsmTag)
    } else if let Some(m) = ov_cw {
        (m, ResolutionTier::RegionalOverlay)
    } else {
        (rb_cw, ResolutionTier::RulebookDefault)
    };

    let (sidewalk, sidewalk_tier) = if let Some(m) = osm_sw {
        (m, ResolutionTier::OsmTag)
    } else if let Some(m) = ov_sw {
        (m, ResolutionTier::RegionalOverlay)
    } else {
        (rb_sw, ResolutionTier::RulebookDefault)
    };

    let (curb, curb_tier) = if let Some(m) = osm_curb {
        (m, ResolutionTier::OsmTag)
    } else if let Some(m) = ov_curb {
        (m, ResolutionTier::RegionalOverlay)
    } else {
        (rb_curb, ResolutionTier::RulebookDefault)
    };

    Ok(ResolvedPaving {
        carriageway,
        sidewalk,
        curb,
        carriageway_tier,
        sidewalk_tier,
        curb_tier,
        block_variation: BlockSlabVariation::for_block(ctx.block_id),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stable_id;

    #[test]
    fn tier1_osm_overrides_beat_overlay_and_rulebook() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let mut way = SourceWay::simple("osm-1", "Market Street", "residential", vec![[0.0, 0.0], [40.0, 0.0]]);
        way.surface = Some("cobblestone".to_string());
        way.sidewalk_surface = Some("paving_stones".to_string());
        way.kerb_material = Some("granite".to_string());

        let overlay = PavingOverlay::new(vec![OverlayRule {
            source_id: "test-overlay".into(),
            street_name: "Market Street".into(),
            extent_bounds: None,
            carriageway: Some(PavingMaterial::BrickHerringbone),
            sidewalk: Some(PavingMaterial::BrickHerringbone),
            curb: Some(CurbMaterial::ConcreteCurb),
        }]);

        let res = resolve(&ResolveContext {
            way: &way,
            role_override: None,
            block_id: stable_id("block", "osm-1"),
            overlay: Some(&overlay),
            rulebook: &rb,
        })
        .unwrap();

        assert_eq!(res.carriageway, PavingMaterial::Cobblestone);
        assert_eq!(res.carriageway_tier, ResolutionTier::OsmTag);
        assert_eq!(res.sidewalk, PavingMaterial::ConcretePavers);
        assert_eq!(res.sidewalk_tier, ResolutionTier::OsmTag);
        assert_eq!(res.curb, CurbMaterial::GraniteCurb);
        assert_eq!(res.curb_tier, ResolutionTier::OsmTag);
    }

    #[test]
    fn tier1_smoothness_modulates_asphalt_grade() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let mut fresh = SourceWay::simple("osm-a1", "Fresh Ave", "secondary", vec![[0.0, 0.0], [50.0, 0.0]]);
        fresh.surface = Some("asphalt".into());
        fresh.smoothness = Some("excellent".into());

        let mut damaged = fresh.clone();
        damaged.id = "osm-a2".into();
        damaged.smoothness = Some("very_bad".into());

        let r_fresh = resolve(&ResolveContext {
            way: &fresh,
            role_override: None,
            block_id: 1,
            overlay: None,
            rulebook: &rb,
        })
        .unwrap();
        let r_damaged = resolve(&ResolveContext {
            way: &damaged,
            role_override: None,
            block_id: 2,
            overlay: None,
            rulebook: &rb,
        })
        .unwrap();

        assert_eq!(r_fresh.carriageway, PavingMaterial::AsphaltFresh);
        assert_eq!(r_damaged.carriageway, PavingMaterial::AsphaltDamaged);
    }

    #[test]
    fn tier2_regional_overlay_beats_tier3_rulebook_within_extent_only() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let overlay = PavingOverlay::new(vec![OverlayRule {
            source_id: "sidewalk-paving-sf-market-street".into(),
            street_name: "Market Street".into(),
            extent_bounds: Some([[0.0, 0.0], [100.0, 0.0]]),
            carriageway: None,
            sidewalk: Some(PavingMaterial::BrickHerringbone),
            curb: Some(CurbMaterial::GraniteCurb),
        }]);

        let inside = SourceWay::simple("m-in", "Market Street", "primary", vec![[20.0, 0.0], [60.0, 0.0]]);
        let outside = SourceWay::simple("m-out", "Market Street", "primary", vec![[140.0, 0.0], [180.0, 0.0]]);

        let r_in = resolve(&ResolveContext {
            way: &inside,
            role_override: Some(StreetRole::Commercial),
            block_id: 10,
            overlay: Some(&overlay),
            rulebook: &rb,
        })
        .unwrap();
        let r_out = resolve(&ResolveContext {
            way: &outside,
            role_override: Some(StreetRole::Commercial),
            block_id: 11,
            overlay: Some(&overlay),
            rulebook: &rb,
        })
        .unwrap();

        assert_eq!(r_in.sidewalk, PavingMaterial::BrickHerringbone);
        assert_eq!(r_in.sidewalk_tier, ResolutionTier::RegionalOverlay);
        assert_eq!(r_in.curb, CurbMaterial::GraniteCurb);
        assert_eq!(r_in.curb_tier, ResolutionTier::RegionalOverlay);
        assert_eq!(r_in.carriageway, PavingMaterial::AsphaltWorn);
        assert_eq!(r_in.carriageway_tier, ResolutionTier::RulebookDefault);

        assert_eq!(r_out.sidewalk, PavingMaterial::ConcreteCommercial);
        assert_eq!(r_out.sidewalk_tier, ResolutionTier::RulebookDefault);
        assert_eq!(r_out.curb, CurbMaterial::ConcreteCurb);
        assert_eq!(r_out.curb_tier, ResolutionTier::RulebookDefault);
    }

    #[test]
    fn tier3_worldwide_rulebook_defaults_differ_across_sf_tokyo_amsterdam_vienna() {
        let res_way = SourceWay::simple("w-res", "Local St", "residential", vec![[0.0, 0.0], [60.0, 0.0]]);
        let comm_way = SourceWay::simple("w-com", "Main Blvd", "primary", vec![[0.0, 0.0], [60.0, 0.0]]);
        let mut shared_way = SourceWay::simple("w-sh", "Shared Ln", "living_street", vec![[0.0, 0.0], [40.0, 0.0]]);
        shared_way.kerb_free = true;
        shared_way.shared_plaza = true;

        let resolve_for = |rb_id: &str, way: &SourceWay, role: Option<StreetRole>| {
            let rb = Rulebook::bundled(rb_id).unwrap();
            resolve(&ResolveContext {
                way,
                role_override: role,
                block_id: 42,
                overlay: None,
                rulebook: &rb,
            })
            .unwrap()
        };

        let sf_res = resolve_for("us-ca-sf", &res_way, None);
        let tokyo_res = resolve_for("jp-tokyo", &res_way, None);
        let ams_res = resolve_for("nl-amsterdam", &res_way, None);
        let vienna_res = resolve_for("un-vienna-baseline", &res_way, None);

        let sf_com = resolve_for("us-ca-sf", &comm_way, Some(StreetRole::Commercial));
        let vienna_com = resolve_for("un-vienna-baseline", &comm_way, Some(StreetRole::Commercial));
        let ams_shared = resolve_for("nl-amsterdam", &shared_way, None);

        assert_eq!(sf_res.carriageway, PavingMaterial::AsphaltWorn);
        assert_eq!(sf_res.sidewalk, PavingMaterial::ConcreteBroom);
        assert_eq!(sf_res.curb, CurbMaterial::ConcreteCurb);
        assert_eq!(sf_com.sidewalk, PavingMaterial::ConcreteCommercial);

        assert_eq!(tokyo_res.sidewalk, PavingMaterial::ConcretePavers);
        assert_ne!(tokyo_res.sidewalk, sf_res.sidewalk);

        assert_eq!(ams_res.carriageway, PavingMaterial::BrickRunningBond);
        assert_eq!(ams_res.sidewalk, PavingMaterial::ConcretePavers);
        assert_eq!(ams_res.curb, CurbMaterial::GraniteCurb);
        assert_eq!(ams_shared.curb, CurbMaterial::FlushCurb);
        assert_eq!(ams_shared.carriageway, PavingMaterial::BrickHerringbone);

        assert_eq!(vienna_res.carriageway, PavingMaterial::AsphaltWorn);
        assert_eq!(vienna_res.sidewalk, PavingMaterial::ConcreteBroom);
        assert_eq!(vienna_com.sidewalk, PavingMaterial::ConcretePavers);
        assert_ne!(vienna_com.sidewalk, sf_com.sidewalk);
        assert_ne!(vienna_res.sidewalk, tokyo_res.sidewalk);
        assert_ne!(vienna_res.carriageway, ams_res.carriageway);
    }

    #[test]
    fn deterministic_block_slab_variation_is_repeatable_and_bounded() {
        let a1 = BlockSlabVariation::for_block(stable_id("block", "sf-101"));
        let a2 = BlockSlabVariation::for_block(stable_id("block", "sf-101"));
        let b = BlockSlabVariation::for_block(stable_id("block", "sf-102"));
        assert_eq!(a1, a2, "block variation must be 100% repeatable");
        assert_ne!(a1.seed, b.seed, "adjacent blocks must receive distinct variation seeds");

        let mut distinct_tones = std::collections::HashSet::new();
        for i in 0u64..128 {
            let v = BlockSlabVariation::for_block(stable_id("block", &format!("blk-{i}")));
            assert!((0.0..=1.0).contains(&v.age_factor), "age_factor out of bounds: {}", v.age_factor);
            assert!((0.90..=1.10).contains(&v.tone_mul), "tone_mul out of bounds: {}", v.tone_mul);
            assert!((-0.04..=0.04).contains(&v.warmth_shift), "warmth_shift out of bounds: {}", v.warmth_shift);
            assert!((0.02..=0.18).contains(&v.replacement_share), "replacement_share out of bounds: {}", v.replacement_share);
            assert!((0.25..=1.0).contains(&v.wear_intensity), "wear_intensity out of bounds: {}", v.wear_intensity);
            distinct_tones.insert((v.tone_mul * 1000.0).round() as i32);
        }
        assert!(distinct_tones.len() >= 32, "expected rich per-block tone diversity, got {}", distinct_tones.len());
    }

    #[test]
    fn vertex_semantics_packing_round_trips_and_never_collides_with_legacy() {
        for &p in &PavingMaterial::ALL {
            for &c in &CurbMaterial::ALL {
                let packed = pack_material_id(p, c);
                assert_ne!(packed & REAL_PAVING_PACKED_BIT, 0, "packed bit must be set");
                assert!(packed >= 128, "must never collide with legacy SurfaceKind 0..=15");
                assert_eq!(unpack_material_id(packed), Some((p, c)));
            }
        }
        for legacy in 0u8..16 {
            assert_eq!(unpack_material_id(legacy), None, "legacy id {legacy} must unpack as None");
        }
        assert_eq!(std::mem::size_of::<VertexSemantics>(), 32);

        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let way = SourceWay::simple("w-pack", "Test St", "residential", vec![[0.0, 0.0], [20.0, 0.0]]);
        let res = resolve(&ResolveContext {
            way: &way,
            role_override: None,
            block_id: 99,
            overlay: None,
            rulebook: &rb,
        })
        .unwrap();
        let mut sem = VertexSemantics::default();
        apply_to_semantics(&mut sem, SurfaceKind::Sidewalk, res);
        assert_eq!(unpack_material_id(sem.material_id), Some((PavingMaterial::ConcreteBroom, CurbMaterial::ConcreteCurb)));
    }

    #[test]
    fn real_paving_mesh_packs_per_side_block_paving_and_concrete_driveway_aprons() {
        use crate::StreetscapeWorld;
        use crate::heights::FlatElevation;
        use crate::ingest::{GlobalFrame, SourceDriveway, SourceNetwork};

        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let mut src = SourceNetwork::empty("real-paving-e2e", "us-ca-sf", GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0));
        // 4-street closed city block: Market Street along z=0, cross streets at x=0 and x=80, back street at z=60.
        src.ways.push(SourceWay::simple("w-mkt", "Market Street", "primary", vec![[-20.0, 0.0], [100.0, 0.0]]));
        src.ways.push(SourceWay::simple("w-back", "Mission Street", "secondary", vec![[-20.0, 60.0], [100.0, 60.0]]));
        src.ways.push(SourceWay::simple("w-west", "Spear Street", "tertiary", vec![[0.0, -20.0], [0.0, 80.0]]));
        src.ways.push(SourceWay::simple("w-east", "Main Street", "tertiary", vec![[80.0, -20.0], [80.0, 80.0]]));
        src.driveways.push(SourceDriveway {
            id: "drv-mkt".into(),
            curb_point: [40.0, 7.5],
            inner_point: [40.0, 14.0],
            width_m: Some(3.6),
        });

        let overlay = PavingOverlay::new(vec![OverlayRule {
            source_id: "sidewalk-paving-sf-market-street".into(),
            street_name: "Market Street".into(),
            extent_bounds: Some([[-40.0, 0.0], [120.0, 0.0]]),
            carriageway: None,
            sidewalk: Some(PavingMaterial::BrickHerringbone),
            curb: Some(CurbMaterial::GraniteCurb),
        }]);
        let terrain = FlatElevation(5.0);

        let off_world = StreetscapeWorld::build_with_options(&src, &rb, &terrain, Some(&overlay), false).unwrap();
        assert!(off_world.paving_plan.is_none());
        for tile in off_world.meshes.tiles.values() {
            assert!(
                tile.semantics.iter().all(|s| (s.material_id & REAL_PAVING_PACKED_BIT) == 0),
                "real_paving=false must never set REAL_PAVING_PACKED_BIT"
            );
        }

        let on_world = StreetscapeWorld::build_with_options(&src, &rb, &terrain, Some(&overlay), true).unwrap();
        assert!(on_world.paving_plan.is_some());
        let mut brick_walk_verts = 0usize;
        let mut concrete_walk_verts = 0usize;
        let mut granite_curb_verts = 0usize;
        let mut concrete_curb_verts = 0usize;
        let mut apron_verts = 0usize;
        for tile in on_world.meshes.tiles.values() {
            for sem in &tile.semantics {
                let Some((pave, curb)) = unpack_material_id(sem.material_id) else {
                    continue;
                };
                if sem.surface_kind == SurfaceKind::Sidewalk as u8 {
                    if pave == PavingMaterial::BrickHerringbone {
                        brick_walk_verts += 1;
                    } else if pave.is_scored_concrete() {
                        concrete_walk_verts += 1;
                    }
                } else if sem.surface_kind == SurfaceKind::CurbFace as u8
                    || sem.surface_kind == SurfaceKind::CurbTop as u8
                {
                    if curb == CurbMaterial::GraniteCurb {
                        granite_curb_verts += 1;
                    } else if curb == CurbMaterial::ConcreteCurb {
                        concrete_curb_verts += 1;
                    }
                } else if sem.surface_kind == SurfaceKind::DrivewayApron as u8 {
                    apron_verts += 1;
                    assert!(
                        pave.is_scored_concrete(),
                        "driveway apron must stay poured concrete even along brick streets, got {pave:?}"
                    );
                }
            }
        }
        assert!(brick_walk_verts > 0, "Market St block side must pack BrickHerringbone");
        assert!(concrete_walk_verts > 0, "cross-street block sides must pack scored concrete");
        assert!(granite_curb_verts > 0, "Market St curbs must pack GraniteCurb");
        assert!(concrete_curb_verts > 0, "cross-street curbs must pack ConcreteCurb");
        assert!(apron_verts > 0, "driveway apron must be emitted and packed");
    }
}
