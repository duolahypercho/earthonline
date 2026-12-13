//! Generic cross-section, gore, and lower-clearance input contract for
//! streetscape-to-structure integration (Phase 2 M6 <-> Phase 3).
//!
//! `eo-streetscape` (or any other road-network source) implements
//! [`StructureSectionSource`] to supply:
//! - [`CorridorSectionSpec`]: asymmetric half-widths, ruled tapers/funnels,
//!   RHT/LHT driving-side sign, crown & cross-fall, lanes, shoulders,
//!   barriers, walkways, headroom requirements, and bank slope limits.
//! - [`GoreJoinSpec`]: merge/diverge funnels, toll-plaza width tapers, and
//!   direct bridge-to-tunnel portal handoffs with explicit abutment
//!   cross-section profiles for crown/cross-fall matching.
//! - [`LowerClearanceZone`]: protected lower-level travel lanes, bike lanes,
//!   crossings, and pedestrian throughways where upper-level columns/bents are
//!   forbidden and minimum vertical headroom must be enforced.

use std::collections::HashMap;

use crate::mesh::{self, Builder, V3, norm};
use crate::section::{Dims, Line, Section};
use crate::{StructureClass, StructureMesh};

/// Vertical regime of a corridor along a structure or transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StructureRegime {
    Ground,
    Deck,
    Tunnel,
    CutAndCover,
    Below,
}

/// Edge containment type along either side of a section station.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierKind {
    None,
    Curb,
    ConcreteBarrier,
    Guardrail,
    Parapet,
}

/// Type of horizontal/vertical corridor transition at a shared join node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GoreKind {
    Merge,
    Diverge,
    TollFunnel,
    BridgeTunnelPortal,
}

/// One lane within a [`SectionStation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionLane {
    pub lane_id: u64,
    pub lateral_center_m: f64,
    pub width_m: f64,
    /// `+1` along increasing station, `-1` opposite, `0` bidirectional/median.
    pub dir: i8,
    /// Caller-defined lane role code (0 = travel, 1 = shoulder, 2 = bike, 3 = parking, etc.).
    pub role: u8,
}

/// Cross-section sampled at one station along a corridor.
///
/// Supports asymmetric left/right widths (`half_left_m` along `+n`,
/// `half_right_m` along `-n`), ruled width tapers, toll-plaza funnels, and
/// abutment crown / cross-fall matching.
#[derive(Clone, Debug, PartialEq)]
pub struct SectionStation {
    pub s_m: f64,
    pub half_left_m: f64,
    pub half_right_m: f64,
    pub crown_m: f64,
    pub cross_fall: f64,
    pub lanes: Vec<SectionLane>,
    pub shoulder_left_m: f64,
    pub shoulder_right_m: f64,
    pub barrier_left: BarrierKind,
    pub barrier_right: BarrierKind,
    pub walkway_left_m: f64,
    pub walkway_right_m: f64,
    pub min_headroom_m: f64,
    pub max_bank_slope: f64,
}

impl SectionStation {
    /// Total carriageway width across both sides of the reference axis.
    pub fn total_width(&self) -> f64 {
        self.half_left_m + self.half_right_m
    }

    /// Signed lateral carriageway bounds `[-half_right_m, +half_left_m]`.
    pub fn lateral_bounds(&self) -> [f64; 2] {
        [-self.half_right_m, self.half_left_m]
    }

    /// Surface height offset relative to the centerline datum at lateral
    /// offset `u` (`+n` left, `-n` right), combining superelevation/cross-fall
    /// and crown drop toward the outer edges.
    pub fn surface_dy(&self, u: f64) -> f64 {
        let span = if u >= 0.0 {
            self.half_left_m
        } else {
            self.half_right_m
        }
        .max(1e-6);
        let frac = (u.abs() / span).clamp(0.0, 1.0);
        self.cross_fall * u - self.crown_m * frac
    }

    /// Sample `[u, dy]` pairs across the carriageway for abutment crown and
    /// cross-fall matching.
    pub fn abutment_profile(&self, samples: usize) -> Vec<[f64; 2]> {
        let n = samples.max(3);
        let [u0, u1] = self.lateral_bounds();
        (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                let u = u0 + (u1 - u0) * t;
                [u, self.surface_dy(u)]
            })
            .collect()
    }
}

/// Complete cross-section specification for a corridor handed off to
/// `eo-structures`.
#[derive(Clone, Debug, PartialEq)]
pub struct CorridorSectionSpec {
    pub way_id: String,
    pub corridor_id: u64,
    pub level_id: i8,
    pub regime: StructureRegime,
    /// `+1` for right-hand traffic (RHT), `-1` for left-hand traffic (LHT).
    pub driving_side_sign: i8,
    pub stations: Vec<SectionStation>,
}

impl CorridorSectionSpec {
    /// Linearly interpolate the cross-section at station `s_m`, smoothly
    /// carrying asymmetric widths, crown, cross-fall, shoulders, walkways,
    /// headroom, and bank slope limits across width tapers and toll funnels.
    pub fn sample(&self, s_m: f64) -> Option<SectionStation> {
        let first = self.stations.first()?;
        if self.stations.len() == 1 || s_m <= first.s_m {
            return Some(first.clone());
        }
        let last = self.stations.last()?;
        if s_m >= last.s_m {
            return Some(last.clone());
        }
        let hi = self
            .stations
            .partition_point(|st| st.s_m < s_m)
            .clamp(1, self.stations.len() - 1);
        let a = &self.stations[hi - 1];
        let b = &self.stations[hi];
        let span = (b.s_m - a.s_m).max(1e-9);
        let t = ((s_m - a.s_m) / span).clamp(0.0, 1.0);
        let lerp = |x: f64, y: f64| x + (y - x) * t;
        let lanes = if t < 0.5 { a.lanes.clone() } else { b.lanes.clone() };
        Some(SectionStation {
            s_m,
            half_left_m: lerp(a.half_left_m, b.half_left_m),
            half_right_m: lerp(a.half_right_m, b.half_right_m),
            crown_m: lerp(a.crown_m, b.crown_m),
            cross_fall: lerp(a.cross_fall, b.cross_fall),
            lanes,
            shoulder_left_m: lerp(a.shoulder_left_m, b.shoulder_left_m),
            shoulder_right_m: lerp(a.shoulder_right_m, b.shoulder_right_m),
            barrier_left: if t < 0.5 { a.barrier_left } else { b.barrier_left },
            barrier_right: if t < 0.5 { a.barrier_right } else { b.barrier_right },
            walkway_left_m: lerp(a.walkway_left_m, b.walkway_left_m),
            walkway_right_m: lerp(a.walkway_right_m, b.walkway_right_m),
            min_headroom_m: a.min_headroom_m.max(b.min_headroom_m),
            max_bank_slope: lerp(a.max_bank_slope, b.max_bank_slope),
        })
    }

    /// Build a paint [`Section`] at `s_m` honoring `driving_side_sign` (`+1`
    /// RHT / `-1` LHT) and all rulebook line widths from `dims`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn to_section_at(&self, s_m: f64, dims: &Dims) -> Option<Section> {
        let st = self.sample(s_m)?;
        let half = 0.5 * st.total_width();
        let mut lines = Vec::new();
        let mut lanes = st.lanes.clone();
        lanes.sort_by(|a, b| a.lateral_center_m.total_cmp(&b.lateral_center_m));

        let travel: Vec<&SectionLane> = lanes.iter().filter(|l| l.role == 0 && l.dir != 0).collect();
        let oneway = !travel.is_empty()
            && travel.iter().all(|l| l.dir == travel[0].dir);
        let oneway_dir = travel.first().map_or(1, |l| l.dir);
        let drive_sign = if self.driving_side_sign < 0 { -1_i8 } else { 1_i8 };
        let yellow_on_plus = oneway && oneway_dir * drive_sign > 0;
        let yellow_on_minus = oneway && !yellow_on_plus;

        let lw = dims.line_w;
        let left_edge_u = st.half_left_m - st.shoulder_left_m.max(0.0) - lw / 2.0;
        let right_edge_u = -st.half_right_m + st.shoulder_right_m.max(0.0) + lw / 2.0;
        lines.push(Line {
            u: left_edge_u,
            w: lw,
            yellow: yellow_on_plus,
            dashed: false,
            edge: true,
        });
        lines.push(Line {
            u: right_edge_u,
            w: lw,
            yellow: yellow_on_minus,
            dashed: false,
            edge: true,
        });

        for pair in travel.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let boundary = 0.5
                * ((a.lateral_center_m + 0.5 * a.width_m)
                    + (b.lateral_center_m - 0.5 * b.width_m));
            if a.dir != b.dir {
                for sgn in [-1.0, 1.0] {
                    lines.push(Line {
                        u: boundary + sgn * lw,
                        w: lw,
                        yellow: true,
                        dashed: false,
                        edge: false,
                    });
                }
            } else {
                lines.push(Line {
                    u: boundary,
                    w: lw,
                    yellow: false,
                    dashed: true,
                    edge: false,
                });
            }
        }

        Some(Section {
            half,
            lines,
            fallback: false,
        })
    }
}

/// Transition specification at a merge/diverge gore, toll-plaza width taper,
/// or direct bridge-to-tunnel portal handoff.
#[derive(Clone, Debug, PartialEq)]
pub struct GoreJoinSpec {
    pub node_id: u64,
    pub level_id: i8,
    pub major_way: String,
    pub minor_way: String,
    pub kind: GoreKind,
    pub gore_nose_xz: [f64; 2],
    pub taper_start_s: f64,
    pub taper_end_s: f64,
    pub shared_seam_y: Option<f64>,
    /// Pairs of `[lateral_u, dy]` for crown/cross-fall welding at the threshold.
    pub abutment_cross_profile: Vec<[f64; 2]>,
}

impl GoreJoinSpec {
    /// C1-continuous Hermite smoothstep blend factor across
    /// `[taper_start_s, taper_end_s]` so merge/diverge funnels and toll-plaza
    /// tapers never introduce a horizontal or vertical slope kink.
    pub fn taper_blend(&self, s_m: f64) -> f64 {
        let span = self.taper_end_s - self.taper_start_s;
        if span.abs() < 1e-9 {
            return if s_m >= self.taper_end_s { 1.0 } else { 0.0 };
        }
        let t = ((s_m - self.taper_start_s) / span).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Evaluate the abutment cross-section vertical offset at lateral `u`.
    pub fn abutment_dy(&self, u: f64) -> f64 {
        let Some(first) = self.abutment_cross_profile.first() else {
            return 0.0;
        };
        if self.abutment_cross_profile.len() == 1 || u <= first[0] {
            return first[1];
        }
        let last = self.abutment_cross_profile.last().unwrap();
        if u >= last[0] {
            return last[1];
        }
        let hi = self
            .abutment_cross_profile
            .partition_point(|q| q[0] < u)
            .clamp(1, self.abutment_cross_profile.len() - 1);
        let a = self.abutment_cross_profile[hi - 1];
        let b = self.abutment_cross_profile[hi];
        let t = ((u - a[0]) / (b[0] - a[0]).max(1e-9)).clamp(0.0, 1.0);
        a[1] + (b[1] - a[1]) * t
    }
}

/// Protected lower-level envelope (travel lane, bike lane, crosswalk, or
/// pedestrian throughway) that upper-level columns/bents and soffits must clear.
#[derive(Clone, Debug, PartialEq)]
pub struct LowerClearanceZone {
    pub level_id: i8,
    pub polygon_xz: Vec<[f64; 2]>,
    pub surface_y: f64,
    pub required_headroom_m: f64,
    pub forbid_columns: bool,
}

impl LowerClearanceZone {
    /// Standard ray-casting point-in-polygon check in plan coordinates.
    pub fn contains_xz(&self, p: [f64; 2]) -> bool {
        let n = self.polygon_xz.len();
        if n < 3 {
            return false;
        }
        let mut inside = false;
        let mut j = n - 1;
        for i in 0..n {
            let a = self.polygon_xz[i];
            let b = self.polygon_xz[j];
            let crosses = (a[1] > p[1]) != (b[1] > p[1]);
            if crosses {
                let x_at = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                if p[0] < x_at {
                    inside = !inside;
                }
            }
            j = i;
        }
        inside
    }

    /// Shortest plan distance from `p` to the polygon (0 when inside).
    pub fn distance_to_polygon(&self, p: [f64; 2]) -> f64 {
        if self.contains_xz(p) {
            return 0.0;
        }
        let n = self.polygon_xz.len();
        if n == 0 {
            return f64::INFINITY;
        }
        if n == 1 {
            return (p[0] - self.polygon_xz[0][0]).hypot(p[1] - self.polygon_xz[0][1]);
        }
        let mut best = f64::INFINITY;
        for i in 0..n {
            let a = self.polygon_xz[i];
            let b = self.polygon_xz[(i + 1) % n];
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let len2 = dx * dx + dz * dz;
            let t = if len2 < 1e-12 {
                0.0
            } else {
                (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / len2).clamp(0.0, 1.0)
            };
            let qx = a[0] + dx * t;
            let qz = a[1] + dz * t;
            best = best.min((p[0] - qx).hypot(p[1] - qz));
        }
        best
    }

    /// True when an upper-level column circle `(center_xz, radius_m)` violates
    /// this lower-level protected zone.
    pub fn blocks_column(&self, center_xz: [f64; 2], radius_m: f64, upper_level: i8) -> bool {
        self.forbid_columns
            && upper_level > self.level_id
            && self.distance_to_polygon(center_xz) < radius_m
    }

    /// True when an upper-level deck soffit maintains full vertical headroom
    /// over this lower-level zone.
    pub fn vertical_clearance_ok(&self, upper_soffit_y: f64) -> bool {
        upper_soffit_y - self.surface_y >= self.required_headroom_m - 1e-6
    }

    /// Centroid of the zone polygon in plan coordinates.
    pub fn centroid_xz(&self) -> Option<[f64; 2]> {
        if self.polygon_xz.is_empty() {
            return None;
        }
        let n = self.polygon_xz.len() as f64;
        let sx: f64 = self.polygon_xz.iter().map(|p| p[0]).sum();
        let sz: f64 = self.polygon_xz.iter().map(|p| p[1]).sum();
        Some([sx / n, sz / n])
    }
}

/// Specific reason a structure violated a [`LowerClearanceZone`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClearanceViolationKind {
    ColumnInForbiddenZone,
    InsufficientHeadroom { actual_m: f64, required_m: f64 },
}

/// Diagnostic returned by [`crate::StructureWorld::audit_lower_clearance_zones`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClearanceViolation {
    pub chain_id: u32,
    pub bent_index: Option<usize>,
    pub at_xz: [f64; 2],
    pub lower_level_id: i8,
    pub reason: ClearanceViolationKind,
}

/// Summary of Phase I `eo-streetscape` handoff data consumed during
/// [`crate::build_joined_with_sections`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreetscapeHandoffSummary {
    pub corridors_matched: usize,
    pub gore_joins: usize,
    pub lower_clearance_zones: usize,
    pub seeded_seam_landings: usize,
    pub audit_violations: usize,
}

/// Trait implemented by `eo-streetscape` (M6) or any external corridor layout
/// engine to supply cross-sections, gore funnels, and lower-level clearance
/// zones directly to `eo-structures`.
pub trait StructureSectionSource: Send + Sync {
    fn corridor_section(&self, way_id: &str) -> Option<CorridorSectionSpec>;
    fn gore_joins(&self) -> &[GoreJoinSpec];
    fn lower_clearance_zones(&self) -> &[LowerClearanceZone];
}

/// In-memory [`StructureSectionSource`] for M6 adapters and tests.
#[derive(Clone, Debug, Default)]
pub struct StaticSectionSource {
    pub corridors: HashMap<String, CorridorSectionSpec>,
    pub gores: Vec<GoreJoinSpec>,
    pub lower_zones: Vec<LowerClearanceZone>,
}

impl StructureSectionSource for StaticSectionSource {
    fn corridor_section(&self, way_id: &str) -> Option<CorridorSectionSpec> {
        let key = way_id.strip_prefix("sf-street-").unwrap_or(way_id);
        self.corridors
            .get(way_id)
            .or_else(|| self.corridors.get(key))
            .cloned()
    }

    fn gore_joins(&self) -> &[GoreJoinSpec] {
        &self.gores
    }

    fn lower_clearance_zones(&self) -> &[LowerClearanceZone] {
        &self.lower_zones
    }
}

impl From<eo_streetscape::structures_handoff::StructureRegime> for StructureRegime {
    fn from(r: eo_streetscape::structures_handoff::StructureRegime) -> Self {
        match r {
            eo_streetscape::structures_handoff::StructureRegime::Ground => Self::Ground,
            eo_streetscape::structures_handoff::StructureRegime::Deck => Self::Deck,
            eo_streetscape::structures_handoff::StructureRegime::Tunnel => Self::Tunnel,
            eo_streetscape::structures_handoff::StructureRegime::CutAndCover => Self::CutAndCover,
            eo_streetscape::structures_handoff::StructureRegime::Below => Self::Below,
        }
    }
}

impl From<eo_streetscape::structures_handoff::StructureBarrierKind> for BarrierKind {
    fn from(b: eo_streetscape::structures_handoff::StructureBarrierKind) -> Self {
        match b {
            eo_streetscape::structures_handoff::StructureBarrierKind::None => Self::None,
            eo_streetscape::structures_handoff::StructureBarrierKind::ConcreteType60 => Self::ConcreteBarrier,
            eo_streetscape::structures_handoff::StructureBarrierKind::Guardrail => Self::Guardrail,
            eo_streetscape::structures_handoff::StructureBarrierKind::Parapet => Self::Parapet,
        }
    }
}

impl From<eo_streetscape::structures_handoff::GoreKind> for GoreKind {
    fn from(g: eo_streetscape::structures_handoff::GoreKind) -> Self {
        match g {
            eo_streetscape::structures_handoff::GoreKind::Merge => Self::Merge,
            eo_streetscape::structures_handoff::GoreKind::Diverge => Self::Diverge,
            eo_streetscape::structures_handoff::GoreKind::TollFunnel => Self::TollFunnel,
            eo_streetscape::structures_handoff::GoreKind::BridgeTunnelPortal => Self::BridgeTunnelPortal,
        }
    }
}

impl From<&eo_streetscape::structures_handoff::CorridorSectionSpec> for CorridorSectionSpec {
    fn from(c: &eo_streetscape::structures_handoff::CorridorSectionSpec) -> Self {
        Self {
            way_id: c.way_id.clone(),
            corridor_id: c.corridor_id,
            level_id: c.level_id,
            regime: c.regime.into(),
            driving_side_sign: c.driving_side_sign,
            stations: c
                .stations
                .iter()
                .map(|st| SectionStation {
                    s_m: st.s_m,
                    half_left_m: st.half_left_m,
                    half_right_m: st.half_right_m,
                    crown_m: st.crown_m,
                    cross_fall: st.cross_fall,
                    lanes: st
                        .lanes
                        .iter()
                        .map(|l| SectionLane {
                            lane_id: l.lane_id,
                            lateral_center_m: l.lateral_center_m,
                            width_m: l.width_m,
                            dir: l.dir,
                            role: l.role,
                        })
                        .collect(),
                    shoulder_left_m: st.shoulder_left_m,
                    shoulder_right_m: st.shoulder_right_m,
                    barrier_left: st.barrier_left.into(),
                    barrier_right: st.barrier_right.into(),
                    walkway_left_m: st.walkway_left_m,
                    walkway_right_m: st.walkway_right_m,
                    min_headroom_m: st.min_headroom_m,
                    max_bank_slope: st.max_bank_slope,
                })
                .collect(),
        }
    }
}

impl From<&eo_streetscape::structures_handoff::GoreJoinSpec> for GoreJoinSpec {
    fn from(g: &eo_streetscape::structures_handoff::GoreJoinSpec) -> Self {
        Self {
            node_id: g.node_id,
            level_id: g.level_id,
            major_way: g.major_way.clone(),
            minor_way: g.minor_way.clone(),
            kind: g.kind.into(),
            gore_nose_xz: g.gore_nose_xz,
            taper_start_s: g.taper_start_s,
            taper_end_s: g.taper_end_s,
            shared_seam_y: g.shared_seam_y,
            abutment_cross_profile: g.abutment_cross_profile.clone(),
        }
    }
}

impl From<&eo_streetscape::structures_handoff::LowerClearanceZone> for LowerClearanceZone {
    fn from(z: &eo_streetscape::structures_handoff::LowerClearanceZone) -> Self {
        Self {
            level_id: z.level_id,
            polygon_xz: z.polygon_xz.clone(),
            surface_y: z.surface_y,
            required_headroom_m: z.required_headroom_m,
            forbid_columns: z.forbid_columns,
        }
    }
}

impl StaticSectionSource {
    /// Adapt a live M6 [`eo_streetscape::structures_handoff::StructuresHandoff`]
    /// into a [`StructureSectionSource`] consumable by `eo-structures`.
    pub fn from_streetscape_handoff(
        handoff: &eo_streetscape::structures_handoff::StructuresHandoff,
    ) -> Self {
        let mut corridors = HashMap::with_capacity(handoff.corridors.len());
        for c in &handoff.corridors {
            let spec = CorridorSectionSpec::from(c);
            let key = spec.way_id.strip_prefix("sf-street-").unwrap_or(&spec.way_id).to_string();
            corridors.insert(key, spec);
        }
        let gores = handoff.gores.iter().map(GoreJoinSpec::from).collect();
        let lower_zones = handoff
            .lower_clearance_zones
            .iter()
            .map(LowerClearanceZone::from)
            .collect();
        Self { corridors, gores, lower_zones }
    }

    /// Adapt an authoritative Phase I [`eo_streetscape::CityStreetTopology`] directly
    /// into a [`StructureSectionSource`] before `eo-structures` solves profiles & touchdowns.
    pub fn from_city_topology(topo: &eo_streetscape::CityStreetTopology) -> Self {
        Self::from_streetscape_handoff(&topo.handoff)
    }
}

impl From<&eo_streetscape::CityStreetTopology> for StaticSectionSource {
    fn from(topo: &eo_streetscape::CityStreetTopology) -> Self {
        Self::from_city_topology(topo)
    }
}

impl From<&eo_streetscape::structures_handoff::StructuresHandoff> for StaticSectionSource {
    fn from(handoff: &eo_streetscape::structures_handoff::StructuresHandoff) -> Self {
        Self::from_streetscape_handoff(handoff)
    }
}

impl From<&eo_streetscape::StreetscapeWorld> for StaticSectionSource {
    fn from(world: &eo_streetscape::StreetscapeWorld) -> Self {
        Self::from_streetscape_handoff(&world.handoff)
    }
}

/// Build a ruled asymmetric funnel / toll-plaza taper deck mesh from a
/// [`CorridorSectionSpec`] using rulebook barrier dimensions read from `standards`.
pub fn build_funnel_mesh_with_standards(
    spec: &CorridorSectionSpec,
    gore: Option<&GoreJoinSpec>,
    centerline: &[[f64; 3]],
    standards: &eo_data::standards::CaStandards,
    lateral_steps: usize,
) -> anyhow::Result<StructureMesh> {
    let dims = Dims::read(standards)?;
    Ok(build_funnel_mesh(spec, gore, centerline, &dims, lateral_steps))
}

/// Build a ruled asymmetric funnel / toll-plaza taper deck mesh from a
/// [`CorridorSectionSpec`] along a 3D centerline (`[x, y, z]`) with optional
/// [`GoreJoinSpec`] smoothstep blending and welded carriageway normals across
/// crests, dips, and gore seams.
pub(crate) fn build_funnel_mesh(
    spec: &CorridorSectionSpec,
    gore: Option<&GoreJoinSpec>,
    centerline: &[[f64; 3]],
    dims: &Dims,
    lateral_steps: usize,
) -> StructureMesh {
    let mut b = Builder::default();
    if centerline.len() < 2 || spec.stations.is_empty() {
        return b.m;
    }
    let cols = lateral_steps.max(4) + 1;
    let asphalt = [56u8, 58, 62];
    let mut cum = vec![0.0; centerline.len()];
    for i in 1..centerline.len() {
        let dx = centerline[i][0] - centerline[i - 1][0];
        let dz = centerline[i][2] - centerline[i - 1][2];
        cum[i] = cum[i - 1] + dx.hypot(dz);
    }

    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(centerline.len());
    for (i, &pt) in centerline.iter().enumerate() {
        let s = cum[i];
        let Some(mut st) = spec.sample(s) else {
            continue;
        };
        if let Some(g) = gore {
            let blend = g.taper_blend(s);
            if let (Some(a), Some(z)) = (spec.stations.first(), spec.stations.last()) {
                st.half_left_m = a.half_left_m + (z.half_left_m - a.half_left_m) * blend;
                st.half_right_m = a.half_right_m + (z.half_right_m - a.half_right_m) * blend;
                st.crown_m = a.crown_m + (z.crown_m - a.crown_m) * blend;
                st.cross_fall = a.cross_fall + (z.cross_fall - a.cross_fall) * blend;
            }
        }
        let prev = centerline[i.saturating_sub(1)];
        let next = centerline[(i + 1).min(centerline.len() - 1)];
        let t = norm([next[0] - prev[0], 0.0, next[2] - prev[2]]);
        let nx = -t[2];
        let nz = t[0];
        let [u0, u1] = st.lateral_bounds();
        let mut row = Vec::with_capacity(cols);
        for c in 0..cols {
            let frac = c as f64 / (cols - 1) as f64;
            let u = u0 + (u1 - u0) * frac;
            let mut dy = st.surface_dy(u);
            if let Some(g) = gore {
                if !g.abutment_cross_profile.is_empty() {
                    let w = g.taper_blend(s);
                    let abut = g.abutment_dy(u);
                    dy = dy * (1.0 - w) + abut * w;
                }
            }
            let pos: V3 = [pt[0] + nx * u, pt[1] + dy, pt[2] + nz * u];
            let v = b.v(
                pos,
                [0.0, 1.0, 0.0],
                asphalt,
                1.0,
                [s, u],
                StructureClass::DeckSurface,
            );
            row.push(v);
        }
        rows.push(row);
    }

    for pair in rows.windows(2) {
        let (r0, r1) = (&pair[0], &pair[1]);
        for c in 0..cols - 1 {
            b.quad([r0[c], r0[c + 1], r1[c + 1], r1[c]], [0.0, 1.0, 0.0]);
        }
    }

    // Add outer concrete barrier curbs where BarrierKind != None.
    let barrier_h = dims.barrier_h;
    let barrier_w = dims.barrier_base;
    let concrete = [168u8, 166, 160];
    if barrier_h > 0.0 && barrier_w > 0.0 {
        for side in [0usize, 1] {
            let mut prev_pair: Option<(u32, u32)> = None;
            for (i, &pt) in centerline.iter().enumerate() {
                let s = cum[i];
                let Some(st) = spec.sample(s) else { continue };
                let kind = if side == 0 { st.barrier_left } else { st.barrier_right };
                if kind == BarrierKind::None {
                    prev_pair = None;
                    continue;
                }
                let prev = centerline[i.saturating_sub(1)];
                let next = centerline[(i + 1).min(centerline.len() - 1)];
                let t = norm([next[0] - prev[0], 0.0, next[2] - prev[2]]);
                let (nx, nz) = (-t[2], t[0]);
                let u = if side == 0 { st.half_left_m } else { -st.half_right_m };
                let y = pt[1] + st.surface_dy(u);
                let n_in = if side == 0 { [-nx, 0.0, -nz] } else { [nx, 0.0, nz] };
                let lo = b.v([pt[0] + nx * u, y, pt[2] + nz * u], n_in, concrete, 0.4, [s, 0.0], StructureClass::Concrete);
                let hi = b.v([pt[0] + nx * u, y + barrier_h, pt[2] + nz * u], n_in, concrete, 0.2, [s, barrier_h], StructureClass::Concrete);
                if let Some((plo, phi)) = prev_pair {
                    b.quad([plo, phi, hi, lo], n_in);
                }
                prev_pair = Some((lo, hi));
            }
        }
    }

    mesh::weld_carriageway_normals(&mut b.m);
    b.m
}
