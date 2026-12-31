//! S8 Unified 3D Elevation Solver.
//!
//! Runs ONCE after the 2D layout (`S1-S7`) is final:
//! - Solves continuous corridor longitudinal profiles respecting `Rulebook` vertical
//!   grade limits (`freeway-profile-grade-max`, `connector-profile-grade-max`,
//!   `ramp-profile-grade-max`) with smooth parabolic vertical curve transitions
//!   across bridge <-> hill <-> ground <-> tunnel regimes.
//! - Solves smooth multi-approach junction elevation surfaces matching every incident
//!   approach mouth's crown, cross-fall, gutter invert, and kerb top (fixes steep
//!   SF hills and skewed junction fans).
//! - Generates explicit vertical `RetainingWallSpan`s whenever the drop from an outer
//!   walk/paving edge to adjacent terrain exceeds the bank limit (eliminating verge
//!   banks poking over paving).
//! - Applies solved 3D heights back onto `StreetContract` and `StructuresHandoff`.

use crate::access::AccessAndRoadsideLayout;
use crate::blocks::BlockLayout;
use crate::contract::StreetContract;
use crate::geom2d::{
    P2, add, arc_lengths, normalize, project_point_to_polyline, right_normal,
    sample_polyline, scale, sub,
};
use crate::junction::{JunctionArea, JunctionLayout};
use crate::network::{CleanedNetwork, LevelKind};
use crate::section::CorridorSection;
use crate::stable_id;
use crate::structures_handoff::StructuresHandoff;
use anyhow::Result;
use eo_data::ElevationGrid;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};

/// Fraction of the queried radius with full terrain slope clamping.
pub(crate) const WALK_FADE_START: f64 = 0.80;

/// Terrain elevation query trait (works with real SF `ElevationGrid` or worldwide synthetic terrain).
pub trait ElevationSampler: Send + Sync {
    fn sample_ground(&self, x: f64, z: f64) -> f64;
    /// Minimum paving elevation where a separate terrain mesh remains under the walk.
    /// A bare elevation survey alone does not impose this constraint.
    fn paving_floor(&self, _x: f64, _z: f64) -> Option<f64> {
        None
    }

    /// The ground a ground-level street's paving is laid from at (x, z): by default the
    /// ground there. A sampler may level it across the street (the ground where the
    /// street's centreline passes, blended between the streets reaching the point) so a
    /// carriageway falls across by its crown only and a walk by its cross slope only, the
    /// side slope taken up past the walk (its bank or wall), not tilting the paving.
    fn sample_street_datum(&self, x: f64, z: f64) -> f64 {
        self.sample_ground(x, z)
    }
}

/// Flat reference ground plane at elevation `y`.
#[derive(Clone, Copy, Debug)]
pub struct FlatElevation(pub f64);

impl ElevationSampler for FlatElevation {
    fn sample_ground(&self, _x: f64, _z: f64) -> f64 {
        self.0
    }
}

/// Analytic hill + ridge terrain for testing steep hillside cuts, retaining walls,
/// and bridge -> hill -> ground -> tunnel vertical profiles.
#[derive(Clone, Copy, Debug)]
pub struct AnalyticHillElevation {
    pub base_y: f64,
    pub ridge_x: f64,
    pub ridge_height: f64,
    pub ridge_half_width: f64,
    pub cross_slope_z: f64,
}

impl ElevationSampler for AnalyticHillElevation {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        let u = (x - self.ridge_x) / self.ridge_half_width.max(1.0);
        let hill = self.ridge_height * (-0.5 * u * u).exp();
        self.base_y + hill + self.cross_slope_z * z
    }
}

/// Real San Francisco `eo_data::ElevationGrid` adapter.
pub struct GridElevationSampler<'a>(pub &'a ElevationGrid);

impl<'a> ElevationSampler for GridElevationSampler<'a> {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        self.0.ground(x, z)
    }
}

/// Solved longitudinal profile of one corridor (`stations_s` -> `datums_y`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorridorProfile {
    pub corridor_idx: usize,
    pub level_id: i8,
    pub max_grade_allowed: f64,
    pub realized_max_grade: f64,
    pub stations_s: Vec<f64>,
    pub datums_y: Vec<f64>,
}

impl CorridorProfile {
    pub fn datum_at_s(&self, s: f64) -> f64 {
        if self.stations_s.is_empty() {
            return 0.0;
        }
        if s <= self.stations_s[0] {
            return self.datums_y[0];
        }
        let last = self.stations_s.len() - 1;
        if s >= self.stations_s[last] {
            return self.datums_y[last];
        }
        let hi = self.stations_s.partition_point(|&v| v < s).clamp(1, last);
        let lo = hi - 1;
        let span = (self.stations_s[hi] - self.stations_s[lo]).max(1e-9);
        let t = ((s - self.stations_s[lo]) / span).clamp(0.0, 1.0);
        self.datums_y[lo] + (self.datums_y[hi] - self.datums_y[lo]) * t
    }
}

/// Vertical retaining wall face replacing a verge bank wherever slope exceeds the bank limit.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RetainingWallSpan {
    pub id: u64,
    pub corridor_idx: usize,
    pub side: i8,
    pub a_top: [f64; 3],
    pub b_top: [f64; 3],
    pub a_bot: [f64; 3],
    pub b_bot: [f64; 3],
}

/// Complete S8 elevation solution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeightSolution {
    pub road_lift_m: f64,
    pub cross_slope: f64,
    pub gutter_width_m: f64,
    pub gutter_depth_m: f64,
    pub curb_height_m: f64,
    pub sidewalk_cross_slope: f64,
    #[serde(default)]
    pub ramp_max_slope: f64,
    pub headroom_local_m: f64,
    pub cluster_datums: Vec<f64>,
    pub profiles: Vec<CorridorProfile>,
    pub retaining_walls: Vec<RetainingWallSpan>,
}

impl HeightSolution {
    /// Exact cambered carriageway height at lateral offset `u` from centerline (`|u| <= half`).
    /// Caps crown height to a realistic single-carriageway half-width (`<= 4.5 m`, ~9 cm max)
    /// so wide 6-lane boulevards never form a 25 cm hump or cliff step where side streets join.
    pub fn cross_section_y(&self, datum: f64, u: f64, half: f64, has_kerb: bool) -> f64 {
        self.cross_section_y_asym(datum, u, half, half, has_kerb)
    }

    /// Asymmetric-safe cambered carriageway height where left/right half-widths `(hl, hr)` may
    /// differ: uses a single shared crown height `cross_slope * ((hl + hr) * 0.5).min(4.5)` at
    /// `u = 0` so left and right sides meet continuously at 0.000 mm across the centerline!
    pub fn cross_section_y_asym(
        &self,
        datum: f64,
        u: f64,
        hl: f64,
        hr: f64,
        has_kerb: bool,
    ) -> f64 {
        let half = if u >= 0.0 { hr } else { hl };
        let a = u.abs().min(half);
        let crown = self.cross_slope * (0.5 * (hl + hr)).min(4.5);
        if !has_kerb {
            return datum + crown * (1.0 - a / half.max(0.1));
        }
        let gutter_start = (half - self.gutter_width_m).max(0.0);
        if a <= gutter_start {
            datum + crown * (1.0 - a / half.max(0.1))
        } else {
            let lip = datum + crown * (1.0 - gutter_start / half.max(0.1));
            let invert = datum - self.gutter_depth_m;
            let t = (a - gutter_start) / (half - gutter_start).max(1e-6);
            lip + (invert - lip) * t
        }
    }

    pub fn curb_top_y(&self, datum: f64) -> f64 {
        datum - self.gutter_depth_m + self.curb_height_m
    }

    pub fn sidewalk_y(&self, datum: f64, dist_from_kerb: f64) -> f64 {
        self.curb_top_y(datum) + self.sidewalk_cross_slope * dist_from_kerb.max(0.0)
    }

    /// Continuous hillside-safe sidewalk elevation at plan point `p` given its nearest ground
    /// kerb point `q_kerb` (`d_kerb = dist(p, q_kerb)`). On flat streets and gentle hills
    /// (`cross-slope <= ramp_max_slope`, ADA 1:12) this matches
    /// `sidewalk_y(terrain(p) + road_lift_m, d_kerb)` identically; on sheer hillside cliffs and
    /// steep uphill cuts (e.g. Upper Terrace, Twin Peaks) where terrain plunges or rises sideways
    /// faster than `ramp_max_slope`, clamping cross-fall keeps the walkway walkable so the outer
    /// sidewalk edge meets the cliff/hill via a crisp vertical concrete retaining wall instead of
    /// tilting 40 deg sideways.
    pub fn eval_sidewalk_y(
        &self,
        p: P2,
        q_kerb: P2,
        d_kerb: f64,
        walk_slope_cap_m: f64,
        terrain: &dyn ElevationSampler,
    ) -> f64 {
        let g_p = terrain.sample_street_datum(p[0], p[1]);
        // Only clamp within `walk_slope_cap_m` (with a smooth fade from 80% to 100% of
        // `walk_slope_cap_m`), where every block/exterior-strip/driveway bbox containing `p`
        // is guaranteed to see the exact same nearest road in `local_roads` — keeping
        // `eval_sidewalk_y(p)` a pure, continuous, tile-invariant function of `p`!
        let g = if d_kerb.is_finite() && d_kerb > 1e-4 && d_kerb < walk_slope_cap_m {
            let g_k = terrain.sample_street_datum(q_kerb[0], q_kerb[1]);
            let max_cross = d_kerb * self.ramp_max_slope.max(self.sidewalk_cross_slope);
            let clamped = g_p.clamp(g_k - max_cross, g_k + max_cross);
            let fade_lo = walk_slope_cap_m * WALK_FADE_START;
            let w = if d_kerb <= fade_lo {
                1.0
            } else {
                let t = ((walk_slope_cap_m - d_kerb) / (walk_slope_cap_m - fade_lo).max(1e-6))
                    .clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            (g_p + w * (clamped - g_p)) + self.road_lift_m
        } else {
            g_p + self.road_lift_m
        };
        self.sidewalk_y(g, d_kerb.min(walk_slope_cap_m))
    }

    pub fn junction_surface_y_with_terrain(
        &self,
        j: &JunctionArea,
        xz: P2,
        terrain: &dyn ElevationSampler,
    ) -> f64 {
        if j.level_id == 0 {
            return self.junction_surface_y_anchored(j, xz, terrain.sample_street_datum(xz[0], xz[1]) + self.road_lift_m, Some(terrain));
        }
        let center_y = self.cluster_datums.get(j.cluster_idx).copied().unwrap_or(0.0);
        self.junction_surface_y_anchored(j, xz, center_y, None)
    }

    /// Exact multi-approach junction surface elevation using each incident leg's actual
    /// asymmetric `(hl, hr)`, `has_kerb`, and uncurbed motorway flatness so EVERY leg mouth
    /// blends with 0.000 m residual into the junction interior (even on mixed curbed/uncurbed
    /// or asymmetric multi-road merges!).
    pub fn junction_surface_y_exact(
        &self,
        j: &JunctionArea,
        xz: P2,
        terrain: &dyn ElevationSampler,
        net: &CleanedNetwork,
        sections: &[CorridorSection],
        jlayout: &JunctionLayout,
    ) -> f64 {
        let anchor_y = if j.level_id == 0 {
            terrain.sample_street_datum(xz[0], xz[1]) + self.road_lift_m
        } else {
            self.cluster_datums.get(j.cluster_idx).copied().unwrap_or(0.0)
        };
        if j.leg_mouths.is_empty() {
            return anchor_y;
        }
        let mut w_sum = 0.0f64;
        let mut y_sum = 0.0f64;
        for m in &j.leg_mouths {
            let Some(prof) = self.profiles.get(m.corridor_idx) else { continue };
            let Some(sec) = sections.get(m.corridor_idx) else { continue };
            let Some(tc) = jlayout.trimmed_corridors.get(m.corridor_idx) else { continue };
            let Some(mc) = net.corridors.get(m.corridor_idx) else { continue };

            let ab = [m.right_pt[0] - m.left_pt[0], m.right_pt[1] - m.left_pt[1]];
            let ab_len2 = ab[0] * ab[0] + ab[1] * ab[1];
            let f = if ab_len2 > 1e-9 {
                (((xz[0] - m.left_pt[0]) * ab[0] + (xz[1] - m.left_pt[1]) * ab[1]) / ab_len2)
                    .clamp(0.0, 1.0)
            } else {
                0.5
            };
            let qx = m.left_pt[0] + ab[0] * f;
            let qz = m.left_pt[1] + ab[1] * f;
            let s_pos = if m.at_start {
                tc.trim_start_m
            } else {
                (mc.length() - tc.trim_end_m).max(0.0)
            };
            let hl = sec.carriageway_half_left_at(s_pos).max(0.1);
            let hr = sec.carriageway_half_right_at(s_pos).max(0.1);
            let u = if m.at_start {
                f * (hl + hr) - hl
            } else {
                hr - f * (hl + hr)
            };
            let datum = if j.level_id == 0 {
                terrain.sample_street_datum(qx, qz) + self.road_lift_m
            } else {
                let s_mouth = if m.at_start {
                    prof.stations_s.first().copied().unwrap_or(0.0)
                } else {
                    prof.stations_s.last().copied().unwrap_or(0.0)
                };
                prof.datum_at_s(s_mouth)
            };
            let flat_mw = !sec.has_kerb && matches!(mc.highway.as_str(), "motorway" | "motorway_link");
            let py = if flat_mw {
                datum
            } else {
                self.cross_section_y_asym(datum, u, hl, hr, sec.has_kerb)
            };
            let d2 = (xz[0] - qx).powi(2) + (xz[1] - qz).powi(2);
            if d2 < 1e-6 {
                return py;
            }
            let w = 1.0 / d2;
            w_sum += w;
            y_sum += w * py;
        }
        let dc2 = (xz[0] - j.center[0]).powi(2) + (xz[1] - j.center[1]).powi(2);
        let wc = if j.level_id == 0 { 0.45 / (dc2.min(16.0) + 2.0) } else { 0.35 / (dc2 + 2.0) };
        w_sum += wc;
        y_sum += wc * anchor_y;

        y_sum / w_sum.max(1e-9)
    }

    pub fn junction_surface_y(&self, j: &JunctionArea, xz: P2) -> f64 {
        let center_y = self.cluster_datums.get(j.cluster_idx).copied().unwrap_or(0.0);
        self.junction_surface_y_anchored(j, xz, center_y, None)
    }

    fn junction_surface_y_anchored(
        &self,
        j: &JunctionArea,
        xz: P2,
        anchor_y: f64,
        terrain: Option<&dyn ElevationSampler>,
    ) -> f64 {
        if j.leg_mouths.is_empty() {
            return anchor_y;
        }
        // Exact boundary-pinning harmonic weights (`1 / d^2` with Dirichlet pin for `d < 1e-3`)
        // across every leg mouth's left gutter, crown center, and right gutter!
        let mut w_sum = 0.0f64;
        let mut y_sum = 0.0f64;

        for m in &j.leg_mouths {
            let Some(prof) = self.profiles.get(m.corridor_idx) else { continue };
            let s_mouth = if m.at_start {
                prof.stations_s.first().copied().unwrap_or(0.0)
            } else {
                prof.stations_s.last().copied().unwrap_or(0.0)
            };
            let ab = [m.right_pt[0] - m.left_pt[0], m.right_pt[1] - m.left_pt[1]];
            let ab_len2 = ab[0] * ab[0] + ab[1] * ab[1];
            let mouth_w = ab_len2.sqrt();
            let half = (mouth_w * 0.5).max(0.5);
            let has_kerb = j.level_id == 0;
            // Continuous transfinite boundary projection onto mouth segment `[left_pt, right_pt]`
            // so EVERY millimeter of the leg mouth matches the incoming corridor's exact cambered
            // + guttered `cross_section_y` to 0.000 m!
            let t = if ab_len2 > 1e-9 {
                (((xz[0] - m.left_pt[0]) * ab[0] + (xz[1] - m.left_pt[1]) * ab[1]) / ab_len2)
                    .clamp(0.0, 1.0)
            } else {
                0.5
            };
            let qx = m.left_pt[0] + ab[0] * t;
            let qz = m.left_pt[1] + ab[1] * t;
            let datum = if let (0, Some(terr)) = (j.level_id, terrain) {
                terr.sample_street_datum(qx, qz) + self.road_lift_m
            } else {
                prof.datum_at_s(s_mouth)
            };
            let u_at_t = (t - 0.5) * mouth_w;
            let py = self.cross_section_y(datum, u_at_t, half, has_kerb);
            let d2 = (xz[0] - qx).powi(2) + (xz[1] - qz).powi(2);
            if d2 < 1e-6 {
                return py;
            }
            let w = 1.0 / d2;
            w_sum += w;
            y_sum += w * py;
        }
        // Soft interior anchor follows terrain on ground junctions without overriding mouth pins.
        let dc2 = (xz[0] - j.center[0]).powi(2) + (xz[1] - j.center[1]).powi(2);
        let wc = if j.level_id == 0 { 0.45 / (dc2.min(16.0) + 2.0) } else { 0.35 / (dc2 + 2.0) };
        w_sum += wc;
        y_sum += wc * anchor_y;

        y_sum / w_sum.max(1e-9)
    }
}

/// Compute deterministic per-cluster elevation datums with full `LevelSeam` propagation
/// (`L3 -> L2 -> L1 -> L0`, `L-2 -> L-1 -> L0`). Called once in Phase I `build_topology`
/// so every Phase II 128 m tile inherits frozen tile-invariant cluster heights across seams.
pub(crate) fn compute_cluster_datums(
    net: &CleanedNetwork,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
) -> Result<Vec<f64>> {
    let gutter_width_m = rb.gutter_width()?;
    let gutter_slope = rb.gutter_cross_slope()?;
    let gutter_depth_m = gutter_width_m * gutter_slope;
    let curb_height_m = rb.curb_height()?;
    let headroom_fwy = rb.headroom_freeway()?;
    let deck_clearance = headroom_fwy + rb.barrier_height()?;
    let road_lift_m = curb_height_m * 3.0 + gutter_depth_m;
    Ok(compute_cluster_datums_inner(
        net,
        terrain,
        road_lift_m,
        deck_clearance,
        None,
    ))
}

fn compute_cluster_datums_inner(
    net: &CleanedNetwork,
    terrain: &dyn ElevationSampler,
    road_lift_m: f64,
    deck_clearance: f64,
    pinned_datums: Option<&std::collections::HashMap<u64, f64>>,
) -> Vec<f64> {
    let mut cluster_datums: Vec<f64> = net
        .clusters
        .iter()
        .map(|cl| {
            if let Some(&pinned) = pinned_datums.and_then(|m| m.get(&cl.id)) {
                return pinned;
            }
            let g = terrain.sample_ground(cl.center[0], cl.center[1]);
            if cl.level_id == 0 {
                g + road_lift_m
            } else if cl.level_id > 0 {
                g + road_lift_m + (cl.level_id as f64) * deck_clearance
            } else {
                g - ((-cl.level_id) as f64) * deck_clearance
            }
        })
        .collect();

    // Propagate `LevelSeam` elevations outward from ground (`|anchor_level| = 0, 1, 2, ...`)
    // so multi-level chains (`L3 -> L2 -> L1 -> L0` and `L-2 -> L0`) weld cleanly in one
    // deterministic pass.
    let mut seam_order: Vec<usize> = (0..net.level_seams.len()).collect();
    seam_order.sort_by_key(|&si| {
        let s = &net.level_seams[si];
        let anchor_lvl = net
            .clusters
            .get(s.cluster_idx)
            .map(|c| c.level_id.abs())
            .unwrap_or(0);
        (anchor_lvl, s.id)
    });
    for si in seam_order {
        let seam = &net.level_seams[si];
        if seam.cluster_idx >= cluster_datums.len() {
            continue;
        }
        let anchor_y = cluster_datums[seam.cluster_idx];
        if seam.upper_cluster_idx < cluster_datums.len() {
            cluster_datums[seam.upper_cluster_idx] = anchor_y;
        }
        if seam.lower_cluster_idx < cluster_datums.len() {
            cluster_datums[seam.lower_cluster_idx] = anchor_y;
        }
    }
    cluster_datums
}

/// Solve S8 unified 3D elevations after 2D layout is complete.
pub fn solve_heights(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
) -> Result<HeightSolution> {
    solve_heights_with_datums(net, sections, jlayout, blocks, access, terrain, rb, None)
}

/// Solve S8 unified 3D elevations, pinning any cluster whose `id` exists in `pinned_datums`
/// to its frozen Phase I elevation datum so adjacent 128 m tiles match identically across seams.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_heights_with_datums(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    _blocks: &BlockLayout,
    _access: &AccessAndRoadsideLayout,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
    pinned_datums: Option<&std::collections::HashMap<u64, f64>>,
) -> Result<HeightSolution> {
    let cross_slope = rb.carriageway_cross_slope()?;
    let gutter_width_m = rb.gutter_width()?;
    let gutter_slope = rb.gutter_cross_slope()?;
    let gutter_depth_m = gutter_width_m * gutter_slope;
    let curb_height_m = rb.curb_height()?;
    let sidewalk_cross_slope = rb.sidewalk_cross_slope()?;
    let headroom_fwy = rb.headroom_freeway()?;
    let headroom_local_m = rb.headroom_local()?;
    let max_grade_fwy = rb.max_grade_freeway()?;
    let max_grade_conn = rb.max_grade_connector()?;
    let max_grade_ramp = rb.max_grade_ramp()?;
    let bank_slope_max = rb.ramp_running_slope_max()?;
    let deck_clearance = headroom_fwy + rb.barrier_height()?;
    // Road lift above bare terrain equals 3x curb height plus gutter pan drop so the gutter
    // flowline stands at `3x curb_height` and `curb_top_y = road_lift - gutter_depth + curb_height`
    // aligns with city footway/plaza datums (e.g. Harry Bridges Plaza and storefront thresholds).
    let road_lift_m = curb_height_m * 3.0 + gutter_depth_m;

    // 1. Solve base cluster heights according to vertical `level_id` (inheriting frozen Phase I
    //    datums when provided), then weld ALL authoritative `net.level_seams` (`L1<->L0`,
    //    `L-1<->L0`, `L-2<->L0`, `L2<->L1`, `L3<->L2`) so `|y_upper - y_lower| <= 0.01 m`!
    let cluster_datums =
        compute_cluster_datums_inner(net, terrain, road_lift_m, deck_clearance, pinned_datums);

    // 2. Solve smooth longitudinal profiles per corridor obeying rulebook vertical grade limits
    //    and parabolic crest/sag smoothing (fixes abrupt abutment & tunnel portal steps!).
    let mut profiles = Vec::with_capacity(net.corridors.len());
    for (ci, (c, tc)) in net.corridors.iter().zip(&jlayout.trimmed_corridors).enumerate() {
        let max_grade = match c.level_kind {
            LevelKind::BridgeDeck => max_grade_fwy.max(max_grade_conn),
            LevelKind::Ramp => max_grade_ramp,
            LevelKind::TunnelBore | LevelKind::CutAndCover => max_grade_conn,
            LevelKind::Ground => max_grade_ramp * 4.5, // urban hills (e.g. SF 31.5% Filbert) follow surveyed terrain
        };
        if c.is_switchback && c.level_kind == LevelKind::Ground && tc.centerline.len() >= 2 {
            let sec = &sections[ci];
            let half_w = 0.5 * (sec.carriage_left_m + sec.carriage_right_m);
            let (stations_s, datums_y) = crate::switchback::solve_switchback_profile(
                &tc.centerline,
                half_w,
                curb_height_m,
                road_lift_m,
                terrain,
            );
            let mut realized = 0.0f64;
            for i in 0..datums_y.len().saturating_sub(1) {
                let ds = (stations_s[i + 1] - stations_s[i]).max(0.1);
                realized = realized.max(((datums_y[i + 1] - datums_y[i]) / ds).abs());
            }
            profiles.push(CorridorProfile {
                corridor_idx: ci,
                level_id: c.level_id,
                max_grade_allowed: max_grade,
                realized_max_grade: realized,
                stations_s,
                datums_y,
            });
            continue;
        }
        let cum = arc_lengths(&tc.centerline);
        let total = *cum.last().unwrap_or(&0.0);
        // Never clamp ground corridor station spacing to 64 coarse steps (keeps long arterials
        // like Geneva Ave sampled at <= 4 m uniformly on both sides of every 128 m tile border!).
        let n_steps = if c.level_kind == LevelKind::Ground {
            ((total / 4.0).ceil() as usize).clamp(2, 512)
        } else {
            ((total / 4.0).ceil() as usize).clamp(2, 64)
        };
        let mut stations_s = Vec::with_capacity(n_steps + 1);
        let mut raw_y = Vec::with_capacity(n_steps + 1);

        let y_start = cluster_datums.get(c.start_cluster).copied().unwrap_or(0.0);
        let y_end = cluster_datums.get(c.end_cluster).copied().unwrap_or(0.0);

        let lvl_s = c.end_levels[0] as f64;
        let lvl_e = c.end_levels[1] as f64;
        for k in 0..=n_steps {
            let frac = k as f64 / n_steps as f64;
            let s = frac * total;
            let (pt, _) = sample_polyline(&tc.centerline, &cum, s);
            let g = terrain.sample_ground(pt[0], pt[1]);
            let eff_lvl = lvl_s + (lvl_e - lvl_s) * frac;
            let y_target = match c.level_kind {
                LevelKind::Ground => g + road_lift_m,
                LevelKind::BridgeDeck | LevelKind::Ramp => {
                    let deck_line = y_start + (y_end - y_start) * frac;
                    let min_clear = if eff_lvl <= 0.0 {
                        g + road_lift_m
                    } else {
                        let w_elev = eff_lvl.min(1.0);
                        (g + road_lift_m) * (1.0 - w_elev)
                            + (g + eff_lvl * deck_clearance * 0.85) * w_elev
                    };
                    deck_line.max(min_clear)
                }
                LevelKind::TunnelBore | LevelKind::CutAndCover => {
                    let bore_line = y_start + (y_end - y_start) * frac;
                    let depth_w = (-eff_lvl).clamp(0.0, 1.0);
                    let max_roof = (g + road_lift_m) * (1.0 - depth_w)
                        + (g - headroom_fwy - rb.barrier_height()?) * depth_w;
                    bore_line.min(max_roof)
                }
            };
            stations_s.push(s);
            raw_y.push(y_target);
        }

        // Pin grade-separated bridge/tunnel endpoints strictly to cluster datums for zero
        // abutment/portal discontinuity; ground corridors hug true terrain at their trimmed
        // mouths so steep hillside intersections tilt naturally instead of burying into hills!
        if c.level_kind != LevelKind::Ground && !raw_y.is_empty() {
            raw_y[0] = y_start;
            *raw_y.last_mut().unwrap() = y_end;
        }

        // Enforce longitudinal grade limit via forward-backward relaxation + parabolic smoothing.
        let mut datums_y = raw_y;
        if c.level_kind != LevelKind::Ground && datums_y.len() >= 3 {
            for _iter in 0..6 {
                for i in 1..datums_y.len() - 1 {
                    let ds_l = (stations_s[i] - stations_s[i - 1]).max(0.1);
                    let ds_r = (stations_s[i + 1] - stations_s[i]).max(0.1);
                    let lo = (datums_y[i - 1] - max_grade * ds_l).max(datums_y[i + 1] - max_grade * ds_r);
                    let hi = (datums_y[i - 1] + max_grade * ds_l).min(datums_y[i + 1] + max_grade * ds_r);
                    let smooth = 0.25 * datums_y[i - 1] + 0.5 * datums_y[i] + 0.25 * datums_y[i + 1];
                    datums_y[i] = if lo <= hi { smooth.clamp(lo, hi) } else { 0.5 * (datums_y[i - 1] + datums_y[i + 1]) };
                }
            }
        }

        let mut realized = 0.0f64;
        for i in 0..datums_y.len().saturating_sub(1) {
            let ds = (stations_s[i + 1] - stations_s[i]).max(0.1);
            realized = realized.max(((datums_y[i + 1] - datums_y[i]) / ds).abs());
        }

        profiles.push(CorridorProfile {
            corridor_idx: ci,
            level_id: c.level_id,
            max_grade_allowed: max_grade,
            realized_max_grade: realized,
            stations_s,
            datums_y,
        });
    }

    // 3. Emit vertical retaining walls wherever the outer walk/paving edge sits higher or lower
    //    than terrain by more than `curb_height_m` over the bank reach (eliminating verge banks
    //    poking over adjacent paving on steep hills!).
    let mut retaining_walls = Vec::new();
    let sol_tmp = HeightSolution {
        road_lift_m,
        cross_slope,
        gutter_width_m,
        gutter_depth_m,
        curb_height_m,
        sidewalk_cross_slope,
        ramp_max_slope: bank_slope_max,
        headroom_local_m,
        cluster_datums: cluster_datums.clone(),
        profiles: profiles.clone(),
        retaining_walls: Vec::new(),
    };

    let ground_road_aabbs: Vec<((P2, P2), &[P2])> = jlayout
        .trimmed_corridors
        .iter()
        .filter(|otc| otc.level_id == 0)
        .flat_map(|otc| otc.all_carriageway_polygons())
        .map(|p| (crate::geom2d::bbox(p), p.as_slice()))
        .chain(
            jlayout
                .junctions
                .iter()
                .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                .map(|j| (crate::geom2d::bbox(&j.polygon), j.polygon.as_slice())),
        )
        .collect();

    let bank_probe_m = rb.sidewalk_width_commercial()?;
    let bank_limit = bank_slope_max * 2.0 + curb_height_m;
    let cut_wall_thresh = bank_limit * 2.2;
    let pt_in_ground_road = |p: P2| -> bool {
        ground_road_aabbs.iter().any(|&((mn, mx), poly)| {
            p[0] >= mn[0]
                && p[0] <= mx[0]
                && p[1] >= mn[1]
                && p[1] <= mx[1]
                && crate::geom2d::point_in_polygon(p, poly)
        })
    };

    for (ci, (tc, sec)) in jlayout.trimmed_corridors.iter().zip(sections).enumerate() {
        if tc.level_id != 0 || tc.centerline.len() < 2 || net.corridors[ci].is_switchback {
            continue;
        }
        let prof = &profiles[ci];
        let raw_cum = arc_lengths(&tc.centerline);
        let raw_total = *raw_cum.last().unwrap_or(&0.0);
        if raw_total < 0.5 {
            continue;
        }
        // Subdivide long spans (`<= 6.0 m`) so deep cut trenches (e.g. Cesar Chavez under US-101)
        // emit accurate vertical retaining walls tracking the embankment profile cleanly!
        let mut dense_s: Vec<f64> = Vec::with_capacity(tc.centerline.len() * 2);
        for w in raw_cum.windows(2) {
            dense_s.push(w[0]);
            let span = w[1] - w[0];
            if span > 6.0 {
                let steps = (span / 6.0).ceil() as usize;
                for k in 1..steps {
                    dense_s.push(w[0] + span * (k as f64 / steps as f64));
                }
            }
        }
        dense_s.push(raw_total);
        let dense_pts: Vec<P2> = dense_s
            .iter()
            .map(|&s| sample_polyline(&tc.centerline, &raw_cum, s).0)
            .collect();

        for side_sgn in [-1i8, 1i8] {
            let outer_off = if side_sgn > 0 {
                sec.carriage_right_m + sec.kerb_width_right_m + sec.walk_right_m
            } else {
                sec.carriage_left_m + sec.kerb_width_left_m + sec.walk_left_m
            };
            if outer_off <= 0.5 {
                continue;
            }
            for wi in 0..dense_pts.len() - 1 {
                let p0 = dense_pts[wi];
                let p1 = dense_pts[wi + 1];
                if crate::geom2d::dist(p0, p1) < 0.2 {
                    continue;
                }
                let dir = normalize(sub(p1, p0));
                let rn = right_normal(dir);
                let out_n = scale(rn, side_sgn as f64);
                let a2 = add(p0, scale(out_n, outer_off));
                let b2 = add(p1, scale(out_n, outer_off));
                let d0 = prof.datum_at_s(dense_s[wi]);
                let d1 = prof.datum_at_s(dense_s[wi + 1]);
                let walk_d = if side_sgn > 0 { sec.walk_right_m } else { sec.walk_left_m };
                let g0 = terrain.sample_ground(a2[0], a2[1]);
                let g1 = terrain.sample_ground(b2[0], b2[1]);
                // the walk's outer edge as `eval_sidewalk_y` lays it (from the street datum)
                let w0 = terrain.sample_street_datum(a2[0], a2[1]);
                let w1 = terrain.sample_street_datum(b2[0], b2[1]);
                // Never emit a retaining wall whose midpoint cuts through a ground carriageway or junction!
                let mid_rw = [(a2[0] + b2[0]) * 0.5, (a2[1] + b2[1]) * 0.5];
                if pt_in_ground_road(mid_rw) {
                    continue;
                }
                // Ground sidewalks follow `terrain(p) + road_lift_m` (mesh.rs `eval_walk_y`) rather
                // than projecting centerline datum `d0` horizontally across steep sidehills.
                let walk0 = if sec.has_kerb {
                    sol_tmp.sidewalk_y(w0 + road_lift_m, walk_d)
                } else {
                    w0 + road_lift_m
                };
                let walk1 = if sec.has_kerb {
                    sol_tmp.sidewalk_y(w1 + road_lift_m, walk_d)
                } else {
                    w1 + road_lift_m
                };
                let road_edge0 = if sec.has_kerb { sol_tmp.sidewalk_y(d0, walk_d) } else { d0 };
                let road_edge1 = if sec.has_kerb { sol_tmp.sidewalk_y(d1, walk_d) } else { d1 };
                let y0 = road_edge0.min(walk0);
                let y1 = road_edge1.min(walk1);

                // Check for a deep CUT embankment where terrain behind the outer walk/edge rises
                // sharply above the roadway datum (e.g. Cesar Chavez trench under US-101)!
                let bank_a = add(a2, scale(out_n, bank_probe_m));
                let bank_b = add(b2, scale(out_n, bank_probe_m));
                let mid_bank = [(bank_a[0] + bank_b[0]) * 0.5, (bank_a[1] + bank_b[1]) * 0.5];
                let bank_clear = !pt_in_ground_road(mid_bank);
                let cut_top0 = if bank_clear {
                    g0.max(terrain.sample_ground(bank_a[0], bank_a[1]))
                } else {
                    g0
                };
                let cut_top1 = if bank_clear {
                    g1.max(terrain.sample_ground(bank_b[0], bank_b[1]))
                } else {
                    g1
                };
                let cut_depth0 = cut_top0 - road_edge0;
                let cut_depth1 = cut_top1 - road_edge1;

                let ref0 = g0 + road_lift_m;
                let ref1 = g1 + road_lift_m;
                if cut_depth0 > cut_wall_thresh || cut_depth1 > cut_wall_thresh {
                    // Cut retaining wall: rises from roadway/walk edge up to the top of the cut
                    // embankment, facing INWARD toward the roadway trench!
                    let bot0 = road_edge0.min(g0) - curb_height_m;
                    let bot1 = road_edge1.min(g1) - curb_height_m;
                    let top0 = cut_top0 + curb_height_m;
                    let top1 = cut_top1 + curb_height_m;
                    if top0 > bot0 + curb_height_m * 2.0 && top1 > bot1 + curb_height_m * 2.0 {
                        // In `mesh.rs`, quad `[a_bot, b_bot, b_top]` has normal `(b - a) x (+Y) = (-dz, 0, dx) = right_normal(b - a)`.
                        // Cut retaining walls must face INWARD (`-out_n`) toward the roadway trench!
                        let d_seg = sub(b2, a2);
                        let want_in = scale(out_n, -1.0);
                        let (wa_top, wb_top, wa_bot, wb_bot) =
                            if (-d_seg[1] * want_in[0] + d_seg[0] * want_in[1]) < 0.0 {
                                ([b2[0], top1, b2[1]], [a2[0], top0, a2[1]], [b2[0], bot1, b2[1]], [a2[0], bot0, a2[1]])
                            } else {
                                ([a2[0], top0, a2[1]], [b2[0], top1, b2[1]], [a2[0], bot0, a2[1]], [b2[0], bot1, b2[1]])
                            };
                        retaining_walls.push(RetainingWallSpan {
                            id: stable_id("retwall-cut", &format!("{}:{side_sgn}:{wi}", tc.corridor_id)),
                            corridor_idx: ci,
                            side: side_sgn,
                            a_top: wa_top,
                            b_top: wb_top,
                            a_bot: wa_bot,
                            b_bot: wb_bot,
                        });
                    }
                } else if (y0 - ref0).abs() > bank_limit * 2.5 || (y1 - ref1).abs() > bank_limit * 2.5 {
                    // Fill retaining wall: road sits above lower terrain slope, facing OUTWARD (`+out_n`).
                    let top0 = y0.min(walk0);
                    let bot0 = y0.min(g0) - curb_height_m;
                    let top1 = y1.min(walk1);
                    let bot1 = y1.min(g1) - curb_height_m;
                    if top0 > bot0 + 0.15 && top1 > bot1 + 0.15 {
                        let d_seg = sub(b2, a2);
                        let (wa_top, wb_top, wa_bot, wb_bot) =
                            if (-d_seg[1] * out_n[0] + d_seg[0] * out_n[1]) < 0.0 {
                                ([b2[0], top1, b2[1]], [a2[0], top0, a2[1]], [b2[0], bot1, b2[1]], [a2[0], bot0, a2[1]])
                            } else {
                                ([a2[0], top0, a2[1]], [b2[0], top1, b2[1]], [a2[0], bot0, a2[1]], [b2[0], bot1, b2[1]])
                            };
                        retaining_walls.push(RetainingWallSpan {
                            id: stable_id("retwall", &format!("{}:{side_sgn}:{wi}", tc.corridor_id)),
                            corridor_idx: ci,
                            side: side_sgn,
                            a_top: wa_top,
                            b_top: wb_top,
                            a_bot: wa_bot,
                            b_bot: wb_bot,
                        });
                    }
                }
            }
        }
    }

    Ok(HeightSolution {
        road_lift_m,
        cross_slope,
        gutter_width_m,
        gutter_depth_m,
        curb_height_m,
        sidewalk_cross_slope,
        ramp_max_slope: bank_slope_max,
        headroom_local_m,
        cluster_datums,
        profiles,
        retaining_walls,
    })
}

/// Apply solved S8 heights directly into `StreetContract` and `StructuresHandoff`.
pub fn apply_heights_to_contract(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    heights: &HeightSolution,
    contract: &mut StreetContract,
    handoff: &mut StructuresHandoff,
) {
    // Map corridor_id -> corridor_idx for O(1) lookup.
    let mut cid_to_idx = std::collections::HashMap::with_capacity(net.corridors.len());
    for (ci, c) in net.corridors.iter().enumerate() {
        cid_to_idx.insert(c.id, ci);
    }

    let sample_corridor_y = |ci: usize, xz: P2| -> f64 {
        let tc = &jlayout.trimmed_corridors[ci];
        let sec = &sections[ci];
        let prof = &heights.profiles[ci];
        if let Some((s, u, _, _)) = project_point_to_polyline(xz, &tc.centerline) {
            let d = prof.datum_at_s(s);
            let half = if u >= 0.0 {
                sec.carriageway_half_right_at(tc.trim_start_m + s)
            } else {
                sec.carriageway_half_left_at(tc.trim_start_m + s)
            };
            heights.cross_section_y(d, u, half, sec.has_kerb)
        } else {
            prof.datum_at_s(0.0)
        }
    };

    for lane in &mut contract.traffic_graph.lanes {
        if let Some(&ci) = cid_to_idx.get(&lane.corridor_id) {
            for pt in &mut lane.centerline_3d {
                pt[1] = sample_corridor_y(ci, [pt[0], pt[2]]);
            }
        }
    }

    for arc in &mut contract.traffic_graph.turn_arcs {
        if let Some(j) = jlayout.junctions.iter().find(|j| j.cluster_id == arc.junction_id) {
            for pt in &mut arc.points_3d {
                pt[1] = heights.junction_surface_y(j, [pt[0], pt[2]]);
            }
        }
    }

    for bay in &mut contract.parking_map.bays {
        if let Some(&ci) = cid_to_idx.get(&bay.corridor_id) {
            bay.origin_3d[1] = sample_corridor_y(ci, [bay.origin_3d[0], bay.origin_3d[2]]);
        }
    }

    for sp in &mut contract.signal_plans {
        if let Some(j) = jlayout.junctions.iter().find(|j| j.cluster_id == sp.junction_id) {
            for ph in &mut sp.phases {
                for head in &mut ph.ped_heads {
                    for end in &mut head.ends_3d {
                        end[1] = heights.curb_top_y(heights.junction_surface_y(j, [end[0], end[2]]));
                    }
                }
            }
        }
    }

    // Update legacy TrafficPlan heights too!
    for (si, ts) in contract.traffic_plan.sections.iter_mut().enumerate() {
        if si < jlayout.trimmed_corridors.len() {
            let ci = jlayout.trimmed_corridors[si].corridor_idx;
            for pt in &mut ts.surface {
                pt[1] = sample_corridor_y(ci, [pt[0], pt[2]]);
            }
        }
    }
    for (ji, tj) in contract.traffic_plan.junctions.iter_mut().enumerate() {
        if let Some(j) = jlayout.junctions.get(ji) {
            tj.center[1] = heights.junction_surface_y(j, j.center) as f32;
            for r in &mut tj.rim {
                r[1] = heights.junction_surface_y(j, [r[0] as f64, r[2] as f64]) as f32;
            }
        }
    }

    // Populate GoreJoinSpec::shared_seam_y for `eo-structures` M6!
    for gore in &mut handoff.gores {
        if let Some(cl_idx) = net.clusters.iter().position(|c| c.id == gore.node_id) {
            gore.shared_seam_y = heights.cluster_datums.get(cl_idx).copied();
        } else if let Some(seam) = net.level_seams.iter().find(|s| s.id == gore.node_id) {
            gore.shared_seam_y = heights.cluster_datums.get(seam.cluster_idx).copied();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::build_access_and_roadside;
    use crate::blocks::build_blocks_and_sidewalks;
    use crate::contract::build_street_contract;
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections;
    use crate::structures_handoff::build_structures_handoff;

    #[test]
    fn bridge_hill_ground_tunnel_corridor_solves_continuous_heights_and_retaining_walls() {
        let src = build_world_hardset_network("bridge-hill-ground-tunnel-corridor").unwrap();
        let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
        let net = clean_network(&src, &rb).unwrap();
        let secs = build_sections(&net, &rb).unwrap();
        let jl = build_junctions(&net, &secs, &rb).unwrap();
        let bl = build_blocks_and_sidewalks(&net, &secs, &jl, &rb).unwrap();
        let acc = build_access_and_roadside(&src, &net, &secs, &jl, &bl, &rb).unwrap();
        let mut contract = build_street_contract(&src, &net, &secs, &jl, &bl, &acc, &rb).unwrap();
        let mut handoff = build_structures_handoff(&net, &secs, &rb).unwrap();

        let hill = AnalyticHillElevation {
            base_y: 10.0,
            ridge_x: 10.0,
            ridge_height: 18.0,
            ridge_half_width: 45.0,
            cross_slope_z: 0.18,
        };
        let heights = solve_heights(&net, &secs, &jl, &bl, &acc, &hill, &rb).unwrap();
        apply_heights_to_contract(&net, &secs, &jl, &heights, &mut contract, &mut handoff);

        assert!(!heights.profiles.is_empty());
        assert!(!heights.retaining_walls.is_empty(), "steep hillside cross-slope must emit retaining walls");
        assert!(contract.traffic_graph.lanes.iter().all(|l| l.centerline_3d.iter().all(|p| p[1].is_finite())));
    }
}
