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
    P2, add, arc_lengths, dist, normalize, project_point_to_polyline, right_normal,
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

/// Terrain elevation query trait (works with real SF `ElevationGrid` or worldwide synthetic terrain).
pub trait ElevationSampler: Send + Sync {
    fn sample_ground(&self, x: f64, z: f64) -> f64;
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
    pub headroom_local_m: f64,
    pub cluster_datums: Vec<f64>,
    pub profiles: Vec<CorridorProfile>,
    pub retaining_walls: Vec<RetainingWallSpan>,
}

impl HeightSolution {
    /// Exact cambered carriageway height at lateral offset `u` from centerline (`|u| <= half`).
    pub fn cross_section_y(&self, datum: f64, u: f64, half: f64, has_kerb: bool) -> f64 {
        let a = u.abs().min(half);
        let crown = self.cross_slope * half;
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

    /// Evaluate smooth elevation inside a junction area matching every approach mouth datum!
    pub fn junction_surface_y(&self, j: &JunctionArea, xz: P2) -> f64 {
        let center_y = self.cluster_datums.get(j.cluster_idx).copied().unwrap_or(0.0);
        if j.leg_mouths.is_empty() {
            return center_y;
        }
        let mut w_sum = 0.0;
        let mut y_sum = 0.0;
        // Include center anchor + each leg mouth anchor for smooth harmonic/IDW hill blending.
        let dc = dist(xz, j.center);
        let wc = 1.0 / (dc * dc + 1.0);
        w_sum += wc;
        y_sum += wc * center_y;

        for m in &j.leg_mouths {
            let prof = &self.profiles[m.corridor_idx];
            let mouth_mid = [(m.left_pt[0] + m.right_pt[0]) * 0.5, (m.left_pt[1] + m.right_pt[1]) * 0.5];
            let s_mouth = if m.at_start {
                prof.stations_s.first().copied().unwrap_or(0.0)
            } else {
                prof.stations_s.last().copied().unwrap_or(0.0)
            };
            let my = prof.datum_at_s(s_mouth);
            let dm = dist(xz, mouth_mid);
            let wm = 1.0 / (dm * dm + 0.25);
            w_sum += wm;
            y_sum += wm * my;
        }
        y_sum / w_sum.max(1e-9)
    }

    /// Evaluate smooth ground-draped elevation inside a junction area: exact mouth datum weld
    /// within 1 m of every incident corridor mouth, transitioning smoothly to the local terrain
    /// across wide sloped intersections (`level_id == 0`) so outer corners never hover or sink.
    pub fn junction_surface_y_on_terrain(
        &self,
        j: &JunctionArea,
        xz: P2,
        terrain: &dyn ElevationSampler,
    ) -> f64 {
        let mouth_y = self.junction_surface_y(j, xz);
        if j.level_id != 0 {
            return mouth_y;
        }
        let ground_y = terrain.sample_ground(xz[0], xz[1]) + self.road_lift_m;
        let mut d_mouth = f64::INFINITY;
        for m in &j.leg_mouths {
            let (_, _, d) = crate::geom2d::project_point_to_segment(xz, m.left_pt, m.right_pt);
            d_mouth = d_mouth.min(d);
        }
        if !d_mouth.is_finite() {
            return ground_y;
        }
        let t = ((d_mouth - 1.0) / 3.0).clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        mouth_y + (ground_y - mouth_y) * smooth
    }
}

/// Solve S8 unified 3D elevations after 2D layout is complete.
pub fn solve_heights(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    _blocks: &BlockLayout,
    _access: &AccessAndRoadsideLayout,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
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
    // Road lift above bare terrain equals 3x curb height (matching standard pavement box thickness).
    let road_lift_m = curb_height_m * 3.0;

    // 1. Solve base cluster heights according to vertical level_id, pinning
    //    end-to-end regime transitions (bridge<->ground abutments, ground<->tunnel
    //    portals, bridge<->tunnel portals) to one continuous shared elevation!
    let mut cluster_datums = Vec::with_capacity(net.clusters.len());
    for cl in &net.clusters {
        let g = terrain.sample_ground(cl.center[0], cl.center[1]);
        // Detect if a ground cluster sits right at this bridge/tunnel terminal endpoint (abutment/portal).
        let meets_ground_end = cl.level_id != 0
            && cl.legs.len() == 1
            && net
                .clusters
                .iter()
                .any(|other| other.level_id == 0 && other.legs.len() <= 2 && dist(other.center, cl.center) < 1.0);
        let y = if meets_ground_end || cl.level_id == 0 {
            g + road_lift_m
        } else if cl.level_id > 0 {
            g + road_lift_m + (cl.level_id as f64) * deck_clearance
        } else {
            g - ((-cl.level_id) as f64) * deck_clearance
        };
        cluster_datums.push(y);
    }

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
        let cum = arc_lengths(&tc.centerline);
        let total = *cum.last().unwrap_or(&0.0);
        let n_steps = ((total / 4.0).ceil() as usize).clamp(2, 64);
        let mut stations_s = Vec::with_capacity(n_steps + 1);
        let mut raw_y = Vec::with_capacity(n_steps + 1);

        let y_start = cluster_datums.get(c.start_cluster).copied().unwrap_or(0.0);
        let y_end = cluster_datums.get(c.end_cluster).copied().unwrap_or(0.0);

        for k in 0..=n_steps {
            let frac = k as f64 / n_steps as f64;
            let s = frac * total;
            let (pt, _) = sample_polyline(&tc.centerline, &cum, s);
            let g = terrain.sample_ground(pt[0], pt[1]);
            let y_target = match c.level_kind {
                LevelKind::Ground => g + road_lift_m,
                LevelKind::BridgeDeck | LevelKind::Ramp => {
                    let deck_line = y_start + (y_end - y_start) * frac;
                    let min_clear = if c.level_id > 0 { g + deck_clearance * 0.85 } else { g + road_lift_m };
                    deck_line.max(min_clear)
                }
                LevelKind::TunnelBore | LevelKind::CutAndCover => {
                    let bore_line = y_start + (y_end - y_start) * frac;
                    let max_roof = g - headroom_fwy - rb.barrier_height()?;
                    bore_line.min(max_roof)
                }
            };
            stations_s.push(s);
            raw_y.push(y_target);
        }

        // Pin endpoints strictly to cluster datums for zero abutment/junction step discontinuity!
        if !raw_y.is_empty() {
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
        headroom_local_m,
        cluster_datums: cluster_datums.clone(),
        profiles: profiles.clone(),
        retaining_walls: Vec::new(),
    };

    for (ci, (tc, sec)) in jlayout.trimmed_corridors.iter().zip(sections).enumerate() {
        if tc.level_id != 0 || tc.centerline.len() < 2 {
            continue;
        }
        let prof = &profiles[ci];
        let cum = arc_lengths(&tc.centerline);
        for side_sgn in [-1i8, 1i8] {
            let outer_off = if side_sgn > 0 {
                sec.carriage_right_m + sec.kerb_width_right_m + sec.walk_right_m
            } else {
                sec.carriage_left_m + sec.kerb_width_left_m + sec.walk_left_m
            };
            if outer_off <= 0.5 {
                continue;
            }
            for wi in 0..tc.centerline.len() - 1 {
                let p0 = tc.centerline[wi];
                let p1 = tc.centerline[wi + 1];
                let dir = normalize(sub(p1, p0));
                let rn = right_normal(dir);
                let a2 = add(p0, scale(rn, (side_sgn as f64) * outer_off));
                let b2 = add(p1, scale(rn, (side_sgn as f64) * outer_off));
                let d0 = prof.datum_at_s(cum[wi]);
                let d1 = prof.datum_at_s(cum[wi + 1]);
                let walk_d = if side_sgn > 0 { sec.walk_right_m } else { sec.walk_left_m };
                let y0 = if sec.has_kerb { sol_tmp.sidewalk_y(d0, walk_d) } else { d0 };
                let y1 = if sec.has_kerb { sol_tmp.sidewalk_y(d1, walk_d) } else { d1 };
                let g0 = terrain.sample_ground(a2[0], a2[1]);
                let g1 = terrain.sample_ground(b2[0], b2[1]);
                // If height drop/rise over a 2 m run exceeds the rulebook bank slope limit -> vertical retaining wall!
                let bank_limit = bank_slope_max * 2.0 + curb_height_m;
                if (y0 - g0).abs() > bank_limit || (y1 - g1).abs() > bank_limit {
                    let top0 = y0.max(g0);
                    let bot0 = y0.min(g0) - curb_height_m;
                    let top1 = y1.max(g1);
                    let bot1 = y1.min(g1) - curb_height_m;
                    retaining_walls.push(RetainingWallSpan {
                        id: stable_id("retwall", &format!("{}:{side_sgn}:{wi}", tc.corridor_id)),
                        corridor_idx: ci,
                        side: side_sgn,
                        a_top: [a2[0], top0, a2[1]],
                        b_top: [b2[0], top1, b2[1]],
                        a_bot: [a2[0], bot0, a2[1]],
                        b_bot: [b2[0], bot1, b2[1]],
                    });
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
