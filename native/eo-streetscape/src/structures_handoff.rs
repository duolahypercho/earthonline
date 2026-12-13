//! `eo-structures` M6 Handoff Contract (coordinated byte-for-byte with `@highways` #13).
//!
//! Exports `CorridorSectionSpec`, `GoreJoinSpec`, and `LowerClearanceZone` so
//! `eo-structures` can consume `eo-streetscape` S2 highway/bridge/tunnel/ramp
//! cross-sections, merge/diverge gores, and lower-deck clearance envelopes directly.

use crate::geom2d::P2;
use crate::heights::ElevationSampler;
use crate::ingest::SourceOneway;
use crate::network::{CleanedNetwork, JunctionKind, LevelKind, LevelSeamKind};
use crate::section::{CorridorSection, StripKind};
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructureRegime {
    Ground,
    Deck,
    Tunnel,
    CutAndCover,
    Below,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructureBarrierKind {
    None,
    ConcreteType60,
    Guardrail,
    Parapet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GoreKind {
    Merge,
    Diverge,
    TollFunnel,
    BridgeTunnelPortal,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectionLane {
    pub lane_id: u64,
    pub lateral_center_m: f64,
    pub width_m: f64,
    pub dir: i8,
    pub role: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectionStation {
    pub s_m: f64,
    pub half_left_m: f64,
    pub half_right_m: f64,
    pub crown_m: f64,
    pub cross_fall: f64,
    pub lanes: Vec<SectionLane>,
    pub shoulder_left_m: f64,
    pub shoulder_right_m: f64,
    pub barrier_left: StructureBarrierKind,
    pub barrier_right: StructureBarrierKind,
    pub walkway_left_m: f64,
    pub walkway_right_m: f64,
    pub min_headroom_m: f64,
    pub max_bank_slope: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorridorSectionSpec {
    pub way_id: String,
    pub corridor_id: u64,
    pub level_id: i8,
    pub regime: StructureRegime,
    pub driving_side_sign: i8,
    pub stations: Vec<SectionStation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoreJoinSpec {
    pub node_id: u64,
    pub level_id: i8,
    pub major_way: String,
    pub minor_way: String,
    pub kind: GoreKind,
    pub gore_nose_xz: P2,
    pub taper_start_s: f64,
    pub taper_end_s: f64,
    pub shared_seam_y: Option<f64>,
    pub abutment_cross_profile: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LowerClearanceZone {
    pub level_id: i8,
    pub polygon_xz: Vec<P2>,
    pub surface_y: f64,
    pub required_headroom_m: f64,
    pub forbid_columns: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StructuresHandoff {
    pub corridors: Vec<CorridorSectionSpec>,
    pub gores: Vec<GoreJoinSpec>,
    pub lower_clearance_zones: Vec<LowerClearanceZone>,
}

/// Export `CorridorSectionSpec` and `GoreJoinSpec` from S1-S2 for `eo-structures`.
pub fn build_structures_handoff(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    rb: &Rulebook,
) -> anyhow::Result<StructuresHandoff> {
    let cross_fall = rb.carriageway_cross_slope()?;
    let headroom_fwy = rb.headroom_freeway()?;
    let headroom_loc = rb.headroom_local()?;
    let max_bank_slope = rb.ramp_running_slope_max()?;
    let side_sign = rb.driving_side().sign_i8();

    let mut handoff = StructuresHandoff::default();
    for (c, sec) in net.corridors.iter().zip(sections) {
        let regime = match c.level_kind {
            LevelKind::Ground => StructureRegime::Ground,
            LevelKind::BridgeDeck | LevelKind::Ramp => StructureRegime::Deck,
            LevelKind::TunnelBore => StructureRegime::Tunnel,
            LevelKind::CutAndCover => StructureRegime::CutAndCover,
        };
        let headroom = if c.is_motorway_or_ramp() { headroom_fwy } else { headroom_loc };
        let barrier = if c.is_motorway_or_ramp() {
            StructureBarrierKind::ConcreteType60
        } else {
            StructureBarrierKind::None
        };
        let len = c.length();
        let sample_ss = if sec.tapers.is_empty() {
            vec![0.0, len]
        } else {
            vec![0.0, len * 0.25, len * 0.5, len * 0.75, len]
        };

        let sh_l: f64 = sec
            .strips
            .iter()
            .filter(|s| s.kind == StripKind::EmergencyShoulder && s.center_u() < 0.0)
            .map(|s| s.width())
            .sum();
        let sh_r: f64 = sec
            .strips
            .iter()
            .filter(|s| s.kind == StripKind::EmergencyShoulder && s.center_u() >= 0.0)
            .map(|s| s.width())
            .sum();

        let lanes: Vec<SectionLane> = sec
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .map(|s| SectionLane {
                lane_id: crate::stable_id("lane", &format!("{}:{}", c.id, s.ordinal)),
                lateral_center_m: s.center_u(),
                width_m: s.width(),
                dir: s.direction,
                role: s.role.map(|r| r as u8).unwrap_or(0),
            })
            .collect();

        let stations = sample_ss
            .into_iter()
            .map(|s_m| {
                let hl = sec.carriageway_half_left_at(s_m);
                let hr = sec.carriageway_half_right_at(s_m);
                let crown_m = cross_fall * hl.max(hr);
                SectionStation {
                    s_m,
                    half_left_m: hl,
                    half_right_m: hr,
                    crown_m,
                    cross_fall,
                    lanes: lanes.clone(),
                    shoulder_left_m: sh_l,
                    shoulder_right_m: sh_r,
                    barrier_left: barrier,
                    barrier_right: barrier,
                    walkway_left_m: sec.walk_left_m,
                    walkway_right_m: sec.walk_right_m,
                    min_headroom_m: headroom,
                    max_bank_slope,
                }
            })
            .collect();

        handoff.corridors.push(CorridorSectionSpec {
            way_id: c.source_way_ids.first().cloned().unwrap_or_default(),
            corridor_id: c.id,
            level_id: c.level_id,
            regime,
            driving_side_sign: side_sign,
            stations,
        });
    }

    let taper_turn_bay = rb.taper_turn_bay_urban()?;
    let mut emitted_gores: HashSet<(u64, String, String)> = HashSet::new();

    // Export GoreJoinSpecs for MergeGore / DivergeGore clusters (selecting mainline as `major_way`
    // and `_link` ramp as `minor_way`) and same-level bridge<->tunnel portal joints.
    for cl in &net.clusters {
        if matches!(cl.kind, JunctionKind::MergeGore | JunctionKind::DivergeGore) && cl.legs.len() >= 2 {
            // Prefer non-`_link` (or widest) leg as `major_way`, and `_link` (or narrowest) as `minor_way`.
            let minor_pos = cl
                .legs
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let la = net.corridors[a.corridor_idx].highway.ends_with("_link");
                    let lb = net.corridors[b.corridor_idx].highway.ends_with("_link");
                    lb.cmp(&la).then_with(|| {
                        sections[a.corridor_idx]
                            .max_carriage_half()
                            .total_cmp(&sections[b.corridor_idx].max_carriage_half())
                    })
                })
                .map(|(i, _)| i)
                .unwrap_or(1);
            let major_pos = cl
                .legs
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != minor_pos)
                .max_by(|(_, a), (_, b)| {
                    sections[a.corridor_idx]
                        .max_carriage_half()
                        .total_cmp(&sections[b.corridor_idx].max_carriage_half())
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let major = &net.corridors[cl.legs[major_pos].corridor_idx];
            let minor = &net.corridors[cl.legs[minor_pos].corridor_idx];
            let half = sections[cl.legs[major_pos].corridor_idx].max_carriage_half();
            let crown = cross_fall * half;
            let major_way = major.source_way_ids.first().cloned().unwrap_or_default();
            let minor_way = minor.source_way_ids.first().cloned().unwrap_or_default();
            if emitted_gores.insert((cl.id, major_way.clone(), minor_way.clone())) {
                handoff.gores.push(GoreJoinSpec {
                    node_id: cl.id,
                    level_id: cl.level_id,
                    major_way,
                    minor_way,
                    kind: if cl.kind == JunctionKind::MergeGore {
                        GoreKind::Merge
                    } else {
                        GoreKind::Diverge
                    },
                    gore_nose_xz: cl.center,
                    taper_start_s: 0.0,
                    taper_end_s: taper_turn_bay,
                    shared_seam_y: None,
                    abutment_cross_profile: vec![[-half, 0.0], [0.0, crown], [half, 0.0]],
                });
            }
        } else if cl.legs.len() == 2 {
            let a = &net.corridors[cl.legs[0].corridor_idx];
            let b = &net.corridors[cl.legs[1].corridor_idx];
            let is_portal = (a.level_kind == LevelKind::TunnelBore) != (b.level_kind == LevelKind::TunnelBore);
            if is_portal {
                let half = sections[cl.legs[0].corridor_idx]
                    .max_carriage_half()
                    .max(sections[cl.legs[1].corridor_idx].max_carriage_half());
                let crown = cross_fall * half;
                let major_way = a.source_way_ids.first().cloned().unwrap_or_default();
                let minor_way = b.source_way_ids.first().cloned().unwrap_or_default();
                if emitted_gores.insert((cl.id, major_way.clone(), minor_way.clone())) {
                    handoff.gores.push(GoreJoinSpec {
                        node_id: cl.id,
                        level_id: cl.level_id,
                        major_way,
                        minor_way,
                        kind: GoreKind::BridgeTunnelPortal,
                        gore_nose_xz: cl.center,
                        taper_start_s: 0.0,
                        taper_end_s: 0.0,
                        shared_seam_y: None,
                        abutment_cross_profile: vec![[-half, 0.0], [0.0, crown], [half, 0.0]],
                    });
                }
            }
        }
    }

    // Export authoritative cross-level `LevelSeam` transitions (`RampTouchdown`, `BridgeAbutment`,
    // `TunnelPortal`) directly from `net.level_seams` so `eo-structures` receives every
    // grade-separated touchdown, abutment, and portal before `build_joined` solves!
    for seam in &net.level_seams {
        let Some(anchor_cl) = net.clusters.get(seam.cluster_idx) else {
            continue;
        };
        let Some(upper) = net.corridors.get(seam.upper_corridor_idx) else {
            continue;
        };
        let Some(lower) = net.corridors.get(seam.lower_corridor_idx) else {
            continue;
        };
        let half = sections
            .get(seam.upper_corridor_idx)
            .map(|s| s.max_carriage_half())
            .unwrap_or(0.0)
            .max(
                sections
                    .get(seam.lower_corridor_idx)
                    .map(|s| s.max_carriage_half())
                    .unwrap_or(0.0),
            );
        let crown = cross_fall * half;
        let kind = match seam.kind {
            LevelSeamKind::TunnelPortal | LevelSeamKind::BridgeAbutment => {
                GoreKind::BridgeTunnelPortal
            }
            LevelSeamKind::RampTouchdown => {
                // Classify ramp touchdown direction relative to the seam (`Merge` if traffic
                // flows from ramp into the seam, `Diverge` if leaving the seam into the ramp).
                let (ramp_c, ramp_at_start) = if upper.level_id.abs() > lower.level_id.abs() {
                    (upper, seam.upper_at_start)
                } else {
                    (lower, seam.lower_at_start)
                };
                match (ramp_c.oneway, ramp_at_start) {
                    (SourceOneway::Forward, false) | (SourceOneway::Reverse, true) => {
                        GoreKind::Merge
                    }
                    (SourceOneway::Forward, true) | (SourceOneway::Reverse, false) => {
                        GoreKind::Diverge
                    }
                    (SourceOneway::Both, _) => GoreKind::BridgeTunnelPortal,
                }
            }
        };
        let (major_c, minor_c) = if seam.upper_level.abs() > seam.lower_level.abs() {
            (lower, upper)
        } else {
            (upper, lower)
        };
        let major_way = major_c.source_way_ids.first().cloned().unwrap_or_default();
        let minor_way = minor_c.source_way_ids.first().cloned().unwrap_or_default();
        if emitted_gores.insert((anchor_cl.id, major_way.clone(), minor_way.clone())) {
            handoff.gores.push(GoreJoinSpec {
                node_id: anchor_cl.id,
                level_id: seam.lower_level,
                major_way,
                minor_way,
                kind,
                gore_nose_xz: seam.pos,
                taper_start_s: 0.0,
                taper_end_s: if kind == GoreKind::BridgeTunnelPortal {
                    0.0
                } else {
                    taper_turn_bay
                },
                shared_seam_y: None,
                abutment_cross_profile: vec![[-half, 0.0], [0.0, crown], [half, 0.0]],
            });
        }
    }

    Ok(handoff)
}

/// Pre-populate `GoreJoinSpec::shared_seam_y` directly from terrain + rulebook during Phase I
/// `CityStreetTopology` construction (before `eo-structures::build_joined` or S8 runs).
pub fn populate_handoff_seam_heights(
    handoff: &mut StructuresHandoff,
    net: &CleanedNetwork,
    terrain: &dyn ElevationSampler,
    rb: &Rulebook,
) -> anyhow::Result<()> {
    let curb_h = rb.curb_height()?;
    let gutter_depth = rb.gutter_width()? * rb.gutter_cross_slope()?;
    let road_lift_m = curb_h * 3.0 + gutter_depth;
    let deck_clearance = rb.headroom_freeway()? + rb.barrier_height()?;

    // Precompute welded cluster datums matching S8's `LevelSeam` propagation.
    let mut datums: Vec<f64> = net
        .clusters
        .iter()
        .map(|cl| {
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
    let mut order: Vec<usize> = (0..net.level_seams.len()).collect();
    order.sort_by_key(|&si| {
        let s = &net.level_seams[si];
        let anchor_lvl = net
            .clusters
            .get(s.cluster_idx)
            .map(|c| c.level_id.abs())
            .unwrap_or(0);
        (anchor_lvl, s.id)
    });
    for si in order {
        let s = &net.level_seams[si];
        if s.cluster_idx < datums.len() {
            let y = datums[s.cluster_idx];
            if s.upper_cluster_idx < datums.len() {
                datums[s.upper_cluster_idx] = y;
            }
            if s.lower_cluster_idx < datums.len() {
                datums[s.lower_cluster_idx] = y;
            }
        }
    }

    let id_to_y: std::collections::HashMap<u64, f64> = net
        .clusters
        .iter()
        .enumerate()
        .map(|(i, cl)| (cl.id, datums[i]))
        .collect();

    for gore in &mut handoff.gores {
        if let Some(&y) = id_to_y.get(&gore.node_id) {
            gore.shared_seam_y = Some(y);
        }
    }
    Ok(())
}

/// Build an authoritative `StructuresHandoff` directly from a Phase I [`crate::CityStreetTopology`].
pub fn build_structures_handoff_from_topology(
    topo: &crate::CityStreetTopology,
    rb: &Rulebook,
    terrain: Option<&dyn ElevationSampler>,
) -> anyhow::Result<StructuresHandoff> {
    let mut handoff = build_structures_handoff(&topo.network, &topo.sections, rb)?;
    if let Some(t) = terrain {
        populate_handoff_seam_heights(&mut handoff, &topo.network, t, rb)?;
    }
    Ok(handoff)
}
