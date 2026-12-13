//! `eo-streetscape`: Worldwide fundamental street, sidewalk, junction,
//! parking, and creator-bound traffic/signal layout engine.
//!
//! Pipeline stages (each pure, deterministic, zero region-specific Rust branches):
//! - S0 (`ingest`): Global tile-local f64 frame & source records with provenance.
//! - S1 (`network`): Divided-road merging, tight node clustering, parallel footway folding, levels & stable IDs.
//! - S2 (`section`): Parametric strip cross-sections & ruled tapers strictly from `Rulebook`.
//! - S3 (`junction`): Overlap-free single-polygon junctions (3-12+ legs, roundabouts, gores, curb ramps).
//! - S4 (`blocks`): Enclosed DCEL city blocks & continuous unbroken block-perimeter sidewalks.
//! - S5-S6 (`access`): Driveways, surface parking lots, roadside zones & trees (consumed by `eo-props`).
//! - S7 (`contract`): Bound `StreetContract` (`TrafficGraph`, `ParkingMap`, `PedestrianGraph`, `IntersectionSignalPlan`).
//! - S8 (`heights`): Unified 3D elevation solve, grade limits, hill junctions, retaining walls.
//! - S9 (`mesh`): Welded 128 m tile meshes + 32-byte `VertexSemantics` (consumed by `eo-street` & `eo-render`).

pub mod access;
pub mod blocks;
pub mod contract;
pub mod cook;
pub mod geom2d;
pub mod hardset;
pub mod heights;
pub mod ingest;
pub mod junction;
pub mod mesh;
pub mod network;
pub mod paving_material;
pub mod report;
pub mod section;
pub mod stairway;
pub mod structures_handoff;
pub mod switchback;
pub mod validate;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};

/// Deterministic 64-bit FNV-1a stable ID derived from source way/node IDs.
pub fn stable_id(namespace: &str, key: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in namespace
        .as_bytes()
        .iter()
        .chain(std::iter::once(&b':'))
        .chain(key.as_bytes())
    {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Canonical per-vertex surface kind byte (coordinated with `eo-render` `--streetscape-look`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SurfaceKind {
    #[default]
    Asphalt = 0,
    Gutter = 1,
    JunctionPad = 2,
    CurbFace = 3,
    CurbTop = 4,
    Sidewalk = 5,
    CurbRamp = 6,
    Marking = 7,
    Verge = 8,
    Grass = 9,
    DrivewayApron = 10,
    ParkingLot = 11,
    RetainingWall = 12,
    Plaza = 13,
    BikeLane = 14,
    Median = 15,
    Handrail = 16,
}

/// Semantic vertex flag bits (coordinated with `eo-render` #15).
pub mod sem_flags {
    pub const RED_CURB: u32 = 1 << 0;
    pub const CROSSWALK: u32 = 1 << 1;
    pub const JUNCTION: u32 = 1 << 2;
    pub const TACTILE_DOME: u32 = 1 << 3;
    pub const LOW_SPOT: u32 = 1 << 4;
    pub const TAPER: u32 = 1 << 5;
    pub const BUS_STOP: u32 = 1 << 6;
    pub const NO_PARK_ZONE: u32 = 1 << 7;
    pub const ELEVATED: u32 = 1 << 8;
    pub const UNDERGROUND: u32 = 1 << 9;
    /// Horizontal stair tread step (step-local `u_across` in `wheel_path_coord`, `d_nosing` in `stop_line_dist_m`).
    pub const STAIR_TREAD: u32 = 1 << 10;
    /// Vertical stair riser face (step-local `u_across` in `wheel_path_coord`, `h_riser` in `stop_line_dist_m`).
    pub const STAIR_RISER: u32 = 1 << 11;
    /// Level pedestrian stairway landing (`u_across` in `wheel_path_coord`).
    pub const STAIR_LANDING: u32 = 1 << 12;
}

/// Exact 32-byte GPU-ready per-vertex layout semantics (zero padding, `std430`-aligned,
/// coordinated byte-for-byte with `eo-render` `StreetVertexSemantics`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VertexSemantics {
    pub surface_kind: u8,
    pub material_id: u8,
    pub lane_id: u16,
    /// `[longitudinal_m, lateral_m]` in real metres along and across strip/block perimeter.
    pub uv: [f32; 2],
    /// Signed normalized offset within lane (`-1.0..=1.0`, wheel paths at `±0.52`; `-2.0` off-lane).
    pub wheel_path_coord: f32,
    /// Metres upstream of stop/yield bar (`>= 0.0`), or `-1.0` when not applicable.
    pub stop_line_dist_m: f32,
    /// Metres to nearest gutter/kerb flowline (`>= 0.0`), or `-1.0` when not applicable.
    pub gutter_dist_m: f32,
    pub wear_seed: u32,
    pub flags: u32,
}

impl Default for VertexSemantics {
    fn default() -> Self {
        Self {
            surface_kind: SurfaceKind::Asphalt as u8,
            material_id: 0,
            lane_id: 0,
            uv: [0.0, 0.0],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: 0,
            flags: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<VertexSemantics>() == 32);

/// Build options for [`StreetscapeWorld::build_with_build_options`].
#[derive(Clone, Debug, Default)]
pub struct StreetscapeBuildOptions<'a> {
    pub paving_overlay: Option<&'a paving_material::PavingOverlay>,
    pub real_paving: bool,
    /// Use curb-face survey widths, distinct per-side block offsets and precise
    /// fitting of ordinary curb-to-curb sections. Legacy dimensions when off.
    pub surveyed_frontages: bool,
    /// Opt-in universal Z-style serpentine switchback roadway, curved retaining walls,
    /// concentric curb rim, and watertight teardrop terraces (`--switchback-streets`).
    /// Defaults to `false` so existing output is 100% preserved when off.
    pub switchback_streets: bool,
}

/// Immutable solved streetscape world produced by running stages S0–S9 end-to-end.
#[derive(Clone, Debug)]
pub struct StreetscapeWorld {
    pub name: String,
    pub rulebook_id: String,
    pub coverage: report::CoverageSummary,
    pub network: network::CleanedNetwork,
    pub sections: Vec<section::CorridorSection>,
    pub junctions: junction::JunctionLayout,
    pub blocks: blocks::BlockLayout,
    pub access: access::AccessAndRoadsideLayout,
    pub contract: contract::StreetContract,
    pub heights: heights::HeightSolution,
    pub handoff: structures_handoff::StructuresHandoff,
    pub paving_plan: Option<paving_material::ResolvedPavingPlan>,
    pub switchbacks: switchback::SwitchbackLayout,
    pub meshes: mesh::MeshWorld,
}

impl StreetscapeWorld {
    /// Run the full worldwide S0–S9 pipeline using a bundled rulebook matching `source.rulebook_id`.
    pub fn build(
        source: &ingest::SourceNetwork,
        terrain: &dyn heights::ElevationSampler,
    ) -> Result<Self> {
        let rb = Rulebook::bundled(&source.rulebook_id)?;
        Self::build_with_rulebook(source, &rb, terrain)
    }

    /// Run the full worldwide S0–S9 pipeline with an explicit `Rulebook`.
    pub fn build_with_rulebook(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
    ) -> Result<Self> {
        Self::build_with_options(source, rb, terrain, None, false)
    }

    /// Run the full worldwide S0–S9 pipeline with an explicit `Rulebook` and optional
    /// 3-tier `--real-paving` material resolution (Tier 1 OSM tags -> Tier 2 optional
    /// `PavingOverlay` -> Tier 3 `Rulebook` palette + per-block slab variation).
    pub fn build_with_options(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        paving_overlay: Option<&paving_material::PavingOverlay>,
        real_paving: bool,
    ) -> Result<Self> {
        Self::build_with_build_options(
            source,
            rb,
            terrain,
            StreetscapeBuildOptions {
                paving_overlay,
                real_paving,
                switchback_streets: false,
                surveyed_frontages: false,
            },
        )
    }

    /// Run the full worldwide S0–S9 pipeline with explicit [`StreetscapeBuildOptions`]
    /// (including `--real-paving` and opt-in `--switchback-streets`).
    pub fn build_with_build_options(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        opts: StreetscapeBuildOptions<'_>,
    ) -> Result<Self> {
        let coverage = source.coverage_summary();
        let (patched_src_owned, switchback_way_ids) = if opts.switchback_streets {
            switchback::prepare_switchback_source(source, terrain, rb)?
        } else {
            (None, std::collections::HashSet::new())
        };
        let active_src = patched_src_owned.as_ref().unwrap_or(source);

        let mut network = network::clean_network_with_frontages(
            active_src, rb, &switchback_way_ids, opts.surveyed_frontages,
        )?;
        let mut sections = section::build_sections_with_frontages(&network, rb, opts.surveyed_frontages)?;
        let junctions = junction::build_junctions_and_shed(&mut network, &mut sections, rb)?;
        let blocks = blocks::build_blocks_with_frontages(
            &network, &sections, &junctions, rb, opts.surveyed_frontages,
        )?;
        let mut access = access::build_access_and_roadside(active_src, &network, &sections, &junctions, &blocks, rb)?;
        let mut contract = contract::build_street_contract(active_src, &network, &sections, &junctions, &blocks, &access, rb)?;
        let mut handoff = structures_handoff::build_structures_handoff(&network, &sections, rb)?;
        let heights = heights::solve_heights(&network, &sections, &junctions, &blocks, &access, terrain, rb)?;
        heights::apply_heights_to_contract(&network, &sections, &junctions, &heights, &mut contract, &mut handoff);
        let has_switchback_or_stairs = opts.switchback_streets
            && (!switchback_way_ids.is_empty()
                || network.corridors.iter().any(|c| c.stairway && c.level_id == 0));
        let mut switchbacks = if has_switchback_or_stairs {
            let mut layout = if !switchback_way_ids.is_empty() {
                switchback::build_switchback_layout(
                    &network,
                    &sections,
                    &junctions,
                    &heights,
                    active_src,
                    terrain,
                    rb,
                )?
            } else {
                switchback::SwitchbackLayout::default()
            };
            layout.stairways = stairway::build_stairways(
                &layout,
                &network,
                &sections,
                &junctions,
                &heights,
                terrain,
                rb,
            )?;
            layout
        } else {
            switchback::SwitchbackLayout::default()
        };
        let paving_plan = if opts.real_paving {
            let mut plan = paving_material::resolve_network_paving(&network, &junctions, opts.paving_overlay, rb)?;
            if !switchbacks.is_empty() {
                paving_material::apply_switchback_grade_paving(&mut plan, &switchbacks);
            }
            Some(plan)
        } else {
            None
        };
        if !switchbacks.corridors.is_empty() {
            switchback::populate_switchback_plantings(
                &mut switchbacks,
                &network,
                paving_plan.as_ref(),
                &heights,
                terrain,
                rb,
            )?;
            access::append_switchback_roadside_zones(&mut access, &switchbacks);
        }
        let meshes = mesh::build_meshes_lod_full(
            &network,
            &sections,
            &junctions,
            &blocks,
            &access,
            &contract,
            &heights,
            terrain,
            &mut handoff,
            mesh::StreetscapeLod::Near,
            paving_plan.as_ref(),
            &switchbacks,
        );

        Ok(Self {
            name: source.name.clone(),
            rulebook_id: rb.id().to_string(),
            coverage,
            network,
            sections,
            junctions,
            blocks,
            access,
            contract,
            heights,
            handoff,
            paving_plan,
            switchbacks,
            meshes,
        })
    }

    /// Build tile-clipped meshes at an alternate LOD (`Far` or `Coarse`) from this already-solved
    /// world without re-running S1–S8.
    pub fn build_lod_meshes(
        &self,
        terrain: &dyn heights::ElevationSampler,
        lod: mesh::StreetscapeLod,
    ) -> mesh::MeshWorld {
        let mut dummy_handoff = structures_handoff::StructuresHandoff::default();
        mesh::build_meshes_lod_full(
            &self.network,
            &self.sections,
            &self.junctions,
            &self.blocks,
            &self.access,
            &self.contract,
            &self.heights,
            terrain,
            &mut dummy_handoff,
            lod,
            self.paving_plan.as_ref(),
            &self.switchbacks,
        )
    }

    /// Convert this solved world into an offline SVG/HTML `ReportScene` with validation defects!
    pub fn to_report_scene(&self, id: &str, title: &str, description: &str) -> report::ReportScene {
        let val = validate::validate_world(self);
        let mut polygons = Vec::new();
        let mut polylines = Vec::new();
        let mut markers = Vec::new();

        for b in &self.blocks.blocks {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Sidewalk,
                label: format!("Block {} ({:.0} m²)", b.id, b.area_m2),
                points: b.kerb_loop.clone(),
            });
            if let Some(ref inner) = b.sidewalk_inner_loop {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::Frontage,
                    label: format!("Block {} interior", b.id),
                    points: inner.clone(),
                });
            }
        }
        for ext in &self.blocks.exterior_strips {
            polygons.push(report::ReportPolygon {
                layer: if ext.kind == section::StripKind::Verge {
                    report::ReportLayerKind::GrassVerge
                } else {
                    report::ReportLayerKind::Sidewalk
                },
                label: format!("Exterior {:?} {}", ext.kind, ext.id),
                points: ext.polygon.clone(),
            });
        }
        for tc in &self.junctions.trimmed_corridors {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Carriageway,
                label: format!("Corridor {} (L{})", tc.corridor_id, tc.level_id),
                points: tc.carriageway_polygon.clone(),
            });
        }
        for j in &self.junctions.junctions {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::JunctionPolygon,
                label: format!("Junction {} ({:?}, {} legs)", j.cluster_id, j.kind, j.leg_mouths.len()),
                points: j.polygon.clone(),
            });
            for r in &j.curb_ramps {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::CurbRamp,
                    label: format!("Curb ramp {}", r.id),
                    points: r.polygon.clone(),
                });
            }
        }
        for d in &self.access.driveways {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Driveway,
                label: format!("Driveway {}", d.source_id),
                points: d.apron_polygon.clone(),
            });
        }
        for lot in &self.access.parking_lots {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::ParkingLot,
                label: format!("Lot {} ({} stalls)", lot.source_id, lot.stalls.len()),
                points: lot.polygon.clone(),
            });
        }
        for mask in &self.contract.parking_map.no_park_masks {
            if matches!(
                mask.reason,
                contract::NoParkReason::RedCurbDaylighting
                    | contract::NoParkReason::HydrantClearance
                    | contract::NoParkReason::DrivewayApron
                    | contract::NoParkReason::BusZone
            ) {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::NoParkMask,
                    label: format!("NoPark: {:?}", mask.reason),
                    points: mask.polygon_2d.clone(),
                });
            }
        }
        for bay in &self.contract.parking_map.bays {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::ParkingBay,
                label: format!("Legal {:?} {}", bay.kind, bay.id),
                points: bay.polygon_2d.clone(),
            });
        }
        for cw in &self.contract.pedestrian_graph.crosswalks {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Crosswalk,
                label: format!("Crosswalk {:.1}m", cw.length_m),
                points: cw.polygon_2d.clone(),
            });
        }
        for lane in &self.contract.traffic_graph.lanes {
            let color = match lane.kind {
                section::StripKind::BikeOnly => "#34d399",
                section::StripKind::BusOnly => "#f87171",
                section::StripKind::TurnOnly => "#fbbf24",
                _ => "#93c5fd",
            };
            polylines.push(report::ReportPolyline {
                color: color.into(),
                width_m: 0.22,
                dashed: false,
                arrow: true,
                label: format!("Lane {} ({:?})", lane.id, lane.role),
                points: lane.centerline_3d.iter().map(|p| [p[0], p[2]]).collect(),
            });
        }
        for tree in &self.access.trees {
            markers.push(report::ReportMarker {
                pos: tree.pos,
                radius_m: 1.0,
                color: "#22c55e".into(),
                label: format!("Tree {:?} {}", tree.provenance, tree.id),
            });
        }

        let total_errors = val.total_errors();
        let tri_count: usize = self.meshes.tiles.values().map(|t| t.triangles()).sum();
        report::ReportScene {
            id: id.to_string(),
            title: title.to_string(),
            rulebook_id: self.rulebook_id.clone(),
            driving_side: format!("{:?}", self.contract.driving_side),
            description: description.to_string(),
            polygons,
            polylines,
            markers,
            defects: val.defects,
            coverage: self.coverage.clone(),
            metrics: vec![
                ("corridors".into(), self.network.corridors.len().to_string()),
                ("junctions".into(), self.junctions.junctions.len().to_string()),
                ("blocks".into(), self.blocks.blocks.len().to_string()),
                ("lanes".into(), self.contract.traffic_graph.lanes.len().to_string()),
                ("parking_bays".into(), self.contract.parking_map.bays.len().to_string()),
                ("signal_plans".into(), self.contract.signal_plans.len().to_string()),
                ("triangles".into(), tri_count.to_string()),
                ("errors".into(), total_errors.to_string()),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardset::WORLD_HARD_SET;
    use crate::heights::{AnalyticHillElevation, FlatElevation};
    use crate::ingest::build_world_hardset_network;
    use crate::validate::validate_world;

    #[test]
    fn vertex_semantics_is_exact_32_bytes_and_stable_id_is_deterministic() {
        assert_eq!(std::mem::size_of::<VertexSemantics>(), 32);
        assert_eq!(std::mem::align_of::<VertexSemantics>(), 4);
        let a = stable_id("corridor", "way:23848405");
        let b = stable_id("corridor", "way:23848405");
        let c = stable_id("corridor", "way:23848406");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn all_12_worldwide_hardset_topologies_pass_zero_error_validation_and_determinism() {
        for case in WORLD_HARD_SET {
            let src = build_world_hardset_network(case.id).unwrap();
            let hill = AnalyticHillElevation {
                base_y: 10.0,
                ridge_x: 10.0,
                ridge_height: 16.0,
                ridge_half_width: 45.0,
                cross_slope_z: 0.14,
            };
            let world1 = if case.id == "bridge-hill-ground-tunnel-corridor" {
                StreetscapeWorld::build(&src, &hill).unwrap()
            } else {
                StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
            };
            let world2 = if case.id == "bridge-hill-ground-tunnel-corridor" {
                StreetscapeWorld::build(&src, &hill).unwrap()
            } else {
                StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
            };
            let rep = validate_world(&world1);
            assert!(
                rep.is_zero_error(),
                "{} failed validation: {:?} (defects: {:?})",
                case.id,
                rep,
                rep.defects
            );
            // 100% deterministic rebuild check!
            assert_eq!(world1.network.corridors.len(), world2.network.corridors.len(), "{}", case.id);
            assert_eq!(world1.contract.traffic_graph.lanes.len(), world2.contract.traffic_graph.lanes.len(), "{}", case.id);
            assert_eq!(world1.contract.parking_map.bays.len(), world2.contract.parking_map.bays.len(), "{}", case.id);
            let tris1: usize = world1.meshes.tiles.values().map(|t| t.triangles()).sum();
            let tris2: usize = world2.meshes.tiles.values().map(|t| t.triangles()).sum();
            assert_eq!(tris1, tris2, "{}: non-deterministic triangle count", case.id);
            assert!(tris1 > 0, "{}: emitted empty mesh", case.id);
        }
    }

    #[test]
    fn same_sf_network_builds_cleanly_under_sf_tokyo_and_amsterdam_rulebooks_with_zero_errors() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        let site = &hardset::SF_HARD_SET[0]; // real SF Market & Van Ness corridor
        let mut src = ingest::SourceNetwork::from_sf_sim_source(
            "sf-multi-region-test",
            &sim,
            None,
            Some((site.game_xz(), site.radius_m)),
        );
        for rb_id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam"] {
            src.rulebook_id = rb_id.to_string();
            let w = StreetscapeWorld::build(&src, &sampler).unwrap();
            let rep = validate_world(&w);
            assert!(
                rep.is_zero_error(),
                "real SF network under rulebook {rb_id} had errors: {rep:?} (defects: {:?})",
                rep.defects
            );
        }
    }

    #[test]
    fn all_real_sf_hardset_sites_pass_zero_error_validation() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        let mut checked = 0usize;
        for site in hardset::SF_HARD_SET {
            let src = ingest::SourceNetwork::from_sf_sim_source(
                site.id,
                &sim,
                None,
                Some((site.game_xz(), site.radius_m)),
            );
            assert!(!src.ways.is_empty(), "SF site {} had 0 roads", site.id);
            let w = StreetscapeWorld::build(&src, &sampler).unwrap();
            let rep = validate_world(&w);
            assert!(
                rep.is_zero_error(),
                "SF Hard Set site {} failed validation: {:?} (defects: {:?})",
                site.id,
                rep,
                rep.defects
            );
            checked += 1;
        }
        assert_eq!(checked, hardset::SF_HARD_SET.len());
    }

    #[test]
    fn sf_citywide_distributed_tiles_pass_zero_error_validation() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        // Sample a citywide grid spanning downtown, Mission, Castro, Sunset, Richmond,
        // Marina, Pacific Heights, Potrero, Bernal, Bayview, Embarcadero, and Excelsior!
        let mut tiles_checked = 0usize;
        let mut total_corridors = 0usize;
        let mut total_junctions = 0usize;
        let mut total_bays = 0usize;
        for gz in (-3500..=6500).step_by(2000) {
            for gx in (-6500..=3500).step_by(2000) {
                let center = [gx as f64, gz as f64];
                let src = ingest::SourceNetwork::from_sf_sim_source(
                    &format!("sf-grid-{gx}-{gz}"),
                    &sim,
                    None,
                    Some((center, 96.0)),
                );
                if src.ways.is_empty() {
                    continue;
                }
                let w = StreetscapeWorld::build(&src, &sampler).unwrap();
                let rep = validate_world(&w);
                assert!(
                    rep.is_zero_error(),
                    "SF citywide sample ({gx}, {gz}) failed validation: {:?} (defects: {:?})",
                    rep,
                    rep.defects
                );
                tiles_checked += 1;
                total_corridors += w.network.corridors.len();
                total_junctions += w.junctions.junctions.len();
                total_bays += w.contract.parking_map.bays.len();
            }
        }
        assert!(tiles_checked >= 20, "expected >= 20 populated SF citywide tiles, got {tiles_checked}");
        assert!(total_corridors > 200);
        assert!(total_junctions > 50);
        assert!(total_bays > 50);
    }
}
