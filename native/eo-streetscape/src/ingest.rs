//! S0 Ingest: global tile-local f64 frame, unified worldwide source records,
//! coverage provenance tracking, and synthetic/real extract loaders.
//!
//! Zero region-specific Rust branches: every region supplies its own `GlobalFrame`,
//! `rulebook_id`, and map/survey records.

use crate::geom2d::P2;
use crate::report::CoverageSummary;
use anyhow::{Result, bail};
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Local tangent-plane projection centered at any `(center_lat, center_lon)` on Earth.
/// Coordinates are `(x east, z south)` in f64 metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlobalFrame {
    pub center_lat: f64,
    pub center_lon: f64,
    pub m_per_deg_lat: f64,
    pub m_per_deg_lon: f64,
    pub scale: f64,
}

impl GlobalFrame {
    pub fn at_lat_lon(center_lat: f64, center_lon: f64, scale: f64) -> Self {
        let m_per_deg_lat = 110_574.0 * scale;
        let m_per_deg_lon = 111_320.0 * center_lat.to_radians().cos() * scale;
        Self { center_lat, center_lon, m_per_deg_lat, m_per_deg_lon, scale }
    }

    pub fn project(&self, lat: f64, lon: f64) -> P2 {
        let x = (lon - self.center_lon) * self.m_per_deg_lon;
        let z = -(lat - self.center_lat) * self.m_per_deg_lat;
        [x, z]
    }

    pub fn unproject(&self, xz: P2) -> (f64, f64) {
        let lat = self.center_lat - xz[1] / self.m_per_deg_lat;
        let lon = self.center_lon + xz[0] / self.m_per_deg_lon;
        (lat, lon)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProvenanceKind {
    Survey,
    OsmTag,
    Rulebook,
    Override,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SourceOneway {
    Both,
    Forward,
    Reverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LaneRoleHint {
    ThroughOnly,
    LeftTurnOnly,
    RightTurnOnly,
    ThroughLeft,
    ThroughRight,
    AllMovements,
    BusOnly,
    BikeOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParkingSideHint {
    None,
    Parallel,
    Angled45,
    Angled60,
    Perpendicular90,
    LoadingZone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaperHintKind {
    None,
    Split1To2LeftPocket,
    Split1To2RightPocket,
    Drop2To1Zipper,
}

/// Measured street space from the curb face to the traffic side of a cycle
/// track. The total includes the drainage pan and buffer, excluding parking.
/// A positive parking width places a parallel bay beyond the buffer.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct KerbsideTrack {
    pub total_m: f64,
    pub gutter_m: f64,
    pub buffer_m: f64,
    pub parking_m: f64,
}

pub(crate) fn no_tracks(tracks: &[Option<KerbsideTrack>; 2]) -> bool {
    tracks.iter().all(Option::is_none)
}

/// One ingested street/footway/ramp/bridge/tunnel way with provenance tags.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceWay {
    pub id: String,
    pub name: String,
    pub highway: String,
    pub oneway: SourceOneway,
    pub lanes: Option<u32>,
    pub lanes_forward: Option<u32>,
    pub lanes_backward: Option<u32>,
    pub turn_lanes_forward: Vec<LaneRoleHint>,
    pub turn_lanes_backward: Vec<LaneRoleHint>,
    pub width_m: Option<f64>,
    pub median_width_m: Option<f64>,
    /// In surveyed frontage mode both sides measure from the curb face to
    /// the back of the public walk, including the curb top. Normalize input
    /// units and reference lines on import. Zero means absent, None unknown.
    pub sidewalk_left_m: Option<f64>,
    pub sidewalk_right_m: Option<f64>,
    pub kerb_free: bool,
    pub rural_verge_ditch: bool,
    pub bike_left: bool,
    pub bike_right: bool,
    pub bike_separated: bool,
    /// Positive then negative lateral side, relative to vertex order.
    #[serde(default, skip_serializing_if = "no_tracks")]
    pub kerbside_tracks: [Option<KerbsideTrack>; 2],
    pub bus_lane: bool,
    pub parking_left: ParkingSideHint,
    pub parking_right: ParkingSideHint,
    pub maxspeed_mps: Option<f64>,
    pub bridge: bool,
    pub tunnel: bool,
    pub cut_and_cover: bool,
    #[serde(default)]
    pub over_cut: bool,
    pub layer: i8,
    pub roundabout: bool,
    pub stairway: bool,
    pub shared_plaza: bool,
    pub cul_de_sac: bool,
    pub taper_hint: TaperHintKind,
    /// Optional OSM `surface=` tag (e.g. `"asphalt"`, `"cobblestone"`, `"paving_stones"`, `"brick"`, `"gravel"`).
    #[serde(default)]
    pub surface: Option<String>,
    /// Optional OSM `sidewalk:surface=` tag (e.g. `"concrete"`, `"paving_stones"`, `"brick"`).
    #[serde(default)]
    pub sidewalk_surface: Option<String>,
    /// Optional OSM `kerb=` / `kerb:material=` tag (e.g. `"granite"`, `"concrete"`, `"flush"`).
    #[serde(default)]
    pub kerb_material: Option<String>,
    /// Optional OSM `smoothness=` tag (e.g. `"excellent"`, `"good"`, `"intermediate"`, `"bad"`, `"very_bad"`).
    #[serde(default)]
    pub smoothness: Option<String>,
    pub points: Vec<P2>,
    pub provenance: ProvenanceKind,
}

impl SourceWay {
    pub fn simple(id: &str, name: &str, highway: &str, points: Vec<P2>) -> Self {
        Self {
            id: id.to_string(),
            name: name.to_string(),
            highway: highway.to_string(),
            oneway: SourceOneway::Both,
            lanes: None,
            lanes_forward: None,
            lanes_backward: None,
            turn_lanes_forward: Vec::new(),
            turn_lanes_backward: Vec::new(),
            width_m: None,
            median_width_m: None,
            sidewalk_left_m: None,
            sidewalk_right_m: None,
            kerb_free: false,
            rural_verge_ditch: false,
            bike_left: false,
            bike_right: false,
            bike_separated: false,
            kerbside_tracks: [None; 2],
            bus_lane: false,
            parking_left: ParkingSideHint::None,
            parking_right: ParkingSideHint::None,
            maxspeed_mps: None,
            bridge: false,
            tunnel: false,
            cut_and_cover: false,
            over_cut: false,
            layer: 0,
            roundabout: false,
            stairway: highway.eq_ignore_ascii_case("steps"),
            shared_plaza: false,
            cul_de_sac: false,
            taper_hint: TaperHintKind::None,
            surface: None,
            sidewalk_surface: None,
            kerb_material: None,
            smoothness: None,
            points,
            provenance: ProvenanceKind::OsmTag,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LotStallAngle {
    Parallel,
    Deg45,
    Deg60,
    Deg90,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceLot {
    pub id: String,
    pub polygon: Vec<P2>,
    pub stall_angle: LotStallAngle,
    pub entry_point: P2,
    pub aisles: Vec<Vec<P2>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceDriveway {
    pub id: String,
    pub curb_point: P2,
    pub inner_point: P2,
    pub width_m: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BarrierKind {
    Hedge,
    FenceWood,
    FenceChainLink,
    FenceIron,
    GardenWall,
    RetainingWall,
    SoundWall,
    Guardrail,
    BollardRow,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceBarrier {
    pub id: String,
    pub kind: BarrierKind,
    pub points: Vec<P2>,
    pub height_m: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceTree {
    pub id: String,
    pub pos: P2,
    pub provenance: ProvenanceKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceBusStop {
    pub id: String,
    pub pos: P2,
    pub length_m: Option<f64>,
}

/// Hand-authored override keyed by deterministic stable ID, with provenance.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceOverride {
    pub target_id: u64,
    pub author_role: String,
    pub reason: String,
    pub evidence: String,
    pub override_lanes: Option<u32>,
    pub override_corner_radius_m: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceNetwork {
    pub name: String,
    pub rulebook_id: String,
    pub frame: GlobalFrame,
    pub ways: Vec<SourceWay>,
    pub lots: Vec<SourceLot>,
    pub driveways: Vec<SourceDriveway>,
    pub buildings: Vec<Vec<P2>>,
    pub barriers: Vec<SourceBarrier>,
    pub trees: Vec<SourceTree>,
    pub hydrants: Vec<P2>,
    pub signals: Vec<P2>,
    pub crossings: Vec<P2>,
    pub bus_stops: Vec<SourceBusStop>,
    pub overrides: HashMap<u64, SourceOverride>,
}

impl SourceNetwork {
    pub fn empty(name: &str, rulebook_id: &str, frame: GlobalFrame) -> Self {
        Self {
            name: name.to_string(),
            rulebook_id: rulebook_id.to_string(),
            frame,
            ways: Vec::new(),
            lots: Vec::new(),
            driveways: Vec::new(),
            buildings: Vec::new(),
            barriers: Vec::new(),
            trees: Vec::new(),
            hydrants: Vec::new(),
            signals: Vec::new(),
            crossings: Vec::new(),
            bus_stops: Vec::new(),
            overrides: HashMap::new(),
        }
    }

    /// Record baseline provenance counts across ways, trees, and overrides.
    pub fn coverage_summary(&self) -> CoverageSummary {
        let mut cov = CoverageSummary::default();
        for w in &self.ways {
            match w.provenance {
                ProvenanceKind::Survey => cov.survey += 1,
                ProvenanceKind::OsmTag => cov.osm_tag += 1,
                ProvenanceKind::Rulebook => cov.rulebook += 1,
                ProvenanceKind::Override => cov.override_count += 1,
            }
            if w.width_m.is_none() {
                cov.rulebook += 1;
            }
            if w.sidewalk_left_m.is_none() && !w.kerb_free && !w.rural_verge_ditch {
                cov.rulebook += 1;
            }
        }
        for t in &self.trees {
            match t.provenance {
                ProvenanceKind::Survey => cov.survey += 1,
                ProvenanceKind::OsmTag => cov.osm_tag += 1,
                ProvenanceKind::Rulebook => cov.rulebook += 1,
                ProvenanceKind::Override => cov.override_count += 1,
            }
        }
        cov.override_count += self.overrides.len();
        cov
    }

    /// Ingest a spatial window (or full city if `center_radius == None`) from
    /// San Francisco's `eo_data::sim_source::SimSource` and `eo_data::City`.
    pub fn from_sf_sim_source(
        name: &str,
        sim: &eo_data::sim_source::SimSource,
        city: Option<&eo_data::City>,
        center_radius: Option<(P2, f64)>,
    ) -> Self {
        let scale = eo_data::groundscale::scale();
        let frame = GlobalFrame::at_lat_lon(37.778, -122.4194, scale);
        let mut net = Self::empty(name, "us-ca-sf", frame);

        let keep_pt = |p: P2| -> bool {
            match center_radius {
                None => true,
                Some((c, r)) => (p[0] - c[0]).hypot(p[1] - c[1]) <= r,
            }
        };

        for r in &sim.roads {
            if r.points.len() < 2 {
                continue;
            }
            if !r.points.iter().any(|&p| keep_pt(p)) {
                continue;
            }
            let mut w = SourceWay::simple(&r.id, &r.name, &r.highway, r.points.clone());
            w.oneway = match r.oneway {
                eo_data::sim_source::Oneway::Both => SourceOneway::Both,
                eo_data::sim_source::Oneway::Forward => SourceOneway::Forward,
                eo_data::sim_source::Oneway::Reverse => SourceOneway::Reverse,
            };
            w.lanes = r.lanes;
            w.bridge = r.bridge;
            w.tunnel = r.tunnel;
            w.layer = r.layer.clamp(-4, 4) as i8;
            w.stairway = r.highway == "steps";
            if !r.maxspeed.is_empty() {
                let kmh = eo_data::standards::parse_speed_limit_kmh(&r.maxspeed);
                if kmh > 0 {
                    w.maxspeed_mps = Some(kmh as f64 / 3.6);
                }
            }
            if matches!(r.highway.as_str(), "residential" | "tertiary" | "secondary" | "primary") && !r.bridge && !r.tunnel {
                w.parking_left = ParkingSideHint::Parallel;
                w.parking_right = ParkingSideHint::Parallel;
            }
            net.ways.push(w);
        }

        for &sig in &sim.signals {
            if keep_pt(sig) {
                net.signals.push(sig);
            }
        }

        if let Some(city) = city {
            for b in &city.buildings {
                if b.ring.len() < 3 {
                    continue;
                }
                let ring: Vec<P2> = b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
                if ring.iter().any(|&p| keep_pt(p)) {
                    net.buildings.push(ring);
                }
            }
        }

        net
    }
}

/// Build the full synthetic/extract `SourceNetwork` for any of the 12 `WORLD_HARD_SET` cases.
/// All coordinates are metric world-local `[x east, z south]`; all widths come from the
/// case's `Rulebook` at S2 (never hardcoded here).
pub fn build_world_hardset_network(case_id: &str) -> Result<SourceNetwork> {
    let rb = match case_id {
        "tokyo-lht-narrow-alley-expressway"
        | "tokyo-shinjuku-lht-arterial"
        | "london-lht-roundabout" => Rulebook::bundled("jp-tokyo")?,
        "amsterdam-rht-star-bikeway"
        | "paris-rht-8leg-star"
        | "old-town-shared-cobble-plaza" => Rulebook::bundled("nl-amsterdam")?,
        _ => Rulebook::bundled("us-ca-sf")?,
    };
    let (lat, lon) = match rb.id() {
        "jp-tokyo" => (35.6895, 139.6917),
        "nl-amsterdam" => (52.3676, 4.9041),
        _ => (37.7780, -122.4194),
    };
    let mut net = SourceNetwork::empty(case_id, rb.id(), GlobalFrame::at_lat_lon(lat, lon, 1.0));

    match case_id {
        "tokyo-lht-narrow-alley-expressway" => {
            // Kerb-free narrow residential street grid + parallel footway evidence + level-1 elevated expressway.
            let mut alley_ew = SourceWay::simple("jp-alley-1", "Kanda Alley", "living_street", vec![[-60.0, 0.0], [60.0, 0.0]]);
            alley_ew.kerb_free = true;
            alley_ew.lanes = Some(2);
            let mut alley_ns = SourceWay::simple("jp-alley-2", "Kanda Cross", "residential", vec![[0.0, -55.0], [0.0, 55.0]]);
            alley_ns.kerb_free = true;
            alley_ns.lanes = Some(2);
            let mut collector_s = SourceWay::simple("jp-col-s", "Yasukuni-dori", "secondary", vec![[-60.0, 55.0], [60.0, 55.0]]);
            collector_s.lanes = Some(4);
            collector_s.parking_left = ParkingSideHint::Parallel;
            collector_s.parking_right = ParkingSideHint::Parallel;
            // Parallel mapped footway beside Yasukuni-dori (must fold into sidewalk evidence, NOT draw overlapping ribbon).
            let footway_par = SourceWay::simple("jp-fw-par", "", "footway", vec![[-58.0, 62.5], [58.0, 62.5]]);
            // Level-1 elevated Shuto expressway crossing above at z = -15.
            let mut exp = SourceWay::simple("jp-shuto-1", "Shuto Expressway C1", "motorway", vec![[-70.0, -15.0], [70.0, -15.0]]);
            exp.bridge = true;
            exp.layer = 1;
            exp.lanes = Some(4);
            exp.oneway = SourceOneway::Both;
            net.ways.extend([alley_ew, alley_ns, collector_s, footway_par, exp]);
            net.signals.push([0.0, 55.0]);
            net.hydrants.push([18.0, 60.0]);
        }
        "tokyo-shinjuku-lht-arterial" => {
            // 4-leg LHT major arterial with mirrored right-turn-only pockets (median side in LHT).
            let mut w_ew = SourceWay::simple("jp-shinjuku-ew", "Shinjuku-dori", "primary", vec![[-75.0, 0.0], [75.0, 0.0]]);
            w_ew.lanes = Some(4);
            w_ew.taper_hint = TaperHintKind::Split1To2RightPocket;
            w_ew.parking_left = ParkingSideHint::Parallel;
            w_ew.parking_right = ParkingSideHint::Parallel;
            let mut w_ns = SourceWay::simple("jp-meiji-ns", "Meiji-dori", "primary", vec![[0.0, -75.0], [0.0, 75.0]]);
            w_ns.lanes = Some(4);
            w_ns.bus_lane = true;
            // Enclose 4 city blocks with perimeter loop streets.
            let b_n = SourceWay::simple("jp-n", "North St", "residential", vec![[-75.0, -75.0], [75.0, -75.0]]);
            let b_s = SourceWay::simple("jp-s", "South St", "residential", vec![[-75.0, 75.0], [75.0, 75.0]]);
            let b_w = SourceWay::simple("jp-w", "West St", "residential", vec![[-75.0, -75.0], [-75.0, 75.0]]);
            let b_e = SourceWay::simple("jp-e", "East St", "residential", vec![[75.0, -75.0], [75.0, 75.0]]);
            net.ways.extend([w_ew, w_ns, b_n, b_s, b_w, b_e]);
            net.signals.push([0.0, 0.0]);
            net.crossings.extend([[0.0, 0.0]]);
            net.hydrants.push([-32.0, -8.0]);
        }
        "london-lht-roundabout" => {
            // 4 approaches meeting a circular LHT roundabout of radius 18 m.
            let r = 18.0;
            let segs = 16;
            let mut ring_pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let ang = 2.0 * std::f64::consts::PI * (i as f64) / (segs as f64);
                ring_pts.push([r * ang.cos(), r * ang.sin()]);
            }
            let mut rb_way = SourceWay::simple("uk-rb-ring", "Circus Roundabout", "primary", ring_pts);
            rb_way.oneway = SourceOneway::Forward;
            rb_way.roundabout = true;
            rb_way.lanes = Some(2);
            let mut a_e = SourceWay::simple("uk-leg-e", "East Rd", "primary", vec![[r, 0.0], [70.0, 0.0]]);
            a_e.lanes = Some(2);
            let mut a_w = SourceWay::simple("uk-leg-w", "West Rd", "primary", vec![[-r, 0.0], [-70.0, 0.0]]);
            a_w.lanes = Some(2);
            let mut a_n = SourceWay::simple("uk-leg-n", "North Rd", "secondary", vec![[0.0, -r], [0.0, -70.0]]);
            a_n.lanes = Some(2);
            let mut a_s = SourceWay::simple("uk-leg-s", "South Rd", "secondary", vec![[0.0, r], [0.0, 70.0]]);
            a_s.lanes = Some(2);
            net.ways.extend([rb_way, a_e, a_w, a_n, a_s]);
        }
        "amsterdam-rht-star-bikeway" => {
            // 6-leg star junction + CROW separated cycleways + outer ring creating 6 enclosed wedge blocks.
            let r_outer = 75.0;
            for k in 0..6 {
                let ang = k as f64 * std::f64::consts::PI / 3.0;
                let end = [r_outer * ang.cos(), r_outer * ang.sin()];
                let mut leg = SourceWay::simple(
                    &format!("nl-star-leg-{k}"),
                    &format!("Gracht Radial {k}"),
                    if k % 2 == 0 { "secondary" } else { "tertiary" },
                    vec![[0.0, 0.0], end],
                );
                leg.lanes = Some(2);
                leg.bike_left = true;
                leg.bike_right = true;
                leg.bike_separated = true;
                leg.parking_right = ParkingSideHint::Parallel;
                net.ways.push(leg);
            }
            for k in 0..6 {
                let a0 = k as f64 * std::f64::consts::PI / 3.0;
                let a1 = ((k + 1) % 6) as f64 * std::f64::consts::PI / 3.0;
                let p0 = [r_outer * a0.cos(), r_outer * a0.sin()];
                let p1 = [r_outer * a1.cos(), r_outer * a1.sin()];
                let mut ring = SourceWay::simple(&format!("nl-ring-{k}"), "Singel Ring", "residential", vec![p0, p1]);
                ring.lanes = Some(2);
                net.ways.push(ring);
            }
            net.signals.push([0.0, 0.0]);
        }
        "paris-rht-8leg-star" => {
            // 8-leg radial star junction with unequal road classes and enclosed wedge blocks.
            let r_outer = 85.0;
            for k in 0..8 {
                let ang = k as f64 * std::f64::consts::FRAC_PI_4;
                let end = [r_outer * ang.cos(), r_outer * ang.sin()];
                let hw = if k % 2 == 0 { "primary" } else { "secondary" };
                let mut leg = SourceWay::simple(&format!("fr-star-leg-{k}"), &format!("Avenue {k}"), hw, vec![[0.0, 0.0], end]);
                leg.lanes = Some(if k % 2 == 0 { 4 } else { 2 });
                leg.parking_left = ParkingSideHint::Parallel;
                leg.parking_right = ParkingSideHint::Parallel;
                net.ways.push(leg);
            }
            for k in 0..8 {
                let a0 = k as f64 * std::f64::consts::FRAC_PI_4;
                let a1 = ((k + 1) % 8) as f64 * std::f64::consts::FRAC_PI_4;
                let ring = SourceWay::simple(
                    &format!("fr-ring-{k}"),
                    "Rue Circulaire",
                    "residential",
                    vec![[r_outer * a0.cos(), r_outer * a0.sin()], [r_outer * a1.cos(), r_outer * a1.sin()]],
                );
                net.ways.push(ring);
            }
            net.signals.push([0.0, 0.0]);
        }
        "rural-kerb-free-verge-ditch" => {
            let mut hwy = SourceWay::simple(
                "rural-1",
                "County Road 1",
                "secondary",
                vec![[-80.0, 0.0], [-20.0, 5.0], [30.0, -4.0], [80.0, 0.0]],
            );
            hwy.kerb_free = true;
            hwy.rural_verge_ditch = true;
            hwy.lanes = Some(2);
            let mut side = SourceWay::simple("rural-2", "Farm Lane", "unclassified", vec![[0.0, 2.0], [0.0, 65.0]]);
            side.kerb_free = true;
            side.rural_verge_ditch = true;
            side.lanes = Some(2);
            net.ways.extend([hwy, side]);
        }
        "suburban-culdesac-parking-lot" => {
            let mut main = SourceWay::simple("sub-main", "Oak Ave", "tertiary", vec![[-70.0, 0.0], [70.0, 0.0]]);
            main.lanes = Some(2);
            main.parking_left = ParkingSideHint::Parallel;
            main.parking_right = ParkingSideHint::Angled45;
            let mut cul = SourceWay::simple("sub-cul", "Maple Court", "residential", vec![[-10.0, 0.0], [-10.0, -55.0]]);
            cul.lanes = Some(2);
            cul.cul_de_sac = true;
            cul.parking_right = ParkingSideHint::Parallel;
            net.ways.extend([main, cul]);
            net.driveways.push(SourceDriveway {
                id: "drv-1".into(),
                curb_point: [-14.0, -28.0],
                inner_point: [-24.0, -28.0],
                width_m: None,
            });
            net.lots.push(SourceLot {
                id: "lot-commercial-90".into(),
                polygon: vec![[12.0, 12.0], [56.0, 12.0], [56.0, 42.0], [12.0, 42.0]],
                stall_angle: LotStallAngle::Deg90,
                entry_point: [34.0, 12.0],
                aisles: vec![],
            });
            net.lots.push(SourceLot {
                id: "lot-angled-60".into(),
                polygon: vec![[-58.0, 12.0], [-18.0, 12.0], [-18.0, 38.0], [-58.0, 38.0]],
                stall_angle: LotStallAngle::Deg60,
                entry_point: [-38.0, 12.0],
                aisles: vec![],
            });
        }
        "motorway-stack-interchange" => {
            // Level 0 arterial, Level 1 EW motorway (divided), Level 2 NS motorway + merge/diverge ramps.
            let mut ew_n = SourceWay::simple("mw-ew-wb", "Interstate 80 WB", "motorway", vec![[-90.0, -6.0], [90.0, -6.0]]);
            ew_n.oneway = SourceOneway::Reverse;
            ew_n.bridge = true;
            ew_n.layer = 1;
            ew_n.lanes = Some(3);
            let mut ew_s = SourceWay::simple("mw-ew-eb", "Interstate 80 EB", "motorway", vec![[-90.0, 6.0], [90.0, 6.0]]);
            ew_s.oneway = SourceOneway::Forward;
            ew_s.bridge = true;
            ew_s.layer = 1;
            ew_s.lanes = Some(3);
            let mut ns = SourceWay::simple("mw-ns", "US-101 Viaduct", "motorway", vec![[0.0, -90.0], [0.0, 90.0]]);
            ns.bridge = true;
            ns.layer = 2;
            ns.lanes = Some(4);
            let mut ramp_div = SourceWay::simple("mw-ramp-div", "Exit Ramp", "motorway_link", vec![[20.0, 6.0], [55.0, 22.0], [85.0, 45.0]]);
            ramp_div.oneway = SourceOneway::Forward;
            ramp_div.bridge = true;
            ramp_div.layer = 1;
            ramp_div.lanes = Some(1);
            let mut ground = SourceWay::simple("mw-ground", "Surface Blvd", "secondary", vec![[-90.0, 45.0], [90.0, 45.0]]);
            ground.lanes = Some(4);
            net.ways.extend([ew_n, ew_s, ns, ramp_div, ground]);
        }
        "lane-split-1to2-turn-pocket" => {
            let mut main = SourceWay::simple("split-main", "Arterial Ave", "primary", vec![[-80.0, 0.0], [80.0, 0.0]]);
            main.lanes = Some(2);
            main.taper_hint = TaperHintKind::Split1To2LeftPocket;
            main.parking_left = ParkingSideHint::Parallel;
            main.parking_right = ParkingSideHint::Parallel;
            let mut cross = SourceWay::simple("split-cross", "Cross St", "secondary", vec![[0.0, -65.0], [0.0, 65.0]]);
            cross.lanes = Some(2);
            net.ways.extend([main, cross]);
            net.signals.push([0.0, 0.0]);
        }
        "lane-drop-2to1-zipper-merge" => {
            let mut wide = SourceWay::simple("drop-wide", "Merge Blvd", "primary", vec![[-90.0, 0.0], [0.0, 0.0]]);
            wide.lanes = Some(4);
            wide.taper_hint = TaperHintKind::Drop2To1Zipper;
            let mut narrow = SourceWay::simple("drop-narrow", "Merge Blvd", "primary", vec![[0.0, 0.0], [90.0, 0.0]]);
            narrow.lanes = Some(2);
            net.ways.extend([wide, narrow]);
        }
        "bridge-hill-ground-tunnel-corridor" => {
            let mut bridge = SourceWay::simple("vt-bridge", "Bay Approach", "trunk", vec![[-120.0, 0.0], [-40.0, 0.0]]);
            bridge.bridge = true;
            bridge.layer = 1;
            bridge.lanes = Some(4);
            let mut hill = SourceWay::simple("vt-hill", "Hillside Cut", "trunk", vec![[-40.0, 0.0], [20.0, 0.0]]);
            hill.lanes = Some(4);
            let mut ground = SourceWay::simple("vt-ground", "Surface Approach", "trunk", vec![[20.0, 0.0], [60.0, 0.0]]);
            ground.lanes = Some(4);
            let mut tunnel = SourceWay::simple("vt-tunnel", "Island Bore", "trunk", vec![[60.0, 0.0], [140.0, 0.0]]);
            tunnel.tunnel = true;
            tunnel.layer = -1;
            tunnel.lanes = Some(4);
            net.ways.extend([bridge, hill, ground, tunnel]);
        }
        "old-town-shared-cobble-plaza" => {
            let mut p1 = SourceWay::simple("plaza-ew", "Oude Markt", "living_street", vec![[-55.0, 0.0], [55.0, 0.0]]);
            p1.kerb_free = true;
            p1.shared_plaza = true;
            p1.lanes = Some(2);
            let mut p2 = SourceWay::simple("plaza-ns", "Kerkstraat", "living_street", vec![[0.0, -55.0], [0.0, 55.0]]);
            p2.kerb_free = true;
            p2.shared_plaza = true;
            p2.lanes = Some(2);
            net.ways.extend([p1, p2]);
            net.barriers.push(SourceBarrier {
                id: "plaza-bollards".into(),
                kind: BarrierKind::BollardRow,
                points: vec![[-25.0, -8.0], [-10.0, -8.0]],
                height_m: 0.9,
            });
        }
        other => bail!("unknown world hard-set topology id \"{other}\""),
    }

    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardset::WORLD_HARD_SET;

    #[test]
    fn global_frame_round_trips_worldwide() {
        for (lat, lon) in [(37.778, -122.4194), (35.6895, 139.6917), (52.3676, 4.9041)] {
            let f = GlobalFrame::at_lat_lon(lat, lon, 1.0);
            let p = f.project(lat + 0.01, lon - 0.01);
            let (lat2, lon2) = f.unproject(p);
            assert!((lat2 - (lat + 0.01)).abs() < 1e-9);
            assert!((lon2 - (lon - 0.01)).abs() < 1e-9);
        }
    }

    #[test]
    fn all_12_world_hardset_topologies_ingest_cleanly() {
        for case in WORLD_HARD_SET {
            let net = build_world_hardset_network(case.id).unwrap();
            assert!(!net.ways.is_empty(), "{} has no ways", case.id);
            assert_eq!(net.rulebook_id, case.rulebook_id);
        }
    }
}
