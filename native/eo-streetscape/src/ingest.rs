//! S0 Ingest: global tile-local f64 frame, unified worldwide source records,
//! coverage provenance tracking, and synthetic/real extract loaders.
//!
//! Zero region-specific Rust branches: every region supplies its own `GlobalFrame`,
//! `rulebook_id`, and map/survey records.

use crate::geom2d::{
    P2, arc_lengths, dist, polyline_length, project_point_to_polyline, sample_polyline,
};
use crate::report::CoverageSummary;
use anyhow::{Result, bail};
use eo_data::standards::Rulebook;
use eo_data::street_contract::{BikeSeparationKind, RoundaboutKind};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProvenanceKind {
    Survey,
    OsmTag,
    #[default]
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

/// OSM `placement=` hint describing how the centerline aligns with lane boundaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlacementHint {
    #[default]
    Center,
    LeftOf(u8),
    RightOf(u8),
    MiddleOf(u8),
    Transition,
}

/// On-street or crossing railway classification (`railway=tram|light_rail|rail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RailwayKind {
    Tram,
    LightRail,
    HeavyRail,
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
    /// Explicit OSM `noexit=yes` tag protecting genuine dead ends from auto-merging.
    #[serde(default)]
    pub noexit: bool,
    /// OSM `lanes:both_ways=` (e.g. 1 for a center two-way left-turn lane).
    #[serde(default)]
    pub lanes_both_ways: Option<u32>,
    /// OSM `placement=` centerline alignment hint.
    #[serde(default)]
    pub placement: PlacementHint,
    /// Left-side bicycle facility separation kind (SF `B_PARKING` -> `ParkingProtected`, etc.).
    #[serde(default)]
    pub bike_sep_left: BikeSeparationKind,
    /// Right-side bicycle facility separation kind.
    #[serde(default)]
    pub bike_sep_right: BikeSeparationKind,
    /// True when the left-side bicycle facility carries two-way cycle traffic.
    #[serde(default)]
    pub bike_two_way_left: bool,
    /// True when the right-side bicycle facility carries two-way cycle traffic.
    #[serde(default)]
    pub bike_two_way_right: bool,
    /// True when bicycle lanes carry green high-visibility surface paint.
    #[serde(default)]
    pub bike_green: bool,
    /// True when left-side angled parking is back-in / reverse-in.
    #[serde(default)]
    pub parking_back_in_left: bool,
    /// True when right-side angled parking is back-in / reverse-in.
    #[serde(default)]
    pub parking_back_in_right: bool,
    /// True when the left side has a recessed bus pull-out bay.
    #[serde(default)]
    pub bus_bay_left: bool,
    /// True when the right side has a recessed bus pull-out bay.
    #[serde(default)]
    pub bus_bay_right: bool,
    /// True when the left side has a floating transit boarding island beside a curbside bikeway.
    #[serde(default)]
    pub floating_bus_island_left: bool,
    /// True when the right side has a floating transit boarding island beside a curbside bikeway.
    #[serde(default)]
    pub floating_bus_island_right: bool,
    /// Pedestrian kerb bulb-out extension at corridor start approach.
    #[serde(default)]
    pub bulbout_start: bool,
    /// Pedestrian kerb bulb-out extension at corridor end approach.
    #[serde(default)]
    pub bulbout_end: bool,
    /// Pedestrian refuge island present in median/crossing.
    #[serde(default)]
    pub refuge_island: bool,
    /// Raised crosswalk / speed table present on approach.
    #[serde(default)]
    pub raised_crosswalk: bool,
    /// Embedded or dedicated railway/tramway classification.
    #[serde(default)]
    pub railway: Option<RailwayKind>,
    /// Posted vertical clearance limit in metres (`maxheight=`).
    #[serde(default)]
    pub maxheight_m: Option<f64>,
    /// Explicit prohibition on curb-side turn-on-red (`NO TURN ON RED`).
    #[serde(default)]
    pub turn_on_red_prohibited: bool,
    /// Commercial drive-through lane (`service=drive-through` / `drive_through=yes`).
    #[serde(default)]
    pub drive_through: bool,
    /// Roundabout geometric subtype (`Standard`, `Mini`, `Turbo`).
    #[serde(default)]
    pub roundabout_kind: RoundaboutKind,
    /// Freeway entrance ramp meter control present.
    #[serde(default)]
    pub ramp_meter: bool,
    pub points: Vec<P2>,
    pub provenance: ProvenanceKind,
}

impl SourceWay {
    pub fn simple(id: &str, name: &str, highway: &str, points: Vec<P2>) -> Self {
        let is_mini_rb = highway.eq_ignore_ascii_case("mini_roundabout");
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
            roundabout: is_mini_rb,
            stairway: highway.eq_ignore_ascii_case("steps"),
            shared_plaza: false,
            cul_de_sac: false,
            taper_hint: TaperHintKind::None,
            surface: None,
            sidewalk_surface: None,
            kerb_material: None,
            smoothness: None,
            noexit: false,
            lanes_both_ways: None,
            placement: PlacementHint::Center,
            bike_sep_left: BikeSeparationKind::None,
            bike_sep_right: BikeSeparationKind::None,
            bike_two_way_left: false,
            bike_two_way_right: false,
            bike_green: false,
            parking_back_in_left: false,
            parking_back_in_right: false,
            bus_bay_left: false,
            bus_bay_right: false,
            floating_bus_island_left: false,
            floating_bus_island_right: false,
            bulbout_start: false,
            bulbout_end: false,
            refuge_island: false,
            raised_crosswalk: false,
            railway: None,
            maxheight_m: None,
            turn_on_red_prohibited: false,
            drive_through: false,
            roundabout_kind: if is_mini_rb {
                RoundaboutKind::Mini
            } else {
                RoundaboutKind::None
            },
            ramp_meter: false,
            points,
            provenance: ProvenanceKind::OsmTag,
        }
    }

    /// Populate Tier 3 OSM street/multimodal/control fields from a raw OSM tag map.
    ///
    /// Covers `lanes*`, `lanes:both_ways`, `turn:lanes*`, `placement`,
    /// `cycleway:*:separation`, `parking:*:orientation`, `sidewalk*`, `kerb`,
    /// `surface`, `junction=roundabout`, `highway=mini_roundabout`,
    /// `service=drive-through`, `drive_through=yes`, `railway=tram|rail`,
    /// `maxheight`, `noexit`, `oneway`, `maxspeed`, and related standard tags.
    pub fn apply_osm_tags(&mut self, tags: &HashMap<String, String>) {
        let get = |k: &str| -> Option<&str> {
            tags.get(k).map(|s| s.trim()).filter(|s| !s.is_empty())
        };
        let is_yes = |s: &str| matches!(s.to_ascii_lowercase().as_str(), "yes" | "true" | "1");
        let is_no = |s: &str| matches!(s.to_ascii_lowercase().as_str(), "no" | "false" | "0" | "none");

        if let Some(hw) = get("highway") {
            let hwl = hw.to_ascii_lowercase();
            self.highway = hwl.clone();
            if hwl == "steps" {
                self.stairway = true;
            } else if hwl == "mini_roundabout" {
                self.roundabout = true;
                self.roundabout_kind = RoundaboutKind::Mini;
            } else if hwl == "turning_circle" || hwl == "turning_loop" {
                self.cul_de_sac = true;
            }
        }
        if let Some(name) = get("name") {
            self.name = name.to_string();
        }

        // Directionality (`oneway`).
        if let Some(ow) = get("oneway") {
            match ow.to_ascii_lowercase().as_str() {
                "yes" | "true" | "1" => self.oneway = SourceOneway::Forward,
                "-1" | "reverse" => self.oneway = SourceOneway::Reverse,
                "no" | "false" | "0" => self.oneway = SourceOneway::Both,
                _ => {}
            }
        }

        // Lane counts (`lanes`, `lanes:forward`, `lanes:backward`, `lanes:both_ways`).
        let parse_u32 = |s: &str| -> Option<u32> {
            s.trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v >= 1.0)
                .map(|v| v.round() as u32)
        };
        if let Some(v) = get("lanes").and_then(parse_u32) {
            self.lanes = Some(v);
        }
        if let Some(v) = get("lanes:forward").and_then(parse_u32) {
            self.lanes_forward = Some(v);
        }
        if let Some(v) = get("lanes:backward").and_then(parse_u32) {
            self.lanes_backward = Some(v);
        }
        if let Some(v) = get("lanes:both_ways").and_then(parse_u32) {
            self.lanes_both_ways = Some(v);
        }

        // Turn-lane allocations (`turn:lanes`, `turn:lanes:forward`, `turn:lanes:backward`).
        if let Some(tl) = get("turn:lanes:forward").or_else(|| get("turn:lanes")) {
            let parsed = parse_turn_lanes_spec(tl);
            if !parsed.is_empty() {
                self.turn_lanes_forward = parsed;
            }
        }
        if let Some(tl) = get("turn:lanes:backward") {
            let parsed = parse_turn_lanes_spec(tl);
            if !parsed.is_empty() {
                self.turn_lanes_backward = parsed;
            }
        }

        // Centerline placement (`placement`, `placement:forward`, `placement:backward`).
        if let Some(pl) = get("placement")
            .or_else(|| get("placement:forward"))
            .or_else(|| get("placement:backward"))
        {
            if let Some(hint) = parse_placement_hint(pl) {
                self.placement = hint;
            }
        }

        // Width & vertical clearance (`width`, `maxheight`).
        if let Some(w) = get("width").and_then(parse_osm_length_m) {
            if w >= 1.0 {
                self.width_m = Some(w);
            }
        }
        if let Some(h) = get("maxheight")
            .or_else(|| get("maxheight:physical"))
            .and_then(parse_osm_length_m)
        {
            if h >= 1.5 && h <= 15.0 {
                self.maxheight_m = Some(h);
            }
        }

        // Bicycle facilities & separation (`cycleway*`, `cycleway:*:separation`).
        let apply_cycle_side = |val: &str,
                                has_bike: &mut bool,
                                sep: &mut BikeSeparationKind,
                                two_way: &mut bool,
                                bike_sep_flag: &mut bool| {
            let v = val.to_ascii_lowercase();
            match v.as_str() {
                "no" | "none" => {
                    *has_bike = false;
                    *sep = BikeSeparationKind::None;
                }
                "lane" | "opposite_lane" | "shared_lane" | "share_busway" => {
                    *has_bike = true;
                    if *sep == BikeSeparationKind::None {
                        *sep = BikeSeparationKind::Painted;
                    }
                    if v == "opposite_lane" {
                        *two_way = true;
                    }
                }
                "track" | "opposite_track" => {
                    *has_bike = true;
                    *bike_sep_flag = true;
                    if matches!(*sep, BikeSeparationKind::None | BikeSeparationKind::Painted) {
                        *sep = BikeSeparationKind::ConcreteCurb;
                    }
                    if v == "opposite_track" {
                        *two_way = true;
                    }
                }
                _ => {}
            }
        };
        if let Some(cw) = get("cycleway").or_else(|| get("cycleway:both")) {
            apply_cycle_side(
                cw,
                &mut self.bike_left,
                &mut self.bike_sep_left,
                &mut self.bike_two_way_left,
                &mut self.bike_separated,
            );
            apply_cycle_side(
                cw,
                &mut self.bike_right,
                &mut self.bike_sep_right,
                &mut self.bike_two_way_right,
                &mut self.bike_separated,
            );
        }
        if let Some(cw) = get("cycleway:left") {
            apply_cycle_side(
                cw,
                &mut self.bike_left,
                &mut self.bike_sep_left,
                &mut self.bike_two_way_left,
                &mut self.bike_separated,
            );
        }
        if let Some(cw) = get("cycleway:right") {
            apply_cycle_side(
                cw,
                &mut self.bike_right,
                &mut self.bike_sep_right,
                &mut self.bike_two_way_right,
                &mut self.bike_separated,
            );
        }
        let apply_bike_sep = |raw: &str,
                              has_bike: &mut bool,
                              sep: &mut BikeSeparationKind,
                              bike_sep_flag: &mut bool| {
            let k = parse_bike_separation(raw);
            *sep = k;
            if k != BikeSeparationKind::None {
                *has_bike = true;
            }
            if matches!(
                k,
                BikeSeparationKind::FlexPosts
                    | BikeSeparationKind::ConcreteCurb
                    | BikeSeparationKind::ParkingProtected
                    | BikeSeparationKind::SidewalkLevel
            ) {
                *bike_sep_flag = true;
            }
        };
        if let Some(sep_both) = get("cycleway:both:separation")
            .or_else(|| get("cycleway:separation"))
            .or_else(|| get("cycleway:both:separation:left"))
            .or_else(|| get("cycleway:both:separation:right"))
        {
            apply_bike_sep(
                sep_both,
                &mut self.bike_left,
                &mut self.bike_sep_left,
                &mut self.bike_separated,
            );
            apply_bike_sep(
                sep_both,
                &mut self.bike_right,
                &mut self.bike_sep_right,
                &mut self.bike_separated,
            );
        }
        if let Some(sep_l) = get("cycleway:left:separation")
            .or_else(|| get("cycleway:left:separation:right"))
            .or_else(|| get("cycleway:left:separation:left"))
        {
            apply_bike_sep(
                sep_l,
                &mut self.bike_left,
                &mut self.bike_sep_left,
                &mut self.bike_separated,
            );
        }
        if let Some(sep_r) = get("cycleway:right:separation")
            .or_else(|| get("cycleway:right:separation:left"))
            .or_else(|| get("cycleway:right:separation:right"))
        {
            apply_bike_sep(
                sep_r,
                &mut self.bike_right,
                &mut self.bike_sep_right,
                &mut self.bike_separated,
            );
        }
        if get("cycleway:left:oneway").is_some_and(is_no)
            || get("cycleway:left:lanes").and_then(parse_u32).is_some_and(|n| n >= 2)
        {
            self.bike_two_way_left = true;
        }
        if get("cycleway:right:oneway").is_some_and(is_no)
            || get("cycleway:right:lanes").and_then(parse_u32).is_some_and(|n| n >= 2)
        {
            self.bike_two_way_right = true;
        }
        if get("cycleway:surface:colour")
            .or_else(|| get("cycleway:colour"))
            .is_some_and(|c| c.eq_ignore_ascii_case("green"))
        {
            self.bike_green = true;
        }

        // Parking presence, orientation & back-in (`parking:*`, `parking:*:orientation`).
        let apply_parking_base = |raw: &str, dst: &mut ParkingSideHint| {
            let v = raw.to_ascii_lowercase();
            match v.as_str() {
                "no" | "none" | "no_parking" | "no_stopping" | "separate" => {
                    *dst = ParkingSideHint::None;
                }
                "parallel" => *dst = ParkingSideHint::Parallel,
                "diagonal" | "angled" | "45" => *dst = ParkingSideHint::Angled45,
                "60" => *dst = ParkingSideHint::Angled60,
                "perpendicular" | "90" => *dst = ParkingSideHint::Perpendicular90,
                "loading" | "loading_only" | "loading_zone" => *dst = ParkingSideHint::LoadingZone,
                "lane" | "street_side" | "on_kerb" | "half_on_kerb" | "shoulder" | "yes" => {
                    if *dst == ParkingSideHint::None {
                        *dst = ParkingSideHint::Parallel;
                    }
                }
                _ => {}
            }
        };
        let apply_parking_orient = |raw: &str, dst: &mut ParkingSideHint, back_in: &mut bool| {
            let v = raw.to_ascii_lowercase();
            if v.contains("back_in") || v.contains("back-in") || v.contains("reverse") {
                *back_in = true;
            }
            if v.contains("perpendicular") || v.contains("90") {
                *dst = ParkingSideHint::Perpendicular90;
            } else if v.contains("60") {
                *dst = ParkingSideHint::Angled60;
            } else if v.contains("diagonal") || v.contains("angled") || v.contains("45") {
                *dst = ParkingSideHint::Angled45;
            } else if v.contains("parallel") {
                *dst = ParkingSideHint::Parallel;
            }
        };
        if let Some(p) = get("parking:both").or_else(|| get("parking:lane:both")) {
            apply_parking_base(p, &mut self.parking_left);
            apply_parking_base(p, &mut self.parking_right);
        }
        if let Some(p) = get("parking:left").or_else(|| get("parking:lane:left")) {
            apply_parking_base(p, &mut self.parking_left);
        }
        if let Some(p) = get("parking:right").or_else(|| get("parking:lane:right")) {
            apply_parking_base(p, &mut self.parking_right);
        }
        if let Some(o) = get("parking:both:orientation")
            .or_else(|| get("parking:lane:both:parallel"))
            .or_else(|| get("parking:lane:both:diagonal"))
        {
            apply_parking_orient(o, &mut self.parking_left, &mut self.parking_back_in_left);
            apply_parking_orient(o, &mut self.parking_right, &mut self.parking_back_in_right);
        }
        if let Some(o) = get("parking:left:orientation") {
            apply_parking_orient(o, &mut self.parking_left, &mut self.parking_back_in_left);
        }
        if let Some(o) = get("parking:right:orientation") {
            apply_parking_orient(o, &mut self.parking_right, &mut self.parking_back_in_right);
        }
        if let Some(d) = get("parking:both:direction") {
            let dl = d.to_ascii_lowercase();
            if dl.contains("back_in") || dl.contains("back-in") || dl.contains("reverse") {
                self.parking_back_in_left = true;
                self.parking_back_in_right = true;
            }
        }
        if let Some(d) = get("parking:left:direction") {
            let dl = d.to_ascii_lowercase();
            if dl.contains("back_in") || dl.contains("back-in") || dl.contains("reverse") {
                self.parking_back_in_left = true;
            }
        }
        if let Some(d) = get("parking:right:direction") {
            let dl = d.to_ascii_lowercase();
            if dl.contains("back_in") || dl.contains("back-in") || dl.contains("reverse") {
                self.parking_back_in_right = true;
            }
        }

        // Sidewalks (`sidewalk`, `sidewalk:left`, `sidewalk:right`, `sidewalk:*:width`, `sidewalk:surface`).
        if let Some(sw) = get("sidewalk") {
            match sw.to_ascii_lowercase().as_str() {
                "no" | "none" => {
                    self.sidewalk_left_m = Some(0.0);
                    self.sidewalk_right_m = Some(0.0);
                }
                "left" => {
                    self.sidewalk_right_m = Some(0.0);
                }
                "right" => {
                    self.sidewalk_left_m = Some(0.0);
                }
                _ => {}
            }
        }
        if get("sidewalk:left").is_some_and(is_no) {
            self.sidewalk_left_m = Some(0.0);
        }
        if get("sidewalk:right").is_some_and(is_no) {
            self.sidewalk_right_m = Some(0.0);
        }
        if get("sidewalk:both").is_some_and(is_no) {
            self.sidewalk_left_m = Some(0.0);
            self.sidewalk_right_m = Some(0.0);
        }
        if let Some(w) = get("sidewalk:both:width")
            .or_else(|| get("sidewalk:width"))
            .and_then(parse_osm_length_m)
        {
            self.sidewalk_left_m = Some(w);
            self.sidewalk_right_m = Some(w);
        }
        if let Some(w) = get("sidewalk:left:width").and_then(parse_osm_length_m) {
            self.sidewalk_left_m = Some(w);
        }
        if let Some(w) = get("sidewalk:right:width").and_then(parse_osm_length_m) {
            self.sidewalk_right_m = Some(w);
        }
        if let Some(s) = get("sidewalk:surface")
            .or_else(|| get("sidewalk:both:surface"))
            .or_else(|| get("sidewalk:left:surface"))
            .or_else(|| get("sidewalk:right:surface"))
        {
            self.sidewalk_surface = Some(s.to_ascii_lowercase());
        }

        // Kerb & pavement surface (`kerb`, `kerb:material`, `surface`, `smoothness`).
        if let Some(k) = get("kerb").or_else(|| get("barrier:kerb")) {
            let kl = k.to_ascii_lowercase();
            if matches!(kl.as_str(), "flush" | "no" | "none") {
                self.kerb_free = true;
            }
            self.kerb_material = Some(kl);
        }
        if let Some(km) = get("kerb:material") {
            self.kerb_material = Some(km.to_ascii_lowercase());
        }
        if let Some(s) = get("surface") {
            self.surface = Some(s.to_ascii_lowercase());
        }
        if let Some(sm) = get("smoothness") {
            self.smoothness = Some(sm.to_ascii_lowercase());
        }

        // Roundabouts (`junction=roundabout`, `roundabout=mini|turbo`).
        if let Some(j) = get("junction") {
            match j.to_ascii_lowercase().as_str() {
                "roundabout" | "circular" => {
                    self.roundabout = true;
                    if self.roundabout_kind == RoundaboutKind::None {
                        self.roundabout_kind = RoundaboutKind::Standard;
                    }
                }
                "mini_roundabout" => {
                    self.roundabout = true;
                    self.roundabout_kind = RoundaboutKind::Mini;
                }
                "turbo_roundabout" => {
                    self.roundabout = true;
                    self.roundabout_kind = RoundaboutKind::Turbo;
                }
                _ => {}
            }
        }
        if let Some(rb) = get("roundabout") {
            match rb.to_ascii_lowercase().as_str() {
                "mini" => {
                    self.roundabout = true;
                    self.roundabout_kind = RoundaboutKind::Mini;
                }
                "turbo" => {
                    self.roundabout = true;
                    self.roundabout_kind = RoundaboutKind::Turbo;
                }
                "yes" | "standard" => {
                    self.roundabout = true;
                    if self.roundabout_kind == RoundaboutKind::None {
                        self.roundabout_kind = RoundaboutKind::Standard;
                    }
                }
                _ => {}
            }
        }

        // Drive-throughs (`service=drive-through`, `drive_through=yes`).
        if get("service").is_some_and(|s| {
            let sl = s.to_ascii_lowercase();
            sl == "drive-through" || sl == "drive_through"
        }) || get("drive_through").is_some_and(is_yes)
        {
            self.drive_through = true;
        }

        // Railways (`railway=tram|light_rail|rail`).
        if let Some(rw) = get("railway") {
            match rw.to_ascii_lowercase().as_str() {
                "tram" => self.railway = Some(RailwayKind::Tram),
                "light_rail" => self.railway = Some(RailwayKind::LightRail),
                "rail" | "subway" | "narrow_gauge" | "monorail" => {
                    self.railway = Some(RailwayKind::HeavyRail);
                }
                _ => {}
            }
        }

        // Bus lanes, bus bays, floating bus islands.
        if get("busway").is_some_and(|v| !is_no(v))
            || get("busway:left").is_some_and(|v| !is_no(v))
            || get("busway:right").is_some_and(|v| !is_no(v))
            || get("bus:lanes").is_some_and(|v| v.contains("designated"))
            || get("bus:lanes:forward").is_some_and(|v| v.contains("designated"))
            || get("bus:lanes:backward").is_some_and(|v| v.contains("designated"))
            || get("lanes:bus").and_then(parse_u32).is_some()
        {
            self.bus_lane = true;
        }
        if let Some(bb) = get("bus_bay") {
            match bb.to_ascii_lowercase().as_str() {
                "left" => self.bus_bay_left = true,
                "right" => self.bus_bay_right = true,
                "both" | "yes" => {
                    self.bus_bay_left = true;
                    self.bus_bay_right = true;
                }
                _ => {}
            }
        }
        if let Some(bi) = get("bus:island").or_else(|| get("floating_bus_island")) {
            match bi.to_ascii_lowercase().as_str() {
                "left" => self.floating_bus_island_left = true,
                "right" => self.floating_bus_island_right = true,
                "both" | "yes" => {
                    self.floating_bus_island_left = true;
                    self.floating_bus_island_right = true;
                }
                _ => {}
            }
        }

        // Dead ends (`noexit`, `cul_de_sac`, `turning_circle`).
        if get("noexit").is_some_and(is_yes) {
            self.noexit = true;
        }
        if get("cul_de_sac").is_some_and(is_yes) || get("turning_circle").is_some_and(is_yes) {
            self.cul_de_sac = true;
        }

        // Speed limit (`maxspeed`).
        if let Some(ms) = get("maxspeed") {
            let kmh = eo_data::standards::parse_speed_limit_kmh(ms);
            if kmh > 0 {
                self.maxspeed_mps = Some(kmh as f64 / 3.6);
            }
        }

        // Grade separation & vertical layers (`bridge`, `tunnel`, `layer`).
        if let Some(b) = get("bridge") {
            if !is_no(b) {
                self.bridge = true;
            }
        }
        if let Some(t) = get("tunnel") {
            let tl = t.to_ascii_lowercase();
            if !is_no(&tl) {
                self.tunnel = true;
                if tl == "cut_and_cover" || tl == "covered" {
                    self.cut_and_cover = true;
                }
            }
        }
        if let Some(l) = get("layer").and_then(|s| s.parse::<i32>().ok()) {
            self.layer = l.clamp(-4, 4) as i8;
        }

        // Pedestrian/traffic control hints.
        if get("turn_on_red").is_some_and(is_no)
            || get("no_right_turn_on_red").is_some_and(is_yes)
            || get("no_left_turn_on_red").is_some_and(is_yes)
        {
            self.turn_on_red_prohibited = true;
        }
        if get("ramp_meter").is_some_and(is_yes)
            || get("traffic_signals").is_some_and(|v| v.eq_ignore_ascii_case("ramp_meter"))
        {
            self.ramp_meter = true;
        }
        if get("crossing:island").is_some_and(is_yes) || get("refuge_island").is_some_and(is_yes) {
            self.refuge_island = true;
        }
        if get("raised_crosswalk").is_some_and(is_yes)
            || get("traffic_calming").is_some_and(|v| v.eq_ignore_ascii_case("table"))
        {
            self.raised_crosswalk = true;
        }
        if let Some(bo) = get("bulbout") {
            match bo.to_ascii_lowercase().as_str() {
                "start" => self.bulbout_start = true,
                "end" => self.bulbout_end = true,
                "both" | "yes" => {
                    self.bulbout_start = true;
                    self.bulbout_end = true;
                }
                _ => {}
            }
        }

        if self.provenance != ProvenanceKind::Override && self.provenance != ProvenanceKind::Survey {
            self.provenance = ProvenanceKind::OsmTag;
        }
    }
}

fn parse_turn_lanes_spec(spec: &str) -> Vec<LaneRoleHint> {
    spec.split('|')
        .map(|slot| {
            let parts: Vec<String> = slot
                .split(';')
                .map(|p| p.trim().to_ascii_lowercase())
                .filter(|p| !p.is_empty() && p != "none")
                .collect();
            let has_l = parts.iter().any(|p| p == "left" || p == "slight_left" || p == "sharp_left" || p == "reverse");
            let has_t = parts.iter().any(|p| p == "through");
            let has_r = parts.iter().any(|p| p == "right" || p == "slight_right" || p == "sharp_right");
            match (has_l, has_t, has_r) {
                (true, true, true) => LaneRoleHint::AllMovements,
                (true, true, false) => LaneRoleHint::ThroughLeft,
                (false, true, true) => LaneRoleHint::ThroughRight,
                (true, false, false) => LaneRoleHint::LeftTurnOnly,
                (false, false, true) => LaneRoleHint::RightTurnOnly,
                (true, false, true) => LaneRoleHint::AllMovements,
                _ => LaneRoleHint::ThroughOnly,
            }
        })
        .collect()
}

fn parse_placement_hint(raw: &str) -> Option<PlacementHint> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "transition" {
        return Some(PlacementHint::Transition);
    }
    if s == "center" || s == "centre" {
        return Some(PlacementHint::Center);
    }
    if let Some(n) = s.strip_prefix("left_of:").and_then(|v| v.trim().parse::<u8>().ok()) {
        return Some(PlacementHint::LeftOf(n));
    }
    if let Some(n) = s.strip_prefix("right_of:").and_then(|v| v.trim().parse::<u8>().ok()) {
        return Some(PlacementHint::RightOf(n));
    }
    if let Some(n) = s.strip_prefix("middle_of:").and_then(|v| v.trim().parse::<u8>().ok()) {
        return Some(PlacementHint::MiddleOf(n));
    }
    None
}

fn parse_bike_separation(raw: &str) -> BikeSeparationKind {
    let v = raw.trim().to_ascii_lowercase();
    if v.is_empty() || matches!(v.as_str(), "no" | "none") {
        return BikeSeparationKind::None;
    }
    if v.contains("parking") || v.contains("parked_car") {
        return BikeSeparationKind::ParkingProtected;
    }
    if v.contains("sidewalk") || v.contains("raised") || v.contains("grade_separated") {
        return BikeSeparationKind::SidewalkLevel;
    }
    if v.contains("kerb")
        || v.contains("curb")
        || v.contains("concrete")
        || v.contains("jersey")
        || v.contains("planter")
        || v.contains("island")
        || v.contains("hedge")
        || v.contains("tree")
        || v.contains("guard_rail")
        || v.contains("railing")
        || v.contains("wall")
    {
        return BikeSeparationKind::ConcreteCurb;
    }
    if v.contains("flex")
        || v.contains("post")
        || v.contains("bollard")
        || v.contains("wand")
        || v.contains("delineator")
        || v.contains("stud")
        || v.contains("bump")
        || v.contains("bar")
    {
        return BikeSeparationKind::FlexPosts;
    }
    if v.contains("buffer")
        || v.contains("barred")
        || v.contains("dashed")
        || v.contains("solid_line")
        || v.contains("double_line")
    {
        return BikeSeparationKind::PaintedBuffer;
    }
    BikeSeparationKind::Painted
}

/// Parse OSM length/height values in metres (supporting `"4.5"`, `"4.5 m"`, `"14'6\""`, `"14 ft 6 in"`).
fn parse_osm_length_m(raw: &str) -> Option<f64> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() || matches!(s.as_str(), "default" | "none" | "below_default") {
        return None;
    }
    // Imperial feet + inches: e.g. `14'6"` or `14' 6"` or `14'`
    if let Some((ft_part, rest)) = s.split_once('\'') {
        let ft = ft_part.trim().parse::<f64>().ok()?;
        let in_str = rest.trim().trim_end_matches('"').trim();
        let inches = if in_str.is_empty() {
            0.0
        } else {
            in_str.parse::<f64>().unwrap_or(0.0)
        };
        let m = ft * 0.3048 + inches * 0.0254;
        return (m.is_finite() && m >= 0.0).then_some(m);
    }
    if let Some((ft_part, rest)) = s.split_once("ft") {
        let ft = ft_part.trim().parse::<f64>().ok()?;
        let in_str = rest
            .trim()
            .trim_end_matches("inches")
            .trim_end_matches("inch")
            .trim_end_matches("in")
            .trim_end_matches('"')
            .trim();
        let inches = if in_str.is_empty() {
            0.0
        } else {
            in_str.parse::<f64>().unwrap_or(0.0)
        };
        let m = ft * 0.3048 + inches * 0.0254;
        return (m.is_finite() && m >= 0.0).then_some(m);
    }
    if let Some(ft_str) = s.strip_suffix("feet") {
        let ft = ft_str.trim().parse::<f64>().ok()?;
        let m = ft * 0.3048;
        return (m.is_finite() && m >= 0.0).then_some(m);
    }
    let clean = s
        .trim_end_matches("metres")
        .trim_end_matches("meters")
        .trim_end_matches('m')
        .trim();
    clean
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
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

/// Authoritative intersection or approach traffic-control node (STOP, ALL-WAY STOP, YIELD, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ControlNodeKind {
    Stop,
    AllWayStop,
    Yield,
    Signal,
    MiniRoundabout,
    TrafficCalming,
}

/// Surveyed or OSM-tagged traffic control point (`sf-traffic-stops.json` / OSM `highway=stop|give_way`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceControlNode {
    pub id: String,
    pub kind: ControlNodeKind,
    pub pos: P2,
    #[serde(default)]
    pub way_ids: Vec<String>,
    #[serde(default)]
    pub toward: Option<P2>,
    #[serde(default)]
    pub all_way: bool,
}

/// Surveyed or OSM turn restriction relation (`sf-traffic-turns.json` / OSM `type=restriction`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceTurnRestriction {
    pub id: String,
    pub via_id: u64,
    pub from_way: String,
    pub to_way: String,
    pub pos: P2,
    /// When true, ONLY `to_way` is permitted from `from_way`; when false, turning to `to_way` is banned.
    pub only: bool,
}

/// Surveyed or OSM parking garage portal entrance (`sf-garages.json.gz` / `sf-parking-osm.json.gz`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceGaragePortal {
    pub id: String,
    pub pos: P2,
    pub kind: String,
    pub access: String,
    #[serde(default)]
    pub maxheight_m: Option<f64>,
}

/// Off-street commercial drive-through entrance/loop (`service=drive-through`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceDriveThrough {
    pub id: String,
    pub entry_pos: P2,
    #[serde(default)]
    pub exit_pos: Option<P2>,
    #[serde(default)]
    pub points: Vec<P2>,
    #[serde(default)]
    pub host_way_id: Option<String>,
    #[serde(default)]
    pub maxheight_m: Option<f64>,
}

/// Highway-rail or light-rail level crossing node.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceRailCrossing {
    pub id: String,
    pub pos: P2,
    pub railway: RailwayKind,
    #[serde(default)]
    pub road_way_id: Option<String>,
    #[serde(default)]
    pub rail_way_id: Option<String>,
    #[serde(default)]
    pub gated: bool,
}

/// Kerbside regulatory colour / meter zone classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CurbZoneKind {
    RedNoStopping,
    YellowCommercialLoading,
    WhitePassengerLoading,
    GreenShortTerm,
    BlueAccessible,
    MeteredGeneral,
    Motorcycle,
    TourBus,
}

/// One surveyed kerbside parking/loading/ADA zone (`sf-parking.json.gz`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SourceCurbZone {
    pub id: String,
    pub kind: CurbZoneKind,
    pub pos: P2,
    #[serde(default)]
    pub length_m: Option<f64>,
    #[serde(default)]
    pub cnn: Option<u32>,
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
    #[serde(default)]
    pub stops: Vec<SourceControlNode>,
    #[serde(default)]
    pub turn_restrictions: Vec<SourceTurnRestriction>,
    #[serde(default)]
    pub garages: Vec<SourceGaragePortal>,
    #[serde(default)]
    pub drive_throughs: Vec<SourceDriveThrough>,
    #[serde(default)]
    pub rail_crossings: Vec<SourceRailCrossing>,
    #[serde(default)]
    pub curb_zones: Vec<SourceCurbZone>,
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
            stops: Vec::new(),
            turn_restrictions: Vec::new(),
            garages: Vec::new(),
            drive_throughs: Vec::new(),
            rail_crossings: Vec::new(),
            curb_zones: Vec::new(),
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
            match r.sidewalk.trim().to_ascii_lowercase().as_str() {
                "no" | "none" => {
                    w.sidewalk_left_m = Some(0.0);
                    w.sidewalk_right_m = Some(0.0);
                }
                "left" => {
                    w.sidewalk_right_m = Some(0.0);
                }
                "right" => {
                    w.sidewalk_left_m = Some(0.0);
                }
                _ => {}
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

    /// Authoritative Tier 2 San Francisco ingest wiring ALL shipped SF surveys from
    /// [`eo_data::sf_surveys::SfSurveyBundle`]:
    /// - `sf-city` (`SimSource` roads + signals) and optional `City` building footprints
    /// - `sf-bikeways` (preserving `B_PARKING` -> [`BikeSeparationKind::ParkingProtected`],
    ///   `B_SIDEWALK_LEVEL` -> [`BikeSeparationKind::SidewalkLevel`], `B_CONCRETE` ->
    ///   [`BikeSeparationKind::ConcreteCurb`], `B_POSTS` -> [`BikeSeparationKind::FlexPosts`],
    ///   `buffered`, `green`, and `two_way`)
    /// - `sf-parking-osm` (per-way orientation/status overrides + OSM garage entrances)
    /// - `sf-street-survey` (kerb parking allowance/prohibition + mid-block crossings/signals)
    /// - `sf-parking` (blue accessible zones + yellow/white/green/metered curb zones)
    /// - `sf-garages` (mapped parking garage portal entrances)
    /// - `sf-lots-parks` (surface parking lots, mapped mouths, driveways & drive-throughs)
    /// - `sf-traffic-stops` (STOP & ALL-WAY STOP controls)
    /// - `sf-traffic-turns` (turn restriction relations)
    pub fn from_sf_bundle(
        name: &str,
        bundle: &eo_data::sf_surveys::SfSurveyBundle,
        city: Option<&eo_data::City>,
        center_radius: Option<(P2, f64)>,
    ) -> Self {
        let mut net = Self::from_sf_sim_source(name, &bundle.sim, city, center_radius);
        let scale = eo_data::groundscale::scale().max(1e-6);
        let keep_pt = |p: P2| -> bool {
            match center_radius {
                None => true,
                Some((c, r)) => (p[0] - c[0]).hypot(p[1] - c[1]) <= r,
            }
        };

        // Track which ways received authoritative per-side parking from `sf-parking-osm`.
        let mut osm_parking_left_known: HashSet<usize> = HashSet::new();
        let mut osm_parking_right_known: HashSet<usize> = HashSet::new();

        // 1. `sf-parking-osm` (world-plan scaled coordinates; O(1) lookup by OSM way ID).
        if let Some(po) = bundle.parking_osm.as_ref() {
            let map_osm_side = |side: &eo_data::sf_surveys::SfParkingOsmSide| -> ParkingSideHint {
                use eo_data::sf_surveys::{OsmParkingOrientation, OsmParkingStatus};
                match side.status {
                    OsmParkingStatus::NoParking | OsmParkingStatus::Separate => ParkingSideHint::None,
                    OsmParkingStatus::Allowed => {
                        if side.restriction.to_ascii_lowercase().contains("loading") {
                            return ParkingSideHint::LoadingZone;
                        }
                        match side.orientation {
                            OsmParkingOrientation::Perpendicular => ParkingSideHint::Perpendicular90,
                            OsmParkingOrientation::Diagonal => ParkingSideHint::Angled45,
                            OsmParkingOrientation::Parallel | OsmParkingOrientation::Unknown => {
                                ParkingSideHint::Parallel
                            }
                        }
                    }
                }
            };
            for (wi, w) in net.ways.iter_mut().enumerate() {
                if let Some(rec) = po.street_by_way(&w.id) {
                    if let Some(left) = rec.left.as_ref() {
                        w.parking_left = map_osm_side(left);
                        osm_parking_left_known.insert(wi);
                        w.provenance = ProvenanceKind::Survey;
                    }
                    if let Some(right) = rec.right.as_ref() {
                        w.parking_right = map_osm_side(right);
                        osm_parking_right_known.insert(wi);
                        w.provenance = ProvenanceKind::Survey;
                    }
                }
            }
        }

        // 2. `sf-bikeways` (surveyed unscaled metres -> divide world-plan points by `scale`).
        if let Some(bw) = bundle.bikeways.as_ref() {
            use eo_data::bikeways::{B_CONCRETE, B_PARKING, B_POSTS, B_SIDEWALK_LEVEL};
            for w in &mut net.ways {
                if w.bridge
                    || w.tunnel
                    || matches!(
                        w.highway.as_str(),
                        "motorway"
                            | "motorway_link"
                            | "footway"
                            | "path"
                            | "pedestrian"
                            | "steps"
                            | "cycleway"
                    )
                    || w.points.len() < 2
                {
                    continue;
                }
                let len = polyline_length(&w.points);
                if len < 2.0 {
                    continue;
                }
                let cum = arc_lengths(&w.points);
                let (mid, dir) = sample_polyline(&w.points, &cum, len * 0.5);
                let mid_unscaled = [mid[0] / scale, mid[1] / scale];
                // Divided multi-lane boulevards (e.g. The Embarcadero) have two one-way OSM
                // carriageways straddling the SFMTA CNN street centerline up to ~18-20 m away.
                let reach = if w.oneway != SourceOneway::Both
                    && matches!(w.highway.as_str(), "primary" | "secondary" | "trunk")
                {
                    20.0
                } else {
                    14.0
                };
                let Some((rec, _d)) = bw.segment_at(mid_unscaled, dir, reach, 25.0) else {
                    continue;
                };
                if rec.class != 2 && rec.class != 4 {
                    continue;
                }
                let sep = if rec.barrier & B_PARKING != 0 {
                    BikeSeparationKind::ParkingProtected
                } else if rec.barrier & B_SIDEWALK_LEVEL != 0 || rec.raised {
                    BikeSeparationKind::SidewalkLevel
                } else if rec.barrier & B_CONCRETE != 0 {
                    BikeSeparationKind::ConcreteCurb
                } else if rec.barrier & B_POSTS != 0 {
                    BikeSeparationKind::FlexPosts
                } else if rec.buffered {
                    BikeSeparationKind::PaintedBuffer
                } else {
                    BikeSeparationKind::Painted
                };
                let is_phys_sep = rec.class == 4
                    || matches!(
                        sep,
                        BikeSeparationKind::ConcreteCurb
                            | BikeSeparationKind::FlexPosts
                            | BikeSeparationKind::ParkingProtected
                            | BikeSeparationKind::SidewalkLevel
                    );
                w.bike_green |= rec.green;
                w.bike_separated |= is_phys_sep;
                w.provenance = ProvenanceKind::Survey;

                // SFMTA `sf-bikeways` polylines follow the street CNN centerline, which on divided
                // RHT boulevards (e.g. The Embarcadero) sits in the center median to the LEFT of
                // each one-way carriageway. Always seat one-way RHT bikeways on the outer kerbside
                // (right for Forward, left for Reverse) rather than flipping onto the median side!
                let rec_mid_scaled = if rec.line.len() >= 2 {
                    let rcum = arc_lengths(&rec.line);
                    let (rm, _) = sample_polyline(&rec.line, &rcum, *rcum.last().unwrap() * 0.5);
                    Some([rm[0] * scale, rm[1] * scale])
                } else {
                    None
                };
                let signed_off = rec_mid_scaled
                    .and_then(|rm| project_point_to_polyline(rm, &w.points))
                    .map(|(_, off, _, _)| off)
                    .unwrap_or(0.0);

                match w.oneway {
                    SourceOneway::Both => {
                        if rec.two_way {
                            if signed_off < -0.5 {
                                w.bike_left = true;
                                w.bike_sep_left = sep;
                                w.bike_two_way_left = true;
                            } else {
                                w.bike_right = true;
                                w.bike_sep_right = sep;
                                w.bike_two_way_right = true;
                            }
                        } else {
                            w.bike_left = true;
                            w.bike_right = true;
                            w.bike_sep_left = sep;
                            w.bike_sep_right = sep;
                        }
                    }
                    SourceOneway::Forward => {
                        w.bike_right = true;
                        w.bike_sep_right = sep;
                        w.bike_two_way_right |= rec.two_way;
                    }
                    SourceOneway::Reverse => {
                        w.bike_left = true;
                        w.bike_sep_left = sep;
                        w.bike_two_way_left |= rec.two_way;
                    }
                }
            }
        }

        // 3. `sf-street-survey` (unscaled metres): mid-block signals/crossings + parking regulation fallback.
        if let Some(ss) = bundle.street_survey.as_ref() {
            for mb in &ss.midblock {
                let pos = [mb.at[0] * scale, mb.at[1] * scale];
                if !keep_pt(pos) {
                    continue;
                }
                net.crossings.push(pos);
                if mb.kind == 1 && !net.signals.iter().any(|&s| dist(s, pos) < 6.0) {
                    net.signals.push(pos);
                }
            }
            for (wi, w) in net.ways.iter_mut().enumerate() {
                if w.bridge
                    || w.tunnel
                    || matches!(
                        w.highway.as_str(),
                        "motorway"
                            | "motorway_link"
                            | "footway"
                            | "path"
                            | "pedestrian"
                            | "steps"
                            | "cycleway"
                            | "service"
                    )
                    || (osm_parking_left_known.contains(&wi) && osm_parking_right_known.contains(&wi))
                {
                    continue;
                }
                let line_u: Vec<[f64; 2]> = w.points.iter().map(|p| [p[0] / scale, p[1] / scale]).collect();
                let len_u = polyline_length(&line_u);
                if len_u < 12.0 {
                    continue;
                }
                let est_half = (w.lanes.unwrap_or(2).max(1) as f64) * 1.6 + 2.2;
                let lat_min = (est_half * 0.4).max(1.5);
                let lat_max = est_half + 7.5;
                // In `StreetSurvey::parking_along`, `side = +1.0` is along `(-dz, dx)` = `right_normal` (RIGHT),
                // and `side = -1.0` is LEFT!
                if !osm_parking_left_known.contains(&wi) {
                    let (ok, banned, meters) = ss.parking_along(&line_u, -1.0, lat_min, lat_max);
                    if banned > ok * 1.5
                        && banned >= 0.45 * len_u
                        && meters == 0
                        && w.bike_sep_left != BikeSeparationKind::ParkingProtected
                    {
                        w.parking_left = ParkingSideHint::None;
                        w.provenance = ProvenanceKind::Survey;
                    } else if (ok >= 0.25 * len_u || meters >= 2) && w.parking_left == ParkingSideHint::None {
                        w.parking_left = ParkingSideHint::Parallel;
                        w.provenance = ProvenanceKind::Survey;
                    }
                }
                if !osm_parking_right_known.contains(&wi) {
                    let (ok, banned, meters) = ss.parking_along(&line_u, 1.0, lat_min, lat_max);
                    if banned > ok * 1.5
                        && banned >= 0.45 * len_u
                        && meters == 0
                        && w.bike_sep_right != BikeSeparationKind::ParkingProtected
                    {
                        w.parking_right = ParkingSideHint::None;
                        w.provenance = ProvenanceKind::Survey;
                    } else if (ok >= 0.25 * len_u || meters >= 2) && w.parking_right == ParkingSideHint::None {
                        w.parking_right = ParkingSideHint::Parallel;
                        w.provenance = ProvenanceKind::Survey;
                    }
                }
            }
        }

        // 4. `sf-parking` (`ParkingCensus`, unscaled metres): blue accessible zones + metered curb zones.
        if let Some(pc) = bundle.parking_census.as_ref() {
            use eo_data::parking_census::{MeterState, MeterUse};
            for (i, bz) in pc.blue.iter().enumerate() {
                if !bz.in_service {
                    continue;
                }
                let pos = [bz.at[0] * scale, bz.at[1] * scale];
                if keep_pt(pos) {
                    net.curb_zones.push(SourceCurbZone {
                        id: format!("sf-blue-{i}"),
                        kind: CurbZoneKind::BlueAccessible,
                        pos,
                        length_m: bz.length.map(|l| l * scale),
                        cnn: Some(bz.cnn),
                    });
                }
            }
            for (i, m) in pc.meters.iter().enumerate() {
                if m.off_street
                    || !matches!(m.state, MeterState::Active | MeterState::TemporarilyInactive | MeterState::PayByPlate)
                {
                    continue;
                }
                let pos = [m.at[0] * scale, m.at[1] * scale];
                if !keep_pt(pos) {
                    continue;
                }
                let kind = match m.use_ {
                    MeterUse::CommercialLoading | MeterUse::SixWheelLoading => CurbZoneKind::YellowCommercialLoading,
                    MeterUse::PassengerLoading => CurbZoneKind::WhitePassengerLoading,
                    MeterUse::ShortTerm => CurbZoneKind::GreenShortTerm,
                    MeterUse::Accessible => CurbZoneKind::BlueAccessible,
                    MeterUse::Motorcycle => CurbZoneKind::Motorcycle,
                    MeterUse::TourBus => CurbZoneKind::TourBus,
                    MeterUse::General if m.marks_a_stall() => CurbZoneKind::MeteredGeneral,
                    _ => continue,
                };
                net.curb_zones.push(SourceCurbZone {
                    id: format!("sf-meter-{i}"),
                    kind,
                    pos,
                    length_m: None,
                    cnn: None,
                });
            }
        }

        // 5. `sf-garages` (already scaled) + `sf-parking-osm` garage entrances (deduped within 3.0 m).
        for (i, g) in bundle.garages.iter().enumerate() {
            if keep_pt(g.at) {
                net.garages.push(SourceGaragePortal {
                    id: format!("sf-garage-{}:{i}", g.garage_id),
                    pos: g.at,
                    kind: g.kind.clone(),
                    access: g.access.clone(),
                    maxheight_m: None,
                });
            }
        }
        if let Some(po) = bundle.parking_osm.as_ref() {
            for (i, ent) in po.entrances.iter().enumerate() {
                if !keep_pt(ent.at) {
                    continue;
                }
                if !net.garages.iter().any(|g| dist(g.pos, ent.at) < 3.0) {
                    net.garages.push(SourceGaragePortal {
                        id: format!("sf-osm-garage-{i}"),
                        pos: ent.at,
                        kind: ent.kind.clone(),
                        access: ent.access.clone(),
                        maxheight_m: None,
                    });
                }
            }
        }

        // 6. `sf-lots-parks` (already scaled): surface parking lots, mouths/driveways, drive-throughs.
        for lot in &bundle.surface_lots {
            let in_window = lot.ring.iter().any(|&p| keep_pt(p))
                || lot.mouths.iter().any(|m| keep_pt(m.pos));
            if !in_window || lot.ring.len() < 3 {
                continue;
            }
            let centroid = crate::geom2d::polygon_centroid(&lot.ring);
            let entry_point = lot
                .mouths
                .first()
                .map(|m| m.pos)
                .unwrap_or_else(|| {
                    [
                        0.5 * (lot.ring[0][0] + lot.ring[1][0]),
                        0.5 * (lot.ring[0][1] + lot.ring[1][1]),
                    ]
                });
            net.lots.push(SourceLot {
                id: if lot.id.is_empty() { lot.osm.clone() } else { lot.id.clone() },
                polygon: lot.ring.clone(),
                stall_angle: LotStallAngle::Deg90,
                entry_point,
                aisles: Vec::new(),
            });
            for (mi, m) in lot.mouths.iter().enumerate() {
                if !keep_pt(m.pos) {
                    continue;
                }
                if m.service == "drive-through" || m.service == "drive_through" {
                    net.drive_throughs.push(SourceDriveThrough {
                        id: format!("sf-dt-{}:{mi}", lot.id),
                        entry_pos: m.pos,
                        exit_pos: None,
                        points: vec![m.pos, centroid],
                        host_way_id: m.host_way.map(|w| w.to_string()),
                        maxheight_m: None,
                    });
                } else {
                    net.driveways.push(SourceDriveway {
                        id: format!("sf-lot-mouth-{}:{mi}", lot.id),
                        curb_point: m.pos,
                        inner_point: centroid,
                        width_m: None,
                    });
                }
            }
        }

        // 7. `sf-traffic-stops` (already scaled).
        for st in &bundle.stops {
            if !keep_pt(st.position) {
                continue;
            }
            match &st.control {
                eo_data::sim_source::TrafficStopControl::Junction { junction } => {
                    net.stops.push(SourceControlNode {
                        id: format!("sf-stop-{}", st.id),
                        kind: ControlNodeKind::AllWayStop,
                        pos: st.position,
                        way_ids: junction.clone(),
                        toward: None,
                        all_way: true,
                    });
                }
                eo_data::sim_source::TrafficStopControl::Approach { way, toward, all_way } => {
                    net.stops.push(SourceControlNode {
                        id: format!("sf-stop-{}", st.id),
                        kind: if *all_way {
                            ControlNodeKind::AllWayStop
                        } else {
                            ControlNodeKind::Stop
                        },
                        pos: st.position,
                        way_ids: vec![way.clone()],
                        toward: Some(*toward),
                        all_way: *all_way,
                    });
                }
            }
        }

        // 8. `sf-traffic-turns` (already scaled).
        for tr in &bundle.turns {
            if !keep_pt(tr.position) {
                continue;
            }
            net.turn_restrictions.push(SourceTurnRestriction {
                id: format!("sf-turn-{}", tr.relation),
                via_id: tr.via,
                from_way: tr.from_way.clone(),
                to_way: tr.to_way.clone(),
                pos: tr.position,
                only: tr.only,
            });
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
