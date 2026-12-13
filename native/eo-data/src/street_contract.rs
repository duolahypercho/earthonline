//! Single-owner shared wire contract types for streetscape geometry, traffic
//! laws, signs, signal heads, rail crossings, ramp meters, keep-clear boxes,
//! drive-through/garage queue loops, and protected intersection crossbikes.
//!
//! Re-exported identically by `eo-streetscape::contract`, `eo-sim::contract`,
//! and consumed directly by `eo-props`, eliminating mirrored-struct drift while
//! keeping `eo-sim` independent of geometric crates (`i_overlay`, `earcut`,
//! `rstar`).

use crate::standards::SignalPlacementStyle;
use serde::{Deserialize, Serialize};

/// Separation treatment along an on-street bicycle facility.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BikeSeparationKind {
    #[default]
    None,
    Painted,
    PaintedBuffer,
    FlexPosts,
    ConcreteCurb,
    /// SF `B_PARKING` / CROW Class IV: Parking -> Buffer -> Curbside `BikeOnly`.
    ParkingProtected,
    /// SF `B_SIDEWALK_LEVEL` / `F_RAISED`: raised or sidewalk-level cycle track.
    SidewalkLevel,
}

/// Jurisdiction policy controlling the lateral order of bicycle and parking strips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BikeStripOrderPolicy {
    #[default]
    SurveyOrClassIvCurbside,
    CurbsideSeparated,
    BetweenTravelAndParking,
}

/// Roundabout geometric classification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoundaboutKind {
    #[default]
    None,
    Standard,
    /// Fully traversable central dome (`<= 4.0 m` diameter per UK DMRB CD 116 / NCHRP 672).
    Mini,
    /// CROW spiral raised lane dividers; no lane changes inside ring.
    Turbo,
}

/// Regional traffic sign graphic and shape family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignStyleFamily {
    #[default]
    UsMutcd,
    UnVienna,
    UkTsrgd,
    JapanMlit,
}

/// Authoritative traffic control governing an approach lane entering a junction
/// or controlled point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum ApproachControl {
    #[default]
    Uncontrolled,
    Stop {
        all_way: bool,
        stop_offset_m: f64,
    },
    Yield {
        stop_offset_m: f64,
    },
    YieldToRing {
        roundabout_id: u64,
        stop_offset_m: f64,
    },
    Signal {
        junction_id: u64,
        stop_offset_m: f64,
        turn_on_red_allowed: bool,
    },
    RampMeter {
        meter_id: u64,
        stop_offset_m: f64,
    },
    RailGate {
        crossing_id: u64,
        stop_offset_m: f64,
    },
}

/// Semantic regulatory, warning, or guide sign kind.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SignKind {
    Stop,
    AllWayPlaque,
    Yield,
    OneWay { dir: i8 },
    DoNotEnter,
    NoTurnOnRed,
    SpeedLimit { value: u16, kmh: bool },
    Merge { from_side: i8 },
    LaneEnds { dropping_side: i8 },
    KeepRight,
    KeepLeft,
    NoOutlet,
    PedestrianCrossing,
    RailCrossbuck,
    RoundaboutAhead,
    ClearanceMaxHeight { height_m: f64 },
    CurveAdvisory { speed_value: Option<u16> },
    AdaParking,
    FreewayEntrance,
    TwoWayLeftTurn,
    LaneUse { role_code: u8 },
}

/// Mounting structure for a roadside or overhead sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignMountKind {
    NearSidePost,
    FarSidePost,
    MedianNosePost,
    OverheadGantry,
    MastArmMounted,
    StallHeadPost,
}

/// Complete placement and geometric specification for a single traffic sign.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignSpec {
    pub id: u64,
    pub kind: SignKind,
    pub style: SignStyleFamily,
    pub mount: SignMountKind,
    pub pos_3d: [f64; 3],
    pub face_yaw_rad: f64,
    pub bottom_height_m: f64,
    pub plate_width_m: f64,
    pub plate_height_m: f64,
    pub level_id: i8,
    pub corridor_id: u64,
    pub junction_id: Option<u64>,
    pub lane_ids: Vec<u64>,
}

/// Optical head housing layout for a traffic signal assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SignalHeadKind {
    VehicleVertical3,
    /// Horizontal vehicle head (e.g. Japan: `lens_order = [2, 1, 0]` for Green-L, Yellow-C, Red-R).
    VehicleHorizontal3,
    ProtectedArrow4,
    BikeHead,
    TransitBar,
    RampMeter2,
    PedCountdown,
}

/// Complete placement and phase linkage for a single signal head assembly.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignalHeadSpec {
    pub id: u64,
    pub junction_id: u64,
    pub kind: SignalHeadKind,
    pub placement: SignalPlacementStyle,
    pub pole_pos_3d: [f64; 3],
    pub head_pos_3d: [f64; 3],
    pub face_yaw_rad: f64,
    pub arm_length_m: f64,
    /// Lens order top->bottom (vertical) or left->right (horizontal): 0=Red, 1=Yellow, 2=Green.
    pub lens_order: [u8; 3],
    pub lane_ids: Vec<u64>,
    pub phase_ids: Vec<u32>,
    pub level_id: i8,
}

/// At-grade highway-rail or light-rail crossing control zone and gate timing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailCrossingControl {
    pub id: u64,
    pub junction_id: u64,
    pub rail_corridor_id: u64,
    pub center_xz: [f64; 2],
    pub stop_line_setback_m: f64,
    pub controlled_lane_ids: Vec<u64>,
    pub gate_posts_3d: Vec<[f64; 3]>,
    pub track_polygon_2d: Vec<[f64; 2]>,
    pub cycle_s: f64,
    pub active_s: f64,
    pub warning_s: f64,
}

/// Don't-block-the-box / yellow box junction keep-clear zone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeepClearBox {
    pub id: u64,
    pub junction_id: Option<u64>,
    pub level_id: i8,
    pub polygon_2d: Vec<[f64; 2]>,
    pub lane_ids: Vec<u64>,
    pub exit_clearance_m: f64,
}

/// Freeway entrance ramp meter control and HOV bypass linkage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RampMeterSpec {
    pub id: u64,
    pub corridor_id: u64,
    pub lane_ids: Vec<u64>,
    pub stop_s: f64,
    pub stop_pos_3d: [f64; 3],
    pub green_s: f64,
    pub red_s: f64,
    pub cars_per_green: u8,
    pub hov_bypass_lane_id: Option<u64>,
}

/// Off-street vehicular queue circulation loop classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueueLoopKind {
    DriveThrough,
    GarageEntryExit,
}

/// Off-street drive-through or garage portal queue circulation loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueueLoopSpec {
    pub id: u64,
    pub kind: QueueLoopKind,
    pub entry_lane_id: u64,
    pub exit_lane_id: u64,
    pub loop_points_3d: Vec<[f64; 3]>,
    /// `(arc_s, dwell_s)` service stop stations along the loop.
    pub service_stops_s: Vec<(f64, f64)>,
    pub bypass_lane_id: Option<u64>,
    pub max_height_m: Option<f64>,
}

/// Protected-intersection bicycle crossing band across a junction approach.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossbikeBand {
    pub id: u64,
    pub cluster_id: u64,
    pub corridor_idx: usize,
    pub level_id: i8,
    pub center_line: [[f64; 2]; 2],
    pub width_m: f64,
    pub polygon_2d: Vec<[f64; 2]>,
    pub signalized: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_types_round_trip_json_losslessly() {
        let sign = SignSpec {
            id: 101,
            kind: SignKind::ClearanceMaxHeight { height_m: 4.572 },
            style: SignStyleFamily::UsMutcd,
            mount: SignMountKind::OverheadGantry,
            pos_3d: [123.45, 5.182, -678.9],
            face_yaw_rad: 1.5707963,
            bottom_height_m: 5.182,
            plate_width_m: 0.914,
            plate_height_m: 0.914,
            level_id: 0,
            corridor_id: 42,
            junction_id: Some(7),
            lane_ids: vec![1, 2],
        };
        let s_json = serde_json::to_string(&sign).unwrap();
        assert_eq!(serde_json::from_str::<SignSpec>(&s_json).unwrap(), sign);

        let head = SignalHeadSpec {
            id: 202,
            junction_id: 7,
            kind: SignalHeadKind::VehicleHorizontal3,
            placement: SignalPlacementStyle::HorizontalOverhead,
            pole_pos_3d: [10.0, 0.0, 20.0],
            head_pos_3d: [14.0, 5.2, 20.0],
            face_yaw_rad: -0.5,
            arm_length_m: 4.0,
            lens_order: [2, 1, 0],
            lane_ids: vec![3, 4],
            phase_ids: vec![1],
            level_id: 0,
        };
        assert_eq!(
            serde_json::from_str::<SignalHeadSpec>(&serde_json::to_string(&head).unwrap()).unwrap(),
            head
        );

        let controls = [
            ApproachControl::Uncontrolled,
            ApproachControl::Stop { all_way: true, stop_offset_m: 1.5 },
            ApproachControl::Yield { stop_offset_m: 2.0 },
            ApproachControl::YieldToRing { roundabout_id: 9, stop_offset_m: 1.8 },
            ApproachControl::Signal {
                junction_id: 7,
                stop_offset_m: 1.219,
                turn_on_red_allowed: true,
            },
            ApproachControl::RampMeter { meter_id: 55, stop_offset_m: 3.658 },
            ApproachControl::RailGate { crossing_id: 88, stop_offset_m: 4.572 },
        ];
        for c in controls {
            let j = serde_json::to_string(&c).unwrap();
            assert_eq!(serde_json::from_str::<ApproachControl>(&j).unwrap(), c);
        }

        let kinds = [
            SignKind::Stop,
            SignKind::AllWayPlaque,
            SignKind::Yield,
            SignKind::OneWay { dir: -1 },
            SignKind::DoNotEnter,
            SignKind::NoTurnOnRed,
            SignKind::SpeedLimit { value: 25, kmh: false },
            SignKind::Merge { from_side: 1 },
            SignKind::LaneEnds { dropping_side: -1 },
            SignKind::KeepRight,
            SignKind::KeepLeft,
            SignKind::NoOutlet,
            SignKind::PedestrianCrossing,
            SignKind::RailCrossbuck,
            SignKind::RoundaboutAhead,
            SignKind::ClearanceMaxHeight { height_m: 4.2 },
            SignKind::CurveAdvisory { speed_value: Some(20) },
            SignKind::AdaParking,
            SignKind::FreewayEntrance,
            SignKind::TwoWayLeftTurn,
            SignKind::LaneUse { role_code: 3 },
        ];
        for k in kinds {
            let j = serde_json::to_string(&k).unwrap();
            assert_eq!(serde_json::from_str::<SignKind>(&j).unwrap(), k);
        }

        let rail = RailCrossingControl {
            id: 88,
            junction_id: 12,
            rail_corridor_id: 99,
            center_xz: [100.0, -200.0],
            stop_line_setback_m: 4.572,
            controlled_lane_ids: vec![10, 11],
            gate_posts_3d: vec![[95.0, 0.0, -196.0], [105.0, 0.0, -204.0]],
            track_polygon_2d: vec![[90.0, -198.0], [110.0, -198.0], [110.0, -202.0], [90.0, -202.0]],
            cycle_s: 120.0,
            active_s: 25.0,
            warning_s: 6.0,
        };
        assert_eq!(
            serde_json::from_str::<RailCrossingControl>(&serde_json::to_string(&rail).unwrap()).unwrap(),
            rail
        );

        let kcb = KeepClearBox {
            id: 303,
            junction_id: Some(14),
            level_id: 0,
            polygon_2d: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            lane_ids: vec![20, 21],
            exit_clearance_m: 6.5,
        };
        assert_eq!(
            serde_json::from_str::<KeepClearBox>(&serde_json::to_string(&kcb).unwrap()).unwrap(),
            kcb
        );

        let meter = RampMeterSpec {
            id: 55,
            corridor_id: 77,
            lane_ids: vec![31],
            stop_s: 42.0,
            stop_pos_3d: [50.0, 1.5, -10.0],
            green_s: 1.5,
            red_s: 2.5,
            cars_per_green: 1,
            hov_bypass_lane_id: Some(32),
        };
        assert_eq!(
            serde_json::from_str::<RampMeterSpec>(&serde_json::to_string(&meter).unwrap()).unwrap(),
            meter
        );

        let ql = QueueLoopSpec {
            id: 404,
            kind: QueueLoopKind::DriveThrough,
            entry_lane_id: 60,
            exit_lane_id: 61,
            loop_points_3d: vec![[0.0, 0.0, 0.0], [12.0, 0.0, 0.0], [12.0, 0.0, 8.0]],
            service_stops_s: vec![(8.0, 12.0), (16.0, 18.0)],
            bypass_lane_id: Some(62),
            max_height_m: Some(2.75),
        };
        assert_eq!(
            serde_json::from_str::<QueueLoopSpec>(&serde_json::to_string(&ql).unwrap()).unwrap(),
            ql
        );

        let cb = CrossbikeBand {
            id: 505,
            cluster_id: 19,
            corridor_idx: 3,
            level_id: 0,
            center_line: [[0.0, 0.0], [0.0, 12.0]],
            width_m: 2.0,
            polygon_2d: vec![[-1.0, 0.0], [1.0, 0.0], [1.0, 12.0], [-1.0, 12.0]],
            signalized: true,
        };
        assert_eq!(
            serde_json::from_str::<CrossbikeBand>(&serde_json::to_string(&cb).unwrap()).unwrap(),
            cb
        );

        for sep in [
            BikeSeparationKind::None,
            BikeSeparationKind::Painted,
            BikeSeparationKind::PaintedBuffer,
            BikeSeparationKind::FlexPosts,
            BikeSeparationKind::ConcreteCurb,
            BikeSeparationKind::ParkingProtected,
            BikeSeparationKind::SidewalkLevel,
        ] {
            assert_eq!(
                serde_json::from_str::<BikeSeparationKind>(&serde_json::to_string(&sep).unwrap()).unwrap(),
                sep
            );
        }
        for pol in [
            BikeStripOrderPolicy::SurveyOrClassIvCurbside,
            BikeStripOrderPolicy::CurbsideSeparated,
            BikeStripOrderPolicy::BetweenTravelAndParking,
        ] {
            assert_eq!(
                serde_json::from_str::<BikeStripOrderPolicy>(&serde_json::to_string(&pol).unwrap()).unwrap(),
                pol
            );
        }
        for rk in [
            RoundaboutKind::None,
            RoundaboutKind::Standard,
            RoundaboutKind::Mini,
            RoundaboutKind::Turbo,
        ] {
            assert_eq!(
                serde_json::from_str::<RoundaboutKind>(&serde_json::to_string(&rk).unwrap()).unwrap(),
                rk
            );
        }
        for sf in [
            SignStyleFamily::UsMutcd,
            SignStyleFamily::UnVienna,
            SignStyleFamily::UkTsrgd,
            SignStyleFamily::JapanMlit,
        ] {
            assert_eq!(
                serde_json::from_str::<SignStyleFamily>(&serde_json::to_string(&sf).unwrap()).unwrap(),
                sf
            );
        }
    }
}
