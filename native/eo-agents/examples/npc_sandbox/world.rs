//! Synthetic multi-block San Francisco street, sidewalk, curb, hill slope,
//! Bay Market, Café, Park, and Residential `Network` + `PlaceIndex` builder.
//!
//! Runs 100% standalone on CPU with ZERO dependency on `external/` or disk lookups
//! (California street standards are embedded at compile time from the repository table).

use std::sync::Arc;

use eo_data::places::{DoorAnchor, Place, PlaceId, PlaceIndex, PlaceKind};
use eo_sim::geom::LaneRole;
use eo_sim::life::{LifeSim, OwnedVehicle};
use eo_sim::network::{
    ControlKind, FootEndBuild, FootNodeBuild, FootwayBuild, LaneBuild, Network, NetworkBuild,
};
use eo_sim::output::VehicleBodyHint;
use eo_sim::signals::{AxisInput, JunctionInput, MemberInput};
use eo_sim::stalls::{ParkingDims, StallRegistry};
use eo_sim::standards::{SignalTiming, Standards};
use eo_sim::venues::{BAY_MARKET_BUILDING_ID, VenueRegistry, bay_market_layout};

/// Embedded California street standards JSON for hermetic standalone sandbox execution.
const CA_STANDARDS_JSON: &[u8] =
    include_bytes!("../../../../scripts/world-data/sources/california-street-standards.json");

/// Half-width of the main east-west asphalt carriageway (z in `[-3.6, +3.6]`), metres.
pub const ROAD_HALF_W: f64 = 3.6;
/// Curb height of raised concrete sidewalks above asphalt carriageway, metres.
pub const CURB_HEIGHT_M: f64 = 0.15;
/// Centerline Z coordinate of north sidewalk (Cafe, Bay Market, Homes), metres.
pub const NORTH_SIDEWALK_Z: f64 = -5.2;
/// Centerline Z coordinate of south sidewalk (Park, Residential), metres.
pub const SOUTH_SIDEWALK_Z: f64 = 5.2;

/// Architectural backdrop box rendered in the 3D software scene for spatial grounding.
#[derive(Clone, Debug)]
pub struct BackdropBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub color: [f32; 3],
    pub is_canopy: bool,
}

/// Complete synthetic multi-block SF neighborhood + elevation profile.
pub struct SandboxWorld {
    pub network: Network,
    pub places: Arc<PlaceIndex>,
    pub hill_slope_x: f64,
    pub cafe_place: PlaceId,
    pub market_place: PlaceId,
    pub park_place: PlaceId,
    pub home_places: Vec<PlaceId>,
    pub work_places: Vec<PlaceId>,
    pub backdrops: Vec<BackdropBox>,
}

impl SandboxWorld {
    /// Build a realistic 2-block San Francisco neighborhood along `x in [0, 160]`:
    /// - Main east-west street along `z = 0` with signalized intersection at `x = 80`.
    /// - North sidewalk at `z = -5.2`, south sidewalk at `z = +5.2`, legal zebra crosswalks at
    ///   `x = 0`, `x = 80`, `x = 160`.
    /// - North block venues: open Café (`x = 46, z = -7.2`), Bay Market (`x = 104, z = -7.2`),
    ///   Workplaces & Homes.
    /// - South block venues: Neighborhood Park/Plaza (`x = 42, z = +7.4`) & Homes.
    /// - Optional SF hill grade along `+X` (`hill_slope_x`, e.g. `0.055` = 5.5% grade for S5).
    pub fn build(hill_slope_x: f64) -> Self {
        let standards = Standards::parse(CA_STANDARDS_JSON).expect("parse bundled CA standards");
        let timing = SignalTiming::from_standards(&standards).expect("signal timing from standards");
        let network = build_two_block_network(timing);

        let mut places_vec = Vec::new();
        let mut push_place = |building_id: &str,
                              name: &str,
                              kind: PlaceKind,
                              door_pos: [f64; 2],
                              door_normal: [f64; 2],
                              units: u32,
                              storeys: u16| {
            let id = places_vec.len() as PlaceId;
            places_vec.push(Place {
                id,
                building_id: building_id.to_string(),
                name: name.to_string(),
                kind,
                door: DoorAnchor { pos: door_pos, normal: door_normal },
                centroid: [door_pos[0] - door_normal[0] * 4.0, door_pos[1] - door_normal[1] * 4.0],
                residential_units: units,
                storeys,
                open_hours: kind.default_open_hours(),
            });
            id
        };

        // North side storefronts & homes (door normals face +Z toward street).
        let home_n1 = push_place("home-n1", "2100 Oak Flat", PlaceKind::Home, [16.0, -7.2], [0.0, 1.0], 2, 3);
        let cafe_place = push_place("cafe-01", "Sunset Corner Cafe", PlaceKind::Cafe, [46.0, -7.2], [0.0, 1.0], 0, 2);
        let work_n1 = push_place("work-n1", "Mission Studio", PlaceKind::Workplace, [66.0, -7.2], [0.0, 1.0], 0, 4);
        let market_place = push_place(
            BAY_MARKET_BUILDING_ID,
            "Bay Market",
            PlaceKind::Supermarket,
            [104.0, -7.2],
            [0.0, 1.0],
            0,
            2,
        );
        let home_n2 = push_place("home-n2", "2214 Oak Row", PlaceKind::Home, [132.0, -7.2], [0.0, 1.0], 4, 3);

        // South side park, homes & workplace (door normals face -Z toward street).
        let home_s1 = push_place("home-s1", "2105 Oak Victorian", PlaceKind::Home, [18.0, 7.2], [0.0, -1.0], 1, 2);
        let park_place = push_place("park-01", "Cedar Pocket Park", PlaceKind::ParkPlaza, [44.0, 7.4], [0.0, -1.0], 0, 1);
        let work_s1 = push_place("work-s1", "Parkside Offices", PlaceKind::Workplace, [108.0, 7.2], [0.0, -1.0], 0, 3);
        let home_s2 = push_place("home-s2", "2221 Oak Terrace", PlaceKind::Home, [138.0, 7.2], [0.0, -1.0], 3, 3);

        let places = Arc::new(PlaceIndex::from_places(places_vec));

        // Subtle architectural backdrop massing for clean 3D perspective depth cues.
        let mut backdrops = Vec::new();
        let add_bldg = |out: &mut Vec<BackdropBox>,
                        x0: f32,
                        x1: f32,
                        z0: f32,
                        z1: f32,
                        h: f32,
                        color: [f32; 3]| {
            let base_y = (0.5 * (x0 + x1) as f64 * hill_slope_x + CURB_HEIGHT_M) as f32;
            out.push(BackdropBox {
                min: [x0, base_y, z0],
                max: [x1, base_y + h, z1],
                color,
                is_canopy: false,
            });
        };
        // North facades (z in [-15.5, -7.8])
        add_bldg(&mut backdrops, 4.0, 32.0, -15.5, -7.8, 7.4, [0.76, 0.72, 0.67]);
        add_bldg(&mut backdrops, 35.0, 58.0, -15.5, -7.8, 5.8, [0.80, 0.71, 0.60]);
        // Warm cafe awning canopy extending over sidewalk edge for rain shelter readability
        {
            let base_y = (46.5 * hill_slope_x + CURB_HEIGHT_M) as f32;
            backdrops.push(BackdropBox {
                min: [39.0, base_y + 2.65, -7.85],
                max: [53.0, base_y + 2.95, -5.85],
                color: [0.68, 0.28, 0.22],
                is_canopy: true,
            });
        }
        add_bldg(&mut backdrops, 60.0, 74.0, -15.5, -7.8, 8.2, [0.68, 0.71, 0.75]);
        // Bay Market (x: 88..120) with recessed open glass ground-floor storefront bay (x: 97..113, z: -12.8..-7.8)
        // so S9 Bay Market Checkout Robbery frames both interior checkout counter & street responder outside!
        add_bldg(&mut backdrops, 88.0, 97.0, -15.5, -7.8, 6.2, [0.73, 0.77, 0.72]);
        add_bldg(&mut backdrops, 113.0, 120.0, -15.5, -7.8, 6.2, [0.73, 0.77, 0.72]);
        add_bldg(&mut backdrops, 97.0, 113.0, -15.5, -12.8, 6.2, [0.84, 0.82, 0.76]);
        {
            let base_y = (105.0 * hill_slope_x + CURB_HEIGHT_M) as f32;
            // Upper storefront lintel / second storey above open glass bay
            backdrops.push(BackdropBox {
                min: [97.0, base_y + 3.25, -12.8],
                max: [113.0, base_y + 6.2, -7.8],
                color: [0.73, 0.77, 0.72],
                is_canopy: false,
            });
            // Emerald Bay Market storefront awning canopy
            backdrops.push(BackdropBox {
                min: [96.6, base_y + 2.95, -7.85],
                max: [113.4, base_y + 3.28, -5.95],
                color: [0.20, 0.48, 0.34],
                is_canopy: true,
            });
        }
        // South facades (leave z in [7.8, 16.0], x in [32, 62] open as Pocket Park lawn!)
        add_bldg(&mut backdrops, 6.0, 30.0, 7.8, 15.5, 6.8, [0.74, 0.72, 0.68]);
        add_bldg(&mut backdrops, 90.0, 124.0, 7.8, 15.5, 7.5, [0.71, 0.73, 0.76]);

        Self {
            network,
            places,
            hill_slope_x,
            cafe_place,
            market_place,
            park_place,
            home_places: vec![home_n1, home_n2, home_s1, home_s2],
            work_places: vec![work_n1, work_s1],
            backdrops,
        }
    }

    /// Construct a fresh deterministic `LifeSim` on this synthetic neighborhood.
    pub fn make_life_sim(&self, seed: u32) -> LifeSim {
        let dims = ParkingDims::bundled().expect("bundled CA parking dims");
        let mut stalls = StallRegistry::new(dims);
        stalls.synthesize_from_network(&self.network, &[]);

        let mut venues = VenueRegistry::new();
        let bm = bay_market_layout(1.0, self.ground_height_m(104.0, -7.2));
        venues.register(bm);

        let mut sim = LifeSim::new(seed, Arc::clone(&self.places), stalls, venues);
        sim.enable_routines = true;
        sim.enable_vehicles = true;
        sim.enable_social = true;
        sim.enable_supermarket = true;
        sim.enable_district_streaming = false;
        sim.enable_dogs = false;
        sim
    }

    /// Exact ground elevation (metres) at world `(x, z)`:
    /// smooth SF hill grade along `+X`, raised `15 cm` sidewalks for `|z| >= ROAD_HALF_W`,
    /// and smooth ADA curb ramps at crosswalks (`x` near `0`, `80`, `160`).
    #[inline]
    pub fn ground_height_m(&self, x: f64, z: f64) -> f64 {
        let base_hill = (x - 40.0) * self.hill_slope_x;
        let abs_z = z.abs();
        let curb_band = smoothstep_f64(ROAD_HALF_W - 0.08, ROAD_HALF_W + 0.08, abs_z);
        // Smooth curb ramp dip inside legal crosswalk zones near x = 0, 80, 160.
        let d_cross = (x - 0.0).abs().min((x - 80.0).abs()).min((x - 160.0).abs());
        let ramp_dip = 1.0 - smoothstep_f64(1.4, 2.8, d_cross);
        let curb_lift = CURB_HEIGHT_M * curb_band * (1.0 - 0.85 * ramp_dip * (1.0 - smoothstep_f64(4.4, 5.2, abs_z)));
        base_hill + curb_lift
    }

    /// Surface classification for crisp ground shading.
    #[inline]
    pub fn surface_kind(&self, x: f64, z: f64) -> SurfaceKind {
        let abs_z = z.abs();
        if abs_z < ROAD_HALF_W - 0.08 {
            // Check crosswalk zebra stripes near x = 0, 80, 160
            let d_cross = (x - 0.0).abs().min((x - 80.0).abs()).min((x - 160.0).abs());
            if d_cross < 1.75 && abs_z < ROAD_HALF_W - 0.35 {
                let stripe = ((z + 4.0) * 1.45).floor() as i32;
                if stripe % 2 == 0 {
                    return SurfaceKind::CrosswalkStripe;
                }
            }
            if abs_z < 0.08 {
                return SurfaceKind::RoadCenterLine;
            }
            SurfaceKind::Asphalt
        } else if abs_z <= ROAD_HALF_W + 0.14 {
            SurfaceKind::Curb
        } else if z <= -7.7 && z >= -12.9 && (96.8..=113.2).contains(&x) {
            SurfaceKind::MarketTile
        } else if z > 7.4 && (30.0..=62.0).contains(&x) {
            SurfaceKind::ParkGrass
        } else {
            SurfaceKind::Sidewalk
        }
    }

    /// Create a realistic parked resident vehicle along the curb for street-incident scenarios.
    pub fn make_curb_car(vehicle_id: u32, x: f64, z: f64, heading: f64) -> OwnedVehicle {
        OwnedVehicle {
            vehicle_id,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.5,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [x, z],
            heading,
            speed: 0.0,
            travelled: 0.0,
            lane: 0,
            arc: x.clamp(0.0, 80.0),
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: true,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    Asphalt,
    RoadCenterLine,
    CrosswalkStripe,
    Curb,
    Sidewalk,
    ParkGrass,
    MarketTile,
}

#[inline]
fn smoothstep_f64(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn build_two_block_network(timing: SignalTiming) -> Network {
    let mut net = Network::new(timing);
    let lane = |key: &str, pts: Vec<[f64; 2]>, control: ControlKind| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "residential".into(),
        role: LaneRole::Through,
        painted_through_mapped: false,
        width: 3.1,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 11.0,
        control,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };

    let sig_axis0 = ControlKind::Signal {
        junction: 0,
        axis: 0,
        stop_offset_m: 6.5,
        bar_depth_m: 1.5,
        drawn: true,
        turn_on_red: false,
    };
    let sig_axis1 = ControlKind::Signal {
        junction: 0,
        axis: 1,
        stop_offset_m: 6.5,
        bar_depth_m: 1.5,
        drawn: true,
        turn_on_red: false,
    };
    let lanes = vec![
        lane("e0", vec![[0.0, 1.6], [80.0, 1.6]], sig_axis0),
        lane("e1", vec![[80.0, 1.6], [160.0, 1.6]], ControlKind::None),
        lane("w1", vec![[160.0, -1.6], [80.0, -1.6]], ControlKind::None),
        lane("w0", vec![[80.0, -1.6], [0.0, -1.6]], ControlKind::None),
        lane("s0", vec![[80.0, -80.0], [80.0, 0.0]], sig_axis1),
        lane("s0b", vec![[80.0, 0.0], [80.0, 80.0]], ControlKind::None),
    ];

    let junctions = vec![JunctionInput {
        signal_ids: vec!["sig-80-0".into()],
        centre: [80.0, 0.0],
        phase_offset: 0.0,
        orphan: false,
        axes: vec![
            AxisInput {
                bearing: 0.0,
                members: vec![MemberInput {
                    lane: 0,
                    highway: "residential".into(),
                    posted_mps: 11.0,
                    recorded_mps: None,
                    stop_offset_m: 6.5,
                    carriageway_half_m: Some(ROAD_HALF_W),
                }],
            },
            AxisInput {
                bearing: std::f64::consts::FRAC_PI_2,
                members: vec![MemberInput {
                    lane: 4,
                    highway: "residential".into(),
                    posted_mps: 11.0,
                    recorded_mps: None,
                    stop_offset_m: 6.5,
                    carriageway_half_m: Some(ROAD_HALF_W),
                }],
            },
        ],
        crossing_m: vec![7.5, 7.5],
        tile: None,
    }];

    let mk_end = || FootEndBuild {
        kerb_trim: 2.0,
        crossing_arc: 4.0,
        no_crossing: false,
        zebra_only: false,
    };
    let footways = vec![
        // fw 0: North sidewalk, block 1 (x: 0..80, z = -5.2)
        FootwayBuild {
            points: vec![[0.0, NORTH_SIDEWALK_Z], [80.0, NORTH_SIDEWALK_Z]],
            highway: "residential".into(),
            segment: "e0".into(),
            road_side: -1,
            node_keys: Some(["n-0-0".into(), "n-80-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(1), Some(1)],
            original_arc_start: None,
            ends: [mk_end(), mk_end()],
            tile: None,
        },
        // fw 1: South sidewalk, block 1 (x: 0..80, z = +5.2)
        FootwayBuild {
            points: vec![[0.0, SOUTH_SIDEWALK_Z], [80.0, SOUTH_SIDEWALK_Z]],
            highway: "residential".into(),
            segment: "e0".into(),
            road_side: 1,
            node_keys: Some(["n-0-0".into(), "n-80-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(0), Some(0)],
            original_arc_start: None,
            ends: [mk_end(), mk_end()],
            tile: None,
        },
        // fw 2: North sidewalk, block 2 (x: 80..160, z = -5.2)
        FootwayBuild {
            points: vec![[80.0, NORTH_SIDEWALK_Z], [160.0, NORTH_SIDEWALK_Z]],
            highway: "residential".into(),
            segment: "e1".into(),
            road_side: -1,
            node_keys: Some(["n-80-0".into(), "n-160-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(3), Some(3)],
            original_arc_start: None,
            ends: [mk_end(), mk_end()],
            tile: None,
        },
        // fw 3: South sidewalk, block 2 (x: 80..160, z = +5.2)
        FootwayBuild {
            points: vec![[80.0, SOUTH_SIDEWALK_Z], [160.0, SOUTH_SIDEWALK_Z]],
            highway: "residential".into(),
            segment: "e1".into(),
            road_side: 1,
            node_keys: Some(["n-80-0".into(), "n-160-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(2), Some(2)],
            original_arc_start: None,
            ends: [mk_end(), mk_end()],
            tile: None,
        },
    ];
    let foot_nodes = vec![
        FootNodeBuild { key: "n-0-0".into(), pos: [0.0, 0.0], signal: None },
        FootNodeBuild { key: "n-80-0".into(), pos: [80.0, 0.0], signal: Some(0) },
        FootNodeBuild { key: "n-160-0".into(), pos: [160.0, 0.0], signal: None },
    ];

    net.add(NetworkBuild {
        lanes,
        footways,
        foot_nodes,
        junctions,
        contain_walk_corners: true,
        ..Default::default()
    });
    net
}
