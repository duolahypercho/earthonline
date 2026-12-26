//! Deterministic unit & integration tests for the citywide NPC daily life,
//! routing, dynamic parking, walkable supermarket, social/hostility engine,
//! and backward compatibility when switches are off.

use std::sync::Arc;

use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};
use eo_data::{CaStandards, DataPaths};
use eo_sim::consts::FIXED_STEP_S;
use eo_sim::geom::LaneRole;
use eo_sim::life::{
    AgeGroup, Citizen, CitizenLeg, CitizenProfile, CompanionDog, DogMind, LifeSim, Occupation, OwnedVehicle,
    PedObstacle, RESIDENT_DOG_ID_BASE, RESIDENT_VEHICLE_ID_BASE, RESIDENT_WALKER_ID_BASE,
    ScheduleBlock, WealthTier,
};
use eo_sim::network::{
    ControlKind, FootEndBuild, FootNodeBuild, FootwayBuild, LaneBuild, Network, NetworkBuild,
};
use eo_sim::output::*;
use eo_sim::stalls::{ParkingDims, StallInput, StallKind, StallRegistry};
use eo_sim::region::{Focus, People, Region, RegionConfig};
use eo_sim::routing::{
    DEFAULT_MAX_EXPANSIONS, FootTransition, find_footway_route, find_lane_route,
    find_lane_route_between, nearest_footway,
};
use eo_sim::signals::{AxisInput, JunctionInput, MemberInput};
use eo_sim::social::{
    GrievanceKind, Personality, RelationKind, RelationshipEdge, SocialActorInput, SocialEngine,
    in_hearing_radius, in_vision_cone,
};
use eo_sim::standards::{SignalTiming, Standards};
use eo_sim::vehicles::Fleet;
use eo_sim::venues::{
    BAY_MARKET_BUILDING_ID, SmartSlotKind, VenueEvent, VenueRegistry, bay_market_layout,
};

fn load_timing() -> (Standards, SignalTiming) {
    let paths = DataPaths::discover().expect("discover repo paths");
    let standards = Standards::load(&paths).expect("load CA street standards");
    let timing = SignalTiming::from_standards(&standards).expect("signal timing");
    (standards, timing)
}

/// Build a small deterministic two-block city grid with a signalized intersection,
/// one-way & two-way streets, and connected sidewalks + legal crosswalks.
fn synthetic_city_network(timing: SignalTiming) -> Network {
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

    // Signalized intersection at (80, 0).
    // Route loop:
    //   L0: (0, 0) -> (80, 0)  [signalized approach on axis 0]
    //   L1: (80, 0) -> (160, 0)
    //   L2: (160, 0) -> (160, 80)
    //   L3: (160, 80) -> (80, 80)
    //   L4: (80, 80) -> (0, 80)
    //   L5: (0, 80) -> (0, 0)
    //   L6: (80, -80) -> (80, 0) [cross street axis 1]
    //   L7: (80, 0) -> (80, 80)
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
        lane("e0", vec![[0.0, 0.0], [80.0, 0.0]], sig_axis0),
        lane("e1", vec![[80.0, 0.0], [160.0, 0.0]], ControlKind::None),
        lane("s1", vec![[160.0, 0.0], [160.0, 80.0]], ControlKind::None),
        lane("w1", vec![[160.0, 80.0], [80.0, 80.0]], ControlKind::None),
        lane("w0", vec![[80.0, 80.0], [0.0, 80.0]], ControlKind::None),
        lane("n0", vec![[0.0, 80.0], [0.0, 0.0]], ControlKind::None),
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
                    carriageway_half_m: Some(4.0),
                }],
            },
            AxisInput {
                bearing: std::f64::consts::FRAC_PI_2,
                members: vec![MemberInput {
                    lane: 6,
                    highway: "residential".into(),
                    posted_mps: 11.0,
                    recorded_mps: None,
                    stop_offset_m: 6.5,
                    carriageway_half_m: Some(4.0),
                }],
            },
        ],
        crossing_m: vec![8.0, 8.0],
        tile: None,
    }];

    let mk_end = |no_crossing: bool| FootEndBuild {
        kerb_trim: 2.0,
        crossing_arc: 4.0,
        no_crossing,
        zebra_only: false,
    };
    let footways = vec![
        // North sidewalk along y = -5, x: 0..80 (fw 0) and x: 80..160 (fw 2)
        // South sidewalk along y = +5, x: 0..80 (fw 1) and x: 80..160 (fw 3)
        FootwayBuild {
            points: vec![[0.0, -5.0], [80.0, -5.0]],
            highway: "residential".into(),
            segment: "e0".into(),
            road_side: -1,
            node_keys: Some(["n-0-0".into(), "n-80-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(1), Some(1)],
            original_arc_start: None,
            ends: [mk_end(false), mk_end(false)],
            tile: None,
        },
        FootwayBuild {
            points: vec![[0.0, 5.0], [80.0, 5.0]],
            highway: "residential".into(),
            segment: "e0".into(),
            road_side: 1,
            node_keys: Some(["n-0-0".into(), "n-80-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(0), Some(0)],
            original_arc_start: None,
            ends: [mk_end(false), mk_end(false)],
            tile: None,
        },
        FootwayBuild {
            points: vec![[80.0, -5.0], [160.0, -5.0]],
            highway: "residential".into(),
            segment: "e1".into(),
            road_side: -1,
            node_keys: Some(["n-80-0".into(), "n-160-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(3), Some(3)],
            original_arc_start: None,
            ends: [mk_end(false), mk_end(false)],
            tile: None,
        },
        FootwayBuild {
            points: vec![[80.0, 5.0], [160.0, 5.0]],
            highway: "residential".into(),
            segment: "e1".into(),
            road_side: 1,
            node_keys: Some(["n-80-0".into(), "n-160-0".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(2), Some(2)],
            original_arc_start: None,
            ends: [mk_end(false), mk_end(false)],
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

#[test]
fn routing_astar_obeys_one_ways_and_legal_crossings_deterministically() {
    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);

    // 1. Lane A*: driving from e0 (x=15, z=0) to w0 (x=30, z=80) must obey one-way links around the block!
    let r1 = find_lane_route(&net, 0, 15.0, 4, 50.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS)
        .expect("lane route around one-way loop");
    let r2 = find_lane_route(&net, 0, 15.0, 4, 50.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS)
        .expect("deterministic replay");
    assert_eq!(r1.steps, r2.steps, "A* lane route must be bit-for-bit deterministic");
    assert!(r1.steps.len() >= 3, "must traverse multiple directed lanes: {:?}", r1.steps);
    // Verify every transition in the route is a legal, drivable link on the network.
    for pair in r1.steps.windows(2) {
        let from_lane = &net.lanes[pair[0].lane as usize];
        let link = &from_lane.links[pair[0].next_link as usize];
        assert!(link.drivable && link.legal, "route used illegal/non-drivable link");
        assert_eq!(link.to, pair[1].lane);
    }

    // 2. One-way refusal: reverse direction against one-way street (no return edge from s0 to north) fails cleanly.
    let no_way = find_lane_route(&net, 1, 10.0, 6, 40.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS);
    assert!(no_way.is_none(), "lane A* must never drive backwards down a one-way street");

    // 3. Footway A*: walking from north sidewalk (fw 0, x=20, z=-5) to south sidewalk (fw 3, x=140, z=5)
    // must use a legal street crossing transition.
    let fr1 = find_footway_route(&net, 0, 20.0, 3, 60.0, DEFAULT_MAX_EXPANSIONS)
        .expect("footway route with legal crossing");
    let fr2 = find_footway_route(&net, 0, 20.0, 3, 60.0, DEFAULT_MAX_EXPANSIONS)
        .expect("deterministic footway replay");
    assert_eq!(fr1.steps.len(), fr2.steps.len());
    assert!(
        fr1.steps.iter().any(|s| s.transition == FootTransition::Cross),
        "must cross street legally at junction: {:?}",
        fr1.steps
    );
    assert!(nearest_footway(&net, [20.0, -5.0], 10.0).is_some());
}

#[test]
fn parking_registry_enforces_ca_standards_and_zero_overlaps() {
    let (standards, timing) = load_timing();
    let dims = ParkingDims::from_standards(&standards).expect("read parking standards");
    let ca_dims = ParkingDims::from_ca_standards(&CaStandards::bundled().unwrap()).unwrap();
    assert_eq!(dims, ca_dims);
    // Verify California statutory metrics (never magic literals!).
    assert!((dims.hydrant_clearance_m - 4.572).abs() < 1e-3, "15 ft hydrant clearance");
    assert!((dims.crosswalk_daylighting_m - 6.096).abs() < 1e-3, "20 ft AB 413 daylighting");
    assert!((dims.signal_approach_m - 9.144).abs() < 1e-3, "30 ft signalized approach");

    let net = synthetic_city_network(timing);
    let mut reg = StallRegistry::new(dims);

    // Place a fire hydrant at mid-block (x=40, z=4.5) and verify synthesized stalls respect 15 ft clearance!
    let hydrant = [40.0, 4.5];
    let added = reg.synthesize_from_network(&net, &[hydrant]);
    assert!(added > 0, "should synthesize legal curb bays");
    assert!(reg.has_no_overlaps(), "synthesized stalls must never overlap");

    for st in reg.all() {
        let d_hydrant = (st.pos[0] - hydrant[0]).hypot(st.pos[1] - hydrant[1]);
        assert!(
            d_hydrant >= dims.hydrant_clearance_m + dims.curb_length_m * 0.5 - 1e-6,
            "stall {} violated 15 ft hydrant setback ({d_hydrant:.2} m)",
            st.id
        );
    }

    // Reserve/occupy/release exclusivity + static parked car skip set.
    let sid = reg.find_nearest_free([20.0, 5.0], 80.0, 4.6).expect("free stall");
    assert!(reg.reserve(sid, 100, 9001));
    assert!(!reg.reserve(sid, 101, 9002), "second citizen cannot steal reserved stall");
    assert!(reg.claimed_stall_ids().contains(&sid), "claimed set hides stall from static eo-props cars");
    assert!(reg.occupy(sid, 100, 9001));
    assert!(!reg.occupy(sid, 101, 9002));
    assert!(reg.release(sid, 100));
    assert!(!reg.claimed_stall_ids().contains(&sid));

    // Ingesting an overlapping stall from outside is rejected cleanly.
    let existing = reg.get(sid).unwrap().clone();
    let rejected = reg.ingest_stalls(
        &net,
        &[StallInput {
            stall_id: 999_999,
            pos: existing.pos,
            heading: existing.heading,
            length: existing.length,
            width: existing.width,
            kind: StallKind::CurbParallel,
            street_key: "overlap-test".into(),
        }],
    );
    assert_eq!(rejected, 0, "overlapping stall candidate must be refused");
    assert!(reg.has_no_overlaps());
}

#[test]
fn supermarket_venue_fifo_checkout_sliding_doors_and_queue_cut_grievance() {
    let mut venues = VenueRegistry::new();
    let vid = venues.register(bay_market_layout(1.0, 0.0));
    let v = venues.get_mut(vid).unwrap();
    assert_eq!(v.building_id, BAY_MARKET_BUILDING_ID);
    assert_eq!(v.checkout_lanes.len(), 3, "Bay Market has 3 checkout lanes");

    // Verify navmesh path from entrance to rear cooler exists cleanly.
    let cooler = v
        .slots
        .iter()
        .find(|s| s.kind == SmartSlotKind::ShelfBrowseSlot)
        .unwrap()
        .pos;
    let path = v.find_path(v.entrance_outside, cooler);
    assert!(path.len() >= 3, "aisle-respecting navmesh path should route via interior nodes");

    // Assign cashier and enqueue 3 shoppers into FIFO checkout lanes.
    assert!(v.assign_cashier(0, 1).is_some());
    let (l0, s0) = v.join_checkout_queue(10, 2, 10.0).unwrap();
    let (l1, _) = v.join_checkout_queue(11, 2, 10.0).unwrap();
    let (l2, _) = v.join_checkout_queue(12, 2, 10.0).unwrap();
    // 4th and 5th shoppers queue behind lane 0 in FIFO order!
    let (l3, _) = v.join_checkout_queue(13, 2, 10.0).unwrap();
    let (l4, _) = v.join_checkout_queue(14, 2, 5.0).unwrap();
    assert_eq!((l0, l1, l2, l3, l4), (0, 1, 2, 0, 1));
    assert_eq!(v.slots[s0 as usize].occupant, 10);

    // Enqueue a 6th shopper into lane 0 behind shopper 13, then simulate a rude queue cut!
    let (l5, _) = v.join_checkout_queue(15, 2, 10.0).unwrap();
    assert_eq!(l5, 2);
    let (l6, _) = v.join_checkout_queue(16, 2, 10.0).unwrap();
    assert_eq!(l6, 0);
    let (victim, cut_ev) = v.cut_checkout_queue(0, 16).expect("shopper 16 cuts ahead of 13");
    assert_eq!(victim, 13);
    assert!(matches!(cut_ev, VenueEvent::QueueCut { victim_id: 13, offender_id: 16, .. }));

    // Step venue with an actor right outside the entrance door -> sliding doors open & items scan!
    let door_pt = [v.door_center[0], v.door_center[2]];
    let mut events = Vec::new();
    for _ in 0..180 {
        v.step(0.1, &[door_pt], &mut events);
    }
    assert!(v.door_open > 0.95, "sliding doors must open on proximity: {}", v.door_open);
    assert!(
        events.iter().any(|e| matches!(e, VenueEvent::SlidingDoorOpened { .. })),
        "sliding door open audio event expected"
    );
    assert!(
        events.iter().any(|e| matches!(e, VenueEvent::ItemScanned { shopper_id: 10, .. })),
        "checkout scanner beep expected"
    );
    assert!(
        events.iter().any(|e| matches!(e, VenueEvent::ShopperCheckoutComplete { shopper_id: 10, .. })),
        "first shopper must complete checkout"
    );
    assert!(
        events.iter().any(|e| matches!(e, VenueEvent::ShopperCheckoutComplete { shopper_id: 16, .. })),
        "next shopper in FIFO queue must advance and complete checkout"
    );
}

#[test]
fn social_vision_hearing_friendly_chat_and_hostile_confrontation_with_bystander() {
    // 1. Vision cone (110 deg, 15 m) & hearing radius (18 m) checks.
    assert!(in_vision_cone([0.0, 0.0], 0.0, [0.0, 14.5]), "directly ahead within 15 m");
    assert!(!in_vision_cone([0.0, 0.0], 0.0, [0.0, 16.0]), "beyond 15 m");
    assert!(!in_vision_cone([0.0, 0.0], 0.0, [0.0, -5.0]), "behind observer");
    assert!(in_vision_cone([0.0, 0.0], 0.0, [7.0, 7.0]), "45 deg off-axis inside 55 deg half-FOV");
    assert!(!in_vision_cone([0.0, 0.0], 0.0, [10.0, 2.0]), "78 deg off-axis outside 55 deg half-FOV");
    assert!(in_hearing_radius([0.0, 0.0], [17.5, 0.0], 1.0));
    assert!(!in_hearing_radius([0.0, 0.0], [19.0, 0.0], 1.0));

    // 2. Friendly pair -> Greeting -> F-formation ChatTalk / ChatListen + smile + look-at!
    let mut eng = SocialEngine::new(42);
    eng.graph.set_edge(
        1,
        2,
        RelationshipEdge {
            affinity: 0.85,
            familiarity: 0.9,
            kind: RelationKind::Friend,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );
    let friendly_pers = Personality { sociability: 0.9, patience: 0.8, volatility: 0.1, punctuality: 0.5 };
    let actors = [
        SocialActorInput { citizen_id: 1, pos: [0.0, 0.0], y: 0.0, yaw: 0.0, busy_in_vehicle: false, personality: friendly_pers },
        SocialActorInput { citizen_id: 2, pos: [0.0, 2.5], y: 0.0, yaw: std::f64::consts::PI, busy_in_vehicle: false, personality: friendly_pers },
    ];
    let mut saw_greet = false;
    let mut saw_chat = false;
    for step in 0..120 {
        let dirs = eng.step(step as f64 * 0.1, 0.1, &actors, &[], None);
        let d1 = dirs[&1];
        let d2 = dirs[&2];
        if d1.state == SocialState::Greeting || d2.state == SocialState::Greeting {
            saw_greet = true;
            assert!(d1.expression.smile > 0.5);
            assert!(d1.look_at_weight > 0.8);
        }
        if matches!(d1.state, SocialState::ChatTalk | SocialState::ChatListen | SocialState::Laugh) {
            saw_chat = true;
            assert!(d1.hold_position && d2.hold_position, "friendly chat holds F-formation");
        }
    }
    assert!(saw_greet && saw_chat, "friendly pair must greet and converse");

    // 3. Hostile pair ("hate each other -> aware -> pissed off") + bystander reaction + angry aftermath!
    let mut host = SocialEngine::new(99);
    host.graph.set_edge(
        10,
        20,
        RelationshipEdge {
            affinity: -0.90,
            familiarity: 0.85,
            kind: RelationKind::Enemy,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );
    let volatile_pers = Personality { sociability: 0.3, patience: 0.15, volatility: 0.92, punctuality: 0.5 };
    let calm_pers = Personality { sociability: 0.5, patience: 0.7, volatility: 0.2, punctuality: 0.5 };
    let trio = [
        SocialActorInput { citizen_id: 10, pos: [0.0, 0.0], y: 0.0, yaw: 0.0, busy_in_vehicle: false, personality: volatile_pers },
        SocialActorInput { citizen_id: 20, pos: [0.0, 3.0], y: 0.0, yaw: std::f64::consts::PI, busy_in_vehicle: false, personality: volatile_pers },
        // Bystander 5 m away
        SocialActorInput { citizen_id: 30, pos: [4.5, 1.5], y: 0.0, yaw: 0.0, busy_in_vehicle: false, personality: calm_pers },
    ];

    let mut saw_glare = false;
    let mut saw_argue_turn_a = false;
    let mut saw_argue_turn_b = false;
    let mut saw_bystander = false;
    let mut saw_storm_off = false;
    for step in 0..320 {
        let t = step as f64 * 0.1;
        let dirs = host.step(t, 0.1, &trio, &[], None);
        let d10 = dirs[&10];
        let d20 = dirs[&20];
        let d30 = dirs[&30];
        if d10.state == SocialState::Glare {
            saw_glare = true;
            assert!(d10.expression.stare_lock, "instant glare locks gaze");
            assert!(d10.emotion.anger >= 0.65, "instant anger spike on spotting enemy");
            assert!(d10.expression.flush >= 0.45, "physiological anger flush");
        }
        if d10.state == SocialState::ArgueTalk && d20.state == SocialState::ArgueListen {
            saw_argue_turn_a = true;
            assert!(d10.audio_events & AUDIO_EVENT_ARGUE_SHOUT != 0);
            assert!(d10.expression.speaking > 0.8 && d10.expression.anger > 0.85);
        }
        if d20.state == SocialState::ArgueTalk && d10.state == SocialState::ArgueListen {
            saw_argue_turn_b = true;
        }
        if d30.state == SocialState::BystanderLook {
            saw_bystander = true;
            assert!(d30.look_at_weight > 0.35, "bystander turns head toward argument");
            assert!(d30.avoidance_shift_m.abs() > 0.1, "bystander widens passing clearance");
        }
        if d10.state == SocialState::StormOff && d20.state == SocialState::StormOff {
            saw_storm_off = true;
            assert!(d10.emotion.anger > 0.60, "lingering anger after confrontation");
            assert!(d10.speed_scale > 1.15, "storms off briskly");
        }
    }
    assert!(saw_glare, "hostile rivals must glare upon visual awareness");
    assert!(saw_argue_turn_a && saw_argue_turn_b, "heated confrontation must alternate speakers");
    assert!(saw_bystander, "nearby bystander must notice and steer clear");
    assert!(saw_storm_off, "rivals must storm off angrily afterward");

    // 4. Dynamic grievance from queue cutting turns strangers hostile immediately.
    host.trigger_grievance(100, 200, GrievanceKind::QueueCut);
    let edge = host.graph.get(100, 200).expect("grievance edge created");
    assert!(edge.effective_affinity() < -0.5, "queue cut creates strong hostility");
    assert!(host.emotion(100).anger > 0.6, "victim becomes pissed off");
}

#[test]
fn full_lifecycle_home_car_drive_park_supermarket_checkout_home_zero_red_entries() {
    let (standards, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut stalls = StallRegistry::new(dims);
    let added = stalls.synthesize_from_network(&net, &[]);
    assert!(added >= 6, "expected synthesized curb stalls");

    // Place a Home near (15, -5) and a walkable Supermarket near (130, 80) on the loop!
    let home_pos = [15.0, -5.0];
    let market_pos = [125.0, 85.0];
    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0,
            building_id: "home-1".into(),
            name: "Resident Home".into(),
            kind: PlaceKind::Home,
            door: DoorAnchor { pos: home_pos, normal: [0.0, 1.0] },
            centroid: [15.0, -10.0],
            residential_units: 1,
            storeys: 2,
            open_hours: [0.0, 24.0],
        },
        Place {
            id: 1,
            building_id: "test-market".into(),
            name: "Test Walkable Supermarket".into(),
            kind: PlaceKind::Supermarket,
            door: DoorAnchor { pos: market_pos, normal: [0.0, -1.0] },
            centroid: [125.0, 95.0],
            residential_units: 0,
            storeys: 1,
            open_hours: [7.0, 22.0],
        },
    ]));

    // Build a walkable supermarket venue right at `market_pos` (shifted Bay Market layout).
    let mut market_layout = bay_market_layout(1.0, 0.0);
    let shift_x = market_pos[0] - market_layout.entrance_outside[0];
    let shift_z = market_pos[1] - market_layout.entrance_outside[2];
    market_layout.building_id = "test-market".into();
    for p in [&mut market_layout.entrance_outside, &mut market_layout.entrance_inside, &mut market_layout.door_center] {
        p[0] += shift_x;
        p[2] += shift_z;
    }
    for s in &mut market_layout.slots {
        s.pos[0] += shift_x;
        s.pos[2] += shift_z;
    }
    for n in &mut market_layout.nav_nodes {
        n.pos[0] += shift_x;
        n.pos[2] += shift_z;
    }

    let mut venues = VenueRegistry::new();
    let vid = venues.register(market_layout);
    venues.get_mut(vid).unwrap().assign_cashier(0, 999);

    // Reserve resident's home curb stall near Home.
    let home_stall = stalls.find_nearest_free(home_pos, 45.0, 4.6).expect("home curb stall");
    let vehicle_id = RESIDENT_VEHICLE_ID_BASE + 1;
    assert!(stalls.occupy(home_stall, 1, vehicle_id));
    let st = stalls.get(home_stall).unwrap().clone();

    let mut life = LifeSim::new(777, places, stalls, venues);
    life.add_citizen(Citizen {
        id: 1,
        walker_id: RESIDENT_WALKER_ID_BASE + 1,
        home_place: 0,
        work_place: 0,
        favorite_supermarket: 1,
        favorite_cafe: 1,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: 0,
        hero_candidate: true,
        personality: Personality { sociability: 0.5, patience: 0.8, volatility: 0.2, punctuality: 0.9 },
        cruise_speed: 1.45,
        schedule: vec![
            ScheduleBlock { start_hour: 0.0, place_id: 0, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 10.0, place_id: 1, place_kind: PlaceKind::Supermarket, is_cashier_shift: false, is_dog_walk: false },
        ],
        active_block: 1,
        owned_car: Some(OwnedVehicle {
            vehicle_id,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: Some(home_stall),
            current_stall: Some(home_stall),
            pos: st.pos,
            heading: st.heading,
            speed: 0.0,
            travelled: 0.0,
            lane: st.lane,
            arc: st.lane_arc,
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: true,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::InsidePortal {
            place_id: 0,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        },
        materialized: true,
        pos: home_pos,
        y: f64::NAN,
        yaw: 0.0,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });

    assert!(life.dispatch_citizen_to(&net, 1, 1));

    let fleet = Fleet::default();
    let mut saw_unlock = false;
    let mut saw_enter_door_open = false;
    let mut saw_pull_out = false;
    let mut saw_driving = false;
    let mut saw_parking = false;
    let mut saw_exit_door_open = false;
    let mut saw_cart = false;
    let mut saw_checkout_beep = false;
    let mut saw_grocery_bag = false;
    let mut saw_enter_building = false;
    let mut saw_return_home = false;

    // Step up to 360 seconds of simulated time at fixed 60 Hz steps (with focus tracking citizen 1!).
    let mut buf = AgentBuffer::default();
    for step in 0..(360 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let focus = life.citizens[0].pos;
        life.step(&net, &fleet, focus, 10.5, time, FIXED_STEP_S, &[]);

        buf.vehicles.clear();
        buf.walkers.clear();
        buf.npc_rich.clear();
        buf.vehicle_rich.clear();
        life.write_output(&mut buf, [0.0, 0.0]);

        // Invariant: NEVER emit a standing walker AND a seated driver for the same citizen on the same frame!
        if let Some(vr) = buf.vehicle_rich.first() {
            let has_seated = vr.seated_driver_citizen_id == 1;
            let has_standing = buf.walkers.iter().any(|w| w.id == RESIDENT_WALKER_ID_BASE + 1);
            assert!(
                !(has_seated && has_standing),
                "duplicate twin bug on step {step}: both seated driver and standing walker emitted!"
            );
            if vr.lock_flash {
                saw_unlock = true;
            }
            if vr.driver_door_open > 0.7 && matches!(life.citizens[0].leg, CitizenLeg::EnterCar { .. }) {
                saw_enter_door_open = true;
            }
            if vr.driver_door_open > 0.7 && matches!(life.citizens[0].leg, CitizenLeg::ExitCar { .. }) {
                saw_exit_door_open = true;
            }
        }
        if matches!(life.citizens[0].leg, CitizenLeg::PullOutCar { .. }) {
            saw_pull_out = true;
        }
        if matches!(life.citizens[0].leg, CitizenLeg::EnterBuilding { .. }) {
            saw_enter_building = true;
        }
        if let Some(nr) = buf.npc_rich.first() {
            if nr.car_access == CarAccessPhase::Driving {
                saw_driving = true;
            }
            if nr.car_access == CarAccessPhase::ParkCar {
                saw_parking = true;
            }
            if nr.held_prop == HeldPropKind::ShoppingCart {
                saw_cart = true;
            }
            if nr.audio_events & AUDIO_EVENT_CHECKOUT_BEEP != 0 {
                saw_checkout_beep = true;
            }
            if nr.held_prop == HeldPropKind::GroceryBag {
                saw_grocery_bag = true;
            }
        }

        if saw_grocery_bag {
            if let CitizenLeg::InsidePortal { place_id: 0, .. } = life.citizens[0].leg {
                saw_return_home = true;
                break;
            }
        }
    }

    assert!(saw_unlock, "expected keyfob unlock flash");
    assert!(saw_enter_door_open, "expected driver door opening on EnterCar");
    assert!(saw_pull_out, "expected smooth PullOutCar from curb stall into lane");
    assert!(saw_driving, "expected A* driving leg on network");
    assert!(saw_parking, "expected smooth ParkCar into free stall");
    assert!(saw_exit_door_open, "expected driver door opening on ExitCar");
    assert!(saw_cart, "expected shopping cart inside walkable supermarket");
    assert!(saw_checkout_beep, "expected checkout scanner beep");
    assert!(saw_grocery_bag, "expected grocery bag after checkout");
    assert!(saw_enter_building, "expected doorway pause EnterBuilding before entering Home");
    assert!(saw_return_home, "expected citizen to complete full trip back Home");
    assert_eq!(life.stats.red_entries, 0, "ZERO red-light entries allowed");
    assert_eq!(life.stats.starts_outside_walk, 0, "ZERO crosswalk violations allowed");
    assert_eq!(life.stats.teleports_detected, 0, "ZERO teleports during continuous follow");
    assert!(life.stalls.has_no_overlaps(), "ZERO parking stall overlaps");
}

#[test]
fn rain_deploys_umbrellas_and_switches_off_is_bit_identical_to_baseline() {
    let paths = DataPaths::discover().unwrap();
    let (net, _oracle) = eo_sim::window_network(&paths).unwrap();
    let focus = Focus { x: 0.0, z: 0.0, yaw: 0.0 };

    // 1. Default `medium` (all new switches OFF): life is None, side-channels empty, deterministic!
    let cfg_off = RegionConfig::game_default(42);
    assert!(!cfg_off.rich_life_enabled());
    let mut r_a = Region::new(&net, 0, cfg_off, focus);
    let mut r_b = Region::new(&net, 0, cfg_off, focus);
    assert!(r_a.life.is_none());
    for s in 1..=60 {
        let t = s as f64 * FIXED_STEP_S;
        r_a.step(&net, t, FIXED_STEP_S);
        r_b.step(&net, t, FIXED_STEP_S);
    }
    assert!(r_a.life.is_none(), "life must stay None when switches are off");
    assert!(r_a.out.npc_rich.is_empty(), "npc_rich must stay empty on medium default");
    assert!(r_a.out.vehicle_rich.is_empty(), "vehicle_rich must stay empty on medium default");
    assert_eq!(r_a.out.vehicles, r_b.out.vehicles, "vehicles bit-identical");
    assert_eq!(r_a.out.walkers, r_b.out.walkers, "walkers bit-identical");

    // 2. Real SF window_network lane A* route succeeds and is deterministic.
    let mut drivable: Vec<u32> = net.alive_lanes().filter(|&l| net.lanes[l as usize].length > 15.0).collect();
    drivable.sort_unstable();
    let a_pt = net.lanes[drivable[0] as usize].pts[0];
    let b_pt = net.lanes[drivable[drivable.len() / 2] as usize].pts[0];
    let r1 = find_lane_route_between(&net, a_pt, b_pt, 25.0, 4.6, 1.9);
    let r2 = find_lane_route_between(&net, a_pt, b_pt, 25.0, 4.6, 1.9);
    assert_eq!(r1.as_ref().map(|r| &r.steps), r2.as_ref().map(|r| &r.steps));

    // 3. Rain intensity > 0.15 with `--npc-social` equips umbrellas on outdoor walkers!
    let mut cfg_rain = RegionConfig::game_default(42);
    cfg_rain.npc_social = true;
    cfg_rain.rain_intensity = 0.7;
    cfg_rain.people = People::Pool(12);
    let mut r_rain = Region::new(&net, 0, cfg_rain, focus);
    let mut r_rain2 = Region::new(&net, 0, cfg_rain, focus);
    for s in 1..=20 {
        let t = s as f64 * FIXED_STEP_S;
        r_rain.step(&net, t, FIXED_STEP_S);
        r_rain2.step(&net, t, FIXED_STEP_S);
    }
    assert!(!r_rain.out.npc_rich.is_empty(), "rich side-channel populated when npc_social enabled");
    assert!(
        r_rain.out.npc_rich.iter().any(|n| n.held_prop == HeldPropKind::Umbrella && n.activity_hint == NpcActivityHint::UmbrellaWalk),
        "rainy outdoor walkers must deploy umbrellas"
    );
    assert_eq!(
        format!("{:?}", r_rain.out.npc_rich),
        format!("{:?}", r_rain2.out.npc_rich),
        "rich side-channel must be bit-for-bit deterministic (including NaN sentinels)"
    );
}

#[test]
fn real_sf_bay_market_neighborhood_residents_and_parking_invariants() {
    let paths = DataPaths::discover().unwrap();
    let places = Arc::new(PlaceIndex::load_from_paths(&paths).unwrap());
    let bm_places = places.by_building(BAY_MARKET_BUILDING_ID);
    assert!(!bm_places.is_empty(), "Bay Market building 79377222 must exist in SF PlaceIndex");
    let bm_pos = places.get(bm_places[0]).unwrap().door.pos;

    let src = eo_sim::native::load(&paths).unwrap();
    let tiles = eo_sim::native::tiles_around(bm_pos[0], bm_pos[1], 450.0);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));

    let run_once = || {
        let dims = ParkingDims::bundled().unwrap();
        let mut stalls = StallRegistry::new(dims);
        stalls.synthesize_from_network(&net, &[]);
        let mut venues = VenueRegistry::new();
        venues.register(bay_market_layout(eo_data::groundscale::scale(), 0.0));

        let mut cfg = RegionConfig::game_default(12345);
        cfg.hour = 16.99; // Crosses 17:00 supermarket/evening transition!
        cfg.npc_routines = true;
        cfg.npc_vehicles = true;
        cfg.npc_social = true;
        cfg.supermarket = true;

        let mut region = Region::new(&net, 0, cfg, Focus { x: bm_pos[0], z: bm_pos[1], yaw: 0.0 });
        region.enable_life(&net, Arc::clone(&places), stalls, venues, 24);
        for s in 1..=240 {
            region.step(&net, s as f64 * FIXED_STEP_S, FIXED_STEP_S);
        }
        region
    };

    let r1 = run_once();
    let r2 = run_once();
    let life = r1.life.as_ref().expect("life enabled");

    assert_eq!(life.citizens.len(), 24);
    assert!(life.stalls.len() > 20, "real SF streets around 2nd & Howard should have legal curb stalls");
    assert!(life.stalls.has_no_overlaps(), "real SF parking stalls must have zero overlaps");
    assert!(
        r1.claimed_parking_stalls().is_some_and(|s| !s.is_empty()),
        "resident cars must claim stalls so static parked cars skip them"
    );
    assert!(!r1.out.npc_rich.is_empty(), "rich NPC states emitted in real SF");
    assert!(!r1.out.vehicle_rich.is_empty(), "rich vehicle states emitted in real SF");
    assert_eq!(life.stats.red_entries, 0, "ZERO red-light entries in real SF");
    assert_eq!(life.stats.starts_outside_walk, 0, "ZERO crosswalk violations in real SF");
    assert_eq!(life.stats.teleports_detected, 0, "ZERO teleports in real SF");
    assert_eq!(
        format!("{:?}", r1.out.npc_rich),
        format!("{:?}", r2.out.npc_rich),
        "real SF life simulation must be deterministic"
    );
    assert_eq!(
        format!("{:?}", r1.out.vehicle_rich),
        format!("{:?}", r2.out.vehicle_rich),
        "real SF vehicle rich state must be deterministic"
    );
}

#[test]
fn bay_market_slots_and_navmesh_clear_all_provenance_colliders() {
    let paths = DataPaths::discover().unwrap();
    let prov_path = paths.repo_root.join("public/assets/buildings/supermarket/bay-market.provenance.json");
    if !prov_path.is_file() {
        return;
    }
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&prov_path).unwrap()).unwrap();
    let boxes: Vec<([f64; 3], [f64; 3])> = raw["boxes"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|b| {
            let lo = b.get(0)?.as_array()?;
            let hi = b.get(1)?.as_array()?;
            let a = [lo[0].as_f64()?, lo[1].as_f64()?, lo[2].as_f64()?];
            let c = [hi[0].as_f64()?, hi[1].as_f64()?, hi[2].as_f64()?];
            // Skip floor slab (`y_max <= 0.05`).
            (c[1] > 0.05).then_some((a, c))
        })
        .collect();
    assert!(!boxes.is_empty(), "expected solid Bay Market fixture colliders");

    // Inverse local transform of `bay_market_layout(1.0, 0.0)`:
    // origin = r1 = (1840.7, -971.0), across = (r2 - r1)/24, back = (r0 - r1)/24.
    let r0 = [1823.7_f64, -988.0];
    let r1 = [1840.7_f64, -971.0];
    let r2 = [1823.6_f64, -954.2];
    let ax = (r2[0] - r1[0]) / 24.0;
    let az = (r2[1] - r1[1]) / 24.0;
    let bx = (r0[0] - r1[0]) / 24.0;
    let bz = (r0[1] - r1[1]) / 24.0;
    let det = ax * bz - az * bx;
    let to_local = |w: [f64; 3]| -> [f64; 2] {
        let dx = w[0] - r1[0];
        let dz = w[2] - r1[1];
        [(dx * bz - dz * bx) / det, (ax * dz - az * dx) / det]
    };

    let dist_pt_aabb = |p: [f64; 2], lo: [f64; 3], hi: [f64; 3]| -> f64 {
        let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
        let dz = (lo[2] - p[1]).max(0.0).max(p[1] - hi[2]);
        dx.hypot(dz)
    };

    let layout = bay_market_layout(1.0, 0.0);
    let min_clearance = 0.30;

    // 1. Every Smart-Object slot must clear every solid collider by >= 0.30 m.
    for (si, slot) in layout.slots.iter().enumerate() {
        let lp = to_local(slot.pos);
        for (bi, &(lo, hi)) in boxes.iter().enumerate() {
            let d = dist_pt_aabb(lp, lo, hi);
            assert!(
                d >= min_clearance,
                "Bay Market slot #{si} ({:?}) at local ({:.2}, {:.2}) violates clearance to box #{bi} [{:.2}..{:.2}]x[{:.2}..{:.2}] (d={:.3} m < {min_clearance})",
                slot.kind, lp[0], lp[1], lo[0], hi[0], lo[2], hi[2], d
            );
        }
    }

    // 2. Every navmesh node & edge sample must clear every solid collider by >= 0.30 m.
    for (ni, node) in layout.nav_nodes.iter().enumerate() {
        let lp = to_local(node.pos);
        for (bi, &(lo, hi)) in boxes.iter().enumerate() {
            let d = dist_pt_aabb(lp, lo, hi);
            assert!(
                d >= min_clearance,
                "Bay Market nav node #{ni} at local ({:.2}, {:.2}) violates clearance to box #{bi} (d={:.3} m)",
                lp[0], lp[1], d
            );
        }
    }
    for &(a, b) in &layout.nav_edges {
        let pa = to_local(layout.nav_nodes[a].pos);
        let pb = to_local(layout.nav_nodes[b].pos);
        let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
        let samples = (len / 0.15).ceil().max(2.0) as usize;
        for k in 0..=samples {
            let t = k as f64 / samples as f64;
            let p = [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t];
            for (bi, &(lo, hi)) in boxes.iter().enumerate() {
                let d = dist_pt_aabb(p, lo, hi);
                assert!(
                    d >= min_clearance,
                    "Bay Market nav edge {a}->{b} sample ({:.2}, {:.2}) clips box #{bi} [{:.2}..{:.2}]x[{:.2}..{:.2}] (d={:.3} m < {min_clearance})",
                    p[0], p[1], lo[0], hi[0], lo[2], hi[2], d
                );
            }
        }
    }
}

#[test]
fn short_connector_footway_crossing_never_panics_on_inverted_kerb_trim() {
    let (_std, timing) = load_timing();
    let mut net = Network::new(timing);
    // Exact reproduction of real SF short connector footway where
    // `ends[0].kerb_trim + ends[1].kerb_trim > length` (min = 5.715 > max = 0.6005915237286912).
    let short_len = 5.715 + 0.6005915237286912;
    let footways = vec![
        FootwayBuild {
            points: vec![[0.0, -5.0], [40.0, -5.0]],
            highway: "secondary".into(),
            segment: "s0".into(),
            road_side: -1,
            node_keys: Some(["n0".into(), "n1".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(1), Some(1)],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 2.0, crossing_arc: 4.0, no_crossing: false, zebra_only: false },
                FootEndBuild { kerb_trim: 2.0, crossing_arc: 4.0, no_crossing: false, zebra_only: false },
            ],
            tile: None,
        },
        FootwayBuild {
            points: vec![[0.0, 5.0], [short_len, 5.0]],
            highway: "secondary".into(),
            segment: "s0".into(),
            road_side: 1,
            node_keys: Some(["n0".into(), "n2".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(0), Some(2)],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 5.715, crossing_arc: 5.715, no_crossing: false, zebra_only: false },
                FootEndBuild { kerb_trim: 5.715, crossing_arc: 5.715, no_crossing: false, zebra_only: false },
            ],
            tile: None,
        },
        FootwayBuild {
            points: vec![[short_len, 12.0], [short_len + 0.05, 12.0]],
            highway: "residential".into(),
            segment: "s1".into(),
            road_side: -1,
            node_keys: Some(["n2".into(), "n3".into()]),
            normal: [0.0, 1.0],
            cross_index: [Some(1), None],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 5.715, crossing_arc: 5.715, no_crossing: false, zebra_only: false },
                FootEndBuild { kerb_trim: 5.715, crossing_arc: 5.715, no_crossing: false, zebra_only: false },
            ],
            tile: None,
        },
    ];
    let junctions = vec![JunctionInput {
        signal_ids: vec!["sig-n0".into()],
        centre: [0.0, 0.0],
        phase_offset: 0.0,
        orphan: false,
        axes: vec![AxisInput {
            bearing: 0.0,
            members: vec![],
        }],
        crossing_m: vec![10.0],
        tile: None,
    }];
    let foot_nodes = vec![
        FootNodeBuild { key: "n0".into(), pos: [0.0, 0.0], signal: Some(0) },
        FootNodeBuild { key: "n1".into(), pos: [40.0, 0.0], signal: None },
        FootNodeBuild { key: "n2".into(), pos: [short_len, 0.0], signal: Some(0) },
        FootNodeBuild { key: "n3".into(), pos: [short_len + 0.05, 12.0], signal: None },
    ];
    net.add(NetworkBuild {
        lanes: vec![],
        junctions,
        footways,
        foot_nodes,
        contain_walk_corners: true,
        ..Default::default()
    });

    // Crossing from normal footway onto short inverted-trim connector and back must never panic.
    let route = find_footway_route(&net, 0, 20.0, 1, 3.0, DEFAULT_MAX_EXPANSIONS)
        .expect("crossing route onto short connector must succeed");
    assert!(route.steps.iter().any(|s| s.transition == FootTransition::Cross));
    for step in &route.steps {
        let fw = &net.footways[step.footway as usize];
        assert!(step.enter_arc.is_finite() && step.enter_arc >= 0.0 && step.enter_arc <= fw.length);
        assert!(step.exit_arc.is_finite() && step.exit_arc >= 0.0 && step.exit_arc <= fw.length);
    }

    let rev = find_footway_route(&net, 1, 3.0, 0, 20.0, DEFAULT_MAX_EXPANSIONS)
        .expect("reverse crossing route from short connector must succeed");
    for step in &rev.steps {
        let fw = &net.footways[step.footway as usize];
        assert!(step.enter_arc.is_finite() && step.enter_arc >= 0.0 && step.enter_arc <= fw.length);
        assert!(step.exit_arc.is_finite() && step.exit_arc >= 0.0 && step.exit_arc <= fw.length);
    }

    // Crossing through onto an ultra-short 0.05 m connector must also stay finite and panic-free.
    if let Some(deep) = find_footway_route(&net, 0, 20.0, 2, 0.02, DEFAULT_MAX_EXPANSIONS) {
        for step in &deep.steps {
            let fw = &net.footways[step.footway as usize];
            assert!(step.enter_arc.is_finite() && step.enter_arc >= 0.0 && step.enter_arc <= fw.length);
            assert!(step.exit_arc.is_finite() && step.exit_arc >= 0.0 && step.exit_arc <= fw.length);
        }
    }

    // `nearest_footway` snapping onto the short connector must clamp cleanly to its midpoint.
    let snapped = nearest_footway(&net, [3.0, 5.0], 10.0).expect("snap to short connector");
    assert_eq!(snapped.footway, 1);
    assert!(snapped.arc.is_finite() && (snapped.arc - 0.5 * short_len).abs() < 1e-6);

    // Also sweep real SF downtown footways around Financial District / Market St where
    // clipped short connectors occur and verify crossing routing never panics.
    let paths = DataPaths::discover().unwrap();
    let src = eo_sim::native::load(&paths).unwrap();
    let tiles = eo_sim::native::tiles_around(1840.0, -971.0, 900.0);
    let mut sf_net = Network::new(src.timing.clone());
    sf_net.add(src.build(&tiles));
    let mut checked_inverted = 0usize;
    for (fid, fw) in sf_net.footways.iter().enumerate() {
        if !fw.alive || fw.pts.len() < 2 {
            continue;
        }
        if fw.ends[0].kerb_trim + fw.ends[1].kerb_trim > fw.length {
            for &near in &fw.cross {
                if near != eo_sim::network::NONE && sf_net.footways[near as usize].alive {
                    let near_len = sf_net.footways[near as usize].length;
                    let _ = find_footway_route(&sf_net, near, near_len * 0.5, fid as u32, fw.length * 0.5, 512);
                    let _ = find_footway_route(&sf_net, fid as u32, fw.length * 0.5, near, near_len * 0.5, 512);
                    checked_inverted += 1;
                }
            }
            if checked_inverted >= 32 {
                break;
            }
        }
    }
    // Even if this neighborhood happens to have 0 inverted connectors, synthetic case above ran;
    // when real SF inverted connectors exist here, we exercised them directly without panic.
    let _ = checked_inverted;
}

#[test]
fn head_on_walking_sidesteps_without_overlapping() {
    let (standards, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let stalls = StallRegistry::new(dims);
    let venues = VenueRegistry::new();

    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0,
            building_id: "west-door".into(),
            name: "West".into(),
            kind: PlaceKind::Home,
            door: DoorAnchor { pos: [10.0, -5.0], normal: [0.0, 1.0] },
            centroid: [10.0, -9.0],
            residential_units: 1,
            storeys: 2,
            open_hours: [0.0, 24.0],
        },
        Place {
            id: 1,
            building_id: "east-door".into(),
            name: "East".into(),
            kind: PlaceKind::Cafe,
            door: DoorAnchor { pos: [60.0, -5.0], normal: [0.0, 1.0] },
            centroid: [60.0, -9.0],
            residential_units: 0,
            storeys: 1,
            open_hours: [6.0, 22.0],
        },
    ]));

    let mut life = LifeSim::new(55, places, stalls, venues);
    life.enable_vehicles = false;
    life.enable_social = false;

    let mk_walker = |id: u32, start: [f64; 2], home: u32| Citizen {
        id,
        walker_id: RESIDENT_WALKER_ID_BASE + id,
        home_place: home,
        work_place: 1 - home,
        favorite_supermarket: 1,
        favorite_cafe: 1,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: true,
        personality: Personality::for_citizen(id, 55),
        cruise_speed: 1.4,
        schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: home, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
        active_block: 0,
        owned_car: None,
        leg: CitizenLeg::InsidePortal { place_id: home, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.0 },
        materialized: true,
        pos: start,
        y: f64::NAN,
        yaw: 0.0,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    };

    life.add_citizen(mk_walker(1, [10.0, -5.0], 0));
    life.add_citizen(mk_walker(2, [60.0, -5.0], 1));
    assert!(life.dispatch_citizen_to(&net, 1, 1));
    assert!(life.dispatch_citizen_to(&net, 2, 0));

    let fleet = Fleet::default();
    let mut min_dist = f64::INFINITY;
    let mut passed_each_other = false;
    for step in 0..(60 * 60) {
        let t = step as f64 * FIXED_STEP_S;
        life.step(&net, &fleet, [35.0, -5.0], 12.0, t, FIXED_STEP_S, &[]);
        let a = life.citizens[0].pos;
        let b = life.citizens[1].pos;
        let d = (a[0] - b[0]).hypot(a[1] - b[1]);
        min_dist = min_dist.min(d);
        if a[0] > b[0] + 2.0 {
            passed_each_other = true;
        }
    }

    assert!(passed_each_other, "head-on walkers must cleanly pass each other");
    assert!(
        min_dist >= 0.50,
        "head-on walkers must never overlap (min separation was {min_dist:.3} m < 0.50 m)"
    );
}

#[test]
fn resident_driver_brakes_for_crosswalk_pedestrian_and_player_vehicle() {
    let (standards, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut stalls = StallRegistry::new(dims);
    stalls.synthesize_from_network(&net, &[]);
    let venues = VenueRegistry::new();

    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0,
            building_id: "h0".into(),
            name: "Home".into(),
            kind: PlaceKind::Home,
            door: DoorAnchor { pos: [10.0, -5.0], normal: [0.0, 1.0] },
            centroid: [10.0, -9.0],
            residential_units: 1,
            storeys: 2,
            open_hours: [0.0, 24.0],
        },
        Place {
            id: 1,
            building_id: "w0".into(),
            name: "Work".into(),
            kind: PlaceKind::Workplace,
            door: DoorAnchor { pos: [145.0, -5.0], normal: [0.0, 1.0] },
            centroid: [145.0, -9.0],
            residential_units: 0,
            storeys: 3,
            open_hours: [8.0, 18.0],
        },
    ]));

    let route = find_lane_route(&net, 0, 5.0, 1, 60.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).unwrap();
    let mut life = LifeSim::new(88, places, stalls, venues);
    let (x0, z0, yaw0) = (5.0, 0.0, std::f64::consts::FRAC_PI_2);
    life.add_citizen(Citizen {
        id: 1,
        walker_id: RESIDENT_WALKER_ID_BASE + 1,
        home_place: 0,
        work_place: 1,
        favorite_supermarket: 1,
        favorite_cafe: 1,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: true,
        personality: Personality::for_citizen(1, 88),
        cruise_speed: 1.4,
        schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: 1, place_kind: PlaceKind::Workplace, is_cashier_shift: false, is_dog_walk: false }],
        active_block: 0,
        owned_car: Some(OwnedVehicle {
            vehicle_id: RESIDENT_VEHICLE_ID_BASE + 1,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [x0, z0],
            heading: yaw0,
            speed: 8.0,
            travelled: 0.0,
            lane: 0,
            arc: 5.0,
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::Driving { dest_place: 1, dest_stall: None, route, step_idx: 0 },
        materialized: true,
        pos: [x0, z0],
        y: f64::NAN,
        yaw: yaw0,
        speed: 8.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });

    // Place a standing pedestrian directly in the driving lane at x=30, z=0!
    let blocker = [PedObstacle { id: 9999, pos: [30.0, 0.0], vel: [0.0, 0.0], radius: 0.4, is_player: true }];
    let fleet = Fleet::default();
    for step in 0..(12 * 60) {
        life.step_with_world(&net, &fleet, [30.0, 0.0], 10.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[], &blocker, None);
    }
    let car = life.citizens[0].owned_car.as_ref().unwrap();
    assert!(car.speed < 0.1, "resident car must stop for pedestrian ahead (speed={:.2})", car.speed);
    assert!(
        car.pos[0] < 30.0 - 2.0,
        "resident car must stop cleanly before hitting pedestrian (x={:.2} vs ped x=30.0)",
        car.pos[0]
    );
}

#[test]
fn car_theft_and_carjacking_ejects_driver_alerts_witnesses_and_walks_home() {
    let (standards, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut stalls = StallRegistry::new(dims);
    stalls.synthesize_from_network(&net, &[]);
    let venues = VenueRegistry::new();

    let home_pos = [15.0, -5.0];
    let places = Arc::new(PlaceIndex::from_places(vec![Place {
        id: 0,
        building_id: "h0".into(),
        name: "Home".into(),
        kind: PlaceKind::Home,
        door: DoorAnchor { pos: home_pos, normal: [0.0, 1.0] },
        centroid: [15.0, -10.0],
        residential_units: 1,
        storeys: 2,
        open_hours: [0.0, 24.0],
    }]));

    let stall_id = stalls.find_nearest_free(home_pos, 40.0, 4.6).unwrap();
    let vid1 = RESIDENT_VEHICLE_ID_BASE + 1;
    let vid2 = RESIDENT_VEHICLE_ID_BASE + 2;
    assert!(stalls.occupy(stall_id, 1, vid1));
    let st = stalls.get(stall_id).unwrap().clone();
    let route = find_lane_route(&net, 0, 10.0, 1, 50.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).unwrap();

    let mut life = LifeSim::new(321, places, stalls, venues);
    // Citizen 1: standing next to their parked car.
    life.add_citizen(Citizen {
        id: 1,
        walker_id: RESIDENT_WALKER_ID_BASE + 1,
        home_place: 0,
        work_place: 0,
        favorite_supermarket: 0,
        favorite_cafe: 0,
        profile: CitizenProfile { wealth: WealthTier::Affluent, occupation: Occupation::Executive, ..Default::default() },
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: true,
        personality: Personality { sociability: 0.4, patience: 0.2, volatility: 0.85, punctuality: 0.8 },
        cruise_speed: 1.4,
        schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: 0, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
        active_block: 0,
        owned_car: Some(OwnedVehicle {
            vehicle_id: vid1,
            kind: 0,
            body_hint: VehicleBodyHint::ExoticCoupe,
            len: 4.6,
            wid: 1.9,
            home_stall: Some(stall_id),
            current_stall: Some(stall_id),
            pos: st.pos,
            heading: st.heading,
            speed: 0.0,
            travelled: 0.0,
            lane: st.lane,
            arc: st.lane_arc,
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: true,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::Walking {
            goal: [40.0, -5.0],
            purpose: eo_sim::life::WalkPurpose::Stroll,
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        },
        materialized: true,
        pos: [st.pos[0] + 3.0, st.pos[1] - 3.0],
        y: f64::NAN,
        yaw: 0.0,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });
    // Citizen 2: actively driving a car (carjack target).
    life.add_citizen(Citizen {
        id: 2,
        walker_id: RESIDENT_WALKER_ID_BASE + 2,
        home_place: 0,
        work_place: 0,
        favorite_supermarket: 0,
        favorite_cafe: 0,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: true,
        personality: Personality { sociability: 0.5, patience: 0.7, volatility: 0.15, punctuality: 0.7 },
        cruise_speed: 1.4,
        schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: 0, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
        active_block: 0,
        owned_car: Some(OwnedVehicle {
            vehicle_id: vid2,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [25.0, 0.0],
            heading: std::f64::consts::FRAC_PI_2,
            speed: 2.0,
            travelled: 0.0,
            lane: 0,
            arc: 25.0,
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::Driving { dest_place: 0, dest_stall: None, route, step_idx: 0 },
        materialized: true,
        pos: [25.0, 0.0],
        y: f64::NAN,
        yaw: std::f64::consts::FRAC_PI_2,
        speed: 2.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });
    // Citizen 3: nearby witness on sidewalk.
    life.add_citizen(Citizen {
        id: 3,
        walker_id: RESIDENT_WALKER_ID_BASE + 3,
        home_place: 0,
        work_place: 0,
        favorite_supermarket: 0,
        favorite_cafe: 0,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: false,
        personality: Personality::for_citizen(3, 321),
        cruise_speed: 1.3,
        schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: 0, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
        active_block: 0,
        owned_car: None,
        leg: CitizenLeg::Walking {
            goal: [35.0, -5.0],
            purpose: eo_sim::life::WalkPurpose::Stroll,
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        },
        materialized: true,
        pos: [st.pos[0] + 6.0, st.pos[1] - 4.0],
        y: f64::NAN,
        yaw: 0.0,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });

    // 1. Steal parked car vid1!
    let out1 = life.steal_vehicle(vid1, [st.pos[0], 0.0, st.pos[1]], 1.0).expect("steal parked car");
    assert!(!out1.was_occupied);
    assert!(out1.owner_confronts, "volatile nearby owner should confront thief");
    assert!(out1.witnesses_alerted >= 1, "nearby witness must be alerted");
    assert!(life.citizens[0].owned_car.is_none(), "stolen car stripped from owner");
    assert!(!life.stalls.claimed_stall_ids().contains(&stall_id), "stall freed after theft");
    assert!(matches!(life.citizens[0].leg, CitizenLeg::ReactingToCrime { confront: true, .. }));

    // 2. Carjack driving car vid2!
    let out2 = life.steal_vehicle(vid2, [25.0, 0.0, 0.0], 2.0).expect("carjack occupied car");
    assert!(out2.was_occupied);
    assert!(!out2.owner_confronts, "calm carjacked driver panics & flees");
    assert!(life.citizens[1].owned_car.is_none());
    assert!(matches!(life.citizens[1].leg, CitizenLeg::ReactingToCrime { confront: false, .. }));
    assert_eq!(life.stats.cars_stolen, 2);

    // 3. Step forward -> stranded owners finish reacting and walk back Home!
    let fleet = Fleet::default();
    for step in 0..(45 * 60) {
        life.step(&net, &fleet, [20.0, 0.0], 12.0, 2.0 + step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
    }
    assert!(
        matches!(life.citizens[0].leg, CitizenLeg::Walking { .. } | CitizenLeg::EnterBuilding { .. } | CitizenLeg::InsidePortal { place_id: 0, .. }),
        "stranded owner 1 should walk home after crime reaction, got {:?}",
        life.citizens[0].leg
    );

    // 4. Player bump triggers anger reaction!
    life.bump_walker(RESIDENT_WALKER_ID_BASE + 3, [20.0, 0.0, -5.0], 3.8, 50.0);
    assert_eq!(life.stats.player_bumps, 1);
    assert!(life.social.emotion(3).anger >= 0.4, "bumped NPC must get annoyed/angry");
}

#[test]
fn deep_citizen_profiles_wealth_schools_kids_and_companion_dogs() {
    let paths = DataPaths::discover().unwrap();
    let places = Arc::new(PlaceIndex::load_from_paths(&paths).unwrap());
    let bm_pos = places.get(places.by_building(BAY_MARKET_BUILDING_ID)[0]).unwrap().door.pos;

    let src = eo_sim::native::load(&paths).unwrap();
    let tiles = eo_sim::native::tiles_around(bm_pos[0], bm_pos[1], 450.0);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));

    let dims = ParkingDims::bundled().unwrap();
    let mut stalls = StallRegistry::new(dims);
    stalls.synthesize_from_network(&net, &[]);
    let mut venues = VenueRegistry::new();
    venues.register(bay_market_layout(eo_data::groundscale::scale(), 0.0));

    let mut life = LifeSim::new(4242, places, stalls, venues);
    life.populate_near(&net, bm_pos, 420.0, 60, 8.5);

    assert_eq!(life.citizens.len(), 60);
    let has_affluent = life.citizens.iter().any(|c| c.profile.wealth == WealthTier::Affluent);
    let has_middle = life.citizens.iter().any(|c| c.profile.wealth == WealthTier::MiddleClass);
    let has_working = life.citizens.iter().any(|c| c.profile.wealth == WealthTier::WorkingClass);
    let has_student_budget = life.citizens.iter().any(|c| c.profile.wealth == WealthTier::StudentBudget);
    assert!(has_affluent && has_middle && has_working && has_student_budget, "all 4 wealth tiers should populate");

    let has_child = life.citizens.iter().any(|c| c.profile.age_group == AgeGroup::Child);
    assert!(has_child, "households with children should populate");

    let has_school_sched = life.citizens.iter().any(|c| {
        c.profile.occupation == Occupation::Student
            && c.schedule.iter().any(|b| b.place_kind == PlaceKind::School)
    });
    assert!(has_school_sched, "students must have PlaceKind::School blocks in their schedule");

    let distinct_bodies: std::collections::HashSet<VehicleBodyHint> = life
        .citizens
        .iter()
        .filter_map(|c| c.owned_car.as_ref().map(|v| v.body_hint))
        .collect();
    assert!(distinct_bodies.len() >= 4, "wealth/family/job profiles should drive >= 4 car body classes, got {distinct_bodies:?}");

    // Activate a dog owner + child walking outdoors and verify write_output emits Child + CompanionDog rich states!
    if let Some(dog_owner) = life.citizens.iter_mut().find(|c| c.dog.is_some()) {
        dog_owner.materialized = true;
        dog_owner.leg = CitizenLeg::Walking {
            goal: [dog_owner.pos[0] + 25.0, dog_owner.pos[1]],
            purpose: eo_sim::life::WalkPurpose::Stroll,
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        };
        if let Some(d) = &mut dog_owner.dog {
            d.active = true;
            assert!(d.walker_id >= RESIDENT_DOG_ID_BASE);
        }
    }
    if let Some(kid) = life.citizens.iter_mut().find(|c| c.profile.age_group == AgeGroup::Child) {
        kid.materialized = true;
        kid.leg = CitizenLeg::Walking {
            goal: [kid.pos[0] + 20.0, kid.pos[1]],
            purpose: eo_sim::life::WalkPurpose::Stroll,
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        };
    }

    let fleet = Fleet::default();
    for s in 0..30 {
        life.step(&net, &fleet, bm_pos, 8.5, s as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
    }
    let mut out = AgentBuffer::default();
    life.write_output(&mut out, [0.0, 0.0]);
    assert!(
        out.npc_rich.iter().any(|n| n.body_kind == NpcBodyKind::CompanionDog && n.activity_hint == NpcActivityHint::WalkDog),
        "active companion dog must emit NpcBodyKind::CompanionDog"
    );
    assert!(
        out.npc_rich.iter().any(|n| n.body_kind == NpcBodyKind::Child),
        "walking child citizen must emit NpcBodyKind::Child"
    );
    let _ = CompanionDog { walker_id: 0, pos: [0.0, 0.0], yaw: 0.0, speed: 0.0, gait: 0.0, active: false, mind: DogMind::default() };
}

#[test]
fn dense_head_on_residents_and_blocked_bay_market_door_squeeze_past_without_orbiting() {
    let (standards, timing) = load_timing();
    let mut snet = Network::new(timing);
    snet.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[0.0, 0.0], [60.0, 0.0]],
            highway: "secondary".into(),
            segment: "corr".into(),
            road_side: 1,
            node_keys: None,
            normal: [0.0, 1.0],
            cross_index: [None, None],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
            ],
            tile: None,
        }],
        ..Default::default()
    });
    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0,
            building_id: "w".into(),
            name: "W".into(),
            kind: PlaceKind::Home,
            door: DoorAnchor { pos: [2.0, 0.0], normal: [1.0, 0.0] },
            centroid: [0.0, 0.0],
            residential_units: 10,
            storeys: 2,
            open_hours: [0.0, 24.0],
        },
        Place {
            id: 1,
            building_id: "e".into(),
            name: "E".into(),
            kind: PlaceKind::Supermarket,
            door: DoorAnchor { pos: [58.0, 0.0], normal: [-1.0, 0.0] },
            centroid: [60.0, 0.0],
            residential_units: 0,
            storeys: 1,
            open_hours: [0.0, 24.0],
        },
    ]));

    // 1. 20 residents (10 eastbound vs 10 westbound) on a single corridor with social interactions enabled.
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut life = LifeSim::new(42, Arc::clone(&places), StallRegistry::new(dims), VenueRegistry::new());
    life.enable_vehicles = false;
    life.enable_social = true;
    for i in 0..20u32 {
        let going_east = i < 10;
        let start = if going_east {
            [4.0 + (i as f64) * 1.1, ((i % 3) as f64 - 1.0) * 0.4]
        } else {
            [56.0 - ((i - 10) as f64) * 1.1, ((i % 3) as f64 - 1.0) * 0.4]
        };
        let home = if going_east { 0 } else { 1 };
        life.add_citizen(Citizen {
            id: i + 1,
            walker_id: RESIDENT_WALKER_ID_BASE + i + 1,
            home_place: home,
            work_place: 1 - home,
            favorite_supermarket: 1,
            favorite_cafe: 1,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(i + 1, 42),
            cruise_speed: 1.35,
            schedule: vec![ScheduleBlock {
                start_hour: 0.0,
                place_id: home,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }],
            active_block: 0,
            owned_car: None,
            leg: CitizenLeg::InsidePortal {
                place_id: home,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.0,
            },
            materialized: true,
            pos: start,
            y: f64::NAN,
            yaw: 0.0,
            speed: 0.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: AUDIO_EVENT_NONE,
            car_audio_events: AUDIO_EVENT_NONE,
        });
        assert!(life.dispatch_citizen_to(&snet, i + 1, 1 - home));
    }
    let roster: Vec<_> = life.citizens.iter().map(|c| (c.id, c.home_place, c.work_place)).collect();
    life.social.graph.seed_roster(&roster, 42);
    let fleet = Fleet::default();
    for step in 1..=(120 * 60) {
        life.step(&snet, &fleet, [30.0, 0.0], 12.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
    }
    assert_eq!(life.stats.trips_completed, 20, "all 20 opposing residents must pass and reach their doors");

    // 2. 12 Bay Market shoppers converging on the entrance while a stationary pedestrian stands on the door.
    let paths = DataPaths::discover().unwrap();
    let sf_places = Arc::new(PlaceIndex::load_from_paths(&paths).unwrap());
    let bm_pid = sf_places.by_building(BAY_MARKET_BUILDING_ID)[0];
    let bm_pos = sf_places.get(bm_pid).unwrap().door.pos;
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut venues = VenueRegistry::new();
    venues.register(bay_market_layout(eo_data::groundscale::scale(), 0.0));
    let mut bm_life = LifeSim::new(99, Arc::clone(&sf_places), StallRegistry::new(dims), venues);
    bm_life.enable_vehicles = false;
    bm_life.enable_social = true;
    for i in 0..12u32 {
        bm_life.add_citizen(Citizen {
            id: i + 1,
            walker_id: RESIDENT_WALKER_ID_BASE + i + 1,
            home_place: 0,
            work_place: bm_pid,
            favorite_supermarket: bm_pid,
            favorite_cafe: bm_pid,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(i + 1, 99),
            cruise_speed: 1.35,
            schedule: vec![ScheduleBlock {
                start_hour: 0.0,
                place_id: bm_pid,
                place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false,
                is_dog_walk: false,
            }],
            active_block: 0,
            owned_car: None,
            leg: CitizenLeg::InsidePortal {
                place_id: 0,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.0,
            },
            materialized: true,
            pos: [bm_pos[0] + (i as f64 - 6.0) * 1.0, bm_pos[1] - 3.0],
            y: f64::NAN,
            yaw: 0.0,
            speed: 0.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: AUDIO_EVENT_NONE,
            car_audio_events: AUDIO_EVENT_NONE,
        });
        assert!(bm_life.dispatch_citizen_to(&snet, i + 1, bm_pid));
    }
    let door_blocker = vec![PedObstacle {
        id: 9001,
        pos: bm_pos,
        vel: [0.0, 0.0],
        radius: 0.36,
        is_player: false,
    }];
    for step in 1..=(120 * 60) {
        bm_life.step_with_world(&snet, &fleet, bm_pos, 12.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[], &door_blocker, None);
    }
    assert_eq!(bm_life.stats.trips_completed, 12, "all 12 shoppers must enter past a doorway blocker");
    assert_eq!(bm_life.stats.supermarket_checkouts, 12, "all 12 shoppers must complete supermarket checkout");
}

#[test]
fn ambient_social_hold_resumes_walking_and_opposing_groups_squeeze_past() {
    let (_standards, timing) = load_timing();
    let mut net = Network::new(timing);
    net.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[0.0, 0.0], [50.0, 0.0]],
            highway: "primary".into(),
            segment: "busy-block".into(),
            road_side: 1,
            node_keys: None,
            normal: [0.0, 1.0],
            cross_index: [None, None],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
            ],
            tile: None,
        }],
        ..Default::default()
    });

    let run_once = || {
        let mut cfg = RegionConfig::game_default(777);
        cfg.hour = 12.0;
        cfg.people = People::Pool(24);
        cfg.groups = true;
        cfg.stagger = true;
        cfg.npc_routines = true;
        cfg.npc_social = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: 25.0, z: 0.0, yaw: 0.0 });
        // Force a friendly chat hold between two friends so we verify post-hold walking restoration too.
        if let Some(life) = &mut region.life {
            if region.crowd.walkers.len() >= 2 {
                let a = region.crowd.walkers[0].key;
                let b = region.crowd.walkers[1].key;
                life.social.graph.set_edge(a, b, RelationshipEdge {
                    kind: RelationKind::Friend,
                    affinity: 0.9,
                    familiarity: 0.9,
                    grievance: 0.0,
                    last_interaction_s: -999.0,
                });
            }
        }
        let mut last_pos: std::collections::HashMap<u32, [f64; 2]> = std::collections::HashMap::new();
        let mut stuck_s: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        let mut max_stuck = 0.0_f64;
        for sec in 1..=90 {
            for sub in 0..60 {
                let t = ((sec - 1) * 60 + sub + 1) as f64 * FIXED_STEP_S;
                region.step(&net, t, FIXED_STEP_S);
            }
            for (wi, w) in region.crowd.walkers.iter().enumerate() {
                let pos = [region.crowd.x[wi], region.crowd.z[wi]];
                let prev = last_pos.insert(w.key, pos).unwrap_or(pos);
                let moved = (pos[0] - prev[0]).hypot(pos[1] - prev[1]);
                let wants_walk = w.activity == eo_sim::consts::Activity::Walk || w.ambulatory == Some(w.activity);
                if wants_walk && moved < 0.20 {
                    let s = stuck_s.entry(w.key).or_insert(0.0);
                    *s += 1.0;
                    max_stuck = max_stuck.max(*s);
                } else {
                    stuck_s.insert(w.key, 0.0);
                }
            }
        }
        (region, max_stuck)
    };

    let (r1, max_stuck) = run_once();
    let (r2, _) = run_once();
    assert!(
        max_stuck < 20.0,
        "opposing walkers and social groups on a busy 50 m sidewalk should squeeze past without deadlocking (max_stuck={max_stuck:.1}s)"
    );
    assert_eq!(r1.out.walkers, r2.out.walkers, "crowd squeeze simulation must be bit-for-bit deterministic");
}

#[test]
fn real_sf_soma_npc_life_crowd_does_not_deadlock() {
    let paths = DataPaths::discover().unwrap();
    let soma = eo_data::groundscale::plan([1539.0, -366.0]);
    let base = eo_sim::native::load(&paths).unwrap();
    let tiles = eo_sim::native::tiles_around(soma[0], soma[1], 450.0);
    let plain = base.build(&tiles);
    let mut edges = Vec::new();
    for f in &plain.footways {
        let out = [f.normal[0] * f.road_side as f64 * 3.0, f.normal[1] * f.road_side as f64 * 3.0];
        for w in f.points.windows(2) {
            edges.push(eo_sim::native::FrontEdge {
                a: [w[0][0] + out[0], w[0][1] + out[1]],
                b: [w[1][0] + out[0], w[1][1] + out[1]],
                storeys: 6.0,
                shops: true,
                night: false,
            });
        }
    }
    let src = eo_sim::native::load(&paths).unwrap().with_frontage(edges);
    let mut net = Network::new(src.timing.clone());
    net.add(src.build(&tiles));
    let places = Arc::new(PlaceIndex::load_from_paths(&paths).unwrap());
    let dims = ParkingDims::bundled().unwrap();

    let run_once = |seconds: usize| {
        let mut stalls = StallRegistry::new(dims);
        stalls.synthesize_from_network(&net, &[]);
        let mut cfg = RegionConfig::game_default(1337);
        cfg.hour = 12.0;
        cfg.crowd = Some(eo_sim::consts::CrowdDensity::standard(1.0));
        cfg.groups = true;
        cfg.stagger = true;
        cfg.windows = true;
        cfg.npc_routines = true;
        cfg.npc_vehicles = true;
        cfg.npc_social = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: soma[0], z: soma[1], yaw: 0.0 });
        region.enable_life(&net, Arc::clone(&places), stalls, VenueRegistry::new(), 36);

        let mut last_pos: std::collections::HashMap<u32, [f64; 2]> = std::collections::HashMap::new();
        let mut stuck_s: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        let mut deadlocked_walkers = 0usize;
        let mut res_last_pos: std::collections::HashMap<u32, [f64; 2]> = std::collections::HashMap::new();
        let mut res_stuck_s: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        let mut deadlocked_res_peds = 0usize;

        for sec in 1..=seconds {
            for sub in 0..60 {
                let t = ((sec - 1) * 60 + sub + 1) as f64 * FIXED_STEP_S;
                region.step(&net, t, FIXED_STEP_S);
            }
            for (wi, w) in region.crowd.walkers.iter().enumerate() {
                let pos = [region.crowd.x[wi], region.crowd.z[wi]];
                let prev = last_pos.insert(w.key, pos).unwrap_or(pos);
                let moved = (pos[0] - prev[0]).hypot(pos[1] - prev[1]);
                let waiting_signal = w.kerb.is_some_and(|k| k.signal != eo_sim::network::NONE);
                let wants_walk = w.activity == eo_sim::consts::Activity::Walk || w.ambulatory == Some(w.activity);
                if wants_walk && !waiting_signal && moved < 0.25 {
                    let s = stuck_s.entry(w.key).or_insert(0.0);
                    *s += 1.0;
                    if (*s - 45.0).abs() < 0.5 {
                        deadlocked_walkers += 1;
                    }
                } else {
                    stuck_s.insert(w.key, 0.0);
                }
            }
            if let Some(life) = &region.life {
                for c in &life.citizens {
                    if !c.materialized {
                        continue;
                    }
                    let walking = matches!(&c.leg, CitizenLeg::Walking { kerb_wait: None, .. });
                    let prev = res_last_pos.insert(c.id, c.pos).unwrap_or(c.pos);
                    let moved = (c.pos[0] - prev[0]).hypot(c.pos[1] - prev[1]);
                    if walking && moved < 0.25 {
                        let s = res_stuck_s.entry(c.id).or_insert(0.0);
                        *s += 1.0;
                        if (*s - 45.0).abs() < 0.5 {
                            deadlocked_res_peds += 1;
                        }
                    } else {
                        res_stuck_s.insert(c.id, 0.0);
                    }
                }
            }
        }
        (region, deadlocked_walkers, deadlocked_res_peds)
    };

    let (r1, deadlocked_walkers, deadlocked_res_peds) = run_once(120);
    let life = r1.life.as_ref().expect("life enabled");
    assert_eq!(deadlocked_walkers, 0, "ZERO ambient walkers may deadlock >= 45 s in SOMA under --npc-life");
    assert_eq!(deadlocked_res_peds, 0, "ZERO resident pedestrians may deadlock >= 45 s in SOMA");
    assert_eq!(life.stats.red_entries, 0, "ZERO red-light entries");
    assert_eq!(life.stats.starts_outside_walk, 0, "ZERO starts outside WALK");
    assert_eq!(life.stats.teleports_detected, 0, "ZERO teleports");

    // Verify determinism on a shorter 10 s replay.
    let (da, _, _) = run_once(10);
    let (db, _, _) = run_once(10);
    assert_eq!(da.out.walkers, db.out.walkers, "SOMA --npc-life crowd must be deterministic");
    assert_eq!(format!("{:?}", da.out.npc_rich), format!("{:?}", db.out.npc_rich));
}

#[test]
fn resident_driver_creeps_past_stalled_cross_traffic_while_obeying_signals() {
    let (standards, timing) = load_timing();
    let mut net = Network::new(timing);
    let make_lane = |key: &str, pts: Vec<[f64; 2]>| LaneBuild {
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
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            make_lane("east", vec![[0.0, 0.0], [60.0, 0.0]]),
            make_lane("cross", vec![[24.0, -20.0], [24.0, 20.0]]),
        ],
        ..Default::default()
    });
    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0,
            building_id: "start".into(),
            name: "Start".into(),
            kind: PlaceKind::Home,
            door: DoorAnchor { pos: [0.0, -4.0], normal: [0.0, 1.0] },
            centroid: [0.0, -6.0],
            residential_units: 1,
            storeys: 1,
            open_hours: [0.0, 24.0],
        },
        Place {
            id: 1,
            building_id: "dest".into(),
            name: "Dest".into(),
            kind: PlaceKind::Workplace,
            door: DoorAnchor { pos: [55.0, -4.0], normal: [0.0, 1.0] },
            centroid: [55.0, -6.0],
            residential_units: 0,
            storeys: 1,
            open_hours: [0.0, 24.0],
        },
    ]));
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut life = LifeSim::new(55, places, StallRegistry::new(dims), VenueRegistry::new());
    let route = find_lane_route(&net, 0, 5.0, 0, 55.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).expect("east route");
    let vid = RESIDENT_VEHICLE_ID_BASE + 1;
    life.add_citizen(Citizen {
        id: 1,
        walker_id: RESIDENT_WALKER_ID_BASE + 1,
        home_place: 0,
        work_place: 1,
        favorite_supermarket: 1,
        favorite_cafe: 1,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: false,
        personality: Personality::for_citizen(1, 55),
        cruise_speed: 1.35,
        schedule: vec![ScheduleBlock {
            start_hour: 0.0,
            place_id: 1,
            place_kind: PlaceKind::Workplace,
            is_cashier_shift: false,
            is_dog_walk: false,
        }],
        active_block: 0,
        owned_car: Some(OwnedVehicle {
            vehicle_id: vid,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [5.0, 0.0],
            heading: std::f64::consts::FRAC_PI_2,
            speed: 0.0,
            travelled: 0.0,
            lane: 0,
            arc: 5.0,
            braking: false,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::Driving { dest_place: 1, dest_stall: None, route, step_idx: 0 },
        materialized: true,
        pos: [5.0, 0.0],
        y: f64::NAN,
        yaw: std::f64::consts::FRAC_PI_2,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });

    // Place a second parked/stopped resident car on the crossing lane (`lane = 1`) blocking the corridor at x=24.
    let vid2 = RESIDENT_VEHICLE_ID_BASE + 2;
    life.add_citizen(Citizen {
        id: 2,
        walker_id: RESIDENT_WALKER_ID_BASE + 2,
        home_place: 0,
        work_place: 0,
        favorite_supermarket: 0,
        favorite_cafe: 0,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: false,
        personality: Personality::for_citizen(2, 55),
        cruise_speed: 1.35,
        schedule: vec![ScheduleBlock {
            start_hour: 0.0,
            place_id: 0,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        }],
        active_block: 0,
        owned_car: Some(OwnedVehicle {
            vehicle_id: vid2,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [24.0, 0.0],
            heading: 0.0,
            speed: 0.0,
            travelled: 0.0,
            lane: 1,
            arc: 20.0,
            braking: true,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: false,
            horn_timer_s: 0.0,
        }),
        leg: CitizenLeg::InsidePortal {
            place_id: 0,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        },
        materialized: true,
        pos: [0.0, -4.0],
        y: f64::NAN,
        yaw: 0.0,
        speed: 0.0,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    });
    let fleet = Fleet::default();

    let mut saw_cross_stop = false;
    for step in 1..=(30 * 60) {
        life.step(&net, &fleet, [25.0, 0.0], 12.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
        if let Some(car) = &life.citizens[0].owned_car {
            if car.arc > 14.0 && car.arc < 22.0 && car.speed < 0.05 {
                saw_cross_stop = true;
            }
        }
    }
    assert!(saw_cross_stop, "resident car must initially yield and stop for the cross-lane blocker");
    assert_eq!(life.stats.drive_legs_completed, 1, "resident car should resolve stalled cross-lane deadlock and complete drive leg");
    assert_eq!(life.stats.red_entries, 0);
}

#[test]
fn stress_extreme_corridor_60_walkers_enemies_player_and_kerb_car_never_deadlock() {
    let (_standards, timing) = load_timing();
    let mut net = Network::new(timing);
    net.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[0.0, 0.0], [40.0, 0.0]],
            highway: "primary".into(),
            segment: "tight".into(),
            road_side: 1,
            node_keys: None,
            normal: [0.0, 1.0],
            cross_index: [None, None],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
            ],
            tile: None,
        }],
        ..Default::default()
    });

    let measure_max_stuck = |region: &mut Region, seconds: usize| -> f64 {
        let mut last_pos: std::collections::HashMap<u32, [f64; 2]> = std::collections::HashMap::new();
        let mut stuck_s: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        let mut max_s = 0.0_f64;
        for sec in 1..=seconds {
            for sub in 0..60 {
                let t = ((sec - 1) * 60 + sub + 1) as f64 * FIXED_STEP_S;
                region.step(&net, t, FIXED_STEP_S);
            }
            for (wi, w) in region.crowd.walkers.iter().enumerate() {
                let pos = [region.crowd.x[wi], region.crowd.z[wi]];
                let prev = last_pos.insert(w.key, pos).unwrap_or(pos);
                let moved = (pos[0] - prev[0]).hypot(pos[1] - prev[1]);
                let wants_walk = w.activity == eo_sim::consts::Activity::Walk || w.ambulatory == Some(w.activity);
                if wants_walk && moved < 0.20 {
                    let s = stuck_s.entry(w.key).or_insert(0.0);
                    *s += 1.0;
                    max_s = max_s.max(*s);
                } else {
                    stuck_s.insert(w.key, 0.0);
                }
            }
        }
        max_s
    };

    // 1. 60 walkers + social groups + stationary player dead-center on a 40 m corridor.
    {
        let mut cfg = RegionConfig::game_default(101);
        cfg.hour = 12.5;
        cfg.people = People::Pool(60);
        cfg.groups = true;
        cfg.stagger = true;
        cfg.npc_routines = true;
        cfg.npc_social = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: 20.0, z: 0.0, yaw: 0.0 });
        region.on_foot_player = Some(eo_sim::vehicles::TrafficObstacle {
            pos: [20.0, 0.0], yaw: 0.0, length: 0.6, width: 0.5, level: 0,
        });
        let max_s = measure_max_stuck(&mut region, 90);
        let min_player_d = region
            .crowd
            .walkers
            .iter()
            .enumerate()
            .map(|(i, _)| (region.crowd.x[i] - 20.0).hypot(region.crowd.z[i]))
            .fold(f64::INFINITY, f64::min);
        assert!(max_s < 15.0, "60-walker corridor with player dead-center must not deadlock (max_s={max_s:.1}s)");
        assert!(min_player_d >= 0.35, "walkers must keep clear of stationary player (min_player_d={min_player_d:.2}m)");
    }

    // 2. 40 walkers ALL seeded as hostile enemies on a single 40 m block.
    {
        let mut cfg = RegionConfig::game_default(202);
        cfg.hour = 12.5;
        cfg.people = People::Pool(40);
        cfg.groups = true;
        cfg.stagger = true;
        cfg.npc_routines = true;
        cfg.npc_social = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: 20.0, z: 0.0, yaw: 0.0 });
        region.step(&net, FIXED_STEP_S, FIXED_STEP_S);
        if let Some(life) = &mut region.life {
            let keys: Vec<u32> = region.crowd.walkers.iter().map(|w| w.key).collect();
            for i in 0..keys.len() {
                for j in (i + 1)..keys.len() {
                    life.social.graph.set_edge(
                        keys[i],
                        keys[j],
                        RelationshipEdge {
                            kind: RelationKind::Enemy,
                            affinity: -0.95,
                            familiarity: 0.9,
                            grievance: 0.85,
                            last_interaction_s: -999.0,
                        },
                    );
                }
            }
        }
        let max_s = measure_max_stuck(&mut region, 90);
        assert!(max_s < 25.0, "all-enemy crowd must not lock up in confrontation cascade (max_s={max_s:.1}s)");
    }

    // 3. 35 walkers with a stopped vehicle clipping the kerb edge of the 40 m sidewalk.
    {
        let mut cfg = RegionConfig::game_default(303);
        cfg.hour = 12.5;
        cfg.people = People::Pool(35);
        cfg.groups = true;
        cfg.stagger = true;
        cfg.npc_routines = true;
        cfg.npc_social = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: 20.0, z: 0.0, yaw: 0.0 });
        region.traffic_obstacle = Some(eo_sim::vehicles::TrafficObstacle {
            pos: [20.0, 1.45], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0,
        });
        let max_s = measure_max_stuck(&mut region, 90);
        assert!(max_s < 15.0, "crowd must squeeze past a kerb-clipping vehicle without locking up (max_s={max_s:.1}s)");
    }
}

#[test]
fn stress_40_headon_residents_30_bay_market_shoppers_and_12_car_4way_intersection() {
    let (standards, timing) = load_timing();
    let paths = DataPaths::discover().unwrap();
    let mut snet = Network::new(timing.clone());
    snet.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[0.0, 0.0], [60.0, 0.0]],
            highway: "secondary".into(),
            segment: "corr".into(),
            road_side: 1,
            node_keys: None,
            normal: [0.0, 1.0],
            cross_index: [None, None],
            original_arc_start: None,
            ends: [
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
                FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false },
            ],
            tile: None,
        }],
        ..Default::default()
    });
    let places = Arc::new(PlaceIndex::from_places(vec![
        Place {
            id: 0, building_id: "w".into(), name: "W".into(), kind: PlaceKind::Home,
            door: DoorAnchor { pos: [2.0, 0.0], normal: [1.0, 0.0] }, centroid: [0.0, 0.0],
            residential_units: 25, storeys: 4, open_hours: [0.0, 24.0],
        },
        Place {
            id: 1, building_id: "e".into(), name: "E".into(), kind: PlaceKind::Supermarket,
            door: DoorAnchor { pos: [58.0, 0.0], normal: [-1.0, 0.0] }, centroid: [60.0, 0.0],
            residential_units: 0, storeys: 2, open_hours: [0.0, 24.0],
        },
    ]));

    // 1. 40 head-on residents + stationary player + blockers at both doors.
    let dims = ParkingDims::from_standards(&standards).unwrap();
    let mut life = LifeSim::new(77, Arc::clone(&places), StallRegistry::new(dims), VenueRegistry::new());
    life.enable_vehicles = false;
    life.enable_social = true;
    for i in 0..40u32 {
        let going_east = i < 20;
        let k = if going_east { i } else { i - 20 };
        let start = if going_east {
            [3.0 + (k as f64) * 0.9, ((k % 3) as f64 - 1.0) * 0.45]
        } else {
            [57.0 - (k as f64) * 0.9, ((k % 3) as f64 - 1.0) * 0.45]
        };
        let home = if going_east { 0 } else { 1 };
        life.add_citizen(Citizen {
            id: i + 1,
            walker_id: RESIDENT_WALKER_ID_BASE + i + 1,
            home_place: home,
            work_place: 1 - home,
            favorite_supermarket: 1,
            favorite_cafe: 1,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(i + 1, 77),
            cruise_speed: 1.35,
            schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: home, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
            active_block: 0,
            owned_car: None,
            leg: CitizenLeg::InsidePortal { place_id: home, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.0 },
            materialized: true,
            pos: start,
            y: f64::NAN,
            yaw: 0.0,
            speed: 0.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: AUDIO_EVENT_NONE,
            car_audio_events: AUDIO_EVENT_NONE,
        });
        assert!(life.dispatch_citizen_to(&snet, i + 1, 1 - home));
    }
    let roster: Vec<_> = life.citizens.iter().map(|c| (c.id, c.home_place, c.work_place)).collect();
    life.social.graph.seed_roster(&roster, 77);
    let fleet = Fleet::default();
    let blockers = vec![
        PedObstacle { id: 8001, pos: [30.0, 0.0], vel: [0.0, 0.0], radius: 0.36, is_player: true },
        PedObstacle { id: 8002, pos: [58.0, 0.0], vel: [0.0, 0.0], radius: 0.36, is_player: false },
        PedObstacle { id: 8003, pos: [2.0, 0.0], vel: [0.0, 0.0], radius: 0.36, is_player: false },
    ];
    for step in 1..=(180 * 60) {
        life.step_with_world(&snet, &fleet, [30.0, 0.0], 12.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[], &blockers, None);
    }
    assert_eq!(life.stats.trips_completed, 40, "all 40 opposing residents must pass player & door blockers");

    // 2. 30 Bay Market shoppers with 3 stationary blockers (including player) across the doorway.
    let sf_places = Arc::new(PlaceIndex::load_from_paths(&paths).unwrap());
    let bm_pid = sf_places.by_building(BAY_MARKET_BUILDING_ID)[0];
    let bm_pos = sf_places.get(bm_pid).unwrap().door.pos;
    let mut venues = VenueRegistry::new();
    venues.register(bay_market_layout(eo_data::groundscale::scale(), 0.0));
    let mut bm = LifeSim::new(199, Arc::clone(&sf_places), StallRegistry::new(dims), venues);
    bm.enable_vehicles = false;
    bm.enable_social = true;
    for i in 0..30u32 {
        let row = (i / 10) as f64;
        let col = (i % 10) as f64 - 4.5;
        bm.add_citizen(Citizen {
            id: i + 1,
            walker_id: RESIDENT_WALKER_ID_BASE + i + 1,
            home_place: 0,
            work_place: bm_pid,
            favorite_supermarket: bm_pid,
            favorite_cafe: bm_pid,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(i + 1, 199),
            cruise_speed: 1.35,
            schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: bm_pid, place_kind: PlaceKind::Supermarket, is_cashier_shift: false, is_dog_walk: false }],
            active_block: 0,
            owned_car: None,
            leg: CitizenLeg::InsidePortal { place_id: 0, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.0 },
            materialized: true,
            pos: [bm_pos[0] + col * 0.9, bm_pos[1] - 2.5 - row * 1.1],
            y: f64::NAN,
            yaw: 0.0,
            speed: 0.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: AUDIO_EVENT_NONE,
            car_audio_events: AUDIO_EVENT_NONE,
        });
        assert!(bm.dispatch_citizen_to(&snet, i + 1, bm_pid));
    }
    let bm_blockers = vec![
        PedObstacle { id: 9001, pos: bm_pos, vel: [0.0, 0.0], radius: 0.36, is_player: true },
        PedObstacle { id: 9002, pos: [bm_pos[0] + 0.65, bm_pos[1]], vel: [0.0, 0.0], radius: 0.36, is_player: false },
        PedObstacle { id: 9003, pos: [bm_pos[0] - 0.65, bm_pos[1]], vel: [0.0, 0.0], radius: 0.36, is_player: false },
    ];
    for step in 1..=(240 * 60) {
        bm.step_with_world(&snet, &fleet, bm_pos, 12.0, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[], &bm_blockers, None);
    }
    assert_eq!(bm.stats.trips_completed, 30, "all 30 shoppers must enter past 3 doorway blockers");
    assert_eq!(bm.stats.supermarket_checkouts, 30, "all 30 shoppers must complete checkout and exit");

    // 3. 12 resident cars colliding symmetrically at a 4-way intersection + schedule boundary mid-drive.
    let mut dnet = Network::new(timing);
    let mk = |key: &str, pts: Vec<[f64; 2]>| LaneBuild {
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
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    dnet.add(NetworkBuild {
        lanes: vec![
            mk("east", vec![[-50.0, 2.0], [50.0, 2.0]]),
            mk("west", vec![[50.0, -2.0], [-50.0, -2.0]]),
            mk("south", vec![[-2.0, -50.0], [-2.0, 50.0]]),
            mk("north", vec![[2.0, 50.0], [2.0, -50.0]]),
        ],
        ..Default::default()
    });
    let dplaces = Arc::new(PlaceIndex::from_places(vec![
        Place { id: 0, building_id: "p0".into(), name: "P0".into(), kind: PlaceKind::Home, door: DoorAnchor { pos: [48.0, 6.0], normal: [0.0, -1.0] }, centroid: [48.0, 8.0], residential_units: 5, storeys: 1, open_hours: [0.0, 24.0] },
        Place { id: 1, building_id: "p1".into(), name: "P1".into(), kind: PlaceKind::Workplace, door: DoorAnchor { pos: [-48.0, -6.0], normal: [0.0, 1.0] }, centroid: [-48.0, -8.0], residential_units: 5, storeys: 1, open_hours: [0.0, 24.0] },
        Place { id: 2, building_id: "p2".into(), name: "P2".into(), kind: PlaceKind::Cafe, door: DoorAnchor { pos: [-6.0, 48.0], normal: [1.0, 0.0] }, centroid: [-8.0, 48.0], residential_units: 5, storeys: 1, open_hours: [0.0, 24.0] },
        Place { id: 3, building_id: "p3".into(), name: "P3".into(), kind: PlaceKind::Restaurant, door: DoorAnchor { pos: [6.0, -48.0], normal: [-1.0, 0.0] }, centroid: [8.0, -48.0], residential_units: 5, storeys: 1, open_hours: [0.0, 24.0] },
    ]));
    let mut dlife = LifeSim::new(555, dplaces, StallRegistry::new(dims), VenueRegistry::new());
    for i in 0..12u32 {
        let lane = i % 4;
        let slot = i / 4;
        let start_arc = 10.0 + (slot as f64) * 10.0;
        let route = find_lane_route(&dnet, lane, start_arc, lane, 95.0, 4.6, 1.9, DEFAULT_MAX_EXPANSIONS).unwrap();
        let lref = &dnet.lanes[lane as usize];
        let (x, z, dx, dz, _) = eo_sim::geom::at_arc(&lref.pts, &lref.cum, start_arc);
        let yaw = dx.atan2(dz);
        dlife.add_citizen(Citizen {
            id: i + 1,
            walker_id: RESIDENT_WALKER_ID_BASE + i + 1,
            home_place: lane,
            work_place: (lane + 1) % 4,
            favorite_supermarket: lane,
            favorite_cafe: lane,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(i + 1, 555),
            cruise_speed: 1.35,
            // Schedule transitions at hour 12.01 while cars are mid-drive — must NEVER abandon unparked cars!
            schedule: vec![
                ScheduleBlock { start_hour: 0.0, place_id: lane, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false },
                ScheduleBlock { start_hour: 12.01, place_id: (lane + 1) % 4, place_kind: PlaceKind::Workplace, is_cashier_shift: false, is_dog_walk: false },
            ],
            active_block: 0,
            owned_car: Some(OwnedVehicle {
                vehicle_id: RESIDENT_VEHICLE_ID_BASE + i + 1, kind: 0, body_hint: VehicleBodyHint::Sedan, len: 4.6, wid: 1.9,
                home_stall: None, current_stall: None, pos: [x, z], heading: yaw, speed: 6.0,
                travelled: 0.0, lane, arc: start_arc, braking: false, turn_side: 0,
                driver_door_open: 0.0, passenger_door_open: 0.0, lock_flash: false, parked: false,
                stop_hold_s: 0.0, stop_released: false, horn_timer_s: 0.0,
            }),
            leg: CitizenLeg::Driving { dest_place: lane, dest_stall: None, route, step_idx: 0 },
            materialized: true,
            pos: [x, z],
            y: f64::NAN,
            yaw,
            speed: 6.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: AUDIO_EVENT_NONE,
            car_audio_events: AUDIO_EVENT_NONE,
        });
    }
    for step in 1..=(90 * 60) {
        let hour = 12.0 + (step as f64) * FIXED_STEP_S / 3600.0;
        dlife.step(&dnet, &fleet, [0.0, 0.0], hour, step as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
    }
    assert_eq!(dlife.stats.drive_legs_completed, 12, "all 12 cars at 4-way intersection must clear without deadlock or abandonment");
    assert_eq!(dlife.stats.red_entries, 0);
    for c in &dlife.citizens {
        if let Some(car) = &c.owned_car {
            assert!(car.parked, "schedule transition mid-drive must never leave cit={} car abandoned unparked", c.id);
        }
    }
}

#[test]
fn building_occluders_admit_around_corner_spawns_and_block_open_near_spawns() {
    use eo_sim::consts::CrowdBubble;
    use eo_sim::network::{FootEndBuild, FootNodeBuild, FootwayBuild, Network, NetworkBuild};
    use eo_sim::region::{Focus, People, Region, RegionConfig};

    let (_, timing) = load_timing();
    let mut net = Network::new(timing);
    let end = FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false };

    // Footway 0: open sightline directly in front of camera (+Z, 30..80 m), NO wall in front.
    // Footway 1: behind a building wall at z = 22 m (x = 18..48 m), at z = 30 m (occluded around corner!).
    net.add(NetworkBuild {
        footways: vec![
            FootwayBuild {
                points: vec![[-10.0, 35.0], [-10.0, 80.0]],
                highway: "secondary".into(),
                segment: "open-ave".into(),
                road_side: 1,
                node_keys: Some(["n0".into(), "n1".into()]),
                normal: [1.0, 0.0],
                cross_index: [None, None],
                original_arc_start: None,
                ends: [end.clone(), end.clone()],
                tile: None,
            },
            FootwayBuild {
                points: vec![[22.0, 32.0], [44.0, 32.0]],
                highway: "secondary".into(),
                segment: "hidden-side-st".into(),
                road_side: 1,
                node_keys: Some(["n2".into(), "n3".into()]),
                normal: [0.0, 1.0],
                cross_index: [None, None],
                original_arc_start: None,
                ends: [end.clone(), end],
                tile: None,
            },
        ],
        foot_nodes: vec![
            FootNodeBuild { key: "n0".into(), pos: [-10.0, 35.0], signal: None },
            FootNodeBuild { key: "n1".into(), pos: [-10.0, 80.0], signal: None },
            FootNodeBuild { key: "n2".into(), pos: [22.0, 32.0], signal: None },
            FootNodeBuild { key: "n3".into(), pos: [44.0, 32.0], signal: None },
        ],
        // Building facade blocking sightline from (0, 0) to hidden-side-st at z = 32 m.
        occluders: vec![[[16.0, 22.0], [50.0, 22.0]]],
        ..Default::default()
    });

    assert!(net.has_occluders());
    assert!(!net.occluded_2d([0.0, 0.0], [-10.0, 50.0]), "open avenue sightline must not be occluded");
    assert!(net.occluded_2d([0.0, 0.0], [32.0, 32.0]), "side street behind building wall must be occluded");

    let mut cfg = RegionConfig::js_pool(101, 0);
    cfg.vehicle_pool = 0;
    cfg.npc_routines = true;
    cfg.people = People::Bubble(CrowdBubble {
        radius_m: 140.0,
        keep_radius_m: 156.0,
        pop_in_guard_m: 18.0,
        in_shot_guard_m: 90.0,
        max_bodies: 24,
    });
    // Camera at (0, 0) looking straight along +Z (yaw = 0).
    let mut region = Region::new(&net, 0, cfg, Focus { x: 0.0, z: 0.0, yaw: 0.0 });
    // Mark warm so pop-in & occlusion guards apply to live refills.
    region.warm();
    // Step past SCAN_INTERVAL_S so refill runs.
    for s in 1..=20 {
        region.step(&net, s as f64 * 0.25, 0.25);
    }
    assert!(!region.crowd.walkers.is_empty(), "live refill should populate hidden side street");
    let open_spawns = region.crowd.walkers.iter().filter(|w| w.footway == 0).count();
    let hidden_spawns = region.crowd.walkers.iter().filter(|w| w.footway == 1).count();
    assert_eq!(open_spawns, 0, "open avenue < 115 m inside view cone must receive zero live pop-in spawns");
    assert!(hidden_spawns > 0, "occluded side street behind building wall must receive around-the-corner spawns");
}

#[test]
fn outer_ring_spawns_bias_inward_toward_focus_and_motion_is_smooth() {
    use eo_sim::consts::CrowdBubble;
    use eo_sim::network::{FootEndBuild, FootNodeBuild, FootwayBuild, Network, NetworkBuild};
    use eo_sim::region::{Focus, People, Region, RegionConfig};

    let (_, timing) = load_timing();
    let mut net = Network::new(timing);
    let end = FootEndBuild { kerb_trim: 0.0, crossing_arc: 0.0, no_crossing: true, zebra_only: false };

    // A long straight sidewalk BEHIND the camera (z = -60..-130 m) so every refill spawn is outer-ring (> 60 m).
    net.add(NetworkBuild {
        footways: vec![FootwayBuild {
            points: vec![[0.0, -135.0], [0.0, -55.0]],
            highway: "secondary".into(),
            segment: "south-approach".into(),
            road_side: 1,
            node_keys: Some(["s0".into(), "s1".into()]),
            normal: [1.0, 0.0],
            cross_index: [None, None],
            original_arc_start: None,
            ends: [end.clone(), end],
            tile: None,
        }],
        foot_nodes: vec![
            FootNodeBuild { key: "s0".into(), pos: [0.0, -135.0], signal: None },
            FootNodeBuild { key: "s1".into(), pos: [0.0, -55.0], signal: None },
        ],
        ..Default::default()
    });

    let mut cfg = RegionConfig::js_pool(303, 0);
    cfg.vehicle_pool = 0;
    cfg.npc_routines = true;
    cfg.people = People::Bubble(CrowdBubble {
        radius_m: 150.0,
        keep_radius_m: 166.0,
        pop_in_guard_m: 18.0,
        in_shot_guard_m: 90.0,
        max_bodies: 80,
    });
    let mut region = Region::new(&net, 0, cfg, Focus { x: 0.0, z: 0.0, yaw: 0.0 });
    region.warm();
    // Run one refill tick (dt = 0.05 s) after scan interval triggers.
    for s in 1..=10 {
        region.step(&net, s as f64 * 0.1, 0.1);
    }
    let total = region.crowd.walkers.len();
    assert!(total >= 30, "expected >= 30 outer-ring walkers, got {total}");
    // Footway runs from z=-135 to z=-55, so dir == +1 walks INWARD toward focus (0, 0).
    let inward = region.crowd.walkers.iter().filter(|w| w.dir > 0).count();
    let frac = inward as f64 / total as f64;
    assert!(
        frac >= 0.65,
        "outer-ring spawns should strongly bias inward toward focus (got {inward}/{total} = {:.1}%)",
        frac * 100.0
    );

    // Also verify smooth acceleration ramp on a fresh L-corner network.
    let (_, timing2) = load_timing();
    let mut cnet = Network::new(timing2);
    let cend = FootEndBuild { kerb_trim: 2.0, crossing_arc: 2.0, no_crossing: true, zebra_only: false };
    cnet.add(NetworkBuild {
        footways: vec![
            FootwayBuild {
                points: vec![[4.0, -20.0], [4.0, 0.0]],
                highway: "secondary".into(),
                segment: "leg-a".into(),
                road_side: 1,
                node_keys: Some(["a0".into(), "corner".into()]),
                normal: [1.0, 0.0],
                cross_index: [None, None],
                original_arc_start: None,
                ends: [cend.clone(), cend.clone()],
                tile: None,
            },
            FootwayBuild {
                points: vec![[0.0, 4.0], [-20.0, 4.0]],
                highway: "secondary".into(),
                segment: "leg-b".into(),
                road_side: 1,
                node_keys: Some(["corner".into(), "b1".into()]),
                normal: [0.0, 1.0],
                cross_index: [None, None],
                original_arc_start: None,
                ends: [cend.clone(), cend],
                tile: None,
            },
        ],
        foot_nodes: vec![
            FootNodeBuild { key: "a0".into(), pos: [4.0, -20.0], signal: None },
            FootNodeBuild { key: "corner".into(), pos: [0.0, 0.0], signal: None },
            FootNodeBuild { key: "b1".into(), pos: [-20.0, 4.0], signal: None },
        ],
        ..Default::default()
    });
    let mut ccfg = RegionConfig::js_pool(77, 0);
    ccfg.vehicle_pool = 0;
    ccfg.people = People::None;
    ccfg.npc_routines = true;
    let mut creg = Region::new(&cnet, 0, ccfg, Focus { x: 0.0, z: 0.0, yaw: 0.0 });
    creg.crowd.push(eo_sim::pedestrians::Walker::new(1, 0, 16.5, 1, 1.35, 0.0, 1, false, 0.0));
    creg.crowd.refresh_positions(&cnet);
    // Tick 1: smooth acceleration ramp should keep first-tick ground_speed far below full cruise.
    creg.step(&cnet, FIXED_STEP_S, FIXED_STEP_S);
    let spd1 = creg.crowd.walkers[0].ground_speed;
    assert!(spd1 > 0.0 && spd1 < 0.25, "expected smooth accel ramp on first tick, got {spd1:.3} m/s");
    // Step until entering the corner leg: curved corner fillet must produce a 3-point arc!
    let mut saw_curved_corner = false;
    for s in 2..=300 {
        creg.step(&cnet, s as f64 * FIXED_STEP_S, FIXED_STEP_S);
        if let Some(leg) = creg.crowd.walkers[0].leg {
            if leg.kind == eo_sim::pedestrians::LegKind::Corner && leg.n == 3 {
                saw_curved_corner = true;
                break;
            }
        }
    }
    assert!(saw_curved_corner, "expected 3-point curved corner fillet at 90-degree sidewalk turn");
}

// ---------------------------------------------------------------------------
// (`--npc-behavior`) Predictive Behavior, Memory, Causality, Diversity & Parity Tests
// ---------------------------------------------------------------------------

fn behavior_test_places() -> Arc<PlaceIndex> {
    let mk = |id: u32, bid: &str, name: &str, kind: PlaceKind, pos: [f64; 2]| Place {
        id,
        building_id: bid.into(),
        name: name.into(),
        kind,
        door: DoorAnchor { pos, normal: [0.0, 1.0] },
        centroid: pos,
        residential_units: if kind == PlaceKind::Home { 16 } else { 0 },
        storeys: 3,
        open_hours: [0.0, 24.0],
    };
    Arc::new(PlaceIndex::from_places(vec![
        mk(0, "b-home", "Maple Apartments", PlaceKind::Home, [10.0, -5.0]),
        mk(1, "b-work", "Civic Offices", PlaceKind::Workplace, [145.0, -5.0]),
        mk(2, "b-cafe", "Corner Espresso", PlaceKind::Cafe, [45.0, -5.0]),
        mk(3, "b-mkt", "Neighborhood Market", PlaceKind::Supermarket, [110.0, 5.0]),
        mk(4, "b-park", "Sunlit Plaza", PlaceKind::ParkPlaza, [70.0, 5.0]),
    ]))
}

fn make_walking_citizen(
    id: u32,
    seed: u32,
    pos: [f64; 2],
    goal: [f64; 2],
    yaw: f64,
    dest_place: u32,
    dest_kind: PlaceKind,
) -> Citizen {
    let pers = Personality::for_citizen(id, seed);
    Citizen {
        id,
        walker_id: RESIDENT_WALKER_ID_BASE + id,
        home_place: 0,
        work_place: 1,
        favorite_supermarket: 3,
        favorite_cafe: 2,
        profile: CitizenProfile::default(),
        dog: None,
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: false,
        personality: pers,
        cruise_speed: 1.35,
        schedule: vec![
            ScheduleBlock {
                start_hour: 0.0,
                place_id: dest_place,
                place_kind: dest_kind,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
        ],
        active_block: 0,
        owned_car: None,
        leg: CitizenLeg::Walking {
            goal,
            purpose: eo_sim::life::WalkPurpose::ToPlace(dest_place),
            route: None,
            step_idx: 0,
            footway: eo_sim::network::NONE,
            arc: 0.0,
            dir: 1,
            kerb_wait: None,
            crossing_leg: None,
        },
        materialized: true,
        pos,
        y: f64::NAN,
        yaw,
        speed: 1.30,
        gait: 0.0,
        held_prop: HeldPropKind::None,
        last_social: Default::default(),
        audio_events: AUDIO_EVENT_NONE,
        car_audio_events: AUDIO_EVENT_NONE,
    }
}

#[test]
fn behavior_causal_monotonicity_100_citizens() {
    use eo_sim::behavior::{CONTACT_BUMP_DIST_M, MemoryEntry, MemoryKind, PLAYER_ACTOR_ID};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();
    let n = 100u32;

    // -----------------------------------------------------------------------
    // (a) Volatility sweep: 0.1 -> 0.9 increases VerbalSnap/ConfrontOrFlee and lowers IgnoreRushed.
    // -----------------------------------------------------------------------
    let run_volatility_cohort = |vol: f32| -> (usize, usize) {
        let mut life = LifeSim::new(777, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;
        for i in 0..n {
            // Space each citizen on its own parallel corridor so cohorts remain strictly independent.
            let z = (i as f64) * 30.0;
            let (dest_p, dest_k) = if i % 2 == 0 {
                (1, PlaceKind::Workplace)
            } else {
                (4, PlaceKind::ParkPlaza)
            };
            let mut c = make_walking_citizen(i, 777, [20.0, z], [75.0, z], std::f64::consts::FRAC_PI_2, dest_p, dest_k);
            c.personality.volatility = vol;
            life.add_citizen(c);
            // Provoke each citizen identically with a nearby horn/commotion 3.5 m ahead.
            life.record_street_commotion([23.5, 0.0, z], 0.62, PLAYER_ACTOR_ID, 0.1);
            life.inject_citizen_memory(
                i,
                MemoryEntry {
                    time: 0.1,
                    actor_id: PLAYER_ACTOR_ID,
                    kind: MemoryKind::AggressiveHonk,
                    place_id: dest_p,
                    salience: 0.55,
                    valence: -0.50,
                    confidence: 1.0,
                },
            );
        }
        for step in 1..=20 {
            let t = 0.1 + step as f64 * 0.05;
            life.step(&net, &fleet, [20.0, 0.0], 12.0, t, 0.05, &[]);
        }
        let mut aggro = 0usize;
        let mut ignore = 0usize;
        for i in 0..n {
            let r = life.citizen_behavior_cue(i, [0.0, 0.0]).reaction;
            if matches!(r, NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee) {
                aggro += 1;
            }
            if r == NpcReactionKind::IgnoreRushed {
                ignore += 1;
            }
        }
        (aggro, ignore)
    };
    let (low_aggro, low_ignore) = run_volatility_cohort(0.1);
    let (high_aggro, high_ignore) = run_volatility_cohort(0.9);
    eprintln!(
        "CAUSAL(a) volatility 0.1->0.9: aggro {low_aggro}->{high_aggro}, ignore {low_ignore}->{high_ignore}"
    );
    assert!(
        high_aggro > low_aggro + 25,
        "volatility 0.1->0.9 must strongly raise VerbalSnap/ConfrontOrFlee ({low_aggro} -> {high_aggro})"
    );
    assert!(
        high_ignore < low_ignore,
        "volatility 0.1->0.9 must reduce passive IgnoreRushed ({low_ignore} -> {high_ignore})"
    );

    // -----------------------------------------------------------------------
    // (b) Memory A/B: BumpedByPlayer & CarStolenByPlayer increase avoidance/wariness & lower warmth vs stranger.
    // -----------------------------------------------------------------------
    let run_memory_cohort = |mem_kind: Option<MemoryKind>| -> (usize, usize, f32) {
        let mut life = LifeSim::new(888, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;
        // All 100 citizens face east (+X) on a gentle arc around the player at (35, 0), 4.5..5.5 m away.
        for i in 0..n {
            let ang = (i as f64) * std::f64::consts::TAU / (n as f64);
            let dist = 5.0;
            let px = 35.0 - ang.sin() * dist;
            let pz = -ang.cos() * dist;
            let yaw = ang; // facing directly toward player at (35, 0)
            let c = make_walking_citizen(i, 888, [px, pz], [35.0, 0.0], yaw, 4, PlaceKind::ParkPlaza);
            life.add_citizen(c);
            if let Some(kind) = mem_kind {
                life.inject_citizen_memory(
                    i,
                    MemoryEntry {
                        time: 10.0,
                        actor_id: PLAYER_ACTOR_ID,
                        kind,
                        place_id: 4,
                        salience: if kind == MemoryKind::CarStolenByPlayer { 1.0 } else { 0.90 },
                        valence: if kind == MemoryKind::CarStolenByPlayer { -1.0 } else { -0.85 },
                        confidence: 1.0,
                    },
                );
            }
        }
        // Encounter occurs 180 seconds (3 minutes) later so persistence across minutes is verified too!
        life.set_player_kinematics([35.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0);
        for step in 1..=20 {
            let t = 190.0 + step as f64 * 0.05;
            life.step(&net, &fleet, [35.0, 0.0], 12.0, t, 0.05, &[]);
        }
        let mut wary_avoid = 0usize;
        let mut warm = 0usize;
        let mut tension_sum = 0.0_f32;
        for i in 0..n {
            let cue = life.citizen_behavior_cue(i, [0.0, 0.0]);
            tension_sum += cue.tension;
            match cue.reaction {
                NpcReactionKind::WarySidestep
                | NpcReactionKind::CrossStreetAvoid
                | NpcReactionKind::VerbalSnap
                | NpcReactionKind::ConfrontOrFlee => wary_avoid += 1,
                NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod => warm += 1,
                _ => {}
            }
        }
        (wary_avoid, warm, tension_sum / n as f32)
    };
    let (clean_wary, clean_warm, clean_tens) = run_memory_cohort(None);
    let (bump_wary, bump_warm, bump_tens) = run_memory_cohort(Some(MemoryKind::BumpedByPlayer));
    let (theft_wary, theft_warm, theft_tens) = run_memory_cohort(Some(MemoryKind::CarStolenByPlayer));
    eprintln!(
        "CAUSAL(b) memory: clean(wary={clean_wary}, warm={clean_warm}, tens={clean_tens:.2}) | bumped(wary={bump_wary}, warm={bump_warm}, tens={bump_tens:.2}) | stolen(wary={theft_wary}, warm={theft_warm}, tens={theft_tens:.2})"
    );
    assert!(bump_wary > clean_wary + 40, "BumpedByPlayer must strongly increase avoidance/wariness");
    assert!(theft_wary > clean_wary + 40, "CarStolenByPlayer must strongly increase avoidance/wariness");
    assert!(bump_warm < clean_warm, "BumpedByPlayer must lower warmth vs stranger");
    assert!(theft_warm < clean_warm, "CarStolenByPlayer must lower warmth vs stranger");
    assert!(bump_tens > clean_tens + 0.15 && theft_tens > clean_tens + 0.15);

    // -----------------------------------------------------------------------
    // (c) Rain intensity 0.0 -> 1.0 without umbrella increases RainShelter detours & posture_hunch.
    // -----------------------------------------------------------------------
    let run_rain_cohort = |rain: f32| -> (u64, usize, f32) {
        let mut life = LifeSim::new(999, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = false;
        life.enable_behavior = true;
        life.rain_intensity = rain;
        for i in 0..n {
            let x = 20.0 + (i as f64 % 20.0) * 2.5;
            let z = 5.0 + (i as f64 / 20.0).floor() * 1.8;
            let c = make_walking_citizen(i, 999, [x, z], [120.0, z], std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
            life.add_citizen(c);
            life.set_citizen_umbrella(i, false);
        }
        for step in 1..=90 {
            let t = step as f64 * 0.05;
            life.step(&net, &fleet, [45.0, 0.0], 12.0, t, 0.05, &[]);
        }
        let mut shelter_reactions = 0usize;
        let mut hunch_sum = 0.0_f32;
        for i in 0..n {
            let cue = life.citizen_behavior_cue(i, [0.0, 0.0]);
            if cue.reaction == NpcReactionKind::RainShelter {
                shelter_reactions += 1;
            }
            hunch_sum += cue.posture_hunch;
        }
        (life.behavior_stats().rain_shelter_detours, shelter_reactions, hunch_sum / n as f32)
    };
    let (dry_detours, dry_react, dry_hunch) = run_rain_cohort(0.0);
    let (wet_detours, wet_react, wet_hunch) = run_rain_cohort(1.0);
    eprintln!(
        "CAUSAL(c) rain 0.0->1.0: detours {dry_detours}->{wet_detours}, reactions {dry_react}->{wet_react}, hunch {dry_hunch:.2}->{wet_hunch:.2}"
    );
    assert_eq!(dry_detours, 0);
    assert_eq!(dry_react, 0);
    assert!(wet_detours >= 70, "expected >= 70 rain shelter detours without umbrella, got {wet_detours}");
    assert!(wet_react >= 70, "expected >= 70 RainShelter reactions without umbrella, got {wet_react}");
    assert!(wet_hunch > dry_hunch + 0.45, "heavy rain must raise posture_hunch ({dry_hunch:.2} -> {wet_hunch:.2})");

    // -----------------------------------------------------------------------
    // (d) High closing speed triggers pre-contact alert_weight > 0.5 & WarySidestep BEFORE 0.44 m.
    // -----------------------------------------------------------------------
    let run_approach_cohort = |sprint_speed: f64| -> (usize, usize, f64) {
        let mut alerts_pre = 0usize;
        let mut sidesteps_pre = 0usize;
        let mut min_dist_at_trigger = f64::INFINITY;
        for i in 0..n {
            let mut life = LifeSim::new(500 + i, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
            life.enable_routines = false;
            life.enable_vehicles = false;
            life.enable_social = true;
            life.enable_behavior = true;
            let c = make_walking_citizen(i, 500 + i, [20.0, -5.0], [80.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
            life.add_citizen(c);

            let mut px = 26.0_f64;
            let mut fired_alert = false;
            let mut fired_sidestep = false;
            for step in 1..=28 {
                let t = step as f64 * 0.05;
                px -= sprint_speed * 0.05;
                let cpos = life.citizens[0].pos;
                let dist = (px - cpos[0]).hypot(-5.0 - cpos[1]);
                if dist <= 0.90 {
                    break;
                }
                life.set_player_kinematics([px, 0.0, -5.0], [-sprint_speed, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
                life.step(&net, &fleet, [20.0, -5.0], 12.0, t, 0.05, &[]);
                let cue = life.citizen_behavior_cue(i, [0.0, 0.0]);
                let post_cpos = life.citizens[0].pos;
                let post_dist = (px - post_cpos[0]).hypot(-5.0 - post_cpos[1]);
                if post_dist > CONTACT_BUMP_DIST_M && cue.alert_weight > 0.5 && cue.alert_target[0].is_finite() {
                    fired_alert = true;
                    min_dist_at_trigger = min_dist_at_trigger.min(post_dist);
                }
                if post_dist > CONTACT_BUMP_DIST_M && cue.reaction == NpcReactionKind::WarySidestep {
                    fired_sidestep = true;
                }
            }
            if fired_alert {
                alerts_pre += 1;
            }
            if fired_sidestep {
                sidesteps_pre += 1;
            }
        }
        (alerts_pre, sidesteps_pre, min_dist_at_trigger)
    };
    let (slow_alerts, slow_side, _) = run_approach_cohort(0.0);
    let (fast_alerts, fast_side, trigger_dist) = run_approach_cohort(4.8);
    eprintln!(
        "CAUSAL(d) closing speed 0.0->4.8 m/s: pre-contact alerts {slow_alerts}->{fast_alerts}, WarySidestep {slow_side}->{fast_side}, min_dist={trigger_dist:.2}m"
    );
    assert!(fast_alerts >= 90, "high closing speed must fire pre-contact alert_weight > 0.5 (got {fast_alerts}/100)");
    assert!(fast_side >= 80, "high closing speed must fire pre-contact WarySidestep (got {fast_side}/100)");
    assert!(fast_alerts > slow_alerts + 50 && fast_side > slow_side + 50);
    assert!(trigger_dist > CONTACT_BUMP_DIST_M, "alert must fire strictly before 0.44 m bump distance");
}

#[test]
fn behavior_anti_clone_diversity_50_witnesses() {
    use eo_sim::behavior::PLAYER_ACTOR_ID;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(2026, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;

    let witness_count = 50u32;
    let center = [40.0, -5.0];
    for i in 0..witness_count {
        let ang = (i as f64) * std::f64::consts::TAU / (witness_count as f64);
        let radius = 4.5 + (i % 5) as f64 * 1.6;
        let px = center[0] + ang.sin() * radius;
        let pz = center[1] + ang.cos() * radius;
        let face_center = (center[0] - px).atan2(center[1] - pz);
        let kind = match i % 4 {
            0 => PlaceKind::Workplace,
            1 => PlaceKind::ParkPlaza,
            2 => PlaceKind::Cafe,
            _ => PlaceKind::Supermarket,
        };
        let pid = match kind {
            PlaceKind::Workplace => 1,
            PlaceKind::Cafe => 2,
            PlaceKind::Supermarket => 3,
            _ => 4,
        };
        let c = make_walking_citizen(i, 2026, [px, pz], [px + 25.0, pz], face_center, pid, kind);
        life.add_citizen(c);
    }

    // Street incident erupts at center (aggressive honk + commotion).
    life.set_player_kinematics([center[0], 0.0, center[1]], [0.0, 0.0, 0.0], 0.0);
    life.record_street_commotion([center[0], 0.0, center[1]], 0.92, PLAYER_ACTOR_ID, 0.1);
    life.player_honk([center[0], 0.0, center[1]], 0.1);

    for step in 1..=25 {
        let t = 0.1 + step as f64 * 0.05;
        life.step(&net, &fleet, center, 12.0, t, 0.05, &[]);
    }

    let mut counts = [0usize; 10];
    let mut active_total = 0usize;
    for i in 0..witness_count {
        let r = life.citizen_behavior_cue(i, [0.0, 0.0]).reaction;
        counts[r as usize] += 1;
        if r != NpcReactionKind::None {
            active_total += 1;
        }
    }
    let distinct = (1..10).filter(|&k| counts[k] > 0).count();
    let max_count = (1..10).map(|k| counts[k]).max().unwrap_or(0);
    let max_share = max_count as f64 / active_total.max(1) as f64;
    let entropy: f64 = (1..10)
        .filter(|&k| counts[k] > 0)
        .map(|k| {
            let p = counts[k] as f64 / active_total as f64;
            -p * p.log2()
        })
        .sum();

    eprintln!(
        "DIVERSITY(50 witnesses): active={active_total}, distinct={distinct}, max_share={:.1}%, H={entropy:.2} bits, counts={counts:?}",
        max_share * 100.0
    );
    assert!(active_total >= 45, "almost all 50 witnesses should react (got {active_total})");
    assert!(distinct >= 3, "anti-clone gate requires >= 3 distinct reactions, got {distinct} ({counts:?})");
    assert!(max_share <= 0.65, "no single reaction may exceed 65% (got {:.1}%)", max_share * 100.0);
    assert!(entropy >= 1.1, "Shannon entropy must show genuine diversity (got {entropy:.2} bits)");
}

#[test]
fn behavior_witness_gossip_propagates_player_wariness() {
    use eo_sim::behavior::{MemoryKind, PLAYER_ACTOR_ID};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(3030, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;

    // Citizen 0 (Victim) gets bumped by player at x = 10.
    // Citizen 1 (Friendly Neighbor) starts far away at x = 60, then meets Victim 0 to chat.
    // Citizen 2 (Control) has identical personality to Neighbor 1 and never meets Victim 0.
    let victim = make_walking_citizen(0, 3030, [10.0, -5.0], [150.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    let mut neighbor = make_walking_citizen(1, 3030, [60.0, -5.0], [5.0, -5.0], -std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    neighbor.personality = Personality { sociability: 0.72, patience: 0.65, volatility: 0.28, punctuality: 0.40 };
    let mut control = make_walking_citizen(2, 3030, [130.0, -5.0], [75.0, -5.0], -std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    control.personality = neighbor.personality;

    life.add_citizen(victim);
    life.add_citizen(neighbor);
    life.add_citizen(control);

    // Friendly neighbor bond between Victim (0) and Neighbor (1).
    life.social.graph.set_edge(
        0,
        1,
        RelationshipEdge {
            affinity: 0.78,
            familiarity: 0.90,
            kind: RelationKind::Neighbor,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );

    // 1. Player bumps Victim (0) at t = 1.0 s while Neighbor (1) and Control (2) are far out of range.
    life.set_player_kinematics([10.4, 0.0, -5.0], [0.0, 0.0, 0.0], 0.0);
    life.bump_walker(0, [10.4, 0.0, -5.0], 4.2, 1.0);
    assert!(life.citizen_memory_count(0) >= 1);
    assert_eq!(life.citizen_memory_count(1), 0, "neighbor was far away and must not witness bump directly");
    assert_eq!(life.citizen_memory_count(2), 0);

    // 2. Move Victim (0) next to Friendly Neighbor (1) at t = 20..24 s so they chat and gossip propagates!
    life.player_pos = None;
    life.citizens[0].pos = [58.2, -5.0];
    life.citizens[0].yaw = std::f64::consts::FRAC_PI_2;
    life.citizens[1].pos = [60.0, -5.0];
    life.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
    for step in 1..=40 {
        let t = 20.0 + step as f64 * 0.05;
        life.step(&net, &fleet, [60.0, -5.0], 12.0, t, 0.05, &[]);
    }

    assert!(
        life.behavior_stats().gossip_propagations >= 1,
        "friendly neighbor chat must propagate witness gossip"
    );
    let neighbor_mems = life.citizen_memories(1);
    assert!(
        neighbor_mems
            .iter()
            .any(|m| m.kind == MemoryKind::GossipWarning && m.actor_id == PLAYER_ACTOR_ID && m.confidence < 1.0),
        "neighbor must hold attenuated GossipWarning memory about player: {neighbor_mems:?}"
    );
    assert_eq!(life.citizen_memory_count(2), 0, "control citizen never chatted and has no gossip memory");

    // 3. Later (t = 50 s), compare player walking in front of Neighbor (1) vs Control (2).
    let neighbor_aff = life
        .social
        .graph
        .get(1, PLAYER_ACTOR_ID)
        .map_or(0.0, |e| e.effective_affinity());
    let control_aff = life
        .social
        .graph
        .get(2, PLAYER_ACTOR_ID)
        .map_or(0.0, |e| e.effective_affinity());
    assert!(
        neighbor_aff < control_aff - 0.15,
        "gossip must reduce neighbor's player affinity ({neighbor_aff:.2} vs control {control_aff:.2})"
    );

    // Present player 4.5 m directly in front of Neighbor (1), then identically in front of Control (2).
    life.citizens[0].pos = [10.0, 50.0]; // move victim away
    life.citizens[1].pos = [60.0, -5.0];
    life.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
    life.set_player_kinematics([55.5, 0.0, -5.0], [0.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
    for step in 1..=25 {
        life.step(&net, &fleet, [60.0, -5.0], 12.0, 50.0 + step as f64 * 0.05, 0.05, &[]);
    }
    let cue_neighbor = life.citizen_behavior_cue(1, [0.0, 0.0]);

    life.citizens[2].pos = [130.0, -5.0];
    life.citizens[2].yaw = -std::f64::consts::FRAC_PI_2;
    life.set_player_kinematics([125.5, 0.0, -5.0], [0.0, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
    for step in 1..=25 {
        life.step(&net, &fleet, [130.0, -5.0], 12.0, 60.0 + step as f64 * 0.05, 0.05, &[]);
    }
    let cue_control = life.citizen_behavior_cue(2, [0.0, 0.0]);

    eprintln!(
        "GOSSIP: neighbor(tension={:.2}, alert={:.2}, reaction={:?}) vs control(tension={:.2}, alert={:.2}, reaction={:?})",
        cue_neighbor.tension, cue_neighbor.alert_weight, cue_neighbor.reaction,
        cue_control.tension, cue_control.alert_weight, cue_control.reaction
    );
    assert!(
        cue_neighbor.tension > cue_control.tension + 0.10,
        "gossip-warned neighbor must show higher tension toward player"
    );
    assert!(
        cue_neighbor.alert_weight > cue_control.alert_weight + 0.15,
        "gossip-warned neighbor must show higher alert_weight toward player"
    );
    assert!(
        matches!(
            cue_neighbor.reaction,
            NpcReactionKind::WarySidestep
                | NpcReactionKind::CrossStreetAvoid
                | NpcReactionKind::VerbalSnap
                | NpcReactionKind::ConfrontOrFlee
        ),
        "gossip-warned neighbor should react warily, got {:?}",
        cue_neighbor.reaction
    );
}

#[test]
fn behavior_multi_hour_replanning_stability() {
    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(4040, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life.enable_routines = true;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    life.populate_near(&net, [60.0, 0.0], 200.0, 18, 7.5);
    assert!(life.citizens.len() >= 12);
    for i in 0..life.citizens.len() {
        let cid = life.citizens[i].id;
        life.pin_citizen(cid);
        if i % 2 == 0 {
            life.set_citizen_umbrella(cid, false);
        }
    }

    // Simulate 4.5 continuous hours (07:30 -> 12:00, 16,200 s) with weather shifts & player interactions.
    let dt = 0.5_f64;
    let total_steps = 32_400usize;
    let mut time = 0.0_f64;
    let mut saw_finite_future_offsets = 0usize;

    for step in 1..=total_steps {
        time += dt;
        let hour = 7.5 + time / 3600.0;

        // Rain squall 08:30..09:00 and 10:30..10:50, clear otherwise.
        life.rain_intensity = if (8.5..9.0).contains(&hour) || (10.5..10.83).contains(&hour) {
            0.92
        } else {
            0.0
        };

        // Player patrols sidewalk smoothly (testing derived velocity without explicit kinematics).
        let px = 40.0 + (time * 0.05).sin() * 35.0;
        life.player_pos = Some([px, 0.0, -5.0]);
        if step == 400 {
            life.player_wave_at(0, [px, 0.0, -5.0], time);
        }
        if step == 2000 {
            life.player_honk([px, 0.0, -5.0], time);
        }

        life.step(&net, &fleet, [60.0, 0.0], hour, time, dt, &[]);

        if step % 600 == 0 {
            let mut buf = AgentBuffer::default();
            life.write_output(&mut buf, [0.0, 0.0]);
            for r in &buf.npc_rich {
                let b = r.behavior;
                assert!(b.exertion.is_finite() && (0.0..=1.0).contains(&b.exertion));
                assert!(b.posture_hunch.is_finite() && (0.0..=1.0).contains(&b.posture_hunch));
                assert!(b.tension.is_finite() && (0.0..=1.0).contains(&b.tension));
                assert!(b.startle.is_finite() && (0.0..=1.0).contains(&b.startle));
                assert!(b.glance_back.is_finite() && (0.0..=1.0).contains(&b.glance_back));
                assert!(b.sidestep_bias.is_finite() && (-1.0..=1.0).contains(&b.sidestep_bias));
                assert!(b.alert_weight.is_finite() && (0.0..=1.0).contains(&b.alert_weight));
                assert!(b.speaking_emphasis.is_finite() && (0.0..=1.0).contains(&b.speaking_emphasis));
                assert!(b.listening_nod.is_finite() && (0.0..=1.0).contains(&b.listening_nod));
                assert!(b.rain_wetness.is_finite() && (0.0..=1.0).contains(&b.rain_wetness));
                assert!(b.sweat_exertion.is_finite() && (0.0..=1.0).contains(&b.sweat_exertion));
                let partner_fin = b.conversation_partner_pos.iter().all(|v| v.is_finite());
                let partner_nan = b.conversation_partner_pos.iter().all(|v| v.is_nan());
                assert!(partner_fin || partner_nan, "mixed NaN/finite conversation_partner_pos: {:?}", b.conversation_partner_pos);
                if b.future_offsets_xz[0][0].is_finite() {
                    for off in b.future_offsets_xz {
                        assert!(off[0].is_finite() && off[1].is_finite());
                        assert!(off[0].hypot(off[1]) <= 4.0, "future offset out of physical range: {off:?}");
                    }
                    saw_finite_future_offsets += 1;
                }
            }
        }
    }

    let bstats = life.behavior_stats();
    eprintln!(
        "MULTI-HOUR(4.5h): trips_completed={}, teleports={}, detours={}, rain_detours={}, resumptions={}, waves={}, future_samples={saw_finite_future_offsets}",
        life.stats.trips_completed,
        life.stats.teleports_detected,
        bstats.detours_started,
        bstats.rain_shelter_detours,
        bstats.replan_resumptions,
        bstats.player_waves
    );
    assert_eq!(life.stats.teleports_detected, 0, "zero teleports across multi-hour replanning");
    assert!(life.stats.trips_completed >= 10, "citizens must complete trips with zero deadlocks");
    assert!(bstats.rain_shelter_detours > 0, "rain squalls must trigger dynamic shelter detours");
    assert!(bstats.replan_resumptions > 0, "detours must cleanly resume normal schedule");
    assert!(
        bstats.detours_started < (life.citizens.len() as u64) * 14,
        "anti-thrash check: excessive replanning loops detected ({})",
        bstats.detours_started
    );
    assert!(bstats.player_waves >= 1);
    assert!(saw_finite_future_offsets > 0, "on-foot citizens must emit finite future_offsets_xz");
}

#[test]
fn behavior_disabled_preserves_exact_off_parity() {
    use eo_sim::behavior::PLAYER_ACTOR_ID;
    use std::hash::{Hash, Hasher};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();

    let run_disabled = || -> (u64, eo_sim::behavior::BehaviorStats, usize, bool) {
        let mut cfg = RegionConfig::js_pool(5150, 12);
        cfg.npc_routines = true;
        cfg.npc_social = true;
        cfg.npc_behavior = false;
        let mut reg = Region::new(&net, 0, cfg, Focus { x: 60.0, z: 0.0, yaw: 0.0 });
        reg.enable_life(
            &net,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
            10,
        );
        assert!(!reg.life.as_ref().unwrap().enable_behavior);

        let mut h = std::collections::hash_map::DefaultHasher::new();
        for step in 1..=120 {
            let t = step as f64 * FIXED_STEP_S;
            if step == 30 {
                reg.set_rain_intensity(0.85);
            }
            reg.set_player_pos(Some([40.0 + step as f64 * 0.1, 0.0, -5.0]));
            if step == 45 {
                reg.apply_command(
                    &net,
                    SimCommand::BumpNpc {
                        walker_id: RESIDENT_WALKER_ID_BASE,
                        player_pos: [44.5, 0.0, -5.0],
                        impulse_speed: 3.5,
                    },
                    t,
                );
            }
            if step == 60 {
                reg.apply_command(&net, SimCommand::PlayerHonk { pos: [46.0, 0.0, -5.0] }, t);
            }
            reg.step(&net, t, FIXED_STEP_S);

            // Every NpcRichState must carry untouched NpcBehaviorCue::default(), and zero dialogue events!
            assert!(reg.out.npc_dialogue.is_empty(), "off-mode must emit zero dialogue events");
            for r in &reg.out.npc_rich {
                let b = r.behavior;
                assert_eq!(b.reaction, NpcReactionKind::None);
                assert_eq!(b.exertion, 0.0);
                assert_eq!(b.posture_hunch, 0.0);
                assert_eq!(b.tension, 0.0);
                assert_eq!(b.startle, 0.0);
                assert_eq!(b.glance_back, 0.0);
                assert_eq!(b.sidestep_bias, 0.0);
                assert_eq!(b.alert_weight, 0.0);
                assert!(b.alert_target.iter().all(|v| v.is_nan()));
                assert!(b.future_offsets_xz.iter().flatten().all(|v| v.is_nan()));
                assert!(!b.is_speaking);
                assert_eq!(b.speaking_emphasis, 0.0);
                assert_eq!(b.listening_nod, 0.0);
                assert!(b.conversation_partner_pos.iter().all(|v| v.is_nan()));
                assert_eq!(b.rain_wetness, 0.0);
                assert_eq!(b.sweat_exertion, 0.0);
                assert_eq!(b.action_cue, eo_sim::output::NpcActionCue::None);
                assert_eq!(b.action_phase, 0.0);
                assert_eq!(b.action_dir_xz, [0.0, 0.0]);
                assert_eq!(b.fear_terror, 0.0);
                assert_eq!(b.shove_pain, 0.0);
                assert_eq!(b.mouth_open_ao, 0.0);
                assert!(!b.is_unhoused);
                assert_eq!(b.smoke_phase, 0.0);
            }
            if step % 30 == 0 {
                for a in &reg.out.walkers {
                    a.pos.map(f32::to_bits).hash(&mut h);
                    (a.heading.to_bits(), a.speed.to_bits(), a.anim.to_bits(), a.kind, a.flags, a.id).hash(&mut h);
                }
                for r in &reg.out.npc_rich {
                    (r.citizen_id, r.walker_id, r.social_state as u8, r.held_prop as u8, r.activity_hint as u8).hash(&mut h);
                    (r.anger.to_bits(), r.stress.to_bits(), r.valence.to_bits()).hash(&mut h);
                }
            }
        }
        let life = reg.life.as_ref().unwrap();
        assert_eq!(life.dialogue_stats(), eo_sim::dialogue::DialogueStats::default());
        assert!(life.recent_dialogue_events().is_empty());
        let total_mem: usize = life.citizens.iter().map(|c| life.citizen_memory_count(c.id)).sum();
        let any_player_edge = life
            .citizens
            .iter()
            .any(|c| life.social.graph.get(c.id, PLAYER_ACTOR_ID).is_some());
        (h.finish(), life.behavior_stats(), total_mem, any_player_edge)
    };

    let (h1, s1, mem1, edge1) = run_disabled();
    let (h2, s2, mem2, edge2) = run_disabled();
    assert_eq!(h1, h2, "off-mode replay must be bit-for-bit deterministic");
    assert_eq!(s1, eo_sim::behavior::BehaviorStats::default());
    assert_eq!(s2, eo_sim::behavior::BehaviorStats::default());
    assert_eq!(mem1, 0);
    assert_eq!(mem2, 0);
    assert!(!edge1 && !edge2, "off-mode must never mutate RelationshipGraph with PLAYER_ACTOR_ID");
}

#[test]
fn behavior_player_wave_and_tailing_vigilance() {
    use eo_sim::behavior::{MemoryKind, PLAYER_ACTOR_ID};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    // 1. Friendly player wave builds persistent warmth & WarmGreet across a 2-minute return.
    let mut life = LifeSim::new(6060, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    let mut friendly = make_walking_citizen(0, 6060, [20.0, -5.0], [140.0, -5.0], std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    friendly.personality = Personality { sociability: 0.85, patience: 0.80, volatility: 0.15, punctuality: 0.25 };
    life.add_citizen(friendly);

    life.set_player_kinematics([23.5, 0.0, -5.0], [0.0, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
    life.player_wave_at(0, [23.5, 0.0, -5.0], 1.0);
    life.player_wave_at(0, [23.5, 0.0, -5.0], 12.0);
    let aff = life
        .social
        .graph
        .get(0, PLAYER_ACTOR_ID)
        .expect("wave must create persistent PLAYER_ACTOR_ID edge")
        .effective_affinity();
    assert!(aff > 0.40, "waves must build positive affinity toward player (got {aff:.2})");
    assert!(
        life.citizen_memories(0)
            .iter()
            .any(|m| matches!(m.kind, MemoryKind::FriendlyGreeting | MemoryKind::WaveFromPlayer)
                && m.actor_id == PLAYER_ACTOR_ID),
        "wave must be stored in episodic memory"
    );

    // Encounter again 120 seconds later.
    life.citizens[0].pos = [20.0, -5.0];
    life.citizens[0].yaw = std::f64::consts::FRAC_PI_2;
    life.set_player_kinematics([24.0, 0.0, -5.0], [0.0, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
    for step in 1..=20 {
        life.step(&net, &fleet, [20.0, -5.0], 12.0, 132.0 + step as f64 * 0.05, 0.05, &[]);
    }
    let cue = life.citizen_behavior_cue(0, [0.0, 0.0]);
    assert!(
        matches!(cue.reaction, NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod),
        "remembered friendly wave should yield WarmGreet/BriefNod, got {:?}",
        cue.reaction
    );

    // 2. Sustained tailing from behind triggers glance_back vigilance & TailedByPlayer memory.
    let mut tlife = LifeSim::new(6061, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    tlife.enable_routines = false;
    tlife.enable_vehicles = false;
    tlife.enable_social = true;
    tlife.enable_behavior = true;
    let walker = make_walking_citizen(0, 6061, [15.0, -5.0], [150.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    tlife.add_citizen(walker);

    let mut peak_glance = 0.0_f32;
    let mut peak_alert = 0.0_f32;
    for step in 1..=160 {
        let t = step as f64 * 0.05; // 8.0 seconds of continuous tailing from 3 m behind
        let wpos = tlife.citizens[0].pos;
        let wspd = tlife.citizens[0].speed.max(1.2);
        tlife.set_player_kinematics([wpos[0] - 3.0, 0.0, wpos[1]], [wspd, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        tlife.step(&net, &fleet, wpos, 12.0, t, 0.05, &[]);
        let c = tlife.citizen_behavior_cue(0, [0.0, 0.0]);
        peak_glance = peak_glance.max(c.glance_back);
        peak_alert = peak_alert.max(c.alert_weight);
    }
    assert!(peak_glance >= 0.45, "sustained tailing must raise glance_back (got {peak_glance:.2})");
    assert!(peak_alert >= 0.45, "sustained tailing must raise alert_weight (got {peak_alert:.2})");
    assert!(
        tlife
            .citizen_memories(0)
            .iter()
            .any(|m| m.kind == MemoryKind::TailedByPlayer && m.actor_id == PLAYER_ACTOR_ID),
        "sustained tailing must record TailedByPlayer memory"
    );
}

#[test]
fn behavior_round2_nan_and_wall_safety_and_away_trajectories() {
    use eo_sim::behavior::PLAYER_ACTOR_ID;

    let (_, timing) = load_timing();
    let mut net = synthetic_city_network(timing);
    // Add solid building facade wall occluder along z = -6.2 m directly behind north sidewalk (z = -5.0 m).
    net.add(NetworkBuild {
        occluders: vec![[[-10.0, -6.2], [170.0, -6.2]]],
        ..Default::default()
    });
    let places = behavior_test_places();
    let fleet = Fleet::default();

    // 1. Solid-wall clipping guard (S2): witnesses on north sidewalk (z = -5.0) must NEVER cross z < -6.1!
    let mut life = LifeSim::new(7101, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    for i in 0..8u32 {
        let mut c = make_walking_citizen(
            i,
            7101,
            [30.0 + i as f64 * 2.5, -5.0],
            [120.0, -5.0],
            std::f64::consts::FRAC_PI_2,
            1,
            PlaceKind::Workplace,
        );
        c.personality.volatility = 0.20;
        life.add_citizen(c);
    }
    // Incident erupts in carriageway directly south of the sidewalk at (40, -1.0).
    life.set_player_kinematics([40.0, 0.0, -1.0], [0.0, 0.0, 0.0], 0.0);
    life.record_street_commotion([40.0, 0.0, -1.0], 1.0, PLAYER_ACTOR_ID, 0.1);
    life.player_honk([40.0, 0.0, -1.0], 0.1);

    for step in 1..=80 {
        let t = 0.1 + step as f64 * 0.05;
        life.step(&net, &fleet, [40.0, -5.0], 12.0, t, 0.05, &[]);
        let mut buf = AgentBuffer::default();
        life.write_output(&mut buf, [0.0, 0.0]);
        for r in &buf.npc_rich {
            let b = r.behavior;
            let all_fin = b.alert_target.iter().all(|v| v.is_finite());
            let all_nan = b.alert_target.iter().all(|v| v.is_nan());
            assert!(
                (all_fin && b.alert_weight > 0.0) || (all_nan && b.alert_weight == 0.0),
                "alert_target/weight invariant broken on cid={}: {:?} w={}",
                r.citizen_id, b.alert_target, b.alert_weight
            );
            let off_fin = b.future_offsets_xz.iter().flatten().all(|v| v.is_finite());
            let off_nan = b.future_offsets_xz.iter().flatten().all(|v| v.is_nan());
            assert!(off_fin || off_nan, "mixed NaN/finite future_offsets_xz: {:?}", b.future_offsets_xz);
        }
        for c in &life.citizens {
            assert!(
                c.pos[1] >= -6.15,
                "solid-wall clip! citizen {} crossed building facade z=-6.2 to z={:.2}",
                c.id, c.pos[1]
            );
        }
    }

    // 2. Zero inward-pointing avoid trajectories across 50 open-plaza witnesses (S6)!
    let mut open_net = Network::new(load_timing().1);
    let _ = &mut open_net;
    let mut life50 = LifeSim::new(7102, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life50.enable_routines = false;
    life50.enable_vehicles = false;
    life50.enable_social = true;
    life50.enable_behavior = true;
    let center = [40.0, 40.0];
    let mut start_dists = Vec::new();
    for i in 0..50u32 {
        let ang = (i as f64) * std::f64::consts::TAU / 50.0;
        let r = 6.0 + (i % 4) as f64 * 1.5;
        let px = center[0] + ang.sin() * r;
        let pz = center[1] + ang.cos() * r;
        // Original walking goal deliberately lies across the incident center so any non-retreating
        // avoid bug would immediately move INWARD toward center!
        let opposite = [center[0] - ang.sin() * 20.0, center[1] - ang.cos() * 20.0];
        let yaw = (center[0] - px).atan2(center[1] - pz);
        let c = make_walking_citizen(i, 7102, [px, pz], opposite, yaw, 4, PlaceKind::ParkPlaza);
        start_dists.push(r);
        life50.add_citizen(c);
    }
    life50.set_player_kinematics([center[0], 0.0, center[1]], [0.0, 0.0, 0.0], 0.0);
    life50.record_street_commotion([center[0], 0.0, center[1]], 0.95, PLAYER_ACTOR_ID, 0.1);
    life50.player_honk([center[0], 0.0, center[1]], 0.1);
    for step in 1..=35 {
        life50.step(&open_net, &fleet, center, 12.0, 0.1 + step as f64 * 0.05, 0.05, &[]);
    }
    let mut buf = AgentBuffer::default();
    life50.write_output(&mut buf, [0.0, 0.0]);
    let mut checked_avoid = 0usize;
    for r in &buf.npc_rich {
        let cid = r.citizen_id as usize;
        let cur = life50.citizens[cid].pos;
        let d_now = (cur[0] - center[0]).hypot(cur[1] - center[1]);
        if r.behavior.reaction == NpcReactionKind::CrossStreetAvoid
            || (r.behavior.reaction == NpcReactionKind::ConfrontOrFlee && r.social_state == SocialState::PanicFlee)
        {
            checked_avoid += 1;
            assert!(
                d_now >= start_dists[cid] - 0.25,
                "avoid/flee trajectory moved INWARD toward incident! cid={} start={:.2}m now={:.2}m react={:?}",
                cid, start_dists[cid], d_now, r.behavior.reaction
            );
        }
    }
    assert!(checked_avoid >= 8, "expected >= 8 avoiding/fleeing witnesses, got {checked_avoid}");
}

#[test]
fn behavior_round2_volatility_3point_sweep_and_witness_diversity() {
    use eo_sim::behavior::PLAYER_ACTOR_ID;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    // 1. 3-point Volatility Sweep (0.1 / 0.5 / 0.9) on real `bump_walker` (zero saturation!).
    let run_bump_sweep = |vol: f32| -> (f64, f64) {
        let mut life = LifeSim::new(7200, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;
        for i in 0..100u32 {
            let z = (i as f64) * 30.0;
            let mut c = make_walking_citizen(i, 7200, [20.0, z], [80.0, z], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
            c.personality.volatility = vol;
            life.add_citizen(c);
            life.bump_walker(i, [20.4, 0.0, z], 3.8, 0.1);
        }
        for step in 1..=15 {
            life.step(&net, &fleet, [20.0, 0.0], 12.0, 0.1 + step as f64 * 0.05, 0.05, &[]);
        }
        let mut buf = AgentBuffer::default();
        life.write_output(&mut buf, [0.0, 0.0]);
        let social_esc = buf.npc_rich.iter().filter(|r| r.social_state == SocialState::ArgueTalk).count();
        let react_esc = buf
            .npc_rich
            .iter()
            .filter(|r| matches!(r.behavior.reaction, NpcReactionKind::VerbalSnap | NpcReactionKind::ConfrontOrFlee))
            .count();
        (social_esc as f64 / 100.0, react_esc as f64 / 100.0)
    };
    let (s_lo, r_lo) = run_bump_sweep(0.1);
    let (s_md, r_md) = run_bump_sweep(0.5);
    let (s_hi, r_hi) = run_bump_sweep(0.9);
    eprintln!(
        "ROUND2 VOL SWEEP (0.1/0.5/0.9): social_argue={:.2}/{:.2}/{:.2}, behavior_aggro={:.2}/{:.2}/{:.2}",
        s_lo, s_md, s_hi, r_lo, r_md, r_hi
    );
    assert!(s_lo < 0.35 && (0.35..=0.72).contains(&s_md) && s_hi >= 0.72, "social bump escalation must span cleanly without saturation");
    assert!(r_lo < 0.35 && r_md > r_lo + 0.15 && r_hi > r_md + 0.15 && r_hi >= 0.70, "behavior aggro must be strictly monotonic across 0.1/0.5/0.9");

    // 2. 50-witness incident diversity gate (H >= 1.95 bits, max share <= 36%, PauseInspectOrFilm 12..30% with Phone).
    let mut life50 = LifeSim::new(7201, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life50.enable_routines = false;
    life50.enable_vehicles = false;
    life50.enable_social = true;
    life50.enable_behavior = true;
    let center = [40.0, -5.0];
    for i in 0..50u32 {
        let ang = (i as f64) * std::f64::consts::TAU / 50.0;
        let radius = 4.5 + (i % 5) as f64 * 1.5;
        let px = center[0] + ang.sin() * radius;
        let pz = center[1] + ang.cos() * radius;
        let yaw = (center[0] - px).atan2(center[1] - pz);
        let c = make_walking_citizen(i, 7201, [px, pz], [px + 20.0, pz], yaw, if i % 2 == 0 { 1 } else { 4 }, if i % 2 == 0 { PlaceKind::Workplace } else { PlaceKind::ParkPlaza });
        life50.add_citizen(c);
    }
    life50.set_player_kinematics([center[0], 0.0, center[1]], [0.0, 0.0, 0.0], 0.0);
    life50.record_street_commotion([center[0], 0.0, center[1]], 0.95, PLAYER_ACTOR_ID, 0.1);
    life50.player_honk([center[0], 0.0, center[1]], 0.1);
    for step in 1..=25 {
        life50.step(&net, &fleet, center, 12.0, 0.1 + step as f64 * 0.05, 0.05, &[]);
    }
    let mut buf50 = AgentBuffer::default();
    life50.write_output(&mut buf50, [0.0, 0.0]);
    let mut counts = [0usize; 10];
    let mut film_phones = 0usize;
    let mut confront_split = 0usize;
    let mut flee_split = 0usize;
    for r in &buf50.npc_rich {
        counts[r.behavior.reaction as usize] += 1;
        if r.behavior.reaction == NpcReactionKind::PauseInspectOrFilm && r.held_prop == HeldPropKind::Phone {
            film_phones += 1;
        }
        if r.behavior.reaction == NpcReactionKind::ConfrontOrFlee {
            if r.social_state == SocialState::ConfrontThief {
                confront_split += 1;
            } else if r.social_state == SocialState::PanicFlee {
                flee_split += 1;
            }
        }
    }
    let active: usize = (1..10).map(|k| counts[k]).sum();
    let max_share = (1..10).map(|k| counts[k]).max().unwrap_or(0) as f64 / active.max(1) as f64;
    let entropy: f64 = (1..10)
        .filter(|&k| counts[k] > 0)
        .map(|k| {
            let p = counts[k] as f64 / active as f64;
            -p * p.log2()
        })
        .sum();
    let film_count = counts[NpcReactionKind::PauseInspectOrFilm as usize];
    eprintln!(
        "ROUND2 50-WITNESS: active={active}, max_share={:.1}%, H={entropy:.2} bits, counts={counts:?}, film_phones={film_phones}/{film_count}, confront={confront_split}, flee={flee_split}",
        max_share * 100.0
    );
    assert!(entropy >= 1.95, "50-witness entropy must be >= 1.95 bits (got {entropy:.2})");
    assert!(max_share <= 0.36, "50-witness max single reaction share must be <= 36% (got {:.1}%)", max_share * 100.0);
    assert!(film_count >= 6, "PauseInspectOrFilm should be ~15-22% (got {film_count}/50)");
    assert_eq!(film_phones, film_count, "every filming bystander must hold Phone");
    assert!(confront_split > 0 && flee_split > 0, "ConfrontOrFlee must cleanly split into ConfrontThief ({confront_split}) and PanicFlee ({flee_split})");

    // 3. 5-witness diverse street incident (S2): >= 4 distinct reactions, max share <= 40%, H >= 1.75 bits!
    let mut life5 = LifeSim::new(7202, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    life5.enable_routines = false;
    life5.enable_vehicles = false;
    life5.enable_social = true;
    life5.enable_behavior = true;
    let profiles = [
        // P1: volatile & impatient -> VerbalSnap / Confront
        (Personality { sociability: 0.35, patience: 0.12, volatility: 0.92, punctuality: 0.40 }, PlaceKind::Workplace),
        // P2: calm & highly curious -> PauseInspectOrFilm (with Phone)
        (Personality { sociability: 0.65, patience: 0.78, volatility: 0.14, punctuality: 0.25 }, PlaceKind::ParkPlaza),
        // P3: patient & moderate -> WarySidestep
        (Personality { sociability: 0.50, patience: 0.88, volatility: 0.16, punctuality: 0.45 }, PlaceKind::Cafe),
        // P4: cautious low-vol -> CrossStreetAvoid
        (Personality { sociability: 0.25, patience: 0.45, volatility: 0.12, punctuality: 0.55 }, PlaceKind::ParkPlaza),
        // P5: reactive high-vol -> ConfrontOrFlee
        (Personality { sociability: 0.40, patience: 0.18, volatility: 0.86, punctuality: 0.30 }, PlaceKind::Supermarket),
    ];
    // Pick 5 distinct citizen IDs whose deterministic (courage, curiosity) span 5 natural archetypes.
    let mut chosen_ids = [0u32; 5];
    for id in 1..600u32 {
        if chosen_ids.contains(&id) {
            continue;
        }
        let ext = eo_sim::behavior::ExtendedPersonality::for_citizen(id, 7202, Personality::for_citizen(id, 7202));
        if chosen_ids[0] == 0 && ext.courage > 0.35 && ext.courage < 0.65 && ext.curiosity < 0.35 {
            chosen_ids[0] = id;
        } else if chosen_ids[1] == 0 && ext.curiosity > 0.82 && ext.courage > 0.35 && ext.courage < 0.65 {
            chosen_ids[1] = id;
        } else if chosen_ids[2] == 0 && ext.courage > 0.42 && ext.courage < 0.58 && ext.curiosity < 0.25 {
            chosen_ids[2] = id;
        } else if chosen_ids[3] == 0 && ext.courage < 0.12 && ext.curiosity < 0.25 {
            chosen_ids[3] = id;
        } else if chosen_ids[4] == 0 && ext.courage > 0.90 && ext.curiosity < 0.30 {
            chosen_ids[4] = id;
        }
    }
    for (slot, (&cid, &(pers, pk))) in chosen_ids.iter().zip(profiles.iter()).enumerate() {
        let mut c = make_walking_citizen(
            cid,
            7202,
            [32.0 + slot as f64 * 3.5, -5.0],
            [110.0, -5.0],
            std::f64::consts::FRAC_PI_2,
            1,
            pk,
        );
        c.personality = pers;
        life5.add_citizen(c);
    }
    life5.set_player_kinematics([40.0, 0.0, -1.5], [0.0, 0.0, 0.0], 0.0);
    life5.record_street_commotion([40.0, 0.0, -1.5], 0.95, PLAYER_ACTOR_ID, 0.1);
    for step in 1..=25 {
        life5.step(&net, &fleet, [40.0, -5.0], 12.0, 0.1 + step as f64 * 0.05, 0.05, &[]);
    }
    let mut c5 = [0usize; 10];
    for &cid in &chosen_ids {
        c5[life5.citizen_behavior_cue(cid, [0.0, 0.0]).reaction as usize] += 1;
    }
    let distinct5 = (1..10).filter(|&k| c5[k] > 0).count();
    let max5 = (1..10).map(|k| c5[k]).max().unwrap_or(0) as f64 / 5.0;
    let h5: f64 = (1..10)
        .filter(|&k| c5[k] > 0)
        .map(|k| {
            let p = c5[k] as f64 / 5.0;
            -p * p.log2()
        })
        .sum();
    eprintln!("ROUND2 5-WITNESS(S2): distinct={distinct5}, max_share={:.0}%, H={h5:.2} bits, counts={c5:?}", max5 * 100.0);
    assert!(distinct5 >= 4, "S2 5-witness must produce >= 4 distinct reactions (got {distinct5}: {c5:?})");
    assert!(max5 <= 0.40, "S2 5-witness max share must be <= 40% (got {:.0}%)", max5 * 100.0);
    assert!(h5 >= 1.75, "S2 5-witness entropy must be >= 1.75 bits (got {h5:.2})");
}

#[test]
fn behavior_round2_s3_return_and_s1_s4_s5_s6_polish() {
    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    // 1. S6 Closing-speed gain: 5.5 m/s @ 1.4 m -> alert >= 0.75 vs calm 1.2 m/s -> alert < 0.12!
    let eval_speed_alert = |player_speed: f64| -> f32 {
        let mut sum = 0.0_f32;
        for i in 0..40u32 {
            let mut life = LifeSim::new(7300 + i, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
            life.enable_routines = false;
            life.enable_vehicles = false;
            life.enable_social = true;
            life.enable_behavior = true;
            let c = make_walking_citizen(i, 7300 + i, [20.0, -5.0], [80.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
            life.add_citizen(c);
            life.set_player_kinematics([21.4, 0.0, -5.0], [-player_speed, 0.0, 0.0], -std::f64::consts::FRAC_PI_2);
            life.step(&net, &fleet, [20.0, -5.0], 12.0, 0.05, 0.05, &[]);
            sum += life.citizen_behavior_cue(i, [0.0, 0.0]).alert_weight;
        }
        sum / 40.0
    };
    let calm_alert = eval_speed_alert(1.2);
    let sprint_alert = eval_speed_alert(5.5);
    eprintln!("ROUND2 CLOSING GAIN: 1.2 m/s -> {calm_alert:.2}, 5.5 m/s @ 1.4m -> {sprint_alert:.2}");
    assert!(sprint_alert >= 0.75, "5.5 m/s sprint @ 1.4 m must yield alert >= 0.75 (got {sprint_alert:.2})");
    assert!(calm_alert < 0.12, "calm 1.2 m/s walk must yield alert < 0.12 (got {calm_alert:.2})");

    // 2. S3 Positive & Negative Memory Return (120 s later at normal 1.4 m/s walking speed).
    let mut s3 = LifeSim::new(7310, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    s3.enable_routines = false;
    s3.enable_vehicles = false;
    s3.enable_social = true;
    s3.enable_behavior = true;
    let mut p1 = make_walking_citizen(1, 7310, [30.0, -5.0], [10.0, -5.0], -std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    p1.personality = Personality { sociability: 0.45, patience: 0.50, volatility: 0.35, punctuality: 0.40 };
    let mut p2 = make_walking_citizen(2, 7310, [42.0, -5.0], [10.0, -5.0], -std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    p2.personality = Personality { sociability: 0.72, patience: 0.75, volatility: 0.20, punctuality: 0.30 };
    s3.add_citizen(p1);
    s3.add_citizen(p2);
    // Encounter 1 at t = 1.0 s: bump P1, wave at P2.
    s3.bump_walker(1, [29.6, 0.0, -5.0], 3.8, 1.0);
    s3.player_wave_at(2, [41.5, 0.0, -5.0], 1.5);
    // Fast-forward 120 seconds with player away.
    s3.player_pos = None;
    for step in 1..=240 {
        let t = 2.0 + step as f64 * 0.5;
        s3.citizens[0].pos = [30.0, -5.0];
        s3.citizens[1].pos = [42.0, -5.0];
        s3.step(&net, &fleet, [36.0, -5.0], 12.0, t, 0.5, &[]);
    }
    // Encounter 2 at t = 123 s: player walks gently east at 1.4 m/s past P1 (at 30) and P2 (at 42).
    s3.citizens[0].pos = [30.0, -5.0];
    s3.citizens[0].yaw = -std::f64::consts::FRAC_PI_2;
    s3.citizens[1].pos = [42.0, -5.0];
    s3.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
    // Check P1 when player approaches at x = 25.0 (5 m away).
    for step in 1..=12 {
        let t = 123.0 + step as f64 * 0.05;
        let px = 24.5 + step as f64 * 0.07;
        s3.set_player_kinematics([px, 0.0, -5.0], [1.4, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        s3.step(&net, &fleet, [30.0, -5.0], 12.0, t, 0.05, &[]);
    }
    let mut b_p1 = AgentBuffer::default();
    s3.write_output(&mut b_p1, [0.0, 0.0]);
    let r1 = b_p1.npc_rich.iter().find(|r| r.citizen_id == 1).unwrap();
    assert!(r1.valence <= -0.25, "P1 must retain negative valence at 120s (got {:.2})", r1.valence);
    assert!(r1.behavior.alert_weight >= 0.75, "P1 must lock high alert on returning bumper (got {:.2})", r1.behavior.alert_weight);

    // Check P2 when player approaches calmly at x = 37.0 (5 m away).
    s3.citizens[1].pos = [42.0, -5.0];
    s3.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
    for step in 1..=15 {
        let t = 126.0 + step as f64 * 0.05;
        let px = 36.5 + step as f64 * 0.07;
        s3.set_player_kinematics([px, 0.0, -5.0], [1.4, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        s3.step(&net, &fleet, [42.0, -5.0], 12.0, t, 0.05, &[]);
    }
    let mut b_p2 = AgentBuffer::default();
    s3.write_output(&mut b_p2, [0.0, 0.0]);
    let r2 = b_p2.npc_rich.iter().find(|r| r.citizen_id == 2).unwrap();
    eprintln!(
        "ROUND2 S3(120s): P1(val={:.2}, alert={:.2}, react={:?}) | P2(val={:.2}, smile={:.2}, react={:?})",
        r1.valence, r1.behavior.alert_weight, r1.behavior.reaction,
        r2.valence, r2.expression.smile, r2.behavior.reaction
    );
    assert!(r2.valence >= 0.25, "P2 must retain positive valence >= 0.25 at 120s (got {:.2})", r2.valence);
    assert!(r2.expression.smile >= 0.45, "P2 must show warm smile >= 0.45 (got {:.2})", r2.expression.smile);
    assert!(
        matches!(r2.behavior.reaction, NpcReactionKind::WarmGreet | NpcReactionKind::BriefNod),
        "P2 must warmly greet/nod on calm return, got {:?}", r2.behavior.reaction
    );

    // 3. S4 Rain realism: dry hunch == 0.0, rain-onset sky glance, ~20% umbrellas, spaced outward-facing awning shelter!
    let mut s4 = LifeSim::new(7320, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    s4.enable_routines = false;
    s4.enable_vehicles = false;
    s4.enable_social = false;
    s4.enable_behavior = true;
    for i in 0..100u32 {
        let c = make_walking_citizen(i, 7320, [42.0 + (i % 5) as f64, -5.0], [120.0, -5.0], std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
        s4.add_citizen(c);
    }
    // Dry step -> zero hunch!
    s4.rain_intensity = 0.0;
    for step in 1..=10 {
        s4.step(&net, &fleet, [45.0, -5.0], 12.0, step as f64 * 0.05, 0.05, &[]);
    }
    let dry_hunch_max = (0..100u32).map(|i| s4.citizen_behavior_cue(i, [0.0, 0.0]).posture_hunch).fold(0.0_f32, f32::max);
    assert_eq!(dry_hunch_max, 0.0, "fresh dry citizens must have posture_hunch == 0.0");
    // Sudden heavy rain onset -> brief upward sky-glance!
    s4.rain_intensity = 0.95;
    s4.step(&net, &fleet, [45.0, -5.0], 12.0, 0.55, 0.05, &[]);
    let sky_glances = (0..100u32)
        .filter(|&i| {
            let cue = s4.citizen_behavior_cue(i, [0.0, 0.0]);
            cue.alert_weight > 0.5 && cue.alert_target[1] > 2.5
        })
        .count();
    assert!(sky_glances >= 90, "rain onset must trigger upward sky-glance beat (got {sky_glances}/100)");
    // Continue 4 s -> ~80% shelter detours (~20% hold umbrellas).
    for step in 1..=80 {
        s4.step(&net, &fleet, [45.0, -5.0], 12.0, 0.55 + step as f64 * 0.05, 0.05, &[]);
    }
    let rain_detours = s4.behavior_stats().rain_shelter_detours;
    let umbrellas = s4.citizens.iter().filter(|c| c.held_prop == HeldPropKind::Umbrella).count();
    eprintln!("ROUND2 S4(100): dry_hunch={dry_hunch_max:.2}, sky_glances={sky_glances}, umbrellas={umbrellas}, rain_detours={rain_detours}");
    assert!((10..=32).contains(&umbrellas), "umbrella ownership should be ~20% (got {umbrellas}/100)");
    assert!((65..=92).contains(&rain_detours), "rain shelter detours should be ~75-85% (got {rain_detours}/100)");

    // Awning shelter spacing & outward facing check with 3 umbrella-less walkers near Corner Espresso (45, -5, normal=[0, 1]).
    let mut s4_aw = LifeSim::new(7321, places.clone(), StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    s4_aw.enable_routines = false;
    s4_aw.enable_vehicles = false;
    s4_aw.enable_social = false;
    s4_aw.enable_behavior = true;
    for i in 0..3u32 {
        let c = make_walking_citizen(i, 7321, [40.0 + i as f64 * 1.5, -5.0], [110.0, -5.0], std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
        s4_aw.add_citizen(c);
        s4_aw.set_citizen_umbrella(i, false);
    }
    s4_aw.rain_intensity = 0.95;
    for step in 1..=200 {
        s4_aw.step(&net, &fleet, [45.0, -5.0], 12.0, step as f64 * 0.05, 0.05, &[]);
    }
    for i in 0..3 {
        // Cafe door_normal is [0, 1] (+Z => yaw = 0.0 rad, facing street/rain outward!).
        let yaw = s4_aw.citizens[i].yaw;
        assert!(yaw.cos() > 0.80, "sheltered citizen {i} should face outward toward street/rain (+Z), got yaw={yaw:.2}");
        for j in (i + 1)..3 {
            let sep = (s4_aw.citizens[i].pos[0] - s4_aw.citizens[j].pos[0]).hypot(s4_aw.citizens[i].pos[1] - s4_aw.citizens[j].pos[1]);
            assert!(sep >= 0.85, "sheltered citizens {i} & {j} must space >= 0.85 m apart (got {sep:.2}m)");
        }
    }

    // 4. S5 Periodic pre-cut tailing glances (glance_back >= 0.85 during 0.85 s window, relaxes between windows).
    let mut s5 = LifeSim::new(7330, places, StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
    s5.enable_routines = false;
    s5.enable_vehicles = false;
    s5.enable_social = true;
    s5.enable_behavior = true;
    s5.add_citizen(make_walking_citizen(0, 7330, [15.0, -5.0], [150.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace));
    let mut high_glance_frames = 0usize;
    let mut relaxed_frames_after_onset = 0usize;
    for step in 1..=140 {
        let t = step as f64 * 0.05; // 7.0 s
        let wpos = s5.citizens[0].pos;
        let wspd = s5.citizens[0].speed.max(1.2);
        s5.set_player_kinematics([wpos[0] - 3.0, 0.0, wpos[1]], [wspd, 0.0, 0.0], std::f64::consts::FRAC_PI_2);
        s5.step(&net, &fleet, wpos, 12.0, t, 0.05, &[]);
        if t > 2.6 {
            let cue = s5.citizen_behavior_cue(0, [0.0, 0.0]);
            if cue.glance_back >= 0.85 && cue.alert_weight >= 0.85 && cue.alert_target[0].is_finite() {
                high_glance_frames += 1;
            } else if cue.glance_back < 0.45 {
                relaxed_frames_after_onset += 1;
            }
        }
    }
    eprintln!("ROUND2 S5 TAILING: high_glance_frames={high_glance_frames}, relaxed_between={relaxed_frames_after_onset}");
    assert!(high_glance_frames >= 20, "must show unmistakable periodic >=0.85 pre-cut tailing glances (got {high_glance_frames})");
    assert!(relaxed_frames_after_onset >= 15, "tailing glances must relax between periodic windows (got {relaxed_frames_after_onset})");
}

// ---------------------------------------------------------------------------
// (`--npc-behavior`) Spoken Dialogue, Multi-Turn Speech, Gossip, Barge-In & Physiology Tests
// ---------------------------------------------------------------------------

#[test]
fn behavior_dialogue_multi_turn_ab_turn_taking_and_micro_behaviors() {
    use eo_sim::dialogue::{DIALOGUE_LOOKAHEAD_MAX_S, DIALOGUE_LOOKAHEAD_MIN_S};
    use std::collections::BTreeMap;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let run_chat = || -> (Vec<DialogueEvent>, bool, bool, bool, bool) {
        let mut life = LifeSim::new(
            8101,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;

        let mut a = make_walking_citizen(1, 8101, [44.0, -5.0], [80.0, -5.0], std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
        a.personality = Personality { sociability: 0.90, patience: 0.80, volatility: 0.12, punctuality: 0.30 };
        a.held_prop = HeldPropKind::CoffeeCup;
        let mut b = make_walking_citizen(2, 8101, [46.2, -5.0], [10.0, -5.0], -std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
        b.personality = Personality { sociability: 0.88, patience: 0.82, volatility: 0.15, punctuality: 0.30 };
        life.add_citizen(a);
        life.add_citizen(b);
        life.social.graph.set_edge(
            1,
            2,
            RelationshipEdge {
                affinity: 0.86,
                familiarity: 0.92,
                kind: RelationKind::Friend,
                grievance: 0.0,
                last_interaction_s: f64::NEG_INFINITY,
            },
        );

        // Player standing 5 m away inside 14 m hearing radius.
        life.set_player_kinematics([45.0, 0.0, 0.0], [0.0, 0.0, 0.0], std::f64::consts::PI);

        let mut seen: BTreeMap<u64, DialogueEvent> = BTreeMap::new();
        let mut saw_a_speaking_b_nodding = false;
        let mut saw_b_speaking_a_nodding = false;
        let mut saw_valid_partner_pos = false;
        let mut saw_prebuffer_before_reply = false;

        let mut buf = AgentBuffer::default();
        for step in 1..=260 {
            let t = step as f64 * 0.05; // 13.0 seconds
            life.step(&net, &fleet, [45.0, -5.0], 10.0, t, 0.05, &[]);
            life.write_output(&mut buf, [0.0, 0.0]);
            for ev in &buf.npc_dialogue {
                if !seen.contains_key(&ev.utterance_id) {
                    if ev.lookahead_prebuffer && ev.turn_index >= 1 {
                        let lead = ev.started_at_s - t;
                        if (DIALOGUE_LOOKAHEAD_MIN_S - 0.1..=DIALOGUE_LOOKAHEAD_MAX_S + 0.1).contains(&lead) {
                            saw_prebuffer_before_reply = true;
                        }
                    }
                    seen.insert(ev.utterance_id, ev.clone());
                }
            }
            let ca = life.citizen_behavior_cue(1, [0.0, 0.0]);
            let cb = life.citizen_behavior_cue(2, [0.0, 0.0]);
            if ca.is_speaking && ca.speaking_emphasis > 0.15 && !cb.is_speaking {
                if cb.listening_nod > 0.05 {
                    saw_a_speaking_b_nodding = true;
                }
                if ca.conversation_partner_pos.iter().all(|v| v.is_finite())
                    && cb.conversation_partner_pos.iter().all(|v| v.is_finite())
                {
                    saw_valid_partner_pos = true;
                }
            }
            if cb.is_speaking && cb.speaking_emphasis > 0.15 && !ca.is_speaking && ca.listening_nod > 0.05 {
                saw_b_speaking_a_nodding = true;
            }
        }
        (
            seen.into_values().collect(),
            saw_a_speaking_b_nodding,
            saw_b_speaking_a_nodding,
            saw_valid_partner_pos,
            saw_prebuffer_before_reply,
        )
    };

    let (events, a_sp_b_nod, b_sp_a_nod, partner_pos_ok, prebuf_ok) = run_chat();
    let (events_replay, _, _, _, _) = run_chat();
    assert_eq!(events, events_replay, "multi-turn dialogue sequence must be bit-for-bit deterministic");

    let live_turns: Vec<&DialogueEvent> = events
        .iter()
        .filter(|e| !e.lookahead_prebuffer && e.listener_id.is_some())
        .collect();
    assert!(
        live_turns.len() >= 3,
        "expected >= 3 live A/B turns in 13 s chat, got {}: {:?}",
        live_turns.len(),
        live_turns.iter().map(|e| (e.speaker_id, e.turn_index, &e.text)).collect::<Vec<_>>()
    );
    // Verify alternating speakers A <-> B and monotonic turn indices 0, 1, 2...
    for w in live_turns.windows(2) {
        assert_ne!(w[0].speaker_id, w[1].speaker_id, "consecutive multi-turn speakers must alternate");
        assert_eq!(w[1].turn_index, w[0].turn_index + 1, "turn_index must increment monotonically");
        assert_eq!(w[1].listener_id, Some(w[0].speaker_id), "reply listener_id must address previous speaker");
        // Verify reply's SLM context JSON embeds the partner's actual previous line!
        let parsed: serde_json::Value =
            serde_json::from_str(&w[1].slm_context_json).expect("valid slm_context_json");
        assert_eq!(
            parsed["partner_last_line"].as_str(),
            Some(w[0].text.as_str()),
            "reply slm_context_json must ground on partner's last spoken line"
        );
    }
    // Verify pre-buffered reply text matches the exact live turn spoken when due!
    let prebuf_t1 = events.iter().find(|e| e.lookahead_prebuffer && e.turn_index == 1);
    let live_t1 = live_turns.iter().find(|e| e.turn_index == 1);
    assert!(prebuf_t1.is_some() && live_t1.is_some(), "turn 1 must be pre-buffered before playing live");
    assert_eq!(
        prebuf_t1.unwrap().text,
        live_t1.unwrap().text,
        "pre-buffered text must match live playback text for 0 ms cache hit"
    );
    assert!(prebuf_ok, "reply pre-buffer must fire 2..4 s ahead");
    assert!(a_sp_b_nod || b_sp_a_nod, "active listener must nod while partner speaks");
    assert!(partner_pos_ok, "conversation_partner_pos must be finite during active speech");
}

#[test]
fn behavior_dialogue_witness_gossip_spoken_aloud_after_incident() {
    use std::collections::BTreeMap;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(
        8202,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;

    let victim = make_walking_citizen(0, 8202, [10.0, -5.0], [120.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    let mut neighbor = make_walking_citizen(1, 8202, [60.0, -5.0], [5.0, -5.0], -std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    neighbor.personality = Personality { sociability: 0.85, patience: 0.70, volatility: 0.25, punctuality: 0.35 };
    life.add_citizen(victim);
    life.add_citizen(neighbor);
    life.social.graph.set_edge(
        0,
        1,
        RelationshipEdge {
            affinity: 0.82,
            familiarity: 0.90,
            kind: RelationKind::Neighbor,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );

    // 1. Player shoves Victim (0) while Neighbor (1) is 50 m away.
    life.set_player_kinematics([10.4, 0.0, -5.0], [0.0, 0.0, 0.0], 0.0);
    life.bump_walker(0, [10.4, 0.0, -5.0], 4.2, 1.0);

    // 2. Victim (0) walks over and meets Neighbor (1) at x ~ 59, player listening 6 m away.
    life.citizens[0].pos = [58.0, -5.0];
    life.citizens[0].yaw = std::f64::consts::FRAC_PI_2;
    life.citizens[1].pos = [60.0, -5.0];
    life.citizens[1].yaw = -std::f64::consts::FRAC_PI_2;
    life.set_player_kinematics([59.0, 0.0, 1.0], [0.0, 0.0, 0.0], std::f64::consts::PI);

    let mut seen: BTreeMap<u64, DialogueEvent> = BTreeMap::new();
    let mut buf = AgentBuffer::default();
    for step in 1..=160 {
        let t = 10.0 + step as f64 * 0.05;
        life.step(&net, &fleet, [59.0, -5.0], 12.0, t, 0.05, &[]);
        life.write_output(&mut buf, [0.0, 0.0]);
        for ev in &buf.npc_dialogue {
            seen.entry(ev.utterance_id).or_insert_with(|| ev.clone());
        }
    }

    let gossip_live: Vec<&DialogueEvent> = seen
        .values()
        .filter(|e| !e.lookahead_prebuffer && e.topic == DialogueTopic::WitnessGossip)
        .collect();
    assert!(
        gossip_live.len() >= 2,
        "witness gossip must be spoken aloud in multi-turn A->B exchange, got {:?}",
        gossip_live.iter().map(|e| (e.speaker_id, e.listener_id, e.turn_index, &e.text)).collect::<Vec<_>>()
    );
    assert!(life.dialogue_stats().witness_gossip_lines >= 2);
    assert!(
        gossip_live.iter().any(|e| e.speaker_id == 0 && e.listener_id == Some(1)),
        "victim must tell neighbor about the shove"
    );
    assert!(
        gossip_live.iter().any(|e| e.speaker_id == 1 && e.listener_id == Some(0) && e.turn_index >= 1),
        "neighbor must reply to victim's gossip"
    );
}

#[test]
fn behavior_dialogue_barge_in_interruption_on_bump_sprint_honk_and_rain() {
    use eo_sim::dialogue::PRIORITY_BARGE_IN;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    // Helper: create a chatting pair and advance until one citizen is actively mid-sentence.
    let setup_mid_sentence = |seed: u32| -> (LifeSim, u32, f64) {
        let mut life = LifeSim::new(
            seed,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;

        let mut a = make_walking_citizen(1, seed, [44.0, -5.0], [80.0, -5.0], std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
        a.personality = Personality { sociability: 0.92, patience: 0.70, volatility: 0.65, punctuality: 0.30 };
        let mut b = make_walking_citizen(2, seed, [46.0, -5.0], [10.0, -5.0], -std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
        b.personality = Personality { sociability: 0.90, patience: 0.70, volatility: 0.55, punctuality: 0.30 };
        life.add_citizen(a);
        life.add_citizen(b);
        life.set_citizen_umbrella(1, false);
        life.set_citizen_umbrella(2, false);
        life.social.graph.set_edge(
            1,
            2,
            RelationshipEdge {
                affinity: 0.85,
                familiarity: 0.9,
                kind: RelationKind::Friend,
                grievance: 0.0,
                last_interaction_s: f64::NEG_INFINITY,
            },
        );
        life.set_player_kinematics([45.0, 0.0, 2.0], [0.0, 0.0, 0.0], std::f64::consts::PI);

        for step in 1..=80 {
            let t = step as f64 * 0.05;
            life.step(&net, &fleet, [45.0, -5.0], 12.0, t, 0.05, &[]);
            if life.citizen_behavior_cue(1, [0.0, 0.0]).is_speaking {
                return (life, 1, t);
            }
            if life.citizen_behavior_cue(2, [0.0, 0.0]).is_speaking {
                return (life, 2, t);
            }
        }
        panic!("expected a mid-sentence speaker within 4 seconds");
    };

    // 1. Mid-sentence BUMP barge-in!
    let (mut life_bump, sp_bump, t_bump) = setup_mid_sentence(8301);
    let sp_pos = life_bump.citizens.iter().find(|c| c.id == sp_bump).unwrap().pos;
    life_bump.bump_walker(sp_bump, [sp_pos[0] + 0.3, 0.0, sp_pos[1]], 4.0, t_bump + 0.05);
    let mut buf = AgentBuffer::default();
    life_bump.write_output(&mut buf, [0.0, 0.0]);
    let bump_ev = buf
        .npc_dialogue
        .iter()
        .rev()
        .find(|e| e.speaker_id == sp_bump && e.topic == DialogueTopic::BumpReaction)
        .expect("bump barge-in event must fire immediately");
    assert!(bump_ev.interrupt_speaker, "mid-sentence bump must set interrupt_speaker=true");
    assert!(bump_ev.priority >= PRIORITY_BARGE_IN);
    assert!(life_bump.dialogue_stats().barge_in_interrupts >= 1);

    // 2. Mid-sentence CLOSE SPRINT THREAT barge-in (strictly before physical contact)!
    let (mut life_spr, sp_spr, t_spr) = setup_mid_sentence(8302);
    let sp_idx = life_spr.citizens.iter().position(|c| c.id == sp_spr).unwrap();
    let sp_p = life_spr.citizens[sp_idx].pos;
    let sp_yaw = life_spr.citizens[sp_idx].yaw;
    let (fs, fc) = sp_yaw.sin_cos();
    // Sprint straight toward speaker from 3.5 m ahead at 5.2 m/s!
    let mut saw_sprint_interrupt = false;
    for k in 1..=10 {
        let t = t_spr + k as f64 * 0.05;
        let dist = 3.5 - k as f64 * 0.24;
        life_spr.set_player_kinematics(
            [sp_p[0] + fs * dist, 0.0, sp_p[1] + fc * dist],
            [-fs * 5.2, 0.0, -fc * 5.2],
            eo_sim::geom::normalize_angle(sp_yaw + std::f64::consts::PI),
        );
        life_spr.step(&net, &fleet, sp_p, 12.0, t, 0.05, &[]);
        life_spr.write_output(&mut buf, [0.0, 0.0]);
        if buf
            .npc_dialogue
            .iter()
            .any(|e| e.speaker_id == sp_spr && e.topic == DialogueTopic::SprintStartle && e.interrupt_speaker)
        {
            saw_sprint_interrupt = true;
            break;
        }
    }
    assert!(saw_sprint_interrupt, "close sprint threat must barge in on mid-sentence speaker");

    // 3. Mid-sentence LOUD HONK barge-in!
    let (mut life_honk, sp_honk, t_honk) = setup_mid_sentence(8303);
    let h_pos = life_honk.citizens.iter().find(|c| c.id == sp_honk).unwrap().pos;
    life_honk.player_honk([h_pos[0], 0.0, h_pos[1] + 2.5], t_honk + 0.05);
    life_honk.write_output(&mut buf, [0.0, 0.0]);
    assert!(
        buf.npc_dialogue
            .iter()
            .any(|e| e.speaker_id == sp_honk && e.topic == DialogueTopic::HonkStartle && e.interrupt_speaker),
        "loud horn must interrupt mid-sentence speaker"
    );

    // 4. Mid-sentence SUDDEN HEAVY RAIN barge-in!
    let (mut life_rain, sp_rain, t_rain) = setup_mid_sentence(8304);
    life_rain.rain_intensity = 0.90;
    life_rain.step(&net, &fleet, [45.0, -5.0], 12.0, t_rain + 0.05, 0.05, &[]);
    life_rain.write_output(&mut buf, [0.0, 0.0]);
    assert!(
        buf.npc_dialogue.iter().any(|e| {
            e.speaker_id == sp_rain
                && e.topic == DialogueTopic::RainWeather
                && e.interrupt_speaker
                && e.emotion_tag == "wet_miserable"
        }),
        "sudden heavy rain without umbrella must interrupt mid-sentence speaker"
    );
}

#[test]
fn behavior_dialogue_lookahead_prebuffer_radius_and_far_culling() {
    use eo_sim::dialogue::{DIALOGUE_LOOKAHEAD_MAX_S, DIALOGUE_LOOKAHEAD_MIN_S};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(
        8401,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;

    let mut a = make_walking_citizen(1, 8401, [44.0, -5.0], [80.0, -5.0], std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
    a.personality = Personality { sociability: 0.92, patience: 0.80, volatility: 0.12, punctuality: 0.30 };
    let mut b = make_walking_citizen(2, 8401, [46.0, -5.0], [10.0, -5.0], -std::f64::consts::FRAC_PI_2, 2, PlaceKind::Cafe);
    b.personality = Personality { sociability: 0.92, patience: 0.80, volatility: 0.12, punctuality: 0.30 };
    life.add_citizen(a);
    life.add_citizen(b);
    life.social.graph.set_edge(
        1,
        2,
        RelationshipEdge {
            affinity: 0.88,
            familiarity: 0.95,
            kind: RelationKind::Friend,
            grievance: 0.0,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );

    let mut buf = AgentBuffer::default();

    // 1. Player 32 m away (> 24 m prebuffer radius): ZERO dialogue events!
    life.set_player_kinematics([45.0, 0.0, 27.0], [0.0, 0.0, 0.0], std::f64::consts::PI);
    for step in 1..=20 {
        life.step(&net, &fleet, [45.0, -5.0], 12.0, step as f64 * 0.05, 0.05, &[]);
        life.write_output(&mut buf, [0.0, 0.0]);
        assert!(buf.npc_dialogue.is_empty(), "beyond 24 m must emit zero dialogue events");
    }

    // 2. Player steps into lookahead ring at 19 m (14 m < d <= 24 m): emits lookahead_prebuffer=true 2..4 s ahead, NO live events yet!
    life.set_player_kinematics([45.0, 0.0, 14.0], [0.0, 0.0, 0.0], std::f64::consts::PI);
    let mut prebuf_ev: Option<DialogueEvent> = None;
    for step in 21..=45 {
        let t = step as f64 * 0.05;
        life.step(&net, &fleet, [45.0, -5.0], 12.0, t, 0.05, &[]);
        life.write_output(&mut buf, [0.0, 0.0]);
        for ev in &buf.npc_dialogue {
            assert!(
                ev.lookahead_prebuffer,
                "outside 14 m hearing radius must only emit lookahead_prebuffer=true, got live {:?}",
                ev.text
            );
            if prebuf_ev.is_none() {
                let lead = ev.started_at_s - t;
                assert!(
                    (DIALOGUE_LOOKAHEAD_MIN_S - 0.1..=DIALOGUE_LOOKAHEAD_MAX_S + 0.1).contains(&lead),
                    "lookahead lead must be 2..4 s, got {lead:.2} s"
                );
                prebuf_ev = Some(ev.clone());
            }
        }
    }
    let pre = prebuf_ev.expect("must emit lookahead pre-buffer in 14..24 m ring");

    // 3. Player walks inside 14 m (10 m away) and clock reaches started_at_s: exact pre-buffered line plays LIVE!
    life.set_player_kinematics([45.0, 0.0, 5.0], [0.0, 0.0, 0.0], std::f64::consts::PI);
    let mut matched_live = false;
    for step in 46..=140 {
        let t = step as f64 * 0.05;
        life.step(&net, &fleet, [45.0, -5.0], 12.0, t, 0.05, &[]);
        life.write_output(&mut buf, [0.0, 0.0]);
        if buf
            .npc_dialogue
            .iter()
            .any(|e| !e.lookahead_prebuffer && e.speaker_id == pre.speaker_id && e.text == pre.text)
        {
            matched_live = true;
            break;
        }
    }
    assert!(matched_live, "pre-buffered line must fire live with exact matching text upon entering 14 m");
}

#[test]
fn behavior_dialogue_non_repetition_across_50_citizens_and_voice_diversity() {
    use std::collections::{BTreeMap, HashSet};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(
        8501,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = false;
    life.enable_behavior = true;
    life.rain_intensity = 0.85;

    let mut voice_descs = HashSet::new();
    for i in 0..50u32 {
        let ang = (i as f64) * std::f64::consts::TAU / 50.0;
        let r = 3.0 + (i % 5) as f64 * 1.4;
        let c = make_walking_citizen(
            i,
            8501,
            [45.0 + ang.sin() * r, -5.0 + ang.cos() * r],
            [120.0, -5.0],
            std::f64::consts::FRAC_PI_2,
            2,
            PlaceKind::Cafe,
        );
        life.add_citizen(c);
        life.set_citizen_umbrella(i, i % 5 == 0);
        voice_descs.insert(life.citizen_voice_profile(i).timbre_descriptor);
    }
    assert!(
        voice_descs.len() >= 42,
        "expected >= 42 unique VoiceDesign descriptors across 50 citizens, got {}",
        voice_descs.len()
    );

    life.set_player_kinematics([45.0, 0.0, -5.0], [0.0, 0.0, 0.0], 0.0);
    let mut seen: BTreeMap<u64, DialogueEvent> = BTreeMap::new();
    let mut buf = AgentBuffer::default();
    for step in 1..=20 {
        let t = step as f64 * 0.05;
        life.step(&net, &fleet, [45.0, -5.0], 12.0, t, 0.05, &[]);
        life.write_output(&mut buf, [0.0, 0.0]);
        for ev in &buf.npc_dialogue {
            seen.entry(ev.utterance_id).or_insert_with(|| ev.clone());
        }
    }

    let mut unique_lines = HashSet::new();
    for ev in seen.values() {
        let wc = ev.text.split_whitespace().count();
        assert!((2..=14).contains(&wc), "unexpected word count {wc} in {:?}", ev.text);
        let parsed: serde_json::Value =
            serde_json::from_str(&ev.slm_context_json).expect("valid slm_context_json");
        assert_eq!(parsed["weather"], "heavy_rain");
        assert!(ev.world_pos.iter().all(|v| v.is_finite()));
        assert!(ev.speaker_yaw.is_finite());
        assert!(ev.est_duration_s > 0.4 && ev.est_duration_s.is_finite());
        unique_lines.insert(ev.text.clone());
    }
    assert!(
        seen.len() >= 45,
        "expected >= 45 citizens to react aloud in heavy rain, got {}",
        seen.len()
    );
    assert!(
        unique_lines.len() >= 38,
        "expected >= 38 unique non-repetitive lines across 50 citizens, got {} / {}",
        unique_lines.len(),
        seen.len()
    );
}

#[test]
fn behavior_dialogue_rain_wetness_and_sweat_exertion_accumulation_and_drying() {
    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(
        8601,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;

    // Citizen 0: outdoors, NO umbrella. Citizen 1: outdoors, WITH umbrella.
    let c0 = make_walking_citizen(0, 8601, [15.0, -5.0], [140.0, -5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    let c1 = make_walking_citizen(1, 8601, [15.0, 5.0], [140.0, 5.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    // Citizen 2: sprinting/exerting vs Citizen 3: calm strolling.
    let mut c2 = make_walking_citizen(2, 8601, [15.0, 20.0], [140.0, 20.0], std::f64::consts::FRAC_PI_2, 1, PlaceKind::Workplace);
    c2.speed = 3.2;
    let mut c3 = make_walking_citizen(3, 8601, [15.0, 30.0], [140.0, 30.0], std::f64::consts::FRAC_PI_2, 4, PlaceKind::ParkPlaza);
    c3.speed = 0.8;
    life.add_citizen(c0);
    life.add_citizen(c1);
    life.add_citizen(c2);
    life.add_citizen(c3);
    life.set_citizen_umbrella(0, false);
    life.set_citizen_umbrella(1, true);
    life.set_citizen_umbrella(2, true);
    life.set_citizen_umbrella(3, true);

    // Phase 1: 15 seconds of heavy rain (`0.90`); citizen 2 fleeing at high speed & high arousal.
    life.rain_intensity = 0.90;
    for step in 1..=150 {
        let t = step as f64 * 0.1;
        life.citizens[0].pos = [20.0, -5.0];
        life.citizens[1].pos = [20.0, 5.0];
        life.citizens[2].pos = [20.0, 20.0];
        life.citizens[2].speed = 3.1;
        {
            let em2 = life.social.emotion_mut(2);
            em2.arousal = 0.90;
            em2.anger = 0.75;
        }
        life.citizens[3].pos = [20.0, 30.0];
        life.citizens[3].speed = 0.7;
        life.step(&net, &fleet, [20.0, 0.0], 12.0, t, 0.1, &[]);
    }
    let wet_exposed = life.citizen_behavior_cue(0, [0.0, 0.0]).rain_wetness;
    let wet_umbrella = life.citizen_behavior_cue(1, [0.0, 0.0]).rain_wetness;
    let sweat_sprint = life.citizen_behavior_cue(2, [0.0, 0.0]).sweat_exertion;
    let sweat_calm = life.citizen_behavior_cue(3, [0.0, 0.0]).sweat_exertion;

    assert!(
        wet_exposed >= 0.50,
        "exposed citizen without umbrella must accumulate rain_wetness >= 0.50 (got {wet_exposed:.3})"
    );
    assert!(
        wet_umbrella <= 0.18 && wet_exposed > wet_umbrella + 0.35,
        "umbrella carrier must stay much drier ({wet_umbrella:.3} vs exposed {wet_exposed:.3})"
    );
    assert!(
        sweat_sprint >= 0.35,
        "sprinting/aroused citizen must build sweat_exertion >= 0.35 (got {sweat_sprint:.3})"
    );
    assert!(
        sweat_calm <= 0.05 && sweat_sprint > sweat_calm + 0.30,
        "calm strolling citizen must stay low sweat ({sweat_calm:.3} vs sprint {sweat_sprint:.3})"
    );

    // Phase 2: Citizen 0 ducks indoors at Corner Espresso while rain still falls outside;
    // Citizen 2 calms down and rests indoors. Both rain_wetness and sweat_exertion must dry monotonically!
    life.citizens[0].leg = CitizenLeg::InsidePortal {
        place_id: 2,
        place_kind: PlaceKind::Cafe,
        macro_dest: None,
        macro_progress: 0.0,
    };
    {
        let em2 = life.social.emotion_mut(2);
        em2.arousal = 0.0;
        em2.anger = 0.0;
        em2.stress = 0.0;
    }
    let mut prev_wet = wet_exposed;
    let mut prev_sweat = sweat_sprint;
    for step in 1..=120 {
        let t = 15.0 + step as f64 * 0.1;
        life.citizens[2].speed = 0.0;
        life.citizens[2].pos = [20.0, 20.0];
        life.step(&net, &fleet, [20.0, 0.0], 12.0, t, 0.1, &[]);
        let cur_wet = life.citizen_behavior_cue(0, [0.0, 0.0]).rain_wetness;
        let cur_sweat = life.citizen_behavior_cue(2, [0.0, 0.0]).sweat_exertion;
        assert!(cur_wet <= prev_wet + 1e-5, "rain_wetness must dry monotonically indoors");
        assert!(cur_sweat <= prev_sweat + 1e-5, "sweat_exertion must cool down monotonically at rest");
        prev_wet = cur_wet;
        prev_sweat = cur_sweat;
    }
    assert!(
        prev_wet < wet_exposed - 0.20,
        "rain_wetness must noticeably dry over 12 s indoors ({wet_exposed:.3} -> {prev_wet:.3})"
    );
    assert!(
        prev_sweat < sweat_sprint - 0.18,
        "sweat_exertion must noticeably decay over 12 s of rest ({sweat_sprint:.3} -> {prev_sweat:.3})"
    );
}

// ---------------------------------------------------------------------------
// (`--npc-stories` / `--npc-raw-dialogue`) Wave 2 End-to-End Integration Tests
// ---------------------------------------------------------------------------

#[test]
fn stories_disabled_preserves_exact_off_parity() {
    use eo_sim::crime::CrimeStats;
    use eo_sim::output::NpcActionCue;
    use eo_sim::stories::StoryStats;
    use std::hash::{Hash, Hasher};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();

    let run_once = |enable_behavior: bool| -> u64 {
        let mut cfg = RegionConfig::js_pool(6123, 10);
        cfg.npc_routines = true;
        cfg.npc_social = true;
        cfg.npc_behavior = enable_behavior;
        cfg.npc_stories = false;
        cfg.npc_raw_dialogue = false;
        assert!(!cfg.npc_stories && !cfg.npc_raw_dialogue);

        let mut reg = Region::new(&net, 0, cfg, Focus { x: 60.0, z: 0.0, yaw: 0.0 });
        reg.enable_life(
            &net,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
            16,
        );
        {
            let life = reg.life.as_ref().unwrap();
            assert!(!life.enable_stories);
            assert!(!life.raw_dialogue);
            assert!(
                life.citizens.iter().all(|c| !c.profile.is_unhoused),
                "populate_near must spawn zero unhoused citizens when enable_stories is false"
            );
        }

        let mut h = std::collections::hash_map::DefaultHasher::new();
        for step in 1..=90 {
            let t = step as f64 * FIXED_STEP_S;
            reg.set_player_pos(Some([50.0, 0.0, -5.0]));
            // Every opt-in story/crime SimCommand must be a clean no-op when npc_stories is off.
            match step {
                10 => reg.apply_command(
                    &net,
                    SimCommand::ShoveNpc {
                        walker_id: RESIDENT_WALKER_ID_BASE,
                        player_pos: [50.0, 0.0, -5.0],
                        player_yaw: 0.0,
                    },
                    t,
                ),
                20 => reg.apply_command(
                    &net,
                    SimCommand::StrikeNpc {
                        walker_id: RESIDENT_WALKER_ID_BASE,
                        player_pos: [50.0, 0.0, -5.0],
                        player_yaw: 0.0,
                    },
                    t,
                ),
                30 => reg.apply_command(
                    &net,
                    SimCommand::AttemptCarjack {
                        vehicle_id: eo_sim::life::RESIDENT_VEHICLE_ID_BASE,
                        player_pos: [50.0, 0.0, -5.0],
                        player_yaw: 0.0,
                        player_armed: true,
                    },
                    t,
                ),
                40 => reg.apply_command(
                    &net,
                    SimCommand::RobStore {
                        venue_id: 0,
                        player_pos: [50.0, 0.0, -5.0],
                        player_armed: true,
                    },
                    t,
                ),
                50 => reg.apply_command(
                    &net,
                    SimCommand::BrandishWeapon {
                        player_pos: [50.0, 0.0, -5.0],
                        player_yaw: 0.0,
                    },
                    t,
                ),
                _ => {}
            }
            reg.step(&net, t, FIXED_STEP_S);

            assert!(
                reg.emergency_director.units.is_empty()
                    && reg.emergency_director.stats.units_dispatched == 0,
                "EmergencyDirector must stay completely untouched when npc_stories is off"
            );
            for r in &reg.out.npc_rich {
                let b = r.behavior;
                assert_eq!(b.action_cue, NpcActionCue::None);
                assert_eq!(b.action_phase, 0.0);
                assert_eq!(b.action_dir_xz, [0.0, 0.0]);
                assert_eq!(b.fear_terror, 0.0);
                assert_eq!(b.shove_pain, 0.0);
                assert!(!b.is_unhoused);
                assert_eq!(b.smoke_phase, 0.0);
                if !enable_behavior {
                    assert_eq!(b.mouth_open_ao, 0.0);
                }
            }
            if step % 30 == 0 {
                for a in &reg.out.walkers {
                    a.pos.map(f32::to_bits).hash(&mut h);
                    (a.heading.to_bits(), a.speed.to_bits(), a.kind, a.flags, a.id).hash(&mut h);
                }
                for r in &reg.out.npc_rich {
                    (r.citizen_id, r.walker_id, r.social_state as u8, r.held_prop as u8).hash(&mut h);
                }
            }
        }
        let life = reg.life.as_mut().unwrap();
        assert_eq!(life.story_stats(), StoryStats::default());
        assert_eq!(life.crime_stats(), CrimeStats::default());
        assert!(life.drain_crime_dispatches().is_empty());
        h.finish()
    };

    // Bit-identical determinism both with behavior OFF and with behavior ON (stories OFF).
    assert_eq!(run_once(false), run_once(false));
    assert_eq!(run_once(true), run_once(true));
}

#[test]
fn stories_corner_hangout_smoking_friendship_and_unhoused_rain_shelter() {
    use eo_sim::dialogue::DialogueTopic;
    use eo_sim::output::NpcActionCue;
    use eo_sim::stories::UnhousedState;

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();

    let mut life = LifeSim::new(
        7101,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    life.enable_stories = true;

    // 5 sociable adult corner regulars clustered near Corner Espresso ([45.0, -5.0]).
    let spots = [
        [45.6, -3.4],
        [46.8, -3.2],
        [47.9, -3.5],
        [46.2, -2.3],
        [47.4, -2.2],
    ];
    for (idx, pos) in spots.iter().enumerate() {
        let cid = idx as u32;
        let mut c = make_walking_citizen(cid, 7101, *pos, [145.0, -5.0], 0.0, 2, PlaceKind::Cafe);
        // Sociability in [0.42, 0.56] keeps them as neighborhood CornerRegulars rather than buskers.
        c.personality = Personality {
            sociability: 0.52,
            patience: 0.78,
            volatility: 0.16,
            punctuality: 0.35,
        };
        c.speed = 0.9;
        c.profile.occupation = Occupation::OfficeWorker;
        life.add_citizen(c);
    }
    // Seed initial acquaintance/friend ties among the cluster so hangout spawns cleanly.
    for i in 0..5u32 {
        for j in (i + 1)..5u32 {
            life.social.graph.set_edge(
                i,
                j,
                RelationshipEdge {
                    affinity: 0.42,
                    familiarity: 0.45,
                    kind: RelationKind::Acquaintance,
                    grievance: 0.0,
                    last_interaction_s: f64::NEG_INFINITY,
                },
            );
        }
    }
    let initial_affinity_sum: f32 = (0..5u32)
        .flat_map(|i| ((i + 1)..5u32).map(move |j| (i, j)))
        .filter_map(|(i, j)| life.social.graph.get(i, j).map(|e| e.affinity + e.familiarity))
        .sum();

    // Unhoused resident resting nearby with a cart, outdoors near Corner Espresso awning.
    let unhoused_id = 10u32;
    let mut unhoused = make_walking_citizen(
        unhoused_id,
        7101,
        [52.0, -3.2],
        [52.0, -3.2],
        0.0,
        4,
        PlaceKind::ParkPlaza,
    );
    unhoused.profile.occupation = Occupation::Unemployed;
    unhoused.profile.is_unhoused = true;
    unhoused.held_prop = HeldPropKind::ShoppingCart;
    life.add_citizen(unhoused);

    life.player_pos = Some([46.5, 0.0, -1.5]);

    let mut saw_hangout_cue = false;
    let mut saw_smoke_puff = false;
    let mut saw_hangout_dialogue = false;
    let mut saw_unhoused_cue = false;

    // Phase 1: 35 s dry weather -> corner hangout with wall-lean/smoke/coffee, friendship growth & unhoused routine.
    for step in 1..=350 {
        let t = step as f64 * 0.1;
        life.step(&net, &fleet, [47.0, -3.0], 14.0, t, 0.1, &[]);
        let mut buf = AgentBuffer::default();
        life.write_output(&mut buf, [0.0, 0.0]);
        for r in &buf.npc_rich {
            if matches!(
                r.behavior.action_cue,
                NpcActionCue::WallLean | NpcActionCue::SmokePuff | NpcActionCue::CoffeeSip
            ) {
                saw_hangout_cue = true;
            }
            if r.behavior.action_cue == NpcActionCue::SmokePuff && r.behavior.smoke_phase > 0.0 {
                saw_smoke_puff = true;
            }
            if r.citizen_id == unhoused_id {
                assert!(r.behavior.is_unhoused, "unhoused flag must flow to NpcBehaviorCue");
                if matches!(
                    r.behavior.action_cue,
                    NpcActionCue::UnhousedSit | NpcActionCue::CartPush
                ) {
                    saw_unhoused_cue = true;
                }
            }
        }
        for ev in &buf.npc_dialogue {
            if matches!(ev.topic, DialogueTopic::CornerHangout | DialogueTopic::SmokeBreak) {
                saw_hangout_dialogue = true;
            }
        }
    }

    let after_affinity_sum: f32 = (0..5u32)
        .flat_map(|i| ((i + 1)..5u32).map(move |j| (i, j)))
        .filter_map(|(i, j)| life.social.graph.get(i, j).map(|e| e.affinity + e.familiarity))
        .sum();
    let stats_dry = life.story_stats();

    assert!(
        stats_dry.hangouts_spawned >= 1,
        "expected CornerHangout to spawn among corner regulars (stats={stats_dry:?})"
    );
    assert!(saw_hangout_cue, "expected WallLean/SmokePuff/CoffeeSip action_cue on hangout members");
    assert!(saw_smoke_puff, "expected active SmokePuff cycle with smoke_phase > 0");
    assert!(saw_hangout_dialogue, "expected CornerHangout/SmokeBreak spoken dialogue events");
    assert!(
        stats_dry.relationship_deltas_emitted >= 1 && after_affinity_sum > initial_affinity_sum,
        "hangout must organically grow affinity/familiarity ({initial_affinity_sum:.2} -> {after_affinity_sum:.2})"
    );
    assert!(saw_unhoused_cue, "expected UnhousedSit/CartPush action_cue for unhoused resident");

    // Phase 2: Rain onset (`0.72 >= 0.25`) -> unhoused resident proactively seeks Corner Espresso awning
    // without spawning a commuter umbrella!
    life.rain_intensity = 0.72;
    let mut saw_rain_shelter = false;
    let mut dist_to_awning_start = f64::NAN;
    let awning_pos = [45.0, -5.0];
    for step in 1..=160 {
        let t = 35.0 + step as f64 * 0.1;
        if step == 1 {
            let p = life.citizen_pos(unhoused_id).unwrap();
            dist_to_awning_start = (p[0] - awning_pos[0]).hypot(p[2] - awning_pos[1]);
        }
        life.step(&net, &fleet, [47.0, -3.0], 14.0, t, 0.1, &[]);
        if matches!(
            life.story_director().unhoused_state(unhoused_id),
            Some(UnhousedState::SeekingRainShelter { .. })
        ) {
            saw_rain_shelter = true;
        }
        let uc = life.citizens.iter().find(|c| c.id == unhoused_id).unwrap();
        assert_ne!(
            uc.held_prop,
            HeldPropKind::Umbrella,
            "unhoused resident seeks awning shelter rather than spawning a commuter umbrella"
        );
    }
    let end_p = life.citizen_pos(unhoused_id).unwrap();
    let dist_to_awning_end = (end_p[0] - awning_pos[0]).hypot(end_p[2] - awning_pos[1]);
    assert!(
        saw_rain_shelter && life.story_stats().unhoused_shelter_seeks >= 1,
        "rain >= 0.25 must trigger UnhousedState::SeekingRainShelter"
    );
    assert!(
        dist_to_awning_end < dist_to_awning_start - 1.5 || dist_to_awning_end <= 2.5,
        "unhoused resident must physically move toward awning shelter ({dist_to_awning_start:.2}m -> {dist_to_awning_end:.2}m)"
    );
}

#[test]
fn stories_autonomous_npc_brawl_gossip_and_witness_911_police_dispatch() {
    use eo_sim::dialogue::DialogueTopic;
    use eo_sim::output::{FLAG_EMERGENCY_STROBE, KIND_POLICE, NpcActionCue};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();

    let mut cfg = RegionConfig::js_pool(7202, 0);
    cfg.vehicle_pool = 4;
    cfg.npc_routines = false;
    cfg.npc_vehicles = false;
    cfg.npc_social = true;
    cfg.npc_behavior = true;
    cfg.npc_stories = true;
    // Deliberately leave `--traffic-emergencies` OFF to prove standalone 911 police dispatch!
    cfg.incidents.incidents = false;
    cfg.incidents.emergencies = false;

    let mut reg = Region::new(&net, 0, cfg, Focus { x: 60.0, z: -5.0, yaw: 0.0 });
    let mut life = LifeSim::new(
        7202,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    life.enable_stories = true;

    // Two volatile enemies meeting face-to-face on the sidewalk at x = 60, z = -5.
    for (cid, pos, yaw) in [
        (0u32, [59.0, -5.0], std::f64::consts::FRAC_PI_2),
        (1u32, [61.0, -5.0], -std::f64::consts::FRAC_PI_2),
    ] {
        let mut c = make_walking_citizen(cid, 7202, pos, [145.0, -5.0], yaw, 1, PlaceKind::Workplace);
        c.personality = Personality {
            sociability: 0.25,
            patience: 0.06,
            volatility: 0.96,
            punctuality: 0.30,
        };
        life.add_citizen(c);
    }
    life.social.graph.set_edge(
        0,
        1,
        RelationshipEdge {
            affinity: -0.95,
            familiarity: 0.90,
            kind: RelationKind::Enemy,
            grievance: 0.90,
            last_interaction_s: f64::NEG_INFINITY,
        },
    );

    // 8 adult outdoor bystanders nearby to witness, film, scatter, dial 911, and absorb gossip!
    for i in 0..8u32 {
        let cid = 10 + i;
        let angle = (i as f64) * std::f64::consts::TAU / 8.0;
        let pos = [60.0 + angle.cos() * 7.5, -5.0 + angle.sin() * 5.0];
        let mut b = make_walking_citizen(cid, 7202, pos, [145.0, -5.0], 0.0, 4, PlaceKind::ParkPlaza);
        b.personality = Personality {
            sociability: 0.35 + (i as f32) * 0.07,
            patience: 0.65,
            volatility: 0.22,
            punctuality: 0.45,
        };
        life.add_citizen(b);
    }
    life.player_pos = Some([60.0, 0.0, -2.0]);
    reg.install_life(life);

    let mut saw_brawl_cue = false;
    let mut saw_bystander_cue = false;
    let mut saw_911_dialogue = false;
    let mut saw_police_cruiser = false;

    for step in 1..=650 {
        let t = step as f64 * 0.05;
        reg.step(&net, t, 0.05);
        for r in &reg.out.npc_rich {
            if matches!(
                r.behavior.action_cue,
                NpcActionCue::ShoveRecoil
                    | NpcActionCue::BrawlGuard
                    | NpcActionCue::BrawlWindup
                    | NpcActionCue::BrawlStrike
                    | NpcActionCue::BrandishThreat
            ) {
                saw_brawl_cue = true;
            }
            if matches!(
                r.behavior.action_cue,
                NpcActionCue::FilmPhone | NpcActionCue::Dial911 | NpcActionCue::PanicCower
            ) {
                saw_bystander_cue = true;
            }
        }
        for ev in &reg.out.npc_dialogue {
            if ev.topic == DialogueTopic::Witness911Call {
                saw_911_dialogue = true;
            }
        }
        if reg
            .out
            .vehicles
            .iter()
            .any(|v| v.kind == KIND_POLICE && (v.flags & FLAG_EMERGENCY_STROBE != 0))
        {
            saw_police_cruiser = true;
        }
    }

    let life = reg.life.as_ref().unwrap();
    let sstats = life.story_stats();
    let bystander_memories: usize = (10..18u32).map(|id| life.citizen_memory_count(id)).sum();

    assert!(sstats.brawls_spawned >= 1, "rivals must spawn autonomous NpcFrictionAndBrawl (stats={sstats:?})");
    assert!(saw_brawl_cue, "combatants must emit ShoveRecoil/Brawl action cues");
    assert!(saw_bystander_cue, "bystanders must emit FilmPhone/Dial911/PanicCower cues");
    assert!(sstats.gossip_seeds_emitted >= 1 && bystander_memories >= 1, "brawl aftermath must seed episodic gossip memories");
    assert!(sstats.witness_911_calls >= 1, "witnesses must complete 911 call on brawl");
    assert!(saw_911_dialogue, "Witness911 event must emit spoken Witness911Call dialogue");
    assert!(
        reg.emergency_director.stats.units_dispatched >= 1 && saw_police_cruiser,
        "autonomous brawl 911 call must dispatch KIND_POLICE cruiser with strobe via EmergencyDirector"
    );
}

#[test]
fn crime_escalating_shove_to_brawl_and_raw_dialogue_register() {
    use eo_sim::behavior::ExtendedPersonality;
    use eo_sim::crime::ShoveEscalationStage;
    use eo_sim::dialogue::DialogueTopic;
    use eo_sim::output::{FLAG_EMERGENCY_STROBE, KIND_POLICE, NpcActionCue};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();

    // Find a deterministic citizen ID with high courage (`>= 0.60`) so 2nd shove pushes back
    // and 3rd shove enters `MeleeBrawl` reliably.
    let seed = 7303u32;
    let target_cid = (1..200u32)
        .find(|&id| {
            let ext = ExtendedPersonality::for_citizen(
                id,
                seed,
                Personality { sociability: 0.4, patience: 0.15, volatility: 0.88, punctuality: 0.4 },
            );
            ext.courage >= 0.65
        })
        .expect("high-courage citizen ID");

    let run_escalation = |raw_dialogue: bool| -> (Vec<String>, Vec<String>, bool, bool, bool, u64) {
        let mut cfg = RegionConfig::js_pool(seed, 0);
        cfg.vehicle_pool = 2;
        cfg.npc_routines = false;
        cfg.npc_vehicles = false;
        cfg.npc_social = true;
        cfg.npc_behavior = true;
        cfg.npc_stories = true;
        cfg.npc_raw_dialogue = raw_dialogue;

        let mut reg = Region::new(&net, 0, cfg, Focus { x: 50.0, z: -5.0, yaw: 0.0 });
        let mut life = LifeSim::new(
            seed,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_routines = false;
        life.enable_vehicles = false;
        life.enable_social = true;
        life.enable_behavior = true;
        life.enable_stories = true;
        life.set_raw_dialogue(raw_dialogue);

        let mut target = make_walking_citizen(
            target_cid,
            seed,
            [50.0, -5.0],
            [145.0, -5.0],
            0.0,
            1,
            PlaceKind::Workplace,
        );
        target.personality = Personality {
            sociability: 0.35,
            patience: 0.12,
            volatility: 0.90,
            punctuality: 0.40,
        };
        let target_wid = target.walker_id;
        life.add_citizen(target);

        // 5 nearby adult witnesses so brawl triggers witness scatter/film/911 dispatch.
        for i in 0..5u32 {
            let wid_cid = 300 + i;
            let pos = [54.0 + (i as f64) * 1.5, -5.0 + if i % 2 == 0 { 2.5 } else { -2.5 }];
            let w = make_walking_citizen(wid_cid, seed, pos, [145.0, -5.0], 0.0, 4, PlaceKind::ParkPlaza);
            life.add_citizen(w);
        }
        life.player_pos = Some([49.0, 0.0, -5.0]);
        reg.install_life(life);

        let mut texts = Vec::new();
        let mut registers = Vec::new();
        let mut seen_ids = std::collections::HashSet::new();
        let mut saw_recoil = false;
        let mut saw_push_back = false;
        let mut saw_brawl_strike = false;

        // 1st shove at t = 0.1 s -> ShoveRecoil
        reg.apply_command(
            &net,
            SimCommand::ShoveNpc { walker_id: target_wid, player_pos: [49.0, 0.0, -5.0], player_yaw: 0.0 },
            0.1,
        );
        for s in 1..=8 {
            let t = 0.1 + s as f64 * 0.05;
            reg.step(&net, t, 0.05);
            if let Some(r) = reg.out.npc_rich.iter().find(|r| r.citizen_id == target_cid) {
                if r.behavior.action_cue == NpcActionCue::ShoveRecoil && r.behavior.shove_pain > 0.5 {
                    saw_recoil = true;
                }
            }
            for ev in &reg.out.npc_dialogue {
                if ev.topic == DialogueTopic::ShoveEscalation && seen_ids.insert(ev.utterance_id) {
                    let v: serde_json::Value = serde_json::from_str(&ev.slm_context_json).unwrap();
                    registers.push(v["register"].as_str().unwrap_or("").to_string());
                    texts.push(ev.text.clone());
                }
            }
        }
        assert_eq!(
            reg.life.as_ref().unwrap().crime_director().shove_state(target_cid).map(|s| s.stage),
            Some(ShoveEscalationStage::ShoveRecoil)
        );

        // 2nd shove at t = 0.6 s -> AggressivePushBack
        reg.apply_command(
            &net,
            SimCommand::ShoveNpc { walker_id: target_wid, player_pos: [49.0, 0.0, -5.0], player_yaw: 0.0 },
            0.6,
        );
        for s in 1..=8 {
            let t = 0.6 + s as f64 * 0.05;
            reg.step(&net, t, 0.05);
            if let Some(r) = reg.out.npc_rich.iter().find(|r| r.citizen_id == target_cid) {
                if r.behavior.action_cue == NpcActionCue::PushBack {
                    saw_push_back = true;
                }
            }
            for ev in &reg.out.npc_dialogue {
                if ev.topic == DialogueTopic::ShoveEscalation && seen_ids.insert(ev.utterance_id) {
                    let v: serde_json::Value = serde_json::from_str(&ev.slm_context_json).unwrap();
                    registers.push(v["register"].as_str().unwrap_or("").to_string());
                    texts.push(ev.text.clone());
                }
            }
        }
        assert_eq!(
            reg.life.as_ref().unwrap().crime_director().shove_state(target_cid).map(|s| s.stage),
            Some(ShoveEscalationStage::AggressivePushBack)
        );

        // 3rd shove at t = 1.2 s -> MeleeBrawl + witnesses + 911 completion -> police dispatch!
        reg.apply_command(
            &net,
            SimCommand::ShoveNpc { walker_id: target_wid, player_pos: [49.0, 0.0, -5.0], player_yaw: 0.0 },
            1.2,
        );
        for s in 1..=120 {
            let t = 1.2 + s as f64 * 0.05;
            reg.step(&net, t, 0.05);
            if let Some(r) = reg.out.npc_rich.iter().find(|r| r.citizen_id == target_cid) {
                if r.behavior.action_cue == NpcActionCue::BrawlStrike {
                    saw_brawl_strike = true;
                }
            }
            for ev in &reg.out.npc_dialogue {
                if ev.topic == DialogueTopic::ShoveEscalation && seen_ids.insert(ev.utterance_id) {
                    let v: serde_json::Value = serde_json::from_str(&ev.slm_context_json).unwrap();
                    registers.push(v["register"].as_str().unwrap_or("").to_string());
                    texts.push(ev.text.clone());
                }
            }
        }

        let police_count = reg
            .out
            .vehicles
            .iter()
            .filter(|v| v.kind == KIND_POLICE && (v.flags & FLAG_EMERGENCY_STROBE != 0))
            .count() as u64;
        assert!(reg.life.as_ref().unwrap().crime_stats().brawls_started >= 1);
        (texts, registers, saw_recoil, saw_push_back, saw_brawl_strike, police_count)
    };

    let (everyday_lines, everyday_regs, r1, p1, b1, pol1) = run_escalation(false);
    let (raw_lines, raw_regs, r2, p2, b2, pol2) = run_escalation(true);

    assert!(r1 && r2, "1st shove must emit ShoveRecoil cue with shove_pain");
    assert!(p1 && p2, "2nd shove must emit PushBack cue");
    assert!(b1 && b2, "3rd shove must cycle through MeleeBrawl BrawlStrike cue");
    assert!(pol1 >= 1 && pol2 >= 1, "brawl witnesses must call 911 and dispatch police");
    assert!(everyday_lines.len() >= 3 && raw_lines.len() >= 3, "expected >= 3 shove escalation lines");
    assert!(everyday_regs.iter().all(|r| r == "everyday"), "default register must be everyday: {everyday_regs:?}");
    assert!(raw_regs.iter().all(|r| r == "raw_street"), "opt-in raw register must be raw_street: {raw_regs:?}");
    assert_ne!(everyday_lines, raw_lines, "raw_street register must produce distinct gritty escalation lines");
}

#[test]
fn crime_occupied_carjacking_outcomes_and_passenger_bail() {
    use eo_sim::behavior::ExtendedPersonality;
    use eo_sim::crime::CarjackOutcome;
    use eo_sim::dialogue::DialogueTopic;
    use eo_sim::output::{AUDIO_EVENT_TIRE_CHIRP, NpcActionCue};

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let fleet = Fleet::default();
    let seed = 7404u32;

    let lane = net.alive_lanes().find(|&l| net.lanes[l as usize].length >= 80.0).unwrap();
    let lref = &net.lanes[lane as usize];
    let (lx, lz, ldx, ldz, _) = eo_sim::geom::at_arc(&lref.pts, &lref.cum, 20.0);
    let lyaw = ldx.atan2(ldz);

    let make_driving_life = |driver_id: u32, driver_pers: Personality, braking: bool, speed: f64| -> (LifeSim, u32) {
        let mut life = LifeSim::new(
            seed,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_routines = false;
        life.enable_vehicles = true;
        life.enable_social = true;
        life.enable_behavior = true;
        life.enable_stories = true;

        let vid = eo_sim::life::RESIDENT_VEHICLE_ID_BASE + driver_id;
        let mut c = make_walking_citizen(driver_id, seed, [lx, lz], [lx + 60.0, lz], lyaw, 1, PlaceKind::Workplace);
        c.personality = driver_pers;
        c.owned_car = Some(OwnedVehicle {
            vehicle_id: vid,
            kind: 0,
            body_hint: VehicleBodyHint::Sedan,
            len: 4.6,
            wid: 1.9,
            home_stall: None,
            current_stall: None,
            pos: [lx, lz],
            heading: lyaw,
            speed,
            travelled: 0.0,
            lane,
            arc: 20.0,
            braking,
            turn_side: 0,
            driver_door_open: 0.0,
            passenger_door_open: 0.0,
            lock_flash: false,
            parked: false,
            stop_hold_s: 0.0,
            stop_released: true,
            horn_timer_s: 0.0,
        });
        c.leg = CitizenLeg::Driving {
            dest_place: 1,
            dest_stall: None,
            route: eo_sim::routing::LaneRoute {
                steps: vec![eo_sim::routing::LaneStep { lane, next_link: eo_sim::vehicles::NO_LINK }],
                start_arc: 20.0,
                goal_arc: net.lanes[lane as usize].length - 5.0,
                total_length_m: net.lanes[lane as usize].length - 25.0,
                estimated_time_s: 10.0,
            },
            step_idx: 0,
        };
        life.add_citizen(c);
        life.player_pos = Some([lx + 1.5, 0.0, lz]);
        (life, vid)
    };

    // --- Branch A: LockAndPanicDrive (engine running, clear lane, unarmed) ---
    let drv_lock = (1..200u32)
        .find(|&id| {
            let p = Personality { sociability: 0.5, patience: 0.65, volatility: 0.40, punctuality: 0.5 };
            let ext = ExtendedPersonality::for_citizen(id, seed, p);
            ext.courage >= 0.40 && ext.courage <= 0.70
        })
        .unwrap();
    let (mut life_a, vid_a) = make_driving_life(
        drv_lock,
        Personality { sociability: 0.5, patience: 0.65, volatility: 0.40, punctuality: 0.5 },
        false,
        4.0,
    );
    let enc_a = life_a
        .player_attempt_carjack(vid_a, [lx + 1.5, 0.0, lz], lyaw, false, 0.1)
        .expect("occupied carjacking must start encounter");
    assert_eq!(
        life_a.crime_director().carjacking(enc_a).unwrap().outcome,
        CarjackOutcome::LockAndPanicDrive
    );
    let mut peak_speed_a = 0.0_f64;
    let mut saw_tire_chirp = false;
    for s in 1..=60 {
        let t = 0.1 + s as f64 * 0.05;
        life_a.step(&net, &fleet, [lx, lz], 12.0, t, 0.05, &[]);
        if let Some(car) = &life_a.citizens[0].owned_car {
            peak_speed_a = peak_speed_a.max(car.speed);
        }
        if life_a.citizens[0].car_audio_events & AUDIO_EVENT_TIRE_CHIRP != 0 {
            saw_tire_chirp = true;
        }
    }
    assert!(
        life_a.citizens[0].owned_car.is_some(),
        "LockAndPanicDrive driver must keep owned_car and speed away"
    );
    assert!(peak_speed_a >= 10.5, "evading car must accelerate to panic escape speed (peak={peak_speed_a:.2})");
    assert!(saw_tire_chirp, "LockAndPanicDrive must emit AUDIO_EVENT_TIRE_CHIRP");
    assert_eq!(life_a.crime_stats().carjack_lock_escapes, 1);

    // --- Branch B: PullOutStruggle + CurbTumble + 3 Passengers bailing opposite door ---
    let drv_struggle = (1..200u32)
        .find(|&id| {
            let p = Personality { sociability: 0.4, patience: 0.25, volatility: 0.72, punctuality: 0.5 };
            ExtendedPersonality::for_citizen(id, seed, p).courage >= 0.60
        })
        .unwrap();
    let (mut life_b, vid_b) = make_driving_life(
        drv_struggle,
        Personality { sociability: 0.4, patience: 0.25, volatility: 0.72, punctuality: 0.5 },
        true,
        0.0,
    );
    // Add 3 passengers registered inside the occupied car!
    let pax_ids = vec![501u32, 502, 503];
    for &pid in &pax_ids {
        let mut p = make_walking_citizen(pid, seed, [lx, lz], [lx + 20.0, lz], lyaw, 1, PlaceKind::Workplace);
        p.materialized = false;
        p.leg = CitizenLeg::InsidePortal {
            place_id: 0,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.0,
        };
        life_b.add_citizen(p);
    }
    life_b.set_vehicle_passengers(vid_b, pax_ids.clone());
    let enc_b = life_b
        .player_attempt_carjack(vid_b, [lx + 1.5, 0.0, lz], lyaw, false, 0.1)
        .expect("boxed-in occupied carjacking must start encounter");
    assert_eq!(
        life_b.crime_director().carjacking(enc_b).unwrap().outcome,
        CarjackOutcome::PullOutStruggle
    );
    let mut saw_door_struggle = false;
    let mut saw_curb_tumble = false;
    for s in 1..=100 {
        let t = 0.1 + s as f64 * 0.05;
        life_b.step(&net, &fleet, [lx, lz], 12.0, t, 0.05, &[]);
        let mut buf = AgentBuffer::default();
        life_b.write_output(&mut buf, [0.0, 0.0]);
        if let Some(r) = buf.npc_rich.iter().find(|r| r.citizen_id == drv_struggle) {
            if r.behavior.action_cue == NpcActionCue::CarDoorStruggle {
                saw_door_struggle = true;
            }
            if r.behavior.action_cue == NpcActionCue::CurbTumble && r.behavior.shove_pain > 0.5 {
                saw_curb_tumble = true;
            }
        }
    }
    assert!(saw_door_struggle, "PullOutStruggle must emit CarDoorStruggle action_cue");
    assert!(saw_curb_tumble, "PullOutStruggle must transition into CurbTumble with shove_pain");
    assert!(life_b.citizens[0].owned_car.is_none(), "driver must be ejected and car captured after struggle");
    for &pid in &pax_ids {
        let pc = life_b.citizens.iter().find(|c| c.id == pid).unwrap();
        assert!(pc.materialized, "passenger {pid} must materialize & bail out onto street");
    }

    // --- Branch C: ComplyAndBail (armed player) ---
    let drv_comply = (1..200u32)
        .find(|&id| {
            let p = Personality { sociability: 0.6, patience: 0.70, volatility: 0.25, punctuality: 0.5 };
            ExtendedPersonality::for_citizen(id, seed, p).courage <= 0.45
        })
        .unwrap();
    let (mut life_c, vid_c) = make_driving_life(
        drv_comply,
        Personality { sociability: 0.6, patience: 0.70, volatility: 0.25, punctuality: 0.5 },
        true,
        0.0,
    );
    let enc_c = life_c
        .player_attempt_carjack(vid_c, [lx + 1.5, 0.0, lz], lyaw, true, 0.1)
        .expect("armed carjacking must start encounter");
    assert_eq!(
        life_c.crime_director().carjacking(enc_c).unwrap().outcome,
        CarjackOutcome::ComplyAndBail
    );
    let mut saw_hands_up = false;
    let mut saw_comply_line = false;
    for s in 1..=60 {
        let t = 0.1 + s as f64 * 0.05;
        life_c.step(&net, &fleet, [lx, lz], 12.0, t, 0.05, &[]);
        let mut buf = AgentBuffer::default();
        life_c.write_output(&mut buf, [0.0, 0.0]);
        if let Some(r) = buf.npc_rich.iter().find(|r| r.citizen_id == drv_comply) {
            if r.behavior.action_cue == NpcActionCue::HandsUpSurrender && r.behavior.fear_terror >= 0.85 {
                saw_hands_up = true;
            }
        }
        if buf.npc_dialogue.iter().any(|ev| ev.topic == DialogueTopic::CarjackingComply) {
            saw_comply_line = true;
        }
    }
    assert!(saw_hands_up, "ComplyAndBail must emit HandsUpSurrender with high fear_terror");
    assert!(saw_comply_line, "ComplyAndBail must emit CarjackingComply spoken dialogue");
    assert!(life_c.citizens[0].owned_car.is_none(), "ComplyAndBail must release car cleanly");
}

#[test]
fn crime_store_robbery_cashier_shoppers_silent_alarm_and_emergency_dispatch() {
    use eo_sim::behavior::ExtendedPersonality;
    use eo_sim::crime::{CashierRobberyStage, classify_cashier_branch};
    use eo_sim::dialogue::{DialogueTopic, EMOTION_WHISPERED_911};
    use eo_sim::emergency::ResponderPhase;
    use eo_sim::output::{
        AUDIO_EVENT_SILENT_ALARM, FLAG_EMERGENCY_STROBE, KIND_POLICE, NpcActionCue,
    };

    let (_, timing) = load_timing();
    let net = synthetic_city_network(timing);
    let places = behavior_test_places();
    let seed = 7505u32;

    // Register a walkable Bay Market-style supermarket venue right beside the synthetic street (`[110.0, 5.0]`).
    let mut bm = bay_market_layout(1.0, 0.0);
    let shift_x = 110.0 - bm.door_center[0];
    let shift_z = 5.0 - bm.door_center[2];
    bm.door_center[0] += shift_x;
    bm.door_center[2] += shift_z;
    bm.entrance_outside[0] += shift_x;
    bm.entrance_outside[2] += shift_z;
    bm.entrance_inside[0] += shift_x;
    bm.entrance_inside[2] += shift_z;
    for sl in &mut bm.slots {
        sl.pos[0] += shift_x;
        sl.pos[2] += shift_z;
    }
    for nd in &mut bm.nav_nodes {
        nd.pos[0] += shift_x;
        nd.pos[2] += shift_z;
    }
    let store_x = bm.door_center[0];
    let store_z = bm.door_center[2];
    let mut venues = VenueRegistry::new();
    let venue_id = venues.register(bm);

    let mut cfg = RegionConfig::js_pool(seed, 0);
    cfg.vehicle_pool = 4;
    cfg.npc_routines = false;
    cfg.npc_vehicles = false;
    cfg.npc_social = true;
    cfg.npc_behavior = true;
    cfg.npc_stories = true;
    cfg.supermarket = true;
    cfg.incidents.incidents = false;
    cfg.incidents.emergencies = false;

    let mut reg = Region::new(&net, 0, cfg, Focus { x: store_x, z: store_z, yaw: 0.0 });
    let mut life = LifeSim::new(
        seed,
        places,
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        venues,
    );
    life.enable_routines = false;
    life.enable_vehicles = false;
    life.enable_social = true;
    life.enable_behavior = true;
    life.enable_stories = true;
    life.enable_supermarket = true;

    // Pick 1 cashier guaranteed to choose `DuckBehindCounterAlarm` and 1 guaranteed to choose `HandsUpComply`.
    let p_alarm = Personality { sociability: 0.45, patience: 0.85, volatility: 0.25, punctuality: 0.70 };
    let cashier_alarm_id = (1..300u32)
        .find(|&id| {
            let ext = ExtendedPersonality::for_citizen(id, seed, p_alarm);
            classify_cashier_branch(seed, id, ext, false, true)
                == CashierRobberyStage::DuckBehindCounterAlarm
        })
        .expect("silent-alarm cashier ID");
    let p_comply = Personality { sociability: 0.55, patience: 0.30, volatility: 0.20, punctuality: 0.50 };
    let cashier_comply_id = (1..300u32)
        .find(|&id| {
            id != cashier_alarm_id && {
                let ext = ExtendedPersonality::for_citizen(id, seed, p_comply);
                classify_cashier_branch(seed, id, ext, false, true)
                    == CashierRobberyStage::HandsUpComply
            }
        })
        .expect("comply cashier ID");

    for (lane_idx, (cid, pers)) in [
        (cashier_alarm_id, p_alarm),
        (cashier_comply_id, p_comply),
    ]
    .into_iter()
    .enumerate()
    {
        let mut c = make_walking_citizen(
            cid,
            seed,
            [store_x + (lane_idx as f64) * 2.0, store_z + 2.0],
            [store_x, store_z],
            0.0,
            3,
            PlaceKind::Supermarket,
        );
        c.profile.occupation = Occupation::Cashier;
        c.personality = pers;
        c.y = 0.0;
        c.leg = CitizenLeg::InVenue {
            venue_id,
            place_id: 3,
            stage: eo_sim::life::VenueStage::CashierDuty,
            nav_path: Vec::new(),
            nav_idx: 0,
            slot_id: None,
            dwell_s: 3600.0,
            shelves_left: 0,
            checkout_lane: Some(lane_idx as u16),
        };
        life.add_citizen(c);
    }

    // 8 shoppers browsing inside the store so anti-clone role splitting covers floor cover, exit bolt,
    // aisle hiding, and covert whispered 911!
    for i in 0..8u32 {
        let sid = 400 + i;
        let mut s = make_walking_citizen(
            sid,
            seed,
            [store_x - 3.0 + (i as f64) * 0.9, store_z + 4.0],
            [store_x, store_z],
            0.0,
            3,
            PlaceKind::Supermarket,
        );
        s.y = 0.0;
        s.leg = CitizenLeg::InVenue {
            venue_id,
            place_id: 3,
            stage: eo_sim::life::VenueStage::BrowseShelf,
            nav_path: Vec::new(),
            nav_idx: 0,
            slot_id: None,
            dwell_s: 30.0,
            shelves_left: 2,
            checkout_lane: None,
        };
        life.add_citizen(s);
    }

    let player_pos = [store_x, 0.0, store_z + 1.0];
    life.player_pos = Some(player_pos);
    reg.install_life(life);

    // Trigger armed store robbery via SimCommand!
    reg.apply_command(
        &net,
        SimCommand::RobStore { venue_id, player_pos, player_armed: true },
        0.1,
    );

    let mut saw_hands_up = false;
    let mut saw_crouch_cover = false;
    let mut saw_covert_dial_911 = false;
    let mut saw_whispered_911_line = false;
    let mut saw_cashier_or_customer_line = false;
    let mut saw_silent_alarm_audio = false;
    let mut saw_high_fear_and_mouth_ao = false;
    let mut saw_police_strobe = false;

    for step in 1..=360 {
        let t = 0.1 + step as f64 * 0.05;
        reg.step(&net, t, 0.05);
        for r in &reg.out.npc_rich {
            if r.behavior.action_cue == NpcActionCue::HandsUpSurrender {
                saw_hands_up = true;
            }
            if r.behavior.action_cue == NpcActionCue::CrouchCover {
                saw_crouch_cover = true;
            }
            if r.behavior.action_cue == NpcActionCue::Dial911 && r.held_prop == HeldPropKind::Phone {
                saw_covert_dial_911 = true;
            }
            if r.audio_events & AUDIO_EVENT_SILENT_ALARM != 0 {
                saw_silent_alarm_audio = true;
            }
            if r.behavior.fear_terror >= 0.85 && r.behavior.mouth_open_ao >= 0.50 {
                saw_high_fear_and_mouth_ao = true;
            }
        }
        for ev in &reg.out.npc_dialogue {
            if ev.topic == DialogueTopic::Witness911Call && ev.emotion_tag == EMOTION_WHISPERED_911 {
                saw_whispered_911_line = true;
            }
            if matches!(
                ev.topic,
                DialogueTopic::StoreRobberyCashier | DialogueTopic::StoreRobberyCustomer
            ) {
                saw_cashier_or_customer_line = true;
            }
        }
        if reg
            .out
            .vehicles
            .iter()
            .any(|v| v.kind == KIND_POLICE && (v.flags & FLAG_EMERGENCY_STROBE != 0))
        {
            saw_police_strobe = true;
        }
    }

    let cstats = reg.life.as_ref().unwrap().crime_stats();
    let arrived_or_enroute = reg
        .emergency_director
        .units
        .iter()
        .filter(|u| u.kind == KIND_POLICE)
        .count();
    let any_arrived = reg
        .emergency_director
        .units
        .iter()
        .any(|u| matches!(u.phase, ResponderPhase::OnScene | ResponderPhase::Completed));

    assert_eq!(cstats.store_robberies_started, 1);
    assert!(cstats.silent_alarms_triggered >= 1, "silent-alarm cashier must trigger alarm at ~2.15 s");
    assert!(cstats.loot_handed_over_count >= 1, "complying cashier must finish register handover");
    assert!(saw_hands_up, "complying cashier must emit HandsUpSurrender cue");
    assert!(saw_crouch_cover, "cowering cashier / floor-cover shoppers must emit CrouchCover cue");
    assert!(saw_covert_dial_911, "covert shopper must emit Dial911 cue with Phone prop");
    assert!(saw_whispered_911_line, "covert shopper must speak with whispered_911 emotion tag");
    assert!(saw_cashier_or_customer_line, "robbery must emit StoreRobberyCashier/Customer dialogue");
    assert!(saw_silent_alarm_audio, "silent alarm must set AUDIO_EVENT_SILENT_ALARM");
    assert!(saw_high_fear_and_mouth_ao, "robbery terror must drive fear_terror >= 0.85 and mouth_open_ao");
    assert!(
        arrived_or_enroute >= 2 && saw_police_strobe,
        "armed store robbery silent alarm must dispatch >= 2 KIND_POLICE units with strobe (got {arrived_or_enroute})"
    );
    assert!(any_arrived, "dispatched police units must advance smoothly via EmergencyDirector and arrive on scene");
}

#[test]
fn legacy_player_waves_keep_memory_for_absent_and_unmaterialized_ids() {
    let mut life = LifeSim::new(
        4040, behavior_test_places(),
        StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new(),
    );
    life.enable_behavior = true;
    let mut c = make_walking_citizen(7, 4040, [75., 0.], [145., -5.], 0., 1, PlaceKind::Workplace);
    c.materialized = false;
    let id = life.add_citizen(c);
    life.player_wave_at(99, [76., 0., 0.], 1.);
    life.player_wave_at(id, [76., 0., 0.], 1.);
    assert_eq!(life.behavior_stats().player_waves, 2);
    assert!(life.citizen_memory_count(99) > 0 && life.citizen_memory_count(id) > 0);
    life.enable_cafe_life = true;
    life.player_wave_at(99, [76., 0., 0.], 12.);
    life.player_wave_at(id, [76., 0., 0.], 12.);
    assert_eq!(life.behavior_stats().player_waves, 2);
}

#[test]
fn crossing_waves_are_acknowledged_without_halting_or_replaying_the_trip() {
    use eo_sim::behavior::{MemoryKind, PLAYER_ACTOR_ID};
    let net = synthetic_city_network(load_timing().1);
    for observer in [false, true] {
        let mut life = LifeSim::new(
            4040, behavior_test_places(),
            StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new(),
        );
        life.enable_vehicles = false;
        life.enable_behavior = true;
        life.enable_social = true;
        life.enable_cafe_life = true;
        let mut c = make_walking_citizen(
            7, 4040, [75., 0.], [145., -5.], 0., 1, PlaceKind::Workplace,
        );
        let CitizenLeg::Walking { crossing_leg, .. } = &mut c.leg else { unreachable!() };
        *crossing_leg = Some(([75., -5.], [75., 5.], 5., 10.));
        let walker = c.walker_id;
        let cid = life.add_citizen(c);
        assert!(life.follow_citizen(Some(cid)));
        let [x, y, z] = life.followed_position().unwrap();
        life.set_dialogue_listener(Some([x + 1., y + 1.62, z]));
        assert!(!life.interrupt_resident(cid));
        let other = life.add_citizen(make_walking_citizen(
            11, 4040, [95., -5.], [145., -5.], 0., 1, PlaceKind::Workplace,
        ));
        life.player_wave_at(other, [94., 0., -5.], 1.);
        assert!(life.recent_dialogue_events().iter().any(|e| e.speaker_id == other && !e.text.is_empty()));
        if observer {
            assert!(life.wave_at_followed(cid, 1.));
            assert!(!life.wave_at_followed(cid, 1.));
        } else {
            life.player_wave_at(walker, [x + 1., y, z], 1.);
            life.player_wave_at(walker, [x + 1., y, z], 1.);
        }
        assert_eq!(life.behavior_stats().player_waves, 2);
        assert!(!life.resident_interrupted(cid));
        assert!(life.social.active_player_reaction(cid, 1.).is_none());
        assert!(life.citizen_memories(cid).iter().any(|m| {
            m.actor_id == PLAYER_ACTOR_ID && m.kind == MemoryKind::FriendlyGreeting
        }));
        assert!(life.recent_dialogue_events().iter().any(|event| {
            event.speaker_id == cid && !event.lookahead_prebuffer && !event.text.is_empty()
        }));
        assert!(life.follow_citizen(None));
        assert!(!life.wave_at_followed(cid, 1.));
        let mut prev = 5.;
        for step in 1..=30 {
            let t = 1. + f64::from(step) * FIXED_STEP_S;
            life.step(&net, &Fleet::default(), [75., 0.], 9., t, FIXED_STEP_S, &[]);
            let CitizenLeg::Walking { crossing_leg: Some((_, _, distance, _)), purpose, .. }
                = life.citizens[0].leg else { panic!("crossing abandoned") };
            assert_eq!(purpose, eo_sim::life::WalkPurpose::ToPlace(1));
            assert!(distance > prev, "walker stalled during a greeting");
            assert!(!life.citizens[0].last_social.hold_position);
            prev = distance;
        }
        assert_eq!(life.behavior_stats().player_waves, 2);
        assert_eq!(life.cafe_diagnostics().interruptions, 1);
        assert!(life.follow_citizen(Some(cid)));
        let [x, y, z] = life.followed_position().unwrap();
        life.set_dialogue_listener(Some([x + 1., y + 1.62, z]));
        assert!(!life.wave_at_followed(cid, 0.5));
        life.citizens[0].materialized = false;
        assert!(!life.wave_at_followed(cid, 12.));
        life.citizens[0].materialized = true;
        life.citizens[0].leg = CitizenLeg::Driving {
            dest_place: 1, dest_stall: None, route: Default::default(), step_idx: 0,
        };
        assert!(!life.wave_at_followed(cid, 12.));
        life.player_wave_at(walker, [x + 1., y, z], 12.);
        assert_eq!(life.behavior_stats().player_waves, 2);
        assert!(!life.resident_interrupted(cid));
    }
}

#[test]
fn rain_ending_during_a_crossing_resumes_the_work_trip_at_the_kerb() {
    let net = synthetic_city_network(load_timing().1);
    let place = |id, kind, pos| Place {
        id,
        building_id: format!("p{id}"),
        name: format!("p{id}"),
        kind,
        door: DoorAnchor {
            pos,
            normal: [0., 1.],
        },
        centroid: pos,
        residential_units: 1,
        storeys: 1,
        open_hours: [0., 24.],
    };
    let places = Arc::new(PlaceIndex::from_places(vec![
        place(0, PlaceKind::Home, [520., -5.]),
        place(1, PlaceKind::Workplace, [125., -5.]),
        place(2, PlaceKind::Cafe, [12., 5.]),
    ]));
    for stories in [false, true] {
        let mut life = LifeSim::new(
            4040,
            places.clone(),
            StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_vehicles = false;
        life.enable_behavior = true;
        life.enable_stories = stories;
        let cid = life.add_citizen(make_walking_citizen(
            7,
            4040,
            [37., -5.],
            [125., -5.],
            1.57,
            1,
            PlaceKind::Workplace,
        ));
        life.set_citizen_umbrella(cid, false);
        assert!(life.dispatch_citizen_to(&net, cid, 1));
        life.rain_intensity = 0.95;
        let fleet = Fleet::default();
        let mut cleared = false;
        for step in 1..=300 * 60 {
            let t = step as f64 * FIXED_STEP_S;
            let crossing = matches!(
                life.citizens[0].leg,
                CitizenLeg::Walking {
                    crossing_leg: Some(_),
                    purpose: eo_sim::life::WalkPurpose::ToPlace(2),
                    ..
                }
            );
            if crossing && t > 17.0 {
                cleared = true;
                life.rain_intensity = 0.;
            }
            life.step(
                &net,
                &fleet,
                [60., 0.],
                9. + t / 3600.,
                t,
                FIXED_STEP_S,
                &[],
            );
            if crossing {
                assert_eq!(
                    life.behavior_stats().replan_resumptions,
                    0,
                    "still crossing to shelter"
                );
            }
            if matches!(
                life.citizens[0].leg,
                CitizenLeg::InsidePortal { place_id: 1, .. }
            ) {
                break;
            }
        }
        assert!(cleared, "the shelter trip must include a crossing");
        assert!(
            matches!(
                life.citizens[0].leg,
                CitizenLeg::InsidePortal { place_id: 1, .. }
            ),
            "never reached work"
        );
        assert_eq!(life.behavior_stats().replan_resumptions, 1);
    }
}

fn planner_fixture(url: String) -> (LifeSim, Network, Fleet) {
    let net = synthetic_city_network(load_timing().1);
    let mut life = LifeSim::new(
        4040,
        behavior_test_places(),
        StallRegistry::new(ParkingDims::bundled().unwrap()),
        VenueRegistry::new(),
    );
    life.enable_vehicles = false;
    life.enable_social = false;
    life.enable_behavior = true;
    let cid = life.add_citizen(make_walking_citizen(
        7,
        4040,
        [12., -5.],
        [110., 5.],
        1.57,
        3,
        PlaceKind::Supermarket,
    ));
    assert!(life.dispatch_citizen_to(&net, cid, 3));
    let mut config = eo_sim::world_mind::WorldMindConfig::with_endpoint(url);
    config.worker_threads = 1;
    life.enable_planner(config).unwrap();
    (life, net, Fleet::default())
}

/// Exercise the real resident planner while an ordinary walk is in flight.
/// Only a local model is allowed. Refusing a detour is a valid decision.
#[test]
#[ignore = "needs a loopback Qwen3 chat server"]
fn resident_trip_continues_during_live_qwen3() {
    use std::time::{Duration, Instant};
    let endpoint = std::env::var("EO_NPC_LLM_URL").unwrap_or_else(|_| {
        eo_sim::world_mind::DEFAULT_LLM_ENDPOINT_URL.to_owned()
    });
    let (mut life, net, fleet) = planner_fixture(endpoint);
    life.enable_cafe_life = true;
    let id = life.citizens[0].id;
    let start = life.citizens[0].pos;
    assert!(life.follow_citizen(Some(id)));
    let wall = Instant::now();
    let mut ticks = 0u32;
    let mut moved_while_waiting = false;
    let mut worst = Duration::ZERO;
    while wall.elapsed() < Duration::from_secs(12) {
        let simulated = f64::from(ticks) * FIXED_STEP_S;
        let begin = Instant::now();
        life.step(&net, &fleet, start, 9.0 + simulated / 3600., simulated, FIXED_STEP_S, &[]);
        worst = worst.max(begin.elapsed());
        ticks += 1;
        let stats = life.planner_stats().unwrap();
        if stats.replies + stats.errors != 0 { break; }
        if stats.requests != 0 && life.citizens[0].pos != start {
            moved_while_waiting = true;
        }
        let next = Duration::from_secs_f64(f64::from(ticks) * FIXED_STEP_S);
        std::thread::park_timeout(next.saturating_sub(wall.elapsed()));
    }
    let stats = life.planner_stats().unwrap();
    eprintln!("resident trip ticks={ticks} moved={moved_while_waiting} max_step={worst:?} stats={stats:?}");
    assert!(moved_while_waiting);
    assert_eq!((stats.requests, stats.replies, stats.errors, stats.rejected), (1, 1, 0, 0));
    assert_eq!(life.followed_citizen(), Some(id));
}

/// Hold a real worker reply until the resident has taken several more steps.
/// Changing the route while it is in flight must invalidate the answer.
#[test]
fn planner_rechecks_native_walks_before_accepting_local_decisions() {
    use eo_sim::life::WalkPurpose;
    use serde_json::json;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    for case in [
        "route",
        "named-route",
        "unreachable-nearest",
        "farther",
        "to-car",
        "stale",
        "interrupted",
        "blocked-door",
        "wrong-name",
        "off",
        "restart",
        "unlisted",
        "talk",
        "offline",
        "malformed",
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let (mut life, mut net, fleet) = planner_fixture(url);
        if case == "unreachable-nearest" {
            let mut places = life.places.all().to_vec();
            let mut closer = life.places.get(2).unwrap().clone();
            closer.id = places.len() as u32;
            closer.building_id = "unconnected".into();
            closer.door.pos = [12., -29.];
            closer.centroid = closer.door.pos;
            assert!(eo_sim::routing::nearest_footway(&net, closer.door.pos, 8.).is_none());
            places.push(closer);
            life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
        }
        if case == "blocked-door" {
            let mut map = eo_sim::navigation::WalkMap::default();
            map.add_barrier(&[[44., -6.], [46., -6.], [46., -4.], [44., -4.]], 0.);
            net.walk_map = Some(Arc::new(map));
        }
        if matches!(case, "talk" | "to-car") {
            life.add_citizen(make_walking_citizen(
                8,
                4040,
                [17., -5.],
                [110., 5.],
                1.57,
                3,
                PlaceKind::Supermarket,
            ));
        }
        if case == "talk" {
            life.social.graph.set_edge(
                7,
                8,
                eo_sim::social::RelationshipEdge {
                    affinity: 0.9,
                    familiarity: 1.,
                    kind: eo_sim::social::RelationKind::Friend,
                    grievance: 0.,
                    last_interaction_s: f64::NEG_INFINITY,
                },
            );
        }
        if case == "to-car" {
            let CitizenLeg::Walking { purpose, .. } = &mut life.citizens[0].leg else {
                panic!("missing walk to car")
            };
            *purpose = WalkPurpose::ToCar {
                stall_id: 88,
                dest_place: 3,
            };
        }
        // A resident outside the follow radius can still be fully simulated.
        let focus = if case == "farther" {
            [157., -5.]
        } else {
            [12., -5.]
        };
        let advance = |life: &mut LifeSim, frame: u32| {
            life.step(
                &net,
                &fleet,
                focus,
                9.,
                frame as f64 * FIXED_STEP_S,
                FIXED_STEP_S,
                &[],
            );
        };
        advance(&mut life, 1);
        let deadline = Instant::now() + Duration::from_secs(4);
        let mut socket = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    std::thread::yield_now()
                }
                Err(e) => panic!("missing worker request {case}: {e}"),
            }
        };
        socket.set_nonblocking(false).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(&socket);
        let mut len = 0;
        loop {
            let mut header = String::new();
            assert!(reader.read_line(&mut header).unwrap() > 0);
            if header.trim().is_empty() {
                break;
            }
            if let Some(n) = header.to_lowercase().strip_prefix("content-length:") {
                len = n.trim().parse::<usize>().unwrap();
            }
        }
        let mut body = vec![0; len];
        reader.read_exact(&mut body).unwrap();
        let req: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let prompt = req["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap();
        assert!(prompt.contains("id=7 "), "{prompt}");
        if matches!(case, "named-route" | "unreachable-nearest") {
            let schema = &req["response_format"]["json_schema"]["schema"];
            assert_eq!(req["messages"].as_array().unwrap().len(), 1);
            assert_eq!(req["max_tokens"], 16);
            assert_eq!(schema["properties"]["choice"]["enum"], json!(["continue","Cafe","ParkPlaza"]));
            assert!(prompt.contains("Place Cafe 33m") && prompt.contains("to Supermarket"));
            assert!(prompt.contains("sociability") && !prompt.contains("x="));
        }
        if case == "to-car" {
            assert!(!prompt.contains("Place Cafe") && prompt.contains("Nearby id=8 "));
            let choices = req["response_format"]["json_schema"]["schema"]["properties"]["steps"]["items"]["anyOf"].as_array().unwrap();
            assert!(choices.iter().all(|item| matches!(
                item["properties"]["action"]["enum"][0].as_str(),
                Some("speak" | "reflect")
            )));
        } else if case == "blocked-door" {
            assert!(prompt.contains("Place ParkPlaza") && !prompt.contains("Place Cafe"));
        } else {
            assert!(prompt.contains("Cafe"), "{prompt}");
        }
        for n in 2..=30 {
            advance(&mut life, n);
        }
        assert!(
            life.citizens[0].pos[0] > 12.2,
            "resident stalled waiting for HTTP"
        );
        if case == "interrupted" {
            life.enable_cafe_life = true;
            assert!(life.interrupt_resident(7));
            advance(&mut life, 31);
            assert!(life.resident_interrupted(7));
        }
        if case == "stale" {
            assert!(life.dispatch_citizen_to(&net, 7, 1));
        }
        if matches!(case, "off" | "restart") {
            life.planner_limits(0, 10.);
        }
        if case == "restart" {
            life.planner_limits(1, 10.);
            advance(&mut life, 31);
            assert_eq!(life.planner_stats().unwrap().requests, 1);
        }
        let action = if case == "talk" {
            assert!(prompt.contains("id=8 "));
            assert!(prompt.contains("Friend"));
            json!({"action":"speak","target_id":8,"line":"Have you seen the new cafe?","emotion":"warm","volume":"normal"})
        } else if case == "wrong-name" {
            json!({"action":"walk_to","place":"ParkPlaza","x":45.,"z":-5.})
        } else {
            let x = if case == "unlisted" { 24. } else { 45. };
            json!({"action":"walk_to","place":"Cafe","x":x,"z":-5.0,"pace":"walk"})
        };
        let result = if matches!(case, "named-route" | "unreachable-nearest") {
            json!({"choice":"Cafe"})
        } else if case == "malformed" {
            json!({"emotion":"warm","steps":[]})
        } else {
            json!({"emotion":"warm","steps":[action]})
        };
        let reply = json!({"choices":[{"message":{"content":result.to_string()}}]}).to_string();
        if case != "offline" {
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                reply.len(),
                reply
            )
            .unwrap();
        }
        drop(socket);
        let mut now = if matches!(case, "restart" | "interrupted") { 32 } else { 31 };
        while now < 85 {
            advance(&mut life, now);
            now += 1;
            let stats = life.planner_stats().unwrap();
            if stats.replies + stats.errors > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let stats = life.planner_stats().unwrap();
        let reasons = serde_json::to_value(stats.walking_rejections).unwrap();
        assert_eq!(reasons.as_object().unwrap().values()
            .map(|count| count.as_u64().unwrap()).sum::<u64>(), stats.rejected);
        match case {
            "stale" => assert_eq!(stats.walking_rejections.changed_trip, 1),
            "unlisted" | "blocked-door" | "wrong-name" => {
                assert_eq!(stats.walking_rejections.unavailable_destination, 1);
            }
            "off" | "restart" | "interrupted" => assert_eq!(stats.walking_rejections.cancelled, 1),
            _ => {}
        }
        assert_eq!(
            stats.detours,
            u64::from(matches!(case, "route" | "named-route" | "unreachable-nearest" | "farther")),
            "{case}: {stats:?}"
        );
        assert_eq!(
            stats.parse_errors,
            u64::from(case == "malformed"),
            "{case}: {stats:?}"
        );
        assert_eq!(
            stats.errors,
            u64::from(matches!(case, "offline" | "malformed")),
            "{case}: {stats:?}"
        );
        if case == "to-car" {
            assert_eq!(
                stats.rejected, 1,
                "a model must not redirect a trip to a parked car"
            );
            assert!(matches!(
                life.citizens[0].leg,
                CitizenLeg::Walking {
                    purpose: WalkPurpose::ToCar {
                        stall_id: 88,
                        dest_place: 3
                    },
                    ..
                }
            ));
        } else if matches!(case, "route" | "named-route" | "unreachable-nearest" | "farther") {
            assert!(matches!(
                life.citizens[0].leg,
                CitizenLeg::Walking {
                    purpose: WalkPurpose::DetourPoint(3),
                    route: Some(_),
                    ..
                }
            ));
            life.planner_limits(0, 10.);
            for n in now..(300 * 60) {
                advance(&mut life, n);
                if matches!(
                    life.citizens[0].leg,
                    CitizenLeg::InsidePortal { place_id: 3, .. }
                ) {
                    break;
                }
            }
            assert!(matches!(
                life.citizens[0].leg,
                CitizenLeg::InsidePortal { place_id: 3, .. }
            ));
            assert_eq!(life.stats.teleports_detected, 0);
        } else if case == "talk" {
            let mut output = AgentBuffer::default();
            life.write_output(&mut output, [0., 0.]);
            let ev = output
                .npc_dialogue
                .iter()
                .find(|e| e.pre_authored_by_llm)
                .unwrap();
            assert_eq!((ev.speaker_id, ev.listener_id), (7, Some(8)));
            assert_eq!(ev.text, "Have you seen the new cafe?");
            assert!(ev.slm_context_json.is_empty());
            assert!(ev.utterance().pre_authored_by_llm);
            assert!(life.citizen_behavior_cue(7, [0., 0.]).is_speaking);
        } else {
            let expected = if case == "stale" { 1 } else { 3 };
            assert!(
                matches!(life.citizens[0].leg,CitizenLeg::Walking{purpose:WalkPurpose::ToPlace(p),..} if p==expected)
            );
            if matches!(case, "unlisted" | "blocked-door" | "wrong-name" | "stale" | "off" | "restart" | "interrupted") {
                assert_eq!(stats.rejected, 1);
            }
        }
    }
}
