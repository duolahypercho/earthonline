use super::*;

fn passer(citizen_id: u32, z: f64) -> SocialActorInput {
    SocialActorInput {
        citizen_id,
        pos: [0., z],
        y: 0.,
        yaw: 0.,
        busy_in_vehicle: false,
        personality: Personality::for_citizen(citizen_id, 4524),
    }
}

#[test]
fn neighbors_can_argue_on_the_same_floor_only_in_the_same_room() {
    let mut sim = SocialEngine::new(4524);
    let actors = [passer(8, 0.), passer(548, 1.), passer(184, 2.)];
    sim.graph.set_edge(
        8,
        548,
        RelationshipEdge {
            affinity: -0.9,
            familiarity: 0.7,
            kind: RelationKind::Enemy,
            grievance: 0.,
            last_interaction_s: 0.,
        },
    );
    let mut rooms = HashMap::from([(8, 0), (548, 1)]);
    let tick = 1. / 60.;
    let seen = sim.step_in_rooms(100., tick, &actors, &[], None, &rooms);
    assert_eq!(sim.active_encounter_count(), 0);
    assert!(!seen[&8].hold_position);
    assert_eq!(sim.graph.get(8, 548).unwrap().last_interaction_s, 0.);
    // An outdoor witness is metres away but the wall blocks the argument.
    rooms.insert(548, 0);
    let shout = SoundImpulse {
        source_citizen: 548,
        pos: [0., 1.],
        y: 0.,
        loudness: 1.,
    };
    let seen = sim.step_in_rooms(101., tick, &actors, &[shout], None, &rooms);
    assert_eq!(sim.active_confrontation_count(), 1);
    assert_eq!(seen[&8].partner_id, 548);
    assert_eq!(seen[&184].look_at_weight, 0.);
    rooms.insert(184, 0);
    let seen = sim.step_in_rooms(102., tick, &actors, &[], None, &rooms);
    assert!(seen[&184].look_at_weight > 0.);
    rooms.remove(&548);
    let seen = sim.step_in_rooms(103., tick, &actors, &[], None, &rooms);
    assert_eq!(sim.active_encounter_count(), 0);
    assert!(!seen[&8].hold_position);
}

#[test]
fn passing_an_exterior_wall_never_logs_a_sidewalk_bump_inside() {
    let mut sim = SocialEngine::new(4524);
    let rooms = HashMap::from([(8, 0)]);
    sim.step_in_rooms(
        100.,
        0.1,
        &[passer(8, 0.), passer(548, 0.6)],
        &[],
        None,
        &rooms,
    );
    sim.step_in_rooms(
        100.1,
        0.1,
        &[passer(8, 0.), passer(548, 0.3)],
        &[],
        None,
        &rooms,
    );
    assert!(sim.graph.get(8, 548).is_none());
    sim.step(100.2, 0.1, &[passer(8, 0.), passer(548, 0.2)], &[], None);
    assert!(sim.graph.get(8, 548).is_some_and(|e| e.grievance > 0.));
}
