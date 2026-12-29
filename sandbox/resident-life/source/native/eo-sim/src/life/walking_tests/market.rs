//! Reaching an intermediate node must not finish a retail activity.
use super::*;
use crate::cafe::tests::town_seed;

#[test]
fn market_checkout_exit_reaches_the_street_before_the_trip_home() {
    let (net, mut life, _, _) = town_seed(9., 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let id = life.venues.register(bay_market_layout(1., 0.));
    let market = life.venues.get(id).unwrap();
    let pos = market
        .slots
        .iter()
        .find(|s| s.kind == SmartSlotKind::CheckoutRegisterShopper)
        .unwrap()
        .pos;
    let outside = market.entrance_outside;
    let route = market.find_path(pos, outside);
    assert!(route.len() > 2);
    let c = &mut life.citizens[0];
    c.pos = [pos[0], pos[2]];
    c.materialized = true;
    c.held_prop = HeldPropKind::GroceryBag;
    c.leg = CitizenLeg::InVenue {
        venue_id: id,
        place_id: 0,
        stage: VenueStage::ExitVenue,
        nav_path: route,
        nav_idx: 0,
        slot_id: None,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    let home = c.home_place;
    let mut intermediate = false;
    for k in 0..2400 {
        let from = life.citizens[0].pos;
        life.step_citizen(
            &net,
            &Fleet::default(),
            &[],
            &[],
            None,
            0,
            k as f64 / 60.,
            1. / 60.,
        );
        let c = &life.citizens[0];
        assert!(geom::hypot(from[0] - c.pos[0], from[1] - c.pos[1]) < 0.06);
        match &c.leg {
            CitizenLeg::InVenue {
                stage: VenueStage::ExitVenue,
                nav_idx,
                ..
            } => intermediate |= *nav_idx > 0,
            CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(target),
                ..
            } => {
                assert!(intermediate);
                assert_eq!(*target, home);
                assert!(geom::hypot(c.pos[0] - outside[0], c.pos[1] - outside[2]) < 0.23);
                return;
            }
            _ => panic!("unexpected shopper state {:?}", c.leg),
        }
    }
    panic!("never left market")
}
