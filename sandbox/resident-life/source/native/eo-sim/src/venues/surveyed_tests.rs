use super::*;
use std::sync::Arc;

const START: [f64; 3] = [9.60, 3., 8.];
const GOAL: [f64; 3] = [12.85, 3., 8.];
const BEND: [[f64; 3]; 3] = [[9.45, 3., 5.], [12.55, 3., 5.], [12.40, 3., 8.]];

fn fixture() -> (VenueLayout, Arc<market::MarketFloor>) {
    let floor = market::MarketFloor::new(
        [0.; 2], [1., 0.], [0., 1.], &[[[10., 0., 7.], [12., 1.6, 12.]]], 0.34,
    ).unwrap();
    let mut layout = bay_market_layout(1., 3.);
    layout.door_center = [12., 3., 0.];
    layout.door_normal = [0., -1.];
    layout.entrance_outside = [12., 3., -1.5];
    layout.entrance_inside = [12., 3., 1.5];
    layout.slots.truncate(1);
    layout.slots[0].kind = SmartSlotKind::ShelfBrowseSlot;
    layout.slots[0].pos = GOAL;
    layout.nav_nodes = BEND.into_iter().map(|pos| InteriorNavNode { pos }).collect();
    layout.nav_edges = vec![(0, 1), (1, 2)];
    (layout, Arc::new(floor))
}

#[test]
fn nearest_node_across_the_cabinet_is_skipped_and_the_bend_survives_both_ways() {
    let (layout, floor) = fixture();
    // The closest node in the original graph is on the wrong side.
    let ordinary = Venue::from_layout(0, layout.clone());
    assert_eq!(ordinary.nearest_nav_node(xz(START)), Some(2));
    let mut registry = VenueRegistry::new();
    let id = registry.register_surveyed_market(layout, floor).unwrap();
    let venue = registry.get(id).unwrap();
    assert_eq!(venue.nearest_nav_node(xz(START)), Some(0));
    assert!(!venue.route_clear(xz(START), xz(GOAL)));
    for (from, to) in [(START, GOAL), (GOAL, START)] {
        let path = venue.find_path(from, to);
        let mut expected = BEND.to_vec();
        if from == GOAL { expected.reverse(); }
        expected.push(to);
        assert_eq!(path, expected);
        let mut prior = from;
        for point in path {
            assert!(venue.route_clear(xz(prior), xz(point)));
            prior = point;
        }
    }
}

#[test]
fn disconnected_aisles_cannot_fall_back_to_a_blocked_chord_or_attach_inside_a_shelf() {
    let (mut layout, floor) = fixture();
    layout.nav_edges.remove(0);
    let mut registry = VenueRegistry::new();
    let id = registry.register_surveyed_market(layout, floor).unwrap();
    let venue = registry.get(id).unwrap();
    assert!(venue.find_path(START, GOAL).is_empty());
    let hidden = [11., 3., 8.];
    assert_eq!(venue.nearest_nav_node(xz(hidden)), None);
    assert!(venue.find_path(START, hidden).is_empty());
    assert!(venue.find_path(hidden, GOAL).is_empty());
}

#[test]
fn rejected_replacement_retains_the_existing_claim_floor_and_graph() {
    let (layout, floor) = fixture();
    let mut registry = VenueRegistry::new();
    let id = registry.register_surveyed_market(layout.clone(), Arc::clone(&floor)).unwrap();
    let active = registry.get_mut(id).unwrap();
    assert_eq!(active.claim_free_slot(SmartSlotKind::ShelfBrowseSlot, 57, 0), Some(0));
    let original = active.find_path(START, GOAL);
    let mut blocked = layout.clone();
    blocked.nav_nodes[0].pos = START;
    blocked.nav_edges.push((0, 2));
    let mut missing = layout.clone();
    missing.nav_edges.push((0, 99));
    let mut bad_slot = layout;
    bad_slot.slots[0].pos = [11., 3., 8.];
    for rejected in [blocked, missing, bad_slot] {
        assert!(registry.register_surveyed_market(rejected, Arc::clone(&floor)).is_none());
        assert_eq!(registry.len(), 1);
        let venue = registry.get(id).unwrap();
        assert_eq!(venue.slots[0].occupant, 57);
        assert!(Arc::ptr_eq(venue.market_floor.as_ref().unwrap(), &floor));
        assert_eq!(venue.find_path(START, GOAL), original);
    }
}

#[test]
fn a_short_slide_along_the_cabinet_clears_both_legs_but_a_diagonal_cut_does_not() {
    let (layout, floor) = fixture();
    let mut registry = VenueRegistry::new();
    let id = registry.register_surveyed_market(layout, floor).unwrap();
    let venue = registry.get(id).unwrap();
    let start = [9.65, 6.65];
    let goal = [12.55, 6.65];
    let slide = [9.67, 6.65];
    assert!(venue.route_clear(start, slide) && venue.route_clear(slide, goal));
    assert!(!venue.route_clear(start, [9.67, 6.67]));
    assert!(!venue.route_clear(slide, [12.55, 6.68]));
}

#[test]
fn registered_checkout_uses_only_the_measured_reader_with_a_matching_stance() {
    use crate::interaction::{fixture as object, Interactions, Use};
    let (mut layout, floor) = fixture();
    layout.slots[0].kind = SmartSlotKind::CheckoutRegisterShopper;
    layout.slots[0].group = 0;
    layout.slots[0].heading = -std::f64::consts::FRAC_PI_2;
    let terminal = market::CheckoutSurface {
        point: [12.6,4.14,8.], normal: [0.8,0.6,0.], scanner: [12.2,3.95,8.],
    };
    let with = |t| Arc::new(floor.as_ref().clone().with_terminals(vec![t]).unwrap());
    let mut venues = VenueRegistry::new();
    assert!(venues.register_surveyed_market(layout.clone(),floor.clone()).is_none());
    let far = market::CheckoutSurface {point:[11.5,4.14,8.],scanner:[11.1,3.95,8.],..terminal};
    assert!(venues.register_surveyed_market(layout.clone(),with(far)).is_none());
    let wrong = market::CheckoutSurface {normal:[-0.8,0.6,0.], ..terminal};
    assert!(venues.register_surveyed_market(layout.clone(),with(wrong)).is_none());
    assert!(floor.as_ref().clone().with_terminals(vec![terminal,terminal]).is_none());
    assert!(venues.is_empty());
    let id = venues.register_surveyed_market(layout,with(terminal)).unwrap();
    let mut interactions = Interactions::default();
    interactions.sync_venue(venues.get(id).unwrap());
    let target = interactions.get(object(id,0)).unwrap();
    assert_eq!(target.action, Use::Pay);
    assert_eq!(target.point, terminal.point);
    assert_eq!(target.normal, terminal.normal);
    assert_ne!(target.point, terminal.scanner);
}

#[test]
fn arriving_at_a_surveyed_reader_without_an_item_never_rings_up_a_timer_sale() {
    let (_, floor)=fixture();
    let mut v=Venue::from_layout(0,bay_market_layout(1.,3.));
    let (lane, slot)=v.join_checkout_queue(99,1,25.).expect("ordinary basket");
    let shopper=v.slots[slot as usize].pos;
    let expected=v.checkout_lanes[lane as usize].items_remaining;
    v.market_floor=Some(floor);
    let mut events=Vec::new();
    for _ in 0..900 {
        v.step_with_checkout_arrival(1./60.,&[],&mut events,|id,mark| {
            assert_eq!((id,mark),(99,slot));
            Some(xz(shopper))
        });
    }
    assert_eq!(v.checkout_lanes[lane as usize].active_shopper_id,99);
    assert_eq!(v.checkout_lanes[lane as usize].items_remaining,expected);
    assert!(events.iter().all(|e|!matches!(e,VenueEvent::ItemScanned{..} | VenueEvent::ShopperCheckoutComplete{..})));
    v.leave_checkout(99);
    assert!(v.slots[slot as usize].is_free());
}
