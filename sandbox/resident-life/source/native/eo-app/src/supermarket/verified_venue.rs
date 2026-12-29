//! Convert only the loaded Bay Market. The simulation preset supplies slot
//! roles, timing and graph topology. All world coordinates come from the
//! renderer's verified layout, including its actual skew and floor height.
use super::{ID, Point, Supermarket, VenueLayout};
use anyhow::{Context, Result, ensure};
use eo_sim::venues::{InteriorNavNode, SlotSpec, SmartSlotKind, Venue, bay_market_layout};
use glam::{DVec2, DVec3};
use std::collections::HashSet;

type Simulation = eo_sim::venues::VenueLayout;
const BODY: f64 = 0.34; // Native pedestrian radius in the market controller.
const EPS: f64 = 0.0001;

impl Supermarket {
    pub(crate) fn verified_floor(
        &self,
    ) -> Result<std::sync::Arc<eo_sim::venues::market::MarketFloor>> {
        let site = &self.layout;
        let floor = eo_sim::venues::market::MarketFloor::new(
            site.origin.to_array(),
            site.across.to_array(),
            site.back.to_array(),
            &site.local_obstacles,
            BODY,
        )
        .context("invalid Bay Market floor geometry")?;
        let contacts = super::contact::checkout_surfaces(self)?;
        let mut lanes = Vec::with_capacity(contacts.len());
        for c in contacts {
            ensure!(c.lane == lanes.len(), "unordered Bay Market terminals");
            lanes.push(eo_sim::venues::market::CheckoutSurface {
                point: c.point,
                normal: c.normal,
                scanner: c.scanner,
            });
        }
        let floor = floor
            .with_terminals(lanes)
            .context("incompatible Bay Market terminals")?;
        Ok(std::sync::Arc::new(floor))
    }

    pub(crate) fn verified_venue(&self) -> Result<Simulation> {
        ensure!(
            self.footprint_m == [24., 24.]
                && self.layout.origin == self.origin
                && self.layout.across == self.across
                && self.layout.back == self.back
                && self.layout.floor_y == self.floor,
            "Bay Market layout differs from the loaded shell"
        );
        convert(&self.layout)
    }
}

fn xz(p: Point) -> DVec2 {
    DVec2::new(p[0], p[2])
}

/// Map the preset's topology into the loaded frame. Recover the two local
/// axes from the dispenser spacing and the two ends of the vestibule. A
/// yaw-only rotation would change the checkout gaps on this skewed site.
fn rebase(site: &VenueLayout, sim: &mut Simulation) -> Result<()> {
    let across = (xz(sim.slots[1].pos) - xz(sim.slots[0].pos)) / 1.7;
    let back = (xz(sim.entrance_inside) - xz(sim.entrance_outside)) / 3.;
    let det = across.perp_dot(back);
    ensure!(
        det.is_finite() && det > 0.5,
        "invalid Bay Market graph frame"
    );
    let center = xz(sim.door_center);
    let world = |p: Point| {
        let delta = xz(p) - center;
        let u = delta.perp_dot(back) / det;
        let v = across.perp_dot(delta) / det;
        site.local_to_world(12. + u, 0., v).to_array()
    };
    for node in &mut sim.nav_nodes {
        node.pos = world(node.pos);
    }
    for slot in &mut sim.slots {
        slot.pos = world(slot.pos);
    }
    ensure!(
        DVec3::from_array(sim.nav_nodes[0].pos).distance(site.approach_outside) <= EPS
            && DVec3::from_array(sim.nav_nodes[1].pos).distance(site.vestibule_inside) <= EPS
            && site.entrance.distance(site.local_to_world(12., 0., 0.)) <= EPS,
        "Bay Market vestibule disagrees with the loaded door"
    );
    sim.nav_nodes[0].pos = site.approach_outside.to_array();
    sim.nav_nodes[1].pos = site.vestibule_inside.to_array();
    sim.entrance_outside = site.approach_outside.to_array();
    sim.entrance_inside = site.vestibule_inside.to_array();
    sim.door_center = site.entrance.to_array();
    sim.door_normal = site.entrance_normal.to_array();
    sim.floor_y = site.floor_y;
    sim.name = site.name.clone();
    Ok(())
}

fn bind(
    site: &VenueLayout,
    slot: &mut SlotSpec,
    kind: SmartSlotKind,
    pos: DVec3,
    facing: DVec2,
) -> Result<()> {
    ensure!(
        slot.kind == kind
            && pos.distance(DVec3::from_array(slot.pos)) <= EPS
            && facing.is_finite()
            && (facing.length() - 1.).abs() <= EPS,
        "Bay Market {kind:?} mark moved or lacks a valid facing"
    );
    slot.pos = pos.to_array();
    slot.heading = facing.x.atan2(facing.y);
    // The stand itself must be clear. The facing must point at a loaded
    // fixture within a metre, including the deeper deli and cooler marks.
    // Queue members face the shopper ahead, not a cabinet.
    ensure!(
        clear(site, slot.pos, slot.pos),
        "occupied Bay Market {kind:?} mark"
    );
    if kind != SmartSlotKind::CheckoutQueueSlot {
        let toward = site.world_to_local(pos + DVec3::new(facing.x, 0., facing.y));
        ensure!(
            site.local_obstacles.iter().any(|[lo, hi]| {
                lo[0] <= toward.x && toward.x <= hi[0] && lo[2] <= toward.z && toward.z <= hi[2]
            }),
            "Bay Market {kind:?} faces away from its fixture"
        );
    }
    Ok(())
}

fn stations(site: &VenueLayout, sim: &mut Simulation) -> Result<()> {
    use SmartSlotKind::*;
    ensure!(
        site.cart_dispensers.len() == 2
            && site.shelf_slots.len() == 22
            && site.checkout_lanes.len() == 3
            && sim.slots.len() == 42,
        "unexpected Bay Market fixture counts"
    );
    let mut names = HashSet::new();
    for (i, mark) in site
        .cart_dispensers
        .iter()
        .chain(&site.shelf_slots)
        .enumerate()
    {
        ensure!(
            !mark.id.is_empty() && names.insert(&mark.id),
            "duplicate or unnamed Bay Market mark"
        );
        let kind = if i < 2 {
            CartDispenser
        } else {
            ShelfBrowseSlot
        };
        bind(site, &mut sim.slots[i], kind, mark.pos, mark.facing)
            .with_context(|| format!("Bay Market slot {i} ({})", mark.id))?;
    }
    for (i, lane) in site.checkout_lanes.iter().enumerate() {
        ensure!(
            lane.lane == i && lane.queue.len() == 4,
            "invalid Bay Market lane {i}"
        );
        let slots = &mut sim.slots[24 + 6 * i..30 + 6 * i];
        ensure!(
            slots.iter().all(|s| s.group as usize == i),
            "misgrouped Bay Market lane {i}"
        );
        bind(
            site,
            &mut slots[0],
            CheckoutRegisterCashier,
            lane.cashier,
            lane.cashier_facing,
        )?;
        bind(
            site,
            &mut slots[1],
            CheckoutRegisterShopper,
            lane.shopper,
            lane.shopper_facing,
        )?;
        for (order, &mark) in lane.queue.iter().enumerate() {
            let slot = &mut slots[order + 2];
            ensure!(
                slot.queue_order as usize == order,
                "invalid Bay Market FIFO order"
            );
            bind(site, slot, CheckoutQueueSlot, mark, site.entrance_normal)?;
        }
    }
    Ok(())
}

/// Slab intersection against a box expanded for the entire pedestrian
/// sweep. Inverse-basis row lengths account for scale and skew. This
/// conservatively includes the rounded corners of the swept disc.
fn hits(a: DVec2, b: DVec2, min: DVec2, max: DVec2) -> bool {
    let (mut start, mut end) = (0.0_f64, 1.0_f64);
    for axis in 0..2 {
        let step = b[axis] - a[axis];
        if step == 0. {
            if a[axis] < min[axis] || a[axis] > max[axis] {
                return false;
            }
        } else {
            let low = (min[axis] - a[axis]) / step;
            let high = (max[axis] - a[axis]) / step;
            start = start.max(low.min(high));
            end = end.min(low.max(high));
        }
    }
    start <= end
}

fn clear(site: &VenueLayout, from: Point, to: Point) -> bool {
    let local = |p: Point| {
        let p = site.world_to_local(DVec3::from_array(p));
        DVec2::new(p.x, p.z)
    };
    let a = local(from);
    let b = local(to);
    let det = site.across.perp_dot(site.back);
    let pad = DVec2::new(site.back.length(), site.across.length()) * (BODY / det);
    [a, b]
        .into_iter()
        .all(|p| p.is_finite() && p.x >= 0. && p.x <= 24. && p.y >= -1.5 - EPS && p.y <= 24.)
        && site
            .local_obstacles
            .iter()
            .all(|&[lo, hi]| !hits(a, b, xz(lo) - pad, xz(hi) + pad))
}

fn add_node(sim: &mut Simulation, pos: Point) -> usize {
    let index = sim.nav_nodes.len();
    sim.nav_nodes.push(InteriorNavNode { pos });
    index
}

/// The nearest-node lookup in the ordinary venue graph must not attach a
/// cashier through the cabinet or skip the intermediate FIFO marks.
fn connect(site: &VenueLayout, sim: &mut Simulation) -> Result<()> {
    ensure!(sim.nav_nodes.len() == 43, "unexpected Bay Market graph");
    for i in 0..24 {
        let pos = sim.slots[i].pos;
        let near = (1..37)
            .filter(|&n| clear(site, pos, sim.nav_nodes[n].pos))
            .min_by(|&a, &b| {
                let distance = |n: usize| xz(pos).distance_squared(xz(sim.nav_nodes[n].pos));
                distance(a).total_cmp(&distance(b))
            })
            .with_context(|| format!("no clear approach to Bay Market slot {i}"))?;
        let node = add_node(sim, pos);
        sim.nav_edges.push((near, node));
    }
    for i in 0..3 {
        let base = 24 + 6 * i;
        let till = 37 + i;
        let tail = 40 + i;
        sim.nav_nodes[till].pos = sim.slots[base + 1].pos;
        let cashier = sim.slots[base].pos;
        let local = site.world_to_local(DVec3::from_array(cashier));
        let concourse = site.world_to_local(DVec3::from_array(sim.nav_nodes[2 + i].pos));
        let turn = add_node(
            sim,
            site.local_to_world(local.x, 0., concourse.z).to_array(),
        );
        let staff = add_node(sim, cashier);
        sim.nav_edges.extend([(2 + i, turn), (turn, staff)]);
        let before = sim.nav_edges.len();
        sim.nav_edges
            .retain(|&edge| edge != (tail, till) && edge != (till, tail));
        ensure!(
            sim.nav_edges.len() + 1 == before,
            "missing Bay Market queue link {i}"
        );
        let mut previous = till;
        for index in base + 2..base + 6 {
            let pos = sim.slots[index].pos;
            let node = add_node(sim, pos);
            sim.nav_edges.push((previous, node));
            previous = node;
        }
        sim.nav_edges.push((previous, tail));
    }
    for &(a, b) in &sim.nav_edges {
        ensure!(
            clear(site, sim.nav_nodes[a].pos, sim.nav_nodes[b].pos),
            "Bay Market graph edge {a} to {b} intersects a fixture"
        );
    }
    Ok(())
}

fn convert(site: &VenueLayout) -> Result<Simulation> {
    let det = site.across.perp_dot(site.back);
    ensure!(
        site.building_id == ID
            && site.floor_y.is_finite()
            && (0.95..=1.05).contains(&site.across.length())
            && (0.95..=1.05).contains(&site.back.length())
            && det > 0.90
            && site.entrance_normal.distance(-site.back.normalize()) <= EPS
            && site.opening_width_m.is_finite()
            && site.opening_width_m > 2. * BODY
            && !site.local_obstacles.is_empty()
            && site
                .local_obstacles
                .iter()
                .all(|[lo, hi]| (0..3)
                    .all(|j| lo[j].is_finite() && hi[j].is_finite() && lo[j] < hi[j])),
        "invalid Bay Market shell, door or collision manifest"
    );
    let mut sim = bay_market_layout(1., 0.);
    rebase(site, &mut sim)?;
    stations(site, &mut sim)?;
    connect(site, &mut sim)?;
    // Validate the actual runtime routes, including nearest-node links.
    let venue = Venue::from_layout(0, sim.clone());
    for slot in &venue.slots {
        for (a, b) in [
            (venue.entrance_outside, slot.pos),
            (slot.pos, venue.entrance_outside),
        ] {
            let path = venue.find_path(a, b);
            ensure!(
                path.last() == Some(&b)
                    && std::iter::once(a)
                        .chain(path.iter().copied())
                        .zip(&path)
                        .all(|(from, &to)| clear(site, from, to)),
                "Bay Market slot {} has no clear entrance route",
                slot.id
            );
        }
    }
    Ok(sim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents;
    use eo_agents::feed::Ground;
    use eo_assets::KitLibrary;
    use eo_data::places::{PlaceIndex, PlaceKind};
    use eo_render::authored::MaterialTable;
    use eo_sim::{
        Network,
        consts::FIXED_STEP_S,
        life::{AgeGroup, Citizen, CitizenLeg, LifeSim, Occupation, VenueStage, WalkPurpose},
        stalls::{ParkingDims, StallRegistry},
        vehicles::Fleet,
        venues::VenueRegistry,
    };
    use std::sync::Arc;

    #[test]
    fn swept_clearance_includes_corners_and_parallel_edges() {
        let lo = DVec2::ZERO;
        let hi = DVec2::ONE;
        assert!(hits(DVec2::new(-1., 0.), DVec2::new(2., 0.), lo, hi));
        assert!(hits(DVec2::new(-1., 1.), DVec2::new(1., -1.), lo, hi));
        assert!(!hits(DVec2::new(-1., -0.1), DVec2::new(2., -0.1), lo, hi));
        assert!(!hits(DVec2::new(-1., 0.5), DVec2::new(-0.2, 0.5), lo, hi));
    }

    #[test]
    #[ignore = "loads the full San Francisco survey, elevation and verified market pack"]
    fn real_bay_market_marks_and_queues_match_the_loaded_shell() -> Result<()> {
        let paths = eo_data::DataPaths::discover()?;
        let city = eo_data::City::load(&paths)?;
        let building = city
            .buildings
            .iter()
            .find(|b| super::super::owns(&b.id))
            .context("missing real Bay Market footprint")?;
        let ground = eo_data::ElevationGrid::load(&paths)?;
        let market = Supermarket::load(
            building,
            &|x, z| ground.ground(x, z),
            &paths.repo_root,
            &KitLibrary::load()?,
            &mut MaterialTable::new(),
        )?;
        let sim = market.verified_venue()?;
        let site = &market.layout;
        let floor = market.verified_floor()?;
        let mut venues = VenueRegistry::new();
        let id = venues
            .register_surveyed_market(sim.clone(), floor.clone())
            .context("missing fitted market")?;
        // A valid set of waypoints must not authorize a blocked shortcut.
        // Include every shelf-to-register transition and exit, and confirm
        // the runtime sweep agrees with the independent source boxes.
        let mut shortcuts = 0;
        let mut paths = 0;
        let venue = venues.get_mut(id).unwrap();
        for from in venue
            .slots
            .iter()
            .map(|s| s.pos)
            .chain([venue.entrance_outside])
        {
            for to in venue
                .slots
                .iter()
                .map(|s| s.pos)
                .chain([venue.entrance_outside])
            {
                if from == to {
                    continue;
                }
                let direct = clear(site, from, to);
                assert_eq!(floor.clear([from[0], from[2]], [to[0], to[2]]), direct);
                shortcuts += usize::from(!direct);
                let route = venue.find_path(from, to);
                assert_eq!(route.last(), Some(&to));
                assert!(
                    std::iter::once(from)
                        .chain(route.iter().copied())
                        .zip(&route)
                        .all(|(p, q)| clear(site, p, *q))
                );
                paths += 1;
            }
        }
        ensure!(
            paths == 43 * 42 && shortcuts > 0,
            "missing corner-cut control"
        );
        eprintln!("market routes={paths} blocked_shortcuts={shortcuts}");
        let mut invalid = sim.clone();
        let blocked = invalid
            .nav_nodes
            .iter()
            .enumerate()
            .find_map(|(i, a)| {
                invalid
                    .nav_nodes
                    .iter()
                    .position(|b| !clear(site, a.pos, b.pos))
                    .map(|j| (i, j))
            })
            .context("no blocked pair")?;
        invalid.nav_edges.push(blocked);
        assert!(venues.register_surveyed_market(invalid, floor).is_none());
        assert_eq!(venues.len(), 1);
        let venue = venues.get_mut(id).unwrap();
        assert_eq!(venue.door_center, site.entrance.to_array());
        assert_eq!(venue.slots.len(), 42);
        for (slot, mark) in venue
            .slots
            .iter()
            .zip(site.cart_dispensers.iter().chain(&site.shelf_slots))
        {
            assert_eq!(slot.pos, mark.pos.to_array());
            assert_eq!(slot.heading, mark.facing.x.atan2(mark.facing.y));
        }
        for (i, lane) in site.checkout_lanes.iter().enumerate() {
            let clerk = venue.assign_cashier(i, 100 + i as u32).unwrap();
            let assigned = &venue.checkout_lanes[i];
            assert_eq!(assigned.cashier_slot, clerk);
            assert_eq!(venue.slots[clerk as usize].occupant, 100 + i as u32);
            assert_eq!(venue.slots[clerk as usize].pos, lane.cashier.to_array());
            assert_eq!(
                venue.slots[assigned.shopper_slot as usize].pos,
                lane.shopper.to_array()
            );
            let queue: Vec<_> = assigned
                .queue_slots
                .iter()
                .map(|&id| venue.slots[id as usize].pos)
                .collect();
            assert_eq!(
                queue,
                lane.queue.iter().map(|p| p.to_array()).collect::<Vec<_>>()
            );
            let route = venue.find_path(queue[3], lane.shopper.to_array());
            assert!(route.starts_with(&[
                queue[3],
                queue[2],
                queue[1],
                queue[0],
                lane.shopper.to_array()
            ]));
        }
        let mut broken = site.clone();
        broken.checkout_lanes[0].queue.swap(0, 1);
        assert!(convert(&broken).is_err());
        let mut wrong_way = site.clone();
        wrong_way.cart_dispensers[0].facing = -site.cart_dispensers[0].facing;
        assert!(convert(&wrong_way).is_err());
        let mut blocked = site.clone();
        blocked.local_obstacles.push([[11., 0., 0.], [13., 2., 1.]]);
        assert!(convert(&blocked).is_err());
        Ok(())
    }

    /// Use the same street, city, market and footway tiles for both runs.
    /// Only the resident catalog changes between the two observations.
    struct District {
        shop: Supermarket,
        street: Arc<eo_street::StreetWorld>,
        places: Arc<PlaceIndex>,
        net: Network,
        focus: [f64; 2],
    }

    impl District {
        fn load() -> Result<Self> {
            let paths = eo_data::DataPaths::discover()?;
            let city = eo_data::City::load(&paths)?;
            let places = Arc::new(PlaceIndex::load(&paths, &city)?);
            let building = city
                .buildings
                .iter()
                .find(|b| super::super::owns(&b.id))
                .context("missing Bay Market footprint")?;
            let options = eo_street::StreetOptions::load()?;
            let streets = eo_street::StreetCity::load()?;
            let rings = city
                .buildings
                .iter()
                .map(|b| {
                    b.ring
                        .iter()
                        .map(|p| [f64::from(p[0]), f64::from(p[1])])
                        .collect()
                })
                .collect();
            let terrain = eo_street::Terrain {
                grid: Arc::new(eo_data::ElevationGrid::load(&paths)?),
                carpet_lift: options.open_ground_lift,
            };
            let street = Arc::new(eo_street::StreetWorld::build(
                options,
                streets,
                terrain,
                eo_street::BuildingIndex::new(rings),
            ));
            let shop = Supermarket::load(
                building,
                &|x, z| street.surface_at(x, z, None),
                &paths.repo_root,
                &KitLibrary::load()?,
                &mut MaterialTable::new(),
            )?;
            let focus = xz(shop.layout.approach_outside.to_array()).to_array();
            let base = eo_sim::native::load(&paths)?;
            let inset = base.dims.frontage_zone_m + 0.5 * base.dims.throughway_m;
            let (mut walks, mapped) = agents::pedestrian_paths(&paths, &city, true);
            walks.extend(agents::plaza_paths(
                &agents::plaza_rings(&paths.repo_root, &street),
                inset,
            ));
            let source = base
                .with_mapped_sidewalks(mapped)
                .with_frontage(agents::frontage_edges(&city))
                .with_paths(walks)
                .with_sections(agents::drawn_sections(&street))
                .with_crossings(agents::crossing_points(&paths))
                .with_zebras(agents::drawn_zebras(&street));
            let mut net = source.new_network();
            net.add(source.build(&source.resident_tiles(focus[0], focus[1], agents::SIM_RADIUS_M)));
            Ok(Self {
                shop,
                street,
                places,
                net,
                focus,
            })
        }

        fn bind(&mut self, places: Arc<PlaceIndex>) {
            let ground = Ground::Street(Arc::clone(&self.street));
            let mut map = agents::daily_walk_map(&ground, Some(places));
            agents::daily_support::attach(&ground, &mut map);
            self.net.walk_map = Some(Arc::new(map));
        }
    }

    /// A generated employee who begins the test in a home portal must
    /// travel to work on the ordinary schedule. Starting inside a till at
    /// 08:00 would exercise the separate, direct startup assignment.
    fn commute(
        district: &mut District,
        places: Arc<PlaceIndex>,
        place: u32,
        label: &str,
        cafe: bool,
    ) -> Result<(u64, Citizen)> {
        let layout = district.shop.verified_venue()?;
        district.bind(Arc::clone(&places));
        let net = &district.net;
        let mut venues = VenueRegistry::new();
        let market = venues
            .register_surveyed_market(layout, district.shop.verified_floor()?)
            .context("unsafe surveyed market")?;
        ensure!(
            venues.require_market_staff(market),
            "could not enable scheduled checkout"
        );
        let stalls = StallRegistry::new(ParkingDims::bundled()?);
        let mut life = LifeSim::new(agents::SEED_INT, places, stalls, venues);
        life.enable_routines = true;
        life.enable_district_streaming = true;
        life.enable_supermarket = true;
        life.enable_behavior = true;
        let start_s = 7.5 * 3600. - 1.;
        life.populate_near(net, district.focus, 400., 48, start_s / 3600.);
        life.enable_cafe_life = cafe;
        let staff: Vec<_> = life
            .citizens
            .iter()
            .filter(|c| {
                c.profile.occupation == Occupation::Cashier
                    && c.schedule
                        .iter()
                        .any(|b| b.is_cashier_shift && b.place_id == place)
            })
            .collect();
        let map = net.walk_map.as_ref().context("missing resident map")?;
        let pavement = map.sidewalk.as_ref().context("no supported sidewalks")?;
        let elevation = map
            .elevation
            .as_ref()
            .context("no surveyed walker elevation")?;
        let eligible = |c: &&eo_sim::life::Citizen| {
            c.profile.age_group == AgeGroup::Adult
                && !c.profile.is_unhoused
                && life
                    .places
                    .get(c.home_place)
                    .is_some_and(|p| p.kind == PlaceKind::Home)
                && life
                    .places
                    .get(c.work_place)
                    .is_some_and(|p| p.kind == PlaceKind::Workplace)
                && matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. }
                    if place_id == c.home_place)
                && DVec2::from_array(c.pos).distance(DVec2::from_array(district.focus))
                    <= eo_sim::life::MATERIALIZE_RADIUS_M
        };
        let candidates: Vec<_> = staff.iter().copied().filter(eligible).collect();
        eprintln!(
            "{label}: {} generated cashier schedules, {} eligible pre-shift home starts",
            staff.len(),
            candidates.len()
        );
        let supported: Vec<_> = candidates
            .into_iter()
            .filter(|c| {
                let door = life.places.get(c.home_place).unwrap().door;
                let threshold = std::array::from_fn(|i| door.pos[i] + door.normal[i] * 0.001);
                pavement(threshold) && eo_sim::life::sidewalk::anchor(net, threshold, 6.).is_some()
            })
            .collect();
        eprintln!("{label}: {} supported cashier origins", supported.len());
        let owner = supported
            .into_iter()
            .min_by(|a, b| {
                let distance =
                    |p| DVec2::from_array(p).distance_squared(DVec2::from_array(district.focus));
                distance(a.pos).total_cmp(&distance(b.pos))
            })
            .context("no generated cashier with a supported home and nearby footway")?;
        let (id, walker, home, initial) = (owner.id, owner.walker_id, owner.home_place, owner.pos);
        let employee = (*owner).clone();
        let schedule = owner.schedule.clone();
        let door = life.places.get(place).context("missing market")?.door;
        let station = &district.shop.layout;
        let marks = &station.checkout_lanes;
        let entrance = xz(station.entrance.to_array());
        let approach = district.focus;
        eprintln!(
            "{label}: id {id} home {home} start {initial:?}, target {:?}, outside supported={}, footway={:?}",
            door.pos,
            pavement(approach),
            eo_sim::life::sidewalk::anchor(net, approach, 6.)
        );
        // Same rates as connect_resident_neighborhood. No deposits, actor
        // edits, claims, inventory or prior ledger are supplied by the test.
        life.set_daily_residents(&[id])?;
        life.set_households(&[id], 1600, 625)?;
        let balance = life.resident_balance_cents(id).context("missing wallet")?;
        let fleet = Fleet::default();
        let mut walked = false;
        let mut travel = 0.;
        let mut closest = f64::INFINITY;
        let mut nearest_street = None;
        let mut entered = false;
        let mut seen_interior = false;
        let mut clear_interior = true;
        let mut authority = false;
        let mut previous = DVec2::from_array(initial);
        let mut previous_y: Option<f64> = None;
        let mut last_street_y = None;
        let mut first_floor_y = None;
        let mut largest_step_y = 0.0_f64;
        let mut last = "home";
        for k in 0..60 * 12 * 60 {
            let seconds = start_s + f64::from(k) * FIXED_STEP_S;
            life.step(
                net,
                &fleet,
                district.focus,
                seconds / 3600.,
                seconds,
                FIXED_STEP_S,
                &[],
            );
            let c = life
                .citizens
                .iter()
                .find(|c| c.id == id)
                .context("lost generated cashier")?;
            ensure!(
                c.walker_id == walker && c.home_place == home && c.schedule == schedule,
                "cashier identity or schedule changed"
            );
            let pos = DVec2::from_array(c.pos);
            let stride = pos.distance(previous);
            closest = closest.min(pos.distance(entrance));
            let mut on_duty = false;
            let mut frame_y = None;
            if c.materialized {
                match &c.leg {
                    CitizenLeg::Walking {
                        purpose: WalkPurpose::ToPlace(target),
                        route,
                        ..
                    } if *target == place => {
                        last = if route.is_some() {
                            "routed"
                        } else {
                            "approach"
                        };
                        walked |= route.is_some() && stride > 0.;
                        travel += stride;
                        // Outdoor feet use the walk map when the resident
                        // carries the native NaN ground-height sentinel.
                        let y = if c.y.is_finite() {
                            c.y
                        } else {
                            elevation(c.pos)
                        };
                        ensure!(
                            y.is_finite(),
                            "{label}: missing street elevation at {pos:?}"
                        );
                        let gap = pos.distance(entrance);
                        if nearest_street.is_none_or(|(d, _)| gap < d) {
                            nearest_street = Some((gap, y));
                        }
                        frame_y = Some(y);
                    }
                    CitizenLeg::InVenue {
                        venue_id,
                        place_id,
                        stage,
                        slot_id,
                        nav_path,
                        nav_idx,
                        checkout_lane,
                        ..
                    } if *venue_id == market && *place_id == place => {
                        if !seen_interior {
                            last_street_y = previous_y;
                            entered = walked
                                && travel > 0.
                                && previous.distance(entrance) <= 0.30
                                && last_street_y.is_some();
                            seen_interior = true;
                        }
                        // The handoff tick can still have the street sentinel
                        // at the same feet. Later indoor frames need a real Y.
                        let y = if c.y.is_finite() {
                            first_floor_y.get_or_insert(c.y);
                            c.y
                        } else {
                            ensure!(
                                first_floor_y.is_none() && pos.distance(entrance) <= 0.30,
                                "{label}: no indoor height at tick {k}, {pos:?}"
                            );
                            elevation(c.pos)
                        };
                        ensure!(
                            y.is_finite(),
                            "{label}: missing handoff elevation at {pos:?}"
                        );
                        frame_y = Some(y);
                        if let Some(before) = previous_y {
                            largest_step_y = largest_step_y.max((y - before).abs());
                            clear_interior &=
                                clear(station, [previous.x, before, previous.y], [pos.x, y, pos.y])
                                    && stride <= 0.10
                                    && (y - before).abs() <= 0.12;
                        } else {
                            clear_interior = false;
                        }
                        last = match stage {
                            VenueStage::CashierDuty => "cashier",
                            VenueStage::EnterVestibule => "vestibule",
                            _ => "other store activity",
                        };
                        if *stage == VenueStage::CashierDuty
                            && let (Some(slot), Some(lane)) = (*slot_id, *checkout_lane)
                        {
                            let v = life.venues.get(market).context("missing market venue")?;
                            let register = &v.checkout_lanes[lane as usize];
                            let mark = &v.slots[slot as usize];
                            on_duty = entered
                                && clear_interior
                                && first_floor_y.is_some()
                                && *nav_idx >= nav_path.len()
                                && register.cashier_id == id
                                && register.cashier_slot == slot
                                && mark.occupant == id
                                && mark.kind == SmartSlotKind::CheckoutRegisterCashier
                                && mark.pos == marks[lane as usize].cashier.to_array()
                                && DVec3::new(pos.x, c.y, pos.y)
                                    .distance(marks[lane as usize].cashier)
                                    <= 0.08
                                && c.speed.abs() <= 0.08
                                && c.schedule[c.active_block].is_cashier_shift
                                && c.schedule[c.active_block].place_id == place;
                        }
                    }
                    _ => {}
                }
            }
            authority |= on_duty;
            previous = pos;
            previous_y = frame_y;
            if life.household(id).context("lost household")?.earned_cents > 0 {
                ensure!(
                    on_duty,
                    "{label}: wage without a verified arrival and register claim"
                );
                break;
            }
        }
        let earned = life
            .household(id)
            .context("missing final household")?
            .earned_cents;
        let wages: i64 = life
            .household_events()
            .filter(|e| e.id == id && e.kind == "wage" && e.place == place)
            .map(|e| e.amount_cents)
            .sum();
        eprintln!(
            "{label}: walked={walked} travel={travel:.3} closest={closest:.3} entered={entered}"
        );
        eprintln!(
            "{label}: nearest walking (distance, y)={nearest_street:?} room_floor={:.4}",
            station.floor_y
        );
        eprintln!(
            "{label}: street_y={last_street_y:?} first_indoor_y={first_floor_y:?} max_vertical_step={largest_step_y:.4} m"
        );
        eprintln!(
            "{label}: clear_interior={clear_interior} last={last} authority={authority} wages={earned} cents"
        );
        ensure!(
            earned as i64 == wages,
            "{label}: missing or inconsistent wage receipt"
        );
        if earned > 0 {
            ensure!(
                life.resident_balance_cents(id) == Some(balance + earned as u32),
                "wage missing from wallet"
            );
        }
        Ok((earned, employee))
    }

    #[test]
    #[ignore = "full SF street and market survey, pre-shift observations with cafe on and off at 60 Hz"]
    fn real_bay_market_catalog_and_generated_cashier_commute() -> Result<()> {
        let mut district = District::load()?;
        let original = Arc::clone(&district.places);
        let sim = district.shop.verified_venue()?;
        let addresses: Vec<_> = original
            .by_building(ID)
            .iter()
            .filter_map(|&id| original.get(id))
            .filter(|p| p.kind == PlaceKind::Supermarket)
            .collect();
        let [address] = addresses.as_slice() else {
            anyhow::bail!(
                "expected one native supermarket address, found {}",
                addresses.len()
            );
        };
        let id = address.id;
        let raw = address.door;
        let door = xz(sim.door_center);
        let gap = DVec2::from_array(raw.pos).distance(door);
        let dot = DVec2::from_array(raw.normal).dot(DVec2::from_array(sim.door_normal));
        eprintln!(
            "Bay Market {id} address {raw:?} vs loaded {door:?} {:?}: gap={gap:.4} m dot={dot:.6}",
            sim.door_normal
        );
        ensure!(
            gap > 0.30 && dot > 0.98,
            "expected the recorded frontage offset, not another facade"
        );
        let bound = Arc::new(agents::daily_support::market_address(&original, &sim)?);
        assert_eq!(original.all().len(), bound.all().len());
        for (a, b) in original.all().iter().zip(bound.all()) {
            assert_eq!(
                (a.id, &a.building_id, a.kind),
                (b.id, &b.building_id, b.kind)
            );
            if a.id != id {
                assert_eq!(a.door, b.door);
            }
        }
        let corrected = bound.get(id).context("lost market address")?.door;
        assert_eq!(corrected.pos, door.to_array());
        assert_eq!(corrected.normal, sim.door_normal);
        let (unbound, employee) = commute(&mut district, original, id, "original", true)?;
        assert_eq!(unbound, 0);
        for cafe in [false, true] {
            let label = if cafe { "bound+cafe" } else { "bound" };
            let (earned, same) = commute(&mut district, Arc::clone(&bound), id, label, cafe)?;
            ensure!(
                same.id == employee.id
                    && same.walker_id == employee.walker_id
                    && same.profile.household_id == employee.profile.household_id
                    && same.home_place == employee.home_place
                    && same.work_place == employee.work_place
                    && same.pos == employee.pos
                    && same.schedule == employee.schedule,
                "{label}: generated a different employee than the original-address control"
            );
            ensure!(
                earned > 0,
                "no verified employee reached the loaded market, cafe={cafe}"
            );
        }
        Ok(())
    }
}
