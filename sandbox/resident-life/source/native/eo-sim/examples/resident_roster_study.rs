//! Measure retained allocations and identity recovery after streaming 160 districts.
//! Run from native/ with `cargo run --release --locked -p eo-sim --example resident_roster_study`.
//! Pass `-- retained` for the same-sized in-memory population control.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use eo_data::places::{DoorAnchor, Place, PlaceId, PlaceIndex, PlaceKind};
use eo_sim::behavior::{MemoryEntry, MemoryKind, PLAYER_ACTOR_ID};
use eo_sim::life::{CitizenId, LifeSim};
use eo_sim::network::Network;
use eo_sim::social::Personality;
use eo_sim::stalls::{ParkingDims, StallRegistry};
use eo_sim::vehicles::Fleet;
use eo_sim::venues::VenueRegistry;
use eo_sim::{SignalTiming, Standards};

const DISTRICTS: usize = 160;
const RESIDENTS_PER_DISTRICT: usize = 40;
const EXPECTED_POPULATION: usize = (DISTRICTS + 1) * RESIDENTS_PER_DISTRICT;
const HOUR: f64 = 23.0;
const DT: f64 = 1.0 / 60.0;

struct TrackedSystem;

static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: The wrapper forwards the caller's contract unchanged to System.
// The counters have no allocations and record only successful operations.
unsafe impl GlobalAlloc for TrackedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            LIVE.fetch_add(layout.size(), Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, size) };
        if !next.is_null() {
            if size >= layout.size() {
                LIVE.fetch_add(size - layout.size(), Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - size, Relaxed);
            }
        }
        next
    }
}

#[global_allocator]
static ALLOCATOR: TrackedSystem = TrackedSystem;

#[derive(Clone, Copy)]
struct Return {
    id: CitizenId,
    home: PlaceId,
    walker: u32,
    household: u32,
    personality: Personality,
    wallet: u32,
    memory: MemoryEntry,
}

fn district_center(district: usize) -> [f64; 2] {
    [
        900.0 * (district % 14) as f64,
        900.0 * (district / 14) as f64,
    ]
}

fn places() -> PlaceIndex {
    let mut records = Vec::new();
    for district in 0..=DISTRICTS {
        let [x, z] = district_center(district);
        let kinds = [PlaceKind::Home; 16].into_iter().chain([
            PlaceKind::Workplace,
            PlaceKind::School,
            PlaceKind::Supermarket,
            PlaceKind::Cafe,
            PlaceKind::Restaurant,
            PlaceKind::ParkPlaza,
        ]);
        for (i, kind) in kinds.enumerate() {
            let id = records.len() as u32;
            let pos = [x + i as f64 * 1.7 + 3.0, z + 14.0];
            records.push(Place {
                id,
                building_id: format!("district-{district}-{i}"),
                name: format!("District {district} {kind:?} {i}"),
                kind,
                door: DoorAnchor {
                    pos,
                    normal: [0.0, -1.0],
                },
                centroid: pos,
                residential_units: u32::from(kind == PlaceKind::Home),
                storeys: 2,
                open_hours: [0.0, 24.0],
            });
        }
    }
    PlaceIndex::from_places(records)
}

fn main() -> anyhow::Result<()> {
    let retained = match std::env::args().nth(1).as_deref() {
        None | Some("streamed") => false,
        Some("retained") => true,
        Some(mode) => anyhow::bail!("unknown study mode {mode}: use streamed or retained"),
    };
    let paths = eo_data::DataPaths::discover()?;
    let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths)?)?);
    let fleet = Fleet::default();
    let places = Arc::new(places());
    let stalls = StallRegistry::new(ParkingDims::bundled()?);
    let mut life = LifeSim::new(5, places, stalls, VenueRegistry::new());
    life.enable_cafe_life = true;
    life.enable_district_streaming = true;
    life.enable_behavior = true;
    life.enable_vehicles = false;
    life.enable_social = false;

    let mut returns = Vec::with_capacity(DISTRICTS);
    let mut frame = 0;
    let mut visit = |life: &mut LifeSim, focus| {
        let time = f64::from(frame) * DT;
        life.step(&net, &fleet, focus, HOUR, time, DT, &[]);
        frame += 1;
    };
    let baseline = LIVE.load(Relaxed);
    life.populate_near(
        &net,
        district_center(0),
        380.0,
        RESIDENTS_PER_DISTRICT,
        HOUR,
    );
    visit(&mut life, district_center(0));
    let mut peak_slots = life.citizens.len();
    for district in 1..=DISTRICTS {
        let focus = district_center(district);
        if retained {
            life.populate_near(&net, focus, 380.0, RESIDENTS_PER_DISTRICT, HOUR);
        }
        visit(&mut life, focus);
        assert_eq!(
            life.resident_count(),
            (district + 1) * RESIDENTS_PER_DISTRICT
        );
        peak_slots = peak_slots.max(life.citizens.len());
        let mut local = life.citizens.iter().filter(|c| {
            life.places.get(c.home_place).is_some_and(|place| {
                let [x, z] = place.door.pos;
                (x - focus[0]).hypot(z - focus[1]) < 75.0
            })
        });
        let group = [0, 1].map(|i| {
            let c = local.next().expect("district has two local residents");
            Return {
                id: c.id,
                home: c.home_place,
                walker: c.walker_id,
                household: c.profile.household_id,
                personality: c.personality,
                wallet: 200 + (2 * district + i) as u32,
                memory: MemoryEntry {
                    time: 0.0,
                    actor_id: PLAYER_ACTOR_ID,
                    kind: MemoryKind::FriendlyGreeting,
                    place_id: c.home_place,
                    salience: 0.9,
                    valence: 0.6,
                    confidence: 1.0,
                },
            }
        });
        for sample in group {
            assert!(life.set_cafe_balance(sample.id, sample.wallet));
            life.inject_citizen_memory(sample.id, sample.memory);
        }
        returns.push(group);
    }

    let retained_bytes = LIVE.load(Relaxed) - baseline;
    let mut dormant_samples = 0;
    for (i, group) in returns.into_iter().enumerate() {
        let focus = district_center(i + 1);
        for sample in group {
            dormant_samples += usize::from(!life.citizens.iter().any(|c| c.id == sample.id));
            assert!(life.citizen_pos(sample.id).is_some());
        }
        // The ordinary distance-based restore admits at most 24 per step.
        for _ in 0..3 {
            visit(&mut life, focus);
        }
        for sample in group {
            let (slot, c) = life
                .citizens
                .iter()
                .enumerate()
                .find(|(_, c)| c.id == sample.id)
                .expect("a resident returns at their district");
            assert!(c.materialized);
            assert_eq!(c.home_place, sample.home);
            assert_eq!(c.walker_id, sample.walker);
            assert_eq!(c.profile.household_id, sample.household);
            assert_eq!(c.personality, sample.personality);
            let ledger = life.cafe_decision(sample.id).unwrap();
            assert_eq!(ledger.actor_index, slot);
            assert_eq!(ledger.balance_cents, sample.wallet);
            assert!(life.citizen_memories(sample.id).contains(&sample.memory));
            assert!(life.social.graph.get(sample.id, PLAYER_ACTOR_ID).is_some());
        }
        assert_eq!(life.resident_count(), EXPECTED_POPULATION);
    }
    if !retained {
        assert!(peak_slots < EXPECTED_POPULATION);
        assert!(dormant_samples > DISTRICTS);
    }
    let mode = if retained { "retained" } else { "streamed" };
    println!(
        "mode={mode} districts={DISTRICTS} residents={EXPECTED_POPULATION} peak_slots={peak_slots} live_allocated_bytes={retained_bytes} verified_returns={} dormant_samples={dormant_samples}",
        2 * DISTRICTS,
    );
    Ok(())
}
