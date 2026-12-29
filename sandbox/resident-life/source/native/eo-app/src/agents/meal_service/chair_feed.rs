//! A measured target is tied to the exact loaded kit entry. Closing a
//! shell turns off its surfaces even if the simulation keeps its roster.
use super::{HouseItems, KitEntry, Venue, VenueLayout, chair_pan};
use eo_agents::feed::{ResidentChairs, SurveyedChair};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

struct Room {
    entry: Weak<KitEntry>,
    visible: Arc<AtomicBool>,
    measurements: Arc<[SurveyedChair]>,
}

#[derive(Default)]
pub(in super::super) struct Chairs {
    pub feed: ResidentChairs,
    rooms: Mutex<HashMap<String, Room>>,
    epoch: AtomicU64,
}

impl Chairs {
    pub(in super::super) fn scan(
        &self,
        entry: &Arc<KitEntry>,
        items: &HouseItems,
        room: &VenueLayout,
    ) {
        let chairs = match chair_pan::survey(entry, items, room) {
            Ok(chairs) if !chairs.is_empty() => chairs,
            Ok(_) => {
                self.invalidate(&room.building_id);
                return;
            }
            Err(error) => {
                self.invalidate(&room.building_id);
                eprintln!("No measured seat surface in {}: {error}", room.building_id);
                return;
            }
        };
        let measurements: Vec<_> = chairs
            .into_values()
            .map(|c| SurveyedChair {
                slot: c.slot,
                key: c.key,
                point: c.point,
                yaw: c.yaw,
                floor: c.floor,
                pan: c.pan,
            })
            .collect();
        let Ok(mut rooms) = self.rooms.lock() else {
            return;
        };
        if let Some(old) = rooms.insert(
            room.building_id.clone(),
            Room {
                entry: Arc::downgrade(entry),
                visible: Arc::new(AtomicBool::new(false)),
                measurements: measurements.into(),
            },
        ) {
            old.visible.store(false, Ordering::Release);
        }
        // Opening a shell can precede its first fit by one frame.
        self.epoch.store(0, Ordering::Release);
    }

    fn invalidate(&self, building: &str) {
        if let Ok(mut rooms) = self.rooms.lock()
            && let Some(old) = rooms.remove(building)
        {
            old.visible.store(false, Ordering::Release);
        }
    }

    pub(in super::super) fn observe(&self, doors: &crate::kit_doors::KitDoors) {
        let epoch = doors.shell_epoch();
        if epoch == self.epoch.load(Ordering::Acquire) {
            return;
        }
        let Ok(rooms) = self.rooms.try_lock() else {
            return;
        };
        if !rooms.is_empty() {
            let open = doors.open_entries();
            for (building, room) in rooms.iter() {
                let active = room.entry.upgrade().is_some_and(|old| {
                    open.iter()
                        .any(|entry| entry.id == *building && Arc::ptr_eq(entry, &old))
                });
                room.visible.store(active, Ordering::Release);
            }
        }
        self.epoch.store(epoch, Ordering::Release);
    }

    pub(in super::super) fn install(&self, room: &mut Venue) -> usize {
        let Some((visible, chairs)) = self.rooms.lock().ok().and_then(|rooms| {
            rooms
                .get(&room.building_id)
                .map(|r| (r.visible.clone(), r.measurements.clone()))
        }) else {
            return 0;
        };
        self.feed.install(room, visible, chairs.iter().cloned())
    }
}
