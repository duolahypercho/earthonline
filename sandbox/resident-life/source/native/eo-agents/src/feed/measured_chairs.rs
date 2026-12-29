//! Only the live request knows the pose key. Never look up a person by
//! outfit, physical proximity or an ordinal into the pre-fit furniture.
use super::{Feeder, LiveHeroRequest, LivePosePool};
use crate::pose_pool::ChairPan;
use eo_sim::interaction::{MeasuredChair, SeatSupport};
use eo_sim::output::{ID_NONE, NpcRichState};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

/// An immutable surface, measured in the installed scene.
#[derive(Clone)]
pub struct SurveyedChair {
    pub slot: u32,
    pub key: u64,
    pub point: [f64; 3],
    pub yaw: f64,
    pub floor: f64,
    pub pan: ChairPan,
}

struct Installation {
    identity: MeasuredChair,
    chair: SurveyedChair,
    visible: Arc<AtomicBool>,
}

impl Installation {
    fn matches(&self, rich: &NpcRichState, origin: [f64; 2]) -> bool {
        if !self.visible.load(Ordering::Acquire)
            || rich.citizen_id == ID_NONE
            || rich.walker_id == ID_NONE
            || !rich.interior_y.is_finite()
            || (rich.interior_y - self.chair.floor as f32).abs() > 0.002
        {
            return false;
        }
        let Some(pose) = rich.interaction else {
            return false;
        };
        if pose.measured_chair != Some(self.identity) {
            return false;
        }
        // A reserved approach has a chair identity but no seated weight.
        // Do not force a seated target during that approach.
        pose.seat.is_none_or(|seat| {
            let point = [
                f64::from(seat.point[0]) + origin[0],
                f64::from(seat.point[1]),
                f64::from(seat.point[2]) + origin[1],
            ];
            seat.support == SeatSupport::Chair(self.identity.key)
                && pose
                    .seat_stance
                    .is_some_and(|p| p.iter().all(|v| v.is_finite()))
                && (seat.yaw - self.chair.yaw as f32).abs() <= 1e-5
                && point
                    .into_iter()
                    .zip(self.chair.point)
                    .all(|(a, b)| (a - b).abs() <= 0.002)
        })
    }
}

/// Shared by a single local scene and its feed thread. Room changes occur
/// on the simulation side. The render worker never waits for a writer.
#[derive(Clone, Default)]
pub struct ResidentChairs(Arc<RwLock<Catalog>>);

#[derive(Default)]
struct Catalog {
    generation: u64,
    entries: HashMap<u64, Arc<Installation>>,
}

impl ResidentChairs {
    /// Replace only this venue. A generation is minted on the receiving
    /// simulation and cannot be reused by another chair in a later load.
    pub fn install(
        &self,
        room: &mut eo_sim::venues::Venue,
        visible: Arc<AtomicBool>,
        measured: impl IntoIterator<Item = SurveyedChair>,
    ) -> usize {
        let Ok(mut catalog) = self.0.write() else {
            return 0;
        };
        let Some(generation) = catalog.generation.checked_add(1) else {
            return 0;
        };
        catalog.generation = generation;
        catalog.entries.retain(|_, v| v.identity.venue != room.id);
        let mut count = 0;
        for chair in measured {
            if !chair.floor.is_finite()
                || room.floor_y != chair.floor
                || catalog.entries.contains_key(&chair.key)
                || !room.bind_measured_chair(
                    chair.slot,
                    chair.key,
                    generation,
                    chair.point,
                    chair.yaw,
                )
            {
                continue;
            }
            let identity = MeasuredChair {
                venue: room.id,
                slot: chair.slot,
                key: chair.key,
                generation,
            };
            catalog.entries.insert(
                chair.key,
                Arc::new(Installation {
                    identity,
                    chair,
                    visible: visible.clone(),
                }),
            );
            count += 1;
        }
        count
    }
}

#[derive(Clone)]
struct Active {
    seat: Arc<Installation>,
    citizen: u32,
    walker: u32,
    last: f64,
    seated: bool,
}

impl Active {
    fn retaining(&self, rich: &NpcRichState, now: f64) -> bool {
        self.seated
            && self.citizen == rich.citizen_id
            && self.walker == rich.walker_id
            && (0. ..=1.65).contains(&(now - self.last))
            && self.seat.visible.load(Ordering::Acquire)
            && (rich.interior_y - self.seat.chair.floor as f32).abs() <= 0.002
            && !rich
                .interaction
                .is_some_and(|p| p.seat.is_some() || p.measured_chair.is_some() || p.bed.is_some())
    }
}

#[derive(Default)]
pub(super) struct Bindings {
    catalog: Option<ResidentChairs>,
    active: HashMap<u64, Active>,
}

impl Feeder {
    pub fn set_resident_chairs(&mut self, chairs: ResidentChairs) {
        self.resident_chairs.clear(&mut self.pose_pool);
        self.resident_chairs.catalog = Some(chairs);
    }
}

impl Bindings {
    pub(super) fn clear(&mut self, pool: &mut LivePosePool) {
        for (key, _) in self.active.drain() {
            pool.set_citizen_interior_support(key, None);
            pool.set_citizen_chair_support(key, None);
        }
    }

    pub(super) fn apply(
        &mut self,
        pool: &mut LivePosePool,
        requests: &[LiveHeroRequest<'_>],
        now: f64,
    ) {
        let Some(catalog) = &self.catalog else { return };
        if self.active.is_empty()
            && !requests.iter().any(|r| {
                r.rich
                    .is_some_and(|s| s.interaction.is_some_and(|p| p.measured_chair.is_some()))
            })
        {
            return;
        }
        let Ok(snap) = catalog.0.try_read() else {
            self.clear(pool);
            return;
        };
        let mut next = HashMap::new();
        let mut keys = HashSet::new();
        let mut duplicates = HashSet::new();
        let mut seats = HashSet::new();
        let mut contested = HashSet::new();
        for req in requests {
            if !keys.insert(req.citizen_key) {
                duplicates.insert(req.citizen_key);
            }
            if let Some(id) = req.rich.and_then(|s| s.interaction?.measured_chair)
                && !seats.insert(id.key)
            {
                contested.insert(id.key);
            }
        }
        for req in requests {
            let key = req.citizen_key;
            if duplicates.contains(&key)
                || req.seated_wheel_local.is_some()
                || req.pose_override.is_some()
                || !now.is_finite()
            {
                continue;
            }
            let Some(rich) = req.rich else { continue };
            let old = self.active.get(&key);
            if let Some(id) = rich.interaction.and_then(|p| p.measured_chair) {
                let Some(item) = snap.entries.get(&id.key) else {
                    continue;
                };
                if contested.contains(&id.key) || !item.matches(rich, req.region_origin) {
                    continue;
                }
                let seated = rich.interaction.is_some_and(|p| p.seat.is_some())
                    || old.is_some_and(|o| {
                        o.citizen == rich.citizen_id
                            && o.walker == rich.walker_id
                            && Arc::ptr_eq(item, &o.seat)
                            && o.seated
                    });
                next.insert(
                    key,
                    Active {
                        seat: item.clone(),
                        citizen: rich.citizen_id,
                        walker: rich.walker_id,
                        last: now,
                        seated,
                    },
                );
            } else if let Some(held) = old.filter(|h| h.retaining(rich, now))
                && !seats.contains(&held.seat.identity.key)
                && snap
                    .entries
                    .get(&held.seat.identity.key)
                    .is_some_and(|p| Arc::ptr_eq(p, &held.seat))
            {
                next.insert(key, held.clone());
            }
        }
        drop(snap);
        for (&key, old) in &self.active {
            if !next.get(&key).is_some_and(|new| {
                old.citizen == new.citizen
                    && old.walker == new.walker
                    && Arc::ptr_eq(&new.seat, &old.seat)
            }) {
                pool.set_citizen_interior_support(key, None);
                pool.set_citizen_chair_support(key, None);
            }
        }
        for (&key, binding) in &next {
            if !pool.has_measured_chair(key) {
                pool.set_citizen_interior_support(key, Some(binding.seat.chair.floor as f32));
                pool.set_citizen_chair_support(key, Some(binding.seat.chair.pan.clone()));
            }
        }
        self.active = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GpuAgent;
    use eo_sim::interaction::{InteractionPose, SeatTarget};
    use glam::Vec3;

    fn seat(key: u64, slot: u32) -> Arc<Installation> {
        Arc::new(Installation {
            identity: MeasuredChair {
                venue: 5,
                slot,
                key,
                generation: 9,
            },
            chair: SurveyedChair {
                slot,
                key,
                point: [1010. + f64::from(slot), 4.46, -408.],
                yaw: 0.,
                floor: 4.,
                pan: ChairPan::new(&[[
                    Vec3::new(-0.19, 0., -0.2),
                    Vec3::new(0., 0., 0.2),
                    Vec3::new(0.19, 0., -0.2),
                ]])
                .unwrap(),
            },
            visible: Arc::new(AtomicBool::new(true)),
        })
    }

    fn occupant(citizen: u32, seat: &Installation) -> NpcRichState {
        NpcRichState {
            citizen_id: citizen,
            walker_id: citizen + 300,
            interior_y: 4.,
            interaction: Some(InteractionPose {
                measured_chair: Some(seat.identity),
                seat_stance: Some([10. + seat.identity.slot as f32 + 0.548, 4., -7.86]),
                seat: Some(SeatTarget {
                    point: [10. + seat.identity.slot as f32, 4.46, -8.],
                    support: SeatSupport::Chair(seat.identity.key),
                    weight: 1.,
                    yaw: 0.,
                }),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn req<'a>(key: u64, rich: &'a NpcRichState, agent: &'a GpuAgent) -> LiveHeroRequest<'a> {
        LiveHeroRequest {
            citizen_key: key,
            agent_index: 0,
            agent,
            rich: Some(rich),
            region_origin: [1000., -400.],
            dist_to_cam: 1.,
            seated_wheel_local: None,
            seated_steer_rad: 0.,
            ev100: 0.,
            cold_fog: 0.,
            rain_wetness: 0.,
            wind_world: Vec3::ZERO,
            dna: None,
            emit_strands: false,
            pose_override: None,
        }
    }

    #[test]
    fn measured_chair_feed_keeps_two_actors_independent_across_rebases_and_release() {
        let a = seat(71, 0);
        let b = seat(85, 1);
        let source = ResidentChairs::default();
        source
            .0
            .write()
            .unwrap()
            .entries
            .extend([(71, a.clone()), (85, b.clone())]);
        let mut bindings = Bindings {
            catalog: Some(source),
            ..Default::default()
        };
        let mut pool = LivePosePool::new(3);
        let one = GpuAgent {
            pos: [1010., 4., -408.],
            scale: 1.,
            ..Default::default()
        };
        let two = GpuAgent {
            pos: [1011., 4., -408.],
            scale: 1.,
            ..Default::default()
        };
        let mut x = occupant(184, &a);
        let y = occupant(385, &b);
        let mut approach = x;
        approach.interaction.as_mut().unwrap().seat = None;
        let mut stool = y;
        stool.citizen_id = 729;
        stool.walker_id = 1200;
        stool.interaction.as_mut().unwrap().measured_chair = None;
        bindings.apply(
            &mut pool,
            &[
                req(4000, &approach, &one),
                req(310, &y, &two),
                req(77, &stool, &two),
            ],
            8.,
        );
        assert!(pool.has_measured_chair(4000) && pool.has_measured_chair(310));
        assert!(!pool.has_measured_chair(184) && !pool.has_measured_chair(77));
        x.interaction.as_mut().unwrap().seat.as_mut().unwrap().point[0] -= 20.;
        let mut moved = req(4000, &x, &one);
        moved.region_origin[0] += 20.;
        bindings.apply(&mut pool, &[req(310, &y, &two), moved], 9.);
        assert!(bindings.active[&4000].seated);
        let gone = NpcRichState {
            interaction: None,
            ..x
        };
        bindings.apply(
            &mut pool,
            &[req(4000, &gone, &one), req(310, &y, &two)],
            9.12,
        );
        assert!(pool.has_measured_chair(4000));
        b.visible.store(false, Ordering::Release);
        bindings.apply(
            &mut pool,
            &[req(4000, &gone, &one), req(310, &y, &two)],
            10.,
        );
        assert!(!pool.has_measured_chair(310) && pool.has_measured_chair(4000));
        bindings.apply(&mut pool, &[req(4000, &gone, &one)], 11.);
        assert!(!pool.has_measured_chair(4000));
    }

    #[test]
    fn measured_chair_feed_rejects_duplicate_keys_and_stale_or_wrong_placements() {
        let a = seat(71, 0);
        let b = seat(85, 1);
        let source = ResidentChairs::default();
        source
            .0
            .write()
            .unwrap()
            .entries
            .extend([(71, a.clone()), (85, b.clone())]);
        let mut bindings = Bindings {
            catalog: Some(source.clone()),
            ..Default::default()
        };
        let mut pool = LivePosePool::new(2);
        let actor = GpuAgent {
            pos: [1010., 4., -408.],
            scale: 1.,
            ..Default::default()
        };
        let x = occupant(184, &a);
        let y = occupant(385, &b);
        for pair in [
            [req(2, &x, &actor), req(2, &y, &actor)],
            [req(2, &x, &actor), req(3, &x, &actor)],
        ] {
            bindings.apply(&mut pool, &pair, 8.);
            assert!(bindings.active.is_empty());
        }
        let mut old = x;
        old.interaction
            .as_mut()
            .unwrap()
            .measured_chair
            .as_mut()
            .unwrap()
            .generation -= 1;
        let mut wrong = x;
        wrong
            .interaction
            .as_mut()
            .unwrap()
            .seat
            .as_mut()
            .unwrap()
            .point[2] += 0.2;
        for bad in [
            old,
            wrong,
            NpcRichState {
                interior_y: 3.,
                ..x
            },
        ] {
            bindings.apply(&mut pool, &[req(2, &bad, &actor)], 9.);
            assert!(!pool.has_measured_chair(2));
        }
        bindings.apply(&mut pool, &[req(2, &x, &actor)], 10.);
        assert!(pool.has_measured_chair(2));
        source.0.write().unwrap().entries.clear();
        bindings.apply(&mut pool, &[req(2, &x, &actor)], 10.1);
        assert!(!pool.has_measured_chair(2));
    }
}
