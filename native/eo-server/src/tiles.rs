//! The server's collision tiles: each 128 m tile is cooked once (heightfield,
//! building prisms, street surface) on a few worker threads, kept while any
//! player's world wants it, and inserted into every player's own Rapier
//! world as a copy that shares the shapes (`BuiltTile::clone`). Memory is
//! one cooked set for the area the players are in, not one per player.

use crate::parking::arrival::BayPlan;
use eo_player::world::{BuildingSet, BuiltTile, GroundProvider, TileFeed, TileKey, cook_tile};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[derive(Default)]
struct State {
    cooked: HashMap<TileKey, (Arc<BuiltTile>, Instant)>,
    queue: Vec<(TileKey, (f64, f64))>,
    busy: std::collections::HashSet<TileKey>,
    bays: VecDeque<(std::sync::Weak<BayPlan>, Arc<eo_props::PropsWorld>)>,
    // Under continuous streaming neither type of request may starve.
    last_was_tile: bool,
    stop: bool,
    cook_ms: Vec<f64>,
}

pub struct SharedTiles {
    state: Arc<(Mutex<State>, Condvar)>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl SharedTiles {
    pub fn start(ground: Arc<dyn GroundProvider>, buildings: Arc<BuildingSet>, threads: usize) -> Arc<Self> {
        let state = Arc::new((Mutex::new(State::default()), Condvar::new()));
        let hs = (0..threads.max(1))
            .map(|k| {
                let (s, g, b) = (state.clone(), ground.clone(), buildings.clone());
                std::thread::Builder::new()
                    .name(format!("eo-server-tiles-{k}"))
                    .spawn(move || {
                        'worker: loop {
                            let key = {
                                let (m, cv) = &*s;
                                let mut st = m.lock().unwrap();
                                loop {
                                    if st.stop {
                                        return;
                                    }
                                    if (st.last_was_tile || st.queue.is_empty())
                                        && let Some((plan, map)) = st.bays.pop_front()
                                    {
                                        st.last_was_tile = false;
                                        drop(st);
                                        if let Some(plan) = plan.upgrade() {
                                            plan.load(&map);
                                        }
                                        continue 'worker;
                                    }
                                    if let Some(i) = (0..st.queue.len()).min_by(|&a, &b| {
                                        let (ka, ca) = st.queue[a];
                                        let (kb, cb) = st.queue[b];
                                        ka.distance_to(ca.0, ca.1).total_cmp(&kb.distance_to(cb.0, cb.1))
                                    }) {
                                        let (k, _) = st.queue.swap_remove(i);
                                        st.last_was_tile = true;
                                        st.busy.insert(k);
                                        break k;
                                    }
                                    st = cv.wait(st).unwrap();
                                }
                            };
                            let t = cook_tile(key, &*g, &b);
                            let (m, _) = &*s;
                            let mut st = m.lock().unwrap();
                            st.busy.remove(&key);
                            st.cook_ms.push(t.cook_ms);
                            st.cooked.insert(key, (Arc::new(t), Instant::now()));
                        }
                    })
                    .expect("spawn tile cooker")
            })
            .collect();
        Arc::new(Self { state, threads: hs })
    }

    /// Only a live trip owns its result. Reconnecting, changing modes or
    /// cancelling a trip cannot give a later request the previous answer.
    pub(crate) fn request_bays(&self, map: &Arc<eo_props::PropsWorld>, at: [f64; 3]) -> Arc<BayPlan> {
        let plan = Arc::new(BayPlan::new(at));
        let (m, cv) = &*self.state;
        let mut st = m.lock().unwrap();
        st.bays.retain(|(pending, _)| pending.strong_count() != 0);
        st.bays.push_back((Arc::downgrade(&plan), map.clone()));
        cv.notify_one();
        plan
    }

    /// Drop cooked tiles nobody fetched for `idle_s` (worlds holding them keep their copies).
    pub fn evict(&self, idle_s: f64) -> usize {
        let (m, _) = &*self.state;
        let mut st = m.lock().unwrap();
        let before = st.cooked.len();
        st.cooked.retain(|_, (_, t)| t.elapsed().as_secs_f64() < idle_s);
        before - st.cooked.len()
    }

    pub fn resident(&self) -> usize {
        self.state.0.lock().unwrap().cooked.len()
    }

    pub fn cook_ms(&self) -> Vec<f64> {
        self.state.0.lock().unwrap().cook_ms.clone()
    }
}

impl SharedTiles {
    fn request(&self, key: TileKey, center: (f64, f64)) -> Option<Arc<BuiltTile>> {
        let (m, cv) = &*self.state;
        let mut st = m.lock().unwrap();
        if let Some((t, used)) = st.cooked.get_mut(&key) {
            *used = Instant::now();
            return Some(t.clone());
        }
        if !st.busy.contains(&key) && !st.queue.iter().any(|q| q.0 == key) {
            st.queue.push((key, center));
            cv.notify_one();
        }
        None
    }
}

impl TileFeed for SharedTiles {
    fn fetch(&self, key: TileKey, center: (f64, f64)) -> Option<BuiltTile> {
        self.request(key, center).map(|tile| (*tile).clone())
    }

    fn prefetch(&self, key: TileKey, center: (f64, f64)) -> bool {
        self.request(key, center).is_some()
    }
}

impl Drop for SharedTiles {
    fn drop(&mut self) {
        {
            let (m, cv) = &*self.state;
            m.lock().unwrap().stop = true;
            cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
