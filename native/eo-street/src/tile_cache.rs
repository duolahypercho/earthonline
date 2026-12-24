//! A byte-bounded, least-recently-used cache of shared tiles that forgets idle tiles.
//!
//! The street world's tile caches (near meshes, walking surfaces, paving,
//! drawn meshes, ground overlays) are filled from any thread and read on the
//! frame path (collision, the agents' footing, the props' seating). They were
//! capped by entry count and cleared wholesale when full, so the load's
//! city-wide sweeps (the structures' joins and walls, the shop lights) left up
//! to the cap's worth of tiles held for the process's life, and a full cache
//! dropped the tiles in use with the rest. This cache holds at most `budget`
//! bytes, forgetting the tiles read longest ago past it, and forgets a tile
//! nobody read for `IDLE_S` seconds: the sweeps keep their working set while
//! they run, and what stays after them is what is read now (round the
//! camera). A tile is rebuilt deterministically, so a forgotten tile comes
//! back the same.
//!
//! Measured (2026-11-28): budgets of 96/48/48/64/48 MB without the idle rule
//! made the structures' joins thrash (70.8 s to 164 s of the load, the mesh
//! cache hitting 46 %), so each budget is close to the old cap's bytes.
//!
//! A read only stamps its entry under the lock (a hash lookup, as the old
//! entry-capped maps did): the walking surface is read per probe from many
//! threads at once (the props' planning, the overlay lattice, foundations),
//! and keeping a recency tree up to date on every read held the lock long
//! enough to make the props' tile planning twice as slow (2026-11-29). The
//! oldest tiles are found when one must go: a scan of the entries on an
//! insert past the budget (an insert follows a tile build, milliseconds),
//! and the idle tiles once each time the clock's second advances.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type Key = (i32, i32);

/// The heap a cached value holds (its own size included), estimated from its
/// buffers' capacities.
pub(crate) trait HeapBytes {
    fn heap_bytes(&self) -> usize;
}

/// `capacity * size_of::<T>()` of a vector's buffer.
pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity() * std::mem::size_of::<T>()
}

impl<T: HeapBytes> HeapBytes for Option<Arc<T>> {
    fn heap_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.as_ref().map_or(0, |v| v.heap_bytes())
    }
}

impl<T: HeapBytes> HeapBytes for Arc<T> {
    fn heap_bytes(&self) -> usize {
        T::heap_bytes(self)
    }
}

/// A tile nobody read for this long (s) is forgotten.
pub(crate) const IDLE_S: u32 = 30;

/// While loading (`TileCache::set_loading`), every budget is this many times
/// larger and nothing is forgotten for being idle: stage A6's street joins
/// (eo-structures `build_joined`) read the same tiles across the city once a
/// solve, a solve longer than `IDLE_S`, and at 1:1 they need more than the
/// play budgets (census 2026-12-05: meshes 992 MB, paving 1229 MB, surfaces
/// 192 MB, against 640 / 128 / 288 MB), so the play budgets rebuilt each
/// tile up to twice a solve. A cache returns what the same inputs build, so
/// this changes only how often a tile is built.
pub(crate) const LOADING_SCALE: usize = 16;
/// The clock is read once per this many reads (an entry records the clock
/// then: a tile's idle time is late by at most that many reads).
const CLOCK_EVERY: u32 = 256;

struct Entry<V> {
    value: V,
    stamp: u64,
    bytes: usize,
    /// The clock (s) at its last read.
    used_s: u32,
}

struct Inner<V> {
    map: HashMap<Key, Entry<V>>,
    /// Reads and inserts so far: an entry's `stamp` is this at its last use.
    clock: u64,
    bytes: usize,
    /// Seconds since the cache was made, as last read; reads since then;
    /// `now_s` when the idle tiles were last swept.
    now_s: u32,
    ops: u32,
    swept_s: u32,
    /// reads that found their tile, and tiles built and kept (`insert`).
    hits: u64,
    misses: u64,
}

impl<V> Inner<V> {
    fn touch(&mut self, key: Key) -> Option<&Entry<V>> {
        self.clock += 1;
        let (clock, now_s) = (self.clock, self.now_s);
        let e = self.map.get_mut(&key)?;
        e.stamp = clock;
        e.used_s = now_s;
        Some(e)
    }

    /// Forget the tiles nobody read for `IDLE_S` (an entry's `used_s` grows
    /// with its `stamp`, so these are the oldest), then the oldest while more
    /// than `budget` bytes are held (the newest stays, whatever its size).
    fn evict(&mut self, budget: usize, keep_idle: bool) {
        drop(self.evict_taking(budget, keep_idle));
    }

    /// Up to `batch` of the oldest tiles that are idle or over `budget`
    /// (`TileCache::release_loading`).
    fn take_oldest(&mut self, budget: usize, batch: usize) -> Vec<V> {
        let mut oldest: Vec<(u64, Key)> = self.map.iter().map(|(&key, e)| (e.stamp, key)).collect();
        if oldest.len() > batch {
            oldest.select_nth_unstable(batch - 1);
            oldest.truncate(batch);
        }
        oldest.sort_unstable();
        let mut gone = Vec::with_capacity(oldest.len());
        for (_, key) in oldest {
            if self.map.len() <= 1 {
                break;
            }
            let idle = self.map.get(&key).is_some_and(|e| e.used_s.saturating_add(IDLE_S) < self.now_s);
            if !idle && self.bytes <= budget {
                break;
            }
            if let Some(e) = self.map.remove(&key) {
                self.bytes -= e.bytes;
                gone.push(e.value);
            }
        }
        gone
    }

    /// `evict`, handing back the tiles it forgets: a caller that cuts
    /// thousands (`TileCache::set_loading`) frees them after the lock.
    fn evict_taking(&mut self, budget: usize, keep_idle: bool) -> Vec<V> {
        let mut gone = Vec::new();
        if self.swept_s != self.now_s && !keep_idle {
            self.swept_s = self.now_s;
            let now_s = self.now_s;
            for (_, e) in self.map.extract_if(|_, e| e.used_s.saturating_add(IDLE_S) < now_s) {
                self.bytes -= e.bytes;
                gone.push(e.value);
            }
        }
        // One tile over (an insert's usual case): the oldest by a scan.
        if self.bytes > budget && self.map.len() > 1 {
            if let Some((&key, _)) = self.map.iter().min_by_key(|(_, e)| e.stamp) {
                if let Some(e) = self.map.remove(&key) {
                    self.bytes -= e.bytes;
                    gone.push(e.value);
                }
            }
        }
        // Still over (a budget cut: `set_loading(false)` takes a cache of
        // thousands of tiles to the play budget): the oldest first from one
        // sort, not a scan of the whole map a tile (about 45 ms for 9,000
        // tiles, under the lock). Stamps are unique (every read and insert
        // moves the clock), so the same tiles go, in the same order.
        if self.bytes > budget && self.map.len() > 1 {
            let mut oldest: Vec<(u64, Key)> = self.map.iter().map(|(&key, e)| (e.stamp, key)).collect();
            oldest.sort_unstable();
            for (_, key) in oldest {
                if self.bytes <= budget || self.map.len() <= 1 {
                    break;
                }
                if let Some(e) = self.map.remove(&key) {
                    self.bytes -= e.bytes;
                    gone.push(e.value);
                }
            }
        }
        gone
    }
}

/// What a cache holds now and how its reads went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    pub tiles: usize,
    pub bytes: usize,
    pub hits: u64,
    pub misses: u64,
}

pub(crate) struct TileCache<V> {
    /// The budget in force: `base`, or `LOADING_SCALE` times it while loading.
    budget: std::sync::atomic::AtomicUsize,
    base: usize,
    /// While loading: tiles nobody read for `IDLE_S` stay.
    loading: std::sync::atomic::AtomicBool,
    started: std::time::Instant,
    inner: Mutex<Inner<V>>,
}

impl<V: Clone + HeapBytes> TileCache<V> {
    /// A cache holding at most `budget` bytes (always the newest tile, whatever its size).
    pub(crate) fn new(budget: usize) -> Self {
        let inner = Inner { map: HashMap::new(), clock: 0, bytes: 0, now_s: 0, ops: 0, swept_s: 0, hits: 0, misses: 0 };
        Self { budget: budget.into(), base: budget, loading: false.into(), started: std::time::Instant::now(), inner: Mutex::new(inner) }
    }

    fn budget(&self) -> usize {
        self.budget.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn keep_idle(&self) -> bool {
        self.loading.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Loading (`LOADING_SCALE`): a larger budget and no idle rule; off, the
    /// budget is the one it was made with again and what is past it goes now.
    pub(crate) fn set_loading(&self, on: bool) {
        let mut c = self.inner.lock().unwrap();
        self.budget.store(if on { self.base * LOADING_SCALE } else { self.base }, std::sync::atomic::Ordering::Relaxed);
        self.loading.store(on, std::sync::atomic::Ordering::Relaxed);
        let gone = c.evict_taking(self.budget(), on);
        drop(c);
        // the tiles' memory freed after the lock: a reader waits only for the choice.
        drop(gone);
    }

    /// `set_loading(false)` in steps (`--tile-release-steps`): at most `batch`
    /// tiles are chosen and taken under the lock at a time, freed outside it,
    /// then `pause`. The loading budget and no idle rule stay until the last
    /// step, so no reader's insert makes the whole cut for us under the lock.
    /// The same tiles go: the idle ones, then the oldest past the budget.
    pub(crate) fn release_loading(&self, batch: usize, pause: std::time::Duration) {
        loop {
            let gone = {
                let mut c = self.inner.lock().unwrap();
                if !self.keep_idle() {
                    return;
                }
                c.now_s = self.started.elapsed().as_secs().min(u32::MAX as u64) as u32;
                c.take_oldest(self.base, batch.max(1))
            };
            let done = gone.len() < batch.max(1);
            drop(gone);
            if done {
                break;
            }
            std::thread::sleep(pause);
        }
        // the rule as it was from here; what readers added meanwhile is little.
        self.set_loading(false);
    }

    /// The tiles held now.
    pub(crate) fn keys(&self) -> Vec<Key> {
        self.inner.lock().unwrap().map.keys().copied().collect()
    }

    /// Every `CLOCK_EVERY` reads: read the clock, forget the idle tiles.
    fn tick(&self, c: &mut Inner<V>) {
        c.ops += 1;
        if c.ops >= CLOCK_EVERY {
            c.ops = 0;
            c.now_s = self.started.elapsed().as_secs().min(u32::MAX as u64) as u32;
            c.evict(self.budget(), self.keep_idle());
        }
    }

    /// The tile at `key`, now the most recently used.
    pub(crate) fn get(&self, key: Key) -> Option<V> {
        let mut c = self.inner.lock().unwrap();
        self.tick(&mut c);
        let v = c.touch(key)?.value.clone();
        c.hits += 1;
        Some(v)
    }

    /// Whether the tile at `key` is held now (not a read: its recency and counts stay).
    #[allow(dead_code)]
    pub(crate) fn contains(&self, key: Key) -> bool {
        self.inner.lock().unwrap().map.contains_key(&key)
    }

    /// Keep `value` at `key` and forget the tiles read longest ago while the
    /// cache holds more than its budget. A tile another thread cached
    /// meanwhile stays and is returned instead (both are built from the same
    /// inputs; the first keeps any ordinals already handed out).
    pub(crate) fn insert(&self, key: Key, value: V) -> V {
        let mut c = self.inner.lock().unwrap();
        self.tick(&mut c);
        if let Some(e) = c.touch(key) {
            return e.value.clone();
        }
        c.misses += 1;
        let bytes = value.heap_bytes();
        let (stamp, used_s) = (c.clock, c.now_s);
        c.map.insert(key, Entry { value: value.clone(), stamp, bytes, used_s });
        c.bytes += bytes;
        c.evict(self.budget(), self.keep_idle());
        value
    }

    /// Forget every tile.
    pub(crate) fn clear(&self) {
        let mut c = self.inner.lock().unwrap();
        c.map.clear();
        c.bytes = 0;
    }

    pub(crate) fn held(&self) -> Held {
        let c = self.inner.lock().unwrap();
        Held { tiles: c.map.len(), bytes: c.bytes, hits: c.hits, misses: c.misses }
    }

    /// (tests) Set the clock to `s` and forget what is idle then.
    #[cfg(test)]
    fn set_clock(&self, s: u32) {
        let mut c = self.inner.lock().unwrap();
        c.now_s = s;
        c.evict(self.budget(), self.keep_idle());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct Blob(usize);
    impl HeapBytes for Blob {
        fn heap_bytes(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn a_release_in_steps_keeps_what_the_release_in_one_keeps() {
        let filled = || {
            let c = TileCache::new(1000);
            c.set_loading(true);
            for i in 0..300 {
                c.insert((i, 0), Blob(7 + (i as usize % 13)));
            }
            // some are read again, so age is not the order of insertion
            for i in (0..300).step_by(7) {
                assert!(c.get((i, 0)).is_some());
            }
            c
        };
        let (one, steps) = (filled(), filled());
        one.set_loading(false);
        steps.release_loading(16, std::time::Duration::ZERO);
        let keys = |c: &TileCache<Blob>| {
            let mut k = c.keys();
            k.sort_unstable();
            k
        };
        assert_eq!(keys(&one), keys(&steps));
        assert_eq!(one.held().bytes, steps.held().bytes);
        assert!(steps.held().bytes <= 1000 && !steps.keep_idle());
    }

    #[test]
    fn the_cache_forgets_the_tiles_read_longest_ago_past_its_budget() {
        let c = TileCache::new(300);
        for i in 0..3 {
            c.insert((i, 0), Blob(100));
        }
        assert_eq!((c.held().tiles, c.held().bytes), (3, 300));
        // reading (0, 0) makes (1, 0) the oldest.
        assert!(c.get((0, 0)).is_some());
        c.insert((3, 0), Blob(100));
        assert_eq!((c.held().tiles, c.held().bytes), (3, 300));
        assert!(c.get((1, 0)).is_none(), "the least recently read tile goes first");
        assert!(c.get((0, 0)).is_some() && c.get((2, 0)).is_some() && c.get((3, 0)).is_some());
        // a tile larger than the budget is kept alone.
        c.insert((4, 0), Blob(1000));
        assert_eq!((c.held().tiles, c.held().bytes), (1, 1000));
        // a tile cached meanwhile stays (and counts once).
        assert_eq!(c.insert((4, 0), Blob(200)).0, 1000);
        assert_eq!((c.held().tiles, c.held().bytes), (1, 1000));
        c.insert((5, 0), Blob(200));
        assert_eq!((c.held().tiles, c.held().bytes), (1, 200), "the newest tile stays");
        let h = c.held();
        assert_eq!((h.hits, h.misses), (4, 6), "{h:?}");
        c.clear();
        assert_eq!((c.held().tiles, c.held().bytes), (0, 0));
    }

    /// A budget cut (`set_loading(false)`) forgets the same tiles as forgetting
    /// the oldest one at a time: every read and insert stamps its tile anew.
    #[test]
    fn a_budget_cut_forgets_the_same_tiles_as_one_at_a_time() {
        let (n, budget) = (3000, 100_000);
        let c = TileCache::new(budget);
        c.set_loading(true);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for i in 0..n {
            c.insert((i, -i), Blob(50 + (next() % 400) as usize));
            if next() % 3 == 0 {
                let back = (next() % (i as u64 + 1)) as i32;
                c.get((back, -back));
            }
        }
        // one at a time, as before: the oldest stamp while over the budget.
        let mut want: Vec<(u64, Key, usize)> = {
            let g = c.inner.lock().unwrap();
            g.map.iter().map(|(&k, e)| (e.stamp, k, e.bytes)).collect()
        };
        let mut bytes: usize = want.iter().map(|w| w.2).sum();
        while bytes > budget && want.len() > 1 {
            let i = (0..want.len()).min_by_key(|&i| want[i].0).unwrap();
            bytes -= want.swap_remove(i).2;
        }
        let mut want: Vec<Key> = want.into_iter().map(|w| w.1).collect();
        c.set_loading(false);
        let mut got: Vec<Key> = c.inner.lock().unwrap().map.keys().copied().collect();
        want.sort_unstable();
        got.sort_unstable();
        assert!(got.len() > 100 && got.len() < n as usize / 2, "{} tiles kept", got.len());
        assert_eq!(got, want);
        assert_eq!(c.held().bytes, bytes);
    }

    #[test]
    fn the_cache_forgets_tiles_nobody_read_for_its_idle_time() {
        let c = TileCache::new(1 << 20);
        c.insert((0, 0), Blob(10)); // read at 0 s
        c.set_clock(20);
        c.insert((1, 0), Blob(10)); // at 20 s
        c.set_clock(25);
        assert!(c.get((0, 0)).is_some(), "25 s: (0, 0) read again");
        c.set_clock(20 + IDLE_S);
        assert_eq!(c.held().tiles, 2, "each was read within the idle time");
        c.set_clock(20 + IDLE_S + 1);
        assert!(c.get((1, 0)).is_none(), "(1, 0), last read at 20 s, is forgotten");
        assert!(c.get((0, 0)).is_some(), "(0, 0), read at 25 s, stays");
        assert_eq!(c.held().bytes, 10);
        c.set_clock(1000);
        assert_eq!(c.held(), Held { tiles: 0, bytes: 0, hits: 2, misses: 2 }, "everything idle goes");
    }

    #[test]
    fn a_loading_cache_keeps_its_idle_tiles_and_more_bytes_until_it_stops() {
        let n = 2 * LOADING_SCALE as i32;
        let c = TileCache::new(200);
        c.set_loading(true);
        for i in 0..n {
            c.insert((i, 0), Blob(100));
        }
        assert_eq!(c.held().tiles, n as usize, "{LOADING_SCALE} x 200 bytes hold every tile");
        let mut keys = c.keys();
        keys.sort();
        assert_eq!(keys, (0..n).map(|i| (i, 0)).collect::<Vec<_>>());
        c.set_loading(false);
        assert_eq!(c.held().bytes, 200, "back to its own budget: the tiles read longest ago go at once");
        assert!(c.get((n - 1, 0)).is_some() && c.get((n - 2, 0)).is_some(), "the newest stay");

        let c = TileCache::new(1 << 20);
        c.set_loading(true);
        c.insert((0, 0), Blob(10));
        c.set_clock(1000);
        assert_eq!(c.held().tiles, 1, "no tile is forgotten for being idle while loading");
        c.set_loading(false);
        assert_eq!(c.held().tiles, 0, "stopped, the idle rule holds again");
    }
}
