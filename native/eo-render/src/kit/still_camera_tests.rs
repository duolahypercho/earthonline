//! A drive across a city of tiles and then a still camera, over the runtime's own wanted,
//! eviction, refill and admission code (no GPU, no workers: a pack arrives as its size).

use super::*;

fn hash(a: u64, b: u64) -> u64 {
    let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 31)
}

const GRID: i32 = 24;
/// Frames after the stop by which the last request is made (some 45 packs, six arrivals a frame).
const BOUND: u64 = 600;
/// A pack put out for a better one may come back into a gap and be put out again, each time
/// for a pack that then stays: the most seen here is six reads.
const MOST: u32 = 8;

fn city(room: u32, shared: bool) -> KitRuntime {
    let mut tiles = vec![];
    let mut of_key = std::collections::HashMap::new();
    for z in 0..GRID {
        for x in 0..GRID {
            of_key.insert((x, z), tiles.len() as u32);
            let (x0, z0) = (x as f32 * KIT_TILE_M as f32, z as f32 * KIT_TILE_M as f32);
            tiles.push(KitTile { key: (x, z), buildings: vec![], group_first: 0, min: [x0, z0], max: [x0 + 128.0, z0 + 128.0] });
        }
    }
    let set = KitSet {
        tiles, tile_of_key: of_key.into_iter().collect(), building_group: vec![], group_base: 0, groups: vec![], base_y: vec![],
        palette_base: 0, palette: vec![], palette_index: Default::default(), palette_glass: vec![], buildings: 0, excluded: 0, streets: None,
    };
    let arena = KitArena { vertex_capacity: room, index_capacity: room, object_capacity: room, ..Default::default() };
    let mut rt = KitRuntime::start(Arc::new(set), std::sync::mpsc::channel().1, None, arena, KitRadii::default(), 1, Vec3::ZERO, false, Instant::now());
    if shared {
        rt.share_room();
    } else {
        rt.split_near(room / 4, room / 4, room / 4);
    }
    rt
}

/// The pack's size: mids from 1 to 40, near packs larger.
fn size(seed: u64, (tile, rung): (u32, u8)) -> [u32; 3] {
    let h = hash(seed, u64::from(tile) * 3 + u64::from(rung));
    let n = if rung == RUNG_NEAR { 40 + (h % 60) as u32 } else { 4 + (h % 90) as u32 * u32::from(h % 7 == 0) + (h % 17) as u32 };
    [n, n, 1 + n / 16]
}

/// One frame as `update` runs it. Returns the packs asked for.
fn frame(rt: &mut KitRuntime, seed: u64, frame: u64, cam: Vec3, cone: &crate::view_detail::ViewCone, inbox: &mut Vec<(u32, u8)>) -> Vec<(u32, u8)> {
    rt.updates += 1;
    let r = rt.radii;
    let pressure = rt.want(cam, Some(cone), r, r.mid_drop);
    let (gone, evictable) = rt.unwanted(SORT_KEYS);
    for k in gone {
        inbox.retain(|q| *q != k);
        match rt.slots.remove(&k) {
            Some(Slot::Resident(a) | Slot::Reserved(a)) => rt.free(a),
            _ => {}
        }
    }
    let split = rt.near_pool.is_some();
    let mut refill = std::mem::take(&mut rt.refill);
    if rt.updates.is_multiple_of(8) {
        refill[1] = true;
    }
    let mut asked = vec![];
    if (pressure[0] && refill[0]) || (pressure[1] && refill[1]) {
        let before: std::collections::HashSet<_> = rt.slots.iter().filter(|(_, s)| matches!(s, Slot::Reserved(_))).map(|(k, _)| *k).collect();
        rt.retry_deferred(cam, Some(cone), refill, evictable < EVICTIONS_PER_FRAME, |kit, _, a| kit.free(a));
        asked.extend(rt.slots.iter().filter(|(k, s)| matches!(s, Slot::Reserved(_)) && !before.contains(k)).map(|(k, _)| *k));
    }
    let mut wanted: Vec<_> = rt.wanted_scratch.iter().copied().filter(|k| !rt.slots.contains_key(k)).collect();
    wanted.sort_unstable();
    for k in wanted {
        rt.slots.insert(k, Slot::Requested);
        asked.push(k);
    }
    asked.sort_unstable();
    inbox.extend(asked.iter().copied());
    // a few arrive a frame, in an order of their own
    for n in 0..6 {
        if inbox.is_empty() {
            break;
        }
        let k = inbox.swap_remove(hash(seed ^ frame, n) as usize % inbox.len());
        let reserved = match rt.slots.get(&k) {
            Some(Slot::Requested) => None,
            Some(Slot::Reserved(a)) => Some(*a),
            _ => continue,
        };
        let s = size(seed, k);
        match rt.admit(k.1, s, reserved) {
            Some(a) => {
                rt.slots.insert(k, Slot::Resident(a));
            }
            None => {
                rt.slots.insert(k, Slot::Deferred(s));
                rt.refill[KitRuntime::pool_of(split, k.1)] = true;
            }
        }
    }
    asked
}

/// Drive across the city, stop, and count: the frame after the stop at which the last pack
/// was asked for, and the most times one pack was asked for at the still camera.
fn run(seed: u64, shared: bool) -> (u64, u32) {
    // less than the view wants, so packs wait and the pool is left broken up
    let mut rt = city(700 + (hash(seed, 1) % 500) as u32, shared);
    let point = |k: u64| {
        let at = |n: u64| 600.0 + (hash(seed, n) % 1900) as f32;
        Vec3::new(at(2 + k * 2), 2.0, at(3 + k * 2))
    };
    let stops: Vec<Vec3> = (0..4).map(point).collect();
    let yaw = (hash(seed, 99) % 628) as f32 / 100.0;
    let cone = |eye: Vec3, t: f64| crate::view_detail::ViewCone { eye, yaw, pitch: 0.0, left: 0.6, right: 0.6, up: 0.6, down: 0.6, half_h: 0.6, t, hold_s: 2.5, blind: false };
    let (mut inbox, mut f) = (vec![], 0);
    for w in stops.windows(2) {
        for i in 0..120 {
            let cam = w[0].lerp(w[1], i as f32 / 120.0);
            frame(&mut rt, seed, f, cam, &cone(cam, f as f64 / 60.0), &mut inbox);
            f += 1;
        }
    }
    let cam = stops[3];
    let mut times = std::collections::HashMap::new();
    let mut last = 0;
    for i in 0..1500u64 {
        for k in frame(&mut rt, seed, f, cam, &cone(cam, f as f64 / 60.0), &mut inbox) {
            *times.entry(k).or_insert(0u32) += 1;
            last = i;
        }
        f += 1;
    }
    (last, times.values().copied().max().unwrap_or(0))
}

/// However the pool was left by the drive, a still camera stops asking for packs.
#[test]
fn a_still_camera_stops_asking_after_a_drive() {
    for shared in [true, false] {
        let failed: Vec<_> = (0..40).filter_map(|seed| {
            let (last, most) = run(seed, shared);
            (last >= BOUND || most > MOST).then_some((seed, last, most))
        }).collect();
        assert!(failed.is_empty(), "shared room {shared}: (seed, last frame asked, most times one pack) {failed:?}");
    }
}
