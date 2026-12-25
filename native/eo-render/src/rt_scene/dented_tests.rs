//! The dented cars' traced copies, without a card: who has one, when it is used, when its room is.
use super::super::DYN_VERT_CAP;
use super::*;
use std::collections::HashSet;

const CAP: usize = 4096;

fn car(id: u32, key: u64) -> Listed {
    Listed { id: FIRST_ID + id, key, model: 7 }
}

struct Scene {
    pool: Pool,
    more: room::Room,
    built: HashSet<u32>,
    vert: u32,
    geo: u32,
    frame: u64,
    /// The last top level: its frame, and the copies it holds.
    top: (u64, HashSet<u32>),
    freed: Vec<u32>,
}

impl Scene {
    fn new(vert: u32) -> Self {
        Self { pool: Pool::default(), more: room::Room::default(), built: HashSet::new(), vert, geo: 900, frame: 100, top: (90, HashSet::new()), freed: Vec::new() }
    }

    /// A frame as `sync_dented` and the scene's encode make one: at most a copy admitted, the
    /// ones admitted before built (with `build`), and the top level published.
    fn frame(&mut self, wanted: &[Listed], build: bool) -> Option<Room> {
        self.frame += 1;
        let turn = self.pool.turn(wanted, self.frame, self.top.0, |id| self.built.contains(&id));
        for id in &turn.freed {
            assert!(!self.top.1.contains(id), "a copy's room was freed with the top level still holding it");
            self.built.remove(id);
        }
        self.freed.extend(turn.freed);
        let mut room = None;
        for c in turn.next {
            room = self.pool.admit(c, 9000, 2, 20_000, Cursors { vert: &mut self.vert, more: &mut self.more, geo: &mut self.geo, geo_cap: CAP });
            if room.is_some() {
                break;
            }
        }
        if build {
            self.built.extend(self.pool.copies.iter().map(|c| c.car.id));
        }
        let shown = wanted.iter().map(|w| self.pool.model(w.id, |id| self.built.contains(&id))).collect();
        self.top = (self.frame, shown);
        room
    }

    fn shown(&self, w: Listed) -> u32 {
        self.pool.model(w.id, |id| self.built.contains(&id))
    }
}

#[test]
fn without_a_dented_car_nothing_changes() {
    let mut s = Scene::new(5000);
    for _ in 0..10 {
        assert_eq!(s.pool.turn(&[], s.frame, s.top.0, |_| true), Turn::default());
        assert!(s.frame(&[], true).is_none());
    }
    assert!(s.pool.is_empty() && s.freed.is_empty());
    assert_eq!((s.vert, s.geo), (5000, 900), "the pool's cursors stay: every other model's place in the buffer does");
    for model in [0, 7, 4000, FIRST_ID - 1] {
        assert_eq!(s.pool.model(model, |_| panic!("an ordinary car asks for nothing")), model);
    }
}

#[test]
fn a_car_keeps_the_copy_it_had_until_the_new_one_is_built() {
    let mut s = Scene::new(0);
    let (first, second, third) = (car(1, 40), car(2, 40), car(3, 40));
    let a = s.frame(&[first], false).expect("room for the first copy");
    assert_eq!(s.shown(first), 7, "not built: the whole one");
    assert!(s.frame(&[first], true).is_none(), "one copy for one dent");
    assert_eq!(s.shown(first), first.id);
    // struck again: a second room, the first copy until the second is built
    let b = s.frame(&[second], false).expect("room beside the first");
    assert_ne!(a.vert, b.vert);
    assert_eq!(s.shown(second), first.id);
    // and again before that: it waits, so a long crash asks for one build at a time
    assert!(s.frame(&[third], false).is_none());
    assert_eq!(s.shown(third), first.id);
    s.frame(&[third], true);
    assert_eq!(s.shown(third), second.id, "the newest one that is built");
    assert!(s.frame(&[third], false).is_some());
    s.frame(&[third], true);
    assert_eq!(s.shown(third), third.id);
    for _ in 0..8 {
        s.frame(&[third], true);
    }
    assert_eq!(s.freed, [first.id, second.id]);
    assert_eq!(s.pool.copies(), 1);
}

#[test]
fn a_room_is_used_again_only_after_the_frames_in_flight() {
    let mut s = Scene::new(0);
    let one = car(1, 40);
    let room = s.frame(&[one], true).unwrap();
    s.frame(&[one], true);
    // repaired: the whole car at once, the room later
    let left = s.frame + 1;
    let turn = s.pool.turn(&[], left, s.top.0, |_| true);
    assert!(turn.changed && turn.freed.is_empty());
    // no top level since: it still holds the copy, however long that takes
    for f in 1..50 {
        assert!(s.pool.turn(&[], left + f, s.top.0, |_| true).freed.is_empty());
    }
    let out = left + 50;
    for f in 0..HOLD_FRAMES {
        assert!(s.pool.turn(&[], out + f, out, |_| true).freed.is_empty(), "{f} frames after the top level without it");
    }
    assert_eq!(s.pool.turn(&[], out + HOLD_FRAMES, out, |_| true).freed, [one.id]);
    assert!(s.pool.is_empty());
    // the next car takes the same room, and the pool's cursors stay
    let cursors = (s.vert, s.geo);
    let again = s.pool.admit(car(2, 41), 12_000, 2, 20_000, Cursors { vert: &mut s.vert, more: &mut s.more, geo: &mut s.geo, geo_cap: CAP }).unwrap();
    assert_eq!((again.vert, again.geo), (room.vert, room.geo));
    assert_eq!((s.vert, s.geo), cursors);
}

#[test]
fn a_full_pool_keeps_the_whole_copies() {
    // 25 000 vertices left: one room of the largest car's 20 000, then too few for a car
    let mut s = Scene::new(DYN_VERT_CAP as u32 - 25_000);
    let wanted = [car(1, 40), car(2, 41)];
    assert!(s.frame(&wanted, true).is_some());
    for _ in 0..5 {
        assert!(s.frame(&wanted, true).is_none());
    }
    assert_eq!((s.shown(wanted[0]), s.shown(wanted[1])), (wanted[0].id, 7));
    assert!(s.vert as usize <= DYN_VERT_CAP);
    assert_eq!(s.pool.served(), [2, 1], "the status says that one has none");
    // no geometry entry left, too many parts, none at all
    let full = |pool: &mut Pool, geo_cap, parts| pool.admit(car(9, 9), 100, parts, 100, Cursors { vert: &mut 0, more: &mut room::Room::default(), geo: &mut 4095, geo_cap });
    let mut empty = Pool::default();
    assert!(full(&mut empty, CAP, 2).is_none() && full(&mut empty, 9000, 3).is_none() && full(&mut empty, 9000, 0).is_none());
    assert!(empty.is_empty());
    // one that has no vertices after all gives its room back at once
    let mut more = room::Room::default();
    let at = Cursors { vert: &mut 0, more: &mut more, geo: &mut 0, geo_cap: CAP };
    empty.admit(car(3, 9), 100, 2, 100, at).unwrap();
    empty.refuse(FIRST_ID + 3);
    assert!(empty.is_empty() && !empty.rooms[0].used);
}

#[test]
fn a_full_pool_gives_the_copies_the_second_stretch() {
    // as the game's status had it in San Francisco on 24 December: 1 489 885 vertices, 179 165 past the pool
    let full = DYN_VERT_CAP as u32;
    let wanted = [car(1, 40), car(2, 41)];
    let mut before = Scene::new(full);
    assert!(before.frame(&wanted, true).is_none(), "without the stretch the cars are traced whole, as they were");
    assert_eq!((before.vert, before.geo, before.pool.served()), (full, 900, [2, 0]));
    let (stretch, _) = room::Stretch::after(20_000_001);
    let mut s = Scene { more: room::Room::new(true, Some(stretch)), ..Scene::new(full) };
    s.more.more_verts = 179_165;
    let rooms: Vec<Room> = (0..2).map(|_| s.frame(&wanted, true).expect("room in the second stretch")).collect();
    assert_eq!(rooms[0].vert, stretch.v_rel + 179_165, "past the models that are there");
    assert_eq!(rooms[1].vert, rooms[0].vert + rooms[0].cap);
    assert_eq!((s.vert, s.more.more_verts), (full, 179_165 + 40_000));
    s.frame(&wanted, true);
    assert_eq!((s.shown(wanted[0]), s.shown(wanted[1]), s.pool.served()), (wanted[0].id, wanted[1].id, [2, 2]));
    // its bytes: a whole number of vertices from the buffer's start, where the shaders read `v_rel`
    let (vert_at, _) = offsets(rooms[0]);
    assert_eq!(vert_at, (super::super::DYN_VERT_BASE_W as u64 + (u64::from(stretch.v_rel) + 179_165) * 5) * 4);
    assert_eq!(vert_at / 4 % 5, 0);
    // full there too: whole, and nothing taken
    let mut none = Scene { more: room::Room::new(true, Some(stretch)), ..Scene::new(full) };
    none.more.more_verts = room::MORE_VERTS - 8999;
    assert!(none.frame(&wanted, true).is_none());
    assert_eq!((none.vert, none.geo, none.more.more_verts), (full, 900, room::MORE_VERTS - 8999));
}

#[test]
fn any_order_of_crashes_and_repairs_stays_within_the_rooms() {
    // a fixed sequence of cars that come, are struck again, go, and are built late
    let (mut s, mut seed) = (Scene::new(0), 11u32);
    let mut next = |n: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % n
    };
    let (mut cars, mut made): (Vec<Listed>, u32) = (Vec::new(), 0);
    for _ in 0..4000 {
        match next(12) {
            0 if cars.len() < 7 => { made += 1; cars.push(car(made, u64::from(made))); }
            1 if !cars.is_empty() => { cars.remove(next(cars.len() as u32) as usize); }
            2 if !cars.is_empty() => { made += 1; let i = next(cars.len() as u32) as usize; cars[i].id = FIRST_ID + made; }
            _ => {}
        }
        s.frame(&cars, next(3) == 0);
        let mut rooms: Vec<usize> = s.pool.copies.iter().map(|c| c.room).collect();
        rooms.sort_unstable();
        rooms.dedup();
        assert_eq!(rooms.len(), s.pool.copies.len(), "two copies in one room");
        assert!(s.pool.rooms.len() <= ROOMS && s.pool.rooms.iter().filter(|r| r.used).count() == rooms.len());
        for w in cars.iter().take(MAX_CARS) {
            let id = s.shown(*w);
            assert!(id == 7 || s.pool.copies.iter().any(|c| c.car.id == id && c.car.key == w.key), "a car traced with another's copy");
        }
    }
    assert!(s.freed.len() > 100);
    assert!(s.vert <= ROOMS as u32 * 20_000);
}

#[test]
fn a_copy_shares_its_models_indices() {
    let idx = DYN_IDX_BASE_W as u32;
    let whole = DynModelEntry { geo_base: 12, parts: vec![(DYN_VERT_FIRST + 300, 9000, idx + 50, 600, 1), (DYN_VERT_FIRST + 300, 9000, idx + 650, 90, 2)], triangles: 230, radius: 2.5, blas: None };
    let room = Room { vert: 70_000, cap: 20_000, geo: 1002, used: true };
    let (copy, words) = entry(&whole, room);
    assert_eq!(copy.geo_base, 1002);
    assert_eq!(copy.parts, [(DYN_VERT_FIRST + 70_000, 9000, idx + 50, 600, 1), (DYN_VERT_FIRST + 70_000, 9000, idx + 650, 90, 2)]);
    assert_eq!((copy.triangles, copy.radius), (230, 2.5));
    assert_eq!(words, [[70_000, 50, 1, 0], [70_000, 650, 2, 0]]);
    // the rows the shader reads: a vertex is five words from the pool's vertices, a geometry four
    assert_eq!(offsets(room), ((super::super::DYN_VERT_BASE_W as u64 + 350_000) * 4, (super::super::DYN_GEO_BASE_W as u64 + 4008) * 4));
}
