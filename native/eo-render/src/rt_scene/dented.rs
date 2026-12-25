//! (`--dented-car-rays`) The traced copies of the dented cars (agents_dents_rays.rs says why).
//!
//! A copy is an entry of the dynamic pool like a vehicle model's: its own vertices, its model's
//! index range, and a bottom level the ordinary budget builds with the ordinary flags, once.
//! Until that is built the car keeps the copy it had: the one from before its last crash, or
//! its model's whole one. A copy that is no longer wanted leaves the next top level, and its
//! vertices' room is used again only `HOLD_FRAMES` later.
//!
//! This file decides and touches no buffer: rt_scene.rs `sync_dented` writes what it says.

use super::{DYN_GEO_WORDS, DYN_IDX_BASE_W, DYN_VERT_FIRST, DynModelEntry, room};
use crate::agents_dents_rays::{FIRST_ID, Listed, MAX_CARS};

/// Rooms for their vertices: a car struck again has its new copy beside the old one.
const ROOMS: usize = MAX_CARS + 2;
/// A traced car has at most an opaque and a glass part.
const PARTS: u32 = 2;
/// Frames a room rests after the first top level without its copy (more than the frames in flight).
const HOLD_FRAMES: u64 = 3;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stay {
    Wanted,
    /// Not wanted since this frame; still in the top level.
    Left(u64),
    /// Out of the top level since this frame.
    Out(u64),
}

#[derive(Debug)]
struct Copy {
    car: Listed,
    room: usize,
    stay: Stay,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Room {
    vert: u32,
    cap: u32,
    geo: u32,
    used: bool,
}

/// The dynamic pool's cursors, its second stretch, and the geometry entries it may take.
pub(super) struct Cursors<'a> {
    pub vert: &'a mut u32,
    pub more: &'a mut room::Room,
    pub geo: &'a mut u32,
    pub geo_cap: usize,
}

/// What `Pool::turn` found.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Turn {
    /// Copies whose rooms are free: their pool entries go.
    pub freed: Vec<u32>,
    /// The copies to make, nearest car first (one a frame).
    pub next: Vec<Listed>,
    /// A copy left: the top level has to be built again.
    pub changed: bool,
}

#[derive(Debug, Default)]
pub(super) struct Pool {
    wanted: Vec<Listed>,
    copies: Vec<Copy>,
    rooms: Vec<Room>,
}

impl Pool {
    /// No copy, and none on its way out.
    pub fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.wanted.is_empty()
    }

    pub fn copies(&self) -> usize {
        self.copies.len()
    }

    /// The dented cars that want a copy, and those of them that have one or have it on its way:
    /// fewer is a car the pool had no room for, traced whole.
    pub fn served(&self) -> [usize; 2] {
        let has = |w: &&Listed| self.copies.iter().any(|c| c.car.key == w.key && c.car.model == w.model);
        [self.wanted.len(), self.wanted.iter().filter(has).count()]
    }

    /// One frame's turn: `wanted` the dented cars, `last_top` the frame of the last top level
    /// published, `built` whether a copy's bottom level is.
    pub fn turn(&mut self, wanted: &[Listed], frame: u64, last_top: u64, built: impl Fn(u32) -> bool) -> Turn {
        self.wanted = wanted[..wanted.len().min(MAX_CARS)].to_vec();
        let mut out = Turn::default();
        // the copy each car is traced with: its own when built, else the last one that is
        let shown: Vec<u32> = self.wanted.iter().filter_map(|w| self.shown(w, &built)).collect();
        for c in &mut self.copies {
            let pending = !built(c.car.id) && self.wanted.iter().any(|w| w.key == c.car.key && w.model == c.car.model);
            if c.stay == Stay::Wanted && !pending && !shown.contains(&c.car.id) {
                c.stay = Stay::Left(frame);
                out.changed = true;
            }
            if let Stay::Left(at) = c.stay && last_top > at {
                c.stay = Stay::Out(last_top);
            }
        }
        self.copies.retain(|c| {
            let rested = matches!(c.stay, Stay::Out(at) if frame >= at + HOLD_FRAMES);
            if rested {
                self.rooms[c.room].used = false;
                out.freed.push(c.car.id);
            }
            !rested
        });
        let made = |w: &Listed| self.copies.iter().any(|c| c.car.id == w.id || (c.stay == Stay::Wanted && c.car.key == w.key && !built(c.car.id)));
        out.next = self.wanted.iter().copied().filter(|w| !made(w)).collect();
        out
    }

    /// The newest built copy `w`'s car can be traced with.
    fn shown(&self, w: &Listed, built: &impl Fn(u32) -> bool) -> Option<u32> {
        let mut own = self.copies.iter().rev().filter(|c| c.stay == Stay::Wanted && c.car.key == w.key && c.car.model == w.model && built(c.car.id));
        own.clone().find(|c| c.car.id == w.id).or_else(|| own.next()).map(|c| c.car.id)
    }

    /// The model a traced vehicle is placed with: itself, or for a dented car its copy when
    /// `ready`, the copy it had, or its whole model.
    pub fn model(&self, id: u32, ready: impl Fn(u32) -> bool) -> u32 {
        if id < FIRST_ID {
            return id;
        }
        let Some(w) = self.wanted.iter().find(|w| w.id == id) else { return id };
        self.shown(w, &ready).unwrap_or(w.model)
    }

    /// A room for `car`'s `verts` vertices in `parts` parts (`largest`: any dented car's, so that
    /// a room fits the next car too), or None: then the car keeps its whole copy.
    pub fn admit(&mut self, car: Listed, verts: u32, parts: usize, largest: u32, at: Cursors<'_>) -> Option<Room> {
        if verts == 0 || parts == 0 || parts > PARTS as usize {
            return None;
        }
        let free = (0..self.rooms.len()).filter(|&i| !self.rooms[i].used && self.rooms[i].cap >= verts).min_by_key(|&i| self.rooms[i].cap);
        let room = match free {
            Some(i) => i,
            None => {
                if self.rooms.len() >= ROOMS || (*at.geo + PARTS) as usize > at.geo_cap {
                    return None;
                }
                let (vert, cap) = at.more.vertices(at.vert, verts, largest)?;
                self.rooms.push(Room { vert, cap, geo: *at.geo, used: false });
                *at.geo += PARTS;
                self.rooms.len() - 1
            }
        };
        self.rooms[room].used = true;
        self.copies.push(Copy { car, room, stay: Stay::Wanted });
        Some(self.rooms[room])
    }

    /// The copy `id`, admitted this frame, has no vertices after all: nothing was written.
    pub fn refuse(&mut self, id: u32) {
        self.copies.retain(|c| {
            if c.car.id == id {
                self.rooms[c.room].used = false;
            }
            c.car.id != id
        });
    }
}

/// The pool entry of a copy in `room` of the model `whole`, and its geometry words.
pub(super) fn entry(whole: &DynModelEntry, room: Room) -> (DynModelEntry, Vec<[u32; DYN_GEO_WORDS]>) {
    let first = DYN_VERT_FIRST + room.vert;
    let parts: Vec<_> = whole.parts.iter().map(|&(_, verts, index, count, flags)| (first, verts, index, count, flags)).collect();
    let words = parts.iter().map(|p| [room.vert, p.2 - DYN_IDX_BASE_W as u32, p.4, 0]).collect();
    (DynModelEntry { geo_base: room.geo, parts, triangles: whole.triangles, radius: whole.radius, blas: None }, words)
}

/// Where a room's vertices and geometry words begin in the dynamic buffer, bytes.
pub(super) fn offsets(room: Room) -> (u64, u64) {
    let vert = (super::DYN_VERT_BASE_W as u64 + u64::from(room.vert) * 5) * 4;
    (vert, (super::DYN_GEO_BASE_W as u64 + u64::from(room.geo) * DYN_GEO_WORDS as u64) * 4)
}

#[cfg(test)]
#[path = "dented_tests.rs"]
mod tests;
