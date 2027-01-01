//! `--shadow-draw-bounds` (off by default): the sun and far-shadow lists drawn no
//! further than their culls can fill them, and the static sun pages kept across
//! texture uploads (`Renderer::note_streamed_texture_bytes`). The processor's copy
//! of the table and of the prop models is made only when the launch names the
//! switch, so the lab toggle `shadow_draw_bounds` can turn the caps off and on
//! in such a launch and does nothing without it. `shadow_texture_keep` needs no
//! copy and works either way. Both toggles default to the switch.
//!
//! The bound is how many commands a cull can append, from that copy.
//!
//! Metal has no count-driven multi-draw, so a compacted list is drawn to a bound
//! read back from earlier frames (counted.rs), which after a camera cut is far
//! over the list's count. Every list here is compacted: its commands lie in slots
//! `0..count`. So drawing `min(bound, P)` commands, `P >= count`, draws the same
//! commands in the same order as drawing `bound`. `P` counts the objects that the
//! cull (`look_shadow_cull.wgsl`, `virtual_shadow_cull.wgsl`, `far_shadow_cull.wgsl`)
//! could emit: its caster rules, its volume test with a margin, and of an LOD
//! group's levels the one with the most objects (a group shows one level).
//!
//! The copy is at or ahead of the GPU's table. A block of [`BLOCK`] slots that was
//! written in the last [`VOLATILE_FRAMES`] frames, or has a staged copy not yet
//! submitted, counts every slot. Assumed: nothing writes the object table between
//! a frame's encode and its submit.
//!
//! [`PropCasters`] bounds the street props' cascade lists: a command per mesh that
//! some instance draws, so at most the meshes of the models ever written into the
//! instance arena.

use crate::scene::{BLEND_BIT, GpuObject, NO_GROUP};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub mod keep; // (`--keep-sun-pages`)

/// Column-major view-projection, as a WGSL `mat4x4f`.
pub type Mat = [[f32; 4]; 4];

/// Whether this launch keeps the copy of the tables.
pub fn copies() -> bool {
    asked() || keep::asked()
}

pub const BLOCK: usize = 64;
pub const VOLATILE_FRAMES: u32 = 8;
/// A count over the city costs about 0.1 ms of processor time (the test
/// `the_cost_of_a_bound_over_the_city`), what some 2,000 empty slots cost: a list
/// already bounded this low is not counted (lab `shadow_draw_bounds_min`).
const MIN_CAP: u32 = 2048;
/// A virtual page's list has 512 slots: cascade 0 is counted for the pages only
/// when this many redraw.
const MIN_PAGES: u32 = 4;

fn min_cap() -> u32 {
    crate::lab::toggle_u32("shadow_draw_bounds_min", MIN_CAP)
}

pub const SWITCHES: [&str; 2] = ["--shadow-draw-bounds", "--no-shadow-draw-bounds"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| if accepts(arg.as_ref()) { arg.as_ref() == SWITCHES[0] } else { on })
}

static ASKED: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ASKED.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

/// Whether the launch named the switch: then the copies are made and kept.
pub fn asked() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests (before the renderer is made).
pub fn set_asked(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Whether the caps apply where a copy exists (lab toggle `shadow_draw_bounds`).
pub fn on() -> bool {
    crate::lab::toggle_bool("shadow_draw_bounds", asked())
}

#[derive(Clone, Copy)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };
    fn add(&mut self, o: &GpuObject) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(o.min[k]);
            self.max[k] = self.max[k].max(o.max[k]);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Meets {
    No,
    Part,
    All,
}

/// The culls' positive-vertex plane test, with slack for the GPU's rounding.
fn planes_meet(min: [f32; 3], max: [f32; 3], planes: &[[f32; 4]]) -> Meets {
    let mut all = true;
    for p in planes {
        let (mut far, mut near, mut size) = (p[3], p[3], p[3].abs());
        for k in 0..3 {
            let (a, b) = (p[k] * min[k], p[k] * max[k]);
            far += a.max(b);
            near += a.min(b);
            size += a.abs().max(b.abs());
        }
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let slack = 0.01 * len + 1e-6 * size;
        // non-finite: keep
        if far < -slack && far.is_finite() && slack.is_finite() {
            return Meets::No;
        }
        all &= near >= 0.0;
    }
    if all { Meets::All } else { Meets::Part }
}

/// `bin_pages`' page XY test, with slack.
fn page_meets(min: [f32; 3], max: [f32; 3], vp: &Mat) -> Meets {
    let c: [f32; 3] = std::array::from_fn(|k| (min[k] + max[k]) * 0.5);
    let e: [f32; 3] = std::array::from_fn(|k| (max[k] - min[k]) * 0.5);
    for a in 0..2 {
        let p = vp[0][a] * c[0] + vp[1][a] * c[1] + vp[2][a] * c[2] + vp[3][a];
        let r = vp[0][a].abs() * e[0] + vp[1][a].abs() * e[1] + vp[2][a].abs() * e[2];
        let size = (vp[0][a] * c[0]).abs() + (vp[1][a] * c[1]).abs() + (vp[2][a] * c[2]).abs() + vp[3][a].abs() + r + 1.0;
        let slack = 1e-3 + 4e-6 * size;
        if p.abs() > 1.0 + r + slack && p.is_finite() && slack.is_finite() {
            return Meets::No;
        }
    }
    Meets::Part
}

/// How the sun cull can emit an object: the cascades (bits), and for an LOD
/// group's object its group, role family and level.
struct SunClass {
    cascades: u8,
    group: Option<(u32, u8, usize)>,
}

/// `look_shadow_cull.wgsl`'s caster rules.
fn sun_class(o: &GpuObject) -> Option<SunClass> {
    let kind = o.kind & 255;
    let role = o.lod_role;
    // The same bounds also cover frames without virtual pages. A terrain
    // tile emits at most one command, whichever grid the camera selects.
    if kind == 1 && o.kind & BLEND_BIT == 0 && matches!(role, 0 | 3) {
        return (o.index_count > 0 || (role == 3 && o.far_index_count > 0))
            .then_some(SunClass { cascades: 0b111, group: None });
    }
    let drawn = o.index_count > 0 || (role == 12 && o.far_index_count > 0);
    if o.kind & BLEND_BIT != 0 || matches!(kind, 1 | 2 | 3 | 6 | 7 | 11) || !drawn {
        return None;
    }
    let grouped = |family, level: u32| Some((o.lod_group, family, level as usize));
    let (cascades, group) = match role {
        1 | 2 => (if role == 2 { 0b111 } else { 0b011 }, grouped(1, role - 1)),
        3 | 13 | 14 => return None,
        4..=6 => (match role { 4 => 0b001, 5 => 0b011, _ => 0b111 }, grouped(2, role - 4)),
        7..=9 => (0b111, grouped(3, role - 7)),
        10 | 11 if kind == 9 && role == 10 => (if o.far_first_index == 2 { 0b110 } else { 0b111 }, None),
        10 | 11 => return None,
        15 if o.far_index_count != 0 => (0b001, None),
        15 => return None,
        _ if kind == 10 || kind == 13 => return None,
        _ => (0b111, None),
    };
    Some(SunClass { cascades, group })
}

/// Whether `far_shadow_cull.wgsl` can emit an object; `Some(true)`: unless the
/// far layer holds its group's building.
fn far_class(o: &GpuObject) -> Option<bool> {
    let kind = o.kind & 255;
    if o.kind & BLEND_BIT != 0 {
        return None;
    }
    let drawn = o.index_count > 0;
    match o.lod_role {
        3 => (drawn || o.far_index_count > 0).then_some(false),
        2 | 6 => drawn.then_some(true),
        12 => (o.far_index_count > 0 && kind == 4).then_some(false),
        9 => (drawn && kind == 12).then_some(false),
        0 => (drawn && matches!(kind, 0 | 1 | 4 | 5 | 9)).then_some(false),
        11 => drawn.then_some(false),
        _ => None,
    }
}

/// Sun casters of one cascade among some objects of a block: of each LOD group
/// only the fullest level.
struct Tally {
    bit: u8,
    loose: u32,
    groups: [((u32, u8), [u32; 3]); BLOCK],
    n: usize,
}

impl Tally {
    fn new(cascade: usize) -> Self {
        Self { bit: 1 << cascade, loose: 0, groups: [((0, 0), [0; 3]); BLOCK], n: 0 }
    }
    fn add(&mut self, o: &GpuObject) {
        let Some(c) = sun_class(o).filter(|c| c.cascades & self.bit != 0) else { return };
        match c.group {
            Some((group, family, level)) if group != NO_GROUP => {
                let key = (group, family);
                let at = self.groups[..self.n].iter().position(|g| g.0 == key).unwrap_or_else(|| {
                    self.groups[self.n] = (key, [0; 3]);
                    self.n += 1;
                    self.n - 1
                });
                self.groups[at].1[level] += 1;
            }
            _ => self.loose += 1,
        }
    }
    fn total(&self) -> u32 {
        self.loose + self.groups[..self.n].iter().map(|g| g.1.into_iter().max().unwrap_or(0)).sum::<u32>()
    }
}

#[derive(Clone)]
struct Block {
    dirty: bool,
    /// the frame the block was last written in.
    written: u32,
    /// staged copies not yet submitted.
    pending: u32,
    sun_box: Aabb,
    sun: [u32; 3],
    far_box: Aabb,
    /// far casters that no far cell can take over.
    far_fixed: u32,
    /// (group, objects) the far layer may hold.
    far_held: Vec<(u32, u32)>,
    /// a caster with non-finite bounds: the block is counted whole.
    odd: bool,
}

/// The processor's copy of the object table and its per-block counts.
pub struct ShadowBounds {
    objects: Vec<GpuObject>,
    blocks: Vec<Block>,
    frame: u32,
    hlod_map: Vec<u32>,
    hlod_flags: Vec<u32>,
    /// per far cell the frame it last became resident.
    held_from: Vec<u32>,
    /// command slots left out since start.
    pub saved: u64,
    /// the bytes of the object table's staged copies not yet submitted, oldest first.
    in_flight: Vec<(u64, Vec<u8>)>,
    keep: keep::Keep,
}

impl ShadowBounds {
    pub fn new(objects: &[GpuObject]) -> Self {
        let block = Block { dirty: true, written: 0, pending: 0, sun_box: Aabb::EMPTY, sun: [0; 3], far_box: Aabb::EMPTY, far_fixed: 0, far_held: Vec::new(), odd: false };
        Self { objects: objects.to_vec(), blocks: vec![block; objects.len().div_ceil(BLOCK)], frame: VOLATILE_FRAMES + 1, hlod_map: vec![], hlod_flags: vec![], held_from: vec![], saved: 0, in_flight: Vec::new(), keep: Default::default() }
    }

    pub fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    fn blocks_of(&self, offset: u64, len: usize) -> std::ops::Range<usize> {
        let os = std::mem::size_of::<GpuObject>();
        let bytes = self.objects.len() * os;
        let start = (offset as usize).min(bytes);
        let end = (offset as usize).saturating_add(len).min(bytes);
        if start >= end { 0..0 } else { start / os / BLOCK..(end - 1) / os / BLOCK + 1 }
    }

    /// Apply a write of `data` at byte `offset` of the object table.
    pub fn write(&mut self, offset: u64, data: &[u8]) {
        let blocks = self.blocks_of(offset, data.len());
        if blocks.is_empty() {
            return;
        }
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.objects);
        let start = offset as usize;
        let end = start.saturating_add(data.len()).min(bytes.len());
        bytes[start..end].copy_from_slice(&data[..end - start]);
        for b in blocks {
            self.blocks[b].dirty = true;
            self.blocks[b].written = self.frame;
        }
        self.keep.serial += 1;
    }

    /// A staged copy of `data` was recorded; its submit comes later. The copy
    /// takes the bytes now and again when they land: a direct write in between
    /// reaches the card first, so the staged bytes are what stays there.
    pub fn staged(&mut self, offset: u64, data: &[u8]) {
        self.write(offset, data);
        for b in self.blocks_of(offset, data.len()) {
            self.blocks[b].pending += 1;
        }
        self.in_flight.push((offset, data.to_vec()));
    }

    /// That copy was submitted, or dropped (`void`).
    pub fn landed(&mut self, offset: u64, len: usize, void: bool) {
        if let Some(at) = self.in_flight.iter().position(|(o, d)| *o == offset && d.len() == len) {
            let (_, data) = self.in_flight.remove(at);
            if !void {
                self.write(offset, &data);
            }
        }
        for b in self.blocks_of(offset, len) {
            self.blocks[b].pending = self.blocks[b].pending.saturating_sub(1);
            self.blocks[b].written = self.frame;
        }
        self.keep.serial += 1;
    }

    pub fn set_hlod_map(&mut self, map: &[u32]) {
        if self.hlod_map != map {
            self.hlod_map = map.to_vec();
            self.keep.serial += 1;
            self.held_from.iter_mut().for_each(|f| *f = self.frame);
        }
    }

    pub fn set_hlod_flags(&mut self, flags: &[u32]) {
        self.held_from.resize(flags.len(), self.frame);
        for (i, &f) in flags.iter().enumerate() {
            if f & 3 != 0 && self.hlod_flags.get(i).is_none_or(|old| old & 3 == 0) {
                self.held_from[i] = self.frame;
            }
        }
        self.hlod_flags = flags.to_vec();
        self.keep.serial += 1;
    }

    /// The far layer has held group `g`'s building long enough for the GPU to know.
    fn held(&self, g: u32) -> bool {
        let Some(&cell) = self.hlod_map.get(g as usize) else { return false };
        let c = cell as usize;
        self.hlod_flags.get(c).is_some_and(|f| f & 3 != 0) && self.frame.wrapping_sub(self.held_from[c]) >= VOLATILE_FRAMES
    }

    fn slots(&self, b: usize) -> &[GpuObject] {
        &self.objects[b * BLOCK..((b + 1) * BLOCK).min(self.objects.len())]
    }

    fn rebuild(&mut self, b: usize) {
        let (mut sun_box, mut far_box, mut far_fixed, mut odd) = (Aabb::EMPTY, Aabb::EMPTY, 0, false);
        let mut far_held: Vec<(u32, u32)> = Vec::new();
        let mut tallies = [Tally::new(0), Tally::new(1), Tally::new(2)];
        for o in self.slots(b) {
            let sun = sun_class(o).is_some();
            let far = far_class(o);
            if sun {
                sun_box.add(o);
                tallies.iter_mut().for_each(|t| t.add(o));
            }
            if let Some(may_hold) = far {
                far_box.add(o);
                if !may_hold {
                    far_fixed += 1;
                } else if let Some(g) = far_held.iter_mut().find(|g| g.0 == o.lod_group) {
                    g.1 += 1;
                } else {
                    far_held.push((o.lod_group, 1));
                }
            }
            odd |= (sun || far.is_some()) && o.min.iter().chain(&o.max).any(|v| !v.is_finite());
        }
        let k = &mut self.blocks[b];
        (k.sun_box, k.sun, k.far_box, k.far_fixed, k.far_held, k.odd, k.dirty) = (sun_box, tallies.map(|t| t.total()), far_box, far_fixed, far_held, odd, false);
    }

    /// Sum `count` over the blocks, a volatile one counted whole.
    fn sum(&mut self, count: impl Fn(&Self, &Block, &[GpuObject]) -> u32) -> u32 {
        let mut total = 0;
        for b in 0..self.blocks.len() {
            if self.blocks[b].dirty {
                self.rebuild(b);
            }
            let k = &self.blocks[b];
            total += if k.pending > 0 || k.odd || self.frame.wrapping_sub(k.written) < VOLATILE_FRAMES { self.slots(b).len() as u32 } else { count(self, k, self.slots(b)) };
        }
        total
    }

    /// The most commands cascade `c`'s list can hold under `planes` (its six).
    pub fn cascade(&mut self, c: usize, planes: &[[f32; 4]]) -> u32 {
        self.sum(|_, k, slots| {
            if k.sun[c] == 0 {
                return 0;
            }
            match planes_meet(k.sun_box.min, k.sun_box.max, planes) {
                Meets::No => 0,
                Meets::All => k.sun[c],
                Meets::Part => {
                    let mut t = Tally::new(c);
                    slots.iter().filter(|o| planes_meet(o.min, o.max, planes) != Meets::No).for_each(|o| t.add(o));
                    t.total()
                }
            }
        })
    }

    /// The most object commands a far-shadow tile's list can hold.
    pub fn far(&mut self, planes: &[[f32; 4]]) -> u32 {
        self.sum(|s, k, slots| {
            if k.far_fixed == 0 && k.far_held.is_empty() {
                return 0;
            }
            match planes_meet(k.far_box.min, k.far_box.max, planes) {
                Meets::No => 0,
                Meets::All => k.far_fixed + k.far_held.iter().filter(|g| !s.held(g.0)).map(|g| g.1).sum::<u32>(),
                Meets::Part => slots.iter().filter(|o| far_class(o).is_some_and(|may_hold| !(may_hold && s.held(o.lod_group))) && planes_meet(o.min, o.max, planes) != Meets::No).count() as u32,
            }
        })
    }
}

/// The meshes a street-prop cascade list can name (module doc).
pub struct PropCasters {
    /// per model: meshes and cast words of `GpuPropModel`.
    models: Vec<([u32; 4], [u32; 4])>,
    /// per mesh whether it has an opaque and a cut part (all true where records are rewritten).
    parts: Vec<[bool; 2]>,
    seen: Vec<bool>,
    /// a write split a model word: every model may be present.
    any: bool,
    caps: Option<[[u32; 2]; 3]>,
    /// command slots the caps have left out since start.
    pub saved: u64,
}

const INSTANCE_BYTES: u64 = 48;
const MODEL_AT: u64 = 28;

impl PropCasters {
    /// `models`: (meshes, cast); `parts`: per mesh (count > 0, cut_count > 0).
    pub fn new(models: impl IntoIterator<Item = ([u32; 4], [u32; 4])>, parts: Vec<[bool; 2]>) -> Self {
        let models: Vec<_> = models.into_iter().collect();
        Self { seen: vec![false; models.len()], models, parts, any: false, caps: None, saved: 0 }
    }

    /// A write (or a staged copy) of `data` at byte `offset` of the instance arena.
    pub fn write(&mut self, offset: u64, data: &[u8]) {
        let end = offset + data.len() as u64;
        let mut slot = offset / INSTANCE_BYTES;
        while slot * INSTANCE_BYTES + MODEL_AT < end {
            let at = slot * INSTANCE_BYTES + MODEL_AT;
            slot += 1;
            if at + 4 <= offset {
                continue;
            }
            if at < offset || at + 4 > end {
                self.any = true;
                self.caps = None;
                continue;
            }
            let i = (at - offset) as usize;
            let m = u32::from_le_bytes(data[i..i + 4].try_into().expect("four bytes")) as usize;
            if let Some(s) = self.seen.get_mut(m).filter(|s| !**s) {
                *s = true;
                self.caps = None;
            }
        }
    }

    /// Per cascade (opaque, cut) the most commands `props_cull.wgsl` can emit.
    pub fn caps(&mut self) -> [[u32; 2]; 3] {
        if let Some(c) = self.caps {
            return c;
        }
        let mut caps = [[0; 2]; 3];
        for (c, cap) in caps.iter_mut().enumerate() {
            let mut used = vec![false; self.parts.len()];
            for (_, (meshes, cast)) in self.models.iter().enumerate().filter(|(i, _)| self.any || self.seen[*i]) {
                if !(c < cast[0] as usize || (c == 0 && cast[1] & 3 == 1)) {
                    continue;
                }
                let mut mark = |m: u32| {
                    if let Some(u) = used.get_mut(m as usize) {
                        *u = true;
                    }
                };
                if c == 0 {
                    meshes.iter().for_each(|&m| mark(m));
                } else {
                    // a level's mesh, or the nearest one below it (`pr_mesh_at`)
                    let at = |level: usize| (0..=level).rev().map(|l| meshes[l]).find(|&m| m != u32::MAX).unwrap_or(u32::MAX);
                    // the outer cascades draw level 2; a street tree (a camera
                    // end, `cast.z`) may draw level 1 into the second
                    // (`--tree-shadow-detail`), whether or not it is on
                    mark(at(2));
                    if c == 1 && cast[2] != 0 {
                        mark(at(1));
                    }
                }
            }
            for (part, n) in cap.iter_mut().enumerate() {
                *n = used.iter().zip(&self.parts).filter(|(u, p)| **u && p[part]).count() as u32;
            }
        }
        self.caps = Some(caps);
        caps
    }
}

impl crate::Renderer {
    /// This frame's caps for the cascades' compacted lists.
    pub(crate) fn bound_shadow_lists(&self) {
        let mut caps = [u32::MAX; 3];
        if let Some(b) = self.shadow_casters.as_ref().filter(|_| on()) {
            let (planes, mask) = self.look.shadow_cull_planes();
            let mut b = b.lock().unwrap();
            for (c, cap) in caps.iter_mut().enumerate().filter(|(c, _)| mask & (1 << c) != 0) {
                let Some(bound) = self.look.shadow_list_bound(c).filter(|&n| n > min_cap()) else { continue };
                *cap = b.cascade(c, &planes[c * 6..c * 6 + 6]);
                b.saved += u64::from(bound.saturating_sub(*cap));
            }
        }
        self.look.set_shadow_caps(caps);
    }

    /// Conservative count of this frame's C0 list, before clipping it to a
    /// page's draw capacity. The same count bounds the page cull's input
    /// only when C0 itself is compacted. Never use delayed readback here.
    pub(crate) fn page_caster_bound(&self, redraws: u32, full: u32) -> Option<u32> {
        let b = self.shadow_casters.as_ref().filter(|_| on() && (redraws >= MIN_PAGES || min_cap() == 0))?;
        let (planes, mask) = self.look.shadow_cull_planes();
        if mask & 1 == 0 {
            return None;
        }
        let mut b = b.lock().unwrap();
        let bound = b.cascade(0, &planes[..6]);
        b.saved += u64::from(full.saturating_sub(bound) * redraws);
        Some(bound)
    }

    /// The `max` for a far-shadow tile's object list, drawn to `bound` of `full`.
    pub(crate) fn far_cap(&self, planes: &[[f32; 4]], bound: u32, full: u32) -> u32 {
        // fixed slots (no compaction) cannot be shortened by a count
        let Some(b) = self.shadow_casters.as_ref().filter(|_| on() && self.compact && bound > min_cap()) else { return full };
        let mut b = b.lock().unwrap();
        let cap = b.far(planes).min(full);
        b.saved += u64::from(bound.saturating_sub(cap));
        cap
    }

    /// Command slots the object bounds have left out since start (lab and tests).
    pub fn shadow_slots_saved(&self) -> u64 {
        self.shadow_casters.as_ref().map_or(0, |b| b.lock().unwrap().saved)
    }

    /// The lab's status row: the command slots left out since start, of the
    /// city's lists (cascades, pages, far) and of the props'.
    pub fn shadow_draw_bounds_status(&self) -> serde_json::Value {
        serde_json::json!({
            "asked": asked(),
            "bounds": on() && self.shadow_casters.is_some(),
            "texture_keep": crate::lab::toggle_bool("shadow_texture_keep", asked()),
            "city_commands_left_out": self.shadow_slots_saved(),
            "prop_commands_left_out": self.props.get().map_or(0, |p| p.shadow_commands_saved()),
        })
    }

    /// A staged copy into the prop instance arena.
    pub(crate) fn note_prop_instances(&self, offset: u64, data: &[u8]) {
        if let Some(p) = self.props.get() {
            p.note_instances(offset, data);
        }
    }

    /// A write or staged copy of the group table (kept sun pages read its radii).
    pub(crate) fn note_group_write(&self, offset: u64, data: &[u8]) {
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().write_groups(offset, data);
        }
    }

    /// A staged copy of the group table, submitted later.
    pub(crate) fn note_staged_group_write(&self, offset: u64, data: &[u8]) {
        if let Some(b) = &self.shadow_casters {
            b.lock().unwrap().staged_groups(offset, data);
        }
    }

    /// A staged buffer copy was submitted, or dropped (`void`).
    pub(crate) fn note_copy_landed(&self, buf: &wgpu::Buffer, offset: u64, len: u64, void: bool) {
        let Some(b) = &self.shadow_casters else { return };
        if *buf == self.object_buf {
            b.lock().unwrap().landed(offset, len as usize, void);
        } else if *buf == self.group_buf {
            b.lock().unwrap().landed_groups(offset, len as usize, void);
        }
    }
}

#[cfg(test)]
#[path = "shadow_bounds_tests.rs"]
mod tests;
