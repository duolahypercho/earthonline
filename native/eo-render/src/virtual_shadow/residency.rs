//! Near sun page residency. Feedback contains receiver counts, never visibility.
//! Only pages rendered for the current light and source may enter the table.
//! Each physical slot has a cached city tile and a fresh pose tile below it.

pub(super) const SLOTS: usize = 8;
pub(super) const LEVELS: usize = 6;
/// The two levels' cells, and every level's.
pub(super) const CELLS: usize = 128;
pub(super) const ALL_CELLS: usize = LEVELS * 64;
pub(super) const BORDER: u32 = 4;
pub(super) const SPANS: [f32; 2] = [6., 12.];
pub(super) const ROWS: usize = 12;
pub(super) type Table = [[f32; 4]; ROWS];
/// (`--sun-clipmap`) page spans, metres; a level's texel is its span over the page's inside.
pub(super) const CLIP_SPANS: [f32; LEVELS] = [1.5, 3., 6., 12., 24., 48.];
/// Three rows of origins, then four cells a component for every level.
pub(crate) const CLIP_ROWS: usize = 3 + ALL_CELLS / 16;
pub(super) type ClipTable = [[f32; 4]; CLIP_ROWS];
pub(super) type Origin = [[i32; 2]; LEVELS];
pub(super) type Matrix = [[f32; 4]; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key {
    pub level: usize,
    pub x: i32,
    pub y: i32,
}

impl Key {
    fn from_cell(cell: usize, origin: Origin) -> Self {
        let level = cell / 64;
        let [x, y] = origin[level];
        Self {
            level,
            x: x + (cell % 8) as i32,
            y: y + (cell / 8 % 8) as i32,
        }
    }

    fn cell(self, origin: Origin) -> Option<usize> {
        let [x, y] = origin[self.level];
        let (a, b) = (self.x - x, self.y - y);
        ((0..8).contains(&a) && (0..8).contains(&b))
            .then(|| self.level * 64 + b as usize * 8 + a as usize)
    }

    // Same orthographic depth as C0. XY is aligned to the world light
    // basis, independent of camera translation, rotation and TAA jitter.
    pub fn view(self, frame: &Frame, tile: u32) -> Matrix {
        let mut m = frame.vp;
        let k = (tile - 2 * BORDER) as f32 / tile as f32;
        for axis in 0..2 {
            let scale = 2. * k / frame.spans()[self.level];
            for (row, v) in m.iter_mut().zip(frame.axes[axis]) {
                row[axis] = v * scale;
            }
            m[3][axis] = -(2. * [self.x, self.y][axis] as f32 + 1.) * k;
        }
        m
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Frame {
    pub vp: Matrix,
    pub axes: [[f32; 3]; 2],
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub copy_step: f32,
    pub sloped: bool,
    /// (`--sun-clipmap`) six levels (`CLIP_SPANS`) in place of two (`SPANS`).
    pub clip: bool,
}

impl Frame {
    pub fn spans(&self) -> &'static [f32] {
        if self.clip { &CLIP_SPANS } else { &SPANS }
    }

    pub fn origin(self) -> Origin {
        let mut origin = [[0; 2]; LEVELS];
        for (o, &span) in origin.iter_mut().zip(self.spans()) {
            *o = self.axes.map(|axis| {
                let p = axis[0] * self.eye[0] + axis[1] * self.eye[1] + axis[2] * self.eye[2];
                (p / span).floor() as i32 - 4
            });
        }
        origin
    }

    pub fn cut(self, last: Self) -> bool {
        let mut motion = 0.;
        let mut alignment = 0.;
        for i in 0..3 {
            motion += (self.eye[i] - last.eye[i]).powi(2);
            alignment += self.forward[i] * last.forward[i];
        }
        motion > SPANS[0].powi(2) || alignment < 0.8
    }
}

#[derive(Default)]
pub(super) struct Excluded {
    pub cells: usize,
    pub votes: u32,
    pub invalid: bool,
}

impl Frame {
    // Enclose all depths along the swept C0 crop in the *current* light
    // axes. Inverting C0 also handles snapped/translated projections. The
    // guard allows 6 texels of PCSS search, 1 of bilinear support, 4 each
    // for C0 and page normal offsets at grazing angles, and 1 for rounding.
    fn c0_bounds(self, side: u32, rect: [u32; 4]) -> Option<[glam::DVec2; 2]> {
        use glam::{DMat4, DVec2, DVec3, DVec4};
        const GUARD: f64 = 16.;
        let vp = DMat4::from_cols_array_2d(&self.vp.map(|col| col.map(f64::from)));
        let [x, y, w, h] = rect.map(f64::from);
        let size = f64::from(side);
        if side / 4 <= 2 * BORDER || x + w > size || y + h > size
            || vp.row(3) != DVec4::W || !vp.is_finite() || vp.determinant() == 0.
        {
            return None;
        }
        let inv = vp.inverse();
        let [u, v] = self.axes.map(|a| DVec3::from_array(a.map(f64::from)));
        let mut lo = DVec2::splat(f64::INFINITY);
        let mut hi = -lo;
        for px in [x - GUARD, x + w + GUARD] {
            for py in [y - GUARD, y + h + GUARD] {
                for z in [0., 1.] {
                    let clip = DVec3::new(2. * px / size - 1., 1. - 2. * py / size, z);
                    let p = inv.transform_point3(clip);
                    let point = DVec2::new(p.dot(u), p.dot(v));
                    if !point.is_finite() {
                        return None;
                    }
                    lo = lo.min(point);
                    hi = hi.max(point);
                }
            }
        }
        Some([lo, hi])
    }

    // Miss both levels where an unprojectable caster may contribute. Filter
    // before ranking, even for a cached slot, and leave the feedback intact.
    pub fn reserve_c0(
        self,
        side: u32,
        rect: [u32; 4],
        old_origin: Origin,
        counts: &mut [u32],
    ) -> Excluded {
        let bounds = self.c0_bounds(side, rect);
        let mut excluded = Excluded { invalid: bounds.is_none(), ..Default::default() };
        let origin = self.origin();
        for (i, n) in counts.iter_mut().take(self.spans().len() * 64).enumerate().filter(|(_, n)| **n > 0) {
            let key = Key::from_cell(i, old_origin);
            if key.cell(origin).is_none() {
                continue;
            }
            if let Some([lo, hi]) = bounds {
                let span = f64::from(self.spans()[key.level]);
                let pad = span * f64::from(BORDER) / f64::from(side / 4 - 2 * BORDER);
                let a = glam::DVec2::new(f64::from(key.x), f64::from(key.y)) * span;
                if a.x - pad > hi.x || a.x + span + pad < lo.x
                    || a.y - pad > hi.y || a.y + span + pad < lo.y
                {
                    continue;
                }
            }
            excluded.cells += 1;
            excluded.votes += *n;
            *n = 0;
        }
        excluded
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Allocation {
    pub slot: usize,
    pub redraw: bool,
    pub cell: usize,
}

#[derive(Default)]
pub(super) struct Cache {
    clock: u64,
    slots: [Option<(Key, u64)>; SLOTS],
    source: Option<(Frame, u64)>,
    /// (`--keep-sun-pages`) slots outlive camera motion; the caller decides what to redraw.
    pub keep: bool,
    /// The camera and source the choice of pages was last made for, and the
    /// slots filled or asked for since it changed. Without `keep` these are the
    /// filled slots; with it they keep the choice what it is without it.
    seen: Option<(Frame, u64)>,
    touched: u8,
}

pub(super) struct Plan {
    pub table: Table,
    pub clip: ClipTable,
    pub pages: Vec<Allocation>,
    pub requests: usize,
    pub evictions: usize,
    pub invalidated: u64,
    // A retained page can be replaced before this camera ever touched it.
    pub replacements: u64,
    pub receivers: u32,
    pub covered: u32,
}

impl Cache {
    /// Drops the slots whose page a box in `boxes` can reach, seen along the
    /// sun; returns how many. A dropped page is drawn again when next asked for.
    pub fn drop_touching(&mut self, axes: [[f32; 3]; 2], tile: u32, boxes: &[[[f32; 3]; 2]]) -> u64 {
        let mut dropped = 0;
        for slot in &mut self.slots {
            let Some((key, _)) = *slot else { continue };
            let span = self.source.map_or(&SPANS[..], |(f, _)| f.spans())[key.level];
            // the page's gutter, and 1 cm for rounding
            let pad = span * BORDER as f32 / (tile - 2 * BORDER) as f32 + 0.01;
            let touched = boxes.iter().any(|b| {
                axes.iter().zip([key.x, key.y]).all(|(axis, cell)| {
                    let (mut mid, mut half) = (0.0, 0.0);
                    for k in 0..3 {
                        mid += axis[k] * (b[0][k] + b[1][k]) * 0.5;
                        half += axis[k].abs() * (b[1][k] - b[0][k]) * 0.5;
                    }
                    let from = cell as f32 * span;
                    mid + half >= from - pad && mid - half <= from + span + pad
                })
            });
            if touched {
                *slot = None;
                dropped += 1;
            }
        }
        dropped
    }

    /// Slots that hold a page.
    pub fn held(&self) -> u64 {
        self.slots.iter().flatten().count() as u64
    }

    // Current camera and group residency affect GPU LOD. In the absence of
    // a stable per-group LOD generation, conservatively expire static depths
    // whenever an input to that decision changes. Pose tiles never survive.
    pub fn plan(
        &mut self,
        frame: Frame,
        epoch: u64,
        tile: u32,
        old_origin: Origin,
        counts: &[u32],
    ) -> Plan {
        let source = if self.keep { Frame { vp: [[0.; 4]; 4], eye: [0.; 3], forward: [0.; 3], ..frame } } else { frame };
        let mut invalidated = 0;
        if self.source != Some((source, epoch)) {
            let held = self.held();
            invalidated = held;
            if held > 0 {
                let cause = if self.source.is_some_and(|(_, old)| old != epoch) { "scene data changed" } else { "view changed" };
                crate::cache_log::note("sun_pages", cause, held);
            }
            self.slots.fill(None);
            self.source = Some((source, epoch));
        }
        if self.seen != Some((frame, epoch)) {
            (self.seen, self.touched) = (Some((frame, epoch)), 0);
        }
        self.clock += 1;
        let origin = frame.origin();
        let mut votes = Vec::with_capacity(CELLS);
        // (cells past the frame's levels hold no key)
        for (i, &n) in counts.iter().take(frame.spans().len() * 64).enumerate().filter(|(_, n)| **n > 0) {
            let key = Key::from_cell(i, old_origin);
            if let Some(cell) = key.cell(origin) {
                let hit = self
                    .slots
                    .iter()
                    .position(|slot| slot.is_some_and(|(k, _)| k == key));
                // Prefer near contact and resist alternating equal-area requests.
                let weight = if key.level == 0 { 2 } else { 1 };
                // (a slot kept from another view earns nothing: see `seen`)
                let held = hit.is_some_and(|s| self.touched & (1 << s) != 0);
                let score = u64::from(n) * weight * if held { 9 } else { 8 };
                votes.push((std::cmp::Reverse(score), key, cell, n, hit));
            }
        }
        votes.sort_unstable();
        let mut plan = Plan {
            table: [[0.; 4]; ROWS],
            clip: [[0.; 4]; CLIP_ROWS],
            pages: Vec::with_capacity(SLOTS),
            requests: votes.len(),
            evictions: 0,
            invalidated,
            replacements: 0,
            receivers: counts.iter().take(frame.spans().len() * 64).sum(),
            covered: 0,
        };
        votes.truncate(SLOTS);
        // Pin hits before admitting misses. An early miss must never evict
        // a later requested page and make two keys alias the same slot.
        for &(_, key, _, _, hit) in &votes {
            if let Some(s) = hit {
                self.slots[s] = Some((key, self.clock));
                self.touched |= 1 << s;
            }
        }
        let tile_px = tile as f32;
        // y receives the GPU overflow mask; z under 2 m tells the request pass the clipmap is on
        plan.table[0] = [tile_px, 0., frame.spans()[0], frame.spans()[1]];
        for a in 0..2 {
            let [x, y, z] = frame.axes[a];
            plan.table[1 + a] = [x, y, z, 0.];
            plan.table[3][2 * a] = origin[a][0] as f32;
            plan.table[3][2 * a + 1] = origin[a][1] as f32;
        }
        if frame.clip {
            for (l, o) in origin.iter().enumerate() {
                plan.clip[l / 2][l % 2 * 2] = o[0] as f32;
                plan.clip[l / 2][l % 2 * 2 + 1] = o[1] as f32;
            }
        }
        for (_, key, cell, n, hit) in votes {
            let slot = hit.unwrap_or_else(|| {
                let held = |s: usize| self.slots[s].filter(|_| self.touched & (1 << s) != 0).map(|(_, t)| t);
                let s = (0..SLOTS).min_by_key(|&s| held(s)).unwrap();
                plan.evictions += usize::from(held(s).is_some());
                plan.replacements += u64::from(self.slots[s].is_some());
                self.slots[s] = Some((key, self.clock));
                self.touched |= 1 << s;
                s
            });
            plan.pages.push(Allocation {
                slot,
                redraw: hit.is_none(),
                cell,
            });
            plan.covered += n;
            // Four 4-bit physical addresses per exact f32 integer; zero misses.
            let word = ((slot + 1) << ((cell % 4) * 4)) as f32;
            if frame.clip {
                plan.clip[3 + cell / 16][cell / 4 % 4] += word;
            } else {
                plan.table[4 + cell / 16][cell / 4 % 4] += word;
            }
        }
        plan
    }
}

impl Allocation {
    pub fn view(self, frame: &Frame, tile: u32) -> Matrix {
        Key::from_cell(self.cell, frame.origin()).view(frame, tile)
    }

    pub fn rect(self, tile: u32, posed: bool) -> (u32, u32) {
        (
            self.slot as u32 % 4 * tile,
            (self.slot as u32 / 4 + 2 * u32::from(posed)) * tile,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame {
            axes: [[1., 0., 0.], [0., 1., 0.]],
            eye: [0.; 3],
            forward: [0., 0., -1.],
            vp: [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 0.25, 0.],
                [0., 0., 0.5, 1.],
            ],
            copy_step: 0.,
            sloped: false,
            clip: false,
        }
    }
    #[test]
    fn only_the_pages_a_moved_box_reaches_are_dropped() {
        let axes = [[1., 0., 0.], [0., 1., 0.]];
        let held = || {
            let mut cache = Cache::default();
            // three 6 m pages in a row, and a 12 m page above them
            for (slot, key) in [Key { level: 0, x: 0, y: 0 }, Key { level: 0, x: 1, y: 0 }, Key { level: 0, x: 2, y: 0 }, Key { level: 1, x: 0, y: 1 }].into_iter().enumerate() {
                cache.slots[slot] = Some((key, 0));
            }
            cache
        };
        let left = |c: &Cache| (0..4).map(|s| c.slots[s].is_some()).collect::<Vec<_>>();
        let at = |x: f32, y: f32, size: f32| [[x, y, -50.], [x + size, y + size, -49.]];
        let drop = |boxes: &[[[f32; 3]; 2]]| {
            let mut c = held();
            let n = c.drop_touching(axes, 768, boxes);
            (n, left(&c))
        };
        assert_eq!(drop(&[at(2., 2., 1.)]), (1, vec![false, true, true, true]), "inside one, at any depth");
        assert_eq!(drop(&[at(40., 2., 1.)]), (0, vec![true; 4]), "outside all");
        assert_eq!(drop(&[at(5.5, 2., 1.)]), (2, vec![false, false, true, true]), "across an edge");
        assert_eq!(drop(&[at(6.02, 2., 0.5)]), (2, vec![false, false, true, true]), "in the neighbour's gutter");
        assert_eq!(drop(&[at(2., 2., 1.), at(14., 2., 1.)]), (2, vec![false, true, false, true]), "moved from one page into another");
        assert_eq!(drop(&[at(2., 14., 1.)]), (1, vec![true, true, true, false]), "removed from the far page");
        assert_eq!(drop(&[]), (0, vec![true; 4]));
    }

    fn address(p: &Plan, cell: usize) -> usize {
        (p.table[4 + cell / 16][cell / 4 % 4] as usize >> (cell % 4 * 4)) & 15
    }

    // A 64 m square, 48 C0 pixels per metre. Centre means world (0, 0).
    fn city_c0() -> Frame {
        let mut f = frame();
        f.vp[0][0] = 1. / 32.;
        f.vp[1][1] = 1. / 32.;
        f
    }

    #[test]
    fn vsm_projected_c0_rechecks_cached_pages_and_both_levels_at_handoff() {
        let mut cache = Cache::default();
        let f = city_c0();
        let mut votes = [0; CELLS];
        for (i, n) in [(36, 8), (100, 7), (35, 6), (99, 5)] {
            votes[i] = n;
        }
        let mut draw = |crop: Option<[u32; 4]>| {
            let mut counts = votes;
            if let Some(rect) = crop {
                let ex = f.reserve_c0(3072, rect, f.origin(), &mut counts);
                assert!(!ex.invalid);
                assert_eq!(ex.cells, 2);
                assert_eq!(ex.votes + counts.iter().sum::<u32>(), 26);
            }
            let p = cache.plan(f, 1, 768, f.origin(), &counts);
            [36, 100, 35, 99].map(|i| address(&p, i) != 0)
        };
        assert_eq!(draw(None), [true; 4]);
        // x = +3 then -3 m, y = +3 m. A hidden cached address must
        // disappear immediately, even with identical delayed votes.
        assert_eq!(draw(Some([1679, 1391, 2, 2])), [false, false, true, true]);
        assert_eq!(draw(Some([1391, 1391, 2, 2])), [true, true, false, false]);
        assert_eq!(draw(None), [true; 4]);
    }

    #[test]
    fn vsm_projected_c0_guards_seams_and_reassigns_budget_before_ranking() {
        let mut f = city_c0();
        let old = f.origin();
        f.eye[0] = -0.25;
        let mut counts = [0; CELLS];
        for i in [35, 36, 99, 100] {
            counts[i] = 200;
        }
        // Eight other keys still fit. The old origin differs by a cell.
        counts[0..4].fill(1);
        counts[8..12].fill(1);
        let ex = f.reserve_c0(3072, [1544, 1391, 2, 2], old, &mut counts);
        assert_eq!((ex.cells, ex.votes), (4, 800));
        let p = Cache::default().plan(f, 1, 768, old, &counts);
        assert_eq!((p.pages.len(), p.covered), (SLOTS, 8));
        for i in [36, 37, 100, 101] {
            assert_eq!(address(&p, i), 0);
        }
    }

    #[test]
    fn vsm_projected_c0_rotated_crop_and_unknown_projection_are_conservative() {
        let mut f = city_c0();
        // C0 x = -world z + 3, C0 y = world y - 6 metres.
        f.vp[0][0] = 0.;
        f.vp[2][0] = -1. / 32.;
        f.vp[2][2] = 0.;
        f.vp[0][2] = 0.25;
        f.vp[3][0] = 3. / 32.;
        f.vp[3][1] = -6. / 32.;
        f.axes[0] = [0., 0., -1.];
        let mut counts = [0; CELLS];
        counts[43] = 9; // (-3, 9) is in cell (-1, 1).
        counts[36] = 5;
        let ex = f.reserve_c0(3072, [1535, 1391, 2, 2], f.origin(), &mut counts);
        assert_eq!((ex.votes, counts[43], counts[36]), (9, 0, 5));
        f.vp = [[0.; 4]; 4];
        let ex = f.reserve_c0(3072, [0, 0, 1, 1], f.origin(), &mut counts);
        assert!(ex.invalid);
        assert_eq!((ex.cells, ex.votes, counts[36]), (1, 5, 0));
    }

    #[test]
    fn oversubscribed_hits_are_pinned_before_lru_and_unrequested_keys_miss() {
        let mut cache = Cache::default();
        let f = frame();
        let mut counts = [0; CELLS];
        counts[..8].fill(2);
        let old = cache.plan(f, 1, 768, f.origin(), &counts);
        counts[8] = 100;
        counts[0] = 1;
        let new = cache.plan(f, 1, 768, f.origin(), &counts);
        assert_eq!((new.requests, new.evictions, new.pages.len()), (9, 1, 8));
        assert_eq!(address(&new, 0), 0);
        assert_eq!(address(&new, 8), address(&old, 0));
        for i in 1..8 {
            assert_eq!(address(&new, i), address(&old, i));
        }
        assert!(new.pages[0].redraw);
        assert!(new.pages[1..].iter().all(|p| !p.redraw));
        let empty = cache.plan(f, 1, 768, f.origin(), &[0; CELLS]);
        assert!((0..CELLS).all(|i| address(&empty, i) == 0));
    }

    #[test]
    fn static_reuse_never_reuses_pose_or_survives_a_source_light_or_camera_change() {
        let mut cache = Cache::default();
        let mut f = frame();
        let mut counts = [0; CELLS];
        counts[36] = 99;
        for (i, epoch) in [1, 1, 2, 2, 2, 2].into_iter().enumerate() {
            if i == 3 {
                f.vp[3][2] += 0.01;
            }
            if i == 4 {
                f.eye[0] += 0.1;
            }
            if i == 5 {
                f.sloped = true;
            }
            let plan = cache.plan(f, epoch, 768, f.origin(), &counts);
            let page = plan.pages[0];
            assert_eq!(page.redraw, i != 1);
            assert_ne!(page.rect(768, false), page.rect(768, true));
            assert_eq!(address(&plan, 36), page.slot + 1);
        }
    }

    #[test]
    fn keeping_pages_outlives_camera_motion_but_not_the_light_or_the_source() {
        let mut cache = Cache { keep: true, ..Default::default() };
        let mut f = frame();
        let mut counts = [0; CELLS];
        counts[36] = 9;
        assert!(cache.plan(f, 1, 768, f.origin(), &counts).pages[0].redraw);
        (f.vp[3][2], f.eye[0], f.forward[0]) = (0.6, 0.1, 0.2);
        assert!(!cache.plan(f, 1, 768, f.origin(), &counts).pages[0].redraw);
        assert!(cache.plan(f, 2, 768, f.origin(), &counts).pages[0].redraw);
        f.axes[0] = [0., 0., 1.];
        assert!(cache.plan(f, 2, 768, f.origin(), &counts).pages[0].redraw);
    }

    #[test]
    fn keeping_pages_chooses_the_same_pages_as_redrawing_them() {
        let (mut plain, mut keeping) = (Cache::default(), Cache { keep: true, ..Default::default() });
        let mut f = frame();
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        let mut counts = [0; CELLS];
        let (mut over, mut retained) = (0, 0);
        for k in 0..4000 {
            // stretches of a still camera and of motion; votes that drift and jitter
            if (k / 37) % 3 == 0 {
                f.vp[3][2] += 1e-3;
                f.eye[0] += 0.02;
            }
            if k % 11 == 0 {
                counts[rnd(20) as usize] = rnd(4) * 8;
            }
            let epoch = k / 900;
            let held = keeping.held();
            let a = plain.plan(f, epoch, 768, f.origin(), &counts);
            let b = keeping.plan(f, epoch, 768, f.origin(), &counts);
            let additions = b.pages.iter().filter(|p| p.redraw).count() as u64;
            assert_eq!(held + additions, keeping.held() + b.invalidated + b.replacements, "frame {k}");
            let cells = |p: &Plan| {
                let mut c: Vec<usize> = p.pages.iter().map(|page| page.cell).collect();
                c.sort_unstable();
                c
            };
            assert_eq!(cells(&a), cells(&b), "frame {k}");
            over += usize::from(a.requests > SLOTS);
            retained += b.pages.iter().filter(|p| !p.redraw).count() - a.pages.iter().filter(|p| !p.redraw).count();
        }
        assert!(over > 100 && retained > 1000, "over {over}, retained {retained}");
    }

    #[test]
    fn page_projection_matches_lookup_at_seams_in_both_levels() {
        let f = frame();
        for cell in 0..CELLS {
            let key = Key::from_cell(cell, f.origin());
            for tile in [512, 768, 1024] {
                let m = key.view(&f, tile);
                for a in 0..2 {
                    for t in [0., 0.5, 1.] {
                        let pos = ([key.x, key.y][a] as f32 + t) * SPANS[key.level];
                        let ndc = m[a][a] * pos + m[3][a];
                        let pixel = (ndc + 1.) * 0.5 * tile as f32;
                        assert!(
                            (pixel - (BORDER as f32 + t * (tile - 2 * BORDER) as f32)).abs()
                                < 0.001
                        );
                    }
                }
                assert_eq!(m.map(|r| r[2]), f.vp.map(|r| r[2]));
            }
        }
    }

    #[test]
    fn delayed_requests_follow_absolute_pages_across_motion_and_disappear_on_a_cut() {
        let mut cache = Cache::default();
        let mut f = frame();
        let old = f.origin();
        let mut counts = [0; CELLS];
        counts[36] = 5;
        counts[100] = 3;
        f.eye[0] = -0.2;
        let p = cache.plan(f, 1, 768, old, &counts);
        assert_eq!((address(&p, 37), address(&p, 101)), (1, 2));
        assert_eq!(
            p.pages[0].view(&f, 768),
            Key::from_cell(36, old).view(&frame(), 768)
        );
        f.eye[0] = 100.;
        assert!(f.cut(frame()));
        assert!(cache.plan(f, 1, 768, old, &counts).pages.is_empty());
        assert!(
            Frame {
                forward: [1., 0., 0.],
                ..frame()
            }
            .cut(frame())
        );
    }

    #[test]
    fn walking_driving_and_dense_pressure_keep_both_depth_halves_disjoint() {
        use std::collections::BTreeSet;
        for speed in [1.5, 15.] {
            let mut f = frame();
            let mut cache = Cache::default();
            let mut sum = [0; 4];
            let mut counts = [0; CELLS];
            for frame_id in 0..600 {
                let old = f.origin();
                counts.fill(0);
                for y in -16..16 {
                    for x in -32..32 {
                        let d = 2. + (16 - y) as f32 * 0.45;
                        for (level, span) in SPANS.into_iter().enumerate() {
                            if (level == 1 && d < 7.) || (level == 0 && d >= 9.) {
                                continue;
                            }
                            let key = Key {
                                level,
                                x: ((f.eye[0] + x as f32 * d / 32.) / span).floor() as i32,
                                y: (d / span).floor() as i32,
                            };
                            counts[key.cell(old).unwrap()] += 1;
                        }
                    }
                }
                f.eye[0] += speed / 60.;
                let p = cache.plan(f, 1, 768, old, &counts);
                let mut rects = BTreeSet::new();
                for page in &p.pages {
                    for posed in [false, true] {
                        let (x, y) = page.rect(768, posed);
                        assert!(x + 768 <= 3072 && y + 768 <= 3072 && rects.insert((x, y)));
                    }
                }
                assert!(p.covered <= p.receivers && p.pages.len() <= SLOTS);
                sum[0] += p.requests;
                sum[1] += p.pages.len();
                sum[2] += p.covered as usize;
                sum[3] += p.receivers as usize;
                if frame_id == 599 {
                    eprintln!("{speed}m/s requests/pages, covered/receivers {sum:?}");
                }
            }
            let p = cache.plan(f, 1, 768, f.origin(), &[100; CELLS]);
            assert_eq!((p.requests, p.pages.len(), p.covered), (128, 8, 800));
        }
    }
}

#[cfg(test)]
mod clipmap_tests {
    use super::*;

    fn clip_frame() -> Frame {
        Frame { vp: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 0.25, 0.], [0., 0., 0.5, 1.]], axes: [[1., 0., 0.], [0., 1., 0.]],
            eye: [0.; 3], forward: [0., 0., -1.], copy_step: 0., sloped: false, clip: true }
    }

    #[test]
    fn every_level_has_cells_and_its_own_origin() {
        let f = Frame { eye: [100., -50., 0.], ..clip_frame() };
        let o = f.origin();
        for (l, span) in CLIP_SPANS.iter().enumerate() {
            assert_eq!(o[l], [(100. / span).floor() as i32 - 4, (-50. / span).floor() as i32 - 4]);
        }
        let mut counts = [0; ALL_CELLS];
        counts[5 * 64 + 36] = 4;
        counts[36] = 9;
        let mut cache = Cache::default();
        let plan = cache.plan(f, 1, 1024, o, &counts);
        assert_eq!(plan.pages.len(), 2);
        let at = |cell: usize| (plan.clip[3 + cell / 16][cell / 4 % 4] as usize >> (cell % 4 * 4)) & 15;
        assert!(at(36) != 0 && at(5 * 64 + 36) != 0 && at(36) != at(5 * 64 + 36));
        assert!(plan.table[4..].iter().flatten().all(|&w| w == 0.), "the two-level rows stay empty");
        assert_eq!(plan.clip[2], [o[4][0] as f32, o[4][1] as f32, o[5][0] as f32, o[5][1] as f32]);
    }

    #[test]
    fn a_cached_page_keeps_its_slot_under_a_still_camera() {
        let f = clip_frame();
        let mut counts = [0; ALL_CELLS];
        counts[2 * 64 + 36] = 3;
        let mut cache = Cache::default();
        let first = cache.plan(f, 1, 1024, f.origin(), &counts);
        let again = cache.plan(f, 1, 1024, f.origin(), &counts);
        assert!(first.pages[0].redraw && !again.pages[0].redraw);
        assert_eq!(first.pages[0].slot, again.pages[0].slot);
        assert_eq!(first.clip, again.clip);
    }
}

#[cfg(test)]
#[path = "caster_bins.rs"]
mod caster_bins;
