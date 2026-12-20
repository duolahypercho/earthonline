//! Near sun page residency. Feedback contains receiver counts, never visibility.
//! Only pages rendered for the current light and source may enter the table.
//! Each physical slot has a cached city tile and a fresh pose tile below it.

pub(super) const SLOTS: usize = 8;
pub(super) const CELLS: usize = 128;
pub(super) const BORDER: u32 = 4;
pub(super) const SPANS: [f32; 2] = [6., 12.];
pub(super) const ROWS: usize = 12;
pub(super) type Table = [[f32; 4]; ROWS];
pub(super) type Matrix = [[f32; 4]; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key {
    pub level: usize,
    pub x: i32,
    pub y: i32,
}

impl Key {
    fn from_cell(cell: usize, origin: [[i32; 2]; 2]) -> Self {
        let level = cell / 64;
        let [x, y] = origin[level];
        Self {
            level,
            x: x + (cell % 8) as i32,
            y: y + (cell / 8 % 8) as i32,
        }
    }

    fn cell(self, origin: [[i32; 2]; 2]) -> Option<usize> {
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
            let scale = 2. * k / SPANS[self.level];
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
}

impl Frame {
    pub fn origin(self) -> [[i32; 2]; 2] {
        SPANS.map(|span| {
            self.axes.map(|axis| {
                let p = axis[0] * self.eye[0] + axis[1] * self.eye[1] + axis[2] * self.eye[2];
                (p / span).floor() as i32 - 4
            })
        })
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
}

pub(super) struct Plan {
    pub table: Table,
    pub pages: Vec<Allocation>,
    pub requests: usize,
    pub evictions: usize,
    pub receivers: u32,
    pub covered: u32,
}

impl Cache {
    // Current camera and group residency affect GPU LOD. In the absence of
    // a stable per-group LOD generation, conservatively expire static depths
    // whenever an input to that decision changes. Pose tiles never survive.
    pub fn plan(
        &mut self,
        frame: Frame,
        epoch: u64,
        tile: u32,
        old_origin: [[i32; 2]; 2],
        counts: &[u32; CELLS],
    ) -> Plan {
        if self.source != Some((frame, epoch)) {
            self.slots.fill(None);
            self.source = Some((frame, epoch));
        }
        self.clock += 1;
        let origin = frame.origin();
        let mut votes = Vec::with_capacity(CELLS);
        for (i, &n) in counts.iter().enumerate().filter(|(_, n)| **n > 0) {
            let key = Key::from_cell(i, old_origin);
            if let Some(cell) = key.cell(origin) {
                let hit = self
                    .slots
                    .iter()
                    .position(|slot| slot.is_some_and(|(k, _)| k == key));
                // Prefer near contact and resist alternating equal-area requests.
                let weight = if key.level == 0 { 2 } else { 1 };
                let score = u64::from(n) * weight * if hit.is_some() { 9 } else { 8 };
                votes.push((std::cmp::Reverse(score), key, cell, n, hit));
            }
        }
        votes.sort_unstable();
        let mut plan = Plan {
            table: [[0.; 4]; ROWS],
            pages: Vec::with_capacity(SLOTS),
            requests: votes.len(),
            evictions: 0,
            receivers: counts.iter().sum(),
            covered: 0,
        };
        votes.truncate(SLOTS);
        // Pin hits before admitting misses. An early miss must never evict
        // a later requested page and make two keys alias the same slot.
        for &(_, key, _, _, hit) in &votes {
            if let Some(s) = hit {
                self.slots[s] = Some((key, self.clock));
            }
        }
        let tile_px = tile as f32;
        plan.table[0] = [tile_px, 0., SPANS[0], SPANS[1]]; // y receives the GPU overflow mask
        for a in 0..2 {
            let [x, y, z] = frame.axes[a];
            plan.table[1 + a] = [x, y, z, 0.];
            plan.table[3][2 * a] = origin[a][0] as f32;
            plan.table[3][2 * a + 1] = origin[a][1] as f32;
        }
        for (_, key, cell, n, hit) in votes {
            let slot = hit.unwrap_or_else(|| {
                let s = (0..SLOTS)
                    .min_by_key(|&s| self.slots[s].map(|(_, t)| t))
                    .unwrap();
                plan.evictions += usize::from(self.slots[s].is_some());
                self.slots[s] = Some((key, self.clock));
                s
            });
            plan.pages.push(Allocation {
                slot,
                redraw: hit.is_none(),
                cell,
            });
            plan.covered += n;
            // Four 4-bit physical addresses per exact f32 integer; zero misses.
            plan.table[4 + cell / 16][cell / 4 % 4] += ((slot + 1) << ((cell % 4) * 4)) as f32;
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
        }
    }
    fn address(p: &Plan, cell: usize) -> usize {
        (p.table[4 + cell / 16][cell / 4 % 4] as usize >> (cell % 4 * 4)) & 15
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
