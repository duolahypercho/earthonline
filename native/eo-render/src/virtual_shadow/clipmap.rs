//! The sun's page clipmap with its own depth ranges and cull boxes: which pages are
//! held, and which must be drawn. A page is drawn once and again only when the sun
//! has turned far enough to move a shadow by one of its texels, or a caster in it
//! moved. Not drawn yet: virtual_shadow.rs still draws cascade 0's eight pages.

use super::residency::{BORDER, CLIP_SPANS, LEVELS, Matrix};

pub(super) const STATIC_SLOTS: usize = 32;
/// Static pages drawn a frame at most, but for a level whose sun has turned.
pub(super) const DRAWS_A_FRAME: usize = 2;
/// A page's depth: casters this far toward the sun from the ground under it, receivers
/// this far behind, metres. Estimates.
const ABOVE_M: f32 = 400.;
const BELOW_M: f32 = 100.;
/// The ground height is held in steps, so climbing redraws nothing until the next one.
const GROUND_STEP_M: f32 = 32.;
/// A caster this far from its shadow moves it by a texel after the sun's turn that redraws.
const CASTER_M: f64 = 30.;

/// The sun's turn, radians, that moves a shadow by one texel of `level`.
pub(super) fn turn_limit(level: usize, tile: u32) -> f64 {
    f64::from(CLIP_SPANS[level]) / f64::from(tile - 2 * BORDER) / CASTER_M
}

/// One level's light frame, held until the sun leaves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Light {
    /// Page x, page y and toward the sun.
    pub axes: [[f32; 3]; 3],
    sun: [f64; 3],
}

impl Light {
    fn new(sun: [f64; 3]) -> Self {
        Self { axes: eo_look::shadow::light_basis(sun).map(|a| a.map(|v| v as f32)), sun }
    }

    fn turned(&self, sun: [f64; 3]) -> f64 {
        let cross = [
            self.sun[1] * sun[2] - self.sun[2] * sun[1],
            self.sun[2] * sun[0] - self.sun[0] * sun[2],
            self.sun[0] * sun[1] - self.sun[1] * sun[0],
        ];
        let dot: f64 = (0..3).map(|i| self.sun[i] * sun[i]).sum();
        cross.iter().map(|v| v * v).sum::<f64>().sqrt().atan2(dot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Page {
    pub level: usize,
    pub x: i32,
    pub y: i32,
    /// The ground's height in `GROUND_STEP_M` steps.
    pub ground: i32,
}

pub(super) fn ground_step(y: f32) -> i32 {
    (y / GROUND_STEP_M).floor() as i32
}

impl Page {
    /// The distance along the sun's axis where the page's column meets its ground.
    fn anchor(&self, light: &Light) -> f32 {
        let span = CLIP_SPANS[self.level];
        let [x, y, z] = light.axes;
        let (cx, cy) = ((self.x as f32 + 0.5) * span, (self.y as f32 + 0.5) * span);
        (self.ground as f32 * GROUND_STEP_M - cx * x[1] - cy * y[1]) / z[1].max(0.035)
    }

    /// World to the page's clip space, column-major: x and y over the page and its
    /// gutter, depth 0 at the sunward end.
    pub fn view(&self, light: &Light, tile: u32) -> Matrix {
        let k = (tile - 2 * BORDER) as f32 / tile as f32;
        let scale = 2. * k / CLIP_SPANS[self.level];
        let range = ABOVE_M + BELOW_M;
        let [x, y, z] = light.axes;
        let mut m = [[0.; 4]; 4];
        for i in 0..3 {
            m[i] = [x[i] * scale, y[i] * scale, -z[i] / range, 0.];
        }
        m[3] = [-(2. * self.x as f32 + 1.) * k, -(2. * self.y as f32 + 1.) * k, (self.anchor(light) + ABOVE_M) / range, 1.];
        m
    }

    /// The six planes of the page's own box (inside where n.p + d >= 0), for its cull.
    pub fn planes(&self, light: &Light, tile: u32) -> [[f32; 4]; 6] {
        let m = self.view(light, tile);
        let row = |r: usize| [m[0][r], m[1][r], m[2][r], m[3][r]];
        let w = [0., 0., 0., 1.];
        let lin = |a: [f32; 4], s: f32, b: [f32; 4]| {
            let p: [f32; 4] = std::array::from_fn(|i| s * a[i] + b[i]);
            let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-12);
            p.map(|v| v / l)
        };
        [lin(row(0), 1., w), lin(row(0), -1., w), lin(row(1), 1., w), lin(row(1), -1., w), lin(row(2), 1., [0.; 4]), lin(row(2), -1., w)]
    }

    /// Whether a world box reaches into the page's box.
    pub fn touched(&self, light: &Light, tile: u32, b: &[[f32; 3]; 2]) -> bool {
        self.planes(light, tile).iter().all(|p| {
            let far: f32 = (0..3).map(|k| p[k] * if p[k] >= 0. { b[1][k] } else { b[0][k] }).sum();
            far + p[3] >= 0.
        })
    }
}

#[derive(Clone, Copy)]
struct Slot {
    page: Page,
    used: u64,
    drawn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Held {
    pub page: Page,
    pub slot: usize,
    /// Its static depth is drawn this frame.
    pub draw: bool,
}

pub(super) struct Clipmap {
    clock: u64,
    lights: [Option<Light>; LEVELS],
    slots: [Option<Slot>; STATIC_SLOTS],
}

impl Default for Clipmap {
    fn default() -> Self {
        Self { clock: 0, lights: [None; LEVELS], slots: [None; STATIC_SLOTS] }
    }
}

impl Clipmap {
    pub fn light(&self, level: usize) -> Option<Light> {
        self.lights[level]
    }

    /// Re-frames at most one level whose sun has turned past its texel (the finest first);
    /// that level's pages are all drawn again this frame, so none is read in a stale frame.
    fn turn(&mut self, sun: [f64; 3], tile: u32) -> Option<usize> {
        for level in 0..LEVELS {
            match self.lights[level] {
                None => self.lights[level] = Some(Light::new(sun)),
                Some(l) if l.turned(sun) > turn_limit(level, tile) => {
                    self.lights[level] = Some(Light::new(sun));
                    return Some(level);
                }
                _ => {}
            }
        }
        None
    }

    /// Casters moved within `boxes`: the pages they reach are drawn again.
    pub fn moved(&mut self, tile: u32, boxes: &[[[f32; 3]; 2]]) -> usize {
        let mut n = 0;
        for slot in self.slots.iter_mut().flatten() {
            let Some(light) = self.lights[slot.page.level] else { continue };
            if slot.drawn && boxes.iter().any(|b| slot.page.touched(&light, tile, b)) {
                slot.drawn = false;
                n += 1;
            }
        }
        n
    }

    /// The pages to read this frame for `requests` (a page and its receivers), most
    /// wanted first. A page not yet drawn is left out: the receiver falls back.
    pub fn plan(&mut self, sun: [f64; 3], tile: u32, requests: &[(Page, u32)]) -> Vec<Held> {
        self.clock += 1;
        let turned = self.turn(sun, tile);
        let mut wanted: Vec<_> = requests.iter().filter(|r| r.1 > 0).copied().collect();
        wanted.sort_by_key(|&(page, n)| (std::cmp::Reverse(u64::from(n) << (LEVELS - page.level)), page));
        wanted.truncate(STATIC_SLOTS);
        if let Some(level) = turned {
            for s in self.slots.iter_mut().flatten().filter(|s| s.page.level == level) {
                s.drawn = false;
            }
        }
        for (page, _) in &wanted {
            if let Some(s) = self.slots.iter_mut().flatten().find(|s| s.page == *page) {
                s.used = self.clock;
            }
        }
        let mut out = Vec::with_capacity(wanted.len());
        let mut budget = DRAWS_A_FRAME;
        for (page, _) in wanted {
            let slot = self.slots.iter().position(|s| s.is_some_and(|s| s.page == page)).unwrap_or_else(|| {
                let age = |s: &Option<Slot>| s.map_or(0, |s| s.used);
                let i = (0..STATIC_SLOTS).min_by_key(|&i| age(&self.slots[i])).unwrap();
                self.slots[i] = Some(Slot { page, used: self.clock, drawn: false });
                i
            });
            let Some(s) = self.slots[slot].as_mut() else { continue };
            let draw = !s.drawn && (turned == Some(page.level) || budget > 0);
            if draw && turned != Some(page.level) {
                budget -= 1;
            }
            s.drawn |= draw;
            if s.drawn {
                out.push(Held { page, slot, draw });
            }
        }
        out
    }

    /// The source of all depth changed (a camera cut's reload, a new world).
    pub fn clear(&mut self) {
        self.slots = [None; STATIC_SLOTS];
        self.lights = [None; LEVELS];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TILE: u32 = 1024;

    fn sun(hour_deg: f64) -> [f64; 3] {
        let a = (40. + hour_deg).to_radians();
        [a.cos() * 0.6, a.sin(), a.cos() * 0.8]
    }

    fn page(level: usize, x: i32) -> Page {
        Page { level, x, y: 0, ground: 0 }
    }

    fn draws(held: &[Held]) -> usize {
        held.iter().filter(|h| h.draw).count()
    }

    #[test]
    fn a_still_camera_and_sun_draw_each_page_once() {
        let mut c = Clipmap::default();
        let want: Vec<_> = (0..5).map(|x| (page(2, x), 10)).collect();
        let mut total = 0;
        for frame in 0..20 {
            let held = c.plan(sun(0.), TILE, &want);
            assert!(draws(&held) <= DRAWS_A_FRAME, "frame {frame}");
            total += draws(&held);
        }
        assert_eq!(total, 5);
        assert_eq!(draws(&c.plan(sun(0.), TILE, &want)), 0);
        assert_eq!(c.plan(sun(0.), TILE, &want).len(), 5);
    }

    #[test]
    fn the_sun_redraws_a_level_only_past_its_own_texel() {
        let mut c = Clipmap::default();
        let want = [(page(0, 0), 10), (page(5, 0), 10)];
        c.plan(sun(0.), TILE, &want);
        let (fine, coarse) = (turn_limit(0, TILE).to_degrees(), turn_limit(5, TILE).to_degrees());
        assert!((coarse / fine - 32.).abs() < 1e-6);
        assert_eq!(draws(&c.plan(sun(fine * 0.5), TILE, &want)), 0);
        let held = c.plan(sun(fine * 1.5), TILE, &want);
        assert_eq!(held.iter().filter(|h| h.draw).map(|h| h.page.level).collect::<Vec<_>>(), [0]);
        assert_eq!(held.len(), 2);
        assert_eq!(c.light(5), Some(Light::new(sun(0.))), "the coarse level keeps its frame");
    }

    #[test]
    fn a_moved_caster_redraws_only_the_pages_it_reaches() {
        let mut c = Clipmap::default();
        let want = [(page(2, 0), 10), (page(2, 4), 10)];
        c.plan(sun(0.), TILE, &want);
        let light = c.light(2).unwrap();
        let [x, y, z] = light.axes;
        let mid = page(2, 0);
        let p: [f32; 3] = std::array::from_fn(|i| x[i] * 3. + y[i] * 3. + z[i] * mid.anchor(&light));
        let boxed = [p.map(|v| v - 0.5), p.map(|v| v + 0.5)];
        assert!(mid.touched(&light, TILE, &boxed) && !page(2, 4).touched(&light, TILE, &boxed));
        assert_eq!(c.moved(TILE, &[boxed]), 1);
        let held = c.plan(sun(0.), TILE, &want);
        assert_eq!(held.iter().filter(|h| h.draw).map(|h| h.page).collect::<Vec<_>>(), [mid]);
    }

    #[test]
    fn a_page_holds_casters_far_toward_the_sun_and_no_others() {
        let c = {
            let mut c = Clipmap::default();
            c.plan(sun(0.), TILE, &[(page(1, 0), 1)]);
            c
        };
        let light = c.light(1).unwrap();
        let m = page(1, 0).view(&light, TILE);
        let z = light.axes[2];
        let at = |d: f32| -> [f32; 3] {
            let a = page(1, 0).anchor(&light);
            std::array::from_fn(|i| light.axes[0][i] * 1.5 + light.axes[1][i] * 1.5 + z[i] * (a + d))
        };
        let depth = |p: [f32; 3]| m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2];
        assert!((depth(at(ABOVE_M))).abs() < 1e-3 && (depth(at(-BELOW_M)) - 1.).abs() < 1e-3);
        let cube = |p: [f32; 3]| [p.map(|v| v - 0.1), p.map(|v| v + 0.1)];
        assert!(page(1, 0).touched(&light, TILE, &cube(at(350.))));
        assert!(!page(1, 0).touched(&light, TILE, &cube(at(500.))));
    }

    #[test]
    fn a_full_atlas_keeps_what_is_wanted_and_leaves_the_undrawn_out() {
        let mut c = Clipmap::default();
        let want: Vec<_> = (0..40).map(|x| (page(3, x), 100 - x as u32)).collect();
        let first = c.plan(sun(0.), TILE, &want);
        assert_eq!(first.len(), DRAWS_A_FRAME, "a page not drawn yet is not read");
        let mut held = first;
        for _ in 0..40 {
            held = c.plan(sun(0.), TILE, &want);
        }
        assert_eq!((held.len(), draws(&held)), (STATIC_SLOTS, 0));
        assert!(held.iter().all(|h| h.page.x < STATIC_SLOTS as i32));
    }

    #[test]
    fn a_new_ground_step_is_a_new_page() {
        assert_eq!(ground_step(31.9), 0);
        assert_eq!(ground_step(32.1), 1);
        assert_eq!(ground_step(-0.1), -1);
        assert_ne!(Page { ground: 1, ..page(2, 0) }, page(2, 0));
    }
}
