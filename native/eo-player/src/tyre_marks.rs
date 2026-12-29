//! (`--tyre-marks`; off by default) What sliding, spinning and locked tyres leave behind: rubber
//! on the road, smoke off it and dust off loose ground, by the energy each contact patch turns
//! to heat. The numbers only: nothing here draws. Both pools are fixed rings, so a long slide
//! overwrites the oldest and no frame allocates.

use crate::vehicle::Vehicle;
use crate::world::{CollisionWorld, layer};
use glam::DVec3;

/// Rubber segments kept, and smoke and dust puffs alive at once.
pub const MARKS: usize = 2048;
pub const PUFFS: usize = 256;
/// Sliding power at one patch (W) where rubber starts to show, where it is solid black, and
/// where the tyre smokes; loose ground throws dust far sooner. Estimates, chosen so a tyre in
/// its grip leaves nothing: a corner at 0.6 g with 2 degrees of slip is under 3 kW a wheel.
pub const MARK_W: [f64; 2] = [6_000.0, 30_000.0];
pub const SMOKE_W: f64 = 18_000.0;
pub const DUST_W: f64 = 1_500.0;
/// A puff's life, s.
pub const PUFF_S: f32 = 1.6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PuffKind {
    Smoke,
    Dust,
}

/// One piece of rubber from where the patch was to where it is.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub from: DVec3,
    pub to: DVec3,
    pub normal: DVec3,
    pub width_m: f32,
    /// 0..1.
    pub dark: f32,
    /// [`TyreMarks::clock_s`] when it was laid.
    pub born_s: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Puff {
    pub at: DVec3,
    pub kind: PuffKind,
    /// 0..1.
    pub strength: f32,
    pub age_s: f32,
}

#[derive(Debug, Default)]
pub struct TyreMarks {
    marks: Vec<Mark>,
    next_mark: usize,
    puffs: Vec<Puff>,
    next_puff: usize,
    /// Each wheel's last marking place, by car and wheel.
    last: Vec<[Option<DVec3>; 4]>,
    clock_s: f64,
}

fn put<T>(ring: &mut Vec<T>, next: &mut usize, cap: usize, item: T) {
    if ring.len() < cap {
        ring.push(item);
    } else {
        ring[*next] = item;
    }
    *next = (*next + 1) % cap;
}

impl TyreMarks {
    pub fn marks(&self) -> &[Mark] {
        &self.marks
    }

    pub fn puffs(&self) -> &[Puff] {
        &self.puffs
    }

    /// The seconds stepped or settled so far.
    pub fn clock_s(&self) -> f64 {
        self.clock_s
    }

    /// Time passes with no car driven: the puffs thin, the marks age.
    pub fn settle(&mut self, dt: f64) {
        self.clock_s += dt;
        self.last.clear();
        for p in &mut self.puffs {
            p.age_s = (p.age_s + dt as f32).min(PUFF_S);
        }
    }

    /// After a step of `dt`: age the puffs and add what driven car `index`'s wheels did. `wet`
    /// (0..1) takes the rubber and the dust away and leaves spray to the weather.
    pub fn step(&mut self, world: &CollisionWorld, index: usize, car: &Vehicle, wet: f64, dt: f64) {
        if self.last.len() <= index {
            self.last.resize(index + 1, [None; 4]);
        }
        let telemetry = car.telemetry(world);
        let speed = telemetry.speed_mps.abs();
        let width = car.car_width_tyre_m();
        for (i, (wheel, contact)) in telemetry.wheels.iter().zip(car.controller.wheels()).enumerate() {
            let hit = contact.raycast_info();
            if !wheel.on_ground || !hit.is_in_contact {
                self.last[index][i] = None;
                continue;
            }
            // The patch slides by its spin or lock along the wheel and by its slip angle across it.
            let across = speed * wheel.slip_angle_rad.sin().abs();
            let sliding = wheel.slip_mps.hypot(across);
            let power = wheel.load_n * car.spec.tyre_friction * sliding;
            let loose = hit.ground_object.is_some_and(|c| {
                world.physics.colliders.get(c).is_some_and(|c| c.parent().is_none() && !c.collision_groups().memberships.contains(layer::STREET))
            });
            let p = hit.contact_point_ws;
            let at = DVec3::new(p.x.into(), p.y.into(), p.z.into());
            let dry = (1.0 - wet).clamp(0.0, 1.0);
            let [from_w, to_w] = MARK_W;
            if !loose && power > from_w && dry > 0.5 {
                if let Some(from) = self.last[index][i].filter(|f| f.distance(at) > 0.05 && f.distance(at) < 3.0) {
                    let n = hit.contact_normal_ws;
                    let dark = (((power - from_w) / (to_w - from_w)).clamp(0.0, 1.0) * dry) as f32;
                    put(&mut self.marks, &mut self.next_mark, MARKS, Mark { from, to: at, normal: DVec3::new(n.x.into(), n.y.into(), n.z.into()), width_m: width as f32, dark, born_s: self.clock_s });
                    self.last[index][i] = Some(at);
                } else if self.last[index][i].is_none_or(|f| f.distance(at) >= 3.0) {
                    self.last[index][i] = Some(at);
                }
            } else {
                self.last[index][i] = None;
            }
            // A loose surface gives dust while it is merely driven on fast; rubber only smokes sliding.
            let puff = if loose {
                let thrown = power + wheel.load_n * 0.05 * speed;
                (thrown > DUST_W && dry > 0.5).then(|| (PuffKind::Dust, (thrown / (8.0 * DUST_W)).min(1.0)))
            } else {
                (power > SMOKE_W && dry > 0.5).then(|| (PuffKind::Smoke, ((power - SMOKE_W) / (3.0 * SMOKE_W)).min(1.0)))
            };
            if let Some((kind, strength)) = puff {
                put(&mut self.puffs, &mut self.next_puff, PUFFS, Puff { at, kind, strength: strength as f32, age_s: 0.0 });
            }
        }
        self.clock_s += dt;
        for p in &mut self.puffs {
            p.age_s = (p.age_s + dt as f32).min(PUFF_S);
        }
    }
}
