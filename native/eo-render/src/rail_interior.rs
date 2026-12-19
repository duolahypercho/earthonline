//! Shared interior table and practical lamps for the rail network.
//! Only the closest fitted carriage and the station rooms near the camera
//! need slots. Work in the same frame of reference as the rendered instance.
use crate::interior_volumes::{
    IV_DEPTH_HAZE, IV_MICRO_AO, IV_SEAL_SKY, IV_SEAL_SUN, IV_TUBE_SPEC, InteriorVolume as Volume,
    MAX_INTERIOR_VOLUMES,
};
use crate::shop_lights::{GpuShopLight as Light, INTERIOR_TUBE_Z_KIND, interior_practical};
use eo_agents::GpuAgent;
use glam::{Quat, Vec3};

// One car has at most 40 tubes (two decks, two banks of ten). The 48 m
// underground gather can also see the platforms on both sides and a mezzanine.
pub(crate) const LIGHT_SLOTS: usize = 128;

#[derive(Clone, Copy)]
pub(crate) struct Cabin {
    origin: Vec3,
    rot: Quat,
    width: f32,
    length: f32,
    floor: f32,
    roof: f32,
    bank: f32,
    strip: f32,
    upper: bool,
}

impl Cabin {
    pub(crate) fn of(car: &GpuAgent) -> Self {
        // Inner half extents, rail-top deck heights and light centres from
        // build_trains.py. Keep the containment test identical to ag_rail_inside.
        let fleet = (car.clip >> 10) & 3;
        let (width, length, floor, roof, bank, strip) = match fleet {
            1 => (1.19, 9.33, 0.8636, 3.15, 0.689, 3.0531),
            2 => (1.36, 12.56, 0.55, 4.72, 0.872, 2.5665),
            _ => (1.40, 10.22, 0.9906, 3.35, 0.9795, 3.2481),
        };
        Self {
            origin: car.pos.into(),
            rot: Quat::from_array(car.rot),
            width,
            length,
            floor,
            roof,
            bank,
            strip,
            upper: fleet == 2,
        }
    }

    fn local(&self, eye: Vec3) -> Vec3 {
        self.rot.conjugate() * (eye - self.origin)
    }

    pub(crate) fn contains(&self, eye: Vec3) -> bool {
        let p = self.local(eye);
        p.x.abs() < self.width && p.y >= self.floor && p.y < self.roof && p.z.abs() < self.length
    }

    pub(crate) fn nearest(cars: &[GpuAgent], eye: Vec3) -> Option<Self> {
        cars.iter()
            .filter(|car| car.clip & 512 != 0)
            .map(Self::of)
            .filter_map(|c| {
                let p = c.local(eye);
                let outside = Vec3::new(
                    (p.x.abs() - c.width).max(0.),
                    (c.floor - p.y).max(p.y - c.roof).max(0.),
                    (p.z.abs() - c.length).max(0.),
                );
                let d = outside.length_squared();
                // Keep light in the doorway as the camera crosses the sill.
                (d < 12. * 12.).then_some((d, c))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, car)| car)
    }

    fn volume(&self) -> Option<Volume> {
        let x = self.rot * Vec3::X;
        let z = self.rot * Vec3::Z;
        let corner = self.origin - x * self.width - z * self.length;
        // The shared volumes have horizontal floors. Enclose the low end
        // and the high end of the car on a grade, without widening it.
        let rise = x.y.abs() * self.width + z.y.abs() * self.length;
        let up = (self.rot * Vec3::Y).y;
        let xz = |a: Vec3| [a.x as f64, a.z as f64];
        Volume::from_basis(
            xz(corner),
            xz(x),
            xz(z),
            [2. * self.width as f64, 2. * self.length as f64],
            (self.origin.y + self.floor * up - rise - 0.04) as f64,
            (self.origin.y + self.roof * up + rise + 0.04) as f64,
            IV_SEAL_SKY | IV_SEAL_SUN | IV_MICRO_AO | IV_TUBE_SPEC | IV_DEPTH_HAZE,
        )
        .map(|v| {
            v.with_portal_fade(0.08)
                .with_ambient_floor([1., 0.926, 0.821], 0.37)
                .with_haze([0.115, 0.107, 0.099], 0.0012)
        })
    }

    fn tubes(&self, eye: Vec3, dest: &mut Vec<Light>) {
        // iv_tube_axis applies this volume's inverse basis. The banks run
        // along local Z even as a bend carries the train through 45 degrees.
        let kind = INTERIOR_TUBE_Z_KIND;
        let facing = self.rot * -Vec3::Y;
        let run = self.length - 0.90;
        let count = if self.upper { 10 } else { 8 };
        let pitch = 2. * run / count as f32;
        let p = self.local(eye);
        let nearest = (((p.z + run) / pitch).floor() as i32).clamp(0, count - 1);
        for deck in 0..=self.upper as i32 {
            let h = if deck == 0 { self.strip } else { 4.6165 };
            let active = !self.upper || (p.y > 2.60) == (deck == 1);
            for i in 0..count {
                let z = -run + (i as f32 + 0.5) * pitch;
                for side in [-1., 1.] {
                    let pos = self.origin + self.rot * Vec3::new(side * self.bank, h - 0.055, z);
                    let key = i == nearest && active;
                    dest.push(interior_practical(
                        pos.into(),
                        facing.into(),
                        [1.042, 0.996, 0.909],
                        42.,
                        3.15,
                        0.46 * pitch,
                        kind,
                        key,
                    ));
                }
            }
        }
    }
}

fn room_distance(v: &Volume, eye: Vec3) -> f32 {
    let [x, z] = v.world_to_local([eye.x, eye.z]);
    let [_, _, w, d] = v.origin_extent;
    let [min, max, ..] = v.y_bounds_flags;
    let gap = |a: f32, lo: f32, hi: f32| (lo - a).max(a - hi).max(0.);
    Vec3::new(gap(x, 0., w), gap(eye.y, min, max), gap(z, 0., d)).length_squared()
}

#[derive(Default)]
pub(crate) struct Rooms {
    base: Vec<Volume>,
    pub active: Vec<Volume>,
    pub stations: Vec<Volume>,
    pub fixtures: Vec<Light>,
    pub lights: Vec<Light>,
    next: Vec<Volume>,
    nearby: Vec<(f32, usize)>,
    bores: Vec<(f32, Volume, Light)>,
    pub rail_rooms: usize,
}

impl Rooms {
    pub(crate) fn clear_bores(&mut self) {
        self.bores.clear();
    }

    /// Use only the bore modules the camera can see. Their transforms
    /// already contain the surveyed bend, grade, side and length.
    pub(crate) fn collect_bores(&mut self, eye: Vec3, segments: &[(GpuAgent, bool)]) {
        self.bores.clear();
        for (segment, tall) in segments {
            let centre = Vec3::from(segment.pos);
            let d2 = centre.distance_squared(eye);
            if d2 > 25. * 25. {
                continue;
            }
            let q = Quat::from_array(segment.rot);
            let x = q * Vec3::X;
            let z = q * Vec3::Z;
            let run = segment.steer * 4.;
            let corner = centre - x * 2.30 - z * run;
            let rise = run * z.y.abs();
            let xz = |v: Vec3| [v.x as f64, v.z as f64];
            // Keep the car first in the table. Its indoor meter and
            // gloss probe have precedence at the faces of the windows.
            let Some(room) = Volume::from_basis(
                xz(corner),
                xz(x),
                xz(z),
                [4.60, (2. * run) as f64],
                (centre.y - 0.20 - rise) as f64,
                (centre.y + if *tall { 6.48 } else { 4.93 } + rise) as f64,
                IV_SEAL_SKY | IV_SEAL_SUN | IV_TUBE_SPEC | IV_DEPTH_HAZE,
            ) else {
                continue;
            };
            let volume = room
                .with_portal_fade(0.045)
                .with_ambient_floor([0.56, 0.53, 0.49], 0.013)
                .with_haze([0.031, 0.027, 0.024], 0.002);
            // rail_geometry::tunnel places the 1.19 m lamp on the
            // left haunch. Emit just outside the lens, toward the rail.
            let p = centre + q * Vec3::new(-2.137, 2.24, 0.);
            let light = interior_practical(
                p.into(),
                (q * Vec3::new(0.8, -0.6, 0.)).into(),
                [1.119, 0.989, 0.758],
                19.5 * segment.steer.min(1.),
                3.23,
                0.595 * segment.steer,
                INTERIOR_TUBE_Z_KIND,
                false,
            );
            self.bores.push((d2, volume, light));
        }
        self.bores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    }

    pub fn set_base(&mut self, rooms: Vec<Volume>) {
        self.active.clone_from(&rooms);
        self.base = rooms;
        self.rail_rooms = 0;
    }

    pub fn select(
        &mut self,
        eye: Vec3,
        cabin: Option<Cabin>,
        enabled: bool,
        legacy: Option<Volume>,
        view_proj: Option<glam::Mat4>,
    ) -> bool {
        self.lights.clear();
        self.next.clear();
        // A full registration list is not a full GPU table. Only borrow
        // slots the shared city cull would reject for this same camera.
        // Without a current view every permanent room stays reserved.
        const MAX_RAIL_ROOMS: usize = 1 + 8 + 4;
        let mut culled = 0u64;
        if enabled
            && self.base.len() + MAX_RAIL_ROOMS > MAX_INTERIOR_VOLUMES
            && let Some(view) = view_proj
        {
            let planes = crate::frustum_planes(view);
            for (i, v) in self.base.iter().enumerate() {
                if !v.visible_from(eye, &planes) {
                    culled |= 1u64 << i;
                }
            }
        }
        let reserved = self.base.len() - culled.count_ones() as usize;
        let available = MAX_INTERIOR_VOLUMES.saturating_sub(reserved);
        if enabled && available > 0 {
            if let Some(c) = cabin
                && let Some(v) = c.volume()
            {
                // iv_eval resolves equal weights in favour of the first
                // room. The carriage wins over the station at the sill.
                self.next.push(v);
                c.tubes(eye, &mut self.lights);
            }
            // Preserve up to four slots for platform halls at the portal.
            let capacity = (available - self.next.len()).min(8);
            for &(_, room, light) in self.bores.iter().take(capacity) {
                self.next.push(room);
                self.lights.push(light);
            }
            self.nearby.clear();
            for (id, v) in self.stations.iter().enumerate() {
                let d = room_distance(v, eye);
                if d < 180. * 180. {
                    self.nearby.push((d, id));
                }
            }
            self.nearby
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let take = (available - self.next.len()).min(4);
            for &(_, id) in self.nearby.iter().take(take) {
                self.next.push(self.stations[id]);
            }
            if take > 0 && !self.nearby.is_empty() {
                let n = self.lights.len();
                for &p in &self.fixtures {
                    let delta = Vec3::from_array(p.pos) - eye;
                    if delta.y.abs() < 10.5 && delta.length_squared() < 48. * 48. {
                        self.lights.push(p);
                    }
                }
                if self.lights.len() > LIGHT_SLOTS {
                    self.lights[n..].sort_unstable_by(|a, b| {
                        let dist = |p: &Light| Vec3::from_array(p.pos).distance_squared(eye);
                        dist(a).total_cmp(&dist(b))
                    });
                    self.lights.truncate(LIGHT_SLOTS);
                }
            }
        }
        if self.next.is_empty() && self.rail_rooms == 0 {
            return false;
        }
        self.rail_rooms = self.next.len();
        if self.base.is_empty() && self.rail_rooms > 0 {
            self.next.extend(legacy);
        }
        let mut omit = (self.next.len() + self.base.len()).saturating_sub(MAX_INTERIOR_VOLUMES);
        if self.rail_rooms == 0 || omit == 0 {
            self.next.extend_from_slice(&self.base);
        } else {
            for (i, &room) in self.base.iter().enumerate() {
                if omit > 0 && culled & (1u64 << i) != 0 {
                    omit -= 1;
                } else {
                    self.next.push(room);
                }
            }
            debug_assert_eq!(omit, 0);
        }
        // A larger static registry, when present, gets its own final
        // visibility cap. A combined rail table always fits directly.
        debug_assert!(self.rail_rooms == 0 || self.next.len() <= MAX_INTERIOR_VOLUMES);
        if self.next == self.active {
            return false;
        }
        std::mem::swap(&mut self.active, &mut self.next);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_agents::rail::{CABIN_LIGHT, CAR};

    fn train(tier: u32, origin: Vec3) -> GpuAgent {
        GpuAgent {
            pos: origin.into(),
            rot: (Quat::from_rotation_y(0.77) * Quat::from_rotation_x(-0.026)).into(),
            clip: CAR | CABIN_LIGHT | (tier << 10),
            scale: 1.,
            ..Default::default()
        }
    }

    #[test]
    fn cabin_follows_the_body_and_retains_lamp_banks_on_grades() {
        let origin = Vec3::new(1598., -14.2, 3009.);
        for (tier, count) in [(0, 16), (1, 16), (2, 40)] {
            let mut rooms = Rooms::default();
            let car = train(tier, origin);
            let q = Quat::from_array(car.rot);
            let eye = origin + q * Vec3::new(0.19, if tier == 2 { 4.05 } else { 2.40 }, -3.);
            let next = train(tier, origin + q * Vec3::Z * 28.);
            let turned = GpuAgent {
                rot: Quat::from_rotation_y(1.27).into(),
                ..car
            };
            let mut on_bend = vec![];
            Cabin::of(&turned).tubes(eye, &mut on_bend);
            assert!(
                on_bend
                    .iter()
                    .all(|l| l.kind & 0xffff == INTERIOR_TUBE_Z_KIND)
            );
            let c = Cabin::nearest(&[next, car], eye).expect("camera car");
            assert!(c.contains(eye));
            assert!(rooms.select(eye, Some(c), true, None, None));
            assert_eq!(rooms.rail_rooms, 1);
            let v = rooms.active[0];
            assert!(v.contains(eye.into()));
            assert!(!v.contains((eye + q * Vec3::X * 2.).into()));
            assert_eq!(v.eval_seals(eye.into()), (1., 1.));
            assert_eq!(rooms.lights.len(), count);
            assert_eq!(
                rooms
                    .lights
                    .iter()
                    .filter(|l| crate::shop_lights::is_shadowed_interior(l))
                    .count(),
                2
            );
            for l in &rooms.lights {
                assert!(v.contains(l.pos));
                assert_eq!(l.kind & 0xffff, INTERIOR_TUBE_Z_KIND);
                let p = c.local(l.pos.into());
                assert!((p.x.abs() - c.bank).abs() < 0.001);
                assert!((q.conjugate() * Vec3::from(l.dir) + Vec3::Y).length() < 1e-4);
            }
            assert!(!rooms.select(eye, Some(c), true, None, None));
            let shift = q * Vec3::Z * 31.;
            let moved = Cabin::of(&train(tier, origin + shift));
            // The table still contains one record. Its transform, probes and
            // lamp positions must advance without waiting for a count change.
            assert!(rooms.select(eye + shift, Some(moved), true, None, None));
            assert!(!rooms.active[0].contains(eye.into()));
            assert!(rooms.active[0].contains((eye + shift).into()));
            assert!(rooms.select(eye + shift, Some(moved), false, None, None));
            assert!(rooms.active.is_empty() && rooms.lights.is_empty());
        }
    }

    #[test]
    fn rail_bore_light_stays_on_the_fitted_side_and_exits_at_the_portal() {
        let eye = Vec3::new(96., -12., 113.);
        let q = Quat::from_rotation_y(1.12) * Quat::from_rotation_x(0.048);
        let centre = eye - Vec3::Y * 2.;
        let module = GpuAgent {
            pos: centre.into(),
            rot: q.into(),
            steer: 0.76,
            ..Default::default()
        };
        let mut r = Rooms::default();
        let mut other = module;
        other.pos = (centre + Vec3::Z * 55.).into();
        r.collect_bores(eye, &[(other, true), (module, false)]);
        assert!(r.select(eye, None, true, None, None));
        assert_eq!(r.rail_rooms, 1);
        assert!(r.active[0].contains(eye.into()));
        assert!(!r.active[0].contains((eye + q * Vec3::Z * 4.).into()));
        assert_eq!(r.lights.len(), 1);
        let l = r.lights[0];
        assert!((Vec3::from(l.pos) - (centre + q * Vec3::new(-2.137, 2.24, 0.))).length() < 0.001);
        assert!((l.area - 0.595 * module.steer).abs() < 1.0e-4);
        assert!(!crate::shop_lights::is_shadowed_interior(&l));
        r.clear_bores();
        assert!(r.select(eye, None, true, None, None));
        assert!(r.lights.is_empty() && r.active.is_empty());
    }

    #[test]
    fn rail_car_borrows_only_culled_slots_and_restores_the_same_city_table() {
        let eye = Vec3::Y * 2.;
        let view = crate::Camera::new(eye, 0., 0., 1.5).view_proj();
        let c = Cabin::of(&train(0, Vec3::ZERO));
        let room = |pos| Cabin::of(&train(0, pos)).volume().unwrap();
        let near = room(Vec3::Z * 400.); // behind us but needed by lighting rays
        let seen = room(-Vec3::Z * 990.);
        let away = room(Vec3::Z * 1200.);
        let mut r = Rooms::default();
        r.stations.push(room(Vec3::X * 8.));
        r.collect_bores(
            eye,
            &[(
                GpuAgent {
                    rot: Quat::IDENTITY.into(),
                    steer: 1.,
                    ..Default::default()
                },
                false,
            )],
        );
        // Exercise both a full 32-record GPU table and more CPU
        // registrations than GPU slots (the combined city).
        for count in [MAX_INTERIOR_VOLUMES, 38, u64::BITS as usize] {
            let mut city = vec![away; count];
            city[1] = seen;
            city[count - 1] = near;
            r.set_base(city.clone());
            assert!(r.select(eye, Some(c), true, None, Some(view)));
            assert_eq!(r.rail_rooms, 3);
            assert_eq!(r.lights.len(), 17);
            assert_eq!(r.active.len(), MAX_INTERIOR_VOLUMES);
            assert!(r.active[0].contains(eye.into()));
            assert!(r.active.contains(&near) && r.active.contains(&seen));
            assert_eq!(r.base, city);
            assert!(!r.select(eye, Some(c), true, None, Some(view)));
            assert!(r.select(eye, Some(c), false, None, Some(view)));
            assert_eq!(r.active, city);
            assert!(r.lights.is_empty());
        }
        // A fully occupied neighbourhood is still reserved, even with a camera.
        r.set_base(vec![near; MAX_INTERIOR_VOLUMES]);
        assert!(!r.select(eye, Some(c), true, None, Some(view)));
        assert_eq!(r.active, r.base);
        assert!(r.lights.is_empty());
    }

    #[test]
    fn source_tables_survive_streaming_and_never_evict_an_existing_room() {
        let c = Cabin::of(&train(0, Vec3::ZERO));
        let station = c.volume().unwrap();
        let base = Cabin::of(&train(0, Vec3::splat(1100.))).volume().unwrap();
        let mut r = Rooms::default();
        r.stations.push(station);
        let eye = Vec3::Y * 2.;
        for _ in 0..12 {
            c.tubes(eye, &mut r.fixtures);
        }
        r.set_base(vec![base; MAX_INTERIOR_VOLUMES]);
        assert!(!r.select(eye, Some(c), true, None, None));
        assert_eq!(r.active, r.base);
        assert!(r.lights.is_empty());
        r.set_base(vec![base; MAX_INTERIOR_VOLUMES - 1]);
        assert!(r.select(eye, Some(c), true, None, None));
        assert_eq!(r.active.len(), MAX_INTERIOR_VOLUMES);
        assert_eq!(&r.active[1..], &r.base);
        assert_eq!(r.lights.len(), 16);
        r.set_base(vec![base]);
        assert!(r.select(eye, Some(c), true, None, None));
        assert_eq!(r.rail_rooms, 2);
        assert_eq!(r.lights.len(), LIGHT_SLOTS);
        assert!(r.select(eye + Vec3::Z * 500., None, true, None, None));
        assert_eq!(r.active, vec![base]);
        assert!(r.lights.is_empty());
    }
}
