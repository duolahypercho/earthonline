//! The Blender leaf and its collider share a rigid transform about the hinge.
use super::House;
use anyhow::{Result, ensure};
use eo_player::world::{CollisionWorld, MovableBox};
use eo_render::scene::{Scene, Vertex};
use glam::{DQuat, DVec2, DVec3, Quat};

struct LeafSpan {
    first: usize,
    closed: Vec<Vertex>,
    /// the leaf as drawn (the door's own copy: the scene's vertices are freed once uploaded).
    live: Vec<Vertex>,
}

pub struct Door {
    hinge: DVec3,
    closed_center: DVec3,
    closed_tip: DVec3,
    closed_yaw: f64,
    half_height: f64,
    half_thickness: f64,
    spans: Vec<LeafSpan>,
    collider: MovableBox,
    fraction: f64,
    opening: bool,
}

fn leaf_range(base: usize, indices: &[u32]) -> Option<std::ops::Range<u32>> {
    let (&first, rest) = indices.split_first()?;
    let (lo, hi) = rest.iter().fold((first, first), |(lo, hi), &i| (lo.min(i), hi.max(i)));
    let base = u32::try_from(base).ok()?;
    Some(base.checked_add(lo)?..base.checked_add(hi)?.checked_add(1)?)
}

impl Door {
    /// Exact spans written by the leaf. Static culling needs their addresses
    /// before upload, without a second copy of the closed vertices.
    pub(crate) fn vertex_ranges(
        house: &House, vertex_base: usize,
    ) -> impl Iterator<Item = (&str, std::ops::Range<u32>)> {
        house.model.parts.iter().filter_map(move |part| {
            let name = &house.model.materials[part.material as usize].name;
            if !house.door.materials.contains(name) {
                return None;
            }
            let start = part.first_index as usize;
            let indices = house.model.indices.get(start..start + part.index_count as usize)?;
            Some((name.as_str(), leaf_range(vertex_base, indices)?))
        })
    }

    /// The leaf's vertices as built (the first vertex of each part and its own), for a door made
    /// after the scene's vertices have gone to the renderer (`World::release_scene_geometry`).
    pub fn rest(house: &House, scene: &Scene, vertex_base: usize) -> Result<Vec<(usize, Vec<Vertex>)>> {
        let spec = &house.door;
        let mut spans = Vec::new();
        let mut found = std::collections::HashSet::new();
        for (name, range) in Self::vertex_ranges(house, vertex_base) {
            found.insert(name);
            let first = range.start as usize;
            spans.push((first, scene.vertices[first..range.end as usize].to_vec()));
        }
        ensure!(
            !spans.is_empty() && found.len() == spec.materials.len(),
            "front door meshes missing from the verified house"
        );
        Ok(spans)
    }

    pub fn new(
        house: &House,
        scene: &Scene,
        vertex_base: usize,
        collision: &mut CollisionWorld,
    ) -> Result<Self> {
        Ok(Self::from_rest(house, Self::rest(house, scene, vertex_base)?, collision))
    }

    pub fn from_rest(house: &House, rest: Vec<(usize, Vec<Vertex>)>, collision: &mut CollisionWorld) -> Self {
        let spec = &house.door;
        let [lo, hi] = spec.bounds;
        let hinge = house.point(spec.hinge[0], spec.hinge[1], spec.hinge[2]);
        let center = house.point(
            (lo[0] + hi[0]) * 0.5,
            (lo[1] + hi[1]) * 0.5,
            (lo[2] + hi[2]) * 0.5,
        );
        let half = DVec3::new(
            (hi[0] - lo[0]) * house.across.length(),
            (hi[1] - lo[1]) * house.height_scale,
            (hi[2] - lo[2]) * house.back.length(),
        ) * 0.5;
        let yaw = -house.across.y.atan2(house.across.x);
        let spans = rest.into_iter().map(|(first, closed)| LeafSpan { first, live: closed.clone(), closed }).collect();
        Self {
            hinge,
            closed_center: center,
            closed_tip: house.point(lo[0], (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5),
            closed_yaw: yaw,
            half_height: half.y,
            half_thickness: half.z,
            spans,
            collider: MovableBox::new(collision, half, center, yaw),
            fraction: 0.,
            opening: false,
        }
    }

    /// (a clip's `house_door`) Start the leaf opening (or shutting), with nobody at it.
    pub fn swing(&mut self, open: bool) {
        self.opening = open;
    }

    fn angle(fraction: f64) -> f64 {
        fraction * fraction * (3. - 2. * fraction) * std::f64::consts::FRAC_PI_2
    }

    fn rotate(&self, point: DVec3, angle: f64) -> DVec3 {
        self.hinge + DQuat::from_rotation_y(angle) * (point - self.hinge)
    }

    pub fn in_reach(&self, feet: DVec3) -> bool {
        let hand = feet + DVec3::Y;
        hand.distance(self.rotate(self.closed_tip, Self::angle(self.fraction))) < 2.15
    }

    pub fn toggle(&mut self, feet: DVec3) -> bool {
        if !self.in_reach(feet) {
            return false;
        }
        self.opening = !self.opening;
        true
    }

    pub fn handle(&self) -> (DVec3, &'static str) {
        (self.rotate(self.closed_tip, Self::angle(self.fraction)),
            if self.opening { "Close door" } else { "Open door" })
    }

    pub fn opening_angle(&self) -> f32 {
        Self::angle(self.fraction) as f32
    }

    #[cfg(test)]
    pub fn is_shut(&self) -> bool {
        self.fraction == 0.
    }

    // Nearest point on the swinging leaf in the horizontal plane. Stop the
    // swing against an occupant; allow a reversal that increases clearance.
    fn clearance(&self, feet: DVec3, angle: f64) -> f64 {
        let tip = self.rotate(self.closed_tip, angle) - self.hinge;
        let axis = DVec2::new(tip.x, tip.z);
        let person = DVec2::new(feet.x - self.hinge.x, feet.z - self.hinge.z);
        let t = (person.dot(axis) / axis.length_squared()).clamp(0., 1.);
        (person - axis * t).length()
    }

    pub fn advance(
        &mut self,
        dt: f64,
        feet: DVec3,
        collision: &mut CollisionWorld,
    ) -> bool {
        let delta = dt / 0.45 * if self.opening { 1. } else { -1. };
        let next = (self.fraction + delta).clamp(0., 1.);
        if self.fraction == next {
            return false;
        }
        let angle = Self::angle(next);
        let previous_angle = Self::angle(self.fraction);
        let radial = self.closed_tip - self.hinge;
        let occupant = feet - self.hinge;
        // Check the closest orientation in the whole sweep. A slow frame
        // can otherwise carry the tip past a person between two updates.
        let facing = (radial.z * occupant.x - radial.x * occupant.z)
            .atan2(radial.x * occupant.x + radial.z * occupant.z);
        let nearest = facing.clamp(previous_angle.min(angle), previous_angle.max(angle));
        let clearance = self.clearance(feet, nearest);
        if feet.y < self.closed_center.y + self.half_height
            && feet.y + 1.8 > self.hinge.y
            && clearance < eo_player::tuning::capsule::RADIUS_M + self.half_thickness + 0.015
            && clearance + 0.0001 < self.clearance(feet, previous_angle)
        {
            return false;
        }
        self.fraction = next;
        self.collider.move_to(
            collision,
            self.rotate(self.closed_center, angle),
            self.closed_yaw + angle,
        );
        let rotation = Quat::from_rotation_y(angle as f32);
        let pivot = self.hinge.as_vec3();
        for span in &mut self.spans {
            for (live, rest) in span.live.iter_mut().zip(&span.closed) {
                *live = *rest;
                if next != 0. {
                    live.pos =
                        (pivot + rotation * (glam::Vec3::from_array(rest.pos) - pivot)).to_array();
                    live.normal = (rest.normal & 0xff00_0000)
                        | eo_assets::glb::pack_normal(
                            rotation * eo_assets::glb::unpack_normal(rest.normal),
                        );
                }
            }
        }
        true
    }

    pub fn upload(&self, r: &eo_render::Renderer, q: &eo_render::wgpu::Queue) {
        for span in &self.spans {
            r.write_moved(q, span.first as u32, &span.live);
        }
    }
}

#[test]
fn nanite_house_leaf_tracks_the_entire_upload_span() {
    assert_eq!(leaf_range(12, &[9, 5, 2, 9, 8, 4]), Some(14..22));
    assert_eq!(leaf_range(0, &[0, 0, 0]), Some(0..1));
    assert_eq!(leaf_range(1, &[]), None);
    assert_eq!(leaf_range(1, &[u32::MAX]), None);
    assert_eq!(leaf_range(0, &[u32::MAX]), None);
}
