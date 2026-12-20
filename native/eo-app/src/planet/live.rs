//! State reported alongside the presented camera. A queued jump still
//! shows the previous cut until geometry and collision can change together.
use super::{Flight, FlyMode, GeoPos};
use serde_json::{Value, json};

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum View {
    Flight,
    Streaming,
    Walking,
    // Ground-following camera over water or otherwise unsupported terrain.
    Ground,
    City,
    Player,
}

impl super::Cut {
    /// Limit the contact query to the nearest surveyed seat, and to an
    /// explicit live status or capture request. Use the attached collision
    /// world so an authored seat alone cannot imply a supporting surface.
    pub(super) fn seat_status(&self, eye: GeoPos) -> Option<Value> {
        use glam::DVec3;
        let scene = &self.scene;
        let camera = DVec3::from_array(scene.frame.local(eye.ecef()));
        let mut seats = scene.objects.iter()
            .filter(|(p, _)| p.resource.family.as_ref() == super::osm::bench::FAMILY)
            .map(|(p, range)| {
                let at = DVec3::from_array(scene.frame.local(p.anchor.ecef()));
                (camera.distance_squared(at), p, range)
            });
        let (mut d2, mut near, mut indices) = seats.next()?;
        let mut nodes = vec![near.object.key];
        for (distance, p, range) in seats {
            nodes.push(p.object.key);
            if distance < d2 {
                (d2, near, indices) = (distance, p, range);
            }
        }
        let pose = near.in_frame(scene.frame);
        let at = DVec3::from_array(pose.translation);
        let front = DVec3::from_array(pose.basis[2]);
        let down = self.island.as_ref().and_then(|island| {
            let origin = at + DVec3::Y * 0.6 + front * 0.03;
            island.world.raycast(origin, -DVec3::Y, 0.25, eo_player::world::layer::WORLD, None)
                .map(|hit| hit.point.y - at.y)
        });
        Some(json!({
            "resident": nodes.len(), "nodes": nodes,
            "nearest": {
                "source": near.object.source.as_ref(), "id": near.object.key,
                "anchor_llh": [near.anchor.lat(), near.anchor.lon(), near.anchor.height()],
                "distance_m": d2.sqrt(), "front": front.to_array(),
                "triangles": indices.len() / 3,
                "primitives": scene.buildings.primitives.iter().filter(|p| {
                    p.key.source == near.object.source && p.key.object == near.object.key
                }).count(),
                "world_hit_height_m": down
            }
        }))
    }
}

impl Flight {
    pub(crate) fn live_view(&self, fly: &FlyMode) -> View {
        if !fly.on {
            View::Player
        } else if self.jump.is_some() || self.reply.is_some() {
            View::Streaming
        } else if self.eye.is_none() {
            View::City
        } else if self.walker.is_some() {
            View::Walking
        } else if self.grounded {
            View::Ground
        } else {
            View::Flight
        }
    }

    pub(crate) fn live_stops(&self) -> usize {
        self.arrivals.len()
    }

    pub(crate) fn live_status(&self, fly: &FlyMode) -> Value {
        let mut result = json!({"view":self.live_view(fly)});
        if !self.arrivals.is_empty() {
            result["regional_stops"] = json!(self.live_stops());
        }
        if fly.on
            && let (Some(eye), Some(cut)) = (self.eye, self.active.as_ref())
        {
            let llh = |p: GeoPos| [p.lat(), p.lon(), p.height()];
            result["cell"] = json!(format!("{:016x}", cut.focus.raw()));
            result["objects"] = json!(cut.scene.objects.len());
            result["kit_groups"] = json!(cut.scene.buildings.objects.len());
            result["collision"] = json!(cut.island.is_some());
            if let Some(seats) = cut.seat_status(eye) {
                result["surveyed_benches"] = seats;
            }
            result["package_revision"] = json!(cut.package_revision.map(|hash| {
                hash.iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            }));
            result["eye_llh"] = json!(llh(eye));
            result["feet_llh"] = json!(self.walker.as_ref().map(|w| llh(w.position())));
        }
        result
    }
}
