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
