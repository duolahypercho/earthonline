//! Opt-in fallback for a legal turn where a single circular fillet cannot fit
//! both tangents. Only a drawn carriageway can authorize the fallback.
use super::{Lane, PavementPatch, VehicleEnvelope};
use crate::consts::TURN_MAX_ANGLE;
use crate::geom::{self, Movement, Plan, PlanKind};

#[derive(Debug)]
pub struct MeasuredTurns {
    pavement: PavementPatch,
    envelope: VehicleEnvelope,
    height: f64,
    rear_axle_offset: f64,
    minimum_radius: f64,
}

impl MeasuredTurns {
    /// One at-grade carriageway surface in world XYZ. The axle setback is
    /// measured from the centre of the body, positive towards the rear.
    pub fn new(
        drawn: &[[[f32; 3]; 3]],
        [length, width, height]: [f64; 3],
        rear_axle_offset: f64,
        wheelbase: f64,
        steering_lock: f64,
    ) -> Option<Self> {
        if !(height.is_finite() && height > 0.0)
            || !(0.0..length / 2.0).contains(&rear_axle_offset)
            || !(0.0..=length / 2.0 + rear_axle_offset).contains(&wheelbase)
            || wheelbase == 0.0
            || !(0.0..std::f64::consts::FRAC_PI_2).contains(&steering_lock)
            || steering_lock == 0.0
        {
            return None;
        }
        Some(Self {
            pavement: PavementPatch::from_drawn(drawn)?,
            envelope: VehicleEnvelope::new(length, width)?,
            height,
            rear_axle_offset,
            minimum_radius: wheelbase / steering_lock.tan(),
        })
    }

    pub(super) fn accepts(&self, envelope: &crate::contract::VehicleEnvelope) -> bool {
        envelope.fits(
            self.envelope.length,
            self.envelope.width,
            self.height,
            self.minimum_radius,
        )
    }

    pub(super) fn matches_surface(&self, arc: &crate::contract::TurnArc) -> bool {
        // The supplied triangles must be the same at-grade run as both
        // surveyed lane mouths, not a deck with the same XZ projection.
        let Some(first) = arc.points_3d.first() else {
            return false;
        };
        let Some(last) = arc.points_3d.last() else {
            return false;
        };
        [first, last].into_iter().all(|&[x, y, z]| {
            self.pavement
                .height_at([x, z])
                .is_some_and(|actual| (actual - y).abs() <= 0.20)
        })
    }

    pub(super) fn fit(
        &self,
        from: &Lane,
        to: &Lane,
        movement: Movement,
        rejected: &Plan,
    ) -> Option<(Plan, VehicleEnvelope)> {
        if !matches!(movement, Movement::Left | Movement::Right)
            || rejected.kind != PlanKind::Line
            || rejected.drivable()
            || rejected.theta.abs() >= TURN_MAX_ANGLE
            || from.level != 0
            || to.level != 0
            || !from.fits_vehicle(self.envelope.length, self.envelope.width)
            || !to.fits_vehicle(self.envelope.length, self.envelope.width)
        {
            return None;
        }
        let plan = geom::tangent_turn(&from.pts, &to.pts, rejected)?;
        if plan.radius < self.minimum_radius || !self.supported(&plan) {
            return None;
        }
        Some((plan, self.envelope))
    }

    fn supported(&self, plan: &Plan) -> bool {
        // Check the whole swept body, including the region between the
        // simulator's centre pose and the rear-axle reference. The body
        // rectangle also encloses the wheel tracks. Sampling is a gate,
        // not a substitute for an independent continuous footprint check.
        const STEP: f64 = 0.20;
        let half_length = self.envelope.length / 2.0;
        let half_width = self.envelope.width / 2.0;
        let nose = half_length + self.rear_axle_offset;
        let n = (plan.arc_len / STEP).ceil() as usize;
        let rows = ((nose + half_length) / STEP).ceil() as usize;
        let cols = (2.0 * half_width / STEP).ceil() as usize;
        let mut previous = None;
        for i in 0..=n {
            let (x, z, yaw) = plan.pose_at(plan.arc_len * i as f64 / n as f64);
            let (dx, dz) = yaw.sin_cos();
            if let Some(prior) = previous {
                let change = geom::wrap_pi(yaw - prior);
                if change * plan.theta < -1e-9
                    || change.abs() > plan.arc_len / n as f64 / self.minimum_radius
                {
                    return false;
                }
            }
            previous = Some(yaw);
            for row in 0..=rows {
                let along = -half_length + (nose + half_length) * row as f64 / rows as f64;
                for col in 0..=cols {
                    let across = -half_width + 2.0 * half_width * col as f64 / cols as f64;
                    let at = [x + dx * along + dz * across, z + dz * along - dx * across];
                    if self.pavement.height_at(at).is_none() {
                        return false;
                    }
                }
            }
        }
        true
    }
}
