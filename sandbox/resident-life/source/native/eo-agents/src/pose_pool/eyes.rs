// SPDX-License-Identifier: Apache-2.0
//! The optical shader accepts one target for both globes. Recover the
//! fixation from their final axes, after the neck, saccades and joint limits.
use glam::Vec3;

/// Inputs are in the actor's frame, distances in metres. Work relative to
/// the eye midpoint so a large world translation cannot swallow vergence.
pub(super) fn fixation(baseline: Vec3, left: Vec3, right: Vec3) -> Vec3 {
    let sum = left + right;
    let diff = left - right;
    // For unit rays their sum and difference are orthogonal. Project the
    // baseline onto both for the half-difference and mean travel along
    // the two rays. Combine the closest points when the rays are skew.
    let spread = diff.length_squared();
    let mean = baseline.dot(diff);
    let near = 0.25;
    let far = 40.;
    if spread <= 1e-9 || mean <= 0. || !mean.is_finite() {
        return sum.normalize_or(Vec3::Z) * far;
    }
    let depth = (mean / spread).clamp(near, far);
    let shift = baseline.dot(sum) / sum.length_squared().max(1e-6);
    (sum * depth + diff * shift) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imported_globes_share_a_shader_target_after_a_turn() {
        let centre = Vec3::new(0., 1.61, 0.07);
        for separation in [0.055, 0.071] {
            let half = Vec3::X * (separation * 0.5);
            let origins = [centre + half, centre - half];
            for point in [
                Vec3::new(-0.055, 1.55, 0.48),
                Vec3::new(0.42, 1.84, 1.63),
                Vec3::new(-1.44, 1.23, 4.64),
            ] {
                let [left, right] = origins.map(|eye| (point - eye).normalize());
                let next = centre + fixation(origins[1] - origins[0], left, right);
                assert!(point.distance(next) < 1e-4, "{point:?} {next:?}");
                for (i, ray) in [left, right].into_iter().enumerate() {
                    assert!(ray.distance((next - origins[i]).normalize()) < 1e-5);
                }
            }
        }
    }

    #[test]
    fn imported_globes_keep_the_hint_forward_for_unresolved_or_extreme_depths() {
        let baseline = Vec3::NEG_X * 0.062;
        for side in [0., 0.000001, 0.01, -0.00001, -0.55] {
            let left = Vec3::new(side, 0., 1.).normalize();
            let right = Vec3::new(-side, 0., 1.).normalize();
            let aim = fixation(baseline, left, right);
            assert!(aim.is_finite() && (0.20..=40.).contains(&aim.z));
            assert!(aim.x.abs() < 1e-6);
        }
    }
}
