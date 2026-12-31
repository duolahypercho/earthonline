//! Keep the walking side of generated far-side masts passable. Re-seat
//! the whole support, keeping both lenses over their original lanes.
use super::{
    P2, Rulebook, SpatialTriGrid, SurfaceTag, add, dist, game_xz_to_blender_xy, normalize, scale,
    sub,
};
use anyhow::Result;
use eo_data::street_contract::SignalHeadSpec;

fn proposal(available: f64, road_side: f64, target: f64, setback: f64, base: f64) -> Option<f64> {
    let shift = target + base - available;
    (shift > 0. && road_side - shift >= setback).then_some(shift)
}

pub fn fit(
    heads: &mut [SignalHeadSpec],
    origin: [f64; 3],
    path: &[P2],
    rule: &Rulebook,
    grid: &SpatialTriGrid,
    occupied: &[(P2, f64)],
    valid: &impl Fn(P2, f64, f64) -> Option<(f64, P2)>,
) -> Result<()> {
    let clear = rule.sidewalk_throughway_default()?;
    let setback = rule.signal_lateral_offset()?;
    // Includes the flared pedestal, anchor bolts and the base keep-out
    // used for other furniture, not just the 110 mm shaft radius.
    let base = 0.30;
    let mut done = vec![false; heads.len()];
    for i in 0..heads.len() {
        if done[i] || heads[i].arm_length_m <= 0.8 {
            continue;
        }
        let pole = heads[i].pole_pos_3d;
        let p = [pole[0], pole[2]];
        let group: Vec<_> = heads
            .iter()
            .enumerate()
            .filter_map(|(idx, h)| {
                (h.junction_id == heads[i].junction_id
                    && h.pole_pos_3d == pole
                    && h.face_yaw_rad == heads[i].face_yaw_rad
                    && h.arm_length_m > 0.8)
                    .then_some(idx)
            })
            .collect();
        for &idx in &group {
            done[idx] = true;
        }
        let Some(&other) = group
            .iter()
            .find(|&&j| heads[j].arm_length_m > heads[i].arm_length_m)
        else {
            continue;
        };
        let lens = |k: usize| [heads[k].head_pos_3d[0], heads[k].head_pos_3d[2]];
        let axis = normalize(sub(lens(other), lens(i)));
        let local = game_xz_to_blender_xy(p, origin);
        let Some(&foot) = path
            .iter()
            .min_by(|a, b| dist(**a, local).total_cmp(&dist(**b, local)))
        else {
            continue;
        };
        let v = sub(foot, local);
        if dist(local, foot) > clear + base
            || v[0] * axis[0] - v[1] * axis[1] >= 0.
            || valid(p, 0.11, 1.5).is_none()
        {
            continue;
        }
        // Measure the connected concrete on both sides of the actual pole.
        // Never use a point beyond a kerb, driveway, verge or ramp.
        let extent = |dir: f64| {
            let mut width = 0.;
            const STEP: f64 = 0.02;
            while width < 2. * clear {
                let test = game_xz_to_blender_xy(add(p, scale(axis, dir * (width + STEP))), origin);
                if !matches!(
                    grid.raycast_down(test[0], test[1], 50.),
                    Some((_, SurfaceTag::Sidewalk))
                ) {
                    break;
                }
                width += STEP;
            }
            width
        };
        let Some(shift) = proposal(extent(-1.), extent(1.), clear, setback, base) else {
            continue;
        };
        let moved = add(p, scale(axis, shift));
        let Some((z, xy)) = valid(moved, base, 1.50) else {
            continue;
        };
        if group
            .iter()
            .any(|&idx| heads[idx].arm_length_m - shift <= 0.8)
            || occupied
                .iter()
                .any(|&(q, r)| dist(q, local) > 0.01 && dist(q, xy) < r + base)
        {
            continue;
        }
        let new_y = origin[1] + z;
        for idx in group {
            let h = &mut heads[idx];
            h.pole_pos_3d = [moved[0], new_y, moved[1]];
            h.arm_length_m -= shift;
            h.head_pos_3d[1] += new_y - pole[1];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_furniture_out_of_road_and_out_of_walk() {
        let step = proposal(1.30, 2.32, 1.829, 0.61, 0.30).unwrap();
        assert!((1.30 + step - 0.30 - 1.829).abs() < 1e-9);
        assert!(2.32 - step > 0.61);
        assert_eq!(proposal(1.30, 0.8, 1.829, 0.61, 0.30), None);
        assert_eq!(proposal(2.30, 2.30, 1.829, 0.61, 0.30), None);
    }
}
