// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! The verified optional source includes every branch and repeated opaque leaf.
//! Keep this check independent of paging, visibility and frame scheduling.
use super::{
    Brick, at,
    deformation::Pose,
    for_each_triangle, group, motion_groups,
    sampling::{Sampling, surfaces},
};
use crate::rigid_vegetation::{
    skeleton::{Skeleton, Transform, Wind},
    source::VerifiedFig,
};
use anyhow::{Context, Result};
use glam::Vec3;
use std::collections::BTreeSet;

fn pose(rows: Transform, p: [f32; 3]) -> [f32; 3] {
    rows.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
}

#[derive(Default)]
struct ErrorSeries {
    center: Vec<f32>,
    hit: Vec<f32>,
}

impl ErrorSeries {
    fn summary(&mut self, pitch: f32) -> serde_json::Value {
        let stats = |v: &mut [f32]| {
            v.sort_unstable_by(f32::total_cmp);
            let n = v.len();
            if n == 0 {
                return serde_json::Value::Null;
            }
            serde_json::json!({
                "count":n,"p50_m":v[(n-1)/2],"p95_m":v[(n*95).div_ceil(100)-1],"max_m":v[n-1],
                "over_half":v.iter().filter(|&&d|d>pitch*0.5).count(),
                "over_full":v.iter().filter(|&&d|d>pitch).count()
            })
        };
        serde_json::json!({"center":stats(&mut self.center),"hit":stats(&mut self.hit)})
    }
}

fn sampled_point(t: &super::Triangle, s: &super::sampling::SurfaceVoxel) -> [f32; 3] {
    t.positions
        .into_iter()
        .zip(s.weights())
        .fold(Vec3::ZERO, |v, (p, w)| v + Vec3::from(p) * w)
        .to_array()
}

#[test]
#[ignore = "requires the verified optional vegetation set"]
fn compact_fig_samples_real_surfaces_and_reprojects_both_poses() -> Result<()> {
    verify_motion(false)
}

#[test]
#[ignore = "requires the verified optional vegetation set"]
fn physical_fig_preserves_current_and_previous_joint_at_every_hit() -> Result<()> {
    verify_motion(true)
}

fn verify_motion(physical: bool) -> Result<()> {
    let fig = VerifiedFig::load()?.context("missing verified fig")?;
    let mut faces = Vec::with_capacity(640_436);
    for_each_triangle(&fig, |t| {
        faces.push(t);
        Ok(())
    })?;
    assert_eq!(faces.len(), 640_436);
    let pitch = 0.125;
    let samples = surfaces(
        &faces,
        Sampling {
            pitch_m: pitch,
            rays: 16,
            backup_cells: 0.,
            entry_budget: 8_000_000,
        },
    )?;
    let mut materials = [0_usize; 6];
    let mut joints = BTreeSet::new();
    let mut cells = BTreeSet::new();
    let mut one = 0;
    let mut one_wide = 0;
    let mut planar = 0;
    let mut planar_wide = 0;
    let mut hits = 0;
    let mut mixed = 0;
    let mut max_cell_error = 0f32;
    for s in &samples {
        let t = &faces[s.source_triangle as usize];
        assert_eq!(t.source_triangle, s.source_triangle);
        assert!(cells.insert(s.cell.position));
        assert_eq!(s.cell.material, t.material);
        materials[t.material as usize] += 1;
        joints.insert(s.cell.bone);
        let [a, b] = s.barycentric;
        assert!(u32::from(a) + u32::from(b) <= 65535);
        let weights = s.weights();
        let corner = (0..3)
            .max_by(|&i, &j| weights[i].total_cmp(&weights[j]))
            .unwrap();
        assert_eq!(s.cell.bone, t.joints[corner]);
        mixed += usize::from(t.joints.iter().any(|j| *j != t.joints[0]));
        let (model, streams) = if t.prototype.is_some() {
            (fig.leaves.model(), &fig.leaf_streams)
        } else {
            (fig.wood.model(), &fig.wood_streams)
        };
        let mut point = Vec3::ZERO;
        for (k, w) in weights.into_iter().enumerate() {
            let v = t.vertices[k] as usize;
            assert!(
                model.uv0[v]
                    .iter()
                    .chain(&streams.uv1[v])
                    .chain(&streams.tangents[v])
                    .chain(&streams.colors[v])
                    .all(|x| x.is_finite())
            );
            point += Vec3::from(t.positions[k]) * w;
        }
        let corner = Vec3::from(s.cell.position.map(|v| v as f32)) * pitch;
        max_cell_error = max_cell_error
            .max((corner - point).max_element())
            .max((point - corner - Vec3::splat(pitch)).max_element());
        assert_eq!(s.valid_rays, 16);
        assert!((1..=s.valid_rays).contains(&s.hits));
        assert_eq!(s.coverage, f32::from(s.hits) / 16.);
        assert!((0.0..=1.0).contains(&s.axis_ratio));
        for n in [s.axis, s.hit_normal] {
            assert!((Vec3::from(n).length_squared() - 1.).abs() < 1e-5);
        }
        hits += usize::from(s.hits);
        one += usize::from(s.hits == 1);
        one_wide += usize::from(s.hits == 1 && s.axis_ratio > 0.9);
        planar += usize::from(s.rank_one);
        planar_wide += usize::from(s.rank_one && s.axis_ratio > 0.9);
    }
    // Allow coordinate rounding from the two stored UNORM16 barycentrics.
    assert!(max_cell_error < 0.0001, "{max_cell_error} m");
    assert!(materials.iter().all(|&n| n > 0));
    assert!(mixed > 0 && one > 0 && planar >= one);
    let skeleton = if physical {
        Skeleton::from_fig(&fig)?
    } else {
        Skeleton::new(fig.rig_digest, &fig.joints)?
    };
    let mut palette = skeleton.bind_pose();
    if physical {
        let mut prior = None;
        for i in 0..=48 {
            let w = Wind {
                direction_xz: [0.4, -0.9],
                amplitude_m: 0.59,
                speed: 0.73,
                speed_m_s: 9.8,
                seconds: 0.93 + i as f32 / 60.,
            };
            skeleton.update(&mut palette, 0.7, w, prior)?;
            prior = Some(w);
        }
    } else {
        let wind = Wind {
            seconds: 0.71,
            direction_xz: [0.7, -0.3],
            amplitude_m: 0.63,
            speed: 0.7,
            speed_m_s: 9.8,
        };
        skeleton.update(
            &mut palette,
            0.4,
            wind,
            Some(Wind {
                seconds: wind.seconds - 1. / 60.,
                ..wind
            }),
        )?;
    }
    let loads = crate::rigid_vegetation::wind_load::WindLoads::from_fig(&fig)?;
    // Allocate a joint's own measured projected area proportionately to
    // its observed cells. Ancestor subtree loads would double-count leaves.
    let mut total_hits = vec![0usize; fig.joints.len()];
    for sample in &samples {
        total_hits[usize::from(sample.cell.bone)] += usize::from(sample.hits);
    }
    let represented = loads
        .joints
        .iter()
        .zip(&total_hits)
        .filter(|&(_, n)| *n > 0)
        .map(|(j, _)| f64::from(j.branch.area_m2))
        .sum::<f64>();
    let mut active = 0;
    if physical {
        use crate::rigid_vegetation::assembly::wind::{Element, Torque};
        let air = glam::Quat::from_rotation_y(-0.7) * Vec3::new(0.4, 0., -0.9).normalize() * 9.8;
        for j in &loads.joints {
            let Some(resolved) = j.resolved else { continue };
            let drag = |area_m2, speed| -> Result<Vec3> {
                let mut output = Torque::default();
                output.accumulate(Element {
                    axis: j.axis,
                    lever_m: j.cop_m - j.parent_pivot_m,
                    apparent_m_s: air * speed,
                    area_m2,
                    drag_coefficient: resolved.drag_coefficient,
                    shedding: resolved.shedding,
                })?;
                Ok(output.drag)
            };
            let full = drag(resolved.area_m2, 1.)?;
            let half = drag(resolved.area_m2 * 0.5, 1.)?;
            let slow = drag(resolved.area_m2, 0.5)?;
            let tol = full.length().max(1.) * 2e-6;
            assert!(full.distance(half * 2.) <= tol && full.distance(slow * 4.) <= tol);
            if full.length() > 1e-7 {
                active += 1;
            }
        }
        assert!(active > 0);
    }
    let current = palette.current();
    let previous = palette.previous();
    let motion = Pose::Bones { current, previous };
    eprintln!(
        "voxel proof {}",
        serde_json::json!({
            "faces":faces.len(),"pitch_m":pitch,"rays":16,"occupied":samples.len(),"hits":hits,
            "mean_occupied_coverage":hits as f64/(16.*samples.len() as f64),"materials":materials,"joint_count":joints.len(),"mixed_faces_sampled":mixed,
            "single_hit":one,"single_ratio_above_0_9":one_wide,"rank_one":planar,"rank_one_ratio_above_0_9":planar_wide,
            "max_barycentric_cell_error_m":max_cell_error
        })
    );
    for separated in [false, true] {
        let mut moved = 0;
        let mut blocks = 0;
        let mut remapped = 0;
        let mut by_role = [0usize; 6];
        let mut error = 0f32;
        let mut previous_error = 0f32;
        let mut hit_error = 0f32;
        let mut all = ErrorSeries::default();
        let mut prior_all = ErrorSeries::default();
        let mut area = 0f64;
        let mut wrong_area = 0f64;
        let mut weighted = [0f64; 2];
        let mut changed = ErrorSeries::default();
        let mut roles: [ErrorSeries; 6] = std::array::from_fn(|_| ErrorSeries::default());
        // Bounded test chunks avoid depending on the shared cluster partitioner.
        for chunk in samples.chunks(128) {
            let cells = chunk.iter().map(|s| s.cell).collect::<Vec<_>>();
            let packed = if separated {
                motion_groups(&cells)?
            } else {
                group(&cells)?
            };
            let mut visited = vec![false; chunk.len()];
            blocks += packed.blocks.len();
            for (index, &words) in packed.blocks.iter().enumerate() {
                let brick = Brick::unpack(words)?;
                let joint = usize::from(brick.bone);
                for bit in 0..64 {
                    if brick.occupied & (1u64 << bit) == 0 {
                        continue;
                    }
                    let cell = at(brick.origin, bit);
                    let attr = brick.vertex(cell).unwrap();
                    let source = usize::from(packed.sources[attr]);
                    let original = &chunk[source];
                    assert!(!std::mem::replace(&mut visited[source], true));
                    assert_eq!(cell, original.cell.position);
                    assert_eq!(original.cell.material, packed.materials[index]);
                    let role = original.cell.material as usize;
                    by_role[role] += 1;
                    let owner = usize::from(original.cell.bone);
                    remapped += usize::from(owner != joint);
                    let center = cell.map(|v| (v as f32 + 0.5) * pitch);
                    let hit = sampled_point(&faces[original.source_triangle as usize], original);
                    let delta = |poses: &[Transform], p| {
                        Vec3::from(pose(poses[joint], p)).distance(pose(poses[owner], p).into())
                    };
                    let dc = delta(current, center);
                    let dh = delta(current, hit);
                    let dc_prior = delta(previous, center);
                    let dh_prior = delta(previous, hit);
                    prior_all.center.push(dc_prior);
                    prior_all.hit.push(dh_prior);
                    previous_error = previous_error.max(dc_prior).max(dh_prior);
                    let w = f64::from(loads.joints[owner].branch.area_m2)
                        * f64::from(original.hits)
                        / total_hits[owner] as f64;
                    area += w;
                    weighted[0] += f64::from(dh) * w;
                    weighted[1] += f64::from(dh_prior) * w;
                    if owner != joint {
                        wrong_area += w;
                    }
                    if owner != joint {
                        changed.center.push(dc);
                        changed.hit.push(dh);
                    }
                    for series in [&mut all, &mut roles[role]] {
                        series.center.push(dc);
                        series.hit.push(dh);
                    }
                    if separated {
                        assert_eq!((owner, dc, dh), (joint, 0., 0.));
                    }
                    let bind = packed
                        .reconstruct(index, chunk, pitch, center, Pose::Bind)?
                        .unwrap();
                    assert_eq!(bind.surface, original);
                    assert_eq!(bind.previous, center);
                    let now = pose(current[joint], center);
                    let prior = pose(previous[joint], center);
                    let result = packed
                        .reconstruct(index, chunk, pitch, now, motion)?
                        .unwrap();
                    assert_eq!(result.attribute, attr);
                    assert_eq!(result.surface, original);
                    error = error
                        .max(Vec3::from(result.local).distance(center.into()))
                        .max(Vec3::from(result.previous).distance(prior.into()));
                    moved += usize::from(Vec3::from(now).distance(prior.into()) > 1e-6);
                    let p = pose(current[joint], hit);
                    let projected = packed
                        .reconstruct(index, chunk, pitch, p, motion)?
                        .context("reprojected sample left its cell")?;
                    assert_eq!(projected.surface, original);
                    hit_error = hit_error
                        .max(Vec3::from(projected.local).distance(hit.into()))
                        .max(
                            Vec3::from(projected.previous)
                                .distance(pose(previous[joint], hit).into()),
                        );
                }
            }
            assert!(visited.into_iter().all(|x| x));
        }
        assert!(moved > 0);
        assert!((represented - area).abs() < 1e-8);
        if separated {
            assert_eq!((wrong_area, weighted), (0., [0., 0.]));
        }
        assert!(error < 1e-5 && hit_error < 1e-5, "{error} m, {hit_error} m");
        assert_eq!(by_role, materials);
        assert_eq!(all.center.len(), samples.len());
        if separated {
            assert_eq!((remapped, previous_error), (0, 0.));
        } else {
            assert!(remapped > 0);
        }
        eprintln!(
            "motion proof {}",
            serde_json::json!({
                "isolated":separated,"physical":physical,"static_drag_nonzero":active,
                "prior":prior_all.summary(pitch),"area":area,"wrong_area":wrong_area,
                "weight_error_m":weighted.map(|v|v/area),"bricks":blocks,"materials":by_role,"changed":remapped,
                "moving":moved,"center_reprojection_m":error,"hit_reprojection_m":hit_error,
                "previous_owner_max_m":previous_error,"all":all.summary(pitch),"wrong_joint":changed.summary(pitch)
            })
        );
        for (role, rows) in roles.iter_mut().enumerate() {
            eprintln!("role proof {} {role} {}", separated, rows.summary(pitch));
        }
    }
    Ok(())
}
