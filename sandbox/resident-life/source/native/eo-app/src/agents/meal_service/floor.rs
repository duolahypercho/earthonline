//! Measure the walkable service aisle from the same installed furniture
//! as the shop renderer. Publish the fitted queue and waiting marks only
//! after every placed object, retained seat and table has been checked.
use super::{HouseItems, KitEntry, SmartSlotKind, Thing, Venue, VenueKind, VenueLayout};
use super::{compatible, item_transform, resolve, survey, thing_name};
use crate::house_items::{chair_key, seat_ordinal};
use eo_render::enterable::PlanPose;
use eo_sim::interaction::SeatSupport;
use glam::{DVec3, Mat3, Vec3};
use std::{collections::BTreeSet, sync::Arc};

type Bounds = [f64; 5];

/// The native floor takes unmirrored local x, height, depth. Undo the
/// installed pose once here. The venue applies its handedness at runtime.
fn local_point(pose: &PlanPose, width: f64, wall: f64, world: DVec3) -> [f64; 3] {
    let [x, z, y] = pose.to_plan(0, world.to_array());
    [x - width * 0.5, y, z - wall]
}

/// Use the full projection of any triangle that intersects standing
/// height. In particular, a slope crossing the band cannot be discarded
/// just because its vertices are all above or below the band.
fn project(points: &[[f64; 3]], indices: &[u32]) -> Option<Option<Bounds>> {
    if indices.is_empty()
        || indices.len() % 3 != 0
        || !points.iter().flatten().all(|q| q.is_finite())
    {
        return None;
    }
    let mut bounds = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.,
    ];
    for face in indices.chunks_exact(3) {
        let tri = [
            *points.get(face[0] as usize)?,
            *points.get(face[1] as usize)?,
            *points.get(face[2] as usize)?,
        ];
        if tri.iter().any(|q| q[1] > 0.02) && tri.iter().any(|q| q[1] < 1.90) {
            for [x, y, z] in tri {
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].max(x);
                bounds[2] = bounds[2].min(z);
                bounds[3] = bounds[3].max(z);
                bounds[4] = bounds[4].max(y);
            }
        }
    }
    Some((bounds[4] > 0.).then_some(bounds))
}

fn placed_points(
    pose: &PlanPose,
    width: f64,
    wall: f64,
    linear: Mat3,
    at: DVec3,
    positions: &[[f32; 3]],
) -> Vec<[f64; 3]> {
    let linear = linear.as_dmat3();
    positions
        .iter()
        .map(|&point| {
            local_point(
                pose,
                width,
                wall,
                at + linear * Vec3::from_array(point).as_dvec3(),
            )
        })
        .collect()
}

/// The native room already has the exact round obstruction. A foreign,
/// shifted or oversized tabletop may not take its place.
fn table_matches(points: &[[f64; 3]], centre: [f64; 3], table: [f64; 4]) -> bool {
    let [x, z, radius, height] = table;
    table.into_iter().all(f64::is_finite)
        && radius > 0.
        && height > 0.
        && (centre[0] - x).hypot(centre[2] - z) <= 1e-5
        && centre[1].abs() <= 1e-5
        && points
            .iter()
            .all(|p| (p[0] - x).hypot(p[2] - z) <= radius + 1e-5)
}

/// Called after seat_supports, before the venue or its meal receipt is
/// visible to the simulation. An incomplete room keeps its original layout.
pub(crate) fn fit(
    entry: &KitEntry,
    items: &HouseItems,
    layout: &mut VenueLayout,
) -> Result<(), String> {
    let plan = entry
        .interior
        .template
        .and_then(|id| items.plan(id))
        .ok_or("missing service plan")?;
    let pose = entry
        .interior
        .plan_pose
        .as_ref()
        .ok_or("missing service pose")?;
    let record = layout.cafe.as_ref().ok_or("missing service record")?;
    if layout.kind != VenueKind::Cafe
        || layout.building_id != entry.id
        || record.id != plan.id
        || pose.floors.first().copied() != Some(layout.floor_y)
        || !layout.floor_y.is_finite()
        || record.entry_m.is_none()
    {
        return Err("unmatched service room".into());
    }
    let frame = crate::shops::placing(plan, pose);
    if frame.point(record.door[0], record.door[1]) != layout.door_center
        || [-frame.into[0], -frame.into[1]] != layout.door_normal
    {
        return Err("service frame differs from the entrance".into());
    }
    let geometry = record
        .counter_geometry
        .as_ref()
        .ok_or("missing counter measurements")?;
    if geometry.terminal.is_none()
        || geometry.preparation.is_none()
        || geometry.pickup_offsets.is_empty()
        || !geometry.pickup_offsets.iter().all(|x| x.is_finite())
        || geometry.seat_landings.len() != record.seats.len()
        || record.seat_support.len() != record.seats.len()
    {
        return Err("incomplete service contacts".into());
    }
    let seats: Vec<_> = layout
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .collect();
    if seats.len() != record.seats.len() || seats.is_empty() {
        return Err("missing retained service seats".into());
    }
    let retained = super::seat_binding::retained(entry, layout)?;
    let mut footprints = Vec::new();
    let mut tables = BTreeSet::new();
    let mut chairs = BTreeSet::new();
    let mut placements = BTreeSet::new();
    let mut has_bench = false;
    let mut has_floor = false;
    let mut has_bar = false;
    for p in &plan.placements {
        let key = p.asset.strip_prefix("items/").unwrap_or(&p.asset);
        let original = seat_ordinal(p);
        let current = if let Some(index) = original {
            if p.id != format!("seat-{index}") || !matches!(key, "cafe_chair" | "cafe_stool") {
                return Err(format!("invalid seat placement {}", p.id));
            }
            retained.get(index).ok_or("unmatched original seat placement")?
                .map(|ordinal| (index, ordinal))
        } else {
            if p.id.starts_with("seat-") || matches!(key, "cafe_chair" | "cafe_stool") {
                return Err(format!("unidentified seat placement {}", p.id));
            }
            None
        };
        let omitted = original.is_some() && current.is_none()
            || key == "cafe_bench" && !record.seat_support.contains(&SeatSupport::Fixed);
        if p.level != 0
            || !placements.insert(&p.id)
            || plan.areas.iter().any(|a| a.id == p.room)
            || plan
                .parts
                .iter()
                .any(|part| part.placement.as_deref() == Some(p.id.as_str()))
        {
            return Err(format!("unsupported service placement {}", p.id));
        }
        let state = resolve(&thing_name(&entry.id, &p.id), Thing::Item(p));
        if omitted && (p.state == "waiting" || !state.visible || items.lib.get(key).is_none()) {
            continue;
        }
        if p.state == "waiting" {
            return Err(format!("unsupported service placement {}", p.id));
        }
        let asset = items
            .lib
            .get(key)
            .ok_or_else(|| format!("missing mesh {}", p.id))?;
        let (linear, at) = item_transform(&state, p, pose);
        if !state.visible || !at.is_finite() || !linear.is_finite() {
            return Err(format!("unavailable service placement {}", p.id));
        }
        // Keep the plan translation in its original precision. Adding each
        // small mesh vertex to a large f32 city coordinate can otherwise
        // make an unchanged round tabletop exceed its own radius.
        let origin = DVec3::from_array(pose.to_world(p.level, state.at));
        if !origin.is_finite() || origin.as_vec3() != at {
            return Err(format!("inconsistent service transform {}", p.id));
        }
        let points = placed_points(
            pose,
            plan.front_width_m,
            plan.exterior_wall_m,
            linear,
            origin,
            &asset.mesh.positions,
        );
        let bounds = project(&points, &asset.mesh.indices)
            .ok_or_else(|| format!("invalid service mesh {}", p.id))?;
        if let Some(index) = p.id.strip_prefix("table-") {
            let index = index
                .parse::<usize>()
                .map_err(|_| "invalid dining table index")?;
            let table = *record.tables.get(index).ok_or("unmatched dining table")?;
            let centre = local_point(pose, plan.front_width_m, plan.exterior_wall_m, origin);
            if !key.starts_with("cafe_table_")
                || !tables.insert(index)
                || bounds.is_none()
                || !table_matches(&points, centre, table)
            {
                return Err(format!("unverified table footprint {}", p.id));
            }
            continue;
        }
        if key.starts_with("cafe_table_") {
            return Err(format!("unidentified dining table {}", p.id));
        }
        if p.id == "floor-oak" {
            if key != "cafe_floor_oak" || bounds.is_some() || has_floor {
                return Err("invalid shop floor".into());
            }
            has_floor = true;
            continue;
        }
        if let Some((original, ordinal)) = current {
            let slot = seats.get(ordinal).ok_or("unmatched seat placement")?;
            let support = record.seat_support[ordinal];
            let aligned = match support {
                SeatSupport::Chair(id) => {
                    key == "cafe_chair" && id == chair_key(&entry.id, original)
                }
                SeatSupport::Footrest { height_m, radius_m } => {
                    key == "cafe_stool"
                        && height_m.is_finite()
                        && f64::from(height_m) > layout.floor_y
                        && radius_m.is_finite()
                        && radius_m > 0.
                }
                SeatSupport::Fixed => false,
            };
            let front = linear * Vec3::Z;
            if !aligned
                || !chairs.insert(ordinal)
                || bounds.is_none()
                || origin.distance(glam::DVec3::from_array(slot.pos)) > super::FIT
                || f64::from(front.x) * slot.heading.sin() + f64::from(front.z) * slot.heading.cos()
                    < 0.99
            {
                return Err(format!("unverified service seat {}", p.id));
            }
        }
        if key == "cafe_bench" {
            has_bench = bounds.is_some();
        }
        if key == "cafe_bar" {
            has_bar = bounds.is_some();
        }
        // A visible but unusable chair is still a physical obstacle.
        if let Some(bounds) = bounds {
            footprints.push(bounds);
        }
    }
    if !has_floor
        || !has_bar
        || tables.len() != record.tables.len()
        || record
            .seat_support
            .iter()
            .enumerate()
            .any(|(i, support)| match support {
                SeatSupport::Fixed => !has_bench,
                _ => !chairs.contains(&i),
            })
    {
        return Err("incomplete service furniture".into());
    }
    let mut candidate = layout.clone();
    Arc::make_mut(candidate.cafe.as_mut().unwrap()).service_floor = footprints;
    candidate.fit_service()?;
    let proof = survey(entry, items, &candidate);
    if let Some(reason) = proof.audit.reason {
        return Err(reason.into());
    }
    if !proof.audit.rejected_slots.is_empty() {
        return Err(format!(
            "invalid service marks: {:?}",
            proof.audit.rejected_slots
        ));
    }
    compatible(&Venue::from_layout(0, candidate.clone()), &proof).map_err(str::to_owned)?;
    *layout = candidate;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_kit::frame::Basis;

    #[test]
    fn projection_keeps_crossing_triangles_and_rejects_unverified_meshes() {
        let points = [
            [-1., 0., 2.],
            [1., 2., 3.],
            [0., 2., 4.],
            [20., 2., 20.],
            [30., 2., 20.],
            [30., 2., 30.],
        ];
        assert_eq!(
            project(&points, &[0, 1, 2, 3, 4, 5]),
            Some(Some([-1., 1., 2., 4., 2.]))
        );
        assert_eq!(project(&points, &[3, 4, 5]), Some(None));
        assert!(project(&points, &[0, 1, 6]).is_none());
        assert!(project(&points, &[0, 1]).is_none());
        assert!(project(&[[0., f64::NAN, 0.]], &[0, 0, 0]).is_none());
    }

    #[test]
    fn projected_room_axes_survive_rotation_reflection_and_floor_offset() {
        for mirror in [false, true] {
            let pose = PlanPose {
                basis: Basis {
                    origin: [120., -45.],
                    u: [0.6, 0.8],
                    n: [-0.8, 0.6],
                },
                shift: 0.25,
                mirror,
                width: 5.7,
                floors: vec![12.],
            };
            let world = DVec3::from_array(pose.to_world(0, [1.65, 4.42, 0.75]));
            let point = local_point(&pose, 5.7, 0.2, world);
            for (actual, expected) in point.into_iter().zip([-1.2, 0.75, 4.22]) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn round_table_must_cover_the_real_footprint_even_far_from_the_origin() {
        let pose = PlanPose {
            basis: Basis {
                origin: [12040., -37525.],
                u: [1., 0.],
                n: [0., 1.],
            },
            shift: 0.,
            mirror: false,
            width: 5.7,
            floors: vec![4.],
        };
        let at = DVec3::from_array(pose.to_world(0, [1.4, 1.2, 0.]));
        let centre = local_point(&pose, 5.7, 0.2, at);
        let table = [-1.45, 1., 0.34, 0.74];
        let mut points = placed_points(
            &pose,
            5.7,
            0.2,
            Mat3::IDENTITY,
            at,
            &[[0.34, 0.74, 0.], [-0.34, 0.74, 0.], [0., 0.74, 0.34]],
        );
        assert!(table_matches(&points, centre, table));
        points[0][0] += 0.01;
        assert!(!table_matches(&points, centre, table));
    }
}
