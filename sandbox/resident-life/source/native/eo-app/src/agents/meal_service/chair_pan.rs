//! Optional native café seat support, measured only after the shop's
//! installed chairs and seat records have been resolved. Keep the world
//! contact in f64. Only the small mesh offsets belong in seat-local f32.
use super::{HouseItems, KitEntry, SmartSlotKind, Thing, Venue, VenueKind, VenueLayout};
use crate::house_items::{chair_key, item_transform, resolve, seat_ordinal, thing_name};
use eo_agents::pose_pool::ChairPan;
use eo_sim::interaction::{Interactions, SeatSupport, Use, fixture};
use glam::{DMat3, DVec3, Mat3, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub(in super::super) struct MeasuredChair {
    pub slot: u32,
    /// The original furniture placement, not the compacted slot ordinal.
    pub key: u64,
    pub point: [f64; 3],
    pub yaw: f64,
    pub floor: f64,
    pub pan: ChairPan,
}

const SEAT_HEIGHT: f64 = 0.46;
const FRAME_TOLERANCE: f64 = 0.0001;

/// The placement ID survives removal of unavailable seats. Decode only
/// after validating the whole key against the same building and placement.
fn ordinal(building: &str, key: u64) -> Option<usize> {
    let ordinal = key as u32 as usize;
    (key != 0 && chair_key(building, ordinal) == key).then_some(ordinal)
}

/// Use the installed orientation, including a mirrored shop's reversed
/// heading. The renderer never reflects the chair mesh itself.
fn seat_frame(
    origin: DVec3, linear: Mat3, point: DVec3, yaw: f64, floor: f64,
) -> Option<(DMat3, DVec3)> {
    if !origin.is_finite() || !point.is_finite() || !linear.is_finite()
        || !yaw.is_finite() || !floor.is_finite()
        || (origin.y - floor).abs() > FRAME_TOLERANCE
        || (point.y - floor - SEAT_HEIGHT).abs() > FRAME_TOLERANCE
        || origin.distance(point - DVec3::Y * SEAT_HEIGHT) > FRAME_TOLERANCE
    {
        return None;
    }
    let inverse = DMat3::from_rotation_y(-yaw);
    let rotation = inverse * linear.as_dmat3();
    if rotation.x_axis.distance(DVec3::X) > FRAME_TOLERANCE
        || rotation.y_axis.distance(DVec3::Y) > FRAME_TOLERANCE
        || rotation.z_axis.distance(DVec3::Z) > FRAME_TOLERANCE
    {
        return None;
    }
    Some((rotation, inverse * (origin - point)))
}

/// Extract upward faces on the cushion, excluding its shell, legs, rails
/// and back. These counts and extents identify the verified cafe_chair
/// LOD0 mesh, not a similarly sized replacement or a reduced draw mesh.
fn measure(
    positions: &[[f32; 3]], indices: &[u32], rotation: DMat3, offset: DVec3,
) -> Option<ChairPan> {
    if positions.len() != 4486 || indices.len() != 5998 * 3 {
        return None;
    }
    let points: Vec<_> = positions.iter().map(|&p| {
        (rotation * Vec3::from_array(p).as_dvec3() + offset).as_vec3()
    }).collect();
    if !points.iter().all(|p| p.is_finite()) { return None; }
    let mut top = Vec::new();
    let mut low = Vec3::splat(f32::INFINITY);
    let mut high = Vec3::splat(f32::NEG_INFINITY);
    let mut area = 0.;
    let mut structure = Vec::with_capacity(indices.len() / 3);
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [
            *points.get(tri[0] as usize)?,
            *points.get(tri[1] as usize)?,
            *points.get(tri[2] as usize)?,
        ];
        structure.push([a, b, c]);
        let normal = (b - a).cross(c - a);
        if [a, b, c].iter().all(|p| (-0.005..=0.002).contains(&p.y))
            && normal.try_normalize().is_some_and(|n| n.y > 0.8)
        {
            low = low.min(a.min(b).min(c));
            high = high.max(a.max(b).max(c));
            area += f64::from(normal.y) * 0.5;
            top.push([a, b, c]);
        }
    }
    if top.len() != 144 || (area - 0.120343059).abs() > FRAME_TOLERANCE
        || low.distance(Vec3::new(-0.196, -0.004, -0.196)) > FRAME_TOLERANCE as f32
        || high.distance(Vec3::new(0.196, 0., 0.196)) > FRAME_TOLERANCE as f32
    {
        return None;
    }
    ChairPan::new(&top).map(|p| p.with_thigh_support().with_backrest(&structure))
}

/// Called only by the opt-in commissioning path. A missing or changed
/// individual chair rejects the survey, leaving the venue untouched.
/// Fixed benches and high stools have no individual movable chair key.
pub(in super::super) fn survey(
    entry: &KitEntry, items: &HouseItems, layout: &VenueLayout,
) -> Result<BTreeMap<u32, MeasuredChair>, &'static str> {
    let plan = entry.interior.template.and_then(|id| items.plan(id)).ok_or("missing chair plan")?;
    let pose = entry.interior.plan_pose.as_ref().ok_or("missing chair frame")?;
    let record = layout.cafe.as_ref().ok_or("missing chair record")?;
    let floor = layout.floor_y;
    if layout.kind != VenueKind::Cafe || entry.id.is_empty() || layout.building_id != entry.id
        || record.id != plan.id || plan.id != "cafe-01" || !floor.is_finite()
        || pose.floors.first().copied() != Some(floor) || entry.floor != floor
        || record.seat_support.len() != record.seats.len()
    {
        return Err("unmatched chair room");
    }
    let frame = crate::shops::placing(plan, pose);
    if frame.point(record.door[0], record.door[1]) != layout.door_center
        || [-frame.into[0], -frame.into[1]] != layout.door_normal
    {
        return Err("changed chair room");
    }
    let seats: Vec<_> = layout.slots.iter().enumerate()
        .filter(|(_, slot)| slot.kind == SmartSlotKind::CafeSeat).collect();
    if seats.len() != record.seats.len() { return Err("unmatched chair slots"); }
    let retained = super::seat_binding::retained(entry, layout)?;
    let mut placements = BTreeMap::new();
    for place in &plan.placements {
        if let Some(index) = seat_ordinal(place) {
            if placements.insert(index, place).is_some() {
                return Err("duplicate chair placement");
            }
        } else if place.asset == "items/cafe_chair" || place.id.starts_with("seat-") {
            return Err("unidentified seat placement");
        }
    }
    let mesh = &items.lib.get("cafe_chair").ok_or("missing chair mesh")?.mesh;
    if !mesh.has_valid_uvs() || mesh.parts.is_empty() { return Err("unsupported chair mesh"); }
    // Ask the same native fixture builder used by live seat targets.
    // The temporary venue is local to this survey, never registered.
    let venue = Venue::from_layout(0, layout.clone());
    let mut fixtures = Interactions::default();
    fixtures.sync_venue(&venue);
    let mut seen = BTreeSet::new();
    let mut result = BTreeMap::new();
    for (ordinal_in_record, (index, slot)) in seats.into_iter().enumerate() {
        let SeatSupport::Chair(key) = record.seat_support[ordinal_in_record] else { continue };
        let id = u32::try_from(index).map_err(|_| "chair slot outside venue")?;
        let original = ordinal(&entry.id, key).ok_or("wrong chair key")?;
        if retained.get(original) != Some(&Some(ordinal_in_record)) {
            return Err("unmatched retained chair");
        }
        let place = placements.get(&original).ok_or("missing chair placement")?;
        if !seen.insert(key) || place.id != format!("seat-{original}")
            || place.asset != "items/cafe_chair" || place.level != 0 || place.state == "waiting"
            || plan.areas.iter().any(|a| a.id == place.room)
            || plan.parts.iter().any(|p| p.placement.as_deref() == Some(place.id.as_str()))
        {
            return Err("ambiguous or unsupported chair");
        }
        let [x, z, degrees, height, group] = record.seats[ordinal_in_record];
        let anchor = DVec3::from_array(slot.pos);
        let heading = slot.heading;
        let expected = DVec3::from_array(frame.point(x, z));
        if !anchor.is_finite() || !expected.is_finite() || !heading.is_finite()
            || !degrees.is_finite() || !height.is_finite() || (height - SEAT_HEIGHT).abs() > FRAME_TOLERANCE
            || group != f64::from(slot.group) || usize::from(slot.group) >= record.tables.len()
            || anchor.distance(expected) > FRAME_TOLERANCE
            || (frame.heading(degrees) - heading).cos() < 1. - 1e-8
        {
            return Err("unmatched chair mark");
        }
        let station = venue.slots.get(index).ok_or("missing seat station")?;
        let contact = fixtures.get(fixture(venue.id, id)).ok_or("missing seat contact")?;
        let point = DVec3::from_array(contact.point);
        if station.id != id || station.kind != SmartSlotKind::CafeSeat
            || station.pos != slot.pos || station.heading != heading
            || contact.action != Use::Sit || contact.venue != venue.id
            || !point.is_finite() || point.distance(anchor + DVec3::Y * height) > FRAME_TOLERANCE
        {
            return Err("unmatched seat fixture");
        }
        let state = resolve(&thing_name(&entry.id, &place.id), Thing::Item(place));
        let (linear, at) = item_transform(&state, place, pose);
        let origin = DVec3::from_array(pose.to_world(place.level, state.at));
        if !state.visible || origin.as_vec3() != at { return Err("unavailable chair"); }
        let (rotation, offset) = seat_frame(origin, linear, point, heading, floor)
            .ok_or("changed chair placement")?;
        let pan = measure(&mesh.positions, &mesh.indices, rotation, offset)
            .ok_or("unsupported chair pan")?;
        result.insert(id, MeasuredChair { slot: id, key, point: contact.point, yaw: heading, floor, pan });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chair_pan_ties_identity_to_the_original_building_and_placement() {
        let key = chair_key("shop-a", 6);
        assert_eq!(ordinal("shop-a", key), Some(6));
        assert_eq!(ordinal("shop-b", key), None);
        assert_eq!(ordinal("shop-a", 0), None);
    }

    #[test]
    fn chair_pan_preserves_world_precision_and_rejects_changed_frames() {
        let origin = DVec3::new(100_001.12345, 12.3456, -60_100.98765);
        let point = origin + DVec3::Y * SEAT_HEIGHT;
        for yaw in [0., 0.69, -1.72, std::f64::consts::PI] {
            let linear = Mat3::from_rotation_y(yaw as f32);
            let (rotation, offset) = seat_frame(origin, linear, point, yaw, origin.y).unwrap();
            assert!(offset.distance(-DVec3::Y * SEAT_HEIGHT) < 1e-9);
            assert!((rotation * DVec3::Z).distance(DVec3::Z) < 1e-6);
            assert!(seat_frame(origin, linear, point, yaw + 0.01, origin.y).is_none());
            assert!(seat_frame(origin, linear, point + DVec3::X * 0.002, yaw, origin.y).is_none());
            assert!(seat_frame(origin, linear, point, yaw, origin.y + 0.01).is_none());
            let mirrored = linear * Mat3::from_diagonal(Vec3::new(-1., 1., 1.));
            assert!(seat_frame(origin, mirrored, point, yaw, origin.y).is_none());
        }
    }

    #[test]
    fn chair_pan_refuses_unverified_geometry_and_bad_indices() {
        let offset = -DVec3::Y * SEAT_HEIGHT;
        let mut vertices = vec![[0.; 3]; 4486];
        let mut indices = vec![0; 5998 * 3];
        assert!(measure(&vertices, &indices, DMat3::IDENTITY, offset).is_none());
        vertices[1][0] = f32::NAN;
        assert!(measure(&vertices, &indices, DMat3::IDENTITY, offset).is_none());
        vertices[1] = [0.; 3];
        indices[0] = 4486;
        assert!(measure(&vertices, &indices, DMat3::IDENTITY, offset).is_none());
        assert!(measure(&vertices[..4485], &indices, DMat3::IDENTITY, offset).is_none());
    }

    #[test]
    #[ignore = "requires the installed cafe-01 household item pack"]
    fn chair_pan_measures_only_the_installed_chair_mesh() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
        let mut materials = eo_render::authored::MaterialTable::new();
        let items = HouseItems::load(&root, std::slice::from_ref(plan), Some(&plan.id), &mut materials)
            .expect("installed café furniture");
        let offset = -DVec3::Y * SEAT_HEIGHT;
        for key in ["cafe_chair", "cafe_stool", "cafe_bench"] {
            let mesh = &items.lib.get(key).expect("missing café furniture").mesh;
            let support = measure(&mesh.positions, &mesh.indices, DMat3::IDENTITY, offset);
            assert_eq!(support.is_some(), key == "cafe_chair", "wrong pan result for {key}");
        }
    }
}
