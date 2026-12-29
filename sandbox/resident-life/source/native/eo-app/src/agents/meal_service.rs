//! Optional table service for a fitted café or an unstaffed dining room.
//! Measure at shop placement, while the actual loaded meshes are available.
//! Hand only the compact receipt to the simulation thread.
mod chair_pan;
mod chair_feed;
mod seat_binding;
mod table_slab;
pub(super) use chair_feed::Chairs;
use crate::house_items::{HouseItems, Thing, item_transform, resolve, thing_name};
use eo_data::places::PlaceKind;
use eo_render::enterable::KitEntry;
use eo_sim::{
    life::LifeSim,
    venues::{SmartSlotKind, Venue, VenueId, VenueKind, VenueLayout},
};
use glam::Vec3;
#[cfg(test)]
use glam::Mat3;
use std::{collections::BTreeMap, sync::{Arc, OnceLock}};

/// No configured price means no survey, registration or new service.
pub(super) fn price() -> Option<u32> {
    static PRICE: OnceLock<Option<u32>> = OnceLock::new();
    *PRICE.get_or_init(|| {
        match std::env::var_os("EO_RESIDENT_TABLE_MEAL_CENTS") {
            Some(raw) => raw.to_str()?.parse::<u32>().ok().filter(|&p| p > 0),
            None => super::planning::table_meal_cents(),
        }
    })
}

#[derive(Clone, Debug, Default)]
pub(super) struct Audit {
    pub examined: usize,
    pub round_seats: usize,
    pub excluded_stools: usize,
    pub verified: usize,
    pub registered: usize,
    pub dropped_for_aisle: usize,
    pub chair_aisles_registered: usize,
    pub measured_surfaces: usize,
    pub chair_aisles_rejected: usize,
    pub staffed: bool,
    pub staff_requirements: Option<&'static str>,
    pub rejected: BTreeMap<&'static str, usize>,
    pub rejected_slots: BTreeMap<u32, &'static str>,
    pub reason: Option<&'static str>,
}

const STAFF_REQUIREMENTS: &str =
    "matched open cafe, working staff, clear service aisle at seating";

#[derive(Clone)]
pub(super) struct Survey {
    building: String,
    floor: f64,
    audit: Audit,
    marks: Vec<Mark>,
    measured: Option<Arc<eo_sim::cafe::CafeRecord>>,
    slabs: BTreeMap<usize, table_slab::Slab>,
}

#[derive(Clone)]
struct Mark {
    slot: u32,
    group: u16,
    seat: [f64; 3],
    heading: f64,
    grip: [f64; 3],
    side: Option<f64>,
}

/// The native positive side is (cos heading, -sin heading). Start on
/// the side opposite the table centre, including in mirrored rooms.
fn preferred_side(seat: [f64; 3], heading: f64, centre: [f64; 3]) -> Option<f64> {
    let (sin, cos) = heading.sin_cos();
    let lateral = (centre[0] - seat[0]) * cos - (centre[2] - seat[2]) * sin;
    lateral.is_finite().then_some(if lateral > 0. { -1. } else { 1. })
}

pub(super) mod floor;
mod support;
use support::{FIT, Furniture, HALF_HEIGHT, RADIUS, serving, world_triangles};
#[cfg(test)]
use support::height;

/// Resolve the same named placements and transforms used for drawing. A
/// missing mesh, hidden object or moving part cannot supply a static top.
fn furniture(
    entry: &KitEntry, items: &HouseItems, layout: &VenueLayout,
    slabs: &mut BTreeMap<usize, table_slab::Slab>,
) -> Option<Vec<Furniture>> {
    let plan = items.plan(entry.interior.template?)?;
    let pose = entry.interior.plan_pose.as_ref()?;
    let frame = crate::shops::placing(plan, pose);
    let tables = &layout.cafe.as_ref()?.tables;
    let mut installed = Vec::new();
    for place in &plan.placements {
        if place.level != 0 || place.state == "waiting" {
            continue;
        }
        let state = resolve(&thing_name(&entry.id, &place.id), Thing::Item(place));
        if !state.visible {
            continue;
        }
        let key = place.asset.strip_prefix("items/").unwrap_or(&place.asset);
        let Some(asset) = items.lib.get(key) else {
            continue;
        };
        let moving = plan
            .parts
            .iter()
            .any(|p| p.placement.as_deref() == Some(place.id.as_str()));
        let (linear, at) = item_transform(&state, place, pose);
        // Reject the bulk of the shop before allocating triangles. Only
        // pieces that can intersect a serving on an authored top matter.
        let low = Vec3::from_array(asset.mesh.min);
        let high = Vec3::from_array(asset.mesh.max);
        let mid = at + linear * ((low + high) * 0.5);
        let half = (high - low) * 0.5;
        let extent = linear.x_axis.abs() * half.x
            + linear.y_axis.abs() * half.y
            + linear.z_axis.abs() * half.z;
        if !mid.is_finite() || !extent.is_finite() || !low.cmple(high).all() {
            return None;
        }
        if !tables.iter().any(|&[x, z, radius, h]| {
            let center = frame.point(x, z);
            (f64::from(mid.x) - center[0]).abs() <= f64::from(extent.x) + radius + FIT
                && (f64::from(mid.z) - center[2]).abs() <= f64::from(extent.z) + radius + FIT
                && (f64::from(mid.y) - center[1] - h - HALF_HEIGHT).abs()
                    <= f64::from(extent.y) + HALF_HEIGHT + FIT
        }) {
            continue;
        }
        let triangles = world_triangles(&asset.mesh.positions, &asset.mesh.indices, linear, at)?;
        if !moving && key.starts_with("cafe_table_")
            && let Some(group) = place.id.strip_prefix("table-").and_then(|s| s.parse::<usize>().ok())
            && let Some(&[x, z, radius, height]) = tables.get(group)
        {
            let center = frame.point(x, z);
            let origin = pose.to_world(place.level, state.at);
            if origin.iter().zip(center).all(|(&a, b)| (a-b).abs() <= 1e-5)
                && plan.placements.iter().filter(|p| p.id == place.id).count() == 1
            {
                // Preserve the original double precision placement, even
                // far from the city origin. Do not change serving geometry.
                let points: Vec<_> = asset.mesh.positions.iter().map(|&p| {
                    (glam::DVec3::from_array(origin) + linear.as_dmat3()
                        * Vec3::from_array(p).as_dvec3()).to_array()
                }).collect();
                let faces: Vec<_> = asset.mesh.indices.chunks_exact(3).map(|tri| {
                    [points[tri[0] as usize], points[tri[1] as usize], points[tri[2] as usize]]
                }).collect();
                if let Some(slab) = table_slab::measure(&faces, center, radius, height) {
                    slabs.insert(group, slab);
                }
            }
        }
        installed.push(Furniture {
            origin: at.as_dvec3().to_array(),
            triangles,
            table: !moving && key.starts_with("cafe_table_"),
        });
    }
    Some(installed)
}

/// Call immediately after HouseItems::seat_supports has discarded missing
/// chairs. The retained ordinal is not the original placement ID.
pub(super) fn survey(entry: &KitEntry, items: &HouseItems, layout: &VenueLayout) -> Survey {
    let seats = layout
        .slots
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == SmartSlotKind::CafeSeat);
    let mut result = Survey {
        building: layout.building_id.clone(),
        floor: layout.floor_y,
        audit: Audit {
            examined: seats.clone().count(),
            staffed: layout.slots.iter().any(|s| s.kind == SmartSlotKind::CafeCounter),
            ..Audit::default()
        },
        marks: Vec::new(),
        measured: None,
        slabs: BTreeMap::new(),
    };
    if result.audit.staffed {
        result.audit.staff_requirements = Some(STAFF_REQUIREMENTS);
    }
    let Some(record) = layout.cafe.as_ref() else {
        result.audit.reason = Some("missing_room_record");
        return result;
    };
    if layout.kind != VenueKind::Cafe
        || entry.id != layout.building_id
        || record.seats.len() != result.audit.examined
        || record.seat_support.len() != result.audit.examined
    {
        result.audit.reason = Some("unverified_seats");
        return result;
    }
    let Some(plan) = entry.interior.template.and_then(|id| items.plan(id)) else {
        result.audit.reason = Some("missing_loaded_plan");
        return result;
    };
    let Some(pose) = entry.interior.plan_pose.as_ref() else {
        result.audit.reason = Some("missing_room_frame");
        return result;
    };
    let frame = crate::shops::placing(plan, pose);
    let Some(installed) = furniture(entry, items, layout, &mut result.slabs) else {
        result.audit.reason = Some("invalid_loaded_mesh");
        return result;
    };
    for (ordinal, ((index, slot), &[x, z, degrees, height, table])) in
        seats.zip(&record.seats).enumerate()
    {
        let group = slot.group as usize;
        let high = eo_sim::cafe::footrest_height(height) > 0.;
        let footrest = matches!(record.seat_support[ordinal],
            eo_sim::interaction::SeatSupport::Footrest { .. });
        // Only a high seat explicitly assigned to the bar can be omitted.
        // A corrupt table group, or a high stool attached to a round table,
        // must not silently turn a partial room into a complete survey.
        if result.audit.staffed && high && footrest && group == record.tables.len()
            && table == f64::from(slot.group)
        {
            result.audit.excluded_stools += 1;
            continue;
        }
        if group < record.tables.len() {
            result.audit.round_seats += 1;
        }
        let make_mark = || {
            if !height.is_finite() || height <= 0. || high || footrest {
                return Err("invalid_table_seat");
            }
            if table != f64::from(slot.group)
                || !slot.heading.is_finite()
                || (frame.heading(degrees) - slot.heading).cos() < 0.9999
                || frame
                    .point(x, z)
                    .iter()
                    .zip(slot.pos)
                    .any(|(a, b)| (a - b).abs() > FIT)
            {
                return Err("seat_frame_mismatch");
            }
            let &[cx, cz, radius, height] = record
                .tables
                .get(slot.group as usize)
                .ok_or("no_round_table")?;
            let centre = frame.point(cx, cz);
            let grip = serving(
                slot.pos,
                slot.heading,
                centre,
                radius,
                layout.floor_y + height,
                &installed,
            )?;
            Ok(Mark {
                slot: index as u32,
                group: slot.group,
                seat: slot.pos,
                heading: slot.heading,
                grip,
                side: preferred_side(slot.pos, slot.heading, centre),
            })
        };
        match make_mark() {
            Ok(mark) => result.marks.push(mark),
            Err(reason) => {
                result.audit.rejected_slots.insert(index as u32, reason);
                *result.audit.rejected.entry(reason).or_default() += 1;
            }
        }
    }
    result.audit.verified = result.marks.len();
    if result.audit.staffed && !record.service_floor.is_empty()
        && record.entry_m.is_some() && record.counter_geometry.is_some()
    {
        if let Err(reason) = seat_binding::retained(entry, layout) {
            result.audit.reason = Some(reason);
            return result;
        }
        result.measured = Some(Arc::clone(record));
    }
    result
}

/// The installed floor and seating metadata must still be the exact
/// measured record. A newly fitted room needs a fresh survey, even when
/// the building and the numbered slots are unchanged.
fn install_aisles(room: &mut Venue, survey: &Survey, audit: &mut Audit, full: bool) {
    use eo_sim::interaction::SeatSupport;
    let Some(measured) = &survey.measured else { return };
    if !audit.staffed || audit.registered == 0 || room.counter.is_none()
        || !room.cafe.as_ref().is_some_and(|live| Arc::ptr_eq(live, measured))
        || compatible(room, survey).is_err()
    {
        return;
    }
    for mark in &survey.marks {
        let Some(first) = mark.side else { continue };
        let ordinal = room.slots[..mark.slot as usize].iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
        let Some(&support) = measured.seat_support.get(ordinal) else { continue };
        // The survey has checked this key against the original kit. The
        // retained ordinal only indexes the compacted seat/support arrays.
        // A broad bench or a bar stool is not an individual chair. Native
        // validation also checks the footprint, both paths and every neighbour.
        if !matches!(support, SeatSupport::Fixed | SeatSupport::Chair(_)) {
            continue;
        }
        let installed = [first, -first].into_iter().any(|sign| match support {
            SeatSupport::Fixed if full => room.register_clear_chair_aisle(mark.slot, sign, None),
            SeatSupport::Chair(key) if full => room.register_clear_chair_aisle(mark.slot, sign, Some(key)),
            SeatSupport::Fixed => room.register_chair_aisle(mark.slot, sign),
            SeatSupport::Chair(key) => room.register_loose_chair_aisle(mark.slot, sign, key),
            _ => false,
        });
        if installed {
            audit.chair_aisles_registered += 1;
        } else {
            audit.chair_aisles_rejected += 1;
        }
    }
}

fn compatible(room: &Venue, survey: &Survey) -> Result<(), &'static str> {
    if room.building_id != survey.building
        || room.floor_y != survey.floor
        || room.kind != VenueKind::Cafe
    {
        return Err("room_mismatch");
    }
    let staffed = room.counter.is_some();
    if staffed != survey.audit.staffed || (!staffed && !room.checkout_lanes.is_empty()) {
        return Err("staffed_counter");
    }
    let seats = room.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat);
    let expected = if staffed {
        let record = room.cafe.as_ref().ok_or("missing_room_record")?;
        if room.checkout_lanes.is_empty() || record.seats.len() != survey.audit.examined
            || record.seat_support.len() != survey.audit.examined
        {
            return Err("incomplete_staffed_layout");
        }
        for (ordinal, (seat, &[_, _, _, height, table])) in
            seats.clone().zip(&record.seats).enumerate()
        {
            let group = seat.group as usize;
            let high = eo_sim::cafe::footrest_height(height) > 0.;
            let footrest = matches!(record.seat_support[ordinal],
                eo_sim::interaction::SeatSupport::Footrest { .. });
            if table != f64::from(seat.group) || !height.is_finite() || height <= 0.
                || high != footrest
                || (high && group != record.tables.len()) || (!high && group >= record.tables.len())
            {
                return Err("invalid_live_table_group");
            }
        }
        survey.audit.round_seats
    } else {
        survey.audit.examined
    };
    if survey.marks.is_empty() || !survey.audit.rejected.is_empty()
        || survey.marks.len() != expected
        || expected + survey.audit.excluded_stools != survey.audit.examined
        || seats.count() != survey.audit.examined
    {
        return Err("incomplete_table_service");
    }
    for (i, mark) in survey.marks.iter().enumerate() {
        let seat = room
            .slots
            .get(mark.slot as usize)
            .ok_or("missing_live_slot")?;
        if seat.id != mark.slot
            || seat.kind != SmartSlotKind::CafeSeat
            || seat.group != mark.group
            || seat.pos != mark.seat
            || seat.heading != mark.heading
            || !seat.is_free()
        {
            return Err("changed_or_occupied_slot");
        }
        if staffed && room.cafe.as_ref().is_none_or(|r| mark.group as usize >= r.tables.len()) {
            return Err("bar_stool_in_service");
        }
        if survey.marks[..i].iter().any(|other| other.slot == mark.slot) {
            return Err("duplicate_table_slot");
        }
        if survey.marks[..i].iter().any(|other| {
            (0..3).all(|axis| (other.grip[axis] - mark.grip[axis]).abs() < 2. * RADIUS)
        }) {
            return Err("overlapping_servings");
        }
    }
    Ok(())
}

/// Call once for a newly registered venue, before occupants or orders.
/// Unstaffed rooms retain the all-chair rule. A staffed café has one
/// independently priced meal offer for the round tables only. The native
/// counter decides which verified seats have a clear service aisle.
pub(super) fn register(
    life: &mut LifeSim,
    venue: VenueId,
    survey: Survey,
    price_cents: u32,
) -> Audit {
    register_survey(life, venue, survey, price_cents, price(), super::planning::chair_aisles())
}

#[cfg(test)]
pub(super) fn register_installed(life:&mut LifeSim,venue:VenueId,survey:Survey,price_cents:u32) -> Audit {
    register_survey(life,venue,survey,price_cents,Some(price_cents),true)
}

fn register_survey(life:&mut LifeSim, venue:VenueId, survey:Survey, price_cents:u32,
    configured: Option<u32>, aisles: bool) -> Audit {
    let mut audit = survey.audit.clone();
    if audit.reason.is_some() {
        return audit;
    }
    let eligible = || {
        if price_cents == 0 {
            return Err("invalid_price");
        }
        if !life.enable_cafe_life {
            return Err("cafe_life_disabled");
        }
        let room = life.venues.get(venue).ok_or("unknown_venue")?;
        if room.id != venue || life.venues.by_building(&room.building_id) != Some(venue) {
            return Err("venue_identity_mismatch");
        }
        compatible(room, &survey)?;
        if audit.staffed && configured != Some(price_cents) {
            return Err("staffed_service_not_enabled");
        }
        // A fitted café-01 can share its footprint with homes and other
        // tenancies. Resolve the café itself, never a neighboring role.
        if audit.staffed && room.cafe.as_ref().is_some_and(|r|
            r.id == "cafe-01" && r.entry_m.is_some() && !r.service_floor.is_empty())
            && eo_kit::house_plans::all().iter().any(|plan| plan.id == "cafe-01"
                && plan.needs.as_ref().is_some_and(|n| n.records.contains(&room.building_id)))
        {
            let id = eo_sim::property::cafe_tenant(&life.places, &room.building_id)
                .ok_or("missing_or_ambiguous_dining_address")?;
            let tenant = life.places.get(id).ok_or("missing_or_ambiguous_dining_address")?;
            if tenant.id != id || tenant.kind != PlaceKind::Cafe
                || !eo_sim::property::same_building(&tenant.building_id, &room.building_id) {
                return Err("missing_or_ambiguous_dining_address");
            }
            return Ok(());
        }
        let count = life
            .places
            .by_building(&room.building_id)
            .iter()
            .filter(|&&id| {
                life.places.get(id).is_some_and(|p| {
                    p.id == id
                        && p.building_id == room.building_id
                        && (p.kind == PlaceKind::Cafe
                            || !audit.staffed && p.kind == PlaceKind::Restaurant)
                })
            })
            .count();
        if count != 1 {
            return Err("missing_or_ambiguous_dining_address");
        }
        Ok(())
    };
    if let Err(reason) = eligible() {
        audit.reason = Some(reason);
        return audit;
    }
    let seats: Vec<_> = survey.marks.iter().map(|m| (m.slot, m.grip)).collect();
    if audit.staffed {
        match life.register_staffed_table_service(venue, &seats, price_cents) {
            Ok(count) => {
                audit.registered = count;
                audit.dropped_for_aisle = seats.len().saturating_sub(count);
                if count == 0 {
                    audit.reason = Some("no_clear_service_aisle");
                } else if aisles
                    && let Some(room) = life.venues.get_mut(venue)
                {
                    install_aisles(room, &survey, &mut audit, true);
                    let installed: Vec<_> = survey.marks.iter().filter_map(|mark| {
                        room.chair_aisle(mark.slot)?;
                        let slab = survey.slabs.get(&usize::from(mark.group))?;
                        Some((mark.slot, *slab))
                    }).collect();
                    for (slot, slab) in installed {
                        if let Err(error) = life.register_round_table(venue, slot, slab.center,
                            slab.radius, slab.underside, slab.top)
                        {
                            eprintln!("Unregistered measured table at venue {venue} seat {slot}: {error:#}");
                        }
                    }
                }
            }
            Err(_) => audit.reason = Some("native_staffed_registration_rejected"),
        }
    } else if life.register_table_service(venue, &seats, price_cents).is_ok() {
        audit.registered = seats.len();
    } else {
        audit.reason = Some("native_registration_rejected");
    }
    audit
}

#[cfg(test)]
#[path = "meal_service/installed.rs"]
mod installed;

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::cafe::{CafeRecord, Placing};

    fn top(y: f64) -> Furniture {
        let a = [-0.34, y, -0.34];
        let b = [0.34, y, -0.34];
        let c = [0.34, y, 0.34];
        let d = [-0.34, y, 0.34];
        Furniture {
            origin: [0.; 3],
            triangles: vec![[a, b, c], [d, c, a]],
            table: true,
        }
    }

    #[test]
    fn chair_aisle_side_follows_the_table_offset_in_world_axes() {
        let seat = [120., 12., -45.];
        for heading in [0., std::f64::consts::FRAC_PI_2, -1.2] {
            let (sin, cos) = heading.sin_cos();
            for lateral in [-0.08, 0.08] {
                let centre = [seat[0] + 0.6 * sin + lateral * cos,
                              seat[1], seat[2] + 0.6 * cos - lateral * sin];
                let side = preferred_side(seat, heading, centre).unwrap();
                assert!(side * lateral < 0.);
                let mirror = [2. * seat[0] - centre[0], centre[1], centre[2]];
                assert_eq!(preferred_side(seat, -heading, mirror), Some(-side));
            }
        }
        assert_eq!(preferred_side(seat, 0., [120., 12., -44.4]), Some(1.));
        assert_eq!(preferred_side(seat, f64::NAN, seat), None);
    }

    #[test]
    fn meal_service_uses_measured_top_and_rejects_partial_or_obstructed_support() {
        let mut items = vec![top(0.737)];
        let mark = |items: &[Furniture], heading| {
            serving([0., 0., -0.62], heading, [0.; 3], 0.34, 0.74, items)
        };
        let grip = mark(&items, 0.).unwrap();
        assert!((grip[1] - 0.769).abs() < 1e-9);
        assert_eq!(mark(&items, std::f64::consts::PI), Err("unreachable"));
        let mut obstruction = top(0.760);
        obstruction.table = false;
        items.push(obstruction);
        assert_eq!(mark(&items, 0.), Err("blocked_surface"));
        items.pop();
        items[0].triangles.remove(0);
        assert_eq!(mark(&items, 0.), Err("unsupported_surface"));
        assert_eq!(mark(&[], 0.), Err("missing_loaded_table"));
        assert_eq!(mark(&[top(0.737), top(0.737)], 0.), Err("ambiguous_table"));
    }

    #[test]
    fn meal_service_measures_placed_mesh_and_rejects_bad_indices() {
        let positions = [[0., 0.74, 0.], [0., 0.74, 1.], [1., 0.74, 0.]];
        let at = Vec3::new(3., 12., 5.);
        let turn = Mat3::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let triangles = world_triangles(&positions, &[0, 1, 2], turn, at).unwrap();
        assert!((height(&triangles, [3.1, 4.9]).unwrap() - 12.74).abs() < 1e-6);
        assert!(world_triangles(&positions, &[0, 1, 3], turn, at).is_none());
    }

    #[test]
    fn meal_service_real_shop_has_a_counter_and_cannot_be_a_second_meal_service() {
        let record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        let layout = record.layout(
            "cafe",
            &record.id,
            &Placing {
                origin: [0.; 3],
                into: [0., 1.],
                mirrored: false,
            },
        );
        let room = Venue::from_layout(0, layout);
        let survey = Survey {
            building: room.building_id.clone(),
            floor: room.floor_y,
            audit: Audit::default(),
            marks: Vec::new(),
            measured: None,
            slabs: BTreeMap::new(),
        };
        assert!(room.counter.is_some());
        assert_eq!(compatible(&room, &survey), Err("staffed_counter"));
    }

    #[test]
    fn meal_service_staffed_geometry_excludes_only_the_two_stools() {
        let mut record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        record.seat_support = record.seats.iter().map(|s| {
            if eo_sim::cafe::footrest_height(s[3]) > 0. {
                eo_sim::interaction::SeatSupport::Footrest { height_m: 0.3, radius_m: 0.2 }
            } else {
                Default::default()
            }
        }).collect();
        let layout = record.layout(
            "cafe",
            &record.id,
            &Placing { origin: [0.; 3], into: [0., 1.], mirrored: false },
        );
        let mut room = Venue::from_layout(0, layout);
        let mut marks: Vec<_> = room.slots.iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat && (s.group as usize) < record.tables.len())
            .map(|s| Mark {
                slot: s.id, group: s.group, seat: s.pos, heading: s.heading,
                grip: [s.pos[0] + 0.40 * s.heading.sin(), 0.772, s.pos[2] + 0.40 * s.heading.cos()],
                side: None,
            }).collect();
        assert_eq!(marks.len(), 8);
        let mut survey = Survey {
            building: room.building_id.clone(), floor: room.floor_y,
            audit: Audit { examined: 10, round_seats: 8, verified: 8, excluded_stools: 2,
                staffed: true, staff_requirements: Some(STAFF_REQUIREMENTS), ..Audit::default() },
            marks: marks.clone(),
            measured: None,
            slabs: BTreeMap::new(),
        };
        assert_eq!(compatible(&room, &survey), Ok(()));
        let stool = room.slots.iter_mut().find(|s| s.kind == SmartSlotKind::CafeSeat
            && s.group as usize == record.tables.len()).unwrap();
        stool.occupant = 9;
        assert_eq!(compatible(&room, &survey), Ok(()));
        survey.marks.pop();
        assert_eq!(compatible(&room, &survey), Err("incomplete_table_service"));
        marks[1] = marks[0].clone();
        survey.marks = marks;
        assert_eq!(compatible(&room, &survey), Err("duplicate_table_slot"));
    }

    #[test]
    fn meal_service_checks_live_chair_and_whole_room_before_posting() {
        let record = CafeRecord::parse(include_str!(
            "../../../../public/data/interiors/cafe-01.json"
        ))
        .unwrap();
        let mut layout = record.layout(
            "dining",
            &record.id,
            &Placing {
                origin: [0.; 3],
                into: [0., 1.],
                mirrored: true,
            },
        );
        // Test only the registration gate on an isolated, table-only fixture.
        layout
            .slots
            .retain(|s| s.kind == SmartSlotKind::CafeSeat && s.group == 0);
        let mut room = Venue::from_layout(0, layout);
        let marks = room
            .slots
            .iter()
            .map(|s| Mark {
                slot: s.id,
                group: s.group,
                seat: s.pos,
                heading: s.heading,
                side: None,
                grip: [
                    s.pos[0] + 0.4 * s.heading.sin(),
                    0.772,
                    s.pos[2] + 0.4 * s.heading.cos(),
                ],
            })
            .collect::<Vec<_>>();
        let mut survey = Survey {
            building: room.building_id.clone(),
            floor: room.floor_y,
            audit: Audit {
                examined: marks.len(),
                verified: marks.len(),
                ..Audit::default()
            },
            marks,
            measured: None,
            slabs: BTreeMap::new(),
        };
        assert_eq!(compatible(&room, &survey), Ok(()));
        room.slots[0].occupant = 1;
        assert_eq!(compatible(&room, &survey), Err("changed_or_occupied_slot"));
        room.slots[0].occupant = eo_sim::output::ID_NONE;
        survey.marks.pop();
        assert_eq!(compatible(&room, &survey), Err("incomplete_table_service"));
    }
}
