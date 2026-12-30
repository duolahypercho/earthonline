//! CPU-only audit of the original shop pack, through the production loader.
use super::*;
use eo_kit::{doors::FrontDoor, frame::Basis, house_plans::HousePlan};
use eo_render::{authored::MaterialTable, enterable::{Interior, PlanPose}};
use std::path::Path;

// Only the placed plan frame and the authored entry are read by the shop
// loader. No synthetic chair, table, collision surface or serving is added.
fn entry(plan: &'static HousePlan) -> KitEntry {
    let basis = Basis { origin: [120., -45.], u: [1., 0.], n: [0., 1.] };
    let pose = PlanPose {
        basis, shift: 0., mirror: false, width: plan.front_width_m, floors: vec![12.],
    };
    let door = plan.levels[0].doors.iter().find(|d| d.from == "outside" && d.kind == "entry")
        .expect("authored shop entry");
    let s0 = door.at[0] - door.width_m * 0.5;
    let s1 = door.at[0] + door.width_m * 0.5;
    let floor = pose.floors[0];
    let mouth = basis.at(door.at[0], 0.);
    let leaf = basis.at(door.at[0], -door.at[1]);
    let hinge = basis.at(s0, -door.at[1]);
    let y1 = floor + door.height_m.unwrap_or(2.1);
    KitEntry {
        building: 0,
        id: plan.needs.as_ref().unwrap().records[0].clone(),
        door: FrontDoor {
            aperture: door.id.clone(), edge: None, basis, s0, s1, y0: floor, y1,
            w0: -door.at[1], w1: -door.at[1], hinge_s: s0, hinge_w: -door.at[1],
            recess_s0: s0, recess_s1: s1, steps: Vec::new(),
        },
        floor, sill: floor, walk: Vec::new(), barrier: Vec::new(),
        leaf_centre: [leaf.0, (floor + y1) * 0.5, leaf.1],
        leaf_half: [door.width_m * 0.5, (y1 - floor) * 0.5, 0.03],
        leaf_yaw: 0., hinge: [hinge.0, floor, hinge.1], swing: 1.,
        mouth: [mouth.0, mouth.1], leaf_mid: [leaf.0, leaf.1], normal: basis.n,
        ring: Vec::new(),
        interior: Interior {
            template: Some(&plan.id), plan_pose: Some(pose), ..Default::default()
        },
        entry_gate: None,
    }
}

#[test]
#[ignore = "requires the original cafe pack in the configured household item root"]
fn meal_service_installed_shop_candidates() {
    check_fitted_room(false);
}

#[test]
#[ignore = "requires the original cafe pack in the configured household item root"]
fn meal_service_installed_full_clearance() {
    check_fitted_room(true);
}

#[test]
#[ignore = "requires the original cafe pack in the configured household item root"]
fn meal_service_installed_filtered_seats_bind_original_keys() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
    let mut materials = MaterialTable::new();
    let items = HouseItems::load(&root, std::slice::from_ref(plan), Some(&plan.id), &mut materials)
        .expect("opted-in shop plan");
    let entry = Arc::new(entry(plan));
    let mut layout = crate::shops::venue(&entry).expect("loaded café");
    items.seat_supports(&entry, &mut layout);
    // Mimic the native retain pass while keeping the original visible
    // furniture as an obstacle. The remaining keys must not be renumbered.
    let mut ordinal = 0;
    layout.slots.retain(|slot| {
        if slot.kind != SmartSlotKind::CafeSeat { return true; }
        ordinal += 1;
        ordinal != 1
    });
    let record = Arc::make_mut(layout.cafe.as_mut().unwrap());
    record.seats.remove(0);
    record.seat_support.remove(0);
    record.counter_geometry.as_mut().unwrap().seat_landings.remove(0);
    floor::fit(&entry, &items, &mut layout).expect("verified remaining seats");
    let pans = chair_pan::survey(&entry, &items, &layout).expect("original chair keys");
    assert_eq!(pans.len(), 5);
    let first = layout.slots.iter().position(|s| s.kind == SmartSlotKind::CafeSeat).unwrap();
    assert_eq!(pans[&(first as u32)].key, crate::house_items::chair_key(&entry.id, 1));
    let chairs = Chairs::default();
    chairs.scan(&entry, &items, &layout);
    let proof = survey(&entry, &items, &layout);
    let mut room = Venue::from_layout(0, layout);
    let mut audit = proof.audit.clone();
    audit.registered = proof.marks.len();
    install_aisles(&mut room, &proof, &mut audit, true);
    assert!(audit.chair_aisles_registered > 0, "{audit:?}");
    assert_eq!(chairs.install(&mut room), audit.chair_aisles_registered);
    for (slot, chair) in pans {
        if room.chair_aisle(slot).is_some() {
            let id = room.slots[..slot as usize].iter()
                .filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
            assert_eq!(room.cafe.as_ref().unwrap().seat_support[id],
                eo_sim::interaction::SeatSupport::Chair(chair.key));
            assert_ne!(chair.key, crate::house_items::chair_key(&entry.id, id));
        }
    }
}

fn check_fitted_room(full: bool) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let plan = eo_kit::house_plans::all().iter().find(|p| p.id == "cafe-01").unwrap();
    let mut materials = MaterialTable::new();
    let items = HouseItems::load(&root, std::slice::from_ref(plan), Some(&plan.id), &mut materials)
        .expect("opted-in shop plan");
    let entry = Arc::new(entry(plan));
    let mut layout = crate::shops::venue(&entry).expect("loaded cafe-01 record");
    assert_eq!(survey(&entry, &items, &layout).audit.reason, Some("unverified_seats"));
    items.seat_supports(&entry, &mut layout);
    floor::fit(&entry, &items, &mut layout).expect("full guest route beside the installed furniture");
    assert!(!layout.cafe.as_ref().unwrap().service_floor.is_empty());
    let chairs = Chairs::default();
    chairs.scan(&entry,&items,&layout);
    let proof = survey(&entry, &items, &layout);
    let mut room = Venue::from_layout(0, layout);
    eprintln!("Loaded cafe-01, {} meshes, {:?}, geometry gate {:?}",
              items.lib.len(), proof.audit, compatible(&room, &proof));
    for mark in &proof.marks {
        eprintln!("table {} slot {} serving centre {:?}, measured top {:.4} m above floor",
                  mark.group, mark.slot, mark.grip, mark.grip[1] - room.floor_y - HALF_HEIGHT);
    }
    assert_eq!(items.lib.len(), 23, "incomplete placement pack");
    assert!(room.counter.is_some() && proof.audit.staffed);
    assert_eq!(proof.audit.examined, 10);
    assert_eq!(proof.audit.excluded_stools, 2);
    assert_eq!(proof.audit.round_seats, 8);
    assert_eq!(proof.audit.verified, 8, "geometry rejected: {:?}", proof.audit.rejected);
    assert_eq!(compatible(&room, &proof), Ok(()));

    // Exercise the same post-registration hook with real chair keys, even
    // when the startup opt-in is off in this standalone asset test.
    let mut audit = proof.audit.clone();
    audit.registered = proof.marks.len();
    let mut stale = room.cafe.as_ref().unwrap().as_ref().clone();
    stale.service_floor.clear();
    let original = room.cafe.replace(Arc::new(stale)).unwrap();
    install_aisles(&mut room, &proof, &mut audit, full);
    assert_eq!(audit.chair_aisles_registered, 0);
    room.cafe = Some(original);
    install_aisles(&mut room, &proof, &mut audit, full);
    assert!(audit.chair_aisles_registered > 0, "no measured side approach: {audit:?}");
    let record = room.cafe.as_ref().unwrap();
    let mut checked = 0;
    for (ordinal, slot) in room.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).enumerate() {
        let Some((mark, sign)) = room.chair_aisle(slot.id) else { continue };
        let key = crate::house_items::chair_key(&room.building_id, ordinal);
        assert_eq!(record.seat_support[ordinal], eo_sim::interaction::SeatSupport::Chair(key));
        assert!(slot.is_free() && (slot.group as usize) < record.tables.len());
        let (sin, cos) = slot.heading.sin_cos();
        let (dx, dz) = (mark[0] - slot.pos[0], mark[2] - slot.pos[2]);
        if full {
            assert!((dx * cos - dz * sin - sign * 0.548).abs() < 1e-7);
            let walk = room.find_path(mark, room.entrance_outside);
            let apron = walk.first().expect("no supported first exit step");
            assert!(((apron[0] - mark[0]).hypot(apron[2] - mark[2]) - 0.05).abs() <= 0.010001);
        } else {
            assert!((dx * cos - dz * sin - sign * 0.445).abs() < 1e-7);
        }
        assert!((dx * sin + dz * cos - 0.14).abs() < 1e-7);
        assert_eq!(room.find_path(room.entrance_inside, slot.pos).last(), Some(&mark));
        assert_eq!(room.find_path(slot.pos, room.entrance_outside).first(), Some(&mark));
        checked += 1;
    }
    assert_eq!(checked, audit.chair_aisles_registered);
    let surfaces = chairs.install(&mut room);
    if full {
        assert_eq!(surfaces,checked, "every supported chair must reach the live animation feed");
    } else {
        assert_eq!(surfaces,0, "compact stance must not authorize a full transfer");
    }
}
