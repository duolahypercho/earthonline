//! Authored plan inventory for the local property editor. The live scene
//! must separately prove the fit, availability and contact for each action.
use anyhow::{Result, ensure};
use eo_kit::house_plans::{Face, HousePlan, Motion, OpenedBy, PartSpec, Placement};
use eo_sim::cafe::CafeRecord;
use eo_sim::property::{Action, Address, Node};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

// Keep the authored room reference even when the object cannot be addressed.
// A threshold is a valid placement when the plan's own door check accepts it.
fn placement_binding(plan: &HousePlan, item: &Placement) -> &'static str {
    if plan.areas.iter().any(|a| a.id == item.room) {
        return "exterior";
    }
    let Some(level) = plan.levels.get(item.level) else {
        return "level_mismatch";
    };
    let Some(room) = level.rooms.iter().find(|r| r.id == item.room) else {
        return if plan
            .levels
            .iter()
            .any(|l| l.rooms.iter().any(|r| r.id == item.room))
        {
            "level_mismatch"
        } else {
            "unresolved_room"
        };
    };
    if room.is_void() {
        return "void";
    }
    if room.all_rects().any(|r| {
        (r[0] - 0.01..=r[2] + 0.01).contains(&item.at[0])
            && (r[1] - 0.01..=r[3] + 0.01).contains(&item.at[1])
    }) {
        return "room";
    }
    if level
        .doors
        .iter()
        .any(|d| (d.from == room.id || d.to == room.id) && d.holds([item.at[0], item.at[1]]))
    {
        return "threshold";
    }
    "outside_room"
}

fn part_binding<'a>(plan: &'a HousePlan, part: &PartSpec) -> (&'static str, Option<&'a Placement>) {
    let Some(id) = part.placement.as_deref() else {
        return ("structural", None);
    };
    let Some(item) = plan.placements.iter().find(|p| p.id == id) else {
        return ("unresolved_placement", None);
    };
    if item.level != part.level {
        return ("level_mismatch", None);
    }
    let binding = placement_binding(plan, item);
    (
        binding,
        matches!(binding, "room" | "threshold").then_some(item),
    )
}

fn motion_name(motion: Motion) -> &'static str {
    match motion {
        Motion::Hinge { .. } => "hinge",
        Motion::Turn { .. } => "turn",
        Motion::Slide { .. } => "slide",
        Motion::Press { .. } => "press",
        Motion::Track { .. } => "track",
        Motion::Raise { .. } => "raise",
    }
}

fn possible(plan: &HousePlan, part: &PartSpec, item: &Placement) -> Vec<Action> {
    if part.locked
        || part.opened_by == OpenedBy::Approach
        || part.nodes.is_empty()
        || item.state == "waiting"
        || part.prompt.trim().is_empty()
        || plan.parts.iter().any(|driver| {
            if !driver.drives.contains(&part.id) {
                return false;
            }
            // The wall and lamp switches each have a real handle. They
            // synchronize one another and operate the same lamp. A one-way
            // follower (e.g. the slats' ladder) has no independent proposal.
            let paired_switch = driver.placement.is_some()
                && driver.placement != part.placement
                && part.drives.contains(&driver.id)
                && plan.lamps.iter().any(|lamp| {
                    driver.drives.contains(&lamp.id) && part.drives.contains(&lamp.id)
                });
            !paired_switch
        })
    {
        return Vec::new();
    }
    // Not every hinge is a door: the installed light switches hinge too.
    let opens = matches!(
        part.motion,
        Motion::Hinge { .. } | Motion::Slide { .. } | Motion::Track { .. }
    ) && part.prompt.starts_with("Open ");
    vec![if opens { Action::Open } else { Action::Use }]
}

/// Match only exact authored seat identifiers and their local mark. Bench
/// cushions and stools have distinct supports and are not loose chairs.
pub(super) fn chair_addresses(
    building: &str,
    plan: &HousePlan,
    record: &CafeRecord,
) -> Result<BTreeMap<usize, Address>> {
    ensure!(
        plan.id == "cafe-01"
            && record.id == plan.id
            && plan.fixed
            && plan.archetype == "shop"
            && plan.levels.len() == 1
            && plan.needs.as_ref().is_some_and(|n| n
                .records
                .iter()
                .filter(|s| *s == building)
                .count()
                == 1),
        "unverified café plan or building"
    );
    let mut chairs = BTreeMap::new();
    for item in plan
        .placements
        .iter()
        .filter(|p| p.asset == "items/cafe_chair")
    {
        let ordinal: usize = item
            .id
            .strip_prefix("seat-")
            .ok_or_else(|| anyhow::anyhow!("unidentified chair {}", item.id))?
            .parse()?;
        let &[x, z, yaw, height, group] = record
            .seats
            .get(ordinal)
            .ok_or_else(|| anyhow::anyhow!("unmatched seat {}", item.id))?;
        ensure!(
            item.id == format!("seat-{ordinal}")
                && plan.placements.iter().filter(|p| p.id == item.id).count() == 1
                && item.level == 0
                && item.room == "shop"
                && placement_binding(plan, item) == "room"
                && item.state != "waiting"
                && item.pitch_deg == 0.0
                && item.roll_deg == 0.0
                && item.at[2] == 0.0
                && (item.at[0] - (plan.front_width_m * 0.5 + x)).abs() < 1e-6
                && (item.at[1] - (plan.exterior_wall_m + z)).abs() < 1e-6
                && (item.yaw_deg - yaw).to_radians().cos() > 1.0 - 1e-8
                && (height - 0.46).abs() < 1e-6
                && group.fract() == 0.0
                && group >= 0.0
                && (group as usize) < record.tables.len()
                && !plan
                    .parts
                    .iter()
                    .any(|p| p.placement.as_deref() == Some(item.id.as_str())),
            "changed authored chair {}",
            item.id
        );
        let at = Address {
            building: building.into(),
            level: Some(0),
            room: Some(item.room.clone()),
            object: Some(item.id.clone()),
            part: None,
        };
        ensure!(
            chairs.insert(ordinal, at).is_none(),
            "duplicate chair ordinal"
        );
    }
    Ok(chairs)
}

/// Authoring proposals are only a capability hint. The live adapter still
/// requires an independently surveyed chair, slot and physical contact.
pub(super) fn mark_sit(building: &str, plan: &HousePlan, nodes: &mut [Node]) -> Result<usize> {
    let mut records = eo_kit::house_plans::files()
        .into_iter()
        .map(|path| path.with_file_name("cafe-01.json"))
        .filter(|path| path.is_file());
    let path = records
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing café marks"))?;
    ensure!(records.next().is_none(), "ambiguous café records");
    let record = CafeRecord::parse(&std::fs::read_to_string(path)?).map_err(anyhow::Error::msg)?;
    let chairs = chair_addresses(building, plan, &record)?;
    let mut verified = Vec::new();
    for at in chairs.values() {
        let mut matches = nodes.iter().enumerate().filter(|(_, n)| &n.at == at);
        let (index, node) = matches
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing chair node"))?;
        ensure!(
            matches.next().is_none()
                && node.kind == "object"
                && node.plan.as_deref() == Some(plan.id.as_str())
                && node.asset.as_deref() == Some("items/cafe_chair"),
            "ambiguous chair node"
        );
        verified.push(index);
    }
    for &index in &verified {
        if !nodes[index].possible.contains(&Action::Sit) {
            nodes[index].possible.push(Action::Sit);
        }
    }
    Ok(verified.len())
}

/// Only complete addresses are admitted. Ordering follows exact keys rather
/// than mutable placement order, display text, or a runtime building index.
pub(super) fn plan_nodes(building: &str, plan: &HousePlan) -> Result<Vec<Node>> {
    ensure!(
        !building.trim().is_empty() && !plan.id.trim().is_empty(),
        "missing property identity"
    );
    let mut nodes = BTreeMap::new();
    let mut add = |level: Option<i16>,
                   room: Option<&str>,
                   object: Option<&str>,
                   part: Option<&str>,
                   name: &str,
                   kind: &str,
                   asset: Option<&str>,
                   possible: Vec<Action>|
     -> Result<()> {
        let at = Address {
            building: building.into(),
            level,
            room: room.map(str::to_owned),
            object: object.map(str::to_owned),
            part: part.map(str::to_owned),
        };
        let path = (
            at.level,
            at.room.clone(),
            at.object.clone(),
            at.part.clone(),
        );
        let node = Node {
            at,
            name: name.into(),
            kind: kind.into(),
            asset: asset.map(str::to_owned),
            plan: Some(plan.id.clone()),
            possible,
        };
        ensure!(
            nodes.insert(path, node).is_none(),
            "duplicate property path in {building}: {name}"
        );
        Ok(())
    };
    let enter = |available: bool| {
        if available {
            vec![Action::Enter]
        } else {
            Vec::new()
        }
    };
    let entry = plan
        .levels
        .iter()
        .flat_map(|l| &l.doors)
        .any(|d| d.from == "outside" || d.to == "outside");
    add(
        None,
        None,
        None,
        None,
        building,
        "building",
        None,
        enter(entry),
    )?;
    for (index, level) in plan.levels.iter().enumerate() {
        let number = Some(i16::try_from(index)?);
        add(
            number,
            None,
            None,
            None,
            &format!("Level {index}"),
            "level",
            None,
            enter(!level.doors.is_empty() || !level.stairs.is_empty()),
        )?;
        for room in &level.rooms {
            ensure!(!room.id.trim().is_empty(), "empty room path in {building}");
            let connected = level
                .doors
                .iter()
                .any(|d| d.from == room.id || d.to == room.id);
            add(
                number,
                Some(&room.id),
                None,
                None,
                &room.id,
                &room.kind,
                None,
                enter(connected && !room.is_void()),
            )?;
        }
    }
    let mut placements = BTreeSet::new();
    for item in &plan.placements {
        ensure!(
            !item.id.trim().is_empty() && placements.insert(&item.id),
            "empty or duplicate placement in {building}: {}",
            item.id
        );
        if !matches!(placement_binding(plan, item), "room" | "threshold") {
            continue;
        }
        add(
            Some(i16::try_from(item.level)?),
            Some(&item.room),
            Some(&item.id),
            None,
            &item.id,
            "object",
            Some(&item.asset),
            Vec::new(),
        )?;
    }
    let mut parts = BTreeSet::new();
    for part in &plan.parts {
        ensure!(
            !part.id.trim().is_empty() && parts.insert(&part.id),
            "empty or duplicate part in {building}: {}",
            part.id
        );
        let (_, Some(item)) = part_binding(plan, part) else {
            continue;
        };
        let name = if part.prompt.trim().is_empty() {
            &part.id
        } else {
            &part.prompt
        };
        add(
            Some(i16::try_from(item.level)?),
            Some(&item.room),
            Some(&item.id),
            Some(&part.id),
            name,
            motion_name(part.motion),
            Some(&item.asset),
            possible(plan, part, item),
        )?;
    }
    Ok(nodes.into_values().collect())
}

/// Editor coordinates are local plan metres. The third placement component is
/// height above the corresponding floor or the real ground of an outside area.
/// Handles of placed parts are item-local, while structural handles are in plan space.
pub(super) fn plan_geometry(building: &str, plan: &HousePlan) -> Value {
    let levels: Vec<_> = plan.levels.iter().enumerate().map(|(number,level)| {
        let rooms: Vec<_> = level.rooms.iter().map(|room| json!({
            "id":room.id, "kind":room.kind, "rect":room.rect, "extra_rects":room.extra_rects,
            "void":room.is_void(), "open_to_sky":room.is_open_sky()
        })).collect();
        let doors: Vec<_> = level.doors.iter().map(|door| json!({
            "id":door.id,"from":door.from,"to":door.to,"at":door.at,"width_m":door.width_m,
            "kind":door.kind,"axis":door.axis,"wall_faces_m":door.wall_faces_m,"height_m":door.height_m
        })).collect();
        json!({"level":number,"height_m":level.height_m,"rooms":rooms,"doors":doors})
    }).collect();
    let areas: Vec<_> = plan.areas.iter().map(|area| json!({
        "id":area.id, "from":match area.from { Face::Front => "front", Face::Back => "back" },
        "rect":area.rect
    })).collect();
    let mut counts = BTreeMap::<&str, usize>::new();
    let mut unresolved = 0;
    let mut record = |binding: &'static str| {
        *counts.entry(binding).or_default() += 1;
        if !matches!(binding, "room" | "threshold" | "structural" | "exterior") {
            unresolved += 1;
        }
    };
    let placements: Vec<_> = plan
        .placements
        .iter()
        .map(|item| {
            let binding = placement_binding(plan, item);
            record(binding);
            json!({
                "id":item.id,"level":item.level,"room":item.room,"asset":item.asset,"at":item.at,
                "yaw_deg":item.yaw_deg,"pitch_deg":item.pitch_deg,"roll_deg":item.roll_deg,
                "state":item.state,"binding":binding
            })
        })
        .collect();
    let parts: Vec<_> = plan.parts.iter().map(|part| {
        let (binding, _) = part_binding(plan,part);
        record(binding);
        let opened_by = match part.opened_by {
            OpenedBy::Hand => "hand", OpenedBy::Approach => "approach", OpenedBy::Both => "both",
        };
        json!({
            "id":part.id,"level":part.level,"placement":part.placement,"handle":part.handle,
            "handle_space":if part.placement.is_some() { "placement_local" } else { "plan_metres" },
            "motion":motion_name(part.motion),"prompt":part.prompt,"nodes":part.nodes,
            "locked":part.locked,"opened_by":opened_by,"drives":part.drives,"binding":binding
        })
    }).collect();
    json!({
        "building":building,"plan":plan.id,"coordinate_space":"plan_metres",
        "front_width_m":plan.front_width_m,"depth_m":plan.depth_m,
        "levels":levels,"areas":areas,"placements":placements,"parts":parts,
        "diagnostics":{"unresolved":unresolved,"by_binding":counts}
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn installed(id: &str) -> &'static HousePlan {
        eo_kit::house_plans::all()
            .iter()
            .find(|plan| plan.id == id)
            .expect("installed plan")
    }

    #[test]
    fn cafe_keeps_exact_hierarchy_and_static_furniture() {
        let plan = installed("cafe-01");
        let building = &plan.needs.as_ref().unwrap().records[0];
        let inventory = plan_nodes(building, plan).unwrap();
        assert_eq!(inventory.len(), 3 + plan.placements.len());
        assert_eq!(inventory[0].at.building, *building);
        assert_eq!(inventory[0].at.level, None);
        let seat = inventory
            .iter()
            .find(|n| n.at.object.as_deref() == Some("seat-0"))
            .unwrap();
        assert_eq!(seat.at.level, Some(0));
        assert_eq!(seat.at.room.as_deref(), Some("shop"));
        assert_eq!(seat.asset.as_deref(), Some("items/cafe_chair"));
        assert!(seat.possible.is_empty());
        let geometry = plan_geometry(building, plan);
        assert_eq!(
            geometry["levels"][0]["rooms"][0]["rect"],
            json!([0.2, 0.2, 5.5, 6.9])
        );
        assert_eq!(geometry["levels"][0]["doors"][0]["at"], json!([3.25, 0.2]));
        assert_eq!(geometry["diagnostics"]["unresolved"], 0);
        assert_eq!(
            geometry["placements"].as_array().unwrap().len(),
            plan.placements.len()
        );
    }

    #[test]
    fn fixed_residence_keeps_real_thresholds_driven_parts_and_exterior_diagnostics() {
        let plan = installed("walk-in-stucco-home");
        // This test exercises the template, without claiming a particular fitted address.
        let nodes = plan_nodes("template-check", plan).unwrap();
        let geometry = plan_geometry("template-check", plan);
        assert_eq!(geometry["diagnostics"]["by_binding"]["exterior"], 18);
        assert_eq!(geometry["diagnostics"]["by_binding"]["structural"], 2);
        assert_eq!(geometry["diagnostics"]["unresolved"], 0);
        assert_eq!(
            nodes.iter().filter(|n| n.at.part.is_some()).count(),
            plan.parts.len() - 2
        );
        assert!(!nodes.iter().any(|n| n.at.room.as_deref() == Some("yard")));
        let bed = nodes
            .iter()
            .find(|n| n.at.object.as_deref() == Some("bed"))
            .unwrap();
        assert_eq!(bed.at.level, Some(1));
        assert_eq!(bed.at.room.as_deref(), Some("bedroom"));
        assert!(bed.possible.is_empty());
        let part = |id| {
            nodes
                .iter()
                .find(|n| n.at.part.as_deref() == Some(id))
                .unwrap()
        };
        let fridge = part("fridge_door_fresh");
        assert_eq!(fridge.at.object.as_deref(), Some("fridge"));
        assert_eq!(fridge.at.room.as_deref(), Some("kitchen"));
        assert!(matches!(fridge.possible.as_slice(), [Action::Open]));
        assert!(matches!(
            part("switch_entry_toggle").possible.as_slice(),
            [Action::Use]
        ));
        assert!(matches!(
            part("living_table_lamp_switch").possible.as_slice(),
            [Action::Use]
        ));
        assert!(part("bedroom_blind_raise_ladders").possible.is_empty());
        assert!(
            !nodes
                .iter()
                .any(|n| n.possible.iter().any(|a| matches!(a, Action::Grab)))
        );
        let placements = geometry["placements"].as_array().unwrap();
        let floor = placements
            .iter()
            .find(|r| r["id"] == "floor_bath_door")
            .unwrap();
        assert_eq!(floor["binding"], "threshold");
        assert_eq!(floor["at"], json!([2.175, 6.57, 0.003]));
        let parts = geometry["parts"].as_array().unwrap();
        let back = parts.iter().find(|p| p["id"] == "back_door").unwrap();
        assert_eq!(back["handle_space"], "plan_metres");
        assert_eq!(back["binding"], "structural");
        let door = parts
            .iter()
            .find(|p| p["id"] == "fridge_door_fresh")
            .unwrap();
        assert_eq!(door["handle_space"], "placement_local");
    }

    #[test]
    fn linked_switches_require_a_shared_lamp_and_an_available_manual_control() {
        let mut plan = installed("walk-in-stucco-home").clone();
        let index = plan.parts.iter().position(|p| p.id == "switch_entry_toggle").unwrap();
        let actions = |plan: &HousePlan| {
            plan_nodes("template-check", plan).unwrap().into_iter()
                .find(|n| n.at.part.as_deref() == Some("switch_entry_toggle"))
                .unwrap().possible
        };
        assert_eq!(actions(&plan), [Action::Use]);
        plan.parts[index].locked = true;
        assert!(actions(&plan).is_empty());
        plan.parts[index].locked = false;
        plan.parts[index].opened_by = OpenedBy::Approach;
        assert!(actions(&plan).is_empty());
        plan.parts[index].opened_by = OpenedBy::Hand;
        plan.parts[index].drives.retain(|id| id != "living_light");
        assert!(actions(&plan).is_empty());
    }

    #[test]
    fn unresolved_objects_are_visible_without_inventing_a_parent_or_losing_the_plan() {
        let mut plan = installed("walk-in-stucco-home").clone();
        let nodes = plan_nodes("template-check", &plan).unwrap();
        let addresses = |nodes: &[Node]| {
            nodes
                .iter()
                .map(|n| {
                    (
                        n.at.level,
                        n.at.room.clone(),
                        n.at.object.clone(),
                        n.at.part.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        plan.placements.reverse();
        plan.parts.reverse();
        assert_eq!(
            addresses(&nodes),
            addresses(&plan_nodes("template-check", &plan).unwrap())
        );
        let bed = plan.placements.iter_mut().find(|p| p.id == "bed").unwrap();
        bed.room = "unassigned".into();
        let fridge = plan
            .parts
            .iter_mut()
            .find(|p| p.id == "fridge_door_fresh")
            .unwrap();
        fridge.level = 0;
        let reduced = plan_nodes("template-check", &plan).unwrap();
        assert_eq!(reduced.len(), nodes.len() - 2);
        assert!(
            !reduced.iter().any(|n| n.at.object.as_deref() == Some("bed")
                || n.at.part.as_deref() == Some("fridge_door_fresh"))
        );
        let geometry = plan_geometry("template-check", &plan);
        assert_eq!(geometry["diagnostics"]["unresolved"], 2);
        assert_eq!(geometry["diagnostics"]["by_binding"]["unresolved_room"], 1);
        assert_eq!(geometry["diagnostics"]["by_binding"]["level_mismatch"], 1);
        plan.placements.push(plan.placements[0].clone());
        assert!(plan_nodes("template-check", &plan).is_err());
    }
}
