//! CPU evidence from an already fitted shop and the caller's original
//! population. Only this isolated test commissions a menu and creates tags.
use super::super::{meal_service, property_chairs, property_inventory, property_package};
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceIndex, PlaceKind};
use eo_render::enterable::KitEntry;
use eo_sim::{
    LifeSim,
    interaction::{Use, fixture},
    property::{
        Access, Action, Actor, Address, Document, Principal, Registry, SCHEMA, Scope, Tag,
        cafe_tenant, same_building,
    },
    venues::{SmartSlotKind, Venue},
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path, sync::Arc};

const PRICE_CENTS: u32 = 325;

struct Chair {
    address: Address,
    slot: u32,
    group: u16,
    evidence: Value,
}

// Walk the measured room in both directions. Only the original furniture key
// may select a placement, even when filtering has compacted the slot list.
fn reachable(entry: &KitEntry, room: &Venue) -> Result<Vec<Chair>> {
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == "cafe-01")
        .context("missing café-01 plan")?;
    let original = crate::shops::venue(entry).context("missing authored shop layout")?;
    let source = original
        .cafe
        .as_ref()
        .context("missing authored chair marks")?;
    let addresses = property_inventory::chair_addresses(&entry.id, plan, source)?;
    let mut candidates = Vec::new();
    for seat in room
        .slots
        .iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat && s.is_free())
    {
        let Some((identity, pan)) = room.measured_pan(seat.id) else {
            continue;
        };
        let ordinal = identity.key as u32 as usize;
        let address = addresses.get(&ordinal).context("unknown chair key")?;
        ensure!(
            identity.key == crate::house_items::chair_key(&entry.id, ordinal)
                && identity.venue == room.id
                && identity.slot == seat.id,
            "wrong measured chair identity"
        );
        let Some((mark, side)) = room.chair_aisle(seat.id) else {
            continue;
        };
        let entering = room.find_path(room.entrance_inside, seat.pos);
        let leaving = room.find_path(seat.pos, room.entrance_outside);
        if entering.last() != Some(&mark) || leaving.first() != Some(&mark) {
            continue;
        }
        let item = plan
            .placements
            .iter()
            .find(|p| Some(&p.id) == address.object.as_ref())
            .context("missing original chair")?;
        let evidence = json!({
            "at": address, "asset": item.asset, "placement_m": item.at, "original_ordinal": ordinal,
            "slot": seat.id, "table_group": seat.group, "chair_key": identity.key.to_string(),
            "measurement_generation": identity.generation, "fixture": fixture(room.id, seat.id).to_string(),
            "position": seat.pos, "heading": seat.heading, "pan": pan, "standing_mark": mark,
            "side": side, "entry_path": entering, "exit_path": leaving
        });
        candidates.push((
            ordinal,
            Chair {
                address: address.clone(),
                slot: seat.id,
                group: seat.group,
                evidence,
            },
        ));
    }
    candidates.sort_by_key(|(ordinal, _)| *ordinal);
    Ok(candidates.into_iter().map(|(_, chair)| chair).collect())
}

fn register(
    life: &mut LifeSim,
    entry: &Arc<KitEntry>,
    items: &crate::house_items::HouseItems,
    report: &mut Value,
) -> Result<u32> {
    let mut layout = crate::shops::fitted_venue(entry, Some(items)).context("unfitted café")?;
    items.seat_supports(entry, &mut layout);
    meal_service::floor::fit(entry, items, &mut layout).map_err(anyhow::Error::msg)?;
    let chairs = meal_service::Chairs::default();
    chairs.scan(entry, items, &layout);
    let survey = meal_service::survey(entry, items, &layout);
    let venue = life.venues.register(layout);
    life.enable_cafe_life = true;
    let mut audit = meal_service::register_installed(life, venue, survey, PRICE_CENTS);
    let room = life
        .venues
        .get_mut(venue)
        .context("missing newly registered venue")?;
    if audit.chair_aisles_registered != 0 {
        audit.measured_surfaces = chairs.install(room);
    }
    report["service"] = json!({
        "venue": venue, "price_cents": PRICE_CENTS, "examined": audit.examined,
        "round_seats": audit.round_seats, "excluded_stools": audit.excluded_stools,
        "verified": audit.verified, "registered": audit.registered,
        "chair_aisles": audit.chair_aisles_registered, "measured_pans": audit.measured_surfaces,
        "reason": audit.reason, "outside": room.entrance_outside,
        "door": room.door_center, "inside": room.entrance_inside
    });
    ensure!(
        audit.reason.is_none() && audit.registered > 0 && audit.measured_surfaces > 0,
        "measured service unavailable: {audit:?}"
    );
    life.refresh_resident_meal_venue(venue);
    Ok(venue)
}

fn verify(
    life: &LifeSim,
    place: u32,
    venue: u32,
    chair: &Chair,
    actor: Actor,
    expected: bool,
) -> Result<Value> {
    let registry = life
        .property_registry()
        .context("missing property registry")?;
    let citizen = life
        .citizens
        .iter()
        .find(|c| c.id == actor.resident)
        .context("missing resident")?;
    let permission = registry.decide(actor, &chair.address, Action::Sit);
    let station = life.property_station(citizen, place, venue, chair.slot);
    let contact =
        life.interactions
            .property_allowed_actor(actor, fixture(venue, chair.slot), Use::Sit);
    ensure!(
        permission.allowed == expected && station == expected && contact == expected,
        "permission mismatch for resident {} at {:?}: registry={:?} station={station} contact={contact}",
        actor.resident,
        chair.address,
        permission
    );
    Ok(json!({
        "actor": actor, "at": chair.address, "slot": chair.slot, "registry": permission,
        "station": station, "contact": contact
    }))
}

fn tenant(places: &PlaceIndex, building: &str, place: u32, report: &mut Value) -> Result<()> {
    let bare = building.strip_prefix("sf-building-").unwrap_or(building);
    let tenants: BTreeSet<_> = places
        .by_building(building)
        .iter()
        .chain(places.by_building(bare))
        .copied()
        .collect();
    report["tenant_ids"] = json!(tenants);
    report["tenants"] = Value::Array(
        tenants
            .iter()
            .filter_map(|&id| places.get(id))
            .map(|p| {
                json!({"place":p.id, "building":p.building_id, "kind":format!("{:?}",p.kind),
            "name":p.name, "door":p.door.pos})
            })
            .collect(),
    );
    let selected = cafe_tenant(places, building);
    report["cafe_tenant"] = json!(selected);
    ensure!(
        selected == Some(place) && tenants.contains(&place),
        "wrong or ambiguous café address: {tenants:?}"
    );
    let tenant = places.get(place).context("missing café tenant")?;
    ensure!(
        tenant.id == place
            && tenant.kind == PlaceKind::Cafe
            && same_building(&tenant.building_id, building),
        "wrong café tenancy or noncanonical building"
    );
    Ok(())
}

fn exercise(
    life: &mut LifeSim,
    entry: &Arc<KitEntry>,
    items: &crate::house_items::HouseItems,
    place: u32,
    actor: u32,
    report: &mut Value,
) -> Result<Vec<u8>> {
    ensure!(
        life.venues.len() == 0 && life.property_registry().is_none(),
        "expected an untouched population"
    );
    ensure!(
        entry.interior.template == Some("cafe-01"),
        "expected an installed café-01"
    );
    tenant(&life.places, &entry.id, place, report)?;
    let mut roster: Vec<_> = life
        .citizens
        .iter()
        .filter(|c| c.profile.household_id != eo_sim::output::ID_NONE)
        .map(|c| Actor {
            resident: c.id,
            household: c.profile.household_id,
        })
        .collect();
    roster.sort_unstable();
    let owner = *roster
        .iter()
        .find(|a| a.resident == actor)
        .context("actor absent from original roster")?;
    let other = *roster
        .iter()
        .find(|a| a.resident != actor && a.household != owner.household)
        .context("missing independent second resident")?;
    let scope = Scope {
        map: "sf".into(),
        world: 0,
        seed: life.seed,
    };
    report["scope"] = json!(scope);
    report["roster_size"] = json!(roster.len());
    report["owner"] = json!(owner);
    report["other"] = json!(other);
    let venue = register(life, entry, items, report)?;
    let room = life.venues.get(venue).context("missing registered café")?;
    let chairs = reachable(entry, room)?;
    report["reachable"] = Value::Array(chairs.iter().map(|c| c.evidence.clone()).collect());
    // The standing mark may be routable on the venue grid yet clip a
    // rotated table in the installed world. Check every physical box before
    // making an isolated reservation. Preserve rejected stations as evidence.
    let fitted = entry
        .interior
        .template
        .and_then(|id| items.plan(id))
        .context("missing installed plan")?;
    let pose = entry.interior.plan_pose.as_ref().context("unplaced café")?;
    let boxes = items.colliders(fitted, &entry.id, pose);
    let furniture = eo_sim::spatial::solid::Solids::new(
        boxes
            .iter()
            .enumerate()
            .map(|(i, b)| super::site_probe::box_shape(i as u64 + 1, b))
            .collect(),
    )?;
    const BODY: f64 = 0.34; // native fixed-seat walking envelope
    let clear: Vec<_> = chairs
        .iter()
        .filter(|c| {
            room.chair_aisle(c.slot)
                .is_some_and(|(p, _)| furniture.clear(p, p, BODY, 1.84))
        })
        .collect();
    report["standing_check"] = json!({"radius":BODY,"height":1.84,"box_count":boxes.len(),
        "clear_slots":clear.iter().map(|c|c.slot).collect::<Vec<_>>()});
    let granted = *clear
        .first()
        .context("no measured chair clears the installed furniture")?;
    let denied = chairs
        .iter()
        .filter(|c| c.slot != granted.slot)
        .find(|c| c.group == granted.group)
        .or_else(|| chairs.iter().find(|c| c.slot != granted.slot))
        .context("no second reachable measured chair")?;
    report["granted"] = json!(granted.address);
    report["denied"] = json!(denied.address);
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == "cafe-01")
        .context("missing plan")?;
    let mut nodes = property_inventory::plan_nodes(&entry.id, plan)?;
    property_inventory::mark_sit(&entry.id, plan, &mut nodes)?;
    let make_tag = |chair: &Chair, access: Access| -> Result<Tag> {
        let node = nodes
            .iter()
            .find(|n| n.at == chair.address)
            .context("missing chair inventory")?;
        ensure!(
            node.possible.contains(&Action::Sit),
            "unsupported authored seat"
        );
        let mut tag = Tag::new(node);
        tag.access = access;
        tag.actions = Some(vec![Action::Sit]);
        if access == Access::Private {
            tag.owner = Some(Principal::Resident(owner.resident));
        }
        Ok(tag)
    };
    let doc = Document {
        version: SCHEMA,
        scope: scope.clone(),
        tags: vec![
            make_tag(granted, Access::Private)?,
            make_tag(denied, Access::Locked)?,
        ],
    };
    let bytes = serde_json::to_vec_pretty(&property_package::Bound::new(doc, &roster))?;
    // Re-read the exact bytes through the same population and source checks
    // as the interactive builder before publishing a reusable rule file.
    let doc = property_package::Bound::read(&bytes, &roster)?;
    let paths = eo_data::DataPaths::discover()?;
    let installed = property_package::load_nodes(&paths.repo_root, &scope, &doc, &life.places)?;
    life.install_properties(Registry::compile(doc, &scope, installed, &roster)?, &scope)?;
    let mut checks = Vec::new();
    for revision in [1, 2] {
        let count = property_chairs::check_installed(life, entry, venue, revision)?;
        let site = life
            .observed_property(place)
            .context("missing live property")?;
        ensure!(
            site.revision == revision && site.slots.len() == count,
            "wrong publication"
        );
        checks.push(json!({
            "revision": revision, "bound_chairs": count,
            "checks": [
                verify(life,place,venue,granted,owner,true)?,
                verify(life,place,venue,granted,other,false)?,
                verify(life,place,venue,denied,owner,false)?
            ]
        }));
    }
    report["publications"] = Value::Array(checks);
    Ok(bytes)
}

pub(super) fn check(
    dir: &Path,
    life: &mut LifeSim,
    entry: &Arc<KitEntry>,
    items: &crate::house_items::HouseItems,
    place: u32,
    actor: u32,
) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "expected an existing isolated evidence directory"
    );
    let mut report = json!({
        "building":entry.id, "building_index":entry.building, "plan":entry.interior.template,
        "requested_place":place, "requested_actor":actor, "floor_y":entry.floor,
        "mouth":entry.mouth, "normal":entry.normal,
        "proof":"installed furniture, in-room routes and native Sit permissions"
    });
    let result = exercise(life, entry, items, place, actor, &mut report)
        .and_then(|bytes| Ok(fs::write(dir.join("tags.json"), bytes)?));
    report["status"] = json!(if result.is_ok() {
        "verified"
    } else {
        "rejected"
    });
    if let Err(error) = &result {
        report["error"] = json!(format!("{error:#}"));
    }
    fs::write(
        dir.join("binding.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::places::{DoorAnchor, Place};

    fn address() -> String {
        let plan = eo_kit::house_plans::all()
            .iter()
            .find(|p| p.id == "cafe-01")
            .unwrap();
        plan.needs.as_ref().unwrap().records[0].clone()
    }

    fn place(building: &str, kind: PlaceKind) -> Place {
        Place {
            id: 0,
            building_id: building.into(),
            name: String::new(),
            kind,
            door: DoorAnchor {
                pos: [0., 0.],
                normal: [0., 1.],
            },
            centroid: [0., -1.],
            residential_units: u32::from(kind == PlaceKind::Home),
            storeys: 1,
            open_hours: kind.default_open_hours(),
        }
    }

    #[test]
    fn shared_building_grants_only_the_unique_cafe_tenant() {
        let building = address();
        let bare = building.strip_prefix("sf-building-").unwrap();
        let places = PlaceIndex::from_places(vec![
            place(bare, PlaceKind::Home),
            place(bare, PlaceKind::Cafe),
            place(bare, PlaceKind::Restaurant),
            place(bare, PlaceKind::Workplace),
        ]);
        let mut report = json!({});
        tenant(&places, &building, 1, &mut report).unwrap();
        assert_eq!(report["tenant_ids"], json!([0, 1, 2, 3]));
        assert_eq!(report["cafe_tenant"], 1);
        for other in [0, 2, 3] {
            assert!(tenant(&places, &building, other, &mut report).is_err());
        }
        assert!(tenant(&places, &format!("sf-building-{building}"), 1, &mut report).is_err());
    }

    #[test]
    fn duplicate_cafes_are_ambiguous_even_across_aliases() {
        let building = address();
        let bare = building.strip_prefix("sf-building-").unwrap();
        for second in [bare, building.as_str()] {
            let places = PlaceIndex::from_places(vec![
                place(bare, PlaceKind::Cafe),
                place(bare, PlaceKind::Home),
                place(second, PlaceKind::Cafe),
            ]);
            let mut report = json!({});
            for id in [0, 2] {
                assert!(tenant(&places, &building, id, &mut report).is_err());
            }
            assert_eq!(report["tenant_ids"], json!([0, 1, 2]));
            assert!(report["cafe_tenant"].is_null());
        }
    }
}
