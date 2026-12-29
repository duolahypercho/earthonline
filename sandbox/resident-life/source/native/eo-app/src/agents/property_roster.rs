//! One-time builder export for `property_tags inventory`. The simulation is
//! the source of identities. Only the inventory reader supplies plans, room
//! labels and possible actions. No tags or permissions are created here.
use super::{planning, property_package};
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceIndex, PlaceKind};
use eo_sim::{
    LifeSim,
    output::ID_NONE,
    property::{Actor, Document, Registry, SCHEMA, Scope},
};
use serde::Serialize;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

const VARIABLE: &str = "EO_NPC_PROPERTY_ROSTER_OUT";

/// Keep this wire shape in sync with examples/property_tags.rs::Population.
#[derive(Serialize)]
struct Population {
    scope: Scope,
    actors: Vec<Actor>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    buildings: Vec<String>,
}

fn key(id: &str) -> &str {
    id.strip_prefix("sf-building-").unwrap_or(id)
}

/// Only the SF reader supports catalog-only addresses. Never add an alias
/// for an existing authored plan or invent a name for an unmapped building.
fn addresses(
    catalog: &PlaceIndex,
    ids: BTreeSet<u32>,
    installed: &[serde_json::Value],
) -> Result<Vec<String>> {
    let mut known = BTreeSet::new();
    for site in installed {
        let id = site["id"].as_str().context("missing installed building ID")?;
        ensure!(known.insert(key(id)), "ambiguous installed property {id}");
    }
    let mut buildings = BTreeSet::new();
    for id in ids {
        let Some(place) = catalog.get(id) else { continue };
        let source = place.building_id.as_str();
        let bare = key(source);
        if bare.is_empty() || known.contains(bare) || buildings.contains(source) {
            continue;
        }
        ensure!(
            !bare.starts_with("sf-building-")
                && (source == bare || catalog.by_building(bare).is_empty()),
            "ambiguous catalog building {source}"
        );
        let node = property_package::building_node(catalog, source)?;
        node.at.check()?;
        buildings.insert(source.to_owned());
    }
    Ok(buildings.into_iter().collect())
}

fn population(life: &LifeSim, scope: Scope, repo: Option<&Path>) -> Result<Population> {
    scope.check()?;
    ensure!(scope.seed == life.seed, "wrong property population seed");
    if let Some(status) = life.resident_archive_status() {
        let map = &status["map"];
        ensure!(
            map.is_object() && map["world"].as_u64() == Some(u64::from(scope.world))
                && (map["id"].as_str() == Some(scope.map.as_str())
                    || (map["id"].is_null() && scope.map == "sf")),
            "property roster disagrees with the resident archive"
        );
    }

    // Match property_package::install, including family members outside the
    // smaller daily planner cohort. A shared household is a legitimate grant.
    let mut actors = Vec::new();
    let mut walkers = BTreeSet::new();
    let mut places = BTreeSet::new();
    for c in &life.citizens {
        if c.profile.household_id == ID_NONE {
            continue;
        }
        ensure!(c.walker_id != ID_NONE && walkers.insert(c.walker_id),
            "missing or duplicate property walker");
        actors.push(Actor { resident: c.id, household: c.profile.household_id });
        if scope.map == "sf" {
            if !c.profile.is_unhoused
                && life.places.get(c.home_place).is_some_and(|p| p.kind == PlaceKind::Home)
            {
                places.insert(c.home_place);
            }
            for block in &c.schedule {
                if !block.is_dog_walk
                    && (matches!(block.place_kind, PlaceKind::Workplace | PlaceKind::School)
                        || block.is_cashier_shift)
                    && life.places.get(block.place_id).is_some_and(|p| p.kind == block.place_kind)
                {
                    places.insert(block.place_id);
                }
            }
        }
    }
    ensure!(!actors.is_empty(), "no active property residents");
    actors.sort_unstable();
    if let Some(registry) = life.property_registry() {
        ensure!(registry.scope() == &scope && registry.actors().eq(actors.iter().copied()),
            "property roster disagrees with the installed registry");
    }
    let doc = Document { version: SCHEMA, scope: scope.clone(), tags: Vec::new() };
    Registry::compile(doc, &scope, Vec::new(), &actors)?;
    let buildings = if places.is_empty() {
        Vec::new()
    } else {
        let repo = repo.context("missing property repository")?;
        let installed = property_package::inventory(repo, &scope)?;
        addresses(&life.places, places, &installed)?
    };
    Ok(Population { scope, actors, buildings })
}

/// Publish a complete file without replacing an existing export. A hard
/// link in the same directory preserves create-new semantics even if two
/// builders finish concurrently.
fn write_new(path: &Path, population: &Population) -> Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    ensure!(path.is_absolute() && path.file_name().is_some(), "expected absolute roster file");
    let mut bytes = serde_json::to_vec(population)?;
    bytes.push(b'\n');
    let tmp = path.with_file_name(format!(
        ".eo-property-roster-{}-{}.tmp", std::process::id(), SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = File::create_new(&tmp)?;
    let result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::hard_link(&tmp, path).context("cannot publish a new property roster")?;
        Ok(())
    })();
    let cleanup = fs::remove_file(tmp);
    result?;
    cleanup?;
    Ok(())
}

/// Call once on the successful interactive builder, before warmup. The
/// caller owns the local-play, crowd and replay gates.
pub(super) fn export(life: &LifeSim, map_id: Option<&str>, repo: Option<&Path>) -> Result<()> {
    let Some(path) = std::env::var_os(VARIABLE) else { return Ok(()) };
    let path = Path::new(&path);
    ensure!(path.is_absolute(), "expected absolute property roster file");
    let (_, _, world) = planning::day_profile()?;
    let scope = Scope { map: map_id.unwrap_or("sf").to_owned(), world, seed: life.seed };
    write_new(path, &population(life, scope, repo)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::places::{DoorAnchor, Place};
    use eo_sim::{
        Network,
        stalls::{ParkingDims, StallRegistry},
        standards::{SignalTiming, Standards},
        venues::VenueRegistry,
    };
    use serde_json::json;
    use std::sync::Arc;

    fn catalog() -> PlaceIndex {
        let place = |id: &str, kind: PlaceKind, x: f64| Place {
            id: 0, building_id: id.into(), name: "Surveyed frontage".into(), kind,
            door: DoorAnchor { pos: [x, 0.], normal: [0., 1.] },
            centroid: [x, -4.], residential_units: u32::from(kind == PlaceKind::Home),
            storeys: 2, open_hours: kind.default_open_hours(),
        };
        PlaceIndex::from_places(vec![
            place("20", PlaceKind::Home, 0.),
            place("30", PlaceKind::Workplace, 20.),
            place("30", PlaceKind::Cafe, 22.),
            place("", PlaceKind::Home, 55.),
        ])
    }

    fn scope() -> Scope {
        Scope { map: "test-town".into(), world: 3, seed: 5 }
    }

    #[test]
    fn property_roster_uses_only_catalog_buildings_and_skips_plan_aliases() {
        let catalog = catalog();
        let ids = BTreeSet::from([0, 1, 2, 3, ID_NONE]);
        assert_eq!(addresses(&catalog, ids.clone(), &[]).unwrap(), ["20", "30"]);
        let plan = json!({"id":"sf-building-20"});
        assert_eq!(addresses(&catalog, ids, &[plan]).unwrap(), ["30"]);
        let mut rows = catalog.all().to_vec();
        rows[3].building_id = "sf-building-30".into();
        assert!(addresses(&PlaceIndex::from_places(rows), BTreeSet::from([3]), &[]).is_err());
    }

    #[test]
    fn property_roster_matches_live_identity_and_installed_scope() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        let mut life = LifeSim::new(
            5, Arc::new(catalog()), StallRegistry::new(ParkingDims::bundled().unwrap()),
            VenueRegistry::new(),
        );
        life.enable_vehicles = false;
        life.populate_near(&net, [0., 0.], 400., 2, 0.);
        life.citizens[1].profile.household_id = life.citizens[0].profile.household_id;
        let roster = population(&life, scope(), None).unwrap();
        assert_eq!(roster.actors.len(), 2);
        assert_eq!(roster.actors[0].household, roster.actors[1].household);
        assert!(roster.buildings.is_empty());
        let doc = Document { version: SCHEMA, scope: scope(), tags: Vec::new() };
        let registry = Registry::compile(doc, &scope(), Vec::new(), &roster.actors).unwrap();
        life.install_properties(registry, &scope()).unwrap();
        assert!(population(&life, scope(), None).is_ok());
        assert!(population(&life, Scope { world: 4, ..scope() }, None).is_err());
        assert!(population(&life, Scope { seed: 8, ..scope() }, None).is_err());
        assert!(population(&life, Scope { map: "other".into(), ..scope() }, None).is_err());
        life.citizens[1].profile.household_id += 1;
        assert!(population(&life, scope(), None).is_err());
    }

    #[test]
    fn property_roster_writes_the_inventory_wire_shape_once() {
        #[derive(serde::Deserialize)]
        struct Input {
            scope: Scope,
            actors: Vec<Actor>,
            #[serde(default)]
            buildings: Vec<String>,
        }
        let output = std::env::temp_dir().join(format!(
            "eo-property-roster-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        let roster = Population {
            scope: scope(),
            actors: vec![Actor { resident: 3, household: 9 }],
            buildings: Vec::new(),
        };
        assert!(write_new(Path::new("relative.json"), &roster).is_err());
        write_new(&output, &roster).unwrap();
        let bytes = fs::read(&output).unwrap();
        let input: Input = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(input.scope, roster.scope);
        assert_eq!(input.actors, roster.actors);
        assert!(input.buildings.is_empty());
        assert!(write_new(&output, &roster).is_err());
        assert_eq!(fs::read(&output).unwrap(), bytes);
        fs::remove_file(output).unwrap();
    }
}
