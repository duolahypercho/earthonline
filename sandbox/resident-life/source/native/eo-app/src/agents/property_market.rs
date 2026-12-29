//! Bay Market's authored retail floor, for the offline editor and the
//! same property package reader in the app. These are standing marks.
//! Only the loaded market can prove a live route, terminal or hand contact.
use anyhow::{Context, Result, ensure};
use eo_assets::{AssetRef, glb};
use eo_sim::{
    property::{Action, Address, Node},
    venues::market::MarketFloor,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

pub(crate) const BUILDING: &str = "79377222";
const PLAN: &str = "bay-market";
const NAME: &str = "Bay Market";
const METADATA: &str = "public/data/sf/building-metadata/v1/tile_7_-4.json";
const MANIFEST: &str = "public/assets/buildings/supermarket/bay-market.provenance.json";
const ROOT: &str = "/assets/buildings/supermarket/";
const SHELL: &str = "/assets/buildings/supermarket/bay-market-shell.glb";
const ROOM: &str = "retail-floor";
type Point = [f64; 3];
type Bounds = [Point; 2];

#[derive(Deserialize)]
struct Manifest {
    #[serde(flatten)]
    asset: AssetRef,
    building_id: String,
    name: String,
    address: String,
    footprint_m: [f64; 2],
    ceiling_height_m: f64,
    boxes: Vec<Bounds>,
    doors: Doors,
    smart_objects: Stations,
    parts: Vec<Part>,
}

#[derive(Deserialize)]
struct Doors {
    left: Leaf,
    right: Leaf,
    trigger_center_local: Point,
    trigger_radius_m: f64,
    slide_distance_m: f64,
}

#[derive(Deserialize)]
struct Leaf {
    #[serde(flatten)]
    asset: AssetRef,
    bounds: Bounds,
}

#[derive(Deserialize)]
struct Part {
    #[serde(flatten)]
    asset: AssetRef,
    name: String,
    placements: Vec<Placement>,
}

#[derive(Deserialize)]
struct Placement {
    pos: Point,
    yaw_deg: f64,
    scale: Point,
}

#[derive(Deserialize)]
struct Stations {
    entrance: Entrance,
    cart_dispensers: Vec<Mark>,
    shelf_browse_slots: Vec<Mark>,
    checkout_lanes: Vec<Lane>,
}

#[derive(Deserialize)]
struct Entrance {
    local: Point,
    approach_outside_local: Point,
    vestibule_inside_local: Point,
    opening_width_m: f64,
    trigger_radius_m: f64,
}

#[derive(Deserialize)]
struct Mark {
    id: String,
    #[serde(default)]
    zone: String,
    local: Point,
    facing: [f64; 2],
}

#[derive(Deserialize)]
struct Lane {
    lane: usize,
    shopper_local: Point,
    cashier_local: Point,
    queue_locals: Vec<Point>,
}

fn check_tenancy(tile: &Value) -> Result<()> {
    let record = &tile["buildings"][BUILDING];
    let units = record["groundFloor"]["units"]
        .as_array()
        .context("missing market tenancies")?;
    ensure!(
        tile["schema"] == "eo-building-metadata-v1"
            && record["id"] == 79377222
            && record["footprint"]["vertices"] == 4
            && record["enterable"]["access"] == "public"
            && record["enterable"]["levels"] == json!([0])
            && record["residentialUnits"].is_null(),
        "unexpected Bay Market building identity"
    );
    let mut markets = units.iter().filter(|u| u["category"] == "supermarket");
    let store = markets.next().context("missing supermarket tenant")?;
    ensure!(
        markets.next().is_none() && store["subtype"] == "grocery",
        "ambiguous Bay Market tenant"
    );
    Ok(())
}

// Resolve only the paths this installed package actually owns. Do not
// follow an arbitrary URL from a modified manifest to another asset tree.
fn verify(repo: &Path, asset: &AssetRef, expected: &str) -> Result<Vec<u8>> {
    ensure!(
        asset.url == expected
            && (1..=16 * 1024 * 1024).contains(&asset.bytes)
            && asset.sha256.len() == 64
            && asset.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "unexpected market asset reference: {}",
        asset.url
    );
    let bytes = glb::read_verified(&asset.path(repo), asset)?;
    ensure!(
        bytes.len() >= 20
            && &bytes[..4] == b"glTF"
            && bytes[4..8] == 2u32.to_le_bytes()
            && bytes[8..12] == (bytes.len() as u32).to_le_bytes()
            && &bytes[16..20] == b"JSON",
        "invalid market GLB {}",
        asset.url
    );
    Ok(bytes)
}

fn check_assets(repo: &Path, manifest: &Manifest) -> Result<()> {
    verify(repo, &manifest.asset, SHELL)?;
    verify(
        repo,
        &manifest.doors.left.asset,
        &format!("{ROOT}door-left.glb"),
    )?;
    verify(
        repo,
        &manifest.doors.right.asset,
        &format!("{ROOT}door-right.glb"),
    )?;
    let mut seen = BTreeSet::new();
    for part in &manifest.parts {
        ensure!(
            !part.name.is_empty()
                && part
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && seen.insert(part.name.as_str()),
            "invalid or duplicate market part {}",
            part.name
        );
        let folder = ["parts", "goods/drinks", "goods/fresh", "goods/pantry"]
            .into_iter()
            .find(|folder| part.asset.url == format!("{ROOT}{folder}/{}.glb", part.name))
            .context("outside market asset tree")?;
        let bytes = verify(
            repo,
            &part.asset,
            &format!("{ROOT}{folder}/{}.glb", part.name),
        )?;
        if part.name == "checkout-lane" {
            // The native checkout measurement uses these three material
            // runs. Presence alone does not certify a world-space terminal.
            let (model, _) = glb::cook_glb_with_uv0(&bytes)?;
            for name in ["bay-nfc-glow", "glass-deli", "bay-scanner-red"] {
                let mut materials = model
                    .materials
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.name == name);
                let (id, _) = materials.next().context("missing checkout material")?;
                ensure!(
                    materials.next().is_none()
                        && model
                            .parts
                            .iter()
                            .filter(|p| p.material as usize == id && p.index_count > 0)
                            .count()
                            == 1,
                    "unverified checkout mesh {name}"
                );
            }
        }
    }
    for name in [
        "checkout-lane",
        "cart-corral",
        "produce-island",
        "gondola-aisle",
        "cooler-bay",
        "deli-counter",
    ] {
        ensure!(seen.contains(name), "missing market fixture {name}");
    }
    Ok(())
}

fn xz([x, _, z]: Point) -> [f64; 2] {
    [x, z]
}
fn plan_point([x, y, z]: Point) -> Point {
    [x, z, y]
}

fn floor(manifest: &Manifest) -> Result<MarketFloor> {
    ensure!(
        manifest.building_id == BUILDING
            && manifest.name == NAME
            && manifest.footprint_m == [24., 24.]
            && manifest.ceiling_height_m.is_finite()
            && manifest.ceiling_height_m > 0.
            && manifest.address.trim() == "182 2nd Street, San Francisco, CA",
        "wrong Bay Market site"
    );
    let (slab, obstacles) = manifest
        .boxes
        .split_first()
        .context("missing market floor")?;
    ensure!(
        *slab == [[0., -0.4, 0.], [24., 0., 24.]]
            && obstacles
                .iter()
                .flatten()
                .all(|p| (0. ..=24.).contains(&p[0])
                    && (0. ..=24.).contains(&p[2])
                    && (0. ..=manifest.ceiling_height_m).contains(&p[1])),
        "invalid market slab or fixture extents"
    );
    let floor = MarketFloor::new([0., 0.], [1., 0.], [0., 1.], obstacles, 0.34)
        .context("invalid market floor geometry")?;
    let entry = &manifest.smart_objects.entrance;
    let doors = &manifest.doors;
    let [left, right] = [&doors.left, &doors.right];
    ensure!(
        entry.local[1] == 0.
            && entry.local[2] == 0.
            && entry.approach_outside_local == [entry.local[0], 0., -1.5]
            && entry.vestibule_inside_local == [entry.local[0], 0., 1.5]
            && entry.local == doors.trigger_center_local
            && entry.trigger_radius_m == doors.trigger_radius_m
            && doors.trigger_radius_m > 0.
            && doors.slide_distance_m > 0.
            && entry.opening_width_m > 0.68
            && (entry.local[0] - entry.opening_width_m * 0.5
                ..=entry.local[0] + entry.opening_width_m * 0.5)
                .contains(&left.bounds[0][0])
            && left.bounds[1][0] < entry.local[0]
            && right.bounds[0][0] > entry.local[0]
            && right.bounds[1][0] <= entry.local[0] + entry.opening_width_m * 0.5
            && [left, right]
                .iter()
                .all(|leaf| (0..3).all(|i| leaf.bounds[0][i] < leaf.bounds[1][i])
                    && leaf.bounds[1][1] <= manifest.ceiling_height_m)
            && floor.clear(
                xz(entry.approach_outside_local),
                xz(entry.vestibule_inside_local)
            ),
        "inconsistent Bay Market entrance"
    );
    Ok(floor)
}

struct Inventory {
    nodes: Vec<Node>,
    geometry: Value,
}

fn node(at: Address, name: &str, kind: &str, asset: &str, possible: Vec<Action>) -> Node {
    Node {
        at,
        name: name.into(),
        kind: kind.into(),
        asset: Some(asset.into()),
        plan: Some(PLAN.into()),
        possible,
    }
}

fn inventory(manifest: &Manifest, digest: &str) -> Result<Inventory> {
    let floor = floor(manifest)?;
    let stations = &manifest.smart_objects;
    ensure!(
        stations.cart_dispensers.len() == 2
            && stations.shelf_browse_slots.len() == 22
            && stations.checkout_lanes.len() == 3,
        "unexpected Bay Market station counts"
    );
    let building = Address::building(BUILDING);
    let level = Address {
        level: Some(0),
        ..building.clone()
    };
    let room = Address {
        room: Some(ROOM.into()),
        ..level.clone()
    };
    let mut nodes = vec![
        node(building, NAME, "building", SHELL, vec![Action::Enter]),
        node(level, "Ground floor", "level", SHELL, vec![Action::Enter]),
        node(
            room.clone(),
            "Public retail floor",
            "retail",
            SHELL,
            vec![Action::Enter],
        ),
    ];
    let mut placements = Vec::new();
    let mut points = Vec::new();
    let mut ids = BTreeSet::new();
    let mut add = |id: &str,
                   label: &str,
                   role: &str,
                   zone: &str,
                   point: Point,
                   facing: [f64; 2],
                   asset: &str,
                   possible: Vec<Action>|
     -> Result<()> {
        ensure!(
            !id.is_empty()
                && id.trim() == id
                && !id.chars().any(char::is_control)
                && ids.insert(id.to_owned()),
            "duplicate or invalid market mark {id}"
        );
        let [x, z] = xz(point);
        let toward = [x + facing[0], z + facing[1]];
        ensure!(
            point[1] == 0.
                && (facing[0].hypot(facing[1]) - 1.).abs() < 1e-6
                && floor.clear([x, z], [x, z])
                && !points.contains(&point)
                && manifest.boxes[1..]
                    .iter()
                    .any(|[lo, hi]| (lo[0]..=hi[0]).contains(&toward[0])
                        && (lo[2]..=hi[2]).contains(&toward[1])),
            "unverified station or facing {id}"
        );
        points.push(point);
        nodes.push(node(
            Address {
                object: Some(id.into()),
                ..room.clone()
            },
            label,
            "object",
            asset,
            possible,
        ));
        placements.push(json!({
            "id":id,"level":0,"room":ROOM,"asset":asset,"role":role,"zone":zone,
            "at":plan_point(point),"facing":facing,"binding":"room","state":"authored_mark"
        }));
        Ok(())
    };
    for mark in &stations.cart_dispensers {
        add(
            &mark.id,
            &mark.id,
            "cart_dispenser",
            &mark.zone,
            mark.local,
            mark.facing,
            SHELL,
            vec![],
        )?;
    }
    for mark in &stations.shelf_browse_slots {
        ensure!(!mark.zone.trim().is_empty(), "unnamed retail zone");
        add(
            &mark.id,
            &format!("{} · {}", mark.zone, mark.id),
            "shelf_browse",
            &mark.zone,
            mark.local,
            mark.facing,
            SHELL,
            vec![],
        )?;
    }
    let checkout = manifest
        .parts
        .iter()
        .find(|p| p.name == "checkout-lane")
        .context("missing checkout fixtures")?;
    ensure!(
        checkout.placements.len() == stations.checkout_lanes.len(),
        "wrong checkout count"
    );
    let mut queues = Vec::new();
    for (i, (lane, part)) in stations
        .checkout_lanes
        .iter()
        .zip(&checkout.placements)
        .enumerate()
    {
        ensure!(
            lane.lane == i
                && lane.queue_locals.len() == 4
                && part.scale == [1.; 3]
                && part.yaw_deg == 0.
                && part.pos[1] == 0.
                && (lane.cashier_local[0]..lane.shopper_local[0]).contains(&part.pos[0])
                && (part.pos[2] - lane.shopper_local[2]).abs() < 0.5
                && lane.cashier_local[2] == lane.shopper_local[2],
            "misaligned checkout lane {i}"
        );
        add(
            &format!("checkout-{i}-shopper"),
            &format!("Checkout {} · customer", i + 1),
            "checkout_shopper",
            "checkout",
            lane.shopper_local,
            [-1., 0.],
            &checkout.asset.url,
            vec![Action::Pay],
        )?;
        add(
            &format!("checkout-{i}-cashier"),
            &format!("Checkout {} · cashier", i + 1),
            "checkout_cashier",
            "checkout",
            lane.cashier_local,
            [1., 0.],
            &checkout.asset.url,
            vec![Action::Work],
        )?;
        let mut previous = lane.shopper_local;
        for &q in &lane.queue_locals {
            ensure!(
                q[0] == lane.shopper_local[0]
                    && q[1] == 0.
                    && q[2] > previous[2]
                    && floor.clear(xz(previous), xz(q)),
                "invalid checkout queue {i}"
            );
            previous = q;
        }
        queues.push(json!({"lane":i,"positions":lane.queue_locals.iter()
            .copied().map(plan_point).collect::<Vec<_>>() }));
    }
    nodes.sort_by(|a, b| a.at.cmp(&b.at));
    let [lo, hi] = manifest.boxes[0];
    let entrance = &stations.entrance;
    let geometry = json!({
        "building":BUILDING, "plan":PLAN, "coordinate_space":"plan_metres",
        "front_width_m":manifest.footprint_m[0], "depth_m":manifest.footprint_m[1],
        "levels":[{"level":0,"height_m":manifest.ceiling_height_m,
            "rooms":[{"id":ROOM,"kind":"retail","rect":[lo[0],lo[2],hi[0],hi[2]],
                "extra_rects":[],"void":false,"open_to_sky":false}],
            "doors":[{"id":"entrance","from":"outside","to":ROOM,"axis":"y","kind":"sliding",
                "at":xz(entrance.local),"width_m":entrance.opening_width_m}],
            "queues":queues}],
        "areas":[],"placements":placements,"parts":[],
        "source":{"manifest":MANIFEST,"metadata":METADATA,"asset":SHELL,
            "sha256":manifest.asset.sha256,"manifest_sha256":digest,"address":manifest.address},
        "diagnostics":{"unresolved":0,"by_binding":{"room":placements.len()},
            "coverage":"Ground-floor slab only. Zones identify marks, not enclosed rooms.",
            "placement":"Standing marks in local metres. Queue positions are not objects.",
            "physical_actions_verified":false}
    });
    Ok(Inventory { nodes, geometry })
}

fn read(repo: &Path) -> Result<Inventory> {
    let tile = serde_json::from_slice(&fs::read(repo.join(METADATA))?)?;
    check_tenancy(&tile)?;
    let bytes = fs::read(repo.join(MANIFEST))?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    let inventory = inventory(&manifest, &glb::sha256_hex(&bytes))?;
    check_assets(repo, &manifest)?;
    Ok(inventory)
}

pub(crate) fn market_nodes(repo: &Path) -> Result<Vec<Node>> {
    Ok(read(repo)?.nodes)
}

pub(crate) fn market(repo: &Path) -> Result<Value> {
    let Inventory { nodes, geometry } = read(repo)?;
    Ok(json!({
        "id":BUILDING,"name":NAME,"source":MANIFEST,"nodes":nodes,"geometry":geometry,
        "note":"Public supermarket on the ground floor of a mixed-use building. Dots mark where a customer or cashier stands. Work and payment are proposals until the actual shop and contact are verified."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::property::{Document, Registry, SCHEMA, Scope};

    fn source() -> Result<Manifest> {
        Ok(serde_json::from_str(include_str!(
            "../../../../public/assets/buildings/supermarket/bay-market.provenance.json"
        ))?)
    }

    #[test]
    fn installed_market_uses_public_ground_floor_and_only_authored_marks() -> Result<()> {
        let paths = eo_data::DataPaths::discover()?;
        let site = market(&paths.repo_root)?;
        assert_eq!(site["id"], BUILDING);
        let geometry = &site["geometry"];
        assert_eq!(geometry["levels"].as_array().unwrap().len(), 1);
        assert_eq!(
            geometry["levels"][0]["rooms"][0]["rect"],
            json!([0., 0., 24., 24.])
        );
        assert_eq!(geometry["levels"][0]["doors"][0]["at"], json!([12., 0.]));
        assert_eq!(
            geometry["levels"][0]["queues"][2]["positions"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(geometry["placements"].as_array().unwrap().len(), 30);
        assert_eq!(geometry["diagnostics"]["physical_actions_verified"], false);
        let nodes: Vec<Node> = serde_json::from_value(site["nodes"].clone())?;
        assert_eq!(nodes.len(), 33);
        assert_eq!(
            nodes
                .iter()
                .filter(|n| n.possible.contains(&Action::Pay))
                .count(),
            3
        );
        assert_eq!(
            nodes
                .iter()
                .filter(|n| n.possible.contains(&Action::Work))
                .count(),
            3
        );
        assert!(nodes.iter().all(|n| n.at.level.is_none_or(|l| l == 0)
            && !n.possible.contains(&Action::Sleep)
            && !n.possible.contains(&Action::Grab)));
        let scope = Scope {
            map: "sf".into(),
            world: 0,
            seed: 4524,
        };
        Registry::compile(
            Document {
                version: SCHEMA,
                scope: scope.clone(),
                tags: vec![],
            },
            &scope,
            nodes,
            &[],
        )?;
        Ok(())
    }

    #[test]
    fn refuses_duplicate_tenant_and_nonpublic_housing_metadata() -> Result<()> {
        let mut tile: Value = serde_json::from_str(include_str!(
            "../../../../public/data/sf/building-metadata/v1/tile_7_-4.json"
        ))?;
        check_tenancy(&tile)?;
        let units = tile["buildings"][BUILDING]["groundFloor"]["units"]
            .as_array_mut()
            .unwrap();
        units.push(json!({"category":"supermarket","subtype":"grocery"}));
        assert!(check_tenancy(&tile).is_err());
        tile["buildings"][BUILDING]["groundFloor"]["units"]
            .as_array_mut()
            .unwrap()
            .pop();
        tile["buildings"][BUILDING]["enterable"]["access"] = json!("residents");
        assert!(check_tenancy(&tile).is_err());
        Ok(())
    }

    #[test]
    fn refuses_broken_floor_marks_and_checkout_identity() -> Result<()> {
        let mut manifest = source()?;
        inventory(&manifest, "test")?;
        manifest.smart_objects.shelf_browse_slots[0].local = [16.8, 0., 6.4];
        assert!(inventory(&manifest, "test").is_err());
        let mut manifest = source()?;
        manifest.smart_objects.shelf_browse_slots[0].facing = [0., -1.];
        assert!(inventory(&manifest, "test").is_err());
        let mut manifest = source()?;
        manifest.smart_objects.checkout_lanes[0].lane = 1;
        assert!(inventory(&manifest, "test").is_err());
        let mut manifest = source()?;
        manifest.smart_objects.checkout_lanes[1]
            .queue_locals
            .reverse();
        assert!(inventory(&manifest, "test").is_err());
        let mut manifest = source()?;
        manifest.boxes[0][1][0] = 16.;
        assert!(inventory(&manifest, "test").is_err());
        let mut manifest = source()?;
        manifest.smart_objects.entrance.local[0] += 1.;
        assert!(inventory(&manifest, "test").is_err());
        Ok(())
    }

    #[test]
    fn refuses_wrong_source_or_checksum_without_fallback() -> Result<()> {
        let paths = eo_data::DataPaths::discover()?;
        let mut manifest = source()?;
        manifest.asset.url = "/assets/buildings/supermarket/../terrace.glb".into();
        assert!(check_assets(&paths.repo_root, &manifest).is_err());
        let mut manifest = source()?;
        manifest.asset.sha256 = "0".repeat(64);
        assert!(check_assets(&paths.repo_root, &manifest).is_err());
        Ok(())
    }
}
