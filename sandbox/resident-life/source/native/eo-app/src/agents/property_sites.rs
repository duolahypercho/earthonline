//! Site-specific inventory for the authored 21 Beaver Street terrace.
//! The generic NPC venue preset is not the house's furnished floor plan.
use anyhow::{Context, Result, ensure};
use eo_assets::AssetRef;
use eo_sim::property::{Action, Address, Node};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};

pub(crate) const BUILDING: &str = "266146886";
const NAME: &str = "21 Beaver Street";
const METADATA: &str = "public/data/sf/building-metadata/v1/tile_-6_5.json";
const MANIFEST: &str = "public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/terrace.provenance.json";
const ASSET: &str = "/assets/buildings/beaver-terrace/finishes/patina/furniture/photo/terrace.glb";
const STOREYS: [(&str, &str); 3] = [
    ("ground-storey", "Ground floor · sitting, dining and kitchen"),
    ("bedroom-storey", "Bedroom floor · bedroom, bath and landing"),
    ("workroom-storey", "Workroom floor"),
];

type Point = [f64; 3];
type Bounds = [Point; 2];

#[derive(Deserialize)]
struct Manifest {
    #[serde(flatten)]
    asset: AssetRef,
    door: Door,
    boxes: Vec<Bounds>,
    metric_assemblies: Vec<Assembly>,
}

#[derive(Deserialize)]
struct Door {
    hinge: Point,
    bounds: Bounds,
    materials: Vec<String>,
}

#[derive(Deserialize)]
struct Assembly {
    anchor: Point,
    components: Vec<String>,
    boxes: Vec<usize>,
}

// The native asset reader checks the entire GLB. Read only its JSON chunk
// for the authored root names and POSITION accessor extents. No GPU or
// scene construction is required for the editor.
fn scene(bytes: &[u8]) -> Result<Value> {
    ensure!(bytes.len() >= 20 && &bytes[0..4] == b"glTF"
        && bytes[4..8] == 2u32.to_le_bytes()
        && bytes[8..12] == (bytes.len() as u32).to_le_bytes()
        && &bytes[16..20] == b"JSON", "invalid Beaver GLB header");
    let size = u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
    ensure!(size <= 2 * 1024 * 1024 && size <= bytes.len() - 20, "invalid Beaver GLB JSON length");
    Ok(serde_json::from_slice(&bytes[20..20 + size])?)
}

fn index(value: &Value) -> Result<usize> {
    Ok(usize::try_from(value.as_u64().context("missing GLB index")?)?)
}

fn point(value: &Value) -> Result<Point> {
    let p: Point = serde_json::from_value(value.clone())?;
    ensure!(p.iter().all(|v| v.is_finite()), "nonfinite Beaver geometry");
    Ok(p)
}

fn plain_transform(node: &Value) -> bool {
    ["matrix", "rotation", "scale"].into_iter().all(|key| node.get(key).is_none())
}

/// The furnished export has a translated scene root for each assembly
/// component, with its material meshes directly underneath it. Reject a
/// different hierarchy rather than ignoring an unhandled transform.
fn component(glb: &Value, id: &str) -> Result<(Point, Bounds)> {
    let roots = glb["scenes"][index(&glb["scene"])?]["nodes"].as_array()
        .context("missing Beaver scene")?;
    let mut matching = roots.iter().filter_map(|i| {
        let node = &glb["nodes"][index(i).ok()?];
        (node["name"] == id).then_some(node)
    });
    let root = matching.next().with_context(|| format!("missing Beaver component {id}"))?;
    ensure!(matching.next().is_none() && plain_transform(root) && root.get("mesh").is_none(),
        "ambiguous or transformed Beaver root {id}");
    let at = match root.get("translation") {
        Some(value) => point(value)?,
        None => [0.; 3],
    };
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for child in root["children"].as_array().context("missing component meshes")? {
        let part = &glb["nodes"][index(child)?];
        ensure!(plain_transform(part) && part.get("translation").is_none()
            && part.get("children").is_none() && part["name"].as_str().is_some_and(|name|
                name.strip_prefix(id).is_some_and(|s| s.starts_with(" - "))),
            "unexpected Beaver mesh for {id}");
        let mesh = &glb["meshes"][index(&part["mesh"])?];
        for primitive in mesh["primitives"].as_array().context("missing primitives")? {
            let position = &glb["accessors"][index(&primitive["attributes"]["POSITION"])?];
            ensure!(position["type"] == "VEC3" && position["count"].as_u64().is_some_and(|n| n > 0),
                "missing vertices for {id}");
            let a = point(&position["min"])?;
            let b = point(&position["max"])?;
            for axis in 0..3 {
                ensure!(a[axis] <= b[axis], "inverted mesh bounds for {id}");
                low[axis] = low[axis].min(at[axis] + a[axis]);
                high[axis] = high[axis].max(at[axis] + b[axis]);
            }
        }
    }
    ensure!((0..3).all(|i| low[i] < high[i]), "empty Beaver mesh {id}");
    Ok((at, [low, high]))
}

// These are the exporter’s floor slabs, not inferred room boundaries.
// Upper floors omit the stairwell. The thin substrate ends 25 mm below
// the boards. The wall faces clip the coverage at the exterior walls.
fn coverage(manifest: &Manifest, floor: f64) -> Result<Vec<[f64; 4]>> {
    let slabs: Vec<_> = manifest.boxes.iter().filter(|[a,b]|
        (a[1] - floor + 0.16).abs() < 1e-5 && (b[1] - floor + 0.025).abs() < 1e-5
    ).collect();
    ensure!(slabs.len() == if floor == 0. { 1 } else { 3 }, "unexpected Beaver floor slabs");
    let left = manifest.boxes.get(1).context("missing left wall")?;
    let right = manifest.boxes.get(2).context("missing right wall")?;
    let front = manifest.boxes.get(9).context("missing front wall")?;
    let rear = manifest.boxes.get(70).context("missing rear wall")?;
    ensure!(left[0][0] == 0. && right[1][0] == 7.
        && front[0][2] == 0. && rear[1][2] == 13., "unexpected Beaver wall frame");
    let mut rects = Vec::new();
    for &[a,b] in slabs {
        let rect = [a[0].max(left[1][0]), a[2].max(front[1][2]),
            b[0].min(right[0][0]), b[2].min(rear[0][2])];
        ensure!(rect[0] < rect[2] && rect[1] < rect[3], "invalid Beaver floor coverage");
        rects.push(rect);
    }
    Ok(rects)
}

fn node(at: Address, name: &str, kind: &str, plan: &str, possible: Vec<Action>) -> Node {
    Node {
        at, name: name.to_owned(), kind: kind.to_owned(),
        asset: Some(ASSET.to_owned()), plan: Some(plan.to_owned()), possible,
    }
}

fn role(id: &str) -> (&'static str, Vec<Action>) {
    match id {
        "front-door" => ("door", vec![Action::Open]),
        "double-bed" => ("bed", vec![Action::Sleep]),
        "workroom-desk" => ("desk", vec![Action::Work]),
        "upholstered-sofa" | "window-seat" | "desk-chair" | "workroom-chair"
            | "dining-chair" | "dining-chair-rear" | "dining-chair-west-front"
            | "dining-chair-west-rear" | "dining-chair-east-front" | "dining-chair-east-rear"
            => ("seat", vec![Action::Sit]),
        "coffee-table" | "oak-dining-table" | "bedside-table" => ("table", vec![]),
        "base-cabinets" | "sink-basin" | "brass-faucet" | "kitchen-shelves"
            | "kitchen-tiles" | "living-wall-shelves" | "bathtub" | "washstand"
            | "dining-pendant" => ("fixture", vec![]),
        "oven-range" | "range-hood" | "enamel-refrigerator" => ("appliance", vec![]),
        "oak-sideboard" | "stocked-bookcase" | "bedside-lamp" => ("furniture", vec![]),
        _ => ("object", vec![]),
    }
}

fn plan_point([x,y,z]: Point, floor: f64) -> Point {
    [x, z, y - floor]
}

struct Inventory {
    nodes: Vec<Node>,
    geometry: Value,
}

fn inventory(manifest: &Manifest, glb: &Value) -> Result<Inventory> {
    let plan = &manifest.asset.sha256;
    let root = Address::building(BUILDING);
    let mut nodes = vec![node(root.clone(), NAME, "building", plan, vec![Action::Enter])];
    let mut levels = Vec::new();
    let mut heights = Vec::new();
    let mut slabs = Vec::new();
    let mut rooms = Vec::new();
    for (i, (id, name)) in STOREYS.iter().enumerate() {
        let (origin, [low, high]) = component(glb, id)?;
        let floor = origin[1];
        ensure!(origin[0] == 0. && origin[2] == 0. && (floor - i as f64 * 10. / 3.).abs() < 1e-5
            && low[1] < floor && high[1] > floor, "wrong Beaver storey {id}");
        let rects = coverage(manifest, floor)?;
        let level = Address { level: Some(i as i16), ..root.clone() };
        nodes.push(node(level.clone(), &format!("Level {i}"), "level", plan, vec![Action::Enter]));
        let room = Address { room: Some((*id).to_owned()), ..level };
        nodes.push(node(room.clone(), name, "storey_coverage", plan, vec![Action::Enter]));
        heights.push(floor);
        rooms.push(room);
        levels.push(json!({
            "level":i, "floor_y_m":floor, "height_m":10. / 3.,
            "rooms":[{"id":id,"kind":"storey_coverage","rect":rects[0],
                "extra_rects":&rects[1..],"void":false,"open_to_sky":false}],
            "doors":[]
        }));
        slabs.push(rects);
    }
    let mut placements = Vec::new();
    let mut seen = BTreeSet::new();
    let mut add = |id: &str, assembly: Option<&Assembly>| -> Result<()> {
        ensure!(seen.insert(id.to_owned()), "duplicate Beaver component {id}");
        let (at, bounds) = component(glb, id)?;
        let level = heights.iter().rposition(|&h| at[1] >= h - 1e-5)
            .context("Beaver component below ground floor")?;
        let floor = heights[level];
        ensure!(at[1] < floor + 10. / 3. && (0. ..=7.).contains(&at[0])
            && (0. ..=13.).contains(&at[2]), "out-of-storey Beaver object {id}");
        let room = &rooms[level];
        let address = Address { object: Some(id.to_owned()), ..room.clone() };
        let (kind, possible) = role(id);
        nodes.push(node(address, &id.replace('-', " "), kind, plan, possible));
        let position = plan_point(at, floor);
        let within = slabs[level].iter().any(|r|
            (r[0]..=r[2]).contains(&position[0]) && (r[1]..=r[3]).contains(&position[1]));
        ensure!(within, "Beaver component outside the floor coverage: {id}");
        placements.push(json!({
            "id":id,"level":level,"room":room.room,"asset":ASSET,"kind":kind,
            "at":position,"bounds":bounds.map(|p|plan_point(p,floor)),
            "binding":"room","state":"authored",
            "assembly_anchor":assembly.map(|a|plan_point(a.anchor,floor)),
            "assembly_boxes":assembly.map(|a| &a.boxes),
            "assembly_bounds":assembly.map(|a| a.boxes.iter().map(|&i|
                manifest.boxes[i].map(|point|plan_point(point, floor))).collect::<Vec<_>>())
        }));
        Ok(())
    };
    let mut collision = BTreeSet::new();
    for assembly in &manifest.metric_assemblies {
        ensure!(!assembly.components.is_empty() && assembly.anchor.iter().all(|n| n.is_finite()),
            "invalid Beaver assembly");
        for &i in &assembly.boxes {
            ensure!(i < manifest.boxes.len() && collision.insert(i)
                && (0..3).all(|axis| manifest.boxes[i][0][axis] < manifest.boxes[i][1][axis]),
                "invalid Beaver collision index");
        }
        for id in &assembly.components {
            add(id, Some(assembly))?;
        }
    }
    add("front-door", None)?;
    let door = &manifest.door;
    let (hinge, _) = component(glb, "front-door")?;
    ensure!((0..3).all(|i| (hinge[i]-door.hinge[i]).abs() < 1e-5
        && door.bounds[0][i] < door.bounds[1][i])
        && !door.materials.is_empty() && door.materials.iter().all(|m|
            glb["materials"].as_array().is_some_and(|all| all.iter().any(|v| v["name"] == m.as_str()))),
        "Beaver front door disagrees with the manifest");
    let [a,b] = door.bounds;
    levels[0]["doors"] = json!([{
        "id":"front-door","from":"outside","to":STOREYS[0].0,
        "at":[(a[0]+b[0])*0.5,(a[2]+b[2])*0.5],"axis":"y",
        "kind":"hinged_leaf","width_m":b[0]-a[0],"height_m":b[1]-a[1],
        "hinge":plan_point(hinge,0.),"measurement":"closed leaf bounds"
    }]);
    nodes.sort_by(|a,b| a.at.cmp(&b.at));
    let geometry = json!({
        "building":BUILDING,"plan":plan,"coordinate_space":"plan_metres",
        "front_width_m":7.,"depth_m":13.,"levels":levels,"areas":[],
        "placements":placements,"parts":[],
        "source": {"manifest":MANIFEST, "asset":ASSET, "sha256":plan, "metadata":METADATA},
        "diagnostics":{"unresolved":0,"by_binding":{"room":placements.len()},
            "coverage":"Wall-clipped slab extents by storey. Individual room partitions are not represented.",
            "placement":"GLB root anchors and visual bounds before site-specific fitting. Collision boxes belong to the whole named assembly.",
            "physical_actions_verified":false}
    });
    Ok(Inventory { nodes, geometry })
}

fn read(repo: &Path) -> Result<Inventory> {
    let tile: Value = serde_json::from_slice(&std::fs::read(repo.join(METADATA))?)?;
    let record = &tile["buildings"][BUILDING];
    ensure!(tile["schema"] == "eo-building-metadata-v1" && record["id"] == 266146886
        && record["use"] == "house" && record["storeys"] == 3 && record["residentialUnits"] == 1
        && record["enterable"]["access"] == "residents", "unverified Beaver housing record");
    let manifest: Manifest = serde_json::from_slice(&std::fs::read(repo.join(MANIFEST))?)?;
    ensure!(manifest.asset.url == ASSET && (1..=64 * 1024 * 1024).contains(&manifest.asset.bytes)
        && !manifest.metric_assemblies.is_empty(), "unexpected furnished house asset");
    let bytes = eo_assets::glb::read_verified(&manifest.asset.path(repo), &manifest.asset)?;
    inventory(&manifest, &scene(&bytes)?)
}

pub(crate) fn beaver_nodes(repo: &Path) -> Result<Vec<Node>> {
    Ok(read(repo)?.nodes)
}

pub(crate) fn beaver(repo: &Path) -> Result<Value> {
    let Inventory { nodes, geometry } = read(repo)?;
    Ok(json!({
        "id":BUILDING,"name":NAME,"source":MANIFEST,"nodes":nodes,"geometry":geometry,
        "note":"Furnished photo model. Each selectable room group covers a storey, including its landing. Markers are model anchors. Tags describe proposed permissions only. No live reach, pickup or resident assignment is established."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::property::{Document, Registry, SCHEMA, Scope};

    #[test]
    fn installed_beaver_uses_real_storeys_and_named_meshes() -> Result<()> {
        let paths = eo_data::DataPaths::discover()?;
        let site = beaver(&paths.repo_root)?;
        let nodes: Vec<Node> = serde_json::from_value(site["nodes"].clone())?;
        assert_eq!(site["id"], "266146886");
        let geometry = &site["geometry"];
        assert_eq!(geometry["coordinate_space"], "plan_metres");
        assert_eq!(geometry["levels"].as_array().unwrap().len(), 3);
        assert_eq!(geometry["placements"].as_array().unwrap().len(), 55);
        assert_eq!(geometry["levels"][0]["rooms"][0]["rect"], json!([0.14,0.15,6.86,12.85]));
        let upper = &geometry["levels"][1]["rooms"][0];
        assert_eq!(upper["extra_rects"].as_array().unwrap().len(), 2);
        assert!(upper["extra_rects"][0][3].as_f64().unwrap() < 4.61);
        assert_eq!(upper["extra_rects"][1][1], 9.);
        let find = |name: &str| nodes.iter().find(|n| n.at.object.as_deref() == Some(name)).unwrap();
        let bed = find("double-bed");
        assert_eq!(bed.at.level, Some(1));
        assert_eq!(bed.possible, [Action::Sleep]);
        let desk = find("workroom-desk");
        assert_eq!(desk.at.level, Some(2));
        assert_eq!(desk.possible, [Action::Work]);
        assert_eq!(find("front-door").possible, [Action::Open]);
        assert_eq!(find("dining-chair-west-front").possible, [Action::Sit]);
        assert!(find("stoneware-mug").possible.is_empty());
        assert!(nodes.iter().all(|n| !n.possible.contains(&Action::Grab)
            && n.asset.as_deref() == Some(ASSET)
            && n.plan.as_deref() == geometry["source"]["sha256"].as_str()));
        let placement = geometry["placements"].as_array().unwrap().iter()
            .find(|p| p["id"] == "double-bed").unwrap();
        let at: Point = serde_json::from_value(placement["at"].clone())?;
        assert!((at[0]-1.825).abs() < 1e-5 && (at[1]-11.4832).abs() < 1e-5 && at[2].abs() < 1e-5);
        assert_eq!(placement["assembly_boxes"], json!([166,167,168,169]));
        let scope = Scope { map: "sf".into(), world: 0, seed: 1 };
        let document = Document { version: SCHEMA, scope: scope.clone(), tags: vec![] };
        let registry = Registry::compile(document, &scope, nodes, &[])?;
        assert_eq!(registry.nodes().count(), 62);
        Ok(())
    }

    #[test]
    fn malformed_scene_and_ambiguous_components_are_rejected() {
        assert!(scene(&[0; 20]).is_err());
        let mut glb = json!({
            "scene":0, "scenes":[{"nodes":[0]}],
            "nodes":[{"name":"desk","children":[1]},{"name":"desk - wood","mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "accessors":[{"type":"VEC3","count":3,"min":[0,0,0],"max":[1,1,1]}]
        });
        assert!(component(&glb, "desk").is_ok());
        glb["scenes"][0]["nodes"] = json!([0,0]);
        assert!(component(&glb, "desk").is_err());
        glb["scenes"][0]["nodes"] = json!([0]);
        glb["nodes"][1]["translation"] = json!([0,0,2]);
        assert!(component(&glb, "desk").is_err());
        assert!(component(&glb, "different-desk").is_err());
    }
}
