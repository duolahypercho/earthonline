//! A CPU-only export of the actual fitted house and its player collision
//! graph. The graph is a set of local tests, not a replay or an NPC permit.
use crate::house::{Door, Finishes, House};
use anyhow::{Context, Result, ensure};
use eo_assets::{KitLibrary, placement::PlacementConstants};
use eo_data::{City, DataPaths, ElevationGrid, groundscale};
use eo_player::{
    character::Character, street_ground::StreetGround, tuning::{FIXED_STEP_S, capsule},
    world::{BuildingSet, CollisionWorld, Decks, layer},
};
use eo_render::{authored::MaterialTable, scene::{Scene, SceneStats}};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use glam::{DMat3, DVec2, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    sync::Arc,
};

const MODEL: &str = "public/assets/buildings/beaver-terrace/finishes/patina/furniture/photo";
const CELL: f64 = 0.16;
const STOREY: f64 = 10. / 3.;
const STRIDE: f64 = 0.033;
type Point = [f64; 3];
type Triangle = [Point; 3];

#[derive(Deserialize)]
struct Shell {
    sha256: String,
    door: Leaf,
    ramps: Vec<[Point; 4]>,
}

#[derive(Deserialize)]
struct Leaf {
    hinge: Point,
    bounds: [Point; 2],
}

#[derive(Deserialize)]
struct Fitted {
    sha256: String,
    house_sha256: String,
    replaced_boxes: Vec<usize>,
    replaced_ramps: Vec<usize>,
    boxes: Vec<[Point; 8]>,
    ramps: Vec<[Point; 4]>,
}

struct Frame {
    origin: DVec3,
    axes: DMat3,
    inverse: DMat3,
}

impl Frame {
    fn new(house: &House, ring: &[[f32; 2]]) -> Result<Self> {
        let origin = house.point(0., 0., 0.);
        let axes = DMat3::from_cols(
            house.point(1., 0., 0.) - origin,
            house.point(0., 1., 0.) - origin,
            house.point(0., 0., 1.) - origin,
        );
        ensure!(axes.is_finite() && axes.determinant().abs() > 0.5 && ring.len() == 4,
            "invalid terrace frame");
        let frame = Self { origin, axes, inverse: axes.inverse() };
        for (index, local) in [(1, [0.,0.,0.]), (2, [7.,0.,0.]), (0, [0.,0.,13.])] {
            let p = frame.world(local);
            ensure!((p.x - f64::from(ring[index][0])).hypot(p.z - f64::from(ring[index][1])) < 1e-6,
                "house frame differs from installed footprint");
        }
        Ok(frame)
    }

    fn world(&self, local: Point) -> DVec3 {
        self.origin + self.axes * DVec3::from_array(local)
    }

    fn local(&self, world: DVec3) -> Point {
        (self.inverse * (world - self.origin)).to_array()
    }
}

struct Site {
    house: House,
    collision: CollisionWorld,
    door: Door,
    frame: Frame,
    shell: Shell,
    fitted: Fitted,
    ring: Vec<[f32; 2]>,
    drawn: Vec<Value>,
}

/// Compose only the installed house and street collision, following
/// main.rs and play.rs. Keep the other city meshes and textures out of RAM.
fn load() -> Result<Site> {
    ensure!(groundscale::resolve()? == 1. && groundscale::resolve_height()? == 1.,
        "Beaver scan requires the surveyed 1:1 frame");
    let paths = DataPaths::discover()?;
    let root = &paths.repo_root;
    let shell: Shell = serde_json::from_slice(&fs::read(root.join(MODEL).join("terrace.provenance.json"))?)?;
    let fitted: Fitted = serde_json::from_slice(&fs::read(
        root.join(MODEL).join("fitted-dining/fitted-room.provenance.json"))?)?;
    ensure!(fitted.house_sha256 == shell.sha256 && !fitted.boxes.is_empty()
        && !fitted.ramps.is_empty(), "fitted model is not bound to this shell");
    let city = City::load(&paths)?;
    let mut matches = city.buildings.iter().enumerate().filter(|(_, b)| crate::house::owns(&b.id));
    let (index, building) = matches.next().context("missing 21 Beaver footprint")?;
    ensure!(matches.next().is_none(), "ambiguous 21 Beaver footprint");
    let ring = building.ring.clone();
    let mut buildings = BuildingSet::from_city(&city, PlacementConstants::load()?.construction_lift_m);
    for ids in buildings.by_tile.values_mut() {
        ids.retain(|&id| id as usize != index);
    }
    let rings = city.buildings.iter().map(|b| b.ring.iter()
        .map(|p| p.map(f64::from)).collect()).collect();
    let options = StreetOptions::load()?;
    let terrain = Terrain {
        grid: Arc::new(ElevationGrid::load(&paths)?), carpet_lift: options.open_ground_lift,
    };
    let street = Arc::new(StreetWorld::build(options, StreetCity::load()?, terrain, BuildingIndex::new(rings)));
    let mut args = super::super::base_args();
    args.beaver_house = true;
    args.house_finishes = true;
    args.house_patina = true;
    args.house_furniture = true;
    args.house_photo = true;
    args.house_fitted_dining = true;
    args.house_fired_stoop = true;
    let finishes = Finishes::load(root, &args)?;
    let mut materials = MaterialTable::new();
    let house = House::build(args.interior_lighting, Some(&finishes), building,
        &|x,z| street.surface_at(x,z,None), Some(&street), root, &KitLibrary::load()?, &mut materials)?;
    drop(finishes);
    drop(city);
    let frame = Frame::new(&house, &ring)?;
    let mut scene = Scene {
        vertices: Vec::new(), indices: Vec::new(), objects: Vec::new(),
        stats: SceneStats::default(), world_min: [0.;3], world_max: [0.;3],
    };
    house.append(&mut scene, &materials, false);
    let drawn = scene.objects.iter().filter(|o| o.kind & eo_render::scene::FITTED_ROOM_BIT != 0)
        .map(|o| json!({"material":materials.names.get(o.material as usize),
            "bounds_xyz":[o.min,o.max],"triangles":o.index_count / 3})).collect::<Vec<_>>();
    ensure!(!drawn.is_empty(), "fitted room missing from the loaded house");
    let decks = Decks { parts: vec![house.collision.clone()], ..Default::default() };
    let mut collision = CollisionWorld::new(Arc::new(StreetGround::new(street, None)),
        Arc::new(buildings.with_decks(decks)), 1);
    collision.load_blocking(house.entry_position(), 32.);
    let door = Door::new(&house, &scene, 0, &mut collision)?;
    Ok(Site { house, collision, door, frame, shell, fitted, ring, drawn })
}

fn floor(cw: &CollisionWorld, p: DVec3) -> Option<DVec3> {
    let hit = cw.raycast(p + DVec3::Y * 0.05, DVec3::NEG_Y, 0.12, layer::STREET, None)?;
    ((hit.point.y - p.y).abs() <= 0.05 && hit.normal.y > 0.5).then_some(hit.point)
}

// Sweeping a ball vertically tests the entire standing capsule. Use the
// real controller offset so the ball need not penetrate a supporting slab.
fn clear(cw: &CollisionWorld, feet: DVec3) -> bool {
    let start = feet + DVec3::Y * (capsule::RADIUS_M + capsule::CONTROLLER_OFFSET_M);
    cw.sphere_cast(start, DVec3::Y, 2. * capsule::HALF_HEIGHT_M,
        capsule::RADIUS_M, Character::filter(), None).is_none()
}

fn open(site: &mut Site) -> Result<Value> {
    let leaf = &site.shell.door;
    let [a,b] = leaf.bounds;
    let hinge = site.frame.world(leaf.hinge);
    let center = site.frame.world(std::array::from_fn(|i| (a[i] + b[i]) * 0.5));
    let back = site.frame.axes.z_axis.normalize();
    // The measured sill is recessed behind the front wall. The level
    // landing ends at the first step, so stand 25 cm outside that wall.
    let near = site.frame.world([(a[0]+b[0])*0.5, 0., -0.25]);
    let feet = floor(&site.collision, DVec3::new(near.x, site.frame.origin.y, near.z))
        .context("missing support at the front leaf")?;
    ensure!(clear(&site.collision, feet) && site.door.is_shut(), "blocked front stance");
    let ray = center - back * 0.55;
    let blocked = |cw: &CollisionWorld| cw.raycast(ray, back, 1.1, layer::WORLD, None).is_some();
    ensure!(blocked(&site.collision) && site.door.toggle(feet), "missing shut front leaf");
    for _ in 0..35 {
        site.door.advance(FIXED_STEP_S, feet, &mut site.collision);
        site.collision.physics.step();
    }
    let angle = f64::from(site.door.opening_angle());
    ensure!((angle - std::f64::consts::FRAC_PI_2).abs() < 1e-5 && !blocked(&site.collision),
        "front leaf failed to clear the opening");
    let rotate = |p: DVec3| hinge + glam::DQuat::from_rotation_y(angle) * (p - hinge);
    Ok(json!({
        "hinge_xyz":hinge.to_array(),"closed_center_xyz":center.to_array(),
        "open_center_xyz":rotate(center).to_array(),"closed_local_bounds":[a,b],
        "half_m":[(b[0]-a[0])*site.frame.axes.x_axis.length()*0.5,
            (b[1]-a[1])*site.frame.axes.y_axis.length()*0.5,
            (b[2]-a[2])*site.frame.axes.z_axis.length()*0.5],
        "closed_yaw_rad":-site.frame.axes.x_axis.z.atan2(site.frame.axes.x_axis.x),
        "opened_rad":angle,"operator_feet_xyz":feet.to_array(),"closed_blocks_ray":true,
        "open_blocks_ray":false
    }))
}

#[derive(Serialize)]
struct Geometry<'a> {
    #[serde(flatten)]
    details: Value,
    walk_xyz: &'a [Triangle],
    barrier_xyz: &'a [Triangle],
}

fn geometry(site: &Site, leaf: Value) -> Geometry<'_> {
    let house = &site.house;
    let mut assemblies = BTreeMap::new();
    for id in house.assembly_components() {
        let boxes = house.assembly_boxes(&id).into_iter()
            .map(|b| b.map(|v|v.to_array())).collect::<Vec<_>>();
        assemblies.insert(id, boxes);
    }
    let doorways = house.doorways().into_iter().map(|d| json!({
        "jambs_xyz":d.jambs.map(|v|v.to_array()),"width_m":d.width_m,
        "height_m":d.height_m,"normal":d.normal.to_array(),"floor_local":d.floor_units
    })).collect::<Vec<_>>();
    let details = json!({
        "building":crate::house::ID,"name":"21 Beaver Street",
        "frame":{"axes":"world x east, y up, z south, metres",
            "local":"across, height, back in authored house units",
            "origin_xyz":site.frame.origin.to_array(),
            "basis_xyz":[site.frame.axes.x_axis.to_array(),site.frame.axes.y_axis.to_array(),
                site.frame.axes.z_axis.to_array()],"footprint_xz":site.ring},
        "source":{"directory":MODEL,"shell_sha256":site.shell.sha256,
            "fitted_sha256":site.fitted.sha256,"replaced_boxes":site.fitted.replaced_boxes,
            "replaced_ramps":site.fitted.replaced_ramps},
        "entry_xyz":house.entry_position().to_array(),"leaf":leaf,"doorways":doorways,
        "storey_y_m":([0.,STOREY,2.*STOREY].map(|y|house.point(0.,y,0.).y)),
        "fitted_draws":site.drawn,"fitted_boxes_xyz":site.fitted.boxes.iter()
            .map(|b|b.map(|p|site.frame.world(p).to_array())).collect::<Vec<_>>(),
        "assembly_boxes_xyz":assemblies,
        "assembly_note":"Shared surviving collider groups by component, including empty groups where fitted replacements took over."
    });
    Geometry { details, walk_xyz: &house.collision.walk, barrier_xyz: &house.collision.barrier }
}

type Cell = [i32; 2];

// A local projection only proposes candidates. Collision rays and the
// standing controller decide whether a candidate can actually be occupied.
fn sample(tri: Triangle, x: f64, z: f64) -> Option<f64> {
    let [a,b,c] = tri;
    let ab = DVec2::new(b[0]-a[0], b[2]-a[2]);
    let ac = DVec2::new(c[0]-a[0], c[2]-a[2]);
    let d = DVec2::new(x-a[0], z-a[2]);
    let area = ab.perp_dot(ac);
    if area.abs() < 1e-10 { return None; }
    let u = d.perp_dot(ac) / area;
    let v = ab.perp_dot(d) / area;
    (u >= -1e-8 && v >= -1e-8 && u + v <= 1. + 1e-8)
        .then_some(a[1] + u*(b[1]-a[1]) + v*(c[1]-a[1]))
}

fn project(site: &Site) -> BTreeMap<Cell, Vec<f64>> {
    let mut cells = BTreeMap::<Cell, Vec<f64>>::new();
    let entry = site.frame.local(site.house.entry_position());
    for tri in &site.house.collision.walk {
        let local = tri.map(|p| site.frame.local(DVec3::from_array(p)));
        let span = |a: usize| {
            let low = local.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min);
            let high = local.iter().map(|p| p[a]).fold(f64::NEG_INFINITY, f64::max);
            ((low / CELL - 1e-7).ceil() as i32)..=((high / CELL + 1e-7).floor() as i32)
        };
        for i in span(0) {
            let x = i as f64 * CELL;
            if !(0. ..=7.).contains(&x) { continue; }
            for j in span(2) {
                let z = j as f64 * CELL;
                if z < entry[2] - 0.3 || z > 13. { continue; }
                if let Some(y) = sample(local, x, z) {
                    cells.entry([i,j]).or_default().push(y);
                }
            }
        }
    }
    cells
}

/// Resolve only the authored two flights and the fitted replacements.
/// The other ramp records include exterior garden and retaining faces.
fn stair_height(site: &Site, x: f64, z: f64, y: f64) -> bool {
    let upper = site.shell.ramps.iter().enumerate()
        .filter(|(i,_)| !site.fitted.replaced_ramps.contains(i))
        .map(|(_,q)|q).filter(|q| q.iter().all(|p| p[1] >= STOREY - 0.02));
    site.fitted.ramps.iter().chain(upper).any(|q| {
        [[0,1,2],[0,2,3]].into_iter().any(|idx| {
            sample(idx.map(|i|q[i]), x, z).is_some_and(|h| (h-y).abs() < 0.18)
        })
    })
}

#[derive(Serialize)]
struct Sample {
    xyz: Point,
    local: Point,
    grid: Cell,
    level: i16,
    kind: &'static str,
    surface_xyz: Point,
}

fn stance(cw: &CollisionWorld, surface: DVec3, slope: bool) -> Option<DVec3> {
    let mut actor = Character::new(surface + DVec3::Y * if slope { 0.14 } else { 0.035 });
    for _ in 0..14 {
        actor.step(cw, 0., 0., true);
        if actor.grounded { break; }
    }
    let feet = actor.feet();
    let drift = DVec2::new(feet.x-surface.x, feet.z-surface.z).length();
    (actor.grounded && drift <= 0.025 && (feet.y - surface.y).abs() <= if slope { 0.18 } else { 0.045 }
        && clear(cw, feet + DVec3::Y * 0.003)).then_some(feet)
}

#[derive(Serialize)]
struct Edge {
    from: usize,
    to: usize,
    steps: u8,
    error_m: f64,
    peak_rise_m: f64,
}

// Probe each direction independently at the controller's fixed step.
// Every edge starts from rest, with no jump, teleport or route correction.
fn traverse(cw: &CollisionWorld, from: DVec3, to: DVec3) -> Option<(u8, f64, f64)> {
    let mut actor = Character::new(from);
    actor.grounded = true;
    let mut rise: f64 = 0.;
    for step in 1..=16 {
        let prior = actor.feet();
        let delta = DVec2::new(to.x-prior.x, to.z-prior.z).clamp_length_max(STRIDE);
        let movement = actor.step(cw, delta.x, delta.y, true);
        let feet = actor.feet();
        let error = feet.distance(to);
        rise = rise.max((feet.y - prior.y).abs());
        if movement.building_limited || rise > capsule::MAX_STEP_HEIGHT_M
            || !feet.is_finite() || (feet - prior).length() > 0.31
        { return None; }
        if actor.grounded && error <= 0.045 { return Some((step, error, rise)); }
    }
    None
}

#[derive(Serialize)]
struct Graph {
    building: &'static str,
    spacing_local: f64,
    hz: f64,
    radius_m: f64,
    height_m: f64,
    nodes: Vec<Sample>,
    edges: Vec<Edge>,
    diagnostics: BTreeMap<&'static str, usize>,
}

fn scan(site: &Site) -> Graph {
    let mut diagnostics = BTreeMap::new();
    let mut nodes = Vec::new();
    let mut indices = BTreeMap::<Cell,Vec<usize>>::new();
    for (grid, mut heights) in project(site) {
        let [x,z] = grid.map(|v| v as f64 * CELL);
        heights.sort_by(|a,b| b.total_cmp(a));
        heights.dedup_by(|a,b| (*a-*b).abs() < 0.03);
        for y in heights {
            let level = (y/STOREY).round() as i16;
            let kind = if z < 0. && y < 0.06 {
                "approach"
            } else if (0..=2).contains(&level) && (y - f64::from(level)*STOREY).abs() < 0.055 {
                "floor"
            } else if stair_height(site,x,z,y) {
                "stair"
            } else {
                *diagnostics.entry("non_floor_surface").or_default() += 1;
                continue;
            };
            let p = site.frame.world([x,y,z]);
            let Some(surface) = floor(&site.collision, p) else {
                *diagnostics.entry("missing_support").or_default() += 1;
                continue;
            };
            let Some(feet) = stance(&site.collision, surface, kind != "floor") else {
                *diagnostics.entry("blocked_or_unstable").or_default() += 1;
                continue;
            };
            indices.entry(grid).or_default().push(nodes.len());
            nodes.push(Sample { xyz: feet.to_array(), local: site.frame.local(feet),
                grid, level: level.clamp(0,2), kind, surface_xyz:surface.to_array() });
        }
    }
    let mut edges = Vec::new();
    for (from, node) in nodes.iter().enumerate() {
        let a = DVec3::from_array(node.xyz);
        for [dx,dz] in [[1,0],[0,1],[1,1],[1,-1],[-1,0],[0,-1],[-1,-1],[-1,1]] {
            let Some(near) = indices.get(&[node.grid[0]+dx,node.grid[1]+dz]) else { continue };
            for &to in near {
                let b = DVec3::from_array(nodes[to].xyz);
                if (a.y-b.y).abs() > capsule::MAX_STEP_HEIGHT_M { continue; }
                if let Some((steps,error_m,peak_rise_m)) = traverse(&site.collision, a, b) {
                    edges.push(Edge { from, to, steps, error_m, peak_rise_m });
                } else {
                    *diagnostics.entry("failed_edge").or_default() += 1;
                }
            }
        }
    }
    Graph { building: crate::house::ID, spacing_local: CELL, hz: 1./FIXED_STEP_S,
        radius_m: capsule::RADIUS_M, height_m: 2.*(capsule::RADIUS_M+capsule::HALF_HEIGHT_M),
        nodes, edges, diagnostics }
}

fn write(path: &Path, data: &impl Serialize) -> Result<()> {
    let mut output = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer(&mut output, data)?;
    output.flush()?;
    Ok(())
}

#[test]
#[ignore = "requires the fitted Beaver assets and a new EO_BEAVER_SCAN directory"]
fn installed_beaver_navigation_scan() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("EO_BEAVER_SCAN").context("set EO_BEAVER_SCAN")?);
    ensure!(!dir.as_os_str().is_empty() && !dir.exists(), "use a new scan directory");
    let _guard = super::world_lock();
    let mut site = load()?;
    let leaf = open(&mut site)?;
    fs::create_dir(&dir)?;
    write(&dir.join("beaver.json"), &geometry(&site, leaf))?;
    let graph = scan(&site);
    write(&dir.join("walk.json"), &graph)?;
    let counts = [0,1,2].map(|i| graph.nodes.iter().filter(|n| n.kind == "floor" && n.level == i).count());
    let stairs = graph.nodes.iter().filter(|n| n.kind == "stair").count();
    let approach = graph.nodes.iter().filter(|n| n.kind == "approach").count();
    eprintln!("21 Beaver: {} nodes, {} directed edges, floor samples {counts:?}, {stairs} stairs, {approach} approach, {:?}",
        graph.nodes.len(), graph.edges.len(), graph.diagnostics);
    ensure!(counts.into_iter().all(|n| n > 0) && stairs > 0 && approach > 0 && !graph.edges.is_empty(),
        "incomplete collision scan");
    Ok(())
}

#[test]
fn projection_rejects_vertical_faces_and_beyond_triangle() {
    let t = [[0.,0.,0.],[2.,1.,0.],[0.,0.,2.]];
    assert_eq!(sample(t, 1., 0.5), Some(0.5));
    assert_eq!(sample(t, 1.5, 1.5), None);
    assert_eq!(sample([t[0],t[1],[0.,2.,0.]], 1., 0.), None);
}
