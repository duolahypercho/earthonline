//! Repeatable, CPU-only sample of the installed storefront and its approaches.
//! All transforms, floor heights and placements come from the original cook.
use super::*;
#[path = "site_corridor.rs"]
mod site_corridor;
use anyhow::{Context, Result, ensure};
use eo_data::places::{PlaceIndex, PlaceKind};
use eo_render::enterable::KitEntry;
use eo_sim::{
    Network,
    routing::{find_footway_route, nearest_footway},
};
use serde_json::{Value as Json, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn save(dir: &Path, name: &str, value: Json) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(dir.join(name))?);
    serde_json::to_writer(&mut out, &value)?;
    Ok(out.flush()?)
}
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}
fn point(p: [f64; 3]) -> [f64; 2] {
    [p[0], p[2]]
}

fn frontage(dir: &Path, origin: [f64; 2], street: &eo_street::StreetWorld) -> Result<()> {
    // The center sample, flags and Y are stored individually. A missing
    // sidewalk, private garden or road is never silently filled in.
    const N: usize = 481;
    const STEP: f64 = 0.16;
    let min = origin.map(|x| x - STEP * (N / 2) as f64);
    let mut file = BufWriter::new(File::create_new(dir.join("surface.bin"))?);
    let mut count = [0usize; 10];
    for r in 0..N {
        for c in 0..N {
            let x = min[0] + c as f64 * STEP;
            let z = min[1] + r as f64 * STEP;
            let used = street.buildings.contains(x, z);
            let kind = street.paved_layer_at(x, z).map(|k| k as u8).unwrap_or(8);
            let y = street.walker_surface_at(x, z);
            ensure!(y.is_finite(), "missing surface at {x} {z}");
            count[if used { 9 } else { kind as usize }] += 1;
            file.write_all(&(y as f32).to_le_bytes())?;
            file.write_all(&[kind + if used { 16 } else { 0 }])?;
        }
    }
    file.flush()?;
    save(
        dir,
        "surface.json",
        json!({"min":min,"n":N,"step":STEP,"counts":count,
        "file":"surface.bin","layout":"row major +z,+x. f32 y little endian then u8 eo_street::Layer, 8=none, bit 4 footprint"}),
    )
}

fn footpath(net: &Network, a: [f64; 2], b: [f64; 2]) -> Option<Json> {
    let start = nearest_footway(net, a, 16.)?;
    let goal = nearest_footway(net, b, 6.)?;
    let path = find_footway_route(net, start.footway, start.arc, goal.footway, goal.arc, 64000)?;
    let steps = path
        .steps
        .iter()
        .map(|p| {
            let fw = &net.footways[p.footway as usize];
            json!({"way":p.footway,"enter":p.enter_arc,"exit":p.exit_arc,
            "transition":format!("{:?}",p.transition),"points":fw.pts,"arc":fw.cum})
        })
        .collect::<Vec<_>>();
    Some(
        json!({"origin":a,"dest":b,"from":start.pos,"to":goal.pos,"from_gap":start.dist,
        "to_gap":goal.dist,"metres":path.total_length_m,"steps":steps}),
    )
}

fn record(
    dir: &Path,
    entry: &KitEntry,
    kit: &eo_kit::city::KitCity,
    street: &Arc<eo_street::StreetWorld>,
    net: &Network,
    places: &PlaceIndex,
    place: u32,
    layout: &eo_sim::venues::VenueLayout,
    home: [f64; 2],
    work: [f64; 2],
) -> Result<()> {
    let p = places.get(place).context("missing place")?;
    let outside = point(layout.entrance_outside);
    let nearby = places
        .places_in_radius(outside[0], outside[1], 90.)
        .into_iter()
        .filter_map(|i| places.get(i))
        .map(|o| {
            json!({"place":o.id,"name":o.name,
          "building":o.building_id,"at":o.door.pos,"kind":format!("{:?}",o.kind)})
        })
        .collect::<Vec<_>>();
    let pose = entry.interior.plan_pose.as_ref().context("unposed shop")?;
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| Some(p.id.as_str()) == entry.interior.template)
        .context("plan template missing")?;
    let rooms = plan.levels[0]
        .rooms
        .iter()
        .map(|r| {
            let rects = r
                .all_rects()
                .map(|[a, b, c, d]| {
                    [[a, b], [c, b], [c, d], [a, d]].map(|[x, y]| pose.to_world(0, [x, y, 0.]))
                })
                .collect::<Vec<_>>();
            json!({"id":r.id,"kind":r.kind,"rects":rects})
        })
        .collect::<Vec<_>>();
    let items = plan
        .placements
        .iter()
        .map(|n| {
            json!({"id":n.id,"level":n.level,"room":n.room,"asset":n.asset,
        "at":pose.to_world(n.level,n.at),"state":n.state})
        })
        .collect::<Vec<_>>();
    let vectors = net
        .footways
        .iter()
        .enumerate()
        .filter(|(_, f)| {
            f.alive
                && f.routable
                && eo_sim::geom::dist_to_polyline(&f.pts, outside[0], outside[1]) < 67.
        })
        .map(|(i, f)| json!({"id":i,"pts":f.pts,"cum":f.cum,"weight":f.weight}))
        .collect::<Vec<_>>();
    let nodes = layout.nav_nodes.iter().map(|n| n.pos).collect::<Vec<_>>();
    // Registration fits the service queue and can swivel a backless stool
    // away from an obstacle. Record that fitted station, not the direction
    // of the furniture mesh. The live venue is registered independently.
    let fitted = eo_sim::venues::Venue::from_layout(0, layout.clone());
    let stations = fitted
        .slots
        .iter()
        .map(|s| {
            json!({"index":s.id,"kind":format!("{:?}",s.kind),
                "at":s.pos,"heading":s.heading,"group":s.group})
        })
        .collect::<Vec<_>>();
    save(
        dir,
        "site.json",
        json!({"building":entry.id,"name":p.name,"place":p.id,
        "entry_index":entry.building,"kit_count":kit.records.len(),"open_hours":p.open_hours,
        "kind":format!("{:?}",p.kind),"address":p.door.pos,"centroid":p.centroid,
        "outside":layout.entrance_outside,"door":layout.door_center,"normal":layout.door_normal,
        "inside":layout.entrance_inside,"sill":entry.sill,"floor":entry.floor,"ring":entry.ring,
        "opening":{"leaf":entry.leaf_centre,"half":entry.leaf_half,"hinge":entry.hinge,
           "swing":entry.swing,"orientation":entry.leaf_yaw,"mid":entry.leaf_mid,"mouth":entry.mouth},
        "template":plan.id,"rooms":rooms,"items":items,"nav":nodes,"edges":layout.nav_edges,
        "slots":stations,"nearby":nearby,"footways":vectors,"walk":entry.walk,
        "home_route":footpath(net,home,outside),"work_route":footpath(net,work,outside)}),
    )?;
    frontage(dir, point(layout.door_center), street)?;
    site_corridor::export(dir, net, street, home, work, outside)
}

/// The exercise selects a real address, never a route, entrance or detour.
#[test]
#[ignore = "installed San Francisco street, kit and original furniture, CPU only"]
fn installed_spatial_sources() -> Result<()> {
    let output = std::path::PathBuf::from(
        std::env::var_os("EO_SPATIAL_SCAN").context("output directory required")?,
    );
    ensure!(
        output.is_absolute() && !output.try_exists()?,
        "choose a fresh absolute scan directory"
    );
    fs::create_dir_all(&output)?;
    eo_data::groundscale::pin(1.);
    let _world = crate::play::world_lock();
    let _flags = crate::house_furnishings::house_plan_guard();
    struct ScanSettings {
        plan: Option<String>,
        shops: bool,
    }
    impl Drop for ScanSettings {
        fn drop(&mut self) {
            // Setting walk-in shops also edits the list of requested plans.
            crate::shops::set(self.shops);
            eo_kit::house_plans::set_asked_plan(self.plan.as_deref());
        }
    }
    let _settings = ScanSettings {
        plan: eo_kit::house_plans::asked_plan(),
        shops: crate::shops::on(),
    };
    // Loading a template alone does not activate its physical shop door.
    // Use the same opt-in as play, scoped to this locked test process.
    crate::shops::set(true);
    eo_kit::house_plans::set_asked_plan(Some("cafe-01"));
    eo_render::kit::set_enterable_houses(true);
    eo_render::enterable::set_house_interior_detail(true);
    eo_render::enterable::set_house_plans(true);

    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let places = Arc::new(PlaceIndex::load(&paths, &city).unwrap());
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kit = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let o = eo_street::StreetOptions::load().unwrap();
    let sc = eo_street::StreetCity::load().unwrap();
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let terrain = eo_street::Terrain {
        grid: Arc::new(elev),
        carpet_lift: o.open_ground_lift,
    };
    let street = Arc::new(eo_street::StreetWorld::from_plan(
        o,
        sc,
        plan,
        terrain,
        eo_street::BuildingIndex::new(rings),
    ));
    let walk_map = Arc::new(daily_walk_map(
        &Ground::Street(street.clone()),
        Some(places.clone()),
    ));
    let base = eo_sim::native::load(&paths).unwrap();
    let inset = base.dims.frontage_zone_m + 0.5 * base.dims.throughway_m;
    let (mut walks, mapped) = pedestrian_paths(&paths, &city, true);
    walks.extend(plaza_paths(&plaza_rings(&paths.repo_root, &street), inset));
    let source = base
        .with_mapped_sidewalks(mapped)
        .with_frontage(frontage_edges(&city))
        .with_paths(walks)
        .with_sections(drawn_sections(&street))
        .with_crossings(crossing_points(&paths))
        .with_zebras(drawn_zebras(&street));
    let plan = eo_kit::house_plans::all()
        .iter()
        .find(|p| p.id == "cafe-01")
        .context("missing plan")?;
    let ids = &plan
        .needs
        .as_ref()
        .context("missing café criteria")?
        .records;
    let home = places.get(45738).context("missing survey home")?.door.pos;
    let work = places.get(14460).context("missing survey work")?.door.pos;
    let mut sites = vec![];
    for name in ids {
        let Some(index) = kit.records.iter().position(|b| b.id == *name) else {
            continue;
        };
        let Some(entry) = eo_render::enterable::kit_entry(&kit, &street, index as u32) else {
            continue;
        };
        if entry.interior.template != Some(plan.id.as_str()) {
            continue;
        }
        let Some(room) = crate::shops::venue(&entry) else {
            continue;
        };
        let tenants = places
            .by_building(name)
            .iter()
            .filter_map(|&i| places.get(i))
            .filter(|p| p.kind == PlaceKind::Cafe)
            .collect::<Vec<_>>();
        let [p] = tenants.as_slice() else { continue };
        let outside = point(room.entrance_outside);
        sites.push((distance(home, outside), p.id, Arc::new(entry), room));
    }
    sites.sort_by(|a, b| a.0.total_cmp(&b.0));
    save(
        &output,
        "sites.json",
        json!(
            sites
                .iter()
                .map(|(d, p, e, l)| json!({"building":e.id,"place":p,
      "distance_home":d,"outside":l.entrance_outside,"door":l.door_center,
      "name":places.get(*p).unwrap().name}))
                .collect::<Vec<_>>()
        ),
    )?;
    let wanted = std::env::var("EO_SPATIAL_SITE").ok();
    let (_, place, entry, mut room) = sites
        .into_iter()
        .find(|i| wanted.as_ref().is_none_or(|n| n == &i.2.id))
        .context("no fitted address for that request")?;
    let outside = point(room.entrance_outside);
    let mut failures = vec![];
    check_shop_approach(
        &entry,
        &street,
        outside,
        point(room.door_center),
        &mut failures,
    );
    save(&output, "threshold.json", json!({"failures":failures}))?;
    let mut net = source.new_network();
    net.walk_map = Some(walk_map);
    let mut tiles = vec![];
    let legs = (distance(site_resident::FOCUS, outside) / 230.)
        .ceil()
        .max(1.) as u32;
    for j in 0..=legs {
        let t = f64::from(j) / f64::from(legs);
        let [x, z]: [f64; 2] =
            std::array::from_fn(|i| site_resident::FOCUS[i] * (1. - t) + outside[i] * t);
        tiles.extend(source.resident_tiles(x, z, 340.));
    }
    tiles.sort_by_key(|t| (t.x, t.z));
    tiles.dedup();
    net.add(source.build(&tiles));
    eprintln!(
        "{} source loaded, {} tiles, {} footways",
        entry.id,
        tiles.len(),
        net.footways.len()
    );
    let mut materials = eo_render::authored::MaterialTable::new();
    let items = crate::house_items::HouseItems::load(
        &paths.repo_root,
        std::slice::from_ref(plan),
        Some(&plan.id),
        &mut materials,
    )
    .context("missing installed assets")?;
    items.seat_supports(&entry, &mut room);
    super::super::meal_service::floor::fit(&entry, &items, &mut room)
        .map_err(anyhow::Error::msg)?;
    let rings: Vec<_> = city
        .buildings
        .iter()
        .filter(|b| {
            b.ring
                .iter()
                .any(|p| distance([p[0] as f64, p[1] as f64], outside) < 96.)
        })
        .map(|b| &b.ring)
        .collect();
    save(&output, "rings.json", json!(rings))?;
    record(
        &output, &entry, &kit, &street, &net, &places, place, &room, home, work,
    )?;
    // Use exact loaded indices instead of guessing which nearby polygon
    // contains our shop. Its wall triangles already have the real aperture.
    let target_index = entry.building as usize;
    ensure!(
        kit.records
            .get(target_index)
            .is_some_and(|r| r.id == entry.id)
            && street.buildings.rings.len() == kit.records.len(),
        "unknown street index"
    );
    let near: Vec<_> = street
        .buildings
        .rings
        .iter()
        .enumerate()
        .filter(|(i, r)| {
            *i != target_index
                && r.len() >= 3
                && (0..2).all(|j| {
                    r.iter().any(|p| p[j] >= entry.leaf_mid[j] - 62.)
                        && r.iter().any(|p| p[j] <= entry.leaf_mid[j] + 62.)
                })
        })
        .map(|(i, r)| json!({"building":kit.records[i].id,"ring":r}))
        .collect();
    save(&output, "neighbors.json", json!(near))?;
    let survey = site_resident::load(&net, places.clone(), &output);
    eprintln!(
        "{} saved geometry, population {:?}",
        entry.id,
        survey.as_ref().map(|s| s.citizens.len())
    );
    let physical = site_props::export(&output, &paths, &street, &entry, &items);
    eprintln!("obstructions: {physical:?}");
    let mesh = site_mesh::export(&output, &street, &kit, &entry, &items, &materials);
    eprintln!("visual geometry: {mesh:?}");
    let mut life = survey?;
    let binding = site_binding::check(&output, &mut life, &entry, &items, place, 8);
    eprintln!("tagged room: {binding:?}");
    if binding.is_ok() {
        let property = life
            .property_registry()
            .context("no approved native registry")?;
        save(
            &output,
            "nodes.json",
            json!(property.nodes().collect::<Vec<_>>()),
        )?;
    }
    physical?;
    site_probe::recheck(&output, &entry, &kit, &street, &items, &room)?;
    mesh?;
    binding?;
    ensure!(failures.is_empty(), "blocked portal: {failures:?}");
    if std::env::var_os("EO_VERIFY_PROPERTY_WORKER").is_some() {
        let result = super::super::property_survey::verify_local(&output,&life,&entry,place)?;
        save(&output,"streaming.json",result)?;
    }
    site_walk::check(&output, &mut life, &net, &entry)?;
    site_corridor::links(&output, &mut net, &street, home, work, outside)?;
    Ok(())
}
