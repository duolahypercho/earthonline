//! The marks the map draws over its cartography (`eo-ui` `MapPois`): the city's
//! parking garages, the underground railway, and the places the city builds by
//! hand.
//!
//! What is marked follows what the world draws: the garages only with
//! `--garage-structures` (the registry's every kind, at each building's
//! footprint), the stations only with `--subway`, and the train stops with
//! their trains. The rail lines are the
//! city's (`eo-landmarks` `tram::line_ways`: every running way of BART, the
//! Muni Metro, the streetcars, the cable cars and Caltrain, in the street or
//! under it, each in its line's colour); `--no-map-rail-lines` marks only the
//! tunnel ways, with `--subway`, in the two colours they had. The pause map
//! draws each station as a train badge (`--no-map-station-icons`: a dot) and
//! offers a toggle for each layer of marks, Landmarks, Stations, Transit
//! lines, Parking and Fuel, each with its count, which with the lines' key is
//! the map's legend (`--no-map-layers`: no toggles, every mark drawn). The
//! transit lines start hidden (`--no-map-hide-lines`: shown). The marks are
//! in the "harbor" palette, the freeways in a quiet slate
//! (`--map-palette-signal`, `--map-palette-glass`; `--no-map-palette`: the
//! colours they had, the freeways amber). The map declutters by zoom: nearby
//! pins cluster and labels that would cover another wait
//! (`--no-map-declutter`). A pin's card gives its distance and the walking
//! time at the street standards' walking speed (`--no-map-walk-time`).
//! `--no-map-pois` leaves the map as before.
//!
//! The places (`MapPois::places`, eo-ui `pins::PlaceMark`, pinned on the pause
//! map) are each where the data that places it says, never a position typed in
//! here, and only when its switches build it; `--no-map-places` leaves them
//! out and the other marks as they are. The stations are not among them: the
//! plan's every station is already marked, with its name, by [`build`].
//!
//! * Landmarks: the registry's records (`landmarks-js.json`: the bridges, the
//!   towers, City Hall) this run built (`World::landmarks`), at each one's
//!   anchor on the drawn plan; the Ferry Building (with the second landmark
//!   pass) at its clock tower's surveyed centre; Mission Dolores Park
//!   (`--no-dolores-park` leaves it out) at its boundary's centre; the
//!   Conservatory of Flowers (`--park-conservatory`) on its building record.
//! * The fuel station at 19th Avenue and Lincoln Way, where `--gas-station`
//!   builds it: [`fuel_station`], at the centre of its canopy's record. That
//!   site is not on this branch yet; once it is, `places` adds the pin when
//!   the world has it (`World::gas_station`), the one line [`fuel_station`]
//!   names.
//!
//! A place's teleport (`PlaceMark::go`) aims at its viewpoint where
//! `native/assets/landmark-viewpoints.json` names one for that place, else at
//! the walkable street or path at grade nearest it (fly.rs `walkable_road`,
//! the map landing's own rule, and not on a bridge), outside the box the
//! landmark is drawn in: the drop from over that spot meets the street beside
//! the place, not its roof, a tower's deck or a bridge's cables, nor a mapped
//! bridge path the collision world has no deck under.

use eo_data::{City, DataPaths};
use eo_ui::map::{GarageMark, MapPois, RailLine, RailWay, StationMark};
use eo_ui::map_palette::MapPalette;
use eo_ui::pins::{PlaceKind, PlaceMark};
use std::collections::HashMap;
use std::path::Path;

/// `--no-map-pois`: the pause map and the HUD radar without the garages, the
/// stations and the underground railway's ways. On by default; the last of it
/// and `--map-pois` wins.
pub fn enabled() -> bool {
    crate::last_switch("map-pois").unwrap_or(true)
}

/// `--no-map-rail-lines`: the map's railway as before, only the tunnel ways
/// (with `--subway`) in BART's blue and the Muni's red. On by default.
pub fn rail_lines_enabled() -> bool {
    on_unless_off(&std::env::args().collect::<Vec<_>>(), "map-rail-lines")
}

/// A map switch on by default, the last of `--<name>` and `--no-<name>` winning.
fn on_unless_off(args: &[String], name: &str) -> bool {
    crate::last_switch_in(args, name).unwrap_or(true)
}

pub(crate) fn launch_options(raw: &[String]) -> impl Iterator<Item = (&'static str, bool)> + use<> {
    let enabled = on_unless_off(raw, "map-pois");
    let palette = palette_in(raw);
    let layers = ["map-rail-lines", "map-station-icons", "map-layers", "map-hide-lines", "map-declutter", "map-walk-time"]
        .map(|name| (name, enabled && on_unless_off(raw, name)));
    layers.into_iter().chain([
        ("map-pois", enabled), ("map-places", enabled && places_enabled_in(raw)),
        ("map-palette", enabled && palette != MapPalette::Classic),
        ("map-palette-signal", enabled && palette == MapPalette::Signal),
        ("map-palette-glass", enabled && palette == MapPalette::Glass),
        ("map-palette-harbor", enabled && palette == MapPalette::Harbor),
    ])
}

/// `--no-map-station-icons`: the pause map's stations as dots, as before. On by default.
pub fn station_icons_enabled() -> bool {
    on_unless_off(&std::env::args().collect::<Vec<_>>(), "map-station-icons")
}

/// `--no-map-layers`: no layer toggles on the pause map, every mark drawn. On by default.
pub fn layers_enabled() -> bool {
    on_unless_off(&std::env::args().collect::<Vec<_>>(), "map-layers")
}

/// The marks' palette: the last of `--map-palette-<name>` (harbor, signal,
/// glass), `--map-palette` (the default, harbor) and `--no-map-palette` (the
/// classic colours, the freeways amber).
pub fn palette_in(args: &[String]) -> MapPalette {
    for a in args.iter().rev() {
        match a.as_str() {
            "--no-map-palette" => return MapPalette::Classic,
            "--map-palette" => return MapPalette::DEFAULT,
            _ => {
                if let Some(p) = a.strip_prefix("--map-palette-").and_then(MapPalette::parse).filter(|p| *p != MapPalette::Classic) {
                    return p;
                }
            }
        }
    }
    MapPalette::DEFAULT
}

/// The walking speed a pin's card times the walk at, m/s: the California
/// MUTCD's pedestrian walking speed (3.5 ft/s, the street standards'
/// `ped-clearance-walking-speed`); 0 (no distance on the card) when the
/// standards do not load.
fn walk_speed() -> f32 {
    match eo_data::standards::Rulebook::bundled("us-ca-sf").and_then(|r| r.ped_walk_speed_mps()) {
        Ok(v) => v as f32,
        Err(e) => {
            eprintln!("map: no walking time on the cards: {e:#}");
            0.0
        }
    }
}

/// The marks for this process's switches, from the city the map is drawn from.
pub fn build(paths: &DataPaths, city: &City) -> MapPois {
    let mut pois = MapPois::default();
    if !enabled() {
        return pois;
    }
    let k = eo_data::groundscale::scale();
    if eo_kit::garages::enabled() {
        pois.garages = garages(city, k);
    }
    if eo_landmarks::features::subway() {
        pois.stations = stations(k);
        if crate::trains::enabled() {
            add_train_stations(&mut pois.stations, k);
        }
    }
    if rail_lines_enabled() {
        pois.rails = lines(paths);
    } else if eo_landmarks::features::subway() {
        pois.rails = rails(paths, k);
    }
    let args: Vec<String> = std::env::args().collect();
    pois.station_icons = station_icons_enabled();
    pois.layer_toggles = layers_enabled();
    pois.hide_lines = on_unless_off(&args, "map-hide-lines");
    pois.palette = palette_in(&args);
    pois.declutter = on_unless_off(&args, "map-declutter");
    pois.walk_mps = if on_unless_off(&args, "map-walk-time") { walk_speed() } else { 0.0 };
    pois
}

/// Every running way of the city's rail lines, in the street or under it, each
/// with its line (`tram::line_ways`, already on the scaled plan).
fn lines(paths: &DataPaths) -> Vec<RailWay> {
    use eo_landmarks::tram::Line;
    match eo_landmarks::tram::line_ways(&paths.repo_root) {
        Ok(ways) => ways
            .into_iter()
            .map(|w| RailWay {
                railway: w.railway,
                line: match w.line {
                    Line::Bart => RailLine::Bart,
                    Line::MuniMetro => RailLine::MuniMetro,
                    Line::Streetcar => RailLine::Streetcar,
                    Line::CableCar => RailLine::CableCar,
                    Line::Caltrain => RailLine::Caltrain,
                },
                points: w.points.iter().map(|p| [p[0] as f32, p[1] as f32]).collect(),
            })
            .collect(),
        Err(e) => {
            eprintln!("map: the rail lines are not marked: {e:#}");
            Vec::new()
        }
    }
}

/// Every garage of the registry at its footprint's centre: the drawn building's
/// where the city carries the record, else the registry's own centroid (a
/// record the footprint pack supersedes is no longer in the merged set).
fn garages(city: &City, k: f64) -> Vec<GarageMark> {
    let Some(records) = eo_kit::garages::records() else { return Vec::new() };
    let mut centres: HashMap<&str, [f32; 2]> = HashMap::new();
    for b in &city.buildings {
        if b.ring.is_empty() {
            continue;
        }
        let n = b.ring.len() as f32;
        let c = b.ring.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        centres.insert(b.id.as_str(), c);
    }
    records
        .iter()
        .map(|g| GarageMark {
            at: centres
                .get(g.key.as_str())
                .copied()
                .unwrap_or([(g.centroid[0] * k) as f32, (g.centroid[1] * k) as f32]),
            kind: g.kind.clone(),
            name: g.name.clone(),
            capacity: g.capacity,
        })
        .collect()
}

/// The underground stations of `eo-landmarks`' plan: the box under the street,
/// its entrances at the street and the lines its platforms serve, deepest first.
fn stations(k: f64) -> Vec<StationMark> {
    let Ok(all) = eo_landmarks::subway::stations() else { return Vec::new() };
    all.iter()
        .map(|st| {
            let mut levels: Vec<i32> = st.outline_levels.iter().map(|l| *l as i32).collect();
            levels.sort_unstable();
            let mut lines: Vec<String> = Vec::new();
            for l in levels {
                if st.platforms_on(l).next().is_none() {
                    continue; // a level with no platform (the concourse) serves no line
                }
                let line = if st.railway_of(l) == "subway" { "BART" } else { "Muni Metro" };
                if !lines.iter().any(|x| x == line) {
                    lines.push(line.to_string());
                }
            }
            StationMark {
                name: st.name.clone(),
                outline: st.outline_points().iter().map(|p| [(p[0] * k) as f32, (p[1] * k) as f32]).collect(),
                entrances: st.entrances.iter().filter(|e| e.levels.contains(&0.0)).map(|e| [(e.x * k) as f32, (e.z * k) as f32]).collect(),
                lines,
            }
        })
        .collect()
}

/// Opposite directions can name the same intersection in either order.
/// Also keep one badge where passengers change between services.
fn train_station_name(name: &str) -> &str {
    match name {
        "Metro Terminal" | "San Jose Avenue & Geneva Avenue" => "Balboa Park",
        "Church Street & Market Street" => "Church",
        "Right of Way & 18th Street" => "Church Street & 18th Street",
        "Church Street & Duboce Avenue" => "Duboce Avenue & Church Street",
        "46th Avenue & Taraval Street" => "Taraval Street & 46th Avenue",
        "Orizaba Avenue & Broad Street" => "Broad Street & Orizaba Avenue",
        "King Street & 4th Street" | "4th Street & King Street" | "San Francisco 4th & King Street" => "4th & King",
        "Mission Rock (Northbound)" | "Mission Rock (Southbound)" => "Mission Rock",
        _ => name,
    }
}

/// One point per stop, preserving the full outline and entrances wherever
/// an indoor plan exists. Repeated services on the same track count once
/// when finding the centre of the platforms.
fn add_train_stations(marks: &mut Vec<StationMark>, k: f64) {
    let routes = match eo_landmarks::trains::routes() {
        Ok(routes) => routes,
        Err(e) => {
            eprintln!("map: no train stop marks: {e:#}");
            return;
        }
    };
    let mut by_name = std::collections::BTreeMap::new();
    for route in routes {
        let line = match route.line.as_str() {
            "BART" => RailLine::Bart,
            "Caltrain" => RailLine::Caltrain,
            _ => RailLine::MuniMetro,
        };
        for stop in &route.stops {
            let name = train_station_name(&stop.name);
            let (points, lines) = by_name.entry(name).or_insert_with(|| (Vec::new(), Vec::new()));
            let p = route.points[stop.index];
            if !points.contains(&p) {
                points.push(p);
            }
            if !lines.contains(&line) {
                lines.push(line);
            }
        }
    }
    let first = marks.len();
    for (name, (points, lines)) in by_name {
        if marks[..first].iter().any(|m| m.name == name) {
            continue;
        }
        let [x, z] = points.iter().fold([0.0, 0.0], |[x, z], p| [x + p[0], z + p[1]]);
        let scale = k / points.len() as f64;
        marks.push(StationMark {
            name: name.to_owned(),
            outline: vec![[(x * scale) as f32, (z * scale) as f32]],
            entrances: Vec::new(),
            lines: RailLine::ALL.into_iter().filter(|l| lines.contains(l)).map(|l| l.label().to_owned()).collect(),
        });
    }
    // At a small map scale, transfer stations have first claim on a badge.
    marks[first..].sort_by_key(|mark| std::cmp::Reverse(mark.lines.len()));
}

/// Every rail way of the city file that runs underground, on the scaled plan.
fn rails(paths: &DataPaths, k: f64) -> Vec<RailWay> {
    match eo_landmarks::tram::underground_ways(&paths.repo_root) {
        Ok(ways) => ways
            .into_iter()
            .map(|w| RailWay {
                // as before the lines: BART's ways blue, every other way the Muni's red
                line: if w.railway == "subway" { RailLine::Bart } else { RailLine::MuniMetro },
                railway: w.railway,
                points: w.points.iter().map(|p| [(p[0] * k) as f32, (p[1] * k) as f32]).collect(),
            })
            .collect(),
        Err(e) => {
            eprintln!("map: the underground railway's ways are not marked: {e:#}");
            Vec::new()
        }
    }
}

// ---- The places built by hand (`MapPois::places`, `--no-map-places`) ----

/// The landmark viewpoints' file (eo-data places.rs reads it for the residents' routines).
const VIEWPOINTS: &str = "native/assets/landmark-viewpoints.json";

/// A landmark pin's street clears the landmark's drawn box by this, metres:
/// the map landing's drop from over it meets the street, not the landmark's edge.
const CLEAR_M: f64 = 2.0;

/// `--no-map-places`: the map's marks without the places built by hand (the
/// landmarks, a fuel station); the garages, the stations and the rail ways as
/// they are. On by default; the last of it and `--map-places` wins.
pub fn places_enabled() -> bool {
    places_enabled_in(&std::env::args().collect::<Vec<_>>())
}

fn places_enabled_in(args: &[String]) -> bool {
    crate::last_switch_in(args, "map-places").unwrap_or(true)
}

/// The places for this run: none with `--no-map-pois` or `--no-map-places`, else [`places`].
pub fn places_for_run(world: &crate::World, args: &crate::Args) -> Vec<PlaceMark> {
    if !enabled() || !places_enabled() {
        return Vec::new();
    }
    let places = places(world, args);
    eprintln!("map: {} places ({})", places.len(), places.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", "));
    places
}

/// The places `world` built.
pub fn places(world: &crate::World, args: &crate::Args) -> Vec<PlaceMark> {
    let city = &world.city;
    let mut places: Vec<(String, PlaceMark)> = Vec::new();
    if let Some(lm) = &world.landmarks {
        let built: Vec<&str> = lm.boxes.iter().map(|(id, ..)| id.as_str()).collect();
        places.extend(registry_landmarks(&built));
        // the second landmark pass (main.rs: `--no-landmarks2` leaves both out).
        if args.landmarks2 {
            places.push(ferry_building());
            if eo_landmarks::dolores_park::enabled() {
                let [x, z] = eo_landmarks::dolores_park::centre();
                places.push(("dolores-park".into(), PlaceMark::new(PlaceKind::Landmark, "Mission Dolores Park", [x as f32, z as f32])));
            }
        }
    }
    if world.park.as_ref().is_some_and(|p| p.has_conservatory())
        && let Some(at) = site(city, &[eo_landmarks::conservatory::RECORD_ID])
    {
        places.push(("conservatory".into(), PlaceMark::new(PlaceKind::Landmark, "Conservatory of Flowers", at)));
    }
    let views = viewpoints(&world.paths.repo_root, city);
    let mut boxes: HashMap<&str, Plan> = world.landmarks.iter().flat_map(|lm| lm.boxes.iter()).map(|(id, lo, hi)| (id.as_str(), grown([lo[0], lo[2]], [hi[0], hi[2]]))).collect();
    if let Some(b) = records_box(city, &[FUEL_CANOPY_ID]) {
        boxes.insert("fuel-station", b);
    }
    places.into_iter().map(|(id, pin)| aim(pin, views.get(id.as_str()).copied(), boxes.get(id.as_str()).copied(), city)).collect()
}

/// A box on the plan, (least x, z), (most x, z), metres.
type Plan = ([f64; 2], [f64; 2]);

/// A landmark's drawn box (x, z) grown by `CLEAR_M`.
fn grown(lo: [f32; 2], hi: [f32; 2]) -> Plan {
    ([f64::from(lo[0]) - CLEAR_M, f64::from(lo[1]) - CLEAR_M], [f64::from(hi[0]) + CLEAR_M, f64::from(hi[1]) + CLEAR_M])
}

/// Aim `pin`'s teleport: at its viewpoint, else the walkable street or path at
/// grade nearest it outside `keep_out`, the landmark's grown box. (A station
/// already stands at its entrance.)
fn aim(pin: PlaceMark, view: Option<[f32; 2]>, keep_out: Option<Plan>, city: &City) -> PlaceMark {
    if pin.kind == PlaceKind::Station {
        return pin;
    }
    let go = view.or_else(|| street_by(city, [f64::from(pin.at[0]), f64::from(pin.at[1])], keep_out).map(|[x, z]| [x as f32, z as f32]));
    match go {
        Some(go) => pin.going_to(go),
        None => pin,
    }
}

/// The point nearest `here` of a walkable street or path (fly.rs
/// `walkable_road`) at grade (not on a bridge), outside `keep_out`.
fn street_by(city: &City, here: [f64; 2], keep_out: Option<Plan>) -> Option<[f64; 2]> {
    let mut best: Option<([f64; 2], f64)> = None;
    for road in city.roads.iter().filter(|r| crate::fly::walkable_road(r) && !r.bridge) {
        for seg in road.points64.windows(2) {
            for (a, b) in outside(seg[0], seg[1], keep_out) {
                let p = nearest_on(a, b, here);
                let d = (p[0] - here[0]).hypot(p[1] - here[1]);
                if best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((p, d));
                }
            }
        }
    }
    best.map(|(p, _)| p)
}

/// The point of segment a-b nearest `here`.
fn nearest_on(a: [f64; 2], b: [f64; 2], here: [f64; 2]) -> [f64; 2] {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if len2 > 0.0 { (((here[0] - a[0]) * ab[0] + (here[1] - a[1]) * ab[1]) / len2).clamp(0.0, 1.0) } else { 0.0 };
    [a[0] + t * ab[0], a[1] + t * ab[1]]
}

/// The parts of segment a-b outside the box `keep_out` (all of it with none):
/// the slab method finds the span [t0, t1] of a + t (b - a) inside the box.
fn outside(a: [f64; 2], b: [f64; 2], keep_out: Option<Plan>) -> Vec<([f64; 2], [f64; 2])> {
    let Some((lo, hi)) = keep_out else { return vec![(a, b)] };
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for i in 0..2 {
        let d = b[i] - a[i];
        if d == 0.0 {
            if a[i] < lo[i] || a[i] > hi[i] {
                return vec![(a, b)];
            }
            continue;
        }
        let (u, v) = ((lo[i] - a[i]) / d, (hi[i] - a[i]) / d);
        t0 = t0.max(u.min(v));
        t1 = t1.min(u.max(v));
        if t0 > t1 {
            return vec![(a, b)];
        }
    }
    let at = |t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    let mut parts = Vec::new();
    if t0 > 0.0 {
        parts.push((a, at(t0)));
    }
    if t1 < 1.0 {
        parts.push((at(t1), b));
    }
    parts
}

/// The registry's landmarks among `built`, at their anchors on the drawn plan
/// (the registry's anchor moved as eo-landmarks set.rs moves the landmark).
fn registry_landmarks(built: &[&str]) -> Vec<(String, PlaceMark)> {
    let js = eo_landmarks::LandmarksJs::get();
    js.registry
        .values()
        .filter(|r| built.contains(&r.id.as_str()))
        .filter_map(|r| {
            let (x, z) = (r.anchor["x"].as_f64()?, r.anchor["z"].as_f64()?);
            let d = eo_landmarks::set::ground_scale_shift(js, &r.id);
            Some((r.id.clone(), PlaceMark::new(PlaceKind::Landmark, r.name.clone(), [(x + d[0]) as f32, (z + d[1]) as f32])))
        })
        .collect()
}

/// The Ferry Building at its clock tower's surveyed centre, on the drawn plan.
fn ferry_building() -> (String, PlaceMark) {
    let [x, z] = eo_data::groundscale::plan(eo_landmarks::ferry_building::spec().tower.centre_surveyed);
    ("ferry-building".into(), PlaceMark::new(PlaceKind::Landmark, "Ferry Building", [x as f32, z as f32]))
}

/// The fuel station's canopy record (gas_station.rs `CANOPY_ID` on the
/// `--gas-station` branch; its shop is record 267730623).
pub const FUEL_CANOPY_ID: &str = "267730627";

/// The name the pin gives the fuel station: the hand-built site's own (an
/// original name; the record's brand is never shown).
pub const FUEL_STATION_NAME: &str = "Fogline fuel station";

/// The fuel station's pin, where `--gas-station` builds it: at the centre of
/// its canopy's record, its teleport at the street beside it (`aim`, outside
/// the canopy's box). None when the city lacks the record. `places` gains it
/// with one line once the site is on this branch:
/// `if world.gas_station.is_some() && let Some(p) = fuel_station(city) { places.push(p) }`.
pub fn fuel_station(city: &City) -> Option<(String, PlaceMark)> {
    let at = site(city, &[FUEL_CANOPY_ID])?;
    Some(("fuel-station".into(), PlaceMark::new(PlaceKind::Fuel, FUEL_STATION_NAME, at)))
}

/// [`fuel_station`]'s pin with its teleport aimed as `places` aims it (the
/// street beside it, clear of the canopy): `--capture-ui map-fuel`'s preview
/// of the pin before the site lands.
pub fn fuel_station_pin(city: &City) -> Option<PlaceMark> {
    let (_, pin) = fuel_station(city)?;
    Some(aim(pin, None, records_box(city, &[FUEL_CANOPY_ID]), city))
}

/// The box of the building records `ids` on the plan, grown by `CLEAR_M`.
fn records_box(city: &City, ids: &[&str]) -> Option<Plan> {
    let pts: Vec<[f32; 2]> = city.buildings.iter().filter(|b| ids.contains(&b.id.trim_start_matches("sf-building-"))).flat_map(|b| b.ring.iter().copied()).collect();
    let lo = pts.iter().fold([f32::MAX; 2], |a, p| [a[0].min(p[0]), a[1].min(p[1])]);
    let hi = pts.iter().fold([f32::MIN; 2], |a, p| [a[0].max(p[0]), a[1].max(p[1])]);
    (!pts.is_empty()).then(|| grown(lo, hi))
}

/// The middle of the building records `ids` (their footprints' area centroid),
/// where a place built on them stands; None when the city has none of them.
pub fn site(city: &City, ids: &[&str]) -> Option<[f32; 2]> {
    let (mut a, mut cx, mut cz) = (0.0f64, 0.0f64, 0.0f64);
    for b in city.buildings.iter().filter(|b| ids.contains(&b.id.trim_start_matches("sf-building-"))) {
        for (i, p) in b.ring.iter().enumerate() {
            let q = b.ring[(i + 1) % b.ring.len()];
            let cross = f64::from(p[0]) * f64::from(q[1]) - f64::from(q[0]) * f64::from(p[1]);
            a += cross;
            cx += (f64::from(p[0]) + f64::from(q[0])) * cross;
            cz += (f64::from(p[1]) + f64::from(q[1])) * cross;
        }
    }
    (a.abs() > 1e-6).then(|| [(cx / (3.0 * a)) as f32, (cz / (3.0 * a)) as f32])
}

#[derive(serde::Deserialize)]
struct Viewpoints {
    viewpoints: Vec<Viewpoint>,
}

#[derive(serde::Deserialize)]
struct Viewpoint {
    id: String,
    lat: f64,
    lon: f64,
}

/// The landmark viewpoints by id, on the drawn plan (empty when the file is missing).
fn viewpoints(repo_root: &Path, city: &City) -> HashMap<String, [f32; 2]> {
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let parsed = std::fs::read(repo_root.join(VIEWPOINTS)).ok().and_then(|b| serde_json::from_slice::<Viewpoints>(&b).ok());
    parsed
        .map(|v| {
            v.viewpoints
                .into_iter()
                .map(|p| {
                    let [x, z] = geo.plan_xz(p.lat, p.lon);
                    (p.id, [x as f32, z as f32])
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> (DataPaths, City) {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        (paths, city)
    }

    #[test]
    fn the_garage_marks_are_every_registry_garage_at_its_footprint() {
        let (_, city) = world();
        let k = eo_data::groundscale::scale();
        let marks = garages(&city, k);
        let records = eo_kit::garages::records().expect("the registry loads");
        assert_eq!(marks.len(), 154, "every garage of the registry (sf-garages.NOTICE.txt)");
        assert_eq!(marks.len(), records.len());
        // The registry's own tally: 103 multi-storey, 8 rooftop, 7 underground, 36 unknown.
        let mut count: std::collections::BTreeMap<&str, usize> = Default::default();
        for g in &marks {
            *count.entry(g.kind.as_str()).or_default() += 1;
        }
        assert_eq!(count.get("multi-storey"), Some(&103));
        assert_eq!(count.get("rooftop"), Some(&8));
        assert_eq!(count.get("underground"), Some(&7));
        assert_eq!(count.get("unknown"), Some(&36));
        // The Fifth and Mission garage (833 Mission St) is marked at its own building, named.
        let fifth = marks.iter().find(|g| g.name.as_deref() == Some("Fifth and Mission Garage")).expect("833 Mission St");
        assert_eq!(fifth.capacity, Some(2585));
        let b = city.buildings.iter().find(|b| b.id == "156123224").expect("the building");
        let n = b.ring.len() as f32;
        let c = b.ring.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
        assert!((fifth.at[0] - c[0]).abs() < 1e-3 && (fifth.at[1] - c[1]).abs() < 1e-3, "at its footprint's centre: {:?} vs {c:?}", fifth.at);
        // Its registry centroid is that same footprint.
        let r = records.iter().find(|r| r.key == "156123224").expect("the record");
        assert!((r.centroid[0] - c[0] as f64).abs() < 1.0 && (r.centroid[1] - c[1] as f64).abs() < 1.0, "the registry's centroid {:?} vs {c:?}", r.centroid);
        // The one garage the merged city no longer carries (its record is superseded by the footprint
        // pack) is still marked, at the registry's own centroid.
        let ids: std::collections::HashSet<&str> = city.buildings.iter().map(|b| b.id.as_str()).collect();
        let gone: Vec<&eo_kit::garages::Record> = records.iter().filter(|g| !ids.contains(g.key.as_str())).collect();
        assert_eq!(gone.len(), 1, "one superseded record: {:?}", gone.iter().map(|g| &g.key).collect::<Vec<_>>());
        let at = [(gone[0].centroid[0] * k) as f32, (gone[0].centroid[1] * k) as f32];
        assert!(marks.iter().any(|m| m.at == at), "marked at the registry's centroid {at:?}");
    }

    #[test]
    fn the_station_marks_are_the_plan_s_stations_with_their_entrances() {
        let marks = stations(eo_data::groundscale::scale());
        assert_eq!(marks.len(), eo_landmarks::subway::stations().unwrap().len());
        let e = marks.iter().find(|s| s.name == "Embarcadero").expect("Embarcadero");
        assert_eq!(e.lines, ["BART", "Muni Metro"], "deepest first: the BART platform, then Muni Metro's");
        assert_eq!(e.entrances.len(), 7, "six street entrances and the lift");
        assert!(e.outline.len() >= 3 && e.outline.first() != e.outline.last(), "the box, open: the mesh closes it");
    }

    #[test]
    fn train_stops_share_one_mark_per_station_and_keep_the_indoor_plan() {
        let k = eo_data::groundscale::scale();
        let plan = stations(k);
        let mut marks = plan.clone();
        add_train_stations(&mut marks, k);
        assert_eq!(&marks[..plan.len()], &plan);
        let by_name: HashMap<_, _> = marks.iter().map(|m| (m.name.as_str(), m)).collect();
        assert_eq!(by_name.len(), marks.len());
        for route in eo_landmarks::trains::routes().unwrap() {
            for stop in &route.stops {
                let mark = by_name[train_station_name(&stop.name)];
                let [x, z] = route.points[stop.index];
                let n = mark.outline.len() as f64;
                let [mx, mz] = mark.outline.iter().fold([0.0, 0.0], |[a, b], p| [a + p[0] as f64 / n, b + p[1] as f64 / n]);
                assert!((mx / k - x).hypot(mz / k - z) < 160.0, "{} too far from its badge", stop.name);
            }
        }
        assert_eq!(by_name["4th & King"].lines, ["Muni Metro", "Caltrain"]);
        assert_eq!(by_name["Balboa Park"].lines, ["BART", "Muni Metro"]);
        assert_eq!(by_name["Chinatown-Rose Pak"].lines, ["Muni Metro"]);
        assert_eq!(by_name["22nd Street"].lines, ["Caltrain"]);
        assert!(marks[plan.len()..].iter().all(|m| m.outline.len() == 1 && m.entrances.is_empty()));
    }

    #[test]
    fn the_rail_marks_are_every_underground_way_of_the_city_file() {
        let (paths, _) = world();
        let ways = rails(&paths, eo_data::groundscale::scale());
        let table = eo_landmarks::tram::tunnel_ways().unwrap();
        assert_eq!(ways.len(), table.len(), "every way of the underground table (98)");
        assert!(ways.iter().all(|w| w.points.len() >= 2));
        let mut kinds: std::collections::BTreeMap<&str, usize> = Default::default();
        for w in &ways {
            *kinds.entry(w.railway.as_str()).or_default() += 1;
        }
        assert_eq!(kinds.get("subway"), Some(&23), "BART's ways");
        assert_eq!(kinds.get("light_rail"), Some(&67), "Muni's");
        assert_eq!(kinds.get("rail"), Some(&8));
    }

    fn line(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn the_places_switch_is_on_by_default_and_the_last_word_wins() {
        assert!(places_enabled_in(&line(&["eo-app", "--play"])));
        assert!(!places_enabled_in(&line(&["eo-app", "--play", "--no-map-places"])));
        assert!(places_enabled_in(&line(&["eo-app", "--no-map-places", "--map-places"])));
        assert!(!places_enabled_in(&line(&["eo-app", "--map-places", "--no-map-places"])));
        // `--no-map-pois` (every mark) is read on its own, by `enabled`.
        assert!(places_enabled_in(&line(&["eo-app", "--no-map-pois"])));
    }

    #[test]
    fn the_transit_and_layer_switches_are_on_by_default_and_the_last_word_wins() {
        for name in ["map-rail-lines", "map-station-icons", "map-layers", "map-hide-lines", "map-declutter", "map-walk-time"] {
            let (on, off) = (format!("--{name}"), format!("--no-{name}"));
            assert!(on_unless_off(&line(&["eo-app", "--play"]), name), "{name}");
            assert!(!on_unless_off(&line(&["eo-app", "--play", &off]), name), "{off}");
            assert!(on_unless_off(&line(&["eo-app", &off, &on]), name), "{off} {on}");
            assert!(!on_unless_off(&line(&["eo-app", &on, &off]), name), "{on} {off}");
        }
    }

    /// The marks' palette: harbor unless asked, the last palette switch wins,
    /// `--no-map-palette` the classic colours.
    #[test]
    fn the_palette_is_harbor_unless_asked_and_the_last_word_wins() {
        assert_eq!(palette_in(&line(&["eo-app", "--play"])), MapPalette::Harbor);
        assert_eq!(palette_in(&line(&["eo-app", "--no-map-palette"])), MapPalette::Classic);
        assert_eq!(palette_in(&line(&["eo-app", "--map-palette-signal"])), MapPalette::Signal);
        assert_eq!(palette_in(&line(&["eo-app", "--map-palette-glass", "--no-map-palette"])), MapPalette::Classic);
        assert_eq!(palette_in(&line(&["eo-app", "--no-map-palette", "--map-palette"])), MapPalette::Harbor);
        assert_eq!(palette_in(&line(&["eo-app", "--map-palette-classic"])), MapPalette::Harbor, "classic is --no-map-palette");
        // the cards' walking speed is the California MUTCD's 3.5 ft/s
        assert!((walk_speed() - 3.5 * 0.3048).abs() < 0.002, "{}", walk_speed());
    }

    /// The fuel station's pin (for `--gas-station`): on its canopy's record, a
    /// fuel badge with the site's own name (no brand), its teleport at the
    /// street beside it, outside the canopy, near 19th Avenue and Lincoln Way.
    #[test]
    fn the_fuel_station_pin_is_on_its_canopy_and_goes_to_the_street_beside_it() {
        let paths = DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        let (id, pin) = fuel_station(&city).expect("the canopy's record is in the city");
        assert_eq!((id.as_str(), pin.kind, pin.name.as_str()), ("fuel-station", PlaceKind::Fuel, FUEL_STATION_NAME));
        let canopy = city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == FUEL_CANOPY_ID).unwrap();
        let inside = |q: [f32; 2]| {
            let ring = &canopy.ring;
            let mut c = false;
            for i in 0..ring.len() {
                let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < a[0] + (q[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
                    c = !c;
                }
            }
            c
        };
        assert!(inside(pin.at), "the pin is on the canopy");
        let aimed = fuel_station_pin(&city).unwrap();
        assert_eq!(aimed.at, pin.at);
        let (lo, hi) = records_box(&city, &[FUEL_CANOPY_ID]).unwrap();
        let g = [f64::from(aimed.go[0]), f64::from(aimed.go[1])];
        assert!(g[0] < lo[0] || g[0] > hi[0] || g[1] < lo[1] || g[1] > hi[1], "the teleport is outside the canopy: {g:?}");
        let d = (aimed.go[0] - pin.at[0]).hypot(aimed.go[1] - pin.at[1]);
        assert!(d < 60.0, "the street beside it: {d:.1} m");
        // the junction of 19th Avenue and Lincoln Way, from the city's own roads
        let pts = |name: &str| -> Vec<[f32; 2]> { city.roads.iter().filter(|r| r.name == name).flat_map(|r| r.points.iter().copied()).collect() };
        let (ave, way) = (pts("19th Avenue"), pts("Lincoln Way"));
        assert!(!ave.is_empty() && !way.is_empty());
        let j = ave.iter().flat_map(|a| way.iter().map(move |b| (a, b))).min_by(|x, y| (x.0[0] - x.1[0]).hypot(x.0[1] - x.1[1]).total_cmp(&(y.0[0] - y.1[0]).hypot(y.0[1] - y.1[1]))).map(|(a, _)| *a).unwrap();
        let d = (pin.at[0] - j[0]).hypot(pin.at[1] - j[1]);
        assert!(d < 120.0, "at 19th Avenue and Lincoln Way: {d:.0} m");
    }

    /// The map's rail lines are every line of the city, in the street and under
    /// it; `--no-map-rail-lines` (`rails`) marks the tunnel ways as before: BART's
    /// blue and every other way the Muni's red, each one of the lines' ways.
    #[test]
    fn the_rail_lines_are_every_line_and_the_old_tunnel_ways_keep_their_colours() {
        let paths = DataPaths::discover().unwrap();
        let ways = lines(&paths);
        for l in RailLine::ALL {
            let n = ways.iter().filter(|w| w.line == l).count();
            assert!(n >= 10, "{l:?}: {n} ways");
        }
        assert!(ways.iter().all(|w| w.points.len() >= 2 && w.points.iter().all(|p| p[0].is_finite() && p[1].is_finite())));
        let old = rails(&paths, eo_data::groundscale::scale());
        assert!(!old.is_empty());
        for w in &old {
            assert_eq!(w.line, if w.railway == "subway" { RailLine::Bart } else { RailLine::MuniMetro }, "{}", w.railway);
        }
        // a tunnel way that runs a line is drawn with it (the old ways that are no line's are yards and crossovers)
        let firsts: std::collections::HashSet<[i64; 2]> = ways.iter().map(|w| w.points[0].map(|v| (v * 10.0).round() as i64)).collect();
        let shared = old.iter().filter(|w| firsts.contains(&w.points[0].map(|v| (v * 10.0).round() as i64))).count();
        assert!(shared * 2 > old.len(), "{shared} of {} tunnel ways are lines' ways", old.len());
    }

    #[test]
    fn a_landmark_pin_is_at_its_registry_anchor_only_when_built() {
        let js = eo_landmarks::LandmarksJs::get();
        let none = registry_landmarks(&[]);
        assert!(none.is_empty(), "nothing built, nothing pinned");
        let pins = registry_landmarks(&["golden-gate-bridge", "coit-tower", "not-a-landmark"]);
        assert_eq!(pins.iter().map(|(id, _)| id.as_str()).collect::<Vec<_>>(), ["coit-tower", "golden-gate-bridge"]);
        for (id, p) in &pins {
            let r = &js.registry[id];
            assert_eq!(p.name, r.name);
            let d = eo_landmarks::set::ground_scale_shift(js, id);
            let a = [(r.anchor["x"].as_f64().unwrap() + d[0]) as f32, (r.anchor["z"].as_f64().unwrap() + d[1]) as f32];
            assert_eq!(p.at, a, "{id}: the registry's anchor");
        }
        // Every registry landmark the set can build has a name and an anchor.
        let all: Vec<&str> = js.registry.keys().map(String::as_str).collect();
        assert_eq!(registry_landmarks(&all).len(), js.registry.len());
    }

    #[test]
    fn the_ferry_building_pin_is_at_its_clock_tower() {
        let (_, p) = ferry_building();
        let [x, z] = eo_data::groundscale::plan(eo_landmarks::ferry_building::spec().tower.centre_surveyed);
        assert_eq!(p.at, [x as f32, z as f32]);
        assert_eq!(p.name, "Ferry Building");
    }

    #[test]
    fn a_site_is_the_middle_of_its_records() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = City::load(&paths).unwrap();
        assert_eq!(site(&city, &["no-such-record"]), None);
        let at = site(&city, &[eo_landmarks::conservatory::RECORD_ID]).expect("the Conservatory's record");
        let b = city.buildings.iter().find(|b| b.id.trim_start_matches("sf-building-") == eo_landmarks::conservatory::RECORD_ID).unwrap();
        let (lo, hi) = b.ring.iter().fold(([f32::MAX; 2], [f32::MIN; 2]), |(lo, hi), p| ([lo[0].min(p[0]), lo[1].min(p[1])], [hi[0].max(p[0]), hi[1].max(p[1])]));
        assert!((lo[0]..=hi[0]).contains(&at[0]) && (lo[1]..=hi[1]).contains(&at[1]), "{at:?} inside {lo:?}..{hi:?}");
        // The viewpoints file names the Ferry Building's and Coit Tower's spots, on the drawn plan.
        let views = viewpoints(&paths.repo_root, &city);
        let (_, ferry) = ferry_building();
        let v = views["ferry-building"];
        assert!((v[0] - ferry.at[0]).hypot(v[1] - ferry.at[1]) < 60.0, "the promenade in front of the tower: {v:?} vs {:?}", ferry.at);
        assert!(views.contains_key("coit-tower"));
        let aimed = aim(ferry.clone(), Some(v), None, &city);
        assert_eq!((aimed.at, aimed.go), (ferry.at, v));
        // Without a viewpoint, the walkable road at grade nearest the place.
        let free = aim(ferry.clone(), None, None, &city);
        let (road, p, _) = crate::fly::nearest_road(&city, f64::from(free.go[0]), f64::from(free.go[1]), |r| crate::fly::walkable_road(r) && !r.bridge).unwrap();
        assert!(!road.bridge && (p.x as f32 - free.go[0]).hypot(p.y as f32 - free.go[1]) < 0.01, "on a street at grade");
        // ... and outside the place's box, on its edge here (a street crosses it).
        let at = [f64::from(ferry.at[0]), f64::from(ferry.at[1])];
        let keep_out = ([at[0] - 80.0, at[1] - 80.0], [at[0] + 80.0, at[1] + 80.0]);
        let kept = aim(ferry.clone(), None, Some(keep_out), &city);
        let g = [f64::from(kept.go[0]), f64::from(kept.go[1])];
        let inside = |p: [f64; 2]| (keep_out.0[0] + 0.01..keep_out.1[0] - 0.01).contains(&p[0]) && (keep_out.0[1] + 0.01..keep_out.1[1] - 0.01).contains(&p[1]);
        assert!(!inside(g), "{g:?} outside {keep_out:?}");
        assert!((g[0] - at[0]).hypot(g[1] - at[1]) < 200.0, "a street by the box: {g:?}");
    }

    #[test]
    fn the_part_of_a_street_outside_a_box_is_cut_at_its_edges() {
        let b = ([0.0, 0.0], [10.0, 10.0]);
        assert_eq!(outside([-5.0, 5.0], [15.0, 5.0], Some(b)), [([-5.0, 5.0], [0.0, 5.0]), ([10.0, 5.0], [15.0, 5.0])], "through");
        assert_eq!(outside([-5.0, 5.0], [5.0, 5.0], Some(b)), [([-5.0, 5.0], [0.0, 5.0])], "into");
        assert!(outside([2.0, 2.0], [8.0, 8.0], Some(b)).is_empty(), "inside");
        assert_eq!(outside([-5.0, 20.0], [15.0, 20.0], Some(b)), [([-5.0, 20.0], [15.0, 20.0])], "past");
        assert_eq!(outside([-5.0, 5.0], [-5.0, 9.0], Some(b)), [([-5.0, 5.0], [-5.0, 9.0])], "beside, along an axis");
        assert_eq!(outside([1.0, 2.0], [3.0, 4.0], None), [([1.0, 2.0], [3.0, 4.0])], "no box");
        assert_eq!(nearest_on([0.0, 0.0], [10.0, 0.0], [4.0, 3.0]), [4.0, 0.0]);
        assert_eq!(nearest_on([0.0, 0.0], [10.0, 0.0], [-4.0, 3.0]), [0.0, 0.0]);
    }
}
