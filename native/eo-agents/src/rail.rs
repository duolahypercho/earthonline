//! Rigid rolling stock and the small, reusable set of railway modules. The
//! library cache is independent of the traffic and pedestrian cooks.
use crate::library::{Library, MAX_MESHES, read_cache, write_cache};
use crate::rail_geometry as geo;
use crate::vehicles::CookedBody;
use anyhow::{Result, ensure};
use eo_assets::manifest::AssetRef;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;
mod passenger_map;
pub use passenger_map::station_pixel;

/// Vehicle models have no skeleton. This marker keeps rail meshes out of
/// the road vehicle material and traffic budgets in agents_types.wgsl.
pub const RAIL: u32 = 0x5241494c;
pub const CAR: u32 = 1;

/// A rigid rolling-stock body, distinguished from the fitted rail modules.
pub fn is_rolling_stock(model: &crate::GpuModel) -> bool {
    model.skeleton == RAIL && model.pad[0] == CAR
}
pub const MODULE: u32 = 2;
pub const SIGN: u32 = 3;
pub const ENTRANCE: u32 = 4;
pub const GANTRY: u32 = 5;
/// Bit nine is free on cars. Station modules use it for their platform fit.
pub const CABIN_LIGHT: u32 = 1 << 9;
pub const ENTRANCE_LENGTH: f32 = 10.;

#[derive(Clone, Copy)]
pub struct Models {
    pub cab: u32,
    pub coach: u32,
    pub track: u32,
    pub bore: u32,
    pub horizon: u32,
    pub hall_horizon: Option<[u32; 2]>,
    pub hall: u32,
    pub central: u32,
    pub vault: u32,
    pub glen: u32,
    pub wall: u32,
    pub board: u32,
    pub surface: u32,
    pub stop: u32,
    pub entrance: u32,
    pub gantry: u32,
    /// First packed texel record in the rebased agent material buffer.
    pub system_map: u32,
    mission: Mission,
    subway: CentralSubway,
}

#[derive(Clone, Copy)]
struct Mission {
    active: bool,
    outbound: bool,
    halls: [u32; 2],
    boards: [[u32; 4]; 2],
    portal: u32,
}

pub fn mission_index(stop: &str) -> Option<usize> {
    match stop {
        "16th Street Mission" => Some(0),
        "24th Street Mission" => Some(1),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct CentralSubway {
    active: bool,
    rose_pak: u32,
    union: u32,
    moscone: u32,
    portal: u32,
    // Flat ceiling or vaulted roof, then the three fixed sign markers.
    boards: [[u32; 3]; 2],
}

impl Models {
    pub fn with_mission(mut self, direction: u8) -> Self {
        self.mission.active = true;
        self.mission.outbound = direction == 0;
        self
    }

    pub fn station_end(&self, name: &str) -> u32 {
        if self.mission.active && mission_index(name).is_some() {
            self.mission.portal
        } else {
            self.wall
        }
    }

    /// Apply only to the T line. Its underground stops have shared
    /// islands, so both directions use the same architectural family.
    pub fn with_central_subway(mut self) -> Self {
        self.subway.active = true;
        self.vault = self.subway.rose_pak;
        self.central = self.subway.union;
        self.wall = self.subway.portal;
        self
    }

    pub fn station_board(&self, name: &str, marker: i32) -> u32 {
        if self.mission.active
            && let Some(index) = mission_index(name)
        {
            // The paired platforms have just one central run of stairs.
            let part = match (self.mission.outbound, marker) {
                (true, 0 | -3 | 3) => 1,
                (true, 2) => 2,
                (true, -2) => 3,
                _ => 0,
            };
            return self.mission.boards[index][part];
        }
        if !self.subway.active {
            return self.board;
        }
        let vault = usize::from(name == "Chinatown-Rose Pak");
        self.subway.boards[vault][(marker.signum() + 1) as usize]
    }

    /// Use one shared mesh per architectural family. Station names are
    /// from the route extract, before map labels and aliases are applied.
    pub fn station_hall(&self, name: &str, line: &str) -> u32 {
        if self.mission.active
            && line == "BART"
            && let Some(index) = mission_index(name)
        {
            return self.mission.halls[index];
        }
        match (line, name) {
            ("T", "Chinatown-Rose Pak") => self.vault,
            ("T", "Yerba Buena/Moscone") if self.subway.active => self.subway.moscone,
            ("T", _) | ("BART", "Civic Center") => self.central,
            ("BART", "16th Street Mission" | "24th Street Mission") => self.vault,
            ("BART", "Glen Park") => self.glen,
            _ => self.hall,
        }
    }
}

#[derive(Deserialize)]
struct Manifest {
    models: BTreeMap<String, AssetRef>,
    #[serde(rename = "cabinLight")]
    cabin_light: String,
    uv: Option<String>,
}

impl Manifest {
    // Before the exporter added metre-scale charts the bake occupied UV0.
    // Choose once for the verified set. Never retry a missing UV1 as UV0.
    fn cabin_channel(&self) -> Result<u32> {
        match self.uv.as_deref() {
            None if self.cabin_light == "scripts/blender-subway/cabin_light.py" => Ok(0),
            Some(uv)
                if uv.starts_with("TEXCOORD_0 ")
                    && uv.contains("TEXCOORD_1 ambient and ceiling lamp visibility") =>
            {
                Ok(1)
            }
            _ => anyhow::bail!("unknown train cabin visibility layout"),
        }
    }
}

// Give each pane its own unit square. The glass edge treatment must stay
// attached to the rubber seal, including while a door slides. The cab's
// curved glazing is split at normal seams in glTF. Weld only for this
// traversal and only within a material, leaving the exported normals intact.
fn optical_uvs(body: &mut CookedBody, panes: bool) {
    let mut edges = BTreeMap::<usize, Vec<usize>>::new();
    let mut shared = BTreeMap::new();
    let indices = if panes { &body.glass } else { &body.opaque };
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let material = (body.vertices[a].tag & 0xffff) as usize;
        if !panes
            && !matches!(
                body.material_names[material].as_str(),
                "headlamp"
                    | "cab_brow"
                    | "destination"
                    | "passenger_display"
                    | "cabin_safety"
                    | "cabin_priority"
                    | "cabin_poster"
                    | "door_pos_door_notice"
                    | "door_neg_door_notice"
            )
        {
            continue;
        }
        for (i, j) in [(a, b), (b, c), (c, a)] {
            edges.entry(i).or_default().push(j);
            if panes {
                let pos = body.vertices[i].pos.map(|x| (x * 10000.).round() as i32);
                let first = *shared.entry((material, pos)).or_insert(i);
                if i != first {
                    edges.entry(i).or_default().push(first);
                    edges.entry(first).or_default().push(i);
                }
            }
        }
    }
    while let Some((&start, _)) = edges.first_key_value() {
        let mut pending = vec![start];
        let mut group = vec![];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        while let Some(i) = pending.pop() {
            let Some(neighbours) = edges.remove(&i) else {
                continue;
            };
            pending.extend(neighbours);
            group.push(i);
            for k in 0..3 {
                lo[k] = lo[k].min(body.vertices[i].pos[k]);
                hi[k] = hi[k].max(body.vertices[i].pos[k]);
            }
        }
        let index = (body.vertices[start].tag & 0xffff) as usize;
        let name = body.material_names[index].as_str();
        let inside = matches!(
            name,
            "passenger_display"
                | "door_pos_door_notice"
                | "door_neg_door_notice"
                | "cabin_safety"
                | "cabin_priority"
                | "cabin_poster"
        );
        let sign = inside || name == "destination";
        let side = (panes || sign) && hi[2] - lo[2] > hi[0] - lo[0];
        // Read from outside. Side boards on the right flank run towards
        // -Z, and the opposite end of a double-ended cab runs towards -X.
        let reverse = if side { lo[0] > 0. } else { hi[2] < 0. };
        for i in group {
            let v = &mut body.vertices[i];
            v.uv = [if side { 2 } else { 0 }, 1].map(|k| {
                (((v.pos[k] - lo[k]) / (hi[k] - lo[k]).max(0.001)) * 65535.).round() as u16
            });
            if sign {
                if reverse != inside {
                    v.uv[0] = u16::MAX - v.uv[0];
                }
                v.uv[1] = u16::MAX - v.uv[1];
            }
        }
    }
}

fn car(bytes: &[u8], cabin_channel: u32) -> Result<CookedBody> {
    // The shader samples shared scans in metric car space. Reserve the
    // packed GPU UV pair for the two fractions baked in CabinVisibility.
    let mut body = crate::props::cook_static_glb(bytes, Some(cabin_channel))?;
    optical_uvs(&mut body, false);
    optical_uvs(&mut body, true);
    for v in &mut body.vertices {
        let name = &body.material_names[(v.tag & 0xffff) as usize];
        if name.starts_with("door_pos_") {
            v.tag |= 15 << 16;
        } else if name.starts_with("door_neg_") {
            v.tag |= 16 << 16;
        }
    }
    for (m, name) in body.materials.iter_mut().zip(&body.material_names) {
        if m.flags & crate::F_BLEND != 0 {
            m.flags |= crate::F_GLASS | crate::F_THIN_GLASS;
            m.thin_absorption = 0.25;
        }
        let finish = name
            .strip_prefix("door_pos_")
            .or_else(|| name.strip_prefix("door_neg_"))
            .unwrap_or(name);
        // Carry slide direction to the fragment stage so brushed grain and
        // abrasion can be evaluated at the leaf's closed position.
        if name != finish {
            m.params[2] = if name.starts_with("door_pos_") {
                1.
            } else {
                -1.
            };
        }
        if matches!(finish, "red" | "brightred" | "enamel" | "cyan" | "blue") {
            m.params[3] = 7.;
        } else if matches!(finish, "headlamp" | "cab_brow") {
            // In the lamp family Z counts LED columns on a fixed cab lens.
            // Zero selects the round headlamp. Neither rides a door leaf.
            m.params[2] = if finish == "cab_brow" { 29. } else { 0. };
            m.params[3] = 6.;
        } else if finish == "floor" {
            m.params[3] = 10.;
        } else if matches!(finish, "fabric" | "seat" | "priority") {
            m.params[3] = 11.;
        } else if matches!(finish, "ceiling" | "lining" | "shell" | "grip") {
            m.params[3] = 12.;
        } else if finish == "destination" {
            m.params[3] = 13.;
        } else if finish == "passenger_display" {
            m.params[3] = 15.;
        } else if finish == "door_notice" {
            m.params[3] = 16.;
        } else if finish == "cabin_safety" {
            m.params[3] = 20.;
        } else if finish == "cabin_priority" {
            m.params[3] = 21.;
        } else if finish == "cabin_poster" {
            m.params[3] = 22.;
        } else if m.params[1] > 0.25 {
            m.params[3] = 3.;
        }
    }
    Ok(body)
}

// The whole single-sided architectural shell starts as indexed faces.
// Sort the transparent shelter panels into the same thin glass pass as
// the fleet only once, when the model library is cooked.
fn canopy(mut body: CookedBody) -> CookedBody {
    let indices = std::mem::take(&mut body.opaque);
    for tri in indices.chunks_exact(3) {
        let material = (body.vertices[tri[0] as usize].tag & 0xffff) as usize;
        if body.materials[material].flags & crate::F_GLASS != 0 {
            body.glass.extend_from_slice(tri);
        } else {
            body.opaque.extend_from_slice(tri);
        }
    }
    body
}

fn cook(blobs: &BTreeMap<String, Vec<u8>>, cabin_channel: u32) -> Result<Library> {
    let mut lib = Library::default();
    // This prefix moves with the rail library, including on warm launches.
    passenger_map::bake(&mut lib.materials);
    for key in ["bart", "bart_coach", "muni", "caltrain", "caltrain_coach"] {
        let bytes = blobs
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("missing train {key}"))?;
        let body = car(bytes, cabin_channel)?;
        lib.append_static_body(&body, key, 0.);
    }
    for (prefix, bart, caltrain) in [
        ("bart", true, false),
        ("muni", false, false),
        ("caltrain", false, true),
    ] {
        for (part, body) in [
            ("track", geo::open_track(bart, caltrain)),
            ("bore", geo::tunnel(bart, caltrain)),
            ("platform", canopy(geo::surface(bart, true, caltrain))),
        ] {
            lib.append_static_body(&body, &format!("{prefix}-{part}"), 0.);
        }
        if !caltrain {
            for (part, body) in [
                ("hall", geo::station(bart, true)),
                (
                    "central",
                    geo::station_style(
                        if bart {
                            geo::Style::Civic
                        } else {
                            geo::Style::Central
                        },
                        true,
                    ),
                ),
                (
                    "vault",
                    geo::station_style(
                        if bart {
                            geo::Style::Mission
                        } else {
                            geo::Style::Chinatown
                        },
                        true,
                    ),
                ),
                ("end", geo::headwall(bart, true)),
                ("board", geo::name_board(bart, true)),
            ] {
                lib.append_static_body(&body, &format!("{prefix}-{part}"), 0.);
            }
        }
    }
    lib.append_static_body(
        &geo::station_style(geo::Style::GlenPark, true),
        "bart-glen",
        0.,
    );
    lib.append_static_body(&geo::surface_board(true), "stop", 0.);
    lib.append_static_body(&canopy(geo::entrance::canopy()), "entrance", 0.);
    lib.append_static_body(&geo::gantry::caltrain(), "gantry", 0.);
    use geo::central::{self, Station::*};
    for (place, name) in [
        (Chinatown, "rose-pak"),
        (UnionSquare, "union-square"),
        (Moscone, "moscone"),
    ] {
        lib.append_static_body(&central::hall(place), name, 0.);
    }
    lib.append_static_body(&central::end(), "central-end", 0.);
    use geo::mission::{
        self,
        Station::{Sixteenth, TwentyFourth},
    };
    for (place, name) in [(Sixteenth, "mission16"), (TwentyFourth, "mission24")] {
        lib.append_static_body(&mission::hall(place), name, 0.);
        for marker in 0..4 {
            lib.append_static_body(
                &mission::board(place, marker),
                &format!("{name}-{marker}"),
                0.,
            );
        }
    }
    lib.append_static_body(&mission::end(), "mission-end", 0.);
    for roof in ["flat", "vault"] {
        for j in -1..=1 {
            let body = canopy(central::board(roof == "vault", j));
            lib.append_static_body(&body, &format!("central-{roof}-{j}"), 0.);
        }
    }
    lib.append_static_body(&geo::tunnel_horizon(false), "metro-horizon", 0.);
    lib.append_static_body(&geo::tunnel_horizon(true), "caltrain-horizon", 0.);
    for (name, bart) in [("bart", true), ("muni", false)] {
        for (end, positive) in [("neg", false), ("pos", true)] {
            lib.append_static_body(
                &geo::hall_horizon(bart, positive),
                &format!("{name}-hall-horizon-{end}"),
                0.,
            );
        }
    }
    Ok(lib)
}

/// The shared A/B controller snapshots each requested file into its own
/// content-addressed directory. Always verify the resulting set together,
/// including when only one car changed or a decoded library was cached.
pub const PROVENANCE: &str = "public/assets/trains/trains.provenance.json";

pub fn is_fleet_file(path: &str) -> bool {
    path == PROVENANCE
        || path
            .strip_prefix("public/assets/trains/")
            .is_some_and(|file| !file.contains('/') && file.ends_with(".glb"))
}

type FleetFiles = BTreeMap<String, std::path::PathBuf>;

fn read_fleet(
    root: &Path,
    files: &FleetFiles,
) -> Result<(Vec<u8>, Manifest, BTreeMap<String, Vec<u8>>)> {
    let shipped = std::fs::read(root.join(PROVENANCE))?;
    let raw = if let Some(path) = files.get(PROVENANCE) {
        let bytes = std::fs::read(path)?;
        let catalogue: Manifest = serde_json::from_slice(&shipped)?;
        let updated: Manifest = serde_json::from_slice(&bytes)?;
        ensure!(
            updated.models.len() == catalogue.models.len()
                && updated
                    .models
                    .iter()
                    .all(|(name, a)| catalogue.models.get(name).is_some_and(|b| a.url == b.url)),
            "a live train swap must keep the installed model names and paths"
        );
        bytes
    } else {
        shipped
    };
    let manifest: Manifest = serde_json::from_slice(&raw)?;
    for key in files.keys() {
        ensure!(
            key == PROVENANCE
                || manifest
                    .models
                    .values()
                    .any(|asset| format!("public{}", asset.url) == *key),
            "{key} does not belong to the installed train fleet"
        );
    }
    let mut blobs = BTreeMap::new();
    for (name, asset) in &manifest.models {
        let bytes = if let Some(path) = files.get(&format!("public{}", asset.url)) {
            eo_assets::glb::read_verified(path, asset)?
        } else {
            crate::catalog::read_verified(root, asset)?
        };
        blobs.insert(name.clone(), bytes);
    }
    if !files.is_empty() {
        eprintln!(
            "rail: verified live fleet {}",
            manifest
                .models
                .iter()
                .map(|(n, a)| format!("{n}={}", a.sha256))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    Ok((raw, manifest, blobs))
}

/// Read and verify the shipped models even on a cache hit. Rebase the small
/// cached library on the host library's material, vertex and mesh ranges.
pub fn install(
    lib: &mut Library,
    root: &Path,
    cache: Option<&Path>,
    rebuild: bool,
) -> Result<[Models; 3]> {
    install_replacing(lib, root, cache, rebuild, &BTreeMap::new())
}

pub fn install_replacing(
    lib: &mut Library,
    root: &Path,
    cache: Option<&Path>,
    rebuild: bool,
    files: &BTreeMap<String, std::path::PathBuf>,
) -> Result<[Models; 3]> {
    let start = Instant::now();
    let (raw, manifest, blobs) = read_fleet(root, files)?;
    let mut hash = Sha256::new();
    hash.update(&raw);
    for source in [
        include_str!("rail.rs"),
        include_str!("rail_geometry.rs"),
        include_str!("rail_geometry/entrance.rs"),
        include_str!("rail_geometry/gantry.rs"),
        include_str!("rail_geometry/central.rs"),
        include_str!("rail_geometry/mission.rs"),
        include_str!("rail/passenger_map.rs"),
        include_str!("props.rs"),
        include_str!("library.rs"),
        include_str!("vehicles.rs"),
    ] {
        hash.update(source);
    }
    let path = cache.map(|p| {
        p.join("trains").join(format!(
            "{}.eoal",
            hash.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        ))
    });
    let cached = path
        .as_deref()
        .filter(|_| !rebuild)
        .and_then(|p| read_cache(p).ok());
    let warm = cached.is_some();
    let mut set = if let Some(data) = cached {
        data
    } else {
        let data = cook(&blobs, manifest.cabin_channel()?)?;
        if let Some(p) = &path {
            // Distinct process-local temp names when several launches share the cache.
            let tmp = p.with_extension(format!("{}.eoal", std::process::id()));
            if let Err(e) = write_cache(&tmp, &data).and_then(|_| Ok(std::fs::rename(&tmp, p)?)) {
                eprintln!("trains: cannot save {}: {e}", p.display());
            }
        }
        data
    };
    ensure!(
        lib.meshes.len() + set.meshes.len() <= MAX_MESHES,
        "rail meshes exceed agent budget ({} + {})",
        lib.meshes.len(),
        set.meshes.len()
    );
    ensure!(
        lib.materials.len() + set.materials.len() <= 65536,
        "rail material overflow"
    );
    let base = lib.models.len() as u32;
    let id = |name: &str| {
        base + set
            .meta
            .model_names
            .iter()
            .position(|n| n == name)
            .expect("cooked rail model") as u32
    };
    let models = ["bart", "muni", "caltrain"].map(|k| {
        let part = |s: &str| id(&format!("{k}-{s}"));
        let hall = |s: &str| {
            if k == "caltrain" {
                part("platform")
            } else {
                part(s)
            }
        };
        Models {
            cab: id(k),
            coach: if k == "muni" {
                id(k)
            } else {
                id(&format!("{k}_coach"))
            },
            track: part("track"),
            bore: part("bore"),
            horizon: id(if k == "caltrain" {
                "caltrain-horizon"
            } else {
                "metro-horizon"
            }),
            hall_horizon: (k != "caltrain")
                .then(|| [part("hall-horizon-neg"), part("hall-horizon-pos")]),
            hall: hall("hall"),
            central: hall("central"),
            vault: hall("vault"),
            glen: if k == "bart" {
                part("glen")
            } else {
                hall("hall")
            },
            wall: hall("end"),
            board: hall("board"),
            surface: part("platform"),
            stop: id("stop"),
            entrance: id("entrance"),
            gantry: id("gantry"),
            system_map: lib.materials.len() as u32,
            mission: Mission {
                active: false,
                outbound: false,
                halls: ["mission16", "mission24"].map(id),
                boards: ["mission16", "mission24"]
                    .map(|name| std::array::from_fn(|m| id(&format!("{name}-{m}")))),
                portal: id("mission-end"),
            },
            subway: CentralSubway {
                active: false,
                rose_pak: id("rose-pak"),
                union: id("union-square"),
                moscone: id("moscone"),
                portal: id("central-end"),
                boards: ["flat", "vault"]
                    .map(|roof| [-1, 0, 1].map(|j| id(&format!("central-{roof}-{j}")))),
            },
        }
    });
    for (i, model) in set.models.iter_mut().enumerate() {
        model.skeleton = RAIL;
        let id = base + i as u32;
        if models
            .iter()
            .any(|fleet| fleet.cab == id || fleet.coach == id)
        {
            model.pad[0] = CAR;
        }
        for i in &mut model.meshes {
            *i += lib.meshes.len() as u32;
        }
    }
    for mesh in &mut set.meshes {
        mesh.first_index += lib.indices.len() as u32;
        mesh.glass_first += lib.indices.len() as u32;
        mesh.base_vertex += lib.vertices.len() as i32;
    }
    for v in &mut set.vertices {
        v.tag += lib.materials.len() as u32;
    }
    lib.vertices.append(&mut set.vertices);
    if !lib.hero_extra.is_empty() {
        lib.hero_extra.resize(
            lib.vertices.len(),
            crate::HeroVertexExtra {
                tangent: [127, 0, 0, 127],
                attrs: [255, 128, 255, 0],
                hd_uv: [0; 2],
                morph_vertex: u32::MAX,
            },
        );
    }
    lib.indices.append(&mut set.indices);
    lib.models.append(&mut set.models);
    lib.materials.append(&mut set.materials);
    lib.meshes.append(&mut set.meshes);
    lib.meta.mesh_triangles.append(&mut set.meta.mesh_triangles);
    lib.meta.model_names.extend(
        set.meta
            .model_names
            .into_iter()
            .map(|s| format!("rail-{s}")),
    );
    eprintln!(
        "startup: trains {} {:.1} ms, {} meshes total",
        if warm { "warm" } else { "cold" },
        start.elapsed().as_secs_f64() * 1e3,
        lib.meshes.len()
    );
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_train_swap_rejects_another_coach_even_on_cache_hits() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let rel = "public/assets/trains/bart.glb";
        let mut files = BTreeMap::from([
            (PROVENANCE.to_owned(), root.join(PROVENANCE)),
            (rel.to_owned(), root.join(rel)),
        ]);
        let (_, _, blobs) = read_fleet(&root, &files).unwrap();
        assert_eq!(blobs.len(), 5);
        assert_eq!(blobs["bart"], std::fs::read(root.join(rel)).unwrap());
        files.insert(
            rel.to_owned(),
            root.join("public/assets/trains/bart_coach.glb"),
        );
        assert!(read_fleet(&root, &files).is_err());
        files.insert(rel.to_owned(), root.join(rel));
        files.insert("public/assets/trains/unlisted.glb".into(), root.join(rel));
        assert!(read_fleet(&root, &files).is_err());
    }

    fn train_manifest(root: &Path) -> Manifest {
        let raw = std::fs::read(root.join("public/assets/trains/trains.provenance.json")).unwrap();
        serde_json::from_slice(&raw).unwrap()
    }

    #[test]
    fn train_cabin_layout_must_match_the_verified_mesh() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut manifest = train_manifest(&root);
        let bytes = crate::catalog::read_verified(&root, &manifest.models["bart"]).unwrap();
        let channel = manifest.cabin_channel().unwrap();
        assert!(car(&bytes, 1 - channel).is_err());
        manifest.uv = Some("unknown".into());
        assert!(manifest.cabin_channel().is_err());
    }

    #[test]
    fn rail_shelter_windscreens_and_roof_use_only_the_glass_pass() {
        for side in [false, true] {
            let body = canopy(geo::surface(false, side, false));
            let glass = |i: &u32| {
                let m = body.materials[(body.vertices[*i as usize].tag & 0xffff) as usize];
                m.flags & crate::F_GLASS != 0 && m.base[3] > 0. && m.base[3] < 1.
            };
            assert_eq!(
                body.opaque.len() + body.glass.len(),
                body.triangles as usize * 3
            );
            assert!(body.glass.iter().all(glass));
            assert!(!body.opaque.iter().any(glass));
            let normals = body.glass.iter().map(|i| body.vertices[*i as usize].normal);
            assert!(normals.clone().any(|n| n[1] > 0));
            assert!(normals.clone().any(|n| n[0] != 0));
        }
    }

    #[test]
    fn rail_stations_choose_their_local_architecture_from_the_shared_library() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut l = Library::default();
        let [bart, muni, _] = install(&mut l, &root, None, false).unwrap();
        for (line, models, stop, part) in [
            ("BART", bart, "Montgomery Street", "bart-hall"),
            ("BART", bart, "24th Street Mission", "bart-vault"),
            ("BART", bart, "Glen Park", "bart-glen"),
            ("BART", bart, "Civic Center", "bart-central"),
            ("T", muni, "Chinatown-Rose Pak", "muni-vault"),
            ("T", muni, "Yerba Buena/Moscone", "muni-central"),
            ("J", muni, "Powell Street", "muni-hall"),
        ] {
            let id = models.station_hall(stop, line);
            assert_eq!(l.meta.model_names[id as usize], format!("rail-{part}"));
            assert_eq!(l.models[id as usize].skeleton, RAIL);
        }
        let local = muni.with_central_subway();
        let inbound = bart.with_mission(1);
        let outbound = bart.with_mission(0);
        for name in ["16th Street Mission", "24th Street Mission"] {
            let hall = outbound.station_hall(name, "BART");
            assert_eq!(inbound.station_hall(name, "BART"), hall);
            assert_ne!(bart.station_hall(name, "BART"), hall);
            assert_ne!(outbound.station_end(name), bart.wall);
            let base = inbound.station_board(name, 0);
            let parts = [1, 0, 2, -2].map(|j| outbound.station_board(name, j));
            assert_eq!(base, parts[0]);
            assert_eq!(
                parts
                    .into_iter()
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                4
            );
            for j in -3..=3 {
                assert_eq!(inbound.station_board(name, j), base);
            }
        }
        assert_eq!(outbound.station_end("Glen Park"), bart.wall);
        for (stop, name) in [
            ("Chinatown-Rose Pak", "rose-pak"),
            ("Union Square/Market Street", "union-square"),
            ("Yerba Buena/Moscone", "moscone"),
        ] {
            let id = local.station_hall(stop, "T");
            assert_eq!(l.meta.model_names[id as usize], format!("rail-{name}"));
            let [a, b, c] = [-1, 0, 1].map(|j| local.station_board(stop, j));
            assert!(a != b && a != c && b != c);
            assert_eq!(muni.station_board(stop, 0), muni.board);
            assert_ne!(muni.station_hall(stop, "T"), id);
        }
    }

    #[test]
    fn rail_displays_are_readable_from_the_aisle_and_warnings_travel_with_each_leaf() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let channel = train_manifest(&root).cabin_channel().unwrap();
        for name in ["bart", "bart_coach", "muni", "caltrain", "caltrain_coach"] {
            let file = root.join(format!("public/assets/trains/{name}.glb"));
            let body = car(&std::fs::read(file).unwrap(), channel).unwrap();
            let mut signs = [0usize; 3];
            for t in body.opaque.chunks_exact(3) {
                let p = [0, 1, 2].map(|j| &body.vertices[t[j] as usize]);
                let material = body.materials[(p[0].tag & 0xffff) as usize];
                let kind = material.params[3];
                if kind != 15. && kind != 16. {
                    continue;
                }
                let part = p[0].tag >> 16;
                assert!(p.iter().all(|v| v.tag == p[0].tag));
                if kind == 15. {
                    assert_eq!(part, 0);
                    signs[0] += 1;
                } else {
                    assert!(matches!(part, 15 | 16));
                    assert_eq!(material.params[2], if part == 15 { 1. } else { -1. });
                    signs[(part - 14) as usize] += 1;
                }
                let side = p[0].pos[0].signum();
                let [a, b, c] = p.map(|v| glam::Vec3::from(v.pos));
                assert!(
                    (b - a).cross(c - a).x * side < 0.,
                    "{name} facing out of car"
                );
                for j in 0..3 {
                    let (v, w) = (p[j], p[(j + 1) % 3]);
                    for (k, d) in [side * (w.pos[2] - v.pos[2]), v.pos[1] - w.pos[1]]
                        .into_iter()
                        .enumerate()
                    {
                        if d.abs() > 0.0001 {
                            let change = i32::from(w.uv[k]) - i32::from(v.uv[k]);
                            assert!(
                                d * change as f32 > 0. && change.abs() > 65000,
                                "{name} axis {k}"
                            );
                        }
                    }
                }
            }
            let leaves = if name.starts_with("caltrain") { 8 } else { 12 };
            assert_eq!(
                signs,
                [if name.starts_with("bart") { 4 } else { 0 }, leaves, leaves],
                "{name}"
            );
        }
    }

    #[test]
    fn rail_priority_safety_and_poster_charts_read_toward_the_aisle() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let channel = train_manifest(&root).cabin_channel().unwrap();
        for name in ["bart", "bart_coach"] {
            let file = root.join(format!("public/assets/trains/{name}.glb"));
            let body = car(&std::fs::read(file).unwrap(), channel).unwrap();
            let mut panels = [0usize; 3];
            for tri in body.opaque.chunks_exact(3) {
                let p = [0, 1, 2].map(|j| &body.vertices[tri[j] as usize]);
                let m = &body.materials[(p[0].tag & 0xffff) as usize];
                let family = m.params[3] as usize;
                if !(20..=22).contains(&family) {
                    continue;
                }
                let [a, b, c] = p.map(|v| glam::Vec3::from(v.pos));
                let n = (b - a).cross(c - a).normalize();
                let right = glam::Vec3::Y.cross(n);
                assert!(
                    n.dot(a * glam::Vec3::new(1., 0., 1.)) < 0.,
                    "{name} panel facing out of car"
                );
                let uv = p.map(|v| glam::Vec2::new(v.uv[0] as f32, v.uv[1] as f32) / 65535.);
                let d1 = uv[1] - uv[0];
                let d2 = uv[2] - uv[0];
                let det = d1.perp_dot(d2);
                assert!(det.abs() > 0.98, "{name} has a collapsed or cropped chart");
                let du = ((b - a) * d2.y - (c - a) * d1.y) / det;
                let dv = ((c - a) * d1.x - (b - a) * d2.x) / det;
                assert!(
                    du.normalize().dot(right) > 0.998 && dv.normalize().y < -0.998,
                    "mirrored {name} panel {family}: {du:?} {dv:?}"
                );
                panels[family - 20] += 1;
            }
            assert_eq!(
                panels,
                [16, 20, 12],
                "{name} paired triangles for 8 notices, 10 priority labels, 6 posters"
            );
        }
    }

    #[test]
    fn rail_cabin_visibility_survives_the_cook_and_headsigns_read_from_outside() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let channel = train_manifest(&root).cabin_channel().unwrap();
        for (name, count) in [
            ("bart", 7),
            ("bart_coach", 6),
            ("muni", 6),
            ("caltrain", 1),
            ("caltrain_coach", 0),
        ] {
            let file = root.join(format!("public/assets/trains/{name}.glb"));
            let body = car(&std::fs::read(file).unwrap(), channel).unwrap();
            let mut lo = [u16::MAX; 2];
            let mut hi = [0; 2];
            let mut boards = 0;
            let mut brow_faces = 0;
            for tri in body.opaque.chunks_exact(3) {
                let points = [0, 1, 2].map(|j| &body.vertices[tri[j] as usize]);
                let index = (points[0].tag & 0xffff) as usize;
                if body.materials[index].params[3] == 11. {
                    for p in points {
                        for i in 0..2 {
                            lo[i] = lo[i].min(p.uv[i]);
                            hi[i] = hi[i].max(p.uv[i]);
                        }
                    }
                }
                if body.material_names[index] == "cab_brow" {
                    assert_eq!(body.materials[index].params[2..], [29., 6.]);
                    for p in points {
                        assert!(p.pos[2] > 0.);
                        assert!(p.uv.iter().all(|&t| t == 0 || t == u16::MAX));
                    }
                    brow_faces += 1;
                }
                if body.material_names[index] != "destination" {
                    continue;
                }
                assert_eq!(body.materials[index].params[3], 13.);
                boards += 1;
                // A sloped windscreen also changes Z along its uprights.
                // Project every edge in the viewer's own horizontal axis.
                let [p, q, r] = points.map(|p| glam::Vec3::from(p.pos));
                let normal = (q - p).cross(r - p).normalize();
                let right = glam::Vec3::Y.cross(normal).normalize();
                assert!(normal.dot(p) > 0., "{name} inward destination face");
                for j in 0..3 {
                    let (a, b) = (points[j], points[(j + 1) % 3]);
                    let edge = glam::Vec3::from(b.pos) - glam::Vec3::from(a.pos);
                    let dir = |x: f32| ((x * 1000.).round() as i32).signum();
                    assert_eq!(
                        dir(edge.dot(right)),
                        (i32::from(b.uv[0]) - i32::from(a.uv[0])).signum(),
                        "{name} horizontal UV"
                    );
                    assert_eq!(
                        dir(edge.y),
                        (i32::from(a.uv[1]) - i32::from(b.uv[1])).signum(),
                        "{name} vertical UV"
                    );
                }
            }
            assert_eq!(brow_faces, if name == "bart" { 2 } else { 0 }, "{name}");
            assert_eq!(boards, count * 2, "{name} headsign faces");
            for k in 0..2 {
                assert!(hi[k] > lo[k] + 1000, "{name} missing light variation {k}");
            }
        }
    }

    #[test]
    fn rail_panes_have_separate_edge_coordinates_and_follow_their_leaves() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let channel = train_manifest(&root).cabin_channel().unwrap();
        for name in ["bart", "bart_coach", "muni", "caltrain", "caltrain_coach"] {
            let file = root.join(format!("public/assets/trains/{name}.glb"));
            let body = car(&std::fs::read(file).unwrap(), channel).unwrap();
            let mut coverage = [0.; 3];
            for tri in body.glass.chunks_exact(3) {
                let verts = [0, 1, 2].map(|j| &body.vertices[tri[j] as usize]);
                let material = body.materials[(verts[0].tag & 0xffff) as usize];
                assert_ne!(material.flags & crate::F_THIN_GLASS, 0);
                let leaf = match verts[0].tag >> 16 {
                    0 => 0,
                    15 => 1,
                    16 => 2,
                    _ => panic!("unexpected glass part in {name}"),
                };
                assert_eq!(material.params[2], [0., 1., -1.][leaf]);
                let [a, b, c] = verts.map(|v| v.uv.map(|u| f64::from(u) / 65535.));
                let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                coverage[leaf] += area.abs() * 0.5;
            }
            // The two sides each have several complete glazed openings.
            // A projection across a whole car or a collapsed axis fails here.
            assert!(coverage.iter().all(|&a| a > 2.), "{name}: {coverage:?}");
        }
    }

    #[test]
    fn rail_models_verify_and_rebase_with_sliding_doors_and_glass() {
        let root = eo_data::DataPaths::discover().unwrap().repo_root;
        let mut l = Library::default();
        l.append_static_body(&crate::vehicles::box_body([-1.; 3], [1.; 3]), "other", 0.);
        let models = install(&mut l, &root, None, false).unwrap();
        for m in models {
            for id in [m.cab, m.coach] {
                let model = &l.models[id as usize];
                assert_eq!(model.skeleton, RAIL);
                let mesh = l.meshes[model.meshes[0] as usize];
                assert!(mesh.glass_count > 0 && mesh.index_count > 0);
                let tags = l.indices
                    [mesh.first_index as usize..(mesh.first_index + mesh.index_count) as usize]
                    .iter()
                    .map(|i| l.vertices[mesh.base_vertex as usize + *i as usize].tag);
                for part in [15, 16] {
                    assert!(tags.clone().any(|tag| tag >> 16 == part));
                }
                assert!(
                    tags.clone()
                        .all(|tag| (tag & 0xffff) < l.materials.len() as u32)
                );
            }
        }
    }
}
