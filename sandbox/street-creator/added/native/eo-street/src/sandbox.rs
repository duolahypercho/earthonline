//! Load a local street patch, without starting eo-app or loading the city.
//! Input is one small gzip file containing SourceNetwork plus its elevation window.
mod carpets;
#[cfg(unix)]
mod road_cache;
mod halo;
pub use carpets::Ground;
mod horizon;
pub use horizon::{Horizon, Shell};
pub use eo_streetscape::{SurfaceKind, contract::pedestrian_display};
use anyhow::{Context, Result, ensure};
use eo_data::standards::Rulebook;
use crate::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use eo_streetscape::{
    StreetscapeBuildOptions, StreetscapeWorld, heights::SmoothStreetElevation,
    ingest::SourceNetwork,
};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, BufWriter, Read},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

/// The exporter leaves an ordinary GLB. Distribution can losslessly compress
/// this sidecar without changing what reaches the shared GLB cooker.
pub fn terrain_bytes(path: &Path) -> Result<Vec<u8>> {
    const MAX_BYTES: u64 = 64 * 1024 * 1024;
    let reader: Box<dyn Read> = match fs::File::open(path) {
        Ok(file) => Box::new(file),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let compressed = path.with_extension("glb.gz");
            let file = fs::File::open(&compressed)
                .with_context(|| format!("opening {}", compressed.display()))?;
            Box::new(GzDecoder::new(BufReader::new(file)))
        }
        Err(e) => return Err(e.into()),
    };
    let mut bytes = Vec::new();
    reader.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_BYTES, "terrain exceeds 64 MiB");
    Ok(bytes)
}

#[derive(Serialize, Deserialize)]
pub struct Patch {
    pub version: String,
    pub origin: [f64;3],
    /// Packed in native game coordinates. Eye plus unit forward direction.
    pub camera: Vec<[f32;6]>,
    /// Local ENU records for native prop and facade planners, in metres about origin.
    pub furniture: serde_json::Value,
    pub footprints: serde_json::Value,
    #[serde(default)]
    pub frontage: eo_streetscape::mesh::WalkExtension,
    source: SourceNetwork,
    elevation: SmoothStreetElevation,
    center: [f64; 2],
    radius: f64,
    #[serde(default)]
    context_radius_m: Option<f64>,
}

pub fn pack(dir: &Path) -> Result<PathBuf> {
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("metadata.json"))?)?;
    let origin: [f64; 3] = serde_json::from_value(meta["origin_game_xyz"].clone())?;
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("camera_path.json"))?)?;
    let frames=raw["frames"].as_array().context("missing camera frames")?;
    let mut camera=Vec::with_capacity(frames.len());
    for (k,f) in frames.iter().enumerate() {
        let eye:[f64;3]=serde_json::from_value(f["eye_xyz"].clone())?;
        let dir:[f64;3]=serde_json::from_value(f["look_dir"].clone())?;
        let foot:[f64;3]=serde_json::from_value(f["foot_xyz"].clone())?;
        ensure!((eye[2]-foot[2]-1.60).abs() < 0.001 && f["hit_ok"]==true,"ungrounded eye at {k}");
        camera.push([(origin[0]+eye[0]) as f32,(origin[1]+eye[2]) as f32,(origin[2]-eye[1]) as f32,
            dir[0] as f32,dir[2] as f32,-dir[1] as f32]);
    }
    let data = Patch {
        version:"eo-street-patch-1".into(),origin,camera,
        furniture:serde_json::from_slice(&fs::read(dir.join("props.json"))?)?,
        footprints:serde_json::from_slice(&fs::read(dir.join("buildings.json"))?)?,
        source: serde_json::from_slice(&fs::read(dir.join("source.json"))?)?,
        frontage: if dir.join("frontage.json").is_file(){
            serde_json::from_slice(&fs::read(dir.join("frontage.json"))?)?
        }else{Default::default()},
        elevation: serde_json::from_slice(&fs::read(dir.join("elevation.json"))?)?,
        center: [origin[0], origin[2]],
        radius: meta["radius_m"].as_f64().context("radius")?,
        context_radius_m: meta["context_radius_m"].as_f64(),
    };
    let file = dir.join("street.eo.json.gz");
    let mut w = GzEncoder::new(
        BufWriter::new(fs::File::create(&file)?),
        Compression::new(6),
    );
    serde_json::to_writer(&mut w, &data)?;
    std::io::Write::flush(&mut w.finish()?)?;
    Ok(file)
}

/// Run locally in a dedicated sandbox process. Streams tiles to the engine
/// one at a time and keeps the small source packet available to the caller.
pub fn run(args: Vec<PathBuf>, inspect: impl FnMut(&Path, &Patch, (i32,i32), &crate::TileMesh) -> Result<()>) -> Result<()> {
    load_with_options(args,false,None,None,inspect)
}

/// Extract the native surveyed-frontage plan for the offline scenery cook.
/// Use the same trimmed footprint set as the facade builder.
pub fn cook_fronts(args: Vec<PathBuf>, out:&Path)->Result<()>{
    let mut tiles:BTreeMap<PathBuf,Vec<[[f64;3];3]>>=BTreeMap::new();
    load_with_options(args,true,None,None, |path,patch,_key,mesh|{
        let tris=tiles.entry(path.into()).or_default();
        let [cx,cy,cz]=patch.origin;
        for (t,layer) in mesh.indices.chunks_exact(3).zip(&mesh.layers){
            if *layer!=crate::Layer::Sidewalk {continue;}
            let vs=[0,1,2].map(|i| {
                let [x,y,z]=mesh.positions[t[i] as usize];
                [x as f64-cx,cz-z as f64,y as f64-cy]
            });
            if vs.iter().any(|pt|pt[0].hypot(pt[1])<patch.radius+8.){tris.push(vs);}
        }
        Ok(())
    })?;
    fs::create_dir_all(out)?;
    for (path,triangles) in tiles{
        let folder=if path.is_dir(){path.as_path()}else{path.parent().unwrap()};
        let target=out.join(folder.file_name().context("missing site")?).with_extension("json");
        fs::write(&target,serde_json::to_vec(&triangles)?)?;
        println!("{} {} footway triangles",target.display(),triangles.len());
    }
    Ok(())
}

/// The sandbox uses concrete where pedestrian paths have no explicit
/// surface observation. The park palette alone cannot establish a dirt trail.
fn resolve_trail_materials(world: &mut StreetscapeWorld) {
    use eo_streetscape::{
        SurfaceKind,
        geom2d::{P2, bbox, point_in_polygon},
        paving_material::{PavingMaterial, ResolutionTier, pack_material_id, unpack_material_id},
    };
    let Some(plan) = &world.paving_plan else { return };
    let unpaved = |kind| matches!(kind, PavingMaterial::Compacted | PavingMaterial::Gravel);
    let pedestrian = |i: usize| {
        let c = &world.network.corridors[i];
        c.is_pedestrian_only() && !c.stairway && c.level_id == 0
    };
    let mut tagged = Vec::new();
    for c in &world.junctions.trimmed_corridors {
        let p = plan.corridors[c.corridor_idx];
        if pedestrian(c.corridor_idx) && p.sidewalk_tier == ResolutionTier::OsmTag && unpaved(p.sidewalk) {
            for ring in c.all_carriageway_polygons() {
                tagged.push((p.sidewalk, bbox(ring), ring.as_slice()));
            }
        }
    }
    for (j, p) in world.junctions.junctions.iter().zip(&plan.junctions) {
        if p.sidewalk_tier == ResolutionTier::OsmTag && unpaved(p.sidewalk)
            && !j.leg_mouths.is_empty() && j.leg_mouths.iter().all(|m| pedestrian(m.corridor_idx))
        {
            tagged.push((p.sidewalk, bbox(&j.polygon), j.polygon.as_slice()));
        }
    }
    for tile in world.meshes.tiles.values_mut() {
        let mut fallback = BTreeMap::new();
        for (tri, kind) in tile.indices.chunks_exact_mut(3).zip(&tile.surface_kinds) {
            if *kind != SurfaceKind::Sidewalk { continue; }
            let Some((material, _)) = unpack_material_id(tile.semantics[tri[0] as usize].material_id) else { continue };
            if !unpaved(material) { continue; }
            let center: P2 = [0, 2].map(|axis| {
                tri.iter().map(|&i| f64::from(tile.positions[i as usize][axis])).sum::<f64>() / 3.0
            });
            if tagged.iter().any(|(m, (lo, hi), ring)| *m == material
                && (0..2).all(|i| lo[i] <= center[i] && center[i] <= hi[i])
                && point_in_polygon(center, ring))
            {
                continue;
            }
            // Keep separate attributes at the edge of a tagged trail. The
            // existing welding keys include material as well as position.
            for index in tri {
                *index = *fallback.entry(*index).or_insert_with(|| {
                    let i = *index as usize;
                    let mut sem = tile.semantics[i];
                    let Some((_, curb)) = unpack_material_id(sem.material_id) else { return *index };
                    sem.material_id = pack_material_id(PavingMaterial::ConcreteBroom, curb);
                    if tagged.is_empty() {
                        tile.semantics[i] = sem;
                        return *index;
                    }
                    let new_index = tile.positions.len() as u32;
                    tile.positions.push(tile.positions[i]);
                    tile.normals.push(tile.normals[i]);
                    tile.colors.push(tile.colors[i]);
                    tile.semantics.push(sem);
                    new_index
                });
            }
        }
    }
}

/// Sidewalk grading may lift the whole tread above the survey. At the
/// nosing, the upper and lower corners have identical horizontal coordinates.
/// Recover the three distinct corner heights from the corresponding triangle.
fn restore_frontage_grade(
    src: &eo_streetscape::mesh::StreetscapeTileMesh,
    dst: &mut crate::TileMesh,
) {
    fn extension(s: eo_streetscape::VertexSemantics) -> bool {
        s.surface_kind == SurfaceKind::Sidewalk as u8
            && s.flags == eo_streetscape::sem_flags::NO_PARK_ZONE
            && s.wear_seed == 0
            && s.gutter_dist_m < 0.
    }

    // The adapter compacts vertices but preserves winding and the first
    // corner. A projected riser may be edge-on, so keep the ordered triple.
    let projected = |positions: &[[f32; 3]], face: [usize; 3]| {
        face.map(|i| {
            let [x, _, z] = positions[i];
            [x.to_bits(), z.to_bits()]
        })
    };
    let face = |tri: &[u32]| [tri[0] as usize, tri[1] as usize, tri[2] as usize];
    let mut original = std::collections::HashMap::new();
    for tri in src.indices.chunks_exact(3).map(face) {
        if extension(src.semantics[tri[0]]) {
            original.insert(projected(&src.positions, tri), tri);
        }
    }
    if original.is_empty() {
        return;
    }
    for tri in dst.indices.chunks_exact(3).map(face) {
        if extension(dst.semantics[tri[0]])
            && let Some(corners) = original.get(&projected(&dst.positions, tri))
        {
            for (i, &j) in tri.into_iter().zip(corners) {
                dst.positions[i][1] = src.positions[j][1];
                dst.normals[i] = src.normals[j];
            }
        }
    }
}

/// Include the matching terrain_skirt.glb as an optional sidecar. The caller
/// supplies its engine GLB cooker to keep the street crate independent of assets.
pub fn run_with_ground(
    args: Vec<PathBuf>,
    cook: fn(&Path) -> Result<Ground>,
    inspect: impl FnMut(&Path, &Patch, (i32,i32), &crate::TileMesh) -> Result<()>,
) -> Result<()> {
    load_with_options(args, false, Some(cook), None, inspect)
}

/// Opt-in cache for sandbox preview only. Cold and uncached paths share the
/// same cooker. Never write caches into the source packet or its export.
pub fn run_playback_cached(
    path: PathBuf,
    output: &Path,
    cook: fn(&Path) -> Result<Ground>,
    inspect: impl FnMut(&Path, &Patch, (i32,i32), &crate::TileMesh) -> Result<()>,
) -> Result<()> {
    load_with_options(vec![path], false, Some(cook), Some(output), inspect)
}

fn load_with_options(args: Vec<PathBuf>, survey:bool, cook:Option<fn(&Path) -> Result<Ground>>, cache_dir: Option<&Path>, mut inspect: impl FnMut(&Path, &Patch, (i32,i32), &crate::TileMesh) -> Result<()>) -> Result<()> {
    ensure!(
        !args.is_empty(),
        "Pass a street.eo.json.gz file or an export directory"
    );
    crate::options::set_streetscape(true);
    for arg in args {
        let file = if arg.is_dir() {
            pack(&arg)?
        } else {
            arg.clone()
        };
        let start = Instant::now();
        let timing = std::env::var_os("EO_STREET_PROFILE").is_some();
        let mut stamp = start;
        let mut phase = |label: &str| {
            if timing {
                let now = Instant::now();
                println!("native road {label}: {:.2} ms", (now - stamp).as_secs_f64() * 1000.);
                stamp = now;
            }
        };
        let patch: Patch =
            serde_json::from_reader(BufReader::new(GzDecoder::new(fs::File::open(&file)?)))?;
        ensure!(patch.version == "eo-street-patch-1" && patch.radius.is_finite() && patch.radius > 0., "invalid patch");
        ensure!(patch.camera.len()==1800 && patch.camera.iter().all(|p|p.iter().all(|v|v.is_finite()) &&
            (p[3]*p[3]+p[4]*p[4]+p[5]*p[5]-1.).abs()<0.001), "invalid camera");
        let props = patch.furniture["props"].as_array().context("missing furniture")?;
        let supports = props.iter().filter(|p|p.get("plates").is_some()).count();
        let plates:usize = props.iter().filter_map(|p|p["plates"].as_array()).map(Vec::len).sum();
        let buildings = patch.footprints["buildings"].as_array().context("missing footprint data")?;
        let src = &patch.source;
        let rb = Rulebook::bundled(&src.rulebook_id)?;
        let ms_io = start.elapsed().as_secs_f64() * 1000.;
        phase("packet");
        // The sandbox cache is specific to the ground-enabled playback path.
        // It never replaces package, camera, elevation or terrain validation.
        let mut cached = None;
        let mut prepared = None;
        if let Some(output) = cache_dir.filter(|_| !arg.is_dir()) {
            let sidecar = file.parent().context("patch folder")?.join("terrain_skirt.glb");
            let terrain = cook.context("missing terrain loader")?(&sidecar)?;
            match road_cache::Cache::open(output, &file, &terrain) {
                Ok(entry) => {
                    let opened = Instant::now();
                    match entry.load() {
                        Ok(meshes) => {
                            let mut paving = carpets::Paving::default();
                            let mut tris = 0;
                            for (key, mesh) in &meshes {
                                paving.record(mesh);
                                inspect(&arg, &patch, *key, mesh)?;
                                tris += mesh.indices.len()/3;
                            }
                            phase("cache replay");
                            for (key, mesh) in paving.fit(patch.origin, terrain)? {
                                if !mesh.indices.is_empty() {
                                    inspect(&arg, &patch, key, &mesh)?;
                                }
                            }
                            phase("terrain fit");
                            println!("native road cache hit: {} tiles {} tris {:.1} ms (total {:.1} ms)",
                                meshes.len(), tris, opened.elapsed().as_secs_f64()*1000.,
                                start.elapsed().as_secs_f64()*1000.);
                            continue;
                        }
                        Err(err) => {
                            if timing { println!("native road cache miss: {err}"); }
                            cached = Some((entry, Vec::new()));
                        }
                    }
                }
                Err(err) => {
                    if timing { println!("native road cache unavailable: {err}"); }
                }
            }
            prepared = Some(terrain);
            phase("cache and terrain source");
        }

        let mut sw = StreetscapeWorld::build_with_build_options(
            src,
            &rb,
            &patch.elevation,
            StreetscapeBuildOptions {
                real_paving: true,
                auto_merge_gaps: true,
                procedural_signs: true,
                ..Default::default()
            },
        )?;
        phase("solve");
        if !survey {
            resolve_trail_materials(&mut sw);
            sw.meshes.fit_retained_banks(&patch.frontage.retained,patch.origin);
            sw.meshes.append_walk_extension(&patch.frontage,patch.origin,&rb.stair_standards()?)?;
            if let Some(values) = patch.footprints.get("building_passages") {
                let passages: Vec<eo_streetscape::mesh::passage::BuildingPassage> =
                    serde_json::from_value(values.clone()).context("invalid building passage geometry")?;
                sw.meshes.append_building_passages(&passages, patch.origin);
            }
        }
        phase("frontage");
        let sw=Arc::new(sw);
        let result = eo_streetscape::validate::validate_world(&sw);
        ensure!(
            result.is_zero_error(),
            "{} validation errors in {}: {:?}",
            result.total_errors(),
            arg.display(),
            result.defects
        );
        phase("validation");
        let mut options = StreetOptions::load()?;
        options.streetscape = true;
        options.real_paving = true;
        let mut lots=Vec::new();
        for b in buildings{
            let ring:Vec<[f64;2]>=serde_json::from_value(b["footprint_xy"].clone())?;
            lots.push(ring.into_iter().map(|[x,y]|[patch.origin[0]+x,patch.origin[2]-y]).collect());
        }
        options.surveyed_frontages=survey;
        options.sidewalk_blend=survey;
        let terrain = Terrain {
            grid: Arc::new(patch.elevation.patch_grid()),
            carpet_lift: options.open_ground_lift,
        };
        let world = StreetWorld::build(
            options,
            StreetCity::default(),
            terrain,
            BuildingIndex::new(lots),
        );
        phase("street world");
        let mut tiles = 0;
        let mut tris = 0;
        let mut vertex_count = 0;
        let mut types = BTreeMap::new();
        let mut keys: Vec<_> = sw.meshes.tiles.keys().copied().collect();
        keys.sort();
        let ground = if prepared.is_some() {prepared} else {cook.map(|cook| {
            let sidecar = file.parent().context("patch folder")?.join("terrain_skirt.glb");
            cook(&sidecar).with_context(|| format!("loading {}", sidecar.display()))
        }).transpose()?};
        let context = ground.as_ref().map(|ground| {
            patch.context_radius_m.unwrap_or_else(|| halo::radius(ground)).max(patch.radius)
        });
        let radius = context.unwrap_or(patch.radius);
        ensure!(radius.is_finite() && radius <= 2048., "invalid patch context radius");
        phase("ground source");
        let mut paving = ground.as_ref().map(|_| carpets::Paving::default());
        let frontage = (!survey && !patch.frontage.triangles.is_empty())
            .then(|| patch.frontage.clearance());
        // A mapped doorway may sit just outside the radial selection on
        // a tile whose other edge is also outside the radius.
        let doors: std::collections::BTreeSet<_> = patch.frontage.entrances.values()
            .flatten()
            .filter(|door| !survey && door.kind != "garage")
            .flat_map(|door| &door.axis)
            .map(|[x, y]| crate::tile_key(patch.origin[0] + x, patch.origin[2] - y))
            .collect();
        // Keep the original foreground traversal order. The normal native
        // conversion also reads neighbouring surfaces to resolve shared edges.
        let reaches = |key: &(i32, i32), radius: f64| {
            sw.meshes.tiles[key].positions.iter().any(|p| {
                let dx = f64::from(p[0]) - patch.center[0];
                let dz = f64::from(p[2]) - patch.center[1];
                dx * dx + dz * dz <= radius * radius
            })
        };
        let near = |key: &(i32, i32)| doors.contains(key) || reaches(key, patch.radius);
        keys.sort_by_key(|key| (!near(key), *key));
        let mut convert = std::time::Duration::ZERO;
        let mut trim = std::time::Duration::ZERO;
        let mut host = std::time::Duration::ZERO;
        phase("tile selection");
        for key in keys {
            let original = &sw.meshes.tiles[&key];
            let foreground = near(&key);
            if original.indices.is_empty() || (!foreground && !reaches(&key, radius)) {
                continue;
            }
            let tick = Instant::now();
            let mut m = world
                .sandbox_tile(sw.clone(), key)
                .context("native tile missing")?;
            convert += tick.elapsed();
            let tick = Instant::now();
            if let Some(clearance) = &frontage {
                // The shared city converter lifts paving over its coarse DEM
                // carpet. The sandbox has an exact surveyed grade and a
                // separate terrain fit. Restore the authored walk before that
                // fit, only for matching, unseeded frontage vertices.
                let authored = original.semantics.iter()
                    .filter(|s| s.surface_kind == SurfaceKind::Sidewalk as u8
                        && s.flags == eo_streetscape::sem_flags::NO_PARK_ZONE)
                    .map(|s| s.wear_seed)
                    .collect::<std::collections::HashSet<_>>();
                restore_frontage_grade(original, &mut m);
                // Native skirts are generated after append_walk_extension.
                // Apply the same surveyed clearance to their retaining faces
                // and matching coping, before the draw and collision paths split.
                let mut kept = 0;
                for face in 0..m.layers.len() {
                    let first = face * 3;
                    let sem = m.semantics[m.indices[first] as usize];
                    let skirt = sem.flags == 0 && sem.lane_id == 0
                        && (sem.surface_kind == SurfaceKind::RetainingWall as u8
                            || (sem.surface_kind == SurfaceKind::CurbTop as u8
                                && sem.gutter_dist_m < 0.));
                    // A legacy hillside fill can otherwise sit *above*
                    // the mapped sidewalk. Its positive kerb distance and
                    // seed identify generated apron faces, never source walks.
                    let fill = sem.surface_kind == SurfaceKind::Sidewalk as u8
                        && sem.flags == eo_streetscape::sem_flags::NO_PARK_ZONE
                        && sem.gutter_dist_m >= 2.4 && !authored.contains(&sem.wear_seed);
                    if (skirt || fill) && clearance.cuts(
                        [0, 1, 2].map(|i| m.positions[m.indices[first + i] as usize]),
                        patch.origin,
                    ) {
                        continue;
                    }
                    m.indices.copy_within(first..first + 3, kept * 3);
                    m.layers[kept] = m.layers[face];
                    if face < m.edge_paving.len() {
                        m.edge_paving[kept] = m.edge_paving[face];
                    }
                    kept += 1;
                }
                m.indices.truncate(kept * 3);
                m.layers.truncate(kept);
                m.edge_paving.truncate(kept);
            }
            trim += tick.elapsed();
            if let Some(r) = context {
                halo::clip(&mut m, patch.center, r, (!foreground).then_some(patch.radius));
                if m.indices.is_empty() { continue; }
            }
            let n = m.positions.len();
            ensure!(
                n > 0
                    && !m.indices.is_empty()
                    && m.indices.len() % 3 == 0
                    && m.layers.len() * 3 == m.indices.len(),
                "empty or invalid native geometry at {key:?}"
            );
            ensure!(
                m.indices.iter().all(|&ix| (ix as usize) < n),
                "index at {key:?}"
            );
            ensure!(
                m.normals.len() == n
                    && m.colors.len() == n
                    && m.kerb.len() == n
                    && m.semantics.len() == n,
                "inconsistent vertex streams at {key:?}"
            );
            ensure!(
                m.positions
                    .iter()
                    .chain(&m.normals)
                    .flatten()
                    .chain(&m.kerb)
                    .all(|v| v.is_finite()),
                "invalid vertex at {key:?}"
            );
            for v in &m.semantics {
                ensure!(v.uv.iter().all(|c| c.is_finite()), "invalid UV at {key:?}");
                *types.entry(v.surface_kind).or_insert(0usize) += 1;
            }
            if let Some((_, bytes)) = &mut cached {
                if let Err(err) = road_cache::append(bytes,key,&m) {
                    if timing { println!("native road cache skipped: {err}"); }
                    cached = None;
                }
            }
            if let Some(paving) = &mut paving {
                paving.record(&m);
            }
            let tick = Instant::now();
            inspect(&arg, &patch, key, &m)?;
            host += tick.elapsed();
            tiles += 1;
            tris += m.indices.len() / 3;
            vertex_count += n;
        }
        ensure!(
            tiles > 0 && types.len() > 1,
            "no native street surfaces in {}",
            arg.display()
        );
        if timing {
            println!("native road convert: {:.2} ms trim: {:.2} ms host: {:.2} ms",
                     convert.as_secs_f64()*1000., trim.as_secs_f64()*1000., host.as_secs_f64()*1000.);
        }
        phase("road tiles");
        if let (Some(ground), Some(paving)) = (ground, paving) {
            for (key, mesh) in paving.fit(patch.origin, ground)? {
                if !mesh.indices.is_empty() {
                    inspect(&arg, &patch, key, &mesh)?;
                }
            }
        }
        phase("terrain fit");
        if let Some((entry, raw)) = cached {
            if let Err(err) = entry.store(&raw) {
                if timing { println!("native road cache unavailable: {err}"); }
            }
            phase("cache store");
        }
        let stats = json!({"adapter":"eo_street::StreetWorld::tile_mesh","tiles":tiles,"triangles":tris,"vertices":vertex_count,
            "surface_vertices":types,"source_ways":src.ways.len(),"source_rails":src.rail_tracks.len(),
            "inferred_sign_specs":sw.contract.signs.len(),"supports":supports,"plates":plates,"city_props":props.len(),"footprints":buildings.len(),"camera_frames":patch.camera.len(),"validation_errors":result.total_errors(),"input_bytes":fs::metadata(&file)?.len(),
            "read_ms":ms_io,"total_ms":start.elapsed().as_secs_f64()*1000.0});
        println!(
            "{}  {} tiles  {} tris  {} KiB  {:.1} ms",
            arg.display(),
            tiles,
            tris,
            fs::metadata(&file)?.len() / 1024,
            start.elapsed().as_secs_f64() * 1000.
        );
        if arg.is_dir() {
            fs::write(arg.join("native.json"), serde_json::to_vec_pretty(&stats)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod terrain_sidecars {
    use super::*;
    use std::io::Write;
    #[test]
    fn a_step_preserves_both_elevations_at_the_same_nosing() {
        use eo_streetscape::{VertexSemantics, mesh::StreetscapeTileMesh};
        let sidewalk = VertexSemantics {
            surface_kind: SurfaceKind::Sidewalk as u8,
            flags: eo_streetscape::sem_flags::NO_PARK_ZONE,
            gutter_dist_m: -1.,
            wear_seed: 0,
            ..Default::default()
        };
        let src = StreetscapeTileMesh {
            positions: vec![
                [0., 0., 0.], [0., 0., 1.], [1., 0., 0.],
                [0., 0.15, 1.], [0., 0.15, 2.], [1., 0.15, 1.],
                [0., 0., 1.], [0., 0.15, 1.], [1., 0.15, 1.],
            ],
            normals: [[0., 1., 0.]; 6].into_iter().chain([[0., 0., -1.]; 3]).collect(),
            indices: (0..9).collect(),
            semantics: vec![sidewalk; 9],
            ..Default::default()
        };
        // The native adapter compacted and reordered the two treads
        // and lifted the whole entrance to the level of the coarse DEM.
        let order = [3, 4, 5, 0, 1, 2, 6, 7, 8];
        let mut dst = crate::TileMesh {
            positions: order.map(|i| {
                let [x, _, z] = src.positions[i];
                [x, 0.3, z]
            }).to_vec(),
            normals: vec![[1., 0., 0.]; 9],
            indices: (0..9).collect(),
            semantics: src.semantics.clone(),
            ..Default::default()
        };
        restore_frontage_grade(&src, &mut dst);
        for (i, j) in order.into_iter().enumerate() {
            assert_eq!(dst.positions[i], src.positions[j]);
            assert_eq!(dst.normals[i], src.normals[j]);
        }
        dst.semantics[0].wear_seed = 9;
        dst.positions[0][1] = 0.4;
        restore_frontage_grade(&src, &mut dst);
        assert_eq!(dst.positions[0][1], 0.4, "retain generated paving");
    }

    #[test]
    fn plain_and_compressed_ground_agree_and_truncation_is_an_error() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("eo-sandbox-ground-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("terrain_skirt.glb");
        let packed = path.with_extension("glb.gz");
        let bytes = b"glTF sandbox terrain payload";
        let mut writer = GzEncoder::new(Vec::new(), Compression::fast());
        writer.write_all(bytes)?;
        let encoded = writer.finish()?;
        fs::write(&packed, &encoded)?;
        assert_eq!(terrain_bytes(&path)?, bytes);
        fs::write(&packed, &encoded[..encoded.len()-3])?;
        assert!(terrain_bytes(&path).is_err());
        fs::write(&path, bytes)?;
        assert_eq!(terrain_bytes(&path)?, bytes);
        fs::remove_file(packed)?;
        fs::remove_file(path)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
