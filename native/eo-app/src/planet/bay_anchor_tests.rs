//! Opt-in CPU check of the two licensed, ungraded Bay v16 packages.
//! A positive grade probe is local to one terrain stack. Never union intervals.
//! CPU kit source, unregistered preview, and collision. No GPU, graded wall
//! recipe or independent survey of true ground heights is exercised here.
use super::*;
use eo_assets::{glb::sha256_hex, region::OsmProfile};
use eo_player::world::layer;
use std::{collections::BTreeMap, fs, path::Path};

#[test]
fn planet_bay_anchor_south_sf() -> Result<()> {
    exercise(
        "south-sf-grand", "EO_PLANET_BAY_SOUTH_RECEIPT",
        "a0723bda870d8b4ea292ab9dfadb138b73cde53da23d189fda2ae0365fb337f3",
        87,
        &[366411792],
    )
}

#[test]
fn planet_bay_anchor_san_bruno() -> Result<()> {
    exercise(
        "san-bruno-downtown", "EO_PLANET_BAY_BRUNO_RECEIPT",
        "eb761e08f320b02ee52accfc32d5218fded34135fa11120cc98d3cd8b64e448f",
        90,
        &[43676145, 1257062590, 1330449916],
    )
}

// Mirror the read branch of load_or_bake. Never cook a missing DEM or replace
// a bad cache during a test. Read exactly the key for this repository.
fn far_source(paths: &DataPaths) -> Result<Option<Arc<eo_farshore::FarTerrain>>> {
    let sf = paths.repo_root.join("public/data/sf");
    let grid = sha256_hex(&fs::read(sf.join("sf-elevation.bin.gz"))?);
    let cover = match fs::read(sf.join("sf-land-cover.bin.gz")) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };
    let key = eo_farshore::cache_key(&grid, &cover);
    let cache = std::env::var_os("EO_PLANET_BAY_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(eo_assets::default_cache_dir);
    let file = cache.join("farshore").join(format!("{key}.eofs"));
    if !file.try_exists()? {
        return Ok(None);
    }
    let bytes = fs::read(file)?;
    eprintln!("Bay DEM key={key} sha256={}", sha256_hex(&bytes));
    let raster = eo_farshore::decode(&bytes)?;
    let tiles: Vec<_> = eo_farshore::DemManifest::get().tiles.iter()
        .map(|t| format!("{} sha256 {}", t.id, t.sha256)).collect();
    ensure!(raster.header.city_grid == format!("{} sha256 {grid}", eo_data::SF_ELEVATION_GRID_VERSION),
        "stale SF elevation source");
    ensure!(!tiles.is_empty() && raster.header.tiles == tiles, "stale DEM tile sources");
    Ok(Some(Arc::new(raster)))
}

#[derive(Debug, PartialEq)]
struct Anchor {
    model: Revision,
    producer: Revision,
    fitted: Revision,
    tile: Revision,
    coarse_edges: [bool; 4],
    y_mm: f64,
    height: f64,
    source: f64,
    bounds: [i32; 2],
}

type Survey = BTreeMap<u64, Anchor>;

fn exercise(stem: &str, receipt_env: &str, pin: &str, count: usize, parking: &[u64]) -> Result<()> {
    let receipt = std::env::var_os(receipt_env).map(PathBuf::from);
    let require = std::env::var_os("EO_PLANET_BAY_REQUIRE_FAR");
    ensure!(receipt.is_none() || require.is_some(), "arrival comparison requires EO_PLANET_BAY_REQUIRE_FAR=1");
    if let Some(value) = &require {
        ensure!(value == "1", "EO_PLANET_BAY_REQUIRE_FAR must be 1 or unset");
    }
    let Some(dir) = std::env::var_os("EO_PLANET_BAY_ANCHORS") else {
        ensure!(require.is_none(), "EO_PLANET_BAY_ANCHORS required");
        eprintln!("SKIP optional Bay anchor fixtures absent");
        return Ok(());
    };
    let file = PathBuf::from(dir).join(format!("{stem}.region"));
    let paths = DataPaths::discover()?;
    let bytes = fs::read(&file)?;
    ensure!(sha256_hex(&bytes) == pin, "expected v16 {stem}");
    let package = Package::open(&paths.repo_root, &file)?;
    let meta = package.osm.as_ref().context("missing survey")?;
    ensure!(matches!(meta.profile, OsmProfile::BayArea) && meta.neighborhood && meta.footways
        && meta.graded_roofs.is_none() && meta.furniture_sha256.is_some());
    ensure!(package.site_index().count() == count);
    let mut opts = tests::region_options(&file, false, &format!("{},{},100", meta.lat, meta.lon))?;
    opts.surface_detail = true;
    opts.footways = true;
    opts.cover = true;
    opts.parking = true;
    opts.furniture = true;
    let survey = meta.frame()?;
    let reference = osm::Catalog::open(&file, meta)?.grade_ranges(survey)?;
    ensure!(reference.len() == count);
    let visit = |bay: Option<Arc<eo_farshore::FarTerrain>>| -> Result<(Survey, GeoPos, f64)> {
        let mounted = bay.is_some();
        let terrain = Arc::new(eo_farshore::planet::terrain(&paths, bay)?);
        // Travel can target the closest site instead of the survey origin.
        let arrivals = route::Route::open(&opts, paths.repo_root.clone(), &terrain)?.arrivals();
        let &[(here, revision)] = arrivals.as_slice() else { anyhow::bail!("expected one Bay stop") };
        ensure!(revision == package.revision);
        let mut cook = Cook::new(&opts, Some(terrain.clone()))?;
        let sample_here = |c: &mut Cook| sample(c, here, &package, survey, count, parking, &terrain);
        let (first, support, corrected) = sample_here(&mut cook)?;
        let span = spread(first.values().map(|a| a.height));
        let raw_span = spread(first.values().map(|a| a.source));
        eprintln!("{stem} far={mounted} arrival={here:?} support_m={support:.6} \
            site_height_span_m={span:.6} continuous_source_span_m={raw_span:.6}");
        if mounted {
            // One stored DEM height quantum. Survey-frame Y alone would
            // include Earth curvature even on a constant-height surface.
            ensure!(corrected > 0, "{stem}: no measured correction at a wall foot");
            ensure!(span > 0.1 && raw_span > 0.1, "{stem}: flat Bay support or source");
            let low = first.values().min_by(|a, b| a.source.total_cmp(&b.source)).unwrap();
            let high = first.values().max_by(|a, b| a.source.total_cmp(&b.source)).unwrap();
            ensure!(low.height < high.height, "{stem}: inverted terrain relief");
        }
        grade_guard(&paths, &file, &bytes, &cook, &first, &reference)?;
        let old: Vec<_> = cook.models.iter().map(|e| {
            // sample required a real producer collision on every placement.
            (Arc::downgrade(&e.model), Arc::downgrade(e.collision.as_ref().unwrap()))
        }).collect();
        let away = cook.build(GeoPos::new(0., 0., 895.).unwrap(), None)?;
        ensure!(away.scene.objects.is_empty() && away.scene.surveyed_asphalt_parking().is_empty());
        ensure!(cook.models.is_empty());
        for (model, collision) in old {
            ensure!(model.upgrade().is_none() && collision.upgrade().is_none(),
                "{stem}: model or collision survived departure");
        }
        drop(away);
        let (again, returned, corrected_again) = sample_here(&mut cook)?;
        ensure!(support == returned && corrected == corrected_again, "{stem}: arrival ground drift");
        ensure!(first == again, "{stem}: anchor, stitch, fitted mesh or collision drift after eviction");
        Ok((first, here, support))
    };
    let (off, old_stop, old_support) = visit(None)?;
    for (&key, a) in &off {
        let [lo, hi] = *reference.get(&key).context("missing writer anchor")?;
        ensure!(f64::from(lo) <= a.y_mm && a.y_mm <= f64::from(hi), "writer drift for {key}");
    }
    let Some(far) = far_source(&paths)? else {
        ensure!(require.is_none(), "{stem}: matching FarTerrain cache required");
        eprintln!("{stem} fallback-only {count} anchors. SKIP FarTerrain comparison, no matching cache");
        return Ok(());
    };
    let (on, stop, support) = visit(Some(far))?;
    ensure!((stop.lat(), stop.lon()) == (old_stop.lat(), old_stop.lon()));
    if let Some(path) = receipt {
        compare_landing(&path, pin, stop, support, old_stop, old_support)?;
    }
    let (mut outside, mut max_mm, mut worst) = (0, 0_f64, 0);
    let (mut displaced, mut restitched) = (0, 0);
    for (&key, a) in &on {
        let b = off.get(&key).context("terrain changed way identity")?;
        ensure!((a.model, a.producer) == (b.model, b.producer), "source changed for {key}");
        ensure!(a.tile != b.tile, "Bay terrain did not participate at {key}");
        let delta = (a.y_mm - b.y_mm).abs();
        // A different revision alone does not demonstrate a sampled change.
        if a.coarse_edges != b.coarse_edges {
            restitched += 1;
        } else if delta > 1. {
            displaced += 1;
        }
        if delta > max_mm {
            (max_mm, worst) = (delta, key);
        }
        let [lo, hi] = reference[&key];
        if a.y_mm < f64::from(lo) || a.y_mm > f64::from(hi) {
            outside += 1;
        }
    }
    eprintln!("{stem} checked={count} restitched={restitched} same_stitch_gt_1mm={displaced} \
        writer_bounds_misses={outside} max_vertical_delta_mm={max_mm:.3} worst_way={worst}");
    ensure!(displaced > 0, "{stem}: no anchor moved over 1 mm with matched stitching");
    let relief = spread(on.iter().filter_map(|(key, a)| {
        let b = &off[key];
        (a.coarse_edges == b.coarse_edges).then_some(a.height - b.height)
    }));
    ensure!(relief > 0.001, "{stem}: only a uniform vertical offset at matched stitches");
    Ok(())
}

fn spread(values: impl Iterator<Item = f64>) -> f64 {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    });
    hi - lo
}

// Optional archived first landing, before the player walks away. This is
// numeric agreement with one terrain stack, not cache or binary identity.
fn compare_landing(
    path: &Path, pin: &str, stop: GeoPos, support: f64, old_stop: GeoPos, old_support: f64,
) -> Result<()> {
    let meta = fs::metadata(path)?;
    ensure!(meta.is_file() && meta.len() <= 4 * 1024 * 1024, "invalid landing receipt");
    let data = fs::read(path)?;
    let row: serde_json::Value = serde_json::from_slice(&data)?;
    let p = &row["planet"];
    ensure!(row["revision"].as_str().is_some_and(|r| !r.is_empty())
        && row["revision"] == row["presented_revision"]
        && row["presented_frame"].as_u64().is_some_and(|f| f > 0)
        && p["package_revision"] == pin && p["view"] == "walking" && p["collision"] == true
        && p["contact"]["grounded"] == true && p["contact"]["terrain"]["kind"] == "street"
        && p["contact"]["terrain"]["gap_m"].as_f64().is_some_and(|d| d.abs() < 0.002),
        "expected a presented terrain landing for {pin}");
    let llh = |field: &str| -> Result<GeoPos> {
        let [lat, lon, h]: [f64; 3] = serde_json::from_value(p[field].clone())?;
        GeoPos::new(lat, lon, h).context("invalid LLH")
    };
    let arrival = llh("arrival_llh")?;
    let feet = llh("feet_llh")?;
    let landing = GeoPos::new(stop.lat(), stop.lon(), support).context("bad terrain")?;
    let err = arrival.ecef().distance(stop.ecef());
    let gap = feet.ecef().distance(landing.ecef());
    let other = (old_stop.height() - arrival.height()).abs();
    let other_gap = (old_support - feet.height()).abs();
    eprintln!("Bay receipt={} frame={} mounted_error_m=[{err:.6},{gap:.6}] \
        fallback_altitude_error_m=[{other:.6},{other_gap:.6}]", sha256_hex(&data), row["presented_frame"]);
    ensure!(err < 0.002 && gap < 0.002, "arrival or initial terrain support differs");
    ensure!(other > 0.002 && other_gap > 0.002, "fallback also explains the landing");
    Ok(())
}

#[derive(Debug, Default)]
struct FootSupport {
    sites: usize,
    vertices: usize,
    limited: usize,
    corrected: usize,
    max_original_m: f64,
    max_above_m: f64,
    max_below_m: f64,
}

impl FootSupport {
    // Test distinct low collision indices against actual terrain triangles,
    // not the building centroid. Keep the authored threshold offset.
    fn measure(&mut self, e: &Exterior, ground: &PlanetGround, indices: &[u32]) -> Result<()> {
        let pose = e.placement.in_frame(ground.frame);
        let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
        let origin = DVec3::from_array(pose.translation);
        let mut seen = vec![false; e.model.positions.len()];
        let start = self.vertices;
        for &id in indices {
            let i = id as usize;
            let src = *e.model.positions.get(i).context("invalid collision index")?;
            if src[1] > 0.02 || seen[i] { continue; }
            seen[i] = true;
            let dst = e.positions()[i];
            ensure!([src[0], src[2]] == [dst[0], dst[2]], "footprint moved");
            let at = origin + axes * DVec3::new(src[0].into(), 0., src[2].into());
            let height = ground.support(at.x, at.z).context("missing wall support")?;
            let rise = (height - at.y) / axes.y_axis.y;
            let moved = f64::from(dst[1]) - f64::from(src[1]);
            // The 20 mm threshold to 800 mm sill must preserve half its span.
            // Steep sites can still have an exposed or buried wall base.
            let limit = (0.8 - 0.02) / 2.;
            let residual = moved - rise;
            ensure!((moved - rise.clamp(-limit, limit)).abs() < 0.002,
                "way {} index {id} rise {rise} moved {moved}", e.placement.object.key);
            self.vertices += 1;
            self.limited += usize::from(rise.abs() > limit);
            self.corrected += usize::from(rise.abs() > 0.002 && residual.abs() < 0.002);
            self.max_original_m = self.max_original_m.max(rise.abs());
            self.max_above_m = self.max_above_m.max(residual);
            self.max_below_m = self.max_below_m.max(-residual);
        }
        self.sites += usize::from(start != self.vertices);
        Ok(())
    }

    fn report(&self, total: usize) -> Result<()> {
        eprintln!("Bay low collision indices total_sites={total} {self:?}");
        ensure!(self.sites > 0 && self.vertices > 0, "no low collision geometry");
        Ok(())
    }
}

fn sample(
    cook: &mut Cook,
    here: GeoPos,
    package: &Package,
    survey: LocalFrame,
    count: usize,
    parking: &[u64],
    terrain: &Terrain,
) -> Result<(Survey, f64, usize)> {
    let mut cut = cook.cook(here, None, true)?;
    ensure!(cut.package_revision == Some(package.revision));
    ensure!(cook.models.len() == count && cut.scene.objects.len() == count);
    ensure!(cut.scene.surveyed_asphalt_parking() == parking, "surveyed lots missing");
    let island = cut.island.as_mut().context("no regional collision island")?;
    ensure!(island.owner == cut.focus && Arc::ptr_eq(&cut.ground, &island.ground));
    let at = cut.scene.frame.local(here.ecef());
    let ground = cut.ground.support(at[0], at[2]).context("missing arrival terrain")?;
    let support = cut.scene.frame.world([at[0], ground, at[2]]).geodetic()
        .context("invalid arrival terrain")?.height();
    let mut feet = FootSupport::default();
    let mut result = Survey::new();
    let mut roofs = Vec::with_capacity(count);
    for (e, (draw, range)) in cook.models.iter().zip(&cut.scene.objects) {
        let p = &e.placement;
        let key = p.object.key;
        ensure!(p.object.source.as_ref() == "osm/way" && !range.is_empty());
        ensure!(p.object == draw.object && p.anchor == draw.anchor && p.resource == draw.resource);
        ensure!(eo_assets::region::generated_revision(&e.model) == p.resource.revision);
        let raw = p.survey.context("missing anchor")?;
        ensure!(raw.height() == 0. && (raw.lat(), raw.lon()) == (p.anchor.lat(), p.anchor.lon()));
        let patch = cook.stream.patches().get(&p.owner()).context("nonresident anchor")?;
        let bounds = anchor_range_mm(patch.tile.clone(), raw, survey).context("no stitch bounds")?;
        let y_mm = survey.local(p.anchor.ecef())[1] * 1000.;
        ensure!(f64::from(bounds[0]) <= y_mm && y_mm <= f64::from(bounds[1]), "bad bounds at {key}");
        let h = cook.stream.detail_surface(raw).and_then(Ecef::geodetic).context("no grade")?;
        ensure!(p.anchor.height() == h.height(), "wrong detail grade for {key}");
        let pose = p.in_frame(cut.scene.frame);
        let [x, y, z] = pose.translation;
        let ground = cut.ground.support(x, z).context("missing player support")?;
        ensure!((ground - y).abs() < 0.002, "ground at {key}: {ground} vs {y}");

        let independent = cut.scene.frame.world([x, ground, z]).geodetic().context("bad support")?;
        ensure!((independent.height() - p.anchor.height()).abs() < 0.002, "grade mismatch for {key}");
        let collision = e.collision.as_ref().context("missing producer")?;
        let axes = glam::DMat3::from_cols_array_2d(&pose.basis);
        let world = |i: u32| {
            DVec3::from_array(pose.translation)
                + axes * DVec3::from_array(e.positions()[i as usize].map(f64::from))
        };
        ensure!(collision.indices.len() % 3 == 0);
        feet.measure(e, &cut.ground, &collision.indices)?;
        let top = collision.indices.chunks_exact(3).filter_map(|tri| {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(world);
            let center = (a + b + c) / 3.;
            ((b - a).cross(c - a).y > 0.2 && center.y > y + 1.).then_some(center)
        }).max_by(|a, b| a.y.total_cmp(&b.y)).context("no upper collision surface")?;
        roofs.push((key, p.owner(), top));
        let anchor = Anchor {
            model: p.resource.revision,
            producer: collision.producer_revision,
            fitted: e.geometry_revision(),
            tile: patch.tile.revision,
            coarse_edges: patch.coarse_edges,
            y_mm,
            height: independent.height(),
            source: terrain.sample_msl(raw).max(0.) + terrain.geoid_m(),
            bounds,
        };
        ensure!(result.insert(key, anchor).is_none(), "duplicate {key}");
    }
    for (cell, id, p) in package.site_index() {
        ensure!(result.contains_key(&id.key) && cell == focus(p));
    }
    // Check the live island first. The consumer cooks only the active walk
    // cell. A separate bounded test load lets us check other roofs too.
    let hit = |island: &WalkIsland, top: DVec3| {
        island.world.raycast(top + 0.3 * DVec3::Y, -DVec3::Y, 0.6, layer::WORLD, None)
            .is_some_and(|h| {
                island.world.collider_kind(h.collider) == "drawn_solid_mesh"
                    && h.point.distance(top) < 0.002
            })
    };
    let mut resident = 0_usize;
    let mut same_owner = 0_usize;
    let mut reach = 0_f64;
    for &(key, owner, top) in &roofs {
        reach = reach.max(top.x.hypot(top.z));
        let geo = cut.scene.frame.world(top.to_array()).geodetic().context("bad roof position")?;
        let local = focus(geo) == island.owner;
        if hit(island, top) {
            resident += 1;
            if local && owner == island.owner {
                same_owner += 1;
            }
        } else {
            ensure!(!local, "missing current-cell roof {key}");
        }
    }
    ensure!(same_owner > 0 && reach < 450., "empty current cell or unexpectedly broad island");
    if resident < count {
        island.world.load_blocking(DVec3::ZERO, reach + 2.);
        for &(key, _, top) in &roofs {
            ensure!(hit(island, top), "missing collision on {key}");
        }
    }
    let fitted = result.values().filter(|a| a.fitted != a.model).count();
    let stitched = result.values().filter(|a| a.coarse_edges.contains(&true)).count();
    eprintln!("Bay CPU roof contacts: resident={resident} same_owner={same_owner} \
        after_test_load={} total={count} fitted={fitted} stitched={stitched}", count - resident);
    feet.report(count)?;
    Ok((result, support, feet.corrected))
}

// Exercise the actual package reader and grade recheck before reusing cached
// geometry. These files are throwaway test inputs, never published packages.
fn grade_guard(
    paths: &DataPaths,
    file: &Path,
    bytes: &[u8],
    cook: &Cook,
    anchors: &Survey,
    reference: &BTreeMap<u64, [i32; 2]>,
) -> Result<()> {
    // Keep the original JSON floating-point spellings. Only the test bounds change.
    let (prefix, rest) = std::str::from_utf8(bytes)?.split_once("\"osm\": {").context("v16 source")?;
    let bounds: BTreeMap<_, _> = anchors.iter().map(|(&k, a)| (k, a.bounds)).collect();
    ensure!(reference.keys().eq(bounds.keys()), "wrong offline keys");
    let key = *bounds.keys().next().context("no anchor to challenge")?;
    let dir = std::env::temp_dir().join(format!(
        "eo-bay-anchor-{}-{key}", std::process::id()
    ));
    fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let temp = dir.join(file.file_name().context("missing file name")?);
        fs::copy(file.with_extension("json"), temp.with_extension("json"))?;
        fs::copy(file.with_extension("NOTICE.txt"), temp.with_extension("NOTICE.txt"))?;
        let invalid = bounds[&key][1].checked_add(1).context("overflow")?;
        let mut stale = bounds.clone();
        stale.insert(key, [invalid, invalid]);
        for ranges in [&bounds, reference, &stale] {
            let grades = serde_json::to_string(ranges)?;
            fs::write(&temp, format!("{prefix}\"osm\": {{\"graded_roofs\":{grades},{rest}"))?;
            let pkg = Package::open(&paths.repo_root, &temp)?;
            let meta = pkg.osm.as_ref().context("test source missing")?;
            let catalog = osm::Catalog::open_for_surveys(&temp, meta, true, true, true)?;
            ensure!(catalog.keys().count() == anchors.len());
            let resolved = pkg.resolve_generated(&cook.stream, &cook.models, None, |_, _| {
                anyhow::bail!("expected retained models only")
            });
            let rejected = pkg.site_index().find(|(_, id, _)| {
                let y = anchors[&id.key].y_mm;
                let [lo, hi] = ranges[&id.key];
                y < f64::from(lo) || y > f64::from(hi)
            });
            if let Some((_, id, _)) = rejected {
                let error = resolved.err().context("stale grade accepted")?;
                ensure!(error.to_string().contains(&format!("site {} outside graded roof interval", id.key)),
                    "unexpected rejection: {error:#}");
            } else {
                let mut reused = resolved?;
                ensure!(reused.len() == anchors.len());
                for (old, new) in cook.models.iter().zip(&reused) {
                    ensure!(old.placement.object == new.placement.object && old.placement.anchor == new.placement.anchor);
                    ensure!(Arc::ptr_eq(&old.model, &new.model));
                    ensure!(Arc::ptr_eq(old.collision.as_ref().unwrap(), new.collision.as_ref().unwrap()));
                }
                // Only after resolving the raw package does the live cook
                // fit the render and collision geometry to the current cut.
                catalog.fit_foundations(&cook.stream, &mut reused, &cook.models);
                for (old, new) in cook.models.iter().zip(&reused) {
                    ensure!(old.geometry_revision() == new.geometry_revision(),
                        "retained foundation changed at {}", old.placement.object.key);
                }
            }
        }
        Ok(())
    })();
    fs::remove_dir_all(&dir)?;
    result
}
