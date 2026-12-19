//! CPU transition pilot. Run from native/ with
//! cargo run --release -p eo-farshore --example planet_stream
//! Add -- --bay for the optional cooked far-shore ring. Use
//! --no-planet-cache to force the planetary cook without touching its cache.
use anyhow::{Context, Result, ensure};
use eo_data::{DataPaths, Frame, SEA_LEVEL_Y, planet::*};
use eo_farshore::{EDGE_BLEND_M, FarTerrain, OUTER_TAPER_M};
use sha2::{Digest, Sha256};
use std::time::Instant;

const CAPACITY: usize = 640;
const LOADS: usize = 8;

// Reuse the regional cooker and its own cache unchanged. Its interior
// already incorporates the SF survey. Mount the original survey last so
// the 8 m samples override the 32 m regional raster inside the grid.
struct Bay {
    raster: FarTerrain,
    version: [u8; 32],
    radius: f64,
}

impl Bay {
    fn new(raster: FarTerrain) -> Self {
        let h = &raster.header;
        let x = h
            .origin_x
            .abs()
            .max((h.origin_x + h.width as f64 * h.texel_m).abs());
        let z = h
            .origin_z
            .abs()
            .max((h.origin_z + h.height as f64 * h.texel_m).abs());
        let mut hash = Sha256::new();
        hash.update(include_str!("planet_stream.rs"));
        hash.update(serde_json::to_vec(h).unwrap());
        for v in &raster.heights {
            hash.update(v.to_le_bytes());
        }
        Self {
            raster,
            version: hash.finalize().into(),
            radius: 1.1 * x.hypot(z),
        }
    }
}

impl Region for Bay {
    fn name(&self) -> &str {
        "us-ca-bay"
    }
    fn revision(&self, id: CellId) -> Option<[u8; 32]> {
        let f = Frame::sf();
        let center = GeoPos::new(f.center_lat, f.center_lon, 0.).unwrap();
        may_overlap(id, center, self.radius).then_some(self.version)
    }
    fn sample(&self, p: GeoPos) -> Option<Overlay> {
        let (x, z) = Frame::sf().to_plan(p.lon(), p.lat());
        let h = &self.raster.header;
        let dx = x - h.origin_x;
        let dz = z - h.origin_z;
        let inside = dx
            .min(dz)
            .min(h.texel_m * h.width as f64 - dx)
            .min(h.texel_m * h.height as f64 - dz);
        if inside <= 0. {
            return None;
        }
        let t = (inside / OUTER_TAPER_M).min(1.);
        Some(Overlay {
            height_msl: self.raster.sample_surveyed(x, z) - SEA_LEVEL_Y,
            weight: t * t * (3. - 2. * t),
        })
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

fn sf(z: f64, h: f64) -> GeoPos {
    let (lat, lon) = Frame::sf().unproject(0., z);
    GeoPos::new(lat, lon, h).unwrap()
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut bay = false;
    let mut disk = true;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--bay" => bay = true,
            "--no-planet-cache" => disk = false,
            _ => anyhow::bail!("unknown pilot option {arg}"),
        }
    }
    let paths = DataPaths::discover()?;
    let cache = eo_data::native_cache_dir();
    let mut terrain = Terrain::new(Relief::load(&paths)?, 0.)?;
    if bay {
        let far = eo_farshore::load_or_bake(&paths.repo_root, Some(&cache))?
            .context("--bay requires the optional DEM or cooked farshore")?;
        // A fresh bake returns full floats but writes decimetres. Read the
        // published artifact on both paths so the input and hash coincide.
        let far = if far.from == "baked" {
            drop(far);
            eo_farshore::load_or_bake(&paths.repo_root, Some(&cache))?
                .context("missing published DEM")?
        } else {
            far
        };
        terrain.mount(Bay::new(far))?;
    }
    let survey = SfSurvey::load(&paths, EDGE_BLEND_M)?;
    let edge = survey.grid().max_z();
    terrain.mount(survey)?;
    let sources = ms(start);
    let start_height = terrain.sample_msl(sf(edge - 1024., 0.));
    let mut max_gap: f64 = 0.;
    for z in [edge, edge + EDGE_BLEND_M] {
        let h = |d| terrain.sample_msl(sf(z + d, 0.));
        max_gap = max_gap.max((h(-0.0001) - h(0.0001)).abs());
        println!("source z={z:.1} height_msl={:.3} m", h(0.));
    }
    ensure!(max_gap < 0.001, "survey border discontinuity {max_gap}");
    let mut stream = Stream::new(
        TileStore::new(terrain, disk.then_some(cache.as_path())),
        CAPACITY,
    )?;
    println!(
        "startup: sources={sources:.3} ms roots_ready={:.3} ms bay={bay} disk={disk} geoid_m=0 (pilot)",
        ms(start)
    );
    let mut peak = 0.;
    for range in [400000., 10000., 2.] {
        let now = Instant::now();
        let eye = sf(edge - 1024., start_height + range);
        let level = level_for_range(range).unwrap();
        let id = CellId::at(eye, level).unwrap();
        let mut count = 0;
        loop {
            let tick = Instant::now();
            let d = stream.pump(eye, id, LOADS)?;
            peak = f64::max(peak, ms(tick));
            count += 1;
            ensure!(count <= CAPACITY && d.loads <= LOADS);
            if d.settled {
                break;
            }
        }
        ensure!(stream.patches().contains_key(&id));
        println!(
            "descent range={range} level={level} pumps={count} active={} elapsed={:.3} ms",
            stream.patches().len(),
            ms(now)
        );
    }
    let mut timings = Vec::new();
    let mut rebases = 0;
    let mut crossings = 0;
    let mut previous = None;
    let mut max_jump: f64 = 0.;
    let mut max_error: f64 = 0.;
    let mut waits = 0;
    let mut track = Vec::new();
    let mut ground = start_height;
    let mut distance = 0.;
    let mut last = sf(edge - 1024., 0.).ecef();
    for step in -1024..=1024 {
        let z = edge + step as f64;
        let p = sf(z, 0.);
        let focus = CellId::at(p, DETAIL_LEVEL).unwrap();
        distance += p.ecef().distance(last);
        last = p.ecef();
        let eye = sf(z, ground + 2.);
        let crossed = previous.is_some_and(|last| last != focus);
        crossings += usize::from(crossed);
        previous = Some(focus);
        loop {
            let tick = Instant::now();
            let delta = stream.pump(eye, focus, LOADS)?;
            let point = stream.detail_surface(p);
            timings.push(ms(tick));
            rebases += usize::from(delta.rebased);
            ensure!(stream.resident_count() <= CAPACITY && delta.loads <= LOADS);
            if let Some(point) = point {
                let local = delta.current.local(point).map(|x| x as f32);
                let error = point.distance(delta.current.world(local.map(f64::from)));
                max_error = max_error.max(error);
                ground = point.geodetic().context("invalid terrain")?.height();
                track.extend(focus.raw().to_le_bytes());
                for v in point.0 {
                    track.extend(v.to_le_bytes());
                }
                if crossed || step == 0 || step == EDGE_BLEND_M as i32 {
                    // Measure the actual streamed triangle, across a 0.2 mm
                    // interval at the boundary, not just the raster sampler.
                    let mut lo = z - 1.;
                    let mut hi = z;
                    if crossed {
                        for _ in 0..30 {
                            let mid = (lo + hi) / 2.;
                            if CellId::at(sf(mid, 0.), DETAIL_LEVEL) == Some(focus) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                    }
                    let a = stream
                        .detail_surface(sf(hi - 0.0001, 0.))
                        .context("missing preceding surface")?;
                    let b = stream
                        .detail_surface(sf(hi + 0.0001, 0.))
                        .context("missing following surface")?;
                    max_jump = max_jump.max(a.distance(b));
                }
                break;
            }
            waits += 1;
            ensure!(!delta.settled && waits < 10000, "lost focus");
        }
    }
    timings.sort_by(f64::total_cmp);
    let percentile = |pct| timings[(timings.len() - 1) * pct / 100];
    let s = stream.store();
    println!(
        "route=2048 legacy m wgs84_m={distance:.3} crossings={crossings} rebases={rebases} extra_pumps={waits} max_border_span_mm={:.4} max_local_error_mm={:.4}",
        max_jump * 1000.,
        max_error * 1000.
    );
    println!(
        "worker ms median={:.5} p95={:.5} worst={:.5} descent_peak={peak:.5}",
        percentile(50usize),
        percentile(95),
        percentile(100)
    );
    println!(
        "resident={}/{} payload_bytes={} cooks={} hits={} write_errors={} track={}",
        stream.resident_count(),
        CAPACITY,
        stream.resident_count() * TileStore::TILE_BYTES,
        s.cooks,
        s.hits,
        s.write_errors,
        eo_data::tables::sha256_hex(&track)
    );
    ensure!(crossings > 1 && rebases > 0 && max_jump < 0.001 && max_error < 0.001);
    ensure!(waits == 0, "interrupted near coverage");
    Ok(())
}
