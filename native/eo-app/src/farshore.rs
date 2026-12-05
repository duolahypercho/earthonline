//! the far terrain's load (on its own thread beside the world
//! load: the cooked file from the cache, else cooked from the USGS DEM in
//! `external/dem` or the folder `EO_DEM_ROOT` names, else none) and its attach to the renderer. `--no-farshore`
//! or `EO_FARSHORE=0` leaves it out (the "before" of every comparison).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

type Job = JoinHandle<anyhow::Result<Option<eo_farshore::FarTerrain>>>;

static JOB: Mutex<Option<Job>> = Mutex::new(None);
/// The cache folder `spawn` was given (the outer ring's cook is cached beside the far terrain's).
static CACHE: Mutex<Option<PathBuf>> = Mutex::new(None);

pub fn enabled() -> bool {
    !std::env::args().any(|a| a == "--no-farshore")
}

/// Start reading (or cooking) the far terrain.
pub fn spawn(repo_root: &Path, cache: Option<PathBuf>) {
    if !enabled() {
        return;
    }
    let root = repo_root.to_path_buf();
    *CACHE.lock().unwrap() = cache.clone();
    *JOB.lock().unwrap() = Some(std::thread::spawn(move || eo_farshore::load_or_bake(&root, cache.as_deref())));
}

/// Join the background far-terrain load once and share it with both the
/// renderer (`attach`) and the physics collision world (`WorldGround`).
pub fn take() -> Option<Arc<eo_farshore::FarTerrain>> {
    let job = JOB.lock().unwrap().take()?;
    match job.join() {
        Ok(Ok(Some(t))) => Some(Arc::new(t)),
        Ok(Ok(None)) => None,
        Ok(Err(e)) => {
            eprintln!("farshore: no far terrain: {e:#}");
            None
        }
        Err(_) => {
            eprintln!("farshore: no far terrain: the load thread panicked");
            None
        }
    }
}

/// Hand the far terrain to the renderer over the world's elevation grid (the
/// ground plan's extent) and the sea's reach. Returns the bytes allocated.
pub fn attach(ctx: &eo_render::GpuContext, r: &eo_render::Renderer, world: &crate::World) -> u64 {
    let t = std::time::Instant::now();
    let fallback;
    let terrain = match world.farshore.as_deref() {
        Some(terrain) => terrain,
        None => {
            fallback = take();
            let Some(terrain) = fallback.as_deref() else { return 0; };
            terrain
        }
    };
    let waited = t.elapsed().as_secs_f64() * 1e3;
    let g = &world.elevation;
    let grid = [g.meta.origin_x as f32, g.meta.origin_z as f32, g.max_x() as f32, g.max_z() as f32];
    // water_common.wgsl `wg_reach`: the grid's extent + 60 km to the west, north and east.
    let reach = [grid[0] - 60_000.0, grid[1] - 60_000.0, grid[2] + 60_000.0, grid[3]];
    // Under the cinematic look (stage L5) the outer ring past the cook, out to the
    // DEM tiles' edges (cached beside it; cooked here the first time, a few seconds).
    let outer = if r.look.options.look.is_cinematic() && eo_render::farshore::world_edge_on() {
        let cache = CACHE.lock().unwrap().clone();
        match eo_render::farshore::outer::load_or_bake(cache.as_deref()) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("farshore: no outer ring: {e:#}");
                None
            }
        }
    } else {
        None
    };
    let init = eo_render::farshore::FarInit {
        terrain: &terrain,
        grid,
        reach,
        plan_scale: eo_data::groundscale::scale(),
        height_scale: eo_data::groundscale::height_scale(),
        outer: outer.as_ref(),
    };
    r.attach_farshore(ctx, &init);
    let bytes = r.farshore.get().map_or(0, |f| f.bytes);
    if let Some(o) = &outer {
        eprintln!("farshore: outer ring attached ({} x {} at {} m, from the {})", o.header.width, o.header.height, o.header.texel_m, o.from);
    }
    eprintln!(
        "farshore: far terrain attached ({} x {} at {} m, from the {}; {:.0} ms waiting for it, {:.0} ms to upload; {:.1} MB on the GPU)",
        terrain.header.width,
        terrain.header.height,
        terrain.header.texel_m,
        terrain.from,
        waited,
        t.elapsed().as_secs_f64() * 1e3 - waited,
        bytes as f64 / 1e6
    );
    bytes
}
