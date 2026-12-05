//! The scanned rock library: the seven Poly Haven rock scans of the survey
//! set (group S1, CC0 1.0; provenance and digests in
//! native/assets/survey-manifest.json, read where `EO_SURVEY_ROOT` names),
//! each cut to four levels of detail with meshopt (about 20 000, 5 000,
//! 1 200 and 300 triangles, each within an error bound, UVs kept;
//! eo_farshore::survey::scan `lod_chain_cached`, cooked under the native
//! cache by the scans' digests) and kept over the vertices those levels
//! use, with each vertex's distance to the scan's cut rim and its 2k
//! diffuse, OpenGL normal and ARM (occlusion, roughness, metalness) maps
//! decoded.
//!
//! Nothing here touches the GPU: eo-render's ground cover (`groundcover.rs`)
//! uploads the library once it is loaded and draws the placed pieces
//! (`placed`), instanced. The load runs on its own thread from the start of
//! the landmark build (`start`); `library` waits for it. Without the survey
//! root, with a scan refused by the manifest, or with `--no-scan-rocks` (or
//! the roll-ups), there is no library and every rock draws as round 2 did.
//!
//! The scans are drawn at their scanned size times the ground plan (1.25):
//! they are the ground's rock, drawn with the ground (as rocks.rs scales its
//! stones), and each placement scales them further within its stated law.

use eo_farshore::survey::scan::{Compact, RimPlane, Scan};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Instant;

/// The S1 scans, in the order the renderer's texture array holds them.
pub const KINDS: [&str; 7] = ["coast_rocks_05", "sand_rocks_small_01", "coast_land_rocks_02", "rock_face_01", "rock_face_02", "boulder_01", "coastal_cliff_02"];
pub const COAST_ROCKS: u8 = 0;
pub const SAND_ROCKS: u8 = 1;
pub const LAND_ROCKS: u8 = 2;
pub const FACE_1: u8 = 3;
pub const FACE_2: u8 = 4;
pub const BOULDER: u8 = 5;
pub const CLIFF: u8 = 6;

/// (`--rock-variety`, opt-in) Four more S1 scans after `KINDS` (CC0 set A, owner-approved
/// 2026-11-30): loaded only with the switch, so without it the library, the renderer's arrays
/// and every placement are as before. `vary` hands a share of the cliff band's and the hill
/// outcrops' faces, cliffs and patches to them, each scaled to the scan it stands in for.
pub const EXTRA_KINDS: [&str; 4] = ["coast_rocks_03", "coast_land_rocks_04", "mountainside", "coastal_cliff_04"];
pub const COAST_ROCKS_B: u8 = 7;
pub const LAND_ROCKS_B: u8 = 8;
pub const FACE_3: u8 = 9;
pub const CLIFF_B: u8 = 10;
/// The share of each placement `vary` hands to the other scan (INFERRED: enough to break the
/// repeat, not so much that the scans already tuned to the shore are lost).
pub const VARIETY_SHARE: f64 = 0.4;

/// The scans the library loads, in the renderer's array order: `KINDS`, then (`--rock-variety`) `EXTRA_KINDS`.
pub fn kinds() -> Vec<&'static str> {
    let mut v = KINDS.to_vec();
    if switches().variety {
        v.extend(EXTRA_KINDS);
    }
    v
}

/// A kind's scan name (its index in `kinds()` order).
pub fn kind_name(kind: u8) -> &'static str {
    KINDS.iter().chain(EXTRA_KINDS.iter()).nth(kind as usize).copied().unwrap_or("?")
}

/// Whether a kind is a rock face laid on its slope (sunk a share of its height where placed).
pub fn is_face_scan(kind: u8) -> bool {
    matches!(kind, FACE_1 | FACE_2 | FACE_3)
}

/// (`--rock-variety`) With the extra scans loaded, `u` under `VARIETY_SHARE` hands a placement's
/// face, cliff, cluster or patch to the other scan of its kind, its scale times the ratio of
/// the two scans' extents (the bounds' diagonals), so it covers the ground the first would
/// have; otherwise the placement as given.
pub fn vary(lib: &Library, kind: u8, s0: f64, u: f64) -> (u8, f64) {
    if lib.kinds.len() < KINDS.len() + EXTRA_KINDS.len() || u >= VARIETY_SHARE {
        return (kind, s0);
    }
    let other = match kind {
        FACE_1 | FACE_2 => FACE_3,
        CLIFF => CLIFF_B,
        COAST_ROCKS => COAST_ROCKS_B,
        LAND_ROCKS => LAND_ROCKS_B,
        _ => return (kind, s0),
    };
    let diag = |k: &Kind| ((0..3).map(|i| ((k.max[i] - k.min[i]) as f64).powi(2)).sum::<f64>()).sqrt().max(1e-3);
    (other, s0 * diag(&lib.kinds[kind as usize]) / diag(&lib.kinds[other as usize]))
}

/// The levels of detail, triangles per piece (the plan's 20k, 5k, 1.2k, 300).
pub const LOD_TRIANGLES: [usize; 4] = [20_000, 5_000, 1_200, 300];
/// Each level's error bound, relative to the scan's extent (meshopt's
/// measure): a level keeps more triangles than its target rather than
/// bend further (INFERRED: each level twice the one before, so the
/// renderer's level edges, `lod_edges`, fall about an octave apart).
pub const LOD_ERRORS: [f32; 4] = [0.01, 0.02, 0.04, 0.08];
/// The silhouette error a level may show, in pixels at the nominal 1080
/// rows (INFERRED: a level change under a pixel does not pop).
pub const LOD_PX_ERROR: f32 = 1.0;

/// The projected radii (pixels) under which levels 1, 2 and 3 are drawn,
/// from the levels' measured errors (`errors[l]`, relative to the extent):
/// a level whose error is `e` of the extent, on a piece whose bounding
/// sphere (radius at least half the extent) projects to `R` pixels, is off
/// by at most `2 e R` pixels, so level `l` is drawn under
/// `LOD_PX_ERROR / (2 e_l)`; each edge at most the one before (a coarser
/// level never wins over a finer one closer in).
pub fn lod_edges(errors: &[f32]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    let mut cap = f32::MAX;
    for (l, o) in out.iter_mut().enumerate() {
        let e = errors.get(l + 1).copied().unwrap_or(1.0).max(1e-4);
        cap = cap.min(LOD_PX_ERROR / (2.0 * e));
        *o = cap;
    }
    out
}

/// How far from a scan's cut rim the renderer frays and sinks its edge
/// (scan metres; the distances past it are kept as this).
pub const RIM_RANGE_M: f32 = 2.0;
/// An open scan's cut-rim fray band as a share of its middle extent, clamped
/// between [`RIM_FRAY_MIN_M`] and [`RIM_RANGE_M`], and the sink depth as a
/// share of that band (shared with `eo-render/src/groundcover/rock.rs` and
/// `rock_types.wgsl` so rock collision matches the rendered vertices).
pub const RIM_FRAY_SHARE: f32 = 0.2;
pub const RIM_FRAY_MIN_M: f32 = 0.25;
pub const RIM_SINK_SHARE: f32 = 0.5;
pub const RIM_NOISE_PER_M: f32 = 1.6;

/// A scan's cut-rim parameters (`rock_types.wgsl` `GcKind::fray`):
/// `[band, sink, noise_per_m, range]`.
pub fn fray_of(kind: &Kind) -> [f32; 4] {
    if kind.rim.is_none() {
        return [0.0, 0.0, 0.0, RIM_RANGE_M];
    }
    let mut ext = [0, 1, 2].map(|i| kind.max[i] - kind.min[i]);
    ext.sort_by(f32::total_cmp);
    let band = (RIM_FRAY_SHARE * ext[1]).clamp(RIM_FRAY_MIN_M, RIM_RANGE_M);
    [band, RIM_SINK_SHARE * band, RIM_NOISE_PER_M, RIM_RANGE_M]
}

fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Local vertex positions of `kind` after the shader's `gc_rim_sink`
/// displacement, matching `rock_draw.wgsl:rock_vs` so physics hulls agree with
/// the rendered rock shells.
pub fn rim_sunk_positions(kind: &Kind) -> Vec<[f32; 3]> {
    let fray = fray_of(kind);
    let Some(r) = kind.rim.filter(|_| fray[1] > 0.0) else {
        return kind.mesh.positions.clone();
    };
    let (nx, ny, nz) = (-r.a as f32, 1.0f32, -r.b as f32);
    let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
    let n = [nx * inv_len, ny * inv_len, nz * inv_len];
    let band = fray[0];
    let sink = fray[1];
    kind.mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let rd = kind.rim_dist.get(i).copied().unwrap_or(RIM_RANGE_M);
            let t = 1.0 - smoothstep_f32(0.0, band, rd);
            let d = sink * t * t;
            [p[0] - n[0] * d, p[1] - n[1] * d, p[2] - n[2] * d]
        })
        .collect()
}

/// World-space axis-aligned bounding box `(min, max)` of a placed rock piece.
pub fn piece_world_bounds(piece: &Piece, kind: &Kind) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for corner in 0..8 {
        let local = [0, 1, 2].map(|i| {
            let v = if corner & (1 << i) == 0 { kind.min[i] } else { kind.max[i] };
            f64::from(v) * piece.scale[i]
        });
        let r = quat_rotate(piece.rot, local);
        for i in 0..3 {
            let w = piece.pos[i] + r[i];
            lo[i] = lo[i].min(w);
            hi[i] = hi[i].max(w);
        }
    }
    (lo, hi)
}

/// Choose the coarsest simplified LOD index for collision whose world-space
/// geometric error stays within `max_error_m`, trading triangle count against
/// foot-contact precision across boulders, outcrops and tall coastal cliffs.
pub fn collision_lod_index(piece: &Piece, kind: &Kind, max_error_m: f64) -> usize {
    let max_ext = [0, 1, 2]
        .map(|i| f64::from(kind.max[i] - kind.min[i]) * piece.scale[i].abs())
        .into_iter()
        .fold(0.0f64, f64::max);
    let last = kind.mesh.lods.len().saturating_sub(1);
    if last == 0 {
        return 0;
    }
    // Prefer coarser levels (3 -> 2 -> 1); never use LOD 0 (20k tris) for physics.
    let min_lod = 1.min(last);
    for l in (min_lod..=last).rev() {
        let err = f64::from(kind.lod_errors.get(l).copied().unwrap_or(1.0)) * max_ext;
        if err <= max_error_m {
            return l;
        }
    }
    // Keep medium pieces on LOD 2 (~1.2k tris) unless they are giant cliffs (> 15 m).
    if max_ext > 15.0 { min_lod } else { 2.min(last) }
}

/// Emit collision triangles for a placed rock piece into `walkable` (slope <=
/// `walkable_cos_min`, STREET layer) and `barrier` (steeper faces and boulder
/// undersides, WORLD layer).
///
/// Matches `rock_draw.wgsl`: applies `sunk_positions` (`rim_sunk_positions`),
/// skips `Role::Patch` ground triangles cut away under `clip_m(kind)`, and
/// partitions triangles across tiles by half-open `[tx0, tx1) x [tz0, tz1)`
/// centroid containment when `tile_bounds` is given.
pub fn piece_collision_triangles(
    piece: &Piece,
    kind: &Kind,
    sunk_positions: &[[f32; 3]],
    tile_bounds: Option<[f64; 4]>,
    walkable_cos_min: f64,
    walkable: &mut Vec<[[f64; 3]; 3]>,
    barrier: &mut Vec<[[f64; 3]; 3]>,
) {
    let lod_idx = collision_lod_index(piece, kind, 0.14);
    let Some(indices) = kind.mesh.lods.get(lod_idx) else {
        return;
    };
    let patch_clip = if kind.role == Role::Patch {
        kind.rim.map(|r| (r.a as f32, r.b as f32, r.c as f32, clip_m(piece.kind)))
    } else {
        None
    };
    let world_of = |vi: usize| -> [f64; 3] {
        let p = sunk_positions[vi];
        let scaled = [f64::from(p[0]) * piece.scale[0], f64::from(p[1]) * piece.scale[1], f64::from(p[2]) * piece.scale[2]];
        let rot = quat_rotate(piece.rot, scaled);
        [piece.pos[0] + rot[0], piece.pos[1] + rot[1], piece.pos[2] + rot[2]]
    };
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if let Some((ra, rb, rc, clip)) = patch_clip {
            let h = |vi: usize| {
                let p = kind.mesh.positions[vi];
                p[1] - (ra * p[0] + rb * p[2] + rc)
            };
            let (h0, h1, h2) = (h(i0), h(i1), h(i2));
            let mean_h = (h0 + h1 + h2) / 3.0;
            if mean_h < clip && h0.max(h1).max(h2) < clip + 0.05 {
                continue;
            }
        }
        let (a, b, c) = (world_of(i0), world_of(i1), world_of(i2));
        if let Some([tx0, tz0, tx1, tz1]) = tile_bounds {
            let cx = (a[0] + b[0] + c[0]) / 3.0;
            let cz = (a[2] + b[2] + c[2]) / 3.0;
            if !(cx >= tx0 && cx < tx1 && cz >= tz0 && cz < tz1) {
                continue;
            }
        }
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let len2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if !(len2 > 1e-10) {
            continue;
        }
        let ny = n[1] / len2.sqrt();
        if ny >= walkable_cos_min {
            walkable.push([a, b, c]);
        } else {
            barrier.push([a, b, c]);
        }
    }
}

/// How a scan stands on the ground.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A closed stone (boulder_01): any turn; bedded a share of its height.
    Boulder,
    /// A scanned patch of ground with its rocks (an open shell over its
    /// footprint): laid on the ground along its rim plane; its own ground,
    /// under `clip_m` over that plane, is cut away where it is drawn so only
    /// the rocks stand out of ours.
    Patch,
    /// A rock face (an open shell scanned from its front): laid with its rim
    /// plane on the slope and its face (+z of the scan) turned downhill.
    Face,
}

pub fn role(kind: u8) -> Role {
    match kind {
        BOULDER => Role::Boulder,
        COAST_ROCKS | SAND_ROCKS | LAND_ROCKS | COAST_ROCKS_B | LAND_ROCKS_B => Role::Patch,
        _ => Role::Face,
    }
}

/// A boulder is bedded this share of its height (INFERRED: a stone resting
/// on sand or soil sinks a little; rocks.rs sinks its boulders a third).
pub const BOULDER_BED_SHARE: f64 = 0.15;
/// A patch's own ground: the scanned surface less than this over the rim
/// plane is cut away when drawn (metres in the scan; measured on the
/// scans: the rim's 95th-percentile residual over its plane is 0.04 m for
/// sand_rocks_small_01, 0.07 m for coast_rocks_05, 0.16 m for
/// coast_land_rocks_02).
pub fn clip_m(kind: u8) -> f32 {
    match kind {
        SAND_ROCKS => 0.04,
        COAST_ROCKS => 0.07,
        LAND_ROCKS => 0.16,
        // (`--rock-variety`; INFERRED: as the scans they stand in for, not measured on these)
        COAST_ROCKS_B => 0.07,
        LAND_ROCKS_B => 0.16,
        _ => -1.0e3,
    }
}

/// A face's bed is lifted this share of its rim's upper residual (its
/// uneven edge goes under the slope, its relief stays over it; INFERRED).
pub const FACE_RIM_LIFT: f64 = 0.25;

/// One loaded scan.
pub struct Kind {
    pub name: &'static str,
    pub role: Role,
    /// The four levels over the vertices they use.
    pub mesh: Compact,
    /// Per vertex of `mesh`: its distance to the scan's cut rim (scan
    /// metres, `RIM_RANGE_M` where farther or where there is no rim).
    pub rim_dist: Vec<f32>,
    /// meshopt's error per level (relative to the scan's extent).
    pub lod_errors: Vec<f32>,
    pub source_triangles: usize,
    /// The levels' bounds, scan metres (y up).
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// The open rim's plane (None for the closed boulder).
    pub rim: Option<RimPlane>,
    /// The bed the scan stands on, in its own frame: unit normal (up) and a point.
    pub bed_normal: [f64; 3],
    pub bed_point: [f64; 3],
    /// The direction in the scan's frame turned to the world's: a face's
    /// uphill along its bed (seated uphill on the slope, so it stands as it
    /// was scanned); +z for a stone or a patch (turned by a yaw).
    pub face: [f64; 3],
    /// The diffuse map's mean, linear RGB.
    pub mean_albedo: [f32; 3],
    /// The maps from the load until the renderer takes them (`take_maps`):
    /// ~50 MB a scan, not kept once the GPU has them.
    maps: Mutex<Option<Maps>>,
    /// The scan's map files (diffuse, normal, ARM), decoded again for a later taker.
    map_files: [std::path::PathBuf; 3],
    pub tex_res: u32,
}

/// A scan's RGBA8 maps, `tex_res` square: diffuse (sRGB bytes), normal, ARM.
pub type Maps = [Vec<u8>; 3];

/// Decode a scan's three maps (RGBA8, opaque): their size and the maps.
fn decode_maps(files: &[std::path::PathBuf; 3]) -> anyhow::Result<(u32, Maps)> {
    use eo_farshore::survey::scan;
    let decode = |path: &std::path::Path| -> anyhow::Result<(u32, Vec<u8>)> {
        let (w, h, rgb) = scan::decode_jpeg(path)?;
        anyhow::ensure!(w == h && w.is_power_of_two(), "{}: {w} x {h}", path.display());
        let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
        for px in rgb.chunks_exact(3) {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        Ok((w, out))
    };
    let (res, diffuse) = decode(&files[0])?;
    let (r1, normal) = decode(&files[1])?;
    let (r2, arm) = decode(&files[2])?;
    anyhow::ensure!(res == r1 && res == r2, "{}: maps of different sizes", files[0].display());
    Ok((res, [diffuse, normal, arm]))
}

impl Kind {
    /// The maps, handed over: the library forgets its copy, so they are freed
    /// once the taker (the renderer's upload) is done with them; a later call
    /// decodes the scan's files again (the same bytes).
    pub fn take_maps(&self) -> anyhow::Result<Maps> {
        if let Some(m) = self.maps.lock().unwrap().take() {
            return Ok(m);
        }
        let (res, maps) = decode_maps(&self.map_files)?;
        anyhow::ensure!(res == self.tex_res, "{}: maps now {res} square, loaded at {}", self.name, self.tex_res);
        Ok(maps)
    }

    /// The bounding sphere (centre, radius) in the scan's frame.
    pub fn sphere(&self) -> ([f32; 3], f32) {
        let c = [0, 1, 2].map(|k| 0.5 * (self.min[k] + self.max[k]));
        let r = self.mesh.positions.iter().map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt()).fold(0.0f32, f32::max);
        (c, r)
    }
}

pub struct Library {
    pub kinds: Vec<Kind>,
    pub load_ms: f64,
}

impl Library {
    pub fn triangles(&self, level: usize) -> usize {
        self.kinds.iter().map(|k| k.mesh.lods[level].len() / 3).sum()
    }
}

/// The switches the scanned rock reads (eo-app accepts them:
/// `hill_rock::SWITCHES`), from the command line once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switches {
    /// The scans at all (`--no-scan-rocks`; the roll-ups `--no-gg3-rock`, `--no-gg3`).
    pub scan: bool,
    /// The cliff band's rock faces (`--no-cliff-dressing`).
    pub cliff: bool,
    /// The intertidal rock field from the imagery (`--no-surf-rocks`).
    pub surf: bool,
    /// The revetment's armour as scanned stone (`--no-scan-riprap`).
    pub riprap: bool,
    /// Tints from the mapped geologic units (`--no-rock-geology`: round 2's colours).
    pub geology: bool,
    /// (`--rock-variety`, opt-in; the last of it and `--no-rock-variety` wins) the four more scans (`EXTRA_KINDS`).
    pub variety: bool,
}

impl Switches {
    pub const OFF: Switches = Switches { scan: false, cliff: false, surf: false, riprap: false, geology: false, variety: false };

    pub fn from_args(args: &[String]) -> Switches {
        let has = |s: &str| args.iter().any(|a| a == s);
        if has("--no-gg3-rock") || has("--no-gg3") || has("--no-scan-rocks") {
            return Switches::OFF;
        }
        let variety = args.iter().rev().find(|a| *a == "--rock-variety" || *a == "--no-rock-variety").is_some_and(|a| a == "--rock-variety");
        Switches { scan: true, cliff: !has("--no-cliff-dressing"), surf: !has("--no-surf-rocks"), riprap: !has("--no-scan-riprap"), geology: !has("--no-rock-geology"), variety }
    }
}

pub fn switches() -> Switches {
    static S: OnceLock<Switches> = OnceLock::new();
    *S.get_or_init(|| Switches::from_args(&std::env::args().collect::<Vec<_>>()))
}

static JOB: Mutex<Option<std::thread::JoinHandle<Option<Arc<Library>>>>> = Mutex::new(None);
static LIB: OnceLock<Option<Arc<Library>>> = OnceLock::new();

/// Start loading the library on its own thread (once; nothing when the
/// switches or the survey root say no).
pub fn start() {
    if LIB.get().is_some() || !switches().scan {
        return;
    }
    let mut job = JOB.lock().unwrap();
    if job.is_none() {
        *job = Some(std::thread::spawn(load_now));
    }
}

/// The library, waiting for its load (started here if it was not); None
/// when there is none (no survey root, a scan refused, switched off).
pub fn library() -> Option<Arc<Library>> {
    LIB.get_or_init(|| {
        if !switches().scan {
            return None;
        }
        start();
        let h = JOB.lock().unwrap().take();
        h.and_then(|h| h.join().ok().flatten())
    })
    .clone()
}

fn load_now() -> Option<Arc<Library>> {
    let t0 = Instant::now();
    // (`--no-hill-outcrops`) `EO_SURVEY_ROOT`, else `external/survey` for the hills' rock
    let root = super::hills::library_root()?;
    let cache = crate::features::cache_dir();
    let kinds: Vec<Option<Kind>> = std::thread::scope(|s| {
        let hs: Vec<_> = kinds()
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                let (root, cache) = (&root, cache.as_deref());
                s.spawn(move || load_kind(root, i as u8, name, cache).map_err(|e| eprintln!("scanned rock: {name} not loaded ({e:#})")).ok())
            })
            .collect();
        hs.into_iter().map(|h| h.join().ok().flatten()).collect()
    });
    let mut kinds = kinds;
    if kinds.iter().take(KINDS.len()).any(|k| k.is_none()) {
        eprintln!("scanned rock: a scan is missing; the rock draws as round 2");
        return None;
    }
    if kinds.iter().any(|k| k.is_none()) {
        // (`--rock-variety`) an extra scan missing: the seven as before
        eprintln!("scanned rock: --rock-variety's scans are not all present; the seven as before");
        kinds.truncate(KINDS.len());
    }
    let lib = Library { kinds: kinds.into_iter().flatten().collect(), load_ms: t0.elapsed().as_secs_f64() * 1e3 };
    eprintln!(
        "scanned rock: {} scans ({} source triangles), levels {:?} triangles over all, {:.0} ms",
        lib.kinds.len(),
        lib.kinds.iter().map(|k| k.source_triangles).sum::<usize>(),
        (0..4).map(|l| lib.triangles(l)).collect::<Vec<_>>(),
        lib.load_ms
    );
    Some(Arc::new(lib))
}

fn load_kind(root: &eo_farshore::survey::Root, kind: u8, name: &'static str, cache: Option<&std::path::Path>) -> anyhow::Result<Kind> {
    use eo_farshore::survey::scan;
    let s = Scan::load(root, "S1", name)?;
    anyhow::ensure!(s.pieces.len() == 1, "{name}: {} pieces (one expected)", s.pieces.len());
    let chains = scan::lod_chain_cached(&s, &LOD_TRIANGLES, &LOD_ERRORS, cache)?;
    let p = &s.pieces[0];
    let mesh = p.compact(&chains[0]);
    let role = role(kind);
    let rim_points = if role == Role::Boulder { vec![] } else { p.rim_points() };
    let rim_dist = scan::rim_distance(&rim_points, &mesh.positions, RIM_RANGE_M);
    let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
    for q in &mesh.positions {
        for k in 0..3 {
            min[k] = min[k].min(q[k]);
            max[k] = max[k].max(q[k]);
        }
    }
    let rim = RimPlane::fit(&rim_points);
    let (bed_normal, bed_point) = match (role, rim) {
        (Role::Boulder, _) | (_, None) => ([0.0, 1.0, 0.0], [0.5 * (min[0] + max[0]) as f64, min[1] as f64 + BOULDER_BED_SHARE * (max[1] - min[1]) as f64, 0.5 * (min[2] + max[2]) as f64]),
        (_, Some(r)) => {
            // the plane under the rim's middle; a face's bed lifted by part of
            // the rim's upper residual, so its uneven edge goes under the slope.
            let (cx, cz) = (0.5 * (min[0] + max[0]) as f64, 0.5 * (min[2] + max[2]) as f64);
            let lift = if role == Role::Face { FACE_RIM_LIFT * r.high } else { 0.0 };
            (r.normal(), [cx, r.a * cx + r.b * cz + r.c + lift, cz])
        }
    };
    // the scan's uphill along its bed: the vertical's part across the bed's
    // normal (a face's rim leans back from its face, +z, so uphill is -z);
    // a stone or a patch, whose bed is level, keeps its +z.
    let (b, up) = (bed_normal, bed_normal[1]);
    let mut face = [-up * b[0], 1.0 - up * b[1], -up * b[2]];
    let fl = (face[0] * face[0] + face[1] * face[1] + face[2] * face[2]).sqrt();
    face = if role == Role::Face && fl > 0.2 { face.map(|v| v / fl) } else { [0.0, 0.0, 1.0] };
    let map_files = [s.textures.diffuse.clone(), s.textures.normal.clone(), s.textures.arm.clone()];
    let (res, maps) = decode_maps(&map_files).map_err(|e| e.context(name))?;
    let diffuse = &maps[0];
    let lin = |c: u8| {
        let v = c as f64 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let mut mean = [0.0f64; 3];
    let n = (diffuse.len() / 4) as f64;
    for px in diffuse.chunks_exact(4) {
        for k in 0..3 {
            mean[k] += lin(px[k]);
        }
    }
    Ok(Kind {
        name,
        role,
        lod_errors: chains[0].iter().map(|l| l.error).collect(),
        source_triangles: p.indices.len() / 3,
        mesh,
        rim_dist,
        min,
        max,
        rim,
        bed_normal,
        bed_point,
        face,
        mean_albedo: mean.map(|v| (v / n) as f32),
        maps: Mutex::new(Some(maps)),
        map_files,
        tex_res: res,
    })
}

/// One placed piece: which scan, where, how turned and scaled, its tint
/// (a factor on the scan's albedo, linear) and how wet it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub kind: u8,
    /// Where the scan's origin lands (game metres).
    pub pos: [f64; 3],
    /// The turn, a unit quaternion (x, y, z, w), scan frame to world.
    pub rot: [f64; 4],
    /// Scale on the scan's axes.
    pub scale: [f64; 3],
    pub tint: [f32; 3],
    /// 0 dry, 1 wet through (the intertidal: darker, glossier).
    pub wet: f32,
    /// What placed it (for the counts).
    pub source: Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// A round-2 boulder (rocks.rs `boulder`) as a scan.
    Boulder,
    /// The revetment's armour (rocks.rs `revetment`) as a scan.
    Armour,
    /// The intertidal field from the imagery.
    Surf,
    /// The cliff band's faces.
    Cliff,
    /// An outcrop on a steep or bare slope.
    Outcrop,
    /// (`--no-hill-outcrops`) The city's hills' rock (rocks/hills.rs).
    Hill,
}

/// What the landmark build placed, and where the scans stand in for the
/// props' hill rock.
pub struct Placed {
    pub pieces: Vec<Piece>,
    /// Where the scans replace the hill rock: the placed slope pieces' footprints.
    pub claims: Claims,
}

/// Where the scans stand in for the props' hill rock: the footprints of
/// the pieces placed on the slopes, as discs (x, z, radius; game metres),
/// hashed on a square grid of `cell` metres. Only where a piece stands: the
/// hill rock plants as before in the gaps between them, and everywhere when
/// no slope piece is placed (`--no-cliff-dressing` leaves the cliff band to it).
#[derive(Clone, Debug, Default)]
pub struct Claims {
    cell: f64,
    discs: Vec<[f64; 3]>,
    cells: HashMap<(i64, i64), Vec<u32>>,
}

impl Claims {
    pub fn new(cell: f64, discs: Vec<[f64; 3]>) -> Claims {
        let mut cells: HashMap<(i64, i64), Vec<u32>> = HashMap::new();
        for (i, d) in discs.iter().enumerate() {
            let (i0, i1) = (((d[0] - d[2]) / cell).floor() as i64, ((d[0] + d[2]) / cell).floor() as i64);
            let (j0, j1) = (((d[1] - d[2]) / cell).floor() as i64, ((d[1] + d[2]) / cell).floor() as i64);
            for a in i0..=i1 {
                for b in j0..=j1 {
                    cells.entry((a, b)).or_default().push(i as u32);
                }
            }
        }
        Claims { cell, discs, cells }
    }

    /// Whether (x, z) lies inside a claimed footprint.
    pub fn covers(&self, x: f64, z: f64) -> bool {
        if self.discs.is_empty() {
            return false;
        }
        let key = ((x / self.cell).floor() as i64, (z / self.cell).floor() as i64);
        self.cells.get(&key).is_some_and(|v| v.iter().any(|&i| {
            let d = self.discs[i as usize];
            (x - d[0]).hypot(z - d[1]) < d[2]
        }))
    }

    pub fn len(&self) -> usize {
        self.discs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.discs.is_empty()
    }
}

static PLACED: RwLock<Option<Arc<Placed>>> = RwLock::new(None);
static REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Publish the placement (the renderer picks it up by its revision).
/// (`--no-hill-outcrops`) Whether the hills' pieces still wait for the drawn ground: the landmark
/// build places them on the 8 m grid (their footprints claim the props' hill rock from the start),
/// and eo-app places them again on the drawn ground once the scene has built it (rocks/hills.rs
/// `late_pass`); the renderer builds the scans only after that.
static HILLS_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HILLS_WAIT: OnceLock<(Mutex<bool>, std::sync::Condvar)> = OnceLock::new();

fn hills_wait() -> &'static (Mutex<bool>, std::sync::Condvar) {
    HILLS_WAIT.get_or_init(|| (Mutex::new(false), std::sync::Condvar::new()))
}

pub fn hills_pending() -> bool {
    HILLS_PENDING.load(std::sync::atomic::Ordering::Acquire)
}

pub fn set_hills_pending(on: bool) {
    let (lock, cv) = hills_wait();
    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
    *pending = on;
    HILLS_PENDING.store(on, std::sync::atomic::Ordering::Release);
    if !on {
        cv.notify_all();
    }
}

/// Block until any pending `hills::late_pass` re-seat on the 2 m detail ground
/// completes. Returns immediately when nothing is pending.
pub fn wait_hills_ready() {
    if !hills_pending() {
        return;
    }
    let (lock, cv) = hills_wait();
    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *pending && hills_pending() {
        pending = cv.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
}

/// The published pieces with the hills' replaced by `hills` (the claims kept), published; the
/// hills no longer pending.
pub fn replace_hill_pieces(hills: Vec<Piece>) {
    if let Some(old) = placed() {
        let mut pieces: Vec<Piece> = old.pieces.iter().copied().filter(|p| p.source != Source::Hill).collect();
        pieces.extend(hills);
        publish(Placed { pieces, claims: old.claims.clone() });
    }
    set_hills_pending(false);
}

pub fn publish(p: Placed) {
    *PLACED.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(p));
    REVISION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

pub fn placed() -> Option<Arc<Placed>> {
    PLACED.read().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn revision() -> u64 {
    REVISION.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether the scans stand in for the hill rock at (x, z).
pub fn claims(x: f64, z: f64) -> bool {
    placed().is_some_and(|p| p.claims.covers(x, z))
}

/// Quaternion helpers (x, y, z, w).
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

pub fn quat_axis(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt().max(1e-12);
    let (s, c) = (0.5 * angle).sin_cos();
    [axis[0] / l * s, axis[1] / l * s, axis[2] / l * s, c]
}

pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[0], q[1], q[2]];
    let s = q[3];
    let cr = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let d = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let c = cr(u, v);
    [0, 1, 2].map(|k| 2.0 * d * u[k] + (s * s - uu) * v[k] + 2.0 * s * c[k])
}

/// The turn taking the orthonormal frame (f, b) of the scan (its face and
/// bed normal) onto (F, B) in the world.
pub fn quat_frames(f: [f64; 3], b: [f64; 3], ff: [f64; 3], bb: [f64; 3]) -> [f64; 4] {
    let cr = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let s = cr(f, b);
    let ss = cr(ff, bb);
    // R = W M^T, M = [f b s] columns, W = [F B S] columns
    let m = [f, b, s];
    let w = [ff, bb, ss];
    let mut r = [[0.0f64; 3]; 3]; // r[row][col]
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| w[k][i] * m[k][j]).sum();
        }
    }
    // rotation matrix to quaternion
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [(r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, 0.25 * s]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [(r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [(r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s, (r[1][0] - r[0][1]) / s]
    };
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    q.map(|v| v / l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_roll_up() {
        let a = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(Switches::from_args(&a(&["eo-app"])), Switches { scan: true, cliff: true, surf: true, riprap: true, geology: true, variety: false });
        // (`--rock-variety`) opt-in, the last of it and its `--no-` form wins, and off with the scans
        assert!(Switches::from_args(&a(&["x", "--rock-variety"])).variety);
        assert!(!Switches::from_args(&a(&["x", "--rock-variety", "--no-rock-variety"])).variety);
        assert!(Switches::from_args(&a(&["x", "--no-rock-variety", "--rock-variety"])).variety);
        assert!(!Switches::from_args(&a(&["x", "--rock-variety", "--no-scan-rocks"])).variety);
        assert_eq!(kind_name(CLIFF_B), "coastal_cliff_04");
        assert_eq!(kind_name(CLIFF), "coastal_cliff_02");
        assert!(is_face_scan(FACE_3) && !is_face_scan(CLIFF_B) && role(CLIFF_B) == Role::Face && role(LAND_ROCKS_B) == Role::Patch);
        assert_eq!(Switches::from_args(&a(&["eo-app", "--no-gg3-rock"])), Switches::OFF);
        assert_eq!(Switches::from_args(&a(&["eo-app", "--no-gg3"])), Switches::OFF);
        assert_eq!(Switches::from_args(&a(&["eo-app", "--no-scan-rocks"])), Switches::OFF);
        assert!(!Switches::from_args(&a(&["x", "--no-surf-rocks"])).surf);
        assert!(!Switches::from_args(&a(&["x", "--no-cliff-dressing"])).cliff);
        assert!(!Switches::from_args(&a(&["x", "--no-scan-riprap"])).riprap);
        assert!(!Switches::from_args(&a(&["x", "--no-rock-geology"])).geology);
    }

    #[test]
    fn claims_cover_only_their_discs() {
        let c = Claims::new(5.0, vec![[10.0, 10.0, 3.0], [-40.0, 7.0, 6.5]]);
        assert!(c.covers(10.0, 10.0) && c.covers(12.9, 10.0) && !c.covers(13.1, 10.0));
        assert!(c.covers(-46.0, 7.0) && !c.covers(-47.0, 7.0) && c.covers(-40.0, 1.0));
        assert!(!c.covers(0.0, 0.0) && !c.covers(100.0, 100.0));
        assert!(!Claims::default().covers(10.0, 10.0));
    }

    #[test]
    fn level_edges_keep_the_error_under_a_pixel() {
        // the edges fall with the error, never rise toward a coarser level
        let e = lod_edges(&[0.0, 0.005, 0.02, 0.4]);
        assert_eq!(e, [100.0, 25.0, 1.25]);
        let e = lod_edges(&[0.0, 0.02, 0.01, 0.08]);
        assert_eq!(e, [25.0, 25.0, 6.25]);
        for (l, edge) in e.iter().enumerate() {
            let err = [0.02f32, 0.01, 0.08][l];
            assert!(2.0 * err * edge <= LOD_PX_ERROR + 1e-6);
        }
    }

    #[test]
    fn frames_turn_onto_frames() {
        let n = |v: [f64; 3]| {
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|c| c / l)
        };
        let f = n([0.0, 0.3, 1.0]);
        let b0 = n([0.0, 1.0, -0.3]);
        let ff = n([1.0, -0.5, 0.2]);
        let mut bb = n([0.4, 1.0, 0.1]);
        let d = ff[0] * bb[0] + ff[1] * bb[1] + ff[2] * bb[2];
        bb = n([bb[0] - d * ff[0], bb[1] - d * ff[1], bb[2] - d * ff[2]]);
        let q = quat_frames(f, b0, ff, bb);
        let close = |a: [f64; 3], b: [f64; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9);
        assert!(close(quat_rotate(q, f), ff), "{:?} {:?}", quat_rotate(q, f), ff);
        assert!(close(quat_rotate(q, b0), bb));
        let qz = quat_axis([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
        assert!(close(quat_rotate(qz, [0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]));
        assert!(close(quat_rotate(quat_mul(qz, qz), [0.0, 0.0, 1.0]), [0.0, 0.0, -1.0]));
    }

    /// With the survey root: the seven scans load, their levels fall in
    /// triangle count toward the plan's targets, the faces turn +z and the
    /// patches lie flat.
    #[test]
    fn the_seven_scans_load_with_their_levels() {
        if eo_farshore::survey::Root::discover().is_none() || !switches().scan {
            eprintln!("scanned rock library: skipped, no survey root");
            return;
        }
        let lib = library().expect("the library loads");
        assert_eq!(lib.kinds.len(), 7);
        for k in &lib.kinds {
            let tris: Vec<usize> = k.mesh.lods.iter().map(|l| l.len() / 3).collect();
            println!("{}: {} source, levels {tris:?}, errors {:?}, edges {:?}, extent {:?}, bed {:?} face {:?} mean {:?} rim {:?}", k.name, k.source_triangles, k.lod_errors, lod_edges(&k.lod_errors), [0, 1, 2].map(|i| k.max[i] - k.min[i]), k.bed_normal, k.face, k.mean_albedo, k.rim);
            assert!(tris.windows(2).all(|w| w[0] >= w[1]));
            // each level within its bound (a level that met its target first is under it),
            // and drawn only where that error is under a pixel
            for (l, e) in k.lod_errors.iter().enumerate() {
                assert!(*e <= LOD_ERRORS[l] * 1.05 + 1e-4, "{} level {l}: error {e} over {}", k.name, LOD_ERRORS[l]);
            }
            let edges = lod_edges(&k.lod_errors);
            for l in 1..4 {
                assert!(2.0 * k.lod_errors[l] * edges[l - 1] <= LOD_PX_ERROR * 1.001, "{} level {l}", k.name);
            }
            assert_eq!(k.rim_dist.len(), k.mesh.positions.len());
            if k.role == Role::Boulder {
                assert!(k.rim_dist.iter().all(|d| *d == RIM_RANGE_M));
            } else {
                assert!(k.rim_dist.iter().any(|d| *d < 0.05) && k.rim_dist.iter().any(|d| *d > 0.5), "{} rim", k.name);
            }
            assert_eq!(k.tex_res, 2048);
            match k.role {
                Role::Face => assert!(k.face[2] < -0.5 && k.face[1] > 0.4, "{} uphill {:?}", k.name, k.face),
                Role::Patch => assert!(k.bed_normal[1] > 0.99, "{} bed {:?}", k.name, k.bed_normal),
                Role::Boulder => assert!(k.rim.is_none()),
            }
        }
    }

    /// With the survey root: the maps are handed over once (the library
    /// forgets them) and a later taker decodes the same bytes again.
    #[test]
    fn maps_are_handed_over_and_read_again_the_same() {
        if eo_farshore::survey::Root::discover().is_none() || !switches().scan {
            eprintln!("scanned rock library: skipped, no survey root");
            return;
        }
        let lib = library().expect("the library loads");
        let k = &lib.kinds[BOULDER as usize];
        let first = k.take_maps().expect("the loaded maps");
        assert!(k.maps.lock().unwrap().is_none(), "the library forgot its copy");
        let again = k.take_maps().expect("the maps decoded again");
        let side = (k.tex_res * k.tex_res * 4) as usize;
        assert!(first.iter().all(|m| m.len() == side));
        assert!(first == again, "the maps read again differ");
    }
}
