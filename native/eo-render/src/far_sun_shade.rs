//! (`--far-sun-shade`, off by default; `--no-far-sun-shade`) The shade of hills and
//! buildings on each other past the sun's shadow cascades. At a low sun a height map of
//! the city (the skyline field's top surface: ground and buildings; the far terrain
//! round it, ground alone, at coarser cells) is swept along the sun: every cell gets the
//! height up to which it lies in shade, and how far off the edge is that casts it, so the
//! edge softens with distance as the sun's disc (0.53 deg) makes it. What stands above
//! that height keeps the sun: towers catch the last light over streets in shade.
//!
//! The map rides at the end of the frame's cluster buffer, which every lit pass binds, and
//! is read by `sky_cloud_transmittance` (the one term all of the sun's direct light takes).
//! Trees cast nothing in it. It is swept on a thread of its own, again once the sun has
//! moved `RESWEEP_DEG`.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--far-sun-shade", "--no-far-sun-shade"];

/// Cells along a side of the city's map (the skyline field's) and of the ring round it.
pub const NEAR_N: usize = 2048;
pub const OUTER_N: usize = 512;
/// The outer map's cell, m: 41 km a side.
pub const OUTER_CELL_M: f64 = 80.0;
/// Words before the maps: see `header`.
const HEAD: usize = 16;
/// Words the map takes at the end of the cluster buffer.
pub const WORDS: usize = HEAD + NEAR_N * NEAR_N + OUTER_N * OUTER_N;
/// The sun's move (deg) after which the maps are swept again.
pub const RESWEEP_DEG: f64 = 0.1;
/// Words written a frame once a sweep is ready (4 MB).
const CHUNK: usize = 1 << 20;

/// The switch on the command line (the last of the two wins).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]))
}

/// Words to add to the cluster buffer.
pub fn extra_words() -> u64 {
    if on() { WORDS as u64 } else { 0 }
}

/// A square height map: `n` cells of `cell` m from `origin` (x, z), row by row in z.
#[derive(Clone)]
pub struct Heights {
    pub origin: [f64; 2],
    pub cell: f64,
    pub n: usize,
    pub y: Vec<f32>,
}

impl Heights {
    fn texel(&self, x: f64, z: f64) -> Option<(usize, usize)> {
        let (ix, iz) = (((x - self.origin[0]) / self.cell).floor(), ((z - self.origin[1]) / self.cell).floor());
        (ix >= 0.0 && iz >= 0.0 && (ix as usize) < self.n && (iz as usize) < self.n).then(|| (ix as usize, iz as usize))
    }
}

/// No shade.
pub const OPEN: f32 = -1000.0;

/// A texel's word: the shade's height in 1/16 m from -200 m, and the caster's distance in 2 m.
pub fn pack(shade_y: f32, dist: f32) -> u32 {
    let h = ((shade_y + 200.0) * 16.0).clamp(0.0, 65535.0) as u32;
    let d = (dist * 0.5).clamp(0.0, 65535.0) as u32;
    h | (d << 16)
}

pub fn unpack(w: u32) -> (f32, f32) {
    ((w & 0xffff) as f32 / 16.0 - 200.0, (w >> 16) as f32 * 2.0)
}

/// Sweep `h` along the sun: `toward` the unit ground direction to it, `tan_alt` of its
/// height over the horizon. Each texel's word holds the shade cast on its column by all
/// that lies sunward of it (its own height left out). `seed` gives the shade already there
/// where a sweep line enters the map.
pub fn sweep(h: &Heights, toward: [f64; 2], tan_alt: f64, seed: impl Fn(f64, f64) -> (f32, f32) + Sync, threads: usize) -> Vec<u32> {
    let n = h.n;
    let out: Vec<AtomicU32> = (0..n * n).map(|_| AtomicU32::new(pack(OPEN, 0.0))).collect();
    let along_x = toward[0].abs() >= toward[1].abs();
    let (major, minor) = if along_x { (toward[0], toward[1]) } else { (toward[1], toward[0]) };
    if major.abs() < 1e-9 {
        return out.into_iter().map(AtomicU32::into_inner).collect();
    }
    // a step away from the sun moves the minor index by `-m`
    let m = minor / major.abs();
    let step = h.cell * (1.0 + m * m).sqrt();
    let drop = (step * tan_alt) as f32;
    let reach = (n as f64 * m.abs()).ceil() as i64 + 1;
    let lines: i64 = n as i64 + 2 * reach;
    let threads = threads.clamp(1, 16) as i64;
    std::thread::scope(|s| {
        for t in 0..threads {
            let (out, seed) = (&out, &seed);
            s.spawn(move || {
                let mut k = -reach + t;
                while k < lines - reach {
                    let mut run: Option<(f32, f32)> = None;
                    for i in 0..n {
                        let b = k - (i as f64 * m).round() as i64;
                        if b < 0 || b >= n as i64 {
                            if run.is_some() {
                                break;
                            }
                            continue;
                        }
                        let a = if major > 0.0 { n - 1 - i } else { i };
                        let (ix, iz) = if along_x { (a, b as usize) } else { (b as usize, a) };
                        let (sy, d) = *run.get_or_insert_with(|| seed(h.origin[0] + (ix as f64 + 0.5) * h.cell, h.origin[1] + (iz as f64 + 0.5) * h.cell));
                        out[iz * n + ix].store(pack(sy, d), Ordering::Relaxed);
                        // what the next cell away from the sun sees
                        let own = h.y[iz * n + ix] - drop;
                        let carried = sy - drop;
                        run = Some(if own >= carried { (own, step as f32) } else { (carried, d + step as f32) });
                    }
                    k += threads;
                }
            });
        }
    });
    out.into_iter().map(AtomicU32::into_inner).collect()
}

/// The share of the sun at height `y` over a texel: 0.5 on the shade's edge, its width the
/// disc's half angle (0.265 deg) times the caster's distance, at least 0.3 m. The caller's height
/// is 1 m over the point's (the shader's), so flat ground does not shade itself.
pub fn visibility(word: u32, y: f32) -> f32 {
    let (s, d) = unpack(word);
    let pen = (d * 0.00463).max(0.3);
    ((y - s) / (2.0 * pen) + 0.5).clamp(0.0, 1.0)
}

/// The two maps for one sun: the outer first, whose shade enters the city's at its edge.
pub fn sweep_both(near: &Heights, outer: &Heights, sun: [f64; 3], threads: usize) -> (Vec<u32>, Vec<u32>) {
    let flat = (sun[0] * sun[0] + sun[2] * sun[2]).sqrt().max(1e-9);
    let toward = [sun[0] / flat, sun[2] / flat];
    let tan_alt = (sun[1] / flat).max(0.001);
    let far = sweep(outer, toward, tan_alt, |_, _| (OPEN, 0.0), threads);
    let close = sweep(near, toward, tan_alt, |x, z| outer.texel(x, z).map_or((OPEN, 0.0), |(i, j)| unpack(far[j * outer.n + i])), threads);
    (close, far)
}

/// The words before the maps.
fn header(near: &Heights, outer: &Heights, sun: [f64; 3]) -> [u32; HEAD] {
    let flat = (sun[0] * sun[0] + sun[2] * sun[2]).sqrt().max(1e-9);
    let f = |v: f64| (v as f32).to_bits();
    let mut h = [0u32; HEAD];
    h[0] = 1;
    h[1] = f(near.origin[0]);
    h[2] = f(near.origin[1]);
    h[3] = f(near.cell);
    h[4] = f(outer.origin[0]);
    h[5] = f(outer.origin[1]);
    h[6] = f(outer.cell);
    h[7] = f(sun[0] / flat);
    h[8] = f(sun[2] / flat);
    h
}

struct State {
    near: Arc<Heights>,
    outer: Arc<Heights>,
    /// The sun the last sweep was asked for.
    asked: Option<[f64; 3]>,
    sweeping: Option<std::thread::JoinHandle<Vec<u32>>>,
    /// A finished sweep being written, and the words written.
    writing: Option<(Vec<u32>, usize)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Give the city's heights and the ring's (eo-app, at load).
pub fn set_heights(near: Heights, outer: Heights) {
    assert_eq!((near.n, outer.n), (NEAR_N, OUTER_N), "--far-sun-shade: the maps' sizes are the shader's");
    *STATE.lock().unwrap() = Some(State { near: Arc::new(near), outer: Arc::new(outer), asked: None, sweeping: None, writing: None });
}

/// Once a frame, with the true sun (unit, toward it): sweep when it has moved, write a
/// finished sweep into the end of `clusters`.
pub(crate) fn pump(queue: &wgpu::Queue, clusters: &wgpu::Buffer, sun: [f64; 3]) {
    if !on() || clusters.size() < WORDS as u64 * 4 {
        return;
    }
    let mut guard = STATE.lock().unwrap();
    let Some(s) = guard.as_mut() else { return };
    if s.sweeping.as_ref().is_some_and(|t| t.is_finished()) {
        if let Some(words) = s.sweeping.take().and_then(|t| t.join().ok()) {
            s.writing = Some((words, 0));
        }
    }
    let base = clusters.size() - WORDS as u64 * 4;
    if let Some((words, at)) = s.writing.as_mut() {
        // the header last, so the first map is read only when whole
        let end = (*at + CHUNK).min(words.len() - HEAD);
        queue.write_buffer(clusters, base + ((HEAD + *at) * 4) as u64, bytemuck::cast_slice(&words[HEAD + *at..HEAD + end]));
        *at = end;
        if end == words.len() - HEAD {
            queue.write_buffer(clusters, base, bytemuck::cast_slice(&words[..HEAD]));
            s.writing = None;
        }
        return;
    }
    let moved = s.asked.is_none_or(|a| (a[0] * sun[0] + a[1] * sun[1] + a[2] * sun[2]).clamp(-1.0, 1.0).acos() > RESWEEP_DEG.to_radians());
    if s.sweeping.is_none() && moved && sun[1] > 0.0 {
        s.asked = Some(sun);
        let (near, outer) = (s.near.clone(), s.outer.clone());
        s.sweeping = Some(std::thread::spawn(move || {
            let t = std::time::Instant::now();
            let (close, far) = sweep_both(&near, &outer, sun, 4);
            let mut words = header(&near, &outer, sun).to_vec();
            words.extend_from_slice(&close);
            words.extend_from_slice(&far);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("far sun shade: swept {NEAR_N}+{OUTER_N} cells square in {:.0} ms", t.elapsed().as_secs_f64() * 1e3));
            words
        }));
    }
}

/// `sky_light_core.wgsl` with the map's read on the sun's one shared term; the text as it
/// was without the switch.
pub fn light_core(src: &str) -> Cow<'_, str> {
    if on() { Cow::Owned(with_shade(src)) } else { Cow::Borrowed(src) }
}

const TERM: &str = "fn sky_cloud_transmittance(world: vec3<f32>) -> f32 {";

fn with_shade(src: &str) -> String {
    assert_eq!(src.matches(TERM).count(), 1, "--far-sun-shade: missing or ambiguous `{TERM}`");
    let renamed = src.replacen(TERM, "fn sky_cloud_only(world: vec3<f32>) -> f32 {", 1);
    let wgsl = one_answer(crate::sun_rule::one_answer_on());
    format!("{renamed}\n{TERM}\n    return sky_cloud_only(world) * sky_far_sun(world);\n}}\nconst FSS_WORDS: u32 = {WORDS}u;\nconst FSS_HEAD: u32 = {HEAD}u;\nconst FSS_NEAR_N: i32 = {NEAR_N};\nconst FSS_OUTER_N: i32 = {OUTER_N};\n{wgsl}")
}

const CITY_TAKE: &str = "        return mix(1.0, fss_map(base + FSS_HEAD, FSS_NEAR_N, c, y), past);";
/// (`--sun-one-answer`) inside the city the far rings hold the same casters: the sweep
/// stands in only past the outer ring.
const CITY_ONE: &str = "        var open = past;
        if (lk_lx_on(LX_BIT_FAR_SHADOWS) && look.lx[9].x > 0.0) {
            let ring = look.lx[4u * u32(look.lx[9].x + 0.5)].w;
            open = past * smoothstep(ring * look.lx[9].z, ring, length(world.xz - look.cam_pos.xz));
        }
        return mix(1.0, fss_map(base + FSS_HEAD, FSS_NEAR_N, c, y), open);";

fn one_answer(on: bool) -> Cow<'static, str> {
    if !on {
        return Cow::Borrowed(WGSL);
    }
    assert_eq!(WGSL.matches(CITY_TAKE).count(), 1, "--sun-one-answer: the sweep's city read moved");
    Cow::Owned(WGSL.replacen(CITY_TAKE, CITY_ONE, 1))
}

const WGSL: &str = r#"
// (`--far-sun-shade`, far_sun_shade.rs) the shade of hills and buildings past the cascades.
fn fss_tap(at: u32, y: f32) -> f32 {
    let w = sky_clusters[at];
    let s = f32(w & 0xffffu) / 16.0 - 200.0;
    let pen = max(f32(w >> 16u) * 2.0 * 0.00463, 0.3);
    return clamp((y - s) / (2.0 * pen) + 0.5, 0.0, 1.0);
}

// The map from word `first`, `n` cells a side, at cell coordinates `c` (inside it), blended.
fn fss_map(first: u32, n: i32, c: vec2<f32>, y: f32) -> f32 {
    let p = c - vec2<f32>(0.5);
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let a = clamp(i, vec2<i32>(0), vec2<i32>(n - 1));
    let b = clamp(i + vec2<i32>(1), vec2<i32>(0), vec2<i32>(n - 1));
    let top = mix(fss_tap(first + u32(a.y * n + a.x), y), fss_tap(first + u32(a.y * n + b.x), y), f.x);
    let low = mix(fss_tap(first + u32(b.y * n + a.x), y), fss_tap(first + u32(b.y * n + b.x), y), f.x);
    return mix(top, low, f.y);
}

// The share of the sun a point past the cascades has; 1 inside them, handed over across
// their last fifth.
fn sky_far_sun(world: vec3<f32>) -> f32 {
    let len = arrayLength(&sky_clusters);
    if (len < FSS_WORDS) {
        return 1.0;
    }
    let base = len - FSS_WORDS;
    if (sky_clusters[base] == 0u) {
        return 1.0;
    }
    let past = smoothstep(0.8 * look.cascade_split.z, look.cascade_split.z, distance(world, look.cam_pos.xyz));
    if (!(past > 0.0)) {
        return 1.0;
    }
    let cell = bitcast<f32>(sky_clusters[base + 3u]);
    // (read 1.5 cells sunward and 1 m up: a wall is not shaded by the roof behind it)
    let toward = vec2<f32>(bitcast<f32>(sky_clusters[base + 7u]), bitcast<f32>(sky_clusters[base + 8u]));
    let y = world.y + 1.0;
    var c = (world.xz + toward * (1.5 * cell) - vec2<f32>(bitcast<f32>(sky_clusters[base + 1u]), bitcast<f32>(sky_clusters[base + 2u]))) / cell;
    if (all(c >= vec2<f32>(0.0)) && all(c < vec2<f32>(f32(FSS_NEAR_N)))) {
        return mix(1.0, fss_map(base + FSS_HEAD, FSS_NEAR_N, c, y), past);
    }
    c = (world.xz - vec2<f32>(bitcast<f32>(sky_clusters[base + 4u]), bitcast<f32>(sky_clusters[base + 5u]))) / bitcast<f32>(sky_clusters[base + 6u]);
    if (all(c >= vec2<f32>(0.0)) && all(c < vec2<f32>(f32(FSS_OUTER_N)))) {
        return mix(1.0, fss_map(base + FSS_HEAD + u32(FSS_NEAR_N * FSS_NEAR_N), FSS_OUTER_N, c, y), past);
    }
    return 1.0;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat ground at 0 with `raise` added, 2 m cells.
    fn land(n: usize, raise: impl Fn(f64, f64) -> f64) -> Heights {
        let cell = 2.0;
        let mut y = vec![0.0f32; n * n];
        for j in 0..n {
            for i in 0..n {
                y[j * n + i] = raise((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell) as f32;
            }
        }
        Heights { origin: [0.0, 0.0], cell, n, y }
    }

    fn run(h: &Heights, az_deg: f64, alt_deg: f64) -> Vec<u32> {
        let (a, e) = (az_deg.to_radians(), alt_deg.to_radians());
        let toward = [a.cos(), a.sin()];
        sweep(h, toward, e.tan(), |_, _| (OPEN, 0.0), 3)
    }

    fn lit(h: &Heights, words: &[u32], x: f64, z: f64, y: f32) -> f32 {
        let (i, j) = h.texel(x, z).unwrap();
        visibility(words[j * h.n + i], y)
    }

    /// A box of 20 m at x 800..820, the sun toward +x: the ground behind it (toward -x) is
    /// in shade for 20 / tan(altitude) metres, along the axes and at a slant.
    #[test]
    fn a_box_casts_its_height_over_the_tangent() {
        let h = land(512, |x, z| if (800.0..820.0).contains(&x) && (400.0..600.0).contains(&z) { 20.0 } else { 0.0 });
        for alt in [5.0f64, 20.0, 1.6] {
            let len = 20.0 / alt.to_radians().tan();
            let w = run(&h, 0.0, alt);
            let back = 800.0 - len * 0.8;
            assert!(lit(&h, &w, back.max(2.0), 500.0, 1.0) < 0.05, "{alt}: inside the shadow");
            if len * 1.2 < 790.0 {
                assert!(lit(&h, &w, 800.0 - len * 1.2 - 4.0, 500.0, 1.0) > 0.95, "{alt}: past the shadow");
            }
            // the sunward side and the box's own top keep the sun; above the shade too
            assert!(lit(&h, &w, 900.0, 500.0, 1.0) > 0.95);
            assert!(lit(&h, &w, back.max(2.0), 500.0, 25.0) > 0.95);
        }
        // 1 deg: 1146 m, longer than what lies behind the box, so all of it is in shade
        let w = run(&h, 0.0, 1.0);
        assert!(lit(&h, &w, 10.0, 500.0, 1.0) < 0.05);
        // a slanted sun (30 deg off the axis) shades along its own line
        let w = run(&h, 30.0, 5.0);
        let (s, c) = 30f64.to_radians().sin_cos();
        assert!(lit(&h, &w, 810.0 - c * 120.0, 500.0 - s * 120.0, 1.0) < 0.05);
        assert!(lit(&h, &w, 810.0 - c * 120.0, 500.0 + s * 120.0 + 150.0, 1.0) > 0.95);
    }

    /// A 100 m ridge across the sun shades the valley behind it and not the ground before it.
    #[test]
    fn a_hill_shades_the_valley_behind() {
        let h = land(512, |x, _| (100.0 - (x - 700.0).abs() * 0.8).max(0.0));
        let w = run(&h, 0.0, 6.0);
        assert!(lit(&h, &w, 400.0, 500.0, 1.0) < 0.05);
        assert!(lit(&h, &w, 900.0, 500.0, 1.0) > 0.95);
        assert!(lit(&h, &w, 700.0, 500.0, 101.0) > 0.95, "the crest keeps the sun");
    }

    /// A high sun on flat ground: no shade anywhere.
    #[test]
    fn noon_leaves_flat_ground_open() {
        let h = land(256, |_, _| 0.0);
        for az in [0.0, 37.0, 135.0, 260.0] {
            let w = run(&h, az, 60.0);
            assert!(w.iter().all(|&w| visibility(w, 1.0) >= 0.99), "{az}");
        }
    }

    /// Without the switch the text is the file's; with it the sun's term takes the map's.
    #[test]
    fn off_is_the_file_and_on_reads_the_map() {
        let text = crate::wgsl!("sky_light_core.wgsl");
        assert!(!on() && light_core(text) == text && extra_words() == 0);
        let with = with_shade(text);
        assert!(with.contains("sky_cloud_only(world) * sky_far_sun(world)") && with.contains("fn sky_far_sun("));
    }

    /// The text with the map's read parses and validates in the look's group.
    #[test]
    fn the_shade_read_validates() {
        let src = format!(
            "{}\n{}\n{}\n@group(1) @binding(0) var<uniform> look: Look;\n",
            crate::look::look_common_source(),
            with_shade(crate::wgsl!("sky_light_core.wgsl")),
            crate::look::LOOK_EXT_WGSL
        );
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    /// (`--sun-one-answer`) the sweep stands down under the far rings, and only there.
    #[test]
    fn validate_the_sweep_under_the_rings() {
        assert_eq!(one_answer(false), WGSL);
        let on = one_answer(true);
        assert!(on.contains(CITY_ONE) && !on.contains(CITY_TAKE));
        let src = format!(
            "{}\n{}\n{}\n@group(1) @binding(0) var<uniform> look: Look;\n",
            crate::look::look_common_source(),
            with_shade(crate::wgsl!("sky_light_core.wgsl")).replacen(WGSL, &on, 1),
            crate::look::LOOK_EXT_WGSL
        );
        let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    /// The time of one sweep of the real sizes (printed; `--nocapture`).
    #[test]
    fn a_sweep_of_the_real_size_is_timed() {
        let near = Heights { origin: [0.0, 0.0], cell: 9.0, n: NEAR_N, y: (0..NEAR_N * NEAR_N).map(|i| ((i * 7919) % 40) as f32).collect() };
        let outer = Heights { origin: [-10_000.0, -10_000.0], cell: OUTER_CELL_M, n: OUTER_N, y: vec![5.0; OUTER_N * OUTER_N] };
        let t = std::time::Instant::now();
        let (close, far) = sweep_both(&near, &outer, [0.8, 0.02, 0.6], 4);
        println!("sweep {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        assert_eq!((close.len(), far.len()), (NEAR_N * NEAR_N, OUTER_N * OUTER_N));
    }
}
