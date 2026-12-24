//! Without a device: the finer test's own function run on the processor (wgsl_cpu) over a
//! pyramid made here, and the module's text.
//!
//! Why a dropped box has nothing to show. Depth is reversed (near 1, far 0) and a pyramid texel
//! holds the minimum, the farthest depth, of the pixels under it (occlusion.wgsl). A box is
//! dropped when its nearest corner (the largest depth) is below the minimum over every texel that
//! touches its screen rectangle, so below every pixel of the rectangle. The rectangle is widened
//! by half a pixel on each side and rounded outwards to texels. It is cut to the target, where no
//! pixel exists to be shown. A box with a corner at or behind the eye, or before the near plane,
//! is kept.
use super::*;
use crate::wgsl_cpu::{Shader, V};
use wgpu::naga;

const SCREEN: (usize, usize) = (1920, 1080);

/// The sea cull's view of the recorded frame at SoMa (replay f2-here), by columns.
const VIEW_PROJ: [[f32; 4]; 4] = [
    [1.16884422, -0.0655527413, 2.92256573e-05, -0.245466292],
    [2.41570724e-05, 2.12807012, 1.47260635e-05, -0.123684213],
    [-0.298205703, -0.25676766, 0.000114475828, -0.961482465],
    [-1951.98682, -198.18309, 0.574887514, -628.47998],
];
/// The box's bottom and top there (sea level and the wave margin).
const Y: [f32; 2] = [-8.121661, 7.878339];
/// Its patches within 1500 m that pass the frustum and the shore: x0, z0, x1, z1.
const RECORDED: [[f32; 4]; 33] = [
    [1816.667, -1986.134, 1858.708, -1720.419],
    [1842.708, -1986.134, 1884.750, -1720.419],
    [1816.667, -2333.099, 1858.708, -1970.134],
    [1842.708, -2333.099, 1884.750, -1970.134],
    [1868.750, -2333.099, 1910.792, -1970.134],
    [1894.792, -2333.099, 1967.953, -1970.134],
    [1951.953, -2333.099, 2120.419, -1970.134],
    [1373.958, -2777.312, 1416.000, -2317.099],
    [1400.000, -2777.312, 1442.042, -2317.099],
    [1426.042, -2777.312, 1468.083, -2317.099],
    [1347.917, -2777.312, 1389.958, -2317.099],
    [1452.083, -2777.312, 1494.125, -2317.099],
    [1321.875, -2777.312, 1363.917, -2317.099],
    [1478.125, -2777.312, 1520.167, -2317.099],
    [1295.833, -2777.312, 1337.875, -2317.099],
    [1504.167, -2777.312, 1546.208, -2317.099],
    [1530.208, -2777.312, 1572.250, -2317.099],
    [1556.250, -2777.312, 1598.292, -2317.099],
    [1582.292, -2777.312, 1624.333, -2317.099],
    [1608.333, -2777.312, 1650.375, -2317.099],
    [1634.375, -2777.312, 1676.417, -2317.099],
    [1660.417, -2777.312, 1702.458, -2317.099],
    [1686.458, -2777.312, 1728.500, -2317.099],
    [1712.500, -2777.312, 1754.542, -2317.099],
    [1738.542, -2777.312, 1780.583, -2317.099],
    [1764.583, -2777.312, 1806.625, -2317.099],
    [1790.625, -2777.312, 1832.667, -2317.099],
    [1816.667, -2777.312, 1858.708, -2317.099],
    [1842.708, -2777.312, 1884.750, -2317.099],
    [1868.750, -2777.312, 1910.792, -2317.099],
    [1894.792, -2777.312, 1967.953, -2317.099],
    [1951.953, -2777.312, 2120.419, -2317.099],
    [2104.419, -2777.312, 2370.134, -2317.099],
];

/// The pyramid's reads over two buffers instead of a texture.
const READ: &str = "
const HZB_MARGIN: f32 = 1e-5;
@group(0) @binding(0) var<storage, read> sn_data: array<f32>;
@group(0) @binding(1) var<storage, read> sn_meta: array<u32>;
fn sn_levels() -> u32 { return sn_meta[0]; }
fn sn_dims(level: u32) -> vec2<u32> { return vec2<u32>(sn_meta[1u + 3u * level], sn_meta[2u + 3u * level]); }
fn sn_depth(t: vec2<u32>, level: u32) -> f32 { return sn_data[sn_meta[3u + 3u * level] + t.y * sn_meta[1u + 3u * level] + t.x]; }
";

fn runner(depth: &[f32]) -> Shader {
    let source = format!("{READ}{}", crate::wgsl!("../water_near.wgsl"));
    let s = Shader::new(naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source))));
    // the game's pyramid: 1024 square at level 0 (2 x 2 pixels a texel), 1 past the screen
    let (mut data, mut meta, mut side, mut shift) = (Vec::new(), vec![0u32], 1024usize, 1usize);
    loop {
        let at = data.len();
        for ty in 0..side {
            for tx in 0..side {
                let mut d = 1.0f32;
                if let Some((from, wide)) = meta_of(&meta) {
                    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let V::F(v) = data[from + (2 * ty + y) * wide + 2 * tx + x] else { unreachable!() };
                        d = d.min(v);
                    }
                } else {
                    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (px, py) = (2 * tx + x, 2 * ty + y);
                        if px < SCREEN.0 && py < SCREEN.1 { d = d.min(depth[py * SCREEN.0 + px]); }
                    }
                }
                data.push(V::F(d));
            }
        }
        meta.extend([side as u32, side as u32, at as u32]);
        meta[0] += 1;
        if side == 1 { break; }
        side /= 2;
        shift += 1;
    }
    assert_eq!(shift, meta[0] as usize);
    s.store(&s.global("sn_data"), V::L(data));
    s.store(&s.global("sn_meta"), V::L(meta.into_iter().map(V::U).collect()));
    s
}

/// Where the level made last starts, and its width.
fn meta_of(meta: &[u32]) -> Option<(usize, usize)> {
    (meta[0] > 0).then(|| (meta[meta.len() - 1] as usize, meta[meta.len() - 3] as usize))
}

/// The box's eight corners in clip space over w, as the shader takes them.
fn corners(b: [f32; 4]) -> Option<([f32; 2], [f32; 2], f32)> {
    let (mut lo, mut hi, mut zmax) = ([1e30f32; 2], [-1e30f32; 2], 0.0f32);
    for k in 0..8 {
        let p = [if k & 1 != 0 { b[2] } else { b[0] }, Y[(k >> 1) & 1], if k & 4 != 0 { b[3] } else { b[1] }, 1.0];
        let c: [f32; 4] = std::array::from_fn(|row| (0..4).map(|col| VIEW_PROJ[col][row] * p[col]).sum());
        if c[3] <= 1e-4 { return None; }
        for i in 0..2 {
            lo[i] = lo[i].min(c[i] / c[3]);
            hi[i] = hi[i].max(c[i] / c[3]);
        }
        zmax = zmax.max(c[2] / c[3]);
    }
    Some((lo, hi, zmax))
}

fn hidden(s: &Shader, (lo, hi, zmax): ([f32; 2], [f32; 2], f32)) -> bool {
    let screen = V::vec(&[SCREEN.0 as f32, SCREEN.1 as f32]);
    s.call("sn_rect_hidden", vec![V::vec(&lo), V::vec(&hi), V::F(zmax), screen]) == Some(V::B(true))
}

/// Full resolution: some pixel the rectangle touches would pass the box's nearest depth.
fn shows(depth: &[f32], (lo, hi, zmax): ([f32; 2], [f32; 2], f32)) -> bool {
    let (w, h) = (SCREEN.0 as f32, SCREEN.1 as f32);
    let x = [(lo[0] * 0.5 + 0.5) * w, (hi[0] * 0.5 + 0.5) * w];
    let y = [(0.5 - hi[1] * 0.5) * h, (0.5 - lo[1] * 0.5) * h];
    if x[1] <= 0.0 || x[0] >= w || y[1] <= 0.0 || y[0] >= h { return false; }
    let span = |a: f32, b: f32, n: usize| (a.max(0.0) as usize)..(b.ceil().max(0.0) as usize).min(n);
    span(y[0], y[1], SCREEN.1).any(|py| span(x[0], x[1], SCREEN.0).any(|px| depth[py * SCREEN.0 + px] <= zmax))
}

fn random(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 40) as f32 / (1u64 << 24) as f32
}

#[test]
fn sea_near_fine_never_drops_a_box_the_full_depth_shows() {
    let mut seed = 0x5ea_u64;
    let recorded: Vec<_> = RECORDED.iter().filter_map(|&b| corners(b)).collect();
    assert_eq!(recorded.len(), 33);
    let (mut dropped, mut kept) = (0, 0);
    for scene in 0..3 {
        // near walls everywhere (nearer than every box), holes of sky or far wall in it
        let mut depth = vec![0.011f32; SCREEN.0 * SCREEN.1];
        for _ in 0..[0, 40, 400][scene] {
            let (x, y) = ((random(&mut seed) * 1900.0) as usize, (random(&mut seed) * 1070.0) as usize);
            // in the rows of the recorded boxes for a third of them
            let y = if random(&mut seed) < 0.33 { 390 + y % 60 } else { y };
            let size = 1 + (random(&mut seed) * random(&mut seed) * 9.0) as usize;
            let far = if random(&mut seed) < 0.5 { 0.0 } else { random(&mut seed) * 0.001 };
            for py in y..(y + size).min(SCREEN.1) {
                depth[py * SCREEN.0 + x..py * SCREEN.0 + (x + size).min(SCREEN.0)].fill(far);
            }
        }
        let s = runner(&depth);
        let mut boxes = recorded.clone();
        boxes.extend(std::iter::from_fn(|| {
            let (x, z) = (1000.0 + random(&mut seed) * 1600.0, -3200.0 + random(&mut seed) * 2100.0);
            let (w, d) = (1.0 + random(&mut seed) * 250.0, 1.0 + random(&mut seed) * 250.0);
            Some(corners([x, z, x + w, z + d]))
        }).take(300).flatten());
        for b in boxes {
            if hidden(&s, b) {
                dropped += 1;
                assert!(!shows(&depth, b), "dropped a box the depth shows: {b:?}");
            } else {
                kept += 1;
            }
        }
    }
    assert!(dropped > 100 && kept > 30, "both answers are tried: {dropped} dropped, {kept} kept");
}

/// One far pixel well outside every recorded box, in a block the coarse test reads: the finer
/// test drops the box all the same. One far pixel inside it keeps it.
#[test]
fn sea_near_fine_looks_no_farther_than_the_box_needs() {
    let b = corners(RECORDED[0]).unwrap();
    let px = |v: f32, n: usize| ((v * 0.5 + 0.5) * n as f32) as usize;
    // the box reaches past the right edge: the middle of the part on the screen
    let x = (px(b.0[0], SCREEN.0) + px(b.1[0], SCREEN.0).min(SCREEN.0 - 1)) / 2;
    let (top, bottom) = (SCREEN.1 - px(b.1[1], SCREEN.1), SCREEN.1 - px(b.0[1], SCREEN.1));
    assert!(x < SCREEN.0 && 12 < top && top < bottom && bottom < SCREEN.1);
    let mut depth = vec![0.011f32; SCREEN.0 * SCREEN.1];
    // above the box, inside the coarse test's block of 128 rows (384 to 511)
    depth[(top - 12) * SCREEN.0 + x] = 0.0;
    assert!(!shows(&depth, b));
    assert!(hidden(&runner(&depth), b));
    depth[(top + bottom) / 2 * SCREEN.0 + x] = 0.0;
    assert!(shows(&depth, b));
    assert!(!hidden(&runner(&depth), b));
}

#[test]
fn sea_near_fine_is_off_until_named_and_keeps_what_reaches_the_eye() {
    let [on, off] = SWITCHES.map(str::to_owned);
    assert!(accepts(&on) && accepts(&off));
    assert!(!launched_in(&["--play".into()]));
    assert!(launched_in(&[off.clone(), on.clone()]) && !launched_in(&[on, off]));
    // the corners are taken as `hzb_occluded` takes them, the eye and near planes too
    let (near, occlusion) = (crate::wgsl!("../water_near.wgsl"), crate::wgsl!("../occlusion.wgsl"));
    let corners = |text: &str| text[text.find("    var lo = vec2<f32>(1e30, 1e30);").unwrap()..].split("zmax = max(zmax, ndc.z);").next().unwrap().to_owned();
    assert_eq!(corners(&near), corners(&occlusion));
    assert!(corners(&near).contains("if (c.w <= 1e-4) {\n            return false;"));
    assert!(near.contains("if (zmax >= 1.0) {\n        return false;") && occlusion.contains("const HZB_MARGIN: f32 = 1e-5;"));
    assert!(READ.contains("const HZB_MARGIN: f32 = 1e-5;"));
}

/// The module the game builds passes the shader check.
#[test]
fn sea_near_fine_module_validates() {
    let common = super::super::common_source(false, super::super::ShaderBits { features: u32::MAX, parts: eo_water::switches::ALL, debug: 0.0, optics: false });
    let coarse = format!(
        "{common}\n{}\nstruct HzbInfo {{ screen: vec4<f32> }};\n@group(1) @binding(0) var hzb: texture_2d<f32>;\n@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;\n{}\n{COARSE}",
        crate::wgsl!("../water_cull.wgsl"),
        crate::occlusion::OCCLUSION_WGSL
    );
    let text = source(&coarse);
    assert!(text.contains("const SN_NEAR_M: f32 = 1500.0;"));
    crate::cache_visibility_test::validate(&text);
}
