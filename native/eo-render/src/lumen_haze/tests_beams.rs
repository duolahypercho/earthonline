//! (`--lumen-haze`) The sun's beams (beams.rs, beams.wgsl): the shader texts, their bindings, and a
//! processor model of what the froxels and the march each make of a row of beams.

use super::beams::{CLIP, END_M, ENTRIES, NEAR_M, NEW_WEIGHT, STEPS, state_bytes};
use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use wgpu::naga;

fn validate(text: &str) -> (naga::Module, naga::valid::ModuleInfo) {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    (module, info)
}

#[test]
fn each_entry_takes_only_the_bindings_of_its_layout() {
    with_launched(true, || {
        for f in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(f, || {
                let (module, info) = validate(&crate::lit_fog::shader_source());
                for (name, listed) in ENTRIES {
                    let i = module.entry_points.iter().position(|e| e.name == name).expect(name);
                    for (handle, var) in module.global_variables.iter() {
                        let Some(b) = &var.binding else { continue };
                        if !info.get_entry_point(i)[handle].is_empty() {
                            assert!(b.group == 0 && listed.contains(&b.binding), "{name}: binding {}", b.binding);
                        }
                    }
                }
            });
        }
    });
}

#[test]
fn the_resolve_takes_the_march_only_with_the_switch() {
    let raw = crate::wgsl!("../sky_resolve.wgsl");
    assert_eq!(super::beams::resolve(super::resolve(raw.to_string())), raw);
    with_launched(true, || {
        for f in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(f, || {
                let s = crate::sky::resolve_source(&crate::look::look_common_source());
                assert_eq!(s.matches("lhz_air += vec4f(rs_lhz_beams(uv, dist, ray), 0.);").count(), 1);
                validate(&s);
            });
        }
    });
}

#[test]
fn the_images_and_the_buffer_are_half_size() {
    let h = super::beams::image_size([1920, 1080]);
    assert_eq!(h, [960, 540]);
    assert_eq!(state_bytes(h), 32 + 8 * 960 * 540); // 4.1 MB
    assert_eq!(super::beams::bytes(h), 32 * 960 * 540); // 16.6 MB
}

#[test]
fn a_texel_is_two_pixels_up_to_1080_lines_and_the_image_stops_at_540() {
    use super::beams::{factor, image_size};
    for (size, k, image) in [([1920, 1080], 2, [960, 540]), ([2560, 1440], 3, [961, 540]), ([2880, 1620], 3, [961, 540]), ([3840, 2160], 4, [961, 540])] {
        assert_eq!((factor(size[1]), image_size(size)), (k, image), "{size:?}");
    }
    for h in 1..=1080 {
        let w = h * 16 / 9 + 1;
        assert_eq!((factor(h), image_size([w, h])), (2, [w.div_ceil(2), h.div_ceil(2)]));
    }
    // dynamic resolution: every even size the same shape draws inside an image made for the largest
    for full in [[1920u32, 1080], [2560, 1440], [3440, 1440], [3840, 2160], [5120, 2880]] {
        let made = image_size(full);
        for step in 200..=1000 {
            let active = full.map(|n| ((n as f32 * step as f32 / 1000.0).round() as u32 & !1).max(2));
            let k = factor(active[1]);
            let texels = active.map(|n| n.div_ceil(k));
            assert!(texels[0] <= made[0] && texels[1] <= made[1], "{full:?} {active:?}: {texels:?} in {made:?}");
        }
    }
}

/// The card's text cannot be run here: these are the lines that make a factor of 2 what it was.
#[test]
fn at_a_factor_of_two_the_shader_takes_the_same_pixels_and_places() {
    with_launched(true, || {
        let fog = crate::lit_fog::shader_source();
        let resolve = crate::sky::resolve_source(&crate::look::look_common_source());
        for text in [&fog, &resolve] {
            assert!(text.contains("const LHZ_BM_LINES: u32 = 540u;"));
            assert!(text.contains("return select(1. / f32(k), .5, k == 2u);"));
        }
        assert!(fog.contains("return max(2u, (lhz_bm_active().y + LHZ_BM_LINES - 1u) / LHZ_BM_LINES);"));
        assert!(fog.contains("var at = min(gid.xy * k + mid, full - 1u);") && fog.contains("vec2u(i % k, i / k)"));
        // the history is read at the size it was drawn at, whatever dynamic resolution does between frames
        assert!(fog.contains("puv * vec2f(vec2u(lf_state[6], lf_state[7])) * lhz_bm_scale(lf_state[5]) - .5"));
        assert!(fog.contains("lf_state[6] = full.x;") && fog.contains("lf_state[7] = full.y;"));
    });
    // k = 2: the middle pixel is the first, then the other three row by row, as before
    let (k, mid) = (2u32, (2u32 - 1) / 2);
    let order: Vec<_> = std::iter::once([mid, mid]).chain((0..k * k).filter(|&i| i != mid * k + mid).map(|i| [i % k, i / k])).collect();
    assert_eq!(order, [[0, 0], [1, 0], [0, 1], [1, 1]]);
}

#[test]
#[ignore = "requires a graphics card"]
fn the_march_pipelines_build_gpu() {
    let options = crate::GpuOptions::default();
    let ctx = crate::GpuContext::new(crate::GpuContext::create_instance(&options), None, options).expect("a GPU adapter is required");
    with_launched(true, || {
        let module = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("lit_fog.wgsl"), source: wgpu::ShaderSource::Wgsl(crate::lit_fog::shader_source().into()) });
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let beams = super::beams::Beams::new(&ctx.device, &module, [960, 540]);
        assert_eq!(beams.half, [960, 540]);
        assert!(pollster::block_on(scope.pop()).is_none());
    });
}

// ---- the model ----
//
// A dark wall `WALL` m ahead with slits in it, the sun behind it, straight ahead and low, the air
// before it haze of the thickest mist. The wall is tall, so whether a point is lit depends only on
// where the plane of the sun through it meets the wall: its x. A screen row then holds the beams.

const SIGMA: f64 = 1.5425e-3;
const NEAR: f64 = 0.5;
const FAR: f64 = 300.0;
const WALL: f64 = 40.0;
/// tan of half the horizontal view at 1920 x 1080, 60 deg high.
const TAN_X: f64 = 0.577_350_3 * 16.0 / 9.0;
/// (x, width) of the slits, m: a row of trunks' gaps.
const SLITS: [(f64, f64); 5] = [(-2.3, 0.4), (-0.95, 0.3), (0.35, 0.45), (1.45, 0.3), (2.8, 0.4)];

/// A point (x right, y up, z ahead) in the slit wall's shadow or not.
fn lit(x: f64, _y: f64, z: f64) -> f64 {
    if z >= WALL || SLITS.iter().any(|&(c, w)| (x - c).abs() < w / 2.0) { 1.0 } else { 0.0 }
}

fn pixel_tx(px: f64) -> f64 {
    ((px + 0.5) / 1920.0 * 2.0 - 1.0) * TAN_X
}

fn ign(x: f64, y: f64) -> f64 {
    (52.982_918_9 * (0.067_110_56 * x + 0.005_837_15 * y).fract()).fract()
}

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The froxels' share of the sun's light at `z`, the march's being the rest.
fn froxel_share(z: f64, march: bool) -> f64 {
    if march { smooth(NEAR_M as f64, END_M as f64, z) } else { 1.0 }
}

const TAN_Y: f64 = 0.577_350_3;

fn pixel_ty(py: f64) -> f64 {
    (1.0 - (py + 0.5) / 1080.0 * 2.0) * TAN_Y
}

/// The open sky: no shadow anywhere.
fn open(_: f64, _: f64, _: f64) -> f64 {
    1.0
}

type Lit = fn(f64, f64, f64) -> f64;

fn exact(tx: f64, ty: f64, end: f64, lit: Lit) -> f64 {
    let n = 8_000;
    let ds = (end - NEAR) / n as f64;
    (0..n)
        .map(|i| {
            let z = NEAR + (i as f64 + 0.5) * ds;
            SIGMA * lit(z * tx, z * ty, z) * (-SIGMA * (z - NEAR)).exp() * ds
        })
        .sum()
}

/// The froxels' path (lit_fog.wgsl `lf_inject`, `lf_integrate`, sky_resolve.wgsl `rs_lit_fog`): the
/// integrated columns round one picture row at the depth `end`, the mean of the last 16 of 64 frames
/// (a kindness to them: the screen shows one).
struct Froxels {
    first: (i64, i64),
    /// [row][column]
    at_end: Vec<Vec<f64>>,
}

impl Froxels {
    fn new(cols: std::ops::Range<i64>, py: f64, end: f64, march: bool, lit: Lit) -> Self {
        let depth = |s: f64| NEAR * (FAR / NEAR).powf(s / 96.0);
        let read = (end / NEAR).ln() / (FAR / NEAR).ln() * 96.0 - 1.0;
        let top = ((py + 0.5) / 8.0 - 0.5).floor() as i64 - 1;
        let mut at_end = vec![vec![0.0; cols.clone().count()]; 4];
        for (r, out) in at_end.iter_mut().enumerate() {
            let row = top + r as i64;
            let ty = (1.0 - (row as f64 + 0.5) / 135.0 * 2.0) * TAN_Y;
            for (c, col) in cols.clone().enumerate() {
                let tx = ((col as f64 + 0.5) / 240.0 * 2.0 - 1.0) * TAN_X;
                let mut hist = [0.0f64; 96];
                for frame in 0..64 {
                    let (mut l, mut tr) = (0.0, 1.0);
                    let mut integ = [0.0f64; 96];
                    for k in 0..96 {
                        let jit = (ign(col as f64 + k as f64 * 5.588238, row as f64 + k as f64 * 3.1) + frame as f64 * 0.618034).fract();
                        let (z0, z1) = (depth(k as f64), depth(k as f64 + 1.0));
                        let z = z0 + (z1 - z0) * jit;
                        let cur = SIGMA * lit(z * tx, z * ty, z) * froxel_share(z, march);
                        hist[k] = if frame == 0 {
                            cur
                        } else {
                            let (lo, hi) = (cur / crate::lit_fog::CLAMP as f64, cur * crate::lit_fog::CLAMP as f64 + 1e-6);
                            let h = hist[k].clamp(lo, hi);
                            h + (cur - h) * crate::lit_fog::NEW_WEIGHT as f64
                        };
                        let t = (-SIGMA * (z1 - z0)).exp();
                        l += tr * hist[k] * (1.0 - t) / SIGMA;
                        tr *= t;
                        integ[k] = l;
                    }
                    if frame >= 48 {
                        let k = read.clamp(0.0, 95.0);
                        let (i, f) = (k.floor() as usize, k.fract());
                        out[c] += (integ[i] * (1.0 - f) + integ[(i + 1).min(95)] * f) / 16.0;
                    }
                }
            }
        }
        Self { first: (cols.start, top), at_end }
    }

    /// The cubic B-spline over four columns and rows.
    fn pixel(&self, px: f64, py: f64) -> f64 {
        let at = |p: f64| {
            let q = (p + 0.5) / 8.0 - 0.5;
            (q.floor() as i64 - 1, q - q.floor())
        };
        let spline = |f: f64| {
            let (f2, f3) = (f * f, f * f * f);
            [(1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0, (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0, (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0, f3 / 6.0]
        };
        let ((x, fx), (y, fy)) = (at(px), at(py));
        let (wx, wy) = (spline(fx), spline(fy));
        let mut v = 0.0;
        for (r, wr) in wy.iter().enumerate() {
            for (c, wc) in wx.iter().enumerate() {
                v += wr * wc * self.at_end[(y - self.first.1) as usize + r][(x - self.first.0) as usize + c];
            }
        }
        v
    }
}

/// The march's path (beams.wgsl `lhz_bm_march`, `lhz_bm_filter`, `rs_lhz_beams`): the half pixels
/// round one picture row after 64 frames with the eye at rest.
struct March {
    /// pixels to a texel
    k: i64,
    first: (i64, i64),
    /// [row][column]
    rows: Vec<Vec<f64>>,
}

/// A pixel of a picture `s` times 1920 x 1080 in that picture's pixels.
fn at_1080(p: f64, s: f64) -> f64 {
    (p + 0.5) / s - 0.5
}

impl March {
    /// `k` pixels to a texel in a picture `s` times 1920 x 1080; `cols` in texels, `py` in its pixels.
    fn new(k: i64, s: f64, cols: std::ops::Range<i64>, py: f64, surface: f64, lit: Lit) -> Self {
        let n = cols.clone().count();
        let top = ((py + 0.5) / k as f64 - 0.5).floor() as i64;
        // the pixel of a texel a flat depth is marched from (the middle one)
        let mid = (k - 1) / 2;
        let end = surface.clamp(NEAR, END_M as f64);
        let at_u = |u: f64| NEAR + (end - NEAR) * u * u.sqrt();
        // the two rows the resolve reads and one past each for the 3 x 3
        let mut hist = vec![vec![0.0f64; n]; 2];
        for frame in 0..64u32 {
            let raw: Vec<Vec<f64>> = (-1i64..3)
                .map(|r| {
                    let row = top + r;
                    let ty = pixel_ty(at_1080((row * k + mid) as f64, s));
                    cols.clone()
                        .map(|col| {
                            let tx = pixel_tx(at_1080((col * k + mid) as f64, s));
                            let xi = (ign(col as f64, row as f64) + (frame % 64) as f64 * 0.618034).fract();
                            let (mut l, mut tr, mut z0) = (0.0, 1.0, NEAR);
                            for i in 0..STEPS {
                                let z1 = at_u((i + 1) as f64 / STEPS as f64);
                                let z = z0 + (z1 - z0) * xi;
                                let od = SIGMA * (z1 - z0);
                                let len = if od > 1e-4 { (1.0 - (-od).exp()) / SIGMA } else { z1 - z0 };
                                l += SIGMA * lit(z * tx, z * ty, z) * tr * len * (1.0 - froxel_share(z, true));
                                tr *= (-od).exp();
                                z0 = z1;
                            }
                            l
                        })
                        .collect()
                })
                .collect();
            for (r, hist) in hist.iter_mut().enumerate() {
                for i in 0..n {
                    let (mut sum, mut sum2, mut weight) = (0.0, 0.0, 0.0);
                    for (y, row) in raw[r..r + 3].iter().enumerate() {
                        for x in -1i64..=1 {
                            let q = (i as i64 + x).clamp(0, n as i64 - 1) as usize;
                            let w = ((2 - x.abs()) * if y == 1 { 2 } else { 1 }) as f64;
                            sum += w * row[q];
                            sum2 += w * row[q] * row[q];
                            weight += w;
                        }
                    }
                    let mean = sum / weight;
                    hist[i] = if frame == 0 {
                        mean
                    } else {
                        let spread = (sum2 / weight - mean * mean).max(0.0).sqrt() * CLIP as f64;
                        let h = hist[i].clamp((mean - spread).max(0.0), mean + spread);
                        h + (mean - h) * NEW_WEIGHT as f64
                    };
                }
            }
        }
        Self { k, first: (cols.start, top), rows: hist }
    }

    fn pixel(&self, px: f64, py: f64) -> f64 {
        let at = |p: f64| {
            let g = (p + 0.5) / self.k as f64 - 0.5;
            (g.floor() as i64, g - g.floor())
        };
        let ((x, fx), (y, fy)) = (at(px), at(py));
        let row = |r: usize| {
            let k = (x - self.first.0) as usize;
            self.rows[r][k] * (1.0 - fx) + self.rows[r][k + 1] * fx
        };
        assert_eq!(y, self.first.1);
        row(0) * (1.0 - fy) + row(1) * fy
    }
}

/// The light on the beams and in the gaps between them (the pixels `exact` puts over and under its
/// own broad glow, an average over 49 pixels), as (beam - gap) / (beam + gap).
fn contrast(got: &[f64], exact: &[f64], s: usize) -> f64 {
    let half = 24 * s;
    let glow = |i: usize| {
        let (a, b) = (i.saturating_sub(half), (i + half + 1).min(exact.len()));
        exact[a..b].iter().sum::<f64>() / (b - a) as f64
    };
    let high: Vec<f64> = (0..exact.len()).map(|i| exact[i] - glow(i)).collect();
    let rms = (high.iter().map(|v| v * v).sum::<f64>() / high.len() as f64).sqrt();
    let mean = |keep: &dyn Fn(f64) -> bool| {
        let v: Vec<f64> = (half..got.len() - half).filter(|&i| keep(high[i])).map(|i| got[i]).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let (beam, gap) = (mean(&|h| h > 0.5 * rms), mean(&|h| h < -0.5 * rms));
    (beam - gap) / (beam + gap)
}

/// The root mean square of `got - exact` over the mean of `exact`.
fn error(got: &[f64], exact: &[f64]) -> f64 {
    let mean = exact.iter().sum::<f64>() / exact.len() as f64;
    (got.iter().zip(exact).map(|(g, e)| (g - e) * (g - e)).sum::<f64>() / exact.len() as f64).sqrt() / mean
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// One picture row's pixels `px` three ways: exact, the froxels alone, the march with the froxels past
/// it. The picture is `s` times 1920 x 1080, the march `k` pixels to a texel; the froxels are as ever.
fn three(k: i64, s: usize, px: std::ops::Range<u32>, py: f64, surface: f64, lit: Lit) -> [Vec<f64>; 3] {
    let cols = |w: f64| (px.start as f64 / w) as i64 - 3..(px.end as f64 / w) as i64 + 4;
    let s = s as f64;
    let y = at_1080(py, s);
    let froxels = Froxels::new(cols(8.0 * s), y, surface, false, lit);
    let past = Froxels::new(cols(8.0 * s), y, surface, true, lit);
    let march = March::new(k, s, cols(k as f64), py, surface, lit);
    let at = |f: &dyn Fn(f64) -> f64| px.clone().map(|p| f(p as f64)).collect::<Vec<f64>>();
    [
        at(&|p| exact(pixel_tx(at_1080(p, s)), pixel_ty(y), surface, lit)),
        at(&|p| froxels.pixel(at_1080(p, s), y)),
        at(&|p| march.pixel(p, py) + past.pixel(at_1080(p, s), y)),
    ]
}

#[test]
fn the_march_keeps_the_beams_the_froxels_lose() {
    let [truth, old, new] = three(2, 1, 840..1080, 539.0, WALL, lit);
    let (c, c_old, c_new) = (contrast(&truth, &truth, 1), contrast(&old, &truth, 1), contrast(&new, &truth, 1));
    println!("beam/gap (b - g) / (b + g): exact {c:.3}, froxels {c_old:.3}, march {c_new:.3}");
    println!("rms error over the mean: froxels {:.3}, march {:.3}", error(&old, &truth), error(&new, &truth));
    println!("mean light: exact {:.5}, froxels {:.5}, march {:.5}", mean(&truth), mean(&old), mean(&new));
    assert!(c > 0.1, "the scene has beams: {c}");
    // (computed 12-25: exact 0.557, froxels 0.381, march 0.529)
    assert!(c_old < 0.8 * c, "froxels: {c_old} of {c}");
    assert!(c_new > 0.9 * c && c_new < 1.1 * c, "march: {c_new} of {c}");
    assert!((mean(&new) / mean(&truth) - 1.0).abs() < 0.03);
}

// A crown with holes `CROWN` m ahead, the sun behind it `SUN_DEG` to the right of the picture's
// middle (the reference's case: pad/haze/reference/REFERENCE.md).
const CROWN: f64 = 45.0;
const SUN_TAN: f64 = 0.267_949_2; // tan 15 deg

/// One round hole in each 1 m cell of the crown's plane, 0.14 of it open in all.
fn crown(x: f64, y: f64, z: f64) -> f64 {
    if z >= CROWN {
        return 1.0;
    }
    let (u, v) = (x + (CROWN - z) * SUN_TAN, y);
    let hash = |a: f64, b: f64| ((a * 127.1 + b * 311.7).sin() * 43758.5453).rem_euclid(1.0);
    let (cu, cv) = (u.floor(), v.floor());
    for du in -1..=1 {
        for dv in -1..=1 {
            let (i, j) = (cu + du as f64, cv + dv as f64);
            // radii 0.08 to 0.32 m: a mean area of 0.14 of the cell
            let r = 0.08 + 0.24 * hash(i + 0.37, j);
            let (hu, hv) = (i + hash(i, j + 0.71), j + hash(i + 5.3, j + 2.9));
            if (u - hu).powi(2) + (v - hv).powi(2) < r * r {
                return 1.0;
            }
        }
    }
    0.0
}

/// Median and 90th percentile of pixel over the darkest within 2 % of the picture's width, among
/// the pixels more than 2 % over it (the reference's measure), with `behind` added to every pixel.
fn ratios(rows: &[Vec<f64>], behind: f64, s: usize) -> (f64, f64, f64) {
    let reach = 38 * s;
    let mut all = Vec::new();
    let mut n = 0;
    for row in rows {
        for i in reach..row.len() - reach {
            let low = row[i - reach..=i + reach].iter().copied().fold(f64::MAX, f64::min);
            let r = (row[i] + behind) / (low + behind);
            n += 1;
            if r > 1.02 {
                all.push(r);
            }
        }
    }
    all.sort_by(f64::total_cmp);
    let at = |q: f64| if all.is_empty() { 1.0 } else { all[((all.len() - 1) as f64 * q) as usize] };
    (at(0.5), at(0.9), all.len() as f64 / n as f64)
}

/// The median 10 to 90 % width (pixels) of the rises and falls between a row's turning points that
/// span at least a fifth of its range.
fn edge_width(rows: &[Vec<f64>]) -> f64 {
    let mut widths = Vec::new();
    for row in rows {
        let (lo, hi) = row.iter().fold((f64::MAX, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
        let mut start = 0;
        for i in 1..row.len() {
            let turns = i + 1 == row.len() || (row[i + 1] - row[i]) * (row[i] - row[i - 1]) <= 0.0;
            if !turns {
                continue;
            }
            let (a, b) = (row[start], row[i]);
            if (b - a).abs() > 0.2 * (hi - lo) {
                let past = |q: f64| (start..=i).find(|&k| (row[k] - a) / (b - a) >= q).unwrap_or(i);
                widths.push((past(0.9) - past(0.1)) as f64 + 1.0);
            }
            start = i;
        }
    }
    widths.sort_by(f64::total_cmp);
    widths.get(widths.len() / 2).copied().unwrap_or(0.0)
}

/// The reference's crown at 15 degrees from the sun in thick mist: its own ratios beside the
/// reference's 1.5 to 2.5. What stands behind the haze is INFERRED from the reference's darkest
/// crown (30 m of sunlit air reads 9.9 times the shaded air); nothing is tuned to the band.
#[test]
fn the_crowns_rays_beside_the_reference() {
    let mut three_rows: [Vec<Vec<f64>>; 3] = Default::default();
    for k in 0..9 {
        let got = three(2, 1, 820..1100, 400.0 + 34.0 * k as f64, CROWN, crown);
        for (rows, row) in three_rows.iter_mut().zip(got) {
            rows.push(row);
        }
    }
    let phase = |c: f64, g: f64| (1.0 - g * g) / (4.0 * std::f64::consts::PI * (1.0 + g * g - 2.0 * g * c).powf(1.5));
    for deg in [0.0f64, 15.0, 30.0, 60.0, 90.0] {
        let c = deg.to_radians().cos();
        println!("phase at {deg:>2} deg: renderer {:.4}, the reference's HG 0.75 {:.4}", 0.8 * phase(c, 0.78) + 0.2 * phase(c, -0.25), phase(c, 0.75));
    }
    let dark = SIGMA * 30.0 / 8.9;
    let names = ["exact", "froxels", "march"];
    let mut median = [[0.0; 3]; 3];
    for (b, behind) in [dark, 3.0 * dark, 10.0 * dark].into_iter().enumerate() {
        for k in 0..3 {
            let (m, top, over) = ratios(&three_rows[k], behind, 1);
            median[b][k] = m;
            println!("behind x{}: {}: median {m:.2}, strongest tenth {top:.2}, {:.0} % of pixels over 2 %", [1, 3, 10][b], names[k], over * 100.0);
        }
    }
    let widths: Vec<f64> = three_rows.iter().map(|r| edge_width(r)).collect();
    println!("edge width (10-90 %), pixels of 1920: exact {}, froxels {}, march {}", widths[0], widths[1], widths[2]);
    for m in median {
        // near the exact light's ratio (the 3 x 3 tent takes some of it), over the froxels'
        assert!((m[2] - 1.0) > 0.65 * (m[0] - 1.0) && (m[2] - 1.0) < 1.2 * (m[0] - 1.0), "march {} exact {}", m[2], m[0]);
        assert!(m[2] - 1.0 > 1.3 * (m[1] - 1.0), "march {} froxels {}", m[2], m[1]);
    }
}

/// A 3840 x 2160 picture, 4 pixels to a texel: the slit wall and the crown again. A texel covers the
/// angle a half pixel covers at 1920, so the figures should be those of 1920.
#[test]
fn at_four_pixels_to_a_texel_on_3840_the_beams_stay() {
    let dark = SIGMA * 30.0 / 8.9;
    let slits = three(4, 2, 1680..2160, 1079.0, WALL, lit);
    let mut crowns: [Vec<Vec<f64>>; 3] = Default::default();
    for k in 0..9 {
        let got = three(4, 2, 1640..2200, 801.0 + 68.0 * k as f64, CROWN, crown);
        for (rows, row) in crowns.iter_mut().zip(got) {
            rows.push(row);
        }
    }
    let percent = |rows: &[Vec<f64>]| 100.0 * edge_width(rows) / 3840.0;
    let (mut slit, mut tree) = ([0.0; 3], [0.0; 3]);
    for (i, name) in ["exact", "froxels", "march"].into_iter().enumerate() {
        let row = std::slice::from_ref(&slits[i]);
        let (m, top, _) = ratios(row, dark, 2);
        slit[i] = contrast(&slits[i], &slits[0], 2);
        println!("3840 slits: {name}: contrast {:.3}, median {m:.2}, strongest tenth {top:.2}, edge {:.2} % of the width", slit[i], percent(row));
        let (m, top, _) = ratios(&crowns[i], dark, 2);
        tree[i] = m;
        println!("3840 crown: {name}: median {m:.2}, strongest tenth {top:.2}, edge {:.2} % of the width", percent(&crowns[i]));
    }
    assert!(slit[2] > 0.9 * slit[0] && slit[2] < 1.1 * slit[0] && slit[1] < 0.8 * slit[0], "{slit:?}");
    assert!(tree[2] - 1.0 > 0.65 * (tree[0] - 1.0) && tree[2] - 1.0 < 1.2 * (tree[0] - 1.0) && tree[2] - 1.0 > 1.3 * (tree[1] - 1.0), "{tree:?}");
}

/// With no shadow the march and the froxels past it add to what the froxels alone gave.
#[test]
fn nothing_is_counted_twice_or_lost() {
    for surface in [8.0, 40.0, 109.0, 130.0, 160.0, 290.0] {
        let truth = exact(0.0, 0.0, surface, open);
        let near = March::new(2, 1.0, 470..490, 539.0, surface, open).pixel(960.0, 539.0);
        let far = Froxels::new(116..125, 539.0, surface, true, open).pixel(960.0, 539.0);
        let old = Froxels::new(116..125, 539.0, surface, false, open).pixel(960.0, 539.0);
        println!("{surface:>5} m: exact {truth:.6}, froxels alone {old:.6}, march {near:.6} + froxels {far:.6}");
        assert!(((near + far) / old - 1.0).abs() < 0.02, "{surface}: {} of {old}", near + far);
        assert!(((near + far) / truth - 1.0).abs() < 0.02, "{surface}: {} of {truth}", near + far);
    }
}
