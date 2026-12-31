// SPDX-License-Identifier: Apache-2.0
//! Experimental D iris authoring from the registered stock mask and normal.
//! The color response is fitted to the A reference. Original coverage, pupil,
//! sclera and all unrelated material blocks stay byte-identical.
use crate::pack::{self, Original, read, sha};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use texpresso::{Algorithm, Format, Params};

// Identity of the audited extraction record, including package, decoded,
// graph, tool and licence digests. The raw inputs remain local to the owner.
const REGISTRY: &str = "8b4d4a7be87bad7623bea4960d235d59a47e2b9be54231804645a9c31dc64fce";
const GLOBE_CHART: &str = "d81ae2c1565c65a851458abf1318d82c38c8ba0152aa892dd1dcd934a9532f26";
const CONTROL_TILE: &str = "dac65cc0dbcd2f74d190df69ebbc2ef4059b9dadd595e4afbbead1191461cf17";
const CONTROL_ATLAS: &str = "83ede47018fbf5ab7e6a47b6d8cffe1aaefbaa9824ed2b2180b61d3af6033837";
const MAPS: [&str; 3] = ["body.bc3", "body.bc5", "crowd.rgba"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    version: u32,
    pattern: String,
    registry: PathBuf,
    source_cast_sha256: String,
    source_fit_sha256: String,
}

const SIDE: usize = 1024;
const BODY: usize = 2 * SIDE;
const PLANE: usize = 256 * 256 * 4;
const RADII: usize = 725;
const CHANNELS: usize = 4;
type Pixel = [u8; 4];
type Features = [f64; CHANNELS];
type Coefficients = [[f64; 3]; CHANNELS];

fn image(directory: &Path, recipe: &Value, key: &str) -> Result<Vec<Pixel>> {
    let bytes = read(&directory.join(format!("{key}.rgba")), SIDE * SIDE * 4)?;
    ensure!(
        bytes.len() == SIDE * SIDE * 4,
        "wrong source image length {key}"
    );
    let record = &recipe["assets"][key];
    ensure!(
        record["decoded_rgba_sha256"] == sha(&bytes) && record["size_px"] == json!([SIDE, SIDE]),
        "wrong registered pixels {key}"
    );
    Ok(bytes
        .chunks_exact(4)
        .map(|s| [s[0], s[1], s[2], s[3]])
        .collect())
}
fn features(mask: Pixel, normal: Pixel) -> Features {
    [mask[0], mask[1], mask[2], normal[3]].map(f64::from)
}
fn radius(i: usize) -> usize {
    ((i % SIDE) as f64 + 0.5 - SIDE as f64 / 2.).hypot((i / SIDE) as f64 + 0.5 - SIDE as f64 / 2.)
        as usize
}

#[derive(Default, Clone, Copy)]
struct Ring {
    n: usize,
    color: [f64; 3],
    control: Features,
    pattern: Features,
}
fn rings(rgb: &[Pixel], am: &[Pixel], an: &[Pixel], dm: &[Pixel], dn: &[Pixel]) -> Vec<Ring> {
    let mut out = vec![Ring::default(); RADII];
    for i in 0..rgb.len() {
        let ring = &mut out[radius(i)];
        ring.n += 1;
        let a = features(am[i], an[i]);
        let b = features(dm[i], dn[i]);
        for k in 0..3 {
            ring.color[k] += f64::from(rgb[i][k]);
        }
        for k in 0..CHANNELS {
            ring.control[k] += a[k];
            ring.pattern[k] += b[k];
        }
    }
    for ring in &mut out {
        if ring.n == 0 {
            continue;
        }
        let count = ring.n as f64;
        for c in &mut ring.color {
            *c /= count;
        }
        for c in ring.control.iter_mut().chain(&mut ring.pattern) {
            *c /= count;
        }
    }
    out
}
// Fit within-ring RGB deviations, keeping the original measured radial
// response. Every fourth ring is held out for a separate residual check.
fn fit(
    rgb: &[Pixel],
    am: &[Pixel],
    an: &[Pixel],
    rings: &[Ring],
    held_out: bool,
) -> Result<Coefficients> {
    let mut rows = [[0f64; 7]; CHANNELS];
    for i in 0..rgb.len() {
        let r = radius(i);
        if !(132..486).contains(&r) || held_out && r % 4 == 0 {
            continue;
        }
        let f = features(am[i], an[i]);
        let x = std::array::from_fn::<_, CHANNELS, _>(|k| f[k] - rings[r].control[k]);
        for j in 0..CHANNELS {
            for k in 0..CHANNELS {
                rows[j][k] += x[j] * x[k];
            }
            for k in 0..3 {
                rows[j][k + CHANNELS] += x[j] * (f64::from(rgb[i][k]) - rings[r].color[k]);
            }
        }
    }
    for j in 0..CHANNELS {
        let pivot = (j..CHANNELS)
            .max_by(|&a, &b| rows[a][j].abs().total_cmp(&rows[b][j].abs()))
            .unwrap();
        rows.swap(pivot, j);
        let d = rows[j][j];
        ensure!(
            d.is_finite() && d.abs() > 1e-8,
            "insufficient control variance"
        );
        for v in &mut rows[j] {
            *v /= d;
        }
        for k in 0..CHANNELS {
            if k == j {
                continue;
            }
            let d = rows[k][j];
            for col in 0..7 {
                rows[k][col] -= d * rows[j][col];
            }
        }
    }
    Ok(rows.map(|v| [v[4], v[5], v[6]]))
}
fn response(f: Features, center: Features, beta: Coefficients) -> [f64; 3] {
    std::array::from_fn(|j| (0..CHANNELS).map(|k| (f[k] - center[k]) * beta[k][j]).sum())
}
#[derive(Default, Clone, Copy)]
struct Pair {
    n: usize,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}
impl Pair {
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }
    fn corr(self) -> f64 {
        let n = self.n as f64;
        (self.xy - self.x * self.y / n)
            / ((self.xx - self.x * self.x / n) * (self.yy - self.y * self.y / n)).sqrt()
    }
    fn rms(self) -> f64 {
        ((self.xx + self.yy - 2. * self.xy).max(0.) / self.n as f64).sqrt()
    }
}
fn check_control(rgb: &[Pixel], am: &[Pixel], an: &[Pixel], rings: &[Ring]) -> Result<Value> {
    let test = fit(rgb, am, an, rings, true)?;
    let mut residual = [Pair::default(); 3];
    for i in 0..rgb.len() {
        let r = radius(i);
        if !(132..486).contains(&r) || r % 4 != 0 {
            continue;
        }
        let v = response(features(am[i], an[i]), rings[r].control, test);
        for j in 0..3 {
            residual[j].push(f64::from(rgb[i][j]) - rings[r].color[j], v[j]);
        }
    }
    ensure!(
        residual.iter().all(|p| p.corr() > 0.72 && p.rms() < 9.),
        "unmatched control response"
    );
    Ok(
        json!({"held_out_rings":"every fourth radius in [132,486); measured radial means supplied",
              "samples":residual[0].n,"rms_srgb8":residual.map(Pair::rms),"residual_ncc":residual.map(Pair::corr)}),
    )
}
fn byte(v: f64) -> u8 {
    v.round().clamp(0., 255.) as u8
}
fn linear(v: u8) -> f32 {
    let x = f32::from(v) / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn srgb(v: f32) -> u8 {
    byte(f64::from(
        255. * if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        },
    ))
}
fn normal(p: Pixel) -> [f32; 3] {
    let x = f32::from(p[0]) / 127.5 - 1.;
    let y = 1. - f32::from(p[1]) / 127.5;
    [x, y, (1. - x * x - y * y).max(0.).sqrt()]
}
fn unit(v: [f32; 3]) -> [f32; 3] {
    let f = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.map(|x| x / f)
}
fn xy(v: [f32; 3]) -> Pixel {
    let [x, y, _] = unit(v);
    [
        byte(f64::from((x + 1.) * 127.5)),
        byte(f64::from((y + 1.) * 127.5)),
        0,
        255,
    ]
}
fn block(side: usize, x: usize, y: usize) -> usize {
    (BODY * BODY - side * side) * 4 / 3 + ((y / 4) * (side / 4) + x / 4) * 16
}
fn from_tile(bytes: &[u8], format: Format) -> Vec<Pixel> {
    let mut tile = vec![[0; 4]; SIDE * SIDE];
    for y in (0..SIDE).step_by(4) {
        for x in (0..SIDE).step_by(4) {
            let pos = block(BODY, x + SIDE, y);
            for (k, p) in format
                .decompress_block(&bytes[pos..pos + 16])
                .into_iter()
                .enumerate()
            {
                tile[(y + k / 4) * SIDE + x + k % 4] = p;
            }
        }
    }
    tile
}
// Bind the registered A chart even when the caller has already dyed hair
// or changed skin outside the optical region. The final 4x4 body level is
// a shared block, so it is always preserved and excluded from the tile hash.
fn check_control_maps(color: &[u8], normals: &[u8], atlas: &[u8]) -> Result<()> {
    let mut tile = Vec::new();
    for bytes in [color, normals] {
        for level in 0..=8 {
            let side = BODY >> level;
            for y in (0..side / 2).step_by(4) {
                let pos = block(side, side / 2, y);
                tile.extend_from_slice(&bytes[pos..pos + side * 2]);
            }
        }
    }
    ensure!(sha(&tile) == CONTROL_TILE, "unexpected A optical tile");
    let mut globe = Vec::new();
    for plane in atlas.chunks_exact(PLANE) {
        for y in 128..224 {
            let pos = (y * 256 + 128) * 4;
            globe.extend_from_slice(&plane[pos..pos + 96 * 4]);
        }
    }
    ensure!(sha(&globe) == CONTROL_ATLAS, "unexpected A optical atlas");
    Ok(())
}

fn register_control(
    color: &[Pixel],
    normal_map: &[Pixel],
    rgb: &[Pixel],
    an: &[Pixel],
) -> Result<Value> {
    let mut c = [Pair::default(); 3];
    let mut n = [Pair::default(); 2];
    for i in 0..rgb.len() {
        if !(144..471).contains(&radius(i)) {
            continue;
        }
        for j in 0..3 {
            c[j].push(f64::from(rgb[i][j]), f64::from(color[i][j]));
        }
        for j in 0..2 {
            let v = if j == 1 { 255 - an[i][j] } else { an[i][j] };
            n[j].push(f64::from(v), f64::from(normal_map[i][j]));
        }
    }
    ensure!(
        c.iter().all(|p| p.corr() > 0.95) && n.iter().all(|p| p.corr() > 0.99),
        "iris is not the measured A source"
    );
    Ok(
        json!({"rgb_ncc":c.map(Pair::corr),"xy_ncc_after_green_inversion":n.map(Pair::corr),"rgb_rms":c.map(Pair::rms),"xy_rms":n.map(Pair::rms)}),
    )
}

// A and D both supply their actual iris detail. The reference's pupil
// mask preserves the black centre while the measured A profile determines
// radial color. This does not reuse A's directional striations on D.
fn color_field(
    rgb: &[Pixel],
    am: &[Pixel],
    mask: &[Pixel],
    normal_map: &[Pixel],
    rings: &[Ring],
    beta: Coefficients,
) -> Vec<Pixel> {
    let mut out = Vec::with_capacity(rgb.len());
    for i in 0..rgb.len() {
        let ring = rings[radius(i)];
        let center = ring.pattern;
        let value = response(features(mask[i], normal_map[i]), center, beta);
        let coverage = f64::from(am[i][3]) / 255.;
        let mut p = rgb[i];
        for k in 0..3 {
            p[k] = byte(f64::from(p[k]) * (1. - coverage) + (ring.color[k] + value[k]) * coverage);
        }
        out.push(p);
    }
    out
}

fn pixel_deltas(a: &[Pixel], b: &[Pixel], rings: &[Ring]) -> Value {
    let mut pair = [Pair::default(); 3];
    let mut band = [Pair::default(); 3];
    let mut raw = [Pair::default(); 3];
    let mut sum = [0f64; 3];
    let mut sum2 = [0f64; 3];
    for i in 0..a.len() {
        let r = radius(i);
        if !(144..471).contains(&r) {
            continue;
        }
        for k in 0..3 {
            let x = f64::from(a[i][k]);
            let y = f64::from(b[i][k]);
            let mean = rings[r].color[k];
            pair[k].push(x - mean, y - mean);
            raw[k].push(x, y);
            let difference = |slice: &[Pixel]| {
                f64::from(slice[i][k])
                    - [i - 3, i + 3, i - 3 * SIDE, i + 3 * SIDE]
                        .into_iter()
                        .map(|j| f64::from(slice[j][k]))
                        .sum::<f64>()
                        * 0.25
            };
            band[k].push(difference(a), difference(b));
            sum[k] += x;
            sum2[k] += y;
        }
    }
    let samples = raw[0].n as f64;
    json!({"rgb_ncc":raw.map(Pair::corr),"rms_srgb8":raw.map(Pair::rms),"angular_ncc":pair.map(Pair::corr),
           "local_detail_ncc":band.map(Pair::corr),"reference_mean":sum.map(|v|v/samples),"derived_mean":sum2.map(|v|v/samples)})
}

// A block may be re-encoded only when its entire footprint lies in
// the verified annulus. Testing the nearest and farthest corners of the
// bounding rectangle also excludes blocks straddling either centre axis.
fn interior(side: usize, x: usize, y: usize) -> bool {
    let scale = SIDE / side;
    let extent = |start: usize| {
        let a = start.abs_diff(side / 2) * scale;
        let b = (start + 4).abs_diff(side / 2) * scale;
        let near = if start <= side / 2 && start + 4 >= side / 2 {
            0
        } else {
            a.min(b)
        };
        (near, a.max(b))
    };
    let (lo_x, hi_x) = extent(x);
    let (lo_y, hi_y) = extent(y);
    lo_x * lo_x + lo_y * lo_y >= 144 * 144 && hi_x * hi_x + hi_y * hi_y <= 470 * 470
}

fn pack_blocks(
    bytes: &mut [u8],
    format: Format,
    level: usize,
    side: usize,
    tile: &[Pixel],
) -> Result<usize> {
    let whole = BODY >> level;
    ensure!(
        side * 2 == whole && side >= 4,
        "unsupported packing footprint"
    );
    let options = Params {
        algorithm: Algorithm::ClusterFit,
        ..Default::default()
    };
    let mut count = 0;
    for y in (0..side).step_by(4) {
        for x in (0..side).step_by(4) {
            if !interior(side, x, y) {
                continue;
            }
            count += 1;
            let pos = block(whole, x + side, y);
            let samples = std::array::from_fn(|i| tile[(y + i / 4) * side + x + i % 4]);
            let mut compressed = [0; 16];
            format.compress_block_masked(samples, 0xffff, options, &mut compressed);
            if format == Format::Bc3 {
                // The original alpha stores optical coverage. Retain it exactly.
                compressed[..8].copy_from_slice(&bytes[pos..pos + 8]);
            }
            bytes[pos..pos + 16].copy_from_slice(&compressed);
        }
    }
    Ok(count)
}

fn bake(color: &mut [u8], nrm: &mut [u8], image: &[Pixel], normal_src: &[Pixel]) -> Result<Value> {
    // Retain original source precision for reductions. Average linear RGB and
    // signed XYZ independently, then renormalize once per normal output.
    let mut chroma = image
        .iter()
        .map(|p| [linear(p[0]), linear(p[1]), linear(p[2])])
        .collect::<Vec<_>>();
    let mut vector = normal_src.iter().copied().map(normal).collect::<Vec<_>>();
    let mut size = SIDE;
    let mut levels = Vec::new();
    // At 16x16 and below no whole BC block lies inside the annulus.
    // Leaving those levels untouched preserves the mixed pupil and edge.
    for level in 0..=5 {
        let rgb = if level == 0 {
            image.to_vec()
        } else {
            chroma
                .iter()
                .map(|v| [srgb(v[0]), srgb(v[1]), srgb(v[2]), 255])
                .collect()
        };
        let xy_map = if level == 0 {
            normal_src
                .iter()
                .map(|p| [p[0], 255 - p[1], 0, 255])
                .collect()
        } else {
            vector.iter().map(|&v| xy(v)).collect::<Vec<_>>()
        };
        let blocks = pack_blocks(color, Format::Bc3, level, size, &rgb)?;
        ensure!(
            blocks > 0 && pack_blocks(nrm, Format::Bc5, level, size, &xy_map)? == blocks,
            "mismatched optical footprints"
        );
        let mut error = [Pair::default(); 5];
        for y in (0..size).step_by(4) {
            for x in (0..size).step_by(4) {
                if !interior(size, x, y) {
                    continue;
                }
                let pos = block(size * 2, x + size, y);
                let c = Format::Bc3.decompress_block(&color[pos..pos + 16]);
                let n = Format::Bc5.decompress_block(&nrm[pos..pos + 16]);
                for i in 0..16 {
                    let id = (y + i / 4) * size + x + i % 4;
                    for k in 0..3 {
                        error[k].push(f64::from(rgb[id][k]), f64::from(c[i][k]));
                    }
                    for k in 0..2 {
                        error[k + 3].push(f64::from(xy_map[id][k]), f64::from(n[i][k]));
                    }
                }
            }
        }
        levels.push(
            json!({"level":level,"side":size,"blocks":blocks,"rms_rgb_xy":error.map(Pair::rms)}),
        );
        if level == 5 {
            break;
        }
        let half = size / 2;
        let mut next_c = vec![[0.; 3]; half * half];
        let mut next_n = vec![[0.; 3]; half * half];
        for y in 0..half {
            for x in 0..half {
                let t = 2 * (y * size + x);
                for j in [t, t + 1, t + size, t + size + 1] {
                    for k in 0..3 {
                        next_c[y * half + x][k] += chroma[j][k] * 0.25;
                        next_n[y * half + x][k] += vector[j][k] * 0.25;
                    }
                }
            }
        }
        size = half;
        chroma = next_c;
        vector = next_n;
    }
    for level in 6..=9 {
        levels.push(json!({"level":level,"side":SIDE >> level,"blocks":0}));
    }
    Ok(json!(levels))
}

fn atlas_projection(
    atlas: &mut [u8],
    control: &[Pixel],
    target: &[Pixel],
    an: &[Pixel],
    dn: &[Pixel],
) -> Result<Value> {
    // The original 96x96 globe chart has a centred opaque iris. Its color
    // and normal footprints were measured against the registered A source.
    // Project only the interior differential, leaving the edge, pupil,
    // sclera and the original optical material channels untouched.
    ensure!(atlas.len() == 3 * PLANE, "bad ordinary atlas");
    let mut c = [Pair::default(); 3];
    let mut n = [Pair::default(); 2];
    let mut changed = [0usize; 2];
    let mut target_response = [Pair::default(); 3];
    let mut source_response = [Pair::default(); 2];
    for y in 164..188 {
        for x in 164..188 {
            let u = x as f64 + 0.5 - 176.;
            let v = y as f64 + 0.5 - 176.;
            let r = u.hypot(v);
            if !(5.0..11.25).contains(&r) {
                continue;
            }
            let pos = (y * 256 + x) * 4;
            ensure!(
                atlas[pos + 3] == 255
                    && atlas[PLANE + pos + 3] == 255
                    && atlas[PLANE + pos + 2] >= 254,
                "invalid ordinary eye coverage"
            );
            let old = [atlas[pos], atlas[pos + 1], atlas[pos + 2]];
            let old_xy = [atlas[PLANE + pos], atlas[PLANE + pos + 1]];
            let mut base_c = [0f64; 3];
            let mut new_c = [0f64; 3];
            let mut base_n = [0f64; 2];
            let mut new_n = [0f64; 2];
            const SAMPLES: usize = 32;
            for j in 0..SAMPLES {
                for i in 0..SAMPLES {
                    let px = u + (i as f64 + 0.5) / SAMPLES as f64 - 0.5;
                    let py = v + (j as f64 + 0.5) / SAMPLES as f64 - 0.5;
                    let sample = |width: f64| {
                        ((0.5 + py / width) * SIDE as f64) as usize * SIDE
                            + ((0.5 + px / width) * SIDE as f64) as usize
                    };
                    let k = sample(28.0);
                    let h = sample(29.8);
                    for a in 0..3 {
                        base_c[a] += f64::from(control[k][a]);
                        new_c[a] += f64::from(target[k][a]);
                    }
                    base_n[0] += f64::from(an[h][0]);
                    base_n[1] += 255. - f64::from(an[h][1]);
                    new_n[0] += f64::from(dn[h][0]);
                    new_n[1] += 255. - f64::from(dn[h][1]);
                }
            }
            let scale = 1. / (SAMPLES * SAMPLES) as f64;
            for k in 0..3 {
                c[k].push(f64::from(old[k]), base_c[k] * scale);
                atlas[pos + k] = byte(f64::from(old[k]) + (new_c[k] - base_c[k]) * scale);
                target_response[k].push(f64::from(atlas[pos + k]), new_c[k] * scale);
            }
            for k in 0..2 {
                n[k].push(f64::from(old_xy[k]), base_n[k] * scale);
                atlas[PLANE + pos + k] =
                    byte(f64::from(old_xy[k]) + (new_n[k] - base_n[k]) * scale);
                source_response[k].push(f64::from(atlas[PLANE + pos + k]), new_n[k] * scale);
            }
            changed[0] += usize::from(atlas[pos..pos + 3] != old);
            changed[1] += usize::from(atlas[PLANE + pos..PLANE + pos + 2] != old_xy);
            let x = f64::from(atlas[PLANE + pos]) / 127.5 - 1.;
            let y = f64::from(atlas[PLANE + pos + 1]) / 127.5 - 1.;
            atlas[PLANE + pos + 2] = byte(127.5 * (1. + (1. - x * x - y * y).max(0.).sqrt()));
        }
    }
    ensure!(
        c.iter().all(|p| p.corr() > 0.90) && n.iter().all(|p| p.corr() > 0.80),
        "ordinary optical chart failed A registration"
    );
    ensure!(changed.iter().all(|&v| v > 0), "unchanged ordinary chart");
    ensure!(
        target_response.iter().all(|p| p.corr() > 0.95)
            && source_response.iter().all(|p| p.corr() > 0.95),
        "unmatched D chart projection"
    );
    Ok(
        json!({"center":[176,176],"measured_rgb_diameter":28.0,"measured_xy_diameter":29.8,"interior_radius":[5.0,11.25],
        "texels_changed_rgb_xy":changed,"control_ncc_rgb":c.map(Pair::corr),"control_ncc_xy":n.map(Pair::corr),"derived_ncc_rgb":target_response.map(Pair::corr),"derived_ncc_xy":source_response.map(Pair::corr)}),
    )
}

fn check_chart(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() >= 16 && data.starts_with(b"EOH2"),
        "unregistered fitted head"
    );
    let u32at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
    let n = u32at(4);
    let ni = u32at(8);
    let nd = u32at(12);
    ensure!(
        (3..=1_000_000).contains(&n)
            && ni <= 6_000_000
            && ni % 3 == 0
            && nd <= n * 8
            && data.len() == 16 + n * 52 + ni * 4 + nd * 32,
        "invalid fitted head length"
    );
    let mut chart = Vec::new();
    let mut counts = [0usize; 2];
    let mut keys = std::collections::BTreeSet::new();
    let mut geo = vec![None; n];
    for i in 0..n {
        let s = &data[16 + i * 52..16 + i * 52 + 52];
        if s[51] == 0x75 && matches!(s[48], 153 | 155) {
            continue;
        }
        let f = |k: usize| f32::from_le_bytes(s[k..k + 4].try_into().unwrap());
        let uv = [f(24), f(28), f(32), f(36)];
        ensure!(
            uv.iter().all(|&x| (0.0..=1.).contains(&x)),
            "invalid fitted UV"
        );
        let atlas = [uv[2] * 256., uv[3] * 256.];
        if !matches!(s[51], 0x54 | 0x55) {
            ensure!(
                atlas.iter().any(|&x| x < 128. || x >= 224.),
                "non-eye role in the optical chart"
            );
            continue;
        }
        ensure!(
            s[48] == 156 && matches!(s[40], 7 | 8) && s[44..48] == [255, 0, 0, 0],
            "invalid globe role"
        );
        ensure!(
            atlas.iter().all(|&x| (128.0..224.).contains(&x)),
            "globe outside the optical chart"
        );
        let k = (
            s[40],
            (uv[0] * 65535.).round() as u16,
            (uv[1] * 65535.).round() as u16,
        );
        ensure!(keys.insert(k), "duplicate optical key");
        chart.extend_from_slice(&s[24..]);
        geo[i] = Some(s[40]);
        counts[(s[40] - 7) as usize] += 1;
    }
    ensure!(counts == [802, 802], "missing optical vertices");
    let mut triangles = [0usize; 2];
    for i in (16 + n * 52..16 + n * 52 + ni * 4).step_by(12) {
        let ids = [u32at(i), u32at(i + 4), u32at(i + 8)];
        ensure!(ids.iter().all(|&i| i < n), "invalid triangle");
        let joints = ids.map(|i| geo[i]);
        if joints == [None; 3] {
            continue;
        }
        ensure!(
            joints[0].is_some() && joints.iter().all(|j| *j == joints[0]),
            "mixed optical face"
        );
        chart.extend_from_slice(&data[i..i + 12]);
        triangles[(joints[0].unwrap() - 7) as usize] += 1;
    }
    ensure!(triangles == [1536, 1536], "missing optical triangles");
    ensure!(
        sha(&chart) == GLOBE_CHART,
        "unexpected optical UV or topology"
    );
    Ok(())
}

/// Apply only after the other material edits. All checks precede the
/// publication of the staged maps and their provenance.
pub fn apply(base: &Path, request: &Request, original: &mut Original) -> Result<()> {
    ensure!(
        request.version == 1 && request.pattern == "D",
        "unsupported iris request"
    );
    ensure!(
        original.rest["cast_sha256"] == request.source_cast_sha256
            && original.fit_sha256 == request.source_fit_sha256,
        "wrong source cast or fit"
    );
    let path = base.join(&request.registry);
    let bytes = read(&path, 128 << 10)?;
    ensure!(sha(&bytes) == REGISTRY, "unregistered iris extraction");
    let recipe: Value = serde_json::from_slice(&bytes)?;
    let directory = path
        .parent()
        .context("iris registry directory")?
        .join("sources");
    let inputs = &original.proof["inputs"];
    let actor = &original.cast["actors"][0];
    ensure!(
        actor["hero"]["body_res"] == BODY
            && actor["hero"]["res"] == 4096
            && inputs["portrait"]["crowd_maps"] == true
            && inputs["portrait"]["eyes"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
            && inputs["eye_occlusion"]["mesh"] == "eyeshell_lod0_mesh"
            && inputs.get("iris_adaptation").is_none(),
        "unsupported portrait or already adapted iris"
    );
    for (key, record) in [("RGB", "T_Iris001_01_D"), ("AN", "T_Iris_A_N")] {
        for field in ["sha256", "decoded_rgba_sha256", "path"] {
            ensure!(
                recipe["assets"][key][field] == inputs[record][field],
                "unregistered control source {key}"
            );
        }
        for field in ["license", "license_sha256", "license_path"] {
            ensure!(recipe[field] == inputs[record][field], "wrong source terms");
        }
    }
    ensure!(
        recipe["license_sha256"] == inputs["face"]["license_sha256"]
            && recipe["license_path"] == inputs["face"]["license_path"],
        "wrong face license"
    );
    ensure!(
        original.proof["parts"]["head.eom"]["sha256"] == original.target
            && original.rest["source"]["head_identity"] == original.target
            && inputs["identity"]["outputs"][0]["sha256"] == original.target
            && inputs["authored_rest"]["head_sha256"] == original.target,
        "unregistered fitted head"
    );
    check_chart(&original.head)?;
    original.verify_notice(&recipe["license_sha256"])?;
    let staged = |name: &str| -> Result<Vec<u8>> {
        match original.updated.get(name) {
            Some(bytes) => Ok(bytes.clone()),
            None => original.part(name),
        }
    };
    let mut body = staged(MAPS[0])?;
    let mut normals = staged(MAPS[1])?;
    let mut atlas = staged(MAPS[2])?;
    ensure!(
        body.len() == (BODY * BODY * 4 - 16) / 3
            && normals.len() == body.len()
            && atlas.len() == 3 * PLANE,
        "invalid source atlas sizes"
    );
    check_control_maps(&body, &normals, &atlas)?;
    let before = json!({"body.bc3":sha(&body),"body.bc5":sha(&normals),"crowd.rgba":sha(&atlas)});
    let rgb = image(&directory, &recipe, "RGB")?;
    let am = image(&directory, &recipe, "AM")?;
    let an = image(&directory, &recipe, "AN")?;
    let dm = image(&directory, &recipe, "DM")?;
    let dn = image(&directory, &recipe, "DN")?;
    let source_rgb = from_tile(&body, Format::Bc3);
    let source_xy = from_tile(&normals, Format::Bc5);
    let registration = register_control(&source_rgb, &source_xy, &rgb, &an)?;
    let rings = rings(&rgb, &am, &an, &dm, &dn);
    let validation = check_control(&rgb, &am, &an, &rings)?;
    let beta = fit(&rgb, &am, &an, &rings, false)?;
    let target = color_field(&rgb, &am, &dm, &dn, &rings, beta);
    ensure!(
        am.iter()
            .enumerate()
            .all(|(i, p)| p[3] != 0 || radius(i) < 144),
        "reference pupil exceeds protected region"
    );
    let ordinary = atlas_projection(&mut atlas, &rgb, &target, &an, &dn)?;
    let mips = bake(&mut body, &mut normals, &target, &dn)?;
    let actual = from_tile(&body, Format::Bc3);
    let actual_n = from_tile(&normals, Format::Bc5);
    let contrast = pixel_deltas(&source_rgb, &actual, &rings);
    let mut ncc = [Pair::default(); 2];
    let mut retained = [Pair::default(); 2];
    for i in 0..actual.len() {
        ensure!(source_rgb[i][3] == actual[i][3], "altered optical alpha");
        if !(156..458).contains(&radius(i)) {
            continue;
        }
        for k in 0..2 {
            ncc[k].push(f64::from(source_xy[i][k]), f64::from(actual_n[i][k]));
            retained[k].push(
                f64::from(if k == 0 { dn[i][0] } else { 255 - dn[i][1] }),
                f64::from(actual_n[i][k]),
            );
        }
    }
    ensure!(
        retained.iter().all(|p| p.corr() > 0.99),
        "normal detail lost during compression"
    );
    ensure!(
        contrast["local_detail_ncc"]
            .as_array()
            .is_some_and(|v| v.iter().all(|x| x.as_f64().is_some_and(|n| n.abs() < 0.1))),
        "unchanged angular detail"
    );
    let output = json!({"body.bc3":sha(&body),"body.bc5":sha(&normals),"crowd.rgba":sha(&atlas)});
    ensure!(
        MAPS.iter().all(|name| output[*name] != before[*name]),
        "unchanged iris maps"
    );
    let description = inputs["portrait"]["eyes"]
        .as_str()
        .context("source eye description")?;
    let notes = original.proof["changes"]
        .as_str()
        .context("missing source history")?;
    let description = format!(
        "Derived D iris interior with stock D normal and empirical A response. Original pupil, boundaries and mixed mips retained. Base source: {description}"
    );
    let notes = format!(
        "{notes} Earth Online fitted the registered D iris mask and normal to the source A pigment response. The pupil, sclera, optical alpha and coarser mips are preserved."
    );
    let report = json!({
        "version":1,"pattern":"D","control":"A","experimental":true,
        "source_cast_sha256":request.source_cast_sha256,"source_fit_sha256":request.source_fit_sha256,
        "input_head_sha256":original.target,"optical_chart_sha256":GLOBE_CHART,
        "control_tile_sha256":CONTROL_TILE,"control_atlas_sha256":CONTROL_ATLAS,
        "registry_sha256":REGISTRY,"registry":recipe,"cooker_sha256":pack::cooker_sha(),
        "method":"A radial RGB means plus fitted within-ring response to D mask RGB and normal alpha. Negative Y. Only complete BC blocks at radii 144-470 are eligible.",
        "coefficient_order":["mask R","mask G","mask B","normal A"],"coefficients_srgb8":beta,
        "registration":registration,"held_out_control":validation,
        "authored_vs_original":contrast,"normal_ncc_vs_original":ncc.map(Pair::corr),
        "normal_ncc_vs_stock":retained.map(Pair::corr),"ordinary":ordinary,"mips":mips,
        "input_maps_sha256":before,"maps_sha256":output
    });
    original.proof["inputs"]["portrait"]["eyes"] = json!(description);
    original.proof["inputs"]["iris_adaptation"] = report;
    original.proof["changes"] = json!(notes);
    for (name, bytes) in MAPS.into_iter().zip([body, normals, atlas]) {
        original.updated.insert(name.into(), bytes);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normal_y_is_inverted_and_reductions_are_unit_length() {
        let p = [127, 160, 250, 255];
        let n = normal(p);
        assert!(n[1] < 0.);
        assert_eq!(xy(n)[0..2], [127, 95]);
        assert_eq!(xy([0., 0., 0.5])[0..2], [128, 128]);
    }
    #[test]
    fn protects_mixed_blocks_and_coarse_mips() {
        for side in [16, 8, 4] {
            for x in (0..side).step_by(4) {
                for y in (0..side).step_by(4) {
                    assert!(!interior(side, x, y));
                }
            }
        }
        assert!(!interior(SIDE, 512, 512));
        assert!(!interior(SIDE, 512 + 140, 512));
        assert!(!interior(SIDE, 512 + 468, 512));
        assert!(interior(SIDE, 512 + 144, 512));
        assert!(interior(32, 24, 16));
    }
    #[test]
    fn only_interior_blocks_are_written_and_coverage_is_exact() -> Result<()> {
        let side = 32;
        let original = vec![0x55; (BODY * BODY * 4 - 16) / 3];
        let tile = vec![[40, 110, 90, 255]; side * side];
        for format in [Format::Bc3, Format::Bc5] {
            let mut bytes = original.clone();
            assert_eq!(pack_blocks(&mut bytes, format, 5, side, &tile)?, 20);
            let start = block(2 * side, 0, 0);
            let end = start + 4 * side * side;
            assert_eq!(bytes[..start], original[..start]);
            assert_eq!(bytes[end..], original[end..]);
            for y in (0..2 * side).step_by(4) {
                for x in (0..2 * side).step_by(4) {
                    let pos = block(2 * side, x, y);
                    let active = x >= side && y < side && interior(side, x - side, y);
                    let changed = &bytes[pos..pos + 16];
                    if active {
                        assert_ne!(changed, &original[pos..pos + 16]);
                        if format == Format::Bc3 {
                            assert_eq!(changed[..8], original[pos..pos + 8]);
                        }
                    } else {
                        assert_eq!(changed, &original[pos..pos + 16]);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn rejects_unknown_and_missing_request_fields() {
        let request = json!({"version":1,"pattern":"D","registry":"record.json",
               "source_cast_sha256":"a","source_fit_sha256":"b"});
        assert!(serde_json::from_value::<Request>(request.clone()).is_ok());
        let mut extra = request.clone();
        extra["override_license"] = json!(true);
        assert!(serde_json::from_value::<Request>(extra).is_err());
        let mut missing = request;
        missing.as_object_mut().unwrap().remove("source_fit_sha256");
        assert!(serde_json::from_value::<Request>(missing).is_err());
    }
    #[test]
    fn optical_block_offsets_are_exact() {
        for l in 0..=8 {
            let side = BODY >> l;
            let a = block(side, side / 2, 0);
            assert_eq!(a, (BODY * BODY - side * side) * 4 / 3 + side * 2);
            assert!(block(side, side - 1, side / 2 - 1) < block(side, 0, side / 2));
        }
        assert_eq!(block(4, 0, 0) + 16, (BODY * BODY * 4 - 16) / 3);
    }
}
