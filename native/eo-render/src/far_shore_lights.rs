//! (`--far-shore-lights`, off by default) Lights where people live on the far
//! land outside the San Francisco data: the East Bay, southern Marin and the
//! peninsula. Points added to the far lamps' draw (hlod_lights.rs), so they
//! come on with the city's lamps, take its fog, and stand behind the land.
//!
//! Everything here is INFERRED, not mapped. Streets are a jittered rotated
//! grid over the far terrain's own town share (a 1 arc-second DEM guess, the
//! one that paints that land as town); hill roads follow contours; ridges and
//! thick wood stay dark. About one lamp per 64 m cell of full town, which is
//! Oakland's order of magnitude (some 37,000 street lamps). Freeway, bridge
//! and port positions are hand-entered approximate coordinates.

use crate::hlod_lights::FarLamp;
use eo_data::{Frame, NAVD88_TO_GAME_Y};
use eo_farshore::FarTerrain;
use std::sync::Mutex;

/// Records waiting for the far lamps' buffer; `candela` is in city lamps.
static PENDING: Mutex<Vec<FarLamp>> = Mutex::new(Vec::new());

/// Marks a record as a far-shore one (`FarLamp::pad`; 0 for the city's).
pub const MARK: f32 = 1.0;
/// The most lamps the far shore takes.
pub const CAP: usize = 90_000;

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().fold(false, |on, a| match a.as_str() {
            "--far-shore-lights" => true,
            "--no-far-shore-lights" => false,
            _ => on,
        })
    })
}

// Linear colours; scaled to unit luminance in `lamp`. Shares are INFERRED
// from photographs from Twin Peaks (warm orange and white, mostly warm).
const LED_3000: [f32; 3] = [1.45, 0.92, 0.45];
const SODIUM: [f32; 3] = [2.1, 0.78, 0.10];
const LED_4000: [f32; 3] = [1.17, 0.98, 0.76];
const PORT_WHITE: [f32; 3] = [0.98, 1.0, 1.03];
const RED: [f32; 3] = [4.2, 0.12, 0.06];
const HEAD_WHITE: [f32; 3] = [1.08, 0.99, 0.86];

/// Freeways, (lat, lon), approximate.
const ROADS: &[&[(f64, f64)]] = &[
    // I-80: the toll plaza north through Emeryville, Berkeley and Richmond.
    &[(37.8250, -122.3150), (37.8262, -122.2975), (37.8380, -122.2975), (37.8660, -122.3055), (37.8900, -122.3090), (37.9070, -122.3190), (37.9300, -122.3250), (37.9560, -122.3380)],
    // I-580: the interchange east past Lake Merritt.
    &[(37.8262, -122.2900), (37.8270, -122.2700), (37.8130, -122.2540), (37.8000, -122.2350), (37.7870, -122.2100), (37.7720, -122.1800), (37.7500, -122.1550)],
    // I-880: West Oakland, the estuary, south.
    &[(37.8250, -122.2930), (37.8120, -122.3000), (37.8010, -122.2860), (37.7950, -122.2700), (37.7830, -122.2450), (37.7650, -122.2220), (37.7500, -122.2000), (37.7230, -122.1800), (37.6950, -122.1550), (37.6600, -122.1300)],
];
/// The Bay Bridge's east span, (lat, lon, deck height m), approximate.
const EAST_SPAN: &[(f64, f64, f64)] = &[(37.8103, -122.3643, 58.0), (37.8150, -122.3585, 56.0), (37.8185, -122.3500, 48.0), (37.8225, -122.3380, 28.0), (37.8245, -122.3260, 8.0), (37.8250, -122.3150, 5.0)];
/// The east span's tower (lat, lon, height m).
const SAS_TOWER: (f64, f64, f64) = (37.8155, -122.3577, 158.0);
/// Port of Oakland crane rows (lat, lon).
const CRANES: &[(f64, f64)] = &[(37.7975, -122.3300), (37.7968, -122.3215), (37.7962, -122.3130), (37.7955, -122.3040), (37.8105, -122.3220), (37.8118, -122.3140), (37.7930, -122.2890)];

fn hash(a: i64, b: i64, c: u64) -> u64 {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F) ^ c.wrapping_mul(0x1656_67B1_9E37_79F9);
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^ (h >> 32)
}

fn unit(h: u64, k: u32) -> f64 {
    ((h >> (k * 13)) & 8191) as f64 / 8192.0
}

/// San Francisco and Treasure Island: the city's own lamps are there.
pub fn in_the_city(lat: f64, lon: f64) -> bool {
    (37.706..37.835).contains(&lat) && (-122.52..-122.355).contains(&lon)
}

fn lamp(s: f64, h: f64, x: f64, z: f64, y: f64, above: f64, colour: [f32; 3], candela: f64) -> FarLamp {
    let lum = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2];
    FarLamp {
        pos: [(x * s) as f32, (eo_data::groundscale::lift_by(y, h) + above) as f32, (z * s) as f32],
        candela: candela as f32,
        color: colour.map(|c| c / lum),
        pad: MARK,
    }
}

fn street_colour(r: f64) -> [f32; 3] {
    if r < 0.47 { LED_3000 } else if r < 0.77 { SODIUM } else if r < 0.93 { LED_4000 } else { PORT_WHITE }
}

/// East of the Berkeley and Oakland hills' crest, a line by eye from
/// Richmond (37.92, -122.27) to San Leandro (37.74, -122.11).
fn behind_the_ridge((lon, lat): (f64, f64)) -> bool {
    lon > -122.11 - (lat - 37.74) * (0.16 / 0.18)
}

/// The streets and hill roads over the far terrain.
fn streets(t: &FarTerrain, s: f64, hs: f64, out: &mut Vec<FarLamp>) {
    let frame = Frame::sf();
    let cell = t.header.texel_m * 2.0;
    let (x0, z1) = frame.to_plan(-122.56, 37.99);
    let (x1, z0) = frame.to_plan(-122.08, 37.60);
    let (z0, z1) = (z0.min(z1), z0.max(z1));
    let index = |x: f64, z: f64| {
        let i = ((x - t.header.origin_x) / cell).floor();
        let j = ((z - t.header.origin_z) / cell).floor();
        (i >= 0.0 && j >= 0.0 && (i as usize) < t.class_width && (j as usize) < t.class_height).then(|| j as usize * t.class_width + i as usize)
    };
    let dry = |x: f64, z: f64| {
        let y = t.sample_surveyed(x, z);
        let (lon, lat) = frame.to_lonlat(x, z);
        let wet = index(x, z).is_none_or(|k| t.classes[k][1] > 96);
        (!wet && y > t.header.sea_level_y + 0.6 && !in_the_city(lat, lon)).then_some((y, lon))
    };
    // The town: a street grid turned as much of the East Bay's is, a street
    // every 90 m, a lamp every 42 m along it (one in 3780 m2 at full town).
    let turn = 16f64.to_radians();
    let (sn, cs) = turn.sin_cos();
    let corners = [(x0, z0), (x1, z0), (x0, z1), (x1, z1)];
    let us = corners.map(|(x, z)| x * cs + z * sn);
    let vs = corners.map(|(x, z)| -x * sn + z * cs);
    let lo = |a: [f64; 4]| a.into_iter().fold(f64::MAX, f64::min);
    let hi = |a: [f64; 4]| a.into_iter().fold(f64::MIN, f64::max);
    for line in (lo(vs) / 90.0) as i64..=(hi(vs) / 90.0) as i64 {
        for step in (lo(us) / 42.0) as i64..=(hi(us) / 42.0) as i64 {
            let h = hash(line, step, 1);
            // every other street runs the other way, so blocks read both ways
            let (u, v) = (step as f64 * 42.0 + (unit(h, 0) - 0.5) * 34.0, line as f64 * 90.0 + (unit(h, 1) - 0.5) * 24.0);
            let (x, z) = (u * cs - v * sn, u * sn + v * cs);
            if x < x0 || x > x1 || z < z0 || z > z1 {
                continue;
            }
            let Some(k) = index(x, z) else { continue };
            let town = t.classes[k][0] as f64 / 255.0;
            // whole neighbourhoods are brighter or darker than the next
            let block = hash((x / 420.0).floor() as i64, (z / 420.0).floor() as i64, 2);
            // a main road every 540 m each way: closer lit and brighter, so
            // the town shows its lines from far off
            let main = line.rem_euclid(6) == 0 || step.rem_euclid(13) == 0;
            if unit(h, 2) >= town * (0.55 + 0.9 * unit(block, 0)) * if main { 1.6 } else { 1.0 } {
                continue;
            }
            let Some((y, _)) = dry(x, z) else { continue };
            // a few windows and porches low and dim among the street lamps
            let house = !main && unit(h, 3) < 0.25;
            let colour = if house { LED_3000 } else { street_colour(unit(block, 1) * 0.5 + unit(h, 3) * 0.5) };
            out.push(lamp(s, hs, x, z, y, if house { 4.0 } else { 9.0 }, colour, if house { 0.2 } else { (if main { 1.5 } else { 0.7 }) * (2.0 * unit(h, 0) - 1.0).exp2() }));
            // here and there a lit lot, a yard or a ball field: a knot of
            // brighter lights
            let lot = hash((x / 250.0).floor() as i64, (z / 250.0).floor() as i64, 6);
            if unit(h, 1) < 0.08 && unit(lot, 0) < 0.07 {
                let white = if unit(lot, 1) < 0.6 { PORT_WHITE } else { SODIUM };
                for n in 0..4 {
                    let e = hash(n, 0, h);
                    let (px, pz) = (x + (unit(e, 0) - 0.5) * 60.0, z + (unit(e, 1) - 0.5) * 60.0);
                    out.push(lamp(s, hs, px, pz, y, 12.0, white, 1.5 + 3.0 * unit(lot, 2)));
                }
            }
        }
    }
    // The hills: roads that keep a contour, one band every 36 m of height,
    // thinning to nothing at the ridge parks.
    let step = 30.0;
    for j in (z0 / step) as i64..=(z1 / step) as i64 {
        for i in (x0 / step) as i64..=(x1 / step) as i64 {
            let h = hash(i, j, 3);
            let (x, z) = ((i as f64 + unit(h, 0)) * step, (j as f64 + unit(h, 1)) * step);
            let Some(k) = index(x, z) else { continue };
            if t.classes[k][0] > 100 {
                continue; // the town grid has it
            }
            let Some((y, lon)) = dry(x, z) else { continue };
            if behind_the_ridge(frame.to_lonlat(x, z)) {
                continue; // regional parks and the valleys past them: not seen from the city
            }
            let asl = y - NAVD88_TO_GAME_Y;
            if !(25.0..360.0).contains(&asl) || (asl.rem_euclid(36.0) - 18.0).abs() > 2.5 {
                continue;
            }
            let slope = (t.sample_surveyed(x + 40.0, z) - y).hypot(t.sample_surveyed(x, z + 40.0) - y) / 40.0;
            if !(0.04..0.45).contains(&slope) {
                continue;
            }
            let wood = t.classes[k][2] as f64 / 255.0;
            let east = if lon > -122.30 { 0.34 } else { 0.14 };
            let keep = east * (1.0 - 0.7 * wood) * (1.0 - ((asl - 220.0) / 140.0).clamp(0.0, 1.0));
            // stretches of road, not single points: the choice is by 150 m
            let road = hash((x / 150.0).floor() as i64, (z / 150.0).floor() as i64, 4);
            if unit(road, 0) >= keep * 2.0 || unit(h, 2) >= 0.55 {
                continue;
            }
            out.push(lamp(s, hs, x, z, y, 7.0, street_colour(unit(road, 1) * 0.8), 0.35 + 0.45 * unit(h, 3)));
        }
    }
}

/// Walk a polyline at `every` metres: (x, z, unit side vector, t along 0..1 of the segment, segment).
fn walk(points: &[(f64, f64)], every: f64, mut at: impl FnMut(f64, f64, [f64; 2], f64, usize)) {
    for (n, w) in points.windows(2).enumerate() {
        let (a, b) = (w[0], w[1]);
        let (dx, dz) = (b.0 - a.0, b.1 - a.1);
        let len = dx.hypot(dz);
        let count = (len / every) as usize;
        for k in 0..count {
            let t = (k as f64 + 0.5) / count as f64;
            at(a.0 + dx * t, a.1 + dz * t, [-dz / len, dx / len], t, n);
        }
    }
}

/// Freeways as two streams (headlamps one way, tail lamps the other), the
/// east span, the port and a few red beacons.
fn ways(t: &FarTerrain, s: f64, hs: f64, out: &mut Vec<FarLamp>) {
    let frame = Frame::sf();
    let plan = |lat: f64, lon: f64| frame.to_plan(lon, lat);
    let sea = t.header.sea_level_y;
    let ground = |x: f64, z: f64| t.sample_surveyed(x, z).max(sea);
    for (r, road) in ROADS.iter().enumerate() {
        let points: Vec<(f64, f64)> = road.iter().map(|&(lat, lon)| plan(lat, lon)).collect();
        walk(&points, 11.0, |x, z, side, _, n| {
            let h = hash((x * 4.0) as i64, (z * 4.0) as i64, 5 + r as u64 + n as u64);
            for (dir, colour, cd) in [(1.0, HEAD_WHITE, 0.8), (-1.0, RED, 0.22)] {
                if unit(h, (dir > 0.0) as u32) < 0.55 {
                    let off = dir * (9.0 + 9.0 * unit(h, 2));
                    let (px, pz) = (x + side[0] * off, z + side[1] * off);
                    out.push(lamp(s, hs, px, pz, ground(px, pz), 3.0, colour, cd));
                }
            }
            if unit(h, 3) < 0.2 {
                out.push(lamp(s, hs, x, z, ground(x, z), 14.0, SODIUM, 1.6));
            }
        });
    }
    let span: Vec<(f64, f64)> = EAST_SPAN.iter().map(|&(lat, lon, _)| plan(lat, lon)).collect();
    walk(&span, 16.0, |x, z, side, f, n| {
        let deck = sea + EAST_SPAN[n].2 + (EAST_SPAN[n + 1].2 - EAST_SPAN[n].2) * f;
        for (dir, colour, cd) in [(1.0, HEAD_WHITE, 0.6), (-1.0, RED, 0.2)] {
            out.push(lamp(s, hs, x + side[0] * dir * 14.0, z + side[1] * dir * 14.0, deck, 2.0, colour, cd));
        }
        out.push(lamp(s, hs, x, z, deck, 11.0, PORT_WHITE, 0.9));
    });
    let (tx, tz) = plan(SAS_TOWER.0, SAS_TOWER.1);
    out.push(lamp(s, hs, tx, tz, sea + SAS_TOWER.2, 1.0, RED, 1.2));
    for (n, &(lat, lon)) in CRANES.iter().enumerate() {
        let (x, z) = plan(lat, lon);
        let y = ground(x, z);
        for k in 0..28 {
            let h = hash(n as i64, k, 9);
            let (px, pz) = (x + (unit(h, 0) - 0.5) * 420.0, z + (unit(h, 1) - 0.5) * 160.0);
            out.push(lamp(s, hs, px, pz, y, 18.0 + 26.0 * unit(h, 2), if k % 4 == 0 { SODIUM } else { PORT_WHITE }, 2.0 + 3.0 * unit(h, 3)));
        }
        out.push(lamp(s, hs, x, z, y, 76.0, RED, 0.6));
    }
}

/// The far shore's records over `t` at the drawn plan's scale `s` and height
/// scale `hs`; `candela` in city lamps.
pub fn generate(t: &FarTerrain, s: f64, hs: f64) -> Vec<FarLamp> {
    let mut out = Vec::new();
    ways(t, s, hs, &mut out);
    let ways = out.len();
    streets(t, s, hs, &mut out);
    if out.len() > CAP {
        // thin the streets evenly and keep their summed light
        let keep = (CAP - ways) as f64 / (out.len() - ways) as f64;
        let mut at = 0.0;
        let mut kept = out[..ways].to_vec();
        for l in &out[ways..] {
            at += keep;
            if at >= 1.0 {
                at -= 1.0;
                kept.push(FarLamp { candela: (l.candela as f64 / keep) as f32, ..*l });
            }
        }
        out = kept;
    }
    out
}

/// Make the records for the far lamps' buffer (before it is built). `balance`
/// is the white balance the city's lamps take, applied to these too.
pub fn prepare(t: Option<&FarTerrain>, balance: impl Fn([f64; 3]) -> [f64; 3]) {
    if !on() {
        return;
    }
    let Some(t) = t else {
        eprintln!("far-shore-lights: no far terrain, so no lights on it");
        return;
    };
    let mut lamps = generate(t, eo_data::groundscale::scale(), eo_data::groundscale::height_scale());
    for l in &mut lamps {
        l.color = balance(l.color.map(f64::from)).map(|c| c as f32);
    }
    eprintln!("far-shore-lights: {} lamps on the far shore (INFERRED placement)", lamps.len());
    *PENDING.lock().unwrap() = lamps;
}

/// Append the waiting records after the city's, their candela in units of the
/// city's mean lamp.
pub(crate) fn append_to(city: &mut Vec<FarLamp>) {
    let pending = std::mem::take(&mut *PENDING.lock().unwrap());
    if pending.is_empty() || city.is_empty() {
        return;
    }
    let mean = city.iter().map(|l| l.candela as f64).sum::<f64>() / city.len() as f64;
    city.extend(pending.into_iter().map(|l| FarLamp { candela: (l.candela as f64 * mean) as f32, ..l }));
}

/// The far lamps' WGSL with what these records need: no sodium recolour or
/// colour bin for them (they carry their own colours), and a depth at the far
/// layer's past the camera's far plane instead of a clip.
pub fn patch(src: &str) -> String {
    let sodium = "if (lu_u01(seed ^ 1640531535u) < 0.3) {";
    let tint = "lu_tint(seed, units)";
    let end = "    return out;\n}\n\n@fragment\nfn far_lamp_fs";
    assert!(src.contains(sodium) && src.contains(tint) && src.contains(end), "far lamps' WGSL changed under --far-shore-lights");
    src.replace(sodium, "if (l.pad < 0.5 && lu_u01(seed ^ 1640531535u) < 0.3) {")
        .replace(tint, "lu_tint(seed, units && l.pad < 0.5)")
        .replace(end, "    if (l.pad > 0.5) {\n        out.clip.z = max(out.clip.z, 1e-9); // DEPTH_K\n    }\n    return out;\n}\n\n@fragment\nfn far_lamp_fs")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_shore_lights_leave_san_francisco_alone() {
        assert!(in_the_city(37.7749, -122.4194), "City Hall");
        assert!(in_the_city(37.8235, -122.3707), "Treasure Island");
        assert!(!in_the_city(37.8044, -122.2712), "Oakland");
        assert!(!in_the_city(37.6879, -122.4702), "Daly City");
    }

    #[test]
    fn far_shore_lights_patch_the_far_lamps_shader() {
        let out = patch(&crate::hlod_lights::shader_source());
        assert!(out.contains("l.pad < 0.5 && lu_u01") && out.contains("out.clip.z = max(out.clip.z, 1e-9)"));
        let m = wgpu::naga::front::wgsl::parse_str(&out).unwrap();
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&m).unwrap();
    }

    #[test]
    fn far_shore_lights_append_in_city_lamp_units() {
        let one = FarLamp { pos: [0.0; 3], candela: 1000.0, color: [1.0; 3], pad: 0.0 };
        *PENDING.lock().unwrap() = vec![FarLamp { candela: 0.5, pad: MARK, ..one }];
        let mut city = vec![one, one];
        append_to(&mut city);
        assert_eq!((city.len(), city[2].candela, city[2].pad), (3, 500.0, MARK));
    }
}
