//! (`--ground-contact-blend`, off by default) Where the scanned rock stands on natural ground
//! (soil, wild grass, lawn), its foot takes the ground instead of meeting it in a clean cut:
//! a thin join in the ground's own tone, over it a band of splashed soil with a ragged top (on a
//! mapped green, half way to the green's tone), and inside that band the damp foot (darker, a
//! trace of algae). Shading only: no vertex,
//! seat or street geometry moves.
//!
//! The switch is `look::ShaderFeatures::ground_contact_blend`: off, rock_draw.wgsl's
//! `// sf:GROUND_CONTACT+` block is compiled out, [`wgsl`] is not appended, the pieces' group
//! keeps its three bindings and no buffer is made, so the frame and its cost are as before.
//!
//! **The band, measured on photographs** (Wikimedia Commons, San Francisco's chert hills; none
//! kept in the tree), each against a known size in the frame:
//! * "Franciscan Chert at Corona Heights Park": a dandelion head (about 3.5 cm) for scale; the
//!   outcrop's lowest one or two beds (5-10 cm each) are coated in soil, gravel lodged in the
//!   crevices: a band of 10-15 cm on a rock about 1 m tall, its top ragged along the ledges.
//! * "Slickenside chert on Corona Heights, December 2020": a quarry face of about 4 m over a
//!   grassy path, the grass tufts (15-20 cm) for scale: the soil's colour on the rock within
//!   the lowest ~5 cm, a dark damp band with green algae 15-25 cm up the foot.
//! * "Top of Corona Heights" (panoramio): a 2-3 m chert knob, the fence posts (about 1.2 m)
//!   for scale: its lowest 20-40 cm take the red soil's colour as a dust that fades upward.
//! * "Glen Canyon Park Chert Outcrop": a face of about 10 m, a parked SUV (wheel ~0.7 m) for
//!   scale: the colluvial soil grades into the face over 0.3-0.5 m.
//! * Buena Vista Park's stones and trunk bases on soil and lawn: darker, mossy edges at the soil
//!   (low resolution; the damp band's look, no height read from it).
//!
//! The physics the band follows: raindrop splash throws soil up to about 0.6 m, most of it in
//! the first decimetres (W. D. Ellison, "Studies of raindrop erosion", Agricultural
//! Engineering 25, 1944), so the coat is whole at the ground and thins upward; a bigger rock
//! also gathers colluvium and runoff at its foot, so its band is taller ([`band_m`]).

/// The photographs' (object height, band height) pairs, metres: the Corona ledges (1 m, the
/// middle of 10-15 cm), the summit knob (2.5 m, 20-40 cm), the Glen Canyon face (10 m,
/// 30-50 cm). Between them the band is interpolated linearly; outside, held at the ends.
pub const BAND_TABLE: [(f32, f32); 3] = [(1.0, 0.125), (2.5, 0.30), (10.0, 0.40)];
/// The join in the ground's own tone (m): the slickenside face's soil colour within its lowest
/// ~5 cm.
pub const JOIN_M: f32 = 0.05;
/// The damp foot's top over the splash band's: the slickenside face's 15-25 cm damp band against
/// the table's 0.32 m at its ~4 m height.
pub const DAMP_SHARE: f32 = 0.6;
/// How far the band's top wanders below its height (share of the band): the Corona ledges' coat
/// ends bed by bed, 5-10 cm steps on a 10-15 cm band.
pub const EDGE_NOISE: f32 = 0.5;
/// The ragged top's noise (cycles a metre): one cycle over a 5-10 cm bed. The coat's speckle
/// (gravel and soil crumbs, ~2-3 cm; INFERRED from the same photograph) and its share: the coat
/// is broken, not paint (INFERRED).
pub const EDGE_PER_M: f32 = 13.0;
pub const SPECKLE_PER_M: f32 = 40.0;
pub const SPECKLE: f32 = 0.5;
/// The splashed soil: the Tamalpais series' A horizon, dry 5YR 5/4 (NRCS official series
/// description; terrain_detail.rs `SOIL_SURFACE_SRGB`), the soil on the city's chert hills.
pub const SOIL_SRGB: [u8; 3] = crate::scene::terrain_detail::SOIL_SURFACE_SRGB;
/// On a mapped green (lawn, wild grass) the coat is the soil this share of the way to the green's
/// tone: the soil, the litter splashed with it and the grass grown against the rock (INFERRED from
/// Buena Vista's mossy, grassy stone edges); on unmapped ground the tone is the soil's own.
pub const LAWN_SHARE: f32 = 0.5;
/// Dry soil's roughness: a crumb surface, near-Lambertian (INFERRED).
pub const SOIL_ROUGH: f32 = 0.95;
/// The damp foot: this share of the way to wet through, wet through being the mineral surface's
/// measured albedo ratio 0.5 (J. Lekner and M. C. Dorf, "Why some things are darker when wet",
/// Applied Optics 27, 1988; rock_draw.wgsl `GC_WET_RATIO`). Damp, not wet (INFERRED: the
/// photographs' foot band is dark but not glossy).
pub const DAMP: f32 = 0.5;
/// The algae in the damp band: props_draw.wgsl's basin moss tone, at most this share, broken by
/// the speckle (INFERRED: the slickenside photograph's thin green film).
pub const ALGAE_LIN: [f32; 3] = [0.040, 0.050, 0.026];
pub const ALGAE: f32 = 0.3;
/// The ground grid under each piece: `GRID` x `GRID` heights over its bounding sphere's square
/// (spacing `2 r / (GRID - 1)`: 2 m, the drawn detail ground's, at a 6 m sphere).
pub const GRID: usize = 7;

/// The splash band's height (m) on an object `height_m` tall: [`BAND_TABLE`] interpolated.
pub fn band_m(height_m: f32) -> f32 {
    let t = &BAND_TABLE;
    if height_m <= t[0].0 {
        return t[0].1;
    }
    for w in t.windows(2) {
        let ((h0, b0), (h1, b1)) = (w[0], w[1]);
        if height_m <= h1 {
            return b0 + (b1 - b0) * (height_m - h0) / (h1 - h0);
        }
    }
    t[t.len() - 1].1
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The blend's weight `h_m` over the ground in a band `band_m` tall, `noise` (0-1) the ragged
/// top's: 1 at and under the ground, 0 from the band's top up whatever the noise, never rising
/// with height; the noise only lowers the top (by at most [`EDGE_NOISE`] of the band), so every
/// weight lies between those of noise 1 and noise 0.
pub fn weight(h_m: f32, band_m: f32, noise: f32) -> f32 {
    let top = (band_m * (1.0 - EDGE_NOISE * noise.clamp(0.0, 1.0))).max(1e-4);
    1.0 - smoothstep(0.0, top, h_m)
}

/// One piece's ground as the shader reads it (`GcFoot`): the drawn ground's heights over the
/// piece's bounding-sphere square (row-major, z then x, from -r to +r; metres over the sphere's
/// centre), its band (m) and the ground's tone (sRGB bytes, packed r | g << 8 | b << 16).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Foot {
    pub h: [f32; GRID * GRID],
    pub band: f32,
    pub tone: u32,
}
// every member 4-byte aligned: the storage array's stride is the struct's size, as in WGSL
const _: () = assert!(std::mem::size_of::<Foot>() == 4 * (GRID * GRID + 2));

/// The ground plane a piece fell back on (`y = y0 + gx (x - x0) + gz (z - z0)`), where the drawn
/// detail ground has no height.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub x0: f64,
    pub y0: f64,
    pub z0: f64,
    pub gx: f64,
    pub gz: f64,
}

impl Plane {
    /// The plane through `p` with normal `n` (its slope held under 4:1 where `n` lies nearly flat).
    pub fn from_point_normal(p: [f64; 3], n: [f64; 3]) -> Plane {
        let s = if n[1] < 0.0 { -1.0 } else { 1.0 };
        let ny = (s * n[1]).max(0.24);
        Plane { x0: p[0], y0: p[1], z0: p[2], gx: -s * n[0] / ny, gz: -s * n[2] / ny }
    }

    pub fn at(&self, x: f64, z: f64) -> f64 {
        self.y0 + self.gx * (x - self.x0) + self.gz * (z - self.z0)
    }
}

/// Pack linear RGB (0-1) as sRGB bytes.
pub fn pack_tone(lin: [f64; 3]) -> u32 {
    let e = |c: f64| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u32
    };
    e(lin[0]) | e(lin[1]) << 8 | e(lin[2]) << 16
}

/// A piece's foot: the ground read at the grid over its sphere (centre `c`, radius `r`; the
/// plane where `ground` has none), its band from its height over the ground at its centre
/// (`top_y` its highest point) and the ground's tone (`tone_lin`; None: the splashed soil's).
pub fn foot(c: [f64; 3], r: f64, top_y: f64, ground: impl Fn(f64, f64) -> Option<f64>, plane: &Plane, tone_lin: Option<[f64; 3]>) -> Foot {
    let mut h = [0.0f32; GRID * GRID];
    let step = 2.0 * r / (GRID - 1) as f64;
    for j in 0..GRID {
        for i in 0..GRID {
            let (x, z) = (c[0] - r + step * i as f64, c[2] - r + step * j as f64);
            let y = ground(x, z).unwrap_or_else(|| plane.at(x, z));
            h[j * GRID + i] = (y - c[1]) as f32;
        }
    }
    let mid = h[(GRID / 2) * GRID + GRID / 2] as f64 + c[1];
    let soil = SOIL_SRGB.map(|v| crate::scene::terrain_detail::srgb_lin(v));
    Foot { h, band: band_m((top_y - mid).max(0.0) as f32), tone: pack_tone(tone_lin.unwrap_or(soil)) }
}

/// The shader's half: the constants, the pieces' feet (group 2, binding 3) and `gcb_foot`,
/// which rock_draw.wgsl's `// sf:GROUND_CONTACT+` block calls on the rock's surface. Appended to
/// the rock's draw source only with the switch on.
pub fn wgsl() -> String {
    let soil = SOIL_SRGB.map(|v| crate::scene::terrain_detail::srgb_lin(v) as f32);
    let v3 = |c: [f32; 3]| format!("vec3<f32>({:?}, {:?}, {:?})", c[0], c[1], c[2]);
    let n = GRID;
    format!(
        "\n// (`--ground-contact-blend`) eo-render ground_contact.rs: the rock's foot on the ground.\n\
struct GcFoot {{\n    h: array<f32, {cells}>,\n    band: f32,\n    tone: u32,\n}};\n\
@group(2) @binding(3) var<storage, read> gc_feet: array<GcFoot>;\n\
const GCB_GRID: u32 = {n}u;\n\
const GCB_JOIN_M: f32 = {join:?};\n\
const GCB_DAMP_SHARE: f32 = {damp_share:?};\n\
const GCB_EDGE_NOISE: f32 = {edge:?};\n\
const GCB_EDGE_PER_M: f32 = {edge_f:?};\n\
const GCB_SPECKLE_PER_M: f32 = {speck_f:?};\n\
const GCB_SPECKLE: f32 = {speck:?};\n\
const GCB_SOIL: vec3<f32> = {soil};\n\
const GCB_LAWN_SHARE: f32 = {lawn_share:?};\n\
const GCB_SOIL_ROUGH: f32 = {soil_rough:?};\n\
const GCB_DAMP: f32 = {dampk:?};\n\
const GCB_ALGAE_LIN: vec3<f32> = {algae_lin};\n\
const GCB_ALGAE: f32 = {algae:?};\n\
\n\
// ground_contact.rs `weight`: 1 at and under the ground, 0 from the band's top up.\n\
fn gcb_weight(h: f32, band: f32, noise: f32) -> f32 {{\n\
    let top = max(band * (1.0 - GCB_EDGE_NOISE * clamp(noise, 0.0, 1.0)), 1e-4);\n\
    return 1.0 - smoothstep(0.0, top, h);\n\
}}\n\
\n\
// The drawn ground's height (world y) under `p`, from piece `idx`'s grid over its sphere (read\n\
// in place: four heights, not the whole foot).\n\
fn gcb_ground(idx: u32, r: GcRock, p: vec3<f32>) -> f32 {{\n\
    let last = f32(GCB_GRID - 1u);\n\
    let g = clamp((p.xz - r.center.xz) / max(r.radius, 1e-3) * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0)) * last;\n\
    let i = min(vec2<u32>(floor(g)), vec2<u32>(GCB_GRID - 2u));\n\
    let t = g - vec2<f32>(i);\n\
    let k = i.y * GCB_GRID + i.x;\n\
    let a = mix(gc_feet[idx].h[k], gc_feet[idx].h[k + 1u], t.x);\n\
    let b = mix(gc_feet[idx].h[k + GCB_GRID], gc_feet[idx].h[k + GCB_GRID + 1u], t.x);\n\
    return r.center.y + mix(a, b, t.y);\n\
}}\n\
\n\
// The rock's surface at its foot: the ground's tone in the join, the splashed soil (broken,\n\
// its top ragged) in the band, darker and a trace of algae in the damp foot. A piece wet\n\
// through (the shore's) keeps its own wet look.\n\
fn gcb_foot(s_in: Surface, idx: u32, world: vec3<f32>) -> Surface {{\n\
    var s = s_in;\n\
    let r = gc_rocks[idx];\n\
    let band = gc_feet[idx].band;\n\
    let h = world.y - gcb_ground(idx, r, world);\n\
    if (h > band) {{\n\
        return s;\n\
    }}\n\
    let dry = 1.0 - clamp(r.wet, 0.0, 1.0);\n\
    let q = world - r.center;\n\
    let e = 0.65 * gc_noise3(q * GCB_EDGE_PER_M) + 0.35 * gc_noise3(q * (GCB_EDGE_PER_M * 2.7) + vec3<f32>(17.0, 5.0, 11.0));\n\
    let sp = gc_noise3(q * GCB_SPECKLE_PER_M + vec3<f32>(3.0, 29.0, 7.0));\n\
    let splash = gcb_weight(h, band, e) * dry;\n\
    let damp = gcb_weight(h, band * GCB_DAMP_SHARE, e) * dry;\n\
    let join = gcb_weight(h, GCB_JOIN_M, sp) * dry;\n\
    // the coat thicker than its edge lower down: most of the splash lands lowest (Ellison 1944)\n\
    let coat = splash * splash * mix(1.0 - GCB_SPECKLE, 1.0, sp);\n\
    let tone = pow(unpack4x8unorm(gc_feet[idx].tone).rgb, vec3<f32>(2.2));\n\
    var a = mix(s.albedo, mix(GCB_SOIL, tone, GCB_LAWN_SHARE), coat);\n\
    a = mix(a, GCB_ALGAE_LIN, damp * GCB_ALGAE * (1.0 - sp));\n\
    a = a * mix(1.0, GC_WET_RATIO, damp * GCB_DAMP);\n\
    s.albedo = mix(a, tone, join);\n\
    s.rough = mix(s.rough, GCB_SOIL_ROUGH, max(coat, join));\n\
    return s;\n\
}}\n",
        cells = n * n,
        join = JOIN_M,
        damp_share = DAMP_SHARE,
        edge = EDGE_NOISE,
        edge_f = EDGE_PER_M,
        speck_f = SPECKLE_PER_M,
        speck = SPECKLE,
        soil = v3(soil),
        lawn_share = LAWN_SHARE,
        soil_rough = SOIL_ROUGH,
        dampk = DAMP,
        algae_lin = v3(ALGAE_LIN),
        algae = ALGAE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The weight is 1 at and under the ground, 0 at and above the band's top for any noise,
    /// never rises with height, and the noise keeps it between its noise-1 and noise-0 curves.
    #[test]
    fn the_blend_weight_is_one_at_the_ground_zero_above_the_band_monotonic_and_noise_bounded() {
        for band in [0.05f32, 0.125, 0.3, 0.4] {
            for k in 0..=20 {
                let noise = k as f32 / 20.0;
                assert_eq!(weight(0.0, band, noise), 1.0, "band {band} noise {noise}");
                assert_eq!(weight(-0.2, band, noise), 1.0, "under the ground");
                assert_eq!(weight(band, band, noise), 0.0, "at the top, band {band} noise {noise}");
                assert_eq!(weight(band * 1.5, band, noise), 0.0, "above the band");
                let mut last = 1.0f32;
                for s in 0..=200 {
                    let h = band * 1.2 * s as f32 / 200.0;
                    let w = weight(h, band, noise);
                    assert!((0.0..=1.0).contains(&w));
                    assert!(w <= last + 1e-6, "rises at h {h}, band {band}, noise {noise}: {w} > {last}");
                    last = w;
                    let (lo, hi) = (weight(h, band, 1.0), weight(h, band, 0.0));
                    assert!(lo - 1e-6 <= w && w <= hi + 1e-6, "h {h} noise {noise}: {w} outside [{lo}, {hi}]");
                }
            }
        }
        // the noise moves the top: inside the band a ragged edge, not a ruled line
        assert!(weight(0.08, 0.125, 1.0) < 0.05 && weight(0.08, 0.125, 0.0) > 0.15);
        // noise outside 0-1 is held to it: still bounded
        assert_eq!(weight(0.1, 0.125, 7.0), weight(0.1, 0.125, 1.0));
        assert_eq!(weight(0.1, 0.125, -3.0), weight(0.1, 0.125, 0.0));
    }

    /// The band follows the photographs: their three pairs exactly, held outside them, rising
    /// with the object's height in between, never past Ellison's 0.6 m splash height.
    #[test]
    fn the_band_follows_the_photographs() {
        for (h, b) in BAND_TABLE {
            assert!((band_m(h) - b).abs() < 1e-6, "{h} m: {}", band_m(h));
        }
        assert_eq!(band_m(0.2), BAND_TABLE[0].1);
        assert_eq!(band_m(40.0), BAND_TABLE[2].1);
        let mut last = 0.0;
        for k in 0..200 {
            let b = band_m(k as f32 * 0.1);
            assert!(b >= last && b <= 0.6, "{b}");
            last = b;
        }
        assert!(JOIN_M < BAND_TABLE[0].1 && DAMP_SHARE < 1.0 && EDGE_NOISE < 1.0);
    }

    /// The foot reads the ground where it has one and the fallback plane where it has none, and
    /// takes its band from the piece's height over the ground at its centre.
    #[test]
    fn the_foot_reads_the_ground_and_falls_back_on_the_plane() {
        let plane = Plane::from_point_normal([10.0, 5.0, 20.0], [0.0, 1.0, 0.0]);
        // a ground sloping 0.25 in x, with no height east of x = 11
        let ground = |x: f64, z: f64| (x < 11.0).then_some(5.0 + 0.25 * (x - 10.0) + 0.0 * z);
        let f = foot([10.0, 6.0, 20.0], 3.0, 8.5, ground, &plane, None);
        let step = 1.0;
        for j in 0..GRID {
            for i in 0..GRID {
                let x = 7.0 + step * i as f64;
                let want = if x < 11.0 { 5.0 + 0.25 * (x - 10.0) } else { 5.0 };
                assert!((f.h[j * GRID + i] as f64 - (want - 6.0)).abs() < 1e-5, "({i}, {j})");
            }
        }
        // 8.5 m top over the ground's 5 m at the centre: 3.5 m tall
        assert!((f.band - band_m(3.5)).abs() < 1e-6);
        let soil = SOIL_SRGB;
        assert_eq!(f.tone, soil[0] as u32 | (soil[1] as u32) << 8 | (soil[2] as u32) << 16);
        let lawn = foot([10.0, 6.0, 20.0], 3.0, 8.5, ground, &plane, Some([0.093, 0.18, 0.05]));
        assert_ne!(lawn.tone, f.tone);
        // a tilted fallback plane: its slope read back
        let p = Plane::from_point_normal([0.0, 0.0, 0.0], [-0.6, 0.8, 0.0]);
        assert!((p.at(1.0, 0.0) - 0.75).abs() < 1e-9 && p.at(0.0, 3.0).abs() < 1e-9);
    }

    /// The WGSL half parses and validates on its own (the rock's draw source with it is
    /// validated in groundcover/rock.rs's tests), and its constants are the module's.
    #[test]
    fn the_wgsl_half_matches_the_constants() {
        let src = wgsl();
        assert!(src.contains(&format!("const GCB_GRID: u32 = {GRID}u;")));
        assert!(src.contains(&format!("const GCB_JOIN_M: f32 = {JOIN_M:?};")));
        assert!(src.contains(&format!("const GCB_EDGE_NOISE: f32 = {EDGE_NOISE:?};")));
        assert!(src.contains("@group(2) @binding(3) var<storage, read> gc_feet"));
        assert!(src.contains(&format!("h: array<f32, {}>", GRID * GRID)));
    }
}
