//! The sun bounce (eo-render `--sun-bounce`, surfaces_ao_sun.wgsl): the
//! sun's first bounce off the sunlit walls round a point, gathered from the
//! far sun shadow map as a reflective shadow map (Dachsbacher and
//! Stamminger, "Reflective Shadow Maps", I3D 2005).
//!
//! Each texel of an orthographic sun depth map is the first surface the sun
//! meets in a beam of the texel's cross-section `a` (square metres across
//! the beam). Whatever its orientation, that surface takes the key's
//! irradiance on a plane facing the sun, `E_n`, over `a`; a Lambertian
//! surface of albedo `rho` has the radiance `rho E_n cos_s / pi` (cos_s
//! between its normal and the sun) over its area `a / cos_s`, so a point P
//! with normal n at a distance d receives from it
//!
//! ```text
//!     dE = rho E_n a cos_x cos_p / (pi d^2)
//! ```
//!
//! (cos_x at the surface toward P, cos_p at P toward the surface).
//!
//! What the rig already stands for is left as it is. Its ground lobe stands
//! for the sunlit street below (and the ambient volume's ground bounce puts
//! the sunlit ground's own exitance in its place where it is baked), and with
//! the volume the buildings that hide the sky are lit at the ground lobe's
//! radiance (`hemi_ground / pi`, ambient.wgsl `AMB_OCCLUDER`). What no term
//! has is a sunlit wall: a facade across the street from a sunlit one, a
//! canyon's lower floors under its sunlit upper floors, a column beside a
//! sunlit wall. So the gather takes walls only (the ground and roofs, normals
//! within `GROUND_COS` of up, are the ground bounce's), and each sunlit wall
//! sample adds its radiance less the stand-in's in its direction:
//!
//! ```text
//!     dE = (rho E_n - hemi_ground / cos_s) a cos_x cos_p / (pi d^2),  at least 0
//! ```
//!
//! The colour is the key's (warm at a low sun) times the walls' albedo. The
//! map holds no visibility between P and the wall; the cosines and the
//! falloff keep what leaks through a building small (a wall behind one faces
//! P across a block at least).
//!
//! The walls' albedo is `WALL_ALBEDO` for every wall unless eo-render's
//! `--bounce-color` is on. With it the far map's ring 1 keeps a second layer,
//! each texel's diffuse albedo as its caster draws it (the paper's flux
//! layer, `Phi = rho E_n a`, holds the same thing with the key factored out,
//! the key being one colour over the map). Each sample then sends
//! `rho_x E_n - hemi_ground / cos_s` (`contribution_of`, `gather_coloured`):
//! a sunlit pastel front tints the shade across the street with its own
//! colour, and a wall of `WALL_ALBEDO` sends exactly what it sent before. A
//! far box's facade is its paint over the opaque share and the pane over the
//! glazed share (`facade_albedo`, `PANE_ALBEDO`); a texel whose albedo the
//! caster cannot tell (a textured material) keeps `WALL_ALBEDO`.
//!
//! The gather takes `SAMPLES` texels on a disc of `REACH_M` (`RADIUS_M`
//! without eo-render's `--sun-bounce-reach`) round P's own texel in light
//! space, sample i at radius `R u^2` (u its stratum,
//! jittered), on a golden-angle spiral turned per pixel: dense near P where
//! the falloff is steep. Each stands for `area` (the inverse of the sample
//! density: 4 pi r^1.5 R^0.5 / N), so the sum is an unbiased estimate of the
//! integral over the disc; the distance is held to at least the sample's own
//! area's square root, so no sample stands for more than about a steradian.
//!
//! Near P the screen-space bounce (surfaces_ao.wgsl, `AO_RADIUS_M`) gathers
//! the surfaces it can see with their own colours and true visibility; a
//! sample nearer than that radius is weighted down by `d^2 / R_ss^2`, the
//! share the screen-space pass leaves (its own falloff is 1 - d^2 / R_ss^2).

use crate::math::*;

/// Samples a point gathers (24 at half resolution: the frame's temporal
/// resolve takes the rest of the noise).
pub const SAMPLES: u32 = 24;
/// Samples a point gathers a frame where the screen-space gather's history
/// (`--screen-gi`, `screen_gi::HISTORY_WEIGHT`) holds the result: its mean
/// over about 19 frames takes the rest, each frame's disc turned anew.
pub const SAMPLES_WITH_HISTORY: u32 = 12;
/// The gather's radius in light space, metres: a street's width and a
/// canyon's lower floors (the falloff leaves a surface at 32 m about a
/// tenth of one at 10 m).
pub const RADIUS_M: f64 = 32.0;
/// The gather's radius with eo-render's `--sun-bounce-reach` (on by default;
/// `--no-sun-bounce-reach` keeps `RADIUS_M`), metres in light space. A wall
/// across the street from P lies `D sin(alt) + h cos(alt)` from P's texel in
/// light space (D the street's width between the fronts, h the height up the
/// wall, alt the sun's altitude): at a noon sun of 65 degrees over a 25 m
/// street (Mission, Market, Van Ness and the South of Market's arterials
/// have 25 to 38 m between their fronts) the wall starts 23 m out, so a
/// 32 m disc reached its lowest 22 m only, with a few of its samples. At
/// 64 m the disc reaches such a wall 90 m up, and the falloff leaves what
/// lies past it a few per cent (measured at Mission and 3rd at noon: the
/// shaded street's light rose 23% at 64 m, 4% more at 128 m).
pub const REACH_M: f64 = 64.0;
/// The screen-space bounce's radius (surfaces_ao.wgsl `AO_RADIUS_M`): the
/// near field it leaves to this gather by `d^2 / R^2`.
pub const SCREEN_SPACE_RADIUS_M: f64 = 4.0;
/// The least squared distance a sample is taken at (m^2).
pub const MIN_DIST2_M2: f64 = 0.25;
/// A surface is the ground or a roof (left to the ground bounce) when its
/// normal is within this of straight up (cos), else a wall.
pub const GROUND_COS: f64 = 0.7;
/// The walls' albedo (linear sRGB). INFERRED from the reference sheet:
/// weathered concrete, stucco and painted brick fronts 0.25-0.35 (LBNL
/// measurements, US EPA 2012), their reflectance rising toward the red;
/// a luminance of 0.28.
pub const WALL_ALBEDO: Rgb = [0.31, 0.28, 0.24];
/// (`--bounce-color`) A window's diffuse albedo as the far box draws it at a
/// distance (eo-render far_box.wgsl, hlod_draw.wgsl): the room seen through
/// the pane, `ROOM_ALBEDO` (hlod_bake.rs `GLASS_ROOM`), and in a share of
/// the panes a light blind or net curtain behind it, `BLIND_ALBEDO` (a white
/// textile of reflectance about 0.6 behind clear double glazing of visible
/// transmittance about 0.8, through twice; NFRC centre-of-glass data, as
/// far_box.wgsl cites), drawn in `BLIND_SHARE` of a home's windows on
/// average (far_box.wgsl `FB_BLIND_SHARE_HOME` x 0.675, its mean once a
/// window is under a pixel). The pane's own 8 % reflection is specular: it
/// sends the sun one way, not diffusely, so it is left out here.
pub const ROOM_ALBEDO: Rgb = [0.022, 0.026, 0.030];
pub const BLIND_ALBEDO: Rgb = [0.36, 0.35, 0.33];
pub const BLIND_SHARE: f64 = 0.45 * 0.675;
pub const PANE_ALBEDO: Rgb = [
    ROOM_ALBEDO[0] + (BLIND_ALBEDO[0] - ROOM_ALBEDO[0]) * BLIND_SHARE,
    ROOM_ALBEDO[1] + (BLIND_ALBEDO[1] - ROOM_ALBEDO[1]) * BLIND_SHARE,
    ROOM_ALBEDO[2] + (BLIND_ALBEDO[2] - ROOM_ALBEDO[2]) * BLIND_SHARE,
];
/// A sample's surface is refused when its normal turns from the sun past
/// this (cos): a broken normal at a building's edge in the map.
pub const MIN_SUN_COS: f64 = 0.05;
/// The shader's normals come from the map's depth a metre either way along
/// its x and y: a step along the beam steeper than this many times the
/// baseline (a surface within 2.4 degrees of edge-on to the sun) is a
/// roof's edge dropping to the street, no surface, and is refused. The
/// ground under a 3-degree sun stands at 19 times its baseline.
pub const MAX_SLOPE: f64 = 24.0;
/// The golden angle (radians), the spiral's step.
pub const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;

/// Sample `i` of `n` on a disc of `radius` metres (`REACH_M` or `RADIUS_M`;
/// jitter `j` in 0..1, the spiral turned by `rot` radians): its offset in
/// light space (metres, along the map's x and y) and the area it stands for
/// (m^2).
pub fn sample(i: u32, n: u32, j: f64, rot: f64, radius: f64) -> ([f64; 2], f64) {
    let u = (i as f64 + j) / n as f64;
    let r = radius * u * u;
    let a = i as f64 * GOLDEN_ANGLE + rot;
    let area = 4.0 * std::f64::consts::PI * r.powf(1.5) * radius.sqrt() / n as f64;
    ([r * a.cos(), r * a.sin()], area)
}

/// One sample's irradiance at `p` (normal `n`) from the sunlit surface at
/// `x` (normal `nx`) standing for `area` under the key `key` (irradiance
/// facing the sun): the wall's radiance less the rig's stand-in for it
/// (`stand_in`, the ground lobe), rho E_n - stand_in / cos_s, at least 0,
/// x a cos_x cos_p / (pi d^2) x the near-field share. Nothing from the
/// ground and roofs (the ground bounce's) or a surface turned from the sun.
pub fn contribution(p: [f64; 3], n: [f64; 3], x: [f64; 3], nx: [f64; 3], to_sun: [f64; 3], area: f64, key: Rgb, stand_in: Rgb) -> Rgb {
    contribution_of(p, n, x, nx, to_sun, area, key, stand_in, WALL_ALBEDO)
}

/// (`--bounce-color`) `contribution` from a sunlit surface of its own albedo
/// `albedo` (linear): rho_x E_n - stand_in / cos_s, at least 0, x the same
/// factor. `WALL_ALBEDO` gives `contribution` exactly.
#[allow(clippy::too_many_arguments)]
pub fn contribution_of(p: [f64; 3], n: [f64; 3], x: [f64; 3], nx: [f64; 3], to_sun: [f64; 3], area: f64, key: Rgb, stand_in: Rgb, albedo: Rgb) -> Rgb {
    let d = [x[0] - p[0], x[1] - p[1], x[2] - p[2]];
    let d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let cs = dot3(nx, to_sun);
    if d2 < 1e-8 || cs < MIN_SUN_COS || nx[1] > GROUND_COS {
        return [0.0; 3];
    }
    let dist = d2.sqrt();
    let dir = [d[0] / dist, d[1] / dist, d[2] / dist];
    let cp = dot3(n, dir);
    let cx = -dot3(nx, dir);
    if cp <= 0.0 || cx <= 0.0 {
        return [0.0; 3];
    }
    let near = (d2 / (SCREEN_SPACE_RADIUS_M * SCREEN_SPACE_RADIUS_M)).min(1.0);
    let k = cp * cx * area * near / (std::f64::consts::PI * d2.max(area).max(MIN_DIST2_M2));
    [0, 1, 2].map(|c| (albedo[c] * key[c] - stand_in[c] / cs).max(0.0) * k)
}

/// (`--bounce-color`) A far box's facade as one diffuse albedo (eo-render
/// far_box.rs, the far map's albedo layer): the wall's paint `wall` over the
/// opaque share and `PANE_ALBEDO` over the glazed share `glazed` (the
/// window's width over the bay times its height over the storey, the far
/// box's own shares), each linear.
pub fn facade_albedo(wall: Rgb, glazed: f64) -> Rgb {
    let g = glazed.clamp(0.0, 1.0);
    [0, 1, 2].map(|c| wall[c] * (1.0 - g) + PANE_ALBEDO[c] * g)
}

/// The CPU reference of the shader's gather at `p` (normal `n`) over a disc
/// of `radius` metres, its irradiance under the key `key` with the stand-in
/// `stand_in`: `surface(q)`
/// is the first surface the sun meets through the light-space point `q`
/// (metres along `basis[0]` and `basis[1]` from P's own), its position and
/// normal, or None.
#[allow(clippy::too_many_arguments)]
pub fn gather(p: [f64; 3], n: [f64; 3], to_sun: [f64; 3], basis: [[f64; 3]; 2], key: Rgb, stand_in: Rgb, j: f64, rot: f64, radius: f64, surface: impl Fn([f64; 3]) -> Option<([f64; 3], [f64; 3])>) -> Rgb {
    gather_coloured(p, n, to_sun, basis, key, stand_in, j, rot, radius, |q| surface(q).map(|(x, nx)| (x, nx, WALL_ALBEDO)))
}

/// (`--bounce-color`) `gather` where `surface(q)` also gives the surface's
/// own albedo (the far map's albedo layer at the sample's texel).
#[allow(clippy::too_many_arguments)]
pub fn gather_coloured(p: [f64; 3], n: [f64; 3], to_sun: [f64; 3], basis: [[f64; 3]; 2], key: Rgb, stand_in: Rgb, j: f64, rot: f64, radius: f64, surface: impl Fn([f64; 3]) -> Option<([f64; 3], [f64; 3], Rgb)>) -> Rgb {
    let mut e = [0.0; 3];
    for i in 0..SAMPLES {
        let (o, area) = sample(i, SAMPLES, j, rot, radius);
        let q = [0, 1, 2].map(|c| p[c] + basis[0][c] * o[0] + basis[1][c] * o[1]);
        if let Some((x, nx, albedo)) = surface(q) {
            let c = contribution_of(p, n, x, nx, to_sun, area, key, stand_in, albedo);
            for k in 0..3 {
                e[k] += c[k];
            }
        }
    }
    e
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::light_basis;

    /// The sun at `alt` degrees from the azimuth `az` (radians from +x toward +z).
    fn to_sun(alt: f64, az: f64) -> [f64; 3] {
        let (sa, ca) = (alt * DEG).sin_cos();
        [ca * az.cos(), sa, ca * az.sin()]
    }

    type Surface = Box<dyn Fn([f64; 3]) -> Option<([f64; 3], [f64; 3])>>;

    /// The first hit of the sun's ray through `q` on the ground plane y = 0 (normal up).
    fn ground(s: [f64; 3]) -> Surface {
        Box::new(move |q: [f64; 3]| {
            let t = q[1] / s[1];
            Some(([q[0] - s[0] * t, 0.0, q[2] - s[2] * t], [0.0, 1.0, 0.0]))
        })
    }

    /// A facade at x = `at` facing -x, `h` m tall, as the sun's rays through q meet it.
    fn facade(s: [f64; 3], at: f64, h: f64) -> Surface {
        Box::new(move |q: [f64; 3]| {
            let t = (at - q[0]) / -s[0];
            let y = q[1] - s[1] * t;
            (y > 0.0 && y < h).then_some(([at, y, q[2] - s[2] * t], [-1.0, 0.0, 0.0]))
        })
    }

    /// The mean of the gather over many jitters and turns (the frame's temporal resolve).
    fn converged(p: [f64; 3], n: [f64; 3], s: [f64; 3], key: Rgb, stand_in: Rgb, surface: Surface) -> Rgb {
        converged_at(p, n, s, key, stand_in, surface, RADIUS_M)
    }

    fn converged_at(p: [f64; 3], n: [f64; 3], s: [f64; 3], key: Rgb, stand_in: Rgb, surface: Surface, radius: f64) -> Rgb {
        let b = light_basis(s);
        let basis = [b[0], b[1]];
        let k = 4096;
        let mut e = [0.0; 3];
        for t in 0..k {
            let j = ((t as f64 + 0.5) * 0.754_877_666).fract();
            let rot = ((t as f64 + 0.5) * 0.569_840_29).fract() * TAU;
            let g = gather(p, n, s, basis, key, stand_in, j, rot, radius, &surface);
            for c in 0..3 {
                e[c] += g[c] / k as f64;
            }
        }
        e
    }

    #[test]
    fn samples_cover_the_disc_once() {
        // the areas sum to the disc's on average over the jitter, at either radius.
        for radius in [RADIUS_M, REACH_M] {
            let k = 2000;
            let mut sum = 0.0;
            for t in 0..k {
                let j = (t as f64 + 0.5) / k as f64;
                for i in 0..SAMPLES {
                    sum += sample(i, SAMPLES, j, 0.0, radius).1;
                }
            }
            let disc = std::f64::consts::PI * radius * radius;
            assert!((sum / k as f64 / disc - 1.0).abs() < 0.01, "{} of the disc", sum / k as f64 / disc);
            for i in 0..SAMPLES {
                let (o, _) = sample(i, SAMPLES, 0.999, 1.0, radius);
                assert!((o[0] * o[0] + o[1] * o[1]).sqrt() <= radius + 1e-9);
            }
        }
    }

    /// The street under a sunlit front across it (`REACH_M`): Mission at 3rd
    /// at noon in late July, a 65 degree sun over a 25 m street whose far
    /// front, 40 m tall, faces it. Its view of that front, by a fine
    /// quadrature, is the target: the 32 m disc took about a quarter of it,
    /// the 64 m one nearly all.
    #[test]
    fn the_reach_takes_a_wide_streets_far_front() {
        let s = to_sun(65.0, std::f64::consts::PI); // from -x: the front at x = 25 faces it
        let key = [1.0; 3];
        let p = [0.0, 0.0, 0.0];
        let up = [0.0, 1.0, 0.0];
        // the front's irradiance x its form factor from a horizontal point: the
        // quadrature over the wall (y 0..40, z far either way).
        let (d, h) = (25.0, 40.0);
        let mut ff = 0.0;
        let (ny, nz) = (400, 1600);
        let (dy, dz) = (h / ny as f64, 400.0 / nz as f64);
        for a in 0..ny {
            for b in 0..nz {
                let (y, z) = ((a as f64 + 0.5) * dy, (b as f64 + 0.5) * dz - 200.0);
                let r2 = d * d + y * y + z * z;
                ff += (y / r2.sqrt()) * (d / r2.sqrt()) * dy * dz / (std::f64::consts::PI * r2);
            }
        }
        let m = WALL_ALBEDO[1] * -s[0];
        let full = m * ff;
        let near = converged_at(p, up, s, key, [0.0; 3], facade(s, d, h), RADIUS_M)[1] / full;
        let far = converged_at(p, up, s, key, [0.0; 3], facade(s, d, h), REACH_M)[1] / full;
        println!("a 25 m street's far front (form factor {ff:.3}): {near:.2} of it at {RADIUS_M} m, {far:.2} at {REACH_M} m");
        assert!(near < 0.6, "the 32 m disc took {near:.2}");
        assert!(far > 0.9 && far < 1.03, "the 64 m disc took {far:.2}");
    }

    #[test]
    fn a_sunlit_wall_across_a_street_lights_the_shaded_one_by_its_form_factor() {
        // two facades 20 m apart: x = 0 faces +x (in shade, the sun behind it),
        // x = 20 faces -x toward a low western sun, sunlit to its 40 m top. With
        // no stand-in the gather is the facade's exitance x the form factor of
        // the part the disc reaches (a point 10 m up, the facade from -10 to
        // +28 m round it, about 32 m along it either way): 0.552 by a 800 x 800
        // quadrature of the same integral.
        let s = to_sun(10.0, std::f64::consts::PI); // from -x
        let key = [1.0; 3];
        let e = converged([0.0, 10.0, 0.0], [1.0, 0.0, 0.0], s, key, [0.0; 3], facade(s, 20.0, 40.0));
        let m = WALL_ALBEDO[1] * -s[0]; // the facade's exitance (cos_s = the sun's horizontal share)
        println!("shaded facade from the sunlit one 20 m across: {e:?}, {:.3} of its exitance", e[1] / m);
        assert!((e[1] / m - 0.552).abs() < 0.02, "{}", e[1] / m);
        assert!(e[0] > e[1] && e[1] > e[2], "the walls' albedo is warm: {e:?}");
        // the stand-in the rig already gives those directions is taken off.
        let net = converged([0.0, 10.0, 0.0], [1.0, 0.0, 0.0], s, key, [0.1; 3], facade(s, 20.0, 40.0));
        for c in 0..3 {
            assert!(net[c] < e[c] && net[c] > 0.0, "{net:?} of {e:?}");
        }
    }

    /// `converged_at` with each surface's own albedo (`gather_coloured`).
    fn converged_coloured(p: [f64; 3], n: [f64; 3], s: [f64; 3], key: Rgb, stand_in: Rgb, surface: &dyn Fn([f64; 3]) -> Option<([f64; 3], [f64; 3], Rgb)>) -> Rgb {
        let b = light_basis(s);
        let basis = [b[0], b[1]];
        let k = 4096;
        let mut e = [0.0; 3];
        for t in 0..k {
            let j = ((t as f64 + 0.5) * 0.754_877_666).fract();
            let rot = ((t as f64 + 0.5) * 0.569_840_29).fract() * TAU;
            let g = gather_coloured(p, n, s, basis, key, stand_in, j, rot, REACH_M, surface);
            for c in 0..3 {
                e[c] += g[c] / k as f64;
            }
        }
        e
    }

    fn luminance(c: Rgb) -> f64 {
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    /// (`--bounce-color`) A front of today's constant albedo sends exactly
    /// today's bounce, with and without the stand-in, under a white and a warm key.
    #[test]
    fn a_wall_of_the_old_albedo_bounces_exactly_as_before() {
        let s = to_sun(10.0, std::f64::consts::PI);
        let f = facade(s, 20.0, 40.0);
        let grey = move |q: [f64; 3]| f(q).map(|(x, nx)| (x, nx, WALL_ALBEDO));
        for key in [[1.0; 3], [1.0, 0.78, 0.52]] {
            for stand_in in [[0.0; 3], [0.1; 3]] {
                let old = converged_at([0.0, 10.0, 0.0], [1.0, 0.0, 0.0], s, key, stand_in, facade(s, 20.0, 40.0), REACH_M);
                let new = converged_coloured([0.0, 10.0, 0.0], [1.0, 0.0, 0.0], s, key, stand_in, &grey);
                assert_eq!(old, new, "key {key:?}, stand-in {stand_in:?}");
                assert!(old[1] > 0.0);
            }
        }
    }

    /// (`--bounce-color`) A coloured front sends its own colour: with no
    /// stand-in the bounce's channels stand as the wall's albedo times the
    /// key's, and its energy as the albedo's (a pastel coral and a slate blue
    /// front against the grey).
    #[test]
    fn a_coloured_front_tints_the_shade_with_its_own_colour() {
        let s = to_sun(10.0, std::f64::consts::PI);
        let p = [0.0, 10.0, 0.0];
        let n = [1.0, 0.0, 0.0];
        let grey_e = converged_at(p, n, s, [1.0; 3], [0.0; 3], facade(s, 20.0, 40.0), REACH_M);
        for (name, albedo) in [("coral", [0.62, 0.36, 0.28]), ("slate blue", [0.20, 0.27, 0.42])] {
            for key in [[1.0; 3], [1.0, 0.78, 0.52]] {
                let f = facade(s, 20.0, 40.0);
                let e = converged_coloured(p, n, s, key, [0.0; 3], &move |q| f(q).map(|(x, nx)| (x, nx, albedo)));
                // chroma: each channel over green as the wall's over green times the key's.
                for c in [0, 2] {
                    let want = albedo[c] * key[c] / (albedo[1] * key[1]);
                    assert!((e[c] / e[1] / want - 1.0).abs() < 1e-9, "{name}, key {key:?}: channel {c} over green {} for {want}", e[c] / e[1]);
                }
                // energy: channel by channel the albedo's share of the grey's.
                if key == [1.0; 3] {
                    for c in 0..3 {
                        let want = albedo[c] / WALL_ALBEDO[c];
                        assert!((e[c] / grey_e[c] / want - 1.0).abs() < 1e-9, "{name}: channel {c} {} of the grey's for {want}", e[c] / grey_e[c]);
                    }
                }
                println!("{name} front, key {key:?}: {e:?} (grey {grey_e:?})");
            }
        }
        // the coral's shade is warmer than the grey's, the slate's cooler.
        let f = facade(s, 20.0, 40.0);
        let coral = converged_coloured(p, n, s, [1.0; 3], [0.0; 3], &move |q| f(q).map(|(x, nx)| (x, nx, [0.62, 0.36, 0.28])));
        assert!(coral[0] / coral[2] > grey_e[0] / grey_e[2] * 1.5);
        // with the stand-in a darker wall sends less, never below nothing.
        let f = facade(s, 20.0, 40.0);
        let dark = converged_coloured(p, n, s, [1.0; 3], [0.1; 3], &move |q| f(q).map(|(x, nx)| (x, nx, [0.05; 3])));
        assert!(dark.iter().all(|v| *v >= 0.0));
        assert!(luminance(dark) < luminance(converged_at(p, n, s, [1.0; 3], [0.1; 3], facade(s, 20.0, 40.0), REACH_M)));
    }

    /// Two fronts across the shaded point, a coral one and a grey one: the
    /// bounce is the sum of each one's alone (the colour comes per texel).
    #[test]
    fn each_front_sends_its_own_colour() {
        let s = to_sun(10.0, std::f64::consts::PI);
        let p = [0.0, 10.0, 0.0];
        let n = [1.0, 0.0, 0.0];
        let coral = [0.62, 0.36, 0.28];
        // the front at x = 20 split along z: coral for z > 0, grey for z <= 0.
        let split = move |q: [f64; 3]| facade(s, 20.0, 40.0)(q).map(|(x, nx)| (x, nx, if x[2] > 0.0 { coral } else { WALL_ALBEDO }));
        let only_coral = move |q: [f64; 3]| facade(s, 20.0, 40.0)(q).filter(|(x, _)| x[2] > 0.0).map(|(x, nx)| (x, nx, coral));
        let only_grey = move |q: [f64; 3]| facade(s, 20.0, 40.0)(q).filter(|(x, _)| x[2] <= 0.0).map(|(x, nx)| (x, nx, WALL_ALBEDO));
        let both = converged_coloured(p, n, s, [1.0; 3], [0.0; 3], &split);
        let (a, b) = (converged_coloured(p, n, s, [1.0; 3], [0.0; 3], &only_coral), converged_coloured(p, n, s, [1.0; 3], [0.0; 3], &only_grey));
        for c in 0..3 {
            assert!((both[c] - a[c] - b[c]).abs() < 1e-12 * both[c].max(1.0), "{both:?} vs {a:?} + {b:?}");
        }
        assert!(both[0] / both[2] > b[0] / b[2], "the coral half warms it");
    }

    #[test]
    fn a_facade_is_its_paint_and_its_panes() {
        let paint = [0.62, 0.55, 0.42];
        assert_eq!(facade_albedo(paint, 0.0), paint);
        assert_eq!(facade_albedo(paint, 1.0), PANE_ALBEDO);
        // the pane between the room and the blind, about an eighth.
        for c in 0..3 {
            assert!(PANE_ALBEDO[c] > ROOM_ALBEDO[c] && PANE_ALBEDO[c] < BLIND_ALBEDO[c]);
        }
        assert!((luminance(PANE_ALBEDO) - 0.124).abs() < 0.005, "{PANE_ALBEDO:?}");
        // a row house's quarter of glass takes a light paint down, a dark one up.
        let quarter = facade_albedo(paint, 0.25);
        assert!(luminance(quarter) < luminance(paint) && luminance(quarter) > luminance(PANE_ALBEDO));
        assert!(luminance(facade_albedo([0.05; 3], 0.25)) > 0.05);
    }

    #[test]
    fn the_ground_roofs_and_grazed_walls_bring_nothing() {
        let s = to_sun(40.0, 0.5);
        // the sunlit ground is the ground bounce's: nothing from it, facing down or sideways.
        for n in [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]] {
            assert_eq!(converged([0.0, 6.0, 0.0], n, s, [1.0; 3], [0.0; 3], ground(s)), [0.0; 3]);
        }
        // a wall the sun grazes is no brighter than the stand-in for it.
        let g = to_sun(10.0, std::f64::consts::PI * 0.5 + 0.03); // nearly along the facade
        let e = converged([0.0, 10.0, 0.0], [1.0, 0.0, 0.0], g, [1.0; 3], [0.2; 3], facade(g, 20.0, 40.0));
        assert!(e.iter().all(|v| *v < 1e-3), "{e:?}");
    }
}
