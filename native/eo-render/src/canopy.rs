//! (`--canopy-light`, off by default in every tier and in the play look) The
//! trees' crowns over the ground, for the occlusion pass (surfaces_ao.wgsl /
//! surfaces_ao_gi.wgsl `ao_canopy`, in `// sf:CANOPY_LIGHT` blocks). The first
//! cut was 1d388fc9 (PR #73); this is its later port (the bounce-light work of
//! 2026-12-03/04), on its own opt-in switch. An earlier check of the first cut
//! found no visible gain on the tree shade: it stays off until judged.
//!
//! Nothing in the frame hid the sky by a tree's crown: the ambient volume is
//! baked from buildings, terrain and decks; the screen-space occlusion and
//! gather find a crown only where it is on screen and within their 4 m / 12 m
//! reach, and a shade patch near the eye lies under a crown above or behind it
//! (at 13 h the sun at 53 degrees throws a 6 m crown's shade 4.5 m from its
//! trunk). The play look's road under the Kirkham Street tree took 97 % of the
//! sunlit road's sky light beside it (`EO_LOOK_DEBUG` 13; light diagnosis 2026-12-03).
//!
//! A map round the eye (`N` x `N` texels of `TEXEL_M`, its origin snapped to
//! `SNAP_M`) holds, for a point on the ground, the share of its cosine-weighted
//! sky the crowns hide (R: each crown a disc at its underside, `layer_y`, seen
//! through its view factor `view_factor`, at its opacity `crown_opacity`;
//! several crowns combined as independent covers) and the lowest crown base
//! over it (G). The occlusion pass takes that share off the sky visibility of
//! a surface under the crowns (by its up-facing share; where the screen-space
//! occlusion already finds the crown the stronger of the two, not their
//! product) and adds the light the sunlit crowns pass down: the leaves'
//! scattered transmission of the sun's beam (`scattered_down`, per channel).
//!
//! Values: the leaf reflectance and transmittance are weathering.rs's
//! (`LEAF_ALBEDO`, `LEAF_TRANSMIT`: Jacquemoud & Ustin 2019); the canopy's
//! radiative transfer is Campbell & Norman (1998), An Introduction to
//! Environmental Biophysics, ch. 15 (a spherical leaf angle distribution: the
//! beam's extinction 0.5 / sin(altitude); the scattered beam
//! exp(-sqrt(a) K L) - exp(-K L); the diffuse transmittance 2 E3(K L / 2));
//! the crown's leaf area, clumping, layer and base share are INFERRED (below).
//!
//! Memory: one `N` x `N` RG32Float texture (512 KiB) and a 16-byte uniform.
//!
//! (`--canopy-shade`, plan LI5.4 / V2a; it turns this code on) the crowns' optics
//! from measurement instead of the inferred leaf area and clumping: a crown passes
//! the sky as it passes the sun's beam, whose transmissivity through single
//! street-tree crowns in leaf was measured at 1.3-5.3 % (`BEAM_TRANSMISSIVITY_IN_LEAF`,
//! Konarska et al. 2014, Theor. Appl. Climatol., doi:10.1007/s00704-013-1000-3,
//! abstract), the beam's measurement having swept the day's sun elevations as the
//! sky's light comes from all of them. The crown hides the sky from its base (a
//! convex crown seen from under it hides at least the disc of its lowest section:
//! `layer_y` at the base, not a quarter of the way up), with no cap on what
//! several crowns hide together (`MAX_HIDDEN` is a floor on the light, not a
//! source). A crown may carry its own opacity (`Crown::opacity`: the corridor's
//! palms, from the cover of their drawn fronds, eo-landmarks palms.rs).
//! The proof is the ground's global irradiance 2 m north of a trunk over open
//! ground, measured under single urban trees in leaf on clear days at 0.02-0.15
//! (`GLOBAL_TRANSMISSIVITY_UNDER_CROWN`, Takacs et al. 2016, Hungarian
//! Geographical Bulletin 65(2):155-167, doi:10.15201/hungeobull.65.2.6, Tables 3-4
//! and the text on the larger horse chestnut), with the trees' sizes of its Table 1.

use std::sync::Mutex;

/// Texels a side, and their size (m): the map covers 256 m round the eye.
pub const N: usize = 256;
pub const TEXEL_M: f64 = 1.0;
/// The map's origin is snapped to this grid (m): it is rebuilt when the eye
/// crosses a line of it, at least (N / 2 - SNAP) texels inside its edge.
pub const SNAP_M: f64 = 32.0;
/// A crown's leaf area index (m^2 of leaf a m^2 of crown). INFERRED from open-grown
/// urban deciduous trees' measured crowns (Nowak 1996, Forest Science 42, "Estimating
/// leaf area and leaf biomass of open-grown deciduous urban trees": crown LAI about
/// 3-7; as recalled, not re-read), at the low end for a pruned street tree.
pub const CROWN_LAI: f64 = 3.0;
/// The crown's clumping index (the leaves bunched on shoots and branches open gaps a
/// random layer would not have). INFERRED: broadleaf canopies measure 0.6-0.9
/// (Chen & Black 1992; as recalled, not re-read).
pub const CROWN_CLUMPING: f64 = 0.75;
/// The crown's underside a ground point sees: this share of the way from its base to
/// its top (INFERRED: the lower crown hides the sky, the upper is behind it).
pub const CROWN_LAYER: f64 = 0.25;
/// A crown's base over the ground when its species gives none: this share of its
/// height (INFERRED: a street tree's lower limbs pruned for the walk and the lane).
pub const CROWN_BASE_SHARE: f64 = 0.35;
/// The most of a point's sky the crowns may hide together (the gaps between crowns
/// and the low sky under them).
pub const MAX_HIDDEN: f64 = 0.92;
/// A crown's reach in the map: its radius plus this many times its underside's
/// height over the ground (its view factor falls under 2 % past it), at most `REACH_M`.
pub const REACH_HEIGHTS: f64 = 2.5;
pub const REACH_M: f64 = 18.0;
/// The sun's altitudes (deg) over which the crowns' share comes in by day: the physical
/// daylight's own band (eo-look `phys::weight`, smoothstep from -2 to 3 degrees).
pub const DAY_SUN_DEG: [f64; 2] = [-2.0, 3.0];
/// The map's texture's bytes (`N`^2 RG32Float).
pub const BYTES: u64 = (N * N * 8) as u64;
/// The occlusion pass's (and its gather's) group 0 bindings of the map and its params:
/// past the interior volumes' 9 (look.rs `ao_shader_source`, `lx_interiors`).
pub const BIND_MAP: u32 = 10;
pub const BIND_PARAMS: u32 = 11;

/// (`--canopy-shade`) the direct beam's transmissivity through single street-tree crowns
/// in leaf, the range of the trees' averages (Konarska et al. 2014, abstract).
pub const BEAM_TRANSMISSIVITY_IN_LEAF: [f64; 2] = [0.013, 0.053];
/// (`--canopy-shade`, its proof) global irradiance 2 m north of the trunk under single
/// urban trees in leaf over the open site's, clear minutes (Takacs et al. 2016, Tables 3
/// and 4 and the larger horse chestnut's "below 0.02 in mid-summer" to S. japonica's 0.149).
pub const GLOBAL_TRANSMISSIVITY_UNDER_CROWN: [f64; 2] = [0.02, 0.15];
/// Takacs et al. 2016 Table 1, the five trees: full height, trunk height (the crown's
/// base) and canopy diameter, m.
pub const TAKACS_TREES: [[f64; 3]; 5] = [[15.0, 2.0, 10.0], [13.5, 2.5, 9.0], [15.5, 2.5, 9.0], [12.0, 3.0, 12.0], [9.0, 1.8, 14.0]];
/// (`--canopy-shade`, the parks' groves) light on the ground under a closed forest
/// canopy over the open sky's: 0.6-5 % (plan 5.9's table, its source 5).
pub const CLOSED_CANOPY_TRANSMISSIVITY: [f64; 2] = [0.006, 0.05];

/// (`--canopy-shade`) A crown's base over the ground, as a share of its height, for a
/// crown whose source gives no base (the park survey's: a height and an ellipse): the
/// mean trunk height over full height of the measured trees (Takacs et al. 2016
/// Table 1, `TAKACS_TREES`), urban trees in leaf grown out, not pruned for a lane.
pub fn measured_base_share() -> f64 {
    TAKACS_TREES.iter().map(|t| t[1] / t[0]).sum::<f64>() / TAKACS_TREES.len() as f64
}

/// Whether the crowns take the measured optics (`--canopy-shade`).
pub fn measured() -> bool {
    eo_look::light_truth::light_truth().canopy_shade
}

/// Whether the crowns' code is compiled into the occlusion pass (`ShaderFeatures::canopy_light`).
pub fn compiled() -> bool {
    crate::look::shader_features().canopy_light
}

/// One crown: its trunk's place (x, z), the ground there, its base and top (world y)
/// and its radius (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    pub x: f64,
    pub z: f64,
    pub ground_y: f64,
    pub base_y: f64,
    pub top_y: f64,
    pub radius: f64,
    /// Its own opacity to the sky (the corridor's palms, from their drawn fronds), else
    /// the street crown's (`crown_opacity`).
    pub opacity: Option<f64>,
}

impl Crown {
    /// The crown's underside as the ground sees it (world y): with `--canopy-shade` its base.
    pub fn layer_y(&self) -> f64 {
        layer_y(self.base_y, self.top_y, measured())
    }
}

/// The underside a ground point sees, between a crown's base and top: its base with the
/// measured optics, else `CROWN_LAYER` of the way up.
pub fn layer_y(base_y: f64, top_y: f64, measured: bool) -> f64 {
    if measured { base_y } else { base_y + CROWN_LAYER * (top_y - base_y).max(0.0) }
}

/// The view factor from a horizontal element of area to a parallel disc of radius
/// `r` whose centre is `h` above it and `d` to the side (Howell's catalogue B-12,
/// "plane element to parallel disk"): r^2 / (h^2 + r^2) right under it.
pub fn view_factor(h: f64, d: f64, r: f64) -> f64 {
    if r <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let (h2, d2, r2) = (h * h, d * d, r * r);
    let s = h2 + d2 + r2;
    let root = (s * s - 4.0 * r2 * d2).max(0.0).sqrt();
    if root <= 0.0 {
        return 0.0;
    }
    (0.5 * (1.0 - (h2 + d2 - r2) / root)).clamp(0.0, 1.0)
}

/// The diffuse (sky) light's transmittance through a layer of leaf area `l` with a
/// spherical leaf angle distribution: 2 x the integral over mu of exp(-0.5 l / mu) mu.
pub fn diffuse_transmittance(l: f64) -> f64 {
    let n = 400;
    let mut s = 0.0;
    for i in 0..n {
        let mu = (i as f64 + 0.5) / n as f64;
        s += (-0.5 * l / mu).exp() * mu;
    }
    2.0 * s / n as f64
}

/// A crown's opacity to the sky: what its clumped leaves stop (with `--canopy-shade`, what
/// a measured crown stops of the beam, the range's middle).
pub fn crown_opacity() -> f64 {
    opacity_of(measured())
}

pub fn opacity_of(measured: bool) -> f64 {
    if measured {
        1.0 - 0.5 * (BEAM_TRANSMISSIVITY_IN_LEAF[0] + BEAM_TRANSMISSIVITY_IN_LEAF[1])
    } else {
        1.0 - diffuse_transmittance(CROWN_CLUMPING * CROWN_LAI)
    }
}

/// The clumped leaf area the scattered beam passes: with `--canopy-shade` the leaf area
/// whose diffuse transmittance is the measured crown's (bisection on `diffuse_transmittance`).
pub fn leaf_area() -> f64 {
    leaf_area_of(measured())
}

pub fn leaf_area_of(measured: bool) -> f64 {
    if !measured {
        return CROWN_CLUMPING * CROWN_LAI;
    }
    let want = 1.0 - opacity_of(true);
    let (mut lo, mut hi) = (0.0f64, 40.0f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if diffuse_transmittance(mid) > want { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// The most of a point's sky the crowns may hide together: none held back with the
/// measured optics.
pub fn max_hidden(measured: bool) -> f64 {
    if measured { 1.0 } else { MAX_HIDDEN }
}

/// The leaves' absorptivity per channel (1 - reflectance - transmittance).
pub fn leaf_absorptivity() -> [f64; 3] {
    let (r, t) = (crate::weathering::LEAF_ALBEDO, crate::weathering::LEAF_TRANSMIT);
    [0, 1, 2].map(|i| 1.0 - r[i] - t[i])
}

/// The sun's beam scattered down through a sunlit crown, a share of the beam on the
/// horizontal, per channel, at the sun's altitude: exp(-sqrt(a) K L) - exp(-K L),
/// K = 0.5 / sin(altitude), L the clumped leaf area (the beam's own gaps are the
/// sun's flecks, which the shadow maps draw).
pub fn scattered_down(sun_alt_deg: f64) -> [f64; 3] {
    let s = sun_alt_deg.to_radians().sin().max(0.05);
    let kl = 0.5 / s * leaf_area();
    leaf_absorptivity().map(|a| ((-(a.sqrt()) * kl).exp() - (-kl).exp()).max(0.0))
}

/// The map's origin (its first texel's corner, x and z) for an eye at `eye_xz`.
pub fn origin_for(eye_xz: [f64; 2]) -> [f64; 2] {
    let half = N as f64 * TEXEL_M * 0.5;
    eye_xz.map(|v| ((v / SNAP_M).round() * SNAP_M) - half)
}

/// Whether a crown can reach the map made at `origin`.
pub fn reaches(c: &Crown, origin: [f64; 2]) -> bool {
    let span = N as f64 * TEXEL_M;
    c.x > origin[0] - REACH_M && c.x < origin[0] + span + REACH_M && c.z > origin[1] - REACH_M && c.z < origin[1] + span + REACH_M
}

/// The map's texels (row-major in z, then x): R the share of a ground point's sky the
/// crowns hide, at their opacity; G the lowest base (world y) of the crowns that hide
/// any of it (a large number where none does).
pub fn raster(crowns: &[Crown], origin: [f64; 2]) -> Vec<[f32; 2]> {
    raster_of(crowns, origin, measured())
}

/// `raster` with the buildings' skyline round the map (`--canopy-shade`: `Skyline`).
pub fn raster_in(crowns: &[Crown], origin: [f64; 2], skyline: Option<&Skyline>) -> Vec<[f32; 2]> {
    raster_nested(crowns, origin, measured(), skyline)
}

/// `raster` with the optics named: the measured (`--canopy-shade`) or the inferred.
pub fn raster_of(crowns: &[Crown], origin: [f64; 2], measured: bool) -> Vec<[f32; 2]> {
    raster_nested(crowns, origin, measured, None)
}

/// (`--canopy-shade`) The buildings round the map, to nest the crowns in the street's own
/// skyline: per `TEXEL_M` texel the tallest building over the ground there (m), in a window
/// `SKYLINE_MARGIN_M` wider than the map on every side.
///
/// Two occluders of a point's sky in one direction hide it once: a crown standing in front
/// of a wall (or under the wall's elevation) hides no sky the wall has not already hidden.
/// The ambient volume (ambient_bake.rs) carries the walls' share and the occlusion pass
/// multiplies the crowns' in after it, so a crown seen low against a street's facades was
/// counted twice: the first `--canopy-shade` captures darkened the shade of whole downtown
/// and residential streets by 0.15-0.5 stop away from any crown (light w2r1 diff maps). Here a
/// crown hides only the part of its elevation band above the buildings' horizon in its
/// direction (`unnested_share`), with the buildings' footprints and heights from the city's
/// own data (eo-data `Building`: DataSF / OSM rings, resolved heights), and the map holds
/// that share over the sky the buildings leave the point (`sky_above`): the lighting takes
/// the ambient volume's visibility times one less the map, so the two together leave the
/// buildings' sky less the crowns' part above it. The ground is taken as level across the
/// window (a building's height over its own ground against the crown's layer over its own
/// ground). The crowns' scattered beam (`ao_canopy`) rides on the same share: right under
/// a crown it is within a few % of the crown's own share, and it is lost only where a crown
/// stands wholly under a facade's horizon, a few hundredths of a share of a few % of the beam.
#[derive(Clone, Debug)]
pub struct Skyline {
    pub origin: [f64; 2],
    pub n: usize,
    pub heights: Vec<f32>,
}

/// The skyline window's margin past the map on every side (m): a building farther than this
/// from the map's edge is not in it.
pub const SKYLINE_MARGIN_M: f64 = 128.0;
/// The horizon is sampled in this many azimuths round a point (the first due +x).
pub const SKYLINE_AZIMUTHS: usize = 8;

impl Skyline {
    /// An empty window round the map made at `origin`.
    pub fn for_map(origin: [f64; 2]) -> Self {
        let n = ((N as f64 * TEXEL_M + 2.0 * SKYLINE_MARGIN_M) / TEXEL_M).round() as usize;
        Self { origin: [origin[0] - SKYLINE_MARGIN_M, origin[1] - SKYLINE_MARGIN_M], n, heights: vec![0.0; n * n] }
    }

    /// The window's bounds (min x, min z, max x, max z).
    pub fn bounds(&self) -> [f64; 4] {
        let e = self.n as f64 * TEXEL_M;
        [self.origin[0], self.origin[1], self.origin[0] + e, self.origin[1] + e]
    }

    /// Fills a footprint ring (x, z) at `height` over its ground: every texel whose centre
    /// lies inside the ring (even-odd) takes the taller of its height and this.
    pub fn add_ring(&mut self, ring: &[[f32; 2]], height: f32) {
        if ring.len() < 3 || !(height > 0.0) {
            return;
        }
        let (mut zmin, mut zmax) = (f64::MAX, f64::MIN);
        for p in ring {
            zmin = zmin.min(p[1] as f64);
            zmax = zmax.max(p[1] as f64);
        }
        let j0 = (((zmin - self.origin[1]) / TEXEL_M - 0.5).ceil().max(0.0)) as usize;
        let j1 = (((zmax - self.origin[1]) / TEXEL_M - 0.5).floor()).min(self.n as f64 - 1.0);
        if j1 < 0.0 {
            return;
        }
        let mut xs: Vec<f64> = Vec::new();
        for j in j0..=(j1 as usize) {
            let z = self.origin[1] + (j as f64 + 0.5) * TEXEL_M;
            xs.clear();
            for k in 0..ring.len() {
                let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                let (az, bz) = (a[1] as f64, b[1] as f64);
                if (az <= z) != (bz <= z) {
                    xs.push(a[0] as f64 + (z - az) / (bz - az) * (b[0] as f64 - a[0] as f64));
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for pair in xs.chunks_exact(2) {
                let i0 = (((pair[0] - self.origin[0]) / TEXEL_M - 0.5).ceil().max(0.0)) as usize;
                let i1 = ((pair[1] - self.origin[0]) / TEXEL_M - 0.5).floor().min(self.n as f64 - 1.0);
                if i1 < 0.0 {
                    continue;
                }
                for i in i0..=(i1 as usize) {
                    let h = &mut self.heights[j * self.n + i];
                    *h = h.max(height);
                }
            }
        }
    }

    fn height_at(&self, x: f64, z: f64) -> f32 {
        let (i, j) = (((x - self.origin[0]) / TEXEL_M).floor(), ((z - self.origin[1]) / TEXEL_M).floor());
        if i < 0.0 || j < 0.0 || i >= self.n as f64 || j >= self.n as f64 {
            return 0.0;
        }
        self.heights[j as usize * self.n + i as usize]
    }

    /// The tangent of the buildings' horizon seen from the ground at (x, z) toward the unit
    /// direction `dir`: the most of height over distance along it, out to the window's edge
    /// (1 m steps to 32 m, 2 m to 64 m, 4 m beyond). A point inside a footprint sees none.
    pub fn horizon_tan(&self, x: f64, z: f64, dir: [f64; 2]) -> f64 {
        let reach = SKYLINE_MARGIN_M + 0.5 * N as f64 * TEXEL_M;
        let mut best = 0.0f64;
        let mut s = 1.0;
        while s <= reach {
            let h = self.height_at(x + dir[0] * s, z + dir[1] * s) as f64;
            if h > 0.0 {
                best = best.max(h / s);
            }
            s += if s < 32.0 { 1.0 } else if s < 64.0 { 2.0 } else { 4.0 };
        }
        best
    }

    /// The horizon's tangent in each of `SKYLINE_AZIMUTHS` azimuths round (x, z).
    pub fn horizon(&self, x: f64, z: f64) -> [f32; SKYLINE_AZIMUTHS] {
        std::array::from_fn(|k| {
            let a = k as f64 * std::f64::consts::TAU / SKYLINE_AZIMUTHS as f64;
            self.horizon_tan(x, z, [a.cos(), a.sin()]) as f32
        })
    }
}

/// The share of an elevation band [lo, hi] (radians) of the cosine-weighted sky that lies
/// above a horizon at `b`: the band carries sin^2 hi - sin^2 lo of a level point's sky light.
pub fn band_above(lo: f64, hi: f64, b: f64) -> f64 {
    if b <= lo {
        return 1.0;
    }
    if b >= hi {
        return 0.0;
    }
    let s2 = |a: f64| a.sin().powi(2);
    ((s2(hi) - s2(b)) / (s2(hi) - s2(lo)).max(1e-12)).clamp(0.0, 1.0)
}

/// The share of a crown's hidden sky the buildings do not already hide, for a point `d` from
/// its trunk (unit direction `to_trunk`) under a crown layer `h` over the ground of radius `r`,
/// with the buildings' horizon tangents round the point (`horizon`, `SKYLINE_AZIMUTHS`, the
/// first due +x). Beside the crown it hides the band from its far edge to its near edge
/// toward the trunk (the nearest sampled azimuth); over the point it hides the cap above its
/// edge in every azimuth, each azimuth weighted by its cap's light.
pub fn unnested_share(h: f64, d: f64, r: f64, to_trunk: [f64; 2], horizon: &[f32; SKYLINE_AZIMUTHS]) -> f64 {
    let step = std::f64::consts::TAU / SKYLINE_AZIMUTHS as f64;
    if d > r {
        let az = to_trunk[1].atan2(to_trunk[0]).rem_euclid(std::f64::consts::TAU);
        let k = ((az / step).round() as usize) % SKYLINE_AZIMUTHS;
        let b = (horizon[k] as f64).atan();
        return band_above((h / (d + r)).atan(), (h / (d - r)).atan(), b);
    }
    let (mut num, mut den) = (0.0, 0.0);
    for (k, t) in horizon.iter().enumerate() {
        let a = k as f64 * step;
        let u = [a.cos(), a.sin()];
        // the crown's edge along u: |p + t u - c| = r, with c at d toward the trunk
        let c = d * (u[0] * to_trunk[0] + u[1] * to_trunk[1]);
        let reach = c + (r * r - (d * d - c * c)).max(0.0).sqrt();
        let lo = (h / reach.max(1e-6)).atan();
        let w = 1.0 - lo.sin().powi(2);
        num += w * band_above(lo, std::f64::consts::FRAC_PI_2, (*t as f64).atan());
        den += w;
    }
    if den > 0.0 { num / den } else { 1.0 }
}

/// `raster_of`, with the crowns nested in the buildings' skyline when one is given
/// (`--canopy-shade`; `None` keeps the crowns over open ground, as before).
pub fn raster_nested(crowns: &[Crown], origin: [f64; 2], measured: bool, skyline: Option<&Skyline>) -> Vec<[f32; 2]> {
    let mut horizons: Vec<Option<[f32; SKYLINE_AZIMUTHS]>> = if skyline.is_some() { vec![None; N * N] } else { Vec::new() };
    let o_street = opacity_of(measured);
    let cap = max_hidden(measured);
    let mut open = vec![1.0f64; N * N];
    let mut base = vec![1.0e4f64; N * N];
    for c in crowns {
        let h = layer_y(c.base_y, c.top_y, measured) - c.ground_y;
        if h <= 0.0 || c.radius <= 0.0 {
            continue;
        }
        let o = c.opacity.unwrap_or(o_street);
        let reach = (c.radius + REACH_HEIGHTS * h).min(REACH_M);
        let (cx, cz) = ((c.x - origin[0]) / TEXEL_M, (c.z - origin[1]) / TEXEL_M);
        let r = reach / TEXEL_M;
        let (x0, x1) = (((cx - r).floor() as isize).max(0), ((cx + r).ceil() as isize).min(N as isize - 1));
        let (z0, z1) = (((cz - r).floor() as isize).max(0), ((cz + r).ceil() as isize).min(N as isize - 1));
        for j in z0..=z1 {
            for i in x0..=x1 {
                let (px, pz) = ((i as f64 + 0.5) * TEXEL_M, (j as f64 + 0.5) * TEXEL_M);
                let d = ((px - (c.x - origin[0])).powi(2) + (pz - (c.z - origin[1])).powi(2)).sqrt();
                if d > reach {
                    continue;
                }
                let mut f = o * view_factor(h, d, c.radius);
                if f < 1e-3 {
                    continue;
                }
                let k = j as usize * N + i as usize;
                if let Some(sk) = skyline {
                    let (wx, wz) = (origin[0] + px, origin[1] + pz);
                    let hz = horizons[k].get_or_insert_with(|| sk.horizon(wx, wz));
                    let to = if d > 1e-6 { [(c.x - wx) / d, (c.z - wz) / d] } else { [1.0, 0.0] };
                    f *= unnested_share(h, d, c.radius, to, hz);
                    if f < 1e-3 {
                        continue;
                    }
                }
                open[k] *= 1.0 - f;
                if f > 0.02 {
                    base[k] = base[k].min(c.base_y);
                }
            }
        }
    }
    // nested: the crowns' share above the buildings over the sky the buildings leave, which
    // the ambient volume already carries (its visibility times one less this share leaves
    // the buildings' sky less the crowns' part of it)
    let open_sky = |k: usize| horizons.get(k).and_then(|h| h.as_ref()).map_or(1.0, |h| sky_above(h).max(MIN_OPEN_SKY));
    open.iter().zip(&base).enumerate().map(|(k, (op, b))| [((1.0 - op) / open_sky(k)).min(cap) as f32, *b as f32]).collect()
}

/// The least share of the sky the buildings leave a point that the nesting divides by (a
/// point deep in a light well keeps the crowns' share as it is past this).
pub const MIN_OPEN_SKY: f64 = 0.05;

/// The share of a level point's cosine-weighted sky over the buildings' horizon round it
/// (each azimuth's sky above an elevation b carries cos^2 b of it).
pub fn sky_above(horizon: &[f32; SKYLINE_AZIMUTHS]) -> f64 {
    horizon.iter().map(|t| 1.0 / (1.0 + (*t as f64).powi(2))).sum::<f64>() / SKYLINE_AZIMUTHS as f64
}

/// The map on the GPU: its texture (RG32Float, read with textureLoad) and its params
/// (origin x, z, 1 / texel, 1 when written).
pub struct CanopyGpu {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub params: wgpu::Buffer,
    origin: Mutex<Option<[f64; 2]>>,
}

impl CanopyGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canopy-map"),
            size: wgpu::Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("canopy-params"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self { texture, view, params, origin: Mutex::new(None) }
    }

    /// The origin the map was last written at.
    pub fn origin(&self) -> Option<[f64; 2]> {
        *self.origin.lock().unwrap()
    }

    /// Write a raster (`raster`) made at `origin`.
    pub fn write(&self, queue: &wgpu::Queue, origin: [f64; 2], texels: &[[f32; 2]]) {
        if texels.len() != N * N {
            return;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(texels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(N as u32 * 8), rows_per_image: Some(N as u32) },
            wgpu::Extent3d { width: N as u32, height: N as u32, depth_or_array_layers: 1 },
        );
        let p = [origin[0] as f32, origin[1] as f32, (1.0 / TEXEL_M) as f32, 1.0];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        *self.origin.lock().unwrap() = Some(origin);
    }

    /// The occlusion pass's layout entries for the map (`BIND_MAP`, `BIND_PARAMS`).
    pub fn layout_entries(entries: &mut Vec<wgpu::BindGroupLayoutEntry>) {
        let cs = wgpu::ShaderStages::COMPUTE;
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: BIND_MAP,
            visibility: cs,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry { binding: BIND_PARAMS, visibility: cs, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None });
    }

    /// The occlusion pass's bind group entries for the map (`BIND_MAP`, `BIND_PARAMS`).
    pub fn bind_entries<'a>(&'a self, entries: &mut Vec<wgpu::BindGroupEntry<'a>>) {
        entries.push(wgpu::BindGroupEntry { binding: BIND_MAP, resource: wgpu::BindingResource::TextureView(&self.view) });
        entries.push(wgpu::BindGroupEntry { binding: BIND_PARAMS, resource: self.params.as_entire_binding() });
    }
}

/// The occlusion pass's canopy (appended by look.rs `ao_shader_source` with the switch
/// compiled in, its bindings `BIND_MAP` and `BIND_PARAMS`; the `// sf:CANOPY_LIGHT` blocks
/// at the passes' stores call it). Nothing without the switch.
pub fn wgsl() -> String {
    if !compiled() {
        return String::new();
    }
    let a = leaf_absorptivity();
    format!(
        "\n// generated by canopy.rs (`--canopy-light`)\n@group(0) @binding({BIND_MAP}) var cn_map: texture_2d<f32>;\n@group(0) @binding({BIND_PARAMS}) var<uniform> cn_params: vec4<f32>;\nconst CN_N: i32 = {n};\nconst CN_LEAF_ABS: vec3<f32> = vec3<f32>({a0:?}, {a1:?}, {a2:?});\nconst CN_LEAF_AREA: f32 = {l:?};\nconst CN_SUN_DOWN: vec2<f32> = vec2<f32>({d0:?}, {d1:?});\n{body}",
        n = N,
        a0 = a[0] as f32,
        a1 = a[1] as f32,
        a2 = a[2] as f32,
        l = leaf_area() as f32,
        d0 = DAY_SUN_DEG[0].to_radians().sin() as f32,
        d1 = DAY_SUN_DEG[1].to_radians().sin() as f32,
        body = WGSL_BODY
    )
}

const WGSL_BODY: &str = r#"
fn cn_texel(p: vec2<i32>) -> vec2<f32> {
    if (any(p < vec2<i32>(0)) || any(p >= vec2<i32>(CN_N))) {
        return vec2<f32>(0.0, 1.0e4);
    }
    return textureLoad(cn_map, p, 0).xy;
}

/// (`--canopy-light`, canopy.rs) The crowns over a surface at `world` facing `n`: rgb the
/// light the sunlit crowns pass down to it (as the bounce: incident radiance x its share of
/// the cosine-weighted hemisphere), w the share of its sky they hide.
fn ao_canopy(world: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
    if (cn_params.w < 0.5) {
        return vec4<f32>(0.0);
    }
    let t = (world.xz - cn_params.xy) * cn_params.z - vec2<f32>(0.5);
    let i0 = vec2<i32>(floor(t));
    let f = t - floor(t);
    let a = cn_texel(i0);
    let b = cn_texel(i0 + vec2<i32>(1, 0));
    let c = cn_texel(i0 + vec2<i32>(0, 1));
    let d = cn_texel(i0 + vec2<i32>(1, 1));
    let hidden = mix(mix(a.x, b.x, f.x), mix(c.x, d.x, f.x), f.y);
    let base = min(min(a.y, b.y), min(c.y, d.y));
    // under the crowns only (their lowest base), by the surface's up-facing share; by day
    // only: the occlusion's visibility also takes the shadowed lamps' light (sky_light.wgsl
    // `sky_local_lights_ao`), and a lamp under a crown lights the ground under it, while the
    // night sky the crowns hide is a few hundredths of the lamps' (light diagnosis, card 6).
    let below = 1.0 - smoothstep(base - 1.0, base - 0.2, world.y);
    let day = smoothstep(CN_SUN_DOWN.x, CN_SUN_DOWN.y, look.sun.y);
    let share = clamp(hidden * below * clamp(n.y, 0.0, 1.0) * day, 0.0, 1.0);
    if (share <= 0.0) {
        return vec4<f32>(0.0);
    }
    // the sun's beam scattered down through the sunlit crowns (Campbell & Norman ch. 15)
    let sb = max(look.key_dir.y, 0.0);
    let k = 0.5 / max(sb, 0.05) * CN_LEAF_AREA;
    let scat = max(exp(-sqrt(CN_LEAF_ABS) * k) - vec3<f32>(exp(-k)), vec3<f32>(0.0));
    let light = look.key.xyz * sb * scat / LK_PI * share;
    return vec4<f32>(light, share);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_factor_is_the_discs_under_it_and_falls_to_the_side() {
        for (h, r) in [(4.0, 3.0), (6.0, 2.0), (2.0, 5.0)] {
            assert!((view_factor(h, 0.0, r) - r * r / (h * h + r * r)).abs() < 1e-12, "right under the disc");
            let mut last = view_factor(h, 0.0, r);
            for k in 1..40 {
                let f = view_factor(h, k as f64 * 0.5, r);
                assert!(f <= last + 1e-12 && f >= 0.0, "falls with the offset");
                last = f;
            }
            assert!(view_factor(h, r + REACH_HEIGHTS * h, r) < 0.02, "under 2 % past the reach");
        }
        assert_eq!(view_factor(0.0, 0.0, 3.0), 0.0);
        assert!(view_factor(1e-3, 0.0, 3.0) > 0.99, "a disc on the element hides it all");
    }

    #[test]
    fn the_crowns_optics_hold_their_sources() {
        // spherical leaves, no leaf area: everything through; a deep layer: nothing
        assert!((diffuse_transmittance(0.0) - 1.0).abs() < 1e-3);
        assert!(diffuse_transmittance(10.0) < 5e-3, "2 E3(5) = 0.0017");
        let o = crown_opacity();
        assert!((0.7..0.95).contains(&o), "a street tree's crown opacity {o}");
        // the scattered beam: green over red and blue (chlorophyll), a few % of the beam
        let s = scattered_down(52.0);
        assert!(s[1] > s[0] && s[1] > s[2], "{s:?}");
        assert!(s[1] > 0.02 && s[1] < 0.08, "{s:?}");
        // a lower sun's longer path through the crown passes less
        assert!(scattered_down(20.0)[1] < s[1]);
        // the crowns' share comes in with the physical daylight's own band
        assert_eq!(eo_look::phys::weight(DAY_SUN_DEG[0]), 0.0);
        assert!((eo_look::phys::weight(DAY_SUN_DEG[1]) - 1.0).abs() < 1e-12);
    }

    /// The global light 2 m north of the trunk, under the crown's shadow, over the open
    /// site's, for a crown (height, base, diameter) at a diffuse share `fd` of the open
    /// ground's light: the beam through the crown plus the sky the crown leaves.
    fn under_crown_global(t: [f64; 3], fd: f64, measured: bool) -> f64 {
        let (top, base, r) = (t[0], t[1], 0.5 * t[2]);
        let h = layer_y(base, top, measured);
        let hidden = (opacity_of(measured) * view_factor(h, 2.0, r)).min(max_hidden(measured));
        let beam = if measured { 0.5 * (BEAM_TRANSMISSIVITY_IN_LEAF[0] + BEAM_TRANSMISSIVITY_IN_LEAF[1]) } else { diffuse_transmittance(leaf_area_of(false)) };
        (1.0 - fd) * beam + fd * (1.0 - hidden)
    }

    /// The proof number of `--canopy-shade`: Takacs et al. 2016's five trees (Table 1) give,
    /// with the measured optics, a global light 2 m north of the trunk inside the measured
    /// 0.02-0.15 of the open site, at a clear sky's diffuse share of 0.10-0.25 (the plan's
    /// table: open shade 10-25 klx under a 100 klx sun). The inferred optics are printed beside.
    #[test]
    fn the_measured_crowns_shade_the_ground_as_the_measured_trees_do() {
        let [lo, hi] = GLOBAL_TRANSMISSIVITY_UNDER_CROWN;
        for t in TAKACS_TREES {
            for fd in [0.10, 0.25] {
                let on = under_crown_global(t, fd, true);
                let off = under_crown_global(t, fd, false);
                eprintln!("tree {t:?} diffuse share {fd}: measured optics {on:.3}, inferred optics {off:.3} (measured {lo}-{hi})");
                assert!((lo..=hi).contains(&on), "tree {t:?} at {fd}: {on:.3} outside {lo}-{hi}");
            }
        }
        // the leaf area the scattered beam takes passes the sky as the measured crown does
        let l = leaf_area_of(true);
        assert!((diffuse_transmittance(l) - (1.0 - opacity_of(true))).abs() < 1e-6, "{l}");
        assert!(l > leaf_area_of(false), "a measured crown is denser than the inferred one");
    }

    #[test]
    fn the_raster_hides_the_sky_under_a_crown_and_none_far_from_it() {
        let origin = [0.0, 0.0];
        let c = Crown { x: 100.0, z: 100.0, ground_y: 10.0, base_y: 13.0, top_y: 19.0, radius: 3.5, opacity: None };
        let m = raster(&[c], origin);
        let at = |x: f64, z: f64| m[(z / TEXEL_M) as usize * N + (x / TEXEL_M) as usize];
        let h = c.layer_y() - c.ground_y;
        let under = at(100.0, 100.0);
        let want = crown_opacity() * view_factor(h, 0.5f64.hypot(0.5), c.radius);
        assert!((under[0] as f64 - want).abs() < 1e-4, "{} against {want}", under[0]);
        assert_eq!(under[1], 13.0, "its base");
        assert_eq!(at(150.0, 150.0)[0], 0.0, "far from it");
        assert!(at(150.0, 150.0)[1] > 1.0e3, "no crown over it");
        // two crowns over one point: covers combined, under the cap, more than either
        let c2 = Crown { x: 101.0, ..c };
        let both = raster(&[c, c2], origin);
        let v = both[100 * N + 100][0];
        assert!(v > under[0] && (v as f64) <= MAX_HIDDEN + 1e-6);
        // an origin snapped to the grid, the eye near the middle
        let o = origin_for([1000.0, -1000.0]);
        assert_eq!(o, [992.0 - 128.0, -992.0 - 128.0]);
        assert!(reaches(&c, origin) && !reaches(&Crown { x: 400.0, ..c }, origin));
    }

    /// (`--canopy-shade`) Nested occluders: a street tree's crown seen from the road in front
    /// of the frontage behind it hides no sky the facade has not already hidden, while the
    /// ground under the crown keeps most of its shade (the facade hides only the low sky on
    /// its own side); over open ground (an empty skyline) the map is the one without walls.
    #[test]
    fn a_crown_in_front_of_a_facade_hides_no_more_sky_and_keeps_its_shade_under_it() {
        let origin = [0.0, 0.0];
        // a street tree: crown base 3.5 m, top 9 m, radius 3 m, its trunk at (100.5, 100.5)
        let c = Crown { x: 100.5, z: 100.5, ground_y: 0.0, base_y: 3.5, top_y: 9.0, radius: 3.0, opacity: None };
        let open = raster_nested(&[c], origin, true, None);
        let empty = Skyline::for_map(origin);
        assert_eq!(raster_nested(&[c], origin, true, Some(&empty)), open, "no buildings: the open-ground map");
        // the frontage 3.5 m behind the trunk, 12 m tall (a three-storey row), 80 m long
        let mut sk = Skyline::for_map(origin);
        sk.add_ring(&[[104.0, 60.0], [120.0, 60.0], [120.0, 140.0], [104.0, 140.0]], 12.0);
        assert_eq!(sk.height_at(104.5, 100.5), 12.0);
        assert_eq!(sk.height_at(103.5, 100.5), 0.0);
        let nested = raster_nested(&[c], origin, true, Some(&sk));
        let at = |m: &Vec<[f32; 2]>, x: usize, z: usize| m[z * N + x][0] as f64;
        // the sky a point keeps: the buildings' (the ambient volume's) times one less the map
        let kept = |m: &Vec<[f32; 2]>, x: usize, z: usize| {
            let vb = sky_above(&sk.horizon(origin[0] + x as f64 + 0.5, origin[1] + z as f64 + 0.5));
            (vb, vb * (1.0 - at(m, x, z)))
        };
        // the road 8 m in front of the trunk: the crown sits under the facade's horizon, so
        // the point keeps all the sky the buildings leave it
        let (road_open, road) = (at(&open, 92, 100), at(&nested, 92, 100));
        let (vb_road, kept_road) = kept(&nested, 92, 100);
        // under the crown, 1 m to the road side of the trunk: the buildings' sky less the
        // crown's part above the facade, as much shade as the walls-blind map gave
        let (vb, kept_under) = kept(&nested, 99, 100);
        let (_, kept_blind) = kept(&open, 99, 100);
        eprintln!("road 8 m out: {road_open:.4} -> {road:.4} (sky kept {kept_road:.3} of the buildings' {vb_road:.3}); under the crown: {:.4} -> {:.4}, sky kept {kept_under:.3} (walls-blind {kept_blind:.3}) of the buildings' {vb:.3}", at(&open, 99, 100), at(&nested, 99, 100));
        assert!(road_open > 0.01 && road < 1e-3 && (kept_road - vb_road).abs() < 1e-3, "in front of the facade: {road_open} -> {road}");
        assert!(vb < 0.9 && kept_under < 0.75 * vb, "under the crown the crown still shades: {kept_under} of {vb}");
        assert!((kept_under - kept_blind).abs() < 0.05 * vb, "under the crown: {kept_under} against {kept_blind}");
        // the band's light: all of it over a horizon under it, none under one over it
        assert_eq!(band_above(0.3, 0.6, 0.1), 1.0);
        assert_eq!(band_above(0.3, 0.6, 0.7), 0.0);
        let half = band_above(0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_4);
        assert!((half - 0.5).abs() < 1e-9, "45 degrees halves a level point's sky light: {half}");
    }

    /// The screen gather's crowns cap sits on its history's mean, not on the frame's own
    /// estimate: a frame's visibility lies past 1 by design (one slice weighted against two,
    /// surfaces_ao_gi.wgsl `gi_store`), so a cap each frame clipped open ground's mean under 1
    /// with no crown over it (light w2r1: the shaded road at Mission & 3rd 0.17 stop darker
    /// where the crowns' map was 0). The history's own arithmetic (eo-look screen_gi
    /// `HISTORY_WEIGHT`) over a frame estimate spread 0.6-1.4 round a mean of 1: capped per
    /// frame its mean falls by a tenth; capped after the blend at a share of 0 it stays.
    #[test]
    fn the_gather_caps_the_mean_not_the_frame() {
        use crate::look::{ShaderFeatures, ao_shader_source, with_shader_features};
        let w = eo_look::screen_gi::HISTORY_WEIGHT;
        let frames = 4000;
        let est = |k: usize| 1.0 + 0.4 * (2.0 * ((k as f64 * 0.618_033_988_75).fract()) - 1.0);
        let (mut per_frame, mut after, mut sum_pf, mut sum_af) = (1.0f64, 1.0f64, 0.0, 0.0);
        for k in 0..frames {
            per_frame = per_frame + w * (est(k).min(1.0 - 0.0) - per_frame);
            let share = 0.0;
            after = after + w * (est(k) - after);
            if share > 0.0 {
                after = after.min(1.0 - share);
            }
            if k >= frames / 2 {
                sum_pf += per_frame;
                sum_af += after;
            }
        }
        let (pf, af) = (sum_pf / (frames / 2) as f64, sum_af / (frames / 2) as f64);
        eprintln!("open ground's mean visibility: capped per frame {pf:.3}, after the history {af:.3}");
        assert!(pf < 0.92 && (af - 1.0).abs() < 0.01, "{pf} {af}");
        // and the shader does so: the gather's cap after its history blend, ao_main's alone per frame
        let on = with_shader_features(ShaderFeatures { canopy_light: true, screen_gi: true, sun_bounce: true, ..ShaderFeatures::NONE }, ao_shader_source);
        let blend = on.find("o = mix(h, raw, GI_HISTORY_WEIGHT);").expect("the gather's history blend");
        let cap = on.find("o.a = min(o.a, 1.0 - gi_cn_share);").expect("the crowns' cap on the mean");
        assert!(blend < cap && on[blend..cap].lines().count() < 12, "the cap follows the blend in gi_store");
        assert_eq!(on.matches("vis = min(vis, 1.0 - cn_over.w);").count(), 1, "only ao_main caps its own (clamped) estimate");
        assert_eq!(on.matches("gi_cn_share = cn_over.w;").count(), 1);
    }

    #[test]
    fn the_shader_text_declares_its_bindings_only_with_the_switch() {
        use crate::look::{ShaderFeatures, with_shader_features};
        for f in [ShaderFeatures::NONE, ShaderFeatures::ALL, ShaderFeatures { light_balance: true, ..ShaderFeatures::ALL }] {
            with_shader_features(f, || assert!(wgsl().is_empty() && !compiled(), "nothing without the switch"));
        }
        with_shader_features(ShaderFeatures { canopy_light: true, ..ShaderFeatures::ALL }, || {
            let s = wgsl();
            assert!(s.contains("@binding(10) var cn_map") && s.contains("@binding(11) var<uniform> cn_params") && s.contains("fn ao_canopy("));
        });
    }

    /// The occlusion pass (and its gather) composed with and without the switch, beside the
    /// passes that share its group: off, the pass is byte for byte what it is without the
    /// code (`--light-balance` alone adds nothing to it either); on, its stores call the
    /// crowns, the module validates and no group 0 binding is taken twice (the interior
    /// volumes' 9, the gather's 6-8, the sun bounce's 5).
    #[test]
    fn the_occlusion_pass_takes_the_crowns_only_with_the_switch() {
        use crate::look::{ShaderFeatures, ao_shader_source, with_shader_features};
        use wgpu::naga;
        let validate = |label: &str, src: &str| {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
        };
        let group0 = |src: &str| -> Vec<u32> {
            let mut b: Vec<u32> = src.match_indices("@group(0) @binding(").filter_map(|(i, m)| src[i + m.len()..].split(')').next()?.parse().ok()).collect();
            b.sort_unstable();
            b
        };
        let none = ShaderFeatures::NONE;
        for (label, base) in [
            ("bare", none),
            ("sun bounce", ShaderFeatures { sun_bounce: true, ..none }),
            ("screen gi + sun bounce", ShaderFeatures { screen_gi: true, sun_bounce: true, ..none }),
            ("interior volumes + screen gi + sun bounce", ShaderFeatures { interior_volumes: true, screen_gi: true, sun_bounce: true, ..none }),
            ("every feature", ShaderFeatures::ALL),
        ] {
            let off = with_shader_features(base, ao_shader_source);
            assert!(!off.contains("ao_canopy") && !off.contains("cn_map"), "{label}: nothing without the switch");
            assert_eq!(with_shader_features(ShaderFeatures { light_balance: true, ..base }, ao_shader_source), off, "{label}: --light-balance alone leaves the pass as it is");
            let on = with_shader_features(ShaderFeatures { canopy_light: true, ..base }, ao_shader_source);
            assert_eq!(on.matches("ao_canopy(").count(), 2 + usize::from(base.screen_gi), "{label}: its function and a call at each store");
            validate(label, &on);
            let b = group0(&on);
            let mut u = b.clone();
            u.dedup();
            assert_eq!(b, u, "{label}: a group 0 binding taken twice");
            let mut want = group0(&off);
            want.extend([BIND_MAP, BIND_PARAMS]);
            want.sort_unstable();
            assert_eq!(b, want, "{label}: the map's two bindings added, nothing else");
        }
    }

    /// The switch reaches the shaders only with the occlusion pass (`ao`), and a set
    /// compiled without it keeps it off (`ShaderFeatures::limit`).
    #[test]
    fn the_switch_needs_the_occlusion_pass() {
        use crate::look::{LookOptions, ShaderFeatures};
        let on = LookOptions { canopy_light: true, ao: true, ..LookOptions::default() };
        assert!(!LookOptions::default().canopy_light, "off by default");
        assert!(ShaderFeatures::of(&on, false, false, false).canopy_light);
        assert!(!ShaderFeatures::of(&LookOptions { ao: false, ..on }, false, false, false).canopy_light, "no occlusion pass, no crowns");
        assert!(!ShaderFeatures::of(&LookOptions::default(), false, false, false).canopy_light);
        assert!(!ShaderFeatures::NONE.limit(&on).canopy_light && !ShaderFeatures::ALL.limit(&on).canopy_light, "opt-in: ALL leaves it out");
        assert!(ShaderFeatures { canopy_light: true, ..ShaderFeatures::ALL }.limit(&on).canopy_light);
    }
}

/// (`--canopy-shade`) The atlas mip the sun's cut reads for a sprig's card, and the alpha it takes
/// there: a sprig in the atlas is three quarters open inside its card (73 to 84 %), so crowns passed
/// 8 to 31 % of the beam against a measured 1.3 to 5.3 %. At this mip and cut 53 to 67 % is open.
pub const SPRIG_MIP: u32 = 5;
pub const SPRIG_CUT: f32 = 0.04;

/// props_shadow.wgsl with the rule in force (`measured`).
pub(crate) fn shut_sprigs(source: String) -> String {
    if !measured() {
        return source;
    }
    source.replacen("const PR_S_SPRIG_SHUT: bool = false;", "const PR_S_SPRIG_SHUT: bool = true;", 1)
}

/// The traced card's mask under the same cut: scaled so that the cascades' `test` falls at `SPRIG_CUT`.
pub(crate) fn shut_mask(mut alpha: Vec<u8>, test: f32) -> Vec<u8> {
    for a in &mut alpha {
        *a = (f32::from(*a) * test / SPRIG_CUT).round().min(255.0) as u8;
    }
    alpha
}

#[path = "canopy/sprig_cover.rs"]
pub(crate) mod sprig_cover;

#[cfg(test)]
mod crown_ray_tests {
    use super::BEAM_TRANSMISSIVITY_IN_LEAF;
    use glam::{IVec3, Vec3};

    /// rt_scene.wgsl `rt_hash31`, `rt_vnoise3` and `rt_crown_transmission` mirrored.
    fn hash(p: IVec3) -> f32 {
        let mut h = (p.x as u32).wrapping_mul(374761393)
            .wrapping_add((p.y as u32).wrapping_mul(668265263))
            .wrapping_add((p.z as u32).wrapping_mul(2147483647));
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        h ^= h >> 16;
        (h & 0x00ff_ffff) as f32 / 16777216.0
    }

    fn noise(p: Vec3) -> f32 {
        let i = p.floor().as_ivec3();
        let f = p - p.floor();
        let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
        let c = |x, y, z| hash(i + IVec3::new(x, y, z));
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let near = mix(mix(c(0, 0, 0), c(1, 0, 0), u.x), mix(c(0, 1, 0), c(1, 1, 0), u.x), u.y);
        let far = mix(mix(c(0, 0, 1), c(1, 0, 1), u.x), mix(c(0, 1, 1), c(1, 1, 1), u.x), u.y);
        mix(near, far, u.z)
    }

    fn through(p: Vec3) -> f32 {
        let density = 0.60 * noise(p * 2.4) + 0.40 * noise(p * 6.8 + Vec3::new(13.7, 29.1, 7.3));
        let t = ((density - 0.364) / 0.04).clamp(0.0, 1.0);
        1.0 - t * t * (3.0 - 2.0 * t)
    }

    /// The beam through one face and through a crown's two, and the ground's light under a
    /// street tree, a closed park canopy and a bare tree as a share of sunlit ground (a clear
    /// noon whose sky is 12 % of it, ASSUMED; the sky hidden 60 %, 92 % and 60 %).
    #[test]
    fn the_sprig_cut_is_the_same_on_the_card_and_in_the_traced_mask() {
        let shader = crate::wgsl!("props_shadow.wgsl");
        assert!(shader.contains("in.uv, m.layer, 5.0).a * 10.5;") && super::SPRIG_MIP == 5);
        assert!((0.42 / super::SPRIG_CUT - 10.5).abs() < 1e-4);
        // alpha under the cut stays open, at or over it stops the sun
        let shut = super::shut_mask(vec![0, 9, 11, 200], 0.42);
        assert_eq!(shut.iter().map(|&a| f32::from(a) / 255.0 >= 0.42).collect::<Vec<_>>(), [false, false, true, true]);
    }

    #[test]
    fn a_crown_passes_the_measured_beam_in_flecks() {
        let (mut one, mut two, mut open, mut count) = (0.0f64, 0.0f64, 0usize, 0usize);
        for i in 0..60_000u32 {
            let p = Vec3::new((i % 40) as f32 * 1.37, (i / 40 % 40) as f32 * 1.91, (i / 1600) as f32 * 1.63);
            let a = through(p);
            one += f64::from(a);
            two += f64::from(a * through(p + Vec3::new(0.9, 2.1, 0.7)));
            open += usize::from(a == 0.0 || a == 1.0);
            count += 1;
        }
        let (one, two) = (one / count as f64, two / count as f64);
        let [lo, hi] = BEAM_TRANSMISSIVITY_IN_LEAF;
        assert!((lo..=hi).contains(&two), "{two}");
        assert!(open as f64 > 0.8 * count as f64, "flecks, not a veil: {open}");
        let ground = |beam: f64, hidden: f64| beam * 0.88 + (1.0 - hidden + hidden * beam) * 0.12;
        // (bare: the leafless beam 40 to 52 %, Konarska et al. 2014, as recalled, not re-read)
        let (street, park, bare) = (ground(two, 0.6), ground(lo, 0.92), ground(0.46, 0.6));
        println!("one face {:.1} %, two {:.1} %; ground: street tree {:.1} %, park {:.1} %, bare {:.0} %",
            100.0 * one, 100.0 * two, 100.0 * street, 100.0 * park, 100.0 * bare);
        assert!((0.02..=0.15).contains(&street) && park < street && bare > 0.4);
        assert!(crate::wgsl!("rt_scene.wgsl").contains("smoothstep(0.364, 0.404, density)"));
    }
}
