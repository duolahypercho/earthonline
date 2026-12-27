//! the bridges' night lights. The JS bridges, registry and pier
//! carry no light (README "Landmarks"); these are real-world light sources
//! placed on the ported models, each a `LandmarkLight` the sky slice's
//! clustered gather takes (eo_render::landmarks::sky_lamps).
//!
//! | Light | Where | Value | Source |
//! | --- | --- | --- | --- |
//! | Aviation obstruction lights | each tower leg's top, both bridges | 2,000 cd, aviation red, omni | FAA Advisory Circular 70/7460-1M, "Obstruction Marking and Lighting": the L-864 red obstruction beacon's night effective intensity, 2,000 cd. The beacon flashes (20-40 a minute); drawn steady here |
//! | Deck luminaires | both roadway edges, Golden Gate deck and the Bay Bridge's upper deck | a full-cutoff street luminaire: 30 lux pool peak (eo_sky photometry `LAMP_POOL_PEAK_LUX`, the street lamps' own value) from a 10 m head, 3,000 cd at the nadir; the street lamp role's colour | INFERRED head (10 m, a usual highway pole of 30-40 ft) and pitch (50 m, 5 mounting heights, the usual highway spacing ratio); the lamp model is the street slice's. The Golden Gate with `cable_detail`: the published 150 ft pitch on the ground plan (`gg_deck_pitch_m`), at the lamp standards' stations (none by the tower legs), in their heads |
//! | Necklace lights | along the Bay Bridge west span's two main cables | 600 cd each, warm white (3,000 K), every 15 m | The west span's cable ("necklace") lights, strung on its suspension cables for the bridge's 50th anniversary in 1986. INFERRED: pitch and intensity (a 7,500 lm source radiating evenly, 7,500 / 4 pi = 600 cd; at 160 cd, a 2,000 lm lamp, the string did not show from the Embarcadero at the night exposure) |
//!
//! | Tower floodlights (`BridgeFeatures::night`) | the Golden Gate towers above the deck | 24 x 400 W HPS, 6 a leg at the sidewalk, aimed up; a flux-conserving mean on the legs (`gg_floodlit`) | goldengate.org "Color & Art Deco Styling" (24 sidewalk-level lights, lit 22 June 1987); ANSI C78.42 S51 (50,000 lm) |
//! | Tower lights below the roadway (`BridgeFeatures::floods`) | the Golden Gate towers' legs under the deck | 12 a tower: 4 x 150 W, 4 x 250 W, 4 x 400 W HPS, on the pier round the legs, aimed up (`gg_floodlit_below`) | goldengate.org "Color & Art Deco Styling"; ANSI C78.42 S55 (16,000 lm), S50 (27,500 lm), S51. INFERRED: their placing and aim |
//! | Suspender LEDs (`BridgeFeatures::night`) | the west span's suspender ropes, both faces | 1 cd every 0.3 m, white, a slow sequence | "The Bay Lights" (25,000 LEDs on 300 cables, 2013), "Bay Lights 360" (about 48,000-50,000, both faces, 20 March 2026). INFERRED: the intensity |
//!
//! Intensities enter the gather as the props slice's lamp practicals do
//! (`intensity` is candela times `eo_sky::night::lamp_units_per_lux`). The
//! floods and the LEDs are shaded by the landmark surfaces and the wire pass
//! (eo-render landmarks_surface.wgsl `lm_floodlit`, landmarks_wire.wgsl
//! `lm_led`), not gathered: an up-aimed flood is not a street luminaire (the
//! gather would draw its source and a pool under it), and 48,000 LEDs are not
//! lamps for the clusters.

use crate::LandmarkLight;
use crate::data::LandmarksJs;
use crate::geometry::GroundGrid;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::{Mutex, OnceLock};

/// Pure-data, renderer-agnostic description of an architectural interior or
/// covered landmark volume (canopy, open arcade, double-deck lower roadway,
/// glasshouse gallery, pavilion overhang).
///
/// Plan coordinates use an orthonormal local frame rooted at `origin` (`[x, z]`,
/// world metres), spanning `[0, width]` along unit `axis_u` and `[0, depth]`
/// along unit `axis_v`, and `[floor_y, ceil_y]` vertically.
#[derive(Clone, Debug, PartialEq)]
pub struct InteriorVolumeSpec {
    /// Stable identifier (e.g. `"ggb_toll_plaza"`, `"bay_bridge_lower_deck_crest"`,
    /// `"ferry_building_arcade_west_south"`, `"conservatory_palm_dome"`).
    pub id: String,
    /// World-space `[x, z]` corner at local `(u = 0, v = 0)`, metres.
    pub origin: [f64; 2],
    /// Unit world XZ vector along `width` (`u`).
    pub axis_u: [f64; 2],
    /// Unit world XZ vector along `depth` (`v`).
    pub axis_v: [f64; 2],
    /// Extent along `axis_u`, metres.
    pub width: f64,
    /// Extent along `axis_v`, metres.
    pub depth: f64,
    /// Interior floor and ceiling world Y bounds, metres.
    pub floor_y: f64,
    pub ceil_y: f64,
    /// Soft portal/boundary fade margin, metres.
    pub portal_fade_m: f32,
    /// Fraction of direct sunlight blocked (`0.0` = sunlit glasshouse, `1.0` = opaque roof).
    pub seal_sun: f32,
    /// Fraction of outdoor sky IBL blocked (`0.35` = whitewashed glass filter, `0.85..1.0` = solid roof).
    pub seal_sky: f32,
    /// Linear indirect bounce tint and base irradiance floor for the enclosed volume.
    pub ambient_bounce_rgb: [f32; 3],
    pub ambient_irrad: f32,
    /// Exponential interior distance haze tint (linear RGB) and density (per metre; `0.0` = off).
    pub depth_haze_rgb: [f32; 3],
    pub depth_haze_density: f32,
    /// Enable interior micro-crevice GTAO inside this volume.
    pub micro_ao: bool,
    /// World-space parallax reflection box bounds `[x, y, z]` and local probe capture center.
    pub probe_box_min: [f64; 3],
    pub probe_box_max: [f64; 3],
    pub probe_pos: [f64; 3],
    /// Target interior camera exposure scale (`0.0` = keep outdoor auto-exposure).
    pub exposure_target: f32,
}

impl InteriorVolumeSpec {
    /// World-space conservative AABB `(min, max)` of the oriented plan box `[0..width] x [0..depth]`.
    pub fn aabb(&self) -> ([f64; 3], [f64; 3]) {
        let mut mn = [f64::INFINITY, self.floor_y, f64::INFINITY];
        let mut mx = [f64::NEG_INFINITY, self.ceil_y, f64::NEG_INFINITY];
        for (su, sv) in [(0.0, 0.0), (self.width, 0.0), (self.width, self.depth), (0.0, self.depth)] {
            let x = self.origin[0] + self.axis_u[0] * su + self.axis_v[0] * sv;
            let z = self.origin[1] + self.axis_u[1] * su + self.axis_v[1] * sv;
            mn[0] = mn[0].min(x);
            mn[2] = mn[2].min(z);
            mx[0] = mx[0].max(x);
            mx[2] = mx[2].max(z);
        }
        (mn, mx)
    }

    /// Whether a world point `[x, y, z]` lies inside this oriented interior volume.
    pub fn contains_world(&self, p: [f64; 3]) -> bool {
        if p[1] < self.floor_y || p[1] > self.ceil_y {
            return false;
        }
        let dx = p[0] - self.origin[0];
        let dz = p[2] - self.origin[1];
        let u = dx * self.axis_u[0] + dz * self.axis_u[1];
        let v = dx * self.axis_v[0] + dz * self.axis_v[1];
        u >= 0.0 && u <= self.width && v >= 0.0 && v <= self.depth
    }

    /// Structural validity check: finite values, orthonormal axes, positive extents, and ordered bounds.
    pub fn is_valid(&self) -> bool {
        let lu = self.axis_u[0].hypot(self.axis_u[1]);
        let lv = self.axis_v[0].hypot(self.axis_v[1]);
        let ortho = (self.axis_u[0] * self.axis_v[0] + self.axis_u[1] * self.axis_v[1]).abs();
        let finite = self.origin.iter().chain(&self.axis_u).chain(&self.axis_v)
            .chain(&self.probe_box_min).chain(&self.probe_box_max).chain(&self.probe_pos)
            .all(|v| v.is_finite())
            && self.width.is_finite() && self.depth.is_finite()
            && self.floor_y.is_finite() && self.ceil_y.is_finite()
            && self.seal_sun.is_finite() && self.seal_sky.is_finite()
            && self.depth_haze_density.is_finite() && self.exposure_target.is_finite();
        finite
            && !self.id.is_empty()
            && (lu - 1.0).abs() < 1e-4
            && (lv - 1.0).abs() < 1e-4
            && ortho < 1e-4
            && self.width > 0.0
            && self.depth > 0.0
            && self.ceil_y > self.floor_y
            && (0.0..=1.0).contains(&self.seal_sun)
            && (0.0..=1.0).contains(&self.seal_sky)
            && self.depth_haze_density >= 0.0
            && (0..3).all(|k| self.probe_box_max[k] > self.probe_box_min[k])
    }
}

/// Pure-data, renderer-agnostic static local reflection cubemap anchor with
/// world-space parallax box bounds (`pg_box_parallax` in `eo-render`).
#[derive(Clone, Debug, PartialEq)]
pub struct InteriorProbeSpec {
    /// Stable anchor identifier (e.g. `"ggb_toll_plaza"`, `"ggb_south_tower_deck"`).
    pub id: String,
    /// World-space cubemap capture center `[x, y, z]`, metres.
    pub pos: [f64; 3],
    /// World-space parallax projection box minimum `[x, y, z]`, metres.
    pub box_min: [f64; 3],
    /// World-space parallax projection box maximum `[x, y, z]`, metres.
    pub box_max: [f64; 3],
    /// Influence radius for probe-grid anchor selection, metres.
    pub radius_m: f32,
    /// Optional matching `InteriorVolumeSpec::id` (`None` for open-sky landmark probes).
    pub volume_id: Option<String>,
}

impl InteriorProbeSpec {
    pub fn is_valid(&self) -> bool {
        let finite = self.pos.iter().chain(&self.box_min).chain(&self.box_max).all(|v| v.is_finite())
            && self.radius_m.is_finite();
        finite
            && !self.id.is_empty()
            && self.radius_m > 0.0
            && (0..3).all(|k| {
                self.box_max[k] > self.box_min[k]
                    && self.pos[k] >= self.box_min[k]
                    && self.pos[k] <= self.box_max[k]
            })
    }
}

#[derive(Default)]
struct RecordedLandmarkLighting {
    bay_bridge_volumes: Option<Vec<InteriorVolumeSpec>>,
    bay_bridge_probes: Option<Vec<InteriorProbeSpec>>,
    ferry_volumes: Option<Vec<InteriorVolumeSpec>>,
    ferry_probes: Option<Vec<InteriorProbeSpec>>,
    ferry_lights: Option<Vec<LandmarkLight>>,
    conservatory_volumes: Vec<InteriorVolumeSpec>,
    conservatory_probes: Vec<InteriorProbeSpec>,
    conservatory_lights: Vec<LandmarkLight>,
    dolores_volumes: Vec<InteriorVolumeSpec>,
    dolores_probes: Vec<InteriorProbeSpec>,
    dolores_lights: Vec<LandmarkLight>,
}

fn lighting_store() -> &'static Mutex<RecordedLandmarkLighting> {
    static STORE: OnceLock<Mutex<RecordedLandmarkLighting>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(RecordedLandmarkLighting::default()))
}

pub(crate) fn record_bay_bridge_lighting(volumes: Vec<InteriorVolumeSpec>, probes: Vec<InteriorProbeSpec>) {
    let mut s = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    s.bay_bridge_volumes = Some(volumes);
    s.bay_bridge_probes = Some(probes);
}

pub(crate) fn record_ferry_lighting(volumes: Vec<InteriorVolumeSpec>, probes: Vec<InteriorProbeSpec>, lights: Vec<LandmarkLight>) {
    let mut s = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    s.ferry_volumes = Some(volumes);
    s.ferry_probes = Some(probes);
    s.ferry_lights = Some(lights);
}

pub(crate) fn record_conservatory_lighting(volumes: Vec<InteriorVolumeSpec>, probes: Vec<InteriorProbeSpec>, lights: Vec<LandmarkLight>) {
    let mut s = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    s.conservatory_volumes = volumes;
    s.conservatory_probes = probes;
    s.conservatory_lights = lights;
}

pub(crate) fn record_dolores_lighting(volumes: Vec<InteriorVolumeSpec>, probes: Vec<InteriorProbeSpec>, lights: Vec<LandmarkLight>) {
    let mut s = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    s.dolores_volumes = volumes;
    s.dolores_probes = probes;
    s.dolores_lights = lights;
}

pub(crate) fn clear_dolores_lighting() {
    let mut s = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    s.dolores_volumes.clear();
    s.dolores_probes.clear();
    s.dolores_lights.clear();
}

/// World-space AABB helper for an oriented XZ box `[0..width] x [0..depth]` and `[floor_y..ceil_y]`.
pub(crate) fn oriented_aabb(
    origin: [f64; 2],
    axis_u: [f64; 2],
    axis_v: [f64; 2],
    width: f64,
    depth: f64,
    floor_y: f64,
    ceil_y: f64,
) -> ([f64; 3], [f64; 3]) {
    let mut mn = [f64::INFINITY, floor_y, f64::INFINITY];
    let mut mx = [f64::NEG_INFINITY, ceil_y, f64::NEG_INFINITY];
    for (su, sv) in [(0.0, 0.0), (width, 0.0), (width, depth), (0.0, depth)] {
        let x = origin[0] + axis_u[0] * su + axis_v[0] * sv;
        let z = origin[1] + axis_u[1] * su + axis_v[1] * sv;
        mn[0] = mn[0].min(x);
        mn[2] = mn[2].min(z);
        mx[0] = mx[0].max(x);
        mx[2] = mx[2].max(z);
    }
    (mn, mx)
}

/// FAA AC 70/7460-1M, L-864 (red, night) effective intensity, candela.
pub const AVIATION_RED_CD: f64 = 2000.0;
/// Deck luminaire head over the deck, and the pitch along it, metres (INFERRED).
pub const DECK_HEAD_M: f64 = 10.0;
pub const DECK_PITCH_M: f64 = 50.0;
/// The Golden Gate's lamp posts, 1937: "150 ft, opposite each other on both
/// sides" (Strauss 1937; 128 posts: goldengate.org, "Color & Art Deco
/// Styling"), on the ground plan (`BridgeFeatures::cable_detail`).
pub const GG_LAMP_PITCH_FT: f64 = 150.0;

/// The Golden Gate deck luminaires' pitch: the published 150 ft on the ground
/// plan with `cable_detail`, else `DECK_PITCH_M`.
pub fn gg_deck_pitch_m() -> f64 {
    if crate::suspension::features().cable_detail { GG_LAMP_PITCH_FT * 0.3048 * eo_data::groundscale::scale() } else { DECK_PITCH_M }
}
/// Necklace lamp intensity (candela) and pitch along a main cable (metres), INFERRED.
pub const NECKLACE_CD: f64 = 600.0;
pub const NECKLACE_PITCH_M: f64 = 15.0;

/// Linear colour at unit luminance of an sRGB hex.
pub(crate) fn unit_luminance(hex: u32) -> [f32; 3] {
    let c = crate::geometry::srgb_hex(hex);
    let l = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    [(c[0] / l) as f32, (c[1] / l) as f32, (c[2] / l) as f32]
}

/// Aviation red (FAA / CIE aviation red: chromaticity near x 0.70, y 0.29), as an sRGB tone.
const AVIATION_RED_SRGB: u32 = 0xff1a0a;
/// 3,000 K lamp white, as an sRGB tone.
pub(crate) const WARM_WHITE_SRGB: u32 = 0xffd2a1;

pub(crate) fn light(pos: [f64; 3], base: [f64; 3], colour: [f32; 3], candela: f64, range: f64, angle: f64, penumbra: f64) -> LandmarkLight {
    LandmarkLight {
        meshed_lens: false,
        covered_road: false,
        pos,
        base,
        colour_linear: colour,
        intensity: (candela * eo_sky::night::lamp_units_per_lux()) as f32,
        range_m: range as f32,
        decay: 2.0,
        angle: angle as f32,
        penumbra: penumbra as f32,
        source_lift_m: 0.0,
    }
}

/// The street luminaire as the street slice's lamps are (eo_sky lights `street_lamp`):
/// the nadir intensity for its pool, its cutoff cone, range 2.6 heads.
fn deck_lamp(at: [f64; 2], deck_y: f64) -> LandmarkLight {
    let head = DECK_HEAD_M;
    let cutoff = eo_sky::lights::STREET_CUTOFF_DEG.to_radians();
    let peak = eo_sky::lights::STREET_PEAK_DEG.to_radians();
    let c = eo_sky::lights::street_lamp_color();
    light([at[0], deck_y + head, at[1]], [at[0], deck_y, at[1]], [c[0] as f32, c[1] as f32, c[2] as f32], eo_sky::photometry::nadir_candela_for_pool(head), head * 2.6, cutoff, 1.0 - peak / cutoff)
}

/// The two amber enclosures tested in the DOE/PNNL Golden Gate roadway
/// lighting study, appendices D and E (2012), in CIE 1931 x,y. Average at
/// equal photopic luminance so the tint does not change the lamp's candela.
pub fn golden_gate_lens() -> [f32; 3] {
    let a = eo_sky::lights::xy_unit_color(0.5588, 0.4337);
    let b = eo_sky::lights::xy_unit_color(0.5507, 0.4275);
    std::array::from_fn(|i| ((a[i] + b[i]) * 0.5) as f32)
}

/// A post-top luminaire of the street slice's pool photometry from a `head` m head (the grove's parking loop).
pub(crate) fn pool_lamp(at: [f64; 2], ground_y: f64, head: f64) -> LandmarkLight {
    let cutoff = eo_sky::lights::STREET_CUTOFF_DEG.to_radians();
    let peak = eo_sky::lights::STREET_PEAK_DEG.to_radians();
    let c = eo_sky::lights::street_lamp_color();
    light([at[0], ground_y + head, at[1]], [at[0], ground_y, at[1]], [c[0] as f32, c[1] as f32, c[2] as f32], eo_sky::photometry::nadir_candela_for_pool(head), head * 2.6, cutoff, 1.0 - peak / cutoff)
}

pub(crate) fn aviation(at: [f64; 2], top_y: f64) -> LandmarkLight {
    light([at[0], top_y + 0.6, at[1]], [at[0], top_y, at[1]], unit_luminance(AVIATION_RED_SRGB), AVIATION_RED_CD, 160.0, PI / 2.0, 0.0)
}

/// Candela of the steady red obstruction lamp (FAA L-810: 32.5 cd).
pub const OBSTRUCTION_RED_CD: f64 = 32.5;

/// The obstruction lamps of a building `height` m tall on `base_y` (FAA AC
/// 70/7460-1): none under 46 m; to 61 m a steady lamp at two far corners of the
/// roof; over it flashing lamps of 2,000 cd peak there (their phase in a
/// negative penumbra, read by `sky_lamps`) and steady markers at mid height.
/// Each a lamp on a 0.6 m pole that lights no wall.
pub fn tower_beacons(ring: &[[f64; 2]], base_y: f64, height: f64, phase: f64) -> Vec<LandmarkLight> {
    if height <= 45.7 || ring.len() < 3 {
        return Vec::new();
    }
    let n = ring.len() as f64;
    let c = ring.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / n, a[1] + p[1] / n]);
    let from = |q: [f64; 2]| ring.iter().copied().max_by(|a, b| (a[0] - q[0]).hypot(a[1] - q[1]).total_cmp(&(b[0] - q[0]).hypot(b[1] - q[1]))).unwrap_or(c);
    let a = from(c);
    let corners = [a, from(a)];
    let lamp = |at: [f64; 2], y: f64, cd: f64| {
        // 0.3 m in from the corner
        let d = (at[0] - c[0]).hypot(at[1] - c[1]).max(1e-6);
        let p = [at[0] - (at[0] - c[0]) / d * 0.3, at[1] - (at[1] - c[1]) / d * 0.3];
        let mut l = light([p[0], y + 0.6, p[1]], [p[0], y, p[1]], unit_luminance(AVIATION_RED_SRGB), cd, 0.5, PI / 2.0, 0.0);
        l.penumbra = -2.0; // a steady lamp (sky_fx.wgsl draws a beacon without halo)
        l
    };
    let mut out = Vec::new();
    for at in corners {
        if height <= 61.0 {
            out.push(lamp(at, base_y + height, OBSTRUCTION_RED_CD));
        } else {
            let mut top = lamp(at, base_y + height, AVIATION_RED_CD);
            top.penumbra = -(0.001 + phase.rem_euclid(1.0)) as f32;
            out.push(top);
            out.push(lamp(at, base_y + height * 0.5, OBSTRUCTION_RED_CD));
        }
    }
    out
}

#[cfg(test)]
mod beacon_tests {
    use super::*;

    #[test]
    fn lamps_follow_the_height_bands_and_stand_on_the_corners() {
        let ring = [[0.0, 0.0], [30.0, 0.0], [30.0, 20.0], [0.0, 20.0]];
        assert!(tower_beacons(&ring, 5.0, 40.0, 0.2).is_empty());
        let low = tower_beacons(&ring, 5.0, 55.0, 0.2);
        assert!(low.len() == 2 && low.iter().all(|l| l.penumbra == -2.0 && (l.pos[1] - 60.6).abs() < 1e-9));
        let high = tower_beacons(&ring, 5.0, 150.0, 0.2);
        assert_eq!(high.len(), 4);
        assert_eq!(high.iter().filter(|l| l.penumbra > -2.0 && l.intensity > 50.0 * low[0].intensity).count(), 2);
    }
}

/// Every bridge light, on the two bridges' own plans (the grounds they were built on).
pub fn bridge_lights(js: &LandmarksJs, gg_ground: &GroundGrid, bb_ground: &GroundGrid) -> Vec<LandmarkLight> {
    let mut out = Vec::new();
    let water = js.sea_level_y;
    // The Golden Gate: its four tower legs' tops and its deck's two edges.
    let g = &crate::golden_gate::data(js);
    let top = water + crate::data::num(&g.dimensions, "towerAboveWaterM");
    for key in ["south", "north"] {
        let legs = &g.tower_legs[key];
        out.push(aviation(legs.east, top));
        out.push(aviation(legs.west, top));
    }
    let site = crate::golden_gate::Site::new(g);
    let ground = |x: f64, z: f64| gg_ground.at(x, z);
    let plan = crate::golden_gate::plan(js, &site, &ground);
    let half = crate::data::num(&g.dimensions, "roadwayM") / 2.0;
    let curb = crate::data::num(&g.dimensions, "curbM");
    if crate::golden_gate::surveyed_surfaces() {
        let lens = golden_gate_lens();
        for lamp in crate::golden_gate::lamps::fixtures(&plan, crate::data::num(&g.dimensions, "widthM")) {
            let at = site.deck_point(lamp.station, lamp.head);
            // A given luminaire keeps its output when mounted at a different
            // height. Inverse-square falloff at the measured lens position
            // adjusts the pavement illuminance. Both tested shoeboxes took S50 lamps.
            let deck_y = plan.deck_top(lamp.station) + plan.crossfall(lamp.station, lamp.head);
            let mut light = deck_lamp(at, deck_y);
            light.pos[1] = plan.deck_top(lamp.station) + lamp.lens_height();
            if !lamp.tall {
                light.colour_linear = lens;
                light.meshed_lens = crate::golden_gate::emitting_lenses();
            }
            out.push(light);
        }
    } else if crate::suspension::features().cable_detail {
        // (`cable_detail`) at the lamp standards' stations (none by the tower legs), each luminaire where its
        // standard's head holds it (golden_gate.rs `lamp_stations`, `lamp_standard`).
        let (across, up) = crate::golden_gate::lamp2_luminaire(DECK_HEAD_M);
        for c in crate::golden_gate::lamp_stations(g, &plan) {
            let y = plan.deck_top(c);
            for s in [-half, half] {
                let mut l = deck_lamp(site.deck_point(c, s.signum() * (half + crate::golden_gate::LAMP2_CURB_OFFSET_M - across)), y);
                l.pos[1] = y + curb + up;
                out.push(l);
            }
        }
    } else {
        let mut c = plan.c_start + DECK_PITCH_M / 2.0;
        while c < plan.c_end {
            let y = plan.deck_top(c);
            for s in [-half, half] {
                out.push(deck_lamp(site.deck_point(c, s), y));
            }
            c += DECK_PITCH_M;
        }
    }
    // Warm tower-portal walkway underpass practical fill pools around the south and north
    // tower legs (where standard deck lamp poles are omitted).
    out.extend(gg_tower_portal_lights(js, gg_ground));
    // The Bay Bridge west span: its towers' leg tops, its upper deck's edges, the necklace on its main cables.
    let b = &crate::bay_bridge::data(js);
    let bground = |x: f64, z: f64| bb_ground.at(x, z);
    let bp = crate::bay_bridge::plan(js, &bground);
    let f = crate::bay_bridge::frame(b);
    let hp = crate::data::num(&b.dimensions, "halfPlaneM");
    let btop = water + b.tower_top_above_water_m;
    for (_, _, tc) in &bp.towers {
        for s in [-hp, hp] {
            out.push(aviation(f.point(*tc, s), btop));
        }
    }
    let bhalf = crate::data::num(&b.dimensions, "roadwayM") / 2.0;
    let aligned = crate::bay_bridge::align_upper_lights();
    for c in crate::bay_bridge::upper_lamp_stations(&bp) {
        let y = bp.deck_top(c);
        for side in [-1.0, 1.0] {
            let (s, head_y) = if aligned {
                let [s, head_y] = crate::bay_bridge::upper_lamp_lens(bhalf, side, y);
                (s, head_y)
            } else {
                (side * bhalf, y + DECK_HEAD_M)
            };
            let mut lamp = deck_lamp(f.point(c, s), y);
            lamp.pos[1] = head_y;
            out.push(lamp);
        }
    }
    if crate::bay_bridge::lower_lights::enabled() {
        let lamps = crate::bay_bridge::lower_lights::fixtures(&bp, hp, crate::data::num(&b.dimensions, "panelM"));
        out.extend(crate::bay_bridge::lower_lights::lights(&lamps, &bp, &f, 2. * bhalf));
    }
    let runs = crate::bay_bridge::main_cable_runs(js, &bp);
    let warm = unit_luminance(WARM_WHITE_SRGB);
    let mut c = bp.c_a + NECKLACE_PITCH_M / 2.0;
    while c < bp.c_b {
        if let Some(y) = crate::suspension::cable_height_at(&runs, c) {
            for s in [-hp, hp] {
                let p = f.point(c, s);
                out.push(light([p[0], y - 0.6, p[1]], [p[0], y, p[1]], warm, NECKLACE_CD, 30.0, PI / 2.0, 0.0));
            }
        }
        c += NECKLACE_PITCH_M;
    }
    out
}

/// The Golden Gate towers' floodlighting (`BridgeFeatures::night`), as the
/// landmark surface shades it: "24 sidewalk-level lights, with six at each of
/// the four tower legs" aimed up the towers (goldengate.org, "Color & Art
/// Deco Styling"; lit since 22 June 1987), 400 W high-pressure sodium
/// floodlights. A 400 W HPS lamp gives 50,000 lm (ANSI C78.42, lamp S51);
/// INFERRED: 60 % of it in the beam and half of that landing on the leg, over
/// the leg's two along faces and its outer face above the deck: the mean
/// illuminance `lux`, flux conserved, laid on the faces from 1.4 x at the deck
/// to 0.6 x at the top (the floods stand at the deck).
#[derive(Clone, Copy, Debug)]
pub struct Floodlit {
    /// The south tower's centre on the tower line (x, z), the span's axis, the main span.
    pub origin: [f64; 2],
    pub axis: [f64; 2],
    pub span: f64,
    pub half_plane: f64,
    pub deck_y: f64,
    pub top_y: f64,
    /// The largest half sizes of a leg above the deck (along the span, across it).
    pub half_along: f64,
    pub half_across: f64,
    pub lux: f64,
    /// Linear colour at unit luminance.
    pub colour: [f32; 3],
}

/// HPS lamp white (chromaticity near x 0.52, y 0.42; ~2,100 K), as an sRGB tone. INFERRED rendition.
const HPS_SRGB: u32 = 0xffa552;
/// ANSI C78.42 S51 (400 W HPS) rated initial lumens.
pub const HPS_400W_LM: f64 = 50_000.0;
pub const FLOODS_PER_LEG: f64 = 6.0;

pub fn gg_floodlit(js: &LandmarksJs) -> Floodlit {
    let g = crate::golden_gate::data(js);
    let d = &g.dimensions;
    let site = crate::golden_gate::Site::new(&g);
    let water = js.sea_level_y;
    let deck_y = water + crate::data::num(d, "roadwayAtTowerM");
    let top_y = water + crate::data::num(d, "towerAboveWaterM");
    let above: Vec<&[f64; 4]> = g.leg_stages.iter().filter(|s| water + s[1] > deck_y).collect();
    let half_along = above.iter().map(|s| s[3] / 2.0).fold(0.0, f64::max);
    let half_across = above.iter().map(|s| s[2] / 2.0).fold(0.0, f64::max);
    // The lit area of one leg: its two along faces (the leg's width across) and its outer face (its depth along), stage by stage.
    let area: f64 = above.iter().map(|s| (2.0 * s[2] + s[3]) * ((water + s[1]).min(top_y) - (water + s[0]).max(deck_y)).max(0.0)).sum();
    let lux = FLOODS_PER_LEG * HPS_400W_LM * 0.6 * 0.5 / area.max(1.0);
    Floodlit { origin: site.south_tower, axis: site.axis, span: site.main_span_measured, half_plane: site.half_plane, deck_y, top_y, half_along, half_across, lux, colour: unit_luminance(HPS_SRGB) }
}

/// The west span's suspender LEDs (`BridgeFeatures::night`): "The Bay Lights",
/// 25,000 white LEDs on 300 vertical cables (2013; Architect, "25,000 LEDs
/// Light Up the San Francisco-Oakland Bay Bridge"), relit on 20 March 2026 as
/// "Bay Lights 360" with about 48,000-50,000 on both faces of the cables
/// (KQED; SFist). 25,000 / 300 is 83 a cable face; over a mean cable of about
/// 25 m that is one every 0.3 m. INFERRED: 1 cd an LED seen from the side
/// (a diffused white node of a few tens of lumens; at 3 cd every rope burnt
/// out white from the Embarcadero and the sequence did not read).
pub const LED_CD: f64 = 1.0;
pub const LED_PITCH_M: f64 = 0.3;

/// (`--long-reflections`) Lights drawn as lit surfaces, with no lamp record,
/// that the water still mirrors: set by the landmark build, read for the
/// columns alone (they light nothing else). `intensity` in candela.
static REFLECTION: std::sync::Mutex<Vec<LandmarkLight>> = std::sync::Mutex::new(Vec::new());

pub fn set_reflection_lights(lights: Vec<LandmarkLight>) {
    *REFLECTION.lock().unwrap_or_else(|e| e.into_inner()) = lights;
}

pub fn reflection_lights() -> Vec<LandmarkLight> {
    REFLECTION.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The mean lit share of the Bay Lights' sequence (landmarks_wire.wgsl
/// `lm_led_bands`: two trains of bands, broken into runs down the ropes).
const LED_MEAN_LIT: f64 = 0.24;
/// The strings are summed a point every so far along each cable plane (m).
const LED_POINT_M: f64 = 30.0;

/// The west span's suspender LEDs as points for their reflections: each
/// stands for `LED_POINT_M` of one plane's ropes, at half their height.
pub fn bay_led_points(js: &LandmarksJs) -> Vec<LandmarkLight> {
    let b = &crate::bay_bridge::data(js);
    let p = crate::bay_bridge::plan(js, &|_, _| js.sea_level_y);
    let f = crate::bay_bridge::frame(b);
    let hp = crate::data::num(&b.dimensions, "halfPlaneM");
    let spacing = crate::data::num(&b.dimensions, "suspenderSpacingM");
    let runs = crate::bay_bridge::main_cable_runs(js, &p);
    let white = unit_luminance(0xf2f6ff);
    let mut out = Vec::new();
    let mut c = p.c_a + LED_POINT_M / 2.0;
    while c < p.c_b {
        if let Some(top) = crate::suspension::cable_height_at(&runs, c) {
            let deck = p.deck_top(c);
            // LEDs on the ropes of this stretch of one plane
            let leds = (top - deck).max(0.0) / LED_PITCH_M * LED_POINT_M / spacing;
            let cd = leds * LED_CD * LED_MEAN_LIT;
            if cd > 1.0 {
                for s in [-hp, hp] {
                    let q = f.point(c, s);
                    let y = 0.5 * (top + deck);
                    out.push(light([q[0], y, q[1]], [q[0], deck, q[1]], white, cd, 30.0, PI / 2.0, 0.0));
                }
            }
        }
        c += LED_POINT_M;
    }
    out
}

/// A lit crown or roofline as one point for its reflection: `area` m2 of
/// luminance `cd_m2` seen from the side.
pub(crate) fn crown_point(at: [f64; 3], colour_srgb: u32, cd_m2: f64, area: f64) -> LandmarkLight {
    light(at, [at[0], at[1] - 1.0, at[2]], unit_luminance(colour_srgb), cd_m2 * area, 30.0, PI / 2.0, 0.0)
}

/// A moored vessel's all-round anchor light (COLREG Annex I: seen 3 nautical
/// miles, at least 12 cd), at `at`.
pub(crate) fn anchor_light(at: [f64; 3]) -> LandmarkLight {
    light(at, [at[0], at[1] - 1.0, at[2]], unit_luminance(WARM_WHITE_SRGB), 12.0, 12.0, PI / 2.0, 0.0)
}

/// The west span's frame origin (W2) and axis (for the LEDs' sequence along it).
pub fn bay_axis(js: &LandmarksJs) -> ([f64; 2], [f64; 2]) {
    let f = crate::bay_bridge::frame(&js.bay_bridge_west);
    (f.origin, f.axis)
}

/// One of a Golden Gate tower's floods (`BridgeFeatures::floods`), in the
/// tower's own frame: `c` along the span from the tower's centre line, `s`
/// across it (+ to the frame's right), `y` world height.
#[derive(Clone, Copy, Debug)]
pub struct Flood {
    pub pos: [f64; 3],
    /// Unit aim (c, s, y).
    pub aim: [f64; 3],
    /// One of the 12 below the roadway (on the pier, lighting the legs up to
    /// the deck's underside), else one of the 12 at the sidewalk.
    pub below: bool,
}

/// Rated initial lumens of the 150 W and 250 W high-pressure sodium lamps
/// (ANSI C78.42 lamps S55 and S50, as the lamp makers' catalogues rate them).
pub const HPS_150W_LM: f64 = 16_000.0;
pub const HPS_250W_LM: f64 = 27_500.0;

/// The 12 lights each tower carries below the roadway: four of 150 W, four of
/// 250 W and four of 400 W, high-pressure sodium (goldengate.org, "Color &
/// Art Deco Styling"), so half that flux a leg.
pub fn gg_below_lumens_per_leg() -> f64 {
    4.0 * (HPS_150W_LM + HPS_250W_LM + HPS_400W_LM) / 2.0
}

/// The legs under the deck as the below-roadway lights light them
/// (`BridgeFeatures::floods`): from the pier's top (`base_y`) to the deck's
/// underside (`under_y`, the stiffening truss's bottom chord), the mean
/// illuminance `lux` over the same three faces a leg as above the deck, with
/// the same utilisation (0.6 of the lamps' flux in the beams, half of it on
/// the leg).
#[derive(Clone, Copy, Debug)]
pub struct FloodlitBelow {
    pub base_y: f64,
    pub under_y: f64,
    pub lux: f64,
}

pub fn gg_floodlit_below(js: &LandmarksJs) -> FloodlitBelow {
    let g = crate::golden_gate::data(js);
    let d = &g.dimensions;
    let water = js.sea_level_y;
    let deck_y = water + crate::data::num(d, "roadwayAtTowerM");
    let under_y = deck_y - crate::data::num(d, "trussDepthM");
    let base_y = water + g.leg_stages.iter().map(|s| s[0]).fold(f64::MAX, f64::min);
    let area: f64 = g.leg_stages.iter().map(|s| (2.0 * s[2] + s[3]) * ((water + s[1]).min(under_y) - (water + s[0]).max(base_y)).max(0.0)).sum();
    FloodlitBelow { base_y, under_y, lux: gg_below_lumens_per_leg() * 0.6 * 0.5 / area.max(1.0) }
}

/// A Golden Gate tower's floods as placed sources: the 12 sidewalk-level
/// lights pointed up each tower, six at each leg, and the 12 below the
/// roadway (goldengate.org, "Color & Art Deco Styling"). The sidewalk ones
/// stand on the sidewalk that wraps each leg's outside (the walkway round
/// the leg: golden_gate.rs `tower_walkways`). INFERRED: two on each of the
/// leg's three faces the sidewalk passes (its outer face and its two faces
/// along the span), at the sidewalk's outer edge less 0.3 m, at 0.45 of the
/// face's half width either side of its middle, each aimed up its own face
/// with 3 deg of tilt toward it; the below-roadway ones in the same layout on
/// the pier's top, 1 m off the leg's base. The beams' spread and the face
/// illuminance they lay are `FLOOD_*` below, `Floodlit::lux` and
/// `FloodlitBelow::lux`. The first 12 returned are the sidewalk's.
pub fn gg_tower_floods(js: &LandmarksJs) -> (Vec<Flood>, Floodlit) {
    let f = gg_floodlit(js);
    let g = crate::golden_gate::data(js);
    let d = &g.dimensions;
    let sidewalk = crate::data::num(d, "sidewalkM");
    let curb = crate::data::num(d, "curbM");
    let y = f.deck_y + curb;
    let (hp, ha, hx) = (f.half_plane, f.half_along, f.half_across);
    let out = (sidewalk - 0.3).max(0.5);
    let tilt = 3f64.to_radians();
    let up = |dc: f64, ds: f64| {
        let (sn, cs) = (tilt.sin(), tilt.cos());
        [dc * sn, ds * sn, cs]
    };
    let mut v = Vec::new();
    for side in [-1.0, 1.0] {
        let leg = side * hp;
        // the outer face (normal +side across): floods outboard of it, aimed up and in toward it.
        for k in [-0.45, 0.45] {
            v.push(Flood { pos: [k * ha, leg + side * (hx + out), y], aim: up(0.0, -side), below: false });
        }
        // the two faces along the span (normal +-c): floods beyond each, aimed back toward it.
        for along in [-1.0, 1.0] {
            for k in [-0.45, 0.45] {
                v.push(Flood { pos: [along * (ha + out), leg + k * hx, y], aim: up(-along, 0.0), below: false });
            }
        }
    }
    // Below the roadway: on the pier's top round the leg's base stage.
    let below = gg_floodlit_below(js);
    let base = g.leg_stages.iter().fold(g.leg_stages[0], |a, s| if s[0] < a[0] { *s } else { a });
    let (bx, ba) = (base[2] / 2.0, base[3] / 2.0);
    let (yb, off) = (below.base_y + 0.3, 1.0);
    for side in [-1.0, 1.0] {
        let leg = side * hp;
        for k in [-0.45, 0.45] {
            v.push(Flood { pos: [k * ba, leg + side * (bx + off), yb], aim: up(0.0, -side), below: true });
        }
        for along in [-1.0, 1.0] {
            for k in [-0.45, 0.45] {
                v.push(Flood { pos: [along * (ba + off), leg + k * bx, yb], aim: up(-along, 0.0), below: true });
            }
        }
    }
    (v, f)
}

/// The floods' beams (INFERRED: a wide-flood NEMA type 5-6 distribution,
/// full intensity within 20 deg of the aim, none past 32 deg).
pub const FLOOD_INNER_DEG: f64 = 20.0;
pub const FLOOD_OUTER_DEG: f64 = 32.0;
/// The face illuminance up the tower relative to its mean over the height
/// above the deck: 1.35 at the deck to 0.65 at the top (mean 1), the
/// floods stand at the deck, so the faces dim upward. INFERRED: the
/// floods' combined aim (not published), set to about half at the top.
pub const FLOOD_PROFILE: [f64; 2] = [1.35, -0.7];

/// Warm amber-gold colour for the Golden Gate tower-portal walkway underpass
/// fill pools (~2,400 K, `r / g < 2.3` so never confused with L-864 aviation red).
const GG_PORTAL_WARM_SRGB: u32 = 0xffb464;
/// Tower-portal walkway fill intensity (candela) and reach (metres).
pub const GG_PORTAL_FILL_CD: f64 = 520.0;
pub const GG_PORTAL_FILL_RANGE_M: f64 = 18.0;

/// Warm practical fill pools mounted around the South and North tower-portal
/// walkway bends of the Golden Gate Bridge (east and west sidewalks, where
/// regular roadway lamp standards are absent). Uses `FRAC_PI_2` soft
/// hemispherical spread (`LampKind::Point`) so roadway lamp-station counts
/// remain exact.
pub fn gg_tower_portal_lights(js: &LandmarksJs, gg_ground: &GroundGrid) -> Vec<LandmarkLight> {
    let g = crate::golden_gate::data(js);
    let d = &g.dimensions;
    let site = crate::golden_gate::Site::new(&g);
    let ground = |x: f64, z: f64| gg_ground.at(x, z);
    let plan = crate::golden_gate::plan(js, &site, &ground);
    let water = js.sea_level_y;
    let stage = g
        .leg_stages
        .iter()
        .find(|s| plan.y_tower - water >= s[0] && plan.y_tower - water < s[1])
        .unwrap_or(&g.leg_stages[2]);
    let leg_half_across = stage[2] * 0.5;
    let leg_half_along = stage[3] * 0.5;
    let curb_m = crate::data::num(d, "curbM");
    let sidewalk_m = crate::data::num(d, "sidewalkM");
    let road_half = crate::data::num(d, "roadwayM") * 0.5;
    let leg_outer = site.half_plane + leg_half_across;
    let colour = unit_luminance(GG_PORTAL_WARM_SRGB);
    let mut out = Vec::with_capacity(12);
    for tower_c in [0.0, plan.l] {
        for sgn in [-1.0_f64, 1.0] {
            // Outer walkway bay wrapping the tower leg + south/north portal approach bays.
            let spots = [
                (tower_c, sgn * (leg_outer + sidewalk_m * 0.5)),
                (tower_c - leg_half_along - 2.4, sgn * (road_half + sidewalk_m * 0.5)),
                (tower_c + leg_half_along + 2.4, sgn * (road_half + sidewalk_m * 0.5)),
            ];
            for (c, s) in spots {
                let p = site.deck_point(c, s);
                let walk_y = plan.deck_top(c) + curb_m;
                out.push(light(
                    [p[0], walk_y + 4.2, p[1]],
                    [p[0], walk_y, p[1]],
                    colour,
                    GG_PORTAL_FILL_CD,
                    GG_PORTAL_FILL_RANGE_M,
                    FRAC_PI_2,
                    0.35,
                ));
            }
        }
    }
    out
}

/// Static local reflection cubemap probe anchor on the Golden Gate Bridge South
/// Tower deck so wet asphalt, riveted tower collars, stainless safety-net
/// brackets, and vehicles reflect the International Orange tower legs & cables.
pub fn gg_south_tower_deck_probe(js: &LandmarksJs) -> InteriorProbeSpec {
    let g = crate::golden_gate::data(js);
    let d = &g.dimensions;
    let site = crate::golden_gate::Site::new(&g);
    let deck_y = js.sea_level_y + crate::data::num(d, "roadwayAtTowerM");
    let p = site.deck_point(0.0, 0.0);
    let half_along = 48.0;
    let half_across = crate::data::num(d, "widthM") * 0.5 + 12.0;
    let origin = [
        p[0] - site.axis[0] * half_along - site.across[0] * half_across,
        p[1] - site.axis[1] * half_along - site.across[1] * half_across,
    ];
    let (box_min, box_max) = oriented_aabb(
        origin,
        site.axis,
        site.across,
        half_along * 2.0,
        half_across * 2.0,
        deck_y - 2.5,
        deck_y + 44.0,
    );
    InteriorProbeSpec {
        id: "ggb_south_tower_deck".into(),
        pos: [p[0], deck_y + 3.2, p[1]],
        box_min,
        box_max,
        radius_m: 96.0,
        volume_id: None,
    }
}

/// Collect every upgraded landmark's pure-data `InteriorVolumeSpec` (Golden
/// Gate Bridge Toll Plaza canopy, Bay Bridge West Span lower deck, Ferry
/// Building ground-floor open arcades, Conservatory of Flowers walkable
/// 5-gallery interior, and Mission Dolores Park pavilion/clubhouse overhangs).
///
/// Renderer-agnostic (zero dependency on `eo-render`) so `eo-app` can register
/// all upgraded landmarks into `eo_render::interior_volumes` in ~10 lines.
pub fn all_landmark_interior_volumes() -> Vec<InteriorVolumeSpec> {
    let js = LandmarksJs::get();
    let mut out = Vec::new();
    // 1. Golden Gate Bridge Toll Plaza canopy (main + high canopy tiers)
    out.extend(crate::golden_gate::toll_plaza::interior_volumes());
    // 2. Bay Bridge West Span lower deck (recorded built plan, or default NAVD88 survey plan)
    let store = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = &store.bay_bridge_volumes {
        out.extend(v.iter().cloned());
    } else {
        let bp = crate::bay_bridge::plan(js, &|_, _| js.sea_level_y);
        out.extend(crate::bay_bridge::lower_deck_volumes(js, &bp));
    }
    // 3. Ferry Building ground-floor open arcades
    if crate::features::ferry_building() {
        if let Some(v) = &store.ferry_volumes {
            out.extend(v.iter().cloned());
        } else {
            let default_base_y = eo_water::shoreline::SEA_LEVEL_Y + 2.4;
            out.extend(crate::ferry_building::interior_volumes(default_base_y));
        }
    }
    // 4. Conservatory of Flowers walkable 5-gallery glasshouse (when built)
    out.extend(store.conservatory_volumes.iter().cloned());
    // 5. Mission Dolores Park pavilion/clubhouse overhangs (when built & enabled)
    if crate::dolores_park::enabled() {
        out.extend(store.dolores_volumes.iter().cloned());
    }
    out
}

/// Collect every upgraded landmark's local reflection cubemap probe anchor
/// (`ggb_toll_plaza`, `ggb_south_tower_deck`, Bay Bridge lower deck, Ferry
/// Building open arcade, Conservatory octagonal mirror lily-basin, and Dolores
/// Park pavilion overhangs).
pub fn all_landmark_interior_probes() -> Vec<InteriorProbeSpec> {
    let js = LandmarksJs::get();
    let mut out = Vec::new();
    // 1. Golden Gate Bridge Toll Plaza + South Tower Deck
    out.push(crate::golden_gate::toll_plaza::interior_probe());
    out.push(gg_south_tower_deck_probe(js));
    // 2. Bay Bridge West Span lower deck
    let store = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = &store.bay_bridge_probes {
        out.extend(p.iter().cloned());
    } else {
        let bp = crate::bay_bridge::plan(js, &|_, _| js.sea_level_y);
        out.extend(crate::bay_bridge::lower_deck_probes(js, &bp));
    }
    // 3. Ferry Building open arcade
    if crate::features::ferry_building() {
        if let Some(p) = &store.ferry_probes {
            out.extend(p.iter().cloned());
        } else {
            let default_base_y = eo_water::shoreline::SEA_LEVEL_Y + 2.4;
            out.extend(crate::ferry_building::interior_probes(default_base_y));
        }
    }
    // 4. Conservatory of Flowers central octagonal mirror lily-basin
    out.extend(store.conservatory_probes.iter().cloned());
    // 5. Mission Dolores Park pavilion/clubhouse overhangs
    if crate::dolores_park::enabled() {
        out.extend(store.dolores_probes.iter().cloned());
    }
    out
}

/// A landmark's eave: the line its lamps hang on, from `a` to `b` in world
/// metres at the lamps' own height, over ground at `ground_y`.
#[derive(Clone, Copy, Debug)]
pub struct Eave {
    pub a: [f64; 3],
    pub b: [f64; 3],
}

/// Lamps' spacing along an eave, candela and reach (INFERRED from night
/// photographs of the city's tiled gates and pavilions: a warm lamp every
/// bracket bay, lighting the brackets, the roof's edge and the posts below).
const EAVE_SPACING_M: f64 = 1.5;
const EAVE_CD: f64 = 28.0;
const EAVE_RANGE_M: f64 = 6.5;
/// A lamp hung hidden under what it is mounted on says so by its `base`: the
/// mount above it, not the ground below. No lens or halo is drawn for it
/// (eo-render `sky_lamps`); only its light on the surfaces is seen.
const EAVE_MOUNT_M: f64 = 0.3;

/// `--eave-lamps` (off by default): landmarks with eaves carry lamps under
/// them, lit after dusk with every other landmark light (`sky_lamps`).
pub fn eave_lamps_on() -> bool {
    let args: Vec<String> = std::env::args().collect();
    args.iter().rev().find(|a| *a == "--eave-lamps" || *a == "--no-eave-lamps").is_some_and(|a| a == "--eave-lamps")
}

/// The one rule for a building's eave lamps: warm lamps evenly along each
/// eave, half a spacing in from its ends, lighting all round.
pub(crate) fn eave_lamps(eaves: &[Eave]) -> Vec<LandmarkLight> {
    let colour = unit_luminance(WARM_WHITE_SRGB);
    let mut out = Vec::new();
    for e in eaves {
        let len = (e.b[0] - e.a[0]).hypot(e.b[2] - e.a[2]);
        let n = (len / EAVE_SPACING_M).round().max(1.0) as usize;
        for i in 0..n {
            let t = (i as f64 + 0.5) / n as f64;
            let p = [0, 1, 2].map(|k| e.a[k] + (e.b[k] - e.a[k]) * t);
            out.push(light(p, [p[0], p[1] + EAVE_MOUNT_M, p[2]], colour, EAVE_CD, EAVE_RANGE_M, PI, 0.0));
        }
    }
    out
}

/// Collect every upgraded landmark's interior/covered practical lights NOT
/// already pushed into `LandmarkSet::lights` (Golden Gate Toll Plaza under-canopy
/// lane downlights, Ferry Building recessed arcade ceiling practicals,
/// Conservatory warm dusk/night architectural uplights, and Dolores Park
/// pavilion under-eave practicals).
///
/// Every entry follows the exact `LandmarkLight` photometric convention
/// (`intensity = candela * eo_sky::night::lamp_units_per_lux()`).
pub fn all_landmark_interior_lights() -> Vec<LandmarkLight> {
    let mut out = Vec::new();
    // 1. Golden Gate Toll Plaza under-canopy lane downlights
    out.extend(crate::golden_gate::toll_plaza::canopy_lights());
    let store = lighting_store().lock().unwrap_or_else(|e| e.into_inner());
    // 2. Ferry Building recessed arcade ceiling practicals
    if crate::features::ferry_building() {
        if let Some(l) = &store.ferry_lights {
            out.extend(l.iter().copied());
        } else {
            let default_base_y = eo_water::shoreline::SEA_LEVEL_Y + 2.4;
            out.extend(crate::ferry_building::arcade_lights(default_base_y));
        }
    }
    // 3. Conservatory of Flowers warm dusk/night architectural uplights
    out.extend(store.conservatory_lights.iter().copied());
    // 4. Dolores Park pavilion/clubhouse under-eave practicals
    if crate::dolores_park::enabled() {
        out.extend(store.dolores_lights.iter().copied());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_landmark_interior_volumes_probes_and_lights_are_valid_and_within_budget() {
        let vols = all_landmark_interior_volumes();
        let probes = all_landmark_interior_probes();
        let lights = all_landmark_interior_lights();
        assert!(!vols.is_empty(), "expected landmark interior volumes");
        assert!(vols.len() <= 24, "keep landmark volumes well under 32-slot SSBO cap, got {}", vols.len());
        assert!(vols.iter().any(|v| v.id == "ggb_toll_plaza"));
        assert!(vols.iter().any(|v| v.id.starts_with("bay_bridge_lower_deck")));
        assert!(vols.iter().any(|v| v.id.starts_with("ferry_building_arcade")));
        for v in &vols {
            assert!(v.is_valid(), "invalid InteriorVolumeSpec: {v:?}");
            assert!(v.contains_world(v.probe_pos), "volume {} probe_pos outside volume", v.id);
        }
        assert!(probes.iter().any(|p| p.id == "ggb_toll_plaza"));
        assert!(probes.iter().any(|p| p.id == "ggb_south_tower_deck"));
        assert!(probes.iter().any(|p| p.id.starts_with("bay_bridge_lower_deck")));
        assert!(probes.iter().any(|p| p.id.starts_with("ferry_building_arcade")));
        for p in &probes {
            assert!(p.is_valid(), "invalid InteriorProbeSpec: {p:?}");
        }
        assert!(lights.len() >= 8, "expected Toll Plaza + Ferry arcade practicals, got {}", lights.len());
        for l in &lights {
            assert!(l.pos.iter().all(|v| v.is_finite()) && l.intensity > 0.0 && l.range_m > 0.0);
        }
    }

    #[test]
    fn gg_tower_portal_lights_stay_distinct_from_deck_spots_and_aviation_beacons() {
        let js = LandmarksJs::get();
        let gg = crate::set::ground_of(js, "golden-gate-bridge", &|_, _| Some(0.0));
        let portal = gg_tower_portal_lights(js, &gg);
        assert_eq!(portal.len(), 12, "3 walkway fill pools per leg across 4 tower legs");
        for l in &portal {
            assert!(l.angle >= 1.5, "portal fill uses point/hemisphere spread so deck spot counts stay exact");
            assert!(l.colour_linear[0] < 3.0 * l.colour_linear[1], "warm amber fill must stay distinct from aviation red");
            assert!(l.intensity > 0.0 && l.pos[1] > l.base[1]);
        }
    }
}

#[cfg(test)]
mod reflection_tests {
    #[test]
    fn the_led_strings_are_points_along_both_planes_of_the_west_span() {
        let js = crate::LandmarksJs::get();
        let led = super::bay_led_points(js);
        let total: f64 = led.iter().map(|l| f64::from(l.intensity)).sum();
        eprintln!("bay LEDs: {} points, {total:.0} in the lights' intensity units", led.len());
        assert!(led.len() > 80 && led.len() % 2 == 0, "{}", led.len());
        assert!(led.iter().all(|l| l.pos[1] > js.sea_level_y + 20.0));
    }
}
