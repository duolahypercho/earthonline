//! West Bay lower roadway lighting. California Highways and Public Works,
//! March–April 1964, p. 51, shows the two rows mounted to the longitudinal
//! stringers in alternate panels and gives their mean roadway illuminance.
//! https://libraryarchives.metro.net/DPGTL/Californiahighways/chpw_1964_marapr.pdf#page=53
//! BATA's January 2025 Toll Bridge Report lists LED lighting on this deck.
//! The present fixtures' dimensions, color and angular distribution are estimated.
use super::{DECK_SLAB_M, Plan, STRINGER_M, STRINGERS};
use crate::LandmarkLight;
use crate::geometry::{MeshArrays, Rgb};
use crate::suspension::{Frame, stations};

pub fn enabled() -> bool {
    super::road_review().lower
}

pub fn linear_lenses() -> bool {
    super::road_review().linear
}

// Lower bound for a Lambertian diffuser supplying one panel's average
// maintained illumination. Area is the light-emitting glass, excluding its rim.
pub fn lens_luminance(js: &crate::LandmarksJs) -> f64 {
    let bridge = super::data(js);
    let dim = |k| crate::data::num(&bridge.dimensions, k);
    ROAD_LUX * dim("panelM") * dim("roadwayM")
        / (std::f64::consts::PI * BODY_LENGTH_M * BODY_WIDTH_M * GLASS_FRACTION)
}

/// Crisp 4,000 K neutral-cool LED chromaticity (linear RGB at unit luminance)
/// for the modern West Span lower-deck luminaires (BATA 2025 Toll Bridge Report).
pub fn led_colour_linear() -> [f32; 3] {
    crate::lights::unit_luminance(0xf2f6ff)
}

/// HDR emissive luminance (cd/m²) for the lower-deck LED linear diffuser strips
/// so they register crisp practical bloom under the upper deck. Grounded in the
/// Lambertian lower bound `lens_luminance(js)` with physical diffuser peak gain.
pub fn hdr_lens_luminance(js: &crate::LandmarksJs) -> f64 {
    lens_luminance(js) * 1.65
}

// The historical design average is three foot-candles. Use its maintained
// illuminance as a proxy until modern as-built photometry is available.
pub const ROAD_LUX: f64 = 3.0 / (0.3048 * 0.3048);
const BODY_LENGTH_M: f64 = 2.44;
const BODY_WIDTH_M: f64 = 0.28;
const BODY_DEPTH_M: f64 = 0.12;
const GLASS_FRACTION: f64 = 0.84;

pub(crate) struct Fixture {
    pub station: f64,
    pub offset: f64,
}

pub(crate) fn fixtures(p: &Plan, half: f64, panel: f64) -> Vec<Fixture> {
    // Second stringer in from each edge of the modeled upper floor.
    let stringer = (half - 0.6) * (1.0 - 3.0 / STRINGERS as f64);
    stations(p.c_a, p.c_b, panel)
        .windows(2)
        .enumerate()
        .map(|(i, pair)| Fixture {
            station: (pair[0] + pair[1]) / 2.0,
            offset: if i % 2 == 0 { stringer } else { -stringer },
        })
        .collect()
}

fn lens_y(p: &Plan, station: f64) -> f64 {
    p.deck_top(station) - DECK_SLAB_M - STRINGER_M[1] - BODY_DEPTH_M
}

pub(super) fn draw(
    fixtures: &[Fixture],
    p: &Plan,
    f: &Frame,
    steel: &mut MeshArrays,
    housing: Rgb,
) {
    let lens = crate::geometry::srgb_hex(0xe2e6e5);
    for lamp in fixtures {
        let end = |sign: f64, offset: f64, up: f64| {
            let s = lamp.station + sign * BODY_LENGTH_M / 2.0;
            f.P(s, lamp.offset + offset, lens_y(p, s) + up)
        };
        steel.beam(
            end(-1., 0., BODY_DEPTH_M / 2.),
            end(1., 0., BODY_DEPTH_M / 2.),
            BODY_WIDTH_M,
            BODY_DEPTH_M,
            housing,
        );
        if !crate::suspension::features().members {
            // The simplified upper floor omits its stringers. Keep the
            // fixture visibly suspended from the slab in that detail mode.
            for sign in [-0.7, 0.7] {
                steel.beam(
                    end(sign, 0., BODY_DEPTH_M),
                    end(sign, 0., BODY_DEPTH_M + STRINGER_M[1] + DECK_SLAB_M),
                    BODY_WIDTH_M * 0.24,
                    BODY_WIDTH_M * 0.24,
                    housing,
                );
            }
        }
        let w = BODY_WIDTH_M * GLASS_FRACTION * 0.5;
        let y = -0.003;
        let a = end(-1., -w, y);
        let b = end(1., -w, y);
        let c = end(1., w, y);
        let d = end(-1., w, y);
        steel.lens_quads.push(steel.vertex_count());
        // Frame::inward differs by span. The glass always faces the road.
        if (b[2] - a[2]) * (d[0] - a[0]) - (b[0] - a[0]) * (d[2] - a[2]) < 0. {
            steel.quad(a, b, c, d, lens);
        } else {
            steel.quad(d, c, b, a, lens);
        }
    }
}

/// Calibrate the cone's candela against a periodic patch of the traveled
/// way. Use the same cutoff, range window and incidence as the GPU.
fn candela(height: f64, panel: f64, roadway: f64, offset: f64, range: f64) -> f64 {
    let co = eo_sky::lights::STREET_CUTOFF_DEG.to_radians().cos();
    let ci = eo_sky::lights::STREET_PEAK_DEG.to_radians().cos();
    let mut sum = 0.0;
    const N: usize = 32;
    for u in 0..N {
        for v in 0..N {
            let x = 2.0 * panel * (u as f64 + 0.5) / N as f64;
            let z = roadway * ((v as f64 + 0.5) / N as f64 - 0.5);
            let reach = (range / panel).ceil() as i32;
            for i in -reach..=reach + 2 {
                let side = if i % 2 == 0 { offset } else { -offset };
                let d = ((x - f64::from(i) * panel).hypot(z - side)).hypot(height);
                if d >= range {
                    continue;
                }
                let cos = height / d;
                let t = ((cos - co) / (ci - co)).clamp(0., 1.);
                let smooth = t * t * (3.0 - 2.0 * t);
                sum += smooth * (1.0 - (d / range).powi(4)).powi(2) * cos / (d * d);
            }
        }
    }
    ROAD_LUX * (N * N) as f64 / sum
}

pub(crate) fn lights(
    fixtures: &[Fixture],
    p: &Plan,
    f: &Frame,
    roadway: f64,
) -> Vec<LandmarkLight> {
    let [a, b, ..] = fixtures else { return vec![] };
    let panel = b.station - a.station;
    let height = lens_y(p, a.station) - p.lower_top(a.station);
    let range = (2.0 * panel).hypot(roadway).hypot(height);
    let cd = candela(height, panel, roadway, a.offset, range);
    let outer = eo_sky::lights::STREET_CUTOFF_DEG.to_radians();
    let inner = eo_sky::lights::STREET_PEAK_DEG.to_radians();
    let led_rgb = led_colour_linear();
    fixtures
        .iter()
        .map(|s| {
            let mut l = crate::lights::light(
                f.P(s.station, s.offset, lens_y(p, s.station)),
                f.P(s.station, s.offset, p.lower_top(s.station)),
                led_rgb,
                cd,
                range,
                outer,
                1.0 - inner / outer,
            );
            l.covered_road = true;
            l
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lower_lenses_follow_alternate_panels_and_clear_the_traffic_deck() {
        let js = crate::LandmarksJs::get();
        let b = crate::bay_bridge::data(js);
        let p = crate::bay_bridge::plan(js, &|_, _| js.sea_level_y);
        let f = crate::bay_bridge::frame(&b);
        let dimension = |key| crate::data::num(&b.dimensions, key);
        let half = dimension("halfPlaneM");
        let panel = dimension("panelM");
        let lamps = fixtures(&p, half, panel);
        let lights = lights(&lamps, &p, &f, dimension("roadwayM"));
        let rows = stations(p.c_a, p.c_b, panel);
        assert_eq!(lights.len() + 1, rows.len());
        let mut sides = [0; 2];
        for ((lamp, light), ends) in lamps.iter().zip(lights).zip(rows.windows(2)) {
            assert!(light.covered_road && light.intensity.is_finite() && light.intensity > 0.0);
            assert_eq!(lamp.station, (ends[0] + ends[1]) / 2.0);
            assert_eq!(
                light.pos,
                f.P(lamp.station, lamp.offset, lens_y(&p, lamp.station))
            );
            assert!(light.pos[1] < p.deck_top(lamp.station) - STRINGER_M[1]);
            assert!(light.pos[1] > light.base[1]);
            assert!(light.range_m > panel as f32 && light.angle < std::f32::consts::FRAC_PI_2);
            sides[usize::from(lamp.offset > 0.)] += 1_i32;
        }
        assert!((sides[0] - sides[1]).abs() <= 1);
        assert!(
            lamps
                .windows(2)
                .all(|pair| pair[0].offset == -pair[1].offset)
        );
    }
}
