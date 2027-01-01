//! The rail installed in 2001–03 between traffic and the two sidewalks.
//! The HPSR records the height, post pitch and cable diameter. The seven
//! cable levels, curved post head and pipe proportions follow photograph 6
//! in the May 2008 Historic Resources Evaluation Report, inventory sheet 15.

use super::Plan;
use crate::bridge_roads::Triangle;
use crate::data::num;
use crate::geometry::{MeshArrays, Rgb, V3, shade};
use crate::suspension::{Frame, stations};
use serde_json::Value;

pub fn enabled() -> bool {
    super::road_review().railing
}

#[derive(Clone, Copy, Debug)]
pub struct Section {
    height: f64,
    pitch: f64,
    cable: f64,
}

impl Section {
    pub(crate) fn load(ca: &eo_data::CaStandards) -> anyhow::Result<Option<Self>> {
        if !enabled() {
            return Ok(None);
        }
        let value = |key| ca.metric_key("golden-gate-public-safety-rail", key);
        Ok(Some(Self {
            height: value("height")?,
            pitch: value("postPitch")? * eo_data::groundscale::scale(),
            cable: value("cableDiameter")?,
        }))
    }
}

pub(crate) struct Layout<'a> {
    frame: &'a Frame<'a>,
    plan: &'a Plan<'a>,
    section: Section,
    half: f64,
    curb: f64,
    stations: Vec<f64>,
}

impl<'a> Layout<'a> {
    pub(crate) fn new(
        plan: &'a Plan<'a>,
        frame: &'a Frame<'a>,
        dimensions: &Value,
        section: Section,
    ) -> Self {
        // Longitudinal members follow the same chords and elevation breaks as
        // the road. Individual posts do not split the continuous cable draws.
        let mut rows = stations(plan.c_south, plan.c_north, num(dimensions, "panelM"));
        rows.extend([0., plan.l]);
        rows.sort_by(f64::total_cmp);
        rows.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        Self {
            frame,
            plan,
            section,
            stations: rows,
            half: num(dimensions, "roadwayM") * 0.5,
            curb: num(dimensions, "curbM"),
        }
    }

    // h and u are fractions of the photographed post height. The rub rail
    // is flush with the curb on its traffic side. All hardware is outboard.
    fn at(&self, c: f64, side: f64, u: f64, h: f64) -> V3 {
        self.frame.P(
            c,
            side * (self.half + u * self.section.height),
            self.plan.deck_top(c) + self.curb + h * self.section.height,
        )
    }

    fn cap(&self, mesh: &mut MeshArrays, side: f64, colour: Rgb, sides: usize) {
        let first = mesh.vertex_count();
        for &c in &self.stations {
            for i in 0..sides {
                let (sine, cosine) = (std::f64::consts::TAU * i as f64 / sides as f64).sin_cos();
                let n = [
                    self.frame.across[0] * cosine,
                    sine,
                    self.frame.across[1] * cosine,
                ];
                mesh.vertex(
                    self.at(c, side, 0.15 + side * 0.025 * cosine, 0.975 + 0.025 * sine),
                    n,
                    colour,
                );
            }
        }
        for ring in 0..self.stations.len() - 1 {
            let base = first + (ring * sides) as u32;
            for i in 0..sides {
                let a = base + i as u32;
                let b = base + ((i + 1) % sides) as u32;
                mesh.tri_idx(a, a + sides as u32, b + sides as u32);
                mesh.tri_idx(a, b + sides as u32, b);
            }
        }
    }

    pub(crate) fn draw(
        &self,
        steel: &mut MeshArrays,
        wires: &mut MeshArrays,
        far: &mut MeshArrays,
        colour: Rgb,
    ) {
        let h = self.section.height;
        let pitch = self.section.pitch;
        let phase = self.plan.c_start + crate::lights::gg_deck_pitch_m() * 0.5;
        for side in [-1., 1.] {
            self.cap(steel, side, colour, 8);
            if crate::suspension::distant_bridge_decks() {
                self.cap(far, side, colour, 4);
            }
            // The first and last posts inside the approach, on the same grid
            // as the suspended span and its lighting standards.
            let first = ((self.plan.c_south - phase) / pitch).ceil() as i32;
            let last = ((self.plan.c_north - phase) / pitch).floor() as i32;
            for i in first..=last {
                let c = phase + f64::from(i) * pitch;
                let post = [(0.075, 0.), (0.075, 0.84), (0.10, 0.92), (0.15, 0.975)];
                for pair in post.windows(2) {
                    let point = |(u, y)| self.at(c, side, u, y);
                    steel.beam_up(
                        point(pair[0]),
                        point(pair[1]),
                        0.040 * h,
                        0.055 * h,
                        colour,
                        Some([self.frame.axis[0], 0., self.frame.axis[1]]),
                    );
                }
            }
            for pair in self.stations.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let rub = |c| self.at(c, side, 0.052, 0.17);
                steel.beam(rub(a), rub(b), 0.10 * h, 0.23 * h, colour);
                if crate::suspension::distant_bridge_decks() {
                    far.beam(rub(a), rub(b), 0.10 * h, 0.23 * h, colour);
                }
                for j in 0..7 {
                    // Measured in the second complete post in photograph 6.
                    let y = 0.075 + f64::from(j) * 0.132;
                    let end = |c| self.at(c, side, 0.093, y);
                    wires.wire_segment(end(a), end(b), self.section.cable, shade(colour, 0.55));
                }
            }
        }
    }

    pub(crate) fn collision(&self, triangles: &mut Vec<Triangle>) {
        // Continuous faces represent the tight cable field for players and
        // vehicles. The lower contact face follows the rub rail at the curb.
        for side in [-1., 1.] {
            for pair in self.stations.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let mut lower =
                    [a, b].map(|c| self.frame.P(c, side * self.half, self.plan.deck_top(c)));
                for (u, h) in [(0., 0.285), (0.093, 0.867), (0.15, 1.)] {
                    let upper = [a, b].map(|c| self.at(c, side, u, h));
                    let [p, q, r, s] = [lower[0], lower[1], upper[1], upper[0]];
                    if side > 0. {
                        triangles.extend([[p, r, q], [p, s, r]]);
                    } else {
                        triangles.extend([[p, q, r], [p, r, s]]);
                    }
                    lower = upper;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LandmarksJs, golden_gate};

    #[test]
    fn the_gate_rails_leave_six_traffic_lanes_and_reach_the_post_tops() {
        let js = LandmarksJs::get();
        let gate = golden_gate::data(js);
        let site = golden_gate::Site::new(&gate);
        let plan = golden_gate::plan(js, &site, &|_, _| 0.);
        let offset = |c| site.centre_offset(c);
        let mut frame = Frame::new(site.axis_point(0., 0.), site.axis);
        frame.offset = Some(&offset);
        let dims = eo_data::CaStandards::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let get = |key| {
            dims.metric_key("golden-gate-public-safety-rail", key)
                .unwrap()
        };
        let section = Section {
            height: get("height"),
            pitch: get("postPitch") * eo_data::groundscale::scale(),
            cable: get("cableDiameter"),
        };
        let rail = Layout::new(&plan, &frame, &gate.dimensions, section);
        let mut triangles = Vec::new();
        rail.collision(&mut triangles);
        let mut steel = MeshArrays::new("roadside profiles");
        let mut wires = MeshArrays::wire("cables", 0.);
        rail.draw(
            &mut steel,
            &mut wires,
            &mut MeshArrays::new("distant profiles"),
            [0.5; 3],
        );
        let count = (rail.stations.len() - 1) * 2;
        assert_eq!(triangles.len(), count * 6);
        // Every collision wall tracks its curb through both curved approaches.
        let lateral = |v: V3| {
            let c = frame.chainage(v[0], v[2]);
            let [x, z] = frame.point(c, 0.);
            (v[0] - x) * frame.across[0] + (v[2] - z) * frame.across[1]
        };
        for v in triangles.iter().flatten() {
            assert!(lateral(*v).abs() + 1e-6 >= rail.half);
        }
        let drawn_top = steel
            .positions
            .chunks_exact(3)
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let contact_top = triangles
            .iter()
            .flatten()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((drawn_top - contact_top).abs() < 1e-6);
        assert_eq!(wires.radii.len(), count * 7 * 16);
        assert!(
            wires
                .radii
                .iter()
                .all(|r| (r - get("cableDiameter") * 0.5).abs() < 1e-8)
        );
    }
}
