// SPDX-License-Identifier: Apache-2.0
//! Position the *worn* outsole relative to the tread actually touched.
//! Points and step centres use world coordinates. An overhanging heel may
//! be higher than the lower step even when the ball is firmly planted.

use serde_json::{Value, json};

#[derive(Default, Clone, Copy)]
pub(super) struct Placement {
    range: Option<[f64; 2]>,
    loaded: Option<[i32; 2]>,
    near: Option<[f64; 3]>,
}

impl Placement {
    pub(super) fn point(&mut self, run: f64, rise: f64, z: f64, y: f64, gap: f64) {
        let step = (z / run + 0.5).floor() as i32;
        let span = self.range.get_or_insert([z, z]);
        span[0] = span[0].min(z);
        span[1] = span[1].max(z);
        if gap <= 1e-5 {
            let interval = self.loaded.get_or_insert([step, step]);
            interval[0] = step.min(interval[0]);
            interval[1] = step.max(interval[1]);
        }
        // Both edges adjacent to the current tread. Measure to the top
        // of the riser. A vertex can be below that corner in mid-swing.
        for i in [step - 1, step] {
            let dz = z - (f64::from(i) + 0.5) * run;
            let dy = y - (rise * f64::from(i) + rise.max(0.));
            let distance = dz.hypot(dy);
            if self.near.is_none_or(|p| p[0] > distance) {
                self.near = Some([distance, dz, dy]);
            }
        }
    }

    pub(super) fn report(self, run: f64, rise: f64) -> Value {
        let Some([back, front]) = self.range else {
            return Value::Null;
        };
        let len = front - back;
        let mut out = json!({
            "projected_length_m":len,
            "world_z_m":[back,front],
            "loaded_steps":self.loaded,
            "near_edge_m":self.near,
        });
        let Some([lo, hi]) = self.loaded else {
            return out;
        };
        // A split patch is reported as such. It has no single footprint.
        if lo != hi || len <= 0. {
            return out;
        }
        let centre = f64::from(lo) * run;
        let rear_margin = back - (centre - run * 0.5);
        let front_margin = (centre + run * 0.5) - front;
        let (outside, inside) = if rise > 0. {
            (-rear_margin, front_margin)
        } else {
            (-front_margin, rear_margin)
        };
        out["overhang_m"] = json!(outside.max(0.));
        out["overhang_fraction"] = json!(outside.max(0.) / len);
        out["overhang_end"] = json!(if rise > 0. { "heel" } else { "toe" });
        out["riser_margin_m"] = json!(inside);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinguish_edge_overhang_from_riser_clearance() {
        for (h, c, label) in [(0.15_f64, 2, "heel"), (-0.15, -2, "toe")] {
            let d = h.signum();
            let mut m = Placement::default();
            let z = f64::from(c) * 0.32;
            let y = f64::from(c) * h;
            for (a, gap) in [(-0.211, 0.15), (-0.135, 0.), (0.142, 0.)] {
                m.point(0.32, h, z + d * a, y, gap);
            }
            let p = m.report(0.32, h);
            assert_eq!(p["loaded_steps"], json!([c, c]));
            assert_eq!(p["overhang_end"], label);
            for (name, value) in [
                ("overhang_m", 0.051),
                ("riser_margin_m", 0.018),
                ("projected_length_m", 0.353),
                ("overhang_fraction", 0.051 / 0.353),
            ] {
                assert!((p[name].as_f64().unwrap() - value).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn no_pressure_claim_in_swing_or_split_contact() {
        let mut m = Placement::default();
        m.point(0.32, 0.15, 0.19, 0.19, 0.04);
        let p = m.report(0.32, 0.15);
        assert!(p["overhang_fraction"].is_null());
        assert!((p["near_edge_m"][0].as_f64().unwrap() - 0.05).abs() < 1e-8);
        m.point(0.32, 0.15, 0.12, 0., 0.);
        m.point(0.32, 0.15, 0.22, 0.15, 0.);
        let p = m.report(0.32, 0.15);
        assert_eq!(p["loaded_steps"], json!([0, 1]));
        assert!(p["overhang_fraction"].is_null());
    }
}
