//! Upper elevations seen from Grant Avenue and Portsmouth Square. The
//! street wall and shop floor come from the existing building plan. Bay
//! counts and colours follow the references, dimensions are inferred from
//! their proportions within the mapped frontage. No sign artwork is used.
//!
//! 838 Grant, SF Planning historic evaluation, pp. 27-28:
//! https://commissions.sfplanning.org/cpcpackets/2018-007366CUAc4.pdf
//! https://commons.wikimedia.org/wiki/File:0310_China_Trade_Center_(41556185342).jpg
//! https://commons.wikimedia.org/wiki/File:China_Trade_Center_-_San_Francisco_-_2001.jpg
//! 667, 616 and 826 Grant, visual references:
//! https://commons.wikimedia.org/wiki/File:San_Francisco_(2018)_-_027.jpg
//! https://commons.wikimedia.org/wiki/File:Canton-bazaar-grant-ave.jpg
//! https://commons.wikimedia.org/wiki/File:Peking_Bazaar_826_Grant_Avenue.jpg

use crate::elevation::{PartArgs, Plan};
use crate::frame::{Edge, Frame};

const TRADE: &str = "sf-building-256080536";
const BARGAIN: &str = "sf-building-260519116";
const CANTON: &str = "sf-building-260520165";
const PEKING: &str = "sf-building-256080534";

pub(crate) fn add(plan: &mut Plan, frame: &Frame) {
    let id = match plan.id.as_str() {
        TRADE => TRADE,
        BARGAIN => BARGAIN,
        CANTON => CANTON,
        PEKING => PEKING,
        _ => return,
    };
    let Some(upper) = plan.storeys.get(1) else { return };
    let bottom = plan.base_y + upper.y0;
    let top = plan.base_y + plan.envelope.roof_top;
    if top - bottom < 4.0 {
        return;
    }

    // The west-facing shopfronts look across Grant. 667 faces east and
    // the through parcel at 838 also has a facade on Walter U. Lum Place.
    for e in &frame.edges {
        let grant = if id == BARGAIN { e.n.x > 0.94 } else { e.n.x < -0.94 };
        if !(grant || (id == TRADE && e.n.x > 0.94)) || e.party || e.length < 8.0 {
            continue;
        }
        // Drop the old upper opening records too, so the clutter planner
        // cannot hang a fire escape from a window that no longer exists.
        plan.parts.retain(|p| p.edge != Some(e.index) || p.y0 < bottom - 0.01 && p.storey.unwrap_or(0) == 0);
        plan.signs
            .retain(|s| s["edge"].as_u64() != Some(e.index as u64) || s["partId"].as_str().is_none_or(|id| plan.parts.iter().any(|p| p.id == id)));
        plan.apertures.retain(|a| a["edge"].as_u64() != Some(e.index as u64) || a["storey"].as_u64() == Some(0));
        if let Some(record) = plan.edges.iter_mut().find(|r| r.index == e.index) {
            record.openings.retain(|o| o.storey == 0);
        }
        let mut front = Front { plan, e, bottom, top };
        match id {
            TRADE => front.trade_center(grant),
            BARGAIN => front.bargain(),
            CANTON => front.canton(),
            PEKING => front.peking(),
            _ => unreachable!(),
        }
    }
}

struct Front<'a> {
    plan: &'a mut Plan,
    e: &'a Edge,
    bottom: f64,
    top: f64,
}

// Shared kit materials. Concrete-precast uses the wear-driven concrete
// pair, and painted stucco can take the weathered plaster scan. Keep
// tint suffixes local to each finish so they do not repaint the shop.
const RED: &str = "painted-concrete@ce4338";
const JADE: &str = "glazed-tile@94c6a4";
const GOLD: &str = "painted-stucco@ffc546";
const MINT: &str = "painted-stucco@b8e78a";
const ALLOY: &str = "anodized-aluminium";
const CONCRETE: &str = "concrete-precast";
const GLASS: &str = "glass-shell";

impl Front<'_> {
    fn part(&mut self, kind: &str, material: &str, x: [f64; 2], y: [f64; 2], depth: [f64; 2]) {
        self.plan.materials.entry(material.into()).or_insert_with(|| material.into());
        let a = PartArgs::new(kind, material, x[0], x[1], y[0], y[1], depth[0], depth[1]).edge(self.e.index);
        self.plan.add_box(&self.e.basis, a);
    }

    fn field(&mut self, material: &str) {
        self.part("grant-face", material, [0., self.e.length], [self.bottom, self.top], [-0.20, 0.0]);
    }

    fn window(&mut self, x: [f64; 2], y: [f64; 2], panes: usize) {
        let [a, b] = x;
        self.part("grant-glass", GLASS, x, y, [0.006, 0.03]);
        for j in 0..=panes {
            let s = a + (b - a) * j as f64 / panes as f64;
            self.part("mullion", ALLOY, [s - 0.035, s + 0.035], y, [0.03, 0.105]);
        }
        self.part("sill", ALLOY, x, [y[0] - 0.07, y[0]], [0., 0.14]);
    }

    fn trade_center(&mut self, grant: bool) {
        self.field(CONCRETE);
        let l = self.e.length;
        let d = self.e.allowance.min(0.84);
        let shoulder = l * if grant { 0.10 } else { 0.19 };
        let bays = [shoulder, l - shoulder];
        // Six floors on Grant including the shop. The downhill elevation
        // exposes an additional level. No lettering for the former tenant.
        let n = if grant { 5 } else { 6 };
        let h = (self.top - self.bottom - 1.10) / n as f64;
        for i in 0..n {
            let y = self.bottom + h * i as f64;
            self.window(bays, [y + 0.67, y + h - 0.16], if i == n - 1 { 5 } else { 8 });
            if grant {
                for f in [0.23, 0.77] {
                    let s = l * f;
                    self.part("grant-beam", RED, [s - 0.14, s + 0.14], [y, y + h], [0.11, 0.34]);
                }
            } else {
                for s in [shoulder / 2., l - shoulder / 2.] {
                    self.moon(s, y + h * 0.48, (shoulder * 0.35).min(h * 0.39));
                }
            }
            let lip = vec![[0., y], [d, y], [d * 0.80, y + 0.16], [d * 0.67, y + 0.42], [d * 0.66, y + 0.95], [0., y + 0.95]];
            self.plan.add_profile(&self.e.basis, PartArgs::profile("flared-balcony", CONCRETE, bays[0], bays[1], lip).edge(self.e.index));
        }
        let y = self.top;
        self.plan.add_profile(
            &self.e.basis,
            PartArgs::profile(
                "cornice",
                CONCRETE,
                0.52,
                l - 0.52,
                vec![[0., y - 1.10], [d * 0.4, y - 1.05], [d * 0.78, y - 0.86], [d, y - 0.49], [d, y], [0., y]],
            )
            .edge(self.e.index),
        );
    }

    fn moon(&mut self, x: f64, y: f64, r: f64) {
        let disc = (0..24)
            .map(|j| {
                let (s, c) = (j as f64 * std::f64::consts::TAU / 24.).sin_cos();
                [x + c * r, y + s * r]
            })
            .collect();
        let mut a = PartArgs::new("moon-window", GLASS, 0., 0., 0., 0., 0.006, 0.024).edge(self.e.index);
        a.profile = disc;
        self.plan.add_plate(&self.e.basis, a);
        self.part("gate-rail", ALLOY, [x - r, x + r], [y - 0.08, y], [0.03, 0.10]);
        for i in -4..=4 {
            let dx = i as f64 * r / 5.;
            self.part("gate-picket", ALLOY, [x + dx - 0.021, x + dx + 0.021], [y - (r * r - dx * dx).sqrt(), y - 0.08], [0.03, 0.075]);
        }
    }

    fn bargain(&mut self) {
        self.field(MINT);
        let (b, t, l) = (self.bottom, self.top, self.e.length);
        let mid = b + (t - b) * 0.51;
        let pitch = (l - 0.65) / 5.;
        self.part("fascia", RED, [0., l], [b, b + 0.26], [0., 0.42]);
        self.part("cornice", MINT, [0., l], [t - 0.51, t - 0.18], [0., 0.24]);
        for i in 0..=5 {
            let s = 0.325 + i as f64 * pitch;
            self.part("pilaster", if i == 0 { RED } else { GOLD }, [s - 0.26, s + 0.26], [b + 0.26, t], [0., 0.21]);
            for y in [mid, t - 0.48, t - 0.21] {
                self.part("capital", if i == 0 { RED } else { GOLD }, [s - 0.32, s + 0.32], [y, y + 0.14], [0., 0.33]);
            }
            if i == 5 {
                break;
            }
            let x = [s + 0.30, s + pitch - 0.30];
            self.window(x, [b + 0.41, mid - 0.27], 3);
            self.part("transom", ALLOY, x, [mid - 0.95, mid - 0.87], [0.03, 0.10]);
            let count = if i == 0 || i == 4 { 1 } else { 3 };
            let step = (pitch - 0.58) / count as f64;
            for k in 0..count {
                let start = s + 0.29 + step * k as f64;
                self.window([start + step * 0.11, start + step * 0.89], [mid + 0.67, t - 1.09], if count == 1 { 2 } else { 1 });
            }
        }
    }

    fn canton(&mut self) {
        let wine = "painted-stucco@944352";
        self.field(wine);
        let (b, t, l) = (self.bottom, self.top, self.e.length);
        for i in 0..3 {
            self.window([l * i as f64 / 3. + 0.29, l * (i + 1) as f64 / 3. - 0.29], [b + 0.67, t - 1.76], 4);
        }
        self.part("cornice", wine, [0., l], [t - 1.25, t - 0.32], [0., 0.75]);
        self.part("soffit", GOLD, [0., l], [t - 1.42, t - 1.25], [0., 0.74]);
        self.part("gate-rail", GOLD, [0., l], [b + 1.49, b + 1.57], [0.56, 0.62]);
        self.part("balcony", wine, [0., l], [b + 0.45, b + 0.67], [0., 0.72]);
        for i in 0..48 {
            let s = l * (i as f64 + 0.5) / 48.;
            self.part("gate-picket", GOLD, [s - 0.025, s + 0.025], [b + 0.67, b + 1.49], [0.57, 0.61]);
        }
    }

    fn peking(&mut self) {
        self.field("brick-common-bond");
        let (b, t, l) = (self.bottom, self.top, self.e.length);
        let h = (t - b - 1.12) / 2.;
        for j in 0..2 {
            let y = b + h * j as f64;
            for i in 0..9 {
                let x = l * (i as f64 + 0.5) / 9.;
                self.window([x - 0.65, x + 0.65], [y + 0.66, y + h - 0.43], 1);
                self.part("sill", "brick-buff", [x - 0.72, x + 0.72], [y + 0.46, y + 0.64], [0., 0.17]);
            }
        }
        self.part("cornice", JADE, [0., l], [t - 0.60, t - 0.18], [0., 0.80]);
        for i in 0..18 {
            let x = l * (i as f64 + 0.5) / 18.;
            self.part("cornice-bracket", RED, [x - 0.11, x + 0.11], [t - 1.14, t - 0.60], [0., 0.66]);
            self.part("dentil", GOLD, [x - 0.16, x + 0.16], [t - 0.84, t - 0.68], [0.66, 0.73]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::plan_elevation;
    use crate::frame::{FrameOptions, P2, footprint_frame};
    use crate::js::json;
    use crate::mesh::{Clamp, Sink, emit_part};

    #[test]
    fn chinatown_grant_fronts_face_the_correct_street() {
        let points = [P2::new(0., 0.), P2::new(42., 0.), P2::new(42., 18.), P2::new(0., 18.)];
        let frame = footprint_frame(&points, 0, &FrameOptions { allowance: Some(0.90), ..Default::default() }).unwrap();
        for id in [TRADE, BARGAIN, CANTON, PEKING, "sf-building-other"] {
            let mut plan = plan_elevation(&json!({"height":14,"storeys":[{"height":4},{"height":4},{"height":5}]}), &frame, 18.);
            plan.id = id.into();
            let ground = plan.parts.iter().filter(|p| p.storey == Some(0)).count();
            add(&mut plan, &frame);
            assert_eq!(plan.parts.iter().filter(|p| p.storey == Some(0)).count(), ground);
            let fronts: Vec<_> = plan.parts.iter().filter(|p| p.kind == "grant-face").collect();
            assert_eq!(
                fronts.len(),
                match id {
                    TRADE => 2,
                    "sf-building-other" => 0,
                    _ => 1,
                }
            );
            if fronts.len() == 1 {
                assert_eq!(fronts[0].basis.n[0].is_sign_positive(), id == BARGAIN);
            }
            assert_eq!(plan.parts.iter().filter(|p| p.kind == "moon-window").count(), if id == TRADE { 12 } else { 0 });
            let mut clamp = Clamp::new(&plan, &frame);
            let mut mesh = Sink::default();
            for p in plan.parts.iter().filter(|p| p.kind.starts_with("grant-") || p.kind == "moon-window" || p.kind == "flared-balcony") {
                assert!(plan.material(&p.slot).is_some());
                emit_part(&mut mesh, p, &mut clamp);
            }
            assert_eq!(clamp.clamped, 0);
        }
    }
}
