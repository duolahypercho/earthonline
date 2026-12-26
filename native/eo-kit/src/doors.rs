//! A planned kit building's front door (`--enterable-houses`): the leaf that
//! hangs in it and the hinge it swings on, the recess in front of it and the
//! steps up to it, read from the plan's own parts. The leaf is the entry's
//! `door-leaf` parts (`elevation.rs` entrance, `stucco_row.rs`
//! `add_stair_porch`), its hinge their `hinge` meta; the close detail on the
//! leaf (panels, lite, lever, escutcheon, mail slot: `close: "door"`, not the
//! casing, which is the frame) swings with it; the steps are the `stoop-step`
//! boxes. Every value is on the entry edge's basis (s along the wall, w out of
//! it) and in world y, as the plan holds them (lifted by its base).

use crate::elevation::{Part, Plan, Shape};
use crate::frame::Basis;
use crate::js::JExt;

#[derive(Clone, Debug)]
pub struct FrontDoor {
    /// The aperture the leaf closes.
    pub aperture: String,
    pub edge: Option<usize>,
    pub basis: Basis,
    /// The leaf's box (every leaf of the aperture: a double door swings as one).
    pub s0: f64,
    pub s1: f64,
    pub y0: f64,
    pub y1: f64,
    pub w0: f64,
    pub w1: f64,
    /// The hinge (the first leaf's).
    pub hinge_s: f64,
    pub hinge_w: f64,
    /// The span the door frame stands in: the recess's mouth on the wall face
    /// (w = 0), from which the recess runs back to the leaf.
    pub recess_s0: f64,
    pub recess_s1: f64,
    /// The steps up to the leaf (`stoop-step` boxes on the entry edge in front of its frame).
    pub steps: Vec<Part>,
}

impl FrontDoor {
    /// The hinge in world (x, z).
    pub fn hinge_xz(&self) -> (f64, f64) {
        self.basis.at(self.hinge_s, self.hinge_w)
    }

    /// The leaf's middle in world (x, z), closed.
    pub fn leaf_centre_xz(&self) -> (f64, f64) {
        self.basis.at((self.s0 + self.s1) / 2.0, (self.w0 + self.w1) / 2.0)
    }

    /// How far the recess runs back from the wall face to the leaf (m, >= 0).
    pub fn recess_depth(&self) -> f64 {
        (-(self.w0 + self.w1) / 2.0).max(0.0)
    }

    /// Whether `p` is drawn as part of the leaf (and swings with it).
    pub fn is_door_part(&self, p: &Part) -> bool {
        if p.kind == "door-leaf" {
            return p.meta.s("aperture") == Some(self.aperture.as_str());
        }
        let on_leaf = p.edge == self.edge && p.s0 >= self.s0 - 0.05 && p.s1 <= self.s1 + 0.05 && p.y0 >= self.y0 - 0.05 && p.y1 <= self.y1 + 0.05;
        on_leaf && p.meta.s("close") == Some("door") && p.meta.s("part") != Some("door-casing")
    }
}

/// How far beyond the door frame's span a step still counts as the door's (m).
const STEP_REACH_M: f64 = 0.3;

/// The building's front door: the first aperture whose leaf hangs on a hinge,
/// or None (a party wall, a shopfront, a door drawn as a static frame).
pub fn front_door(plan: &Plan) -> Option<FrontDoor> {
    let first = plan.parts.iter().find(|p| p.kind == "door-leaf" && p.meta.get("hinge").is_some() && p.meta.num("leaf") == 0.0)?;
    let aperture = first.meta.s("aperture")?.to_string();
    let leaves: Vec<&Part> = plan.parts.iter().filter(|p| p.kind == "door-leaf" && p.meta.s("aperture") == Some(aperture.as_str())).collect();
    let fold = |f: fn(&Part) -> f64, lo: bool| leaves.iter().map(|p| f(p)).fold(if lo { f64::INFINITY } else { f64::NEG_INFINITY }, |m, v| if lo { m.min(v) } else { m.max(v) });
    let (s0, s1, y0, y1, w0, w1) = (fold(|p| p.s0, true), fold(|p| p.s1, false), fold(|p| p.y0, true), fold(|p| p.y1, false), fold(|p| p.w0, true), fold(|p| p.w1, false));
    let hinge = first.meta.get("hinge")?;
    let (hinge_s, hinge_w) = (hinge.num("s"), hinge.num("w"));
    // the frame's span round the leaf (the recess's mouth), else the leaf's own
    let frames: Vec<&Part> = plan.parts.iter().filter(|p| p.kind == "door-frame" && p.edge == first.edge && p.s1 > s0 - 0.5 && p.s0 < s1 + 0.5 && p.y1 > y0 && p.y0 < y1).collect();
    let recess_s0 = frames.iter().map(|p| p.s0).fold(s0 - 0.08, f64::min);
    let recess_s1 = frames.iter().map(|p| p.s1).fold(s1 + 0.08, f64::max);
    // the steps in front of this door's frame: another entrance on the same wall keeps its own stoop
    let steps = plan
        .parts
        .iter()
        .chain(&plan.stoop_parts)
        .filter(|p| p.kind == "stoop-step" && p.edge == first.edge && p.s1 > recess_s0 - STEP_REACH_M && p.s0 < recess_s1 + STEP_REACH_M)
        .cloned()
        .collect();
    (s1 - s0 > 0.4 && y1 - y0 > 1.5).then(|| FrontDoor { aperture, edge: first.edge, basis: first.basis, s0, s1, y0, y1, w0, w1, hinge_s, hinge_w, recess_s0, recess_s1, steps })
}

/// Hangs `door` from its other side: the leaf, the detail on it (what `swings` with it) and its
/// hinge mirrored about the leaf's middle. A mirrored interior (`--house-plans`) then finds the open leaf
/// against the wall it was drafted for, not across its way in.
pub fn hang_from_other_side(plan: &mut Plan, door: &FrontDoor, swings: impl Fn(&Part) -> bool) {
    let across = door.s0 + door.s1;
    for p in plan.parts.iter_mut().filter(|p| swings(p)) {
        (p.s0, p.s1) = (across - p.s1, across - p.s0);
        if let Shape::Plate(outline) = &mut p.shape {
            outline.iter_mut().for_each(|q| q[0] = across - q[0]);
            outline.reverse();
        }
        if let Some(s) = p.meta.get_mut("hinge").and_then(|h| h.get_mut("s"))
            && let Some(at) = s.as_f64()
        {
            *s = (across - at).into();
        }
    }
}

/// (`--doelger-blueprint`) A street-facing wrought-iron entry gate (e.g., Sunset tunnel entry arch),
/// located in its entry edge's basis and world y.
#[derive(Clone, Debug)]
pub struct EntryGate {
    pub aperture: String,
    pub edge: Option<usize>,
    pub basis: Basis,
    pub s0: f64,
    pub s1: f64,
    pub y0: f64,
    pub y1: f64,
    pub w0: f64,
    pub w1: f64,
    pub hinge_s: f64,
    pub hinge_w: f64,
}

impl EntryGate {
    /// The gate's hinge in world (x, z).
    pub fn hinge_xz(&self) -> (f64, f64) {
        self.basis.at(self.hinge_s, self.hinge_w)
    }

    /// The gate's middle in world (x, z), closed.
    pub fn gate_centre_xz(&self) -> (f64, f64) {
        self.basis.at((self.s0 + self.s1) / 2.0, (self.w0 + self.w1) / 2.0)
    }

    /// Whether `p` is drawn as part of this entry gate (and swings with it).
    pub fn is_gate_part(&self, p: &Part) -> bool {
        p.meta.s("gate_aperture") == Some(self.aperture.as_str())
    }
}

/// The building's street-facing wrought-iron entry gate, or None.
/// Matches tagged gate parts emitted by `stucco_row::add_entry_gate` carrying
/// `"gate_aperture"` and `"hinge": {"s": ..., "w": ...}` metadata.
pub fn entry_gate(plan: &Plan) -> Option<EntryGate> {
    let first = plan.parts.iter().find(|p| p.meta.s("gate_aperture").is_some() && p.meta.get("hinge").is_some())?;
    let aperture = first.meta.s("gate_aperture")?.to_string();
    let parts: Vec<&Part> = plan.parts.iter().filter(|p| p.meta.s("gate_aperture") == Some(aperture.as_str())).collect();
    if parts.is_empty() {
        return None;
    }
    let mut s0 = f64::INFINITY;
    let mut s1 = f64::NEG_INFINITY;
    let mut y0 = f64::INFINITY;
    let mut y1 = f64::NEG_INFINITY;
    let mut w0 = f64::INFINITY;
    let mut w1 = f64::NEG_INFINITY;
    for p in &parts {
        match &p.shape {
            crate::elevation::Shape::Plate(pts) if !pts.is_empty() => {
                for &[ps, py] in pts {
                    s0 = s0.min(ps);
                    s1 = s1.max(ps);
                    y0 = y0.min(py);
                    y1 = y1.max(py);
                }
                w0 = w0.min(p.w0).min(p.w1);
                w1 = w1.max(p.w0).max(p.w1);
            }
            crate::elevation::Shape::Profile(pts) if !pts.is_empty() => {
                s0 = s0.min(p.s0).min(p.s1);
                s1 = s1.max(p.s0).max(p.s1);
                for &[pw, py] in pts {
                    w0 = w0.min(pw);
                    w1 = w1.max(pw);
                    y0 = y0.min(py);
                    y1 = y1.max(py);
                }
            }
            _ => {
                s0 = s0.min(p.s0).min(p.s1);
                s1 = s1.max(p.s0).max(p.s1);
                y0 = y0.min(p.y0).min(p.y1);
                y1 = y1.max(p.y0).max(p.y1);
                w0 = w0.min(p.w0).min(p.w1);
                w1 = w1.max(p.w0).max(p.w1);
            }
        }
    }
    let hinge = first.meta.get("hinge")?;
    let (hinge_s, hinge_w) = (hinge.num("s"), hinge.num("w"));
    if !hinge_s.is_finite() || !hinge_w.is_finite() {
        return None;
    }
    (s1 - s0 > 0.4 && y1 - y0 > 1.2).then(|| EntryGate {
        aperture,
        edge: first.edge,
        basis: first.basis,
        s0,
        s1,
        y0,
        y1,
        w0,
        w1,
        hinge_s,
        hinge_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elevation::PartArgs;
    use crate::js::json;

    #[test]
    fn a_door_hung_from_its_other_side_keeps_its_place_and_moves_its_hinge_and_handle() {
        let mut plan = Plan::empty();
        let basis = Basis { origin: [10.0, 20.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let leaf = json!({ "aperture": "entry", "leaf": 0, "hinge": { "s": 1.0, "w": -0.6 } });
        plan.add_box(&basis, PartArgs::new("door-leaf", "door", 1.0, 1.96, 0.0, 2.03, -0.62, -0.58).edge(0).meta(leaf));
        plan.add_box(&basis, PartArgs::new("lever", "metal", 1.80, 1.92, 0.95, 1.0, -0.58, -0.52).edge(0).meta(json!({ "close": "door", "part": "lever" })));
        plan.add_box(&basis, PartArgs::new("wall", "wall", 0.0, 8.0, 0.0, 3.0, -0.28, 0.0).edge(0));
        let before = front_door(&plan).expect("a door");
        hang_from_other_side(&mut plan, &before, |p| before.is_door_part(p));
        let after = front_door(&plan).expect("a door");
        assert!((after.s0 - before.s0).abs() < 1e-9 && (after.s1 - before.s1).abs() < 1e-9);
        assert!((before.hinge_s - 1.0).abs() < 1e-9 && (after.hinge_s - 1.96).abs() < 1e-9);
        let lever = plan.parts.iter().find(|p| p.kind == "lever").expect("the lever");
        assert!((lever.s0 - 1.04).abs() < 1e-9 && (lever.s1 - 1.16).abs() < 1e-9);
        assert_eq!(plan.parts.iter().find(|p| p.kind == "wall").map(|p| (p.s0, p.s1)), Some((0.0, 8.0)));
        hang_from_other_side(&mut plan, &after, |p| after.is_door_part(p));
        assert!((front_door(&plan).expect("a door").hinge_s - before.hinge_s).abs() < 1e-9);
    }

    #[test]
    fn entry_gate_extracts_tagged_parts_and_hinge() {
        let mut plan = Plan::empty();
        let basis = Basis { origin: [10.0, 20.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let meta = json!({
            "archetype": "stucco-row",
            "part": "entry-gate",
            "gate_aperture": "opening:0:0:1:4",
            "hinge": { "s": 6.04, "w": -0.12 },
        });
        plan.add_box(&basis, PartArgs::new("gate-post", "iron", 6.04, 6.09, 0.03, 2.38, -0.14, -0.10).edge(0).meta(meta.clone()));
        plan.add_box(&basis, PartArgs::new("gate-post", "iron", 7.57, 7.62, 0.03, 2.38, -0.14, -0.10).edge(0).meta(meta.clone()));
        plan.add_box(&basis, PartArgs::new("gate-rail", "iron", 6.04, 7.62, 1.15, 1.20, -0.14, -0.10).edge(0).meta(meta));
        // Unrelated part without gate_aperture must not be claimed as a gate part
        plan.add_box(&basis, PartArgs::new("wall", "wall", 0.0, 8.0, 0.0, 3.0, -0.28, 0.0).edge(0));

        let gate = entry_gate(&plan).expect("tagged entry gate should be extracted");
        assert_eq!(gate.aperture, "opening:0:0:1:4");
        assert_eq!(gate.edge, Some(0));
        assert!((gate.s0 - 6.04).abs() < 1e-6);
        assert!((gate.s1 - 7.62).abs() < 1e-6);
        assert!((gate.y0 - 0.03).abs() < 1e-6);
        assert!((gate.y1 - 2.38).abs() < 1e-6);
        assert!((gate.w0 - -0.14).abs() < 1e-6);
        assert!((gate.w1 - -0.10).abs() < 1e-6);
        let (hx, hz) = gate.hinge_xz();
        assert!((hx - 16.04).abs() < 1e-6);
        assert!((hz - 19.88).abs() < 1e-6);
        assert_eq!(plan.parts.iter().filter(|p| gate.is_gate_part(p)).count(), 3);
    }

    #[test]
    fn entry_gate_returns_none_without_gate_aperture_meta() {
        let mut plan = Plan::empty();
        let basis = Basis { origin: [0.0, 0.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        plan.add_box(&basis, PartArgs::new("gate-post", "iron", 1.0, 1.05, 0.0, 2.0, 0.0, 0.03).edge(0).meta(json!({ "part": "entry-gate" })));
        assert!(entry_gate(&plan).is_none());
    }
}
