//! A planned kit building's front door (`--enterable-houses`): the leaf that
//! hangs in it and the hinge it swings on, the recess in front of it and the
//! steps up to it, read from the plan's own parts. The leaf is the entry's
//! `door-leaf` parts (`elevation.rs` entrance, `stucco_row.rs`
//! `add_stair_porch`), its hinge their `hinge` meta; the close detail on the
//! leaf (panels, lite, lever, escutcheon, mail slot: `close: "door"`, not the
//! casing, which is the frame) swings with it; the steps are the `stoop-step`
//! boxes. Every value is on the entry edge's basis (s along the wall, w out of
//! it) and in world y, as the plan holds them (lifted by its base).

use crate::elevation::{Part, Plan};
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

    /// Whether `p` is drawn as part of this entry gate (and swings with it).
    pub fn is_gate_part(&self, p: &Part) -> bool {
        p.meta.s("gate_aperture") == Some(self.aperture.as_str())
    }
}

/// The building's street-facing wrought-iron entry gate, or None.
pub fn entry_gate(_plan: &Plan) -> Option<EntryGate> {
    None
}
