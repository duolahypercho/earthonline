//! Optional input for the standalone street patch example. An empty list is
//! meaningful: do not create an automatic entrance for an unserved building.
use crate::elevation::{Bay, Opening, Plan, Storey};
use crate::frame::{Edge, Frame};
use crate::js::J;
use serde_json::json;
use std::cell::RefCell;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub at: [f64; 2],
    pub outward: [f64; 2],
    pub width: f64,
    pub grade: f64,
    pub shop: bool,
    pub garage: bool,
}

pub type FoundationCut = ([f32; 2], [f32; 2], f32);

struct Scope {
    entries: BTreeMap<String, Vec<Entry>>,
    cuts: BTreeMap<String, Vec<FoundationCut>>,
}

thread_local! {
    static ENTRIES: RefCell<Option<Scope>> = const { RefCell::new(None) };
}

pub fn with_entries<R>(
    entries: BTreeMap<String, Vec<Entry>>,
    run: impl FnOnce() -> R,
) -> (R, BTreeMap<String, Vec<FoundationCut>>) {
    struct Restore(Option<Scope>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENTRIES.with(|state| *state.borrow_mut() = self.0.take());
        }
    }
    let next = Scope {
        entries,
        cuts: BTreeMap::new(),
    };
    let _restore = Restore(ENTRIES.with(|state| state.replace(Some(next))));
    let result = run();
    let cuts = ENTRIES.with(|state| std::mem::take(&mut state.borrow_mut().as_mut().unwrap().cuts));
    (result, cuts)
}

pub(crate) fn active(key: &str) -> bool {
    ENTRIES.with(|state| {
        state
            .borrow()
            .as_ref()
            .is_some_and(|scope| scope.entries.contains_key(key))
    })
}

fn projection(entry: &Entry, edge: &Edge) -> Option<(f64, f64, f64)> {
    let facing = edge.n.x * entry.outward[0] + edge.n.z * entry.outward[1];
    if facing < 0.8 || edge.party {
        return None;
    }
    let dx = entry.at[0] - edge.start.x;
    let dz = entry.at[1] - edge.start.z;
    let lateral = (dx * edge.n.x + dz * edge.n.z).abs();
    let s = dx * edge.u.x + dz * edge.u.z;
    let width = entry
        .width
        .min(if entry.garage { entry.width } else { 1.14 })
        .min(2.0 * (s.min(edge.length - s) - 0.04));
    if lateral > 0.25 || width < if entry.garage { 1.5 } else { 0.78 } {
        return None;
    }
    Some((lateral, s, width))
}

/// Mark only the active sandbox record. Carry edge-local coordinates through
/// the existing elevation spec, so the wall bands and door leaves are cut by
/// the same opening and no post-mesh relocation is necessary.
pub(crate) fn place(key: &str, frame: &Frame, spec: &mut J) {
    ENTRIES.with(|state| {
        let state = state.borrow();
        let Some(entries) = state.as_ref().and_then(|scope| scope.entries.get(key)) else {
            return;
        };
        let mut slots = Vec::new();
        for entry in entries {
            let nearest = frame
                .edges
                .iter()
                .filter_map(|edge| {
                    projection(entry, edge).map(|(offset, s, width)| (offset, s, width, edge.index))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, s, width, edge)) = nearest {
                slots.push(json!({"edge":edge, "center":s, "width":width,
                                  "grade":entry.grade, "shop":entry.shop, "garage":entry.garage}));
            }
        }
        if !slots.is_empty() {
            spec["floorLevel"] = json!(0.0);
        }
        if spec["archetype"]["kind"] == "stucco-row" {
            // The standard row detail relocates the leaf to an upper stair.
            // This patch already has the entrance at street level.
            spec["archetype"]["entryBay"] = json!(-1);
        }
        if spec["archetype"]["kind"] == "edwardian-flats" {
            // The flats' porch pass replaces the doorway with a row of
            // separate entrances. Preserve the single recorded approach.
            if let Some(stacks) = spec["archetype"]["stacks"].as_array_mut() {
                for stack in stacks {
                    stack["porch"] = J::Null;
                }
            }
        }
        spec["patchBuilding"] = json!(key);
        spec["patchEntrances"] = J::Array(slots);
    });
}

pub(crate) fn align(
    plan: &mut Plan,
    spec: &J,
    defaults: &J,
    edge: &Edge,
    storeys: &[Storey],
    bays: &[Bay],
    openings: &mut Vec<Opening>,
) {
    let Some(entries) = spec["patchEntrances"].as_array() else {
        return;
    };
    openings.retain(|op| op.storey != 0 || !matches!(op.type_.as_str(), "entrance" | "roller"));
    let Some(ground) = storeys.first() else {
        return;
    };
    for entry in entries {
        if entry["edge"].as_u64() != Some(edge.index as u64) {
            continue;
        }
        let center = entry["center"].as_f64().unwrap();
        let width = entry["width"].as_f64().unwrap();
        let x0 = center - width / 2.0;
        let x1 = center + width / 2.0;
        let y0 = entry["grade"].as_f64().unwrap() - plan.base_y;
        let Some(level) = storeys.iter().find(|floor| y0 < floor.y1 - 0.02) else {
            continue;
        };
        let y1 = (y0 + 2.25).min(storeys.last().unwrap().y1 - 0.02);
        if y1 - y0 < 2.0 || (entry["garage"] == true && y0 < ground.y0 - 0.06) {
            continue;
        }
        let Some(bay) = bays.iter().min_by(|a, b| {
            let distance = |bay: &Bay| (center - center.clamp(bay.s0, bay.s1)).abs();
            distance(a).total_cmp(&distance(b))
        }) else {
            continue;
        };
        if openings.iter().any(|op| {
            op.s0 < x1 + 0.06
                && op.s1 > x0 - 0.06
                && op.y0 < y1
                && op.y1 > y0
                && matches!(op.type_.as_str(), "entrance" | "roller" | "portal")
        }) {
            continue;
        }
        // A storefront may continue on either side of the new door. A
        // window that would be cut in two becomes a solid wall band.
        let mut sides = Vec::new();
        openings.retain(|op| {
            if op.storey < level.index
                || (op.storey != level.index && storeys[op.storey].y0 >= y1)
                || op.s1 <= x0 - 0.06
                || op.s0 >= x1 + 0.06
            {
                return true;
            }
            if op.type_ == "storefront" {
                for (lo, hi) in [(op.s0, x0 - 0.06), (x1 + 0.06, op.s1)] {
                    if hi - lo >= 0.5 {
                        let mut panel = op.clone();
                        panel.s0 = lo;
                        panel.s1 = hi;
                        panel.id = format!("patch-panel:{}", plan.next_id());
                        sides.push(panel);
                    }
                }
            }
            false
        });
        openings.extend(sides);
        let garage = entry["garage"] == true;
        let kind = if garage { "roller" } else { "entrance" };
        let mut detail = defaults[kind].clone();
        detail["width"] = json!(width);
        detail["height"] = json!(y1 - y0);
        detail["recess"] = json!(0.08);
        detail["transom"] = json!(0.0);
        if y0 < ground.y0 - 0.06 {
            // Use the kit's below-floor part flag. The matching foundation
            // cut is consumed by the renderer after the selected rung cooks.
            detail["sink"] = json!({"reach": 0.08});
            let end = |s| {
                let (x, z) = edge.basis.at(s, 0.0);
                [x as f32, z as f32]
            };
            let cut = (end(x0), end(x1), (y0 + plan.base_y) as f32);
            ENTRIES.with(|state| {
                if let Some(scope) = state.borrow_mut().as_mut() {
                    let key = spec["patchBuilding"].as_str().unwrap();
                    scope.cuts.entry(key.to_owned()).or_default().push(cut);
                }
            });
        }
        detail["leaf"] = json!(if entry["shop"] == true {
            "single-glass"
        } else {
            "single-wood"
        });
        // Keep one door and one frame. When a hillside entrance spans
        // the next storey, reserve only its intersecting wall band there.
        for upper in storeys
            .iter()
            .skip(level.index + 1)
            .take_while(|floor| floor.y0 < y1)
        {
            openings.push(Opening {
                type_: "open".into(),
                id: format!("patch-clearance:{}:{}", edge.index, plan.next_id()),
                s0: x0,
                s1: x1,
                y0: upper.y0,
                y1: upper.y1.min(y1),
                door_top: upper.y1.min(y1),
                spec: J::Null,
                storey_overrides: J::Null,
                below_slot: None,
                storey: upper.index,
                bay: bay.index,
            });
        }
        openings.push(Opening {
            type_: kind.into(),
            id: format!("patch-entry:{}:{}", edge.index, plan.next_id()),
            s0: x0,
            s1: x1,
            y0,
            y1,
            door_top: y1 - 0.08,
            spec: detail,
            storey_overrides: J::Null,
            below_slot: None,
            storey: level.index,
            bay: bay.index,
        });
    }
}
