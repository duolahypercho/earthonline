//! Attach a checked stringcourse schedule to existing city infill, at cook time.
//! There is one appearance per building. A single blocked elevation therefore
//! vetoes that course everywhere, including across the coarser mesh rungs.

use super::city_infill::city_infill_enabled;
use crate::{appearance::APPEARANCE_PITCH, elevation::{Part, Plan}, pipeline};
use std::sync::atomic::{AtomicBool, Ordering};

static OPENING_TRIM: AtomicBool = AtomicBool::new(false);

/// Set once before the city cache key is computed or worker cooks start.
pub fn set_pcg_opening_trim(on: bool) {
    OPENING_TRIM.store(on, Ordering::Relaxed);
}

pub fn pcg_opening_trim_enabled() -> bool {
    OPENING_TRIM.load(Ordering::Relaxed) && city_infill_enabled()
}

// In sync with trim_sheet.wgsl. Use the kit's slab ledge profile
// (midcentury_stucco.rs), including a 40 mm contact strip underneath.
// Leave another 20 mm clear of the aperture for mesh/float precision.
const BELOW: f64 = 0.08 + 0.04 + 0.02;
const ABOVE: f64 = 0.07 + 0.02;
const ORIGIN_BITS: u32 = 20;
const TAG: u32 = 0xa000_0000;

// The planner reserves a +fenestrated wall finish for the far envelope
// even on buildings with no painted wall in either physical rung. Inspect
// only the applied finishes, including malformed variants of the tag.
fn painted_wall(plan: &Plan, part: &Part) -> bool {
    part.fenestration.is_some()
        || part.slot.starts_with("fenestrated:")
        || plan.material(&part.slot).is_some_and(|m| {
            m.split('@').next().is_some_and(|name| name.ends_with(pipeline::FENESTRATED_SUFFIX))
        })
}

// The near and mid kit palettes resolve the synthetic wall finish to its
// base scan. Accept only the planner's complete one-band-per-storey blind
// returns. An inferred opening, partial strip or shared infill edge would
// make this building-wide course mask ambiguous.
fn blind_return(plan: &Plan, part: &Part, infill: &[serde_json::Value]) -> Option<(usize, u32)> {
    let edge = part.edge?;
    let index = usize::try_from(part.storey?).ok()?;
    let floor = plan.storeys.get(index)?;
    let band = part.fenestration.as_ref()?;
    let registered = plan.extra.get("fenestratedEdges")?.as_array()?;
    if index == 0 || floor.index != index || !part.is_box()
        || part.kind != "wall" || part.slot != crate::lod::FENESTRATED_WALL_SLOT
        || !part.w0.is_finite() || !part.w1.is_finite() || part.w0 == part.w1
        || infill.iter().any(|i| i.as_u64() == Some(edge as u64))
        || registered.iter().filter(|i| i.as_u64() == Some(edge as u64)).count() != 1
    {
        return None;
    }
    let mut matches = plan.edges.iter().filter(|e| e.index == edge);
    let record = matches.next()?;
    let length = record.length;
    let material = plan.material(&part.slot)?.split('@').next()?;
    let expected = pipeline::fenestrated_material_name(plan.material("wall")?)?;
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-6;
    let bays = crate::js::js_round(length / pipeline::PAINTED_FENESTRATION_BAY_M).max(1.);
    if matches.next().is_some() || !record.openings.is_empty()
        || !(length > 0. && length.is_finite() && floor.y1 > floor.y0)
        || expected != material || band.storeys.is_some()
        || band.v != [index as f64, (index + 1) as f64]
        || !near(band.u[0], 0.) || !near(band.u[1], bays)
        || !near(part.s0, 0.) || !near(part.s1, length)
        || !near(part.y0, plan.base_y + floor.y0)
        || !near(part.y1, plan.base_y + floor.y1)
    {
        return None;
    }
    Some((edge, 1 << (index - 1)))
}

fn has_fitted_infill(plan: &Plan) -> bool {
    let Some(edges) = plan.extra.get("pcgCityInfill").and_then(|v| v["edges"].as_array()) else {
        return false;
    };
    if edges.is_empty() || edges.len() > 2 {
        return false;
    }
    // Complete the same join used by complete_coarse_glass. Do not accept
    // unrelated glass, uncut openings, duplicate IDs or an empty registry.
    let mut wanted = std::collections::BTreeMap::new();
    for index in edges {
        let Some(edge) = plan.edges.iter().find(|e| Some(e.index as u64) == index.as_u64()) else {
            return false;
        };
        let start = wanted.len();
        for o in edge.openings.iter().filter(|o| o.type_ == "punched" && o.storey > 0) {
            if o.storey >= plan.storeys.len() || o.id.is_empty()
                || !(o.s0 < o.s1 && o.y0 < o.y1)
                || wanted.insert(o.id.as_str(), (edge.index, o)).is_some()
            {
                return false;
            }
        }
        if wanted.len() == start {
            return false;
        }
    }
    let mut fitted = std::collections::BTreeSet::new();
    let mut painted = std::collections::BTreeMap::new();
    for p in &plan.parts {
        if painted_wall(plan, p) {
            let Some((edge, bit)) = blind_return(plan, p, edges) else { return false };
            let mask = painted.entry(edge).or_insert(0u32);
            if *mask & bit != 0 { return false; }
            *mask |= bit;
        }
        if p.kind == "glass"
            && let Some(id) = p.meta.get("opening").and_then(|v| v.as_str())
            && let Some(&(edge, o)) = wanted.get(id)
            && !(fitted.insert(id) && p.edge == Some(edge) && p.storey == Some(o.storey as i64)
                && o.s0 <= p.s0 && p.s0 < p.s1 && p.s1 <= o.s1
                && o.y0 <= p.y0 && p.y0 < p.y1 && p.y1 <= o.y1)
        {
            return false;
        }
    }
    if let Some(declared) = plan.extra.get("fenestratedEdges") {
        let Some(indices) = declared.as_array() else { return false };
        if indices.len() != painted.len() { return false; }
    }
    let complete = (1u32 << (plan.storeys.len() - 1)) - 1;
    fitted.len() == wanted.len()
        && painted.values().all(|&mask| mask == complete)
        && (painted.is_empty() || !plan.parts.iter().any(|p| {
            p.edge.is_some_and(|e| painted.contains_key(&e))
                && (pipeline::is_opening_part(p) || matches!(p.slot.as_str(), "glass" | "door" | "frame")
                    || plan.material(&p.slot).is_some_and(|name|
                        pipeline::kit_spec_is_glass(pipeline::base_material_name(name)) == Some(true)))
        }))
}

/// Eligible trim centre heights in metres for the building probe. These are
/// planner results. Visibility still depends on the selected rung and pixels.
pub fn opening_trim_levels(plan: &Plan, age: [f32; 4]) -> Vec<f32> {
    let age = if age[3] >= 0.0 { stamp(plan, age) } else { age };
    stamped_trim_levels(age).unwrap_or_default()
}

/// Decode only the supplied appearance. None is legacy; Some(empty) intentionally
/// suppresses the generic bands without issuing a replacement profile.
pub fn stamped_trim_levels(age: [f32; 4]) -> Option<Vec<f32>> {
    let word = age[3].to_bits();
    if !(TAG..0xe000_0000).contains(&word) || word & 0xffc00 == 0 || word & 1023 == 0
        || !(0.0..512.0).contains(&age[1]) || !age[2].is_finite()
    {
        return None;
    }
    let code = (word - TAG) >> ORIGIN_BITS;
    let first = 2.75 + 0.25 * (code >> 7) as f32;
    let pitch = APPEARANCE_PITCH.0 as f32 + APPEARANCE_PITCH.1 as f32 * ((age[1] as u32 >> 4) & 15) as f32;
    if code != 0 && code & 127 == 0 {
        return None;
    }
    Some((0..7).filter(|i| code & (1_u32 << i) != 0)
        .map(|i| age[2] + first + i as f32 * pitch)
        .collect())
}

pub(crate) fn stamp(plan: &Plan, mut age: [f32; 4]) -> [f32; 4] {
    let n = plan.storeys.len();
    if !(2..=8).contains(&n)
        || !plan.base_y.is_finite()
        || age[2] != plan.base_y as f32
        || !(0.0..512.0).contains(&age[1])
        || !age[2].is_finite()
        || !plan.storeys[0].y0.is_finite()
        || !(0.0..1_048_576.0).contains(&age[3])
        || age[3].fract() != 0.0
        || age[3] as u32 >> 10 == 0
        || (age[3] as u32 & 1023) == 0
        || !has_fitted_infill(plan)
    {
        return age;
    }

    // The weather shader already has a quantized sill pitch. Never infer
    // clearance from that alone. Fit its phase against the actual floor
    // stack, then check each reconstructed course before admitting it.
    let pitch = APPEARANCE_PITCH.0 + APPEARANCE_PITCH.1 * f64::from((age[1] as u32 >> 4) & 15);
    let mut offset = 0.0;
    for (i, floor) in plan.storeys.iter().enumerate().skip(1) {
        if floor.index != i || !floor.y0.is_finite() || floor.y0 <= plan.storeys[i - 1].y0 {
            return age;
        }
        offset += floor.y0 - (i - 1) as f64 * pitch;
    }
    let phase = ((offset / (n - 1) as f64 - 2.75) * 4.0).round().clamp(0.0, 7.0) as u32;
    let first = 2.75 + 0.25 * f64::from(phase);
    // Ground storeys default to "retail" even on residential blocks. Use
    // the archetype's actual decision and the fitted storefront openings.
    let retail = plan.extra.get("archetype").and_then(|v| v["retail"].as_bool()) == Some(true)
        || plan.edges.iter().flat_map(|e| &e.openings).any(|o| o.storey == 0 && o.type_ == "storefront");
    let mut mask = 0u32;
    let mut guarded = false;
    for (i, floor) in plan.storeys.iter().skip(1).enumerate() {
        let course = first + i as f64 * pitch;
        // Never move a course more than one ledge width from its slab.
        if (floor.y0 - course).abs() > 0.15 {
            continue;
        }
        let y = f64::from(age[2]) + course;
        let clear = |lo: f64, hi: f64| {
            lo.is_finite() && hi.is_finite() && lo <= hi && (hi < y - BELOW || lo > y + ABOVE)
        };
        // Storeys are local. Opening records and final fitted parts have
        // already received the building lift. Include the full envelope of
        // arched heads, transoms and projecting sills, even outside a hole.
        let holes_clear = plan.edges.iter().flat_map(|e| &e.openings).all(|o| clear(o.y0, o.y1));
        // Use the existing aperture scan. A physical slab course is safe
        // only if its two edges and the reconstructed bevel coincide within
        // 10 mm. Include one ledge width either side to reject a displaced
        // double line even where the two profiles would narrowly miss.
        let mut protect = i == 0 && retail;
        if holes_clear && plan.parts.iter().all(|p| {
            let fascia = matches!(p.kind.as_str(), "signband" | "blade-sign" | "canopy" | "awning" | "fascia");
            if (fascia || p.kind == "string-course")
                && (!p.y0.is_finite() || !p.y1.is_finite() || p.y0 >= p.y1)
            {
                return false;
            }
            if p.kind == "string-course" {
                if p.y1 >= y - BELOW - 0.15 && p.y0 <= y + ABOVE + 0.15 {
                    let aligned = p.meta.get("part").and_then(|v| v.as_str()) == Some("slab-ledge")
                        && (p.y0 - (y - 0.08)).abs() <= 0.01 && (p.y1 - (y + 0.07)).abs() <= 0.01;
                    protect |= !aligned;
                }
            }
            if clear(p.y0, p.y1) {
                return true;
            }
            protect |= fascia;
            !(pipeline::is_opening_part(p)
                    || matches!(p.slot.as_str(), "glass" | "frame" | "door")
                    || matches!(p.kind.as_str(), "sill" | "hood" | "window-head" | "window-surround")
                    || p.kind.contains("arch")
                    || plan.material(&p.slot).is_some_and(|m| {
                        let name = pipeline::base_material_name(m);
                        name.starts_with("glass-") || pipeline::kit_spec_is_glass(name) == Some(true)
                    }))
        }) {
            if protect {
                guarded = true;
            } else {
                mask |= 1 << i;
            }
        }
    }
    if mask != 0 || guarded {
        // Preserve all 20 integer origin bits. The negative tag leaves
        // exactly 10 payload bits (3 phase, 7 inter-storey permits).
        // 0xa0000000..=0xdfffffff are finite, normal binary32 values.
        // This is storage data, never interpolated. See fa_drivers.
        // Only an otherwise valid, clear schedule vetoed entirely by
        // authored geometry may use the reserved zero payload. Never
        // reintroduce a generic stripe over the protected shop or ledge.
        let code = if mask == 0 { 0 } else { (phase << 7) | mask };
        age[3] = f32::from_bits(TAG + (code << ORIGIN_BITS) + age[3] as u32);
    }
    age
}
