//! `--radiance-motion-moving-only` (off): the radiance cache's motion guard
//! asks only the moving instances, up to each stored depth.
//!
//! The guard runs when the structure of instances was rebuilt and nothing
//! static was added, removed or rebuilt (a static change resets the whole
//! field, `radiance_host::History::change`). A stored direction keeps its
//! depth and whether its hit was a moving instance. With the statics where they
//! were, the guard's verdict is: the stored hit was moving, or something moving
//! now lies nearer than the stored depth. The static hit itself need not be
//! traced again.
//!
//! For that, static instances lose one mask bit that moving ones keep
//! (`MOVING`). No ray asks for that bit alone, so every other query hits what it
//! hit before.
//!
//! The whole guard still runs (once, over every resident probe) after anything
//! static that can change a hit without changing the instance set: the maps'
//! layers landing (cut-outs), the sea's level or presence, the shore field.

/// The mask bit only moving instances carry while the switch is built.
pub(crate) const MOVING: u8 = 0x40;

pub const SWITCHES: [&str; 2] = ["--radiance-motion-moving-only", "--no-radiance-motion-moving-only"];
pub(crate) const TOGGLE: &str = "radiance_motion_moving_only";

/// The mask of a static instance.
pub(crate) fn static_mask(split: bool) -> u8 {
    if split { !MOVING } else { 0xff }
}

/// The calls `lrc_revalidate` may trace a direction with. `module_source` names
/// the second wherever it holds the radiance cache (`scene::regional_queries`:
/// the ray ends at the regional structure's horizon).
const QUERIES: [&str; 2] = ["rt_secondary_hit_ex", "rt_hit_ex"];
/// The last of the statements that trace a direction and code its depth as the
/// blend stored it (radiance_visibility.wgsl).
const LAST: &str = "        let now=select(65504.,unpack2x16float(pack2x16float(vec2f(depth,0.))).x,h.hit);\n";

/// The call the guard of `source` makes, and the part of it from the trace to
/// the coded depth. None where the text is not the one this file knows.
pub(crate) fn traced(source: &str) -> Option<(&'static str, &str)> {
    QUERIES.into_iter().find_map(|query| {
        let first = format!("        let h={query}(origin,lrc_ray(i),0.,reach,false,reach+1.);\n");
        let mut calls = source.match_indices(&first);
        let (from, _) = calls.next()?;
        if calls.next().is_some() { return None; }
        let to = from + source[from..].find(LAST)? + LAST.len();
        Some((query, &source[from..to]))
    })
}

/// What the guard sees of a direction through the moving instances alone,
/// coded so that its own test (`moved, dynamic, or now != stored`) gives the
/// whole trace's verdict. A hit within 1/512 of the stored depth cannot be
/// ordered against it from the depth's sixteen bits: that direction is traced
/// whole. A moving hit farther than that lies behind the stored static one.
/// QUERY is the call the guard makes.
const SEEN: &str = "
var<private> rt_query_mask: u32 = RT_MASK_SCENE;
struct LrcSeen { hit: bool, lrc_dynamic: bool, now: f32 }
fn lrc_coded(h: RtHit, old: f32) -> f32 {
    let depth=select(h.t,max(h.t,1e-4),old<0.);
    return select(65504.,unpack2x16float(pack2x16float(vec2f(depth,0.))).x,h.hit);
}
fn lrc_guard_seen(origin: vec3f, d: vec3f, old: f32, reach: f32) -> LrcSeen {
    rt_query_mask = 64u;
    var h = QUERY(origin, d, 0., reach, false, reach + 1.);
    rt_query_mask = RT_MASK_SCENE;
    let stored = abs(old);
    let slack = stored / 512. + 1e-4;
    if (h.hit && stored < 65504. && abs(h.t - stored) <= slack) {
        h = QUERY(origin, d, 0., reach, false, reach + 1.);
        return LrcSeen(h.hit, h.lrc_dynamic, lrc_coded(h, old));
    }
    if (h.hit && h.t < stored) { return LrcSeen(true, h.lrc_dynamic, lrc_coded(h, old)); }
    return LrcSeen(stored < 65504., false, stored);
}
";

/// The radiance cache's module with the guard over the moving instances, or
/// unchanged, with a warning, where its text is not the one this file knows.
pub(crate) fn source(native: &str) -> String {
    let mut queries = 0;
    let mut s: String = native.split_inclusive('\n').map(|line| {
        if line.contains("RayDesc(") && line.contains(", RT_MASK_SCENE, ") {
            queries += 1;
            line.replace(", RT_MASK_SCENE, ", ", rt_query_mask, ")
        } else {
            line.to_owned()
        }
    }).collect();
    let Some((query, trace)) = traced(&s).filter(|_| queries > 0) else {
        eprintln!("radiance motion guard: its trace is not in this build of the shader; the whole guard stays");
        return native.to_owned();
    };
    let trace = trace.to_owned();
    s = s.replacen(&trace, "        let h=lrc_guard_seen(origin,lrc_ray(i),old,reach);\n        let now=h.now;\n", 1);
    s.push_str(&SEEN.replace("QUERY", query));
    s
}

#[cfg(test)]
#[path = "motion_guard_tests.rs"]
mod tests;
