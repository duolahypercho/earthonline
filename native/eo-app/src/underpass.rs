//! `--underpass-dressing` (off by default; `--no-underpass-dressing`): the
//! 7th & Harrison underpass's chain-link fences (eo-props `underpass`: the OSM
//! fences along the lots under I-80, sized by Caltrans Standard Plan A85) as
//! prop instances, uploaded with the rear-yard fences in the props' off-street
//! block (props.rs; no street tile holds them).
//!
//! Each fence is projected onto the drawn plan and laid out (`underpass::layout`).
//! A post stands on the drawn ground at its centre, sunk `yards::SINK_M` so a
//! crease shows no gap, its top at the standard's fabric top. A panel's foot
//! follows the ground between its two posts at the standard's clearance, the
//! wires plumb (the instance's `slope`). A post or a panel whose plan point
//! falls on a drawn building, the roadway, a kerb, a ramp or the sea is left
//! out; the sidewalk, a verge and the streets' ground take a fence.
//!
//! Each piece carries the share of the sky it sees past the viaduct's decks
//! (`sky_visibility`, in the instance's `pad`): the props' shading has no
//! occlusion of its own from a deck overhead, so without it the galvanising
//! under the deck was lit as in the open.

use eo_props::PropsWorld;
use eo_props::underpass::{ChainLink, PostKind, WINDSCREEN_GAP_M, WINDSCREEN_MARGIN_M, layout};
use eo_render::props::GpuPropInstance;
use eo_render::props_lib2 as lib2;
use eo_street::Layer;
use lib2::chain_link_models as cl;

/// Cosine-weighted sky rays a fence piece fires at the decks over it (`sky_visibility`).
const SKY_RAYS: usize = 32;
/// A ray stops at this rise over its start (m): the viaduct's decks here are lower.
const SKY_RISE_M: f64 = 40.0;
/// Its step along the ray (m): the viaduct's decks are at least 2.1 m deep (eo-structures
/// solve.rs: a column 0.85 of the girder depth, 1.8 m at least), so no step passes through one.
const SKY_STEP_M: f64 = 0.75;

/// The share of the sky (cosine-weighted, the diffuse light's measure) a point sees past the
/// grade-separated roads' decks: the props shade the sky light by their own occlusion only,
/// so a fence under the viaduct was lit as in the open (2026-12-02 captures, posts near white
/// under a near-black deck). 1 with no structures.
fn sky_visibility(st: Option<&eo_structures::StructureWorld>, p: [f64; 3]) -> f64 {
    let Some(st) = st else { return 1.0 };
    let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    let mut open = 0usize;
    for k in 0..SKY_RAYS {
        // cosine-weighted: radius sqrt(u) on the unit disc, lifted onto the hemisphere.
        let u = (k as f64 + 0.5) / SKY_RAYS as f64;
        let (r, a) = (u.sqrt(), golden * k as f64);
        let d = [r * a.cos(), (1.0 - u).sqrt(), r * a.sin()];
        let mut t = SKY_STEP_M;
        let mut hit = false;
        while d[1] * t < SKY_RISE_M && t < SKY_RISE_M / d[1].max(0.05) {
            let q = [p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t];
            if st.level_envelopes_at(q[0], q[2]).iter().any(|e| e.level_id > 0 && q[1] >= e.soffit_y && q[1] <= e.deck_y + 0.5) {
                hit = true;
                break;
            }
            t += SKY_STEP_M;
        }
        if !hit {
            open += 1;
        }
    }
    open as f64 / SKY_RAYS as f64
}

/// The visibility as the chain-link shaders read it (props_lib2 chain_link_models.rs: the
/// instance's `pad`, an f32; 0 reads as open sky).
fn sky_word(v: f64) -> u32 {
    (v.clamp(0.02, 1.0) as f32).to_bits()
}

/// The fences' posts and panels as prop instances (none without the switch).
pub fn instances(world: &PropsWorld, geo: &eo_data::geo::GeoFrame) -> Vec<GpuPropInstance> {
    if !eo_props::underpass::enabled() {
        return vec![];
    }
    let site = match eo_props::underpass::site() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("underpass: {e:#}; no fences drawn");
            return vec![];
        }
    };
    let spec = match ChainLink::bundled() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("underpass: {e:#}; no fences drawn");
            return vec![];
        }
    };
    let sw = &world.street;
    let sea = eo_water::SEA_LEVEL_Y;
    // A lot fence stands at the back of the walk or on open ground: left out on a drawn
    // building, the roadway, a kerb, a ramp or road paint, or the sea (not on the sidewalk,
    // a verge or the streets' ground, where the yard fences' test would drop it).
    let blocked = |x: f64, z: f64| {
        sw.buildings.contains(x, z)
            || matches!(sw.paved_layer_at(x, z), Some(Layer::Carriageway | Layer::CurbFace | Layer::CurbTop | Layer::Ramp | Layer::Marking))
            || world.ground(x, z) < sea + 0.3
    };
    let (mut out, mut posts, mut panels, mut skipped, mut drawn_m, mut screen_m) = (vec![], 0usize, 0usize, 0usize, 0.0, 0.0);
    let structures = world.structures.as_deref();
    let t0 = std::time::Instant::now();
    let (mut vis_sum, mut vis_n, mut vis_min) = (0.0, 0usize, 1.0f64);
    let mut sky = |x: f64, y: f64, z: f64| {
        let v = sky_visibility(structures, [x, y, z]);
        vis_sum += v;
        vis_n += 1;
        vis_min = vis_min.min(v);
        sky_word(v)
    };
    for (fi, f) in site.fences.iter().enumerate() {
        let pts: Vec<[f64; 2]> = f.points.iter().map(|p| geo.plan_xz(p[0], p[1])).collect();
        let gates: Vec<usize> = site.gates.iter().filter(|g| g.fence_way == f.osm_way).map(|g| g.vertex).collect();
        let l = layout(&pts, &gates, &spec);
        for p in &l.posts {
            let [x, z] = p.xz;
            if blocked(x, z) {
                skipped += 1;
                continue;
            }
            let foot = world.ground(x, z) - eo_props::yards::SINK_M;
            let model = lib2::CHAIN_LINK_BASE + if p.kind == PostKind::Gate { cl::GATE_POST } else { cl::LINE_POST };
            let pad = sky(x, foot + 0.5 * spec.top(), z);
            out.push(GpuPropInstance {
                pos: [x as f32, foot as f32, z as f32],
                yaw: 0.0,
                scale: [1.0, (spec.top() + eo_props::yards::SINK_M) as f32, 1.0],
                model,
                variant: fi as u32,
                lamp: 0,
                slope: 0.0,
                pad,
            });
            posts += 1;
        }
        for p in &l.panels {
            let (dx, dz) = (p.b[0] - p.a[0], p.b[1] - p.a[1]);
            let len = dx.hypot(dz);
            let mid = [(p.a[0] + p.b[0]) / 2.0, (p.a[1] + p.b[1]) / 2.0];
            if len < 0.05 || [p.a, mid, p.b].iter().any(|q| blocked(q[0], q[1])) {
                skipped += 1;
                continue;
            }
            let (ga, gb) = (world.ground(p.a[0], p.a[1]), world.ground(p.b[0], p.b[1]));
            // the fabric on the posts' outward face (Daly City 02445 3.02 A: the site file's side away
            // from the lot), or the street's face where it carries windscreen (the screen is seen from
            // the street); clear of the posts' round. The way's left on the drawn plan (x east, z
            // south) is (dz, -dx): +90 degrees from north-up's left turns with z flipped.
            let screen = f.windscreen_on(p.seg);
            let side = screen.map_or(f.outward, |w| w.street_side).sign();
            let (nx, nz) = (dz / len * side, -dx / len * side);
            let off = 0.5 * spec.line_post_od + 0.5 * spec.wire;
            let pad = sky(mid[0], (ga + gb) / 2.0 + 0.5 * spec.top(), mid[1]);
            if screen.is_some() {
                // the screen just off the fabric, inside its top and bottom.
                let off = off + 0.5 * spec.wire + WINDSCREEN_GAP_M;
                out.push(GpuPropInstance {
                    pos: [(mid[0] + nx * off) as f32, ((ga + gb) / 2.0 + spec.clearance + WINDSCREEN_MARGIN_M) as f32, (mid[1] + nz * off) as f32],
                    yaw: dx.atan2(dz) as f32,
                    scale: [1.0, (spec.fabric_height - 2.0 * WINDSCREEN_MARGIN_M) as f32, len as f32],
                    model: lib2::CHAIN_LINK_BASE + cl::WINDSCREEN,
                    variant: fi as u32,
                    lamp: 0,
                    slope: ((gb - ga) / len) as f32,
                    pad,
                });
                screen_m += len;
            }
            out.push(GpuPropInstance {
                pos: [(mid[0] + nx * off) as f32, ((ga + gb) / 2.0 + spec.clearance) as f32, (mid[1] + nz * off) as f32],
                yaw: dx.atan2(dz) as f32,
                scale: [1.0, spec.fabric_height as f32, len as f32],
                model: lib2::CHAIN_LINK_BASE + cl::FABRIC,
                variant: fi as u32,
                lamp: 0,
                slope: ((gb - ga) / len) as f32,
                pad,
            });
            panels += 1;
            drawn_m += len;
        }
    }
    let vis_mean = if vis_n > 0 { vis_sum / vis_n as f64 } else { 1.0 };
    eprintln!("underpass: sky visibility under the decks: mean {vis_mean:.2}, least {vis_min:.2} over {vis_n} pieces ({:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
    eprintln!(
        "underpass: {} fences, {} gates: {posts} posts and {panels} panels ({drawn_m:.0} m of fabric, {screen_m:.0} m with windscreen) drawn, {skipped} left out on a building, the roadway, a kerb or the sea",
        site.fences.len(),
        site.gates.len()
    );
    out
}
