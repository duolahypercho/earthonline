//! The chain-link fence's models (`--underpass-dressing`; eo-props `underpass`
//! lays the fences out, eo-app `underpass.rs` stands them on the ground; off:
//! the library and the shaders as before). Render models `CHAIN_LINK_BASE + k`:
//!
//! - `FABRIC`: a unit panel in the local x = 0 plane (y up 0..1, z along
//!   -0.5..0.5) an instance scales to the fabric's height and the span between
//!   two posts, sheared along its length by the ground's grade (the instance's
//!   `slope`, props_instance.wgsl `pr_local`). The wires are the shader's
//!   (`WGSL` below, `pr_chain_fabric`): the 2 in diamond mesh of 9 gauge wire
//!   and the top and bottom tension wires, each pixel kept by the share of it
//!   the wires cover (a box filter of the pixel's footprint on the fabric; past
//!   the mesh's own size, the mesh's mean), against a dither the temporal
//!   anti-aliasing resolves. Seen edge-on a fabric's wires overlap, so the
//!   share rises toward grazing views. It casts no sun shadow yet (a share-true
//!   shadow needs the shadow pass's cut, not done).
//! - `WINDSCREEN`: the unit panel in a grid, opaque: black knitted screen tied
//!   on the fabric's face. Its sag is geometry (props_instance.wgsl
//!   `pr_ws_sag`: a belly between the posts, its sign the panel's own, and
//!   scallops between the grommets); `pr_windscreen` adds the ties' diagonal
//!   wrinkles, the hems, sun-faded patches and road dust. It casts a shadow.
//!
//! Every piece's ambient light is scaled by the sky it sees past the decks
//! overhead (`pr_chain_sky`; eo-app computes it per instance), the props'
//! shading having no occlusion of its own from a deck.
//! - `LINE_POST`, `GATE_POST`: round pipes of the standard's outside diameters,
//!   capped, a unit tall (an instance scales them to their height).
//!
//! All galvanised: the sign poles' weathered galvanising (props_lib2.rs
//! `sign_pole`: #b4b8b6, roughness 0.55, metalness 0.2), a fifth darker for a
//! lot fence under a freeway (soot and road dust; INFERRED from the 2025 street
//! imagery's dark grey fences under the deck).

use super::*;

pub const FABRIC: u32 = 0;
pub const LINE_POST: u32 = 1;
pub const GATE_POST: u32 = 2;
/// Black windscreen tied on the fabric (a unit panel like `FABRIC`, opaque).
pub const WINDSCREEN: u32 = 3;
/// How many models (`CHAIN_LINK_BASE ..`).
pub const COUNT: u32 = 4;

/// The galvanising's colour, roughness and metalness (the sign pole's).
const GALV_HEX: &str = "#b4b8b6";
const GALV_ROUGH: f32 = 0.55;
const GALV_METAL: f32 = 0.2;
/// The fences' soot and dust under the deck (linear shade of the galvanising; INFERRED).
const GRIME_SHADE: f32 = 0.8;
/// Draw distances (m): a 6 cm post is under a pixel past ~200 m at 1080p over 40 degrees.
const POST_LOD: [f32; 4] = [40.0, 140.0, 320.0, 320.0];
/// The fabric's: one panel at every level; its mesh averages out on its own.
const FABRIC_LOD: [f32; 4] = [400.0, 400.0, 400.0, 400.0];
/// Sun cascades a post casts into; the fabric casts none (see the header).
const POST_CASTS: u32 = 2;
/// The windscreen: knitted black polyethylene, sun- and dust-faded to a charcoal
/// (INFERRED from the 2025 street imagery: near black under the deck, its folds
/// catching a dull sheen), rough; opaque enough to cast the fence's shadow.
const SCREEN_HEX: &str = "#2b2c2c";
const SCREEN_ROUGH: f32 = 0.82;
const SCREEN_CASTS: u32 = 2;
/// The windscreen panel's grid (columns along, rows up).
const SCREEN_COLS: u32 = 24;
const SCREEN_ROWS: u32 = 8;

pub(crate) fn cook(out: &mut Out, spec: &eo_props::underpass::ChainLink) {
    let white = [255u8; 3];
    let galv = push_mat(out.materials, white, GALV_ROUGH, GALV_METAL, 0, 0);
    let col = tone(GALV_HEX, GRIME_SHADE);
    let base = CHAIN_LINK_BASE;
    // the fabric: one double-sided panel (the props draw with no face culling).
    {
        let b = &mut out.b;
        let n = [1.0, 0.0, 0.0];
        let v0 = b.vert([0.0, 0.0, -0.5], n, [0.0, 0.0], col, galv);
        let v1 = b.vert([0.0, 0.0, 0.5], n, [1.0, 0.0], col, galv);
        let v2 = b.vert([0.0, 1.0, 0.5], n, [1.0, 1.0], col, galv);
        let v3 = b.vert([0.0, 1.0, -0.5], n, [0.0, 1.0], col, galv);
        b.tri(false, v0, v1, v2);
        b.tri(false, v0, v2, v3);
    }
    let m = out.finish();
    out.set(base + FABRIC, [m, m, m], FABRIC_LOD, 0, 0.0);
    // the windscreen: the same panel, opaque, in its own material, cut in a grid so its sag
    // (props_instance.wgsl `pr_ws_sag`: a belly between the posts, scallops between the
    // grommets) bends it: SCREEN_COLS along a ~3 m span is a vertex every ~12 cm.
    {
        let screen = push_mat(out.materials, white, SCREEN_ROUGH, 0.0, 0, 0);
        let c = srgb_hex(SCREEN_HEX);
        let b = &mut out.b;
        let n = [1.0, 0.0, 0.0];
        let base_v = b.v.len() as u32;
        for j in 0..=SCREEN_ROWS {
            for i in 0..=SCREEN_COLS {
                let (u, v) = (i as f32 / SCREEN_COLS as f32, j as f32 / SCREEN_ROWS as f32);
                b.vert([0.0, v, u - 0.5], n, [u, v], c, screen);
            }
        }
        let row = SCREEN_COLS + 1;
        for j in 0..SCREEN_ROWS {
            for i in 0..SCREEN_COLS {
                let a = base_v + j * row + i;
                b.tri(false, a, a + 1, a + row + 1);
                b.tri(false, a, a + row + 1, a + row);
            }
        }
    }
    let m = out.finish();
    // (padded by the sag's reach, so the cull keeps a bellied panel)
    out.set(base + WINDSCREEN, [m, m, m], FABRIC_LOD, SCREEN_CASTS, 0.1);
    for (id, od) in [(LINE_POST, spec.line_post_od), (GATE_POST, spec.gate_post_od)] {
        let r = (od / 2.0) as f32;
        let mut ids = [0u32; 3];
        for (k, sides) in [10u32, 6, 4].into_iter().enumerate() {
            out.b.cylinder([0.0; 3], 0.0, 1.0, r, r, sides, col, galv, true);
            ids[k] = out.finish();
        }
        out.set(base + id, ids, POST_LOD, POST_CASTS, 0.0);
    }
    out.sources.push(format!(
        "chain-link fence (--underpass-dressing): fabric panel + {:.1} mm line and {:.1} mm gate posts, galvanised {GALV_HEX} x {GRIME_SHADE}; windscreen panel {SCREEN_HEX}",
        spec.line_post_od * 1000.0,
        spec.gate_post_od * 1000.0
    ));
}

/// The fabric's shading (props_draw.wgsl's `cl:` block calls it), with the
/// mesh, wire and tension-wire sizes from the standards table.
pub fn wgsl(spec: &eo_props::underpass::ChainLink) -> String {
    format!(
        "const PR_CL_MESH_M: f32 = {:?};\nconst PR_CL_WIRE_M: f32 = {:?};\nconst PR_CL_TENSION_M: f32 = {:?};\n{WGSL}",
        spec.mesh as f32, spec.wire as f32, spec.tension_wire as f32
    )
}

const WGSL: &str = r#"
// (`--underpass-dressing`) chain-link fabric, props_lib2 chain_link_models.rs.
// The share of a pixel `fw` wide (m, on the fabric) one wire `w` wide covers, `d` from its centre.
fn pr_cl_line(d: f32, w: f32, fw: f32) -> f32 {
    let lo = max(d - 0.5 * fw, -0.5 * w);
    let hi = min(d + 0.5 * fw, 0.5 * w);
    return clamp(max(hi - lo, 0.0) / max(fw, 1e-6), 0.0, 1.0);
}

// Parallel wires `w` wide every `period` (m): the nearest one's share, the mean past the period.
fn pr_cl_wires(p: f32, period: f32, w: f32, fw: f32) -> f32 {
    let d = abs(fract(p / period + 0.5) - 0.5) * period;
    let one = pr_cl_line(d, w, fw);
    return mix(one, w / period, smoothstep(0.5 * period, period, fw));
}

fn pr_chain_fabric(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, world: vec3<f32>, clip: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) {
    // fabric coordinates (m): u along the fence, v up from the fabric's bottom.
    let uv = vec2<f32>(local.z * inst.scale.z, local.y * inst.scale.y);
    let dx = vec2<f32>(dlx.z * inst.scale.z, dlx.y * inst.scale.y);
    let dy = vec2<f32>(dly.z * inst.scale.z, dly.y * inst.scale.y);
    let fw = max(max(length(dx), length(dy)), 1e-5);
    // the diamonds: two sets of wires at +-45 degrees, PR_CL_MESH_M apart.
    let r = 0.70710678;
    let a = pr_cl_wires((uv.x + uv.y) * r, PR_CL_MESH_M, PR_CL_WIRE_M, fw);
    let b = pr_cl_wires((uv.x - uv.y) * r, PR_CL_MESH_M, PR_CL_WIRE_M, fw);
    // the top and bottom tension wires.
    let h = inst.scale.y;
    let top = pr_cl_line(abs(uv.y - (h - 0.5 * PR_CL_TENSION_M)), PR_CL_TENSION_M, fw);
    let bottom = pr_cl_line(abs(uv.y - 0.5 * PR_CL_TENSION_M), PR_CL_TENSION_M, fw);
    var c = 1.0 - (1.0 - a) * (1.0 - b) * (1.0 - top) * (1.0 - bottom);
    // edge-on, the woven wires stand in front of each other's gaps.
    let v = normalize(frame.cam_pos.xyz - world);
    let facing = max(abs(dot(normalize((*s).n), v)), 0.25);
    c = 1.0 - pow(1.0 - c, 1.0 / facing);
    let n = pr_dither(floor(clip) + vec2<f32>(5.588238 * look.post2.w + 17.0, 31.0));
    if (c <= n) {
        discard;
    }
    // soil splash and dust at the foot.
    let foot = smoothstep(0.0, 0.4, uv.y);
    (*s).albedo = (*s).albedo * mix(0.7, 1.0, foot);
    (*s).ao = (*s).ao * mix(0.8, 1.0, foot);
}

// Windscreen: knitted black screen tied to the chain link at its hems' grommets
// every PR_WS_TIE_M. Its sag (props_instance.wgsl `pr_ws_sag`) is geometry; here its
// slope bends the normal, and the pull at each tie throws diagonal wrinkles into the
// cloth near the hems, uneven from tie to tie. The hems are double-folded tape, a shade
// greyer; the black is sun-faded in soft patches; road dust greys the bottom.
const PR_WS_TIE_M: f32 = 0.61;   // grommets 24 in apart (INFERRED, the usual screen)
const PR_WS_HEM_M: f32 = 0.038;  // 1.5 in binding (INFERRED)
fn pr_ws_hash(x: f32) -> f32 {
    return fract(sin(x * 12.9898) * 43758.547);
}
fn pr_windscreen(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>) {
    let uv = vec2<f32>(local.z * inst.scale.z, local.y * inst.scale.y);
    let fw = max(max(length(vec2<f32>(dlx.z * inst.scale.z, dlx.y * inst.scale.y)), length(vec2<f32>(dly.z * inst.scale.z, dly.y * inst.scale.y))), 1e-5);
    let h = inst.scale.y;
    let seed = f32(inst.variant) * 7.13 + inst.pos.x * 0.37 + inst.pos.z * 0.11;
    // the sag's slope (the geometry's own), by differences.
    let e = 0.02;
    let du = (pr_ws_sag(uv.x + e, uv.y, inst) - pr_ws_sag(uv.x - e, uv.y, inst)) / (2.0 * e);
    let dv = (pr_ws_sag(uv.x, uv.y + e, inst) - pr_ws_sag(uv.x, uv.y - e, inst)) / (2.0 * e);
    // the tie wrinkles: within each grommet span, two diagonal families falling from the
    // tie at about 35 degrees, their depth random per tie, strongest by the hems.
    let tie_m = inst.scale.z / max(round(inst.scale.z / PR_WS_TIE_M), 1.0);
    let span = (uv.x + 0.5 * inst.scale.z) / tie_m;
    let tie = floor(span + 0.5);
    let k = pr_ws_hash(tie + seed);
    let rel = (span - tie) * tie_m;
    let top = exp(-(h - uv.y) / (0.18 + 0.25 * k));
    let bottom = exp(-uv.y / (0.12 + 0.18 * pr_ws_hash(tie + seed + 3.1)));
    let lam = 0.16 + 0.1 * k;
    let w1 = sin(6.2831853 * (rel + 0.7 * (h - uv.y)) / lam);
    let w2 = sin(6.2831853 * (rel - 0.7 * (h - uv.y)) / lam);
    let fold = 1.0 - smoothstep(0.03, 0.12, fw);
    let pulled = smoothstep(0.25, 0.6, pr_ws_hash(tie * 1.31 + seed + 7.7)); // some ties hang slack, no wrinkles
    let wr = (w1 * step(rel, 0.0) + w2 * step(0.0, rel)) * (top * (0.3 + 0.5 * k) + bottom * 0.35) * fold * pulled;
    // a slow crease down the middle of some spans (the screen hung slack there).
    let slack = sin(6.2831853 * uv.x / (1.1 + 0.6 * pr_ws_hash(seed))) * 0.25 * step(0.45, pr_ws_hash(tie * 0.37 + seed)) * fold;
    let along = normalize(vec3<f32>(sin(inst.yaw), 0.0, cos(inst.yaw)));
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let face = normalize(vec3<f32>(cos(inst.yaw), 0.0, -sin(inst.yaw)));
    let sgn = select(-1.0, 1.0, dot((*s).n, face) >= 0.0);
    (*s).n = normalize((*s).n - sgn * (along * (du + 0.22 * wr + slack) + up * (dv + 0.15 * wr)));
    (*s).ao = (*s).ao * (1.0 - 0.15 * max(-wr, 0.0));
    // hems: greyer binding tape at top and bottom.
    let hem = max(1.0 - smoothstep(PR_WS_HEM_M, PR_WS_HEM_M + fw, uv.y), smoothstep(h - PR_WS_HEM_M - fw, h - PR_WS_HEM_M, uv.y));
    (*s).albedo = mix((*s).albedo, (*s).albedo * 1.35, hem);
    (*s).rough = mix((*s).rough, 0.7, hem);
    // sun-faded patches (the black gone to charcoal unevenly).
    let fade = 0.5 + 0.5 * sin(uv.x * 0.9 + seed) * sin(uv.y * 1.7 + uv.x * 0.4 + seed * 2.1);
    (*s).albedo = (*s).albedo * (0.85 + 0.35 * fade);
    // road dust from the street side, greying the bottom third, streaked down by rain.
    let streak = 0.6 + 0.4 * sin(uv.x * 9.0 + seed) * sin(uv.x * 23.0 + seed * 1.7);
    let dust = (1.0 - smoothstep(0.05, 0.7, uv.y)) * streak;
    (*s).albedo = mix((*s).albedo, vec3<f32>(0.11, 0.105, 0.095), 0.55 * dust);
    (*s).rough = mix((*s).rough, 0.95, dust);
}

// The sky a chain-link piece sees past the viaduct's decks (eo-app underpass.rs
// `sky_visibility`, in the instance's pad; 0: open sky) on its ambient light.
fn pr_chain_sky(inst: PrInstance) -> f32 {
    return select(1.0, bitcast<f32>(inst.pad), inst.pad != 0u);
}
"#;

#[cfg(test)]
mod tests {
    #[test]
    fn the_shaders_know_the_fabric() {
        let types = crate::props::pr_types_src();
        assert!(types.contains(&format!("const PR_CHAIN_FABRIC: u32 = {}u;", super::CHAIN_LINK_BASE + super::FABRIC)));
        assert!(types.contains("i.model == PR_CHAIN_FABRIC"), "pr_local shears the fabric by its grade");
        assert!(include_str!("../props_draw.wgsl").contains("pr_chain_fabric(&s, inst, in.local, in.world, in.clip.xy, dlx, dly)"));
        assert!(types.contains(&format!("const PR_CHAIN_SCREEN: u32 = {}u;", super::CHAIN_LINK_BASE + super::WINDSCREEN)));
        assert!(types.contains("i.model == PR_CHAIN_SCREEN"), "pr_local shears the windscreen by its grade");
        assert!(include_str!("../props_draw.wgsl").contains("pr_windscreen(&s, inst, in.local, dlx, dly)"));
    }

    #[test]
    fn the_ids_follow_the_library() {
        assert_eq!(super::CHAIN_LINK_BASE as usize + super::COUNT as usize, super::RENDER_MODEL_COUNT);
    }
}
