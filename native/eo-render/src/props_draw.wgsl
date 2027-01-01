// the street props in the city pass (appended to draw.wgsl +
// look_common.wgsl + look_light.wgsl + props_types.wgsl). Group 0 has
// draw.wgsl's layout with the props library's own buffers and texture
// arrays; group 1 is the look's; group 2 the props data. Lighting, the
// cascaded sun shadow and fog are the city's own `look_light`; the AO pass
// reads the depth these write.
//
// the big texture array (vegetation atlas, sign faces, printed
// faces), sign legends on the plates (the face atlas's alpha is the plate's
// outline, alpha-tested), the detectable-warning domes as a normal detail on
// the pad (the JS dome grid's pitch, base and height), back-lit leaves (a
// transmission term under the sun), wind sway (props_types.wgsl `pr_wind`),
// and the dithered cross-fade pipelines (`*_fade`) for views 4 and 5.

const PR_TEX: u32 = 256u;
const PR_CUT: u32 = 512u;
const PR_LENS: u32 = 1024u;
const PR_PED_HAND: u32 = 2048u;
const PR_PED_WALK: u32 = 4096u;
const PR_PLATE: u32 = 8192u;
const PR_GLB_MAPS: u32 = 16384u;
const PR_BIG: u32 = 32768u;
const PR_LEAF: u32 = 65536u;
const PR_ROCK: u32 = 131072u;
// the meadow patches (props_lib2/vegetation_models.rs P_MEADOW*, P_BLADE_PBR).
const PR_MEADOW: u32 = 262144u;
const PR_MEADOW_LIVE: u32 = 524288u;
const PR_MEADOW_MAT: u32 = 1048576u;
const PR_BLADE_PBR: u32 = 2097152u;
const PR_MEADOW_THICK: u32 = 4194304u;
const PR_MEADOW_SOIL: u32 = 8388608u;
// a tree's crown core (`--tree-crowns`): its leaves are drawn on it (`pr_crown_leaves`; props_lib2.rs `P_CROWN`, clear of the lens bits 24..25).
const PR_CROWN: u32 = 67108864u;
// curated park botanical PBR cards & bark (props_lib.rs `P_PARK_BOTANICAL`, bit 27).
const PR_PARK_BOT: u32 = 134217728u;
// (signal models) the lens and face images: a 2 x 2 grid, each lens or face inset by
// PR_SIGNAL_INSET of the image in its cell (the provenance's `cellInset`, props_lib
// SIGNAL_CELL_INSET); a cell spans PR_SIGNAL_CELL of the image.
const PR_SIGNAL_INSET: f32 = 0.02;
const PR_SIGNAL_CELL: f32 = 0.46; // 0.5 - 2 x PR_SIGNAL_INSET
// the unlit lens and face images' share as the glass's albedo (the glass's own gloss reflects the sky)
const PR_SIGNAL_OFF_ALBEDO: f32 = 0.6;
// a lit symbol's mask is its LEDs (their discs cover the provenance's `maskCoverOfSymbol`, 0.575,
// of the symbol): raised to the radiance the whole symbol had before (1 / that cover)
const PR_SIGNAL_MASK_GAIN: f32 = 1.74;

/// A lens or face's 0..1 coordinates into its cell (origin: the cell's top left in the image).
fn pr_signal_cell(uv: vec2<f32>, origin: vec2<f32>) -> vec2<f32> {
    return origin + vec2<f32>(PR_SIGNAL_INSET) + clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * PR_SIGNAL_CELL;
}

@group(2) @binding(0) var<uniform> pr: PrParams;
@group(2) @binding(1) var<storage, read> pr_instances: array<PrInstance>;
@group(2) @binding(2) var<storage, read> pr_visible: array<u32>;
// Per lamp channel: a vehicle head's lit lens (0 red, 1 amber, 2 green, 3 dark);
// a pedestrian head's bits (1 hand lit, 2 walking person lit).
// Plate face colours (sRGB) by face index, then the plate back, then (props2) each face's atlas tile.
@group(2) @binding(4) var<storage, read> pr_faces: array<vec4<f32>>;
// Lens tone inputs: lit red, amber, green, then unlit; w of [0] the ACES scale.
@group(2) @binding(5) var<uniform> pr_lens: array<vec4<f32>, 6>;
// Props material flags (vertex-visible mirror of group 0's materials buffer).
@group(2) @binding(8) var<storage, read> pr_materials: array<Material>;
// the big array.
@group(2) @binding(9) var pr_big: texture_2d_array<f32>;
// The data layout binds these arrays for both shader profiles. Only
// signed fig slots may use them outside the photoreal profile.
// 4K/2K BC7 hero-prop PBR texture arrays (`props.rs`, bindings 10..12; `pr.extra.w` = layer count, 0 when stand-in).
@group(2) @binding(10) var pr_hero_albedo: texture_2d_array<f32>;
@group(2) @binding(11) var pr_hero_normal: texture_2d_array<f32>;
@group(2) @binding(12) var pr_hero_orm: texture_2d_array<f32>;

struct PrOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec3<f32>,
    @location(4) @interpolate(flat) material: u32,
    @location(5) @interpolate(flat) inst: u32,
    // the model-space position (plates, pads) and the cross-fade (t, arriving 1 / leaving 0).
    @location(6) local: vec3<f32>,
    @location(7) @interpolate(flat) fade: vec2<f32>,
// sf:PROP_FAR+
    // (`--prop-far-shadow`) the far map's sun visibility at the vertex (`pr_far_sun`).
    @location(8) far_sun: f32,
// sf:end
// sf:CROWN|LEAF_SHADE+
    // (`--crown-light`) the wind weight: a tree vertex's height in its crown (props_lib2.rs `tree_mesh`).
    @location(9) sway: f32,
// sf:end
// sl:on+
    // (`--signal-light`) a lens's or pedestrian face's glass (`pr_sl_glass_vertex`): its sky
    // reflection, and the sky's irradiance its unlit module returns (w; x its albedo); on the
    // vehicle head's body, the lit lens's light on its visor (`pr_sl_visor_light`; x its albedo).
    @location(10) glass: vec4<f32>,
    // (`--signal-light`) the share of the sun the glass sees through its visor or hood (`pr_sl_exit`)
    @location(11) sun_vis: f32,
// sl:end
// sf:SMOOTH_UV_ALL+
    // (`--smooth-uv`) cook-time baked signed geometric curvature & crevice AO (`PropVertex.normal[3]`, Snorm8 -> -1..+1).
    @location(12) baked_curv: f32,
// sf:end
// fig:on+
    @location(13) fig_tangent: vec4f,
// fig:end
// ll:on+
    // (`--leaf-light`) a survey tree's two light bytes (props_lib2/leaf_light.rs), 0 on all else.
    @location(14) leaf_seen: vec2<f32>,
// ll:end
};

@vertex
fn prop_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) material: u32,
    @location(5) sway: f32,
    @builtin(instance_index) ii: u32,
    @builtin(vertex_index) vi: u32,
) -> PrOut {
    if (pr_grove_marker(ii, vi, pr_fig_tag(sway) || pr_brick_point_tag(sway))) {
        let rec = pr_grove_record(ii);
        let shade = vec4u(pr_visible[rec], pr_visible[rec + 1u], pr_visible[rec + 2u], pr_visible[rec + 3u]);
        let header = pr_grove_header(ii, shade.y);
        let start = pr_grove_block(header, pr_visible[header + 2u], shade.y);
        let brick = vec4u(pr_visible[start], pr_visible[start + 1u], pr_visible[start + 2u], pr_visible[start + 3u]);
        let bit = pr_grove_bit(ii, brick.xy, pr_visible[start + 4u]);
        let v = pr_grove_vertex(vi, pr_visible[header + 1u], bit, shade, brick);
        return pr_vs_core(v.pos, v.normal, v.uv, v.color, v.material, v.sway, pr_visible[header]);
    }
// fig:on+
    if (pr_brick_point_tag(sway)) {
        let at = pr_brick_point_at(ii, false);
        var result = pr_fig_output(pr_brick_point_vertex(at), arrayLength(&pr_visible) - 2u);
        let front = dot(result.normal, frame.cam_pos.xyz - result.world) >= 0.;
        let delta = pr_brick_point_delta(sway, front);
        result.clip = pr_brick_point_clip(at, delta);
        // Screen y grows down. The UV at the centre stays fixed while
        // dpdx and dpdy see the resolver's (d,d) and (-d,d) gradients.
        let d = bitcast<f32>(pr_lamps[at + 25u]);
        result.uv += vec2f(delta.x + delta.y, delta.x - delta.y) * d;
        return result;
    }
    if (pr_fig_tag(sway)) {
        let fig = pr_fig_vertex(PrPageVertex(pos, normal, uv, color, material, sway), ii, false);
        return pr_fig_output(fig, pr_fig_visible(ii, sway));
    }
// fig:end
    return pr_vs_core(pos, normal, uv, color, material, sway, ii);
}

// fig:on+
fn pr_fig_output(fig: PrFigVertex, visible: u32) -> PrOut {
    let b = fig.surface;
    var result = pr_vs_core(b.pos, b.normal, b.uv, b.color, b.material, b.sway, visible);
    let i = pr_instances[result.inst];
    let bitangent = cross(b.normal.xyz, fig.tangent.xyz);
    let bw = pr_rot(i.yaw, pr_local_dir(i, bitangent / max(i.scale, vec3f(1e-3))));
    result.fig_tangent = vec4f(normalize(cross(bw, result.normal)), fig.tangent.w);
    result.color = b.color.rgb;
    return result;
}
// fig:end

// `prop_vs`'s body: the instance's transform and wind, the normal, the colour, the lit glass
// and lenses, the cross-fade. A vertex entry point of the leaf pipeline shares it (its own
// outputs added after), so a leaf is placed and moved as every prop is.
fn pr_vs_core(pos: vec3<f32>, normal: vec4<f32>, uv: vec2<f32>, color: vec4<f32>, material: u32, sway: f32, ii: u32) -> PrOut {
    let word = pr_visible[ii];
    let idx = word & PR_INDEX_MASK;
    let inst = pr_instances[idx];
    let mflags = pr_materials[material].flags;
    let is_leaf = (mflags & PR_LEAF) != 0u || ((mflags & (PR_PARK_BOT | PR_CUT)) == (PR_PARK_BOT | PR_CUT));
    let vpos = pr_verge_vertex(inst, pos);
    let world = pr_world_leaf(inst, vpos, uv, sway, is_leaf);
    var out: PrOut;
    if (SF_Z_STABILIZE) {
        let pr_overlay = (mflags & (PR_PLATE | PR_MEADOW_SOIL | PR_MEADOW_MAT)) != 0u;
        let pr_rank = select(7u, 8u, pr_overlay);
        let pr_hash = zstab_hash(
            bitcast<u32>(i32(round(inst.pos.x * 100.0))),
            bitcast<u32>(i32(round(inst.pos.y * 100.0))),
            bitcast<u32>(i32(round(inst.pos.z * 100.0))),
            (inst.model << 12u) ^ material,
        );
        // Reserve slot 0 of rank 8 for dynamic agents so agents always beat static overlays.
        let pr_slot = select(pr_hash & 31u, 1u + (pr_hash % 31u), pr_overlay);
        out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, pr_rank, pr_slot);
    } else {
        out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    }
    out.world = world;
    var nw = pr_rot(inst.yaw, pr_local_dir(inst, normal.xyz / max(inst.scale, vec3<f32>(1e-3))));
    if (PR_BOX_MODEL != PR_NONE && inst.model == PR_BOX_MODEL && is_leaf && sway <= -2.0) {
        // Blade offsets and normals are rigid in the attachment frame.
        nw = pr_rot(inst.yaw, normal.xyz);
    }
    if (PR_BIRDS && inst.model == PR_HUMMINGBIRD && sway > 0.5) {
        nw = pr_rot(inst.yaw, pr_bird_stroke(inst, sign(pos.x), normal.xyz));
    }
    if (pr_blackbird(inst) && sway > 0.5) {
        nw = pr_rot(inst.yaw, pr_blackbird_turn(inst,normal.xyz/max(inst.scale,vec3<f32>(1e-3))));
    }
    if (pr_mallard(inst)) {
        nw = pr_rot(inst.yaw, pr_waterbird_turn(inst, pr_swim_phase(inst), normal.xyz, sway));
    }
    // the slope shear's inverse transpose (pr_veg_grad).
    let g = pr_veg_grad(inst);
    nw = vec3<f32>(nw.x - g.x * nw.y, nw.y, nw.z - g.y * nw.y);
    // a tree's lean (`pr_tree_lean`): the shear's inverse transpose
    let lean = pr_tree_lean(inst);
    nw = vec3<f32>(nw.x, nw.y - lean.x * nw.x - lean.y * nw.z, nw.z);
    out.normal = nw;
    out.uv = uv;
    out.color = srgb_decode(color.rgb);
// ll:on+
    let by_leaf = pr_ll_tree(inst.model) && normal.w > 0.0;
    out.leaf_seen = select(vec2<f32>(0.0), vec2<f32>(normal.w * 127.0, color.a * 255.0), by_leaf);
// ll:end
// po:on+
// ll:on+
    if (SF_LUMINAIRES && color.a < 0.9 && !is_leaf && !by_leaf) {
// ll:off+
    if (SF_LUMINAIRES && color.a < 0.9 && !is_leaf) {
// ll:end
        // (`--luminaires`) a district light's lit glass: its radiance (`pr_lamp_glass`) in the colour
        // (a leaf's alpha is its card id, not glass: eo-render props_lib2.rs `arbor_mesh`)
        out.color = pr_lamp_glass(color, inst, pos, normalize(look.cam_pos.xyz - world));
    }
// po:end
// sl:on+
    // (`--signal-light`; props.rs `signal_light_select` keeps this block or the next)
    out.glass = vec4<f32>(0.0);
    out.sun_vis = 1.0;
    if (PR_SIGNAL_LIGHT && (inst.model == PR_SIGNAL_HEAD || inst.model == PR_PED_HEAD) && (pr_materials[material].flags & (PR_LENS | PR_PED_HAND | PR_PED_WALK)) != 0u) {
        // a lens's radiance, a pedestrian face's units x lobe (`pr_sl_vertex`) in the colour; the
        // glass's sky (`pr_sl_glass_vertex`) and the sun's share through its visor or hood
        let ve = normalize(look.cam_pos.xyz - world);
        let lens = (pr_materials[material].flags & PR_LENS) != 0u;
        out.color = pr_sl_vertex(pr_materials[material].flags, inst, ve);
        out.glass = pr_sl_glass_vertex(inst, uv, normalize(nw), ve, lens, (pr_materials[material].flags & PR_TEX) != 0u);
        out.sun_vis = pr_sl_exit(inst, uv, look.key_dir.xyz, lens);
    } else if (PR_SIGNAL_LIGHT && inst.model == PR_SIGNAL_HEAD) {
        // the lit lens's light on its visor's inside (`pr_sl_visor_light`)
        // and on a visor's inside, how much of it sees out (`pr_sl_wall_vis`: its occlusion)
        // (the signal models' body, its baked maps; the drawn head's as before)
        let wall = select(1.0, pr_sl_wall_vis(pos, normal.xyz), (pr_materials[material].flags & PR_GLB_MAPS) != 0u);
        out.glass = vec4<f32>(pr_sl_visor_light(inst, pos, normal.xyz, pr_rot(-inst.yaw, normalize(look.cam_pos.xyz - world))), wall);
    }
// sl:end
// sl:off+
// po:on+
    if (SF_SIGNAL_SPILL && inst.model == PR_SIGNAL_HEAD && (materials[material].flags & PR_LENS) != 0u) {
        // (`--signal-spill`) a signal lens's radiance (`pr_signal_lens`) in the colour (a lens's albedo is 0)
        out.color = pr_signal_lens(materials[material].flags, inst, normalize(look.cam_pos.xyz - world));
    }
// po:end
// sl:end
    out.material = material;
    out.inst = idx;
    out.local = pos;
    let view = ii / max(pr.counts.z, 1u);
    out.fade = vec2<f32>(f32((word >> 17u) & 255u) / 255.0, select(0.0, 1.0, view == 5u));
// sf:PROP_FAR+
    out.far_sun = pr_far_sun(world);
// sf:end
// sf:CROWN|LEAF_SHADE+
    out.sway = sway;
    if (is_leaf && sway <= -1.0) {
        // Crown shading expects the original leaf height response.
        let height_sq = select((-1.0 - sway) / 0.6, pos.y * pos.y * 0.01, PR_BOX_MODEL != PR_NONE && inst.model == PR_BOX_MODEL);
        out.sway = 0.15 + 0.85 * pow(clamp(height_sq, 0.0, 1.0), 0.75);
    }
// sf:end
// sf:SMOOTH_UV_ALL+
// ll:off+
    out.baked_curv = normal.w;
// ll:on+
    out.baked_curv = select(normal.w, 0.0, by_leaf);
// ll:end
// sf:end
    return out;
}
// sf:PROP_FAR+

// (`--prop-far-shadow`) The sun's visibility from the far map (far_shadow.wgsl)
// at a vertex past the cascades' fade start (`cascade_split.w`): the props'
// fragment shaders compile the cascades alone (look.rs `ShadowLevels::Near`,
// the cut-out pipeline at the edge of what Apple's compiler takes), so past the
// cascades a street tree, palm or pole in a building's shadow stood in full sun.
// Looked up here, once a vertex, and read by `lk_shadow` through
// `lk_far_vertex`. The map holds buildings, terrain and structures, not props,
// so a prop never shadows itself in it; the normal offset is the ground's (up).
fn pr_far_sun(world: vec3<f32>) -> f32 {
    let vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (vd < look.cascade_split.w || look.key_dir.w <= 0.0 || !lk_far_on()) {
        return 1.0;
    }
    return lk_far_shadow(world, vec3<f32>(0.0, 1.0, 0.0));
}
// sf:end

// value noise in [0, 1] (rock grain).
fn pr_hash3(p: vec3<f32>) -> f32 {
    var q = fract(p * 0.1031);
    q = q + dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn pr_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(pr_hash3(i), pr_hash3(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
    let b = mix(pr_hash3(i + vec3<f32>(0.0, 1.0, 0.0)), pr_hash3(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
    let c = mix(pr_hash3(i + vec3<f32>(0.0, 0.0, 1.0)), pr_hash3(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
    let d = mix(pr_hash3(i + vec3<f32>(0.0, 1.0, 1.0)), pr_hash3(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// Analytic UV-space micro-normal perturbation for leaf veins, petal ribs, bark ridges, and timber grain.
fn pr_uv_bump(n_in: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, duvx: vec2<f32>, duvy: vec2<f32>, gu: f32, gv: f32) -> vec3<f32> {
    let r1 = cross(dpy, n_in);
    let r2 = cross(n_in, dpx);
    let t = r1 * duvx.x + r2 * duvy.x;
    let b = r1 * duvx.y + r2 * duvy.y;
    let t2 = dot(t, t);
    let b2 = dot(b, b);
    var out_n = n_in;
    if (t2 > 1e-20) {
        out_n = out_n - t * (inverseSqrt(t2) * gu);
    }
    if (b2 > 1e-20) {
        out_n = out_n - b * (inverseSqrt(b2) * gv);
    }
    let nb = normalize(out_n);
    return select(n_in, nb, all(nb == nb));
}

// interleaved gradient noise, the dither of the cross-fade.
fn pr_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn pr_fade_test(in: PrOut) {
// sf:LOD_FADE-
    let n = pr_dither(floor(in.clip.xy));
    let t = in.fade.x;
// sf:end
// sf:LOD_FADE+
    // (`--temporal-lod-fade`) the pattern moves every frame (Jimenez's
    // interleaved gradient noise stepped 5.588238 px a frame over 64 frames),
    // so the temporal anti-aliasing resolves the pair to a blend of the two
    // levels instead of a fixed screen door; and the blend takes the middle of
    // the band only, so an instance shows one level whole over most of it and
    // two levels whose silhouettes differ (the palm's near and far models) are
    // seen together over a short reach.
    let n = pr_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w));
    let t = smoothstep(0.3, 0.7, in.fade.x);
// sf:end
    // Incoming and outgoing meshes own complementary samples, including ties.
    if ((in.fade.y > 0.5) != (n < t)) {
        discard;
    }
}

// a sign plate's face tile (u0, v0 up, du, dv), zero without an atlas.
fn pr_face_tile(variant: u32) -> vec4<f32> {
    let f = u32(pr.lens.w);
    let n = arrayLength(&pr_faces);
    if (!PR_SIGN_ATLAS || (pr.mode.z & PR_F_SIGNS) == 0u || f == 0u || n < 2u * f + 1u) {
        return vec4<f32>(0.0);
    }
    return pr_faces[f + 1u + min(variant, f - 1u)];
}

fn pr_face_uv(tile: vec4<f32>, local: vec3<f32>) -> vec2<f32> {
    let s = clamp(local.xy + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    return vec2<f32>(tile.x + s.x * tile.z, 1.0 - (tile.y + s.y * tile.w));
}

// --ref-lookdev. Oxidation, rust, soot and chalking on the fallback plates.
// The modelled SFMTA signs have their own maps (build-street-signs-v1.py).
fn pr_sign_wear(local: vec3<f32>, facing: vec2<f32>, p_seed: f32, grain: f32, sheeting: f32) -> vec4<f32> {
    // Mast-arm D3-1 blades already carry fade and streaks in their atlas
    // (sign_atlas::arm_name_signs), and hang from brackets behind the face.
    if (sheeting < 1.0) {
        return vec4<f32>(0.0);
    }
    let age_s = 0.30 + 0.70 * p_seed;
    // The cuboid's +Z face has V up. Match the artwork's V down so rain
    // starts at the upper rim and steel hardware stains the sheet below.
    let uv_c = pr_face_uv(vec4<f32>(0.0, 0.0, 1.0, 1.0), local);
    let edge_d = min(min(uv_c.x, 1.0 - uv_c.x), min(uv_c.y, 1.0 - uv_c.y));
    let edge_ox = (1.0 - smoothstep(0.015, 0.068, edge_d)) * smoothstep(0.34, 0.78, grain) * age_s;
    // Rust from the two fasteners on the post centreline.
    let bx = 1.0 - smoothstep(0.014, 0.055, abs(uv_c.x - 0.5));
    let d_b1 = uv_c.y - 0.14;
    let d_b2 = uv_c.y - 0.86;
    let drip1 = bx * smoothstep(-0.015, 0.015, d_b1) * exp(-max(d_b1, 0.0) * 5.8);
    let drip2 = bx * smoothstep(-0.015, 0.015, d_b2) * exp(-max(d_b2, 0.0) * 8.5);
    let bolt_rust = clamp((drip1 + drip2 * 0.75) * (0.55 + 0.45 * grain) * age_s, 0.0, 1.0);
    let soot = exp(-uv_c.y * 4.2) * smoothstep(0.40, 0.84, st_noise(vec2<f32>(uv_c.x * 18.0 + p_seed * 6.0, uv_c.y * 2.5))) * 0.48 * age_s;
    // Use the same cumulative exposure as SF facade paint (FP_SUN_FACE,
    // facade_age.wgsl). The plate's +Z axis is fixed across day and night.
    let exposure = clamp(0.55 + 0.45 * dot(facing, vec2<f32>(-0.37, 0.93)), 0.15, 1.0);
    let uv_fade = exposure * (1.0 - uv_c.y * 0.55) * 0.18 * age_s;
    return vec4<f32>(edge_ox, bolt_rust, soot, uv_fade);
}

// ---- tree basins (eo-props `basins.rs`, `--tree-basins`) ----
// The bed is drawn here in the basin's own metres (x across the walk, y along
// the kerb): the scanned CC0 `park_dirt` soil where the scanned sets are on
// (a fresh patch of it in every basin, its detail round the basin's tone),
// else drawn grain, clods, grit and a few stones; over it damp patches and
// the watered ground round the trunk, the root flare, leaf litter piled
// against the cut edge, a cigarette end now and then, moss where it stays
// damp, and the shade line where the soil meets the walk's cut face. Past the cut edge (the L0
// mesh's fringe, drawn by the cutout pipeline) only the crumbs and leaves
// kicked onto the walk are kept. Every term fades by the pixel's footprint.
// Tones are authored (INFERRED) near neutral: the look's grading lifts the
// warmth of dark tones (a #3a342e bed rendered 5.7:1 red to blue in sun).
const PR_BASIN_TRUNK_STEP_M: f32 = 0.05; // eo-props basins::TRUNK_STEP_M
const PR_BASIN_DRY: vec3<f32> = vec3<f32>(0.092, 0.082, 0.072);
const PR_BASIN_DAMP: vec3<f32> = vec3<f32>(0.045, 0.040, 0.036);
const PR_BASIN_ROOT: vec3<f32> = vec3<f32>(0.062, 0.054, 0.046);
const PR_BASIN_MOSS: vec3<f32> = vec3<f32>(0.040, 0.050, 0.026);

// the trunk's offset across the basin (local X, m): the variant's bits 11-14 and sign bit 15.
fn pr_basin_trunk(inst: PrInstance) -> f32 {
    let k = f32((inst.variant >> 11u) & 15u) * PR_BASIN_TRUNK_STEP_M;
    return select(k, -k, (inst.variant & 0x8000u) != 0u);
}

// A layer of lumps (clods or stones): one in a cell (`p`, cells) with
// probability `density`, an irregular dome inside its own cell, so no network of cell
// edges. xy the surface gradient (per m), z the cavity at its foot, w its share; `k` its
// footprint fade.
fn pr_lumps(p: vec2<f32>, salt: f32, per_m: f32, height_m: f32, density: f32, k: f32) -> vec4<f32> {
    let id = floor(p);
    if (k <= 0.0 || st_hash(id + vec2<f32>(salt, 43.0)) >= density) {
        return vec4<f32>(0.0);
    }
    let centre = vec2<f32>(0.3) + 0.4 * vec2<f32>(st_hash(id + vec2<f32>(salt, 47.0)), st_hash(id + vec2<f32>(53.0, salt)));
    let d = p - id - centre;
    let dist = max(length(d), 1e-4);
    let a = atan2(d.y, d.x);
    let w = st_hash(id + vec2<f32>(salt, 59.0)) * 6.2832;
    let r = mix(0.12, 0.26, st_hash(id + vec2<f32>(61.0, salt))) * (1.0 + 0.2 * sin(a * 3.0 + w) + 0.1 * sin(a * 5.0 + w * 1.7));
    let t = dist / r;
    // h = height (1 - t^2) inside: dh/d(dist) = -2 height t / r.
    let inside = 1.0 - smoothstep(0.92, 1.0, t);
    let grad = (d / dist) * (-2.0 * height_m * min(t, 1.0) / r) * per_m;
    let cavity = smoothstep(1.45, 1.0, t) * step(1.0, t);
    return vec4<f32>(grad * inside * k, cavity * k, inside * k);
}

struct PrLeaf {
    cover: f32,
    tone: vec3<f32>,
    // the leaf's tilt (its surface gradient), how far toward its curled edge the pixel is, its midrib.
    tilt: vec2<f32>,
    curl: f32,
    rib: f32,
};

// One layer of fallen leaves over the basin and the walk round it (`q` m, `off` the basin's
// pattern offset): cells of `cell_m`, each a pointed oval at its own angle, the topmost
// covering one. A leaf lies where its centre's density lets it: `base` on the bed, up to
// `pile` within 0.16 m of the cut edge, `spill` just past it, none further out.
fn pr_leaves(q: vec2<f32>, off: vec2<f32>, half: vec2<f32>, cell_m: f32, salt: f32, base: f32, pile: f32, spill: f32, fw: f32) -> PrLeaf {
    var o: PrLeaf;
    o.cover = 0.0;
    o.tone = vec3<f32>(0.0);
    o.tilt = vec2<f32>(0.0);
    o.curl = 0.0;
    o.rib = 0.0;
    let p = (q + off) / cell_m;
    let i = floor(p);
    let fwc = max(fw / cell_m, 1e-4);
    var best = 2.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = i + vec2<f32>(f32(x), f32(y));
            let h = vec4<f32>(st_hash(id + vec2<f32>(salt, 3.3)), st_hash(id + vec2<f32>(7.7, salt)), st_hash(id + vec2<f32>(salt, 5.1)), st_hash(id + vec2<f32>(2.9, salt)));
            let centre = id + vec2<f32>(0.2) + 0.6 * vec2<f32>(st_hash(id + vec2<f32>(salt, 11.0)), st_hash(id + vec2<f32>(13.0, salt)));
            let cq = centre * cell_m - off;
            let ed = min(half.x - abs(cq.x), half.y - abs(cq.y));
            var dens = mix(base, pile, 1.0 - smoothstep(0.0, 0.16, ed));
            if (ed < 0.0) {
                dens = spill * (1.0 - smoothstep(0.0, 0.08, -ed));
            }
            if (h.x >= dens) {
                continue;
            }
            let a = h.y * 6.2832;
            let r = p - centre;
            let u = r.x * cos(a) + r.y * sin(a);
            let v = -r.x * sin(a) + r.y * cos(a);
            let len = mix(0.3, 0.5, h.z);
            let t = u / len;
            if (abs(t) >= 1.0) {
                continue;
            }
            // narrow to broad, pointed or blunt, and some broken (a bite of noise out of them).
            let blunt = st_hash(id + vec2<f32>(salt, 37.0));
            let half_w = len * mix(0.22, 0.6, h.w) * pow(max(1.0 - t * t, 0.0), mix(1.0, 0.55, blunt)) * (1.0 + 0.3 * t);
            var cover = clamp((half_w - abs(v)) / fwc + 0.5, 0.0, 1.0);
            if (st_hash(id + vec2<f32>(41.0, salt)) < 0.45) {
                cover = cover * smoothstep(0.38, 0.46, st_noise(r * 9.0 + id * 3.7));
            }
            // the lowest hash lies on top.
            if (cover <= 0.0 || h.x >= best) {
                continue;
            }
            best = h.x;
            o.cover = cover;
            let k = st_hash(id + vec2<f32>(salt, 17.0));
            // mostly old and dull: dark and decayed, brown, a dry tan, a yellowed one now and then,
            // each dusted with the soil.
            var tone = vec3<f32>(0.042, 0.037, 0.032);
            if (k > 0.4) {
                tone = vec3<f32>(0.08, 0.064, 0.05);
            }
            if (k > 0.76) {
                tone = vec3<f32>(0.125, 0.105, 0.082);
            }
            if (k > 0.95) {
                tone = vec3<f32>(0.14, 0.122, 0.07);
            }
            o.tone = mix(tone * mix(0.8, 1.15, st_hash(id + vec2<f32>(23.0, salt))), PR_BASIN_DRY, mix(0.15, 0.5, st_hash(id + vec2<f32>(salt, 19.0))));
            o.tilt = (vec2<f32>(st_hash(id + vec2<f32>(salt, 29.0)), st_hash(id + vec2<f32>(31.0, salt))) - 0.5) * 0.7;
            o.curl = smoothstep(0.55, 1.0, abs(v) / max(half_w, 1e-4));
            o.rib = (1.0 - smoothstep(0.0, max(0.035 * len, fwc), abs(v))) * (1.0 - smoothstep(0.7, 1.0, abs(t)));
        }
    }
    return o;
}

// The root flare at `d` from the trunk (m): five roots wandering out 0.12-0.5 m, half
// buried and tapering (3.5 to 1 cm half width), under a low mound. x the height (m),
// y the roots' cover (antialiased by `fw`).
fn pr_root_h(d: vec2<f32>, seed: f32, fw: f32) -> vec2<f32> {
    let rr = length(d);
    let phase = atan2(d.y, d.x) * 5.0 + (st_noise(vec2<f32>(rr * 6.0, seed)) - 0.5) * 2.0 + seed * 6.2832;
    let n = round(phase / 6.2832);
    let root = n - 5.0 * floor(n / 5.0);
    let reach = mix(0.12, 0.5, st_hash(vec2<f32>(root, seed)));
    let hw = mix(0.035, 0.01, clamp(rr / reach, 0.0, 1.0));
    let lat = abs(phase - n * 6.2832) / 5.0 * rr;
    let x = clamp(lat / hw, 0.0, 1.0);
    let out = 1.0 - smoothstep(reach * 0.75, reach, rr);
    let h = sqrt(1.0 - x * x) * hw * 0.5 * out + 0.012 * (1.0 - smoothstep(0.05, 0.4, rr));
    return vec2<f32>(h, clamp((hw * 0.9 - lat) / max(fw, 1e-4) + 0.5, 0.0, 1.0) * out);
}

// Past the cut edge: the crumbs and leaves on the walk. cover, then the tone.
fn pr_basin_spill(q: vec2<f32>, off: vec2<f32>, half: vec2<f32>, ed: f32, fw: f32) -> PrLeaf {
    let cell_m = select(0.1, 0.105, SF_PHOTO_TONEMAP);
    let spill_d = select(0.15, 0.28, SF_PHOTO_TONEMAP);
    var o = pr_leaves(q, off, half, cell_m, 1.0, 0.0, 0.35, spill_d, fw);
    // crumbs (3-12 mm) within 6-10 cm of the edge in patches, gone where a pixel spans one.
    let per = select(70.0, 52.0, SF_PHOTO_TONEMAP);
    let p = (q + off) * per;
    let id = floor(p);
    let patchy = smoothstep(0.4, 0.75, st_noise((q + off) * 9.0));
    let reach = select(0.06, 0.10, SF_PHOTO_TONEMAP);
    let fw_lo = select(0.004, 0.010, SF_PHOTO_TONEMAP);
    let fw_hi = select(0.01, 0.028, SF_PHOTO_TONEMAP);
    let spill = (1.0 - smoothstep(0.0, reach, -ed)) * (1.0 - smoothstep(fw_lo, fw_hi, fw)) * patchy;
    if (st_hash(id + vec2<f32>(3.0, 61.0)) < spill * select(0.5, 0.65, SF_PHOTO_TONEMAP)) {
        let centre = id + vec2<f32>(0.3) + 0.4 * vec2<f32>(st_hash(id + vec2<f32>(67.0, 1.0)), st_hash(id + vec2<f32>(1.0, 71.0)));
        let r = mix(0.1, 0.32, pow(st_hash(id + vec2<f32>(73.0, 5.0)), 2.0));
        let crumb = clamp((r - length(p - centre)) / max(fw * per, 1e-4) + 0.5, 0.0, 1.0);
        if (crumb > o.cover) {
            o.cover = crumb;
            o.tone = PR_BASIN_DRY * mix(1.0, 1.5, st_hash(id + vec2<f32>(79.0, 2.0)));
            o.tilt = vec2<f32>(0.0);
            o.curl = 0.3;
            o.rib = 0.0;
        }
    }
    return o;
}

struct PrBasinAt {
    q: vec2<f32>,
    dqx: vec2<f32>,
    dqy: vec2<f32>,
    off: vec2<f32>,
    half: vec2<f32>,
    ed: f32,
    fw: f32,
    seed: f32,
};

fn pr_basin_at(inst: PrInstance, local: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>) -> PrBasinAt {
    var a: PrBasinAt;
    let sc = vec2<f32>(inst.scale.x, inst.scale.z);
    a.q = local.xz * sc;
    a.dqx = dlx.xz * sc;
    a.dqy = dly.xz * sc;
    a.half = sc * 0.5;
    a.fw = max(length(abs(a.dqx) + abs(a.dqy)), 1e-5);
    a.seed = fract(dot(inst.pos.xz, vec2<f32>(0.0173, 0.0219))) * 61.0;
    a.off = vec2<f32>(a.seed, a.seed * 0.7);
    a.ed = min(a.half.x - abs(a.q.x), a.half.y - abs(a.q.y));
    return a;
}

// the cutout test: past the cut edge only the spilled crumbs and leaves.
fn pr_basin_cut(inst: PrInstance, local: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>) -> bool {
    let a = pr_basin_at(inst, local, dlx, dly);
    return a.ed >= 0.0 || pr_basin_spill(a.q, a.off, a.half, a.ed, a.fw).cover >= 0.5;
}

fn pr_basin(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, world: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let a = pr_basin_at(inst, local, dlx, dly);
    let tc = vec2<f32>(pr_basin_trunk(inst), 0.0);
    let dt = a.q - tc;
    let rr = length(dt);
    if (SF_PHOTO_TONEMAP && a.ed >= 0.0) {
        pr_mulch_unified(s, world, dpx, dpy, a.ed, rr);
        return;
    }
    let qs = a.q + a.off;
    var g = vec2<f32>(0.0);
    var tn = vec2<f32>(0.0);
    var albedo = PR_BASIN_DRY;
    var rough = 0.95;
    var ao = 1.0;
    // the scanned soil (CC0 `park_dirt`) where the sets are on, else the drawn one.
    let scan = cc0_on(CC0_RUN_GROUND);
    if (a.ed < 0.0) {
        let o = pr_basin_spill(a.q, a.off, a.half, a.ed, a.fw);
        let spill_boost = select(vec3<f32>(1.0), vec3<f32>(2.25, 1.98, 1.52), SF_PHOTO_TONEMAP);
        albedo = o.tone * spill_boost * (1.0 - 0.3 * o.curl) * (1.0 - 0.25 * o.rib);
        g = o.tilt;
        rough = select(0.8, 0.84, SF_PHOTO_TONEMAP);
        if (SF_PHOTO_TONEMAP) {
            ao = mix(0.74, 0.92, smoothstep(0.0, 0.08, -a.ed));
        }
    } else {
        // damp patches, the watered ground round the trunk, the edge.
        let m = st_noise(qs * 2.3) * 0.6 + st_noise(qs * 6.1 + vec2<f32>(3.1)) * 0.4;
        let damp = clamp(smoothstep(0.5, 0.78, m) * select(0.6, 0.35, scan) + (1.0 - smoothstep(0.12, 0.5, rr)) * 0.4 + (1.0 - smoothstep(0.0, 0.06, a.ed)) * 0.25, 0.0, 1.0);
        let tone = mix(PR_BASIN_DRY, PR_BASIN_DAMP, damp);
        if (scan) {
            // the scan's detail round the basin's tone (half its own colour variation),
            // a fresh patch of it in every basin; its relief in cc0_ground_apply's frame.
            let l = CC0_L_PARK_DIRT;
            let inv = cc0_linv(l);
            let t = cc0_tap((a.q + a.off * 1.9) * inv, a.dqx * inv, a.dqy * inv, l);
            let rel = t.alb.rgb / max(cc0_lmean(l).rgb, vec3<f32>(1e-3));
            albedo = tone * max(mix(vec3<f32>(dot(rel, CC0_LUMA)), rel, 0.5), vec3<f32>(0.0));
            rough = clamp(t.rough / max(cc0_lmisc(l).x, 0.05) * mix(0.95, 0.82, damp), 0.3, 1.0);
            ao = clamp(t.ao / max(cc0_lmisc(l).y, 0.05), 0.3, 1.0);
            tn = t.n;
        } else {
            albedo = tone * mix(0.85, 1.12, st_noise(qs * 11.0));
            rough = mix(0.97, 0.84, damp);
            // mottled grain (2.5 and 1.2 cm) with its relief, fading as a pixel spans it.
            let gk = 1.0 - smoothstep(0.3, 0.8, a.fw * 80.0);
            if (gk > 0.0) {
                let gp = qs * 80.0;
                let g0 = st_noise(gp);
                let gx = st_noise(gp + vec2<f32>(0.35, 0.0));
                let gy = st_noise(gp + vec2<f32>(0.0, 0.35));
                g = g + vec2<f32>(gx - g0, gy - g0) / 0.35 * 80.0 * 0.0012 * gk;
                albedo = albedo * mix(1.0, mix(0.78, 1.2, g0 * 0.6 + st_noise(qs * 40.0) * 0.4), gk);
            }
            // clods and a few stones of decomposed granite.
            let c1 = pr_lumps(qs * 14.0, 1.0, 14.0, 0.008, 0.35, 1.0 - smoothstep(0.2, 0.6, a.fw * 14.0));
            let c2 = pr_lumps(qs * 40.0 + vec2<f32>(0.5), 2.0, 40.0, 0.003, 0.45, 1.0 - smoothstep(0.25, 0.7, a.fw * 40.0));
            let st = pr_lumps(qs * 24.0 + vec2<f32>(0.25), 3.0, 24.0, 0.004, 0.1, 1.0 - smoothstep(0.25, 0.7, a.fw * 24.0));
            g = g + c1.xy + c2.xy * (1.0 - c1.w) + st.xy * (1.0 - c1.w);
            ao = ao * (1.0 - 0.2 * c1.z) * (1.0 - 0.12 * c2.z) * (1.0 - 0.2 * st.z);
            albedo = albedo * mix(1.0, 1.12, c1.w) * mix(1.0, 1.06, c2.w);
            albedo = mix(albedo, vec3<f32>(0.15, 0.142, 0.128) * mix(0.75, 1.15, st_noise(qs * 90.0)), st.w * (1.0 - c1.w));
            rough = mix(rough, 0.6, st.w * (1.0 - c1.w));
            // grit: grains of sand and perlite, light or dark.
            let sp = qs * 160.0;
            let gid = floor(sp);
            let sk = 1.0 - smoothstep(0.3, 0.8, a.fw * 160.0);
            if (sk > 0.0 && st_hash(gid + vec2<f32>(83.0, 3.0)) > 0.9) {
                let gc = gid + vec2<f32>(0.3) + 0.4 * vec2<f32>(st_hash(gid + vec2<f32>(89.0, 7.0)), st_hash(gid + vec2<f32>(7.0, 97.0)));
                let grain = clamp((0.28 - length(sp - gc)) / max(a.fw * 160.0, 1e-4) + 0.5, 0.0, 1.0) * sk;
                let light = st_hash(gid + vec2<f32>(101.0, 9.0)) > 0.35;
                albedo = mix(albedo, select(vec3<f32>(0.025, 0.023, 0.021), vec3<f32>(0.21, 0.2, 0.185), light), grain);
            }
        }
        // the root flare: a low mound and the roots breaking the surface near the trunk.
        if (rr < 0.65) {
            let e = 0.003;
            let h0 = pr_root_h(dt, a.seed, a.fw);
            let hx = pr_root_h(dt + vec2<f32>(e, 0.0), a.seed, a.fw).x;
            let hy = pr_root_h(dt + vec2<f32>(0.0, e), a.seed, a.fw).x;
            g = g + vec2<f32>(hx - h0.x, hy - h0.x) / e;
            // the bark, streaked along the root and dusted with the soil it breaks through.
            let bark = h0.y;
            let streak = st_noise(vec2<f32>(rr * 14.0, atan2(dt.y, dt.x) * 40.0) + vec2<f32>(a.seed)) * 0.6 + st_noise(vec2<f32>(rr * 60.0, atan2(dt.y, dt.x) * 90.0)) * 0.4;
            let dust = smoothstep(0.35, 0.7, st_noise(dt * 45.0 + vec2<f32>(a.seed * 2.0))) * 0.6;
            albedo = mix(albedo, mix(PR_BASIN_ROOT * mix(0.7, 1.3, streak), albedo, dust), bark);
            rough = mix(rough, 0.9, bark);
            tn = tn * (1.0 - bark * (1.0 - dust));
        }
        // moss where the soil stays damp against the cut face.
        let moss = smoothstep(0.62, 0.8, st_noise(qs * 7.0 + vec2<f32>(5.0))) * (1.0 - smoothstep(0.02, 0.16, a.ed)) * (0.4 + 0.6 * damp);
        albedo = mix(albedo, PR_BASIN_MOSS * mix(0.8, 1.2, st_noise(qs * 60.0)), moss);
        // a cigarette end now and then (one cell in three of 45 cm), gone where a pixel spans its width.
        let bp = qs / 0.45;
        let bid = floor(bp);
        let bk = 1.0 - smoothstep(0.002, 0.005, a.fw);
        if (bk > 0.0 && st_hash(bid + vec2<f32>(107.0, 11.0)) < 0.33) {
            let bc = (bid + vec2<f32>(0.25) + 0.5 * vec2<f32>(st_hash(bid + vec2<f32>(109.0, 1.0)), st_hash(bid + vec2<f32>(3.0, 113.0)))) * 0.45;
            let ang = st_hash(bid + vec2<f32>(127.0, 5.0)) * 6.2832;
            let d = qs - bc;
            let u = d.x * cos(ang) + d.y * sin(ang);
            let v = -d.x * sin(ang) + d.y * cos(ang);
            let len = mix(0.008, 0.013, st_hash(bid + vec2<f32>(131.0, 7.0)));
            let w = length(vec2<f32>(max(abs(u) - len, 0.0), v));
            let butt = clamp((0.0038 - w) / a.fw + 0.5, 0.0, 1.0) * bk;
            let paper = select(vec3<f32>(0.3, 0.19, 0.1), vec3<f32>(0.38, 0.36, 0.33), u > -len * 0.35);
            albedo = mix(albedo, paper, butt);
            rough = mix(rough, 0.7, butt);
            tn = tn * (1.0 - butt);
            g = g + vec2<f32>(-sin(ang), cos(ang)) * clamp(v / 0.0038, -1.0, 1.0) * 0.8 * butt;
        }
        // leaf litter, piled against the cut edge (the scan has its own fine litter: fewer).
        let lk = 1.0 - smoothstep(0.02, 0.06, a.fw);
        let l1 = pr_leaves(a.q, a.off, a.half, 0.1, 1.0, select(0.07, 0.015, scan), select(0.6, 0.35, scan), 0.15, a.fw);
        let l2 = pr_leaves(a.q, a.off * 1.3, a.half, 0.075, 2.0, select(0.05, 0.0, scan), select(0.6, 0.25, scan), 0.0, a.fw);
        var lf = l1;
        if (l2.cover > 0.0) {
            lf = l2;
        }
        let lc = lf.cover * lk;
        if (lc > 0.0) {
            albedo = mix(albedo, lf.tone * (1.0 - 0.35 * lf.curl) * (1.0 - 0.3 * lf.rib), lc);
            g = mix(g, lf.tilt, lc);
            tn = tn * (1.0 - lc);
            rough = mix(rough, 0.78, lc);
            ao = mix(ao, 1.0 - 0.3 * lf.curl, lc);
        }
        // the soil meets the walk's cut face a little low: its shade, and the trunk's foot.
        let edge = smoothstep(0.0, 0.035, a.ed);
        ao = ao * mix(0.45, 1.0, edge) * mix(0.6, 1.0, smoothstep(0.0, 0.12, rr - 0.08));
        albedo = albedo * mix(0.72, 1.0, smoothstep(0.0, 0.022, a.ed));
    }
    let t = pr_rot(inst.yaw, vec3<f32>(1.0, 0.0, 0.0));
    let b = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
    // the scan's relief (u across, image-up along -y), then the drawn relief's gradient.
    let n0 = (*s).n;
    let ns = normalize(t * tn.x - b * tn.y + n0 * sqrt(max(0.0, 1.0 - dot(tn, tn))));
    let n = normalize(ns - t * g.x - b * g.y);
    if (all(n == n)) {
        (*s).n = n;
    }
    (*s).albedo = albedo;
    (*s).rough = rough;
    (*s).ao = ao;
}

// Coarse shredded redwood bark chips (2x2 jittered cell scatter, footprint-filtered):
// returns (grad.x, grad.y, chip_tone_key, cover).
fn pr_bark_chips(p: vec2<f32>, cell_m: f32, salt: f32, fw: f32) -> vec4<f32> {
    let k = 1.0 - smoothstep(cell_m * 0.45, cell_m * 1.45, fw);
    if (k <= 0.005) {
        return vec4<f32>(0.0);
    }
    let gp = p / cell_m;
    let base = floor(gp);
    let off = select(vec2<f32>(-1.0), vec2<f32>(0.0), fract(gp) > vec2<f32>(0.5));
    let fwc = max(fw / cell_m, 1e-3);
    var best_h = 2.0;
    var out = vec4<f32>(0.0);
    for (var y = 0; y < 2; y = y + 1) {
        for (var x = 0; x < 2; x = x + 1) {
            let id = base + off + vec2<f32>(f32(x), f32(y));
            let h0 = st_hash(id + vec2<f32>(salt, 17.3));
            if (h0 > 0.88) {
                continue;
            }
            let h1 = st_hash(id + vec2<f32>(31.7, salt));
            let h2 = st_hash(id + vec2<f32>(salt, 53.1));
            let h3 = st_hash(id + vec2<f32>(71.9, salt));
            let ctr = id + vec2<f32>(0.16) + 0.68 * vec2<f32>(h1, h2);
            let ang = h3 * 6.2832;
            let ca = cos(ang);
            let sa = sin(ang);
            let d = gp - ctr;
            let u = d.x * ca + d.y * sa;
            let v = -d.x * sa + d.y * ca;
            let hl = mix(0.28, 0.54, h0 / 0.88);
            let hw = hl * mix(0.28, 0.50, fract(h1 * 7.3));
            let rag = (st_noise(vec2<f32>(u * 5.5, v * 12.0) + vec2<f32>(h1, h2) * 19.0) - 0.5) * 0.16 * hw;
            let du = abs(u) - hl;
            let dv = abs(v) - (hw + rag);
            let sd = max(du, dv);
            let cov = clamp((-sd) / fwc + 0.5, 0.0, 1.0);
            if (cov <= 0.0 || h0 >= best_h) {
                continue;
            }
            best_h = h0;
            let bevel = vec2<f32>(
                sign(u) * smoothstep(hl * 0.40, hl, abs(u)),
                sign(v) * smoothstep(hw * 0.30, hw, abs(v)),
            );
            let tilt = (vec2<f32>(fract(h2 * 13.7), fract(h3 * 9.1)) - 0.5) * 0.78;
            let g_loc = bevel * 0.96 + tilt;
            let grad = vec2<f32>(g_loc.x * ca - g_loc.y * sa, g_loc.x * sa + g_loc.y * ca);
            let fibre = 0.75 + 0.50 * st_noise(vec2<f32>(u * 3.5, v * 26.0) + vec2<f32>(h2, h3) * 23.0);
            let tone_key = clamp(fract(h1 * 11.3) * 0.74 + (fibre - 0.75) * 0.60, 0.0, 1.0);
            out = vec4<f32>(grad * cov * k, tone_key, cov * k);
        }
    }
    return out;
}

// World-space dry curled fallen leaves over unified mulch beds & tree basins (`--photo-tonemap`):
// evaluated in physical world metres (`wp = world.xz`) so long continuous beds and overlapping
// tree basins share pixel-identical leaf scatter with zero boundary seams or UV stretching.
fn pr_mulch_leaves(wp: vec2<f32>, cell_m: f32, salt: f32, fw: f32) -> PrLeaf {
    var o: PrLeaf;
    o.cover = 0.0;
    o.tone = vec3<f32>(0.0);
    o.tilt = vec2<f32>(0.0);
    o.curl = 0.0;
    o.rib = 0.0;
    let p = wp / cell_m;
    let i = floor(p);
    let fwc = max(fw / cell_m, 1e-4);
    var best = 2.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = i + vec2<f32>(f32(x), f32(y));
            let h = vec4<f32>(
                st_hash(id + vec2<f32>(salt, 3.3)),
                st_hash(id + vec2<f32>(7.7, salt)),
                st_hash(id + vec2<f32>(salt, 5.1)),
                st_hash(id + vec2<f32>(2.9, salt)),
            );
            let centre = id + vec2<f32>(0.2) + 0.6 * vec2<f32>(st_hash(id + vec2<f32>(salt, 11.0)), st_hash(id + vec2<f32>(13.0, salt)));
            let cwp = centre * cell_m;
            let dens = 0.42 + 0.20 * st_noise(cwp * 1.35 + vec2<f32>(5.1, 2.3));
            if (h.x >= dens) {
                continue;
            }
            let a = h.y * 6.2832;
            let ca = cos(a);
            let sa = sin(a);
            let r = p - centre;
            let u = r.x * ca + r.y * sa;
            let v = -r.x * sa + r.y * ca;
            let len = mix(0.30, 0.50, h.z);
            let t = u / len;
            if (abs(t) >= 1.0) {
                continue;
            }
            let blunt = st_hash(id + vec2<f32>(salt, 37.0));
            let half_w = len * mix(0.22, 0.58, h.w) * pow(max(1.0 - t * t, 0.0), mix(1.0, 0.55, blunt)) * (1.0 + 0.3 * t);
            var cover = clamp((half_w - abs(v)) / fwc + 0.5, 0.0, 1.0);
            if (st_hash(id + vec2<f32>(41.0, salt)) < 0.45) {
                cover = cover * smoothstep(0.38, 0.46, st_noise(r * 9.0 + vec2<f32>(h.z, h.w) * 19.0));
            }
            if (cover <= 0.0 || h.x >= best) {
                continue;
            }
            best = h.x;
            o.cover = cover;
            let k = st_hash(id + vec2<f32>(salt, 17.0));
            var tone = vec3<f32>(0.042, 0.037, 0.032);
            if (k > 0.40) {
                tone = vec3<f32>(0.080, 0.064, 0.050);
            }
            if (k > 0.76) {
                tone = vec3<f32>(0.125, 0.105, 0.082);
            }
            if (k > 0.95) {
                tone = vec3<f32>(0.140, 0.122, 0.070);
            }
            o.tone = mix(tone * mix(0.80, 1.15, st_hash(id + vec2<f32>(23.0, salt))), PR_BASIN_DRY, mix(0.15, 0.50, st_hash(id + vec2<f32>(salt, 19.0))));
            o.tilt = (vec2<f32>(st_hash(id + vec2<f32>(salt, 29.0)), st_hash(id + vec2<f32>(31.0, salt))) - 0.5) * 0.7;
            o.curl = smoothstep(0.55, 1.0, abs(v) / max(half_w, 1e-4));
            o.rib = (1.0 - smoothstep(0.0, max(0.035 * len, fwc), abs(v))) * (1.0 - smoothstep(0.7, 1.0, abs(t)));
        }
    }
    return o;
}

// Unified world-space redwood bark mulch, 4K CC0 `park_dirt` grit, clod micro-normals,
// curled dry fallen leaves, and outer 3.5 cm concrete-rim contact AO (`--photo-tonemap`).
// Shared identically by continuous `Form::Bed` planting strips and `PR_TREE_BASIN` so
// overlapping beds and basins merge with zero seams, box edges, or UV stretching.
fn pr_mulch_unified(s: ptr<function, Surface>, world: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, ed: f32, trunk_rr: f32) {
    let wp = world.xz;
    let dwx = dpx.xz;
    let dwy = dpy.xz;
    let wfw = max(length(abs(dwx) + abs(dwy)), 1e-5);
    var g = vec2<f32>(0.0);
    var tn = vec2<f32>(0.0);
    let m = st_noise(wp * 2.5 + vec2<f32>(4.2, 1.9)) * 0.6 + st_noise(wp * 6.8 + vec2<f32>(3.1, 7.3)) * 0.4;
    let damp = clamp(smoothstep(0.42, 0.78, m) * 0.48 + (1.0 - smoothstep(0.0, 0.035, ed)) * 0.22 + (1.0 - smoothstep(0.12, 0.42, trunk_rr)) * 0.20, 0.0, 1.0);
    var albedo = mix(vec3<f32>(0.135, 0.095, 0.064), vec3<f32>(0.068, 0.048, 0.033), damp);
    var rough = mix(0.95, 0.87, damp);
    var ao = 1.0;
    if (cc0_on(CC0_RUN_GROUND)) {
        let l = CC0_L_PARK_DIRT;
        let inv = cc0_linv(l);
        let tap = cc0_tap(wp * inv, dwx * inv, dwy * inv, l);
        let rel = tap.alb.rgb / max(cc0_lmean(l).rgb, vec3<f32>(1e-3));
        albedo = albedo * max(mix(vec3<f32>(dot(rel, CC0_LUMA)), rel, 0.50), vec3<f32>(0.0));
        rough = clamp(tap.rough / max(cc0_lmisc(l).x, 0.05) * mix(0.95, 0.86, damp), 0.84, 0.97);
        ao = clamp(tap.ao / max(cc0_lmisc(l).y, 0.05), 0.68, 1.0);
        tn = tap.n;
    }
    // Warm chocolate humus floor calibrated so shaded/overcast mulch crevices stay legible (never pitch black).
    let clod_n = st_noise(wp * 11.0 + vec2<f32>(2.3, 7.1)) * 0.56 + st_noise(wp * 30.0 + vec2<f32>(9.1, 4.7)) * 0.44;
    let humus = mix(vec3<f32>(0.078, 0.054, 0.036), vec3<f32>(0.044, 0.031, 0.021), damp);
    albedo = mix(albedo * vec3<f32>(0.90, 0.84, 0.77), humus * (0.76 + 0.52 * clod_n), 0.48);
    ao = ao * mix(0.84, 1.04, clod_n);
    // Clod micro-relief on top of scanned dirt so overcast/sun light catches uneven soil grit.
    let cl1 = pr_lumps(wp * 16.0 + vec2<f32>(1.7, 3.3), 5.0, 16.0, 0.009, 0.50, 1.0 - smoothstep(0.25, 0.85, wfw * 16.0));
    g = g + cl1.xy * 1.05;
    ao = ao * (1.0 - 0.16 * cl1.z);
    // Two overlapping layers of coarse shredded redwood/cedar bark chunks (~5-10 cm & ~3-6 cm)
    // in world metres so even 5.5 m continuous beds render crisp, non-stretched bark mulch.
    let ch1 = pr_bark_chips(wp, 0.115, 11.0, wfw);
    let ch2 = pr_bark_chips(wp + vec2<f32>(0.37, 0.71), 0.064, 23.0, wfw);
    let chip_c = max(ch1.w, ch2.w);
    let use2 = ch2.w > ch1.w * 0.82;
    let tk = select(ch1.z, ch2.z, use2);
    let cg = select(ch1.xy, ch2.xy, use2);
    // Warm sunlit-and-overcast-legible redwood bark mulch palette (rich mahogany -> russet redwood -> warm tan cedar).
    let bark_dark = vec3<f32>(0.088, 0.056, 0.036);
    let bark_red = vec3<f32>(0.228, 0.142, 0.086);
    let bark_tan = vec3<f32>(0.345, 0.242, 0.154);
    let bark_pale = vec3<f32>(0.435, 0.332, 0.232);
    let bark_mid = mix(mix(bark_dark, bark_red, smoothstep(0.10, 0.48, tk)), bark_tan, smoothstep(0.46, 0.82, tk));
    let bark_col = mix(bark_mid, bark_pale, smoothstep(0.82, 0.99, tk));
    let chip_mean = mix(vec3<f32>(0.155, 0.100, 0.064), vec3<f32>(0.245, 0.168, 0.106), clod_n);
    let far_k = smoothstep(0.045, 0.13, wfw);
    let chip_w = chip_c * 0.92;
    albedo = mix(albedo, chip_mean, far_k * 0.82);
    albedo = mix(albedo, bark_col, chip_w);
    g = mix(g, cg * 1.24, chip_w * 0.88);
    tn = tn * (1.0 - chip_w * 0.55);
    // Fade chip-gap AO out as chips filter into `chip_mean` at distance so far basins stay warm russet (never black).
    ao = ao * mix(1.0, mix(0.74, 1.04, smoothstep(0.10, 0.82, chip_c)), 1.0 - far_k);
    rough = clamp(mix(rough, mix(0.95, 0.86, tk), chip_w), 0.84, 0.97);
    // World-space dry curled fallen leaves (4-7 cm) readable cleanly from 1 m to 12 m.
    let lk = 1.0 - smoothstep(0.038, 0.145, wfw);
    if (lk > 0.01) {
        let lf = pr_mulch_leaves(wp + vec2<f32>(4.3, 9.1), 0.125, 3.7, wfw);
        let lc = lf.cover * lk;
        if (lc > 0.01) {
            let lf_luma = dot(lf.tone, vec3<f32>(0.2126, 0.7152, 0.0722));
            let bright_leaf = mix(vec3<f32>(0.265, 0.178, 0.102), vec3<f32>(0.495, 0.372, 0.224), clamp((lf_luma - 0.04) / 0.085, 0.0, 1.0));
            let dry_leaf = bright_leaf * (1.0 - 0.24 * lf.curl) * (1.0 - 0.20 * lf.rib);
            albedo = mix(albedo, dry_leaf, lc);
            g = mix(g, lf.tilt * 1.28, lc);
            tn = tn * (1.0 - lc);
            rough = mix(rough, 0.82, lc);
            ao = mix(ao, 0.84 + 0.18 * (1.0 - lf.curl), lc);
        }
    }
    // Outer concrete-perimeter contact AO strictly within 3.5 cm of the outer bed/basin lip
    // (zero artificial interior seams), plus gentle contact shading at a tree trunk's collar.
    let rim_ao = smoothstep(0.0, 0.035, ed);
    let rim_dk = smoothstep(0.0, 0.022, ed);
    let trunk_ao = mix(0.78, 1.0, smoothstep(0.0, 0.14, trunk_rr - 0.08));
    ao = ao * mix(0.70, 1.0, rim_ao) * trunk_ao;
    albedo = albedo * mix(0.86, 1.0, rim_dk);
    // Apply world-space tangent normal relief orthonormal to the surface normal.
    let n0 = (*s).n;
    let t_raw = vec3<f32>(1.0, 0.0, 0.0) - n0 * n0.x;
    let t = select(vec3<f32>(1.0, 0.0, 0.0), normalize(t_raw), dot(t_raw, t_raw) > 1e-6);
    let b = cross(t, n0);
    let ns = normalize(t * tn.x - b * tn.y + n0 * sqrt(max(0.0, 1.0 - dot(tn, tn))));
    let n = normalize(ns - t * g.x - b * g.y);
    if (all(n == n)) {
        (*s).n = n;
    }
    (*s).albedo = albedo;
    (*s).rough = clamp(rough, 0.80, 0.97);
    (*s).ao = clamp(ao, 0.56, 1.0);
}

// Sidewalk planting beds (`Form::Bed`, species 16): unified world-space redwood bark mulch
// (`pr_mulch_unified`) matching `pr_basin` pixel-for-pixel, plus stray rim leaves/crumbs (`a.ed < 0.0`).
fn pr_bed_mulch(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, world: vec3<f32>, dlx: vec3<f32>, dly: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let a = pr_basin_at(inst, local, dlx, dly);
    if (a.ed < 0.0) {
        // Stray 3D curled fallen leaves & bark crumbs resting on the warm sidewalk concrete
        // (`generator.rs` `fn bed` perimeter scatter): crisp world-scale dry leaf/bark tone
        // and soft contact AO grounding each piece against the concrete slab.
        let grain = st_noise(world.xz * 48.0 + vec2<f32>(3.1, 7.7));
        let luma = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let t_col = clamp((luma - 0.04) / 0.26, 0.0, 1.0);
        let leaf_c = mix(vec3<f32>(0.145, 0.092, 0.054), vec3<f32>(0.420, 0.312, 0.188), t_col);
        let contact_ao = mix(0.72, 0.90, smoothstep(0.0, 0.075, -a.ed));
        (*s).albedo = leaf_c * (0.86 + 0.28 * grain);
        (*s).rough = 0.84;
        (*s).ao = clamp((*s).ao * contact_ao, 0.58, 1.0);
        return;
    }
    pr_mulch_unified(s, world, dpx, dpy, a.ed, 10.0);
}

// sf:FOLIAGE+
// ---- foliage light (`--foliage-light`; this block is in the shader only with it) ----
// A leaf is a thin two-sided scatterer: of the light on the face the eye sees it
// reflects R (look_light, with its normal turned to the eye), and of the light on
// its far face it passes T through to the eye, nearly diffusely. T is R's own
// pigment taken deeper: the ratio of transmittance to reflectance of mesophytic
// leaves (LOPEX / PROSPECT spectra, about 0.3 at 450 nm, 0.85 at 550 nm, 0.55 at
// 650 nm), so the light through a leaf is a more saturated yellow-green than the
// light off it. The far face takes the sun (shadowed like the key light and
// thinned by the clouds; a little of it in a forward lobe, Henyey-Greenstein
// g 0.5, the direct light through thin blades and edges) and the sky and the
// ground's light on the side the eye does not see (the ambient volume's sky
// visibility when it is on, the screen-space occlusion of the crown's depth).
// sf:end
// sf:FOLIAGE&!LEAF_SHADE+
const PR_LEAF_T_OVER_R: vec3<f32> = vec3<f32>(0.55, 0.85, 0.3);
// sf:end
// sf:FOLIAGE&LEAF_SHADE+
// (`--leaf-shade`) the ratio over each display primary's band, not at one
// wavelength: LOPEX93's fresh broadleaf leaves pass about 0.08 of 600 nm
// against 0.09 reflected (the red primary's band, 580-640 nm, mostly short of
// chlorophyll a's 665-680 nm trough), 0.12-0.13 of 550 nm against 0.13, and
// 0.01-0.02 of 450 nm against 0.05. At 650 nm alone (0.55) the light through a
// leaf read lime under a warm lamp; over the band it is the yellow-olive of a
// backlit leaf.
const PR_LEAF_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35);
// sf:end
// sf:FOLIAGE+
const PR_LEAF_FWD_G: f32 = 0.5;
const PR_LEAF_FWD_SHARE: f32 = 0.3;
// a wet leaf's roughness at the pixel's scale (drops beaded on the waxy cuticle:
// glossier than the dry leaf's 0.7, never the mirror of a continuous film, which
// read as a sky-blue sheen over a whole crown at night).
const PR_LEAF_WET_ROUGH: f32 = 0.5;

// The admitted blade IDs are independent of the card flags that
// control wind, alpha coverage and velocity. Wood shares the same tag.
fn pr_grove_blade(row: u32, model: u32, tag: u32) -> bool {
    return PR_NANITE_FOLIAGE && row != PR_NONE && any(vec2u(row) == PR_GROVE_ROWS)
        && model == PR_TREE && tag == PR_TAG_FOLIAGE;
}

fn pr_grove_transmission(albedo: vec3f) -> vec3f {
    // A measured ratio applies only to the light the pigment can still
    // transmit. Keep R + T <= 1 in every band, including bright atlas texels.
    let r = saturate(albedo);
    return min(r * PR_LEAF_T_OVER_R, vec3f(1.) - r);
}

// A single folded blade has a diffuse transmission lobe. Its projected
// area goes continuously to zero at grazing. Account for the cuticle on
// entry and exit with the same dielectric response as the reflecting side.
fn pr_grove_sun(t: vec3f, rough: f32, nv: f32, nl: f32) -> vec3f {
    let mu = saturate(nl);
    return t * lk_diffuse_transmission(vec3f(0.04), rough, nv, mu) * (mu / LK_PI);
}

// The probe channels follow look_light. Channel 15 contains bounce and
// emission only. Transmitted sunlight, skylight and lamps are independent.
fn pr_grove_light(channel: i32, sun: vec3f, sky: vec3f, lamps: vec3f, fog: f32) -> vec3f {
    switch channel {
        case 0, 10: { return (sun + sky + lamps) * (1. - fog); }
        case 11: { return sun; }
        case 13: { return sky; }
        case 20: { return vec3f(lk_luma(sun), lk_luma(sky), 0.); }
        case 22: { return vec3f(0., lk_luma(lamps), 0.); }
        default: { return vec3f(0.); }
    }
}

// Light through a leaf toward the eye (radiance, before the fog): n faces
// the eye and sh is the key light's shadow on the far face.
fn pr_foliage(albedo: vec3<f32>, n: vec3<f32>, v: vec3<f32>, world: vec3<f32>, sh: f32) -> vec3<f32> {
    let t = albedo * PR_LEAF_T_OVER_R;
    let b = -n;
    let l = look.key_dir.xyz;
    var e = vec3<f32>(0.0);
    let bl = max(dot(b, l), 0.0);
    let wrap_bl = max((dot(b, l) + 0.30) / 1.30, 0.0);
    if (wrap_bl > 0.0 && sh > 0.0) {
        let g = PR_LEAF_FWD_G;
        let cs = dot(-v, l);
        let hg = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5));
        let phase = (1.0 - PR_LEAF_FWD_SHARE) / LK_PI + PR_LEAF_FWD_SHARE * hg;
        // Normal-distorted backlit subsurface scattering (`dot(V, -L + N * distort)`).
        let back_h = normalize(-l + n * 0.46);
        let back_sss = pow(clamp(dot(v, back_h), 0.0, 1.0), 3.2);
        let sss_gain = bl * phase * LK_PI + wrap_bl * back_sss * 0.72;
        e = look.key.xyz * sss_gain * sh * sky_cloud_transmittance(world);
    }
    let ambient = pr_leaf_irradiance(b, world, look.ambient.w * look.env_class.x);
    return t * (e + ambient) / LK_PI;
}

fn pr_leaf_irradiance(b: vec3f, world: vec3f, env_i: f32) -> vec3f {
    var irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(b) * env_i;
    if (amb_on()) {
        irr = amb_irradiance(amb_sample(world, b), b, lk_sh(b) * env_i);
    }
    var ao = 1.0;
    if (frame.copy_step.z < 0.5) {
        ao = ao_multi_bounce(ao_fetch(world).a);
    }
// sf:end
// sf:FOLIAGE&CROWN+
    ao = ao * pr_crown_sky; // (`--crown-light`) the sky through the leaves above
// sf:end
// sf:FOLIAGE+
    // rl= return pr_room_irr(irr, b.y) * ao;
    return irr * ao;
}

// sf:end
// sf:CROWN+
// ---- (`--crown-light`) a street tree's leaves in their crown ----
// A leaf card takes a measured mature leaf's chroma (hlod_trees.wgsl
// `FT_LEAF_CHROMA`, as the far crowns do, so the two levels agree; the
// cooked tints ran to a saturation of 0.7 on screen where a leaf's is about
// 0.35-0.45), its luminance kept; and the sky light reaching it falls with the
// leaf area above it (Monsi and Saeki's vertical Beer-Lambert profile, k 0.5
// over a crown's leaf area index of 2: e^-(1 - f), f its height in the crown
// from the wind weight), so a crown in shade is lit from its top, not
// evenly through. The sun's shade inside the crown is the cascades' (the
// leaves cast) and the cooked crown tone's. (The leaf chroma, `PR_LEAF_CHROMA`, is in
// props_leaf_legacy.wgsl.)
const PR_CROWN_KL: f32 = 1.0; // k 0.5 x leaf area index 2
var<private> pr_crown_sky: f32 = 1.0;
// sf:end
// sf:LEAF_SHADE+
// ---- (`--leaf-shade`) the street's lights through a crown's leaves ----
// A street lamp with its own shadow map (`--light-shadows`) is already cut
// off by the fronds and leaves between it and a leaf (the props cast into it);
// every other light (a shop window's, a lamp's ground bounce, a headlamp) lit
// every leaf of a crown as if it stood alone, so a palm over a lit shop front
// glowed through to its top, the fronds facing away from the light as bright
// as those facing it. Such a light now reaches a leaf through the crown's leaf
// area on its path (sky_light.wgsl `sky_leaf_t`). A Canary Island date palm's
// crown: some 40 live fronds of about 3 m2 of leaflets over 5 m each, all from
// the heart, a leaf area per volume of about 2.9 / r^2 m2/m3 over the upper
// two thirds of a sphere (G 0.5 for leaflets facing every way: sigma 1.43 / r^2
// per metre, C 1.43 model m), out to 5.2 model m from a point 0.5 m under the
// heart (the drooping fronds' centroid), plus the rachises' and old leaf
// bases' little uniform part. A street tree's: an open-grown broadleaf crown,
// leaf area density about 0.8 m2/m3 (sigma 0.4 per metre), a sphere of 0.38
// of the tree's height round 0.64 of it.
const PR_LS_PALM: u32 = 7u; // eo_props::Model::Palm
const PR_LS_TREE: u32 = 6u; // eo_props::Model::Tree
const PR_LS_PALM_HEART: f32 = 6.9; // model m: PR_PALM_CROWN_Y less the fronds' droop
const PR_LS_PALM_R: f32 = 5.2; // model m
const PR_LS_PALM_K: vec2<f32> = vec2<f32>(0.03, 1.43); // per m, model m
const PR_LS_TREE_SIGMA: f32 = 0.4; // per m
// sf:end
// sf:FOLIAGE&WET_FOLIAGE+
// ---- (`--wet-foliage`) rain on leaves and bark ----
// A leaf's waxy cuticle does not soak: the rain stands on it as drops and,
// where they join, a film, over about half to most of a leaflet in steady
// rain (each its own share). Where it stands, the water's surface is the
// specular one, curved over the drops (GGX alpha about 0.05: the street lamps
// glint in it), and the leaf under it scatters a little less at its surface
// (Lekner and Dorf 1988 for a non-porous surface: some 15 % darker). A dead
// frond's straw and a trunk's bark and fibre are porous: they soak, about
// half as bright (Lekner and Dorf: the water's index fills the pores), their
// raised parts glossy with a film (roughness 0.3), darker still where the
// rain runs down the trunk. This replaces the leaf's earlier single wet tone
// (its 0.85 and 0.5), and gives the leaves both faces' water whichever way
// they face (the city's wetting takes a face seen from below as a soffit the
// rain does not reach).
const PR_WET_PALM: u32 = 7u; // eo_props::Model::Palm (its trunk: the atlas's u < 0.5)
const PR_WET_TREE: u32 = 6u; // eo_props::Model::Tree (its bark: the material without PR_LEAF)
const PR_WET_FILM_ROUGH: f32 = 0.22;
const PR_WET_LEAF_DARK: f32 = 0.15;
const PR_WET_SOAK_DARK: f32 = 0.5;
const PR_WET_BARK_ROUGH: f32 = 0.3;

// a leaf in the rain: `w` the wetness, `cell` 0..1 this leaf's own, `porous` 0
// (live, waxy) .. 1 (dead straw), `fw` the pixel's footprint (m).
fn pr_wet_leaf(s: ptr<function, Surface>, w: f32, cell: f32, porous: f32, fw: f32) {
    let cover = w * (0.45 + 0.55 * cell);
    (*s).albedo = (*s).albedo * (1.0 - cover * mix(PR_WET_LEAF_DARK, PR_WET_SOAK_DARK, porous));
    var r = mix((*s).rough, min((*s).rough, mix(PR_WET_FILM_ROUGH, PR_WET_BARK_ROUGH, porous)), cover);
    // where a pixel spans several leaves, wet and turned their own ways, the
    // spread of their normals widens the lobe (Toksvig, as the palm's leaflets)
    let a2 = r * r;
    r = sqrt(min(sqrt(a2 * a2 + 2.0 * 0.07 * smoothstep(0.03, 0.15, fw)), 1.0));
    (*s).rough = r;
}

// bark or fibre in the rain: soaked, the film on its raised parts, darker in the runs (`run` 0..1).
fn pr_wet_bark(s: ptr<function, Surface>, w: f32, run: f32) {
    let soak = w * mix(0.7, 1.0, run);
    (*s).albedo = (*s).albedo * (1.0 - PR_WET_SOAK_DARK * soak);
    (*s).rough = mix((*s).rough, min((*s).rough, PR_WET_BARK_ROUGH), soak);
}
// sf:end
// sf:FOLIAGE|PALM+
// the least n.v a leaf's shading normal keeps (it is seen, so it faces the eye)
const PR_LEAF_NV_MIN: f32 = 0.28;
// sf:end
// sf:PALM+
// ---- palm detail (`--palm-detail`; this block is in the shader only with it) ----
// The palm GLBs (public/assets/street-props/palm-v2.glb and palmFar-v2.glb, 10 m
// tall in their own metres, scaled by the tree's height over 10) carry one material
// on a shared atlas: the trunk's bark at u < 0.5 (u once round the trunk, v up it,
// 0.148 of v a metre), the crown shaft's fibre at u < 0.75 and v < 0.5, the
// rachises at v < 0.5 and the leaflets at v >= 0.5, each in four bands of age
// (dead, yellowing, mature, young); every leaflet is a few triangles at one v.
//
// Trunk: a Canary Island date palm's trunk is the stubs of its old leaf bases,
// cut back, in a diamond lattice on crossing spirals (about 10 round a trunk
// 0.85 m across, a base about 26 cm wide and 17 cm tall, each its own size), each a raised boss with
// the cut face looking up and out, and dark fibre packed in the grooves; the
// lower trunk weathered to a grey-brown, the fresh cuts under the crown orange
// brown, the rows wavering round the trunk. Drawn as a height field on the trunk's own (u, height): its slope bends
// the normal (the surface gradient of Mikkelsen 2010, from the screen
// derivatives of u and the height), its grooves take the sky's occlusion, and
// where a pixel spans a base it fades to the lattice's mean tone.
//
// Crown: the leaflets' tones are the atlas bands' gradients carried onto
// measured leaf reflectances (a mature leaflet's adaxial face about 0.06 / 0.10 /
// 0.05 linear sRGB, luminance ~0.09: the atlas's young band was twice that, the
// rachis three times), varied per leaflet (its v) and per frond (its bearing round the
// crown), and per palm (some yellowing: potassium deficiency is common in the
// city's date palms). The crown is a porous volume: the sky light reaching a
// frond falls with the leaf area between it and the open sky (Beer-Lambert,
// k 0.5: deep at the heart of the crown and under the upper fronds, open at the
// tips), and the leaflets, inserted in several planes along the rachis, face
// every way, so their shading normal leans toward the crown's own outward normal
// (top fronds lit from above, the underside dark) and each leaflet turns a little
// its own way.
const PR_PALM_CROWN_Y: f32 = 7.4; // the crown's heart (model m above the base)
const PR_PALM_TRUNK_R: f32 = 0.42; // the trunk's radius (model m)
const PR_PALM_AROUND: f32 = 10.0; // leaf bases round the trunk (whole: the lattice closes on itself)
const PR_PALM_BASE_H: f32 = 0.17; // a leaf base's height up the trunk (model m)
const PR_PALM_RELIEF: f32 = 0.03; // a base's rise out of its grooves (model m)
const PR_PALM_V_PER_M: f32 = 0.148; // the atlas's v per model metre up the trunk
const PR_PALM_LEAF_K: f32 = 0.5; // Beer-Lambert extinction of the sky light per unit leaf area
const PR_PALM_LEAN: f32 = 0.3; // how far a leaflet's shading normal leans to the crown's
// the variance of the leaflets' normals about their mean (the 0.22 jitter on three
// axes and the 30 % lean toward the crown's outward normal, ~0.07 a component)
const PR_PALM_NORMAL_VAR: f32 = 0.07;

// sf:end
// sf:PALM&PALM_VARIETY+
// ---- palm variety (`--palm-variety`, with `--palm-detail`; in the shader only with both) ----
// The city's Canary Island date palms are not clones: the crowns differ in their
// green (a deficient palm yellower, a vigorous one bluer and darker), the
// unpruned ones keep a skirt of dead fronds hanging under the live crown (grey-
// brown, drier with each year), about a third carry the orange date clusters
// on their stalks among the lower leaf bases, the bark weathers to its own tone,
// and many have the lower trunk skinned smooth by the city's pruning crews (the
// old leaf bases cut off flush, a pale fibrous column). Each palm draws its own
// from hashes of where it stands.
struct PrPalmVariety {
    hue: vec3<f32>,
    skirt: f32, // 0 pruned .. 1 a full skirt
    skirt_y: f32, // how far under the crown's heart the skirt starts (model m)
    fruit: f32, // 0 or 1: dates
    bark: vec3<f32>,
    skin: f32, // 0 or 1: the lower trunk skinned
    skin_h: f32, // up to here (model m)
    around: f32, // leaf bases round the trunk (9 to 13, whole)
    base_h: f32, // a leaf base's height over PR_PALM_BASE_H
};

fn pr_palm_variety(inst: PrInstance) -> PrPalmVariety {
    let h1 = st_hash(inst.pos.xz * 0.71 + vec2<f32>(9.1, 2.3));
    let h2 = st_hash(inst.pos.xz * 1.13 + vec2<f32>(4.4, 8.8));
    let h3 = st_hash(inst.pos.xz * 0.29 + vec2<f32>(1.7, 6.2));
    let h4 = st_hash(inst.pos.xz * 0.53 + vec2<f32>(7.3, 3.9));
    var o: PrPalmVariety;
    // the crown's green: yellower and paler to bluer and darker (about +-8 % in r and b)
    o.hue = mix(vec3<f32>(1.14, 1.04, 0.8), vec3<f32>(0.88, 0.96, 1.14), h1) * (0.82 + 0.36 * h2);
    o.skirt = select(0.0, mix(0.7, 1.0, h2), h3 < 0.5);
    o.skirt_y = mix(1.4, 0.4, h2);
    o.fruit = select(0.0, 1.0, h4 < 0.35);
    o.bark = mix(vec3<f32>(0.88, 0.93, 1.04), vec3<f32>(1.1, 0.99, 0.88), h3) * (0.85 + 0.3 * h4);
    o.skin = select(0.0, 1.0, h1 > 0.8);
    o.skin_h = mix(0.7, 1.6, h4);
    // (r2i2) the lattice's own count and pitch: the spirals a palm grew (8 to 13
    // contact parastichies on Canary Island date palms), the bases' heights with its vigour
    o.around = 9.0 + floor(fract(h2 * 7.13 + h4 * 3.7) * 4.999);
    o.base_h = mix(0.82, 1.3, fract(h1 * 5.31 + h3 * 2.9));
    return o;
}
// sf:end
// sf:PALM+
// the lattice's height (0 groove .. 1 boss top) at (a round, b up) in bases: each
// base its own (`j`, three hashes 0..1): its size, how far its cut was rounded
// (a sharp diamond to a worn oval), how high it stands out of the fibre, and a
// chipped corner on some; its row wavering round the trunk.
fn pr_palm_h(a: f32, b: f32, j: vec3<f32>) -> f32 {
    let p = vec2<f32>(a + b, a - b);
    let f = fract(p) - vec2<f32>(0.5);
    let diamond = 2.0 * max(abs(f.x), abs(f.y));
    let oval = 2.0 * length(f); // >= the diamond's: a rounder base, never past its cell
    let e = mix(diamond, oval, 0.75 * j.y) * (0.86 + 0.28 * j.x);
    let up = f.x - f.y; // -1 the base's foot .. 1 its top (b within the cell)
    let chip = 1.0 - 0.6 * step(0.7, j.z) * smoothstep(0.1, 0.45, f.x * select(1.0, -1.0, j.z > 0.85));
    return (1.0 - smoothstep(0.66, 1.0, e)) * (0.7 + 0.3 * up) * (0.65 + 0.5 * j.z) * chip;
}

// The palm's surface; returns how much of it is thin leaf (for `--foliage-light`).
fn pr_palm(s: ptr<function, Surface>, inst: PrInstance, local: vec3<f32>, uv: vec2<f32>, ng: vec3<f32>, view: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, duvx: vec2<f32>, duvy: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) -> f32 {
    let seed = st_hash(inst.pos.xz * 0.37 + vec2<f32>(3.1, 7.7)); // this palm
    let rel = local - vec3<f32>(0.0, PR_PALM_CROWN_Y, 0.0);
    let rh = length(rel.xz);
    let fw = max(length(dpx), length(dpy)); // the pixel's footprint (world m)
    let sc = max(inst.scale.y, 1e-3);
    if (uv.x < 0.5) {
// sf:end
// sf:PALM&PALM_VARIETY+
        // (`--palm-variety`) this palm's lattice: its count round the trunk and its
        // bases' height (these function-scope lets stand in for the module's
        // constants of the same names in the lines below), and the weathering
        // that breaks it up: patches where the bases are worn down to the fibre
        // (their relief nearly gone), on the lower and middle trunk.
        let pvt = pr_palm_variety(inst);
        let relief0 = PR_PALM_RELIEF;
        let wear = smoothstep(0.52, 0.74, st_noise(vec2<f32>(uv.x * 6.0 + seed * 5.0, local.y * 0.55 + seed * 3.0))) * (1.0 - smoothstep(3.5, 5.5, local.y));
        let PR_PALM_AROUND = pvt.around;
        let PR_PALM_BASE_H = 0.17 * pvt.base_h;
        let PR_PALM_RELIEF = relief0 * (1.0 - 0.8 * wear);
// sf:end
// sf:PALM+
        // the trunk: the leaf-base lattice in bases round (a) and up (b).
        let b = local.y / PR_PALM_BASE_H;
        let a = uv.x * 2.0 * PR_PALM_AROUND + 0.6 * (st_noise(vec2<f32>(b * 0.45, seed * 9.0)) - 0.5) + 0.25 * (st_noise(vec2<f32>(b * 1.7, seed * 5.0)) - 0.5); // the spirals waver (in b only: the seam still closes)
        // its cell, for the base's own tone and size (round the trunk modulo the count, so the seam closes)
        let c1 = floor(a + b);
        let c2 = floor(a - b);
        let ca = (c1 + c2) * 0.5;
        let cb = (c1 - c2) * 0.5;
        let cid = vec2<f32>(ca - PR_PALM_AROUND * floor(ca / PR_PALM_AROUND), cb);
        let cell = st_hash(cid + vec2<f32>(seed * 17.0, 1.7));
        let cj = vec3<f32>(cell, st_hash(cid + vec2<f32>(5.3, seed * 11.0)), st_hash(cid + vec2<f32>(seed * 7.0, 9.9)));
        let h = pr_palm_h(a, b, cj);
        let eps = 0.03;
        let ha = (pr_palm_h(a + eps, b, cj) - h) / eps;
        let hb = (pr_palm_h(a, b + eps, cj) - h) / eps;
        let k = 1.0 - smoothstep(0.02 * sc, 0.07 * sc, fw); // the lattice resolved
        // the surface gradient of the height (world m): H_u grad u + H_y grad y.
        let r1 = cross(dpy, ng);
        let r2 = cross(ng, dpx);
        let det = dot(dpx, r1);
        if (abs(det) > 1e-12 && k > 0.0) {
            let gu = (r1 * duvx.x + r2 * duvy.x) / det;
            let gy = (r1 * dlx.y + r2 * dly.y) / det;
            let amp = PR_PALM_RELIEF * sc;
            let grad = amp * (ha * 2.0 * PR_PALM_AROUND * gu + hb / PR_PALM_BASE_H * gy);
            let nb = normalize((*s).n - grad * k);
            if (all(nb == nb)) {
                (*s).n = nb;
            }
        }
        // tones: weathered grey-brown below, fresh orange-brown cuts under the crown,
        // dark fibre in the grooves, each base its own; soil splash at the foot.
        let top = smoothstep(4.6, 6.4, local.y);
        var bark = mix(vec3<f32>(0.185, 0.165, 0.140), vec3<f32>(0.230, 0.150, 0.085), top);
        bark = bark * (0.86 + 0.28 * cell) * mix(vec3<f32>(1.0), vec3<f32>(0.92, 0.97, 1.06), step(0.82, cell) * (1.0 - top)); // a greyer, lichened base now and then
        let fibre = vec3<f32>(0.085, 0.068, 0.050);
        let groove = 1.0 - smoothstep(0.0, 0.25, h);
        let streak = 0.9 + 0.2 * st_noise(vec2<f32>(a * 9.0, local.y * 1.3));
        let near_tone = mix(bark * streak, fibre, groove);
        let mean_tone = mix(bark, fibre, 0.15);
        var alb = mix(mean_tone, near_tone, k);
        alb = alb * mix(0.7, 1.0, smoothstep(0.0, 0.7, local.y)); // splash and grime at the foot
// sf:end
// sf:PALM&PALM_VARIETY+
        // (`--palm-variety`) this palm's bark, and on some the lower trunk skinned smooth
        let pv = pr_palm_variety(inst);
        alb = alb * pv.bark;
        // the worn patches' fibre, weathered grey; rain's dark streaks run down from
        // under the crown; grey-green crustose lichen on the trunk's damper side
        alb = mix(alb, vec3<f32>(0.20, 0.188, 0.165) * (0.9 + 0.2 * st_noise(vec2<f32>(uv.x * 30.0, local.y * 4.0))), 0.65 * wear * k);
        let drip = smoothstep(0.6, 0.85, st_noise(vec2<f32>(uv.x * 36.0 + seed * 11.0, local.y * 0.22))) * smoothstep(0.8, 2.5, local.y);
        alb = alb * (1.0 - 0.3 * drip * k);
        let side = 0.5 + 0.5 * cos((uv.x * 2.0 + seed) * 6.2831853);
        let lichen = smoothstep(0.66, 0.82, st_noise(vec2<f32>(uv.x * 24.0 + 3.0, local.y * 2.2 + seed * 9.0))) * side * (1.0 - smoothstep(4.0, 6.0, local.y));
        alb = mix(alb, vec3<f32>(0.235, 0.245, 0.200), 0.7 * lichen * k);
        let skin = pv.skin * (1.0 - smoothstep(pv.skin_h - 0.25, pv.skin_h + 0.25, local.y + 0.3 * (st_noise(vec2<f32>(uv.x * 20.0, seed * 3.0)) - 0.5)));
        if (skin > 0.0) {
            // the cut leaf bases' scars: shallow rings a base's height apart, fibre between
            let ring = 0.9 + 0.1 * st_noise(vec2<f32>(local.y * 9.0, uv.x * 3.0 + seed * 7.0));
            let scar = sin(local.y / PR_PALM_BASE_H * 6.2831853 + 2.0 * st_noise(vec2<f32>(uv.x * 10.0, seed)));
            alb = mix(alb, vec3<f32>(0.205, 0.182, 0.152) * ring * (0.92 + 0.08 * scar) * mix(0.75, 1.0, smoothstep(0.0, 0.6, local.y)), skin);
            let nsk = normalize(ng + vec3<f32>(0.0, 0.22 * scar * k, 0.0));
            (*s).n = normalize(mix((*s).n, nsk, skin * 0.85));
        }
// sf:end
// sf:PALM+
        (*s).albedo = alb;
        (*s).rough = 0.92;
        (*s).metal = 0.0;
        // the grooves' occlusion, and the crown's shade over the top of the trunk
        let cav = mix(0.85, mix(1.0, 0.55, groove), k);
        (*s).ao = (*s).ao * cav * exp(-PR_PALM_LEAF_K * 1.0 * smoothstep(4.8, 6.9, local.y));
        return 0.0;
    }
    // the crown: the band (age) and part.
    let fibre_part = uv.x < 0.75 && uv.y < 0.5;
    let leaflet = uv.y >= 0.5;
    let band = i32(clamp(floor(fract(uv.y * 2.0) * 4.0), 0.0, 3.0)); // 0 dead, 1 yellowing, 2 mature, 3 young
    // the sky light through the crown: leaf area over the point
    let lai = 1.3 * (1.0 - smoothstep(0.3, 3.8, rh)) + 0.5 * smoothstep(0.5, -1.8, rel.y) * (1.0 - smoothstep(2.4, 4.2, rh));
    (*s).ao = (*s).ao * exp(-PR_PALM_LEAF_K * lai);
    if (fibre_part) {
        (*s).albedo = (*s).albedo * 0.8;
        (*s).rough = 0.9;
        if (SF_PHOTOREAL) {
            let wet_f = select(0.0, smoothstep(0.08, 0.45, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
            let day_f = smoothstep(0.04, 0.22, look.sun.y) * (1.0 - wet_f);
            (*s).albedo = (*s).albedo * mix(vec3<f32>(1.0), vec3<f32>(1.18, 1.16, 0.86), day_f) * mix(1.0, 0.62, wet_f);
            (*s).ao = mix((*s).ao, max((*s).ao, 0.62), 0.48 * day_f);
        }
        return 0.0;
    }
    let lum = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    // each frond (its bearing round the crown) and each leaflet (its v) its own
    let bearing = atan2(rel.z, rel.x) * 4.8 + seed * 31.0;
    let frond = st_noise(vec2<f32>(bearing, seed * 13.0));
    let lv = sin(uv.y * 31415.0);
    let lw = sin(uv.y * 21377.0 + 1.3);
    var target_c: vec3<f32>;
    var band_lum: f32;
    var thin = 1.0;
    if (leaflet) {
        if (band == 0) {
            target_c = vec3<f32>(0.160, 0.120, 0.082); // dead: dry, pale brown-grey
            band_lum = 0.123;
            thin = 0.35;
        } else if (band == 1) {
            target_c = vec3<f32>(0.160, 0.132, 0.050); // yellowing
            band_lum = 0.188;
        } else if (band == 2) {
            target_c = vec3<f32>(0.062, 0.098, 0.046); // mature
            band_lum = 0.099;
        } else {
            target_c = vec3<f32>(0.082, 0.124, 0.052); // young
            band_lum = 0.186;
        }
        (*s).rough = 0.52 + 0.1 * lw;
    } else {
        // the rachis: thick, yellow-green to orange at the base
        if (band == 0) {
            target_c = vec3<f32>(0.150, 0.110, 0.070);
            band_lum = 0.133;
        } else if (band == 1) {
            target_c = vec3<f32>(0.180, 0.150, 0.065);
            band_lum = 0.273;
        } else if (band == 2) {
            target_c = vec3<f32>(0.130, 0.130, 0.056);
            band_lum = 0.265;
        } else {
            target_c = vec3<f32>(0.140, 0.150, 0.060);
            band_lum = 0.307;
        }
        (*s).rough = 0.62;
        thin = 0.15;
    }
    var alb = target_c * clamp(lum / band_lum, 0.5, 1.6);
    // a palm's health, a frond's age within its band, a leaflet's own tone
    let yellow = smoothstep(0.55, 0.95, seed * 0.6 + frond * 0.55) * select(0.0, 1.0, band == 2 && leaflet);
    alb = mix(alb, vec3<f32>(0.105, 0.098, 0.040), yellow * 0.45);
    alb = alb * (0.86 + 0.28 * frond) * (1.0 + 0.12 * lv);
// sf:end
// sf:PALM&PALM_VARIETY+
    // (`--palm-variety`) this palm's crown: its own green, a skirt of dead fronds on
    // some, and on others the orange date clusters hanging under the crown's heart
    let pvc = pr_palm_variety(inst);
    alb = alb * pvc.hue;
    let low = 1.0 - smoothstep(-pvc.skirt_y - 0.35, -pvc.skirt_y + 0.35, rel.y + 0.5 * (frond - 0.5));
    let dead = pvc.skirt * low * smoothstep(0.15, 0.4, frond + 0.3 * (st_noise(vec2<f32>(bearing * 2.3, seed * 7.0)) - 0.5));
    let dry = vec3<f32>(0.150, 0.122, 0.090) * (0.85 + 0.3 * frond) * (1.0 + 0.1 * lv);
    alb = mix(alb, dry, dead);
    thin = mix(thin, 0.3, dead);
    let heart = (1.0 - smoothstep(0.6, 1.5, rh)) * smoothstep(-1.9, -1.3, rel.y) * (1.0 - smoothstep(-0.5, 0.0, rel.y));
    let bunch = smoothstep(0.55, 0.75, st_noise(vec2<f32>(bearing * 1.1 + 3.0, rel.y * 4.0 + seed * 11.0)));
    let fruit = pvc.fruit * heart * bunch;
    alb = mix(alb, vec3<f32>(0.42, 0.17, 0.025) * (0.8 + 0.4 * frond), fruit);
    thin = thin * (1.0 - fruit);
// sf:end
// sf:PALM+
    (*s).albedo = alb;
    (*s).metal = 0.0;
    if (SF_PHOTOREAL) {
        // California Canary Island date palms (`PR_PALM`, emb_2761 Pin 8 & card1 Pin 2):
        // deep rich coastal olive-green in dry daylight (never neon lemon-yellow), exact
        // calibrated night tone (card6), and deep dark rain-soaked coastal olive in drizzle (card5).
        let wet_p = select(0.0, smoothstep(0.08, 0.45, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
        // (`--true-sources`) one albedo day and night: the raised night tones stood for light
        let day_p = select(smoothstep(0.04, 0.22, look.sun.y) * (1.0 - wet_p), 1.0, TRUE_SOURCES);
        let outer_p = smoothstep(0.55, 3.1, rh) * smoothstep(-2.4, 0.9, rel.y);
        if (leaflet) {
            let night_palm = mix(vec3<f32>(1.72, 1.54, 0.84), vec3<f32>(2.42, 2.00, 0.78), outer_p);
            let day_palm = mix(vec3<f32>(0.94, 1.38, 0.70), vec3<f32>(1.16, 1.62, 0.76), outer_p);
            let wet_tint = mix(vec3<f32>(1.0), vec3<f32>(0.36, 0.34, 0.34), wet_p);
            (*s).albedo = (*s).albedo * mix(night_palm, day_palm, day_p) * wet_tint;
            (*s).rough = mix(mix(0.50, 0.40, outer_p) + 0.07 * lw, 0.54, wet_p);
            (*s).ao = mix((*s).ao, max((*s).ao, mix(0.48, 0.90, outer_p)), mix(0.62, 0.72, day_p));
        } else {
            let rach_tint = mix(vec3<f32>(1.65, 1.46, 0.96), vec3<f32>(1.10, 1.32, 0.76), day_p);
            (*s).albedo = (*s).albedo * rach_tint * mix(1.0, 0.48, wet_p);
        }
    }
    // the leaflets' normals: toward the crown's outward normal, each turned its own way
    let nv = pr_rot(inst.yaw, normalize(rel / vec3<f32>(4.0, 2.4, 4.0)));
    let jitter = vec3<f32>(lv, 0.5 * lw, sin(uv.y * 17713.0 + 2.1)) * 0.22;
    var nl = normalize(mix((*s).n, nv, PR_PALM_LEAN) + jitter);
    // A shading normal turned from the eye (a leaflet on the crown's far side
    // leaning out, away from the eye) makes the microfacet terms blow up at
    // grazing (n.v near 0: the Fresnel near 1, the visibility term unbounded):
    // the white slivers on night and wet fronds. The leaflet is seen, so its
    // normal is kept in the eye's hemisphere (n.v at least PR_LEAF_NV_MIN).
    let nvd = dot(nl, view);
    if (nvd < PR_LEAF_NV_MIN) {
        nl = normalize(nl + view * (PR_LEAF_NV_MIN - nvd));
    }
    if (all(nl == nl)) {
        (*s).n = nl;
    }
    // Leaflets narrower than the pixel each turn their own way: the pixel sees
    // the spread of their normals as a wider lobe (Toksvig's normal-variance
    // roughening: alpha^2 + 2 sigma^2), not one leaflet's glint.
    let sub = smoothstep(0.008, 0.04, fw / sc);
    let a2 = (*s).rough * (*s).rough;
    (*s).rough = sqrt(min(sqrt(a2 * a2 + 2.0 * PR_PALM_NORMAL_VAR * sub), 1.0));
    return thin;
}
// sf:end
// ---- (`--luminaires`) a district light's lit glass ----
// eo-render props_lib `luminaire_sockets`, props_lib2 `add_mesh_glow`: a glass
// vertex's colour carries its socket's shading (r its area / 0.5 m^2, g the
// socket's height / 10 m (model), b its share of the post's light, a 0.25 a
// lantern or 0.5 a lens; every other vertex's alpha is 1). Shaded in the
// vertex stage (the lit fragment stands at Apple's compiler's limit), its
// radiance handed to the fragment in the colour. The lamp's intensity is the gather's for that socket
// (sky_lights.wgsl `lights_props` under the look: the RP-8 pool's nadir from
// the socket's height, its share, its unit's factor); the glass shows it as:
// kind 1, a lantern's clear panes, seen from the side: the lamp inside is the fx
// pass's core (sky_fx.wgsl), the panes the light their seeds, dirt and inner
// faces scatter, `LUM_PANE_SHARE` of the intensity over their projected area,
// brightest level with the lamp (the housing's frame stays dark between them);
// kind 2, a cobra head's flat lens facing down: I(theta) / (A cos theta), its
// intensity toward the eye by the full-cutoff tail (eo-sky lit_fog
// `luminaire_shape`), dark from above. Linear radiance in the lamps' units
// (their units per lux carry the practicals' gain: the caller takes look_light's off).
// INFERRED (`LUM_PANE_SHARE`): a lantern's clear or seeded glass returns a tenth
// of its lamp's luminance over the pane (frosted glass would be the whole).
const PR_LAMP_GLOW: u32 = 1048576u; // props_lib P_LAMP_GLOW (1 << 20)
// po:on+
const LUM_PANE_SHARE: f32 = 0.1;
fn pr_lamp_glass(c: vec4<f32>, inst: PrInstance, local: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    if ((skyu.flags.x & LUM_BIT) == 0u) {
        return vec3<f32>(0.0);
    }
    let g = vec4<f32>(select(1.0, 2.0, c.a > 0.375), c.r * 0.5, c.g * 10.0, c.b);
    let units = SF_LAMP_UNITS && (skyu.flags.x & LU_BIT) != 0u;
    let uf = lu_factor(inst.pad, skyu.night.x, units);
    let h = g.z * inst.scale.y;
    let i = LUM_POOL_PEAK_LUX * skyu.bloom_w2.z * skyu.night.x * h * h * g.w * uf;
    var l = 0.0;
    if (g.x < 1.5) {
        let dy = (local.y - g.z) / 0.2;
        l = i / max(g.y, 1e-3) * (0.55 + 0.9 * exp(-dy * dy)) * LUM_PANE_SHARE;
    } else {
        let c = -v.y;
        if (c > 0.0) {
            let tail = pow(min(c / LUM_EYE_FULL_COS, 1.0), LUM_EYE_TAIL_POWER);
            let share = clamp((1.0 + 1.5 * (1.0 - c * c)) * tail, 0.03, 1.0);
            l = i * share / (max(g.y, 1e-3) * max(c, 0.05));
        }
    }
    let col = select(LUM_COLOR_WARM, LUM_COLOR_LED, inst.model == LUM_MODEL_COBRA || inst.model == LUM_MODEL_ARM);
    return col * lu_tint(inst.pad, units) * l;
}

// ---- (`--signal-spill`) a signal's lens at night ----
// The lit lens the light the gather spills from it (sky.rs `set_signal_lights`):
// its intensity toward the eye by the signal's lobe (eo-sky lights `SIGNAL_LOBE`:
// bright facing the eye, dim from the side, none from behind) over its 300 mm
// area, in the lamps' units; the dark aspects dark glass. Shaded in the vertex
// stage (the lit fragment stands at Apple's compiler's limit); the fragment
// blends it in by the night (by day the display-referenced lens as before).
fn pr_signal_lens(flags: u32, inst: PrInstance, v: vec3<f32>) -> vec3<f32> {
    let k = (flags >> 24u) & 3u;
    if (pr_lamps[inst.lamp] != k || k > 2u) {
        return vec3<f32>(0.0);
    }
    let i = NT_SIGNAL_CD[k] * nt_lobe(v, pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0)), NT_SIGNAL_V, NT_SIGNAL_H);
    return NT_SIGNAL_RGB[k] * i / NT_SIGNAL_LENS_M2 * skyu.bloom_w2.z;
}
// po:end
// sl:on+

// ---- (`--signal-light`) the lenses and the pedestrian faces as lights (props.rs `signal_light_wgsl`) ----

/// Radiance units per cd/m2 this frame: the daylight's by day (eo-look phys), the lamps'
/// (`lamp_units_per_lux`, the night rig's) at night, between them on a log scale as the
/// lamps come on (the scene's own light falls by ~3 decades over the dusk).
fn pr_sl_units() -> f32 {
    let w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    return PR_SL_DAY_UNITS * pow(max(skyu.bloom_w2.z / PR_SL_DAY_UNITS, 1.0), w);
}

/// In the vertex stage (the lit fragment stands at Apple's compiler's limit): a vehicle lens's
/// radiance toward the eye `v` (its luminance, eo-sky `SIGNAL_CD` over the 300 mm lens, by the
/// module's lobe about the head's axis, `SIGNAL_LOBE`, never under the lens's wide scatter),
/// black for a dark aspect; for a pedestrian face, x the units x its lobe (wider: its diffusing
/// face; the symbols' own luminance is the fragment's).
fn pr_sl_vertex(flags: u32, inst: PrInstance, v: vec3<f32>) -> vec3<f32> {
    let axis = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
    let lens = (flags & PR_LENS) != 0u;
    let u = max(nt_lobe(v, axis, NT_SIGNAL_V, NT_SIGNAL_H), select(PR_SL_PED_WIDE_SHARE, PR_SL_WIDE_SHARE, lens) * max(dot(v, axis), 0.0)) * pr_sl_units();
    if (!lens) {
        return vec3<f32>(u, 0.0, 0.0);
    }
    let k = (flags >> 24u) & 3u;
    if (pr_lamps[inst.lamp] != k || k > 2u) {
        return vec3<f32>(0.0);
    }
    return NT_SIGNAL_RGB[k] * (NT_SIGNAL_CD[k] / NT_SIGNAL_LENS_M2 * u);
}

/// The share of a ray from the glass at uv (a vehicle lens's 0..1 across it, `lens`, or the
/// pedestrian face's) along world direction `dw` that leaves its visor (the head's frame, +z out
/// of the face). A vehicle head's tunnel visor (`PR_SL_VISOR`: its inside radius, its mouth's and
/// its door's distance from the lens, in lens radii, and the chord its cut-away underside
/// reaches at the mouth, a share of its radius; signalHead-v1 provenance): the ray leaves through
/// the mouth, or through the cut-away underneath where it meets the visor's wall below the cut's
/// edge (a plane from the visor's bottom at the door to the chord at the mouth); else it meets the
/// visor's dark inside. The pedestrian head's hood (`PR_SL_HOOD`): its mouth, the face's half sizes.
fn pr_sl_exit(inst: PrInstance, uv: vec2<f32>, dw: vec3<f32>, lens: bool) -> f32 {
    let q = (uv - vec2<f32>(0.5)) * vec2<f32>(2.0, -2.0);
    let d = pr_rot(-inst.yaw, dw);
    if (d.z <= 1e-3) {
        return 0.0;
    }
    let e = d.xy / d.z;
    if (!lens) {
        let m = q + e * PR_SL_HOOD;
        return 1.0 - smoothstep(0.9, 1.1, max(abs(m.x), abs(m.y)));
    }
    let rv = PR_SL_VISOR.x;
    let a = max(dot(e, e), 1e-8);
    let b = dot(q, e);
    let sw = max((-b + sqrt(max(b * b - a * (dot(q, q) - rv * rv), 0.0))) / a, 0.0);
    let h = q + e * sw;
    let edge = -rv + rv * (1.0 - PR_SL_VISOR.w) * clamp((sw - PR_SL_VISOR.z) / (PR_SL_VISOR.y - PR_SL_VISOR.z), 0.0, 1.0);
    return max(smoothstep(0.95, 1.05, sw / PR_SL_VISOR.y), 1.0 - smoothstep(-0.06, 0.06, h.y - edge));
}

/// A lit module's emission over its mean (props.rs `SL_LEDS_ACROSS`, `SL_LED_DOT`, `SL_LED_FILL`):
/// its LEDs, a hex array of hot dots over the lenslets' dim fill (faded to their mean where a
/// pixel spans a pitch: `duv` the uv's footprint), the module brighter at its centre.
fn pr_sl_leds(uv: vec2<f32>, duv: vec2<f32>) -> f32 {
    let q = (uv - vec2<f32>(0.5)) * PR_SL_LEDS.x;
    let a = q - vec2<f32>(round(q.x), round(q.y / 1.7320508) * 1.7320508);
    let b0 = q - vec2<f32>(0.5, 0.8660254);
    let b = b0 - vec2<f32>(round(b0.x), round(b0.y / 1.7320508) * 1.7320508);
    let s2 = PR_SL_LEDS.y * PR_SL_LEDS.y;
    let leds = PR_SL_LEDS.z + (1.0 - PR_SL_LEDS.z) * exp(-min(dot(a, a), dot(b, b)) / s2);
    let mean = PR_SL_LEDS.z + (1.0 - PR_SL_LEDS.z) * 3.6276 * s2; // pi s^2 over the cell's sqrt(3) / 2
    let r2 = dot(uv - vec2<f32>(0.5), uv - vec2<f32>(0.5)) * 4.0;
    return mix(leds / mean, 1.0, smoothstep(0.35, 0.8, max(duv.x, duv.y) * PR_SL_LEDS.x)) * (1.3 - 0.6 * r2);
}

/// A lit source as a camera renders one far over its white (`PR_SL_HOT`; under the camera
/// model's look, which renders it so itself, as it is): its least channels
/// lifted toward `x` x `f` of its brightest (the sensor's crosstalk; `f` the module's local
/// brightness over its mean, at most 4: its centre and, near, its LEDs clip pale first) as it goes from
/// the white to `y` stops over it, its luminance kept; its brightest channel rolled off to `z` stops over the
/// white (look.key.w the exposure), its hue kept, so a red lens at night reads a pink-red disc
/// with a paler core and coloured rim, not white paint, and the frame's resolve (YCoCg clip)
/// no longer fringes a red hundreds of times the white in green.
fn pr_sl_hot(c: vec3<f32>, f: f32) -> vec3<f32> {
    if (SF_CAMERA) {
        // the camera model (`--cine-camera`, compiled in with it: sky.rs `camera_on`): its response
        // whitens what it clips and its threshold-free bloom spreads it; it takes the light whole
        // (not the display's camera look, look.tone2.z, which the default chain has too)
        return c;
    }
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let white = 0.6 / max(look.key.w, 1e-6);
    let mx = max(c.r, max(c.g, c.b)) / white;
    var o = max(c, vec3<f32>(mx * white * PR_SL_HOT.x * clamp(f, 0.0, 4.0) * smoothstep(0.0, PR_SL_HOT.y, log2(max(mx, 1e-8)))));
    o = o * (dot(c, lw) / max(dot(o, lw), 1e-12));
    let top = exp2(PR_SL_HOT.z);
    let knee = 0.5 * top;
    let p = max(o.r, max(o.g, o.b)) / white;
    return o * select(1.0, (knee + (top - knee) * (1.0 - exp((knee - p) / (top - knee)))) / max(p, 1e-8), p > knee);
}

/// (`--signal-chroma`, props.rs `SL_VISOR_HOLD`) The lit lens's light on its visor's inside as the
/// camera renders it (`k` the lit aspect), for a narrow-band colour (its second channel under
/// `PR_SL_VISOR_HOLD.z` of its first: the red): under the default chain held as its lens is
/// (`pr_sl_hot`); under the camera model's look held under its colour's top (`PR_SL_VISOR_TOP`, stops
/// over middle grey at the hour's exposure), rolled off over its last `.y`; there every colour is held
/// (`--signal-hold-all`, `PR_SL_HOLD_ALL`), the amber and the green at their own tops.
fn pr_sl_visor_hold(c: vec3<f32>, k: u32) -> vec3<f32> {
    if (!PR_SL_CHROMA) {
        return c;
    }
    let mx = max(c.r, max(c.g, c.b));
    let mid = c.r + c.g + c.b - mx - min(c.r, min(c.g, c.b));
    let narrow = 1.0 - smoothstep(PR_SL_VISOR_HOLD.z, 2.0 * PR_SL_VISOR_HOLD.z, mid / max(mx, 1e-12));
    if (!SF_CAMERA) {
        return mix(c, pr_sl_hot(c, 1.0), narrow);
    }
    let top = 0.18 * exp2(PR_SL_VISOR_TOP[min(k, 2u)]) / max(look.key.w, 1e-6);
    let knee = top * exp2(-PR_SL_VISOR_HOLD.y);
    let held = select(mx, knee + (top - knee) * (1.0 - exp((knee - mx) / (top - knee))), mx > knee);
    return c * mix(1.0, held / max(mx, 1e-12), select(narrow, 1.0, PR_SL_HOLD_ALL));
}

/// The lit lens's light on the inside of its visor, in the vertex stage (a vehicle head's body
/// vertex at `local`, model metres, its normal `n_in` and the eye's direction `v` in the head's
/// frame; the visor's wall has vertices only at the lens and at the mouth): the module's wide
/// light (`PR_SL_WIDE_SHARE` of its axis luminance) over the view factor of the lens from the
/// visor's wall at its height (a coaxial disc from the wall of a tube of its radius; the wall
/// behind the lens's plane takes the plane's), x the wall's albedo in the fragment.
fn pr_sl_visor_light(inst: PrInstance, local: vec3<f32>, n_in: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let k = pr_lamps[inst.lamp];
    let nl = select(-n_in, n_in, dot(n_in, v) >= 0.0);
    let d = local.xy - vec2<f32>(0.0, PR_SL_LENS.x * (1.0 - f32(k)));
    let rho = length(d);
    let h = max((local.z - PR_SL_LENS.y) / PR_SL_LENS.z, 0.0);
    if (k > 2u || rho > PR_SL_LENS.z * 1.2 || local.z < PR_SL_LENS.y - 0.08 || h > PR_SL_VISOR.y * 1.1 || dot(nl.xy, d) > -0.3 * rho) {
        return vec3<f32>(0.0);
    }
    let f = (h * h + 2.0) / (2.0 * sqrt(h * h + 4.0)) - 0.5 * h;
    return NT_SIGNAL_RGB[min(k, 2u)] * (NT_SIGNAL_CD[min(k, 2u)] / NT_SIGNAL_LENS_M2 * PR_SL_WIDE_SHARE * f * pr_sl_units());
}

/// The share of a ray from `q` (lens radii about a lens's axis, inside its tunnel visor) at `h0`
/// lens radii in front of the lens's plane along `d` (the head's frame, +z out of the face) that
/// leaves the visor: through its mouth, or through the cut-away underneath where it meets the
/// wall below the cut's edge (as `pr_sl_exit`, from any height); none back toward the door.
fn pr_sl_tube(q: vec2<f32>, h0: f32, d: vec3<f32>) -> f32 {
    if (d.z <= 1e-3) {
        return 0.0;
    }
    let e = d.xy / d.z;
    let rv = PR_SL_VISOR.x;
    let a = max(dot(e, e), 1e-8);
    let b = dot(q, e);
    let s = max((-b + sqrt(max(b * b - a * (dot(q, q) - rv * rv), 0.0))) / a, 0.0);
    let z = h0 + s;
    let h = q + e * s;
    let edge = -rv + rv * (1.0 - PR_SL_VISOR.w) * clamp((z - PR_SL_VISOR.z) / (PR_SL_VISOR.y - PR_SL_VISOR.z), 0.0, 1.0);
    return max(smoothstep(0.95, 1.05, z / PR_SL_VISOR.y), 1.0 - smoothstep(-0.06, 0.06, h.y - edge));
}

/// On the vehicle head's body, in the vertex stage (`local` model metres, `n_in` its normal, the
/// head's frame): on a visor's inside wall, the share of its view (cosine-weighted over
/// PR_SL_VF_N directions about its normal) that leaves the visor (`pr_sl_tube`); 1 elsewhere.
/// The fragment takes it as the wall's occlusion: its ambient light and its reflections (at
/// grazing angles the inside of a tube reflects its own dark wall, not the sky) through the
/// mouth and the cut-away only.
fn pr_sl_wall_vis(local: vec3<f32>, n_in: vec3<f32>) -> f32 {
    let k = clamp(round(1.0 - local.y / PR_SL_LENS.x), 0.0, 2.0);
    let rl = PR_SL_LENS.z / PR_SL_VISOR.x;
    let q0 = (local.xy - vec2<f32>(0.0, PR_SL_LENS.x * (1.0 - k))) / rl;
    let h0 = (local.z - PR_SL_LENS.y) / rl;
    let rq = length(q0);
    if (rq < 0.92 * PR_SL_VISOR.x || rq > 1.1 * PR_SL_VISOR.x || h0 < PR_SL_VISOR.z || h0 > PR_SL_VISOR.y || dot(n_in.xy, q0) > -0.3 * rq * length(n_in)) {
        return 1.0;
    }
    let q = q0 * (0.98 * PR_SL_VISOR.x / rq);
    let n = normalize(n_in);
    let t = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9), n));
    let bt = cross(n, t);
    // Keep the trip count uniform-dependent (`pr.counts.w` is never `0xffffffffu`) so Apple's
    // Metal LLVM backend executes the 16-sample loop instead of 16x full-unrolling `pr_sl_tube`.
    let n_vf = select(PR_SL_VF_N, 0u, pr.counts.w == 0xffffffffu);
    var vis = 0.0;
    for (var i = 0u; i < n_vf; i = i + 1u) {
        let u = (f32(i) + 0.5) / f32(PR_SL_VF_N);
        let a = f32(i) * 2.3999632;
        vis = vis + pr_sl_tube(q, h0, (t * cos(a) + bt * sin(a)) * sqrt(u) + n * sqrt(1.0 - u));
    }
    return vis / f32(PR_SL_VF_N);
}

/// The street round a signal head as the glass sees it (the signal models; `y` a direction's
/// height, its sine): under the horizon the rig's own light (the ground's), low in the sky the
/// facades (PR_SL_STREET.z of the rig's: their albedo), over PR_SL_STREET.y the sky, `sky` x the
/// rig's (the analytic sky has neither the ground nor the street's fronts: the open horizon it
/// put in a lens's view and reflection lit far lenses and faces as if no street stood round them).
fn pr_sl_street(y: f32, sky: f32) -> f32 {
    return mix(mix(1.0, PR_SL_STREET.z, smoothstep(-0.1, 0.0, y)), sky, smoothstep(PR_SL_STREET.x, PR_SL_STREET.y, y));
}

/// The sky's and the ground's light on the glass at uv through its visor or hood (look_light's
/// irradiance about each of PR_SL_VF_N directions, cosine-distributed about the glass's normal
/// `n`, where it leaves: `pr_sl_exit`; the street's fronts in place of the open horizon:
/// `pr_sl_street`), its mean: the light the module gets, so a lens's lower half under a cut-away
/// visor takes the street's light and its top, under the hood, little.
fn pr_sl_view_irradiance(inst: PrInstance, uv: vec2<f32>, n: vec3<f32>, lens: bool, env: f32) -> vec3<f32> {
    let t = normalize(cross(select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9), n));
    let b = cross(n, t);
    // Rotate the tangent basis into head-local space once outside the loop and keep the loop
    // bound uniform-dependent so Metal LLVM does not 16x full-unroll `pr_sl_exit` + `lk_sh`.
    let q = (uv - vec2<f32>(0.5)) * vec2<f32>(2.0, -2.0);
    let tl = pr_rot(-inst.yaw, t);
    let bl = pr_rot(-inst.yaw, b);
    let nl = pr_rot(-inst.yaw, n);
    let n_vf = select(PR_SL_VF_N, 0u, pr.counts.w == 0xffffffffu);
    var e = vec3<f32>(0.0);
    for (var i = 0u; i < n_vf; i = i + 1u) {
        // a Fibonacci spiral over the disc, lifted to the hemisphere: cosine-distributed
        let u = (f32(i) + 0.5) / f32(PR_SL_VF_N);
        let a = f32(i) * 2.3999632;
        let su = sqrt(u);
        let c1 = sqrt(1.0 - u);
        let ca = cos(a) * su;
        let sa = sin(a) * su;
        let d = t * ca + b * sa + n * c1;
        let dl = tl * ca + bl * sa + nl * c1;
        var w = 0.0;
        if (dl.z > 1e-3) {
            if (!lens) {
                let m = q + (dl.xy / dl.z) * PR_SL_HOOD;
                w = 1.0 - smoothstep(0.9, 1.1, max(abs(m.x), abs(m.y)));
            } else {
                w = pr_sl_tube(q, 0.0, dl);
            }
        }
        e = e + (w * pr_sl_street(d.y, 1.0)) * (mix(look.hemi_ground.xyz, look.hemi_sky.xyz, d.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(d) * env);
    }
    return e / f32(PR_SL_VF_N);
}

/// The glass over a lens or a face (weathered polycarbonate), in the vertex stage (the lit
/// fragment stands at Apple's compiler's limit; a lens's dome has ~350 vertices): the sky
/// along its reflection (`lk_sky_sample`, bounded; its Fresnel: strong at grazing angles) where the ray
/// leaves its visor or hood (`pr_sl_exit`; the lens's and the face's normals face out of the
/// head), and in w the sky's and the ground's irradiance its unlit module returns through the
/// visor's mouth and cut-away (`pr_sl_view_irradiance`; the signal models', `models`), over pi
/// (the fragment takes it x its albedo).
fn pr_sl_glass_vertex(inst: PrInstance, uv: vec2<f32>, n: vec3<f32>, v: vec3<f32>, lens: bool, models: bool) -> vec4<f32> {
    let r = reflect(-v, n);
    let mouth = pr_sl_exit(inst, uv, r, lens);
    let dfg = lk_dfg(max(dot(n, v), 1e-3), PR_SL_GLASS_ROUGH);
    let env = sky_w2_env(mix(look.ambient.w, 1.0, lk_phys()));
    // what the glass reflects: look_light's irradiance about r over pi (the sky and the ground
    // about the ray, cosine-weighted) in its colour, at the luminance of the sky along r as
    // look_light's glossy reflection takes it at night and as its rig by day (`lk_sky_sample`;
    // the physical sky's table is the fragment stage's), held to PR_SL_SKY_BOUND x its own (the
    // analytic sky is uncalibrated against the physical one, and low in the street the glass
    // sees facades, not a clear sky's saturated blue)
    let rig = (mix(look.hemi_ground.xyz, look.hemi_sky.xyz, r.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(r) * env) / LK_PI;
    // (low in the sky, the street's facades: the analytic sky has neither them nor the ground, and
    // its bright horizon in a lens's or a face's reflection made lenses milky and faces grey at
    // street distance; under PR_SL_STREET.x the rig's light at the facades' albedo, the sky's
    // luminance over PR_SL_STREET.y; the drawn heads, `--no-signal-models`, the sky's as before)
    let sky_k = min(PR_SL_SKY_BOUND, lk_luma(lk_sky_sample(r) * env) / max(lk_luma(rig), 1e-8));
    let sky_r = rig * select(sky_k, pr_sl_street(r.y, sky_k), models);
    // (the drawn heads, `--no-signal-models`: the mouth's mean view factor, as before)
    var w = lk_luma(mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(n) * env) * PR_SL_VISOR_DIFFUSE;
    if (models) {
        w = lk_luma(pr_sl_view_irradiance(inst, uv, n, lens, env));
    }
    return vec4<f32>(sky_r * ((0.04 * dfg.x + dfg.y) * mouth), w / LK_PI);
}

/// The glass's fragment part, returned as emission (`glass`: `pr_sl_glass_vertex`): look_light's
/// own sky terms cut (`ao` 0: its screen-space AO reads the glass at the bottom of its visor as
/// buried and took the reflection off with the diffuse); the sun's light and glint stay
/// look_light's, by the share of it the glass sees (`sun_vis`, `lm_unlit` on its key).
fn pr_sl_glass(s: ptr<function, Surface>, glass: vec4<f32>, sun_vis: f32) -> vec3<f32> {
    (*s).rough = PR_SL_GLASS_ROUGH;
    (*s).ao = 0.0;
    lm_unlit = 1.0 - sun_vis;
    let sky = glass.rgb + (*s).albedo * glass.w;
    // look_light's lights on the module (the sun through the visor; at night the street lamps,
    // which it lights with no visor over the glass) at the visor's view factor but for the sun's own
    (*s).albedo = (*s).albedo * mix(PR_SL_VISOR_DIFFUSE, 1.0, sun_vis * lk_phys());
    return sky;
}
// sl:end

// sf:AGED_SIGNS+
// ---- (`--aged-signs`, `SF_AGED_SIGNS`) physically grounded coastal-urban aged signage ----
// Substrate-accurate San Francisco weathering (ZERO uniform Perlin noise):
//   - Shape-aware true perimeter SDF (rounded rectangle, STOP octagon, crosswalk/warning diamond,
//     school pentagon) driving intermittent outer `1.5–4.5 cm` chipped laminate edge peel revealing
//     brushed oxidized aluminum (`metal 0.68–0.76`, `rough 0.34–0.44`) with delicate micro-AO
//     shadow lip & raised border normal bevel (protecting 100% of CA MUTCD legend/arrow ink!).
//   - Millimeter-accurate steel bolt/washer positions rendering crisp galvanized washer rings,
//     clean white-plate discipline (never heavy brown staining!), delicate amber-oxide weep trails
//     right below top fasteners, and fine radial bolt-torque hairline stress fractures.
//   - Branch-free Voronoi cellular retroreflective hairline crazing cracks (`0.8–1.8 mm` world
//     scale, exact directional `fwidth`-equivalent energy-conserving AA so zero shimmer at distance)
//     with crisp V-groove + curled-lip normal-map relief AND strong specular roughness contrast
//     (`0.22–0.28` intact glossy retroreflective sheeting vs `0.74–0.84` chalked/dust-filled cracks).
//   - Lower-edge coastal marine salt-spray matte roughness lift (`0.26 -> 0.56`), directional
//     southwest solar UV chalking, top-rim rain-drip soot, occasional top-edge bird fleck, and
//     pedestrian reach-height (< 3.0 m) corner tape/stickers & lower scuffs.
//   - Weathered galvanized sign backs & posts with brushed crystalline zinc spangle variation,
//     subtle punched fastener-slot oxidation, differential roughness (`0.38` vs `0.82`), SFMTA
//     inspection decals, curb-splash grime, plus Muni bus-stop flags & overhead/kerb sign assemblies.
// Compiled out completely when `SF_AGED_SIGNS` is false (`medium` parity: 0.0 ms).

const PR_AGED_BUS_STOP_FLAG: u32 = 24u;
const PR_AGED_OH_CORNER_SIGN: u32 = PR_OH_BASE + 5u;
const PR_AGED_OH_SIGN_BASE: u32 = PR_OH_BASE + 7u;
const PR_AGED_OH_SIGN_END: u32 = PR_OH_BASE + 39u;

// Sin-free FP32-safe hashes (immune to large world-coordinate precision loss on Metal).
fn pr_aged_hash(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn pr_aged_hash2(p: vec2<f32>) -> vec2<f32> {
    var p3 = fract(vec3<f32>(p.xyx) * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.xx + p3.yz) * p3.zy);
}

fn pr_aged_seed(pos: vec3<f32>, variant: u32, model: u32) -> vec4<f32> {
    let qx = floor(pos.x * 4.0 + 0.5);
    let qz = floor(pos.z * 4.0 + 0.5);
    let qy = floor(pos.y * 4.0 + 0.5);
    let vm = f32((variant & 255u) * 7u + (model & 63u) * 3u);
    let b0 = vec2<f32>(qx * 0.73 + qy * 1.91 + vm * 0.37, qz * 0.89 - qy * 1.37 + vm * 0.61);
    let s0 = pr_aged_hash(b0 + vec2<f32>(1.7, 9.2));
    let s1 = pr_aged_hash(b0 + vec2<f32>(17.3, 4.1));
    let s2 = pr_aged_hash(b0 + vec2<f32>(31.9, 23.7));
    let s3 = pr_aged_hash(b0 + vec2<f32>(53.1, 11.3));
    // Skewed coastal service life: crisp 2-yr replacements beside weathered 12-yr veterans.
    let age = 0.22 + 0.78 * pow(s0, 0.85);
    return vec4<f32>(age, 0.20 + 0.80 * s1, s2, s3);
}

// Sign silhouette class from SFMTA inventory face index (`js.signs.faces`):
// 0 = rounded rectangle, 1 = STOP octagon (face 0), 2 = diamond (faces 14..15), 3 = school pentagon (faces 12..13).
fn pr_aged_shape_for_face(face_idx: u32) -> u32 {
    if (face_idx == 0u) {
        return 1u;
    }
    if (face_idx == 14u || face_idx == 15u) {
        return 2u;
    }
    if (face_idx == 12u || face_idx == 13u) {
        return 3u;
    }
    return 0u;
}

// Exact shape-aware inward distance to true sign border (m), outward 2D edge normal (for embossed
// rim bead & peeling-lip micro-bump), and vertical distance below the true top border (m).
// Returns `vec4(edge_m, edge_dir.x, edge_dir.y, d_top_m)`.
fn pr_aged_edge_sdf(pm: vec2<f32>, w_m: f32, h_m: f32, shape: u32) -> vec4<f32> {
    let hx = max(w_m * 0.5, 0.05);
    let hy = max(h_m * 0.5, 0.05);
    let c = pm - vec2<f32>(hx, hy);
    let sx = select(-1.0, 1.0, c.x >= 0.0);
    let sy = select(-1.0, 1.0, c.y >= 0.0);
    let dx = hx - abs(c.x);
    let dy = hy - abs(c.y);
    var edge_m = min(dx, dy);
    var ed = select(vec2<f32>(0.0, sy), vec2<f32>(sx, 0.0), dx < dy);
    var d_top = max(hy - c.y, 0.0);
    if (shape == 1u) {
        // MUTCD STOP octagon: diagonal corner bevel `|x|/hx + |y|/hy = sqrt(2)`.
        let inv_l = inverseSqrt(1.0 / (hx * hx) + 1.0 / (hy * hy));
        let d_diag = (1.41421356 - abs(c.x) / hx - abs(c.y) / hy) * inv_l;
        if (d_diag < edge_m) {
            edge_m = d_diag;
            ed = normalize(vec2<f32>(sx / hx, sy / hy));
        }
        let top_y = min(hy, (1.41421356 - abs(c.x) / hx) * hy);
        d_top = max(top_y - c.y, 0.0);
    } else if (shape == 2u) {
        // Diamond warning / pedestrian crosswalk: `|x|/hx + |y|/hy = 1.0`.
        let inv_l = inverseSqrt(1.0 / (hx * hx) + 1.0 / (hy * hy));
        edge_m = (1.0 - abs(c.x) / hx - abs(c.y) / hy) * inv_l;
        ed = normalize(vec2<f32>(sx / hx, sy / hy));
        let top_y = (1.0 - abs(c.x) / hx) * hy;
        d_top = max(top_y - c.y, 0.0);
    } else if (shape == 3u) {
        // School pentagon: vertical lower sides, flat bottom, pitched gable roof above +0.16*hy.
        let d_bot = c.y + hy;
        edge_m = min(dx, d_bot);
        ed = select(vec2<f32>(0.0, -1.0), vec2<f32>(sx, 0.0), dx < d_bot);
        let inv_r = inverseSqrt((0.84 / hx) * (0.84 / hx) + 1.0 / (hy * hy));
        let d_roof = (1.0 - c.y / hy - 0.84 * abs(c.x) / hx) * inv_r;
        if (d_roof < edge_m) {
            edge_m = d_roof;
            ed = normalize(vec2<f32>(sx * 0.84 / hx, 1.0 / hy));
        }
        let top_y = (1.0 - 0.84 * abs(c.x) / hx) * hy;
        d_top = max(top_y - c.y, 0.0);
    }
    return vec4<f32>(max(edge_m, 0.0), ed.x, ed.y, d_top);
}

// Cellular Voronoi retroreflective sheeting hairline micro-crazing cracks (`0.8–1.8 mm` world
// scale, directional `fwidth`-equivalent energy-conserving AA from uniform-flow Jacobian
// `(dpm_dx, dpm_dy)` so zero shimmer at distance) + crisp V-groove & curled-lip tangent-space
// normal relief + subtle 4.5 mm micro-prismatic sheeting cell shimmer.
// Returns `vec4(crack_mask, crack_grad.x, crack_grad.y, micro_prism)`.
fn pr_aged_crazing(pm: vec2<f32>, dpm_dx: vec2<f32>, dpm_dy: vec2<f32>, seed: vec4<f32>) -> vec4<f32> {
    let fw = max(length(dpm_dx), length(dpm_dy));
    let ck = 1.0 - smoothstep(0.0028, 0.018, fw);
    if (ck <= 0.004) {
        return vec4<f32>(0.0);
    }
    let cell_m = mix(0.042, 0.026, seed.x);
    let warp_lo = vec2<f32>(
        st_noise(pm * 18.0 + vec2<f32>(seed.z * 11.3, seed.w * 7.1)),
        st_noise(pm * 18.0 + vec2<f32>(seed.w * 15.7 + 4.3, seed.x * 9.2)),
    ) - vec2<f32>(0.5);
    let warp_hi = vec2<f32>(
        st_noise(pm * 46.0 + vec2<f32>(seed.x * 13.1, seed.z * 5.7)),
        st_noise(pm * 46.0 + vec2<f32>(seed.y * 9.3 + 2.1, seed.w * 17.3)),
    ) - vec2<f32>(0.5);
    let warp = warp_lo * 0.28 + warp_hi * 0.09;
    let p = pm / cell_m + warp + vec2<f32>(seed.z * 19.0, seed.w * 29.0);
    let cell = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    var v1 = vec2<f32>(0.0);
    var v2 = vec2<f32>(1.0, 0.0);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let rnd = pr_aged_hash2(cell + g);
            let r = g + (0.14 + 0.72 * rnd) - f;
            let dd = dot(r, r);
            if (dd < d1) {
                d2 = d1;
                v2 = v1;
                d1 = dd;
                v1 = r;
            } else if (dd < d2) {
                d2 = dd;
                v2 = r;
            }
        }
    }
    let ev = v2 - v1;
    let el = max(length(ev), 1e-4);
    let en = ev / el;
    // Exact perpendicular distance (in metres) to the Voronoi crazing crack seam.
    let ridge_m = max(dot(0.5 * (v1 + v2), en), 0.0) * cell_m;
    // Analytic directional `fwidth(ridge_m)` perpendicular to crack seam (exact anisotropic AA).
    let fw_r = max(abs(dot(dpm_dx, en)) + abs(dot(dpm_dy, en)), 1e-5);
    // Organic hairline crack width (`0.8–1.8 mm` full width) with crisp branching fractures.
    let crack_var = st_noise(pm * 24.0 + vec2<f32>(seed.w * 13.7, seed.z * 9.1));
    let edge_break = smoothstep(0.14, 0.42, crack_var + seed.x * 0.30);
    let crack_w_m = mix(0.0008, 0.0018, clamp(seed.x * 0.52 + crack_var * 0.56 - 0.08, 0.0, 1.0));
    let half_w_m = 0.5 * crack_w_m;
    let aa_half_m = max(half_w_m, fw_r * 0.62);
    // Energy-conserving coverage attenuation so hairlines stay razor-fine at 2..8 m and never shimmer far away.
    let energy = pow(clamp((half_w_m * 2.15) / max(aa_half_m, 1e-5), 0.0, 1.0), 0.72);
    let crack = (1.0 - smoothstep(aa_half_m * 0.14, aa_half_m * 1.22, ridge_m)) * energy * edge_break * ck;
    // Crisp V-groove wall + subtle curled-laminate shoulder normal relief across crack lips.
    let groove_wall = smoothstep(0.0, aa_half_m * 0.42, ridge_m)
        * (1.0 - smoothstep(aa_half_m * 0.42, aa_half_m * 1.42, ridge_m));
    let curl_lip = smoothstep(aa_half_m * 0.95, aa_half_m * 1.80, ridge_m)
        * (1.0 - smoothstep(aa_half_m * 1.80, aa_half_m * 3.20, ridge_m));
    let grad = en * ((groove_wall - 0.35 * curl_lip) * energy * edge_break * ck);
    // 4.5 mm diamond micro-prismatic sheeting cell shimmer on intact retroreflective surfaces.
    let pk = 1.0 - smoothstep(0.0006, 0.0038, fw);
    let prism = abs(sin((pm.x + pm.y) * 220.0)) * abs(sin((pm.x - pm.y) * 220.0)) * pk;
    return vec4<f32>(crack, grad.x, grad.y, prism);
}

// Steel mounting bolt head, crisp galvanized fender washer ring, restrained downward amber-oxide
// weep trail right below top fasteners, and fine radial bolt-torque hairline stress fractures.
// Returns `vec4(bolt_head, amber_weep, bolt_torque_crack, washer_ring)`.
fn pr_aged_bolt_rust(pm: vec2<f32>, bolt: vec2<f32>, h_m: f32, seed: vec4<f32>, keep: f32, fw: f32, is_top_bolt: bool) -> vec4<f32> {
    let d = pm - bolt;
    let r = length(d);
    let aa = max(fw * 0.65, 0.0006);
    let head = (1.0 - smoothstep(0.0050, 0.0076 + aa, r)) * keep;
    // Crisp galvanized washer ring (`r = 8.2..14.8 mm`) separated from bolt head by a subtle contact groove.
    let washer = smoothstep(0.0074, 0.0088 + aa * 0.5, r) * (1.0 - smoothstep(0.0132, 0.0152 + aa, r)) * keep;
    let dy = bolt.y - pm.y;
    let wig = (st_noise(vec2<f32>(pm.y * 30.0 + seed.z * 19.0, bolt.x * 13.7 + seed.y * 7.0)) - 0.5) * 0.0065;
    let base_len = mix(0.032, min(0.135, h_m * 0.28), seed.y * (0.55 + 0.45 * pr_aged_hash(vec2<f32>(bolt.x * 17.0, seed.z * 41.0))));
    let len_m = base_len * select(0.50, 1.0, is_top_bolt);
    let t_y = clamp(dy / max(len_m, 0.018), 0.0, 1.0);
    let hw = mix(0.0042, 0.0108, t_y);
    let sn = st_noise(vec2<f32>((pm.x + wig) * 70.0 + seed.z * 11.0, pm.y * 15.0)) * 0.62
        + st_noise(vec2<f32>((pm.x + wig) * 152.0 + seed.x * 5.0, pm.y * 36.0)) * 0.38;
    let v_taper = smoothstep(-0.003, 0.006, dy) * exp(-max(dy, 0.0) / max(len_m * 0.44, 0.018));
    let h_taper = 1.0 - smoothstep(hw * 0.28, hw * 1.28, abs(d.x + wig));
    let collar = smoothstep(0.0072, 0.0102, r) * (1.0 - smoothstep(0.0135, 0.0205, r)) * (0.42 + 0.58 * sn);
    let weep_core = v_taper * h_taper * smoothstep(0.24, 0.74, sn + 0.24 * (1.0 - t_y));
    let rust = clamp(max(weep_core, collar * 0.56 * seed.y), 0.0, 1.0);
    // Fine `0.8–1.4 mm` radial bolt-torque hairline cracks radiating 1.3..4.0 cm around tightened fasteners.
    let ang = atan2(d.y, select(d.x, 1e-5, abs(d.x) + abs(d.y) < 1e-5));
    let ray_s = abs(sin(ang * 4.0 + seed.z * 12.56 + st_noise(pm * 58.0) * 1.3));
    let ray_w = max(0.00055 / max(r, 0.010), fw * 4.2);
    let ray_en = clamp((0.00085 / max(r, 0.010)) / max(ray_w, 1e-4), 0.0, 1.0);
    let bolt_craze = (1.0 - smoothstep(ray_w * 0.2, ray_w * 1.3, ray_s))
        * ray_en
        * smoothstep(0.011, 0.0155, r)
        * (1.0 - smoothstep(0.020, 0.042 * (0.65 + 0.55 * seed.x), r))
        * keep;
    return vec4<f32>(head, rust, bolt_craze, washer);
}

fn pr_aged_sign_front(
    s: ptr<function, Surface>,
    emissive: ptr<function, vec4<f32>>,
    inst: PrInstance,
    su: f32,
    sv: f32,
    w_m: f32,
    h_m: f32,
    world: vec3<f32>,
    n_sign: vec3<f32>,
    right_dir: vec3<f32>,
    v: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    pr_dn: f32,
    paint_bolts: bool,
    is_overhead: bool,
    fa: f32,
    shape: u32,
    wear_tier: u32,
    seed_pos: vec3<f32>,
    seed_var: u32,
) {
    let pm = vec2<f32>(su * w_m, sv * h_m);
    let up_dir = vec3<f32>(0.0, 1.0, 0.0);
    let dpm_dx = vec2<f32>(dot(dpx, right_dir), dot(dpx, up_dir));
    let dpm_dy = vec2<f32>(dot(dpy, right_dir), dot(dpy, up_dir));
    let fw = max(length(dpm_dx), length(dpm_dy));
    let keep = 1.0 - smoothstep(0.0045, 0.042, fw);
    let raw_seed = pr_aged_seed(seed_pos, seed_var, inst.model);
    // Align per-instance shader age & corrosion subtly with 3D GLB wear tier (`0=aged`, `1=rusty`, `2=battered`)
    // while keeping every sign uniquely seeded by its world position (never clone twins).
    let age_boost = select(select(0.0, 0.14, wear_tier == 1u), 0.24, wear_tier == 2u);
    let rust_boost = select(select(0.0, 0.20, wear_tier == 1u), 0.10, wear_tier == 2u);
    let seed = vec4<f32>(clamp(raw_seed.x + age_boost, 0.18, 1.0), clamp(raw_seed.y + rust_boost, 0.18, 1.0), raw_seed.z, raw_seed.w);
    let wet = select(0.0, smoothstep(0.05, 0.50, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));

    // Optional 4K baked coastal sign-wear PBR detail map (`CC0_L_AGED_SIGN_DETAIL` via `uv4k`).
    var tex_rel = 1.0;
    var tex_rough = -1.0;
    var tex_metal = 0.0;
    var tex_ao = 1.0;
    var tex_n = vec2<f32>(0.0);
    if (CC0_L_AGED_SIGN_DETAIL != 0xFFFFFFFFu && cc0_on(CC0_RUN_ON)) {
        let l_sd = i32(CC0_L_AGED_SIGN_DETAIL);
        let flip_x = select(1.0, -1.0, seed.z > 0.5);
        let uv_sd = vec2<f32>(select(su, 1.0 - su, seed.z > 0.5), 1.0 - sv);
        let gdx = vec2<f32>(dot(dpx, right_dir) * flip_x / w_m, -dot(dpx, up_dir) / h_m);
        let gdy = vec2<f32>(dot(dpy, right_dir) * flip_x / w_m, -dot(dpy, up_dir) / h_m);
        let sd_t = cc0_tap(uv_sd, gdx, gdy, l_sd);
        let sd_mean = max(cc0_lmean(l_sd).w, 0.05);
        let sd_l = dot(sd_t.alb.rgb, CC0_LUMA) / sd_mean;
        tex_rel = mix(1.0, clamp(sd_l, 0.72, 1.24), (0.45 + 0.35 * seed.x) * keep);
        tex_rough = sd_t.rough;
        tex_metal = sd_t.metal;
        tex_ao = mix(1.0, clamp(sd_t.ao, 0.55, 1.0), 0.72 * keep);
        tex_n = vec2<f32>(sd_t.n.x * flip_x, sd_t.n.y) * (0.28 * keep);
    }

    // Exact shape-aware perimeter distance (handles rectangles, STOP octagons, crosswalk diamonds, school pentagons).
    let esdf = pr_aged_edge_sdf(pm, w_m, h_m, shape);
    let edge_m = esdf.x;
    let edge_dir = esdf.yz;
    let d_top = esdf.w;
    let fw_edge = max(abs(dot(dpm_dx, edge_dir)) + abs(dot(dpm_dy, edge_dir)), 1e-5);

    // Ground height above sidewalk for pedestrian reach-height urban history (< 3.0 m ONLY; never overhead blades).
    let h_gnd = select(select(2.2, 5.8, is_overhead), max(world.y - amb_plane(inst.pos.xz).z, 0.0), amb_on());
    let in_reach = !is_overhead && h_gnd < 3.0;

    // 1. Directional southwest coastal SF solar UV fading (upper + sun-facing surfaces chalk fastest;
    //    protects 100% of dark regulatory ink & keeps white regulatory plates crisp and luminous).
    let sun_face = clamp(dot(n_sign, normalize(vec3<f32>(-0.52, 0.36, 0.77))) * 0.5 + 0.5, 0.0, 1.0);
    let uv_grad = mix(0.22, 1.0, smoothstep(0.12, 0.98, sv)) * (0.42 + 0.58 * sun_face) * (0.36 + 0.64 * seed.x);
    let uv_var = 0.65 + 0.35 * st_noise(vec2<f32>(pm.x * 4.2 + seed.z * 9.0, pm.y * 5.6));
    let luma = dot((*s).albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
    let c_hi = max((*s).albedo.r, max((*s).albedo.g, (*s).albedo.b));
    let c_lo = min((*s).albedo.r, min((*s).albedo.g, (*s).albedo.b));
    let chroma_luma = max(luma, c_hi * 0.55);
    let ink_guard = smoothstep(0.038, 0.135, chroma_luma);
    // Bright white regulatory sheeting mask: preserves crisp white legibility (never muddy brown stains!).
    let is_white_field = smoothstep(0.24, 0.44, luma) * (1.0 - smoothstep(0.08, 0.22, c_hi - c_lo));
    let chalk = clamp(uv_grad * uv_var * 0.72, 0.0, 0.84);
    let red_dom = smoothstep(0.05, 0.22, (*s).albedo.r - max((*s).albedo.g, (*s).albedo.b));
    let yel_dom = smoothstep(0.06, 0.20, min((*s).albedo.r, (*s).albedo.g) - (*s).albedo.b);
    let grn_dom = smoothstep(0.03, 0.14, (*s).albedo.g - max((*s).albedo.r, (*s).albedo.b));
    var alb = (*s).albedo * mix(1.0, tex_rel, 0.42 + 0.58 * ink_guard);
    alb = mix(alb, mix(alb, vec3<f32>(0.48, 0.24, 0.23), 0.44), red_dom * chalk * 0.34);
    alb = mix(alb, mix(alb, vec3<f32>(0.52, 0.45, 0.25), 0.42), yel_dom * chalk * 0.30);
    alb = mix(alb, mix(alb, vec3<f32>(0.18, 0.26, 0.22), 0.36), grn_dom * chalk * 0.24);
    alb = mix(alb, vec3<f32>(min(1.0, luma * 0.92 + 0.075)), chalk * 0.14 * ink_guard);

    // 2. Intermittent perimeter laminate peel, chipped paint & brushed oxidized aluminum rim flash
    //    strictly inside the outer `1.5–4.5 cm` perimeter margin (protecting 100% of CA MUTCD
    //    regulatory legend/arrow/border ink!) + lower-edge coastal marine salt-spray haze.
    let peel_cap_m = clamp(min(w_m, h_m) * 0.062, 0.015, 0.042);
    let corner_d = max(min(pm.x, w_m - pm.x), min(pm.y, h_m - pm.y));
    let corner_bias = 1.0 - smoothstep(0.03, 0.16, corner_d);
    let en_macro = st_noise(pm * 6.8 + vec2<f32>(seed.z * 21.0, seed.w * 17.0));
    let en = st_noise(pm * 28.0 + vec2<f32>(seed.z * 19.0, seed.x * 7.0)) * 0.56
        + st_noise(pm * 82.0 + vec2<f32>(seed.y * 13.0, seed.w * 29.0)) * 0.44;
    // Strictly intermittent peel pockets (~20–32% of perimeter, concentrated at corners & impact edges).
    let pocket = smoothstep(0.64, 0.88, en_macro + corner_bias * 0.24 + seed.x * 0.12);
    let peel_depth = mix(0.0012, peel_cap_m, pocket) * (0.45 + 0.55 * smoothstep(0.24, 0.82, en));
    // Double-lock 100% of CA MUTCD regulatory legend/arrow/border ink against laminate peel.
    let ink_safe_outer = smoothstep(0.14, 0.42, ink_guard);
    let ink_safe_inner = smoothstep(0.36, 0.72, ink_guard);
    let peel_ink_guard = mix(ink_safe_outer, ink_safe_inner, smoothstep(0.006, 0.012, edge_m));
    let edge_active = smoothstep(0.18, 0.52, pocket);
    let edge_peel_raw = (1.0 - smoothstep(max(peel_depth - fw_edge * 0.70, 0.0004), peel_depth + fw_edge * 0.85, edge_m)) * edge_active;
    // Sparse chipped-paint nicks strictly inside the outer `1.5–4.5 cm` perimeter margin.
    let fleck_n = st_noise(pm * 96.0 + vec2<f32>(seed.y * 23.0, seed.z * 31.0));
    let rim_chip = smoothstep(0.86, 0.94, fleck_n)
        * (1.0 - smoothstep(peel_cap_m * 0.55, peel_cap_m, edge_m))
        * smoothstep(0.20, 0.68, pocket + corner_bias * 0.35 + seed.x * 0.18)
        * keep;
    let edge_peel = clamp(max(edge_peel_raw, rim_chip) * peel_ink_guard * (0.55 + 0.45 * keep), 0.0, 1.0);
    // Delicate micro-AO shadow lip + raised laminate step hugging ONLY the peeled border.
    let lip_aa = max(0.0018, fw_edge * 0.80);
    let peel_lip = smoothstep(peel_depth - lip_aa * 0.45, peel_depth + lip_aa * 0.20, edge_m)
        * (1.0 - smoothstep(peel_depth + lip_aa * 0.20, peel_depth + lip_aa * 1.85, edge_m))
        * edge_active * peel_ink_guard * keep;
    // Luminous brushed oxidized aluminum substrate exposed inside peeled chips (`metal 0.68–0.76`, `rough 0.34–0.44`).
    let al_brush = st_noise(vec2<f32>(pm.x * 24.0 + seed.z * 7.0, pm.y * 195.0)) * 0.60
        + st_noise(vec2<f32>(pm.x * 10.0, pm.y * 78.0 + 2.1)) * 0.40;
    let rim_ox = (1.0 - smoothstep(0.0, 0.0038 + fw_edge * 0.5, edge_m)) * smoothstep(0.56, 0.86, en) * 0.30;
    let brushed_al_col = vec3<f32>(0.68, 0.70, 0.72) * (0.88 + 0.20 * al_brush);
    let peel_col = mix(brushed_al_col, vec3<f32>(0.72, 0.73, 0.72), rim_ox);
    alb = mix(alb, peel_col, edge_peel * 0.90);
    alb = alb * (1.0 - 0.13 * peel_lip);

    // Lower-edge coastal marine salt-spray & road-mist haze (`0.26 -> 0.56` matte roughness lift, clean mineral sheen).
    let salt_n = st_noise(pm * 38.0 + vec2<f32>(seed.z * 23.0, 4.1)) * 0.62
        + st_noise(pm * 92.0 + vec2<f32>(seed.w * 17.0, seed.x * 11.0)) * 0.38;
    let lower_salt_h = 1.0 - smoothstep(0.03, 0.34, sv);
    let lower_salt = lower_salt_h * (0.48 + 0.52 * smoothstep(0.24, 0.78, salt_n))
        * (0.50 + 0.50 * seed.x) * select(1.0, 0.38, is_overhead);
    let salt_rim = (1.0 - smoothstep(0.006, 0.065, edge_m)) * smoothstep(0.46, 0.84, salt_n) * (0.24 + 0.38 * seed.x);
    alb = mix(alb, mix(alb, vec3<f32>(0.68, 0.70, 0.70), 0.16), clamp(lower_salt * 0.28 + salt_rim * 0.14, 0.0, 0.24) * ink_guard);

    // 3. Millimeter-exact steel bolt/washer positions: crisp galvanized washer rings & delicate
    //    amber-oxide weep trails right below top fasteners (clean white-plate discipline!).
    let bolt_e = min(0.0508, h_m * 0.22);
    let b1_pos = select(vec2<f32>(w_m * 0.50, h_m - bolt_e), vec2<f32>(w_m * 0.22, h_m * 0.90), is_overhead);
    let b2_pos = select(vec2<f32>(w_m * 0.50, bolt_e), vec2<f32>(w_m * 0.78, h_m * 0.90), is_overhead);
    let br1 = pr_aged_bolt_rust(pm, b1_pos, h_m, seed, keep, fw, true);
    let br2 = pr_aged_bolt_rust(pm, b2_pos, h_m, vec4<f32>(seed.x, seed.y * 0.82, fract(seed.z + 0.37), seed.w), keep, fw, is_overhead);
    let bolt_head = max(br1.x, br2.x);
    let bolt_wash = max(br1.w, br2.w);
    let rust = clamp(max(br1.y, br2.y), 0.0, 1.0);
    let bolt_craze = clamp(max(br1.z, br2.z), 0.0, 1.0);
    let rust_n = st_noise(pm * 56.0 + seed.z * 7.0);
    // Warm translucent amber-oxide weep trail (never heavy opaque muddy brown on white plates!).
    let rust_col = mix(vec3<f32>(0.42, 0.175, 0.048), vec3<f32>(0.24, 0.080, 0.022), rust_n);
    let rust_white_k = mix(1.0, 0.36, is_white_field);
    let rust_ink_k = mix(0.14, 1.0, ink_guard);
    let rust_vis = rust * rust_white_k;
    let rust_str = select(0.42, 0.58, paint_bolts) * rust_ink_k;
    alb = mix(alb, rust_col, rust_vis * rust_str);
    var washer_grad = vec2<f32>(0.0);
    if (paint_bolts) {
        let d_b1 = pm - b1_pos;
        let d_b2 = pm - b2_pos;
        let d_near = select(d_b2, d_b1, dot(d_b1, d_b1) <= dot(d_b2, d_b2));
        let r_near = max(length(d_near), 1e-4);
        let wash_amber = smoothstep(-0.002, 0.011, -d_near.y) * seed.y * 0.24;
        let wash_col = mix(vec3<f32>(0.58, 0.595, 0.61) * (0.90 + 0.16 * rust_n), rust_col, wash_amber);
        alb = mix(alb, wash_col, bolt_wash * 0.88);
        alb = mix(alb, mix(vec3<f32>(0.26, 0.265, 0.27), rust_col, seed.y * 0.42), bolt_head * 0.90);
        // Subtle radial washer outer rim bevel normal so fasteners catch directional daylight.
        let rim_bev = smoothstep(0.0115, 0.0148, r_near) * (1.0 - smoothstep(0.0148, 0.0168, r_near)) * keep;
        washer_grad = (d_near / r_near) * (rim_bev * 0.24);
    }

    // 4. Fine `0.8–1.8 mm` hairline retroreflective micro-crazing cracks + bolt-torque fractures
    //    (strictly `fwidth`-anti-aliased; localized to sun-baked upper zones, edge stress zones,
    //    and older instances — crisp specular break & normal lip relief without muddying typography).
    let cz = pr_aged_crazing(pm, dpm_dx, dpm_dy, seed);
    let craze_zone = clamp(
        (smoothstep(0.18, 0.88, sv) * 0.68 + (1.0 - smoothstep(0.012, 0.18, edge_m)) * 0.58 + 0.22)
            * smoothstep(0.16, 0.78, seed.x)
            * (0.58 + 0.42 * st_noise(pm * 4.8 + seed.zw * 9.0)),
        0.0,
        1.0,
    );
    let craze_alb_k = mix(1.0, 0.42, is_white_field);
    let craze_rgh_k = mix(1.0, 0.86, is_white_field);
    let craze = clamp(cz.x * craze_zone + bolt_craze * (0.55 + 0.45 * seed.x), 0.0, 1.0);
    // Crisp dust-filled hairline crevice on bright/yellow/white sheeting; pale stressed-acrylic craze on dark colored fields.
    let craze_col = mix(alb * 0.56 + vec3<f32>(0.135, 0.140, 0.132), alb * 0.56 + vec3<f32>(0.028, 0.027, 0.025), smoothstep(0.10, 0.34, luma));
    alb = mix(alb, craze_col, craze * 0.60 * craze_alb_k * (0.08 + 0.92 * ink_guard));

    // 5. Gravity-driven top-rim rain-drip soot (starts along true top border including diamond/octagon peaks,
    //    restrained on white regulatory plates) + occasional top-edge chalky bird-dropping smear.
    let drip_n = st_noise(vec2<f32>(pm.x * 28.0 + seed.z * 17.0, pm.y * 2.6)) * 0.62
        + st_noise(vec2<f32>(pm.x * 76.0 + seed.x * 11.0, pm.y * 6.2)) * 0.38;
    let top_drip = exp(-d_top / max(0.050 + 0.13 * seed.z, 0.032)) * smoothstep(0.32, 0.78, drip_n) * (0.42 + 0.58 * seed.x);
    let top_rim = (1.0 - smoothstep(0.0, 0.015 + fw * 0.5, d_top)) * (0.42 + 0.58 * drip_n);
    let grime = clamp(top_drip * 0.78 + top_rim * 0.42, 0.0, 1.0);
    let grime_white_k = mix(1.0, 0.44, is_white_field);
    alb = alb * mix(1.0, 0.62, grime * 0.56 * grime_white_k * mix(0.22, 1.0, ink_guard));

    var bird = 0.0;
    if (seed.w > 0.82) {
        let bx = mix(0.20, 0.80, fract(seed.z * 5.7 + 0.21)) * w_m;
        let dx_b = abs(pm.x - bx);
        let bw = mix(0.011, 0.004, clamp(d_top / 0.058, 0.0, 1.0));
        bird = (1.0 - smoothstep(bw * 0.4, bw * 1.25, dx_b)) * (1.0 - smoothstep(0.012, 0.060, d_top)) * (0.65 + 0.35 * keep);
        alb = mix(alb, vec3<f32>(0.68, 0.67, 0.62), bird * 0.74 * (0.25 + 0.75 * ink_guard));
    }

    // 6. Pedestrian reach-height urban history (< 3.0 m above sidewalk ONLY; never on overhead blades):
    //    lower-corner border sticker / translucent torn-tape adhesive outline + lower scuffing
    //    (strictly tucked to corner margin and ink-guarded so regulatory lettering stays 100% legible).
    var sticker = 0.0;
    var tape_res = 0.0;
    var sticker_lip = 0.0;
    var scuff = 0.0;
    if (in_reach) {
        if (seed.w < 0.30) {
            let side_r = fract(seed.z * 7.3) > 0.5;
            // Tuck strictly into the blank lower outer corner border margin so stickers never overlap text/glyphs.
            let sc_c = vec2<f32>(select(0.075, 0.925, side_r) * w_m, (0.055 + 0.025 * fract(seed.y * 5.1)) * h_m);
            let ang = (fract(seed.x * 11.3) - 0.5) * 0.22;
            let ca = cos(ang);
            let sa = sin(ang);
            let q = pm - sc_c;
            let qr = vec2<f32>(q.x * ca - q.y * sa, q.x * sa + q.y * ca);
            let half_s = vec2<f32>(min(0.020, w_m * 0.055), min(0.012, h_m * 0.040));
            let sd = max(abs(qr.x) - half_s.x, abs(qr.y) - half_s.y);
            let st_n = st_noise(qr * 85.0 + seed.z * 11.0);
            let is_tape_only = seed.w > 0.17 || is_white_field > 0.45;
            let strict_guard = smoothstep(0.35, 0.85, ink_guard);
            if (is_tape_only) {
                // Faded translucent tape/adhesive outline remnant (dust-trapped gummy perimeter).
                let rim_t = smoothstep(-0.007, -0.001, sd) * (1.0 - smoothstep(0.0, 0.004 + fw * 0.5, sd));
                let body_t = (1.0 - smoothstep(-0.002, 0.002 + fw * 0.5, sd)) * smoothstep(0.32, 0.78, st_n);
                tape_res = clamp(rim_t * 0.85 + body_t * 0.38, 0.0, 1.0) * (0.55 + 0.45 * keep) * strict_guard;
                alb = mix(alb, alb * 0.80 + vec3<f32>(0.10, 0.095, 0.085), tape_res * 0.56);
            } else {
                // Sun-bleached peeling corner sticker (strictly ink-guarded so zero legend ink is ever overlapped).
                sticker = (1.0 - smoothstep(-0.002, 0.003 + fw * 0.5, sd)) * (0.55 + 0.45 * keep) * strict_guard;
                sticker_lip = smoothstep(-0.007, 0.002, sd) * (1.0 - smoothstep(0.002, 0.006, sd)) * keep * strict_guard;
                let st_tint = select(vec3<f32>(0.62, 0.59, 0.52), vec3<f32>(0.54, 0.60, 0.62), fract(seed.z * 13.1) > 0.5);
                alb = mix(alb, st_tint * (0.88 + 0.18 * st_n), sticker * 0.82);
                alb = alb * (1.0 - 0.24 * sticker_lip);
            }
        }
        if (seed.x > 0.44 && sv < 0.36) {
            let sc_n = st_noise(vec2<f32>((pm.x + pm.y * 0.65) * 18.0 + seed.z * 17.0, (pm.y - pm.x * 0.35) * 44.0));
            scuff = smoothstep(0.60, 0.85, sc_n) * (1.0 - smoothstep(0.06, 0.34, sv)) * keep;
            alb = mix(alb, alb * 0.80 + vec3<f32>(0.05), scuff * 0.32 * (0.15 + 0.85 * ink_guard));
        }
    }

    // 7. Roughness-first PBR contrast:
    //    glossy intact retroreflective sheeting (`0.22–0.28`) with micro-prism shimmer
    //    vs chalked/dust-filled hairline crazing cracks (`0.74–0.84`), lower-edge coastal
    //    salt-spray lift (`0.26 -> 0.56`), brushed oxidized aluminum edge peel (`0.34–0.44`,
    //    `metal 0.68–0.76`), and matte amber-oxide bolt weep (`0.84–0.92`).
    let sheen_n = st_noise(pm * 6.8 + vec2<f32>(seed.z * 7.1, 2.3));
    let prism_r = (cz.w - 0.25) * 0.045 * (1.0 - chalk * 0.65);
    var rough = select(mix(0.22, 0.28, sheen_n), mix(0.26, 0.34, sheen_n), is_overhead && fa < 1.0) + prism_r;
    // Patchy UV chalking preserves glossy `0.22–0.28` intact islands beside matte chalked patches.
    if (tex_rough >= 0.0) {
        rough = mix(rough, clamp(tex_rough, 0.18, 0.90), (0.38 + 0.32 * seed.x) * keep);
    }
    let chalk_patch = smoothstep(0.32, 0.86, uv_var) * chalk;
    rough = mix(rough, mix(0.56, 0.72, sheen_n), chalk_patch * 0.58);
    // Lower-edge coastal salt-spray matte roughness lift (`0.26 -> 0.56`).
    rough = mix(rough, max(rough, mix(0.50, 0.58, salt_n)), lower_salt * 0.90);
    rough = min(0.95, rough + 0.14 * salt_rim);
    rough = mix(rough, mix(0.46, 0.64, drip_n), grime * 0.68 * grime_white_k);
    rough = mix(rough, 0.72, scuff * 0.65);
    // Strong roughness jump inside chalked/dust-filled hairline crazing cracks (`0.74–0.84`)!
    let craze_r_mask = clamp((craze * 1.20 + length(cz.yz) * craze_zone * 0.50) * craze_rgh_k * (0.42 + 0.58 * ink_guard), 0.0, 1.0);
    rough = mix(rough, mix(0.74, 0.84, sheen_n), craze_r_mask * 0.96);
    rough = mix(rough, 0.44, tape_res * 0.65);
    // Brushed oxidized aluminum rim flash inside intermittent peeled pockets (`rough 0.34–0.44`).
    let peel_rough = mix(mix(0.34, 0.44, 1.0 - al_brush), 0.78, rim_ox);
    rough = mix(rough, peel_rough, edge_peel * 0.94);
    rough = mix(rough, mix(0.84, 0.92, rust_n), rust_vis * 0.88);
    rough = mix(rough, 0.86, max(sticker, bird) * 0.90);
    if (paint_bolts) {
        rough = mix(rough, mix(0.36, 0.54, seed.y * 0.55), bolt_wash * 0.92);
        rough = mix(rough, mix(0.40, 0.78, seed.y * 0.65), bolt_head * 0.90);
    }
    rough = mix(rough, min(rough, 0.22), wet * 0.56 * (1.0 - clamp(max(rust_vis, rim_ox) + craze * 0.55, 0.0, 1.0)));
    rough = sqrt(min(rough * rough + min(0.42 * pr_dn, 0.16), 0.94));

    var metal = mix(0.04, 0.82, clamp(tex_metal * keep * ink_guard, 0.0, 1.0));
    let peel_metal = mix(0.68, 0.76, al_brush) * (1.0 - rim_ox * 0.65);
    metal = mix(metal, peel_metal, edge_peel);
    if (paint_bolts) {
        metal = mix(metal, mix(0.68, 0.38, seed.y * 0.50), bolt_wash);
        metal = mix(metal, mix(0.60, 0.16, seed.y * 0.70), bolt_head);
    }
    metal = metal * (1.0 - clamp(rust_vis * 1.15 + grime * 0.45 * (1.0 - edge_peel) + sticker + bird + craze * 0.60 * (1.0 - edge_peel), 0.0, 1.0));

    // 8. Tangent-space micro-bump normal relief:
    //    embossed aluminum border bead, crisp peeled-laminate step lip, analytic Voronoi hairline
    //    crazing crack lips, galvanized washer bevel, rust pitting, and subtle sheet oil-canning.
    let oil_can = (su - 0.5) * 0.020 * (seed.x - 0.35) + (sv - 0.5) * 0.013 * (seed.y - 0.5);
    // Embossed perimeter border bead (~1.4..2.4 cm inside true sign silhouette; raised ridge).
    let has_emboss = select(0.0, 1.0, min(w_m, h_m) > 0.22);
    let bead_d = (edge_m - 0.018) / 0.0055;
    let bead_slope = clamp(-bead_d, -1.0, 1.0) * exp(-bead_d * bead_d * 1.6) * 0.13 * has_emboss * keep;
    let peel_slope = (peel_lip * 0.24) + (sticker_lip * 0.16);
    let pit_n = (st_noise(pm * 88.0 + seed.zz * 9.0) - 0.5) * (rust_vis * 0.16 + rim_ox * 0.10) * keep;
    let brush_n = (al_brush - 0.5) * 0.06 * edge_peel * keep;
    let craze_bump = cz.yz * (craze_zone * craze_rgh_k * 0.65 * (0.28 + 0.72 * ink_guard));
    let grad_2d = edge_dir * (bead_slope + peel_slope)
        + craze_bump
        + tex_n
        + washer_grad
        + vec2<f32>(oil_can + pit_n + brush_n, oil_can * 0.6 - pit_n * 0.8);
    let nb = normalize((*s).n + right_dir * grad_2d.x + up_dir * grad_2d.y);
    if (all(nb == nb)) {
        (*s).n = nb;
    }

    (*s).albedo = alb;
    (*s).rough = rough;
    (*s).metal = metal;
    (*s).ao = (*s).ao * tex_ao * (1.0 - 0.22 * top_rim * grime_white_k - 0.22 * peel_lip - 0.22 * select(0.0, bolt_head, paint_bolts) - 0.10 * rust_vis - 0.24 * craze * craze_rgh_k);

    // 9. Night retroreflection attenuated inversely by wear, crazing, edge peel, rust, chalk & grime
    //    (headlights & streetlamps reveal aged patches cleanly against glowing intact sheeting).
    let retro_viewer = paint_bolts && fa < 1.0 && (pr.mode.z & PR_F_RETRO_VIEWER) != 0u;
    // (`--true-sources`) sheeting only returns a lamp that reaches it: no kick of its own
    if (TRUE_SOURCES) {
        let wear_r = clamp(edge_peel * 0.96 + rust_vis * 1.10 + grime * 0.75 + chalk_patch * 0.52 + craze * 0.88 + max(sticker, bird) * 0.95 + scuff * 0.42, 0.0, 1.0);
        sky_retro = vec4<f32>(clamp(alb / 0.75, vec3<f32>(0.0), vec3<f32>(1.0)) * (1.0 - clamp(wear_r * 0.90, 0.0, 0.93)), 1.0);
    }
    if (!TRUE_SOURCES && skyu.night.x > 0.05 && !retro_viewer) {
        let wear_tot = clamp(
            edge_peel * 0.96 + rust_vis * 1.10 + grime * 0.75 + chalk_patch * 0.52 + craze * 0.88
                + lower_salt * 0.34 + max(sticker, bird) * 0.95 + tape_res * 0.52 + scuff * 0.42,
            0.0,
            1.0,
        );
        let intact_retro = 1.0 - clamp(wear_tot * 0.90, 0.0, 0.93);
        let cam_dist = distance(world, frame.cam_pos.xyz);
        let ndv = max(dot(n_sign, v), 0.0);
        let micro_prism = pow(ndv, 4.2) * smoothstep(68.0, 5.0, cam_dist);
        let street_kick = pow(ndv, 1.8) * smoothstep(42.0, 3.0, cam_dist) * 0.16;
        let retro_gain = (micro_prism * 0.32 + street_kick) * intact_retro * skyu.night.x / max(lk_practical_gain(), 1e-4);
        (*emissive) = vec4<f32>((*emissive).rgb + alb * retro_gain, (*emissive).w);
    }
}

fn pr_aged_sign_back(
    s: ptr<function, Surface>,
    inst: PrInstance,
    su: f32,
    sv: f32,
    w_m: f32,
    h_m: f32,
    right_dir: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    pr_dn: f32,
    is_overhead: bool,
    shape: u32,
    wear_tier: u32,
    seed_pos: vec3<f32>,
    seed_var: u32,
) {
    let pm = vec2<f32>(su * w_m, sv * h_m);
    let fw = max(length(dpx), length(dpy));
    let keep = 1.0 - smoothstep(0.0045, 0.045, fw);
    let raw_seed = pr_aged_seed(seed_pos, seed_var, inst.model);
    // Align per-instance shader age & rust subtly with 3D GLB wear tier (`0=aged`, `1=rusty`, `2=battered`)
    // while keeping every sign uniquely seeded by its world position (never clone twins).
    let age_boost = select(select(0.0, 0.14, wear_tier == 1u), 0.24, wear_tier == 2u);
    let rust_boost = select(select(0.0, 0.20, wear_tier == 1u), 0.10, wear_tier == 2u);
    let seed = vec4<f32>(clamp(raw_seed.x + age_boost, 0.18, 1.0), clamp(raw_seed.y + rust_boost, 0.18, 1.0), raw_seed.z, raw_seed.w);
    let wet = select(0.0, smoothstep(0.05, 0.50, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
    let esdf = pr_aged_edge_sdf(pm, w_m, h_m, shape);
    let edge_m = esdf.x;
    let d_top = esdf.w;

    // Weathered galvanized/mill-finish sign back: fine directional mill brushing, subtle crystalline
    // zinc spangle facets, and gravity-streaked / edge-anchored coastal oxidation (ZERO round
    // camouflage blobs!), keeping crisp differential roughness (`0.38` intact vs `0.82` oxidized).
// sf:AGED_SIGNS&BRUSHED_METAL+
    // Keep the mean substrate here. Add the mill finish once, through the
    // remaining metal coverage after oxidation, stickers and fasteners.
    let brush = 0.5;
// sf:AGED_SIGNS&!BRUSHED_METAL+
    let brush = st_noise(vec2<f32>(pm.x * 20.0 + seed.z * 7.0, pm.y * 220.0)) * 0.58
        + st_noise(vec2<f32>(pm.x * 8.0 + seed.x * 5.0, pm.y * 85.0)) * 0.42;
// sf:AGED_SIGNS+
    let sp_uv = pm * 78.0 + vec2<f32>(seed.z * 13.0, seed.w * 19.0);
    let sp_w = (vec2<f32>(st_noise(sp_uv * 0.45), st_noise(sp_uv * 0.45 + vec2<f32>(7.3, 4.1))) - vec2<f32>(0.5)) * 0.75;
    let sp_p = sp_uv + sp_w;
    let sp_rot = vec2<f32>(sp_p.x * 0.7071 - sp_p.y * 0.7071, sp_p.x * 0.7071 + sp_p.y * 0.7071);
    let sp_k = 1.0 - smoothstep(0.0024, 0.018, fw);
    let spangle = mix(0.5, mix(pr_aged_hash(floor(sp_p)), pr_aged_hash(floor(sp_rot)), 0.48), sp_k * 0.70);
    // Anisotropic vertical weather-wash + gentle broad patina drift (never 5 cm spotted blobs!).
    let fine_patina = st_noise(vec2<f32>(pm.x * 30.0 + seed.z * 13.0, pm.y * 3.4 + seed.y * 9.0)) * 0.58
        + st_noise(vec2<f32>(pm.x * 3.2 + seed.x * 19.0, pm.y * 3.8 + 3.7)) * 0.42;
    let top_wash = exp(-d_top / max(0.14 + 0.22 * seed.x, 0.08));
    let ox = clamp((smoothstep(0.46, 0.86, fine_patina) * (0.28 + 0.44 * top_wash)) * (0.45 + 0.55 * seed.x), 0.0, 1.0);
    let edge_ox = (1.0 - smoothstep(0.002, 0.022 + fw * 0.5, edge_m)) * (0.5 + 0.5 * keep);

    let mill_al = vec3<f32>(0.52, 0.54, 0.56) * (0.93 + 0.11 * brush) * (0.95 + 0.10 * spangle) * (0.96 + 0.08 * seed.x);
    var alb = mix(mill_al, vec3<f32>(0.46, 0.47, 0.475), ox * 0.48);
    alb = mix(alb, vec3<f32>(0.57, 0.58, 0.575), edge_ox * 0.34);
    var metal = mix(mix(0.66, 0.74, spangle), 0.34, ox * 0.80);
    var rough = mix(mix(0.36, 0.41, 1.0 - brush * 0.55 - spangle * 0.45), 0.82, ox * 0.86);
    rough = mix(rough, 0.82, edge_ox * 0.72);
    metal = mix(metal, 0.26, edge_ox * 0.70);

    // Mounting channel / post bracket shadow & subtle punched fastener-slot oxidation along the channel seam.
    let chan_d = select(abs(pm.x - w_m * 0.50), abs(pm.y - h_m * 0.50), is_overhead);
    let chan_hw = select(0.036, 0.042, is_overhead);
    let chan_sh = (1.0 - smoothstep(chan_hw * 0.55, chan_hw * 1.45, chan_d)) * 0.24;
    let chan_seam = smoothstep(chan_hw * 0.65, chan_hw * 1.0, chan_d) * (1.0 - smoothstep(chan_hw * 1.0, chan_hw * 1.55, chan_d));
    let slot_coord = select(pm.y, pm.x, is_overhead);
    let slot_dy = (fract(slot_coord / 0.0508 + 0.5) - 0.5) * 0.0508;
    let slot_band = (1.0 - smoothstep(0.004, 0.014, chan_d)) * (1.0 - smoothstep(0.004, 0.011 + fw * 0.8, abs(slot_dy))) * keep;
    let slot_ox = clamp((chan_seam * 0.52 + slot_band * 0.72) * (0.38 + 0.62 * fine_patina) * (0.45 + 0.55 * seed.y), 0.0, 1.0);
    alb = alb * (1.0 - chan_sh);
    alb = mix(alb, vec3<f32>(0.30, 0.165, 0.078), slot_ox * 0.46);
    rough = mix(rough, 0.82, slot_ox * 0.84);
    metal = metal * (1.0 - slot_ox * 0.76);
    (*s).ao = (*s).ao * (1.0 - chan_sh * 0.82 - slot_band * 0.18);

    // Millimeter-exact steel bolt/clamp hardware + subtle downward amber-oxide weep trails.
    let bolt_e = min(0.0508, h_m * 0.22);
    let b1_pos = select(vec2<f32>(w_m * 0.50, h_m - bolt_e), vec2<f32>(w_m * 0.22, h_m * 0.90), is_overhead);
    let b2_pos = select(vec2<f32>(w_m * 0.50, bolt_e), vec2<f32>(w_m * 0.78, h_m * 0.90), is_overhead);
    let br1 = pr_aged_bolt_rust(pm, b1_pos, h_m, vec4<f32>(seed.x, seed.y * 0.95, fract(seed.z + 0.17), seed.w), keep, fw, true);
    let br2 = pr_aged_bolt_rust(pm, b2_pos, h_m, vec4<f32>(seed.x, seed.y * 0.80, fract(seed.z + 0.61), seed.w), keep, fw, is_overhead);
    let bolt_head = max(br1.x, br2.x);
    let bolt_wash = max(br1.w, br2.w);
    let rust = clamp(max(br1.y, br2.y), 0.0, 1.0);
    alb = mix(alb, vec3<f32>(0.30, 0.115, 0.036), rust * 0.70);
    alb = mix(alb, vec3<f32>(0.54, 0.55, 0.56), bolt_wash * 0.76);
    alb = mix(alb, vec3<f32>(0.22, 0.22, 0.22), bolt_head * 0.82);
    rough = mix(rough, 0.84, rust * 0.88);
    metal = metal * (1.0 - clamp(rust * 1.15, 0.0, 1.0));

    // Top-rim rain-drip soot tapering downward.
    let drip_n = st_noise(vec2<f32>(pm.x * 24.0 + seed.z * 11.0, pm.y * 2.4));
    let grime = exp(-d_top / max(0.06 + 0.14 * seed.z, 0.04)) * smoothstep(0.32, 0.76, drip_n) * (0.45 + 0.55 * seed.x);
    alb = alb * (1.0 - 0.30 * grime);
    rough = mix(rough, 0.68, grime * 0.65);

    // Faded city property / SFMTA asset inspection barcode decal on ~55% of sign backs
    // (placed safely inside diamond/octagon diagonal borders so it never clips off the silhouette).
    if (fract(seed.w * 3.7 + 0.19) < 0.55) {
        let side_r = fract(seed.x * 9.1) > 0.5;
        let dx_f = select(select(0.24, 0.76, side_r), select(0.37, 0.63, side_r), shape == 2u);
        let dy_f = select(0.24, 0.37, shape == 2u);
        let dc = vec2<f32>(dx_f * w_m, dy_f * h_m);
        let q = pm - dc;
        let hs = vec2<f32>(min(0.045, w_m * 0.14), min(0.024, h_m * 0.08));
        let sd = max(abs(q.x) - hs.x, abs(q.y) - hs.y);
        let decal = (1.0 - smoothstep(-0.002, 0.003 + fw * 0.5, sd)) * smoothstep(0.006, 0.014, edge_m) * (0.5 + 0.5 * keep);
        let bars = step(0.45, st_noise(vec2<f32>(q.x * 260.0 + seed.z * 7.0, floor(q.y * 120.0))));
        let print_band = smoothstep(-hs.y * 0.6, -hs.y * 0.2, q.y) * (1.0 - smoothstep(hs.y * 0.25, hs.y * 0.65, q.y));
        let decal_col = vec3<f32>(0.60, 0.58, 0.51) * mix(1.0, 0.36, bars * print_band * 0.65 * keep);
        alb = mix(alb, decal_col, decal * 0.86);
        rough = mix(rough, 0.86, decal * 0.90);
        metal = mix(metal, 0.0, decal);
    }

    // Subtle horizontal mill-brush & crystalline zinc spangle micro-normal perturbation.
    let nb = normalize((*s).n + right_dir * ((brush - 0.5) * 0.06 * keep + (spangle - 0.5) * 0.045 * sp_k) + vec3<f32>(0.0, (fine_patina - 0.5) * 0.05 * keep, 0.0));
    if (all(nb == nb)) {
        (*s).n = nb;
    }

    rough = mix(rough, min(rough, 0.30), wet * 0.45 * (1.0 - rust));
    (*s).albedo = alb;
    (*s).metal = metal;
    (*s).rough = sqrt(min(rough * rough + min(0.46 * pr_dn, 0.18), 0.94));
// sf:AGED_SIGNS&BRUSHED_METAL+
    (*s).metal = metal * (1. - bolt_head);
    brushed_finish(s, pm.yx + seed.zw, fw, vec3f(0,1,0));
    (*s).metal = metal;
// sf:AGED_SIGNS+
}

// Weathered 3D sign hardware (galvanized button-head steel bolts, washer rings, cast-aluminum saddle
// brackets, stainless post straps, and sheared aluminum plate rims) — eliminates black `metal=1.0` artifacts.
fn pr_aged_sign_hardware(
    s: ptr<function, Surface>,
    inst: PrInstance,
    world: vec3<f32>,
    pr_dn: f32,
    is_front_bolt: bool,
    is_nylon: bool,
) {
    let seed = pr_aged_seed(inst.pos, inst.variant, inst.model);
    let wet = select(0.0, smoothstep(0.05, 0.50, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
    // Isotropic 3D micro-grain (never 1D diagonal striping on angled brackets or rims!).
    let n = pr_noise3(world * 36.0 + vec3<f32>(seed.z * 9.0, seed.x * 5.0, seed.w * 11.0)) * 0.62
        + pr_noise3(world * 96.0 + vec3<f32>(seed.y * 7.0, 3.1, seed.z * 13.0)) * 0.38;
    if (is_nylon) {
        // Crisp galvanized/nylon washer ring with restrained amber-oxide rim patina.
        let stain = clamp(seed.y * (0.28 + 0.58 * n), 0.0, 1.0);
        let wash = vec3<f32>(0.60, 0.60, 0.57) * (0.91 + 0.14 * n);
        (*s).albedo = mix(wash, vec3<f32>(0.38, 0.18, 0.068), stain * 0.34);
        (*s).metal = mix(0.30, 0.0, stain);
        let r = mix(0.44, 0.78, stain);
        (*s).rough = sqrt(min(r * r + min(0.42 * pr_dn, 0.16), 0.94));
    } else if (is_front_bolt) {
        let r_amt = clamp(seed.y * (0.36 + 0.52 * n), 0.0, 1.0);
        let steel = vec3<f32>(0.48, 0.495, 0.51) * (0.88 + 0.20 * n);
        let rust_c = vec3<f32>(0.30, 0.11, 0.032);
        (*s).albedo = mix(steel, rust_c, r_amt * 0.58);
        (*s).metal = mix(0.66, 0.16, r_amt);
        let r = mix(0.38, 0.82, r_amt);
        (*s).rough = sqrt(min(r * r + min(0.45 * pr_dn, 0.18), 0.95));
    } else {
        let ox = smoothstep(0.36, 0.82, n) * (0.28 + 0.42 * seed.x);
        let r_crev = smoothstep(0.66, 0.92, n) * seed.y * 0.30;
        var alb = mix(vec3<f32>(0.48, 0.495, 0.51) * (0.92 + 0.14 * n), vec3<f32>(0.38, 0.39, 0.40), ox * 0.42);
        alb = mix(alb, vec3<f32>(0.28, 0.11, 0.036), r_crev);
        var r = mix(0.38, 0.82, ox);
        r = mix(r, 0.86, r_crev);
        r = mix(r, min(r, 0.28), wet * 0.42 * (1.0 - r_crev));
        (*s).albedo = alb;
        (*s).metal = mix(0.64, 0.26, ox) * (1.0 - r_crev);
        (*s).rough = sqrt(min(r * r + min(0.48 * pr_dn, 0.20), 0.95));
    }
}

fn pr_aged_sign_post(
    s: ptr<function, Surface>,
    inst: PrInstance,
    local: vec3<f32>,
    world: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    pr_dn: f32,
) {
    let h_p = max(local.y * inst.scale.y, 0.0);
    let ang = atan2(local.z, select(local.x, 1e-5, abs(local.x) + abs(local.z) < 1e-5));
    let fw = max(length(dpx), length(dpy));
    let seed = pr_aged_seed(inst.pos, 0u, inst.model);
    let wet = select(0.0, smoothstep(0.05, 0.50, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));

    // Preserve painted colored bands on transit poles (e.g. yellow Muni stop band on `BusStopFlag`).
    let c_max = max((*s).albedo.r, max((*s).albedo.g, (*s).albedo.b));
    let c_min = min((*s).albedo.r, min((*s).albedo.g, (*s).albedo.b));
    let is_painted_band = (c_max - c_min) > 0.08;

    // Hot-dip galvanized steel crystalline brushed zinc-spangle variation (`0.38` intact vs `0.82` oxidized).
    let post_circ = ang * 0.032;
    let sp_uv = vec2<f32>(post_circ * 82.0 + seed.z * 11.0, h_p * 82.0 + seed.x * 7.0);
    let sp_w = (vec2<f32>(st_noise(sp_uv * 0.5), st_noise(sp_uv * 0.5 + vec2<f32>(5.3, 8.7))) - vec2<f32>(0.5)) * 0.72;
    let sp_p = sp_uv + sp_w;
    let sp_rot = vec2<f32>(sp_p.x * 0.7071 - sp_p.y * 0.7071, sp_p.x * 0.7071 + sp_p.y * 0.7071);
    let sp_k = 1.0 - smoothstep(0.0024, 0.018, fw);
    let spangle = mix(0.5, mix(pr_aged_hash(floor(sp_p)), pr_aged_hash(floor(sp_rot)), 0.48), sp_k * 0.82);
    let brush_p = st_noise(vec2<f32>(ang * 14.0 + seed.z * 7.0, h_p * 3.5 + seed.x * 5.0)) * 0.62
        + st_noise(vec2<f32>(ang * 28.0, h_p * 26.0 + 3.1)) * 0.38;
    let ox = smoothstep(0.40, 0.80, st_noise(vec2<f32>(ang * 3.8 + seed.y * 5.0, h_p * 2.4)));
    var alb = select(
        mix(vec3<f32>(0.44, 0.455, 0.47) * (0.88 + 0.16 * brush_p) * (0.90 + 0.20 * spangle), vec3<f32>(0.34, 0.35, 0.355), ox * 0.52),
        (*s).albedo * (0.88 + 0.16 * brush_p) + vec3<f32>(0.03) * ox,
        is_painted_band,
    );
    var metal = select(mix(mix(0.64, 0.74, spangle), 0.24, ox * 0.80), 0.04, is_painted_band);
    var rough = select(mix(mix(0.36, 0.42, 1.0 - spangle * 0.62 - brush_p * 0.38), 0.82, ox * 0.86), mix(0.40, 0.78, ox), is_painted_band);

    // Subtle punched 2-inch (`5.08 cm`) perforated square-tube / U-channel fastener slots & slot-rim oxidation (`fwidth`-AA).
    let slot_k = 1.0 - smoothstep(0.0018, 0.011, fw);
    var slot_hole = 0.0;
    if (!is_painted_band && slot_k > 0.005 && h_p > 0.20) {
        let face_u = (fract(ang / 1.5707963 + 0.5) - 0.5) * 1.5707963 * 0.032;
        let slot_dy = (fract(h_p / 0.0508 + 0.5) - 0.5) * 0.0508;
        let slot_r = length(vec2<f32>(face_u, slot_dy * 0.85));
        let aa_s = max(fw * 0.85, 0.0008);
        slot_hole = (1.0 - smoothstep(0.0036 - aa_s * 0.5, 0.0044 + aa_s, slot_r)) * slot_k;
        let rim_ox = smoothstep(0.0032, 0.0052, slot_r) * (1.0 - smoothstep(0.0065, 0.0115 + aa_s, slot_r));
        let weep_ox = (1.0 - smoothstep(0.0025, 0.0075, abs(face_u)))
            * smoothstep(-0.001, 0.003, -slot_dy) * exp(-max(-slot_dy, 0.0) * 65.0);
        let slot_ox = clamp((rim_ox * 0.85 + weep_ox * 0.55) * (0.40 + 0.60 * seed.y) * (0.65 + 0.35 * brush_p), 0.0, 1.0) * slot_k;
        alb = mix(alb, vec3<f32>(0.26, 0.145, 0.070), slot_ox * 0.54);
        alb = mix(alb, vec3<f32>(0.055, 0.056, 0.058), slot_hole * 0.84);
        rough = mix(rough, 0.82, clamp(slot_ox * 0.86 + slot_hole * 0.90, 0.0, 1.0));
        metal = metal * (1.0 - clamp(slot_ox * 0.78 + slot_hole * 0.95, 0.0, 1.0));
    }

    // Subtle reach-height faded tape/sticker wrap band on ~28% of street sign posts (`0.95..1.65 m`).
    if (!is_painted_band && seed.w < 0.28) {
        let sy = mix(1.02, 1.56, fract(seed.z * 7.1));
        let dy = abs(h_p - sy);
        let wrap = (1.0 - smoothstep(0.022, 0.036, dy)) * smoothstep(0.28, 0.72, brush_p);
        alb = mix(alb, vec3<f32>(0.56, 0.54, 0.48), wrap * 0.62);
        rough = mix(rough, 0.84, wrap * 0.85);
        metal = metal * (1.0 - wrap * 0.90);
    }

    // Lower curb/sidewalk splash-zone grime & fine base iron-rust freckling (`0..0.58 m`) + socket contact AO (`0..0.10 m`).
    let splash = (1.0 - smoothstep(0.02, 0.58, h_p)) * (0.55 + 0.45 * brush_p);
    let collar_ao = 1.0 - smoothstep(0.0, 0.10, h_p);
    let base_rust = smoothstep(0.46, 0.80, brush_p * 0.6 + ox * 0.4) * (1.0 - smoothstep(0.0, 0.44, h_p)) * (0.45 + 0.55 * seed.y);
    alb = mix(alb, vec3<f32>(0.16, 0.155, 0.145), splash * 0.54);
    alb = mix(alb, vec3<f32>(0.26, 0.098, 0.034), base_rust * 0.68);
    rough = mix(rough, 0.84, clamp(splash * 0.75 + base_rust * 0.92, 0.0, 1.0));
    metal = metal * (1.0 - clamp(splash * 0.70 + base_rust * 0.95, 0.0, 1.0));
    rough = mix(rough, min(rough, 0.26), wet * 0.48 * (1.0 - base_rust));

    (*s).albedo = alb;
    (*s).metal = metal;
    (*s).rough = sqrt(min(rough * rough + min(0.50 * pr_dn, 0.20), 0.94));
    (*s).ao = (*s).ao * (1.0 - 0.52 * collar_ao - 0.18 * splash - 0.45 * slot_hole);
}
// sf:end

// sf:PALACE_GARDEN+
// Keep the card's veins, gradients and canopy occlusion. Mown blades
// show pale yellow-green tips, woody foliage a deeper olive. Mask out
// cured straw, blossom and autumn reds before adjusting reflectance.
fn pr_garden_colour(c: vec3<f32>, grass: bool) -> vec3<f32> {
    let green = smoothstep(0.04, 0.40, (c.g - max(c.b, 0.83 * c.r)) / max(c.g, 0.012));
    let olive = select(vec3<f32>(0.64, 0.60, 0.059), vec3<f32>(0.85, 1.09, 0.33), grass);
    return mix(c, c.g * olive, green * select(0.67, 0.47, grass));
}
// sf:end
// sf:SMOOTH_UV_ALL+
fn geom_scan_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, dl: i32, ml: i32, mean_r: f32, mean_ao: f32) -> GeomScanTap {
    if (CC0_DETAIL_BASE >= 0) {
        let dn = textureSampleGrad(cc0_dnormal, cc0_samp, uv, dl, gx, gy).xy * 2.0 - 1.0;
        let r = textureSampleGrad(cc0_drhm, cc0_samp, uv, dl, gx, gy);
        return GeomScanTap(dn, r.x - 0.5, r.y, r.z);
    }
// sf:SMOOTH_UV_ALL&VIRTUAL_TEXTURES+
    if (vt_layer(ml)) {
        // Both maps have the same footprint. Walk and vote only once.
        let pair = vt_pair(ml, uv, vt_filter(gx, gy));
        let n = vt_map(cc0_normal, pair).xy * 2.0 - 1.0;
        let maps = vt_map(cc0_rhm, pair);
        return GeomScanTap(n, clamp(maps.x - mean_r, -0.45, 0.45),
            clamp(maps.y / max(mean_ao, 0.25), 0.55, 1.05), maps.z);
    }
// sf:SMOOTH_UV_ALL+
    let dn = cc0_sample_normal(uv, ml, gx, gy).xy * 2.0 - 1.0;
    let r = cc0_sample_rhm(uv, ml, gx, gy);
    let dr = clamp(r.x - mean_r, -0.45, 0.45);
    let ao = clamp(r.y / max(mean_ao, 0.25), 0.55, 1.05);
    return GeomScanTap(dn, dr, ao, r.z);
}

// Height-weighted 3-axis triplanar sampler over real scanned CC0 micro-detail:
// prefers 1K high-pass `cc0_dnormal`/`cc0_drhm` (`CC0_DETAIL_BASE + 0..7`) when `--detail-layer`
// is on, else taps the corresponding 4K/2K material maps through their backing store.
// Uses explicit `textureSampleGrad` derivatives & footprint/distance fade for zero aliasing.
fn geom_scanned_triplanar_detail(
    p: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ng: vec3<f32>,
    fw: f32,
    dist: f32,
    metal: f32,
    rough: f32,
    is_prop: bool,
    surface_tag: u32,
) -> GeomScanDetail {
    let fade = (1.0 - smoothstep(0.014, 0.075, fw)) * (1.0 - smoothstep(32.0, 82.0, dist));
    if (fade <= 0.005 || !cc0_on(CC0_RUN_ON)) {
        return GeomScanDetail(vec3<f32>(0.0), 0.0, 1.0, 0.0);
    }
    let is_metal_or_coat = metal >= 0.12 || rough < 0.72;
    var slot = select(0, 6, is_metal_or_coat);
    var ml = select(CC0_L_WHITE_STUCCO, CC0_L_BLUE_METAL_PLATE, is_metal_or_coat);
    if (surface_tag == PR_TAG_PAINTED_METAL || surface_tag == PR_TAG_BARE_METAL || surface_tag == PR_TAG_CAST_IRON
        || surface_tag == PR_TAG_BRONZE_COPPER || surface_tag == PR_TAG_RUSTED_METAL) {
        slot = 6;
        ml = CC0_L_BLUE_METAL_PLATE;
    } else if (surface_tag == PR_TAG_WOOD) {
        slot = 5;
        ml = CC0_L_PLANKS010;
    } else if (surface_tag == PR_TAG_BRICK) {
        slot = 4;
        ml = CC0_L_RED_BRICKS_04;
    } else if (surface_tag == PR_TAG_STONE_CONCRETE) {
        slot = 0;
        ml = CC0_L_CONCRETE_WALL_008;
    } else if (surface_tag == PR_TAG_STUCCO_PLASTER || surface_tag == PR_TAG_FABRIC) {
        slot = 2;
        ml = CC0_L_WHITE_STUCCO;
    } else if (surface_tag == PR_TAG_SOIL_MULCH) {
        slot = 7;
        ml = CC0_L_PARK_DIRT;
    } else if (surface_tag == PR_TAG_RUBBER_PLASTIC) {
        slot = 0;
        ml = CC0_L_CONCRETE_WALL_008;
    }
    let dl = CC0_DETAIL_BASE + slot;
    var sc = select(2.0, 3.2, is_prop);
    var mean_r = 0.5;
    var mean_ao = 1.0;
    if (CC0_DETAIL_BASE < 0) {
        let misc = cc0_lmisc(ml);
        mean_r = misc.x;
        mean_ao = misc.y;
        sc = clamp(max(cc0_linv(ml).x, 0.25) * select(1.4, 2.4, is_prop), 0.6, 3.6);
    }
    let an = abs(ng);
    var w0 = an * an * an * an;
    w0 = w0 / max(w0.x + w0.y + w0.z, 1e-5);
    var tx = GeomScanTap(vec2<f32>(0.0), 0.0, 1.0, 0.5);
    var ty = tx;
    var tz = tx;
    if (w0.x > 0.02) {
        tx = geom_scan_tap(vec2<f32>(p.z, -p.y) * sc, vec2<f32>(dpx.z, -dpx.y) * sc, vec2<f32>(dpy.z, -dpy.y) * sc, dl, ml, mean_r, mean_ao);
    }
    if (w0.y > 0.02) {
        ty = geom_scan_tap(vec2<f32>(p.x, p.z) * sc, vec2<f32>(dpx.x, dpx.z) * sc, vec2<f32>(dpy.x, dpy.z) * sc, dl, ml, mean_r, mean_ao);
    }
    if (w0.z > 0.02) {
        tz = geom_scan_tap(vec2<f32>(p.x, -p.y) * sc, vec2<f32>(dpx.x, -dpx.y) * sc, vec2<f32>(dpy.x, -dpy.y) * sc, dl, ml, mean_r, mean_ao);
    }
    let h_tri = vec3<f32>(tx.h, ty.h, tz.h);
    let a_tri = select(vec3<f32>(-8.0), w0 * 1.35 + (h_tri - vec3<f32>(0.5)) * 0.45, w0 > vec3<f32>(0.02));
    let top_tri = max(a_tri.x, max(a_tri.y, a_tri.z)) - 0.22;
    let wh = max(a_tri - vec3<f32>(top_tri), vec3<f32>(0.0));
    let w = wh / max(wh.x + wh.y + wh.z, 1e-5);
    let dn = vec3<f32>(0.0, tx.dn.y, tx.dn.x) * w.x
           + vec3<f32>(ty.dn.x, 0.0, -ty.dn.y) * w.y
           + vec3<f32>(tz.dn.x, tz.dn.y, 0.0) * w.z;
    let drough = tx.dr * w.x + ty.dr * w.y + tz.dr * w.z;
    let ao = tx.ao * w.x + ty.ao * w.y + tz.ao * w.z;
    return GeomScanDetail(dn, drough, ao, fade);
}
// sf:end

// sf:TREE_TONE+
// Classify the whole model so wood and leaves share an exposure. The final
// model banks are Arbor and survey trees, including the local source pack.
fn pr_tone_tree(id: u32) -> bool {
    let specimen = id - PR_TONE_SPECIMEN;
    return id >= PR_TONE_ARBOR || id == PR_TREE || id == PR_PALM ||
        (id >= PR_TREE_BASE && id < PR_OH_BASE) ||
        (id >= PR_VEG_BASE && id < PR_VEG_BASE + PR_VEG_TREES) ||
        (id >= PR_TONE_GARDEN && id < PR_TONE_LAWN) ||
        (id >= PR_TONE_TEA && id < PR_TONE_TURF) ||
        (id >= PR_VEG_FORK && id < PR_VEG_BASE + PR_VEG_COUNT) ||
        (id >= PR_TONE_SPECIMEN && id < PR_VEG_FORK && specimen != 4u && specimen != 5u);
}
// sf:end
// fig:on+
// Only the admitted assembly supplies both a negative map slot and authored handedness.
fn pr_fig_mapped(slot: f32, tangent_sign: f32) -> bool {
    return PR_FIG && slot <= -0.5 && abs(tangent_sign) > 0.5;
}

fn pr_fig_mapped_ao(slot: f32, tangent_sign: f32, baked: f32, hero: bool) -> f32 {
    // Fig ORM stores a complete visibility term. Ordinary hero props retain
    // their existing response, and their low resolution fallback has no AO.
    if (pr_fig_mapped(slot, tangent_sign)) { return baked; }
    return select(1.0, mix(0.32, 1.0, baked), hero);
}
// fig:end
fn pr_shade(in: PrOut, front: bool, allow_cut: bool) -> vec4<f32> {
// sf:PROP_FAR+
    lk_far_vertex = in.far_sun; // (`--prop-far-shadow`)
// sf:end
    var m = materials[in.material];
    // rl+ pr_room_at(in.world);
    // Every flag used by an opaque triangle is in the library's union.
    // Give the compiler that fact before it inlines the material branches.
    if (!allow_cut) {
        m.flags &= PR_OPAQUE_FLAGS;
    }
    let inst = pr_instances[in.inst];
    var pr_stag = pr_surface_tag(m.flags);
// sf:BRUSHED_METAL-
    if (pr_stag == PR_TAG_BRUSHED_METAL) { pr_stag = PR_TAG_GENERIC; }
// sf:end
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let dlx = dpdx(in.local);
    let dly = dpdy(in.local);
// sf:AAA_DETAIL+
    let pr_dnx = dpdx(in.normal);
    let pr_dny = dpdy(in.normal);
    let pr_dn = dot(pr_dnx, pr_dnx) + dot(pr_dny, pr_dny);
// sf:end
    let gc_pnx = dpdx(in.normal);
    let gc_pny = dpdy(in.normal);
    let gc_prop_s2 = select(0.0, min(0.5 * (dot(gc_pnx, gc_pnx) + dot(gc_pny, gc_pny)), 0.18), SF_GAME_CINEMATIC);
// pc:on+
    // Preserve the fragment quad until position, normal and UV gradients
    // have been taken. A discarded neighbour can otherwise poison the
    // material footprint. A nonzero fade word denotes either fade list.
    if (PR_NANITE_FOLIAGE && allow_cut) {
        pr_cut(in);
        if (in.fade.x > 0.0) { pr_fade_test(in); }
    }
// pc:end
    let is_park_bot = (m.flags & PR_PARK_BOT) != 0u;
    let is_park_leaf = (allow_cut || PR_OPAQUE_PARK_LEAF) && is_park_bot && (m.flags & PR_CUT) != 0u;
    let is_park_bark = is_park_bot && !is_park_leaf;
// sf:FOLIAGE+
    let grove_blade = !allow_cut && pr_grove_blade(in.material, inst.model, pr_stag);
// sf:FOLIAGE-
    let grove_blade = false;
// sf:end
    var uv_s = in.uv;
    var dux = duvx;
    var duy = duvy;
    if (PR_NANITE_FOLIAGE && allow_cut && ((m.flags & PR_LEAF) != 0u || is_park_leaf)) {
        let k = pr_card_filter(duvx, duvy, (m.flags & PR_BIG) != 0u);
        dux *= k;
        duy *= k;
    }
    if (is_park_bark && inst.model >= PR_VEG_BASE + PR_VEG_SPECIMEN && inst.model < PR_VEG_BASE + PR_VEG_SPECIMEN_END) {
        let sp_b = inst.model - (PR_VEG_BASE + PR_VEG_SPECIMEN);
        if (sp_b < 32u && ((PR_VEG_PALM_MASK >> sp_b) & 1u) != 0u) {
            // Palm trunks span 4-29 m (`uv16` clamps to [0,1]); tile seamlessly from `in.local.y`
            // negated so top-down texture row 0 faces +Y for raking overhead midday sun.
            // Washingtonia (`0.65`) gives ~5.5 cm fine rings matching `bark_fan`; Phoenix (`0.60`) keeps bold diamonds.
            let v_scale = select(0.65, 0.60, sp_b == PR_VEG_DATE_PALM);
            uv_s = vec2<f32>(in.uv.x, -in.local.y * v_scale);
            dux = vec2<f32>(duvx.x, -dlx.y * v_scale);
            duy = vec2<f32>(duvy.x, -dly.y * v_scale);
        }
    }
// sf:MATERIAL_PARALLAX+
    // Plant transmission and the coverage pass own their original UVs.
    if ((m.flags & (PR_GLB_MAPS | PR_LEAF | PR_CUT | PR_PARK_BOT | F_GLASS | F_BLEND)) == PR_GLB_MAPS
        && m.thin_absorption > 0. && m.thin_absorption <= .1) {
        let eye = frame.cam_pos.xyz - in.world;
// sf:MATERIAL_PARALLAX&PHOTOREAL+
        if (pr.extra.w != 0u && m.params.w >= .5) {
            let hero = min(i32(m.params.w + .5) - 1, i32(pr.extra.w) - 1);
            uv_s = pom_surface(pr_hero_orm,kit_sampler,hero,3u,uv_s,dux,duy,dpx,dpy,
                               eye,look.key_dir.xyz,m.thin_absorption,true);
        } else {
// sf:MATERIAL_PARALLAX+
            uv_s = pom_surface(kit_orm,kit_sampler,m.layer,3u,uv_s,dux,duy,dpx,dpy,
                               eye,look.key_dir.xyz,m.thin_absorption,true);
// sf:MATERIAL_PARALLAX&PHOTOREAL+
        }
// sf:MATERIAL_PARALLAX+
    }
// sf:end
    var albedo_tex = vec4<f32>(1.0);
// sf:MIP_BIAS+
    let gs_pr = taau_grad_scale();
    let gdux = dux * gs_pr;
    let gduy = duy * gs_pr;
// sf:end
// sf:!PHOTOREAL+
// fig:on+
    let use_hero_4k = PR_FIG && pr.extra.w != 0u && (m.flags & PR_GLB_MAPS) != 0u
        && m.params.w <= -0.5 && abs(in.fig_tangent.w) > 0.5;
    let hero_layer = min(i32(-m.params.w + 0.5) - 1, max(i32(pr.extra.w) - 1, 0));
// fig:end
// sf:end
// sf:PHOTOREAL&!MIP_BIAS+
    let use_hero_4k = pr.extra.w != 0u && (m.flags & PR_GLB_MAPS) != 0u
        && (((m.flags & PR_LEAF) == 0u && m.params.w >= 0.5) || (PR_FIG && m.params.w <= -0.5));
    let hero_layer = min(i32(abs(m.params.w) + 0.5) - 1, max(i32(pr.extra.w) - 1, 0));
    if ((m.flags & PR_TEX) != 0u) {
        if (use_hero_4k) {
            albedo_tex = textureSampleGrad(pr_hero_albedo, kit_sampler, uv_s, hero_layer, dux, duy);
        } else if ((m.flags & PR_BIG) != 0u) {
            albedo_tex = textureSampleGrad(pr_big, kit_sampler, uv_s, m.layer, dux, duy);
        } else {
            albedo_tex = textureSampleGrad(kit_albedo, kit_sampler, uv_s, m.layer, dux, duy);
        }
    }
// sf:end
// sf:PHOTOREAL&MIP_BIAS+
    let use_hero_4k = pr.extra.w != 0u && (m.flags & PR_GLB_MAPS) != 0u
        && (((m.flags & PR_LEAF) == 0u && m.params.w >= 0.5) || (PR_FIG && m.params.w <= -0.5));
    let hero_layer = min(i32(abs(m.params.w) + 0.5) - 1, max(i32(pr.extra.w) - 1, 0));
    if ((m.flags & PR_TEX) != 0u) {
        if (use_hero_4k) {
            albedo_tex = textureSampleGrad(pr_hero_albedo, kit_sampler, uv_s, hero_layer, gdux, gduy);
        } else if ((m.flags & PR_BIG) != 0u) {
            albedo_tex = textureSampleGrad(pr_big, kit_sampler, uv_s, m.layer, gdux, gduy);
        } else {
            albedo_tex = textureSampleGrad(kit_albedo, kit_sampler, uv_s, m.layer, gdux, gduy);
        }
    }
// sf:end
// sf:!PHOTOREAL&!MIP_BIAS+
    if ((m.flags & PR_TEX) != 0u) {
// fig:on+
        if (use_hero_4k) {
            albedo_tex = textureSampleGrad(pr_hero_albedo, kit_sampler, uv_s, hero_layer, dux, duy);
        } else
// fig:end
        if ((m.flags & PR_BIG) != 0u) {
            albedo_tex = textureSampleGrad(pr_big, kit_sampler, uv_s, m.layer, dux, duy);
        } else {
            albedo_tex = textureSampleGrad(kit_albedo, kit_sampler, uv_s, m.layer, dux, duy);
        }
    }
// sf:end
// sf:!PHOTOREAL&MIP_BIAS+
    if ((m.flags & PR_TEX) != 0u) {
// fig:on+
        if (use_hero_4k) {
            albedo_tex = textureSampleGrad(pr_hero_albedo, kit_sampler, uv_s, hero_layer, gdux, gduy);
        } else
// fig:end
        if ((m.flags & PR_BIG) != 0u) {
            albedo_tex = textureSampleGrad(pr_big, kit_sampler, uv_s, m.layer, gdux, gduy);
        } else {
            albedo_tex = textureSampleGrad(kit_albedo, kit_sampler, uv_s, m.layer, gdux, gduy);
        }
    }
// sf:end
    if ((m.flags & PR_LEAF) != 0u && m.params.w > 0.0) {
        // the flora pass's leaf sprigs (vegetation_models.rs `SPRIG_LUMINANCE`): the atlas
        // sprig drawn grey, its luminance over the cells' mean, so the vertex colour is
        // the species' leaf albedo.
        albedo_tex = vec4<f32>(vec3<f32>(dot(albedo_tex.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * m.params.w), albedo_tex.a);
    }
// pc:on+
// lsh:on+
    if (pr_lsh.x > 0.0) {
        // (`--leaf-shapes`) a drawn leaf or stem (`pr_lsh_cut`): the species' colour, its surface below
        albedo_tex = vec4<f32>(1.0);
    }
// lsh:end
// pc:end
    let v = normalize(frame.cam_pos.xyz - in.world);
    var n = normalize(in.normal);
    if (dot(in.normal, in.normal) < 1e-8) {
        n = normalize(cross(dpx, dpy));
    }
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    var s: Surface;
    s.albedo = in.color * m.base.rgb * albedo_tex.rgb;
    let box_tree = PR_BOX_MODEL != PR_NONE && inst.model == PR_BOX_MODEL;
    let box_leaf = box_tree && (m.flags & PR_LEAF) != 0u;
    var leaf_through = 1.0;
// ll:on+
    let by_leaf = in.leaf_seen.x > 0.5;
    if (by_leaf && (m.flags & PR_LEAF) != 0u) {
        leaf_through = m.params.z; // (its kind's own; its shade is its place's, not its size's)
    } else
// ll:end
    if ((m.flags & (PR_BIG | PR_LEAF)) == (PR_BIG | PR_LEAF) && m.layer == 3) {
        // Layer 3 is the optional survey spray atlas. Scale is a size
        // proxy, not a surveyed age. Inner, older shoots are less translucent.
        let mature = clamp((inst.scale.y - 0.42) * 1.05, 0.0, 1.0);
        let interior = clamp(1.12 - 0.12 * in.local.y, 0.0, 1.0);
        leaf_through = m.params.z * (1.04 - mature * 0.08 - interior * 0.12);
        s.albedo *= mix(vec3<f32>(0.96, 1.03, 0.97), vec3<f32>(1.05, 0.96, 0.93), mature);
    }
    s.rough = m.params.x;
    s.metal = m.params.y;
    s.ao = 1.0;
    s.n = n;
    s.alpha = 1.0;
    // (`--interior-light`) a boat's hull is one shell: seen from its cabin, its back is the
    // liner and the sole underfoot, not the gelcoat and bottom paint of its outside
    // rl+ if (!front && inst.model >= PR_BOAT_START && inst.model < PR_BOAT_END && pr_indoors(frame.cam_pos.xyz)) {
    // rl+     s.albedo = select(vec3<f32>(0.62, 0.60, 0.55), vec3<f32>(0.17, 0.10, 0.055), n.y > 0.7);
    // rl+     s.rough = 0.6;
    // rl+     s.metal = 0.0;
    // rl+ }
// pc:on+
// lsh:on+
    if (allow_cut && pr_lsh.x > 0.0) {
        // (`--leaf-shapes`) the drawn leaf's faces, veins and tilt (props_leaf_shapes.wgsl)
// lr:on+
        // (`--leaf-relief`) a number of the tree's own for its leaves' colours
        pr_lr_tree = fract(f32(inst.variant & 1023u) * 0.618034);
        pr_lr_far = distance(frame.cam_pos.xyz, in.world);
// lr:end
        pr_lsh_surface(&s, &leaf_through, n, dot(in.normal, v) < 0.0, dpx, dpy, duvx, duvy);
    } else
// lsh:end
// pc:end
    if (box_leaf) {
        // The waxy upper cuticle is darker and smoother. The lower surface
        // scatters more light. Keep vein thickness attached to each leaf UV.
        let under = dot(in.normal, v) < 0.0;
        let blade = clamp((fract(in.uv * 4.0) - 0.01171875) / 0.9765625, vec2<f32>(0.0), vec2<f32>(1.0));
        let vein = 1.0 - smoothstep(0.0, 0.045, abs(blade.y - 0.5));
        let thin = smoothstep(0.15, 0.46, abs(blade.y - 0.5));
        let pigment = select(vec3<f32>(0.93,0.94,0.96), vec3<f32>(1.32,1.24,1.35), under);
        s.albedo *= pigment * (1.0 + 0.14 * vein);
        s.rough = select(0.37, 0.58, under) + 0.08 * vein;
        leaf_through *= (0.88 + 0.18 * thin - 0.42 * vein);
        if (PR_BOX_GROWTH) {
            // A tight specular lobe on a single triangular facet reflects
            // the solar disc as a white patch. Average the cuticle's slopes
            // over the footprint, keeping the underside more diffuse.
            let span = max(dot(duvx, duvx), dot(duvy, duvy));
            let detail = 1.0 - smoothstep(0.000003, 0.000080, span);
            s.rough = select(0.56, 0.68, under) + 0.055 * vein + 0.06 * (1.0 - detail);
            if (detail > 0.0) {
                // Veins follow the midrib towards the tip and curl along the
                // margin. Fade them before the spacing falls below two pixels.
                let side = blade.y - 0.5;
                let u = blade.x - abs(side) * (0.21 + 0.22 * abs(side)) + side * 0.043;
                let phase = fract(u * (8.5 + 1.8 * u) + 0.5) - 0.5;
                let rib = (1.0 - smoothstep(0.018, 0.128, abs(phase))) * detail *
                    (1.0 - thin) * smoothstep(0.04, 0.19, u);
                let ridge = (0.12 * vein + 0.05 * rib) * select(1.0, -1.0, under);
                s.n = pr_uv_bump(n, dpx, dpy, duvx, duvy,
                    -0.055 * rib * sign(phase), -sign(side) * ridge * detail);
                s.albedo *= vec3<f32>(1.0) + vec3<f32>(0.17, 0.105, 0.036) * (rib + vein * detail);
                leaf_through *= 1.0 - 0.18 * rib;
            }
        }
    } else if (box_tree) {
        // Fibrous lower bole grades into smooth, pink-brown bark on limbs.
        let upper = smoothstep(1.7, 4.8, in.local.y + in.normal.y * 0.28);
        s.rough = mix(0.88, 0.55, upper);
        s.albedo *= mix(vec3<f32>(0.88,0.76,0.68), vec3<f32>(1.36,1.09,1.01), upper);
    }
// ll:on+
    if (by_leaf) {
        if ((m.flags & PR_LEAF) != 0u) {
            if (pr_is_veg(inst.model) && inst.lamp != 0u) {
                // a hill, park or yard tree's species colour and its own light: sRGB x 4 in the lamp word
                s.albedo = s.albedo * srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
            }
// lsh:on+
            pr_ll_printed = pr_lsh.x <= 0.0; // (`--leaf-shapes`) a drawn leaf has a tilt of its own
// lsh:end
            return pr_leaf_lit(in, s, m, n, v, leaf_through, dpx, dpy);
        }
        // a limb inside the crown stands in its shade
        s.ao = s.ao * ll_face(pr_ll_shares(in.leaf_seen), s.n.y);
    }
// ll:end
    var bot_trans = 0.0;
// sf:PHYSICAL_MATERIALS+
    let mapped_finish = (m.flags & PR_GLB_MAPS) != 0u;
// sf:PHYSICAL_MATERIALS-
    let mapped_finish = false;
// sf:end
    if ((m.flags & PR_GLB_MAPS) != 0u) {
        // glTF metallic-roughness: G roughness, B metalness (+ park botanical / 4K hero R baked-AO, A translucency, normal.A micro-AO).
// sf:PHOTOREAL&!MIP_BIAS+
        var orm: vec4<f32>;
        var n_samp: vec4<f32>;
        if (use_hero_4k) {
            orm = textureSampleGrad(pr_hero_orm, kit_sampler, uv_s, hero_layer, dux, duy);
            n_samp = textureSampleGrad(pr_hero_normal, kit_sampler, uv_s, hero_layer, dux, duy);
// fig:off+
            s.ao = s.ao * mix(0.32, 1.0, orm.r);
// fig:end
        } else {
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_s, m.layer, dux, duy);
            n_samp = textureSampleGrad(kit_normal, kit_sampler, uv_s, m.layer, dux, duy);
        }
// sf:end
// sf:PHOTOREAL&MIP_BIAS+
        var orm: vec4<f32>;
        var n_samp: vec4<f32>;
        if (use_hero_4k) {
            orm = textureSampleGrad(pr_hero_orm, kit_sampler, uv_s, hero_layer, gdux, gduy);
            n_samp = textureSampleGrad(pr_hero_normal, kit_sampler, uv_s, hero_layer, gdux, gduy);
// fig:off+
            s.ao = s.ao * mix(0.32, 1.0, orm.r);
// fig:end
        } else {
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_s, m.layer, gdux, gduy);
            n_samp = textureSampleGrad(kit_normal, kit_sampler, uv_s, m.layer, gdux, gduy);
        }
// sf:end
// sf:!PHOTOREAL&!MIP_BIAS+
        var orm: vec4f;
        var n_samp: vec4f;
// fig:on+
        if (use_hero_4k) {
            orm = textureSampleGrad(pr_hero_orm, kit_sampler, uv_s, hero_layer, dux, duy);
            n_samp = textureSampleGrad(pr_hero_normal, kit_sampler, uv_s, hero_layer, dux, duy);
        } else
// fig:end
        {
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_s, m.layer, dux, duy);
            n_samp = textureSampleGrad(kit_normal, kit_sampler, uv_s, m.layer, dux, duy);
        }
// sf:end
// sf:!PHOTOREAL&MIP_BIAS+
        var orm: vec4f;
        var n_samp: vec4f;
// fig:on+
        if (use_hero_4k) {
            orm = textureSampleGrad(pr_hero_orm, kit_sampler, uv_s, hero_layer, gdux, gduy);
            n_samp = textureSampleGrad(pr_hero_normal, kit_sampler, uv_s, hero_layer, gdux, gduy);
        } else
// fig:end
        {
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_s, m.layer, gdux, gduy);
            n_samp = textureSampleGrad(kit_normal, kit_sampler, uv_s, m.layer, gdux, gduy);
        }
// sf:end
// sf:PHYSICAL_MATERIALS+
        let surface_rm = finish_orm(orm, m.params.xy, 0.);
        s.rough = surface_rm.x;
        s.metal = surface_rm.y;
// sf:PHYSICAL_MATERIALS-
        s.rough = orm.g;
        s.metal = orm.b;
// sf:end
        let nt = n_samp.xyz * 2.0 - 1.0;
        let n_str = select(1.0, 0.62, is_park_bark);
// sf:CONTINUOUS_SURFACES+
        let nm = uv_relief(n, dpx, dpy, dux, duy, nt, n_str);
// sf:CONTINUOUS_SURFACES-
        let r1 = cross(dpy, n);
        let r2 = cross(n, dpx);
        let t = r1 * dux.x + r2 * duy.x;
        let b = r1 * dux.y + r2 * duy.y;
        let inv = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
        let nm = normalize((t * inv * nt.x - b * inv * nt.y) * n_str + n * max(nt.z, 0.05));
// sf:end
        if (all(nm == nm)) {
            s.n = nm;
        }
// fig:on+
        s.ao *= pr_fig_mapped_ao(m.params.w, in.fig_tangent.w, orm.r, use_hero_4k);
        if (pr_fig_mapped(m.params.w, in.fig_tangent.w)) {
            let tx = normalize(in.fig_tangent.xyz - n * dot(in.fig_tangent.xyz, n));
            let ty = cross(n, tx) * sign(in.fig_tangent.w);
            s.n = normalize((tx * nt.x + ty * nt.y) * m.params.z + n * max(nt.z, 0.05));
        }
// fig:end
        if (is_park_bot) {
            let raw_ao = orm.r * n_samp.a;
            s.ao = s.ao * select(raw_ao, mix(0.62, 1.0, raw_ao), is_park_bark);
            bot_trans = orm.a;
        }
    }
    if ((m.flags & PR_PLATE) != 0u) {
        // The plate's front face takes its face (the legend from the face
        // atlas where there is one); the back is the bare sheet.
        let f = u32(pr.lens.w);
        let k = min(inst.variant, max(f, 1u) - 1u);
        let plate_axis = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
        if (dot(plate_axis, v) > 0.0) {
            s.albedo = srgb_decode(pr_faces[k].rgb);
            let tile = pr_face_tile(inst.variant);
            if (tile.z > 0.0 && in.local.z > -0.001) {
                let uv = pr_face_uv(tile, in.local);
// sf:MIP_BIAS-
                let du = dlx.xy * tile.zw;
                let dv = dly.xy * tile.zw;
// sf:MIP_BIAS+
                let du = dlx.xy * (tile.zw * gs_pr);
                let dv = dly.xy * (tile.zw * gs_pr);
// sf:end
                s.albedo = textureSampleGrad(pr_big, kit_sampler, uv, 1, vec2<f32>(du.x, -du.y), vec2<f32>(dv.x, -dv.y)).rgb;
                // a face's own sheeting roughness rides its colour's alpha (arm name signs; 1: none)
                s.rough = select(0.45, pr_faces[k].a, pr_faces[k].a < 1.0);
                // props_city_source folds SF_AAA_DETAIL out. Weather the sampled
                // sheeting here, before lighting, without adding camera emission.
                if (SF_REF_LOOKDEV) {
                    let grain = st_noise(in.world.xz * 14.0 + vec2<f32>(in.world.y * 9.5, 1.3));
                    let p_seed = st_noise(inst.pos.xz * 0.37 + vec2<f32>(f32(inst.variant) * 0.71, 2.3));
                    let wear = pr_sign_wear(in.local, plate_axis.xz, p_seed, grain, pr_faces[k].a);
                    let edge_ox = wear.x;
                    let bolt_rust = wear.y;
                    let soot = wear.z;
                    let uv_fade = wear.w;
                    let lum_s = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                    s.albedo = mix(s.albedo, vec3<f32>(min(1.0, lum_s * 1.15 + 0.05)), uv_fade);
                    s.albedo = s.albedo * (1.0 - 0.40 * soot);
                    s.albedo = mix(s.albedo, vec3<f32>(0.58, 0.60, 0.62), edge_ox * 0.76);
                    s.albedo = mix(s.albedo, vec3<f32>(0.24, 0.085, 0.025), bolt_rust * 0.82);
                    s.metal = mix(s.metal, 0.34, edge_ox) * (1.0 - bolt_rust);
                    s.rough = mix(mix(s.rough + uv_fade * 0.42, 0.58, soot), 0.86, max(edge_ox, bolt_rust));
                }
            }
        } else {
            s.albedo = srgb_decode(pr_faces[f].rgb);
        }
    }
    // Tactile warning pads, rear-yard fences/items, signal/pedestrian heads, and luminaire glass
    // are strictly opaque (`allow_cut == false`).
// po:on+
    if (!allow_cut && inst.model == PR_TACTILE_PAD && (pr.mode.z & PR_F_DOMES) != 0u && pr.dome.z > 0.0) {
        // the truncated dome grid (DETECTABLE_WARNING_PAD: pitch, base, height),
        // as a normal detail in the pad's own metres, faded out where a pixel spans a pitch.
        let lm = vec2<f32>(in.local.x * inst.scale.x, in.local.z * inst.scale.z);
        let g = lm / pr.dome.z;
        let sc = vec2<f32>(inst.scale.x, inst.scale.z) / pr.dome.z;
        let fw = max(length(abs(dlx.xz * sc) + abs(dly.xz * sc)), 1e-4);
        let detail = 1.0 - smoothstep(select(0.25, 0.45, SF_PHOTOREAL), select(0.6, 1.38, SF_PHOTOREAL), fw);
        if (SF_PHOTOREAL) {
            // Subtle beveled polymer border frame + weathered tactile grit (card5 Pin 4)
            let edge_d = max(abs(in.local.x), abs(in.local.z));
            let rim = smoothstep(0.455, 0.495, edge_d);
            s.albedo = s.albedo * (1.0 - 0.24 * rim);
            s.ao = s.ao * (1.0 - 0.34 * rim);
        }
        if (detail > 0.0) {
            let off = (fract(g) - vec2<f32>(0.5)) * pr.dome.z;
            let r = length(off);
            let base = pr.dome.x * 0.5;
            if (r < base) {
                let slope = pr.dome.y / max(base, 1e-4);
                let radial = off / max(r, 1e-5);
                let side = pr_rot(inst.yaw, vec3<f32>(radial.x, 0.0, radial.y));
                let k = smoothstep(base * 0.25, base * 0.45, r) * detail;
                s.n = normalize(s.n + side * slope * k * select(2.0, 2.8, SF_PHOTOREAL));
                // `domeCap` (#dcb44a) over `domePadYellow` (#cda336), worn slightly glossier on caps.
                s.albedo = mix(s.albedo, s.albedo * vec3<f32>(1.12, 1.1, 1.08), detail);
                if (SF_PHOTOREAL) {
                    s.rough = mix(s.rough, 0.42, detail * 0.65);
                }
            } else {
                s.ao = mix(1.0, select(0.8, 0.52, SF_PHOTOREAL), detail * (1.0 - smoothstep(base, base * 1.35, r)));
            }
        }
    }
// po:end
    // Every TreeBasin LOD goes to the cutout index list. Keeping its
    // procedural soil and litter in opaque draws overflows the Metal compiler.
    if (allow_cut && inst.model == PR_TREE_BASIN) {
        pr_basin(&s, inst, in.local, in.world, dlx, dly, dpx, dpy);
    }
// po:on+
// yd:on+
    if (!allow_cut && inst.model == PR_YARD_FENCE) {
        pr_fence(&s, inst, in.local, dlx, dly); // a rear-yard fence's boards (props_yards.wgsl, `--yard-detail`)
    }
    if (!allow_cut && inst.model >= PR_YARD_ITEM_BASE && inst.model < PR_YARD_ITEM_END) {
        pr_yard_item(&s, inst, m.params.w, in.local, in.uv, dlx, dly); // the yards' objects and back stairs (props_yards.wgsl)
    }
// yd:end
// cl:on+
    if (inst.model == PR_CHAIN_FABRIC) {
        pr_chain_fabric(&s, inst, in.local, in.world, in.clip.xy, dlx, dly); // chain-link fabric (props_lib2 chain_link_models.rs, `--underpass-dressing`)
    }
    if (inst.model == PR_CHAIN_SCREEN) {
        pr_windscreen(&s, inst, in.local, dlx, dly); // its black windscreen
    }
    if (inst.model >= PR_CHAIN_FABRIC && inst.model <= PR_CHAIN_SCREEN) {
        s.ao = s.ao * pr_chain_sky(inst); // the sky past the decks overhead
    }
// cl:end
// po:end
    m.emissive = vec4<f32>(0.0);
// po:on+
// sl:on+
    // (`--signal-light`) a lens's, a face's or a lit visor's pixel, marked for the bounce (`PR_SL_AO_MARK`).
    // Collapse the mutually-exclusive lens / ped-face / visor paths into a single `pr_sl_hot` and
    // single `pr_sl_glass` call site so `pr_shade` stays well under Apple's Metal IR limit.
    var sl_mark = false;
// sl:end
    if (!allow_cut) {
// sl:on+
    var sl_hot_c = vec3<f32>(0.0);
    var sl_hot_f = 1.0;
    var sl_hot_mix = 0.0;
    var sl_do_emit = false;
    var sl_do_glass = false;
// sl:end
    if ((m.flags & PR_LENS) != 0u) {
// sl:on+
        // (`--signal-light`) a lit lens its radiance (`pr_sl_vertex`, in the colour), through the
        // LED module's pattern (signal models: its mean over the lit area 0.5, the mean kept);
        // a dark one its tinted glass over the dark module (the unlit cell), under the glass.
        let k = (m.flags >> 24u) & 3u;
        // the unlit module: tinted polycarbonate over the LED array (`PR_SL_UNLIT`), the sun and
        // the sky coming back through the tint
        s.albedo = PR_SL_UNLIT[k] * select(PR_SL_UNLIT_LOOK, 1.0, SF_CAMERA);
        sl_mark = true;
        var hot = 1.0;
        if ((m.flags & PR_TEX) != 0u) {
            let cell = select(select(vec2<f32>(0.0, 0.5), vec2<f32>(0.5, 0.0), k == 1u), vec2<f32>(0.0, 0.0), k == 0u);
            let pat = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, vec2<f32>(0.5, 0.5)), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL);
            let leds = pr_sl_leds(in.uv, abs(duvx) + abs(duvy));
            hot = 2.0 * pat[k] * leds;
            // its lenslets and rings (the unlit cell's luminance over its mean) and its LED packages,
            // brighter than the board between them (photographs: ~1.6 x; `pr_sl_leds`, its mean kept)
            let unlit = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, cell), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL).rgb;
            s.albedo = PR_SL_UNLIT[k] * select(PR_SL_UNLIT_LOOK, 1.0, SF_CAMERA) * (dot(unlit, vec3<f32>(0.2126, 0.7152, 0.0722)) / PR_SL_UNLIT_LUM[k] * (0.7 + 0.3 * leds));
        }
        sl_hot_c = in.color * hot * (1.0 - look.sources.x);
        sl_hot_f = hot;
        sl_hot_mix = 1.0;
        sl_do_glass = true;
// sl:end
// sl:off+
        {
        // Lens radiance solved in the tone mapper's units (SIGNAL_LENS_TONE_INPUT):
        // v x ACES scale / exposure, lit or dark glass.
        let k = (m.flags >> 24u) & 3u;
        let lit = pr_lamps[inst.lamp] == k;
        // (`--true-sources`) a dark lens sends out nothing: tinted glass under the scene's light
        let tone = select(select(pr_lens[3u + k].rgb, vec3<f32>(0.0), TRUE_SOURCES), pr_lens[k].rgb * (1.0 - look.sources.x), lit);
        m.emissive = vec4<f32>(tone * pr.lens.x, 0.0);
        if (SF_SIGNAL_SPILL && (skyu.flags.x & NT_SIGNAL_BIT) != 0u) {
            // (`--signal-spill`) as the night comes, the lens its own light's (`pr_signal_lens`,
            // in the vertex stage: its radiance rides the colour).
            m.emissive = vec4<f32>(mix(m.emissive.rgb, in.color * select(1.0, (1.0 - look.sources.x), lit), skyu.night.z), 0.0);
        }
        s.albedo = vec3<f32>(select(0.0, 0.02, TRUE_SOURCES));
        if ((m.flags & PR_TEX) != 0u) {
            // (signal models, eo_props::signal_models) the LED module: its radiance through the lit
            // modules' pattern (its mean over the lit area 0.5: the mean radiance kept), and unlit,
            // its own tinted glass over the dark module (the cell's image) under the scene's light.
            // the unlit cells: red top left, amber top right, green bottom left
            let cell = select(select(vec2<f32>(0.0, 0.5), vec2<f32>(0.5, 0.0), k == 1u), vec2<f32>(0.0, 0.0), k == 0u);
            let pat = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, vec2<f32>(0.5, 0.5)), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL);
            m.emissive = vec4<f32>(m.emissive.rgb * 2.0 * pat[k], 0.0);
            if (!lit) {
                let off = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, cell), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL);
                s.albedo = off.rgb * PR_SIGNAL_OFF_ALBEDO;
            }
        }
        }
// sl:end
    }
    if ((m.flags & (PR_PED_HAND | PR_PED_WALK)) == (PR_PED_HAND | PR_PED_WALK) && (m.flags & PR_TEX) != 0u) {
        // (signal models) the countdown face: its own (the unlit image) under the scene's light,
        // the hand and the person lit through their LED masks (R, G).
        let state = pr_lamps[inst.lamp];
        let face = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, vec2<f32>(0.0, 0.0)), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL);
        let mask = textureSampleGrad(kit_albedo, kit_sampler, pr_signal_cell(in.uv, vec2<f32>(0.5, 0.0)), m.layer, duvx * PR_SIGNAL_CELL, duvy * PR_SIGNAL_CELL);
// sl:on+
        {
            s.albedo = face.rgb * PR_SIGNAL_OFF_ALBEDO;
            // (`--signal-light`) a lit symbol its luminance (eo-sky `PED_SIGNAL_NIT`) through its
            // LEDs, x the units and the lobe (`pr_sl_vertex`), under the face's glass and hood.
            let lum = vec2<f32>(select(0.0, PR_SL_PED_NIT.x, (state & 1u) != 0u), select(0.0, PR_SL_PED_NIT.y, (state & 2u) != 0u)) * mask.rg;
            sl_hot_c = (PR_SL_PED_RGB[0] * lum.x + PR_SL_PED_RGB[1] * lum.y) * (PR_SIGNAL_MASK_GAIN * in.color.x * (1.0 - look.sources.x));
            sl_hot_f = 1.0;
            sl_hot_mix = 1.0;
            sl_do_glass = true;
            sl_mark = true;
        }
// sl:end
// sl:off+
        let hand_hue = pr_lens[1].rgb * 0.6;
        let walk_hue = vec3<f32>(0.85, 0.85, 0.8);
        let hand = select(hand_hue * select(0.04, 0.0, TRUE_SOURCES), hand_hue * (1.0 - look.sources.x), (state & 1u) != 0u) * mask.r;
        let walk = select(walk_hue * select(0.04, 0.0, TRUE_SOURCES), walk_hue * (1.0 - look.sources.x), (state & 2u) != 0u) * mask.g;
        m.emissive = vec4<f32>((hand + walk) * PR_SIGNAL_MASK_GAIN * pr.lens.x, 0.0);
        s.albedo = face.rgb * PR_SIGNAL_OFF_ALBEDO;
// sl:end
    } else if ((m.flags & (PR_PED_HAND | PR_PED_WALK)) != 0u) {
        let state = pr_lamps[inst.lamp];
        let hand = (m.flags & PR_PED_HAND) != 0u;
        let lit = select((state & 2u) != 0u, (state & 1u) != 0u, hand);
        // Portland orange hand, lunar white person: the lit amber / a white at the same scale.
        let hue = select(vec3<f32>(0.85, 0.85, 0.8), pr_lens[1].rgb * 0.6, hand);
        m.emissive = vec4<f32>(select(hue * select(0.04, 0.0, TRUE_SOURCES), hue * (1.0 - look.sources.x), lit) * pr.lens.x, 0.0);
        s.albedo = vec3<f32>(0.02);
    }
// sl:on+
    if (PR_SIGNAL_LIGHT && inst.model == PR_SIGNAL_HEAD && (m.flags & PR_LENS) == 0u) {
        // (`--signal-light`) the lit lens's light on its visor's inside (`pr_sl_visor_light`, per
        // vertex), and the inside's occlusion (`pr_sl_wall_vis`)
        let vc = s.albedo * in.glass.rgb;
        s.ao = s.ao * in.glass.w;
        sl_mark = in.glass.r + in.glass.g + in.glass.b > 0.0;
        if (PR_SL_CHROMA && !SF_CAMERA) {
            let mx = max(vc.r, max(vc.g, vc.b));
            let mid = vc.r + vc.g + vc.b - mx - min(vc.r, min(vc.g, vc.b));
            sl_hot_c = vc * (1.0 - look.sources.x);
            sl_hot_f = 1.0;
            sl_hot_mix = 1.0 - smoothstep(PR_SL_VISOR_HOLD.z, 2.0 * PR_SL_VISOR_HOLD.z, mid / max(mx, 1e-12));
            sl_do_emit = true;
        } else {
            m.emissive = vec4<f32>(m.emissive.rgb + pr_sl_visor_hold(vc, pr_lamps[inst.lamp]) * (1.0 - look.sources.x), m.emissive.w);
        }
    }
    if (PR_SIGNAL_LIGHT && (sl_do_glass || sl_do_emit)) {
        var sl_out = select(sl_hot_c, mix(sl_hot_c, pr_sl_hot(sl_hot_c, sl_hot_f), sl_hot_mix), sl_hot_mix > 0.0);
        if (sl_do_glass) {
            sl_out = sl_out + pr_sl_glass(&s, in.glass, in.sun_vis);
        }
        m.emissive = vec4<f32>(m.emissive.rgb + sl_out, m.emissive.w);
    }
// sl:end
    if (SF_LUMINAIRES && (m.flags & PR_LAMP_GLOW) != 0u && (m.flags & PR_MEADOW) == 0u) {
        // (`--luminaires`) a district light's glass lit by its own lamp (`pr_lamp_glass`, in the
        // vertex stage: its radiance rides the colour), over the glass's small diffuse return.
        // Exclude `PR_MEADOW` because `PR_MEADOW_MAT` shares bit 20 (`1 << 20`) with `PR_LAMP_GLOW`.
        var glass = in.color;
        // (`--lamp-optics`, natural_sky.rs) a lit glass is compressed past a few bloom
        // thresholds, brightest facing the eye and darker toward its rim
        if (skyu.lamps.x > 0.0) {
            let level = dot(glass, vec3<f32>(0.2126, 0.7152, 0.0722)) / max(skyu.bloom.x, 1e-20);
            if (level > 1.2) {
                glass = glass * (1.2 * pow(level / 1.2, 0.2) / level);
            }
            let mu = abs(dot(normalize(s.n), normalize(look.cam_pos.xyz - in.world)));
            glass = mix(in.color, glass * (0.12 + 0.88 * mu * mu * mu), skyu.lamps.x);
        }
        m.emissive = vec4<f32>(glass * (1.0 - look.sources.x), 0.0); // (the division below takes look_light's gain back off)
        s.albedo = m.base.rgb * albedo_tex.rgb * 0.3;
    }
    } // !allow_cut (opaque-only signals, visors, luminaires)
    // (`--night-photometry`) a lens's radiance is solved in display terms (x 1 / exposure):
    // look_light's practicals' gain does not apply to it (it lit the dark aspects).
    m.emissive = vec4<f32>(m.emissive.rgb / lk_practical_gain(), 0.0);
// po:end
    if (inst.model >= PR_VEG_BASE + PR_VEG_GRASS && inst.model < PR_VEG_BASE + PR_VEG_ROCK && (m.flags & PR_TEX) != 0u) {
        // the ground cover's blades: the atlas cell's own shading near (blade by blade),
        // its mean from 6 m to 25 m. What survives the alpha test far off is the
        // cell's dark base clump (its rows run 0.3 of the tips' value at the root),
        // which drew a dark stroke on the ground tone; the mean keeps a far bunch
        // the ground's tone, its own value and cast (the instance tint) its only mark.
        let t = smoothstep(6.0, 25.0, distance(in.world, frame.cam_pos.xyz));
        s.albedo = in.color * m.base.rgb * mix(albedo_tex.rgb, vec3<f32>(PR_VEG_GRASS_CELL_MEAN), t);
    }
    if (pr_is_veg(inst.model) && inst.lamp != 0u && ((m.flags & (PR_LEAF | PR_ROCK)) != 0u || is_park_leaf)) {
        // the vegetation's own colour on its leaves, blades and rock (the bark keeps its own): sRGB x 4 in the lamp word.
        s.albedo = s.albedo * srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
    }
    let tip_word = inst.lamp >> 24u;
    let clump_tip = inst.model >= PR_VEG_BASE + PR_VEG_GRASS && inst.model < PR_VEG_BASE + PR_VEG_ROCK && inst.lamp != 0u && tip_word != 255u;
    let blade_tip = clump_tip && (m.flags & (PR_MEADOW | PR_MEADOW_LIVE)) == (PR_MEADOW | PR_MEADOW_LIVE);
    if (blade_tip || (clump_tip && (m.flags & PR_TEX) != 0u)) {
        // the meadow's blades (eo_landmarks::vegetation::meadow_tip; 255, every instance
        // before it and with --no-grass-color-variety, skips this): near the eye each blade
        // column of each card its own value (+-14 %) and cast, and the top of the cell (the
        // tallest blades' seed heads and awns) toward the bunch's tip colour: straw
        // lighter than the stem, or one of the flower tints (yellow, purple, white; linear,
        // INFERRED from the species' flower colour words) faded out by 30 m so a far
        // meadow is not speckled.
        let dist = distance(in.world, frame.cam_pos.xyz);
        var up = in.uv.y;
        if (blade_tip) {
            // Blade colour variation is per strand. Its UV runs root to tip.
            s.albedo = in.color * srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
        } else {
            let near = 1.0 - smoothstep(6.0, 25.0, dist);
            let h = pr_hash3(vec3<f32>(floor(in.uv.x * 48.0), floor(in.local.x * 5.0) + 37.0, floor(in.local.z * 5.0) + 11.0));
            s.albedo = s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.86 + 0.28 * h) * vec3<f32>(1.0 + 0.1 * (h - 0.5), 1.0, 1.0 - 0.16 * (h - 0.5)), near);
            up = clamp((0.248 - in.uv.y) / 0.246, 0.0, 1.0);
        }
        let kind = tip_word >> 6u;
        let amount = f32(tip_word & 63u) / 62.0;
        var tip_col = s.albedo * vec3<f32>(1.4, 1.3, 1.1);
        var fade = 1.0;
        if (kind == 1u) {
            tip_col = vec3<f32>(0.62, 0.42, 0.03);
            fade = 1.0 - smoothstep(12.0, 30.0, dist);
        } else if (kind == 2u) {
            tip_col = vec3<f32>(0.20, 0.10, 0.42);
            fade = 1.0 - smoothstep(12.0, 30.0, dist);
        } else if (kind == 3u) {
            tip_col = vec3<f32>(0.62, 0.62, 0.56);
            fade = 1.0 - smoothstep(12.0, 30.0, dist);
        }
        s.albedo = mix(s.albedo, tip_col, smoothstep(0.62, 0.92, up) * amount * 0.7 * fade);
    }
    // a meadow blade's diffuse transmittance and grazing velvet cuticle sheen (linear; zero for everything else).
    var blade_t = vec3<f32>(0.0);
    var blade_velvet = vec3<f32>(0.0);
    var n_light = n;
    if ((m.flags & PR_MEADOW) != 0u) {
        let dist = distance(in.world, frame.cam_pos.xyz);
        var live = in.color;
        if (blade_tip) {
            live = s.albedo;
        } else if ((m.flags & PR_MEADOW_LIVE) != 0u && inst.lamp != 0u) {
            // the patch's cure (eo_landmarks::vegetation::meadow_patch_tint), sRGB x 4.
            live = live * srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
        }
        if (PR_HAS_MEADOW_MATS && (m.flags & PR_MEADOW_MAT) != 0u) {
            if (allow_cut && PR_MEADOW_BREAKUP) {
                // a lobed rim (`--no-meadow-breakup`): runs only in `prop_fs_cut` (`allow_cut == true`,
                // with `P_CUT` set on `P_MEADOW_MAT`), keeping `prop_fs` (`prop-opaque`) 100% discard-free
                // for Apple Silicon TBDR hardware HSR.
                let rl = length(in.local.xz) / 0.95;
                let lobe = pr_noise3(vec3<f32>(in.world.xz * 1.6, 2.0)) * 0.65 + pr_noise3(vec3<f32>(in.world.xz * 5.0, 4.0)) * 0.35;
                if (rl > 0.4 + 0.8 * lobe) {
                    discard;
                }
            }
            // the mat under the blades: matted straw lying in two directions per
            // patch (its yaw), the sward's green through it in tufts (share: uv.y),
            // and dark pores between the straws. Each scale fades to its mean
            // where a pixel spans it, so the far mat is its mean colour, not noise.
            let fw = length(dpx) + length(dpy);
            let q = in.world.xz;
            let d1 = vec2<f32>(cos(inst.yaw), sin(inst.yaw));
            let d2 = vec2<f32>(cos(inst.yaw + 1.1), sin(inst.yaw + 1.1));
            let r1 = vec2<f32>(dot(q, d1), dot(q, vec2<f32>(-d1.y, d1.x)));
            let r2 = vec2<f32>(dot(q, d2), dot(q, vec2<f32>(-d2.y, d2.x)));
            let fine = 1.0 - smoothstep(0.003, 0.012, fw);
            let mid = 1.0 - smoothstep(0.012, 0.05, fw);
            let st = max(pr_noise3(vec3<f32>(r1.x * 5.0, r1.y * 70.0, 0.0)), pr_noise3(vec3<f32>(r2.x * 7.0, r2.y * 95.0, 3.0)));
            let straw = mix(0.62, st, fine);
            let coarse = 1.0 - smoothstep(0.03, 0.12, fw);
            let tuft = mix(0.5, pr_noise3(vec3<f32>(q * 24.0, 7.0)), mid) * 0.6 + mix(0.5, pr_noise3(vec3<f32>(q * 9.0, 11.0)), coarse) * 0.4;
            // far off every patch's mat goes to one share, so the types' mats do not
            // tile the hill in blobs (the patch tint, smooth over the hill, stays).
            let share = mix(in.uv.y, 0.5, smoothstep(15.0, 45.0, dist));
            // a soft mix: the green shoots come up through the straw, not in islands.
            let green = smoothstep(0.5 - share * 0.9 - 0.18, 0.5 - share * 0.9 + 0.62, tuft) * min(share * 1.6, 1.0);
            let blades = mix(1.0, 0.7 + 0.6 * pr_noise3(vec3<f32>(q.x * 80.0, q.y * 80.0, 1.0)), fine);
            let thatch_col = m.base.rgb * (0.55 + 0.7 * straw);
            // the clumps' own shade at a few per metre (what reads as texture from 20 to 100 m).
            let clump = mix(0.5, pr_noise3(vec3<f32>(q * 6.0, 5.0)), 1.0 - smoothstep(0.06, 0.25, fw));
            // near, where the blades stand over it, the mat is the canopy's floor: lit
            // through the blades, so darker (about 0.6; INFERRED from the photographs'
            // dark gaps between blades). Farther the mat alone draws the canopy (the
            // levels keep fewer blades), so it comes up to the canopy's mean.
            let floor = mix(0.6, 1.0, smoothstep(5.0, 26.0, dist));
            s.albedo = mix(thatch_col, live * blades, green) * (0.78 + 0.44 * clump) * floor;
            if ((m.flags & PR_MEADOW_SOIL) != 0u) {
                // bare eroded soil: its colour in clods and grit (two scales, each faded
                // to its mean where a pixel spans it), paler weathered crust in patches,
                // a little green at its own share; no straw, and not the canopy's floor.
                let clod = mix(0.5, pr_noise3(vec3<f32>(q * 3.0, 9.0)), coarse);
                let grit = mix(0.5, pr_noise3(vec3<f32>(q * 40.0, 13.0)), fine);
                let crust = smoothstep(0.55, 0.8, pr_noise3(vec3<f32>(q * 0.7, 15.0)));
                var soil = m.base.rgb * (0.78 + 0.34 * clod + 0.22 * (grit - 0.5)) * mix(vec3<f32>(1.0), vec3<f32>(1.18, 1.12, 1.05), crust);
                if (PR_CHERT_GROUND) {
                    // the flora pass's red chert soil (eo_landmarks::flora CHERT_TOP_SRGB,
                    // CHERT_FACE_SRGB: the knoll's measured top and cut face) by the ground's
                    // slope, with angular tabular chips of chert rubble (5-30 cm talus, the
                    // guide's estimate; here the finer gravel, 4-8 cm), lighter or darker
                    // than the soil, each faded to its mean where a pixel spans it.
                    let up = clamp(normalize(in.normal).y, 0.0, 1.0);
                    let base = mix(PR_CHERT_FACE, PR_CHERT_TOP, smoothstep(0.62, 0.85, up));
                    soil = base * (0.86 + 0.24 * clod + 0.16 * (grit - 0.5)) * mix(vec3<f32>(1.0), vec3<f32>(1.06, 1.04, 1.02), crust);
                    let cq = q * 16.0;
                    let cell = cq - fract(cq); // (`floor` is the mat's local above)
                    let ch = pr_hash3(vec3<f32>(cell, 21.0));
                    let fq = fract(cq) - vec2<f32>(0.5);
                    let turn = ch * 6.283;
                    let rq = vec2<f32>(fq.x * cos(turn) - fq.y * sin(turn), fq.x * sin(turn) + fq.y * cos(turn));
                    let chip = step(0.55, ch) * (1.0 - step(0.3, abs(rq.x) + 1.6 * abs(rq.y)));
                    let tone = mix(0.7, 1.25, pr_hash3(vec3<f32>(cell, 22.0)));
                    soil = soil * mix(1.0, tone, chip * mid);
                }
                let sprout = smoothstep(0.72, 0.9, tuft) * in.uv.y * 3.0;
                s.albedo = mix(soil, live, clamp(sprout, 0.0, 1.0));
            }
            s.ao = mix(1.0, 0.55 + 0.45 * smoothstep(0.25, 0.7, straw), fine) * mix(0.85, 1.0, green);
            s.rough = 0.9;
            // the mat lies on the ground: lit from above even where the eye grazes
            // it from below its plane (a patch's sheared plane past a brow).
            s.n = normalize(in.normal);
            n_light = s.n;
        } else {
            if ((m.flags & PR_MEADOW_LIVE) != 0u) {
                s.albedo = live;
                if ((inst.model >= PR_VEG_BASE + PR_VEG_MOUND && inst.model < PR_VEG_BASE + PR_VEG_MOUND_END) || (inst.model >= PR_VEG_BASE + PR_VEG_SPECIES && inst.model < PR_VEG_BASE + PR_VEG_SPECIES_END)) {
                    // a scrub mound's leaf clusters as grain where its mesh draws none (the
                    // clump cores between the leaves, the far level's clumps): two scales of
                    // lit clusters and dark gaps on the albedo and as a bump on the normal,
                    // each faded to its mean where a pixel spans it.
                    let fw = length(dpx) + length(dpy);
                    let p = in.world * 9.0;
                    let k1 = 1.0 - smoothstep(0.03, 0.12, fw);
                    let k2 = 1.0 - smoothstep(0.1, 0.4, fw);
                    let g1 = pr_noise3(p * 2.2);
                    let g2 = pr_noise3(p * 0.45 + vec3<f32>(5.0));
                    let gaps = mix(0.5, g1, k1) * 0.5 + mix(0.5, g2, k2) * 0.5;
                    s.albedo = s.albedo * (0.45 + 1.1 * smoothstep(0.2, 0.8, gaps));
                    s.ao = mix(0.6, 1.0, smoothstep(0.25, 0.6, gaps));
                    let e = 0.03;
                    let gx = pr_noise3((in.world + vec3<f32>(e, 0.0, 0.0)) * 4.0) - pr_noise3(in.world * 4.0);
                    let gy = pr_noise3((in.world + vec3<f32>(0.0, e, 0.0)) * 4.0) - pr_noise3(in.world * 4.0);
                    let gz = pr_noise3((in.world + vec3<f32>(0.0, 0.0, e)) * 4.0) - pr_noise3(in.world * 4.0);
                    let grad = vec3<f32>(gx, gy, gz) / e;
                    let bump = normalize(s.n - (grad - s.n * dot(grad, s.n)) * 0.12 * k2);
                    if (all(bump == bump)) {
                        s.n = bump;
                    }
                }
// sf:FOLIAGE_PHOTOREAL+
                // (`--foliage-photoreal`) Non-blob shrub & hedge cores (Polo Fields tea-tree
                // hedges, Twin Peaks coastal scrub mounds/species, neighborhood hedges): replace
                // solid charcoal sphere shading with fine multi-frequency leaf-cluster breakup,
                // perturbed twiggy micro-normals, porous AO floor, and backlit subsurface leaf
                // translucency (`blade_t`). Strictly skipped on grass mats (`PR_MEADOW_MAT`),
                // blades (`PR_BLADE_PBR`), and wildflower blooms (`m.params.x < 0.72`).
                if ((m.flags & PR_BLADE_PBR) == 0u && m.params.x >= 0.72) {
                    let fw_sh = length(dpx) + length(dpy);
                    let k_fine = 1.0 - smoothstep(0.008, 0.065, fw_sh);
                    let k_mid = 1.0 - smoothstep(0.035, 0.24, fw_sh);
                    let k_mac = 1.0 - smoothstep(0.16, 0.85, fw_sh);
                    let n_lf = pr_noise3(in.world * 22.0 + vec3<f32>(3.7, 9.1, 2.3));
                    let n_cl = pr_noise3(in.world * 7.4 + vec3<f32>(11.3, 4.7, 8.9));
                    let n_pf = pr_noise3(in.world * 2.4 + vec3<f32>(6.1, 13.7, 5.2));
                    let leaf_grain = mix(0.5, n_lf, k_fine) * 0.44 + mix(0.5, n_cl, k_mid) * 0.36 + mix(0.5, n_pf, k_mac) * 0.20;
                    let porous_open = smoothstep(0.24, 0.78, leaf_grain);
                    // Rescue over-crushed baked core vertex darkness into living shaded olive foliage.
                    let sh_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                    if (sh_lum < 0.056) {
                        let lift_k = smoothstep(0.056, 0.008, sh_lum);
                        let olive_floor = vec3<f32>(0.048, 0.068, 0.032);
                        s.albedo = mix(s.albedo, max(s.albedo * 1.55, olive_floor), lift_k * 0.78);
                    }
                    let tip_hue = mix(vec3<f32>(0.78, 0.88, 0.82), vec3<f32>(1.18, 1.16, 0.78), porous_open);
                    s.albedo = s.albedo * tip_hue * (0.76 + 0.48 * porous_open);
                    let up_wrap = clamp(s.n.y * 0.5 + 0.5, 0.0, 1.0);
                    s.ao = max(s.ao, 0.52) * mix(0.80, 1.04, porous_open * 0.65 + up_wrap * 0.35);
                    s.rough = clamp(mix(0.84, 0.62, porous_open * k_mid), 0.56, 0.90);
                    if (k_mid > 0.02) {
                        let es = 0.022;
                        let gx_s = pr_noise3((in.world + vec3<f32>(es, 0.0, 0.0)) * 13.5) - pr_noise3(in.world * 13.5);
                        let gy_s = pr_noise3((in.world + vec3<f32>(0.0, es, 0.0)) * 13.5) - pr_noise3(in.world * 13.5);
                        let gz_s = pr_noise3((in.world + vec3<f32>(0.0, 0.0, es)) * 13.5) - pr_noise3(in.world * 13.5);
                        let g_s = vec3<f32>(gx_s, gy_s, gz_s) / es;
                        let nb_s = normalize(s.n - (g_s - s.n * dot(g_s, s.n)) * 0.14 * k_mid);
                        if (all(nb_s == nb_s)) {
                            s.n = nb_s;
                        }
                    }
                    // Calibrated backlit chlorophyll translucency so sunlit & backlit shrubs glow warmly.
                    blade_t = select(max(s.albedo, vec3<f32>(0.028, 0.042, 0.016)), s.albedo, TRUE_SOURCES) * vec3<f32>(1.10, 1.24, 0.38) * mix(0.50, 1.08, porous_open);
                    blade_velvet = vec3<f32>(0.18, 0.24, 0.09) * (0.35 + 0.65 * porous_open);
                }
// sf:end
            } else {
                // dead straw: its own colour, each patch a little lighter or darker.
                s.albedo = in.color * (0.9 + 0.2 * f32(inst.variant & 255u) / 255.0);
                // Sidewalk planting beds (`Form::Bed`, species 16: `GROUND_PLANT_BASE + 16 * 12..17 * 12`).
                if (SF_PHOTO_TONEMAP && inst.model >= PR_YARD_ITEM_END + 192u && inst.model < PR_YARD_ITEM_END + 204u) {
                    pr_bed_mulch(&s, inst, in.local, in.world, dlx, dly, dpx, dpy);
                }
            }
            if ((m.flags & PR_BLADE_PBR) != 0u) {
                let along = clamp(in.uv.y, 0.0, 1.0);
                let across = in.uv.x * 2.0 - 1.0;
                let thick = (m.flags & PR_MEADOW_THICK) != 0u;
                let is_spec_blade = SF_DOLORES_OPTICS && inst.model >= PR_VEG_BASE + PR_VEG_SPECIMEN && inst.model < PR_VEG_BASE + PR_VEG_SPECIMEN_END;
                let spec_k = select(99u, inst.model - (PR_VEG_BASE + PR_VEG_SPECIMEN), is_spec_blade);
                let is_palm_blade = is_spec_blade && spec_k < 32u && ((PR_VEG_PALM_MASK >> spec_k) & 1u) != 0u;
                let is_shrub_spec = is_spec_blade && spec_k == 4u;
                // clump occlusion: inside a clump the base sees little sun and a
                // narrow cone of sky, so it is darker and cooler (sky-lit); the tips
                // stand in the open. (A blade's position along itself stands in for
                // its depth in the canopy.)
                // (`--no-city-grass`) the city's annual canopy carries its depth in its
                // vertex colours (vegetation_models.rs `canopy_light`): not again per blade;
                // its sky light falls down the canopy by height (`pr_annual_sky`).
                let annual = inst.model == PR_VEG_BASE + PR_VEG_ANNUAL;
                let open = select(clamp(0.3 + 0.7 * along, 0.0, 1.0), 1.0, annual);
                if (is_spec_blade) {
                    // (`--dolores-optics`) Curated palm frond & specimen foliage: `uv.y` encodes
                    // crown exposure (0 deep shadowed heart .. 1 outer sunlit frond tips).
                    let exp_f = smoothstep(0.04, 0.90, along);
                    s.albedo = s.albedo * mix(vec3<f32>(0.68, 0.74, 0.82), vec3<f32>(1.08, 1.05, 0.92), exp_f);
                    s.ao = mix(0.44, 1.0, exp_f);
                } else {
                    s.albedo = s.albedo * mix(vec3<f32>(0.68, 0.75, 0.85), vec3<f32>(1.0), open);
                    let root_c = select(mix(0.66, 1.0, smoothstep(-0.02, 0.24, in.local.y)), 1.0, annual);
                    s.ao = select(mix(0.45, 1.0, open) * root_c, pr_annual_sky(in.local.y), annual);
                }
                // the blade's keel (a V fold at the midrib), parallel ribs, and rolled margins as a
                // normal map: the across direction from the screen derivatives of u.
                let near = select(1.0 - smoothstep(6.0, 18.0, dist), 1.0 - smoothstep(22.0, 88.0, dist), is_spec_blade);
                let r1 = cross(dpy, n);
                let r2 = cross(n, dpx);
                let tq = r1 * duvx.x + r2 * duvy.x;
// lv:on+
                // (`--no-leaf-venation`) the model's venation program (props_leaf_vein.rs): a broad
                // leaf's own veins in place of the grass blade's keel and ribs; the parallel class keeps them.
                let lv = select(0u, pr_leaf_prog(inst.model), !thick && !is_spec_blade);
                if (lv > PR_LV_PARALLEL && near > 0.0) {
                    if (lv == PR_LV_PINNATE && dot(tq, tq) > 1e-24) {
                        // a pinnate leaf keeps the blade's V fold at its midrib (without the
                        // parallel ribs): the leaf's two halves take the light apart.
                        let t = normalize(tq);
                        let fold = sign(across) * 0.45 + across * abs(across) * 0.55;
                        let nb = normalize(s.n - t * fold * near);
                        if (all(nb == nb)) {
                            s.n = nb;
                        }
                    }
                    let vn = pr_leaf_vein(lv, in.uv, near, max(length(duvx), length(duvy)));
                    s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, vn.y, vn.z);
                    s.albedo = s.albedo * vn.x;
                } else {
// lv:end
                if (!thick && near > 0.0 && dot(tq, tq) > 1e-24) {
                    let t = normalize(tq);
                    let fold = sign(across) * 0.45 + across * abs(across) * 0.55 + 0.18 * sin(across * 28.0);
                    let nb = normalize(s.n - t * fold * near);
                    if (all(nb == nb)) {
                        s.n = nb;
                    }
                    // a paler midrib and faint parallel veins.
                    s.albedo = s.albedo * (1.0 + near * (0.2 * exp(-across * across * 60.0) + 0.05 * cos(across * 28.0)));
                }
// lv:on+
                }
// lv:end
                // dry, paler tips in the sun.
                s.albedo = s.albedo * (1.0 + 0.12 * smoothstep(0.75, 1.0, along));
                // Leaf optics. A green leaf's visible transmittance is close to its
                // reflectance in the green (about 0.1 at 550 nm) and far below it in
                // the blue and red, where chlorophyll absorbs (PROSPECT: Jacquemoud
                // and Baret 1990, Remote Sens. Environ. 34, 75-91; PROSPECT-D: Feret
                // et al. 2017, Remote Sens. Environ. 193, 204-215; measured leaves:
                // Woolley 1971, Plant Physiol. 47, 656-662), so light through a thin
                // blade is a saturated yellow-green. Dry straw transmits less and
                // warmer (brown pigments); a succulent leaf, thick and water-filled,
                // little. The cuticle's wax gives a weak, broad specular lobe (leaf
                // BRDF: Bousquet et al. 2005, Remote Sens. Environ. 98, 201-211):
                // dielectric F0 0.04, rough 0.5 to 0.6, not a plastic sheen.
                if (thick) {
                    blade_t = s.albedo * select(vec3<f32>(0.5, 0.6, 0.2) * 0.3, vec3<f32>(0.92, 0.95, 0.28) * mix(0.28, 0.62, along), is_spec_blade);
                    s.rough = select(0.38, 0.54, is_spec_blade);
                } else if ((m.flags & PR_MEADOW_LIVE) != 0u) {
                    // (the annual canopy's cured straw passes its own hue: `ANNUAL_STRAW_T`.)
                    if (is_spec_blade) {
                        blade_t = s.albedo * vec3<f32>(1.28, 1.22, 0.28) * mix(0.45, 1.32, along);
                        blade_velvet = vec3<f32>(0.24, 0.28, 0.12) * smoothstep(0.18, 0.95, along);
                        let fw_sp = max(length(dpx), length(dpy));
                        if (is_shrub_spec || !is_palm_blade) {
                            // Keep park hedge shrubs & woody broadleaf sprays naturally matte (no glossy plastic sheen).
                            s.rough = clamp(mix(0.84, 0.74, along), 0.72, 0.90);
                        } else {
                            let wax_r = mix(0.56, 0.46, along);
                            let a2_sp = wax_r * wax_r;
                            s.rough = sqrt(min(sqrt(a2_sp * a2_sp + 0.14 * smoothstep(0.015, 0.12, fw_sp)), 0.88));
                        }
                    } else {
                        blade_t = select(s.albedo * vec3<f32>(0.95, 0.9, 0.3) * 0.9, s.albedo * PR_ANNUAL_T, annual);
                        blade_velvet = vec3<f32>(0.22, 0.26, 0.10) * smoothstep(0.25, 0.95, along);
                        s.rough = 0.55;
                    }
                } else {
                    blade_t = s.albedo * vec3<f32>(0.75, 0.6, 0.35) * 0.6;
                    s.rough = 0.72;
                }
            }
// po:on+
            if (SF_GAME_CINEMATIC && inst.model >= PR_SB_PLANT_BASE && inst.model < PR_SB_PLANT_END) {
                // (`--game-cinematic`) Terraced switchback botanicals (evaluated AFTER `PR_BLADE_PBR`
                // so switchback leaves keep calibrated translucency & cavity AO): 3D micro-floret
                // petal breakup, soft organic normal perturbation, inner-bush AO, golden backlit &
                // oblique petal translucency, and rain-wetted cuticle sheen.
                let sb_live = (m.flags & PR_MEADOW_LIVE) != 0u;
                let sb_flower = !sb_live && m.params.x < 0.75;
                let sb_leaf = sb_live && m.params.x < 0.75;
                let sb_core = sb_live && m.params.x >= 0.75;
                let fw_sb = length(dpx) + length(dpy);
                let sb_near = 1.0 - smoothstep(0.004, 0.045, fw_sb);
                let sb_wet = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
                let r_bush = clamp(length(in.local.xz) / 0.52, 0.0, 1.0);
                if (sb_flower) {
                    let h_open = clamp(0.65 * smoothstep(0.05, 0.76, in.local.y) + 0.35 * r_bush, 0.0, 1.0);
                    let f1 = pr_noise3(in.world * 34.0 + vec3<f32>(2.3, 5.1, 7.9));
                    let f2 = pr_noise3(in.world * 86.0 + vec3<f32>(8.7, 1.9, 4.3));
                    let petal_var = mix(1.0, 0.78 + 0.44 * (0.62 * f1 + 0.38 * f2), sb_near);
                    s.albedo = s.albedo * petal_var * mix(vec3<f32>(0.76, 0.72, 0.80), vec3<f32>(1.08, 1.04, 0.98), h_open);
                    s.ao = s.ao * mix(0.42, 1.04, h_open) * mix(1.0, 0.78 + 0.30 * f1, sb_near);
                    s.rough = clamp(mix(0.64, 0.36, sb_wet) + (f2 - 0.5) * 0.14 * sb_near, 0.30, 0.82);
                    if (sb_near > 0.01) {
                        let e_p = 0.009;
                        let px_p = pr_noise3((in.world + vec3<f32>(e_p, 0.0, 0.0)) * 42.0) - f1;
                        let py_p = pr_noise3((in.world + vec3<f32>(0.0, e_p, 0.0)) * 42.0) - f1;
                        let pz_p = pr_noise3((in.world + vec3<f32>(0.0, 0.0, e_p)) * 42.0) - f1;
                        let p_nb = normalize(s.n + vec3<f32>(px_p, py_p, pz_p) * (0.65 * sb_near));
                        if (all(p_nb == p_nb)) {
                            s.n = p_nb;
                        }
                    }
                    blade_t = s.albedo * vec3<f32>(1.22, 1.06, 0.92) * 0.95;
                    blade_velvet = vec3<f32>(0.34, 0.30, 0.28) * (0.35 + 0.65 * h_open);
                } else if (sb_leaf) {
                    let h_open = clamp(0.65 * smoothstep(-0.04, 0.48, in.local.y) + 0.35 * r_bush, 0.0, 1.0);
                    let lm = pr_noise3(in.world * 26.0 + vec3<f32>(4.1, 2.7, 6.3));
                    s.albedo = s.albedo * mix(1.0, 0.84 + 0.32 * lm, sb_near);
                    s.ao = s.ao * mix(0.36, 1.02, h_open);
                    s.rough = clamp(mix(0.56, 0.30, sb_wet) + (lm - 0.5) * 0.10 * sb_near, 0.26, 0.78);
                    blade_t = s.albedo * vec3<f32>(1.04, 1.06, 0.28) * 1.05;
                    blade_velvet = vec3<f32>(0.24, 0.30, 0.12) * (0.25 + 0.75 * h_open);
                } else if (sb_core) {
                    s.ao = s.ao * mix(0.24, 0.68, smoothstep(-0.05, 0.42, in.local.y));
                    s.rough = mix(0.92, 0.58, sb_wet);
// sf:FOLIAGE_PHOTOREAL+
                    // Keep switchback hedge cores airy & backlit rather than crushed black mass.
                    s.ao = max(s.ao, mix(0.46, 0.82, smoothstep(-0.05, 0.42, in.local.y)));
                    blade_t = max(blade_t, select(max(s.albedo, vec3<f32>(0.028, 0.042, 0.016)), s.albedo, TRUE_SOURCES) * vec3<f32>(1.04, 1.18, 0.36) * 0.72);
// sf:end
                }
                if (sb_wet > 0.03) {
                    s.albedo = s.albedo * mix(1.0, 0.78, sb_wet);
                }
            }
// po:end
            // (`--bed-variety`, eo-props bed_variety.rs `SPENT_BIT` 256) some of a bush's flower
            // heads gone over: brown by clumps a hand wide.
            if (inst.model >= PR_SB_PLANT_BASE && inst.model < PR_SB_PLANT_END && (inst.variant & 256u) != 0u
                && (m.flags & PR_MEADOW_LIVE) == 0u && m.params.x < 0.75) {
                let gone = smoothstep(0.46, 0.56, pr_noise3(in.world * 7.0 + vec3<f32>(3.1, 9.2, 4.7)));
                let lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                s.albedo = mix(s.albedo, vec3<f32>(1.35, 0.95, 0.55) * lum * 0.55, gone);
                s.rough = mix(s.rough, 0.9, gone);
            }
        }
    }
    // Golden Gate Park close-up botanicals, mallard plumage, and park furniture micro-PBR.
    let is_park_bedding = inst.model >= PR_HUMMINGBIRD - 3u && inst.model < PR_HUMMINGBIRD;
    let is_park_monkey = PR_BANK_FLOWERS && inst.model >= PR_MONKEYFLOWER_BASE && inst.model < PR_MONKEYFLOWER_BASE + 3u;
    let is_park_verge_item = pr_verge(inst) && !pr_blackbird(inst);
    if (is_park_verge_item && inst.lamp != 0u) {
        s.albedo = s.albedo * srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
    }
    if (is_park_bedding || is_park_monkey || is_park_verge_item) {
        let fw = length(dpx) + length(dpy);
        let near_k = 1.0 - smoothstep(0.0025, 0.026, fw);
        // 4K macro-detail octave: unlocks sub-mm tertiary veins, petal trichomes & bark fibres at 3840x2160.
        let ultra_k = 1.0 - smoothstep(0.0005, 0.0052, fw);
        let mottle = pr_noise3(in.world * 22.0 + vec3<f32>(3.1, 1.7, 5.3));
        let is_green_leaf = s.albedo.g > max(s.albedo.r, s.albedo.b) * 1.04;
        let is_leaf_litter = PR_VERGE_LIFE && inst.model == PR_VERGE_BASE + 9u;
        let is_bed_mulch = is_park_bedding && !is_green_leaf && in.local.y < 0.026 && s.albedo.r < 0.34 && s.albedo.r >= s.albedo.b && s.albedo.r < s.albedo.g * 1.95;
        if (is_park_bedding || is_park_monkey) {
            let ph = st_hash(floor(inst.pos.xz * 20.0) + vec2<f32>(1.7, 4.3));
            let pv = st_hash(floor(inst.pos.xz * 20.0) + vec2<f32>(8.9, 2.1));
            if (is_green_leaf) {
                // Organic per-plant leaf-age chlorophyll variety & deep grounded soil-contact root AO.
                let plant_tint = mix(vec3<f32>(0.78, 0.90, 0.78), vec3<f32>(1.16, 1.08, 0.84), ph) * (0.84 + 0.30 * pv);
                let canopy_ao = mix(0.56, 1.04, smoothstep(0.0, 0.22, in.local.y));
                s.albedo = s.albedo * plant_tint;
                s.ao = s.ao * canopy_ao;
            } else if (!is_bed_mulch) {
                let bloom_shift = mix(vec3<f32>(0.90, 0.88, 0.92), vec3<f32>(1.08, 1.04, 0.96), ph);
                s.albedo = s.albedo * bloom_shift * (0.88 + 0.24 * pv);
                s.ao = s.ao * mix(0.76, 1.02, smoothstep(0.0, 0.16, in.local.y));
            }
        }
        if (is_leaf_litter || is_bed_mulch) {
            // Matte dried eucalyptus leaves, shredded bark strips, twigs, and organic bed mulch
            // with 4K fibrous bark micro-striations and flush soil-contact AO.
            let bark_g = pr_noise3(in.world * 38.0 + vec3<f32>(5.2, 2.1, 8.7));
            let fibre = select(0.5, pr_noise3(in.world * 115.0 + vec3<f32>(1.9, 7.3, 4.1)), ultra_k > 0.01);
            s.albedo = s.albedo * mix(1.0, 0.80 + 0.36 * (0.55 * bark_g + 0.30 * mottle + 0.15 * fibre), near_k);
            s.rough = clamp(0.84 + 0.12 * (bark_g - 0.5) + 0.06 * (fibre - 0.5) * ultra_k, 0.74, 0.96);
            s.ao = s.ao * mix(0.68, 1.0, smoothstep(0.0, 0.018, in.local.y));
            if (near_k > 0.01) {
                let gu = (bark_g - 0.5) * 0.42 * near_k + (fibre - 0.5) * 0.28 * ultra_k;
                let gv = (mottle - 0.5) * 0.30 * near_k + (fibre - 0.5) * 0.18 * ultra_k;
                s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, gu, gv);
            }
        } else if (is_green_leaf) {
            let is_lawn_sward = PR_VERGE_LIFE && inst.model == PR_VERGE_BASE + 6u;
            if (is_lawn_sward) {
                // Terrain-calibrated sunlit velvety turf shading with longitudinal blade-rib relief,
                // backlit golden-chlorophyll SSS, and grazing sunlit velvet sheen.
                let along = clamp(in.uv.y, 0.0, 1.0);
                let across = in.uv.x - 0.5;
                let turf_drift = pr_noise3(in.world * 1.35 + vec3<f32>(2.4, 0.0, 6.1));
                let lawn_n = normalize(mix(s.n, vec3<f32>(0.0, 1.0, 0.0), 0.84));
                if (near_k > 0.01) {
                    let rib = across * 0.24 * near_k + sin(across * 34.0) * 0.10 * ultra_k;
                    s.n = pr_uv_bump(lawn_n, dpx, dpy, duvx, duvy, rib, 0.0);
                } else {
                    s.n = lawn_n;
                }
                n_light = lawn_n;
                s.ao = s.ao * mix(0.88, 1.07, smoothstep(0.0, 0.78, along));
                s.albedo = s.albedo * (0.98 + 0.12 * mottle) * (0.96 + 0.14 * turf_drift);
                s.rough = clamp(0.74 + 0.10 * (mottle - 0.5), 0.62, 0.88);
                blade_t = s.albedo * vec3<f32>(0.96, 1.12, 0.28) * (0.28 + 0.48 * along);
                blade_velvet = vec3<f32>(0.34, 0.38, 0.14) * (0.20 + 0.80 * along);
            } else {
// lv:on+
                // (`--no-leaf-venation`) a verge form with a program of its own (props_leaf_vein.rs):
                // the bent grass and plantain parallel, the woodland ivy palmate; the roughness,
                // the root's occlusion, the light through the leaf and the sheen as before.
                let lv = pr_leaf_prog(inst.model);
                if (lv != 0u) {
                    let vn = pr_leaf_vein(lv, in.uv, near_k, max(length(duvx), length(duvy)));
                    s.albedo = s.albedo * (vn.x + 0.12 * near_k * (mottle - 0.5));
                    s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, vn.y + (mottle - 0.5) * 0.12 * near_k, vn.z);
                    s.rough = clamp(mix(0.72, 0.60, near_k) + 0.10 * (mottle - 0.5), 0.54, 0.84);
                    s.ao = s.ao * mix(0.66, 1.02, smoothstep(0.0, 0.08, in.local.y));
                    blade_t = s.albedo * vec3<f32>(0.78, 1.04, 0.22) * 0.50;
                    blade_velvet = vec3<f32>(0.26, 0.32, 0.14) * 0.75;
                } else {
// lv:end
                // Soft velvety botanical satin with organic curved arcuate pinnate venation,
                // 4K sub-mm reticulated tertiary vein web & serrated margin roll, grounded root AO,
                // backlit chlorophyll SSS, and grazing cuticle velvet sheen.
                let across = in.uv.x - 0.5;
                let abs_a = abs(across);
                let mid_env = exp(-across * across * 78.0) * (1.0 - smoothstep(0.74, 1.0, in.uv.y));
                let vein_mask = (1.0 - smoothstep(0.28, 0.49, abs_a)) * (1.0 - smoothstep(0.72, 0.98, in.uv.y)) * smoothstep(0.03, 0.16, in.uv.y);
                let arc_p = (in.uv.y - pow(abs_a + 1e-4, 1.32) * 0.88 + (mottle - 0.5) * 0.055) * 44.0;
                let lat_v = sin(arc_p) * vein_mask;
                let cell_n = select(0.5, pr_noise3(in.world * 125.0 + vec3<f32>(4.1, 2.3, 6.7)), ultra_k > 0.01);
                let retic = select(0.0, sin((in.uv.x * 46.0 + in.uv.y * 30.0) + mottle * 3.2) * (0.5 + 0.5 * cell_n), ultra_k > 0.01);
                let edge_serr = smoothstep(0.32, 0.48, abs_a) * sin(in.uv.y * 58.0 + mottle * 2.0);
                let vein = 1.0 + near_k * (0.12 * mid_env + 0.040 * lat_v + 0.15 * (mottle - 0.5)) + ultra_k * (0.028 * retic + 0.025 * (cell_n - 0.5));
                s.albedo = s.albedo * vein;
                s.rough = clamp(mix(0.72, 0.60, near_k) + 0.10 * (mottle - 0.5) + 0.05 * (cell_n - 0.5) * ultra_k, 0.54, 0.84);
                if (near_k > 0.01) {
                    let d_arc = cos(arc_p) * vein_mask;
                    let gu = (across * mid_env * 1.45 - d_arc * sign(across) * 0.12 + (mottle - 0.5) * 0.15) * near_k
                        + (edge_serr * 0.18 + (cell_n - 0.5) * 0.16) * ultra_k;
                    let gv = (d_arc * 0.15 + (mottle - 0.5) * 0.12) * near_k
                        + (retic * 0.11 + (cell_n - 0.5) * 0.12) * ultra_k;
                    s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, gu, gv);
                }
                if (is_park_verge_item) {
                    s.ao = s.ao * mix(0.66, 1.02, smoothstep(0.0, 0.08, in.local.y));
                }
                blade_t = s.albedo * vec3<f32>(0.78, 1.04, 0.22) * select(0.50, 0.70, is_park_bedding || is_park_monkey);
                blade_velvet = vec3<f32>(0.26, 0.32, 0.14) * select(0.75, 1.0, is_park_bedding || is_park_monkey);
// lv:on+
                }
// lv:end
            }
        } else if (is_park_bedding || is_park_monkey) {
            // Velvety flower petals & crimson salvia calyces: silky petal-rib micro-normals,
            // 4K epidermal trichome velvet grain, luminous backlit translucency & rim sheen.
            let flute = cos(in.uv.x * 26.0 + mottle * 2.2);
            let trich = select(0.5, pr_noise3(in.world * 145.0 + vec3<f32>(7.4, 3.1, 2.8)), ultra_k > 0.01);
            s.albedo = s.albedo * (mix(1.0, 0.90 + 0.20 * mottle + 0.045 * flute, near_k) + 0.05 * (trich - 0.5) * ultra_k);
            s.rough = clamp(0.60 + 0.10 * (mottle - 0.5) + 0.07 * (trich - 0.5) * ultra_k, 0.48, 0.76);
            if (near_k > 0.01) {
                let gu = flute * 0.20 * near_k + (trich - 0.5) * 0.20 * ultra_k;
                let gv = (mottle - 0.5) * 0.13 * near_k + (trich - 0.5) * 0.14 * ultra_k;
                s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, gu, gv);
            }
            blade_t = s.albedo * vec3<f32>(1.04, 0.72, 0.54) * 0.78;
            blade_velvet = vec3<f32>(0.42, 0.28, 0.20);
        }
    }
// po:on+
    else if (pr_mallard(inst)) {
        let fw = length(dpx) + length(dpy);
        let fk = 1.0 - smoothstep(0.002, 0.018, fw);
        let is_drake = inst.model == PR_HUMMINGBIRD + 1u;
        let nv = clamp(dot(s.n, v), 0.0, 1.0);
        if (is_drake && in.local.y > 0.172 && in.local.z > 0.075 && s.albedo.g > s.albedo.r * 1.15) {
            // Structural iridescence on drake mallard head: emerald-green -> peacock teal -> deep indigo.
            let irid_emerald = vec3<f32>(0.018, 0.135, 0.056);
            let irid_teal = vec3<f32>(0.010, 0.078, 0.095);
            let irid_indigo = vec3<f32>(0.012, 0.018, 0.048);
            let shift = mix(mix(irid_indigo, irid_teal, smoothstep(0.12, 0.45, nv)), irid_emerald, smoothstep(0.42, 0.82, nv));
            s.albedo = mix(s.albedo, shift, 0.78);
            s.rough = 0.24;
            s.metal = 0.12;
        } else if (s.albedo.b > s.albedo.r * 1.40 && s.albedo.b > s.albedo.g * 1.12) {
            // Metallic royal-blue wing speculum with subtle violet edge sheen.
            let spec_c = mix(vec3<f32>(0.028, 0.022, 0.12), vec3<f32>(0.022, 0.085, 0.28), smoothstep(0.20, 0.75, nv));
            s.albedo = mix(s.albedo, spec_c, 0.65);
            s.rough = 0.26;
            s.metal = 0.18;
        } else if (in.local.z < 0.195) {
            // Fine waterproof feather-barb & flank vermiculation grain.
            let f_noise = pr_noise3(in.local * 44.0 + vec3<f32>(2.1, 4.7, 1.3));
            let barb = sin(in.local.z * 210.0 + f_noise * 2.8) * 0.5 + 0.5;
            s.albedo = s.albedo * mix(1.0, 0.88 + 0.22 * mix(f_noise, barb, 0.55), fk);
            s.rough = clamp(s.rough + 0.06 * (f_noise - 0.5), 0.42, 0.68);
        }
    } else if (PR_VERGE_LIFE && inst.model > PR_BLACKBIRD + 1u) {
        // Golden Gate Park timber benches, dark-green fluted lampposts, and iron bollards
        // with grounded turf/soil-contact AO and redwood slat grain relief.
        let fw = length(dpx) + length(dpy);
        let fk = 1.0 - smoothstep(0.004, 0.035, fw);
        let base_grime = (1.0 - smoothstep(0.0, 0.30, max(in.local.y, 0.0))) * 0.24;
        s.ao = s.ao * mix(0.56, 1.0, smoothstep(-0.02, 0.24, in.local.y));
        if (s.metal < 0.10 && s.rough > 0.50) {
            // Weathered redwood/cedar bench slats: horizontal wood-grain fibres & micro-normal bump along local X.
            let grain = pr_noise3(vec3<f32>(in.local.x * 5.0, in.local.y * 42.0, in.local.z * 38.0));
            let streak = pr_noise3(vec3<f32>(in.local.x * 1.4, in.local.y * 18.0, in.local.z * 16.0));
            s.albedo = s.albedo * mix(1.0, 0.82 + 0.30 * (0.6 * grain + 0.4 * streak), fk);
            s.rough = clamp(0.68 + 0.14 * (1.0 - grain), 0.58, 0.88);
            if (fk > 0.01) {
                s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, (streak - 0.5) * 0.14 * fk, (grain - 0.5) * 0.28 * fk);
            }
        } else if (s.metal >= 0.25) {
            // Cast-iron scrollwork & dark park-green enamel micro-grain with base splash grime.
            let cast_g = pr_noise3(in.world * 24.0 + vec3<f32>(1.3, 6.7, 2.9));
            s.albedo = s.albedo * mix(0.92 + 0.16 * cast_g, 0.72, base_grime);
            s.rough = clamp(s.rough + 0.08 * (cast_g - 0.5) + base_grime * 0.45, 0.28, 0.82);
        }
    }
    if (!allow_cut && (m.flags & PR_ROCK) != 0u) {
        // rock grain: two octaves of value noise in world metres (mottle and
        // pitting), on the albedo and as a bump on the normal, faded out where
        // a pixel spans more than its cell.
        let fw = length(dpx) + length(dpy);
        let k = 1.0 - smoothstep(0.05, 0.4, fw);
        let g = pr_noise3(in.world * 2.3) * 0.65 + pr_noise3(in.world * 9.0) * 0.35;
        let coarse = pr_noise3(in.world * 0.6) * 0.6 + pr_noise3(in.world * 0.17) * 0.4;
        // lichen and soil stain on the upward faces (grey-olive), darker in the coarse lows.
        let up = clamp(s.n.y, 0.0, 1.0);
        let stain = smoothstep(0.55, 0.8, pr_noise3(in.world * 1.1 + vec3<f32>(7.0))) * up * 0.6;
        // (a narrow spread, 0.82-1.18 fine and 0.85-1.15 coarse: a wider one reads as
        // pockmarks on a smooth slab at 1.7 m.)
        s.albedo = s.albedo * mix(1.0, 0.82 + 0.36 * g, k) * (0.85 + 0.3 * coarse);
        if ((inst.lamp >> 24u) == PR_TIP_RIBBON) {
            // the flora pass's ribbon chert (eo_landmarks::flora TIP_RIBBON): hard red
            // chert beds 2-10 cm thick parted by thin dark shale, folded (field guide
            // 4.1: "highly folded bedded chert", chevron folds; beds 2.5-5 cm on
            // average, secondary source). The beds dip by the block's yaw; folds are
            // a sine of a few metres along the strike; each bed its own value; the
            // partings fade to the beds' mean where a pixel spans a bed.
            let fw = length(dpx) + length(dpy);
            let dip = vec3<f32>(sin(inst.yaw) * 0.7, 1.0, cos(inst.yaw) * 0.7);
            let strike = normalize(vec3<f32>(cos(inst.yaw), 0.0, -sin(inst.yaw)));
            let along = dot(in.world, strike);
            let fold = 0.35 * sin(along * 1.7 + inst.yaw * 3.0) + 0.12 * sin(along * 4.3);
            let beds = (dot(in.world, normalize(dip)) + fold) / 0.06;
            let bed = floor(beds);
            let f = fract(beds);
            let kb = 1.0 - smoothstep(0.02, 0.09, fw);
            let value = 0.82 + 0.34 * pr_hash3(vec3<f32>(bed, 5.0, 9.0));
            let parting = 1.0 - 0.55 * (1.0 - smoothstep(0.0, 0.12, f)) ;
            s.albedo = s.albedo * mix(0.92, value * parting, kb);
            // the beds stand proud of the partings: a groove in the normal.
            let gdir = normalize(dip);
            let groove = (1.0 - smoothstep(0.0, 0.12, f)) * kb;
            let nb = normalize(s.n + gdir * groove * 0.35);
            if (all(nb == nb)) {
                s.n = nb;
            }
        }
        if ((inst.lamp >> 24u) == PR_TIP_SCALY) {
            // Franciscan serpentinite / coastal bluff rock: matte multi-octave
            // fractured foliation and mineral grain (avoiding glossy iso-contour
            // loops that read as cel-shaded Voronoi cobwebs).
            let fw = length(dpx) + length(dpy);
            let ks = 1.0 - smoothstep(0.03, 0.22, fw);
            let fol = normalize(vec3<f32>(cos(inst.yaw), 0.35, sin(inst.yaw)));
            let p = in.world * 2.2;
            let along = dot(p, fol);
            let q = p - fol * along * 0.62;
            let warp = vec3<f32>(
                pr_noise3(in.world * 1.4 + vec3<f32>(2.1, 5.7, 1.3)),
                pr_noise3(in.world * 1.4 + vec3<f32>(8.3, 1.9, 6.4)),
                pr_noise3(in.world * 1.4 + vec3<f32>(4.7, 9.1, 3.2)),
            ) - vec3<f32>(0.5);
            let f0 = pr_noise3(q * 1.5 + warp * 0.85 + vec3<f32>(along * 0.35));
            let f1 = pr_noise3(in.world * 5.2 + warp * 1.4 + vec3<f32>(13.0, 4.0, 7.0));
            let f2 = pr_noise3(in.world * 15.0 + vec3<f32>(3.7, 11.2, 8.9));
            let grain = 0.52 * f0 + 0.32 * f1 + 0.16 * f2;
            let fissure = smoothstep(0.72, 0.92, abs(f0 - f1) * 2.1);
            s.albedo = s.albedo * mix(1.0, (0.82 + 0.34 * grain) * (1.0 - 0.16 * fissure), ks);
            let rust = smoothstep(0.58, 0.86, pr_noise3(in.world * 0.85 + vec3<f32>(3.0, 7.0, 2.0))) * clamp(s.n.y, 0.0, 1.0) * 0.28;
            s.albedo = mix(s.albedo, vec3<f32>(dot(s.albedo, vec3<f32>(0.33))) * vec3<f32>(1.18, 1.04, 0.86), rust);
            // Weathered coastal Franciscan rock stays matte (0.80..0.94 roughness).
            s.rough = clamp(mix(0.84, 0.94, fissure) + (0.5 - f1) * 0.08, 0.78, 0.96);
        }
        s.albedo = mix(s.albedo, vec3<f32>(dot(s.albedo, vec3<f32>(0.33))) * vec3<f32>(1.05, 1.08, 0.9), stain);
        let e = 0.035;
        let n0 = pr_noise3(in.world * 6.5) * 0.65 + pr_noise3(in.world * 19.0) * 0.35;
        let gx = (pr_noise3((in.world + vec3<f32>(e, 0.0, 0.0)) * 6.5) * 0.65 + pr_noise3((in.world + vec3<f32>(e, 0.0, 0.0)) * 19.0) * 0.35) - n0;
        let gy = (pr_noise3((in.world + vec3<f32>(0.0, e, 0.0)) * 6.5) * 0.65 + pr_noise3((in.world + vec3<f32>(0.0, e, 0.0)) * 19.0) * 0.35) - n0;
        let gz = (pr_noise3((in.world + vec3<f32>(0.0, 0.0, e)) * 6.5) * 0.65 + pr_noise3((in.world + vec3<f32>(0.0, 0.0, e)) * 19.0) * 0.35) - n0;
        let grad = vec3<f32>(gx, gy, gz) / e;
        let bump = normalize(s.n - (grad - s.n * dot(grad, s.n)) * 0.032 * k);
        if (all(bump == bump)) {
            s.n = bump;
        }
    }
    if (SF_DOLORES_OPTICS && m.flags == 0u && inst.model >= PR_VEG_BASE + PR_VEG_SPECIMEN && inst.model < PR_VEG_BASE + PR_VEG_SPECIMEN_END) {
        // (`--dolores-optics`) Curated park palm & specimen bark relief + grounded root-collar
        // contact AO (`in.local.y` in 0..0.55 m): weathered silver-brown ringed Washingtonia bark
        // & diamond Canary Island date palm leaf-base lattice (`uv = [azimuth 0..1, height_m]`).
        let sp_k = inst.model - (PR_VEG_BASE + PR_VEG_SPECIMEN);
        let is_palm_sp = sp_k < 32u && ((PR_VEG_PALM_MASK >> sp_k) & 1u) != 0u;
        let root_f = smoothstep(-0.06, 0.55, in.local.y);
        s.ao = s.ao * mix(0.56, 1.0, root_f);
        if (is_palm_sp) {
            let pseed = st_hash(inst.pos.xz * 0.41 + vec2<f32>(2.7, 8.3));
            let fw_t = max(length(dpx), length(dpy));
            let keep_b = 1.0 - smoothstep(0.015, 0.16, fw_t);
            // Warm weathered silver-brown California palm bark lift (never crushed charcoal).
            let weathered = mix(s.albedo * 1.52, vec3<f32>(0.155, 0.138, 0.116), 0.32) * mix(0.82, 1.0, root_f);
            if (sp_k == PR_VEG_DATE_PALM) {
                let a = in.uv.x * 18.0;
                let b = in.uv.y / 0.19;
                let dp = fract(vec2<f32>(a + b, a - b)) - vec2<f32>(0.5);
                let groove = smoothstep(0.56, 0.96, 2.0 * max(abs(dp.x), abs(dp.y))) * keep_b;
                let fib = st_noise(vec2<f32>(in.uv.x * 36.0 + pseed * 5.0, in.uv.y * 4.5));
                s.albedo = weathered * mix(0.90 + 0.22 * fib, 0.56, groove);
                s.ao = s.ao * (1.0 - 0.36 * groove);
                s.rough = clamp(0.86 + 0.10 * groove, 0.84, 0.98);
                let nb = normalize(s.n + vec3<f32>(0.0, (dp.x - dp.y) * 0.36 * keep_b, 0.0));
                s.n = select(s.n, nb, all(nb == nb));
            } else {
                let ring_p = in.uv.y * 22.0 + 1.8 * st_noise(vec2<f32>(in.uv.x * 8.0, in.uv.y * 0.7 + pseed * 9.0));
                let scar = sin(ring_p);
                let fissure = smoothstep(0.54, 0.88, st_noise(vec2<f32>(in.uv.x * 42.0 + pseed * 7.0, in.uv.y * 1.4)));
                s.albedo = weathered * (0.94 + 0.14 * scar * keep_b) * (1.0 - 0.22 * fissure * keep_b);
                s.ao = s.ao * (1.0 - 0.20 * fissure * keep_b - 0.10 * max(-scar, 0.0) * keep_b);
                s.rough = clamp(0.86 + 0.09 * fissure, 0.84, 0.96);
                let nb = normalize(s.n + vec3<f32>(0.0, 0.24 * cos(ring_p) * keep_b, 0.0));
                s.n = select(s.n, nb, all(nb == nb));
            }
        } else {
            s.albedo = s.albedo * mix(0.78, 1.0, root_f);
        }
    } else if (SF_DOLORES_OPTICS && is_park_bark) {
        // (`--dolores-optics`) Textured PBR park palm & hardwood bark: gentle grounded root-collar
        // contact AO (`in.local.y` in 0..0.55 m) + weathered California silver-taupe sky-fill bounce.
        let root_f = smoothstep(-0.06, 0.55, in.local.y);
        let bseed = st_hash(inst.pos.xz * 0.41 + vec2<f32>(2.7, 8.3));
        s.ao = s.ao * mix(0.72, 1.0, root_f);
        s.albedo = s.albedo * mix(vec3<f32>(0.94, 0.96, 1.00), vec3<f32>(1.06, 1.02, 0.94), bseed) * mix(0.88, 1.0, root_f);
        s.rough = clamp(s.rough, 0.78, 0.98);
    }
// po:end
// sf:FOLIAGE|PALM+
    var palm_leaf = -1.0;
// sf:end
// sf:PALM+
    if (inst.model == PR_PALM) {
        palm_leaf = pr_palm(&s, inst, in.local, in.uv, n, v, dpx, dpy, duvx, duvy, dlx, dly); // (`--palm-detail`)
    }
// sf:end
// sf:WEATHER_FX+
    if (((m.flags & PR_LEAF) != 0u || is_park_leaf) && sky_weather_fx_on(skyu.cirrus)) {
        // Subtle normal shimmer in sync with leaf flutter so wet/sunlit leaves catch light as they wiggle.
        let ws = pr.wire.w;
        let lt = pr.lens.z * (6.5 + 8.5 * ws);
        let lp = dot(in.local, vec3<f32>(5.3, 4.1, 6.2)) + in.uv.x * 3.1;
        let tilt = (0.02 + 0.06 * ws) * sin(lt + lp);
        s.n = normalize(s.n + vec3<f32>(pr.wind.x * tilt, tilt * 0.35, pr.wind.y * tilt));
        if (skyu.wet.x > 0.05) {
            // Rain-wetted foliage darkens into deep rain-soaked coastal olive-green with soft
            // waxy cuticle sheen (kept well above the 0.36 SSR cutoff; card5 Pin 9).
            let lw = skyu.wet.x;
            let lw_dk = select(0.86, 0.56, SF_PHOTOREAL);
            let lw_t = select(lw, smoothstep(0.08, 0.45, lw), SF_PHOTOREAL);
            s.albedo = s.albedo * mix(1.0, lw_dk, lw_t);
            s.rough = mix(s.rough, min(s.rough, 0.54), lw * 0.5);
        }
    }
// sf:end
// sf:AAA_DETAIL+
    if (SF_AAA_DETAIL) {
        let is_wild_shrub = (inst.model >= PR_VEG_BASE + 3u && inst.model < PR_VEG_BASE + PR_VEG_GRASS)
            || (inst.model >= PR_VEG_BASE + PR_VEG_MOUND && inst.model < PR_VEG_BASE + PR_VEG_MOUND_END)
            || (inst.model >= PR_VEG_BASE + PR_VEG_SPECIES && inst.model < PR_VEG_BASE + PR_VEG_SPECIES_END);
// po:on+
        if (inst.model == PR_TACTILE_PAD) {
            // Tone down overly loud canary-yellow ADA tactile curb pads with realistic SF
            // street dust, subtle tire/foot wear, and matte polymer roughness (`05b`).
            let pad_dust = st_noise(in.world.xz * 2.6 + vec2<f32>(3.1, 7.4)) * 0.65
                + st_noise(in.world.xz * 10.5 + vec2<f32>(1.7, 5.3)) * 0.35;
            let dust_w = clamp(0.18 + 0.26 * pad_dust, 0.0, 0.52);
            let muted_ochre = vec3<f32>(0.36, 0.26, 0.055);
            let street_dust = vec3<f32>(0.18, 0.175, 0.165);
            s.albedo = mix(mix(s.albedo, muted_ochre, 0.58), street_dust, dust_w);
            s.rough = max(s.rough, 0.78);
        }
// po:end
        if ((m.flags & PR_LEAF) != 0u) {
            // (`--leaf-palette`, `SF_AAA_LEAF_PALETTE`; look.rs `AAA_LEAF_PALETTE`)
            if (SF_AAA_LEAF_PALETTE && !box_leaf) {
                // Coastal California botanical palette for near/mid street & park trees:
                // natural deep olive/cypress/eucalyptus/plane tones that stay rich and grounded
                // inside shaded skyscraper canyons (`04`) and hillside streets (`05a`, `05b`).
                let h0 = st_hash(floor(inst.pos.xz * 0.5) + vec2<f32>(3.7, 9.1));
                let h1 = st_hash(floor(inst.pos.xz * 0.5) + vec2<f32>(11.3, 2.9));
                let h2 = st_hash(floor(inst.pos.xz * 0.5) + vec2<f32>(5.9, 17.3));
                var sp_c: vec3<f32>;
                if (h0 < 0.22) {
                    sp_c = vec3<f32>(0.066, 0.082, 0.048); // Mediterranean olive / holm oak
                } else if (h0 < 0.44) {
                    sp_c = vec3<f32>(0.042, 0.058, 0.036); // Monterey cypress / coast live oak
                } else if (h0 < 0.62) {
                    sp_c = vec3<f32>(0.060, 0.078, 0.064); // silvery blue-gum eucalyptus
                } else if (h0 < 0.80) {
                    sp_c = vec3<f32>(0.072, 0.088, 0.046); // London plane / street sycamore
                } else if (h0 < 0.90) {
                    sp_c = vec3<f32>(0.048, 0.064, 0.038); // Monterey pine / coastal conifer
                } else {
                    sp_c = vec3<f32>(0.086, 0.082, 0.042); // late-summer warm olive accent
                }
                let sp_lum = max(dot(sp_c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                let sp_chroma = sp_c / sp_lum;
                let alb_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                let green_w = smoothstep(1.02, 1.24, s.albedo.g / max(s.albedo.r, 1e-4));
                let target_lum = clamp(mix(alb_lum, sp_lum * (0.90 + 0.24 * h1), 0.60), 0.042, 0.098);
                let cal_c = sp_chroma * target_lum * mix(vec3<f32>(0.95, 0.99, 1.04), vec3<f32>(1.06, 1.00, 0.90), h2);
                let cluster = st_noise(in.world.xz * 1.15 + vec2<f32>(in.world.y * 0.85, 0.0));
                let crown_h = smoothstep(2.0, 7.5, in.local.y);
                let crown_r = smoothstep(0.3, 2.8, length(in.local.xz));
                let outer = clamp(0.55 * crown_h + 0.45 * crown_r, 0.0, 1.0);
                let depth_tint = mix(vec3<f32>(0.84, 0.90, 0.96), vec3<f32>(1.06, 1.02, 0.90), outer);
                s.albedo = mix(s.albedo, cal_c * (0.84 + 0.30 * cluster) * depth_tint, green_w * 0.84);
                // Bounded interior canopy self-shadowing so shaded canyon/hill trees stay deep natural olive.
                s.ao = s.ao * mix(0.60, 1.0, clamp(0.65 * outer + 0.35 * cluster, 0.0, 1.0));
                let dry_leaf = 1.0 - select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
                s.rough = max(s.rough, 0.84 * dry_leaf);
            }
        } else if (is_wild_shrub) {
            // Diversify & soften coastal scrub mounds toward California coyote-brush, sagebrush & chaparral.
            let g_exc = smoothstep(1.12, 1.50, s.albedo.g / max(s.albedo.r, 1e-4));
            let sl = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            let hs = st_hash(floor(inst.pos.xz * 0.7) + vec2<f32>(4.1, 8.3));
            let hs2 = st_hash(floor(inst.pos.xz * 0.7) + vec2<f32>(13.7, 2.9));
            let scrub_c = mix(
                mix(vec3<f32>(0.072, 0.090, 0.056), vec3<f32>(0.088, 0.098, 0.082), hs),
                vec3<f32>(0.104, 0.096, 0.058),
                smoothstep(0.65, 1.0, hs2) * 0.65
            );
            let sc_l = max(dot(scrub_c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
            s.albedo = mix(s.albedo, scrub_c / sc_l * clamp(sl, 0.052, 0.108), g_exc * 0.75);
        } else if (inst.model == 7u && !SF_PALM) {
            // Street palm fallback detail when `--palm-detail` is off (`Quality::High`):
            // weathered diamond leaf-scar bark grain on the trunk and natural olive-green fronds.
            let pseed = st_hash(inst.pos.xz * 0.37 + vec2<f32>(3.1, 7.7));
            if (in.uv.x < 0.5) {
                let a = in.uv.x * 20.0;
                let b = in.local.y / 0.17;
                let pf = fract(vec2<f32>(a + b, a - b)) - vec2<f32>(0.5);
                let dm = 2.0 * max(abs(pf.x), abs(pf.y));
                let groove = smoothstep(0.62, 0.96, dm);
                let fw = max(length(dpx), length(dpy));
                let k = 1.0 - smoothstep(0.03, 0.12, fw);
                let grain = 0.85 + 0.30 * st_noise(vec2<f32>(a * 4.0, in.local.y * 2.2 + pseed * 7.0));
                let bark = mix(vec3<f32>(0.155, 0.135, 0.112), vec3<f32>(0.068, 0.054, 0.040), groove * k) * grain;
                s.albedo = mix(s.albedo, bark, 0.82);
                s.rough = 0.93;
                s.ao = s.ao * mix(1.0, mix(1.0, 0.62, groove), k);
            } else {
                let lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                let frond_g = smoothstep(1.02, 1.30, s.albedo.g / max(s.albedo.r, 1e-4));
                let target_f = vec3<f32>(0.062, 0.092, 0.044) * mix(vec3<f32>(0.90, 0.98, 1.06), vec3<f32>(1.10, 1.02, 0.84), pseed);
                let fl = max(dot(target_f, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
                s.albedo = mix(s.albedo, target_f / fl * clamp(lum, 0.045, 0.115), frond_g * 0.75);
                s.rough = max(s.rough, 0.62);
            }
        } else if (!pr_is_veg(inst.model)
            && inst.model != PR_TREE
            && inst.model != PR_PALM
            && inst.model != PR_TREE_BASIN
            && inst.model != PR_TACTILE_PAD
            && (m.flags & (PR_LENS | PR_PED_HAND | PR_PED_WALK | PR_LAMP_GLOW)) == 0u) {
            // Street furniture & hardware micro-PBR: satin painted enamel, brushed galvanized
            // steel, cast-iron micro-grain, retroreflective sign faces, and curb-splash grime,
            // protected by Tokuyoshi-Kaplanyan specular AA (`pr_dn`) so thin poles never sparkle.
            let grain = st_noise(in.world.xz * 14.0 + vec2<f32>(in.world.y * 9.5, 1.3));
            let weather = st_noise(in.world.xz * 2.8 + vec2<f32>(in.world.y * 2.1 + 7.1, 4.7));
            let base_grime = (1.0 - smoothstep(0.0, 0.55, max(in.local.y * inst.scale.y, 0.0))) * 0.22;
            let mid = inst.model;
            if ((m.flags & PR_PLATE) != 0u || mid == PR_SIGN_PLATE) {
                let plate_axis = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
                let sign_front = dot(plate_axis, v) > 0.0;
                if (sign_front && !SF_REF_LOOKDEV) {
                    let fa = pr_faces[min(inst.variant, max(u32(pr.lens.w), 1u) - 1u)].a;
                    var sr = select(0.34 + 0.08 * weather, fa + 0.08 * (weather - 0.5), fa < 1.0);
                    var wear_retro = 0.0;
                    if (SF_REF_LOOKDEV && !SF_AGED_SIGNS) {
                        // (`--ref-lookdev`, `$aged-sign`) Per-instance substrate-accurate weathering
                        // for street & traffic signs: chalky aluminum border oxidation, steel post
                        // bolt gravity rust drips, top-rim rain soot, UV sun chalking, and
                        // roughness-first retroreflection modulation (zero uniform noise).
                        let p_seed = st_noise(inst.pos.xz * 0.37 + vec2<f32>(f32(inst.variant) * 0.71, 2.3));
                        let age_s = 0.30 + 0.70 * p_seed;
                        let uv_c = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0));
                        let edge_d = min(min(uv_c.x, 1.0 - uv_c.x), min(uv_c.y, 1.0 - uv_c.y));
                        let edge_ox = (1.0 - smoothstep(0.015, 0.068, edge_d)) * smoothstep(0.34, 0.78, grain) * age_s;
                        // Two standard CA-MUTCD vertical post mounting bolts at uv=(0.5, 0.14) & (0.5, 0.86)
                        let bx = 1.0 - smoothstep(0.014, 0.055, abs(uv_c.x - 0.5));
                        let d_b1 = uv_c.y - 0.14;
                        let d_b2 = uv_c.y - 0.86;
                        let drip1 = bx * smoothstep(-0.015, 0.015, d_b1) * exp(-max(d_b1, 0.0) * 5.8);
                        let drip2 = bx * smoothstep(-0.015, 0.015, d_b2) * exp(-max(d_b2, 0.0) * 8.5);
                        let bolt_rust = clamp((drip1 + drip2 * 0.75) * (0.55 + 0.45 * grain) * age_s, 0.0, 1.0);
                        // Top-rim rain-drip soot & sun-facing UV chalking
                        let soot = exp(-uv_c.y * 4.2) * smoothstep(0.40, 0.84, st_noise(vec2<f32>(uv_c.x * 18.0 + p_seed * 6.0, uv_c.y * 2.5))) * 0.48 * age_s;
                        let uv_fade = max(dot(s.n, look.sun.xyz), 0.0) * (1.0 - uv_c.y * 0.55) * 0.18 * age_s;
                        let lum_s = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                        s.albedo = mix(s.albedo, vec3<f32>(lum_s * 1.15 + 0.05), uv_fade);
                        s.albedo = s.albedo * (1.0 - 0.40 * soot);
                        s.albedo = mix(s.albedo, vec3<f32>(0.58, 0.60, 0.62), edge_ox * 0.76);
                        s.albedo = mix(s.albedo, vec3<f32>(0.24, 0.085, 0.025), bolt_rust * 0.82);
                        s.metal = mix(0.04, 0.34, edge_ox) * (1.0 - bolt_rust);
                        sr = mix(mix(sr + uv_fade * 0.42, 0.58, soot), 0.86, max(edge_ox, bolt_rust));
                        wear_retro = clamp(max(max(edge_ox, bolt_rust), soot * 0.85 + uv_fade), 0.0, 1.0);
                    } else {
                        s.metal = 0.04;
                    }
                    s.rough = sqrt(min(sr * sr + min(0.45 * pr_dn, 0.18), 0.94));
                    // (`--no-retro-viewer` off) an arm name sign (its own roughness, fa < 1) returns
                    // light only to a lamp at the viewer, and the camera carries none: no glow of its own.
                    // When `SF_AGED_SIGNS` is on, wear-modulated retroreflection runs in `pr_aged_sign_front`.
// sf:AAA_DETAIL&!SOURCE_LIGHTING+
                    let retro_viewer = fa < 1.0 && (pr.mode.z & PR_F_RETRO_VIEWER) != 0u;
                    if (!TRUE_SOURCES && !SF_AGED_SIGNS && skyu.night.x > 0.05 && !retro_viewer) {
                        let retro = pow(max(dot(s.n, v), 0.0), 5.0) * smoothstep(55.0, 6.0, distance(in.world, frame.cam_pos.xyz)) * (1.0 - 0.72 * wear_retro);
                        m.emissive = vec4<f32>(m.emissive.rgb + s.albedo * (retro * 0.24 * skyu.night.x / max(lk_practical_gain(), 1e-4)), m.emissive.w);
                    }
// sf:AAA_DETAIL+
                } else if (!sign_front) {
                    // Mill-finish brushed aluminum sign back; (`--no-sign-back-aged` off) an arm
                    // name sign's weathered dull, rough and grey (the plates' own: as before)
                    let fb = pr_faces[min(inst.variant, max(u32(pr.lens.w), 1u) - 1u)].a;
                    let aged = (fb < 1.0 && (pr.mode.z & PR_F_SIGN_BACK_AGED) != 0u) || SF_REF_LOOKDEV;
                    let ar = select(0.34, 0.62, aged) + 0.10 * grain;
                    s.metal = max(s.metal, select(0.76, 0.52, aged));
                    s.rough = sqrt(min(ar * ar + min(0.50 * pr_dn, 0.20), 0.92));
                    s.albedo = s.albedo * (0.90 + 0.14 * grain);
                }
            }
// po:on+
            else {
                // Bitmask dispatch for poles/cabinets (`0,1,4,12,20,33,34`), enamel lamps/hoods
                // (`2,3,18,19`), hydrants (`9,25`), and sidewalk hardware (`10,11,13..17,22..24,29`).
                let mbit = select(0u, 1u << mid, mid < 32u);
                let is_pole = (mbit & 0x00101013u) != 0u || mid == 33u || mid == 34u;
                let is_enamel = (mbit & 0x000c000cu) != 0u;
                let is_hydrant = (mbit & 0x02000200u) != 0u;
                let is_hw = (mbit & 0x21c3ec00u) != 0u;
                // A single model can contain painted bodies, bare fasteners
                // and plastic lenses. Only infer a finish on untagged proxies.
// sf:AAA_DETAIL&PHYSICAL_MATERIALS+
                let has_finish = mapped_finish || pr_stag != PR_TAG_GENERIC;
// sf:AAA_DETAIL&!PHYSICAL_MATERIALS+
                let has_finish = SF_PHOTOREAL && pr_stag != PR_TAG_GENERIC;
// sf:AAA_DETAIL+
                if (!has_finish && (is_pole || is_enamel || is_hydrant || is_hw)) {
                    let steel_hw = (mbit & 0x0080e400u) != 0u;
                    let r_base = select(select(select(select(0.35, 0.31, steel_hw), 0.27, is_hydrant), 0.30, is_enamel), select(0.32, 0.38, mid == 34u), is_pole);
                    let m_base = select(select(select(select(0.36, 0.58, steel_hw), 0.20, is_hydrant), 0.44, is_enamel), select(0.74, 0.56, mid == 34u), is_pole);
                    let r_var = select(0.10 * weather, 0.10 * grain + 0.05 * weather, is_enamel || is_hydrant);
                    var rr = r_base + r_var + base_grime * 0.72;
                    var mm = m_base * (1.0 - base_grime);
                    if (SF_PHOTOREAL) {
                        // Brushed weathered painted/galvanized streetlamp poles (`mid==18,19,20` & `is_pole`,
                        // card3 Pin 6 / card5) + cast-metal hardware: vertical brushed metal streaks,
                        // roughness variation, and gritty near-base road-splash grime (eliminating smooth PVC look).
                        let c_hi = max(s.albedo.r, max(s.albedo.g, s.albedo.b));
                        let c_lo = min(s.albedo.r, min(s.albedo.g, s.albedo.b));
                        let neutral_metal = (c_hi - c_lo) < 0.10 * max(c_hi, 1e-4);
                        let is_lamp_pole = mid == 18u || mid == 19u || mid == 20u || is_pole;
                        if (is_lamp_pole && neutral_metal) {
                            let h_p = max(in.local.y * inst.scale.y, 0.0);
                            let ang_p = atan2(in.local.z, select(in.local.x, 1e-5, abs(in.local.x) + abs(in.local.z) < 1e-5));
                            let brush_p = st_noise(vec2<f32>(ang_p * 14.0, h_p * 2.4) + in.world.xz * 0.35);
                            let pit_p = st_noise(vec2<f32>(ang_p * 26.0, h_p * 18.0 + 3.7));
                            let bg_p = 1.0 - smoothstep(0.0, 0.68, h_p);
                            let seam_p = 1.0 - smoothstep(0.0, 0.18, h_p);
                            if (mid == 18u) {
                                mm = mix(0.56 + 0.16 * brush_p, 0.24, bg_p);
                                rr = clamp(0.30 + 0.16 * (1.0 - brush_p) + 0.08 * pit_p + 0.26 * bg_p, 0.24, 0.84);
                            } else {
                                mm = mix(0.54 + 0.22 * brush_p, 0.22, bg_p);
                                rr = clamp(0.32 + 0.18 * (1.0 - brush_p) + 0.09 * pit_p + 0.28 * bg_p, 0.24, 0.86);
                                if (mid == 19u || mid == 20u) {
                                    s.albedo = max(s.albedo, vec3<f32>(0.36, 0.37, 0.39));
                                }
                            }
                            s.albedo = s.albedo * (0.86 + 0.24 * brush_p) * (0.93 + 0.14 * pit_p) * (1.0 - 0.24 * bg_p) * (1.0 - 0.18 * seam_p);
                            s.ao = s.ao * (1.0 - 0.34 * seam_p - 0.14 * bg_p);
                        } else if (steel_hw && neutral_metal) {
                            mm = max(mm, 0.68 * (1.0 - base_grime));
                            rr = min(rr, 0.29 + 0.09 * grain + base_grime * 0.60);
                        }
                        if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02) {
                            rr = mix(rr, min(rr, 0.18), skyu.wet.x * 0.65);
                        }
                    }
                    s.metal = max(s.metal, mm);
                    s.rough = sqrt(min(rr * rr + min(0.52 * pr_dn, 0.22), 0.94));
                    s.albedo = s.albedo * mix(0.90 + 0.16 * grain, 0.67, base_grime);
                    if (SF_PHOTO_TONEMAP && (is_pole || mid == 18u || mid == 19u)) {
                        // (`--photo-tonemap`) Street light-pole & signal base collar patina:
                        // tight sidewalk-contact AO ring (0..8.5 cm) plus damp splash grime
                        // and subtle iron-rust weathering rising ~42 cm up the base flange.
                        let pole_h = max(in.local.y * inst.scale.y, 0.0);
                        let collar_contact = 1.0 - smoothstep(0.0, 0.085, pole_h);
                        let collar_band = (1.0 - smoothstep(0.02, 0.42, pole_h)) * (0.58 + 0.42 * weather);
                        let rust_spot = smoothstep(0.42, 0.78, weather * 0.60 + grain * 0.40) * collar_band;
                        let grime_tint = mix(vec3<f32>(0.54, 0.52, 0.48), vec3<f32>(0.42, 0.28, 0.19), rust_spot);
                        s.albedo = mix(s.albedo, s.albedo * grime_tint, clamp(collar_band * 0.72 + collar_contact * 0.35, 0.0, 0.88));
                        s.ao = s.ao * (1.0 - 0.56 * collar_contact) * (1.0 - 0.24 * collar_band);
                        s.rough = clamp(s.rough + 0.18 * collar_band + 0.14 * collar_contact, 0.28, 0.96);
                        s.metal = s.metal * (1.0 - 0.65 * clamp(collar_band * 0.8 + collar_contact * 0.5, 0.0, 1.0));
                    }
                }
            }
// po:end
        }
    }
// sf:end
// sf:PHOTOREAL+
    // Semantic material surface-tag PBR & weather response (`props_types.wgsl` `pr_surface_tag`):
    // targets fabric umbrellas, porous mulch/soil, painted & bare metals, cast iron, wood, and
    // planter foliage directly by tag without RGB heuristics or clobbering 4K Cycles-baked maps.
    if (pr_stag != PR_TAG_GENERIC) {
        let wet_t = select(0.0, smoothstep(0.05, 0.45, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
        let up_t = smoothstep(0.25, 0.85, s.n.y);
        if (pr_stag == PR_TAG_FABRIC) {
            // Woven matte café umbrella canvas: zero plastic gloss, rain darkening, and soft
            // warm golden sunlight transmission through overhead canvas in clear daylight.
            s.metal = 0.0;
            s.rough = max(s.rough, mix(0.84, 0.72, wet_t));
            s.albedo = s.albedo * mix(1.0, 0.74, wet_t);
            if (look.sun.y > 0.02 && wet_t < 0.95 && any(look.key.xyz > vec3<f32>(0.0))) {
                let back_sun = max(dot(-s.n, look.key_dir.xyz) * 0.65 + 0.35, 0.0) * smoothstep(0.02, 0.25, look.sun.y);
                let fab_tr = look.key.xyz * (s.albedo * vec3<f32>(1.12, 0.96, 0.62)) * (0.20 * back_sun * (1.0 - wet_t) / (LK_PI * max(lk_practical_gain(), 1e-4)));
                m.emissive = vec4<f32>(m.emissive.rgb + fab_tr, m.emissive.w);
            }
        } else if (pr_stag == PR_TAG_SOIL_MULCH) {
            // Deeply porous bark mulch & planter soil: matte organic roughness, strong capillary darkening in rain.
            s.metal = 0.0;
            s.rough = max(s.rough, mix(0.92, 0.76, wet_t));
            s.albedo = s.albedo * mix(1.0, 0.56, wet_t);
            s.ao = s.ao * mix(1.0, 0.85, wet_t);
        } else if (pr_stag == PR_TAG_PAINTED_METAL) {
            // Historic teal Embarcadero lamp enamel & dark café dining iron: crisp satin paint with rain sheen.
            let paint_r = select(clamp(s.rough, 0.20, 0.78), s.rough, mapped_finish);
            s.rough = mix(paint_r, min(paint_r, mix(0.26, 0.20, up_t)), wet_t * 0.68);
        } else if (pr_stag == PR_TAG_BARE_METAL || pr_stag == PR_TAG_BRUSHED_METAL) {
            // Weathered zinc dome caps & bare metallic fittings.
            // Oxide, dirt and paint can be dielectric texels on a metal
            // part. A mesh-wide metallic floor would turn them into metal.
            if (!mapped_finish) { s.metal = max(s.metal, 0.72); }
            let bm_r = select(clamp(s.rough, 0.16, 0.65), s.rough, mapped_finish);
            s.rough = mix(bm_r, min(bm_r, 0.20), wet_t * 0.60);
        } else if (pr_stag == PR_TAG_BRONZE_COPPER) {
            // Sculpted antique cast bronze & gilt fretwork (e.g. Chinatown dragon lamp, statues):
            // preserves 4K baked verdigris crevices while sharpening burnished metallic rain sheen.
            let br_r = clamp(s.rough, 0.18, 0.88);
            s.rough = mix(br_r, min(br_r, mix(0.28, 0.20, up_t)), wet_t * 0.62);
            s.albedo = s.albedo * mix(1.0, mix(0.80, 0.96, s.metal), wet_t);
        } else if (pr_stag == PR_TAG_CAST_IRON) {
            // Cast-iron circular tree grates, steel rims & fasteners: metallic sheen with damp rust-pore darkening.
            let ci_r = select(clamp(s.rough, 0.22, 0.84), s.rough, mapped_finish);
            s.rough = mix(ci_r, min(ci_r, mix(0.30, 0.22, up_t)), wet_t * 0.62);
            s.albedo = s.albedo * mix(1.0, mix(0.76, 0.94, s.metal), wet_t);
        } else if (pr_stag == PR_TAG_WOOD) {
            s.metal = 0.0;
            let wd_r = clamp(s.rough, 0.28, 0.86);
            s.rough = mix(wd_r, min(wd_r, 0.36), wet_t * 0.55);
            s.albedo = s.albedo * mix(1.0, 0.76, wet_t);
        } else if (pr_stag == PR_TAG_FOLIAGE) {
            s.metal = 0.0;
            let fg_r = clamp(s.rough, 0.42, 0.78);
            s.rough = mix(fg_r, min(fg_r, 0.44), wet_t * 0.60);
            s.albedo = s.albedo * mix(1.0, 0.72, wet_t);
        } else if (pr_stag == PR_TAG_STONE_CONCRETE) {
            s.metal = 0.0;
            s.rough = mix(max(s.rough, 0.64), clamp(s.rough * 0.62, 0.38, 0.58), wet_t);
            s.albedo = s.albedo * mix(1.0, 0.62, wet_t);
        } else if (pr_stag == PR_TAG_GLASS_BLOCK) {
            s.metal = 0.0;
            s.rough = mix(clamp(s.rough, 0.18, 0.38), min(s.rough, 0.16), wet_t * 0.70);
        }
    }
// sf:end
// po:on+
    if (inst.model == PR_PARKING_METER && inst.variant >= 1u && inst.variant <= 5u && (m.flags & F_GLASS) == 0u) {
        // SFMTA parking-meter cap/head color encoding (`variant`: 0=Grey untinted default,
        // 1=Yellow commercial loading, 2=Green 15-30 min retail, 3=Red 6-wheel truck loading,
        // 4=Blue ADA, 5=White passenger loading). Targets `meter_head_enamel:painted-metal`
        // (`PR_TAG_PAINTED_METAL`) on `parkingMeter-4k-v1.glb`, leaving steel post, stainless
        // faceplate & solar glass untouched, with an `in.local.y >= 0.94` fallback on non-4K models.
        let pm_tag = pr_surface_tag(m.flags);
        let is_meter_cap = (pm_tag == PR_TAG_PAINTED_METAL)
            || (pm_tag == PR_TAG_GENERIC && in.local.y >= 0.94);
        if (is_meter_cap) {
            // Physically calibrated SFMTA powder-coated enamel cap albedos (linear dielectric, zero neon).
            var cap_col = vec3<f32>(0.56, 0.37, 0.032); // 1 = Yellow (commercial loading)
            if (inst.variant == 2u) {
                cap_col = vec3<f32>(0.038, 0.245, 0.072); // 2 = Green (15-30 min retail)
            } else if (inst.variant == 3u) {
                cap_col = vec3<f32>(0.34, 0.038, 0.032); // 3 = Red (6-wheel truck loading)
            } else if (inst.variant == 4u) {
                cap_col = vec3<f32>(0.034, 0.138, 0.365); // 4 = Blue (ADA)
            } else if (inst.variant == 5u) {
                cap_col = vec3<f32>(0.58, 0.575, 0.555); // 5 = White (passenger loading)
            }
            // Preserve baked 4K enamel micro-detail, scratches & edge patina from `s.albedo`
            // (mean baked grey head luma ~0.11 linear), plus subtle per-meter sun/weather aging.
            let pm_luma = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            let pm_detail = clamp(pm_luma / 0.11, 0.52, 1.42);
            let pm_age = st_hash(inst.pos.xz * 0.43 + vec2<f32>(f32(inst.variant) * 3.1, 7.7));
            let pm_weather = st_noise(in.world.xz * 9.5 + vec2<f32>(in.world.y * 11.0, pm_age * 5.0));
            let cap_fade = mix(0.92, 1.06, pm_age) * (0.93 + 0.14 * pm_weather);
            let cap_w = select(
                smoothstep(0.935, 0.965, in.local.y),
                smoothstep(1.010, 1.042, in.local.y),
                pm_tag == PR_TAG_PAINTED_METAL,
            );
            let aged_cap = clamp(cap_col * pm_detail * cap_fade, vec3<f32>(0.015), vec3<f32>(0.78));
            s.albedo = mix(s.albedo, aged_cap, cap_w * 0.94);
            s.metal = mix(s.metal, min(s.metal, 0.08), cap_w);
            let wet_pm = select(0.0, smoothstep(0.05, 0.45, skyu.wet.x), sky_on(skyu.flags.x, SKY_WET));
            let enamel_r = clamp(max(s.rough, 0.36) + (pm_weather - 0.5) * 0.08 + 0.06 * pm_age, 0.34, 0.56);
            s.rough = mix(s.rough, mix(enamel_r, min(enamel_r, 0.24), wet_pm * 0.65), cap_w);
        }
    }
// po:end
// cr:on+
    if ((m.flags & PR_CROWN) != 0u) {
        pr_crown_leaves(&s, in.local * inst.scale, dlx * inst.scale, dly * inst.scale, dpx, dpy);
    }
// cr:end
// sf:STREETSCAPE_PROPS+
    // (`--streetscape-look`) Embarcadero waterfront SF verdigris/teal enamel paint on finish-0
    // traffic-signal poles, mast arms, arm roots/tips & head mounts (matching `lampEmbarcadero-v1.glb`
    // and `embarcadero_teal_pole-real.jpg` in sunlight while preserving baked Blender rust/bolt detail
    // and adding subtle flange/bolt/base-collar weathering), plus fallback brushed-aluminum sign backs
    // when `--no-aged-signs` is passed. Compiled out completely when `SF_STREETSCAPE_LOOK` is false.
    if (SF_STREETSCAPE_LOOK) {
        let is_sp_painted = (inst.model == 0u || inst.model == 1u)
            || (inst.model >= PR_SIGNAL_POLE_BASE && inst.model < PR_SIGNAL_POLE_BASE + PR_SIGNAL_POLE_PARTS);
        if (is_sp_painted) {
            let sp_part = select(0u, inst.model - PR_SIGNAL_POLE_BASE, inst.model >= PR_SIGNAL_POLE_BASE);
            // Exclude zinc/concrete/controller hardware parts (`SignBracket=23`, `ButtonPipe=24..25`,
            // `Cabinet=36`, `PullBox=37`, `SignChannel=38`).
            let is_painted_body = (inst.model <= 1u) || (sp_part <= 22u) || (sp_part >= 26u && sp_part <= 35u);
            if (is_painted_body) {
                let d_emb = inst.pos.xz - PR_EMB_FERRY_NW;
                let fu = dot(d_emb, PR_EMB_FERRY_U);
                let fv = dot(d_emb, PR_EMB_FERRY_N);
                if (fu >= -450.0 * PR_EMB_SCALE && fu <= 1200.0 * PR_EMB_SCALE && fv >= -35.0 * PR_EMB_SCALE && fv <= 95.0 * PR_EMB_SCALE) {
                    let is_rust = s.albedo.r > s.albedo.b * 1.24;
                    if (!is_rust) {
                        let l_in = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                        // Normalize around the dark painted signal-pole atlas mean (~0.036 linear) so
                        // foreground mast arms & poles read visibly verdigris teal in SF sunlight
                        // matching midground Embarcadero triple-globe lampposts (`lampEmbarcadero-v1.glb`).
                        let l_rel = clamp(0.86 + (l_in - 0.036) * 5.0, 0.64, 1.36);
                        let p_var = st_noise(in.world.xz * 2.6 + vec2<f32>(in.world.y * 1.8, 4.3));
                        let salt_ch = st_noise(in.world.xz * 14.0 + vec2<f32>(in.world.y * 9.0, 1.7));
                        let teal_base = mix(vec3<f32>(0.068, 0.232, 0.272), vec3<f32>(0.112, 0.282, 0.304), p_var * 0.55);
                        var emb_alb = teal_base * l_rel;
                        // Subtle coastal salt-chalk & bolt/flange collar patina at pole base & arm root.
                        let h_pole = max(in.local.y * inst.scale.y, 0.0);
                        let is_shaft = sp_part <= 2u || sp_part == 26u || inst.model == 0u;
                        let base_collar = select(0.0, 1.0 - smoothstep(0.0, 0.42, h_pole), is_shaft);
                        let base_tight = select(0.0, 1.0 - smoothstep(0.0, 0.09, h_pole), is_shaft);
                        let is_flange = sp_part == 4u || (sp_part >= 6u && sp_part <= 15u);
                        let flange_w = select(base_collar * 0.75, 0.55 + 0.45 * salt_ch, is_flange);
                        let bolt_rust = smoothstep(0.56, 0.84, salt_ch * 0.65 + p_var * 0.35) * flange_w;
                        emb_alb = mix(emb_alb, vec3<f32>(0.19, 0.28, 0.28), salt_ch * 0.14);
                        emb_alb = mix(emb_alb, vec3<f32>(0.22, 0.085, 0.035), bolt_rust * 0.52);
                        emb_alb = emb_alb * (1.0 - 0.22 * base_collar - 0.20 * base_tight);
                        s.albedo = emb_alb;
                        // Dielectric coastal marine-enamel paint over steel (never dark metallic charcoal).
                        s.metal = clamp(s.metal * 0.38, 0.05, 0.18) * (1.0 - bolt_rust * 0.85);
                        s.rough = clamp(mix(s.rough, 0.40 + 0.14 * salt_ch, 0.62) + 0.24 * bolt_rust + 0.12 * base_collar, 0.28, 0.88);
                        s.ao = s.ao * (1.0 - 0.44 * base_tight - 0.14 * flange_w * 0.4);
                    }
                }
            }
        } else if (!SF_AGED_SIGNS
            && ((m.flags & PR_PLATE) != 0u || inst.model == PR_SIGN_PLATE
                || (inst.model >= PR_SIGN_MODEL_BASE && inst.model < PR_SIGN_MODEL_END))
            && dot(pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0)), v) <= 0.0) {
            // Mill-finish weathered aluminum sign back fallback when `--no-aged-signs` is passed.
            let al_n = st_noise(in.world.xz * 18.0 + vec2<f32>(in.world.y * 12.0, 3.7));
            s.albedo = max(s.albedo, vec3<f32>(0.22, 0.23, 0.24) * (0.90 + 0.18 * al_n));
            s.metal = max(s.metal, 0.62);
            s.rough = clamp(0.42 + 0.14 * al_n, 0.34, 0.68);
        }
    }
// sf:end
// sf:AGED_SIGNS+
    if (SF_AGED_SIGNS) {
        let aged_dn = dot(gc_pnx, gc_pnx) + dot(gc_pny, gc_pny);
        let is_plate = (m.flags & PR_PLATE) != 0u || inst.model == PR_SIGN_PLATE;
        let is_sign_glb = inst.model >= PR_SIGN_MODEL_BASE && inst.model < PR_SIGN_MODEL_END;
        let is_oh_sign = (inst.model >= PR_AGED_OH_SIGN_BASE && inst.model < PR_AGED_OH_SIGN_END)
            || inst.model == PR_AGED_OH_CORNER_SIGN;
        if (is_plate || is_sign_glb) {
            let sign_fwd = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
            let sign_right = pr_rot(inst.yaw, vec3<f32>(1.0, 0.0, 0.0));
            let fa = select(1.0, pr_faces[min(inst.variant, max(u32(pr.lens.w), 1u) - 1u)].a, is_plate);
            let is_overhead = (inst.scale.x > inst.scale.y * 1.9) || (is_plate && fa < 1.0);
            let face_idx = select((inst.model - PR_SIGN_MODEL_BASE) / 3u, inst.variant, is_plate);
            let wear_tier = select((inst.model - PR_SIGN_MODEL_BASE) % 3u, 0u, is_plate);
            let shape = select(pr_aged_shape_for_face(face_idx), 0u, is_overhead);
            let su = clamp(in.local.x + 0.5, 0.0, 1.0);
            let sv = clamp(in.local.y + 0.5, 0.0, 1.0);
            let w_m = max(inst.scale.x, 0.16);
            let h_m = max(inst.scale.y, 0.12);
            // Blender `street-signs/*.glb` exports carry front sheeting in `in.uv.y < 0.938` (glTF -Z),
            // flat aluminum back sheet in swatch 0 (`in.uv.x < 0.25`) with glTF +Z normal (`glb_raw_n > 0.45`),
            // front button-head bolts (`uv.x in 0.25..0.50`) & nylon washers (`uv.x > 0.75`) at
            // `in.local.z >= 0.0202`, and cast saddle brackets / post straps / chamfered rims elsewhere.
            let glb_raw_n = dot(normalize(in.normal + vec3<f32>(1e-6, 0.0, 0.0)), sign_fwd);
            let glb_is_front = in.uv.y < 0.938;
            let glb_is_bolt = !glb_is_front && in.local.z >= 0.0202 && in.uv.x > 0.25;
            let glb_is_nylon = glb_is_bolt && in.uv.x > 0.75;
            let glb_is_back = !glb_is_front && in.uv.x < 0.25 && glb_raw_n > 0.45;
            let is_front = select(glb_is_front, dot(sign_fwd, v) > 0.0, is_plate);
            let is_back = select(glb_is_back, dot(sign_fwd, v) <= 0.0, is_plate);
            if (is_front) {
                pr_aged_sign_front(&s, &m.emissive, inst, su, sv, w_m, h_m, in.world, sign_fwd, sign_right, v, dpx, dpy, aged_dn, is_plate, is_overhead, fa, shape, wear_tier, inst.pos, inst.variant);
            } else if (is_back) {
                pr_aged_sign_back(&s, inst, su, sv, w_m, h_m, -sign_right, dpx, dpy, aged_dn, is_overhead, shape, wear_tier, inst.pos, inst.variant);
            } else {
                pr_aged_sign_hardware(&s, inst, in.world, aged_dn, glb_is_bolt, glb_is_nylon);
            }
        } else if (inst.model == PR_SIGN_POST) {
            pr_aged_sign_post(&s, inst, in.local, in.world, dpx, dpy, aged_dn);
        } else if (inst.model == PR_SIGN_POLE || inst.model == PR_AGED_BUS_STOP_FLAG) {
            // `signPole-v2.glb` (regulatory parking plate at z < -0.05, y in 2.11..2.51) and
            // `busStopFlag-v2.glb` (double-sided Muni stop flag at z < -0.05, y in 2.24..2.80):
            // split plate vs pole cleanly so printed sign faces keep their legends & weathering!
            let is_bus = inst.model == PR_AGED_BUS_STOP_FLAG;
            let on_plate = in.local.z < -0.05 && in.local.y > select(1.98, 2.12, is_bus);
            if (on_plate) {
                let sign_fwd = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
                let sign_right = pr_rot(inst.yaw, vec3<f32>(1.0, 0.0, 0.0));
                let raw_n = dot(normalize(in.normal + vec3<f32>(1e-6, 0.0, 0.0)), sign_fwd);
                let hw_p = select(0.123, 0.175, is_bus);
                let y0_p = select(2.11, 2.24, is_bus);
                let h_p = select(0.40, 0.56, is_bus);
                let su = clamp((in.local.x + hw_p) / (2.0 * hw_p), 0.0, 1.0);
                let sv = clamp((in.local.y - y0_p) / h_p, 0.0, 1.0);
                let w_m = 2.0 * hw_p * max(inst.scale.x, 0.5);
                let h_m = h_p * max(inst.scale.y, 0.5);
                if (raw_n < -0.35) {
                    // Street-facing `-Z` printed face on both `signPole` and `busStopFlag`.
                    pr_aged_sign_front(&s, &m.emissive, inst, 1.0 - su, sv, w_m, h_m, in.world, -sign_fwd, -sign_right, v, dpx, dpy, aged_dn, true, false, 1.0, 0u, 0u, inst.pos, inst.variant);
                } else if (raw_n > 0.35) {
                    if (is_bus) {
                        // Double-sided Muni bus/rail stop flag: `+Z` side is also a printed Muni face.
                        pr_aged_sign_front(&s, &m.emissive, inst, su, sv, w_m, h_m, in.world, sign_fwd, sign_right, v, dpx, dpy, aged_dn, true, false, 1.0, 0u, 0u, inst.pos, inst.variant ^ 13u);
                    } else {
                        pr_aged_sign_back(&s, inst, su, sv, w_m, h_m, sign_right, dpx, dpy, aged_dn, false, 0u, 0u, inst.pos, inst.variant);
                    }
                } else {
                    pr_aged_sign_hardware(&s, inst, in.world, aged_dn, false, false);
                }
            } else {
                pr_aged_sign_post(&s, inst, in.local, in.world, dpx, dpy, aged_dn);
            }
        } else if (is_oh_sign) {
            // Kerbside sign pickets, pole-strapped printed stacks (`OH_SIGN_BASE..`), and corner signs (`OH_CORNER_SIGN`).
            let sign_fwd = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
            let sign_right = pr_rot(inst.yaw, vec3<f32>(1.0, 0.0, 0.0));
            let raw_n = dot(normalize(in.normal + vec3<f32>(1e-6, 0.0, 0.0)), sign_fwd);
            let is_printed_quad = (m.flags & PR_BIG) != 0u;
            let is_oh_fence = inst.model != PR_AGED_OH_CORNER_SIGN && !is_printed_quad && abs(in.local.z) < 0.018 && abs(in.local.x) > 0.05;
            let on_post = inst.model != PR_AGED_OH_CORNER_SIGN && !is_printed_quad && !is_oh_fence && in.local.z <= 0.026 && abs(in.local.x) < 0.036;
            if (is_oh_fence) {
                // Leave frontage fence variants untouched.
            } else if (on_post) {
                pr_aged_sign_post(&s, inst, in.local, in.world, dpx, dpy, aged_dn);
            } else if (is_printed_quad || raw_n > 0.35) {
                let p_su = select(fract(in.uv.x * 8.0), clamp(in.uv.x * 8.0, 0.0, 1.0), m.layer == 2);
                let su = select(clamp(in.local.x * 2.2 + 0.5, 0.0, 1.0), p_su, is_printed_quad);
                let sv = select(clamp(fract(in.local.y * 2.2), 0.0, 1.0), clamp(1.0 - fract(in.uv.y * 8.0), 0.0, 1.0), is_printed_quad);
                let p_seed = vec3<f32>(inst.pos.x, floor(in.world.y * 2.0) * 0.5, inst.pos.z);
                pr_aged_sign_front(&s, &m.emissive, inst, su, sv, 0.42 * max(inst.scale.x, 0.5), 0.46 * max(inst.scale.y, 0.5), in.world, sign_fwd, sign_right, v, dpx, dpy, aged_dn, is_printed_quad, false, 1.0, 0u, 0u, p_seed, inst.variant);
            } else if (raw_n < -0.35) {
                let su = clamp(in.local.x * 2.2 + 0.5, 0.0, 1.0);
                let sv = clamp(fract(in.local.y * 2.2), 0.0, 1.0);
                let p_seed = vec3<f32>(inst.pos.x, floor(in.world.y * 2.0) * 0.5, inst.pos.z);
                pr_aged_sign_back(&s, inst, su, sv, 0.42 * max(inst.scale.x, 0.5), 0.46 * max(inst.scale.y, 0.5), -sign_right, dpx, dpy, aged_dn, false, 0u, 0u, p_seed, inst.variant);
            } else {
                pr_aged_sign_hardware(&s, inst, in.world, aged_dn, false, false);
            }
        }
    }
// sf:end
    s.rough = clamp(s.rough, 0.03, 1.0);
// sf:CROWN+
    if ((m.flags & PR_LEAF) != 0u) {
        // (`--crown-light`) a measured leaf's chroma, the sky through the leaves above
        let lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (!box_leaf) { s.albedo = mix(s.albedo, PR_LEAF_CHROMA * lum, 0.5); }
        let f = pow(clamp((in.sway - 0.15) / 0.85, 0.0, 1.0), 0.6667);
        pr_crown_sky = exp(-PR_CROWN_KL * (1.0 - f));
        s.ao = s.ao * pr_crown_sky;
    }
// sf:end
// sf:PALACE_GARDEN+
    // Apply the same pigment to reflected and transmitted blade light.
    // The clipped turf models sit outside the usual PR_VEG tint range.
    let turf = inst.model >= PR_WORN_TURF_BASE && inst.model < PR_WORN_TURF_BASE + 5u;
    let meadow = (m.flags & PR_MEADOW) != 0u && (m.flags & PR_MEADOW_SOIL) == 0u
              && (m.flags & (PR_MEADOW_LIVE | PR_MEADOW_MAT)) != 0u;
    let card = inst.model >= PR_VEG_BASE + PR_VEG_GRASS && inst.model < PR_VEG_BASE + PR_VEG_ROCK;
    let woody = (m.flags & (PR_CROWN | PR_LEAF)) != 0u || is_park_leaf || (inst.model == PR_PALM && in.uv.x >= 0.5);
    if (turf || card || meadow || woody) {
        if (turf && inst.lamp != 0u) {
            s.albedo *= srgb_decode(unpack4x8unorm(inst.lamp).rgb) * 4.0;
        }
        let sward = inst.model >= PR_VEG_BASE + PR_VEG_MEADOW && inst.model < PR_VEG_BASE + PR_VEG_MOUND;
        let grass = turf || card || sward || inst.model == PR_VEG_BASE + PR_VEG_ANNUAL;
        let before = s.albedo;
        if (!box_tree) { s.albedo = pr_garden_colour(before, grass); }
        if (meadow) {
            blade_t *= s.albedo / max(before, vec3<f32>(0.001));
        }
    }
// sf:end
// sf:CLUMP_SWARD+
    // (`--clump-sward`) Harmonize solid park/street tree crown cores (`PR_CROWN`, e.g. Alamo Square
    // hill crest & GGP woodland backdrop) with the grounded DSLR olive-cypress palette.
    if ((m.flags & PR_CROWN) != 0u) {
        let cs_cr_l = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cs_cr_lime = smoothstep(0.04, 0.14, cs_cr_l);
        s.albedo = s.albedo * mix(vec3<f32>(0.76, 0.68, 0.86), vec3<f32>(0.62, 0.50, 0.74), cs_cr_lime);
        s.ao = pow(clamp(s.ao, 0.03, 1.0), 1.48);
    }
// sf:end
// sf:LEAF_SHADE+
    // (`--leaf-shade`) the crown this pixel stands in, for the lights without a map (`sky_leaf_t`)
    if (inst.model == PR_LS_PALM && (in.uv.x >= 0.5 || in.local.y > PR_LS_PALM_HEART - 2.0)) {
        // (the crown, and the trunk's top under it: the atlas's u < 0.5 is the bark)
        let sc = max(inst.scale.y, 1e-3);
        sky_leaf = vec4<f32>(pr_world(inst, vec3<f32>(0.0, PR_LS_PALM_HEART, 0.0), 0.0), PR_LS_PALM_R * sc);
        sky_leaf_k = vec2<f32>(PR_LS_PALM_K.x, PR_LS_PALM_K.y * sc);
    } else if (inst.model == PR_LS_TREE && (m.flags & PR_LEAF) != 0u) {
        // the tree's height in its own metres from this leaf's (its wind weight 0.15 + 0.85 f^1.5)
        let f = max(pow(clamp((in.sway - 0.15) / 0.85, 0.0, 1.0), 0.6667), 0.3);
        let h = max(in.local.y, 0.5) / f;
        sky_leaf = vec4<f32>(pr_world(inst, vec3<f32>(0.0, 0.64 * h, 0.0), 0.0), 0.38 * h * max(inst.scale.y, 1e-3));
        sky_leaf_k = vec2<f32>(PR_LS_TREE_SIGMA, 0.0);
    }
// sf:end
// sf:FOLIAGE&WET_FOLIAGE+
    // (`--wet-foliage`) a palm's trunk and a street tree's bark in the rain
    // (no rain reaches a plant placed under a roof, `PR_SHELTERED_BIT`)
    if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && (inst.variant & PR_SHELTERED_BIT) == 0u) {
        if (inst.model == PR_WET_PALM && in.uv.x < 0.5) {
            let run = smoothstep(0.45, 0.75, st_noise(vec2<f32>(in.uv.x * 44.0, in.local.y * 0.35)));
            pr_wet_bark(&s, skyu.wet.x, run);
        } else if (inst.model == PR_WET_TREE && (m.flags & PR_LEAF) == 0u && !grove_blade) {
            let run = smoothstep(0.45, 0.75, st_noise(vec2<f32>((in.local.x + in.local.z) * 9.0, in.local.y * 0.8)));
            pr_wet_bark(&s, skyu.wet.x, run);
        }
    }
// sf:end
// sf:FOLIAGE+
    // (`--foliage-light`) a leaf card, or a palm's frond (the palm's one
    // material: its green parts; with `--palm-detail` its leaflets by the atlas).
    var leaf = select(0.0, 1.0, (m.flags & PR_LEAF) != 0u || is_park_leaf || grove_blade);
    if (inst.model == PR_PALM) {
        leaf = select(smoothstep(1.0, 1.3, s.albedo.g / max(s.albedo.r, 1e-4)), palm_leaf, palm_leaf >= 0.0);
    }
    if (leaf > 0.0) {
        // In the rain a leaf's waxy cuticle carries water on both faces,
        // whichever way it faces (the ground's wetting takes only what faces
        // up): beaded drops, not a mirror film (a little glossier at the
        // pixel's scale), and the leaf darker and deeper in tone.
// sf:end
// sf:FOLIAGE&!WET_FOLIAGE+
        let wet = skyu.wet.x * leaf;
        if (sky_on(skyu.flags.x, SKY_WET) && wet > 0.02 && (inst.variant & PR_SHELTERED_BIT) == 0u) {
            s.rough = mix(s.rough, min(s.rough, PR_LEAF_WET_ROUGH), wet);
            s.albedo = s.albedo * mix(1.0, 0.85, wet);
        }
// sf:end
// sf:FOLIAGE&WET_FOLIAGE+
        if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && (inst.variant & PR_SHELTERED_BIT) == 0u) {
            // (`--wet-foliage`) each leaflet (a palm's: its atlas v) or each 25 cm of a leaf card its own water
            let cell = select(fract(sin(dot(floor(in.world * 4.0), vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453), fract(sin(in.uv.y * 31415.0) * 43758.5453), inst.model == PR_WET_PALM);
            pr_wet_leaf(&s, skyu.wet.x, cell, 1.0 - smoothstep(0.35, 0.9, leaf), max(length(dpx), length(dpy)));
        }
// sf:end
// sf:FOLIAGE+
    }
    // Reuse the same shadow and clustered light lookups for both leaf
    // representations. A folded blade gets its own pigment and normal.
    let is_palm_pr = SF_PHOTOREAL && inst.model == PR_PALM;
    var leaf_sh = 0.0;
    var grove_sun = vec3f(0.);
    var grove_sky = vec3f(0.);
    var grove_lamps = vec3f(0.);
    var lamp_t = vec3f(0.);
    var lamp_gain = 1.;
    if (leaf > 0.0 && (dot(-n, look.key_dir.xyz) > select(-0.28, 0., grove_blade) || (is_palm_pr && look.sun.y > -0.02))) {
        let sh_n_lf = select(-n, select(-n, n, n.y > 0.0), is_palm_pr);
        // rl= leaf_sh = lk_shadow(in.world, sh_n_lf) * pr_room_sun;
        leaf_sh = lk_shadow(in.world, sh_n_lf);
    }
    if (grove_blade) {
        let t = pr_grove_transmission(s.albedo);
        let nv = dot(n, v);
        if (leaf_sh > 0.) {
            let nl = dot(-n, look.key_dir.xyz);
            grove_sun = look.key.xyz * pr_grove_sun(t, s.rough, nv, nl)
                * (leaf_sh * sky_cloud_transmittance(in.world));
        }
        // For diffuse illumination use the cosine-weighted hemisphere's
        // mean incidence (2/3) in the cuticle term.
        lamp_t = t * lk_diffuse_transmission(vec3f(0.04), s.rough, nv, 2. / 3.);
        let env_i = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1., lk_phys()));
        grove_sky = lamp_t * pr_leaf_irradiance(-n, in.world, env_i) / LK_PI;
    } else if (leaf > 0.0) {
        // a seen leaf faces the eye (see PR_LEAF_NV_MIN)
        let lnv = dot(s.n, v);
        if (lnv < PR_LEAF_NV_MIN) {
            s.n = normalize(s.n + v * (PR_LEAF_NV_MIN - lnv));
        }
        // Broad leaf-sprig cards represent many tilted sub-leaves, not a single flat
        // dielectric mirror: suppress grazing white sun-glare blowout on dry backlit cards
        // while keeping warm translucent scatter (`pr_foliage`) and wet cuticle sheen.
        let dry_w = 1.0 - select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
        let back_glare = smoothstep(0.15, 0.85, dot(-v, look.key_dir.xyz)) * (1.0 - smoothstep(0.18, 0.62, dot(s.n, v)));
        let v_exp = smoothstep(0.18, 0.88, max(in.color.r, max(in.color.g, in.color.b)));
        let fw_lf = length(dpx) + length(dpy);
        let lf_ultra = 1.0 - smoothstep(0.0012, 0.014, fw_lf);
        if (lf_ultra > 0.01 && !box_leaf) {
            // 4K close-up botanical card micro-normal relief: breaks up flat shrub/tea-tree/willow cards.
            let l_micro = pr_noise3(in.world * 64.0 + vec3<f32>(2.3, 5.7, 1.9));
            let l_vein = sin((in.uv.x * 38.0 + in.uv.y * 26.0) + l_micro * 3.0);
            s.n = pr_uv_bump(s.n, dpx, dpy, duvx, duvy, (l_micro - 0.5) * 0.26 * lf_ultra, l_vein * 0.14 * lf_ultra);
        }
        if (box_leaf) {
            // Use the folded blade's own normals. Filter the highlight as
            // the surface footprint approaches an entire leaf.
            let blur = smoothstep(0.004, 0.060, max(length(dpx), length(dpy)));
            if (PR_BOX_GROWTH) {
                let cuticle = mix(0.56, 0.72, blur) + 0.14 * back_glare;
                s.rough = max(s.rough, mix(0.44, cuticle, dry_w));
            } else {
                s.rough = max(s.rough, mix(0.37, 0.65, blur) * dry_w);
            }
        } else if (SF_DOLORES_OPTICS) {
            let tok_lf = smoothstep(0.010, 0.11, max(length(dpx), length(dpy)));
            let root_bushes = smoothstep(-0.04, 0.48, in.local.y);
            if (is_park_leaf) {
                // (`--dolores-optics`) Photographic California midday botanical foliage:
                // keep every dry leaf strictly above `SKY_CINE_SSR_ROUGH.y = 0.50` and `look_light`'s
                // `sharp` 0.50 cutoff so sunlit Metrosideros/flax cards never fire white SSR sky
                // mirrors or chalk-white GGX spikes, while preserving velvety waxy sheen (0.51..0.92),
                // matte undersides, and deep ink-dark interior crown + soil-contact root contrast.
                var r_bot = mix(0.51, 0.92, clamp((s.rough - 0.22) / 0.70, 0.0, 1.0));
                if (!front) {
                    r_bot = mix(r_bot, max(r_bot, 0.76), 0.60);
                }
                let a2_b = r_bot * r_bot;
                let r_tok = sqrt(min(sqrt(a2_b * a2_b + 0.14 * tok_lf), 0.94));
                s.rough = mix(max(s.rough, 0.51), mix(r_tok, max(r_tok, 0.90), back_glare * 0.78), dry_w);
                s.ao = pow(clamp(s.ao, 0.04, 1.0), 1.34) * mix(0.54, 1.0, v_exp) * mix(0.56, 1.0, root_bushes);
            } else {
                // Restore Toksvig-filtered waxy leaf cuticle highlights on sunlit dry street trees
                // (`0.51..0.68`) while keeping grazing backlit glare suppression (`0.94`); keep
                // Market St palms (`PR_PALM`) waxy (`0.42..0.56`) and uncrushed in AO under `SF_PHOTOREAL`.
                let is_pr_palm = SF_PHOTOREAL && inst.model == PR_PALM;
                let lf_r_min = select(mix(mix(0.51, 0.68, tok_lf), 0.94, back_glare), mix(0.42, 0.56, tok_lf), is_pr_palm);
                s.rough = max(s.rough, lf_r_min * dry_w * leaf);
                let lf_ao_pow = select(select(1.16, 1.56, SF_PHOTOREAL), 0.88, is_pr_palm);
                s.ao = pow(clamp(s.ao, 0.05, 1.0), lf_ao_pow) * select(mix(0.64, 1.0, root_bushes), 1.0, is_pr_palm);
                if (SF_PHOTOREAL) {
                    // Ground overly bright lime-green non-arbor street canopies (card1 Pin 5, card3)
                    // into deep natural California forest-olive with rich dark inner-crown depth.
                    let lf_luma = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                    let lime_k = smoothstep(0.08, 0.20, lf_luma) * select(1.0, 0.0, inst.model == PR_PALM);
                    s.albedo = s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.62, 0.70, 0.56), lime_k);
                }
            }
        } else {
            s.rough = max(s.rough, mix(0.90, 0.98, back_glare) * dry_w * leaf);
        }
// lr:on+
        // (`--leaf-relief`) a near drawn leaf has its kind's gloss, not the cards' floor; the
        // backlit glare stays held down
        if (pr_lr_out.y > 0.0) {
            s.rough = pr_lr_gloss(s.rough, back_glare, dry_w);
        }
// lr:end
// sf:end
// sf:FOLIAGE&FOLIAGE_PHOTOREAL+
        // (`--foliage-photoreal`) Organic botanical cluster & frond vitality variation, fine
        // high-frequency shrub/hedge leaf breakup, and multi-bounce AO floor so shadowed palm
        // crowns, Polo Fields hedges, Twin Peaks scrub, and garden shrubs never crush to black.
        let fp_vit = pr_noise3(in.world * 0.52 + vec3<f32>(3.1, 1.7, 5.3));
        let fp_tip = pr_noise3(in.world * 2.2 + vec3<f32>(7.3, 2.9, 1.1));
        let fp_shrub_h = max(in.local.y * inst.scale.y, 0.0);
        let fp_low_shrub = (1.0 - smoothstep(1.8, 3.6, fp_shrub_h)) * select(1.0, 0.0, inst.model == PR_PALM);
        let fp_fw = length(dpx) + length(dpy);
        let fp_hf_k = (1.0 - smoothstep(0.012, 0.14, fp_fw)) * fp_low_shrub;
        let fp_hf = pr_noise3(in.world * 14.5 + vec3<f32>(5.9, 2.3, 11.7));
        let fp_outer = clamp(0.45 * s.ao + 0.55 * v_exp, 0.0, 1.0);
        let fp_shoot = smoothstep(0.48, 0.92, fp_outer) * smoothstep(0.42, 0.84, fp_vit);
        let fp_dry = smoothstep(0.76, 0.95, fp_vit * 0.68 + fp_tip * 0.32);
        let fp_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let fp_var = mix(vec3<f32>(0.93, 0.98, 0.92), vec3<f32>(1.09, 1.07, 0.84), fp_shoot)
            * (0.94 + 0.12 * fp_tip)
            * mix(1.0, 0.80 + 0.42 * fp_hf, fp_hf_k);
        s.albedo = mix(s.albedo * fp_var, vec3<f32>(fp_lum) * vec3<f32>(1.24, 1.08, 0.62), fp_dry * 0.18 * leaf);
        // Rescue low shrubs/hedges from `crown_h`/`root_bushes` double-AO crush while keeping
        // deep grounded inner-canopy depth on tall street trees.
        let fp_ao_floor = mix(0.34, 0.52, fp_low_shrub);
        s.ao = mix(select(fp_ao_floor, 0.0, TRUE_SOURCES), 1.0, clamp(s.ao, 0.0, 1.0));
// sf:end
// sf:FOLIAGE&CLUMP_SWARD+
        // (`--clump-sward`) Harmonize palm fronds & park tree canopies into the same DSLR
        // California daylight palette as the turf: ground chartreuse/lime canopies into rich
        // olive-pine reflectance with authentic dark inner-crown shadow pockets.
        let cs_lf_lum = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (inst.model == PR_PALM) {
            s.albedo = s.albedo * vec3<f32>(0.68, 0.70, 0.90);
            s.ao = pow(clamp(s.ao, 0.04, 1.0), 1.42);
        } else {
            let cs_lime = smoothstep(0.04, 0.14, cs_lf_lum);
            // Pull excess neon-green G channel harder than R/B into authentic California olive-cypress.
            s.albedo = s.albedo * mix(vec3<f32>(0.80, 0.72, 0.90), vec3<f32>(0.66, 0.54, 0.78), cs_lime);
            s.ao = pow(clamp(s.ao, 0.03, 1.0), 1.48);
        }
// sf:end
// sf:FOLIAGE+
        // (the light through the leaf rides on the emission, which look_light takes at the
        // practicals' gain with `--night-photometry`: it is light, not a practical, so it
        // is carried over that gain, as the lenses' radiance is above)
        if (TRUE_SOURCES) { s.albedo *= min(1.0, 0.1 / max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5)); } // (`--true-sources`)
        let leaf_g = leaf * leaf_through / lk_practical_gain();
        let leaf_tr = pr_foliage(s.albedo, n, v, in.world, leaf_sh) * leaf_g;
        let tr_w = select(1.0, bot_trans, is_park_leaf);
        lamp_t = s.albedo * PR_LEAF_T_OVER_R * tr_w;
        lamp_gain = leaf_g;
        var tr_boost = select(
            vec3<f32>(1.14, 1.18, 0.72) * mix(0.88, 1.46, smoothstep(0.28, 0.86, s.ao)),
            vec3<f32>(1.16, 1.14, 0.56) * mix(0.16, 1.30, smoothstep(0.24, 0.90, s.ao * v_exp)),
            is_park_leaf
        );
        if (is_palm_pr) {
            // Natural coastal olive-green backlit chlorophyll translucency through palm fronds (emb_2761 Pin 8 & card1)
            let palm_sun_k = smoothstep(0.06, 0.22, look.sun.y) * dry_w;
            tr_boost = tr_boost * mix(vec3<f32>(1.0), vec3<f32>(1.04, 1.36, 0.46), palm_sun_k);
        }
        // Subtle grazing sunlit botanical velvet rim (chlorophyll-olive, never chalky white or neon yellow; 0 in shade/night).
        let leaf_fres = pow(1.0 - clamp(dot(s.n, v), 0.0, 1.0), 3.4);
        let leaf_rim_w = smoothstep(-0.04, 0.08, look.sun.y) * leaf_sh * sky_cloud_transmittance(in.world)
            * clamp(dot(v, -look.key_dir.xyz) * 0.5 + 0.5, 0.0, 1.0) * smoothstep(0.32, 0.92, s.ao * v_exp);
        let rim_k_lf = select(0.22, mix(0.18, 0.24, dry_w), is_palm_pr);
        let rim_tint_lf = select(vec3<f32>(0.96, 1.08, 0.34), vec3<f32>(0.86, 1.14, 0.36), is_palm_pr);
        let leaf_rim = look.key.xyz * (s.albedo * rim_tint_lf) * (rim_k_lf * leaf_fres * leaf_rim_w / LK_PI) * leaf_g;
        var leaf_tr_col = select(leaf_tr * tr_w, leaf_tr * tr_boost * tr_w, SF_DOLORES_OPTICS) + leaf_rim;
        if (is_palm_pr) {
            // Dry-daytime overhead sky & sunlit opposing-tower indirect canopy translucency
            // through shaded street palm crowns (card1: Market St palms sit in building shadow;
            // suppressed in direct sun on emb_2761 so sunlit Embarcadero palms stay rich olive-green,
            // strictly 0 at night card6 and suppressed in wet overcast card5).
            let palm_day_k = smoothstep(0.08, 0.25, look.sun.y) * dry_w * dry_w * (1.0 - leaf_sh * 0.80);
            if (palm_day_k > 0.01) {
                // rl= let sky_canyon = (look.hemi_sky.xyz * vec3<f32>(0.95, 1.14, 0.80) + look.ambient.xyz * vec3<f32>(1.02, 1.18, 0.76)) * pr_room_sky;
                let sky_canyon = look.hemi_sky.xyz * vec3<f32>(0.95, 1.14, 0.80) + look.ambient.xyz * vec3<f32>(1.02, 1.18, 0.76);
                let palm_t_ind = s.albedo * vec3<f32>(0.94, 1.28, 0.44);
                let palm_crown_open = smoothstep(0.24, 0.86, s.ao) * smoothstep(-2.4, 0.9, in.local.y - 7.4);
                leaf_tr_col = leaf_tr_col + sky_canyon * palm_t_ind * ((0.85 + 1.20 * palm_crown_open) * palm_day_k / LK_PI) * leaf_g;
            }
        }
        // (`--true-sources`) only what passes through the leaf: no boost over its own spectrum, no rim
        if (TRUE_SOURCES) { leaf_tr_col = leaf_tr * tr_w; }
        m.emissive = vec4<f32>(m.emissive.rgb + leaf_tr_col, m.emissive.w);
        if (!TRUE_SOURCES && SF_PHOTO_TONEMAP && !box_leaf && ((m.flags & PR_LEAF) != 0u || is_park_leaf)) {
            // (`--photo-tonemap`) Warm golden-olive midday sunlit street-tree crown transmission
            // and canopy bounce on direct-sun outer leaves (0 in cast shadows, overcast, golden
            // hour, and low ground shrubs so shaded interiors retain crisp dark contrast).
            let high_clear_sun = smoothstep(0.36, 0.64, look.sun.y) * (1.0 - smoothstep(0.20, 0.65, look.wx.x));
            if (high_clear_sun > 0.001) {
                let crown_h = smoothstep(1.4, 4.4, max(in.local.y * inst.scale.y, 0.0));
                let crown_w = select(crown_h, 0.45 + 0.55 * crown_h, (m.flags & PR_LEAF) != 0u);
                if (crown_w > 0.001) {
                    let ndl_f = dot(n, look.key_dir.xyz);
                    // rl= let sun_vis = select(leaf_sh, max(leaf_sh, lk_shadow(in.world, n) * pr_room_sun), ndl_f > -0.15)
                    let sun_vis = select(leaf_sh, max(leaf_sh, lk_shadow(in.world, n)), ndl_f > -0.15)
                        * sky_cloud_transmittance(in.world);
                    if (sun_vis > 0.001) {
                        let outer_c = smoothstep(0.22, 0.86, s.ao * (0.40 + 0.60 * v_exp));
                        let wrap_sun = clamp(abs(ndl_f) * 0.58 + 0.42, 0.0, 1.0);
                        let bounce_sun = 0.16 + 0.84 * outer_c;
                        let crown_tint = s.albedo * vec3<f32>(1.26, 1.22, 0.54);
                        let crown_glow = look.key.xyz * crown_tint
                            * ((0.46 * wrap_sun * outer_c + 0.22 * bounce_sun) * sun_vis * crown_w * high_clear_sun / LK_PI)
                            * leaf_g;
                        m.emissive = vec4<f32>(m.emissive.rgb + crown_glow, m.emissive.w);
                    }
                }
            }
        }
// sf:end
// sf:FOLIAGE&FOLIAGE_PHOTOREAL+
        // (`--foliage-photoreal`) Multi-bounce canopy internal scattering, warm sunlit ground
        // bounce onto palm frond undersides, dual-sided backlit leaf translucency, and grazing
        // sky-blue waxy cuticle Fresnel sheen (F0 = 0.035) on upper leaf surfaces.
        // The folded blade receives its own specular and transmission
        // lobes. Reserve the additional sky sheen for aggregate foliage.
        if (!TRUE_SOURCES && !(PR_BOX_GROWTH && box_leaf)) {
        let fp_day = smoothstep(-0.04, 0.10, look.sun.y);
        let fp_l = look.key_dir.xyz;
        let fp_cloud = sky_cloud_transmittance(in.world);
        let fp_shell = smoothstep(0.28, 0.90, s.ao * (0.45 + 0.55 * v_exp));
        let fp_back = pow(clamp(dot(-v, fp_l), 0.0, 1.0), 3.0);
        let fp_wrap = clamp((dot(-s.n, fp_l) + 0.38) / 1.38, 0.0, 1.0);
        let fp_shrub_sss = mix(1.0, 1.46, fp_low_shrub);
        let fp_sss = look.key.xyz * (s.albedo * vec3<f32>(1.18, 1.24, 0.42)) * ((fp_back * 0.72 + fp_wrap * 0.26) * leaf_sh * fp_cloud * (0.30 + 0.70 * fp_shell) * fp_shrub_sss * tr_w / LK_PI);
        let fp_down = smoothstep(0.2, -0.8, s.n.y);
        let fp_gnd_sun = look.key.xyz * max(fp_l.y, 0.0) * fp_cloud * vec3<f32>(0.25, 0.28, 0.16);
        let fp_gnd = (look.hemi_ground.xyz * 0.92 + fp_gnd_sun) * s.albedo * (0.52 * fp_down * fp_day / LK_PI);
        let fp_deep = mix(1.0, 0.34, smoothstep(0.36, 0.92, s.ao));
        // Include physical SH sky irradiance (`lk_sh * fp_env_i`) because `--phys-sky` fades
        // legacy `hemi_sky`/`ambient` toward zero, preventing shadowed Twin Peaks scrub from
        // collapsing into a near-black silhouette when `leaf_sh < 0.25`.
        let fp_env_i = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys()));
        let fp_sh_sky = max(lk_sh(vec3<f32>(0.0, 1.0, 0.0)) * fp_env_i, vec3<f32>(0.0));
        let fp_sh_gnd = max(lk_sh(vec3<f32>(0.0, -1.0, 0.0)) * fp_env_i, vec3<f32>(0.0));
        let fp_env = look.hemi_sky.xyz * 0.46 + look.hemi_ground.xyz * 0.38 + look.ambient.xyz * 0.68
            + (fp_sh_sky * 0.48 + fp_sh_gnd * 0.32)
            + look.key.xyz * max(fp_l.y, 0.0) * fp_cloud * 0.14;
        let fp_in_sh = 1.0 - smoothstep(0.06, 0.32, leaf_sh);
        let fp_mb = fp_env * (s.albedo * vec3<f32>(0.86, 1.10, 0.46)) * (0.32 * fp_deep * mix(1.0, 1.55, fp_low_shrub * fp_in_sh) * fp_day / LK_PI);
        // Porous ambient coastal sky-wrap modulation on low shrubs/hedges (especially on shaded
        // lower scrub halves `leaf_sh < 0.25`, modulated by fine leaf-cluster grain so rim bushes
        // read as textured dark-olive foliage rather than black silhouettes).
        let fp_sky_open = (0.44 + 0.56 * clamp(s.n.y * 0.5 + 0.5, 0.0, 1.0)) * (0.66 + 0.52 * fp_hf);
        let fp_sky_dome = look.hemi_sky.xyz * 0.62 + look.ambient.xyz * 0.80 + fp_sh_sky * 0.82
            + look.key.xyz * max(fp_l.y, 0.0) * fp_cloud * (0.10 * fp_in_sh);
        let fp_sky_k = mix(0.36, 0.78, fp_in_sh);
        let fp_sky_wrap = fp_sky_dome * (max(s.albedo, vec3<f32>(0.036, 0.052, 0.024)) * vec3<f32>(0.88, 1.04, 0.90)) * (fp_sky_k * fp_low_shrub * fp_sky_open * fp_day / LK_PI);
        let fp_up = smoothstep(-0.15, 0.65, s.n.y);
        let fp_fres = 0.035 + 0.965 * pow(1.0 - clamp(dot(s.n, v), 0.0, 1.0), 5.0);
        let fp_sky_c = (look.hemi_sky.xyz * 0.76 + look.ambient.xyz * 0.42) * vec3<f32>(0.88, 0.95, 1.08);
        let fp_sheen = fp_sky_c * (0.32 * fp_fres * fp_up * smoothstep(0.22, 0.88, s.ao) * (1.0 - 0.48 * s.rough) * fp_day / LK_PI);
        // rl= m.emissive = vec4<f32>(m.emissive.rgb + (fp_sss + (fp_gnd + fp_mb + fp_sky_wrap + fp_sheen) * pr_room_sky) * leaf_g, m.emissive.w);
        m.emissive = vec4<f32>(m.emissive.rgb + (fp_sss + fp_gnd + fp_mb + fp_sky_wrap + fp_sheen) * leaf_g, m.emissive.w);
        }
// sf:end
// sf:FOLIAGE&CLUMP_SWARD+
        // Restrain stacked daytime chartreuse leaf-transmission glow so sunlit palm fronds and
        // tree crowns retain deep DSLR shadow contrast instead of washing out neon lime.
        if (look.sun.y > 0.04) {
            let cs_em_k = select(vec3<f32>(0.68, 0.64, 0.88), vec3<f32>(0.46, 0.44, 0.80), inst.model == PR_PALM);
            m.emissive = vec4<f32>(m.emissive.rgb * cs_em_k, m.emissive.w);
        }
// sf:end
// sf:FOLIAGE+
    }
    if (leaf > 0.0 && skyu.lights.x != 0u) {
        // The far face passes the street lamps through as diffuse light.
        let pigment = select(lamp_t, vec3f(1.), grove_blade);
        let lamps = sky_local_lights_ao(in.world, -n, -n, pigment, vec3f(0.), 1., 1.) * lamp_gain;
        if (grove_blade) {
            grove_lamps = lamp_t * lamps;
        } else {
            m.emissive = vec4f(m.emissive.rgb + lamps, m.emissive.w);
        }
    }
// sf:end
    if (SF_GAME_CINEMATIC && gc_prop_s2 > 0.0) {
        s.rough = sqrt(clamp(s.rough * s.rough + gc_prop_s2, 0.0009, 1.0));
    }
// sf:SOURCE_LIGHTING+
    // Passive sheeting redirects only incident direct light. Keep this state
    // local to one surface, including fragments which evaluate several layers.
    sky_retroreflector = false;
    if (((m.flags & PR_PLATE) != 0u || inst.model == PR_SIGN_PLATE)
        && (m.flags & (PR_LENS | PR_PED_HAND | PR_PED_WALK | PR_LAMP_GLOW | PR_LEAF)) == 0u
        && in.local.z > -0.001) {
        let plate_front = pr_rot(inst.yaw, vec3<f32>(0.0, 0.0, 1.0));
        sky_retroreflector = dot(plate_front, v) > 0.0;
    }
// sf:end
// sf:SMOOTH_UV_ALL+
    // Tag-driven scanned CC0 triplanar micro-detail & substrate weathering (`--tag-materials`, `--smooth-uv`):
    // - On untextured props (`PR_TEX == 0`): binds substrate-matched CC0 micro-detail + baked curvature + aging/rust/patina.
    // - On semantically tagged non-hero GLB props (`SF_TAG_MATERIALS` + `m.params.w < 0.5`): layers substrate aging/rust/patina
    //   without clobbering 4K Cycles-baked `HeroPbrAsset` maps (`m.params.w >= 0.5`).
    {
        let gp_stag_u = pr_surface_tag(m.flags) & 0xfu; // substrate only
        let gp_wear_u = u32(clamp(m.rough_flatten + 0.5, 0.0, 3.0));
        let gp_skip_tag = gp_stag_u == PR_TAG_EMISSIVE_GLASS || gp_stag_u == PR_TAG_GLASS_BLOCK || gp_stag_u == PR_TAG_FOLIAGE;
        let gp_untex = (m.flags & (PR_TEX | PR_LEAF | PR_LENS | PR_LAMP_GLOW | PR_PED_HAND | PR_PED_WALK)) == 0u;
        let gp_tagged_tex = SF_TAG_MATERIALS && !gp_untex && (m.flags & (PR_LEAF | PR_LENS | PR_LAMP_GLOW | PR_PED_HAND | PR_PED_WALK | PR_PLATE)) == 0u
            && m.params.w < 0.5 && !(PR_FIG && m.params.w <= -0.5) && gp_stag_u != PR_TAG_GENERIC;
        if ((gp_untex || gp_tagged_tex) && !gp_skip_tag && !is_park_leaf && s.alpha > 0.92) {
            let gp_fw_u = max(length(dpx), length(dpy));
            let gp_dist_u = length(look.cam_pos.xyz - in.world);
            let gp_curv_u = length(gc_pnx) + length(gc_pny);
            let gp_lp_u = in.local * inst.scale;
            let gp_nloc_u = normalize(pr_rot(-inst.yaw, n_light));
            var gp_scan_u = GeomScanDetail(vec3<f32>(0.0), 0.0, 1.0, 0.0);
            if (gp_untex) {
                gp_scan_u = geom_scanned_triplanar_detail(
                    gp_lp_u, dlx * inst.scale, dly * inst.scale, gp_nloc_u,
                    gp_fw_u, gp_dist_u, s.metal, s.rough, true, gp_stag_u,
                );
                gp_scan_u.dn = pr_rot(inst.yaw, gp_scan_u.dn);
            }
            // (`--indoor-finish`) what stands in a room takes no weather (draw.wgsl `gp_room`)
            // rl+ let gp_room = pr_indoors(inst.pos);
            // rl+ if (gp_room && gp_stag_u == PR_TAG_GENERIC) { gp_scan_u = GeomScanDetail(vec3<f32>(0.0), 0.0, 1.0, 0.0); }
            // rl= var gp_u = geom_untextured_pbr(
            let gp_u = geom_untextured_pbr(
                s.n, s.albedo, s.rough, s.metal, s.ao, n_light,
                in.world, gp_lp_u, gp_fw_u, gp_curv_u, gp_dist_u, true,
                gp_scan_u, in.baked_curv, gp_stag_u, gp_wear_u, !gp_untex,
            );
            // rl+ if (gp_room) { gp_u = geom_indoor_pbr(s.n, s.albedo, s.rough, s.metal, s.ao, in.world, gp_fw_u, gp_dist_u, gp_scan_u); }
            s.n = gp_u.n;
            s.albedo = gp_u.albedo;
            s.rough = gp_u.rough;
            s.metal = gp_u.metal;
            s.ao = gp_u.ao;
        }
    }
// sf:end
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
    if ((m.flags & PR_LEAF) == 0u && !is_park_leaf && !grove_blade) {
        let gp_fw = max(length(dpx), length(dpy));
        let gp_dist = length(look.cam_pos.xyz - in.world);
        let gp_curv = length(gc_pnx) + length(gc_pny);
        let gp_glass = (m.flags & (PR_LENS | PR_LAMP_GLOW)) != 0u;
        let gp_seed = fract(f32(in.inst) * 0.6180339);
// sf:EDGE_ROUND_ALL+
        let gp_er = geom_edge_round(
            s.n, s.albedo, s.rough, s.ao, n_light, in.world,
            vec3<f32>(0.0), vec3<f32>(0.0), gp_fw, gp_curv, gp_dist,
            false, gp_glass, false,
        );
        s.n = gp_er.n;
        s.albedo = gp_er.albedo;
        s.rough = gp_er.rough;
        s.ao = gp_er.ao;
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
// sf:ORGANIC_WARP_ALL+
        let gp_ow = geom_organic_warp(
            s.n, s.albedo, s.rough, s.ao, n_light, in.world,
            gp_fw, gp_dist, gp_glass, false, false, gp_seed,
        );
        s.n = gp_ow.n;
        s.albedo = gp_ow.albedo;
        s.rough = gp_ow.rough;
        s.ao = gp_ow.ao;
// sf:EDGE_ROUND_ALL|ORGANIC_WARP_ALL+
    }
// sf:end
// sf:PHYSICAL_MATERIALS+
    if (pr_stag == PR_TAG_CAST_IRON && all(m.emissive == vec4f(0.))) {
        m.thin_absorption = FINISH_IRON - 128.;
    }
// sf:BRUSHED_METAL+
    if (pr_stag == PR_TAG_BRUSHED_METAL && (m.flags & (F_GLASS | F_BLEND)) == 0u) {
        // Use the same instance frame as the vertex normal, including a floating boat's roll and pitch.
        let up = pr_rot(inst.yaw, pr_local_dir(inst, vec3f(0,1,0)));
        let right = pr_rot(inst.yaw, pr_local_dir(inst, vec3f(1,0,0)));
        brushed_local(&s, in.local * inst.scale, max(length(dpx),length(dpy)), n_light, up, right);
    } else if (!SF_AGED_SIGNS && (SF_AAA_DETAIL || SF_STREETSCAPE_LOOK)) {
        let plate = (m.flags & PR_PLATE) != 0u || inst.model == PR_SIGN_PLATE;
        let sheet = inst.model >= PR_SIGN_MODEL_BASE && inst.model < PR_SIGN_MODEL_END && in.uv.y >= 0.938 && in.uv.x < 0.25;
        if (plate || sheet) {
            let fwd = pr_rot(inst.yaw,vec3f(0,0,1));
            if (select(dot(in.normal,fwd) < -0.35, dot(fwd,v) <= 0., plate)) {
                brushed_finish(&s, in.local.yx * inst.scale.yx, max(length(dpx),length(dpy)), vec3f(0,1,0));
            }
        }
    }
// sf:end
    if (OP_ON && (m.flags & (PR_LENS | PR_LAMP_GLOW)) == 0u) {
        let tag = pr_surface_tag(m.flags);
        if (tag == PR_TAG_BARE_METAL && (m.flags & PR_BRUSHED_FINISH) == (2u << 24u)) {
            s.metal = 1.;
            s.rough = min(s.rough, 0.04);
        } else if (tag == PR_TAG_EMISSIVE_GLASS || tag == PR_TAG_GLASS_BLOCK) {
            m.flags |= F_GLASS;
        }
    }
    op_front = dot(in.normal, v) >= 0.;
    var c = look_light(s, m, v, in.world, n_light, 0u);
// sf:SOURCE_LIGHTING+
    sky_retroreflector = false;
// sf:end
// sf:FOLIAGE+
    // Front-face GI and reflection remain in look_light's receiver.
    // Light through the back of the blade is separate from both and
    // from material emission. Fog it once, before tree tone mapping.
    if (grove_blade) {
        let channel = i32(round(look.ao_params.z));
        let back = pr_grove_light(channel, grove_sun, grove_sky, grove_lamps, lk_fog_out);
        c = vec4f(c.rgb + back, c.a);
    }
// sf:end
// sf:FOLIAGE-
    if (((m.flags & PR_LEAF) != 0u || is_park_leaf) && (pr.mode.z & PR_F_LEAF) != 0u) {
        // back-lit leaves. A thin leaf passes part of the sun it does not
        // reflect: a diffuse transmission through the card (the sun behind the
        // leaf as seen from here) plus a forward-scattered lobe toward the sun,
        // both shadowed like the key light and fogged like the rest.
        let l = look.key_dir.xyz;
        let through = max(dot(-n, l), 0.0);
        let lobe = pow(max(dot(-v, l), 0.0), 6.0);
        // rl= let sh = lk_shadow(in.world, n) * select(1.0, sky_cloud_transmittance(in.world), SF_VOL_CLOUDS && sky_vol_clouds_on(skyu.cirrus)) * pr_room_sun;
        let sh = lk_shadow(in.world, n) * select(1.0, sky_cloud_transmittance(in.world), SF_VOL_CLOUDS && sky_vol_clouds_on(skyu.cirrus));
        let vd = dot(in.world - look.cam_pos.xyz, look.cam_fwd.xyz);
        let fog = select(lk_smooth(look.fog.x, look.fog.y, vd), lk_fog_out, SF_AAA_DETAIL);
        // (`--leaf-tint`, `SF_AAA_LEAF_TINT`; look.rs `AAA_LEAF_TINT`)
        let t_col = select(s.albedo, s.albedo * vec3<f32>(0.86, 0.96, 0.38), SF_AAA_DETAIL && SF_AAA_LEAF_TINT);
        let trans = look.key.xyz * t_col * (through * 0.35 + lobe * 0.6) * sh * leaf_through / LK_PI;
        c = vec4<f32>(c.rgb + trans * (1.0 - fog), c.a);
    }
// sf:end
// sf:AAA_DETAIL+
    // (`--leaf-sky-wrap`, `SF_AAA_LEAF_SKY_WRAP`; look.rs `AAA_LEAF_SKY_WRAP`)
    if (SF_AAA_LEAF_SKY_WRAP && (m.flags & PR_LEAF) != 0u) {
        // Gentle sky-dome porous-canopy scatter weighted by canopy occlusion (`s.ao`,
        // zero direct sun leak into shaded canyons so `04`/`05a` stay grounded deep olive-green).
        let day_f = smoothstep(-0.04, 0.08, look.sun.y);
        if (day_f > 0.001) {
            let sky_dome = look.hemi_sky.xyz * 0.52 + look.ambient.xyz;
            let wrap_k = select(0.20, 0.07, SF_PHOTOREAL);
            let sky_wrap = sky_dome * (s.albedo * vec3<f32>(0.86, 0.96, 0.72)) * (wrap_k * s.ao * s.ao / LK_PI) * day_f;
            // rl= c = vec4<f32>(c.rgb + sky_wrap * (pr_room_sky * (1.0 - lk_fog_out)), c.a);
            c = vec4<f32>(c.rgb + sky_wrap * (1.0 - lk_fog_out), c.a);
        }
    }
// sf:end
    if (blade_t.g > 0.0 || blade_t.r > 0.0) {
        // Physical backlit subsurface translucency (`dot(V, -L + N * distort)`), sunlit leaf wrap,
        // and grazing velvet cuticle sheen on petals, leaves, fronds, and 3D lawn grass blades.
        let l = look.key_dir.xyz;
        let sh_n = normalize(s.n);
        let back_h = normalize(-l + sh_n * 0.44);
        let back_sss = pow(clamp(dot(v, back_h), 0.0, 1.0), 3.0);
        let through = max((dot(-sh_n, l) + 0.30) / 1.30, 0.0);
        let wrap_front = max((dot(sh_n, l) + 0.20) / 1.20, 0.0);
        let fres = pow(1.0 - clamp(dot(sh_n, v), 0.0, 1.0), 3.2);
        let sh_bias_n = select(n, select(sh_n, -sh_n, dot(sh_n, l) < 0.0), SF_GAME_CINEMATIC);
        // rl= let sh = lk_shadow(in.world, sh_bias_n) * sky_cloud_transmittance(in.world) * pr_room_sun;
        let sh = lk_shadow(in.world, sh_bias_n) * sky_cloud_transmittance(in.world);
        let vd = dot(in.world - look.cam_pos.xyz, look.cam_fwd.xyz);
        let fog = lk_smooth(look.fog.x, look.fog.y, vd);
        let blade_day = select(1.0, smoothstep(-0.04, 0.08, look.sun.y), SF_AAA_DETAIL);
        let sss_term = through * 0.82 + back_sss * 1.15 + wrap_front * select(0.14, 0.34, SF_GAME_CINEMATIC);
        let velvet_rim = blade_velvet * fres * (0.26 + 0.74 * clamp(dot(v, -l) * 0.5 + 0.5, 0.0, 1.0)) * (0.30 + 0.70 * wrap_front);
        var sky_trans = select(vec3<f32>(0.0), blade_t * look.hemi_sky.xyz * (0.20 * s.ao * blade_day / LK_PI), SF_GAME_CINEMATIC);
// sf:FOLIAGE_PHOTOREAL+
        // (`--foliage-photoreal`) Physical coastal sky-wrap & multi-bounce shadow floor on shaded
        // near-field scrub/shrub cores (`sh < 0.25`): reads real SH sky irradiance (`lk_sh`) so
        // `--phys-sky` frames keep textured dark-olive leaf clusters on Twin Peaks rim bushes
        // instead of collapsing to near-black silhouettes.
        if ((m.flags & PR_MEADOW_LIVE) != 0u) {
            let sh_env_i = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys()));
            let sh_sky_b = max(lk_sh(normalize(vec3<f32>(sh_n.x * 0.35, 0.85, sh_n.z * 0.35))) * sh_env_i, vec3<f32>(0.0));
            let in_sh_b = 1.0 - smoothstep(0.05, 0.32, sh);
            let sky_wrap_dome = look.hemi_sky.xyz * vec3<f32>(0.86, 0.98, 1.06)
                + look.ambient.xyz * 0.72
                + sh_sky_b * vec3<f32>(0.88, 1.00, 1.04) * 0.88
                + look.key.xyz * max(l.y, 0.0) * sky_cloud_transmittance(in.world) * (0.11 * in_sh_b);
            let up_wrap_b = 0.42 + 0.58 * clamp(sh_n.y * 0.5 + 0.5, 0.0, 1.0);
            let b_grain = 0.68 + 0.56 * pr_noise3(in.world * 13.5 + vec3<f32>(2.1, 6.3, 4.7));
            let wrap_gain = mix(0.28, 0.74, in_sh_b);
            let sky_leaf = select(max(blade_t, vec3<f32>(0.036, 0.052, 0.022)), blade_t, TRUE_SOURCES);
            let fp_sky_t = sky_leaf * sky_wrap_dome * (wrap_gain * up_wrap_b * b_grain * max(s.ao, 0.48) * blade_day / LK_PI);
            sky_trans = max(sky_trans, fp_sky_t);
        }
// sf:end
        // rl= let trans = look.key.xyz * (blade_t * sss_term + s.albedo * velvet_rim) * sh * blade_day / LK_PI + sky_trans * pr_room_sky;
        let trans = look.key.xyz * (blade_t * sss_term + s.albedo * velvet_rim) * sh * blade_day / LK_PI + sky_trans;
        c = vec4<f32>(c.rgb + trans * (1.0 - fog), c.a);
    }
// po:on+
// sl:on+
    if (!allow_cut && PR_SIGNAL_LIGHT && sl_mark) {
        // (`--signal-light`) the screen-space bounce (surfaces_ao.wgsl) takes this pixel's light no
        // brighter than the display's white: gathered from a few samples, a lit lens or visor many
        // times the white speckled the walls round it (its light on them is the spill's, `--signal-spill`)
        c = vec4<f32>(c.rgb, PR_SL_AO_MARK);
    }
// sl:end
// po:end
// sf:TREE_TONE+
    // Keep diagnostic light and AO channels linear on both sides of
    // foliage comparisons, including original trees and opaque blades.
    if (look.ao_params.z == 0. && pr_tone_tree(inst.model)) {
        c = tree_tone(c, look.key.w, look.sun.y, lk_fog_out);
    }
// sf:end
// sf:VIRTUAL_TEXTURES+
    vt_commit();
// sf:end
    return op_film(c, in.clip.xy, (m.flags & F_BLEND) != 0u);
}

// po:on+
@fragment
fn prop_fs(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    return pr_shade(in, front, false);
}
// po:end

// pc:on+
// Alpha-tested parts: the JS foliage material's alpha test (leaf cards), and
// (props2) the sign face's outline on a plate.
fn pr_cut(in: PrOut) {
    let m = materials[in.material];
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let dlx = dpdx(in.local);
    let dly = dpdy(in.local);
    let inst = pr_instances[in.inst];
    var a = 1.0;
// cr:on+
    if ((m.flags & PR_CROWN) != 0u) {
        // a crown core (`--tree-crowns`): its leafy outline.
        if (!pr_crown_edge(in, inst, dlx, dly)) {
            discard;
        }
        return;
    }
// cr:end
    if (inst.model == PR_TREE_BASIN) {
        // a tree basin: the bed, and past its cut edge the spilled crumbs and leaves only.
        if (!pr_basin_cut(inst, in.local, dlx, dly)) {
            discard;
        }
        return;
    }
    if ((m.flags & PR_MEADOW) != 0u) {
        return;
    }
    if ((m.flags & PR_PLATE) != 0u) {
        let tile = pr_face_tile(inst.variant);
        if (tile.z > 0.0) {
            a = textureSampleLevel(pr_big, kit_sampler, pr_face_uv(tile, in.local), 1, 0.0).a;
        }
    } else {
        let vm = inst.model;
// lsh:on+
        if (pr_lsh_cut(in.uv, duvx, duvy, in.clip.xy, m.flags, m.layer, vm)) {
            return;
        }
// lsh:end
// sf:MIP_BIAS-
        let bias = 1.0;
// sf:MIP_BIAS+
        let bias = taau_grad_scale();
// sf:end
        a = pr_mask_alpha(pr_big, kit_albedo, kit_sampler, m.layer, in.uv, duvx, duvy, vm, in.world,
            (m.flags & PR_BIG) != 0u, (m.flags & PR_PARK_BOT) != 0u, (m.flags & PR_LEAF) != 0u, bias);
    }
    if (a < pr.lens.y) {
        discard;
    }
}

@fragment
fn prop_fs_cut(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (!PR_NANITE_FOLIAGE) { pr_cut(in); }
    return pr_shade(in, front, true);
}
// pc:end

// po:on+
@fragment
fn prop_fs_fade(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    pr_fade_test(in);
    return pr_shade(in, front, false);
}
// po:end

// pc:on+
@fragment
fn prop_fs_cut_fade(in: PrOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    if (!PR_NANITE_FOLIAGE) { pr_fade_test(in); }
    if (!PR_NANITE_FOLIAGE) { pr_cut(in); }
    return pr_shade(in, front, true);
}
// pc:end

struct PrIdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

// po:on+
// The authored normal-incidence reflectance and grazing response blend with the
// completed HDR scene. The opaque cabin and skipper stay visible through the pane.
fn pr_marine_glass(in: PrOut) -> vec4<f32> {
    let m = materials[in.material];
    let normal = normalize(in.normal);
    let view = normalize(pr.cam.xyz - in.world);
    let r = reflect(-view, normal);
    let incidence = clamp(abs(dot(view, normal)), 0.0, 1.0);
    let alpha = mix(m.base.a, 1.0, pow(1.0 - incidence, 5.0)) * (1.0 - in.fade.x);
    return vec4<f32>(m.base.rgb * lk_sky_spec(r, lk_sky_sample(r)), alpha);
}

@fragment
fn prop_fs_marine_glass(in: PrOut) -> @location(0) vec4<f32> {
    return pr_marine_glass(in);
}

@fragment
fn prop_fs_marine_glass_ids(in: PrOut) -> PrIdsOut {
    return PrIdsOut(pr_marine_glass(in), vec2<u32>(0xfffffffdu, in.material));
}
// po:end

// pc:on+
@fragment
fn prop_fs_cut_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    if (!PR_NANITE_FOLIAGE) { pr_cut(in); }
    var out: PrIdsOut;
    out.color = pr_shade(in, front, true);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}
// pc:end

// po:on+
@fragment
fn prop_fs_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    var out: PrIdsOut;
    out.color = pr_shade(in, front, false);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}

@fragment
fn prop_fs_fade_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    pr_fade_test(in);
    var out: PrIdsOut;
    out.color = pr_shade(in, front, false);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}
// po:end

// pc:on+
@fragment
fn prop_fs_cut_fade_ids(in: PrOut, @builtin(front_facing) front: bool) -> PrIdsOut {
    if (!PR_NANITE_FOLIAGE) { pr_fade_test(in); }
    if (!PR_NANITE_FOLIAGE) { pr_cut(in); }
    var out: PrIdsOut;
    out.color = pr_shade(in, front, true);
    out.ids = vec2<u32>(0xfffffffdu, in.material);
    return out;
}
// pc:end
