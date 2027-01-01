// street props into the sun shadow cascades (appended to
// props_types.wgsl). Group 0: the look's cascade view (dynamic offset);
// group 2: the props data. Opaque parts depth only; alpha-tested parts
// (leaf cards, props2: sign outlines) discard as the colour pass does. The
// wind sway is the colour pass's own (`pr_wind`), so the shadow follows the tree.

struct PrShadowView {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
};

struct PrMaterial {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

const PR_S_CUT: u32 = 512u;
const PR_S_BIG: u32 = 32768u;
const PR_LEAF: u32 = 65536u;
// a tree's crown core (`--tree-crowns`, props_draw.wgsl `PR_CROWN`), and the
// size of the sun's gaps through it.
const PR_S_CROWN: u32 = 67108864u;
const PR_S_CROWN_DAPPLE_M: f32 = 0.45;
// curated park botanical PBR alpha-cutout cards (props_lib.rs `P_PARK_BOTANICAL`, bit 27).
const PR_S_PARK_BOT: u32 = 134217728u;

@group(0) @binding(0) var<uniform> pr_sv: PrShadowView;
@group(2) @binding(0) var<uniform> pr: PrParams;
@group(2) @binding(1) var<storage, read> pr_instances: array<PrInstance>;
@group(2) @binding(2) var<storage, read> pr_visible: array<u32>;
@group(2) @binding(6) var pr_albedo: texture_2d_array<f32>;
@group(2) @binding(7) var pr_sampler: sampler;
@group(2) @binding(8) var<storage, read> pr_materials: array<PrMaterial>;
@group(2) @binding(9) var pr_big: texture_2d_array<f32>;

struct PrShadowOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) material: u32,
    // the tree's own metres (a crown core's dapple).
    @location(2) local: vec3<f32>,
};

@vertex
fn prop_shadow_vs(
    @location(0) src_pos: vec3<f32>,
    @location(2) src_uv: vec2<f32>,
    @location(4) src_material: u32,
    @location(5) src_sway: f32,
    @builtin(instance_index) ii: u32,
    @builtin(vertex_index) vi: u32,
) -> PrShadowOut {
    var visible = ii;
    var blade = PrPageVertex(src_pos, vec4f(0.), src_uv, vec4f(0.), src_material, src_sway);
    if (pr_grove_marker(ii, vi, pr_fig_tag(src_sway) || pr_brick_point_tag(src_sway))) {
        let rec = pr_grove_record(ii);
        let shade = vec4u(pr_visible[rec], pr_visible[rec + 1u], pr_visible[rec + 2u], pr_visible[rec + 3u]);
        let header = pr_grove_header(ii, shade.y);
        let start = pr_grove_block(header, pr_visible[header + 2u], shade.y);
        let brick = vec4u(pr_visible[start], pr_visible[start + 1u], pr_visible[start + 2u], pr_visible[start + 3u]);
        let bit = pr_grove_bit(ii, brick.xy, pr_visible[start + 4u]);
        blade = pr_grove_vertex(vi, pr_visible[header + 1u], bit, shade, brick);
        visible = pr_visible[header];
    } else if (pr_brick_point_tag(src_sway)) {
        // C0 resolved the occluder in its own projection and depth range.
        let at = pr_brick_point_at(ii, true);
        let hit = pr_brick_point_vertex(at).surface;
        let slot = pr_visible[arrayLength(&pr_visible) - 1u] & PR_INDEX_MASK;
        let clip = pr_brick_point_clip(at, pr_brick_point_delta(src_sway, true));
        return PrShadowOut(clip, hit.uv, hit.material, hit.pos * pr_instances[slot].scale);
    } else if (pr_fig_tag(src_sway)) {
        visible = pr_fig_visible(ii, src_sway);
        blade = pr_fig_vertex(blade, ii, false).surface;
    }
    let inst = pr_instances[pr_visible[visible] & PR_INDEX_MASK];
    let pos = blade.pos;
    let uv = blade.uv;
    let material = blade.material;
    let sway = blade.sway;
    let mf = pr_materials[material].flags;
    let is_leaf = (mf & PR_LEAF) != 0u || ((mf & (PR_S_PARK_BOT | PR_S_CUT)) == (PR_S_PARK_BOT | PR_S_CUT));
    var vpos = pos;
    if (PR_NANITE_FOLIAGE) { vpos = pr_verge_vertex(inst, pos); }
    let world = pr_world_leaf(inst, vpos, uv, sway, is_leaf);
    var out: PrShadowOut;
    // A crown core casts only where its tree draws it: past the near ring
    // (material params.w, to the trunk), not from a near tree's caster.
    let core = pr_materials[material];
    if ((core.flags & PR_S_CROWN) != 0u && distance(inst.pos, pr.cam.xyz) < core.params.w) {
        out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.uv = uv;
        out.material = material;
        out.local = vec3<f32>(0.0);
        return out;
    }
    out.clip = pr_sv.view_proj * vec4<f32>(world, 1.0);
    out.uv = uv;
    out.material = material;
    out.local = pos * inst.scale;
    return out;
}

const PR_S_SPRIG_SHUT: bool = false;

fn pr_sprig_hash(at: vec2<u32>) -> f32 {
    var h = at.x * 374761393u + at.y * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0x00ffffffu) / 16777216.0;
}

@fragment
fn prop_shadow_cut_fs(in: PrShadowOut) {
    let m = pr_materials[in.material];
    if ((m.flags & PR_S_CROWN) != 0u) {
        // a crown core: the sun through the gaps between its clumps, a dappled shadow.
        if (pr_crown_noise(in.local / PR_S_CROWN_DAPPLE_M) < 0.3) {
            discard;
        }
        return;
    }
    var a = 1.0;
    if (PR_S_SPRIG_SHUT && (m.flags & PR_S_BIG) != 0u && m.layer == 0 && (m.flags & PR_LEAF) != 0u) {
        // (`--canopy-shade`; canopy.rs `SPRIG_MIP`, `SPRIG_CUT`) a sprig's card stops the sun
        // inside its outline: the atlas's fifth mip, cut low. The drawn leaf is as it was.
        a = textureSampleLevel(pr_big, pr_sampler, in.uv, m.layer, 5.0).a * 10.5;
        // (canopy/sprig_cover.rs) the form's cover: that share of the atlas's places shut (above
        // zero) or opened, so every form of a tree passes the sun alike.
        let cover = m.rough_flatten / 0.49;
        if (cover != 0.0) {
            let at = vec2<u32>(fract(in.uv) * 64.0);
            if (pr_sprig_hash(at) < abs(cover)) { a = select(0.0, 1.0, cover > 0.0); }
        }
    } else if ((m.flags & PR_S_BIG) != 0u) {
        a = textureSampleLevel(pr_big, pr_sampler, in.uv, m.layer, 1.0).a;
    } else if ((m.flags & 8192u) == 0u) {
        // Sample full 512px mip 0 on park botanical cutouts for razor-sharp lacy palm/shrub shadows.
        let mip = select(1.0, 0.0, (m.flags & PR_S_PARK_BOT) != 0u);
        a = textureSampleLevel(pr_albedo, pr_sampler, in.uv, m.layer, mip).a;
    }
    if (a < pr.lens.y) {
        discard;
    }
}
