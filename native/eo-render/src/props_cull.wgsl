// GPU cull and level of detail of the static street props (appended
// to props_types.wgsl, and to occlusion.wgsl in the Hi-Z variant).
//
// Views: 0 the camera, 1..3 the sun cascades, 4..5 (props2) the camera's
// cross-fade pair: an instance inside the band before a level's edge is
// drawn twice, its leaving level in view 4 and its arriving level in view 5,
// with complementary screen-space dither (no pop); inside the band before its
// draw distance it fades out in view 4 alone. A frame runs this twice:
//   * before the city pass (`run S`): the cascades the look refreshes (and
//     the camera when occlusion is off this frame);
//   * inside the occlusion pass, after the pyramid is built (`run C`, the
//     Hi-Z variant): the camera, tested against this frame's pyramid
//     (`hzb_occluded`, the city's own conservative test), drawn by the late
//     city pass.
// Each run: classify (one invocation per instance slot: distance level,
// frustum / cascade box, Hi-Z, a slot in its (view, mesh) bucket), offsets
// (one workgroup: prefix sums, then (props2) one compacted command list per
// (view, part) with its count, for a count-driven multi-draw), scatter (the
// visible lists).

struct PrShadowViewPadded {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
    pad: array<vec4<f32>, 11>,
};

@group(0) @binding(0) var<uniform> pr: PrParams;
@group(0) @binding(1) var<storage, read> pr_instances: array<PrInstance>;
@group(0) @binding(2) var<storage, read> pr_models: array<PrModel>;
@group(0) @binding(3) var<storage, read> pr_meshes: array<PrMesh>;
// One word per (instance, view): mesh << 20 | slot, or PR_NONE.
@group(0) @binding(4) var<storage, read_write> pr_records: array<u32>;
@group(0) @binding(5) var<storage, read_write> pr_visible: array<u32>;
// [0, VM) counts per (view, mesh); [VM, 2VM) offsets.
@group(0) @binding(6) var<storage, read_write> pr_counts: array<atomic<u32>>;
// VIEWS x 2 parts (opaque, alpha-tested) lists of M commands, compacted.
@group(0) @binding(7) var<storage, read_write> pr_cmds: array<u32>;
// Per view: instances drawn, triangles.
@group(0) @binding(8) var<storage, read_write> pr_stats: array<atomic<u32>, 16>;
@group(0) @binding(9) var<uniform> pr_cascades: array<PrShadowViewPadded, 3>;
// commands in each list (the multi-draw count).
@group(0) @binding(10) var<storage, read_write> pr_list_counts: array<u32>;

const PR_FADE_BAND: f32 = 0.12;

struct PrSphere {
    c: vec3<f32>,
    r: f32,
};

fn pr_sphere(i: PrInstance, m: PrModel) -> PrSphere {
    var s: PrSphere;
    let v = pr_veg_scale(i);
    s.c = i.pos + pr_rot(i.yaw, m.center * i.scale * v);
    // a tree's lean (`pr_tree_lean`) shears its points by their height: the centre with
    // them, and the radius by the shear's length (zero for everything else)
    let lean = pr_tree_lean(i);
    let cy = (m.center * i.scale * v).y;
    s.c = s.c + vec3<f32>(lean.x * cy, 0.0, lean.y * cy);
    s.r = m.radius * max(max(i.scale.x, i.scale.y), i.scale.z) * v * (1.0 + length(pr_veg_grad(i)) + length(lean));
    if (pr_shaped_crown(i)) {
        let g = 4.0 * unpack2x16snorm(i.pad);
        s.c = i.pos + pr_rot(i.yaw, pr_local(i, m.center));
        s.r *= 1.0 + abs(g.x * g.y);
    }
    if (pr_afloat_on(i)) {
        s.r = s.r * 1.12; // a boat's roll and pitch turn it about its waterline (`pr_afloat`)
    }
    if ((pr.mode.z & PR_F_WEATHER_WIND) != 0u && (i.model == PR_TREE || i.model == PR_PALM || (i.model >= PR_TREE_BASE && i.model < PR_OH_BASE))) {
        s.r = s.r + pr.wind.z * 2.5 * max(i.scale.y, 1.0);
    }
// lo:on+
    if (pr_loose(i)) {
        s.c = i.pos + pr_rot(i.yaw, pr_local(i, m.center)); // lying down, its middle is beside its foot
    }
// lo:end
    return s;
}

fn pr_in_camera(s: PrSphere) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = pr.planes[p];
        if (dot(pl.xyz, s.c) + pl.w < -s.r) {
            return false;
        }
    }
    return true;
}

fn pr_in_cascade(c: u32, s: PrSphere) -> bool {
    let m = pr_cascades[c].view_proj;
    let r0 = vec4<f32>(m[0].x, m[1].x, m[2].x, m[3].x);
    let r1 = vec4<f32>(m[0].y, m[1].y, m[2].y, m[3].y);
    let r2 = vec4<f32>(m[0].z, m[1].z, m[2].z, m[3].z);
    let r3 = vec4<f32>(m[0].w, m[1].w, m[2].w, m[3].w);
    var planes = array<vec4<f32>, 6>(r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2);
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = planes[p];
        let l = length(pl.xyz);
        if (l > 1e-12 && dot(pl.xyz, s.c) + pl.w < -s.r * l) {
            return false;
        }
    }
    return true;
}

fn pr_mesh_at(m: PrModel, lod: u32) -> u32 {
    if (lod == 3u) {
        return m.meshes.w;
    }
    var l = min(lod, 2u);
    loop {
        if (m.meshes[l] != PR_NONE || l == 0u) {
            break;
        }
        l = l - 1u;
    }
    return m.meshes[l];
}

// (G2) One shadow rule for plants (eo-app `--no-plant-cast-rule` clears PR_F_PLANT_CAST).
const PR_F_PLANT_CAST: u32 = 512u;
// a model's `casts.y` bits (props_lib2.rs `CAST_PLANT`, `CAST_EMERGENT`)
const PR_CAST_PLANT: u32 = 1u;
const PR_CAST_EMERGENT: u32 = 2u;
// ti:on+
// (`--tree-shadow-detail`) a street tree casts into the two nearer cascades from its middle level
const PR_F_TREE_SHADOW: u32 = 2048u;
// ti:end

// The cascades an instance casts into: its model's own (`casts.x`), or (G2) at least the near
// one for a plant whose drawn height (`casts.w`, metres: the top of its levels, props_lib2.rs
// `plant_casters`) times the instance's largest scale and its thinning's growth reaches
// `pr.mode.w` (props_lib2.rs `plant_cast_h0`: two of the near cascade's texels over the height
// its receiver bias hides). A plant standing in water (emergent) keeps its own.
fn pr_plant_casts(i: PrInstance, m: PrModel) -> u32 {
    if ((pr.mode.z & PR_F_PLANT_CAST) == 0u || (m.casts.y & (PR_CAST_PLANT | PR_CAST_EMERGENT)) != PR_CAST_PLANT) {
        return m.casts.x;
    }
    let h = bitcast<f32>(m.casts.w) * max(max(i.scale.x, i.scale.y), i.scale.z) * pr_veg_scale(i);
    return select(m.casts.x, max(m.casts.x, 1u), h >= bitcast<f32>(pr.mode.w));
}

fn pr_take(view: u32, mesh: u32) -> u32 {
    let slot = atomicAdd(&pr_counts[view * pr.counts.y + mesh], 1u);
    return (mesh << 20u) | slot;
}

fn pr_lod_of(m: PrModel, d: f32) -> u32 {
    if (d < m.lod.x) {
        return 0u;
    }
    if (d < m.lod.y) {
        return 1u;
    }
    return 2u;
}

// Use identical, projection-aware thresholds for classify and scatter.
// Only the Brisbane box model (casts.w == 2) has the four matching tiers.
fn pr_eye_model(inst: PrInstance, sphere: PrSphere) -> PrModel {
    var m = pr_models[inst.model];
    if (PR_BOX_MODEL != PR_NONE && inst.model == PR_BOX_MODEL && m.casts.w == 2u) {
        let coverage = box_projection(pr.view_proj, inst.scale);
// ti:on+
        if (PR_BOX_ZOOM && m.casts.z != 0u) {
            m.lod.y *= box_range(coverage);
        }
// ti:end
        m.lod.z = clamp(8.0 * coverage, 5.5, 18.0);
        m.lod.x = clamp(40.0 * coverage, 26.0, m.lod.y * 0.84);
    }
// ts:on+
    // (`--tree-screen-size`) a street tree's levels by its size on the screen; one placed by
    // hand has no picture to hand over to, so it keeps its own
    if (m.casts.z != 0u && (inst.variant & PR_WHOLE_BIT) == 0u) {
        let r = m.radius * max(max(inst.scale.x, inst.scale.y), inst.scale.z);
        let far = min(tree_handover(pr.view_proj, r), m.lod.w);
        let near = far / TS_MID_END_M;
        if (PR_BOX_MODEL != PR_NONE && inst.model == PR_BOX_MODEL && m.casts.w == 2u) {
            m.lod.x = min(m.lod.x, far * 0.84); // (the box tree's own near levels, as above)
            m.lod.z = min(m.lod.z, m.lod.x * 0.84);
        } else if (!PR_NANITE_FOLIAGE || (m.casts.y & 0x80000000u) == 0u) {
            m.lod.x *= near; // (Nanite plants size their near levels themselves, below)
            m.lod.z *= near;
        }
        m.lod.y = far;
    }
// ts:end
    if (PR_NANITE_FOLIAGE && (m.casts.y & 0x80000000u) != 0u && inst.model != PR_BOX_MODEL) {
        // Preserve the artist's level edges at the reference camera. Use the
        // sphere's projected tangents to extend detail off axis and on zoom.
        // The terminal boundary still belongs to the distant patch.
        let vp = pr.view_proj;
        let forward = vec3f(vp[0].w, vp[1].w, vp[2].w);
        let delta = sphere.c - pr.cam.xyz;
        // Reverse depth puts the near plane at w-z. Its signed distance
        // from the eye is negative. cam.w is focal pixels / reference focal pixels.
        let near = max(-dot(pr.planes[5], vec4f(pr.cam.xyz, 1.0)), 0.001);
        let scales = projected_edge_scales(delta, sphere.r, forward, near);
        let size = max(max(inst.scale.x, inst.scale.y), inst.scale.z) * pr_veg_scale(inst);
        let d = max(length(delta) - sphere.r, 0.0);
        let range = max(m.lod.x, max(m.lod.y, m.lod.z));
        let relative = pr.cam.w * size;
        if (scales.y > 0.0 && range > 0.0 && nanite_cut(scales, relative, range, 0.0)) {
            let factor = clamp(relative * max(d, 0.01) / max(scales.x, 0.01), 1.0, 4.0);
// ti:off+
            m.lod.y = min(m.lod.y * factor, m.lod.w);
// ti:on+
            if (m.casts.z == 0u) { m.lod.y = min(m.lod.y * factor, m.lod.w); }
// ti:end
            m.lod.x = min(m.lod.x * factor, select(m.lod.w, m.lod.y * (1.0 - PR_FADE_BAND), m.lod.y > 0.0));
            m.lod.z = min(m.lod.z * factor, m.lod.x * (1.0 - PR_FADE_BAND));
        }
    }
// ti:on+
    // (a plant placed by hand: no impostor stands in, so no camera end)
    if ((inst.variant & PR_WHOLE_BIT) != 0u) {
        m.casts.z = 0u;
    }
// ti:end
    return m;
}
fn pr_camera_lod_of(m: PrModel, d: f32) -> u32 {
    if (m.meshes.w != PR_NONE && d < m.lod.z) {
        return 3u;
    }
    return pr_lod_of(m, d);
}

// the cross-fade of an instance at distance d: x the fade (0 none,
// 0..1 inside the band), y the arriving level's mesh (PR_NONE: fading out).
fn pr_fade(m: PrModel, lod: u32, d: f32) -> vec2<u32> {
    if ((pr.mode.z & PR_F_FADE) == 0u) {
        return vec2<u32>(0u, PR_NONE);
    }
// ti:off+
    var e = m.lod.w;
    if (lod == 0u) {
        e = min(m.lod.x, m.lod.w);
    } else if (lod == 1u) {
        e = min(m.lod.y, m.lod.w);
    } else if (lod == 3u) {
        e = min(m.lod.z, m.lod.w);
    }
// ti:on+
    // (`--tree-impostors`) a camera end (`casts.z`: at its mid level's end) in place of the draw
    // distance: the instance fades out there alone (its impostor fades in over the same band,
    // tree_impostors.wgsl)
    let end = select(m.lod.w, min(m.lod.y, m.lod.w), m.casts.z != 0u);
    var e = end;
    if (lod == 0u) {
        e = min(m.lod.x, end);
    } else if (lod == 1u) {
        e = min(m.lod.y, end);
    } else if (lod == 3u) {
        e = min(m.lod.z, end);
    }
// ti:end
    let band = e * PR_FADE_BAND;
    if (d <= e - band) {
        return vec2<u32>(0u, PR_NONE);
    }
    let t = clamp((d - (e - band)) / band, 0.0, 1.0);
    var next = PR_NONE;
// ti:off+
    if (e < m.lod.w) {
// ti:on+
    if (e < end) {
// ti:end
        next = pr_mesh_at(m, select(lod + 1u, 0u, lod == 3u));
        if (next == pr_mesh_at(m, lod)) {
            return vec2<u32>(0u, PR_NONE);
        }
    }
    return vec2<u32>(max(u32(t * 255.0), 1u), next);
}

// A unique resident owner writes a zero-based, non-indexed point command.
// The appended slots are cleared before either cull. A cold or rejected
// selection leaves the ordinary indexed commands completely unchanged.
fn pr_brick_command(view: u32, instance: u32) {
    pr_cmds[arrayLength(&pr_cmds) - 12u + view] = 2u;
    let first = arrayLength(&pr_cmds) - 8u + 4u * view;
    pr_visible[arrayLength(&pr_visible) - 2u + view] = instance;
    pr_cmds[first] = 3u;
    pr_cmds[first + 1u] = atomicLoad(&pr_stats[12u + view]);
    pr_cmds[first + 2u] = 0u;
    pr_cmds[first + 3u] = 0u;
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pr.counts.x) {
        return;
    }
    for (var v = 0u; v < PR_VIEWS; v = v + 1u) {
        if ((pr.mode.x & (1u << v)) != 0u) {
            pr_records[i * PR_VIEWS + v] = PR_NONE;
        }
    }
    let inst = pr_instances[i];
    if (inst.model >= pr.counts.w) {
        return;
    }
    // Keep wild coastal scrub mounds/shrubs off the Embarcadero Plaza cobblestone pavers
    // at cull time (zero vertices drawn and zero `discard;` needed in `prop-opaque`).
    let is_wild_shrub = (inst.model >= PR_VEG_BASE + 3u && inst.model < PR_VEG_BASE + PR_VEG_GRASS)
        || (inst.model >= PR_VEG_BASE + PR_VEG_MOUND && inst.model < PR_VEG_BASE + PR_VEG_MOUND_END)
        || (inst.model >= PR_VEG_BASE + PR_VEG_SPECIES && inst.model < PR_VEG_BASE + PR_VEG_SPECIES_END);
    if (is_wild_shrub && inst.pos.x > 2692.0 && inst.pos.x < 2878.0 && inst.pos.z > -2486.0 && inst.pos.z < -2238.0) {
        return;
    }
    if (pr_veg_scale(inst) <= 0.0) {
        return; // thinned out at this distance (vegetation)
    }
    var s = pr_sphere(inst, pr_models[inst.model]);
    let d = max(distance(s.c, pr.cam.xyz) - s.r, 0.0);
    if (d * pr_reach(inst) >= pr_models[inst.model].lod.w) {
        return;
    }
    let m = pr_eye_model(inst, s);
    let population = PR_NANITE_FOLIAGE && (m.casts.y & 0x80000000u) != 0u;
    // Wind displaces the shadow and camera equally. Keep the unexpanded
    // distance for the fade computation shared with scatter.
    if (population && (pr.mode.z & PR_F_WIND) != 0u) {
        let sy = max(inst.scale.y, 0.7);
        let amp = pr.wind.z * sy;
        let horizontal = 2.7 * amp;
        let weather = horizontal + horizontal * horizontal / 5.0 + 0.14 * amp + 0.16 * sy + 0.05;
        s.r += select(0.061 * sy, weather, (pr.mode.z & PR_F_WEATHER_WIND) != 0u);
    }
    // Only the camera and caster frustum receive this conservative motion margin.
    if (PR_FIG && (m.casts.y & 0x40000000u) != 0u) {
        s.r += f32((m.casts.y >> 8u) & 65535u) * 0.001 * max(inst.scale.x, max(inst.scale.y, inst.scale.z));
    }
    let dl = pr_lod_dist(inst, d);
    let lod = pr_lod_of(m, dl);
    var brick_cut = false;
    var fine_cut = false;
    if (PR_FIG && (m.casts.y & 0x40000000u) != 0u && m.meshes.w != PR_NONE) {
        let tag = atomicLoad(&pr_stats[14]);
        var terminal = m.lod.w;
// ti:on+
        if (m.casts.z != 0u) { terminal = min(terminal, m.lod.y); }
// ti:end
        let leave = select(terminal, terminal * (1. - PR_FADE_BAND), (pr.mode.z & PR_F_FADE) != 0u);
        // Keep the original fade to the terminal impostor or draw distance.
        if ((tag & 0x7fffffffu) == i + 1u && atomicLoad(&pr_stats[15]) == 0u && dl < leave) {
            fine_cut = (tag & 0x80000000u) != 0u;
            brick_cut = !fine_cut && atomicLoad(&pr_stats[12]) > 0u;
        }
    }
// ti:off+
    if ((pr.mode.x & 1u) != 0u && pr_in_camera(s)) {
// ti:on+
    // (`--tree-impostors`) a model with a camera end (`casts.z`: a street tree, at its mid level's
    // end) leaves the camera there for its impostor; its sun casters stay as they were
    if ((pr.mode.x & 1u) != 0u && (m.casts.z == 0u || dl < m.lod.y) && pr_in_camera(s)) {
// ti:end
        let r = vec3<f32>(s.r);
        let screen_small = ((pr.mode.z & PR_F_SCREEN_CULL) != 0u)
            && ((s.r * abs(pr.view_proj[1][1])) / max(d + s.r, 1.0) < 0.0014);
        if (!screen_small && !pr_occluded(s.c - r, s.c + r)) {
            let camera_lod = pr_camera_lod_of(m, dl);
            let mesh = pr_mesh_at(m, camera_lod);
            if (brick_cut) {
                pr_brick_command(0u, i);
            } else if (fine_cut) {
                pr_cmds[arrayLength(&pr_cmds) - 12u] = 1u;
                pr_records[i * PR_VIEWS] = pr_take(0u, m.meshes.w);
            } else if (mesh != PR_NONE) {
                let f = pr_fade(m, camera_lod, dl);
                if (f.x == 0u) {
                    pr_records[i * PR_VIEWS] = pr_take(0u, mesh);
                } else {
                    pr_records[i * PR_VIEWS + 4u] = pr_take(4u, mesh);
                    if (f.y != PR_NONE) {
                        pr_records[i * PR_VIEWS + 5u] = pr_take(5u, f.y);
                    }
                }
            }
        }
    }
    // Sun casters: the model's cascades, a coarser level further out (the
    // role of the JS caster policy: small kit casts into the near cascade only).
    // A yard plant (pr_reach under 1) casts into the near cascade only, at its
    // coarsest level: a garden holds thousands, and a shrub's shadow is a soft mass.
    // Small props (< 1.8 m radius in cascade 1, < 3.5 m in cascade 2) are sub-texel
    // in outer cascades, and mid-range/outer-cascade casters use their coarsest LOD.
    // A plant casts into the near cascade by its drawn height (`pr_plant_casts`).
    let yard = pr_reach(inst) < 1.0;
    let casts = pr_plant_casts(inst, m);
    for (var c = 0u; c < 3u; c = c + 1u) {
        if ((pr.mode.x & (2u << c)) == 0u || c >= casts || (yard && c > 0u)
            || (c == 1u && (s.r < 2.2 || d > 98.0)) || (c == 2u && (s.r < 4.0 || d > 145.0)) || !pr_in_cascade(c, s)) {
            continue;
        }
// ti:off+
        let shadow_lod = select(max(lod, min(c + 1u, 2u)), 2u, yard || c >= 1u || d > 10.0);
// ti:on+
        var shadow_lod = select(max(lod, min(c + 1u, 2u)), 2u, yard || c >= 1u || d > 10.0);
        if ((pr.mode.z & PR_F_TREE_SHADOW) != 0u && pr_models[inst.model].casts.z != 0u && c < 2u) {
            shadow_lod = min(shadow_lod, 1u);
        }
// ti:end
        let botanical = m.casts.w == 2u && inst.model == PR_BOX_MODEL;
        let fine_shadow = botanical && c == 0u && d < 18.0;
        let ordinary = pr_mesh_at(m, select(shadow_lod, 0u, fine_shadow));
        // Match the nearest leaf shadows. Use the folded proxy beyond
        // this range and leave the other surveys and boats unchanged.
        // The radius includes the canopy and wind padding. Keep exact
        // petioles when walking under a tree, then use its matching folded
        // blades once the receiver is beyond the canopy's edge.
        let blade_reach = select(5.0, clamp(0.32 * s.r, 1.6, 3.2), PR_BOX_GROWTH);
        let close_shadow = m.casts.w == 0u || (botanical && d < blade_reach)
            || (PR_FIG && (m.casts.y & 0x40000000u) != 0u);
        if (c == 0u && brick_cut && atomicLoad(&pr_stats[13]) > 0u) {
            pr_brick_command(1u, i);
            continue;
        }
        // A clipped or empty sun raster must not suppress the caster.
        // The fine mesh uses this same pose, including the moving leaves.
        if (c == 0u && (fine_cut || brick_cut)) {
            pr_cmds[arrayLength(&pr_cmds) - 11u] = 1u;
        }
        var mesh = select(ordinary, m.meshes.w, c == 0u && m.meshes.w != PR_NONE && ((dl < m.lod.z && close_shadow) || fine_cut || brick_cut));
        if (population && c == 0u) {
            mesh = pr_mesh_at(m, pr_camera_lod_of(m, dl));
        }
        if (mesh != PR_NONE) {
            pr_records[i * PR_VIEWS + 1u + c] = pr_take(1u + c, mesh);
        }
    }
}

fn pr_leaf_repeats(m: PrMesh) -> u32 {
    return select(1u, m.pad2 & 65535u, PR_FIG && (m.pad2 & 0x20000000u) != 0u);
}

fn pr_write_cmd(slot: u32, count: u32, instances: u32, first: u32, base_vertex: i32, first_instance: u32) {
    let b = slot * 5u;
    pr_cmds[b] = count;
    pr_cmds[b + 1u] = instances;
    pr_cmds[b + 2u] = first;
    pr_cmds[b + 3u] = bitcast<u32>(base_vertex);
    pr_cmds[b + 4u] = first_instance;
}

// mg:on+
// Close interiors are either the steady mesh (0) or the outgoing mesh (4).
// One command per hull and camera list. Writing empty counts removes last frame's instances.
fn pr_glass_cmd(mesh: PrMesh, view: u32, instances: u32, first_instance: u32) {
    if (mesh.glass_slot > 0u && (view == 0u || view == 4u)) {
        let slot = PR_VIEWS * 2u * pr.counts.y + 2u * (mesh.glass_slot - 1u) + u32(view == 4u);
        pr_write_cmd(slot, mesh.glass_count, instances, mesh.cut_first, mesh.base_vertex, first_instance);
    }
}
// mg:end

// Up to PR_MESH_MAX meshes (eo-render props.rs `PROP_MESH_MAX`): each view's per-mesh counts,
// then (in place) their exclusive prefix sum; a mesh's count is the gap to the next offset
// (the view's total past the last). With the 256-thread scan scratch (`pr_wg_blk`), total
// workgroup storage is 9,220 bytes for the standard layout. Larger survey libraries
// specialize these three declarations together, within the device's storage budget.
// stock:on+
const PR_MESH_MAX: u32 = 2048u;
const PR_CHUNK: u32 = 8u; // PR_MESH_MAX / 256 (at most 32: a thread's meshes are bits of one u32 mask)
// One workgroup per view (`offsets` is dispatched PR_VIEWS wide): a view's offsets and
// command lists read and write only that view's counts, commands and list counts, so
// the views run side by side instead of one after another in a single workgroup.
var<workgroup> pr_wg: array<u32, 2048>; // PR_MESH_MAX: this view's per-mesh offsets
// stock:end
var<workgroup> pr_wg_total: array<u32, 1>; // this view's instance total
var<workgroup> pr_wg_blk: array<u32, 256>; // 256-thread parallel scan / reduction scratch

fn pr_wg_count(j: u32, meshes: u32) -> u32 {
    // A select would still load one past pr_wg when the last slot is in use.
    if (j + 1u == meshes) {
        return pr_wg_total[0] - pr_wg[j];
    }
    return pr_wg[j + 1u] - pr_wg[j];
}

// lp:on+
// Camera, outgoing and incoming cross-fade cutout lists (props.rs draw_routed).
fn pr_lp_count_index(view: u32) -> u32 {
    return PR_VIEWS * 2u + select(select(0u, 1u, view == 4u), 2u, view == 5u);
}
// lp:end

// Parallel 256-thread inclusive Hillis-Steele prefix sum of `pr_wg_blk` in place.
// Caller must invoke in uniform control flow after writing `pr_wg_blk[t]`.
fn pr_wg_scan256(t: u32) {
    workgroupBarrier();
    for (var step = 1u; step < 256u; step = step << 1u) {
        var add = 0u;
        if (t >= step) {
            add = pr_wg_blk[t - step];
        }
        workgroupBarrier();
        pr_wg_blk[t] = pr_wg_blk[t] + add;
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn offsets(@builtin(local_invocation_index) t: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let v = wg.x;
    let meshes = pr.counts.y;
    let cap = pr.counts.z;
    let mode_y = pr.mode.y;
    if (v >= PR_VIEWS || (mode_y & (1u << v)) == 0u) {
        return;
    }
    let lo = t * PR_CHUNK;
    let hi = min(lo + PR_CHUNK, meshes);

    // Phase 1: parallel prefix sum of the view's per-mesh counts, and its triangle stats.
    var local_sum = 0u;
    var local_tris = 0u;
    for (var j = lo; j < hi; j = j + 1u) {
        let n = atomicLoad(&pr_counts[v * meshes + j]);
        pr_wg[j] = local_sum;
        if (n > 0u) {
            let mesh = pr_meshes[j];
            local_tris = local_tris + n * (mesh.count + mesh.cut_count * pr_leaf_repeats(mesh)) / 3u;
// mg:on+
            if (v == 0u || v == 4u) { local_tris += n * mesh.glass_count / 3u; }
// mg:end
            local_sum = local_sum + n;
        }
    }
    pr_wg_blk[t] = local_sum;
    pr_wg_scan256(t);
    var blk_off = 0u;
    if (t > 0u) {
        blk_off = pr_wg_blk[t - 1u];
    }
    let total = pr_wg_blk[255u];
    for (var j = lo; j < hi; j = j + 1u) {
        let off = blk_off + pr_wg[j];
        pr_wg[j] = off;
        atomicStore(&pr_counts[(PR_VIEWS + v) * meshes + j], off);
// mg:on+
        pr_glass_cmd(pr_meshes[j], v, atomicLoad(&pr_counts[v * meshes + j]), v * pr.counts.z + off);
// mg:end
    }
    if (t == 0u) {
        pr_wg_total[0] = total;
        atomicStore(&pr_stats[v * 2u], total);
    }
    workgroupBarrier();
    pr_wg_blk[t] = local_tris;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
        if (t < stride) {
            pr_wg_blk[t] = pr_wg_blk[t] + pr_wg_blk[t + stride];
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        atomicStore(&pr_stats[v * 2u + 1u], pr_wg_blk[0u]);
    }
    workgroupBarrier();

    // Phase 2: parallel command list compaction per part (k = 2v: the main part, 2v + 1: the cut part),
    // preserving mesh order. An empty view (`total == 0u`) skips the mesh reads and zeroes its slots.
    for (var part = 0u; part < 2u; part = part + 1u) {
        let k = v * 2u + part;
        let cut = part == 1u;
// lp:off+
        let main_end = meshes;
// lp:on+
        let lp_active = cut && pr_lp_view(v);
        let main_end = select(meshes, PR_LP_FIRST, lp_active);
// lp:end
        let main_hi = min(hi, main_end);
        var c_main = 0u;
        var m_main = 0u;
        if (total > 0u) {
            for (var j = lo; j < main_hi; j = j + 1u) {
                let n = pr_wg_count(j, meshes);
                if (n > 0u) {
                    let mesh = pr_meshes[j];
                    let cnt = select(mesh.count, mesh.cut_count, cut);
                    if (cnt > 0u) {
                        m_main = m_main | (1u << (j - lo));
                        c_main = c_main + 1u;
                    }
                }
            }
        }
        pr_wg_blk[t] = c_main;
        pr_wg_scan256(t);
        var slot = 0u;
        if (t > 0u) {
            slot = pr_wg_blk[t - 1u];
        }
        let cursor_total = pr_wg_blk[255u];
        if (m_main != 0u) {
            for (var j = lo; j < main_hi; j = j + 1u) {
                if ((m_main & (1u << (j - lo))) != 0u) {
                    let n = pr_wg_count(j, meshes);
                    let mesh = pr_meshes[j];
                    let cnt = select(mesh.count, mesh.cut_count, cut);
                    let first = select(mesh.first, mesh.cut_first, cut);
                    let repeat = select(1u, pr_leaf_repeats(mesh), cut);
                    pr_write_cmd(k * meshes + slot, cnt, n * repeat, first, mesh.base_vertex, (v * cap + pr_wg[j]) * repeat);
                    slot = slot + 1u;
                }
            }
        }
        if (t == 0u) {
            pr_list_counts[k] = cursor_total;
        }
        for (var j = cursor_total + t; j < main_end; j = j + 256u) {
            pr_write_cmd(k * meshes + j, 0u, 0u, 0u, 0, 0u);
        }
// lp:on+
        if (lp_active) {
            // (`--leaf-pbr`) compact routed meshes' alpha-tested commands into slots
            // [PR_LP_FIRST .. meshes) with their count in pr_list_counts[PR_VIEWS*2 + lp_slot].
            let lp_lo = max(lo, PR_LP_FIRST);
            var c_lp = 0u;
            var m_lp = 0u;
            if (total > 0u) {
                for (var j = lp_lo; j < hi; j = j + 1u) {
                    let n = pr_wg_count(j, meshes);
                    if (n > 0u && pr_meshes[j].cut_count > 0u) {
                        m_lp = m_lp | (1u << (j - lo));
                        c_lp = c_lp + 1u;
                    }
                }
            }
            // Every lane must finish reading the main cutout prefix before reusing it.
            workgroupBarrier();
            pr_wg_blk[t] = c_lp;
            pr_wg_scan256(t);
            var lp_slot = 0u;
            if (t > 0u) {
                lp_slot = pr_wg_blk[t - 1u];
            }
            let lp_total = pr_wg_blk[255u];
            if (m_lp != 0u) {
                for (var j = lp_lo; j < hi; j = j + 1u) {
                    if ((m_lp & (1u << (j - lo))) != 0u) {
                        let n = pr_wg_count(j, meshes);
                        let lp = pr_meshes[j];
                        let repeat = pr_leaf_repeats(lp);
                        pr_write_cmd(k * meshes + PR_LP_FIRST + lp_slot, lp.cut_count, n * repeat, lp.cut_first, lp.base_vertex, (v * cap + pr_wg[j]) * repeat);
                        lp_slot = lp_slot + 1u;
                    }
                }
            }
            if (t == 0u) {
                pr_list_counts[pr_lp_count_index(v)] = lp_total;
            }
            for (var z = PR_LP_FIRST + lp_total + t; z < meshes; z = z + 256u) {
                pr_write_cmd(k * meshes + z, 0u, 0u, 0u, 0, 0u);
            }
        }
// lp:end
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pr.counts.x) {
        return;
    }
    let meshes = pr.counts.y;
    var fade_word = 0u;
    if ((pr.mode.x & 48u) != 0u && (pr_records[i * PR_VIEWS + 4u] != PR_NONE)) {
        // the fade (0..255) rides the visible word.
        let inst = pr_instances[i];
        let s = pr_sphere(inst, pr_models[inst.model]);
        let m = pr_eye_model(inst, s);
        let d = max(distance(s.c, pr.cam.xyz) - s.r, 0.0);
        let dl = pr_lod_dist(inst, d);
        fade_word = pr_fade(m, pr_camera_lod_of(m, dl), dl).x << 17u;
    }
    for (var v = 0u; v < PR_VIEWS; v = v + 1u) {
        if ((pr.mode.x & (1u << v)) == 0u) {
            continue;
        }
        let r = pr_records[i * PR_VIEWS + v];
        if (r == PR_NONE) {
            continue;
        }
        let mesh = r >> 20u;
        let slot = r & 0xfffffu;
        let at = v * pr.counts.z + atomicLoad(&pr_counts[(PR_VIEWS + v) * meshes + mesh]) + slot;
        pr_visible[at] = select(i, i | fade_word, v >= 4u);
    }
}
