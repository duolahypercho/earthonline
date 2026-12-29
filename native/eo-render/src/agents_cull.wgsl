// Moving things: GPU cull and level of detail (appended to agents_types.wgsl).
//
// One compute pass a frame, five dispatches, nothing per agent on the CPU:
//   classify  (one invocation per agent) bounding sphere against the camera
//             frustum; visible agents fill a distance histogram per class;
//   cutoffs   (one invocation) walks the histograms nearest first and finds,
//             per detail tier, the distance bin where the tier's cap (the JS
//             hero overlay's / crowd budget's caps) or its radius is reached:
//             the nearest agents get the finest tier, the rest are demoted,
//             as `chooseHeroTier` and the crowd bands do;
//   assign    (one invocation per agent) picks the camera tier and, per sun
//             shadow cascade, a coarser caster tier (sphere against the
//             cascade's box: casters behind the camera still cast), and takes
//             a slot in that (view, mesh) bucket;
//   offsets   (one invocation) prefix-sums the buckets and writes one
//             DrawIndexedIndirect per (view, mesh): count = agents in it,
//             first_instance = where its visible-list run starts;
//   scatter   (one invocation per agent) writes agent | lod << 28 into the runs.
// Views: 0 the camera (an opaque and a transparent list), 1..3 the cascades.
// A tier's agents are drawn by ONE instanced command, all of them by ONE
// multi-draw per list.

struct AgShadowViewPadded {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
    pad: array<vec4<f32>, 11>,
};

const AG_VIEWS: u32 = 4u;
const AG_BINS: u32 = 512u;
const AG_BIN_M: f32 = 0.5;
const AG_NONE: u32 = 0xffffffffu;
// Counter words of `ag_stats`: per view instances drawn and triangles; then
// per class instances submitted (vehicles, people, creatures).
const AG_STATS: u32 = 12u;
// sf:NPC_HERO+
// (`--npc-hero`) eo_agents::AGENT_HERO_CLAIMED (1 << 15): a person the hero
// renderer draws this frame (people_hero.rs), while `ag.misc.z` bit 6 says it
// draws any. The crowd leaves it out of the camera view and cascade 0 (the
// hero draws both) and keeps it in cascades 1 and 2.
const AG_HERO_CLAIMED: u32 = 32768u;
fn ag_hero_claimed(a: AgAgent, cls: u32) -> bool {
    return (ag.misc.z & 64u) != 0u && cls == 1u && (a.flags & AG_HERO_CLAIMED) != 0u;
}
// sf:end

@group(0) @binding(0) var<uniform> ag: AgParams;
@group(0) @binding(1) var<storage, read> ag_agents: array<AgAgent>;
@group(0) @binding(2) var<storage, read> ag_models: array<AgModel>;
@group(0) @binding(3) var<storage, read> ag_meshes: array<AgMesh>;
// 4 words an agent: (mesh << 23 | lod << 21 | slot) per view, or AG_NONE (9 mesh bits, up to 511 meshes).
@group(0) @binding(4) var<storage, read_write> ag_records: array<u32>;
@group(0) @binding(5) var<storage, read_write> ag_visible: array<u32>;
// [0, 4M) counts per (view, mesh); [4M, 8M) offsets.
@group(0) @binding(6) var<storage, read_write> ag_counts: array<atomic<u32>>;
// [0, 3 BINS) histograms per class (vehicles, people, creatures); [3 BINS, 3 BINS + 12) cutoff bins (class * 4 + tier).
@group(0) @binding(7) var<storage, read_write> ag_hist: array<atomic<u32>>;
// 5 lists of M commands: camera opaque, camera transparent, cascades 0..2.
@group(0) @binding(8) var<storage, read_write> ag_cmds: array<u32>;
@group(0) @binding(9) var<storage, read_write> ag_stats: array<atomic<u32>, 12>;
@group(0) @binding(10) var<uniform> ag_cascades: array<AgShadowViewPadded, 3>;

struct AgSphere {
    c: vec3<f32>,
    r: f32,
};

fn ag_sphere(a: AgAgent, m: AgModel) -> AgSphere {
    var s: AgSphere;
    s.c = a.pos + ag_rotate(a.rot, m.center * a.scale);
    s.r = m.radius * max(a.scale, 1.0);
    if (m.skeleton == AG_RAIL && (a.clip & 255u) == 2u) {
        // Include longitudinal stretch and the two outside miter corners.
        s.r += 4.0 * max(a.steer - 1.0, 0.0) + 6.6 * max(abs(a.speed), abs(a.clip_phase));
    } else if (m.skeleton == AG_RAIL && (a.clip & 255u) == 4u) {
        s.c += ag_rotate(a.rot,vec3f(0.,0.,m.center.z*(a.steer-1.)));
        s.r *= max(1.,a.steer);
    } else if (m.skeleton == AG_RAIL && (a.clip & 255u) == 5u) {
        s.c += ag_rotate(a.rot,vec3f(m.center.x*(a.steer-1.),0.,0.));
        s.r *= max(1.,a.steer);
    }
    return s;
}

fn ag_in_camera(s: AgSphere) -> bool {
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = ag.planes[p];
        if (dot(pl.xyz, s.c) + pl.w < -s.r) {
            return false;
        }
    }
    return true;
}

fn ag_in_cascade(c: u32, s: AgSphere) -> bool {
    let m = ag_cascades[c].view_proj;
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

fn ag_bin(d: f32) -> u32 {
    return min(u32(d / AG_BIN_M), AG_BINS - 1u);
}

// The cull class: vehicles 0, people 1, creatures 2.
fn ag_class(m: AgModel) -> u32 {
    return min(m.model_class, 2u);
}

// The distance the tiers are taken at: the true one, except a creature's,
// scaled to the reference body (`AG_CRE_REF_R`): a body twice as large keeps
// each tier twice as far out, as its size on screen would.
fn ag_tier_distance(cls: u32, s: AgSphere) -> f32 {
    let d = distance(s.c, ag.cam.xyz);
    if (cls == 2u) {
        return d * AG_CRE_REF_R / max(s.r, 0.05);
    }
    return d;
}

@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ag.counts.x) {
        return;
    }
    let a = ag_agents[i];
    if (a.model >= ag.counts.w || (a.flags & AG_PLAYER) != 0u) {
        return;
    }
    let m = ag_models[a.model];
    let s = ag_sphere(a, m);
    if (m.skeleton == AG_RAIL || !ag_in_camera(s) || (m.model_class == AG_PERSON && a.clip == AG_CABIN_CLIP)) {
        return;
    }
    let cls = ag_class(m);
    // sf:NPC_HERO+
    if (ag_hero_claimed(a, cls)) {
        return;
    }
    // sf:end
    atomicAdd(&ag_hist[cls * AG_BINS + ag_bin(ag_tier_distance(cls, s))], 1u);
}

// Workgroup copies for the two one-workgroup passes (histograms; counts and offsets).
// 4 views x 512 meshes (16 KiB together, the default workgroup limit).
var<workgroup> ag_wg_a: array<u32, 2048>;
var<workgroup> ag_wg_b: array<u32, 2048>;

@compute @workgroup_size(256)
fn cutoffs(@builtin(local_invocation_index) l: u32) {
    for (var k = l; k < 3u * AG_BINS; k = k + 256u) {
        ag_wg_a[k] = atomicLoad(&ag_hist[k]);
    }
    workgroupBarrier();
    // One invocation per class walks its histogram in workgroup memory.
    if (l < 3u) {
        let cls = l;
        var b = 0u;
        for (var t = 0u; t < 3u; t = t + 1u) {
            var cap = ag.veh_cap[t];
            var radius = ag.veh_radius[t];
            if (cls == 1u) {
                cap = ag.ped_cap[t];
                radius = ag.ped_radius[t];
            } else if (cls == 2u) {
                cap = ag.cre_cap[t];
                radius = ag.cre_radius[t];
            }
            var n = 0u;
            loop {
                if (b >= AG_BINS || f32(b) * AG_BIN_M >= radius) {
                    break;
                }
                let h = ag_wg_a[cls * AG_BINS + b];
                if (n + h > cap) {
                    break;
                }
                n = n + h;
                b = b + 1u;
            }
            atomicStore(&ag_hist[3u * AG_BINS + cls * 4u + t], b);
        }
        // The last tier keeps its own cap (the crowd's far band); vehicles: none.
        var cap3 = ag.veh_cap[3];
        if (cls == 1u) {
            cap3 = ag.ped_cap[3];
        } else if (cls == 2u) {
            cap3 = ag.cre_cap[3];
        }
        var n3 = 0u;
        var b3 = b;
        loop {
            if (b3 >= AG_BINS) {
                break;
            }
            let h = ag_wg_a[cls * AG_BINS + b3];
            if (n3 + h > cap3) {
                break;
            }
            n3 = n3 + h;
            b3 = b3 + 1u;
        }
        atomicStore(&ag_hist[3u * AG_BINS + cls * 4u + 3u], b3);
    }
}

// Tier by distance alone (players, and the shadow casters).
fn ag_tier_by_distance(cls: u32, d: f32) -> u32 {
    var r = ag.veh_radius;
    if (cls == 1u) {
        r = ag.ped_radius;
    } else if (cls == 2u) {
        r = ag.cre_radius;
    }
    if (d < r.x) {
        return 0u;
    }
    if (d < r.y) {
        return 1u;
    }
    if (d < r.z) {
        return 2u;
    }
    if (d < r.w) {
        return 3u;
    }
    return 4u;
}

// `ag.misc.z` bit 16 (agents.rs `AgParams::misc`, eo-look shadow.rs `near_casters`).
const AG_NEAR_CASTERS: u32 = 65536u;

// The finest level a body of class `cls` casts from in cascade `c`: a coarser tier per cascade, but
// for `mine`, the player's own body and car. `live`: the opted-in live player, as in the camera
// assignment. (`--near-shadows`, `--car-cabin-shadows`) A first cascade drawn a few metres round
// the player takes everyone in it from the body the camera draws: a coarser one's flat faces
// stand out of a round sleeve and shade it in blocks.
fn ag_caster_floor(cls: u32, c: u32, mine: bool, live: bool) -> u32 {
    let near = c == 0u && (ag.misc.z & AG_NEAR_CASTERS) != 0u;
    if (cls == 1u) {
        return select(min(2u + c, 3u), 0u, near || (c == 0u && mine && live));
    }
    return select(1u + c, 0u, c == 0u && mine && (near || (ag.misc.z & 64u) != 0u));
}

fn ag_take(view: u32, mesh: u32, lod: u32) -> u32 {
    let slot = atomicAdd(&ag_counts[view * ag.counts.y + mesh], 1u);
    return (mesh << 23u) | (lod << 21u) | slot; // 9 mesh bits
}

@compute @workgroup_size(64)
fn assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ag.counts.x) {
        return;
    }
    // only the views this dispatch serves (`ag.misc.x`).
    let views = ag.misc.x;
    for (var v = 0u; v < AG_VIEWS; v = v + 1u) {
        if ((views & (1u << v)) != 0u) {
            ag_records[i * AG_VIEWS + v] = AG_NONE;
        }
    }
    let a = ag_agents[i];
    if (a.model >= ag.counts.w) {
        return;
    }
    let m = ag_models[a.model];
    let s = ag_sphere(a, m);
    let cls = ag_class(m);
    // Track modules are already selected by camera tile. They neither
    // consume the road fleet's LOD quota nor cast through the ground.
    if (m.skeleton == AG_RAIL) {
        let r = vec3<f32>(s.r);
        // A car with its own levels picks one by the distance to its nearest
        // point, a long body seen from beside it. Its casters start a level down.
        var lod = 0u;
        var caster = vec3<u32>(0u);
        if (any(m.meshes.yzw != m.meshes.xxx)) {
            let along = ag_rotate(a.rot, vec3<f32>(0.0, 0.0, 1.0));
            let to = ag.cam.xyz - s.c;
            let near = s.c + along * clamp(dot(to, along), -s.r, s.r);
            lod = min(ag_tier_by_distance(0u, distance(near, ag.cam.xyz)), 3u);
            caster = max(vec3<u32>(lod), vec3<u32>(1u, 2u, 3u));
        }
        if ((views & 1u) != 0u && ag_in_camera(s) && !ag_occluded(s.c - r, s.c + r)) {
            ag_records[i * AG_VIEWS] = ag_take(0u, m.meshes[lod], lod);
        }
        // Only above-ground trains and structures can cast a sun shadow.
        if (a.anim == 0.0) {
            for (var c = 0u; c < 3u; c++) {
                if ((views & (2u << c)) != 0u && ag_in_cascade(c, s)) {
                    ag_records[i * AG_VIEWS + c + 1u] = ag_take(c + 1u, m.meshes[caster[c]], caster[c]);
                }
            }
        }
        return;
    }
    let d = ag_tier_distance(cls, s);
    let by_distance = ag_tier_by_distance(cls, d);
    // Cabin occupants have their own small feed budget. They consume no street crowd
    // hero slots and the enclosing vehicle casts their exterior shadow.
    if (cls == AG_PERSON && a.clip == AG_CABIN_CLIP) {
        // (`--all-drivers`) as far as cars keep their near bodies (LOD 0 and 1)
        let reach = select(32.0, max(32.0, ag.veh_radius.y), (a.flags & AG_CABIN_WIDE) != 0u);
        if ((views & 1u) != 0u && d <= reach && ag_in_camera(s) && !ag_occluded(s.c - vec3<f32>(s.r), s.c + vec3<f32>(s.r))) {
            let lod = max(by_distance, select(select(3u, 2u, d < 16.0), 1u, d < 6.0));
            if (lod < 4u) { ag_records[i * AG_VIEWS] = ag_take(0u, m.meshes[lod], lod); }
        }
        return;
    }
    if ((views & 14u) != 0u) {
        atomicAdd(&ag_stats[8u + cls], 1u);
    }
    // the camera view drops an agent the pyramid hides (`ag_occluded`:
    // false before the pyramid exists; after it, `hzb_occluded` on the box
    // around the agent's bounding sphere).
    let r3 = vec3<f32>(s.r);
    // sf:NPC_HERO-
    if ((views & 1u) != 0u && ag_in_camera(s) && !ag_occluded(s.c - r3, s.c + r3)) {
    // sf:end
    // sf:NPC_HERO+
    let hero_claimed = ag_hero_claimed(a, cls);
    if (!hero_claimed && (views & 1u) != 0u && ag_in_camera(s) && !ag_occluded(s.c - r3, s.c + r3)) {
    // sf:end
        var lod = by_distance;
        if ((a.flags & AG_PLAYER) == 0u) {
            // The tiers the cutoffs leave this distance bin.
            let b = ag_bin(d);
            lod = 4u;
            for (var t = 0u; t < 4u; t = t + 1u) {
                if (b < atomicLoad(&ag_hist[3u * AG_BINS + cls * 4u + t])) {
                    lod = t;
                    break;
                }
            }
            lod = max(lod, by_distance);
            // sf:NPC_HERO+
            // Only unclaimed street residents reach this branch. The uploaded
            // model opts in when LOD1 has the same surface and baked rig.
            // A standing head at the edge of the view uses camera depth, not
            // radial distance. Shadow assignments keep their own tiers.
            if (lod < 3u && cls == AG_PERSON && a.clip <= 3u && m.wheel[0].w > 0.0) {
                let head = a.pos + ag_rotate(a.rot, (m.wheel[0].xyz + vec3f(0., 1.6, 0.)) * a.scale);
                let depth = (ag.view_proj * vec4f(head, 1.)).w;
                let focal = length(vec3f(ag.view_proj[0].y, ag.view_proj[1].y, ag.view_proj[2].y));
                if (focal > 0.0) {
                    // The head occupies 0.24 m. At 1080p, 45 and 16 pixels
                    // are enough for the last two tiers. Never promote above
                    // the existing distance and per-tier population limits.
                    let extent = focal * max(a.scale, 0.25);
                    if (depth > extent * m.wheel[0].w) { lod = max(lod, 1u); }
                    if (depth > extent * (0.12 * 1080.0 / 45.0)) { lod = max(lod, 2u); }
                    if (depth > extent * (0.12 * 1080.0 / 16.0)) { lod = 3u; }
                }
            }
            // sf:end
            // a corridor vehicle past the box tier keeps its box (the frustum's far plane ends it).
            if (lod >= 4u && cls == 0u && (a.flags & AG_CORRIDOR) != 0u && (ag.misc.w & 1u) != 0u) {
                lod = 3u;
            }
        }
        if (lod < 4u) {
            ag_records[i * AG_VIEWS] = ag_take(0u, m.meshes[lod], lod);
        }
    }
    // The camera may be assigned later, after HZB. Its budget cutoffs are
    // already final. A crowd member in a rejected bin has no body to cast
    // from, but keep off-camera and occluded casters and the live poses.
    if ((views & 14u) != 0u && cls == AG_PERSON && m.pad.w == 0x31484f45u &&
        // sf:NPC_HERO+
        !hero_claimed &&
        // sf:end
        (a.flags & AG_PLAYER) == 0u && ag_in_camera(s) &&
        ag_bin(d) >= atomicLoad(&ag_hist[3u * AG_BINS + cls * 4u + 3u])) {
        return;
    }
    // Sun shadow casters: a coarser tier per cascade (the role of the JS
    // caster policy: cascade 0 casts a car at LOD1 or coarser and a person at
    // the mid tier, cascade 1 cars at LOD2 and people at the far tier,
    // cascade 2 boxes and far tiers).
    for (var c = 0u; c < 3u; c = c + 1u) {
        // sf:NPC_HERO-
        if ((views & (2u << c)) == 0u || by_distance >= 4u || !ag_in_cascade(c, s)) {
        // sf:end
        // sf:NPC_HERO+
        if ((hero_claimed && c == 0u) || (views & (2u << c)) == 0u || by_distance >= 4u || !ag_in_cascade(c, s)) {
        // sf:end
            continue;
        }
        // creatures cast in the nearest cascade alone, at LOD 1 or coarser.
        if (cls == 2u && c > 0u) {
            continue;
        }
        // C0 also supplies the virtual sun pages.
        let live = (ag.misc.w >> 16u) == a.model + 1u && ((ag.misc.w >> 1u) & 32767u) == i;
        let floor_lod = ag_caster_floor(cls, c, (a.flags & AG_PLAYER) != 0u, live);
        let lod = min(max(by_distance, floor_lod), 3u);
        ag_records[i * AG_VIEWS + 1u + c] = ag_take(1u + c, m.meshes[lod], lod);
    }
}

fn ag_write_cmd(slot: u32, count: u32, instances: u32, first: u32, base_vertex: i32, first_instance: u32) {
    let b = slot * 5u;
    ag_cmds[b] = count;
    ag_cmds[b + 1u] = instances;
    ag_cmds[b + 2u] = first;
    ag_cmds[b + 3u] = bitcast<u32>(base_vertex);
    ag_cmds[b + 4u] = first_instance;
}

// One invocation per mesh (two per invocation, meshes <= 511): counts into workgroup memory, one
// invocation per view prefix-sums them there, then every mesh writes its commands.
@compute @workgroup_size(256)
fn offsets(@builtin(local_invocation_index) l0: u32) {
    let meshes = ag.counts.y;
    let cap = ag.counts.z;
    for (var k = l0; k < meshes; k = k + 256u) {
        for (var v = 0u; v < AG_VIEWS; v = v + 1u) {
            ag_wg_a[v * 512u + k] = atomicLoad(&ag_counts[v * meshes + k]);
        }
    }
    workgroupBarrier();
    // the serial prefix sum reads workgroup memory only (it loaded each
    // mesh record from storage, one at a time, which grew with the mesh count);
    // the triangle counts are added per mesh below.
    if (l0 < AG_VIEWS) {
        let v = l0;
        var run = 0u;
        for (var j = 0u; j < meshes; j = j + 1u) {
            let n = ag_wg_a[v * 512u + j];
            ag_wg_b[v * 512u + j] = run;
            run = run + n;
        }
        atomicStore(&ag_stats[v * 2u], run);
    }
    workgroupBarrier();
    for (var k = l0; k < meshes; k = k + 256u) {
        let mesh = ag_meshes[k];
        for (var v = 0u; v < AG_VIEWS; v = v + 1u) {
            let n = ag_wg_a[v * 512u + k];
            let off = ag_wg_b[v * 512u + k];
            // triangles drawn, for the views this dispatch serves (once each).
            if (n > 0u && (ag.misc.x & (1u << v)) != 0u) {
                var t = mesh.index_count;
                if (v == 0u) {
                    t = t + mesh.glass_count;
                }
                atomicAdd(&ag_stats[v * 2u + 1u], n * t / 3u);
            }
            atomicStore(&ag_counts[(AG_VIEWS + v) * meshes + k], off);
            let first_instance = v * cap + off;
            if (v == 0u) {
                ag_write_cmd(k, mesh.index_count, n, mesh.first_index, mesh.base_vertex, first_instance);
                ag_write_cmd(meshes + k, mesh.glass_count, select(0u, n, mesh.glass_count > 0u), mesh.glass_first, mesh.base_vertex, first_instance);
            } else {
                ag_write_cmd((1u + v) * meshes + k, mesh.index_count, n, mesh.first_index, mesh.base_vertex, first_instance);
            }
        }
    }
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= ag.counts.x) {
        return;
    }
    let meshes = ag.counts.y;
    for (var v = 0u; v < AG_VIEWS; v = v + 1u) {
        let r = ag_records[i * AG_VIEWS + v];
        if (r == AG_NONE || (ag.misc.x & (1u << v)) == 0u) { // this dispatch's views
            continue;
        }
        let mesh = r >> 23u; // 9 mesh bits
        let lod = (r >> 21u) & 3u;
        let slot = r & 0x1fffffu;
        let at = v * ag.counts.z + atomicLoad(&ag_counts[(AG_VIEWS + v) * meshes + mesh]) + slot;
        ag_visible[at] = i | (lod << 28u);
    }
}
