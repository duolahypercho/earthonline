// The ordinary city cull owns object LOD, HZB history and material class.
// A route is 0 for the ordinary draw, 1 for an inactive cluster parent,
// or 2 + the opaque region (index only) or city command slot (paged vertices).
struct Cluster {
    lo: vec3f, object_id: u32,
    hi: vec3f, error_m: f32,
    coarse_first: u32, coarse_count: u32, fine_first: u32, fine_count: u32,
    page: u32, parent: u32, children: u32, source_or_cone: u32,
}
struct Clip { planes: array<vec4f, 6>, eye: vec4f }
struct Projection {
    forward: vec3f, focal_px: f32,
    near_m: f32, tolerance_px: f32, pool_first: u32, page_and_cull: u32,
    sample_info: vec4u, // stride (0 disables diagnostics), first sample word, static clusters, output base
}
struct Object {
    lo: vec3f, index_count: u32,
    hi: vec3f, first_index: u32,
    base_vertex: i32, kind: u32, copy: u32, material: u32,
    lod: vec4u,
}
struct Draw {
    index_count: atomic<u32>, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32,
}
@group(0) @binding(0) var<uniform> clip: Clip;
@group(0) @binding(1) var<uniform> projection: Projection;
@group(0) @binding(2) var<storage, read> clusters: array<Cluster>;
@group(0) @binding(3) var<storage, read> objects: array<Object>;
@group(0) @binding(4) var<storage, read> routes: array<u32>;
@group(0) @binding(5) var<storage, read> resident: array<u32>;
@group(0) @binding(6) var<storage, read_write> commands: array<Draw>;
@group(0) @binding(7) var<storage, read_write> feedback: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> city_counts: array<atomic<u32>>;

// Both sides of each cut use this exact predicate and the same immutable
// page table. At a missing page only the parent emits a command.
struct LodDecision { pixels: f32, refine: bool }
fn earth_lod(c: Cluster) -> LodDecision {
    let nearest = select(c.hi, c.lo, projection.forward >= vec3f(0.0));
    let depth = max(dot(nearest - clip.eye.xyz, projection.forward), projection.near_m);
    let pixels = c.error_m * projection.focal_px / depth;
    return LodDecision(pixels, pixels > projection.tolerance_px);
}

// Split groups store preceding siblings on page-1. Resolve against the
// published table at selection time so a reinstallation in another slot
// cannot leave stale child addresses. Both sides must see the whole group.
const PREVIOUS_PAGE = 0x40000000u;
fn group_slot(group: Cluster, child_first: u32) -> u32 {
    let slot = resident[group.page];
    if (PACKED_PAGES && group.children != 0u && (group.fine_first & PREVIOUS_PAGE) != 0u) {
        if (slot == 0xffffffffu || group.page == 0u) { return 0xffffffffu; }
        let previous = resident[group.page - 1u];
        // Aliased slots cannot contain two independent payloads. Keep
        // every sibling on the parent until both mappings are usable.
        if (previous == slot || previous == 0xffffffffu) { return 0xffffffffu; }
        if ((child_first & PREVIOUS_PAGE) != 0u) { return previous; }
    }
    return slot;
}

// Diagnostics reuse the stable sample slot. Empty banks and internal
// BVH nodes have no drawable identity and never produce rejection rows.
const REJECT_ROUTE = 6u;
const REJECT_FRUSTUM = 7u;
const REJECT_CONE = 8u;
const REJECT_SIZE = 9u;
const REJECT_PAGE = 10u;
const REJECT_LOD = 11u;
fn reject_candidate(id: u32, reason: u32) {
    let stride = projection.sample_info.x;
    if (stride != 0u && id % stride == 0u) {
        let row = projection.sample_info.y + 2u * (id / stride);
        atomicStore(&feedback[row], reason);
    }
}

// Only selection and root seeding read object routes. A queued node
// already passed that check. Keep routes out of walk_frontier's layout.
fn reject_inactive(id: u32) {
    let stride = projection.sample_info.x;
    if (stride == 0u || id % stride != 0u) { return; }
    let row = projection.sample_info.y + 2u * (id / stride);
    // A late route reset must not erase an early visibility decision.
    let prior = atomicLoad(&feedback[row]);
    if (prior != 0u && prior != REJECT_ROUTE) { return; }
    var cause = 0u;
    if (!UNCULLED && (projection.page_and_cull & (1u << 20u)) != 0u) {
        let owner = clusters[id].object_id;
        let word = routes[arrayLength(&routes) - 1u - owner / 8u];
        cause = (word >> ((owner % 8u) * 4u)) & 15u;
    }
    atomicStore(&feedback[row + 1u], cause);
    atomicStore(&feedback[row], REJECT_ROUTE);
}

fn outside_clip(c: Cluster) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = clip.planes[i];
        let v = select(c.lo, c.hi, p.xyz >= vec3f(0.0));
        if (dot(p.xyz, v) + p.w < 0.0) { return true; }
    }
    return false;
}

// The first 15 words hold per-list counts, then 5 selection, 5 kit and
// 3 hierarchy counters. Demand starts at word 28, one priority per page.
fn select_one(id: u32, share_source: bool) -> vec4u {
    return select_range(id, share_source, 0u);
}

fn select_range(id: u32, share_source: bool, generated: u32) -> vec4u {
    if (id >= arrayLength(&clusters)) { return vec4u(0u); }
    let c = clusters[id];
    if (c.coarse_count == 0u) { return vec4u(0u); } // unused streaming bank
    let route = routes[c.object_id];
    if (route < 2u) { reject_inactive(id); return vec4u(0u); }
    let source_count = select(max(c.fine_count, c.coarse_count), c.source_or_cone, c.children != 0u);
    if (id >= projection.sample_info.z && c.parent == 0u && (objects[c.object_id].kind & 255u) == 5u) {
        // Full camera draw cost of this visible parent, before submesh culling.
        atomicAdd(&feedback[24], source_count / 3u);
    }
    if (!UNCULLED && outside_clip(c)) { reject_candidate(id, REJECT_FRUSTUM); return vec4u(0u); }
    let obj = objects[c.object_id];
    let cull_flags = select(projection.page_and_cull >> 16u, 0u, UNCULLED);
    let page_indices = projection.page_and_cull & 0xffffu;
    let cone = c.source_or_cone;
    let has_cone = (cull_flags & 1u) != 0u && c.children == 0u && cone != 0u;
    let screen_cull = (cull_flags & 2u) != 0u;
    if (has_cone || screen_cull) {
        let radius = 0.5 * length(c.hi - c.lo);
        if (has_cone) {
            let outside = any(clip.eye.xyz < obj.lo - vec3f(0.5)) || any(clip.eye.xyz > obj.hi + vec3f(0.5));
            if (outside) {
                let to_c = (c.lo + c.hi) * 0.5 - clip.eye.xyz;
                let dist = length(to_c);
                let axis_cutoff = unpack4x8snorm(cone);
                if (dist > radius && dot(to_c, axis_cutoff.xyz) >= axis_cutoff.w * dist + radius) {
                    reject_candidate(id, REJECT_CONE);
                    return vec4u(0u);
                }
            }
        }
        if (screen_cull && radius > 0.0) {
            let nearest = select(c.hi, c.lo, projection.forward >= vec3f(0.0));
            let depth = max(dot(nearest - clip.eye.xyz, projection.forward), projection.near_m);
            if (radius * 2.0 * projection.focal_px / depth < 1.25) { reject_candidate(id, REJECT_SIZE); return vec4u(0u); }
        }
    }
    var first = c.coarse_first;
    var parent = c.parent;
    // A queued candidate already passed its complete cut in the node pass.
    if (QUEUED && id < projection.sample_info.z && parent != 0u) {
        let slot = group_slot(clusters[parent - 1u], first);
        if (slot == 0xffffffffu) { reject_candidate(id, REJECT_PAGE); return vec4u(0u); }
        first = (first & ~PREVIOUS_PAGE) + projection.pool_first + slot * page_indices;
        parent = 0u;
    }
    // Kit and direct selection still test their own ancestors.
    for (var level = 0u; level < 2u && parent != 0u; level++) {
        let group = clusters[parent - 1u];
        let slot = group_slot(group, first);
        if (slot == 0xffffffffu) { reject_candidate(id, REJECT_PAGE); return vec4u(0u); }
        if (!evaluate_lod(parent - 1u, group).refine) { reject_candidate(id, REJECT_LOD); return vec4u(0u); }
        if (level == 0u) { first = (first & ~PREVIOUS_PAGE) + projection.pool_first + slot * page_indices; }
        parent = group.parent;
    }
    var selection = 4u; // exact at this level
    var projected = 0.0;
    var count = select(c.coarse_count, generated, generated != 0u);
    if (c.page != 0xffffffffu && c.error_m > 0.0) {
        let lod = evaluate_lod(id, c);
        let error_px = lod.pixels;
        projected = error_px;
        selection = 1u;
        atomicMax(&feedback[19], bitcast<u32>(error_px));
        if (lod.refine) {
            // Keep resident demand visible to the eviction policy too.
            if (PACKED_PAGES) {
                request_page(c.page, error_px / projection.tolerance_px);
            } else {
                atomicMax(&feedback[28u + c.page], bitcast<u32>(error_px));
            }
            let slot = group_slot(c, 0u);
            if (PACKED_PAGES && c.children != 0u && (c.fine_first & PREVIOUS_PAGE) != 0u) {
                let at = projection.sample_info.y - 6u + u32(slot == 0xffffffffu);
                atomicAdd(&feedback[at], 1u);
            }
            if (slot != 0xffffffffu && c.children != 0u) {
                selection = 5u;
            } else if (slot != 0xffffffffu) {
                first = projection.pool_first + slot * page_indices + c.fine_first;
                count = c.fine_count;
                selection = 2u;
                atomicAdd(&feedback[16], 1u);
            } else {
                selection = 3u;
                atomicAdd(&feedback[17], 1u);
            }
        }
    }
    // Index by stable cluster id, independent of parallel append order.
    if (projection.sample_info.x != 0u && id % projection.sample_info.x == 0u) {
        let sample_at = projection.sample_info.y + 2u * (id / projection.sample_info.x);
        atomicStore(&feedback[sample_at], selection);
        atomicStore(&feedback[sample_at + 1u], bitcast<u32>(projected));
    }
    if (selection == 5u) {
        atomicAdd(&feedback[26], 1u);
        return vec4u(0u);
    }
    if (c.children != 0u) { atomicAdd(&feedback[25], 1u); }
    atomicAdd(&feedback[27], source_count / 3u);
    if (id >= projection.sample_info.z && (obj.kind & 255u) == 5u) {
        atomicAdd(&feedback[20], 1u);
        if (selection == 2u) { atomicAdd(&feedback[21], 1u); }
        atomicAdd(&feedback[22], count / 3u);
        atomicAdd(&feedback[23], source_count / 3u);
    }
    let triangles = count / 3u;
    atomicAdd(&feedback[15], 1u);
    atomicAdd(&feedback[18], triangles);
    // count_drawn in the parent cull already accounted for the object.
    atomicAdd(&city_counts[2], triangles);
    let kind = obj.kind & 255u;
    if (kind == 4u) { atomicAdd(&city_counts[4], triangles); }
    if (kind == 5u) { atomicAdd(&city_counts[7], triangles); }
    if (kind == 6u || kind == 7u) { atomicAdd(&city_counts[9], triangles); }
    if (kind == 11u || kind == 12u) { atomicAdd(&city_counts[15], triangles); }
    if (share_source) {
        // Only ranges actually appended to the static camera list count.
        // A child can use a resident page even at its coarse level. A
        // refining group emits no range itself. Misses overlap the cut.
        if (PACKED_PAGES && projection.sample_info.x != 0u && id < projection.sample_info.z) {
            let at = projection.sample_info.y - 13u;
            let origin = select(select(0u, 1u, c.parent != 0u), 2u, selection == 2u);
            atomicAdd(&feedback[at + origin], triangles);
            if (selection == 3u) { atomicAdd(&feedback[at + 3u], triangles); }
            if (origin != 0u && (first & 0x80000000u) != 0u) {
                atomicAdd(&feedback[at + 4u], triangles);
            }
        }
        // Exact triangles are represented by one offset into the original
        // object. Simplifications have their own local index triples.
        if (PACKED_PAGES && (first & 0x80000000u) != 0u) {
            atomicAdd(&feedback[projection.sample_info.y - 2u], 1u);
            return vec4u(count, first & 0x7fffffffu, route - 2u, 0xfffffffeu);
        }
        let source = select(0xffffffffu, obj.first_index, selection == 2u || selection == 4u);
        return vec4u(count, first, route - 2u, source);
    }
    return vec4u(count, first, route - 2u, c.object_id);
}

@compute @workgroup_size(64)
fn select_clusters(@builtin(global_invocation_id) gid: vec3u) {
    let selected = select_one(gid.x, false);
    if (selected.x == 0u) { return; }
    let region = selected.z;
    let dst = region * arrayLength(&clusters) + atomicAdd(&feedback[region], 1u);
    atomicStore(&commands[dst].index_count, selected.x);
    commands[dst].instance_count = 1u;
    commands[dst].first_index = selected.y;
    commands[dst].base_vertex = objects[selected.w].base_vertex;
    commands[dst].first_instance = selected.w;
}

@group(0) @binding(9) var<storage, read> packets: array<u32>;
@group(0) @binding(10) var<storage, read_write> output_indices: array<u32>;
var<workgroup> copy_range: vec3u;
var<workgroup> shared_range: vec4u;

// One workgroup owns at most 32 four-child patches. Only assemble_shared
// consumes these records. The source prefix remains the shadow/ray surface.
var<workgroup> patch_plan: array<vec2u, 32>;
var<workgroup> patch_count: u32;

fn plan_surface(id: u32) -> u32 {
    if ((projection.page_and_cull & 0x80000u) == 0u || id >= projection.sample_info.z) { return 0u; }
    var c = clusters[id];
    if (c.page != 0xffffffffu || c.fine_first != 0xffffffffu || c.children != 0u) { return 0u; }
    // Both sides of every shared edge use the same object projection and
    // threshold, even for adjacent patches in separate workgroups.
    let o = objects[c.object_id];
    c.lo = o.lo;
    c.hi = o.hi;
    c.error_m = 1.0;
    let pixels = evaluate_lod(id, c).pixels;
    patch_count = c.coarse_count / 12u;
    var count = 0u;
    for (var j = 0u; j < patch_count; j++) {
        let base = c.coarse_first + j * 4u;
        let errors = bitcast<vec3f>(vec3u(packets[base + 1u], packets[base + 2u], packets[base + 3u]));
        let split = errors * pixels >= vec3f(projection.tolerance_px);
        let bits = u32(split.x || errors.x < 0.0)
                 | (u32(split.y || errors.y < 0.0) << 1u)
                 | (u32(split.z || errors.z < 0.0) << 2u);
        patch_plan[j] = vec2u(bits, count);
        count += 3u * (1u + countOneBits(bits));
    }
    return count;
}

// Corners A,B,C and shared midpoints AB,BC,CA. The seven transition
// patterns and the full cut have identical oriented boundary segments.
fn surface_face(bits: u32, i: u32) -> vec3u {
    switch bits {
        case 0u: { return vec3u(0,1,2); }
        case 1u: { return array<vec3u,2>(vec3u(0,3,2), vec3u(3,1,2))[i]; }
        case 2u: { return array<vec3u,2>(vec3u(1,4,0), vec3u(4,2,0))[i]; }
        case 4u: { return array<vec3u,2>(vec3u(2,5,1), vec3u(5,0,1))[i]; }
        case 3u: { return array<vec3u,3>(vec3u(3,1,4), vec3u(0,3,2), vec3u(3,4,2))[i]; }
        case 6u: { return array<vec3u,3>(vec3u(4,2,5), vec3u(1,4,0), vec3u(4,5,0))[i]; }
        case 5u: { return array<vec3u,3>(vec3u(5,0,3), vec3u(2,5,1), vec3u(5,3,1))[i]; }
        default: { return array<vec3u,4>(vec3u(0,3,5), vec3u(3,1,4), vec3u(5,4,2), vec3u(3,4,5))[i]; }
    }
}

fn emit_surface(lane: u32, range: vec4u) {
    let src = range.w + packets[range.y + 4u * lane];
    let plan = patch_plan[lane];
    let ids = array<u32,6>(source_index(src), source_index(src + 4u), source_index(src + 8u),
                           source_index(src + 1u), source_index(src + 5u), source_index(src + 2u));
    for (var i = 0u; i <= countOneBits(plan.x); i++) {
        let face = surface_face(plan.x, i);
        let dst = range.z + plan.y + 3u * i;
        output_indices[dst] = ids[face.x];
        output_indices[dst + 1u] = ids[face.y];
        output_indices[dst + 2u] = ids[face.z];
    }
}

// The prefix is the same index stream consumed by shadows and reflection
// rays. The only writes go to disjoint, application-reserved camera ranges.
@compute @workgroup_size(32)
fn assemble_shared(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        let id = cluster_for_group(group.x);
        let generated = plan_surface(id);
        let selected = select_range(id, true, generated);
        if (selected.x != 0u) {
            if (generated != 0u) {
                atomicAdd(&feedback[projection.sample_info.y - 8u], patch_count);
                atomicAdd(&feedback[projection.sample_info.y - 7u], generated / 3u);
            }
            let offset = atomicAdd(&commands[selected.z].index_count, selected.x);
            if (offset == 0u) {
                commands[selected.z].base_vertex = objects[clusters[id].object_id].base_vertex;
            }
            let dest = commands[selected.z].first_index + offset;
            if (admit_slot(id, dest, selected.x)) {
                record_visibility(id, dest, selected.x);
                shared_range = vec4u(selected.xy, dest, selected.w);
            }
        }
    }
    workgroupBarrier();
    let range = shared_range;
    if (patch_count != 0u) {
        if (range.x != 0u && lane < patch_count) { emit_surface(lane, range); }
    } else if (PACKED_PAGES && range.w == 0xfffffffeu) {
        for (var tri = lane; tri < range.x / 3u; tri += 32u) {
            let xyz = nanite_triangle(range.y, tri, range.x);
            let dst = range.z + 3u * tri;
            output_indices[dst] = xyz.x;
            output_indices[dst + 1u] = xyz.y;
            output_indices[dst + 2u] = xyz.z;
        }
    } else if (range.w == 0xffffffffu) {
        for (var i = lane; i < range.x; i += 32u) {
            output_indices[range.z + i] = packets[range.y + i];
        }
    } else {
        for (var tri = lane; tri < range.x / 3u; tri += 32u) {
            let src = range.w + packets[range.y + tri];
            let dst = range.z + 3u * tri;
            output_indices[dst] = source_index(src);
            output_indices[dst + 1u] = source_index(src + 1u);
            output_indices[dst + 2u] = source_index(src + 2u);
        }
    }
}

// Reuse the parent's indirect draw. Distinct objects have disjoint ranges
// sized to their original triangle counts. No selected cut can exceed that.
@compute @workgroup_size(32)
fn assemble(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        let selected = select_one(group.x, false);
        if (selected.x != 0u) {
            let offset = atomicAdd(&commands[selected.z].index_count, selected.x);
            let dest = commands[selected.z].first_index - projection.sample_info.w + offset;
            copy_range = vec3u(selected.xy, dest);
        }
    }
    workgroupBarrier();
    for (var i = lane; i < copy_range.x; i += 32u) {
        output_indices[copy_range.z + i] = packets[copy_range.y + i];
    }
}
