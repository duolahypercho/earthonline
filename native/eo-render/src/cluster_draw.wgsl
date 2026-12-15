// The ordinary city cull owns object LOD, HZB history and material class.
// A route is 0 for the ordinary draw, 1 for an inactive cluster parent,
// or 2 + the exact opaque list region for this dispatch.
struct Cluster {
    lo: vec3f, object_id: u32,
    hi: vec3f, error_m: f32,
    coarse_first: u32, coarse_count: u32, fine_first: u32, fine_count: u32,
    page: u32, pad0: u32, pad1: u32, pad2: u32,
}
struct Clip { planes: array<vec4f, 6>, eye: vec4f }
struct Projection {
    forward: vec3f, focal_px: f32,
    near_m: f32, tolerance_px: f32, pool_first: u32, page_indices: u32,
    sample_info: vec4u, // stride (0 disables diagnostics), first sample word, reserved
}
struct Object {
    lo: vec3f, index_count: u32,
    hi: vec3f, first_index: u32,
    base_vertex: i32, kind: u32, copy: u32, material: u32,
    lod: vec4u,
}
struct Draw {
    index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32,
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

// First 15 words hold per-list counts in the city draw order. Next come
// visible, fine, fallback, triangles and peak projected source error.
// The rest are positive f32 error bits, one priority per page.
@compute @workgroup_size(64)
fn select_clusters(@builtin(global_invocation_id) gid: vec3u) {
    let id = gid.x;
    if (id >= arrayLength(&clusters)) { return; }
    let c = clusters[id];
    if (c.coarse_count == 0u) { return; } // unused streaming bank
    let route = routes[c.object_id];
    if (route < 2u) { return; }
    if (id >= projection.sample_info.z) {
        // Full camera draw cost of this visible parent, before submesh culling.
        atomicAdd(&feedback[24], max(c.fine_count, c.coarse_count) / 3u);
    }
    for (var i = 0u; i < 6u; i++) {
        let p = clip.planes[i];
        let v = select(c.lo, c.hi, p.xyz >= vec3f(0.0));
        if (dot(p.xyz, v) + p.w < 0.0) { return; }
    }
    let obj = objects[c.object_id];
    let cull_flags = projection.sample_info.w;
    // Priority 7 (`--cluster-hzb`): conservative per-cluster normal-cone backface culling
    // for exterior building/landmark shells when the camera is outside the object AABB.
    if ((cull_flags & 1u) != 0u && (c.pad2 & 1u) != 0u) {
        let outside_obj = any(clip.eye.xyz < obj.lo - vec3f(0.5)) || any(clip.eye.xyz > obj.hi + vec3f(0.5));
        if (outside_obj) {
            let center = (c.lo + c.hi) * 0.5;
            let radius = bitcast<f32>(c.pad1);
            let to_c = center - clip.eye.xyz;
            let dist = length(to_c);
            if (dist > radius) {
                let ax = f32(i32(c.pad0 << 24u) >> 24) / 127.0;
                let ay = f32(i32((c.pad0 >> 8u) << 24u) >> 24) / 127.0;
                let az = f32(i32((c.pad0 >> 16u) << 24u) >> 24) / 127.0;
                let cutoff = f32(i32(c.pad0) >> 24) / 127.0;
                if (dot(to_c, vec3f(ax, ay, az)) >= cutoff * dist + radius) {
                    return;
                }
            }
        }
    }
    // Priority 7 (`--screen-cull`): reject sub-pixel distant clusters (< 1.25 px diameter).
    if ((cull_flags & 2u) != 0u) {
        let radius = bitcast<f32>(c.pad1);
        if (radius > 0.0) {
            let nearest_px = select(c.hi, c.lo, projection.forward >= vec3f(0.0));
            let depth_px = max(dot(nearest_px - clip.eye.xyz, projection.forward), projection.near_m);
            if (radius * 2.0 * projection.focal_px / depth_px < 1.25) {
                return;
            }
        }
    }
    var selection = 4u; // already full detail in the pinned range
    var projected = 0.0;
    var first = c.coarse_first;
    var count = c.coarse_count;
    if (c.page != 0xffffffffu && c.error_m > 0.0) {
        // Project against the nearest point along the optical axis, not
        // center distance. A large box touching the near plane stays sharp.
        let nearest = select(c.hi, c.lo, projection.forward >= vec3f(0.0));
        let depth = max(dot(nearest - clip.eye.xyz, projection.forward), projection.near_m);
        let error_px = c.error_m * projection.focal_px / depth;
        projected = error_px;
        selection = 1u;
        atomicMax(&feedback[19], bitcast<u32>(error_px));
        if (error_px > projection.tolerance_px) {
            // Keep resident demand visible to the eviction policy too.
            atomicMax(&feedback[25u + c.page], bitcast<u32>(error_px));
            let slot = resident[c.page];
            if (slot != 0xffffffffu) {
                first = projection.pool_first + slot * projection.page_indices + c.fine_first;
                count = c.fine_count;
                selection = 2u;
                atomicAdd(&feedback[16], 1u);
            } else {
                selection = 3u;
                atomicAdd(&feedback[17], 1u);
            }
        }
    }
    if (id >= projection.sample_info.z) {
        atomicAdd(&feedback[20], 1u);
        if (selection == 2u) { atomicAdd(&feedback[21], 1u); }
        atomicAdd(&feedback[22], count / 3u);
        atomicAdd(&feedback[23], max(c.fine_count, c.coarse_count) / 3u);
    }
    // Index by stable cluster id, independent of parallel append order.
    if (projection.sample_info.x != 0u && id % projection.sample_info.x == 0u) {
        let sample_at = projection.sample_info.y + 2u * (id / projection.sample_info.x);
        atomicStore(&feedback[sample_at], selection);
        atomicStore(&feedback[sample_at + 1u], bitcast<u32>(projected));
    }
    let region = route - 2u;
    let dst = region * arrayLength(&clusters) + atomicAdd(&feedback[region], 1u);
    commands[dst] = Draw(count, 1u, first, obj.base_vertex, c.object_id);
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
}
