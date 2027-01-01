// The active city cull is never redirected. These are private commands
// indexed by scene object, with a copy of only the two registration rows.
@group(0) @binding(13) var<storage, read_write> receipt: array<atomic<u32>>;

@compute @workgroup_size(64)
fn reference_owners(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= params.object_count) { return; }
    if (i >= arrayLength(&objects) || i >= arrayLength(&draws) / 5u ||
        params.object_count != arrayLength(&cluster_route) / 2u) {
        atomicAdd(&receipt[6], 1u);
        return;
    }
    if (atomicLoad(&cluster_route[i]) == 0u) { return; }
    atomicAdd(&receipt[2], 1u);
    // No dependency on which list, if any, owned this object this frame.
    atomicStore(&cluster_route[i], 1u);
    let o = objects[i];
    let ls = lod_select(i, o);
    if (ls.x == 0u || !virtual_draw(i, o, i, ls.y, ls.z)) { return; }
    let at = 5u * i + 2u;
    let first = draws[at];
    if (first < OUTPUT_BASE || first - OUTPUT_BASE > OUTPUT_WORDS ||
        ls.z > OUTPUT_WORDS - (first - OUTPUT_BASE) ||
        o.first_index > OUTPUT_BASE || o.index_count > OUTPUT_BASE - o.first_index) {
        atomicStore(&cluster_route[i], 1u);
        atomicAdd(&receipt[6], 1u);
        return;
    }
    // Same reserved extent, but the private index buffer has no prefix.
    draws[at] = first - OUTPUT_BASE;
    atomicAdd(&receipt[3], 1u);
}

// SELECT
const UNCULLED: bool = true;
@group(0) @binding(11) var<storage, read> source_prefix: array<u32>;
@group(0) @binding(12) var<storage, read> slot_records: array<vec4u>;

fn cluster_for_group(id: u32) -> u32 {
    if (id >= arrayLength(&clusters)) { return 0xffffffffu; }
    let owner = clusters[id].object_id;
    if (clusters[id].coarse_count != 0u && (owner >= arrayLength(&objects) ||
        owner >= arrayLength(&commands) || owner >= arrayLength(&routes) / 2u ||
        (routes[owner] >= 2u && routes[owner] - 2u != owner))) {
        atomicAdd(&city_counts[16], 1u);
        return 0xffffffffu;
    }
    return id;
}

fn source_index(at: u32) -> u32 {
    if (at >= projection.sample_info.w || at >= arrayLength(&source_prefix)) {
        atomicAdd(&city_counts[16], 1u);
        return 0u;
    }
    return source_prefix[at];
}

fn admit_slot(id: u32, dest: u32, count: u32) -> bool {
    let n = arrayLength(&clusters);
    let first = visibility_args[id];
    if (first == 0xffffffffu) {
        // Non-visibility materials stay with their normal city draws.
        atomicAdd(&city_counts[17], 1u);
        return false;
    }
    let owner = clusters[id].object_id;
    let limit = arrayLength(&output_indices);
    if (owner >= arrayLength(&objects) || owner >= arrayLength(&commands) ||
        count == 0u || count % 3u != 0u || dest > limit || count > limit - dest) {
        atomicAdd(&city_counts[16], 1u);
        return false;
    }
    let begin = commands[owner].first_index;
    let extent = objects[owner].index_count;
    if (dest < begin || dest - begin > extent || count > extent - (dest - begin)) {
        atomicAdd(&city_counts[16], 1u);
        return false;
    }
    for (var i = 0u; i < count; i += 384u) {
        let slot = first + i / 384u;
        if (slot < first || slot >= arrayLength(&slot_records) ||
            slot >= (arrayLength(&visibility_args) - n) / 5u ||
            slot_records[slot].x != owner || slot_records[slot].z != id ||
            (slot_records[slot].w & 0x7fffffffu) != i / 3u) {
            atomicAdd(&city_counts[16], 1u);
            return false;
        }
    }
    atomicAdd(&city_counts[18], 1u);
    return true;
}

// MEASURE
@group(0) @binding(0) var<storage, read> actual: array<vec2u>;
@group(0) @binding(1) var<storage, read> reference: array<vec2u>;
@group(0) @binding(2) var<storage, read> records: array<vec4u>;
@group(0) @binding(3) var<storage, read> submitted: array<u32>;
@group(0) @binding(4) var<storage, read> requested: array<u32>;
@group(0) @binding(5) var<storage, read_write> owners: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> result: array<atomic<u32>>;
@group(0) @binding(7) var city: texture_depth_2d;
@group(0) @binding(8) var<storage, read> checks: array<u32>;

const NONE: u32 = 0xffffffffu;

fn pixel_owner(pixel: vec2u, replay: bool) -> u32 {
    if (pixel.x == 0u) { return NONE; }
    let hit = nanite_unpack_visibility(pixel);
    if (hit.x >= arrayLength(&records) || hit.z > bitcast<u32>(1.0)) {
        atomicAdd(&result[6], 1u);
        return NONE;
    }
    let owner = records[hit.x].x;
    let i = DRAW_START + 5u * hit.x;
    if (i + 4u >= arrayLength(&submitted) || i + 4u >= arrayLength(&requested)) {
        atomicAdd(&result[6], 1u);
        return NONE;
    }
    let cmd = select(vec3u(submitted[i], submitted[i+1u], submitted[i+4u]),
                     vec3u(requested[i], requested[i+1u], requested[i+4u]), replay);
    if (owner >= arrayLength(&owners) || cmd.y != 1u || cmd.z != hit.x ||
        cmd.x > 384u || cmd.x % 3u != 0u || hit.y >= cmd.x / 3u) {
        atomicAdd(&result[6], 1u);
        return NONE;
    }
    return owner;
}

@compute @workgroup_size(8, 8)
fn reference_pixels(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(city);
    if (any(id.xy >= size)) { return; }
    let at = id.y * size.x + id.x;
    if (at == 0u) {
        atomicStore(&result[0], size.x);
        atomicStore(&result[1], size.y);
        atomicStore(&result[4], checks[18]);
        atomicStore(&result[5], checks[17]);
        atomicAdd(&result[6], checks[16]);
    }
    let a = actual[at];
    let b = reference[at];
    if (a.x == 0u && b.x == 0u) { return; }
    let live = pixel_owner(a, false);
    let full = pixel_owner(b, true);
    // Invalid slots are a failed comparison, never ordinary occlusion.
    if ((a.x != 0u && live == NONE) || (b.x != 0u && full == NONE)) { return; }
    let z = bitcast<u32>(textureLoad(city, vec2i(id.xy), 0));
    // Higher reversed Z is closer. A depth tie permits ordinary coverage.
    if (live != NONE) {
        atomicAdd(&result[7], 1u);
        atomicOr(&owners[live], select(1u, 5u, a.y >= z));
        if (a.y < z) { atomicAdd(&result[10], 1u); }
        if (a.y > z) { atomicAdd(&result[12], 1u); }
    }
    if (full != NONE) {
        atomicAdd(&result[8], 1u);
        atomicOr(&owners[full], select(2u, 10u, b.y >= z));
        if (b.y < z) { atomicAdd(&result[11], 1u); }
        if (b.y > z) { atomicAdd(&result[13], 1u); }
    }
    if (live == full && a.y == b.y && live != NONE) {
        atomicAdd(&result[9], 1u);
        if (a.y == z) { atomicAdd(&result[14], 1u); }
        return;
    }
    atomicAdd(&result[18], 1u);
    if ((live == NONE || a.y < z) && (full == NONE || b.y < z)) {
        atomicAdd(&result[15], 1u);
        return;
    }
    if (live == NONE || full == NONE || a.y != b.y) {
        atomicAdd(&result[16], 1u);
    } else {
        atomicAdd(&result[17], 1u);
    }
    if (atomicAdd(&result[38], 1u) == 0u) {
        atomicStore(&result[25], at + 1u);
        atomicStore(&result[26], live);
        atomicStore(&result[27], full);
        atomicStore(&result[28], a.y);
        atomicStore(&result[29], b.y);
        atomicStore(&result[30], z);
    }
    if (full != NONE && b.y >= z && (live == NONE || b.y > a.y)) {
        atomicAdd(&result[select(31u, 32u, b.y == z)], 1u);
    }
    if (live != NONE && a.y >= z && (full == NONE || a.y > b.y)) {
        atomicAdd(&result[33], 1u);
    }
}

@compute @workgroup_size(64)
fn reference_sets(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&owners)) { return; }
    let bits = atomicLoad(&owners[i]);
    if ((bits & 1u) != 0u) { atomicAdd(&result[34], 1u); }
    if ((bits & 2u) != 0u) { atomicAdd(&result[35], 1u); }
    if ((bits & 3u) == 1u) { atomicAdd(&result[36], 1u); }
    if ((bits & 3u) == 2u) { atomicAdd(&result[37], 1u); }
    if ((bits & 4u) != 0u) { atomicAdd(&result[19], 1u); }
    if ((bits & 8u) != 0u) { atomicAdd(&result[20], 1u); }
    if ((bits & 12u) == 4u) {
        atomicAdd(&result[21], 1u);
        atomicMax(&result[23], i + 1u);
    }
    if ((bits & 12u) == 8u) {
        atomicAdd(&result[22], 1u);
        atomicMax(&result[24], i + 1u);
    }
}
