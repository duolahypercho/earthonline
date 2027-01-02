// Explicit proof only. Reference visibility uses the unshortened commands.
// Neither a zero reversed depth nor a paint invocation proves coverage.
@group(0) @binding(0) var<storage, read> actual: array<vec2u>;
@group(0) @binding(1) var<storage, read> reference: array<vec2u>;
@group(0) @binding(2) var<storage, read> original: array<u32>;
@group(0) @binding(3) var<storage, read> retained: array<u32>;
@group(0) @binding(4) var<storage, read> records: array<vec4u>;
@group(0) @binding(5) var<storage, read> material_words: array<u32>;
@group(0) @binding(6) var<storage, read> stamps: array<u32>;
@group(0) @binding(7) var<storage, read> masks: array<u32>;
@group(0) @binding(8) var<storage, read_write> result: array<atomic<u32>>;
@group(0) @binding(9) var ids: texture_2d<u32>;
@group(0) @binding(10) var city: texture_depth_2d;

fn eligible(hit: vec3u) -> bool {
    if (hit.x >= arrayLength(&records) || hit.x >= arrayLength(&retained) / 5u ||
        hit.x >= (arrayLength(&original) - DRAW_START) / 5u) { return false; }
    let h = 5u * hit.x;
    let i = DRAW_START + h;
    let count = original[i];
    return count <= 384u && count % 3u == 0u && 3u * hit.y < count &&
        retained[h] <= count && retained[h] % 3u == 0u &&
        original[i + 1u] == 1u && retained[h + 1u] == 1u &&
        original[i + 2u] == retained[h + 2u] && original[i + 3u] == retained[h + 3u] &&
        original[i + 4u] == hit.x && retained[h + 4u] == hit.x;
}

// The raw bin ID names (object + 1, compacted triangle). Only a routed
// object has a first word and a translation to a visibility key.
struct BinMapping {
    face: vec2u,
    first: u32,
    key: u32,
    bounds: vec2u,
}

// Keep the first failing invocation separate from the hardware replay
// witness. The existing invalid count elects one writer even across tiles.
fn invalid_bin(id: vec3u, bin: BinMapping, reason: u32) {
    if (atomicAdd(&result[73], 1u) != 0u) { return; }
    let at = id.y * textureDimensions(ids).x + id.x;
    let live = actual[at];
    let full = reference[at];
    let coord = vec2i(id.xy);
    let exported = textureLoad(ids, coord, 0).xy;
    atomicStore(&result[108], reason);
    atomicStore(&result[109], at);
    atomicStore(&result[110], bin.face.x);
    atomicStore(&result[111], bin.face.y);
    atomicStore(&result[112], bin.first);
    atomicStore(&result[113], bin.bounds.x);
    atomicStore(&result[114], bin.bounds.y);
    atomicStore(&result[115], bin.key);
    atomicStore(&result[116], live.x);
    atomicStore(&result[117], live.y);
    atomicStore(&result[118], full.x);
    atomicStore(&result[119], full.y);
    atomicStore(&result[120], bitcast<u32>(textureLoad(city, coord, 0)));
    atomicStore(&result[121], exported.x);
    atomicStore(&result[122], exported.y);
    if (16u + at < arrayLength(&stamps)) { atomicStore(&result[123], stamps[16u + at]); }
    let slot = nanite_unpack_visibility(vec2u(bin.key, 0u)).x;
    var record = vec4u(0xffffffffu);
    if (slot < arrayLength(&records)) { record = records[slot]; }
    for (var i = 0u; i < 4u; i++) { atomicStore(&result[124u + i], record[i]); }
}

@compute @workgroup_size(8, 8)
fn compare(@builtin(global_invocation_id) id: vec3u) {
    compare_pixel(id, false, BinMapping());
}

fn compare_pixel(id: vec3u, binned: bool, bin: BinMapping) {
    let extent = textureDimensions(ids);
    if (any(id.xy >= extent)) { return; }
    let at = id.y * extent.x + id.x;
    let base = 16u + extent.x * extent.y;
    let extended = arrayLength(&stamps) == base + 16u;
    let maps = extended && (stamps[2] & 3u) == 3u && arrayLength(&records) < (1u << 17u);
    let factors = maps || (extended && stamps[2] == 1u && arrayLength(&records) < (1u << 19u));
    if (at == 0u) {
        atomicStore(&result[0], extent.x);
        atomicStore(&result[1], extent.y);
        atomicStore(&result[2], masks[arrayLength(&masks) - 1u]);
        if (extended) {
            if (binned) { atomicStore(&result[72], 1u); }
            if (factors) { atomicStore(&result[96], 1u); }
            if (maps) {
                atomicStore(&result[128], 1u);
                atomicStore(&result[129], stamps[2] >> 2u);
            }
            // No extra dispatch or readback. The first eight words of
            // each group describe all calls across the camera lists.
            atomicStore(&result[64], 1u);
            for (var i = 0u; i < 8u; i++) {
                atomicStore(&result[32u + i], stamps[base + i]);
                atomicStore(&result[48u + i], stamps[base + 8u + i]);
            }
        }
    }
    let a = actual[at];
    let b = reference[at];
    let have = a.x != 0u;
    let want = b.x != 0u;
    if (extended && bin.face.x != 0u && !have) { invalid_bin(id, bin, 2u); }
    if (!have && !want) { return; }

    let live = nanite_unpack_visibility(a);
    let full = nanite_unpack_visibility(b);
    let coord = vec2i(id.xy);
    let exported = textureLoad(ids, coord, 0).xy;
    let z = bitcast<u32>(textureLoad(city, coord, 0));
    var expected = vec2u(0xffffffffu);
    let valid = (!have || eligible(live)) && (!want || eligible(full));
    if (want && valid) {
        let n = original[DRAW_START + 5u * full.x] / 3u;
        expected = vec2u(records[full.x].x, draw_material(full.x, full.y, n));
    }
    let bad = !valid || (want && expected.y == 0xffffffffu) ||
        (have && any(exported == vec2u(0xffffffffu)));
    if (have) { atomicAdd(&result[3], 1u); }
    if (want) { atomicAdd(&result[4], 1u); }
    if (!have) { atomicAdd(&result[5], 1u); }
    if (!want) { atomicAdd(&result[6], 1u); }
    if (bad) { atomicAdd(&result[7], 1u); }
    if (have && want && !bad) {
        if (a.x != b.x) { atomicAdd(&result[8], 1u); }
        if (a.y != b.y) { atomicAdd(&result[9], 1u); }
        if (exported.x != expected.x) { atomicAdd(&result[10], 1u); }
        if (exported.y != expected.y) { atomicAdd(&result[11], 1u); }
    }
    if (bad || any(a != b) || any(exported != expected)) {
        if (atomicAdd(&result[12], 1u) == 0u) {
            atomicStore(&result[24], at);
            atomicStore(&result[25], a.x);
            atomicStore(&result[26], b.x);
            atomicStore(&result[27], a.y);
            atomicStore(&result[28], b.y);
            atomicStore(&result[29], exported.y);
            atomicStore(&result[30], expected.y);
            atomicStore(&result[31], z);
        }
        return;
    }

    // These bins describe exact hardware matches only. Matching depth is
    // necessary for a surface to survive but equal-depth draws can tie.
    let tiny = retained[5u * live.x] <= 3u * live.y;
    let relation = select(select(2u, 1u, z > a.y), 0u, z == a.y);
    atomicAdd(&result[select(16u, 13u, tiny) + relation], 1u);
    let stamp = stamps[16u + at];
    let model_tag = factors && (stamp & 0x40000000u) != 0u;
    let key_mask = select(select(0x1fffff7fu, 0x07ffff7fu, model_tag), 0x01ffff7fu, model_tag && maps);
    let map_result = select(0u, (stamp >> 25u) & 3u, model_tag && maps);
    let consumed = model_tag && (stamp & 0x10000000u) != 0u;
    let mismatch = model_tag && (stamp & 0x08000000u) != 0u;
    if (mismatch) { atomicAdd(&result[103], 1u); }
    if (map_result != 0u && (consumed || mismatch || (stamp & 0x80000080u) != 0x80000080u ||
        (stamp & key_mask) != a.x || (records[live.x].w & 0x80000000u) != 0u ||
        ((stamp & 0x20000000u) != 0u) != tiny || (map_result == 1u && tiny))) {
        atomicAdd(&result[139], 1u);
        return;
    }
    if (consumed && ((stamp & 0x80000080u) != 0x80000080u ||
        (stamp & key_mask) != a.x || (records[live.x].w & 0x80000000u) != 0u ||
        ((stamp & 0x20000000u) != 0u) != tiny)) {
        atomicAdd(&result[104], 1u);
        return;
    }
    if (binned && extended) {
        // Cutouts have no opaque bin ID. Their depth can replace the
        // selected face later, just as a moving receiver's depth can.
        let mask = (records[live.x].w & 0x80000000u) != 0u;
        if (mask) { atomicAdd(&result[94], 1u); }
        let same_object = bin.face.x == expected.x + 1u;
        let same_key = bin.key == a.x;
        let owned = same_object && same_key;
        if (bin.face.x != 0u && !owned) {
            let reason = select(select(5u, 3u, same_key), 4u, same_object);
            invalid_bin(id, bin, reason);
        }
        if (owned) {
            if (mask) { atomicAdd(&result[95], 1u); }
            if (stamp == 0u) { atomicAdd(&result[74], 1u); }
        } else if ((stamp & 128u) != 0u) {
            // Even a matching depth can belong to another object or face.
            atomicAdd(&result[75], 1u);
        }
        if (owned && !mask && stamp != 0u && (stamp & key_mask) == a.x) {
            let base_bin = select(76u, select(82u, 88u, tiny), (stamp & 0x40000000u) != 0u);
            atomicAdd(&result[base_bin + relation], 1u);
            if ((stamp & 0x80000080u) == 0x80000080u) {
                atomicAdd(&result[base_bin + 3u + relation], 1u);
                if (consumed) { atomicAdd(&result[100u + relation], 1u); }
                if (map_result == 1u) { atomicAdd(&result[133u + relation], 1u); }
            }
        }
    }
    if (extended && (stamp & 0x40000000u) != 0u) {
        // Classify independently from the hardware command, never from
        // the tag alone. These bins count the final winner after replay.
        let start = select(32u, 48u, tiny);
        if ((stamp & key_mask) != a.x || ((stamp & 0x20000000u) != 0u) != tiny) {
            atomicAdd(&result[start + 14u], 1u);
            return;
        }
        atomicAdd(&result[start + 8u + relation], 1u);
        let status = stamp & 0x80000080u;
        if (status == 0x80000080u) {
            atomicAdd(&result[start + 11u + relation], 1u);
            if (map_result == 1u) { atomicAdd(&result[130u + relation], 1u); }
            if (map_result >= 2u) {
                atomicAdd(&result[136], 1u);
                if (tiny) { atomicAdd(&result[137], 1u); }
                if (map_result == 3u) { atomicAdd(&result[138], 1u); }
            }
            if (consumed) {
                atomicAdd(&result[97u + relation], 1u);
                if (tiny) { atomicAdd(&result[105u + relation], 1u); }
            }
        } else if (status != 0u) {
            atomicAdd(&result[start + 15u], 1u);
        }
    } else if (stamp != 0u) {
        if (extended) { atomicAdd(&result[68u + relation], 1u); }
        if ((stamp & 0x7fffff7fu) != a.x) {
            atomicAdd(&result[22], 1u);
        } else if ((stamp & 0x80000080u) == 0x80000080u) {
            atomicAdd(&result[19u + relation], 1u);
        } else if (relation == 0u) {
            atomicAdd(&result[23], 1u);
        }
    } else if (extended) {
        // Excluded cutouts and missing stamps receive no execution credit.
        atomicAdd(&result[65u + relation], 1u);
        if (tiny) { atomicAdd(&result[71], 1u); }
    }
}

// BEGIN CITY BINS
@group(0) @binding(11) var bin_ids: texture_2d<u32>;
@group(0) @binding(12) var<storage, read> owners: array<u32>;

@compute @workgroup_size(8, 8)
fn compare_bins(@builtin(global_invocation_id) id: vec3u) {
    let extent = textureDimensions(ids);
    if (any(id.xy >= extent)) { return; }
    let count = arrayLength(&owners);
    // Ownership::new appends the per-slot paint masks, 256 channels,
    // and the active material audit sentinel after the face ranks.
    let slots_n = arrayLength(&records);
    let model_end = 2u + owners[0] + 140u * slots_n + 257u;
    let uv_capacity = count == model_end + UV_SUFFIX;
    let model_capacity = count == model_end || uv_capacity;
    let suffix = 257u + select(4u, 12u, model_capacity) * slots_n + select(0u, UV_SUFFIX, uv_capacity);
    if (any(textureDimensions(bin_ids) != extent) || count <= suffix + 2u ||
        owners[1] != extent.x || owners[0] == 0u || owners[0] > count - suffix - 2u ||
        owners[count - 1u] != 0x80000001u) {
        compare_pixel(id, false, BinMapping());
        return;
    }
    // Join the same two addresses as bin_owns and nanite_owns_fragment.
    // An ordinary object has a zero pointer even when it wins a depth tie.
    let face = textureLoad(bin_ids, vec2i(id.xy), 0).xy;
    var bin: BinMapping;
    // Non-streamed scenes can have ordinary objects above the last routed row.
    if (face.x != 0u && face.x <= owners[0]) {
        let first = owners[1u + face.x];
        if (first != 0u) {
            let end = count - suffix;
            let bounds = vec2u(2u + owners[0], end);
            if (first < bounds.x || first >= end || face.y >= end - first) {
                invalid_bin(id, BinMapping(face, first, 0u, bounds), 1u);
            } else {
                bin = BinMapping(face, first, owners[first + face.y], bounds);
            }
        }
    }
    compare_pixel(id, true, bin);
}
