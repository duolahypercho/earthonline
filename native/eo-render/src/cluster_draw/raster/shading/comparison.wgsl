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

@compute @workgroup_size(8, 8)
fn compare(@builtin(global_invocation_id) id: vec3u) {
    let extent = textureDimensions(ids);
    if (any(id.xy >= extent)) { return; }
    let at = id.y * extent.x + id.x;
    let base = 16u + extent.x * extent.y;
    let extended = arrayLength(&stamps) == base + 16u;
    if (at == 0u) {
        atomicStore(&result[0], extent.x);
        atomicStore(&result[1], extent.y);
        atomicStore(&result[2], masks[arrayLength(&masks) - 1u]);
        if (extended) {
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
    if (extended && (stamp & 0x40000000u) != 0u) {
        // Classify independently from the hardware command, never from
        // the tag alone. These bins count the final winner after replay.
        let start = select(32u, 48u, tiny);
        if ((stamp & 0x1fffff7fu) != a.x || ((stamp & 0x20000000u) != 0u) != tiny) {
            atomicAdd(&result[start + 14u], 1u);
            return;
        }
        atomicAdd(&result[start + 8u + relation], 1u);
        let status = stamp & 0x80000080u;
        if (status == 0x80000080u) {
            atomicAdd(&result[start + 11u + relation], 1u);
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
