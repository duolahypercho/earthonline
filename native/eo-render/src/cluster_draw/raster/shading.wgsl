// Convert covered Nanite triangles into the existing indirect material
// draws. Visibility is immutable here. The source, assembled and shaded
// index ranges never alias. Use a 128-bit mask per visible slot.
struct Args {
    index_count: atomic<u32>, instances: u32, first: u32, base: i32, instance: u32,
}
struct Info {
    draw_offset: u32, output_delta: u32, count_word: u32, width: u32,
    issued: array<vec4u, 4>,
    scene: vec4u,
}
@group(0) @binding(0) var<uniform> info: Info;
@group(0) @binding(1) var<storage, read> hits: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> masks: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> material_words: array<u32>;
@group(0) @binding(4) var<storage, read> slots: array<u32>;
@group(0) @binding(5) var<storage, read> routes: array<u32>;
@group(0) @binding(6) var<storage, read> eligible: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> camera: array<Args>;
@group(0) @binding(8) var<storage, read_write> indices: array<u32>;
@group(0) @binding(9) var<storage, read_write> feedback: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> ownership: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read> vertices: array<u32>;
@group(0) @binding(13) var<storage, read> records: array<vec4u>;
@group(0) @binding(14) var<storage, read> hardware: array<u32>;
@group(0) @binding(15) var<storage, read_write> kit_audit: array<atomic<u32>>;

// Hybrid slots keep every hardware primitive through the last unsafe
// triangle. A winning ID in the removed suffix can only come from compute.
// Check the command identity before giving a diagnostic credit.
fn tiny_winner(slot: u32, face: u32, cmd: u32) -> bool {
    if (slot >= arrayLength(&hardware) / 5u) { return false; }
    let base = 5u * slot;
    let retained = hardware[base];
    return slots[cmd] <= 384u && slots[cmd] % 3u == 0u && 3u * face < slots[cmd] &&
        retained % 3u == 0u && retained <= 3u * face &&
        hardware[base + 1u] == 1u && hardware[base + 2u] == slots[cmd + 2u] &&
        hardware[base + 3u] == slots[cmd + 3u] && hardware[base + 4u] == slot;
}

// RGB bytes are independent. Every constant winning face can contribute
// a paint, even after a gradient or a different paint in the same slot.
// The last word is the feedback pointer. Immediately before it are 256
// shared channel values, preceded by 128 eligibility bits per slot.
fn channel_base() -> u32 {
    return arrayLength(&ownership) - 257u;
}

fn paint_mask(slot: u32) -> u32 {
    return channel_base() - (slot + 1u) * 4u;
}

// A linear value is nonnegative. Reserve its sign bit to mark an entry
// claimed, including black. The camera reads only after this dispatch.
fn decode_channel(byte: u32) {
    let dst = channel_base() + byte;
    if (atomicLoad(&ownership[dst]) != 0u) { return; }
    if (atomicOr(&ownership[dst], 0x80000000u) == 0u) {
        let value = pow(unpack4x8unorm(byte).r, 2.2);
        atomicStore(&ownership[dst], 0x80000000u | bitcast<u32>(value));
    }
}

var<workgroup> paint_counted: atomic<u32>;
fn decode_paint(slot: u32, tri: u32, base: u32, src: u32) {
    if (info.scene.y == 0u) { return; }
    // An interpolated paint has no constant material value. Do not
    // evaluate one corner in compute and then redo it in the fragment.
    let offset = slots[base + 3u];
    var raw = 0u;
    var code = 0u;
    for (var i = 0u; i < 3u; i++) {
        let index = indices[src + i];
        let vertex = index + offset;
        if (select((vertex < index), (vertex > index), bitcast<i32>(offset) < 0) ||
            vertex >= arrayLength(&vertices) / 5u) { return; }
        let color = vertices[vertex * 5u + 4u];
        let letter = vertices[vertex * 5u + 3u] & 0xff00ff00u;
        if (i == 0u) {
            code = letter;
            raw = color;
        } else if (((letter ^ code) & 0x80000000u) != 0u) {
            return;
        } else if ((code & 0x80000000u) != 0u) {
            // Varying glyph UVs are expected. The packed normal code,
            // atlas cell and palette index must agree at all corners.
            if (letter != code || ((color ^ raw) & 0xffff0000u) != 0u) { return; }
        } else if (color != raw) {
            return;
        }
    }
    if ((code & 0x80000000u) != 0u) {
        // Reject invalid SNORM bytes before -128 could alias -127.
        if (!LETTERS_ENABLED || (code >> 24u) == 128u || (code & 0xff00u) == 0x8000u) { return; }
        let normal = unpack4x8snorm(code);
        let decoded = sgn_decode(normal.y, normal.w, unpack4x8unorm(raw).b);
        raw = FIELD_PAINT[decoded.field];
        if (raw == 0xffffffffu) { return; }
    }
    decode_channel(raw & 255u);
    decode_channel((raw >> 8u) & 255u);
    decode_channel((raw >> 16u) & 255u);
    atomicOr(&ownership[paint_mask(slot) + tri / 32u], 1u << (tri % 32u));
    // Preserve the public count of contributing slots, one workgroup each.
    if (atomicOr(&paint_counted, 1u) == 0u) {
        atomicAdd(&feedback[info.count_word + 6u], 1u);
    }
}

// The overflow word follows the masks. A compacted list can overflow its
// prediction before the next readback. Its unseen foreground may not erase
// geometry the camera is still going to draw. Keep both early and late
// counters in this check because visibility includes early depth on replay.
fn overflow_word() -> u32 {
    return arrayLength(&masks) - 1u;
}
@compute @workgroup_size(16)
fn check_issued(@builtin(local_invocation_index) list: u32) {
    if (list == 1u || list == 15u) { return; }
    var counter = list;
    if (list == 2u) { counter = 10u; }
    if (list >= 3u) { counter = 20u + list - 3u; }
    let limit = info.issued[list / 4u][list % 4u];
    if (atomicLoad(&counters[counter]) > limit) {
        atomicOr(&masks[overflow_word()], 1u);
    }
}

// The normal 16-word kit header and one stamp per pixel stay at their
// original addresses. The optional suffix has eight words for retained
// hardware faces and eight for tiny faces. Bits 29 and 30 identify these
// paths only when the shorter slot index and both counter sets fit.
fn stamp_winner(at: u32, kit: bool, opaque: bool, tiny: bool) {
    let base = 16u + arrayLength(&hits);
    let extended = arrayLength(&kit_audit) == base + 16u;
    let other = extended && !kit && opaque;
    var key = select(0u, hits[at].x, kit);
    if (other) {
        key = hits[at].x | select(0x40000000u, 0x60000000u, tiny);
    }
    // The late list can retain a previous winner, replace it with a
    // different material, or replace it with an uninstrumented mask.
    let old = atomicLoad(&kit_audit[16u + at]);
    // An exact material stamp may carry two diagnostic result bits in
    // addition to entry and return. Never shorten a 21-bit slot identity.
    let factors = extended && (info.scene.y & 2u) != 0u && (old & 0x40000000u) != 0u;
    let textured = factors && (info.scene.y >> 2u) != 0u;
    let retain = select(select(0x7fffff7fu, 0x67ffff7fu, factors), 0x61ffff7fu, textured);
    if ((old & retain) == key) { return; }
    if (old != 0u) {
        let entered = (old & 128u) != 0u;
        var counter = select(9u, 10u, entered);
        if (extended && (old & 0x40000000u) != 0u) {
            let previous = base + select(0u, 8u, (old & 0x20000000u) != 0u);
            counter = previous + select(5u, 6u, entered);
        }
        atomicAdd(&kit_audit[counter], 1u);
    }
    if (other) { atomicAdd(&kit_audit[base + select(0u, 8u, tiny)], 1u); }
    atomicStore(&kit_audit[16u + at], key);
}

@compute @workgroup_size(8,8)
fn mark_faces(@builtin(global_invocation_id) id: vec3u) {
    let at = id.y * info.width + id.x;
    if (id.x >= info.width || at >= arrayLength(&hits)) { return; }
    // Word 2 was reserved between the header and paint read counters.
    // Only the extended, small-slot layout can carry factor attribution.
    if (at == 0u && (info.scene.y & 2u) != 0u &&
        arrayLength(&kit_audit) == arrayLength(&hits) + 32u) {
        atomicOr(&kit_audit[2], select(1u, 3u, (info.scene.y >> 2u) != 0u));
    }
    let hit = nanite_unpack_visibility(hits[at]);
    if (hit.x >= arrayLength(&masks) / 4u || hit.y >= 128u) { return; }
    let cmd = info.draw_offset + 5u * hit.x;
    if (slots[cmd + 1u] != 1u || slots[cmd + 4u] != hit.x) { return; }
    let material = draw_material(hit.x, hit.y, slots[cmd] / 3u);
    if (material == 0xffffffffu) { return; }
    // RESOLVE UV0
    // A late occlusion pass can see early hits. Count only objects
    // publishing a camera route in this pass, before material execution.
    if (info.scene.z != 0u && atomicLoad(&masks[overflow_word()]) == 0u) {
        let owner = eligible[hit.x];
        if (routes[owner.x] >= 2u) {
            let kit = (owner.y & 255u) == 7u;
            let record = records[hit.x];
            let opaque = record.x == owner.x && (record.w & 0x80000000u) == 0u;
            let tiny = opaque && (info.scene.w & 1u) != 0u && tiny_winner(hit.x, hit.y, cmd);
            if ((info.scene.w & 2u) != 0u && 16u + at < arrayLength(&kit_audit)) {
                stamp_winner(at, kit, opaque, tiny);
            }
            if (kit) {
                atomicAdd(&feedback[info.scene.z + 1u], 1u);
            }
            // Only accepted rigid UV0 masks have this bit in raster records.
            // The visibility pass already rejected alpha holes. Count winners
            // before ordinary city depth, never registered slots or replays.
            if (record.x == owner.x) {
                // draw_material validated both this header and the issued
                // primitive. Count only winners from a tessellated slot.
                // A shorter slot may also contain some fully split patches.
                let header = material_words[4u * hit.x + 3u];
                if ((header & 0x80000000u) != 0u) {
                    atomicAdd(&feedback[info.count_word + 27u], 1u);
                    // Patch and cutout offsets share an optional suffix. A mask
                    // row must never receive a hit from an opaque patch.
                    if ((owner.w & 0x80000000u) != 0u && opaque) {
                        atomicAdd(&feedback[arrayLength(&feedback) - (owner.w & 0x7fffffffu)], 1u);
                    }
                    if (slots[cmd] / 3u < (header & 0x7fffffffu)) {
                        atomicAdd(&feedback[info.count_word + 28u], 1u);
                    }
                }
                if ((record.w & 0x80000000u) != 0u) {
                    atomicAdd(&feedback[info.scene.z + 6u], 1u);
                    // A compact static row can own several slots and faces.
                    // Only this camera diagnostic sees the optional suffix.
                    if (owner.w != 0u && (owner.w & 0x80000000u) == 0u) {
                        atomicAdd(&feedback[arrayLength(&feedback) - owner.w], 1u);
                    }
                } else if (tiny) {
                    atomicAdd(&feedback[info.scene.z + 8u], 1u);
                }
            }
        }
    }
    atomicOr(&masks[4u * hit.x + hit.y / 32u], 1u << (hit.y % 32u));
}

// The object cull publishes an active route for just this cull. Early
// geometry must not be rewritten on the late occlusion pass.
@compute @workgroup_size(64)
fn start_ranges(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= arrayLength(&eligible) || atomicLoad(&masks[overflow_word()]) != 0u) { return; }
    if (id.x == 0u) {
        if (info.scene.z != 0u) {
            atomicStore(&feedback[info.scene.z + 5u], 1u);
            if ((info.scene.w & 1u) != 0u) {
                atomicStore(&feedback[info.scene.z + 7u], 1u);
            }
        }
        atomicStore(&ownership[0], info.scene.x);
        atomicStore(&ownership[1], info.width);
        // The sentinel selects the separate diagnostic camera binding.
        atomicStore(&ownership[arrayLength(&ownership) - 1u],
            select(info.scene.z, 0x80000001u, (info.scene.w & 2u) != 0u));
    }
    let item = eligible[id.x];
    if ((item.y & 0x100u) == 0u) { return; }
    let route = routes[item.x];
    if (route < 2u) { return; }
    let draw = route - 2u;
    let count = atomicExchange(&camera[draw].index_count, 0u) / 3u;
    camera[draw].first += info.output_delta;
    atomicStore(&ownership[2u + item.x], item.z);
    atomicAdd(&feedback[info.count_word], count);
    atomicSub(&counters[2u], count);
    let category = item.y & 255u;
    if (category != 0u) { atomicSub(&counters[category], count); }
}

var<workgroup> prefix: array<u32, 4>;
var<workgroup> start: u32;
var<workgroup> face_base: u32;
@compute @workgroup_size(32)
fn emit_faces(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let slot = group.x;
    let owner = eligible[slot];
    let route = routes[owner.x];
    let base = info.draw_offset + 5u * slot;
    let count = slots[base] / 3u;
    // Lane zero reserves one range per contributing slot.
    if (lane == 0u) {
        start = 0xffffffffu;
        if (route >= 2u && count > 0u && atomicLoad(&masks[overflow_word()]) == 0u) {
            var n = 0u;
            for (var i = 0u; i < 4u; i++) {
                prefix[i] = n;
                n += countOneBits(atomicLoad(&masks[slot * 4u + i]));
            }
            if (n > 0u) {
                if ((owner.y & 255u) == 4u && (info.scene.y & 2u) != 0u) {
                    // PREPARE MODEL
                }
                let draw = route - 2u;
                let offset = atomicAdd(&camera[draw].index_count, n * 3u);
                start = camera[draw].first + offset;
                face_base = owner.z + offset / 3u;
                atomicAdd(&feedback[info.count_word + 1u], n);
                atomicAdd(&counters[2u], n);
                let kind = owner.y & 255u;
                if (kind != 0u) { atomicAdd(&counters[kind], n); }
            }
        }
    }
    workgroupBarrier();
    if (start == 0xffffffffu) { return; }
    let bit = 1u << lane;
    for (var i = 0u; i < 4u; i++) {
        let tri = i * 32u + lane;
        let mask = atomicLoad(&masks[slot * 4u + i]);
        if (tri < count && (mask & bit) != 0u) {
            let src = slots[base + 2u] + 3u * tri;
            let rank = prefix[i] + countOneBits(mask & (bit - 1u));
            let dst = start + 3u * rank;
            if ((owner.y & 255u) == 7u) { decode_paint(slot, tri, base, src); }
            atomicStore(&ownership[face_base + rank], nanite_visibility_pixel(slot, tri, 0.0).x);
            indices[dst] = indices[src];
            indices[dst + 1u] = indices[src + 1u];
            indices[dst + 2u] = indices[src + 2u];
        }
    }
}

// BEGIN FLAT MODELS
@group(0) @binding(16) var<storage, read> factor_materials: array<Material>;

// One cache entry per model slot. Only an actually covered triangle can
// supply it. Its flat base surface needs no camera or texture gradients.
// Later fragments must present exactly the same material and authored
// normal before they may consume it, even on another face of that slot.
fn prepare_factor(slot: u32, base: u32, count: u32) {
    let tag = paint_mask(slot);
    atomicStore(&ownership[tag], 0u);
    var tri = 128u;
    for (var i = 0u; i < 4u; i++) {
        let mask = atomicLoad(&masks[slot * 4u + i]);
        if (mask != 0u) {
            tri = i * 32u + firstTrailingBit(mask);
            break;
        }
    }
    if (tri >= count) { return; }
    let material = draw_material(slot, tri, count);
    if (material >= arrayLength(&factor_materials)) { return; }
    let m = factor_materials[material];
    let first_uv = info.scene.y >> 2u;
    if (first_uv != 0u && uv0_supported(m)) {
        // The slot still names its original model. The cell must also
        // present this primitive and the exact coordinates in the camera.
        atomicStore(&ownership[tag + 1u], eligible[slot].x);
        atomicStore(&ownership[tag + 2u], material);
        atomicStore(&ownership[tag + 3u], u32(m.layer));
        atomicStore(&ownership[tag], 0x80000000u | first_uv);
        return;
    }
    if (!flat_factor_material(m)) { return; }
    let first = slots[base + 2u];
    if (first >= arrayLength(&indices) || 3u * (tri + 1u) > arrayLength(&indices) - first) { return; }
    let offset = slots[base + 3u];
    var raw = 0u;
    for (var corner = 0u; corner < 3u; corner++) {
        let index = indices[first + 3u * tri + corner];
        let vertex = index + offset;
        if (select((vertex < index), (vertex > index), bitcast<i32>(offset) < 0) ||
            vertex >= arrayLength(&vertices) / 5u) { return; }
        let packed = vertices[vertex * 5u + 3u];
        if (!flat_factor_curvature(unpack4x8snorm(packed).w)) { return; }
        // The base surface reads XYZ only. The camera still interpolates
        // curvature for later layers, even on a perfectly flat face.
        let normal = packed & 0x00ffffffu;
        if (corner == 0u) { raw = normal; }
        if (normal != raw) { return; }
    }
    let n = unpack4x8snorm(raw).xyz;
    if (dot(n, n) <= 0.25) { return; }
    let s = factor_surface(m, factor_normal(n));
    let slots_n = arrayLength(&eligible);
    let at = 2u + info.scene.x + slots_n * 128u + slot * 8u;
    if (at + 8u > channel_base() - 4u * slots_n) { return; }
    for (var i = 0u; i < 3u; i++) {
        atomicStore(&ownership[at + i], bitcast<u32>(s.albedo[i]));
        atomicStore(&ownership[at + 3u + i], bitcast<u32>(s.n[i]));
    }
    atomicStore(&ownership[at + 6u], bitcast<u32>(s.rough));
    atomicStore(&ownership[at + 7u], bitcast<u32>(s.metal));
    // For a model these four words are never a kit paint mask.
    atomicStore(&ownership[tag + 1u], eligible[slot].x);
    atomicStore(&ownership[tag + 2u], material);
    atomicStore(&ownership[tag + 3u], raw);
    atomicStore(&ownership[tag], at);
}
