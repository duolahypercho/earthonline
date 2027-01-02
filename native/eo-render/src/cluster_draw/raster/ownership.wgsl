// The header holds scene object count and camera width. A zero pointer
// denotes an ordinary draw. Nonzero pointers reference the compacted face
// IDs in exactly the order of the corresponding indirect index stream.
@group(2) @binding(0) var<storage, read> nanite_pixels: array<vec2u>;
@group(2) @binding(1) var<storage, read> nanite_owners: array<u32>;

fn nanite_owns_fragment(object: u32, triangle: u32, point: vec2f) -> bool {
    if (object >= nanite_owners[0]) { return true; }
    let first = nanite_owners[2u + object];
    if (first == 0u) { return true; }
    let hit = nanite_pixels[u32(point.y) * nanite_owners[1] + u32(point.x)];
    // STORE KIT SLOT
    return hit.x != 0u && hit.x == nanite_owners[first + triangle];
}

// BEGIN KIT PAINT
@group(2) @binding(2) var<storage, read_write> nanite_feedback: array<atomic<u32>>;

// Only the guarded city fragment entry points set this. Ordinary draws
// including previews keep the original material evaluation.
var<private> nanite_paint_key: u32;

// Only --cluster-view binds the real feedback buffer. Keep ordinary
// unowned city paint separate from a miss within a routed kit slot.
fn nanite_record_paint(offset: u32) {
// BEGIN PAINT FEEDBACK
    if (arrayLength(&nanite_feedback) <= 1u || nanite_owners[0] == 0u) { return; }
    let start = nanite_owners[arrayLength(&nanite_owners) - 1u] & 0x7fffffffu;
    if (start != 0u) {
        atomicStore(&nanite_feedback[start], 1u);
        atomicAdd(&nanite_feedback[start + offset], 1u);
    }
}

// A camera draw has at most 128 faces per slot. Diagnostic buffers are
// restricted to fewer than 2^23 slots. The two spare bits mark material
// entry and return without truncating any part of the winning identity.
var<private> nanite_stamp: u32;
var<private> nanite_other_base: u32;
var<private> nanite_paint_seen: bool;
fn nanite_begin_kit(point: vec2f) {
    nanite_stamp = 0u;
    nanite_other_base = 0u;
    nanite_paint_seen = false;
    if (nanite_paint_key == 0u || arrayLength(&nanite_feedback) <= 16u ||
        nanite_owners[arrayLength(&nanite_owners)-1u] != 0x80000001u) { return; }
    let at = u32(point.y) * nanite_owners[1] + u32(point.x);
    let index = 16u + at;
    if (index >= arrayLength(&nanite_feedback)) { return; }
    let marked = atomicLoad(&nanite_feedback[index]);
    if (marked == 0u) { return; }
    // Record actual calls to the original shade function. Visibility
    // candidates, depth-only writers and diagnostic replays cannot enter.
    let base = 16u + arrayLength(&nanite_pixels);
    if (arrayLength(&nanite_feedback) == base + 16u && (marked & 0x40000000u) != 0u) {
        let start = base + select(0u, 8u, (marked & 0x20000000u) != 0u);
        if ((marked & 0x1fffff7fu) != nanite_pixels[at].x) {
            atomicAdd(&nanite_feedback[start + 7u], 1u);
            return;
        }
        nanite_stamp = index;
        nanite_other_base = start;
        let old = atomicOr(&nanite_feedback[index], 128u);
        atomicAdd(&nanite_feedback[start + select(1u, 3u, (old & 128u) != 0u)], 1u);
        return;
    }
    atomicStore(&nanite_feedback[0], 1u);
    if ((marked & 0x7fffff7fu) != nanite_pixels[at].x) {
        atomicAdd(&nanite_feedback[14], 1u);
        return;
    }
    nanite_stamp = index;
    let old = atomicOr(&nanite_feedback[index], 128u);
    atomicAdd(&nanite_feedback[select(6u, 8u, (old & 128u) != 0u)], 1u);
}

fn nanite_compare_paint(color: vec3f, resolved: vec4f) {
    if (nanite_stamp == 0u || nanite_other_base != 0u) { return; }
    nanite_paint_seen = true;
    if (resolved.a == 0.) { return; }
    // --cluster-view alone checks the ordinary expression. The actual
    // surface, textures, gradients and lighting still execute just once.
    let ordinary = pow(color, vec3f(2.2));
    atomicAdd(&nanite_feedback[12], 1u);
    if (any(bitcast<vec3u>(resolved.rgb) != bitcast<vec3u>(ordinary))) {
        atomicAdd(&nanite_feedback[13], 1u);
    }
}

// Sign fields have already been decoded by the original material shader.
// Their vertex bytes describe the glyph and must never be used as paint.
fn nanite_sign_paint() {
    nanite_paint_seen = true;
    nanite_record_fragment_decode();
}

fn nanite_finish_kit() {
    if (nanite_stamp == 0u) { return; }
    let old = atomicOr(&nanite_feedback[nanite_stamp], 0x80000000u);
    if (nanite_other_base != 0u) {
        let offset = select(2u, 4u, (old & 0x80000000u) != 0u);
        atomicAdd(&nanite_feedback[nanite_other_base + offset], 1u);
        return;
    }
    if ((old & 0x80000000u) != 0u) {
        atomicAdd(&nanite_feedback[15], 1u);
        return;
    }
    atomicAdd(&nanite_feedback[7], 1u);
    if (!nanite_paint_seen) { atomicAdd(&nanite_feedback[11], 1u); }
// END PAINT FEEDBACK
}

fn nanite_record_fragment_decode() {
    nanite_record_paint(select(3u, 4u, nanite_paint_key == 0u));
}

// Alpha marks an exact compute hit, separately from the RGB result.
fn nanite_kit_paint(color: vec3f) -> vec4f {
    if (nanite_paint_key != 0u) {
        let table = arrayLength(&nanite_owners) - 257u;
        let slot_plus_one = nanite_paint_key >> 8u;
        let tri = nanite_paint_key & 255u;
        let mask = nanite_owners[table - 4u * slot_plus_one + tri / 32u];
        let raw = pack4x8unorm(vec4f(color, 0.));
        // Never quantize an interpolated color. Only accept the exact input
        // to the ordinary expression on a known constant winning triangle.
        if ((mask & (1u << (tri % 32u))) != 0u && all(unpack4x8unorm(raw).rgb == color)) {
            let values = vec3u(nanite_owners[table + (raw & 255u)],
                nanite_owners[table + ((raw >> 8u) & 255u)],
                nanite_owners[table + ((raw >> 16u) & 255u)]);
            if (all(values != vec3u(0u))) {
                nanite_record_paint(2u);
                return vec4f(bitcast<vec3f>(values & vec3u(0x7fffffffu)), 1.);
            }
        }
    }
    nanite_record_fragment_decode();
    return vec4f(pow(color, vec3f(2.2)), 0.);
}
