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
var<private> nanite_paint_slot: u32;

// Only --cluster-view binds the real feedback buffer. Keep ordinary
// unowned city paint separate from a miss within a routed kit slot.
fn nanite_record_paint(offset: u32) {
// BEGIN PAINT FEEDBACK
    if (arrayLength(&nanite_feedback) <= 1u || nanite_owners[0] == 0u) { return; }
    let start = nanite_owners[arrayLength(&nanite_owners) - 1u];
    if (start != 0u) {
        atomicStore(&nanite_feedback[start], 1u);
        atomicAdd(&nanite_feedback[start + offset], 1u);
    }
// END PAINT FEEDBACK
}

// Alpha marks an exact compute hit, separately from the RGB result.
fn nanite_kit_paint(color: vec3f) -> vec4f {
    if (nanite_paint_slot != 0u) {
        let base = arrayLength(&nanite_owners) - 1u - nanite_paint_slot * 4u;
        let key = nanite_owners[base];
        if (key != 0u && all(unpack4x8unorm(key).rgb == color)) {
            nanite_record_paint(2u);
            return vec4f(bitcast<vec3f>(vec3u(nanite_owners[base+1u],
                nanite_owners[base+2u], nanite_owners[base+3u])), 1.);
        }
    }
    nanite_record_paint(select(3u, 4u, nanite_paint_slot == 0u));
    return vec4f(pow(color, vec3f(2.2)), 0.);
}
