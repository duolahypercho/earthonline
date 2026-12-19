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
    return hit.x != 0u && hit.x == nanite_owners[first + triangle];
}
