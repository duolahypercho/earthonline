// Emitted by the same lane that appends to the parent draw. The prefix
// maps every allocated cluster to its first 128-triangle visibility slot.
// First instance is the slot number, not the ordinary scene draw ID.
@group(0) @binding(17) var<storage, read_write> visibility_args: array<u32>;

fn record_visibility(id: u32, dest: u32, count: u32) {
    let n = arrayLength(&clusters);
    if (id >= n) { return; }
    let slot = visibility_args[id];
    if (slot == 0xffffffffu) { return; }
    let base = objects[clusters[id].object_id].base_vertex;
    for (var i = 0u; i < count; i += 384u) {
        let v = slot + i / 384u;
        let first = n + 5u * v;
        visibility_args[first] = min(count - i, 384u);
        visibility_args[first + 1u] = 1u;
        visibility_args[first + 2u] = dest + i;
        visibility_args[first + 3u] = bitcast<u32>(base);
        visibility_args[first + 4u] = v;
    }
}
