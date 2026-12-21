// All leaves address the resident cut directly. A fixed slot, including a
// fully disabled slot on rejection, preserves first-wins at equal depth.
@compute @workgroup_size(64)
fn select_regional(@builtin(global_invocation_id) gid: vec3u) {
    let id = gid.x;
    if (id >= arrayLength(&clusters)) { return; }
    let hit = select_one(id, false);
    let visible = hit.x != 0u;
    atomicStore(&commands[id].index_count, hit.x);
    commands[id].instance_count = select(0u, 1u, visible);
    commands[id].first_index = hit.y;
    commands[id].base_vertex = select(0i, objects[hit.w].base_vertex, visible);
    commands[id].first_instance = hit.w;
}
