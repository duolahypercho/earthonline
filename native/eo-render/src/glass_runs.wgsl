// (`--glass-by-material`; glass_runs.rs) The cull's list of see-through objects, each command
// moved to its object's place, so the draw can go through them back to front.

struct Params {
    // the first object that can be see-through
    first: u32,
    places: u32,
    // the list's first command
    list: u32,
    coverage: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> draws: array<u32>;
// (word 1: the list's length)
@group(0) @binding(2) var<storage, read> counters: array<u32>;
// by object from `first` on: its pane number, 0xffffffff without one
@group(0) @binding(3) var<storage, read> panes: array<u32>;
// command 0 counts what had no place; command p + 1 is place p's
@group(0) @binding(4) var<storage, read_write> commands: array<atomic<u32>>;
// by pane number: its place, written when the order changes
@group(0) @binding(5) var<storage, read> order: array<u32>;

const WORDS: u32 = 5u;

@compute @workgroup_size(64)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > params.places) {
        return;
    }
    for (var w = 0u; w < WORDS; w = w + 1u) {
        atomicStore(&commands[gid.x * WORDS + w], 0u);
    }
}

@compute @workgroup_size(64)
fn place(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x == 0u && params.coverage != 0u) {
        atomicStore(&commands[1], counters[1]);
    }
    // (every object in the list has a place, so it is no longer than there are places)
    if (gid.x >= counters[1]) {
        return;
    }
    let command = (params.list + gid.x) * WORDS;
    // a command: index count, instances, first index, base vertex, object
    let object = draws[command + 4u];
    let at = object - params.first;
    var to = 0xffffffffu;
    if (object >= params.first && at < arrayLength(&panes)) {
        let pane = panes[at];
        if (pane < params.places) {
            to = order[pane];
        }
    }
    if (to >= params.places) {
        if (draws[command] > 0u) {
            atomicAdd(&commands[0], 1u);
        }
        return;
    }
    let dest = (to + 1u) * WORDS;
    let count = draws[command];
    if (params.coverage != 0u && count != 0u && draws[command + 1u] != 0u) {
        if (atomicExchange(&commands[dest], count) != 0u) {
            atomicAdd(&commands[4], 1u);
        }
        atomicAdd(&commands[2], 1u);
        atomicAdd(&commands[3], count / 3u * draws[command + 1u]);
    } else {
        atomicStore(&commands[dest], count);
    }
    for (var w = 1u; w < WORDS; w = w + 1u) {
        atomicStore(&commands[dest + w], draws[command + w]);
    }
}
