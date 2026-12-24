// (`--city-clusters`; city_clusters.rs) Which clusters of the kit's draws are
// drawn, in the order of the draws.
//
// A draw command of the city lists whose object has cluster records is hidden
// (instance count 0) and its object's clusters are drawn instead: the same
// triangles in the same order, 128 at a time. The commands are numbered group
// by group (a group is one list of one phase) and slot by slot, so a cluster's
// place follows from the sizes before it: a prefix sum, never an append.
//
// Early: the clusters inside the view that the last late pass did not find
// hidden. Late: of all clusters of the early and late lists, those in front of
// the pyramid that the early pass did not draw.

struct Group {
    // the first slot of the list in `draws`, its word of `counters`, its
    // first command number, the most commands it is drawn with
    base: u32,
    word: u32,
    first: u32,
    bound: u32,
};

struct Phase {
    groups: array<Group, 14>,
    // groups in use, commands in all, the first group of late lists, records in use
    count: u32,
    commands: u32,
    late_first: u32,
    records: u32,
    // the target's size in pixels
    screen: vec2<f32>,
    // the lab's `city_clusters`: an object counts from its own step on
    step: u32,
    // candidates a phase at most: what a table that grows has room for
    limit: u32,
};

// The head of the cull's uniform (lib.rs `CullParams`).
struct View {
    planes: array<vec4<f32>, 6>,
    cam: vec4<f32>,
    skipped: array<vec4<u32>, 4>,
    view_proj: mat4x4<f32>,
};

struct Record {
    lo: vec3<f32>,
    // 1: the game moves some of its vertices, so its box may not hold
    moves: u32,
    hi: vec3<f32>,
    // its triangles in the draw (`cl_first`, `cl_count`)
    span: u32,
};

fn cl_first(r: Record) -> u32 {
    return r.span >> 7u;
}

fn cl_count(r: Record) -> u32 {
    return (r.span & 127u) + 1u;
}

// an object's records and the draw they were cut from
struct Entry {
    first_record: u32,
    records: u32,
    first_index: u32,
    index_count: u32,
};

// Prefix sums: `data` words 0..CAP, then the sums of 64, then the sums of those.
const CAP: u32 = 131072u;
// Candidates a phase at most. A command whose clusters do not all fit below it
// stays in its list, whole. (CAP; a test sets less.)
const LIMIT: u32 = 131072u;
// a candidate of such a command
const NONE: u32 = 0xffffffffu;

fn limit() -> u32 {
    return min(LIMIT, phase.limit);
}
const L1: u32 = CAP;
const L2: u32 = L1 + CAP / 64u;
const TOTAL: u32 = L2 + CAP / 4096u;
const GROUPS: u32 = 14u;
// `args`: a draw for each group, then the counts of what was drawn
const STATS: u32 = GROUPS * 4u;

@group(0) @binding(0) var<uniform> phase: Phase;
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<storage, read_write> draws: array<u32>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read> entries: array<Entry>;
@group(0) @binding(5) var<storage, read> records: array<Record>;
// the sizes of the commands, then their places among the candidates
@group(0) @binding(6) var<storage, read_write> places: array<u32>;
// 1 for each candidate drawn, then its place among the drawn
@group(0) @binding(7) var<storage, read_write> ranks: array<u32>;
// object, record
@group(0) @binding(8) var<storage, read_write> candidates: array<vec2<u32>>;
// object, its first triangle in the draw, its triangles, its record
@group(0) @binding(9) var<storage, read_write> visible: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read_write> args: array<atomic<u32>>;
// per record: the last late pass found it behind what was drawn
@group(0) @binding(11) var<storage, read_write> hidden: array<u32>;
@group(1) @binding(0) var hzb: texture_2d<f32>;
@group(1) @binding(1) var<uniform> hzb_info: HzbInfo;

struct HzbInfo {
    screen: vec4<f32>,
};

// Command number -> the slot of `draws`, or none.
fn command_at(at: u32) -> u32 {
    for (var g = 0u; g < phase.count; g++) {
        let group = phase.groups[g];
        if (at >= group.first && at - group.first < group.bound) {
            if (at - group.first < counters[group.word]) {
                return group.base + at - group.first;
            }
            break;
        }
    }
    return 0xffffffffu;
}

// The clusters of the draw at `slot`: none unless it is still the draw they
// were cut from (the cluster route of `--nanite-city` rewrites its own).
fn entry_of(slot: u32) -> Entry {
    let cmd = slot * 5u;
    let object = draws[cmd + 4u];
    if (object < arrayLength(&entries)) {
        let e = entries[object];
        // (the top two bits: the object's step, less one)
        let records = select(0u, e.records & 0x3fffffffu, (e.records >> 30u) < phase.step);
        if (records != 0u && draws[cmd] == e.index_count && draws[cmd + 2u] == e.first_index) {
            return Entry(e.first_record, records, e.first_index, e.index_count);
        }
    }
    return Entry(0u, 0u, 0u, 0u);
}

// Sizes of the commands.
@compute @workgroup_size(64)
fn sizes(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= CAP) { return; }
    var n = 0u;
    if (at < phase.commands) {
        let slot = command_at(at);
        if (slot != 0xffffffffu) {
            n = entry_of(slot).records;
        }
    }
    places[at] = n;
}

// Whether the clusters draw command `at`: known once the sizes are summed.
fn taken(at: u32, e: Entry) -> bool {
    return e.records != 0u && places[at] < limit() && e.records <= limit() - places[at];
}

// The candidates the tests look at.
fn candidates_in_all() -> u32 {
    return min(places[TOTAL], limit());
}

// Hides the commands the clusters draw, and counts those left to the lists for
// want of room.
@compute @workgroup_size(64)
fn hide(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= phase.commands) { return; }
    let slot = command_at(id.x);
    if (slot == 0xffffffffu) { return; }
    let e = entry_of(slot);
    if (taken(id.x, e)) {
        draws[slot * 5u + 1u] = 0u;
    } else if (e.records != 0u) {
        atomicAdd(&args[STATS + 3u], 1u);
    }
}

// The same commands drawn again by the lists (the classes' cut-outs).
@compute @workgroup_size(64)
fn restore(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= phase.commands) { return; }
    let slot = command_at(id.x);
    if (slot != 0xffffffffu && taken(id.x, entry_of(slot))) {
        draws[slot * 5u + 1u] = 1u;
    }
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= phase.commands) { return; }
    let slot = command_at(id.x);
    if (slot == 0xffffffffu) { return; }
    let e = entry_of(slot);
    let at = places[id.x];
    let object = draws[slot * 5u + 4u];
    if (e.records == 0u) { return; }
    let whole = taken(id.x, e);
    for (var k = 0u; k < e.records && at + k < limit(); k++) {
        candidates[at + k] = vec2<u32>(object, select(NONE, e.first_record + k, whole));
    }
}

// Is the whole box off the screen or behind the eye. A margin of pixels covers
// what the two ways of projecting a vertex may differ by.
fn outside(lo: vec3<f32>, hi: vec3<f32>) -> bool {
    let m = vec2<f32>(1.0) + vec2<f32>(8.0) / max(phase.screen, vec2<f32>(1.0));
    var out_of = 31u;
    for (var k = 0u; k < 8u; k++) {
        let p = vec3<f32>(select(lo.x, hi.x, (k & 1u) != 0u), select(lo.y, hi.y, (k & 2u) != 0u), select(lo.z, hi.z, (k & 4u) != 0u));
        let c = view.view_proj * vec4<f32>(p, 1.0);
        var bits = 0u;
        if (c.x > m.x * c.w) { bits |= 1u; }
        if (-c.x > m.x * c.w) { bits |= 2u; }
        if (c.y > m.y * c.w) { bits |= 4u; }
        if (-c.y > m.y * c.w) { bits |= 8u; }
        if (c.w <= 0.0) { bits |= 16u; }
        out_of &= bits;
    }
    return out_of != 0u;
}

@compute @workgroup_size(64)
fn test_early(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= CAP) { return; }
    var draw = 0u;
    if (at < candidates_in_all() && candidates[at].y != NONE) {
        let r = records[candidates[at].y];
        if (r.moves != 0u || (hidden[candidates[at].y] == 0u && !outside(r.lo, r.hi))) { draw = 1u; }
    }
    ranks[at] = draw;
}

// The first candidate of the late lists' commands.
fn late_candidates() -> u32 {
    if (phase.late_first >= phase.count) { return places[TOTAL]; }
    return candidates_before(phase.groups[phase.late_first].first);
}

fn candidates_before(command: u32) -> u32 {
    if (command >= phase.commands || command >= CAP) { return places[TOTAL]; }
    return places[command];
}

@compute @workgroup_size(64)
fn test_late(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= CAP) { return; }
    var draw = 0u;
    if (at < candidates_in_all() && candidates[at].y != NONE) {
        let record = candidates[at].y;
        let r = records[record];
        if (r.moves != 0u) {
            draw = select(0u, 1u, at >= late_candidates());
        } else if (!outside(r.lo, r.hi)) {
            // (a centimetre of room: a wall's box lies in the wall's own depth)
            let behind = hzb_occluded(r.lo - vec3<f32>(0.01), r.hi + vec3<f32>(0.01), view.view_proj, hzb_info.screen.xy);
            let drawn = at < late_candidates() && hidden[record] == 0u;
            if (!behind && !drawn) { draw = 1u; }
            hidden[record] = select(0u, 1u, behind);
        } else {
            hidden[record] = 0u;
        }
    }
    ranks[at] = draw;
}

// The drawn candidates in their order.
@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = id.x;
    if (at >= candidates_in_all()) { return; }
    var next = ranks[TOTAL];
    if (at + 1u < candidates_in_all()) { next = ranks[at + 1u]; }
    if (next == ranks[at]) { return; }
    let object = candidates[at].x;
    let r = records[candidates[at].y];
    let count = cl_count(r);
    // (the record: read by the indices of a cluster with a vertex list, indexed.wgsl)
    visible[ranks[at]] = vec4<u32>(object, cl_first(r), count, candidates[at].y);
    atomicAdd(&args[STATS + 2u], count);
}

// One draw for each group: 384 corners a cluster, its drawn clusters.
@compute @workgroup_size(1)
fn group_args() {
    for (var g = 0u; g < phase.count; g++) {
        let group = phase.groups[g];
        let first = candidates_before(group.first);
        let last = candidates_before(group.first + group.bound);
        var start = ranks[TOTAL];
        var end = ranks[TOTAL];
        if (first < candidates_in_all()) { start = ranks[first]; }
        if (last < candidates_in_all()) { end = ranks[last]; }
        atomicStore(&args[g * 4u], 384u);
        atomicStore(&args[g * 4u + 1u], end - start);
        atomicStore(&args[g * 4u + 2u], 0u);
        atomicStore(&args[g * 4u + 3u], start);
    }
    // (all that were wanted, also past the limit: a table that grows reads it)
    atomicStore(&args[STATS], places[TOTAL]);
    atomicStore(&args[STATS + 1u], ranks[TOTAL]);
}
