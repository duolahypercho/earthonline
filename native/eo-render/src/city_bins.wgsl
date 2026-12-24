// (`--city-bins`; city_bins.rs) From the face each pixel shows to one list of
// triangles per material shader.
//
// The id pass left (object + 1, triangle of its draw) in every pixel the opaque
// city won. `record` notes where each drawn object's command lies and gives it a
// bit a triangle. `mark` finds the triangles on screen and the shader each needs,
// `args` lays out one range a shader, `scatter` fills them.

struct Params {
    object_count: u32,
    width: u32,
    height: u32,
    // words in `marks`
    words: u32,
    // material classes in `table` and `seen`, per list and kind
    materials: u32,
    // records in `material_class`
    records: u32,
    // (`--city-surface-shaders`) 1: a street's and the ground's triangles go by surface too
    surfaces: u32,
    // (`--city-bin-folds`; city_bins/folds.rs) the bits of this frame
    folds: u32,
    // the object kind words with shaders of their own; 0 of them unused
    kinds: array<vec4<u32>, 8>,
    // a list of the city: x its region of `draws`, y its word of `counters`
    lists: array<vec4<u32>, 14>,
    // region of `draws` -> list class
    classes: array<vec4<u32>, 4>,
};

const KINDS: u32 = 32u;
const BINS: u32 = 64u;
const BIN_SHIFT: u32 = 24u;
const OBJECT: u32 = 0xffffffu;
const NO_MARKS: u32 = 0xffffffffu;
// slots of the pixels counted for kinds without a class
const LOOSE: u32 = 16u;

struct State {
    // counts up over the frames; the rest starts a frame at 0
    frame: u32,
    words: atomic<u32>,
    total: atomic<u32>,
    // objects whose triangles had no room in `marks`
    crowded: atomic<u32>,
    // 1 + a kind word on screen that `kinds` does not have
    unknown: atomic<u32>,
    count: array<atomic<u32>, 64>,
    next: array<atomic<u32>, 64>,
    first: array<u32, 64>,
    // of the pixels counted in `seen` whose kind has no class: the kind (+ 1) that
    // falls in each slot, and the pixels of the slot
    loose_kind: array<atomic<u32>, 16>,
    loose: array<atomic<u32>, 16>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> objects: array<u32>;
@group(0) @binding(2) var<storage, read> draws: array<u32>;
@group(0) @binding(3) var<storage, read> counters: array<u32>;
@group(0) @binding(4) var<storage, read> indices: array<u32>;
@group(0) @binding(5) var<storage, read> vertices: array<u32>;
@group(0) @binding(6) var<storage, read> material_class: array<u32>;
@group(0) @binding(7) var<storage, read> table: array<u32>;
@group(0) @binding(8) var ids: texture_2d<u32>;
// an object's slot in `draws` and its first word of `marks`
@group(0) @binding(9) var<storage, read_write> records: array<vec2<u32>>;
@group(0) @binding(10) var<storage, read_write> marks: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> state: State;
// the triangles on screen: object | bin << 24, triangle
@group(0) @binding(12) var<storage, read_write> faces: array<vec2<u32>>;
// the same by bin, with the place of the first index and the base vertex
@group(0) @binding(13) var<storage, read_write> entries: array<vec4<u32>>;
// one pixel in 64 by material: what is worth a shader of its own
@group(0) @binding(14) var<storage, read_write> seen: array<atomic<u32>>;
// one draw a bin, then the dispatch of `scatter`
@group(1) @binding(0) var<storage, read_write> commands: array<u32>;

@compute @workgroup_size(64)
fn record(@builtin(global_invocation_id) id: vec3<u32>) {
    let list = p.lists[id.y];
    if (id.x >= min(counters[list.y], p.object_count)) { return; }
    let slot = list.x * p.object_count + id.x;
    let words = (draws[slot * 5u] + 95u) / 96u;
    if (words == 0u) { return; }
    var first = atomicAdd(&state.words, words);
    if (first + words > p.words) {
        // Its triangles are drawn, some more than once: `mark` cannot tell them apart.
        first = NO_MARKS;
        atomicAdd(&state.crowded, 1u);
    }
    records[draws[slot * 5u + 4u]] = vec2<u32>(slot, first);
}

fn kind_class(kind: u32) -> u32 {
    for (var k = 1u; k < KINDS; k++) {
        if (p.kinds[k >> 2u][k & 3u] == kind + 1u) { return k; }
    }
    return 0u;
}

// (`--city-surface-shaders`; city_bins/surfaces.rs) A kind word's top byte for a surface:
// 1 + a street's class, or one of these for the ground.
const SURFACES: u32 = 32u;
const PLAIN: u32 = 64u;
const FULL: u32 = 65u;

// (`--city-bin-folds`; city_bins/folds.rs) The closed volumes inside which everything is kept
// from sun and sky: origin xz and size, the basis, the heights.
struct Seals {
    count: vec4<u32>,
    boxes: array<vec4<f32>, 24>,
};
@group(0) @binding(15) var<uniform> seals: Seals;

const SEALED: u32 = 4u;
const BAKED: u32 = 8u;

fn corner(at: u32) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(vertices[at * 5u]), bitcast<f32>(vertices[at * 5u + 1u]), bitcast<f32>(vertices[at * 5u + 2u]));
}

// Whether all three corners are inside one box (folds.rs `SealBox::holds`).
fn sealed(at: vec3<u32>) -> bool {
    let a = corner(at.x);
    let b = corner(at.y);
    let c = corner(at.z);
    for (var k = 0u; k < min(seals.count.x, 8u); k++) {
        let place = seals.boxes[3u * k];
        let basis = seals.boxes[3u * k + 1u];
        let heights = seals.boxes[3u * k + 2u].xy;
        let dx = vec3<f32>(a.x, b.x, c.x) - place.x;
        let dz = vec3<f32>(a.z, b.z, c.z) - place.y;
        let x = dx * basis.x + dz * basis.y;
        let z = dx * basis.z + dz * basis.w;
        let y = vec3<f32>(a.y, b.y, c.y);
        if (all(x >= vec3<f32>(0.01)) && all(x <= vec3<f32>(place.z - 0.01))
            && all(z >= vec3<f32>(0.01)) && all(z <= vec3<f32>(place.w - 0.01))
            && all(y >= vec3<f32>(heights.x)) && all(y <= vec3<f32>(heights.y))) {
            return true;
        }
    }
    return false;
}

// What a triangle is for `material_class`: sealed 1, baked 2. Anything unsure is neither.
fn variant_of(object: u32, slot: u32, triangle: u32) -> u32 {
    if ((p.folds & (SEALED | BAKED)) == 0u) { return 0u; }
    let first = draws[slot * 5u + 2u] + triangle * 3u;
    let at = vec3<u32>(indices[first], indices[first + 1u], indices[first + 2u]) + draws[slot * 5u + 3u];
    let kind = objects[object * 16u + 9u];
    // the code in the normal's spare byte: 24 baked light, 26 a moving step
    let code = vec3<u32>(vertices[at.x * 5u + 3u], vertices[at.y * 5u + 3u], vertices[at.z * 5u + 3u]) >> vec3<u32>(24u);
    var variant = 0u;
    if ((p.folds & BAKED) != 0u && (kind & 255u) == 4u && all(code == vec3<u32>(24u))) { variant = 2u; }
    // Only what stands where its vertices say: no stress copy, no bits of a kind that move
    // (doors), no escalator, sea floor or lagoon.
    if ((p.folds & SEALED) != 0u && kind < 256u && kind != 9u && kind != 10u && kind != 13u && objects[object * 16u + 10u] == 0u
        && !(kind == 4u && any(code == vec3<u32>(26u))) && sealed(at)) {
        variant |= 1u;
    }
    return variant;
}

// `kind` with the surface its triangle's corners name in their colour's `alpha` and their
// normal's `spare` byte, where the three agree.
fn surface_of(kind: u32, alpha: vec3<u32>, spare: vec3<u32>) -> u32 {
    if (any(alpha != alpha.xxx)) { return kind; }
    if (kind == 6u && alpha.x < SURFACES) { return kind | ((alpha.x + 1u) << 24u); }
    if (kind == 1u && alpha.x == 255u) { return kind | (select(FULL, PLAIN, all(spare == vec3<u32>(0u))) << 24u); }
    return kind;
}

// The place in `table` of the shader for a triangle: its list, the object's kind
// and its material without the colour.
fn key_of(object: u32, triangle: u32) -> u32 {
    let slot = records[object].x;
    let region = slot / p.object_count;
    let kind = objects[object * 16u + 9u];
    var material = objects[object * 16u + 11u];
    if ((kind & 255u) == 5u) {
        // (draw.wgsl `vs`) a kit vertex's alpha counts on from the object's
        // material; the triangle takes its first vertex's.
        let at = indices[draws[slot * 5u + 2u] + triangle * 3u] + draws[slot * 5u + 3u];
        material += vertices[at * 5u + 4u] >> 24u;
    }
    let list = p.classes[region >> 2u][region & 3u];
    let class_ = material_class[min(material, p.records - 1u) * 4u + variant_of(object, slot, triangle)];
    var named = kind;
    if (p.surfaces != 0u && (kind == 6u || kind == 1u)) {
        let first = draws[slot * 5u + 2u] + triangle * 3u;
        let base = draws[slot * 5u + 3u];
        // (a vertex's fourth word is its normal, the fifth its colour)
        let at = (vec3<u32>(indices[first], indices[first + 1u], indices[first + 2u]) + base) * 5u;
        named = surface_of(kind,
            vec3<u32>(vertices[at.x + 4u], vertices[at.y + 4u], vertices[at.z + 4u]) >> vec3<u32>(24u),
            vec3<u32>(vertices[at.x + 3u], vertices[at.y + 3u], vertices[at.z + 3u]) >> vec3<u32>(24u));
    }
    var known = kind_class(named);
    if (known == 0u) {
        atomicStore(&state.unknown, named + 1u);
        // (a surface that has no class yet: its object's)
        known = kind_class(kind);
    }
    return (list * KINDS + known) * p.materials + class_;
}

// A pixel of a kind that has no class, by the object's own kind word.
fn count_loose(object: u32) {
    let kind = objects[object * 16u + 9u];
    let slot = (kind * 2654435761u) >> 28u;
    atomicStore(&state.loose_kind[slot % LOOSE], kind + 1u);
    atomicAdd(&state.loose[slot % LOOSE], 1u);
}

var<workgroup> found: array<vec2<u32>, 64>;
var<workgroup> found_count: atomic<u32>;
var<workgroup> found_at: u32;
var<workgroup> bin_count: array<atomic<u32>, 64>;
var<workgroup> bin_at: array<u32, 64>;

@compute @workgroup_size(8, 8)
fn mark(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    if (id.x < p.width && id.y < p.height) {
        let at = vec2<i32>(id.xy);
        let face = textureLoad(ids, at, 0).xy;
        if (face.x != 0u) {
            // A pixel leaves the triangle to its left or upper neighbour if that
            // shows it too: the first of them has neither.
            var fresh = (id.x == 0u || any(textureLoad(ids, at - vec2<i32>(1, 0), 0).xy != face))
                && (id.y == 0u || any(textureLoad(ids, at - vec2<i32>(0, 1), 0).xy != face));
            let object = face.x - 1u;
            if (fresh) {
                let first = records[object].y;
                if (first != NO_MARKS) {
                    let bit = 1u << (face.y & 31u);
                    fresh = (atomicOr(&marks[first + (face.y >> 5u)], bit) & bit) == 0u;
                }
            }
            let sample = k == (state.frame & 63u);
            if (fresh || sample) {
                let key = key_of(object, face.y);
                if (sample) {
                    atomicAdd(&seen[key], 1u);
                    // (no class: kind class 0 of its list)
                    if ((key / p.materials) % KINDS == 0u) { count_loose(object); }
                }
                if (fresh) {
                    let bin = table[key];
                    found[atomicAdd(&found_count, 1u)] = vec2<u32>(object | (bin << BIN_SHIFT), face.y);
                    atomicAdd(&bin_count[bin], 1u);
                }
            }
        }
    }
    workgroupBarrier();
    let n = atomicLoad(&found_count);
    if (k == 0u && n > 0u) { found_at = atomicAdd(&state.total, n); }
    let mine = atomicLoad(&bin_count[k]);
    if (mine > 0u) { atomicAdd(&state.count[k], mine); }
    workgroupBarrier();
    if (k < n) { faces[found_at + k] = found[k]; }
}

@compute @workgroup_size(1)
fn args() {
    var at = 0u;
    for (var b = 0u; b < BINS; b++) {
        let n = atomicLoad(&state.count[b]);
        state.first[b] = at;
        commands[b * 4u] = 3u * n;
        commands[b * 4u + 1u] = 1u;
        commands[b * 4u + 2u] = 3u * at;
        commands[b * 4u + 3u] = 0u;
        at += n;
    }
    commands[BINS * 4u] = (at + 63u) / 64u;
    commands[BINS * 4u + 1u] = 1u;
    commands[BINS * 4u + 2u] = 1u;
    state.frame++;
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    let live = id.x < atomicLoad(&state.total);
    var face = vec2<u32>(0u);
    var rank = 0u;
    if (live) {
        face = faces[id.x];
        rank = atomicAdd(&bin_count[face.x >> BIN_SHIFT], 1u);
    }
    workgroupBarrier();
    let n = atomicLoad(&bin_count[k]);
    if (n > 0u) { bin_at[k] = state.first[k] + atomicAdd(&state.next[k], n); }
    workgroupBarrier();
    if (live) {
        let slot = records[face.x & OBJECT].x;
        entries[bin_at[face.x >> BIN_SHIFT] + rank] =
            vec4<u32>(face, draws[slot * 5u + 2u] + 3u * face.y, draws[slot * 5u + 3u]);
    }
}
