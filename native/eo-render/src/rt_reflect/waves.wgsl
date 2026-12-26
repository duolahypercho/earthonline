// (`--reflect-waves`; waves.rs) An opaque receiver's reflection ray between the
// kernel that traces it and the one that lights it: what it met, and its
// direction with the inverse pdf.
struct RwRay { rec: RtHitRecord, dir: vec4f }
// Receivers (x | y << 16) whose ray hit something, from the front, and whose
// ray met nothing, from the back. A ray lies at its receiver's place.
struct RwList { hits: atomic<u32>, misses: atomic<u32>, rest: atomic<u32>, items: array<u32> }
@group(2) @binding(22) var<storage, read_write> rw_list: RwList;
@group(2) @binding(24) var<storage, read_write> rw_rays: array<RwRay>;
@group(2) @binding(25) var<storage, read_write> rw_matrices: array<RtHitMatrix>;
// The receivers left to the one kernel: water, lakes and glass.
@group(2) @binding(26) var<storage, read_write> rw_rest: array<u32>;

fn rw_receiver(item: u32) -> vec3u { return vec3u(item & 0xffffu, item >> 16u, 0u); }
// wave:rays
// The groups of the hits, of the misses and of the rest.
@group(2) @binding(23) var<storage, read_write> rw_groups: array<atomic<u32>, 9>;

fn rw_leave(pixel: vec2u) {
    let i = atomicAdd(&rw_list.rest, 1u);
    rw_rest[i] = pixel.x | (pixel.y << 16u);
    if (i % 64u == 0u) { atomicAdd(&rw_groups[6], 1u); }
}

// The sea is a plane that the shading finds, not the structure.
fn rw_sea(o: vec3f, d: vec3f, t: f32) -> bool {
    return rt_water.sea.y > .5 && o.y > rt_water.sea.x && d.y < 0. && (rt_water.sea.x - o.y) / d.y < t * 1.001 + .01;
}

fn rw_keep(pixel: vec2u, o: vec3f, d: vec3f, reach: f32, dir: vec4f) {
    let h = rt_hit_trace(o, d, 0.0, reach);
    let item = pixel.x | (pixel.y << 16u);
    if (h.kind == RAY_QUERY_INTERSECTION_NONE && !rw_sea(o, d, reach)) {
        let i = atomicAdd(&rw_list.misses, 1u);
        let at = arrayLength(&rw_list.items) - 1u - i;
        rw_list.items[at] = item;
        rw_rays[at].dir = dir;
        if (i % 64u == 0u) { atomicAdd(&rw_groups[3], 1u); }
        return;
    }
    let i = atomicAdd(&rw_list.hits, 1u);
    let r = rt_hit_store(h);
    rw_list.items[i] = item;
    rw_rays[i] = RwRay(r, dir);
    if (rt_hit_moving(r)) { rw_matrices[i] = rt_hit_matrix(h); }
    if (i % 64u == 0u) { atomicAdd(&rw_groups[0], 1u); }
}
// wave:light
fn rw_kept(at: u32) -> RayIntersection { return rt_hit_stored(rw_rays[at].rec, rw_matrices[at]); }

// A miss as `rt_hit_ex` returns it.
fn rw_missed(reach: f32) -> RtHit {
    var h: RtHit;
    h.t = reach;
    h.n = vec3f(0., 1., 0.);
    return h;
}
