// (`--local-light-updates`, radiance_holes.rs) The probes the motion guard revoked (state -1) hold
// nothing until they are traced, and only the card knows which they are. After the guard and
// before the trace, this counts them and writes them over the last `reserve` entries of the
// frame's update list, finest grid first. The counts of that list are the processor's.
struct Grids {
    // (cells x, y, z, first probe) a level
    level: array<vec4<u32>, 3>,
}
struct Probe {
    published: vec4<f32>,
// sf:DYNAMIC_LIGHTING+
    queued: vec4<f32>,
// sf:end
}
struct Found {
    count: atomic<u32>,
    // entries of the update list this frame may give to revoked probes, and the first of them
    reserve: u32,
    first: u32,
    frame: u32,
}
@group(0) @binding(0) var<uniform> grids: Grids;
@group(0) @binding(1) var<storage, read> probes: array<Probe>;
@group(0) @binding(2) var<storage, read_write> list: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> found: Found;

fn take(level: u32, t: u32) {
    let dims = grids.level[level];
    if (t >= dims.x * dims.y * dims.z || probes[dims.w + t].published.w != -1.) {
        return;
    }
    let n = atomicAdd(&found.count, 1u);
    if (n < found.reserve) {
        list[found.first + n] = vec4<u32>(level, t % dims.x, (t / dims.x) % dims.y, t / (dims.x * dims.y));
    }
}
@compute @workgroup_size(64)
fn holes_near(@builtin(global_invocation_id) id: vec3<u32>) { take(0u, id.x); }
@compute @workgroup_size(64)
fn holes_middle(@builtin(global_invocation_id) id: vec3<u32>) { take(1u, id.x); }
@compute @workgroup_size(64)
fn holes_far(@builtin(global_invocation_id) id: vec3<u32>) { take(2u, id.x); }
