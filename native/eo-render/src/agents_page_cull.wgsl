// (`--posed-page-cull`) Each virtual sun page's own list of the people casting
// into cascade 0. A person is left out only when the ball that holds every
// vertex of every frame of their clips (agents_page_cull.rs) misses the page.
// Every other agent, and a person in a cabin, on a saddle or mounting one, or
// with an unregistered live palette, is drawn into every page as before.
// Registered continuous poses replace the model and leaf balls together.
// The top count bit marks meshes whose bounds follow live palette uploads.
const PA_LIVE: u32 = 0x80000000u;

struct PaParams {
    // page slots drawn (bits), meshes per list, words of the cull's lists, mesh headers
    pages: u32,
    meshes: u32,
    words: u32,
    headers: u32,
}
struct PaAgent {
    pos: vec3<f32>,
    model: u32,
    rot: vec4<f32>,
    color: u32,
    flags: u32,
    anim: f32,
    steer: f32,
    speed: f32,
    scale: f32,
    clip_phase: f32,
    clip: u32,
}
struct PaView {
    vp: mat4x4<f32>,
    pad: array<vec4<f32>, 12>,
}

@group(0) @binding(0) var<uniform> pa: PaParams;
@group(0) @binding(1) var<storage, read> pa_agents: array<PaAgent>;
// per model: the ball's height in the model's frame, its radius (0: not bounded)
@group(0) @binding(2) var<storage, read> pa_balls: array<vec2u>;
@group(0) @binding(3) var<storage, read> pa_cmds: array<u32>;
// the cull's lists, and past them each page's
@group(0) @binding(4) var<storage, read_write> pa_visible: array<u32>;
@group(0) @binding(5) var<uniform> pa_views: array<PaView, 11>;
@group(0) @binding(6) var<storage, read_write> pa_out_cmds: array<u32>;
// Camera observables, virtual sun counts, then the optional skin requests
// and immutable-for-this-frame page table. Both views share the binding.
@group(0) @binding(7) var<storage, read_write> pa_counts: array<atomic<u32>>;

// BEGIN INDEX PAGES
// Each indirect command still issues exactly once. A missing word anywhere
// in its section run keeps the entire original span. A base vertex or pose
// mismatch cannot generate a request for unrelated geometry.
fn pa_geometry(mesh: u32, meshes: u32, headers: u32, first: u32, count: u32, base: u32,
               begin: u32, end: u32, channel: u32, fallback: bool) -> u32 {
    let original = first + begin;
    let words = arrayLength(&pa_counts);
    if (words <= 32u || begin >= end || end > count || headers == 0u) { return original; }
    let descriptor = 32u + meshes * 8u + mesh;
    if (descriptor >= words - 2u) { return original; }
    let pages = atomicLoad(&pa_counts[descriptor]);
    if (pages == 0u) { return original; }
    let h = headers + 3u * mesh;
    if (fallback || h + 2u >= arrayLength(&pa_balls) ||
        any(pa_balls[h] != vec2u(first, count)) || pa_balls[h + 1u].x != base) {
        atomicAdd(&pa_counts[8u + channel], 1u);
        return original;
    }
    let row = 32u + mesh * 8u + channel * 4u;
    atomicMax(&pa_counts[row], count - begin);
    atomicMax(&pa_counts[row + 1u], end);
    atomicStore(&pa_counts[7], atomicLoad(&pa_counts[words - 1u]));
    let stride = atomicLoad(&pa_counts[words - 2u]);
    if (stride == 0u) { return original; }
    let lo = begin / stride;
    let hi = (end - 1u) / stride;
    if (pages >= words - 2u || hi >= words - 2u - pages) { return original; }
    let address = atomicLoad(&pa_counts[pages + lo]);
    var ready = address != 0u;
    for (var i = lo + 1u; i <= hi && ready; i++) {
        ready = atomicLoad(&pa_counts[pages + i]) == address + (i - lo) * stride;
    }
    if (!ready) {
        atomicAdd(&pa_counts[row + 3u], 1u);
        return original;
    }
    atomicAdd(&pa_counts[row + 2u], 1u);
    return address + begin % stride;
}

// END INDEX PAGES
// Whether a ball meets the page. `row_x` and `row_y` are the page matrix's first
// two rows.
fn pa_meets(center: vec3<f32>, radius: f32, row_x: vec4<f32>, row_y: vec4<f32>) -> bool {
    let p = vec2<f32>(dot(row_x.xyz, center) + row_x.w, dot(row_y.xyz, center) + row_y.w);
    let r = radius * vec2<f32>(length(row_x.xyz), length(row_y.xyz));
    // (false for a non-finite value too: it is kept)
    return !(abs(p.x) > 1.001 + r.x) && !(abs(p.y) > 1.001 + r.y);
}

// The ball of a person in the world: centre and radius. A radius of 0: not
// bounded. A clip past the four plain ones poses by more than the baked frames.
fn pa_ball(a: PaAgent, ball: vec2<f32>) -> vec4<f32> {
    if (!(ball.y > 0.0) || a.clip >= 4u || !(abs(dot(a.rot, a.rot) - 1.) < 0.001)) {
        return vec4<f32>(0.0);
    }
    let v = vec3<f32>(0.0, ball.x * a.scale, 0.0);
    let t = 2.0 * cross(a.rot.xyz, v);
    let center = a.pos + v + a.rot.w * t + cross(a.rot.xyz, t);
    // 2 % and 5 cm of slack for rounding
    return vec4<f32>(center, ball.y * abs(a.scale) * 1.02 + 0.05);
}

// A sphere enclosing this leaf throughout every supported animation.
fn pa_leaf(a: PaAgent, leaf: u32) -> vec4f {
    let b = bitcast<vec4f>(vec4u(pa_balls[leaf], pa_balls[leaf+1u]));
    let v = b.xyz * a.scale;
    let t = 2. * cross(a.rot.xyz, v);
    let p = a.pos + v + a.rot.w * t + cross(a.rot.xyz, t);
    return vec4f(p, b.w * abs(a.scale) * 1.02 + 0.05);
}

// Restrict only the contiguous prefix and suffix outside this page.
// Interior gaps stay in the single shared indexed draw. Invalid headers,
// unusual poses and a ball wholly inside the page retain the original span.
fn pa_span(a: PaAgent, mesh: u32, first: u32, count: u32, base: u32,
           ball: vec4f, row_x: vec4f, row_y: vec4f) -> vec2u {
    let full = vec2u(0, count);
    if (pa.headers == 0u || !(ball.w > 0.) || a.clip >= 4u) { return full; }
    let h = pa.headers + mesh * 3u;
    let address = pa_balls[h + 1u];
    let raw = pa_balls[h + 2u];
    let range = vec2u(raw.x & ~PA_LIVE, raw.y);
    if (range.x == 0u || any(pa_balls[h] != vec2u(first, count)) || address.x != base) {
        return full;
    }
    let scale = vec2f(length(row_x.xyz), length(row_y.xyz));
    let center = vec2f(dot(row_x, vec4f(ball.xyz, 1.)), dot(row_y, vec4f(ball.xyz, 1.)));
    if (all(abs(center) + scale * ball.w < vec2f(1.))) { return full; }
    var begin = count;
    var end = 0u;
    for (var i = 0u; i < range.x; i++) {
        let b = pa_leaf(a, address.y + i * 2u);
        let q = vec2f(dot(row_x, vec4f(b.xyz, 1.)), dot(row_y, vec4f(b.xyz, 1.)));
        if (!any(abs(q) > vec2f(1.001) + scale * b.w)) {
            begin = min(begin, i * range.y);
            end = min(count, (i + 1u) * range.y);
        }
    }
    return vec2u(begin, end);
}

// One page's command of one mesh per thread. A list's order is kept.
@compute @workgroup_size(64)
fn pa_cull(@builtin(global_invocation_id) id: vec3<u32>) {
    let m = pa.meshes;
    let n = id.x;
    if (n >= m * 8u) {
        return;
    }
    let page = n / m;
    if ((pa.pages & (1u << page)) == 0u) {
        return;
    }
    // One byte of the VSM receipt marks every evaluated slot, including
    // those with no C0 commands. Words 0..9 belong to camera and skin
    // requests, word 15 precedes the page counts in 16..31.
    if (n % m == 0u) { atomicOr(&pa_counts[15], 1u << (16u + page)); }
    // cascade 0's commands are list 2
    let row = (2u * m + n % m) * 5u;
    let instances = pa_cmds[row + 1u];
    if (instances == 0u) {
        return;
    }
    let first = pa_cmds[row + 4u];
    let base = (page + 1u) * pa.words + first;
    let vp = pa_views[3u + page].vp;
    let row_x = vec4<f32>(vp[0].x, vp[1].x, vp[2].x, vp[3].x);
    let row_y = vec4<f32>(vp[0].y, vp[1].y, vp[2].y, vp[3].y);
    let first_index = pa_cmds[row + 2u];
    let count = pa_cmds[row];
    let vertex_base = pa_cmds[row + 3u];
    var begin = count;
    var end = 0u;
    var out = 0u;
    var sources = 0u;
    var fallback = false;
    for (var j = 0u; j < instances; j++) {
        let entry = pa_visible[first + j];
        let a = pa_agents[entry & 0x0fffffffu];
        var keep = true;
        var bounded = false;
        var span = vec2u(0u, count);
        if (a.model < select(arrayLength(&pa_balls), pa.headers, pa.headers != 0u)) {
            let ball = pa_ball(a, bitcast<vec2f>(pa_balls[a.model]));
            if (ball.w > 0.0) {
                bounded = true;
                sources |= 0x01000000u; // C0 supplied a bounded person
                keep = pa_meets(ball.xyz, ball.w, row_x, row_y);
                if (keep && pa.headers != 0u && (begin != 0u || end != count)) {
                    span = pa_span(a, n % m, first_index, count, vertex_base, ball, row_x, row_y);
                    keep = span.y > span.x;
                }
            }
        }
        if (keep) {
            // Only a supported person has a positive model sphere. A
            // vehicle or unsupported pose still casts via the full span.
            sources |= select(0x100u, 1u, bounded);
            fallback = fallback || !bounded;
            begin = min(begin, span.x);
            end = max(end, span.y);
            pa_visible[base + out] = entry;
            out++;
        }
    }
    if (count != 0u && sources != 0u) {
        atomicOr(&pa_counts[15], sources << page);
    }
    atomicAdd(&pa_counts[16u + page * 2u], out);
    atomicAdd(&pa_counts[16u + page * 2u + 1u], instances - out);
    let to = n * 5u;
    if (out == 0u) { begin = 0u; end = count; }
    pa_out_cmds[to] = end - begin;
    pa_out_cmds[to + 1u] = out;
    var start = first_index + begin;
    if (out != 0u) {
        start = pa_geometry(n % m, m, pa.headers, first_index, count, vertex_base, begin, end, 1u, fallback);
    }
    pa_out_cmds[to + 2u] = start;
    pa_out_cmds[to + 3u] = vertex_base;
    pa_out_cmds[to + 4u] = base;
}

// The camera and velocity draws share the first mesh list. The camera
// uniforms are the prefix of AgParams, uploaded from the jittered view.
// Shadow lists and ray geometry keep their own source ranges.
struct PaCamera {
    planes: array<vec4f, 6>,
    eye: vec4f,
    counts: vec4u,
}
@group(0) @binding(8) var<uniform> pa_camera: PaCamera;
@group(0) @binding(9) var<storage, read_write> pa_stats: array<atomic<u32>, 12>;

// xy is the retained source interval. z distinguishes a proven full
// interval from an unsupported pose or a stale indirect command.
fn pa_camera_span(a: PaAgent, mesh: u32, first: u32, count: u32, base: u32) -> vec3u {
    let full = vec3u(0u, count, 0u);
    let models = pa_camera.counts.w;
    if (a.model >= models) {
        return full;
    }
    let ball = pa_ball(a, bitcast<vec2f>(pa_balls[a.model]));
    if (!(ball.w > 0.)) { return full; }
    let h = models + mesh * 3u;
    let address = pa_balls[h + 1u];
    let raw = pa_balls[h + 2u];
    let range = vec2u(raw.x & ~PA_LIVE, raw.y);
    if (range.x == 0u || any(pa_balls[h] != vec2u(first, count)) || address.x != base) {
        return full;
    }
    var inside = true;
    for (var k = 0u; k < 6u; k++) {
        let plane = pa_camera.planes[k];
        if (dot(plane, vec4f(ball.xyz, 1.)) < ball.w * length(plane.xyz)) {
            inside = false;
        }
    }
    if (inside) { return vec3u(0u, count, 1u); }
    var begin = count;
    var end = 0u;
    for (var i = 0u; i < range.x; i++) {
        let b = pa_leaf(a, address.y + 2u * i);
        var keep = true;
        for (var k = 0u; k < 6u; k++) {
            let plane = pa_camera.planes[k];
            if (dot(plane, vec4f(b.xyz, 1.)) < -b.w * length(plane.xyz)) {
                keep = false;
                break;
            }
        }
        if (keep) {
            begin = min(begin, i * range.y);
            end = min(count, (i + 1u) * range.y);
        }
    }
    return vec3u(begin, end, 1u);
}

// One thread owns the whole instanced command. Union the visible spans
// across all poses. A single unsupported pose forces the full source.
@compute @workgroup_size(64)
fn pa_camera_cull(@builtin(global_invocation_id) id: vec3u) {
    let mesh = id.x;
    if (mesh >= pa_camera.counts.y) { return; }
    let h = pa_camera.counts.w + mesh * 3u;
    let raw = pa_balls[h + 2u].x;
    if ((raw & ~PA_LIVE) == 0u) { return; }
    let live = (raw & PA_LIVE) != 0u;
    let row = mesh * 5u;
    let count = pa_out_cmds[row];
    let instances = pa_out_cmds[row + 1u];
    let first = pa_out_cmds[row + 2u];
    let base = pa_out_cmds[row + 3u];
    let at = pa_out_cmds[row + 4u];
    if (count == 0u || instances == 0u) { return; }
    var begin = count;
    var end = 0u;
    var fallback = false;
    for (var i = 0u; i < instances; i++) {
        let slot = pa_visible[at + i] & 0x0fffffffu;
        if (slot >= pa_camera.counts.x) {
            fallback = true;
            begin = 0u;
            end = count;
            break;
        }
        let span = pa_camera_span(pa_agents[slot], mesh, first, count, base);
        fallback = span.z == 0u; // A fallback spans the whole draw and ends the search.
        begin = min(begin, span.x);
        end = max(end, span.y);
        // A second pose may still veto residency even after the full
        // span is covered. Off, preserve the original early exit.
        if (fallback || (begin == 0u && end == count && arrayLength(&pa_counts) <= 32u)) { break; }
    }
    atomicAdd(&pa_counts[0], 1u);
    atomicAdd(&pa_counts[1], instances);
    if (live) {
        atomicAdd(&pa_counts[4], 1u);
        if (fallback) { atomicAdd(&pa_counts[6], 1u); }
    }
    if (end == 0u) { begin = 0u; }
    let kept = end - begin;
    pa_out_cmds[row + 2u] = pa_geometry(mesh, pa_camera.counts.y, pa_camera.counts.w,
        first, count, base, begin, end, 0u, fallback);
    if (kept < count) {
        pa_out_cmds[row] = kept;
        let omitted = (count - kept) / 3u * instances;
        atomicSub(&pa_stats[1], omitted);
        atomicAdd(&pa_counts[2], 1u);
        atomicAdd(&pa_counts[3], omitted);
        if (live) { atomicAdd(&pa_counts[5], omitted); }
    }
}
