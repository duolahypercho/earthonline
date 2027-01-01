// One workgroup owns one visibility slot. All original commands remain
// immutable for the camera material resolve, overlays and pass replay.
@group(0) @binding(2) var<uniform> frame: Frame;
@group(0) @binding(3) var<uniform> look: Look;
@group(0) @binding(4) var<storage, read> vertices: array<u32>;
@group(0) @binding(5) var<storage, read> indices: array<u32>;
@group(0) @binding(6) var<storage, read> draws: array<u32>;
@group(0) @binding(7) var<storage, read> owners: array<vec4u>;
@group(0) @binding(8) var<storage, read> objects: array<Object>;
@group(0) @binding(9) var<storage, read_write> hardware: array<u32>;
@group(0) @binding(10) var<storage, read_write> feedback: array<atomic<u32>>;

fn tiny_project(o: Object, address: u32, slot: u32) -> vec4f {
    if (address >= arrayLength(&indices)) { return vec4f(-1.); }
    let raw = indices[address];
    let vertex = raw + bitcast<u32>(o.base_vertex);
    // Reject signed relocation underflow and positive wrap before the
    // five-word address calculation. A wrapped result can look in range.
    if ((o.base_vertex < 0 && vertex > raw) || (o.base_vertex >= 0 && vertex < raw) ||
        vertex >= arrayLength(&vertices) / 5u) { return vec4f(-1.); }
    let i = vertex * 5u;
    // Match both esc_move branches in the city vertex shader, including
    // a single animated corner in an otherwise rigid draw.
    let tag = vertices[i + 3u] >> 24u;
    if ((o.kind == 4u && tag == 26u) || (o.kind == 9u && tag == LANDMARK_STEP_TAG)) {
        return vec4f(-1.);
    }
    let pos = bitcast<vec3f>(vec3u(vertices[i], vertices[i+1u], vertices[i+2u]));
    let origin = round((o.min + o.max) * 50.);
    if (!all(abs(origin) < vec3f(2147483648.))) { return vec4f(-1.); }
    let center = vec3i(origin);
    let h = zstab_hash(bitcast<u32>(center.x), bitcast<u32>(center.y), bitcast<u32>(center.z),
                       (o.material << 8u) ^ o.kind);
    // The default rank/slot in the city vertex shader belongs to opaque
    // buildings, rigid models, kit and rigid shadow-casting landmarks.
    // Kind 10 has different stabilization and can drift in the vertex shader.
    let clip = zstab_project(pos, frame.view_proj, look.view_proj_rel,
        frame.cam_pos.xyz, frame.copy_step.z > .5, 5u, 1u + h % 31u);
    if (!(clip.w > 0. && clip.z > 0. && clip.z < clip.w && all(abs(clip.xy) < vec2f(clip.w)))) {
        return vec4f(-1.);
    }
    let ndc = clip.xyz / clip.w;
    let p = (ndc.xy * vec2f(.5, -.5) + .5) * vec2f(vis_size.xy);
    return vec4f(p, ndc.z, bitcast<f32>(slot));
}

// Hardware viewport rounding can differ on shared edges. Keep any
// potentially ambiguous center and all interpolated depth on hardware.
// A varying-depth triangle can leave hardware only if every candidate
// sample is definitely outside at least one of its oriented edges.
fn tiny_safe(a: vec4f, b: vec4f, c: vec4f) -> bool {
    if (min(a.z, min(b.z, c.z)) <= 0.) { return false; }
    let lower = min(a.xy, min(b.xy, c.xy));
    let upper = max(a.xy, max(b.xy, c.xy));
    if (any(upper - lower > vec2f(15.))) { return false; }
    let lo = vec2i(ceil(lower - .53125));
    let hi = vec2i(floor(upper - .46875));
    if (any(hi < lo)) { return true; }
    let flat_depth = a.z == b.z && a.z == c.z;
    let pp = array<vec2i,3>(vec2i(round(a.xy*256.)),vec2i(round(b.xy*256.)),vec2i(round(c.xy*256.)));
    let area = edge(pp[0], pp[1], pp[2]);
    if (area == 0) { return false; }
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let sample = vec2i(x,y)*256 + 128;
            var outside = false;
            for (var k = 0u; k < 3u; k++) {
                let p = pp[k];
                let q = pp[(k+1u)%3u];
                // Write the edge as cross(p-s,q-s). Independent rounding
                // of both endpoints by up to eight grid units contributes
                // two linear terms and a cross term bounded by 2*8*8.
                let span = abs(sample-p) + abs(sample-q);
                let e = edge(p,q,sample);
                if (abs(e) <= 8*(span.x + span.y + 16)) { return false; }
                outside = outside || ((e > 0) != (area > 0));
            }
            if (!flat_depth && !outside) { return false; }
        }
    }
    return true;
}

// Retain through the last unsafe triangle. Shortening only the tail keeps
// every hardware primitive ID and all original vertex/index addresses.
var<workgroup> hardware_prefix: atomic<u32>;

@compute @workgroup_size(128)
fn hybrid_slot(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let slot = group.x;
    let offset = vis_size.z + 5u*slot;
    let count = draws[offset];
    let first = draws[offset + 2u];
    let valid = count > 0u && count <= 384u && count % 3u == 0u &&
        draws[offset + 1u] == 1u && draws[offset + 4u] == slot &&
        first <= arrayLength(&indices) && count <= arrayLength(&indices) - first;
    var a = vec4f(0.);
    var b = a;
    var c = a;
    if (valid && lane < count / 3u) {
        // Cutouts need the hardware fragment's texture derivatives.
        // Check the owner before loading the scene record it names.
        if (slot < arrayLength(&owners)) {
            let owner = owners[slot];
            if ((owner.w & 0x80000000u) == 0u && owner.x < arrayLength(&objects)) {
                let o = objects[owner.x];
                if (o.copy == 0u && (o.kind == 0u || o.kind == 4u || o.kind == 5u || o.kind == 9u) &&
                    draws[offset + 3u] == bitcast<u32>(o.base_vertex)) {
                    let at = first + lane*3u;
                    a = tiny_project(o, at, slot);
                    b = tiny_project(o, at+1u, slot);
                    c = tiny_project(o, at+2u, slot);
                }
            }
        }
        // A failed guard leaves a zero depth, which is never tiny-safe.
        if (!tiny_safe(a,b,c)) { atomicMax(&hardware_prefix, lane + 1u); }
    }
    workgroupBarrier();
    let retained = select(count, 3u * atomicLoad(&hardware_prefix), valid);
    if (lane == 0u) {
        if (slot == 0u && FIRST_PASS) { atomicAdd(&feedback[vis_size.w + 3u], 1u); }
        let dest = slot * 5u;
        hardware[dest] = retained;
        for (var k = 1u; k < 5u; k++) { hardware[dest+k] = draws[offset+k]; }
        if (valid && FIRST_PASS) {
            if (count > retained) { atomicAdd(&feedback[vis_size.w], (count - retained) / 3u); }
            if (retained > 0u) { atomicAdd(&feedback[vis_size.w + 1u], retained / 3u); }
        }
    }
    if (valid && lane >= retained / 3u && lane < count / 3u && a.z == b.z && a.z == c.z) {
        emit_tiny(a,b,c,lane);
    }
}
