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
    let vertex = indices[address] + bitcast<u32>(o.base_vertex);
    if (vertex >= arrayLength(&vertices) / 5u) { return vec4f(-1.); }
    let i = vertex * 5u;
    if (o.kind == 4u && (vertices[i + 3u] >> 24u) == 26u) { return vec4f(-1.); }
    let pos = bitcast<vec3f>(vec3u(vertices[i], vertices[i+1u], vertices[i+2u]));
    let center = vec3i(round((o.min + o.max) * 50.));
    let h = zstab_hash(bitcast<u32>(center.x), bitcast<u32>(center.y), bitcast<u32>(center.z),
                       (o.material << 8u) ^ o.kind);
    // The default rank/slot in the city vertex shader belongs to opaque
    // buildings, rigid models and kit. Other kinds are hardware-only.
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
fn tiny_safe(a: vec4f, b: vec4f, c: vec4f) -> bool {
    if (min(a.z, min(b.z, c.z)) <= 0.) { return false; }
    let lower = min(a.xy, min(b.xy, c.xy));
    let upper = max(a.xy, max(b.xy, c.xy));
    if (any(upper - lower > vec2f(15.))) { return false; }
    let lo = vec2i(ceil(lower - .53125));
    let hi = vec2i(floor(upper - .46875));
    if (any(hi < lo)) { return true; }
    if (a.z != b.z || a.z != c.z) { return false; }
    let pp = array<vec2i,3>(vec2i(round(a.xy*256.)),vec2i(round(b.xy*256.)),vec2i(round(c.xy*256.)));
    if (edge(pp[0], pp[1], pp[2]) == 0) { return false; }
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let sample = vec2i(x,y)*256 + 128;
            for (var k = 0u; k < 3u; k++) {
                let p = pp[k];
                let q = pp[(k+1u)%3u];
                let span = abs(q-p) + abs(sample-p);
                if (abs(edge(p,q,sample)) <= 8*(span.x + span.y + 8)) { return false; }
            }
        }
    }
    return true;
}

var<workgroup> rejected: atomic<u32>;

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
        let owner = owners[slot].x;
        let o = objects[owner];
        // Cutouts need the hardware fragment's texture derivatives.
        if ((owners[slot].w & 0x80000000u) != 0u ||
            owner >= arrayLength(&objects) || o.copy != 0u ||
            !(o.kind == 0u || o.kind == 4u || o.kind == 5u) ||
            draws[offset + 3u] != bitcast<u32>(o.base_vertex)) {
            atomicOr(&rejected, 1u);
        } else {
            let at = first + lane*3u;
            a = tiny_project(o, at, slot);
            b = tiny_project(o, at+1u, slot);
            c = tiny_project(o, at+2u, slot);
            if (!tiny_safe(a,b,c)) { atomicOr(&rejected, 1u); }
        }
    }
    workgroupBarrier();
    let admitted = valid && atomicLoad(&rejected) == 0u;
    if (lane == 0u) {
        if (slot == 0u && FIRST_PASS) { atomicAdd(&feedback[vis_size.w + 3u], 1u); }
        let dest = slot * 5u;
        hardware[dest] = select(count, 0u, admitted);
        for (var k = 1u; k < 5u; k++) { hardware[dest+k] = draws[offset+k]; }
        if (valid && FIRST_PASS) { atomicAdd(&feedback[vis_size.w + select(1u, 0u, admitted)], count / 3u); }
    }
    if (admitted && lane < count / 3u) { emit_tiny(a,b,c,lane); }
}
