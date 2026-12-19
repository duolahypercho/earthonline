// Native brick visibility. Run after ordinary prop uploads and both pose
// matrices are available, before either prop view emits draw commands.
// Depth, tie and resolve are separate dispatches on 32-bit storage atomics.
// Not a depth reconstruction: the winner retains the exact traversal cell.
struct BrickSite {
    scale: vec3f,
    phase: u32,         // camera normal sample, independent of the page stamp
}
struct BrickViewParams {
    clip: mat4x4f,       // deformed local metres to the active clip space
    eye: vec4f,         // ray origin, w = orthographic
    center: vec4f,      // perspective direction or ortho origin, at NDC 0
    right: vec4f,
    up: vec4f,
    step: vec4f,        // tmin, tmax, focal length in pixels, voxel pitch
    viewport: vec4u,    // active viewport width, height, target index, point limit
    rect: vec4u,        // min xy, extent xy
    source: vec4u,      // schedule, attribute permutation, samplers, mapped PBR
    range: vec4u,       // brick count, run count, attribute count, bone count
    storage: vec4u,     // current pose, output points, runs, page pool
    stamp: vec4u,       // frame, deformation key (low, high each)
    instance: vec4u,    // high water, model, largest scale (bits), projection OK
    translation: vec4f, // world metres, yaw
    site: BrickSite,
    sphere: vec4f,      // relative to eye, world radius
    forward: vec4f,     // world camera axis and pixel tolerance
}
struct BrickInstance {
    pos: vec3f, yaw: f32,
    scale: vec3f, model: u32,
    other: vec4u,
}
@group(0) @binding(0) var<uniform> bv: BrickViewParams;
@group(0) @binding(1) var<storage, read> geo: array<u32>;
@group(0) @binding(2) var<storage, read_write> posed: array<u32>;
@group(0) @binding(3) var<storage, read_write> bins: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> totals: array<atomic<u32>,16>;
@group(0) @binding(5) var<storage, read> placed: array<BrickInstance>;

fn fail_cut() {
    atomicStore(&totals[15], 1u);
}

// Only a unique live upload can take over its own draw. Streaming can
// invalidate an instance between the site being chosen and the next cull.
@compute @workgroup_size(64)
fn locate(@builtin(global_invocation_id) tid: vec3u) {
    let i = tid.x;
    if (i >= bv.instance.x) { return; }
    let obj = placed[i];
    if (obj.model != bv.instance.y) { return; }
    if (any(obj.pos != bv.translation.xyz) || obj.yaw != bv.translation.w
        || any(obj.scale != bv.site.scale)) { fail_cut(); return; }
    let scales = projected_edge_scales(bv.sphere.xyz, bv.sphere.w, bv.forward.xyz, bv.step.x);
    // At equality the source selects the children. The full assembly is the
    // fine child of this cut. A page miss never becomes an empty proxy.
    let refine = nanite_cut(scales, bv.step.z / bv.forward.w,
                            bv.step.w * bitcast<f32>(bv.instance.z), 0.);
    if (!refine && bv.instance.w == 0u) { return; }
    let marker = (i + 1u) | select(0u, 0x80000000u, refine);
    if (atomicExchange(&totals[14], marker) != 0u) { fail_cut(); }
}

fn u4(i: u32) -> vec4u {
    return vec4u(geo[i], geo[i+1u], geo[i+2u], geo[i+3u]);
}
fn f4(i: u32) -> vec4f { return bitcast<vec4f>(u4(i)); }
fn pose_row(i: u32) -> vec4f {
    return bitcast<vec4f>(vec4u(posed[i], posed[i+1u], posed[i+2u], posed[i+3u]));
}
fn brick_pose(bone: u32) -> FigVoxPose {
    let i = bv.storage.x + 12u * bone;
    return FigVoxPose(pose_row(i), pose_row(i+4u), pose_row(i+8u));
}

struct Block {
    valid: bool,
    record: vec4u,    // scene, material, resident start word, brick count
    links: vec4u,     // role, chunk first, attribute base, count
    packed: FigVoxBlock,
    bits: vec2u,
    now: FigVoxPose,
    inverse: mat3x3f,
}
fn block_at(id: vec2u) -> Block {
    var b: Block;
    if (id.x >= bv.range.y) { return b; }
    let run = bv.storage.z + id.x * 16u;
    b.record = u4(run);
    b.links = u4(run+4u);
    let stamp = u4(run+8u);
    let owner = u4(run+12u);
    if (any(stamp != bv.stamp) || id.y >= b.record.w || b.record.w > 128u
        || owner.x != id.x || (owner.z | owner.w) == 0u) { return b; }
    // The physical slot tag travels with the upload. Validate the entire
    // run before reading even the first word of a potentially reused slot.
    let slots = geo[bv.storage.z - 2u];
    let stride = geo[bv.storage.z - 1u];
    if (stride == 0u) { return b; }
    let slot = b.record.z / stride;
    let offset = b.record.z % stride;
    if (slot >= slots || 5u * b.record.w > stride - offset) { return b; }
    let tag = u4(bv.storage.z + 16u * bv.range.y + 4u * slot);
    if (any(tag != vec4u(owner.y, stride, owner.zw))) { return b; }
    let a = bv.storage.w + b.record.z + id.y * 5u;
    let w = u4(a);
    b.bits = w.xy;
    b.packed = fig_vox_block(w, geo[a+4u]);
    if (b.packed.bone >= bv.range.w) { return b; }
    b.now = brick_pose(b.packed.bone);
    let cof = fig_vox_cofactors(b.now);
    let det = dot(b.now.row0.xyz, cof[0]);
    if (!(abs(det) > 1.e-12 && abs(det) < 3.4e38)) { return b; }
    b.inverse = cof * (1. / det);
    b.valid = true;
    return b;
}

fn ndc_pixel(p: vec2u) -> vec2f {
    return (vec2f(p)+vec2f(.5)) * vec2f(2.,-2.) / vec2f(bv.viewport.xy) + vec2f(-1.,1.);
}
fn pixel_ndc(ndc: vec2f) -> vec2f {
    return (ndc * vec2f(.5,-.5) + vec2f(.5)) * vec2f(bv.viewport.xy);
}
struct BrickSample {
    point: vec3f,
    to_eye: vec3f,
    time: f32,
    z: f32,
    cell: u32,
}
fn brick_intersection(b: Block, pixel: vec2u) -> BrickSample {
    let xy = ndc_pixel(pixel);
    let q = bv.center.xyz + bv.right.xyz * xy.x + bv.up.xyz * xy.y;
    let ortho = bv.eye.w != 0.;
    let start = select(bv.eye.xyz, q, ortho);
    let delta = select(q, bv.eye.xyz, ortho);
    let translation = vec3f(b.now.row0.w,b.now.row1.w,b.now.row2.w);
    let pitch = bv.step.w;
    let ro = b.inverse * (start - translation) / pitch - vec3f(b.packed.start);
    let rd = b.inverse * delta / pitch;
    let base = select(bv.center.xyz, bv.eye.xyz, ortho) / pitch;
    let hit = checked_brick_hit(ro, rd, base, bv.step.xy, b.packed.maximum + vec3u(1u), b.bits);
    let p = start + delta * hit.time;
    let projected = bv.clip * vec4f(p,1.);
    let z = projected.z / projected.w;
    return BrickSample(p,-delta,hit.time,z,hit.voxel);
}

fn selected() -> bool {
    let tag = atomicLoad(&totals[14]);
    return tag != 0u && (tag & 0x80000000u) == 0u && atomicLoad(&totals[15]) == 0u;
}
fn bin_at(p: vec2u) -> u32 {
    let ij = p - bv.rect.xy;
    return 2u * (ij.x + bv.rect.z * ij.y);
}

// One workgroup per selected brick. Projection is conservative and the
// traversal, rather than the projected bounds, owns pixel coverage.
fn brick_reduce(which: u32, lane: u32, second: bool) {
    if (!selected() || which >= bv.range.x) { return; }
    let pair = bv.source.x + 2u * which;
    let id = vec2u(geo[pair],geo[pair+1u]);
    let b = block_at(id);
    if (!b.valid) { fail_cut(); return; }
    var lo = vec2f(bv.viewport.xy);
    var hi = vec2f(0.);
    for (var corner = 0u; corner < 8u; corner++) {
        let side = vec3u(corner,corner>>1u,corner>>2u) & vec3u(1u);
        let grid = b.packed.start + vec3i(side * (b.packed.maximum + vec3u(1u)));
        let clip = bv.clip * vec4f(fig_vox_apply(b.now, vec3f(grid) * bv.step.w),1.);
        if (!(clip.w > 0.)) { fail_cut(); return; }
        let px = pixel_ndc(clip.xy / clip.w);
        lo = min(lo,px);
        hi = max(hi,px);
    }
    let a = max(bv.rect.xy, vec2u(max(vec2f(0.),floor(lo)-vec2f(1.))));
    let z = min(bv.rect.xy + bv.rect.zw,vec2u(max(vec2f(0.),ceil(hi)+vec2f(1.))));
    if (any(a >= z)) { return; }
    let size = z - a;
    for (var i = lane; i < size.x * size.y; i += 32u) {
        let pixel = a + vec2u(i % size.x, i / size.x);
        let s = brick_intersection(b,pixel);
        if (s.cell >= 64u || !(s.z >= 0. && s.z <= 1.)) { continue; }
        let v = nanite_visibility_pixel(id.x, id.y, select(s.z,1.-s.z,bv.viewport.z == 1u));
        let dst = bin_at(pixel);
        if (second) {
            // The low six bits are private to this reduction. External
            // visibility stays the native pair (slot/primitive, depth).
            if (atomicLoad(&bins[dst]) == v.y) {
                atomicMax(&bins[dst+1u], (v.x << 6u) | s.cell);
            }
        } else {
            atomicMax(&bins[dst], v.y);
        }
    }
}

@compute @workgroup_size(32)
fn nearest(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    brick_reduce(group.x,lane,false);
}
@compute @workgroup_size(32)
fn choose(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    brick_reduce(group.x,lane,true);
}

fn put3(i: u32, v: vec3f) {
    posed[i] = bitcast<u32>(v.x);
    posed[i+1u] = bitcast<u32>(v.y);
    posed[i+2u] = bitcast<u32>(v.z);
}
fn put4(i: u32, v: vec4f) {
    put3(i,v.xyz);
    posed[i+3u] = bitcast<u32>(v.w);
}

@compute @workgroup_size(8,8)
fn resolve_brick(@builtin(global_invocation_id) tid: vec3u) {
    if (any(tid.xy >= bv.rect.zw) || !selected()) { return; }
    let pixel = bv.rect.xy + tid.xy;
    let src = bin_at(pixel);
    let winner = atomicLoad(&bins[src+1u]);
    if (winner == 0u) {
        if (atomicLoad(&bins[src]) != 0u) { fail_cut(); }
        return;
    }
    let vis = vec2u(winner >> 6u, atomicLoad(&bins[src]));
    let voxel = winner & 63u;
    let id = nanite_unpack_visibility(vis).xy;
    let b = block_at(id);
    if (!b.valid) { fail_cut(); return; }
    // Replay only the winning ray for its continuous midpoint, never floor
    // the reconstructed position to decide which material or joint won.
    let h = brick_intersection(b,pixel);
    let replay = nanite_visibility_pixel(id.x,id.y,select(h.z,1.-h.z,bv.viewport.z == 1u));
    if (h.cell != voxel || any(replay != vis)) { fail_cut(); return; }
    let old = brick_pose(bv.range.w + b.packed.bone);
    let addr = fig_vox_address_traced(b.packed,h.point,bv.step.w,b.now,old,voxel);
    let rank = addr.vertex_id - b.links.y;
    if (addr.valid == 0u || rank >= b.links.w || b.links.z + rank >= bv.range.z) {
        fail_cut(); return;
    }
    let parent = geo[bv.source.y + b.links.z + rank];
    if (parent >= bv.range.z) { fail_cut(); return; }
    let a = bv.source.z + parent * 12u;
    let sampled = FigVoxSample(u4(a),f4(a+4u),f4(a+8u));
    let surf = fig_vox_surface(sampled,b.now,h.to_eye);
    if (surf.valid == 0u || surf.local_material != b.links.x || surf.source_joint != b.packed.bone) {
        fail_cut(); return;
    }
    let m = bv.source.w + parent * 16u;
    let data = FigVoxMapped(f4(m), f4(m+4u), f4(m+8u), f4(m+12u));
    let footprint = select(h.time,1.,bv.viewport.z==1u) / bv.step.z;
    let mapped = fig_vox_mapped(data,b.now,footprint,fig_vox_density_scale(b.now) * bitcast<f32>(bv.instance.z));
    if (!mapped.valid) { fail_cut(); return; }
    let index = atomicAdd(&totals[12u+bv.viewport.z],1u);
    if (index >= bv.viewport.w) { fail_cut(); return; }
    let dst = bv.storage.y + 32u * index;
    let half_extent = vec2f(2.) / vec2f(bv.viewport.xy);
    put3(dst,vec3f(ndc_pixel(pixel),h.z));
    posed[dst+3u] = b.record.y;
    posed[dst+4u] = bitcast<u32>(half_extent.x);
    posed[dst+5u] = bitcast<u32>(half_extent.y);
    put3(dst+6u,h.point);
    put3(dst+9u,addr.previous);
    var normal = mapped.normal;
    var tangent = mapped.tangent;
    if (FIG_VISIBLE_NORMALS && bv.viewport.z == 0u) {
        // Keep the original side for the shared prop material's winding
        // test. The visible normal is already eye-facing. A grazing or
        // degenerate sample keeps both axes of the original mapped frame.
        let basis = fig_vox_visible_scaled(sampled,surf,mapped,b.now,h.to_eye,bv.site.scale,pixel,bv.site.phase);
        if (basis.valid == 1u && dot(basis.normal,h.to_eye) > 0.) {
            normal = select(-basis.normal,basis.normal,dot(mapped.normal,h.to_eye) >= 0.);
            tangent = basis.tangent;
        }
    }
    put3(dst+12u,normal);
    put4(dst+15u,tangent);
    put4(dst+19u,mapped.tint);
    put3(dst+23u,vec3f(mapped.uv,mapped.dx.x));
    posed[dst+26u] = vis.x;
    posed[dst+27u] = vis.y;
    posed[dst+28u] = voxel;
    posed[dst+29u] = parent;
    posed[dst+30u] = b.record.x;
    posed[dst+31u] = bitcast<u32>(surf.coverage);
}
