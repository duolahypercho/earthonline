// (`--rt-scene-match`) The nearest people and animals posed for the traced
// scene exactly as the raster poses them: after agents_types.wgsl and
// agents_common.wgsl (group 2: the agents' own data group), each invocation
// runs `ag_pose`, the function the colour, sun shadow and lamp shadow passes
// pose every agent vertex with, on one source vertex and writes the world-space
// result into its slot of the traced scene's dynamic pool (rt_scene.rs
// `rt_dyn`, the 20-byte `Vertex`: position, snorm8x4 normal, baked colour with
// its tag in byte 3). The same invocation copies one index of the body's mesh,
// shifted to the slot's first vertex. A slot's BLAS is rebuilt from the result
// in the same frame (rt_scene.rs `update_scene`), with an identity transform.

struct SkJob {
    // the agent index | the level of detail << 28 (the entry `ag_pose` takes)
    entry: u32,
    // the mesh's first agent vertex (absolute) and how many follow it
    src_first: u32,
    vcount: u32,
    // the mesh's index range in the agents' index buffer
    first_index: u32,
    index_count: u32,
    // what turns a raw index into a slot-local one (bitcast i32: base_vertex - src_first)
    index_shift: u32,
    // the first baked colour of this body's level of detail
    col_off: u32,
    // the slot's first vertex word and first index word in `rt_dyn`
    out_v: u32,
    out_i: u32,
    map_offset: u32,
    hero_base: u32,
    live: u32,
};

@group(0) @binding(0) var<storage, read> sk_jobs: array<SkJob>;
// eo-agents AgentVertex (8 words): position, normal (snorm8x4), uv, joints (u8x4), weights (unorm8x4), tag.
@group(0) @binding(1) var<storage, read> sk_vtx: array<u32>;
@group(0) @binding(2) var<storage, read> sk_idx: array<u32>;
@group(0) @binding(3) var<storage, read> sk_col: array<u32>;
struct SkPool {
    words: array<u32>, // sk:pool
}
@group(0) @binding(4) var<storage, read_write> sk_out: SkPool;

fn sk_baked_pose(job: SkJob, k: u32) -> AgPose {
    let w = (job.src_first + k) * 8u;
    let p = vec3<f32>(bitcast<f32>(sk_vtx[w]), bitcast<f32>(sk_vtx[w + 1u]), bitcast<f32>(sk_vtx[w + 2u]));
    let n = unpack4x8snorm(sk_vtx[w + 3u]).xyz;
    let jw = sk_vtx[w + 5u];
    let joints = vec4<u32>(jw & 255u, (jw >> 8u) & 255u, (jw >> 16u) & 255u, jw >> 24u);
    let weights = unpack4x8unorm(sk_vtx[w + 6u]);
    let pose = ag_pose(job.entry, p, n, joints, weights, sk_vtx[w + 7u]);
    return pose;
}

// BEGIN LIVE PORTRAIT
// HeroSkinnedVertex spans five vec4s. Read only world_thick and normal_root.
@group(0) @binding(5) var<storage, read> sk_hero: array<vec4<f32>>;

fn sk_live_pose(job: SkJob, k: u32) -> AgPose {
    if ((job.live & 1u) == 0u) {
        return sk_baked_pose(job, k);
    }
    // Fitted LOD1 retains LOD0 samples, including planted feet and morphs.
    let src = (job.hero_base + sk_col[job.map_offset + k]) * 5u;
    var pose: AgPose;
    pose.world = sk_hero[src].xyz;
    pose.normal = sk_hero[src + 1u].xyz;
    return pose;
}
// END LIVE PORTRAIT

// BEGIN CARD BOUNDS
// sk:constants
// Collect the positions already emitted by this job, including live
// palettes and fitted poses. An ordered unsigned float and its complement
// give both extrema via zero-initialized atomicMax, even west of the origin.
var<workgroup> sk_box: array<atomic<u32>, 7>;
fn sk_bound_point(world: vec3f) {
    for (var axis = 0u; axis < 3u; axis++) {
        let word = bitcast<u32>(world[axis]);
        if ((word & 0x7f800000u) == 0x7f800000u) {
            atomicMax(&sk_box[6], 1u);
        }
        let ordered = word ^ select(0x80000000u, 0xffffffffu, (word >> 31u) != 0u);
        atomicMax(&sk_box[axis], ~ordered);
        atomicMax(&sk_box[axis + 3u], ordered);
    }
}

fn sk_publish_bounds(job: SkJob, k: u32) {
    workgroupBarrier();
    let slot = job.live >> 1u;
    let at = slot * 8u;
    let lane = k % 64u;
    if (lane < 7u && k - lane < job.vcount) {
        atomicMax(&sk_out.spans[at + lane], atomicLoad(&sk_box[lane]));
    }
    if (k == 0u) {
        // Word three belongs to this skinned geometry only. Inactive or
        // unsupported slots keep the zero initialized by SkinLayout.
        sk_out.words[SK_FIRST_GEO + slot * 4u + 3u] = SK_CARD_START + at;
        atomicStore(&sk_out.spans[at + 7u], (job.entry & 0x0fffffffu) + 1u);
    }
}
// END CARD BOUNDS

@compute @workgroup_size(64)
fn rt_skin(@builtin(global_invocation_id) gid: vec3<u32>) {
    let job = sk_jobs[gid.y];
    let k = gid.x;
    if (k < job.vcount) {
        let pose = sk_live_pose(job, k);
        // sk:point
        let o = job.out_v + k * 5u;
        sk_out.words[o] = bitcast<u32>(pose.world.x);
        sk_out.words[o + 1u] = bitcast<u32>(pose.world.y);
        sk_out.words[o + 2u] = bitcast<u32>(pose.world.z);
        let l2 = dot(pose.normal, pose.normal);
        let nn = select(vec3<f32>(0.0, 1.0, 0.0), pose.normal * inverseSqrt(max(l2, 1e-20)), l2 > 1e-10);
        sk_out.words[o + 3u] = pack4x8snorm(vec4<f32>(nn, 0.0));
        sk_out.words[o + 4u] = sk_col[job.col_off + k];
    }
    if (k < job.index_count) {
        sk_out.words[job.out_i + k] = u32(i32(sk_idx[job.first_index + k]) + bitcast<i32>(job.index_shift));
    }
    // sk:publish
}
