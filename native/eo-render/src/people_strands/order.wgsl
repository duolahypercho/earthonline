// Stable camera-depth buckets for the measured 16-knot scalp.
// Each block owns four adjacent segments, except the last which owns
// three. The output is an instance stream for the existing fringe pass.
struct OrderParams {
    // Live vertex base, original job, active blocks, histogram rows.
    batch: vec4<u32>,
    origin: vec4<f32>,
    // Camera forward divided by the depth span of the head.
    forward: vec4<f32>,
};
struct Control {
    pos_r: vec4<f32>,
    tan_t: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: OrderParams;
@group(0) @binding(1) var<storage, read> live: array<Control>;
// One row of 128 counts per workgroup, one row of bucket bases, and
// four cached bucket IDs per word. Cache boundaries exactly across passes.
@group(0) @binding(2) var<storage, read_write> rows: array<u32>;
@group(0) @binding(3) var<storage, read_write> ordered: array<u32>;
var<workgroup> histogram: array<atomic<u32>, 128>;
var<workgroup> bins: array<u32, 256>;
var<workgroup> scan: array<u32, 128>;
var<workgroup> votes: array<atomic<u32>, 1024>;

fn bin_base() -> u32 {
    return (params.batch.w + 1u) * 128u;
}

@compute @workgroup_size(256)
fn count_sections(@builtin(local_invocation_index) lane: u32,
                  @builtin(workgroup_id) group: vec3<u32>) {
    let key = group.x * 256u + lane;
    if (key < params.batch.z) {
        let root = params.batch.x + (key / 4u) * 16u;
        let i = (key & 3u) * 4u;
        let a = live[root + i].pos_r.xyz - params.origin.xyz;
        let b = live[root + min(i + 4u, 15u)].pos_r.xyz - params.origin.xyz;
        // Farther sections draw first for conventional source-over blending.
        let bucket = u32(clamp(floor(64.0 - 64.0 * dot(a + b, params.forward.xyz)), 0.0, 127.0));
        bins[lane] = bucket;
        atomicAdd(&histogram[bucket], 1u);
    }
    workgroupBarrier();
    if (lane < 128u) {
        rows[group.x * 128u + lane] = atomicLoad(&histogram[lane]);
    }
    if (lane < 64u) {
        let k = lane * 4u;
        rows[bin_base() + group.x * 64u + lane] = bins[k] | (bins[k+1u] << 8u)
            | (bins[k+2u] << 16u) | (bins[k+3u] << 24u);
    }
}

// One workgroup, one lane per bucket. Each lane owns a column, replacing
// its counts with exclusive row prefixes. Then scan the column totals.
@compute @workgroup_size(128)
fn prefix_sections(@builtin(local_invocation_index) lane: u32) {
    var total = 0u;
    for (var g = 0u; g < params.batch.w; g++) {
        let k = g * 128u + lane;
        let n = rows[k];
        rows[k] = total;
        total += n;
    }
    scan[lane] = total;
    workgroupBarrier();
    for (var step = 1u; step < 128u; step *= 2u) {
        var add = 0u;
        if (lane >= step) {
            add = scan[lane - step];
        }
        workgroupBarrier();
        scan[lane] += add;
        workgroupBarrier();
    }
    rows[params.batch.w * 128u + lane] = scan[lane] - total;
}

// A per-bucket ballot gives each lane a deterministic rank. Reserving
// destinations by atomicAdd instead makes equal-depth strands flicker.
@compute @workgroup_size(256)
fn scatter_sections(@builtin(local_invocation_index) lane: u32,
                    @builtin(workgroup_id) group: vec3<u32>) {
    let key = group.x * 256u + lane;
    let word = lane >> 5u;
    let bit = 1u << (lane & 31u);
    var bucket = 0u;
    if (key < params.batch.z) {
        bucket = (rows[bin_base() + key/4u] >> ((lane & 3u) * 8u)) & 127u;
        atomicOr(&votes[bucket * 8u + word], bit);
    }
    workgroupBarrier();
    if (key < params.batch.z) {
        var rank = countOneBits(atomicLoad(&votes[bucket * 8u + word]) & (bit - 1u));
        for (var i = 0u; i < word; i++) {
            rank += countOneBits(atomicLoad(&votes[bucket * 8u + i]));
        }
        let base = rows[params.batch.w * 128u + bucket] + rows[group.x * 128u + bucket];
        ordered[base + rank] = (params.batch.y << 24u) | key;
    }
}
