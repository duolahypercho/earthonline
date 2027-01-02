// Reuse the existing compacted command and visible instance lists. The only
// mutable draw words are the start and count of the original opaque interval.
@group(0) @binding(11) var<storage, read> pa_balls: array<vec2u>;
@group(0) @binding(12) var<storage, read_write> pa_counts: array<atomic<u32>>;

// The last two counter words identify the submitted instance's tile per view.
// Bias both coordinates so a cleared word can never identify the origin.
fn piece_tile(position: vec2f) -> u32 {
    let tile = floor(position / PIECE_TILE_M);
    if (!all(abs(tile) < vec2f(32768.0))) { return 0u; }
    let biased = vec2u(tile + vec2f(32768.0));
    return biased.x | (biased.y << 16u);
}

fn piece_meets(i: PrInstance, leaf: u32, view: u32) -> bool {
    let local = bitcast<vec4f>(vec4u(pa_balls[leaf], pa_balls[leaf + 1u]));
    // pr_world applies the packed roll and pitch before yaw. A standing
    // sign can still have a horizontal shear. Bound that independently.
    let scale = abs(i.scale);
    let reach = max(scale.x, max(scale.y, scale.z)) * (1.0 + length(pr_tree_lean(i)));
    let sphere = PrSphere(pr_world(i, local.xyz, 0.), local.w * reach + 0.05);
    if (view == 0u) { return pr_in_camera(sphere); }
    return pr_in_cascade(0u, sphere);
}

@compute @workgroup_size(64)
fn piece_commands(@builtin(global_invocation_id) id: vec3u) {
    let view = id.y;
    let meshes = pr.counts.y;
    if (id.x >= meshes || (pr.mode.x & (1u << view)) == 0u) { return; }
    // Camera opaque list 0, C0 opaque list 2. Fades, cutouts, distant sun
    // cascades, glass and their index ranges always keep their own draws.
    let row = (view * 2u * meshes + id.x) * 5u;
    let count = pr_cmds[row];
    let n = pr_cmds[row + 1u];
    let first = pr_cmds[row + 2u];
    let base = pr_cmds[row + 3u];
    let at = pr_cmds[row + 4u];
    let cap = pr.counts.z;
    if (n == 0u || count == 0u || at < view * cap || at >= (view + 1u) * cap ||
        n > (view + 1u) * cap - at) { return; }
    let root = pr_visible[at];
    if (root >= pr.counts.x) { return; }
    // Compaction preserves the record's mesh and in-bucket index.
    let mesh = pr_records[root * PR_VIEWS + view] >> 20u;
    if (mesh >= meshes) { return; }
    let h = pr.counts.w + mesh * 3u;
    let span = pa_balls[h + 2u];
    if (span.x == 0u) { return; }
    if (any(pa_balls[h] != vec2u(first, count)) || pa_balls[h + 1u].x != base ||
        span.x > 128u || n > 512u) {
        atomicAdd(&pa_counts[8u + view], 1u);
        return;
    }
    var loose = 0u;
    var witness = 0u;
    for (var j = 0u; j < n; j++) {
        let index = pr_visible[at + j];
        if (index >= pr.counts.x || pr_records[index * PR_VIEWS + view] != ((mesh << 20u) | j)) {
            atomicAdd(&pa_counts[8u + view], 1u);
            return;
        }
        let i = pr_instances[index];
        if (i.model >= pr.counts.w || pa_balls[i.model].x != 1u ||
            !any(pr_models[i.model].meshes == vec4u(mesh))) {
            atomicAdd(&pa_counts[8u + view], 1u);
            return;
        }
        if (pr_loose(i)) {
            loose++;
            witness = index;
        }
    }
    if (loose == 0u) { return; }
    // One thread owns the whole instanced command. Keep the union of every
    // visible source span, including standing instances of the same model.
    var begin = count;
    var end = 0u;
    let leaves = pa_balls[h + 1u].y;
    for (var j = 0u; j < n; j++) {
        let i = pr_instances[pr_visible[at + j]];
        for (var k = 0u; k < span.x; k++) {
            if (piece_meets(i, leaves + 2u * k, view)) {
                begin = min(begin, k * span.y);
                end = max(end, min(count, (k + 1u) * span.y));
            }
        }
        if (begin == 0u && end == count) { break; }
    }
    if (end <= begin) { return; }
    let address = pa_geometry(mesh, meshes, pr.counts.w, first, count, base, begin, end, view, false);
    if (address == first + begin) {
        atomicAdd(&pa_counts[4u + view], 1u);
        return;
    }
    let kept = end - begin;
    pr_cmds[row] = kept;
    pr_cmds[row + 2u] = address;
    if (kept < count) {
        atomicSub(&pr_stats[view * 2u + 1u], n * ((count - kept) / 3u));
        atomicAdd(&pa_counts[2u + view], 1u);
    }
    if (atomicAdd(&pa_counts[view], 1u) == 0u) {
        let w = 10u + 10u * view;
        atomicStore(&pa_counts[w], witness);
        atomicStore(&pa_counts[w + 1u], pr_instances[witness].model);
        atomicStore(&pa_counts[w + 2u], mesh);
        atomicStore(&pa_counts[w + 3u], pr_instances[witness].pad);
        atomicStore(&pa_counts[w + 4u], first);
        atomicStore(&pa_counts[w + 5u], count);
        atomicStore(&pa_counts[w + 6u], address);
        atomicStore(&pa_counts[w + 7u], kept);
        atomicStore(&pa_counts[w + 8u], n);
        atomicStore(&pa_counts[w + 9u], loose);
        atomicStore(&pa_counts[30u + view], piece_tile(pr_instances[witness].pos.xz));
    }
}
