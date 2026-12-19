// One lane owns each active view. For libraries larger than the shared-memory
// scan, compute the same ordered list and prefix offsets directly in storage.
@compute @workgroup_size(6)
fn offsets_large(@builtin(local_invocation_index) view: u32) {
    if ((pr.mode.y & (1u << view)) == 0u) {
        return;
    }
    let meshes = pr.counts.y;
    let visible_base = view * pr.counts.z;
    var visible = 0u;
    var triangles = 0u;
    var draws = vec2<u32>(0u);
// lp:on+
    var routed = 0u;
// lp:end
    for (var j = 0u; j < meshes; j++) {
        let n = atomicLoad(&pr_counts[view * meshes + j]);
        atomicStore(&pr_counts[(PR_VIEWS + view) * meshes + j], visible);
        let mesh = pr_meshes[j];
// mg:on+
        pr_glass_cmd(mesh, view, n, visible_base + visible);
        if (view == 0u || view == 4u) { triangles += n * mesh.glass_count / 3u; }
// mg:end
        if (n == 0u) {
            continue;
        }
        for (var part = 0u; part < 2u; part++) {
            let count = select(mesh.count, mesh.cut_count, part == 1u);
            if (count > 0u) {
                let repeat = select(1u, pr_leaf_repeats(mesh), part == 1u);
// lp:on+
                if (part == 1u && pr_lp_view(view) && j >= PR_LP_FIRST) {
                    // Camera leaf lists are count-driven even on the storage fallback.
                    let slot = (view * 2u + 1u) * meshes + PR_LP_FIRST + routed;
                    pr_write_cmd(slot, count, n * repeat, mesh.cut_first, mesh.base_vertex, (visible_base + visible) * repeat);
                    routed += 1u;
                    continue;
                }
// lp:end
                let first = select(mesh.first, mesh.cut_first, part == 1u);
                pr_write_cmd((view * 2u + part) * meshes + draws[part], count, n * repeat, first,
                             mesh.base_vertex, (visible_base + visible) * repeat);
                draws[part] += 1u;
            }
        }
        visible += n;
        triangles += n * (mesh.count + mesh.cut_count * pr_leaf_repeats(mesh)) / 3u;
    }
// lp:on+
    if (pr_lp_view(view)) {
        pr_list_counts[pr_lp_count_index(view)] = routed;
        for (var j = PR_LP_FIRST + routed; j < meshes; j++) {
            pr_write_cmd((view * 2u + 1u) * meshes + j, 0u, 0u, 0u, 0, 0u);
        }
    }
// lp:end
    atomicStore(&pr_stats[view * 2u], visible);
    atomicStore(&pr_stats[view * 2u + 1u], triangles);
    for (var part = 0u; part < 2u; part++) {
        let list = view * 2u + part;
        pr_list_counts[list] = draws[part];
// lp:off+
        let end = meshes;
// lp:on+
        let end = select(meshes, PR_LP_FIRST, part == 1u && pr_lp_view(view));
// lp:end
        for (var j = draws[part]; j < end; j++) {
            pr_write_cmd(list * meshes + j, 0u, 0u, 0u, 0, 0u);
        }
    }
}
