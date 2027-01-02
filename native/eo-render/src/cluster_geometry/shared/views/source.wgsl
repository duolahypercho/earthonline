// Only instrumented clips append these words to the existing counters.
// This runs after selection at the compacted draw's actual append slot.
fn observe_source(view: u32, plane: u32, slot: u32, id: u32, original: vec2u, selected: vec2u) {
    let base = SOURCE_BASE + view * SOURCE_VIEW;
    if (slot == 0u) {
        for (var i = 0u; i < 6u; i++) {
            let p = bitcast<vec4u>(view_plane(plane, i));
            for (var j = 0u; j < 4u; j++) {
                atomicStore(&counters[base + 4u + i * 4u + j], p[j]);
            }
        }
    }
    let o = objects[id];
    let layout_info = view_leaves[0];
    var leaves = 0u;
    var bank_plus_one = 0u;
    if (id < layout_info.x) {
        let h = view_leaves[id + 1u];
        if (h.y > 1u && all(h.zw == original)) {
            leaves = h.y;
            if (layout_info.w != 0u && h.x >= layout_info.z) {
                bank_plus_one = 1u + (h.x - layout_info.z) / layout_info.w;
            }
        }
    }
    // Reserve one bin for all banked objects, two for static shared
    // ranges, and a wider bin for unsliced, ordinary model parts.
    var bin = 0u;
    if (bank_plus_one == 0u) {
        if (leaves != 0u) {
            bin = select(1u, 2u, selected.y == original.y);
        } else {
            bin = select(4u, 3u, (o.kind & 255u) == SOURCE_MODEL);
        }
    }
    var start = 0u;
    if (bin < 4u) {
        let n = atomicAdd(&counters[base + bin], 1u);
        if (n < select(SOURCE_LIMIT, SOURCE_ORDINARY, bin == 3u)) {
            start = base + 28u + (bin * SOURCE_LIMIT + n) * SOURCE_ROW;
        }
    }
    // The mask covers both geometric and original projected material rows.
    // Reuse a captured static row. Only a new sample needs the inline payload.
    let marker = layout_info.y;
    if (SOURCE_SUN && marker > 1u && bank_plus_one == 0u && o.copy == 0u &&
        o.kind == SOURCE_LANDMARK && o.material < view_leaves[marker - 1u].x) {
        let bits = view_leaves[marker + o.material / 128u][o.material / 32u % 4u];
        if ((bits & (1u << (o.material % 32u))) != 0u) {
            let category = select(select(1u, 2u, selected.y < original.y), 0u, leaves == 0u);
            let pin = base + SOURCE_PINS;
            let n = atomicAdd(&counters[pin + category], 1u);
            if (n < SOURCE_PIN_LIMIT) {
                let at = pin + 4u + (category * SOURCE_PIN_LIMIT + n) * (SOURCE_ROW + 1u);
                atomicStore(&counters[at], start);
                if (start == 0u) { start = at + 1u; }
            }
        }
    }
    if (start == 0u) { return; }
    atomicStore(&counters[start], slot);
    atomicStore(&counters[start + 1u], id);
    atomicStore(&counters[start + 2u], o.kind);
    atomicStore(&counters[start + 3u], o.lod_group);
    atomicStore(&counters[start + 4u], o.lod_role);
    atomicStore(&counters[start + 5u], o.material);
    atomicStore(&counters[start + 6u], bitcast<u32>(o.base_vertex));
    atomicStore(&counters[start + 7u], original.x);
    atomicStore(&counters[start + 8u], original.y);
    atomicStore(&counters[start + 9u], selected.x);
    atomicStore(&counters[start + 10u], selected.y);
    atomicStore(&counters[start + 11u], leaves);
    atomicStore(&counters[start + 12u], bank_plus_one);
    for (var k = 0u; k < 3u; k++) {
        atomicStore(&counters[start + 13u + k], bitcast<u32>(o.min[k]));
        atomicStore(&counters[start + 16u + k], bitcast<u32>(o.max[k]));
    }
}
