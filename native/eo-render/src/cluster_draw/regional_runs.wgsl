// These five scalar words occupy the exact
// 20-byte DrawIndexedIndirect ABI, including the signed vertex base.
struct RegionalDraw {
    count: u32,
    instances: u32,
    first: u32,
    base: i32,
    owner: u32,
}

@group(0) @binding(0) var<storage, read> leaves: array<RegionalDraw>;
@group(0) @binding(1) var<storage, read_write> runs: array<RegionalDraw>;

fn extends_run(a: RegionalDraw, b: RegionalDraw) -> bool {
    return a.count != 0u && b.count != 0u && a.instances == 1u && b.instances == 1u
        && a.owner == b.owner && a.base == b.base
        && b.first > a.first && b.first - a.first == a.count;
}

// No inter-workgroup communication. Every invocation overwrites one slot.
// Only run heads scan forward, so the total number of edges visited is linear.
// The validated source spans bound every sum by its original object's range.
@compute @workgroup_size(64)
fn regional_runs(@builtin(global_invocation_id) gid: vec3u) {
    let slot = gid.x;
    let n = arrayLength(&leaves);
    if (slot >= n) { return; }
    let item = leaves[slot];
    var head = item.count != 0u;
    if (slot != 0u) {
        head = head && !extends_run(leaves[slot - 1u], item);
    }
    var result = RegionalDraw();
    if (head) {
        result = item;
        var prev_item = item;
        for (var j = slot + 1u; j < n; j++) {
            let next_item = leaves[j];
            if (!extends_run(prev_item, next_item)) { break; }
            result.count += next_item.count;
            prev_item = next_item;
        }
    }
    runs[slot] = result;
}
