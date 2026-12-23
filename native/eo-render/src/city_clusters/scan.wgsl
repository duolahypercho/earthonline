// (`--city-clusters`; city_clusters.rs) Exclusive prefix sums in place: `data`
// words 0..n, the sums of 64 after the capacity, the sums of those after them,
// and the total. Words past n's last block of 64 are not read.
const CAP: u32 = 131072u;
const L1: u32 = CAP;
const L2: u32 = L1 + CAP / 64u;
const TOTAL: u32 = L2 + CAP / 4096u;

@group(0) @binding(0) var<storage, read_write> data: array<u32>;
// x: n, a multiple of 64 or not
@group(0) @binding(1) var<uniform> scan: vec4<u32>;

fn blocks() -> u32 {
    return (min(scan.x, CAP) + 63u) / 64u;
}

@compute @workgroup_size(64)
fn up0(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= blocks()) { return; }
    var sum = 0u;
    for (var i = 0u; i < 64u; i++) { sum += data[id.x * 64u + i]; }
    data[L1 + id.x] = sum;
}

@compute @workgroup_size(64)
fn up1(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= (blocks() + 63u) / 64u) { return; }
    var sum = 0u;
    for (var k = id.x * 64u; k < min(id.x * 64u + 64u, blocks()); k++) { sum += data[L1 + k]; }
    data[L2 + id.x] = sum;
}

@compute @workgroup_size(1)
fn top() {
    var at = 0u;
    for (var b = 0u; b < (blocks() + 63u) / 64u; b++) {
        let n = data[L2 + b];
        data[L2 + b] = at;
        at += n;
    }
    data[TOTAL] = at;
}

@compute @workgroup_size(64)
fn down1(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= (blocks() + 63u) / 64u) { return; }
    var at = data[L2 + id.x];
    for (var k = id.x * 64u; k < min(id.x * 64u + 64u, blocks()); k++) {
        let n = data[L1 + k];
        data[L1 + k] = at;
        at += n;
    }
}

@compute @workgroup_size(64)
fn down0(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= blocks()) { return; }
    var at = data[L1 + id.x];
    for (var i = id.x * 64u; i < id.x * 64u + 64u; i++) {
        let n = data[i];
        data[i] = at;
        at += n;
    }
}
