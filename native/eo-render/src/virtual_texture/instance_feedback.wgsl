
// Each projected scan votes once per trilinear endpoint, regardless of
// map count or anisotropy. Three triplanar axes and one surface chart
// fit in eight words. Additional taps still shade with the same pages.
const VT_VOTE_LIMIT = 8u;
const VT_MISS_BIT = 0x80000000u;
var<private> vt_requests: array<u32, VT_VOTE_LIMIT>;
var<private> vt_request_count: u32;

fn vt_remember(id: u32, entry: u32) {
    if (vt_request_count < VT_VOTE_LIMIT) {
        vt_requests[vt_request_count] = id | select(0u, VT_MISS_BIT, entry == 0u);
        vt_request_count++;
    }
}

// Keep depth comparisons and alpha coverage in the original draw.
// As with the city's writers, a late hardware depth test may still
// reject a shaded fragment after its votes. These are sample counts.
fn vt_commit() {
    for (var i = 0u; i < vt_request_count; i++) {
        let request = vt_requests[i];
        atomicAdd(&vt_materials.counts[request & ~VT_MISS_BIT], 1u);
        if ((request & VT_MISS_BIT) != 0u) {
            atomicAdd(&vt_materials.counts[VT_COUNT], 1u);
        }
    }
}
