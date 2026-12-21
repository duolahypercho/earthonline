// Adds up the page requests of one frame's visible pixels (visible.rs).
// An 8x8 tile usually holds one or two different pages. Equal requests in a
// tile are summed first, so a wall across the screen updates its counter a few
// thousand times instead of once per pixel.
@group(0) @binding(0) var requests: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> counts: array<atomic<u32>>;

var<workgroup> tile: array<u32, 64>;

@compute @workgroup_size(8, 8)
fn tally(@builtin(global_invocation_id) at: vec3u, @builtin(local_invocation_index) i: u32) {
    var word = 0u;
    if (all(at.xy < textureDimensions(requests))) {
        word = textureLoad(requests, at.xy, 0).x;
    }
    tile[i] = word;
    workgroupBarrier();
    let key = word & (REQUEST_PAGE | REQUEST_MISSING);
    let page = (key & REQUEST_PAGE) - 1u;
    if (key == 0u || page >= PAGES) { return; }
    for (var j = 0u; j < i; j++) {
        if ((tile[j] & (REQUEST_PAGE | REQUEST_MISSING)) == key) { return; }
    }
    var lookups = 0u;
    for (var j = i; j < 64u; j++) {
        if ((tile[j] & (REQUEST_PAGE | REQUEST_MISSING)) == key) { lookups += tile[j] >> REQUEST_SHIFT; }
    }
    atomicAdd(&counts[page], lookups);
    if ((key & REQUEST_MISSING) != 0u) { atomicAdd(&counts[PAGES], lookups); }
}
