// Only after a confirmed shot. Read the production resolve inputs in place.
// The saved examples belong to the first thread in their category, not
// necessarily the lowest pixel address. No thread can overwrite another.
struct PaneObservations {
    counts: array<atomic<u32>, 8>,
    samples: array<vec4f, 20>,
    slabs: array<atomic<u32>, 4>,
}
@group(0) @binding(0) var rs_glass_hit: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> obs: PaneObservations;

fn pane_example(i: u32, p: vec2i, pair: LrPanePair, mirror: f32, direct: vec3f, displaced: vec3f) {
    obs.samples[i] = vec4f(vec2f(p), pair.depth);
    obs.samples[i+1u] = vec4f(pair.mirror, pair.through);
    obs.samples[i+2u] = vec4f(pair.front_shift, pair.rear_shift);
    obs.samples[i+3u] = pair.backing;
    obs.samples[i+4u] = vec4f(direct, mirror);
    obs.samples[i+5u] = vec4f(displaced, pair.through.x * pair.through.y);
}

@compute @workgroup_size(8, 8)
fn observe_panes(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= ACTIVE_SIZE)) { return; }
    let p = vec2i(id.xy);
    let size = vec2i(TARGET_SIZE);
    let count = lr_pane_word(p, size, vec2i(0, 2));
    if (count == 0u) { return; }
    if (count == 1u) { atomicAdd(&obs.counts[0], 1u); return; }
    let pair = lr_pane_pair(p, size);
    if (count > 2u && !(pair.exits.y > 0.)) { atomicAdd(&obs.counts[1], 1u); return; }
    if (!(pair.depth.x > 0.)) { atomicAdd(&obs.counts[2], 1u); return; }
    if (!all(pair.through >= vec2f(0.)) || !all(pair.through <= vec2f(1.))) {
        atomicAdd(&obs.counts[7], 1u);
        return;
    }
    let mirror = lr_pane_mirror(pair);
    if (mirror > 0.) { atomicAdd(&obs.counts[4], 1u); }
    if (any(pair.front_shift != vec2f(0.)) || any(pair.rear_shift != vec2f(0.))) {
        atomicAdd(&obs.counts[5], 1u);
    }
    // Isolate T0*T1*B in the actual resolve, so rejected crossings and
    // equal-colour exits cannot masquerade as a changed backing term.
    let direct = (pair.through.x * pair.through.y) * pair.backing.rgb;
    let displaced = lr_refract_pair(p, vec2i(ACTIVE_SIZE), size, direct);
    if (atomicAdd(&obs.counts[3], 1u) == 0u) {
        pane_example(0u, p, pair, mirror, direct, displaced);
    }
    if (pair.exits.y > 0.) {
        atomicAdd(&obs.slabs[0], 1u);
        if (any(pair.front_shift != vec2f(0.)) && any(pair.rear_shift != vec2f(0.))) {
            atomicAdd(&obs.slabs[1], 1u);
            if (any(displaced != direct) && atomicAdd(&obs.slabs[2], 1u) == 0u) {
                pane_example(12u, p, pair, mirror, direct, displaced);
                obs.samples[18] = vec4f(pair.exits, 0., 0.);
                obs.samples[19] = pair.faces;
            }
        }
    }
    if (any(displaced != direct)) {
        if (atomicAdd(&obs.counts[6], 1u) == 0u) {
            pane_example(6u, p, pair, mirror, direct, displaced);
        }
    }
}
