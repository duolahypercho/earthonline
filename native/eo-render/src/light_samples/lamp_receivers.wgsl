// Private editor study only. One lane per real shader path. Count work at
// the point it happens, before blending or any later depth rejection.
struct LampReceiverProof {
    lamp: vec4f,
    feet: vec4f,
    change: vec2u,
    reverse_slot: atomic<u32>,
    last_slot: atomic<u32>,
    counts: array<atomic<u32>, 32>,
}
var<private> lr_here: bool;
var<private> lr_matched: bool;
var<private> lr_slot: u32;

fn lr_visit(world: vec3f) {
    lr_matched = false;
    let delta = world - lr_proof.feet.xyz;
    lr_here = lr_proof.feet.w > 0. && delta.y >= 0. && delta.y <= 2.2
        && dot(delta.xz, delta.xz) <= 0.5625;
    if (lr_here) { atomicAdd(&lr_proof.counts[LR_BASE], 1u); }
}

// Agent zero is valid. Storing the inverted minimum lets both atomics
// start from the same zero-filled buffer as the other stage counters.
fn lr_actor(world: vec3f, agent: u32) {
    lr_visit(world);
    if (lr_here) {
        atomicMax(&lr_proof.counts[LR_BASE + 6u], ~agent);
        atomicMax(&lr_proof.counts[LR_BASE + 7u], agent);
    }
}

fn lr_gate(ok: bool, owner: IvLightReceiver, kind: u32, position: vec3f, reach: f32) -> bool {
    lr_matched = false;
    if (lr_here && kind == 2u && reach > 0.
            && all(bitcast<vec4u>(vec4f(position, reach)) == bitcast<vec4u>(lr_proof.lamp))) {
        atomicMax(&lr_proof.reverse_slot, ~lr_slot);
        atomicMax(&lr_proof.last_slot, lr_slot + 1u);
        if (!owner.enabled || owner.room < 0) {
            atomicAdd(&lr_proof.counts[LR_BASE + 1u], 1u);
        } else {
            lr_matched = ok;
            atomicAdd(&lr_proof.counts[LR_BASE + select(2u, 3u, ok)], 1u);
        }
    }
    return ok;
}

fn lr_energy(rgb: vec3f) -> vec3f {
    if (lr_matched) {
        let peak = max(rgb.r, max(rgb.g, rgb.b));
        if (peak > 0.) {
            atomicAdd(&lr_proof.counts[LR_BASE + 4u], 1u);
            atomicMax(&lr_proof.counts[LR_BASE + 5u], bitcast<u32>(peak));
        }
    }
    return rgb;
}
