// Appended to look_shadow_draw.wgsl. Use its exact Object layout and
// first_instance, and only commands emitted by the sun cull (no Hi-Z).
struct PageView {
    vp: mat4x4f,
    // copy step, redraw, compact list, reserved
    params: vec4f,
    pad: array<vec4f, 11>,
}
struct Command {
    count: u32,
    instances: u32,
    first: u32,
    base: i32,
    object: u32,
}
@group(0) @binding(2) var<storage, read> sun_list: array<Command>;
@group(0) @binding(3) var<storage, read> sun_counts: array<u32>;
@group(0) @binding(4) var<uniform> page_views: array<PageView, 11>;
@group(0) @binding(5) var<storage, read_write> binned: array<Command>;
@group(0) @binding(6) var<storage, read_write> bins: array<atomic<u32>, 12>;

// Classify the selected C0 command, not the distance from a later camera.
// See scene.rs LOD_* and look_shadow_cull.wgsl. Each byte is a slot mask.
fn caster_class_shift(obj: Object, cmd: Command) -> u32 {
    switch obj.lod_role {
        case 1u, 4u, 7u, 10u, 15u: { return 0u; } // detail
        case 2u, 6u, 8u, 9u, 11u: { return 8u; } // far or box
        case 5u: { return 16u; } // reduced kit
        case 12u: {
            let alternate = cmd.first == obj.far_first_index && cmd.count == obj.far_index_count
                && (cmd.first != obj.first_index || cmd.count != obj.index_count);
            return select(0u, 8u, alternate);
        }
        default: { return 24u; } // single range
    }
}

@compute @workgroup_size(64)
fn bin_pages(@builtin(global_invocation_id) id: vec3u) {
    let settings = page_views[3].params;
    let i = id.x;
    if (i >= select(arrayLength(&sun_list) / 3u, sun_counts[0], settings.z > 0.)) { return; }
    let cmd = sun_list[i];
    if (cmd.instances == 0u || cmd.count == 0u) { return; }
    let obj = objects[cmd.object];
    let center = (obj.min + obj.max) * 0.5;
    let extent = (obj.max - obj.min) * 0.5;
    let capacity = arrayLength(&binned) / 8u;
    let shift = caster_class_shift(obj, cmd);
    for (var slot = 0u; slot < 8u; slot++) {
        if (page_views[3u + slot].params.y == 0.) { continue; }
        let vp = page_views[3u + slot].vp;
        // Keep the entire C0 sunward depth interval. Only reject an AABB
        // separated on a page XY axis, including the PCF guard and roundoff.
        let p = (vp * vec4f(center, 1.)).xy;
        let r = abs(vp[0].xy)*extent.x + abs(vp[1].xy)*extent.y + abs(vp[2].xy)*extent.z;
        let epsilon = 8e-7 * (abs(vp[0].xy * center.x) + abs(vp[1].xy * center.y)
            + abs(vp[2].xy * center.z) + abs(vp[3].xy) + r + vec2f(1.));
        if (any(abs(p) > vec2f(1.) + r + epsilon)) { continue; }
        // Include even candidates beyond the cap. Overflow rejects every
        // class in the slot, regardless of the order of the atomic adds.
        if ((obj.kind & 255u) == 1u) {
            atomicOr(&bins[9], 1u << slot);
        } else {
            atomicOr(&bins[10], 1u << (slot + shift));
        }
        let at = atomicAdd(&bins[slot], 1u);
        if (at < capacity) {
            binned[slot * capacity + at] = cmd;
        } else {
            // Copy a normal f32's bits to Look.lx. Never shade partial lists.
            atomicOr(&bins[8], 0x3f800000u | (1u << slot));
        }
    }
}
