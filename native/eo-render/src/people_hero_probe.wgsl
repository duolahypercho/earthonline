// Local 64x64 SF Street Reflection & 2nd-Order SH9 Bounce Probe (`people_hero_probe.rs`, `--hero-probe`).
//
// Prepended with `look_common.wgsl` for `hprobe_fill` / `hprobe_mip` / `hprobe_sh`,
// and standalone for `hprobe_cull`.

#ifdef_cull
struct HProbeObject {
    min: vec3<f32>,
    index_count: u32,
    max: vec3<f32>,
    first_index: u32,
    base_vertex: i32,
    kind: u32,
    copy: u32,
    material: u32,
    lod_group: u32,
    lod_role: u32,
    far_first_index: u32,
    far_index_count: u32,
};

struct HProbeGroup {
    center: vec3<f32>,
    radius: f32,
    ready: u32,
    detailed: u32,
    kind: u32,
    level: u32,
};

struct HProbeCull {
    planes: array<vec4<f32>, 6>,
    // xyz capture point, w far distance (e.g. 120 m)
    cam: vec4<f32>,
    object_count: u32,
    kit_box_m: f32,
    max_draws: u32,
    pad: u32,
};

const HP_LOD_NEAR: u32 = 1u;
const HP_LOD_FAR: u32 = 2u;
const HP_LOD_TERRAIN: u32 = 3u;
const HP_LOD_KIT_NEAR: u32 = 4u;
const HP_LOD_KIT_BOX: u32 = 6u;
const HP_LOD_STREET_NEAR: u32 = 7u;
const HP_LOD_STREET_COARSE: u32 = 9u;
const HP_BLEND_BIT: u32 = 256u;

@group(0) @binding(0) var<uniform> pc: HProbeCull;
@group(0) @binding(1) var<storage, read> objects: array<HProbeObject>;
@group(0) @binding(2) var<storage, read> groups: array<HProbeGroup>;
@group(0) @binding(3) var<storage, read_write> draws: array<u32>;
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>, 4>;

@compute @workgroup_size(64)
fn hprobe_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= pc.object_count) {
        return;
    }
    let o = objects[i];
    if ((o.kind & HP_BLEND_BIT) != 0u || (o.kind & 255u) == 13u) {
        return;
    }
    var first = o.first_index;
    var count = o.index_count;
    var visible = true;
    if (o.lod_role == HP_LOD_NEAR || o.lod_role == HP_LOD_FAR) {
        let g = groups[o.lod_group];
        let near = g.ready == 1u && g.detailed == 1u;
        visible = select(!near, near, o.lod_role == HP_LOD_NEAR);
    } else if (o.lod_role >= HP_LOD_KIT_NEAR && o.lod_role <= HP_LOD_KIT_BOX) {
        let g = groups[o.lod_group];
        let far = max(0.0, distance(pc.cam.xyz, g.center) - g.radius) > pc.kit_box_m;
        let near_level = select(g.level, 1u, (g.ready & 2u) != 0u);
        visible = select(near_level == o.lod_role - HP_LOD_KIT_NEAR, o.lod_role == HP_LOD_KIT_BOX, far);
    } else if (o.lod_role >= HP_LOD_STREET_NEAR && o.lod_role <= HP_LOD_STREET_COARSE) {
        visible = groups[o.lod_group].level == o.lod_role - HP_LOD_STREET_NEAR;
    } else if (o.lod_role == 10u || o.lod_role == 11u) {
        visible = (groups[o.lod_group].detailed == 1u) == (o.lod_role == 10u);
    } else if (o.lod_role == 12u) {
        if (distance(pc.cam.xyz, clamp(pc.cam.xyz, o.min, o.max)) > 90.0) {
            first = o.far_first_index;
            count = o.far_index_count;
        }
    } else if (o.lod_role == HP_LOD_TERRAIN) {
        first = o.far_first_index;
        count = o.far_index_count;
    }
    if (count == 0u || !visible) {
        return;
    }
    let c = clamp(pc.cam.xyz, o.min, o.max);
    if (distance(c, pc.cam.xyz) > pc.cam.w) {
        return;
    }
    for (var p = 0u; p < 6u; p = p + 1u) {
        let pl = pc.planes[p];
        let v = select(o.min, o.max, pl.xyz >= vec3<f32>(0.0));
        if (dot(pl.xyz, v) + pl.w < 0.0) {
            return;
        }
    }
    let slot = atomicAdd(&counters[0], 1u);
    if (slot >= pc.max_draws) {
        return;
    }
    let b = slot * 5u;
    draws[b] = count;
    draws[b + 1u] = 1u;
    draws[b + 2u] = first;
    draws[b + 3u] = bitcast<u32>(o.base_vertex);
    draws[b + 4u] = i;
}
#endif_cull

#ifdef_bake
struct HProbeMeta {
    // xyz = probe world pos, w = valid (1.0)
    pos_valid: vec4<f32>,
};

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var src: texture_2d_array<f32>;
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
// [0] = (probe_x, probe_y, probe_z, valid), [1..10] = cosine-convolved SH9 RGB irradiance bands
@group(0) @binding(3) var<storage, read_write> sh_out: array<vec4<f32>, 10>;
@group(0) @binding(4) var<uniform> hp_meta: HProbeMeta;

fn hprobe_basis(f: u32) -> mat3x3<f32> {
    switch f {
        case 0u: { return mat3x3<f32>(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0)); }
        case 1u: { return mat3x3<f32>(vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(-1.0, 0.0, 0.0)); }
        case 2u: { return mat3x3<f32>(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 1.0, 0.0)); }
        case 3u: { return mat3x3<f32>(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(0.0, -1.0, 0.0)); }
        case 4u: { return mat3x3<f32>(vec3<f32>(-1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0)); }
        default: { return mat3x3<f32>(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, -1.0)); }
    }
}

fn hprobe_dir(f: u32, p: vec2<u32>, size: u32) -> vec3<f32> {
    let uv = (vec2<f32>(p) + 0.5) / f32(size);
    let x = uv.x * 2.0 - 1.0;
    let y = 1.0 - uv.y * 2.0;
    let b = hprobe_basis(f);
    return normalize(b[2] + b[0] * x + b[1] * y);
}

fn hprobe_soft_clamp(c: vec3<f32>, cap: f32) -> vec3<f32> {
    let safe = max(select(vec3<f32>(0.0), c, all(c == c)), vec3<f32>(0.0));
    let l = dot(safe, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (l <= cap) {
        return safe;
    }
    let soft = cap + (l - cap) / (1.0 + (l - cap) / max(cap * 0.5, 0.5));
    return safe * (soft / max(l, 1e-4));
}

@compute @workgroup_size(8, 8, 1)
fn hprobe_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    var c = textureLoad(src, vec2<u32>(gid.xy), gid.z, 0);
    if (c.a < 0.5) {
        c = vec4<f32>(lk_sky_sample(hprobe_dir(gid.z, gid.xy, size)), 1.0);
    }
    textureStore(dst, vec2<u32>(gid.xy), gid.z, vec4<f32>(hprobe_soft_clamp(c.rgb, 18.0), 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn hprobe_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(dst).x;
    if (gid.x >= size || gid.y >= size) {
        return;
    }
    let p = vec2<u32>(gid.xy) * 2u;
    let s = textureLoad(src, p, gid.z, 0)
        + textureLoad(src, p + vec2<u32>(1u, 0u), gid.z, 0)
        + textureLoad(src, p + vec2<u32>(0u, 1u), gid.z, 0)
        + textureLoad(src, p + vec2<u32>(1u, 1u), gid.z, 0);
    textureStore(dst, vec2<u32>(gid.xy), gid.z, s * 0.25);
}

var<workgroup> hp_acc: array<array<f32, 27>, 64>;

fn hprobe_sh_basis(d: vec3<f32>) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y),
    );
}

@compute @workgroup_size(64, 1, 1)
fn hprobe_sh(@builtin(local_invocation_index) li: u32) {
    let size = textureDimensions(src).x;
    let per_face = size * size;
    var a: array<f32, 27>;
    for (var q = 0u; q < 27u; q = q + 1u) {
        a[q] = 0.0;
    }
    for (var k = li; k < per_face * 6u; k = k + 64u) {
        let f = k / per_face;
        let r = k - f * per_face;
        let p = vec2<u32>(r % size, r / size);
        let d = hprobe_dir(f, p, size);
        let uv = (vec2<f32>(p) + 0.5) / f32(size) * 2.0 - 1.0;
        let dw = 4.0 / (f32(per_face) * pow(1.0 + dot(uv, uv), 1.5));
        // Clamp direct-sun & indoor bulb spikes when baking diffuse SH so cheek bounce stays velvety and natural!
        let c = hprobe_soft_clamp(textureLoad(src, p, f, 0).rgb, 2.5);
        let y = hprobe_sh_basis(d);
        for (var j = 0u; j < 9u; j = j + 1u) {
            a[j * 3u] = a[j * 3u] + c.r * y[j] * dw;
            a[j * 3u + 1u] = a[j * 3u + 1u] + c.g * y[j] * dw;
            a[j * 3u + 2u] = a[j * 3u + 2u] + c.b * y[j] * dw;
        }
    }
    hp_acc[li] = a;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            for (var q = 0u; q < 27u; q = q + 1u) {
                hp_acc[li][q] = hp_acc[li][q] + hp_acc[li + stride][q];
            }
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        sh_out[0] = hp_meta.pos_valid;
        // Cosine-lobe convolution weights (Ramamoorthi & Hanrahan 2001): pi, 2pi/3, pi/4
        let band = array<f32, 9>(
            3.14159265,
            2.0943951, 2.0943951, 2.0943951,
            0.78539816, 0.78539816, 0.78539816, 0.78539816, 0.78539816,
        );
        for (var j = 0u; j < 9u; j = j + 1u) {
            sh_out[1u + j] = vec4<f32>(
                hp_acc[0][j * 3u] * band[j],
                hp_acc[0][j * 3u + 1u] * band[j],
                hp_acc[0][j * 3u + 2u] * band[j],
                0.0,
            );
        }
    }
}
#endif_bake
