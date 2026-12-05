// Shared lighting, uniforms, textures, and PBR helpers for the dedicated LOD0
// Hero NPC shader modules (`people_hero_skin.wgsl`, `people_hero_eye.wgsl`,
// `people_hero_hair.wgsl`).
//
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, and compile-time
// `const HF_*: bool` feature flags by `people_hero.rs`. Intentionally does NOT
// include `draw.wgsl`, `agents_draw.wgsl`, `weathering.wgsl`, or `ambient.wgsl`
// so each hero module stays tiny (~15-25 KB) and compiles cleanly on Apple
// Metal even with every city/vehicle/tunnel feature active simultaneously.

// Explicit material roles (bits 16..19 of HeroSkinnedVertex::packed_tag).
const HERO_ROLE_UNKNOWN: u32 = 0u;
const HERO_ROLE_FACE_SKIN: u32 = 1u;
const HERO_ROLE_BODY_SKIN: u32 = 2u;
const HERO_ROLE_LIPS: u32 = 3u;
const HERO_ROLE_SCLERA: u32 = 4u;
const HERO_ROLE_CORNEA_IRIS: u32 = 5u;
const HERO_ROLE_HAIR: u32 = 6u;
const HERO_ROLE_BROW_LASH: u32 = 7u;
const HERO_ROLE_TEETH: u32 = 8u;
const HERO_ROLE_CLOTH: u32 = 9u;
const HERO_ROLE_GEAR: u32 = 10u;

// Vertex feature bits (bits 20..23 of HeroSkinnedVertex::packed_tag).
const HERO_VF_HD_UV: u32 = 1u;
const HERO_VF_CORNEA_SHELL: u32 = 2u;
const HERO_VF_HD_BODY: u32 = 4u;
const HERO_VF_HERO_CAST: u32 = 8u;

// HeroInstance::rig_info.w flags (locked with eo-agents #92, #116, #155).
const HERO_IFLAG_MORPHS: u32 = 1u;
const HERO_IFLAG_HD_HEAD: u32 = 2u;
const HERO_IFLAG_HERO_CAST: u32 = 4u;
const HERO_IFLAG_SEATED: u32 = 8u;
const HERO_IFLAG_IN_BORE: u32 = 256u;
const HERO_IFLAG_IS_MALE: u32 = 512u;
const HERO_CLOTH_KIND_SHIFT: u32 = 10u;
const HERO_IFLAG_HAS_HD_BODY: u32 = 4096u;
const HERO_AGE_SHIFT: u32 = 13u;
const HERO_IFLAG_STUBBLE: u32 = 32768u;
const HERO_IFLAG_FRECKLES: u32 = 65536u;
const HERO_IFLAG_HUMAN_DNA: u32 = 131072u;
const HERO_MELANIN_SHIFT: u32 = 24u;

// Procedural 3D Micro-Groom kinds encoded as `world_thick.w = 2.0 + kind` (locked #117, #155, #209).
const HERO_GROOM_FLYAWAY: u32 = 1u;
const HERO_GROOM_EYEBROW: u32 = 2u;
const HERO_GROOM_EYELASH: u32 = 3u;
const HERO_GROOM_STUBBLE: u32 = 4u;
const HERO_GROOM_SCALP_CARD: u32 = 5u;
const HERO_GROOM_TEAR_MENISCUS: u32 = 6u;
const HERO_GROOM_DNA_CARD_LOD: u32 = 7u;

const HERO_MORPH_WEIGHT_VECS: u32 = 17u;

const HERO_M_ATLAS: u32 = 32768u;
const HERO_M_ROLE_SHIFT: u32 = 27u;
const HERO_PI: f32 = 3.14159265;

// Matches agents.rs AgFrame / draw.wgsl Frame layout (160 bytes).
struct HeroFrame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    // x = frame_index, y = time_sec, z = sample_count, w = has_detail_pack
    misc: vec4<f32>,
};

// Matches eo_agents::AgentMaterial (64 bytes).
struct HeroMaterial {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

// Matches eo_agents::HeroInstanceData (128 bytes, locked #94).
struct HeroInstance {
    pos_scale: vec4<f32>,
    rot: vec4<f32>,
    mesh_slice: vec4<u32>,
    rig_info: vec4<u32>,
    physiology: vec4<f32>,
    eye_target: vec4<f32>,
    hair_dynamics: vec4<f32>,
    hair_tint: vec4<f32>,
};

// Matches sky_light_core.wgsl SkyLight (64 bytes).
struct HeroSkyLight {
    pos: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    range: f32,
    dir: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    size: f32,
    pad: f32,
};

const HERO_CLUSTER_CAP: u32 = 32u;

// Group 0: Hero character resources.
@group(0) @binding(0) var<uniform> hframe: HeroFrame;
@group(0) @binding(1) var<storage, read> h_instances: array<HeroInstance>;
@group(0) @binding(2) var<storage, read> h_materials: array<HeroMaterial>;
// Standard Rocketbox/crowd atlas fallback (always bound)
@group(0) @binding(3) var h_atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var h_atlas_normal: texture_2d_array<f32>;
@group(0) @binding(5) var h_atlas_orm: texture_2d_array<f32>;
// Dedicated 1K/2K HD Head & Hair texture arrays (`--people-hd-head`, 1x1 stand-in when off)
@group(0) @binding(6) var h_hd_albedo: texture_2d_array<f32>;
@group(0) @binding(7) var h_hd_normal: texture_2d_array<f32>;
@group(0) @binding(8) var h_hd_hair_albedo: texture_2d_array<f32>;
@group(0) @binding(9) var h_hd_hair_aux: texture_2d_array<f32>;
// Shared hero detail pack (`public/assets/characters/hero/` or procedural fallback)
@group(0) @binding(10) var h_pore_detail: texture_2d<f32>;
@group(0) @binding(11) var h_face_zones: texture_2d<f32>;
@group(0) @binding(12) var h_iris_atlas: texture_2d<f32>;
@group(0) @binding(13) var h_hair_strands: texture_2d<f32>;
@group(0) @binding(14) var h_hair_flow: texture_2d<f32>;
@group(0) @binding(15) var h_samp_clamp: sampler;
@group(0) @binding(16) var h_samp_repeat: sampler;
// Deep Opacity Map uniform (96 bytes, shared with `people_strands.rs`).
struct HeroStrandDomUniform {
    light_vp: mat4x4<f32>,
    // x = depth_span_m (light far - near), y = sigma_hair, z = active (1/0), w = texel_size
    params: vec4<f32>,
    // xyz = cluster center, w = cluster radius
    bounds: vec4<f32>,
};

// v2/v3 AAA Character Detail: native 2K Body Albedo (A = exposed-skin mask) & Body Normal + woven cloth + fur fiber shells
@group(0) @binding(17) var h_hd_body_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var h_hd_body_normal: texture_2d_array<f32>;
@group(0) @binding(19) var h_cloth_weave: texture_2d<f32>;
@group(0) @binding(20) var h_fur_shells: texture_2d<f32>;
// Phase 1 Unified Digital-Human DNA, Local 64x64 SF Street Probe & GPU 3D Strand DOM (1x1 stand-ins when off)
@group(0) @binding(21) var h_dna_skin_aux: texture_2d_array<f32>;
@group(0) @binding(22) var h_dna_wrinkle_normal: texture_2d_array<f32>;
@group(0) @binding(23) var<storage, read> h_morph_weights: array<vec4<f32>>;
@group(0) @binding(24) var h_probe_cube: texture_2d_array<f32>;
@group(0) @binding(25) var<storage, read> h_probe_sh: array<vec4<f32>>;
@group(0) @binding(26) var h_strand_dom_depth: texture_depth_2d;
@group(0) @binding(27) var h_strand_dom_slab: texture_2d<f32>;
@group(0) @binding(28) var<uniform> h_strand_dom_u: HeroStrandDomUniform;

// Group 1: Subset of LookGpu::main_bind_group_layout() bindings actually read by hero shaders.
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(1) var lk_shadow_map: texture_depth_2d_array;
@group(1) @binding(2) var lk_shadow_cmp: sampler_comparison;
@group(1) @binding(3) var lk_ao: texture_2d<f32>;
@group(1) @binding(4) var lk_ao_z: texture_2d<f32>;
@group(1) @binding(5) var lk_ao_samp: sampler;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(1) @binding(7) var sky_cshadow: texture_2d<f32>;
@group(1) @binding(8) var<storage, read> sky_lights: array<HeroSkyLight>;
@group(1) @binding(9) var<storage, read> sky_clusters: array<u32>;
@group(1) @binding(10) var sky_prev: texture_2d<f32>;
@group(1) @binding(11) var sky_rep: sampler;
// (look_ext.wgsl 13, 14) the ambient volume and its street-level plane (`amb_sample`).
@group(1) @binding(13) var lx_ambient_volume: texture_3d<f32>;
@group(1) @binding(14) var lx_ambient_plane: texture_2d<f32>;
@group(1) @binding(23) var lk_cloud_refl: texture_2d<f32>;

struct HeroVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_thick: vec4<f32>,
    @location(1) normal_root: vec4<f32>,
    @location(2) tangent_sign: vec4<f32>,
    @location(3) head_local_ao: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) @interpolate(flat) packed_tag: u32,
    @location(6) @interpolate(flat) hero_aux: u32,
};

fn hero_mat_id(packed_tag: u32) -> u32 { return packed_tag & 0xffffu; }
fn hero_role_id(packed_tag: u32) -> u32 { return (packed_tag >> 16u) & 15u; }
fn hero_vflags(packed_tag: u32) -> u32 { return (packed_tag >> 20u) & 15u; }
fn hero_strand_id(packed_tag: u32) -> f32 { return f32((packed_tag >> 24u) & 255u) / 255.0; }
fn hero_slot(hero_aux: u32) -> u32 { return hero_aux & 0xffffu; }
fn hero_hd_layer(hero_aux: u32) -> u32 { return (hero_aux >> 16u) & 0xffffu; }

// Normalized epidermal skin melanin [0 = fairest pale .. 1 = deepest rich dark skin].
// Unpacks `HeroInstance::rig_info.w` bits 24..31 (`#155`); falls back cleanly to linear albedo luminance when 0.
fn hero_skin_melanin(iflags: u32, albedo: vec3<f32>) -> f32 {
    let m_u8 = (iflags >> HERO_MELANIN_SHIFT) & 255u;
    if (m_u8 > 0u) {
        return f32(m_u8) / 255.0;
    }
    let lum = lk_luma(albedo);
    return clamp(1.0 - smoothstep(0.035, 0.46, lum), 0.0, 1.0);
}

// Octahedral unit-vector encoding/decoding for compact normal storage in SSSS mask.
fn hero_oct_encode(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z >= 0.0) {
        return p;
    }
    let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    return (vec2<f32>(1.0) - abs(p.yx)) * s;
}

// Read live ARKit/viseme morph weight `shape` (`0..66`) or signed SCM neck tension (`shape == 67`).
fn hero_morph_w(slot: u32, shape: u32) -> f32 {
    if (shape >= 68u) {
        return 0.0;
    }
    let idx = slot * HERO_MORPH_WEIGHT_VECS + (shape >> 2u);
    if (idx >= arrayLength(&h_morph_weights)) {
        return 0.0;
    }
    return h_morph_weights[idx][shape & 3u];
}

// Sample the local 64x64 SF street/interior reflection probe cubemap (`h_probe_cube`) along `dir`
// at glossy roughness `rough` (exact inverse of `people_hero_probe.wgsl::hprobe_dir`).
// Returns `vec4(radiance_rgb, valid_weight)`.
fn hero_probe_sample(dir: vec3<f32>, rough: f32) -> vec4<f32> {
    if (!HF_HERO_PROBE || arrayLength(&h_probe_sh) < 10u || h_probe_sh[0].w < 0.5) {
        return vec4<f32>(0.0);
    }
    if (textureDimensions(h_probe_cube).x <= 1u || textureNumLayers(h_probe_cube) < 6u) {
        return vec4<f32>(0.0);
    }
    let l = length(dir);
    if (l < 1e-5) {
        return vec4<f32>(0.0);
    }
    let r = dir / l;
    let a = abs(r);
    var face: i32 = 0;
    var xy = vec2<f32>(0.0);
    if (a.x >= a.y && a.x >= a.z) {
        if (r.x >= 0.0) {
            face = 0;
            xy = vec2<f32>(r.z, r.y) / max(a.x, 1e-5);
        } else {
            face = 1;
            xy = vec2<f32>(-r.z, r.y) / max(a.x, 1e-5);
        }
    } else if (a.y >= a.x && a.y >= a.z) {
        if (r.y >= 0.0) {
            face = 2;
            xy = vec2<f32>(-r.x, -r.z) / max(a.y, 1e-5);
        } else {
            face = 3;
            xy = vec2<f32>(-r.x, r.z) / max(a.y, 1e-5);
        }
    } else {
        if (r.z >= 0.0) {
            face = 4;
            xy = vec2<f32>(-r.x, r.y) / max(a.z, 1e-5);
        } else {
            face = 5;
            xy = vec2<f32>(r.x, r.y) / max(a.z, 1e-5);
        }
    }
    let uv = clamp(vec2<f32>(xy.x * 0.5 + 0.5, 0.5 - xy.y * 0.5), vec2<f32>(0.008), vec2<f32>(0.992));
    let mip = clamp(rough * 4.0, 0.0, 4.0);
    let c = textureSampleLevel(h_probe_cube, h_samp_clamp, uv, face, mip).rgb;
    return vec4<f32>(max(c, vec3<f32>(0.0)), clamp(h_probe_sh[0].w, 0.0, 1.0));
}

// Evaluate cosine-convolved 2nd-order SH9 local SF street/interior bounce irradiance (`--hero-probe`).
fn hero_probe_sh(n: vec3<f32>) -> vec3<f32> {
    if (!HF_HERO_PROBE || arrayLength(&h_probe_sh) < 10u || h_probe_sh[0].w < 0.5) {
        return vec3<f32>(0.0);
    }
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = h_probe_sh[1].xyz * 0.282095;
    e = e + h_probe_sh[2].xyz * (0.488603 * y) + h_probe_sh[3].xyz * (0.488603 * z) + h_probe_sh[4].xyz * (0.488603 * x);
    e = e + h_probe_sh[5].xyz * (1.092548 * x * y) + h_probe_sh[6].xyz * (1.092548 * y * z) + h_probe_sh[7].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + h_probe_sh[8].xyz * (1.092548 * x * z) + h_probe_sh[9].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// Evaluate the 4-layer 256x256 Deep Opacity Map (`--strand-hair`) volumetric hair transmittance at `world`.
fn hero_strand_dom_vis(world: vec3<f32>) -> f32 {
    if (!HF_STRAND_HAIR || h_strand_dom_u.params.z < 0.5) {
        return 1.0;
    }
    let clip = h_strand_dom_u.light_vp * vec4<f32>(world, 1.0);
    if (abs(clip.w) < 1e-5) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.01)) || any(uv > vec2<f32>(0.99)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let dims = vec2<i32>(textureDimensions(h_strand_dom_depth));
    if (dims.x <= 1) {
        return 1.0;
    }
    let px = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    let z_front = textureLoad(h_strand_dom_depth, px, 0);
    if (z_front >= 0.9999) {
        return 1.0;
    }
    let st = vec2<f32>(h_strand_dom_u.params.w * 0.5);
    let s0 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv, 0.0);
    let s1 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv + vec2<f32>(st.x, 0.0), 0.0);
    let s2 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv - vec2<f32>(st.x, 0.0), 0.0);
    let s3 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv + vec2<f32>(0.0, st.y), 0.0);
    let s4 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv - vec2<f32>(0.0, st.y), 0.0);
    let slabs = (s0 * 2.0 + s1 + s2 + s3 + s4) / 6.0;
    let dz_m = max((ndc.z - z_front) * h_strand_dom_u.params.x - 0.004, 0.0);
    if (dz_m <= 0.0) {
        return 1.0;
    }
    let w0 = clamp(dz_m / 0.045, 0.0, 1.0);
    let w1 = clamp((dz_m - 0.045) / 0.065, 0.0, 1.0);
    let w2 = clamp((dz_m - 0.11) / 0.11, 0.0, 1.0);
    let w3 = clamp((dz_m - 0.22) / 0.22, 0.0, 1.0);
    let tau = (slabs.x * w0 + slabs.y * w1 + slabs.z * w2 + slabs.w * w3) * h_strand_dom_u.params.y;
    return clamp(exp(-tau), 0.16, 1.0);
}

// SH9 environment irradiance (matches look_light.wgsl `lk_sh`).
fn hero_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x);
    e = e + look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// 3-cascade hardware PCF shadow visibility:
// - Cascade 0 (close-up LOD0 heroes, exact live-pose caster): 9-tap rotated Golden-Angle
//   Vogel-disk PCF with tight normal-offset bias -> silky soft facial/neck penumbrae with
//   ZERO pixelated stair-stepping or detached collar/nose seams!
// - Cascades 1 & 2 (mid/far): lean 2x2 bilinear tent with crowd-proxy safety margin.
fn hero_shadow_cascade(c: i32, world: vec3<f32>, ng: vec3<f32>) -> f32 {
    let b = look.cascade_bias[c];
    let nl = clamp(dot(ng, look.key_dir.xyz), 0.0, 1.0);
    let graz = 1.0 - smoothstep(0.02, 0.42, nl);
    let sin_t = sqrt(max(1.0 - nl * nl, 0.0));
    let nb = select(
        b.x + b.z * (1.65 * graz) + 0.028,
        b.x + (b.z * 1.45 + 0.009) * sin_t + 0.0055,
        c == 0,
    );
    let key_off = select(0.018, 0.006, c == 0);
    let p = world + ng * nb + look.key_dir.xyz * key_off;
    let clip = look.cascade_vp[c] * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let z = clip.z + b.y * (1.0 + select(1.8, 1.45, c == 0) * graz);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || z < 0.0 || z > 1.0) {
        return 1.0;
    }
    let dim = max(f32(textureDimensions(lk_shadow_map).x), 1.0);
    let texel = 1.0 / dim;
    if (c == 0) {
        // 9-tap deterministic Golden-Angle Vogel disk (Gaussian-weighted, 9 x 2x2 hardware PCF = 36 taps;
        // zero per-pixel white-noise rotation -> silky noise-free penumbra on static stills & 30 fps video!).
        let r_disk = (1.95 + 0.95 * graz) * texel;
        var acc = 0.0;
        var wsum = 0.0;
        for (var i = 0u; i < 9u; i = i + 1u) {
            let rn = sqrt((f32(i) + 0.5) / 9.0);
            let ang = f32(i) * 2.39996323 + 0.38;
            let off = vec2<f32>(cos(ang), sin(ang)) * (rn * r_disk);
            let suv = clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0));
            let w = exp(-1.15 * rn * rn);
            acc = acc + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, suv, c, z) * w;
            wsum = wsum + w;
        }
        return acc / max(wsum, 1e-4);
    }
    let h = (0.5 + 0.35 * graz) * texel;
    return 0.25 * (
        textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, -h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>( h, -h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h,  h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>( h,  h), c, z)
    );
}

// Commercial interior enclosure mask matching `look_light.wgsl::lk_sm_enclosure` (Bay Market).
// Returns 0.0 outdoors and ramps smoothly to 1.0 inside enclosed stores so heroes receive
// exact indoor exposure (sealing out 14:00 outdoor sun/sky/rim/fog that caused whiteout!).
fn hero_sm_enclosure(world: vec3<f32>) -> f32 {
    if (look.hemi_ground.w < 0.5) {
        return 0.0;
    }
    let floor_y = look.house_sky.w;
    let ceil_y = look.fog.w;
    if (world.y < floor_y - 0.25 || world.y > ceil_y + 0.05) {
        return 0.0;
    }
    let d = world.xz - look.house_sky.yz;
    let lx = dot(d, look.field.zw);
    let lz = dot(d, vec2<f32>(look.rim_dir.w, look.rim.w));
    if (lx < 0.0 || lx > 24.0 || lz < 0.0 || lz > 24.0) {
        return 0.0;
    }
    let in_y = smoothstep(floor_y - 0.25, floor_y - 0.02, world.y)
             * (1.0 - smoothstep(ceil_y - 0.12, ceil_y + 0.04, world.y));
    let in_box = smoothstep(0.0, 0.22, lx) * (1.0 - smoothstep(23.75, 24.0, lx))
               * smoothstep(0.0, 0.22, lz) * (1.0 - smoothstep(23.75, 24.0, lz));
    if (in_y * in_box <= 1e-4) {
        return 0.0;
    }
    let door_w = 1.0 - smoothstep(1.4, 2.6, abs(lx - 12.0));
    let z_reach = mix(2.9, 3.8, door_w);
    let depth_z = smoothstep(0.15, z_reach, lz);
    let depth_x = smoothstep(0.15, 2.7, lx);
    return in_y * in_box * mix(0.35, 1.0, depth_z * depth_x);
}

// Warm neutral commercial interior environment gradient matching `look_light.wgsl::lk_sm_env_rad`.
fn hero_sm_env_rad(r: vec3<f32>, sm_base: f32) -> vec3<f32> {
    let up = smoothstep(-0.15, 0.45, r.y);
    let ceil_hi = smoothstep(0.25, 0.85, r.y);
    let floor_col = vec3<f32>(0.65, 0.63, 0.60) * 0.34;
    let wall_col = vec3<f32>(0.53, 0.52, 0.50) * 0.44;
    let ceil_col = vec3<f32>(0.96, 0.94, 0.90) * 0.70;
    return mix(mix(floor_col, wall_col, up), ceil_col, ceil_hi) * sm_base;
}

fn hero_sun_vis(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    let sm_enc = hero_sm_enclosure(world);
    if (sm_enc > 0.98) {
        return 0.0;
    }
    if (look.key_dir.w <= 0.0) {
        return 1.0 - sm_enc;
    }
    let vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    var c = 0;
    if (vd > look.cascade_split.y) {
        c = 2;
    } else if (vd > look.cascade_split.x) {
        c = 1;
    }
    var s = hero_shadow_cascade(c, world, ng);
    // Cloud deck shadow transmittance matching sky_light_core.wgsl
    var cloud_t = 1.0;
    if (sky_on(skyu.flags.x, SKY_CLOUD_SHADOWS) && look.key_dir.y > 0.02) {
        let tc = sky_cshadow_at(sky_cshadow, sky_rep, world, look.key_dir.xyz, look.cam_pos.xyz, 0.0);
        let stratus = clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0);
        cloud_t = mix(tc, skyu.beam.x, stratus);
    } else {
        let stratus = clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0);
        cloud_t = mix(1.0, skyu.beam.x, stratus);
    }
    let fade = 1.0 - smoothstep(look.cascade_split.w, look.cascade_split.z, vd);
    return mix(1.0, s, look.key_dir.w * fade) * cloud_t * (1.0 - sm_enc * 0.96);
}

// Analytic split-sum DFG approximation (Karis 2014, matching look_light.wgsl).
fn hero_dfg(nv: f32, rough: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

// Height-correlated Smith GGX + Schlick Fresnel.
fn hero_ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, f0: vec3<f32>, rough: f32) -> vec3<f32> {
    let nv = max(dot(n, v), 1e-4);
    let nl = max(dot(n, l), 0.0);
    if (nl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let a = max(rough * rough, 0.0004);
    let a2 = a * a;
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / max(HERO_PI * denom * denom, 1e-7);
    let gv = nl * sqrt(a2 + (1.0 - a2) * nv * nv);
    let gl = nv * sqrt(a2 + (1.0 - a2) * nl * nl);
    let vis = 0.5 / max(gv + gl, 1e-5);
    let f = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
    return f * (d * vis);
}

// Charlie sheen for clothing microfibers & vellus peach-fuzz grazing backscatter.
fn hero_charlie_d(nh: f32, rough: f32) -> f32 {
    let a = clamp(rough * rough, 0.04, 1.0);
    let inv = 1.0 / a;
    let sin2 = max(1.0 - nh * nh, 0.0);
    return (2.0 + inv) * pow(sin2, 0.5 * inv) / (2.0 * HERO_PI);
}

// Environment specular reflection along `r` at `rough` (sky + cloud dome + night urban cityglow).
fn hero_env_radiance(r: vec3<f32>, rough: f32) -> vec3<f32> {
    let dome = lk_js_dome(r);
    let sh_rad = hero_sh(r) / HERO_PI;
    var env = mix(dome, sh_rad, clamp(rough * rough, 0.0, 1.0));
    // Volumetric cloud dome reflection when bound (>1x1)
    let cdims = textureDimensions(lk_cloud_refl);
    if (cdims.x > 1u && r.y > -0.05) {
        let du = normalize(vec3<f32>(r.x, max(r.y, 0.004), r.z));
        let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
        let cuv = vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
        let cl = textureSampleLevel(lk_cloud_refl, lk_ao_samp, cuv, rough * 4.0);
        env = mix(env, cl.rgb, cl.a * smoothstep(-0.02, 0.08, r.y) * 0.85);
    }
    // Urban horizon / ground bounce + subtle night skyglow reflection floor (prevents dead black night hair/eyes)
    let below = smoothstep(0.06, -0.18, r.y);
    let horiz_band = exp(-pow(r.y / 0.24, 2.0));
    let night_glow = (look.hemi_sky.xyz * (0.28 + 0.42 * smoothstep(-0.1, 0.6, r.y))
        + look.hemi_ground.xyz * (0.35 * horiz_band)) / HERO_PI;
    env = max(env, night_glow);
    env = mix(env, max(look.hemi_ground.xyz * 0.48, sh_rad), below * 0.70);
    let env_i = max(look.ambient.w, 0.34);
    return max(env * env_i, vec3<f32>(0.0));
}

// The sky a hero's skin, hair and cloth reflect is no brighter than the light that reaches them:
// `hero_env_radiance_at` sees the open dome, so the setting sun's glow behind a wall or down a
// street canyon lit a shaded head like gold chrome. Its luminance is held to
// `HERO_ENV_IRR_CAP` times the radiance of the surface's own fill `irr` (which carries the
// scene's ambient and occlusion), its hue kept.
const HERO_ENV_IRR_CAP: f32 = 1.5;
fn hero_env_occluded(env: vec3<f32>, irr: vec3<f32>) -> vec3<f32> {
    let cap = HERO_ENV_IRR_CAP * lk_luma(irr) / HERO_PI;
    let l = lk_luma(env);
    return select(env, env * (cap / max(l, 1e-6)), l > cap);
}

// World-aware environment reflection replacing bright outdoor blue sky with neutral indoor
// store lighting inside Bay Market (`hero_sm_enclosure(world)` matching `look_light.wgsl`).
fn hero_env_radiance_at(world: vec3<f32>, r: vec3<f32>, rough: f32) -> vec3<f32> {
    var env = hero_env_radiance(r, rough);
    let sm_enc = hero_sm_enclosure(world);
    if (sm_enc > 0.001) {
        let env_i = look.ambient.w * max(look.env_class.x, 0.45);
        let sky_ref = look.hemi_sky.xyz + look.ambient.xyz + hero_sh(vec3<f32>(0.0, 1.0, 0.0)) * env_i;
        // Match `look_light.wgsl:846,867`: ambient-volume (~0.18x indoors) x 0.18 -> ~0.034x outdoor sky!
        let sm_base = max(lk_luma(sky_ref) * 0.034, 0.018 / max(look.key.w, 0.25));
        env = mix(env, hero_sm_env_rad(r, sm_base), sm_enc);
    }
    return max(env, vec3<f32>(0.0));
}

// The screen-space bounce (the AO pass's rgb, previous frame) as irradiance: the city adds it as
// outgoing radiance `bounce x albedo` (look_light.wgsl), so pi times it here, its peak channel
// capped at dusk and night as there. (At 0.12 of it, a hero took a 26th of the light the crowd
// beside them takes back from a sunlit street and its walls.)
fn hero_ssgi_bounce(b: vec3<f32>) -> vec3<f32> {
    var bb = b;
    if (SF_AAA_BRDF) {
        let night_b = max(clamp(look.rooms_env.x, 0.0, 1.0), smoothstep(0.25, 0.75, skyu.night.z)) * (1.0 - smoothstep(-0.01, 0.08, look.sun.y));
        if (night_b > 0.001) {
            let b_cap = 0.032 / max(look.key.w, 0.5);
            let b_pk = max(max(b.r, b.g), b.b);
            if (b_pk > 1e-6) {
                bb = mix(bb, b * (b_cap * (b_pk / (b_pk + b_cap)) / b_pk), night_b);
            }
        }
    }
    return bb * HERO_PI;
}

// Indirect diffuse irradiance at `n` (warm-ground / cool-sky hemisphere + ambient + SH9),
// with horizontal urban-bounce floor (prevents crushed charcoal backlit shadow cheeks!),
// exact Bay Market interior enclosure sealing (`hero_sm_enclosure`), and 5-tap denoised SSAO.
fn hero_indirect_irradiance(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let sm_enc = hero_sm_enclosure(world);
    let out_w = 1.0 - sm_enc;
    // The city's fill (look_light.wgsl), as the crowd beside the hero takes it: the rig's two
    // hemispheres, its ambient and the sky's SH at the city's weight (the whole of it under the
    // physical daylight), and with the ambient volume (`--ambient-volume`) the volume's
    // irradiance: the sky the street's walls and lids hide replaced by the light off them
    // (ambient.wgsl `amb_irradiance`). With the open sky in shade a hero went grey and cool
    // beside the warm crowd (round 3, Castro). The volume's ground bounce is left to
    // `hskin_ground_bounce`, which measures the street itself in its place, as the crowd's does.
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    let env_e = hero_sh(n) * env_i;
    var irr_raw = hemi + look.ambient.xyz + env_e;
    if (amb_on()) {
        irr_raw = amb_irradiance(amb_sample(world, n), n, env_e);
    }
    // The scene's own fill, as the crowd is lit (no floor of the sun's light in the shade: a floor
    // proportional to the key once lit shaded hands and faces orange at golden hour).
    var irr = irr_raw;
    if (sm_enc > 0.001) {
        // Commercial interior enclosure matching `look_light.wgsl:846,863-870`:
        // `look_light` applies `--ambient-volume` (~0.18x indoors) BEFORE `0.18x` `sm_base` -> `~0.034x`!
        let sm_base = max(lk_luma(irr_raw) * 0.034, 0.018 / max(look.key.w, 0.25));
        let sm_bounce = mix(vec3<f32>(0.99, 0.96, 0.91), vec3<f32>(1.03, 1.01, 0.97), n.y * 0.5 + 0.5) * sm_base;
        irr = mix(irr, sm_bounce, sm_enc);
    }
    // (No hero probe here: its SH, held to the fill's luminance but keeping its own hue, mostly
    // the sky's, cooled and dimmed heroes in daylight shade against the crowd, which has no such
    // term (round 4, Castro: R/B 1.34 with it, 1.38 without, the crowd 1.48). The eyes still
    // reflect the probe.)
    // 5-tap denoised screen-space AO fetch (softened so raw GTAO noise never mottles smooth cheeks;
    // damp indoor bright-floor SSGI bleed `ao_s.rgb` cleanly by `out_w`!)
    if (look.ao_params.x > 0.5) {
        let clip = look.ao_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-3) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            // the previous frame's depth there must be this surface's (surfaces_ao_use.wgsl
            // `ao_fetch`): where it is not (a walker's last-frame place) it holds what was behind.
            let z_dims = vec2<i32>(textureDimensions(lk_ao_z));
            let z_prev = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(z_dims)), vec2<i32>(0), z_dims - 1), 0).r;
            let z_here = dot(world - look.ao_cam.xyz, look.ao_fwd.xyz);
            let z_ok = z_prev >= 0.0 && abs(z_prev - z_here) <= 0.04 * z_here + 0.12;
            if (z_ok && all(uv >= vec2<f32>(0.01)) && all(uv <= vec2<f32>(0.99))) {
                let ao_dims = max(vec2<f32>(textureDimensions(lk_ao)), vec2<f32>(1.0));
                let st = vec2<f32>(2.0) / ao_dims;
                let a0 = textureSampleLevel(lk_ao, lk_ao_samp, uv, 0.0);
                let a1 = textureSampleLevel(lk_ao, lk_ao_samp, uv + vec2<f32>(st.x, 0.0), 0.0);
                let a2 = textureSampleLevel(lk_ao, lk_ao_samp, uv - vec2<f32>(st.x, 0.0), 0.0);
                let a3 = textureSampleLevel(lk_ao, lk_ao_samp, uv + vec2<f32>(0.0, st.y), 0.0);
                let a4 = textureSampleLevel(lk_ao, lk_ao_samp, uv - vec2<f32>(0.0, st.y), 0.0);
                let ao_s = (a0 * 2.0 + a1 + a2 + a3 + a4) / 6.0;
                irr = irr * mix(1.0, clamp(ao_s.a, 0.65, 1.0), mix(0.24, 0.52, sm_enc)) + hero_ssgi_bounce(ao_s.rgb) * out_w;
            }
        }
    }
    return max(irr, vec3<f32>(0.0));
}

// Clustered local light lookup (streetlamps, headlamps, shop windows, supermarket LEDs).
fn hero_light_cluster(world: vec3<f32>) -> vec2<u32> {
    if (!sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u) {
        return vec2<u32>(0u, 0u);
    }
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz < skyu.cluster.x || vz > skyu.cluster.y) {
        return vec2<u32>(0u, 0u);
    }
    let vx = dot(rel, skyu.cam_right.xyz);
    let vy = dot(rel, skyu.cam_up.xyz);
    let ndc = vec2<f32>(vx / (vz * skyu.cluster.z * skyu.cluster.w), vy / (vz * skyu.cluster.z));
    let gr = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(gr.x), 0.0, f32(gr.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(gr.y), 0.0, f32(gr.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(gr.z), 0.0, f32(gr.z) - 1.0));
    let c = (tz * gr.y + ty) * gr.x + tx;
    return vec2<u32>(gr.x * gr.y * gr.z + c * HERO_CLUSTER_CAP, min(sky_clusters[c], HERO_CLUSTER_CAP));
}

// A frame light's luminaire shape toward a hero, as the city shapes it for every other surface
// (sky_light.wgsl `sky_local_lights_ao`, the copies below kept to its constants): a street
// lamp's batwing (the cinematic look's cobra head), a headlamp's low beam with its cut-off and
// the near field's falloff, a rear lamp's lens field, a spot's cone. A plain cone for the
// headlamps lit a hero's back from a car behind them at the beam's peak (a glowing back at
// night, 2.4x the lamp-lit pavement).
const HERO_COBRA_GAIN: f32 = 2.2;
const HERO_COBRA_ALONG_COS: vec2<f32> = vec2<f32>(0.4694716, 0.1391731);
const HERO_COBRA_ACROSS_COS: vec2<f32> = vec2<f32>(0.7431448, 0.3420201);
const HERO_COBRA_ROUND: f32 = 0.5;
const HERO_BEAM_CUT: vec2<f32> = vec2<f32>(0.4, 0.0);
const HERO_BEAM_STEP: f32 = 2.0;
const HERO_BEAM_EDGE: f32 = 0.35;
const HERO_BEAM_GLARE: f32 = 0.031;
const HERO_BEAM_HOT: vec2<f32> = vec2<f32>(1.5, 7.0);
const HERO_BEAM_SPREAD: f32 = 0.18;
const HERO_HEAD_STRAY: vec3<f32> = vec3<f32>(4.0, 10.0, 0.0031);

fn hero_cobra(l: vec3<f32>, dir: vec3<f32>) -> f32 {
    let c = l.y;
    let ax = dir.xz;
    var along2 = HERO_COBRA_ROUND;
    if (dot(ax, ax) > 1e-6) {
        let hd = -l.xz;
        let k = dot(hd, ax);
        along2 = k * k / max(dot(hd, hd) * dot(ax, ax), 1e-12);
    }
    let lo = mix(HERO_COBRA_ACROSS_COS.x, HERO_COBRA_ALONG_COS.x, along2);
    let hi = mix(HERO_COBRA_ACROSS_COS.y, HERO_COBRA_ALONG_COS.y, along2);
    return (1.0 + HERO_COBRA_GAIN * max(1.0 - c * c, 0.0) * along2) * smoothstep(hi, lo, c);
}

fn hero_head_glare(glare: f32, dep: f32) -> f32 {
    return mix(glare, HERO_HEAD_STRAY.z, smoothstep(HERO_HEAD_STRAY.x, HERO_HEAD_STRAY.y, -dep));
}

fn hero_low_beam(dep: f32, h: f32) -> f32 {
    let cut = mix(HERO_BEAM_CUT.x, HERO_BEAM_CUT.y, smoothstep(0.0, HERO_BEAM_STEP, h));
    let under = smoothstep(cut, cut + HERO_BEAM_EDGE, dep);
    let x = (h - HERO_BEAM_HOT.x) / HERO_BEAM_HOT.y;
    let hot = HERO_BEAM_SPREAD + (1.0 - HERO_BEAM_SPREAD) * exp(-x * x);
    let fall = select(1.0, (2.5 / max(dep, 1e-3)) * (2.5 / max(dep, 1e-3)), dep > 2.5);
    return mix(hero_head_glare(HERO_BEAM_GLARE, dep), hot * fall, under);
}

fn hero_local_light_e(li: HeroSkyLight, l: vec3<f32>, dist: f32) -> f32 {
    // Physical area-light radius floor prevents 1/r^2 singularities when an NPC stands within
    // centimetres of a streetlamp, parked car headlamp, or shop display emitter!
    let d2 = max(dist * dist + li.size * li.size * 0.5, 0.25);
    let w = clamp(1.0 - pow(dist / max(li.range, 0.1), 4.0), 0.0, 1.0);
    let ca = dot(-l, li.dir);
    let cine = SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
    var shape = 1.0;
    if (li.kind == 0u) {
        shape = (1.0 + 1.5 * (1.0 - ca * ca)) * smoothstep(li.cos_outer, li.cos_inner, ca);
        if (cine) {
            shape = hero_cobra(l, li.dir);
        }
    } else if (li.kind == 1u) {
        let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
        var vert = 1.0;
        if (dep < 0.6) {
            vert = hero_head_glare(0.031, dep);
        } else if (dep < 1.3) {
            vert = mix(0.031, 1.0, (dep - 0.6) / 0.7);
        } else if (dep > 2.5) {
            vert = (2.5 / dep) * (2.5 / dep);
        }
        let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
        let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
        let side = smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
        let near = clamp(max(dist, 0.4) / 6.5, 0.0, 1.0);
        if (cine) {
            let hr = vec2<f32>(-ha.y, ha.x);
            vert = hero_low_beam(dep, atan2(dot(hl, hr), dot(hl, ha)) * 57.29578);
        }
        shape = vert * side * near * near;
    } else if (li.kind >= 3u) {
        shape = smoothstep(li.cos_outer, li.cos_inner, ca);
        if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
            shape = sf_rear_lamp_shape(-l, li.dir);
        }
    }
    let raw_e = li.intensity * shape * w * w / d2;
    return min(raw_e, 14.0);
}

// Range + aerial fog factor [0..1] (0 = clear, 1 = full fog) matching the city pass,
// sealed cleanly inside enclosed commercial interiors (`hero_sm_enclosure`).
fn hero_fog_factor(world: vec3<f32>) -> f32 {
    let sm_enc = hero_sm_enclosure(world);
    if (sm_enc > 0.98) {
        return 0.0;
    }
    let vd = length(world - look.cam_pos.xyz);
    let dh = world.y - look.cam_pos.y;
    let fd = select(vd, vd * sky_path_density(dh), skyu.flags.x != 0u);
    return smoothstep(look.fog.x, look.fog.y, fd) * (1.0 - sm_enc);
}

// Range + aerial fog matching the city pass.
fn hero_apply_fog(world: vec3<f32>, col: vec3<f32>) -> vec3<f32> {
    return mix(col, look.fog_color.xyz, hero_fog_factor(world));
}

// Scene EV100 proxy derived from look exposure + key luminance (used by live pupil dilation).
fn hero_scene_ev100() -> f32 {
    let key_l = lk_luma(look.key.xyz) + lk_luma(look.hemi_sky.xyz) * 0.5;
    // Roughly 0 at night, ~12-15 in bright SF daylight
    return clamp(log2(max(key_l * 18.0, 0.0625)) + 6.0, 0.0, 16.0);
}

// Interleaved Gradient Noise (Jimenez 2014) for temporal stochastic alpha / dithering.
fn hero_ign(px: vec2<f32>, frame: f32) -> f32 {
    let p = px + vec2<f32>(frame * 5.588238, frame * 5.588238);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Hash helper for micro-detail procedural fallbacks.
fn hero_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Classify legacy Rocketbox ORM roughness when vertex carries HERO_ROLE_UNKNOWN.
fn hero_fallback_role(rough: f32) -> u32 {
    if (rough >= 0.47 && rough < 0.53) {
        return HERO_ROLE_FACE_SKIN;
    }
    if (rough >= 0.53 && rough < 0.58) {
        return HERO_ROLE_BODY_SKIN;
    }
    if (rough >= 0.42 && rough < 0.47) {
        return HERO_ROLE_HAIR;
    }
    if (rough >= 0.75 && rough < 0.95) {
        return HERO_ROLE_CLOTH;
    }
    return HERO_ROLE_GEAR;
}
