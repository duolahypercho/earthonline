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

// HeroInstance::rig_info.w flags (locked with eo-agents #92, #116, #155).
const HERO_IFLAG_MORPHS: u32 = 1u;
const HERO_IFLAG_HD_HEAD: u32 = 2u;
const HERO_IFLAG_SEATED: u32 = 8u;
const HERO_IFLAG_IN_BORE: u32 = 256u;
const HERO_IFLAG_IS_MALE: u32 = 512u;
const HERO_CLOTH_KIND_SHIFT: u32 = 10u;
const HERO_IFLAG_HAS_HD_BODY: u32 = 4096u;
const HERO_AGE_SHIFT: u32 = 13u;
// (`--npc-realism`; packed in unused bits 18..23 of HeroInstance::rig_info.w, zero extra bytes)
const HERO_IFLAG_SWEAT_SHIFT: u32 = 18u;
const HERO_IFLAG_SWEAT_MASK: u32 = 0x3c0000u;
const HERO_IFLAG_SHELTERED: u32 = 4194304u;
const HERO_IFLAG_EXPLICIT_WETNESS: u32 = 8388608u;
// Renderer-only bits of rig_info.y alongside the joint count.
const HERO_JOB_REDUCED: u32 = 1u << 31u;
const HERO_JOB_PORTRAIT: u32 = 1u << 30u;

fn hero_is_portrait(flags: u32) -> bool {
    return HF_PORTRAIT && (flags & HERO_JOB_PORTRAIT) != 0u;
}

// The legacy rim stands in for opposite-sky light. Match the world shader's
// controls and the ambient volume's visibility before applying a material lobe.
fn hero_rim_radiance_iv(world: vec3<f32>, n: vec3<f32>, iv: IvEval) -> vec3<f32> {
    if (SF_TRUE_DARK || SF_GAME_CINEMATIC || SF_OPTICS_PBR || SF_PHOTOREAL
        || !any(look.rim.xyz > vec3<f32>(0.0))) {
        return vec3<f32>(0.0);
    }
    var visible = 1.0 - hero_sm_enclosure_iv(world, iv);
    if (visible > 0.0 && amb_on() && amb_ol_on()) {
        visible *= 1.0 - amb_rim_hidden(amb_sample(world, n), look.rim_dir.xyz);
    }
    return look.rim.xyz * visible;
}

// Project the remaining legacy rim onto the sky hemisphere as diffuse fill.
fn hero_sky_fill(n: vec3<f32>, rim: vec3<f32>) -> vec3<f32> {
    let up = max(look.rim_dir.y, 0.0);
    let sky = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    return rim * (up * sky / HERO_PI);
}
fn hero_hair_reflection(n: vec3<f32>, t: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let perpendicular = v - t * dot(v, t);
    let length_sq = dot(perpendicular, perpendicular);
    let radial = perpendicular * inverseSqrt(max(length_sq, 1e-8));
    let axis = select(n, radial, length_sq > 1e-8);
    return reflect(-v, normalize(mix(n, axis, 0.55)));
}

const HERO_MELANIN_SHIFT: u32 = 24u;

// Source fibre kinds encoded as world_thick.w = 2.0 + kind.
const HERO_GROOM_FLYAWAY: u32 = 1u;
const HERO_GROOM_EYEBROW: u32 = 2u;
const HERO_GROOM_EYELASH: u32 = 3u;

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
    // HERO_CLOTH_RECORDS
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

const HERO_CLUSTER_CAP: u32 = 64u;

// Group 0: Hero character resources.
@group(0) @binding(0) var<uniform> hframe: HeroFrame;
@group(0) @binding(1) var<storage, read> h_instances: array<HeroInstance>;
@group(0) @binding(2) var<storage, read> h_materials: array<HeroMaterial>;
// Measured ordinary surface atlas shared by all distance tiers.
@group(0) @binding(3) var h_atlas_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var h_atlas_normal: texture_2d_array<f32>;
@group(0) @binding(5) var h_atlas_orm: texture_2d_array<f32>;
// Dedicated 1K/2K HD Head & Hair texture arrays (`--people-hd-head`, 1x1 stand-in when off)
@group(0) @binding(6) var h_hd_albedo: texture_2d_array<f32>;
@group(0) @binding(7) var h_hd_normal: texture_2d_array<f32>;
@group(0) @binding(8) var h_hd_hair_albedo: texture_2d_array<f32>;
@group(0) @binding(9) var h_hd_hair_aux: texture_2d_array<f32>;
@group(0) @binding(15) var h_samp_clamp: sampler;
@group(0) @binding(16) var h_samp_repeat: sampler;
// Deep Opacity Map uniform (96 bytes, shared with `people_strands.rs`).
struct HeroStrandDomUniform {
    light_vp: mat4x4<f32>,
    // x = depth_span_m (light far - near), y = sigma_hair, z = inactive (0), active (1), measured scalp (2 + compact slot), w = texel_size
    params: vec4<f32>,
    // xyz = cluster center, w = cluster radius
    bounds: vec4<f32>,
};

// v2/v3 AAA Character Detail: native 2K Body Albedo (A = exposed-skin mask) & Body Normal + woven cloth + fur fiber shells
@group(0) @binding(17) var h_hd_body_albedo: texture_2d_array<f32>;
@group(0) @binding(18) var h_hd_body_normal: texture_2d_array<f32>;
@group(0) @binding(19) var h_cloth_weave: texture_2d<f32>;
@group(0) @binding(20) var h_fur_shells: texture_2d<f32>;
// Skin detail, local street probe and strand DOM (1x1 stand-ins when off)
@group(0) @binding(21) var h_skin_aux: texture_2d_array<f32>;
@group(0) @binding(22) var h_wrinkle_normal: texture_2d_array<f32>;
@group(0) @binding(23) var<storage, read> h_morph_weights: array<vec4<f32>>;
@group(0) @binding(24) var h_probe_cube: texture_2d_array<f32>;
@group(0) @binding(25) var<storage, read> h_probe_sh: array<vec4<f32>>;
@group(0) @binding(26) var h_strand_dom_depth: texture_depth_2d;
@group(0) @binding(27) var h_strand_dom_slab: texture_2d<f32>;
@group(0) @binding(28) var<uniform> h_strand_dom_u: HeroStrandDomUniform;
// Per-hero hoisted 6-tap street ground-bounce irradiance (computed once per active hero in `people_hero_ground_bounce.wgsl`).
@group(0) @binding(29) var<storage, read> h_ground_bounce: array<vec4<f32>>;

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
// (look_ext.wgsl 13-18, 25) ambient volume, local cubemap probe grid, light shadows, and InteriorVolumes.
@group(1) @binding(13) var lx_ambient_volume: texture_3d<f32>;
@group(1) @binding(14) var lx_ambient_plane: texture_2d<f32>;
@group(1) @binding(15) var lx_probe_grid: texture_2d_array<f32>;
@group(1) @binding(16) var<storage, read> lx_probe_table: array<vec4<f32>>;
@group(1) @binding(17) var lx_light_shadow_atlas: texture_depth_2d_array;
@group(1) @binding(18) var<storage, read> lx_light_shadow_table: array<vec4<f32>>;
@group(1) @binding(20) var lk_atmo_view: texture_2d<f32>;
@group(1) @binding(23) var lk_cloud_refl: texture_2d<f32>;
@group(1) @binding(25) var<storage, read> lx_interiors: array<InteriorVolume>;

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

// (`--npc-realism`) Effective per-person rain wetness [0..1] respecting umbrella/awning shelter,
// interior sky sealing, tunnel bores, and authoritative `hair_dynamics.w` wetness.
// When `HF_NPC_REALISM == false`, returns exact prior global `skyu.wet.x`.
fn hero_effective_wetness(inst: HeroInstance, sky_seal: f32) -> f32 {
    let sky_raw = clamp(select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET)), 0.0, 1.0);
    if (!HF_NPC_REALISM) {
        return sky_raw;
    }
    let iflags = inst.rig_info.w;
    let sheltered = (iflags & HERO_IFLAG_SHELTERED) != 0u;
    if ((iflags & HERO_IFLAG_EXPLICIT_WETNESS) != 0u) {
        return clamp(inst.hair_dynamics.w * select(1.0, 0.15, sheltered), 0.0, 1.0);
    }
    let in_bore = (iflags & HERO_IFLAG_IN_BORE) != 0u;
    let outdoor = 1.0 - max(clamp(sky_seal, 0.0, 1.0), select(0.0, 1.0, in_bore));
    let inst_wet = clamp(inst.hair_dynamics.w, 0.0, 1.0);
    // `pose_pool.rs` scales `hair_dynamics.w` to `0.25 * rain` under umbrellas; respect it directly
    // instead of clobbering it with `max(sky_raw, inst_wet)`.
    let base_wet = select(sky_raw, inst_wet, inst_wet > 0.001);
    return clamp(base_wet * outdoor * select(1.0, 0.12, sheltered), 0.0, 1.0);
}

// (`--npc-realism`) Per-person physiological exertion sweat [0..1]: prefers 4-bit packed
// `rig_info.w` bits 18..21 (`pack_hero_realism`), falling back smoothly to strong flush + motion inertia.
fn hero_sweat_exertion(inst: HeroInstance) -> f32 {
    if (!HF_NPC_REALISM) {
        return 0.0;
    }
    let packed = f32((inst.rig_info.w >> HERO_IFLAG_SWEAT_SHIFT) & 15u) / 15.0;
    if (packed > 0.001) {
        return packed;
    }
    let flush_heat = smoothstep(0.32, 0.95, inst.physiology.x) * 0.55;
    let motion_heat = smoothstep(0.06, 0.16, length(inst.hair_dynamics.xyz)) * 0.35;
    return clamp(flush_heat + motion_heat, 0.0, 0.85);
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

// (`--npc-realism`) Physically top-down graded rain soak factor [0..1] from crown/shoulders down to
// hem: shoulders, collar, and crown soak and darken fastest while lower legs and under-arm creases
// remain noticeably drier in early/moderate rain, with subtle wet-pavement hem wicking near ankles.
fn hero_rain_height_grade(rain_wet: f32, h_local: f32, scale: f32, n_y: f32, ao: f32) -> f32 {
    let up_expo = smoothstep(-0.18, 0.58, n_y);
    if (!HF_NPC_REALISM) {
        return rain_wet * mix(0.30, 1.0, up_expo);
    }
    let h_norm = clamp(max(h_local, 0.0) / max(scale * 1.72, 0.5), 0.0, 1.0);
    let top_grade = mix(0.30, 1.0, smoothstep(0.18, 0.82, h_norm));
    let shoulder_cap = smoothstep(0.66, 0.86, h_norm) * up_expo;
    let hem_wick = (1.0 - smoothstep(0.05, 0.16, h_norm)) * smoothstep(0.35, 0.85, rain_wet) * 0.22;
    let crease_shield = mix(0.56, 1.0, smoothstep(0.45, 0.88, ao));
    let soak_profile = clamp(top_grade * mix(0.24, 1.0, up_expo) * crease_shield + shoulder_cap * 0.28 + hem_wick, 0.08, 1.0);
    return clamp(rain_wet * pow(soak_profile, mix(1.45, 0.78, rain_wet)), 0.0, 1.0);
}

// (`--npc-realism`) Live mouth-opening weight [0..1] derived from ARKit jaw/lip + speech viseme morphs.
fn hero_mouth_open_weight(slot: u32, iflags: u32) -> f32 {
    if (!HF_NPC_REALISM || (iflags & HERO_IFLAG_MORPHS) == 0u) {
        return 0.0;
    }
    let w_jaw = clamp(hero_morph_w(slot, 39u), 0.0, 1.0);
    let w_close = clamp(hero_morph_w(slot, 41u), 0.0, 1.0);
    let w_lower = clamp(max(hero_morph_w(slot, 48u), hero_morph_w(slot, 49u)), 0.0, 1.0);
    let w_upper = clamp(max(hero_morph_w(slot, 62u), hero_morph_w(slot, 63u)), 0.0, 1.0);
    let w_vowel = clamp(max(hero_morph_w(slot, 10u), max(hero_morph_w(slot, 11u), hero_morph_w(slot, 13u))), 0.0, 1.0);
    return clamp(max(w_jaw * (1.0 - 0.72 * w_close), max(w_vowel * 0.78, (w_lower + w_upper) * 0.48)), 0.0, 1.0);
}

// (`--npc-realism`) Signed bi-directional vascular response in [-1..+1]:
//   > 0: anger / brawl / exertion hemoglobin flush (vasodilation across cheeks, ears, neck)
//   < 0: adrenaline fear pallor / shock / cold SF fog vasoconstriction (drains warm cheek/lip blood)
fn hero_vascular_tone(slot: u32, inst: HeroInstance) -> f32 {
    let fog_cold = clamp(skyu.cloud4.z * 140.0, 0.0, 0.35);
    if (!HF_NPC_REALISM) {
        return clamp(inst.physiology.x - select(0.0, fog_cold * 0.42, inst.physiology.x <= 0.05), -0.5, 1.0);
    }
    var raw = clamp(inst.physiology.x, -1.0, 1.0);
    if (raw <= 0.05 && (inst.rig_info.w & HERO_IFLAG_MORPHS) != 0u) {
        // Infer sympathetic adrenaline pallor from live wide-eyed terror / grimace morph triad.
        let eye_wide = clamp(max(hero_morph_w(slot, 35u), hero_morph_w(slot, 36u)), 0.0, 1.0);
        let brow_in = clamp(hero_morph_w(slot, 17u), 0.0, 1.0);
        let m_stretch = clamp(max(hero_morph_w(slot, 60u), hero_morph_w(slot, 61u)), 0.0, 1.0);
        let morph_fear = clamp(eye_wide * 0.55 + brow_in * 0.30 + m_stretch * 0.35 - 0.25, 0.0, 0.75);
        raw = min(raw, -morph_fear);
    }
    return clamp(raw - select(0.0, fog_cold * 0.42, raw <= 0.05), -1.0, 1.0);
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
    if (!HF_STRAND_HAIR || h_strand_dom_u.params.z < 0.5 ||
        (h_strand_dom_u.params.z >= 2.0 && look.key_dir.w <= 0.0)) {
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
    // At or in front of the coverage bias all four weights are zero.
    let dz_m = max((ndc.z - z_front) * h_strand_dom_u.params.x - 0.004, 0.0);
    if (dz_m <= 0.0) {
        return 1.0;
    }
    let st = vec2<f32>(h_strand_dom_u.params.w * 0.5);
    let s0 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv, 0.0);
    let s1 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv + vec2<f32>(st.x, 0.0), 0.0);
    let s2 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv - vec2<f32>(st.x, 0.0), 0.0);
    let s3 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv + vec2<f32>(0.0, st.y), 0.0);
    let s4 = textureSampleLevel(h_strand_dom_slab, h_samp_clamp, uv - vec2<f32>(0.0, st.y), 0.0);
    let slabs = (s0 * 2.0 + s1 + s2 + s3 + s4) / 6.0;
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
// - Cascade 0 close-up (`dist < 8.5 m`, exact live-pose caster): 9-tap rotated Golden-Angle
//   Vogel-disk PCF with tight normal-offset bias -> silky soft facial/neck penumbrae with
//   ZERO pixelated stair-stepping or detached collar/nose seams!
// - Cascade 0 mid-distance (`>= 8.5 m`) & Cascades 1 & 2: lean 2x2 bilinear tent.
fn hero_shadow_cascade_dist(c: i32, world: vec3<f32>, ng: vec3<f32>, dist: f32) -> f32 {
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
    let z_lsb = select(0.0, -1.5 / 65535.0, SF_Z_STABILIZE);
    let z = clip.z + b.y * (1.0 + select(1.8, 1.45, c == 0) * graz) + z_lsb;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || z < 0.0 || z > 1.0) {
        return 1.0;
    }
    let dim = max(f32(textureDimensions(lk_shadow_map).x), 1.0);
    let texel = 1.0 / dim;
    if (c == 0 && dist < 8.5) {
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
    let h = select((0.5 + 0.35 * graz) * texel, (0.95 + 0.45 * graz) * texel, c == 0);
    return 0.25 * (
        textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h, -h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>( h, -h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>(-h,  h), c, z)
      + textureSampleCompareLevel(lk_shadow_map, lk_shadow_cmp, uv + vec2<f32>( h,  h), c, z)
    );
}

fn hero_shadow_cascade(c: i32, world: vec3<f32>, ng: vec3<f32>) -> f32 {
    return hero_shadow_cascade_dist(c, world, ng, 0.0);
}

// Legacy 24x24 m Bay Market enclosure fallback strictly for `--no-interior-volumes` kill-switch parity.
fn hero_legacy_sm_enclosure(world: vec3<f32>) -> f32 {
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

// Evaluate `InteriorVolume` ONCE per fragment so `hero_sm_enclosure_iv`, `hero_sun_vis_iv`,
// `hero_indirect_irradiance_iv`, `hero_env_radiance_at_iv`, and `hero_apply_fog_iv` never repeat it.
fn hero_eval_iv(world: vec3<f32>) -> IvEval {
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        return iv_eval(world);
    }
    return iv_empty();
}

// Unified multi-volume interior enclosure mask (`iv_eval(world)` across Embarcadero, Bay Market,
// Conservatory, Toll Plaza, Bay Bridge lower deck, and Ferry Arcade), falling back to the legacy
// 24x24 m Bay Market box only when `--no-interior-volumes` is active.
fn hero_sm_enclosure_iv(world: vec3<f32>, iv: IvEval) -> f32 {
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        return max(iv.seal_sky, iv.seal_sun);
    }
    return hero_legacy_sm_enclosure(world);
}

fn hero_sm_enclosure(world: vec3<f32>) -> f32 {
    return hero_sm_enclosure_iv(world, hero_eval_iv(world));
}

// Legacy analytical interior environment gradient (used only when `--no-interior-volumes` is active).
fn hero_sm_env_rad(r: vec3<f32>, sm_base: f32) -> vec3<f32> {
    let up = smoothstep(-0.15, 0.45, r.y);
    let ceil_hi = smoothstep(0.25, 0.85, r.y);
    let floor_col = vec3<f32>(0.65, 0.63, 0.60) * 0.34;
    let wall_col = vec3<f32>(0.53, 0.52, 0.50) * 0.44;
    let ceil_col = vec3<f32>(0.96, 0.94, 0.90) * 0.70;
    return mix(mix(floor_col, wall_col, up), ceil_col, ceil_hi) * sm_base;
}

const HERO_PG_ENTRY: u32 = 2u;

// Lagarde (2012) ray-AABB parallax correction for interior cubemap probes (`probe_grid.wgsl::pg_box_parallax`).
fn hero_pg_box_parallax(world: vec3<f32>, r: vec3<f32>, probe_pos: vec3<f32>, box_min: vec3<f32>, box_max: vec3<f32>) -> vec3<f32> {
    let rd = normalize(r);
    let safe_r = select(rd, vec3<f32>(1e-5), abs(rd) < vec3<f32>(1e-5));
    let inv_r = vec3<f32>(1.0) / safe_r;
    let t0 = (box_min - world) * inv_r;
    let t1 = (box_max - world) * inv_r;
    let tmax = max(t0, t1);
    let dist = max(min(min(tmax.x, tmax.y), tmax.z), 0.15);
    let hit_pos = world + rd * dist;
    return normalize(hit_pos - probe_pos);
}

fn hero_pg_sample_entry(entry_idx: u32, d: vec3<f32>, lod: f32) -> vec3<f32> {
    let a = abs(d);
    var f = 0u;
    var fw = vec3<f32>(1.0, 0.0, 0.0);
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (a.x >= a.y && a.x >= a.z) {
        f = select(1u, 0u, d.x > 0.0);
        fw = vec3<f32>(sign(d.x), 0.0, 0.0);
    } else if (a.y >= a.z) {
        f = select(3u, 2u, d.y > 0.0);
        fw = vec3<f32>(0.0, sign(d.y), 0.0);
        up = vec3<f32>(0.0, 0.0, -sign(d.y));
    } else {
        f = select(5u, 4u, d.z > 0.0);
        fw = vec3<f32>(0.0, 0.0, sign(d.z));
    }
    let right = cross(fw, up);
    let k = 1.0 / max(dot(d, fw), 1e-6);
    let h = 0.5 * exp2(ceil(lod) - lx_probe_table[iv_nu(d.x)].y);
    let uv = clamp(vec2<f32>(dot(d, right) * k * 0.5 + 0.5, 0.5 - dot(d, up) * k * 0.5), vec2<f32>(h), vec2<f32>(1.0 - h));
    let q = lx_probe_table[HERO_PG_ENTRY + 2u * entry_idx + 1u];
    let l0 = i32(q.x + 0.5) * 6 + i32(f);
    var c = textureSampleLevel(lx_probe_grid, sky_rep, uv, l0, lod).rgb * q.z;
    if (q.z < 1.0) {
        let l1 = i32(q.y + 0.5) * 6 + i32(f);
        c = c + textureSampleLevel(lx_probe_grid, sky_rep, uv, l1, lod).rgb * (1.0 - q.z);
    }
    return c;
}

// Parallax-corrected local interior cubemap lookup matching `probe_grid.wgsl::pg_sample_interior`.
fn hero_pg_sample_interior(
    world: vec3<f32>,
    r: vec3<f32>,
    rough: f32,
    box_min: vec3<f32>,
    box_max: vec3<f32>,
    slot_hint: f32,
) -> vec4<f32> {
    let nu = iv_nu(world.y);
    let hdr = lx_probe_table[nu];
    let n = u32(hdr.x + 0.5);
    if (n == 0u || textureNumLayers(lx_probe_grid) < 6u) {
        return vec4<f32>(0.0);
    }
    let b_lo = box_min - vec3<f32>(2.0);
    let b_hi = box_max + vec3<f32>(2.0);
    let has_box = all(box_max > box_min + vec3<f32>(0.25));
    var w1 = 0.0;
    var w2 = 0.0;
    var i1 = 0u;
    var i2 = 0u;
    var p1 = vec3<f32>(0.0);
    var p2 = vec3<f32>(0.0);
    var cov = 0.0;
    for (var e = 0u; e < n; e = e + 1u) {
        let pe = lx_probe_table[HERO_PG_ENTRY + 2u * e];
        if (pe.w <= 0.001) {
            continue;
        }
        if (has_box && (any(pe.xyz < b_lo) || any(pe.xyz > b_hi))) {
            continue;
        }
        let dv = world - pe.xyz;
        let d2 = dot(dv, dv);
        let w = pe.w / (d2 + 9.0);
        cov = max(cov, pe.w);
        if (w > w1) {
            w2 = w1;
            i2 = i1;
            p2 = p1;
            w1 = w;
            i1 = e;
            p1 = pe.xyz;
        } else if (w > w2) {
            w2 = w;
            i2 = e;
            p2 = pe.xyz;
        }
    }
    if (w1 <= 0.0 && slot_hint >= 0.0) {
        let hi = u32(slot_hint + 0.5);
        if (hi < n) {
            let pe = lx_probe_table[HERO_PG_ENTRY + 2u * hi];
            if (pe.w > 0.001) {
                w1 = pe.w;
                i1 = hi;
                p1 = pe.xyz;
                cov = pe.w;
            }
        }
    }
    if (w1 <= 0.0) {
        return vec4<f32>(0.0);
    }
    let lod = clamp(hdr.y + 2.0 * log2(max(1.16 * max(rough, 0.04), 1e-4)), 0.0, hdr.z);
    let d1 = select(normalize(r), hero_pg_box_parallax(world, r, p1, box_min, box_max), has_box);
    var rad = hero_pg_sample_entry(i1, d1, lod);
    if (rough <= 0.48 && w2 > 0.001 * w1) {
        let d2 = select(normalize(r), hero_pg_box_parallax(world, r, p2, box_min, box_max), has_box);
        let rad2 = hero_pg_sample_entry(i2, d2, lod);
        rad = mix(rad, rad2, w2 / (w1 + w2));
    }
    return vec4<f32>(max(rad, vec3<f32>(0.0)), clamp(cov, 0.0, 1.0));
}

fn hero_sun_vis_iv(world: vec3<f32>, ng: vec3<f32>, dist: f32, iv: IvEval) -> f32 {
    return hero_key_vis_iv(world, ng, dist, iv, 1.0);
}

// Apply a subject's visibility before the shared strength, cloud and interior terms.
fn hero_key_vis_iv(world: vec3<f32>, ng: vec3<f32>, dist: f32, iv: IvEval, inset_limit: f32) -> f32 {
    var seal_sun = 0.0;
    var use_iv = false;
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        seal_sun = iv.seal_sun;
        use_iv = true;
    } else {
        seal_sun = hero_legacy_sm_enclosure(world);
    }
    if (seal_sun > select(0.98, 0.995, use_iv)) {
        return 0.0;
    }
    if (look.key_dir.w <= 0.0) {
        return 1.0 - seal_sun;
    }
    let vd = dot(world - look.cam_pos.xyz, look.cam_fwd.xyz);
    var c = 0;
    if (vd > look.cascade_split.y) {
        c = 2;
    } else if (vd > look.cascade_split.x) {
        c = 1;
    }
    let s = min(inset_limit, hero_shadow_cascade_dist(c, world, ng, dist));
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
    let sun_keep = select(1.0 - seal_sun * 0.96, 1.0 - seal_sun, use_iv);
    return mix(1.0, s, look.key_dir.w * fade) * cloud_t * sun_keep;
}

fn hero_sun_vis(world: vec3<f32>, ng: vec3<f32>) -> f32 {
    return hero_sun_vis_iv(world, ng, length(world - hframe.cam_pos.xyz), hero_eval_iv(world));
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
    // (`--ms-ggx`, brdf.rs) the shared multiple-scattering term (1 when off)
    return f * (d * vis) * lk_ms_comp(f0, nv, rough);
}

// Charlie sheen for clothing microfibers & vellus peach-fuzz grazing backscatter.
fn hero_charlie_d(nh: f32, rough: f32) -> f32 {
    let a = clamp(rough * rough, 0.04, 1.0);
    let inv = 1.0 / a;
    let sin2 = max(1.0 - nh * nh, 0.0);
    return (2.0 + inv) * pow(sin2, 0.5 * inv) / (2.0 * HERO_PI);
}

// Environment specular reflection along `r` at `rough` (sky + cloud dome + night urban cityglow).
fn hero_env_radiance(r: vec3<f32>, rough: f32, physical: bool) -> vec3<f32> {
    let dome = lk_js_dome(r);
    let sh_rad = hero_sh(r) / HERO_PI;
    var env = mix(dome, sh_rad, clamp(rough * rough, 0.0, 1.0));
    // Volumetric cloud dome reflection when bound (>1x1)
    let cdims = textureDimensions(lk_cloud_refl);
    var cloud = vec4<f32>(0.0);
    if (cdims.x > 1u && r.y > -0.05) {
        let du = normalize(vec3<f32>(r.x, max(r.y, 0.004), r.z));
        let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
        let cuv = vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
        cloud = textureSampleLevel(lk_cloud_refl, lk_ao_samp, cuv, rough * 4.0);
        env = mix(env, cloud.rgb, cloud.a * smoothstep(-0.02, 0.08, r.y) * 0.85);
    }
    // Urban horizon / ground bounce + subtle night skyglow reflection floor (prevents dead black night hair/eyes)
    let below = smoothstep(0.06, -0.18, r.y);
    let horiz_band = exp(-pow(r.y / 0.24, 2.0));
    let night_glow = (look.hemi_sky.xyz * (0.28 + 0.42 * smoothstep(-0.1, 0.6, r.y))
        + look.hemi_ground.xyz * (0.35 * horiz_band)) / HERO_PI;
    // (`--true-sources`) no night glow for eyes and hair to reflect
    env = max(env, select(night_glow, vec3<f32>(0.0), TRUE_SOURCES));
    env = mix(env, max(look.hemi_ground.xyz * 0.48, sh_rad), below * 0.70);
    let env_i = max(look.ambient.w, select(0.34, 0.0, TRUE_SOURCES));
    var reflected = env * env_i;
    // The collection uses the same atmosphere table and radiometric
    // scale as look_light::lk_phys_sky. The painted rig's intensity
    // must not rescale the sky. Below the horizon receive the ground.
    let daylight = lk_phys();
    if (physical && daylight > 0.0 && textureDimensions(lk_atmo_view).x > 1u) {
        let up = normalize(vec3<f32>(r.x, max(r.y, 0.0) + 1e-4, r.z));
        let uv = at_view_uv(up, skyu.atmo.xyz);
        let sky = at_spectral(textureSampleLevel(lk_atmo_view, lk_ao_samp, uv, 0.0).rgb * skyu.atmo4.rgb, 1.0);
        let sharp = smoothstep(-0.03, 0.02, r.y) * (1.0 - saturate(rough * rough));
        let radiance = mix(sh_rad, mix(sky, cloud.rgb, cloud.a), sharp);
        reflected = mix(reflected, radiance, daylight);
    }
    return max(reflected, vec3<f32>(0.0));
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

// World-aware environment reflection unified with `look_light.wgsl` across all registered
// `InteriorVolume`s (parallax-corrected local cubemap probes + `iv_env_fallback`), keeping the
// legacy Bay Market gradient strictly behind `--no-interior-volumes`.
fn hero_surface_env_iv(world: vec3<f32>, r: vec3<f32>, rough: f32, iv: IvEval, physical: bool) -> vec3<f32> {
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        if (iv.seal_sky > 0.001 || (iv.weight > 0.05 && (iv.flags & IV_PARALLAX_PROBE) != 0u)) {
            var iv_base = iv.ambient_floor.w;
            if (!SF_ENCLOSED_LIGHT && iv_base <= 0.0) {
                let env_i = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
                let sky_ref = look.hemi_sky.xyz + look.ambient.xyz + hero_sh(vec3<f32>(0.0, 1.0, 0.0)) * env_i;
                iv_base = max(lk_luma(sky_ref) * 0.18, 0.030 / max(look.key.w, 0.25));
            }
            // Match the world receiver: a sealed space reflects only
            // authored ambient or a valid local probe in enclosed-light mode.
            let reflection_base = select(max(iv_base, 0.08), max(iv_base, 0.0) / HERO_PI, SF_ENCLOSED_LIGHT);
            let iv_fb = iv_env_fallback(r, iv.ambient_floor.rgb, reflection_base) * select(1.0, 0.0, TRUE_SOURCES);
            var iv_env = iv_fb;
            if ((iv.flags & IV_PARALLAX_PROBE) != 0u) {
                let pg_iv = hero_pg_sample_interior(world, r, rough, iv.probe_box_min.xyz, iv.probe_box_max.xyz, iv.probe_box_min.w);
                iv_env = mix(iv_fb, pg_iv.rgb, pg_iv.w);
            }
            let spec_w = clamp(select(iv.seal_sky, max(iv.seal_sky, iv.weight * 0.85), (iv.flags & IV_PARALLAX_PROBE) != 0u), 0.0, 1.0);
            if (spec_w >= 0.999) {
                return max(iv_env, vec3<f32>(0.0));
            }
            return max(mix(hero_env_radiance(r, rough, physical), iv_env, spec_w), vec3<f32>(0.0));
        }
        return hero_env_radiance(r, rough, physical);
    }
    var env = hero_env_radiance(r, rough, physical);
    let sm_enc = hero_legacy_sm_enclosure(world);
    if (sm_enc > 0.001) {
        let env_i = look.ambient.w * max(look.env_class.x, 0.45);
        let sky_ref = look.hemi_sky.xyz + look.ambient.xyz + hero_sh(vec3<f32>(0.0, 1.0, 0.0)) * env_i;
        let sm_base = select(max(lk_luma(sky_ref) * 0.034, 0.018 / max(look.key.w, 0.25)), 0.0, SF_ENCLOSED_LIGHT || TRUE_SOURCES);
        env = mix(env, hero_sm_env_rad(r, sm_base), sm_enc);
    }
    return max(env, vec3<f32>(0.0));
}

fn hero_env_radiance_at_iv(world: vec3<f32>, r: vec3<f32>, rough: f32, iv: IvEval) -> vec3<f32> {
    return hero_surface_env_iv(world, r, rough, iv, false);
}

fn hero_env_radiance_at(world: vec3<f32>, r: vec3<f32>, rough: f32) -> vec3<f32> {
    return hero_env_radiance_at_iv(world, r, rough, hero_eval_iv(world));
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

// The bounce cache can replace the rig's indirect irradiance. Evaluate
// the base light first so every skin and eye estimate uses the same coverage.
fn hskin_rig_share() -> f32 { return 1.0; }

// With the street outside the frame, use the existing local SH to
// estimate the incident field in the receiver's direction. The probe
// is captured at the camera. Test camera displacement and receiver reach
// separately so a close-up at arm's length still qualifies.
fn hero_portrait_probe_field(world: vec3f, n: vec3f, slot: u32, open_sky: f32,
                     indirect: vec3f) -> vec3f {
    if (!HF_HERO_PROBE || look.ao_params.x < 0.5 || open_sky <= 0.0
        || slot >= arrayLength(&h_ground_bounce) || arrayLength(&h_probe_sh) < 10u
        || h_probe_sh[0].w < 0.5 || !any(indirect > vec3f(0.0))) {
        return indirect;
    }
    let probe_pos = h_probe_sh[0].xyz;
    let fresh = 1.0 - smoothstep(0.25, 1.0, distance(probe_pos, hframe.cam_pos.xyz));
    let close = 1.0 - smoothstep(1.0, 2.0, distance(probe_pos, world));
    let uncovered = saturate(1.0 - h_ground_bounce[slot].w / 6.0);
    let coverage = uncovered * fresh * close * open_sky * hskin_rig_share();
    if (coverage <= 0.0) {
        return indirect;
    }

    // The measured field is cosine-convolved. Compare it to the
    // same direction in the rig so the existing occlusion and screen
    // contribution remain in the receiver. Limit the change by the
    // solar share of the incident energy, which vanishes at night.
    let env_scale = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5 + 0.5 * n.y);
    let prior = max(hemi + look.ambient.xyz + hero_sh(n) * env_scale, vec3f(0.0));
    // A clear scene with no live sky has an all-zero weather buffer.
    // Use the same stratus gate as the direct receiver in that case.
    let stratus = saturate((skyu.cloud0.z - 0.75) / 0.20);
    let beam = mix(1.0, saturate(skyu.beam.x), stratus);
    let solar = look.key.xyz * (saturate(look.sun.y) * beam);
    let available = lk_luma(prior + solar);
    if (available <= 1e-5 || lk_luma(solar) <= 0.0) {
        return indirect;
    }
    let probe = hero_probe_sh(n);
    let measured = probe * min(1.0, available / max(lk_luma(probe), 1e-5));
    let fraction = coverage * saturate(lk_luma(solar) / available);
    // Leave independently gathered bounce above the prior untouched.
    // Restrict the correction to the portion of the rig still visible.
    let visibility = min(indirect, prior) / max(prior, vec3f(1e-5));
    return max(indirect + (measured - prior) * visibility * fraction, vec3f(0.0));
}

// Indirect diffuse irradiance at `n` (warm-ground / cool-sky hemisphere + ambient + SH9),
// unified with `look_light.wgsl` across all registered `InteriorVolume`s, and denoised SSAO
// (5-tap close-up `< 8.5 m` for silky smooth cheeks; 1-tap mid-distance matching crowd shading).
fn hero_indirect_irradiance_iv(world: vec3<f32>, n: vec3<f32>, dist: f32, iv: IvEval) -> vec3<f32> {
    var sky_seal = 0.0;
    var irr = vec3<f32>(0.0);
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        sky_seal = iv.seal_sky;
        let iv_has_floor = sky_seal >= 0.999 && iv.ambient_floor.w > 0.0;
        if (!iv_has_floor) {
            let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
            let env_i = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
            let env_e = hero_sh(n) * env_i;
            irr = hemi + look.ambient.xyz + env_e;
            if (sky_seal < 0.999 && amb_on()) {
                irr = amb_irradiance(amb_sample(world, n), n, env_e);
            }
        }
        if (sky_seal > 0.001) {
            let iv_base = select(
                max(lk_luma(irr) * 0.18, 0.030 / max(look.key.w, 0.25)),
                max(iv.ambient_floor.w, 0.0),
                SF_ENCLOSED_LIGHT || iv.ambient_floor.w > 0.0,
            );
            // (`--true-sources`) a sealed room has no constant light of its own:
            // lamps and bounce only
            let iv_floor_col = mix(iv.ambient_floor.rgb * 0.90, iv.ambient_floor.rgb * 1.08, n.y * 0.5 + 0.5) * iv_base * select(1.0, 0.0, TRUE_SOURCES);
            irr = mix(irr, iv_floor_col, sky_seal);
        }
    } else {
        sky_seal = hero_legacy_sm_enclosure(world);
        let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
        let env_i = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
        let env_e = hero_sh(n) * env_i;
        var irr_raw = hemi + look.ambient.xyz + env_e;
        if (amb_on()) {
            irr_raw = amb_irradiance(amb_sample(world, n), n, env_e);
        }
        irr = irr_raw;
        if (sky_seal > 0.001) {
            let sm_base = select(max(lk_luma(irr_raw) * 0.034, 0.018 / max(look.key.w, 0.25)), 0.0, SF_ENCLOSED_LIGHT || TRUE_SOURCES);
            let sm_bounce = mix(vec3<f32>(0.99, 0.96, 0.91), vec3<f32>(1.03, 1.01, 0.97), n.y * 0.5 + 0.5) * sm_base;
            irr = mix(irr, sm_bounce, sky_seal);
        }
    }
    let out_w = 1.0 - sky_seal;
    // (No hero probe here: its SH, held to the fill's luminance but keeping its own hue, mostly
    // the sky's, cooled and dimmed heroes in daylight shade against the crowd, which has no such
    // term (round 4, Castro: R/B 1.34 with it, 1.38 without, the crowd 1.48). The eyes still
    // reflect the probe.)
    // 5-tap denoised screen-space AO fetch close-up (`< 8.5 m`, softened so raw GTAO noise never
    // mottles smooth cheeks); 1-tap beyond `8.5 m`; damp indoor bright-floor SSGI bleed by `out_w`.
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
                var ao_s = textureSampleLevel(lk_ao, lk_ao_samp, uv, 0.0);
                if (dist < 8.5) {
                    let ao_dims = max(vec2<f32>(textureDimensions(lk_ao)), vec2<f32>(1.0));
                    let st = vec2<f32>(2.0) / ao_dims;
                    let a1 = textureSampleLevel(lk_ao, lk_ao_samp, uv + vec2<f32>(st.x, 0.0), 0.0);
                    let a2 = textureSampleLevel(lk_ao, lk_ao_samp, uv - vec2<f32>(st.x, 0.0), 0.0);
                    let a3 = textureSampleLevel(lk_ao, lk_ao_samp, uv + vec2<f32>(0.0, st.y), 0.0);
                    let a4 = textureSampleLevel(lk_ao, lk_ao_samp, uv - vec2<f32>(0.0, st.y), 0.0);
                    ao_s = (ao_s * 2.0 + a1 + a2 + a3 + a4) / 6.0;
                }
                irr = irr * mix(1.0, clamp(ao_s.a, 0.65, 1.0), mix(0.24, 0.52, sky_seal)) + hero_ssgi_bounce(ao_s.rgb) * out_w;
            }
        }
    }
    return max(irr, vec3<f32>(0.0));
}

fn hero_indirect_irradiance(world: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return hero_indirect_irradiance_iv(world, n, length(world - hframe.cam_pos.xyz), hero_eval_iv(world));
}

// The cluster and its lamp loop belong to one fragment. Skin, eyes,
// cards and strands all use this lookup before evaluating any of its lamps.
var<private> hero_lamp_receiver: IvLightReceiver;

// Clustered local light lookup (streetlamps, headlamps, shop windows, supermarket LEDs).
fn hero_light_cluster(world: vec3<f32>) -> vec2<u32> {
    if (!sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u) {
        return vec2<u32>(0u, 0u);
    }
    let rel = world - skyu.eye.xyz;
    let vz = dot(rel, skyu.cam_fwd.xyz);
    if (vz <= 0.0 || vz > skyu.cluster.y) {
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
    let count = min(sky_clusters[c], HERO_CLUSTER_CAP);
    hero_lamp_receiver = iv_light_receiver(world, TRUE_SOURCES && SF_INTERIOR_VOLUMES && count > 0u);
    return vec2<u32>(gr.x * gr.y * gr.z + c * HERO_CLUSTER_CAP, count);
}

// car-beam-fns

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
    if (li.kind == 10u) {
        return 0.0;
    }
    let r_max = max(li.range, 0.1);
    // (`--lamps-stay-on-their-storey`) the point lies `dist` back along `l` from the lamp
    if (li.pad < -500.0 && li.pos.y - l.y * dist < li.pad + 1000.0) {
        return 0.0;
    }
    if (dist >= r_max) {
        return 0.0;
    }
    // Physical area-light radius floor prevents 1/r^2 singularities when an NPC stands within
    // centimetres of a streetlamp, parked car headlamp, or shop display emitter!
    let d2 = max(dist * dist + li.size * li.size * 0.5, 0.25);
    let w = clamp(1.0 - pow(dist / r_max, 4.0), 0.0, 1.0);
    let w2 = w * w;
    let is_int_tube = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0;
    let ca = dot(-l, li.dir);
    if (is_int_tube && (w2 < 0.015 || ca <= li.cos_outer)) {
        return 0.0;
    }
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
        // car-beam-site: shape = car_beam_toward(l, li.dir, li.cos_outer, li.cos_inner, li.size, dist);
        if (TRUE_SOURCES && li.size < 0.5) {
            shape = sf_head_lamp_shape(l, li.dir); // (head_lamp.rs) the rule's beam
        }
    } else if (li.kind >= 2u) {
        shape = smoothstep(li.cos_outer, li.cos_inner, ca);
        if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
            shape = sf_rear_lamp_shape(-l, li.dir);
        }
    }
    var raw_e = li.intensity * shape * w2 / d2;
    if (raw_e > 0.0 && !iv_receives_lamp(hero_lamp_receiver, li.pos, is_int_tube)) {
        return 0.0;
    }
    if (LS_SHADER && li.pad >= 1.0 && raw_e > 0.0) {
        let p_world = li.pos - l * dist;
        raw_e = raw_e * ls_light_visibility(u32(li.pad) - 1u, p_world, l);
    }
    return min(raw_e, 14.0);
}

// Range + aerial fog factor [0..1] (0 = clear, 1 = full fog/haze) matching `look_light.wgsl`,
// sealing outdoor marine fog and folding `IV_DEPTH_HAZE` transmittance inside `InteriorVolume`s.
fn hero_fog_factor_iv(world: vec3<f32>, iv: IvEval) -> f32 {
    let vd = length(world - look.cam_pos.xyz);
    let dh = world.y - look.cam_pos.y;
    let fd = select(vd, vd * sky_path_density(dh), skyu.flags.x != 0u);
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        let out_fog = smoothstep(look.fog.x, look.fog.y, fd) * (1.0 - iv.seal_sky);
        var iv_h = 0.0;
        if ((iv.flags & IV_DEPTH_HAZE) != 0u && iv.haze_params.w > 0.0 && iv.weight > 0.01) {
            iv_h = clamp((1.0 - exp(-vd * iv.haze_params.w)) * iv.weight, 0.0, 0.72);
        }
        return clamp(out_fog + iv_h * (1.0 - out_fog), 0.0, 0.99);
    }
    let sm_enc = hero_legacy_sm_enclosure(world);
    if (sm_enc > 0.98) {
        return 0.0;
    }
    return smoothstep(look.fog.x, look.fog.y, fd) * (1.0 - sm_enc);
}

fn hero_fog_factor(world: vec3<f32>) -> f32 {
    return hero_fog_factor_iv(world, hero_eval_iv(world));
}

// Range + aerial fog + `IV_DEPTH_HAZE` subterranean/conservatory distance haze matching `look_light.wgsl`.
/// (`--station-rider-light`, natural_sky.rs) A person below ground whose light is dim is
/// raised by `extra.x` times: what already stands as bright as a lit floor (about 0.1 of the
/// renderer's units) is left as it is.
fn hero_station_person(c: vec3<f32>, y: f32) -> vec3<f32> {
    let gain = skyu.extra.x;
    if (gain <= 1.0 || y > -2.5) {
        return c;
    }
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return c * mix(gain, 1.0, smoothstep(0.02, 0.1, lum));
}

fn hero_apply_fog_iv(world: vec3<f32>, lit_in: vec3<f32>, iv: IvEval) -> vec3<f32> {
    let col = hero_station_person(lit_in, world.y);
    if (SF_INTERIOR_VOLUMES && iv_enabled()) {
        let vd = length(world - look.cam_pos.xyz);
        let dh = world.y - look.cam_pos.y;
        let fd = select(vd, vd * sky_path_density(dh), skyu.flags.x != 0u);
        let out_fog = smoothstep(look.fog.x, look.fog.y, fd) * (1.0 - iv.seal_sky);
        var out_col = mix(col, look.fog_color.xyz, out_fog);
        if ((iv.flags & IV_DEPTH_HAZE) != 0u && iv.haze_params.w > 0.0 && iv.weight > 0.01) {
            let iv_h = clamp((1.0 - exp(-vd * iv.haze_params.w)) * iv.weight, 0.0, 0.72);
            out_col = mix(out_col, iv.haze_params.rgb, iv_h);
        }
        return out_col;
    }
    return mix(col, look.fog_color.xyz, hero_fog_factor_iv(world, iv));
}

fn hero_apply_fog(world: vec3<f32>, col: vec3<f32>) -> vec3<f32> {
    return hero_apply_fog_iv(world, col, hero_eval_iv(world));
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

// Stable textile and hair detail sampling.
fn hero_hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
