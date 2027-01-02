// The traced scene (rt_scene.rs): group 0 of every tracing pipeline and the
// shading of a ray's hit, shared by the diffuse light (rt_gi.wgsl), the
// reflections (rt_reflect.wgsl) and optional fragment-stage glass tracing.
// rt_scene.rs `module_source` prepends `enable wgpu_ray_query;`,
// look_common_source() (the `Look` struct and its helpers) and the street
// constants (ST_*); a pass's own WGSL follows (its bindings from group 1 on).
//
// Traced geometry:
//  * static city cells (terrain, street strips, plazas, structures, landmarks,
//    kit buildings, near street packs, far building stand-in boxes, authored
//    buildings) indexed via `rt_geos` / `rt_verts` / `rt_idx`;
//  * dynamic instanced street trees, palms, shrubs, street furniture, signs,
//    moored boats, yard fences, vehicles and pre-skinned pedestrians (bit 23
//    set in `instance_custom_data`) packed into `rt_dyn` (binding 12);
//  * shore-masked San Francisco Bay & Pacific Ocean water (`rt_water_field` +
//    `rt_water`, bindings 13..=15) analytically intersected ahead of seabed.

struct RtGeo {
    base_vertex: u32,
    first_index: u32,
    material: u32,
    kind: u32,
};

struct RtMat {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};
// sf:INTERIOR_PBR+

// (`--interior-pbr`) the market's enclosure and its practicals (rt_scene.rs `RtInteriorParams`).
struct RtInteriorParams {
    // xy origin_xz, zw extent_xz (width, depth in local metres)
    origin_extent: vec4<f32>,
    // xy inv_x (dot(dp, inv_x) = local_x), zw inv_z (dot(dp, inv_z) = local_z)
    inv_basis: vec4<f32>,
    // x floor_y, y ceiling_y, z active (1.0 when registered, else 0.0), w spare
    y_active: vec4<f32>,
    // x night_k_int, y lamps_on (0..1), z weather_beam (0..1), w light_count
    light_scale: vec4<f32>,
};

// (`--interior-pbr`) a practical (rt_scene.rs `RtInteriorLight`).
struct RtInteriorLight {
    // xyz world position (m), w effective range (m)
    pos_range: vec4<f32>,
    // rgb linear colour (unit-luminance), w candela (scaled by `rt_interior_k`)
    color_intensity: vec4<f32>,
    // x half-length, yz outer/inner cone cosines, w frame light kind
    size_cone_kind: vec4<f32>,
    // xyz exact authored emission direction, w padding
    dir_pad: vec4<f32>,
};
// sf:end

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var rt_acc: acceleration_structure;
// the shared arena: 20-byte vertices (position, packed normal, colour), 32-bit indices.
@group(0) @binding(2) var<storage, read> rt_verts: array<u32>;
@group(0) @binding(3) var<storage, read> rt_idx: array<u32>;
// one entry per acceleration-structure geometry: instance custom data + geometry index.
@group(0) @binding(4) var<storage, read> rt_geos: array<RtGeo>;
@group(0) @binding(5) var<storage, read> rt_mats: array<RtMat>;
// Abstracted material fetch so `city_blend_trace_wgsl` can read Group 0's `materials`
// without duplicating the fragment buffer slot (preserving Metal's 29-buffer limit).
fn rt_fetch_mat(mi: u32) -> RtMat {
    return rt_mats[mi]; // RT_BLEND_MAT_FETCH
}
// each kit map layer's mean albedo (linear rgb), 0.5 grey until the bake lands.
@group(0) @binding(6) var<storage, read> rt_layer_mean: array<vec4<f32>>;
// sf:INTERIOR_PBR+
// (`--interior-pbr`) the market's enclosure and practicals (rt_scene.rs `set_interior`).
struct RtInterior {
    params: RtInteriorParams,
    lights: array<RtInteriorLight, 64>,
};
@group(0) @binding(8) var<storage, read> rt_int: RtInterior;
// sf:end
struct RtWaterParams {
    // origin_x, origin_z, size_x, size_z (world m)
    field: vec4<f32>,
    // x sea_level_y (m), y active (1/0), z water_clock_s (s), w wind_rough (0.04..0.55)
    sea: vec4<f32>,
    // x local_lights_enabled (1/0), y neon_emit_gain (1.0), z max_lights (1024), w changed bounds
    lights: vec4<f32>,
    changes: array<array<vec4f, 2>, 4>,
    // x a lamp face's (RT_F_TRUE_NITS) light this hour over its light by day, y 1 while listed
    // lamps' faces are dark to gathering rays (`--listed-lamps-once`)
    lamps: vec4<f32>,
};

// Mirrors `SkyLight` (sky_light_core.wgsl, 64 bytes) for read-only night local light evaluation.
struct RtLocalLight {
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

// GpuLight::from_lamp gives a plain point the full-sphere ramp [-2, -1].
// The other negative kind-2 cutoffs keep the vehicle spill distribution.
fn rt_local_lobe(kind: u32, outer: f32, inner: f32, ca: f32) -> f32 {
    if (kind == 2u && outer < 0. && !(outer == -2. && inner == -1.)) {
        return smoothstep(-0.35, 0.65, ca);
    }
    return smoothstep(outer, inner, ca);
}

// Always bound: kit albedo array (planar facade texture + UV0 maps; 1x1 transparent dummy when absent),
// volumetric cloud reflection dome (secondary glass & car clearcoat), packed dynamic pool,
// shore-masked SF Bay / Pacific water field + uniform, and Sky's read-only frame light list.
@group(0) @binding(9) var rt_albedo_tex: texture_2d_array<f32>;
// sf:PHYSICAL_MATERIALS+
@group(0) @binding(19) var rt_orm_tex: texture_2d_array<f32>;
@group(0) @binding(20) var rt_normal_tex: texture_2d_array<f32>;
// sf:end
@group(0) @binding(10) var rt_albedo_samp: sampler;
@group(0) @binding(11) var rt_cloud_refl: texture_2d<f32>;
@group(0) @binding(12) var<storage, read> rt_dyn: array<u32>;
@group(0) @binding(13) var rt_water_field: texture_2d<f32>;
@group(0) @binding(14) var rt_water_samp: sampler;
@group(0) @binding(15) var<uniform> rt_water: RtWaterParams;
@group(0) @binding(16) var<storage, read> rt_local_lights: array<RtLocalLight>;
@group(0) @binding(17) var<storage, read> rt_local_count: array<u32>;

// sf:SURFACE_LIGHTING+
// A moved source and a power cut both edit the acceleration structure.
// If a sparse 3x3 footprint goes dark during an edit, check the 16 rays
// immediately around it for current light on the same receiver. Never
// import a neighbour's radiance. A negative finish requests irradiance,
// which is independent of the receiving material.
fn rt_has_lit_neighbor(hp: vec2i, g: vec4f, samples: texture_2d<f32>,
                       geom: texture_2d<f32>, finish: texture_2d<f32>, rough: f32) -> bool {
    let dims = vec2i(textureDimensions(samples));
    for (var i = 0; i < 16; i++) {
        let side = i / 4;
        let a = i % 4 - 2;
        let p = select(vec2i(a, -2), vec2i(2, a), side % 2 == 1);
        let q = hp + select(p, -p, side >= 2);
        if (any(q < vec2i(0)) || any(q >= dims)) { continue; }
        if (lk_luma(textureLoad(samples, q, 0).rgb) <= 1e-6) { continue; }
        let surface = textureLoad(geom, q, 0);
        if (abs(surface.w - g.w) > 0.01 * g.w || dot(g.xyz, surface.xyz) < 0.95) { continue; }
        if (rough >= 0. && abs(abs(textureLoad(finish, q * 2, 0).a) - rough) > 0.08) { continue; }
        return true;
    }
    return false;
}

// A changed box can invalidate a dark receiver only in its upper
// hemisphere and within ray reach. Ignore distant streaming edits whose
// projected area cannot cover even one of eight 3x3 cosine footprints.
fn rt_changed_near(p: vec3f, n: vec3f, reach: f32) -> bool {
    for (var i = 0u; i < u32(rt_water.lights.w); i++) {
        let lo = rt_water.changes[i][0].xyz;
        let hi = rt_water.changes[i][1].xyz;
        if (dot(select(lo, hi, n >= vec3f(0.)) - p, n) <= 0.) { continue; }
        let nearest = clamp(p, lo, hi) - p;
        let d2 = dot(nearest, nearest);
        let span = hi - lo;
        let area_bound = dot(span, span.yzx);
        if (d2 <= reach * reach && LK_PI * d2 <= 72. * area_bound) {
            return true;
        }
    }
    return false;
}
// sf:end

// Neon sign area light kind (`eo_render::shop_lights::NEON_LIGHT_KIND`).
const RT_NEON_LIGHT_KIND: u32 = 9u;

// The merged light list appends per-axis bitsets (rt_dynamic_lights.rs,
// bin_light). Intersect the two 16 m bins, then visit only set bits,
// in the same order as the unfiltered list. All photometry, distance
// tests, random sampling and the dominant-light ranking remain below.
struct RtLightCursor {
    x: u32,
    z: u32,
    words: u32,
    base: u32,
    bits: u32,
}

fn rt_candidates(p: vec3f, count: u32) -> RtLightCursor {
    var c: RtLightCursor;
    // The ordinary sky counter, blend passes, short lists and dedicated
    // interior lists keep their direct indexing. The tag and length must
    // both match before any appended word is accessed.
    if (count >= 16u && arrayLength(&rt_local_count) == 8452u && rt_local_count[1] == 0x524c4731u
        && all(abs(p.xz) < vec2f(1048576.))) {
        let cell = vec2u(vec2i(floor(p.xz / 16.))) & vec2u(127u);
        c.x = 4u + cell.x * 33u;
        c.z = 4u + (128u + cell.y) * 33u;
        c.words = rt_local_count[c.x] & rt_local_count[c.z];
    }
    return c;
}

fn rt_next_light(c: ptr<function, RtLightCursor>, sequential: u32) -> u32 {
    if ((*c).x == 0u) { return sequential; }
    while ((*c).bits == 0u) {
        if ((*c).words == 0u) { return 0xffffffffu; }
        let word = firstTrailingBit((*c).words);
        (*c).words &= (*c).words - 1u;
        (*c).base = word * 32u;
        (*c).bits = rt_local_count[(*c).x + 1u + word] & rt_local_count[(*c).z + 1u + word];
    }
    let i = (*c).base + firstTrailingBit((*c).bits);
    (*c).bits &= (*c).bits - 1u;
    return i;
}

// Frame lights as `rt_next_light` gives them, then every index from
// `frame_count` up: interior lights follow the frame list and are not binned.
fn rt_next_local(c: ptr<function, RtLightCursor>, sequential: u32, frame_count: u32) -> u32 {
    if (sequential >= frame_count) { return sequential; }
    return min(rt_next_light(c, sequential), frame_count);
}

// Abstracted light fetch so `blend_trace_wgsl` can read Group 1's `sky_lights` without
// adding a fragment-stage buffer slot (preserving Metal's 31-buffer limit).
fn rt_fetch_local_light(i: u32) -> RtLocalLight {
    return rt_local_lights[i]; // RT_BLEND_LIGHT_FETCH
}
// sf:INTERIOR_VOLUMES_ALL+
// (`--interior-volumes`) multi-volume interior descriptors (binding 18 compute-only;
// `blend_trace_wgsl` strips binding 18 and reads Group 1's `lx_interiors`).
@group(0) @binding(18) var<storage, read> rt_interiors: array<InteriorVolume>;

fn rt_fetch_interior(i: u32) -> InteriorVolume {
    return rt_interiors[i]; // RT_BLEND_INTERIOR_FETCH
}

struct RtIvSample {
    seal_sky: f32,
    seal_sun: f32,
    weight: f32,
    ambient: vec3<f32>,
    controls_sky: bool,
    edit_reach: f32,
};

fn rt_iv_eval(world: vec3<f32>) -> RtIvSample {
    var out = RtIvSample(0.0, 0.0, 0.0, vec3<f32>(0.0), false, 0.0);
    if (look.lx[21].w < 0.5) {
        return out;
    }
    let n = min(u32(look.lx[20].w + 0.5), 32u);
    if (n == 0u || !iv_possible(world, look.lx[53], look.lx[54], look.lx[55], look.lx[56], look.lx[57], look.lx[58])) {
        return out;
    }
    for (var i = 0u; i < n; i = i + 1u) {
        let v = rt_fetch_interior(i);
        let y0 = v.y_bounds_flags.x;
        let y1 = v.y_bounds_flags.y;
        let fade = max(v.y_bounds_flags.w, 0.05);
        if (world.y < y0 - fade || world.y > y1 + 0.15) {
            continue;
        }
        let w = v.origin_extent.z;
        let d = v.origin_extent.w;
        if (w <= 0.0 || d <= 0.0) {
            continue;
        }
        let dp = world.xz - v.origin_extent.xy;
        let lx = dot(dp, v.inv_basis.xy);
        let lz = dot(dp, v.inv_basis.zw);
        let fl = u32(max(v.y_bounds_flags.z, 0.0) + 0.5);
        let side_mask = u32(max(v.portal_rect.z, 0.0) + 0.5);
        let closed_box = side_mask == 0u && (fl & 3u) == 3u;
        let wall_pad = select(select(0.0, 0.05, iv_portal_box(fl, side_mask)), 0.35, closed_box);
        if (lx < -wall_pad || lx > w + wall_pad || lz < -wall_pad || lz > d + wall_pad) {
            continue;
        }
// sf:INTERIOR_VOLUMES_ALL&ENCLOSED_LIGHT+
        let wt = iv_box_weight(v.y_bounds_flags, v.origin_extent, v.portal_rect, lx, lz, world.y, closed_box);
// sf:INTERIOR_VOLUMES_ALL&!ENCLOSED_LIGHT+
        var wt: f32;
        if (closed_box) {
            let sx = smoothstep(-0.35, 0.0, lx) * (1.0 - smoothstep(w, w + 0.35, lx));
            let sz = smoothstep(-0.35, 0.0, lz) * (1.0 - smoothstep(d, d + 0.35, lz));
            let sy = smoothstep(y0 - fade, y0 - 0.02, world.y) * (1.0 - smoothstep(y1 - 0.04, y1 + 0.10, world.y));
            wt = sx * sz * sy;
        } else {
            let edge = min(fade, min(w, d) * 0.25);
            let sx = smoothstep(0.0, edge, lx) * (1.0 - smoothstep(w - edge, w, lx));
            let sz = smoothstep(0.0, edge, lz) * (1.0 - smoothstep(d - edge, d, lz));
            let sy = smoothstep(y0 - fade, y0 - 0.02, world.y) * (1.0 - smoothstep(y1 - min(fade * 0.5, 0.14), y1 + 0.05, world.y));
            wt = sx * sz * sy;
        }
// sf:INTERIOR_VOLUMES_ALL+
        if (wt > out.weight) {
            var sun_k = select(0.0, 1.0, (fl & 1u) != 0u);
            var sky_k = select(0.0, 1.0, (fl & 2u) != 0u);
            if ((side_mask & 16u) != 0u) {
                sky_k = clamp(v.portal_rect.x, 0.0, 1.0);
                sun_k = clamp(v.portal_rect.y, 0.0, 1.0);
            }
            out.weight = wt;
            out.edit_reach = length(vec3f(w, y1 - y0, d)) + fade;
            out.seal_sun = wt * sun_k;
            out.seal_sky = wt * sky_k;
// sf:INTERIOR_VOLUMES_ALL&ENCLOSED_LIGHT+
            out.controls_sky = iv_controls_sky(fl, side_mask);
            // Match the raster seal. A zero authored floor stays zero in
            // reflected misses and in every recursive cache update.
            let floor_l = max(0., v.ambient_floor.w);
// sf:INTERIOR_VOLUMES_ALL&!ENCLOSED_LIGHT+
            let floor_l = select(0.030 / max(look.key.w, 0.25), v.ambient_floor.w, v.ambient_floor.w > 0.0);
// sf:INTERIOR_VOLUMES_ALL+
            out.ambient = v.ambient_floor.rgb * floor_l;
            if (wt >= 0.999) {
                break;
            }
        }
    }
    return out;
}
// sf:end

const RT_F_VERTEX_COLOUR: u32 = 1u;
const RT_F_TEXTURED: u32 = 2u;
const RT_F_GLASS: u32 = 8u;
const RT_F_TRUE_NITS: u32 = 33554432u; // authored.rs `F_TRUE_NITS`: its light comes from its own lamp
const RT_F_LISTED_LAMP: u32 = 2147483648u; // authored.rs `F_LISTED_LAMP`: a lamp of the list lies on it
const RT_F_ADDED_LAMP: u32 = 67108864u; // authored.rs `F_ADDED_LAMP`: its lamp is made from it (value 2)
// sf:UV0_MAPS+
const RT_F_UV0_MAPS: u32 = 524288u;
// sf:end
// glazing reflects, it scatters little (a clean pane's diffuse share).
const RT_GLASS_ALBEDO: f32 = 0.04;
// the street classes (draw.wgsl SC_*): concrete from the kerb face on; the gutter pan's silt.
const RT_SC_GUTTER: u32 = 1u;
const RT_SC_KERB_FACE: u32 = 3u;

// Landmark surface-kind decoding (mirrored from landmarks.rs `surface_flags` / `SURFACE_*`).
const RT_LM_SOLID_LAYER: i32 = -2;
const RT_LM_PANE_LAYER: i32 = -3;
const RT_LM_SURFACE_SHIFT: u32 = 25u;
const RT_LM_SURFACE_HIGH_SHIFT: u32 = 28u;
const RT_LM_PRECAST: u32 = 4u;
const RT_LM_FIN_CURTAIN: u32 = 5u;
const RT_LM_GILDED: u32 = 6u;
const RT_LM_AUTHORED: u32 = 7u;
const RT_LM_LAKE: u32 = 9u;
const RT_LM_PARK_PATH: u32 = 10u;
const RT_LM_PARK_TRAIL: u32 = 13u;
const RT_LM_LITTORAL: u32 = 14u;
const RT_LM_GARDEN_SOIL: u32 = 15u;

fn rt_lm_kind(flags: u32) -> u32 {
    return ((flags >> RT_LM_SURFACE_SHIFT) & 7u) | ((flags >> RT_LM_SURFACE_HIGH_SHIFT) & 8u);
}

// Packed `rt_dyn` layout (u32 word offsets, mirrored in rt_scene.rs).
const RT_DYN_BIT: u32 = 8388608u;          // 1 << 23
const RT_DYN_INST_WORDS: u32 = 12u;        // 48 B per dynamic instance
const RT_DYN_GEO_BASE_W: u32 = 24576u;     // 2048 * 12
const RT_DYN_GEO_WORDS: u32 = 4u;          // 16 B per model part
const RT_DYN_VERT_BASE_W: u32 = 40960u;    // 24576 + 4096 * 4 (= 8192 * 5)
const RT_DYN_IDX_BASE_W: u32 = 6594560u;   // 40960 + 1310720 * 5

const RT_DYN_KIND_PROP: u32 = 1u;
const RT_DYN_KIND_VEHICLE: u32 = 2u;
const RT_DYN_KIND_PERSON: u32 = 3u;
const RT_DYN_KIND_FIG: u32 = 4u;
// posed/layout.rs assigns 4 + source role, disjoint from proxies and cards.
const RT_DYN_PART_FIG_FIRST: u32 = 4u;
const RT_DYN_PART_FIG_BLADE: u32 = 9u;
const RT_DYN_PART_GLASS: u32 = 1u;
const RT_DYN_PART_FOLIAGE: u32 = 2u;

// (`--rt-shadows`, rt_leaf.rs) the leaf card twins: their region after the shared pool and the
// instance masks (mirrored in rt_scene.rs). Every query but the primary sun shadow's asks for
// `RT_MASK_SCENE`, so it never meets a card.
const RT_MASK_SCENE: u32 = 127u;
const RT_MASK_LEAF_CARDS: u32 = 128u;
const RT_LEAF_BIT: u32 = 4194304u;         // 1 << 22: a twin's custom data, with RT_DYN_BIT and its first part
const RT_DYN_PART_LEAF_CARDS: u32 = 3u;
const RT_DYN_INST_HAS_CARDS: u32 = 1u;     // `rt_dyn[ib + 7u]`: the instance's crown is traced as its cards
const RT_LEAF_GEO_BASE_W: u32 = 10788864u;
const RT_LEAF_VERT_BASE_W: u32 = 10792960u;
const RT_LEAF_IDX_BASE_W: u32 = 17084416u;
const RT_LEAF_MASK_BASE_W: u32 = 20230144u;
const RT_LEAF_MASK_RES_SHIFT: u32 = 27u;
const RT_LEAF_MASK_OPAQUE: u32 = 4294967295u;
// The cascades' leaves sway with the breeze (props_types.wgsl `pr_wind`: 6 cm at the crown in
// the default bay breeze) while the traced cards stay at rest, so a card this near the ray's
// start is the receiving leaf's own: skipped.
const RT_LEAF_SELF_M: f32 = 0.15;

const RT_DYN_VTAG_OPAQUE: u32 = 0u;
const RT_DYN_VTAG_VEHICLE_PAINT: u32 = 1u;
const RT_DYN_VTAG_GLASS: u32 = 2u;
const RT_DYN_VTAG_FOLIAGE: u32 = 3u;
const RT_DYN_VTAG_HEADLIGHT: u32 = 4u;
const RT_DYN_VTAG_TAILLIGHT: u32 = 5u;
const RT_DYN_VTAG_LAMP_GLOW: u32 = 6u;
const RT_DYN_VTAG_PERSON: u32 = 7u;
const RT_DYN_VTAG_EMISSIVE: u32 = 248u;
const RT_DYN_VTAG_BLADE: u32 = 249u;
const RT_DYN_VTAG_GROVE_WOOD: u32 = 250u;

// (`--rt-emissive-bounce`) Lumen-style emissive mesh bounce clamp & gain constants (mirrored in rt_scene.rs).
const RT_EMISSIVE_DIFFUSE_KNEE: f32 = 2.5;
const RT_EMISSIVE_DIFFUSE_CAP: f32 = 6.0;
const RT_EMISSIVE_SPEC_KNEE: f32 = 8.0;
const RT_EMISSIVE_SPEC_CAP: f32 = 16.0;
const RT_EMISSIVE_BOUNCE_GAIN: f32 = 0.85;
const RT_EMISSIVE_LOCAL_WHITE_GAIN: f32 = 0.55;

// Vehicle extra_flags bits in `rt_dyn[ib + 6u]` (mirrored in rt_scene.rs).
const RT_VEH_IN_BORE: u32 = 1u;
const RT_VEH_PARKED: u32 = 2u;
const RT_VEH_HEADLAMPS: u32 = 4u;
const RT_VEH_BRAKING: u32 = 8u;

// Hit-local shading hints packed into unused high bits of `RtHit.flags`.
const RT_HF_NEON_SIGN: u32 = 2097152u;     // 1 << 21: glowing kit neon or backlit sign face
const RT_HF_PERSON: u32 = 4194304u;        // 1 << 22: pedestrian cloth/skin
const RT_HF_BACKFACE: u32 = 8388608u;      // 1 << 23: solid backface hit (used by DDGI probe trace)
const RT_HF_FOLIAGE: u32 = 16777216u;      // 1 << 24: tree/palm crown leaves
const RT_HF_CAR_PAINT: u32 = 33554432u;    // 1 << 25: glossy automotive paint clearcoat
const RT_HF_STREET: u32 = 67108864u;       // 1 << 26: street/sidewalk surface (night lamp pools)
const RT_HF_FACADE: u32 = 134217728u;      // 1 << 27: vertical building facade
const RT_HF_HEADLIGHT: u32 = 268435456u;   // 1 << 28: vehicle headlight / DRL
const RT_HF_TAILLIGHT: u32 = 536870912u;   // 1 << 29: vehicle tail / brake lamp
const RT_HF_LAMP_GLOW: u32 = 1073741824u;  // 1 << 30: streetlamp luminaire glass
const RT_HF_WATER: u32 = 2147483648u;      // 1 << 31: shore-masked SF Bay / Pacific water

// ---------------------------------------------------------------------------
// Sampling.
// ---------------------------------------------------------------------------

fn rt_pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// Two numbers in [0, 1): a per-texel offset (salted per pass) stepped each
// frame along the R2 sequence, so a texel's samples spread over its domain
// in few frames.
fn rt_rand2(p: vec2<u32>, frame: u32, salt: u32) -> vec2<f32> {
    let h = rt_pcg(p.x + rt_pcg(p.y + 0x9e3779b9u + salt));
    let o = vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) * (1.0 / 65536.0);
    let f = f32(frame % 4096u);
    return fract(o + f * vec2<f32>(0.7548776662, 0.5698402910));
}

// An orthonormal frame round n (t, b).
fn rt_basis(n: vec3<f32>) -> mat2x3<f32> {
    let a = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let t = normalize(cross(a, n));
    return mat2x3<f32>(t, cross(n, t));
}

fn rt_cosine(n: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let r = sqrt(u.x);
    let phi = 6.2831853 * u.y;
    let tb = rt_basis(n);
    return normalize(tb[0] * (r * cos(phi)) + tb[1] * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u.x)));
}

// Hemi-octahedral UV matching sky_clouds.wgsl::vc_hemi_oct_decode (clamped away from repeat seams).
fn rt_hemi_oct(d: vec3<f32>) -> vec2<f32> {
    let du = normalize(vec3<f32>(d.x, max(d.y, 0.004), d.z));
    let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
    return clamp(vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5, vec2<f32>(0.004), vec2<f32>(0.996));
}

// ---------------------------------------------------------------------------
// The rig's terms (look_light.wgsl), for a hit.
// ---------------------------------------------------------------------------

fn rt_sh(n: vec3<f32>) -> vec3<f32> {
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x);
    e = e + look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0));
    e = e + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y));
    return max(e, vec3<f32>(0.0));
}

// The rig's open-sky irradiance at a normal (hemisphere light, ambient,
// environment at the painted-facade class — honoring physical daylight `look.hemi_sky.w`),
// as `look_light` builds `irr`.
fn rt_rig_irradiance(n: vec3<f32>) -> vec3<f32> {
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n.y * 0.5 + 0.5);
    let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, phys);
    return hemi + look.ambient.xyz + rt_sh(n) * env_i;
}

// The hemisphere light's radiance along d (sky above the horizon, the ground lobe below).
fn rt_hemi_radiance(d: vec3<f32>) -> vec3<f32> {
    return select(look.hemi_ground.xyz, look.hemi_sky.xyz, d.y >= 0.0) / LK_PI;
}

// A ray reaching the sky needs the physical sky term even when both legacy
// hemispheres vanish. Only primary diffuse misses receive SH in the composite.
fn rt_open_radiance(d: vec3<f32>) -> vec3<f32> {
    let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, phys);
    return rt_hemi_radiance(d) + rt_sh(d) * env_i / LK_PI;
}
// sf:LIGHT_FIELD+

// (`--light-field`) The sky's radiance along d for a ray that leaves the traced scene. The
// environment's SH9 holds irradiance coefficients (rt_sh), so the radiance is each band over the
// clamped-cosine lobe's (pi, 2pi/3, pi/4; Ramamoorthi and Hanrahan 2001): bands x 1, 3/2, 4, over
// pi, clamped at 0, at the rig's environment scale, plus the legacy hemisphere. An open hemisphere
// of these rays integrates to the rig's own open irradiance (band 0 exactly), so an open surface
// keeps the play look's level, while a slit between walls sees the sky's own part of it.
fn rt_sky_radiance(d: vec3<f32>) -> vec3<f32> {
    let x = d.x;
    let y = d.y;
    let z = d.z;
    var e = look.sh[0].xyz * 0.282095;
    e = e + 1.5 * (look.sh[1].xyz * (0.488603 * y) + look.sh[2].xyz * (0.488603 * z) + look.sh[3].xyz * (0.488603 * x));
    e = e + 4.0 * (look.sh[4].xyz * (1.092548 * x * y) + look.sh[5].xyz * (1.092548 * y * z) + look.sh[6].xyz * (0.315392 * (3.0 * z * z - 1.0))
        + look.sh[7].xyz * (1.092548 * x * z) + look.sh[8].xyz * (0.546274 * (x * x - y * y)));
    let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, phys);
    return rt_hemi_radiance(d) + max(e, vec3<f32>(0.0)) * env_i / LK_PI;
}
// sf:end

// sf:SURFACE_LIGHTING+
fn rt_gilt_finish(color: vec3f, backing: vec2f) -> vec2f {
    let warmth = (color.r - color.b) / max(color.r, 1e-3);
    return mix(backing, RT_GILT.zw, smoothstep(RT_GILT.x, RT_GILT.y, warmth));
}
// sf:end

fn rt_srgb(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// Live sky + volumetric cloud dome radiance along reflected direction `gr` (for secondary
// glass hits & automotive paint clearcoat; gracefully falls back to clear sky when dummy bound).
fn rt_sample_sky_clouds(gr: vec3<f32>, env_i: f32, night_w: f32) -> vec3<f32> {
    let up = normalize(vec3<f32>(gr.x, max(gr.y, 0.008), gr.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let sky_tint = mix(vec3<f32>(0.84, 0.94, 1.06), vec3<f32>(0.42, 0.62, 1.14), night_w);
    var sky = mix(rt_sh(gr) / LK_PI, lk_sky_sample(up), smoothstep(-0.05, 0.12, gr.y)) * env_i * sky_tint;
    if (look.sun.y > -0.06 && gr.y > -0.04) {
        let cl_up = normalize(vec3<f32>(up.x, max(up.y, 0.04) + 0.035 * (1.0 - smoothstep(0.0, 0.28, up.y)), up.z));
        let cr = textureSampleLevel(rt_cloud_refl, rt_albedo_samp, rt_hemi_oct(cl_up), 0.5);
        if (cr.a > 0.001) {
            let ca = clamp(cr.a, 0.0, 1.0);
            let comp = sky * (1.0 - ca) + max(cr.rgb, vec3<f32>(0.0)) * env_i;
            let base_l = lk_luma(sky);
            let comp_l = lk_luma(comp);
            sky = comp * min(1.0, (base_l * 7.5 + 1e-4) / max(comp_l, 1e-6));
        }
    }
    return sky;
}

// One-tap world-aligned planar albedo fetch from `rt_albedo_tex` matching `draw.wgsl`'s
// triplanar projection (`m.params.w` repeats/m); falls back to `rt_layer_mean` when unloaded.
fn rt_planar_uv(m: RtMat, hit_p: vec3f, n: vec3f) -> vec2f {
    let k = select(m.params.w, 0.25, m.params.w <= 1e-4);
    let an = abs(n);
    var uv: vec2<f32>;
    if (an.x >= an.y && an.x >= an.z) {
        uv = hit_p.zy * k;
    } else if (an.y >= an.x && an.y >= an.z) {
        uv = hit_p.xz * k;
    } else {
        uv = hit_p.xy * k;
    }
    return uv;
}

fn rt_planar_albedo(m: RtMat, hit_p: vec3<f32>, n: vec3<f32>, dist: f32) -> vec3<f32> {
    let uv = rt_planar_uv(m, hit_p, n);
    let mip = clamp(log2(max(dist * 0.055, 1.0)), 0.0, 4.0);
    let samp = textureSampleLevel(rt_albedo_tex, rt_albedo_samp, uv, m.layer, mip);
    return select(rt_layer_mean[m.layer].rgb, samp.rgb, samp.a > 0.01);
}

// Procedural curtain-wall / punched-window bay shading for far-box (`kind == 0`) and landmark
// tower (`kind == 9/10`) vertical facades so opposing towers reflect as glass-and-mullion
// architecture instead of flat solid blocks. Returns `(albedo.rgb, is_glass)`.
fn rt_tower_facade(base_alb: vec3<f32>, hit_p: vec3<f32>, n: vec3<f32>, dist: f32, is_landmark: bool) -> vec4<f32> {
    if (abs(n.y) >= 0.35 || hit_p.y < 0.8) {
        return vec4<f32>(base_alb, 0.0);
    }
    let t_h = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    let u_w = dot(hit_p, t_h);
    let v_w = hit_p.y;
    let bcell = floor(hit_p.xz / 24.0);
    let bh = fract(sin(dot(bcell, vec2<f32>(127.1, 311.7))) * 43758.5453);
    // Modern curtain wall vs classic punched stone/precast office facade.
    let modern = is_landmark || bh > 0.42;
    let floor_h = select(3.35, 3.85, modern);
    let bay_w = select(2.45, 2.15, modern);
    let fx = fract(u_w / bay_w);
    let fy = fract(v_w / floor_h);
    let gx0 = select(0.16, 0.07, modern);
    let gy0 = select(0.26, 0.18, modern);
    let gy1 = select(0.84, 0.90, modern);
    let in_x = fx > gx0 && fx < (1.0 - gx0);
    let in_y = fy > gy0 && fy < gy1;
    // Ground-floor lobby colonnade: taller glazing bays from 0.8..5.0 m.
    let lobby = hit_p.y < 5.2 && abs(fx - 0.5) < 0.40 && hit_p.y > 0.9;
    let is_pane = (in_x && in_y) || lobby;
    let fade = 1.0 - smoothstep(220.0, 390.0, dist);
    if (is_pane && fade > 0.05) {
        let glass_tint = select(vec3<f32>(0.032, 0.044, 0.056), vec3<f32>(0.022, 0.044, 0.068), modern);
        let alb = mix(base_alb * 0.55, glass_tint, fade);
        return vec4<f32>(alb, fade);
    }
    // Subtle spandrel / mullion value modulation so horizontal floor bands read crisply.
    let spandrel = select(0.96, 1.06, fy < gy0);
    let mullion_edge = select(1.0, 0.86, abs(fx - gx0) < 0.04 || abs(fx - (1.0 - gx0)) < 0.04);
    return vec4<f32>(clamp(base_alb * spandrel * mullion_edge, vec3<f32>(0.02), vec3<f32>(0.92)), 0.0);
}

// The Lambert albedo at a static city hit, from its geometry's material, the hit
// triangle's first vertex colour, and planar `rt_albedo_tex` sampling for textured facades.
fn rt_albedo(kind: u32, m: RtMat, colour: u32, hit_p: vec3<f32>, n: vec3<f32>, dist: f32) -> vec3<f32> {
    let c = unpack4x8unorm(colour);
    if ((m.flags & RT_F_GLASS) != 0u) {
        return vec3<f32>(RT_GLASS_ALBEDO);
    }
    let has_layer = m.layer >= 0 && u32(m.layer) < arrayLength(&rt_layer_mean);
    let use_planar = has_layer && (m.flags & RT_F_TEXTURED) != 0u;
    var a = m.base.rgb;
    if (kind == 5u) {
        a = a * pow(c.rgb, vec3<f32>(2.2)); // the paint
        if (use_planar) {
            a = a * rt_planar_albedo(m, hit_p, n, dist);
        } else if (has_layer) {
            a = a * rt_layer_mean[m.layer].rgb;
        }
    } else if (kind == 6u) {
        // the street surface: the class in the alpha byte, the tint exact sRGB.
        let cls = u32(round(c.a * 255.0));
        a = rt_srgb(c.rgb);
        if (cls >= RT_SC_KERB_FACE) {
            a = a * ST_CONCRETE_BASE;
// sf:PHOTOREAL+
            // (`--photoreal`, card3 Pin 4) Real procedural sidewalk concrete slab grid, per-slab
            // tonal variation, and pebble grain inside RT glass reflections (NO flat charcoal triangle).
            let sp_uv = hit_p.xz / 1.55;
            let sp_cell = floor(sp_uv);
            let sp_f = fract(sp_uv);
            let sp_dj = min(min(sp_f.x, 1.0 - sp_f.x), min(sp_f.y, 1.0 - sp_f.y)) * 1.55;
            let sp_j = (1.0 - smoothstep(0.008, 0.036, sp_dj)) * (1.0 - smoothstep(26.0, 75.0, dist));
            let sp_h = rt_hash31(vec3<i32>(i32(sp_cell.x), 0, i32(sp_cell.y)));
            let sp_gr = rt_vnoise3(vec3<f32>(hit_p.x * 2.2, 0.5, hit_p.z * 2.2)) * 0.65
                + rt_vnoise3(vec3<f32>(hit_p.x * 7.5, 1.3, hit_p.z * 7.5)) * 0.35;
            let sp_slab = (0.86 + 0.28 * sp_h) * (0.84 + 0.32 * sp_gr);
            a = a * (1.28 * sp_slab) * (1.0 - 0.38 * sp_j);
// sf:end
        } else if (cls == RT_SC_GUTTER) {
            a = a * (1.0 - ST_GUTTER_POUR_SILT);
        } else {
            a = a * ST_ASPHALT_BASE;
// sf:PHOTOREAL+
            // (`--photoreal`, card3 Pin 4) Coarse asphalt aggregate grain & subtle lane wear in RT glass.
            let ar_m = rt_vnoise3(vec3<f32>(hit_p.x * 0.65, 0.2, hit_p.z * 0.65));
            let ar_f = rt_vnoise3(vec3<f32>(hit_p.x * 4.2, 0.7, hit_p.z * 4.2));
            a = a * (0.86 + 0.22 * ar_m + 0.16 * ar_f);
// sf:end
        }
    } else if (kind == 7u || kind == 9u || kind == 10u || kind == 11u) {
        let lmk = select(0u, rt_lm_kind(m.flags), kind == 9u || kind == 10u);
        if (lmk == RT_LM_PARK_TRAIL) {
            // Park trails pack `[edge_dist_0, edge_dist_1, canopy]` in vertex RGB (`park_verges.rs`),
            // while storing the true linear tint in `m.base.rgb` (`m.thin_absorption > 0.5`) and finish
            // (`0..5`) in `m.rough_flatten`. Never decode packed edge/canopy bytes as raw RGB albedo!
            let fin = i32(round(m.rough_flatten));
            let canopy = select(0.25, c.b, m.thin_absorption > 0.5);
            if (fin == 0) {
                a = vec3<f32>(0.084, 0.080, 0.072);
            } else if (fin == 2) {
                a = vec3<f32>(0.155, 0.120, 0.074);
            } else if (fin == 3) {
                a = vec3<f32>(0.190, 0.152, 0.104);
            } else if (fin == 4) {
                a = vec3<f32>(0.124, 0.084, 0.046);
            } else if (m.thin_absorption > 0.5) {
                a = m.base.rgb;
            } else {
                a = rt_srgb(c.rgb);
            }
            a = a * (1.0 - 0.16 * canopy);
        } else if (lmk == RT_LM_PARK_PATH) {
            a = select(vec3<f32>(0.084, 0.080, 0.072), vec3<f32>(0.172, 0.170, 0.165), m.rough_flatten > 5.5);
        } else if (lmk == RT_LM_LAKE || lmk == RT_LM_LITTORAL) {
            // `lake-littoral` packs `[bank_distance_cm / 1500, 0, 0]` in vertex RGB (`park_lakes.rs`).
            a = vec3<f32>(0.014, 0.036, 0.026);
        } else if (lmk == RT_LM_GARDEN_SOIL) {
            // `garden-soil` packs `[distance / 0.45, mottle, 0]` in vertex RGB (`bed_contact.rs`).
            a = vec3<f32>(0.076, 0.054, 0.034);
        } else if (lmk == RT_LM_PRECAST && abs(m.rough_flatten + 6.0) < 0.25) {
            // Conservatory West Wing lily pool & Palm Dome octagonal basin (`lm-conservatory-water`).
            a = vec3<f32>(0.008, 0.022, 0.016);
        } else {
            a = rt_srgb(c.rgb); // paint, landmarks, a structure's deck: exact sRGB vertex colour
        }
    } else if (kind == 12u) {
        a = m.base.rgb; // a structure's concrete: its tint (the colour bytes carry the formwork)
    } else if (kind == 0u) {
        // Far building box: sRGB vertex colour carries the building's facade tone.
        let vc = rt_srgb(c.rgb);
        a = select(m.base.rgb, vc, (m.flags & RT_F_VERTEX_COLOUR) != 0u || max(vc.r, max(vc.g, vc.b)) > 0.02);
    } else if ((m.flags & RT_F_VERTEX_COLOUR) != 0u) {
        a = pow(c.rgb, vec3<f32>(2.2));
        if (use_planar) {
            a = a * rt_planar_albedo(m, hit_p, n, dist);
        }
    } else if (use_planar) {
        a = a * rt_planar_albedo(m, hit_p, n, dist);
    } else if (has_layer) {
        a = a * rt_layer_mean[m.layer].rgb;
    }
    return clamp(a, vec3<f32>(0.0), vec3<f32>(0.95));
}

// sf:UV0_MAPS+
// (`--supermarket`, `--park-aaa-assets`) A UV0-mapped material's albedo at a hit: its map at mip 1.5 at the UV0 the
// triangle's colour bytes carry (draw.wgsl `vs`), interpolated, over its tint; the layer's
// mean until the map has landed.
fn rt_uv0_albedo(m: RtMat, uv: vec2f, mip: f32) -> vec3<f32> {
    let samp = textureSampleLevel(rt_albedo_tex, rt_albedo_samp, uv, m.layer, mip);
    let tex = select(rt_layer_mean[m.layer].rgb, samp.rgb, samp.a > 0.01);
    return clamp(m.base.rgb * tex, vec3<f32>(0.0), vec3<f32>(0.95));
}

// sf:end
// sf:INTERIOR_PBR+
// (`--interior-pbr`) The market's enclosure [0..1] (its sky and rim sealed out): z = 0 is the
// storefront glass, the front ramping over 0.05..2.2 m so the entrance's sky spills in.
fn rt_in_interior_enclosure(p: vec3<f32>) -> f32 {
    if (rt_int.params.y_active.z < 0.5) {
        return 0.0;
    }
    let dp = p.xz - rt_int.params.origin_extent.xy;
    let lx = dot(dp, rt_int.params.inv_basis.xy);
    let lz = dot(dp, rt_int.params.inv_basis.zw);
    let w = rt_int.params.origin_extent.z;
    let d = rt_int.params.origin_extent.w;
    let y0 = rt_int.params.y_active.x;
    let y1 = rt_int.params.y_active.y;
    let sx = smoothstep(0.05, 0.30, lx) * (1.0 - smoothstep(w - 0.30, w - 0.05, lx));
    let sz_front = smoothstep(0.05, 2.2, lz);
    let sz_back = 1.0 - smoothstep(d - 0.30, d - 0.05, lz);
    let sy = smoothstep(y0 - 0.4, y0 - 0.05, p.y) * (1.0 - smoothstep(y1 + 0.02, y1 + 0.30, p.y));
    return sx * sz_front * sz_back * sy;
}

// (`--interior-pbr`) Where the market's practicals light [0..1]: the whole ground floor, the
// displays just inside the glass and ~0.5 m out of the entrance.
fn rt_in_interior_lights(p: vec3<f32>) -> f32 {
    if (rt_int.params.y_active.z < 0.5) {
        return 0.0;
    }
    let dp = p.xz - rt_int.params.origin_extent.xy;
    let lx = dot(dp, rt_int.params.inv_basis.xy);
    let lz = dot(dp, rt_int.params.inv_basis.zw);
    let w = rt_int.params.origin_extent.z;
    let d = rt_int.params.origin_extent.w;
    let y0 = rt_int.params.y_active.x;
    let y1 = rt_int.params.y_active.y;
    let sx = smoothstep(-0.15, 0.25, lx) * (1.0 - smoothstep(w - 0.25, w + 0.15, lx));
    let sz_front = smoothstep(-0.6, 0.25, lz);
    let sz_back = 1.0 - smoothstep(d - 0.25, d + 0.15, lz);
    let sy = smoothstep(y0 - 0.4, y0 - 0.05, p.y) * (1.0 - smoothstep(y1 + 0.02, y1 + 0.30, p.y));
    return sx * sz_front * sz_back * sy;
}

// (`--interior-pbr`) The practicals' units per candela, as sky.rs's gather (`interior_k`).
fn rt_interior_k() -> f32 {
    let key_g = lk_luma(look.key.xyz) * max(look.key_dir.y, 0.0) * rt_int.params.light_scale.z;
    let fill_g = lk_luma(look.hemi_sky.xyz + look.ambient.xyz + rt_sh(vec3<f32>(0.0, 1.0, 0.0)) * (look.ambient.w * 0.55));
    let day_k = 0.022 * max(0.45 + 0.55 * (key_g + fill_g), 0.75);
    return mix(day_k, rt_int.params.light_scale.x, rt_int.params.light_scale.y);
}

// (`--interior-pbr`) The store's light for a reflection ray that leaves through a seam, downward.
fn rt_interior_miss_radiance() -> vec3<f32> {
// sf:INTERIOR_PBR&SOURCE_LIGHTING+
    // A miss has no hit surface from which to return a lamp pool.
    return vec3f(0.);
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
    let int_k = rt_interior_k();
    return vec3<f32>(1.01, 0.98, 0.93) * (int_k * 8.0 / LK_PI);
// sf:INTERIOR_PBR+
}

// sf:end
// Visibility rays are also used for ambient probes and local lamps. Apply
// weather only at direct solar evaluations, never inside the ray query.
fn rt_solar_transmission() -> f32 {
// sf:SOURCE_LIGHTING+
    return 1. - clamp(look.sh[2].w, 0., 1.);
// sf:SOURCE_LIGHTING-
    return 1.;
// sf:end
}

fn rt_vpos(i: u32) -> vec3<f32> {
    let b = i * 5u;
    return vec3<f32>(bitcast<f32>(rt_verts[b]), bitcast<f32>(rt_verts[b + 1u]), bitcast<f32>(rt_verts[b + 2u]));
}

fn rt_dyn_vpos(v_rel: u32) -> vec3<f32> {
    let b = RT_DYN_VERT_BASE_W + v_rel * 5u;
    return vec3<f32>(bitcast<f32>(rt_dyn[b]), bitcast<f32>(rt_dyn[b + 1u]), bitcast<f32>(rt_dyn[b + 2u]));
}

// A posed blade is a two-sided surface. Its back face also blocks rays.
fn rt_is_fig_blade(kind: u32, part_flags: u32) -> bool {
    return kind == RT_DYN_KIND_FIG && part_flags == RT_DYN_PART_FIG_BLADE;
}

// Diagnostic lookup for a committed intersection. Pass the [FACES, TOTAL_WORDS)
// range from posed/layout.rs. Three index words per face immediately precede
// that range. Only the diagnostic caller reads the source permutation.
fn rt_fig_identity(custom: u32, geometry: u32, primitive: u32, faces: vec2u) -> vec2u {
    let miss = vec2u(0xffffffffu);
    if ((custom & (RT_DYN_BIT | RT_LEAF_BIT)) != RT_DYN_BIT ||
        faces.x < RT_DYN_IDX_BASE_W || faces.x >= faces.y || faces.y > arrayLength(&rt_dyn)) { return miss; }
    let ib = (custom & 0x7fffffu) * RT_DYN_INST_WORDS;
    if (ib >= RT_DYN_GEO_BASE_W || rt_dyn[ib + 5u] != RT_DYN_KIND_FIG) { return miss; }

    let count = faces.y - faces.x;
    if (count > (faces.x - RT_DYN_IDX_BASE_W) / 3u) { return miss; }
    let index_base = faces.x - 3u * count;
    let limit = (index_base - RT_DYN_GEO_BASE_W) / RT_DYN_GEO_WORDS;
    let first = rt_dyn[ib + 4u];
    if (first >= limit || geometry >= limit - first) { return miss; }
    let gb = RT_DYN_GEO_BASE_W + (first + geometry) * RT_DYN_GEO_WORDS;
    let role = rt_dyn[gb + 2u];
    if (role < RT_DYN_PART_FIG_FIRST || role > RT_DYN_PART_FIG_BLADE) { return miss; }

    let relative = rt_dyn[gb + 1u];
    if (relative < index_base - RT_DYN_IDX_BASE_W || relative >= faces.x - RT_DYN_IDX_BASE_W) { return miss; }
    let offset = RT_DYN_IDX_BASE_W + relative - index_base;
    if (offset % 3u != 0u || primitive >= count - offset / 3u) { return miss; }
    let face = rt_dyn[faces.x + offset / 3u + primitive];
    if (face >= count) { return miss; }
    return vec2u(rt_dyn[gb + 3u], face);
}

// Isotropic 3D lattice hash -> [0, 1) (integer bit-mix; avoids directional sine bands).
fn rt_hash31(p: vec3<i32>) -> f32 {
    var h = bitcast<u32>(p.x) * 374761393u + bitcast<u32>(p.y) * 668265263u + bitcast<u32>(p.z) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0x00ffffffu) * (1.0 / 16777216.0);
}

// Smooth trilinear 3D value noise in [0, 1] for isotropic dappled foliage shading.
fn rt_vnoise3(p: vec3<f32>) -> f32 {
    let fl = floor(p);
    let i = vec3<i32>(fl);
    let f = p - fl;
    let u = f * f * (3.0 - 2.0 * f);
    let c000 = rt_hash31(i + vec3<i32>(0, 0, 0));
    let c100 = rt_hash31(i + vec3<i32>(1, 0, 0));
    let c010 = rt_hash31(i + vec3<i32>(0, 1, 0));
    let c110 = rt_hash31(i + vec3<i32>(1, 1, 0));
    let c001 = rt_hash31(i + vec3<i32>(0, 0, 1));
    let c101 = rt_hash31(i + vec3<i32>(1, 0, 1));
    let c011 = rt_hash31(i + vec3<i32>(0, 1, 1));
    let c111 = rt_hash31(i + vec3<i32>(1, 1, 1));
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// sf:TRACE_CUTOUTS+
// A UV0 mask controls coverage, independently of the colour mip used at
// a bounce. A ray has no screen derivatives. Sample the authored edge at
// level zero using the same packed UVs, layer, repeat sampler and cutoff
// as draw.wgsl. Opaque geometry stays hardware-opaque.
fn rt_covers(h: RayIntersection) -> bool {
    if ((h.instance_custom_data & RT_DYN_BIT) != 0u) { return true; }
    let g = rt_geos[h.instance_custom_data + h.geometry_index];
    if ((g.kind & RT_UV0_CUTOUT) == 0u) { return true; }
    let m = rt_fetch_mat(g.material);
    if (m.layer < 0 || u32(m.layer) >= textureNumLayers(rt_albedo_tex)) { return false; }
    let at = g.first_index + 3u * h.primitive_index;
    let a = unpack2x16float(rt_verts[(g.base_vertex + rt_idx[at]) * 5u + 4u]);
    let b = unpack2x16float(rt_verts[(g.base_vertex + rt_idx[at + 1u]) * 5u + 4u]);
    let c = unpack2x16float(rt_verts[(g.base_vertex + rt_idx[at + 2u]) * 5u + 4u]);
    let w = h.barycentrics;
    let uv = a * (1. - w.x - w.y) + b * w.x + c * w.y;
    return textureSampleLevel(rt_albedo_tex, rt_albedo_samp, uv, m.layer, 0.).a >= m.base.a;
}

// Used where force-opaque would incorrectly fill the holes. Dynamic
// foliage keeps its pass-specific treatment after the traversal.
fn rt_covered_hit(o: vec3f, d: vec3f, tmin: f32, tmax: f32, flags: u32) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(flags, RT_MASK_SCENE, tmin, tmax, o, d));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_covers(c)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq);
}

// sf:end
// sf:end
// sf:end
// (`--true-sources`) The share of the sky a ray keeps through a single street tree's crown in leaf:
// the mean of the measured beam's 1.3 to 5.3 % (canopy.rs `BEAM_TRANSMISSIVITY_IN_LEAF`, Konarska
// et al. 2014). A ray that hit a crown (`flags`) and passes over every leaf face to the sky brings it.
const RT_CROWN_SKY: f32 = 0.033;
fn rt_crown_sky(o: vec3<f32>, d: vec3<f32>, reach: f32, flags: u32) -> f32 {
    if (!TRUE_SOURCES || (flags & RT_HF_FOLIAGE) == 0u) { return 0.0; }
// sf:SOURCE_LIGHTING+
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_NO_OPAQUE, RT_MASK_SCENE, 0.0, reach, o, d));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && !rt_leaf_face(c.instance_custom_data, c.geometry_index, c.primitive_index)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    if (rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return RT_CROWN_SKY; }
// sf:end
    return 0.0;
}

// sf:SOURCE_LIGHTING+
fn rt_leaf_face(custom: u32, geo: u32, tri: u32) -> bool {
    if ((custom & RT_DYN_BIT) == 0u) { return false; }
    let ib = (custom & 0x7fffffu) * RT_DYN_INST_WORDS;
    // Exact opaque blades occlude at the measured hit, even on a forced candidate query.
    if (rt_dyn[ib + 5u] == RT_DYN_KIND_FIG) { return false; }
    let gb = RT_DYN_GEO_BASE_W + (rt_dyn[ib + 4u] + geo) * RT_DYN_GEO_WORDS;
    if (rt_dyn[gb + 2u] == RT_DYN_PART_FOLIAGE) { return true; }
    let ia = RT_DYN_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * tri;
    let i0 = rt_dyn[gb] + rt_dyn[ia];
    return (rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u] >> 24u) == RT_DYN_VTAG_FOLIAGE;
}

// (`--canopy-shade`; set by `rt_scene.rs module_source`) A leaf face is a gap or a leaf, not an
// even veil: 18 % of it is open (the threshold, on this noise), so a ray through a crown's two faces
// keeps 3.3 % on average, the measured beam (canopy.rs `BEAM_TRANSMISSIVITY_IN_LEAF`).
const RT_CROWN_MEASURED: bool = false;
fn rt_crown_transmission(p: vec3f) -> f32 {
    let density = 0.60 * rt_vnoise3(p * 2.4) + 0.40 * rt_vnoise3(p * 6.8 + vec3f(13.7, 29.1, 7.3));
    if (RT_CROWN_MEASURED) { return 1.0 - smoothstep(0.364, 0.404, density); }
    return mix(0.18, 0.56, smoothstep(0.28, 0.78, density));
}

// First use the ordinary hardware opaque query. A crown can dim sunlight,
// but it is never evidence of open sky behind it. Only on that branch run
// a second query over the entire segment, confirming all non-leaf faces.
// The separation used for sampling *density* must not skip thin blockers.
fn rt_key_segment(o: vec3f, l: vec3f, tmin: f32, reach: f32, primary: bool) -> vec3f {
    if (reach <= tmin) { return vec3f(1., reach, 0.); }
    var rq: ray_query;
// sf:SOURCE_LIGHTING&TRACE_CUTOUTS+
    let first = rt_covered_hit(o, l, tmin, reach, RAY_FLAG_NONE);
// sf:SOURCE_LIGHTING&!TRACE_CUTOUTS+
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, tmin, reach, o, l));
    while (rayQueryProceed(&rq)) {}
    let first = rayQueryGetCommittedIntersection(&rq);
// sf:SOURCE_LIGHTING+
    if (first.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return vec3f(1., reach, 0.); }
    if (!rt_leaf_face(first.instance_custom_data, first.geometry_index, first.primitive_index)) {
        return vec3f(0., first.t, 0.);
    }
    let start = first.t;
    var next_leaf = reach;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_NO_OPAQUE, RT_MASK_SCENE, tmin, reach, o, l));
    while (rayQueryProceed(&rq)) {
        let face = rayQueryGetCandidateIntersection(&rq);
        if (face.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
// sf:SOURCE_LIGHTING&TRACE_CUTOUTS+
            if (!rt_covers(face)) { continue; }
// sf:SOURCE_LIGHTING+
            if (!rt_leaf_face(face.instance_custom_data, face.geometry_index, face.primitive_index)) {
                rayQueryConfirmIntersection(&rq);
            } else if (!primary && face.t >= start + 0.14) {
                next_leaf = min(next_leaf, face.t);
            }
        }
    }
    let wall = rayQueryGetCommittedIntersection(&rq);
    if (wall.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        return vec3f(0., select(start, wall.t, primary), 1.);
    }
    if (primary) { return vec3f(1., reach, 1.); }
    var transmission = rt_crown_transmission(o + l * start);
    if (next_leaf < reach) { transmission *= rt_crown_transmission(o + l * next_leaf); }
    return vec3f(transmission, start, 1.);
}
// sf:end

// Reflected hits and probe texels can be much farther from the tangent
// origin than screen receivers. Limit secondary lighting to the continuous
// portion of the ray inside planet::LIGHTING_REACH_M. A visibility test
// between two known points must still test its entire original segment.
fn rt_secondary_reach(o: vec3f, d: vec3f, requested: f32) -> f32 {
    if (!lk_regional_view()) { return requested; }
    let radius2 = 768. * 768.;
    let inside = radius2 - dot(o.xz, o.xz);
    if (inside < 0.) { return 0.; }
    let end = o.xz + requested * d.xz;
    if (dot(end, end) <= radius2) { return requested; }

    // Positive root of a*t² + 2*b*t - inside = 0. For outward rays
    // use the equivalent quotient to avoid cancellation near the rim.
    let a = dot(d.xz, d.xz);
    let b = dot(o.xz, d.xz);
    let root = sqrt(b * b + a * inside);
    if (b > 0.) { return min(requested, inside / (root + b)); }
    return min(requested, (root - b) / a);
}

// Key-light visibility + nearest blocker distance from `o` along unit sun direction `l`
// within `[tmin, reach]`: returns `vec2(vis, blocker_dist_m)` for secondary reflections & GI.
// Static city geometry (including hollow-shell `RT_F_GLASS` building facades) and dynamic
// vehicles (including cabins/glass) are 100% opaque so direct sun never punches through
// solid buildings or car interiors; dynamic foliage crowns transmit soft dappled sunlight.
fn rt_sun_visibility(o: vec3<f32>, l: vec3<f32>, tmin: f32, requested: f32) -> vec2<f32> {
    // Keep every blocker up to the local horizon. An empty segment
    // retains the rig's sunlight and reports only the distance tested.
    let reach = rt_secondary_reach(o, l, requested);
// sf:SOURCE_LIGHTING+
    return rt_key_segment(o, l, tmin, reach, false).xy;
// sf:SOURCE_LIGHTING-
    if (reach <= tmin) {
        return vec2<f32>(1.0, reach);
    }
    var rq: ray_query;
    var vis = 1.0;
    var cur_t = tmin;
    var first_blocker = reach;
    for (var step = 0u; step < 2u; step = step + 1u) {
        if (cur_t >= reach || vis <= 0.02) {
            break;
        }
// sf:!SOURCE_LIGHTING&TRACE_CUTOUTS+
        let h = rt_covered_hit(o, l, cur_t, reach, RAY_FLAG_NONE);
// sf:!SOURCE_LIGHTING&!TRACE_CUTOUTS+
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, cur_t, reach, o, l));
        while (rayQueryProceed(&rq)) {}
        let h = rayQueryGetCommittedIntersection(&rq);
// sf:!SOURCE_LIGHTING+
        if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
            break;
        }
        first_blocker = min(first_blocker, h.t);
        if ((h.instance_custom_data & RT_DYN_BIT) != 0u) {
            let slot = h.instance_custom_data & 0x7fffffu;
            let ib = slot * RT_DYN_INST_WORDS;
            let geo_base = rt_dyn[ib + 4u];
            let gb = RT_DYN_GEO_BASE_W + (geo_base + h.geometry_index) * RT_DYN_GEO_WORDS;
            let v_rel = rt_dyn[gb];
            let i_rel = rt_dyn[gb + 1u];
            let part_flags = rt_dyn[gb + 2u];
            let ia = RT_DYN_IDX_BASE_W + i_rel + 3u * h.primitive_index;
            let i0 = v_rel + rt_dyn[ia];
            let vtag = u32(round(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u]).a * 255.0));
            if (part_flags == RT_DYN_PART_FOLIAGE || vtag == RT_DYN_VTAG_FOLIAGE) {
                let hp = o + l * h.t;
                let n_leaf = 0.60 * rt_vnoise3(hp * 2.4) + 0.40 * rt_vnoise3(hp * 6.8 + vec3<f32>(13.7, 29.1, 7.3));
                let trans = mix(0.18, 0.56, smoothstep(0.28, 0.78, n_leaf));
                vis = vis * trans;
                cur_t = h.t + 0.14;
                continue;
            }
        }
        return vec2<f32>(0.0, first_blocker);
    }
    return vec2<f32>(vis, first_blocker);
// sf:end
}

// (`--rt-shadows`, rt_leaf.rs) one texel of a leaf mask (4 to a word), repeat addressing.
fn rt_leaf_texel(base: u32, res: u32, x: i32, y: i32) -> f32 {
    let i = (bitcast<u32>(y) & (res - 1u)) * res + (bitcast<u32>(x) & (res - 1u));
    let w = rt_dyn[RT_LEAF_MASK_BASE_W + base + (i >> 2u)];
    return f32((w >> ((i & 3u) * 8u)) & 255u) * (1.0 / 255.0);
}

// The cascades' alpha at `uv` (props_shadow.wgsl `prop_shadow_cut_fs`: the bilinear sampler with
// repeat addressing over the mip it reads); rt_leaf.rs `mask_alpha` is its CPU reference.
fn rt_leaf_alpha(desc: u32, uv: vec2<f32>) -> f32 {
    let res = 1u << (desc >> RT_LEAF_MASK_RES_SHIFT);
    let base = desc & ((1u << RT_LEAF_MASK_RES_SHIFT) - 1u);
    let t = uv * f32(res) - 0.5;
    let fl = floor(t);
    let f = t - fl;
    let x = i32(fl.x);
    let y = i32(fl.y);
    let top = mix(rt_leaf_texel(base, res, x, y), rt_leaf_texel(base, res, x + 1, y), f.x);
    let bot = mix(rt_leaf_texel(base, res, x, y + 1), rt_leaf_texel(base, res, x + 1, y + 1), f.x);
    return mix(top, bot, f.y);
}

// Whether a leaf card twin's candidate triangle stops the sun: the texel under the hit (its UV
// interpolated by the hit's barycentrics) passes the cascades' cutoff (`rt_dyn` leaf header).
fn rt_leaf_card_blocks(custom: u32, geometry_index: u32, primitive_index: u32, bary: vec2<f32>) -> bool {
    let gb = RT_LEAF_GEO_BASE_W + ((custom & (RT_LEAF_BIT - 1u)) + geometry_index) * RT_DYN_GEO_WORDS;
    let desc = rt_dyn[gb + 3u];
    if (desc == RT_LEAF_MASK_OPAQUE) {
        return true;
    }
    let v_rel = rt_dyn[gb];
    let ia = RT_LEAF_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * primitive_index;
    let uv0 = unpack2x16unorm(rt_dyn[RT_LEAF_VERT_BASE_W + (v_rel + rt_dyn[ia]) * 4u + 3u]);
    let uv1 = unpack2x16unorm(rt_dyn[RT_LEAF_VERT_BASE_W + (v_rel + rt_dyn[ia + 1u]) * 4u + 3u]);
    let uv2 = unpack2x16unorm(rt_dyn[RT_LEAF_VERT_BASE_W + (v_rel + rt_dyn[ia + 2u]) * 4u + 3u]);
    let uv = uv0 * (1.0 - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    return rt_leaf_alpha(desc, uv) >= bitcast<f32>(rt_dyn[RT_LEAF_MASK_BASE_W]);
}

// Primary `--rt-shadows` visibility helper: returns `vec3(vis_opaque, blocker_dist_m, foliage_hit)`.
// All static buildings (including `RT_F_GLASS`), vehicles (including glass/cabins), pedestrians,
// tree trunks, poles, signs and street furniture are 100% opaque (`vis_opaque = 0.0`).
// A crown traced as its leaf cards (rt_leaf.rs; its instance carries `RT_DYN_INST_HAS_CARDS`) shades
// as the cascades draw it: each card the ray meets is a candidate, confirmed where its texel passes
// the cutoff (the alpha-tested any-hit), and the crown's coarse stand-in is passed over. A crown
// without cards keeps the stand-in: its proxies (`RT_DYN_PART_FOLIAGE` / `RT_DYN_VTAG_FOLIAGE`) are
// stepped past while setting `foliage_hit = 1.0`, so `rt_composite.wgsl` hands that texel to the
// shadow map (`min(vis_rt_opaque, vis_csm)`). Every other candidate blocks, as under
// `RAY_FLAG_FORCE_OPAQUE`.
fn rt_sun_visibility_primary(o: vec3<f32>, l: vec3<f32>, tmin: f32, reach: f32) -> vec3<f32> {
// sf:SOURCE_LIGHTING&!RT_LEAF_SHADOWS+
    return rt_key_segment(o, l, tmin, reach, true);
// sf:!SOURCE_LIGHTING&!RT_LEAF_SHADOWS+
    if (reach <= tmin) {
        return vec3<f32>(1.0, reach, 0.0);
    }
    var rq: ray_query;
    var cur_t = tmin;
    var foliage_hit = 0.0;
    for (var step = 0u; step < 6u; step = step + 1u) {
        if (cur_t >= reach) {
            break;
        }
// sf:!SOURCE_LIGHTING&!RT_LEAF_SHADOWS&TRACE_CUTOUTS+
        let h = rt_covered_hit(o, l, cur_t, reach, RAY_FLAG_NONE);
// sf:!SOURCE_LIGHTING&!RT_LEAF_SHADOWS&!TRACE_CUTOUTS+
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, cur_t, reach, o, l));
        while (rayQueryProceed(&rq)) {}
        let h = rayQueryGetCommittedIntersection(&rq);
// sf:!SOURCE_LIGHTING&!RT_LEAF_SHADOWS+
        if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
            break;
        }
        if ((h.instance_custom_data & RT_DYN_BIT) != 0u) {
            let slot = h.instance_custom_data & 0x7fffffu;
            let ib = slot * RT_DYN_INST_WORDS;
            let geo_base = rt_dyn[ib + 4u];
            let gb = RT_DYN_GEO_BASE_W + (geo_base + h.geometry_index) * RT_DYN_GEO_WORDS;
            let v_rel = rt_dyn[gb];
            let i_rel = rt_dyn[gb + 1u];
            let part_flags = rt_dyn[gb + 2u];
            let ia = RT_DYN_IDX_BASE_W + i_rel + 3u * h.primitive_index;
            let i0 = v_rel + rt_dyn[ia];
            let vtag = u32(round(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u]).a * 255.0));
            if (part_flags == RT_DYN_PART_FOLIAGE || vtag == RT_DYN_VTAG_FOLIAGE) {
                foliage_hit = 1.0;
                cur_t = h.t + 0.08;
                continue;
            }
        }
        return vec3<f32>(0.0, h.t, foliage_hit);
    }
    return vec3<f32>(1.0, reach, foliage_hit);
// sf:RT_LEAF_SHADOWS+
    if (reach <= tmin) {
        return vec3<f32>(1.0, reach, 0.0);
    }
    var rq: ray_query;
    var cur_t = tmin;
    var foliage_hit = 0.0;
    for (var step = 0u; step < 6u; step = step + 1u) {
        if (cur_t >= reach) {
            break;
        }
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_SCENE | RT_MASK_LEAF_CARDS, cur_t, reach, o, l));
        while (rayQueryProceed(&rq)) {
            let c = rayQueryGetCandidateIntersection(&rq);
            if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
                continue;
            }
// sf:RT_LEAF_SHADOWS&TRACE_CUTOUTS+
            if (!rt_covers(c)) { continue; }
// sf:RT_LEAF_SHADOWS+
            if ((c.instance_custom_data & (RT_DYN_BIT | RT_LEAF_BIT)) == (RT_DYN_BIT | RT_LEAF_BIT)) {
                if (c.t >= RT_LEAF_SELF_M && rt_leaf_card_blocks(c.instance_custom_data, c.geometry_index, c.primitive_index, c.barycentrics)) {
                    rayQueryConfirmIntersection(&rq);
                }
                continue;
            }
            if ((c.instance_custom_data & RT_DYN_BIT) != 0u) {
                let ib = (c.instance_custom_data & 0x7fffffu) * RT_DYN_INST_WORDS;
                let gb = RT_DYN_GEO_BASE_W + (rt_dyn[ib + 4u] + c.geometry_index) * RT_DYN_GEO_WORDS;
                if ((rt_dyn[ib + 7u] & RT_DYN_INST_HAS_CARDS) != 0u && rt_dyn[gb + 2u] == RT_DYN_PART_FOLIAGE) {
                    continue;
                }
            }
            rayQueryConfirmIntersection(&rq);
        }
        let h = rayQueryGetCommittedIntersection(&rq);
        if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
            break;
        }
        if ((h.instance_custom_data & (RT_DYN_BIT | RT_LEAF_BIT)) == RT_DYN_BIT) {
            let slot = h.instance_custom_data & 0x7fffffu;
            let ib = slot * RT_DYN_INST_WORDS;
            let geo_base = rt_dyn[ib + 4u];
            let gb = RT_DYN_GEO_BASE_W + (geo_base + h.geometry_index) * RT_DYN_GEO_WORDS;
            let v_rel = rt_dyn[gb];
            let i_rel = rt_dyn[gb + 1u];
            let part_flags = rt_dyn[gb + 2u];
            let ia = RT_DYN_IDX_BASE_W + i_rel + 3u * h.primitive_index;
            let i0 = v_rel + rt_dyn[ia];
            let vtag = u32(round(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u]).a * 255.0));
            // (a carded crown's wood tagged foliage, a palm's opaque fronds, is wood: the cascades draw it solid)
            let carded = (rt_dyn[ib + 7u] & RT_DYN_INST_HAS_CARDS) != 0u;
            if (!carded && (part_flags == RT_DYN_PART_FOLIAGE || vtag == RT_DYN_VTAG_FOLIAGE)) {
                foliage_hit = 1.0;
                cur_t = h.t + 0.08;
                continue;
            }
        }
        return vec3<f32>(0.0, h.t, foliage_hit);
    }
    return vec3<f32>(1.0, reach, foliage_hit);
// sf:end
}

// The key's visibility from a point: any hit toward the sun within `reach` (with dappled
// foliage & partial glass transmission via `rt_sun_visibility`).
fn rt_sun_visible(o: vec3<f32>, l: vec3<f32>, reach: f32) -> f32 {
// sf:RT_REFINE-
    let tmin = 0.02;
// sf:RT_REFINE+
    // (`--rt-refine`) from 6 mm: a thin shelf, sill or kerb lip shades what is under it
    let tmin = 0.006;
// sf:end
// sf:SOURCE_LIGHTING+
    // sun:any-hit
    // A clear segment is lit and any face that is not a leaf makes it dark,
    // whichever is nearest. Only a leaf needs the whole query below.
    let limit = rt_secondary_reach(o, l, reach);
    if (limit > tmin) {
// sf:SOURCE_LIGHTING&TRACE_CUTOUTS+
        let found = rt_covered_hit(o, l, tmin, limit, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
// sf:SOURCE_LIGHTING&!TRACE_CUTOUTS+
        var rq: ray_query;
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, tmin, limit, o, l));
        while (rayQueryProceed(&rq)) {}
        let found = rayQueryGetCommittedIntersection(&rq);
// sf:SOURCE_LIGHTING+
        if (found.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { return 1.; }
        if (!rt_leaf_face(found.instance_custom_data, found.geometry_index, found.primitive_index)) { return 0.; }
    }
    // sun:any-hit-end
// sf:end
    return rt_sun_visibility(o, l, tmin, reach).x;
}

// Signed shore field at world `xz`: x = signed distance to shore (+ water, - land, m), y = beach weight.
// Texel-centre UV mapping mirrors `water.wgsl::w_field_at`.
fn rt_water_shore(xz: vec2<f32>) -> vec2<f32> {
    if (rt_water.sea.y < 0.5 || rt_water.field.z <= 1.0 || rt_water.field.w <= 1.0) {
        return vec2<f32>(-400.0, 0.0);
    }
    let dims = vec2<f32>(textureDimensions(rt_water_field, 0));
    let t = (xz - rt_water.field.xy) / rt_water.field.zw * (dims - 1.0);
    return textureSampleLevel(rt_water_field, rt_water_samp, (t + 0.5) / dims, 0.0).xy;
}

// Animated 2-octave capillary/swell water normal in world space (fades smoothly with distance).
fn rt_water_normal(xz: vec2<f32>, dist: f32) -> vec3<f32> {
    let t = rt_water.sea.z;
    let rough = clamp(rt_water.sea.w, 0.04, 0.55);
    let fade = 1.0 - smoothstep(140.0, 720.0, dist);
    if (fade <= 0.005) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    let p1 = vec3<f32>(xz.x * 0.22 + t * 0.35, t * 0.28, xz.y * 0.22 - t * 0.24);
    let p2 = vec3<f32>(xz.x * 0.78 - t * 0.62 + 19.3, t * 0.55, xz.y * 0.78 + t * 0.48 + 7.1);
    let eps = 0.28;
    let h0 = 0.62 * rt_vnoise3(p1) + 0.38 * rt_vnoise3(p2);
    let hx = 0.62 * rt_vnoise3(p1 + vec3<f32>(eps, 0.0, 0.0)) + 0.38 * rt_vnoise3(p2 + vec3<f32>(eps * 2.0, 0.0, 0.0));
    let hz = 0.62 * rt_vnoise3(p1 + vec3<f32>(0.0, 0.0, eps)) + 0.38 * rt_vnoise3(p2 + vec3<f32>(0.0, 0.0, eps * 2.0));
    let amp = rough * 0.42 * fade;
    return normalize(vec3<f32>((h0 - hx) * amp / eps, 1.0, (h0 - hz) * amp / eps));
}

// Physical SF Bay / Pacific optical water shading for near (`rt_hit_light_ex`) and far
// (`rt_eval_far_water`) hits: shallow/deep water body scatter, Schlick Fresnel sky + cloud dome
// reflection, optional BVH sun-visibility shadowing, and specular sun sparkle.
fn rt_eval_water_radiance(
    hit_p: vec3<f32>,
    n_w: vec3<f32>,
    d: vec3<f32>,
    body_col: vec3<f32>,
    env_i: f32,
    reach: f32,
    trace_shadow: bool,
    include_specular: bool,
) -> vec3<f32> {
    let day_sun = smoothstep(-0.02, 0.08, look.sun.y);
    let night_w = 1.0 - day_sun;
    let l = look.key_dir.xyz;
    var sun_vis = 1.0;
    if (trace_shadow && look.sun.y > -0.04 && look.key_dir.w > 0.0 && reach > 0.02) {
        sun_vis = rt_sun_visible(hit_p + vec3<f32>(0.0, 0.05, 0.0), l, reach);
    }
    sun_vis *= rt_solar_transmission();
    let nv = max(dot(n_w, -d), 0.0);
    let f_w = 0.02 + 0.98 * pow(1.0 - nv, 5.0);
    let wr = reflect(d, n_w);
    let sky_r = rt_sample_sky_clouds(wr, env_i, night_w);
    let irr_up = rt_rig_irradiance(vec3<f32>(0.0, 1.0, 0.0));
    let sun_body = look.key.xyz * (max(look.sun.y, 0.0) * sun_vis * day_sun * 0.35);
    let scatter = (body_col / LK_PI) * (irr_up + sun_body);
    var out = scatter * (1.0 - f_w) + sky_r * f_w;
    if (include_specular && sun_vis > 0.0 && day_sun > 0.01 && look.sun.y > 0.0) {
        let rough = clamp(rt_water.sea.w, 0.04, 0.55);
        let spec_exp = mix(180.0, 36.0, clamp((rough - 0.04) / 0.45, 0.0, 1.0));
        let sparkle = pow(max(dot(wr, l), 0.0), spec_exp) * sun_vis * day_sun * f_w;
        out = out + look.key.xyz * (sparkle * 0.85);
    }
    return out;
}

// Far shore-masked analytic SF Bay / Pacific water evaluation for `rt_reflect.wgsl` misses:
// returns `vec4(radiance, t_sea)` on a valid water hit in `(min_t, max_t]`, else `vec4(0, 0, 0, -1)`.
fn rt_eval_far_water(o: vec3<f32>, d: vec3<f32>, min_t: f32, max_t: f32, env_i: f32) -> vec4<f32> {
    if (rt_water.sea.y < 0.5 || d.y >= -1e-4) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let t_sea = (rt_water.sea.x - o.y) / d.y;
    if (t_sea <= min_t || t_sea > max_t) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let wp = o + d * t_sea;
    let sh = rt_water_shore(wp.xz);
    if (sh.x <= -0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let shallow = 1.0 - smoothstep(0.0, 28.0, max(sh.x, 0.0));
    let body_col = mix(vec3<f32>(0.012, 0.042, 0.068), vec3<f32>(0.032, 0.095, 0.098), shallow);
    let nw = rt_water_normal(wp.xz, t_sea);
    let rad = rt_eval_water_radiance(wp, nw, d, body_col, env_i, 0.0, false, true);
    return vec4<f32>(rad, t_sea);
}

struct RtHit {
    // false: the ray left the scene within its reach
    hit: bool,
    t: f32,
    // the hit triangle's normal, facing the ray's origin
    n: vec3<f32>,
    albedo: vec3<f32>,
// sf:SURFACE_LIGHTING+
    conductor_f0: vec3f,
    metal: f32,
    rough: f32,
// sf:end
    // hit emission (linear rgb): kit neon/lit signs (all tiers) + material emissive (`--rt-refine`)
    emissive: vec3<f32>,
    // the hit's material flags (RT_F_GLASS: a pane; RT_HF_* in bits 21, 22, 24..31)
    flags: u32,
// sf:PALACE_LAGOON+
    palace_garden: bool,
// sf:end
// sf:INTERIOR_DAYLIGHT&LIGHT_FIELD+
    cloth_ratio: f32,
// sf:end
    // lc:member
};

// S1 lettered-sign ink palette (matching `draw.wgsl` `SGN_INKS`, linear RGB) for RT sign reflections.
// sf:SURFACE_LIGHTING+
// Separate the base color of bare conductor grains from diffuse paint.
// Keep a linear mixture for worn, partially exposed areas. Water, dielectric
// glazing, coated vehicle bodies and lights keep their dedicated responses.
fn rt_proxy_finish(tag: u32) -> vec2f {
    let bits = tag - 8u;
    return vec2f(f32(bits & 15u) / 15., f32(bits >> 4u) / 14.);
}

fn rt_finish(h: RtHit, rough: f32, metal: f32) -> RtHit {
    var r = h;
    r.metal = clamp(metal, 0.0, 1.0);
    r.rough = clamp(rough, 0.04, 1.0);
    r.conductor_f0 = clamp(h.albedo, vec3f(0.0), vec3f(1.0));
    r.albedo = h.albedo * (1.0 - r.metal);
    return r;
}

fn rt_metal_fresnel(f0: vec3f, vh: f32) -> vec3f {
    return mix(f0, vec3f(1.0), pow(1.0 - clamp(vh, 0., 1.), 5.0));
}

fn rt_smith_g1(c: f32, a2: f32) -> f32 {
    let u = max(c, 0.);
    return 2.0 * u / max(u + sqrt(a2 + (1.0 - a2) * u * u), 1e-6);
}

// Specular BRDF only. The incoming irradiance already contains N.L.
fn rt_metal_brdf(h: RtHit, v: vec3f, l: vec3f) -> vec3f {
    let nl = dot(h.n, l);
    let nv = dot(h.n, v);
    if (nl <= 0.0 || nv <= 0.0 || h.metal <= 0.) { return vec3f(0.); }
    let halfway = normalize(v + l);
    let nh = clamp(dot(h.n, halfway), 0., 1.);
    let a = h.rough * h.rough;
    let a2 = a * a;
    let den = (1. - nh * nh) + nh * nh * a2;
    let d = a2 / (LK_PI * den * den);
    let g = rt_smith_g1(nl, a2) * rt_smith_g1(nv, a2);
    return rt_metal_fresnel(h.conductor_f0, dot(v, halfway))
        * (h.metal * d * g / max(4. * nl * nv, 1e-7));
}

struct RtScatter { dir: vec3f, weight: vec3f };

// Sample the visible GGX normal distribution in the stretched view frame.
// The visibility term toward the eye cancels with the sampling density.
fn rt_metal_scatter(h: RtHit, v: vec3f, u: vec2f) -> RtScatter {
    let t = rt_basis(h.n);
    let a = h.rough * h.rough;
    let vh = normalize(vec3f(a * dot(v,t[0]), a * dot(v,t[1]), max(dot(v,h.n), 1e-5)));
    let phi = 2.0 * LK_PI * u.y;
    let x = sqrt(u.x) * cos(phi);
    let y = mix(sqrt(max(0., 1. - x*x)), sqrt(u.x) * sin(phi), 0.5 + 0.5 * vh.z);
    let lensq = dot(vh.xy, vh.xy);
    let axis = select(vec3f(1.,0.,0.), vec3f(-vh.y,vh.x,0.) * inverseSqrt(max(lensq, 1e-12)), lensq > 1e-12);
    let m = x * axis + y * cross(vh, axis) + sqrt(max(0.,1. - x*x - y*y)) * vh;
    let half_vec = normalize(t[0] * (a * m.x) + t[1] * (a * m.y) + h.n * max(m.z, 0.));
    let l = reflect(-v, half_vec);
    let weight = rt_metal_fresnel(h.conductor_f0, dot(v,half_vec)) * rt_smith_g1(dot(h.n,l),a*a);
    return RtScatter(l, weight);
}
// sf:end

fn rt_sgn_ink(ink: u32) -> vec3<f32> {
    if (ink == 0u) {
        return vec3<f32>(0.88, 0.82, 0.68);
    } else if (ink == 1u) {
        return vec3<f32>(0.012, 0.012, 0.014);
    } else if (ink == 2u) {
        return vec3<f32>(0.74, 0.42, 0.036);
    } else if (ink == 3u) {
        return vec3<f32>(0.56, 0.018, 0.022);
    } else if (ink == 4u) {
        return vec3<f32>(0.84, 0.11, 0.36);
    }
    return vec3<f32>(0.026, 0.11, 0.56);
}

// Vivid SF neon-tube colour for S1 lettered neon signs (`draw.wgsl` `SGN_NEON`).
fn rt_sgn_neon_col(ink: u32, cell: u32, field: u32) -> vec3<f32> {
    let nh = (cell * 2246822519u ^ ink * 3266489917u ^ field * 2654435761u) % 6u;
    if (ink == 5u) {
        return select(vec3<f32>(0.10, 0.56, 1.0), vec3<f32>(0.08, 0.92, 0.88), (nh & 1u) != 0u);
    } else if (ink == 4u) {
        return select(vec3<f32>(1.0, 0.16, 0.58), vec3<f32>(0.96, 0.24, 0.92), (nh & 1u) != 0u);
    } else if (ink == 3u) {
        return select(vec3<f32>(1.0, 0.12, 0.10), vec3<f32>(1.0, 0.28, 0.08), (nh & 1u) != 0u);
    } else if (ink == 2u) {
        return select(vec3<f32>(1.0, 0.64, 0.10), vec3<f32>(0.14, 0.96, 0.44), nh == 0u || nh == 3u);
    } else if (ink == 0u) {
        return select(vec3<f32>(0.92, 0.97, 1.0), vec3<f32>(1.0, 0.84, 0.52), (nh & 1u) != 0u);
    }
    return vec3<f32>(1.0, 0.36, 0.18);
}

// Keep the normal perpendicular to the transformed triangle under non-uniform
// prop scale. A row vector times the inverse affine matrix gives the inverse
// transpose in xyz. The translation affects only w.
fn rt_proxy_normal(n: vec3<f32>, object_to_world: mat4x3<f32>, world_to_object: mat4x3<f32>) -> vec3<f32> {
// sf:SURFACE_LIGHTING+
    return (n * world_to_object).xyz;
// sf:SURFACE_LIGHTING-
    return (object_to_world * vec4<f32>(n, 0.0)).xyz;
// sf:end
}

// Per-joint instances can have nonuniform scale even without surface lighting.
fn rt_dynamic_normal(local_normal: vec3f, object_to_world: mat4x3f, world_to_object: mat4x3f, kind: u32) -> vec3f {
// sf:SURFACE_LIGHTING-
    if (kind == RT_DYN_KIND_FIG) { return (local_normal * world_to_object).xyz; }
// sf:end
    return rt_proxy_normal(local_normal, object_to_world, world_to_object);
}

fn rt_canopy_edge(n: vec3<f32>, d: vec3<f32>) -> f32 {
// sf:SURFACE_LIGHTING+
    // Avoid biasing small triangles toward +X as inverse scale shrinks n.
    let unit = n * inverseSqrt(max(dot(n, n), 1e-30));
    return pow(clamp(1.0 - abs(dot(unit, d)), 0.0, 1.0), 1.15);
// sf:SURFACE_LIGHTING-
    let unit = normalize(n + vec3<f32>(1e-6, 0.0, 0.0));
    return pow(1.0 - abs(dot(unit, d)), 1.15);
// sf:end
}

// sf:PHOTOREAL-
// Whether the non-opaque candidate `ch` of the ray (o, d) is a hit: an
// authored cutout's texel, or the lace of a dynamic foliage proxy.
fn rt_accepts(ch: RayIntersection, o: vec3f, d: vec3f) -> bool {
// sf:!PHOTOREAL&TRACE_CUTOUTS+
    if ((ch.instance_custom_data & RT_DYN_BIT) == 0u) {
        return rt_covers(ch);
    }
// sf:PHOTOREAL-
    // Exact geometry normally commits in hardware. Never punch proxy gaps
    // in a blade if the backend presents it as a candidate.
    let cslot = ch.instance_custom_data & 0x7fffffu;
    if ((ch.instance_custom_data & RT_DYN_BIT) != 0u &&
        rt_dyn[cslot * RT_DYN_INST_WORDS + 5u] == RT_DYN_KIND_FIG) {
        return true;
    }
    let cp = o + d * ch.t;
    let n1 = rt_vnoise3(cp * 2.8);
    let n2 = rt_vnoise3(cp * 7.8 + vec3<f32>(17.3, 31.7, 11.1));
    let lace = 0.56 * n1 + 0.44 * n2;
    var thresh = 0.40;
    if ((ch.instance_custom_data & RT_DYN_BIT) != 0u) {
        let cgb = RT_DYN_GEO_BASE_W + (rt_dyn[cslot * RT_DYN_INST_WORDS + 4u] + ch.geometry_index) * RT_DYN_GEO_WORDS;
        let cv = rt_dyn[cgb];
        let cia = RT_DYN_IDX_BASE_W + rt_dyn[cgb + 1u] + 3u * ch.primitive_index;
        let cp0 = rt_dyn_vpos(cv + rt_dyn[cia]);
        let cp1 = rt_dyn_vpos(cv + rt_dyn[cia + 1u]);
        let cp2 = rt_dyn_vpos(cv + rt_dyn[cia + 2u]);
        let cn_o = cross(cp1 - cp0, cp2 - cp0);
        let cn_w = rt_proxy_normal(cn_o, ch.object_to_world, ch.world_to_object);
        let cnd = abs(dot(cn_w * inverseSqrt(max(dot(cn_w, cn_w), 1e-30)), d));
        // Open lacy twig gaps along tuft silhouettes while keeping cohesive foliage interior.
        thresh = mix(0.66, 0.34, smoothstep(0.08, 0.72, cnd));
    }
    return lace >= thresh;
}
// sf:end

// The nearest hit along d from o within [tmin, tmax].
// When `stop_on_bf` is true (used by DDGI `radiance_cache.wgsl`), solid backface hits
// return early with `RT_HF_BACKFACE` in a single BVH traversal without shading albedo.
// (`--glass-detail`) Set by the window-glass trace alone (rt_reflect.wgsl): a pane shows the real
// street at near full size, so its ray takes the leaves (not the crowns' closed stand-ins) and
// the walls' relief. Every other pass leaves it false.
var<private> rt_fine: bool = false;
// sf:GLASS_DETAIL+
const RT_GLASS_DETAIL: bool = true;
// sf:!GLASS_DETAIL+
const RT_GLASS_DETAIL: bool = false;
// sf:end

// Whether the candidate `c` is the closed stand-in of a crown that has traced leaves
// (rt_reflect.wgsl `rr_leaf_hit` finds those).
fn rt_stands_in(c: RayIntersection) -> bool {
    if ((c.instance_custom_data & RT_DYN_BIT) == 0u) { return false; }
    let ib = (c.instance_custom_data & 0x7fffffu) * RT_DYN_INST_WORDS;
    let gb = RT_DYN_GEO_BASE_W + (rt_dyn[ib + 4u] + c.geometry_index) * RT_DYN_GEO_WORDS;
    return (rt_dyn[ib + 7u] & RT_DYN_INST_HAS_CARDS) != 0u && rt_dyn[gb + 2u] == RT_DYN_PART_FOLIAGE;
}

// The nearest surface with such stand-ins passed over.
fn rt_solid_hit(o: vec3f, d: vec3f, tmin: f32, tmax: f32) -> RayIntersection {
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_SCENE, tmin, tmax, o, d));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (c.kind != RAY_QUERY_INTERSECTION_TRIANGLE) { continue; }
// sf:TRACE_CUTOUTS+
        if (!rt_covers(c)) { continue; }
// sf:end
        if (rt_stands_in(c)) { continue; }
        rayQueryConfirmIntersection(&rq);
    }
    return rayQueryGetCommittedIntersection(&rq);
}

// A glass retry only needs the hit distance below distance_only_before.
// Keep the full traversal, including foliage gaps and the water test, so
// the next ray starts at exactly the same point. Other rays pass zero.
fn rt_hit_ex(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32, stop_on_bf: bool, distance_only_before: f32) -> RtHit {
    var rq: ray_query;
// sf:PHOTOREAL-
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_SCENE, tmin, tmax, o, d));
    while (rayQueryProceed(&rq)) {
        // The only candidates are authored cutouts and dynamic foliage.
        let ch = rayQueryGetCandidateIntersection(&rq);
// sf:!PHOTOREAL&PANE_PAST_STAND_INS+
        if (rt_fine && ch.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_stands_in(ch)) { continue; }
// sf:PHOTOREAL-
        if (ch.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_accepts(ch, o, d)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
// sf:!PHOTOREAL&RAYS_LEAVE_STAND_INS+
    // (`--rays-leave-stand-ins`) The ray began inside a mesh simpler than the drawn one: on, behind it.
    if (tmin < 0.05) {
        let inside_hit = rayQueryGetCommittedIntersection(&rq);
        if (inside_hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE && !inside_hit.front_face && inside_hit.t < 0.3 && inside_hit.t + 0.002 < tmax
            && (inside_hit.instance_custom_data & RT_DYN_BIT) != 0u) {
            rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_SCENE, inside_hit.t + 0.002, tmax, o, d));
            while (rayQueryProceed(&rq)) {
                let cl = rayQueryGetCandidateIntersection(&rq);
                if (cl.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_accepts(cl, o, d)) { rayQueryConfirmIntersection(&rq); }
            }
        }
    }
// sf:PHOTOREAL-
    let h = rayQueryGetCommittedIntersection(&rq);
// sf:PHOTOREAL+
    // (`--photoreal`, card3 Pin 3) Step past outer canopy gaps on closed RT street-tree proxy
    // hulls (`RT_DYN_PART_FOLIAGE`) so glass reflections show ragged leafy bough silhouettes
    // with buildings and sky peeking through instead of a solid smooth olive potato blob.
    // Resolve the first forced-opaque hit before inspecting it. At most four
    // gaps can be skipped, so the fifth traversal always supplies the result.
// sf:PHOTOREAL&TRACE_CUTOUTS+
    var h: RayIntersection;
    if (RT_GLASS_DETAIL && rt_fine) { h = rt_solid_hit(o, d, tmin, tmax); } else { h = rt_covered_hit(o, d, tmin, tmax, RAY_FLAG_NONE); }
// sf:PHOTOREAL&!TRACE_CUTOUTS+
    var h: RayIntersection;
    if (RT_GLASS_DETAIL && rt_fine) {
        h = rt_solid_hit(o, d, tmin, tmax);
    } else {
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, tmin, tmax, o, d));
        while (rayQueryProceed(&rq)) {}
        h = rayQueryGetCommittedIntersection(&rq);
    }
// sf:PHOTOREAL+
    for (var step_f = 1u; step_f < 5u; step_f = step_f + 1u) {
        if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE || (h.instance_custom_data & RT_DYN_BIT) == 0u) {
            break;
        }
        let s_slot = h.instance_custom_data & 0x7fffffu;
        let s_gb = RT_DYN_GEO_BASE_W + (rt_dyn[s_slot * RT_DYN_INST_WORDS + 4u] + h.geometry_index) * RT_DYN_GEO_WORDS;
        if (rt_dyn[s_gb + 2u] != RT_DYN_PART_FOLIAGE) {
            break;
        }
        let s_p = o + d * h.t;
        let s_ia = RT_DYN_IDX_BASE_W + rt_dyn[s_gb + 1u] + 3u * h.primitive_index;
        let s_v = rt_dyn[s_gb];
        let s_i0 = s_v + rt_dyn[s_ia];
        let s_p0 = rt_dyn_vpos(s_i0);
        let s_p1 = rt_dyn_vpos(s_v + rt_dyn[s_ia + 1u]);
        let s_p2 = rt_dyn_vpos(s_v + rt_dyn[s_ia + 2u]);
        let s_ng = rt_proxy_normal(cross(s_p1 - s_p0, s_p2 - s_p0), h.object_to_world, h.world_to_object);
        let edge_f = rt_canopy_edge(s_ng, d);
        let c_m = rt_vnoise3(s_p * 1.85 + vec3<f32>(3.7, 1.3, 8.9));
        let c_l = rt_vnoise3(s_p * 5.8 + vec3<f32>(11.2, 5.1, 2.7));
        let c_f = rt_vnoise3(s_p * 15.5 + vec3<f32>(2.9, 17.4, 9.3));
        let leaf_den = 0.44 * c_m + 0.36 * c_l + 0.20 * c_f;
        if (leaf_den >= 0.44 + 0.34 * edge_f || h.t + 0.48 >= tmax) {
            break;
        }
// sf:PHOTOREAL&TRACE_CUTOUTS+
        if (RT_GLASS_DETAIL && rt_fine) { h = rt_solid_hit(o, d, h.t + 0.48, tmax); } else { h = rt_covered_hit(o, d, h.t + 0.48, tmax, RAY_FLAG_NONE); }
// sf:PHOTOREAL&!TRACE_CUTOUTS+
        if (RT_GLASS_DETAIL && rt_fine) {
            h = rt_solid_hit(o, d, h.t + 0.48, tmax);
        } else {
            rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, h.t + 0.48, tmax, o, d));
            while (rayQueryProceed(&rq)) {}
            h = rayQueryGetCommittedIntersection(&rq);
        }
// sf:PHOTOREAL+
    }
// sf:end
    var r: RtHit;
    r.t = tmax;
    r.n = vec3f(0., 1., 0.);
    let bvh_hit = h.kind == RAY_QUERY_INTERSECTION_TRIANGLE;
    let bvh_t = select(tmax, h.t, bvh_hit);
    // Shore-masked analytic SF Bay / Pacific water at `y = rt_water.sea.x`: wins over submerged
    // seabed terrain (`y < 0`) while piers, boats, seawalls and bridges above sea level occlude it.
    if (rt_water.sea.y > 0.5 && o.y > rt_water.sea.x + 0.01 && d.y < -1e-4) {
        let t_w = (rt_water.sea.x - o.y) / d.y;
        if (t_w > tmin && t_w < min(tmax, bvh_t)) {
            let wp = o + d * t_w;
            let sh = rt_water_shore(wp.xz);
            if (sh.x > -0.5) {
                r.hit = true;
                r.t = t_w;
                if (t_w < distance_only_before) { return r; }
                let shallow = 1.0 - smoothstep(0.0, 28.0, max(sh.x, 0.0));
                r.n = rt_water_normal(wp.xz, t_w);
                r.albedo = mix(vec3<f32>(0.012, 0.042, 0.068), vec3<f32>(0.032, 0.095, 0.098), shallow);
                r.flags = RT_HF_WATER;
                return r;
            }
        }
    }
    if (!bvh_hit) {
        return r;
    }
    r.hit = true;
    r.t = h.t;
    // lc:owner
    if (h.t < distance_only_before) { return r; }
    let hit_p = o + d * h.t;
    // Dynamic instanced street tree, prop, boat, yard fence, vehicle, or pedestrian (`RT_DYN_BIT` set).
    if ((h.instance_custom_data & RT_DYN_BIT) != 0u) {
        let slot = h.instance_custom_data & 0x7fffffu;
        let ib = slot * RT_DYN_INST_WORDS;
        let inst_col = vec3<f32>(bitcast<f32>(rt_dyn[ib]), bitcast<f32>(rt_dyn[ib + 1u]), bitcast<f32>(rt_dyn[ib + 2u]));
        let inst_flag = bitcast<f32>(rt_dyn[ib + 3u]);
        let geo_base = rt_dyn[ib + 4u];
        let dyn_kind = rt_dyn[ib + 5u];
        let extra_flags = rt_dyn[ib + 6u];
        let gb = RT_DYN_GEO_BASE_W + (geo_base + h.geometry_index) * RT_DYN_GEO_WORDS;
        let v_rel = rt_dyn[gb];
        let i_rel = rt_dyn[gb + 1u];
        let part_flags = rt_dyn[gb + 2u];
        let ia = RT_DYN_IDX_BASE_W + i_rel + 3u * h.primitive_index;
        let i0 = v_rel + rt_dyn[ia];
        let i1 = v_rel + rt_dyn[ia + 1u];
        let i2 = v_rel + rt_dyn[ia + 2u];
        let p0 = rt_dyn_vpos(i0);
        let p1 = rt_dyn_vpos(i1);
        let p2 = rt_dyn_vpos(i2);
        var n_geo = cross(p1 - p0, p2 - p0);
        n_geo = rt_dynamic_normal(n_geo, h.object_to_world, h.world_to_object, dyn_kind);
        n_geo = n_geo * inverseSqrt(max(dot(n_geo, n_geo), 1e-30));
        // Interpolate smooth vertex normals (packed snorm8x4 in word 3) so curved car panels,
        // people, and organic tree canopy lobes reflect smoothly without flat-facet artifacts.
        let bw0 = 1.0 - h.barycentrics.x - h.barycentrics.y;
        let vn0 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 3u]);
        let vn1 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 3u]);
        let vn2 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 3u]);
        let interpolated = vn0 * bw0 + vn1 * h.barycentrics.x + vn2 * h.barycentrics.y;
        let vn_obj = interpolated.xyz;
        var n = n_geo;
        if (dot(vn_obj, vn_obj) > 1e-4) {
            let ns = rt_dynamic_normal(vn_obj, h.object_to_world, h.world_to_object, dyn_kind);
            let ns_l2 = dot(ns, ns);
            if (ns_l2 > 1e-12) {
                n = ns * inverseSqrt(ns_l2);
            }
        }
        let colour = rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u];
        let vc = unpack4x8unorm(colour);
        let vtag = u32(round(vc.a * 255.0));
        let grove_blade = dyn_kind == RT_DYN_KIND_PROP && vtag == RT_DYN_VTAG_BLADE;
        let grove_wood = dyn_kind == RT_DYN_KIND_PROP && vtag == RT_DYN_VTAG_GROVE_WOOD;
        let blade = grove_blade || rt_is_fig_blade(dyn_kind, part_flags);
        if (stop_on_bf && !blade && part_flags != RT_DYN_PART_FOLIAGE && vtag != RT_DYN_VTAG_FOLIAGE && dot(n, d) > 0.05) {
            r.n = n;
            r.flags = RT_HF_BACKFACE;
            return r;
        }
        if (dot(n, d) > 0.0) {
            n = -n;
        }
        let base_rgb = rt_srgb(vc.rgb);
        r.n = n;
        if (dyn_kind == RT_DYN_KIND_FIG || grove_blade || grove_wood) {
            // The pose pass already baked the source pigment and finish.
            // Never shade an open geometric blade as a closed canopy proxy.
            // Both sides of a blade use the same opaque dielectric response.
            let c1 = rt_srgb(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 4u]).rgb);
            let c2 = rt_srgb(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 4u]).rgb);
            r.albedo = base_rgb * bw0 + c1 * h.barycentrics.x + c2 * h.barycentrics.y;
            r.flags = 0u;
// sf:SURFACE_LIGHTING+
            r = rt_finish(r, interpolated.w, 0.0);
// sf:end
        } else if (vtag == RT_DYN_VTAG_PERSON || dyn_kind == RT_DYN_KIND_PERSON) {
            let person1 = rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 4u];
            let person2 = rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 4u];
            let c1 = rt_srgb(unpack4x8unorm(person1).rgb);
            let c2 = rt_srgb(unpack4x8unorm(person2).rgb);
            let skin_cloth = base_rgb * bw0 + c1 * h.barycentrics.x + c2 * h.barycentrics.y;
            r.albedo = clamp(skin_cloth * inst_col, vec3<f32>(0.015), vec3<f32>(0.90));
            r.flags = RT_HF_PERSON;
        } else if (vtag == RT_DYN_VTAG_GLASS || part_flags == RT_DYN_PART_GLASS) {
            r.albedo = vec3<f32>(0.025, 0.038, 0.052);
            r.flags = RT_F_GLASS;
        } else if (vtag == RT_DYN_VTAG_FOLIAGE || part_flags == RT_DYN_PART_FOLIAGE) {
            // Interpolate baked canopy vertical gradient + soft isotropic 3D value-noise leaf dapple
            // (zero directional plane waves/striping) with subtle normal breakup.
            let c1 = rt_srgb(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 4u]).rgb);
            let c2 = rt_srgb(unpack4x8unorm(rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 4u]).rgb);
            let grad_rgb = base_rgb * bw0 + c1 * h.barycentrics.x + c2 * h.barycentrics.y;
            let n_coarse = rt_vnoise3(hit_p * 2.2);
            let n_fine = rt_vnoise3(hit_p * 6.5 + vec3<f32>(17.3, 31.7, 11.1));
            let n_j = rt_vnoise3(hit_p * 6.5 + vec3<f32>(43.1, 7.9, 29.3));
// sf:PHOTOREAL-
            let dapple = 0.62 * n_coarse + 0.38 * n_fine;
            let dapple_mul = mix(vec3<f32>(0.58, 0.62, 0.56), vec3<f32>(1.06, 1.06, 0.94), smoothstep(0.20, 0.80, dapple));
            let leaf_n = normalize(n + vec3<f32>((n_fine - 0.5) * 0.24, (n_coarse - 0.5) * 0.16, (n_j - 0.5) * 0.24));
            r.n = select(leaf_n, -leaf_n, dot(leaf_n, d) > 0.0);
            r.albedo = clamp(grad_rgb * inst_col * dapple_mul, vec3<f32>(0.012), vec3<f32>(0.42));
// sf:PHOTOREAL+
            // (`--photoreal`, card3 Pin 3) High-contrast multi-scale leaf-cluster & deep dark
            // inner-branch cavities so reflected street trees read as rich California leafy crowns.
            let n_cluster = rt_vnoise3(hit_p * 5.2);
            let n_leaf = rt_vnoise3(hit_p * 14.5 + vec3<f32>(5.1, 23.4, 37.9));
            let n_gap = rt_vnoise3(hit_p * 28.0 + vec3<f32>(19.7, 3.3, 41.2));
            let canopy_m = 0.32 * n_cluster + 0.42 * n_leaf + 0.26 * n_gap;
            let leaf_cov = smoothstep(0.28, 0.66, canopy_m);
            let dapple_mul = mix(vec3<f32>(0.020, 0.030, 0.015), vec3<f32>(0.36, 0.42, 0.22), leaf_cov);
            let leaf_n = normalize(n + vec3<f32>((n_leaf - 0.5) * 0.68 + (n_gap - 0.5) * 0.36, (n_cluster - 0.5) * 0.44, (n_j - 0.5) * 0.68 + (n_gap - 0.5) * 0.36));
            r.n = select(leaf_n, -leaf_n, dot(leaf_n, d) > 0.0);
            r.albedo = clamp(grad_rgb * inst_col * dapple_mul, vec3<f32>(0.008), vec3<f32>(0.22));
            if (TRUE_SOURCES) { r.albedo = grad_rgb * inst_col * dapple_mul; r.albedo *= min(1.0, 0.1 / max(dot(r.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5)); } // (`--true-sources`)
// sf:end
            r.flags = RT_HF_FOLIAGE;
        } else if (vtag == RT_DYN_VTAG_VEHICLE_PAINT) {
            r.albedo = clamp(base_rgb * inst_col, vec3<f32>(0.015), vec3<f32>(0.92));
            r.flags = RT_HF_CAR_PAINT;
        } else if (vtag == RT_DYN_VTAG_HEADLIGHT) {
            let veh_parked = (extra_flags & RT_VEH_PARKED) != 0u;
            let veh_head = (extra_flags & (RT_VEH_HEADLAMPS | RT_VEH_IN_BORE)) != 0u;
            r.albedo = vec3<f32>(0.82, 0.84, 0.86);
            // Parked cars never emit headlamps; moving cars with explicit headlamps/tunnel carry RT_HF_CAR_PAINT hint.
            r.flags = RT_F_GLASS | select(RT_HF_HEADLIGHT | select(0u, RT_HF_CAR_PAINT, veh_head), 0u, veh_parked);
        } else if (vtag == RT_DYN_VTAG_TAILLIGHT) {
            let veh_parked = (extra_flags & RT_VEH_PARKED) != 0u;
            let veh_braking = !veh_parked && (inst_flag > 0.5 || (extra_flags & RT_VEH_BRAKING) != 0u);
            r.albedo = vec3<f32>(0.42, 0.03, 0.02);
            // Parked cars never emit tail or brake lamps.
            r.flags = select(RT_HF_TAILLIGHT | select(0u, RT_HF_CAR_PAINT, veh_braking), 0u, veh_parked);
        } else if (vtag == RT_DYN_VTAG_LAMP_GLOW) {
            r.albedo = vec3<f32>(0.85, 0.78, 0.65);
            r.flags = RT_HF_LAMP_GLOW;
        } else if (RT_EMISSIVE_BOUNCE && vtag == RT_DYN_VTAG_EMISSIVE) {
            let tint = select(vec3<f32>(1.0), inst_col, dyn_kind == RT_DYN_KIND_PROP);
            let em_col = max(base_rgb * tint, vec3<f32>(0.0));
            r.albedo = clamp(em_col, vec3<f32>(0.015), vec3<f32>(0.95));
            r.emissive = em_col * 2.5;
            r.flags = 0u;
        } else {
            let tint = select(vec3<f32>(1.0), inst_col, dyn_kind == RT_DYN_KIND_PROP);
            r.albedo = clamp(base_rgb * tint, vec3<f32>(0.015), vec3<f32>(0.92));
            r.flags = 0u;
// sf:SURFACE_LIGHTING+
            if (vtag >= 8u && vtag < 248u) {
                var rm = rt_proxy_finish(vtag);
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING+
                if (dyn_kind == RT_DYN_KIND_PROP) {
                    let t1 = rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 4u] >> 24u;
                    let t2 = rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 4u] >> 24u;
                    if (min(t1, t2) >= 8u && max(t1, t2) < 248u) {
                        rm = rm * bw0 + rt_proxy_finish(t1) * h.barycentrics.x + rt_proxy_finish(t2) * h.barycentrics.y;
                    }
                }
// sf:SURFACE_LIGHTING+
                r = rt_finish(r, rm.x, rm.y);
            }
// sf:end
        }
        return r;
    }

    // Static / streamed city geometry (terrain, streets, kit, authored models, landmarks, far boxes).
    let g = rt_geos[h.instance_custom_data + h.geometry_index];
    let at = g.first_index + 3u * h.primitive_index;
    let i0 = g.base_vertex + rt_idx[at];
    let kind = g.kind & 255u;
    if (stop_on_bf) {
        let vn0_bf = unpack4x8snorm(rt_verts[i0 * 5u + 3u]);
        let is_lettered_bf = kind == 5u && vn0_bf.w < -0.003;
        var n_out = vn0_bf.xyz;
        if (is_lettered_bf || dot(n_out, n_out) < 0.25) {
            let bp0 = rt_vpos(i0);
            let bp1 = rt_vpos(g.base_vertex + rt_idx[at + 1u]);
            let bp2 = rt_vpos(g.base_vertex + rt_idx[at + 2u]);
            n_out = cross(bp1 - bp0, bp2 - bp0);
        }
        let n_l2 = dot(n_out, n_out);
        if (n_l2 > 1e-12 && dot(n_out * inverseSqrt(n_l2), d) > 0.05) {
            r.n = n_out * inverseSqrt(n_l2);
            r.flags = RT_HF_BACKFACE;
            return r;
        }
    }
    let p0 = rt_vpos(i0);
    let p1 = rt_vpos(g.base_vertex + rt_idx[at + 1u]);
    let p2 = rt_vpos(g.base_vertex + rt_idx[at + 2u]);
    var n = cross(p1 - p0, p2 - p0);
    n = n * inverseSqrt(max(dot(n, n), 1e-30));
    if (dot(n, d) > 0.0) {
        n = -n;
    }
    let colour = rt_verts[i0 * 5u + 4u];
    r.n = n;
    var mi = g.material;
    if (kind == 5u) {
        mi = mi + u32(round(unpack4x8unorm(colour).a * 255.0));
    }
    // Mask off bits 24..31 (e.g. landmarks.rs F_WET_GROUND / F_LANDMARK / F_LM_FLOOD in bits 28..30)
    // and bits 21..23 (`RT_HF_NEON_SIGN` / `RT_HF_PERSON` / `RT_HF_BACKFACE`) so static material
    // flags (including `BEDROOM_LIGHT_BIT = 1 << 23`) never collide with `RT_HF_*`.
    let m_hit = rt_fetch_mat(mi);
    // lc:finish
// sf:UV0_MAPS+
    // A UV0 hit takes its colour from the map below, after sign decoding.
    let is_uv0 = (m_hit.flags & RT_F_UV0_MAPS) != 0u;
    let sample_uv0 = is_uv0 && (m_hit.flags & RT_F_GLASS) == 0u && m_hit.layer >= 0 && u32(m_hit.layer) < arrayLength(&rt_layer_mean);
    if (!sample_uv0) {
        r.albedo = rt_albedo(kind, m_hit, colour, hit_p, n, h.t);
    }
// sf:UV0_MAPS-
    r.albedo = rt_albedo(kind, m_hit, colour, hit_p, n, h.t);
// sf:end
// sf:PALACE_LAGOON+
    // Palace granite, bark, leaves and windblown litter (landmarks.rs).
    r.palace_garden = (kind == 9u || kind == 10u) && m_hit.rough_flatten >= -67.0 && m_hit.rough_flatten <= -64.0;
// sf:end
    r.flags = m_hit.flags & 0x00ffffffu;
    r.flags = r.flags & (~(RT_HF_PERSON | RT_HF_NEON_SIGN | RT_HF_BACKFACE));
// sf:RT_REFINE+
    // (`lights_out`) a material's light is a lamp's, a sign's or a screen's: out for the
        // rays as for the drawn picture
        r.emissive = rt_own_light(m_hit) * (1.0 - look.sources.x);
// sf:end
    // Decode kit facade neon & backlit signs (`draw.wgsl` `fc_glow` / `sgn_sign`) from packed
    // vertex normal word 3 so glowing neon blade/fascia signs reflect vividly on wet streets and glass.
    if (kind == 5u && (r.flags & RT_F_GLASS) == 0u) {
        let vn0 = unpack4x8snorm(rt_verts[i0 * 5u + 3u]);
        if (vn0.w > 0.49) {
            let k_code = round(vn0.w * 127.0);
            let is_neon = k_code >= 95.5;
            let paint = pow(unpack4x8unorm(colour).rgb, vec3<f32>(2.2));
            let pm = max(max(paint.r, paint.g), max(paint.b, 1e-4));
            let neon_c = pow(paint / pm, vec3<f32>(1.28)) * max(pm, 0.65);
            r.emissive = rt_sign_light(select(paint * 0.95, neon_c * 2.25, is_neon), select(210.0, 250.0, is_neon));
            r.flags = r.flags | RT_HF_NEON_SIGN;
        } else if (vn0.w < -0.003) {
            var sc = u32((i32(round(vn0.y * 127.0)) + 127) * 127 + (-i32(round(vn0.w * 127.0)) - 1));
            let s_field = sc % 37u;
            sc = sc / 37u;
            let s_ink = sc % 6u;
            sc = sc / 6u;
            sc = sc / 3u; // skip query
            let s_mode = sc % 4u;
            let s_cell = u32(round(unpack4x8unorm(colour).b * 255.0));
            let ink_c = rt_sgn_ink(s_ink);
            // Lettered-sign vertex colour carries UV/cell bytes, not RGB albedo; restore dark board albedo.
            r.albedo = select(vec3<f32>(0.08, 0.085, 0.095), vec3<f32>(0.028, 0.032, 0.042), s_mode == 3u || s_field >= 36u);
            if (s_mode == 3u) {
                r.emissive = rt_sign_light(rt_sgn_neon_col(s_ink, s_cell, s_field) * 2.20, 36.0);
                r.flags = r.flags | RT_HF_NEON_SIGN;
            } else if (s_mode == 1u) {
                r.emissive = rt_sign_light(ink_c * 1.15, 70.0);
                r.flags = r.flags | RT_HF_NEON_SIGN;
            } else if (s_mode == 2u) {
                r.emissive = rt_sign_light(mix(vec3<f32>(0.78, 0.74, 0.66), ink_c, 0.45) * 0.95, 200.0);
                r.flags = r.flags | RT_HF_NEON_SIGN;
            }
        }
    }
// sf:UV0_MAPS+
    // (`--supermarket`, `--park-aaa-assets`) a UV0-mapped surface: its map's texel at the hit, not the layer's mean
    let mu = m_hit;
    var mapped_uv = vec2f(0.);
    var mapped_mip = 1.5;
// sf:PHYSICAL_MATERIALS&UV0_MAPS+
    // Use progressively coarser resident levels, down to the compact tail on long rays.
    mapped_mip = max(mapped_mip, log2(max(h.t * 0.055, 1.)));
// sf:UV0_MAPS+
    if (sample_uv0) {
        let c1 = rt_verts[(g.base_vertex + rt_idx[at + 1u]) * 5u + 4u];
        let c2 = rt_verts[(g.base_vertex + rt_idx[at + 2u]) * 5u + 4u];
        let bary = h.barycentrics;
        mapped_uv = unpack2x16float(colour) * (1.0 - bary.x - bary.y) + unpack2x16float(c1) * bary.x + unpack2x16float(c2) * bary.y;
        r.albedo = rt_uv0_albedo(mu, mapped_uv, mapped_mip);
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING&UV0_MAPS+
        // A ray has no screen derivatives. Edges and their UV deltas give the
        // same tangent frame, including mirrored islands and degenerate UVs.
        if (mu.params.z > 0. && u32(mu.layer) < textureNumLayers(rt_normal_tex)) {
            let bump = textureSampleLevel(rt_normal_tex, rt_albedo_samp, mapped_uv, mu.layer, mapped_mip);
            if (bump.a > 0.5) {
                let uv0 = unpack2x16float(colour);
                let ns = uv_relief(n, p1 - p0, p2 - p0, unpack2x16float(c1) - uv0,
                    unpack2x16float(c2) - uv0, bump.xyz * 2. - 1., mu.params.z);
                if (dot(ns, d) < 0.) { r.n = ns; }
            }
        }
// sf:UV0_MAPS+
    }
// sf:end
    if (RT_EMISSIVE_BOUNCE && (r.flags & RT_HF_NEON_SIGN) == 0u) {
// sf:UV0_MAPS+
        let is_tex_em = is_uv0 || (m_hit.flags & RT_F_TEXTURED) != 0u;
// sf:UV0_MAPS-
        let is_tex_em = (m_hit.flags & RT_F_TEXTURED) != 0u;
// sf:end
        r.emissive = rt_extract_material_emissive(m_hit, r.albedo, n.y, is_tex_em) * (1.0 - look.sources.x);
    }
    // Modelled panes keep their painted tint and glass response. Neither
    // they nor their masonry and trim receive a synthetic office grid at night.
    let is_lm_hit = kind == 9u || kind == 10u;
    let lmk = select(0u, rt_lm_kind(m_hit.flags), is_lm_hit);
    let modeled_pane = is_lm_hit && m_hit.layer == RT_LM_PANE_LAYER;
    if (modeled_pane) {
        r.flags = r.flags | RT_F_GLASS;
    }
    let is_tower_lm = is_lm_hit && !modeled_pane && m_hit.layer != RT_LM_SOLID_LAYER
// sf:SURFACE_LIGHTING+
        && lmk != RT_LM_GILDED
// sf:end
        && (lmk == RT_LM_FIN_CURTAIN || lmk == RT_LM_GILDED || lmk == RT_LM_AUTHORED
            || (lmk == RT_LM_PRECAST && m_hit.rough_flatten >= 0.0));
    // Procedural curtain-wall / punched-window shading on far boxes (kind 0) and skyline towers only
    // (never stamp office glass windows onto Golden Gate Park bridges, boulders, Windmill, or Conservatory).
// sf:UV0_MAPS+
    if (!is_uv0 && (kind == 0u || is_tower_lm) && (r.flags & RT_F_GLASS) == 0u && abs(n.y) < 0.35) {
// sf:UV0_MAPS-
    if ((kind == 0u || is_tower_lm) && (r.flags & RT_F_GLASS) == 0u && abs(n.y) < 0.35) {
// sf:end
        let tf = rt_tower_facade(r.albedo, hit_p, n, h.t, is_tower_lm);
        r.albedo = tf.rgb;
        if (tf.a > 0.35) {
            r.flags = r.flags | RT_F_GLASS;
        }
    }
// sf:SURFACE_LIGHTING+
    // Same palette lookup as the raster shader, after UV0 and facade decoding.
    if ((r.flags & (RT_F_GLASS | RT_HF_NEON_SIGN)) == 0u) {
        var finish = m_hit.params.xy;
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING+
        var has_uv = false;
        var uv = vec2f(0.);
        var lod = clamp(log2(max(h.t * 0.055, 1.)), 0., 4.);
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING&UV0_MAPS+
        has_uv = is_uv0;
        uv = mapped_uv;
        if (has_uv) { lod = mapped_mip; }
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING+
        if (has_uv || (m_hit.flags & RT_F_TEXTURED) != 0u) {
            var orm = vec4f(0.);
            if (m_hit.layer >= 0 && u32(m_hit.layer) < textureNumLayers(rt_orm_tex)) {
                if (!has_uv) { uv = rt_planar_uv(m_hit, hit_p, n); }
                orm = textureSampleLevel(rt_orm_tex, rt_albedo_samp, uv, m_hit.layer, lod);
                if (RT_GLASS_DETAIL && rt_fine && !has_uv && m_hit.params.z > 0. && u32(m_hit.layer) < textureNumLayers(rt_normal_tex)) {
                    // a wall's own relief, on `rt_planar_uv`'s axes
                    let bump = textureSampleLevel(rt_normal_tex, rt_albedo_samp, uv, m_hit.layer, lod);
                    if (bump.a > 0.5) {
                        let an = abs(n);
                        let on_x = an.x >= an.y && an.x >= an.z;
                        let on_y = !on_x && an.y >= an.x && an.y >= an.z;
                        let pu = select(vec3f(1., 0., 0.), vec3f(0., 0., 1.), on_x);
                        let pv = select(vec3f(0., 1., 0.), vec3f(0., 0., 1.), on_y);
                        let ns = uv_relief(n, pu, pv, vec2f(1., 0.), vec2f(0., 1.), bump.xyz * 2. - 1., m_hit.params.z);
                        if (dot(ns, d) < 0.) { r.n = ns; }
                    }
                }
            }
            finish = finish_streamed(orm, finish, m_hit.rough_flatten, has_uv);
        }
        let finish_kind = finish_code(m_hit.thin_absorption);
        if (finish_kind != 0.) {
            var shelter = 0.;
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING&INTERIOR_VOLUMES_ALL+
            shelter = rt_iv_eval(hit_p).seal_sky;
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING&INTERIOR_PBR+
            shelter = max(shelter, rt_in_interior_enclosure(hit_p));
// sf:PHYSICAL_MATERIALS&SURFACE_LIGHTING+
            var coast = -400.;
            if (finish_needs_shore(finish_kind, hit_p.y, shelter)) {
                coast = rt_water_shore(hit_p.xz).x;
            }
            let exposure = finish_exposure(hit_p, n.y, coast, shelter);
            let rain = select(0., look.lx[27].x, shelter < 0.5);
            let layer = finish_layer(r.albedo, finish, finish_kind, hit_p, n.y, exposure, rain);
            finish = layer.rm;
            r.albedo = layer.color;
        }
// sf:SURFACE_LIGHTING+
        if (lmk == RT_LM_GILDED) {
            // As in lm_surface, the authored vertex color distinguishes
            // thin metal leaf from the cooler weathered backing.
// sf:SURFACE_LIGHTING&CLADDING_FINISH+
            if (r.albedo.r - r.albedo.b <= RT_GILT.x * max(r.albedo.r, 1e-3)) {
                let rain = look.lx[27].x;
                finish = cladding_response(finish, cladding_weather(hit_p), n.y, rain);
            }
// sf:SURFACE_LIGHTING+
            finish = rt_gilt_finish(r.albedo, finish);
        }
        r = rt_finish(r, finish.x, finish.y);
    }
// sf:end
// sf:INTERIOR_DAYLIGHT&LIGHT_FIELD+
    // Same material tag and enabled share as thin_cloth::hook / tl_ratio.
    if (m_hit.thin_absorption < -512. && m_hit.thin_absorption >= -514.) {
        r.cloth_ratio = (-512. - m_hit.thin_absorption) * f32((u32(rt_water.lamps.z + .5) >> 4u) & 4095u) * .01;
    }
// sf:end
    // REGION_TRACE_FINISH
    if (kind == 6u || kind == 7u || kind == 1u) {
        r.flags = r.flags | RT_HF_STREET;
    } else if ((kind == 0u || kind == 4u || kind == 5u || is_tower_lm) && abs(n.y) < 0.45) {
        r.flags = r.flags | RT_HF_FACADE;
    }
    return r;
}

// `rt_hit_ex(o, d, tmin, tmax, ..).hit`, for callers that read nothing
// else. Any accepted face or the sea will do, so the traversal ends at the first.
fn rt_blocked(o: vec3f, d: vec3f, tmin: f32, tmax: f32) -> bool {
// sf:PHOTOREAL-
    if (rt_water.sea.y > 0.5 && o.y > rt_water.sea.x + 0.01 && d.y < -1e-4) {
        let t_w = (rt_water.sea.x - o.y) / d.y;
        if (t_w > tmin && t_w < tmax && rt_water_shore((o + d * t_w).xz).x > -0.5) {
            return true;
        }
    }
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT, RT_MASK_SCENE, tmin, tmax, o, d));
    while (rayQueryProceed(&rq)) {
        let ch = rayQueryGetCandidateIntersection(&rq);
        if (ch.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_accepts(ch, o, d)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    return rayQueryGetCommittedIntersection(&rq).kind == RAY_QUERY_INTERSECTION_TRIANGLE;
// sf:PHOTOREAL+
    // Canopy gap stepping starts from the nearest hit, so it keeps that query.
    return rt_hit_ex(o, d, tmin, tmax, false, tmax + 1.).hit;
// sf:end
}

// Incident lighting is supported only on the contiguous part of this ray
// inside the regional acceleration structure. Return the same miss state
// as a completed trace, including the distance and the up-facing normal.
fn rt_secondary_hit_ex(o: vec3f, d: vec3f, tmin: f32, reach: f32, stop_on_bf: bool, distance_only_before: f32) -> RtHit {
    let limit = rt_secondary_reach(o, d, reach);
    if (limit <= tmin) {
        var miss: RtHit;
        miss.t = limit;
        miss.n = vec3f(0., 1., 0.);
        return miss;
    }
    return rt_hit_ex(o, d, tmin, limit, stop_on_bf, distance_only_before);
}

// Standard nearest-hit trace (constant-folds `stop_on_bf = false` out cleanly).
fn rt_hit(o: vec3<f32>, d: vec3<f32>, tmin: f32, tmax: f32) -> RtHit {
    return rt_hit_ex(o, d, tmin, tmax, false, 0.0);
}

// Fast early-exit hardware shadow ray for local lights on night RT hits (blocks light
// leakage through solid building walls and parked vehicles).
fn rt_local_vis(o: vec3<f32>, l: vec3<f32>, max_t: f32) -> f32 {
// sf:SOURCE_LIGHTING+
    // The receiver was offset at the hit. Keep short occluders near
    // either end of the segment, including those next to a luminaire.
    let near_t = 0.005;
// sf:SOURCE_LIGHTING-
    let near_t = 0.08;
// sf:end
// sf:SOURCE_LIGHTING+
    if (max_t <= near_t) {
// sf:SOURCE_LIGHTING-
    if (max_t <= 0.15) {
// sf:end
        return 1.0;
    }
// sf:TRACE_CUTOUTS+
    let h = rt_covered_hit(o, l, near_t, max_t, RAY_FLAG_TERMINATE_ON_FIRST_HIT);
// sf:TRACE_CUTOUTS-
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE, RT_MASK_SCENE, near_t, max_t, o, l));
    while (rayQueryProceed(&rq)) {}
    let h = rayQueryGetCommittedIntersection(&rq);
// sf:end
    return select(1.0, 0.0, h.kind == RAY_QUERY_INTERSECTION_TRIANGLE);
}

// UN ECE R112 / FMVSS 108 low-beam headlight angular shaping matching `sky_light.wgsl:486-505`:
// keeps the 20,000 cd peak strictly below the 0.6 deg horizontal cut-off (0.031 -> 0.0031 stray
// above horizontal so trees, walls, and upper car panels stay dark night), with (2.5 / dep)^2
// foreground carpet roll-off and (dist / 6.5)^2 near-field clamp.
fn rt_headlight_shape(l: vec3<f32>, dir: vec3<f32>, cos_outer: f32, cos_inner: f32, dist: f32) -> f32 {
    if (TRUE_SOURCES) {
        return sf_head_lamp_shape(l, dir); // (head_lamp.rs) the rule's beam
    }
    let dep = asin(clamp(l.y, -1.0, 1.0)) * 57.29578;
    var vert = 1.0;
    if (dep < 0.6) {
        vert = mix(0.031, 0.0031, smoothstep(4.0, 10.0, -dep));
    } else if (dep < 1.3) {
        vert = mix(0.031, 1.0, (dep - 0.6) / 0.7);
    } else if (dep > 2.5) {
        let r_d = 2.5 / dep;
        vert = r_d * r_d;
    }
    let hl = normalize(vec2<f32>(-l.x, -l.z) + vec2<f32>(1e-6, 0.0));
    let ha = normalize(vec2<f32>(dir.x, dir.z) + vec2<f32>(1e-6, 0.0));
    let side = smoothstep(cos_outer, cos_inner, dot(hl, ha));
    let near = clamp(max(dist, 0.4) / 6.5, 0.0, 1.0);
    var shape = vert * side * near * near;
    // (`--car-lights`) a ray that lands within 1.6 m of a lens has met the lamp's own car: no
    // light there, or the mirrors glow orange with a car lit by its own headlamp
    // car-beam-site: shape = shape * smoothstep(0.8, 1.6, dist);
    return shape;
}

// sf:DYNAMIC_LIGHTING|SOURCE_LIGHTING+
// A lifted spot uses a virtual origin for its cone and inverse square
// falloff. Its shadow ray ends at the lens, as in ls_head_of. Tracing
// through that lens toward the virtual origin hits the vault behind it.
fn rt_lamp_head(li: RtLocalLight) -> vec3f {
    return select(li.pos, li.pos - vec3f(0., li.size, 0.), li.kind == 3u && li.size > 0.);
}

fn rt_lamp_segment(origin: vec3f, head: vec3f) -> vec4f {
    let delta = head - origin;
    let dist = sqrt(max(dot(delta, delta), 1e-8));
    return vec4f(delta / dist, dist - min(0.02, 0.05 * dist));
}
// sf:BULB_LIGHT+
// (`--bulb-light`) the same, up to a bulb's own glass `glass` metres round it
fn rt_bulb_segment(origin: vec3f, head: vec3f, glass: f32) -> vec4f {
    let delta = head - origin;
    let dist = sqrt(max(dot(delta, delta), 1e-8));
    return vec4f(delta / dist, dist - max(min(0.02, 0.05 * dist), glass));
}
// sf:end
// sf:SOURCE_LIGHTING+
// Zero in the deterministic reflection path. Probe updates provide an
// independent frame/ray sequence without changing their emission calibration.
var<private> rt_lamp_sequence: u32;

struct RtLamp {
    pos: vec3f,
    power: f32,
    rgb: vec3f,
    tint: u32,
// sf:SOURCE_LIGHTING&BULB_LIGHT+
    glass: f32,
// sf:SOURCE_LIGHTING+
}
struct RtLampSet {
    key: RtLamp,
    fill: RtLamp,
    sample: RtLamp,
    residual_rgb: vec3f,
    distinct: bool,
    weight: f32,
    rank: f32,
}

// Frame lights arrive by atomic append. Break equal-power ties in world
// space so changing the order cannot pick the source behind the wall.
fn rt_lamp_precedes(a: RtLamp, b: RtLamp) -> bool {
    if (a.power != b.power) { return a.power > b.power; }
    if (a.pos.x != b.pos.x) { return a.pos.x < b.pos.x; }
    if (a.pos.y != b.pos.y) { return a.pos.y < b.pos.y; }
    if (a.pos.z != b.pos.z) { return a.pos.z < b.pos.z; }
    if (a.rgb.x != b.rgb.x) { return a.rgb.x < b.rgb.x; }
    return a.rgb.y < b.rgb.y;
}

// Share the two frame visibility rays and the interior ray. Up to three
// contributors are exact, including mixed visibility and different colors.
// For more lights, importance-sample only the remainder. Use emitter
// coordinates, never the receiver's grid cell or the shortened ray endpoint.
// sf:SOURCE_LIGHTING&!BULB_LIGHT+
fn rt_offer_lamp(lamps: ptr<function, RtLampSet>, pos: vec3f, rgb: vec3f, color: vec3f, seed: u32) {
    var a = RtLamp(pos, lk_luma(rgb), rgb, pack4x8unorm(vec4f(color / max(max(color.r, color.g), max(color.b, 1e-6)), 1.)));
// sf:SOURCE_LIGHTING&BULB_LIGHT+
fn rt_offer_lamp(lamps: ptr<function, RtLampSet>, pos: vec3f, rgb: vec3f, color: vec3f, seed: u32, glass: f32) {
    var a = RtLamp(pos, lk_luma(rgb), rgb, pack4x8unorm(vec4f(color / max(max(color.r, color.g), max(color.b, 1e-6)), 1.)), glass);
// sf:SOURCE_LIGHTING+
    if (a.power <= 0.) { return; }
    if (rt_lamp_precedes(a, (*lamps).key)) {
        let b = (*lamps).key;
        (*lamps).key = a;
        a = b;
    }
    if (a.power <= 0.) { return; }
    if (rt_lamp_precedes(a, (*lamps).fill)) {
        let b = (*lamps).fill;
        (*lamps).fill = a;
        a = b;
    }
    if (a.power <= 0.) { return; }
    // Co-located sources have identical visibility and BRDF. Sum their
    // spectra exactly whenever all residual power uses a single segment.
    (*lamps).residual_rgb += a.rgb;
    if ((*lamps).weight > 0. && any(a.pos != (*lamps).sample.pos)) { (*lamps).distinct = true; }
    (*lamps).weight += a.power;
    let id = bitcast<vec3u>(a.pos);
    let hash = rt_pcg(id.x ^ rt_pcg(id.y ^ rt_pcg(id.z ^ seed ^ a.tint)));
    let u = (f32(hash >> 9u) + 0.5) / 8388608.;
    let rank = -log(u) / a.power;
    if ((*lamps).sample.power <= 0. || rank < (*lamps).rank ||
        (rank == (*lamps).rank && rt_lamp_precedes(a, (*lamps).sample))) {
        (*lamps).rank = rank;
        (*lamps).sample = a;
    }
}

fn rt_lamp_visible(a: RtLamp, p: vec3f, h: RtHit, v: vec3f, spec: ptr<function,vec3f>) -> vec3f {
    if (a.power <= 0.) { return vec3f(0.); }
// sf:SOURCE_LIGHTING&!BULB_LIGHT+
    let ray = rt_lamp_segment(p, a.pos);
// sf:SOURCE_LIGHTING&BULB_LIGHT+
    let ray = rt_bulb_segment(p, a.pos, a.glass);
// sf:SOURCE_LIGHTING+
    let dir = ray.xyz;
    let rgb = a.rgb * rt_local_vis(p, dir, ray.w);
// sf:SOURCE_LIGHTING&SURFACE_LIGHTING+
    if (h.metal > 0.) { *spec += rgb * rt_metal_brdf(h, v, dir); }
// sf:SOURCE_LIGHTING+
    return rgb;
}
// sf:SOURCE_LIGHTING&INTERIOR_PBR|PT_RESTIR_DI&INTERIOR_PBR+
// A frame record carries the actual shape and current power. Use the
// dedicated upload only for lamps absent from this view. Match one-to-one
// so even co-located practicals remain distinct, through the entire portal.
fn rt_mark_practical(li: RtLocalLight, count: u32, seen: ptr<function,vec2u>) {
    for (var j = 0u; j < count; j++) {
        let bit = 1u << (j & 31u);
        let word = j >> 5u;
        if (((*seen)[word] & bit) != 0u) { continue; }
        let a = rt_int.lights[j];
// sf:SOURCE_LIGHTING&INTERIOR_PBR&RT_INTERIOR_EMITTERS+
        // Match the physical shape and direction verbatim. The frame can change
        // power or shadow ownership, without becoming another luminaire.
        if (all(a.size_cone_kind.xyz == vec3f(li.size, li.cos_outer, li.cos_inner))
            && all(a.dir_pad.xyz == li.dir)
            && all(a.pos_range == vec4f(li.pos, li.range))
            && all(a.color_intensity.rgb == li.color)) {
// sf:SOURCE_LIGHTING&INTERIOR_PBR&!RT_INTERIOR_EMITTERS|PT_RESTIR_DI&INTERIOR_PBR+
        if (all(a.pos_range == vec4f(li.pos, li.range)) && all(a.color_intensity.rgb == li.color)) {
// sf:SOURCE_LIGHTING&INTERIOR_PBR|PT_RESTIR_DI&INTERIOR_PBR+
            (*seen)[word] |= bit;
            return;
        }
    }
}
// sf:end
// Shared by reflections, diffuse hits and probes. A frame light represents
// a physical source. Signal streaks and pavement bounce are not emitters.
fn rt_eval_local_lights(p: vec3f, n: vec3f, hit: RtHit, v: vec3f, spec: ptr<function,vec3f>) -> vec4f {
    let max_l = min(u32(rt_water.lights.z + 0.5), 1024u);
    // (`lights_out`, true_sources.rs) no listed lamp
    let frame_count = select(min(rt_local_count[0], max_l), 0u, look.sources.x > 0.5);
// sf:SOURCE_LIGHTING&INTERIOR_PBR+
    let interior_weight = rt_in_interior_lights(p);
    let extra = select(0u, min(u32(rt_int.params.light_scale.w + 0.5), 64u), interior_weight > 0.);
    let n_lights = frame_count + extra;
    var seen = vec2u(0u);
// sf:!SOURCE_LIGHTING|!INTERIOR_PBR+
    let n_lights = frame_count;
// sf:end
    if (n_lights == 0u) {
        return vec4<f32>(0.0);
    }
    var sum = vec3<f32>(0.0);
    var hits = 0u;
// sf:SOURCE_LIGHTING+
    var lamps: RtLampSet;
    // Vary the residual sample with a stochastic transport ray. For a
    // deterministic reflection keep it fixed as the camera moves.
    let light_seed = select(0x8e1fa231u ^ rt_lamp_sequence, rt_pcg(bitcast<u32>(v.x) ^ bitcast<u32>(v.y)), RT_PASS_GI);
// sf:SOURCE_LIGHTING-
    var dom1_rgb = vec3<f32>(0.0);
    var dom1_score = 0.0;
    var dom1_dir = vec3<f32>(0.0, 1.0, 0.0);
    var dom1_t = 0.0;
    var dom2_rgb = vec3<f32>(0.0);
    var dom2_score = 0.0;
    var dom2_dir = vec3<f32>(0.0, 1.0, 0.0);
    var dom2_t = 0.0;
// sf:DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    let test_local = true;
// sf:!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    let test_local = !RT_PASS_GI;
// sf:SOURCE_LIGHTING-
    var select_lamps = test_local;
// sf:!SOURCE_LIGHTING&SURFACE_LIGHTING+
    select_lamps = test_local || hit.metal > 0.;
// sf:end
    // The grid culls the frame list only. A frame light outside its bins is
    // out of range here, and so is the interior fixture it would have matched
    // (equal position and range), so skipping that match changes nothing.
    var cursor = rt_candidates(p, frame_count);
    for (var i = rt_next_local(&cursor, 0u, frame_count); i < n_lights; i = rt_next_local(&cursor, i + 1u, frame_count)) {
// sf:SOURCE_LIGHTING&INTERIOR_PBR+
        var li: RtLocalLight;
        if (i < frame_count) {
            li = rt_fetch_local_light(i);
            if (extra > 0u && (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.) {
                rt_mark_practical(li, extra, &seen);
            }
        } else {
            let j = i - frame_count;
            if ((seen[j >> 5u] & (1u << (j & 31u))) != 0u) { continue; }
            let a = rt_int.lights[j];
// sf:SOURCE_LIGHTING&INTERIOR_PBR&RT_INTERIOR_EMITTERS+
            let direction = a.dir_pad.xyz;
            let shape = a.size_cone_kind;
            let direction_length_squared = dot(direction, direction);
            if (!(direction_length_squared >= 0.98 && direction_length_squared <= 1.02
                && shape.x >= 0. && shape.x <= 3.4028234e38
                && shape.y >= -1.10 && shape.y < 0. && shape.z > shape.y && shape.z <= 1.
                && (shape.w == 4. || shape.w == 11.))) { continue; }
            let cd = a.color_intensity.w * rt_interior_k() * interior_weight;
            li = RtLocalLight(a.pos_range.xyz, cd, a.color_intensity.rgb, a.pos_range.w,
                direction, shape.y, shape.z, u32(shape.w), shape.x, 0.);
// sf:SOURCE_LIGHTING&INTERIOR_PBR&!RT_INTERIOR_EMITTERS+
            let overhead = a.pos_range.y > rt_int.params.y_active.x + 2.45;
            let cd = a.color_intensity.w * rt_interior_k() * interior_weight;
            li = RtLocalLight(a.pos_range.xyz, cd, a.color_intensity.rgb, a.pos_range.w,
                vec3f(0.,-1.,0.), select(-2., -0.30, overhead), select(-1., 0.45, overhead), 4u, 0., 0.);
// sf:SOURCE_LIGHTING&INTERIOR_PBR+
        }
// sf:!SOURCE_LIGHTING|!INTERIOR_PBR+
        let li = rt_fetch_local_light(i);
// sf:SOURCE_LIGHTING+
        if (li.kind == 5u || li.kind == 6u || li.kind == 10u) { continue; }
// sf:SOURCE_LIGHTING-
        if (li.kind == 6u || (li.kind == 4u && li.cos_outer < 0.0)) { continue; }
// sf:end
// sf:PATH_TRACE&PHOTOREAL_CITY+
        let is_neon = li.kind == RT_NEON_LIGHT_KIND;
        let is_shop = li.kind == 4u && li.cos_outer >= 0.0;
        var rng = li.range;
        if (look.sun.y < 0.02 && (li.kind == 0u || li.kind == 3u || is_shop)) {
            rng *= select(1.42, 1.38, is_shop);
        }
// sf:!PATH_TRACE|!PHOTOREAL_CITY+
        let rng = li.range;
// sf:end
        // Apply the same storey floor after marking any matching upload.
        // A clipped frame light cannot return as a second interior source.
        if (li.pad < -500.0 && p.y < li.pad + 1000.0) { continue; }
        let dv = li.pos - p;
        let d2 = dot(dv, dv);
// sf:SOURCE_LIGHTING+
        if (d2 >= rng * rng || rng <= 0.0 || li.intensity <= 0.0) {
// sf:SOURCE_LIGHTING-
        if (d2 >= rng * rng || rng <= 0.1 || li.intensity <= 0.0) {
// sf:end
            continue;
        }
// sf:SOURCE_LIGHTING+
        // The same 20 cm finite source as the primary receiver. Keep
        // the real distance for direction, visibility and range taper.
        let d2c = max(d2, 0.04);
        let dist = sqrt(max(d2, 1e-8));
// sf:SOURCE_LIGHTING-
        let d2c = max(d2, 0.08);
        let dist = sqrt(d2c);
// sf:end
        let l = dv / dist;
// sf:!PATH_TRACE|!PHOTOREAL_CITY+
        let is_neon = li.kind == RT_NEON_LIGHT_KIND;
        let is_shop = li.kind == 4u && li.cos_outer >= 0.0;
// sf:end
        let nl_raw = dot(n, l);
        var nl = max(nl_raw, 0.0);
        var d2_eff = d2c;
        if (is_neon) {
            let area = max(li.size, 0.12);
            let sin_a = clamp(0.5 * sqrt(area) / max(dist, 0.25), 0.0, 0.85);
            nl = clamp((nl_raw + 0.35 * sin_a) / (1.0 + 0.35 * sin_a), 0.0, 1.0);
            d2_eff = d2c + 0.35 * area;
// sf:SOURCE_LIGHTING-
        } else if (is_shop) {
// sf:!PHOTOREAL&!SOURCE_LIGHTING+
            d2_eff = d2c + 1.15 * max(li.size, 0.5) + 1.5;
// sf:PHOTOREAL&!SOURCE_LIGHTING+
            let s_area = max(li.size, 0.5);
            let sin_s = clamp(0.40 * sqrt(s_area) / max(dist, 0.35), 0.0, 0.70);
            nl = clamp((nl_raw + 0.22 * sin_s) / (1.0 + 0.22 * sin_s), 0.0, 1.0);
            d2_eff = d2c + 2.40 * s_area + 4.80;
// sf:end
        }
// sf:RT_INTERIOR_EMITTERS+
        if ((li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0) {
            d2_eff = lk_interior_diffuser_d2(d2, li.size);
        }
// sf:end
        if (nl <= 0.0) {
            continue;
        }
        let ca = dot(-l, li.dir);
        var shape = rt_local_lobe(li.kind, li.cos_outer, li.cos_inner, ca);
        if (li.kind == 0u) {
            shape = (1.0 + 1.5 * max(1.0 - ca * ca, 0.0)) * shape;
        } else if (li.kind == 1u) {
            shape = rt_headlight_shape(l, li.dir, li.cos_outer, li.cos_inner, dist);
        } else if (is_shop) {
// sf:SOURCE_LIGHTING+
            let bay = sky_bay_response(dv, li.dir, n, li.size, ca, nl, max(d2, 0.04), transport_enabled(2048u));
            shape = bay.x;
            d2_eff = bay.y;
            nl = bay.z;
// sf:!PHOTOREAL&!SOURCE_LIGHTING+
            let transom = 1.0 - 0.88 * smoothstep(0.08, 0.55, max(-l.y, 0.0));
            shape = smoothstep(0.18, 0.96, ca) * transom * 0.55;
// sf:PHOTOREAL&!SOURCE_LIGHTING+
            let transom = 1.0 - 0.72 * smoothstep(0.14, 0.65, max(-l.y, 0.0));
            shape = smoothstep(-0.12, 0.72, ca) * transom * 0.62;
// sf:end
        } else if (li.kind == 5u) {
            // Pavement bounce: attenuated slightly so `mb` multi-bounce does not double-count it.
            shape = shape * 0.55;
        }
// sf:RT_INTERIOR_EMITTERS+
        // Keep the station's separate baffle treatment out of the retail lobe.
        if ((SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && (li.kind == 4u || li.kind == 11u)
            && li.dir.y < -0.5 && li.cos_outer < 0. && li.cos_outer >= -0.7
            && !(SF_STATION_PATINA && li.pos.y < 1.5)) {
            shape = lk_interior_floor_shape(shape, ca, n.y);
        }
// sf:SOURCE_LIGHTING+
        if (shape <= 0.) { continue; }
// sf:SOURCE_LIGHTING-
        if (shape <= 0.001) {
            continue;
        }
// sf:end
        let u = dist / rng;
        let u2 = u * u;
        let win = clamp(1.0 - u2 * u2, 0.0, 1.0);
        let atten = li.intensity * shape * win * win / d2_eff * nl;
// sf:!PHOTOREAL|SOURCE_LIGHTING+
        let contrib = li.color * atten;
// sf:PHOTOREAL&!SOURCE_LIGHTING+
        var rt_lcol = li.color;
        var rt_atten = atten;
        if (is_shop) {
            let l_in = max(lk_luma(rt_lcol), 1e-4);
            let warm_s = vec3<f32>(1.34, 0.78, 0.25);
            rt_lcol = mix(rt_lcol, warm_s * (l_in / max(lk_luma(warm_s), 1e-4)), 0.86);
        } else if (li.kind == 0u || li.kind == 3u) {
            let l_in = max(lk_luma(rt_lcol), 1e-4);
            let warm_l = rt_lcol * vec3<f32>(1.30, 0.84, 0.36);
            rt_lcol = mix(rt_lcol, warm_l * (l_in / max(lk_luma(warm_l), 1e-4)), 0.78);
// sf:PATH_TRACE&PHOTOREAL_CITY&!SOURCE_LIGHTING+
            if (look.sun.y < 0.02) {
                rt_atten *= 1.78;
            }
// sf:PHOTOREAL&!SOURCE_LIGHTING+
        }
        let contrib = rt_lcol * rt_atten;
// sf:end
// sf:SOURCE_LIGHTING+
// sf:SOURCE_LIGHTING&!BULB_LIGHT+
        rt_offer_lamp(&lamps, rt_lamp_head(li), contrib, li.color, light_seed);
// sf:SOURCE_LIGHTING&BULB_LIGHT+
        rt_offer_lamp(&lamps, rt_lamp_head(li), contrib, li.color, light_seed, max(-li.size, 0.));
// sf:SOURCE_LIGHTING-
        sum = sum + contrib;
        if (select_lamps && li.kind != 5u) {
            let score = lk_luma(contrib);
// sf:PATH_TRACE&!SOURCE_LIGHTING+
            let area_r = sqrt(max(li.size, 0.12));
            let pad = select(select(select(0.52, 0.75, li.kind == 3u), max(1.65, area_r * 1.35), is_neon), max(0.95, area_r * 0.55), is_shop);
// sf:!PATH_TRACE&!SOURCE_LIGHTING+
            let pad = select(select(0.50, 0.30, is_neon), 0.65, is_shop);
// sf:SOURCE_LIGHTING-
// sf:DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
            var ray = vec4f(l, dist - pad);
            if (score > dom2_score && li.kind == 3u && li.size > 0.) {
                // Recompute direction too, from the actual biased ray origin.
                ray = rt_lamp_segment(p + n * 0.04, rt_lamp_head(li));
            }
            let ray_dir = ray.xyz;
            let ray_t = ray.w;
// sf:!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
            let ray_dir = l;
            let ray_t = dist - pad;
// sf:SOURCE_LIGHTING-
            if (score > dom1_score) {
                dom2_rgb = dom1_rgb;
                dom2_score = dom1_score;
                dom2_dir = dom1_dir;
                dom2_t = dom1_t;
                dom1_rgb = contrib;
                dom1_score = score;
                dom1_dir = ray_dir;
                dom1_t = ray_t;
            } else if (score > dom2_score) {
                dom2_rgb = contrib;
                dom2_score = score;
                dom2_dir = ray_dir;
                dom2_t = ray_t;
            }
        }
// sf:end
        hits = hits + 1u;
// sf:SOURCE_LIGHTING-
        if (hits >= 24u) { break; }
// sf:end
    }
// sf:SOURCE_LIGHTING+
    if (lamps.distinct) {
        lamps.sample.rgb *= lamps.weight / lamps.sample.power;
    } else {
        lamps.sample.rgb = lamps.residual_rgb;
    }
    sum = rt_lamp_visible(lamps.key, p, hit, v, spec);
    sum += rt_lamp_visible(lamps.fill, p, hit, v, spec);
    sum += rt_lamp_visible(lamps.sample, p, hit, v, spec);
// sf:SOURCE_LIGHTING-
    if (select_lamps) {
        let so = p + n * 0.04;
        var vis1 = 1.0;
        var vis2 = 1.0;
// sf:!SOURCE_LIGHTING&DYNAMIC_LIGHTING|!SOURCE_LIGHTING&SURFACE_LIGHTING+
        if (dom1_score > 0.) { vis1 = rt_local_vis(so, dom1_dir, dom1_t); }
        if (dom2_score > 0.) { vis2 = rt_local_vis(so, dom2_dir, dom2_t); }
// sf:!DYNAMIC_LIGHTING&!SURFACE_LIGHTING&!SOURCE_LIGHTING+
        if (dom1_score > 0.008 && dom1_t > 0.20) { vis1 = rt_local_vis(so, dom1_dir, dom1_t); }
        if (dom2_score > 0.015 && dom2_t > 0.20) { vis2 = rt_local_vis(so, dom2_dir, dom2_t); }
// sf:DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
        sum = dom1_rgb * vis1 + dom2_rgb * vis2;
// sf:!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
        if (test_local && dom1_score > 0.008 && dom1_t > 0.20) {
            sum = max(sum - dom1_rgb * (0.92 * (1.0 - vis1)), vec3<f32>(0.0));
        }
        if (test_local && dom2_score > 0.015 && dom2_t > 0.20) {
            sum = max(sum - dom2_rgb * (0.92 * (1.0 - vis2)), vec3<f32>(0.0));
        }
// sf:!SOURCE_LIGHTING&SURFACE_LIGHTING+
        // A conductor and the corresponding diffuse hit see the same blockers.
        if (hit.metal > 0.) {
            *spec += dom1_rgb * rt_metal_brdf(hit, v, dom1_dir) * vis1;
            *spec += dom2_rgb * rt_metal_brdf(hit, v, dom2_dir) * vis2;
        }
// sf:SOURCE_LIGHTING-
    }
// sf:end
    return vec4<f32>(sum, f32(hits));
}

// LIGHT-LEDGER(stand-in-lamp-grid)
// Deterministic night streetlamp pools (28 m SF cobra/historic streetlamp grid) used as fallback
// when `--no-rt-local-lights` is active or strictly outside `lt_frame`'s behind-camera frustum.
fn rt_night_streetlamps(p: vec3<f32>, n: vec3<f32>, night_w: f32) -> vec3<f32> {
    let cell = floor(p.xz / 28.0);
    let h1 = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
    let h2 = fract(sin(dot(cell, vec2<f32>(269.5, 183.3))) * 43758.5453);
    let lp_xz = (cell + vec2<f32>(0.25 + 0.50 * h1, 0.25 + 0.50 * h2)) * 28.0;
    let d_xz = lp_xz - p.xz;
    let dist2 = dot(d_xz, d_xz);
    let pool = exp(-dist2 / 140.0);
    // Warm 3000K-3500K SF LED/sodium streetlamp pool + subtle upward bounce onto lower walls.
    let up_w = clamp(n.y * 0.65 + 0.50, 0.25, 1.0);
    let height_fade = 1.0 - smoothstep(10.0, 26.0, abs(p.y - look.cam_pos.y));
    let inv_ex = 1.0 / max(look.key.w, 0.22);
    let lamp_col = mix(vec3<f32>(1.18, 0.78, 0.40), vec3<f32>(1.05, 0.90, 0.72), step(0.5, h2));
    return lamp_col * (pool * up_w * height_fade * night_w * 0.42 * inv_ex);
}

// sf:INTERIOR_DAYLIGHT&LIGHT_FIELD+
// Diffuse return to a ray that met the room side of a thin sheet. The
// surface stays opaque to direct shadow rays. Integrate just the opposite
// hemisphere here, leaving reflected light to the usual hit evaluation.
fn rt_cloth_daylight(h: RtHit, p: vec3f, reach: f32) -> vec3f {
    if (h.cloth_ratio <= 0. || look.sun.y <= -.04) { return vec3f(0.); }
    let iv = rt_iv_eval(p + .01 * h.n);
    if (iv.seal_sky <= .05 || iv.seal_sun >= 1.) { return vec3f(0.); }
    let back = -h.n;
    let o = p + back * .004;
    let l = look.key_dir.xyz;
    var incoming = vec3f(0.);
    let nl = dot(back, l);
    if (nl > 0. && look.key_dir.w > 0.) {
        incoming = look.key.xyz * (nl * rt_solar_transmission() * rt_sun_visible(o, l, reach) / LK_PI);
    }
    // Cosine-weighted sky samples already include the Lambertian 1/pi.
    // A second fold, closed shutter or wall must block them.
    for (var i = 0u; i < 4u; i++) {
        let d = rt_cosine(back, vec2f((f32(i) + .5) * .25, fract(.618034 * f32(i))));
        if (!rt_blocked(o, d, .001, reach)) { incoming += .25 * rt_sky_radiance(d); }
    }
    let rho = clamp(h.albedo, vec3f(0.), vec3f(1.));
    let tau = min(h.cloth_ratio * rho, vec3f(1.) - rho);
    return incoming * tau * (1. - iv.seal_sun);
}
// sf:end

// A geometric miss may be a seam in a registered enclosure. Apply the
// same continuous portal transmission to all escaped paths, including the
// environment term reconstructed by the diffuse composite.
// sf:ENCLOSED_LIGHT+
fn rt_escape(p: vec3f) -> vec4f {
    var seal = 0.;
    var fill = vec3f(0.);
// sf:ENCLOSED_LIGHT&INTERIOR_PBR+
    seal = rt_in_interior_enclosure(p);
// sf:ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL&!HOUSE_CYCLES_PBR_ALL+
    let iv = rt_iv_eval(p);
    if (iv.controls_sky) {
        seal = clamp(iv.seal_sky, 0., 1.);
        fill = iv.ambient / LK_PI;
    }
// sf:ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL&HOUSE_CYCLES_PBR_ALL+
    // (`--house-cycles-pbr`) Above-grade house rooms (`p.y >= 0.0`) have open bay windows and
    // center patios: an escaping ray (`!h.hit`) genuinely sees the outdoor SF sky dome, so do
    // not let `IV_SEAL_SKY` kill skylight on outside-escaping bounce rays (keep underground
    // stations at `p.y < 0.0` sealed).
    let iv = rt_iv_eval(p);
    if (iv.controls_sky && p.y < 0.0) {
        seal = clamp(iv.seal_sky, 0., 1.);
        fill = iv.ambient / LK_PI;
    }
// sf:ENCLOSED_LIGHT+
    return vec4f(fill * seal, 1. - seal);
}
// sf:end

// Evaluate the same powered sign on every path. Other registered emissive
// materials already carry emitted radiance, not diffuse albedo.
fn rt_emitted(h: RtHit) -> vec3f {
    if ((h.flags & RT_HF_NEON_SIGN) == 0u) { return h.emissive; }
    let dusk = max(look.rooms_env.x, 1. - smoothstep(-0.04, 0.14, look.sun.y));
    if (dusk <= 0.02) { return vec3f(0.); }
    let inv_ex = 1. / max(look.key.w, 0.22);
    let gi = select(1., 0.48, RT_PASS_GI);
    return h.emissive * (dusk * inv_ex * rt_water.lights.y * gi);
}

// What a material gives off along a ray. A lamp's face shows in a mirror or a pane; to a ray that
// gathers light it is dark, since its lamp already lights the scene.
// (`--shop-signs-lit`; rt_scene.rs sets both) a sign a ray meets shines in the cd/m2 draw.wgsl
// gives it: `k` turns this file's gain into cd/m2; written in the day's units, lamps.x the night's.
const RT_SIGNS_LIT: bool = false;
const RT_SIGN_DAY_UNITS: f32 = 0.0;
fn rt_sign_light(e: vec3<f32>, k: f32) -> vec3<f32> {
    if (RT_SIGNS_LIT) { return e * (k * RT_SIGN_DAY_UNITS * rt_water.lamps.x * (1.0 - look.sources.x)); }
    return e * (1.0 - look.sources.x);
}

// (`--lamps-once-mirrors`, lamps_once.rs) The roughness of the surface whose reflection ray is out;
// 0 for a pane, paint and every other mirror.
var<private> rt_mirror_rough: f32 = 0.0;

// How much of a lamp's face that ray sees: all of it off a mirror, none off a rough surface, whose
// highlight the lamp of the list draws itself. A rare ray on a small bright face was both a second
// count of that lamp and a white spot that came and went.
fn rt_lamp_seen() -> f32 {
    if (fract(rt_water.lamps.y) < 0.1) { return 1.0; }
    return 1.0 - smoothstep(0.05, 0.15, rt_mirror_rough);
}

// A screen hit cannot say whether it is a lamp: a bright one seen by a rough surface asks the ray.
fn rt_lamp_glint(rgb: vec3<f32>) -> bool {
    return rt_lamp_seen() < 1.0 && dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * max(look.key.w, 0.15) > 4.0;
}

fn rt_own_light(m: RtMat) -> vec3<f32> {
    let own = max(m.emissive.rgb, vec3<f32>(0.0));
    // (`--listed-lamps-once`) lamps_once.rs: its lamp is in the list
    if (((m.flags & RT_F_LISTED_LAMP) != 0u && rt_water.lamps.y > .5)
        || ((m.flags & RT_F_ADDED_LAMP) != 0u && rt_water.lamps.y > 1.5)) { return select(vec3<f32>(0.0), own * rt_lamp_seen(), RT_LAMP_FACES); }
    if ((m.flags & RT_F_TRUE_NITS) == 0u) { return own; }
    return select(vec3<f32>(0.0), own * (rt_water.lamps.x * rt_lamp_seen()), RT_LAMP_FACES);
}

// (`--rt-emissive-bounce`) Extract physical linear HDR emissive radiance from a static
// `RtMat`, modulating textured backlit displays/signs/posters by `albedo / max(base, 0.04)`
// (matching `draw.wgsl`) and applying gentle AgX rolloff on vertical backlit panels.
fn rt_extract_material_emissive(m: RtMat, albedo: vec3<f32>, n_y: f32, is_textured: bool) -> vec3<f32> {
    let raw = rt_own_light(m);
    let max_e = max(raw.r, max(raw.g, raw.b));
    if (max_e <= 0.001) {
        return vec3<f32>(0.0);
    }
    var em = raw;
    if (is_textured && any(abs(albedo - m.base.rgb) > vec3<f32>(0.005))) {
        em = raw * clamp(albedo / max(m.base.rgb, vec3<f32>(0.04)), vec3<f32>(0.0), vec3<f32>(2.4));
    }
    if (max_e < 2.4 && abs(n_y) < 0.35 && m.params.y < 0.2) {
        let e_luma = lk_luma(em);
        em = em / (1.0 + 0.22 * e_luma);
    }
    return em;
}

// (`--rt-emissive-bounce`) C1-continuous, hue-preserving soft-knee firefly clamp.
fn rt_emissive_soft_clamp(rgb: vec3<f32>, knee: f32, cap: f32) -> vec3<f32> {
    let clean = max(rgb, vec3<f32>(0.0));
    let luma = lk_luma(clean);
    if (luma <= knee || cap <= knee) {
        return clean;
    }
    let excess = luma - knee;
    let headroom = cap - knee;
    let compressed = knee + headroom * excess / (excess + headroom);
    return clean * (compressed / max(luma, 1e-5));
}

// (`--rt-emissive-bounce`) Lumen-style arbitrary emissive mesh bounce evaluation shared by
// DDGI (`radiance_cache.wgsl`), 1-bounce diffuse GI (`rt_gi.wgsl`), and reflections.
// Guards against double-counting neutral-white ceiling luminaires when explicit `rt_local_lights`
// practicals are active while preserving vivid colored bounce from neon, LEDs, and displays.
fn rt_hit_emissive(h: RtHit, diffuse_bounce: bool) -> vec3<f32> {
    if (!RT_EMISSIVE_BOUNCE || (h.flags & RT_HF_NEON_SIGN) != 0u) {
        return vec3<f32>(0.0);
    }
    let em = max(h.emissive, vec3<f32>(0.0));
    let max_c = max(em.r, max(em.g, em.b));
    if (max_c <= 0.001 || look.sources.x > 0.5) {
        return vec3<f32>(0.0); // (`lights_out`: a lamp's face sends nothing)
    }
    // (`--true-sources`) a lamp sends a ray what its face shows: no clamp and no gain. A face the
    // lamp list stands for gives the ray nothing already (lamps_once, room_lamp_body).
    if (TRUE_SOURCES) {
        return em;
    }
    if (diffuse_bounce) {
        var gain = RT_EMISSIVE_BOUNCE_GAIN;
        if (rt_water.lights.x > 0.5) {
            let min_c = min(em.r, min(em.g, em.b));
            let sat = (max_c - min_c) / max(max_c, 1e-4);
            let bright_white = (1.0 - smoothstep(0.18, 0.45, sat)) * smoothstep(2.0, 4.0, lk_luma(em));
            gain = mix(RT_EMISSIVE_BOUNCE_GAIN, RT_EMISSIVE_LOCAL_WHITE_GAIN, bright_white);
        }
        return rt_emissive_soft_clamp(em * gain, RT_EMISSIVE_DIFFUSE_KNEE, RT_EMISSIVE_DIFFUSE_CAP);
    }
    return rt_emissive_soft_clamp(em, RT_EMISSIVE_SPEC_KNEE, RT_EMISSIVE_SPEC_CAP);
}

// A car's rear lens to a ray, the one the eye sees (agents_draw.wgsl `ag_sig_lamp_eval`): the
// lamps' day and night values (eo-agents agents-js.json `heroLamp`), its red, and its hold under
// the exposure's white. By day a stop lamp is some 8000 cd/m^2, a third of a sunlit white wall.
const RT_REAR_LENS_TAIL: vec2<f32> = vec2<f32>(0.0, 7.5);
const RT_REAR_LENS_STOP: vec2<f32> = vec2<f32>(1.8, 11.0);
const RT_REAR_LENS_RED: vec3<f32> = vec3<f32>(1.0, 0.012, 0.004);
const RT_REAR_LENS_WHITE: f32 = 8.0;
const RT_REAR_LENS_DIFFUSE: f32 = 0.22;
fn rt_rear_lens(braking: bool, lamps_on: f32, key: f32) -> vec3<f32> {
    let tail = mix(RT_REAR_LENS_TAIL.x, RT_REAR_LENS_TAIL.y, lamps_on);
    let stop = mix(RT_REAR_LENS_STOP.x, RT_REAR_LENS_STOP.y, lamps_on);
    let hold = min(1.0, RT_REAR_LENS_WHITE / max(RT_REAR_LENS_STOP.y * key, 1e-4));
    return RT_REAR_LENS_RED * (max(tail, select(0.0, stop, braking)) * hold);
}

// The radiance a hit sends back along the ray: Lambert multi-bounce matching `look_light.wgsl`'s
// sunlit and shaded dynamic range, shore-masked Bay water, foliage translucency wrap, pedestrians,
// automotive paint clearcoat (skipped on diffuse GI bounces via `include_specular`), secondary
// glass reflection with volumetric cloud dome, and warm night building windows + streetlamps.
// sf:RT_REFINE-
fn rt_hit_light_ex(h: RtHit, o: vec3<f32>, d: vec3<f32>, sky: f32, reach: f32, include_specular: bool) -> vec3<f32> {
    if ((h.flags & RT_HF_WATER) != 0u) {
        let phys_w = clamp(look.hemi_sky.w, 0.0, 1.0);
        let env_w = mix(look.ambient.w * look.env_class.y, 1.0, phys_w);
        return rt_eval_water_radiance(o + d * h.t, h.n, d, h.albedo, env_w, reach, true, include_specular);
    }
    let p = o + d * h.t + h.n * 0.03;
// sf:RT_REFINE+
fn rt_hit_light_ex(h: RtHit, o: vec3<f32>, d: vec3<f32>, sky: f32, reach: f32, emissive_scale: f32, include_specular: bool) -> vec3<f32> {
    if ((h.flags & RT_HF_WATER) != 0u) {
        let phys_w = clamp(look.hemi_sky.w, 0.0, 1.0);
        let env_w = mix(look.ambient.w * look.env_class.y, 1.0, phys_w);
        return rt_eval_water_radiance(o + d * h.t, h.n, d, h.albedo, env_w, reach, true, include_specular);
    }
    let p = o + d * h.t + h.n * clamp(h.t * 0.008, 0.004, 0.03);
// sf:end
    let is_foliage = (h.flags & RT_HF_FOLIAGE) != 0u;
    let is_car_paint = (h.flags & RT_HF_CAR_PAINT) != 0u;
    let is_street = (h.flags & RT_HF_STREET) != 0u;
    let is_facade = (h.flags & RT_HF_FACADE) != 0u;
    let is_person = (h.flags & RT_HF_PERSON) != 0u;
// sf:INTERIOR_VOLUMES_ALL+
    let iv_rt = rt_iv_eval(p);
// sf:INTERIOR_PBR-
    var e = rt_rig_irradiance(h.n) * sky;
    var in_enc = 0.0;
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) inside the market's enclosure no open sky: the cream floor's warm bounce
    // (stronger on the down-facing ceiling slats and signs), and below its practicals.
    var in_enc = rt_in_interior_enclosure(p);
// sf:INTERIOR_PBR&INTERIOR_VOLUMES_ALL&ENCLOSED_LIGHT+
    in_enc = iv_fallback_seal(in_enc, iv_rt.controls_sky);
// sf:INTERIOR_PBR+
    let in_lgt = rt_in_interior_lights(p);
    var e = rt_rig_irradiance(h.n) * sky * (1.0 - in_enc);
// sf:INTERIOR_PBR&!DYNAMIC_LIGHTING&!ENCLOSED_LIGHT&!SOURCE_LIGHTING+
    if (in_enc > 0.001) {
        let warm_floor = vec3<f32>(1.01, 0.98, 0.93) * (rt_interior_k() * 14.5 * (0.60 + 0.40 * max(-h.n.y, 0.0)));
        e = e + warm_floor * in_enc;
    }
// sf:end
// sf:INTERIOR_VOLUMES_ALL&ENCLOSED_LIGHT+
    if (iv_rt.seal_sky > 0.0) {
        let sky_cut = clamp(iv_rt.seal_sky, 0.0, 1.0);
        let fill = iv_rt.ambient * mix(0.90, 1.08, h.n.y * 0.5 + 0.5);
        e = mix(e, fill, sky_cut);
        in_enc = sky_cut;
    }
// sf:INTERIOR_VOLUMES_ALL&!ENCLOSED_LIGHT+
    if (iv_rt.seal_sky > 0.001) {
        let sky_cut = clamp(iv_rt.seal_sky, 0.0, 1.0);
        e = e * (1.0 - sky_cut) + iv_rt.ambient * (0.65 + 0.35 * max(-h.n.y, 0.0)) * sky_cut;
        in_enc = max(in_enc, sky_cut);
    }
// sf:end
// sf:PHOTOREAL+
    // (`--photoreal`) Street-tree canopies self-occlude & sit inside urban canyons rather than
    // receiving 72% open-sky irradiance.
    if (is_foliage) {
        e = e * 0.38;
    }
// sf:end
    let l = look.key_dir.xyz;
    // lc:before-direct
    let nl_raw = dot(h.n, l);
// sf:PHOTOREAL-
    let nl = select(max(nl_raw, 0.0), max(nl_raw * 0.58 + 0.42, 0.0), is_foliage && !TRUE_SOURCES);
// sf:PHOTOREAL+
    let nl = select(max(nl_raw, 0.0), max(nl_raw * 0.84 + 0.16, 0.0), is_foliage && !TRUE_SOURCES);
// sf:end
    var sun_keep = 1.0;
    var sun_vis = 0.0;
    if (nl > 0.0 && look.sun.y > -0.04) {
        if (look.key_dir.w > 0.0) {
            let sun_o = select(p, p + h.n * 0.24 + l * 0.24, is_foliage);
            sun_vis = rt_sun_visible(sun_o, l, reach);
            if (is_foliage) {
                // Soft porous canopy transmission: crowns transmit scattered sunlight instead of
                // collapsing to black when a neighbouring lobe clips the shadow ray.
// sf:!PHOTOREAL&!SOURCE_LIGHTING&!ENCLOSED_LIGHT+
                sun_vis = mix(select(0.32, 0.0, TRUE_SOURCES), 1.0, sun_vis);
// sf:PHOTOREAL|SOURCE_LIGHTING|ENCLOSED_LIGHT+
                sun_vis = mix(0.0, 1.0, sun_vis);
// sf:end
            }
        } else {
            sun_vis = 1.0;
        }
        sun_vis *= rt_solar_transmission();
        // Match `look_light.wgsl` full sunlit irradiance (do not dim `look.key` by `key_dir.w`).
// sf:INTERIOR_VOLUMES_ALL+
        sun_keep = 1.0 - iv_rt.seal_sun;
// sf:end
// sf:!INTERIOR_PBR|DYNAMIC_LIGHTING|SOURCE_LIGHTING+
        e = e + look.key.xyz * (nl * sun_vis * sun_keep);
// sf:INTERIOR_PBR&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
        e = e + look.key.xyz * (nl * sun_vis * sun_keep * mix(1.0, 1.35, in_lgt));
// sf:end
    }
    let day_sun = smoothstep(-0.02, 0.08, look.sun.y);
    let night_w = 1.0 - day_sun;
    // Subtle backlit foliage translucency + gentle sky fill so off-screen RT trees & shoreline
    // bushes match on-screen rasterized/SSR dark-olive foliage seamlessly with zero glow.
    if (is_foliage && day_sun > 0.01) {
// sf:!PHOTOREAL&!SOURCE_LIGHTING&!ENCLOSED_LIGHT+
        let trans = pow(max(dot(d, l), 0.0), 3.0) * 0.14 + 0.03;
        e = e + look.key.xyz * (trans * max(sun_vis, 0.30) * day_sun) * vec3<f32>(1.00, 1.04, 0.88);
        e = e + rt_rig_irradiance(vec3<f32>(0.0, 1.0, 0.0)) * (select(0.08, 0.0, TRUE_SOURCES) * day_sun);
// sf:PHOTOREAL|SOURCE_LIGHTING|ENCLOSED_LIGHT+
        // Gate chlorophyll translucency strictly on real `sun_vis` (zero glow in
        // canyon shadow) and zero extra upper-sky lift so reflected canopies stay deep forest-olive.
        let trans = pow(max(dot(d, l), 0.0), 3.0) * 0.18;
// sf:SOURCE_LIGHTING|ENCLOSED_LIGHT+
        e = e + look.key.xyz * (trans * sun_vis * sun_keep * day_sun) * vec3<f32>(0.88, 0.98, 0.48);
// sf:PHOTOREAL&!SOURCE_LIGHTING&!ENCLOSED_LIGHT+
        e = e + look.key.xyz * (trans * sun_vis * day_sun) * vec3<f32>(0.88, 0.98, 0.48);
// sf:end
    }
    // Shaded opposing facades & canyon bounce fill (matches `look_light.wgsl` indirect sky + street
    // bounce so north-facing / shaded opposing FiDi towers read crisply instead of black slabs).
// sf:!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    if (is_facade && day_sun > 0.01 && in_enc < 0.5) {
        let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
        let env_f = mix(look.ambient.w * look.env_class.x, 1.0, phys);
        let sky_fill = rt_sh(normalize(vec3<f32>(h.n.x, 0.35, h.n.z))) * env_f;
// sf:!DYNAMIC_LIGHTING&!PHOTOREAL&!SOURCE_LIGHTING+
        let street_bounce = look.key.xyz * (max(look.sun.y, 0.05) * 0.18);
        e = e + (sky_fill * 0.52 + street_bounce) * day_sun * (1.0 - sun_vis * 0.50) * (1.0 - in_enc);
// sf:!DYNAMIC_LIGHTING&PHOTOREAL&!SOURCE_LIGHTING+
        let street_bounce = look.key.xyz * (max(look.sun.y, 0.05) * 0.08);
        e = e + (sky_fill * 0.22 + street_bounce) * day_sun * (1.0 - sun_vis * 0.50) * (1.0 - in_enc);
// sf:!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    }
// sf:end
    // Local illumination on reflected surfaces: outdoor streetlamps/headlights at night AND
    // multi-volume interior practicals (`lt_frame`) day and night inside active `InteriorVolume`s.
    var local_metal = vec3f(0.);
    var iv_local = false;
// sf:INTERIOR_VOLUMES_ALL+
    iv_local = iv_rt.weight > 0.05;
// sf:end
// sf:DYNAMIC_LIGHTING|SOURCE_LIGHTING+
    if (rt_water.lights.x > 0.5) {
// sf:DYNAMIC_LIGHTING|SOURCE_LIGHTING-
    if (iv_local && rt_water.lights.x > 0.5) {
// sf:end
        let rl_iv = rt_eval_local_lights(p, h.n, h, -d, &local_metal);
        e = e + rl_iv.rgb;
    }
// sf:!SOURCE_LIGHTING&!DYNAMIC_LIGHTING+
    else if ((night_w > 0.02 || rt_water.lights.x > 1.5) && in_enc < 0.5) {
        if (rt_water.lights.x > 0.5) {
            let rl = rt_eval_local_lights(p, h.n, h, -d, &local_metal);
            let canopy_occ = select(1.0, 0.42, is_foliage);
            e = e + rl.rgb * (canopy_occ * (1.0 - in_enc));
            if (rl.w < 0.5 && (is_street || is_facade || is_foliage || is_person)) {
                let vz = dot(p - look.cam_pos.xyz, look.cam_fwd.xyz);
                let out_frustum = max(smoothstep(-14.0, -28.0, vz), smoothstep(150.0, 185.0, vz));
                if (out_frustum > 0.01) {
                    let lamp_gain = select(select(0.55, 0.72, is_person), 1.0, is_street);
                    e = e + rt_night_streetlamps(p, h.n, night_w) * (lamp_gain * 0.45 * out_frustum * (1.0 - in_enc));
                }
            }
        } else if (is_street || is_facade || is_foliage || is_person) {
            let lamp_gain = select(select(0.55, 0.72, is_person), 1.0, is_street);
            e = e + rt_night_streetlamps(p, h.n, night_w) * lamp_gain * (1.0 - in_enc);
        }
    }
// sf:!PHOTOREAL&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    e = e + look.rim.xyz * max(dot(h.n, look.rim_dir.xyz), 0.0) * (1.0 - in_enc);
// sf:end
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
    // Legacy dedicated pass. Source lighting merges both lists above.
    let n_lights = min(u32(rt_int.params.light_scale.w + 0.5), 64u);
    if (in_lgt > 0.001 && n_lights > 0u) {
        let int_k = rt_interior_k();
        let ceil_thresh = rt_int.params.y_active.x + 2.45;
        var e_int = vec3<f32>(0.0);
        var dom_score = 0.0;
        var dom_dir = vec3<f32>(0.0, 1.0, 0.0);
        var dom_dist = 0.0;
        for (var li_idx = 0u; li_idx < n_lights; li_idx = li_idx + 1u) {
            let li = rt_int.lights[li_idx];
            let dv = li.pos_range.xyz - p;
            let d2 = max(dot(dv, dv), 0.06);
            let dist = sqrt(d2);
            let rng = max(li.pos_range.w, 0.1);
            if (dist >= rng) {
                continue;
            }
            let ldir = dv / dist;
            let nli = max(dot(h.n, ldir), 0.0);
            if (nli <= 0.0) {
                continue;
            }
            let u = dist / rng;
            let u2 = u * u;
            let win = clamp(1.0 - u2 * u2, 0.0, 1.0);
            let is_ceil = li.pos_range.y > ceil_thresh;
            let shape = select(1.0, smoothstep(-0.30, 0.45, ldir.y), is_ceil);
            let atten = (li.color_intensity.w * int_k) * shape * win * win / d2 * nli;
            if (atten > 0.0) {
// sf:INTERIOR_PBR&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
                e_int = e_int + li.color_intensity.rgb * atten;
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
                if (atten > dom_score) {
// sf:INTERIOR_PBR&DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
                    e_int = li.color_intensity.rgb * atten;
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
                    dom_score = atten;
                    dom_dir = ldir;
                    dom_dist = dist;
                }
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
            }
        }
// sf:INTERIOR_PBR&DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
        // One shadow ray for the strongest fixture. Carry no untested
        // practicals into the recursive field when the fixture is hidden.
        e_int *= rt_local_vis(p, dom_dir, dom_dist - 0.25);
// sf:INTERIOR_PBR&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
        if (dom_score > 0.02 && dom_dist > 0.30) {
            // stopping 0.25 m short so the fixture never shades itself
            let dom_vis = rt_sun_visible(p, dom_dir, dom_dist - 0.25);
            e_int = e_int * mix(0.40, 1.0, dom_vis);
        }
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
        e = e + e_int * in_lgt;
    }
// sf:end
// sf:DYNAMIC_LIGHTING|SOURCE_LIGHTING+
    // The cache transports subsequent bounces. A second empirical multiplier
    // here would amplify the same incident energy on every iteration.
    var out = (clamp(h.albedo, vec3f(0.), vec3f(1.)) / LK_PI) * e;
// sf:DYNAMIC_LIGHTING|SOURCE_LIGHTING-
    // Approximate 2nd+ order urban canyon multi-bounce energy: 1 / (1 - 0.42 * albedo)
    // and warm sunlit-facade carry (strictly daytime via `look.sun.y`, never moonlit night).
    let mb = vec3<f32>(1.0) / max(vec3<f32>(1.0) - min(h.albedo * 0.42, vec3<f32>(0.36)), vec3<f32>(0.64));
    let sun_warm = mix(vec3<f32>(1.0), vec3<f32>(1.14, 1.07, 0.96), sun_vis * max(nl, 0.0) * day_sun);
// sf:!INTERIOR_PBR&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    var out = (h.albedo / LK_PI) * e * mb * sun_warm;
// sf:INTERIOR_PBR&!DYNAMIC_LIGHTING&!SOURCE_LIGHTING+
    // (`--interior-pbr`) the diffuse light (not a reflection) a 1.95x lift deep inside the market:
    // the floor's, the ceiling's and the plaster's further bounces.
    var out = (h.albedo / LK_PI) * e * mb * sun_warm * select(1.0, mix(1.0, 1.95, in_enc), RT_PASS_GI);
// sf:end
    // lc:after-direct
// sf:SURFACE_LIGHTING+
    if (h.metal > 0.) {
        out += local_metal + look.key.xyz * (nl * sun_vis * sun_keep) * rt_metal_brdf(h, -d, l);
        // One bounded continuation for a conductor seen in a reflection
        // or by a probe. A blocked ray cannot import background radiance.
        let u = rt_rand2(bitcast<vec2u>(d.xy), bitcast<u32>(d.z), 0x371c4a21u);
        let scatter = rt_metal_scatter(h, -d, u);
        if (dot(scatter.dir,h.n) > 0.) {
            // An unsupported continuation uses the same environment as a
            // miss. Never submit an inverted ray interval at the boundary.
            let limit = rt_secondary_reach(p, scatter.dir, reach);
            var source: RtHit;
            if (limit > 0.006) { source = rt_hit(p, scatter.dir, 0.006, limit); }
            var incoming = vec3f(0.);
            if (!source.hit) {
                incoming = rt_open_radiance(scatter.dir);
// sf:SURFACE_LIGHTING&ENCLOSED_LIGHT+
                let escape = rt_escape(p);
                incoming = escape.rgb + incoming * escape.a;
// sf:SURFACE_LIGHTING+
            } else {
// sf:SURFACE_LIGHTING&SOURCE_LIGHTING+
                incoming = rt_emitted(source);
// sf:SURFACE_LIGHTING&!SOURCE_LIGHTING+
                incoming = source.emissive;
// sf:SURFACE_LIGHTING+
                let snl = max(dot(source.n,l), 0.);
                if (snl > 0. && look.sun.y > -0.04) {
                    let src_p = p + scatter.dir * source.t + source.n * 0.01;
                    var src_sun = rt_solar_transmission() * rt_sun_visible(src_p,l,reach);
// sf:SURFACE_LIGHTING&ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL+
                    src_sun *= 1. - rt_iv_eval(src_p).seal_sun;
// sf:SURFACE_LIGHTING+
                    incoming += source.albedo / LK_PI * look.key.xyz * (snl * src_sun);
                }
            }
            out += incoming * scatter.weight * h.metal;
        }
    }
// sf:end
    if ((h.flags & RT_HF_NEON_SIGN) != 0u) {
        out += rt_emitted(h);
    }
// sf:RT_REFINE-
    if (RT_EMISSIVE_BOUNCE) {
        out = out + rt_hit_emissive(h, !include_specular);
    }
// sf:RT_REFINE+
    if (RT_EMISSIVE_BOUNCE) {
        if (emissive_scale > 0.0) {
            out = out + rt_hit_emissive(h, !include_specular || emissive_scale < 0.99);
        }
    } else if (emissive_scale > 0.0 && (h.flags & RT_HF_NEON_SIGN) == 0u) {
        // (`--rt-refine`) emissive surfaces light and reflect; for the diffuse light a soft knee
        // (toward ~5.2) so a glowing strip lights its surroundings without fireflies.
        var em = h.emissive * emissive_scale;
        if (emissive_scale < 0.99) {
            let el = lk_luma(em);
            if (el > 2.4) {
                let capped = 2.4 + 2.8 * (el - 2.4) / (el + 0.8);
                em = em * (capped / max(el, 1e-5));
            }
        }
        out = out + em;
    }
// sf:end
    // Glossy automotive clearcoat on reflected vehicles (skipped on diffuse GI bounces and lamp lenses).
    if (include_specular && is_car_paint && (h.flags & (RT_HF_HEADLIGHT | RT_HF_TAILLIGHT)) == 0u) {
        let nv_c = max(dot(h.n, -d), 0.0);
        let fc = 0.04 + 0.90 * pow(1.0 - nv_c, 5.0);
        let gr_c = reflect(d, h.n);
        let phys_c = clamp(look.hemi_sky.w, 0.0, 1.0);
        let env_c = mix(look.ambient.w * look.env_class.y, 1.0, phys_c);
        var coat = rt_sample_sky_clouds(gr_c, env_c, night_w);
// sf:ENCLOSED_LIGHT+
        coat *= 1.0 - in_enc;
// sf:end
        if (sun_vis > 0.0 && nl > 0.0 && day_sun > 0.01) {
            let glint = pow(max(dot(gr_c, l), 0.0), 64.0) * sun_vis * day_sun;
// sf:ENCLOSED_LIGHT+
            coat = coat + look.key.xyz * (glint * 0.65 * sun_keep);
// sf:ENCLOSED_LIGHT-
            coat = coat + look.key.xyz * (glint * 0.65);
// sf:end
        }
        out = out * (1.0 - fc * 0.65) + coat * fc;
    }
    // Vehicle headlights/taillights (never lit on parked cars) and streetlamp luminaires at dusk/night.
    if ((h.flags & (RT_HF_HEADLIGHT | RT_HF_TAILLIGHT | RT_HF_LAMP_GLOW)) != 0u) {
        let dusk_w = 1.0 - smoothstep(-0.04, 0.14, look.sun.y);
        let inv_ex = 1.0 / max(look.key.w, 0.22);
        if ((h.flags & RT_HF_HEADLIGHT) != 0u) {
            let head_w = select(dusk_w, max(dusk_w, 0.85), (h.flags & RT_HF_CAR_PAINT) != 0u);
            if (head_w > 0.05) {
                out = out + vec3<f32>(1.05, 1.02, 0.94) * (1.15 * head_w * inv_ex);
            }
        }
        if ((h.flags & RT_HF_TAILLIGHT) != 0u) {
            // The lens as the eye sees it: the tail lamps lit from dusk and in rain,
            // the stop lamps when the car brakes. A diffuse ray that meets a lens by chance keeps a
            // calm share of it: the lamps' light on the street comes from the light list.
            let lamps_on = max(dusk_w, smoothstep(0.20, 0.65, look.wx.x));
            let lens = rt_rear_lens((h.flags & RT_HF_CAR_PAINT) != 0u, lamps_on, look.key.w);
            out = out + lens * select(RT_REAR_LENS_DIFFUSE, 1.0, include_specular);
        }
        if ((h.flags & RT_HF_LAMP_GLOW) != 0u && dusk_w > 0.05) {
            out = out + vec3<f32>(1.25, 0.86, 0.42) * (1.35 * dusk_w * inv_ex);
        }
    }
    // Secondary architectural/vehicle glass hits: reflect live sky + volumetric cloud dome + sun glint
    // (skipped on diffuse GI bounces), plus multi-temperature lit night windows STRICTLY on building facades.
    if ((h.flags & RT_F_GLASS) != 0u) {
        let nv = max(dot(h.n, -d), 0.0);
        let fv = 0.08 + 0.84 * pow(1.0 - nv, 4.0);
        if (include_specular) {
            let gr = reflect(d, h.n);
            let phys = clamp(look.hemi_sky.w, 0.0, 1.0);
            let env_i = mix(look.ambient.w * look.env_class.y, 1.0, phys);
            var g_sky = rt_sample_sky_clouds(gr, env_i, night_w);
// sf:ENCLOSED_LIGHT+
            g_sky *= 1. - in_enc;
// sf:end
            if (sun_vis > 0.0 && nl > 0.0 && day_sun > 0.01) {
                let sun_glint = pow(max(dot(gr, l), 0.0), 48.0) * sun_vis * day_sun * min(nl * 2.0, 1.0);
// sf:ENCLOSED_LIGHT+
                g_sky += look.key.xyz * (sun_glint * 0.45 * sun_keep);
            }
            out += g_sky * (fv * 0.88);
// sf:ENCLOSED_LIGHT-
                g_sky = g_sky + look.key.xyz * (sun_glint * 0.45);
            }
            out = out + g_sky * (fv * 0.88) * (1.0 - in_enc);
// sf:end
        }
// sf:SOURCE_LIGHTING-
        if (night_w > 0.02 && in_enc < 0.5 && is_facade) {
            // Multi-temperature lit windows on reflected night building facades + brighter ground-floor retail.
            let cell = floor(vec3<f32>(p.x / 3.0, p.y / 3.4, p.z / 3.0));
            let wh = fract(sin(dot(cell, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
            let is_shop = p.y - look.cam_pos.y < 3.5;
            let lit_chance = select(0.32, 0.55, is_shop);
            if (wh < lit_chance) {
                let wt = fract(wh * 17.37);
                let win_c = mix(vec3<f32>(1.22, 0.76, 0.32), vec3<f32>(0.76, 0.94, 1.24), smoothstep(0.45, 0.82, wt));
                let inv_ex = 1.0 / max(look.key.w, 0.22);
                let gain = select(0.36, 0.58, is_shop);
                out = out + win_c * (gain * night_w * inv_ex * (1.0 - 0.45 * fv));
            }
        }
// sf:end
    }
// sf:INTERIOR_DAYLIGHT&LIGHT_FIELD+
    if (h.cloth_ratio > 0.) { out += rt_cloth_daylight(h, o + d * h.t, reach); }
// sf:end
    return out;
}

// Backwards-compatible wrappers preserving exact `rt_hit_light` arity across `rt_gi`, `rt_reflect`, and `blend`.
// sf:RT_REFINE-
fn rt_hit_light(h: RtHit, o: vec3<f32>, d: vec3<f32>, sky: f32, reach: f32) -> vec3<f32> {
    // lc:lookup
    return rt_hit_light_ex(h, o, d, sky, reach, !RT_PASS_GI);
}
// sf:RT_REFINE+
// (`--rt-refine`) `emissive_scale`: the share of the hit's own emission (1 for a reflection,
// 0.55 for the one-sample diffuse light).
fn rt_hit_light(h: RtHit, o: vec3<f32>, d: vec3<f32>, sky: f32, reach: f32, emissive_scale: f32) -> vec3<f32> {
    // lc:lookup
    return rt_hit_light_ex(h, o, d, sky, reach, emissive_scale, !RT_PASS_GI && emissive_scale >= 0.99);
}
// sf:end
