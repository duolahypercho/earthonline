// One shader for all static geometry, drawn by two pipelines (opaque, and
// alpha-blended transparent glass). The object index arrives as the
// instance index (the cull pass writes it as first_instance); the object
// gives the material and the stress-copy offset. Materials live in a storage
// buffer; the authored kit's maps in three texture arrays (albedo, normal,
// ORM), sampled triplanar in world space. Lighting is look_light.wgsl
// (appended to this source with look_common.wgsl by look.rs).

struct Frame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    // xyz where the front probe cube was captured, w 1 when one is in use
    probe_info: vec4<f32>,
    // x = metres between stress copies (0 when not multiplied); y =
    // the facade switches (facade::RUN_*), z = 1 inside the probe face pass
    copy_step: vec4<f32>,
};

struct Object {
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

// The regional kit has no far rung. Its opaque groups carry an explicit
// UV0 marker and share neither the city's weather records nor glass metadata.
fn regional_kit_uv(o: Object) -> bool {
    return (o.kind & 255u) == 5u && o.lod_role == 0u && o.far_first_index == 0xffffffffu;
}

struct Material {
    base: vec4<f32>,
    emissive: vec4<f32>,
    // roughness, metalness, normal strength, 1 / metres per repeat
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

const F_VERTEX_COLOUR: u32 = 1u;
const F_TEXTURED: u32 = 2u;
const F_BLEND: u32 = 4u;
const F_GLASS: u32 = 8u;
const F_THIN_GLASS: u32 = 16u;
const F_TRUE_NITS: u32 = 33554432u; // authored.rs: a lamp's face, in true luminance by day
// the street surface material (street classes in the vertex alpha).
const F_STREET: u32 = 32u;
const F_FRONT_DAYLIGHT: u32 = 64u;
const F_STOOP_LIGHT: u32 = 262144u;
// sf:UV0_MAPS+
// (`--supermarket`, `--park-aaa-assets`, `--gas-station`) direct UV0-mapped maps (authored.rs F_UV0_MAPS): vertex colour packs f16 x 2 UV0.
const F_UV0_MAPS: u32 = 524288u;
const F_UV0_EMISSIVE: u32 = 2097152u;
const F_UV0_SIGN: u32 = 131072u;
// sf:end
// sf:PARK_AAA|MATERIAL_PARALLAX+
// (`--park-aaa-assets`) alpha-cutout discard (authored.rs F_ALPHA_MASK); base.a holds alpha_cutoff.
const F_ALPHA_MASK: u32 = 1048576u;
// sf:UV0_MAPS+
fn city_uses_uv0(flags: u32) -> bool {
    if (CITY_CLASS == CITY_STREET || (flags & F_UV0_MAPS) == 0u) { return false; }
// sf:PARK_AAA+
    // Opaque cutouts move to the special list to keep discard out of
    // the other classes. They still need both the UVs and alpha sample.
    if ((flags & F_ALPHA_MASK) != 0u) { return true; }
// sf:UV0_MAPS+
    return CITY_CLASS != CITY_SPECIAL;
}
// sf:end
const F_JOINERY_LIGHT: u32 = 128u;
const WALL_DAYLIGHT_BIT: u32 = 0x80000000u;
const FLOOR_SCAN_BIT: u32 = 512u;
const THIN_FIBRE_BIT: u32 = 262144u;
const QUILT_FIBRE_BIT: u32 = 524288u;
const TABLE_BOARD_BIT: u32 = 1048576u;
const ENTRY_BRASS_BIT: u32 = 2097152u;
const CUT_COTTON_BIT: u32 = 4194304u;
const BEDROOM_LIGHT_BIT: u32 = 8388608u;
const DINING_FLOOR_LIGHT_BIT: u32 = 16777216u;
const DOWNSTAIRS_LIGHT_BIT: u32 = 33554432u;
const TABLE_LIGHT_BIT: u32 = 67108864u;
const FLOOR_REFLECTION_BIT: u32 = 268435456u;
const FITTED_ROOM_BIT: u32 = 536870912u;
const FITTED_FLOOR_BIT: u32 = 1073741824u;
const OAK_FINISH_BIT: u32 = 134217728u;
const ENCLOSURE_TRANSFER_BIT: u32 = 131072u;
const WAXED_BOARD_BIT: u32 = 32768u;
const COURTYARD_BOUNCE_BIT: u32 = 65536u;
const GRAVEL_BIT: u32 = 1024u;
const DOOR_SCAN_BIT: u32 = 2048u;
const FRONT_SASH_BIT: u32 = 4096u;
const LIMEWASH_BIT: u32 = 8192u;
const LOCAL_UV_SCAN_BIT: u32 = 16384u;
// An object kind (or material flag) bit of the playable house's measured
// materials, lights and optics (scene.rs, authored.rs): compiled out with the
// house (look.rs `ShaderFeatures::house`, SF_HOUSE).
fn house_bit(word: u32, bit: u32) -> bool {
    return SF_HOUSE && (word & bit) != 0u;
}
const PI: f32 = 3.14159265;
// The city's opaque classes (look.rs `CITY_CLASS`, lib.rs `CityClasses`): one
// pipeline for every object (CITY_ALL: the glass, the probe, the fallback
// lists), or, with the classes split, one a class, each compiling out the
// others' surfaces: the street surface (F_STREET), a landmark's surface kinds
// (`lm_kind`), and the rest. cull.wgsl `city_class` sorts the objects.
const CITY_ALL: u32 = 0u;
const CITY_GENERAL: u32 = 1u;
const CITY_STREET: u32 = 2u;
const CITY_LANDMARK: u32 = 3u;
const CITY_SPECIAL: u32 = 4u;
const CITY_GLASS: u32 = 5u;

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var kit_albedo: texture_2d_array<f32>;
@group(0) @binding(4) var kit_normal: texture_2d_array<f32>;
@group(0) @binding(5) var kit_orm: texture_2d_array<f32>;
@group(0) @binding(6) var kit_sampler: sampler;
// the street's scanned sets (layer 0 asphalt, 1 concrete).
@group(0) @binding(7) var street_albedo: texture_2d_array<f32>;
@group(0) @binding(8) var street_nra: texture_2d_array<f32>;
// The JS street scans' sampler: repeat, trilinear, anisotropy 8.
@group(0) @binding(9) var street_sampler: sampler;
// (stage S1, `--facade-clutter`) the shop signs' lettering: one layer a word
// cell, r the letters' fill, g a neon tube (sign_letters.rs; a 1 x 1 stand-in
// without the clutter or a font).
@group(0) @binding(28) var sgn_atlas: texture_2d_array<f32>;
// (`--no-aerial-ground`, Docs/HILLS-PLAN.md H2) the open ground's colour from the
// aerial survey: the hill builder's macro map, sRGB, alpha 1 on open ground
// (aerial_ground.rs; a 1 x 1 stand-in with HM_ON false without it).
@group(0) @binding(29) var hm_tex: texture_2d<f32>;

// The aerial survey's ground colour (linear) and its open-ground weight at a
// world point. Project a screen pixel onto the terrain tangent plane so a
// neighbouring primitive hidden by the early depth pass cannot change the mip.
fn hm_ground(world: vec3<f32>, normal: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) -> vec4<f32> {
    let uv = (world.xz - HM_ORIGIN) / HM_SIZE;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return vec4<f32>(0.0);
    }
    var gx = dpx.xz;
    var gy = dpy.xz;
    // Probe faces have their own projection. Legacy flat vertices supply no
    // terrain normal. Both use the gradients of the triangle being drawn.
    if (frame.copy_step.z < 0.5 && dot(normal, normal) > 0.25) {
        let ray = world - frame.cam_pos.xyz;
        let projection = dot(normal, ray);
        let grazing = max(0.0001 * length(ray), 0.0001);
        let denominator = select(-1.0, 1.0, projection >= 0.0) * max(abs(projection), grazing);
        let slope = normal / denominator;
        // The look camera also exists with the sky passes off. Its pixel angle
        // follows the internal render size and the inverse projection carries roll.
        let pixel_m = dot(ray, look.cam_fwd.xyz) * look.ao_params.y;
        let right = normalize(look.inv_view_proj[0].xyz);
        let up = normalize(look.inv_view_proj[1].xyz);
        gx = (right.xz - ray.xz * dot(slope, right)) * pixel_m;
        gy = (ray.xz * dot(slope, up) - up.xz) * pixel_m;
    }
    return textureSampleGrad(hm_tex, cc0_samp, uv, gx / HM_SIZE, gy / HM_SIZE);
}

/// Offset of stress copy k: a 4-wide grid of small shifts (see scene::copy_offset).
fn copy_offset(k: u32) -> vec3<f32> {
    return vec3<f32>(f32(k % 4u), 0.0, f32(k / 4u)) * frame.copy_step.x;
}

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) @interpolate(flat) material: u32,
    @location(4) @interpolate(flat) object: u32,
    // x the vertex alpha byte (street class), y the normal's w
    // (street: distance to the kerb line / 6.35 m, negative when none).
    @location(5) aux: vec2<f32>,
    // the position relative to the eye (small numbers: its screen
    // derivatives are smooth where the world position's are not).
    @location(6) rel: vec3<f32>,
    // (bays along the wall, storeys up it) on an envelope wall, else 0.
    @location(7) ft: vec2<f32>,
// sf:PBR_MAPS+
    @location(14) material_uv1: vec2f,
// sf:end
    // HOUSE_VARYINGS (look.rs `draw_wgsl`: the playable house's enclosure and
    // table light, interpolated only with SF_HOUSE; read through `vo_house_z`,
    // `vo_table_fixture`, `vo_table_reverse`, written through `vo_set_house`)
    // STREETSCAPE_VARYINGS (look.rs `draw_wgsl_with`: explicit per-vertex layout
    // semantics interpolated only with SF_STREETSCAPE_LOOK)
};

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@vertex
fn vs(
    @location(0) pos_in: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @builtin(instance_index) inst: u32,
    @builtin(vertex_index) vidx: u32,
) -> VOut {
    let o = objects[inst];
    var out: VOut;
    var pos = pos_in + copy_offset(o.copy);
// sf:PALACE_LAGOON+
    if ((o.kind & 255u) == 10u && materials[o.material].rough_flatten == -67.0) {
        pos = palace_drift(pos);
    }
// sf:end
    if (SF_SEABED && (o.kind & 255u) == 13u && color.a > 0.0) {
        // Alpha is flex from root to tip. Both current components wrap with the sky clock.
        let phase = dot(pos.xz, vec2<f32>(0.85, 0.54));
        let clock = skyu.wet.w * (6.2831853 / 6.0);
        pos.x += color.a * (0.045 * sin(clock + phase) + 0.020 * sin(clock * 2.0 - phase));
        pos.z += color.a * 0.032 * cos(clock + phase * 0.7);
    }
// sf:ESCALATORS+
    // (`--subway`) a running escalator's step (a deck part tagged ESC_TAG, or a station GLB interior
    // escalator step tagged w = 26) runs along its belt on the sky clock
    let esc_kind = o.kind & 255u;
    if (((esc_kind == 9u || esc_kind == 10u) && abs(normal.w - ESC_TAG) < 0.004)
        || (esc_kind == 4u && abs(normal.w * 127.0 - 26.0) < 0.5)) {
        pos = esc_move(pos, skyu.wet.w);
    }
// sf:end
    if (SF_Z_STABILIZE) {
        let z_kind = o.kind & 255u;
        let z_blend = (o.kind & 256u) != 0u;
        let z_hash = zstab_hash(
            bitcast<u32>(i32(round((o.min.x + o.max.x) * 50.0))),
            bitcast<u32>(i32(round((o.min.y + o.max.y) * 50.0))),
            bitcast<u32>(i32(round((o.min.z + o.max.z) * 50.0))),
            (o.material << 8u) ^ z_kind,
        );
        var z_rank: u32 = 5u;
        var z_slot: u32 = select(1u + (z_hash % 31u), 0u, z_blend);
        if (z_kind == 3u || z_kind == 13u) {
            z_rank = 0u;
            z_slot = z_hash & 31u;
        } else if (z_kind == 1u || z_kind == 10u) {
            z_rank = 1u;
            z_slot = z_hash & 31u;
        } else if (z_kind == 8u) {
            z_rank = 2u;
            z_slot = z_hash & 31u;
        } else if (z_kind == 2u) {
            z_rank = 3u;
            z_slot = 24u + (z_hash & 7u);
        } else if (z_kind == 6u) {
            let sc = u32(round(color.a * 255.0));
            if (sc == SC_PAINT) {
                z_rank = 6u;
                z_slot = z_hash & 31u;
            } else {
                z_rank = 3u;
                if (sc == SC_KERB_TOP) {
                    z_slot = z_hash & 3u;
                } else if (sc == SC_KERB_FACE) {
                    z_slot = 4u + (z_hash & 3u);
                } else if (sc == SC_FOOTWAY || sc == SC_PAD || sc == SC_RAMP) {
                    z_slot = 8u + (z_hash & 3u);
                } else if (sc == SC_VERGE) {
                    z_slot = 14u + (z_hash & 3u);
                } else if (sc == SC_GUTTER) {
                    z_slot = 18u + (z_hash & 3u);
                } else {
                    z_slot = 24u + (z_hash & 7u);
                }
            }
        } else if (z_kind == 7u) {
            z_rank = 6u;
            z_slot = z_hash & 31u;
        } else if (z_kind == 11u || z_kind == 12u) {
            z_rank = 4u;
            z_slot = z_hash & 31u;
        }
        out.clip = zstab_project(pos, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, z_rank, z_slot);
    } else {
        out.clip = frame.view_proj * vec4<f32>(pos, 1.0);
    }
    out.world = pos;
    // Vertex colours are authored as sRGB bytes; light in linear.
    out.color = pow(color.rgb, vec3<f32>(2.2));
    out.normal = normal.xyz;
    out.material = o.material;
    let enclosed = house_bit(o.kind, ENCLOSURE_TRANSFER_BIT) && normal.w < -0.50;
    out.aux = vec2<f32>(color.a * 255.0, select(normal.w, -normal.w, enclosed));
    // (the playable house's varyings, SF_HOUSE: `vo_set_house` below)
    var house_z = select(0.0, 1.0, enclosed);
    var table_fixture = vec4<f32>(0.);
    var table_reverse = vec4<f32>(0.);
    if (house_bit(o.kind, TABLE_LIGHT_BIT) && normal.w < 0. && normal.w > -.5) {
        // Each split mesh normal was metered in Blender. Interpolate physical
        // radiance across the triangle after decoding the four stored channels.
        let cell = vec2<i32>(256,0) + vec2<i32>(round(color.rg*255.));
        let encoded = textureLoad(kit_orm,cell,i32(textureNumLayers(kit_orm))-3,0);
        table_fixture = encoded*encoded/max(1.-encoded*encoded,vec4<f32>(.0001));
        let reverse = textureLoad(kit_orm,cell+vec2<i32>(0,96),i32(textureNumLayers(kit_orm))-3,0);
        table_reverse = reverse*reverse/max(1.-reverse*reverse,vec4<f32>(.0001));
        out.aux.y = 64./127.-normal.w;
        house_z = 2.;
    }
    out.rel = pos - frame.cam_pos.xyz; // cc0
    out.ft = vec2<f32>(0.0);
    let kind = o.kind & 255u;
    if (kind == 6u || kind == 7u || kind == 9u || kind == 10u || kind == 11u) { // 9, 10; 11 a structure's deck and paint
        // Street tints are the JS palette's sRGB hex: decode exactly.
        out.color = srgb_decode(color.rgb);
    }
    if (kind == 12u) {
        // a structure's concrete: its formwork coordinates (metres) in ft,
        // its wear in aux.x (structures.rs `encode_concrete`); the tint is the material's.
        out.ft = sx_decode(color, normal.w);
        out.color = vec3<f32>(1.0);
        out.aux = vec2<f32>(color.a * 255.0, -1.0);
        house_z = 0.0;
    }
    if (SF_HOUSE && kind == 4u && out.aux.y > 0.49) {
        // The house builder stores window and fixture transfer in R and G.
        out.color = color.rgb;
        if (house_bit(o.kind, CUT_COTTON_BIT)) {
            out.ft = vec2<f32>(color.b, color.a);
        } else if ((o.kind & LOCAL_UV_SCAN_BIT) != 0u || house_bit(o.kind, TABLE_BOARD_BIT)) {
            out.ft = clamp(vec2<f32>(color.b, color.a), vec2<f32>(0.001), vec2<f32>(0.999));
        } else if ((o.kind & DOOR_SCAN_BIT) != 0u) {
            out.ft = vec2<f32>(color.a, color.b * 3.1);
        } else if (house_bit(o.kind, FLOOR_REFLECTION_BIT) && abs((look.enclosure_frame*vec4<f32>(pos,1.)).y)<.04) {
            let bytes = round(color.ba * 255.);
            let strip_v = dot(bytes,vec2<f32>(1.,256.))/65535.;
            let row = floor(strip_v*8.);
            let depth = (look.enclosure_frame*vec4<f32>(pos,1.)).z;
            let grain = select(1.,-1.,(u32(row)&1u)!=0u);
            out.ft = vec2<f32>(grain*depth*.5+fract(row*.618034),strip_v);
        } else if (house_bit(o.kind, WAXED_BOARD_BIT)) {
            out.ft = vec2<f32>(color.b * 7.0, color.a * 13.0);
        } else if ((o.kind & FLOOR_SCAN_BIT) != 0u) {
            let strip = floor(color.b * 8.0);
            let grain = select(1.0, -1.0, (u32(strip) & 1u) != 0u);
            out.ft = vec2<f32>(grain * color.a * 6.5 + fract(strip * 0.618034), color.b);
        } else if (color.b > 0.5) {
            let angle = color.a * 6.2831853;
            let axis = vec2<f32>(cos(angle), sin(angle));
            out.ft = vec2<f32>(dot(pos.xz, axis), dot(pos.xz, vec2<f32>(-axis.y, axis.x)));
        }
    }
    if (house_bit(o.kind, FITTED_ROOM_BIT)) {
        out.ft = unpack2x16float(pack4x8unorm(color));
    }
// sf:UV0_MAPS+
    // (`--uv0-maps`, `--supermarket`, `--park-aaa-assets`) a hand-built model's or landmark hero's UV0-mapped material: the colour bytes are its UV0, the tint white.
    if ((kind == 4u || kind == 9u || kind == 10u) && city_uses_uv0(materials[out.material].flags)) {
        out.ft = unpack2x16float(pack4x8unorm(color));
        out.color = vec3<f32>(1.0);
        out.aux.x = 255.0;
    }
// sf:PBR_MAPS+
    if (kind == 4u || kind == 9u || kind == 10u) {
        let parent = materials[out.material];
        let record = u32(max(0., -parent.emissive.w));
        if (record != 0u && materials[record].layer < -1 && materials[record + 1u].emissive.w != 21.) {
            let packed = pack4x8unorm(color);
            if ((packed & 0xfc000000u) == 0x7c000000u) {
                let pair = pbr_uv_pair(packed & 0x03ffffffu);
                out.ft = pair.xy;
                out.material_uv1 = pair.zw;
            } else {
                out.ft = unpack2x16float(packed);
            }
            out.color = vec3f(1.);
            out.aux.x = 255.;
        }
    }
// sf:end
// sf:STATION+
    // (`--subway-art`, eo-app station.rs) the station's Cycles light pass (ST_BAKED_W = 24),
    // moving interior escalator steps (ST_ESC_W = 26), or packed 12-bit UV0 + 8-bit baked luma
    // for high-res station signs & ad lightboxes (ST_SIGN_W = 25).
    if (CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_SPECIAL) {
        let st_w = normal.w * 127.0;
        if (kind == 4u && (abs(st_w - ST_BAKED_W) < 0.5 || abs(st_w - ST_ESC_W) < 0.5)) {
            let e = min(color.rgb, vec3<f32>(0.998));
            out.color = e * e / (vec3<f32>(1.0) - e * e);
        } else if (kind == 4u && abs(st_w - ST_SIGN_W) < 0.5) {
            let cb = vec4<u32>(round(color * 255.0));
            let u12 = cb.r | ((cb.b & 15u) << 8u);
            let v12 = cb.g | ((cb.b >> 4u) << 8u);
            out.ft = vec2<f32>(f32(u12), f32(v12)) / 4095.0;
            let el = min(color.a, 0.998);
            let ll = el * el / (1.0 - el * el);
            out.color = vec3<f32>(ll);
        }
    }
// sf:end
    if (kind == 5u) {
        // Kit building: the vertex alpha byte is the kit palette index (the
        // object's material is the palette's first entry); rgb is the paint.
        out.material = o.material + u32(round(color.a * 255.0));
        // the raw bytes (a kit glass vertex packs its window frame in
        // them, rooms.rs); the paint is decoded per fragment in `shade` (it is
        // one colour per material run, so decoding after interpolation is the same).
        out.color = color.rgb;
        // (stage S1) a lettered sign's (u, v) in its text box ride in r and g:
        // through ft their screen derivatives come with the others in `shade`.
        out.ft = color.rg;
        if (regional_kit_uv(o)) {
            // Indexed draw's vidx already includes base_vertex.
            let pair = fa_weather_recs[vidx >> 1u];
            out.ft = select(pair.xy, pair.zw, (vidx & 1u) != 0u);
        }
        if (JN_ON) {
            out.ft = jn_corner(out.material, out.ft, color.rg);
        }
        // an envelope wall's normal carries the storey count in y
        // and the bay count in w (kit.rs `facade_test_mark`); its own y is 0.
        if ((u32(frame.copy_step.y) & 256u) != 0u && o.lod_role == 4u && abs(normal.y) < 0.95) {
            out.ft = vec2<f32>(normal.w, normal.y) * 127.0;
            out.normal = vec3<f32>(normal.x, 0.0, normal.z);
        }
    }
    out.object = inst;
    vo_set_house(&out, house_z, table_fixture, table_reverse);
    vo_set_streetscape(&out, kind, vidx);
    return out;
}

struct Surface {
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    ao: f32,
    n: vec3<f32>,
    alpha: f32,
    // envMapIntensity class override (look_light's ENV_*), <= 0 none.
    env: i32,
};

// BEGIN OPAQUE FACTORS
// Shared with native flat-model submission. Face orientation and every
// world-space detail layer remain view dependent.
fn factor_normal(raw: vec3f) -> vec3f {
    return normalize(raw);
}

fn factor_surface(m: Material, n: vec3f) -> Surface {
    return Surface(m.base.rgb, m.params.x, m.params.y, 1., n, m.base.a, -1);
}
// Static model uploads store signed curvature separately from the XYZ
// normal. Keep station light/sign/motion tags and house finishes out of
// this path, including when an interpolated tag reaches a different face.
fn flat_factor_curvature(aux: f32) -> bool {
    let tag = round(aux * 127.);
    return tag >= -118. && aux <= 0.49 && (tag < 24. || tag > 26.);
}
fn flat_factor_material(m: Material) -> bool {
    // Factor-only opaque glTF. Layered maps, extension records, vertex
    // tint, transparent or cutout materials always use the camera shader.
    return m.flags == 0u && m.layer == -1 && m.base.a == 1. && m.emissive.w == 0. &&
        all(m.base.rgb >= vec3f(0.)) && all(m.base.rgb <= vec3f(1.)) &&
        all(m.params.xy >= vec2f(0.)) && all(m.params.xy <= vec2f(1.));
}
// END OPAQUE FACTORS

// ---- surfaces: the JS street ground materials -----------------------------
// `installCarriagewayShading` / `installConcreteShading` / `surfaceSetNodes`
// (src/world/streets/street-surface-v2-render.js): palette tint x base fold x
// the scanned set's normalised variance (albedo, roughness, occlusion,
// relief), the asphalt's coarse aggregate tap, the carriageway's macro tone,
// cross fall and gutter silt. Constants (ST_*) are generated from
// eo-street/data/street-material.json (look.rs `street_constants_wgsl`).
const SC_ASPHALT: u32 = 0u;
const SC_GUTTER: u32 = 1u;
const SC_PAD: u32 = 2u;
const SC_KERB_FACE: u32 = 3u;
const SC_KERB_TOP: u32 = 4u;
const SC_FOOTWAY: u32 = 5u;
const SC_RAMP: u32 = 6u;
const SC_PAINT: u32 = 7u;
const SC_VERGE: u32 = 8u;
const SC_EAST_SPAN_ROAD: u32 = 9u;
const SC_CONCRETE_DECK: u32 = 10u;
const SC_SURVEY_SCAN: u32 = 32u;

const ST_HASH_SCALE = vec2<f32>(0.1031, 0.1030);

fn st_hash_fold(q: vec2<f32>) -> f32 {
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn st_hash(p: vec2<f32>) -> f32 {
    return st_hash_fold(fract(p * ST_HASH_SCALE));
}

// Value noise, 0..1.
fn st_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    // The four corners share two x and two y coordinates. Keep the
    // original multiply after the integer offset to preserve hash precision.
    let lo = fract(i * ST_HASH_SCALE);
    let hi = fract((i + vec2<f32>(1.0)) * ST_HASH_SCALE);
    let a = st_hash_fold(lo);
    let b = st_hash_fold(vec2<f32>(hi.x, lo.y));
    let c = st_hash_fold(vec2<f32>(lo.x, hi.y));
    let d = st_hash_fold(hi);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn st_fade(near: f32, far: f32, dist: f32) -> f32 {
    return 1.0 - smoothstep(near, far, dist);
}

struct StTap {
    albedo: vec3<f32>,
    rough: f32,
    ao: f32,
    tn: vec2<f32>,
};

/// The street's gradient scale for every texture read and footprint fade of the
/// street material, its paint and its banks: the TAAU/TSR mip bias (`taau_grad_scale`)
/// with `--no-street-sharp` off, else 1 (only the 2K scans' `st_tap` took it).
fn street_grad_scale() -> f32 {
    var gs = 1.0;
// sf:MIP_BIAS&STREET_SHARP+
    gs = taau_grad_scale();
// sf:end
    return gs;
}

// An object's LOD role: a street tile's near pack (scene.rs `LOD_STREET_NEAR`).
const ST_LOD_STREET_NEAR: u32 = 7u;

// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_SCAN_CRACKS+
// (`--no-street-scan-cracks` off) The carriageway's cracks over the 4K base: the 4K `asphalt_04`
// has none; the 2K scan it replaced (`polyhaven-asphalt-02`, 3 m tile) carries them, the
// darkest, sharpest lines a walker sees ahead. Its albedo alpha holds their coverage (eo-assets
// street_maps.rs `crack_coverage`: a 1.2 cm mask, street_render.rs `SCAN_CRACK_MASK_M` and
// `SCAN_CRACK_RATIO`), so a mip's alpha is the share of a footprint that is crack. Measured
// on the scan's diffuse and NRA maps at the mask's own footprint (8-texel blocks, its mip 3,
// where the far blend below starts, so the far term is what the near read gives there),
// coverage-weighted: the cracks' mean tone over the street material's mean (ST_ASPHALT_MEAN),
// per channel (per texel, mip 0, it is 0.286, 0.293, 0.269),
const ST_CRACK_TONE: vec3<f32> = vec3<f32>(0.368, 0.373, 0.347);
// and their mean roughness and occlusion over its means (ST_ASPHALT_MEAN_ROUGH, _MEAN_AO).
const ST_CRACK_ROUGH: f32 = 1.151;
const ST_CRACK_AO: f32 = 0.898;
// The mask's footprint (m, street_render.rs `SCAN_CRACK_MASK_M`): finer than it a crack's own
// texels are drawn; from twice it on, its mean terms at its share of the pixel.
const ST_CRACK_MASK_M: f32 = 0.012;
// One step of the cooked coverage (eo-assets `CRACK_ALPHA_SPAN`: a full crack is 127 alpha
// steps under 255); half a step or less is no crack.
const ST_CRACK_STEP: f32 = 1.0 / 127.0;

struct StCrack {
    t: StTap,
    cov: f32,
};

// One read of the scan's cracks at `uv` (its tiles) and gradients `gx`, `gy` scaled by `g` (the
// TAAU bias as `st_tap` takes it): their coverage there, and the scan's terms where there is any.
fn st_crack_read(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, g: f32) -> StCrack {
    var o: StCrack;
    let d = textureSampleGrad(street_albedo, street_sampler, uv, 0, gx * g, gy * g);
    // (under the ready gate, the 1 x 1 placeholder: none)
    o.cov = select(clamp((1.0 - d.a) * 255.0 * ST_CRACK_STEP, 0.0, 1.0), 0.0, d.a < 0.5);
    if (o.cov > 0.5 * ST_CRACK_STEP) {
        let m = textureSampleGrad(street_nra, street_sampler, uv, 0, gx * g, gy * g);
        o.t.albedo = d.rgb;
        o.t.rough = m.b;
        o.t.ao = clamp((m.a * 255.0 - 128.0) / 127.0, 0.0, 1.0);
        o.t.tn = m.rg * 2.0 - 1.0;
    }
    return o;
}

// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_SCAN_CRACKS&MIP_BIAS+
// The cracks' gradient scale: the TAAU/TSR mip bias, as the 2K scans' `st_tap` takes it.
fn st_crack_grad_scale() -> f32 {
    return taau_grad_scale();
}
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_SCAN_CRACKS&!MIP_BIAS+
// The cracks' gradient scale (no TAAU/TSR MIP bias compiled in: none).
fn st_crack_grad_scale() -> f32 {
    return 1.0;
}
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_SCAN_CRACKS+
// The scan's cracks over a base tap `f` (the carriageway; `uv`, `gx`, `gy` in the scan's tiles as
// `st_tap` takes them; the street material's means). Read twice, the second turned and offset
// as the base's own second read, switched under the base's slow field (cc0.wgsl
// `cc0_street_asphalt_base`), so the scan's 3 m repeat never lays one crack down a whole block.
// Each read's coverage takes the base's terms toward the crack's: up close its own texels,
// past the mask's footprint its measured mean, so a crack thins with distance by its share of
// the pixel, as in a photograph, and never vanishes at a threshold.
fn st_scan_cracks(f: ptr<function, StTap>, uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, world: vec3<f32>, mean: vec3<f32>, mean_rough: f32, mean_ao: f32) {
    let g = st_crack_grad_scale();
    let far = smoothstep(1.0, 2.0, max(length(gx), length(gy)) * g * ST_ASPHALT_TILE / ST_CRACK_MASK_M);
    let wb = clamp((st_noise(world.xz / CC0_ASPHALT_BASE_FIELD_M + 3.9) - 0.5) * CC0_ASPHALT_BASE_FIELD_GAIN + 0.5, 0.0, 1.0);
    for (var i = 0; i < 2; i++) {
        let second = i == 1;
        let w = select(1.0 - wb, wb, second);
        if (w <= 0.5 * ST_CRACK_STEP) {
            continue;
        }
        let r = st_crack_read(select(uv, cc0_turn(uv) + 0.37, second), select(gx, cc0_turn(gx), second), select(gy, cc0_turn(gy), second), g);
        let k = w * r.cov;
        if (k <= 0.5 * ST_CRACK_STEP) {
            continue;
        }
        let tn = select(r.t.tn, cc0_unturn_tn(r.t.tn), second);
        (*f).albedo = mix((*f).albedo, mix(r.t.albedo, ST_CRACK_TONE * mean, far), k);
        (*f).rough = mix((*f).rough, mix(r.t.rough, ST_CRACK_ROUGH * mean_rough, far), k);
        (*f).ao = mix((*f).ao, mix(r.t.ao, ST_CRACK_AO * mean_ao, far), k);
        (*f).tn = mix((*f).tn, tn * (1.0 - far), k);
    }
}
// sf:end

fn st_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> StTap {
    var t: StTap;
// sf:MIP_BIAS-
    let d = textureSampleGrad(street_albedo, street_sampler, uv, layer, gx, gy);
    let m = textureSampleGrad(street_nra, street_sampler, uv, layer, gx, gy);
// sf:end
// sf:MIP_BIAS+
    let gs = taau_grad_scale();
    let d = textureSampleGrad(street_albedo, street_sampler, uv, layer, gx * gs, gy * gs);
    let m = textureSampleGrad(street_nra, street_sampler, uv, layer, gx * gs, gy * gs);
// sf:end
    t.albedo = d.rgb;
    t.rough = m.b;
    t.ao = clamp((m.a * 255.0 - 128.0) / 127.0, 0.0, 1.0);
    t.tn = m.rg * 2.0 - 1.0;
    // The JS READY GATE: until the scans are bound (1 x 1 transparent
    // placeholder) every term is identity and the surface is its flat tint.
    if (d.a < 0.5) {
        t.albedo = select(ST_ASPHALT_MEAN, ST_CONCRETE_MEAN, layer == 1);
        t.rough = select(ST_ASPHALT_MEAN_ROUGH, ST_CONCRETE_MEAN_ROUGH, layer == 1);
        t.ao = 1.0;
        t.tn = vec2<f32>(0.0);
    }
    return t;
}

// Box-filter a periodic wire without turning subpixel strands into a solid
// sheet. The integral over any whole number of periods is the wire fraction.
fn lm_wire_coverage(coordinate: f32, footprint: f32, fraction: f32) -> f32 {
    let w = max(footprint, 1e-4);
    let x = vec2<f32>(coordinate-0.5*w, coordinate+0.5*w) + 0.5*fraction;
    let integral = floor(x)*fraction + min(fract(x),vec2<f32>(fraction));
    return clamp((integral.y-integral.x)/w, 0., 1.);
}

// A surveyed NAIP band in the city plan. Explicit gradients keep the image
// stable under flight, including across mesh and terrain-LOD boundaries.
fn marin_image(base: vec3<f32>, band: vec4<f32>, row: f32, p: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec3<f32> {
    let uv = (p - band.xy) / band.zw;
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) { return base; }
    let k = vec2<f32>(1.0, 0.5) / band.zw;
    let image = textureSampleGrad(street_albedo, street_sampler, vec2<f32>(uv.x, row + uv.y * 0.5), 2, dx * k, dy * k);
    return mix(base, image.rgb, image.a);
}

// The clean aggregate scan shared by the steel bridge wearing courses.
fn bridge_asphalt_scan(p: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> StTap {
    if (!cc0_on(CC0_RUN_STREET)) {
        return st_tap(p / ST_ASPHALT_TILE, gx / ST_ASPHALT_TILE, gy / ST_ASPHALT_TILE, 0);
    }
    let layer = CC0_L_CLEAN_ASPHALT;
    let scale = cc0_linv(layer);
    let clean = cc0_tap(p * scale, gx * scale, gy * scale, layer);
    var t: StTap;
    t.albedo = clean.alb.rgb * ST_ASPHALT_MEAN / max(cc0_lmean(layer).rgb, vec3<f32>(1e-3));
    t.rough = clean.rough * ST_ASPHALT_MEAN_ROUGH / max(cc0_lmisc(layer).x, 0.05);
    t.tn = vec2<f32>(clean.n.x, -clean.n.y);
    t.ao = clean.ao;
    return t;
}

// The two-inch epoxy asphalt covers the steel deck continuously. The MTC
// deck photographs show exposed aggregate and local wear. The two North
// Approach expansion joints are identified in the District's Phase 1 survey.
// The width and pattern of abrasion around each joint are an estimate.
fn lm_gate_pavement(p: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>) -> StTap {
    let inv = 1. / ST_ASPHALT_TILE;
    if (!LM_GG_COURSE || !cc0_on(CC0_RUN_STREET)) {
        return st_tap(p * inv, gx * inv, gy * inv, 0);
    }
    var t = bridge_asphalt_scan(p, gx, gy);
    let c = dot(p - LM_GG_ORIGIN, LM_GG_AXIS);
    let ends = abs(vec2<f32>(c) - LM_GG_JOINTS);
    let nearest = min(ends.x, ends.y) * inv;
    if (nearest < 1.) {
        let wear = (1. - smoothstep(0., 1., nearest)) * st_noise(p * inv);
        let worn = st_tap(p * inv, gx * inv, gy * inv, 0);
        t.albedo = mix(t.albedo, worn.albedo, wear);
        t.rough = mix(t.rough, worn.rough, wear);
        t.tn = mix(t.tn, worn.tn, wear);
        t.ao = mix(t.ao, worn.ao, wear);
    }
    return t;
}

// (`--deck-wear`, surface_wear.rs) A bridge deck as a road in use. The strength
// is here so the lab can overlay it (0: the deck as before). Every width is
// filtered by the pixel's footprint across and along the deck.
const LM_DW_K: f32 = 1.0;
// The raised ceramic dots on the Golden Gate's lane dividers, over their worn
// paint (0: none, the lab's overlay). INFERRED from a photograph off a tower:
// a dot each 0.9 m, 12 cm across.
const LM_DW_DOTS: f32 = 1.0;
// How much further the wear is pushed so it reads from the drive's height and
// through its motion blur: lanes of different age, resurfaced lengths, darker
// drip lines and paler wheel paths (0: the quieter deck, the lab's overlay).
const LM_DW_BOLD: f32 = 1.0;
// Aged asphalt's linear albedo, weathered grey (a new course is about 0.05).
const LM_DW_ASPHALT: vec3<f32> = vec3<f32>(0.128, 0.122, 0.114);

// The share of a pixel `f` wide at `x` that a band `hw` either side of 0 covers.
fn lm_dw_band(x: f32, f: f32, hw: f32) -> f32 {
    let ff = max(f, 1e-4);
    return clamp((min(x + 0.5 * ff, hw) - max(x - 0.5 * ff, -hw)) / ff, 0.0, 1.0);
}

// Tone that no two stretches share: a long wander, a short one and the grain.
fn lm_dw_mottle(along: f32, across: f32, fa: f32, fl: f32) -> f32 {
    let broad = lm_noise(vec3<f32>(along / 31.0, across / 2.6, 3.0));
    let short = lm_noise(vec3<f32>(along / 3.7, across / 0.9, 11.0)) * lm_fade(max(fa, fl * 0.25), 0.9);
    let grain = lm_noise(vec3<f32>(along / 0.11, across / 0.09, 27.0)) * lm_fade(max(fa, fl), 0.11);
    return 1.0 + 0.16 * broad + 0.10 * short + 0.22 * grain;
}

// Sealed cracks, repair patches and their tar borders over `alb`; `id` a lane.
fn lm_dw_repairs(alb: vec3<f32>, along: f32, across: f32, offset: f32, id: f32, fa: f32, fl: f32) -> vec3<f32> {
    var c = alb;
    let tar = vec3<f32>(0.032, 0.031, 0.030);
    // a transverse crack, sealed, somewhere in most 9 m of a lane.
    let k = floor(along / 9.0);
    if (lm_cell_hash(vec3<f32>(k, id, 5.0)) < 0.6) {
        let at = (k + 0.15 + 0.7 * lm_cell_hash(vec3<f32>(k, id, 9.0))) * 9.0 + 0.22 * lm_noise(vec3<f32>(across * 1.9, k, id));
        c = mix(c, tar, 0.85 * lm_dw_band(along - at, fl, 0.028));
    }
    // a repair: a sharp-edged rectangle, fresher and darker or old and pale.
    let pk = floor(along / 26.0);
    if (lm_cell_hash(vec3<f32>(pk, id, 41.0)) < 0.22) {
        let h = lm_cell_hash(vec3<f32>(pk, id, 43.0));
        let len = 2.0 + 9.0 * lm_cell_hash(vec3<f32>(pk, id, 47.0));
        let mid = pk * 26.0 + 6.0 + 12.0 * h;
        let hw = 0.45 + 1.0 * lm_cell_hash(vec3<f32>(pk, id, 53.0));
        let inside = lm_dw_band(along - mid, fl, 0.5 * len) * lm_dw_band(offset, fa, hw);
        let core = lm_dw_band(along - mid, fl, 0.5 * len - 0.07) * lm_dw_band(offset, fa, hw - 0.07);
        c = mix(c, c * select(1.28, 0.62, h < 0.6), inside);
        c = mix(c, tar, 0.6 * clamp(inside - core, 0.0, 1.0));
    }
    return c;
}

// The deck under `world`: the roadway, its lane paint and its footway, told
// apart by the colours the deck was built with.
fn lm_deck_wear(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, colour: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) -> bool {
    let road = distance(colour, LM_GG_PAVEMENT) < 0.0001;
    let paint = distance(colour, LM_GG_WHITE) < 0.0001 || distance(colour, LM_GG_STRIPE) < 0.0001;
    let walk = distance(colour, LM_GG_WALK) < 0.0001;
    if (!(road || paint || walk)) {
        return false;
    }
    let ax = LM_GG_AXIS;
    let side = vec2<f32>(-ax.y, ax.x);
    let rel = world.xz - LM_GG_ORIGIN;
    let along = dot(rel, ax);
    let across = dot(rel, side) - lm_gg_offset(along);
    let fa = abs(dot(dpx.xz, side)) + abs(dot(dpy.xz, side));
    let fl = abs(dot(dpx.xz, ax)) + abs(dot(dpy.xz, ax));
    var alb = (*s).albedo;
    var rough = (*s).rough;
    if (road) {
        let scan = bridge_asphalt_scan(world.xz, dpx.xz, dpy.xz);
        let grain = clamp(scan.albedo / ST_ASPHALT_MEAN, vec3<f32>(0.6), vec3<f32>(1.5));
        let inner = abs(across) - LM_DW_EDGE;
        let lane = floor(inner / LM_DW_LANE);
        let id = lane + select(8.0, 0.0, across < 0.0);
        let offset = (fract(inner / LM_DW_LANE) - 0.5) * LM_DW_LANE + 0.14 * lm_noise(vec3<f32>(along / 19.0, id, 1.0));
        alb = LM_DW_ASPHALT * grain * lm_dw_mottle(along, across, fa, fl);
        // each lane was paved on its own day.
        alb = alb * (0.90 + 0.20 * lm_cell_hash(vec3<f32>(floor((along + 37.0 * id) / 140.0), id, 2.0)));
        rough = 0.86;
        // the wheel paths: the stone polished bare, lighter, a little glossier.
        let wheel = lm_dw_band(abs(offset) - 0.86, fa, 0.34) * (0.65 + 0.35 * lm_noise(vec3<f32>(along / 8.0, id, 4.0)));
        alb = alb * (1.0 + 0.30 * wheel);
        rough = rough - 0.22 * wheel;
        // the drip line between them: oil and rubber, pooled where traffic waits.
        let drip = lm_dw_band(offset, fa, 0.34) * clamp(0.6 + 0.7 * lm_noise(vec3<f32>(along / 7.0, id, 8.0)), 0.0, 1.0);
        let spot = lm_ss(0.45, 0.8, lm_noise(vec3<f32>(along / 0.55, offset / 0.28, id))) * lm_fade(max(fa, fl), 0.4) * lm_dw_band(offset, fa, 0.55);
        alb = alb * (1.0 - 0.36 * drip) * (1.0 - 0.45 * spot);
        rough = rough - 0.20 * spot;
        // each lane its own age, and lengths of it cut out and laid again.
        alb = alb * (1.0 + LM_DW_BOLD * 0.44 * (lm_cell_hash(vec3<f32>(id, 71.0, 3.0)) - 0.5));
        alb = alb * (1.0 + LM_DW_BOLD * (0.18 * wheel - 0.30 * drip));
        let rk = floor((along + 23.0 * id) / 48.0);
        if (lm_cell_hash(vec3<f32>(rk, id, 61.0)) < 0.36) {
            let half_len = 4.0 + 16.0 * lm_cell_hash(vec3<f32>(rk, id, 63.0));
            let u = (along + 23.0 * id) - (rk + 0.5) * 48.0;
            let strip = lm_dw_band(u, fl, half_len) * lm_dw_band(offset, fa, 0.5 * LM_DW_LANE - 0.12);
            let new_mix = select(1.55, 0.52, lm_cell_hash(vec3<f32>(rk, id, 67.0)) < 0.6);
            let edge = strip - lm_dw_band(u, fl, half_len - 0.12) * lm_dw_band(offset, fa, 0.5 * LM_DW_LANE - 0.24);
            alb = alb * mix(1.0, new_mix, LM_DW_BOLD * strip);
            alb = mix(alb, vec3<f32>(0.032, 0.031, 0.030), LM_DW_BOLD * 0.7 * clamp(edge, 0.0, 1.0));
        }
        // the paving seam beside the lane line.
        let seam = abs(offset) - 0.5 * LM_DW_LANE + 0.16 + 0.04 * lm_noise(vec3<f32>(along / 2.5, id, 6.0));
        alb = mix(alb, vec3<f32>(0.035, 0.034, 0.033), 0.7 * lm_dw_band(seam, fa, 0.02));
        alb = lm_dw_repairs(alb, along, across, offset, id, fa, fl);
        // the deck panels' joints, straight across every lane (INFERRED: 50 ft apart,
        // from a photograph off a tower).
        alb = mix(alb, vec3<f32>(0.04, 0.038, 0.036), 0.6 * lm_dw_band((fract(along / 15.24) - 0.5) * 15.24, fl, 0.045));
        (*s).n = normalize(n + vec3<f32>(scan.tn.x, 0.0, scan.tn.y) * ST_ASPHALT_NORMAL);
        (*s).metal = 0.0;
        (*s).env = ENV_ASPHALT;
    } else if (paint) {
        // worn and chipped, but a lane line a driver still reads: at most two
        // fifths of it gone to the asphalt.
        let fine = lm_ss(-0.2, 0.55, lm_noise(vec3<f32>(world.x / 0.14, world.z / 0.14, 9.0)));
        let patchy = 0.5 + 0.5 * lm_noise(vec3<f32>(along / 6.0, across / 1.3, 13.0));
        let gone = clamp(0.05 + 0.38 * patchy * mix(0.55, fine, lm_fade(max(fa, fl), 0.14)), 0.0, 0.40);
        alb = mix((*s).albedo * 0.90, LM_DW_ASPHALT, gone);
        rough = 0.72;
        // the lane dividers carry their raised ceramic dots over the paint.
        let k = (abs(across) - LM_DW_EDGE) / LM_DW_LANE;
        if (LM_DW_DOTS > 0.5 && distance(colour, LM_GG_WHITE) < 0.0001 && abs(k - round(k)) * LM_DW_LANE < 0.4 && round(k) >= 1.0 && round(k) <= 2.0) {
            let dot_at = lm_dw_band((fract(along / 0.9) - 0.5) * 0.9, fl, 0.06);
            alb = mix(alb, (*s).albedo, dot_at);
            rough = mix(rough, 0.45, dot_at);
        }
    } else {
        // the footway: scored every 3 m, blotched, dark along its edges.
        alb = (*s).albedo * lm_dw_mottle(along, across, fa, fl);
        let joint = lm_dw_band((fract(along / 3.05) - 0.5) * 3.05, fl, 0.012);
        let stain = lm_ss(0.25, 0.8, lm_noise(vec3<f32>(along / 1.6, across / 0.7, 17.0)));
        let gum = lm_ss(0.62, 0.78, lm_noise(vec3<f32>(world.x / 0.09, world.z / 0.09, 23.0))) * lm_fade(max(fa, fl), 0.09);
        alb = alb * (1.0 - 0.55 * joint) * (1.0 - 0.28 * stain) * (1.0 - 0.55 * gum);
        rough = 0.88;
    }
    (*s).albedo = clamp(mix((*s).albedo, alb, LM_DW_K), vec3<f32>(0.03), vec3<f32>(0.85));
    (*s).rough = clamp(mix((*s).rough, rough, LM_DW_K), 0.3, 0.98);
    return road || paint;
}

// The continuous aggregate overlay on the elevated concrete roadways.
fn bridge_polyester_concrete(s: ptr<function, Surface>, p: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, n: vec3<f32>) {
    let scan = st_tap(p / ST_CONCRETE_TILE, gx / ST_CONCRETE_TILE, gy / ST_CONCRETE_TILE, 1);
    let grain = clamp(scan.albedo / ST_CONCRETE_MEAN, vec3<f32>(ST_CONCRETE_ALBEDO_CLAMP.x), vec3<f32>(ST_CONCRETE_ALBEDO_CLAMP.y));
    (*s).albedo = ST_CONCRETE_BASE * mix(vec3<f32>(1.), grain, ST_CONCRETE_CONTRAST);
    (*s).rough = clamp(ST_CONCRETE_ROUGHNESS * scan.rough / ST_CONCRETE_MEAN_ROUGH, 0., 1.);
    (*s).n = normalize(n + vec3<f32>(scan.tn.x, 0., scan.tn.y) * ST_CONCRETE_NORMAL);
    (*s).metal = 0.;
    (*s).env = ENV_SIDEWALK;
}

fn east_span_course(in: VOut, n: vec3<f32>, gx: vec2<f32>, gy: vec2<f32>, concrete: bool) -> Surface {
    var s: Surface;
    s.alpha = 1.;
    s.ao = 1.;
    if (concrete) {
        bridge_polyester_concrete(&s, in.world.xz, gx, gy, n);
    } else {
        let f = bridge_asphalt_scan(in.world.xz, gx, gy);
        let grain = clamp(f.albedo / ST_ASPHALT_MEAN, vec3<f32>(ST_ASPHALT_ALBEDO_CLAMP.x), vec3<f32>(ST_ASPHALT_ALBEDO_CLAMP.y));
        s.albedo = CC0_ASPHALT_TINT * CC0_ASPHALT_ALBEDO * mix(vec3<f32>(1.), grain, ST_ASPHALT_CONTRAST);
        s.rough = clamp(ST_ASPHALT_ROUGHNESS * f.rough / ST_ASPHALT_MEAN_ROUGH, 0., 1.);
        s.n = normalize(n + vec3<f32>(f.tn.x, 0., f.tn.y) * ST_ASPHALT_NORMAL);
        s.metal = 0.;
        s.env = ENV_ASPHALT;
    }
    // Both parallel roadways are directly exposed to the weather.
    sky_wet_street(&s, in.world, n, in.aux.y * 6.35, !concrete);
    return s;
}

// A surveyed slab plaza's footway paving (landmarks.rs `PLAZA_SLAB_W0`): the
// normal's w is `PLAZA_SLAB_W0 + record` (its index in eo-landmarks
// plaza-surveys.json), where the other paving has -127 and the street a kerb
// distance (0..127). Its record (cc0.wgsl `cc0_plaza_slabs`), or -1.
const PLAZA_SLAB_W0: f32 = -126.0;
fn plaza_slab_record(aux_y: f32, cls: u32, kind: u32) -> i32 {
    let w = round(aux_y * 127.0);
    if (kind != 6u || cls != SC_FOOTWAY || w < PLAZA_SLAB_W0 || w >= PLAZA_SLAB_W0 + f32(PLAZA_SLAB_RECORDS)) {
        return -1;
    }
    return i32(w - PLAZA_SLAB_W0);
}

// sf:TURF&NATURAL_GRASS+
// The mapped tone determines where blades grow (lawn_blades::vertex_lawn_weight).
// Keep the scans' luminance, directional relief and ambient occlusion as the
// short canopy gives way to the ground. Surveyed paths are applied afterwards.
fn natural_grass_ground(s: ptr<function, Surface>, p: vec2<f32>, tone: vec3<f32>, ny: f32, canopy: f32, footprint: f32) {
    let min_slope = select(0.68, 0.42, LB_LAWN_PHOTOREAL);
    let min_cover = select(0.36, 0.18, LB_LAWN_PHOTOREAL);
    let cover = smoothstep(min_cover - 0.08, min_cover + 0.24, nt_turf_weight(tone).x);
    let mask = cover * smoothstep(min_slope - 0.06, min_slope + 0.08, ny) * (1.0 - smoothstep(0.37, 0.78, canopy));
    if (mask <= 0.0) { return; }

    let g = grass_field_filtered(p, footprint);
    let base = (*s).albedo;
    let lum = dot(base, CC0_LUMA);
    // Pull bright green toward muted olive while retaining variations from
    // irrigation, straw and the aerial observation. Shade affects growth only.
    let olive = vec3<f32>(0.76, 1.0, 0.32);
    let grass = mix(base, olive * (lum / dot(olive, CC0_LUMA)), 0.52) * grass_tint(g);
    let exposure = clamp(g.soil + 0.16 * g.wear, 0.0, 1.0);
    let litter = vec3<f32>(1.28, 0.92, 0.55) * lum;
    var soil = mix(vec3<f32>(1.22, 0.87, 0.53), vec3<f32>(0.91, 0.66, 0.42), g.moisture) * lum;
    var hay = litter;
// sf:end
// sf:TURF&NATURAL_GRASS&LAWN_PHOTOREAL+
    // The close turf pass has already fetched these scans.
    if (lawn_loam_sample.w > 0.0) {
        let detail = 0.54 * (1.0 - smoothstep(0.013, 0.12, footprint));
        soil *= mix(vec3<f32>(1.0), clamp(lawn_loam_sample.rgb, vec3<f32>(0.4), vec3<f32>(1.65)), detail);
        hay *= mix(vec3<f32>(1.0), clamp(lawn_fibre_sample.rgb, vec3<f32>(0.4), vec3<f32>(1.65)), detail);
    }
// sf:end
// sf:TURF&NATURAL_GRASS+
    let worn = mix(grass, hay, 0.44 * g.wear);
    (*s).albedo = mix(base, mix(worn, soil, exposure), mask);
    (*s).rough = mix((*s).rough, 0.91 - 0.12 * g.moisture, mask * exposure);
    let lay = 0.066 * (2.0 * g.mow - 1.0) * mask * (1.0 - g.wear);
    (*s).n = normalize((*s).n + vec3<f32>(g.grain.x, 0.0, g.grain.y) * lay);
}
// sf:end
// sf:TURF&CLUMP_SWARD+
// (`--clump-sward`) Unified ground turf material sharing the exact ecological field,
// sun-baked olive/straw/soil palette, and clump heightfield of the near 3D blades so
// near tufts dissolve seamlessly into non-tiling mid- and far-field park lawns.
fn cs_apply_ground(
    s: ptr<function, Surface>,
    world: vec3<f32>,
    n: vec3<f32>,
    tone: vec3<f32>,
    canopy: f32,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    is_park: bool,
    pre_lw: f32,
) {
    let lawn_w = select(pre_lw, max(pre_lw, nt_turf_weight((*s).albedo).x), is_park);
    let has_pbr4k = CC0_L_CLUMP_SWARD_LUSH >= 0 && CC0_L_CLUMP_SWARD_WORN >= 0 && cc0_on(CC0_RUN_GROUND);
    let has_mulch4k = CC0_L_CLUMP_SWARD_MULCH >= 0 && cc0_on(CC0_RUN_GROUND);
    let cover = smoothstep(0.14, 0.44, lawn_w);
    let slope_k = smoothstep(0.40, 0.74, n.y);
    // Keep clump-sward shading active all the way under park tree canopies so grass under
    // and around near/far trees never drops back to flat untoned base terrain green.
    let can_k = select(
        1.0 - smoothstep(0.45, 0.85, canopy),
        1.0,
        has_pbr4k && is_park,
    );
    let mask = max(cover, select(0.0, smoothstep(0.14, 0.44, canopy), has_mulch4k && is_park)) * slope_k * can_k;
    if (mask <= 0.002) {
        return;
    }

    let p = world.xz;
    let fw = max(length(dpx.xz), length(dpy.xz));
    let f = cs_field_filtered(p, fw);
    let dist = distance(frame.cam_pos.xyz, world);

    // Location-driven American park ground composition:
    // - Open healthy park lawns: 4K patchy lush olive-green turf + broadleaf weeds + small soil gaps.
    // - Trampled, sun-baked, or sparse zones: 4K patchy worn turf revealing gritty sandy-loam earth.
    // - Under tree canopies & vegetation margins: 4K shredded redwood bark mulch / wood chips.
    var col = vec3<f32>(0.0);
    var scan_ao = 1.0;
    var scan_rough = 0.86;
    var mulch_w = 0.0;
    var self_cover = 1.0;
    let worn_w = cs_worn_weight(f);

    if (has_pbr4k) {
        let t_lush = cc0_clump_sward_tap(world, dpx, dpy, CC0_L_CLUMP_SWARD_LUSH, CS_PBR_TILE_M, 0.0);
        // Three-substrate mip-invariant exposure calibration (live olive grass, sunlit yellowish
        // dry grass, and neutral dusty bare dirt) shared bit-for-bit with `lawn_blades_cull.wgsl`.
        let far_mip = smoothstep(0.012, 0.075, fw);
        let vig_tint = mix(vec3<f32>(1.03, 0.99, 0.95), vec3<f32>(0.92, 1.04, 0.96), f.moisture);
        let mow_k = 0.97 + 0.06 * f.mow;
        let lush_cls = cs_classify_pbr(t_lush.alb.rgb, t_lush.rough);
        var p_alb = cs_calibrate_pbr(t_lush.alb.rgb, lush_cls, false, far_mip, vig_tint, worn_w) * mow_k;
        var p_n = t_lush.n;
        var p_rough = t_lush.rough;
        var p_ao = t_lush.ao;
        self_cover = lush_cls.grass_cover;

        if (worn_w > 0.02) {
            let t_worn = cc0_clump_sward_tap(world, dpx, dpy, CC0_L_CLUMP_SWARD_WORN, CS_PBR_TILE_M, 1.7);
            let worn_cls = cs_classify_pbr(t_worn.alb.rgb, t_worn.rough);
            let w_alb = cs_calibrate_pbr(t_worn.alb.rgb, worn_cls, true, far_mip, vig_tint, worn_w);
            p_alb = mix(p_alb, w_alb, worn_w);
            p_n = mix(p_n, t_worn.n, worn_w);
            p_rough = mix(p_rough, t_worn.rough, worn_w);
            p_ao = mix(p_ao, t_worn.ao, worn_w);
            self_cover = mix(self_cover, worn_cls.grass_cover, worn_w);
        }

        // Organic tree-canopy ground transition (near AND far):
        // - Drip-line canopy edge (`canopy = 0.06..0.55`): deeper cool-moist shade-adapted grass
        //   harmonized with the dark tree canopies overhead (zero bright pastel grass halos!).
        // - Inner trunk & grove bed (`canopy > 0.34`): dark weathered redwood bark mulch & fallen
        //   leaf litter grounding trunks organically into the park floor.
        let drip_shade = smoothstep(0.05, 0.48, canopy);
        p_alb = p_alb * mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.84, 0.85), drip_shade * 0.85);
        if (has_mulch4k) {
            let can_mulch = smoothstep(0.28, 0.68, canopy + 0.14 * (f.thin - 0.30) + 0.12 * (1.0 - f.clump));
            let bed_edge = select(0.0, smoothstep(0.14, 0.42, canopy) * (1.0 - cover * 0.72), is_park);
            mulch_w = clamp(max(can_mulch, bed_edge), 0.0, 0.94);
            if (mulch_w > 0.01) {
                let t_mulch = cc0_clump_sward_tap(world, dpx, dpy, CC0_L_CLUMP_SWARD_MULCH, 1.9, 3.3);
                // Cool-dark weathered California bark mulch & leaf litter (never bright orange-brown).
                let m_alb = t_mulch.alb.rgb * vec3<f32>(0.36, 0.38, 0.42);
                p_alb = mix(p_alb, m_alb, mulch_w);
                p_n = mix(p_n, t_mulch.n, mulch_w);
                p_rough = mix(p_rough, max(t_mulch.rough, 0.92), mulch_w);
                p_ao = mix(p_ao, t_mulch.ao, mulch_w);
            }
        }

        // Seamless near-to-far exposure & granular hillside detail (`14..240 m`):
        // - `far_depth_match` absorbs the 3D-blade root-cavity drop past 20 m so near and far
        //   lawns match within ~3% luminance across both irrigated meadows and sunlit slopes.
        // - `cs_far_turf_detail` injects crisp footprint-filtered sub-meter tuft grain + organic
        //   cool-green/sun-cured patch dappling + macro normal relief so distant grass and turf
        //   around/behind far trees stays tactile and photographic (never smooth airbrushed paint).
        let far_d_w = smoothstep(10.0, 28.0, dist);
        let fw_horiz = min(length(dpx.xz), length(dpy.xz));
        let far_det = cs_far_turf_detail(p, fw_horiz, f);
        let far_hue_tint = mix(vec3<f32>(0.85, 1.06, 0.92), vec3<f32>(1.14, 1.02, 0.85), far_det.y * 0.5 + 0.5);
        let far_mac = mix(0.93, 1.07, f.moisture)
            * mix(1.0, far_det.x, far_d_w * (1.0 - mulch_w * 0.65))
            * mix(1.0, 0.82, smoothstep(14.0, 30.0, dist) * (1.0 - f.bare * 0.72) * (1.0 - mulch_w));
        col = p_alb * far_mac * mix(vec3<f32>(1.0), far_hue_tint, far_d_w * (1.0 - mulch_w) * 0.72);
        scan_ao = clamp(p_ao, 0.26, 1.02);
        // Wide per-substrate roughness contrast (0.44-0.66 satin live tufts vs 0.94-0.97 matte dirt/mulch).
        scan_rough = clamp(0.78 + (p_rough - 0.78) * 1.45, 0.44, 0.97);
        let fr = fa_frame(n);
        let n_boost = mix(1.42, 1.0, smoothstep(4.0, 22.0, dist));
        let far_nt = far_det.zw * (0.95 * far_d_w * (1.0 - smoothstep(180.0, 340.0, dist)) * (1.0 - mulch_w * 0.5));
        let tn = clamp(p_n * n_boost * (1.0 - smoothstep(180.0, 340.0, dist)) + far_nt, vec2<f32>(-0.92), vec2<f32>(0.92));
        let z = sqrt(max(0.0, 1.0 - dot(tn, tn)));
        let n_scan = normalize(fr.t * tn.x + fr.b * tn.y + n * z);
        (*s).n = normalize(mix((*s).n, n_scan, mask * 0.94));
    } else {
        // Fallback when CC0 arrays are off: procedural field + existing scan detail.
        var scan_det = 1.0;
        var soil_grain = 0.5;
        if (is_park && cc0_on(CC0_RUN_GROUND)) {
            let tap = cc0_grass_cascade(world, dpx, dpy, CC0_L_LEAFY_GRASS, 0.0);
            scan_det = clamp(dot(tap.alb.rgb, CC0_LUMA), 0.56, 1.48);
            scan_ao = clamp(tap.ao, 0.76, 1.05);
            scan_rough = clamp(tap.rough, 0.76, 0.98);
            let fr = fa_frame(n);
            let tn = tap.n * (1.0 - smoothstep(220.0, 380.0, dist));
            let z = sqrt(max(0.0, 1.0 - dot(tn, tn)));
            let n_scan = normalize(fr.t * tn.x + fr.b * tn.y + n * z);
            (*s).n = normalize(mix((*s).n, n_scan, mask * 0.72));
        } else {
            let cur_l = dot((*s).albedo, CC0_LUMA);
            let base_l = max(dot(tone, CC0_LUMA), 0.025);
            scan_det = clamp(cur_l / base_l, 0.56, 1.48);
            scan_ao = clamp((*s).ao, 0.76, 1.02);
            scan_rough = clamp((*s).rough, 0.76, 0.98);
        }
        soil_grain = clamp(0.5 + (scan_det - 1.0) * 0.55, 0.0, 1.0);
        col = cs_canopy_albedo(f, soil_grain) * mix(1.0, scan_det, mix(0.58, 0.42, smoothstep(8.0, 90.0, dist)));
    }

    // Close-range floor beneath 3D blades (0..14.5 m): with 4K patchy PBR, keep the real scanned
    // soil/thatch/mulch texture sharp and only add subtle root-bed shadow depth in clump crevices.
    let close_k = (1.0 - smoothstep(4.5, 14.5, dist)) * smoothstep(0.55, 0.85, n.y);
    let crev = 1.0 - f.clump;
    if (!has_pbr4k && close_k > 0.005) {
        let mossy_base = mix(cs_live_albedo(f) * 0.56, cs_thatch_albedo(0.5), 0.60);
        let floor_soil = cs_soil_albedo(f.moisture, 0.5);
        let floor_bed = mix(mossy_base, floor_soil, clamp(0.08 + 0.74 * f.bare + 0.24 * f.thin, 0.0, 0.94));
        let floor_w = close_k * clamp(0.28 + 0.44 * crev + 0.24 * f.thin + 0.34 * f.bare, 0.0, 0.86);
        col = mix(col, floor_bed, floor_w);
    }

    // Directional micro-clump self-shadowing, sunlit grazing scatter, and shaded canopy multi-scatter:
    // - In direct sun (`sh_vis > 0`), carve crisp directional inter-clump shadow crevices directly
    //   into `col` since `s.ao` attenuates indirect sky ambient only.
    // - In cloud/tree shadow (`sh_vis == 0`), lift grazing grass reflectance smoothly (~1.45x)
    //   for realistic canopy multi-bounce sky scatter (~1.6-1.9 stops below sun).
    let sun_l = look.key_dir.xyz;
    let v = normalize(frame.cam_pos.xyz - world);
    var sh_vis = 0.0;
    if (sun_l.y > 0.03) {
        sh_vis = lk_shadow_tent(world, n) * sky_cloud_transmittance(world);
    }
    var micro_sh = 1.0;
    let sh_k = (1.0 - smoothstep(0.035, 0.24, fw)) * (1.0 - f.bare * 0.65) * (1.0 - mulch_w * 0.50);
    if (sh_vis > 0.01) {
        // 1. Crisp zero-mean 4K PBR cavity contrast in direct sun: deep dark root crevices (`0.18`)
        //    paired with sunlit tufts (`1.30`) centered on mip mean (`scan_ao ~0.74`) and fading
        //    cleanly to `1.0` past 14..38 m so near-to-far exposure never drifts upward.
        let ao_dev = (scan_ao - 0.74) * 2.35;
        let pbr_cav = select(1.0, clamp(1.0 + ao_dev, 0.18, 1.30), has_pbr4k);
        var occ = 0.0;
        var sun_crev = 0.0;
        var cast_sh = 1.0;
        let s_xz = sun_l.xz;
        let s_dir = select(vec2<f32>(1.0, 0.0), normalize(s_xz), length(s_xz) > 1e-4);
        if (sh_k > 0.01) {
            let h0 = cs_clump_height(p);
            let h_sun = cs_clump_height(p + s_dir * 0.095);
            occ = clamp(max(h_sun - h0, 0.0) * 2.15, 0.0, 0.48);
            sun_crev = (1.0 - smoothstep(0.05, 0.72, f.clump)) * select(0.38, 0.24, has_pbr4k) * close_k;
        }
        // 2. Fast sun-aligned grass-clump & weed cast shadows onto adjacent bare dirt/thatch:
        //    gated strictly to exposed dirt/gap pixels (`self_cover < 0.74`) within 20 m using
        //    lightweight cover-only lookups (`cc0_clump_sward_cover`, zero normal/aniso fetches).
        let cast_fade = (1.0 - smoothstep(10.0, 20.0, dist)) * (1.0 - mulch_w * 0.80);
        if (has_pbr4k && cast_fade > 0.01 && self_cover < 0.74) {
            let cast_l = select(CC0_L_CLUMP_SWARD_LUSH, CC0_L_CLUMP_SWARD_WORN, worn_w > 0.45);
            let cast_off = select(0.0, 1.7, worn_w > 0.45);
            let b_w = cs_pbr_blend_w(p, CS_PBR_TILE_M, cast_off);
            let use_oct2 = cc0_on(CC0_RUN_TILING) && b_w > 0.5;
            let o_tile = select(CS_PBR_TILE_M, CS_PBR_TILE_M * 1.23, use_oct2);
            let o_ang = cast_off * 1.31 + select(0.0, 0.68, use_oct2);
            let o_off = vec2<f32>(cast_off * 0.37, cast_off * 0.71) + select(vec2<f32>(0.0), vec2<f32>(0.43, 0.29), use_oct2);
            let step3 = vec3<f32>(s_dir.x, 0.0, s_dir.y);
            let c_s1 = cc0_clump_sward_cover(world + step3 * 0.045, cast_l, o_tile, o_ang, o_off);
            let c_s2 = cc0_clump_sward_cover(world + step3 * 0.115, cast_l, o_tile, o_ang, o_off);
            let blocker = max(c_s1, c_s2 * 0.86);
            let shadow_occ = smoothstep(0.08, 0.52, blocker - self_cover * 0.62)
                * smoothstep(0.16, 0.58, blocker);
            cast_sh = mix(1.0, 0.20, shadow_occ * cast_fade * sh_vis);
        }
        let geom_sh = clamp(1.0 - (occ + sun_crev) * sh_k * sh_vis, 0.34, 1.0);
        let cav_sh = mix(1.0, pbr_cav, sh_vis * (1.0 - smoothstep(14.0, 38.0, dist)));
        micro_sh = clamp(geom_sh * cav_sh * cast_sh, 0.14, 1.24);
    }

    let graz = 1.0 - clamp(dot(n, v), 0.15, 1.0);
    let fwd = smoothstep(-0.15, 0.85, dot(-v, sun_l));
    let sun_scatter = mix(
        vec3<f32>(1.0),
        vec3<f32>(1.04, 1.06, 1.02),
        sh_vis * (0.09 * graz + 0.08 * fwd) * (1.0 - f.bare * 0.82) * (1.0 - mulch_w) * (1.0 - close_k * 0.45),
    );
    // Cool sky-lit bounce in cloud/tree shadows keeps shadows crisp DSLR pine-olive (never warm mud).
    let shade_bounce = (1.0 - sh_vis) * (1.0 - f.bare * 0.68) * (1.0 - mulch_w * 0.55) * smoothstep(0.04, 0.22, sun_l.y);
    let shade_lift = mix(vec3<f32>(1.0), vec3<f32>(1.10, 1.24, 1.46), shade_bounce * (0.68 + 0.32 * graz));

    // Phase-locked traveling wind-wave ripple across mid/far hillsides (`skyu.wet.w > 0` only):
    // tilts turf normals & modulates grazing sheen in sync with foreground 3D blade gusts.
    var wind_sheen = 1.0;
    if (skyu.wet.w > 1e-5) {
        let w_grass = self_cover * (1.0 - mulch_w) * smoothstep(4.5, 16.0, dist) * (1.0 - smoothstep(160.0, 320.0, dist));
        if (w_grass > 0.005) {
            let ww = cs_wind_wave(p, skyu.wet.w, skyu.wind);
            (*s).n = normalize((*s).n + vec3<f32>(ww.x, 0.0, ww.y) * (0.16 * w_grass * mask));
            wind_sheen = 1.0 + ww.z * (0.11 * w_grass * (0.35 + 0.65 * graz));
        }
    }
    col = col * sun_scatter * micro_sh * shade_lift * wind_sheen;

    // Subtle dark soil/thatch trim crease where lawn meets concrete curbs or paths.
    let edge_crease = smoothstep(0.06, 0.24, lawn_w) * (1.0 - smoothstep(0.32, 0.62, lawn_w)) * (1.0 - smoothstep(10.0, 26.0, dist));
    col = mix(col, vec3<f32>(0.024, 0.022, 0.018), edge_crease * 0.36);

    // Preserve deep 4K PBR cavity AO in sun while keeping sky-ambient AO clean in cloud/tree shadow.
    let cav_sun = mix(0.52, 1.04, smoothstep(0.06, 0.72, f.clump));
    let cav_sh = mix(0.84, 1.02, f.clump);
    let cav_near = mix(cav_sh, cav_sun, sh_vis);
    let cav_far = mix(0.88, 1.02, f.clump);
    let cav_ao = mix(cav_far, cav_near, close_k);
    let target_ao = clamp(scan_ao * cav_ao * (1.0 - 0.14 * edge_crease), mix(0.60, 0.26, sh_vis), 1.04);
    // Keep true per-substrate 4K roughness contrast (0.44-0.64 satin tufts vs 0.93-0.97 bare soil/mulch)!
    let target_rough = select(
        clamp(mix(max(scan_rough, 0.82), 0.95, max(f.stress * 0.40, max(f.thin * 0.65, f.bare))), 0.78, 0.97),
        clamp(scan_rough, 0.44, 0.97),
        has_pbr4k,
    );

    // Subtle mower-pass normal tilt on lush mid-range turf.
    let lay = 0.040 * (2.0 * f.mow - 1.0) * mask * (1.0 - f.thin) * (1.0 - mulch_w) * (1.0 - close_k * 0.6);
    (*s).n = normalize((*s).n + vec3<f32>(f.grain.x, 0.0, f.grain.y) * lay);
    (*s).albedo = mix((*s).albedo, col, mask);
    (*s).rough = mix((*s).rough, target_rough, mask);
    (*s).ao = mix((*s).ao, target_ao, mask);
}
// sf:end
// The scan under the clipped lawn is visible between the tufts. Recover
// the two physical materials before the average canopy takes over at distance.
fn palace_layered_ground(s: ptr<function, Surface>, world: vec3<f32>, tone: vec3<f32>,
                         dx: vec2<f32>, dy: vec2<f32>) {
    let p = world.xz;
    let coverage = palace_lawn_weight(p) * palace_turf_mask(tone);
    if (coverage <= 0.0) { return; }
    let east = palace_east(p);
    let distance_m = length(frame.cam_pos.xyz - world);
    let near = 1.0 - smoothstep(3.5, 10.5, distance_m);
    let field = palace_lawn_mix(p);
    var wear = 0.0;
    var open = 0.0;
    if (PALACE_TURF_COVER) {
        open = palace_open_patch(east, field);
        if (near > 0.0) {
            let exposure = palace_worn_turf(p, east, field);
            wear = exposure.x * (1.0 - smoothstep(8.0, 10.5, distance_m));
            open = max(open, wear);
        }
    } else if (near > 0.0 && east < 1.0) {
        let d = palace_edge_distance(p);
        if (d < 0.45) {
            // The irregular strip of scuffed soil in the owner's colonnade
            // view follows the mesh, without moving the paving or collision.
            let fleck = st_noise(p * 37.7);
            let reach = 0.025 + 0.115 * field.y + 0.076 * fleck + 0.060 * field.x;
            wear = 1.0 - smoothstep(0.012, reach + 0.065, d);
        }
    }
    var fibre = vec3<f32>(1.0);
    var loam = vec3<f32>(1.0);
    var hollow = 0.34;
    var scanned = false;
// sf:LAWN_PHOTOREAL+
    if (lawn_loam_sample.w > 0.0) {
        fibre = lawn_fibre_sample.rgb;
        loam = lawn_loam_sample.rgb;
        hollow = nt_lawn_floor.y;
        scanned = true;
    }
// sf:end
    // Aerial or steep ground may have missed the mown-lawn classification.
    // Use the path dust's original UVs on these cells. No extra texture
    // fetches on cells where the lawn scans were already taken.
    if (!scanned && near > 0.0 && cc0_on(CC0_RUN_GROUND)) {
        let l = CC0_L_PARK_DIRT;
        let k = cc0_linv(l);
        let dirt = cc0_tap(p * k, dx * k, dy * k, l);
        let a = CC0_L_WITHERED_GRASS;
        let r = cc0_linv(a);
        let hay = cc0_tap(p * r, dx * r, dy * r, a);
        fibre = hay.alb.rgb / max(cc0_lmean(a).rgb, vec3<f32>(0.001));
        loam = dirt.alb.rgb / max(cc0_lmean(l).rgb, vec3<f32>(0.001));
        hollow = clamp(0.34 + 1.45 * (dirt.h - hay.h), 0.0, 1.0);
        let soil = select(mix(hollow, 1.0, wear), palace_soil_share(hollow, wear, open), PALACE_TURF_COVER);
        let relief = mix(hay.n, dirt.n, soil);
        let response = coverage * near;
        (*s).n = normalize((*s).n + vec3<f32>(relief.x, 0.0, -relief.y) * (0.56 * response));
        (*s).rough = mix((*s).rough, mix(hay.rough, dirt.rough, soil), response);
        (*s).ao = mix((*s).ao, mix(hay.ao, dirt.ao, soil), response);
    }
    let dry = field.x * (1.0 - 0.86 * east);
    let grain = clamp(dot((*s).albedo, CC0_LUMA) * 5.8, 0.39, 1.64);
    if (PALACE_TURF_COVER) {
        // Scan detail ends before the outer tuft ring. Fade to the mean
        // response of the same earth bed, never to a green root texture.
        let soil = palace_soil_share(mix(0.34, hollow, near), wear, open);
        let neutral = vec3<f32>(1.0);
        let bed = palace_earth_bed(east, dry, wear, soil,
            mix(neutral, fibre, near), mix(neutral, loam, near));
        let stress = clamp((0.69 * field.x + 0.32 * field.y) * (1.0 - 0.56 * east), 0.0, 1.0);
        let leaves = palace_living_leaf(east, stress, field.z, 0.5);
        let pigment = palace_turf_albedo(bed, leaves, distance_m, open, grain);
        (*s).albedo = mix((*s).albedo, pigment, coverage);
        let cover = near * coverage;
// sf:LAWN_PHOTOREAL+
        if (scanned) {
            // The original normal and occlusion already include the scan.
            // Apply only the change in exposed earth to avoid doubling it.
            let delta = lawn_loam_delta * ((soil - hollow) * nt_lawn_floor.x * cover);
            (*s).n = normalize((*s).n + vec3<f32>(delta.x, 0.0, -delta.y));
            (*s).rough = clamp((*s).rough + 0.8 * delta.z, 0.35, 1.0);
            (*s).ao = clamp((*s).ao + 0.8 * delta.w, 0.3, 1.0);
        }
// sf:end
        let cavity = (1.0 - open) * (1.0 - soil);
        (*s).ao *= 1.0 - cover * cavity * 0.23;
        (*s).rough = mix((*s).rough, clamp((*s).rough - 0.08 * cavity, 0.55, 0.98), cover);
        return;
    }
    let green = mix(vec3<f32>(0.314, 0.324, 0.080), vec3<f32>(0.032, 0.096, 0.021), east);
    // The irrigated bank has little exposed straw. Keep the drier
    // colonnade's loose soil lighter where foot traffic strips the turf.
    let straw = mix(vec3<f32>(0.427, 0.324, 0.128), vec3<f32>(0.187, 0.158, 0.066), east);
    let earth = mix(vec3<f32>(0.153, 0.108, 0.065), vec3<f32>(0.367, 0.229, 0.133), wear);
    let bed = mix(straw * fibre, earth * loam,
                  clamp(0.65 * hollow + 0.31 * field.y + 0.76 * wear, 0.0, 1.0));
    let roots = mix(green, straw, dry * 0.45) * (0.80 + 0.36 * field.z);
    let canopy = roots * (0.62 + 0.38 * grain);
    let gap = clamp(0.19 + 0.48 * field.y + 0.26 * dry + 0.17 * hollow, 0.0, 1.0) * (1.0 - 0.58 * east);
    let under = mix(roots * mix(vec3<f32>(1.0), fibre, 0.78), bed, mix(gap, 1.0, wear));
    let pigment = mix(canopy, clamp(under, vec3<f32>(0.012), vec3<f32>(0.66)), near);
    (*s).albedo = mix((*s).albedo, pigment, coverage);
    (*s).rough = mix((*s).rough, clamp((*s).rough - 0.06 * (1.0 - gap), 0.65, 0.96), coverage);
}

// OSM 32774728. Foot traffic wears down binder and exposes aggregate.
// Use the scan footprints in metres. The normal's signed fourth channel
// carries the interpolated distance from the actual mesh boundary.
fn palace_walk_surface(in: VOut, n: vec3<f32>, gx: vec2<f32>, gy: vec2<f32>) -> Surface {
    let p = in.world.xz;
    let inset = max(0.0, (-127.0 * in.aux.y - 2.0) * 0.025);
    let a = CC0_L_WORN_ASPHALT;
// sf:ASPHALT_CRACKS+
    let b = CC0_L_ASPHALT_04;
// sf:ASPHALT_CRACKS-
    let b = CC0_L_ROAD_DAMAGED;
// sf:end
    let ka = cc0_linv(a);
    let kb = cc0_linv(b);
    let worn = cc0_tap(p * ka, gx * ka, gy * ka, a);
    let tar = cc0_tap(p * kb, gx * kb, gy * kb, b);
    let age = 0.56 * st_noise(p * 0.51) + 0.31 * st_noise(p * 2.8) + 0.13 * st_noise(p * 9.4);
    // Aggregate breaks through the older binder in local patches.
    // Vary the mix at its measured scale without stretching either scan.
    let scuff = 0.13 + 0.47 * smoothstep(0.31, 0.85, age + 0.21 * (worn.h - cc0_lmisc(a).z));
    let aggregate = worn.alb.rgb / max(cc0_lmean(a).rgb, vec3<f32>(0.001));
    let binder = tar.alb.rgb / max(cc0_lmean(b).rgb, vec3<f32>(0.001));
    let mineral = mix(vec3<f32>(0.077, 0.081, 0.086) * binder, vec3<f32>(0.102, 0.102, 0.099) * aggregate, scuff);
    var s: Surface;
    s.albedo = min(mineral, vec3<f32>(0.27));
    var tn = mix(tar.n, worn.n, scuff);
    s.rough = clamp(mix(tar.rough, worn.rough, scuff) + 0.08 * scuff, 0.49, 0.96);
    s.ao = mix(tar.ao, worn.ao, scuff);
    if (CINEMATIC_SURFACES) {
        // The high points of the aggregate take shoe polish. Recessed
        // asphalt stays darker and porous. Resolve both from the same
        // height samples as the normals, before the shared wet pass.
        let relief = mix(tar.h - cc0_lmisc(b).z, worn.h - cc0_lmisc(a).z, scuff);
        let resolved = 1.0 - smoothstep(0.004, 0.045, max(length(gx), length(gy)));
        let crest = smoothstep(0.01, 0.21, relief) * resolved;
        let pit = smoothstep(0.02, 0.24, -relief) * resolved;
        let traffic = smoothstep(0.0, 0.75, inset) * (0.42 + 0.58 * scuff);
        s.albedo *= vec3<f32>(0.76, 0.84, 0.92) * (0.96 + 0.22 * crest - 0.24 * pit);
        s.rough = clamp(s.rough + 0.07 * pit - 0.21 * traffic * crest, 0.43, 0.96);
        s.ao *= 1.0 - 0.24 * pit;
        tn *= 1.0 + 0.22 * resolved - 0.28 * crest * traffic;
    }
    if (inset < 0.32) {
        let l = CC0_L_PARK_DIRT;
        let k = cc0_linv(l);
        let soil = cc0_tap(p * k, gx * k, gy * k, l);
        // Loose grains catch in pits at the shoulder. Long erosion
        // patches and centimetre-scale breakup vary independently.
        let fleck = st_noise(p * 37.7);
        let crumble = 0.15 * st_noise(p * 3.4) + 0.09 * fleck + 0.12 * (soil.h - worn.h);
        let deposit = (1.0 - smoothstep(-0.042, 0.052, inset - crumble + 0.046))
                    * (0.57 + 0.4 * fleck);
        let dust = soil.alb.rgb * vec3<f32>(0.153, 0.108, 0.065) / max(cc0_lmean(l).rgb, vec3<f32>(0.001));
        s.albedo = mix(s.albedo, dust, deposit);
        tn = mix(tn, soil.n, deposit);
        s.rough = mix(s.rough, soil.rough, deposit);
        s.ao = mix(s.ao, soil.ao * 0.81, deposit);
        // Short-range occlusion at the toe of overhanging stems.
        s.ao *= 1.0 - (1.0 - smoothstep(0.0, 0.066, inset)) * (0.19 + 0.25 * fleck);
    }
    s.n = normalize(n + vec3<f32>(tn.x, 0.0, -tn.y) * 0.76);
    s.alpha = 1.0;
    s.metal = 0.0;
    s.env = ENV_ASPHALT;
    sky_wet_street(&s, in.world, n, -1.0, true);
    return s;
}

fn street_surface(in: VOut, n_geom: vec3<f32>, dpx_raw: vec3<f32>, dpy_raw: vec3<f32>) -> Surface {
    var s: Surface;
    var cls = u32(round(in.aux.x));
    if (PALACE_VERGE && cls == SC_ASPHALT && (objects[in.object].kind & 255u) == 6u
            && in.aux.y < -0.011 && in.aux.y > -0.965 && cc0_on(CC0_RUN_STREET)) {
        return palace_walk_surface(in, n_geom, dpx_raw.xz, dpy_raw.xz);
    }
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS+
    var base_grain = CC0_L_ASPHALT_04;
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_ASPHALT_DETAIL&DETAIL_LAYER+
    // Before any fallback reclassifies a survey or bridge as asphalt. Kind 6
    // is the street mesh. Leave the Palace walk above and the crack overlay alone.
    if (cls == SC_ASPHALT && (objects[in.object].kind & 255u) == 6u) {
        base_grain = CC0_L_WORN_ASPHALT;
    }
// sf:end
    if (SX_EAST_PAVING && cls == SC_EAST_SPAN_ROAD) {
        let p = vec3<f32>(in.world.xz, -1.);
        if (dot(SX_PAVING_JOINTS[0], p) >= 0. && dot(SX_PAVING_JOINTS[2], p) <= 0.) {
            return east_span_course(in, n_geom, dpx_raw.xz, dpy_raw.xz, dot(SX_PAVING_JOINTS[1], p) >= 0.);
        }
        cls = SC_ASPHALT;
    }
    // A tagged non-asphalt path replaces the asphalt stack. Use the base array,
    // the survey scan's calibrated metres per repeat, and the common wet look.
    // Preserve rectangular brick and board joints under hex tiling.
    if (cls >= SC_SURVEY_SCAN && cls < SC_SURVEY_SCAN + CC0_MAT_LAYERS) {
        if (cc0_on(CC0_RUN_STREET)) {
            let layer_id = cc0_registered_layer(i32(cls - SC_SURVEY_SCAN));
            let inv = cc0_linv(layer_id);
            let t = cc0_chart(in.world.xz * inv, dpx_raw.xz * inv, dpy_raw.xz * inv, layer_id,
                              cc0_scan_view(in.world, dpx_raw, dpy_raw, layer_id));
            let tangent = normalize(vec3<f32>(1.0, -n_geom.x / max(n_geom.y, 0.001), 0.0));
            let bitangent = cross(n_geom, tangent);
            let nz = sqrt(max(1.0 - dot(t.n, t.n), 0.001));
            s.albedo = clamp(t.alb.rgb, vec3<f32>(0.03), vec3<f32>(0.85));
            s.n = normalize(n_geom * nz + tangent * t.n.x + bitangent * t.n.y);
            s.rough = clamp(t.rough, 0.65, 0.95);
            s.ao = t.ao;
            s.metal = 0.0;
            s.alpha = 1.0;
            s.env = ENV_ASPHALT;
            sky_wet_street(&s, in.world, n_geom, -1.0, true);
            return s;
        }
        cls = SC_ASPHALT;
    }
    // (`--no-street-sharp` off, under TAAU) the footprint at the output's resolution for every
    // read and fade below; the 2K scans' `st_tap` takes the raw one (it scales its own).
    let sg = street_grad_scale();
    let dpx = dpx_raw * sg;
    let dpy = dpy_raw * sg;
    let dist = length(frame.cam_pos.xyz - in.world);
    let concrete = cls >= SC_KERB_FACE;
    let layer = select(0, 1, concrete);
    // A surveyed slab plaza (eo-landmarks plaza-surveys.json): its record, else -1.
    let slab_rec = plaza_slab_record(in.aux.y, cls, objects[in.object].kind & 255u);
    let slab_plaza = slab_rec >= 0;
    // Planar projection on the face's dominant axis (the JS uv is world metres
    // in the street frame; the scans are isotropic, so the street's bearing
    // does not matter).
    var p = in.world.xz;
    var gx = dpx_raw.xz;
    var gy = dpy_raw.xz;
    var t_axis = vec3<f32>(1.0, 0.0, 0.0);
    var b_axis = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n_geom.y) < 0.6) {
        if (abs(n_geom.x) > abs(n_geom.z)) {
            p = in.world.zy;
            gx = dpx_raw.zy;
            gy = dpy_raw.zy;
            t_axis = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            p = in.world.xy;
            gx = dpx_raw.xy;
            gy = dpy_raw.xy;
        }
        b_axis = vec3<f32>(0.0, 1.0, 0.0);
    }
    var tile = ST_ASPHALT_TILE;
    var mean = ST_ASPHALT_MEAN;
    var amp = ST_ASPHALT_CONTRAST * mix(ST_ASPHALT_FAR_CONTRAST, 1.0, st_fade(ST_ASPHALT_NEAR, ST_ASPHALT_FAR, dist));
    var aclamp = ST_ASPHALT_ALBEDO_CLAMP;
    var rgain = ST_ASPHALT_ROUGH_GAIN;
    var rclamp = ST_ASPHALT_ROUGH_CLAMP;
    var mean_rough = ST_ASPHALT_MEAN_ROUGH;
    var mean_ao = ST_ASPHALT_MEAN_AO;
    var ao_str = ST_ASPHALT_AO_STRENGTH;
    var n_str = ST_ASPHALT_NORMAL;
    var base_rough = ST_ASPHALT_ROUGHNESS;
    if (concrete) {
        tile = ST_CONCRETE_TILE;
        mean = ST_CONCRETE_MEAN;
        amp = ST_CONCRETE_CONTRAST * mix(ST_CONCRETE_FAR_CONTRAST, 1.0, st_fade(ST_CONCRETE_NEAR, ST_CONCRETE_FAR, dist));
        aclamp = ST_CONCRETE_ALBEDO_CLAMP;
        rgain = ST_CONCRETE_ROUGH_GAIN;
        rclamp = ST_CONCRETE_ROUGH_CLAMP;
        mean_rough = ST_CONCRETE_MEAN_ROUGH;
        mean_ao = ST_CONCRETE_MEAN_AO;
        ao_str = ST_CONCRETE_AO_STRENGTH;
        n_str = ST_CONCRETE_NORMAL;
        base_rough = ST_CONCRETE_ROUGHNESS;
    }
    let k = 1.0 / tile;
    var f: StTap;
    // Past ST_SCAN_CUTOFF_M the scans are averaged to their mean by the mip
    // chain (a 3 m tile is under a pixel there): the taps are skipped and the
    // terms are their identity, as the JS ready gate's identity.
    let near_scan = dist < ST_SCAN_CUTOFF_M;
    // the footway, kerb and ramp from the CC0 concrete in place of the JS
    // scan (its every term written: the JS taps are skipped).
    let palace_hall = cls == SC_FOOTWAY && in.aux.y < 0.0 && palace_hall_floor(in.world.xz);
    let cc0_concrete = concrete && near_scan && cc0_on(CC0_RUN_STREET);
    if (cc0_concrete) {
        // (a surveyed slab plaza: the walk's concrete, not its style's pavers by its tone)
        cc0_street_concrete(&f, p, gx, gy, in.world, dpx_raw, dpy_raw, cls, mean, mean_rough, mean_ao, in.color, in.aux.y >= 0.0 || slab_plaza || palace_hall);
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS+
    } else if (!concrete && near_scan && cc0_on(CC0_RUN_STREET)) {
        // (`--no-street-asphalt-4k` off, the play look's set A loaded) the carriageway's base: the 4K
        // CC0 `asphalt_04` (cc0.wgsl)
        cc0_street_asphalt_base(&f, base_grain, p, gx, gy, in.world, dpx_raw, dpy_raw, mean, mean_rough, mean_ao);
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS&STREET_SCAN_CRACKS+
        // (`--no-street-scan-cracks` off) and the 2K scan's cracks where they lay (its tile, the raw
        // gradients: the TAAU bias as `st_tap` takes it)
        st_scan_cracks(&f, p * k, gx * k, gy * k, in.world, mean, mean_rough, mean_ao);
// sf:end
    } else if (near_scan) {
        f = st_tap(p * k, gx * k, gy * k, layer);
    } else {
        f.albedo = mean;
        f.rough = mean_rough;
        f.ao = mean_ao;
        f.tn = vec2<f32>(0.0);
    }
    if (!concrete && near_scan) {
        // Fresh patch asphalt: the same set re-sampled rotated and rescaled
        // under a ~30 m world mask, darker binder, tighter finish.
        let pm = smoothstep(ST_PATCH_START, ST_PATCH_FULL, st_noise(in.world.xz * ST_PATCH_FREQ + ST_PATCH_PHASE));
        if (pm > 0.0) {
            let uv = p * k;
            let puv = vec2<f32>(-uv.y, uv.x) * ST_PATCH_SCALE + ST_PATCH_OFFSET;
            let pgx = vec2<f32>(-gx.y, gx.x) * (k * ST_PATCH_SCALE);
            let pgy = vec2<f32>(-gy.y, gy.x) * (k * ST_PATCH_SCALE);
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS-
            let q = st_tap(puv, pgx, pgy, 0);
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS+
            // (`--no-street-asphalt-4k` off, the play look's set A loaded) the patch from the base's own
            // 4K `asphalt_04`, the same turn, rescale and offset in metres (cc0.wgsl `cc0_asphalt_scan`)
            var q: StTap;
            if (cc0_on(CC0_RUN_STREET)) {
                q = cc0_asphalt_scan(puv * tile, pgx * tile, pgy * tile, base_grain, CC0_L_ASPHALT_04, mean, mean_rough, mean_ao);
            } else {
                q = st_tap(puv, pgx, pgy, 0);
            }
// sf:end
            f.albedo = mix(f.albedo, q.albedo * ST_PATCH_TONE, pm);
            f.tn = mix(f.tn, vec2<f32>(q.tn.y, -q.tn.x), pm);
            f.ao = mix(f.ao, q.ao, pm);
            f.rough = mix(f.rough, q.rough * ST_PATCH_ROUGH, pm);
        }
    }
    // cracked asphalt under a slow field, and the tile's street decals (scan stage).
    if (!concrete && near_scan && cc0_on(CC0_RUN_STREET)) {
        cc0_street_asphalt(&f, p, gx, gy, in.world, dpx_raw, dpy_raw, select(-1.0, in.aux.y * 6.35, cls == SC_ASPHALT), mean, mean_rough, mean_ao);
    }
    // a structure's deck (kind 11) takes none of the street tile's decals below it.
    if (near_scan && (objects[in.object].kind & 255u) != 11u) {
        if (sl_level() != 0u) {
            sl_kd = in.aux.y * 6.35; // street life (`--street-life`): the kerb distance its decals read
        }
        cc0_street_decals(&f, in.world, cls, dpx_raw, dpy_raw, mean, mean_rough, mean_ao);
    } else {
        cc0_reset_post();
    }
    let cc0_street = cc0_on(CC0_RUN_STREET); // cc0
    if (!concrete && cc0_street) {
        // more of the scan's own fine variation inside the carriageway (the aggregate and its binder).
        amp = min(amp * CC0_ASPHALT_DETAIL_GAIN, 1.0);
    }
    var albedo_term = mix(vec3<f32>(1.0), clamp(f.albedo / mean, vec3<f32>(aclamp.x), vec3<f32>(aclamp.y)), amp);
    var rough_term = clamp(mix(1.0, f.rough / mean_rough, rgain), rclamp.x, rclamp.y);
    let ao_term = mix(1.0, min(1.0, f.ao / mean_ao), ao_str);
// sf:MICRO_SHADOW+
    lk_mat_ao_set(ao_term); // (`--micro-shadow`) the street scans' occlusion over the key light
// sf:end
    var tn = f.tn * n_str;
    var base = in.color;
    if (!concrete) {
      if (near_scan) {
        // The aggregate tap: the same maps at the coarse tile, a multiplier
        // round one (base fold 1), relief faded harder than the tone.
        let ka = 1.0 / ST_AGG_TILE;
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS-
        let g = st_tap(p * ka, gx * ka, gy * ka, 0);
// sf:end
// sf:STREET_ASPHALT_4K&ASPHALT_CRACKS+
        // (`--no-street-asphalt-4k` off, the play look's set A loaded) the aggregate from the base's
        // 4K `asphalt_04` at a few of its own repeats (cc0.wgsl `cc0_street_asphalt_agg`), not the
        // 2K scan magnified over ST_AGG_TILE
        var g: StTap;
        if (cc0_street) {
            g = cc0_street_asphalt_agg(p, gx, gy, mean, mean_rough, mean_ao);
        } else {
            g = st_tap(p * ka, gx * ka, gy * ka, 0);
        }
// sf:end
        let gamp = ST_AGG_CONTRAST * mix(ST_AGG_FAR_CONTRAST, 1.0, st_fade(ST_AGG_NEAR, ST_AGG_FAR, dist));
        albedo_term = albedo_term * mix(vec3<f32>(1.0), clamp(g.albedo / mean, vec3<f32>(ST_AGG_ALBEDO_CLAMP.x), vec3<f32>(ST_AGG_ALBEDO_CLAMP.y)), gamp);
        rough_term = rough_term * clamp(mix(1.0, g.rough / mean_rough, ST_AGG_ROUGH_GAIN), ST_AGG_ROUGH_CLAMP.x, ST_AGG_ROUGH_CLAMP.y);
        tn = tn + g.tn * ST_AGG_NORMAL * st_fade(ST_AGG_RELIEF_NEAR, ST_AGG_RELIEF_FAR, dist);
      }
        if (cls == SC_GUTTER) {
            // The pan is delivered raw (no base fold), with its own pour silt.
            base = base * (1.0 - ST_GUTTER_POUR_SILT);
        } else {
            base = base * ST_ASPHALT_BASE;
            if (cls == SC_ASPHALT && cc0_street) {
                // aged asphalt's albedo, neutral grey; the class and age variation kept as luminance.
                base = cc0_asphalt_base(base);
            } else if (cls == SC_PAD && cc0_street) {
                // the junction pad is the same asphalt (no lighter patch at each intersection).
                base = CC0_ASPHALT_TINT * CC0_ASPHALT_ALBEDO;
            }
        }
        if (cls == SC_ASPHALT || (SF_AAA_DETAIL && cls == SC_PAD)) {
            // Macro tone: two octaves of world-keyed noise.
            let m = st_noise(in.world.xz * ST_MACRO_COARSE) * 0.6 + st_noise(in.world.xz * ST_MACRO_FINE + 17.3) * 0.4;
            base = base * (1.0 + ST_MACRO_AMPLITUDE * (m - 0.5) * 2.0);
            // Cross fall toward the gutter lip, and the silt line inboard of the kerb.
            let kd = in.aux.y * 6.35;
            if (cls == SC_ASPHALT && kd >= 0.0) {
                let lip = kd - ST_GUTTER_WIDTH;
                base = base * (1.0 - ST_CROSS_FALL_DARKEN * clamp(1.0 - lip / ST_CROSS_FALL_REACH, 0.0, 1.0));
                base = base * (1.0 - ST_SILT_DARKEN * (1.0 - smoothstep(0.0, ST_SILT_REACH, lip)));
            }
        }
    } else {
        base = select(base * ST_CONCRETE_BASE, base, cls == SC_CONCRETE_DECK);
    }
    s.albedo = base * albedo_term;
// sf:SCAN_COLOUR+
    // Priority 2 (`--scan-colour`): preserve calibrated 4K mineral asphalt/concrete scan chroma
    // & micro-contrast instead of flat legacy JS-palette neutral washout.
    if (cc0_street) {
        let sc_cal = clamp(f.albedo, vec3<f32>(0.025), vec3<f32>(0.78));
        let sc_luma = max(dot(sc_cal, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
        let sc_base_luma = max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
        let sc_true = sc_cal * clamp(sc_base_luma / sc_luma, 0.62, 1.48);
        let sc_warm = select(vec3<f32>(0.90, 0.93, 1.04), vec3<f32>(1.08, 1.03, 0.92), concrete);
        s.albedo = mix(s.albedo, sc_true * sc_warm, 0.62);
    }
// sf:end
    s.rough = base_rough * rough_term;
    s.metal = 0.0;
    s.ao = ao_term;
    s.alpha = 1.0;
    // Tangent-space relief on the face's projection axes.
    let tz = sqrt(max(0.0, 1.0 - dot(tn, tn)));
    let ta = normalize(t_axis - n_geom * dot(t_axis, n_geom));
    let ba = normalize(b_axis - n_geom * dot(b_axis, n_geom));
    s.n = normalize(n_geom * tz + ta * tn.x + ba * tn.y);
    s.env = select(ENV_ASPHALT, ENV_SIDEWALK, concrete);
    // the decal effects past the composition; the SF scoring joints on the footway.
    cc0_street_post(&s, n_geom);
// sf:DETAIL_LAYER+
    // Priority 3 (`--detail-layer`): arm's-length 1K RNM micro-detail normal & roughness breakup on streets & walks.
    if (CC0_DETAIL_BASE >= 0 && cc0_on(CC0_RUN_ON)) {
        let st_d_layer = select(CC0_L_WORN_ASPHALT, CC0_L_CONCRETE_FLOOR_WORN_001, concrete);
        let st_inv = cc0_linv(st_d_layer);
        let st_duv = in.world.xz * st_inv;
        let st_dgx = dpdx(in.world).xz * st_inv;
        let st_dgy = dpdy(in.world).xz * st_inv;
        var st_tap = Cc0Tap(vec4<f32>(s.albedo, 1.0), vec2<f32>(0.0), s.rough, s.ao, 0.5, 0.0);
        cc0_apply_detail(&st_tap, st_duv, st_dgx, st_dgy, st_d_layer);
        s.albedo = st_tap.alb.rgb;
        s.rough = clamp(st_tap.rough, 0.06, 0.98);
        s.ao = clamp(st_tap.ao, 0.20, 1.0);
        let st_dtz = sqrt(max(0.0, 1.0 - dot(st_tap.n, st_tap.n)));
        s.n = normalize(s.n * st_dtz + ta * st_tap.n.x + ba * st_tap.n.y);
    }
// sf:end
// sf:TRIM_SHEETS+
    trim_sheet_apply_kerb(&s, in.world, n_geom, dpdx(in.world), dpdy(in.world), length(frame.cam_pos.xyz - in.world));
// sf:end
// sf:FAR_SURFACE+
    far_surface_apply(&s, in.world, n_geom, length(frame.cam_pos.xyz - in.world), true, false);
// sf:end
    if (palace_hall) {
        // An interior slab has no curb cuts, outdoor scoring or rain pools.
        palace_path_finish(&s, in.world.xz, true);
        return s;
    }
    var ssl_no_slabs = false;
// sf:STREETSCAPE_LOOK+
    if ((SF_STREETSCAPE_LOOK || SF_REAL_SWITCHBACKS) && cls == SC_FOOTWAY) {
        let sm_pre = vo_ss_meta(in);
        let gw_pre = vo_ss_gut_w(in);
        if (sm_pre.w != 0u && gw_pre.w > 0.5) {
            let sk_pre = sm_pre.x & 255u;
            let mid_pre = (sm_pre.x >> 8u) & 255u;
            let rp_laid_pre = (SF_REAL_PAVING || SF_REAL_SWITCHBACKS) && (mid_pre & RP_PACKED_BIT) != 0u && !rp_is_scored_concrete(mid_pre & 15u);
            ssl_no_slabs = sk_pre == SSL_KIND_DRIVEWAY || rp_laid_pre;
        }
    }
// sf:end
// sf:FRONTAGE_WALK_TONE+
    wx_poured = cls == SC_FOOTWAY && !slab_plaza && cc0_p_plaza.w < 0.05;
// sf:end
// sf:FRONTAGE_WALK_TONE&STREETSCAPE_LOOK+
    if (ssl_no_slabs && (SF_REAL_PAVING || SF_REAL_SWITCHBACKS)) {
        let wx_mid = (vo_ss_meta(in).x >> 8u) & 255u;
        wx_poured = wx_poured && ((wx_mid & RP_PACKED_BIT) == 0u || rp_is_scored_concrete(wx_mid & 15u));
    }
// sf:end
    if (in.aux.y >= 0.0 && near_scan && cc0_street) {
        // The kerb-line coordinate's world-xz gradient (the walk's or the gutter's across direction), from its screen derivatives.
        let rx = cc0_drx;
        let ry = cc0_dry;
        let det = rx.x * ry.z - rx.z * ry.x;
        var g = vec2<f32>(0.0);
        if (abs(det) > 1e-14) {
            g = vec2<f32>(cc0_daux.x * ry.z - cc0_daux.y * rx.z, cc0_daux.y * rx.x - cc0_daux.x * ry.x) / det * 6.35;
        }
        if (cls == SC_FOOTWAY && !ssl_no_slabs) {
            if (SF_AAA_DETAIL && length(g) < 0.3 && cc0_p_plaza.w < 0.05) {
                cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
            } else if (!(SF_STREET_PBR && SP_DISTRESS && in.aux.y >= 0.0 && length(g) > 0.3)) {
                cc0_scoring(&s, in.rel, n_geom, in.aux.y * 6.35, g, rx, ry);
            }
        } else if (cls == SC_GUTTER || cls == SC_ASPHALT) {
            cc0_gutter_grime(&s, in.rel, in.aux.y * 6.35, g, rx, ry);
        } else if (cls == SC_KERB_FACE) {
            cc0_kerb_grime(&s, p, gx, gy, in.aux.y * 6.35);
        }
    } else if (slab_plaza && !ssl_no_slabs && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {
        // a surveyed slab plaza, in every class (the street class compiles
        // SF_AAA_DETAIL out): its record's slabs
        cc0_plaza_slabs(&s, in.world, dpx, dpy, slab_rec);
    } else if (SF_AAA_DETAIL && (cls == SC_FOOTWAY || cls == SC_RAMP) && !ssl_no_slabs && in.aux.y < 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {
        cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
    }
    if (SF_AAA_DETAIL && cls == SC_PAD && near_scan && cc0_street) {
        cc0_pad_detail(&s, in.world, n_geom, dpx, dpy);
    }
    if (SF_AAA_DETAIL && cls == SC_RAMP && in.aux.y >= 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {
        cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
    }
    let kd_slab = select(in.aux.y * 6.35, -1.0, ssl_no_slabs);
    if (wx_level() != 0u && (objects[in.object].kind & 255u) != 11u) {
        // weathering (`--grime`, weathering.wgsl): aged walks, chipped kerbs, a patched and sealed carriageway.
        wx_street(&s, in.world, in.rel, cls, kd_slab, dpx, dpy);
    }
// sf:OPTICS_PBR+
    if (wx_level() != 0u && (objects[in.object].kind & 255u) == 11u && cls == SC_ASPHALT) {
        // (`--optics-pbr`) Subtle sealed/hairline asphalt cracks on overpass & underpass structure decks
        // (`StructureDeck`), blended cleanly over `sx_deck_weather` without double-darkening.
        var s_dk = s;
        let fw_dk = wx_fw(dpx, dpy);
        wx_cracks(&s_dk, in.world, vec2<f32>(0.0), fw_dk, length(in.rel));
        s.albedo = mix(s.albedo, s_dk.albedo, 0.65);
        s.rough = mix(s.rough, s_dk.rough, 0.75);
    }
// sf:end
    if (SF_STREET_PBR) {
        sp_street(&s, in.world, in.rel, cls, kd_slab, n_geom, dpx, dpy, in.color); // the physically based street (`--street-pbr`, street_pbr.wgsl)
    }
// sf:PHOTOREAL_CITY+
    // Wide Embarcadero & plaza concrete promenades (where `kd < 0` or `length(g) < 0.3` skips
    // `sp_slabs`): organic, weathered slab-to-slab tonal variation & softly ragged damp expansion
    // joints (NEVER razor-straight uniform black CAD grid lines), plus natural patchy depressions.
    if (SF_STREET_PBR && (cls == SC_FOOTWAY || cls == SC_RAMP) && !ssl_no_slabs && cc0_p_plaza.w < 0.05 && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && sp_pond_water <= -0.9) {
        let fw_p = wx_fw(dpx, dpy);
        let pitch_p = 1.60;
        // Subtle organic jitter so joints feel hand-tooled and weathered, never laser-ruled.
        let j_warp = (st_noise(in.world.xz * 2.4 + vec2<f32>(5.1, 1.9)) - 0.5) * 0.014;
        let fuv_p = fract((in.world.xz + vec2<f32>(j_warp, -j_warp)) / pitch_p);
        let dj_p = min(min(fuv_p.x, 1.0 - fuv_p.x), min(fuv_p.y, 1.0 - fuv_p.y)) * pitch_p;
        let ww_p = smoothstep(0.08, 0.45, skyu.wet.x);
        let j_var = 0.45 + 0.55 * st_noise(in.world.xz * 1.15 + vec2<f32>(9.3, 4.7));
        var j_soak = (1.0 - smoothstep(0.004, 0.020 + fw_p * 0.65, dj_p)) * (1.0 - smoothstep(0.05, 0.24, fw_p)) * j_var;
// sf:PHOTOREAL_CITY&PROCEDURAL_AA+
        let fw_p2 = (abs(dpx.xz) + abs(dpy.xz)) / pitch_p;
        j_soak = aa_filtered_grid((in.world.xz + vec2<f32>(j_warp, -j_warp)) / pitch_p, vec2<f32>(0.024 / pitch_p), fw_p2)
            * mix(0.725, j_var, 1.0 - smoothstep(0.20, 0.80, fw_p));
// sf:PHOTOREAL_CITY+
        let slab_cell = floor(in.world.xz / pitch_p);
        let slab_tone = (st_hash(slab_cell + vec2<f32>(7.3, 19.1)) - 0.5) * 0.14;
        s.albedo = s.albedo * (1.0 + slab_tone * (1.0 - smoothstep(0.08, 0.45, fw_p))) * (1.0 - 0.24 * j_soak * ww_p);
        s.ao = s.ao * (1.0 - 0.26 * j_soak * ww_p);
        sp_pond_water = max(sp_pond_water, -0.05);
    }
// sf:end
// sf:STREETSCAPE_LOOK+
    let ssl_sem_on = vo_ss_meta(in).w != 0u && vo_ss_gut_w(in).w > 0.5;
    if ((SF_STREETSCAPE_LOOK || (SF_REAL_SWITCHBACKS && ssl_sem_on)) && (objects[in.object].kind & 255u) != 11u) {
        ssl_street(&s, in, cls, in.aux.y * 6.35, n_geom, dpx, dpy, in.color); // layout-driven PBR & weathering (`--streetscape-look` / `--real-switchbacks`, street_pbr.wgsl)
    }
// sf:end
// sf:STRUCTURE_WEATHER+
    if (SF_STRUCTURE_WEATHER && (objects[in.object].kind & 255u) == 11u) {
        sx_deck_weather(&s, in.world, in.aux.y * 6.35, n_geom, dpx, dpy, (objects[in.object].kind & SX_BORE_BIT) != 0u, cls == SC_CONCRETE_DECK); // (`--structure-weather`, structures.wgsl)
    }
// sf:end
// sf:GLOBAL_PATINA+
    if (SF_GLOBAL_PATINA && cls == SC_FOOTWAY) {
        cc0_global_footway_patina(&s, in.world, n_geom, dpx, dpy, cc0_p_plaza.w > 0.5);
    }
// sf:end
    if (PAVE_WEAR && n_geom.y > 0.62 && (cls == SC_FOOTWAY || cls == SC_RAMP || cls == SC_KERB_TOP)) {
        // (`--pave-wear`) the walk as walked on; `g` the kerb coordinate's gradient as above.
        // At every distance: the broad unevenness is what a lamp-lit street shows.
        let rx = cc0_drx;
        let ry = cc0_dry;
        let det = rx.x * ry.z - rx.z * ry.x;
        var g = vec2<f32>(0.0);
        if (abs(det) > 1e-14) {
            g = vec2<f32>(cc0_daux.x * ry.z - cc0_daux.y * rx.z, cc0_daux.y * rx.x - cc0_daux.x * ry.x) / det * 6.35;
        }
        // A footway plaza (its pavers' style, or a surveyed slab record).
        let pv_plaza = cls == SC_FOOTWAY && (cc0_p_plaza.w > 0.5 || slab_plaza);
        let pv_axis = select(vec2<f32>(1.0, 0.0), PLAZA_SLAB_ALONG_0, slab_plaza);
        pv_wear(&s, in.world, in.rel, select(in.aux.y * 6.35, -1.0, in.aux.y < 0.0), g, dpx, dpy, pv_plaza, pv_axis);
        if (cls == SC_FOOTWAY) {
            cv_covers(&s, in.world, select(in.aux.y * 6.35, -1.0, in.aux.y < 0.0), g, dpx, dpy, true);
        }
    }
    if (GARAGE_APRONS && distance(in.color, GARAGE_APRON_TINT) < 0.003) {
        let rx = cc0_drx;
        let ry = cc0_dry;
        let det = rx.x * ry.z - rx.z * ry.x;
        var g = vec2<f32>(0.0);
        if (abs(det) > 1e-14) {
            g = vec2<f32>(cc0_daux.x * ry.z - cc0_daux.y * rx.z, cc0_daux.y * rx.x - cc0_daux.x * ry.x) / det * 6.35;
        }
        ga_marks(&s, in.world, g, dpx, dpy);
    }
    if (PAVE_WEAR && n_geom.y > 0.62 && cls == SC_GUTTER) {
        pv_gutter(&s, in.world, in.aux.y * 6.35, dpx, dpy);
    }
    if (ROAD_AGE && n_geom.y > 0.62 && (cls == SC_ASPHALT || cls == SC_PAD)) {
        // (`--road-age`) the carriageway in use; `g` the kerb coordinate's gradient as above.
        let rx = cc0_drx;
        let ry = cc0_dry;
        let det = rx.x * ry.z - rx.z * ry.x;
        var g = vec2<f32>(0.0);
        if (abs(det) > 1e-14) {
            g = vec2<f32>(cc0_daux.x * ry.z - cc0_daux.y * rx.z, cc0_daux.y * rx.x - cc0_daux.x * ry.x) / det * 6.35;
        }
        ra_road(&s, in.world, select(in.aux.y * 6.35, -1.0, in.aux.y < 0.0 || cls == SC_PAD), g, dpx, dpy);
        if (cls == SC_ASPHALT) {
            cv_covers(&s, in.world, select(in.aux.y * 6.35, -1.0, in.aux.y < 0.0), g, dpx, dpy, false);
        }
    }
    if (CINEMATIC_SURFACES && near_scan && cc0_street && (cls == SC_ASPHALT || cls == SC_FOOTWAY)) {
        // Filter unresolved aggregate into roughness before laying down
        // the water film. Deep pores retain less sky than exposed grains.
        let variance = clamp(1.0 - dot(s.n, n_geom), 0.0, 0.5);
        let micro = 1.0 - smoothstep(0.008, 0.085, max(length(dpx), length(dpy)));
        let pores = clamp(1.0 - s.ao, 0.0, 1.0);
        s.albedo *= 1.0 - micro * (0.18 * pores + 0.22 * variance);
        s.rough = min(1.0, sqrt(s.rough * s.rough + (1.0 - micro) * variance * 0.30));
    }
// sf:STREETSCAPE_LOOK+
    var ssl_skip_street_wet = false;
    var ssl_retaining_wet = false;
    if (SF_GAME_CINEMATIC && (SF_STREETSCAPE_LOOK || SF_REAL_SWITCHBACKS) && (objects[in.object].kind & 255u) != 11u) {
        let sm_w = vo_ss_meta(in);
        let gw_w = vo_ss_gut_w(in);
        if (sm_w.w != 0u && gw_w.w > 0.5) {
            let sk_w = sm_w.x & 255u;
            if (sk_w == SSL_KIND_RETAINING_WALL) {
                ssl_skip_street_wet = true;
                ssl_retaining_wet = true;
            } else if (sk_w == SSL_KIND_HANDRAIL) {
                ssl_skip_street_wet = true;
            }
        }
    }
    if (ssl_retaining_wet) {
        if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.0) {
            sky_w2_generic(&s, n_geom, in.world, true);
        }
    } else if (!ssl_skip_street_wet) {
        sky_wet_street(&s, in.world, n_geom, in.aux.y * 6.35, !concrete); // wet ground, puddles, rain rings
    }
// sf:end
// sf:STREETSCAPE_LOOK-
    sky_wet_street(&s, in.world, n_geom, in.aux.y * 6.35, !concrete); // wet ground, puddles, rain rings
// sf:end
// sf:OPTICS_PBR+
    if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02) {
        let ww_op = smoothstep(0.06, 0.45, skyu.wet.x);
        if (n_geom.y < 0.85) {
            // Sloped concrete retaining walls, curbs & underpass banks: dark porous damp runoff
            // streaks rather than liquid-mercury mirror wetness (`rough >= 0.56`, excluded from RT).
            let h_run = dot(in.world.xz, vec2<f32>(0.73, 0.68));
            let run_n = st_noise(vec2<f32>(h_run * 1.8, in.world.y * 0.35)) * 0.65
                + st_noise(vec2<f32>(h_run * 6.5, in.world.y * 0.85)) * 0.35;
            let damp_run = smoothstep(0.32, 0.78, run_n) * ww_op;
            s.albedo = s.albedo * (1.0 - 0.14 * damp_run);
            s.rough = max(s.rough, mix(0.56, 0.74, 1.0 - damp_run * 0.60));
            if (sky_w2_on()) {
                sky_w2_water = 0.0;
            }
            if (SKY_CINE_FULL) {
                sky_streak_w = 0.0;
                sky_streak_pud = 0.0;
            }
        } else if (!concrete && !SF_PHOTOREAL && !(SF_WET_OPTICS && sky_w2_on())) {
            // Wet horizontal asphalt: tactile pebbled stone aggregate ridges (`0.34..0.52`, NEVER
            // melted candle-wax) contrasted against coherent glossy tire-track ruts, curb-gutter
            // drainage channels, and rain puddle pools (`0.07..0.16`) that crisply reflect the blue
            // Fillmore Bridge canopy, red taillights, white headlights, and underpass soffit lights.
            let fw_op = max(length(dpx), length(dpy));
            let keep_agg = 1.0 - smoothstep(0.015, 0.14, fw_op);
            let agg_m = st_noise(in.world.xz * 18.0 + vec2<f32>(4.3, 11.7));
            let agg_f = st_noise(in.world.xz * 44.0 + vec2<f32>(13.1, 6.2));
            let agg_h = 0.56 * agg_m + 0.44 * agg_f;
            let kd_op = in.aux.y * 6.35;
            var rut_w = 0.0;
            var gutter_w = 0.0;
            if (kd_op >= 0.0 && SP_LANE_M > 0.0 && SP_TRACK_M > 0.0) {
                let x_rut = kd_op - ST_GUTTER_WIDTH;
                if (x_rut > 0.0) {
                    let lx = x_rut - SP_LANE_M * floor(x_rut / SP_LANE_M) - 0.5 * SP_LANE_M;
                    let dt = abs(abs(lx) - 0.5 * SP_TRACK_M);
                    let rut_band = exp(-0.5 * (dt / 0.38) * (dt / 0.38)) * smoothstep(0.0, 0.35, x_rut);
                    let rut_flow = 0.42 + 0.58 * st_noise(in.world.xz / 4.8 + vec2<f32>(7.1, 3.4));
                    rut_w = rut_band * rut_flow;
                }
                gutter_w = (1.0 - smoothstep(0.05, 0.68, kd_op)) * (0.48 + 0.52 * st_noise(in.world.xz / 3.6 + vec2<f32>(2.3, 9.7)));
            }
            let basin_raw = st_noise(in.world.xz / 6.8 + vec2<f32>(5.3, 2.1)) * 0.52
                + st_noise(in.world.xz / 2.3 + vec2<f32>(1.9, 8.4)) * 0.36
                + (1.0 - agg_m) * 0.12;
            let pool_field = clamp(max(basin_raw + 0.24 * rut_w + 0.18 * gutter_w, sp_pond), 0.0, 1.0);
            let pud_a = smoothstep(0.48, 0.80, pool_field);
            let deep_pud = smoothstep(0.58, 0.90, pool_field);
            let damp_r = mix(0.34, 0.52, agg_h);
            let pud_r = mix(0.16, 0.07, deep_pud);
            let target_r = mix(damp_r, pud_r, pud_a);
            let stone_var = 1.0 + ((agg_m - 0.5) * 0.20 + (agg_f - 0.5) * 0.14) * keep_agg * (1.0 - 0.65 * pud_a);
            s.albedo = s.albedo * stone_var * mix(1.0, mix(0.80, 0.64, pud_a), ww_op);
            s.rough = mix(s.rough, target_r, ww_op * 0.92);
            if (keep_agg > 0.01 && pud_a < 0.92) {
                let gx_o = (st_noise(in.world.xz * 18.0 + vec2<f32>(4.55, 11.7)) - agg_m) * 0.56
                    + (st_noise(in.world.xz * 44.0 + vec2<f32>(13.38, 6.2)) - agg_f) * 0.44;
                let gz_o = (st_noise(in.world.xz * 18.0 + vec2<f32>(4.3, 11.95)) - agg_m) * 0.56
                    + (st_noise(in.world.xz * 44.0 + vec2<f32>(13.1, 6.48)) - agg_f) * 0.44;
                s.n = normalize(s.n + vec3<f32>(gx_o, 0.0, gz_o) * (0.44 * keep_agg * (1.0 - 0.78 * pud_a)));
            }
            s.n = normalize(mix(s.n, n_geom, clamp(0.84 * pud_a * ww_op, 0.0, 0.88)));
            if (sky_w2_on()) {
                sky_w2_water = max(sky_w2_water, mix(0.32, 0.96, pud_a) * ww_op);
            }
            if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
                sky_streak_w = max(sky_streak_w, mix(0.48, 1.0, pud_a) * ww_op);
                sky_streak_pud = max(sky_streak_pud, pud_a * 0.85 * ww_op);
            }
        }
    }
// sf:end
// sf:PHOTOREAL_CITY+
    // Anti-Over-Smoothing coastal-rain surface calibration (card5):
    // * Concrete promenades stay rough, gritty broom-finished wet stone (`0.40..0.62`) across
    //   65-75% of slabs with 85%+ micro-grain normals alive, broken by irregular patchy shallow
    //   puddles (`0.095..0.18`) in organic depressions — NEVER uniform black-marble lacquer.
    // * Wet asphalt preserves coarse pebbled stone aggregate micro-normals & rough micro-facets
    //   (`0.24..0.42`) outside worn wheel-rut drainage basins (`0.11..0.20`), shattering sky and
    //   daytime crimson taillight reflections across real stone grain — NEVER smooth melted wax.
    if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && n_geom.y > 0.85) {
        let wet_ramp = smoothstep(0.08, 0.45, skyu.wet.x);
        let fw_w = max(length(dpx), length(dpy));
        let keep_grain = 1.0 - smoothstep(0.015, 0.14, fw_w);
        if (concrete && cls != SC_CONCRETE_DECK && cc0_p_plaza.w < 0.05) {
            let slab_id = floor(in.world.xz / 1.60);
            let slab_h = st_hash(slab_id + vec2<f32>(11.7, 3.1));
            let micro_c = st_noise(in.world.xz * 14.5 + vec2<f32>(3.7, 9.1));
            let fine_c = st_noise(in.world.xz * 34.0 + vec2<f32>(11.3, 2.9));
            let stain_c = st_noise(in.world.xz / 3.4 + vec2<f32>(6.1, 2.3));
            // Softly feathered organic patchy puddle mask (~25-32% depressed patches with smooth capillary halo)
            let basin_c = st_noise(in.world.xz / 6.8 + vec2<f32>(2.7, 5.1)) * 0.52
                + st_noise(in.world.xz / 2.2 + vec2<f32>(8.3, 1.9)) * 0.30
                + (1.0 - slab_h) * 0.14
                + (micro_c - 0.5) * 0.08;
            let pud_c = smoothstep(0.42, 0.85, basin_c);
            let halo_c = smoothstep(0.32, 0.66, basin_c) * (1.0 - pud_c * 0.65);
            // Rough damp broom-finished concrete outside puddles (`0.42..0.60`), softly feathered puddles (`0.14..0.24`)
            let dry_damp_r = mix(0.42, 0.60, 0.55 * micro_c + 0.45 * stain_c);
            let pud_r = mix(0.24, 0.135, smoothstep(0.56, 0.90, basin_c));
            let target_r = mix(mix(dry_damp_r, 0.30, halo_c * 0.45), pud_r, pud_c);
            // Rich weathered concrete stain & subtle pebble speckle; darker wet puddle pockets
            let grit_alb = 1.0 + ((micro_c - 0.5) * 0.14 + (fine_c - 0.5) * 0.10) * keep_grain;
            s.albedo = s.albedo * grit_alb * mix(1.0, mix(0.94, 0.78, pud_c) * (0.90 + 0.20 * stain_c), wet_ramp);
            let glz_r = max(mix(s.rough, target_r, wet_ramp * 0.88), mix(0.04, 0.095, wet_ramp));
            let aa_w = min(0.055, 0.045 * smoothstep(0.03, 0.24, fw_w));
            s.rough = max(sqrt(clamp(glz_r * glz_r + aa_w, 0.005, 1.0)), mix(0.04, 0.095, wet_ramp));
            // Keep broom-finish micro-grain normal crisp outside puddles; flatten gently inside water sheets
            if (keep_grain > 0.01 && pud_c < 0.88) {
                let gx_c = (st_noise(in.world.xz * 22.0 + vec2<f32>(0.22, 0.0)) - st_noise(in.world.xz * 22.0)) * 0.65
                    + (st_noise(in.world.xz * 48.0 + vec2<f32>(0.25, 0.0)) - fine_c) * 0.35;
                let gz_c = (st_noise(in.world.xz * 22.0 + vec2<f32>(0.0, 0.22)) - st_noise(in.world.xz * 22.0)) * 0.65
                    + (st_noise(in.world.xz * 48.0 + vec2<f32>(0.0, 0.25)) - fine_c) * 0.35;
                s.n = normalize(s.n + vec3<f32>(gx_c, 0.0, gz_c) * (0.24 * keep_grain * (1.0 - pud_c * 0.85)));
            }
            s.n = normalize(mix(s.n, n_geom, clamp(0.60 * pud_c * wet_ramp, 0.0, 0.66)));
            if (sky_w2_on()) {
                sky_w2_water = max(sky_w2_water, mix(0.24, 0.90, pud_c) * wet_ramp);
            }
            if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
                sky_streak_w = max(sky_streak_w, mix(0.20, 0.82, pud_c) * wet_ramp);
                sky_streak_pud = max(sky_streak_pud, pud_c * 0.55 * wet_ramp);
            }
            if (SKY_WR_FULL) {
                let ak_c = s.rough / 0.22;
                sky_wr_alpha_k = clamp(ak_c * ak_c, 0.28, 2.4);
            }
        } else if (concrete) {
            // Wet concrete/stone plazas & architectural promenade bands (`cc0_p_plaza.w >= 0.05`,
            // e.g. Ferry Building apron inlays / Ribbon of Light in drizzle): retain broom/stone
            // micro-grain roughness (`0.40..0.58`) and softly feathered patchy puddles (`0.14..0.24`),
            // preserving the plaza's paver pattern without turning into a flat mirror sheet.
            let micro_p = st_noise(in.world.xz * 14.5 + vec2<f32>(3.7, 9.1));
            let fine_p = st_noise(in.world.xz * 34.0 + vec2<f32>(11.3, 2.9));
            let stain_p = st_noise(in.world.xz / 3.4 + vec2<f32>(6.1, 2.3));
            let basin_p = st_noise(in.world.xz / 6.8 + vec2<f32>(2.7, 5.1)) * 0.54
                + st_noise(in.world.xz / 2.2 + vec2<f32>(8.3, 1.9)) * 0.34
                + (micro_p - 0.5) * 0.12;
            let pud_p = smoothstep(0.44, 0.85, basin_p);
            let halo_p = smoothstep(0.34, 0.66, basin_p) * (1.0 - pud_p * 0.65);
            let damp_r = mix(0.40, 0.58, 0.55 * micro_p + 0.45 * stain_p);
            let pud_r = mix(0.24, 0.14, smoothstep(0.56, 0.90, basin_p));
            let target_r = mix(mix(damp_r, 0.30, halo_p * 0.42), pud_r, pud_p);
            let grit_alb = 1.0 + ((micro_p - 0.5) * 0.10 + (fine_p - 0.5) * 0.07) * keep_grain;
            s.albedo = s.albedo * grit_alb * mix(1.0, mix(0.95, 0.80, pud_p) * (0.92 + 0.16 * stain_p), wet_ramp);
            let glz_r = max(mix(s.rough, target_r, wet_ramp * 0.88), mix(0.04, 0.10, wet_ramp));
            let aa_w = min(0.055, 0.045 * smoothstep(0.03, 0.24, fw_w));
            s.rough = max(sqrt(clamp(glz_r * glz_r + aa_w, 0.005, 1.0)), mix(0.04, 0.10, wet_ramp));
            if (keep_grain > 0.01 && pud_p < 0.88) {
                let gx_p = (st_noise(in.world.xz * 22.0 + vec2<f32>(0.22, 0.0)) - st_noise(in.world.xz * 22.0)) * 0.65
                    + (st_noise(in.world.xz * 48.0 + vec2<f32>(0.25, 0.0)) - fine_p) * 0.35;
                let gz_p = (st_noise(in.world.xz * 22.0 + vec2<f32>(0.0, 0.22)) - st_noise(in.world.xz * 22.0)) * 0.65
                    + (st_noise(in.world.xz * 48.0 + vec2<f32>(0.0, 0.25)) - fine_p) * 0.35;
                s.n = normalize(s.n + vec3<f32>(gx_p, 0.0, gz_p) * (0.22 * keep_grain * (1.0 - pud_p * 0.85)));
            }
            s.n = normalize(mix(s.n, n_geom, clamp(0.58 * pud_p * wet_ramp, 0.0, 0.64)));
            if (sky_w2_on()) {
                sky_w2_water = max(sky_w2_water, mix(0.24, 0.88, pud_p) * wet_ramp);
            }
            if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
                sky_streak_w = max(sky_streak_w, mix(0.20, 0.80, pud_p) * wet_ramp);
                sky_streak_pud = max(sky_streak_pud, pud_p * 0.52 * wet_ramp);
            }
            if (SKY_WR_FULL) {
                let ak_p = s.rough / 0.22;
                sky_wr_alpha_k = clamp(ak_p * ak_p, 0.28, 2.4);
            }
        } else if (!concrete) {
            // Coarse wet stone aggregate tarmac: high-frequency mineral pebbles shatter sky & taillight
            // reflections organically; drainage pools stay confined to deep ruts/depressions (NO smooth mid-lane wax).
            let agg_m = st_noise(in.world.xz * 19.0 + vec2<f32>(4.3, 11.7));
            let agg_f = st_noise(in.world.xz * 44.0 + vec2<f32>(13.1, 6.2));
            let agg_h = 0.58 * agg_m + 0.42 * agg_f;
            let basin_a = st_noise(in.world.xz / 7.2 + vec2<f32>(5.3, 2.1)) * 0.56
                + st_noise(in.world.xz / 2.3 + vec2<f32>(1.9, 8.4)) * 0.34
                + (1.0 - agg_m) * 0.10;
            let road_pud = smoothstep(0.56, 0.86, basin_a);
            // Deep porous pebbled wet aggregate (`0.28..0.46`) vs wheel-rut pools (`0.135..0.22`)
            let agg_r = mix(0.28, 0.46, smoothstep(0.22, 0.82, agg_h));
            let pool_r = mix(0.22, 0.135, smoothstep(0.62, 0.94, basin_a));
            let target_ar = mix(agg_r, pool_r, road_pud);
            // Deep wet charcoal aggregate contrast (matches Target's dark soaked tarmac)
            let stone_alb = 1.0 + ((agg_m - 0.5) * 0.24 + (agg_f - 0.5) * 0.18) * keep_grain;
            s.albedo = s.albedo * stone_alb * mix(1.0, mix(0.84, 0.72, road_pud), wet_ramp);
            let glz_ar = max(mix(s.rough, target_ar, wet_ramp * 0.90), mix(0.04, 0.095, wet_ramp));
            let aa_a = min(0.055, 0.045 * smoothstep(0.03, 0.24, fw_w));
            s.rough = max(sqrt(clamp(glz_ar * glz_ar + aa_a, 0.005, 1.0)), mix(0.04, 0.095, wet_ramp));
            // Inject crisp pebbled stone-aggregate micro-normals so reflections & red taillight streaks shatter!
            if (keep_grain > 0.01) {
                let gx_a = (st_noise(in.world.xz * 19.0 + vec2<f32>(4.55, 11.7)) - agg_m) * 0.58
                    + (st_noise(in.world.xz * 44.0 + vec2<f32>(13.38, 6.2)) - agg_f) * 0.42;
                let gz_a = (st_noise(in.world.xz * 19.0 + vec2<f32>(4.3, 11.95)) - agg_m) * 0.58
                    + (st_noise(in.world.xz * 44.0 + vec2<f32>(13.1, 6.48)) - agg_f) * 0.42;
                s.n = normalize(s.n + vec3<f32>(gx_a, 0.0, gz_a) * (0.54 * keep_grain * (1.0 - 0.62 * road_pud)));
            }
            // Flatten normal gently ONLY inside deeper water pools, never on exposed damp aggregate.
            s.n = normalize(mix(s.n, n_geom, clamp(0.48 * road_pud * wet_ramp, 0.0, 0.52)));
            if (sky_w2_on()) {
                sky_w2_water = max(sky_w2_water, mix(0.50, 0.92, road_pud) * wet_ramp);
            }
            if (SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
                sky_streak_w = max(sky_streak_w, mix(0.62, 0.92, road_pud) * wet_ramp);
                sky_streak_pud = max(sky_streak_pud, road_pud * 0.48 * wet_ramp);
            }
            if (SKY_WR_FULL) {
                let ak_a = s.rough / 0.17;
                sky_wr_alpha_k = clamp(ak_a * ak_a, 0.24, 2.2);
            }
        }
    }
// sf:end
    if (SF_WET_OPTICS && cc0_inlet_flow.z > 0.0 && sky_on(skyu.flags.x, SKY_WET)) {
        // Apply the moving film after leveling pooled water. Leave open slots dark.
        let slot = clamp(cc0_p_grate_slot, 0.0, 1.0);
        let footprint = max(length(dpx), length(dpy));
        let resolved = 1.0 - smoothstep(0.02, 0.09, footprint);
        let strength = resolved * (1.0 - slot);
        let film = strength * cc0_inlet_flow.z;
        let liquid_slope = lq_micro_grad_h(in.world.xz);
        let flow_n = mix(s.n, n_geom, 0.84 * film);
        let tilt = (0.12 * cc0_inlet_flow.xy - 3.0 * liquid_slope * cc0_inlet_flow.z) * strength;
        s.n = normalize(flow_n + vec3f(tilt.x, 0., tilt.y));
        // Only broken crests at the lip scatter light. Preserve the
        // substrate beneath the clear flowing film and the iron ribs.
        let bubbles = cc0_inlet_foam * strength * (1.0 - s.metal);
        s.albedo = mix(s.albedo, vec3f(0.28), 0.12 * bubbles);
        s.rough = mix(s.rough, 0.10 + 0.18 * bubbles, film);
        s.rough = mix(s.rough, 0.86, slot);
        sky_streak_w *= 1.0 - slot;
    }
// sf:TAA_POLISH+
    let gc_snx = dpdx(s.n);
    let gc_sny = dpdy(s.n);
    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u || SF_PHOTOREAL) {
        // Sub-pixel normal-deviation specular AA on kerbs, beveled stair nosings, rails & wet pavement.
        let fw_st = max(length(dpx), length(dpy));
        let dn_dev = 1.0 - clamp(dot(s.n, n_geom), 0.0, 1.0);
        let st_s2 = min(0.18, dn_dev * smoothstep(0.02, 0.18, fw_st) * 1.4);
        let ndf_s2 = select(0.0, min(0.18, 0.5 * (dot(gc_snx, gc_snx) + dot(gc_sny, gc_sny))), SF_GAME_CINEMATIC);
        // A filtered shoreline already integrates the film and water lobes.
        // The change in mean slope between them is not extra micro-roughness.
        let shore = select(0.0, 4.0 * sky_streak_pud * (1.0 - sky_streak_pud), SF_WET_OPTICS);
        s.rough = lk_spec_aa_rough(s.rough, max(st_s2, ndf_s2 * (1.0 - shore)));
    }
// sf:end
    if (cls == SC_FOOTWAY && n_geom.y > 0.62) {
        palace_path_finish(&s, in.world.xz, false);
    }
    return s;
}

// Street paint (`kind == 7`) and structure deck paint/joints (`kind == 11`, non-F_STREET):
// shared by `CITY_STREET` (split path) and `CITY_ALL` (unsplit/probe path) so `CITY_GENERAL`
// compiles out street PBR, streetscape wear and streetscape varyings completely.
fn street_paint_surface(in: VOut, m: Material, n: vec3<f32>, dpx_raw: vec3<f32>, dpy_raw: vec3<f32>, paint_kind: u32) -> Surface {
    var s: Surface;
    // (`--no-street-sharp` off, under TAAU) the paint's and the banks' footprint at the output's resolution
    let dpx = dpx_raw * street_grad_scale();
    let dpy = dpy_raw * street_grad_scale();
    s.albedo = select(m.base.rgb, in.color, (m.flags & F_VERTEX_COLOUR) != 0u);
    s.rough = m.params.x;
    s.metal = m.params.y;
    s.ao = 1.0;
    s.n = n;
    s.alpha = m.base.a;
    s.env = -1;
    if ((m.flags & F_VERTEX_COLOUR) != 0u) {
        let cls = u32(round(in.aux.x));
        if (cls == SC_PAINT) {
            s.rough = ST_PAINT_ROUGHNESS;
            s.env = ENV_PAINTED_METAL;
            let scan_bare = select(1.0, WX_PAINT_SCAN_BARE, wx_level() != 0u && paint_kind == 7u && !WX_STREET_V1);
            let gp = wx_kerb_grad();
            let gg = dot(gp, gp);
            let area = WX_AREA_PAINT && paint_kind == 7u && gg > 0.0 && gg < 1.0 / (WX_AREA_MIN_W * WX_AREA_MIN_W);
            // (`--white-posts`, weathering.rs `white_posts`) paint on an upright face is a
            // tubular marker's side: a white post, none of the road paint's wear
            let post = WX_WHITE_POSTS && abs(in.normal.y) < 0.5;
            if (!area && !post) {
                cc0_paint_wear(&s, in.world, in.rel, in.aux.y * 6.35, cc0_drx, cc0_dry, scan_bare);
            }
            if (wx_level() != 0u && paint_kind == 7u && !post) {
                if (area) {
                    wx_area_paint(&s, in.world, in.aux.y * 6.35, gp, dpx, dpy);
                    if (SF_LANE_WEAR && SF_STREET_PBR) {
                        // (`--lane-wear`) the lane's measured tyre marks and the road's relief under it
                        sp_lane_wear(&s, in.world, in.aux.y * 6.35, gp, dpx, dpy);
                    }
                } else {
                    wx_paint(&s, in.world, dpx, dpy);
                }
            }
            if (SF_STREET_PBR && paint_kind == 7u && !post) {
                sp_paint_wear(&s, in.world, in.aux.y * 6.35, dpx, dpy);
            }
            if (ROAD_AGE && paint_kind == 7u && !post) {
                ra_paint(&s, in.world, dpx, dpy);
            }
            // (`--matte-lane-paint`, weathering.rs `matte_lane_paint`; auto-on under `--streetscape-look`)
            // wide coloured surfacing (green bike lane/bike box or SFMTA terracotta-red transit lane)
            // is an anti-skid mineral grit epoxy: ALWAYS on `ENV_ASPHALT` with matte roughness
            // (`>= 0.58..0.62` dry), NEVER `ENV_PAINTED_METAL`.
            let is_green_lane = s.albedo.g > s.albedo.r * 1.16 && s.albedo.g > s.albedo.b * 1.04;
            let is_red_transit = s.albedo.r > s.albedo.g * 2.10 && s.albedo.r > s.albedo.b * 2.10 && s.albedo.r > 0.08;
            let is_colored_lane = (SF_STREETSCAPE_LOOK && (is_green_lane || is_red_transit))
                || (SF_REAL_SWITCHBACKS && is_red_transit);
            if ((WX_MATTE_LANE_PAINT && area) || is_colored_lane) {
                s.rough = max(s.rough, select(ST_ASPHALT_ROUGHNESS, max(ST_ASPHALT_ROUGHNESS, select(0.58, 0.62, is_green_lane)), is_colored_lane));
                s.env = ENV_ASPHALT;
            }
            if (SF_STREET_PBR && paint_kind == 7u) {
                sp_paint_wet(&s);
            }
// sf:STREETSCAPE_LOOK+
            if ((SF_STREETSCAPE_LOOK || (SF_REAL_SWITCHBACKS && vo_ss_meta(in).w != 0u && vo_ss_gut_w(in).w > 0.5)) && paint_kind == 7u && !post) {
                ssl_paint(&s, in, in.aux.y * 6.35, dpx, dpy);
            }
// sf:end
            // (`--true-sources`, street_retro.rs) the beads in white and yellow lane paint, where
            // it is not worn to the asphalt; the coloured resin surfacing carries none
            if (TRUE_SOURCES && paint_kind == 7u && !post && !is_colored_lane) {
                sky_retro = vec4<f32>(clamp((s.albedo - vec3<f32>(0.10)) / 0.55, vec3<f32>(0.0), vec3<f32>(1.0)), 2.0);
            }
// sf:PROCEDURAL_AA+
            if (paint_kind == 7u && !post && !area && gg > 0.0025) {
                let an_p = in.aux.y * 6.35;
                if (an_p >= 0.0 && an_p <= 1.0) {
                    let fw_an = (abs(cc0_daux.x) + abs(cc0_daux.y)) * 6.35 * street_grad_scale();
                    let stripe_cov = clamp(aa_smooth_step(0.0, an_p, fw_an) - aa_smooth_step(1.0, an_p, fw_an), 0.0, 1.0);
                    let wet_pa = select(0.0, clamp(skyu.wet.x, 0.0, 1.0), sky_on(skyu.flags.x, SKY_WET));
                    let road_base = CC0_ASPHALT_TINT * CC0_ASPHALT_ALBEDO * mix(1.0, 0.58, wet_pa);
                    s.albedo = mix(road_base, s.albedo, stripe_cov);
                    s.rough = clamp(sqrt(s.rough * s.rough + (1.0 - stripe_cov) * 0.25), 0.04, 1.0);
                }
            }
// sf:end
        } else {
            s.rough = ST_CONCRETE_ROUGHNESS;
            s.env = ENV_SIDEWALK;
// sf:STREET_BANK_PBR-
            if (SF_AAA_DETAIL && paint_kind == 7u) {
                cc0_verge_bank(&s, in.world, n, dpx, dpy);
            }
// sf:end
// sf:STREET_BANK_PBR+
            // (`--no-street-bank-pbr` off) the banks and retaining faces in their 4K sets at every tier
            if (paint_kind == 7u) {
                cc0_verge_bank(&s, in.world, n, dpx, dpy);
            }
// sf:end
// sf:STREETSCAPE_LOOK+
            if (SF_STREETSCAPE_LOOK && paint_kind == 7u) {
                // Physical sidewalk↔grass/verge seam-contact shading: crevice AO, fine soil/silt/moss
                // transition, and subtle edge micro-bevel breaking 0 mm CAD knife-edges while preserving grain.
                let fw_v = max(length(dpx), length(dpy));
                let keep_v = 1.0 - smoothstep(0.015, 0.14, fw_v);
                let kd_v = max(in.aux.y * 6.35, 0.0);
                let edge_v = 1.0 - smoothstep(0.0, 0.22, kd_v);
                let tight_v = 1.0 - smoothstep(0.0, 0.055 + 0.5 * fw_v, kd_v);
                let soil_n = st_noise(in.world.xz * 3.4 + vec2<f32>(4.7, 9.1)) * 0.60
                    + st_noise(in.world.xz * 12.5 + vec2<f32>(in.world.y * 5.0, 2.3)) * 0.40;
                let grit_v = edge_v * smoothstep(0.28, 0.78, soil_n);
                let moss_v = edge_v * smoothstep(0.56, 0.86, st_noise(in.world.xz * 5.2 + vec2<f32>(11.3, 3.7))) * (0.55 + 0.45 * keep_v);
                let slope_v = 1.0 - clamp(n.y, 0.0, 1.0);
                s.albedo = s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.64, 0.56), grit_v * 0.44)
                    * mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.62, 0.40), moss_v * 0.38);
                s.ao = s.ao * (1.0 - 0.36 * tight_v * keep_v - 0.14 * grit_v - 0.12 * smoothstep(0.15, 0.65, slope_v));
                s.rough = clamp(s.rough + 0.08 * grit_v + 0.06 * moss_v, 0.68, 0.98);
            }
// sf:end
        }
    }
    return s;
}

// ---- facade-test: a facade drawn by the shader alone on the envelope box ----
// No geometry is added: the wall stays one flat quad. Per bay and storey the
// shader ray-casts a rectangular recess (jambs, head, sill face, a pane set
// back in it with the kit's room behind the glass), and paints the casing,
// sill, hood, belt course, cornice and plinth with fake relief (tilted
// normals, contact shade, a sun shadow inside the recess).
fn ft_cov(d: f32, w: f32) -> f32 {
    return clamp(0.5 - d / max(w, 1e-4), 0.0, 1.0);
}
// sf:TAA_POLISH+
/// Analytic box-filtered coverage of a mullion/sash bar `[-hw, +hw]` over pixel footprint `w`:
/// integrates smoothly to `2 * hw / w` when sub-pixel so distant windows never shimmer in motion.
fn ft_bar_cov(u: f32, hw: f32, w: f32) -> f32 {
    let fw = max(w, 1e-4);
    let lo = max(u - 0.5 * fw, -hw);
    let hi = min(u + 0.5 * fw, hw);
    return clamp(max(hi - lo, 0.0) / fw, 0.0, 1.0);
}
// sf:end

fn ft_rect(p: vec2<f32>, c: vec2<f32>, h: vec2<f32>) -> f32 {
    let q = abs(p - c) - h;
    return max(q.x, q.y);
}

fn ft_h(x: f32) -> f32 {
    return fract(sin(x * 12.9898 + 4.1) * 43758.5453);
}

fn ft_facade(s: ptr<function, Surface>, m: ptr<function, Material>, world: vec3<f32>, n: vec3<f32>, uv: vec2<f32>, du: vec2<f32>, object: u32, drx: vec3<f32>, dry: vec3<f32>) {
    let ob = objects[object];
    let d = fa_drivers(fa_ages[ob.lod_group]);
    let local_y = world.y - d.base_y;
    if (local_y < 0.0) {
        return;
    }
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let t = normalize(vec3<f32>(-n.z, 0.0, n.x));
    let top = ob.max.y;
    var sh = 3.2;
    if (uv.y > 0.04) {
        sh = clamp(local_y / uv.y, 2.2, 7.0);
    }
    // Metres a pixel covers along the wall and up it.
    let fw = vec2<f32>(abs(dot(drx, t)) + abs(dot(dry, t)), abs(drx.y) + abs(dry.y));
    let fwm = max(fw.x, fw.y);
    let along = dot(world, t);
    let wall = (*s).albedo;
    let luma = dot(wall, vec3<f32>(0.2126, 0.7152, 0.0722));
    let h1 = ft_h(d.seed);
    let h2 = ft_h(d.seed + 17.0);
    var trim = mix(vec3<f32>(0.70, 0.68, 0.62), vec3<f32>(0.58, 0.56, 0.52), h1);
    if (luma > 0.4) {
        trim = mix(vec3<f32>(0.84, 0.83, 0.78), wall * 0.42, step(0.62, h2));
    }
    var col = wall;
    var rough = (*s).rough;
    var metal = (*s).metal;
    var nrm = (*s).n;
    var occ = 1.0;
    var sun_cut = 0.0;

    // The key light in the wall's frame (along, up, out of the wall).
    let l = look.key_dir.xyz;
    let sl = vec3<f32>(dot(l, t), l.y, dot(l, n));
    let vdir = normalize(world - frame.cam_pos.xyz);
    let dir = vec3<f32>(dot(vdir, t), vdir.y, -dot(vdir, n));
    let dz = max(dir.z, 0.06);

    // Plinth.
    col = col * mix(0.7, 1.0, smoothstep(0.32, 0.4, local_y));

    let storeys = max(1.0, floor((top - d.base_y) / sh + 0.5));
    let k = clamp(floor(uv.y), 0.0, storeys - 1.0);
    let y = local_y - k * sh;
    let ground = k < 0.5;

    // Belt course over the ground floor, and its shade below.
    if (storeys > 1.5) {
        if (k > 0.5 && k < 1.5) {
            let c = ft_cov(y - 0.16, fw.y);
            col = mix(col, trim, c);
            rough = mix(rough, 0.55, c);
            nrm = normalize(mix(nrm, n + up * (0.9 * smoothstep(0.11, 0.16, y)), c));
        } else if (ground) {
            occ = occ * mix(0.55, 1.0, smoothstep(0.0, 0.16, sh - y));
        }
    }

    let has_bays = (abs(du.x) + abs(du.y)) * 14.0 > fw.x && uv.x > 1e-3;
    if (has_bays) {
        let bay = floor(uv.x);
        let x = (uv.x - bay - 0.5) * 2.8;
        let bh = ft_h(bay * 3.7 + d.seed * 1.3);
        var hw = 0.5 + 0.1 * floor(h2 * 3.0);
        var y0 = 0.85;
        var y1 = min(sh - 0.55, 2.65);
        var depth = 0.17;
        var cw = 0.11;
        var kind = 0;
        if (ground) {
            if (bh < 0.3) {
                kind = 2;
                hw = 0.5;
                y0 = 0.03;
                y1 = 2.15;
                depth = 0.28;
            } else {
                kind = 1;
                hw = 0.98;
                y0 = 0.55;
                y1 = min(sh - 0.6, 2.7);
                depth = 0.13;
                cw = 0.07;
            }
        }
        let p = vec2<f32>(x, y);
        let c = vec2<f32>(0.0, (y0 + y1) * 0.5);
        let half = vec2<f32>(hw, (y1 - y0) * 0.5);
        let sd = ft_rect(p, c, half);
        if (sd < 0.0) {
            // Inside the opening: the ray runs into the recess.
            let hit = p + dir.xy / dz * depth;
            var tau = depth;
            var at = hit;
            if (ft_rect(hit, c, half) < 0.0) {
                let fr = select(0.055, 0.09, kind == 2);
                let sdg = ft_rect(hit, c, half - vec2<f32>(fr));
                var pane = ft_cov(sdg, fwm);
                if (kind == 0) {
                    var bar = ft_cov(abs(hit.y - c.y) - 0.022, fw.y);
// sf:TAA_POLISH+
                    bar = select(bar, ft_bar_cov(hit.y - c.y, 0.022, fw.y), (u32(look.fog_color.w + 0.5) & 1u) != 0u);
// sf:end
// sf:PROCEDURAL_AA+
                    bar = clamp(aa_smooth_step(-0.022, hit.y - c.y, fw.y) - aa_smooth_step(0.022, hit.y - c.y, fw.y), 0.0, 1.0);
// sf:end
                    pane = pane * (1.0 - bar);
                } else if (kind == 1) {
                    var bar = ft_cov(abs(hit.x) - 0.025, fw.x);
// sf:TAA_POLISH+
                    bar = select(bar, ft_bar_cov(hit.x, 0.025, fw.x), (u32(look.fog_color.w + 0.5) & 1u) != 0u);
// sf:end
// sf:PROCEDURAL_AA+
                    bar = clamp(aa_smooth_step(-0.025, hit.x, fw.x) - aa_smooth_step(0.025, hit.x, fw.x), 0.0, 1.0);
// sf:end
                    pane = pane * (1.0 - bar);
                }
                col = trim * 0.96;
                rough = 0.5;
                metal = 0.0;
                nrm = n;
                if (kind == 2) {
                    // A panelled door: its paint, two sunk panels.
                    let hue = ft_h(bay + d.seed * 0.7);
                    var paint = vec3<f32>(0.10, 0.16, 0.13);
                    if (hue > 0.66) {
                        paint = vec3<f32>(0.24, 0.06, 0.05);
                    } else if (hue > 0.33) {
                        paint = vec3<f32>(0.07, 0.10, 0.18);
                    }
                    let pa = ft_rect(hit, vec2<f32>(0.0, y0 + 0.55), vec2<f32>(hw - 0.2, 0.36));
                    let pb = ft_rect(hit, vec2<f32>(0.0, y0 + 1.5), vec2<f32>(hw - 0.2, 0.42));
                    let sunk = max(ft_cov(pa, fwm), ft_cov(pb, fwm));
                    var rim = smoothstep(0.03, 0.0, abs(min(pa, pb)));
// sf:PROCEDURAL_AA+
                    let rim_d = min(pa, pb);
                    rim = clamp(aa_smooth_step(-0.015, rim_d, fwm) - aa_smooth_step(0.015, rim_d, fwm), 0.0, 1.0);
// sf:end
                    col = mix(trim * 0.96, paint * mix(1.0, 0.8, sunk) * mix(1.0, 0.6, rim), pane);
                    rough = mix(0.5, 0.35, pane);
                } else if (pane > 0.0) {
                    let size = half * 2.0;
                    let seed = ft_h(bay * 7.3 + k * 13.1 + d.seed);
                    let shop = select(0.0, 1.0, kind == 1);
                    let r = rm_room(hit - (c - half), size, dir, vec4<f32>(seed, shop, 0.0, length(world - frame.cam_pos.xyz)), vec2<f32>(ft_h(d.seed + 3.0), d.base_y + k * sh + y0), look.rooms_env, look.rooms_work, true, true);
                    var glass = vec3<f32>(0.5, 0.56, 0.58);
                    var gm = 0.9;
                    glass = mix(glass, r.day.xyz, r.day.w);
                    gm = mix(gm, gm * 0.3, r.day.w);
                    col = mix(col, glass, pane);
                    rough = mix(rough, 0.06, pane);
// sf:TAA_POLISH+
                    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u) {
                        // Filter sub-pixel glass/mullion specular sparkle on distant facades.
                        let mul_s2 = min(0.14, 0.25 * pane * (1.0 - pane) + smoothstep(0.08, 0.35, fwm) * 0.04);
                        rough = lk_spec_aa_rough(rough, mul_s2);
                    }
// sf:end
                    metal = mix(metal, gm, pane);
                    rm_emit = r.night * pane;
                    if (pane > 0.5) {
                        (*m).flags = ((*m).flags | F_GLASS) & ~FA_KIT_WEATHER;
                    }
                }
            } else {
                // The reveal: the jamb, the head or the sill's top.
                var tx = 1e9;
                var ty = 1e9;
                if (abs(dir.x) > 1e-4) {
                    tx = (sign(dir.x) * hw - x) * dz / dir.x;
                }
                if (abs(dir.y) > 1e-4) {
                    ty = (select(y0, y1, dir.y > 0.0) - y) * dz / dir.y;
                }
                tau = clamp(min(tx, ty), 0.0, depth);
                at = p + dir.xy / dz * tau;
                if (tx < ty) {
                    nrm = -sign(dir.x) * t;
                } else {
                    nrm = -sign(dir.y) * up;
                }
                col = select(trim * 0.92, wall, kind == 1);
                rough = 0.6;
                metal = 0.0;
                occ = occ * mix(0.95, 0.55, tau / depth);
            }
            // The key light inside the recess: lit only where the ray to it clears the opening.
            if (sl.z > 0.02) {
                let q = at + sl.xy / sl.z * tau;
                sun_cut = 1.0 - ft_cov(ft_rect(q, c, half), 0.025);
            }
        } else {
            // The wall round the opening: casing, sill, hood.
            let cas = ft_cov(sd - cw, fwm);
            if (cas > 0.0) {
                let q = abs(p - c) - half;
                var g = vec2<f32>(sign(p.x - c.x), 0.0);
                if (q.y > q.x) {
                    g = vec2<f32>(0.0, sign(p.y - c.y));
                }
                let bevel = smoothstep(cw - 0.03, cw, sd);
                col = mix(col, trim, cas);
                rough = mix(rough, 0.52, cas);
                metal = mix(metal, 0.0, cas);
                nrm = normalize(mix(nrm, n + (t * g.x + up * g.y) * (0.95 * bevel), cas));
                occ = mix(occ, 1.0, cas);
            } else {
                occ = occ * mix(0.72, 1.0, smoothstep(cw, cw + 0.07, sd));
            }
            if (kind != 2) {
                let sw = hw + cw + 0.06;
                let sill = ft_cov(ft_rect(p, vec2<f32>(0.0, y0 - 0.05), vec2<f32>(sw, 0.05)), fwm);
                col = mix(col, trim * 1.04, sill);
                rough = mix(rough, 0.5, sill);
                nrm = normalize(mix(nrm, n + up * (1.1 * smoothstep(y0 - 0.035, y0, y)), sill));
                // Under the sill: its shade, and the run-off at its ends.
                let below = y0 - 0.1 - y;
                if (below > 0.0 && abs(x) < sw) {
                    occ = occ * mix(0.5, 1.0, smoothstep(0.0, 0.17, below));
                }
                if (below > 0.0) {
                    let e = abs(abs(x) - (hw + cw));
                    let streak = exp(-e / 0.045) * exp(-below / 0.9) * (0.5 + 0.5 * fa_noise(vec2<f32>(along * 9.0, world.y * 1.3), 5.0));
                    col = col * (1.0 - 0.3 * streak);
                }
            }
            if (kind == 0) {
                let hood = ft_cov(ft_rect(p, vec2<f32>(0.0, y1 + cw + 0.045), vec2<f32>(hw + cw + 0.07, 0.045)), fwm);
                col = mix(col, trim, hood);
                nrm = normalize(mix(nrm, n + up * (0.9 * smoothstep(y1 + cw + 0.06, y1 + cw + 0.09, y)), hood));
                let under = y1 + cw - y;
                if (under > 0.0 && under < 0.06 && abs(x) < hw + cw) {
                    occ = occ * mix(0.6, 1.0, under / 0.06);
                }
            }
        }
    }

    // Cornice: fascia, cove, bed mould, dentils, and its shade on the wall.
    let dt = top - world.y;
    let ch = 0.62;
    if (dt < ch + 0.5) {
        let c = ft_cov(dt - ch, fw.y);
        var cc = trim;
        var cn = n;
        var co = 1.0;
        if (dt > 0.14 && dt < 0.34) {
            let q = (dt - 0.14) / 0.2;
            cn = normalize(n * (0.25 + q) - up * (1.0 - q));
            co = mix(0.5, 1.0, q);
        } else if (dt >= 0.34 && dt < 0.46) {
            cc = trim * 0.93;
            cn = normalize(n + up * (0.8 * smoothstep(0.37, 0.34, dt)));
        } else if (dt >= 0.46) {
            let gcell = abs(fract(along / 0.26) - 0.5) * 0.26;
            var block = ft_cov(gcell - 0.07, fw.x);
// sf:PROCEDURAL_AA+
            block = aa_filtered_line(along / 0.26 + 0.5, 0.14 / 0.26, fw.x / 0.26);
// sf:end
            cc = mix(trim * 0.3, trim, block);
            co = mix(0.8, 1.0, block);
        }
        col = mix(col, cc, c);
        rough = mix(rough, 0.55, c);
        metal = mix(metal, 0.0, c);
        nrm = normalize(mix(nrm, cn, c));
        occ = mix(occ * mix(0.5, 1.0, smoothstep(ch, ch + 0.45, dt)), co, c);
        sun_cut = mix(sun_cut, 0.0, c);
    }

    // The recess's sun shadow as a darkening where the wall faces the key light.
    let facing = smoothstep(0.0, 0.2, sl.z);
    col = col * mix(1.0, 0.4, sun_cut * facing);
    (*s).albedo = col * mix(1.0, occ, 0.55);
    (*s).ao = (*s).ao * occ;
    (*s).rough = clamp(rough, 0.03, 1.0);
    (*s).metal = metal;
    (*s).n = nrm;
}

// facade clutter: a sign's face lit from inside (64..95) or a neon tube (96..127);
// the low five bits are its switch roll against the shops' lit share
// (`look.rooms_env.z`, the share the shop windows light by), by dusk
// (`rooms_env.x`). Its colour is its own paint. Storefront signs measure
// 40-450 cd/m2 against lit windows' ~6-50 (Lighting Research Center 2006; the
// reference sheet 3.7). Stage S1 lowered the face's gain from W3's 1.1 (about
// 4x a lit pane, rooms.wgsl caps one near 0.24, which the tone curve clipped to
// a flat white panel) to about 1.5x a pane, the colour kept under the clip;
// the letters of a back-lit sign glow brighter than its face (channel letters
// over a dim face, LRC's "letters 40-230" against an unlit wall), and a neon
// tube about 9x a pane over a faint glow on its board.
const FC_BOX_GAIN: f32 = 0.5;
const FC_LETTER_GAIN: f32 = 1.05;
const FC_BACK_GAIN: f32 = 0.035;
const FC_NEON_GAIN: f32 = 2.2;
const FC_HALO_GAIN: f32 = 0.3;
// INFERRED: the dimmest open shop window's luminance (cd/m2; N1's bars, 16 / 1.5),
// the level at which a shop light reads as the shop open (sky.rs `shop_k`).
const FC_SHOP_OPEN_L: f32 = 10.0;
// (`--look cinematic`, stage L2) the signs raised into the reference's range:
// a lit face ~40, letters ~80, a neon tube ~165 cd/m2 against lit windows'
// ~6 and the lamp pools' ~1 (sheet 3.3, 3.7: storefront signs 40-450), the
// default's gains (a face ~12, a tube ~55 cd/m2 at a pane's ~6) x 3.
const FC_CINE_SIGN_GAIN: f32 = 3.0;

// How lit a sign is, 0..1 by dusk. With the shop windows' lights (`--shop-light`,
// sky flag SKY_SHOPS) within their reach: where the light of the shop at `p`
// (its front facing `n`) is on (rooms.wgsl `rm_shop_light`), dimmed to the
// security level a closed shop keeps; dark over a dark shop. Past their reach
// (a per-sign hashed hand-over across the rooms' fade, as the panes do) and
// without them: `roll` against the shops' lit share (W3's rule).
fn fc_lit(p: vec3<f32>, n: vec3<f32>, roll: f32) -> f32 {
    let dusk = look.rooms_env.x;
    var lit = step(roll, look.rooms_env.z);
    if (SF_SHOP_LIGHT && (skyu.flags.x & SKY_SHOPS) != 0u && dusk > 0.0) {
        let reach = select(SHOP_REACH_NEAR, SHOP_REACH_FAR, (skyu.flags.x & SKY_SHOPS_FAR) != 0u);
        let fade = rm_ss(SHOP_ROOM_FADE * reach, reach, length(p - skyu.eye.xyz));
        if (fract(roll * 7.31 + 0.37) >= fade) {
            let sl = rm_shop_light(p, n);
            let open = dot(sl.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) / max(FC_SHOP_OPEN_L * skyu.bloom_w2.z * dusk, 1e-6);
            lit = sl.w * clamp(open, 0.0, 1.0);
        }
    }
    return lit * dusk;
}

// A sign's light this fragment: its emission when lit, and what `fc_lit` asks.
struct FcGlow {
    emit: vec3<f32>,
    q: vec3<f32>,
    n: vec3<f32>,
    roll: f32,
};

// W3's glow code (a sign drawn without words): its own paint lit, its shop
// looked up a little under the fragment on the face's own front.
fn fc_glow(albedo: vec3<f32>, code: f32, world: vec3<f32>, n_raw: vec3<f32>) -> FcGlow {
    let k = round(code * 127.0);
    let neon = k >= 95.5;
    var g: FcGlow;
    g.roll = (k - select(64.0, 96.0, neon)) / 31.0;
    let neon_gain = select(FC_NEON_GAIN, FC_NEON_GAIN * 1.48, SF_AAA_DETAIL);
    let box_gain = select(FC_BOX_GAIN, FC_BOX_GAIN * 1.16, SF_AAA_DETAIL);
    var col = albedo;
    if (SF_AAA_DETAIL && neon) {
        let m = max(max(col.r, col.g), max(col.b, 1e-4));
        col = pow(col / m, vec3<f32>(1.28)) * max(m, 0.65);
    }
// sf:AGED_SIGNS+
    if (SF_AGED_SIGNS) {
        // Per-sign coastal aging & acrylic diffuser dimming on non-lettered fascia/blade signs.
        let sh = fract(sin(dot(floor(world.xz * 0.5), vec2<f32>(127.1, 311.7)) + k * 0.73) * 43758.5453);
        let drip = st_noise(vec2<f32>((world.x + world.z) * 4.5 + sh * 9.0, world.y * 1.6));
        let haze = 0.82 + 0.22 * sh;
        col = mix(col, col * vec3<f32>(1.04, 1.00, 0.90), (1.0 - sh) * 0.18) * (1.0 - 0.16 * smoothstep(0.55, 0.88, drip));
        col = col * haze;
    }
// sf:end
    g.emit = col * select(box_gain, neon_gain, neon);
    if (SS_SIGNS_LIT) {
        let tube_hue = col / max(max(col.r, col.g), max(col.b, 1e-4));
        g.emit = select(col * (SS_FACE / SS_CD_PER_GAIN), tube_hue * (SS_TUBE / SS_CD_PER_GAIN), neon);
    }
    g.q = world - vec3<f32>(0.0, 1.2, 0.0);
    g.n = vec3<f32>(n_raw.x, 0.0, n_raw.z);
    return g;
}

// ---- shop sign lettering (stage S1, `--facade-clutter`; eo-kit clutter.rs) ----
// A lettered quad's vertex: rgb = (u, v of its text box, the atlas cell), the
// normal's y and w = the rest (`LetterCode::bytes`); w is negative, which no
// other non-glass kit vertex is. Its normal's own y is 0 (a vertical face).
// The fields' paint (eo-kit `sign_field_tint`: SIGN_FIELDS at three fades, then
// the neon board) as bytes, and the inks (`SIGN_INKS`, sRGB bytes): an eo-render
// test keeps both equal to eo-kit's.
const SGN_FIELD_COUNT: u32 = 37u;
const SGN_FIELDS = array<vec3<f32>, 37>(
    vec3<f32>(195.0, 36.0, 44.0), vec3<f32>(246.0, 240.0, 227.0), vec3<f32>(27.0, 45.0, 88.0), vec3<f32>(33.0, 34.0, 35.0),
    vec3<f32>(237.0, 189.0, 46.0), vec3<f32>(33.0, 108.0, 70.0), vec3<f32>(217.0, 88.0, 35.0), vec3<f32>(133.0, 45.0, 128.0),
    vec3<f32>(40.0, 124.0, 185.0), vec3<f32>(233.0, 225.0, 197.0), vec3<f32>(166.0, 22.0, 81.0), vec3<f32>(67.0, 67.0, 74.0),
    vec3<f32>(204.0, 79.0, 83.0), vec3<f32>(244.0, 238.0, 226.0), vec3<f32>(73.0, 86.0, 118.0), vec3<f32>(78.0, 78.0, 77.0),
    vec3<f32>(237.0, 198.0, 85.0), vec3<f32>(78.0, 135.0, 103.0), vec3<f32>(222.0, 119.0, 77.0), vec3<f32>(156.0, 86.0, 148.0),
    vec3<f32>(83.0, 147.0, 194.0), vec3<f32>(234.0, 226.0, 203.0), vec3<f32>(182.0, 69.0, 112.0), vec3<f32>(104.0, 103.0, 107.0),
    vec3<f32>(213.0, 118.0, 119.0), vec3<f32>(243.0, 237.0, 225.0), vec3<f32>(115.0, 124.0, 145.0), vec3<f32>(119.0, 117.0, 114.0),
    vec3<f32>(237.0, 207.0, 121.0), vec3<f32>(119.0, 160.0, 133.0), vec3<f32>(226.0, 148.0, 114.0), vec3<f32>(176.0, 124.0, 167.0),
    vec3<f32>(123.0, 169.0, 201.0), vec3<f32>(235.0, 228.0, 207.0), vec3<f32>(196.0, 110.0, 140.0), vec3<f32>(139.0, 136.0, 137.0),
    vec3<f32>(31.0, 34.0, 39.0),
);
const SGN_INKS = array<vec3<f32>, 6>(
    vec3<f32>(240.0, 232.0, 214.0), vec3<f32>(24.0, 24.0, 26.0), vec3<f32>(222.0, 172.0, 52.0),
    vec3<f32>(196.0, 34.0, 38.0), vec3<f32>(236.0, 92.0, 160.0), vec3<f32>(44.0, 92.0, 196.0),
);
// eo-kit `SIGN_BLEACH` (sRGB bytes) and `SIGN_FADES`: an ink fades with its field.
const SGN_BLEACH: vec3<f32> = vec3<f32>(214.0, 206.0, 192.0);
// (u, v) of the text box the r and g bytes span (`LETTER_UV_MIN`, `LETTER_UV_SPAN`).
const SGN_UV_MIN: f32 = -7.5;
const SGN_UV_SPAN: f32 = 16.0;
const SGN_LIT_LETTERS: u32 = 1u;
const SGN_LIT_FACE: u32 = 2u;
const SGN_NEON: u32 = 3u;

struct SgnCode {
    cell: u32,
    mode: u32,
    query: u32,
    ink: u32,
    field: u32,
    emblem: u32,
};

fn sgn_decode(ny: f32, nw: f32, cell: f32) -> SgnCode {
    var c = u32((i32(round(ny * 127.0)) + 127) * 127 + (-i32(round(nw * 127.0)) - 1));
    var o: SgnCode;
    o.field = c % SGN_FIELD_COUNT;
    c = c / SGN_FIELD_COUNT;
    o.ink = c % 6u;
    c = c / 6u;
    o.query = c % 3u;
    c = c / 3u;
    o.mode = c % 4u;
    o.emblem = c / 4u;
    o.cell = u32(round(cell * 255.0));
    return o;
}

// Coverage of a signed distance `d` (text heights) over a pixel of `fw`.
fn sgn_cov(d: f32, fw: f32) -> f32 {
    return clamp(0.5 - d / fw, 0.0, 1.0);
}

fn sgn_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

// A lettered sign's face: the word (atlas fill, or its neon tubes and their
// glow), the emblem beside it or the border round it (as eo-kit's planner
// leaves room for them: centred 0.6 text heights past the box's end, 0.42
// across; a border 0.25 and 0.18 out), painted in its ink over the field,
// faded with it. `t` the text box (u, v), `du`, `dv` their screen
// derivatives. Returns its light when lit (the shop looked up under the box's
// centre, on the front `query` names) for `fc_lit`.
fn sgn_sign(s: ptr<function, Surface>, g: SgnCode, t: vec2<f32>, du: vec2<f32>, dv: vec2<f32>, world: vec3<f32>, n_raw: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, group: u32) -> FcGlow {
    // the sign's plane per unit u and v from the screen derivatives (u, v run
    // affinely over the quad), so the box's centre and size are known here.
    let det = du.x * dv.y - du.y * dv.x;
    var pu = vec3<f32>(0.0);
    var pv = vec3<f32>(0.0);
    if (abs(det) > 1e-12) {
        pu = (dpx * dv.y - dpy * dv.x) / det;
        pv = (dpy * du.x - dpx * du.y) / det;
    }
    let aspect = clamp(length(pu) / max(length(pv), 1e-4), 0.25, 40.0);
    // the letters: fill and tube; with no font installed (a 1 x 1 stand-in) a band, W3's design.
    var cov = vec2<f32>(0.0);
    var halo = 0.0;
    let inside = all(t > vec2<f32>(0.0)) && all(t < vec2<f32>(1.0));
    let x = (t.x - 0.5) * aspect;
    let y = t.y - 0.5;
    let fw = max(length(dv), 1e-4);
    if (inside && textureDimensions(sgn_atlas).x > 1u) {
        let at = vec2<f32>(t.x, 1.0 - t.y);
        let gx = vec2<f32>(du.x, -dv.x);
        let gy = vec2<f32>(du.y, -dv.y);
        cov = textureSampleGrad(sgn_atlas, kit_sampler, at, i32(g.cell), gx, gy).rg;
        if (g.mode == SGN_NEON) {
            // the tubes' glow on their board: the tube mask a few levels down.
            let spread = select(10.0, 3.5, SS_SIGNS_LIT); // (`--shop-signs-lit`: close about the tube)
            halo = textureSampleGrad(sgn_atlas, kit_sampler, at, i32(g.cell), gx * spread, gy * spread).g;
        }
    } else if (inside) {
        cov = vec2<f32>(sgn_cov(sgn_box(vec2<f32>(x, y), vec2<f32>(0.46 * aspect, 0.09), 0.0), fw));
    }
    // the emblem (1..6: disc, ring, diamond; odd on the left) or the border (7).
    var d = 1e3;
    if (g.emblem == 7u) {
        d = abs(sgn_box(vec2<f32>(x, y), vec2<f32>(0.5 * aspect + 0.25, 0.68), 0.12)) - 0.035;
    } else if (g.emblem > 0u) {
        let e = vec2<f32>(x - select(1.0, -1.0, (g.emblem & 1u) == 1u) * (0.5 * aspect + 0.6), y);
        let kind = (g.emblem - 1u) / 2u;
        if (kind == 0u) {
            d = length(e) - 0.42;
        } else if (kind == 1u) {
            d = abs(length(e) - 0.33) - 0.09;
        } else {
            d = (abs(e.x) + abs(e.y)) * 0.7071 - 0.3;
        }
    }
    let shape_tube = select(abs(d + 0.035) - 0.035, d, g.emblem == 7u);
    let letters = max(cov.x, sgn_cov(d, fw));
    let tube = max(cov.y, sgn_cov(shape_tube, fw));
    halo = max(halo, 0.4 * clamp(1.0 - max(shape_tube, 0.0) / 0.3, 0.0, 1.0));
    // the ink, faded with its field.
    let fade = select(f32(g.field / 12u) * 0.16, 0.0, g.field >= 36u);
    let ink_s = mix(SGN_INKS[min(g.ink, 5u)], SGN_BLEACH, fade) / 255.0;
    let ink = pow(ink_s, vec3<f32>(2.2));
    var o: FcGlow;
    if (g.mode == SGN_NEON) {
        // glass tubes, pale by day; by night their colour at full strength
        // (the tone curve whitens the core) and a glow on the dark board.
        var neon = pow(ink / max(max(ink.x, ink.y), max(ink.z, 1e-4)), vec3<f32>(1.3));
        var n_gain = FC_NEON_GAIN;
        var h_gain = FC_HALO_GAIN;
        if (SF_AAA_DETAIL) {
            // Vivid multi-hue SF storefront & blade neon tubes (ruby, rose-magenta, cyan-cobalt, emerald-mint, warm amber)
            let nh = (group * 2654435761u ^ g.cell * 2246822519u ^ g.ink * 3266489917u) % 6u;
            if (g.ink == 5u) {
                neon = select(vec3<f32>(0.10, 0.56, 1.0), vec3<f32>(0.08, 0.92, 0.88), (nh & 1u) != 0u);
            } else if (g.ink == 4u) {
                neon = select(vec3<f32>(1.0, 0.16, 0.58), vec3<f32>(0.96, 0.24, 0.92), (nh & 1u) != 0u);
            } else if (g.ink == 3u) {
                neon = select(vec3<f32>(1.0, 0.12, 0.10), vec3<f32>(1.0, 0.28, 0.08), (nh & 1u) != 0u);
            } else if (g.ink == 2u) {
                neon = select(vec3<f32>(1.0, 0.64, 0.10), vec3<f32>(0.14, 0.96, 0.44), nh == 0u || nh == 3u);
            } else if (g.ink == 0u) {
                neon = select(vec3<f32>(0.92, 0.97, 1.0), vec3<f32>(1.0, 0.84, 0.52), (nh & 1u) != 0u);
            }
            n_gain = FC_NEON_GAIN * 1.55;
            h_gain = FC_HALO_GAIN * 1.48;
        }
        (*s).albedo = mix((*s).albedo, mix(vec3<f32>(0.5), neon * 0.6, 0.4), tube);
        (*s).rough = mix((*s).rough, 0.15, tube);
        o.emit = neon * (tube * n_gain + halo * h_gain);
        if (SS_SIGNS_LIT) {
            let hue = neon / max(max(neon.r, neon.g), max(neon.b, 1e-4));
            let glow = SS_HALO * smoothstep(0.02, 0.3, halo) * (1.0 - tube);
            o.emit = hue * ((tube + glow) * SS_TUBE / SS_CD_PER_GAIN);
        }
    } else {
        let field = (*s).albedo;
        (*s).albedo = mix(field, ink * 0.9, letters);
        if (g.mode == SGN_LIT_LETTERS) {
            let l_gain = select(FC_LETTER_GAIN, FC_LETTER_GAIN * 1.38, SF_AAA_DETAIL);
            o.emit = ink * letters * l_gain + field * FC_BACK_GAIN;
        } else {
            // lit through: brightest between the lamps, falling off toward the edges.
            let b_gain = select(FC_BOX_GAIN, FC_BOX_GAIN * 1.15, SF_AAA_DETAIL);
            o.emit = (*s).albedo * b_gain * (1.0 - 0.25 * smoothstep(0.3, 0.85, abs(y)));
        }
        if (SS_SIGNS_LIT) {
            // light letters on a coloured field, or dark letters on a lit one
            let dark_ink = dot(ink, vec3<f32>(0.2126, 0.7152, 0.0722)) < 0.15;
            if (g.mode == SGN_LIT_LETTERS && !dark_ink) {
                o.emit = (ink * (letters * SS_LETTERS) + field * ((1.0 - letters) * SS_FIELD)) / SS_CD_PER_GAIN;
            } else if (g.mode == SGN_LIT_LETTERS) {
                o.emit = field * ((1.0 - letters) * SS_FACE / SS_CD_PER_GAIN);
            } else {
                o.emit = (*s).albedo * (SS_FACE / SS_CD_PER_GAIN * (1.0 - 0.25 * smoothstep(0.3, 0.85, abs(y))));
            }
        }
    }
    if (g.mode == 0u) {
        o.emit = vec3<f32>(0.0);
    }
// sf:AGED_SIGNS+
    if (SF_AGED_SIGNS) {
        // Physically grounded SF storefront fascia & blade sign weathering:
        // top-rim rain-drip soot, corner steel-bracket gravity rust streaks, coastal perimeter frame
        // oxidation, dusty acrylic interior bottom lip, acrylic surface crazing, and per-sign
        // roughness/diffuser & aged neon tube variance (compiled out completely when off).
        let s_age = fract(sin(f32(group & 65535u) * 12.9898 + f32(g.cell) * 78.233 + f32(g.field) * 37.719) * 43758.5453);
        let s_phase = fract(s_age * 17.31 + 0.19);
        let uv_c = clamp(t, vec2<f32>(0.0), vec2<f32>(1.0));
        let d_top = max(1.0 - uv_c.y, 0.0);
        let d_bot = uv_c.y;
        let d_side = min(uv_c.x, 1.0 - uv_c.x);
        let d_edge = min(d_side, min(d_top, d_bot));
        let drip_n = st_noise(vec2<f32>(uv_c.x * 16.0 * max(aspect * 0.25, 0.6) + s_phase * 13.0, uv_c.y * 2.4)) * 0.62
            + st_noise(vec2<f32>(uv_c.x * 42.0 + s_age * 7.0, uv_c.y * 5.2)) * 0.38;
        let top_drip = exp(-d_top * mix(4.2, 2.4, s_age)) * smoothstep(0.32, 0.78, drip_n) * (0.45 + 0.55 * s_age);
        let top_rim = 1.0 - smoothstep(0.0, 0.08, d_top);
        let bot_dust = (1.0 - smoothstep(0.0, 0.16, d_bot)) * (0.45 + 0.55 * drip_n) * (0.35 + 0.65 * s_age);
        let frame_ox = (1.0 - smoothstep(0.0, 0.06, d_edge)) * smoothstep(0.38, 0.80, st_noise(uv_c * 24.0 + s_phase * 11.0)) * (0.35 + 0.65 * s_age);
        // Corner steel mounting-bracket downward iron-oxide rust streaks strictly near upper left/right frame corners.
        let brk_rust = (1.0 - smoothstep(0.01, 0.085, d_side))
            * exp(-d_top * mix(5.5, 2.8, s_age))
            * smoothstep(0.36, 0.80, drip_n)
            * smoothstep(0.35, 0.85, s_age);
        let grime = clamp(top_drip * 0.78 + top_rim * 0.26, 0.0, 1.0);
        // Subtle coastal chalking, corner bracket rust, and acrylic yellowing while keeping lettering crisp.
        (*s).albedo = (*s).albedo * (1.0 - 0.30 * grime - 0.20 * bot_dust);
        (*s).albedo = mix((*s).albedo, (*s).albedo * vec3<f32>(1.03, 1.00, 0.91) + vec3<f32>(0.025), frame_ox * 0.35);
        (*s).albedo = mix((*s).albedo, vec3<f32>(0.24, 0.082, 0.028), brk_rust * 0.68);
        (*s).ao = (*s).ao * (1.0 - 0.22 * top_rim - 0.16 * bot_dust - 0.18 * brk_rust);
        // Roughness-first acrylic/enamel contrast: glossier intact panel (0.18..0.34) vs dusty/oxidized/rusty edges (0.64..0.92).
        let base_sr = mix(0.18, 0.42, s_age) + 0.08 * (drip_n - 0.5);
        let aged_sr = clamp(mix(base_sr, 0.68, grime * 0.72) + 0.16 * frame_ox + 0.14 * bot_dust + 0.24 * brk_rust, 0.16, 0.92);
        (*s).rough = select(aged_sr, mix(aged_sr, (*s).rough, tube), g.mode == SGN_NEON);
        // Subtle tangent-space normal relief along oxidized frame borders, corner bracket rust, and rain-drip grit.
        let rel_amp = clamp(brk_rust * 0.55 + frame_ox * 0.42 + grime * 0.26 + bot_dust * 0.22, 0.0, 0.65)
            * (1.0 - smoothstep(0.015, 0.14, fw));
        if (rel_amp > 0.005 && length(pu) > 1e-4 && length(pv) > 1e-4) {
            let tu_s = normalize(pu);
            let tv_s = normalize(pv);
            let g_u = st_noise(uv_c * 32.0 + vec2<f32>(0.25 + s_phase * 7.0, 0.0)) - st_noise(uv_c * 32.0 + vec2<f32>(s_phase * 7.0, 0.0));
            let g_v = st_noise(uv_c * 32.0 + vec2<f32>(s_phase * 7.0, 0.25)) - st_noise(uv_c * 32.0 + vec2<f32>(s_phase * 7.0, 0.0));
            (*s).n = normalize((*s).n + (tu_s * g_u + tv_s * g_v) * (0.28 * rel_amp));
        }
        if (g.mode != 0u) {
            // Diffuser age & bottom-lip dust attenuation on illuminated boxes; rare subtly dimmer aged segment on vintage neon.
            var diff_k = mix(1.04, 0.78, s_age) * (1.0 - 0.26 * bot_dust - 0.18 * grime);
            if (g.mode == SGN_NEON && s_age > 0.72) {
                let seg_n = st_noise(vec2<f32>(floor(uv_c.x * 6.0) + s_phase * 9.0, 1.7));
                diff_k = diff_k * mix(1.0, 0.62, smoothstep(0.76, 0.94, seg_n) * (s_age - 0.72) * 3.2);
            }
            o.emit = o.emit * diff_k;
        }
    }
// sf:end
    // its shop: under the box's centre, on the front the query names (a blade's
    // root, toward the wall and down to the window).
    let nf = normalize(vec3<f32>(n_raw.x, 0.0, n_raw.z) + vec3<f32>(1e-6, 0.0, 0.0));
    let right = vec3<f32>(nf.z, 0.0, -nf.x);
    let centre = world + (0.5 - t.x) * pu + (0.5 - t.y) * pv;
    o.n = select(select(-right, right, g.query == 1u), nf, g.query == 0u);
    o.q = centre - select(o.n * 0.45 + vec3<f32>(0.0, 2.2, 0.0), vec3<f32>(0.0, 1.2, 0.0), g.query == 0u);
    // its switch roll: the building's group and the sign's design, hashed (stable across loads and slots).
    var h = group * 747796405u + g.cell * 2891336453u + (g.field * 7u + g.ink) * 277803737u + (g.mode * 8u + g.emblem) * 2654435761u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h = h ^ (h >> 16u);
    o.roll = f32(h >> 8u) / 16777216.0;
    return o;
}

// Four octahedral tiles in the final albedo layer. Each row samples the
// furnished room from one appliance. Left is window transfer and open-sky
// coverage, right is light from the actual dining pendant.
fn kitchen_reflection(r: vec3<f32>, angle: f32, row: f32, rough: f32) -> vec3<f32> {
    let across = vec2<f32>(cos(angle), sin(angle));
    let local = vec3<f32>(dot(r.xz, across), r.y, dot(r.xz, vec2<f32>(-across.y, across.x)));
    var uv = local.xz / dot(abs(local), vec3<f32>(1.0));
    if (local.y < 0.0) {
        uv = (1.0 - abs(uv.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), uv >= vec2<f32>(0.0));
    }
    let lod = clamp(log2(1.0 + 64.0 * rough * rough), 0.0, 6.0);
    // Keep the bilinear/trilinear footprint inside its own tile at both mip levels.
    let border = 0.5 * exp2(ceil(lod)) / (0.5 * f32(textureDimensions(kit_albedo, 0).x));
    uv = clamp(uv * 0.5 + 0.5, vec2<f32>(border), vec2<f32>(1.0 - border));
    let st = 0.5 * (uv + vec2<f32>(0.0, row));
    let layer = i32(textureNumLayers(kit_albedo)) - 1;
    let day = textureSampleLevel(kit_albedo, kit_sampler, st, layer, lod);
    let lamp = textureSampleLevel(kit_albedo, kit_sampler, st + vec2<f32>(0.5, 0.0), layer, lod);
    let sky = look.hemi_sky.rgb + look.key.rgb * max(look.key_dir.y, 0.0);
    let albedo = textureSampleLevel(kit_normal, kit_sampler, st, layer, lod).rgb;
    let encoded = textureSampleLevel(kit_normal, kit_sampler, st + vec2<f32>(0.5, 0.0), layer, lod).rgb * 2.0 - 1.0;
    let back = vec2<f32>(-across.y, across.x);
    let plane = across * encoded.x + back * encoded.z;
    let hit_n = vec3<f32>(plane.x, encoded.y, plane.y) / max(length(encoded), 0.001);
    let hemi = mix(look.hemi_ground.rgb, look.hemi_sky.rgb, 0.5 + 0.5 * hit_n.y);
    let ambient = hemi + look.ambient.rgb + lk_sh(hit_n) * look.ambient.w * look.env_class.x;
    return albedo * ambient / PI + day.rgb * sky + lamp.rgb * 4.0 + day.a * lk_sky_sample(r);
}

// The shading normal of a two-sided surface (`GG3_FACET_FIX`; terrain-surface
// item 1). Round 2 flipped the interpolated normal whenever it faced away from
// the eye; on a smooth-shaded steep facet seen at a grazing angle the
// interpolated normal can face away while the triangle itself faces the eye,
// and the flip lit that part of the triangle as its back: the dark wedges on
// the Baker cliff. Here the flip follows the triangle (the test
// @builtin(front_facing) makes, taken from the triangle's own plane, `face`
// from the eye-relative position's screen derivatives: it holds for either
// winding, and footprint rings come in both), and a normal that still faces
// away is bent toward the eye's horizon, to just above it (GG3_GRAZE: the
// least n.v kept, 0.05, INFERRED: about 3 degrees, enough that the light's
// N.V terms stay finite).
const GG3_GRAZE: f32 = 0.05;

fn gg3_facing_normal(n_in: vec3<f32>, v: vec3<f32>, face: vec3<f32>, rel: vec3<f32>) -> vec3<f32> {
    var n = n_in;
    // the triangle's normal on the eye's side (rel = point - eye)
    let f = select(face, -face, dot(face, rel) > 0.0);
    if (dot(n, f) < 0.0) {
        n = -n; // the triangle is seen from behind its vertex normals
    }
    let nv = dot(n, v);
    if (nv < GG3_GRAZE) {
        n = normalize(n + v * (GG3_GRAZE - nv));
    }
    return n;
}
// sf:PALM_LEAF_LIGHT+
// (`--palm-leaf-light`) The corridor's date palm leaflets (eo-landmarks
// palms.rs) lit as a measured leaf, as the props' leaves are (props_draw.wgsl
// `pr_foliage`). A leaflet is a thin two-sided scatterer: of the light on the
// face the eye sees it reflects R, and of the light on its far face it passes
// T = R x PL_LEAF_T_OVER_R through, mostly diffusely (PL_LEAF_FWD_SHARE of it
// in a Henyey-Greenstein lobe, g PL_LEAF_FWD_G).
// PL_LEAF_LUM: a fresh leaf's luminance reflectance, LOPEX93 broadleaf and
// conifer leaves 0.07 to 0.11 (hlod_trees.rs `LEAF_LUM`, the far crowns'
// bounds; the far palm card's own tint is 0.10).
const PL_LEAF_LUM: vec2<f32> = vec2<f32>(0.07, 0.11);
// PL_LEAF_OWN_LUM: the luminance of palms.rs `LEAF_LINEAR` (INFERRED, the live
// leaf's colour, 0.036): palms.rs bakes the crown's shade into the vertex
// colour below it (`tier_ao`, `inner_ao`, a leaflet root's 0.68).
const PL_LEAF_OWN_LUM: f32 = 0.0363;
// PL_LEAF_T_OVER_R: LOPEX93's fresh broadleaf transmittance over reflectance
// over each display primary's band (props_draw.wgsl `PR_LEAF_T_OVER_R` under
// `--leaf-shade`: 0.08 / 0.09 at 600 nm, 0.12-0.13 / 0.13 at 550 nm, 0.01-0.02 / 0.05 at 450 nm).
const PL_LEAF_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35);
const PL_LEAF_FWD_G: f32 = 0.5; // props_draw.wgsl PR_LEAF_FWD_G
const PL_LEAF_FWD_SHARE: f32 = 0.3; // props_draw.wgsl PR_LEAF_FWD_SHARE
const PL_LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
// sf:end

// The quarter-board probes are prefiltered separately for the scanned oak and
// its wax. The atlas has a duplicate texel at the azimuth seam in each tile.
fn oak_ray_uv(ray: vec3<f32>) -> vec2<f32> {
    let depth = normalize((vec4<f32>(0.,0.,1.,0.) * look.enclosure_frame).xyz);
    let across = vec3<f32>(depth.z,0.,-depth.x);
    let azimuth = atan2(dot(ray,across),-dot(ray,depth));
    let elevation = asin(clamp(ray.y,0.,1.));
    return vec2<f32>(1.) + vec2<f32>(62.,30.) *
        vec2<f32>(.5 + azimuth/(2.*PI),elevation/(.5*PI));
}

// The ground-floor survey preserves the actual window, furniture and enclosure
// seen in each view direction, separately for each lighting condition.
fn floor_probe(angular: vec2<f32>, cell: vec2<u32>, source: u32) -> vec3<f32> {
    let index = cell.y*4u + cell.x;
    let tile = vec2<u32>(index % 8u, source*4u + index/8u);
    let uv = (angular + vec2<f32>(tile)*vec2<f32>(64.,16.)) / 512.;
    let layer = i32(textureNumLayers(kit_orm)) - 5;
    let encoded = textureSampleLevel(kit_orm,kit_sampler,uv,layer,0.).rgb;
    let square = encoded*encoded;
    return square / max(1.-square,vec3<f32>(.0001));
}

fn floor_source(angular: mat4x2<f32>, near: vec2<u32>, far: vec2<u32>, f: vec2<f32>, source: u32) -> vec3<f32> {
    let a = mix(floor_probe(angular[0],near,source),floor_probe(angular[1],vec2<u32>(far.x,near.y),source),f.x);
    let b = mix(floor_probe(angular[2],vec2<u32>(near.x,far.y),source),floor_probe(angular[3],far,source),f.x);
    return mix(a,b,f.y);
}

// Reproject the reflected ray onto the physical enclosure. Each probe then
// looks at the same point on the sill, wall or ceiling as the visible board.
fn floor_angular(hit: vec3<f32>, cell: vec2<u32>, parcel_to_world: mat2x2<f32>) -> vec2<f32> {
    let offset = hit.xz - (vec2<f32>(cell)+.5)*vec2<f32>(7./4.,13./8.);
    let horizontal = parcel_to_world*offset;
    let ray = normalize(vec3<f32>(horizontal.x,(hit.y-.015)/look.enclosure_frame[1].y,horizontal.y));
    let uv = oak_ray_uv(ray)-1.;
    return vec2<f32>(1.+uv.x,1.+uv.y*(14./30.));
}

fn floor_reflected_room(plan: vec2<f32>, world: vec3<f32>, ray: vec3<f32>) -> vec3<f32> {
    let grid = clamp(plan*vec2<f32>(4./7.,8./13.)-.5,vec2<f32>(0.),vec2<f32>(3.,7.));
    let near = vec2<u32>(grid);
    let far = min(near+1u,vec2<u32>(3u,7u));
    let f = fract(grid);
    let direction = (look.enclosure_frame*vec4<f32>(ray,0.)).xyz;
    let origin = vec3<f32>(plan.x,0.,plan.y);
    let wall = select(vec3<f32>(0.),vec3<f32>(7.,10./3.,13.),direction>vec3<f32>(0.));
    let distances = (wall-origin)/select(vec3<f32>(1.),direction,abs(direction)>vec3<f32>(.00001));
    let valid = select(vec3<f32>(100.),distances,(distances>vec3<f32>(.03)) & (abs(direction)>vec3<f32>(.00001)));
    let hit = origin + direction*min(valid.x,min(valid.y,valid.z));
    let ex = look.enclosure_frame[0].xz;
    let ez = look.enclosure_frame[2].xz;
    let inverse_basis = mat2x2<f32>(vec2<f32>(ez.y,-ex.y),vec2<f32>(-ez.x,ex.x))*(1./(ex.x*ez.y-ez.x*ex.y));
    let angular = mat4x2<f32>(floor_angular(hit,near,inverse_basis),
        floor_angular(hit,vec2<u32>(far.x,near.y),inverse_basis),
        floor_angular(hit,vec2<u32>(near.x,far.y),inverse_basis),floor_angular(hit,far,inverse_basis));
    var light = floor_source(angular,near,far,f,0u);
    let sun = look.key_dir.xyz;
    let cloud = sky_cloud_transmittance(world);
    let clear = cloud*smoothstep(0.,.35,sun.y)*(1.-skyu.night.z);
    if (clear < 1.) {
        let tint = max(lk_sh(vec3<f32>(0.,1.,0.)),vec3<f32>(.00001));
        light += floor_source(angular,near,far,f,1u)*tint*(look.house_sky.x/lk_luma(tint))*(1.-clear);
    }
    if (clear > 0.) {
        light += floor_source(angular,near,far,f,2u)*look.key.rgb*clear;
    }
    if (sun.y > 0. && cloud > 0.) {
        let back = normalize((vec4<f32>(0.,0.,1.,0.)*look.enclosure_frame).xyz);
        let along = dot(sun,back);
        let row = select(3u,5u,along>0.);
        let elevation = clamp(asin(clamp(sun.y,0.,1.)),radians(25.),radians(57.));
        let t = (elevation-radians(25.))/radians(32.);
        light += mix(floor_source(angular,near,far,f,row),floor_source(angular,near,far,f,row+1u),t)
               * look.key.rgb*(cloud*abs(along)/cos(elevation));
    }
    return light;
}

fn oak_probe(uv: vec2<f32>, tile: vec2<f32>) -> vec3<f32> {
    let layer = i32(textureNumLayers(kit_orm))-2;
    let sample = textureSampleLevel(kit_orm,kit_sampler,(uv+tile*vec2<f32>(64.,32.))/512.,layer,0.).rba;
    let square = sample*sample;
    return square/max(vec3<f32>(.0001),1.-square);
}

fn oak_field(uv: vec2<f32>, spatial: vec2<f32>, row: f32, lobe: f32) -> vec3<f32> {
    let col = 4.*lobe;
    let front = mix(oak_probe(uv,vec2<f32>(col,row)),oak_probe(uv,vec2<f32>(col+1.,row)),spatial.x);
    let rear = mix(oak_probe(uv,vec2<f32>(col+2.,row)),oak_probe(uv,vec2<f32>(col+3.,row)),spatial.x);
    return mix(front,rear,spatial.y);
}

fn oak_environment(uv: vec2<f32>, spatial: vec2<f32>, lobe: f32,
                   sky: vec3<f32>, clear: f32, sun_row: f32, elevation: f32,
                   sun_beam: vec3<f32>) -> vec3<f32> {
    var light = oak_field(uv,spatial,0.,lobe);
    if (clear < 1.) { light += oak_field(uv,spatial,1.,lobe)*sky*(1.-clear); }
    if (clear > 0.) { light += oak_field(uv,spatial,2.,lobe)*look.key.rgb*clear; }
    if (any(sun_beam > vec3<f32>(0.))) {
        light += mix(oak_field(uv,spatial,sun_row,lobe),oak_field(uv,spatial,sun_row+1.,lobe),elevation)*sun_beam;
    }
    return light;
}

fn oak_day_map(plan: vec2<f32>, page: f32) -> vec3<f32> {
    let tile = vec2<f32>(page-2.*floor(page*.5),floor(page*.5))*vec2<f32>(256.,64.);
    let offset = vec2<f32>(0.,224.) + tile + clamp(plan,vec2<f32>(.5),vec2<f32>(255.5,63.5));
    let layer = i32(textureNumLayers(kit_orm))-2;
    let encoded = textureSampleLevel(kit_orm,kit_sampler,offset/512.,layer,0.).rba;
    let sq = encoded*encoded;
    return sq/max(vec3<f32>(.0001),1.-sq);
}

fn oak_reflections(point: vec3<f32>, world: vec3<f32>, v: vec3<f32>, base_n: vec3<f32>, coat_n: vec3<f32>, surface_light: bool) {
    let bounds = look.oak_finish[0];
    let spatial = clamp((point.xz-bounds.xy)/(bounds.zw-bounds.xy),vec2<f32>(0.),vec2<f32>(1.));
    let sky_tint = max(lk_sh(vec3<f32>(0.,1.,0.)),vec3<f32>(.00001));
    let sky = sky_tint*(look.house_sky.x/lk_luma(sky_tint));
    let cloud = sky_cloud_transmittance(world);
    let sun = look.key_dir.xyz;
    let clear = cloud*smoothstep(0.,.35,sun.y)*(1.-skyu.night.z);
    let elevation = clamp(asin(clamp(sun.y,0.,1.)),radians(25.),radians(57.));
    let t = (elevation-radians(25.))/radians(32.);
    let depth = normalize((vec4<f32>(0.,0.,1.,0.) * look.enclosure_frame).xyz);
    let along = dot(sun,depth);
    let side = select(3.,5.,along>0.);
    let beam = look.key.rgb*select(0.,cloud*abs(along)/cos(elevation),sun.y>0.);
    room_radiance = oak_environment(oak_ray_uv(reflect(-v,base_n)),spatial,0.,sky,clear,side,t,beam);
    oak_coat_radiance = oak_environment(oak_ray_uv(reflect(-v,coat_n)),spatial,1.,sky,clear,side,t,beam);
    oak_coated = true;
    if (surface_light) {
        let extent = look.oak_finish[2];
        let plan = (point.xz-extent.xy)/(extent.zw-extent.xy)*vec2<f32>(256.,64.);
        if (clear < 1.) { oak_daylight += oak_day_map(plan,0.)*sky*(1.-clear); }
        if (clear > 0.) { oak_daylight += oak_day_map(plan,1.)*look.key.rgb*clear; }
        if (any(beam>vec3<f32>(0.))) {
            oak_daylight += mix(oak_day_map(plan,side-1.),oak_day_map(plan,side),t)*beam;
        }
    }
}

fn board_ambient(transfer: vec2<f32>) -> vec3<f32> {
    return vec3<f32>(.56,.41,.29) *
        (look.ambient.rgb + transfer.x*look.hemi_sky.rgb + transfer.y*vec3<f32>(1.2,.78,.46));
}

// Project the reflected ray onto the finite set of three sash bays. The
// interpolated board coordinates are in the Blender plan's across/depth axes.
// Their screen derivatives convert the world ray to that same surveyed frame.
fn board_reflection(plan: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>,
                    wx: vec3<f32>, wy: vec3<f32>, ray: vec3<f32>,
                    rough: f32, ambient: vec3<f32>, height: f32) -> vec3<f32> {
    let up = vec3<f32>(0., 1., 0.);
    let det = dot(cross(wx,wy),up);
    if (abs(det) < 1e-12 || ray.y <= 0.) { return ambient; }
    let rd = (dx * dot(ray,cross(wy,up)) + dy * dot(ray,cross(up,wx))) / det;
    if (abs(rd.y) < 0.0001) { return ambient; }
    let rear = rd.y > 0.;
    let t = (select(0.04,12.92,rear)-plan.y) / rd.y;
    if (t <= 0.) { return ambient; }
    let hit = vec2<f32>(plan.x+t*rd.x,height+t*ray.y);
    let width = max(0.035, t * rough * rough * .60);
    let low = smoothstep(vec2<f32>(.72,.86)-width,vec2<f32>(.72,.86)+width,hit);
    let high = 1.-smoothstep(vec2<f32>(4.56,2.54)-width,vec2<f32>(4.56,2.54)+width,hit);
    let aperture = low.x*low.y*high.x*high.y;
    let uv = vec2<f32>(atan2(ray.x,-ray.z)/(2.*PI)+.5, clamp(.5-asin(clamp(ray.y,-1.,1.))/PI,.002,.998));
    let layer = i32(textureNumLayers(kit_albedo)) - select(3,4,rear);
    let level = 2.+rough*4.;
    let sunlit = textureSampleLevel(kit_albedo,kit_sampler,uv,layer,level).rgb;
    let night = srgb_decode(textureSampleLevel(kit_normal,kit_sampler,uv,layer,level).rgb);
    let outside = mix(sunlit,night,skyu.night.z);
    // Recover intensity from luminance. Inverting each channel independently
    // makes blue sky disproportionately saturated in the relatively dim room.
    let lum = dot(outside, vec3<f32>(.2126,.7152,.0722));
    let sky_radiance = outside / max(.19,1.-.79*lum);
    // The broad coat lobe integrates the reveal and the outward-facing linen
    // shade with the exterior. A lit blind becomes a diffuse emitter in its own right.
    let window_irradiance = look.hemi_sky.rgb*.22 + look.key.rgb*max(0.,look.key_dir.y)*.66;
    let cloth = vec3<f32>(.81,.70,.52)*window_irradiance/PI;
    let shade = .35+.50*smoothstep(1.70,2.48,hit.y);
    let radiance = mix(sky_radiance,cloth,shade);
    return mix(ambient,radiance,aperture);
}

// Trace the first sun bounce from a waxed floor back through its sash. The real
// shadow map at the board rejects blocked rays from the furniture and adjacent lots.
fn floor_daylight(world: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let sun = look.key_dir.xyz;
    let bounced = vec3<f32>(-sun.x, sun.y, -sun.z);
    let cos_receiver = max(0., dot(normal, -bounced));
    if (sun.y < 0.04 || cos_receiver < 0.02) { return vec3<f32>(0.); }
    let point = (look.enclosure_frame * vec4<f32>(world, 1.)).xyz;
    let level = floor((point.y + .005) / (10./3.)) * (10./3.);
    let r = (look.enclosure_frame * vec4<f32>(bounced, 0.)).xyz;
    let t = (point.y - level) / max(.001, r.y);
    let board = point - t*r;
    if (t < .15 || any(board.xz < vec2<f32>(.15,.16)) || any(board.xz > vec2<f32>(6.84,12.84))) {
        return vec3<f32>(0.);
    }
    let incident = (look.enclosure_frame * vec4<f32>(sun, 0.)).xyz;
    if (abs(incident.z) < .015) { return vec3<f32>(0.); }
    let k = (select(.02,12.96,incident.z>0.) - board.z) / incident.z;
    let glass = vec2<f32>(board.x + k*incident.x, k*incident.y);
    let blur = .035 + .032*(k+t);
    let low = smoothstep(vec2<f32>(.72,.91)-blur,vec2<f32>(.72,.91)+blur,glass);
    let high = 1.-smoothstep(vec2<f32>(4.55,2.53)-blur,vec2<f32>(4.55,2.53)+blur,glass);
    let aperture = low.x*low.y*high.x*high.y;
    if (aperture < .005) { return vec3<f32>(0.); }
    let floor_world = world - bounced*t;
    let sunlit = lk_shadow(floor_world+vec3<f32>(0.,.014,0.),vec3<f32>(0.,1.,0.));
    // Unpolarised Fresnel through the clear wax coat plus the warm diffuse
    // return from the timber beneath. The varnish broadens the reflected beam.
    let fresnel = .042 + .958*pow(1.-sun.y,5.);
    let grain = vec3<f32>(.14,.079,.039) / (1.+.24*t*t);
    return look.key.rgb * sky_cloud_transmittance(floor_world) * sunlit * aperture
        * cos_receiver * (vec3<f32>(fresnel) + grain);
}

// The house's lamps are 3000 K seen by a camera set for daylight: a white wall under them is
// near (1, 0.86, 0.66) in linear light, not mustard. Same luminance, that colour.
fn hs_lamp(c: vec3<f32>) -> vec3<f32> {
    let warm = vec3<f32>(1.0, 0.86, 0.66);
    return warm * (lk_luma(c) / lk_luma(warm));
}

// `n` tilted by two sizes of bumps in the wall's own plane (slopes of a 1 to 3 mm relief), each
// gone before a pixel covers it.
fn hs_plaster(n: vec3<f32>, face: vec3<f32>, p: vec3<f32>, fw: f32, coarse: f32, fine: f32) -> vec3<f32> {
    let flat_face = abs(face.y) > 0.7;
    let t = select(normalize(vec3<f32>(-face.z, 0.0, face.x) + vec3<f32>(1e-5, 0.0, 0.0)), vec3<f32>(1.0, 0.0, 0.0), flat_face);
    let b = normalize(cross(face, t));
    let uv = vec2<f32>(dot(p, t), dot(p, b));
    var slope = vec2<f32>(0.0);
    for (var i = 0u; i < 2u; i = i + 1u) {
        let size = select(coarse, fine, i == 1u);
        let keep = 1.0 - smoothstep(0.35 * size, size, fw);
        if (keep > 0.0) {
            let q = uv / size + vec2<f32>(f32(i) * 17.3, 5.1);
            let h = st_noise(q);
            slope += vec2<f32>(st_noise(q + vec2<f32>(0.25, 0.0)) - h, st_noise(q + vec2<f32>(0.0, 0.25)) - h) * (select(0.55, 0.45, i == 1u) * keep);
        }
    }
    return normalize(n - t * slope.x - b * slope.y);
}

// Each row of the atlas is a hemisphere integral under one incident source.
// X/Y interpolate in hardware. The two Z slices remain separate to avoid
// filtering between adjacent tiles or between two lighting conditions.
fn room_axis(grid: vec3<f32>, axis: u32, source: u32, layer: i32, slices: vec2<f32>) -> vec3<f32> {
    let z = floor(grid.z);
    let row = 6u * (6u * source + axis);
    let texel = vec2<f32>(grid.x + slices.x * z, grid.y + f32(row)) + .5;
    let a = textureSampleLevel(kit_orm, kit_sampler, texel / 512., layer, 0.).rgb;
    let b = textureSampleLevel(kit_orm, kit_sampler,
        (texel + vec2<f32>(slices.x * min(1.,slices.y-z),0.)) / 512., layer, 0.).rgb;
    let aa = a*a;
    let bb = b*b;
    if (grid.y >= 256.) {
        // The downstairs probes include the near field of real emitters.
        return mix(aa/max(1.-aa,vec3<f32>(.0001)),bb/max(1.-bb,vec3<f32>(.0001)),fract(grid.z));
    }
    return mix(aa, bb, fract(grid.z));
}

fn room_basis(grid: vec3<f32>, n: vec3<f32>, source: u32, layer: i32, slices: vec2<f32>) -> vec3<f32> {
    let direction = vec3<u32>(select(1u,0u,n.x>=0.), select(3u,2u,n.y>=0.), select(5u,4u,n.z>=0.));
    let w = n*n;
    if (grid.y >= 256.) {
        if (w.y > .99999) { return room_axis(grid,direction.y,source,layer,slices); }
        if (w.x > .99999) { return room_axis(grid,direction.x,source,layer,slices); }
        if (w.z > .99999) { return room_axis(grid,direction.z,source,layer,slices); }
    }
    return w.x * room_axis(grid,direction.x,source,layer,slices)
         + w.y * room_axis(grid,direction.y,source,layer,slices)
         + w.z * room_axis(grid,direction.z,source,layer,slices);
}

fn room_irradiance(point: vec3<f32>, world_normal: vec3<f32>, world: vec3<f32>, downstairs: bool,
                   use_table: bool) -> vec3<f32> {
    // Each floor has six vertical samples per hemisphere. The denser downstairs
    // slices occupy the lower half of the same linear atlas.
    let minimum = vec3<f32>(.22, select(10./3.+.15,.09,downstairs), .23);
    let maximum = vec3<f32>(6.78, select(20./3.-.17,10./3.-.16-.055,downstairs), 12.77);
    let slices = select(vec2<f32>(10.,18.),vec2<f32>(15.,32.),downstairs);
    var grid = clamp((point-minimum)/(maximum-minimum), vec3<f32>(0.), vec3<f32>(1.))
        * vec3<f32>(slices.x-1.,5.,slices.y);
    grid.y += select(0.,256.,downstairs);
    let x = normalize((vec4<f32>(1.,0.,0.,0.) * look.enclosure_frame).xyz);
    let z = vec3<f32>(-x.z,0.,x.x);
    let n = vec3<f32>(dot(world_normal,x),world_normal.y,dot(world_normal,z));
    let layer = i32(textureNumLayers(kit_orm))-3;
    // A unit sky gives unit outgoing radiance on an unobstructed white receiver.
    // The city's SH already includes the streets' occlusion. Recover the open
    // sky measured by eo-look before applying the room's own window transfer.
    let sky_tint = max(lk_sh(vec3<f32>(0.,1.,0.)),vec3<f32>(.00001));
    let sky = sky_tint * (look.house_sky.x / lk_luma(sky_tint));
    let cloud = sky_cloud_transmittance(world);
    let clear = cloud * smoothstep(0.,.35,look.key_dir.y) * (1.-skyu.night.z);
    // The window's and the open door's daylight, blue-white, strongest near the glazed front and
    // back walls (parcel z 0 and 12.96), where the floor and the side walls take it.
    let glass_d = max(0.0, min(point.z, 12.96 - point.z));
    let by_glass = vec3<f32>(0.84, 0.95, 1.16) * (1.0 + 1.6 * exp(-glass_d / 2.2));
    let diffuse_sky = mix(room_basis(grid,n,0u,layer,slices) * sky,
                          room_basis(grid,n,5u,layer,slices) * look.key.rgb, clear) * by_glass;
    var fixture = vec3<f32>(0.);
    if (!use_table) { fixture = hs_lamp(2. * room_basis(grid,n,6u,layer,slices)); }
    var light = diffuse_sky + fixture;
    let sun = look.key_dir.xyz;
    let along = dot(sun,z);
    if (sun.y > 0. && abs(along) > .01) {
        let elevation = asin(clamp(sun.y,0.,1.));
        let t = clamp((elevation-radians(25.))/radians(32.),0.,1.);
        let low = select(1u,3u,along>0.);
        let solar = mix(room_basis(grid,n,low,layer,slices),room_basis(grid,n,low+1u,layer,slices),t);
        let projected = abs(along)/max(.01,cos(clamp(elevation,radians(25.),radians(57.))));
        light += solar * look.key.rgb * projected * cloud;
    }
    return light;
}

// The full-resolution RGB pages keep the lamp and daylight independent. The
// clear-sky page's alpha also holds the overcast sky and indirect solar return.
struct DiningLight { diffuse: vec3<f32>, direct: vec3<f32> };
// The continuous receiver sits 4 mm above the oak, resolving shadows from
// the bowl, cloth and mug handles independently of the room's vertical spacing.
fn oak_incident(point: vec3<f32>) -> vec4<f32> {
    let fraction = (point.xz-look.table_light[0].xz)/(look.table_light[1].xz-look.table_light[0].xz);
    let uv = clamp(fraction*vec2<f32>(256.,64.),vec2<f32>(.5),vec2<f32>(255.5,63.5));
    let layer = i32(textureNumLayers(kit_orm))-3;
    let encoded = textureSampleLevel(kit_orm,kit_sampler,(vec2<f32>(256.,192.)+uv)/512.,layer,0.);
    return encoded*encoded/max(1.-encoded*encoded,vec4<f32>(.0001));
}

fn dining_floor_light(point: vec2<f32>, world: vec3<f32>) -> DiningLight {
    let uv = clamp(point / vec2<f32>(7.,13.), vec2<f32>(.5/512.), vec2<f32>(1.-.5/512.));
    let layers = i32(textureNumLayers(kit_orm));
    let fixture = textureSampleLevel(kit_orm, kit_sampler, uv, layers-4, 0.);
    let day = textureSampleLevel(kit_orm, kit_sampler, uv, layers-1, 0.).rgb;
    let sky_tint = max(lk_sh(vec3<f32>(0.,1.,0.)),vec3<f32>(.00001));
    let sky = sky_tint * (look.house_sky.x / lk_luma(sky_tint));
    let sun = look.key_dir.xyz;
    let cloud = sky_cloud_transmittance(world);
    let clear = cloud * smoothstep(0.,.35,sun.y) * (1.-skyu.night.z);
    let sky_v = clamp(uv.y,.5/256.,1.-.5/256.);
    let overcast = textureSampleLevel(kit_orm,kit_sampler,vec2<f32>(uv.x,.5+.5*sky_v),layers-1,0.).a;
    let lamp = 2.*fixture.rgb*fixture.rgb;
    var return_light = lamp + mix(overcast*overcast*sky, day*day*look.key.rgb, clear);
    if (sun.y > 0.) {
        let across = normalize((vec4<f32>(1.,0.,0.,0.) * look.enclosure_frame).xyz);
        let along = dot(sun, vec3<f32>(-across.z,0.,across.x));
        let elevation = asin(clamp(sun.y,0.,1.));
        let angle = clamp(elevation,radians(25.),radians(57.));
        let t = (angle-radians(25.))/radians(32.);
        let half_texel = vec2<f32>(.5/256.,.5/128.);
        let base = vec2<f32>(.5,.25) * (clamp(uv,half_texel,1.-half_texel) + vec2<f32>(0.,select(0.,1.,along>0.)));
        let low = textureSampleLevel(kit_orm, kit_sampler, base, layers-1, 0.).a;
        let high = textureSampleLevel(kit_orm, kit_sampler, base+vec2<f32>(.5,0.), layers-1, 0.).a;
        return_light += mix(low*low,high*high,t)*look.key.rgb*cloud*abs(along)/cos(angle);
    }
    return DiningLight(return_light, 2.*fixture.a*fixture.a*lamp/max(lamp.r,.00001));
}

// Integrate the finite opal globe around its closest direction to the mirror
// ray. Use the direct-only bake so chair and table shadows also mask the glint.
fn pendant_gloss(direct: vec3<f32>, world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec3<f32> {
    let to_lamp = look.dining_lamp.xyz-world;
    let dist = max(length(to_lamp),.01);
    let centre = to_lamp/dist;
    let mirror_ray = reflect(-v,n);
    let offset = mirror_ray*max(dot(to_lamp,mirror_ray),0.)-to_lamp;
    let radius = look.dining_lamp.w;
    let l = normalize(to_lamp + offset*min(1.,radius/max(length(offset),.00001)));
    let alpha = rough*rough;
    let spread = min(1.,alpha+radius/(2.*dist));
    let energy = alpha/max(spread,.0001);
    return PI*direct*(max(dot(n,centre),0.)/max(.01,centre.y))*energy*energy
        *lk_ggx(n,v,l,vec3<f32>(.04),rough);
}

// Irradiance divided by pi. The six points lie on two rows along the sloping bed.
fn front_sky_radiance(world: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let local = (look.enclosure_frame * vec4<f32>(world, 1.)).xyz;
    let u = clamp((local.x - .68) / 1.94, 0., 2.);
    let col = min(u32(u), 1u);
    let du = u - f32(col);
    let dv = clamp((local.z + 1.78) / 1.26, 0., 1.);
    let back = normalize((vec4<f32>(0., 0., 1., 0.) * look.enclosure_frame).xyz);
    let x = dot(normal, vec3<f32>(back.z, 0., -back.x));
    let y = -dot(normal, back);
    let z = normal.y;
    let weights = array<f32, 9>(1.,x,y,z,x*y,y*z,3.*z*z-1.,x*z,x*x-y*y);
    var result = vec3<f32>(0.);
    for (var j = 0u; j < 9u; j++) {
        let front = mix(look.front_daylight[col*9u+j].xyz, look.front_daylight[(col+1u)*9u+j].xyz, du);
        let rear = mix(look.front_daylight[(col+3u)*9u+j].xyz, look.front_daylight[(col+4u)*9u+j].xyz, du);
        result += weights[j] * mix(front, rear, dv);
    }
    return max(result, vec3<f32>(0.));
}

// Match the receiving face, including its orientation. Interior plaster often
// shares both its material and its draw call with the street side of the wall.
fn wall_chart(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let height = (p.y + .16) / 11.16;
    if (p.x>=.52 && p.x<=4.76 && p.y>=7.23 && p.y<=9.65 && p.z>=-.46 && p.z<=.48) {
        let u = (p.x-.52)/4.24;
        let lane = clamp(round((p.x-1.315)/1.31),0.,2.);
        let spring = 20./3.+.72+(1.77-.86)*2.06/1.69;
        let ell = vec2<f32>((p.x-(1.315+1.31*lane))/.595,(p.y-spring)/(.72*2.06/1.69));
        if (p.z>=-.248 && p.z<=.068 && ell.y>=-.02 && abs(length(ell)-1.)<.09
            && dot(n.xy,-ell)>.55) {
            return vec3<f32>(atan2(max(0.,ell.y),-ell.x)/PI,(p.z+.235)/.291,11.+lane);
        }
        if (n.y<-.8 && abs(p.y-7.26)<.04) { return vec3<f32>((p.x-.55)/4.15,(p.z+.445)/.545,14.); }
        if (n.z<-.8 && abs(p.z-.408)<.055) { return vec3<f32>(u,(p.y-7.32)/2.25,9.); }
        if (n.z<-.55 && p.z<-.16) { return vec3<f32>(u,(p.y-7.24)/2.40,10.); }
    }
    if (p.y>=1.90 && p.y<=2.68 && p.z>=-.87 && p.z<=.44) {
        let ell=vec2<f32>((p.x-5.955)/.795,(p.y-1.92)/.72);
        if (ell.y>=-.027 && abs(length(ell)-1.)<.04 && dot(n.xy,-ell)>.7) {
            return vec3<f32>(atan2(max(0.,ell.y),-ell.x)/PI,(p.z+.85)/1.27,15.);
        }
    }
    if (abs(n.y) > .32 || height < 0. || height > 1.) {
        return vec3<f32>(0.,0.,-1.);
    }
    if (n.z<-.70 && p.y>=9.95 && abs(p.z+.43)<.045) {
        return vec3<f32>((p.x+.15)/7.30,(p.y-9.96)/1.04,8.);
    }
    if (p.z >= -.02 && p.z <= 13.02) {
        if (abs(p.x) < .035 && n.x < -.92) { return vec3<f32>(p.z/13.,height,0.); }
        if (abs(p.x-7.) < .035 && n.x > .92) { return vec3<f32>(p.z/13.,height,1.); }
    }
    if (abs(p.z+.05)<.047 && n.z<-.92) { return vec3<f32>(p.x/7.,height,2.); }
    if (abs(p.z-13.04)<.05 && n.z>.92) { return vec3<f32>(p.x/7.,height,3.); }
    let radial = vec2<f32>(p.x-5.955,(.04-p.z)/.90);
    if (p.y>=2.97 && p.y<=10.19 && radial.y>=-.008 && abs(length(radial)-1.)<.026
        && dot(n.xz,vec2<f32>(radial.x,-radial.y))>.89) {
        return vec3<f32>(.5+atan2(radial.x,max(radial.y,0.))/PI,(p.y-2.98)/7.2,4.);
    }
    if (p.y>=-.015 && p.y<=2.93 && p.x>=4.93 && p.x<=6.98) {
        if (abs(p.z+.85)<.03 && n.z<-.92) { return vec3<f32>((p.x-4.95)/2.01,p.y/2.92,5.); }
        let depth = (p.z+.85)/1.27;
        if (depth>=-.01 && depth<=1.01) {
            if (abs(p.x-5.16)<.03 && n.x>.92) { return vec3<f32>(depth,p.y/2.92,6.); }
            if (abs(p.x-6.75)<.03 && n.x<-.92) { return vec3<f32>(depth,p.y/2.92,7.); }
        }
    }
    return vec3<f32>(0.,0.,-1.);
}

fn wall_light_row(chart: vec3<f32>, row: f32) -> vec3<f32> {
    let xy = 64.*vec2<f32>(chart.z%8.,row) + clamp(64.*chart.xy,vec2<f32>(.5),vec2<f32>(63.5));
    var a: vec3<f32>;
    if (chart.z<8.) {
        a = textureSampleLevel(kit_orm,kit_sampler,xy/512.,i32(look.wall_sample.x),0.).rgb;
    } else {
        a = textureSampleLevel(kit_normal,kit_sampler,xy/512.,i32(look.wall_sample.x),0.).rgb;
    }
    let sq = a*a;
    return sq / max(vec3<f32>(.0001),1.-sq);
}

fn measured_wall_light(chart: vec3<f32>) -> vec3<f32> {
    let hour = look.wall_sample.y;
    let lo = min(4.,floor(hour));
    let clear = mix(wall_light_row(chart,lo),wall_light_row(chart,lo+1.),hour-lo);
    let overcast = wall_light_row(chart,6.)*look.wall_overcast.rgb;
    return mix(clear,overcast,look.wall_sample.z)+wall_light_row(chart,7.);
}

// sf:STATION+
// (`--subway-art`, eo-app station.rs) High-resolution UV0 station signs, LED train arrival displays,
// and backlit transit ad lightboxes (1024x2048 power-of-2 sRGB array; bound only when SF_STATION is on).
@group(0) @binding(41) var st_signs: texture_2d_array<f32>;
// The station model's baked light: a model vertex whose normal w byte is `ST_BAKED_W` (24) or
// `ST_ESC_W` (26, moving interior escalator step) carries the Cycles diffuse light pass in its colour;
// `ST_SIGN_W` (25) carries packed 12-bit UV0 + 8-bit baked luma.
const ST_BAKED_W: f32 = 24.0;
const ST_SIGN_W: f32 = 25.0;
const ST_ESC_W: f32 = 26.0;
const ST_SIGN_POSTER: u32 = 0u;
const ST_SIGN_WAYFINDING: u32 = 1u;
const ST_SIGN_LED: u32 = 2u;
const ST_SIGN_PLAQUE: u32 = 3u;
// The surroundings a glossy station surface mirrors where the screen trace finds nothing, as a share
// of the light it receives: about the mean albedo round it in the bake (marble 0.42, track wall 0.42,
// ceilings 0.12-0.46, track bed 0.09). INFERRED.
const ST_ENV_SHARE: f32 = 0.35;

fn st_baked(in: VOut) -> bool {
    if (CITY_CLASS != CITY_ALL && CITY_CLASS != CITY_SPECIAL) {
        return false;
    }
    let w = in.aux.y * 127.0;
    return (objects[in.object].kind & 255u) == 4u
        && (abs(w - ST_BAKED_W) < 0.5 || abs(w - ST_ESC_W) < 0.5);
}

fn st_is_sign(in: VOut) -> bool {
    if (CITY_CLASS != CITY_ALL && CITY_CLASS != CITY_SPECIAL) {
        return false;
    }
    return (objects[in.object].kind & 255u) == 4u && abs(in.aux.y * 127.0 - ST_SIGN_W) < 0.5;
}

// Physically plausible room & overhead linear fluorescent trough reflection fallback where SSR misses
// (e.g. steep upward reflection rays pointing off the top of the screen), phase-locked to the station's
// real 3.0 m bay pitch and 3 ceiling luminaire rows across ST_HALF_W.
fn st_ceiling_env(
    world: vec3<f32>,
    refl: vec3<f32>,
    light: vec3<f32>,
    along_st: f32,
    across_st: f32,
    lvl_ceil: f32,
    half_w: f32,
    rough: f32,
    nv: f32,
    metal: f32,
) -> vec3<f32> {
    let ua_xz = ST_AXIS;
    let wa_xz = vec2<f32>(-ST_AXIS.y, ST_AXIS.x);
    let lamp_y = lvl_ceil - 0.54;
    let below_lamps = smoothstep(-0.05, 0.35, lamp_y - world.y);
    let dy_up = max(lamp_y - world.y, 0.30);
    let t_ceil = min(dy_up / max(refl.y, 0.045), 42.0);
    let hit_u = along_st + dot(refl.xz, ua_xz) * t_ceil;
    let hit_v = across_st + dot(refl.xz, wa_xz) * t_ceil;
    let du = abs(fract(hit_u / 3.0) - 0.5) * 3.0;
    let row_v = half_w * 0.56;
    let dv = min(abs(hit_v), min(abs(hit_v - row_v), abs(hit_v + row_v)));
    let a = rough * rough;
    let cone_u = max(t_ceil * a * 0.90, 0.13 + 0.018 * t_ceil);
    let cone_v = max(t_ceil * a * 0.78 * max(nv, 0.25), 0.15 + 0.018 * t_ceil);
    let in_u = 1.0 - smoothstep(max(0.09 - cone_u, 0.0), 0.09 + cone_u * 1.45, du);
    let in_v = 1.0 - smoothstep(max(0.61 - cone_v, 0.0), 0.61 + cone_v * 1.45, dv);
    let norm_u = 0.16 / (0.16 + cone_u);
    let norm_v = 0.61 / (0.61 + cone_v);
    var trough_u = in_u * norm_u;
// sf:STATION&PROCEDURAL_AA+
    trough_u = aa_filtered_line(hit_u / 3.0 + 0.5, 0.18 / 3.0, max(2.0 * cone_u, 0.18) / 3.0);
// sf:STATION+
    let in_box = 1.0 - smoothstep(half_w * 0.92, half_w * 1.08, abs(hit_v));
    let dist_fade = 1.0 - smoothstep(26.0, 40.0, t_ceil);
    let rough_fade = 1.0 - smoothstep(0.46, 0.72, rough);
    let up_fade = smoothstep(0.02, 0.12, refl.y) * below_lamps;
    let light_luma = dot(light, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Smoothly compressed overhead trough gate prevents abrupt reflection jumps across soft floor shadows.
    let lit_gate = mix(0.32, 1.12, smoothstep(0.25, 3.2, light_luma));
    let trough_w = trough_u * in_v * norm_v * in_box * dist_fade * rough_fade * up_fade * lit_gate;
    // Coffered concrete ceiling beams between luminaire bays darken the reflected ceiling rhythm.
    let du_beam = abs(fract(hit_u / 3.0 + 0.5) - 0.5) * 3.0;
    var beam_mask = (1.0 - smoothstep(0.16, 0.18 + cone_u, du_beam)) * in_box * up_fade * dist_fade;
// sf:STATION&PROCEDURAL_AA+
    beam_mask = aa_filtered_line(hit_u / 3.0, 0.34 / 3.0, max(2.0 * cone_u, 0.10) / 3.0) * in_box * up_fade * dist_fade;
// sf:STATION+
    let ceil_coffer = mix(1.0, 0.52, beam_mask * (1.0 - smoothstep(0.25, 0.65, rough)));
    let bay_tint = mix(vec3<f32>(0.96, 1.00, 0.95), vec3<f32>(1.04, 0.99, 0.90), st_hash(vec2<f32>(floor(hit_u / 3.0), 3.7)));
    let trough_rad = bay_tint * (15.0 * trough_w);
    let wall_contrast = 0.78 + 0.34 * smoothstep(-0.7, 0.7, abs(dot(refl.xz, wa_xz)));
    let env_light = mix(vec3<f32>(max(light_luma, 0.48)), light, 0.78);
    let dielectric_env = env_light * mix(ST_ENV_SHARE * 0.52, ST_ENV_SHARE * 1.50 * ceil_coffer, smoothstep(-0.45, 0.55, refl.y)) * wall_contrast + trough_rad;
    let metal_base = max(light, vec3<f32>(0.34, 0.33, 0.32)) * vec3<f32>(1.02, 1.00, 0.97);
    let lateral_var = 0.62 + 0.66 * smoothstep(-0.62, 0.62, dot(refl.xz, wa_xz));
    let floor_to_ceil = mix(0.28, 1.85 * ceil_coffer, smoothstep(-0.38, 0.44, refl.y));
    let overhead_glow = (0.42 + 0.52 * (0.5 + 0.5 * cos(dot(refl.xz, ua_xz) * 9.0 + along_st * 2.094))) * pow(max(refl.y, 0.0), 1.45) * vec3<f32>(1.04, 1.01, 0.96);
    let metal_env = metal_base * (floor_to_ceil * lateral_var + overhead_glow) + trough_rad * 0.32;
    return mix(dielectric_env, metal_env, smoothstep(0.30, 0.70, metal));
}

// Photoreal UV0-mapped station signs, backlit transit ad lightboxes, TVM/booth displays,
// smoked-acrylic LED train arrival displays, and emergency call-box plaques.
fn st_sign_light(
    s_in: Surface,
    m: Material,
    mi: u32,
    v: vec3<f32>,
    n: vec3<f32>,
    world: vec3<f32>,
    light: vec3<f32>,
    uv: vec2<f32>,
    dft_dx: vec2<f32>,
    dft_dy: vec2<f32>,
) -> vec4<f32> {
    let sg = st_sign(mi);
    let dims_u = textureDimensions(st_signs).xy;
    // (`--true-sources`) the vertex bake is the lamps' light painted on once: a sign has its own
    // light and what the listed lamps give it now
    let baked = light * select(1.0, 0.0, TRUE_SOURCES);
    if (sg.slice < 0 || dims_u.x <= 1u) {
        return vec4<f32>(s_in.albedo * baked + m.emissive.rgb, s_in.alpha);
    }
    let half_tx = vec2<f32>(0.5) / max(vec2<f32>(dims_u), vec2<f32>(2.0));
    let uv_raw = select(uv, uv.yx, sg.rot90 != 0u);
    let gx = select(dft_dx, dft_dx.yx, sg.rot90 != 0u);
    let gy = select(dft_dy, dft_dy.yx, sg.rot90 != 0u);
    // Mip-aware half-texel inset keeps Repeat-mode kit_sampler from wrapping across sign edges at distance.
    let mip_half = min(max(half_tx, 0.55 * max(abs(gx), abs(gy))), vec2<f32>(0.06));
    let uv_s = clamp(uv_raw, mip_half, vec2<f32>(1.0) - mip_half);
    let tex_c = textureSampleGrad(st_signs, kit_sampler, uv_s, sg.slice, gx, gy).rgb;
    let rel_xz = world.xz - ST_ORIGIN;
    let along_st = dot(rel_xz, ST_AXIS);
    let across_st = dot(rel_xz, vec2<f32>(-ST_AXIS.y, ST_AXIS.x));
    let on_concourse = world.y >= ST_LEVEL_Y.x - 0.35;
    let lvl_ceil = select(
        select(ST_CEIL_Y.z, ST_CEIL_Y.y, world.y >= ST_TRACKBED_Y.x - 0.5),
        ST_CEIL_Y.x,
        on_concourse
    );
    let half_w = select(ST_HALF_W.y, ST_HALF_W.x, on_concourse);
    let nv = max(dot(n, v), 1e-4);
    let refl = reflect(-v, n);
    let edge_d = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    // Inner recessed aluminum frame shadow within 2.5% of UV borders (slightly deeper under top frame lip).
    let border_ao = mix(0.76, 1.0, smoothstep(0.0, 0.025, edge_d))
        * mix(0.88, 1.0, smoothstep(0.0, 0.038, uv.y));
    var glass_r = 0.08;
    var ssr_scale = 0.55;
    var spec_scale = 0.80;
    var diff_scale = 0.22;
    var acrylic_w = 0.0;
    var frame_ao = border_ao;
    var emit_c = vec3<f32>(0.0);
    if (sg.kind == ST_SIGN_POSTER) {
        // Backlit ad lightbox behind clear acrylic glazing: balanced internal diffuser + recessed bezel shadow.
        glass_r = 0.08;
        acrylic_w = 0.42;
        let bezel_vig = 0.90 + 0.10 * smoothstep(0.0, 0.06, edge_d);
        let center_glow = 1.02 - 0.06 * length((uv - vec2<f32>(0.5)) * vec2<f32>(1.0, 0.85));
        let raw_e = tex_c * (sg.emissive * bezel_vig * center_glow * border_ao);
        let e_luma = dot(raw_e, vec3<f32>(0.2126, 0.7152, 0.0722));
        emit_c = raw_e / (1.0 + 0.32 * e_luma);
    } else if (sg.kind == ST_SIGN_WAYFINDING) {
        // Opaque matte-black acrylic mask BART/Muni backlit wayfinding lightbox: black background
        // blocks internal fluorescent transmission while cutout letters, arrows & colored badges glow.
        glass_r = 0.14;
        ssr_scale = 0.28;
        spec_scale = 0.55;
        diff_scale = 0.35;
        acrylic_w = 0.22;
        let tex_luma = dot(tex_c, vec3<f32>(0.2126, 0.7152, 0.0722));
        let backlit_mask = smoothstep(0.010, 0.075, tex_luma);
        let diffuser = (0.94 + 0.06 * smoothstep(0.0, 0.04, edge_d)) * (0.97 + 0.04 * sin(uv.y * 3.14159265));
        let raw_e = tex_c * (sg.emissive * diffuser * border_ao * backlit_mask);
        let e_luma = dot(raw_e, vec3<f32>(0.2126, 0.7152, 0.0722));
        emit_c = raw_e / (1.0 + 0.16 * e_luma);
    } else if (sg.kind == ST_SIGN_LED) {
        // Smoked-acrylic overhead LED arrival board: deep smoked glazing + true-color RGB LED halation.
        glass_r = 0.06;
        ssr_scale = 0.62;
        spec_scale = 0.80;
        diff_scale = 0.06;
        acrylic_w = 0.28;
        frame_ao = mix(0.82, 1.0, smoothstep(0.0, 0.025, edge_d));
        let px_luma = dot(tex_c, vec3<f32>(0.2126, 0.7152, 0.0722));
        let led_mask = smoothstep(0.015, 0.14, px_luma);
        // Subtle 4-tap smoked-acrylic internal true-color LED halation around active characters/line bullets.
        let h_off = vec2<f32>(0.0045, 0.0085);
        let h_gx = gx * 4.5;
        let h_gy = gy * 4.5;
        let h0 = textureSampleGrad(st_signs, kit_sampler, clamp(uv_s + vec2<f32>(h_off.x, 0.0), mip_half, vec2<f32>(1.0) - mip_half), sg.slice, h_gx, h_gy).rgb;
        let h1 = textureSampleGrad(st_signs, kit_sampler, clamp(uv_s - vec2<f32>(h_off.x, 0.0), mip_half, vec2<f32>(1.0) - mip_half), sg.slice, h_gx, h_gy).rgb;
        let h2 = textureSampleGrad(st_signs, kit_sampler, clamp(uv_s + vec2<f32>(0.0, h_off.y), mip_half, vec2<f32>(1.0) - mip_half), sg.slice, h_gx, h_gy).rgb;
        let h3 = textureSampleGrad(st_signs, kit_sampler, clamp(uv_s - vec2<f32>(0.0, h_off.y), mip_half, vec2<f32>(1.0) - mip_half), sg.slice, h_gx, h_gy).rgb;
        let halo_avg = 0.25 * (h0 + h1 + h2 + h3);
        let halo_luma = dot(halo_avg, vec3<f32>(0.2126, 0.7152, 0.0722));
        let led_halation = halo_avg * (sg.emissive * 0.24 * smoothstep(0.02, 0.24, halo_luma));
        emit_c = (tex_c * (sg.emissive * (0.04 + 1.04 * led_mask)) + led_halation) * frame_ao;
    } else {
        // Ambient-lit matte vinyl/enamel/anodized architectural plaque (Muni shaft direction plaque, wall 'E', Emergency Box).
        glass_r = 0.36;
        ssr_scale = 0.0;
        spec_scale = 0.52;
        diff_scale = 1.0;
        frame_ao = mix(0.86, 1.0, smoothstep(0.0, 0.025, edge_d));
        emit_c = tex_c * sg.emissive;
    }
    // (`lights_out`) a sign, poster or board is a source: its own table's light goes out too
    emit_c = emit_c * (1.0 - look.sources.x);
    let dfg = lk_dfg(nv, glass_r);
    let fss = vec3<f32>(0.04) * dfg.x + vec3<f32>(dfg.y);
    var env_c: vec3<f32>;
    if (iv_enabled()) {
        // Unified multi-volume path: parallax-corrected local interior probe + smooth fallback.
        let iv_s = iv_eval(world);
        let iv_b = select(max(dot(baked, vec3<f32>(0.2126, 0.7152, 0.0722)) * 0.45, 0.16), iv_s.ambient_floor.w, iv_s.ambient_floor.w > 0.0);
        let iv_col = select(select(vec3<f32>(0.96, 0.94, 0.90), iv_s.ambient_floor.rgb, iv_s.weight > 0.01), vec3<f32>(0.0), TRUE_SOURCES);
        let iv_fb = iv_env_fallback(refl, iv_col, iv_b);
        var iv_p = vec4<f32>(0.0);
        if (frame.copy_step.z < 0.5 && iv_s.weight > 0.01 && (iv_s.flags & IV_PARALLAX_PROBE) != 0u) {
            iv_p = pg_sample_interior(world, refl, glass_r, iv_s.probe_box_min.xyz, iv_s.probe_box_max.xyz, iv_s.probe_box_min.w);
        }
        env_c = mix(iv_fb, iv_p.rgb, iv_p.w);
        if (acrylic_w > 0.01) {
            let refl_glaze = normalize(vec3<f32>(refl.x, max(refl.y, 0.16 + 0.26 * (1.0 - uv.y)), refl.z));
            let gl_fb = iv_env_fallback(refl_glaze, iv_col, max(iv_b, 0.35));
            var gl_p = vec4<f32>(0.0);
            if (frame.copy_step.z < 0.5 && iv_s.weight > 0.01 && (iv_s.flags & IV_PARALLAX_PROBE) != 0u) {
                gl_p = pg_sample_interior(world, refl_glaze, 0.08, iv_s.probe_box_min.xyz, iv_s.probe_box_max.xyz, iv_s.probe_box_min.w);
            }
            let env_glaze = mix(gl_fb, gl_p.rgb, gl_p.w);
            let fres_graz = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
            let cool_tint = vec3<f32>(0.94, 0.98, 1.05);
            env_c = mix(env_c, env_glaze * cool_tint, clamp(acrylic_w * (0.45 + 1.35 * fres_graz), 0.0, 0.85));
        }
    } else {
        env_c = st_ceiling_env(world, refl, baked, along_st, across_st, lvl_ceil, half_w, glass_r, nv, 0.0);
        // Front acrylic glazing grazing Fresnel reflection (F0 = 0.04, roughness 0.08): reflects cool overhead
        // fluorescent ceiling light troughs across vertical posters, TVM screens, and glass-fronted wayfinding.
        if (acrylic_w > 0.01) {
            let refl_glaze = normalize(vec3<f32>(refl.x, max(refl.y, 0.16 + 0.26 * (1.0 - uv.y)), refl.z));
            let env_glaze = st_ceiling_env(world, refl_glaze, max(baked, vec3<f32>(0.85)), along_st, across_st, lvl_ceil, half_w, 0.08, nv, 0.0);
            let fres_graz = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
            let cool_tint = vec3<f32>(0.94, 0.98, 1.05);
            env_c = mix(env_c, env_glaze * cool_tint, clamp(acrylic_w * (0.45 + 1.35 * fres_graz), 0.0, 0.85));
        }
    }
    var ssr = vec4<f32>(0.0);
    if (ssr_scale > 0.01) {
        let s = sky_ssr(world, n, v, glass_r);
        ssr = vec4<f32>(min(s.rgb, baked * 3.0 + vec3<f32>(1.6)), s.a * ssr_scale);
    }
    let spec_c = sky_sr_spec(env_c, ssr, fss, 1.0) * spec_scale;
    var loc_sign = vec3<f32>(0.0);
    if (iv_enabled() && diff_scale > 0.5) {
        loc_sign = sky_local_lights_ao(world, n, v, tex_c * (diff_scale * frame_ao), vec3<f32>(0.04), glass_r, 1.0);
    }
    let lit = tex_c * baked * (diff_scale * frame_ao * (vec3<f32>(1.0) - fss)) + loc_sign + emit_c + spec_c;
    return vec4<f32>(lit, 1.0);
}

// A station surface lit by its bake alone, as a bore by its lamps (structures.wgsl `sx_bore_light_at`):
// no sun, sky, probes or screen GI reach it underground. `light` is the pass in the rig's units (the
// house's bakes' too): Cycles' diffuse pass is the light a white diffuser sends, so albedo x light.
// The floors under a point of the station: x over the nearest deck, y over the nearest track bed (99: none).
// A platform is a floor only where its deck is (`StationLayout::floor_dy`); past its edges the track bed is.
fn st_floor_dy(y: f32, across: f32) -> vec2<f32> {
    let on = vec3<bool>(
        true,
        across >= ST_DECK.x - ST_DECK_LIP && across <= ST_DECK.y + ST_DECK_LIP,
        across >= ST_DECK.z - ST_DECK_LIP && across <= ST_DECK.w + ST_DECK_LIP,
    );
    let d = vec3<f32>(y) - ST_LEVEL_Y;
    let floor = select(vec3<f32>(99.0), max(d, vec3<f32>(0.0)), on & (d >= vec3<f32>(-0.04)));
    let t = vec2<f32>(y) - ST_TRACKBED_Y;
    let bed = select(vec2<f32>(99.0), max(t, vec2<f32>(0.0)), t >= vec2<f32>(-0.04));
    return vec2<f32>(min(floor.x, min(floor.y, floor.z)), min(bed.x, bed.y));
}

// The ceiling over a point of the station: its storey's, or the one above where the storey is open there
// (`StationLayout::ceil_at`), so no cove shade lies on a wall that runs up through a void.
fn st_ceil_at(y: f32, along: f32, across: f32) -> f32 {
    if (y >= ST_LEVEL_Y.x - 0.35) { return ST_CEIL_Y.x; }
    if (y >= ST_TRACKBED_Y.x - 0.5) { return select(ST_CEIL_Y.y, ST_CEIL_Y.x, st_open_0(along, across)); }
    return select(ST_CEIL_Y.z, ST_CEIL_Y.y, st_open_1(along, across));
}

fn st_baked_light(
    s_in: Surface,
    m: Material,
    v: vec3<f32>,
    n_geom: vec3<f32>,
    world: vec3<f32>,
    light: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    rough_scuff_in: f32,
    is_esc_step: bool,
    has_cc0_tex: bool,
) -> vec4<f32> {
    var s = s_in;
    var n = s.n;
    var rough = clamp(s.rough, 0.03, 1.0);
    let ua = vec3<f32>(ST_AXIS.x, 0.0, ST_AXIS.y);
    let wa = vec3<f32>(-ST_AXIS.y, 0.0, ST_AXIS.x);
    let rel_xz = world.xz - ST_ORIGIN;
    let along_st = dot(rel_xz, ST_AXIS);
    let across_st = dot(rel_xz, vec2<f32>(-ST_AXIS.y, ST_AXIS.x));
    let fw = length(dpx) + length(dpy);
    // Heights over the floors under the point, from eo-landmarks `subway_deck::build`: a deck counts only
    // where it is, so no floor shade lies in the middle of a track wall.
    let under = st_floor_dy(world.y, across_st);
    let dy_floor = under.x;
    let dy_lvl = min(under.x, under.y);
    let on_concourse = world.y >= ST_LEVEL_Y.x - 0.35;
    let lvl_ceil = st_ceil_at(world.y, along_st, across_st);
    let half_w = select(ST_HALF_W.y, ST_HALF_W.x, on_concourse);
    let dy_ceil = max(lvl_ceil - world.y, 0.0);
    // C-infinity smooth overhead fluorescent luminaire attraction (zero bay/row discontinuity seams).
    let row_v = max(half_w * 0.56, 1.0);
    let du_u = sin(along_st * (2.0 * PI / 3.0)) * 0.85;
    let du_v = -sin(clamp(across_st / row_v, -1.35, 1.35) * (2.0 * PI)) * min(row_v * 0.32, 1.6);
    let lamp_dy = max((lvl_ceil - 0.54) - world.y, 0.35);
    let to_lamp = ua * du_u + wa * du_v + vec3<f32>(0.0, lamp_dy, 0.0);
    var l_dom = normalize(to_lamp);
    if (n_geom.y < -0.5) {
        l_dom = normalize(vec3<f32>(l_dom.x, -0.55, l_dom.z));
    }
    var st_spec = vec3<f32>(0.0);
    // ADA 705.1 yellow platform-edge tactile warning strip:
    // - When backed by a real 4K CC0 scanned TactilePaving set (`has_cc0_tex`), preserve the crisp 4K
    //   scanned truncated-dome albedo, normal, roughness & AO directly, adding only subtle modular panel
    //   seams, commuter-path patina & overhead GGX sheen off the real scanned normals.
    // - When untextured (`--no-station-textures` / `--no-cc0`), fall back to procedural 60 mm domes.
    let is_tactile = !is_esc_step && !on_concourse && dy_floor < 0.14 && s.metal < 0.1 && s.alpha > 0.95 && n_geom.y > 0.7 && m.base.r > 0.55 && m.base.g > 0.30 && m.base.b < 0.15;
    if (is_tactile) {
        let p = vec2<f32>(along_st, across_st);
        // 0.60 m modular tactile tile panel grid along platform edge (tile seams + subtle per-tile aging).
        let tile_u = p.x / 0.60;
        let tile_id = floor(tile_u);
        let tile_f = fract(tile_u);
        let seam_d = min(tile_f, 1.0 - tile_f) * 0.60;
        let keep_seam = 1.0 - smoothstep(0.004, 0.024, fw);
        var seam_m = (1.0 - smoothstep(0.0020, 0.0050 + fw * 0.5, seam_d)) * keep_seam;
// sf:STATION&PROCEDURAL_AA+
        seam_m = aa_filtered_line(tile_u, 0.007 / 0.60, fw / 0.60);
// sf:STATION+
        let scuff_lane = st_noise(p * vec2<f32>(0.75, 2.8) + vec2<f32>(2.3, 6.1));
        let scuff_fine = st_noise(p * vec2<f32>(5.2, 8.6) + vec2<f32>(8.7, 1.4));
        let wear_scuff = 0.65 * scuff_lane + 0.35 * scuff_fine;
        if (ST_WEAR) {
            // (`--station-wear`) soles and gum where people step to the doors.
            let trod = smoothstep(0.46, 0.76, st_noise(p / 0.21 + vec2<f32>(9.0, 3.0)) * 0.55 + st_noise(p / 1.7) * 0.45);
            let black = smoothstep(0.78, 0.84, st_noise(p / 0.045)) * (1.0 - smoothstep(0.015, 0.05, fw));
            s.albedo = mix(s.albedo, s.albedo * vec3<f32>(0.50, 0.48, 0.46), ST_WEAR_K * clamp(0.75 * trod + 0.7 * black, 0.0, 1.0));
            // chips off the tile's edges and worn-through crowns, grey showing.
            let chip = smoothstep(0.80, 0.86, st_noise(p / 0.028 + vec2<f32>(3.0, 71.0))) * (1.0 - smoothstep(0.008, 0.03, fw));
            let edge_at = abs(fract(p.x / 0.60 + 0.5) - 0.5) * 0.60;
            s.albedo = mix(s.albedo, vec3<f32>(0.16, 0.15, 0.14), ST_WEAR_K * chip);
            s.albedo = s.albedo * (1.0 - ST_WEAR_K * 0.45 * (1.0 - smoothstep(0.004, 0.004 + fw, edge_at)) * (1.0 - smoothstep(0.01, 0.05, fw)));
        }
        if (has_cc0_tex) {
            // TactilePaving003 already carries real photographed 0.30 m tile seams, 60 mm truncated dome bevels,
            // and inter-dome grime at 4K: preserve them 100% cleanly (NO procedural dot or seam override!), adding
            // only gentle macro commuter-path patina + overhead trough GGX sheen directly off the 4K dome normals.
            let macro_tile = 0.96 + 0.07 * st_hash(vec2<f32>(floor(p.x / 0.30), 7.3));
            var tac_col = s.albedo * ((0.95 + 0.08 * wear_scuff) * macro_tile);
            let tac_luma = dot(tac_col, vec3<f32>(0.2126, 0.7152, 0.0722));
            tac_col = mix(tac_col, vec3<f32>(tac_luma * 0.84), 0.10 * smoothstep(0.52, 0.88, wear_scuff));
            s.albedo = tac_col;
            rough = clamp(rough + (wear_scuff - 0.45) * 0.08, 0.32, 0.96);
            let dome_ggx = lk_ggx(n, v, l_dom, vec3<f32>(0.04), rough);
            st_spec = st_spec + light * dome_ggx * (0.26 * max(dot(n, l_dom), 0.0)) * s.ao;
        } else {
            let tile_tone = 0.94 + 0.11 * st_hash(vec2<f32>(tile_id, 7.3));
            // Subtle recessed stainless corner anchor bolts inset 4.5 cm from each 0.60 m tile seam.
            let bolt_u = min(abs(tile_f * 0.60 - 0.045), abs((1.0 - tile_f) * 0.60 - 0.045));
            let across_tile = fract(p.y / 0.60) * 0.60;
            let bolt_v = min(abs(across_tile - 0.065), abs(0.60 - across_tile - 0.065));
            let bolt_r = length(vec2<f32>(bolt_u, bolt_v));
            let keep_bolt = 1.0 - smoothstep(0.003, 0.016, fw);
            let bolt_head = (1.0 - smoothstep(0.0042, 0.0062 + fw * 0.4, bolt_r)) * keep_bolt;
            let bolt_ring = smoothstep(0.0042, 0.0065, bolt_r) * (1.0 - smoothstep(0.0075, 0.0105 + fw * 0.4, bolt_r)) * keep_bolt;
            let cell = (fract(p / 0.06) - 0.5) * 0.06;
            let d = length(cell);
            let keep = 1.0 - smoothstep(0.012, 0.048, fw);
            let e = max(fw * 0.72, 0.0012);
            let dome_mask = (1.0 - seam_m) * (1.0 - clamp(bolt_head + bolt_ring, 0.0, 1.0));
            var dome = (1.0 - smoothstep(0.0115 - e, 0.0155 + e, d)) * dome_mask;
// sf:STATION&PROCEDURAL_AA+
            let dome_near = (1.0 - aa_smooth_step(0.0135, d, max(fw, 0.004))) * dome_mask;
            dome = mix(dome_near, 0.159 * dome_mask, smoothstep(0.018, 0.055, fw));
// sf:STATION+
            let crown = (1.0 - smoothstep(0.0085 - e, 0.012 + e, d)) * dome_mask;
            let shoulder = smoothstep(0.0085, 0.0125, d) * (1.0 - smoothstep(0.0125, 0.017 + e, d)) * dome_mask;
            // Multi-scale commuter wear: brake-dust / rubber-heel scuffs settled in valleys + burnished crowns.
            let grime = st_noise(p * 1.4 + vec2<f32>(4.1, 7.3));
            let edge_wear = (0.87 + 0.14 * wear_scuff) * tile_tone;
            let dome_k = mix(0.50 + 0.16 * grime, 1.05 + 0.04 * wear_scuff, dome);
            var tac_col = s.albedo * mix(0.82 + 0.08 * grime, dome_k, keep) * edge_wear;
            // Subtle desaturated rubber-sole scuffing in worn commuter paths (breaks flat plastic yellow).
            let tac_luma = dot(tac_col, vec3<f32>(0.2126, 0.7152, 0.0722));
            tac_col = mix(tac_col, vec3<f32>(tac_luma * 0.76), (0.14 + 0.14 * (1.0 - dome)) * smoothstep(0.45, 0.85, wear_scuff));
            // Dark tile expansion seam & recessed bolt shadow ring; metallic stainless bolt cap.
            tac_col = mix(tac_col, vec3<f32>(0.09, 0.08, 0.07), seam_m * 0.88);
            tac_col = tac_col * (1.0 - 0.55 * bolt_ring);
            tac_col = mix(tac_col, vec3<f32>(0.54, 0.55, 0.57), bolt_head * 0.88);
            s.albedo = tac_col;
            s.metal = mix(s.metal, 0.78, bolt_head);
            s.ao = s.ao * mix(1.0, mix(0.74, 1.0, dome), keep) * (1.0 - 0.42 * seam_m) * (1.0 - 0.35 * bolt_ring);
            rough = clamp(mix(0.76, mix(0.88, mix(0.60, 0.40 + 0.08 * wear_scuff, crown), dome), keep) + 0.12 * seam_m, 0.34, 0.95);
            rough = mix(rough, 0.30, bolt_head);
            let dir = cell / max(d, 1e-5);
            n = normalize(n + (ua * dir.x + wa * dir.y) * (0.58 * shoulder * keep));
            let dome_ggx = lk_ggx(n, v, l_dom, vec3<f32>(0.04), rough);
            st_spec = st_spec + light * dome_ggx * (0.26 * max(dot(n, l_dom), 0.0) * keep) * s.ao;
        }
    }
    // Walkable station floors: subtle foot-traffic scuff tracks & patina along pedestrian lanes
    // (leaves edges & column zones slightly sleeker and more reflective while breaking uniform CG sheen).
    let is_floor = !is_esc_step && !is_tactile && s.metal < 0.15 && s.alpha > 0.95 && n_geom.y > 0.80 && dy_floor < 0.18;
    if (is_floor && rough < 0.72) {
        let lane = select(
            smoothstep(0.6, 1.6, abs(across_st)) * (1.0 - smoothstep(2.6, 3.6, abs(across_st))),
            smoothstep(0.3, 1.2, abs(across_st)) * (1.0 - smoothstep(4.5, half_w, abs(across_st))),
            on_concourse
        );
        let scuff_macro = st_noise(vec2<f32>(along_st * 0.35 + 1.3, across_st * 0.75 + 4.7));
        let scuff_micro = st_noise(vec2<f32>(along_st * 1.9 + 7.1, across_st * 2.4 + 2.9));
        let scuff = 0.65 * scuff_macro + 0.35 * scuff_micro;
        let scuff_gain = select(0.08, rough_scuff_in, rough_scuff_in >= 0.0);
        rough = clamp(rough + (scuff - 0.35) * scuff_gain * (0.35 + 0.65 * lane), 0.10, 0.75);
        s.albedo = s.albedo * (1.0 - 0.045 * lane * scuff);
    }
    // Grounded player contact shadow on baked station floors, landings, and stairs (matches subway_deck).
    if (SF_LANDMARK_ACCESS && n_geom.y > 0.45 && s.alpha > 0.95) {
        let pl_occ = deck_player_occlusion(world, n_geom);
        s.ao = s.ao * mix(0.24, 1.0, pl_occ);
    }
    // Grounded floor-contact AO, baseboard grime, and ceiling-cove darkening at the true dynamic level heights.
    let is_vertical = abs(n_geom.y) < 0.78;
// sf:STATION&PHYSICAL_MATERIALS+
    let wall_contact = s.metal < 0.20;
// sf:STATION&!PHYSICAL_MATERIALS+
    let wall_contact = true;
// sf:STATION+
    if (wall_contact && is_vertical && s.alpha > 0.95) {
        let contact_tight = 0.36 + 0.64 * smoothstep(0.0, 0.20, dy_lvl);
        let contact_soft = 0.86 + 0.14 * smoothstep(0.0, 0.65, dy_lvl);
        let ceil_cove = 0.80 + 0.20 * smoothstep(0.0, 0.38, dy_ceil);
        s.ao = s.ao * contact_tight * contact_soft * ceil_cove;
        if (s.metal < 0.2 && dy_lvl < 0.42) {
            let base_m = 1.0 - smoothstep(0.0, 0.38, dy_lvl);
            let mop = st_noise(vec2<f32>(along_st * 1.1 + across_st * 1.1 + 3.4, dy_lvl * 5.0 + 1.2));
            s.albedo = s.albedo * (1.0 - 0.11 * base_m * (0.55 + 0.45 * mop));
            rough = clamp(rough + 0.10 * base_m, 0.04, 0.98);
        }
    }
    // Brushed 304 stainless hardware (faregates, benches, bins, handrails, escalator skirts, elevator framing):
    // preserves 4K CC0 normal/roughness/AO/metalness maps cleanly + subtle #4 directional brushed sheen +
    // analytical anisotropic GGX specular from the phase-locked overhead fluorescent troughs.
    if (s.metal > 0.5 && s.alpha > 0.95) {
        rough = clamp(rough, 0.16, 0.68);
        let u_m = along_st + across_st;
        let fine_g = (st_noise(vec2<f32>(u_m / 0.0028, world.y / 0.18)) - 0.5) * (1.0 - smoothstep(0.0012, 0.006, fw));
        let mid_g  = (st_noise(vec2<f32>(u_m / 0.016,  world.y / 0.48)) - 0.5) * (1.0 - smoothstep(0.006, 0.028, fw));
        let panel_mottle = st_noise(vec2<f32>(u_m * 0.55, world.y * 0.55) + vec2<f32>(3.7, 8.1)) - 0.5;
        let grain_sum = 0.45 * fine_g + 0.35 * mid_g + 0.20 * panel_mottle;
        s.albedo = s.albedo * (1.0 + 0.06 * grain_sum);
        rough = clamp(rough + 0.045 * grain_sum, 0.16, 0.68);
        let l_dir = normalize(to_lamp + v * 0.45);
        let h_dir = normalize(l_dir + v);
        let ndotl = max(dot(n, l_dir), 0.0);
        let ndoth = max(dot(n, h_dir), 0.0);
        let t_up = normalize(select(vec3<f32>(0.0, 1.0, 0.0), ua, abs(n.y) > 0.85));
        let b_ax = normalize(cross(n, t_up));
        let t_ax = normalize(cross(b_ax, n));
        let ax = clamp(rough * 0.42, 0.09, 0.22);
        let ay = clamp(rough * 1.00, 0.22, 0.52);
        let hx = dot(h_dir, t_ax) / ax;
        let hy = dot(h_dir, b_ax) / ay;
        let denom = hx * hx + hy * hy + ndoth * ndoth;
        let d_aniso = 1.0 / (3.14159265 * ax * ay * denom * denom + 1e-4);
        let l_f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
        let lh = max(dot(l_dir, h_dir), 0.0);
        let fr_s = l_f0 + (vec3<f32>(1.0) - l_f0) * pow(1.0 - lh, 5.0);
        let trough_light = max(light, vec3<f32>(0.36, 0.35, 0.34)) * vec3<f32>(1.04, 1.01, 0.96);
        st_spec = st_spec + trough_light * fr_s * (d_aniso * 0.20 * (0.22 + 0.78 * ndotl)) * s.ao;
    }
    // Subtle vertical precast weathering on lower Muni & BART track walls (anchored to true dynamic dy_lvl).
    if (s.metal < 0.1 && s.alpha > 0.95 && abs(n_geom.y) < 0.35 && world.y < ST_LEVEL_Y.x - 1.0 && s.albedo.r > 0.38) {
        let streak = st_noise(vec2<f32>(along_st * 1.4 + 2.3, world.y * 0.28 + 5.1));
        let low_w = 1.0 - smoothstep(0.0, 2.2, dy_lvl);
        s.albedo = s.albedo * (0.94 + 0.10 * streak) * (1.0 - 0.15 * low_w * streak);
    }
    // Polished transit marble/terrazzo floors carry a clear commercial floor-sealer sheen over honed stone:
    // cleanly separates glossy tile interiors (rough <= 0.56) from matte recessed grout (0.92) & concrete (> 0.64).
    let floor_coat = select(0.0, 1.0 - smoothstep(0.46, 0.62, rough), is_floor);
    let refl_rough = mix(rough, clamp(rough * 0.60, 0.16, 0.28), floor_coat * 0.88);
    let dn_l = dot(n - n_geom, l_dom);
    let n_relief = clamp(1.0 + dn_l * 0.85, 0.62, 1.38);
    let diffuse = s.albedo * (1.0 - s.metal);
    let f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
    let nv = max(dot(n, v), 1e-4);
    let dfg = lk_dfg(nv, refl_rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    // Moderate redundant diffuse wash on backlit posters & transit screens (excludes bright ceiling tubes & signs).
    let max_emit = max(m.emissive.r, max(m.emissive.g, m.emissive.b));
    let is_backlit_panel = max_emit > 0.01 && max_emit < 2.4 && abs(n_geom.y) < 0.35 && s.metal < 0.2 && s.alpha > 0.95;
    let diff_scale = select(1.0, 0.68, is_backlit_panel);
    var lit = diffuse * light * (vec3<f32>(1.0) - fss) * (s.ao * n_relief * diff_scale) + st_spec;
    let refl = reflect(-v, n);
    let env_grad = st_ceiling_env(world, refl, light, along_st, across_st, lvl_ceil, half_w, refl_rough, nv, s.metal);
    // Roughness-modulated screen-space reflections: polished/sealed marble floors (with soft contact-hardened
    // reflections of benches, bins, columns, signs & ceiling strips), tempered glass, and gated brushed metal.
    let floor_ssr_w = floor_coat * (1.0 - smoothstep(0.12, 0.42, refl_rough));
    let other_ssr_w = 1.0 - smoothstep(0.10, 0.38, rough);
    var ssr_w = select(other_ssr_w, floor_ssr_w, is_floor);
    if (s.metal > 0.5) {
        ssr_w = ssr_w * 0.22;
    } else if (s.alpha < 0.95) {
        ssr_w = (1.0 - smoothstep(0.06, 0.32, rough)) * 0.75;
    }
    var ssr = vec4<f32>(0.0);
    if (ssr_w > 0.01) {
        let ssr_r = select(rough, min(refl_rough, 0.29), is_floor);
        ssr = sky_ssr(world, n, v, ssr_r);
        let l_luma = dot(light, vec3<f32>(0.2126, 0.7152, 0.0722));
        let s_luma = dot(ssr.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let max_lum = select(max(l_luma * 5.0 + 3.2, 6.5), max(l_luma * 2.2 + 0.6, 2.0), s.metal > 0.5);
        let cap_k = select(1.0, max_lum / max(s_luma, 1e-4), s_luma > max_lum);
        ssr = vec4<f32>(ssr.rgb * cap_k, ssr.a * ssr_w);
    }
    lit = lit + sky_sr_spec(env_grad, ssr, fss, s.ao);
    // Tubes, signs, screens, and backlit photo/transit posters (keep backlit colours vivid & natural under AgX).
    var tex_emit = select(
        m.emissive.rgb,
        m.emissive.rgb * clamp(s.albedo / max(m.base.rgb, vec3<f32>(0.04)), vec3<f32>(0.0), vec3<f32>(2.4)),
        max_emit > 0.001 && any(abs(s.albedo - m.base.rgb) > vec3<f32>(0.005))
    );
    if (is_backlit_panel) {
        let e_luma = dot(tex_emit, vec3<f32>(0.2126, 0.7152, 0.0722));
        tex_emit = tex_emit / (1.0 + 0.22 * e_luma);
    }
    lit = lit + tex_emit;
    // Tempered architectural balustrade & elevator shaft glass: physical Fresnel grazing visibility from both sides.
    let out_a = select(s.alpha, clamp(s.alpha + 0.36 * pow(1.0 - nv, 3.0), 0.04, 0.88), s.alpha < 0.95);
    return vec4<f32>(lit, out_a);
}

// (`--station-wear`, surface_wear.rs) The strength, here so the lab can overlay
// it (0: the station as before), and the share of the scan's clouds taken out.
const ST_WEAR_K: f32 = 1.0;
const ST_WEAR_EVEN: f32 = 0.85;

// A station's age by what causes it. `p` metres in the face's plane (a floor:
// along and across the station; a wall: along and up), `fw` the pixel's size
// there. Nothing repeats: every field is hashed or noised from `p` itself.
fn st_wear(s: ptr<function, Surface>, p: vec2<f32>, fw: vec2<f32>, n: vec3<f32>) {
    let px = max(fw.x, fw.y);
    var c = (*s).albedo;
    var rough = (*s).rough;
    if (n.y > 0.75) {
        // spills and ground-in dirt, in patches the mop went round.
        let soil = smoothstep(0.56, 0.78, st_noise(p / 2.9 + vec2<f32>(3.1, 8.7)) * 0.65 + st_noise(p / 0.41) * 0.35);
        c = c * (1.0 - 0.15 * soil * (0.5 + st_noise(p / 0.06))) * (0.93 + 0.14 * st_noise(p / 7.3 + vec2<f32>(1.0, 2.0)));
        // a dropped drink, dried: the outline splashed and broken, a faint body, its rim the darker.
        let splash = vec2<f32>(st_noise(p / 0.09), st_noise(p / 0.09 + vec2<f32>(7.3, 2.1))) * 0.18
            + vec2<f32>(st_noise(p / 0.031), st_noise(p / 0.031 + vec2<f32>(1.7, 8.9))) * 0.06 - vec2<f32>(0.12);
        let pool = st_noise((p + splash) / 0.55 + vec2<f32>(19.0, 4.0));
        let spill = smoothstep(0.76, 0.775, pool) * step(0.6, st_hash(floor(p / 2.2)));
        let rim = spill * (1.0 - smoothstep(0.775, 0.80, pool));
        c = c * (1.0 - 0.07 * spill - 0.11 * rim * (1.0 - smoothstep(0.01, 0.04, px)));
        rough = rough - 0.05 * spill + 0.08 * soil;
        // heels drag along the way people walk.
        let drag = smoothstep(0.70, 0.86, st_noise(vec2<f32>(p.x / 0.35, p.y / 0.025))) * smoothstep(0.45, 0.7, st_noise(p / 0.9));
        c = c * (1.0 - 0.30 * drag * (1.0 - smoothstep(0.01, 0.05, px)));
        // gum trodden flat, a few to the square metre.
        let cell = floor(p / 0.42);
        let at = (cell + vec2<f32>(st_hash(cell + vec2<f32>(5.0, 1.0)), st_hash(cell + vec2<f32>(2.0, 9.0))) * 0.8 + vec2<f32>(0.1)) * 0.42;
        let r = 0.012 + 0.014 * st_hash(cell + vec2<f32>(7.0, 3.0));
        let gum = (1.0 - smoothstep(r - px, r + px, length(p - at))) * step(st_hash(cell), 0.22) * (1.0 - smoothstep(0.02, 0.06, px));
        c = mix(c, c * 0.38, gum);
    } else if (n.y < -0.75) {
        // ceiling panels: each a shade of its own, an open gap between them.
        let size = vec2<f32>(2.44, 1.22);
        let edge = min(fract(p / size), 1.0 - fract(p / size)) * size;
        let gap = max(1.0 - smoothstep(0.008, 0.008 + fw.x, edge.x), 1.0 - smoothstep(0.008, 0.008 + fw.y, edge.y));
        c = c * (0.88 + 0.20 * st_hash(floor(p / size) + vec2<f32>(21.0, 6.0))) * (1.0 - 0.65 * gap * (1.0 - smoothstep(0.03, 0.15, px)));
    } else if (abs(n.y) < 0.6) {
        // the foot of the wall: mop water, dust and boots, ragged along the top.
        let above = vec3<f32>(p.y) - ST_LEVEL_Y;
        var dy = 9.0;
        if (above.x > -0.05) { dy = min(dy, above.x); }
        if (above.y > -0.05) { dy = min(dy, above.y); }
        if (above.z > -0.05) { dy = min(dy, above.z); }
        let ragged = 0.22 + 0.22 * st_noise(vec2<f32>(p.x / 0.37, 3.0));
        let foot = (1.0 - smoothstep(0.4 * ragged, ragged, dy)) * (0.6 + 0.4 * st_noise(p / 0.08));
        c = c * (1.0 - 0.48 * foot);
        rough = rough + 0.08 * foot;
        // cast against panels 2.44 m by 1.22 m: each its own tone, a fine joint,
        // two rows of tie holes.
        let size = vec2<f32>(2.44, 1.22);
        let panel = floor(p / size);
        c = c * (0.90 + 0.18 * st_hash(panel + vec2<f32>(4.0, 11.0)));
        let in_panel = fract(p / size) * size;
        let edge = min(in_panel, size - in_panel);
        let joint = max(1.0 - smoothstep(0.0, 0.004 + fw.x, edge.x), 1.0 - smoothstep(0.0, 0.004 + fw.y, edge.y));
        c = c * (1.0 - 0.28 * joint * (1.0 - smoothstep(0.01, 0.05, px)));
        let tie = length(vec2<f32>(min(abs(in_panel.x - 0.4), abs(in_panel.x - 2.04)), min(abs(in_panel.y - 0.31), abs(in_panel.y - 0.91))));
        c = c * (1.0 - 0.55 * (1.0 - smoothstep(0.014 - px, 0.014 + px, tie)) * (1.0 - smoothstep(0.012, 0.04, px)));
        // water down the face from the joints above: narrow, each its own length.
        let column = floor(p.x / 0.19);
        let wet = step(0.86, st_hash(vec2<f32>(column, floor(p.y / 2.44))));
        let fall = 1.0 - fract(p.y / 2.44);
        let run = wet * exp(-fall * (1.5 + 4.0 * st_hash(vec2<f32>(column, 2.0)))) * st_noise(vec2<f32>(p.x / 0.05, p.y / 0.6));
        c = mix(c, c * vec3<f32>(0.58, 0.52, 0.43), clamp(1.3 * run, 0.0, 1.0));
        // lime leached pale beside some of them.
        let lime = step(0.93, st_hash(vec2<f32>(column + 31.0, floor(p.y / 2.44)))) * exp(-fall * 3.0) * st_noise(vec2<f32>(p.x / 0.03, p.y / 0.3));
        c = c + vec3<f32>(0.10, 0.10, 0.095) * lime;
    }
    (*s).albedo = clamp(mix((*s).albedo, c, ST_WEAR_K), vec3<f32>(0.03), vec3<f32>(0.85));
    (*s).rough = clamp(mix((*s).rough, rough, ST_WEAR_K), 0.04, 1.0);
}

// A station surface from the 4K CC0 sets (station.rs `st_tex`): station-aligned projection, albedo
// normalization, tile tone/shift variation, physically recessed tile/panel grout joints (beveled normal,
// matte grout roughness, crevice AO, subtle per-tile micro-tilt), 4K normal/roughness/AO/metalness support.
// Returns the optional per-material rough_scuff override (< 0.0: automatic).
fn st_textured(s: ptr<function, Surface>, mi: u32, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) -> f32 {
    let t = st_tex(mi);
    if (t.layer < 0 || !cc0_on(CC0_RUN_ON)) {
        return -1.0;
    }
    let ua = vec3<f32>(ST_AXIS.x, 0.0, ST_AXIS.y);
    let wa = vec3<f32>(-ST_AXIS.y, 0.0, ST_AXIS.x);
    let an = vec3<f32>(abs(dot(n, ua)), abs(n.y), abs(dot(n, wa)));
    var ta = ua;
    var tb = wa;
    if (an.y < max(an.x, an.z)) {
        // a wall: along it and up
        tb = vec3<f32>(0.0, 1.0, 0.0);
        if (an.x > an.z) {
            ta = wa;
        }
    }
    let world_rel = vec3<f32>(world.x - ST_ORIGIN.x, world.y, world.z - ST_ORIGIN.y);
    let p = vec2<f32>(dot(world_rel, ta), dot(world_rel, tb));
    let gp = vec2<f32>(dot(dpx, ta), dot(dpx, tb));
    let gq = vec2<f32>(dot(dpy, ta), dot(dpy, tb));
    var uv = p * t.inv_m;
    if (t.shift.x > 0.0) {
        let cell = floor(p / t.shift);
        uv = uv + vec2<f32>(st_hash(cell), st_hash(cell + vec2<f32>(17.3, 5.1))) * vec2<f32>(13.7, 7.3);
    }
    let tap = cc0_tap(uv, gp * t.inv_m, gq * t.inv_m, t.layer);
    var c = tap.alb.rgb * (t.albedo / max(cc0_lmean(t.layer).rgb, vec3<f32>(1e-3)));
    // (`--station-wear`) the scan's clouds, a third of a metre and wider, come back
    // with every repeat: divide them out and keep its grain.
    if (ST_WEAR && t.shift.x <= 0.0 && t.extra0.x < 0.5) {
        let wide = 1.0 / 10.0;
        let low = cc0_tap(uv, vec2<f32>(wide, 0.0), vec2<f32>(0.0, wide), t.layer);
        let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
        let even = clamp(dot(cc0_lmean(t.layer).rgb, luma) / max(dot(low.alb.rgb, luma), 1e-3), 0.6, 1.6);
        c = c * mix(1.0, even, ST_WEAR_EVEN * ST_WEAR_K);
    }
    c = mix(c, t.albedo, t.flatten);
    c = mix(vec3<f32>(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722))), c, t.saturation);
    if (t.tone.x > 0.0) {
        c = c * mix(t.tone.z, 1.0, st_hash(floor(p / t.tone.xy) + vec2<f32>(3.1, 9.7)));
    }
    let ex_metal = t.extra0.x;
    let grout_depth = t.extra0.y;
    let grout_rough = t.extra0.z;
    let ao_str = t.extra0.w;
    if (ex_metal >= 0.0) {
        (*s).metal = clamp(ex_metal, 0.0, 1.0);
    }
    if ((*s).metal > 0.5 && tap.metal > 0.15) {
        // Preserve brushed stainless metalness while picking up real 4K scanned metalness micro-variation (e.g. Metal009).
        (*s).metal = clamp((*s).metal * mix(0.80, 1.0, tap.metal), 0.55, 1.0);
    }
    if (t.rough.y > 0.0) {
        (*s).rough = clamp(t.rough.x + t.rough.y * tap.rough, 0.04, 1.0);
    } else if (t.rough.x > 0.0) {
        (*s).rough = clamp(t.rough.x, 0.04, 1.0);
    }
    var joint_m = 0.0;
    var grout_n = vec3<f32>(0.0);
    var tile_tilt_n = vec3<f32>(0.0);
    if (t.joints.z > 0.0) {
        // Signed distance to nearest tile/panel joint centreline (m), filtered over pixel footprint.
        let signed_d = (fract(p / t.joints.xy + 0.5) - 0.5) * t.joints.xy;
        let e = abs(signed_d);
        let hw = t.joints.z * 0.5;
        let fw = max(abs(gp) + abs(gq), vec2<f32>(1e-4));
        let k = vec2<f32>(1.0) - smoothstep(-fw, fw, e - vec2<f32>(hw));
        joint_m = max(k.x, k.y);
// sf:STATION&PROCEDURAL_AA+
        let j_inv = vec2<f32>(1.0) / max(t.joints.xy, vec2<f32>(1e-4));
        joint_m = aa_filtered_grid(p * j_inv, vec2<f32>(t.joints.z) * j_inv, fw * j_inv);
// sf:STATION+
        let g_var = 0.88 + 0.20 * st_noise(p * 3.2 + vec2<f32>(1.9, 5.4));
        c = mix(c, t.joint_colour * g_var, joint_m);
        // Physical bevel / grout valley normal perturbation (tilts toward joint centreline along edges).
        let bevel_w = max(hw * 1.25, 0.005);
        let keep_j = vec2<f32>(1.0) - smoothstep(vec2<f32>(hw * 0.8), vec2<f32>(hw * 4.5 + bevel_w), fw);
        let sx = smoothstep(hw * 0.20, hw * 0.95, e.x) * (1.0 - smoothstep(hw * 0.95, hw + bevel_w, e.x)) * keep_j.x;
        let sy = smoothstep(hw * 0.20, hw * 0.95, e.y) * (1.0 - smoothstep(hw * 0.95, hw + bevel_w, e.y)) * keep_j.y;
        grout_n = -(ta * (sign(signed_d.x) * sx) + tb * (sign(signed_d.y) * sy)) * (0.45 * grout_depth);
        // Subtle per-tile installation micro-tilt so specular reflections break naturally across stone seams.
        let tid = floor(p / t.joints.xy + 0.5);
        let tu = (st_hash(tid + vec2<f32>(11.3, 4.7)) - 0.5) * 0.015;
        let tv = (st_hash(tid + vec2<f32>(29.1, 13.9)) - 0.5) * 0.015;
        tile_tilt_n = (ta * tu + tb * tv) * ((1.0 - joint_m) * min(keep_j.x, keep_j.y) * min(grout_depth, 1.0));
        // Matte grout roughness & recessed crevice AO inside the joint line.
        (*s).rough = mix((*s).rough, grout_rough, joint_m);
        (*s).ao = (*s).ao * (1.0 - (0.36 * clamp(grout_depth, 0.0, 1.5)) * joint_m);
    }
    (*s).albedo = c;
    if (ST_WEAR && (*s).metal < 0.5 && (*s).alpha > 0.95) {
        st_wear(s, p, abs(gp) + abs(gq), n);
    }
    var n_pert = grout_n + tile_tilt_n;
    if (t.normal > 0.0) {
        n_pert = n_pert + (ta * tap.n.x + tb * tap.n.y) * (t.normal * (1.0 - 0.78 * joint_m));
    }
    if (dot(n_pert, n_pert) > 1e-8) {
        (*s).n = normalize(n + n_pert);
    }
    // Combine 4K scanned AO with subtle height-cavity occlusion (for ambientCG sets without separate AO maps).
    let h_ao = clamp(0.84 + 0.32 * tap.h, 0.76, 1.04);
    let scan_ao = min(tap.ao, h_ao);
    (*s).ao = (*s).ao * mix(1.0, scan_ao, ao_str);
    return t.rough_scuff;
}

// Resolution-aware (fwidth-filtered) multi-scale crystalline Carnelian granite enhancement
// (`--station-patina`): soft ~0.85 m quarry clouding + coarse rose-feldspar flecks + pale
// quartz crystal glints + fine dark biotite dots. Returns `vec4(albedo_mul.rgb, rough_delta)`.
fn st_carnelian_grain(p: vec2<f32>, fw: f32) -> vec4<f32> {
    let keep_cloud = 1.0 - smoothstep(0.18, 0.65, fw);
    let keep_med = 1.0 - smoothstep(0.005, 0.022, fw);
    let keep_fine = 1.0 - smoothstep(0.0016, 0.0075, fw);
    let cloud = (st_noise(p * 1.2 + vec2<f32>(2.7, 6.1)) - 0.5) * keep_cloud;
    let f_n = st_noise(p * 28.0 + vec2<f32>(11.3, 4.9));
    let feldspar = smoothstep(0.60, 0.86, f_n) * keep_med;
    let bio_m = (1.0 - smoothstep(0.14, 0.38, f_n)) * keep_med;
    let q_n = st_noise(p * 82.0 + vec2<f32>(23.7, 15.1));
    let b_n = st_noise(p * 96.0 + vec2<f32>(5.4, 31.8));
    let quartz = smoothstep(0.68, 0.90, q_n) * keep_fine;
    let biotite = (1.0 - smoothstep(0.12, 0.34, b_n)) * keep_fine;
    let alb_mul = vec3<f32>(1.0)
        + vec3<f32>(0.055, 0.048, 0.044) * cloud
        + vec3<f32>(0.075, 0.040, 0.030) * feldspar
        + vec3<f32>(0.080, 0.078, 0.075) * quartz
        - vec3<f32>(0.060, 0.062, 0.064) * bio_m
        - vec3<f32>(0.065, 0.066, 0.068) * biotite;
    let rough_d = -0.032 * quartz - 0.015 * feldspar + 0.022 * biotite + 0.016 * bio_m;
    return vec4<f32>(alb_mul, rough_d);
}
// sf:end

// Bore steel shares the deck object kind. Only the street material
// and plain paint cross the opening. The casing has a tagged finish.
fn sx_road_at_portal(kind: u32, flags: u32) -> bool {
    return (kind & 255u) == 11u && (kind & SX_LUMINAIRE_BIT) == 0u
        && ((flags & F_STREET) != 0u || flags == F_VERTEX_COLOUR);
}

// sf:SMOOTH_UV+
fn geom_scan_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, dl: i32, ml: i32, mean_r: f32, mean_ao: f32) -> GeomScanTap {
    if (CC0_DETAIL_BASE >= 0) {
        let dn = textureSampleGrad(cc0_dnormal, cc0_samp, uv, dl, gx, gy).xy * 2.0 - 1.0;
        let r = textureSampleGrad(cc0_drhm, cc0_samp, uv, dl, gx, gy);
        return GeomScanTap(dn, r.x - 0.5, r.y, r.z);
    }
    let dn = cc0_sample_normal(uv, ml, gx, gy).xy * 2.0 - 1.0;
    let r = cc0_sample_rhm(uv, ml, gx, gy);
    let dr = clamp(r.x - mean_r, -0.45, 0.45);
    let ao = clamp(r.y / max(mean_ao, 0.25), 0.55, 1.05);
    return GeomScanTap(dn, dr, ao, r.z);
}

// Height-weighted 3-axis triplanar sampler over real scanned CC0 micro-detail:
// prefers 1K high-pass `cc0_dnormal`/`cc0_drhm` (`CC0_DETAIL_BASE + 0..7`) when `--detail-layer`
// is on, else falls back seamlessly to always-resident 4K/2K `cc0_normal`/`cc0_rhm`.
// Uses explicit `textureSampleGrad` derivatives & footprint/distance fade for zero aliasing.
fn geom_scanned_triplanar_detail(
    p: vec3<f32>,
    dpx: vec3<f32>,
    dpy: vec3<f32>,
    ng: vec3<f32>,
    fw: f32,
    dist: f32,
    metal: f32,
    rough: f32,
    is_prop: bool,
    surface_tag: u32,
) -> GeomScanDetail {
    let fade = (1.0 - smoothstep(0.014, 0.075, fw)) * (1.0 - smoothstep(32.0, 82.0, dist));
    if (fade <= 0.005 || !cc0_on(CC0_RUN_ON)) {
        return GeomScanDetail(vec3<f32>(0.0), 0.0, 1.0, 0.0);
    }
    let is_metal_or_coat = metal >= 0.12 || rough < 0.72;
    var slot = select(0, 6, is_metal_or_coat);
    var ml = select(CC0_L_WHITE_STUCCO, CC0_L_BLUE_METAL_PLATE, is_metal_or_coat);
    if (surface_tag == GP_TAG_PAINTED_METAL || surface_tag == GP_TAG_BARE_METAL || surface_tag == GP_TAG_CAST_IRON
        || surface_tag == GP_TAG_BRONZE_COPPER || surface_tag == GP_TAG_RUSTED_METAL) {
        slot = 6;
        ml = CC0_L_BLUE_METAL_PLATE;
    } else if (surface_tag == GP_TAG_WOOD) {
        slot = 5;
        ml = CC0_L_PLANKS010;
    } else if (surface_tag == GP_TAG_BRICK) {
        slot = 4;
        ml = CC0_L_RED_BRICKS_04;
    } else if (surface_tag == GP_TAG_STONE_CONCRETE) {
        slot = 0;
        ml = CC0_L_CONCRETE_WALL_008;
    } else if (surface_tag == GP_TAG_STUCCO_PLASTER || surface_tag == GP_TAG_FABRIC) {
        slot = 2;
        ml = CC0_L_WHITE_STUCCO;
    } else if (surface_tag == GP_TAG_SOIL_MULCH) {
        slot = 7;
        ml = CC0_L_PARK_DIRT;
    } else if (surface_tag == GP_TAG_RUBBER_PLASTIC) {
        slot = 0;
        ml = CC0_L_CONCRETE_WALL_008;
    }
    let dl = CC0_DETAIL_BASE + slot;
    var sc = select(2.0, 3.2, is_prop);
    var mean_r = 0.5;
    var mean_ao = 1.0;
    if (CC0_DETAIL_BASE < 0) {
        let misc = cc0_lmisc(ml);
        mean_r = misc.x;
        mean_ao = misc.y;
        sc = clamp(max(cc0_linv(ml).x, 0.25) * select(1.4, 2.4, is_prop), 0.6, 3.6);
    }
    let an = abs(ng);
    var w0 = an * an * an * an;
    w0 = w0 / max(w0.x + w0.y + w0.z, 1e-5);
    var tx = GeomScanTap(vec2<f32>(0.0), 0.0, 1.0, 0.5);
    var ty = tx;
    var tz = tx;
    if (w0.x > 0.02) {
        tx = geom_scan_tap(vec2<f32>(p.z, -p.y) * sc, vec2<f32>(dpx.z, -dpx.y) * sc, vec2<f32>(dpy.z, -dpy.y) * sc, dl, ml, mean_r, mean_ao);
    }
    if (w0.y > 0.02) {
        ty = geom_scan_tap(vec2<f32>(p.x, p.z) * sc, vec2<f32>(dpx.x, dpx.z) * sc, vec2<f32>(dpy.x, dpy.z) * sc, dl, ml, mean_r, mean_ao);
    }
    if (w0.z > 0.02) {
        tz = geom_scan_tap(vec2<f32>(p.x, -p.y) * sc, vec2<f32>(dpx.x, -dpx.y) * sc, vec2<f32>(dpy.x, -dpy.y) * sc, dl, ml, mean_r, mean_ao);
    }
    let h_tri = vec3<f32>(tx.h, ty.h, tz.h);
    let a_tri = select(vec3<f32>(-8.0), w0 * 1.35 + (h_tri - vec3<f32>(0.5)) * 0.45, w0 > vec3<f32>(0.02));
    let top_tri = max(a_tri.x, max(a_tri.y, a_tri.z)) - 0.22;
    let wh = max(a_tri - vec3<f32>(top_tri), vec3<f32>(0.0));
    let w = wh / max(wh.x + wh.y + wh.z, 1e-5);
    let dn = vec3<f32>(0.0, tx.dn.y, tx.dn.x) * w.x
           + vec3<f32>(ty.dn.x, 0.0, -ty.dn.y) * w.y
           + vec3<f32>(tz.dn.x, tz.dn.y, 0.0) * w.z;
    let drough = tx.dr * w.x + ty.dr * w.y + tz.dr * w.z;
    let ao = tx.ao * w.x + ty.ao * w.y + tz.ao * w.z;
    return GeomScanDetail(dn, drough, ao, fade);
}
// sf:end

// PCG UV0 is measured in building-local metres. Derive the normal-map
// basis from the same chart as the colour and ORM, even on a fitted footing.
// Both the atlas and CC0 flip V at sample time, after this +Y frame is built.
struct KitChart {
    supplied: bool,
    uv: vec2f,
    dx: vec2f,
    dy: vec2f,
    basis: FaFrame,
};

fn kit_chart(uv: vec2f, dx: vec2f, dy: vec2f, px: vec3f, py: vec3f, n: vec3f) -> KitChart {
    var basis = fa_frame(n);
    let det = dx.x * dy.y - dy.x * dx.y;
    let du = (px * dy.y - py * dx.y) * sign(det);
    let dv = (py * dx.x - px * dy.x) * sign(det);
    let tangent = du - basis.n * dot(basis.n, du);
    if (dot(tangent, tangent) > 1e-24) {
        basis.t = normalize(tangent);
        let bitangent = cross(basis.n, basis.t);
        basis.b = select(bitangent, -bitangent, dot(bitangent, dv) < 0.);
    }
    // PCG's X-facing wall charts use +Y for U. Keep masonry courses
    // horizontal with one quarter turn of the chart and normal-map axes.
    if (abs(basis.t.y) > max(abs(basis.t.x), abs(basis.t.z))) {
        return KitChart(true, vec2f(-uv.y, uv.x), vec2f(-dx.y, dx.x), vec2f(-dy.y, dy.x),
                        FaFrame(-basis.b, basis.t, basis.n));
    }
    return KitChart(true, uv, dx, dy, basis);
}

// A placed model (the house, its furniture, any part lower than a storey): the rules that dress a
// city building's walls (base course, belt courses, coping, age, decals, splash, patina) are not for it.
var<private> bd_placed: bool = false;
// (`--rooms-by-traced-light`; look.rs sets it) the house's own baked window light gives way to the rays.
const HS_ROOM_TRACED: bool = false;
// (`--shop-signs-lit`; look.rs sets it) signs shine in cd/m2: a box face some 300, a neon tube some 1000.
const SS_SIGNS_LIT: bool = false;
const SS_CD_PER_GAIN: f32 = 1200.0;
// What a sign shows (cd/m2; INFERRED). A neon or LED tube's brightest channel is held near 1.5 times
// the 300 where the night exposure turns a colour white; only tubes shine, with 5 % about each on a
// dark board. A box face stays under 200 so its field keeps its colour and the letters read.
const SS_TUBE: f32 = 450.0;
const SS_HALO: f32 = 0.05;
const SS_FACE: f32 = 200.0;
const SS_LETTERS: f32 = 220.0;
const SS_FIELD: f32 = 60.0;

// sf:INDOOR_FINISH&INTERIOR_VOLUMES-
fn ivf_room() -> bool { return false; }
// sf:end
// sf:INDOOR_FINISH&INTERIOR_VOLUMES+
fn ivf_room() -> bool { return ivf_indoors; }
// Whether this fragment's surface faces a room and not the weather (`shade` asks once).
var<private> ivf_indoors: bool = false;

// A point 5 cm off the face, along its normal, lies in a volume sealed from the sky. (An outer
// wall's street face looks away from the volume behind it.) `iv_eval`'s weight falls off toward
// the windows and open doors, for the light: rain does not come in there, so this asks for the
// box alone. The box ends just behind the wall's face, and a door leaf, a sash or a casing stands
// deeper in the wall: an upright face that looks into the room from up to IVF_REVEAL_M behind the
// box is the room's too.
const IVF_REVEAL_M: f32 = 0.35;
fn ivf_look(world: vec3<f32>, n: vec3<f32>) -> bool {
    let p = world + n * 0.05;
    let deep = select(p.xz, world.xz + n.xz * IVF_REVEAL_M, abs(n.y) < 0.5);
    let count = iv_count();
    if (count == 0u || !iv_possible(p, look.lx[53], look.lx[54], look.lx[55], look.lx[56], look.lx[57], look.lx[58])) {
        return false;
    }
    let nu = iv_nu(p.y);
    for (var i = 0u; i < count; i = i + 1u) {
        let yb = lx_interiors[i + nu].y_bounds_flags;
        if (p.y < yb.x - 0.05 || p.y > yb.y + 0.05 || (u32(max(yb.z, 0.0) + 0.5) & IV_SEAL_SKY) == 0u) {
            continue;
        }
        let oe = lx_interiors[i + nu].origin_extent;
        let ib = lx_interiors[i + nu].inv_basis;
        let l = vec2<f32>(dot(p.xz - oe.xy, ib.xy), dot(p.xz - oe.xy, ib.zw));
        let r = vec2<f32>(dot(deep - oe.xy, ib.xy), dot(deep - oe.xy, ib.zw));
        if ((all(l > vec2<f32>(0.0)) && all(l < oe.zw)) || (all(r > vec2<f32>(0.0)) && all(r < oe.zw))) {
            return true;
        }
    }
    return false;
}
// sf:end

fn shade(in: VOut) -> vec4<f32> {
    var m = materials[in.material];
    if (LAMP_GLOW && (m.flags & F_TRUE_NITS) != 0u) {
        // sky.rs `lamp_face_gain`: its lamp's light is in the lamps' units at night
        let night = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
        m.emissive = vec4<f32>(m.emissive.rgb * pow(max(skyu.bloom_w2.z / GL_DAY_UNITS, 1.0), night), m.emissive.w);
    }
// sf:GARAGE_LIGHTS+
    if (!LAMP_GLOW && (m.flags & F_TRUE_NITS) != 0u) {
        m.emissive = vec4<f32>(m.emissive.rgb * (gl_units() / GL_DAY_UNITS), m.emissive.w);
    }
// sf:end
    // (`lights_out`, true_sources.rs) a material's own emission is a lamp's, a sign's or a
    // screen's (the rest is zeroed where the material is made, under `--true-sources`)
    m.emissive = vec4<f32>(m.emissive.rgb * (1.0 - look.sources.x), m.emissive.w);
    let ft_du = vec2<f32>(dpdx(in.ft.x), dpdy(in.ft.x));
    let ft_dv = vec2<f32>(dpdx(in.ft.y), dpdy(in.ft.y)); // a structure's formwork v (structures.wgsl)
    // Derivatives first, in uniform control flow.
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let scan_dx = dpdx(in.ft);
    let scan_dy = dpdy(in.ft);
// sf:PBR_SPECULAR_AA+
    pbr_normal_variance = pbr_variance(dpdx(in.normal), dpdy(in.normal));
// sf:PBR_MAPS+
    pbr_second_uv(in.material_uv1, dpdx(in.material_uv1), dpdy(in.material_uv1));
// sf:PBR_MATERIALS+
    if (m.emissive.w < 0.) {
        pbr_record = u32(-m.emissive.w);
        pbr_grain = dpx * scan_dy.y - dpy * scan_dx.y;
// sf:PBR_MAPS+
        pbr_coordinates(in.ft, scan_dx, scan_dy, dpx, dpy);
// sf:PBR_MAPS&MATERIAL_PARALLAX+
        pom_gltf(pbr_record, frame.cam_pos.xyz - in.world, look.key_dir.xyz);
// sf:PBR_MATERIALS+
        m.emissive.w = f32(-1 - materials[pbr_record - 1u].layer) / 65535.;
    }
// sf:end
// sf:INTERIOR_PBR+
    // (`--interior-pbr`) the normal's azimuthal curvature: a bottle's or a jar's round side, not a flat pane.
    let n_xz_dir = in.normal.xz / max(length(in.normal.xz), 1e-4);
    let dn_azim = length(dpdx(n_xz_dir)) + length(dpdy(n_xz_dir));
// sf:end
    let face = normalize(cross(dpx, dpy));
// sf:TAA_POLISH+
    let aa_n0 = normalize(select(face, in.normal, dot(in.normal, in.normal) > 0.25));
    let aa_dnx = dpdx(aa_n0);
    let aa_dny = dpdy(aa_n0);
    let aa_sigma2 = min(0.5 * (dot(aa_dnx, aa_dnx) + dot(aa_dny, aa_dny)), 0.18);
    lk_spec_aa_var = select(0.0, aa_sigma2, (u32(look.fog_color.w + 0.5) & 1u) != 0u);
// sf:end
    cc0_daux = vec2<f32>(dpdx(in.aux.y), dpdy(in.aux.y)); // the footway's across coordinate (scoring joints)
    cc0_drx = dpdx(in.rel); // cc0
    cc0_dry = dpdy(in.rel); // cc0
    cc0_n_curv = length(dpdx(in.normal)) + length(dpdy(in.normal)); // cc0
    cc0_wall_hit = false; // cc0
    cc0_reset_post(); // cc0
    let v = normalize(frame.cam_pos.xyz - in.world);
    gg3_sand_slope = select(0.0, in.aux.y * GG3_SAND_SLOPE_FULL, in.aux.y > 0.004);
    var n = face;
    var n_in = in.normal;
    // (`--facade-weather`) a marked kit wall piece's normal y byte is its depth under the sill (kit.rs `weather_marks`; the face is upright).
    let fw_mark = SF_FACADE_WEATHER && (objects[in.object].kind & 255u) == 5u && (m.flags & F_GLASS) == 0u && (u32(frame.copy_step.y) & 256u) == 0u && fw_marked(in.aux.y);
    if (fw_mark) {
        n_in.y = 0.0;
    }
    // (`--window-depth`) an upright kit pane's normal y byte is how deep it stands in its reveal, across
    // and up (kit.rs `glass_depths`: 4 bits each, WD_DEPTH_STEP_M a step).
    var wd_depth = vec2<f32>(0.0);
    if (SF_WINDOW_DEPTH && (objects[in.object].kind & 255u) == 5u && (m.flags & F_GLASS) != 0u && dot(in.normal.xz, in.normal.xz) > 0.25) {
        let wb = u32(i32(round(in.normal.y * 127.0))) & 255u;
        wd_depth = vec2<f32>(f32(wb & 15u), f32(wb >> 4u)) * WD_DEPTH_STEP_M;
        n_in.y = 0.0;
    }
    if (dot(n_in, n_in) > 0.25) {
        n = factor_normal(n_in);
    }
    // Solid sand and shells keep their outward normal across a grazing crest.
    // A ribbon of eelgrass, like the other thin geometry, shades both sides.
    // (the sea bed's habitats, compiled in only with seabed objects in the world: SF_SEABED)
    let seabed = SF_SEABED && (objects[in.object].kind & 255u) == 13u;
    let tissue_tag = in.aux.y * 127.0;
    let rockweed = seabed && tissue_tag >= 31.5 && tissue_tag <= 63.5;
    let bed_surface = seabed && in.aux.x < 0.01 && !rockweed;
    let mineral = bed_surface && in.aux.y < -0.25;
    if (house_bit(objects[in.object].kind, FITTED_ROOM_BIT) && m.thin_absorption == -1.) {
        // (the playable house) the fitted window linen, lit through both faces
        return vec4<f32>(window_linen(in.ft,in.world,m,dot(n,v)>=0.,scan_dx,scan_dy),1.);
    }
    if (GG3_FACET_FIX && !bed_surface) {
        n = gg3_facing_normal(n, v, cross(cc0_drx, cc0_dry), in.rel);
    } else if (!bed_surface && dot(n, v) < 0.0) {
        // Two-sided: shade the side the camera sees.
        n = -n;
    }
    // (stage S1, `--facade-clutter`) a lettered sign face: its normal's y byte
    // carries its code (a vertical face's own y is 0); none without the clutter.
    let sgn_on = SF_FACADE_CLUTTER && (objects[in.object].kind & 255u) == 5u && (m.flags & F_GLASS) == 0u && in.aux.y < -0.004 && (fa_run() & 256u) == 0u;
    if (sgn_on) {
        n = normalize(vec3<f32>(in.normal.x, 0.0, in.normal.z) + vec3<f32>(1e-6, 0.0, 0.0));
        if (dot(n, v) < 0.0) {
            n = -n;
        }
    }

    if SF_HOUSE && look.porch_light[0].w > 0. && frame.copy_step.z < .5 {
        porch_field = porch_irradiance(in.world, n);
    }
    // (look.rs `CITY_CLASS`) with the city's opaque classes split, the street
    // surface and street/deck paint have a pipeline of their own and the others compile them out.
    let street_class = select(CITY_CLASS == CITY_STREET, (m.flags & F_STREET) != 0u, CITY_CLASS == CITY_ALL);
    var s: Surface;
    var n_light = n;
    var use_bore = false;
// sf:HYBRID_ROOMS+
    var hybrid_tier_a_glass = false;
// sf:end
    if (street_class) {
        // material:street begin
        if (SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0 && n.y > 0.7) {
            sky_headlamp_pavement_n = n;
        }
        let sk = objects[in.object].kind & 255u;
        if (CITY_CLASS == CITY_STREET && (m.flags & F_STREET) == 0u) {
            s = street_paint_surface(in, m, n, dpx, dpy, sk);
            if (sx_in_bore(in.object)) {
                use_bore = true; // a tunnel bore's paint and luminaire (structures.wgsl)
            } else if (sk == 7u) {
                rm_emit = s.albedo * lk_far_street_light(in.world, frame.cam_pos.xyz);
            }
        } else {
            s = street_surface(in, n, dpx, dpy);
            if (sx_in_bore(in.object)) {
                use_bore = true; // a tunnel bore's roadway (structures.wgsl)
            } else {
                // The XZ road map cannot distinguish two stacked receivers.
// sf:SOURCE_LIGHTING+
                if (sk == 2u || sk == 6u || sk == 7u) {
// sf:end
                rm_emit = s.albedo * lk_far_street_light(in.world, frame.cam_pos.xyz);
// sf:SOURCE_LIGHTING+
                }
// sf:end
            }
        }
        // material:street end
    } else if (CITY_CLASS == CITY_STREET) {
        return vec4<f32>(0.0); // (never reached: the street class draws only street & street-paint objects)
    } else if (SF_STRUCTURES && (objects[in.object].kind & 255u) == 12u) {
        // a grade-separated road's concrete (structures.wgsl; none without `--structures`: SF_STRUCTURES).
        s = sx_concrete(in, m, n, dpx, dpy, ft_du, ft_dv);
        if (sl_level() != 0u) {
            sl_structure(&s, in.world, n, dpx, dpy); // street life (`--street-life`): graffiti round the columns' bases
        }
        use_bore = sx_in_bore(in.object); // a tunnel bore's lining and walkways
// sf:GLOBAL_PATINA+
        if (SF_GLOBAL_PATINA && !use_bore) {
            cc0_global_patina(&s, m, in.material, in.world, n, dpx, dpy, in.object, false, false);
        }
// sf:end
    } else {
    s = factor_surface(m, n);
    // a kit vertex carries raw bytes (see vs): the paint decodes here.
    let kit_object = (CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_GENERAL || CITY_CLASS == CITY_GLASS) && (objects[in.object].kind & 255u) == 5u;
    // (the house builder's finishes: a model vertex's normal w over 0.49 comes from it alone, SF_HOUSE)
    let house_finish = SF_HOUSE && (objects[in.object].kind & 255u) == 4u && in.aux.y > 0.49;
    let interior_transfer = house_finish && in.aux.y > 64.5 / 127.0;
    var vcol = select(in.color, vec3<f32>(1.0), house_finish);
// sf:STATION+
    if ((CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_SPECIAL) && (st_baked(in) || st_is_sign(in))) {
        vcol = vec3<f32>(1.0); // (`--subway-art`) the colour is the station's light or packed UV0, not a tint
    }
// sf:end
    if (LM_GG_NET && (m.flags & F_BLEND) != 0u && m.thin_absorption == -5.) {
        let tangent = normalize(in.color.rg * 2. - 1.);
        let across = vec2<f32>(-tangent.y, tangent.x);
        // The installed horizontal fabric uses 4 mm wire in 120 mm diamonds.
        let axis = (tangent+across)*0.70710678;
        let pitch = m.params.w;
        let fraction = m.params.z/pitch;
        let p = in.world.xz - LM_GG_ORIGIN;
        let incidence = max(abs(dot(face,v)),0.01);
        // A round wire projects a wider footprint across its direction when
        // viewed obliquely. Looking along a wire keeps its diameter unchanged.
        let oblique = dot(v.xz,axis) / incidence;
        let wire = min(1., fraction*sqrt(1.+oblique*oblique));
        let span = abs(dot(dpx.xz,axis))+abs(dot(dpy.xz,axis));
        let a = lm_wire_coverage(dot(p,axis)/pitch, span/pitch, wire);
        let other = (tangent-across)*0.70710678;
        let w = abs(dot(dpx.xz,other))+abs(dot(dpy.xz,other));
        let ob = dot(v.xz,other) / incidence;
        let second = min(1., fraction*sqrt(1.+ob*ob));
        let b = lm_wire_coverage(dot(p,other)/pitch, w/pitch, second);
        s.alpha = a+(1.-a)*b;
        s.metal = 0.82;
        vcol = vec3<f32>(0.54,0.56,0.58);
    }
    if (kit_object) {
        vcol = pow(in.color, vec3<f32>(2.2));
    }
    // (stage S1) a lettered face's paint is its field's (its colour bytes are its text box and cell).
    var sgn = SgnCode();
    if (sgn_on) {
        sgn = sgn_decode(in.normal.y, in.aux.y, in.color.b);
        vcol = pow(SGN_FIELDS[min(sgn.field, SGN_FIELD_COUNT - 1u)] / 255.0, vec3<f32>(2.2));
    }
    rm_emit = vec3<f32>(0.0);
    if ((m.flags & F_VERTEX_COLOUR) != 0u) {
        s.albedo = vcol;
        let paint_kind = objects[in.object].kind & 255u;
        if (bed_surface && in.aux.y >= -0.25) {
            // Mineral grains and small dark inclusions on the bed. Filter both
            // scales by their pixel footprint so the bottom stays still in motion.
            let footprint = max(length(dpx.xz), length(dpy.xz));
            let local = in.world.xz - objects[in.object].min.xz;
            let fleck = st_noise(local * 135.0);
            let fine = st_noise(local * 640.0);
            let fleck_weight = 1.0 - smoothstep(0.002, 0.009, footprint);
            let fine_weight = 1.0 - smoothstep(0.0006, 0.0025, footprint);
            s.albedo *= (1.0 + (fine - 0.5) * 0.78 * fine_weight)
                * (1.0 + (fleck - 0.5) * 0.9 * fleck_weight);
            s.rough = 0.91;
        }
        if (CITY_CLASS == CITY_ALL && (paint_kind == 7u || paint_kind == 11u) && lm_kind(m.flags) == 0u) {
            s = street_paint_surface(in, m, n, dpx, dpy, paint_kind);
        }
    }
    // the terrain's ground scans around its tone (not the beach sand: below), before the wet margin.
    let cc0_terrain = CITY_CLASS != CITY_STREET && CITY_CLASS != CITY_SPECIAL && CITY_CLASS != CITY_GLASS && (m.flags & F_VERTEX_COLOUR) != 0u && (objects[in.object].kind & 255u) == 1u;
    let cc0_sand = cc0_terrain && (m.flags & LM_F_WET_GROUND) != 0u && in.aux.x < 253.5;
    // the terrain surface pass's ground (its vertices' alpha GG3_MATERIAL_ALPHA): cc0.wgsl gg3_terrain
    let gg3_ground = GG3_MATERIALS && cc0_terrain && abs(in.aux.x - GG3_MATERIAL_ALPHA) < 0.5;
    let surveyed_landing = LM_GG_APPROACH && cc0_terrain && in.aux.y < -0.985 && in.aux.x > 254.5;
    let park_ground = SF_PARK_MATERIALS && cc0_terrain && in.aux.x > 254.5 && in.aux.y > 0.001;
    let surveyed_park_ground = SF_PARK_MATERIALS && cc0_terrain && !surveyed_landing && in.aux.x > 254.5 && in.aux.y < -0.003;
    // (`--yard-detail`) a rear yard's measured ground first (yards.wgsl; false off the yards or without the switch).
    let cc0_plain = cc0_terrain && !cc0_sand && !gg3_ground && !surveyed_landing && !park_ground && !surveyed_park_ground && !yd_ground(&s, in.world, n, dpx, dpy);
    // the ground scans' footprint (cc0.wgsl `cc0_ground`)
    var g_dpx = dpx;
    var g_dpy = dpy;
// sf:STREET_BANK_PBR+
    // (`--no-street-bank-pbr` off) a street tile's street ground (its near pack's overlay: kind 1 at
    // LOD_STREET_NEAR, street.rs) keeps its ground scans as far as the banks beside it at every tier,
    // read at the output's resolution under TAAU (`street_grad_scale`), as the street's own textures.
    cc0_street_ground = cc0_plain && objects[in.object].lod_role == ST_LOD_STREET_NEAR;
    if (cc0_street_ground) {
        g_dpx = dpx * street_grad_scale();
        g_dpy = dpy * street_grad_scale();
    }
// sf:end
    if (surveyed_landing) {
        s.albedo = in.color;
        s.rough = 0.9;
    } else if (surveyed_park_ground) {
        park_observed_soil(&s, in.world, n, dpx, dpy, clamp((-127.0*in.aux.y - 1.0)/126.0,0.0,1.0));
// sf:TURF&TURF_SWARD+
        let pg_lw = nt_turf_weight(s.albedo).x;
        if (pg_lw > 0.25) {
            var pg_s = s;
            ts_surface(&pg_s, in.world, n, dpx, dpy, TsPatch(TS_PRESET_IRRIGATED_PARK, 0.0, 1.0e4));
            let pg_k = smoothstep(0.25, 0.65, pg_lw);
            s.albedo = mix(s.albedo, pg_s.albedo, pg_k);
            s.rough = mix(s.rough, pg_s.rough, pg_k);
        }
// sf:end
    } else if (park_ground) {
        park_soil(&s, in.world, n, dpx, dpy, in.aux.y);
// sf:TURF&TURF_SWARD+
        let pg_lw = nt_turf_weight(s.albedo).x;
        if (pg_lw > 0.25) {
            var pg_s = s;
            ts_surface(&pg_s, in.world, n, dpx, dpy, TsPatch(TS_PRESET_IRRIGATED_PARK, 0.0, 1.0e4));
            let pg_k = smoothstep(0.25, 0.65, pg_lw);
            s.albedo = mix(s.albedo, pg_s.albedo, pg_k);
            s.rough = mix(s.rough, pg_s.rough, pg_k);
        }
// sf:end
    } else if (gg3_ground) {
        gg3_terrain(&s, in.world, n, dpx, dpy, in.aux.y);
    }
    // (`--no-aerial-ground`) the open ground's colour from the aerial survey, before the
    // tone decides the scans, the turf and the cover: plain terrain vertices only (not the
    // sand, the surveyed materials or the bare-ground marks, which carry their own).
    var hm_w = 0.0;
    if (HM_ON && cc0_plain && in.aux.x > 254.5 && in.world.y > LM_SEA_LEVEL_Y + 0.5) {
        let hm = hm_ground(in.world, in.normal, dpx, dpy);
        hm_w = hm.a;
// sf:TURF&LAWN_KEEP+
        hm_w = hm_w * nt_lawn_keep(s.albedo, hm.rgb); // (`--lawn-keep`) a mapped lawn keeps its tone where the image is not green turf
// sf:end
        s.albedo = mix(s.albedo, hm.rgb, hm_w);
    }
    hm_ground_w = hm_w; // (cc0.wgsl `hm_cured`: the scans and the turf read the survey's cured grass as grass)
// sf:BARE+
    var nb_w = vec3<f32>(0.0);
    if (cc0_plain) {
        nb_w = nt_bare_weight(s.albedo, in.aux.x); // (`--bare-ground`) a vertex marked bare ground or rock (ground2.rs `bare_ground`)
    }
// sf:end
// sf:TURF+
    var nt_w = vec2<f32>(0.0);
    if (cc0_plain) {
        nt_w = nt_turf_weight(s.albedo); // (`--turf`) the grass in the tone, before the scans
    }
// sf:end
// sf:COVER+
    var nc_w = vec2<f32>(0.0);
    if (cc0_plain) {
        nc_w = nt_cover_weight(s.albedo); // (`--ground-cover`) the hills' cover in the tone, before the scans
    }
// sf:end
// sf:TURF&BARE+
    nt_w = nt_w * (1.0 - nb_w.x); // (`--bare-ground`) its tones are not grass
// sf:end
// sf:COVER&BARE+
    nc_w.x = nc_w.x * (1.0 - nb_w.x);
// sf:end
// sf:COVER+
    nc_w.x = nc_w.x * (1.0 - hm_w); // (`--no-aerial-ground`) the survey's colour already carries the hills' real mosaic
// sf:end
// sf:BARE-
    if (cc0_plain) {
        cc0_ground(&s, in.world, n, g_dpx, g_dpy);
    }
// sf:end
// sf:BARE+
    if (cc0_plain && nb_w.x < 0.999) {
        cc0_ground(&s, in.world, n, g_dpx, g_dpy); // (`--bare-ground`) not under the bare ground and the rock: they draw their own
    }
// sf:end
// sf:TURF&!CLUMP_SWARD+
    if (cc0_plain) {
        nt_turf(&s, nt_w, in.world, n, dpx, dpy); // (`--turf`) the grass as a canopy (landmarks_surface.wgsl)
    }
// sf:end
// sf:TURF&CLUMP_SWARD+
    if (cc0_plain) {
        // Keep unirrigated wild hill grass on its existing RPV canopy; mapped lawns
        // (`nt_w.x`) are shaded below by `cs_apply_ground` using the unified clump field.
        nt_turf(&s, vec2<f32>(0.0, nt_w.y * (1.0 - nt_w.x)), in.world, n, dpx, dpy);
    }
// sf:end
// sf:COVER+
    if (cc0_plain) {
        nt_cover(&s, nc_w, in.world, n, dpx, dpy); // (`--ground-cover`) grass, brush, groves and chert (landmarks_surface.wgsl)
    }
// sf:end
// sf:BARE+
    if (cc0_plain && nb_w.x > 0.0) {
        nt_bare(&s, nb_w, in.world, n, dpx, dpy); // (`--bare-ground`) gravel, fines and weeds; a revetment's rock (landmarks_surface.wgsl)
    }
// sf:end
// sf:NATURAL_GROUND+
    if (cc0_plain || gg3_ground) {
        ng_ground(&s, in.world, n, dpx, dpy, vcol, in.aux, gg3_ground); // (`--natural-ground`) wild grass, scrub, wood and trails as a canopy (terrain_cover.wgsl)
    }
// sf:end
    if (LM_GG_SURFACES && cc0_terrain && textureNumLayers(street_albedo) == 3u && in.world.y > LM_SEA_LEVEL_Y) {
        let p = in.world.xz;
        let wide = marin_image(s.albedo, LM_MARIN_WIDE, 0., p, dpx.xz, dpy.xz);
        s.albedo = marin_image(wide, LM_MARIN_FINE, 0.5, p, dpx.xz, dpy.xz);
    }
    var lm_road_or_marking = false;
    var lm_is_marking = false;
    let lm_is_surf = lm_kind(m.flags) != 0u;
    if ((CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_LANDMARK) && lm_is_surf) { // (the landmark class's own pipeline, or the one pipeline)
        // material:landmark begin
        let gate_deck = LM_GG_APPROACH && lm_kind(m.flags) == 2u && lm_is_gg(in.world);
        if (gate_deck && n.y > 0.8 && distance(in.color, LM_GG_PAVEMENT) < 0.0001) {
            lm_road_or_marking = true;
            // The steel roadway has an epoxy-asphalt wearing course. Use the
            // city's asphalt scans, without projecting street furniture decals onto the deck.
            let scan = lm_gate_pavement(in.world.xz, dpx.xz, dpy.xz);
            let grain = clamp(scan.albedo / ST_ASPHALT_MEAN, vec3<f32>(ST_ASPHALT_ALBEDO_CLAMP.x), vec3<f32>(ST_ASPHALT_ALBEDO_CLAMP.y));
            s.albedo = CC0_ASPHALT_TINT * CC0_ASPHALT_ALBEDO * mix(vec3<f32>(1.), grain, ST_ASPHALT_CONTRAST);
            s.rough = clamp(ST_ASPHALT_ROUGHNESS * scan.rough / ST_ASPHALT_MEAN_ROUGH, 0., 1.);
            if (LM_GG_WHEELS && SP_TRACK_M > 0.) {
                // The MTC barrier installation photos show lighter wheel paths
                // in each travel lane. Their spacing follows the painted lanes.
                let across = in.aux.y * LM_GG_ROAD_HALF;
                let lane = (abs(across) - LM_GG_MEDIAN_EDGE) / LM_GG_LANE;
                let along = dot(in.world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
                let wander = (st_noise(vec2<f32>(along / 23., floor(lane) + sign(across))) - 0.5) * 0.5;
                let offset = (fract(lane) - 0.5) * LM_GG_LANE + wander;
                let track = abs(abs(offset) - SP_TRACK_M * 0.5);
                let width = 0.3 + 0.1 * st_noise(vec2<f32>(along / 4., 1.7));
                let resolved = 1. - smoothstep(0.5 * width, LM_GG_LANE, abs(dot(dpx.xz, vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x))) + abs(dot(dpy.xz, vec2<f32>(-LM_GG_AXIS.y, LM_GG_AXIS.x))));
                let polish = mix(2.7 * width / LM_GG_LANE, 1. - smoothstep(width * 0.35, width, track), resolved);
                s.albedo *= 1. + 0.14 * polish;
                s.rough = mix(s.rough, min(s.rough, SP_ASPHALT_ROUGH_POLISHED), 0.85 * polish);
            }
            s.n = normalize(n + vec3<f32>(scan.tn.x, 0., scan.tn.y) * ST_ASPHALT_NORMAL);
            s.metal = 0.;
            s.env = ENV_ASPHALT;
            if (LM_GG_SURFACES) {
                // An exposed, drained epoxy-asphalt course. Its thin film coats
                // the scanned aggregate. Viewing angle changes Fresnel in the
                // lighting pass, never the material roughness or water coverage.
                if (sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02) {
                    var soak = skyu.wet.x;
                    if (sky_on(skyu.flags.x, SKY_DAMP)) {
                        soak *= sky_damp_left(in.world.xz, -1.);
                    }
                    let cine = SKY_CINE_FULL && sky_on(skyu.flags.x, SKY_CINEMATIC);
                    let darken = select(0.58, SKY_CINE_WET_DARKEN.x, cine);
                    let film = select(0.24, SKY_CINE_WET_ROUGH.x, cine);
                    s.albedo *= mix(1., darken, soak);
                    let film_rough = min(s.rough, film * scan.rough / ST_ASPHALT_MEAN_ROUGH);
                    s.rough = mix(s.rough, film_rough, soak);
                    sky_w2_water = soak;
                }
            } else {
                sky_wet_street(&s, in.world, n, -1., true);
            }
        } else if (LM_BAY_PAVEMENT && abs(in.aux.y * 127. + 64.) < 0.1 && !lm_is_gg(in.world)) {
            lm_road_or_marking = true;
            // Caltrans identifies the wearing course on both western decks as
            // polyester concrete. Only the exposed road receives rainfall.
            bridge_polyester_concrete(&s, in.world.xz, dpx.xz, dpy.xz, n);
            let c = dot(in.world.xz - LM_BAY_ORIGIN, LM_BAY_AXIS);
            if (LM_DECK_WEAR) {
                // (`--deck-wear`) this deck too: its pours, cracks and repairs.
                let side = vec2<f32>(-LM_BAY_AXIS.y, LM_BAY_AXIS.x);
                let across = dot(in.world.xz - LM_BAY_ORIGIN, side);
                let fa = abs(dot(dpx.xz, side)) + abs(dot(dpy.xz, side));
                let fl = abs(dot(dpx.xz, LM_BAY_AXIS)) + abs(dot(dpy.xz, LM_BAY_AXIS));
                let lane = floor(across / 3.6);
                let worn = s.albedo * lm_dw_mottle(c, across, fa, fl);
                let mended = lm_dw_repairs(worn, c, across, (fract(across / 3.6) - 0.5) * 3.6, lane + 20.0, fa, fl);
                s.albedo = clamp(mix(s.albedo, mended, LM_DW_K), vec3<f32>(0.03), vec3<f32>(0.85));
            }
            if (in.world.y > lm_bay_deck_top(c) - 0.5 * LM_BAY_DECK[6]) {
                sky_wet_street(&s, in.world, n, -1., false);
            }
            s.ao *= lm_bridge_sky_vis(in.world, n);
            lm_key_vis = lm_deck_key(in.world);
            lm_rim_vis = lm_bridge_rim();
            rm_emit += lm_bridge_bounce(in.world, n, s.albedo, s.ao);
        } else if (LM_BRIDGE_MARKINGS && (lm_kind(m.flags) == 1u || lm_kind(m.flags) == 2u)
                && (!lm_is_gg(in.world) || distance(in.color, LM_GG_PAVEMENT) > 0.0001)
                && in.aux.y >= 31.5/127. && in.aux.y <= 52.5/127.) {
            lm_road_or_marking = true;
            lm_is_marking = true;
            // Authored white and yellow marking quads share the streets' scan
            // of worn marking paint. The offset keeps unmarked vertices at zero.
            let across = clamp((in.aux.y * 127. - 32.) / 20., 0., 1.);
            s.albedo = in.color;
            s.rough = ST_PAINT_ROUGHNESS;
            s.metal = 0.;
            s.env = ENV_PAINTED_METAL;
            cc0_paint_wear(&s, in.world, in.rel, across, dpx, dpy, 1.);
            let bay_c = dot(in.world.xz - LM_BAY_ORIGIN, LM_BAY_AXIS);
            if (lm_is_gg(in.world) || in.world.y > lm_bay_deck_top(bay_c) - 0.5 * LM_BAY_DECK[6]) {
                sp_paint_wet(&s);
            }
            s.ao *= lm_bridge_sky_vis(in.world, n);
            lm_key_vis = lm_deck_key(in.world);
            lm_rim_vis = lm_bridge_rim();
            rm_emit += lm_bridge_bounce(in.world, n, s.albedo, s.ao);
        } else {
            lm_surface(&s, m, in.world, n, dpx, dpy, in.color.r);
// sf:LIFT_CAR+
            lift_surface(&s, m, in.world, in.color, in.aux, n, dpx, dpy); // a lift car's finishes, in its frame (lift_car.wgsl)
// sf:end
            if (gate_deck && distance(in.color, LM_GG_MEDIAN) < 0.0001) {
                // Pinned units remain physically continuous. Fade the recessed
                // joint before its repeating pitch is narrower than two pixels.
                let c = dot(in.world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
                let station = c / LM_GG_MEDIAN_PITCH;
                let px = max(abs(dot(dpx.xz, LM_GG_AXIS)), abs(dot(dpy.xz, LM_GG_AXIS))) / LM_GG_MEDIAN_PITCH;
                let edge = abs(fract(station + 0.5) - 0.5);
                var joint = (1. - smoothstep(0.0, 0.012 + px, edge)) * (1. - smoothstep(0.12, 0.5, px));
// sf:PROCEDURAL_AA+
                joint = aa_filtered_line(station, 0.012, px);
// sf:end
                // The District's street-level photo shows the yellow side strip
                // below the formed steel lip. Its proportions are photo estimates.
                let height = (in.world.y - lm_gg_deck_top(c)) / LM_GG_MEDIAN_HEIGHT;
                let blur = max(0.015, max(abs(dpx.y), abs(dpy.y)) / LM_GG_MEDIAN_HEIGHT);
                var stripe = smoothstep(0.13-blur, 0.13+blur, height) * (1.-smoothstep(0.35-blur, 0.35+blur, height));
// sf:PROCEDURAL_AA+
                let fw_h = max((abs(dpx.y) + abs(dpy.y)) / LM_GG_MEDIAN_HEIGHT, 0.015);
                stripe = clamp(aa_smooth_step(0.13, height, fw_h) - aa_smooth_step(0.35, height, fw_h), 0.0, 1.0);
// sf:end
                let steel = vec3<f32>(dot(LM_GG_MEDIAN, vec3<f32>(0.2126,0.7152,0.0722)));
                s.albedo = mix(steel, LM_GG_STRIPE, stripe * (1.-abs(n.y))) * (1.-0.38*joint);
                s.rough = mix(0.62, ST_PAINT_ROUGHNESS, stripe);
                s.metal = 0.32 * (1.-stripe);
            }
        }
        if (LM_DECK_WEAR && n.y > 0.8 && lm_is_gg(in.world) && abs(in.world.y - lm_gg_deck_top(dot(in.world.xz - LM_GG_ORIGIN, LM_GG_AXIS))) < 1.5) {
            lm_road_or_marking = lm_deck_wear(&s, in.world, n, in.color, dpx, dpy) || lm_road_or_marking;
        }
        // (`--zip-barrier`) the movable median: steel-clad units a metre long,
        // a dark hinge gap between them, white paint scuffed by tyres, grimed at
        // the foot and rusting from the hinges.
        if (LM_ZIP_PITCH > 0.0 && lm_is_gg(in.world) && distance(in.color, LM_GG_MEDIAN) < 0.0001) {
            let pitch = max(LM_ZIP_PITCH, 0.5); // (0 with the switch off)
            let c = dot(in.world.xz - LM_GG_ORIGIN, LM_GG_AXIS);
            let px = abs(dot(dpx.xz, LM_GG_AXIS)) + abs(dot(dpy.xz, LM_GG_AXIS));
            let unit = floor(c / pitch);
            let at = (fract(c / pitch + 0.5) - 0.5) * pitch;
            let gap = mix(lm_dw_band(at, px, 0.022), 0.044 / pitch, smoothstep(0.3, 1.0, px));
            let height = in.world.y - lm_gg_deck_top(c);
            let tone = 0.86 + 0.24 * st_hash(vec2<f32>(unit, 3.0));
            var paint = vec3<f32>(0.42, 0.42, 0.40) * mix(tone, 1.0, smoothstep(0.5, 2.0, px));
            let scuff = smoothstep(0.52, 0.80, st_noise(vec2<f32>(c / 0.55, height / 0.05))) * (1.0 - smoothstep(0.30, 0.55, height));
            let foot = 1.0 - smoothstep(0.02, 0.28, height);
            let rust = lm_dw_band(abs(at) - 0.07, px, 0.02) * smoothstep(0.55, 0.85, st_noise(vec2<f32>(unit * 7.0, height / 0.3))) * (1.0 - smoothstep(0.03, 0.2, px));
            paint = paint * (1.0 - 0.55 * scuff) * (1.0 - 0.45 * foot);
            paint = mix(paint, vec3<f32>(0.14, 0.065, 0.03), 0.7 * rust);
            s.albedo = mix(paint, vec3<f32>(0.035, 0.033, 0.031), gap);
            s.ao = s.ao * (1.0 - 0.4 * gap);
            s.rough = 0.55;
            s.metal = 0.0;
            s.env = ENV_PAINTED_METAL;
            lm_road_or_marking = true;
        }
        // material:landmark end
    } else if ((m.flags & LM_F_WET_GROUND) != 0u && (objects[in.object].kind & 255u) == 1u) {
        if (in.aux.x < 253.5) {
            // beach sand (its vertex alpha carries the shore distance): beach-surface.js's sand.
            lm_beach(&s, in.world, in.aux.x / 1.5 - 64.0);
        } else {
            lm_wet_ground(&s, in.world); // the wet margin at the waterline (beach-surface.js)
        }
    }
// sf:GLOBAL_PATINA+
    var gp_is_esc = false;
// sf:end
    // a running escalator's step (no world decals on it: they stay put while it runs)
    var esc_step_frag = false;
// sf:ESCALATORS+
    if (((objects[in.object].kind & 255u) == 9u || (objects[in.object].kind & 255u) == 10u) && abs(in.aux.y - ESC_TAG) < 0.004) {
        esc_step_frag = true;
        // A moving step starts from its own authored colour (aluminium, yellow edge, dark riser):
        // the world-space scans and decals above stay put while the step runs along its belt, so a
        // crack or stain from them would slide across the steps.
        s.albedo = in.color;
        esc_step_finish(&s, in.world, n, dpx, dpy);
    }
// sf:end
// sf:ESCALATORS&GLOBAL_PATINA+
    gp_is_esc = ((objects[in.object].kind & 255u) == 9u || (objects[in.object].kind & 255u) == 10u) && abs(in.aux.y - ESC_TAG) < 0.004;
// sf:end
    if (SF_PARK_AERIAL_GROUND && (park_ground || surveyed_park_ground)) {
        let cover = select(in.aux.y, clamp((-127.0*in.aux.y-1.0)/126.0,0.0,1.0), surveyed_park_ground);
        park_aerial_soil(&s,in.world,n,dpx,dpy,cover);
    }
// sf:TURF&NATURAL_GRASS+
    if ((cc0_plain || park_ground || surveyed_park_ground) && in.aux.x > 254.5 && in.world.y > LM_SEA_LEVEL_Y + 0.5) {
        let canopy = select(select(0.0, in.aux.y, park_ground), clamp((-127.0 * in.aux.y - 1.0) / 126.0, 0.0, 1.0), surveyed_park_ground);
        natural_grass_ground(&s, in.world.xz, in.color, n.y, canopy, max(length(dpx.xz), length(dpy.xz)));
    }
// sf:end
// sf:TURF&CLUMP_SWARD+
    if ((cc0_plain || park_ground || surveyed_park_ground) && in.aux.x > 254.5 && in.world.y > LM_SEA_LEVEL_Y + 0.5) {
        let canopy = select(select(0.0, in.aux.y, park_ground), clamp((-127.0 * in.aux.y - 1.0) / 126.0, 0.0, 1.0), surveyed_park_ground);
        let is_park = park_ground || surveyed_park_ground;
        let pre_lw = select(nt_w.x, nt_turf_weight(in.color).x, is_park);
        cs_apply_ground(&s, in.world, n, in.color, canopy, dpx, dpy, is_park, pre_lw);
    }
// sf:end
    if (SF_PARK_MARGINS && cc0_terrain && !cc0_sand) {
        let margin = park_margin_sample(in.world.xz);
        if (abs(margin.x)<2.25 || margin.y<6.75) {
            park_grass_margin(&s,in.world,dpx,dpy,margin,clamp((-127.0*in.aux.y-1.0)/126.0,0.0,1.0));
        }
        if (SF_PARK_UPPER_TRACK && margin.w < 0.0) {
            park_upper_track(&s,in.world,n,dpx,dpy,margin);
        }
    }
// sf:CLUMP_SWARD-
    if (PALACE_GARDEN_INV > 0.0 && cc0_terrain && !cc0_sand && !surveyed_landing && n.y > 0.68) {
        var east = 0.0;
        // The non-cinematic garden palette also tints city lawns outside
        // this site. Preserve that existing treatment beyond the Palace.
        if (PALACE_LAWN_LAYERS && (CINEMATIC_SURFACES || palace_lawn_weight(in.world.xz) > 0.0)) {
            palace_layered_ground(&s, in.world, in.color, dpx.xz, dpy.xz);
        } else {
            east = palace_lawn_ground(&s, in.world, in.color);
        }
        if (east > 0.0 && cc0_on(CC0_RUN_GROUND)) {
            // Match blade roots to the scanned canopy. Keep relief,
            // chroma variation and shadowed thatch through the blade LOD.
            let l = CC0_L_LEAFY_GRASS;
            let k = cc0_linv(l);
            let turf = cc0_tap(in.world.xz * k, dpx.xz * k, dpy.xz * k, l);
            let grain = clamp(turf.alb.rgb / max(cc0_lmean(l).rgb, vec3<f32>(0.001)), vec3<f32>(0.17), vec3<f32>(2.45));
            let root = clamp(0.85 + 0.62 * (turf.h - cc0_lmisc(l).z), 0.55, 1.12);
            let pigment = palace_sward(in.world.xz, 0.12);
            s.albedo = mix(s.albedo, pigment * mix(vec3<f32>(1.0), grain, 0.78) * root, east);
            if (CINEMATIC_SURFACES) {
                // Inter-blade contact at the scan's own physical scale.
                // Fade as the scan mips average away the height field.
                let hollow = clamp((cc0_lmisc(l).z - turf.h) * 3.6 + 0.75 * (1.0 - turf.ao), 0.0, 1.0);
                let local = east * (1.0 - smoothstep(0.012, 0.065, max(length(dpx), length(dpy))));
                // The terrain and its canopy are the same layer. Two
                // overlapping AO scans would absorb skylight twice.
                let cavity = min(1.0, turf.ao * (1.0 - 0.30 * local * hollow));
                s.ao = mix(s.ao, min(s.ao, cavity), east);
                s.albedo *= 1.0 - local * 0.20 * hollow;
            } else {
                s.ao *= mix(1.0, turf.ao, 0.66 * east);
            }
            s.rough = mix(s.rough, clamp(turf.rough, 0.62, 0.95), 0.79 * east);
            s.n = normalize(s.n + vec3<f32>(turf.n.x, 0.0, -turf.n.y) * (0.42 * east));
        }
    }
// sf:end
    // (`--beach-marks`) over the sand and its scans.
    if (LM_BEACH_MARKS && (m.flags & LM_F_WET_GROUND) != 0u && (objects[in.object].kind & 255u) == 1u && in.aux.x < 253.5) {
        lm_beach_marks(&s, in.world, in.aux.x / 1.5 - 64.0);
    }
    if (cc0_sand) {
        cc0_beach(&s, in.world, n, dpx, dpy, in.aux.x / 1.5 - 64.0); // the dry and damp sand scans under lm_beach's bands
// sf:WAVE_OPTICS+
        // Apply the film once over the final sand normal, including where scans fade out.
        lm_beach_swash_wet(&s, in.world, in.aux.x / 1.5 - 64.0);
// sf:end
    }
// sf:INDOOR_FINISH&INTERIOR_VOLUMES+
    if ((m.flags & (F_GLASS | F_BLEND | F_STREET)) == 0u) {
        ivf_indoors = ivf_look(in.world, n);
    }
// sf:ONE_FOOT_DIRT+
    // (facade_age.wgsl `foot_dirt`) one test here for the four effects it stands in for
    foot_own = kit_object && foot_measured(m.flags);
    if (foot_own) {
        let foot_ob = objects[in.object];
        foot_at = foot_over(foot_ob.far_first_index, foot_ob.min, foot_ob.max, fa_ages[foot_ob.lod_group].z, in.world);
    }
// sf:ONE_FOOT_DIRT&INDOOR_FINISH&INTERIOR_VOLUMES+
    foot_at.y = select(foot_at.y, 0.0, ivf_indoors);
// sf:end
    {
        let bd_ob = objects[in.object];
        bd_placed = (bd_ob.kind & 255u) == 4u && (bd_ob.lod_group == 0xffffffffu || bd_ob.max.y - bd_ob.min.y < 2.5);
    }
    // Bridges, landmarks, open spaces, and tagged structures: 4K CC0 PBR detail around their vertex/surface colour.
    var fg_opt = -1;
    if ((m.flags & F_VERTEX_COLOUR) != 0u && (objects[in.object].kind & 255u) != 1u && !lm_road_or_marking
        && cc0_on(CC0_RUN_ON) && (in.material * 4u) < arrayLength(&cc0_mats)) {
        fg_opt = i32(round(cc0_mats[in.material * 4u].y));
    }
    var ww_landmark = false;
    // (`--steel-plates`) painted bridge steel takes no scan: the metal plate's tile
    // came up as fish scales over the one coat (its tone is lm_steel_plates').
    let sp_bare = LM_STEEL_PLATES && LM_SP_K > 0.5 && lm_is_surf && lm_kind(m.flags) == 1u && m.rough_flatten > 0.5;
    if ((m.flags & F_VERTEX_COLOUR) != 0u && (objects[in.object].kind & 255u) != 1u && !lm_road_or_marking && !sp_bare) {
        var vc_hit = false;
// sf:PALACE_LAGOON+
        let palace_part = m.rough_flatten <= -61.0 && m.rough_flatten >= -66.0;
        if (PALACE_VERGE && m.rough_flatten == -64.0 && palace_east(in.world.xz) > 0.5 && cc0_on(CC0_RUN_WALLS)) {
            palace_coping(&s, in.world, n, dpx, dpy);
            vc_hit = true;
        } else if (palace_part && m.rough_flatten >= -63.0) {
            palace_skin(&s, m, in.material, in.world, n, dpx, dpy, in.aux.y);
            vc_hit = true;
        } else {
            vc_hit = cc0_surface(&s, m, in.material, in.world, n, dpx, dpy, s.albedo, in.object, true, KitChart());
        }
        if (palace_part) {
            palace_finish(&s, m, in.world, n, dpx, dpy, in.aux.y);
        }
// sf:PALACE_LAGOON-
        vc_hit = cc0_surface(&s, m, in.material, in.world, n, dpx, dpy, s.albedo, in.object, true, KitChart());
// sf:end
        // (`--wall-weather`) a landmark's scanned masonry, stucco, concrete or precast (not steel, not water, not ground)
        ww_landmark = WW_ON && vc_hit && (m.flags & F_GLASS) == 0u && (lm_kind(m.flags) == 0u || lm_kind(m.flags) == 4u) && s.metal < 0.2;
        if (!vc_hit && m.rough_flatten <= -70.5 && m.rough_flatten >= -75.5) {
            // Procedural PBR detail fallback when `external/cc0` sets are unavailable:
            // `-71` dark shredded bark-mulch/loam planter soil, `-72` weathered running-bond clay
            // brick masonry/pavers, `-73` calm board-formed architectural concrete, `-74` parking
            // lot weathered asphalt with stone aggregate, `-75` SF broom-finished scored concrete.
            let fw_fb = max(length(dpx), length(dpy));
            let keep_fb = 1.0 - smoothstep(0.012, 0.22, fw_fb);
            let fr_fb = fa_frame(n);
            let fu = dot(in.world, fr_fb.t);
            let fv = dot(in.world, fr_fb.b);
            if (m.rough_flatten > -71.5) {
                // `-71`: shredded bark-mulch chips + rich dark humus loam (never flat brown plastic)
                let ca = vec2<f32>(in.world.x * 16.0 + in.world.z * 6.5, -in.world.x * 6.5 + in.world.z * 16.0);
                let cb = vec2<f32>(in.world.x * 9.0 - in.world.z * 14.5, in.world.x * 14.5 + in.world.z * 9.0);
                let ch1 = st_noise(ca * vec2<f32>(1.0, 2.8) + vec2<f32>(3.1, 7.7));
                let ch2 = st_noise(cb * vec2<f32>(2.6, 1.0) + vec2<f32>(8.9, 1.4));
                let chips = clamp(0.55 * ch1 + 0.45 * ch2, 0.0, 1.0);
                let clod = st_noise(in.world.xz * 2.4 + vec2<f32>(4.7, 9.1));
                let fine = st_noise(in.world.xz * 28.0 + vec2<f32>(1.3, 6.2));
                let dark_h = s.albedo * vec3<f32>(0.42, 0.39, 0.35);
                let bark_c = s.albedo * vec3<f32>(1.28, 1.08, 0.86);
                let soil_c = mix(dark_h, bark_c, smoothstep(0.26, 0.78, chips));
                s.albedo = mix(s.albedo * (0.82 + 0.28 * clod), soil_c * (0.84 + 0.24 * clod) * (0.90 + 0.20 * fine), keep_fb);
                s.ao = s.ao * mix(1.0, mix(0.54, 1.0, smoothstep(0.18, 0.76, chips)), keep_fb);
                s.rough = clamp(mix(0.88, 0.98, 1.0 - chips * 0.65), 0.86, 0.98);
                let gx_m = (st_noise(ca * vec2<f32>(1.0, 2.8) + vec2<f32>(3.45, 7.7)) - ch1) * 1.4;
                let gz_m = (st_noise(cb * vec2<f32>(2.6, 1.0) + vec2<f32>(8.9, 1.75)) - ch2) * 1.4;
                s.n = normalize(s.n + (fr_fb.t * gx_m + fr_fb.b * gz_m) * (0.34 * keep_fb));
            } else if (m.rough_flatten > -72.5) {
                // `-72`: weathered kiln-fired running-bond clay brick with recessed matte mortar joints
                let luma_b = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
                let cal_b = mix(vec3<f32>(luma_b), s.albedo, 0.68) * vec3<f32>(0.88, 0.86, 0.84);
                let row_h = select(0.072, 0.105, abs(n.y) > 0.7);
                let brk_l = 0.215;
                let row_i = floor(fv / row_h);
                let row_f = fract(fv / row_h);
                let stag = select(0.0, 0.5, (i32(row_i) & 1) != 0);
                let col_u = fu / brk_l + stag;
                let col_i = floor(col_u);
                let col_f = fract(col_u);
                let m_w = 0.011;
                let j_v = 1.0 - smoothstep(0.0, m_w / row_h + fw_fb / row_h, min(row_f, 1.0 - row_f));
                let j_u = 1.0 - smoothstep(0.0, m_w / brk_l + fw_fb / brk_l, min(col_f, 1.0 - col_f));
                let mortar = clamp(max(j_v, j_u), 0.0, 1.0) * keep_fb;
                let b_h = st_hash(vec2<f32>(col_i, row_i) + vec2<f32>(3.1, 7.7));
                let b_pat = st_noise(in.world.xz * 1.1 + vec2<f32>(in.world.y * 0.7, 5.2));
                let b_grit = st_noise(vec2<f32>(fu * 26.0, fv * 26.0));
                let b_tone = mix(vec3<f32>(0.76, 0.70, 0.66), vec3<f32>(1.14, 1.02, 0.94), b_h);
                let m_col = vec3<f32>(0.18, 0.17, 0.155) * (0.86 + 0.24 * b_pat);
                let face_c = cal_b * b_tone * (0.86 + 0.22 * b_pat) * (0.94 + 0.12 * b_grit * keep_fb);
                s.albedo = mix(face_c, m_col, mortar * 0.72);
                s.ao = s.ao * (1.0 - 0.38 * mortar);
                s.rough = mix(clamp(0.70 + 0.14 * b_h + 0.08 * (1.0 - b_pat), 0.66, 0.90), 0.95, mortar);
                let bn_u = select(-1.0, 1.0, col_f < 0.5) * j_u;
                let bn_v = select(-1.0, 1.0, row_f < 0.5) * j_v;
                s.n = normalize(s.n + (fr_fb.t * bn_u + fr_fb.b * bn_v) * (0.18 * keep_fb));
            } else if (m.rough_flatten > -73.5) {
                // `-73`: calm board-formed architectural concrete (subtle formwork lifts + mineral tone)
                let seam_d = abs(fract(in.world.y / 1.22 + 0.5) - 0.5) * 1.22;
                let seam = (1.0 - smoothstep(0.005, 0.018 + fw_fb, seam_d)) * keep_fb * (1.0 - abs(n.y));
                let macro_c = st_noise(vec2<f32>(fu * 0.24, in.world.y * 0.36) + vec2<f32>(2.3, 6.1));
                let grain_c = st_noise(vec2<f32>(fu * 2.8, in.world.y * 3.4) + vec2<f32>(7.1, 1.9));
                s.albedo = s.albedo * (0.93 + 0.12 * macro_c) * (0.97 + 0.06 * grain_c * keep_fb) * (1.0 - 0.10 * seam);
                s.ao = s.ao * (1.0 - 0.14 * seam);
                s.rough = clamp(0.80 + 0.10 * (1.0 - macro_c), 0.76, 0.94);
            } else if (m.rough_flatten > -74.5) {
                // `-74`: weathered commercial parking-lot asphalt with coarse aggregate & oil patches
                let agg = st_noise(in.world.xz * 22.0 + vec2<f32>(3.7, 9.1));
                let macro_a = st_noise(in.world.xz * 0.45 + vec2<f32>(1.2, 6.4));
                s.albedo = s.albedo * (0.85 + 0.24 * macro_a) * (0.90 + 0.20 * agg * keep_fb);
                s.rough = clamp(0.74 + 0.16 * (1.0 - macro_a) + 0.08 * (agg - 0.5), 0.62, 0.94);
            } else {
                // `-75`: SF broom-finished 1.2 m scored concrete flags
                let jf = fract(in.world.xz / 1.20);
                let dj = min(min(jf.x, 1.0 - jf.x), min(jf.y, 1.0 - jf.y)) * 1.20;
                let j_line = (1.0 - smoothstep(0.004, 0.015 + fw_fb, dj)) * keep_fb;
                let broom = st_noise(vec2<f32>(in.world.x * 24.0, in.world.z * 6.0));
                let macro_s = st_noise(in.world.xz * 0.65 + vec2<f32>(4.2, 2.7));
                s.albedo = s.albedo * (0.90 + 0.16 * macro_s) * (0.95 + 0.10 * broom * keep_fb) * (1.0 - 0.24 * j_line);
                s.ao = s.ao * (1.0 - 0.30 * j_line);
                s.rough = clamp(0.80 + 0.10 * j_line + 0.08 * (0.5 - macro_s), 0.74, 0.96);
            }
        }
        if (fg_opt == -14 && n.y > 0.70 && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x >= 0.02) {
            sky_wet_street(&s, in.world, n, -1.0, false);
        }
    }
    // a finish drawn from the scanned facade atlas (`atlasId`): the JS
    // blends two translations of the scan under a world-anchored noise, on the
    // directional face frame (kit/materials.js build(), the atlas branch).
    let atlas = (m.flags & FA_ATLAS) != 0u && (m.flags & F_TEXTURED) != 0u && (fa_run() & FA_RUN_ATLAS2) != 0u;
// sf:CONTINUOUS_SURFACES+
    let finish_obj = objects[in.object];
    fa_curved = (finish_obj.kind & 255u) == 4u && finish_obj.lod_role == 1u
        && abs(in.aux.y * 127. - 123.) < 0.01 && abs(n.y) < 0.1;
    if (fa_curved) {
        fa_chart = fa_wall_chart(n);
    }
// sf:end
    // a kit finish with a CC0 set draws the scan in place of its bake (the per-building paint, tint and ageing as before).
    // material:kit begin
    var chart = KitChart();
    if (regional_kit_uv(objects[in.object])) {
        chart = kit_chart(in.ft, scan_dx, scan_dy, dpx, dpy, n);
    }
    let cc0_done = CITY_CLASS != CITY_GLASS && (m.flags & F_TEXTURED) != 0u && (m.flags & F_GLASS) == 0u && cc0_surface(&s, m, in.material, in.world, n, dpx, dpy, vcol, in.object, false, chart);
    if (cc0_done) {
// sf:CONTINUOUS_SURFACES+
    } else if (atlas && fa_curved) {
        let c = fa_chart;
// sf:CONTINUOUS_SURFACES&MIP_BIAS+
        let grad = taau_grad_scale();
// sf:CONTINUOUS_SURFACES&!MIP_BIAS+
        let grad = 1.;
// sf:CONTINUOUS_SURFACES+
        let a = fa_finish_atlas(in.world, cc0_drx * grad, cc0_dry * grad, c.t, m);
        let b = fa_finish_atlas(in.world, cc0_drx * grad, cc0_dry * grad, c.side, m);
        s.albedo = mix(a.albedo, b.albedo, c.blend) * m.base.rgb * vcol;
        s.rough = mix(a.rough, b.rough, c.blend);
        s.metal = 0.;
        s.ao = 1.;
        let xy = fa_slopes(a.slope, b.slope, c);
        let fr = fa_frame(n);
        s.n = normalize((fr.t * xy.x + fr.b * xy.y) * m.params.z + fr.n * sqrt(max(0., 1. - dot(xy, xy))));
// sf:end
    } else if (atlas) {
        var fr = fa_frame(n);
        let k = m.params.w;
        var uvm = vec2<f32>(dot(in.world, fr.t), dot(in.world, fr.b));
        var gxm = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
        var gym = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
        if (chart.supplied) {
            fr = chart.basis;
            uvm = chart.uv;
            gxm = chart.dx;
            gym = chart.dy;
        }
        // The kit layer is stored top row first; the JS atlas is uploaded with flipY.
        let fl = vec2<f32>(1.0, -1.0);
        let uva = uvm * k * fl;
        let uvb = (uvm + vec2<f32>(0.73, 1.19)) * k * fl;
// sf:MIP_BIAS-
        let ga = gxm * k * fl;
        let gb = gym * k * fl;
// sf:end
// sf:MIP_BIAS+
        let gs_at = taau_grad_scale();
        let ga = gxm * k * fl * gs_at;
        let gb = gym * k * fl * gs_at;
// sf:end
        let blend = fa_ss(0.2, 0.8, fa_noise(uvm / 3.7, 19.0));
        let alb = mix(textureSampleGrad(kit_albedo, kit_sampler, uva, m.layer, ga, gb), textureSampleGrad(kit_albedo, kit_sampler, uvb, m.layer, ga, gb), blend);
        let nrm = mix(textureSampleGrad(kit_normal, kit_sampler, uva, m.layer, ga, gb), textureSampleGrad(kit_normal, kit_sampler, uvb, m.layer, ga, gb), blend);
        let orm = mix(textureSampleGrad(kit_orm, kit_sampler, uva, m.layer, ga, gb), textureSampleGrad(kit_orm, kit_sampler, uvb, m.layer, ga, gb), blend);
        s.albedo = alb.rgb * m.base.rgb * vcol; // vcol
        s.rough = orm.g;
        s.metal = 0.0;
        s.ao = 1.0;
        let xy = nrm.xy * 2.0 - 1.0;
        let z = sqrt(max(0.0, 1.0 - dot(xy, xy)));
        let str = m.params.z;
        s.n = normalize(fr.t * (xy.x * str) + fr.b * (xy.y * str) + fr.n * z);
    } else if ((m.flags & F_TEXTURED) != 0u && (!seabed || mineral)) {
        // Triplanar in world space, `params.w` repeats per metre.
        let k = m.params.w;
        var p = in.world * k;
// sf:MIP_BIAS-
        let gs_tp = 1.;
// sf:MIP_BIAS+
        let gs_tp = taau_grad_scale();
// sf:end
        var gx = dpx * k * gs_tp;
        var gy = dpy * k * gs_tp;
        var w = pow(abs(n), vec3<f32>(4.0));
        // Without CC0 or the two-tap atlas, reuse the XY tap and the same
        // streaming/roughness rules for the supplied chart.
        if (chart.supplied) {
            let scale = vec2f(k, -k);
            p = vec3f(chart.uv * scale, 0.);
            gx = vec3f(chart.dx * scale * gs_tp, 0.);
            gy = vec3f(chart.dy * scale * gs_tp, 0.);
            w = vec3f(0., 0., 1.);
        }
        // surfaces (a saving in the city pass): a plane carrying under 2 % of
        // the blend is dropped and the rest renormalised, so an axis-aligned
        // wall or roof reads one plane's three maps instead of nine taps.
        w = select(vec3<f32>(0.0), w, w > vec3<f32>(0.02 * max(w.x, max(w.y, w.z))));
        w = w / max(w.x + w.y + w.z, 1e-5);
        let layer = m.layer;
        let uvx = p.zy;
        let uvy = p.xz;
        let uvz = p.xy;
        var orm = vec4<f32>(0.0);
        if (w.x > 0.0) {
            orm = orm + textureSampleGrad(kit_orm, kit_sampler, uvx, layer, gx.zy, gy.zy) * w.x;
        }
        if (w.y > 0.0) {
            orm = orm + textureSampleGrad(kit_orm, kit_sampler, uvy, layer, gx.xz, gy.xz) * w.y;
        }
        if (w.z > 0.0) {
            orm = orm + textureSampleGrad(kit_orm, kit_sampler, uvz, layer, gx.xy, gy.xy) * w.z;
        }
// sf:PHYSICAL_MATERIALS+
        let planar_rm = finish_streamed(orm, m.params.xy, m.rough_flatten, false);
        s.rough = planar_rm.x;
        let kit_opaque = (m.flags & F_GLASS) == 0u;
        if (kit_opaque) {
            // Keep the authored tint, geometric normal and finish until
            // the layer lands. Empty normal texels decode to (-1, -1, -1).
            s.albedo = m.base.rgb * vcol;
            s.metal = planar_rm.y;
        }
        if (kit_opaque && orm.a > 0.5) {
// sf:PHYSICAL_MATERIALS-
        s.rough = mix(orm.g, m.params.x, m.rough_flatten);
        if ((m.flags & F_GLASS) == 0u) {
// sf:end
            var alb = vec3<f32>(0.0);
            var tx = vec3<f32>(0.0, 0.0, 1.0);
            var ty = vec3<f32>(0.0, 0.0, 1.0);
            var tz = vec3<f32>(0.0, 0.0, 1.0);
            if (w.x > 0.0) {
                alb = alb + textureSampleGrad(kit_albedo, kit_sampler, uvx, layer, gx.zy, gy.zy).rgb * w.x;
                tx = textureSampleGrad(kit_normal, kit_sampler, uvx, layer, gx.zy, gy.zy).xyz * 2.0 - 1.0;
            }
            if (w.y > 0.0) {
                alb = alb + textureSampleGrad(kit_albedo, kit_sampler, uvy, layer, gx.xz, gy.xz).rgb * w.y;
                ty = textureSampleGrad(kit_normal, kit_sampler, uvy, layer, gx.xz, gy.xz).xyz * 2.0 - 1.0;
            }
            if (w.z > 0.0) {
                alb = alb + textureSampleGrad(kit_albedo, kit_sampler, uvz, layer, gx.xy, gy.xy).rgb * w.z;
                tz = textureSampleGrad(kit_normal, kit_sampler, uvz, layer, gx.xy, gy.xy).xyz * 2.0 - 1.0;
            }
            // The vertex colour is the paint multiply (white on models).
            s.albedo = alb * m.base.rgb * select(vcol, vec3<f32>(0.74) + 0.85 * vcol, mineral);
// sf:PHYSICAL_MATERIALS-
            s.metal = orm.b;
// sf:end
            s.ao = orm.r * 0.85 + 0.15;
            // Whiteout blend of the three tangent-space normals.
            let str = m.params.z;
            if (chart.supplied) {
                s.n = cc0_frame_normal(chart.basis, tz.xy, str);
            } else {
                tx = vec3<f32>(tx.xy * str + n.zy, abs(tx.z) * n.x);
                ty = vec3<f32>(ty.xy * str + n.xz, abs(ty.z) * n.y);
                tz = vec3<f32>(tz.xy * str + n.xy, abs(tz.z) * n.z);
                s.n = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
            }
        }
    // material:kit end
// sf:UV0_MAPS-
    }
// sf:UV0_MAPS+
    } else if (city_uses_uv0(m.flags) && m.layer >= 0) {
        // (`--supermarket`, `--park-aaa-assets`, `--gas-station`) direct UV0-mapped PBR maps:
        // 512x512 in `kit_*` by default, or native 4096x4096 BC7/BC5 in `cc0_*` (16x aniso)
        // when `cc0_mats[in.material * 4u].w > 0.5` (`--gas-station` 4K hero assets).
// sf:UV0_MAPS&!MIP_BIAS+
        let uv0_dx = scan_dx;
        let uv0_dy = scan_dy;
// sf:UV0_MAPS&MIP_BIAS+
        let gs_u0 = taau_grad_scale();
        let uv0_dx = scan_dx * gs_u0;
        let uv0_dy = scan_dy * gs_u0;
// sf:UV0_MAPS+
        var alb: vec4<f32>;
        var orm: vec4<f32>;
        var bump: vec3<f32>;
        let uv4k = cc0_mats[in.material * 4u];
        if (cc0_on(CC0_RUN_ON) && uv4k.w > 0.5 && uv4k.x >= 0.0) {
            let l4 = i32(uv4k.x + 0.5);
            var uv4 = in.ft;
// sf:MATERIAL_PARALLAX&UV0_MAPS+
            if (m.params.w < 0. && (m.flags & (F_GLASS | F_BLEND | F_ALPHA_MASK)) == 0u) {
                uv4 = cc0_relief_uv(in.world,dpx,dpy,uv4,scan_dx,scan_dy,l4,-m.params.w,true);
            }
// sf:UV0_MAPS+
            alb = cc0_sample_albedo(uv4, l4, uv0_dx, uv0_dy);
            let nxy = cc0_sample_normal(uv4, l4, uv0_dx, uv0_dy).xy * 2.0 - 1.0;
            bump = vec3<f32>(nxy, sqrt(max(1.0 - dot(nxy, nxy), 0.0025)));
            let rhm = cc0_sample_rhm(uv4, l4, uv0_dx, uv0_dy);
            orm = vec4<f32>(rhm.y, rhm.x, rhm.w, 1.0);
        } else {
            var uv_base = in.ft;
// sf:MATERIAL_PARALLAX&UV0_MAPS+
            if (m.params.w < 0. && (m.flags & (F_GLASS | F_BLEND | F_ALPHA_MASK)) == 0u) {
                uv_base = pom_surface(kit_orm,kit_sampler,m.layer,3u,in.ft,scan_dx,scan_dy,
                                      dpx,dpy,frame.cam_pos.xyz-in.world,look.key_dir.xyz,-m.params.w,true);
            }
// sf:UV0_MAPS+
            alb = textureSampleGrad(kit_albedo, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy);
            orm = textureSampleGrad(kit_orm, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy);
            bump = textureSampleGrad(kit_normal, kit_sampler, uv_base, m.layer, uv0_dx, uv0_dy).xyz * 2.0 - 1.0;
        }
        s.albedo = alb.rgb * m.base.rgb;
        if (max(m.emissive.r, max(m.emissive.g, m.emissive.b)) > 0.001) {
            m.emissive = vec4<f32>(m.emissive.rgb * alb.rgb, m.emissive.w);
        }
// sf:UV0_MAPS&!HOUSE_CYCLES_PBR+
        s.ao = orm.r * 0.85 + 0.15;
// sf:UV0_MAPS&HOUSE_CYCLES_PBR+
        let hc_uv4k = LK_HOUSE_CYCLES_PBR && cc0_on(CC0_RUN_ON) && uv4k.w > 0.5 && uv4k.x >= 0.0;
        s.ao = select(orm.r * 0.85 + 0.15, orm.r * 0.94 + 0.06, hc_uv4k);
// sf:UV0_MAPS&PHYSICAL_MATERIALS+
        let surface_rm = finish_streamed(orm, m.params.xy, m.rough_flatten, true);
        s.rough = surface_rm.x;
        s.metal = surface_rm.y;
// sf:UV0_MAPS&!PHYSICAL_MATERIALS+
        s.rough = mix(orm.g, m.params.x, m.rough_flatten);
        s.metal = orm.b;
// sf:UV0_MAPS+
        var aged_emit_tint = vec3<f32>(1.0);
// sf:UV0_MAPS&PHYSICAL_MATERIALS+
        let sign_face = (m.flags & F_UV0_SIGN) != 0u;
// sf:UV0_MAPS&!PHYSICAL_MATERIALS+
        let sign_face = true;
// sf:UV0_MAPS+
        if (SF_COASTAL_AGED_SIGNS && sign_face && abs(n.y) < 0.55) {
            // (`--aged-signs`, kill-switched by `--no-aged-signs`) directional San Francisco coastal
            // weathering for vertical UV0 signs: sun-orientation UV chalking, north-side damp runoff,
            // grazing-angle salt/mineral roughness contrast, and aged backlit acrylic tube falloff.
            let as_seed = floor(in.world.xz * 0.45) + floor(n.xz * 2.5 + 0.5) * 17.3;
            let as_u = dot(in.world, vec3<f32>(n.z, 0.0, -n.x));
            let as_v = in.world.y;
            let as_streak = st_noise(vec2<f32>(as_u * 4.4, as_v * 0.65) + as_seed);
            let as_salt = st_noise(vec2<f32>(as_u * 2.3, as_v * 2.1) + as_seed * 1.7 + vec2<f32>(5.2, 1.9));
            let as_fine = st_noise(vec2<f32>(as_u * 13.0, as_v * 11.5) + as_seed * 2.9);
            let sun_exp = clamp(n.z * 0.72 - n.x * 0.42 + 0.30, 0.0, 1.0);
            let shade_north = clamp(-n.z * 0.80 + n.x * 0.25, 0.0, 1.0);
            let streak_m = smoothstep(0.52, 0.88, as_streak);
            let salt_m = smoothstep(0.46, 0.84, as_salt);
            let luma = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
            let warm_pigment = smoothstep(0.08, 0.48, s.albedo.r - s.albedo.b * 0.70);
            // Sun-side UV desaturation & warm polymer chalking (preserve crisp dark regulatory ink!)
            let ink_keep = smoothstep(0.05, 0.26, luma);
            let chalk_k = sun_exp * ink_keep * (0.06 + 0.11 * warm_pigment) * (0.45 + 0.55 * salt_m);
            s.albedo = mix(s.albedo, vec3<f32>(luma * 0.96 + 0.018), chalk_k);
            // Shaded north-facing coastal damp rain-runoff patina
            let damp_k = shade_north * streak_m * 0.14;
            s.albedo = mix(s.albedo, s.albedo * vec3<f32>(0.74, 0.78, 0.70), damp_k);
            s.ao = s.ao * (1.0 - damp_k * 0.55 - streak_m * 0.06);
            // Bold grazing-light roughness breakup (intact glossy enamel/acrylic vs matte salt & chalk)
            let r_delta = salt_m * 0.20 + streak_m * 0.16 + sun_exp * (as_fine * 0.10) - (1.0 - salt_m) * 0.05;
            s.rough = clamp(s.rough + r_delta, 0.08, 0.94);
            // Subtle tactile micro-bump for grazing afternoon raking sunlight
            bump.x = clamp(bump.x + (as_fine - 0.5) * 0.06, -0.95, 0.95);
            bump.y = clamp(bump.y + (as_streak - 0.5) * 0.05, -0.95, 0.95);
            // Aged backlit acrylic yellowing & uneven fluorescent/LED diffuser tube falloff
            let tube_var = 0.78 + 0.25 * smoothstep(0.10, 0.90, st_noise(vec2<f32>(as_u * 1.15, as_v * 0.85) + as_seed * 0.7));
            let acrylic_warm = mix(vec3<f32>(1.0), vec3<f32>(1.04, 0.98, 0.87), 0.40 * (0.45 + 0.55 * as_salt));
            aged_emit_tint = acrylic_warm * tube_var;
        }
        if ((m.flags & F_UV0_EMISSIVE) != 0u) {
            // Attenuate backlit UV0 signage smoothly in daylight (clear & overcast) so white acrylic
            // lightboxes & price pylons read as sunlit physical surfaces by day while high-chroma LEDs
            // stay legible and night signage glows vividly below the bloom threshold (`2.101 / exposure`).
            let uv_night = smoothstep(0.15, 0.85, max(skyu.night.x, skyu.night.z));
            let uv_max = max(s.albedo.r, max(s.albedo.g, s.albedo.b));
            let uv_min = min(s.albedo.r, min(s.albedo.g, s.albedo.b));
            let uv_sat = (uv_max - uv_min) / max(uv_max, 1e-4);
            let uv_day_floor = mix(0.03, 0.34, smoothstep(0.32, 0.62, uv_sat));
            let uv_day_k = mix(uv_day_floor, 1.0, uv_night);
            let exp_k = max(look.key.w, 1.0);
            let uv_emit_k = uv_day_k * mix(1.0, 1.35 / exp_k, smoothstep(1.2, 3.5, exp_k));
            m.emissive = vec4<f32>(m.emissive.rgb * s.albedo * aged_emit_tint * uv_emit_k, m.emissive.w);
        }
        // the tangent frame from the UV0's screen derivatives
// sf:UV0_MAPS&!CONTINUOUS_SURFACES&!PHYSICAL_MATERIALS+
        let det = scan_dx.x * scan_dy.y - scan_dy.x * scan_dx.y;
        if (abs(det) > 1e-12) {
            let inv_det = 1.0 / det;
            let t_vec = (dpx * scan_dy.y - dpy * scan_dx.y) * inv_det;
            let b_vec = (dpy * scan_dx.x - dpx * scan_dy.x) * inv_det;
            if (dot(t_vec, t_vec) > 1e-12 && dot(b_vec, b_vec) > 1e-12) {
// sf:UV0_MAPS&!CONTINUOUS_SURFACES&!PHYSICAL_MATERIALS&SMOOTH_UV+
                // MikkTSpace-style Gram-Schmidt orthonormal tangent frame (prevents skewed/pinched normal maps).
                let t_proj = t_vec - n * dot(n, t_vec);
                let along = select(normalize(t_vec), normalize(t_proj), dot(t_proj, t_proj) > 1e-12);
                let handed = select(1.0, -1.0, dot(cross(n, along), b_vec) < 0.0);
                let across = cross(n, along) * handed;
// sf:UV0_MAPS&!CONTINUOUS_SURFACES&!PHYSICAL_MATERIALS&!SMOOTH_UV+
                let along = normalize(t_vec);
                let across = normalize(b_vec);
// sf:UV0_MAPS&!CONTINUOUS_SURFACES&!PHYSICAL_MATERIALS+
                let bump_n = n * max(bump.z, 0.05) + m.params.z * (along * bump.x - across * bump.y);
                if (dot(bump_n, bump_n) > 1e-12) {
                    s.n = normalize(bump_n);
                }
            }
        }
// sf:UV0_MAPS&CONTINUOUS_SURFACES|UV0_MAPS&PHYSICAL_MATERIALS+
        s.n = uv_relief(n, cc0_drx, cc0_dry, scan_dx, scan_dy, bump, m.params.z);
// sf:UV0_MAPS&HOUSE_CYCLES_PBR+
        // (`--house-cycles-pbr`) Close-up world-space triplanar micro-detail normals & roughness
        // on 4K UV0-mapped interior furniture (smoothly faded out by 9 m so distant surfaces never
        // shimmer): boucle/linen weave, walnut/oak wood pores, and handmade glazed ceramic/zellige.
// sf:UV0_MAPS&HOUSE_CYCLES_PBR&!OWN_DETAIL+
        if (hc_uv4k && (m.flags & F_GLASS) == 0u) {
// sf:UV0_MAPS&HOUSE_CYCLES_PBR&OWN_DETAIL+
        // (`--own-detail`) not where the material brings its own normal map (params.z): these lie
        // along the world's axes, across the grain of a scanned door that stands upright.
        if (hc_uv4k && (m.flags & F_GLASS) == 0u && m.params.z <= 0.0) {
// sf:UV0_MAPS&HOUSE_CYCLES_PBR+
            let hc_dist = length(in.world - look.cam_pos.xyz);
            if (hc_dist < 9.0) {
                let hc_fade = 1.0 - smoothstep(3.5, 9.0, hc_dist);
                let hc_an = abs(s.n);
                var hc_uv: vec2<f32>;
                var hc_t: vec3<f32>;
                if (hc_an.y >= hc_an.x && hc_an.y >= hc_an.z) {
                    hc_uv = in.world.xz;
                    hc_t = vec3<f32>(1.0, 0.0, 0.0);
                } else if (hc_an.x >= hc_an.z) {
                    hc_uv = in.world.zy;
                    hc_t = vec3<f32>(0.0, 0.0, 1.0);
                } else {
                    hc_uv = in.world.xy;
                    hc_t = vec3<f32>(1.0, 0.0, 0.0);
                }
                hc_t = normalize(hc_t - s.n * dot(hc_t, s.n));
                let hc_b = cross(s.n, hc_t);
                if (s.rough >= 0.72 && s.metal < 0.05) {
                    // Boucle / linen upholstery & drapery weave (~260 cycles/m) + yarn slub
                    let w_k = 260.0 * 6.2831853;
                    let w_u = sin(hc_uv.x * w_k);
                    let w_v = sin(hc_uv.y * w_k);
                    let slub_u = st_noise(hc_uv * 95.0) - 0.5;
                    let slub_v = st_noise(hc_uv * 95.0 + vec2<f32>(13.7, 5.3)) - 0.5;
                    let du = (cos(hc_uv.x * w_k) * (0.65 + 0.35 * w_v) + slub_u * 0.70) * (0.16 * hc_fade);
                    let dv = (cos(hc_uv.y * w_k) * (0.65 + 0.35 * w_u) + slub_v * 0.70) * (0.16 * hc_fade);
                    s.n = normalize(s.n + hc_t * du + hc_b * dv);
                    s.rough = clamp(s.rough + (w_u * w_v * 0.04 + slub_u * 0.04) * hc_fade, 0.55, 0.98);
                } else if (s.rough < 0.28 && s.metal < 0.10) {
                    // Handmade glazed ceramic / zellige kiln-glaze undulation (~18 cycles/m)
                    let z_uv = hc_uv * 18.0;
                    let z0 = st_noise(z_uv);
                    let zx = st_noise(z_uv + vec2<f32>(0.30, 0.0)) - z0;
                    let zy = st_noise(z_uv + vec2<f32>(0.0, 0.30)) - z0;
                    s.n = normalize(s.n + (hc_t * zx + hc_b * zy) * (0.035 * hc_fade));
                } else if (s.rough >= 0.28 && s.rough < 0.72 && s.metal < 0.10) {
                    // Walnut / oak millwork stretched wood-pore fiber relief (~140 cycles/m)
                    let g_uv = vec2<f32>(hc_uv.x * 22.0, hc_uv.y * 140.0);
                    let g0 = st_noise(g_uv);
                    let gx = st_noise(g_uv + vec2<f32>(0.25, 0.0)) - g0;
                    let gy = st_noise(g_uv + vec2<f32>(0.0, 0.25)) - g0;
                    let pore = smoothstep(0.58, 0.88, g0);
                    s.n = normalize(s.n + (hc_t * gx * 0.08 + hc_b * gy * 0.14) * hc_fade);
                    s.rough = clamp(s.rough + (pore * 0.07 - 0.025) * hc_fade, 0.14, 0.82);
                }
            }
        }
// sf:UV0_MAPS+
        // Tokuyoshi & Kaplanyan projected-space NDF specular AA: fold fine normal variance
        // into GGX roughness so brushed metal keypads, chrome bezels, and beveled decals stay shimmer-free.
        let uv0_dnx = dpdx(s.n);
        let uv0_dny = dpdy(s.n);
// sf:UV0_MAPS&!HOUSE_CYCLES_PBR+
        let uv0_sig2 = min(0.5 * (dot(uv0_dnx, uv0_dnx) + dot(uv0_dny, uv0_dny)), 0.16);
// sf:UV0_MAPS&HOUSE_CYCLES_PBR+
        let uv0_sig2 = min(0.5 * (dot(uv0_dnx, uv0_dnx) + dot(uv0_dny, uv0_dny)), select(0.16, 0.04, hc_uv4k && s.rough < 0.35));
// sf:UV0_MAPS+
        s.rough = sqrt(clamp(s.rough * s.rough + uv0_sig2, 0.0016, 1.0));
// sf:PARK_AAA+
        if ((m.flags & F_ALPHA_MASK) != 0u) {
            // Reject holes as soon as the texture and its derivatives
            // have been sampled, before the full lighting pass.
            let park_aaa_discard = alb.a < m.base.a;
            if (park_aaa_discard) {
                discard;
            }
            s.alpha = 1.0;
        } else if ((m.flags & F_BLEND) != 0u) {
// sf:UV0_MAPS&!PARK_AAA+
        if ((m.flags & F_BLEND) != 0u) {
// sf:UV0_MAPS+
            s.alpha = clamp(m.base.a * alb.a, 0.0, 1.0);
            if ((m.flags & F_GLASS) != 0u) {
                let nv = clamp(dot(s.n, v), 0.0, 1.0);
                let fres = glass_schlick(0.04, nv, 5.0);
                s.alpha = clamp(s.alpha + fres * 0.55 * (1.0 - s.alpha), 0.0, 1.0);
            }
        }
    }
// sf:end
    s.rough = clamp(s.rough, 0.03, 1.0);
    // Priorities 4 & 8 (`--age-model`, `--trim-sheets`): apply to ALL opaque urban building facades
    // (kit, Blender, procedural & authored downtown towers `lm_kind == 7`), excluding hero monuments/palms.
    let pbr_kind = objects[in.object].kind & 255u;
    let pbr_bldg_wall = !cc0_wall_hit
        && !lm_road_or_marking
        && CITY_CLASS != CITY_STREET
        && CITY_CLASS != CITY_GLASS
        && (m.flags & (F_GLASS | F_BLEND | F_STREET)) == 0u
        && abs(n.y) < 0.65
        && (pbr_kind == 0u || pbr_kind == 4u || pbr_kind == 5u || lm_kind(m.flags) == 7u);
    if (pbr_bldg_wall && !bd_placed
// sf:INDOOR_FINISH&INTERIOR_VOLUMES+
        && !ivf_indoors
// sf:end
    ) {
        let pbr_ob = objects[in.object];
        let pbr_fr = fa_frame(n);
        let pbr_dist = length(frame.cam_pos.xyz - in.world);
        let pbr_seed = fract(sin(f32(in.object) * 12.9898) * 43758.5453);
// sf:KIT_WALL_DATUM+
        let kit_wall = pbr_kind == 5u && (m.flags & F_VERTEX_COLOUR) == 0u
            && abs(n.y) < 0.55 && pbr_ob.lod_group < arrayLength(&fa_ages);
        var floor_y = pbr_ob.min.y;
        if (kit_wall) {
            floor_y = fa_drivers(fa_ages[pbr_ob.lod_group]).base_y;
        }
        let levels = wall_levels(floor_y, kit_wall, in.world.xz + n.xz * 0.45);
// sf:KIT_WALL_DATUM-
        var pbr_base_y = pbr_ob.min.y;
        if (amb_on()) {
            pbr_base_y = max(pbr_base_y, amb_plane(in.world.xz + n.xz * 0.45).z);
        }
        let levels = vec2f(pbr_base_y);
// sf:end
// sf:AGE_MODEL+
        let pbr_h = st_noise(vec2<f32>(dot(in.world, pbr_fr.t) * 6.5, in.world.y * 6.5));
        age_apply(&s, in.world, n, dpx, dpy, pbr_h, 0.5, levels, pbr_seed, true);
// sf:end
// sf:TRIM_SHEETS+
        var pbr_trim = s.metal < 0.35;
// sf:TRIM_SHEETS&TRIM_ON_MASONRY+
        // (trim_on_masonry.rs) as cc0_surface's walls. A table not resident names no finish.
        let tom_known = cc0_on(CC0_RUN_WALLS);
        let tom_code = select(0u, u32(cc0_mats[in.material * 4u + 1u].w), tom_known);
        let tom_layer = select(-1, i32(cc0_mats[in.material * 4u].x), tom_known);
        pbr_trim = pbr_trim && trim_wears(pbr_kind, tom_code, (tom_code & 15u) == CC0_MODE_PAINTED, tom_layer, pbr_ob.max.y - levels.x);
// sf:PCG_OPENING_TRIM+
        if (pbr_trim) {
            let trim_age = trim_kit_age(pbr_kind, pbr_ob.lod_role, pbr_ob.lod_group, m.flags, pbr_dist);
            trim_sheet_apply_wall(&s, in.world, n, pbr_fr, dpx, dpy, levels.x, pbr_ob.max.y, pbr_dist, trim_age, levels.y);
        }
// sf:end
// sf:TRIM_SHEETS&!PCG_OPENING_TRIM+
        if (pbr_trim) {
            trim_sheet_apply_wall(&s, in.world, n, pbr_fr, dpx, dpy, levels.x, pbr_ob.max.y, pbr_dist);
        }
// sf:end
    }
// sf:LIFT_CAR+
    if (CITY_CLASS != CITY_STREET && CITY_CLASS != CITY_SPECIAL && CITY_CLASS != CITY_GLASS && (m.flags & F_BLEND) == 0u && lift_finish(m) < 0
        && ((m.flags & 524288u) != 0u || ((m.flags & (F_TEXTURED | F_VERTEX_COLOUR)) == 0u && m.layer < 0))) {
        lift_uv0_interior(&s, m, in.world, n);
    }
// sf:end
// sf:INTERIOR_PBR+
    if (LK_INTERIOR_PBR) {
        // (`--interior-pbr`) a round PET or glass bottle or jar (azimuthal curvature or the normal map's
        // ribs) sparkles under the tubes; a flat cooler door or a deli guard (`dn_azim` 0) does not.
        sm_bottle_sparkle = 0.0;
        if ((m.flags & F_GLASS) != 0u && (m.flags & F_BLEND) != 0u) {
            let bump_dev = clamp(1.0 - dot(s.n, n), 0.0, 1.0);
            let curved = smoothstep(0.012, 0.044, dn_azim) + smoothstep(0.004, 0.030, bump_dev);
            let vert_w = 1.0 - smoothstep(0.45, 0.72, abs(s.n.y));
            sm_bottle_sparkle = clamp(curved, 0.0, 1.0) * vert_w;
        }
    }
// sf:end
    // the room behind kit glazing (rooms.wgsl; kit/materials.js: by day
    // the pane's colour mixes to the room's albedo by its share and gives up
    // 70 % of its metalness there, by night the lit room is its emission).
    op_front = dot(n_in, v) >= 0.;
    let room = (m.flags >> 8u) & 7u;
    // the normal the light takes as the surface's own (a `--facade-glass` pane's: its bow and tilt).
    var glass_canyon = false;
    var glass_ng = n;
    if (LK_GLASS) {
    if ((m.flags & F_GLASS) != 0u && room != 0u && kit_object && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {
        let ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
// sf:HYBRID_ROOMS+
        if (OP_ON && look.lx[OP_START].x > 0.) {
            let pane = wi_decode(vec4f(in.color, in.aux.y), in.world, ng_out);
            op_window = wi_address(pane.code, pane.corner, ng_out, objects[in.object].lod_group);
        }
// sf:end
        let pane_row = op_at(in.world, op_window, vec2u(0u), true);
        let op_profile = op_uses_profile(pane_row);
        if (SF_AAA_DETAIL && abs(ng_out.y) >= 0.55) {
            // Horizontal rooftop skylight glazing: weathered dusty wired glass (no clearcoat mirror starburst).
            s.albedo = vec3<f32>(0.050, 0.060, 0.072);
            s.metal = 0.0;
            s.rough = 0.66;
            s.alpha = 1.0;
            m.emissive.w = 0.0;
            rm_emit = vec3<f32>(0.0);
        } else {
// sf:HYBRID_ROOMS+
            let is_tier_a = SF_HYBRID_ROOMS && (objects[in.object].kind & 256u) != 0u;
            if (is_tier_a) {
                // (`--hybrid-rooms`) Tier A blended kit glass (`tier_a_glass_obj` in `blend_pipeline`):
                //   < 44 m: pure physical transparent double-pane glass over the opaque real 3D Tier A room
                //           (automatically picking up Stage 1 `draw-blend-rt` inline `ray_query` when `--glass-rt` is on);
                //   44..56 m: smooth crossfade into matched Tier B `rm_hybrid_room`, raising alpha to 1.0
                //           so culling the 3D Tier A room at 56 m is invisible with zero pop.
                // (`--house-plans`) before a plan's room: not the distance but how much of that room is
                // there (kit.rs `PLAN_PANE_MARK`: 2, and 0 to 255 in the next byte), and no painted
                // curtain over it
                let plan_mark = objects[in.object].far_index_count;
                let plan_pane = (plan_mark & 255u) == 2u;
                // seen from the room: a room one can stand in has the pane's other side too, which keeps
                // and mirrors the same share, of the room now; no painted room lies behind that side
                let from_room = dot(ng_out, v) <= 0.0;
                if (from_room && !((RM_REAL_WIN || op_profile) && plan_pane) && pane_row == 0u) {
                    return vec4<f32>(0.0);
                }
                let cam_dist = length(in.world - frame.cam_pos.xyz);
                // (`--furnished-rooms`) the first set's 3D rooms are not there: the painted one at every distance
                let far_or_unshown = select(select(smoothstep(44.0, 56.0, cam_dist), 1.0, RM_FURNISHED), 1.0 - f32((plan_mark >> 8u) & 255u) / 255.0, plan_pane);
                let tier_b_blend = select(far_or_unshown, 0.0, from_room);
                if (WO_ON) { wo_begin(vec4<f32>(in.color, in.aux.y), in.world, ng_out, v, m.flags, room, objects[in.object].lod_group); } // (`--open-windows`, `--insect-screens`) window_openings.wgsl
// sf:HYBRID_ROOMS&PANE_WEATHER+
                pw_kit(vec4<f32>(in.color, in.aux.y), in.world, ng_out, wd_depth.y, room, objects[in.object].lod_group, in.clip.xy, max(length(dpx), length(dpy)));
                if (WO_ON) { pw_dry(wo_pane.air); } // no water where an open window has no glass
// sf:HYBRID_ROOMS+
                n_light = rm_pane_normal(vec4<f32>(in.color, in.aux.y), in.world, ng_out);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                if (WO_ON) {
                    n_light = wo_normal(n_light, v, ng_out);
                }
                s.n = n_light;
                let tint = mix(vec3<f32>(1.0), m.base.rgb / max(max(m.base.r, max(m.base.g, m.base.b)), 1e-3), FG_GLASS_TINT) * (vec3<f32>(1.0) + vec3<f32>(-0.04, 0.015, 0.045) * fg_pane_var.y);
                let tb_b = u32(round(in.color.z * 255.0));
                let tb_qw = f32(tb_b & 127u);
                let tb_qh = abs(round(in.aux.y * 127.0));
                var tb_frame_ao = 1.0;
                if (tb_qw > 0.5 && tb_qh > 0.5 && tb_qw < 126.5 && tb_qh < 126.5) {
                    let tb_size = vec2<f32>(tb_qw, tb_qh) / 8.0;
                    let tb_loc = in.color.xy * tb_size;
                    let tb_edge = min(min(tb_loc.x, tb_size.x - tb_loc.x), min(tb_loc.y, tb_size.y - tb_loc.y));
                    tb_frame_ao = mix(0.68, 1.0, smoothstep(0.0, 0.08, tb_edge));
                }
                var pane_abs = 0.06 + (1.0 - tb_frame_ao) * 0.34;
                if (RM_PANE_TV) {
                    let tv = f32((m.flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
                    if (tv > 0.0) {
                        pane_abs = clamp((1.0 - clamp(tv, 0.25, 0.94)) * 0.45 + (1.0 - tb_frame_ao) * 0.28, 0.05, 0.58);
                    }
                }
                s.albedo = vec3<f32>(0.0);
                s.metal = 0.0;
                s.rough = clamp(fg_pane_var.x, 0.018, 0.055);
                m.emissive.w = 0.0;
                // Ensure `glass-shop-*` / `glass-shell` Tier A panes also carry F_BLEND for BLEND_GLASS_RT_HOOK & look_light.
                m.flags = m.flags | F_BLEND;
                let tier_a_f0 = select(select(0.082, 0.095, room == 2u), 0.14, m.params.y >= 0.35);
                lk_win_f0 = select(tier_a_f0, max(tier_a_f0, select(0.098, 0.108, room == 2u)), SF_GLASS_RT);
                if (RM_PANE_PHYS && SF_GLASS_RT && rm_pane_clear(m.flags, m.params.y, room)) {
                    // (`--pane-reflectance`) the clear unit's reflectance (rooms.wgsl `rm_pane_igu`)
                    lk_win_f0 = RM_PANE_IGU_F0;
                    lk_pane_clear = true;
                }
                var rw_g = rw_local(rw_glass_kind(m.flags, room, in.aux.y < 0.0), objects[in.object].lod_group, select(-1., 1., op_front) * abs(dot(n_light, v)), in.world, op_window);
                if (WO_ON) { rw_g = wo_glass(rw_g, abs(dot(ng_out, v))); }
                if ((RM_REAL_WIN || op_profile)) {
                    // (`--real-windows`) what this kind of glass keeps, and mirrors (glass_types.rs)
                    pane_abs = clamp(1.0 - rw_g.inside + (1.0 - tb_frame_ao) * 0.28 * (1.0 - wo_pane.air), 0.02, 0.90);
                    lk_win_f0 = rw_g.f0;
                    rw_pane_r = rw_g.refl;
                    lk_pane_clear = false;
// sf:HYBRID_ROOMS&WINDOW_GLASS+
                    wg_dirt = wg_dirt * rw_g.dirt;
// sf:HYBRID_ROOMS+
                }
                s.alpha = mix(pane_abs, 1.0, tier_b_blend);
                rm_emit = vec3<f32>(0.0);
                // (`--window-daylight`) a near home's pane also reads its Tier B window for the curtain,
                // blind or sheer there (`rm_cov_share`), drawn over the real room; no Tier B sash bars
                // while the near room is all there is (the kit's frames are the window's)
                if (tier_b_blend > 0.001 || (RM_WIN_DAYLIGHT && !plan_pane)) {
                    rm_sash_off = RM_WIN_DAYLIGHT && tier_b_blend <= 0.001;
                    rm_ws_active = true;
                    rm_ws_day_rad = vec3<f32>(0.0);
                    rm_ws_f0 = tier_a_f0;
                    let ngl_w = dot(ng_out, look.key_dir.xyz);
                    if (look.sun.y > -0.02 && ngl_w > 0.02 && any(look.key.xyz > vec3<f32>(0.0))) {
                        rm_ws_sun_vis = lk_shadow(in.world, ng_out) * sky_cloud_transmittance(in.world);
                    } else {
                        rm_ws_sun_vis = 0.0;
                    }
                    let r_tb = rm_kit_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, frame.cam_pos.xyz, room, look.rooms_env, look.rooms_work, objects[in.object].lod_group);
                    rm_ws_active = false;
                    rm_sash_off = false;
                    // the Tier B window's weight: the far blend, and near, a home's covering over the room
                    let tb_w = select(tier_b_blend, tier_b_blend + rm_cov_share * (1.0 - tier_b_blend), RM_WIN_DAYLIGHT && rm_ws_home && !plan_pane);
                    s.alpha = mix(pane_abs, 1.0, tb_w);
                    var through = 1.0;
                    if (RM_PANE_TV && !(RM_REAL_WIN || op_profile)) {
                        let tv = f32((m.flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
                        through = select(1.0, min(tv * tv / (RM_PANE_TV_REFERENCE * RM_PANE_TV_REFERENCE), 1.0), tv > 0.0);
                    }
                    if (SF_WINDOW_DEPTH && max(wd_depth.x, wd_depth.y) > 0.01 && tb_w > 0.001) {
                        let wd = wd_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, n_light, v, wd_depth, max(length(dpx), length(dpy)));
                        fr_sun_vis = wd.x;
                        through = through * wd.y;
                    }
                    // (`--window-daylight`) a home's room and covering keep the light the glass lets through
                    let ws_day_gain = select(select(1.0, select(0.55, 0.92, room == 2u), SF_GLASS_RT), 1.0, (RM_REAL_WIN || op_profile) || (RM_WIN_DAYLIGHT && rm_ws_home));
                    var tier_b_rad = (r_tb.night + rm_ws_day_rad * (through * ws_day_gain)) * tint;
                    if ((RM_REAL_WIN || op_profile)) {
                        tier_b_rad = ((r_tb.night - rw_film_rad) * rw_g.inside
                            + rm_ws_day_rad * (through * rw_g.tv * rw_g.inside / rw_tv_used)) * rw_g.tint + rw_film_rad * rw_g.dirt;
                    }
                    if (rm_sash_cov > 0.005) {
                        let sash_w = rm_sash_cov * tier_b_blend;
                        s.albedo = mix(s.albedo, vec3<f32>(0.38, 0.37, 0.35), sash_w);
                        s.rough = mix(s.rough, 0.58, sash_w);
                        lk_win_f0 = mix(lk_win_f0, 0.04, sash_w);
                        rw_pane_r = mix(rw_pane_r, 0.04, sash_w);
                        tier_b_rad = tier_b_rad * (1.0 - sash_w);
                    }
                    rm_sash_cov = 0.0;
                    if (SF_GLASS_RT) {
                        let nv_a = max(dot(n_light, v), 1e-4);
                        let fv_a = glass_schlick(lk_win_f0, nv_a, 4.0);
                        let fv_igu = select(glass_igu(fv_a), rw_pane_r, (RM_REAL_WIN || op_profile));
                        let alpha_est = clamp(mix(s.alpha, 1.0, fv_igu), 0.08, 1.0);
                        rm_emit = tier_b_rad * (tb_w / alpha_est);
                    } else {
                        rm_emit = tier_b_rad * tb_w;
                    }
                }
                if (WO_ON) {
                    if (wo_nothing(s.alpha)) { return vec4<f32>(0.0); }
                    wo_finish(&s, select(ng_out, -ng_out, from_room));
                }
                if (JN_ON && !from_room) {
                    jn_kit(vec4<f32>(in.color, in.aux.y), in.ft, ft_du, ft_dv, in.world, ng_out, v, dpx, dpy, room, in.object);
                    jn_over_room(&s, max(dot(n_light, v), 1e-3));
                }
                glass_canyon = true;
                glass_ng = select(ng_out, -ng_out, from_room);
                hybrid_tier_a_glass = true;
            } else
// sf:end
            {
            if (sl_level() != 0u) {
                wx_window_life_pre(vec4<f32>(in.color, in.aux.y), in.world, ng_out, in.object, room); // stage W5 (`--street-life`, weathering.wgsl): the wall beside, sill plants, a vacant shop
            }
// sf:WINDOW_SUNLIGHT+
            if (SF_WINDOW_SUNLIGHT || SF_GLASS_RT || SF_HYBRID_ROOMS) {
                rm_ws_active = true;
                rm_ws_day_rad = vec3<f32>(0.0);
                rm_ws_f0 = 0.077;
                let ngl_w = dot(ng_out, look.key_dir.xyz);
                if (look.sun.y > -0.02 && ngl_w > 0.02 && any(look.key.xyz > vec3<f32>(0.0))) {
                    rm_ws_sun_vis = lk_shadow(in.world, ng_out) * sky_cloud_transmittance(in.world);
                } else {
                    rm_ws_sun_vis = 0.0;
                }
            }
// sf:end
            if (WO_ON) { wo_begin(vec4<f32>(in.color, in.aux.y), in.world, ng_out, v, m.flags, room, objects[in.object].lod_group); } // (`--open-windows`, `--insect-screens`) window_openings.wgsl
// sf:PANE_WEATHER+
            pw_kit(vec4<f32>(in.color, in.aux.y), in.world, ng_out, wd_depth.y, room, objects[in.object].lod_group, in.clip.xy, max(length(dpx), length(dpy))); // (`--pane-weather`) the rain and the fog on the glass
            if (WO_ON) { pw_dry(wo_pane.air); } // no water where an open window has no glass
// sf:end
            let r = rm_kit_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, frame.cam_pos.xyz, room, look.rooms_env, look.rooms_work, objects[in.object].lod_group); // + the building's group: its shop fronts (stage N2, `--shop-light`)
// sf:WINDOW_SUNLIGHT+
            rm_ws_active = false;
// sf:end
            // By day the room is lit through the pane and seen back through it:
            // its share goes as the glass's Tv squared against the clear unit's
            // (rooms.rs `pane_transmittance`; no Tv bits: as before).
            var through = 1.0;
            if (RM_PANE_TV && !(RM_REAL_WIN || op_profile)) { // (`--no-pane-transmittance` compiles it out)
                let tv = f32((m.flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
                through = select(1.0, min(tv * tv / (RM_PANE_TV_REFERENCE * RM_PANE_TV_REFERENCE), 1.0), tv > 0.0);
            }
            s.albedo = mix(s.albedo, r.day.xyz * through, r.day.w);
            // (`--room-lit-runs`) a dark pane keeps its glass's reflection as the light fades.
            let keep_reflection = select(0.0, look.rooms_env.x, RM_LIT_RUNS);
            s.metal = mix(s.metal, s.metal * 0.3, r.day.w * (1.0 - keep_reflection));
            // A blended pane's room reads at full strength after the blend (1 / opacity, floored at 0.25).
            let transmission = select(1.0, 1.0 / max(0.25, m.base.a), (m.flags & F_BLEND) != 0u);
            rm_emit = r.night * transmission;
// sf:WINDOW_SUNLIGHT+
            var ws_tint = vec3<f32>(1.0);
            var ws_scale = through * transmission;
// sf:end
            if (fg_on() || SF_GLASS_RT || SF_HYBRID_ROOMS) {
                // (`--facade-glass`, `--glass-rt`, `--hybrid-rooms`) the pane as glass is: a dielectric whose two
                // faces each reflect (F0 0.04 each, Schlick: the base layer and the
                // clearcoat layer), never the room's colour as a metal's tint; opaque
                // over its room, which shows through what the faces do not reflect
                // (`r.day.w`, rooms.wgsl), tinted a little by the glass (the kit's
                // glass colour is a blended pane's look, not its transmission); each pane on its own
                // normal (rooms.wgsl `rm_pane_normal`), so its reflection and the
                // sun's glint break pane by pane.
                n_light = rm_pane_normal(vec4<f32>(in.color, in.aux.y), in.world, ng_out);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                if (WO_ON) {
                    n_light = wo_normal(n_light, v, ng_out);
                }
                let tint = mix(vec3<f32>(1.0), m.base.rgb / max(max(m.base.r, max(m.base.g, m.base.b)), 1e-3), FG_GLASS_TINT) * (vec3<f32>(1.0) + vec3<f32>(-0.04, 0.015, 0.045) * fg_pane_var.y);
                s.albedo = r.day.xyz * r.day.w * tint;
                s.metal = 0.0;
                s.rough = fg_pane_var.x;
                s.alpha = 1.0;
                m.emissive.w = 1.0;
                rm_emit = r.night * tint;
                s.n = n_light;
// sf:WINDOW_SUNLIGHT+
                ws_tint = tint;
                ws_scale = through;
// sf:end
            }
            if (SF_WINDOW_DEPTH && max(wd_depth.x, wd_depth.y) > 0.01) {
                // (`--window-depth`) the reveal round the pane (rooms.wgsl `wd_pane`): the sun only through the
                // opening (over the key light, look_light.wgsl `fr_sun_vis`), the sky the room behind keeps, and
                // the reveal in the glass (`wd_refl`, read with the canyon's `cg_apply`)
                let wd = wd_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, n_light, v, wd_depth, max(length(dpx), length(dpy)));
                fr_sun_vis = wd.x;
                s.albedo = s.albedo * wd.y;
// sf:WINDOW_SUNLIGHT+
                ws_scale = ws_scale * wd.y;
// sf:end
            }
// sf:WINDOW_SUNLIGHT+
            if (SF_WINDOW_SUNLIGHT || SF_GLASS_RT || SF_HYBRID_ROOMS) {
                // Pure dielectric double-pane glass: interior radiance transmits via `rm_emit` instead of
                // exterior diffuse `s.albedo`, with a single crisp Fresnel lobe (`lk_win_f0`, no blurry clearcoat).
                // Unlit daytime residential/office rooms sit 2-3 stops darker than the sunlit outdoor sky
                // while retail storefronts (`room == 2u`) keep full interior display clarity.
                // (`--window-daylight`) a home's room and covering keep the light the glass lets through
                let ws_day_gain = select(select(1.0, select(0.55, 0.92, room == 2u), SF_GLASS_RT), 1.0, (RM_REAL_WIN || op_profile) || (RM_WIN_DAYLIGHT && rm_ws_home));
                rm_emit = rm_emit + rm_ws_day_rad * (ws_scale * ws_day_gain * ws_tint);
                s.albedo = vec3<f32>(0.0);
                s.metal = 0.0;
                s.rough = clamp(select(min(s.rough, 0.05), fg_pane_var.x, fg_on() || SF_GLASS_RT || SF_HYBRID_ROOMS), 0.018, select(0.06, 0.055, SF_GLASS_RT || SF_HYBRID_ROOMS));
                m.emissive.w = 0.0;
                let grt_f0 = select(select(0.098, 0.108, room == 2u), 0.175, room == 3u);
                lk_win_f0 = select(rm_ws_f0, max(rm_ws_f0, select(grt_f0, 0.24, m.params.y >= 0.35)), SF_GLASS_RT);
                if (SF_PHOTOREAL && SF_GLASS_RT) {
                    // Physical architectural double-pane IGU Fresnel F0 (0.072..0.118) so head-on
                    // glazing preserves dark tinted interior depth while oblique panes gleam crisply.
                    let pr_f0 = select(select(0.072, 0.080, room == 2u), 0.115, room == 3u);
                    lk_win_f0 = select(pr_f0, 0.145, m.params.y >= 0.35);
                    s.rough = max(s.rough, 0.028);
                }
                if (RM_PANE_PHYS && SF_GLASS_RT && rm_pane_clear(m.flags, m.params.y, room)) {
                    // (`--pane-reflectance`) the clear unit's reflectance (rooms.wgsl `rm_pane_igu`)
                    lk_win_f0 = RM_PANE_IGU_F0;
                    lk_pane_clear = true;
                }
                if ((RM_REAL_WIN || op_profile)) {
                    // (`--real-windows`) the pane as its kind of glass is (glass_types.rs): lit through it,
                    // seen back through it, and mirroring what that glass mirrors
                    var g = rw_local(rw_glass_kind(m.flags, room, in.aux.y < 0.0), objects[in.object].lod_group, select(-1., 1., op_front) * abs(dot(n_light, v)), in.world, op_window);
                    if (WO_ON) { g = wo_glass(g, abs(dot(ng_out, v))); }
                    rm_emit = ((r.night - rw_film_rad) * g.inside
                        + rm_ws_day_rad * (ws_scale * g.tv * g.inside / rw_tv_used)) * g.tint + rw_film_rad * g.dirt;
                    lk_win_f0 = g.f0;
                    rw_pane_r = g.refl;
                    lk_pane_clear = false;
// sf:WINDOW_SUNLIGHT&WINDOW_GLASS+
                    wg_dirt = wg_dirt * g.dirt;
// sf:WINDOW_SUNLIGHT+
                }
            }
// sf:end
            glass_canyon = true;
            glass_ng = ng_out;
            if (wx_level() != 0u || sl_level() != 0u) {
                wx_window(&s, &m, vec4<f32>(in.color, in.aux.y), in.world, ng_out, in.object, room, dpx, dpy); // stage W5: dirty glass (`--grime`); stickers, scratched tags (`--street-life`)
            }
            if (SF_GLASS_RT || SF_HYBRID_ROOMS) {
                // Keep `--grime` dust subtle so weathered panes stay optically glossy dielectric glass
                // instead of matte dust cutouts or rough denoiser noise; opaque stickers/scratches keep scatter.
                let sticker_like = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)) > 0.18;
                if (!sticker_like) {
                    // (`--real-windows`) the pane's dirt is the film's (rooms.wgsl `wg_film_light`), once:
                    // a dust layer here as well veiled every sunlit pane grey-brown
                    s.albedo = min(s.albedo, vec3<f32>(select(0.025, 0.0, (RM_REAL_WIN || op_profile))));
                    s.rough = min(s.rough, 0.055);
                }
                if (rm_sash_cov > 0.005) {
                    let sash_col = vec3<f32>(0.38, 0.37, 0.35);
                    s.albedo = mix(s.albedo, sash_col, rm_sash_cov);
                    s.rough = mix(s.rough, 0.58, rm_sash_cov);
// sf:TAA_POLISH+
                    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u) {
                        let fw_sash = max(length(dpx), length(dpy));
                        s.rough = mix(s.rough, max(s.rough, 0.22), smoothstep(0.06, 0.28, fw_sash) * clamp(rm_sash_cov * 2.0, 0.0, 1.0));
                    }
// sf:end
                    m.emissive.w = mix(m.emissive.w, 0.0, rm_sash_cov);
                    s.n = normalize(mix(s.n, ng_out, rm_sash_cov));
// sf:WINDOW_SUNLIGHT+
                    lk_win_f0 = mix(lk_win_f0, 0.04, rm_sash_cov);
                    rm_emit = rm_emit * (1.0 - rm_sash_cov);
// sf:end
                }
                rm_sash_cov = 0.0;
                if (WO_ON) { wo_finish(&s, ng_out); }
            } else if (SF_AAA_DETAIL && fg_on()) {
                // Prevent weathered dust film from turning residential windows into opaque matte chalk squares
                // (`09_residential_rowhouses`), and shade divided-light wood sash bars as crisp painted trim.
// sf:WINDOW_SUNLIGHT-
                s.albedo = min(s.albedo, vec3<f32>(0.048));
                s.rough = min(s.rough, 0.095);
                m.emissive.w = max(m.emissive.w, 0.86);
// sf:end
// sf:WINDOW_SUNLIGHT+
                s.albedo = min(s.albedo, vec3<f32>(0.06));
                s.rough = min(s.rough, 0.095);
// sf:end
                if (rm_sash_cov > 0.005) {
                    let sash_col = vec3<f32>(0.38, 0.37, 0.35);
                    s.albedo = mix(s.albedo, sash_col, rm_sash_cov);
                    s.rough = mix(s.rough, 0.58, rm_sash_cov);
// sf:TAA_POLISH+
                    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u) {
                        let fw_sash = max(length(dpx), length(dpy));
                        s.rough = mix(s.rough, max(s.rough, 0.22), smoothstep(0.06, 0.28, fw_sash) * clamp(rm_sash_cov * 2.0, 0.0, 1.0));
                    }
// sf:end
                    m.emissive.w = mix(m.emissive.w, 0.0, rm_sash_cov);
                    s.n = normalize(mix(s.n, ng_out, rm_sash_cov));
// sf:WINDOW_SUNLIGHT+
                    if (SF_WINDOW_SUNLIGHT) {
                        lk_win_f0 = mix(lk_win_f0, 0.04, rm_sash_cov);
                        rm_emit = rm_emit * (1.0 - rm_sash_cov);
                    }
// sf:end
                }
                rm_sash_cov = 0.0;
            }
            if (JN_ON) {
                jn_kit(vec4<f32>(in.color, in.aux.y), in.ft, ft_du, ft_dv, in.world, ng_out, v, dpx, dpy, room, in.object);
                jn_shade(&s, &m);
            }
            }
        }
    } else if ((m.flags & F_GLASS) != 0u && (m.flags & F_THIN_GLASS) == 0u && room != 0u
        && (objects[in.object].kind & 255u) == 4u && objects[in.object].lod_role == 1u
        && (!SF_HOUSE || (objects[in.object].kind & 0xfffffe00u) == 0u) && !house_finish
// sf:HYBRID_ROOMS-
        && rm_atlas_active() && (fg_on() || SF_GLASS_RT) && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {
// sf:end
// sf:HYBRID_ROOMS+
        && (rm_atlas_active() || rm_hybrid_active()) && (fg_on() || SF_GLASS_RT || SF_HYBRID_ROOMS) && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {
// sf:end
        // Exterior Blender GLB glazing (`kind == 4u`, `lod_role == LOD_NEAR`, never the playable house):
        // full 3D parallax interior room atlas + physical dielectric double-pane glass + live cloud/canyon reflections.
        var ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
        if (dot(ng_out, v) < 0.0) {
            ng_out = -ng_out;
        }
        if (abs(ng_out.y) < 0.55) {
            let ob_b = objects[in.object];
// sf:WINDOW_SUNLIGHT+
            if (SF_WINDOW_SUNLIGHT || SF_GLASS_RT || SF_HYBRID_ROOMS) {
                rm_ws_active = true;
                rm_ws_day_rad = vec3<f32>(0.0);
                rm_ws_f0 = 0.077;
                let ngl_b = dot(ng_out, look.key_dir.xyz);
                if (look.sun.y > -0.02 && ngl_b > 0.02 && any(look.key.xyz > vec3<f32>(0.0))) {
                    rm_ws_sun_vis = lk_shadow(in.world, ng_out) * sky_cloud_transmittance(in.world);
                } else {
                    rm_ws_sun_vis = 0.0;
                }
            }
// sf:PANE_WEATHER+
            pw_world(in.world, ng_out, room, in.object, in.clip.xy, max(length(dpx), length(dpy)));
// sf:end
            let r = rm_blender_pane(in.world, ng_out, frame.cam_pos.xyz, room, look.rooms_env, look.rooms_work, ob_b.lod_group, ob_b.min, ob_b.max);
// sf:WINDOW_SUNLIGHT+
            rm_ws_active = false;
// sf:end
            if (SF_AAA_DETAIL && rm_reveal_hit) {
                // Ray-marched 3D recessed masonry/bronze window reveal jamb, sill, or head soffit
                s.albedo = rm_reveal_alb;
                s.metal = 0.0;
                s.rough = 0.74;
                s.alpha = 1.0;
                m.emissive.w = 0.0;
                rm_emit = vec3<f32>(0.0);
                n_light = rm_reveal_n;
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                s.n = n_light;
                fr_sun_vis = rm_reveal_sun;
            } else {
                let tint = mix(vec3<f32>(1.0), m.base.rgb / max(max(m.base.r, max(m.base.g, m.base.b)), 1e-3), FG_GLASS_TINT);
                s.albedo = r.day.xyz * r.day.w * tint;
                s.metal = 0.0;
                s.rough = FG_ROUGH;
                s.alpha = 1.0;
                m.emissive.w = 1.0;
                rm_emit = r.night * tint;
// sf:WINDOW_SUNLIGHT+
                if (SF_WINDOW_SUNLIGHT || SF_GLASS_RT || SF_HYBRID_ROOMS) {
                    let rev_s = select(1.0, mix(0.45, 1.0, rm_reveal_sun), SF_AAA_DETAIL);
                    rm_emit = (r.night + rm_ws_day_rad * rev_s) * tint;
                    s.albedo = vec3<f32>(0.0);
                    s.rough = clamp(FG_ROUGH, 0.018, select(0.06, 0.052, SF_GLASS_RT || SF_HYBRID_ROOMS));
                    m.emissive.w = 0.0;
                    let grt_b_f0 = select(select(0.100, 0.115, room == 2u), 0.175, room == 3u);
                    lk_win_f0 = select(rm_ws_f0, max(rm_ws_f0, grt_b_f0), SF_GLASS_RT);
                    if (SF_PHOTOREAL && SF_GLASS_RT) {
                        lk_win_f0 = select(select(0.074, 0.084, room == 2u), 0.115, room == 3u);
                        s.rough = max(s.rough, 0.028);
                    }
                }
// sf:end
                n_light = rm_blender_pane_normal(in.world, ng_out, ob_b.lod_group);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                s.n = n_light;
                if (SF_AAA_DETAIL) {
                    fr_sun_vis = rm_reveal_sun;
                    if (rm_sash_cov > 0.005) {
                        let sash_col = vec3<f32>(0.38, 0.37, 0.35);
                        s.albedo = mix(s.albedo, sash_col, rm_sash_cov);
                        s.rough = mix(s.rough, 0.58, rm_sash_cov);
                        m.emissive.w = mix(m.emissive.w, 0.0, rm_sash_cov);
                        s.n = normalize(mix(s.n, ng_out, rm_sash_cov));
// sf:WINDOW_SUNLIGHT+
                        if (SF_WINDOW_SUNLIGHT || SF_GLASS_RT) {
                            lk_win_f0 = mix(lk_win_f0, 0.04, rm_sash_cov);
                            rm_emit = rm_emit * (1.0 - rm_sash_cov);
                        }
// sf:end
                    }
                    rm_sash_cov = 0.0;
                }
                if (JN_ON) {
                    jn_authored(in.world, ng_out, v, dpx, dpy, ob_b.min.y);
                    jn_shade(&s, &m);
                }
                glass_canyon = true;
                glass_ng = ng_out;
            }
        } else if (SF_AAA_DETAIL) {
            // Horizontal Blender GLB roof skylight/lightwell glass: dusty matte-charcoal skylight glazing (no clearcoat starburst).
            s.albedo = vec3<f32>(0.050, 0.060, 0.072);
            s.metal = 0.0;
            s.rough = 0.66;
            s.alpha = 1.0;
            m.emissive.w = 0.0;
            rm_emit = vec3<f32>(0.0);
        }
    } else if ((fg_on() || SF_GLASS_RT) && (m.flags & F_GLASS) != 0u && room != 0u && !kit_object && (objects[in.object].kind & 255u) == 4u && (m.flags & F_THIN_GLASS) == 0u && (!SF_HOUSE || (objects[in.object].kind & 0xfffffe00u) == 0u) && !house_finish && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {
        let ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
        n_light = rm_authored_glass(&s, &m, in.world, ng_out, v, in.object, room, max(length(dpx), length(dpy)));
        glass_canyon = (m.flags & F_BLEND) == 0u && m.params.y < 0.35;
        glass_ng = ng_out;
    } else if ((SF_GLASS_RT || SF_OPTICS_PBR) && (m.flags & F_GLASS) != 0u && (!SF_HOUSE || (objects[in.object].kind & 0xfffffe00u) == 0u) && !house_finish && frame.copy_step.z < 0.5) {
        // (`--glass-rt` / `--optics-pbr`) Exterior glazing without a room tag (podium/lobby panes,
        // doors, canopies, landmarks, bridges/structures with `F_GLASS` & `room == 0`).
        let okind = objects[in.object].kind & 255u;
        let is_arch_glass = okind == 4u || okind == 5u || okind == 9u || okind == 10u || (SF_OPTICS_PBR && (okind == 11u || okind == 12u));
        if (is_arch_glass) {
            var ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
            if (dot(ng_out, v) < 0.0) {
                ng_out = -ng_out;
            }
            let is_lam_blue = SF_OPTICS_PBR
                && (m.flags & F_BLEND) != 0u
                && (m.flags & F_THIN_GLASS) == 0u
                && (okind == 9u || okind == 10u || okind == 11u || okind == 12u)
                && s.albedo.b > max(s.albedo.r, s.albedo.g) * 1.12
                && s.rough < 0.45;
            if (is_lam_blue) {
                // Architectural dark-tinted laminated float glass (Fillmore Bridge Mildred Howard
                // 3-band smoked slate-navy / muted steel-teal / cool smoked glass walls & canopy):
                // planar normals, 4K `CC0_L_FILLMORE_GLASS` ceramic-frit roughness/micro-normal
                // modulation (no synthetic blue saturation boost), physical float-glass F0 = 0.04.
                n_light = ng_out;
                s.rough = clamp(min(s.rough, 0.045), 0.028, 0.045);
                s.metal = 0.0;
                m.emissive.w = 0.0;
// sf:OPTICS_PBR+
                let is_canopy_g = abs(ng_out.y) >= 0.55;
                let inv_b_g = 1.0 / max(s.albedo.b, 1e-4);
                let rb_g = s.albedo.r * inv_b_g;
                let gb_g = s.albedo.g * inv_b_g;
                let is_bot_cobalt = !is_canopy_g && gb_g < 0.44;
                let is_mid_cerulean = !is_canopy_g && !is_bot_cobalt && rb_g < 0.24;
                // Real-world architectural 3-band laminated glass tints calibrated to KartaView 03
                // & Wikimedia Photos 01/11: cool deep steel-sapphire bottom, muted cerulean middle,
                // airy smoked ice-slate top, and visibly frosted translucent sea-slate canopy roof
                // (never neon cyan, never colourless clear glass, and zero fake night self-glow).
                var band_tint = s.albedo;
                var band_alpha = clamp(s.alpha, 0.30, 0.56);
                if (is_canopy_g) {
                    band_tint = mix(s.albedo, vec3<f32>(0.105, 0.155, 0.168), 0.65);
                    band_alpha = 0.54;
                } else if (is_bot_cobalt) {
                    band_tint = mix(s.albedo, vec3<f32>(0.012, 0.044, 0.118), 0.62);
                    band_alpha = 0.56;
                } else if (is_mid_cerulean) {
                    band_tint = mix(s.albedo, vec3<f32>(0.018, 0.088, 0.165), 0.62);
                    band_alpha = 0.45;
                } else {
                    band_tint = mix(s.albedo, vec3<f32>(0.042, 0.112, 0.172), 0.62);
                    band_alpha = 0.35;
                }
                s.albedo = band_tint;
                s.alpha = band_alpha;
                if (is_canopy_g) {
                    s.rough = 0.22;
                }
                if (CC0_L_FILLMORE_GLASS != 0xFFFFFFFFu && cc0_on(CC0_RUN_WALLS)) {
                    let la_fg = i32(CC0_L_FILLMORE_GLASS);
                    let ob_g = objects[in.object];
                    // Left-to-right viewer-aligned horizontal tangent along wall (`cross(+Y, ng_out)`).
                    let tx_raw = vec3<f32>(ng_out.z, 0.0, -ng_out.x);
                    let tx_g = select(vec3<f32>(1.0, 0.0, 0.0), normalize(tx_raw), dot(tx_raw, tx_raw) > 1e-4);
                    let ty_g = select(vec3<f32>(0.0, 1.0, 0.0), normalize(cross(ng_out, tx_g)), is_canopy_g);
                    let rel_g = in.world - ob_g.min;
                    let u_fg = dot(rel_g, tx_g) / 10.4;
                    let ob_h_g = max(ob_g.max.y - ob_g.min.y, 1.8);
                    var v_fg: f32;
                    var gx_fg: vec2<f32>;
                    var gy_fg: vec2<f32>;
                    if (is_canopy_g) {
                        v_fg = 0.055 + clamp(abs(dot(rel_g, ty_g)) / 3.6, 0.0, 1.0) * 0.24;
                        gx_fg = vec2<f32>(dot(dpx, tx_g) / 10.4, dot(dpx, ty_g) * (0.24 / 3.6));
                        gy_fg = vec2<f32>(dot(dpy, tx_g) / 10.4, dot(dpy, ty_g) * (0.24 / 3.6));
                    } else {
                        let v_norm = clamp((ob_g.max.y - in.world.y) / ob_h_g, 0.0, 1.0);
                        // Clamp strictly inside each band's clear interior so baked horizontal texture
                        // mullions never double-line against our 3D steel framing.
                        let v_lo = select(select(0.045, 0.365, is_mid_cerulean), 0.695, is_bot_cobalt);
                        let v_hi = select(select(0.305, 0.635, is_mid_cerulean), 0.965, is_bot_cobalt);
                        v_fg = clamp(v_norm, v_lo, v_hi);
                        gx_fg = vec2<f32>(dot(dpx, tx_g) / 10.4, -dpx.y / ob_h_g);
                        gy_fg = vec2<f32>(dot(dpy, tx_g) / 10.4, -dpy.y / ob_h_g);
                    }
                    let t_fg = cc0_tap(vec2<f32>(u_fg, v_fg), gx_fg, gy_fg, la_fg);
                    // Suppress the texture's thin metallic mullion grid (`t_fg.metal > 0.05`) so 3D
                    // stanchions & spider clamps stand clean without misaligned dark stripes.
                    let seam_fg = smoothstep(0.04, 0.24, t_fg.metal);
                    let tex_alb = mix(t_fg.alb.rgb, band_tint, seam_fg);
                    let tex_r = mix(t_fg.rough, 0.05, seam_fg);
                    let tex_n = t_fg.n * (1.0 - seam_fg);
                    let raw_frost = smoothstep(0.095, 0.185, tex_r);
                    let frost_k = select(raw_frost, mix(0.55, 0.92, raw_frost), is_canopy_g);
                    // Extract restrained luminance patina & neutral ceramic-frit etching contrast from
                    // the 4K map without injecting bright cyan paint into clear float glass.
                    let tex_luma = lk_luma(tex_alb);
                    let patina = mix(0.84, 1.16, clamp(tex_luma * 2.2, 0.0, 1.0));
                    let frit_col = select(vec3<f32>(0.095, 0.125, 0.155), vec3<f32>(0.145, 0.195, 0.205), is_canopy_g);
                    s.albedo = mix(band_tint * patina, frit_col, frost_k * select(0.30, 0.42, is_canopy_g));
                    s.rough = select(mix(0.032, 0.19, frost_k), mix(0.16, 0.28, frost_k), is_canopy_g);
                    s.alpha = clamp(band_alpha + 0.08 * frost_k, 0.28, 0.64);
                    s.ao = mix(s.ao, clamp(mix(t_fg.ao, 1.0, seam_fg), 0.78, 1.0), 0.55);
                    let n_etched = normalize(ng_out + (tx_g * tex_n.x + ty_g * tex_n.y) * 0.15);
                    n_light = select(ng_out, n_etched, dot(n_etched, v) > 0.02);
                }
// sf:end
                s.n = n_light;
// sf:WINDOW_SUNLIGHT+
                lk_win_f0 = 0.04;
// sf:end
                lk_laminated_glass = true;
            } else if (abs(ng_out.y) < 0.72 && s.rough < 0.35) {
                n_light = rm_blender_pane_normal(in.world, ng_out, objects[in.object].lod_group);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                s.n = n_light;
                s.rough = clamp(min(s.rough, 0.048), 0.018, 0.048);
                m.emissive.w = 0.0;
// sf:WINDOW_SUNLIGHT+
                if (SF_OPTICS_PBR) {
                    // Physical architectural float-glass Fresnel (F0 = 0.04 -> two-interface ~7.7%
                    // on transparent landmark/structure glass; restrained 0.074..0.120 on opaque coated glass)
                    // replacing the legacy 0.22 chrome-mirror override on landmarks.
                    let base_f0 = select(0.074, 0.120, m.params.y >= 0.35);
                    lk_win_f0 = select(base_f0, 0.04, (m.flags & F_BLEND) != 0u && (okind == 9u || okind == 10u || okind == 11u || okind == 12u));
                } else {
                    lk_win_f0 = select(0.115, 0.22, m.params.y >= 0.35 || okind == 9u || okind == 10u);
                }
                if (SF_PHOTOREAL) {
                    // Architectural IGU lobby/podium glazing (card3): dark realistic head-on glass
                    // with restrained Fresnel reflections instead of 22% chrome mirror opacity.
                    lk_win_f0 = select(0.074, 0.120, m.params.y >= 0.35);
                    s.rough = clamp(max(s.rough, 0.032), 0.028, 0.056);
                }
// sf:end
                if ((m.flags & F_BLEND) == 0u) {
                    s.metal = 0.0;
                    s.albedo = min(s.albedo, vec3<f32>(0.025));
                }
            }
        }
    }
    }
// sf:PANE_WEATHER+
    // (`--pane-weather`, pane_weather.wgsl) what the rain and the condensation do to the finished pane
    if (LK_GLASS && (m.flags & (F_GLASS | F_THIN_GLASS)) == F_GLASS && frame.copy_step.z < 0.5 && pw_takes(objects[in.object].kind) && !house_finish) {
        pw_finish(&s, m.flags, in.world, select(face, normalize(n_in), dot(n_in, n_in) > 0.25), v, n_light, room, in.object, in.clip.xy, max(length(dpx), length(dpy)));
    }
// sf:end
    if (LK_GLASS && glass_canyon && SF_CANYON_GLASS && !SF_GLASS_RT && cg_on()) {
        // (`--canyon-glass`) the street canyon the pane reflects (rooms.wgsl `cg_canyon`; look_light.wgsl reads it)
        cg_canyon(in.world, glass_ng, reflect(-v, n_light), distance(frame.cam_pos.xyz, in.world));
    }
    // facade clutter (`--facade-clutter`): a lit sign face carries a glow code in the normal's w
    // byte (eo-kit clutter.rs, kit.rs), a lettered one (stage S1) its code; none on any other kit
    // surface, so nothing runs without it. One shop lookup a fragment (`fc_lit`).
    var fc = FcGlow();
    var fc_on = false;
    if (SF_FACADE_CLUTTER && kit_object && (m.flags & F_GLASS) == 0u && in.aux.y > 0.5 && (fa_run() & 256u) == 0u) {
        fc = fc_glow(s.albedo, in.aux.y, in.world, in.normal);
        fc_on = true;
// sf:AGED_SIGNS+
        if (SF_AGED_SIGNS) {
            // Subtle coastal grime roughness & tangent-space surface relief on fascia/blade sign faces.
            let sh_s = fract(sin(dot(floor(in.world.xz * 0.5), vec2<f32>(127.1, 311.7))) * 43758.5453);
            let d_s = st_noise(vec2<f32>((in.world.x + in.world.z) * 5.2 + sh_s * 9.0, in.world.y * 1.9));
            s.rough = clamp(mix(s.rough, mix(0.24, 0.66, smoothstep(0.32, 0.82, d_s)), 0.55), 0.18, 0.90);
            let keep_s = 1.0 - smoothstep(0.015, 0.14, max(length(dpx), length(dpy)));
            let ts_x = vec3<f32>(-s.n.z, 0.0, s.n.x);
            if (keep_s > 0.01 && dot(ts_x, ts_x) > 1e-4) {
                let gx_s = st_noise(vec2<f32>((in.world.x + in.world.z) * 14.0 + 0.25, in.world.y * 4.5)) - st_noise(vec2<f32>((in.world.x + in.world.z) * 14.0, in.world.y * 4.5));
                let gy_s = st_noise(vec2<f32>((in.world.x + in.world.z) * 14.0, in.world.y * 4.5 + 0.25)) - st_noise(vec2<f32>((in.world.x + in.world.z) * 14.0, in.world.y * 4.5));
                s.n = normalize(s.n + (normalize(ts_x) * gx_s + vec3<f32>(0.0, 1.0, 0.0) * gy_s) * (0.14 * keep_s));
            }
        }
// sf:end
    }
    if (sgn_on) {
        fc = sgn_sign(&s, sgn, in.ft * SGN_UV_SPAN + SGN_UV_MIN, ft_du * SGN_UV_SPAN, ft_dv * SGN_UV_SPAN, in.world, in.normal, dpx, dpy, objects[in.object].lod_group);
        fc_on = sgn.mode != 0u;
    }
    if (fc_on && SS_SIGNS_LIT) {
        rm_emit = rm_emit + fc.emit * (SS_CD_PER_GAIN * skyu.bloom_w2.z) * fc_lit(fc.q, fc.n, fc.roll) * (1.0 - look.sources.x);
    } else if (fc_on) {
        rm_emit = rm_emit + fc.emit * fc_lit(fc.q, fc.n, fc.roll) * select(1.0, FC_CINE_SIGN_GAIN, SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC)) * lk_practical_gain() * (1.0 - look.sources.x); // (`--night-photometry`: the signs' gain)
    }
// sf:GARAGE_LIGHTS+
    // (`--garage-lights`) a garage luminaire's lens (code `GL_CODE` in the normal's w byte,
    // garage_lights.rs): lit at all hours, at its lens's luminance in this frame's units
    if (kit_object && abs(in.aux.y * 127.0 - GL_CODE) < 0.5) {
        let gl_lens_boost = select(1.0, mix(1.85, 1.45, 1.0 - smoothstep(0.15, 0.85, skyu.night.x)), SF_REF_LOOKDEV);
        rm_emit = rm_emit + GL_RGB * (GL_LENS_NIT * gl_units() * gl_lens_boost);
    }
// sf:end
    if (house_bit(objects[in.object].kind, GRAVEL_BIT)) {
        // Granitic fines and larger chips share one world-space surface across
        // the authored bed and the site mesh. Fade subpixel grain at distance.
        let uv = in.world.xz;
        let footprint = max(length(dpx),length(dpy));
        let chips = st_noise(uv*28.0);
        let grain = st_noise(uv*129.0);
        let chip_detail = 1.0-smoothstep(0.012,0.066,footprint);
        let grain_detail = 1.0-smoothstep(0.002,0.014,footprint);
        s.albedo *= 0.93 + 0.23*(st_noise(uv*1.8)-0.5)
                   + 0.47*(chips-0.5)*chip_detail + 0.53*(grain-0.5)*grain_detail;
        let gradient = vec2<f32>(st_noise(uv*28.0+vec2<f32>(0.26,0.0))-chips,
                                 st_noise(uv*28.0+vec2<f32>(0.0,0.26))-chips);
        s.n = normalize(n-vec3<f32>(gradient.x,0.0,gradient.y)*chip_detail*0.58);
        s.rough = 0.95;
    }
    // (splash and runoff are outdoors: none on a room's plaster under `--rooms-by-traced-light`)
    if (house_bit(objects[in.object].kind, LIMEWASH_BIT) && !(HS_ROOM_TRACED && ivf_room())) {
        let exposure = clamp((in.color.b * 255.0 - 3.0) / 55.0, 0.0, 1.0);
        if (!TRUE_SOURCES && house_bit(objects[in.object].kind, COURTYARD_BOUNCE_BIT)) {
            let stain = exposure * st_noise(in.world.xy*5.5);
            s.albedo *= mix(vec3<f32>(1.),vec3<f32>(.45,.35,.22),stain);
        } else {
            s.albedo *= mix(vec3<f32>(1.0), vec3<f32>(0.79, 0.75, 0.70), exposure);
        }
    }
    let cut_cotton = house_bit(objects[in.object].kind, CUT_COTTON_BIT);
    let local_scan = cut_cotton || house_bit(objects[in.object].kind, DOOR_SCAN_BIT | LOCAL_UV_SCAN_BIT);
    var bedroom_point = vec3<f32>(0.);
    if (house_bit(objects[in.object].kind, BEDROOM_LIGHT_BIT) && vo_house_z(in) > .5) {
        bedroom_point = (look.enclosure_frame * vec4<f32>(in.world + .025*n,1.)).xyz;
        measured_room = bedroom_point.y > 10./3. && bedroom_point.y < 20./3.;
    }
    var measured_floor = false;
    var floor_light: DiningLight;
    if (house_bit(objects[in.object].kind, DINING_FLOOR_LIGHT_BIT) && n.y > .7) {
        let parcel = (look.enclosure_frame * vec4<f32>(in.world,1.)).xyz;
        measured_floor = abs(parcel.y) < .04;
        if (measured_floor) { floor_light = dining_floor_light(parcel.xz,in.world); }
    }
    let table_board = house_bit(objects[in.object].kind, TABLE_BOARD_BIT);
    let oak_finish = house_bit(objects[in.object].kind, OAK_FINISH_BIT);
    let joinery = table_board && look.table_light[1].w > 0.;
    let floor_scan = table_board || local_scan || house_bit(objects[in.object].kind, FLOOR_SCAN_BIT);
    if (floor_scan && (local_scan || table_board || abs(n.y) > 0.7)) {
        var layer = select(i32(textureNumLayers(kit_albedo)) - 2, m.layer, local_scan);
        var uv = in.ft;
        var uv_dx = scan_dx;
        var uv_dy = scan_dy;
        let waxed = house_bit(objects[in.object].kind, WAXED_BOARD_BIT);
        let floor_survey = house_bit(objects[in.object].kind, FLOOR_REFLECTION_BIT) && abs((look.enclosure_frame*vec4<f32>(in.world,1.)).y)<.04;
        if (floor_survey && house_bit(objects[in.object].kind, FITTED_FLOOR_BIT)) {
            // The final fitted layer precedes floor, yard, street and kitchen probes and the common boards.
            layer = i32(textureNumLayers(kit_albedo)) - 6;
        }
        let honey_floor = !local_scan && !table_board && n.y > 0.7;
        if (waxed && !floor_survey) {
            let board = in.ft.x / .18;
            let row = (u32(max(0.,floor(board))) * 5u + in.material) % 8u;
            let grain = select(1.,-1.,(row & 1u) != 0u);
            uv = vec2<f32>(grain*in.ft.y*.5 + fract(f32(row)*.618034),
                           (f32(row)+.07+.86*fract(board))/8.);
            // Derivatives of the continuous wood grain within a single plank.
            uv_dx = vec2<f32>(grain*.5*scan_dx.y, .86/(.18*8.)*scan_dx.x);
            uv_dy = vec2<f32>(grain*.5*scan_dy.y, .86/(.18*8.)*scan_dy.x);
        }
// sf:MIP_BIAS-
        s.albedo = textureSampleGrad(kit_albedo, kit_sampler, uv, layer, uv_dx, uv_dy).rgb * select(vec3<f32>(1.0), m.base.rgb, local_scan);
        s.rough = textureSampleGrad(kit_orm, kit_sampler, uv, layer, uv_dx, uv_dy).g;
        let bump = textureSampleGrad(kit_normal, kit_sampler, uv, layer, uv_dx, uv_dy).xyz * 2.0 - 1.0;
// sf:end
// sf:MIP_BIAS+
        let gs_u = taau_grad_scale();
        s.albedo = textureSampleGrad(kit_albedo, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).rgb * select(vec3<f32>(1.0), m.base.rgb, local_scan);
        s.rough = textureSampleGrad(kit_orm, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).g;
        let bump = textureSampleGrad(kit_normal, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).xyz * 2.0 - 1.0;
// sf:end
        if (honey_floor) {
            // Oiled oak is honey to mid brown: a board that reads near black is brought up to it.
            let y = max(dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02);
            let lift = clamp(0.16 / y, 1.0, 2.6);
            s.albedo = s.albedo * lift * mix(vec3<f32>(1.0), vec3<f32>(1.18, 0.98, 0.72), clamp(lift - 1.0, 0.0, 1.0));
        }
        let relief = select(select(1.0, m.params.z, local_scan), select(0.28,look.oak_finish[1].x,oak_finish), table_board);
// sf:CONTINUOUS_SURFACES+
        s.n = uv_relief(n, cc0_drx, cc0_dry, uv_dx, uv_dy, bump, relief);
// sf:CONTINUOUS_SURFACES-
        let det = uv_dx.x * uv_dy.y - uv_dy.x * uv_dx.y;
        if (abs(det) > 1e-10) {
            let along = normalize((dpx * uv_dy.y - dpy * uv_dx.y) * sign(det));
            let across = normalize((dpy * uv_dx.x - dpx * uv_dy.x) * sign(det));
            s.n = normalize(n * bump.z + relief * (along * bump.x - across * bump.y));
        }
// sf:end
        if (cut_cotton) {
            // Specular IOR Level .18 in the source cotton material.
            dielectric_scale = .36;
        }
        if (waxed) {
            if (measured_room) {
                // The oiled upper boards have their own stain and roughness in Blender.
                s.albedo *= vec3<f32>(.70,.48,.32);
                s.rough = clamp(.75 * s.rough + .27, .03, 1.);
                dielectric_scale = .48;
            }
            s.env = ENV_INTERIOR_FLOOR;
            if (floor_survey) {
                let plan = (look.enclosure_frame*vec4<f32>(in.world,1.)).xz;
                room_radiance = floor_reflected_room(plan,in.world,reflect(-v,s.n));
            } else {
                room_radiance = board_reflection(in.ft,scan_dx,scan_dy,dpx,dpy,
                    reflect(-v,s.n),s.rough,select(board_ambient(in.color.rg*in.color.rg),floor_light.diffuse,measured_floor),0.);
            }
        } else if (table_board) {
            let frame_pos = (look.enclosure_frame * vec4<f32>(in.world,1.)).xyz;
            let wood_axis = normalize((vec4<f32>(1.,0.,0.,0.) * look.enclosure_frame).xyz);
            let cut_face = abs(dot(select(n,face,joinery),wood_axis)) > .86;
            if (joinery && cut_face) {
                let lo = look.table_light[0];
                let hi = look.table_light[1];
                let side = select(0.,48.,frame_pos.x > (lo.x+hi.x)*.5);
                let size = vec2<f32>(504./(hi.z-lo.z),40./hi.w);
                let cut = (frame_pos.zy-vec2<f32>(lo.z,lo.w-hi.w))*size;
                let uv = (vec2<f32>(4.,420.+side)+cut)/512.;
                let dx = (look.enclosure_frame*vec4<f32>(dpx,0.)).zy*size;
                let dy = (look.enclosure_frame*vec4<f32>(dpy,0.)).zy*size;
                let lod = clamp(log2(max(1.,max(length(dx),length(dy)))),0.,2.);
                let encoded = textureSampleLevel(kit_orm,kit_sampler,uv,layer,lod).rba;
                s.albedo = encoded*encoded;
                s.rough = .55;
                s.n = n;
            } else if (cut_face) {
                // The saw cut runs across the growth rings, perpendicular to the long grain.
                let cut = frame_pos.zy;
                let rings = sin(length(cut - floor(cut/.32)*.32) * 850. + 2.35*st_noise(cut*45.));
                let resolved_rings = 1.-smoothstep(.002,.011,max(length(dpx),length(dpy)));
                s.albedo = m.base.rgb * (.745 + .175*rings*resolved_rings);
                s.rough = .55;
                s.n = n;
            } else {
                s.albedo *= mix(vec3<f32>(1.),vec3<f32>(.54,.37,.24),.64);
                // Wax fills the open pores of the planed table. Keep the roughness
                // scan, with a broader reflection than the floor varnish.
                if (!oak_finish) { s.rough = clamp(.31 + .43*s.rough, .36, .67); }
                if (n.y > .64) {
                    let local_dx = (look.enclosure_frame * vec4<f32>(dpx,0.)).xz;
                    let local_dy = (look.enclosure_frame * vec4<f32>(dpy,0.)).xz;
                    s.env = ENV_INTERIOR_FLOOR;
                    if (oak_finish) {
                        oak_reflections(frame_pos,in.world,v,s.n,n,house_bit(objects[in.object].kind, TABLE_LIGHT_BIT));
                    } else {
                        room_radiance = board_reflection(frame_pos.xz,local_dx,local_dy,dpx,dpy,
                            reflect(-v,s.n),s.rough,select(board_ambient(in.color.rg*in.color.rg),vo_table_fixture(in).rgb,joinery),frame_pos.y);
                    }
                }
            }
        }
    } else if (house_finish && !floor_scan && in.color.b > 0.5) {
        // Longitudinal oak fibres curve around growth rings. Filter the finer
        // pores out as their spacing approaches a screen pixel.
        let uv = select(vec2<f32>(in.ft.x + in.ft.y, in.world.y), in.ft, abs(n.y) > 0.62);
        let flow = st_noise(uv * vec2<f32>(6.0, 1.7));
        let fibres = st_noise(vec2<f32>(uv.x * 310.0 + flow * 9.0, uv.y * 2.8));
        let rings = sin(uv.x * 198.0 + 10.0 * flow + 2.0 * sin(uv.y * 1.5));
        let detail = 1.0 - smoothstep(0.002, 0.019, max(length(dpx), length(dpy)));
        s.albedo *= 0.95 + 0.29 * (flow - 0.5) + detail * (0.052 * rings + 0.18 * (fibres - 0.5));
        s.rough = clamp(s.rough + 0.12 * (fibres - 0.5) * detail, 0.18, 0.9);
    }
    if (house_finish && !floor_scan && in.color.b > 0.30 && in.color.b < 0.49) {
        let plane = select(select(in.world.zy, in.world.xy, abs(n.z) > abs(n.x)), in.world.xz, abs(n.y) > 0.7);
        s.albedo *= 0.97 + 0.057 * st_noise(plane * 2.8) + 0.025 * st_noise(plane * 62.0);
    }
// sf:SOURCE_LIGHTING-
    if (!TRUE_SOURCES && house_bit(objects[in.object].kind, COURTYARD_BOUNCE_BIT)) {
        let upward = max(0.,n.y);
        let fill = (.033 + .039 * upward) * s.ao;
        rm_emit += s.albedo * fill * (look.hemi_sky.rgb + look.key.rgb*max(look.key_dir.y,0.));
    }
// sf:end
    if (SF_HOUSE && measured_floor) {
        // Furniture occlusion is already resolved on the neutral floor receiver.
        room_enclosure = 1.;
        measured_room = true;
        room_diffuse = floor_light.diffuse;
        if (!(HS_ROOM_TRACED && ivf_room())) { rm_emit += pendant_gloss(floor_light.direct,in.world,s.n,v,s.rough); }
    } else if (interior_transfer && (m.flags & F_GLASS) == 0u) {
        // Transfer is sampled at build time against the actual windows, furniture
        // and luminaire. Window light follows the current sky; the pendant stays warm.
        // Near-field visibility is baked against each seat, post and rug in the room.
        // Under the rays it goes: a floor's and a wall's few vertices sit inside the walls (a black
        // floor) and leave soft dark blots between them.
        let by_rays = HS_ROOM_TRACED && ivf_room();
        s.ao *= select(clamp((in.aux.y * 127.0 - 65.0) / 62.0, 0.0, 1.0), 1.0, by_rays);
        let transfer = in.color.rg * in.color.rg;
        // Window and fixture transfer already include a diffuse bounce. Weight
        // the outdoor field by the room's sky visibility instead of adding it twice.
        room_enclosure = min(vo_house_z(in),1.);
        room_daylight = transfer.x;
        var downstairs = false;
        let room_kind = objects[in.object].kind;
        if (house_bit(room_kind, DOWNSTAIRS_LIGHT_BIT | TABLE_LIGHT_BIT) && vo_house_z(in) > .5) {
            let room_point = (look.enclosure_frame * vec4<f32>(in.world + .025*n,1.)).xyz;
            var top = false;
            var table = false;
            var lamps: DiningLight;
            if (house_bit(room_kind, TABLE_LIGHT_BIT)) {
                let local = (look.enclosure_frame * vec4<f32>(in.world,1.)).xyz;
                top = table_board && n.y>.85 && abs(local.y-look.table_light[0].w)<.004;
                table = top || vo_house_z(in) > 1.5;
                if (table) {
                    var measured = select(vo_table_reverse(in),vo_table_fixture(in),dot(in.normal,v)>=0.);
                    var beam = measured.a * max(0.,normalize(look.dining_lamp.xyz-in.world).y);
                    if (top) {
                        measured = oak_incident(local);
                        beam = measured.a;
                    }
                    lamps.diffuse = measured.rgb;
                    lamps.direct = hs_lamp(look.table_light[2].rgb * (beam/look.table_light[2].r));
                    if (!(HS_ROOM_TRACED && ivf_room())) { rm_emit += pendant_gloss(lamps.direct,in.world,s.n,v,s.rough); }
                    if (oak_coated) { oak_pendant = lamps.direct; }
                }
            }
            downstairs = (table || house_bit(room_kind, DOWNSTAIRS_LIGHT_BIT))
                       && room_point.y >= 0. && room_point.y < 10./3.;
            if (downstairs) {
                measured_room = true;
                // The surface bake already includes the contact shadow. Apply
                // near-field occlusion only to the coarse daylight component.
                surface_fixture = hs_lamp(lamps.diffuse);
                if (table && oak_coated && (!joinery || top)) {
                    // Both surveys contain the real contact shadows from the bowl and book.
                    surface_fixture += oak_daylight;
                } else {
                    room_diffuse = room_irradiance(room_point,s.n,in.world,true,table);
                }
            }
        }
        if (SF_HOUSE && vo_house_z(in) > .5 && !measured_room && !by_rays) {
            rm_emit += s.albedo * (1.-s.metal) * floor_daylight(in.world, s.n) / PI;
        }
        let window = select(0.76, 0.0, by_rays) * transfer.x * (look.hemi_sky.rgb + look.key.rgb * max(look.key_dir.y, 0.0));
        let pendant = select(1.0, 0.0, by_rays) * transfer.y * (1.-porch_field.z) * hs_lamp(vec3<f32>(1.55, 1.05, 0.56));
        if (SF_HOUSE && measured_room) {
            // Direct sunlight still comes from the current cascaded shadow map.
            if (!downstairs) {
                room_diffuse = room_irradiance(bedroom_point,s.n,in.world,false,false);
                rm_emit += s.albedo * (1.0 - s.metal) * pendant;
            }
        } else {
            rm_emit += s.albedo * (1.0 - s.metal) * (window + pendant);
        }
    }
    var wall_pigment = vec4<f32>(0.);
    if (house_bit(objects[in.object].kind, WALL_DAYLIGHT_BIT)) {
        let parcel = (look.enclosure_frame*vec4<f32>(in.world,1.)).xyz;
        let local_n = normalize((look.enclosure_frame*vec4<f32>(n,0.)).xyz);
        let chart = wall_chart(parcel,local_n);
        if (chart.z >= 0. && look.wall_sample.x > 0.) {
            measured_wall = smoothstep(0.,.20,look.key_dir.y)*(1.-skyu.night.z);
            measured_front = measured_wall;
            front_ambient = LK_PI*measured_wall_light(chart);
            let origin = 128.*vec2<f32>(chart.z%4.,floor(chart.z/4.));
            let uv = (origin+clamp(128.*chart.xy,vec2<f32>(.5),vec2<f32>(127.5)))/512.;
            wall_pigment = textureSampleLevel(kit_albedo,kit_sampler,uv,i32(look.wall_sample.x),0.);
            // The wall field already includes diffuse sky, practicals and sun bounce.
            rm_emit *= 1.-measured_wall;
        }
        if porch_field.z > 0. {
            let porch = porch_chart(parcel, local_n);
            if porch.z >= 0. {
                // The closed-leaf bake includes its indirect bounce and shadow.
                // As it opens the independent area-light field handles its live shadow.
                porch_measured = porch_field.z*(1.-smoothstep(0.,.18,abs(look.porch_light[6].w)));
                let weight = mix(measured_front,1.,porch_measured);
                if weight > 0. {
                    front_ambient = mix(front_ambient*measured_front,LK_PI*porch_surface_light(porch),porch_measured)/weight;
                    measured_front = weight;
                    measured_wall = mix(measured_wall,1.,porch_measured);
                    wall_pigment = mix(wall_pigment,porch_pigment(porch),porch_measured);
                    rm_emit *= 1.-porch_measured;
                }
            }
        }
    }
    if (house_bit(objects[in.object].kind, THIN_FIBRE_BIT)) {
        // A woven shade transmits diffuse skylight as well as direct light.
        // A single shadow query on the source-facing side keeps its folds and the
        // tree's canopy from emitting in the shadow of neighbouring buildings.
        let to_light = look.key_dir.xyz;
        let back = max(0., dot(-n, to_light));
        var beam = vec3<f32>(0.);
        if (back > 0.001) {
            beam = look.key.rgb * back * lk_shadow(in.world, -n) * sky_cloud_transmittance(in.world);
        }
        let sky = look.hemi_sky.rgb + lk_sh(-n) * look.ambient.w;
        rm_emit += s.albedo * (0.19 * beam + 0.21 * sky) / PI * select(1.0, 0.0, TRUE_SOURCES);
        s.rough = max(s.rough, 0.87);
    }
    if (house_bit(objects[in.object].kind, QUILT_FIBRE_BIT)) {
        // The cut cotton already carries the roughness of the source material.
        if (!cut_cotton) { s.rough = max(0.90, s.rough); }
        s.metal = 0.;
    }
    if (house_bit(objects[in.object].kind, FITTED_ROOM_BIT)) {
        // Negative normal.w stores the fraction of nearby diffuse sky blocked by the planted bed.
        s.ao *= clamp(1. + in.aux.y, 0., 1.);
        if (m.layer >= 0) {
            let st = textureSampleGrad(kit_albedo,kit_sampler,in.ft,m.layer,scan_dx,scan_dy);
            let properties = textureSampleGrad(kit_orm,kit_sampler,in.ft,m.layer,scan_dx,scan_dy);
            s.albedo = m.base.rgb * st.rgb;
            s.rough = clamp(m.params.x * properties.g,.03,1.);
            s.metal = m.params.y * properties.b;
            let bump = textureSampleGrad(kit_normal,kit_sampler,in.ft,m.layer,scan_dx,scan_dy).xyz*2.-1.;
// sf:CONTINUOUS_SURFACES+
            s.n = uv_relief(n, cc0_drx, cc0_dry, scan_dx, scan_dy, bump, m.params.z);
// sf:CONTINUOUS_SURFACES-
            let det = scan_dx.x*scan_dy.y-scan_dx.y*scan_dy.x;
            if (abs(det)>1e-12) {
                let t = normalize((dpx*scan_dy.y-dpy*scan_dx.y)*sign(det));
                let b = normalize((dpy*scan_dx.x-dpx*scan_dy.x)*sign(det));
                s.n = normalize(n*bump.z+m.params.z*(t*bump.x-b*bump.y));
            }
// sf:end
        }
        if (house_bit(m.flags, F_STOOP_LIGHT) && look.porch_light[0].w > 0.) {
            let p = (look.enclosure_frame*vec4<f32>(in.world,1.)).xyz;
            let local_n = normalize((look.enclosure_frame*vec4<f32>(n,0.)).xyz);
            let chart = stoop_chart(p,local_n);
            if chart.z >= 0. {
                let atlas = m.layer+i32(m.params.w);
                let weight = 1.-smoothstep(.05,.32,abs(look.porch_light[6].w));
                measured_front = weight;
                measured_wall = weight;
                porch_measured = weight;
                front_ambient = LK_PI*stoop_lighting(chart,atlas);
            }
        }
        if (house_bit(m.flags, F_FRONT_DAYLIGHT)) {
            measured_front = smoothstep(0., .20, look.key_dir.y) * (1. - skyu.night.z);
            front_ambient = LK_PI * front_sky_radiance(in.world, s.n);
        }
        if (house_bit(objects[in.object].kind, DOWNSTAIRS_LIGHT_BIT)) {
            let local = (look.enclosure_frame*vec4<f32>(in.world+.022*n,1.)).xyz;
            room_enclosure = 1.;
            measured_room = true;
            let point = (look.enclosure_frame*vec4<f32>(in.world,1.)).xyz;
            let local_finish = u32(m.thin_absorption) != KITCHEN_SHARED ||
                               (all(point>=look.kitchen_frame[3].xyz) && all(point<=look.kitchen_frame[4].xyz));
            if (m.thin_absorption > 0. && local_finish) {
                s.env=ENV_LOCAL_PROBE;
                fitted_light(point,in.ft,in.world,v,n,s,m);
            } else {
                room_diffuse = room_irradiance(local,s.n,in.world,true,false);
            }
        }
    }
    // weathering (Blender buildings) and archetype ageing (kit buildings).
    fa_apply(&s, m, in.world, n, in.object, dpx, dpy);
    if (!ivf_room() && WW_ON && (kit_object || ww_landmark) && (m.flags & F_GLASS) == 0u && abs(n.y) < 0.4) {
        // (`--wall-weather`, rooms.wgsl `ww_wall`) the wall's runs, panels and own tone, as far away
        let ww_t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
        let ww_fx = max(abs(dot(dpx.xz, ww_t)) + abs(dot(dpy.xz, ww_t)), 1e-3);
        let ww_ob = objects[in.object];
        s.albedo = s.albedo * ww_wall(ww_ob.lod_group, n, in.world, ww_ob.max.y, ww_fx);
    }
    if (!ivf_room() && CL_ON && sky_on(skyu.flags.x, SKY_LIGHTS) && look.rooms_env.x > 0.0 && frame.copy_step.z < 0.5) {
        // (`--city-lights`, rooms.wgsl `cl_light`): listed lights on anything they stand on,
        // the unlisted shares and the neon on kit buildings
        let cl_t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
        let cl_ob = objects[in.object];
        if (kit_object && abs(n.y) < 0.4) {
            rm_emit = rm_emit + s.albedo * lk_far_wall_light(in.world, n, in.world.y - cl_ob.min.y);
        }
        rm_emit = rm_emit + cl_light(in.world, n, cl_ob.lod_group, cl_ob.min.y, cl_ob.max.y, kit_object, s.albedo,
            abs(dot(dpx.xz, cl_t)) + abs(dot(dpy.xz, cl_t)), abs(dpx.y) + abs(dpy.y))
            * (skyu.bloom_w2.z * look.rooms_env.x);
    }
    if (!ivf_room() && WV_ON && (kit_object || ww_landmark) && (m.flags & F_GLASS) == 0u && abs(n.y) < 0.4) {
        // (`--wall-variance`, rooms.wgsl `wv_wall`) as the far wall
        let wv_t = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
        let wv_ob = objects[in.object];
        s.albedo = s.albedo * wv_wall(wv_ob.lod_group, n, in.world, wv_ob.min.y, wv_ob.max.y, 0.0, abs(dot(dpx.xz, wv_t)) + abs(dot(dpy.xz, wv_t)), abs(dpx.y) + abs(dpy.y));
    }
    if (!ivf_room() && SF_FACADE_WEATHER && kit_object && (m.flags & F_GLASS) == 0u && !fc_on && !sgn_on && fw_on()) {
        // (`--facade-weather`) the run-off under each window, the soiled foot (facade_age.wgsl)
        fw_apply(&s, m, in.world, n, in.object, select(-1.0, in.aux.y * 127.0, fw_mark), cc0_daux * 127.0, in.normal.y * 6.35, dpx, dpy);
    }
    if (sl_level() != 0u && kit_object && (m.flags & F_GLASS) == 0u) {
        sl_kit_wall(&s, in.world, n, in.object, dpx, dpy); // street life (`--street-life`): graffiti, buffs, posters at the building line
    }
// sf:STREETSCAPE_SEAMS+
    // (`--streetscape-look`) Physical sidewalk↔building plinth seam-contact shading on kit buildings
    // and exterior landmark walls (`SF_STREETSCAPE_SEAMS`): tight ground-contact crevice AO, fine
    // edge grit/silt/moss transition, and 26 mm base-plinth micro-bevel breaking 0 mm CAD knife-edges
    // without smoothing away brick/stone/stucco micro-grain. Compiled out completely when off.
// sf:STREETSCAPE_SEAMS&!ONE_FOOT_DIRT+
    if (SF_STREETSCAPE_SEAMS && !bd_placed && (m.flags & F_GLASS) == 0u && !fc_on && !sgn_on && abs(n.y) < 0.45 && frame.copy_step.z < 0.5) {
// sf:STREETSCAPE_SEAMS&ONE_FOOT_DIRT+
    if (SF_STREETSCAPE_SEAMS && !bd_placed && (m.flags & F_GLASS) == 0u && !fc_on && !sgn_on && abs(n.y) < 0.45 && frame.copy_step.z < 0.5 && !foot_own) {
// sf:STREETSCAPE_SEAMS+
        let skind = objects[in.object].kind & 255u;
        if (kit_object || skind == 4u || skind == 9u || skind == 10u) {
            let ob_s = objects[in.object];
            var base_y = ob_s.min.y;
            if (amb_on()) {
                base_y = amb_plane(in.world.xz + n.xz * 0.45).z;
            }
// sf:STREETSCAPE_SEAMS&INDOOR_FINISH&INTERIOR_VOLUMES+
            base_y = select(base_y, -1e6, ivf_indoors); // a room's wall meets no pavement
// sf:STREETSCAPE_SEAMS+
            let h_seam = in.world.y - base_y;
            if (h_seam > -0.18 && h_seam < 0.58) {
                let h_pos = max(h_seam, 0.0);
                let fw_sm = max(length(dpx), length(dpy));
                let keep_sm = 1.0 - smoothstep(0.012, 0.14, fw_sm);
                let u_wall = in.world.x * n.z - in.world.z * n.x;
                let grit_n = st_noise(vec2<f32>(u_wall * 2.4 + 3.1, h_pos * 5.5 + 1.7)) * 0.60
                    + st_noise(vec2<f32>(u_wall * 9.5 + 7.3, h_pos * 18.0)) * 0.40;
                let tight_ao = 1.0 - smoothstep(0.0, 0.13 + 0.4 * fw_sm, h_pos);
                let splash_h = 0.24 + 0.26 * grit_n;
                let splash = (1.0 - smoothstep(0.0, splash_h, h_pos)) * (0.45 + 0.55 * grit_n);
                let moss_n = st_noise(vec2<f32>(u_wall * 1.6 + 11.7, h_pos * 7.0 + 4.3));
                let shade_side = clamp(0.55 - 0.45 * dot(n.xz, vec2<f32>(-0.42, 0.90)), 0.15, 1.0);
                let moss_k = (1.0 - smoothstep(0.0, 0.16, h_pos)) * smoothstep(0.58, 0.88, moss_n) * shade_side * keep_sm;
                // Keep brick/stone/stucco texture detail sharp; modulate contact AO & fine splash silt.
// sf:STREETSCAPE_SEAMS&!FOOT_ON_GROUND+
                s.albedo = s.albedo
                    * mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.70, 0.65), splash * 0.36)
                    * mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.60, 0.42), moss_k * 0.34);
                s.ao = s.ao * (1.0 - 0.46 * tight_ao - 0.18 * splash);
// sf:STREETSCAPE_SEAMS&FOOT_ON_GROUND+
                // (facade_age.wgsl `FOOT_GROUND_K`; cut stone, tile and metal of kit buildings keep theirs)
                let foot_k = select(FOOT_GROUND_K, 1.0, kit_object);
                s.albedo = s.albedo
                    * mix(vec3<f32>(1.0), vec3<f32>(0.72, 0.70, 0.65), splash * 0.36 * foot_k)
                    * mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.60, 0.42), moss_k * 0.34 * foot_k);
                s.ao = s.ao * select(1.0, 1.0 - 0.46 * tight_ao - 0.18 * splash, kit_object);
// sf:STREETSCAPE_SEAMS+
                s.rough = clamp(s.rough + 0.08 * splash + 0.06 * moss_k, 0.22, 0.98);
                // 26 mm subtle plinth base micro-bevel catching sky/ground transition light.
                let bev_k = (1.0 - smoothstep(0.0, 0.026 + 0.5 * fw_sm, h_pos)) * keep_sm;
                if (bev_k > 0.005) {
                    s.n = normalize(s.n + vec3<f32>(0.0, -0.26 * bev_k, 0.0));
                }
            }
        }
    }
// sf:end
    // A placed model outdoors keeps only a soft, uneven splash of dirt, 0.1 to 0.4 m over the
    // pavement: none indoors (behind the house's front wall), none at the foot of each object.
    if (bd_placed && amb_on() && (m.flags & F_GLASS) == 0u && abs(n.y) < 0.45 && frame.copy_step.z < 0.5) {
        var indoors = false;
        if (SF_HOUSE) {
            let q = (look.enclosure_frame * vec4<f32>(in.world, 1.0)).xyz;
            indoors = q.z > 0.9 && q.z < 30.0 && abs(q.x) < 30.0;
        }
        let h = in.world.y - amb_plane(in.world.xz + n.xz * 0.45).z;
        if (!indoors && h > -0.2 && h < 0.42) {
            let u = in.world.x * n.z - in.world.z * n.x;
            let g = st_noise(vec2<f32>(u * 1.7 + 3.1, h * 4.0 + 1.7)) * 0.65 + st_noise(vec2<f32>(u * 8.0 + 7.3, h * 17.0)) * 0.35;
            let top = 0.1 + 0.3 * g;
            let dirt = (1.0 - smoothstep(0.0, top, max(h, 0.0))) * (0.4 + 0.6 * g);
            s.albedo = s.albedo * mix(vec3<f32>(1.0), vec3<f32>(0.66, 0.63, 0.57), dirt * 0.55);
        }
    }
    if (SF_HOUSE && wall_pigment.a>.01) {
        // The source pigment already includes its scan, plaster tint and rain streaks.
        // Alpha is the coverage of the projection at material boundaries.
        s.albedo = mix(s.albedo,wall_pigment.rgb/wall_pigment.a,smoothstep(.15,.9,wall_pigment.a));
    }
    // (`--rooms-by-traced-light`) painted plaster has its relief: a roller's and trowel's in a room,
    // a sand finish (grains of some 6 mm) on the porch and the front. The colour stays the map's.
    if (HS_ROOM_TRACED && house_bit(objects[in.object].kind, LIMEWASH_BIT | WALL_DAYLIGHT_BIT)) {
        let px = max(length(dpx), length(dpy));
        if (ivf_room()) {
            s.n = hs_plaster(s.n, n, in.world, px, 0.045, 0.008);
        } else {
            s.n = hs_plaster(s.n, n, in.world, px, 0.022, 0.006);
            let keep = 1.0 - smoothstep(0.003, 0.009, px);
            let grain = st_noise(vec2<f32>(in.world.x + in.world.z * 0.73, in.world.y + in.world.z * 0.31) / 0.006) - 0.5;
            s.albedo = s.albedo * (1.0 + 0.22 * grain * keep);
        }
    }
    if (house_finish && !floor_scan && in.color.b > 0.5 / 255.0 && in.color.b < 2.5 / 255.0) {
        s.env = ENV_LOCAL_PROBE;
        let row = round(in.color.b * 255.0) - 1.0;
        room_radiance = kitchen_reflection(reflect(-v, s.n), in.aux.x * (6.2831853 / 255.0), row, s.rough);
    }
    if (house_bit(objects[in.object].kind, ENTRY_BRASS_BIT)) {
        // The lever reflects the street through a finite opening in the plaster porch.
        let ray = reflect(-v,s.n);
        let local_ray = (look.enclosure_frame * vec4<f32>(ray,0.)).xyz;
        let uv = vec2<f32>(atan2(ray.x,-ray.z)/(2.*PI)+.5,
                           clamp(.5-asin(clamp(ray.y,-1.,1.))/PI,.002,.998));
        let layer = i32(textureNumLayers(kit_albedo)) - 3;
        let mip = 1.0 + 5.0*s.rough;
        let day = textureSampleLevel(kit_albedo,kit_sampler,uv,layer,mip).rgb;
        let night = srgb_decode(textureSampleLevel(kit_normal,kit_sampler,uv,layer,mip).rgb);
        let plate = mix(day,night,skyu.night.z);
        let incident = plate / max(.15,1.-.83*dot(plate,vec3<f32>(.2126,.7152,.0722)));
        let opening = smoothstep(.05,.65,-normalize(local_ray).z);
        let wall = vec3<f32>(.48,.40,.31)*(look.ambient.rgb+.34*look.hemi_sky.rgb)/PI;
        s.env = ENV_LOCAL_PROBE;
        room_radiance = mix(wall,incident,opening);
    }
    // the shader-only facade on a near envelope wall.
    if (LK_GLASS && (fa_run() & 256u) != 0u && kit_object && objects[in.object].lod_role == 4u && dot(in.normal, in.normal) > 0.25 && abs(in.normal.y) < 0.3 && frame.copy_step.z < 0.5) {
        ft_facade(&s, &m, in.world, normalize(in.normal), in.ft, ft_du, in.object, cc0_drx, cc0_dry);
    }
    if ((objects[in.object].kind & 255u) == 0u) {
        if (SF_FAR_FACADE && fb_on(in)) {
            rm_emit = rm_emit + fb_apply(&s, in, n, v, dpx, dpy, cc0_daux * 127.0); // the far box's facade (far_box.wgsl; `--no-far-facade` compiles it out)
        } else {
            rm_emit = rm_emit + sky_far_windows(in.world, n, in.object, dpx, dpy); // lit windows on the far boxes
        }
    }

    if (SF_COVE_SEDIMENT && (cc0_terrain || (bed_surface && in.aux.y > 0.5)) && look.cove.x > 0.0 && in.world.y < LM_SEA_LEVEL_Y + 0.035) { // (`--cove-sediment`)
        lm_cove_sediment(&s, in.world, n, dpx, dpy);
    }
    let street_pane = house_bit(objects[in.object].kind, FRONT_SASH_BIT) && in.color.b > 3.5/255.0;
    var skip_tail = false;
    if (street_pane && frame.copy_step.z < 0.5) {
        let angle = in.aux.x * (2.0 * PI / 255.0);
        let rear_sash = in.color.b > 4.5 / 255.0;
        let outside = select(1.0, -1.0, rear_sash) * vec2<f32>(sin(angle),-cos(angle));
        let outward=dot(v.xz,outside)>0.;
        op_front = outward;
        op_pane_row = op_at(in.world, 0u, vec2u(0u), true);
        let ray=reflect(-v,n);
        if SF_HOUSE && look.window_sample.x>.5 && (outward || (window_optics[6].w&0x80000000u)!=0u) {
            // (the playable house, `--house-window-optics`) both faces of the pane traced through the measured scene
            // Resolve both interfaces of a thin uncoated sheet at its outer face.
            if dot(in.normal,v)<0. { return vec4<f32>(0.); }
            let cos_i = clamp(dot(n,v),0.,1.);
            let ior = 1.49;
            let cos_t = sqrt(max(0.,1.-(1.-cos_i*cos_i)/(ior*ior)));
            let rs=(cos_i-ior*cos_t)/max(.0001,cos_i+ior*cos_t);
            let rp=(ior*cos_i-cos_t)/max(.0001,ior*cos_i+cos_t);
            let reflection=.5*(rs*rs+rp*rp);
            var share = 2.*reflection/(1.+reflection);
            if (op_pane_row != 0u) {
                let own = op_load(op_pane_row + 2u).z;
                if (own >= 0.) { share = own + (1.-own)*pow(1.-cos_i,5.); }
                if (!op_reflects(op_pane_row, outward)) { share = 0.; }
            }
            return op_film(vec4f(window_trace(in.world+.002*ray,ray,1e8,0u).rgb, share), in.clip.xy, true);
        }
        // With `--glass-rt` the street face takes the city's glass (traced reflection, the real room
        // behind it), not the low captured picture of the street.
        if (!outward || SF_GLASS_RT) {
            if (SF_GLASS_RT) {
                // Clean glass has next to no diffuse colour and no second coat: the table's pale
                // green, lit by the street, lay over both sides of the pane as a white veil.
                s.albedo = vec3<f32>(0.012);
                s.rough = 0.03;
                m.emissive.w = min(m.emissive.w, 0.0);
            }
            n_light = n;
            skip_tail = true;
        } else {
            let pane_layer = i32(textureNumLayers(kit_albedo)) - select(3, 4, rear_sash);
            // Each face blends separately when using the captured panorama.
            let uv = vec2<f32>(atan2(ray.x,-ray.z) / (2.0*PI) + 0.5,
                               clamp(0.5 - asin(clamp(ray.y,-1.0,1.0)) / PI,0.002,0.998));
            let day = textureSampleLevel(kit_albedo,kit_sampler,uv,pane_layer,0.7).rgb;
            let night = srgb_decode(textureSampleLevel(kit_normal,kit_sampler,uv,pane_layer,0.7).rgb);
            let captured = mix(day,night,skyu.night.z);
            // Low-iron clear glazing transmits the room while keeping a slight
            // neutral veil from the outer surface over bright sky reflections.
            let plate = mix(vec3<f32>(dot(captured, vec3<f32>(0.2126,0.7152,0.0722))), captured, 0.83);
            let reflected = plate / max(vec3<f32>(0.15),vec3<f32>(1.0)-0.79*plate);
            var f0 = 0.042;
            if (op_pane_row != 0u) { f0 = max(0., select(f0, op_load(op_pane_row+2u).z, op_load(op_pane_row+2u).z >= 0.)); }
            let fresnel = select(0., f0 + (1.-f0)*pow(1.0-clamp(dot(n,v),0.0,1.0),5.0), op_reflects(op_pane_row, outward));
            let alpha = fresnel + (1.0-fresnel)*0.047;
            return op_film(vec4f(reflected*fresnel/alpha,alpha),in.clip.xy,true);
        }
    }
    if (!skip_tail) {
        if (rockweed) {
            // Thin margins transmit scattered light from the other face. The rib
            // and swollen tips absorb more. The water pass attenuates this radiance
            // along with the rock, using the same path to the light and camera.
            s.albedo = vcol;
            s.env = ENV_SUBMERGED;
            s.rough = 0.54;
            s.metal = 0.0;
            let mm = max((tissue_tag - 32.0) * 0.25, 0.25);
            let back = max(dot(-n, look.key_dir.xyz), 0.0);
            var incoming = look.ambient.xyz + mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.5 - 0.5 * n.y);
            if (back > 0.0) {
                incoming += look.key.xyz * back * lk_shadow(in.world, -n) * sky_cloud_transmittance(in.world);
            }
            let transmission = vec3<f32>(0.14, 0.19, 0.07) * exp(-mm * vec3<f32>(0.65, 0.45, 1.15));
            rm_emit = transmission * incoming / LK_PI;
        }
        // a landmark deck's interior (eo-landmarks access_sky.rs): the sky it
        // sees through its openings, baked per vertex into the alpha byte (255:
        // none), on the indirect light only (the sun's cascades cast the patches);
        // and the player's body on a deck: its contact occlusion (landmarks_deck.wgsl).
        // (`SF_LANDMARK_ACCESS`: compiled out with `--no-landmark-access`.)
        let lm_kind = objects[in.object].kind & 255u;
        if (SF_LANDMARK_ACCESS && CITY_CLASS != CITY_SPECIAL && (lm_kind == 9u || lm_kind == 10u)) {
            if (in.aux.x < 254.5) {
// sf:INTERIOR_VOLUMES+
                iv_deck_sky = in.aux.x / 254.0;
// sf:INTERIOR_VOLUMES-
                s.ao = s.ao * (in.aux.x / 254.0);
// sf:end
            }
            s.ao = s.ao * deck_player_occlusion(in.world, n);
            if ((m.flags & F_VERTEX_COLOUR) != 0u && cc0_on(CC0_RUN_GROUND) && (in.material * 4u) < arrayLength(&cc0_mats)) {
                let acc_tag = i32(round(cc0_mats[in.material * 4u].y));
                let acc_fw = max(length(dpx), length(dpy));
                if (acc_tag == -10) {
                    // Street-well cool-silver brushed 304 stainless balustrades, divider bollards, and flush etched comb plates
                    let is_dark_trim = dot(s.albedo, vec3<f32>(0.2126, 0.7152, 0.0722)) < 0.25;
                    let silver_base = select(vec3<f32>(0.78, 0.80, 0.83), vec3<f32>(0.34, 0.36, 0.39), is_dark_trim);
                    var on_comb_plate = false;
// sf:ESCALATORS+
                    if (n.y > 0.72) {
                        for (var ei = 0u; ei < ESC_N; ei = ei + 1u) {
                            let eb = esc_belt(ei);
                            let ed = in.world.xz - eb.p;
                            let es = dot(ed, eb.u);
                            let ex = -ed.x * eb.u.y + ed.y * eb.u.x;
                            if (es >= -0.2 && es <= eb.s1 + 1.5 && abs(ex - eb.x) <= eb.half + 0.15 && (abs(in.world.y - eb.top_y) < 0.08 || abs(in.world.y - eb.floor_y) < 0.08)) {
                                on_comb_plate = true;
                                break;
                            }
                        }
                    }
// sf:end
                    if (on_comb_plate) {
                        let keep_p = 1.0 - smoothstep(0.004, 0.022, acc_fw);
                        let u_p = in.world.x * 0.7071068 + in.world.z * 0.7071068;
                        let v_p = -in.world.x * 0.7071068 + in.world.z * 0.7071068;
                        let d1 = abs(fract(u_p / 0.028) - 0.5);
                        let d2 = abs(fract(v_p / 0.028) - 0.5);
                        var lug = (1.0 - smoothstep(0.09, 0.24, min(d1, d2))) * keep_p;
// sf:PROCEDURAL_AA+
                        lug = aa_filtered_grid(vec2<f32>(u_p, v_p) / 0.028 + vec2<f32>(0.5), vec2<f32>(0.33), vec2<f32>(acc_fw / 0.028));
// sf:end
                        let scuff = st_noise(in.world.xz * 1.9 + vec2<f32>(3.1, 7.4));
                        s.albedo = mix(s.albedo, silver_base, 0.78) * (0.82 + 0.14 * scuff + 0.22 * lug);
                        s.rough = clamp(0.36 - 0.14 * lug + 0.10 * (scuff - 0.5), 0.18, 0.52);
                        s.metal = clamp(0.76 + 0.16 * lug, 0.68, 0.92);
                    } else {
                        let keep_b = 1.0 - smoothstep(0.003, 0.018, acc_fw);
                        let along_b = in.world.x * 0.7071068 + in.world.z * 0.7071068;
                        let brush = (st_noise(vec2<f32>(along_b / 0.008, in.world.y / 0.22)) - 0.5) * keep_b;
                        let mottle = st_noise(vec2<f32>(along_b * 1.2, in.world.y * 1.2) + vec2<f32>(5.2, 1.9)) - 0.5;
                        s.albedo = mix(s.albedo, silver_base, 0.78) * (0.96 + 0.15 * brush + 0.08 * mottle);
                        s.rough = clamp(0.25 + 0.09 * brush + 0.06 * mottle, 0.16, 0.42);
                        s.metal = 0.86;
                    }
                } else if (acc_tag == -11 && (n.y > 0.72 || ((SF_STATION_PATINA || SF_GLOBAL_PATINA) && abs(n.y) < 0.55))) {
                    // Street-well concrete landings, stair treads & vertical risers aligned strictly to the
                    // well/escalator axis (zero 45-degree diagonal X-seams). Under `--station-patina`, adds
                    // lived-in human multi-walk wear lanes, scuffed/chipped nosings, riser-tread inner corner
                    // grime, rubber toe-kick smears, anisotropic grit scratches & damp reflective landing recesses.
                    var w_u = vec2<f32>(0.7071068, -0.7071068);
                    var w_p = vec2<f32>(0.0, 0.0);
                    var w_esc_x = -0.85;
                    var w_top_y = 2.0;
                    var w_floor_y = -3.4;
                    var w_found = false; // no escalator by this wall: it has no stair foot
// sf:ESCALATORS+
                    var best_ed = 1.0e9;
                    for (var ei = 0u; ei < ESC_N; ei = ei + 1u) {
                        let eb = esc_belt(ei);
                        let ed = in.world.xz - eb.p;
                        let es = dot(ed, eb.u);
                        let ex = -ed.x * eb.u.y + ed.y * eb.u.x;
                        let dist2 = ed.x * ed.x + ed.y * ed.y;
                        if (es >= -2.0 && es <= eb.s1 + 4.0 && abs(ex) <= 4.0 && dist2 < best_ed) {
                            best_ed = dist2;
                            w_u = eb.u;
                            w_p = eb.p;
                            w_esc_x = eb.x;
                            w_top_y = eb.top_y;
                            w_floor_y = eb.floor_y;
                            w_found = true;
                        }
                    }
// sf:end
                    let w_r = vec2<f32>(-w_u.y, w_u.x);
                    let rel_w = in.world.xz - w_p;
                    let s_w = dot(rel_w, w_u);
                    let x_w = dot(rel_w, w_r);
                    let keep_j = 1.0 - smoothstep(0.004, 0.024, acc_fw);
                    let keep_fine = 1.0 - smoothstep(0.002, 0.014, acc_fw);
                    // Stair clear width sits opposite `w_esc_x`: `x_stair` = 0 at stair center (~[-0.85, +0.85] m).
                    let x_stair = x_w + w_esc_x;
                    let on_flight = in.world.y > (w_floor_y + 0.08) && in.world.y < (w_top_y - 0.08);
                    let on_landing = !on_flight;
                    if (n.y > 0.72) {
                        let js = abs(fract((s_w + 0.55) / 1.15) - 0.5) * 1.15;
                        let jx = abs(fract((x_w + 0.55) / 1.15) - 0.5) * 1.15;
                        let joint_d = min(js, jx);
                        var joint = (1.0 - smoothstep(0.0025, 0.0065 + acc_fw * 0.5, joint_d)) * keep_j * select(1.0, 0.25, (SF_STATION_PATINA || SF_GLOBAL_PATINA) && on_flight);
// sf:PROCEDURAL_AA+
                        joint = aa_filtered_grid((vec2<f32>(s_w, x_w) + vec2<f32>(0.55)) / 1.15 + vec2<f32>(0.5), vec2<f32>(0.009 / 1.15), vec2<f32>(acc_fw / 1.15))
                            * select(1.0, 0.25, (SF_STATION_PATINA || SF_GLOBAL_PATINA) && on_flight);
// sf:end
                        let slab_id = floor((s_w + 0.55) / 1.15) * 13.7 + floor((x_w + 0.55) / 1.15) * 29.3;
                        let slab_var = 0.96 + 0.07 * st_noise(vec2<f32>(slab_id, 4.1));
                        let broom = (st_noise(vec2<f32>(s_w * 42.0, x_w * 6.0)) - 0.5) * (1.0 - smoothstep(0.003, 0.016, acc_fw));
                        s.albedo = s.albedo * slab_var * (1.0 + 0.07 * broom) * (1.0 - 0.34 * joint);
                        s.rough = clamp(s.rough + 0.08 * joint - 0.04 * broom, 0.65, 0.95);
                        if (SF_STATION_PATINA || SF_GLOBAL_PATINA) {
                            // Twin human commuter walking paths (ascending + descending lanes centered at +-0.34 m)
                            // with organic lateral wander so decades of footsteps look genuinely human, never striped.
                            let wander = (st_noise(vec2<f32>(s_w * 0.32, 3.7)) - 0.5) * 0.16;
                            let lane_a = exp(-pow((x_stair - (0.34 + wander)) / 0.34, 2.0));
                            let lane_b = exp(-pow((x_stair + (0.34 - wander * 0.8)) / 0.34, 2.0));
                            let lane_c = 0.52 * exp(-pow((x_stair - wander * 0.4) / 0.42, 2.0));
                            let walk_path = clamp(max(max(lane_a, lane_b), lane_c), 0.0, 1.0);
                            let edge_dust = smoothstep(0.56, 0.88, abs(x_stair));
                            // Multi-scale human wear, fine anisotropic shoe-grit scratches & heel drag marks.
                            let wear_macro = st_noise(vec2<f32>(s_w * 0.72 + 1.9, x_w * 1.45 + 6.3));
                            let wear_mid = st_noise(vec2<f32>(s_w * 3.8 + 8.2, x_w * 5.2 + 2.4));
                            let scr_a = (st_noise(vec2<f32>(s_w * 28.0 + x_w * 4.5, x_w * 4.2 - s_w * 1.1)) - 0.5) * keep_fine;
                            let scr_b = (st_noise(vec2<f32>(s_w * 11.0 - x_w * 19.0, x_w * 18.0 + s_w * 3.0)) - 0.5) * keep_fine;
                            let scratches = abs(scr_a) * 0.65 + abs(scr_b) * 0.45;
                            let grit_speck = smoothstep(0.74, 0.93, st_noise(vec2<f32>(s_w * 14.5 + 3.1, x_w * 14.5 + 9.2)));
                            let is_yellow_nosing = s.albedo.r > 0.42 && s.albedo.g > 0.34 && (s.albedo.r - s.albedo.b) > 0.18;
                            if (on_flight) {
                                // Per-step 0.286 m tread variation (inner riser-tread corner grime + worn front nosing).
                                let step_u = s_w / 0.286;
                                let step_id = floor(step_u);
                                let step_f = fract(step_u);
                                let step_tone = 0.91 + 0.17 * st_noise(vec2<f32>(step_id * 1.73, 5.1));
                                let step_patch = st_noise(vec2<f32>(step_id * 2.4 + x_stair * 2.2, step_f * 3.1 + 1.3));
                                // Inner 90-degree tread-to-riser crevice catches swept grime & deep ambient occlusion.
                                let inner_crevice = (1.0 - smoothstep(0.0, 0.22, step_f)) + smoothstep(0.84, 1.0, step_f) * 0.45;
                                let nosing_lip = smoothstep(0.70, 0.94, step_f);
                                // Decades of footsteps darken & burnish the central walk paths while leaving outer
                                // wall/divider edges dusty, gritty, and matte.
                                let foot_burnish = walk_path * (0.58 + 0.42 * step_patch) * (0.65 + 0.35 * wear_macro);
                                var col = s.albedo * step_tone;
                                // Abrade/chip yellow safety nosings specifically inside the foot-traffic channels!
                                if (is_yellow_nosing) {
                                    let chip = smoothstep(0.46, 0.82, wear_mid * 0.65 + step_patch * 0.35) * walk_path;
                                    let concrete_under = vec3<f32>(0.38, 0.37, 0.35) * (0.85 + 0.22 * wear_macro);
                                    col = mix(col, concrete_under, chip * 0.62);
                                    col = col * (1.0 - 0.18 * foot_burnish);
                                } else {
                                    col = col * (1.0 - 0.24 * foot_burnish) * (1.0 - 0.18 * edge_dust * (0.55 + 0.45 * wear_macro));
                                    col = col * (1.0 - 0.26 * clamp(inner_crevice, 0.0, 1.0) * (0.55 + 0.45 * wear_mid));
                                    col = col * (1.0 - 0.12 * nosing_lip * walk_path);
                                    col = col * (1.0 - 0.16 * grit_speck * (0.4 + 0.6 * walk_path));
                                }
                                col = col * (1.0 + 0.11 * scr_a - 0.09 * scratches);
                                s.albedo = max(col, vec3<f32>(0.03));
                                // Roughness story: foot-polished smoother treads (0.36..0.52) in the walking tracks vs
                                // gritty dusty edges & riser crevices (0.86..0.96), broken up by fine heel scratches.
                                let base_r = mix(0.84, 0.40 + 0.14 * wear_mid, foot_burnish);
                                s.rough = clamp(base_r + 0.11 * edge_dust + 0.10 * clamp(inner_crevice, 0.0, 1.0) + 0.10 * scr_a - 0.06 * nosing_lip * walk_path, 0.30, 0.96);
                                s.ao = s.ao * (1.0 - 0.44 * clamp(inner_crevice, 0.0, 1.0)) * (1.0 - 0.24 * edge_dust) * (1.0 - 0.12 * foot_burnish);
                            } else if (on_landing) {
                                // Bottom & top stairwell concrete landings: tracked-in commuter fan + damp recessed
                                // pockets near stair foot, escalator comb plate & retaining-wall drainage joints.
                                let land_path = clamp(0.45 + 0.55 * walk_path, 0.0, 1.0);
                                let damp_n0 = st_noise(vec2<f32>(s_w * 0.48 + 4.3, x_w * 0.52 + 1.7));
                                let damp_n1 = st_noise(vec2<f32>(s_w * 1.35 + 9.1, x_w * 1.42 + 3.4));
                                let near_wall = smoothstep(0.55, 1.45, abs(x_w));
                                let near_foot = select(0.0, 1.0 - smoothstep(0.6, 3.2, abs(in.world.y - w_floor_y)), w_found);
                                let damp_raw = (0.68 * damp_n0 + 0.32 * damp_n1) + 0.16 * near_wall + 0.08 * joint;
                                let damp_m = select(0.0, smoothstep(0.46, 0.74, damp_raw) * near_foot, SF_STATION_PATINA);
                                let scuff_k = (0.55 * wear_macro + 0.45 * wear_mid) * land_path;
                                var col = s.albedo * (1.0 - 0.18 * scuff_k) * (1.0 - 0.20 * grit_speck * land_path);
                                col = col * (1.0 + 0.10 * scr_a - 0.08 * scratches);
                                // Wet/damp concrete darkens significantly by internal reflection & catches glossy reflections!
                                col = col * mix(1.0, 0.62, damp_m);
                                s.albedo = max(col, vec3<f32>(0.03));
                                let dry_r = clamp(mix(0.76, 0.46, scuff_k) + 0.12 * scr_a + 0.08 * joint, 0.36, 0.94);
                                s.rough = clamp(mix(dry_r, 0.14 + 0.10 * wear_mid, damp_m), 0.12, 0.95);
                                s.ao = s.ao * (1.0 - 0.24 * damp_m) * (1.0 - 0.18 * joint) * (1.0 - 0.14 * near_wall);
                            }
                        }
                    } else if (SF_STATION_PATINA || SF_GLOBAL_PATINA) {
                        // Vertical stair risers: soft bottom tread-corner dust line, subtle high-frequency
                        // rubber heel-drag streaks in the walking lanes, and gentle per-riser concrete variation.
                        let step_h = fract((in.world.y - w_floor_y) / 0.165);
                        let step_id = floor((in.world.y - w_floor_y) / 0.165);
                        let riser_var = 0.93 + 0.12 * st_noise(vec2<f32>(step_id * 2.13, 7.4));
                        let lane_r = clamp(exp(-pow((x_stair - 0.34) / 0.42, 2.0)) + exp(-pow((x_stair + 0.34) / 0.42, 2.0)), 0.0, 1.0);
                        let toe_zone = smoothstep(0.04, 0.25, step_h) * (1.0 - smoothstep(0.48, 0.85, step_h));
                        // Fine horizontal+diagonal shoe-streak abrasion (no round spots!).
                        let streak_h = st_noise(vec2<f32>(x_stair * 18.0 + step_id * 4.7, step_h * 3.5 + 1.9));
                        let streak_v = st_noise(vec2<f32>(x_stair * 9.0 + step_id * 1.3, step_h * 11.0 + 5.2));
                        let toe_scuff = smoothstep(0.54, 0.88, 0.55 * streak_h + 0.45 * streak_v) * toe_zone * lane_r;
                        let bot_dirt = 1.0 - smoothstep(0.0, 0.28, step_h);
                        let top_lip = smoothstep(0.84, 1.0, step_h);
                        let fine_g = (st_noise(vec2<f32>(x_w * 20.0, in.world.y * 28.0)) - 0.5) * keep_fine;
                        s.albedo = max(s.albedo * riser_var * (1.0 - 0.18 * toe_scuff) * (1.0 - 0.22 * bot_dirt) * (1.0 + 0.06 * fine_g), vec3<f32>(0.03));
                        s.rough = clamp(mix(0.86, 0.56, toe_scuff) + 0.08 * bot_dirt - 0.05 * top_lip, 0.44, 0.96);
                        s.ao = s.ao * (1.0 - 0.34 * bot_dirt) * (1.0 - 0.12 * toe_scuff) * (1.0 - 0.12 * top_lip);
                    }
                } else if (acc_tag == -12 && (SF_STATION_PATINA || SF_GLOBAL_PATINA)) {
                    // Street-well cast concrete retaining walls & bulkhead: board-form mineral seepage streaks,
                    // diagonal kick/mop grime along the stair edge, and subtle human hand-rub patina near rails.
                    let w_seed = in.world.x * 0.7071068 - in.world.z * 0.7071068;
                    let w_per = in.world.x * 0.7071068 + in.world.z * 0.7071068;
                    let u_wall = w_seed + w_per * 0.35;
                    let streak_lo = st_noise(vec2<f32>(u_wall * 1.15 + 2.7, in.world.y * 0.24 + 1.3));
                    let streak_hi = st_noise(vec2<f32>(u_wall * 4.6 + 8.1, in.world.y * 0.55 + 4.9));
                    let seepage = smoothstep(0.46, 0.86, 0.65 * streak_lo + 0.35 * streak_hi);
                    let mottle = st_noise(vec2<f32>(u_wall * 0.42 + 5.1, in.world.y * 0.62 + 2.8));
                    let dy_conc = max(in.world.y - (-3.414), 0.0);
                    let kick_grime = (1.0 - smoothstep(0.0, 0.48, dy_conc)) * (0.55 + 0.45 * streak_hi);
                    let hand_rub = smoothstep(0.70, 1.05, dy_conc) * (1.0 - smoothstep(1.15, 1.55, dy_conc)) * smoothstep(0.35, 0.78, mottle);
                    let contact_ao = 0.52 + 0.48 * smoothstep(0.0, 0.26, dy_conc);
                    s.albedo = max(s.albedo * (0.90 + 0.16 * mottle) * (1.0 - 0.22 * seepage) * (1.0 - 0.24 * kick_grime) * (1.0 - 0.07 * hand_rub), vec3<f32>(0.025));
                    s.rough = clamp(s.rough + 0.12 * kick_grime + 0.08 * seepage - 0.18 * hand_rub, 0.38, 0.96);
                    s.ao = s.ao * contact_ao * (1.0 - 0.14 * seepage);
                }
            }
        }
        if (SF_DOLORES_OPTICS && (lm_kind == 9u || lm_kind == 10u)) {
            // (`--dolores-optics`) Curated PBR material micro-detail for Mission Dolores Park &
            // landmark structures (tags packed into `cc0_mats[in.material * 4].y` < -1.5) plus
            // warm California turf/sky bounce fill so shaded alcoves never crush to pitch black.
            var dp_tag = -1;
            if ((m.flags & F_VERTEX_COLOUR) != 0u && cc0_on(CC0_RUN_GROUND) && (in.material * 4u) < arrayLength(&cc0_mats)) {
                dp_tag = i32(round(cc0_mats[in.material * 4u].y));
            }
            let dp_fw = max(length(dpx), length(dpy));
            if (dp_tag == -2) {
                // Architectural landmark & pavilion glazing: physical dielectric sky/cloud clearcoat
                // preserving hand-tilted pane normals (`s.n`) and per-pane blind/tint vertex colors.
                let wave = (st_noise(in.world.xz * 2.4 + vec2<f32>(in.world.y * 2.1, 1.7)) - 0.5) * 0.022;
                let gn = normalize(s.n + vec3<f32>(wave, wave * 0.6, -wave));
                s.n = select(s.n, gn, all(gn == gn));
                n_light = s.n;
                s.rough = 0.055;
                s.metal = 0.0;
                m.flags = m.flags | F_GLASS;
                m.emissive.w = 1.0;
            } else if (dp_tag == -3) {
                // Glazed ceramic mosaic dome (Mission High): glossy clearcoat on tile faces, matte grout.
                let glaze = smoothstep(0.60, 0.90, s.ao);
                s.rough = mix(0.68, 0.16, glaze);
                s.metal = 0.0;
                m.flags = m.flags | F_GLASS;
                m.emissive.w = 0.80 * glaze;
                n_light = normalize(mix(n, s.n, 0.52));
            } else if (dp_tag == -4) {
                // Weathered shingled bronze-terracotta / patinated dome (651 Dolores St):
                // fine soft horizontal shingle courses & smooth oxidized patina modulation.
                let keep_d = 1.0 - smoothstep(0.05, 0.34, dp_fw);
                let patina = st_noise(in.world.xz * 0.85 + vec2<f32>(in.world.y * 0.95, 4.7));
                let course = fract(in.world.y / 0.34);
                let seam = (1.0 - smoothstep(0.0, 0.14, course)) * keep_d;
                s.albedo = s.albedo * (0.95 + 0.10 * patina) * (1.0 - 0.08 * seam);
                s.ao = s.ao * (1.0 - 0.12 * seam);
                s.rough = clamp(mix(0.42, 0.66, patina) + 0.10 * seam, 0.36, 0.76);
                s.metal = clamp(mix(0.28, 0.12, patina) * (1.0 - 0.35 * seam), 0.08, 0.34);
                s.env = ENV_PAINTED_METAL;
                let sn_d = normalize(s.n + vec3<f32>(0.0, -0.10 * seam, 0.0));
                s.n = select(s.n, sn_d, all(sn_d == sn_d));
            } else if (dp_tag == -5 || dp_tag == -6 || dp_tag == -7) {
                // Park metalwork: satin painted red structural steel (-5), powder-coated dark iron (-6),
                // brushed stainless chrome (-7), protected against grazing aliasing by footprint fade.
                let keep_m = 1.0 - smoothstep(0.015, 0.12, dp_fw);
                let grain = st_noise(in.world.xz * 13.0 + vec2<f32>(in.world.y * 10.5, 2.3));
                let wear = st_noise(in.world.xz * 2.4 + vec2<f32>(in.world.y * 1.9, 6.1));
                s.albedo = s.albedo * mix(1.0, 0.94 + 0.12 * grain, keep_m);
                s.env = ENV_PAINTED_METAL;
                if (dp_tag == -5) {
                    s.rough = clamp(0.34 + 0.10 * wear + 0.04 * (grain - 0.5) * keep_m, 0.28, 0.48);
                    s.metal = 0.22;
                } else if (dp_tag == -6) {
                    s.rough = clamp(0.38 + 0.10 * wear + 0.04 * (grain - 0.5) * keep_m, 0.34, 0.52);
                    s.metal = 0.28;
                } else {
                    s.rough = clamp(0.18 + 0.07 * grain, 0.16, 0.28);
                    s.metal = 0.88;
                }
            } else if (dp_tag == -8) {
                // Seamless light troweled broom-finish California park concrete walkways:
                // multi-scale isotropic sand/aggregate grain with ZERO straight grid grooves or blobs.
                let keep_fine = 1.0 - smoothstep(0.008, 0.065, dp_fw);
                let keep_mid = 1.0 - smoothstep(0.04, 0.28, dp_fw);
                let cloud = st_noise(in.world.xz * 0.42 + vec2<f32>(3.1, 7.9));
                let agg = st_noise(in.world.xz * 5.8 + vec2<f32>(9.3, 2.1));
                let broom = st_noise(in.world.xz * 28.0 + vec2<f32>(1.7, 4.3));
                let gx_c = st_noise((in.world.xz + vec2<f32>(0.018, 0.0)) * 28.0 + vec2<f32>(1.7, 4.3)) - broom;
                let gz_c = st_noise((in.world.xz + vec2<f32>(0.0, 0.018)) * 28.0 + vec2<f32>(1.7, 4.3)) - broom;
                let tone_c = 1.0 + (cloud - 0.5) * 0.075 + (agg - 0.5) * 0.075 * keep_mid + (broom - 0.5) * 0.065 * keep_fine;
                s.albedo = s.albedo * tone_c;
                s.rough = clamp(0.84 + (agg - 0.5) * 0.08 * keep_mid + (cloud - 0.5) * 0.05, 0.78, 0.94);
                let wn_c = normalize(s.n + vec3<f32>(gx_c, 0.0, gz_c) * (0.09 * keep_fine));
                s.n = select(s.n, wn_c, all(wn_c == wn_c));
            } else if (dp_tag == -9) {
                // Frosted milk-glass acorn globes & translucent pavilion clerestories.
                s.rough = 0.22;
                s.metal = 0.0;
                m.flags = m.flags | F_GLASS;
                m.emissive.w = 0.45;
            }
            if (!TRUE_SOURCES && dp_tag != -2 && (m.flags & F_GLASS) == 0u) {
                let day_f = smoothstep(0.10, 0.28, look.sun.y) * (1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.72);
                if (day_f > 0.001) {
                    let sky_up = lk_sh(vec3<f32>(0.0, 1.0, 0.0));
                    let sun_ghi = look.key.rgb * max(look.sun.y, 0.0) * sky_cloud_transmittance(in.world);
                    let grass_b = sun_ghi * vec3<f32>(0.052, 0.064, 0.042) * (0.45 + 0.55 * (1.0 - max(n.y, 0.0)));
                    let sky_b = sky_up * vec3<f32>(0.042, 0.052, 0.068) * (0.35 + 0.65 * max(n.y, 0.0));
                    rm_emit += s.albedo * (1.0 - s.metal) * ((grass_b + sky_b) / LK_PI) * (0.35 + 0.65 * s.ao) * day_f;
                }
            }
        }

// sf:WORLD_DECALS_LANDMARK+
        if (CC0_WORLD_DECALS && !esc_step_frag && !lm_is_marking && (CITY_CLASS == CITY_LANDMARK || lm_is_surf) && (lm_kind == 9u || lm_kind == 10u) && (m.flags & (F_GLASS | F_BLEND)) == 0u) {
            cc0_landmark_decals(&s, in.world, n, dpx, dpy);
        }
// sf:end

// sf:PHOTOREAL_CITY+
        if (lm_kind == 9u || lm_kind == 10u) {
            let lm_fw = max(length(dpx), length(dpy));
            // 1. Burnished steel streetcar & cable-car rail running heads (`tram:heads` / `tram:polish`):
            // crisp bare-steel metallic glint in midday sun (card1), golden hour (card3), and night streetlamps (card6).
            if (s.metal >= 0.60 && n.y > 0.85) {
                let rail_r = clamp(s.rough * 0.56, 0.11, 0.24);
                s.metal = mix(s.metal, 1.0, 0.72);
                s.albedo = max(s.albedo, vec3<f32>(0.72, 0.74, 0.76));
                s.rough = sqrt(clamp(rail_r * rail_r + min(0.11, 0.09 * smoothstep(0.012, 0.095, lm_fw)), 0.0009, 1.0));
                s.env = ENV_PAINTED_METAL;
// sf:PHOTOREAL_CITY&!SOURCE_LIGHTING+
                // Grazing night city-light rail glint so F-Market rails read cleanly into the foreground (card6 Pin 5)
                let night_r = smoothstep(0.35, 0.75, skyu.night.z);
                if (night_r > 0.01 && !TRUE_SOURCES) {
                    let gr_r = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 3.2);
                    let r_var = 0.72 + 0.28 * st_noise(in.world.xz * 2.4 + vec2<f32>(3.1, 7.7));
                    rm_emit += vec3<f32>(0.96, 0.78, 0.54) * (0.068 * gr_r * r_var * night_r / max(look.key.w, 0.22));
                }
// sf:PHOTOREAL_CITY+
            }
            let is_corridor_palm_leaf = (m.flags & F_VERTEX_COLOUR) != 0u && m.params.y < 0.01 && abs(m.params.x - 0.55) < 0.015 && s.albedo.g > s.albedo.b * 1.32 && s.albedo.g > s.albedo.r * 0.92;
            let is_corridor_palm_trunk = (m.flags & F_VERTEX_COLOUR) != 0u && m.params.y < 0.01 && abs(m.params.x - 0.90) < 0.015 && abs(n.y) < 0.55 && s.albedo.r > s.albedo.b * 1.12 && s.albedo.r < 0.30;
            // 1b. Wet coastal masonry plinth & arcade stone rain-splash darkening (card5 Pins 7 & 8):
            // Ferry Building buries a 1.2 m foundation skirt below grade (`ferry_building.rs`), so measure
            // height above true street-level ground (`amb_plane`) to ground the damp weathered charcoal
            // plinth (`0..0.98 m`), drip-cap shadow, base seam, and rain-soaked Colusa sandstone arches.
            if (!is_corridor_palm_leaf && !is_corridor_palm_trunk && sky_on(skyu.flags.x, SKY_WET) && skyu.wet.x > 0.02 && (m.flags & F_GLASS) == 0u && s.metal < 0.25 && abs(n.y) < 0.65) {
                let w_lm = smoothstep(0.08, 0.45, skyu.wet.x);
                let gnd_lm = select(objects[in.object].min.y + 1.2, amb_plane(in.world.xz).z, amb_on());
                let h_lm = max(in.world.y - gnd_lm, 0.0);
                let pl_band = 1.0 - smoothstep(0.86, 1.04, h_lm);
                let pl_splash = 1.0 - smoothstep(0.0, 2.20, h_lm);
                let pl_seam = 1.0 - smoothstep(0.0, 0.30, h_lm);
                let pl_cap = smoothstep(0.76, 0.87, h_lm) * (1.0 - smoothstep(0.92, 1.00, h_lm));
                let m_fine = 1.0 - smoothstep(0.01, 0.08, lm_fw);
                let m_grit = 0.78 + 0.40 * st_noise(in.world.xz * 7.5 + vec2<f32>(in.world.y * 8.2, 3.1));
                let m_pore = 0.88 + 0.24 * st_noise(in.world.xz * 22.0 + vec2<f32>(in.world.y * 19.0, 9.4));
                let m_drip = st_noise(vec2<f32>((in.world.x + in.world.z) * 1.65, in.world.y * 0.42 + 7.3));
                let upper_dk = mix(0.62, 0.48, pl_splash) * mix(0.84, 1.03, m_drip);
                let plinth_dk = 0.42 * (1.0 - 0.30 * pl_seam) * (1.0 - 0.22 * pl_cap) * mix(0.84, 1.04, m_drip);
                let stone_dk = mix(upper_dk, plinth_dk, pl_band);
                let stone_tint = mix(vec3<f32>(0.92, 0.95, 0.98), vec3<f32>(0.88, 0.90, 0.94), pl_band);
                let grain_k = mix(1.0, m_grit * m_pore, 0.55 + 0.45 * m_fine);
                s.albedo = s.albedo * mix(vec3<f32>(1.0), stone_tint * stone_dk * grain_k, w_lm);
                s.ao = s.ao * (1.0 - (0.42 * pl_seam + 0.20 * pl_cap) * w_lm);
                let wet_sr = clamp(s.rough * mix(0.86, 0.68, max(pl_band, pl_splash * 0.7)), 0.46, 0.92);
                s.rough = mix(s.rough, wet_sr, w_lm);
                if (pl_band > 0.05 && m_fine > 0.02) {
                    let g_u = st_noise((in.world.xz + vec2<f32>(0.025, 0.0)) * 22.0 + vec2<f32>(in.world.y * 19.0, 9.4)) - (m_pore - 0.88) / 0.24;
                    let g_y = st_noise(in.world.xz * 22.0 + vec2<f32>((in.world.y + 0.025) * 19.0, 9.4)) - (m_pore - 0.88) / 0.24;
                    let pl_t = normalize(vec3<f32>(-s.n.z, 0.0, s.n.x) + vec3<f32>(1e-5, 0.0, 0.0));
                    let pl_n = normalize(s.n + (pl_t * g_u + vec3<f32>(0.0, g_y, 0.0)) * (0.28 * pl_band * m_fine * w_lm));
                    s.n = select(s.n, pl_n, all(pl_n == pl_n));
                }
            }
            // 2. Embarcadero corridor Canary Island date palms (`palms:leaves` & `palms:trunks`):
            // deep rich warm-olive coastal green in dry sun (emb_2761 Pin 8 & card1), deep dark
            // rain-soaked coastal olive with dark inner-crown depth & waxy satin cuticle in drizzle (card5 Pin 9).
            if (is_corridor_palm_leaf) {
                let f_var = st_noise(in.world.xz * 2.8 + vec2<f32>(in.world.y * 1.9, 3.7));
                let tip_var = st_noise(in.world.xz * 9.5 + vec2<f32>(in.world.y * 6.5, 8.1));
                let wet_p = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
                let wet_pr = smoothstep(0.08, 0.45, wet_p);
                let palm_tint = mix(vec3<f32>(0.88, 1.06, 0.68), vec3<f32>(0.34, 0.31, 0.28), wet_pr);
                s.albedo = s.albedo * palm_tint * (0.84 + 0.30 * f_var) * (0.93 + 0.14 * tip_var);
                let dry_crown_ao = mix(0.68, 1.00, smoothstep(-0.35, 0.65, n.y)) * (0.86 + 0.14 * f_var);
                let wet_crown_ao = mix(0.36, 0.90, smoothstep(-0.35, 0.72, n.y)) * (0.64 + 0.36 * f_var);
                s.ao = s.ao * mix(dry_crown_ao, wet_crown_ao, wet_pr);
                if (wet_p > 0.02) {
                    let wr_p = mix(0.54, 0.52, wet_pr);
                    s.rough = sqrt(clamp(wr_p * wr_p + min(0.14, 0.12 * smoothstep(0.01, 0.10, lm_fw)), 0.0009, 1.0));
                } else {
                    let dr_p = mix(0.54, 0.62, 1.0 - tip_var);
                    s.rough = sqrt(clamp(dr_p * dr_p + min(0.14, 0.10 * smoothstep(0.012, 0.11, lm_fw)), 0.0009, 1.0));
                }
                // Restrained backlit chlorophyll translucency in clear sun (rich olive-green, never neon yellow)
                let sss_dry = 1.0 - wet_pr;
                let l_sun = look.key_dir.xyz;
                if (sss_dry > 0.01 && look.sun.y > -0.02 && any(look.key.xyz > vec3<f32>(0.0))) {
                    let sh_n_p = select(-s.n, s.n, s.n.y > 0.0);
                    let sh_back = lk_shadow(in.world, sh_n_p) * sky_cloud_transmittance(in.world);
                    let back_h = normalize(-l_sun + s.n * 0.42);
                    let sss_lobe = pow(clamp(dot(v, back_h), 0.0, 1.0), 3.4);
                    let sss_diff = max((dot(-s.n, l_sun) + 0.25) / 1.25, 0.0);
                    let sss_wrap = max((dot(s.n, l_sun) + 0.20) / 1.20, 0.0) * 0.14;
                    let palm_t = s.albedo * vec3<f32>(0.86, 1.12, 0.36);
                    rm_emit += look.key.xyz * palm_t * ((sss_diff * 0.28 + sss_lobe * 0.42 + sss_wrap) * sh_back * sss_dry / LK_PI);
                }
            } else if (is_corridor_palm_trunk) {
                let b_keep = 1.0 - smoothstep(0.015, 0.14, lm_fw);
                let fib = st_noise(vec2<f32>(in.world.x * 16.0 + in.world.z * 16.0, in.world.y * 8.5));
                let scar = st_noise(vec2<f32>(in.world.x * 6.5 - in.world.z * 6.5, in.world.y * 3.8));
                let wet_b = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
                let wet_br = smoothstep(0.08, 0.45, wet_b);
                s.albedo = s.albedo * vec3<f32>(1.14, 1.10, 1.04) * mix(1.0, 0.78 + 0.42 * (0.6 * fib + 0.4 * scar), b_keep) * mix(1.0, 0.48, wet_br);
                s.ao = s.ao * mix(1.0, 0.72 + 0.28 * scar, b_keep) * mix(1.0, 0.74, wet_br);
                s.rough = mix(0.92, 0.68, wet_br);
            }
            // 3. Landmark tower ground-floor lobby colonnade glazing (`skyline.rs::emit_ground_arcade`,
            // `card3`): convert cool-blue 21% flat mirror (`lm_lobby_glass`) into warm dark smoked-bronze
            // architectural IGU glazing (`igu_f ~ 0.078/0.070/0.062`) with subtle pane bow and a 3D
            // parallax recessed dark-bronze lobby interior + soft warm 3000K recessed ceiling downlights.
            let h_lob = in.world.y - objects[in.object].min.y;
            if ((m.flags & F_GLASS) == 0u && (m.flags & 0x8e000000u) == 0u && s.rough <= 0.08 && s.metal > 0.22 && s.metal <= 0.45 && abs(n.y) < 0.55 && h_lob >= -0.2 && h_lob < 5.6) {
                let tw_g = normalize(vec2<f32>(-n.z, n.x) + vec2<f32>(1e-5, 0.0));
                let pane_id = floor(vec2<f32>(dot(in.world.xz, tw_g) / 1.8, in.world.y / 2.6));
                let jx_g = (st_hash(pane_id + vec2<f32>(12.3, 7.1)) - 0.5) * 0.014;
                let jy_g = (st_hash(pane_id + vec2<f32>(4.9, 19.7)) - 0.5) * 0.014;
                var gn_l = normalize(n + vec3<f32>(tw_g.x * jx_g, jy_g, tw_g.y * jx_g));
                if (dot(gn_l, v) < 0.0) {
                    gn_l = -gn_l;
                }
                s.n = gn_l;
                n_light = gn_l;
                // Promote to `F_GLASS` with `lk_win_f0 == 0.0` so `look_light` derives warm dark smoked-bronze
                // `f0 = mix(0.04, s.albedo, s.metal) = (0.036, 0.034, 0.032)` -> `igu_f ~ (0.070, 0.065, 0.061)`
                // instead of `lm_lobby_glass`'s bright cool-blue `(0.18, 0.20, 0.21)`, keeping crisp dark
                // street/car/forest-olive RT reflections with zero milky haze.
                m.flags = m.flags | F_GLASS;
                s.albedo = vec3<f32>(0.022, 0.015, 0.009);
                s.metal = 0.26;
                s.rough = 0.042;
                // Deep dark-shadow 3D parallax recessed lobby interior + small subtle 3000K recessed ceiling downlights
                let rd_l = -v;
                let into_l = max(-dot(rd_l, n), 0.08);
                let lob_d = 7.6;
                let t_back_l = lob_d / into_l;
                let t_ceil_l = select(1e5, max(5.20 - h_lob, 0.02) / max(rd_l.y, 1e-4), rd_l.y > 0.015);
                let t_flr_l = select(1e5, max(h_lob + 0.45, 0.02) / max(-rd_l.y, 1e-4), rd_l.y < -0.015);
                let t_hit_l = min(t_back_l, min(t_ceil_l, t_flr_l));
                let p_in = in.world + rd_l * t_hit_l;
                let d_in = t_hit_l * into_l;
                let u_in = dot(p_in.xz, tw_g);
                // Calibrated low interior exposure scale so walls/floor stay deep smoked shadow (~20 sRGB)
                // while small warm ceiling downlight discs glint cleanly at the top soffit (card3 target).
                let lob_scale = mix(0.28, 0.14, smoothstep(0.24, 0.55, look.sun.y)) / max(look.key.w, 1.0);
                var lob_rad = vec3<f32>(0.0);
                if (t_ceil_l <= t_back_l && t_ceil_l <= t_flr_l) {
                    let g_u = (fract(u_in / 3.4) - 0.5) * 3.4;
                    let g_d = (fract(d_in / 3.0) - 0.5) * 3.0;
                    let d_lamp = length(vec2<f32>(g_u, g_d));
                    let in_span = smoothstep(0.75, 1.40, d_in) * (1.0 - smoothstep(5.4, 7.0, d_in));
                    let disc = (1.0 - smoothstep(0.075, 0.155, d_lamp)) * in_span;
                    let halo = exp(-d_lamp * d_lamp * 3.6) * 0.032 * in_span;
                    let ceil_base = vec3<f32>(0.008, 0.006, 0.004) * (1.0 - 0.45 * clamp(d_in / lob_d, 0.0, 1.0));
                    lob_rad = (ceil_base + vec3<f32>(1.00, 0.82, 0.54) * (disc * 0.72 + halo)) * lob_scale;
                } else if (t_flr_l < t_back_l) {
                    let f_pool = exp(-pow((fract(u_in / 3.4) - 0.5) * 2.6, 2.0)) * (1.0 - clamp(d_in / lob_d, 0.0, 1.0));
                    lob_rad = (vec3<f32>(0.005, 0.004, 0.003) + vec3<f32>(0.007, 0.005, 0.003) * f_pool) * lob_scale;
                } else {
                    let h_in = clamp((p_in.y - objects[in.object].min.y) / 5.2, 0.0, 1.0);
                    let pil = 0.80 + 0.20 * smoothstep(0.15, 0.35, abs(fract(u_in / 3.4) - 0.5));
                    let wash = exp(-pow(1.0 - h_in, 2.0) * 3.4) * 0.009;
                    lob_rad = (vec3<f32>(0.008, 0.006, 0.004) * (0.55 + 0.45 * h_in) + vec3<f32>(1.00, 0.78, 0.48) * wash) * pil * lob_scale;
                }
                let edge_v = smoothstep(0.0, 0.22, h_lob) * smoothstep(5.35, 4.95, h_lob);
                rm_emit = rm_emit + lob_rad * mix(0.45, 1.0, edge_v);
            }
        }
// sf:end
// sf:PALM_LEAF_LIGHT&!PHOTOREAL_CITY+
        // (`--palm-leaf-light`) The corridor's date palm leaflets (eo-landmarks palms.rs: the
        // reference lookdev's test above, which keeps its own palm terms) lit as a measured leaf.
        if ((lm_kind == 9u || lm_kind == 10u) && (m.flags & F_VERTEX_COLOUR) != 0u && m.params.y < 0.01 && abs(m.params.x - 0.55) < 0.015
            && s.albedo.g > s.albedo.b * 1.32 && s.albedo.g > s.albedo.r * 0.92) {
            // The leaflet's reflectance and the crown's shade, apart: the vertex colour's fall below
            // the live leaf's own colour is the crown's shade baked in, and goes to the occlusion
            // (which takes the sky's and the bounce's light, not the sun's: the shadow maps cut
            // that); the reflectance keeps the colour's chroma at a measured leaf's luminance.
            let pl_lum = max(dot(s.albedo, PL_LUMA), 1e-4);
            s.ao = s.ao * clamp(pl_lum / PL_LEAF_OWN_LUM, 0.0, 1.0);
            s.albedo = s.albedo / pl_lum * clamp(pl_lum, PL_LEAF_LUM.x, PL_LEAF_LUM.y);
            // The light through the leaflet toward the eye (pr_foliage's): T of the sun on the far
            // face (shadowed there, thinned by the clouds; a share forward in the lobe) and of the
            // sky's and the ground's light on that face, occluded as the leaf is.
            let pl_t = s.albedo * PL_LEAF_T_OVER_R;
            let pl_b = -s.n;
            let pl_l = look.key_dir.xyz;
            var pl_e = vec3<f32>(0.0);
            let pl_bl = max(dot(pl_b, pl_l), 0.0);
            if (pl_bl > 0.0 && look.sun.y > -0.02 && any(look.key.xyz > vec3<f32>(0.0))) {
                let pl_cs = dot(-v, pl_l);
                let pl_g = PL_LEAF_FWD_G;
                let pl_hg = (1.0 - pl_g * pl_g) / (4.0 * LK_PI * pow(max(1.0 + pl_g * pl_g - 2.0 * pl_g * pl_cs, 1e-4), 1.5));
                let pl_phase = (1.0 - PL_LEAF_FWD_SHARE) / LK_PI + PL_LEAF_FWD_SHARE * pl_hg;
                pl_e = look.key.xyz * (pl_bl * pl_phase * lk_shadow(in.world, pl_b) * sky_cloud_transmittance(in.world));
            }
            let pl_env = look.ambient.w * look.env_class.x;
            var pl_irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, pl_b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(pl_b) * pl_env;
            if (amb_on()) {
                pl_irr = amb_irradiance(amb_sample(in.world, pl_b), pl_b, lk_sh(pl_b) * pl_env);
            }
            var pl_ao = s.ao;
            if (frame.copy_step.z < 0.5) {
                pl_ao = pl_ao * ao_multi_bounce(ao_fetch(in.world).a);
            }
            rm_emit += pl_t * (pl_e + pl_irr * pl_ao / LK_PI);
        }
// sf:end
        // Lighting, shadows and fog: the JS game's light rig (look_light.wgsl).
        var st_unified = false;
        var st_decal_ok = false;
        var st_conc_walk = false;
        var st_plat_walk = false;
// sf:STATION+
        if ((CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_SPECIAL) && st_is_sign(in)) {
            return st_sign_light(s, m, in.material, v, n, in.world, in.color, in.ft, scan_dx, scan_dy);
        }
        if ((CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_SPECIAL) && st_baked(in)) {
            var st_s = s;
            let st_is_esc = abs(in.aux.y * 127.0 - ST_ESC_W) < 0.5;
            let st_has_tex = st_tex(in.material).layer >= 0 && cc0_on(CC0_RUN_ON) && !st_is_esc;
            // (`--subway-art`) the station's 4K CC0 textures, laid in world space with a seam every cell:
            // not on a moving escalator step, where they would stay put (seam line and all) as it runs.
            var st_scuff = -1.0;
            if (!st_is_esc) {
                st_scuff = st_textured(&st_s, in.material, in.world, n, dpx, dpy);
            }
// sf:STATION&ESCALATORS+
            if (st_is_esc) {
                // Grooved anodized cast-aluminium tread & cleated riser detail for moving interior escalator steps
                esc_step_finish(&st_s, in.world, st_s.n, dpx, dpy);
            }
// sf:STATION+
            if (!iv_enabled()) {
                return st_baked_light(st_s, m, v, n, in.world, in.color, dpx, dpy, st_scuff, st_is_esc, st_has_tex); // legacy `--no-interior-volumes` kill-switch
            }
            // Unified multi-volume PBR path: preserve tactile/floor-scuff/brushed-metal micro-detail,
            // feed retuned low-frequency Cycles bounce as GTAO-attenuated indirect irradiance, and
            // fall through to unified `look_light()` (live clustered shadowed practicals, parallax
            // interior cubemaps, SSR, real Fresnel glass, subterranean depth haze, and HDR bloom).
            let st_rel_xz = in.world.xz - ST_ORIGIN;
            let st_along = dot(st_rel_xz, ST_AXIS);
            let st_across = dot(st_rel_xz, vec2<f32>(-ST_AXIS.y, ST_AXIS.x));
            let st_on_conc = in.world.y >= ST_LEVEL_Y.x - 0.35;
            let st_half_w = select(ST_HALF_W.y, ST_HALF_W.x, st_on_conc);
            let st_fw = length(dpx) + length(dpy);
            // Heights over the floors under the point (`st_floor_dy`) & below the ceiling.
            let st_under = st_floor_dy(in.world.y, st_across);
            let st_dy_floor = st_under.x;
            let st_dy_lvl = min(st_under.x, st_under.y);
            let st_lvl_ceil = st_ceil_at(in.world.y, st_along, st_across);
            let st_dy_ceil = max(st_lvl_ceil - in.world.y, 0.0);
            let st_keep_fine = 1.0 - smoothstep(0.0025, 0.018, st_fw);
            // Distance from concourse level -1 floor/ceiling midpoint (`v_mid_fl = -0.477` vs
            // `ST_ORIGIN` outline midpoint `v_mid_out = -0.404` -> `+0.0725 m` offset), aligning
            // both North (`v = +7.52`) and South (`v = -8.48`) piers/barriers to exactly `8.00 m`.
            let st_v_rel = abs(st_across + 0.0725);
            // Walkable marble/granite floors: human commuter wear lanes, anisotropic micro-scratches,
            // darkened 1.22 m hairline stone joints, and damp reflective recesses catching SSR/RT light.
            let st_is_walk_floor = !st_is_esc && st_s.metal < 0.15 && st_s.alpha > 0.95 && n.y > 0.80 && st_dy_floor < 0.18;
            let st_is_tactile = !st_on_conc && st_dy_floor < 0.14 && m.base.r > 0.55 && m.base.g > 0.30 && m.base.b < 0.15;
            let st_gi_plat_floor = (SF_RADIANCE_CACHE || SF_HYBRID_REFLECT) && !st_on_conc && !st_is_tactile;
            if (st_is_walk_floor && (st_s.rough < 0.72 || (st_gi_plat_floor && st_s.rough < 0.96))) {
                let st_lane = select(
                    smoothstep(0.6, 1.6, abs(st_across)) * (1.0 - smoothstep(2.6, 3.6, abs(st_across))),
                    smoothstep(0.3, 1.2, abs(st_across)) * (1.0 - smoothstep(4.5, st_half_w, abs(st_across))),
                    st_on_conc
                );
                let st_sm = st_noise(vec2<f32>(st_along * 0.35 + 1.3, st_across * 0.75 + 4.7));
                let st_sf = st_noise(vec2<f32>(st_along * 1.9 + 7.1, st_across * 2.4 + 2.9));
                let st_sc = 0.65 * st_sm + 0.35 * st_sf;
                let st_sg = select(0.08, st_scuff, st_scuff >= 0.0);
                if (SF_STATION_PATINA) {
                    // Multi-walk foot patina & scratches of time: worn smoother glossy tracks along main
                    // commuter paths vs matte micro-scratched / heel-scuffed patches + damp low recesses.
                    let scr_1 = (st_noise(vec2<f32>(st_along * 14.0 + st_across * 3.2, st_across * 2.6 - st_along * 0.8)) - 0.5) * st_keep_fine;
                    let scr_2 = (st_noise(vec2<f32>(st_along * 4.5 - st_across * 16.0, st_across * 11.5 + st_along * 2.1)) - 0.5) * st_keep_fine;
                    let scratch_m = abs(scr_1) * 0.65 + abs(scr_2) * 0.45;
                    let heel_scuff = smoothstep(0.62, 0.88, st_sf * 0.6 + st_noise(vec2<f32>(st_along * 5.4, st_across * 5.8)) * 0.4) * (0.35 + 0.65 * st_lane);
                    // Subtle architectural hairline joints aligned with `st_textured` 1.22 m (4 ft) stone seams
                    // (phase-aligned via `+ 0.5` so seams never bisect slabs into bathroom tiles!).
                    let j_u = abs(fract(st_along / 1.22 + 0.5) - 0.5) * 1.22;
                    let j_v = abs(fract(st_across / 1.22 + 0.5) - 0.5) * 1.22;
                    let j_d = min(j_u, j_v);
                    let j_lo = select(0.0018, 0.0012, st_on_conc);
                    let j_hi = select(0.0060 + st_fw * 0.45, 0.0038 + st_fw * 0.40, st_on_conc);
                    let j_grime = (1.0 - smoothstep(j_lo, j_hi, j_d)) * (1.0 - smoothstep(0.004, 0.024, st_fw));
                    // Subtle recessed moisture variation restricted to lower platform gutters/drains
                    // (`st_on_conc` stays dry satin-honed stone with zero wet-puddle blotches).
                    let edge_wet = smoothstep(st_half_w * 0.65, st_half_w * 0.98, abs(st_across));
                    let dp0 = st_noise(vec2<f32>(st_along * 0.22 + 3.1, st_across * 0.28 + 8.4));
                    let dp1 = st_noise(vec2<f32>(st_along * 0.92 + 1.7, st_across * 1.05 + 5.2));
                    let damp_w = select(
                        smoothstep(0.60, 0.82, 0.70 * dp0 + 0.30 * dp1 + 0.11 * edge_wet + 0.06 * j_grime) * 0.28,
                        0.0,
                        st_on_conc
                    );
                    let foot_polish = st_lane * smoothstep(0.28, 0.72, st_sm);
                    let is_conc_granite = st_on_conc && st_v_rel > 7.95 && st_s.albedo.r < 0.36;
                    let is_conc_marble = st_on_conc && st_v_rel <= 8.05 && st_s.albedo.r > 0.42;
                    let fl_wear_k = select(1.0, 0.45, is_conc_marble);
                    var fl_col = st_s.albedo * (1.0 - 0.08 * fl_wear_k * st_lane * st_sc) * (1.0 - 0.11 * fl_wear_k * heel_scuff);
                    var gran_r = 0.0;
                    if (is_conc_granite) {
                        // Refined dusty rose-taupe Carnelian granite mineral balance (`corridor.jpg` R/B ~ 1.37)
                        // layered with fwidth-filtered crystalline feldspar/quartz/biotite micro-texture.
                        let gran = st_carnelian_grain(vec2<f32>(st_along, st_across), st_fw);
                        fl_col = fl_col * vec3<f32>(1.03, 1.00, 0.99) * gran.rgb;
                        gran_r = gran.w;
                    } else if (is_conc_marble) {
                        // Crisp cool-white Vermont marble paid-hall floor (`corridor.jpg` left, R/B ~ 0.96).
                        fl_col = fl_col * vec3<f32>(0.985, 1.00, 1.025);
                    }
                    fl_col = fl_col * (1.0 + 0.055 * scr_1 - 0.060 * scratch_m) * (1.0 - select(0.20, 0.06, st_on_conc) * j_grime);
                    fl_col = fl_col * mix(1.0, select(0.74, select(0.85, 0.93, is_conc_marble), st_on_conc), damp_w);
                    st_s.albedo = max(fl_col, vec3<f32>(0.03));
                    var fl_r = clamp(
                        st_s.rough
                            + (st_sc - 0.45) * max(st_sg, 0.15) * (0.40 + 0.60 * st_lane)
                            - select(0.12, 0.15, st_on_conc) * foot_polish
                            + 0.13 * heel_scuff
                            + 0.08 * scr_1
                            + select(0.22, 0.09, st_on_conc) * j_grime,
                        0.19,
                        select(0.86, 0.42, st_on_conc)
                    );
                    if (is_conc_granite) {
                        // Dry satin-honed Carnelian granite corridor sheen (`0.21..0.31` across the full
                        // corridor width, with hairline joints rougher) so poster & ceiling slides stay
                        // silky like `corridor.jpg` without wet-mirror blotches.
                        let walk_center = exp(-pow((st_v_rel - 11.0) / 2.65, 2.0));
                        let honed_r = 0.255 + 0.042 * (st_sc - 0.5) - 0.030 * walk_center - 0.018 * foot_polish + 0.050 * j_grime + gran_r;
                        fl_r = clamp(mix(fl_r, honed_r, 0.88), 0.21, 0.31 + 0.04 * j_grime);
                    } else if (is_conc_marble) {
                        // Dry satin-waxed white Vermont marble concourse floor (`corridor.jpg` left): clean
                        // satin sheen (`0.20..0.30`) with zero puddle spots.
                        fl_r = clamp(mix(fl_r, 0.235 + 0.045 * (st_sc - 0.5) - 0.025 * foot_polish + 0.050 * j_grime, 0.78), 0.20, 0.30 + 0.04 * j_grime);
                    } else if (st_gi_plat_floor) {
                        // Burnished/worn commuter boarding & walk lanes (~0.23..0.32) vs matte platform borders
                        // and column bases (~0.56..0.68) so overhead luminaire pools, tube specular, and train
                        // doorway spill catch physically across real station concrete/granite slabs.
                        let edge_in = max(st_half_w - 0.85, 2.8);
                        let walk_band = smoothstep(0.55, 1.45, abs(st_across)) * (1.0 - smoothstep(edge_in - 0.75, edge_in + 0.15, abs(st_across)));
                        let burnish_n = clamp(0.65 * st_sm + 0.35 * st_sf, 0.0, 1.0);
                        let burnish_w = clamp(walk_band * (0.55 + 0.45 * smoothstep(0.22, 0.78, burnish_n)), 0.0, 1.0);
                        let plat_matte_r = mix(0.56, 0.68, st_sc);
                        let plat_burnish_r = mix(0.23, 0.32, 1.0 - burnish_n);
                        let plat_target_r = mix(plat_matte_r, plat_burnish_r, burnish_w) + 0.06 * heel_scuff + 0.12 * j_grime;
                        fl_r = clamp(mix(fl_r, plat_target_r, 0.86), 0.21, 0.72);
                    }
                    fl_r = mix(fl_r, 0.21 + 0.06 * st_sf, damp_w);
                    st_s.rough = clamp(fl_r, 0.19, 0.92);
                    st_s.ao = st_s.ao * (1.0 - select(0.26, 0.16, st_on_conc) * damp_w) * (1.0 - select(0.22, 0.07, st_on_conc) * j_grime) * (1.0 - 0.06 * heel_scuff);
                } else if (st_gi_plat_floor) {
                    let edge_in = max(st_half_w - 0.85, 2.8);
                    let walk_band = smoothstep(0.55, 1.45, abs(st_across)) * (1.0 - smoothstep(edge_in - 0.75, edge_in + 0.15, abs(st_across)));
                    let burnish_n = clamp(0.65 * st_sm + 0.35 * st_sf, 0.0, 1.0);
                    let burnish_w = clamp(walk_band * (0.55 + 0.45 * smoothstep(0.22, 0.78, burnish_n)), 0.0, 1.0);
                    let plat_matte_r = mix(0.56, 0.68, st_sc);
                    let plat_burnish_r = mix(0.23, 0.32, 1.0 - burnish_n);
                    st_s.rough = clamp(mix(st_s.rough, mix(plat_matte_r, plat_burnish_r, burnish_w), 0.86), 0.21, 0.72);
                    st_s.albedo = st_s.albedo * (1.0 - 0.045 * walk_band * st_sc);
                } else {
                    st_s.rough = clamp(st_s.rough + (st_sc - 0.35) * st_sg * (0.35 + 0.65 * st_lane), 0.10, 0.75);
                    st_s.albedo = st_s.albedo * (1.0 - 0.045 * st_lane * st_sc);
                }
            }
            // Interior concrete/stone stairs (strictly between lower levels -3/-2/-1 along the central
            // stairwell spine — NEVER applied to concourse walls, Restrooms/plaza walls, or trackside walls!).
            if (SF_STATION_PATINA && !st_is_esc && !st_on_conc && st_s.metal < 0.20 && st_s.alpha > 0.95 && st_dy_floor >= 0.18 && st_dy_floor <= 4.6 && st_dy_ceil > 0.65 && abs(st_across) < 3.4) {
                let is_tread = n.y > 0.82;
                let faces_along = abs(dot(n.xz, ST_AXIS)) > 0.86;
                let is_riser = abs(n.y) < 0.22 && faces_along;
                if (is_tread) {
                    let s_id = floor(in.world.y / 0.165);
                    let tr_f = fract(st_along / 0.286);
                    let tr_n = st_noise(vec2<f32>(st_along * 2.6 + s_id * 1.9, st_across * 3.1 + 4.2));
                    let tr_scr = (st_noise(vec2<f32>(st_along * 24.0, st_across * 5.0)) - 0.5) * st_keep_fine;
                    let tr_crev = 1.0 - smoothstep(0.0, 0.24, tr_f);
                    let tr_nose = smoothstep(0.74, 0.96, tr_f);
                    let step_v = 0.93 + 0.13 * st_noise(vec2<f32>(s_id * 1.7, 3.3));
                    st_s.albedo = max(st_s.albedo * step_v * (1.0 - 0.16 * tr_n) * (1.0 - 0.22 * tr_crev) * (1.0 - 0.10 * tr_nose) * (1.0 + 0.08 * tr_scr), vec3<f32>(0.03));
                    st_s.rough = clamp(mix(0.78, 0.38, tr_n) + 0.14 * tr_crev + 0.09 * tr_scr - 0.06 * tr_nose, 0.30, 0.95);
                    st_s.ao = st_s.ao * (1.0 - 0.38 * tr_crev) * (1.0 - 0.10 * tr_n);
                } else if (is_riser) {
                    let r_h = fract(st_dy_floor / 0.165);
                    let r_bot = 1.0 - smoothstep(0.0, 0.26, r_h);
                    let r_scuff = smoothstep(0.54, 0.88, st_noise(vec2<f32>(st_across * 16.0 + st_along * 3.1, r_h * 4.5))) * smoothstep(0.06, 0.28, r_h) * (1.0 - smoothstep(0.55, 0.88, r_h));
                    st_s.albedo = max(st_s.albedo * (1.0 - 0.20 * r_bot) * (1.0 - 0.18 * r_scuff), vec3<f32>(0.03));
                    st_s.ao = st_s.ao * (1.0 - 0.32 * r_bot) * (1.0 - 0.12 * r_scuff);
                }
            }
            // Grounded player contact shadow on floors, landings, and stairs.
            if (SF_LANDMARK_ACCESS && n.y > 0.45 && st_s.alpha > 0.95) {
                st_s.ao = st_s.ao * mix(0.24, 1.0, deck_player_occlusion(in.world, n));
            }
            // Vertical station walls, columns & precast surfaces (`--station-patina`): grounded floor-contact
            // AO, baseboard mop/boot grime, ceiling-cove & pier-soffit darkening, human hand-rub sheen & weathering.
// sf:STATION&PHYSICAL_MATERIALS+
            // Deck heights approximate the foot of a wall. Continuous metal
            // surfaces crossing levels have no contact at those planes.
            let st_wall_finish = st_s.metal < 0.20;
// sf:STATION&!PHYSICAL_MATERIALS+
            let st_wall_finish = true;
// sf:STATION+
            if (SF_STATION_PATINA && st_wall_finish && abs(n.y) < 0.78 && st_s.alpha > 0.95) {
                let is_conc_vert_granite = st_on_conc && st_s.metal < 0.20 && st_s.albedo.r > 0.08 && st_s.albedo.r < 0.35 && st_s.albedo.r > st_s.albedo.b * 1.06;
                let clean_corr_wall = is_conc_vert_granite && st_v_rel > 12.2;
                let c_tight = 0.38 + 0.62 * smoothstep(0.0, select(0.22, 0.15, clean_corr_wall), st_dy_lvl);
                let c_soft = select(
                    0.86 + 0.14 * smoothstep(0.0, 0.68, st_dy_lvl),
                    0.94 + 0.06 * smoothstep(0.0, 0.42, st_dy_lvl),
                    clean_corr_wall
                );
                // Crisp ceiling-reveal contact AO at the dropped 3.55 m corridor ceiling (`st_v_rel > 7.40`)
                // plus soffit-contact AO where 1.10 m square piers meet the 2.70 m fascia beam soffit.
                let corr_dy_ceil = select(
                    st_dy_ceil,
                    min(st_dy_ceil, abs(3.55 - st_dy_lvl)),
                    st_on_conc && st_v_rel > 7.40 && st_dy_lvl <= 3.60
                );
                let c_ceil = 0.76 + 0.24 * smoothstep(0.0, 0.42, corr_dy_ceil);
                let pier_top_ao = select(
                    1.0,
                    0.74 + 0.26 * smoothstep(0.0, 0.24, max(2.70 - st_dy_lvl, 0.0)),
                    st_on_conc && st_v_rel > 7.40 && st_v_rel < 8.62 && st_dy_lvl > 2.30 && st_dy_lvl <= 2.72
                );
                // Physically motivated parabolic-louver shielding cutoff near the 3.55 m corridor ceiling:
                // keeps the 1.10 x 0.85 m granite fascia beam deeply sculpted dark umber (`Y ~ 45..60`,
                // `corridor.jpg`) and smoothly rolls the upper outer granite wall (`> 2.45 m`) into the
                // dark 6 cm ceiling shadow reveal without periodic overhead light scallops.
                var c_louver_cut = 1.0;
                var louver_rough_add = 0.0;
                if (is_conc_vert_granite) {
                    if (st_v_rel > 7.35 && st_v_rel < 8.70) {
                        let beam_band = smoothstep(2.62, 2.78, st_dy_lvl) * (1.0 - smoothstep(3.56, 3.66, st_dy_lvl));
                        let beam_top = smoothstep(2.70, 3.52, st_dy_lvl);
                        c_louver_cut = mix(1.0, mix(0.24, 0.15, beam_top), beam_band);
                        louver_rough_add = 0.08 * beam_band;
                    } else if (st_v_rel > 12.60) {
                        let wall_top = smoothstep(2.45, 3.48, st_dy_lvl) * (1.0 - smoothstep(3.56, 3.66, st_dy_lvl));
                        c_louver_cut = mix(1.0, 0.34, wall_top * wall_top);
                        louver_rough_add = 0.12 * wall_top;
                    }
                }
                st_s.ao = st_s.ao * c_tight * c_soft * c_ceil * pier_top_ao * c_louver_cut;
                if (st_s.metal < 0.20) {
                    if (st_dy_lvl < 0.44) {
                        let base_h = select(0.40, 0.22, clean_corr_wall);
                        let base_m = (1.0 - smoothstep(0.0, base_h, st_dy_lvl)) * select(1.0, 0.32, clean_corr_wall);
                        let mop = st_noise(vec2<f32>(st_along * 1.2 + st_across * 1.2 + 3.4, st_dy_lvl * 5.2 + 1.2));
                        st_s.albedo = st_s.albedo * (1.0 - 0.18 * base_m * (0.50 + 0.50 * mop));
                        st_s.rough = clamp(st_s.rough + 0.14 * base_m, 0.04, 0.98);
                    }
                    // Refined deep umber-rose Carnelian granite tone + multi-scale crystalline mineral speckle
                    // on concourse walls, 1.10 m structural piers & 0.85 m fascia beams (`corridor.jpg`).
                    if (is_conc_vert_granite) {
                        let gran_p = select(
                            vec2<f32>(st_along, in.world.y),
                            vec2<f32>(st_across, in.world.y),
                            abs(dot(n.xz, ST_AXIS)) > 0.5
                        );
                        let gran = st_carnelian_grain(gran_p, st_fw);
                        st_s.albedo = max(st_s.albedo * vec3<f32>(1.03, 1.00, 0.98) * gran.rgb, vec3<f32>(0.025));
                        st_s.rough = clamp(st_s.rough - 0.04 + gran.w + louver_rough_add, 0.24, 0.48);
                    }
                    // Subtle waist/hand-height human rub patina (0.85..1.38 m) on granite & concrete columns/walls.
                    // (hands reach from a floor, not from the track bed)
                    let hand_band = smoothstep(0.75, 1.05, st_dy_floor) * (1.0 - smoothstep(1.18, 1.48, st_dy_floor));
                    if (hand_band > 0.01) {
                        let rub_n = smoothstep(0.38, 0.80, st_noise(vec2<f32>((st_along + st_across) * 1.4, st_dy_lvl * 3.1)));
                        st_s.rough = clamp(st_s.rough - 0.14 * hand_band * rub_n, 0.22, 0.96);
                        st_s.albedo = st_s.albedo * (1.0 - 0.05 * hand_band * rub_n);
                    }
                    // Subtle vertical moisture & mineral patina on lower Muni & BART concrete track walls.
                    if (!st_on_conc && abs(n.y) < 0.35 && st_s.albedo.r > 0.34) {
                        let streak = st_noise(vec2<f32>(st_along * 1.45 + 2.3, in.world.y * 0.30 + 5.1));
                        let low_w = 1.0 - smoothstep(0.0, 2.4, st_dy_lvl);
                        st_s.albedo = st_s.albedo * (0.92 + 0.14 * streak) * (1.0 - 0.18 * low_w * streak);
                        st_s.rough = clamp(st_s.rough + 0.10 * low_w * (streak - 0.4), 0.22, 0.96);
                    }
                }
            }
            // Downward-facing Carnelian granite fascia beam soffits (`y_rel = 2.70 m`, `st_v_rel ∈ [7.45, 8.55]`):
            // matching multi-scale crystalline granite speckle & rich deep umber roughness.
            if (SF_STATION_PATINA && st_on_conc && n.y <= -0.78 && st_s.alpha > 0.95 && st_s.metal < 0.20 && st_s.albedo.r > 0.08 && st_s.albedo.r < 0.35 && st_s.albedo.r > st_s.albedo.b * 1.06) {
                let gran = st_carnelian_grain(vec2<f32>(st_along, st_across), st_fw);
                st_s.albedo = max(st_s.albedo * vec3<f32>(1.03, 1.00, 0.98) * gran.rgb, vec3<f32>(0.025));
                st_s.rough = clamp(st_s.rough - 0.04 + gran.w, 0.24, 0.44);
            }
            // Brushed 304 stainless hardware subtle directional grain (+ human micro-scratches & touch polish).
            if (st_s.metal > 0.5 && st_s.alpha > 0.95) {
                let u_m = st_along + st_across;
                let fine_g = (st_noise(vec2<f32>(u_m / 0.0028, in.world.y / 0.18)) - 0.5) * (1.0 - smoothstep(0.0012, 0.006, st_fw));
                let mid_g = (st_noise(vec2<f32>(u_m / 0.016, in.world.y / 0.48)) - 0.5) * (1.0 - smoothstep(0.006, 0.028, st_fw));
                let pm = st_noise(vec2<f32>(u_m * 0.55, in.world.y * 0.55) + vec2<f32>(3.7, 8.1)) - 0.5;
                var gs = 0.45 * fine_g + 0.35 * mid_g + 0.20 * pm;
                if (SF_STATION_PATINA) {
                    let m_scr = (st_noise(vec2<f32>(u_m * 19.0 + in.world.y * 7.0, in.world.y * 3.5)) - 0.5) * st_keep_fine;
                    let m_smudge = st_noise(vec2<f32>(u_m * 1.8 + 4.1, in.world.y * 2.2 + 1.5)) - 0.5;
                    gs = gs + 0.35 * m_scr + 0.22 * m_smudge;
                    st_s.rough = clamp(st_s.rough + 0.085 * gs, 0.14, 0.68);
                } else {
                    st_s.rough = clamp(st_s.rough + 0.045 * gs, 0.16, 0.68);
                }
                st_s.albedo = st_s.albedo * (1.0 + 0.06 * gs);
            }
            // Preserve textured emissive tint & AgX balance on backlit panels while keeping tubes/LEDs HDR for bloom.
            let st_max_e = max(m.emissive.r, max(m.emissive.g, m.emissive.b));
            let st_v_ceil = st_v_rel;
            if (SF_STATION_PATINA && st_on_conc && n.y < -0.82 && st_v_ceil > 8.45 && st_dy_lvl > 3.25 && st_dy_lvl < 4.55 && st_s.metal > 0.45 && st_max_e < 2.5) {
                // Iconic Embarcadero concourse dropped 3.55 m backlit silver aluminum parabolic egg-crate
                // ceiling (`corridor.jpg` upper-right): anisotropically filtered 36 mm metallic pewter grid
                // with continuous longitudinal fluorescent plenum strips glowing through open cells along
                // `st_v_ceil ∈ [9.3, 12.6]` and dark gleaming silver shadow against the 8.55 m beam & 13.44 m wall.
                let st_ac_ax = vec2<f32>(-ST_AXIS.y, ST_AXIS.x);
                let fw_u = abs(dot(dpx.xz, ST_AXIS)) + abs(dot(dpy.xz, ST_AXIS));
                let fw_v = abs(dot(dpx.xz, st_ac_ax)) + abs(dot(dpy.xz, st_ac_ax));
                let keep_u = 1.0 - smoothstep(0.009, 0.034, fw_u);
                let keep_v = 1.0 - smoothstep(0.009, 0.034, fw_v);
                let cell_p = 0.036;
                let lu = abs(fract(st_along / cell_p) - 0.5) * cell_p;
                let lv = abs(fract(st_across / cell_p) - 0.5) * cell_p;
                let rib_u = (1.0 - smoothstep(0.0018, 0.0052 + fw_u * 0.45, lu)) * keep_u;
                let rib_v = (1.0 - smoothstep(0.0018, 0.0052 + fw_v * 0.45, lv)) * keep_v;
                let rib = max(rib_u, rib_v);
                let seam_u = (1.0 - smoothstep(0.003, 0.009 + fw_u * 0.45, abs(fract(st_along / 1.22 + 0.5) - 0.5) * 1.22)) * (1.0 - smoothstep(0.018, 0.08, fw_u));
                let seam_v = (1.0 - smoothstep(0.003, 0.009 + fw_v * 0.45, abs(fract(st_across / 1.22 + 0.5) - 0.5) * 1.22)) * (1.0 - smoothstep(0.018, 0.08, fw_v));
                let seam = max(seam_u, seam_v);
                // Continuous twin longitudinal fluorescent plenum runs across `st_v_ceil ∈ [9.3, 12.6]`,
                // dropping cleanly to dark silver shadow against the granite beam (8.55) & outer wall (13.44).
                let edge_in = smoothstep(8.62, 9.35, st_v_ceil);
                let edge_out = 1.0 - smoothstep(12.50, 13.34, st_v_ceil);
                let tube_a = exp(-pow((st_v_ceil - 10.15) / 0.66, 2.0));
                let tube_b = exp(-pow((st_v_ceil - 11.75) / 0.72, 2.0));
                let strip_v = clamp(0.24 + 0.84 * max(tube_a, tube_b) + 0.14 * min(tube_a, tube_b), 0.0, 1.18);
                let bay_u = 0.86 + 0.14 * pow(0.5 + 0.5 * cos(st_along * (6.2831853 / 4.8)), 1.25);
                let plenum = edge_in * edge_out * strip_v * bay_u;
                // Energy-conserving parabolic louver transmission: dark specular pewter ribs framing bright
                // glistening warm-neutral silver-white fluorescent open cells (`corridor.jpg` upper-right).
                let view_up = pow(clamp(abs(v.y), 0.16, 1.0), 0.34);
                let trans_u = mix(0.74, 1.0 - 0.88 * rib_u, keep_u);
                let trans_v = mix(0.74, 1.0 - 0.88 * rib_v, keep_v);
                let open_cell = trans_u * trans_v * (1.0 - 0.36 * seam);
                let louver_glow = (0.065 + 2.28 * plenum * view_up) * open_cell;
                m.emissive = vec4<f32>(vec3<f32>(1.00, 0.99, 0.96) * louver_glow * (1.0 - look.sources.x), m.emissive.w);
                let rib_vis = max(rib, seam * 0.75);
                st_s.albedo = mix(vec3<f32>(0.52, 0.53, 0.55), vec3<f32>(0.22, 0.23, 0.25), rib_vis);
                st_s.rough = clamp(mix(0.28, 0.13, rib_vis), 0.11, 0.36);
            } else if (st_max_e > 0.001) {
                var st_emit = select(
                    m.emissive.rgb,
                    m.emissive.rgb * clamp(st_s.albedo / max(m.base.rgb, vec3<f32>(0.04)), vec3<f32>(0.0), vec3<f32>(2.4)),
                    any(abs(st_s.albedo - m.base.rgb) > vec3<f32>(0.005))
                );
                if (st_max_e < 2.4 && abs(n.y) < 0.35 && st_s.metal < 0.2 && st_s.alpha > 0.95) {
                    let e_luma = dot(st_emit, vec3<f32>(0.2126, 0.7152, 0.0722));
                    st_emit = st_emit / (1.0 + 0.22 * e_luma);
                }
                m.emissive = vec4<f32>(st_emit, m.emissive.w);
            }
            // Ensure transparent architectural glass enters physical Fresnel glass shading.
            if (st_s.alpha < 0.95 && (m.flags & F_GLASS) == 0u) {
                m.flags = m.flags | F_GLASS | F_BLEND;
            }
            if (SF_STATION_PATINA) {
                // Strip flat room-filling Cycles ambient wash while retaining physically grounded indirect
                // radiosity: bright cool-white paid marble floor & soffit/skylight-coffer bounce (`Y ~ 180-240`,
                // `corridor.jpg` left) contrasting cleanly across the 8.00 m glass/pier boundary against warm
                // Carnelian granite corridor bounce (`Y ~ 111`) and deeply sculpted dark granite piers/beams.
                let bake_l = dot(in.color, vec3<f32>(0.2126, 0.7152, 0.0722));
                let contrast_k = clamp(pow(clamp(bake_l * 0.78, 0.0, 1.5), 1.20) / max(bake_l, 0.08), 0.36, 1.25);
                if (st_on_conc && st_wall_finish) {
                    let in_marble_hall = 1.0 - smoothstep(7.75, 8.25, st_v_ceil);
                    let pale_surf = smoothstep(0.38, 0.55, st_s.albedo.r);
                    let is_conc_ceil_white = in_marble_hall * pale_surf * smoothstep(-0.08, 0.52, -n.y);
                    // Preserve off-screen 3-bounce Cycles radiosity on lower outer corridor granite
                    // walls (below posters, `y_rel = 0.15..2.35 m`, real `corridor.jpg` Y ~ 83) and
                    // outer floor margins while keeping `0..0.15 m` floor-contact shadow tight and
                    // the `2.70..3.55 m` granite fascia beam deeply sculpted (`Y ~ 45..55`).
                    let low_outer_wall = smoothstep(12.2, 13.0, st_v_ceil) * smoothstep(0.06, 0.22, st_dy_lvl) * (1.0 - smoothstep(1.90, 2.50, st_dy_lvl)) * (1.0 - abs(n.y));
                    let wall_k = mix(0.068, 0.295, low_outer_wall);
                    let base_k = mix(wall_k, 0.210, is_conc_ceil_white);
                    let near_glass = (1.0 - smoothstep(8.10, 9.65, st_v_ceil)) * (1.0 - in_marble_hall);
                    let corr_edge_b = smoothstep(11.3, 12.9, st_v_ceil) * 0.118 + near_glass * 0.088;
                    let gran_fl_k = 0.128 + corr_edge_b;
                    let floor_k = select(base_k, mix(gran_fl_k, 0.425, in_marble_hall), n.y > 0.72);
                    let glass_cool = near_glass * select(0.0, 0.55, n.y > 0.72);
                    let corr_tint = mix(
                        mix(vec3<f32>(1.02, 0.99, 0.96), vec3<f32>(0.94, 0.99, 1.07), glass_cool),
                        vec3<f32>(0.965, 0.995, 1.035),
                        in_marble_hall
                    );
                    iv_baked_irr = in.color * corr_tint * (floor_k * LK_PI * contrast_k);
                } else {
                    let dir_b = mix(0.72, 1.18, clamp(-n.y * 0.5 + 0.5, 0.0, 1.0));
                    iv_baked_irr = in.color * (0.088 * LK_PI * dir_b * contrast_k);
                }
            } else {
                iv_baked_irr = in.color * (0.34 * LK_PI);
            }
            s = st_s;
            n_light = n;
            st_unified = true;
            st_decal_ok = !st_is_esc && s.alpha > 0.95 && (m.flags & F_GLASS) == 0u;
            st_conc_walk = SF_STATION_PATINA && st_on_conc && n.y > 0.80 && st_s.metal < 0.15 && st_s.alpha > 0.95;
            st_plat_walk = st_gi_plat_floor && st_is_walk_floor;
        }
// sf:end
// sf:WORLD_DECALS_STATION+
        if (CC0_WORLD_DECALS && st_decal_ok) {
            let st_pre_decal_r = s.rough;
            let st_pre_decal_a = s.albedo;
            cc0_station_decals(&s, in.world, n, dpx, dpy);
            if (st_conc_walk) {
                // Keep subtle floor wear organic on satin-honed concourse stone without sharp
                // matte rectangular decal cutouts interrupting glossy reflections.
                s.rough = clamp(s.rough, st_pre_decal_r - 0.025, min(st_pre_decal_r + 0.055, 0.34));
                s.albedo = mix(st_pre_decal_a, s.albedo, 0.45);
            } else if (st_plat_walk) {
                // Preserve burnished commuter walk-lane sheen under station decals while keeping subtle wear.
                s.rough = clamp(s.rough, st_pre_decal_r - 0.03, min(st_pre_decal_r + 0.10, 0.72));
            }
        }
// sf:end
// sf:WORLD_DECALS_PLAZA+
        if (CC0_WORLD_DECALS && !esc_step_frag && !st_unified && !lm_is_surf && (lm_kind == 9u || lm_kind == 10u) && (m.flags & (F_GLASS | F_BLEND)) == 0u) {
            cc0_plaza_decals(&s, in.world, n, dpx, dpy);
        }
// sf:end
// sf:GLOBAL_PATINA+
        // (`--global-patina`) Engine-wide material-class & geometric surface patina.
        // Skips `st_unified` when `SF_STATION_PATINA` is also active so Embarcadero's
        // calibrated granite, marble & louver finishes compose cleanly with zero double-darkening.
        if (SF_GLOBAL_PATINA && !(st_unified && SF_STATION_PATINA) && (!st_unified || st_decal_ok)
            && !gp_is_esc && !lm_road_or_marking && !fc_on && !sgn_on && !house_finish
            && (!SF_HOUSE || (objects[in.object].kind & 0xfffffe00u) == 0u)
            && !sx_in_bore(in.object)) {
            let gp_acc = SF_LANDMARK_ACCESS && CITY_CLASS != CITY_SPECIAL && (lm_kind == 9u || lm_kind == 10u);
            cc0_global_patina(&s, m, in.material, in.world, n, dpx, dpy, in.object, gp_acc, st_unified);
        }
// sf:end
        if (!st_unified && sx_in_bore(in.object)) {
            n_light = n;
            use_bore = true; // a tunnel bore's paint and luminaire (structures.wgsl)
        } else if (!st_unified) {
            if SF_HOUSE && (m.flags & F_JOINERY_LIGHT) != 0u && frame.copy_step.z < .5 {
                // (the playable house) source-lit joinery: its baked finish traced through the windows
                let finish = (m.flags >> 8u) & 7u;
                joinery_diffuse = window_trace(in.world + .012*n, -n, .024, finish);
            }
            // (`--far-street-light`) past the frame's lamp lights, a street lit from its lamps' pools.
            let street_kind = objects[in.object].kind & 255u;
            if (street_kind == 6u || street_kind == 7u || street_kind == 2u) {
                rm_emit += s.albedo * lk_far_street_light(in.world, frame.cam_pos.xyz);
            }
        }
    }
    } // end general/landmark/special surface branch

    // Single unified tunnel-mouth / look_light exit so Metal compiles one copy of look_light.
    var bore_interior = vec4<f32>(0.0);
    var bore_mix = -1.0;
    if (use_bore) {
        let kind = objects[in.object].kind;
        let d = sx_portal_depth(in.object, in.world);
        bore_interior = sx_bore_light_at(s, m, v, in.world, kind, d);
        // Only the continuing roadway and its paint meet an outdoor
        // surface. The enclosed lining already integrates the aperture
        // and lamps. A full outdoor environment leaks through the soffit.
        let road = sx_road_at_portal(kind, m.flags);
        if (SX_MOUTH_LIGHTING && road && d >= 0. && d < SX_PORTAL_DAY_M) {
            bore_mix = sx_portal_sky_at(d) / SX_PORTAL_SKY;
            lk_portal_weight = bore_mix;
        } else {
            return bore_interior;
        }
    }
// sf:CLADDING_FINISH+
    if (lk_sheet) {
        let rain = select(0., skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
        let coating = cladding_response(m.params.xy, cladding_weather(in.world), n_light.y, rain);
        // Keep the relative wear from the 4K surface and its tangent normals.
        s.rough = clamp(s.rough * coating.x / max(m.params.x, 0.05), 0.05, 1.);
        s.metal = coating.y;
// sf:CLADDING_FINISH&!SKIP_CLADDING_FLOOD+
        let before_flood = rm_emit;
        if (LM_V3) {
            lm_flood3(&s, m, in.world);
        } else {
            lm_flood(&s, m, in.world, n_light);
        }
        if (CL_ON) {
            rm_emit = before_flood + cl_recolor(rm_emit - before_flood, in.world, n_light, max(length(dpx), length(dpy))); // (`--city-lights`)
        }
// sf:CLADDING_FINISH+
    }
// sf:end
// sf:SMOOTH_UV+
    // Earth-wide Tag-Driven Scanned PBR & Substrate Weathering (`--tag-materials`, `--smooth-uv`):
    // - On untextured opaque world meshes: binds substrate-matched scanned CC0 triplanar micro-detail + aging/rust/patina.
    // - On tagged 4K CC0-mapped meshes (`SF_TAG_MATERIALS` + `cc0_wall_hit` + non-generic tag): layers substrate-accurate
    //   macro weathering, curvature edge wear, rust/verdigris/moss without overwriting the 4K CC0 micro-normal map.
    if (CITY_CLASS != CITY_STREET
        && CITY_CLASS != CITY_GLASS
        && (m.flags & (F_GLASS | F_BLEND | F_STREET)) == 0u
        && s.env != ENV_PARK_LAKE && s.env != ENV_INDOOR_WATER && s.env != ENV_WET_FILM) {
        var gp_stag_u = 0u;
        var gp_wear_u = 0u;
        let gp_mi_tag = in.material * 4u + 1u;
        if (gp_mi_tag < arrayLength(&cc0_mats)) {
            let gp_tag_code = u32(max(cc0_mats[gp_mi_tag].w, 0.0) + 0.5);
            gp_stag_u = (gp_tag_code >> 8u) & 0xfu;
            gp_wear_u = (gp_tag_code >> 12u) & 0x3u;
        }
        let gp_skip_tag = gp_stag_u == GP_TAG_EMISSIVE_GLASS || gp_stag_u == GP_TAG_GLASS_BLOCK || gp_stag_u == GP_TAG_FOLIAGE;
        let gp_untex = !cc0_wall_hit && (m.flags & F_TEXTURED) == 0u && m.layer < 0;
        let gp_tagged_cc0 = SF_TAG_MATERIALS && cc0_wall_hit && gp_stag_u != GP_TAG_GENERIC;
        if ((gp_untex || gp_tagged_cc0) && !gp_skip_tag) {
            let gp_fw_u = max(length(dpx), length(dpy));
            let gp_dist_u = length(frame.cam_pos.xyz - in.world);
            let gp_ob_u = objects[in.object];
            let gp_is_baked = CITY_CLASS == CITY_GENERAL && gp_ob_u.kind == 4u && abs(in.aux.y * 127.0 - 123.0) > 0.5;
            let gp_baked_curv_u = select(0.0, in.aux.y, gp_is_baked);
            var gp_scan_u = GeomScanDetail(vec3<f32>(0.0), 0.0, 1.0, 0.0);
            let gp_room = ivf_room(); // (`--indoor-finish`) no weather in a room
            // (an untagged surface takes painted iron's scan out of doors)
            if (gp_untex && !(gp_room && gp_stag_u == GP_TAG_GENERIC)) {
                gp_scan_u = geom_scanned_triplanar_detail(
                    in.world, dpx, dpy, n_light,
                    gp_fw_u, gp_dist_u, s.metal, s.rough, false, gp_stag_u,
                );
            }
            var gp_u: GeomUntexturedOut;
            if (gp_room) {
                gp_u = geom_indoor_pbr(s.n, s.albedo, s.rough, s.metal, s.ao, in.world, gp_fw_u, gp_dist_u, gp_scan_u);
            } else {
                gp_u = geom_untextured_pbr(
                    s.n, s.albedo, s.rough, s.metal, s.ao, n_light,
                    in.world, in.world, gp_fw_u, cc0_n_curv, gp_dist_u, false,
                    gp_scan_u, gp_baked_curv_u, gp_stag_u, gp_wear_u, !gp_untex,
                );
            }
            s.n = gp_u.n;
            s.albedo = gp_u.albedo;
            s.rough = gp_u.rough;
            s.metal = gp_u.metal;
            s.ao = gp_u.ao;
        }
    }
// sf:end
// sf:EDGE_ROUND|ORGANIC_WARP+
    {
        let gp_fw = max(length(dpx), length(dpy));
        let gp_dist = length(frame.cam_pos.xyz - in.world);
        let gp_ob = objects[in.object];
        let gp_kind = gp_ob.kind & 255u;
        let gp_is_glass = (m.flags & F_GLASS) != 0u || CITY_CLASS == CITY_GLASS;
        let gp_is_water = s.env == ENV_PARK_LAKE || s.env == ENV_INDOOR_WATER || s.env == ENV_WET_FILM;
        let gp_is_street = (m.flags & F_STREET) != 0u || CITY_CLASS == CITY_STREET;
        let gp_has_bounds = !gp_is_street && gp_kind != 1u;
        let gp_seed = fract(sin(f32(in.object) * 12.9898) * 43758.5453);
// sf:EDGE_ROUND+
        let gp_er = geom_edge_round(
            s.n, s.albedo, s.rough, s.ao, n_light, in.world,
            gp_ob.min, gp_ob.max, gp_fw, cc0_n_curv, gp_dist,
            gp_has_bounds, gp_is_glass, gp_is_water,
        );
        s.n = gp_er.n;
        s.albedo = gp_er.albedo;
        s.rough = gp_er.rough;
        s.ao = gp_er.ao;
// sf:EDGE_ROUND|ORGANIC_WARP+
// sf:ORGANIC_WARP+
        let gp_ow = geom_organic_warp(
            s.n, s.albedo, s.rough, s.ao, n_light, in.world,
            gp_fw, gp_dist, gp_is_glass, gp_is_street, gp_is_water, gp_seed,
        );
        s.n = gp_ow.n;
        s.albedo = gp_ow.albedo;
        s.rough = gp_ow.rough;
        s.ao = gp_ow.ao;
// sf:EDGE_ROUND|ORGANIC_WARP+
    }
// sf:end
// sf:PBR_MAPS+
    if (pbr_record != 0u && !pbr_core(pbr_record, &s, &m)) { discard; }
// sf:end
// sf:BRUSHED_METAL+
    if (brushed_tag(m.thin_absorption) && s.metal > 0.5 && (m.flags & (F_GLASS | F_BLEND)) == 0u) {
// sf:BRUSHED_METAL&UV0_MAPS+
        if ((m.flags & F_UV0_MAPS) != 0u) {
            // Pick the vertical axis of the packed island. Use only the
            // stored UVs for phase so perspective and moving doors cannot slide it.
            let du = cc0_drx * scan_dy.y - cc0_dry * scan_dx.y;
            let dv = cc0_dry * scan_dx.x - cc0_drx * scan_dy.x;
            let vertical_u = abs(du.y) > abs(dv.y);
            let axis = select(dv, du, vertical_u);
            let scale = max(m.params.w, 0.001);
            let footprint = scale * max(length(scan_dx), length(scan_dy));
            if (dot(axis, axis) > 1e-24) {
                // Identical UV layouts recur on paired leaves. The object ID
                // stays with the panel during animation and across views.
                let origin = vec2f(sky_hash1(in.object), sky_hash1(in.object + 817u));
                brushed_finish(&s, select(in.ft.yx, in.ft, vertical_u) * scale + origin, footprint, normalize(axis));
            }
        } else
// sf:BRUSHED_METAL+
        {
            brushed_local(&s, in.world, max(length(cc0_drx), length(cc0_dry)), n_light,
                          vec3f(0., 1., 0.), vec3f(1., 0., 0.));
        }
    }
// sf:end
    if (FSUN_ON && (m.flags & F_GLASS) == 0u) { facade_sun = facade_sun_at(in.world, s.n, v); }
    let lit = look_light(s, m, v, in.world, n_light, in.object);
// sf:HYBRID_ROOMS+
    if (SF_HYBRID_ROOMS && hybrid_tier_a_glass && !SF_GLASS_RT) {
        // Conserve Fresnel reflection & 44..56 m Tier B crossfade radiance under hardware ALPHA_BLENDING.
        return op_film(vec4<f32>(lit.rgb / max(lit.a, 0.08), lit.a), in.clip.xy, true);
    }
// sf:end
    if (bore_mix >= 0.0) {
        return mix(bore_interior, lit, bore_mix);
    }
// sf:SUPERMARKET+
    if ((m.flags & F_BLEND) == 0u && any(m.emissive.rgb > vec3<f32>(0.004))) {
        // Mark opaque emissive station/market luminaires & lightboxes (`0.25`) so `surfaces_ao.wgsl`
        // caps their 2-slice stochastic bounce at 3% display white (matching `SL_AO_CAP_HELD` on
        // traffic signals) instead of spraying salt-and-pepper fireflies across walls and ceilings.
        return vec4<f32>(lit.rgb, 0.25);
    }
// sf:end
    if (op_pane_row != 0u) {
        return op_film(lit, in.clip.xy, (m.flags & F_BLEND) != 0u);
    }
    return lit;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    return shade(in);
}

struct IdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

/// Debug/test variant: also writes (object index, material index).
@fragment
fn fs_ids(in: VOut) -> IdsOut {
    var out: IdsOut;
    out.color = shade(in);
    out.ids = vec2<u32>(in.object, in.material);
    return out;
}
