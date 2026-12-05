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
// the street surface material (street classes in the vertex alpha).
const F_STREET: u32 = 32u;
const F_FRONT_DAYLIGHT: u32 = 64u;
const F_STOOP_LIGHT: u32 = 262144u;
// sf:UV0_MAPS+
// (`--supermarket`, `--park-aaa-assets`) direct UV0-mapped maps (authored.rs F_UV0_MAPS): vertex colour packs f16 x 2 UV0.
const F_UV0_MAPS: u32 = 524288u;
// sf:end
// sf:PARK_AAA+
// (`--park-aaa-assets`) alpha-cutout discard (authored.rs F_ALPHA_MASK); base.a holds alpha_cutoff.
const F_ALPHA_MASK: u32 = 1048576u;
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
    if (SF_SEABED && (o.kind & 255u) == 13u && color.a > 0.0) {
        // Alpha is flex from root to tip. Both current components wrap with the sky clock.
        let phase = dot(pos.xz, vec2<f32>(0.85, 0.54));
        let clock = skyu.wet.w * (6.2831853 / 6.0);
        pos.x += color.a * (0.045 * sin(clock + phase) + 0.020 * sin(clock * 2.0 - phase));
        pos.z += color.a * 0.032 * cos(clock + phase * 0.7);
    }
// sf:ESCALATORS+
    // (`--subway`) a running escalator's step (a deck part tagged in its spare normal byte, escalators.rs) runs
    // along its belt on the sky clock
    if (((o.kind & 255u) == 9u || (o.kind & 255u) == 10u) && abs(normal.w - ESC_TAG) < 0.004) {
        pos = esc_move(pos, skyu.wet.w);
    }
// sf:end
    out.clip = frame.view_proj * vec4<f32>(pos, 1.0);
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
    // (`--supermarket`, `--park-aaa-assets`) a hand-built model's UV0-mapped material: the colour bytes are its UV0, the tint white.
    if ((kind == 4u || kind == 9u) && (materials[out.material].flags & F_UV0_MAPS) != 0u) {
        out.ft = unpack2x16float(pack4x8unorm(color));
        out.color = vec3<f32>(1.0);
        out.aux.x = 255.0;
    }
// sf:end
// sf:STATION+
    // (`--subway-art`, eo-app station.rs) the station's Cycles light pass, encoded E = sqrt(L / (1 + L))
    // per channel: decoded per vertex, so the light (not its code) interpolates across the triangle.
    if (kind == 4u && abs(normal.w * 127.0 - ST_BAKED_W) < 0.5) {
        let e = min(color.rgb, vec3<f32>(0.998));
        out.color = e * e / (vec3<f32>(1.0) - e * e);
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

fn st_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

// Value noise, 0..1.
fn st_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = st_hash(i);
    let b = st_hash(i + vec2<f32>(1.0, 0.0));
    let c = st_hash(i + vec2<f32>(0.0, 1.0));
    let d = st_hash(i + vec2<f32>(1.0, 1.0));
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

// sf:TAAU+
/// (`--render-scale < 1.0`) Texture gradient scale `exp2(look.cam_fwd.w) == render_scale`
/// applying negative MIP bias `-log2(1/scale)` to explicit `textureSampleGrad` fetches.
fn taau_grad_scale() -> f32 {
    return select(1.0, exp2(look.cam_fwd.w), look.cam_fwd.w < -1e-4);
}
// sf:end

fn st_tap(uv: vec2<f32>, gx: vec2<f32>, gy: vec2<f32>, layer: i32) -> StTap {
    var t: StTap;
// sf:TAAU-
    let d = textureSampleGrad(street_albedo, street_sampler, uv, layer, gx, gy);
    let m = textureSampleGrad(street_nra, street_sampler, uv, layer, gx, gy);
// sf:end
// sf:TAAU+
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

fn street_surface(in: VOut, n_geom: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) -> Surface {
    var s: Surface;
    var cls = u32(round(in.aux.x));
    if (SX_EAST_PAVING && cls == SC_EAST_SPAN_ROAD) {
        let p = vec3<f32>(in.world.xz, -1.);
        if (dot(SX_PAVING_JOINTS[0], p) >= 0. && dot(SX_PAVING_JOINTS[2], p) <= 0.) {
            return east_span_course(in, n_geom, dpx.xz, dpy.xz, dot(SX_PAVING_JOINTS[1], p) >= 0.);
        }
        cls = SC_ASPHALT;
    }
    let dist = length(frame.cam_pos.xyz - in.world);
    let concrete = cls >= SC_KERB_FACE;
    let layer = select(0, 1, concrete);
    // Planar projection on the face's dominant axis (the JS uv is world metres
    // in the street frame; the scans are isotropic, so the street's bearing
    // does not matter).
    var p = in.world.xz;
    var gx = dpx.xz;
    var gy = dpy.xz;
    var t_axis = vec3<f32>(1.0, 0.0, 0.0);
    var b_axis = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(n_geom.y) < 0.6) {
        if (abs(n_geom.x) > abs(n_geom.z)) {
            p = in.world.zy;
            gx = dpx.zy;
            gy = dpy.zy;
            t_axis = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            p = in.world.xy;
            gx = dpx.xy;
            gy = dpy.xy;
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
    let cc0_concrete = concrete && near_scan && cc0_on(CC0_RUN_STREET);
    if (cc0_concrete) {
        cc0_street_concrete(&f, p, gx, gy, in.world, cls, mean, mean_rough, mean_ao, in.color, in.aux.y >= 0.0);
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
            let q = st_tap(puv, pgx, pgy, 0);
            f.albedo = mix(f.albedo, q.albedo * ST_PATCH_TONE, pm);
            f.tn = mix(f.tn, vec2<f32>(q.tn.y, -q.tn.x), pm);
            f.ao = mix(f.ao, q.ao, pm);
            f.rough = mix(f.rough, q.rough * ST_PATCH_ROUGH, pm);
        }
    }
    // cracked asphalt under a slow field, and the tile's street decals (scan stage).
    if (!concrete && near_scan && cc0_on(CC0_RUN_STREET)) {
        cc0_street_asphalt(&f, p, gx, gy, in.world, select(-1.0, in.aux.y * 6.35, cls == SC_ASPHALT), mean, mean_rough, mean_ao);
    }
    // a structure's deck (kind 11) takes none of the street tile's decals below it.
    if (near_scan && (objects[in.object].kind & 255u) != 11u) {
        if (sl_level() != 0u) {
            sl_kd = in.aux.y * 6.35; // street life (`--street-life`): the kerb distance its decals read
        }
        cc0_street_decals(&f, in.world, cls, dpx, dpy, mean, mean_rough, mean_ao);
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
    var tn = f.tn * n_str;
    var base = in.color;
    if (!concrete) {
      if (near_scan) {
        // The aggregate tap: the same maps at the coarse tile, a multiplier
        // round one (base fold 1), relief faded harder than the tone.
        let ka = 1.0 / ST_AGG_TILE;
        let g = st_tap(p * ka, gx * ka, gy * ka, 0);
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
        base = base * ST_CONCRETE_BASE;
    }
    s.albedo = base * albedo_term;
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
    if (in.aux.y >= 0.0 && near_scan && cc0_street) {
        // The kerb-line coordinate's world-xz gradient (the walk's or the gutter's across direction), from its screen derivatives.
        let rx = cc0_drx;
        let ry = cc0_dry;
        let det = rx.x * ry.z - rx.z * ry.x;
        var g = vec2<f32>(0.0);
        if (abs(det) > 1e-14) {
            g = vec2<f32>(cc0_daux.x * ry.z - cc0_daux.y * rx.z, cc0_daux.y * rx.x - cc0_daux.x * ry.x) / det * 6.35;
        }
        if (cls == SC_FOOTWAY) {
            if (SF_AAA_DETAIL && length(g) < 0.3 && cc0_p_plaza.w < 0.05) {
                cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
            } else {
                cc0_scoring(&s, in.rel, n_geom, in.aux.y * 6.35, g, rx, ry);
            }
        } else if (cls == SC_GUTTER || cls == SC_ASPHALT) {
            cc0_gutter_grime(&s, in.rel, in.aux.y * 6.35, g, rx, ry);
        } else if (cls == SC_KERB_FACE) {
            cc0_kerb_grime(&s, p, gx, gy, in.aux.y * 6.35);
        }
    } else if (SF_AAA_DETAIL && (cls == SC_FOOTWAY || cls == SC_RAMP) && in.aux.y < 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {
        cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
    }
    if (SF_AAA_DETAIL && cls == SC_PAD && near_scan && cc0_street) {
        cc0_pad_detail(&s, in.world, n_geom, dpx, dpy);
    }
    if (SF_AAA_DETAIL && cls == SC_RAMP && in.aux.y >= 0.0 && near_scan && cc0_street && cc0_p_plaza.w < 0.05) {
        cc0_promenade_scoring(&s, in.world, n_geom, dpx, dpy);
    }
    if (wx_level() != 0u && (objects[in.object].kind & 255u) != 11u) {
        // weathering (`--grime`, weathering.wgsl): aged walks, chipped kerbs, a patched and sealed carriageway.
        wx_street(&s, in.world, in.rel, cls, in.aux.y * 6.35, dpx, dpy);
    }
    if (SF_STREET_PBR) {
        sp_street(&s, in.world, in.rel, cls, in.aux.y * 6.35, n_geom, dpx, dpy, in.color); // the physically based street (`--street-pbr`, street_pbr.wgsl)
    }
// sf:STREETSCAPE_LOOK+
    if (SF_STREETSCAPE_LOOK && (objects[in.object].kind & 255u) != 11u) {
        ssl_street(&s, in, cls, in.aux.y * 6.35, n_geom, dpx, dpy, in.color); // layout-driven PBR & weathering (`--streetscape-look`, street_pbr.wgsl)
    }
// sf:end
// sf:STRUCTURE_WEATHER+
    if (SF_STRUCTURE_WEATHER && (objects[in.object].kind & 255u) == 11u) {
        sx_deck_weather(&s, in.world, in.aux.y * 6.35, n_geom, dpx, dpy, (objects[in.object].kind & SX_BORE_BIT) != 0u); // (`--structure-weather`, structures.wgsl)
    }
// sf:end
    sky_wet_street(&s, in.world, n_geom, in.aux.y * 6.35, !concrete); // wet ground, puddles, rain rings
// sf:TAA_POLISH+
    if ((u32(look.fog_color.w + 0.5) & 1u) != 0u) {
        // Sub-pixel normal-deviation specular AA on kerbs & wet/textured pavement in motion.
        let fw_st = max(length(dpx), length(dpy));
        let dn_dev = 1.0 - clamp(dot(s.n, n_geom), 0.0, 1.0);
        let st_s2 = min(0.18, dn_dev * smoothstep(0.02, 0.18, fw_st) * 1.4);
        s.rough = lk_spec_aa_rough(s.rough, st_s2);
    }
// sf:end
    return s;
}

// Street paint (`kind == 7`) and structure deck paint/joints (`kind == 11`, non-F_STREET):
// shared by `CITY_STREET` (split path) and `CITY_ALL` (unsplit/probe path) so `CITY_GENERAL`
// compiles out street PBR, streetscape wear and streetscape varyings completely.
fn street_paint_surface(in: VOut, m: Material, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, paint_kind: u32) -> Surface {
    var s: Surface;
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
            if (!area) {
                cc0_paint_wear(&s, in.world, in.rel, in.aux.y * 6.35, cc0_drx, cc0_dry, scan_bare);
            }
            if (wx_level() != 0u && paint_kind == 7u) {
                if (area) {
                    wx_area_paint(&s, in.world, in.aux.y * 6.35, gp, dpx, dpy);
                } else {
                    wx_paint(&s, in.world, dpx, dpy);
                }
            }
            if (SF_STREET_PBR && paint_kind == 7u) {
                sp_paint_wear(&s, in.world, in.aux.y * 6.35, dpx, dpy);
                sp_paint_wet(&s);
            }
// sf:STREETSCAPE_LOOK+
            if (SF_STREETSCAPE_LOOK && paint_kind == 7u) {
                ssl_paint(&s, in, in.aux.y * 6.35, dpx, dpy);
            }
// sf:end
        } else {
            s.rough = ST_CONCRETE_ROUGHNESS;
            s.env = ENV_SIDEWALK;
            if (SF_AAA_DETAIL && paint_kind == 7u) {
                cc0_verge_bank(&s, in.world, n, dpx, dpy);
            }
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
// sf:TAA_POLISH-
                    pane = pane * (1.0 - ft_cov(abs(hit.y - c.y) - 0.022, fw.y));
// sf:end
// sf:TAA_POLISH+
                    pane = pane * (1.0 - select(ft_cov(abs(hit.y - c.y) - 0.022, fw.y), ft_bar_cov(hit.y - c.y, 0.022, fw.y), (u32(look.fog_color.w + 0.5) & 1u) != 0u));
// sf:end
                } else if (kind == 1) {
// sf:TAA_POLISH-
                    pane = pane * (1.0 - ft_cov(abs(hit.x) - 0.025, fw.x));
// sf:end
// sf:TAA_POLISH+
                    pane = pane * (1.0 - select(ft_cov(abs(hit.x) - 0.025, fw.x), ft_bar_cov(hit.x, 0.025, fw.x), (u32(look.fog_color.w + 0.5) & 1u) != 0u));
// sf:end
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
                    let rim = smoothstep(0.03, 0.0, abs(min(pa, pb)));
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
            let block = ft_cov(gcell - 0.07, fw.x);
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
    g.emit = col * select(box_gain, neon_gain, neon);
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
            halo = textureSampleGrad(sgn_atlas, kit_sampler, at, i32(g.cell), gx * 10.0, gy * 10.0).g;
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
    }
    if (g.mode == 0u) {
        o.emit = vec3<f32>(0.0);
    }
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
    let diffuse_sky = mix(room_basis(grid,n,0u,layer,slices) * sky,
                          room_basis(grid,n,5u,layer,slices) * look.key.rgb, clear);
    var fixture = vec3<f32>(0.);
    if (!use_table) { fixture = 2. * room_basis(grid,n,6u,layer,slices); }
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
// (`--subway-art`, eo-app station.rs) The station model's baked light: a model vertex whose normal w
// byte is `ST_BAKED_W` carries the Cycles diffuse light pass (direct + indirect, its 743 tube lamps;
// scripts/blender-subway/build_embarcadero.py `export_station`) in its colour, decoded in `vs`.
const ST_BAKED_W: f32 = 24.0;
// The surroundings a glossy station surface mirrors where the screen trace finds nothing, as a share
// of the light it receives: about the mean albedo round it in the bake (marble 0.42, track wall 0.42,
// ceilings 0.12-0.46, track bed 0.09). INFERRED.
const ST_ENV_SHARE: f32 = 0.35;

fn st_baked(in: VOut) -> bool {
    return (objects[in.object].kind & 255u) == 4u && abs(in.aux.y * 127.0 - ST_BAKED_W) < 0.5;
}

// A station surface lit by its bake alone, as a bore by its lamps (structures.wgsl `sx_bore_light_at`):
// no sun, sky, probes or screen GI reach it underground. `light` is the pass in the rig's units (the
// house's bakes' too): Cycles' diffuse pass is the light a white diffuser sends, so albedo x light.
fn st_baked_light(s_in: Surface, m: Material, v: vec3<f32>, world: vec3<f32>, light: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) -> vec4<f32> {
    var s = s_in;
    var n = s.n;
    var rough = clamp(s.rough, 0.03, 1.0);
    let ua = vec3<f32>(ST_AXIS.x, 0.0, ST_AXIS.y);
    let wa = vec3<f32>(-ST_AXIS.y, 0.0, ST_AXIS.x);
    let fw = length(dpx) + length(dpy);
    // ADA 705.1 yellow platform-edge tactile warning strip: 60 mm truncated dome bumps, dark inter-dome grime,
    // and subtle foot-traffic wear along the platform edge.
    if (s.metal < 0.1 && s.alpha > 0.95 && n.y > 0.7 && s.albedo.r > 0.60 && s.albedo.g > 0.30 && s.albedo.b < 0.12) {
        let p = vec2<f32>(dot(world, ua), dot(world, wa));
        let cell = (fract(p / 0.06) - 0.5) * 0.06;
        let d = length(cell);
        let keep = 1.0 - smoothstep(0.008, 0.024, fw);
        let e = max(fw * 0.6, 0.0012);
        let dome = 1.0 - smoothstep(0.012 - e, 0.015 + e, d);
        let shoulder = smoothstep(0.009, 0.013, d) * (1.0 - smoothstep(0.013, 0.0165 + e, d));
        let grime = st_noise(p * 1.4 + vec2<f32>(4.1, 7.3));
        let edge_wear = 0.88 + 0.14 * st_noise(p * 0.55 + vec2<f32>(1.7, 9.2));
        let dome_k = mix(0.60 + 0.12 * grime, 1.05, dome);
        s.albedo = s.albedo * mix(0.84 + 0.08 * grime, dome_k, keep) * edge_wear;
        rough = clamp(mix(0.78, mix(0.86, 0.58, dome), keep), 0.45, 0.94);
        let dir = cell / max(d, 1e-5);
        n = normalize(n + (ua * dir.x + wa * dir.y) * (0.45 * shoulder * keep));
    }
    // Brushed 304 stainless station hardware (fare gates, ticket kiosks, agent booth, elevator framing,
    // balustrade stanchions, fluted trash bins, island benches): multi-scale #4 directional brushed grain +
    // analytical anisotropic GGX specular from the station's periodic overhead fluorescent troughs (3.0 m bay pitch
    // along ST_AXIS) + directional horizon-to-ceiling reflection contrast + floor contact AO. Zero SSR blotches!
    let along_st = dot(world, ua);
    let across_st = dot(world, wa);
    let dy_lvl = min(abs(world.y - (-4.809)), min(abs(world.y - (-11.413)), abs(world.y - (-17.986))));
    let floor_contact = select(1.0, 0.44 + 0.56 * smoothstep(0.0, 0.16, dy_lvl), abs(n.y) < 0.75);
    s.ao = s.ao * floor_contact;
    var st_spec = vec3<f32>(0.0);
    if (s.metal > 0.5 && s.alpha > 0.95) {
        rough = max(rough, 0.28);
        let u_m = along_st + across_st;
        let fine_g = (st_noise(vec2<f32>(u_m / 0.0025, world.y / 0.16)) - 0.5) * (1.0 - smoothstep(0.0012, 0.006, fw));
        let mid_g  = (st_noise(vec2<f32>(u_m / 0.014,  world.y / 0.45)) - 0.5) * (1.0 - smoothstep(0.006, 0.028, fw));
        let panel_mottle = st_noise(vec2<f32>(u_m * 0.55, world.y * 0.55) + vec2<f32>(3.7, 8.1)) - 0.5;
        let grain_sum = 0.50 * fine_g + 0.35 * mid_g + 0.15 * panel_mottle;
        s.albedo = s.albedo * (1.0 + 0.12 * grain_sum);
        rough = clamp(rough + 0.07 * grain_sum, 0.24, 0.54);
        // Analytical anisotropic overhead fluorescent trough specular (nearest 3.0 m ceiling luminaire bay):
        // rolls genuine bright metallic sheen across curved trash bins, fare gates, kiosks, booth & balusters.
        let bay_u = (floor(along_st / 3.0) + 0.5) * 3.0;
        let ceil_dy = select(2.65, 2.25, world.y > -7.5);
        let l_dir = normalize(ua * (bay_u - along_st) + vec3<f32>(0.0, ceil_dy, 0.0) + v * 0.55);
        let h_dir = normalize(l_dir + v);
        let ndotl = max(dot(n, l_dir), 0.0);
        let ndoth = max(dot(n, h_dir), 0.0);
        let t_up = normalize(select(vec3<f32>(0.0, 1.0, 0.0), ua, abs(n.y) > 0.85));
        let b_ax = normalize(cross(n, t_up));
        let t_ax = normalize(cross(b_ax, n));
        let ax = 0.11;
        let ay = clamp(rough * 0.90, 0.22, 0.46);
        let hx = dot(h_dir, t_ax) / ax;
        let hy = dot(h_dir, b_ax) / ay;
        let denom = hx * hx + hy * hy + ndoth * ndoth;
        let d_aniso = 1.0 / (3.14159265 * ax * ay * denom * denom + 1e-4);
        let l_f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
        let lh = max(dot(l_dir, h_dir), 0.0);
        let fr_s = l_f0 + (vec3<f32>(1.0) - l_f0) * pow(1.0 - lh, 5.0);
        let trough_light = max(light, vec3<f32>(0.42, 0.41, 0.39)) * vec3<f32>(1.04, 1.01, 0.96);
        st_spec = trough_light * fr_s * (d_aniso * 0.24 * (0.25 + 0.75 * ndotl)) * s.ao;
    }
    // Subtle vertical precast weathering on lower track walls so precast panels read architectural, never drywall.
    if (s.metal < 0.1 && s.alpha > 0.95 && abs(n.y) < 0.35 && world.y < -8.0 && s.albedo.r > 0.42) {
        let streak = st_noise(vec2<f32>(along_st * 1.4 + 2.3, world.y * 0.28 + 5.1));
        let low_w = 1.0 - smoothstep(0.0, 2.2, dy_lvl);
        s.albedo = s.albedo * (0.94 + 0.10 * streak) * (1.0 - 0.14 * low_w * streak);
    }
    let diffuse = s.albedo * (1.0 - s.metal);
    let f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);
    let nv = max(dot(n, v), 1e-4);
    let dfg = lk_dfg(nv, rough);
    let fss = f0 * dfg.x + vec3<f32>(dfg.y);
    var lit = diffuse * light * (vec3<f32>(1.0) - fss) * s.ao + st_spec;
    // True metallic station room reflection: darker floor reflection below horizon, bright periodic overhead
    // fluorescent tube reflections above horizon, and warm/cool lateral wall contrast so vertical brushed
    // stainless panels exhibit genuine metallic sheen instead of flat matte grey.
    let refl = reflect(-v, n);
    let dielectric_env = light * mix(ST_ENV_SHARE * 0.62, ST_ENV_SHARE * 1.48, smoothstep(-0.55, 0.65, refl.y));
    let metal_base = max(light, vec3<f32>(0.34, 0.33, 0.32));
    let tube_band = 0.5 + 0.5 * cos(dot(refl, ua) * 9.0 + along_st * 2.094);
    let lateral_var = 0.62 + 0.64 * smoothstep(-0.62, 0.62, dot(refl, wa));
    let floor_to_ceil = mix(0.24, 1.62, smoothstep(-0.46, 0.40, refl.y));
    let overhead_tubes = (0.58 + 0.85 * tube_band) * pow(max(refl.y, 0.0), 1.7) * vec3<f32>(1.05, 1.02, 0.96);
    let metal_env = metal_base * (floor_to_ceil * lateral_var + overhead_tubes);
    let env_grad = mix(dielectric_env, metal_env, smoothstep(0.30, 0.70, s.metal));
    // Gate screen-space reflections cleanly by roughness and metalness to eliminate jagged mirror-white SSR blotches
    // on brushed stainless fare gates, ticket machines, stair rails, and the agent booth.
    let ssr_w = (1.0 - smoothstep(0.10, 0.34, rough)) * select(1.0, 0.18, s.metal > 0.5) * select(1.0, 0.35, s.alpha < 0.95);
    var ssr = vec4<f32>(0.0);
    if (ssr_w > 0.01) {
        ssr = sky_ssr(world, n, v, rough);
        ssr = vec4<f32>(min(ssr.rgb, light * 2.0 + vec3<f32>(0.45)), ssr.a * ssr_w);
    }
    lit = lit + sky_sr_spec(env_grad, ssr, fss, s.ao);
    // the tubes, signs, screens, and backlit textured photo lightboxes (modulate emission by CC0 photo albedo when textured).
    let tex_emit = select(m.emissive.rgb, m.emissive.rgb * clamp(s.albedo / max(m.base.rgb, vec3<f32>(0.04)), vec3<f32>(0.0), vec3<f32>(4.0)), any(m.emissive.rgb > vec3<f32>(0.001)) && any(abs(s.albedo - m.base.rgb) > vec3<f32>(0.005)));
    lit = lit + tex_emit;
    // Tempered architectural balustrade & elevator shaft glass: physical Fresnel grazing visibility from both sides.
    let out_a = select(s.alpha, clamp(s.alpha + 0.36 * pow(1.0 - nv, 3.0), 0.22, 0.88), s.alpha < 0.95);
    return vec4<f32>(lit, out_a);
}

// A station surface from the CC0 sets (station.rs `st_tex`), as the look-dev's material draws it: the scan in the
// station's frame (along the box, across it, up: tiles square to the walls), scaled to the material's mean albedo,
// pulled toward it (`flatten`) and desaturated as there; each tile its own tone and its own patch of the scan; the
// joints between tiles, filtered over the pixel's footprint; the scan's roughness and normal. An untextured
// material, or the sets not resident (or not downloaded): the material's own factors, as before.
fn st_textured(s: ptr<function, Surface>, mi: u32, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let t = st_tex(mi);
    if (t.layer < 0 || !cc0_on(CC0_RUN_ON)) {
        return;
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
    let p = vec2<f32>(dot(world, ta), dot(world, tb));
    let gp = vec2<f32>(dot(dpx, ta), dot(dpx, tb));
    let gq = vec2<f32>(dot(dpy, ta), dot(dpy, tb));
    var uv = p * t.inv_m;
    if (t.shift.x > 0.0) {
        let cell = floor(p / t.shift);
        uv = uv + vec2<f32>(st_hash(cell), st_hash(cell + vec2<f32>(17.3, 5.1))) * vec2<f32>(13.7, 7.3);
    }
    let tap = cc0_tap(uv, gp * t.inv_m, gq * t.inv_m, t.layer);
    var c = tap.alb.rgb * (t.albedo / max(cc0_lmean(t.layer).rgb, vec3<f32>(1e-3)));
    c = mix(c, t.albedo, t.flatten);
    c = mix(vec3<f32>(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722))), c, t.saturation);
    if (t.tone.x > 0.0) {
        c = c * mix(t.tone.z, 1.0, st_hash(floor(p / t.tone.xy) + vec2<f32>(3.1, 9.7)));
    }
    if (t.joints.z > 0.0) {
        // the distance to the nearest joint's centre line (m) against its half width, over the pixel's footprint
        let e = abs(fract(p / t.joints.xy + 0.5) - 0.5) * t.joints.xy;
        let fw = max(abs(gp) + abs(gq), vec2<f32>(1e-4));
        let k = vec2<f32>(1.0) - smoothstep(-fw, fw, e - vec2<f32>(t.joints.z * 0.5));
        c = mix(c, t.joint_colour, max(k.x, k.y));
    }
    (*s).albedo = c;
    if (t.rough.y > 0.0) {
        (*s).rough = clamp(t.rough.x + t.rough.y * tap.rough, 0.02, 1.0);
    }
    if (t.normal > 0.0) {
        (*s).n = normalize(n + (ta * tap.n.x + tb * tap.n.y) * t.normal);
    }
    (*s).ao = (*s).ao * mix(1.0, tap.ao, 0.5);
}
// sf:end

fn shade(in: VOut) -> vec4<f32> {
    var m = materials[in.material];
    let ft_du = vec2<f32>(dpdx(in.ft.x), dpdy(in.ft.x));
    let ft_dv = vec2<f32>(dpdx(in.ft.y), dpdy(in.ft.y)); // a structure's formwork v (structures.wgsl)
    // Derivatives first, in uniform control flow.
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let scan_dx = dpdx(in.ft);
    let scan_dy = dpdy(in.ft);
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
        n = normalize(n_in);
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
// sf:PARK_AAA+
    var park_aaa_discard = false;
// sf:end
    if (street_class) {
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
                // (`--far-street-light`) past the frame's lamp lights, the street lit from its lamps' pools.
                rm_emit = s.albedo * lk_far_street_light(in.world, frame.cam_pos.xyz);
            }
        }
    } else if (CITY_CLASS == CITY_STREET) {
        return vec4<f32>(0.0); // (never reached: the street class draws only street & street-paint objects)
    } else if (SF_STRUCTURES && (objects[in.object].kind & 255u) == 12u) {
        // a grade-separated road's concrete (structures.wgsl; none without `--structures`: SF_STRUCTURES).
        s = sx_concrete(in, m, n, dpx, dpy, ft_du, ft_dv);
        if (sl_level() != 0u) {
            sl_structure(&s, in.world, n, dpx, dpy); // street life (`--street-life`): graffiti round the columns' bases
        }
        use_bore = sx_in_bore(in.object); // a tunnel bore's lining and walkways
    } else {
    s.albedo = m.base.rgb;
    s.rough = m.params.x;
    s.metal = m.params.y;
    s.ao = 1.0;
    s.n = n;
    s.alpha = m.base.a;
    s.env = -1;
    // a kit vertex carries raw bytes (see vs): the paint decodes here.
    let kit_object = (objects[in.object].kind & 255u) == 5u;
    // (the house builder's finishes: a model vertex's normal w over 0.49 comes from it alone, SF_HOUSE)
    let house_finish = SF_HOUSE && (objects[in.object].kind & 255u) == 4u && in.aux.y > 0.49;
    let interior_transfer = house_finish && in.aux.y > 64.5 / 127.0;
    var vcol = select(in.color, vec3<f32>(1.0), house_finish);
// sf:STATION+
    if (st_baked(in)) {
        vcol = vec3<f32>(1.0); // (`--subway-art`) the colour is the station's light, not a tint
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
    let cc0_terrain = (m.flags & F_VERTEX_COLOUR) != 0u && (objects[in.object].kind & 255u) == 1u;
    let cc0_sand = cc0_terrain && (m.flags & LM_F_WET_GROUND) != 0u && in.aux.x < 253.5;
    // the terrain surface pass's ground (its vertices' alpha GG3_MATERIAL_ALPHA): cc0.wgsl gg3_terrain
    let gg3_ground = GG3_MATERIALS && cc0_terrain && abs(in.aux.x - GG3_MATERIAL_ALPHA) < 0.5;
    let surveyed_landing = LM_GG_APPROACH && cc0_terrain && in.aux.y < -0.985 && in.aux.x > 254.5;
    let park_ground = SF_PARK_MATERIALS && cc0_terrain && in.aux.x > 254.5 && in.aux.y > 0.001;
    let surveyed_park_ground = SF_PARK_MATERIALS && cc0_terrain && !surveyed_landing && in.aux.x > 254.5 && in.aux.y < -0.003;
    // (`--yard-detail`) a rear yard's measured ground first (yards.wgsl; false off the yards or without the switch).
    let cc0_plain = cc0_terrain && !cc0_sand && !gg3_ground && !surveyed_landing && !park_ground && !surveyed_park_ground && !yd_ground(&s, in.world, n, dpx, dpy);
    if (surveyed_landing) {
        s.albedo = in.color;
        s.rough = 0.9;
    } else if (surveyed_park_ground) {
        park_observed_soil(&s, in.world, n, dpx, dpy, clamp((-127.0*in.aux.y - 1.0)/126.0,0.0,1.0));
    } else if (park_ground) {
        park_soil(&s, in.world, n, dpx, dpy, in.aux.y);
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
        cc0_ground(&s, in.world, n, dpx, dpy);
    }
// sf:end
// sf:BARE+
    if (cc0_plain && nb_w.x < 0.999) {
        cc0_ground(&s, in.world, n, dpx, dpy); // (`--bare-ground`) not under the bare ground and the rock: they draw their own
    }
// sf:end
// sf:TURF+
    if (cc0_plain) {
        nt_turf(&s, nt_w, in.world, n, dpx, dpy); // (`--turf`) the grass as a canopy (landmarks_surface.wgsl)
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
    if ((CITY_CLASS == CITY_ALL || CITY_CLASS == CITY_LANDMARK) && lm_kind(m.flags) != 0u) { // (the landmark class's own pipeline, or the one pipeline)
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
                let joint = (1. - smoothstep(0.0, 0.012 + px, edge)) * (1. - smoothstep(0.12, 0.5, px));
                // The District's street-level photo shows the yellow side strip
                // below the formed steel lip. Its proportions are photo estimates.
                let height = (in.world.y - lm_gg_deck_top(c)) / LM_GG_MEDIAN_HEIGHT;
                let blur = max(0.015, max(abs(dpx.y), abs(dpy.y)) / LM_GG_MEDIAN_HEIGHT);
                let stripe = smoothstep(0.13-blur, 0.13+blur, height) * (1.-smoothstep(0.35-blur, 0.35+blur, height));
                let steel = vec3<f32>(dot(LM_GG_MEDIAN, vec3<f32>(0.2126,0.7152,0.0722)));
                s.albedo = mix(steel, LM_GG_STRIPE, stripe * (1.-abs(n.y))) * (1.-0.38*joint);
                s.rough = mix(0.62, ST_PAINT_ROUGHNESS, stripe);
                s.metal = 0.32 * (1.-stripe);
            }
        }
    } else if ((m.flags & LM_F_WET_GROUND) != 0u && (objects[in.object].kind & 255u) == 1u) {
        if (in.aux.x < 253.5) {
            // beach sand (its vertex alpha carries the shore distance): beach-surface.js's sand.
            lm_beach(&s, in.world, in.aux.x / 1.5 - 64.0);
        } else {
            lm_wet_ground(&s, in.world); // the wet margin at the waterline (beach-surface.js)
        }
    }
// sf:ESCALATORS+
    if (((objects[in.object].kind & 255u) == 9u || (objects[in.object].kind & 255u) == 10u) && abs(in.aux.y - ESC_TAG) < 0.004) {
        esc_step_finish(&s, in.world, n, dpx, dpy);
    }
// sf:end
    if (SF_PARK_AERIAL_GROUND && (park_ground || surveyed_park_ground)) {
        let cover = select(in.aux.y, clamp((-127.0*in.aux.y-1.0)/126.0,0.0,1.0), surveyed_park_ground);
        park_aerial_soil(&s,in.world,n,dpx,dpy,cover);
    }
    if (SF_PARK_MARGINS && cc0_terrain && !cc0_sand) {
        let margin = park_margin_sample(in.world.xz);
        if (abs(margin.x)<2.25 || margin.y<6.75) {
            park_grass_margin(&s,in.world,dpx,dpy,margin,clamp((-127.0*in.aux.y-1.0)/126.0,0.0,1.0));
        }
        if (SF_PARK_UPPER_TRACK && margin.w < 0.0) {
            park_upper_track(&s,in.world,n,dpx,dpy,margin);
        }
    }
    if (cc0_sand) {
        cc0_beach(&s, in.world, n, dpx, dpy, in.aux.x / 1.5 - 64.0); // the dry and damp sand scans under lm_beach's bands
    }
    // Bridges, landmarks, open spaces, and tagged structures: 4K CC0 PBR detail around their vertex/surface colour.
    if ((m.flags & F_VERTEX_COLOUR) != 0u && (objects[in.object].kind & 255u) != 1u && !lm_road_or_marking) {
        let vc_hit = cc0_surface(&s, m, in.material, in.world, n, dpx, dpy, s.albedo, in.object, true);
    }
    // a finish drawn from the scanned facade atlas (`atlasId`): the JS
    // blends two translations of the scan under a world-anchored noise, on the
    // directional face frame (kit/materials.js build(), the atlas branch).
    let atlas = (m.flags & FA_ATLAS) != 0u && (m.flags & F_TEXTURED) != 0u && (fa_run() & FA_RUN_ATLAS2) != 0u;
    // a kit finish with a CC0 set draws the scan in place of its bake (the per-building paint, tint and ageing as before).
    let cc0_done = (m.flags & F_TEXTURED) != 0u && (m.flags & F_GLASS) == 0u && cc0_surface(&s, m, in.material, in.world, n, dpx, dpy, vcol, in.object, false);
    if (cc0_done) {
    } else if (atlas) {
        let fr = fa_frame(n);
        let k = m.params.w;
        let uvm = vec2<f32>(dot(in.world, fr.t), dot(in.world, fr.b));
        let gxm = vec2<f32>(dot(dpx, fr.t), dot(dpx, fr.b));
        let gym = vec2<f32>(dot(dpy, fr.t), dot(dpy, fr.b));
        // The kit layer is stored top row first; the JS atlas is uploaded with flipY.
        let fl = vec2<f32>(1.0, -1.0);
        let uva = uvm * k * fl;
        let uvb = (uvm + vec2<f32>(0.73, 1.19)) * k * fl;
// sf:TAAU-
        let ga = gxm * k * fl;
        let gb = gym * k * fl;
// sf:end
// sf:TAAU+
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
        let p = in.world * k;
// sf:TAAU-
        let gx = dpx * k;
        let gy = dpy * k;
// sf:end
// sf:TAAU+
        let gs_tp = taau_grad_scale();
        let gx = dpx * k * gs_tp;
        let gy = dpy * k * gs_tp;
// sf:end
        var w = pow(abs(n), vec3<f32>(4.0));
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
        s.rough = mix(orm.g, m.params.x, m.rough_flatten);
        if ((m.flags & F_GLASS) == 0u) {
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
            s.metal = orm.b;
            s.ao = orm.r * 0.85 + 0.15;
            // Whiteout blend of the three tangent-space normals.
            let str = m.params.z;
            tx = vec3<f32>(tx.xy * str + n.zy, abs(tx.z) * n.x);
            ty = vec3<f32>(ty.xy * str + n.xz, abs(ty.z) * n.y);
            tz = vec3<f32>(tz.xy * str + n.xy, abs(tz.z) * n.z);
            s.n = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
        }
// sf:UV0_MAPS-
    }
// sf:UV0_MAPS+
    } else if ((m.flags & F_UV0_MAPS) != 0u && m.layer >= 0) {
        // (`--supermarket`, `--park-aaa-assets`) direct UV0-mapped PBR maps (512 x 512: albedo sRGB, normal tangent-space +Y, ORM).
// sf:UV0_MAPS&!TAAU+
        let alb = textureSampleGrad(kit_albedo, kit_sampler, in.ft, m.layer, scan_dx, scan_dy);
        let orm = textureSampleGrad(kit_orm, kit_sampler, in.ft, m.layer, scan_dx, scan_dy);
        let bump = textureSampleGrad(kit_normal, kit_sampler, in.ft, m.layer, scan_dx, scan_dy).xyz * 2.0 - 1.0;
// sf:UV0_MAPS&TAAU+
        let gs_u0 = taau_grad_scale();
        let alb = textureSampleGrad(kit_albedo, kit_sampler, in.ft, m.layer, scan_dx * gs_u0, scan_dy * gs_u0);
        let orm = textureSampleGrad(kit_orm, kit_sampler, in.ft, m.layer, scan_dx * gs_u0, scan_dy * gs_u0);
        let bump = textureSampleGrad(kit_normal, kit_sampler, in.ft, m.layer, scan_dx * gs_u0, scan_dy * gs_u0).xyz * 2.0 - 1.0;
// sf:UV0_MAPS+
        s.albedo = alb.rgb * m.base.rgb;
        s.ao = orm.r * 0.85 + 0.15;
        s.rough = mix(orm.g, m.params.x, m.rough_flatten);
        s.metal = orm.b;
        // the tangent frame from the UV0's screen derivatives
        let det = scan_dx.x * scan_dy.y - scan_dy.x * scan_dx.y;
        if (abs(det) > 1e-12) {
            let inv_det = 1.0 / det;
            let t_vec = (dpx * scan_dy.y - dpy * scan_dx.y) * inv_det;
            let b_vec = (dpy * scan_dx.x - dpx * scan_dy.x) * inv_det;
            if (dot(t_vec, t_vec) > 1e-12 && dot(b_vec, b_vec) > 1e-12) {
                let along = normalize(t_vec);
                let across = normalize(b_vec);
                let bump_n = n * max(bump.z, 0.05) + m.params.z * (along * bump.x - across * bump.y);
                if (dot(bump_n, bump_n) > 1e-12) {
                    s.n = normalize(bump_n);
                }
            }
        }
// sf:PARK_AAA+
        if ((m.flags & F_ALPHA_MASK) != 0u) {
            if (alb.a < m.base.a) {
                park_aaa_discard = true;
            }
            s.alpha = 1.0;
        } else if ((m.flags & F_BLEND) != 0u) {
// sf:UV0_MAPS&!PARK_AAA+
        if ((m.flags & F_BLEND) != 0u) {
// sf:UV0_MAPS+
            s.alpha = clamp(m.base.a * alb.a, 0.0, 1.0);
            if ((m.flags & F_GLASS) != 0u) {
                let nv = clamp(dot(s.n, v), 0.0, 1.0);
                let fres = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
                s.alpha = clamp(s.alpha + fres * 0.55 * (1.0 - s.alpha), 0.0, 1.0);
            }
        }
    }
// sf:end
    s.rough = clamp(s.rough, 0.03, 1.0);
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
    let room = (m.flags >> 8u) & 7u;
    // the normal the light takes as the surface's own (a `--facade-glass` pane's: its bow and tilt).
    var glass_canyon = false;
    var glass_ng = n;
    if ((m.flags & F_GLASS) != 0u && room != 0u && kit_object && frame.copy_step.z < 0.5 && (fa_run() & 32u) != 0u) {
        let ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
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
                if (dot(ng_out, v) <= 0.0) {
                    return vec4<f32>(0.0);
                }
                let cam_dist = length(in.world - frame.cam_pos.xyz);
                let tier_b_blend = smoothstep(44.0, 56.0, cam_dist);
                n_light = rm_pane_normal(vec4<f32>(in.color, in.aux.y), in.world, ng_out);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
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
                s.alpha = mix(pane_abs, 1.0, tier_b_blend);
                rm_emit = vec3<f32>(0.0);
                if (tier_b_blend > 0.001) {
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
                    var through = 1.0;
                    if (RM_PANE_TV) {
                        let tv = f32((m.flags >> RM_PANE_TV_SHIFT) & 15u) / 15.0;
                        through = select(1.0, min(tv * tv / (RM_PANE_TV_REFERENCE * RM_PANE_TV_REFERENCE), 1.0), tv > 0.0);
                    }
                    if (SF_WINDOW_DEPTH && max(wd_depth.x, wd_depth.y) > 0.01) {
                        let wd = wd_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, n_light, v, wd_depth, max(length(dpx), length(dpy)));
                        fr_sun_vis = wd.x;
                        through = through * wd.y;
                    }
                    let ws_day_gain = select(1.0, select(0.55, 0.92, room == 2u), SF_GLASS_RT);
                    var tier_b_rad = (r_tb.night + rm_ws_day_rad * (through * ws_day_gain)) * tint;
                    if (rm_sash_cov > 0.005) {
                        let sash_w = rm_sash_cov * tier_b_blend;
                        s.albedo = mix(s.albedo, vec3<f32>(0.38, 0.37, 0.35), sash_w);
                        s.rough = mix(s.rough, 0.58, sash_w);
                        lk_win_f0 = mix(lk_win_f0, 0.04, sash_w);
                        tier_b_rad = tier_b_rad * (1.0 - sash_w);
                    }
                    rm_sash_cov = 0.0;
                    if (SF_GLASS_RT) {
                        let nv_a = max(dot(n_light, v), 1e-4);
                        let fv_a = lk_win_f0 + (1.0 - lk_win_f0) * pow(1.0 - nv_a, 4.0);
                        let fv_igu = (2.0 * fv_a) / (1.0 + fv_a);
                        let alpha_est = clamp(mix(s.alpha, 1.0, fv_igu), 0.08, 1.0);
                        rm_emit = tier_b_rad * (tier_b_blend / alpha_est);
                    } else {
                        rm_emit = tier_b_rad * tier_b_blend;
                    }
                }
                glass_canyon = true;
                glass_ng = ng_out;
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
            let r = rm_kit_pane(vec4<f32>(in.color, in.aux.y), in.world, ng_out, frame.cam_pos.xyz, room, look.rooms_env, look.rooms_work, objects[in.object].lod_group); // + the building's group: its shop fronts (stage N2, `--shop-light`)
// sf:WINDOW_SUNLIGHT+
            rm_ws_active = false;
// sf:end
            // By day the room is lit through the pane and seen back through it:
            // its share goes as the glass's Tv squared against the clear unit's
            // (rooms.rs `pane_transmittance`; no Tv bits: as before).
            var through = 1.0;
            if (RM_PANE_TV) { // (`--no-pane-transmittance` compiles it out)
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
                let ws_day_gain = select(1.0, select(0.55, 0.92, room == 2u), SF_GLASS_RT);
                rm_emit = rm_emit + rm_ws_day_rad * (ws_scale * ws_day_gain * ws_tint);
                s.albedo = vec3<f32>(0.0);
                s.metal = 0.0;
                s.rough = clamp(select(min(s.rough, 0.05), fg_pane_var.x, fg_on() || SF_GLASS_RT || SF_HYBRID_ROOMS), 0.018, select(0.06, 0.055, SF_GLASS_RT || SF_HYBRID_ROOMS));
                m.emissive.w = 0.0;
                let grt_f0 = select(select(0.098, 0.108, room == 2u), 0.175, room == 3u);
                lk_win_f0 = select(rm_ws_f0, max(rm_ws_f0, select(grt_f0, 0.24, m.params.y >= 0.35)), SF_GLASS_RT);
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
                    s.albedo = min(s.albedo, vec3<f32>(0.025));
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
    } else if (SF_GLASS_RT && (m.flags & F_GLASS) != 0u && (!SF_HOUSE || (objects[in.object].kind & 0xfffffe00u) == 0u) && !house_finish && frame.copy_step.z < 0.5) {
        // (`--glass-rt`) Exterior building glazing without a room tag (podium/lobby panes, doors,
        // canopies, storefronts with `F_GLASS` & `room == 0`): bowed pane normals + crisp Fresnel F0.
        let okind = objects[in.object].kind & 255u;
        if (okind == 4u || okind == 5u || okind == 9u || okind == 10u) {
            var ng_out = select(face, normalize(n_in), dot(n_in, n_in) > 0.25);
            if (dot(ng_out, v) < 0.0) {
                ng_out = -ng_out;
            }
            if (abs(ng_out.y) < 0.72 && s.rough < 0.35) {
                n_light = rm_blender_pane_normal(in.world, ng_out, objects[in.object].lod_group);
                if (dot(n_light, v) < 0.0) {
                    n_light = -n_light;
                }
                s.n = n_light;
                s.rough = clamp(min(s.rough, 0.048), 0.018, 0.048);
                m.emissive.w = 0.0;
// sf:WINDOW_SUNLIGHT+
                lk_win_f0 = select(0.115, 0.22, m.params.y >= 0.35 || okind == 9u || okind == 10u);
// sf:end
                if ((m.flags & F_BLEND) == 0u) {
                    s.metal = 0.0;
                    s.albedo = min(s.albedo, vec3<f32>(0.025));
                }
            }
        }
    }
    if (glass_canyon && SF_CANYON_GLASS && !SF_GLASS_RT && cg_on()) {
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
    }
    if (sgn_on) {
        fc = sgn_sign(&s, sgn, in.ft * SGN_UV_SPAN + SGN_UV_MIN, ft_du * SGN_UV_SPAN, ft_dv * SGN_UV_SPAN, in.world, in.normal, dpx, dpy, objects[in.object].lod_group);
        fc_on = sgn.mode != 0u;
    }
    if (fc_on) {
        rm_emit = rm_emit + fc.emit * fc_lit(fc.q, fc.n, fc.roll) * select(1.0, FC_CINE_SIGN_GAIN, SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC)) * lk_practical_gain(); // (`--night-photometry`: the signs' gain)
    }
// sf:GARAGE_LIGHTS+
    // (`--garage-lights`) a garage luminaire's lens (code `GL_CODE` in the normal's w byte,
    // garage_lights.rs): lit at all hours, at its lens's luminance in this frame's units
    if (kit_object && abs(in.aux.y * 127.0 - GL_CODE) < 0.5) {
        rm_emit = rm_emit + GL_RGB * (GL_LENS_NIT * gl_units());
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
    if (house_bit(objects[in.object].kind, LIMEWASH_BIT)) {
        let exposure = clamp((in.color.b * 255.0 - 3.0) / 55.0, 0.0, 1.0);
        if (house_bit(objects[in.object].kind, COURTYARD_BOUNCE_BIT)) {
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
// sf:TAAU-
        s.albedo = textureSampleGrad(kit_albedo, kit_sampler, uv, layer, uv_dx, uv_dy).rgb * select(vec3<f32>(1.0), m.base.rgb, local_scan);
        s.rough = textureSampleGrad(kit_orm, kit_sampler, uv, layer, uv_dx, uv_dy).g;
        let bump = textureSampleGrad(kit_normal, kit_sampler, uv, layer, uv_dx, uv_dy).xyz * 2.0 - 1.0;
// sf:end
// sf:TAAU+
        let gs_u = taau_grad_scale();
        s.albedo = textureSampleGrad(kit_albedo, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).rgb * select(vec3<f32>(1.0), m.base.rgb, local_scan);
        s.rough = textureSampleGrad(kit_orm, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).g;
        let bump = textureSampleGrad(kit_normal, kit_sampler, uv, layer, uv_dx * gs_u, uv_dy * gs_u).xyz * 2.0 - 1.0;
// sf:end
        let det = uv_dx.x * uv_dy.y - uv_dy.x * uv_dx.y;
        if (abs(det) > 1e-10) {
            let along = normalize((dpx * uv_dy.y - dpy * uv_dx.y) * sign(det));
            let across = normalize((dpy * uv_dx.x - dpx * uv_dy.x) * sign(det));
            let relief = select(select(1.0, m.params.z, local_scan), select(0.28,look.oak_finish[1].x,oak_finish), table_board);
            s.n = normalize(n * bump.z + relief * (along * bump.x - across * bump.y));
        }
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
    if (house_bit(objects[in.object].kind, COURTYARD_BOUNCE_BIT)) {
        let upward = max(0.,n.y);
        let fill = (.033 + .039 * upward) * s.ao;
        rm_emit += s.albedo * fill * (look.hemi_sky.rgb + look.key.rgb*max(look.key_dir.y,0.));
    }
    if (SF_HOUSE && measured_floor) {
        // Furniture occlusion is already resolved on the neutral floor receiver.
        room_enclosure = 1.;
        measured_room = true;
        room_diffuse = floor_light.diffuse;
        rm_emit += pendant_gloss(floor_light.direct,in.world,s.n,v,s.rough);
    } else if (interior_transfer && (m.flags & F_GLASS) == 0u) {
        // Transfer is sampled at build time against the actual windows, furniture
        // and luminaire. Window light follows the current sky; the pendant stays warm.
        // Near-field visibility is baked against each seat, post and rug in the room.
        s.ao *= clamp((in.aux.y * 127.0 - 65.0) / 62.0, 0.0, 1.0);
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
                    lamps.direct = look.table_light[2].rgb * (beam/look.table_light[2].r);
                    rm_emit += pendant_gloss(lamps.direct,in.world,s.n,v,s.rough);
                    if (oak_coated) { oak_pendant = lamps.direct; }
                }
            }
            downstairs = (table || house_bit(room_kind, DOWNSTAIRS_LIGHT_BIT))
                       && room_point.y >= 0. && room_point.y < 10./3.;
            if (downstairs) {
                measured_room = true;
                // The surface bake already includes the contact shadow. Apply
                // near-field occlusion only to the coarse daylight component.
                surface_fixture = lamps.diffuse;
                if (table && oak_coated && (!joinery || top)) {
                    // Both surveys contain the real contact shadows from the bowl and book.
                    surface_fixture += oak_daylight;
                } else {
                    room_diffuse = room_irradiance(room_point,s.n,in.world,true,table);
                }
            }
        }
        if (SF_HOUSE && vo_house_z(in) > .5 && !measured_room) {
            rm_emit += s.albedo * (1.-s.metal) * floor_daylight(in.world, s.n) / PI;
        }
        let window = 0.76 * transfer.x * (look.hemi_sky.rgb + look.key.rgb * max(look.key_dir.y, 0.0));
        let pendant = transfer.y * (1.-porch_field.z) * vec3<f32>(1.55, 1.05, 0.56);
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
        rm_emit += s.albedo * (0.19 * beam + 0.21 * sky) / PI;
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
            let det = scan_dx.x*scan_dy.y-scan_dx.y*scan_dy.x;
            if (abs(det)>1e-12) {
                let t = normalize((dpx*scan_dy.y-dpy*scan_dx.y)*sign(det));
                let b = normalize((dpy*scan_dx.x-dpx*scan_dy.x)*sign(det));
                s.n = normalize(n*bump.z+m.params.z*(t*bump.x-b*bump.y));
            }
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
    if (SF_FACADE_WEATHER && kit_object && (m.flags & F_GLASS) == 0u && !fc_on && !sgn_on && fw_on()) {
        // (`--facade-weather`) the run-off under each window, the soiled foot (facade_age.wgsl)
        fw_apply(&s, m, in.world, n, in.object, select(-1.0, in.aux.y * 127.0, fw_mark), cc0_daux * 127.0, in.normal.y * 6.35, dpx, dpy);
    }
    if (sl_level() != 0u && kit_object && (m.flags & F_GLASS) == 0u) {
        sl_kit_wall(&s, in.world, n, in.object, dpx, dpy); // street life (`--street-life`): graffiti, buffs, posters at the building line
    }
    if (SF_HOUSE && wall_pigment.a>.01) {
        // The source pigment already includes its scan, plaster tint and rain streaks.
        // Alpha is the coverage of the projection at material boundaries.
        s.albedo = mix(s.albedo,wall_pigment.rgb/wall_pigment.a,smoothstep(.15,.9,wall_pigment.a));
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
    if ((fa_run() & 256u) != 0u && kit_object && objects[in.object].lod_role == 4u && dot(in.normal, in.normal) > 0.25 && abs(in.normal.y) < 0.3 && frame.copy_step.z < 0.5) {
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
            return vec4<f32>(window_trace(in.world+.002*ray,ray,1e8,0u).rgb, 2.*reflection/(1.+reflection));
        }
        if (!outward) {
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
            let fresnel = 0.042 + 0.958*pow(1.0-clamp(dot(n,v),0.0,1.0),5.0);
            let alpha = fresnel + (1.0-fresnel)*0.047;
            return vec4<f32>(reflected*fresnel/alpha,alpha);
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
        if (SF_LANDMARK_ACCESS && (lm_kind == 9u || lm_kind == 10u)) {
            if (in.aux.x < 254.5) {
                s.ao = s.ao * (in.aux.x / 254.0);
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
                        let lug = (1.0 - smoothstep(0.09, 0.24, min(d1, d2))) * keep_p;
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
                } else if (acc_tag == -11 && n.y > 0.72) {
                    // Street-well broom-finished concrete landing & steps with clean rectilinear expansion joints aligned
                    // strictly to the well/escalator axis (zero 45-degree diagonal X-seams).
                    var w_u = vec2<f32>(0.7071068, -0.7071068);
                    var w_p = vec2<f32>(0.0, 0.0);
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
                        }
                    }
// sf:end
                    let w_r = vec2<f32>(-w_u.y, w_u.x);
                    let rel_w = in.world.xz - w_p;
                    let s_w = dot(rel_w, w_u);
                    let x_w = dot(rel_w, w_r);
                    let keep_j = 1.0 - smoothstep(0.004, 0.024, acc_fw);
                    let js = abs(fract((s_w + 0.55) / 1.15) - 0.5) * 1.15;
                    let jx = abs(fract((x_w + 0.55) / 1.15) - 0.5) * 1.15;
                    let joint_d = min(js, jx);
                    let joint = (1.0 - smoothstep(0.0025, 0.0065 + acc_fw * 0.5, joint_d)) * keep_j;
                    let slab_id = floor((s_w + 0.55) / 1.15) * 13.7 + floor((x_w + 0.55) / 1.15) * 29.3;
                    let slab_var = 0.96 + 0.07 * st_noise(vec2<f32>(slab_id, 4.1));
                    let broom = (st_noise(vec2<f32>(s_w * 42.0, x_w * 6.0)) - 0.5) * (1.0 - smoothstep(0.003, 0.016, acc_fw));
                    s.albedo = s.albedo * slab_var * (1.0 + 0.07 * broom) * (1.0 - 0.34 * joint);
                    s.rough = clamp(s.rough + 0.08 * joint - 0.04 * broom, 0.65, 0.95);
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
            if (dp_tag != -2 && (m.flags & F_GLASS) == 0u) {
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

        // Lighting, shadows and fog: the JS game's light rig (look_light.wgsl).
// sf:STATION+
        if (st_baked(in)) {
            var st_s = s;
            st_textured(&st_s, in.material, in.world, n, dpx, dpy); // (`--subway-art`) the station's CC0 textures
            return st_baked_light(st_s, m, v, in.world, in.color, dpx, dpy); // its bake
        }
// sf:end
        if (sx_in_bore(in.object)) {
            n_light = n;
            use_bore = true; // a tunnel bore's paint and luminaire (structures.wgsl)
        } else {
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
        if (SX_MOUTH_LIGHTING && d >= 0. && d < SX_PORTAL_DAY_M && (kind & SX_LUMINAIRE_BIT) == 0u) {
            bore_mix = sx_portal_sky_at(d) / SX_PORTAL_SKY;
        } else {
            return bore_interior;
        }
    }
    let lit = look_light(s, m, v, in.world, n_light, in.object);
// sf:HYBRID_ROOMS+
    if (SF_HYBRID_ROOMS && hybrid_tier_a_glass && !SF_GLASS_RT) {
        // Conserve Fresnel reflection & 44..56 m Tier B crossfade radiance under hardware ALPHA_BLENDING.
        return vec4<f32>(lit.rgb / max(lit.a, 0.08), lit.a);
    }
// sf:end
    if (bore_mix >= 0.0) {
        return mix(bore_interior, lit, bore_mix);
    }
// sf:PARK_AAA+
    if (park_aaa_discard) {
        discard;
    }
// sf:end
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
