// The look's per-frame uniform and the analytic sky, shared by the city
// shading (look_light.wgsl), the sky pass (look_sky.wgsl) and the post pass
// (look_post.wgsl). The sky functions are a line-for-line WGSL copy of
// eo-look's `sky.rs` (itself a port of src/render/environment-ibl.js
// `makeSkyField` / `sampleSkyRadiance` / `skyDomeRadiance` with the
// coastal-heat dome grade); every sun-only term is computed on the CPU
// (eo-look) and arrives in `look`.

// (`--true-sources`, true_sources.rs) set where this file is composed
const TRUE_SOURCES: bool = false;
// (street_retro.rs) the fragment's retroreflective cover: rgb its tint (0 to 1), w its class
// (1 sign sheeting, 2 beaded lane paint, 3 plate; 0 none)
var<private> sky_retro: vec4<f32>;

struct Look {
    // xyz toward the key light, w shadow strength (0..1)
    key_dir: vec4<f32>,
    // rgb key radiance (colour x intensity), w exposure
    key: vec4<f32>,
    rim_dir: vec4<f32>,
    rim: vec4<f32>,
    hemi_sky: vec4<f32>,
    hemi_ground: vec4<f32>,
    // rgb ambient irradiance, w scene.environmentIntensity
    ambient: vec4<f32>,
    // envMapIntensity: facade-painted, facade-glass, asphalt, sidewalk/ground
    env_class: vec4<f32>,
    // cosine-convolved SH9 of the environment (irradiance)
    // RGB irradiance coefficients. With inland waves, w of 0 and 1 carries wind x and z (m/s).
    sh: array<vec4<f32>, 9>,
    // x near, y far (three's range fog), z,w unused
    fog: vec4<f32>,
    fog_color: vec4<f32>,
    cam_pos: vec4<f32>,
    // xyz camera forward (view depth axis)
    cam_fwd: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
    cascade_vp: array<mat4x4<f32>, 3>,
    // xyz split far (view depth), w shadow fade start
    cascade_split: vec4<f32>,
    // per cascade: x normal bias (m), y depth bias (depth units), z texel (m), w max distance
    cascade_bias: array<vec4<f32>, 3>,
    // --- sky: xyz toward the sun, w sunE
    sun: vec4<f32>,
    beta_r: vec4<f32>,   // w horizon_up
    beta_m: vec4<f32>,   // w mie g
    beta_sum: vec4<f32>, // w grade
    mean: vec4<f32>,     // w twilight
    tw: vec4<f32>,       // night, ozone, belt, shadow_top_sin
    tw2: vec4<f32>,      // deep twilight, airglow, urban glow, overcast
    horizon: vec4<f32>,  // horizon radiance, w turbidity
    ground: vec4<f32>,   // ground radiance, w dome grade on (1/0)
    dg0: vec4<f32>,      // weight, veil luminance, zenith desat, horizon desat
    dg1: vec4<f32>,      // horizon lift, dome gain, skyline share, low-sun share
    dg2: vec4<f32>,      // sunward horizon desat, gradient power, skyline band width, skyline band peak
    haze_tint: vec4<f32>,
    veil_tint: vec4<f32>,
    // rgb disc radiance, w cos(disc radius)
    disc: vec4<f32>,
    // post: shoulder start, shoulder scale, saturation, contrast
    post0: vec4<f32>,
    // brightness, finish balance, vibrance, vignette
    post1: vec4<f32>,
    // density, dither amplitude, linear paper white (0 for encoded output), frame index
    post2: vec4<f32>,
    shadow_tint: vec3<f32>,
    display_headroom: f32, // peak in paper whites, zero for the legacy output
    highlight_tint: vec3<f32>,
    blender_camera: f32,
    // the camera the occlusion/bounce result was made with
    // (view-projection, eye, forward), and x = result usable (1/0),
    // y = 1 / focal length in full-resolution pixels.
    ao_vp: mat4x4<f32>,
    // xyz prior AO camera, w prior full W/H when LF phase alignment is active.
    ao_cam: vec4<f32>,
    ao_fwd: vec4<f32>,
    ao_params: vec4<f32>,
    // the street field's night practicals: x lamp pool level, y shop spill level.
    field: vec4<f32>,
    // the sky model's zenith radiance (with `horizon`: the JS skyDomeRadiance).
    dome_zenith: vec4<f32>,
    // the room drive (rooms.rs): (dusk, occupancy, shop occupancy, cool share), (office share, pixel angle).
    rooms_env: vec4<f32>,
    rooms_work: vec4<f32>,
    // the weather's dome (eo-look `upperFromRow`): overcast, isotropy, desaturation, directional horizon band (1/0); tint.
    wx: vec4<f32>,
    wx_tint: vec4<f32>,
    // x is the inverse ground-plan scale for submerged cove sediment; zero when disabled.
    // w selects immersed-subject absorption and diffuse attenuation.
    cove: vec4<f32>,
    // the filmic display transform (eo-look `tone::filmic_curve`): contrast a, shoulder d, b, c
    tone: vec4<f32>,
    // x filmic on (1/0), y the chroma gain (Oklab), z the camera look on (1/0),
    // w the season's dryness (eo_look::season::current, 0 green .. 1 golden; unread)
    tone2: vec4<f32>,
    // the filmic transform's white balance (daylight D55 to D65, Bradford), rows
    wb: array<vec4<f32>, 3>,
    // the playable house at 21 Beaver Street (look.rs `LookUniform`, house.rs): all zero while it is not installed.
    enclosure_frame: mat4x4<f32>,
    dining_lamp: vec4<f32>,
    table_light: array<vec4<f32>,3>,
    oak_finish: array<vec4<f32>,3>,
    fitted_finish: array<vec4<f32>,2>,
    kitchen_frame: array<vec4<f32>,5>,
    front_daylight: array<vec4<f32>,54>,
    wall_sample: vec4<f32>, // atlas, solar sample, cloud fraction, moving entry leaf
    wall_overcast: vec4<f32>,
    window_sample: vec4<f32>,
    porch_light: array<vec4<f32>,7>,
    // x: the open sky's upward irradiance over pi (eo-look `sky_irradiance_up`)
    house_sky: vec4<f32>,
    // the landmark decks (deck_rooms.rs, landmarks_deck.wgsl): the room
    // the player stands in (min xyz, w its sky visibility, < 0 none; max
    // xyz), and the player's feet (xyz, w the body's height, 0 none).
    deck_room_min: vec4<f32>,
    deck_room_max: vec4<f32>,
    deck_player: vec4<f32>,
    // the lift cars this frame (lift_car.rs `uniform`; lift_car.wgsl, the LIFT_CAR feature): each shown car's floor
    // middle and its heading (out of its doors `(sin w, cos w)`); x past 1e8: none.
    lift_cars: array<vec4<f32>, 16>,
    // each car's light scale, four a row (lift_car.rs `light_scales`: 1, or in a station the station's)
    lift_light: array<vec4<f32>, 4>,
    // (`--z-stabilize`) camera-relative (Relative-To-Eye) reversed-Z view-projection matrix
    // computed in f64 on CPU (camera.rs `view_proj_rel`): eliminates SF-scale f32 translation
    // cancellation when projecting `world - cam_pos`.
    view_proj_rel: mat4x4<f32>,
    // the lighting additions (look.rs `LightingOptions`), all zero while every one is off.
    // Rows (look.rs `LX_*`):
    //   0      flags: x the feature bits (read `bitcast<u32>(look.lx[0].x) & LX_BIT_*`,
    //          or `lk_lx_on`), y z w the ground bounce's sun exitance (ambient.wgsl; 0: off)
    //   1-8    far shadow (far_shadow.wgsl): per ring (rows 1-4, 5-8) three
    //          affine rows of world -> its map's clip space and a params row
    //   9      far shadow params
    //   10-11  ambient volume: origin, scale, plane mapping
    //   12     probe grid params
    //   13     light shadow params
    //   14     smooth time params
    //   15     skyline field params (`LX_SPARE`)
    //   16-23  precomputed per-frame ambient occluder/soffit/lobe constants (look.rs `populate_occluder_lx`);
    //          lx[20].w = active InteriorVolume count (0..32), lx[21].w = interior_volumes runtime enable (1/0)
    //   24     liquid simulation window: origin_x, origin_z, inv_size_m, sea_level_y (`LX_LIQUID_0`)
    //   25     liquid simulation params: grid_cells, cell_m, coastal_mode, active (`LX_LIQUID_1`)
    //   26     material exposure field origin and span (metres)
    //   27     finish weather (x = effective surface wetness)
    //   28     nearby emitter and filter counts
    //   29-44  projected sun filters, 45-52 local emissive samples
    // 53-58 active interior bounds, four boxes in parallel (min/max x, y, z)
    // 59-62 sun tile size, axes and clip origins. 63-70 packed page addresses.
    // 71-82 (`--real-windows`) the kinds of window glass (glass_types.rs), two rows each.
    // 83-84 (`--open-windows`, `--insect-screens`) the shares that are open and screened (window_openings.rs).
    // (`--true-sources`, true_sources.rs) x 1 with every source out (`lights_out`), y the switch
    sources: vec4<f32>,
    // 85-111 hold shadow pages. Row 112 points to individual surface overrides.
    lx: array<vec4<f32>, 113>,
};

// Multi-volume interior lighting descriptor (interior_volumes.rs `InteriorVolume`, 128 B = 8 x vec4<f32>).
struct InteriorVolume {
    origin_extent: vec4<f32>,
    inv_basis: vec4<f32>,
    y_bounds_flags: vec4<f32>,
    portal_rect: vec4<f32>,
    ambient_floor: vec4<f32>,
    haze_params: vec4<f32>,
    probe_box_min: vec4<f32>,
    probe_box_max: vec4<f32>,
};

// Raster and traced hits share this geometry. No resource bindings or
// uniform reads here, so inline tracing uses the same functions too.
const IV_SEAL_SUN: u32 = 1u;
const IV_SEAL_SKY: u32 = 2u;
const IV_PORTAL_FRONT: u32 = 1u;
const IV_PORTAL_BACK: u32 = 2u;
const IV_PORTAL_LEFT: u32 = 4u;
const IV_PORTAL_RIGHT: u32 = 8u;
const IV_PORTAL_TRANSLUCENT_ROOF: u32 = 16u;
const IV_ROOF_SIDES: u32 = 32u;

// Four conservative world boxes cover the active rooms. The all-zero
// layout used by a single legacy enclosure always runs the exact test.
fn iv_possible(world: vec3f, x0: vec4f, x1: vec4f, y0: vec4f, y1: vec4f, z0: vec4f, z1: vec4f) -> bool {
    let x = (vec4f(world.x) >= x0) & (vec4f(world.x) <= x1);
    let y = (vec4f(world.y) >= y0) & (vec4f(world.y) <= y1);
    let z = (vec4f(world.z) >= z0) & (vec4f(world.z) <= z1);
    return x0.x >= x1.x || any(x & y & z);
}

// A registered roof filter owns sky transmission even when fully clear.
// A haze, probe or micro-AO volume alone cannot cancel a room enclosure.
fn iv_controls_sky(flags: u32, side_mask: u32) -> bool {
    return (flags & IV_SEAL_SKY) != 0u || (side_mask & IV_PORTAL_TRANSLUCENT_ROOF) != 0u;
}

fn iv_fallback_seal(dedicated: f32, controls_sky: bool) -> f32 {
    return select(dedicated, 0.0, controls_sky);
}

// The portal mask describes specific sides. Leave other inner faces at full
// weight and put the short transition beyond the wall, not in the room.
fn iv_portal_box(flags: u32, sides: u32) -> bool {
    let explicit_roof = (sides & IV_ROOF_SIDES) != 0u;
    let doorway = (sides & 15u) != 0u &&
        (flags & (IV_SEAL_SUN | IV_SEAL_SKY)) == (IV_SEAL_SUN | IV_SEAL_SKY);
    return SF_ENCLOSED_LIGHT && (explicit_roof || doorway);
}

fn iv_side_weight(distance_in: f32, edge: f32, open: bool) -> f32 {
    if (open) { return smoothstep(0., edge, distance_in); }
    return smoothstep(-0.05, 0., distance_in);
}

// Evaluate one volume's smooth containment & portal-attenuated weight at `world`
// given preloaded bounds & local coordinates `(lx, lz)`.
fn iv_box_weight(
    yb: vec4<f32>,
    oe: vec4<f32>,
    pr: vec4<f32>,
    lx: f32,
    lz: f32,
    world_y: f32,
    closed_box: bool,
) -> f32 {
    let floor_y = yb.x;
    let ceil_y = yb.y;
    let fade = max(yb.w, 0.05);
    let w = oe.z;
    let d = oe.w;
    let sides = u32(max(pr.z, 0.) + 0.5);
    var in_y: f32;
    var in_box: f32;
    if (closed_box) {
        // Fully-sealed solid-walled boxes (underground stations): full weight 1.0 up to and
        // including the inner side walls (`lx = 0..w`, `lz = 0..d`) and ceiling slab (`ceil_y`),
        // fading smoothly to 0 across a 0.35 m wall-thickness skin outside.
        in_y = smoothstep(floor_y - fade, floor_y - 0.02, world_y)
            * (1.0 - smoothstep(select(ceil_y - 0.04, ceil_y, SF_ENCLOSED_LIGHT), ceil_y + 0.10, world_y));
        in_box = smoothstep(-0.35, 0.0, lx) * (1.0 - smoothstep(w, w + 0.35, lx))
            * smoothstep(-0.35, 0.0, lz) * (1.0 - smoothstep(d, d + 0.35, lz));
    } else if (iv_portal_box(u32(yb.z + 0.5), sides)) {
        in_y = smoothstep(floor_y - fade, floor_y - 0.02, world_y)
            * (1. - smoothstep(ceil_y, ceil_y + 0.05, world_y));
        let edge = min(fade, min(w, d) * 0.25);
        in_box = iv_side_weight(lx, edge, (sides & IV_PORTAL_LEFT) != 0u)
            * iv_side_weight(w - lx, edge, (sides & IV_PORTAL_RIGHT) != 0u)
            * iv_side_weight(lz, edge, (sides & IV_PORTAL_FRONT) != 0u)
            * iv_side_weight(d - lz, edge, (sides & IV_PORTAL_BACK) != 0u);
    } else {
        in_y = smoothstep(floor_y - fade, floor_y - 0.02, world_y)
            * (1.0 - smoothstep(ceil_y - min(fade * 0.5, 0.14), ceil_y + 0.05, world_y));
        let edge = min(fade, min(w, d) * 0.25);
        in_box = smoothstep(0.0, edge, lx) * (1.0 - smoothstep(w - edge, w, lx))
            * smoothstep(0.0, edge, lz) * (1.0 - smoothstep(d - edge, d, lz));
    }
    let base = in_y * in_box;
    if (base <= 1e-4) {
        return 0.0;
    }
    // A roof's xy are opacity coefficients, never a doorway interval.
    let open_sides = sides & 15u;
    if (open_sides == 0u || (sides & IV_ROOF_SIDES) != 0u) {
        return base;
    }
    let reach = max(pr.w, 0.5);
    let u0 = pr.x;
    let u1 = pr.y;
    var depth_w = 1.0;
    if ((open_sides & IV_PORTAL_FRONT) != 0u) {
        let door_w = select(
            0.0,
            smoothstep(u0 - 1.2, u0, lx) * (1.0 - smoothstep(u1, u1 + 1.2, lx)),
            u1 > u0,
        );
        let z_reach = mix(reach * 0.76, reach, door_w);
        depth_w = depth_w * smoothstep(0.12, max(z_reach, 0.25), lz);
    }
    if ((open_sides & IV_PORTAL_BACK) != 0u) {
        depth_w = depth_w * smoothstep(0.12, max(reach, 0.25), d - lz);
    }
    if ((open_sides & IV_PORTAL_LEFT) != 0u) {
        depth_w = depth_w * smoothstep(0.12, max(reach * 0.72, 0.25), lx);
    }
    if ((open_sides & IV_PORTAL_RIGHT) != 0u) {
        depth_w = depth_w * smoothstep(0.12, max(reach * 0.72, 0.25), w - lx);
    }
    return base * mix(0.35, 1.0, depth_w);
}

// The feature bits of `look.lx[0].x` (look.rs `LX_BIT_*`).
const LX_BIT_CASCADE_BLEND: u32 = 1u;
const LX_BIT_FAR_SHADOWS: u32 = 2u;
const LX_BIT_AMBIENT_VOLUME: u32 = 4u;
const LX_BIT_PROBE_GRID: u32 = 8u;
const LX_BIT_LIGHT_SHADOWS: u32 = 16u;
const LX_BIT_HEADLIGHT_SHADOWS: u32 = 32u;
const LX_BIT_LIT_FOG: u32 = 64u;
const LX_BIT_SMOOTH_TIME: u32 = 128u;

// begin surface optics bindings
// Surface overrides. The look holds only counts and offsets. Row zero means
// inheritance. The two key arrays use exact integer pairs, including u32::MAX.
const OP_DETAIL: bool = false;
const OP_ON: bool = false;
const OP_START: u32 = 112u;
@group(1) @binding(31) var op_data: texture_2d<f32>;
fn op_load(i: u32) -> vec4f {
    let width = textureDimensions(op_data).x;
    return textureLoad(op_data, vec2u(i % width, i / width), 0);
}
var<private> op_window: u32;
var<private> op_car: vec2u;
var<private> op_uv: vec2f;
var<private> op_front: bool = true;
// Individual measured glass uses the building profile only on that pane.
// A sticker or face selector alone must leave the underlying material intact.
fn op_uses_profile(j: u32) -> bool {
    if (j == 0u) { return false; }
    let a = op_load(j + 2u);
    let b = op_load(j + 3u);
    let window = (u32(op_load(j + 1u).w) & 4u) != 0u;
    return a.w >= 0. || b.w >= 0. || (window && (a.z >= 0. || b.x >= 0.));
}

fn op_reflects(j: u32, front: bool) -> bool {
    if (j == 0u) { return true; }
    return (u32(op_load(j + 1u).w) & select(2u, 1u, front)) != 0u;
}
fn op_find(first: u32, count: u32, key: vec2u) -> u32 {
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        let j = first + 4u * mid;
        let found = vec2u(op_load(j).xy);
        if (all(found == key)) { return j; }
        if (found.x < key.x || (found.x == key.x && found.y < key.y)) {
            lo = mid + 1u;
        } else { hi = mid; }
    }
    return 0u;
}
fn op_at(world: vec3f, key: u32, car: vec2u, pane: bool) -> u32 {
    if (!OP_ON) { return 0u; }
    let h = vec4u(look.lx[OP_START]);
    if (key != 0u && h.x != 0u) {
        let j = op_find(1u, h.x, vec2u(key >> 16u, key & 65535u));
        if (j != 0u && (pane || (u32(op_load(j+1u).w) & 4u) == 0u)) { return j; }
    }
    if (car.x != 0u && h.w != 0u) {
        let j = op_find(h.z, h.w, car);
        if (j != 0u) {
            let rect = vec4f(op_load(j).z, op_load(j+1u).xyz);
            if (rect.w == 0. || (all(op_uv >= rect.xy) && all(op_uv <= rect.zw))) { return j; }
        }
    }
    var j = h.y;
    var best = 0u;
    var rank = 1e9;
    while (j < h.z) {
        let a = op_load(j);
        let b = op_load(j+1u);
        if (a.w == 0.) {
            j = select(u32(b.w), j+2u, all(world >= a.xyz) && all(world <= b.xyz));
        } else {
            if (a.w < rank && (pane || (u32(b.w) & 4u) == 0u) && all(abs(world-a.xyz) <= b.xyz)) {
                best = j;
                rank = a.w;
            }
            j += 4u;
        }
    }
    return best;
}
// end surface optics bindings

// Unlike feature switches this is a per-view coordinate-space marker.
fn lk_regional_view() -> bool {
    return (bitcast<u32>(look.lx[0].x) & 256u) != 0u;
}

// The regional acceleration structure covers 768 m around the tangent
// origin. Reserve 380 m for the longest primary ray and 4 m for its bias.
fn lk_rt_cut_end(fade_end: f32) -> f32 {
    return min(fade_end, 384.);
}

// The inverse projection undoes camera rotation but omits eye translation.
// Use the same XZ disk as planet::lighting::intersects, even at elevation.
fn lk_rt_radius_squared(rel: vec3f) -> f32 {
    let xz = rel.xz + look.cam_pos.xz;
    return dot(xz, xz);
}

// Keep XYZ camera-relative for reprojection. Zero depth marks an invalid
// receiver for every consumer, including probe donors and contact samples.
fn lk_rt_receiver(rel: vec3f, depth: f32, fade_end: f32) -> vec4f {
    if (lk_regional_view()) {
        let limit = lk_rt_cut_end(fade_end);
        if (!(lk_rt_radius_squared(rel) < limit * limit)) {
            return vec4f(rel, 0.);
        }
    }
    return vec4f(rel, depth);
}

// Whether a lighting addition is on this frame (`bit`: one of LX_BIT_*).
// SF_LX_BITS (look.rs `ShaderFeatures`) are the additions compiled in: one
// off at start folds to false here and its code leaves the pipeline.
fn lk_lx_on(bit: u32) -> bool {
    return (SF_LX_BITS & bit) != 0u && (bitcast<u32>(look.lx[0].x) & bit) != 0u;
}

// wet-surface-reflection.js `skyDomeRadiance`: the sky model's horizon
// and zenith radiance mixed on the direction's elevation, clamped at the
// horizon (a downward ray reads the horizon colour), exponent
// SKY_DOME_ELEVATION_EXPONENT 0.62. The glazing's open-sky test and its
// own-ray sky term read this dome, not the visible one.
fn lk_js_dome(d: vec3<f32>) -> vec3<f32> {
    let e = clamp(d.y, 0.0, 1.0);
    return mix(look.horizon.xyz, look.dome_zenith.xyz, pow(e, 0.62));
}

const LK_PI: f32 = 3.14159265;
const LK_DEG: f32 = 0.0174532925;

// Mapped Aquatic Park district, feathered toward the open Bay. Input in map metres.
fn lk_cove_weight(p: vec2<f32>) -> f32 {
    let lo = smoothstep(vec2<f32>(-725.0, -3750.0), vec2<f32>(-635.0, -3620.0), p);
    let hi = 1.0 - smoothstep(vec2<f32>(-150.0, -3150.0), vec2<f32>(-65.0, -3030.0), p);
    return lo.x * lo.y * hi.x * hi.y;
}

// Correlated Smith GGX integrated over incident directions at F0 = 1
// and F0 = 0. tools/critic/conductor_integral.py regenerates both fits.
// Valid on N.V [0.15, 1] and roughness [0.5, 1]. The first term is
// also the normalization of the broad ray estimate in rt_gi.
fn lk_rough_albedo(nv: f32, rough: f32) -> vec2f {
    let x = clamp(4. * (rough - 0.75), -1., 1.);
    let t = vec4f(1., x, x*x, x*x*x);
    let y = 1. - clamp(nv, 0.15, 1.);
    let u = vec4f(1., y, y*y, y*y*y);
    let energy = dot(u, vec4f(
        dot(t, vec4f(0.625955, -0.35623, -0.0172104, 0.0531364)),
        dot(t, vec4f(0.0412141, 0.2409086, 0.1079429, -0.1295661)),
        dot(t, vec4f(-0.1374509, 0.1595318, -0.2554805, 0.0285178)),
        dot(t, vec4f(0.3941031, -0.0920915, 0.1329407, 0.0732364))));
    let bias = dot(u, vec4f(
        dot(t, vec4f(-0.000269, -0.0000622, 0.0002579, -0.0001865)),
        dot(t, vec4f(0.0113376, 0.0011424, -0.0071386, 0.0041269)),
        dot(t, vec4f(-0.0365672, -0.0121624, 0.0136636, -0.0005379)),
        dot(t, vec4f(0.0960248, -0.05236, 0.0352397, -0.0213876))));
    return vec2f(energy, max(0., bias));
}

// For smoother conductors, integrate over the GGX half-vector CDF
// (tools/critic/conductor_integral.py). Fit only the departure from
// a perfect mirror so a polished surface has no spurious broad lobe.
// Valid on N.V [0.15, 1], roughness [0, 0.52].
fn lk_glossy_albedo(nv: f32, rough: f32) -> vec2f {
    let x = 4. * rough * rough;
    let t = (x*x) * vec4f(1., x, x*x, x*x*x);
    let v = clamp(nv, 0.15, 1.);
    let y = (1. - v) / (1. + v);
    let u = vec4f(1., y, y*y, y*y*y);
    let energy = 1. + dot(u, vec4f(
        dot(t, vec4f(-0.0133712, -0.26616, 0.3231751, -0.1279561)),
        dot(t, vec4f(-1.7515984, 7.5559909, -10.2126581, 4.264762)),
        dot(t, vec4f(9.5357947, -45.2625603, 59.4425369, -23.9651086)),
        dot(t, vec4f(-15.6038867, 63.8479521, -77.9165286, 30.1386528))));
    let bias = pow(1. - v, 5.) + dot(u, vec4f(
        dot(t, vec4f(0.1157226, -0.3923773, 0.4362826, -0.1605175)),
        dot(t, vec4f(-3.8251012, 12.5476385, -13.6939313, 4.979421)),
        dot(t, vec4f(22.3158374, -68.8775454, 72.9341875, -26.0641883)),
        dot(t, vec4f(-31.566228, 90.1441831, -92.0895088, 32.2661114))));
    return vec2f(min(1., energy), clamp(bias, 0., energy));
}

// Compare the widths (alpha = roughness squared) of the two GGX lobes.
// Keep small normal-map and quantization differences within the same
// lobe. At a quarter-width change the angular estimate is no longer
// interchangeable. Irradiance itself is independent of this test.
fn lk_lobe_support(a: f32, b: f32) -> f32 {
    let r = clamp(vec2f(a, b), vec2f(0.50), vec2f(1.));
    let width = r * r;
    return 1. - smoothstep(0.0625, 0.25, abs(width.x - width.y) / max(width.x, width.y));
}

// Freeze spike rejection at the lighting rig's scale during camera
// adaptation. The spare SH component is zero in the legacy path.
fn lk_bounce_scale() -> f32 {
    return select(look.key.w, look.sh[3].w, look.sh[3].w > 0.);
}

const TRANSPORT_FAST: bool = false;
fn transport_fast() -> bool {
    return TRANSPORT_FAST;
}

// lx[27].y holds the exact 12-bit integer from transport::FEATURES.
fn transport_enabled(bit: u32) -> bool {
    return (u32(look.lx[27].y) & bit) != 0u;
}

fn lk_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// sf:PANE_BITS+
// (`--glass-detail`) A pane's normal in the thin G-buffer. Ten bits an axis turn a mirror by up to
// 0.16 degrees, three pixels in play, so a bowed pane broke its reflection into steps. Every reader
// normalizes what it loads, so the length is free: its 64 steps hold three more bits for each of
// the two lesser axes, for the traced mirror alone. The lesser axes stay below the greatest one
// (0.9965), so both ends agree on which it is.
const LK_PANE_TOP: f32 = 6399.0; // 800 coarse steps of 8
fn lk_pane_axis(a: vec3<f32>) -> u32 {
    return select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z);
}
fn lk_pane_pack(n: vec3<f32>) -> vec3<f32> {
    let axis = lk_pane_axis(abs(n));
    var q = n;
    if (axis == 1u) { q = n.yzx; } else if (axis == 2u) { q = n.zxy; }
    let fine = vec2<u32>((q.yz / abs(q.x) * (0.9965 * 0.5) + 0.5) * LK_PANE_TOP + 0.5);
    let m = (1023.0 - 2.0 * f32((fine.x & 7u) * 8u + (fine.y & 7u))) / 1023.0;
    let coarse = (vec2<f32>(fine & vec2<u32>(~7u)) + 4.0) / LK_PANE_TOP * 2.0 - 1.0;
    q = vec3<f32>(select(-1.0, 1.0, q.x >= 0.0), coarse) * m;
    if (axis == 1u) { q = q.zxy; } else if (axis == 2u) { q = q.yzx; }
    return q * 0.5 + 0.5;
}
fn lk_pane_unpack(e: vec3<f32>) -> vec3<f32> {
    let o = round(e * 1023.0) * 2.0 - 1023.0;
    let axis = lk_pane_axis(abs(o));
    var q = o;
    if (axis == 1u) { q = o.yzx; } else if (axis == 2u) { q = o.zxy; }
    let m = abs(q.x);
    let bits = u32(clamp((1023.0 - m) * 0.5, 0.0, 63.0));
    let coarse = floor((q.yz / m * 0.5 + 0.5) * LK_PANE_TOP / 8.0) * 8.0;
    let t = ((coarse + vec2<f32>(f32(bits >> 3u), f32(bits & 7u))) / LK_PANE_TOP * 2.0 - 1.0) / 0.9965;
    q = vec3<f32>(sign(q.x), t);
    if (axis == 1u) { q = q.zxy; } else if (axis == 2u) { q = q.yzx; }
    return normalize(q);
}
// sf:end

// One lamp support test for both the clustered diffuse handoff and ray proposals.
fn lk_di_support(kind: u32, reach: f32, intensity: f32, outer: f32, pad: f32) -> bool {
    if (kind == 5u || kind == 6u || kind == 10u) { return false; }
    // Only the clustered receiver knows the map's actual return in the
    // handoff band. Nearby mapped lamps (.25) still use direct sampling.
    if ((kind == 0u || kind == 3u) && pad >= -1. && fract(pad) == 0.375) { return false; }
// sf:RT_INTERIOR_EMITTERS+
    if ((kind == 4u || kind == 11u) && outer < 0.) {
        return reach > 0. && intensity > 0.;
    }
// sf:end
    return reach > 0.1 && intensity > 0.;
}

// The same axial focus applies before visibility in clustered and sampled lighting.
fn lk_road_floor_irradiance(e: f32, kind: u32, dir_y: f32, normal_y: f32, ca: f32) -> f32 {
    if (kind == 3u && dir_y < -0.5 && normal_y > 0.65) {
        let ca_p = clamp(ca, 0.0, 1.0);
        return e * mix(0.74, 1.28, pow(ca_p, 1.9));
    }
    return e;
}

fn lk_smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// sf:SUPERMARKET+
// Shared finite-size diffuser attenuation for interior practical lights.
// The near distance floor is for attenuation, not for the cone or range.
fn lk_interior_diffuser_d2(distance_squared: f32, size: f32) -> f32 {
// sf:SUPERMARKET&BULB_LIGHT+
    // (`--bulb-light`) below 0 a bulb: the light of a globe that large, as from its middle
    if (size < 0.0) { return max(distance_squared, size * size); }
// sf:SUPERMARKET+
    return max(distance_squared, 0.04) + 0.45 * clamp(size, 0.25, 1.2) + 0.22;
}
// sf:end

// sf:SUPERMARKET|INTERIOR_VOLUMES+
// Raster's existing retail lobe concentrates overhead spill on horizontal
// receivers. Callers retain their own lamp visibility and cosine factors.
fn lk_interior_floor_shape(shape: f32, ca: f32, normal_y: f32) -> f32 {
    let ca_p = clamp(ca, 0.0, 1.0);
    let ies_pool = pow(ca_p, 2.05) * 1.38 * smoothstep(0.02, 0.32, ca);
    let floor_w = smoothstep(0.55, 0.80, normal_y);
    return mix(shape, ies_pool, floor_w * 0.82);
}
// sf:end

// Preetham extinction for a view elevation (`preethamRow`).
fn lk_fex(dy: f32) -> vec3<f32> {
    let up = max(dy, 0.0);
    let za = acos(clamp(up, 0.0, 1.0));
    let inv = 1.0 / (cos(za) + 0.15 * pow(93.885 - za / LK_DEG, -1.253));
    let sr = 8.4e3 * inv;
    let sm = 1.25e3 * inv;
    return exp(-(look.beta_r.xyz * sr + look.beta_m.xyz * sm));
}

// The upper hemisphere for one direction (`upperFromRow`), clear weather
// (overcast, isotropy and desaturation are 0 in the clear profile).
fn lk_sky_upper(d: vec3<f32>) -> vec3<f32> {
    let dy = d.y;
    let cos_t = clamp(dot(d, look.sun.xyz), -1.0, 1.0);
    let fex = lk_fex(dy);
    let r_cos = cos_t * 0.5 + 0.5;
    let r_phase = 0.05968310365946075 * (1.0 + r_cos * r_cos);
    let g = look.beta_m.w;
    let g2 = g * g;
    let q = max(1.0 - 2.0 * g * cos_t + g2, 1e-6);
    let m_phase = 0.07957747154594767 * ((1.0 - g2) / (q * sqrt(q)));
    let beta_theta = look.beta_r.xyz * r_phase + look.beta_m.xyz * m_phase;
    let ratio = beta_theta / look.beta_sum.xyz;
    let sun_e = look.sun.w;
    let in_scatter = max(sun_e * ratio * (vec3<f32>(1.0) - fex), vec3<f32>(0.0));
    var lin = in_scatter * sqrt(in_scatter);
    let horizon_term = sqrt(max(sun_e * ratio * fex, vec3<f32>(0.0)));
    lin = lin * mix(vec3<f32>(1.0), horizon_term, look.beta_r.w);
    // the weather's dome, as eo-look `upper_from_row`: toward the CIE
    // overcast gradient (1.5 x the mean, (1 + 2 sin el) / 3), toward the mean
    // by isotropy, desaturated, x the grade and the tint (identity in clear).
    var base = (lin + 0.1 * fex) * 0.04 + vec3<f32>(0.0, 0.0003, 0.00075);
    let cie = (1.0 + 2.0 * max(dy, 0.0)) / 3.0;
    base = mix(base, look.mean.xyz * 1.5 * cie, look.wx.x);
    base = mix(base, look.mean.xyz, look.wx.y);
    base = mix(base, vec3<f32>(lk_luma(base)), clamp(look.wx.z, 0.0, 1.0));
    var out = base * look.beta_sum.w * select(look.wx_tint.xyz, vec3<f32>(1.0), look.wx_tint.x <= 0.0);
    // Afterglow.
    let s = clamp(abs(dy), 0.0, 1.0);
    let hw = (1.0 - s) * (1.0 - s) * (1.0 - s);
    let twilight = look.mean.w;
    if (twilight > 0.0 && cos_t > 0.0) {
        out = out + twilight * hw * cos_t * cos_t * vec3<f32>(0.160, 0.075, 0.055);
    }
    let night = look.tw.x;
    if (night > 0.0) {
        let glow = night * look.tw2.z;
        let hw3 = hw * hw * hw;
        out = out + glow * vec3<f32>(0.0090 + 0.0520 * hw3, 0.0104 + 0.0328 * hw3, 0.0176 + 0.0176 * hw3);
        let k2 = 0.9732383; // (6371 / (6371 + 87))^2
        let air = look.tw2.y * min(4.0, 1.0 / sqrt(max(1.0 - k2 * (1.0 - s * s), 1e-6)));
        out = out + air * vec3<f32>(0.00107, 0.00161, 0.00129);
    }
    let ozone = look.tw.y;
    let belt = look.tw.z;
    let deep = look.tw2.x;
    if (ozone > 0.0 || belt > 0.0 || deep > 0.0) {
        let top = look.tw.w;
        let lit = lk_smooth(top - 0.052, top + 0.052, s);
        let sunward = max(cos_t, 0.0);
        let antisun = max(-cos_t, 0.0);
        let a2 = antisun * antisun;
        let oz = ozone * (0.55 + 0.45 * (1.0 - s) * (1.0 - s));
        if (oz > 0.0) {
            out = out + oz * mix(1.0, lit, a2) * (0.55 + 0.45 * sunward) * vec3<f32>(0.0075, 0.0225, 0.0640);
        }
        let band = lk_smooth(0.0, 0.139173, s) * (1.0 - lk_smooth(0.139173, 0.438371, s));
        let br = belt * band;
        if (br > 0.0) {
            out = out + br * lit * a2 * vec3<f32>(0.0780, 0.0345, 0.0300);
        }
        let dr = deep * mix(0.22, 1.0, hw);
        if (dr > 0.0) {
            out = out + dr * sunward * sunward * vec3<f32>(0.0520, 0.0370, 0.0420);
        }
    }
    return out;
}

// the lower hemisphere, a street (sky.rs `ground_field`, a port of
// environment-ibl.js `makeGroundField`; GF_* constants generated by look.rs).
fn lk_band(s: f32, a: f32, b: f32, c: f32) -> f32 {
    return lk_smooth(a, b, s) * (1.0 - lk_smooth(b, c, s));
}

fn lk_ground_field(d: vec3<f32>) -> vec3<f32> {
    let s = clamp(-d.y, 0.0, 1.0);
    let pavement = lk_smooth(GF_S_KERB * 0.8, GF_S_KERB * 1.2, s);
    let far = 1.0 - lk_smooth(GF_S_FAR_WALK * 0.75, GF_S_FAR_KERB * 1.35, s);
    let carriage = max(1.0 - pavement - far, 0.0);
    let grazing = 1.0 - s;
    let clearing = 1.0 - GF_CLUTTER * (1.0 - lk_smooth(0.0, GF_CLUTTER_SIN, s));
    let g2 = grazing * grazing;
    let spec = GF_SPEC_MAX * g2 * g2 * grazing * clearing;
    let r = length(d.xz);
    var axis_dot = 0.0;
    if (r > 1e-6) {
        axis_dot = clamp(dot(d.xz, GF_AXIS) / r, -1.0, 1.0);
    }
    let two = 2.0 * axis_dot * axis_dot - 1.0;
    let four = 2.0 * two * two - 1.0;
    let open = clamp(0.5 + 0.5 * mix(two, four, GF_CROSS_SHARE), 0.0, 1.0);
    let far_open = far * open;
    let far_wall = far - far_open;
    let road = (carriage + far_open) * GF_ROAD_RATIO;
    let wall = far_wall * GF_WALL_RATIO;
    let sheen = spec * (GF_WALLED_SHARE + (1.0 - GF_WALLED_SHARE) * open);
    let mirror = lk_sky_upper(vec3<f32>(d.x, -d.y, d.z));
    let diffuse = look.ground.xyz * (pavement + road * GF_ROAD_TINT + wall * GF_WALL_TINT);
    let reflected = mix(look.horizon.xyz, mirror, GF_SHARPNESS);
    var out = diffuse * (1.0 - sheen) + reflected * sheen;
    if (look.field.x > 0.0) {
        out = out + look.field.x * lk_band(s, 0.030, 0.132, 0.40) * (0.45 + 0.55 * open) * GF_POOL_COLOR;
    }
    if (look.field.y > 0.0) {
        out = out + look.field.y * lk_band(s, 0.16, 0.38, 0.80) * pow(1.0 - open, 1.5) * GF_SPILL_COLOR;
    }
    return out;
}

// `sampleSkyRadiance`: the dome, and below the horizon the street field.
fn lk_sky_sample(d: vec3<f32>) -> vec3<f32> {
    // (`lights_out`) the dome is worked out here from the atmosphere, not read from a light that
    // goes out with the others: it is a source, and goes out here
    let sky = lk_sky_upper(d) * (1.0 - look.sources.x);
    if (d.y >= 0.0) {
        return sky;
    }
    let t = lk_smooth(0.0, 0.0157074, -d.y);
    return mix(sky, lk_ground_field(d) * (1.0 - look.sources.x), t);
}

// `lk_sky_sample` without its branch, for use deep inside a very long shader. Apple's compiler lost
// values kept since the shader's start in the few pixels that took the branch below the horizon:
// black specks on the cars' clear coats. Above the horizon the weight is 0 and the sky unchanged.
fn lk_sky_sample_flat(d: vec3<f32>) -> vec3<f32> {
    return mix(lk_sky_upper(d), lk_ground_field(d), lk_smooth(0.0, 0.0157074, -d.y)) * (1.0 - look.sources.x);
}

fn lk_grade_dome(rgb: vec3<f32>, to_horizon: f32, horizon_desat: f32) -> vec3<f32> {
    return lk_grade_dome_veil(rgb, to_horizon, horizon_desat, to_horizon);
}

// `lk_grade_dome` with the veil's own horizon weight (eo-look `grade_dome_veil`).
fn lk_grade_dome_veil(rgb: vec3<f32>, to_horizon: f32, horizon_desat: f32, veil_to_horizon: f32) -> vec3<f32> {
    let w = look.dg0.x;
    let des = mix(look.dg0.z, horizon_desat, to_horizon) * w;
    let lift = 1.0 + look.dg1.x * to_horizon * w;
    let y = lk_luma(rgb);
    let tint = look.haze_tint.xyz / lk_luma(look.haze_tint.xyz);
    let grey = y * mix(vec3<f32>(1.0), tint, to_horizon);
    let veil = look.dg0.y * (1.0 - veil_to_horizon);
    let vt = look.veil_tint.xyz / lk_luma(look.veil_tint.xyz);
    return (mix(rgb, grey, des) * lift + veil * vt) * look.dg1.y;
}

// eo-look `aureole_factor`: x (angle / 30 deg)^2 within 30 deg of the sun, at least 0.06.
fn lk_aureole(d: vec3<f32>) -> f32 {
    let a = acos(clamp(dot(d, look.sun.xyz), -1.0, 1.0)) / (30.0 * LK_DEG);
    let f = select(max(a * a, 0.06), 1.0, a >= 1.0);
    return mix(1.0, f, lk_smooth(-0.0175, 0.035, look.sun.y));
}

// eo-look `afterglow_arch`: the twilight arch toward the set sun.
fn lk_afterglow(d: vec3<f32>, strength: f32) -> vec3<f32> {
    let dh = length(d.xz);
    let sh = length(look.sun.xz);
    if (d.y < -0.02 || dh < 1e-6 || sh < 1e-6) {
        return vec3<f32>(0.0);
    }
    let c = max(dot(d.xz, look.sun.xz) / (dh * sh), 0.0);
    let el = max(d.y, 0.0);
    let w = c * c * c * exp(-el / 0.13);
    let t = lk_smooth(0.0, 0.16, el);
    return strength * w * mix(vec3<f32>(2.05, 0.92, 0.36), vec3<f32>(1.20, 1.02, 0.66), t);
}

// `skyDomeRadiance`: what the sky pass paints.
fn lk_sky_dome(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    var base = lk_sky_sample(d);
    var haze = look.horizon.xyz;
    // eo-look `SkyExt` (`wx.w` on, `wx_tint.w` afterglow): the band toward
    // this azimuth's own low sky 2 deg up, the veil kept to the horizon, the
    // aureole narrowed, and the twilight arch toward the set sun.
    let ext = look.wx.w > 0.5;
    if (ext) {
        base = base * lk_aureole(d);
        let hh = length(d.xz);
        if (hh > 1e-6) {
            let bd = normalize(vec3<f32>(d.x / hh, 0.0349, d.z / hh));
            haze = lk_sky_sample(bd) * lk_aureole(bd);
        }
    }
    var skyline = 0.0;
    if (look.ground.w > 0.5) {
        let to_horizon = pow(1.0 - clamp(d.y, 0.0, 1.0), look.dg2.y);
        var hd = look.dg0.w;
        let sun_h = length(look.sun.xz);
        let view_h = length(d.xz);
        if (look.dg1.w > 0.0 && sun_h > 1e-6 && view_h > 1e-6) {
            let gap = max(dot(d.xz, look.sun.xz) / (sun_h * view_h), 0.0);
            hd = mix(look.dg0.w, look.dg2.x, gap * gap * look.dg1.w);
        }
        base = lk_grade_dome_veil(base, to_horizon, hd, select(to_horizon, 0.0, ext));
        haze = lk_grade_dome_veil(haze, 1.0, hd, select(1.0, 0.0, ext));
        skyline = look.dg1.z * lk_smooth(0.9, 1.1, lk_luma(haze) / max(lk_luma(base), 1e-6));
    }
    if (look.wx_tint.w > 0.0) {
        base = base + lk_afterglow(d, look.wx_tint.w);
        let hh = length(d.xz);
        if (hh > 1e-6) {
            haze = haze + lk_afterglow(vec3<f32>(d.x / hh * sqrt(1.0 - 0.0349 * 0.0349), 0.0349, d.z / hh * sqrt(1.0 - 0.0349 * 0.0349)), look.wx_tint.w);
        }
    }
    var bw = mix(0.06, 0.22, clamp((look.horizon.w - 2.0) / 8.0, 0.0, 1.0));
    var bp = 0.42;
    if (skyline > 0.0) {
        bw = mix(bw, max(bw, look.dg2.z), skyline);
        bp = mix(bp, max(bp, look.dg2.w), skyline);
    }
    let b = 1.0 - clamp(abs(d.y) / bw, 0.0, 1.0);
    let band = b * b * bp;
    let below = lk_smooth(0.035, -0.02, d.y);
    // (`lights_out`) the dome is a real source
    return mix(base, haze, clamp(band + below * 0.94, 0.0, 1.0)) * (1.0 - look.sources.x);
}
// ---- Glass optics: the one place for the glass maths every pipeline shares ----
// Building panes, city glass, car and rail glass, far facades and the traced
// reflections all read their Fresnel here, so a change to how glass reflects is
// made once. Pure scalar maths only (no environment reads), so the ray-traced
// passes, which get this file but not look_light.wgsl, can call it too.
// `nv` is the cosine between the normal and the eye, already guarded by the caller
// (each site keeps its own floor, 0, 1e-4 or 1e-3, so its output is unchanged).

// Schlick's Fresnel from a face's reflectance head-on `f0`, at exponent `p`
// (5 is Schlick's own; the double-pane estimates use 4).
fn glass_schlick(f0: f32, nv: f32, p: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - nv, p);
}

fn glass_schlick3(f0: vec3<f32>, nv: f32, p: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, p);
}

// Two faces of reflectance `r` with the light bouncing between them (a single
// sheet's two faces, or a sealed double-pane unit read as one coated face):
// `2R / (1 + R)`, no absorption (rooms.wgsl `rm_pane_igu` is the absorbing model).
fn glass_igu(r: f32) -> f32 {
    return (2.0 * r) / (1.0 + r);
}

fn glass_igu3(r: vec3<f32>) -> vec3<f32> {
    return (2.0 * r) / (vec3<f32>(1.0) + r);
}

// The share of a traced reflection kept under the surface's specular occlusion
// `so`: real rays already resolve what blocks them, so only a little of the
// screen's occlusion is applied on top.
fn glass_trace_occ(so: f32) -> f32 {
    return mix(0.86, 1.0, so);
}

// What a coated pane of reflectance `f0` reflects beyond the plain 0.04 the
// light rig already gives every glass face (far facades: hlod_draw.wgsl
// `hl_glass_sky`, far_box.wgsl `fb_glass_sky`).
fn glass_far_extra(f0: vec3<f32>, nv: f32) -> vec3<f32> {
    let fres = pow(1.0 - nv, 5.0);
    let f = f0 + (vec3<f32>(1.0) - f0) * fres;
    return max(f - vec3<f32>(0.04 + 0.96 * fres), vec3<f32>(0.0));
}
// sf:MIP_BIAS+

// Global negative MIP bias gradient scale (`look.cam_fwd.w` carries log2 bias <= 0.0):
// scales screen-space UV gradients by 2^bias when TSR or TAAU/DRS is active.
fn taau_grad_scale() -> f32 {
    return select(1.0, exp2(look.cam_fwd.w), look.cam_fwd.w < -1e-4);
}
// sf:end
// sf:DRS+
// Zero-allocation dynamic resolution scaling active sub-rect helpers.
// `look.wb[0].w`, `look.wb[1].w`: current frame active scene sub-rect `(rw, rh)` (even, clamped 64..=out).
// `look.wb[2].w`, `look.dome_zenith.w`: previous frame half-res AO/GI sub-rect `(ao_w, ao_h)` matching `look.ao_vp`.
fn drs_active_dims(alloc: vec2<u32>) -> vec2<i32> {
    let hi = max(vec2<i32>(alloc), vec2<i32>(1));
    if (look.wb[0].w > 0.5 && look.wb[1].w > 0.5) {
        return clamp(vec2<i32>(i32(look.wb[0].w + 0.5), i32(look.wb[1].w + 0.5)), vec2<i32>(1), hi);
    }
    return hi;
}

fn drs_ao_dims(alloc: vec2<u32>) -> vec2<i32> {
    let hi = max(vec2<i32>(alloc), vec2<i32>(1));
    if (look.wb[2].w > 0.5 && look.dome_zenith.w > 0.5) {
        return clamp(vec2<i32>(i32(look.wb[2].w + 0.5), i32(look.dome_zenith.w + 0.5)), vec2<i32>(1), hi);
    }
    return hi;
}

fn drs_clamp_uv(uv: vec2<f32>, act: vec2<f32>, alloc: vec2<f32>) -> vec2<f32> {
    let a = max(alloc, vec2<f32>(1.0));
    let scale = clamp(act / a, vec2<f32>(0.0), vec2<f32>(1.0));
    let ht = 0.5 / a;
    return clamp(uv * scale, ht, max(scale - ht, ht));
}
// sf:end
// sf:PROCEDURAL_AA_ALL+
// Analytic box-filtered procedural anti-aliasing (`--procedural-aa` / `--no-procedural-aa`,
// `SF_PROCEDURAL_AA`): band-limits high-frequency procedural steps, periodic stripes, grids,
// and sine waves over the screen-space pixel footprint `fw`, converging smoothly to the exact
// analytical DC mean as frequency approaches Nyquist. Compiled out completely when off.

fn aa_smooth_step(edge: f32, x: f32, fw: f32) -> f32 {
    return clamp((x - edge) / max(fw, 1e-4) + 0.5, 0.0, 1.0);
}

fn aa_filtered_stripe(coord: f32, duty: f32, fw: f32) -> f32 {
    let d = clamp(duty, 0.0, 1.0);
    if (d <= 0.0) {
        return 0.0;
    }
    if (d >= 1.0) {
        return 1.0;
    }
    let w = max(fw, 1e-4);
    let u = fract(coord);
    let x0 = u - 0.5 * w;
    let x1 = u + 0.5 * w;
    let i0 = floor(x0) * d + min(fract(x0), d);
    let i1 = floor(x1) * d + min(fract(x1), d);
    let box_avg = clamp((i1 - i0) / w, 0.0, 1.0);
    return mix(box_avg, d, smoothstep(0.75, 1.5, w));
}

fn aa_filtered_line(coord: f32, line_w: f32, fw: f32) -> f32 {
    let d = clamp(line_w, 0.0, 1.0);
    return aa_filtered_stripe(coord + 0.5 * d, d, fw);
}

fn aa_filtered_grid(coord: vec2<f32>, line_w: vec2<f32>, fw: vec2<f32>) -> f32 {
    let lx = aa_filtered_line(coord.x, line_w.x, fw.x);
    let ly = aa_filtered_line(coord.y, line_w.y, fw.y);
    return lx + ly - lx * ly;
}

fn aa_filtered_sin(phase: f32, fw_phase: f32) -> f32 {
    let fw = min(max(fw_phase, 0.0), 32.0);
    return sin(phase) * exp(-0.125 * fw * fw);
}
// sf:end

// Engine-level Z-fighting stabilization (`--z-stabilize` / `--no-z-stabilize`, `SF_Z_STABILIZE`):
// 1. Camera-relative (Relative-To-Eye) projection `view_proj_rel * (world - cam_pos)` eliminates
//    city-scale `f32` translation cancellation when walking.
// 2. Deterministic reversed-Z relative clip-depth layering (`clip.z *= 1.0 - back_eps`) breaks
//    coplanar ties across 9 surface priority ranks (`0..8`) and 32 spatially-stable per-object
//    slots inside each rank. Strictly shrinks reversed-Z `z_ndc` inside `[0, 1]`, so it never
//    clips near/far planes and keeps constant `Depth32Float` ULP spacing from 0.5 m to 13 km.
//    Dead-code eliminated completely when `SF_Z_STABILIZE` is false.
const ZSTAB_MAX_RANK: u32 = 8u;
const ZSTAB_RANK_STEP: f32 = 4.5e-5;
const ZSTAB_SLOT_STEP: f32 = 1.2e-6;

fn zstab_hash(a: u32, b: u32, c: u32, d: u32) -> u32 {
    var h = a * 73856093u ^ b * 19349663u ^ c * 83492791u ^ d * 2654435761u;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    h = (h ^ (h >> 16u)) * 0x45d9f3bu;
    return h ^ (h >> 16u);
}

fn zstab_project(
    world: vec3<f32>,
    fallback_vp: mat4x4<f32>,
    view_proj_rel: mat4x4<f32>,
    cam_pos: vec3<f32>,
    is_probe: bool,
    rank: u32,
    sub_slot: u32,
) -> vec4<f32> {
    if (!SF_Z_STABILIZE || is_probe) {
        return fallback_vp * vec4<f32>(world, 1.0);
    }
    var clip = view_proj_rel * vec4<f32>(world - cam_pos, 1.0);
    let inv_rank = f32(ZSTAB_MAX_RANK - min(rank, ZSTAB_MAX_RANK));
    let slot = f32(sub_slot & 31u);
    let back_eps = inv_rank * ZSTAB_RANK_STEP + slot * ZSTAB_SLOT_STEP;
    clip.z = clip.z * (1.0 - back_eps);
    return clip;
}

// ---- Glass panes: the one pane model (`--pane-grid` routes every glass path through it) ----
// As glazing is set (rooms.wgsl `--window-glass` notes): a pane within about 1/8 in over 5 ft of
// its neighbours' plane (~0.13 degree; glazing tolerances, INFERRED), so a facade reflects its
// street as one picture broken at the joints, not pane-sized pieces at different heights; a sealed
// unit's pillow bow, 1-3 mm at the centre of a 1.5 m unit (~0.2 degree at its edges, INFERRED from
// IGU deflection under temperature and barometric change); and a tempered sheet's roller wave,
// ~0.05 mm over a 300 mm period (~0.06 degree; ASTM C1048 allows more, INFERRED). Radians of slope.
const GLASS_PANE_TILT: f32 = 0.0022;
const GLASS_PANE_BOW: f32 = 0.0040;
const GLASS_WAVE_SLOPE: f32 = 0.0011;
const GLASS_WAVE_M: f32 = 0.30;
// sf:PANE_GRID+
// Bound the combined two-axis slope below a quarter degree, including at the edge midpoint.
const GLASS_MAX_SLOPE: f32 = 0.0043;
// sf:end

// four uniform 0..1 numbers for the pane keyed by `key` (its cell, and its building or wall)
fn glass_pane_hash(key: vec3<f32>) -> vec4<f32> {
    let h1 = fract(sin(dot(key, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
    return vec4<f32>(h1, fract(h1 * 31.7 + 0.13), fract(h1 * 57.3 + 0.71), fract(h1 * 83.9 + 0.29));
}

// the slope (along the wall, up) of a pane's normal off its wall's plane: its small tilt, its
// pillow (a sealed unit bulges outward more often than in; the slope grows from its centre to its
// edges, less along an edge's middle than at its corners' diagonals), and its roller wave (crests
// along the rollers, horizontal as most sheets are hung). `h` the pane's numbers
// (`glass_pane_hash`), `q` where in the pane (-1..1), `ly` metres up from its bottom edge;
// `keep` fades it all to the wall's plane as the pane shrinks under a pixel, `wave_keep` the wave.
fn glass_pane_slope(h: vec4<f32>, q: vec2<f32>, ly: f32, keep: f32, wave_keep: f32) -> vec2<f32> {
    let tilt = (h.xy - 0.5) * (2.0 * GLASS_PANE_TILT);
    let bow = (h.z * 1.3 - 0.3) * GLASS_PANE_BOW;
    let pillow = vec2<f32>(q.x * (1.0 - 0.45 * q.y * q.y), q.y * (1.0 - 0.45 * q.x * q.x)) * bow;
    let wave = GLASS_WAVE_SLOPE * sin(6.2831853 * (ly / GLASS_WAVE_M + h.w)) * wave_keep;
// sf:PANE_GRID+
    let slope = tilt + pillow + vec2<f32>(0.0, wave);
    return slope * (keep * GLASS_MAX_SLOPE / max(GLASS_MAX_SLOPE, length(slope)));
// sf:PANE_GRID-
    return (tilt + pillow + vec2<f32>(0.0, wave)) * keep;
// sf:end
}
