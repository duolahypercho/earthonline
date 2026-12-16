// (`--bounce-color`, far_shadow.rs) The city's objects into ring 1 of the far
// sun map with its albedo layer: a reflective shadow map (Dachsbacher and
// Stamminger, "Reflective Shadow Maps", I3D 2005) keeps, beside each texel's
// depth, the flux its surface sends on; the key light is one colour over the
// map, so the layer keeps the surface's diffuse albedo and the sun bounce's
// gather (surfaces_ao_sun.wgsl) multiplies it by the key, in place of the
// walls' one constant (eo-look `sun_bounce::WALL_ALBEDO`).
//
// Appended to look_shadow_draw.wgsl (its Object, ShadowView, `sv`, `objects`)
// with the constants far_shadow.rs writes (FA_PANE_ALBEDO). The position is
// shadow_vs's. The albedo is the one the city shader (draw.wgsl) starts a
// surface from, per vertex (a vertex colour is one colour per face, or a
// building's foot-to-head gradient):
//
//  * a vertex-coloured material: the colour, decoded as draw.wgsl's vs does
//    (sRGB bytes; the street and landmark kinds exactly, the rest as 2.2);
//  * a far box's facade (kind 0, alpha byte 128 + class, far_box.rs): its
//    paint over the opaque share and the pane over the glazed share, the
//    window's width over the bay times its height over the storey from the
//    object's facade word (eo-look `sun_bounce::facade_albedo`); a blind
//    wall or a shed's clerestory none;
//  * a structure's concrete (kind 12): the material's tint (its colour bytes
//    are formwork coordinates);
//  * an untextured material: its base colour;
//  * a textured material, a hand-built model's UV0 maps, or the house
//    builder's transfer bytes: unknown here, alpha 0 (the gather keeps the
//    constant).

struct FaMaterial {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

@group(0) @binding(2) var<storage, read> fa_materials: array<FaMaterial>;

// authored.rs F_VERTEX_COLOUR, F_TEXTURED, F_UV0_MAPS.
const FA_F_VERTEX_COLOUR: u32 = 1u;
const FA_F_TEXTURED: u32 = 2u;
const FA_F_UV0_MAPS: u32 = 524288u;
// far_box.rs ALPHA_BASE and its classes (far_box.wgsl FB_SHED, FB_BLIND).
const FA_FACADE_ALPHA: f32 = 128.0;
const FA_SHED: u32 = 6u;
const FA_BLIND: u32 = 7u;

struct FaOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) albedo: vec4<f32>,
};

fn fa_srgb_decode(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// The caster's diffuse albedo (linear) and 1, or 0 where it is not known here.
fn fa_albedo(o: Object, normal: vec4<f32>, color: vec4<f32>) -> vec4<f32> {
    let kind = o.kind & 255u;
    var mi = o.material;
    if (kind == 5u) {
        mi = o.material + u32(round(color.a * 255.0)); // a kit vertex's palette entry (draw.wgsl vs)
    }
    let m = fa_materials[mi];
    if (kind == 12u) {
        return vec4<f32>(m.base.rgb, 1.0);
    }
    if ((m.flags & FA_F_UV0_MAPS) != 0u || (kind == 4u && normal.w > 0.49)) {
        return vec4<f32>(0.0);
    }
    if ((m.flags & FA_F_VERTEX_COLOUR) == 0u) {
        return select(vec4<f32>(m.base.rgb, 1.0), vec4<f32>(0.0), (m.flags & FA_F_TEXTURED) != 0u);
    }
    var rho = pow(color.rgb, vec3<f32>(2.2));
    if (kind == 6u || kind == 7u || kind == 9u || kind == 10u || kind == 11u) {
        rho = fa_srgb_decode(color.rgb);
    }
    let a = round(color.a * 255.0);
    if (kind == 0u && a > FA_FACADE_ALPHA - 0.5 && a < FA_FACADE_ALPHA + 7.5) {
        let cls = u32(a - FA_FACADE_ALPHA);
        let w1 = o.far_index_count;
        let ww = (f32((w1 >> 14u) & 15u) + 0.5) / 16.0;
        let wh = (f32((w1 >> 18u) & 15u) + 0.5) / 16.0;
        let glazed = select(ww * wh, 0.0, cls == FA_SHED || cls == FA_BLIND);
        rho = mix(rho, FA_PANE_ALBEDO, glazed);
    }
    return vec4<f32>(rho, 1.0);
}

@vertex
fn shadow_albedo_vs(@location(0) pos: vec3<f32>, @location(1) normal: vec4<f32>, @location(2) color: vec4<f32>, @builtin(instance_index) inst: u32) -> FaOut {
    let o = objects[inst];
    let k = o.copy;
    let p = pos + vec3<f32>(f32(k % 4u), 0.0, f32(k / 4u)) * sv.copy_step.x;
    var out: FaOut;
    out.clip = sv.view_proj * vec4<f32>(p, 1.0);
    out.albedo = fa_albedo(o, normal, color);
    return out;
}

@fragment
fn shadow_albedo_fs(in: FaOut) -> @location(0) vec4<f32> {
    return in.albedo;
}
