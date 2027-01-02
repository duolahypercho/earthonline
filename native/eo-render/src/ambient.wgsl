// The ambient volume (`LightingOptions::ambient_volume`; ambient.rs,
// ambient_bake.rs): large-scale sky visibility, read by `look_light` while
// LX_BIT_AMBIENT_VOLUME is set and the plane is resident (`look.lx[11].z`,
// its cell; 0 until it has landed). A visibility is `(a0, ax, ay, az)`: the
// visible sky's share of a whole hemisphere's irradiance on a surface with
// normal n is a0 + dot((ax, ay, az), n); AMB_OPEN is the open upper
// hemisphere, with which the shading is the frame without the volume. Only
// the sky terms take it (the hemisphere's sky part, the environment's
// diffuse, the specular environment); the ground lobe, the ambient term,
// the screen-space occlusion and its bounce stay as they are.
//
// Bindings (look_ext.wgsl): 13 the volume, AMB_VOLUME_TEXELS a side, a ring
// of 128 m tiles per level read with the repeat sampler (sky_rep) straight
// from world x and z. Each slab holds its sky, optional ground and shared
// directional links. Binding 14 is the citywide plane, AMB_PLANE_TEXELS a side, (a0, ay, ground,
// reach) at street level, read with the clamping sampler (lk_ao_samp).
// Rows: look.lx[10] the far and near levels' resident rectangles (two tile
// indices packed in each float), look.lx[11] the plane's corner (xy), its
// cell (z, 0: inert) and 1 / the volume's depth in layers (w).
//
// Both sizes are constants, and some pipelines read fewer levels, or none
// (AMB_SHADER_LEVELS, AMB_SHADER_ON; ambient.rs `ShaderLevels`): on Apple's
// GPU compiler some fragment shaders that discard (props' cut-outs, the far
// cells) stand at the edge of what compiles, and a texture size query, a
// mapping from sizes in the uniform or one level of the volume more made
// their pipelines fail with XPC_ERROR_CONNECTION_INTERRUPTED (measured,
// stage B3).

const AMB_OPEN: vec4<f32> = vec4<f32>(0.5, 0.0, 0.5, 0.0);

fn amb_on() -> bool {
    return AMB_SHADER_ON && lk_lx_on(LX_BIT_AMBIENT_VOLUME) && look.lx[11].z > 0.0;
}

// A level's resident rectangle (min x, min z, max x, max z, metres) from its
// two packed tile indices ((x + 512) * 1024 + z + 512, exact in a float;
// none: both 0).
fn amb_rect(a: f32, b: f32) -> vec4<f32> {
    let p = floor(vec2<f32>(a, b) + 0.5);
    let x = floor(p / 1024.0);
    let z = p - x * 1024.0;
    return (vec4<f32>(x.x, z.x, x.y, z.y) - 512.0) * AMB_TILE_M;
}

// 1 inside a rectangle, easing to 0 over AMB_EDGE_FADE_M to its edge (0 outside it, and with none).
fn amb_edge(r: vec4<f32>, p: vec2<f32>) -> f32 {
    let d = min(min(p.x - r.x, r.z - p.x), min(p.y - r.y, r.w - p.y));
    return lk_smooth(0.0, AMB_EDGE_FADE_M, d);
}

// The continuous layer coordinate (0 .. AMB_LAYERS - 1) of a height over the
// ground: AMB_FINE_LAYERS layers of AMB_FINE_M, then layers of AMB_COARSE_M
// (ambient_bake.rs `layer_centre`), linear between the layers' centres.
fn amb_layer(h: f32) -> f32 {
    let c_fine = (f32(AMB_FINE_LAYERS) - 0.5) * AMB_FINE_M;
    let c_coarse = f32(AMB_FINE_LAYERS) * AMB_FINE_M + 0.5 * AMB_COARSE_M;
    if (h <= c_fine) {
        return max((h - 0.5 * AMB_FINE_M) / AMB_FINE_M, 0.0);
    }
    if (h <= c_coarse) {
        return f32(AMB_FINE_LAYERS - 1u) + (h - c_fine) / (c_coarse - c_fine);
    }
    return min(f32(AMB_FINE_LAYERS) + (h - c_coarse) / AMB_COARSE_M, f32(AMB_LAYERS - 1u));
}

// The plane at a point: (a0, ay, ground, reach); off the plane, the open sky over its edge's ground.
fn amb_plane(xz: vec2<f32>) -> vec4<f32> {
    let n = f32(AMB_PLANE_TEXELS);
    let t = (xz - look.lx[11].xy) / AMB_PLANE_CELL_M;
    let uv = clamp(t, vec2<f32>(0.5), vec2<f32>(n - 0.5)) / n;
    let p = textureSampleLevel(lx_ambient_plane, lk_ao_samp, uv, 0.0);
    if (any(t < vec2<f32>(0.0)) || any(t > vec2<f32>(n))) {
        return vec4<f32>(0.5, 0.5, p.z, 1.0);
    }
    return p;
}

// Three layers per texel, with the top bit of each mask in alpha.
// Only integer loads are valid here. See ambient_bake.rs volume_tile.
fn amb_link_mask(codes: vec4u, layer: u32) -> u32 {
    let lane = layer % 3u;
    return codes[lane] | (((codes.w >> lane) & 1u) << 7u);
}

// Bilinear footprint about the nearest probe. Use only neighbours the
// bake could reach from it on this layer, including diagonals. The centre
// always contributes at least one quarter, so the result stays normalized.
fn amb_link_plane(anchor: vec2i, offset: vec2f, z: u32, blocked: u32) -> vec4f {
    let dir = select(vec2i(-1), vec2i(1), offset >= vec2f(0.0));
    let a = abs(offset);
    let n = vec2i(i32(AMB_VOLUME_TEXELS));
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let step_xy = vec2u(i & 1u, i >> 1u) != vec2u(0u);
        let delta = select(vec2i(0), dir, step_xy);
        let index = u32((delta.y + 1) * 3 + delta.x + 1);
        let bit = index - select(0u, 1u, index > 4u);
        if (i != 0u && (blocked & (1u << bit)) != 0u) { continue; }
        let q = select(vec2f(1.0) - a, a, step_xy);
        let weight = q.x * q.y;
        // textureLoad has no repeat sampler. Wrap both axes of the ring.
        let at = (anchor + delta + n) % n;
        sum += textureLoad(lx_ambient_volume, vec3i(at, i32(z)), 0) * weight;
        total += weight;
    }
    return sum / total;
}

fn amb_linked_sample(uv: vec2f, layer: f32, slab: u32, ground: bool) -> vec4f {
    let inv = look.lx[11].w;
    let depth = u32(round(1.0 / max(inv, 0.000001)));
    let masks = (AMB_LAYERS + 2u) / 3u;
    let sky = AMB_LAYERS + masks;
    let both = sky + AMB_LAYERS;
    let has_ground = depth == both || depth == 2u * both;
    if (!has_ground && depth != sky && depth != 2u * sky) {
        // Legacy coefficient-only volumes keep all levels of each lobe together.
        let w = (f32(slab * AMB_LAYERS) + layer + 0.5) * inv + select(0.0, 0.5, ground);
        return textureSampleLevel(lx_ambient_volume, sky_rep, vec3f(uv, w), 0.0);
    }
    if (ground && !has_ground) { return vec4f(0.0); }
    let stride = select(sky, both, has_ground);
    let z = slab * stride + select(0u, AMB_LAYERS, ground);
    let links = (slab + 1u) * stride - masks;
    let p = uv * f32(AMB_VOLUME_TEXELS);
    let anchor = vec2i(floor(p)) % vec2i(i32(AMB_VOLUME_TEXELS));
    let lo = u32(layer);
    let hi = u32(ceil(layer));
    let codes = vec4u(round(textureLoad(lx_ambient_volume, vec3i(anchor, i32(links + lo / 3u)), 0) * 127.0));
    var next_codes = codes;
    if (hi / 3u != lo / 3u) {
        next_codes = vec4u(round(textureLoad(lx_ambient_volume, vec3i(anchor, i32(links + hi / 3u)), 0) * 127.0));
    }
    let low = amb_link_mask(codes, lo);
    let high = amb_link_mask(next_codes, hi);
    if ((low | high) == 0u) {
        let w = (f32(z) + layer + 0.5) * inv;
        return textureSampleLevel(lx_ambient_volume, sky_rep, vec3f(uv, w), 0.0);
    }
    let offset = fract(p) - vec2f(0.5);
    let a = amb_link_plane(anchor, offset, z + lo, low);
    if (lo == hi) { return a; }
    return mix(a, amb_link_plane(anchor, offset, z + hi, high), fract(layer));
}

// One level's visibility h metres over the ground (over the top layer, the
// top layer eased to the open sky by the plane's reach).
fn amb_level(xz: vec2<f32>, h: f32, slab: u32, cell: f32, reach: f32) -> vec4<f32> {
    let uv = fract(xz / (cell * f32(AMB_VOLUME_TEXELS)));
    let s = amb_linked_sample(uv, amb_layer(h), slab, false);
    return mix(s, AMB_OPEN, lk_smooth(AMB_TOP_C, max(reach, AMB_TOP_C + AMB_OPEN_RISE_M), h));
}

// Sample one height `h` from the plane and active volume slabs, skipping the plane
// and far slab whenever the near slab has full weight (`wn >= 1.0`).
fn amb_sample_at(xz: vec2<f32>, h: f32, pl: vec4<f32>, wf: f32, wn: f32) -> vec4<f32> {
    let reach = max(pl.w, 1.0);
    var v = AMB_OPEN;
    if (!(AMB_SHADER_LEVELS > 1u && wn >= 1.0)) {
        v = mix(vec4<f32>(pl.x, 0.0, pl.y, 0.0), AMB_OPEN, lk_smooth(0.0, reach, h));
        if (AMB_SHADER_LEVELS > 0u && wf > 0.0) {
            v = mix(v, amb_level(xz, h, 0u, AMB_FAR_CELL_M, reach), wf);
        }
    }
    if (AMB_SHADER_LEVELS > 1u && wn > 0.0) {
        v = mix(v, amb_level(xz, h, 1u, AMB_NEAR_CELL_M, reach), wn);
    }
    return v;
}

// The visibility at a shaded point (geometric normal ng, read AMB_NORMAL_OFFSET_M
// along it): the plane's street level eased to the open sky by its reach,
// then the far level and the near level inside their rectangles.
fn amb_sample(world: vec3<f32>, ng: vec3<f32>) -> vec4<f32> {
// sf:LIGHT_BALANCE+
    amb_lb_up = ng.y;
// sf:end
    let p = world + ng * AMB_NORMAL_OFFSET_M;
    let pl = amb_plane(p.xz);
    let h = p.y - pl.z;
    var wn = 0.0;
    if (AMB_SHADER_LEVELS > 1u) {
        wn = amb_edge(amb_rect(look.lx[10].z, look.lx[10].w), p.xz);
    }
    var wf = 0.0;
    if (AMB_SHADER_LEVELS > 0u && wn < 1.0) {
        wf = amb_edge(amb_rect(look.lx[10].x, look.lx[10].y), p.xz);
    }
    let v = amb_sample_at(p.xz, h, pl, wf, wn);
    // (`--occluder-light`) where the street's own sky (`amb_vg`) is not read
    // apart (AMB_OL_STREET off: the agents' module), the volume at the point
    // itself facing up: a car or a walker stands within a few metres of the
    // street. No read more.
    if (amb_ol_on()) {
        amb_vg = clamp(v.x + v.z, 0.0, 1.0);
    }
    return v;
}

// The visible share of the sky around a normal or direction d (0..1).
fn amb_vis(c: vec4<f32>, d: vec3<f32>) -> f32 {
    return clamp(c.x + dot(c.yzw, d), 0.0, 1.0);
}

// The ground bounce (`LightingOptions::ground_bounce`, Full shaders only:
// AMB_SHADER_LEVELS > 0). Each level then holds, after the sky layers,
// the open ground's share of the lower hemisphere (g0, gx, gy,
// gz) in the same form (ambient_bake.rs `Spec::ground`): the ground with
// nothing over it, sunlit while the sun is up. look.lx[0].yzw is the sunlit
// ground's exitance from the sun (eo-look `bounce::sun_exitance`; zero while
// the bounce is off or the sun is down).
const AMB_OPEN_GROUND: vec4<f32> = vec4<f32>(0.5, 0.0, -0.5, 0.0);

// One level's open ground h metres over the ground (over the top layer, eased
// to open ground as the sky eases to the open sky).
fn amb_ground_level(xz: vec2<f32>, h: f32, slab: u32, cell: f32, reach: f32) -> vec4<f32> {
    let uv = fract(xz / (cell * f32(AMB_VOLUME_TEXELS)));
    let s = amb_linked_sample(uv, amb_layer(h), slab, true);
    return mix(s, AMB_OPEN_GROUND, lk_smooth(AMB_TOP_C, max(reach, AMB_TOP_C + AMB_OPEN_RISE_M), h));
}

// The open ground at a shaded point (read as `amb_sample` reads the sky):
// none past the levels (the plane holds no ground), the far and the near
// level inside their rectangles, eased in over their edges. `w` is how much
// of the point the levels cover (0 past them, 1 inside both edge fades); `g`
// is already scaled by it.
struct AmbGround {
    g: vec4<f32>,
    w: f32,
};

fn amb_ground(world: vec3<f32>, ng: vec3<f32>) -> AmbGround {
    var o = AmbGround(vec4<f32>(0.0), 0.0);
    if (AMB_SHADER_LEVELS > 0u) {
        let p = world + ng * AMB_NORMAL_OFFSET_M;
        let cached = amb_cached_valid;
        amb_cached_valid = false;
        var pl = amb_cached_pl;
        var q = p.xz;
        var wn = amb_cached_wn;
        var wf = amb_cached_wf;
        if (!cached || ng.y < 0.0) {
            let r_far = amb_rect(look.lx[10].x, look.lx[10].y);
            let r_near = amb_rect(look.lx[10].z, look.lx[10].w);
            // Fast rectangle reject before sampling `lx_ambient_plane`: for upward-facing
            // surfaces (`ng.y >= 0`) `q == p.xz`; for undersides `q` shifts by at most
            // `AMB_SUN_SHIFT_MAX_M`. Skips the plane texture fetch on out-of-volume fragments.
            let pad = select(AMB_SUN_SHIFT_MAX_M, 0.0, ng.y >= 0.0);
            let in_far = p.x >= r_far.x - pad && p.x <= r_far.z + pad && p.z >= r_far.y - pad && p.z <= r_far.w + pad;
            let in_near = AMB_SHADER_LEVELS > 1u && p.x >= r_near.x - pad && p.x <= r_near.z + pad && p.z >= r_near.y - pad && p.z <= r_near.w + pad;
            if (!in_far && !in_near) {
                return o;
            }
            if (!cached) {
                pl = amb_plane(p.xz);
            }
            // an underside's own deck shades the ground under it, its shadow
            // shifted away from the sun by the deck's height x cot(the sun's
            // altitude): the sunlit ground it sees is the open ground seen from
            // that far toward the sun (exact for a lone flat deck over flat
            // ground). Undersides only (by -ng.y); walls read where they stand.
            if (ng.y < 0.0) {
                let k = look.key_dir.xyz;
                let kh = length(k.xz);
                let shift = min(max(world.y - pl.z, 0.0) * min(kh / max(k.y, 1e-3), AMB_SUN_SHIFT_COT_MAX), AMB_SUN_SHIFT_MAX_M) * (-ng.y);
                q = p.xz + k.xz * (shift / max(kh, 1e-4));
            }
            wn = 0.0;
            if (AMB_SHADER_LEVELS > 1u) {
                wn = amb_edge(r_near, q);
            }
            wf = 0.0;
            if (wn < 1.0) {
                wf = amb_edge(r_far, q);
            }
            // The shadow shift follows the deck clearance at p. The height
            // layers and their fade, however, follow the terrain at q.
            if ((wf > 0.0 || wn > 0.0) && any(q != p.xz)) {
                pl = amb_plane(q);
            }
        }
        let h = p.y - pl.z;
        let reach = max(pl.w, 1.0);
        if (wn < 1.0 && wf > 0.0) {
            o.g = mix(o.g, amb_ground_level(q, h, 0u, AMB_FAR_CELL_M, reach), wf);
            o.w = wf;
        }
        if (AMB_SHADER_LEVELS > 1u && wn > 0.0) {
            o.g = mix(o.g, amb_ground_level(q, h, 1u, AMB_NEAR_CELL_M, reach), wn);
            o.w = mix(o.w, 1.0, wn);
        }
    }
    return o;
}

// The irradiance the sunlit ground changes round the normal n (`cloud`: the
// cloud transmittance). The rig's ground lobe stands for the street's bounce
// of sun and sky together, as if the whole lower hemisphere were sunlit
// street; where the levels know the ground, the lobe's sun part (the lobe
// less AMB_LOBE_SKY_ALBEDO x the fill on the ground, never more than the
// sunlit ground's own exitance) leaves the whole lower hemisphere (1 - t) and
// the sunlit ground's exitance from the sun comes back over the open
// ground's share. Nothing is counted twice: over open ground a surface takes
// the sunlit street's light, over covered ground (under a deck, a closed
// yard) it keeps only the lobe's sky part. Zero facing up, at night and in a
// cloud's shadow (eo-look bounce.rs `added_irradiance`).
// (`--occluder-light`, eo-look `bounce::added_irradiance_whole`) the lobe's sun
// part leaves whole: the cap a channel left the neutral lobe's green and blue
// over the orange sunlit ground at a low sun, a navy fill on every underside.
// And the open ground's share reflects the whole sky (it has nothing over it),
// where the lobe kept it at the street's own sky under the point (`amb_vg`).
fn amb_bounce(a: AmbGround, n: vec3<f32>, cloud: f32) -> vec3<f32> {
    let lower = 0.5 - 0.5 * n.y;
    let share = min(amb_vis(a.g, n), a.w * lower);
    let sun = look.lx[0].yzw * cloud;
    let lobe_sun = max(look.hemi_ground.xyz - AMB_LOBE_SKY_ALBEDO * (look.hemi_sky.xyz + look.ambient.xyz), vec3<f32>(0.0));
// sf:LIGHT_BALANCE&!SKY_TRANSPORT+
    // (`--sky-transport` takes the SH's sun part out itself, in `amb_day_return`: both would take it twice.)
    // (`--light-balance`, light_balance.rs; eo-look `bounce::added_irradiance_balanced`) under the
    // physical daylight (weight lx[19].w) the environment SH holds the sunlit ground: its lobe's
    // sun part (lx[16,22,18].w) leaves the known lower hemisphere as far as `amb_irradiance` kept
    // the SH there (`amb_lb_keep`) and comes back over the open share; the rig's lobe (1 - w)
    // as before with its own exitance at its share. Counted once, at the SH's own albedo.
    // Only as far as the geometry itself faces the lower hemisphere (`lb_t`): on up-facing
    // ground a shading normal's tilt (asphalt's relief) keeps today's light (building shade
    // on the road is another change's).
    let lb_w = look.lx[19].w;
    if ((LB_PARTS & LB_PART_GROUND) != 0u && lb_w > 0.0) {
        let lb_sh = vec3<f32>(look.lx[16].w, look.lx[22].w, look.lx[18].w) * cloud;
        let lb_back = (1.0 - lb_w) * sun + lb_sh;
        let lb_out = (a.w * lower) * amb_lb_keep * lb_sh;
        let lb_t = clamp((0.5 - 0.5 * amb_lb_up) / max(lower, 1e-4), 0.0, 1.0);
        if (amb_ol_on()) {
            let lb_today = share * (sun + amb_lobe_sky() * (1.0 - amb_vg)) - (a.w * lower) * lobe_sun;
            return mix(lb_today, share * (lb_back + amb_lobe_sky() * (1.0 - amb_vg)) - (a.w * lower) * lobe_sun - lb_out, lb_t);
        }
        let lb_today = share * sun - (a.w * lower) * min(lobe_sun, sun);
        return mix(lb_today, share * lb_back - (a.w * lower) * min(lobe_sun, (1.0 - lb_w) * sun) - lb_out, lb_t);
    }
// sf:end
    if (amb_ol_on()) {
        return share * (sun + amb_lobe_sky() * (1.0 - amb_vg)) - (a.w * lower) * lobe_sun;
    }
    return share * sun - (a.w * lower) * min(lobe_sun, sun);
}

// (`--occluder-light`, SF_OCCLUDER_LIGHT; eo-look `occluder`, its CPU
// reference and the reasoning) the light of what hides the sky. look_light
// reads the volume with `amb_sample_ground`, which also sets `amb_vg` (the
// street's own sky under the point), before `amb_irradiance`, which then lights the blocked sky by the shaded
// walls' exitance (`amb_occluder_exitance`, kept in `amb_occ_m` for the
// specular environment's occluders) and the street's lobe and the ambient
// term's ground share by the street's sky. Run bit: look.ao_params.w bit 2.
var<private> amb_vg: f32 = 1.0;
var<private> amb_occ_m: vec3<f32> = vec3<f32>(0.0);
var<private> amb_cached_pl: vec4<f32> = vec4<f32>(0.5, 0.5, 0.0, 1.0);
var<private> amb_cached_wn: f32 = 0.0;
var<private> amb_cached_wf: f32 = 0.0;
var<private> amb_cached_valid: bool = false;
// sf:LIGHT_BALANCE+
// (`--light-balance`) the share of the environment SH `amb_irradiance` kept on the surface
// (1: whole, as without the volume), for `amb_bounce` to take the SH's ground out of; and
// the geometric normal's height (`amb_sample`, `amb_sample_ground`; 0, a wall, unread).
var<private> amb_lb_keep: f32 = 1.0;
var<private> amb_lb_up: f32 = 0.0;
// sf:end

// Every pipeline that reads the volume's levels (the city, the structures, the
// probe faces, and since r2i3 the agents: the cars under a deck kept the sunlit
// street's light while the deck's shade round them darkened). The city reads
// the street's own sky apart (AMB_OL_STREET, `amb_sample_ground`); the agents'
// module takes it from what `amb_sample` reads anyway (its opaque pipeline
// aborted Apple's compiler with the separate reads, r2i1-r2i2). The plane-only
// pipelines (the far layer, the props) have it compiled out and keep the
// stand-in (look.rs `city_shader_source_variant_probes`: neither builds on
// Apple's GPU with it in every feature set, r2i1, r2i3).
fn amb_ol_on() -> bool {
    return SF_OCCLUDER_LIGHT && AMB_SHADER_ON && (u32(look.ao_params.w + 0.5) & 4u) != 0u;
}

// `amb_sample` that also sets `amb_vg`, the street's own sky visibility
// facing up (0..1) under the shaded point: the plane and the levels
// OL_GROUND_SKY_H_M over the ground where the point reads (AMB_NORMAL_OFFSET_M
// along the geometric normal: the street at a wall's foot, the ground under a
// soffit), from the same plane texel and level rectangles. Only where it
// counts (shading normal `n`): with no lower hemisphere and no blocked sky
// past OL_SKIP_SHARE (an open roof or square seen from above) the street's
// sky is not read and counts as open.
// The non-query sky pass publishes an independent 64 m window of
// four receiver heights in mip one. Both the main camera and secondary
// views decode the same anchor. A retired feed immediately restores
// the ordinary plane flag, which never samples a previous frame.
fn amb_vehicle_share(world: vec3f, ground: f32) -> f32 {
    let tag = look.lx[11].z - (AMB_PLANE_CELL_M + 1.);
    let height = world.y - ground;
    if (!AMB_OL_STREET || AMB_SHADER_LEVELS == 0u || tag < 0. || height < 0. || height >= 4.) {
        return 1.;
    }
    let tile = vec2i(i32(tag) >> 10u, i32(tag) & 1023) - vec2i(512);
    let cell = world.xz - (vec2f(tile) * 32. - vec2f(16.));
    if (any(cell < vec2f(.5)) || any(cell > vec2f(63.5))) { return 1.; }
    let uvw = vec3f(cell * (2. / f32(AMB_VOLUME_TEXELS)),look.lx[11].w);
    let loss = textureSampleLevel(lx_ambient_volume,sky_rep,uvw,1.);
    let y = max(height-.5,0.);
    let i = u32(y);
    let blocked = mix(loss[i],loss[min(i+1u,3u)],fract(y));
    let edge = min(cell,vec2f(64.)-cell);
    return 1. - blocked * clamp(min(min(edge.x,edge.y)-.5,4.-height),0.,1.);
}

fn amb_sample_ground(world: vec3<f32>, ng: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
// sf:LIGHT_BALANCE+
    amb_lb_up = ng.y;
// sf:end
    let p = world + ng * AMB_NORMAL_OFFSET_M;
    let pl = amb_plane(p.xz);
    let h = p.y - pl.z;
    var wn = 0.0;
    if (AMB_SHADER_LEVELS > 1u) {
        wn = amb_edge(amb_rect(look.lx[10].z, look.lx[10].w), p.xz);
    }
    var wf = 0.0;
    if (AMB_SHADER_LEVELS > 0u && wn < 1.0) {
        wf = amb_edge(amb_rect(look.lx[10].x, look.lx[10].y), p.xz);
    }
    amb_cached_pl = pl;
    amb_cached_wn = wn;
    amb_cached_wf = wf;
    amb_cached_valid = true;
    // Single loop over height (pass 0: point height `h`; pass 1: street height `OL_GROUND_SKY_H_M`)
    // keeps only one inlined `amb_sample_at` body in the fragment shader (halving AGX VGPR pressure)
    // and skips pass 1 entirely on street/ground pixels whose height clamps to fine layer 0.
    var v = AMB_OPEN;
    var cur_h = h;
    for (var pass_i = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
        let s = amb_sample_at(p.xz, cur_h, pl, wf, wn);
        if (pass_i == 0u) {
            // Occlude only the available sky. Ground return, sun and
            // local lights keep their existing independent visibility.
            v = s * amb_vehicle_share(world,pl.z);
            if (!amb_ol_on()) {
                break;
            }
            if (!AMB_OL_STREET || ((h <= 0.5 * AMB_FINE_M || abs(h - OL_GROUND_SKY_H_M) <= 0.55) && OL_GROUND_SKY_H_M <= 0.5 * AMB_FINE_M && (wn >= 1.0 || wf >= 1.0))) {
                amb_vg = clamp(v.x + v.z, 0.0, 1.0);
                break;
            }
            let t = n.y * 0.5 + 0.5;
            if (1.0 - t <= OL_SKIP_SHARE && t - min(amb_vis(v, n), t) <= OL_SKIP_SHARE) {
                amb_vg = 1.0;
                break;
            }
            cur_h = OL_GROUND_SKY_H_M;
        } else {
            amb_vg = clamp(s.x + s.z, 0.0, 1.0);
        }
    }
    return v;
}

// Frame-constant ground lobe and sky-part terms precomputed once per frame on CPU
// in `look.rs::populate_occluder_lx` (`Look.lx[16..24]`).
fn amb_ground_lobe() -> vec3<f32> {
    return look.lx[22].xyz;
}

fn amb_lobe_sky() -> vec3<f32> {
    return look.lx[21].xyz;
}

// The sky a canyon's wall sees, from the sky its street sees (eo-look
// `occluder::wall_sky_view`): a street seeing `vg` of the sky lies between
// walls H/W = (1 - vg^2) / (2 vg) high for its width (vg = sqrt(1 + (H/W)^2)
// - H/W), and such a wall sees 1/2 (1 + W/H - sqrt(1 + (W/H)^2)) of it
// (the two-dimensional canyon's view factors), OL_SIDE_OPEN in the open.
fn amb_wall_sky(vg: f32) -> f32 {
// sf:ENCLOSED_LIGHT+
    // The minimum sky in the street model limits the inferred canyon
    // height. Below that range the volume can resolve an enclosure.
    // This form of W/H stays finite at zero sky.
    let s = clamp(vg, 0.0, OL_MAX_STREET_SKY);
// sf:ENCLOSED_LIGHT-
    let s = clamp(vg, OL_MIN_STREET_SKY, OL_MAX_STREET_SKY);
// sf:end
    let x = 2.0 * s / (1.0 - s * s); // W / H
    return OL_SIDE_OPEN * (1.0 + x - sqrt(1.0 + x * x));
}

// The exitance of the canyon walls that hide the sky (eo-look `occluder::shaded_exitance`),
// using the frame-constant coefficients precomputed in `look.lx[16..19]`.
fn amb_occluder_exitance(vg: f32) -> vec3<f32> {
    let vw = amb_wall_sky(vg);
// sf:ENCLOSED_LIGHT+
    // lx[16] assumes sunlit street below the wall. Fade just that
    // estimate below the canyon model's range. Keep the measured open
    // ground and its matching subtraction together in amb_bounce.
    let street = clamp(vg / OL_MIN_STREET_SKY, 0.0, 1.0);
    let e = look.lx[16].xyz * street + look.lx[17].xyz * vw + look.lx[18].xyz * vg;
// sf:ENCLOSED_LIGHT-
    let e = look.lx[16].xyz + look.lx[17].xyz * vw + look.lx[18].xyz * vg;
// sf:end
    return OL_WALL_ALBEDO * e / (vec3<f32>(1.0) - OL_WALL_ALBEDO * (OL_SIDE_OPEN - vw));
}

// (`--occluder-light`, eo-look `occluder::lid_share`) the decks' undersides'
// share of what hides the sky over a point whose volume visibility is `c`,
// read from where the sky it still sees lies: r = a0 / (a0 + ay), the visible
// sky on a vertical surface over that facing up, is 1/2 under the open sky,
// lower between walls (the sky left overhead), higher under a lid (the sky
// left at the sides).
fn amb_lid_share(c: vec4<f32>) -> f32 {
    return lk_smooth(OL_LID_R0, OL_LID_R1, c.x / max(c.x + c.z, 1e-3));
}

// (`--occluder-light`, eo-look `occluder::soffit_exitance`) a deck's
// underside's exitance over a street that sees `vg` of the sky, using the
// frame-constant coefficients precomputed in `look.lx[19..21]`.
fn amb_soffit_exitance(vg: f32) -> vec3<f32> {
    return vg * (look.lx[19].xyz + (1.0 - vg) * look.lx[20].xyz);
}

// (`--occluder-light`) what hides the sky's exitance over a point whose volume
// visibility is `c`: the shaded walls', or under a lid the deck's underside (by
// the lid's share), at the street's own sky `amb_vg`.
fn amb_occluder_mix(c: vec4<f32>) -> vec3<f32> {
    let wall = amb_occluder_exitance(amb_vg);
    let lid = amb_lid_share(c);
    if (lid <= 0.0) {
        return wall;
    }
    return mix(wall, amb_soffit_exitance(amb_vg), lid);
}

// (`--occluder-light`, AMB_OL_PRE: the agents' module) what hides the sky is
// lit by a stand-in set first thing in the fragment (agents_draw.wgsl
// `ag_shade`): the ground lobe x OL_AGENTS_OCCLUDER (eo-look
// `occluder::AGENTS_OCCLUDER`, the shaded walls' exitance over the lobe for a
// street seeing a quarter to two fifths of the sky); the rest of the model
// (the street's own sky from the agent's own sample, the lobe's sky part at
// it, the ground's sun part whole, the rim hidden) as everywhere else. The
// walls' or a deck's exitance worked out per pixel aborted Apple's compiler on
// the agents' opaque pipeline with the cars' materials (r2i3, bisected with
// the module built alone: in `amb_irradiance`, even as a constant; first thing
// in the fragment, even the walls' formula at a fixed street sky or the
// volume read again; only a constant set first builds).
fn amb_ol_pre() {
    if (amb_on() && amb_ol_on()) {
        amb_occ_m = amb_ground_lobe() * OL_AGENTS_OCCLUDER;
    }
}

// (`--occluder-light`) the share of the rig's rim light (a directional stand-in
// for the sky opposite the sun, never shadowed) that what hides the sky
// hides: 1 - the visible share along its direction over the open sky's.
fn amb_rim_hidden(c: vec4<f32>, d: vec3<f32>) -> f32 {
    return 1.0 - min(amb_vis(c, d) / max(0.5 + 0.5 * d.y, 1e-3), 1.0);
}

// (`--occluder-light`) the blocked sky's radiance x pi for the specular
// environment's occluders: the shaded walls' exitance while it runs, else the
// ground lobe (AMB_OCCLUDER's stand-in) as before.
fn amb_occluder_light() -> vec3<f32> {
    if (amb_ol_on()) {
// sf:ENCLOSED_LIGHT+
        // The agent stand-in is set before sampling visibility. Apply
        // the same support to diffuse and specular without mutating it.
        if (AMB_OL_PRE) {
            return amb_occ_m * clamp(amb_vg / OL_MIN_STREET_SKY, 0.0, 1.0);
        }
// sf:end
        return amb_occ_m;
    }
    return look.lx[23].xyz;
}

// sf:SKY_TRANSPORT+
// The daylight SH includes sky above and reflected sunlight below the
// horizon. A wall may see a bright street under a dark overhang, or a
// bright sky above a shaded road. Only visibility within each hemisphere
// belongs on that hemisphere's integral. Local captured probes already
// describe the scene and must bypass this open-environment approximation.
var<private> amb_day_mask: f32 = 1.;
var<private> amb_day_open: vec3f;
var<private> amb_day_kept: vec3f;
var<private> amb_sun_kept: vec3f;
var<private> amb_ground_keep: f32;

fn amb_day_weight() -> f32 {
    return clamp(look.hemi_sky.w, 0., 1.) * amb_day_mask;
}

fn amb_day_ground() -> vec3f {
    return vec3f(look.sh[4].w, look.sh[5].w, look.sh[6].w);
}

fn amb_day_solar() -> vec3f {
    return vec3f(look.sh[7].w, look.sh[8].w, look.lx[23].w);
}

// `rig` is the share of `env` that the legacy rig keeps on this surface.
fn amb_day_environment(env: vec3f, t: f32, vs: f32, vg: f32, rig: f32) -> vec3f {
    // Apply the correction to the open SH before interpolation. A partially
    // covered wall must blend the fully covered and uncovered endpoints.
    let open = select(env, amb_day_open, amb_day_mask < 1.);
    let ground = amb_day_ground();
    // Bound the lower part by the integral actually present after SH
    // reconstruction. This also bounds the later subtraction under shade.
    let below = min(open, ground * (1. - t));
    amb_ground_keep = vg;
    amb_day_kept = below * vg;
    amb_sun_kept = amb_day_kept * (amb_day_solar() / max(ground, vec3f(1e-8)));
    let upper = (open - below) * (vs / max(t, 1e-6));
    return env * rig + (upper + amb_day_kept - open * rig) * amb_day_weight();
}

// The open share can receive the full sky. Its sun follows the cloud. The
// sun kept with the lower lobe leaves over the `known` share of the ground.
// The open ground the levels measure lies within their reach: the street,
// whose sunlit exitance is the ground bounce's (look.lx[0].yzw, eo-look
// `bounce::sun_exitance`: the street's GROUND_ALBEDO 0.20, LBNL and US EPA
// 2012). The SH's ground holds the daylight's albedo averaged over 2 km
// (eo-look phys.rs GROUND_ALBEDO_RADIUS_M, trees and sea in it), which is
// what leaves. Its sky-lit part stays the SH's.
fn amb_day_measured(share: f32, known: f32, cloud: f32) -> vec3f {
    let sky = max(amb_day_ground() - amb_day_solar(), vec3f(0.));
    return share * (look.lx[0].yzw * cloud + sky * (1. - amb_ground_keep)) - known * amb_sun_kept;
}

fn amb_day_return(a: AmbGround, n: vec3f, cloud: f32, legacy: vec3f) -> vec3f {
    // a.g is already multiplied by coverage. Subtract only the part of the
    // sunlit lower lobe that was kept under this receiver, over known ground.
    let measured = min(amb_vis(a.g, n), a.w * (0.5 - 0.5 * n.y));
    // An underside sees as much open ground as the street under it sees of
    // the sky: the same edges from the other side (eo-look
    // `occluder::soffit_exitance`). The levels' share also holds the bake's
    // sun likelihood, which is no one hour's, and reads less beside a wall.
    // The sun then returns over the street's sky, so an underside keeps at
    // least the lobe kept under it, once. By -n.y: a wall has no such relation.
    // Only where the street's sky was read (`--occluder-light`): without it
    // `amb_ground_keep` is 1, the ground counted whole, which says nothing of
    // what covers it, and the levels' share stands alone.
    let facing = select(0., a.w * max(-n.y, 0.) * amb_ground_keep, amb_ol_on());
    return mix(legacy, amb_day_measured(max(measured, facing), a.w, cloud), amb_day_weight());
}

// Plane shaders read neither the street's sky, the ground levels nor the
// occluder model, and the plane holds no measure of the ground. Outside a
// lid they keep the default: trees and their leaves stand there, and no
// measure says their ground is darker. Under a lid the deck's underside
// lights the blocked sky in place of the stand-in `occluder` and the
// plane's own sky facing up stands for the street's sky, both by the lid's
// share: the Full path's terms on the plane's visibility. Rig terms are
// unchanged.
fn amb_day_plane(c: vec4f, env: vec3f, t: f32, vs: f32, occluder: f32) -> vec3f {
    let rig = 1. - t + vs;
    if (AMB_SHADER_LEVELS > 0u) {
        return amb_day_environment(env, t, vs, 1., rig);
    }
    let vg = clamp(c.x + c.z, 0., 1.);
    let lid = amb_lid_share(c);
    let deck = amb_soffit_exitance(vg) - look.lx[23].xyz * occluder;
    let under = deck * (amb_day_weight() * (t - vs)) + amb_day_environment(env, t, vs, vg, rig);
    // The ground the default counts, for the foot sample that replaces it.
    let below = min(select(env, amb_day_open, amb_day_mask < 1.), amb_day_ground() * (1. - t));
    amb_day_kept = mix(below * rig, amb_day_kept, lid);
    return mix(env * rig, under, lid);
}

// The plane holds no ground share. Under a lid the street's sky stands for
// the open share, with no measure of a receiver's height there, by the
// lid's share as `amb_day_plane` (`c` the same sample). `amb_day_kept` then
// holds all the ground light counted.
fn amb_day_plane_return(c: vec4f, n: vec3f, cloud: f32) -> vec3f {
    let back = amb_day_measured((0.5 - 0.5 * n.y) * amb_ground_keep, 1., cloud) * amb_lid_share(c);
    amb_day_kept += back;
    return back * amb_day_weight();
}
// sf:end

// look_light's indirect diffuse irradiance with the volume. The hemisphere's
// sky part and the environment's diffuse take the visible sky (never more
// than the open sky's share t); the sky the volume blocks is lit by what
// blocks it (the ground lobe x AMB_OCCLUDER: facades and soffits stand in
// the street's light), so nothing goes black. The ground part and the
// ambient term as they were. With AMB_OPEN this is `hemi + ambient + env`.
// (`--occluder-light`) the blocked sky at the shaded walls' exitance, the
// street's lobe's sky part, the ambient term's and the environment's ground
// share at the street's own sky (`amb_vg`): with the open sky and open
// ground the same sum.
fn amb_irradiance(c: vec4<f32>, n: vec3<f32>, env: vec3<f32>) -> vec3<f32> {
    let t = n.y * 0.5 + 0.5;
    let vs = min(amb_vis(c, n), t);
    if (amb_ol_on()) {
        let lower = 1.0 - t;
        // what hides the sky: the shaded walls, or under a lid the deck's underside (by the lid's
        // share); in the agents' module the stand-in set first (`amb_ol_pre`).
        if (!AMB_OL_PRE) {
            amb_occ_m = amb_occluder_mix(c);
        }
// sf:ENCLOSED_LIGHT+
        let lit = look.hemi_sky.xyz * vs + (look.hemi_ground.xyz - amb_lobe_sky() * (1.0 - amb_vg)) * lower + amb_occluder_light() * (t - vs);
// sf:ENCLOSED_LIGHT-
        let lit = look.hemi_sky.xyz * vs + (look.hemi_ground.xyz - amb_lobe_sky() * (1.0 - amb_vg)) * lower + amb_occ_m * (t - vs);
// sf:end
        // the rig's rim (a directional stand-in for the sky opposite the sun, never
        // shadowed) hidden as the sky along it is, taken from the fill it stands for
        // (so the screen-space occlusion takes its share of it too; look_light's
        // direct sum stays as it was, which keeps the compiled-out frame bit for bit).
// sf:PHOTOREAL-
        let rim = look.rim.xyz * (max(dot(n, look.rim_dir.xyz), 0.0) * amb_rim_hidden(c, look.rim_dir.xyz));
// sf:PHOTOREAL+
        // (`--photoreal`) World rim is zeroed in look_light.wgsl, so drop its compensating subtraction.
        let rim = vec3<f32>(0.0);
// sf:end
// sf:LIGHT_BALANCE+
        amb_lb_keep = vs + lower * amb_vg;
// sf:end
// sf:SKY_TRANSPORT+
        return lit + look.ambient.xyz * (vs + lower * amb_vg) + amb_day_environment(env, t, vs, amb_vg, vs + lower * amb_vg) - rim;
// sf:SKY_TRANSPORT-
        return lit + (look.ambient.xyz + env) * (vs + lower * amb_vg) - rim;
// sf:end
    }
// sf:ENCLOSED_LIGHT+
    // Plane shaders skip the street read. Bound only their surrogate
    // occluder by the local upward visibility. amb_vg is unset here.
    let support = clamp((c.x + c.z) / OL_MIN_STREET_SKY, 0.0, 1.0);
    let fill = look.hemi_sky.xyz * vs + look.hemi_ground.xyz * (1.0 - t) + look.lx[23].xyz * (support * AMB_OCCLUDER * (t - vs));
// sf:ENCLOSED_LIGHT-
    let fill = look.hemi_sky.xyz * vs + look.hemi_ground.xyz * (1.0 - t) + look.lx[23].xyz * (AMB_OCCLUDER * (t - vs));
// sf:end
// sf:LIGHT_BALANCE+
    amb_lb_keep = 1.0 - t + vs;
// sf:end
// sf:ENCLOSED_LIGHT+
    // Ambient represents the same sky as the environment. Its upper
    // hemisphere must lose the same blocked share. Keep occluder bounce.
// sf:ENCLOSED_LIGHT&SKY_TRANSPORT+
    return fill + look.ambient.xyz * (1.0 - t + vs) + amb_day_plane(c, env, t, vs, support * AMB_OCCLUDER);
// sf:ENCLOSED_LIGHT&!SKY_TRANSPORT+
    return fill + (look.ambient.xyz + env) * (1.0 - t + vs);
// sf:!ENCLOSED_LIGHT&SKY_TRANSPORT+
    return fill + look.ambient.xyz + amb_day_plane(c, env, t, vs, AMB_OCCLUDER);
// sf:!ENCLOSED_LIGHT&!SKY_TRANSPORT+
    return fill + look.ambient.xyz + env * (1.0 - t + vs);
// sf:end
}

// sf:ENCLOSED_LIGHT+
// The analytic lower lobe presumes a lit street. Remove it only where
// the resident ground, the point and the street all lack an opening.
// The volume premultiplies g by coverage, so the unknown fraction stays
// unchanged at streaming edges. Keep captured geometry and room probes.
fn amb_closed_ground(c: vec4f, a: AmbGround, has_probe: bool) -> f32 {
    let sky = max(c.x + c.z, amb_vg);
    let support = max(sky * a.w, a.g.x - a.g.z);
    return select(clamp(a.w - support / OL_MIN_STREET_SKY, 0., a.w), 0., has_probe);
}
// sf:end

// Apply the correction only to the environment estimate. Visible upper
// sky, occluder exitance and subsequent traced hits keep their own energy.
fn amb_env_weight(x: f32, ry: f32, minimum: f32, closed: f32) -> f32 {
    let weight = mix(minimum, 1., x);
// sf:ENCLOSED_LIGHT+
    let assumed = mix(minimum, 1., 0.5 - 0.5 * ry);
    return max(0., weight - closed * assumed);
// sf:ENCLOSED_LIGHT-
    return weight;
// sf:end
}

// sf:ENCLOSED_LIGHT+
// The post-blend visibility also acts on a captured probe. Only the
// analytic input includes the assumed lower hemisphere, so change its
// relative gain before interpolation and leave the probe unmodified.
fn amb_before_probe(c: vec4f, r: vec3f, minimum: f32, closed: f32) -> f32 {
    if (closed == 0.) { return 1.; }
    let w = amb_reflection(c, r).x;
    return amb_env_weight(w, r.y, minimum, closed) / max(mix(minimum, 1., w), 1e-8);
}
// sf:end

// The specular environment's weights along the reflection r: its own share
// (the sky it sees, and all of what lies below the horizon) and the
// occluders' (their radiance is the ground lobe x AMB_OCCLUDER / pi).
fn amb_reflection(c: vec4<f32>, r: vec3<f32>) -> vec2<f32> {
    let t = r.y * 0.5 + 0.5;
    let vs = min(amb_vis(c, r), t);
// sf:ENCLOSED_LIGHT+
    if (!amb_ol_on()) {
        let support = clamp((c.x + c.z) / OL_MIN_STREET_SKY, 0.0, 1.0);
        return vec2<f32>(1.0 - t + vs, support * AMB_OCCLUDER * (t - vs));
    }
// sf:end
    return vec2<f32>(1.0 - t + vs, AMB_OCCLUDER * (t - vs));
}
