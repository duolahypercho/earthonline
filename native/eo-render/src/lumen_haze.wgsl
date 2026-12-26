// (`--lumen-haze`; lumen_haze.rs) Haze lit by the traced light: two parts, read by lumen_haze.rs.
struct LhzParams {
    // x 1: on (0: the lit fog as it was), the street haze's extinction (1/m): y on a clear day, z in mist, w in thick mist
    v: vec4f,
    // its parts, 1: on. x the marched beams, y the haze past the lit fog's far, z the grids' walls,
    // w the clear day's share taken off the far haze (natural_sky.rs `far_haze_cut`)
    parts: vec4f,
};

// lhz:light
// The light a unit of haze sends to the eye, in a coarse volume over the lit fog's froxels (half as
// many each way). It comes from the grids round the eye that hold what their cells' rays met
// (sky_visibility.wgsl): the sun and lamps off walls and floors, the glow of signs, the sky where it
// is seen. No ray is cast here. rt_scene.rs `module_source` prepends the scene and the look
// (group 0), sky_visibility.rs `read_source` the grids (group 2).
@group(1) @binding(0) var<uniform> lhz_sky: Sky;
@group(1) @binding(1) var<uniform> lhz: LhzParams;
@group(1) @binding(2) var lhz_out: texture_storage_3d<rgba16float, write>;
// each cell's wall table (sky_visibility/walls.wgsl)
@group(2) @binding(4) var<storage, read> lhz_walls: array<u32>;

// A wall is taken as this thick a step (m), so the cut does not crawl as the eye moves.
const LHZ_WALL_SOFT: f32 = .05;
// The least share a cell in sight has, however far: one is enough to answer for a point.
const LHZ_SEEN_FLOOR: f32 = 1e-3;

// How far (0 .. 1) the cell in `slot` sees the point `v` metres from its own.
fn lhz_seen(slot: u32, v: vec3f) -> f32 {
    let t = min(vec2u(sv_oct_enc(v) * f32(SV_WALL_SIDE)), vec2u(SV_WALL_SIDE - 1u));
    let word = lhz_walls[slot * SV_WALL_TEXELS + t.y * SV_WALL_SIDE + t.x];
    let far = word >> 20u;
    if (far == SV_WALL_NONE) { return 1.; }
    let n = sv_oct_dec(vec2f(vec2u(word, word >> 10u) & vec2u(1023u)) / 1023.);
    return saturate((f32(far) / SV_WALL_STEPS_PER_M + LHZ_WALL_SOFT - dot(n, v)) / (2. * LHZ_WALL_SOFT));
}

// eo-sky lit_fog::haze_radiance for a cell: its faces are +x -x +y -y +z -z.
fn lhz_cell(slot: u32, d: vec3f) -> vec3f {
    var v: array<f32, 18>;
    for (var i = 0u; i < 9u; i++) {
        let two = unpack2x16float(sv_cells[slot].e[i]);
        v[2u * i] = two.x;
        v[2u * i + 1u] = two.y;
    }
    var around = vec3f(0.);
    var ahead = vec3f(0.);
    for (var a = 0u; a < 3u; a++) {
        let q = 6u * a;
        let plus = vec3f(v[q], v[q + 1u], v[q + 2u]);
        let minus = vec3f(v[q + 3u], v[q + 4u], v[q + 5u]);
        around += plus + minus;
        ahead += (plus - minus) * d[a];
    }
    return max(around / LHZ_FACES_OVER_SPHERE + ahead, vec3f(0.)) / (4. * LK_PI);
}

// One grid at `p`: rgb the light of its cells that see `p`, w how far they hold it; `inside` how
// far `p` lies inside the window (0 outside, over its last four cells to 1). `blind` and `bheld`
// are the same with no wall asked for.
struct LhzTap { light: vec3f, held: f32, inside: f32, blind: vec3f, bheld: f32 }

fn lhz_grid(level: u32, p: vec3f, d: vec3f) -> LhzTap {
    let walls = lhz.parts.z > .5;
    let g = p / SV_CELL[level] - .5;
    let base = vec3i(floor(g));
    let f = g - floor(g);
    let at = g - vec3f(sv.origin[level].xyz);
    let edge = min(at, vec3f(SV_DIMS[level] - 1) - at);
    var out: LhzTap;
    out.inside = saturate(min(edge.x, edge.z) / 4.) * saturate(edge.y);
    if (out.inside <= 0.) { return out; }
    var all = 0.;
    var seen = 0.;
    for (var i = 0u; i < 8u; i++) {
        let q = vec3i(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u));
        let c = base + q;
        let slot = sv_slot(level, c);
        // a cell not cast yet, or inside something solid, has no say
        if (sv_cells[slot].tag != (sv_tag(level, c) | SV_VALID | SV_FILLED)) { continue; }
        let t = select(vec3f(1.) - f, f, q == vec3i(1));
        let w = t.x * t.y * t.z;
        let light = lhz_cell(slot, d);
        out.blind += w * light;
        all += w;
        if (walls) {
            let s = (w + LHZ_SEEN_FLOOR) * lhz_seen(slot, p - (vec3f(c) + .5) * SV_CELL[level]);
            out.light += s * light;
            seen += s;
        }
    }
    out.blind /= max(all, 1e-6);
    out.bheld = saturate(all * 4.) * out.inside;
    if (walls) {
        out.light /= max(seen, 1e-6);
        out.held = saturate(seen / LHZ_SEEN_FLOOR) * out.inside;
    } else {
        out.light = out.blind;
        out.held = out.bheld;
    }
    return out;
}

// The light at `p` toward `d` from the two grids, and past them from the open sky (`open`).
fn lhz_at(p: vec3f, d: vec3f, open: vec3f) -> vec3f {
    let fine = lhz_grid(0u, p, d);
    var light = fine.light * fine.held;
    var held = fine.held;
    var inside = fine.inside;
    var blind = fine.blind * fine.bheld;
    var bheld = fine.bheld;
    if (held < 1.) {
        let coarse = lhz_grid(1u, p, d);
        let w = (1. - held) * coarse.held;
        light += coarse.light * w;
        held += w;
        inside = max(inside, coarse.inside);
        let b = (1. - bheld) * coarse.bheld;
        blind += coarse.blind * b;
        bheld += b;
    }
    // No cell of either grid sees the point: a space narrower than the cells, an alley or a gap,
    // takes the cells round it as if no wall were asked for, and is not black.
    if (lhz.parts.z > .5) {
        let w = max(min(bheld, inside) - held, 0.);
        light += blind / max(bheld, 1e-6) * w;
        held += w;
    }
    // Inside the grids only what they hold counts: a place none of their cells answers for is
    // walled in, and stays dark. Past them the air is under the open sky.
    return light / max(held, 1e-6) * saturate(held / max(inside, 1e-6)) * inside + open * (1. - inside);
}

// The same from an open sky over open ground (the rig's own), for the air past the grids.
fn lhz_open(d: vec3f) -> vec3f {
    var around = vec3f(0.);
    var ahead = vec3f(0.);
    for (var a = 0u; a < 3u; a++) {
        var n = vec3f(0.);
        n[a] = 1.;
        let plus = rt_rig_irradiance(n);
        let minus = rt_rig_irradiance(-n);
        around += plus + minus;
        ahead += (plus - minus) * d[a];
    }
    return max(around / LHZ_FACES_OVER_SPHERE + ahead, vec3f(0.)) / (4. * LK_PI);
}

// rgb the light toward the eye, a the share of it that an open sky would not have sent.
@compute @workgroup_size(4, 4, 4)
fn lhz_light(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(lhz_out);
    if (any(gid >= dims)) { return; }
    let uvw = (vec3f(gid) + .5) / vec3f(dims);
    let near = lhz_sky.cluster.x;
    let z = near * pow(lhz_sky.cluster.y / near, uvw.z);
    let v = vec2f(uvw.x * 2. - 1., 1. - uvw.y * 2.) * lhz_sky.cluster.z * vec2f(lhz_sky.cluster.w, 1.);
    let ray = lhz_sky.cam_right.xyz * v.x + lhz_sky.cam_up.xyz * v.y + lhz_sky.cam_fwd.xyz;
    let p = lhz_sky.eye.xyz + ray * z;
    let d = normalize(ray);
    let open = lhz_open(d);
    var light = lhz_at(p, d, open);
    let l = lk_luma(light);
    let more = saturate((l - lk_luma(open)) / max(l, 1e-8));
    if (any(light != light)) { light = vec3f(0.); }
    textureStore(lhz_out, gid, vec4f(min(light, vec3f(6e4)), more));
}

// lhz:sky
// The haze's light before a sky pixel `c` of which it lets `keep` through. The sky's tables hold the
// air along the whole way, this haze's kind too, and near the horizon they stand at its limit: a
// little more of it adds light toward the sun and mixes its colour in, but makes no sky darker. So
// what the sun's light in the haze falls short of what it hides is made up in the sky's colour. By
// night the haze's light is the lamps', which no table holds: the sky keeps its own under it.
fn rs_lhz_sky(c: vec3f, lit: vec3f, keep: f32) -> vec3f {
    let sky = lk_luma(c);
    if (!(sky > 0. && sky < 1e9)) { return lit; }
    let day = smoothstep(-.07, 0., skyu.atmo.y);
    return lit + c * (max(sky * (1. - keep) - lk_luma(lit) * day, 0.) / sky);
}

// lhz:fog
@group(0) @binding(20) var<uniform> lhz: LhzParams;
@group(0) @binding(21) var lhz_vol: texture_3d<f32>;

fn lhz_on() -> bool {
    return lhz.v.x > .5;
}

// The street haze's extinction (1/m) at the ground in this weather (eo-sky
// lit_fog::street_haze_ext_per_km; the weather's lamp haze and its rain, mm/h, move with its change).
fn lhz_ground() -> f32 {
    let mist = saturate((skyu.bloom_w2.w - 1.) / (LHZ_MIST_LAMP_HAZE - 1.));
    let dry = saturate(1. - skyu.wet.z / LHZ_NO_THICK_RAIN);
    let thick = saturate((skyu.bloom_w2.w - LHZ_THIN_LAMP_HAZE) / (LHZ_MIST_LAMP_HAZE - LHZ_THIN_LAMP_HAZE)) * dry;
    return mix(mix(lhz.v.y, lhz.v.z, mist), lhz.v.w, thick);
}

// The same at `p`, with the height law of the clear air's aerosol (`lf_density_info`'s last term)
// and its rise under a low sun.
fn lhz_haze(p: vec3f) -> f32 {
    if (!lhz_on() || skyu.atmo2.x <= .5) { return 0.; }
    let alt = asin(clamp(skyu.atmo.y, -1., 1.)) * 57.29578;
    let low = smoothstep(25., 8., alt) * smoothstep(-4., 0., alt);
    let h = select(LF_CINE_HAZE_H_M, skyu.atmo_o.w, skyu.atmo_o.w > 0.);
    // (`thin_fog`) with a marine bank the street's mist stays under the inversion that holds it
    var under = 1.;
    if (skyu.lamps.w > 0. && skyu.cloud3.x > .0002) {
        let lid = skyu.cloud3.y - skyu.fog2.x + 25.;
        under = 1. - min(skyu.lamps.w, 1.) * smoothstep(lid - 25., lid + 25., p.y);
    }
    return under * lhz_ground() * (1. + LF_CINE_GOLDEN_GAIN * low) * exp(-max(p.y - LF_CINE_HAZE_DEAD_M, 0.) / h);
}

// How much of the air at the point `lf_inject` lights is haze (the street's and the clear air's own)
// and not droplets.
var<private> lhz_grains: f32;

fn lhz_set_grains(street: f32, sigma: f32) {
    lhz_grains = 0.;
    if (street > 0.) { lhz_grains = saturate(street * (1. + skyu.atmo3.y / lhz_ground()) / sigma); }
}

// `lf_phase` for air that is part haze: its grains throw a lamp's light less far forward (eo-sky
// lit_fog::lobe_after with HAZE_G), so the halo is wide and faint, not a hard ball.
fn lhz_lobe(c: f32, tau: f32) -> f32 {
    let drops = lf_phase(c, tau);
    if (lhz_grains <= 0.) { return drops; }
    let e = exp(-tau);
    let g2 = LHZ_G * LHZ_G;
    let grains = e * (lf_hg(c, LHZ_G) + tau * lf_hg(c, g2)) + max(1. - e * (1. + tau), 0.) * lf_hg(c, g2 * LHZ_G);
    return mix(drops, grains, lhz_grains);
}

// What the traced light adds per metre at view depth `z`: all of it off the street haze, which no
// other pass draws; off the fog and the far air, which the sky's volume lights as if they stood
// under the open sky, only what is over that.
fn lhz_room(ndc: vec2f, z: f32, street: f32, fog: f32) -> vec3f {
    let w = log(z / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x);
    let room = textureSampleLevel(lhz_vol, lf_lin, vec3f(ndc.x * .5 + .5, .5 - ndc.y * .5, w), 0.);
    return room.rgb * (LF_ALBEDO * (street + fog * room.a));
}
