// ---- natural ground (`--natural-ground`; terrain_cover.rs) ----
// Unbuilt, unirrigated ground (hills, coastal scrub, wild grassland, trails) drawn as a
// statistical canopy over its floor, from class shares, the ground's slope and aspect,
// the season, the sun and the eye. This file is in a shader only with the switch on.
//
// The core (to the city mark below) is pure: no bindings, no globals but its constants (the
// NG_* header terrain_cover.rs generates). The city terrain's entry `ng_ground` follows it.
//
// The model (each constant's source in terrain_cover.rs):
// * Classes, not colours. The aerial macro map (or the vertex tone where it has none) is
//   decoded into shares of annual grass, coastal scrub, wood, bare soil and what is not
//   this module's (paving, rock) against the cook's own class palette; the material
//   patches' vertex colour and grass byte into grass, scrub and soil. Colour then comes
//   from the class and the season (`look.tone2.w`, eo_look::season, the one curve):
//   the aerial's acquisition date, sun and sensor cast never reach the albedo.
// * Each layer is a canopy over a floor. Li and Strahler's geometric-optical shares
//   (1992; as farshore.wgsl `fs_go`): crowns seen sunlit and shaded, floor seen sunlit
//   and shaded, with the hotspot where the sun's and the eye's gaps coincide. Annual
//   grass is a sward of tufts over thatch; coastal scrub mounds and wood crowns stand
//   over that. Where a pixel resolves a crown it is drawn (a lobed spheroid in a
//   jittered cell, its dome lit, its shadow cast along the sun), and the aggregate
//   past that, each scale faded where a pixel spans it.
// * Light is weighed by the sun's share at the pixel, so a shaded slope shows the sky's
//   ratio and a lit one the hotspot and the backlit culms toward the sun.

fn ng_hash(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 = p3 + dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn ng_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = ng_hash(i);
    let b = ng_hash(i + vec2<f32>(1.0, 0.0));
    let c = ng_hash(i + vec2<f32>(0.0, 1.0));
    let d = ng_hash(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Value noise from scale s0 down, each octave faded to its mean where a pixel (fp, m) spans it.
fn ng_fbm(p: vec2<f32>, s0: f32, octaves: i32, fp: f32) -> f32 {
    var sum = 0.0;
    var norm = 0.0;
    var a = 1.0;
    var sc = s0;
    for (var i = 0; i < octaves; i = i + 1) {
        let k = 1.0 - smoothstep(0.6 * sc, 1.8 * sc, fp);
        sum = sum + a * mix(0.5, ng_noise(p / sc + vec2<f32>(f32(i) * 7.31, f32(i) * 3.17)), k);
        norm = norm + a;
        a = a * 0.6;
        sc = sc * 0.43;
    }
    return sum / norm;
}

// sec and tan of the equivalent sphere's angle for a spheroid of half height b over radius r.
fn ng_sec_eq(tan_t: f32, br: f32) -> vec2<f32> {
    let t = br * tan_t;
    return vec2<f32>(sqrt(1.0 + t * t), t);
}

// The geometric-optical shares (Li and Strahler 1992; farshore.wgsl `fs_go`): x the floor
// sunlit and seen, y the floor seen, z the crowns seen, w the crowns seen sunlit. lam: the
// crowns' density x their projected area (-ln(1 - cover)); br: half height over radius;
// hb: the crowns' centre height over half height.
fn ng_go(lam: f32, tan_i: f32, tan_v: f32, cos_phi: f32, sin_phi: f32, br: f32, hb: f32) -> vec4<f32> {
    let i = ng_sec_eq(tan_i, br);
    let v = ng_sec_eq(tan_v, br);
    let d2 = max(i.y * i.y + v.y * v.y - 2.0 * i.y * v.y * cos_phi, 0.0);
    let x = i.y * v.y * sin_phi;
    let cos_t = clamp(hb * sqrt(d2 + x * x) / (i.x + v.x), -1.0, 1.0);
    let t = acos(cos_t);
    let overlap = (t - sin(t) * cos_t) * (i.x + v.x) / 3.14159265;
    let pv = exp(-lam * v.x);
    let kg = exp(-lam * (i.x + v.x - overlap));
    let ci = 1.0 / i.x;
    let cv = 1.0 / v.x;
    let cos_xi = ci * cv + i.y * ci * v.y * cv * cos_phi;
    let lit = 0.5 * (1.0 + cos_xi) * mix(1.0, 0.55, 1.0 - exp(-lam * i.x));
    return vec4<f32>(kg, pv, 1.0 - pv, (1.0 - pv) * lit);
}

// The sun and the eye in the ground's frame: (tan i, tan v, cos phi, sin phi).
fn ng_angles(n: vec3<f32>, l: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    let ci = clamp(dot(n, l), 0.02, 1.0);
    let cv = clamp(dot(n, v), 0.02, 1.0);
    let lt = l - n * dot(n, l);
    let vt = v - n * dot(n, v);
    let cos_phi = clamp(dot(lt, vt) / max(length(lt) * length(vt), 1e-4), -1.0, 1.0);
    return vec4<f32>(sqrt(1.0 - ci * ci) / ci, sqrt(1.0 - cv * cv) / cv, cos_phi, sqrt(max(1.0 - cos_phi * cos_phi, 0.0)));
}

// The annual grass's culms (blades and stems) and the floor between them (thatch, soil),
// by the season's cure `dry` (0 green .. 1 cured); `green_k` holds some green back (the
// north faces and the swales, and what the aerial saw green).
fn ng_culm(dry: f32, green_k: f32) -> vec3<f32> {
    let d = clamp(dry * (1.0 - NG_GREEN_HOLD * green_k), 0.0, 1.0);
    let c = mix(NG_CULM_GREEN, NG_CULM_CURED, d);
    let y = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    // cured culms bleach toward a grey-tan (flora.rs `bleached_tint`'s grey)
    return mix(c, vec3<f32>(y * 1.04, y, y * 0.9), NG_BLEACH * d * d);
}

fn ng_floor(dry: f32) -> vec3<f32> {
    return mix(NG_FLOOR_GREEN, NG_FLOOR_CURED, clamp(dry, 0.0, 1.0));
}

// The sward's mean seen from afar (the far layer's grass): most of what the eye sees is
// culms, most of them lit, the floor's share between (INFERRED: 70 % culms, 0.92 lit).
fn ng_far_grass(dry: f32, green_k: f32) -> vec3<f32> {
    return (0.7 * ng_culm(dry, green_k) + 0.3 * ng_floor(dry)) * 0.92;
}

// The grass sward (tufts of `cover` over the floor) as (sun, sky) albedos, with the
// culms' forward scatter toward the sun (`fwd`, 0..1: the sun behind the tips).
struct NgPair {
    sun: vec3<f32>,
    sky: vec3<f32>,
};

fn ng_sward(cover: f32, ang: vec4<f32>, culm: vec3<f32>, floor_c: vec3<f32>, fwd: f32, transmit: vec3<f32>) -> NgPair {
    let lam = -log(1.0 - clamp(cover, 0.02, 0.97));
    let go = ng_go(lam, ang.x, ang.y, ang.z, ang.w, NG_TUFT_BR, NG_TUFT_HB);
    var o: NgPair;
    o.sun = go.w * culm + go.x * floor_c + go.z * transmit * culm * fwd;
    o.sky = go.z * culm + go.y * floor_c * (0.5 + 0.5 * exp(-lam));
    return o;
}

// The gain that puts the sward's mean (80 % sun) at the reference geometry (the sun and
// the eye 45 degrees up, 90 degrees of azimuth apart) on `goal`'s luminance: the far
// layer's grass and the city's sward meet in one brightness, the model keeping only the
// angular play (the hotspot, the grazing views, the backlit tips) and the cover's.
fn ng_sward_gain(c: vec3<f32>, f: vec3<f32>, goal: vec3<f32>) -> f32 {
    let r = ng_sward(NG_GRASS_COVER, vec4<f32>(1.0, 1.0, 0.0, 1.0), c, f, 0.0, vec3<f32>(0.0));
    let y = vec3<f32>(0.2126, 0.7152, 0.0722);
    return dot(goal, y) / max(dot(mix(r.sky, r.sun, 0.8), y), 1e-4);
}

// One layer of crowns over a floor (sun, sky albedos) as the aggregate: crowns of albedo
// `c`, cover `f`, shape (br, hb).
fn ng_layer(f: f32, ang: vec4<f32>, c: vec3<f32>, under: NgPair, br: f32, hb: f32) -> NgPair {
    var o: NgPair;
    if (f <= 1e-3) {
        return under;
    }
    let lam = -log(1.0 - clamp(f, 0.0, 0.97));
    let go = ng_go(lam, ang.x, ang.y, ang.z, ang.w, br, hb);
    o.sun = go.w * c + go.x * under.sun;
    o.sky = go.z * c + go.y * under.sky * (0.5 + 0.5 * exp(-lam));
    return o;
}

// One layer of crowns at p (m): the topmost crown over p in the 3 x 3 cells round it,
// its cover antialiased by the pixel (fw, m). Cells hold a crown with probability
// `density`; radii are `rmin..rmax` of the cell, the dome `hr` of the radius high.
struct NgCrown {
    cover: f32,
    z: f32,
    d: vec2<f32>,
    r: f32,
    seed: f32,
};

fn ng_crown_at(p: vec2<f32>, cell: f32, density: f32, rmin: f32, rmax: f32, hr: f32, salt: f32, fw: f32) -> NgCrown {
    var o: NgCrown;
    o.cover = 0.0;
    o.z = -1.0;
    o.d = vec2<f32>(0.0);
    o.r = 1.0;
    o.seed = 0.0;
    let i0 = floor(p / cell);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let id = i0 + vec2<f32>(f32(x), f32(y));
            if (ng_hash(id + vec2<f32>(salt, 1.7)) >= density) {
                continue;
            }
            let c = (id + vec2<f32>(0.15) + 0.7 * vec2<f32>(ng_hash(id + vec2<f32>(salt, 5.3)), ng_hash(id + vec2<f32>(9.1, salt)))) * cell;
            let d = p - c;
            let seed = ng_hash(id + vec2<f32>(salt, 13.0));
            let a = atan2(d.y, d.x);
            // a lobed, wind-cut outline
            let r = cell * mix(rmin, rmax, seed) * (1.0 + 0.12 * sin(a * 5.0 + seed * 40.0) + 0.07 * sin(a * 9.0 + seed * 71.0));
            let q = length(d) / r;
            let cov = clamp((1.0 - q) * r / max(fw, 1e-3) + 0.5, 0.0, 1.0);
            if (cov <= 0.0) {
                continue;
            }
            let z = r * hr * sqrt(max(1.0 - q * q, 0.0));
            if (z > o.z) {
                o.cover = max(o.cover, cov);
                o.z = z;
                o.d = d;
                o.r = r;
                o.seed = seed;
            }
        }
    }
    return o;
}

// The light one crown layer leaves on a point p at height h (m) on its way from the sun l:
// 1 open, down to `floor_t` through a crown. `levels` heights through the layer are tested.
fn ng_crown_shade(p: vec2<f32>, h: f32, l: vec3<f32>, cell: f32, density: f32, rmin: f32, rmax: f32, hr: f32, base: f32, salt: f32, floor_t: f32, levels: i32) -> f32 {
    let ly = max(l.y, 0.08);
    let lxz = l.xz / ly;
    var vis = 1.0;
    for (var k = 0; k < levels; k = k + 1) {
        let hc = base + cell * rmax * hr * (0.35 + 0.5 * f32(k) / max(f32(levels - 1), 1.0));
        if (hc <= h) {
            continue;
        }
        let q = p + lxz * (hc - h);
        let i0 = floor(q / cell);
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let id = i0 + vec2<f32>(f32(x), f32(y));
                if (ng_hash(id + vec2<f32>(salt, 1.7)) >= density) {
                    continue;
                }
                let c = (id + vec2<f32>(0.15) + 0.7 * vec2<f32>(ng_hash(id + vec2<f32>(salt, 5.3)), ng_hash(id + vec2<f32>(9.1, salt)))) * cell;
                let r = cell * mix(rmin, rmax, ng_hash(id + vec2<f32>(salt, 13.0)));
                let cy = base + r * hr * 0.35;
                let rel = vec3<f32>(c.x - p.x, (cy - h) / hr, c.y - p.y);
                let ld = normalize(vec3<f32>(l.x, l.y / hr, l.z));
                let t = dot(rel, ld);
                if (t <= 0.0) {
                    continue;
                }
                let d = sqrt(max(dot(rel, rel) - t * t, 0.0));
                vis = min(vis, mix(floor_t, 1.0, smoothstep(0.8 * r, 1.05 * r, d)));
            }
        }
    }
    return vis;
}

// A resolved crown's (sun, sky) albedos: its dome lit (relative to the ground's own cosine
// `nl_g`, which the lighting applies), leaf clumps on it.
fn ng_crown_pair(t: NgCrown, a: vec3<f32>, hr: f32, l: vec3<f32>, nl_g: f32, clump: f32) -> NgPair {
    let hz = t.r * hr;
    let nn = normalize(vec3<f32>(t.d.x / (t.r * t.r), max(t.z, 0.05 * hz) / (hz * hz), t.d.y / (t.r * t.r)));
    let c = a * mix(0.85, 1.2, t.seed) * (1.0 + clump);
    var o: NgPair;
    // the dome's lit side, and its shaded core darker than its rim (leaves self-shade inward)
    o.sun = c * max(dot(nn, l), 0.0) / max(nl_g, 0.05) * mix(0.75, 1.0, t.z / max(hz, 1e-3));
    o.sky = c * mix(0.5, 1.0, t.z / max(hz, 1e-3));
    return o;
}

// The class shares of a ground colour (linear; the aerial macro map's or a vertex tone)
// against the cook's palette (NG_PAL_*: eo-hills transfer.rs's classes as the macro map's
// header records them): x annual grass (the lawn and dry classes), y scrub, z wood, w bare
// soil; the rest (paving, deep shadow) is not natural ground. `herb` (the lawn class's
// part of the grass: what the aerial saw green) comes back in the struct.
struct NgShares {
    grass: f32,
    scrub: f32,
    wood: f32,
    soil: f32,
    herb: f32,
    own: f32,
};

fn ng_decode(c: vec3<f32>) -> NgShares {
    let lum = max(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
    let q = c.r / max(c.g, 1e-5);
    let bg = c.b / max(c.g, 1e-5);
    // vegetation (the lawn, scrub and canopy classes: r/g under 0.8) against the bare
    // classes (dry 1.3, soil 1.86), paving neutral (b/g near 1; vegetation and dry 0.3-0.56)
    let pave = smoothstep(NG_BG_PAVE.x, NG_BG_PAVE.y, bg);
    let veg = (1.0 - smoothstep(NG_Q_VEG.x, NG_Q_VEG.y, q)) * (1.0 - pave);
    let soil = smoothstep(NG_Q_SOIL.x, NG_Q_SOIL.y, q) * (1.0 - veg) * (1.0 - pave);
    let dry = max(1.0 - veg - pave - soil, 0.0);
    // within the vegetation, by luminance: canopy darkest, scrub, then the lawn class
    // (open herbs: on wild ground the annual grass); scrub is also the yellower green
    let wood_v = 1.0 - smoothstep(NG_L_WOOD.x, NG_L_WOOD.y, lum);
    let scrub_v = (1.0 - wood_v) * max(1.0 - smoothstep(NG_L_SCRUB.x, NG_L_SCRUB.y, lum), smoothstep(NG_Q_SCRUB.x, NG_Q_SCRUB.y, q) * (1.0 - smoothstep(NG_L_SCRUB.y, 1.4 * NG_L_SCRUB.y, lum)));
    let herb_v = max(1.0 - wood_v - scrub_v, 0.0);
    var o: NgShares;
    o.grass = dry + veg * herb_v;
    o.scrub = veg * scrub_v;
    o.wood = veg * wood_v;
    o.soil = soil;
    o.herb = veg * herb_v;
    o.own = pave;
    return o;
}

// The share of a vertex tone that is unbuilt, unirrigated ground: not a mapped lawn's or
// a yard's green (bright and green: ground2.rs's lawn and yard tones, g/r over 1.45 and
// luminance over 0.08; the hills' scrub tone is darker, their straw redder), not paving
// or bare fill (near neutral: b/g over 0.7; natural ground's tones 0.35-0.6).
fn ng_wild(t: vec3<f32>, slope: f32) -> f32 {
    let lum = dot(t, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gr = t.g / max(t.r, 1e-5);
    let bg = t.b / max(t.g, 1e-5);
    let green = smoothstep(NG_TENDED_GR.x, NG_TENDED_GR.y, gr);
    // a yard's green (darker than a park lawn's) is tended anywhere; a park lawn's tone on
    // gentle ground too, but on a face steeper than NG_LAWN_STEEP it is a wild park's
    // vegetated slope (ground2.rs `hill_tone` greens toward the park's own lawn tone where
    // the measured vegetation share is high; mown, irrigated lawns are on gentle ground)
    let yard = green * smoothstep(NG_TENDED_L.x, NG_TENDED_L.y, lum) * (1.0 - smoothstep(NG_LAWN_L.x, NG_LAWN_L.y, lum));
    let lawn = green * smoothstep(NG_LAWN_L.x, NG_LAWN_L.y, lum) * (1.0 - smoothstep(NG_LAWN_STEEP.x, NG_LAWN_STEEP.y, slope));
    let neutral = smoothstep(NG_BG_PAVE.x, NG_BG_PAVE.y, bg);
    return (1.0 - yard) * (1.0 - lawn) * (1.0 - neutral) * smoothstep(0.006, 0.012, lum);
}

// The material patches' vertex (terrain_detail.rs `Materials`): the substrate's colour is
// the soil mixed toward FAR_SCRUB by the canopy share, the grass share in the normal's w.
// Under this switch the sward is not cut on 39-50 degree faces (`SWARD_SLOPE`): the share
// the slope rule removed grows back, the share the image said pale or bare stays soil.
fn ng_material_shares(c: vec3<f32>, grass_in: f32, slope: f32) -> NgShares {
    let q = c.r / max(c.g, 1e-5);
    let num = NG_SOIL.r - q * NG_SOIL.g;
    let den = q * NG_FAR_SCRUB.g - NG_FAR_SCRUB.r;
    var cq = 1.0;
    if (den > 1e-5) {
        let t = max(num, 0.0) / den;
        cq = t / (1.0 + t);
    }
    let ls = dot(NG_SOIL, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lk = dot(NG_FAR_SCRUB, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cl = clamp((ls - dot(c, vec3<f32>(0.2126, 0.7152, 0.0722))) / (ls - lk), 0.0, 1.0);
    let canopy = min(cq, cl);
    let g = clamp(grass_in, 0.0, 1.0 - canopy);
    let sward = 1.0 - smoothstep(NG_SWARD_SLOPE.x, NG_SWARD_SLOPE.y, slope);
    let pre = mix((1.0 - canopy) * NG_REGROW_OPEN, min(g / max(sward, 1e-3), 1.0 - canopy), smoothstep(0.15, 0.4, sward));
    let grass = max(g, pre);
    var o: NgShares;
    o.grass = grass;
    o.scrub = canopy;
    o.wood = 0.0;
    o.soil = max(1.0 - grass - canopy, 0.0);
    o.herb = 0.0;
    o.own = 0.0;
    return o;
}

// ng:city
// The city terrain's natural ground (draw.wgsl's `sf:NATURAL_GROUND` hook, after the
// scans, the turf, the cover and the bare ground): plain terrain and the material
// patches; mapped lawns, yards, paving and the second flora pass's codes are left alone.
fn ng_ground(s: ptr<function, Surface>, world: vec3<f32>, n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, vcol: vec3<f32>, aux: vec2<f32>, gg3: bool) {
    if (n.y < 0.2 || world.y < LM_SEA_LEVEL_Y + 0.3) {
        return;
    }
    let flat_n = max(length(n.xz), 1e-4);
    let slope = flat_n / max(n.y, 0.05); // rise over run
    var sh: NgShares;
    var wild = 1.0;
    var rock = 0.0;
    if (gg3) {
        if (aux.y < -0.5 / 127.0) {
            return; // the knoll's chert and the bluff's serpentinite (cc0.wgsl `fl2_codes`)
        }
        sh = ng_material_shares(vcol, aux.y, slope);
        // the bare rock past where a soil holds (cc0.wgsl's rock scan stays there)
        rock = smoothstep(NG_ROCK_NY.x, NG_ROCK_NY.y, n.y);
        // (not the bare ground's marks, ground2.rs `bare_ground`: no grass byte, paler and
        // less red than any soil the materials mix)
        let vq = vcol.r / max(vcol.g, 1e-5);
        let vl = dot(vcol, vec3<f32>(0.2126, 0.7152, 0.0722));
        wild = 1.0 - step(aux.y, 0.5 / 127.0) * smoothstep(1.55, 1.4, vq) * smoothstep(0.11, 0.14, vl);
    } else {
        wild = ng_wild(vcol, slope);
        if (wild <= 0.0) {
            return;
        }
        var src = vcol;
        if (HM_ON) {
            let hm = hm_ground(world, n, dpx, dpy);
            src = mix(vcol, hm.rgb, hm.a);
        }
        sh = ng_decode(src);
    }
    let kmix = wild * (1.0 - sh.own);
    if (kmix <= 0.0) {
        return;
    }
    let p = world.xz;
    let fw = max(length(dpx), length(dpy));
    let dist = length(frame.cam_pos.xyz - world);
    let v = normalize(frame.cam_pos.xyz - world);
    let l = look.key_dir.xyz;
    let dry = clamp(look.tone2.w, 0.0, 1.0);
    let north = clamp(-n.z / flat_n, -1.0, 1.0) * smoothstep(0.05, 0.3, slope);
    let nat = max(sh.grass + sh.scrub + sh.wood + sh.soil, 1e-4);
    let grass = sh.grass / nat;
    var scrub = sh.scrub / nat;
    var wood = sh.wood / nat;
    let soil = sh.soil / nat;
    // the patch scale (9-40 m) and the tufts (0.2-1.1 m), each filtered by the pixel
    let f_big = ng_fbm(p, 40.0, 3, fw);
    let f_mid = ng_fbm(p + vec2<f32>(31.0, 77.0), 9.0, 3, fw);
    let tuft = ng_fbm(p + vec2<f32>(5.0, 11.0), 1.1, 3, fw);
    // the trails and slips: soil against the sward with a worn edge (thinner, shorter grass)
    let floor_w = grass + soil;
    var bare = soil / max(floor_w, 1e-4);
    let wear = ng_fbm(p + vec2<f32>(17.0, 3.0), 3.0, 3, fw);
    bare = smoothstep(0.08, 0.92, bare + (wear - 0.5) * 0.55 + (tuft - 0.5) * 0.25);
    let worn = 1.0 - abs(bare * 2.0 - 1.0); // the edge band
    // the sun's share of the light here (its shadows taken), luminance-weighed
    let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
    let nl_g = max(dot(n, l), 0.0);
    var key = dot(look.key.xyz, luma) * nl_g;
    if (key > 0.0) {
        key = key * lk_shadow_tent(world, n) * sky_cloud_transmittance(world);
    }
    let amb = dot(look.hemi_sky.xyz + look.ambient.xyz, luma);
    let share = key / max(key + amb, 1e-6);
    let ang = ng_angles(n, l, v);
    // the sward: denser and greener on the north faces and where the aerial saw green
    // (herb), thinner at the worn edge; the culms seen against the sun transmit
    let green_k = clamp(0.5 * max(north, 0.0) + sh.herb / nat, 0.0, 1.0);
    let cover = clamp(NG_GRASS_COVER * (0.7 + 0.6 * tuft) * (1.0 - NG_WORN_THIN * worn) * (1.0 + 0.12 * north) * mix(0.9, 1.1, f_mid), 0.05, 0.95);
    let c0 = ng_culm(dry, green_k);
    let f0 = ng_floor(dry);
    let k_ref = ng_sward_gain(c0, f0, ng_far_grass(dry, green_k));
    let culm = c0 * k_ref * (0.88 + 0.24 * f_big) * (0.92 + 0.16 * f_mid);
    var floor_c = f0 * k_ref;
    // the fine thatch and litter near the eye: stems, duff and bare crumbs at 5-20 cm
    let fine = 1.0 - smoothstep(0.012, 0.04, fw);
    if (fine > 0.0) {
        let st = ng_noise(vec2<f32>(dot(p, vec2<f32>(0.8, 0.6)) / 0.035, dot(p, vec2<f32>(-0.6, 0.8)) / 0.16));
        let crumb = ng_noise(p / 0.07 + vec2<f32>(3.1, 8.7));
        floor_c = floor_c * mix(1.0, (0.7 + 0.6 * st) * (0.85 + 0.3 * crumb), fine);
    }
    let soil_c = NG_TRAIL * (0.9 + 0.2 * f_mid);
    let fwd = pow(clamp(dot(-v, l), 0.0, 1.0), 4.0) * (1.0 - clamp(dot(n, v), 0.0, 1.0));
    let transmit = mix(NG_T_GREEN, NG_T_CURED, dry);
    let sw = ng_sward(cover, ang, culm, mix(floor_c, soil_c, 0.35 * worn), fwd, transmit);
    var bg: NgPair;
    bg.sun = mix(sw.sun, soil_c, bare);
    bg.sky = mix(sw.sky, soil_c, bare);
    // coastal scrub mounds over the floor, then wood crowns over that. Each draws as
    // crowns only past its props' reach (NG_SCRUB_CROWNS_M, NG_WOOD_CROWNS_M); inside it
    // the props stand there and the ground under them is their litter and duff.
    let scrub_far = smoothstep(NG_SCRUB_CROWNS_M.x, NG_SCRUB_CROWNS_M.y, dist);
    let wood_far = smoothstep(NG_WOOD_CROWNS_M.x, NG_WOOD_CROWNS_M.y, dist);
    let litter = scrub * (1.0 - scrub_far) * 0.75;
    let duff = wood * (1.0 - wood_far);
    let floor_k = vec3<f32>(0.8 + 0.4 * tuft);
    bg.sun = mix(mix(bg.sun, NG_SCRUB_LITTER * floor_k, litter), NG_DUFF * floor_k, duff);
    bg.sky = mix(mix(bg.sky, NG_SCRUB_LITTER * floor_k, litter), NG_DUFF * floor_k, duff);
    scrub = scrub * scrub_far;
    wood = wood * wood_far;
    let thin = ng_fbm(p + vec2<f32>(7.0, 29.0), 12.0, 3, fw);
    // coastal scrub grows in clumps and masses, not as an even scatter: the share decides
    // how much of the ground the clumps hold (a dithered threshold on a 1-6 m field)
    let clump = ng_fbm(p + vec2<f32>(53.0, 19.0), 6.0, 3, fw);
    let ce = clamp(fw / 3.0, 0.06, 0.3);
    let scrub_in = smoothstep(0.5 - ce, 0.5 + ce, scrub * (1.0 + 0.15 * north) + (clump - 0.5) * 0.9);
    let f_s = clamp(scrub_in * (0.8 + 0.2 * thin), 0.0, 0.94);
    let f_w = clamp(wood * (0.75 + 0.3 * thin), 0.0, 0.95);
    let tone = 0.85 + 0.3 * ng_fbm(p + vec2<f32>(91.0, 3.0), 22.0, 2, fw);
    let scrub_c = NG_SCRUB * tone;
    let wood_c = NG_WOOD * tone * mix(1.0, 0.8, clamp(north, 0.0, 1.0));
    let agg_s = ng_layer(f_s, ang, scrub_c, bg, NG_SCRUB_BR, NG_SCRUB_HB);
    let agg = ng_layer(f_w, ang, wood_c, agg_s, NG_WOOD_BR, NG_WOOD_HB);
    var alb = mix(agg.sky, agg.sun, share);
    var resolved = 0.0;
    // resolved crowns: scrub to ~0.8 m a pixel, wood to ~2.6 m
    let k_s = (1.0 - smoothstep(0.3, 0.8, fw)) * step(1e-3, f_s);
    let k_w = (1.0 - smoothstep(0.9, 2.6, fw)) * step(1e-3, f_w);
    if (k_s > 0.0 || k_w > 0.0) {
        var ls = agg_s;
        var h = 0.0;
        if (k_s > 0.0) {
            let tb = ng_crown_at(p, NG_SCRUB_CELL, f_s * 1.3, NG_SCRUB_R.x, NG_SCRUB_R.y, NG_SCRUB_HR, 5.0, fw);
            var r = bg;
            if (tb.cover > 0.0) {
                let clump = (ng_noise(p / 0.28 + vec2<f32>(tb.seed * 50.0)) - 0.5) * 0.5 * (1.0 - smoothstep(0.08, 0.3, fw));
                let cp = ng_crown_pair(tb, scrub_c, NG_SCRUB_HR, l, nl_g, clump);
                r.sun = mix(r.sun, cp.sun, tb.cover);
                r.sky = mix(r.sky, cp.sky, tb.cover);
                h = tb.z * tb.cover;
                resolved = max(resolved, tb.cover * k_s);
            }
            if (key > 0.0) {
                r.sun = r.sun * ng_crown_shade(p, h, l, NG_SCRUB_CELL, f_s * 1.3, NG_SCRUB_R.x, NG_SCRUB_R.y, NG_SCRUB_HR, 0.0, 5.0, 0.2, 1);
            }
            ls.sun = mix(agg_s.sun, r.sun, k_s);
            ls.sky = mix(agg_s.sky, r.sky, k_s);
        }
        var lw = ng_layer(f_w, ang, wood_c, ls, NG_WOOD_BR, NG_WOOD_HB);
        if (k_w > 0.0) {
            let tw = ng_crown_at(p, NG_WOOD_CELL, f_w * 1.25, NG_WOOD_R.x, NG_WOOD_R.y, NG_WOOD_HR, 3.0, fw);
            var r = ls;
            r.sky = r.sky * (1.0 - 0.5 * f_w); // (the sky the crowns overhead leave the floor)
            var hw = h;
            if (tw.cover > 0.0) {
                let clump = (ng_noise(p / 0.7 + vec2<f32>(tw.seed * 50.0)) - 0.5) * 0.6 * (1.0 - smoothstep(0.2, 0.6, fw));
                let cp = ng_crown_pair(tw, wood_c, NG_WOOD_HR, l, nl_g, clump);
                r.sun = mix(r.sun, cp.sun, tw.cover);
                r.sky = mix(r.sky, cp.sky, tw.cover);
                hw = mix(h, NG_WOOD_BASE + tw.z, tw.cover);
                resolved = max(resolved, tw.cover * k_w);
            }
            if (key > 0.0) {
                r.sun = r.sun * ng_crown_shade(p, hw, l, NG_WOOD_CELL, f_w * 1.25, NG_WOOD_R.x, NG_WOOD_R.y, NG_WOOD_HR, NG_WOOD_BASE, 3.0, 0.1, 2);
            }
            lw.sun = mix(lw.sun, r.sun, k_w);
            lw.sky = mix(lw.sky, r.sky, k_w);
        }
        alb = mix(lw.sky, lw.sun, share);
    }
    if (rock > 0.0) {
        // the bare rock past where a soil holds: weathered greywacke and chert, lit as the
        // ground is (the scan's relief stays in the normal)
        let rk = ng_fbm(p + vec2<f32>(23.0, 61.0), 7.0, 3, fw);
        alb = mix(alb, NG_ROCK * (0.78 + 0.44 * rk) * (0.9 + 0.2 * f_mid), rock);
    }
    (*s).albedo = mix((*s).albedo, max(alb, vec3<f32>(0.0)), kmix);
    (*s).rough = mix((*s).rough, 0.94, kmix);
    // the scans' relief under a crown is the crown's, not the ground's
    (*s).n = normalize(mix((*s).n, n, kmix * resolved));
}
