// (`--fog-sea`, fog_sea.rs) A marine fog layer seen from above: a dense bank under a
// billowed top, ray-marched against that top, lit by the sun with its own shadow and by
// the sky. Appended to the sky's volume module after sky_clouds.wgsl.

// Droplet extinction just under the top of a summer stratus (1/m): 3 x liquid water /
// (2 x water density x effective radius) at 0.2 g/m3 and 8 um is 0.0375.
const FS_TOP_SIGMA: f32 = 0.035;
// A thick cloud's reflectance of the light that falls on it.
const FS_ALBEDO: f32 = 0.75;
// Light scattered many times reaches round a billow: the surface's cosine is wrapped by this.
const FS_WRAP: f32 = 0.35;
// The most the top stands over its mean (m): the sum of the relief's upper halves.
const FS_RELIEF_M: f32 = 75.0;
// The sun's share of the key that lights the top, and how far its beam's tint is taken to
// white (the tables' three wavelengths overstate a low sun's colour beside a black body's):
// [at 3 degrees and under, from 7 up]. At sunrise the tops keep their gold and pink.
const FS_SUN_SHARE: vec2<f32> = vec2<f32>(0.85, 0.75);
const FS_SUN_WHITE: vec2<f32> = vec2<f32>(0.1, 0.25);
// The share of the drawn sky's radiance the top gives back.
const FS_SKY_SHARE: f32 = 0.65;
// Where the ocean's bank stops inland (world x, m; east is positive): over the outer
// western districts, 2 to 3 km from the ocean shore.
const FS_FRONT_X_M: f32 = -5000.0;
// Extinction of the veil and the shreds ahead of the front (1/m).
const FS_VEIL_SIGMA: f32 = 0.007;
const FS_STEPS: i32 = 60;
// Extinction in a wisp of the thin layer under the top (1/m).
const FS_WISP_SIGMA: f32 = 0.018;
const FS_REACH_M: f32 = 30000.0;

struct FsTop {
    // the top's height here (m), the share of bank here, the thin haze below the top (1/m),
    // and where this point stands between a crease (0) and a crown (1)
    h: f32,
    cov: f32,
    base: f32,
    crown: f32,
};

struct FsHit {
    // in-scattered radiance (premultiplied), opacity, and the distance it was met at
    light: vec3<f32>,
    a: f32,
    t: f32,
};

// The mean height of the top (m): the weather's, lower in the morning.
fn fs_mean_top() -> f32 {
    return skyu.cloud3.y - 60.0 * skyu.fog2.y;
}

// 0 at street level (the layer is left to the march it replaces), 1 for an eye high
// enough to look down on the top.
fn fs_weight(eye_y: f32) -> f32 {
    // (sky.rs: `atmo_g.w` bit 64)
    let s = select(0.0, 1.0, (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 64u) != 0u);
    if (s <= 0.0 || !(skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {
        return 0.0;
    }
    // (an eye over the low deck would have the fog drawn over the clouds below it)
    if (skyu.cloud0.z > 0.0 && eye_y > skyu.cloud0.x) {
        return 0.0;
    }
    let h0 = fs_mean_top();
    return s * smoothstep(h0 - 70.0, h0 - 35.0, eye_y);
}

// A rounded dome with a sharp crease round it, from an inverted cell distance, about zero.
fn fs_dome(w: f32) -> f32 {
    return 1.0 - (1.0 - w) * (1.0 - w) - 0.68;
}

// The billows a few metres to some tens across, near the eye alone (`foot` m a pixel).
// Without them the near top was the noise's own texels: flat facets with a stepped outline.
fn fs_near(xz: vec2<f32>, foot: f32) -> f32 {
    if (foot >= 24.0) {
        return 0.0;
    }
    let t = skyu.eye.w;
    let r = vec2<f32>(0.6 * xz.x - 0.8 * xz.y, 0.8 * xz.x + 0.6 * xz.y) + vec2<f32>(2.4, -0.9) * t;
    // cells of 110, 55 and 27 m
    let m = textureSampleLevel(vol_noise, vol_rep, vec3<f32>(r.x / 330.0, t / 190.0, r.y / 330.0), clamp(log2(max(foot, 5.2) / 5.2), 0.0, 3.0));
    var h = 15.0 * fs_dome(m.g) * (1.0 - smoothstep(12.0, 24.0, foot))
        + 8.0 * fs_dome(m.b) * (1.0 - smoothstep(6.0, 12.0, foot))
        + 4.0 * fs_dome(m.a) * (1.0 - smoothstep(3.0, 6.0, foot));
    if (foot < 4.0) {
        // cells of 24, 12 and 6 m
        let q = vec2<f32>(0.8 * r.x + 0.6 * r.y, -0.6 * r.x + 0.8 * r.y) + vec2<f32>(1.1, 0.7) * t;
        let n = textureSampleLevel(vol_noise, vol_rep, vec3<f32>(q.x / 72.0, t / 45.0, q.y / 72.0), clamp(log2(max(foot, 1.125) / 1.125), 0.0, 3.0));
        h = h + 3.0 * fs_dome(n.g) * (1.0 - smoothstep(2.0, 4.0, foot))
            + 1.6 * fs_dome(n.b) * (1.0 - smoothstep(1.0, 2.0, foot));
    }
    return h;
}

// The top at `xz` for a pixel `foot` m wide: swells of about 1.8 km, domes of 500, 250
// and 125 m, drifting with the bank and slowly changing. A size under two pixels gives
// way to its mean.
fn fs_top(xz: vec2<f32>, foot: f32) -> FsTop {
    let q = xz + skyu.cloud4.xy;
    let t = skyu.eye.w;
    let big = textureSampleLevel(vol_noise, vol_rep, vec3<f32>(q.x / 5400.0, t / 2400.0, q.y / 5400.0), clamp(log2(max(foot, 84.0) / 84.0), 0.0, 3.0));
    let w = q + (big.gb - vec2<f32>(0.5)) * 600.0;
    let r = vec2<f32>(0.8 * w.x - 0.6 * w.y, 0.6 * w.x + 0.8 * w.y) + vec2<f32>(1.6, -0.6) * t;
    let m = textureSampleLevel(vol_noise, vol_rep, vec3<f32>(r.x / 1500.0, t / 620.0, r.y / 1500.0), clamp(log2(max(foot, 23.4) / 23.4), 0.0, 3.0));
    let relief = 62.0 * fs_dome(m.g) * (1.0 - smoothstep(150.0, 300.0, foot))
        + 34.0 * fs_dome(m.b) * (1.0 - smoothstep(75.0, 150.0, foot))
        + 16.0 * fs_dome(m.a) * (1.0 - smoothstep(38.0, 75.0, foot))
        + 44.0 * (big.r - 0.5);
    // where the bank is, from the layer's own advection field
    let mp = vol_sf_marine_params(xz, 0.5);
    let full = max(max(skyu.cloud3.x, 0.4 * skyu.cloud3.w), 1e-6);
    var spatial = mp.x / full;
    // On a marine day the bank rolls in off the open ocean to a meandering front a few
    // kilometres inland; the layer's own field leaves the western districts a thin haze.
    var ocean = 0.0;
    var veil = 0.0;
    if (skyu.cam_right.w > 1.5 && skyu.cloud3.x > 0.0) {
        let reach = FS_FRONT_X_M + 2400.0 * (big.r - 0.5);
        // tongues of 200 to 800 m, drawn out inland along the west wind
        var rag = vec4<f32>(0.45);
        if (abs(xz.x - reach) < 2200.0) {
            rag = textureSampleLevel(vol_noise, vol_rep, vec3<f32>(q.x / 4800.0, t / 900.0, q.y / 2400.0), clamp(log2(max(foot, 37.5) / 37.5), 0.0, 3.0));
        }
        let front = reach + 1400.0 * (rag.g - 0.45) + 800.0 * (rag.b - 0.45) + 350.0 * (rag.a - 0.45);
        ocean = 1.0 - smoothstep(front - 600.0, front - 100.0, xz.x);
        spatial = max(spatial, ocean);
        // ahead of the bank a thin veil (optical depth about 0.3 to 1 down to the streets)
        // and shreds torn off it
        let thin = (1.0 - smoothstep(front - 100.0, front + 300.0, xz.x)) * (0.4 + 1.2 * rag.b);
        let shred = smoothstep(0.55, 0.8, m.b) * (1.0 - smoothstep(front + 200.0, front + 1100.0, xz.x));
        veil = FS_VEIL_SIGMA * max(thin, shred) * (1.0 - ocean);
    }
    // the rim breaks into patches; where the field has no bank (the sunny lee) none is made
    let ragged = smoothstep(0.14, 0.4, spatial) * (0.55 * (m.b - 0.45) + 0.3 * (big.a - 0.45));
    let cov = smoothstep(0.18, 0.75, spatial + ragged);
    let near = fs_near(q, foot);
    var out: FsTop;
    out.h = mp.y + 30.0 * ocean - 60.0 * skyu.fog2.y + relief + near - (1.0 - cov) * 35.0;
    // a thin rain or drizzle haze is not a fog bank
    // (a clear day's offshore bank has no `cloud3.x`: it is a fog bank all the same)
    out.cov = cov * select(1.0, smoothstep(0.3, 0.7, skyu.cloud3.x / 0.00435), skyu.cloud3.x > 0.0);
    out.base = max(max(mp.x, veil), 0.6 * skyu.cloud3.x * ocean);
    out.crown = clamp(0.5 + relief / 80.0 + near / 30.0, 0.0, 1.0);
    return out;
}

// Wisps in the thin layer under the top: puffs tens of metres across, flatter than wide,
// that drift with the west wind and change. Without them the layer at deck height was one
// flat grey. `d` is the depth under the top, `thin` the layer's own extinction there.
fn fs_wisp(p: vec3<f32>, t: f32, d: f32, thin: f32) -> f32 {
    let band = smoothstep(10.0, 30.0, d) * (1.0 - smoothstep(90.0, 140.0, d)) * smoothstep(0.0005, 0.0012, thin);
    let near = 1.0 - smoothstep(900.0, 2000.0, t);
    if (band * near <= 0.0) {
        return 0.0;
    }
    let time = skyu.eye.w;
    let q = vec3<f32>(p.x + skyu.cloud4.x - 5.0 * time, p.y * 2.4 + 0.3 * time, p.z + skyu.cloud4.y);
    let n = textureSampleLevel(vol_noise, vol_rep, q / 260.0, clamp(log2(max(vol_footprint(t), 4.0) / 4.0), 0.0, 3.0));
    return FS_WISP_SIGMA * band * near * smoothstep(0.5, 0.8, 0.65 * n.b + 0.35 * n.a);
}

// The sun's light as it reaches the top at `h` m: the rig's key carries the look's warm
// grade, which a white bank showed as mustard; drops scatter every colour alike, so the
// bank takes the colour of the beam through the air, at the key's brightness.
fn fs_sun(h: f32, l: vec3<f32>, key: vec3<f32>) -> vec3<f32> {
    if (!(skyu.atmo2.x > 0.5 && skyu.sun_rad.w < 0.5 && l.y > 0.0)) {
        return key;
    }
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let beam = vol_atmo_sun_t(h);
    let y = dot(beam, lw);
    if (y <= 1e-5) {
        return key;
    }
    // (sines of 3 and 7 degrees)
    let high = smoothstep(0.052, 0.122, l.y);
    let white = mix(FS_SUN_WHITE.x, FS_SUN_WHITE.y, high);
    return mix(beam / y, vec3<f32>(1.0), white) * (mix(FS_SUN_SHARE.x, FS_SUN_SHARE.y, high) * dot(key, lw));
}

// The sky over the bank, as it is drawn: mostly the blue overhead, part the paler sky low
// down beside the sun. Under a deck, the deck's own light.
fn fs_sky(l: vec3<f32>) -> vec3<f32> {
    let deck = skyu.amb_top.xyz * vec3<f32>(0.9, 0.99, 1.1);
    if (skyu.atmo2.x <= 0.5) {
        return deck;
    }
    let across = normalize(vec3<f32>(-l.z, 0.25 * length(l.xz) + 0.05, l.x));
    let clear = FS_SKY_SHARE * (0.75 * vol_atmo_sky(vec3<f32>(0.0, 1.0, 0.0)) + 0.25 * vol_atmo_sky(across));
    return mix(clear, deck, smoothstep(0.75, 0.95, skyu.cloud0.z));
}

// The radiance of the bank at the point `s` of its top, seen at `cos_sun` from the light:
// [0] what the sun gives (with the neighbouring billows' shadow), [1] the sky.
fn fs_light(s: vec3<f32>, top: FsTop, foot: f32, cos_sun: f32, l: vec3<f32>, sun_in: vec3<f32>, sky_in: vec3<f32>, dir: vec3<f32>) -> array<vec3<f32>, 2> {
    let e = max(5.0, 1.5 * foot);
    let hx = fs_top(s.xz + vec2<f32>(e, 0.0), foot).h - top.h;
    let hz = fs_top(s.xz + vec2<f32>(0.0, e), foot).h - top.h;
    let n = normalize(vec3<f32>(-hx / e, 1.0, -hz / e));
    let lambert = clamp((dot(n, l) + FS_WRAP) / (1.0 + FS_WRAP), 0.0, 1.0);
    // the billows toward the sun: how far the light runs under their tops
    let flat_len = max(length(l.xz), 1e-4);
    let toward = l.xz / flat_len;
    let rise = l.y / flat_len;
    var tau = 0.0;
    var reach = array<f32, 3>(16.0, 70.0, 260.0);
    for (var k = 0; k < 3; k = k + 1) {
        let d = reach[k];
        let over = fs_top(s.xz + toward * d, max(foot, 0.2 * d)).h - (top.h - 6.0 + d * rise);
        tau = tau + max(over, 0.0) * FS_TOP_SIGMA;
    }
    // light scattered many times reaches farther than the direct beam (three octaves)
    let lit = 0.65 * exp(-tau) + 0.25 * exp(-0.25 * tau) + 0.1 * exp(-0.06 * tau);
    // the creases give less of the scattered light back ("powder")
    let powder = mix(0.7, 1.0, smoothstep(0.0, 0.75, top.crown));
    let shade = mix(1.0, skyu.cloud1.w, clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0));
    let mapped = sky_on(skyu.flags.x, SKY_CLOUD_SHADOWS) && look.key_dir.y > 0.06;
    let up = smoothstep(-0.02, 0.05, l.y) * select(shade, vol_cloud_t(s), mapped);
    // the bright white of the droplets, plus their forward glow toward a low sun
    let sun = sun_in * up * lit * (FS_ALBEDO / 3.14159265 * lambert * powder + 0.12 * sky_cloud_phase(cos_sun, 1.0));
    let sky = sky_in * mix(0.5, 1.0, top.crown) + vol_extra_amb(s, dir);
    return array<vec3<f32>, 2>(sun, sky);
}

fn fs_march(eye: vec3<f32>, dir: vec3<f32>, dist: f32, jit: f32, cos_sun: f32, l: vec3<f32>, key: vec3<f32>) -> FsHit {
    var hit = FsHit(vec3<f32>(0.0), 0.0, 0.0);
    let y_max = fs_mean_top() + 45.0 + FS_RELIEF_M;
    var t = 0.0;
    if (eye.y > y_max) {
        if (dir.y > -1e-4) {
            return hit;
        }
        t = (y_max - eye.y) / dir.y;
    }
    let t_end = min(dist, t + FS_REACH_M);
    // (an eye inside the top starts at its lens: jittered, or the steps showed)
    if (t == 0.0) {
        t = 6.0 * jit;
    }
    var trans = 1.0;
    var t_sum = 0.0;
    var t_above = -1.0;
    var d_above = 0.0;
    var shaded = false;
    // the light is taken where the ray first meets the bank and again as it goes deeper
    // (an eye inside lit the whole view by one point: no billow showed)
    var next_light = 1.0;
    var lights = 0;
    var sun = vec3<f32>(0.0);
    var sky = vec3<f32>(0.0);
    let sun_in = fs_sun(fs_mean_top(), l, key);
    let sky_in = fs_sky(l);
    var ran_out = true;
    for (var i = 0; i < FS_STEPS; i = i + 1) {
        if (t >= t_end || trans < 0.02) {
            ran_out = false;
            break;
        }
        let p = eye + dir * t;
        let foot = vol_footprint(t);
        let top = fs_top(p.xz, foot);
        var d = top.h - p.y;
        // (a ray that only clipped a crest takes its light again from what it meets next)
        if (d < -3.0 && (!shaded || trans > 0.6)) {
            // over the bank: stride by the clearance, longer far off, and never past the
            // surface behind (it may stand inside the bank)
            if ((dir.y >= 0.0 && p.y > y_max) || t >= t_end - 1.5) {
                ran_out = false;
                break;
            }
            shaded = false;
            next_light = 1.0;
            t_above = t;
            d_above = -d;
            t = min(t + max(-d / (max(-dir.y, 0.0) + 0.6), max(3.0, max(2.0 * foot, 0.06 * t))), t_end - 1.0);
            continue;
        }
        if (!shaded && t_above >= 0.0) {
            // first contact: back to where the ray crossed the top, then a jittered step in
            t = mix(t_above, t, clamp(d_above / max(d_above + d, 1e-3), 0.0, 1.0));
            t_above = -1.0;
            t = t + jit * max(3.0, foot);
            continue;
        }
        // ragged edges and wisps
        if (d < 30.0 && foot < 30.0) {
            let q = p + vec3<f32>(skyu.cloud4.x + 2.5 * skyu.eye.w, -0.4 * skyu.eye.w, skyu.cloud4.y);
            d = d + (textureSampleLevel(vol_noise, vol_rep, q / 260.0, clamp(log2(max(foot, 4.0) / 4.0), 0.0, 3.0)).b - 0.45) * 26.0;
        }
        var stride = clamp(max(3.0 + 0.22 * max(d, 0.0), max(1.5 * foot, 0.04 * t)), 3.0, 600.0);
        // (short enough near by to find the wisps)
        if (d > 0.0 && t < 600.0) {
            stride = min(stride, 9.0 + 0.02 * t);
        }
        stride = min(stride, t_end - t);
        let cap = FS_TOP_SIGMA * top.cov * smoothstep(0.0, 14.0, d) * (1.0 - smoothstep(70.0, 130.0, d));
        let sig = max(cap, top.base * smoothstep(0.0, 45.0, d)) + fs_wisp(p, t, d, top.base);
        if (sig > 0.0 && stride > 0.0) {
            if (!shaded || (trans <= next_light && lights < 4 && t < 2500.0)) {
                let lit = fs_light(vec3<f32>(p.x, top.h, p.z), top, foot, cos_sun, l, sun_in, sky_in, dir);
                // (the new point's light eased in, so no ring shows where it is taken)
                let ease = select(1.0, 0.7, shaded);
                sun = mix(sun, lit[0], ease);
                sky = mix(sky, lit[1], ease);
                shaded = true;
                lights = lights + 1;
                next_light = trans * 0.65;
            }
            let a = 1.0 - exp(-sig * stride);
            let rad = sun * exp(-max(d - 10.0, 0.0) * 0.012) + sky * mix(1.0, 0.6, smoothstep(10.0, 100.0, d));
            hit.light = hit.light + trans * a * rad;
            t_sum = t_sum + trans * a * t;
            trans = trans * (1.0 - a);
        }
        t = t + max(stride, 1.0);
    }
    // a grazing ray that used up its steps meets the far bank at its mean top
    if (ran_out && trans > 0.5 && dir.y < -1e-4) {
        let far = max((fs_mean_top() - eye.y) / dir.y, t);
        if (far < t_end) {
            let p = eye + dir * far;
            let foot = vol_footprint(far);
            let top = fs_top(p.xz, foot);
            let lit = fs_light(p, top, foot, cos_sun, l, sun_in, sky_in, dir);
            let a = top.cov;
            hit.light = hit.light + trans * a * (lit[0] + lit[1]);
            t_sum = t_sum + trans * a * far;
            trans = trans * (1.0 - a);
        }
    }
    hit.a = 1.0 - trans;
    hit.t = t_sum / max(hit.a, 1e-4);
    return hit;
}

// (`--dusk-clouds`, `atmo_g.w` bit 128)
// The light on a twilight cloud where the ray meets it, from its own shape: the blue sky
// from above (less under more cloud), the bright low sky toward the set sun from below and
// the side (less behind more cloud), the city from below. `a` is the march's opacity and
// `t` its depth. Returns the light to add (premultiplied) and the opacity with soft, ragged
// edges. One flat least value drew a cut-out of a single purple-brown.
fn dc_shade(eye: vec3<f32>, dir: vec3<f32>, t: f32, a: f32) -> vec4<f32> {
    let p = eye + dir * t;
    let fp = max(vol_footprint(t), 90.0);
    let sig = skyu.cloud1.x * skyu.cloud0.w * CS_DENSITY;
    let flat_len = max(length(skyu.atmo.xz), 1e-4);
    let sh = skyu.atmo.xz / flat_len;
    let low = vec3<f32>(sh.x, -0.45, sh.y) * 0.912;
    let here = cs_coarse_density(p, fp, 1.0);
    let up1 = cs_coarse_density(p + vec3<f32>(0.0, 110.0, 0.0), fp, 1.2);
    let up2 = cs_coarse_density(p + vec3<f32>(0.0, 350.0, 0.0), fp, 1.8);
    let low1 = cs_coarse_density(p + low * 110.0, fp, 1.2);
    let low2 = cs_coarse_density(p + low * 380.0, fp, 1.8);
    let back = cs_coarse_density(p + dir * 160.0, fp, 1.2);
    let tau_up = sig * (up1 * 180.0 + up2 * 300.0);
    let tau_low = sig * (low1 * 180.0 + low2 * 320.0);
    // (two octaves each: light scattered many times reaches farther than the beam)
    let see_up = 0.6 * exp(-tau_up) + 0.4 * exp(-0.15 * tau_up);
    let see_low = 0.7 * exp(-tau_low) + 0.3 * exp(-0.15 * tau_low);
    let above = vol_atmo_sky(vec3<f32>(0.0, 1.0, 0.0));
    let glow = vol_atmo_sky(normalize(vec3<f32>(sh.x, 0.07, sh.y)));
    let flat_dir = max(length(dir.xz), 1e-4);
    let facing = 0.5 + 0.5 * dot(dir.xz / flat_dir, sh);
    let light = above * (0.55 * see_up)
        + glow * (0.4 * see_low * mix(0.35, 1.0, facing))
        + vol_extra_amb(p, dir) * (0.5 * see_low);
    // thin parts let the sky through, torn by a finer noise
    let torn = textureSampleLevel(vol_noise, vol_rep, (p + vec3<f32>(skyu.cloud4.x, 0.0, skyu.cloud4.y)) / 900.0, clamp(log2(max(vol_footprint(t), 14.0) / 14.0), 0.0, 3.0)).b;
    let body = smoothstep(0.0, 0.4, 0.5 * (here + back) + 0.25 * (torn - 0.45));
    let soft = a * mix(0.3, 1.0, body);
    return vec4<f32>(light * soft, soft);
}

// 1 once the sun is down, 0 from about 5 degrees up (and without the switch).
fn dk_weight() -> f32 {
    if ((u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 128u) == 0u || skyu.atmo2.x <= 0.5) {
        return 0.0;
    }
    return 1.0 - smoothstep(-0.02, 0.08, skyu.atmo.y);
}
