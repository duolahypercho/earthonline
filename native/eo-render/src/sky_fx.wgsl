// what is drawn over the lit city before the resolve (appended to
// look_common.wgsl): the street lamps' luminaires (a core at the lamp's own
// luminance and the air light around it, lamp-haze.js), and rain
// (precipitation-field.js: a near set of 6,000 and a far set of 5,000
// world-anchored drops wrapped round the camera, streaks as long as the
// drop falls in the exposure (0.022 s), fall speed 3.5 + 1.9 ln(1 + rate)
// m/s, the live share and strength from the rate, tinted by the fog colour,
// premultiplied blend c a + dst (1 - 0.35 a)).

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var<storage, read> fx_lights: array<FxLight>;
// (`--lit-rain`) the frame's lights, their nearest-first order and count.
@group(0) @binding(3) var<storage, read> fx_frame_lights: array<FxLight>;
@group(0) @binding(4) var<storage, read> fx_light_order: array<u32>;
@group(0) @binding(5) var<storage, read> fx_light_count: array<u32>;

struct FxLight {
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

struct FxOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) extra: vec4<f32>,
};

fn fx_clip(p: vec3<f32>) -> vec4<f32> {
    let c = skyu.vp * vec4<f32>(p, 1.0);
    return vec4<f32>(c.xy + skyu.jitter.xy * c.w, c.z, c.w);
}

fn fx_corner(vi: u32) -> vec2<f32> {
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    return k[vi % 6u];
}

/// Metres one pixel spans at view distance `z`.
fn fx_pixel_m(z: f32) -> f32 {
    return 2.0 * z * skyu.cluster.z * skyu.res.w;
}

// ---- luminaires ----

const FX_LENS_M: f32 = 0.16;
/// (lighting, `--lit-fog`) From this share of the clusters' far depth the
/// lamps' air light comes back as the lit fog's volume ends.
const FX_LIT_FOG_FADE: f32 = 0.8;
/// ... and with the eye this far (the sine of the angle) below a street
/// luminaire's plane the volume draws all of its glow toward the eye.
const FX_LIT_FOG_BELOW_SIN: f32 = 0.0872;
/// The JS lamp practical's virtual source lift over the head, in head heights
/// (`lampPracticals.sourceLiftMH`): its intensity carries the pool gain
/// (1 + lift)^2 that keeps the nadir as an unlifted source's.
const FX_JS_SOURCE_LIFT_MH: f32 = 0.57;

/// A street lamp's luminaire and the intensity its lens shows: a fallback
/// lamp (kind 0) is its own luminaire; a props lamp's (kind 3) source stands
/// `size` m over the head, with the pool gain taken back off.
fn fx_luminaire(l: FxLight) -> vec4<f32> {
    if (l.kind == 3u && l.size > 0.0) {
        let g = 1.0 + FX_JS_SOURCE_LIFT_MH;
        return vec4<f32>(l.pos - vec3<f32>(0.0, l.size, 0.0), l.intensity / (g * g));
    }
    return vec4<f32>(l.pos, l.intensity);
}

/// (`--night-photometry`; sky_lights.wgsl `lt_emit`) a street luminaire's
/// intensity toward the eye over its nadir's, carried in its record's fraction
/// (1: as before, a globe or a landmark's lamp, or the switch off).
fn fx_eye_share(l: FxLight) -> f32 {
    if (!SF_NIGHT_PHOTOMETRY) {
        return 1.0;
    }
    return 1.0 - fract(l.pad);
}

@vertex
fn sprite_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FxOut {
    var out: FxOut;
    var l = fx_lights[ii];
    // a flashing obstruction lamp (FAA L-864: 30 a minute): its phase in `dir.x`
    let beacon = l.kind == 2u && l.dir.x > 0.0; // 2.0: a steady one
    if (beacon && l.dir.x < 1.5) {
        // lit 0.15 s of each 2 s
        l.intensity = l.intensity * step(fract(skyu.wet.w / 2.0 + l.dir.x), 0.075);
    }
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    // a point light (kind 2: the bridges' aviation and necklace
    // lights) shows its source too, with no pool decal.
    if ((l.kind != 0u && l.kind != 2u && l.kind != 3u) || !sky_on(skyu.flags.x, SKY_SPRITES) || (l.kind == 2u && l.dir.y > 0.5)) {
        return out;
    }
    let lum = fx_luminaire(l);
    let head = lum.xyz;
    let rel = head - skyu.eye.xyz;
    let z = dot(rel, skyu.cam_fwd.xyz);
    if (z < 0.5) {
        return out;
    }
    if (vi >= 6u) {
        // The pool decal under a far lamp (not shaded by the clusters there):
        // a horizontal quad on the street, lit in the fragment as the lamp
        // lights an albedo-0.2 ground (`size` is the head's height; for a
        // props lamp the source's lift, the head 1 / sourceLiftMH of it).
        if ((u32(l.pad) & 1u) == 1u || l.kind == 2u) { // no pool under a point light
            return out;
        }
        let k3 = l.kind == 3u;
        let h = select(max(l.size, 3.0), max(l.size / FX_JS_SOURCE_LIFT_MH, 3.0), k3);
        let hs = select(h, h + l.size, k3);
        let reach = h * 2.4;
        let c = fx_corner(vi);
        let pool_y = l.pos.y - hs + 0.25;
        // A downward-facing horizontal road pool decal cannot be seen from below its plane:
        // culling pools above the eye eliminates overhanging 48 m-wide Bay Bridge deck discs
        // floating in mid-air on both sides of the tower pier (`06a_night_skyline`).
        if (SF_AAA_AERIAL && pool_y > skyu.eye.y + 0.5) {
            return out;
        }
        let p = vec3<f32>(head.x + c.x * reach, pool_y, head.z + c.y * reach);
        out.clip = fx_clip(p);
        out.uv = c * reach;
        out.color = vec4<f32>(l.color * l.intensity, hs);
        out.extra = vec4<f32>(-1.0, l.cos_outer, l.cos_inner, select(0.0, 1.0, k3));
        return out;
    }
// sf:LAMP_OWNERSHIP+
    // (`--lamp-ownership`) bit 3: the far city's sprite draws this lamp's lens
    // (sky_lights.wgsl `lt_far_lens`), so the lens and its air light are left
    // out here; the pool decal above stays.
    if ((u32(l.pad) & 8u) != 0u) {
        return out;
    }
// sf:end
    // The core never under 1.5 px (its energy kept), the halo a few metres.
    let px = fx_pixel_m(z);
    var core = max(FX_LENS_M, 1.5 * px);
    if (SF_LUMINAIRES && (u32(l.pad) & 4u) != 0u) {
        // (`--luminaires`) a lantern drawn with its panes lit: the core is its lamp seen
        // through the clear glass (`LUM_LANTERN_LAMP_M`), its energy kept, the frame round it seen
        core = max(LUM_LANTERN_LAMP_M, 1.5 * px);
    }
    let vc_rain_h = select(0.0, smoothstep(0.5, 18.0, skyu.wet.z), sky_vol_clouds_on(skyu.cirrus));
    let halo = (0.72 + 1.35 * (skyu.bloom_w2.w - 1.0)) * (1.0 + 0.22 * vc_rain_h) * max(1.0, core / FX_LENS_M);
    // (an obstruction lamp is its own point: no halo, no air light round it)
    let size = max(core, select(halo, core, beacon));
    let c = fx_corner(vi);
    let p = head + (skyu.cam_right.xyz * c.x + skyu.cam_up.xyz * c.y) * size;
    out.clip = fx_clip(p);
    // Pull the quad toward the camera so the pole-less luminaire is not cut
    // by the facade it hangs in front of (depth only).
    let pull = fx_clip(p - normalize(rel) * min(size, 2.0));
    out.clip.z = pull.z / pull.w * out.clip.w;
    out.uv = c * size;
    // Luminance of the lens: the intensity over its projected area (`--night-photometry`: toward the eye).
    let eye = fx_eye_share(l);
    // (`--luminaires`: over a fixture drawn with its glass lit, the core is the lamp seen
    // through its clear panes or the glare of its lens, props_draw.wgsl `pr_lamp_glass`)
    var lens = lum.w * eye / (FX_LENS_M * FX_LENS_M * 3.14159) * (FX_LENS_M / core) * (FX_LENS_M / core);
    // (`--lamp-optics`, natural_sky.rs `lamp_level`) the lens compressed past a few bloom
    // thresholds, so it keeps its colour and far lamps draw dimmer
    let optics = skyu.lamps.x;
    if (optics > 0.0) {
        let level = lk_luma(l.color) * lens / max(skyu.bloom.x, 1e-20);
        if (level > 1.2) {
            lens = lens * mix(1.0, 1.2 * pow(level / 1.2, 0.2) / level, optics);
        }
    }
    out.color = vec4<f32>(l.color * lens, core);
    // z: (lighting, `--lit-fog`) the share of the lamp's air light the lit fog's
    // volume already draws, not added twice: within the clusters' far depth, and
    // for a street luminaire (kinds 0, 3: nothing above its horizontal plane) only
    // with the eye below it (from above, the volume holds no glow toward the eye);
    // a point light's glow every way.
    var fogged = 0.0;
    if (lk_lx_on(LX_BIT_LIT_FOG)) {
        let below = select(smoothstep(0.0, FX_LIT_FOG_BELOW_SIN, (head.y - skyu.eye.y) / max(length(rel), 1e-3)), 1.0, l.kind == 2u);
        fogged = below * (1.0 - smoothstep(FX_LIT_FOG_FADE * skyu.cluster.y, skyu.cluster.y, z));
    }
    // (`--night-photometry`; eo-sky `night_photometry::far_air_light_share`) past the distance
    // where the halo stops shrinking on screen, its air light keeps single scattering's
    // 1 / distance at a fixed angle (the far lamps down a long street no longer sum to a wedge).
    var air = lum.w;
    if (SF_NIGHT_PHOTOMETRY && look.fog.z > 0.0) {
        air = air * eye * FX_LENS_M / core;
    }
    out.extra = vec4<f32>(select(halo, core, beacon), select(air, 0.0, beacon), fogged, optics);
    return out;
}

@fragment
fn sprite_fs(in: FxOut) -> @location(0) vec4<f32> {
    let r = length(in.uv);
    if (in.extra.x < 0.0) {
        // Pool decal: E = I shape cos / d^2 within the cutoff, x 0.2 / pi; the
        // shape the batwing (1 + 1.5 sin^2) of a fallback luminaire, flat in
        // the JS practical's cone (extra.w 1).
        let h = in.color.w;
        let d2 = h * h + r * r;
        let ct = h / sqrt(d2);
        var shape = select(1.0 + 1.5 * (1.0 - ct * ct), 1.0, in.extra.w > 0.5) * smoothstep(in.extra.y, in.extra.z, ct);
        if (SF_NIGHT_LIGHT && in.extra.w < 0.5) {
            shape = fx_nl_pool_shape(ct); // (`--night-light`) the far pool as the near lamps' (sky_light.wgsl: the night-light cobra head)
        }
        return vec4<f32>(in.color.rgb * shape * ct / d2 * (0.2 / 3.14159), 0.0);
    }
    let core = in.color.w;
    var c = 1.0 - smoothstep(core * 0.6, core, r);
    if (SF_NIGHT_LIGHT) {
        // (`--night-light`) the lens a soft core (a Gaussian of sigma core / 2) with the
        // disc's energy (its integral 0.648 pi core^2 over the Gaussian's 0.5 pi core^2)
        c = FX_NL_CORE_NORM * exp(-2.0 * r * r / (core * core));
    }
    // Air light round the lamp: forward scattering in the haze, stronger in
    // fog and rain (lamp-haze.js weather gains), falling off as 1/r^2.
    let halo = in.extra.x;
    let vc_rain_h = select(0.0, smoothstep(0.5, 18.0, skyu.wet.z), sky_vol_clouds_on(skyu.cirrus));
    let a = skyu.bloom_w2.w * (1.0 + 0.30 * vc_rain_h) * 0.0010 * in.extra.y / (1.0 + (r * r) / (0.025 * halo * halo)) * (1.0 - smoothstep(0.45 * halo, halo, r)) * (1.0 - in.extra.z);
    // (`--lamp-optics`) a smaller core and a soft glow of its own colour round it
    var spread = c;
    if (in.extra.w > 0.0) {
        let tight = exp(-3.2 * r * r / (core * core));
        let glow = 0.07 * exp(-r * r / (6.0 * core * core));
        spread = mix(c, 1.5 * tight + glow, in.extra.w);
    }
    // nothing reaches the quad's edge (half size `edge`): the lens's soft glow is bright enough
    // beside a lamp to draw the square round it
    let edge = max(core, halo);
    let inside = 1.0 - smoothstep(0.6 * edge, edge, r);
    let lum = (in.color.rgb * spread + in.color.rgb / max(lk_luma(in.color.rgb), 1e-6) * a) * inside;
    return vec4<f32>(lum, 0.0);
}

// ---- (`--look cinematic`, stage L1) the lamp glare ----
//
// A lens's starburst and a faint halo round the brightest point lights: the
// street lamps (kinds 0, 3), the bridges' point lights (2) and the headlamps
// (1) whose beam faces the eye. Its own pipeline (sky.rs `glare_pipe`, made
// only with SF_CINEMATIC compiled in, drawn only under the look with the
// bloom on); the luminaire sprites above are untouched. A light's glare
// grows with how many threshold-bright pixels its light is worth on the
// sensor: its intensity toward the eye over a pixel's area at its distance
// and the bloom's threshold (which carries the exposure): none under 2^ev0,
// the longest rays from 2^(ev0 + range) (eo-look `cinematic::grade::CINE_GLARE_*`,
// sky.rs `glare_params` in `bloom_w`, the rays' angle in `bloom.z`). The rays
// and the halo carry a fixed share of that light (held at the full-length
// light, so a near lamp's rays do not burn to white): a deterministic
// pattern fixed to the frame, as a lens's blades are; no ghosts.

/// The halo's share of the glare's light and its width (a share of the rays' length).
const FX_GLARE_HALO_SHARE: f32 = 0.5;
const FX_GLARE_HALO_SIGMA: f32 = 0.12;
/// The rays' half-width across (px).
const FX_GLARE_RAY_PX: f32 = 1.2;

// ---- (`--night-light`, the night-light track; compiled out without it: SF_NIGHT_LIGHT is a
// const of the look's common source, eo-render look.rs `ShaderFeatures::night_light`) ----
// The glare as an eye or a clean lens spreads a point light, with no blades: a small soft
// core and a faint, wide halo (the stray light's point spread falls smoothly with angle,
// CIE 135/1:1999 disability glare; INFERRED here as two Gaussians), sized by the light's
// worth in threshold-bright pixels as the rays were (`len`: the frame's height over 1080 x
// `CINE_GLARE_LENGTH_PX` at full strength, so the same on every output size) and carrying
// the rays' and halo's light (their integral 1: the same energy as before). The far pools'
// decals take the near lamps' pool shape (sky_light.wgsl: the night-light cobra head, a round one).
/// The core's sigma as a share of the glare's length, and its least (a share of the
/// full-strength length: 0.84 px at 1080 lines).
const FX_NL_GLARE_CORE: f32 = 0.03;
const FX_NL_GLARE_CORE_MIN: f32 = 0.012;
/// The halo's sigma as a share of the glare's length.
const FX_NL_GLARE_HALO: f32 = 0.2;
/// The core's share of the glare's light (the halo has the rest).
const FX_NL_GLARE_CORE_SHARE: f32 = 0.4;
/// The disc lens's integral (0.648 pi core^2: flat to 0.6 core, a smoothstep to core) over
/// the soft core's (a Gaussian of sigma core / 2: 0.5 pi core^2).
const FX_NL_CORE_NORM: f32 = 1.296;
/// The pool's gain and roll-offs (eo-sky `cine_lamps::NL_COBRA_*`, sky_light.wgsl: its cobra constants).
const FX_NL_COBRA_GAIN: f32 = 1.0;
const FX_NL_COBRA_ALONG_COS: vec2<f32> = vec2<f32>(0.6427876, 0.1736482);
const FX_NL_COBRA_ACROSS_COS: vec2<f32> = vec2<f32>(0.7660444, 0.3090170);

/// (`--night-light`) The glare's radiance at `r` px from the light per unit of its light
/// (a 2-D density over pixels, integral 1), `len` px its length.
fn fx_nl_glare(r: f32, len: f32) -> f32 {
    let sc = max(FX_NL_GLARE_CORE * len, FX_NL_GLARE_CORE_MIN * skyu.bloom_w.y);
    let sh = max(FX_NL_GLARE_HALO * len, 2.0 * sc);
    let r2 = r * r;
    let core = FX_NL_GLARE_CORE_SHARE / (6.2831853 * sc * sc) * exp(-0.5 * r2 / (sc * sc));
    let halo = (1.0 - FX_NL_GLARE_CORE_SHARE) / (6.2831853 * sh * sh) * exp(-0.5 * r2 / (sh * sh));
    return core + halo;
}

/// (`--night-light`) A round head's pool shape at `ct` (cosine from the nadir; eo-sky `nl_cobra_shape(ct, 0.5)`).
fn fx_nl_pool_shape(ct: f32) -> f32 {
    let lo = mix(FX_NL_COBRA_ACROSS_COS.x, FX_NL_COBRA_ALONG_COS.x, 0.5);
    let hi = mix(FX_NL_COBRA_ACROSS_COS.y, FX_NL_COBRA_ALONG_COS.y, 0.5);
    return (1.0 + FX_NL_COBRA_GAIN * max(1.0 - ct * ct, 0.0) * 0.5) * smoothstep(hi, lo, ct);
}

@vertex
fn glare_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FxOut {
    var out: FxOut;
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    let l = fx_lights[ii];
    if (!SF_CINEMATIC || skyu.bloom_w.w >= 0.0 || vi >= 6u || l.kind > 3u || !sky_on(skyu.flags.x, SKY_SPRITES)) {
        return out;
    }
    var head = l.pos;
    var inten = l.intensity;
    if (l.kind != 1u) {
        let lum = fx_luminaire(l);
        head = lum.xyz;
        inten = lum.w * fx_eye_share(l); // (`--night-photometry`: toward the eye)
    }
    let rel = head - skyu.eye.xyz;
    let z = dot(rel, skyu.cam_fwd.xyz);
    if (z < 0.5) {
        return out;
    }
    if (l.kind == 1u) {
        // a headlamp only from within its beam.
        inten = inten * smoothstep(l.cos_outer, l.cos_inner, dot(l.dir, -normalize(rel)));
        if (TRUE_SOURCES) {
            inten = l.intensity * sf_head_lamp_shape(-normalize(rel), l.dir); // (head_lamp.rs)
        }
    }
    let px = fx_pixel_m(z);
    let th = max(skyu.bloom.x, 1e-20);
    // the light on the sensor in threshold-bright pixels (log2), and the glare's size.
    let ev = log2(max(inten / (px * px * th), 1e-30));
    let range = -skyu.bloom_w.w;
    let g = clamp((ev - skyu.bloom_w.z) / range, 0.0, 1.0);
    if (g <= 0.0) {
        return out;
    }
    let len_px = max(skyu.bloom_w.y * g, 2.0);
    let size = len_px * px;
    let c = fx_corner(vi);
    let p = head + (skyu.cam_right.xyz * c.x + skyu.cam_up.xyz * c.y) * size;
    out.clip = fx_clip(p);
    let pull = fx_clip(p - normalize(rel) * min(size, 2.0));
    out.clip.z = pull.z / pull.w * out.clip.w;
    out.uv = c * len_px;
    // the light's sum over the sensor's pixels (radiance x pixels), held at the full length's.
    let e = min(inten / (px * px), exp2(skyu.bloom_w.z + range) * th) * skyu.bloom_w.x;
    out.color = vec4<f32>(l.color * e, len_px);
    // the rays' norm (6 half rays of (1 - r/L)^2 along, a triangle of 2 x FX_GLARE_RAY_PX across:
    // 2 L FX_GLARE_RAY_PX in all) and the halo's (a Gaussian of sigma FX_GLARE_HALO_SIGMA L).
    let sg = FX_GLARE_HALO_SIGMA * len_px;
    out.extra = vec4<f32>(cos(skyu.bloom.z), sin(skyu.bloom.z), (1.0 - FX_GLARE_HALO_SHARE) / (2.0 * len_px * FX_GLARE_RAY_PX), FX_GLARE_HALO_SHARE / (6.2831853 * sg * sg));
    return out;
}

@fragment
fn glare_fs(in: FxOut) -> @location(0) vec4<f32> {
    let len = in.color.w;
    let p = in.uv;
    let r = length(p);
    if (r >= len) {
        return vec4<f32>(0.0);
    }
    if (SF_NIGHT_LIGHT) {
        return vec4<f32>(in.color.rgb * fx_nl_glare(r, len) * (1.0 - smoothstep(0.7 * len, len, r)), 0.0); // (`--night-light`) a soft core and a faint halo, no rays
    }
    var rays = 0.0;
    for (var k = 0; k < 3; k = k + 1) {
        // three lines, 60 deg apart, from the blades' angle.
        let a = f32(k) * 1.0471976;
        let ca = cos(a);
        let sa = sin(a);
        let dir = vec2<f32>(in.extra.x * ca - in.extra.y * sa, in.extra.y * ca + in.extra.x * sa);
        let along = abs(dot(p, dir));
        let across = abs(dot(p, vec2<f32>(-dir.y, dir.x)));
        let fall = 1.0 - along / len;
        rays = rays + max(1.0 - across / FX_GLARE_RAY_PX, 0.0) * fall * fall;
    }
    let sg = FX_GLARE_HALO_SIGMA * len;
    let halo = exp(-r * r / (2.0 * sg * sg));
    return vec4<f32>(in.color.rgb * (rays * in.extra.z + halo * in.extra.w), 0.0);
}

// ---- the waterside luminaires in the sea ----
//
// Each lamp by the water (its record's pad >= 2, marked from the shore field
// when the lamps are placed) seen in the sea as wind-roughened water shows
// it: the "glitter path" (Cox & Munk 1954, the sun's glitter by the same
// facet statistics), here as the Cook-Torrance specular of a point source on
// the mean sea plane with Beckmann facets of the water slice's mean square
// slope (eo-water's reference wind), the Fresnel of water (Schlick, F0 0.02)
// and Smith masking (Walter et al. 2007). The strip drawn is where a facet
// within FX_GLITTER_K sigma of level reflects the lamp, along the eye-lamp
// line; the sea's depth test keeps it off land, piers and hulls. Lamps off
// screen are not seen in it (the gather keeps the ones in the frame).

const FX_GLITTER_K: f32 = 3.0;
// the slope variance the lamps' columns are drawn with: the sea's
// reference wind plus the metre-scale chop it leaves out (4 x), so a
// waterfront lamp a kilometre off throws its column most of the way to the eye.
const FX_GLITTER_MSS: f32 = SKY_SEA_MSS * 4.0;
// (`--long-reflections`) the sea's slope spread (rms) the columns are drawn
// with, along the sight line and across it. Along: Cox and Munk 1954's total
// mean square slope 0.003 + 0.00512 U at 5 m/s is 0.029, 0.12 an axis; it sets
// a column's length. Across: INFERRED, the calmer harbour water the night
// photographs show, whose columns stay thin; it sets their width.
const FX_STREAK_SLOPE: vec2<f32> = vec2<f32>(0.12, 0.05);
// (`--wind-slopes`) the wind's rms slopes along and across itself (xy) and
// its direction (zw), from the column lists' heads; zero: the set pair
var<private> fx_wind_spread: vec4<f32>;

// the spread along and across the sight line `line` (long_reflections.rs `slopes`)
fn fx_slope(line: vec2<f32>) -> vec2<f32> {
    if (fx_wind_spread.x <= 0.0) {
        return FX_STREAK_SLOPE;
    }
    let co = dot(line, fx_wind_spread.zw);
    let c2 = co * co;
    let si2 = max(1.0 - c2, 0.0);
    let u2 = fx_wind_spread.x * fx_wind_spread.x;
    let a2 = fx_wind_spread.y * fx_wind_spread.y;
    return sqrt(vec2<f32>(u2 * c2 + a2 * si2, u2 * si2 + a2 * c2));
}
// a tower's red beacon flashes 20 to 40 times a minute (FAA L-864): its share
// over a long look. A full-cutoff street lantern's share level with itself
// (INFERRED, a tenth of the peak).
const FX_BEACON_SHARE: f32 = 0.15;
const FX_LANTERN_SPILL: f32 = 0.1;

/// The in-plane facet tilt (rad) the reflection of a lamp `hl` m over the sea
/// and `dist` m away needs at `x` m from under an eye `he` m over the sea.
fn fx_tilt(x: f32, dist: f32, he: f32, hl: f32) -> f32 {
    return 0.5 * (atan2(hl, max(dist - x, 1e-3)) - atan2(he, max(x, 1e-3)));
}

/// Where along the eye-lamp line the tilt reaches `k` (it grows with x).
fn fx_tilt_at(k: f32, dist: f32, he: f32, hl: f32) -> f32 {
    var lo = 0.0;
    var hi = dist;
    for (var i = 0; i < 16; i = i + 1) {
        let m = 0.5 * (lo + hi);
        if (fx_tilt(m, dist, he, hl) < k) {
            lo = m;
        } else {
            hi = m;
        }
    }
    return 0.5 * (lo + hi);
}

/// The specular radiance of the lamp (`ci` = colour x intensity, at `lp`) at
/// a point `s` of the mean sea seen from the eye.
fn fx_glitter(s: vec3<f32>, lp: vec3<f32>, ci: vec3<f32>) -> vec3<f32> {
    let ve = skyu.eye.xyz - s;
    let v = normalize(ve);
    let lv = lp - s;
    let d2 = max(dot(lv, lv), 1.0);
    let l = lv * inverseSqrt(d2);
    let h = normalize(v + l);
    let c2 = max(h.y * h.y, 1e-4);
    let m2 = FX_GLITTER_MSS;
    var dist_d = exp(-(1.0 - c2) / (c2 * m2)) / (3.14159265 * m2 * c2 * c2);
    if (SF_LONG_REFLECTIONS && skyu.more.y > 0.0) {
        // Beckmann with the two spreads: the facet's slope is -h.xz / h.y
        let along = normalize(lp.xz - skyu.eye.xz + vec2<f32>(1e-4, 0.0));
        let slope = h.xz / max(h.y, 1e-2);
        let sd = fx_slope(along);
        let a = dot(slope, along) / sd.x;
        let b = dot(slope, vec2<f32>(-along.y, along.x)) / sd.y;
        dist_d = exp(-0.5 * (a * a + b * b)) / (6.2831853 * sd.x * sd.y * c2 * c2);
    }
    let f = 0.02 + 0.98 * pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0);
    let nv = max(v.y, 1e-3);
    let nl = max(l.y, 1e-3);
    // masking by the same slopes the lobe uses
    var mg = m2;
    if (SF_LONG_REFLECTIONS && skyu.more.y > 0.0) {
        let ms = fx_slope(vec2<f32>(1.0, 0.0));
        mg = dot(ms, ms);
    }
    let g = fx_smith_beckmann(nv, mg) * fx_smith_beckmann(nl, mg);
    return ci * (f * dist_d * g / (4.0 * nv * d2));
}

/// Smith masking of Beckmann facets of mean square slope `m2` at cos `c`
/// from the normal (Walter et al. 2007's rational fit; it holds at the
/// grazing angles a sea is seen at, where the Schlick form falls short).
fn fx_smith_beckmann(c: f32, m2: f32) -> f32 {
    let a = c / (sqrt(m2) * sqrt(max(1.0 - c * c, 1e-8)));
    if (a >= 1.6) {
        return 1.0;
    }
    return (3.535 * a + 2.181 * a * a) / (1.0 + 2.276 * a + 2.577 * a * a);
}

@vertex
fn glitter_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FxOut {
    var out: FxOut;
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    let l = fx_lights[ii];
    // (`--long-reflections`) the bridges' necklace and aviation lights (kind 2) too
    let long_on = SF_LONG_REFLECTIONS && skyu.more.y > 0.0;
    let bridge = long_on && l.kind == 2u;
    if (vi >= 6u || (l.kind != 0u && l.kind != 3u && !bridge) || (u32(l.pad) & 2u) == 0u || !sky_on(skyu.flags.x, SKY_SPRITES)) { // (bit 1: by the water; bit 2 `--luminaires`)
        return out;
    }
    // The lens, as the luminaire sprite draws it.
    let lum = fx_luminaire(l);
    let lp = lum.xyz;
    let eye = skyu.eye.xyz;
    let he = eye.y - SKY_SEA_Y;
    let hl = lp.y - SKY_SEA_Y;
    let dxz = lp.xz - eye.xz;
    let dist = length(dxz);
    if (he < 0.3 || hl < 0.5 || dist < 2.0) {
        return out;
    }
    let sigma = sqrt(0.5 * FX_GLITTER_MSS);
    let k = atan(FX_GLITTER_K * sigma);
    let x0 = fx_tilt_at(-k, dist, he, hl);
    let x1 = fx_tilt_at(k, dist, he, hl);
    let dir = dxz / dist;
    // (sea r3: a lamp high over the water near the eye lights a broad patch, not
    // a column: its glitter fades as its strip widens past 12 m)
    let wide = FX_GLITTER_K * sqrt(0.5 * FX_GLITTER_MSS) * max(he, hl) + 0.5;
    // (and 3 x for the column: a lamp is the brightest thing on a night sea and its
    // broken column reaches the eye in every photograph of a waterfront)
    var ci = l.color * lum.w * min(1.0, 144.0 / (wide * wide)) * 3.0;
    let high = smoothstep(12.0, 20.0, hl);
    var far_gain = mix(1.0, clamp(dist * dist / 22500.0, 1.0, 30.0), 1.0 - high);
    if (long_on) {
        // the lamp's strength toward its mirror point on the water: a street
        // lantern (kinds 0, 3) throws little above 70 degrees from straight
        // down; a necklace or beacon point lamp (kind 2) shines all ways
        var toward = 1.0;
        if (l.kind != 2u) {
            let cos_nadir = (he + hl) / length(vec2<f32>(dist, he + hl));
            toward = max(smoothstep(0.03, 0.34, cos_nadir), FX_LANTERN_SPILL);
        }
        if (l.kind == 2u && l.color.r > 3.0 * max(l.color.g, l.color.b)) {
            toward = FX_BEACON_SHARE;
        }
        // the lamp's own intensity (`water_streaks` 100), no lift with range
        ci = l.color * lum.w * toward * skyu.more.y;
        far_gain = 1.0;
    }
    let ci_far = ci * far_gain;
    // Too faint to see at the frame's exposure: not drawn.
    let xs = fx_tilt_at(0.0, dist, he, hl);
    let peak = fx_glitter(vec3<f32>(eye.x + dir.x * xs, SKY_SEA_Y, eye.z + dir.y * xs), lp, ci_far);
    // (`--long-reflections`) many faint columns add to a band: cut later
    if (lk_luma(peak) * look.key.w < select(1e-3, 2.5e-4, long_on)) {
        return out;
    }
    // Across: the cross slope reaches k sigma within k sigma x max(he, hl) of the line.
    var w = FX_GLITTER_K * sigma * max(he, hl) + 0.5;
    if (long_on) {
        w = FX_GLITTER_K * FX_STREAK_SLOPE.y * 2.0 * max(he, hl) + 1.0;
    }
    let side = vec2<f32>(-dir.y, dir.x);
    let c = fx_corner(vi);
    let x = mix(x0, x1, c.y * 0.5 + 0.5);
    let q = eye.xz + dir * x + side * (c.x * w);
    // 5 cm over the sea, so the flat sea quad (`--no-water`) does not hide it.
    out.clip = fx_clip(vec3<f32>(q.x, SKY_SEA_Y + 0.05, q.y));
    out.uv = q;
    out.color = vec4<f32>(ci_far, 0.0);
    out.extra = vec4<f32>(lp, 0.0);
    return out;
}

fn fx_wave_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    // an integer hash: fract(sin(x) 43758) loses all its precision at world
    // cell numbers (thousands), which drew blocks and stair steps
    let c = vec2<i32>(i);
    let cx = vec4<u32>(vec4<i32>(c.x, c.x + 1, c.x, c.x + 1));
    let cy = vec4<u32>(vec4<i32>(c.y, c.y, c.y + 1, c.y + 1));
    var x = cx * 1664525u + vec4<u32>(1013904223u);
    var y = cy * 1664525u + vec4<u32>(1013904223u);
    x = x + y * 1664525u;
    y = y + x * 1664525u;
    x = x ^ (x >> vec4<u32>(16u));
    x = x + (y ^ (y >> vec4<u32>(16u))) * 1664525u;
    x = x ^ (x >> vec4<u32>(16u));
    let r = vec4<f32>(x >> vec4<u32>(8u)) / 16777216.0;
    return mix(mix(r.x, r.y, u.x), mix(r.z, r.w, u.x), u.y);
}

@fragment
fn glitter_fs(in: FxOut) -> @location(0) vec4<f32> {
    let fp_g = max(length(dpdx(in.uv)), length(dpdy(in.uv)));
    let s = vec3<f32>(in.uv.x, SKY_SEA_Y, in.uv.y);
    var lum = fx_glitter(s, in.extra.xyz, in.color.rgb);
    // the column is broken by the waves into dashes across the line
    // of sight (the crests that face the lamp, 1-3 m apart, wandering), with
    // the same mean, and fades out toward the strip's sides instead of ending
    // on its edge. No per-pixel sparkle: it read as confetti.
    let lp = in.extra.xyz;
    let ex = skyu.eye.xz;
    let dir = normalize(lp.xz - ex + vec2<f32>(1e-4, 0.0));
    let rel = in.uv - ex;
    let along = dot(rel, dir);
    let across = abs(dot(rel, vec2<f32>(-dir.y, dir.x)));
    let w = FX_GLITTER_K * sqrt(0.5 * FX_GLITTER_MSS) * max(skyu.eye.y - SKY_SEA_Y, lp.y - SKY_SEA_Y) + 0.5;
    var dash: f32;
    if (SF_AAA_AERIAL) {
        // Nyquist-faded domain-warped world-space wave phases (no `abs(across)` bilateral mirror,
        // no `along * sin(...)` phase chirp, and bounded 1.4 m low-freq warp + 3rd angled crest
        // to eliminate straight diamond-grid regularity on night Bay glitter).
        let k_hi = 1.0 - smoothstep(0.45, 1.8, fp_g);
        let k_lo = 1.0 - smoothstep(1.8, 6.5, fp_g);
        let wp = in.uv + vec2<f32>(
            sin(in.uv.y * 0.13 + in.uv.x * 0.07),
            cos(in.uv.x * 0.11 - in.uv.y * 0.09),
        ) * 1.4;
        let w_rip = (0.34 * sin(dot(wp, vec2<f32>(1.15, 0.42)) + skyu.wet.w * 1.4)
            + 0.27 * sin(dot(wp, vec2<f32>(-0.78, 1.05)) - skyu.wet.w * 1.1)
            + 0.22 * sin(dot(wp, vec2<f32>(0.37, -1.21)) + skyu.wet.w * 0.92)) * k_hi
            + (0.22 * sin(dot(wp, vec2<f32>(0.24, -0.31)) + skyu.wet.w * 0.65)
            + 0.16 * sin(dot(wp, vec2<f32>(-0.29, -0.17)) - skyu.wet.w * 0.48)) * k_lo;
        dash = clamp(1.0 + 0.58 * w_rip, 0.35, 1.65);
    } else {
        let wob = sin(across * 0.9 + along * 0.13) * 1.3 + sin(across * 2.3 - along * 0.07) * 0.6;
        dash = mix(0.3, 1.7, smoothstep(-0.2, 0.6, sin(along * (2.6 + 0.8 * sin(along * 0.05 + across * 0.4)) + wob + skyu.wet.w * 1.7)));
    }
    lum = lum * dash * (1.0 - smoothstep(0.35, 1.0, across / w));
    if (SF_LONG_REFLECTIONS && skyu.more.y > 0.0) {
        // the ripples cut it into short level dashes, a couple of rows each, and
        // no two lamps' columns are alike in strength
        let seed = fract(sin(dot(floor(lp.xz), vec2<f32>(12.9898, 78.233))) * 43758.5453);
        // The waves are one set for every lamp, so columns break together: a
        // soft ripple in the sea's own places (along the sight line and, far
        // wider, across it), moving at a wave's pace. Mean 1, never dark: a
        // screen pattern, or a deep near-eye sparkle, drew flat dashes and
        // flickered. INFERRED: depth and sizes from night photographs.
        let from_eye = in.uv - skyu.eye.xz;
        let ahead = normalize(skyu.cam_fwd.xz + vec2<f32>(1e-5, 0.0));
        let q = vec2<f32>(dot(from_eye, vec2<f32>(-ahead.y, ahead.x)) / 3.0, dot(from_eye, ahead) / 1.6 - skyu.wet.w * 0.8);
        let still = 1.0 - smoothstep(0.6, 2.5, fp_g);
        lum *= mix(1.0, 0.45 + 1.1 * fx_wave_noise(q), still) * mix(0.7, 1.3, seed);
    }
    // The range fog on the way to the eye, as the water draws its own.
    let vd = dot(s - skyu.eye.xyz, skyu.cam_fwd.xyz) * sky_path_density(s.y - skyu.eye.y);
    lum = lum * (1.0 - lk_smooth(look.fog.x, look.fog.y, vd));
    return vec4<f32>(lum, 0.0);
}

// ---- (`--long-reflections`) every far lamp's column ----
//
// One strip a lamp of the whole far set (hlod_lights.rs: the city's static
// lamps and `--far-shore-lights`'), placed from where the lamp stands, so a
// lamp off the screen, behind a pier's edge or past the gather's reach has
// its column too, and nothing is read from the screen. Across its line the
// column is a Gaussian of the wave slopes' own width, never under the pixel's
// (its light over the line kept), so it neither shimmers nor depends on the
// frame's size. No term changes with the frame.

struct FarRec {
    pos: vec3<f32>,
    candela: f32,
    color: vec3<f32>,
    pad: f32,
};

@group(0) @binding(6) var<storage, read> fx_far: array<FarRec>;

// (`--long-reflections`) the columns by wedge of azimuth about the eye
// (water_columns.rs): records 0..FX_WEDGES are the wedges' heads (pos.x the
// reach, pos.y the count; color.xy, candela, pad the wind's spread), then FX_SLOTS records a wedge: up to FX_SLOTS - 1
// lamps of their own and one (pad > 2.5) for the rest of the wedge's.
const FX_WEDGES: u32 = 1024u;
const FX_SLOTS: u32 = 17u;

// one sigma of a column's half width (rad): the slopes across the view turn a
// lamp `h` up and `d` off by 2 sigma h / d (water_columns.rs `column_width`)
fn fx_column_width(across: f32, h: f32, d: f32) -> f32 {
    return max(2.0 * across * h / max(d, 1.0), 0.0012);
}

// the waves' glints, in the view's own angles so they stay ragged dashes near
// and far: x across a column's edge (-0.5..0.5), y the light (mean 1)
fn fx_glints(rel: vec2<f32>, he: f32) -> vec2<f32> {
    let az = atan2(rel.y, rel.x);
    let a = atan2(he, length(rel));
    let t = skyu.wet.w;
    let edge = fx_wave_noise(vec2<f32>(az / 0.011 + 17.0, a / 0.004 - t * 1.3)) - 0.5;
    let body = 0.65 * fx_wave_noise(vec2<f32>(az / 0.007, a / 0.003 - t * 1.7)) + 0.35 * fx_wave_noise(vec2<f32>(az / 0.0031 + 5.0, a / 0.0014 + t * 2.3));
    return vec2<f32>(edge, mix(1.0, 2.0 * smoothstep(0.3, 0.7, body), 0.75));
}

@vertex
fn far_column_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FxOut {
    var out: FxOut;
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    if (!(SF_LONG_REFLECTIONS && skyu.more.y > 0.0) || skyu.night.x <= 0.0 || !sky_on(skyu.flags.x, SKY_SPRITES)) {
        return out;
    }
    let head = fx_far[ii];
    if (head.pos.x < 1.0 || skyu.eye.y - SKY_SEA_Y < 0.3) {
        return out;
    }
    let c = fx_corner(vi);
    // (the edge two wedges share is the same two points from either)
    let edge = (ii + select(0u, 1u, c.x > 0.0)) % FX_WEDGES;
    let az = f32(edge) * (6.2831853 / f32(FX_WEDGES));
    let q = skyu.eye.xz + vec2<f32>(cos(az), sin(az)) * mix(1.0, head.pos.x, c.y * 0.5 + 0.5);
    out.clip = fx_clip(vec3<f32>(q.x, SKY_SEA_Y + 0.05, q.y));
    out.uv = q;
    out.extra = vec4<f32>(f32(ii), 0.0, 0.0, 0.0);
    return out;
}

// one record's light at `x` m along its line at unit cross profile: brightest
// at the record's mirror point as the geometry gives it, falling in the view's
// own angle by the slope's spread (2 sigma h / (he + h), narrower beyond the
// point, toward the lamp) and by the spread of a sum's own mirror points
// (`extra`, rad). Not the point lamp's light on the water under it: a sum
// stands for lamps on land, and that drew a line of its own off the shore.
fn fx_column_light(l: FarRec, x: f32, line: vec2<f32>, he: f32, slope: vec2<f32>, extra: f32) -> vec4<f32> {
    let lp = l.pos;
    let d = max(length(lp.xz - skyu.eye.xz), 2.0);
    let h = max(lp.y - SKY_SEA_Y, 0.5);
    let a0 = atan2(he + h, d);
    let a = atan2(he, x);
    var sig = max(length(vec2<f32>(2.0 * slope.x * h / (he + h), extra)), 0.0015);
    if (a < a0) {
        sig = 0.5 * sig;
    }
    let q = (a - a0) / sig;
    if (abs(q) > 3.5) {
        return vec4<f32>(0.0);
    }
    let at = skyu.eye.xz + line * (d * he / (he + h));
    let lum = fx_glitter(vec3<f32>(at.x, SKY_SEA_Y, at.y), lp, l.color * (l.candela * skyu.bloom_w2.z * skyu.night.x * skyu.more.y * (1.0 - look.sources.x)));
    let on_line = skyu.eye.xz + line * x;
    let vd = dot(vec3<f32>(on_line.x, SKY_SEA_Y, on_line.y) - skyu.eye.xyz, skyu.cam_fwd.xyz) * sky_path_density(SKY_SEA_Y - skyu.eye.y);
    return vec4<f32>(lum * (exp(-0.5 * q * q) * (1.0 - lk_smooth(look.fog.x, look.fog.y, vd))), 1.0 + 0.35 * clamp(q, 0.0, 2.0));
}

// the summed rests of wedge `w` at this pixel: the light of their lamps even
// over the wedge's width
fn fx_column_rest(w: u32, rel: vec2<f32>, he: f32) -> vec3<f32> {
    let head = fx_far[w];
    let count = u32(head.pos.y + 0.5);
    var sum = vec3<f32>(0.0);
    for (var k = count - min(u32(head.pos.z + 0.5), count); k < count; k = k + 1u) {
        let l = fx_far[FX_WEDGES + w * FX_SLOTS + k];
        let to = l.pos.xz - skyu.eye.xz;
        let reach = max(length(to), 2.0);
        let line = to / reach;
        let x = length(rel);
        if (x < 1.0 || x > reach - 1.0) {
            continue;
        }
        let slope = fx_slope(line);
        let own = fx_column_width(slope.y, max(l.pos.y - SKY_SEA_Y, 0.5), reach);
        sum += fx_column_light(l, x, line, he, slope, -l.pad - 1.0).rgb * (2.5066 * own / (6.2831853 / f32(FX_WEDGES)));
    }
    return sum;
}

@fragment
fn far_column_fs(in: FxOut) -> @location(0) vec4<f32> {
    let wedge = u32(in.extra.x + 0.5);
    let head = fx_far[wedge];
    let n = min(u32(head.pos.y + 0.5), FX_SLOTS);
    fx_wind_spread = vec4<f32>(head.color.xy, head.candela, head.pad);
    let rel = in.uv - skyu.eye.xz;
    let du = dpdx(in.uv);
    let dv = dpdy(in.uv);
    let he = max(skyu.eye.y - SKY_SEA_Y, 0.3);
    var sum = vec3<f32>(0.0);
    let glint = fx_glints(rel, he);
    for (var k = 0u; k < n; k = k + 1u) {
        let l = fx_far[FX_WEDGES + wedge * FX_SLOTS + k];
        if (l.pad < 0.0) {
            continue; // a summed record, below
        }
        let to = l.pos.xz - skyu.eye.xz;
        let reach = max(length(to), 2.0);
        let line = to / reach;
        let perp = vec2<f32>(-line.y, line.x);
        let x = dot(rel, line);
        if (x < 1.0 || x > reach - 1.0) {
            continue;
        }
        let slope = fx_slope(line);
        let light = fx_column_light(l, x, line, he, slope, 0.0);
        if (light.w <= 0.0) {
            continue;
        }
        let fp = abs(dot(du, perp)) + abs(dot(dv, perp));
        // no wider than the angle it is listed over (water_columns.rs)
        let widest = l.pad * x / 3.0;
        let base = fx_column_width(slope.y, max(l.pos.y - SKY_SEA_Y, 0.5), reach) * x;
        let own = min(base * light.w, widest);
        let s = max(min(sqrt(own * own + 0.36 * fp * fp), widest), own);
        let off = dot(rel, perp) + glint.x * 1.6 * s;
        if (abs(off) > 3.0 * s) {
            continue;
        }
        let edge = 1.0 - smoothstep(2.2 * s, 3.0 * s, abs(off));
        sum += light.rgb * (min(base, own) / s * exp(-0.5 * off * off / (s * s)) * edge);
    }
    // the shimmer of the rest, blended with the nearer neighbour's so no
    // wedge shows its edges
    let turns = fract(atan2(rel.y, rel.x) / 6.2831853 + 1.0) * f32(FX_WEDGES);
    let f = clamp(turns - f32(wedge) - 0.5, -0.5, 0.5);
    let next = (wedge + select(FX_WEDGES - 1u, 1u, f > 0.0)) % FX_WEDGES;
    let rest = mix(fx_column_rest(wedge, rel, he), fx_column_rest(next, rel, he), abs(f));
    // (smooth: its own noise drew a woven block)
    sum += rest;
    // (the glints are a pattern of the sea's angles, not the drawn wave
    // normals: this pass does not read them)
    return vec4<f32>(sum * glint.y, 0.0);
}

// ---- rain ----

// (`--lit-rain`) lights read per drop (the nearest), and the drop's brightness
// over a matte white card under the same light.
const FX_RAIN_LIGHTS: u32 = 48u;
const FX_RAIN_GAIN: f32 = 2.5;
// (`--lit-rain`) a drop's streak over the plain rain's (length, width), its
// cover in the dark and with a lamp behind it, and what is left of the plain
// rain's fog tint (against a dark wall a drop is all but unseen).
const FX_RAIN_LEN: f32 = 0.45;
const FX_RAIN_WIDTH: f32 = 0.65;
const FX_RAIN_COVER: vec2<f32> = vec2<f32>(0.003, 0.18);
const FX_RAIN_DARK_TINT: f32 = 0.08;

/// The nearest lamps' and headlamps' light a drop at `p` sends to the eye. A
/// drop refracts most of it onward, so a lamp behind the rain lights it far
/// more than one beside or behind the camera.
fn fx_rain_light(p: vec3<f32>) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    let to_eye = normalize(skyu.eye.xyz - p);
    let n = min(min(fx_light_count[0], arrayLength(&fx_light_order)), FX_RAIN_LIGHTS);
    for (var k = 0u; k < n; k = k + 1u) {
        let l = fx_frame_lights[fx_light_order[k]];
        let v = p - l.pos;
        let d2 = max(dot(v, v), 1.0);
        let q = d2 / max(l.range * l.range, 1e-3);
        if (q >= 1.0) {
            continue;
        }
        let ray = v / sqrt(d2);
        var cone = 1.0;
        if (l.cos_inner > l.cos_outer) {
            cone = smoothstep(l.cos_outer, l.cos_inner, dot(ray, l.dir));
        }
        let ahead = max(dot(ray, to_eye), 0.0);
        let back = max(-dot(ray, to_eye), 0.0);
        let ahead2 = ahead * ahead;
        let back4 = back * back * back * back;
        let phase = 0.12 + 2.4 * ahead2 * ahead2 + 0.35 * back4 * back4;
        let window = (1.0 - q * q) * (1.0 - q * q);
        sum += l.color * (l.intensity * cone * window * phase / d2);
    }
    // the frame lights' intensity already carries the lamps' scale (sky_lights.wgsl `lt.scale`)
    return min(sum * (FX_RAIN_GAIN / 3.14159), vec3<f32>(120.0 * skyu.bloom_w2.z));
}

const FX_NEAR_N: u32 = 6000u;
const FX_FAR_N: u32 = 5000u;

@vertex
fn rain_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FxOut {
    var out: FxOut;
    out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
    let rate = skyu.wet.z;
    if (rate <= 0.0 || !sky_on(skyu.flags.x, SKY_RAIN)) {
        return out;
    }
    let near = ii < FX_NEAR_N;
    var live = select(skyu.rain.y, skyu.rain.x, near);
    if (SF_LIT_RAIN) {
        live = select(live, 1.0, skyu.rain.w > 0.0); // rain: every drop of both sets, many and fine
    }
    let h0 = sky_hash1(ii * 3u + 1u);
    if (h0 > live) {
        return out;
    }
    let h1 = sky_hash1(ii * 3u + 2u);
    let h2 = sky_hash1(ii * 3u + 3u);
    let h3 = sky_hash1(ii * 7u + 11u);
    let t = skyu.wet.w;
    let f = normalize(vec3<f32>(skyu.cam_fwd.x, 0.0, skyu.cam_fwd.z) + vec3<f32>(1e-4, 0.0, 0.0));
    let is_snow = sky_snow_on(skyu.rain);
    if (is_snow) {
        // (`--weather snow`, `sky_snow_on`) Slow wind-swirling soft circular winter snowflakes with
        // near-camera out-of-focus bokeh and cool dusk overcast + warm streetlamp spill lighting
        // (`13-snow-particles`, `13_snow_falling_dusk.jpg`; zero hard-edged squares or whiteout).
        let box_s = select(vec3<f32>(42.0, 24.0, 42.0), vec3<f32>(12.0, 12.0, 12.0), near);
        let ahead_s = select(12.0, 4.5, near);
        let center_s = skyu.eye.xyz + f * ahead_s + vec3<f32>(0.0, select(4.0, 2.2, near), 0.0);
        let fall_spd = skyu.rain.z * (0.58 + 0.54 * h3);
        let drift_s = vec2<f32>(skyu.wind.x, skyu.wind.y) * 0.55 * (0.8 + 0.4 * skyu.wind.z);
        let ph1 = t * (0.85 + 0.75 * h3) + h1 * 6.2831853;
        let ph2 = t * (1.55 + 0.95 * h2) + h0 * 6.2831853;
        let sway = vec3<f32>(
            sin(ph1) * 0.65 + cos(ph2) * 0.32,
            sin(ph2 * 0.7 + h3 * 6.2831853) * 0.14,
            cos(ph1 * 0.9 + 1.1) * 0.65 - sin(ph2) * 0.30,
        ) * select(0.95, 0.58, near);
        let p0_s = vec3<f32>(h1, h2, h0 / max(live, 1e-4)) * box_s
            + vec3<f32>(drift_s.x * t, -fall_spd * t, drift_s.y * t) + sway;
        let lo_s = center_s - box_s * 0.5;
        let world_s = lo_s + fract((p0_s - lo_s) / box_s) * box_s;
        let rel_s = world_s - skyu.eye.xyz;
        let z_s = dot(rel_s, skyu.cam_fwd.xyz);
        if (z_s < 0.8) {
            return out;
        }
        let d_s = length(rel_s);
        var fade_s = smoothstep(8.5, 12.0, d_s) * (1.0 - smoothstep(26.0, 38.0, d_s));
        if (near) {
            fade_s = smoothstep(1.3, 2.5, d_s) * (1.0 - smoothstep(7.5, 10.5, d_s));
        }
        if (fade_s <= 0.001) {
            return out;
        }
        let px_s = fx_pixel_m(z_s);
        let r_m = mix(0.0032, 0.0085, h3 * h3) * select(1.22, 1.0, near);
        let r_sharp = clamp(r_m / px_s, 1.1, 4.4);
        let bokeh_w = select(0.0, 1.0 - smoothstep(1.6, 4.2, d_s), near);
        let r_px = r_sharp + bokeh_w * mix(2.4, 8.2, h2);
        let energy_keep = min(1.0, (r_sharp * r_sharp) / max(r_px * r_px, 1e-3));
        let size_s = r_px * px_s;
        let c_s = fx_corner(vi);
        let p_s = world_s + (skyu.cam_right.xyz * c_s.x + skyu.cam_up.xyz * c_s.y) * size_s;
        out.clip = fx_clip(p_s);
        out.uv = c_s;
        // Cool overcast/dusk skylight + warm spatial streetlamp pools catching drifting flakes.
        let sky_cool = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.65) * vec3<f32>(0.92, 0.96, 1.06) * 0.85
            + look.fog_color.xyz * (0.45 * (1.0 - look.sources.x));
        let pool_w = 0.42 + 0.58 * smoothstep(0.15, 0.85, sin(dot(world_s.xz, vec2<f32>(0.09, 0.07)) + h1 * 2.0) * 0.5 + 0.5);
        let lamp_warm = vec3<f32>(1.0, 0.78, 0.50) * skyu.night.x * skyu.bloom_w2.z * (7.5 / 3.14159) * pool_w * (1.0 - look.sources.x);
        let flake_col = (sky_cool + lamp_warm) * (0.78 + 0.42 * h1);
        let alpha_s = min(fade_s * mix(0.24, 0.42, h3) * energy_keep * select(0.82, 1.0, near), select(0.24, 0.34, near));
        out.color = vec4<f32>(flake_col, alpha_s);
        out.extra = vec4<f32>(1.0, bokeh_w, h3, select(0.0, 1.0, near));
        return out;
    }
    let box = select(vec3<f32>(48.0, 26.0, 48.0), vec3<f32>(10.0, 14.0, 10.0), near);
    let ahead = select(6.0, 3.0, near);
    let center = skyu.eye.xyz + f * ahead + vec3<f32>(0.0, select(6.0, 3.0, near), 0.0);
    // Speed classes x0.8 / 1 / 1.22 and the drift with the wind.
    let cls = select(select(1.22, 1.0, h3 < 0.66), 0.8, h3 < 0.33);
    let speed = skyu.rain.z * cls;
    var drift = vec2<f32>(skyu.wind.x, skyu.wind.y) * 0.7 * (0.8 + 0.4 * skyu.wind.z);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    let cs_rain = skyu.cirrus.z > 2.5;
    let weather_fx = sky_weather_fx_on(skyu.cirrus) || vc_on;
    if (weather_fx) {
        let g = select(
            1.0 + 0.24 * sin(t * 0.95 + h0 * 3.1) + 0.14 * sin(t * 2.25 + h1 * 5.7),
            1.0 + 0.26 * sin(t * 1.15 + h0 * 1.1) + 0.14 * sin(t * 2.40 + h1 * 2.1),
            cs_rain,
        );
        drift = drift * g;
    }
    let p0 = vec3<f32>(h1, h2, h0 / max(live, 1e-4)) * box + vec3<f32>(drift.x * t, -speed * t, drift.y * t);
    let lo = center - box * 0.5;
    let world = lo + (fract((p0 - lo) / box)) * box;
    let vel = vec3<f32>(drift.x, -speed, drift.y);
    let s = h3;
    let heavy_r = smoothstep(5.0, 20.0, rate);
    let len_k = select(1.0, mix(1.08, 1.48, heavy_r), vc_on);
    let len = speed * 0.022 * len_k * (0.55 + 0.9 * s) * (0.7 + 0.6 * h1) * select(1.0, FX_RAIN_LEN, SF_LIT_RAIN);
    let a = world;
    let b = world - normalize(vel) * len;
    let rel = a - skyu.eye.xyz;
    let z = dot(rel, skyu.cam_fwd.xyz);
    if (z < 0.3) {
        return out;
    }
    let d = length(rel);
    // Fades: the near set 1.1-2 m in, 8-11 m out; the far set 9-12 in, 34-44 out.
    var fade = smoothstep(9.0, 12.0, d) * (1.0 - smoothstep(34.0, 44.0, d));
    if (near) {
        let near_in0 = select(1.1, 1.7, vc_on);
        let near_in1 = select(2.0, 3.4, vc_on);
        fade = smoothstep(near_in0, near_in1, d) * (1.0 - smoothstep(8.0, 11.0, d));
    }
    let drizzle = 1.0 - smoothstep(0.0, 1.0, (rate - 0.5) / 2.5);
    // (`--weather-fx` / `--volumetric-clouds`) passing spatial shower-band modulation and
    // intensity-varied drop gauge: fine silver threads in light rain, dense sweeping sheets in storms.
    let shower_var = select(1.0, 0.74 + 0.38 * sin(dot(world.xz, vec2<f32>(0.024, 0.019)) - t * 0.52) * cos(dot(world.xz, vec2<f32>(-0.017, 0.029)) - t * 0.36), weather_fx);
    let gauge = select(1.0, mix(0.76, select(1.12, select(1.14, 0.92, near), vc_on), heavy_r), weather_fx);
    // Keep raindrop streaks physically gossamer-thin so they read as blurred water wisps,
    // never thick solid needles floating in front of shaded walls.
    let close_k = select(0.006, 0.0022, vc_on);
    let diam = ((0.0006 + 0.0024 * s * s) * (1.0 - 0.55 * drizzle) + close_k * (1.0 - smoothstep(1.2, 4.2, d)) * (s + 0.45)) * gauge;
    let px = fx_pixel_m(z);
    let wpx = max(diam / px * select(1.0, FX_RAIN_WIDTH, SF_LIT_RAIN), select(select(0.85, 0.78, cs_rain), 0.55, SF_LIT_RAIN));
    let cover = min(diam / px, 1.0);
    let ca = fx_clip(a);
    let cb = fx_clip(b);
    let sa = ca.xy / ca.w;
    let sb = cb.xy / cb.w;
    var dir = sb - sa;
    let aspect = skyu.res.x * skyu.res.w;
    dir = vec2<f32>(dir.x * aspect, dir.y);
    var nrm = normalize(vec2<f32>(-dir.y, dir.x) + vec2<f32>(1e-6, 0.0));
    nrm = vec2<f32>(nrm.x / aspect, nrm.y) * wpx * skyu.res.w;
    let c = fx_corner(vi);
    let along = select(cb, ca, c.y < 0.0);
    out.clip = vec4<f32>(along.xy + nrm * c.x * along.w, along.z, along.w);
    out.uv = vec2<f32>(c.x, c.y);
    let vc_str = select(1.0, select(mix(1.00, 1.45, heavy_r), mix(0.95, 1.25, heavy_r), near), vc_on);
    let night_rain_lift = select(1.0, mix(1.0, 1.55, skyu.night.x), cs_rain);
    let strength = skyu.rain.w * clamp(0.50 + 0.50 * sqrt(rate / 25.0), 0.0, 1.0) * (1.0 - 0.35 * drizzle) * shower_var * select(1.0, 1.0 + 0.20 * heavy_r, weather_fx) * vc_str * night_rain_lift;
    // Radiance: the scene's fog colour (the drop refracts the sky and street
    // round it), lifted by the drop gain and the lightning.
    // At night the drops are lit by the street lamps they fall past (a lit
    // road's radiance, ~10 lux over pi at the lamps' scale, x lamps on).
    let lamp_gain = select(select(10.0, 12.0, vc_on), 17.5, cs_rain);
    let lamp_pool = select(1.0, 0.65 + 0.65 * smoothstep(0.15, 0.85, sin(dot(world.xz, vec2<f32>(0.09, 0.07)) + h1 * 2.0) * 0.5 + 0.5), cs_rain);
    let lamp_col = select(vec3<f32>(1.0, 0.72, 0.42), vec3<f32>(1.0, 0.74, 0.45), cs_rain);
    let lamp_lit = lamp_col * skyu.night.x * skyu.bloom_w2.z * (lamp_gain / 3.14159) * lamp_pool * (1.0 - look.sources.x);
    // (`--weather-fx` / `--volumetric-clouds`) Sunshower sparkle kept subtle so drops inside
    // building shadows do not glow like solid white/peach sticks.
    let sun_shower = select(0.0, smoothstep(0.35, 0.72, skyu.beam.x) * smoothstep(0.03, 0.14, skyu.atmo.y), weather_fx);
    let sun_lit = look.key.xyz * sun_shower * (0.09 + select(0.0, 0.26, h2 < 0.14));
    let glint_drop = select(0.0, select(0.0, 0.24, h2 < 0.06 && near), weather_fx)
        + select(0.0, select(0.0, 0.38, h2 < 0.10 && near && skyu.night.x > 0.25), cs_rain);
    let flash_tint = vec3<f32>(1.0) + vec3<f32>(2.4, 3.0, 4.4) * skyu.wind.w;
    var drop_light = lamp_lit;
    var glint = 0.0;
    var fog_tint = look.fog_color.xyz * (1.0 - look.sources.x); // (the sky's light on the drop)
    if (SF_LIT_RAIN) {
        let lit = fx_rain_light(0.5 * (a + b));
        drop_light = lit;
        fog_tint *= FX_RAIN_DARK_TINT;
        // how far this drop stands out of a lamp-lit road (10 lux)
        // only a drop well inside a lamp's or headlamp's light shows
        glint = smoothstep(0.15, 1.0, lk_luma(lit) / max(30.0 * skyu.bloom_w2.z, 1e-6));
    }
    let base_tint = (fog_tint * select(1.1, mix(0.98, 1.14, heavy_r), vc_on) + drop_light + sun_lit);
    var tint = base_tint * select(vec3<f32>(1.0 + 3.0 * skyu.wind.w), flash_tint, vc_on) * (1.0 + 0.35 * (h1 - 0.5) + select(0.0, 0.28, h2 < 0.12) + glint_drop);
    let cov_floor = select(0.18, select(select(mix(0.11, 0.20, heavy_r), mix(0.20, 0.30, heavy_r), cs_rain), select(mix(0.09, 0.16, heavy_r), mix(0.16, 0.26, heavy_r), cs_rain), near), vc_on);
    let alpha_cap = select(1.0, select(select(0.28, 0.32, cs_rain), select(0.20, 0.25, cs_rain), near), vc_on);
    var alpha = min(strength * fade * max(cover, cov_floor), alpha_cap);
    if (SF_LIT_RAIN) {
        tint = base_tint * (0.75 + 0.5 * h1); // no two alike
        // `skyu.rain.w` carries the lab's `rain_strength`
        alpha = mix(FX_RAIN_COVER.x, FX_RAIN_COVER.y, glint) * (0.4 + 1.2 * h2) * fade * skyu.rain.w / 0.3;
    }
    out.color = vec4<f32>(tint, alpha);
    out.extra = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return out;
}

@fragment
fn rain_fs(in: FxOut) -> @location(0) vec4<f32> {
    if (in.extra.x > 0.5) {
        let r2 = dot(in.uv, in.uv);
        if (r2 >= 1.0) {
            return vec4<f32>(0.0);
        }
        let bokeh_w = in.extra.y;
        let sharp_flake = exp(-3.4 * r2) * (1.0 - smoothstep(0.68, 1.0, r2));
        let bokeh_disc = (1.0 - smoothstep(0.52, 1.0, r2)) * (0.78 + 0.22 * smoothstep(0.22, 0.72, r2));
        let a = in.color.w * mix(sharp_flake, bokeh_disc, bokeh_w);
        return vec4<f32>(in.color.rgb * a, 0.25 * a);
    }
    let e = max(1.0 - abs(in.uv.x), 0.0);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    let edge = select(e, select(e * e, mix(e * e, e, 0.45), skyu.cirrus.z > 2.5), vc_on);
    // Smoothly taper to zero at both tips so motion-blurred drops have silky soft ends,
    // slightly weighted toward the falling lower droplet head.
    let tip = max(1.0 - in.uv.y * in.uv.y, 0.0);
    let along = select(0.6 + 0.4 * (1.0 - abs(in.uv.y)), tip * (0.65 + 0.35 * clamp(-in.uv.y, 0.0, 1.0)), vc_on);
    let a = in.color.w * edge * along;
    return vec4<f32>(in.color.rgb * a, 0.25 * a);
}
