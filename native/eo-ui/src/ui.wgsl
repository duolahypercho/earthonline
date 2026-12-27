// The interface's single 2D pipeline:
//   0u MODE_FILL         - rounded rect / gradient fill (+ optional anti-banding dither)
//   1u MODE_GLYPH        - R8 glyph atlas sampling
//   2u MODE_IMAGE        - textured / projective quad + SDF rounded clip
//   3u MODE_RADAR        - pinhole ground projection + subtle inner edge vignette
//   4u MODE_ELLIPSE      - analytic AA SDF ellipse / stroked ring
//   5u MODE_SHADOW       - analytic Gaussian-erf rounded-box drop shadow / glow
//   6u MODE_GLASS        - frosted glass panel sampling @group(1) blurred backdrop + top specular + rim
//   7u MODE_RRECT_STROKE - analytic AA SDF rounded-rect outline (4 verts)
//   8u MODE_ARC          - analytic AA SDF circular arc with optional round caps (4 verts)
//   9u MODE_PANE         - the driving instruments' glass (car_gauge.rs)
//
// Colours arrive premultiplied in sRGB space.

struct Globals {
    // w, h, fractional HDR interface dimming, 1 when backdrop blur is bound
    screen: vec4<f32>,
    // player x, z, forward x, forward z (world metres, x east, z south)
    radar0: vec4<f32>,
    // focal px, camera height m, camera setback m, image opacity
    radar1: vec4<f32>,
    // sin pitch, cos pitch, image origin x, image origin z (metres)
    radar2: vec4<f32>,
    // 1 / image span x, 1 / image span z (metres), 0, 0
    radar3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var image: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(1) @binding(0) var backdrop: texture_2d<f32>;

struct VIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) local: vec2<f32>,
    @location(3) half_size: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) radius: f32,
    @location(6) q: f32,
    @location(7) mode: u32,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local: vec2<f32>,
    @location(2) @interpolate(flat) half_size: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) @interpolate(flat) radius: f32,
    @location(5) q: f32,
    @location(6) @interpolate(flat) mode: u32,
};

@vertex
fn vs(v: VIn) -> VOut {
    var o: VOut;
    let ndc = vec2<f32>(v.pos.x / g.screen.x * 2.0 - 1.0, 1.0 - v.pos.y / g.screen.y * 2.0);
    o.clip = vec4<f32>(ndc, 0.0, 1.0);
    o.uv = v.uv;
    o.local = v.local;
    o.half_size = v.half_size;
    o.color = v.color;
    o.radius = v.radius;
    o.q = v.q;
    o.mode = v.mode;
    return o;
}

fn rrect(p: vec2<f32>, h: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - h + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn coverage(i: VOut) -> f32 {
    if (i.half_size.x <= 0.0) {
        return 1.0;
    }
    let d = rrect(i.local, i.half_size, i.radius);
    return clamp(0.5 - d, 0.0, 1.0);
}

// Interleaved Gradient Noise triangular dither (±1/255) to eliminate 8-bit dark gradient banding.
fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn dither_rgb(rgb: vec3<f32>, a: f32, frag: vec2<f32>) -> vec3<f32> {
    let n = (ign(frag) + ign(frag + vec2<f32>(1.0, 1.0)) - 1.0) * (1.0 / 255.0);
    return clamp(rgb + vec3<f32>(n * a), vec3<f32>(0.0), vec3<f32>(a));
}

// Abramowitz & Stegun 7.1.26 approximation to erfc(x), max error 1.5e-7.
fn erfc_approx(x: f32) -> f32 {
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let e = poly * exp(-ax * ax);
    return select(2.0 - e, e, x >= 0.0);
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// The map image's point under a plate pixel `local` from the map's middle: the pixel thrown
// back onto the ground under the map camera.
fn ground_uv(local: vec2<f32>) -> vec2<f32> {
    let a = local.x / g.radar1.x;
    let b = local.y / g.radar1.x;
    let sp = g.radar2.x;
    let cp = g.radar2.y;
    let t = g.radar1.y / max(sp + b * cp, 1e-3);
    let fwd = g.radar0.zw;
    let w = g.radar0.xy + vec2<f32>(-fwd.y, fwd.x) * (t * a) + fwd * (-g.radar1.z + t * (cp - b * sp));
    return (w - g.radar2.zw) * g.radar3.xy;
}

fn ui_color(i: VOut) -> vec4<f32> {
    var c = vec4<f32>(0.0);
    switch i.mode {
        case 1u: {
            // glyph: uv in atlas texels
            let a = textureLoad(atlas, vec2<i32>(i.uv), 0).r;
            c = i.color * a;
        }
        case 2u: {
            // image, uv already premultiplied by q for a projective quad
            let t = textureSampleLevel(image, samp, i.uv / i.q, 0.0);
            c = t * i.color.a * coverage(i);
        }
        case 3u: {
            // radar: plate pixel back-projected onto the ground under the map camera,
            // with optional subtle inner edge vignette (uv.x > 0.5).
            let uv = ground_uv(i.local);
            let tex = textureSampleLevel(image, samp, uv, 0.0);
            // (the pane's map, uv.x 2: only its upper corners are round)
            let panel = i.uv.x > 1.5;
            let d_rad = rrect(i.local, i.half_size, select(i.radius, 0.0, panel && i.local.y > 0.0));
            let cov = clamp(0.5 - d_rad, 0.0, 1.0);
            var col = tex * g.radar1.w * i.color.a;
            col = vec4<f32>(min(col.rgb * i.q, vec3<f32>(col.a)), col.a);
            if (panel) {
                // four taps a pixel: the far, shrunken blocks and roads stay clean, and where
                // the taps differ a block or a park begins
                let luma = vec3<f32>(0.299, 0.587, 0.114);
                var sum = vec3<f32>(0.0);
                var lo = 1.0;
                var hi = 0.0;
                for (var k = 0; k < 4; k++) {
                    let off = vec2<f32>(select(-0.30, 0.30, k == 1 || k == 3), select(-0.30, 0.30, k >= 2));
                    let one = textureSampleLevel(image, samp, ground_uv(i.local + off * vec2<f32>(1.9, 1.9)), 0.0).rgb;
                    sum += one;
                    let l = dot(one, luma);
                    lo = min(lo, l);
                    hi = max(hi, l);
                }
                var rgb = sum * 0.25;
                let lum = dot(rgb, luma);
                // the ground lets the glass through, the bright roads stand on it, and the
                // far edge fades away
                let block = mix(0.40, 0.68, smoothstep(0.19, 0.27, lum));
                let solid = mix(block, 0.92, smoothstep(0.34, 0.46, lum));
                let edge = smoothstep(0.02, 0.09, hi - lo) * (1.0 - smoothstep(0.34, 0.42, hi));
                rgb = mix(rgb, vec3<f32>(0.62, 0.72, 0.86), 0.30 * edge);
                let far = mix(0.18, 1.0, smoothstep(-1.0, -0.30, i.local.y / i.half_size.y));
                col = vec4<f32>(rgb, 1.0) * (solid * far * i.color.a);
            } else if (i.uv.x > 0.5) {
                let edge = smoothstep(0.0, 16.0, -d_rad);
                col = vec4<f32>(col.rgb * mix(0.76, 1.0, edge), col.a);
            }
            c = col * cov;
        }
        case 4u: {
            // ellipse (radius > 0: a ring of that width)
            let n = i.local / i.half_size;
            let k = length(n);
            let grad = length(n / i.half_size) / max(k, 1e-4);
            let d = (k - 1.0) / max(grad, 1e-4);
            var cov = clamp(0.5 - d, 0.0, 1.0);
            if (i.radius > 0.0) {
                cov = cov * clamp(0.5 + d + i.radius, 0.0, 1.0);
            }
            c = i.color * cov;
        }
        case 5u: {
            // analytic Gaussian-erf rounded-box drop shadow / ambient glow (fast-path skip far exterior/interior)
            let d = rrect(i.local, i.half_size, i.radius);
            let sigma = max(i.q, 0.5);
            if (d > 2.8 * sigma) {
                discard;
            }
            var cov: f32;
            if (d < -2.2 * sigma) {
                cov = 1.0;
            } else {
                cov = 0.5 * erfc_approx(d / (1.41421356 * sigma));
            }
            let raw = i.color * cov;
            c = vec4<f32>(dither_rgb(raw.rgb, raw.a, i.clip.xy), raw.a);
        }
        case 6u: {
            // frosted glass panel: blurred backdrop + premultiplied tint + subtle rim & top specular
            let d = rrect(i.local, i.half_size, i.radius);
            let cov = clamp(0.5 - d, 0.0, 1.0);
            let panel_alpha = i.uv.x;
            var base_rgb: vec3<f32>;
            var base_a: f32;
            if (g.screen.w > 0.5) {
                let bg = textureSampleLevel(backdrop, samp, i.clip.xy / g.screen.xy, 0.0).rgb;
                base_rgb = i.color.rgb + bg * (1.0 - i.color.a);
                base_a = 1.0;
            } else {
                let a_fb = min(i.color.a + 0.16, 0.94);
                let straight = select(vec3<f32>(0.0), i.color.rgb / i.color.a, i.color.a > 1e-4);
                base_rgb = straight * a_fb;
                base_a = a_fb;
            }
            let rim_band = clamp(0.5 - d, 0.0, 1.0) * clamp(0.5 + d + 1.0, 0.0, 1.0);
            let spec_band = clamp(0.5 - d, 0.0, 1.0) * clamp(0.5 + d + 1.25, 0.0, 1.0);
            let top_dist = i.local.y + i.half_size.y;
            let top_mask = 1.0 - smoothstep(0.0, max(i.radius, 6.0) + 2.0, top_dist);
            let rim_add = vec3<f32>(0.84, 0.90, 0.96) * (i.q * rim_band);
            let spec_add = vec3<f32>(1.0, 0.99, 0.97) * (i.uv.y * spec_band * top_mask);
            let lit_rgb = min(base_rgb + (rim_add + spec_add) * base_a, vec3<f32>(base_a));
            let out_a = base_a * cov * panel_alpha;
            let out_rgb = lit_rgb * cov * panel_alpha;
            c = vec4<f32>(dither_rgb(out_rgb, out_a, i.clip.xy), out_a);
        }
        case 9u: {
            // the instruments' glass. uv = [opacity, bend px], color = tint over a pale
            // picture (premultiplied), q = how much of it lies over a dark one
            let d = rrect(i.local, i.half_size, i.radius);
            let cov = clamp(0.5 - d, 0.0, 1.0);
            // the outward normal of the rounded square
            let e = abs(i.local) - i.half_size + vec2<f32>(i.radius);
            var n = max(e, vec2<f32>(0.0));
            if (n.x + n.y <= 0.0) {
                n = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), e.x > e.y);
            }
            n = normalize(n) * sign(i.local + vec2<f32>(1e-4));
            let inside = max(-d, 0.0);
            // (i.half_size.y is the pane's own measure: its edge is the same on both)
            let unit = i.half_size.y;
            let tint = i.color.rgb / max(i.color.a, 1e-4);
            var rgb: vec3<f32>;
            var a: f32;
            if (g.screen.w > 0.5) {
                // the rim bends the picture: it is read from further in
                let k = 1.0 - clamp(inside / (i.uv.y * 2.0), 0.0, 1.0);
                let at = (i.clip.xy - n * (k * k * i.uv.y)) / g.screen.xy;
                var bg = textureSampleLevel(backdrop, samp, at, 0.0).rgb;
                let grey = dot(bg, vec3<f32>(0.2126, 0.7152, 0.0722));
                bg = clamp(mix(vec3<f32>(grey), bg, 1.75) * 1.22 + vec3<f32>(0.050), vec3<f32>(0.0), vec3<f32>(1.0));
                let over = mix(i.q, i.color.a, smoothstep(0.22, 0.72, grey));
                // the bent rim gathers light
                rgb = mix(bg, tint, over) + vec3<f32>(0.075) * (k * k);
                a = 1.0;
            } else {
                rgb = tint;
                a = 0.90;
            }
            // light from the top left across the face with a hint of sky in it, a warm breath
            // at the far corner, a soft diagonal sheen, and a soft shade along the foot
            let p01 = i.local / i.half_size;
            let lit = clamp(-(p01.x + p01.y) * 0.5, 0.0, 1.0);
            let far = clamp((p01.x + p01.y) * 0.5, 0.0, 1.0);
            rgb += vec3<f32>(0.040, 0.075, 0.130) * (lit * lit);
            rgb += vec3<f32>(0.050, 0.022, 0.040) * (far * far);
            let band = (p01.x + p01.y * 1.6 + 0.85) * 2.6;
            rgb += vec3<f32>(0.030, 0.036, 0.046) * exp(-band * band);
            let foot = (1.0 - smoothstep(0.0, unit * 0.16, inside)) * clamp(n.y * 0.8 + n.x * 0.5, 0.0, 1.0);
            rgb *= 1.0 - 0.42 * foot;
            // the bright edge: strongest at the top left, fading round, caught again at the
            // bottom right, a faint reflection just within it
            let to_light = dot(n, vec2<f32>(-0.7071, -0.7071));
            let catch_light = 0.18 + 0.72 * pow(max(to_light, 0.0), 1.5) + 0.40 * pow(max(-to_light, 0.0), 2.0);
            let line = 1.0 - smoothstep(0.9, 2.2, inside);
            let halo = (1.0 - smoothstep(0.0, unit * 0.09, inside)) * max(to_light, 0.0);
            rgb = mix(rgb, vec3<f32>(0.90, 0.95, 1.0), clamp(catch_light * line + 0.14 * halo, 0.0, 1.0));
            // grain: no banding in the blur
            rgb += vec3<f32>((ign(i.clip.xy) - 0.5) * (3.0 / 255.0));
            let out_a = a * cov * i.uv.x;
            c = vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * out_a, out_a);
        }
        case 7u: {
            // analytic AA SDF rounded-rect stroke (q = stroke width px)
            let d = rrect(i.local, i.half_size, i.radius);
            let cov = clamp(0.5 - d, 0.0, 1.0) * clamp(0.5 + d + i.q, 0.0, 1.0);
            c = i.color * cov;
        }
        case 8u: {
            // analytic AA SDF circular arc (half = [r_outer, r_inner], uv = [start_rad, sweep_rad], radius > 0.5 = round caps)
            let tau = 6.28318530718;
            let start = i.uv.x;
            let sweep = clamp(i.uv.y, 0.0, tau);
            if (sweep > 1e-4) {
                let r_out = i.half_size.x;
                let r_in = i.half_size.y;
                let r_mid = 0.5 * (r_out + r_in);
                let half_w = 0.5 * (r_out - r_in);
                let p = i.local;
                let len_p = length(p);
                let a_raw = atan2(p.x, -p.y) - start;
                let rel = a_raw - tau * floor(a_raw / tau);
                let dist_in = abs(len_p - r_mid) - half_w;
                var d = dist_in;
                if (sweep < tau - 1e-4) {
                    if (i.radius > 0.5) {
                        let p0 = vec2<f32>(sin(start), -cos(start)) * r_mid;
                        let p1 = vec2<f32>(sin(start + sweep), -cos(start + sweep)) * r_mid;
                        let dist_cap = min(length(p - p0), length(p - p1)) - half_w;
                        d = select(dist_cap, dist_in, rel <= sweep);
                    } else {
                        if (rel <= sweep) {
                            let edge_d = min(rel, sweep - rel) * len_p;
                            d = max(dist_in, -edge_d);
                        } else {
                            let dir0 = vec2<f32>(sin(start), -cos(start));
                            let dir1 = vec2<f32>(sin(start + sweep), -cos(start + sweep));
                            let proj0 = clamp(dot(p, dir0), r_in, r_out);
                            let proj1 = clamp(dot(p, dir1), r_in, r_out);
                            d = min(length(p - dir0 * proj0), length(p - dir1 * proj1));
                        }
                    }
                }
                let cov = clamp(0.5 - d, 0.0, 1.0);
                c = i.color * cov;
            }
        }
        default: {
            let cov = coverage(i);
            var col = i.color * cov;
            if (i.uv.x > 0.5) {
                col = vec4<f32>(dither_rgb(col.rgb, col.a, i.clip.xy), col.a);
            }
            c = col;
        }
    }
    return c;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    return ui_color(i);
}

// Decode the straight color, then premultiply again for linear blending.
// Scale only the light contributed by the UI. Alpha still covers the scene.
@fragment
fn fs_linear(i: VOut) -> @location(0) vec4<f32> {
    let c = ui_color(i);
    if (c.a <= 0.0) { return vec4<f32>(0.0); }
    let white = 1.0 - g.screen.z;
    return vec4<f32>(to_linear(clamp(c.rgb / c.a, vec3<f32>(0.0), vec3<f32>(1.0))) * (white * c.a), c.a);
}
