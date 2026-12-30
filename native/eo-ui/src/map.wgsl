// Coastal-Editorial map cartography rendered to a texture:
// - Land-cover fill with analytic coastal shoreline contour glow, deep offshore
//   water gradient, and zoom-scaled cartographic coordinate grid.
// - Building footprints and exact round-capped capsule SDF road segments
//   (1 quad / 6 indices per segment, smooth round joints with fwidth AA).

struct View {
    // centre x, centre z (metres), scale (px per metre), 0
    view: vec4<f32>,
    // target width, height (px), grid alpha multiplier, shoreline glow multiplier
    size: vec4<f32>,
    // land-cover texel coordinate = (ax * x + bx, az * z + bz)
    lc: vec4<f32>,
    // land-cover width, height
    lcs: vec4<f32>,
};

struct Palette {
    colors: array<vec4<f32>, 16>,
    // x: half width (m), y: width floor (px, full), z: alpha
    widths: array<vec4<f32>, 16>,
    // 0: land, 1: water, 2: park, 3: wood, 4: sand, 5: deep water
    land: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> v: View;
@group(0) @binding(1) var landcover: texture_2d<u32>;
@group(1) @binding(0) var<uniform> pal: Palette;

struct FOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    // Capsule-local (along, across) in metres (unused when seg.x < 0)
    @location(1) cap: vec2<f32>,
    // (seg_len, half_width) in metres; seg.x < 0 marks building footprint triangles
    @location(2) @interpolate(flat) seg: vec2<f32>,
};

@vertex
fn vs_fill(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn class_color(c: u32) -> vec4<f32> {
    switch c {
        case 80u: { return pal.land[1]; }
        case 30u, 40u, 100u: { return pal.land[2]; }
        case 10u, 20u, 90u, 95u: { return pal.land[3]; }
        case 60u: { return pal.land[4]; }
        default: { return pal.land[0]; }
    }
}

fn texel(c: vec2<i32>) -> u32 {
    let n = vec2<i32>(i32(v.lcs.x), i32(v.lcs.y));
    if (c.x < 0 || c.y < 0 || c.x >= n.x || c.y >= n.y) {
        return 80u;
    }
    return textureLoad(landcover, c, 0).r;
}

fn is_water(c: vec2<i32>) -> f32 {
    return select(0.0, 1.0, texel(c) == 80u);
}

// (the glass driving map) Land without the 10 m steps: each kind's share from the 16 texels
// round the point under a cubic B-spline, then cut where it is half, a soft but clean edge.
fn spline(t: f32) -> vec4<f32> {
    let u = 1.0 - t;
    return vec4<f32>(u * u * u, 3.0 * t * t * t - 6.0 * t * t + 4.0, 3.0 * u * u * u - 6.0 * u * u + 4.0, t * t * t) / 6.0;
}

fn smooth_land(c0: vec2<i32>, t: vec2<f32>) -> vec4<f32> {
    let wx = spline(t.x);
    let wy = spline(t.y);
    var park = 0.0;
    var wood = 0.0;
    var sand = 0.0;
    var water = 0.0;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let k = wx[i] * wy[j];
            switch texel(c0 + vec2<i32>(i - 1, j - 1)) {
                case 80u: { water += k; }
                case 30u, 40u, 100u: { park += k; }
                case 10u, 20u, 90u, 95u: { wood += k; }
                case 60u: { sand += k; }
                default: {}
            }
        }
    }
    // the edge's width: about a pixel and a half of the picture
    let soft = clamp(1.5 * abs(v.lc.x) / v.view.z, 0.02, 0.2);
    var col = pal.land[0];
    col = mix(col, pal.land[2], smoothstep(0.5 - soft, 0.5 + soft, park + wood));
    col = mix(col, pal.land[4], smoothstep(0.5 - soft, 0.5 + soft, sand));
    col = mix(col, pal.land[1], smoothstep(0.5 - soft, 0.5 + soft, water));
    return col;
}

@fragment
fn fs_fill(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let world = v.view.xy + (frag.xy - v.size.xy * 0.5) / v.view.z;
    let f = vec2<f32>(v.lc.x * world.x + v.lc.y, v.lc.z * world.y + v.lc.w) - vec2<f32>(0.5, 0.5);
    let c0 = vec2<i32>(floor(f));
    let t = f - floor(f);

    // Sharpened bilinear land-cover fill at peninsula scale; smoothly relax toward
    // linear when zoomed in so 10m park/plaza texels never show hard square blocks.
    let zoom_soft = smoothstep(0.55, 1.45, v.view.z);
    let edge_lo = mix(0.30, 0.12, zoom_soft);
    let s = smoothstep(vec2<f32>(edge_lo), vec2<f32>(1.0 - edge_lo), t);
    let c00 = texel(c0);
    let c10 = texel(c0 + vec2<i32>(1, 0));
    let c01 = texel(c0 + vec2<i32>(0, 1));
    let c11 = texel(c0 + vec2<i32>(1, 1));
    let a = mix(class_color(c00), class_color(c10), s.x);
    let b = mix(class_color(c01), class_color(c11), s.x);
    var col = mix(a, b, s.y);
    if (v.view.w > 0.5) {
        col = smooth_land(c0, t);
    }

    // Analytic coastal shoreline glow & deep offshore bay gradient.
    let shore_str = v.size.w;
    if (shore_str > 0.01 && v.lcs.x > 2.0) {
        let w10 = select(0.0, 1.0, c10 == 80u);
        let w01 = select(0.0, 1.0, c01 == 80u);
        let w_self = mix(
            mix(select(0.0, 1.0, c00 == 80u), w10, s.x),
            mix(w01, select(0.0, 1.0, c11 == 80u), s.x),
            s.y
        );
        // Reuse already-fetched c10/c01 for (+1,0) and (0,+1).
        let w1 = 0.25 * (w10 + is_water(c0 + vec2<i32>(-1, 0)) + w01 + is_water(c0 + vec2<i32>(0, -1)));
        // Offshore water-only fetches (skipped on interior land pixels, cutting land fetches 16 -> 6).
        if (w_self > 0.01) {
            let w2 = 0.25 * (
                is_water(c0 + vec2<i32>(2, 0)) + is_water(c0 + vec2<i32>(-2, 0))
                + is_water(c0 + vec2<i32>(0, 2)) + is_water(c0 + vec2<i32>(0, -2))
            );
            let w4 = 0.25 * (
                is_water(c0 + vec2<i32>(4, 0)) + is_water(c0 + vec2<i32>(-4, 0))
                + is_water(c0 + vec2<i32>(0, 4)) + is_water(c0 + vec2<i32>(0, -4))
            );
            // Deepen open bay water further offshore.
            let offshore = smoothstep(0.55, 1.0, w2 * 0.5 + w4 * 0.5) * w_self;
            col = vec4<f32>(mix(col.rgb, pal.land[5].rgb, offshore * 0.72), 1.0);
            // Delicate coastal turquoise-slate glow on water bordering land.
            let water_near_land = w_self * clamp(1.0 - (w1 * 0.65 + w2 * 0.35), 0.0, 1.0);
            let shore_glow = vec3<f32>(0.251, 0.494, 0.651);
            col = vec4<f32>(mix(col.rgb, shore_glow, water_near_land * 0.36 * shore_str), 1.0);
        }
        // Crisp delicate coastal contour highlight on land bordering water.
        if (w_self < 0.99) {
            let land_near_water = (1.0 - w_self) * smoothstep(0.04, 0.50, w1);
            let coast_line = vec3<f32>(0.540, 0.715, 0.835);
            col = vec4<f32>(mix(col.rgb, coast_line, land_near_water * 0.28 * shore_str), 1.0);
        }
    }

    // Whisper-quiet zoom-adaptive cartographic coordinate grid (500 m / 1000 m).
    let grid_str = v.size.z;
    if (grid_str > 0.001) {
        let spacing = select(1000.0, 500.0, v.view.z >= 0.45);
        let gx = abs(fract(world.x / spacing + 0.5) - 0.5) * spacing * v.view.z;
        let gz = abs(fract(world.y / spacing + 0.5) - 0.5) * spacing * v.view.z;
        let line = 1.0 - smoothstep(0.35, 1.15, min(gx, gz));
        let grid_col = vec3<f32>(0.647, 0.753, 0.863);
        col = vec4<f32>(mix(col.rgb, grid_col, line * 0.036 * grid_str), 1.0);
    }

    return vec4<f32>(col.rgb, 1.0);
}

@vertex
fn vs_mesh(
    @location(0) pos: vec2<f32>,
    @location(1) dir: vec2<f32>,
    @location(2) ext: vec2<f32>,
    @location(3) kind: u32,
    @location(4) seg_len: f32,
) -> FOut {
    var o: FOut;
    // Bit 4 marks an underground road. The low four bits are the palette class
    // (0 buildings, 1-6 road classes, 8-13 the marks of the underground railway
    // and the garages).
    let road_class = kind & 15u;
    let w = pal.widths[road_class];
    let hw = max(w.x, 0.5 * w.y / v.view.z);
    let aa_pad = 1.0 / max(v.view.z, 1e-4);
    let hw_pad = hw + aa_pad;
    let perp = vec2<f32>(-dir.y, dir.x);
    let p = select(pos, pos + dir * ext.x * hw_pad + perp * ext.y * hw_pad, seg_len >= 0.0);
    let d = (p - v.view.xy) * v.view.z / (v.size.xy * 0.5);
    o.clip = vec4<f32>(d.x, -d.y, 0.0, 1.0);
    let c = pal.colors[road_class];
    let a = c.a * w.z * select(1.0, 0.6, (kind & 16u) != 0u);
    o.color = vec4<f32>(c.rgb * a, a);
    o.cap = vec2<f32>(select(-hw_pad, seg_len + hw_pad, ext.x > 0.0), ext.y * hw_pad);
    o.seg = vec2<f32>(seg_len, hw);
    return o;
}

@fragment
fn fs_mesh(i: FOut) -> @location(0) vec4<f32> {
    if (i.seg.x >= 0.0) {
        // Exact round-capped capsule SDF in world metres with screen-space AA.
        let cx = clamp(i.cap.x, 0.0, i.seg.x);
        let dist = length(vec2<f32>(i.cap.x - cx, i.cap.y));
        let aa = max(fwidth(dist), 0.75 / max(v.view.z, 1e-4));
        let cov = smoothstep(i.seg.y + aa * 0.55, i.seg.y - aa * 0.55, dist);
        if (cov <= 0.002) {
            discard;
        }
        return i.color * cov;
    }
    return i.color;
}
