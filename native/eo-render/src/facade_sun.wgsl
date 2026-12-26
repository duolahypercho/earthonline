// (`--facade-sun`, facade_sun.rs) The sun that a tower's glass throws on the street and the buildings
// opposite. Every pane is a mirror: at a point in front of it the pane shows an image of the sun's disc,
// or a part of one, with the glass's measured reflectance at the sun's angle. So the light there is the
// sun's own, times that reflectance, times the size of the image against the sun's (a pane's tilt moves
// it, its pillow stretches it), times the share of the image inside the pane.

// The sun's disc, 0.53 degrees wide: its radius in radians.
const FSUN_DISC: f32 = 0.00465;
// A bar between two panes covers this much of them (far_box.wgsl `FB_MULLION_M`).
const FSUN_BAR_M: f32 = 0.06;
// estimate: next to a wall the height field's 9 m texel holds the wall itself, so the path is looked at
// from a texel and a half off on either end.
const FSUN_CLEAR_M: f32 = 14.0;

fn fsun_row(i: u32) -> vec4<f32> {
    return fa_ages[arrayLength(&fa_ages) - FSUN_ROWS + i];
}

// One axis of a pane's light, `x` metres from its middle: the pane is `half_m` to either side, its light
// `grow` times as wide, and the sun's disc blurs it by `blur`.
fn fsun_axis(x: f32, half_m: f32, grow: f32, blur: f32) -> f32 {
    let g = max(abs(grow), 0.001);
    let b = max(blur, 0.001);
    return max(min(x + b, half_m * g) - max(x - b, -half_m * g), 0.0) / (2.0 * b * g);
}

// The part of the beam that neither its way to the glass nor the glass's own way to the sun loses to a
// building: the city's height field (skyline_field.rs), or no further than across a street without one.
// sf:AAA_BUILDINGS|UNIFIED_REFLECT+
fn fsun_open(p: vec3<f32>, q: vec3<f32>, nf: vec3<f32>, l: vec3<f32>) -> f32 {
    let way = q - p;
    let run = length(way.xz);
    if (!sf_field_on()) { return 1.0 - smoothstep(45.0, 60.0, run); }
    var open = sf_sun_shadow(q, nf, l);
    let free = run - 2.0 * FSUN_CLEAR_M;
    for (var i = 0; i < 4 && free > 0.0 && open > 0.0; i++) {
        let at = (FSUN_CLEAR_M + free * (f32(i) + 0.5) * 0.25) / run;
        let top = textureSampleLevel(lx_skyline_field, lk_ao_samp, sf_field_uv(p.xz + way.xz * at), 0.5).r;
        open = min(open, clamp((p.y + way.y * at - top) / 4.5 + 0.5, 0.0, 1.0));
    }
    return open;
}
// sf:AAA_BUILDINGS|UNIFIED_REFLECT-
fn fsun_open(p: vec3<f32>, q: vec3<f32>, nf: vec3<f32>, l: vec3<f32>) -> f32 {
    return 1.0 - smoothstep(45.0, 60.0, length((q - p).xz));
}
// sf:end

// The panes' light where the flat facade's would come from `at` (along it, up): `m` the sun's slope
// against the facade, `off` the metres in front of it.
fn fsun_panes(grid: vec4<f32>, size: vec4<f32>, at: vec2<f32>, m: vec2<f32>, off: f32, blur: vec2<f32>) -> f32 {
    let mean = size.w / size.y;
    let half_m = 0.5 * vec2<f32>(max(size.x - FSUN_BAR_M, 0.1), size.w);
    // a slope of the glass moves its light by 2 off (slope + m (m . slope))
    let turn = 2.0 * off * (vec2<f32>(1.0) + m * m);
    // Past a street or two the panes' lights lie over one another, and only their mean is left.
    let widest = max(turn.x / half_m.x, turn.y / half_m.y) * GLASS_PANE_BOW;
    let fine = (1.0 - smoothstep(0.8, 1.6, widest)) * (1.0 - smoothstep(0.35, 0.7, max(blur.x / size.x, blur.y / size.y)));
    if (fine <= 0.0) { return mean; }
    let place = vec2<f32>(at.x - grid.w, at.y - size.z) / size.xy;
    let home = floor(place);
    let side = select(vec2<f32>(-1.0), vec2<f32>(1.0), place - home > vec2<f32>(0.5));
    var sum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let cell = home + side * vec2<f32>(f32(k & 1u), f32(k >> 1u));
        let low = vec2<f32>(grid.w, size.z) + cell * size.xy;
        // the pane's own tilt and pillow, as its reflection has them (rooms.wgsl `rm_pane_normal`)
        let corner = vec3<f32>(grid.y * grid.z + grid.x * low.x, low.y, grid.y * low.x - grid.x * grid.z);
        let h = rm_pane_draw(floor(corner * 2.0 + 0.5));
        let own = vec4<f32>(h, fract(h * 31.7 + 0.13), fract(h * 57.3 + 0.71), fract(h * 83.9 + 0.29));
        let tilt = glass_pane_slope(own, vec2<f32>(0.0), 0.0, 1.0, 0.0);
        let bow = glass_pane_slope(own, vec2<f32>(1.0, 0.0), 0.0, 1.0, 0.0).x - tilt.x;
        let x = at - low - vec2<f32>(0.5 * size.x, half_m.y) - 2.0 * off * (tilt + m * dot(m, tilt));
        let grow = vec2<f32>(1.0) + turn * bow / half_m;
        sum += fsun_axis(x.x, half_m.x, grow.x, blur.x) * fsun_axis(x.y, half_m.y, grow.y, blur.y);
    }
    return mix(mean, sum, fine);
}

// One facade's light at `p` against the open sun's on a plane that faces it; `foot` half a pixel there.
fn fsun_facade(first: u32, p: vec3<f32>, n: vec3<f32>, foot: f32) -> f32 {
    let grid = fsun_row(first); // the direction along it (x, z), its plane's distance, a bar's place
    let nf = vec3<f32>(grid.y, 0.0, -grid.x);
    let l = look.key_dir.xyz;
    let facing = dot(nf, l);
    let off = dot(p, nf) - grid.z;
    let back = l - nf * (2.0 * facing); // from here to the glass
    let incidence = dot(n, back);
    if (facing < 0.03 || off < 0.5 || incidence <= 0.0) { return 0.0; }
    let q = p + back * (off / facing);
    let at = vec2<f32>(dot(q.xz, grid.xy), q.y);
    let face = fsun_row(first + 2u); // from and to along it, from and to upwards
    let m = vec2<f32>(dot(l.xz, grid.xy), l.y) / facing;
    let blur = off * FSUN_DISC * sqrt((1.0 + dot(m, m)) * (vec2<f32>(1.0) + m * m)) + vec2<f32>(foot);
    let edge = clamp((at - face.xz) / (2.0 * blur) + 0.5, vec2<f32>(0.0), vec2<f32>(1.0))
             * clamp((face.yw - at) / (2.0 * blur) + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    if (edge.x * edge.y <= 0.0) { return 0.0; }
    let open = fsun_open(p, q, nf, l);
    if (open <= 0.0) { return 0.0; }
    let size = fsun_row(first + 1u); // a pane's width, a storey's height, a band's top, the glass over it
    let own = fsun_row(first + 3u);  // which glass and whose, and the facade's share of glass
    let code = u32(own.x);
    let mirrored = rw_glass_at(code & 7u, code >> 3u, facing).refl;
    return fsun_panes(grid, size, at, m, off, blur) * own.y * edge.x * edge.y * incidence * mirrored * open * sky_cloud_transmittance(q);
}

// All facades' light at `p` on a surface that faces `n`, against the open sun's on a plane that faces it.
fn facade_sun_at(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> f32 {
    let map = fsun_row(0u); // the cells' corner (x, z) and cells a metre
    if (map.z <= 0.0 || look.sun.y < 0.02) { return 0.0; }
    let at = (p.xz - map.xy) * map.z;
    let rim = min(min(at.x, at.y), FSUN_SIDE - max(at.x, at.y));
    if (rim <= 0.0) { return 0.0; }
    var cell = fsun_row(1u + u32(at.y) * u32(FSUN_SIDE) + u32(at.x));
    if (cell.x < 1.0) { return 0.0; }
    let foot = 0.5 * length(p - frame.cam_pos.xyz) * look.rooms_work.y / sqrt(max(dot(n, v), 0.1));
    var sum = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let first = u32(cell[k]);
        if (first == 0u) { break; }
        sum += fsun_facade(first, p, n, foot);
    }
    return sum * min(rim * 0.25, 1.0); // (the map's outer 64 m fade)
}
