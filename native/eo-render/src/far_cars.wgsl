// (`--far-car-lights`, far_cars.rs) moving cars' lamps past the range where the
// simulated cars draw their own, appended to draw.wgsl and the look's WGSL.
// Two sprites a car, its headlamps and its tail lamps, carried along its lane
// by the world clock: the lamp's intensity toward the eye (bright ahead, red
// and weak behind) spread over a few pixels, through the fog, additive in the
// HDR target, tested against the city's depth.

struct FcCar {
    // x first road point, y points, z metres along at clock 0, w speed m/s
    a: vec4<f32>,
    // x length m, y the hour share below which it is out (0..1), z halogen (1) or LED (0), w on a deck (1)
    b: vec4<f32>,
};

struct FcParams {
    // x near fade start, y fade done, z sprite radius px, w clock s
    range: vec4<f32>,
    // x pixel metres per metre of depth, y the hour's share of peak traffic, z trail s, w gain
    px: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> fc_points: array<vec4<f32>>;
@group(2) @binding(1) var<storage, read> fc_cars: array<FcCar>;
@group(2) @binding(2) var<uniform> fc: FcParams;

struct FcOut {
    @builtin(position) clip: vec4<f32>,
    // x across, y along the streak, in sprite radii
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) rad: vec3<f32>,
    @location(2) @interpolate(flat) half_len: f32,
};

fn fc_at(car: FcCar, s: f32) -> vec3<f32> {
    let n = u32(car.a.y);
    let u = clamp(s / car.b.x, 0.0, 1.0) * f32(n - 1u);
    let k = min(u32(u), n - 2u);
    let first = u32(car.a.x);
    return mix(fc_points[first + k].xyz, fc_points[first + k + 1u].xyz, u - f32(k));
}

@vertex
fn far_car_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> FcOut {
    var out: FcOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let lamps_on = skyu.night.x;
    if (lamps_on <= 0.0 || !sky_on(skyu.flags.x, SKY_SPRITES)) {
        return out;
    }
    let car = fc_cars[ii >> 1u];
    if (car.b.y >= fc.px.y) {
        return out;
    }
    let tail = (ii & 1u) == 1u;
    let len = car.b.x;
    let s = (car.a.z + car.a.w * fc.range.w) % len;
    let here = fc_at(car, s);
    let spacing = len / f32(u32(car.a.y) - 1u);
    let ahead = fc_at(car, min(s + spacing * 0.5, len)) - fc_at(car, max(s - spacing * 0.5, 0.0));
    let fwd = normalize(ahead + vec3<f32>(1e-5, 0.0, 0.0));
    let end = select(2.2, -2.2, tail);
    let p = here + fwd * end + vec3<f32>(0.0, 0.7, 0.0);
    let rel = p - look.cam_pos.xyz;
    let d = length(rel);
    let z = dot(rel, look.cam_fwd.xyz);
    // from below a deck its own slab hides the lamps standing on it; a sprite a few
    // metres wide at a kilometre showed under the slab's edge all the same
    if (car.b.w > 0.5 && look.cam_pos.y < p.y - 2.0) {
        return out;
    }
    if (d < fc.range.x || z < 1.0) {
        return out;
    }
    let fade = smoothstep(fc.range.x, fc.range.y, d);
    let px_m = z * fc.px.x;
    let r_m = fc.range.z * px_m;
    // Toward the eye: 1 dead ahead of the car, -1 dead behind.
    let facing = dot(-rel / d, fwd);
    var candela: f32;
    var color: vec3<f32>;
    // how far above the lamp the eye is: a dipped beam is cut off above level.
    let high = 1.0 - 0.7 * smoothstep(0.03, 0.4, -rel.y / d);
    if (tail) {
        // two tail lamps at a few candela each, a brake lamp now and then;
        // nearly nothing from the side.
        candela = 3.0 + 22.0 * max(-facing, 0.0);
        color = vec3<f32>(1.0, 0.035, 0.015);
    } else {
        // two dipped headlamps: a few hundred candela toward an eye ahead and
        // level, little from above, and next to nothing from the side.
        let f = max(facing, 0.0);
        candela = 6.0 + 700.0 * f * f * f * f * high;
        color = select(vec3<f32>(1.0, 0.91, 0.78), vec3<f32>(1.0, 0.76, 0.48), car.b.z > 0.5);
    }
    if (skyu.fog2.z > 0.0) {
        // (`--night-colors`) halogen (3200 K) and LED (5500 K) headlamps, and in slow traffic a
        // third of the cars on their brakes (shares inferred)
        let pick = sky_night_hash(f32(ii >> 1u), 3.0);
        if (!tail) {
            color = select(vec3<f32>(1.0, 0.66, 0.30), vec3<f32>(0.95, 0.93, 0.88), pick < 0.3);
        } else {
            // a busy street from a hill is red on the side driving away
            candela = candela * select(2.5, 6.0, pick > 0.66);
        }
    }
    // a lamp's candela is its luminance: a red lamp is as many candela as a white one.
    color = color / max(dot(color, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
    let intensity = candela * fc.px.w * skyu.bloom_w2.z * lamps_on;
    if (intensity <= 0.0) {
        return out;
    }
    var vd = z;
    if (skyu.flags.x != 0u) {
        let u = max(abs(p.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    let trans = 1.0 - lk_smooth(look.fog.x, look.fog.y, vd);
    // The streak of an open shutter: back along the road the metres the car
    // went in `trail` seconds, the same energy spread over it.
    let tail_end = p - fwd * (car.a.w * fc.px.z);
    let head_clip = frame.view_proj * vec4<f32>(p, 1.0);
    let tail_clip = frame.view_proj * vec4<f32>(tail_end, 1.0);
    let ray = rel / d;
    let along3 = (p - tail_end) - ray * dot(p - tail_end, ray);
    let len_m = select(0.0, length(along3), tail_clip.w > 0.1);
    var right = normalize(cross(look.cam_fwd.xyz, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-6, 0.0, 0.0));
    if (len_m > 0.5 * r_m) {
        right = along3 / len_m;
    }
    let up = normalize(cross(right, look.cam_fwd.xyz));
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = k[vi % 6u];
    let stretch = 0.5 * len_m / r_m;
    let centre = p - right * (0.5 * len_m);
    let w = centre + right * (c.x * (stretch + 1.0) * r_m) + up * (c.y * r_m);
    out.clip = frame.view_proj * vec4<f32>(w, 1.0);
    out.uv = vec2<f32>(c.x * (stretch + 1.0), c.y);
    out.half_len = stretch;
    // Over the sprite's area: a Gaussian disc (0.317 pi r^2), and along the
    // streak its cross-section (1.02 r) times the streak's length.
    let area = 3.14159265 * r_m * r_m * 0.317 + 1.02 * r_m * len_m;
    out.rad = color * (intensity / max(area, 1e-4)) * trans * fade;
    return out;
}

@fragment
fn far_car_fs(in: FcOut) -> @location(0) vec4<f32> {
    let x = max(abs(in.uv.x) - in.half_len, 0.0);
    let r2 = x * x + in.uv.y * in.uv.y;
    if (r2 > 1.0) {
        discard;
    }
    return vec4<f32>(in.rad * exp(-3.0 * r2), 0.0);
}
