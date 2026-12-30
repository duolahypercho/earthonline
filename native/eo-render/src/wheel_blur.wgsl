// `--wheel-blur` (wheel_blur.rs): what motion_blur.wgsl adds for turning wheels.
//
// The blur smears a pixel along one straight line. A wheel at 30 m/s turns some 86 degrees in a
// sixtieth of a second, so its points move on arcs. Here a wheel is a disc with its tyre's width.
// A pixel on it gathers the colours its place sees while the shutter is open: the point there at
// time `s` is now on the wheel turned back by `s` and carried back by the car. `s` runs from -1
// to 1, as the blur's straight lines do: a pixel's speed there is what it moves in half that time.

const WB_MAX: u32 = 48u;
const WB_FLAG: u32 = 0x10000u;
// The disc's face is the outermost part of the wheel, so a pixel nearer than this in front of it
// is something else: a fender, a person.
const WB_FACE_SLACK_M: f32 = 0.012;
const WB_TREAD_SLACK_M: f32 = 0.02;
// The lowest of a wheel that is blurred stands this far off the road: the road and the wheel's
// shadow at the contact patch are inside the tread slack and would smear with the tyre.
const WB_ROAD_M: f32 = 0.015;
// A car that squats under power sinks its hub some centimetres, so the road under the tyre rises
// into the tyre's measured circle. This low over the tyre's foot a surface that faces the car's up
// is the road: a tyre's side faces out there and its tread down.
const WB_FOOT_M: f32 = 0.1;
const WB_FACES_UP: f32 = 0.6;
// Inside this share of the radius a rim is open, and what shows through it belongs to the wheel.
const WB_OPEN: f32 = 0.75;
// What hides the wheel from no further in front of it is the car's own body.
const WB_BODY_M: f32 = 0.5;
const WB_MAX_TAPS: f32 = 48.0;
// A wheel's turn in one frame (rad) from which its spokes start to close into a disc, and at
// which the disc is whole. Past half the angle between two spokes a frame the eye sees the
// wheel run backward: 36 degrees for five spokes, 18 for ten. The camera's own shutter smears
// a quarter turn of that either way, which leaves the spokes plain.
const WB_DISC_FROM: f32 = 0.2094; // 12 degrees
const WB_DISC_FULL: f32 = 0.6283; // 36 degrees

struct WbWheel {
    // xyz the centre from the eye (m), w the tyre's radius
    hub: vec4<f32>,
    // xyz the axle the wheel turns about (unit, to the car's left), w half the tyre's width
    axle: vec4<f32>,
    // x turn (rad/s), yzw the car's velocity (m/s)
    pace: vec4<f32>,
    // the pixels it can cover: x0 y0 x1 y1
    rect: vec4<f32>,
    // the still caliper: x the middle of its arc (rad from forward toward up), y half the
    // arc (0: none), z w its inner and outer radius
    cal: vec4<f32>,
    // x +1 on the car's left, -1 on its right; y how far out from the hub it reaches (m)
    cal_at: vec4<f32>,
};

struct WbWheels {
    // x how many, y 1: fast wheels close into discs
    head: vec4<u32>,
    // The eye's axes: a point's depth is dot(p, ahead). The other two reach the picture's right
    // and upper edge at 1 m; w is 1 / their length squared.
    ahead: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    list: array<WbWheel, WB_MAX>,
};

@group(0) @binding(11) var<uniform> wb: WbWheels;

struct WbHit {
    wheel: i32,
    // from the hub to the point (m), and whether it is on the disc's face
    at: vec3<f32>,
    face: bool,
};

fn wb_turned(v: vec3<f32>, axis: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

// Whether `there` (from the hub: a pixel's own surface) is the caliper or what stands
// behind it in its arc: it does not turn, so it stays sharp.
fn wb_still(there: vec3<f32>, axle: vec3<f32>, up: vec3<f32>, cal: vec4<f32>, cal_at: vec4<f32>) -> bool {
    let along = dot(there, axle);
    let flat = there - axle * along;
    let out = length(flat);
    // the cosine of the angle from the arc's middle, times the distance out
    let near = dot(flat, up) * sin(cal.x) + dot(flat, cross(axle, up)) * cos(cal.x);
    return cal.y > 0.0 && near >= out * cos(cal.y) && out >= cal.z - 0.008 && out <= cal.w + 0.008
        && along * cal_at.x <= cal_at.y + 0.008 && along * cal_at.x > -0.3;
}

// Where a pixel's ray (1 m deep) meets the wheel when the pixel's surface is `z` deep.
// xyz from the hub; w 1 on the face or seen through it, 2 on the tread, 0 not this wheel.
// `up` is the car's up (unit), the road `hub.w` below the hub along it.
fn wb_point(hub: vec4<f32>, axle: vec4<f32>, up: vec3<f32>, ray: vec3<f32>, z: f32) -> vec4<f32> {
    let there = ray * z - hub.xyz;
    let low = WB_ROAD_M - hub.w;
    let along = dot(there, axle.xyz);
    let out = length(there - axle.xyz * along);
    let solid = abs(along) <= axle.w + WB_TREAD_SLACK_M && out <= hub.w + WB_TREAD_SLACK_M && out >= 0.5 * hub.w;
    let side = select(1.0, -1.0, dot(hub.xyz, axle.xyz) > 0.0);
    let middle = hub.xyz + axle.xyz * (side * axle.w);
    let toward = dot(ray, axle.xyz);
    if (abs(toward) > 1e-4) {
        let deep = dot(middle, axle.xyz) / toward;
        let at = ray * deep - middle;
        // The tyre's shoulder is round, so near the rim of the face the road beside it shows.
        let reach = hub.w * select(WB_OPEN, 1.0, solid);
        if (deep > 0.0 && dot(at, at) <= reach * reach && z >= deep - WB_FACE_SLACK_M && dot(ray * z - hub.xyz, up) > low) {
            return vec4<f32>(ray * deep - hub.xyz, 1.0);
        }
    }
    return select(vec4<f32>(0.0), vec4<f32>(there, 2.0), solid && dot(there, up) > low);
}

// Half the arc a wheel's pixel gathers over, signed (rad): `spin` its turn this frame and
// `open` the shutter's share of it either way. With `disc` (`--no-wheel-disc` off) a fast
// wheel gathers the whole ring, whatever its spokes.
fn wb_half_turn(spin: f32, open: f32, disc: u32) -> f32 {
    let shutter = abs(spin) * open;
    let whole = 3.14159265 * smoothstep(WB_DISC_FROM, WB_DISC_FULL, abs(spin)) * f32(min(disc, 1u));
    return sign(spin) * min(max(shutter, whole), 3.14159265);
}

// Where the point that passes `at` at time `s` of the open shutter is now.
fn wb_now(at: vec3<f32>, axis: vec3<f32>, turn: f32, moved: vec3<f32>, s: f32) -> vec3<f32> {
    return wb_turned(at - moved * s, axis, -turn * s);
}

fn wb_ray(px: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(px.x * mb.size.z * 2.0 - 1.0, 1.0 - px.y * mb.size.w * 2.0);
    return wb.ahead.xyz + wb.right.xyz * ndc.x + wb.up.xyz * ndc.y;
}

// The pixel (whole and part) of a point from the eye; its depth in z.
fn wb_pixel(p: vec3<f32>) -> vec3<f32> {
    let z = max(dot(p, wb.ahead.xyz), 1e-3);
    let ndc = vec2<f32>(dot(p, wb.right.xyz) * wb.right.w, dot(p, wb.up.xyz) * wb.up.w) / z;
    return vec3<f32>((ndc.x * 0.5 + 0.5) * mb.size.x, (0.5 - ndc.y * 0.5) * mb.size.y, z);
}

fn wb_find(px: vec2<f32>, z: f32) -> WbHit {
    var best = WbHit(-1, vec3<f32>(0.0), false);
    var near = 1e9;
    let ray = wb_ray(px);
    for (var i = 0u; i < min(wb.head.x, WB_MAX); i = i + 1u) {
        let r = wb.list[i].rect;
        if (px.x < r.x || px.y < r.y || px.x > r.z || px.y > r.w) {
            continue;
        }
        let hub = wb.list[i].hub;
        // the car rolls along its forward, so this is its up, forwards and in reverse
        let pace = wb.list[i].pace;
        let up = normalize(cross(pace.yzw, wb.list[i].axle.xyz)) * sign(pace.x);
        if (wb_still(ray * z - hub.xyz, wb.list[i].axle.xyz, up, wb.list[i].cal, wb.list[i].cal_at)) {
            continue;
        }
        let hit = wb_point(hub, wb.list[i].axle, up, ray, z);
        let deep = dot(hub.xyz + hit.xyz, wb.ahead.xyz);
        if (hit.w > 0.0 && deep < near) {
            near = deep;
            best = WbHit(i32(i), hit.xyz, hit.w < 1.5);
        }
    }
    return best;
}

// How far the surface at `here` faces `up` (a cosine), from its neighbours' points (from the eye) to the left,
// right, above and below: of each pair the one nearer in depth, so an edge does not tilt it.
fn wb_faces_up(here: vec3<f32>, left: vec3<f32>, right: vec3<f32>, above: vec3<f32>, below: vec3<f32>, up: vec3<f32>) -> f32 {
    let l = here - left;
    let r = right - here;
    let a = here - above;
    let b = below - here;
    let x = select(r, l, dot(l, l) < dot(r, r));
    let y = select(b, a, dot(a, a) < dot(b, b));
    let n = cross(y, x);
    // toward the eye, whichever way the pair turned
    let facing = n * select(1.0, -1.0, dot(n, here) > 0.0);
    return dot(facing, up) / max(length(n), 1e-12);
}

// Whether pixel `p` shows the road at the foot of wheel `i`.
fn wb_road(p: vec2<i32>, i: i32) -> bool {
    let w = wb.list[i];
    let px = vec2<f32>(p) + 0.5;
    let here = wb_ray(px) * mb_view_depth(p);
    let up = normalize(cross(w.pace.yzw, w.axle.xyz)) * sign(w.pace.x);
    if (dot(here - w.hub.xyz, up) > WB_FOOT_M - w.hub.w) {
        return false;
    }
    // one texel of the depth, whatever the picture is drawn at
    let k = max(vec2<i32>(ceil(mb.size.xy / vec2<f32>(textureDimensions(mb_depth)))), vec2<i32>(1));
    let x = vec2<i32>(k.x, 0);
    let y = vec2<i32>(0, k.y);
    return wb_faces_up(here, wb_ray(px - vec2<f32>(x)) * mb_view_depth(p - x), wb_ray(px + vec2<f32>(x)) * mb_view_depth(p + x),
        wb_ray(px - vec2<f32>(y)) * mb_view_depth(p - y), wb_ray(px + vec2<f32>(y)) * mb_view_depth(p + y), up) > WB_FACES_UP;
}

// The hub's move on the screen while the shutter is open, held to the blur's longest.
fn wb_hub_px(i: i32) -> vec2<f32> {
    let hub = skyu.eye.xyz + wb.list[i].hub.xyz;
    let c = skyu.vp * vec4<f32>(hub, 1.0);
    let p = skyu.prev_vp * vec4<f32>(hub - wb.list[i].pace.yzw * skyu.taa.w, 1.0);
    if (c.w < 1e-3 || p.w < 1e-3) {
        return vec2<f32>(0.0);
    }
    let v = (c.xy / c.w - p.xy / p.w) * vec2<f32>(0.5, -0.5) * mb.size.xy * mb.tiles.z;
    return v * min(1.0, mb.tiles.w / max(length(v), 1e-3));
}

// The wheel's colour at `at` from the eye; w 0 where the picture shows something else there.
fn wb_tap(at: vec3<f32>, face: bool) -> vec4<f32> {
    let q = wb_pixel(at);
    let qi = vec2<i32>(floor(q.xy));
    if (any(qi < vec2<i32>(0)) || any(qi >= vec2<i32>(mb.size.xy)) || (textureLoad(mb_vel_px_in, qi, 0).r & WB_FLAG) == 0u) {
        return vec4<f32>(0.0);
    }
    // the tread's far half is behind the wheel
    if (!face && abs(mb_view_depth(qi) - q.z) > 0.08) {
        return vec4<f32>(0.0);
    }
    let c = max(textureLoad(mb_src, qi, 0).rgb, vec3<f32>(0.0));
    return select(vec4<f32>(c, 1.0), vec4<f32>(0.0), any(c != c));
}

// What a car that moves across the view shows at `at` from the eye in place of its wheel, whose
// face is `deep` there: its body or the road beside it. w 0 where the wheel is, and where
// something stands well in front of the car.
fn wb_beside(at: vec3<f32>, deep: f32) -> vec4<f32> {
    let qi = clamp(vec2<i32>(floor(wb_pixel(at).xy)), vec2<i32>(0), vec2<i32>(mb.size.xy) - vec2<i32>(1));
    if ((textureLoad(mb_vel_px_in, qi, 0).r & WB_FLAG) != 0u || mb_view_depth(qi) < deep - WB_BODY_M) {
        return vec4<f32>(0.0);
    }
    let c = max(textureLoad(mb_src, qi, 0).rgb, vec3<f32>(0.0));
    return select(vec4<f32>(c, 1.0), vec4<f32>(0.0), any(c != c));
}

// The light a wheel's pixel gathers. `moved_px` is the hub's move (`wb_hub_px`).
fn wb_gather(p: vec2<i32>, here: vec3<f32>, moved_px: vec2<f32>) -> vec3<f32> {
    let hit = wb_find(vec2<f32>(p) + 0.5, mb_view_depth(p));
    if (hit.wheel < 0) {
        return here;
    }
    let w = wb.list[hit.wheel];
    let full = 6.2831853;
    let turn = wb_half_turn(w.pace.x * skyu.taa.w, mb.tiles.z, wb.head.y);
    let deep = max(dot(w.hub.xyz + hit.at, wb.ahead.xyz), 1e-2);
    // metres to pixels at the wheel's depth, and the car's move as metres across the view
    let m_px = 0.5 * mb.size.y * sqrt(wb.up.w) / deep;
    let moved = (normalize(wb.right.xyz) * moved_px.x - normalize(wb.up.xyz) * moved_px.y) / m_px;
    let out = length(hit.at - w.axle.xyz * dot(hit.at, w.axle.xyz));
    let path = 2.0 * (out * abs(turn) * m_px + length(moved_px));
    if (path < MB_MIN_SPEED_PX) {
        return here;
    }
    // a tap each two pixels of the path; the noise hides the steps of a longer one
    let taps = clamp(ceil(path * 0.5), 2.0, WB_MAX_TAPS);
    let noise = sky_ign(vec2<f32>(p) + vec2<f32>(f32(skyu.flags.y & 15u) * 5.588238));
    // A fender or a post can hide a part of the arc. The rest of the ring stands in for it once
    // the wheel turns fast; without it a pixel beside the post keeps the one spoke it can see.
    let rest = smoothstep(0.0873, 0.698, 2.0 * abs(turn)); // 5 to 40 degrees
    let crosses = length(moved_px) >= MB_MIN_SPEED_PX;
    var sum = vec4<f32>(0.0);
    for (var i = 0.0; i < taps; i = i + 1.0) {
        let s = 2.0 * (i + noise) / taps - 1.0;
        if (crosses) {
            let beside = wb_beside(w.hub.xyz + hit.at - moved * s, deep);
            if (beside.w > 0.0) {
                sum = sum + beside;
                continue;
            }
        }
        var c = wb_tap(w.hub.xyz + wb_now(hit.at, w.axle.xyz, turn, moved, s), hit.face);
        if (c.w < 0.5 && rest > 0.0) {
            let u = fract((i + noise) * 0.61803399);
            let past = abs(turn) + max(full - 2.0 * abs(turn), 0.5 * full) * u;
            c = rest * wb_tap(w.hub.xyz + wb_turned(hit.at, w.axle.xyz, past), hit.face);
        }
        sum = sum + c;
    }
    return select(here, sum.rgb / max(sum.w, 1e-3), sum.w > 0.01);
}
