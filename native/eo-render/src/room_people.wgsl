// (`--room-people`) People in the rooms behind the glass (room_people.rs, which writes the tables
// above): cards of figures drawn beforehand from every 30 degrees, with normals and depth, in the
// last layers of the room atlas. Shared by the painted rooms (rooms.wgsl) and the near 3D ones
// (hybrid_rooms_draw.wgsl), which light what `rp_meet` finds as they light their furniture.
//
// Room space, metres: x along the room from the wall where the pane's x starts, y over the floor,
// z into the room from the glass. The eye is outside, at z < 0. A window's people stand in a room of
// its own (`rp_behind`), the same wherever it is seen from; what is drawn round them only hides them.

const RP_FAR_M: vec2<f32> = vec2<f32>(110.0, 160.0); // fades out: a figure is then under 12 px tall at 1080p
const RP_VIEW: f32 = 0.52359878;                     // 30 degrees between two views

struct RpRoom {
    enter: vec3<f32>,  // where the eye's ray meets the glass
    dir: vec3<f32>,
    size: vec3<f32>,
    pane: vec2<f32>,   // the window's two edges, x
    key: u32,          // the room's own draw
    kind: u32,         // 0 home, 1 shop, 2 office, 3 lobby
    lit: f32,          // its lamps are on
    dusk: f32,         // 0 by day, 1 after dark
    reach: f32,        // metres from the eye to the glass along the ray
    // a stretch of an open office floor or of a wide window: its number and width (0: one room), how
    // many of them a walker crosses, and 1 where the last of those is the end of the room
    cell: vec4<f32>,
    lo: vec3<f32>,     // the walls, floor and ceiling as drawn
    hi: vec3<f32>,
};

struct RpSeen {
    a: f32,            // coverage; 0: nobody
    p: vec3<f32>,
    n: vec3<f32>,
    alb: vec3<f32>,
    day: vec3<f32>,    // the light it gives back, filled in by the caller
    night: vec3<f32>,
    lamp: vec3<f32>,
};

struct RpBody {
    a: f32,
    who: u32,          // this visitor's own draw
    at: vec2<f32>,     // x and z
    face: vec2<f32>,
    fig: u32,
    cycle: f32,        // a walker's steps so far, in cycles (below 0: standing or sitting still)
};

// where the last `rp_meet` found people standing (x, z, how much), and what `rp_over` drew
var<private> rp_feet: array<vec3<f32>, 3>;
var<private> rp_shown: f32 = 0.0;

fn rp_one(group: vec2<u32>, roll: f32) -> u32 {
    return group.x + min(u32(roll * f32(group.y)), group.y - 1u);
}

// the unit vector `turn` radians from facing the window
fn rp_face(turn: f32) -> vec2<f32> {
    return vec2<f32>(sin(turn), -cos(turn));
}

// the first of the figures' layers (none below RP_ROOM_LAYERS: the pictures are not there)
fn rp_layer() -> i32 {
    return i32(textureNumLayers(rm_atlas)) - RP_LAYERS;
}

// the floor under a window's foot and the ceiling over its head, by kind (rooms.wgsl `rm_hybrid_room`)
const RP_SILL = array<f32, 4>(0.75, 0.25, 0.75, 0.12);
const RP_HEAD = array<f32, 4>(0.32, 0.65, 0.32, 0.95);

// The room behind the window `w`, seen along `dir` from `reach` metres away: as the painted rooms are
// built round their pane (rooms.wgsl `rm_hybrid_room`: the same sills and side walls), of one depth.
fn rp_behind(w: WiWin, dir: vec3<f32>, reach: f32) -> RpRoom {
    let sill = RP_SILL[w.kind];
    var pad = clamp(w.size.x * 0.45, 0.45, 1.6);
    if (w.kind == 1u) { pad = 0.55; }
    if (w.kind == 3u) { pad = clamp(w.size.x * 0.55, 0.7, 2.0); }
    var r: RpRoom;
    r.enter = vec3<f32>(w.at.x + pad, w.at.y + sill, 0.0);
    r.dir = dir;
    r.size = vec3<f32>(max(w.size.x + 2.0 * pad, 2.2), max(w.size.y + sill + RP_HEAD[w.kind], 2.2), WI_DEPTH[w.kind]);
    r.pane = vec2<f32>(pad, pad + w.size.x);
    r.key = w.key;
    r.kind = w.kind;
    // nobody in a shop to let, or shut
    r.lit = select(w.lit, 0.0, w.empty);
    r.dusk = select(clamp(look.rooms_env.x, 0.0, 1.0), 1.0, w.empty);
    r.reach = reach;
    r.cell = select(vec4<f32>(0.0), vec4<f32>(w.cell.x, w.size.x, w.cell.y, 1.0), w.cell.y > 1.5);
    r.lo = vec3<f32>(0.0);
    r.hi = r.size;
    return r;
}

// people to expect in the room at this hour
fn rp_expect(r: RpRoom) -> f32 {
    let q = bh_hour();
    let h = mix(RP_HOURS[u32(q.x)], RP_HOURS[u32(q.y)], q.z);
    // (a home's or a lobby's people are shared between the stretches of a wide window)
    let whole = select(1.0, 1.0 / max(r.cell.z, 1.0), r.cell.w > 0.5);
    var day = h.x * whole;
    var dark = RP_LIT_HOME * whole;
    if (r.kind == 1u) {
        day = h.z * clamp((r.pane.y - r.pane.x) / 4.0, 0.4, 1.5);
        dark = day;
    } else if (r.kind == 2u) {
        let wide = clamp((r.pane.y - r.pane.x) / 3.0, 0.4, 1.5);
        day = h.y * wide;
        dark = h.w * wide;
    } else if (r.kind == 3u) {
        day = RP_LOBBY.x * whole;
        dark = RP_LOBBY.y * whole;
    }
    return mix(day, dark * r.lit, r.dusk);
}

// Who is in place `slot` of the room, where, and how far through their stay. Places 0 and 1 hold
// someone for 5 to 20 minutes, who walks in from the nearer side wall and out again; place 2 is
// someone passing. The clock runs round every hour, which every stay divides.
fn rp_body(r: RpRoom, room_key: u32, slot: u32, expect: f32, shift: f32) -> RpBody {
    var b: RpBody;
    b.a = 0.0;
    let pick = u32(bh_r(room_key, 1u + slot) * 4.0);
    let passing = slot == 2u;
    let stay = select(300.0 * f32(pick + 1u), 20.0 * f32(min(pick, 2u) + 1u), passing);
    let clock = skyu.wet.w + bh_r(room_key, 5u + slot) * stay;
    let turn = floor(clock / stay);
    let s = clock - turn * stay;
    let who = bh_key(room_key, 16u + slot + 8u * (u32(turn) % u32(3600.0 / stay + 0.5)));
    let share = select(select(0.32, 0.5, slot == 0u), 0.18, passing);
    b.who = who;
    b.a = clamp((expect * share - bh_r(who, 0u)) * 50.0, 0.0, 1.0);
    if (b.a <= 0.0) {
        return b;
    }
    let floor_open = r.cell.y > 0.0;
    let D = r.size.z;
    // just behind the atlas's front and middle furniture (rooms.wgsl RM_HYB_CARD_Z)
    let z_front = min(D * 0.14 + 0.35, D - 0.6);
    let z_mid = min(D * 0.42 + 0.40, D - 0.6);
    let side = select(-1.0, 1.0, bh_r(who, 1u) < 0.5);
    let roll = bh_r(who, 2u);
    let lean = bh_r(who, 3u) - 0.5;
    var z = select(z_mid, z_front, slot == 0u);
    var turn_to = side * (1.571 + lean);
    if (passing) {
        // across the room, or along its cells
        let man = bh_r(who, 4u) < 0.5;
        let walk = RP_WALKS[select(0u, 1u, man)];
        let run = max(r.cell.z, 1.0);
        let track = select(r.size.x + 0.7, run * r.cell.y, floor_open);
        let gone = s * walk.y;
        if (gone > track) {
            b.a = 0.0;
            return b;
        }
        let x0 = select(-0.35, r.pane.x + (floor(r.cell.x / run) * run - r.cell.x) * r.cell.y, floor_open);
        b.at = vec2<f32>(x0 + select(track - gone, gone, side > 0.0), mix(z_front, z_mid, 0.5 + 0.5 * lean) + 0.3);
        b.face = vec2<f32>(side, 0.0);
        b.fig = RP_WALK.x + select(0u, 1u, man);
        b.cycle = gone / walk.x;
        // in and out of sight over a step, where there is no wall to come from
        b.a = b.a * clamp(min(gone, track - gone) * select(3.0, 1.5, floor_open), 0.0, 1.0);
        return b;
    }
    var fig = rp_one(RP_STAND, roll);
    if (r.kind == 0u) {
        let q = bh_hour();
        let sit = mix(RP_SITTING[u32(q.x)], RP_SITTING[u32(q.y)], q.z);
        let doing = bh_r(who, 5u);
        if (doing < sit * 0.85) {
            fig = rp_one(RP_SOFA, roll);
        } else if (doing < sit) {
            fig = rp_one(RP_TABLE, roll);
        } else if (doing < sit + (1.0 - sit) * 0.35) {
            fig = rp_one(RP_COOK, roll);
            turn_to = 3.1416 + 1.4 * lean;
        } else if (bh_r(who, 6u) < 0.4) {
            z = min(mix(0.6, 1.2, bh_r(who, 7u)), D - 0.6); // at the window, looking out
            turn_to = 1.4 * lean;
        } else {
            turn_to = 6.2832 * lean;
        }
    } else if (r.kind == 2u) {
        if (bh_r(who, 5u) < 0.78) {
            // at a desk: side on to the glass, or now and then with the back to it
            fig = rp_one(RP_DESK, roll);
            turn_to = select(side * (1.571 + 0.5 * lean), 3.1416 + 0.5 * lean, bh_r(who, 6u) < 0.2);
        } else {
            fig = rp_one(RP_TALK, roll);
            turn_to = 6.2832 * lean;
        }
    } else {
        if (roll > 0.7) {
            fig = rp_one(RP_TALK, (roll - 0.7) / 0.3);
        }
        z = mix(0.9, max(min(D - 0.8, 5.0), 1.0), bh_r(who, 7u));
        turn_to = 6.2832 * lean;
    }
    // within what the window shows, clear of the side walls
    var span = vec2<f32>(max(r.pane.x - 0.3, 0.5), min(r.pane.y + 0.3, r.size.x - 0.5));
    if (floor_open) {
        span = vec2<f32>(r.pane.x + shift + 0.55, r.pane.x + shift + r.cell.y - 0.55);
    }
    let x = select(mix(span.x, span.y, bh_r(who, 8u)), 0.5 * (span.x + span.y), span.x > span.y);
    b.at = vec2<f32>(x, z);
    b.face = rp_face(turn_to);
    b.fig = fig;
    b.cycle = -1.0;
    if (floor_open) {
        b.a = b.a * clamp(min(s, stay - s), 0.0, 1.0);
        return b;
    }
    // on the way in or out, by the nearer side wall
    let left = x < 0.5 * r.size.x;
    let way = select(r.size.x - x, x, left) + 0.35;
    let man = u32(RP_FIGS[fig].w);
    let walk = RP_WALKS[man];
    let still_to_go = way - s * walk.y;
    let gone = way - (stay - s) * walk.y;
    if (still_to_go > 0.0 || gone > 0.0) {
        let off = max(still_to_go, gone);
        let out = select(1.0, -1.0, left);
        b.at.x = x + out * off;
        b.face = vec2<f32>(select(out, -out, still_to_go > 0.0), 0.0);
        b.fig = RP_WALK.x + man;
        b.cycle = select(gone, way - still_to_go, still_to_go > 0.0) / walk.x;
        // (a near room may go on past the painted one's wall)
        b.a = b.a * clamp(1.0 + 3.0 * min(b.at.x, r.size.x - b.at.x), 0.0, 1.0);
    }
    return b;
}

// a place in a figure's cell, held half a texel inside it at the level read
fn rp_uv(cell: i32, uv: vec2<f32>, lod: f32) -> vec2<f32> {
    let size = vec2<f32>(0.25, 0.5);
    let pad = vec2<f32>(0.5 * exp2(ceil(lod)) / f32(textureDimensions(rm_atlas).x));
    let corner = vec2<f32>(f32(cell % 4), f32((cell / 4) % 2)) * size;
    return corner + clamp(uv * size, pad, size - pad);
}

// What the eye's ray (`d` a unit vector) meets of the figure: nothing, or its surface with the
// room's light still to come.
fn rp_card(r: RpRoom, d: vec3<f32>, b: RpBody) -> RpSeen {
    var o: RpSeen;
    o.a = 0.0;
    let who = b.who;
    let fig = RP_FIGS[b.fig];
    let life = mix(0.95, 1.05, bh_r(who, 9u)); // estimate: a tenth from the shortest to the tallest
    let w = fig.y * life;
    // the view nearest to the eye's own side of the figure
    let eye = r.enter.xz - d.xz * r.reach;
    let to_eye = normalize(eye - b.at);
    let left = vec2<f32>(-b.face.y, b.face.x);
    let angle = atan2(dot(to_eye, left), dot(to_eye, b.face));
    var side = 1.0;
    var view = i32(round(angle / RP_VIEW));
    var cell = i32(fig.x);
    if (b.cycle >= 0.0) {
        // a walker is drawn from its left side, 60 to 120 degrees: its right is the mirror image
        side = select(-1.0, 1.0, angle >= 0.0);
        view = clamp(abs(view), 2, 4);
        cell = cell + (view - 2) + 3 * (i32(b.cycle * f32(RP_PHASES)) % RP_PHASES);
    } else {
        cell = cell + (view + 12) % 12;
    }
    let ang = f32(view) * RP_VIEW;
    let toward = b.face * cos(ang) + left * (sin(ang) * side);
    let across = vec2<f32>(-toward.y, toward.x);
    let den = dot(d.xz, toward);
    if (den > -0.05) {
        return o;
    }
    var t = dot(b.at - r.enter.xz, toward) / den;
    var h = r.enter + d * t;
    var uv = vec2<f32>(0.5 + side * dot(h.xz - b.at, across) / w, 1.0 - h.y / (2.0 * w));
    if (t <= 0.0 || max(abs(uv.x - 0.5), abs(uv.y - 0.5)) > 0.5) {
        return o;
    }
    // nobody holds quite still. estimate: a centimetre at the head, over a few seconds
    let high = clamp(h.y / 1.7, 0.0, 1.0);
    let sway = 0.008 * sin(skyu.wet.w * 0.83 + 6.28 * bh_r(who, 10u)) + 0.006 * sin(skyu.wet.w * 0.31 + 6.28 * bh_r(who, 11u));
    let lean = side * sway * high * high / w;
    uv.x = uv.x + lean;
    let layer = rp_layer() + cell / 8;
    let texels = 0.25 * f32(textureDimensions(rm_atlas).x);
    let lod = clamp(log2(max((r.reach + t) * look.rooms_work.y * texels / w, 1.0)), 0.0, 5.0);
    if (r.reach < 60.0) {
        // one step of depth: the figure turns with the eye between two views, not at them
        let relief = (textureSampleLevel(rm_atlas_nrd, kit_sampler, rp_uv(cell, uv, lod), layer, lod).b - 0.5) * RP_DEPTH * fig.z * life;
        t = t + relief / den;
        h = r.enter + d * t;
        uv = vec2<f32>(0.5 + side * dot(h.xz - b.at, across) / w + lean, 1.0 - h.y / (2.0 * w));
    }
    let inside = min(min(h.x - r.lo.x, r.hi.x - h.x), min(min(h.y - r.lo.y, r.hi.y - h.y), min(h.z - max(r.lo.z, 0.1), r.hi.z - h.z)));
    if (inside < 0.0) {
        return o;
    }
    let c = textureSampleLevel(rm_atlas, kit_sampler, rp_uv(cell, uv, lod), layer, lod);
    o.a = c.a * b.a * (1.0 - smoothstep(RP_FAR_M.x, RP_FAR_M.y, r.reach));
    if (o.a <= 0.02) {
        return o;
    }
    let g = textureSampleLevel(rm_atlas_nrd, kit_sampler, rp_uv(cell, uv, lod), layer, lod);
    let xy = g.rg * 2.0 - vec2<f32>(1.0);
    let level_n = across * (xy.x * side) + toward * sqrt(max(1.0 - dot(xy, xy), 0.0));
    o.n = normalize(vec3<f32>(level_n.x, xy.y, level_n.y));
    o.p = h;
    // the clothes in another colour, as light or dark as they are, so that one figure is many people.
    // estimate: a plain wardrobe, four in ten as drawn
    let dye = bh_r(who, 12u);
    var cloth = vec3<f32>(1.0);
    if (dye > 0.88) {
        cloth = vec3<f32>(1.75, 0.80, 0.72); // brick, wine
    } else if (dye > 0.76) {
        cloth = vec3<f32>(0.92, 1.08, 0.72); // olive
    } else if (dye > 0.64) {
        cloth = vec3<f32>(1.22, 0.98, 0.68); // tan
    } else if (dye > 0.4) {
        cloth = vec3<f32>(0.62, 0.95, 1.75); // blue
    }
    let level = dot(c.rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) * mix(0.75, 1.3, bh_r(who, 13u));
    o.alb = mix(c.rgb, min(cloth * level, vec3<f32>(0.85)), g.a * select(0.0, 0.8, dye > 0.4));
    return o;
}

// Whoever the ray meets first in the room.
fn rp_meet(r: RpRoom) -> RpSeen {
    var best: RpSeen;
    best.a = 0.0;
    rp_shown = 0.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        rp_feet[i] = vec3<f32>(0.0);
    }
    if (r.reach >= RP_FAR_M.y || r.dir.z <= 0.0 || rp_layer() < RP_ROOM_LAYERS) {
        return best;
    }
    let expect = rp_expect(r);
    if (expect <= 0.0) {
        return best;
    }
    let d = normalize(r.dir);
    let slope = d.x / d.z;
    for (var slot = 0u; slot < 3u; slot = slot + 1u) {
        var key = r.key;
        var shift = 0.0;
        if (r.cell.y > 0.0) {
            // an open floor's people belong to the cell they sit in, seen through any pane beside it
            let z = r.size.z * select(0.42, 0.14, slot == 0u) + 0.38;
            var step_to = floor((r.enter.x + slope * (z - r.enter.z) - r.pane.x) / r.cell.y);
            if (r.cell.w > 0.5) { step_to = clamp(step_to, -r.cell.x, r.cell.z - 1.0 - r.cell.x); }
            let cell = r.cell.x + step_to;
            shift = step_to * r.cell.y;
            key = bh_key(r.key, bitcast<u32>(i32(select(cell, floor(r.cell.x / max(r.cell.z, 1.0)), slot == 2u))));
        }
        var b = rp_body(r, key, slot, expect, shift);
        if (b.a <= 0.0) {
            continue;
        }
        b.at.y = min(b.at.y, r.hi.z - 0.6); // (the room drawn may be a shallow one)
        rp_feet[slot] = vec3<f32>(b.at, b.a);
        // most rays pass well clear of the figure
        if (abs(r.enter.x + slope * (b.at.y - r.enter.z) - b.at.x) > 0.75 + 0.7 * abs(slope)) {
            continue;
        }
        let o = rp_card(r, d, b);
        if (o.a > 0.02 && ((best.a < 0.5 && o.a > best.a) || (o.a >= 0.5 && o.p.z < best.p.z))) {
            best = o;
        }
    }
    return best;
}

// What `rp_meet` found, moved by `by` metres: into the space of the room drawn.
fn rp_shift(who: ptr<function, RpSeen>, by: vec3<f32>) {
    (*who).p = (*who).p + by;
    for (var i = 0u; i < 3u; i = i + 1u) {
        rp_feet[i] = rp_feet[i] + vec3<f32>(by.x, by.z, 0.0);
    }
}

// The shade people stand in, on the floor at `q` (x, z): the light their feet and legs keep off it.
fn rp_floor(q: vec2<f32>) -> f32 {
    var k = 1.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let d = q - rp_feet[i].xy;
        k = k * (1.0 - 0.55 * rp_feet[i].z * exp(-dot(d, d) / 0.09));
    }
    return k;
}

// `who` over what lies behind, front to back, as rooms.wgsl adds up its cards; drawn once.
fn rp_over(
    who: ptr<function, RpSeen>,
    depth: f32,
    day: ptr<function, vec3<f32>>,
    night: ptr<function, vec3<f32>>,
    alb: ptr<function, vec3<f32>>,
    lamp: ptr<function, vec3<f32>>,
    cover: ptr<function, f32>,
) {
    let w = (1.0 - *cover) * (*who).a;
    *day = *day + (*who).day * w;
    *night = *night + (*who).night * w;
    *alb = *alb + (*who).alb * (mix(0.94, 0.50, sqrt(clamp((*who).p.z / depth, 0.0, 1.0))) * w);
    *lamp = *lamp + (*who).lamp * w;
    *cover = *cover + w;
    rp_shown = w;
    (*who).a = 0.0;
}
