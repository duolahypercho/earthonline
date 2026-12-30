// (`--room-people`, `--window-habits`) One window is one window, from across the street and from the
// pavement (window_identity.rs). The painted room behind a pane (rooms.wgsl `rm_kit_pane`) and the
// near 3D one (hybrid_rooms_draw.wgsl) both ask `wi_find` what lies behind the glass, so its people,
// lamps, covering and television stay as they are where the one gives way to the other.

struct WiWin {
    key: u32,          // the window's own draw; 0: none, and a room keeps the draws it has
    lamp: u32,         // the draw of its lamps: a home's room, a stretch of an office floor, a shop
    kind: u32,         // 0 home, 1 shop, 2 office, 3 lobby
    lit: f32,          // after dark, its lamps are on
    empty: bool,       // a shop to let, or one shut for the night
    glow: vec3<f32>,   // the colour of its shop light, where there is one
    at: vec2<f32>,     // the point looked through: along its cell, and up from the window's foot
    size: vec2<f32>,   // that cell: the window, or a stretch of a wide one
    cell: vec2<f32>,   // which stretch, of how many
};

// the window of the pane being drawn
var<private> wi: WiWin;

// How deep the people's room is by kind, metres: the painted rooms' usual depth (rooms.wgsl
// `rm_hybrid_room`). In a home nobody stands past 2.2 m of it, which the near rooms have too (3.6 m
// for most of them, as cooked); a shallower one draws them nearer. estimate
const WI_DEPTH = array<f32, 4>(4.1, 4.8, 7.5, 5.8);

// whole numbers from places, below zero too
fn wi_u(v: f32) -> u32 {
    return u32(floor(v) + 1048576.0);
}

fn wi_key2(key: u32, a: f32, b: f32) -> u32 {
    return bh_key(bh_key(key, wi_u(a)), wi_u(b));
}

// along a face, left to right from outside (as rooms.wgsl `rm_kit_pane` has it)
fn wi_along(ng: vec3<f32>) -> vec3<f32> {
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    return normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
}

// The pane key exists even in scenes without room occupants or schedules.
fn wi_address(code: vec2u, corner: vec3f, ng: vec3f, group: u32) -> u32 {
    let steps = code & vec2u(127u);
    if (max(steps.x, steps.y) >= 127u || min(steps.x, steps.y) == 0u) { return 0u; }
    let size = vec2f(steps) / 8.;
    let a = dot(corner, wi_along(ng));
    return max(bh_key(wi_key2(bh_key(group, 211u), a / size.x, corner.y / size.y), code.x | (code.y << 8u)), 1u);
}

struct WiPane {
    code: vec2u,
    corner: vec3f,
    local: vec2f,
}

fn wi_decode(pane: vec4f, pos: vec3f, ng: vec3f) -> WiPane {
    let b = u32(round(pane.z * 255.0));
    let nw = round(pane.w * 127.0);
    let tall = u32(abs(nw));
    let local = pane.xy * vec2<f32>(f32(b & 127u), f32(tall)) / 8.0;
    let corner = pos - wi_along(ng) * local.x - vec3<f32>(0.0, local.y, 0.0);
    return WiPane(vec2u(b, tall | select(0u, 128u, nw < 0.0)), corner, local);
}

// The window at a point of the glass. `code`: the bytes of its frame (rooms.rs `bake`: width and
// shop, height and office) and the glass's kind; `corner` its lower left corner in the world, `local`
// the point from there; `front` its shop front, `light` that shop's light (w 1 on, -1 none found, 0
// not asked).
fn wi_find(
    code: vec3<u32>,
    corner: vec3<f32>,
    local: vec2<f32>,
    ng: vec3<f32>,
    group: u32,
    base_y: f32,
    front: SrFront,
    light: vec4<f32>,
) -> WiWin {
    var w: WiWin;
    let steps = vec2<u32>(code.x & 127u, code.y & 127u);
    // (a frame at the packing's limit does not say where its window is, nor does a tower's sheet)
    if (max(steps.x, steps.y) >= 127u || min(steps.x, steps.y) == 0u) {
        return w;
    }
    let size = vec2<f32>(f32(steps.x), f32(steps.y)) / 8.0;
    let a = dot(corner, wi_along(ng));
    // cells as large as the window, so that two side by side are never one
    w.key = wi_address(code.xy, corner, ng, group);
    // a wide window in stretches of about 3.6 m, as `rm_room` cuts it
    let cells = select(1.0, max(floor(size.x / 3.6 + 0.5), 1.0), size.x >= 4.8);
    let wide = size.x / cells;
    let ix = clamp(floor(local.x / wide), 0.0, cells - 1.0);
    w.at = vec2<f32>(local.x - ix * wide, local.y);
    w.size = vec2<f32>(wide, size.y);
    w.cell = vec2<f32>(ix, cells);

    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let up = corner.y - base_y;
    let low = up < 4.5; // (`rm_pane_h`: the ground floor)
    let face = bh_key(wi_key2(bh_key(group, 212u), n.x * 8.0 + 0.5, n.z * 8.0 + 0.5), wi_u(up / 3.6 + 0.5));
    let mid = a + 0.5 * size.x;
    var lobby = false;
    if (code.z == 2u || code.x >= 128u) {
        w.kind = 1u;
        w.lamp = face;
        if (front.found) {
            // every pane of a shop looks into its one room, cut in bays as `rm_hybrid_shop_pane` does
            let fw = max(front.s1 - front.s0, 1.2);
            let bays = max(round(fw / 4.2), 1.0);
            let fx = clamp(front.x, 0.0, fw - 1e-3);
            let bay = floor(fx / (fw / bays));
            w.key = max(bh_key(front.key, 213u), 1u);
            w.lamp = bh_key(front.key, 214u);
            w.at = vec2<f32>(fx - bay * (fw / bays), corner.y + local.y - front.floor);
            w.size = vec2<f32>(fw / bays, clamp(front.head, 2.2, 4.6));
            w.cell = vec2<f32>(bay, bays);
        } else {
            let tall = size.y / select(1.0, max(floor(size.y / 3.6 + 0.5), 1.0), size.y >= 4.6);
            lobby = low && tall >= 2.65 && bh_r(face, 132u) < 0.48; // (the share `rm_hybrid_room` has)
        }
        let to_let = front.found && front.vacant;
        w.empty = to_let || light.w < 0.0;
        w.lit = select(select(1.0, 0.5, light.w < 0.0), 0.0, to_let);
        if (light.w > 0.0 && !to_let) {
            w.glow = light.rgb;
        }
    } else if (code.y >= 128u) {
        // whole floors lit or dark, and stretches of 7 to 22 m of them (`rm_office_floor`, the same shares)
        w.kind = 2u;
        let on_floor = bh_r(face, 133u);
        let share = mix(0.05, 0.75, smoothstep(on_floor - 0.05, on_floor + 0.05, min(look.rooms_work.x / 0.7, 1.0)));
        let zone = floor((mid + 30.0 * bh_r(face, 135u)) / mix(7.2, 21.6, bh_r(face, 134u)));
        w.lamp = bh_key(bh_key(face, 136u), wi_u(zone));
        let on = bh_r(w.lamp, 130u);
        w.lit = max(smoothstep(on - 0.04, on + 0.04, share), 0.042); // (and the light over the way out)
        lobby = low && size.y >= 2.4;
    } else {
        // a home's windows within a room's reach of each other are most often one room's
        w.lamp = wi_key2(bh_key(group, 215u), mid / 4.4, (corner.y + 0.5 * size.y) / 3.0);
        let on = bh_r(w.lamp, 130u);
        w.lit = smoothstep(on - 0.05, on + 0.05, look.rooms_env.y);
    }
    if (lobby) {
        w.kind = 3u;
        w.lamp = face;
        w.lit = 1.0;
        w.empty = false;
        w.glow = vec3<f32>(0.0);
    }
    return w;
}

// The same from a kit pane's own bytes, as `rm_kit_pane` reads them at `pos`.
fn wi_painted(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>, glass: u32, group: u32, base_y: f32, front: SrFront, light: vec4<f32>) -> WiWin {
    let p = wi_decode(pane, pos, ng);
    return wi_find(vec3u(p.code, glass), p.corner, p.local, ng, group, base_y, front, light);
}
