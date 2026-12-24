// (`--open-windows`, `--insect-screens`, window_openings.rs) Windows that stand open, and the insect
// screens over them. Both need `--real-windows`: they change what that pane lets through and mirrors.
//
// A kit window's pane covers its whole opening, so what moves is worked out inside the opening, per
// pixel, from the pane's own frame bytes (rooms.rs `bake`): which part of it has no glass at all,
// which part has two sheets, where the moved sash's own rails now stand, and what a screen takes.
// Lengths are box filtered over the pixel, so a far window keeps the mean of its parts.
//
// Sizes: a sash's bottom rail 75 mm, its other members 45 mm, the two sashes 45 mm apart, each 35 mm
// deep (US millwork stock for a 1-3/8 in sash).
const WO_BOTTOM_RAIL_M: f32 = 0.075;
const WO_RAIL_M: f32 = 0.045;
const WO_SASH_GAP_M: f32 = 0.045;
const WO_SASH_DEPTH_M: f32 = 0.035;
// where the kit's and the rooms' meeting rail stands, of the opening's height
const WO_MEET: f32 = 0.54;
// estimate: aged white paint, the kit's commonest frame; a pane does not know its frame's colour
const WO_SASH_ALBEDO: vec3<f32> = vec3<f32>(0.55, 0.54, 0.51);
// no window with its sill lower than this over the ground: those are doors, sidelights and shops
const WO_SILL_M: f32 = 0.6;

const WO_FIXED: u32 = 0u;
const WO_SASH: u32 = 1u;     // double hung: one sash slides up or down past the other
const WO_SLIDER: u32 = 2u;   // one leaf slides aside behind the other
const WO_HOPPER: u32 = 3u;   // hinged at the sill, the top leans in: also a tilt-and-turn window, tilted
const WO_AWNING: u32 = 4u;   // hinged at the head, the foot swings out
const WO_CASEMENT: u32 = 5u; // hinged at a side, swung out
const WO_TURN: u32 = 6u;     // hinged at a side, turned in

// the share of the pixel (`fw` wide) that lies between `lo` and `hi`
fn wo_band(x: f32, lo: f32, hi: f32, fw: f32) -> f32 {
    return clamp((min(x + 0.5 * fw, hi) - max(x - 0.5 * fw, lo)) / fw, 0.0, 1.0);
}

// How a window of `size` metres opens. `inward`: the building's windows open into the room
// (window_openings.rs `opens_inward`). A leaf too large to hinge, and a shape that is no openable
// window's, stays shut. The kit draws a meeting rail in every window from 1.25 m tall, so those are
// double hung: one sash wide to 1.42 m, and in a home a pair or three of them side by side.
fn wo_kind(size: vec2<f32>, office: bool, inward: bool, draw: f32) -> u32 {
    if (min(size.x, size.y) < 0.45) { return WO_FIXED; }
    if (inward) {
        // tilt-and-turn: tilted far more often than turned right in (estimate: 4 in 5)
        return select(WO_FIXED, select(WO_TURN, WO_HOPPER, draw < 0.8), size.x <= 1.5 && size.y <= 2.3);
    }
    if (size.y >= 1.25) {
        let one = size.x <= 1.42 && size.y <= select(3.0, 2.45, office) && size.y >= 0.95 * size.x;
        let several = !office && size.x <= 3.2 && size.y <= 2.45;
        return select(WO_FIXED, WO_SASH, one || several);
    }
    if (office) {
        return select(WO_FIXED, select(WO_AWNING, WO_HOPPER, draw < 0.5), size.x <= 1.3);
    }
    if (size.x >= 1.05 * size.y) {
        return select(WO_FIXED, WO_SLIDER, size.x <= 2.4);
    }
    return select(WO_AWNING, WO_CASEMENT, draw < 0.5 && size.x <= 0.8);
}

// how many sashes stand side by side: where the rooms' and the kit's mullions are (rooms.wgsl `mull_bar`)
fn wo_columns(kind: u32, width: f32) -> f32 {
    return select(1.0, select(2.0, 3.0, width >= 2.25), kind == WO_SASH && width > 1.42);
}

// A sash moved `d` metres along the opening past the other, which begins at `meet`: (no glass, two
// sheets, the moved sash's rails). `s` is the place on the window's plane from the end it opens at,
// `slope` how far the view ray runs along `s` for each metre into the room. The inner sash stands
// behind the plane, so its edges shift with the angle and the underside of its rail shows from below.
fn wo_slide(s: f32, meet: f32, d: f32, slope: f32, inner: bool, fw: f32) -> vec3<f32> {
    let face = s + slope * select(0.0, WO_SASH_GAP_M, inner);
    let back = face + slope * WO_SASH_DEPTH_M;
    let air = min(wo_band(max(face, back), -1.0e3, d, fw), wo_band(s, -1.0e3, meet, fw));
    let foot = max(wo_band(face, -1.0e3, d + WO_BOTTOM_RAIL_M, fw) - air, 0.0) * wo_band(s, -1.0e3, meet, fw);
    let past = wo_band(s, meet, 1.0e3, fw);
    let over = wo_band(face, -1.0e3, meet + d, fw) * past;
    let head = wo_band(face, meet + d - WO_RAIL_M, meet + d, fw) * past;
    return vec3<f32>(air, max(over - head, 0.0), min(foot + head, 1.0));
}

// A leaf hinged along one edge, `angle` open: (no glass, the leaf's frame). `s` runs from the hinge,
// `q` along it, `span` the leaf's size in both, `turn` +1 into the room and -1 out of it, `slope` the
// view ray's run along (s, q) for each metre into the room. The ray meets the leaf's plane at `r`
// from the hinge, or passes it.
fn wo_hinge(s: f32, q: f32, span: vec2<f32>, angle: f32, turn: f32, slope: vec2<f32>, fw: f32) -> vec2<f32> {
    let deep = sin(angle) * turn;
    let den = cos(angle) - slope.x * deep;
    if (den <= 0.02) { return vec2<f32>(1.0, 0.0); }
    let r = s / den;
    let at = q + slope.y * r * deep;
    let fr = fw / max(den, 0.1);
    let leaf = wo_band(r, 0.0, span.x, fr) * wo_band(at, 0.0, span.y, fw);
    let glass = wo_band(r, WO_RAIL_M, span.x - WO_RAIL_M, fr) * wo_band(at, WO_RAIL_M, span.y - WO_RAIL_M, fw);
    return vec2<f32>(1.0 - leaf, max(leaf - glass, 0.0));
}

// What a woven screen lets through along a ray: its threads each way hide their width over their
// spacing, and aslant they hide more, as 1 over the cosine of the ray's profile angle (EnergyPlus
// engineering reference, "Screens": crossed cylinders). `head_on` is the measured share, `slope` the
// ray's run along and up the window for each metre through it. A mean: no thread is ever drawn.
fn wo_mesh_pass(head_on: f32, slope: vec2<f32>) -> f32 {
    let hidden = (1.0 - sqrt(head_on)) * sqrt(vec2<f32>(1.0) + slope * slope);
    let gaps = max(vec2<f32>(1.0) - hidden, vec2<f32>(0.0));
    return gaps.x * gaps.y;
}

// (what it mirrors, what it passes of the rest) of two such sheets, one behind the other
fn wo_two_sheets(refl: f32, inside: f32) -> vec2<f32> {
    let one = (1.0 - refl) * inside;
    let between = 1.0 / max(1.0 - refl * refl, 1.0e-3);
    let both = refl + one * one * refl * between;
    return vec2<f32>(both, one * one * between / max(1.0 - both, 1.0e-3));
}

// ---- the pane under this pixel ----
struct WoPane {
    air: f32,         // the share of the pixel with no glass
    twin: f32,        // with two sheets
    bar: f32,         // on the moved sash's own rails and stiles
    mesh: f32,        // behind an insect screen
    pass_t: f32,      // what the screen lets through from here
    veil: f32,        // what it scatters back of the light on it
    outer: bool,      // the screen stands outside the glass
    lean: vec4<f32>,  // the leaf's own normal: xyz added to w times the pane's
    open_k: f32,      // of the whole window: the share that stands open
    mesh_k: f32,      // and the share of the daylight its screen keeps out
};
var<private> wo_pane: WoPane;

// The same window is open at the same hour of the same day. Most days it is as it usually is: a home
// has its own habit (Rijal et al. 2018 sort theirs into mostly, sometimes and rarely open).
fn wo_is_open(seed: f32, today: f32, share: f32) -> bool {
    let own = rm_h(seed, 140.0);
    let once = rm_h(today, 141.0);
    return select(own, once, rm_h(today, 142.0) < 0.3) < share; // estimate: three days in ten are unlike the usual
}

// Sets `wo_pane` for this pane. `pane` its frame bytes, `v` toward the eye, `ng` the wall's outward normal.
fn wo_begin(pane: vec4<f32>, pos: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, flags: u32, room: u32, group: u32) {
    wo_pane = WoPane(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, false, vec4<f32>(0.0, 0.0, 0.0, 1.0), 0.0, 0.0);
    let b = u32(round(pane.z * 255.0));
    let steps = vec2<f32>(f32(b & 127u), abs(round(pane.w * 127.0)));
    let office = pane.w < 0.0;
    let glass = rw_glass_kind(flags, room, office);
    // a shop's, a lobby's, a ribbon's, and a curtain wall's glass is fixed
    if (b >= 128u || room == 3u || max(steps.x, steps.y) >= 127.0 || (glass != RW_GT_HOME && glass != RW_GT_OFFICE)) {
        return;
    }
    let size = steps / 8.0;
    let local = pane.xy * size;
    let n = normalize(ng + vec3<f32>(0.0, 0.0, 1e-5));
    let t = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    let corner = pos - t * local.x - vec3<f32>(0.0, local.y, 0.0);
    let sill = corner.y - fa_ages[group].z; // over the building's base (facade_age.wgsl `fa_drivers`)
    if (sill < WO_SILL_M) { return; }
    // The window's own draw, from the cell its corner is in along its wall. The frame bytes keep a size
    // to 1/8 m, so the corner found here creeps up to 6 cm across a pane: a wide cell, on the wall's own
    // axes, leaves few windows with a cell's edge inside that creep.
    let plane = floor(dot(pos.xz, n.xz) * 0.5 + 0.5) + dot(floor(n.xz * 8.0 + 0.5), vec2<f32>(17.0, 289.0));
    var seed = rm_pane_seed(vec3<f32>(floor(dot(corner, t) / 0.75), floor(corner.y), plane));
    var today = fract(seed + look.lx[WO_ROW].z * 0.6180339);
    // one building has one kind of window; only how a tilt-and-turn stands is the day's
    let house = fract(f32(group % 4096u) * 0.6180339 + 0.17);
    let inward = rm_h(house, 144.0) < look.lx[WO_ROW + 1u].y;
    let kind = wo_kind(size, office, inward, rm_h(select(house, today, inward), 143.0));
    if (kind == WO_FIXED) { return; }
    let cols = wo_columns(kind, size.x);
    if (cols > 1.0) { // each sash of a pair or three is opened by itself
        seed = rm_h(seed, 153.0 + min(floor(pane.x * cols), cols - 1.0));
        today = fract(seed + look.lx[WO_ROW].z * 0.6180339);
    }
    // the view ray's run along and up the window for each metre into the room, from either side
    let into = dot(v, n);
    let fw = max(length(pos - frame.cam_pos.xyz) * look.rooms_work.y / clamp(abs(into), 0.2, 1.0), 0.002);
    let slope = vec2<f32>(-dot(v, t), -v.y) / select(min(into, -0.05), max(into, 0.05), into >= 0.0);
    let left = rm_h(seed, 145.0) < 0.5; // the end a leaf slides from, or its hinge
    let from_x = select(size.x - local.x, local.x, left);
    let slope_x = select(-slope.x, slope.x, left);
    let meet_y = size.y * WO_MEET;

    let street = select(1.0, 0.5, sill < 2.4); // estimate: security is a main reason to keep windows shut (LBNL-59620)
    if (WO_OPEN && wo_is_open(seed, today, select(look.lx[WO_ROW].x, look.lx[WO_ROW].y, office) * street)) {
        // how far. estimate: a third a hand's breadth, half partly, the rest nearly all the way
        // (LBNL-59620 asks for "a crack", "several inches" and "fully" and finds all three common)
        let much = rm_h(today, 146.0);
        let how = rm_h(today, 147.0);
        let far = select(select(mix(0.75, 0.92, how), mix(0.2, 0.6, how), much < 0.8), mix(0.08, 0.18, how), much < 0.33);
        if (kind == WO_SASH) {
            var m = vec3<f32>(0.0);
            if (rm_h(today, 148.0) < 0.85) { // estimate: the upper sash is lowered on one in seven
                let d = min(far * meet_y, size.y - meet_y - 0.02);
                m = wo_slide(local.y, meet_y, d, slope.y, true, fw);
                wo_pane.open_k = d / size.y;
            } else {
                let d = far * (size.y - meet_y);
                m = wo_slide(size.y - local.y, size.y - meet_y, d, -slope.y, false, fw);
                wo_pane.open_k = d / size.y;
            }
            wo_pane.open_k = wo_pane.open_k / cols;
            wo_pane.air = m.x;
            wo_pane.twin = m.y;
            wo_pane.bar = m.z;
        } else if (kind == WO_SLIDER) {
            let mid = 0.5 * size.x;
            let m = wo_slide(from_x, mid, far * mid * 0.95, slope_x, true, fw);
            wo_pane.air = m.x;
            wo_pane.twin = m.y;
            wo_pane.bar = m.z;
            wo_pane.open_k = 0.475 * far;
        } else {
            var m = vec2<f32>(0.0);
            var angle = 0.0;
            var turn = 1.0;
            var along = vec3<f32>(0.0, 1.0, 0.0); // from the hinge to the leaf's free edge, shut
            if (kind == WO_HOPPER) {
                angle = mix(0.10, 0.16, how) / size.y; // a tilted leaf's top stands 10-16 cm in
                m = wo_hinge(local.y, local.x, size.yx, angle, 1.0, slope.yx, fw);
            } else if (kind == WO_AWNING) {
                turn = -1.0;
                along = -along;
                angle = mix(0.12, 0.60, far);
                m = wo_hinge(size.y - local.y, local.x, size.yx, angle, -1.0, vec2<f32>(-slope.y, slope.x), fw);
            } else {
                // a leaf swung out is drawn over its own opening only, so it stays under 35 degrees
                turn = select(-1.0, 1.0, kind == WO_TURN);
                along = select(-t, t, left);
                angle = select(mix(0.12, 0.60, far), mix(0.5, 1.5, far), kind == WO_TURN);
                m = wo_hinge(from_x, local.y, size, angle, turn, vec2<f32>(slope_x, slope.y), fw);
            }
            wo_pane.air = m.x;
            wo_pane.bar = m.y;
            wo_pane.lean = vec4<f32>(along * (sin(angle) * turn), cos(angle));
            wo_pane.open_k = 1.0 - cos(angle);
        }
    }
    let group_draw = rm_h(house, 149.0);
    if (WO_SCREENS && !office && group_draw < look.lx[WO_ROW + 1u].x && rm_h(seed, 150.0) < 0.85) { // estimate: 15 % torn, lost or taken down
        // What the common screens let through and scatter back, measured head-on (US 6,880,612 B2,
        // table 2): black glass-fibre 0.625 and 0.025, grey glass-fibre 0.652 and 0.060, charcoal
        // aluminium 0.741 and 0.019, bright aluminium 0.779 and 0.095. Their shares are an estimate.
        let cloth = rm_h(group_draw, 151.0);
        var mesh = vec2<f32>(0.625, 0.025);
        if (cloth > 0.9) { mesh = vec2<f32>(0.779, 0.095); }
        else if (cloth > 0.75) { mesh = vec2<f32>(0.741, 0.019); }
        else if (cloth > 0.45) { mesh = vec2<f32>(0.652, 0.060); }
        var share = 1.0;
        wo_pane.mesh = 1.0;
        wo_pane.outer = kind != WO_AWNING && kind != WO_CASEMENT; // a leaf that swings out has its screen on the room's side
        if (kind == WO_SASH && rm_h(group_draw, 152.0) < 0.7) { // estimate: the rest have a full screen
            share = WO_MEET;
            wo_pane.mesh = wo_band(local.y, -1.0, meet_y, fw);
        } else if (kind == WO_SLIDER) {
            share = 0.5;
            wo_pane.mesh = wo_band(from_x, -1.0, 0.5 * size.x, fw);
        }
        wo_pane.pass_t = wo_mesh_pass(mesh.x, slope);
        wo_pane.veil = select(0.0, mesh.y, wo_pane.outer && into > 0.0);
        // daylight comes in from the whole sky: the share at 45 degrees stands for it
        wo_pane.mesh_k = share * (1.0 - wo_mesh_pass(mesh.x, vec2<f32>(1.0, 0.0)));
    }
}

// the pane's normal `n` (toward the eye, from either side) on a leaf that is not in the wall's plane
fn wo_normal(n: vec3<f32>, v: vec3<f32>, ng: vec3<f32>) -> vec3<f32> {
    let m = normalize(n * wo_pane.lean.w + wo_pane.lean.xyz * select(-1.0, 1.0, dot(ng, v) >= 0.0));
    return select(m, -m, dot(m, v) < 0.0);
}

// What this pixel's glass passes and mirrors, with the open part, the second sheet and the screen
// in it. `cos_v`: to the wall's normal.
fn wo_glass(shut: RwGlass, cos_v: f32) -> RwGlass {
    var g = shut;
    let two = wo_two_sheets(g.refl, g.inside);
    g.refl = mix(g.refl, two.x, wo_pane.twin);
    g.inside = mix(g.inside, two.y, wo_pane.twin);
    // the room's light comes already dimmed by a pane's Fresnel (`rm_double_fresnel`): none stands there
    let none = 1.0 / max(1.0 - rm_double_fresnel(cos_v), 0.25);
    let still = 1.0 - wo_pane.air;
    g.inside = mix(g.inside, none, wo_pane.air);
    g.tint = mix(g.tint, vec3<f32>(1.0), wo_pane.air);
    let seen = mix(1.0, wo_pane.pass_t, wo_pane.mesh);
    g.inside = g.inside * seen;
    g.dirt = g.dirt * still * seen;
    // outside the glass a screen dims its reflection twice, on the way in and out
    let mirrored = still * select(1.0, seen * seen, wo_pane.outer);
    g.refl = max(g.refl * mirrored, 1.0e-4);
    g.f0 = max(g.f0 * mirrored, 1.0e-4);
    g.tv = mix(g.tv, 1.0, wo_pane.open_k) * (1.0 - wo_pane.mesh_k);
    return g;
}

// nothing at all in front of the room here: a blended pane that is not drawn
fn wo_nothing(alpha: f32) -> bool {
    return wo_pane.air > 0.97 && wo_pane.mesh < 0.03 && alpha < 0.06;
}

// The moved sash's rails and the light the screen scatters, over the finished pane. `face`: the
// wall's normal toward the eye.
fn wo_finish(s: ptr<function, Surface>, face: vec3<f32>) {
    let bar = wo_pane.bar;
    let seen = mix(1.0, wo_pane.pass_t, wo_pane.mesh);
    let veil = wo_pane.veil * wo_pane.mesh;
    if (bar + veil < 0.002) { return; }
    // a blended pane's own light is weighed by its opacity, its reflection's share in it (look_light.wgsl)
    let was = clamp(mix((*s).alpha, 1.0, rw_pane_r), 0.08, 1.0);
    rw_pane_r = mix(rw_pane_r, 0.04 * seen * seen, bar);
    (*s).alpha = mix((*s).alpha, 1.0, bar);
    let now = clamp(mix((*s).alpha, 1.0, rw_pane_r), 0.08, 1.0);
    let paint = WO_SASH_ALBEDO * (bar * select(1.0, seen * seen, wo_pane.outer));
    (*s).albedo = ((*s).albedo * (was * (1.0 - bar)) + paint + vec3<f32>(veil)) / now;
    (*s).rough = mix((*s).rough, 0.55, bar);
    if (wo_pane.lean.w > 0.999) { (*s).n = normalize(mix((*s).n, face, bar)); }
// sf:WINDOW_SUNLIGHT+
    lk_win_f0 = mix(lk_win_f0, 0.04 * seen * seen, bar);
// sf:end
    rm_emit = rm_emit * ((1.0 - bar) * was / now);
}
