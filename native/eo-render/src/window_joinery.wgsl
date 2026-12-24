// (`--window-joinery`, window_joinery.rs: the numbers, their sources and the tests) The frame round a
// pane. A pixel is a box on the glass, `f` metres wide along the wall and up it apart, and the share
// of it a frame covers is worked out exactly, so a bar under a pixel keeps its weight at any distance
// and slant. Lengths are metres on the pane, x from its left edge and y from its foot.

const JN_HOME: u32 = 0u;
const JN_OFFICE: u32 = 1u;
const JN_SHOP: u32 = 2u;

struct JnWin {
    drawn: bool,
    metal: bool,        // an aluminium mullion with its gasket, or a painted sash with its putty
    lo: vec2<f32>,      // the frame at the pane's left edge and at its foot
    hi: vec2<f32>,      // at its right edge and its head
    across: vec4<f32>,  // the upright bars: how many, the first's centre, their pitch, their face
    up: vec4<f32>,      // the level ones
    bead: f32,          // the putty or gasket beside a member
    lip: f32,           // how far its face stands in front of the glass
};

// What the frame does to this pixel: the share it covers and what of that is its face, how much of the
// glass's reflection its depth leaves, its colour, sheen and normal.
var<private> jn_cov: f32 = 0.0;
var<private> jn_face: f32 = 1.0;
var<private> jn_mirror: f32 = 1.0;
var<private> jn_col: vec3<f32> = vec3<f32>(0.0);
var<private> jn_rough: f32 = 0.8;
var<private> jn_f0: f32 = 0.04;
var<private> jn_n: vec3<f32> = vec3<f32>(0.0, 0.0, 1.0);
// an authored home's pane (rooms.wgsl `rm_blender_pane`): where the pixel is on it, and its size
var<private> jn_authored_at: vec4<f32> = vec4<f32>(0.0);
// a tower's pane, for a glass sheet whose facade grid is known: the pixel's place in it (along from the
// middle of its mullion, up from the floor band under it) and its size; zero where it is not. Nothing
// sets it yet: a tower's sheet has the world's modules until its own grid is measured
var<private> jn_sheet: vec4<f32> = vec4<f32>(0.0);

// Metres of the bars below `x`.
fn jn_bars_below(x: f32, b: vec4<f32>) -> f32 {
    let k = clamp(floor((x - b.y) / b.z + 0.5), 0.0, b.x - 1.0);
    return k * b.w + clamp(x - (b.y + k * b.z - 0.5 * b.w), 0.0, b.w);
}

// The share of the pixel's part of the pane that no member covers, each reaching `up` further on its
// upper side and `dn` on its lower (window_joinery.rs `open`).
fn jn_open(x: f32, f: f32, size: f32, lo: f32, hi: f32, bars: vec4<f32>, up: f32, dn: f32) -> f32 {
    let a = max(x - 0.5 * f, 0.0);
    let b = min(x + 0.5 * f, size);
    var clear = max(min(b, size - hi - dn) - max(a, lo + up), 0.0);
    if (bars.x > 0.5) {
        let wide = vec4<f32>(bars.x, bars.y + 0.5 * (up - dn), bars.z, bars.w + up + dn);
        clear = clear - (jn_bars_below(b, wide) - jn_bars_below(a, wide));
    }
    return clamp(clear / max(b - a, 1e-4), 0.0, 1.0);
}

// `n` equal lights across `width`: the bars between them, each `face` wide.
fn jn_lights(width: f32, n: f32, face: f32) -> vec4<f32> {
    return vec4<f32>(n - 1.0, width / n, width / n, face);
}

// The window's frame by what the building uses it for. `edge` is its width at the pane's edge, `bars`
// whether its bars are drawn here (the kit's near rung has them as geometry). An axis the pane's bytes
// do not locate (`located`: a ribbon or a curtain wall) has no edge of its own.
fn jn_window(size: vec2<f32>, located: vec2<bool>, what: u32, edge: f32, bars: bool) -> JnWin {
    var w: JnWin;
    w.drawn = size.x >= JN_LEAST.x && size.y >= JN_LEAST.y;
    w.metal = what != JN_HOME;
    w.bead = select(JN_PUTTY, JN_GASKET_M, w.metal);
    w.lip = select(JN_SASH_LIP, JN_CAP_LIP, w.metal);
    w.lo = select(vec2<f32>(-1000.0), vec2<f32>(edge), located);
    w.hi = w.lo;
    w.across = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    w.up = vec4<f32>(0.0, 0.0, 1.0, 0.0);
    if (what == JN_HOME) {
        w.lo.y = w.lo.y + JN_BOTTOM_MORE;
        if (bars && located.x) {
            let n = 1.0 + step(JN_HOME_BARS.x, size.x) + step(JN_HOME_BARS.y, size.x);
            w.across = jn_lights(size.x, n, JN_KIT_BAR);
        }
        if (bars && located.y && size.x >= JN_RAIL_FROM.x && size.y >= JN_RAIL_FROM.y) {
            w.up = vec4<f32>(1.0, JN_RAIL_AT.x * size.y + JN_RAIL_AT.y, 1.0, JN_KIT_BAR);
        }
    } else if (bars && located.x) {
        w.across = jn_lights(size.x, max(round(size.x / JN_MODULE), 1.0), select(JN_MULLION, JN_STOREFRONT, what == JN_SHOP));
    }
    return w;
}

// The side of the nearest member the pixel is on: 1 where the opening lies toward higher x.
fn jn_side(x: f32, size: f32, bars: vec4<f32>) -> f32 {
    if (bars.x > 0.5) {
        let k = clamp(floor((x - bars.y) / bars.z + 0.5), 0.0, bars.x - 1.0);
        let d = x - (bars.y + k * bars.z);
        if (abs(d) < 0.5 * bars.w + JN_REACH) {
            return select(-1.0, 1.0, d >= 0.0);
        }
    }
    return select(-1.0, 1.0, x < 0.5 * size);
}

// The frame `w` over the pixel at `x` on a pane of `size`, seen along -`v`: `jn_cov`, `jn_face`,
// `jn_mirror` and `jn_n`. The eye passes a member's face before it meets the glass, so the face and
// the side behind it slide over the glass with the slant.
fn jn_cover(w: JnWin, x: vec2<f32>, size: vec2<f32>, ng: vec3<f32>, v: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>) {
    let t = normalize(vec3<f32>(-ng.z, 0.0, ng.x) + vec3<f32>(1e-5, 0.0, 0.0));
    let f = max(vec2<f32>(abs(dot(dpx, t)) + abs(dot(dpy, t)), abs(dpx.y) + abs(dpy.y)), vec2<f32>(0.0005));
    let into = max(dot(v, ng), 0.2);
    let slide = clamp(vec2<f32>(-dot(v, t), -v.y) * (w.lip / into), vec2<f32>(-JN_REACH), vec2<f32>(JN_REACH));
    let up = max(vec2<f32>(w.bead), slide);
    let dn = max(vec2<f32>(w.bead), -slide);
    let glass = vec2<f32>(
        jn_open(x.x, f.x, size.x, w.lo.x, w.hi.x, w.across, up.x, dn.x),
        jn_open(x.y, f.y, size.y, w.lo.y, w.hi.y, w.up, up.y, dn.y),
    );
    let face = vec2<f32>(
        jn_open(x.x, f.x, size.x, w.lo.x, w.hi.x, w.across, slide.x, -slide.x),
        jn_open(x.y, f.y, size.y, w.lo.y, w.hi.y, w.up, slide.y, -slide.y),
    );
    let seen = glass.x * glass.y;
    jn_cov = 1.0 - seen;
    jn_face = clamp((1.0 - face.x * face.y) / max(jn_cov, 1e-4), 0.0, 1.0);
    // the glass beside a member mirrors that member's own side, not the sky
    let far = max(vec2<f32>(w.bead), abs(slide));
    let free = jn_open(x.x, f.x, size.x, w.lo.x, w.hi.x, w.across, far.x, far.x)
        * jn_open(x.y, f.y, size.y, w.lo.y, w.hi.y, w.up, far.y, far.y);
    jn_mirror = mix(1.0, clamp(free / max(seen, 1e-3), 0.0, 1.0), JN_LIP_LOSS);
    // the side between the face and the glass takes the light on its own slope while a pixel can show it
    jn_n = ng;
    let near = 1.0 - smoothstep(0.008, 0.03, max(f.x, f.y));
    if (near > 0.0 && jn_cov > 0.0) {
        let side = max(face - glass, vec2<f32>(0.0));
        let lean = side / max(side.x + side.y, 1e-4) * vec2<f32>(jn_side(x.x, size.x, w.across), jn_side(x.y, size.y, w.up));
        let slope = ng * w.bead + (t * lean.x + vec3<f32>(0.0, lean.y, 0.0)) * w.lip;
        jn_n = normalize(mix(ng, normalize(slope), near * (1.0 - jn_face)));
    }
}

// The frame's finish: dark anodised aluminium and its black gasket, or white paint that ages as the
// kit's own frames do (weathering.wgsl `wx_window_trim`), soonest on the bottom rail.
fn jn_finish(w: JnWin, y: f32, world: vec3<f32>, ng: vec3<f32>, d: FaD, fw: f32) {
    if (w.metal) {
        jn_col = mix(JN_GASKET, JN_ALUMINIUM * 0.5, jn_face);
        jn_rough = mix(JN_PAINT_ROUGH, JN_ALUMINIUM_ROUGH, jn_face);
        jn_f0 = 0.045;
        return;
    }
    var col = JN_PAINT;
    var rough = JN_PAINT_ROUGH;
    if (wx_level() != 0u) {
        var aged = d;
        aged.paint = min(d.paint + JN_RAIL_AGE * (1.0 - smoothstep(w.lo.y - fw, w.lo.y + fw + JN_PUTTY, y)), 1.0);
        wx_window_trim(&col, &rough, world, ng, world.y - d.base_y, aged, WX_DI_PAINTED_WHITE, fw);
    }
    jn_col = col * mix(JN_RABBET_LIGHT, 1.0, jn_face);
    jn_rough = min(rough, 1.0);
    jn_f0 = 0.04;
}

// A pane's size along one axis. Its bytes round it to an eighth of a metre and give the pixel's place
// as a share of that; `at` runs 0 to 1 over the pane itself (draw.wgsl `vs`), and `live` is whether it
// changes here at all (a sash that shares its window with another does not know its own edge, nor does
// any pane where `at` is the share itself: window_joinery.rs `corner_wgsl`).
fn jn_true_size(bytes: f32, share: f32, at: f32, live: f32) -> f32 {
    let size = bytes * share / max(at, 0.05);
    return select(bytes, size, at > 0.05 && live > 0.0 && abs(size - bytes) < 0.075);
}

// A kit or region pane (draw.wgsl `shade`): `pane` its bytes, `at`, `at_du` and `at_dv` as above with
// their screen steps, `room` its room code.
fn jn_kit(pane: vec4<f32>, at: vec2<f32>, at_du: vec2<f32>, at_dv: vec2<f32>, world: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, room: u32, object: u32) {
    jn_cov = 0.0;
    jn_mirror = 1.0;
    let b = u32(round(pane.z * 255.0));
    let bytes = vec2<f32>(f32(b & 127u), abs(round(pane.w * 127.0))) / 8.0;
    if (min(bytes.x, bytes.y) < 0.1) {
        return;
    }
    var size = vec2<f32>(
        jn_true_size(bytes.x, pane.x, at.x, abs(at_du.x) + abs(at_du.y)),
        jn_true_size(bytes.y, pane.y, at.y, abs(at_dv.x) + abs(at_dv.y)),
    );
    var x = pane.xy * bytes;
    let located = bytes < vec2<f32>(15.8);
    let shop = room == 2u || b > 127u;
    let what = select(select(JN_HOME, JN_OFFICE, pane.w < 0.0), JN_SHOP, shop);
    let mid = objects[object].lod_role == 5u; // cull.wgsl LOD_KIT_MID: the kit leaves its frames and bars out
    if (shop && !mid) {
        return; // a near shop front is the kit's own
    }
    var w = jn_window(size, located, what, select(JN_KIT_LAP, JN_KIT_FRAME, mid), mid);
    if (!w.drawn) {
        return;
    }
    if (w.metal && jn_sheet.z > 0.0) {
        // a tower's own grid: half of each mullion is this pane's, and the whole head and foot
        x = jn_sheet.xy;
        size = jn_sheet.zw;
        w.lo = vec2<f32>(0.5 * JN_MULLION, JN_MULLION);
        w.hi = w.lo;
        w.across.x = 0.0;
    } else if (mid && w.metal && !located.x) {
        // a curtain wall: mullions a module apart, held to the world
        let a = dot(world, normalize(vec3<f32>(-ng.z, 0.0, ng.x) + vec3<f32>(1e-5, 0.0, 0.0)));
        x.x = a - floor(a / JN_MODULE) * JN_MODULE + 4.0 * JN_MODULE;
        size.x = 10.0 * JN_MODULE;
        w.across = vec4<f32>(9.0, JN_MODULE, JN_MODULE, JN_MULLION);
    }
    jn_cover(w, x, size, ng, v, dpx, dpy);
    if (jn_cov > 0.0) {
        jn_finish(w, x.y, world, ng, fa_drivers(fa_ages[objects[object].lod_group]), wx_fw(dpx, dpy));
    }
}

// An authored home's pane, whose sash is all drawn here.
fn jn_authored(world: vec3<f32>, ng: vec3<f32>, v: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, base_y: f32) {
    jn_cov = 0.0;
    jn_mirror = 1.0;
    let size = jn_authored_at.zw;
    let w = jn_window(size, vec2<bool>(true), JN_HOME, JN_STILE, true);
    if (!w.drawn) {
        return;
    }
    jn_cover(w, jn_authored_at.xy, size, ng, v, dpx, dpy);
    if (jn_cov > 0.0) {
        // estimate: a middling age; these buildings have no record of their paint
        var d: FaD;
        d.wear = 0.5;
        d.paint = 0.4;
        d.base_y = base_y;
        d.pitch = 3.2;
        d.first_sill = 1.0;
        jn_finish(w, jn_authored_at.y, world, ng, d, wx_fw(dpx, dpy));
    }
}

// The glass's reflection with the frame over it: `c` of the pixel is frame, `solid` once all of it is.
fn jn_reflection(c: f32, solid: f32) {
    let keep = (1.0 - c) * jn_mirror;
// sf:WINDOW_SUNLIGHT+
    if (lk_win_f0 > 0.0) {
        lk_win_f0 = max(lk_win_f0 * keep, 1e-4) + jn_f0 * solid;
    }
// sf:end
    if (rw_pane_r > 0.0) {
        rw_pane_r = max(rw_pane_r * keep, 1e-4);
    }
    lk_pane_clear = lk_pane_clear && c < 0.5;
}

// The frame over an opaque pane. The pixel keeps the glass's sharp reflection, at the glass's share of
// it, until it is all frame.
fn jn_shade(s: ptr<function, Surface>, m: ptr<function, Material>) {
    let c = jn_cov;
    let solid = smoothstep(0.9, 1.0, c);
    (*s).albedo = mix((*s).albedo, jn_col, c);
    (*s).rough = mix((*s).rough, jn_rough, solid);
    (*s).metal = (*s).metal * (1.0 - c);
    (*s).n = normalize(mix((*s).n, jn_n, solid));
    (*m).emissive.w = (*m).emissive.w * (1.0 - c);
    rm_emit = rm_emit * (1.0 - c);
    jn_reflection(c, solid);
    jn_cov = 0.0;
}

// The opacity look_light.wgsl gives a blended pane: what it keeps, and what it mirrors.
fn jn_opacity(alpha: f32, nv: f32) -> f32 {
    var mirror = rw_pane_r;
// sf:WINDOW_SUNLIGHT+
    if (!RM_REAL_WIN) {
        mirror = glass_igu(glass_schlick(lk_win_f0, nv, 4.0));
    }
// sf:end
    return clamp(mix(alpha, 1.0, mirror), 0.08, 1.0);
}

// The frame over a blended pane, with a real room behind it: the blend multiplies all but the
// reflection by the opacity, so the frame and the room's light are given back what it takes.
fn jn_over_room(s: ptr<function, Surface>, nv: f32) {
    let c = jn_cov;
    let solid = smoothstep(0.9, 1.0, c);
    let before = jn_opacity((*s).alpha, nv);
    (*s).alpha = mix((*s).alpha, 1.0, c);
    jn_reflection(c, solid);
    let after = jn_opacity((*s).alpha, nv);
    let kept = (1.0 - c) * before / after;
    rm_emit = rm_emit * kept;
    (*s).albedo = (*s).albedo * kept + jn_col * (c / after);
    (*s).rough = mix((*s).rough, jn_rough, solid);
    (*s).n = normalize(mix((*s).n, jn_n, solid));
    jn_cov = 0.0;
}

// The share of a far window's glass its frame covers, and that frame's colour (hlod_draw.wgsl
// `hl_shade`): the means of the frames above, so a wall keeps its tone where they take over.
fn jn_far_share(tower: bool) -> f32 {
    return select(JN_FAR_HOME, JN_FAR_OFFICE, tower);
}

fn jn_far_paint(tower: bool) -> vec3<f32> {
    return select(JN_PAINT, JN_ALUMINIUM, tower);
}

// Anodised aluminium has no rust and no stains: whether a material's finish is that (finish.rs).
fn jn_aluminium(lane: f32) -> bool {
    return JN_ON && (lane == JN_ALUMINIUM_LANE || lane == JN_BRUSHED_LANE);
}
