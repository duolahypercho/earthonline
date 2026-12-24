// (`--leaf-shapes`, eo-app `--no-leaf-shapes`) What a close blade polygon draws.
//
// The camera-only crown (eo-props survey_models/foliage/canopy.rs) places some 3,500
// six-triangle polygons a tree, each 0.2 to 0.36 m long. With the switch a polygon is a
// canvas: its texture coordinates name one cell of the survey atlas's tile 15 (a row a kind,
// a column a number of the polygon's own: eo-props survey_models/leaf_shapes.rs `cell`), and
// the kind's leaves are cut out of it here as functions of the place on the polygon. A shoot:
// a stem, leaves a side at their angle, a terminal leaf. Or one palmate leaf: lobes from the
// petiole's end. A leaf has its own length, angle, tilt and tone; a blade its outline
// (`pr_lsh_blade`), teeth, midrib and side veins. An edge is its share of the pixel
// (`pr_lsh_band`), kept by the moving dither the temporal resolve averages (as the leaf
// pipeline's edges, props_leaf_pbr.wgsl).
//
// props_yards.rs `draw_wgsl` appends this file and the kinds' table (`pr_lsh_kind`, generated
// from eo-props `SHAPES`) to props_draw.wgsl only with the switch; without, the `lsh:` blocks
// that call it are stripped and the module's text is as before.

// A kind's leaves (eo-props `LeafShape`; lengths over the polygon's length, angles in radians).
struct PrLshKind {
    // leaves a side (0: one palmate leaf), a leaf's length, its length over its width, its angle to the shoot
    a: vec4<f32>,
    // widest where t^x = 0.5, the ends' taper, teeth a side, their depth
    b: vec4<f32>,
    // the petiole's share, opposite pairs (1) or alternate (0), the stem's wood (0 green .. 1 bark), the fold
    c: vec4<f32>,
    // the upper cuticle's roughness, side veins a side (negative: a fan's), the polygon's half-width over its length
    d: vec4<f32>,
    // a palmate leaf's side lobes: the inner pair's angle and length, the outer pair's
    e: vec4<f32>,
};

// What the fragment is: x 0 not a canvas, 1 a leaf, 2 a stem; y its vein (a stem: its wood);
// z the place across the blade (-1..1); w the leaf's own number.
var<private> pr_lsh: vec4<f32>;
// The leaf's slope along the polygon and across it (xy), t along the blade (z), the upper roughness (w).
var<private> pr_lsh_g: vec4<f32>;
// The share of the pixel kept so far, and the pixel's size over the polygon's length.
var<private> pr_lsh_cov: f32;
var<private> pr_lsh_px: f32;
// 1 where the kind's leaf has a paler lower face; 0 for a needle or a scale leaf (eight
// or more times as long as wide), alike all round.
var<private> pr_lsh_face: f32;

fn pr_lsh_hash(i: f32, j: f32) -> f32 {
    return fract(sin(i * 127.1 + j * 311.7) * 43758.5453);
}

// The share of a pixel `px` wide, its middle `c` from a band's, that the band of half-width `h` covers.
fn pr_lsh_band(c: f32, h: f32, px: f32) -> f32 {
    return clamp((min(c + h, 0.5 * px) - max(c - h, -0.5 * px)) / px, 0.0, 1.0);
}

// One blade from the origin along +x: `len` with its stalk, `half` its greatest half-width.
// Its share of the pixel, t along the blade, the place across it (-1..1), its vein (the stalk: 1).
fn pr_lsh_blade(q: vec2<f32>, len: f32, half: f32, stalk: f32, k: PrLshKind, px: f32) -> vec4<f32> {
    let run = max(len * (1.0 - stalk), 1e-4);
    let foot = len * stalk;
    let t = (q.x - foot) / run;
    let sc = pr_lsh_band(q.y, max(0.0022, 0.03 * half), px) * clamp(q.x / px + 0.5, 0.0, 1.0) * clamp((foot - q.x) / px + 0.5, 0.0, 1.0);
    if (t <= 0.0 || t >= 1.0) {
        return vec4<f32>(sc, 0.0, 0.0, 1.0);
    }
    let s = pow(t, k.b.x);
    var prof = pow(max(4.0 * s * (1.0 - s), 0.0), k.b.y);
    if (k.b.z > 0.5) {
        // the teeth point at the tip; a tooth under two pixels is the margin's mean
        let seen = clamp(0.5 * run / (k.b.z * px) - 0.5, 0.0, 1.0);
        prof = prof * (1.0 - k.b.w * mix(0.5, 1.0 - fract(t * k.b.z), seen));
    }
    let h = half * prof;
    // A blade is drawn at least 0.8 pixel wide. A needle or a fine leaflet narrower than a
    // pixel would keep a share of it too small for the dither and the temporal resolve to hold:
    // the shoot read as haze. The polygon stands for a shoot of several layers, so the wider
    // stroke keeps the depth's overlap the one layer lacks. Near, the floor is under the blade.
    let cov = pr_lsh_band(q.y, max(h, 0.4 * px), px);
    let r = min(abs(q.y) / max(h, 1e-4), 1.0);
    // the midrib, thinning to the tip
    var vein = pr_lsh_band(q.y, (0.045 - 0.03 * t) * half + 0.0008, px);
    if (k.d.y > 0.5) {
        // the side veins leave the midrib for the tip and curve along the margin, a side after the other
        let ph = fract((t - r * half / run * (0.7 + 0.4 * r)) * k.d.y + select(0.0, 0.5, q.y > 0.0)) - 0.5;
        vein = max(vein, 0.6 * (1.0 - r) * pr_lsh_band(ph, 0.07, px * k.d.y / run));
    } else if (k.d.y < -0.5) {
        // a fan's forking veins from the stalk's end
        let reach = max(q.x - 0.5 * foot, 0.02);
        let ph = fract(q.y / reach * -k.d.y) - 0.5;
        vein = max(vein, 0.5 * pr_lsh_band(ph, 0.1, px * -k.d.y / reach));
    }
    return vec4<f32>(max(cov, sc), t, clamp(q.y / max(h, 1e-4), -1.0, 1.0), select(vein, 1.0, sc > cov));
}

// The longest reach from (x, 0) along `u` (a unit of length each) that stays on the polygon:
// under its flat side, its tip's slope and its foot's slope (half-width `asp`).
fn pr_lsh_fit(x: f32, u: vec2<f32>, asp: f32) -> f32 {
    let e = asp / 0.375;
    var l = min(asp / max(u.y, 1e-3), e * (1.0 - x) / max(u.y + e * u.x, 1e-3));
    let w = u.y - 4.0 * asp * u.x;
    if (w > 0.0) {
        l = min(l, 4.0 * asp * x / w);
    }
    return l;
}

// The kind's leaves at `p` on the polygon (x along it 0..1, y across it in the same unit):
// `pr_lsh_cov` the share of the pixel they keep, `pr_lsh` and `pr_lsh_g` what keeps most of it.
fn pr_lsh_draw(p: vec2<f32>, px: f32, k: PrLshKind, seed: f32) {
    let palm = k.a.x < 0.5;
    let n = max(k.a.x, 1.0);
    let len = k.a.y;
    let asp = k.d.z;
    let side = select(-1.0, 1.0, p.y >= 0.0);
    // the half the fragment is in, as the upper one
    let m = vec2<f32>(p.x, abs(p.y));
    // a shoot: its stem from the polygon's foot to `xe`, `n` leaves a side a `gap` apart; a
    // palmate leaf: its petiole to `xe`
    let x0 = 0.05;
    let xe = select(clamp(1.0 - 0.85 * len, 0.5, 0.92), k.c.x, palm);
    let gap = (xe - x0) / n;
    let sn = max(sin(k.a.w), 0.05);
    // alternate leaves: the two sides half a gap apart
    let off = select(select(0.25, 0.75, side > 0.0), 0.5, k.c.y > 0.5);
    let near = floor((m.x - m.y * cos(k.a.w) / sn - x0) / gap - off + 0.5);
    // a leaf's own angle keeps it within a node of where its neighbours are looked for
    let sway = min(0.14, 0.5 * gap * sn / len);
    var best = -1.0;
    for (var j = 0; j < 4; j++) {
        var o = vec2<f32>(xe, 0.0);
        var a = 0.0;
        var l = len;
        var stalk = k.c.x;
        var h = pr_lsh_hash(seed, 7.0);
        var q = m;
        var flip = side;
        if (palm) {
            if (j == 3) {
                break;
            }
            // the middle lobe, the inner pair, the outer pair: one leaf's number
            a = select(select(k.e.z, k.e.x, j == 1), 0.0, j == 0);
            l = select(select(k.e.w, k.e.y, j == 1), len, j == 0) * (0.86 + 0.14 * fract(h * (3.7 + 5.1 * f32(j))));
            stalk = 0.0;
        } else if (j == 3) {
            // the terminal leaf
            h = pr_lsh_hash(n + 3.0, seed + 11.0);
            l = min(len * (0.72 + 0.2 * h), 0.97 - xe);
            stalk = 0.5 * k.c.x;
            q = p;
            flip = 1.0;
        } else {
            let i = near + f32(j) - 1.0;
            if (i < 0.0 || i >= n) {
                continue;
            }
            // a pair shares its node; a leaf has its own length and angle, younger towards the tip
            h = pr_lsh_hash(i, seed + select(57.0, 91.0, side > 0.0));
            let node = select(h, pr_lsh_hash(i, seed + 40.0), k.c.y > 0.5);
            o.x = x0 + (i + off + (node - 0.5) * 0.3) * gap;
            a = k.a.w + (fract(h * 23.71) - 0.5) * 2.0 * sway;
            l = len * (0.78 + 0.27 * fract(h * 71.13)) * (1.0 - 0.3 * smoothstep(0.55, 1.0, (i + 0.5) / n));
        }
        let d = vec2<f32>(cos(a), sin(a));
        if (!palm) {
            // no leaf leaves the polygon: neither its tip nor the outer flank of its widest point
            let wide = stalk + (1.0 - stalk) * pow(0.5, 1.0 / k.b.x);
            l = min(l, 0.93 * min(pr_lsh_fit(o.x, d, asp), pr_lsh_fit(o.x, wide * d + (0.5 / k.a.z) * vec2<f32>(-d.y, d.x), asp)));
        }
        let f = q - o;
        let loc = vec2<f32>(dot(f, d), d.x * f.y - d.y * f.x);
        let r = pr_lsh_blade(loc, l, l * 0.5 / k.a.z, stalk, k, px);
        // leaves that share a pixel cover the union of their shares
        pr_lsh_cov = 1.0 - (1.0 - pr_lsh_cov) * (1.0 - r.x);
        // where a palmate leaf's lobes meet, the lobe whose midrib is nearer; else what keeps more of the pixel
        let score = r.x - select(0.0, 0.3 * abs(r.z), palm);
        if (r.x > 0.0 && score > best) {
            best = score;
            // folded along its midrib, rolled about it, pitched from its foot and drooping to its tip
            let roll = (fract(h * (131.7 + select(0.0, 17.0 * f32(j), palm))) - 0.5) * select(0.9, 0.3, palm);
            let pitch = (fract(h * 311.3) - 0.5) * 0.5 - 0.35 * r.y;
            let gm = pitch * d + (k.c.w * sign(loc.y) + roll) * vec2<f32>(-d.y, d.x);
            var g = vec2<f32>(gm.x, gm.y * flip);
            if (palm) {
                // the whole leaf's roll
                g.y = g.y + (fract(h * 53.9) - 0.5) * 0.8;
            }
            pr_lsh = vec4<f32>(1.0, r.w, r.z, h);
            pr_lsh_g = vec4<f32>(g, r.y, 0.0);
// lr:on+
            // (`--leaf-relief`) where on this leaf the fragment is (props_leaf_relief.wgsl)
            pr_lr_foot = vec2<f32>(l * stalk, k.c.w);
            pr_lr_at = vec4<f32>(loc.x - pr_lr_foot.x, loc.y, max(l - pr_lr_foot.x, 1e-4), l * 0.5 / k.a.z);
            pr_lr_frame = vec4<f32>(d, flip, k.d.y);
            pr_lr_palm = select(0.0, 1.0, palm);
// lr:end
        }
    }
    // A polygon stands for some two shoots one behind the other: a tree carries several
    // times the close crown's 3,500 polygons in shoots. A pixel the leaves cover in part is
    // covered by either layer; a pixel they fill or miss stays as it is, so a leaf seen
    // whole keeps its outline.
    pr_lsh_cov = 1.0 - (1.0 - pr_lsh_cov) * (1.0 - pr_lsh_cov);
    // the stem, or the petiole, over what it carries where it fills the pixel
    let hs =select(mix(0.0075, 0.003, clamp(p.x / xe, 0.0, 1.0)), 0.0055, palm);
    let st = pr_lsh_band(p.y, hs, px) * clamp(p.x / px + 0.5, 0.0, 1.0) * clamp((xe + 0.02 - p.x) / px + 0.5, 0.0, 1.0);
    if (st > 0.0 && st >= pr_lsh_cov) {
        pr_lsh_cov = st;
        pr_lsh = vec4<f32>(2.0, k.c.z, 0.0, 0.0);
        pr_lsh_g = vec4<f32>(0.0);
    }
}

// A blade polygon of a survey tree (not the Brisbane box's own): cuts the kind's leaves out
// of it and returns true. Any other fragment: false, untouched.
fn pr_lsh_cut(uv: vec2<f32>, duvx: vec2<f32>, duvy: vec2<f32>, frag: vec2<f32>, flags: u32, layer: i32, model: u32) -> bool {
    pr_lsh = vec4<f32>(0.0);
    if ((flags & (PR_BIG | PR_LEAF)) != (PR_BIG | PR_LEAF) || layer != 3 || !all(uv > vec2<f32>(0.75)) || (PR_BOX_MODEL != PR_NONE && model == PR_BOX_MODEL)) {
        return false;
    }
    // the cell: a row a kind, a column the polygon's number; the polygon keeps 0.04 of it clear
    let c = fract(uv * 4.0) * 16.0;
    let cell = floor(c);
    let k = pr_lsh_kind(u32(cell.y));
// lr:on+
    pr_lr_kind_id = u32(cell.y);
// lr:end
    let sx = 64.0 / 0.92;
    let sy = -64.0 / 0.46 * k.d.z;
    let p = vec2<f32>((c.x - cell.x - 0.04) / 0.92, (0.5 - (c.y - cell.y)) / 0.46 * k.d.z);
    let jx = vec2<f32>(duvx.x * sx, duvx.y * sy);
    let jy = vec2<f32>(duvy.x * sx, duvy.y * sy);
    let px = clamp(sqrt(0.5 * (dot(jx, jx) + dot(jy, jy))), 1e-5, 0.5);
    pr_lsh_cov = 0.0;
    pr_lsh_px = px;
    pr_lsh_draw(p, px, k, cell.x);
    if (pr_lsh_cov <= pr_dither(floor(frag) + vec2<f32>(5.588238 * look.post2.w))) {
        discard;
    }
    pr_lsh_g.w = k.d.x;
    pr_lsh_face = select(1.0, 0.0, k.a.z >= 8.0);
    return true;
}

// The drawn leaf's (or stem's) surface: its tone, faces, veins, tilt and the light through it.
// `n` faces the eye; `under`: the eye sees the lower face.
fn pr_lsh_surface(s: ptr<function, Surface>, through: ptr<function, f32>, n: vec3<f32>, under: bool, dpx: vec3<f32>, dpy: vec3<f32>, duvx: vec2<f32>, duvy: vec2<f32>) {
    if (pr_lsh.x > 1.5) {
        // a twig's bark, or a green stalk
        (*s).albedo = mix((*s).albedo * vec3<f32>(0.80, 0.95, 0.62), vec3<f32>(0.115, 0.085, 0.058), pr_lsh.y);
        (*s).rough = 0.8;
        *through = *through * 0.25 * (1.0 - pr_lsh.y);
        return;
    }
    let own = pr_lsh.w;
    let vein = pr_lsh.y;
    let thin = smoothstep(0.45, 1.0, abs(pr_lsh.z));
    // each leaf its own age and light: its tone, and a little towards yellow or towards blue
    let hue = fract(own * 57.3) - 0.5;
    var pigment = vec3<f32>(1.0 + 0.16 * hue, 1.0 + 0.04 * hue, 1.0 - 0.22 * hue) * (0.80 + 0.36 * fract(own * 9.7));
    // the upper cuticle is darker and smoother; the lower face paler and matt, its veins standing pale
    let lower = under && pr_lsh_face > 0.5;
    pigment = pigment * select(vec3<f32>(0.96, 0.97, 0.94), vec3<f32>(1.20, 1.18, 1.26), lower);
    (*s).albedo = (*s).albedo * pigment * (1.0 + select(0.16, 0.34, lower) * vein);
    *through = *through * (0.90 + 0.22 * thin - 0.45 * vein) * (0.86 + 0.28 * fract(own * 3.3));
    // the leaf's own tilt while a leaf is some pixels wide; past that its slopes are roughness
    let seen = 1.0 - smoothstep(0.02, 0.10, pr_lsh_px);
    let g = pr_lsh_g.xy * seen * select(1.0, -1.0, under);
    (*s).n = pr_uv_bump(n, dpx, dpy, duvx, duvy, -g.x, g.y);
    (*s).rough = select(pr_lsh_g.w, pr_lsh_g.w + 0.2, lower) +0.06 * vein + 0.22 * (1.0 - seen);
// lr:on+
    pr_lr_surface(s, n, under, dpx, dpy, duvx, duvy);
// lr:end
}
