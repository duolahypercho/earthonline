// (`--leaf-relief`, needs `--leaf-shapes`) A close drawn leaf's relief and its difference from
// the next leaf, from the leaf's own coordinates alone: no texture is read, nothing is discarded,
// no light is added. props_yards.rs appends this file and the kinds' table (`pr_lr_kind`, from
// eo-props `leaf_relief::RELIEF`: the sources of every number there) after the drawn leaves, and
// keeps the `lr:` blocks of the other files that feed it. The depth, shadow, velocity and ray
// paths need none of it: the outline is `pr_lsh_draw`'s and does not change.
//
// The blade is a height field z(along, across), lengths over the polygon's: cupped, waved at the
// margin, its midrib and side veins ridges (seen sunk from above, standing from below), a net of
// fine veins between. Its slopes tilt the normal while a pixel resolves them; what a pixel does
// not resolve goes into roughness (as LEAN and Toksvig filtering: the variance of the slopes
// lost is added to GGX alpha squared). The colour differences have mean zero over a kind's
// leaves and over a blade, so near and far keep one mean colour. All of it is gone before the
// close crown hands over to the next level, which draws none of it.
//
// Handedness: a screen's y runs down, so for a normal that faces the eye `dot(n, cross(dpx,
// dpy))` is negative and `pr_uv_bump`'s tangents come out reversed. The relief takes that sign
// (`turn` below); the leaf's own tilt stays as `pr_lsh_surface` draws it.

struct PrLrKind {
    // midrib slope, cup slope, margin wave's slope, waves along the blade
    a: vec4<f32>,
    // upper roughness, lower roughness, the lower face's hairs, fine net's slope
    b: vec4<f32>,
    // fine net's mesh, share of yellow leaves, share of marked leaves, -
    c: vec4<f32>,
};

// the kind (the canvas cell's row) and a number of the tree's own
var<private> pr_lr_kind_id: u32;
var<private> pr_lr_tree: f32;
// the fragment on the leaf that keeps it: along the blade from its foot, across it, the blade's run and half-width
var<private> pr_lr_at: vec4<f32>;
// that leaf's direction on the polygon (xy), its half's side (z), its side veins (w, props_leaf_shapes.wgsl `d.y`)
var<private> pr_lr_frame: vec4<f32>;
// 1 on a lobe of a palmate leaf
var<private> pr_lr_palm: f32;
// its petiole's length, and its fold (props_leaf_shapes.wgsl `c.w`)
var<private> pr_lr_foot: vec2<f32>;
// the roughness asked for and its weight (0 where no leaf is drawn with relief)
var<private> pr_lr_out: vec2<f32>;
// the fragment's distance from the eye (m), props_draw.wgsl
var<private> pr_lr_far: f32;

// All gone from this distance (m). The close crown (eo-render CLOSE_EDGE_M, 12 m from the tree's
// bounds) starts its cross-fade at 12 x (1 - PR_FADE_BAND) = 10.56 m, and no fragment of a tree
// is nearer than its bounds, so nothing of this pops at the hand-over. The ramp's start: INFERRED.
const PR_LR_FROM_M: f32 = 8.0;
const PR_LR_GONE_M: f32 = 10.5;

// A yellow leaf's and dead dry tissue's diffuse reflectance, linear sRGB: means of 68 yellow
// leaves (chlorophyll under 10 ug/cm2, little anthocyanin) and of 14 dry ones (water under
// 0.002 g/cm2; sweet chestnut and maize) of the ANGERS (2003) and LOPEX93 leaf sets via EcoSIS,
// integrating sphere, the surface's 0.0307 taken off. The green leaves of the same sets: 0.034,
// 0.063 in red and green.
const PR_LR_YELLOW: vec3<f32> = vec3<f32>(0.297, 0.240, 0.052);
const PR_LR_DRY: vec3<f32> = vec3<f32>(0.141, 0.076, 0.025);

// 1 while a feature `size` across is 4 pixels or more, 0 at 2 pixels (Nyquist).
fn pr_lr_seen(size: f32, px: f32) -> f32 {
    return clamp(0.5 * size / px - 1.0, 0.0, 1.0);
}

// The slope of a ridge u half-widths from its crest, over its steepest.
fn pr_lr_ridge(u: f32) -> f32 {
    return u * exp(0.5 - 0.5 * u * u);
}

fn pr_lr_hash(a: f32, b: f32) -> f32 {
    return fract(sin(a * 12.9898 + b * 78.233) * 43758.5453);
}

// The height field's slopes in the leaf's frame (x along, y across), the variance of the slopes
// the pixel `px` does not resolve (z), and the fine net's shading of the colour, mean 0 (w).
fn pr_lr_field(k: PrLrKind, under: bool, px: f32) -> vec4<f32> {
    let x = pr_lr_at.x;
    let y = pr_lr_at.y;
    let run = pr_lr_at.z;
    let half = max(pr_lr_at.w, 1e-4);
    let t = x / run;
    if (t <= 0.0 || t >= 1.0) {
        return vec4<f32>(0.0);
    }
    let w = pr_lsh.z;
    let own = pr_lsh.w;
    // the veins and the net stand out of the lower face
    let out_of = select(1.0, 1.6, under);
    var g = vec2<f32>(0.0);
    var lost = 0.0;

    // cupped about the midrib
    var s = pr_lr_seen(2.0 * half, px);
    g.y += s * 2.0 * k.a.y * w;
    lost += (1.0 - s * s) * 1.3333 * k.a.y * k.a.y;

    // the margin's waves
    let waves = k.a.w;
    let ph = 6.2831853 * (waves * t + own * 7.0);
    let rise = min(run / (3.1415927 * waves * half), 1.0);
    s = pr_lr_seen(run / waves, px);
    g += s * k.a.z * vec2<f32>(w * w * cos(ph), rise * w * sin(ph));
    lost += (1.0 - s * s) * k.a.z * k.a.z * (0.1 + rise * rise / 6.0);

    // the midrib, as wide as its colour, thinning to the tip
    let vr = k.a.x * out_of;
    let mw = ((0.045 - 0.03 * t) * half + 0.0008) * 0.7;
    s = pr_lr_seen(4.0 * mw, px);
    g.y += s * vr * pr_lr_ridge(y / mw);
    lost += (1.0 - s * s) * vr * vr * min(2.409 * mw / (2.0 * half), 1.0);

    // the side veins where their colour runs (props_leaf_shapes.wgsl `pr_lsh_blade`)
    let n = pr_lr_frame.w;
    let r = abs(w);
    if (n > 0.5) {
        let v = fract((t - r * half / run * (0.7 + 0.4 * r)) * n + select(0.0, 0.5, y > 0.0)) - 0.5;
        let grad = vec2<f32>(1.0, -sign(y) * (0.7 + 0.8 * r)) * (n / run);
        let gl = length(grad);
        s = pr_lr_seen(0.28 / gl, px);
        g += grad * (s * 0.6 * vr * pr_lr_ridge(v / 0.07) * (1.0 - r) * smoothstep(0.0, 0.15, r) / gl);
        lost += (1.0 - s * s) * 0.061 * vr * vr;
    } else if (n < -0.5) {
        // a fan's forking veins
        let reach = max(x + 0.5 * pr_lr_foot.x, 0.02);
        let v = fract(y / reach * -n) - 0.5;
        let grad = vec2<f32>(-y / (reach * reach), 1.0 / reach) * -n;
        let gl = length(grad);
        s = pr_lr_seen(0.4 / gl, px);
        g += grad * (s * 0.5 * vr * pr_lr_ridge(v / 0.1) / gl);
        lost += (1.0 - s * s) * 0.06 * vr * vr;
    }

    // the net between the veins
    let c = k.c.x;
    let na = k.b.w * out_of;
    var tone = 0.0;
    if (na > 0.0) {
        let e1 = vec2<f32>(0.8660254, 0.5);
        let e2 = vec2<f32>(-0.5, 0.8660254);
        let q = vec2<f32>(x, y);
        let a0 = dot(q, e1) * (6.2831853 / c) + own * 40.0;
        let b0 = dot(q, e2) * (6.2831853 / c) + own * 91.0;
        let a = a0 + 1.3 * sin(0.5 * b0);
        let b = b0 + 1.3 * sin(0.5 * a0);
        s = pr_lr_seen(c, px);
        g += s * na * (-sin(a) * cos(b) * e1 - cos(a) * sin(b) * e2);
        lost += (1.0 - s * s) * 0.5 * na * na;
        tone = s * cos(a) * cos(b);
    }
    return vec4<f32>(g, lost, tone);
}

// This leaf's colour where `green` is the kind's: whether it yellows, and its age.
fn pr_lr_leaf(k: PrLrKind, green: vec3<f32>) -> vec3<f32> {
    let own = pr_lsh.w * 91.7;
    let tree = pr_lr_tree * 13.1;
    let p = k.c.y;
    var state: vec3<f32>;
    if (pr_lr_hash(own, tree + 1.0) < p) {
        // half to all of the way to yellow
        state = mix(green, PR_LR_YELLOW, 0.5 + 0.5 * pr_lr_hash(own, tree + 2.0));
    } else {
        // the green leaves give back what the yellow ones add (those are 0.75 of the way, on average)
        state = max((green - p * mix(green, PR_LR_YELLOW, 0.75)) / (1.0 - p), vec3<f32>(0.0));
    }
    let age = 2.0 * pr_lr_hash(own, tree + 3.0) - 1.0;
    return state * (vec3<f32>(1.0) + 0.12 * age * vec3<f32>(1.0, 0.5, -0.6));
}

// The insects' marks: how much more of this fragment is dead tissue than of a blade on
// average (mean 0). Brown freckles, or two ragged bites' brown rims along one margin (the
// outline itself is not bitten). A palmate leaf is only freckled: a lobe's margin runs on
// inside the leaf, where a bite's rim would show across the blade.
fn pr_lr_mark(k: PrLrKind, px: f32) -> f32 {
    let own = pr_lsh.w * 57.9;
    let tree = pr_lr_tree * 7.7;
    let u = pr_lr_hash(own, tree + 4.0);
    let half = max(pr_lr_at.w, 1e-4);
    let run = pr_lr_at.z;
    let t = pr_lr_at.x / run;
    if (u >= k.c.z || t <= 0.0 || t >= 1.0) {
        return 0.0;
    }
    if (u < 0.5 * k.c.z || pr_lr_palm > 0.5) {
        // freckles 1.6 to 4.9 mm across: a mesh of 8 mm turned and bent by the leaf's own
        // numbers, 0.36 of its cells holding one of a radius 0.1 to 0.3 cells
        let c = 0.03;
        let turn = 6.2831853 * pr_lr_hash(own, tree + 5.0);
        let dir = vec2<f32>(cos(turn), sin(turn));
        // across the blade on its own side, and a lobe's own length, so no two halves or lobes repeat
        let at_leaf = vec2<f32>(pr_lr_at.x, pr_lr_at.y * pr_lr_frame.z);
        var q = vec2<f32>(dot(at_leaf, dir), dot(at_leaf, vec2<f32>(-dir.y, dir.x))) / c + vec2<f32>(pr_lr_hash(own, tree + 6.0), pr_lr_hash(own, tree + 9.0)) * 16.0 + vec2<f32>(run * 311.0, run * 173.0);
        q += 0.3 * sin(q.yx * 2.3 + vec2<f32>(own, 1.7 * own));
        let cell = floor(q);
        var spot = 0.0;
        if (pr_lr_hash(cell.x + 17.0, cell.y + tree) < 0.36) {
            let at = vec2<f32>(0.3) + 0.4 * vec2<f32>(pr_lr_hash(cell.x, cell.y + tree), pr_lr_hash(cell.y, cell.x + 9.0));
            let r = 0.1 + 0.2 * pr_lr_hash(cell.x + 5.0, cell.y + 3.0);
            spot = clamp((r - length(fract(q) - at)) * c / px + 0.5, 0.0, 1.0);
        }
        // 0.36 x pi x the mean of r squared (0.04333)
        return pr_lr_seen(0.4 * c, px) * (spot - 0.04901);
    }
    let side = select(-1.0, 1.0, pr_lr_hash(own, tree + 7.0) < 0.5);
    // two windows along the blade, a fifth of its length between them, a bite in each
    let wave = sin(6.2831853 * (2.0 * t + pr_lr_hash(own, tree + 8.0)));
    let w = clamp((wave - 0.809) / 0.191, 0.0, 1.0);
    let depth = 0.38 * sqrt(w) * (1.0 + 0.35 * sin(t * run * 260.0 + own));
    let bite = clamp((pr_lsh.z * side - (1.0 - depth)) * half / px + 0.5, 0.0, 1.0) * clamp(depth * half / px, 0.0, 1.0);
    // a fifth of the length, the depth there 0.782 of 0.38 on average, of a width of 2
    return pr_lr_seen(0.3 * half, px) * (bite - 0.0297);
}

// The roughness of a near drawn leaf in place of the cards' `rough`: its kind's, but for the
// grazing glare of a low sun behind it (`glare` 0..1, to 0.94 as props_draw.wgsl holds it).
fn pr_lr_gloss(rough: f32, glare: f32, dry: f32) -> f32 {
    return mix(rough, mix(pr_lr_out.x, max(pr_lr_out.x, 0.94), glare), pr_lr_out.y * dry);
}

// Over `pr_lsh_surface`'s leaf: its relief in the normal and the roughness, its own colour. Past
// a few pixels a leaf, or `PR_LR_GONE_M`, all of it has gone and the surface is as
// `pr_lsh_surface` left it.
fn pr_lr_surface(s: ptr<function, Surface>, n: vec3<f32>, under: bool, dpx: vec3<f32>, dpy: vec3<f32>, duvx: vec2<f32>, duvy: vec2<f32>) {
    let px = pr_lsh_px;
    let k = pr_lr_kind(pr_lr_kind_id);
    let here = 1.0 - smoothstep(PR_LR_FROM_M, PR_LR_GONE_M, pr_lr_far);
    let near = (1.0 - smoothstep(0.02, 0.08, px)) * here;
    let whole = (1.0 - smoothstep(0.08, 0.2, px)) * here;
    if (whole <= 0.0) {
        return;
    }
    var albedo = mix((*s).albedo, pr_lr_leaf(k, (*s).albedo), whole);
    if (near > 0.0) {
        let f = pr_lr_field(k, under, px);
        albedo = albedo * (1.0 + 0.08 * near * f.w);
        albedo = max(albedo + near * pr_lr_mark(k, px) * (PR_LR_DRY - albedo), vec3<f32>(0.0));
        // the slopes as the normal's tilt on the polygon, beside the leaf's own (`pr_lsh_g`)
        let d = pr_lr_frame.xy;
        // and the fold, one tilt a half (`pr_lsh_draw`), rounded into the midrib: no hard crease
        let round = pr_lr_foot.y * sign(pr_lr_at.y) * (smoothstep(0.0, 0.45, abs(pr_lsh.z)) - 1.0);
        let seen = 1.0 - smoothstep(0.02, 0.10, px);
        let across = vec2<f32>(-d.y, d.x);
        let slope = -f.x * d - f.y * across;
        // -1 on a screen (see the head of this file): the relief's slopes are the surface's own
        let turn = sign(dot(n, cross(dpx, dpy)));
        let tilt = round * seen * across + turn * slope;
        let g = (pr_lsh_g.xy * seen + near * vec2<f32>(tilt.x, tilt.y * pr_lr_frame.z)) * select(1.0, -1.0, under);
        (*s).n = pr_uv_bump(n, dpx, dpy, duvx, duvy, -g.x, g.y);
        let lower = under && pr_lsh_face > 0.5;
        var gloss = select(k.b.x, k.b.y, lower);
        if (lower) {
            gloss = mix(gloss, 0.85, k.b.z);
        }
        // GGX alpha is the roughness squared; the leaf's own tilt, lost, is variance too
        let a = gloss * gloss;
        let lost = f.z + (1.0 - seen * seen) * dot(pr_lsh_g.xy, pr_lsh_g.xy);
        let rough = sqrt(sqrt(min(a * a + lost, 1.0)));
        (*s).rough = mix((*s).rough, rough, near);
        pr_lr_out = vec2<f32>(rough, near);
    }
    (*s).albedo = albedo;
}
