// (`--tree-impostors`) the distant trees as octahedral impostors (tree_impostors.rs),
// appended to the far layer's city shader (its light, `look_light`) after the
// constants tree_impostors.rs writes. One quad a tree facing the eye over the
// form's bounding sphere, drawn from the far trees' list (hlod_trees.rs: the
// same buffer, block cull and draws as the cards; a tree tagged `TI_FLAG` is
// drawn here and not there).
//
// The views: the three of the form's hemi-octahedral grid (impostor_bake.rs)
// nearest the eye's direction in the form's own frame (its yaw and scale
// taken off), in the grid's triangle round it, weighted by their barycentric
// coordinates. Each view is read where the pixel's ray meets the plane of its
// depth there (one parallax step: the ray to the view's plane, the depth read
// there, the ray to that depth), so the views agree on where a leaf is and the
// crown neither swims nor ghosts as they blend. The coverage-weighted blend
// gives the albedo, the normal (each view's back in the form's frame, then the
// world's), the leaf code and the depth the pixel writes (so impostors sort
// and cut through the city and one another). Lit per pixel by the city's light
// (`look_light`: the sun with the far shadow map, the sky, the fog) and, on a
// leaf, its light through it (the leaf pipeline's model, props_leaf_pbr.wgsl
// `pr_lp_through`), the tree's own tint jitter on the albedo.
//
// Hand-over: a tree whose form is a props model (its `fade` sphere: every form
// the set holds; the park and measured trees draw as street species' models)
// fades in over the band in which the props' tree fades out at its camera end
// (props_cull.wgsl `ti:`, the props' own distance to the bounding sphere), with
// the props' dither and the complementary test, so the pair is one tree at
// every pixel; a form without one over the far cards' range.

struct TiParams {
    // x the props' fade band's start, y its end (the street trees' camera end); z, w the far
    // cards' near and full (a form without a props sphere, m)
    range: vec4<f32>,
    // x 1 drawn
    misc: vec4<f32>,
};

@group(2) @binding(0) var<storage, read> ft_trees: array<FarTree>;
@group(2) @binding(1) var<uniform> ti: TiParams;
@group(2) @binding(2) var ti_albedo: texture_2d_array<f32>;
@group(2) @binding(3) var ti_aux: texture_2d_array<f32>;
@group(2) @binding(4) var<storage, read> ti_info: array<TiInfo>;
// ll:on+
// (`--leaf-light`) eo-props crown_light.rs `Table`: the sky (x) and ground (y) each part of the
// crown sees, on 8^3 cells over the leaves' box. `lo.w` the leaves' optical depth a metre, `size.x`
// 0 a form without one (lit as before).
struct TiLight {
    lo: vec4<f32>,
    size: vec4<f32>,
    cells: array<u32, 256>,
};
@group(2) @binding(6) var<storage, read> ti_light: array<TiLight>;

fn ti_light_cell(layer: u32, i: u32) -> vec2<f32> {
    return unpack4x8unorm(ti_light[layer].cells[i >> 1u] >> ((i & 1u) * 16u)).xy;
}

// `Table::seen`
fn ti_seen(layer: u32, p: vec3<f32>) -> vec2<f32> {
    let f = clamp((p - ti_light[layer].lo.xyz) / ti_light[layer].size.xyz * 8.0 - 0.5, vec3<f32>(0.0), vec3<f32>(7.0));
    let b = min(vec3<u32>(f), vec3<u32>(6u));
    let w = f - vec3<f32>(b);
    var out = vec2<f32>(0.0);
    for (var c = 0u; c < 4u; c = c + 1u) {
        let up = vec2<u32>(c & 1u, c >> 1u);
        let i = b.x + 8u * (b.y + up.x + 8u * (b.z + up.y));
        let k = select(1.0 - w.y, w.y, up.x == 1u) * select(1.0 - w.z, w.z, up.y == 1u);
        out = out + k * mix(ti_light_cell(layer, i), ti_light_cell(layer, i + 1u), w.x);
    }
    return out;
}

// How far (in lengths of `d`) from `p` along `d` to the edge of the crown's ellipsoid.
fn ti_way_out(layer: u32, p: vec3<f32>, d: vec3<f32>) -> f32 {
    let r = 0.5 * ti_light[layer].size.xyz;
    let q = (p - ti_light[layer].lo.xyz - r) / r;
    let e = d / r;
    let a = dot(e, e);
    let b = dot(q, e);
    let c = dot(q, q) - 1.0;
    let disc = b * b - a * c;
    return max((sqrt(max(disc, 0.0)) - b) / a, 0.0) * step(0.0, disc);
}
// ll:end

struct TiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    // the views' centre (world), the form's scale, its yaw's cosine and sine
    @location(1) @interpolate(flat) centre: vec3<f32>,
    @location(2) @interpolate(flat) scale: vec3<f32>,
    @location(3) @interpolate(flat) yaw: vec2<f32>,
    // xyz: the three views (i | j << 8 | page << 16), w: layer | flags << 16 | mode << 24
    @location(4) @interpolate(flat) views: vec4<u32>,
    @location(5) @interpolate(flat) weights: vec3<f32>,
    // x the fade-in (0..1), y the tint jitter (-1..1)
    @location(6) @interpolate(flat) misc: vec2<f32>,
// pp:on+
    // (`--plant-pictures`) the leaf tint the plant is planted with (1: its own colour)
    @location(7) @interpolate(flat) leaf_tint: vec3<f32>,
// pp:end
};
// pp:on+
const TI_FLAG_PLANT: u32 = 16u;
// pp:end

@vertex
fn ti_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TiOut {
    var out: TiOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let t = ft_trees[ft_index(ii)];
    if (ti.misc.x < 0.5 || (t.species & TI_FLAG) == 0u) {
        return out;
    }
    let layer = (t.species >> TI_INDEX_SHIFT) & 0xfffu;
    let info = ti_info[layer];
    let sc = ti_scale(t, info);
    let a = ti_yaw(t);
    let cs = vec2<f32>(cos(a), sin(a));
    let cam = frame.cam_pos.xyz;
    let centre = t.pos + ti_rot(cs, info.center * sc);
    let smax = max(max(sc.x, sc.y), sc.z);
    var fade = 1.0;
    var mode = 0u;
    if (info.fade.w > 0.0) {
        // the props' measure (props_cull.wgsl `pr_sphere`): the 3D distance to the model's sphere
        let fc = t.pos + ti_rot(cs, info.fade.xyz * sc);
        let d = max(distance(fc, cam) - info.fade.w * smax, 0.0);
        var handoff = ti.range.xy;
        if ((info.flags & 2u) != 0u) {
            handoff *= box_range(box_projection(frame.view_proj, sc));
        }
// ts:on+
        handoff = ti.range.xy * (tree_handover(frame.view_proj, info.fade.w * smax) / ti.range.y);
// ts:end
// pp:on+
        if ((info.flags & TI_FLAG_PLANT) != 0u) {
            handoff = ti.range.xy;
        }
// pp:end
// cp:on+
        // (`--park-tree-pictures`) a hill or park tree's mesh ends at its own draw distance
        if ((info.flags & TI_FLAG_PARK) != 0u) {
            handoff = TI_PARK_BAND;
        }
// cp:end
        if (d < handoff.x) {
            return out;
        }
        fade = clamp((d - handoff.x) / max(handoff.y - handoff.x, 1e-3), 0.0, 1.0);
        mode = 1u;
    } else {
        // the far cards' (hlod_trees.wgsl): the ground distance
        let d = length(t.pos.xz - cam.xz);
        if (d < ti.range.z) {
            return out;
        }
        fade = smoothstep(ti.range.z, ti.range.w, d);
    }
    let rw = info.radius * smax;
    let rel = centre - cam;
    let dist = length(rel);
    if (dot(rel, look.cam_fwd.xyz) < -rw || dist < rw * 1.05) {
        return out;
    }
    // the quad facing the eye over the tree's upright cylinder (its reach round the trunk's axis,
    // from its foot to its top): the outline of everything the rays below can meet, about half
    // the sphere's square for a tree taller than it is wide; grown for perspective
    let r = info.reach * max(sc.x, sc.z);
    let h = info.top * sc.y;
    let mid = t.pos + vec3<f32>(0.0, 0.5 * h, 0.0);
    let m = mid - cam;
    let md = length(m);
    let e = -m / md;
    var right = cross(vec3<f32>(0.0, 1.0, 0.0), e);
    if (dot(right, right) < 1e-6) {
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(e, right);
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = k[vi % 6u];
    let rc = length(vec2<f32>(r, 0.5 * h));
    let grow = 1.03 * inverseSqrt(max(1.0 - (rc / md) * (rc / md), 0.25));
    let half = vec2<f32>(r, 0.5 * h * abs(up.y) + r * sqrt(max(1.0 - up.y * up.y, 0.0))) * grow;
    let p = mid + right * (c.x * half.x) + up * (c.y * half.y);
    out.clip = zstab_project(p, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
    out.world = p;
    out.centre = centre;
    out.scale = sc;
    out.yaw = cs;
    // the eye's direction in the form's frame: the grid's triangle round it
    let g = ti_oct_grid(normalize(ti_unrot(cs, -rel) / sc));
    let cell = min(floor(g), vec2<f32>(f32(TI_GRID - 2u)));
    let fr = g - cell;
    var va = cell;
    var w = vec3<f32>(1.0 - fr.x - fr.y, fr.x, fr.y);
    if (fr.x + fr.y > 1.0) {
        va = cell + vec2<f32>(1.0, 1.0);
        w = vec3<f32>(fr.x + fr.y - 1.0, 1.0 - fr.y, 1.0 - fr.x);
    }
    let vb = cell + vec2<f32>(1.0, 0.0);
    let vc = cell + vec2<f32>(0.0, 1.0);
    out.views = vec4<u32>(u32(va.x) | (u32(va.y) << 8u), u32(vb.x) | (u32(vb.y) << 8u), u32(vc.x) | (u32(vc.y) << 8u), layer | ((info.flags & 255u) << 16u) | (mode << 24u));
    // Resolve the three pages once per vertex. The original grid coordinates
    // stay available for the angles, small trees and coarse coverage query.
    if ((info.flags & TI_FLAG_DETAIL) != 0u) {
        let first = info.flags >> TI_PAGE_SHIFT;
        let cells = TI_GRID / TI_DETAIL_SCALE;
        for (var k_page = 0u; k_page < 3u; k_page++) {
            let v = out.views[k_page];
            let page = first + (v & 255u) / cells + (v >> 8u) / cells * TI_DETAIL_SCALE;
            out.views[k_page] = v | (page << 16u);
        }
    }
    // the weights sharpened (squared, summing to 1): the nearest view leads the outline, which an
    // even blend of three views would erode where only some of them cover
    let w2 = max(w, vec3<f32>(0.0)) * max(w, vec3<f32>(0.0));
    out.weights = w2 / max(w2.x + w2.y + w2.z, 1e-6);
    out.misc = vec2<f32>(fade, f32((t.seed >> 16u) & 255u) / 127.5 - 1.0);
// pp:on+
    // the props' lamp word on a plant (sRGB of tint / 4; 0: none)
    out.leaf_tint = select(vec3<f32>(1.0), srgb_decode(unpack4x8unorm(t.tint).rgb) * 4.0, (info.flags & TI_FLAG_PLANT) != 0u && t.tint != 0u);
// pp:end
    return out;
}

fn ti_albedo_at(g: vec2<f32>, p: vec2<f32>, layer: u32, lod: f32, scale: f32) -> vec4<f32> {
    if (abs(p.x) > 1.0 || abs(p.y) > 1.0) {
        return vec4<f32>(0.0);
    }
    return textureSampleLevel(ti_albedo, kit_sampler, ti_page_uv(g, p, lod, TI_FRAME, scale), i32(layer), lod);
}

fn ti_aux_at(g: vec2<f32>, p: vec2<f32>, layer: u32, l: f32, scale: f32) -> vec4<f32> {
    return textureSampleLevel(ti_aux, kit_sampler, ti_page_uv(g, p, l, TI_AUX_FRAME, scale), i32(layer), l);
}

struct TiSample {
    // premultiplied albedo and coverage; the form-frame normal; the ray's parameter at the
    // leaf (1 at the quad); the leaf code
    albedo: vec4<f32>,
    n: vec3<f32>,
    t: f32,
    code: f32,
};

// One view read along the ray o + t d (the form's frame, units of its radius).
fn ti_view(view: u32, o: vec3<f32>, d: vec3<f32>, base: u32, lod: f32, aux_lod: f32, scale: f32) -> TiSample {
    var s: TiSample;
    s.albedo = vec4<f32>(0.0);
    s.n = vec3<f32>(0.0, 1.0, 0.0);
    s.t = 1.0;
    s.code = 0.0;
    let cell = vec2<u32>(view & 255u, (view >> 8u) & 255u);
    let f = ti_frame_dir(vec2<f32>(cell));
    let g = vec2<f32>(select(cell, cell % vec2<u32>(TI_GRID / TI_DETAIL_SCALE), scale > 1.0));
    let layer = select(base, view >> 16u, scale > 1.0);
    let r = ti_right(f);
    let u = cross(f, r);
    let den = dot(d, f);
    if (abs(den) < 1e-5) {
        return s;
    }
    let o_f = dot(o, f);
    // the view's plane, its depth there, the ray at that depth
    let p0 = o + d * (-o_f / den);
    let h = ti_aux_at(g, vec2<f32>(dot(p0, r), dot(p0, u)), layer, aux_lod, scale).b * 2.0 - 1.0;
    let t1 = (h - o_f) / den;
    let p1 = o + d * t1;
    let q = vec2<f32>(dot(p1, r), dot(p1, u));
    s.albedo = ti_albedo_at(g, q, layer, lod, scale);
    let x = ti_aux_at(g, q, layer, aux_lod, scale);
    let nxy = x.rg * 2.0 - 1.0;
    s.n = r * nxy.x + u * nxy.y + f * sqrt(max(1.0 - dot(nxy, nxy), 0.0));
    s.t = t1;
    s.code = x.a;
    return s;
}

struct TiFrag {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

struct TiFragIds {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
    @builtin(frag_depth) depth: f32,
};

struct TiLit {
    color: vec4<f32>,
    depth: f32,
};

fn ti_shade(in: TiOut) -> TiLit {
    let layer = in.views.w & 0xffffu;
    let flags = (in.views.w >> 16u) & 255u;
    let mode = in.views.w >> 24u;
    let info = ti_info[layer];
    let cam = frame.cam_pos.xyz;
    // the pixel's ray in the form's frame, in units of its radius
    let rr = info.radius;
    let o = (ti_unrot(in.yaw, cam - in.centre) / in.scale) / rr;
    let d = (ti_unrot(in.yaw, in.world - cam) / in.scale) / rr;
    // the views' level: the pixel's footprint over a view texel
    let px = max(length(dpdx(in.world)), length(dpdy(in.world)));
    let texel = 2.0 * rr * max(max(in.scale.x, in.scale.y), in.scale.z) / TI_FRAME;
// sf:MIP_BIAS-
    let footprint = log2(max(px / texel, 1e-4));
// sf:MIP_BIAS+
    let footprint = log2(max(px / texel, 1e-4)) + look.cam_fwd.w;
// sf:end
    var lod = clamp(footprint, 0.0, f32(TI_LEVELS - 1u));
    // a pixel well outside the crown leaves before the views' reads: the heaviest view's coverage
    // where the ray meets its plane, two levels coarser (a texel there spans the parallax step's
    // reach), none at all
// far:FULL+
    // a pixel only a lighter view covers can pass the test below, so it leaves early only where
    // all three views are empty
    if (!TI_LATE_DISCARD) {
        var any_cover = false;
        for (var k0 = 0u; k0 < 3u; k0 = k0 + 1u) {
            if (in.weights[k0] <= 1e-4) {
                continue;
            }
            let v0 = in.views[k0];
            let g0 = vec2<f32>(f32(v0 & 255u), f32((v0 >> 8u) & 255u));
            let f0 = ti_frame_dir(g0);
            let r0 = ti_right(f0);
            let den0 = dot(d, f0);
            if (abs(den0) <= 1e-5) {
                any_cover = true;
                continue;
            }
            let p0 = o + d * (-dot(o, f0) / den0);
            let q0 = clamp(vec2<f32>(dot(p0, r0), dot(p0, cross(f0, r0))), vec2<f32>(-1.0), vec2<f32>(1.0));
            let lc = min(lod + 2.0, f32(TI_LEVELS - 1u));
            if (textureSampleLevel(ti_albedo, kit_sampler, ti_view_uv(g0, q0, lc, TI_FRAME), i32(layer), lc).a >= 0.004) {
                any_cover = true;
            }
        }
        if (!any_cover) {
            discard;
        }
    }
// far:FULL-
    if (!TI_LATE_DISCARD) {
        var kmax = 0u;
        if (in.weights.y > in.weights[kmax]) {
            kmax = 1u;
        }
        if (in.weights.z > in.weights[kmax]) {
            kmax = 2u;
        }
        let v0 = in.views[kmax];
        let g0 = vec2<f32>(f32(v0 & 255u), f32((v0 >> 8u) & 255u));
        let f0 = ti_frame_dir(g0);
        let r0 = ti_right(f0);
        let den0 = dot(d, f0);
        if (abs(den0) > 1e-5) {
            let p0 = o + d * (-dot(o, f0) / den0);
            let q0 = clamp(vec2<f32>(dot(p0, r0), dot(p0, cross(f0, r0))), vec2<f32>(-1.0), vec2<f32>(1.0));
            let lc = min(lod + 2.0, f32(TI_LEVELS - 1u));
            if (textureSampleLevel(ti_albedo, kit_sampler, ti_view_uv(g0, q0, lc, TI_FRAME), i32(layer), lc).a < 0.004) {
                discard;
            }
        }
    }
// far:end
    var scale = 1.0;
    var aux_lod = max(lod - 1.0, 0.0);
    if ((flags & TI_FLAG_DETAIL) != 0u && footprint < 0.0) {
        // Both maps converge to the ordinary layer's first level as the
        // tree shrinks to 64 px. No second set of samples or crossfade.
        scale = f32(TI_DETAIL_SCALE);
        lod = max(footprint + log2(scale), 0.0);
        aux_lod = max(lod - 1.0, 0.0) + smoothstep(-1.0, 0.0, footprint);
    }
    var col = vec3<f32>(0.0);
    var cover = 0.0;
    var n = vec3<f32>(0.0);
    var tt = 0.0;
    var code = 0.0;
// far:FULL+
    var pass_w = 0.0;
    var all_w = 0.0;
// far:end
// pp:on+
    var pp_pass = 0.0;
    var pp_all = 0.0;
// pp:end
    for (var k = 0u; k < 3u; k = k + 1u) {
        let w = in.weights[k];
        if (w <= 1e-4) {
            continue;
        }
        let s = ti_view(in.views[k], o, d, layer, lod, aux_lod, scale);
        let wa = w * s.albedo.a;
// pp:on+
        pp_all += w;
        pp_pass += select(0.0, w, s.albedo.a >= TI_COVER_TEST);
// pp:end
// far:FULL+
        all_w += w;
        pass_w += select(0.0, w, s.albedo.a >= TI_COVER_TEST);
// far:end
        col = col + w * s.albedo.rgb;
        cover = cover + wa;
        n = n + wa * s.n;
        tt = tt + wa * s.t;
        code = code + wa * s.code;
    }
    // the coverage's test, fixed as a card's alpha test (the levels keep their coverage at it,
    // impostor_bake.rs `COVER_TEST`; a test dithered over frames left a crown a few pixels wide
    // to the temporal resolve, which drew it faint) and the hand-over's (the props' dither, the
    // arriving half)
// sf:LOD_FADE-
    let door = ti_dither(floor(in.clip.xy));
    var fade = in.misc.x;
// sf:end
// sf:LOD_FADE+
    let door = ti_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w));
    var fade = in.misc.x;
    if (mode == 1u) {
        fade = smoothstep(0.3, 0.7, fade); // (as the props' pair, props_draw.wgsl `pr_fade_test`)
    }
// sf:end
// far:FULL-
    let cut = cover < TI_COVER_TEST || (fade < 0.999 && door >= fade);
// far:FULL+
    let cut = !ti_cover_pass(pass_w, all_w, in.clip.xy) || (fade < 0.999 && door >= fade);
// far:end
// pp:off+
    if (!TI_LATE_DISCARD && cut) {
// pp:on+
    // (`--plant-pictures`) a plant passes a pixel with the views' weighted share of passes, so
    // that views which disagree do not thin it (tree_impostors/plant_pictures.rs `keep_area`)
    let pp_plant = (flags & TI_FLAG_PLANT) != 0u;
    let pp_cut = select(cut, ti_dither(floor(in.clip.xy).yx) * pp_all >= pp_pass || (fade < 0.999 && door >= fade), pp_plant);
    if (!TI_LATE_DISCARD && pp_cut) {
// pp:end
        discard;
    }
    let inv = 1.0 / max(cover, 1e-4);
    tt = tt * inv;
    code = code * inv;
    let hit = cam + (in.world - cam) * tt;
    let v = normalize(cam - hit);
    var nw = normalize(ti_rot(in.yaw, (n * inv) / in.scale) + vec3<f32>(0.0, 1e-5, 0.0));
    if (dot(nw, v) < 0.0) {
        nw = -nw;
    }
    // leaf or bark, and the coherence of the texel's normals (impostor_bake.rs `code`)
    let leaf = smoothstep(TI_BARK_CODE, 0.5, code);
    let kappa = clamp(mix(code / TI_BARK_CODE, (code - 0.5) * 2.0, leaf), 0.0, 1.0);
    var albedo = col * inv;
// ll:on+
    // where in the crown this leaf is, in the form's metres
    let by_leaf = ti_light[layer].size.x > 0.0;
    let form = (o + d * tt) * rr + info.center;
    let measured = albedo;
    var seen = vec2<f32>(1.0);
    var passes = vec3<f32>(0.0);
    if (by_leaf) {
        seen = ti_seen(layer, form);
        passes = min(ll_transmittance(measured) * info.transmission, vec3<f32>(1.0) - clamp(measured, vec3<f32>(0.0), vec3<f32>(1.0))) * leaf;
        if (TRUE_SOURCES) { // (`--true-sources`)
            albedo *= mix(1.0, min(1.0, 0.1 / max(dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5)), leaf);
            passes *= min(1.0, 0.1 / max(dot(passes, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5));
        }
    }
// ll:end
    if ((flags & TI_FLAG_ARBOR) != 0u) {
        // the tree's own tint (props_leaf_pbr.wgsl `LP_TINT`)
        albedo = albedo * (1.0 + TI_TINT * in.misc.y * vec3<f32>(1.3, 1.0, 0.7) * leaf);
    }
// sf:CROWN+
    else if ((flags & 2u) == 0u) {
        // (`--crown-light`) the props' leaves' measured chroma (props_draw.wgsl `PR_LEAF_CHROMA`), as an ez leaf has it
        let lum = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        albedo = mix(albedo, mix(albedo, TI_LEAF_CHROMA * lum, 0.5), leaf);
    }
// sf:end
// sf:CLUMP_SWARD+
    // (`--clump-sward`) Harmonize distant tree impostors (woodland backdrops & hill crests)
    // with the DSLR California olive-cypress palette and grounded inner-crown shadow depth
    // so far trees never pop bright neon lime above the park turf.
    var cs_ti_ao = 1.0;
    if (leaf > 0.01) {
        let cs_ti_l = dot(albedo, vec3<f32>(0.2126, 0.7152, 0.0722));
        let cs_ti_k = mix(vec3<f32>(0.76, 0.78, 0.94), vec3<f32>(0.54, 0.58, 0.82), smoothstep(0.04, 0.14, cs_ti_l));
        albedo = mix(albedo, albedo * cs_ti_k, leaf);
        cs_ti_ao = mix(1.0, mix(0.56, 1.0, clamp(nw.y * 0.5 + 0.5, 0.0, 1.0)), leaf);
    }
// sf:end
// pp:on+
    // a plant keeps its own colour (the tints above are the trees'), under its planting's tint
    if (pp_plant) {
        albedo = col * inv * mix(vec3<f32>(1.0), in.leaf_tint, leaf);
    }
// pp:end
    var s: Surface;
    s.albedo = albedo;
    s.rough = mix(TI_BARK_ROUGH, select(TI_LEAF_ROUGH, TI_ARBOR_ROUGH, (flags & TI_FLAG_ARBOR) != 0u), leaf);
    s.metal = 0.0;
    s.ao = 1.0;
// sf:CLUMP_SWARD+
    s.ao = cs_ti_ao;
// sf:end
// ll:on+
    if (by_leaf) {
        s.albedo = measured;
        s.ao = ll_beside(dot(ll_passed(ll_face(seen, nw.y * kappa), measured * leaf, passes), vec3<f32>(0.2126, 0.7152, 0.0722)), ao_fetch(hit).a);
    }
// ll:end
// cp:on+
    // a hill or park tree keeps its mesh's colour (its species' tint is in the bake), at its own light
    if ((flags & TI_FLAG_PARK) != 0u) {
        albedo = col * inv * (1.0 + TI_PARK_LIGHT * in.misc.y * leaf);
        s.albedo = albedo;
    }
// cp:end
    s.n = nw;
    s.alpha = 1.0;
    s.env = -1;
    // a leaf's light through it (props_leaf_pbr.wgsl `pr_lp_through`): the sun on its far face,
    // shadowed there, forward scattered in part; the sky and ground on that side
    let l = look.key_dir.xyz;
    let incidence = dot(nw, l);
    let moment = (flags & TI_FLAG_LEAF_MOMENT) != 0u && leaf > 0.0;
    var dif = mix(0.25 * (1.0 + dot(l, v)), max(incidence, 0.0), kappa);
    var back = -incidence;
    if (moment) {
        // Filtering opposite broad blades can cancel the vertical component
        // of the mean normal. Preserve the projected area of both faces in
        // high sun using E[abs(n.y)] from the leaf channel. The positive and
        // negative parts sum to the total projected area through the pixel.
        let area = max(abs(incidence), kappa * abs(l.y));
        dif = mix(dif, 0.5 * (area + incidence), leaf);
        back = mix(back, 0.5 * (area - incidence), leaf);
    }
// ll:off+
    let sh = lk_shadow(hit, nw) * sky_cloud_transmittance(hit);
// ll:on+
    var sh = sky_cloud_transmittance(hit);
    var crown_light = sh;
    if (by_leaf) {
        // The sun through this tree's own leaves, then whatever else stands in its way: the far map
        // is read where the ray leaves the crown, since there the tree is one flat outline.
        let ld = ti_unrot(in.yaw, l) / in.scale;
        let way = ti_way_out(layer, form, ld);
        let crown_visibility = lk_shadow(hit + l * way, nw);
        crown_light *= crown_visibility;
        sh = sh * exp(-ti_light[layer].lo.w * way * length(ld)) * crown_visibility;
        if (!moment) {
            // leaves facing every way toward the eye: the share lit on their far side
            back = mix(0.25 * (1.0 - dot(l, v)), max(-incidence, 0.0), kappa);
        }
    } else {
        sh = sh * lk_shadow(hit, nw);
    }
// ll:end
    var through = vec3<f32>(0.0);
    if (leaf > 0.0) {
// ll:off+
        let tr = albedo * TI_T_OVER_R * info.transmission * leaf;
// ll:on+
        let tr = select(albedo * TI_T_OVER_R * info.transmission * leaf, passes, by_leaf);
// ll:end
        let b = -nw;
        let bl = back;
        var e = vec3<f32>(0.0);
        if (bl > 0.0) {
            let g = TI_FWD_G;
            let cs = dot(-v, l);
            let hg = (1.0 - g * g) / (4.0 * LK_PI * pow(max(1.0 + g * g - 2.0 * g * cs, 1e-4), 1.5));
            let phase = (1.0 - TI_FWD_SHARE) / LK_PI + TI_FWD_SHARE * hg;
// ll:off+
            if (moment) {
// ll:on+
            if (moment || by_leaf) {
// ll:end
                // A single sun visibility sample covers this unresolved
                // group of blades, including its transmitted component.
                e = look.key.xyz * bl * sh * phase * LK_PI;
            } else {
                e = look.key.xyz * bl * lk_shadow(hit, b) * sky_cloud_transmittance(hit) * phase * LK_PI;
            }
        }
// ll:off+
        let env_i = look.ambient.w * look.env_class.x;
// ll:on+
        let env_i = select(look.ambient.w * look.env_class.x, sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys())), by_leaf);
// ll:end
        let irr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, b.y * 0.5 + 0.5) + look.ambient.xyz + lk_sh(b) * env_i;
// ll:off+
        through = tr * (e + irr) / LK_PI;
// ll:on+
        through = tr * (e + irr * select(vec3<f32>(1.0), ll_passed(ll_face(seen, -nw.y * kappa), measured, passes), by_leaf)) / LK_PI;
        if (LL_CANOPY_BOUNCE && by_leaf) {
            let beam = look.key.xyz * (max(l.y, 0.) * crown_light) + irr;
            through += ll_bounce(seen.x, measured * leaf, passes, beam) * (ao_multi_bounce(ao_fetch(hit).a) / LK_PI);
        }
// ll:end
    }
// sf:CLUMP_SWARD+
// ll:off+
    if (look.sun.y > 0.04) {
// ll:on+
    if (look.sun.y > 0.04 && !by_leaf) {
// ll:end
        through = through * vec3<f32>(0.64, 0.60, 0.88);
    }
// sf:end
    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(through / lk_practical_gain(), 0.0);
    m.params = vec4<f32>(s.rough, 0.0, 0.0, 0.0);
    m.layer = -1;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;
    rm_emit = vec3<f32>(0.0);
    // the key light as the props' leaves take it on average: a texel's normals are its leaves'
    // (or its bark's) mean, as long as they agree (kappa); its share 1 - kappa lit as leaves facing
    // every way toward the eye (the mean of max(n.l, 0) over the eye's hemisphere: (1 + l.v) / 4),
    // so a crown does not light as one smooth surface. look_light leaves the key out (a geometric
    // normal from the sun), as the far cards' leaf volume does; added here with the far map's
    // shadow, fogged as look_light fogs.
    var lit: TiLit;
    lit.color = look_light(s, m, v, hit, -l, 0u);
    let vd = dot(hit - look.cam_pos.xyz, look.cam_fwd.xyz);
    let fog = select(lk_smooth(look.fog.x, look.fog.y, vd), lk_fog_out, SF_AAA_DETAIL);
    lit.color = vec4<f32>(lit.color.rgb + look.key.xyz * s.albedo * dif * sh / LK_PI * (1.0 - fog), lit.color.a);
// sf:TREE_TONE+
// ll:off+
    lit.color = tree_tone(lit.color, look.key.w, look.sun.y, fog);
// ll:on+
    if (!by_leaf) {
        lit.color = tree_tone(lit.color, look.key.w, look.sun.y, fog);
    }
// ll:end
// sf:end
    let clip = frame.view_proj * vec4<f32>(hit, 1.0);
    lit.depth = clamp(clip.z / clip.w, 0.0, 1.0);
// pp:off+
    if (TI_LATE_DISCARD && cut) {
// pp:on+
    if (TI_LATE_DISCARD && pp_cut) {
// pp:end
        discard;
    }
    return lit;
}

@fragment
fn ti_fs(in: TiOut) -> TiFrag {
    let l = ti_shade(in);
    var out: TiFrag;
    out.color = l.color;
    out.depth = l.depth;
    return out;
}

@fragment
fn ti_fs_ids(in: TiOut) -> TiFragIds {
    let l = ti_shade(in);
    var out: TiFragIds;
    out.color = l.color;
    out.ids = vec2<u32>(0xfffffffeu, 0u);
    out.depth = l.depth;
    return out;
}
