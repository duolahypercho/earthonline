// (`--tree-impostors`) The impostors' casters in the far sun shadow map (far_shadow.rs, after
// its cells; appended to tree_impostors_common.wgsl and the constants tree_impostors.rs
// writes): each tagged far tree a quad facing the sun at its form's centre, its outline the
// coverage of the three views nearest the sun's direction in the form's frame (the shape the
// near trees' leaves cast, from the same forms), blended as the camera's impostor blends them.
// One ring's view-projection (dynamic uniform offset), every tree drawn (the vertex stage drops
// the untagged and hidden ones; the rasterizer clips to the tile's scissor).

struct ShadowView {
    view_proj: mat4x4<f32>,
    copy_step: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sv: ShadowView;
@group(0) @binding(1) var<storage, read> ft_trees: array<FarTree>;
@group(0) @binding(2) var ti_albedo: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read> ti_info: array<TiInfo>;
@group(0) @binding(4) var ti_sampler: sampler;

struct TsOut {
    @builtin(position) clip: vec4<f32>,
    // the corner on the quad, in units of the form's half side (-1..1, the views' plane)
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) views: vec4<u32>,
    @location(2) @interpolate(flat) weights: vec3<f32>,
    // the views' planes' right and up in the form's frame, as the quad's (one sun for all three)
    @location(3) @interpolate(flat) frame_r: vec3<f32>,
    @location(4) @interpolate(flat) frame_u: vec3<f32>,
};

@vertex
fn ti_shadow_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TsOut {
    var out: TsOut;
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    let t = ft_trees[ii];
    if ((t.species & TI_FLAG) == 0u || t.height <= 0.0) {
        return out;
    }
    let layer = (t.species >> TI_INDEX_SHIFT) & 0xfffu;
    let info = ti_info[layer];
    let sc = ti_scale(t, info);
    let a = ti_yaw(t);
    let cs = vec2<f32>(cos(a), sin(a));
    let centre = t.pos + ti_rot(cs, info.center * sc);
    // the light's depth axis (the orthographic map's third row): from the sun into the scene
    let m = sv.view_proj;
    let into = normalize(vec3<f32>(m[0].z, m[1].z, m[2].z));
    // the quad across the sun at the centre, the form's sphere wide
    var right = cross(vec3<f32>(0.0, 1.0, 0.0), -into);
    if (dot(right, right) < 1e-6) {
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(-into, right);
    var k = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = k[vi % 6u];
    let rw = info.radius * max(max(sc.x, sc.y), sc.z);
    out.clip = sv.view_proj * vec4<f32>(centre + (right * c.x + up * c.y) * rw, 1.0);
    out.at = c * (rw / info.radius); // (the form's units: the quad's half side over the views')
    // the sun's direction in the form's frame: the grid's triangle round it
    let g = ti_oct_grid(normalize(ti_unrot(cs, -into) / sc));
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
    out.views = vec4<u32>(u32(va.x) | (u32(va.y) << 8u), u32(vb.x) | (u32(vb.y) << 8u), u32(vc.x) | (u32(vc.y) << 8u), layer);
    let w2 = max(w, vec3<f32>(0.0)) * max(w, vec3<f32>(0.0));
    out.weights = w2 / max(w2.x + w2.y + w2.z, 1e-6); // (as the camera's: tree_impostors.wgsl)
    // the quad's axes in the form's frame (scale taken off), to read each view where its point is
    out.frame_r = ti_unrot(cs, right) / sc;
    out.frame_u = ti_unrot(cs, up) / sc;
    return out;
}

@fragment
fn ti_shadow_fs(in: TsOut) {
    let layer = in.views.w;
    // the quad point in the form's frame (units of its half side): the views' planes cross the
    // centre, each read at its own projection of the point (the sun is far: no parallax)
    let q = in.frame_r * in.at.x + in.frame_u * in.at.y;
    var cover = 0.0;
// far:FULL+
    var pass_w = 0.0;
    var all_w = 0.0;
// far:end
    for (var k = 0u; k < 3u; k = k + 1u) {
        let w = in.weights[k];
        if (w <= 1e-4) {
            continue;
        }
        let v = in.views[k];
        let g = vec2<f32>(f32(v & 255u), f32((v >> 8u) & 255u));
        let f = ti_frame_dir(g);
        let r = ti_right(f);
        let u = cross(f, r);
        let p = vec2<f32>(dot(q, r), dot(q, u));
        if (abs(p.x) <= 1.0 && abs(p.y) <= 1.0) {
// far:FULL-
            cover = cover + w * textureSampleLevel(ti_albedo, ti_sampler, ti_view_uv(g, p, TI_SHADOW_LOD, TI_FRAME), i32(layer), TI_SHADOW_LOD).a;
// far:FULL+
            let a = textureSampleLevel(ti_albedo, ti_sampler, ti_view_uv(g, p, TI_SHADOW_LOD, TI_FRAME), i32(layer), TI_SHADOW_LOD).a;
            pass_w += select(0.0, w, a >= 0.5);
// far:end
        }
// far:FULL+
        all_w += w;
// far:end
    }
// far:FULL-
    if (cover < 0.5) {
        discard;
    }
// far:FULL+
    if (!ti_cover_pass(pass_w, all_w, in.clip.xy)) {
        discard;
    }
// far:end
}
// sf:BOUNCE_COLOR+

// (`--bounce-color`, far_shadow.rs) ring 1 with its albedo layer: the same outline, and the
// views' leaf and bark albedo (the layers' rgb, sRGB: decoded by the sampler) over it, each
// view weighted as above where it covers the point.
@fragment
fn ti_shadow_albedo_fs(in: TsOut) -> @location(0) vec4<f32> {
    let layer = in.views.w;
    let q = in.frame_r * in.at.x + in.frame_u * in.at.y;
    var cover = 0.0;
    var rgb = vec3<f32>(0.0);
// far:FULL+
    var pass_w = 0.0;
    var all_w = 0.0;
// far:end
    for (var k = 0u; k < 3u; k = k + 1u) {
        let w = in.weights[k];
        if (w <= 1e-4) {
            continue;
        }
        let v = in.views[k];
        let g = vec2<f32>(f32(v & 255u), f32((v >> 8u) & 255u));
        let f = ti_frame_dir(g);
        let r = ti_right(f);
        let u = cross(f, r);
        let p = vec2<f32>(dot(q, r), dot(q, u));
        if (abs(p.x) <= 1.0 && abs(p.y) <= 1.0) {
            let s = textureSampleLevel(ti_albedo, ti_sampler, ti_view_uv(g, p, TI_SHADOW_LOD, TI_FRAME), i32(layer), TI_SHADOW_LOD);
            cover = cover + w * s.a;
            rgb = rgb + w * s.a * s.rgb;
// far:FULL+
            pass_w += select(0.0, w, s.a >= 0.5);
// far:end
        }
// far:FULL+
        all_w += w;
// far:end
    }
// far:FULL-
    if (cover < 0.5) {
        discard;
    }
// far:FULL+
    if (!ti_cover_pass(pass_w, all_w, in.clip.xy)) {
        discard;
    }
// far:end
    return vec4<f32>(rgb / cover, 1.0);
}
// sf:end
