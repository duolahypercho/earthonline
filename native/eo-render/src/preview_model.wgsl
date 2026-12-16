// An input adapter for draw.wgsl's Surface and the city's look_light.
// GLB coordinates and normal maps are Y-up and use the glTF UV convention.
struct PreviewInstance {
    position_scale: vec4f,
    turn: vec4f,
    base: vec4f,
    properties: vec4f,
    emission: vec4f,
}
@group(2) @binding(0) var<uniform> preview: PreviewInstance;
@group(2) @binding(1) var preview_base: texture_2d<f32>;
@group(2) @binding(2) var preview_normal: texture_2d<f32>;
@group(2) @binding(3) var preview_orm: texture_2d<f32>;
@group(2) @binding(4) var preview_sampler: sampler;

struct PreviewVertex {
    @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) color: vec4f,
}

fn preview_rotate(p: vec3f) -> vec3f {
    let c = preview.turn.x;
    let s = preview.turn.y;
    return vec3f(p.x*c + p.z*s, p.y, p.z*c - p.x*s);
}

@vertex
fn preview_vs(@location(0) p: vec3f, @location(1) n: vec3f,
              @location(2) uv: vec2f, @location(3) color: vec4f) -> PreviewVertex {
    let world = preview.position_scale.xyz + preview_rotate(p) * preview.position_scale.w;
    return PreviewVertex(frame.view_proj * vec4f(world, 1.), world, preview_rotate(n), uv, color);
}

@fragment
fn preview_fs(in: PreviewVertex) -> @location(0) vec4f {
    let base = textureSample(preview_base, preview_sampler, in.uv) * preview.base * in.color;
    let orm = textureSample(preview_orm, preview_sampler, in.uv).rgb;
    let mapped = textureSample(preview_normal, preview_sampler, in.uv).xyz * 2. - 1.;
    let v = normalize(frame.cam_pos.xyz - in.world);
    let n = normalize(select(-in.normal, in.normal, dot(in.normal, v) >= 0.));
    let px = dpdx(in.world);
    let py = dpdy(in.world);
    let ux = dpdx(in.uv);
    let uy = dpdy(in.uv);
    let t = cross(py, n) * ux.x + cross(n, px) * uy.x;
    let b = cross(py, n) * ux.y + cross(n, px) * uy.y;
    let inv = inverseSqrt(max(1e-14, max(dot(t,t), dot(b,b))));
    let detail = (t * mapped.x + b * mapped.y) * inv * preview.properties.z;
    let normal = normalize(n * max(mapped.z, 0.05) + detail);
    if (base.a < preview.properties.w) { discard; }
    var m: Material;
    m.base = base;
    m.emissive = vec4f(preview.emission.xyz, 0.);
    m.params = preview.properties;
    m.flags = select(0u, F_GLASS, preview.emission.w > 0.5);
    let alpha = select(1., base.a, preview.turn.z > 0.5);
    let surf = Surface(base.rgb, clamp(orm.g * m.params.x, 0.035, 1.), orm.b * m.params.y, orm.r, normal, alpha, -1);
    return look_light(surf, m, v, in.world, n, 0u);
}
