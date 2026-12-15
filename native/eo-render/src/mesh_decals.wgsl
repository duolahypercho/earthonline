// (`--decals-by-cause`, Priority 6 / SU3) Reversed-Z depth-biased Mesh Decal pass.
// Draws authored/cause-driven world decal quads (grates, manholes, doorway thresholds,
// utility plaques, surface stains) with perturbed normals, roughness, and PBR sun/ambient shading.

struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    amb_col: vec4<f32>,
};

struct MeshDecal {
    center_kind: vec4<f32>,
    normal_hw: vec4<f32>,
    tangent_hh: vec4<f32>,
    tint_rough: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> decals: array<MeshDecal>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec3<f32>,
    @location(4) tint_rough: vec4<f32>,
    @location(5) @interpolate(flat) kind: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    let q = quad[vid];
    let d = decals[iid];
    let n = normalize(d.normal_hw.xyz);
    let t = normalize(d.tangent_hh.xyz - n * dot(d.tangent_hh.xyz, n));
    let b = normalize(cross(n, t));
    // Slight normal offset (12 mm) + hardware reversed-Z depth bias prevents z-fighting on cambered streets.
    let world = d.center_kind.xyz + n * 0.012 + t * (q.x * d.normal_hw.w) + b * (q.y * d.tangent_hh.w);
    var o: VsOut;
    o.clip = u.view_proj * vec4<f32>(world, 1.0);
    o.uv = q * 0.5 + vec2<f32>(0.5);
    o.world = world;
    o.normal = n;
    o.tangent = t;
    o.tint_rough = d.tint_rough;
    o.kind = bitcast<u32>(d.center_kind.w);
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dist = length(u.cam_pos.xyz - in.world);
    let dist_fade = 1.0 - smoothstep(45.0, 90.0, dist);
    if (dist_fade <= 0.01) {
        discard;
    }
    let p = in.uv * 2.0 - vec2<f32>(1.0);
    let r = length(p);
    var alpha = 0.0;
    var alb = in.tint_rough.rgb;
    var rough = in.tint_rough.a;
    var metal = 0.0;
    var n_pert = vec2<f32>(0.0);

    if (in.kind == 0u) {
        // Storm grate: recessed black drainage throat + high-contrast brushed galvanized/cast-iron frame & bars + concrete collar.
        let box_e = max(abs(p.x), abs(p.y));
        alpha = (1.0 - smoothstep(0.90, 0.99, box_e)) * dist_fade;
        let collar = smoothstep(0.80, 0.86, box_e);
        let frame = smoothstep(0.68, 0.76, box_e) * (1.0 - collar);
        let bar_f = abs(fract(in.uv.x * 7.0) - 0.5);
        let bar = (1.0 - smoothstep(0.18, 0.28, bar_f)) * (1.0 - smoothstep(0.68, 0.74, box_e));
        let metal_mask = clamp(frame + bar, 0.0, 1.0);
        let throat_col = vec3<f32>(0.008, 0.009, 0.011);
        let iron_col = vec3<f32>(0.36, 0.38, 0.42);
        let collar_col = vec3<f32>(0.42, 0.40, 0.36);
        alb = mix(mix(throat_col, iron_col, metal_mask), collar_col, collar);
        metal = mix(0.0, 0.84, metal_mask) * (1.0 - collar);
        rough = mix(mix(0.96, 0.30, metal_mask), 0.78, collar);
        n_pert = vec2<f32>(sign(p.x) * (frame * 0.35 + bar * 0.25), sign(p.y) * frame * 0.35);
    } else if (in.kind == 1u) {
        // SFPUC cast-iron manhole cover: dark asphalt seal collar + raised metallic rim + radial lug pattern.
        alpha = (1.0 - smoothstep(0.90, 0.99, r)) * dist_fade;
        let collar = smoothstep(0.80, 0.86, r);
        let rim = smoothstep(0.66, 0.76, r) * (1.0 - collar);
        let lug = sin(p.x * 32.0) * sin(p.y * 32.0) * 0.5 + 0.5;
        let ring = smoothstep(0.32, 0.38, r) * (1.0 - smoothstep(0.42, 0.48, r));
        let iron = vec3<f32>(0.30, 0.28, 0.25) * (0.72 + 0.48 * rim + 0.26 * lug + 0.32 * ring);
        alb = mix(iron, vec3<f32>(0.04, 0.04, 0.045), collar);
        metal = mix(0.80, 0.0, collar);
        rough = mix(clamp(0.38 - rim * 0.14 - ring * 0.10, 0.20, 0.65), 0.88, collar);
        n_pert = vec2<f32>(cos(p.x * 32.0) * 0.28, cos(p.y * 32.0) * 0.28) * (1.0 - collar);
    } else if (in.kind == 2u) {
        // Worn brushed-brass & dark stone shopfront doorway threshold plate.
        let box_e = max(abs(p.x), abs(p.y));
        alpha = (1.0 - smoothstep(0.82, 0.98, box_e)) * 0.85 * dist_fade;
        let tread = sin(in.uv.y * 42.0) * 0.5 + 0.5;
        alb = vec3<f32>(0.24, 0.20, 0.15) * (0.72 + 0.42 * tread);
        metal = 0.68;
        rough = mix(0.48, 0.28, tread);
        n_pert = vec2<f32>(0.0, cos(in.uv.y * 42.0) * 0.26);
    } else if (in.kind == 3u) {
        // Architectural utility plaque / wall access cover.
        let box_e = max(abs(p.x), abs(p.y));
        alpha = (1.0 - smoothstep(0.90, 0.99, box_e)) * dist_fade;
        let bevel = smoothstep(0.78, 0.90, box_e);
        alb = in.tint_rough.rgb * (1.0 - bevel * 0.22);
        metal = 0.65;
        n_pert = vec2<f32>(sign(p.x) * bevel * 0.35, sign(p.y) * bevel * 0.35);
    } else {
        // Organic surface stain / moisture halo.
        let n0 = fract(sin(dot(floor(in.uv * 16.0), vec2<f32>(127.1, 311.7))) * 43758.5453);
        alpha = (1.0 - smoothstep(0.25, 0.95, r + (n0 - 0.5) * 0.22)) * 0.48 * dist_fade;
        alb = in.tint_rough.rgb * 0.38;
        rough = 0.88;
    }

    if (alpha <= 0.005) {
        discard;
    }
    let n0 = normalize(in.normal);
    let t = normalize(in.tangent - n0 * dot(in.tangent, n0));
    let b = normalize(cross(n0, t));
    let n = normalize(n0 + t * n_pert.x + b * n_pert.y);
    let v = normalize(u.cam_pos.xyz - in.world);
    let l = normalize(u.sun_dir.xyz);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 0.02);
    let h = normalize(l + v);
    let nh = max(dot(n, h), 0.0);
    let a = rough * rough;
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / max(3.14159265 * dd * dd, 1e-4);
    let f0 = mix(vec3<f32>(0.04), alb, metal);
    let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - nv, 5.0);
    let diff = alb * (1.0 - metal) / 3.14159265;
    let spec = f0 * min(d_ggx * 0.32, 6.0);
    let sky_spec = u.amb_col.rgb * fres * (0.45 + 0.55 * metal) / 3.14159265;
    let col = u.amb_col.rgb * diff * 0.85 + sky_spec + u.sun_col.rgb * nl * (diff + spec);
    return vec4<f32>(col, alpha);
}
