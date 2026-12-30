// (`--car-tyre-fx`) Rubber on the road, and smoke and dust off sliding tyres (tyre_fx.rs).
// Its own module: without the switch no pipeline is made and no other shader text changes.
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    // The light a soft cloud scatters: the sky's and half the sun's, scene units.
    light: vec4<f32>,
};

// from.xyz, half width; to.xyz, darkness; the road's normal.
struct Mark {
    from_hw: vec4<f32>,
    to_dark: vec4<f32>,
    normal: vec4<f32>,
};

// centre.xyz, radius; albedo, opacity; the ground's height.
struct Puff {
    at_radius: vec4<f32>,
    albedo_alpha: vec4<f32>,
    ground: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> marks: array<Mark>;
@group(0) @binding(2) var<storage, read> puffs: array<Puff>;

const CORNER = array<vec2<f32>, 6>(
    vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
);

struct MarkOut {
    @builtin(position) clip: vec4<f32>,
    // across, -1..1
    @location(0) across: f32,
    @location(1) dark: f32,
    @location(2) world: vec3<f32>,
};

@vertex
fn mark_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> MarkOut {
    var corner = CORNER;
    let c = corner[vid];
    let m = marks[iid];
    let along = m.to_dark.xyz - m.from_hw.xyz;
    let side = normalize(cross(m.normal.xyz, along));
    // 12 mm proud of the road, as the mesh decals sit
    let world = m.from_hw.xyz + along * c.x + side * (c.y * m.from_hw.w) + m.normal.xyz * 0.012;
    var o: MarkOut;
    o.clip = u.view_proj * vec4<f32>(world, 1.0);
    o.across = c.y;
    o.dark = m.to_dark.w;
    o.world = world;
    return o;
}

// What the rubber leaves of the light the road sends back (blended dst x src).
@fragment
fn mark_fs(in: MarkOut) -> @location(0) vec4<f32> {
    let far = 1.0 - smoothstep(60.0, 110.0, length(u.cam_pos.xyz - in.world));
    // soft shoulders, and the tread's ribs
    let edge = 1.0 - smoothstep(0.7, 1.0, abs(in.across));
    let rib = 0.85 + 0.15 * smoothstep(0.2, 0.5, abs(fract(in.across * 2.0) - 0.5));
    let keep = 1.0 - 0.72 * in.dark * edge * rib * far;
    return vec4<f32>(keep, keep, keep, 1.0);
}

struct PuffOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) albedo_alpha: vec4<f32>,
    // height above the ground
    @location(2) height: f32,
};

@vertex
fn puff_vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> PuffOut {
    var corner = CORNER;
    let c = vec2<f32>(corner[vid].x * 2.0 - 1.0, corner[vid].y);
    let p = puffs[iid];
    let view = normalize(p.at_radius.xyz - u.cam_pos.xyz);
    let right = normalize(cross(view, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
    let up = cross(right, view);
    let world = p.at_radius.xyz + (right * c.x + up * c.y) * p.at_radius.w;
    var o: PuffOut;
    o.clip = u.view_proj * vec4<f32>(world, 1.0);
    o.uv = c;
    o.albedo_alpha = p.albedo_alpha;
    o.height = world.y - p.ground.x;
    return o;
}

@fragment
fn puff_fs(in: PuffOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    // no hard line where the card meets the road
    let soft = max(1.0 - r2, 0.0) * smoothstep(0.0, 0.25, in.height);
    let lumps = 0.75 + 0.25 * sin(in.uv.x * 7.0) * sin(in.uv.y * 6.0);
    return vec4<f32>(in.albedo_alpha.rgb * u.light.rgb, in.albedo_alpha.a * soft * soft * lumps);
}
