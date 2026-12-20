// Every pass addresses the same selected root and calls the colour pose.
@vertex
fn grass_page_vs(@builtin(vertex_index) vi: u32, @location(0) ii: u32) -> GrassOut {
    return grass_live(vi, ii);
}

struct GrassShadowView { vp: mat4x4f, copy_step: vec4f }
@group(1) @binding(100) var<uniform> grass_shadow: GrassShadowView;
struct GrassDepth {
    @builtin(position) clip: vec4f,
    @location(0) blade: vec4f,
    @location(1) extra: vec4f,
}

@vertex
fn grass_shadow_vs(@builtin(vertex_index) vi: u32, @location(0) ii: u32) -> GrassDepth {
    let p = grass_live(vi, ii);
    var clip = grass_shadow.vp * vec4f(p.world, 1.0);
    // Reprojection must never turn the disabled-blade sentinel into a caster.
    if (all(p.clip == vec4f(0.0, 0.0, 2.0, 1.0))) { clip = p.clip; }
    return GrassDepth(clip, p.blade, p.extra);
}

@fragment
fn grass_shadow_fs(in: GrassDepth) {
    if (grass_cut(in.blade, in.extra)) { discard; }
}

struct GrassPrevious {
    eye: vec4f,
    wind: vec4f,
    clock: vec4f,
    impulse_params: vec4f,
    impulses: array<vec4f, 16>,
}
@group(3) @binding(0) var<uniform> grass_prev: GrassPrevious;
struct GrassVelocity {
    @builtin(position) clip: vec4f,
    @location(0) cur: vec4f,
    @location(1) prev: vec4f,
    @location(2) blade: vec4f,
    @location(3) extra: vec4f,
}

@vertex
fn grass_velocity_vs(@builtin(vertex_index) vi: u32, @location(0) ii: u32) -> GrassVelocity {
    let p = grass_live(vi, ii);
    let q = grass_prior_pose(vi, ii);
    let previous = select(q.world, p.world, all(q.clip == vec4f(0.0, 0.0, 2.0, 1.0)) || abs(q.blade.w - p.blade.w) > 0.5);
    return GrassVelocity(p.clip, skyu.vp * vec4f(p.world, 1.0),
                         skyu.prev_vp * vec4f(previous, 1.0), p.blade, p.extra);
}

@fragment
fn grass_velocity_fs(in: GrassVelocity) -> @location(0) vec4f {
    if (grass_cut(in.blade, in.extra) || in.prev.w <= 1e-6 || in.cur.w <= 1e-6) { discard; }
    let motion = (in.cur.xy / in.cur.w - in.prev.xy / in.prev.w) * vec2f(0.5, -0.5);
    return vec4f(motion, 0.0, 1.0);
}
