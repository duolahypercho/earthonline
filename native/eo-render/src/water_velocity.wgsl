// Lightweight reactive-mask velocity pass for the ocean/bay surface (`--motion-vectors`,
// `SF_MOTION_VECTORS`, water.rs `vel_pipe`). Composed after `common_source` (`water_common.wgsl`),
// `look_common_source()`, `sky_light_core.wgsl`, and `LOOK_EXT_WGSL`.
//
// Writes `vec4<f32>(2000.0 + reactive * 1000.0, 0.0, 0.0, 1.0)` into `sky-velocity` (`Rg16Float`)
// using read-only reversed-Z depth (`Greater`) so steeper foreground ripples and breaking surf
// tighten TAA history rejection gently without triggering grazing specular fireflies, while
// `motion_blur.wgsl` (`abs(v.x) < 1000.0`) ignores the reactive band for camera-only motion blur.

@group(0) @binding(0) var<uniform> wu: WaterU;
@group(0) @binding(1) var w_field: texture_2d<f32>;
@group(0) @binding(2) var w_disp: texture_2d_array<f32>;
@group(0) @binding(4) var w_repeat: sampler;
@group(0) @binding(5) var w_clamp: sampler;
@group(0) @binding(13) var<storage, read> w_patches: array<u32>;
@group(0) @binding(15) var w_expo: texture_2d<f32>;
@group(0) @binding(30) var<uniform> w_hulls: WHulls;
@group(1) @binding(0) var<uniform> look: Look;

const WS_WALL_REACH_M: f32 = -40.0;

struct WHull {
    pos: vec4<f32>,
    rot: vec4<f32>,
    ends: vec4<f32>,
    beam: array<vec4<f32>, 3>,
};

struct WHulls {
    n: vec4<u32>,
    h: array<WHull, 16>,
};

fn w_hull_beam(k: u32, z: f32) -> f32 {
    let e = w_hulls.h[k].ends;
    let s = (z - e.x) / max(e.y - e.x, 1e-3) * 8.0;
    if (s < 0.0 || s > 8.0) {
        return 0.0;
    }
    let i = min(u32(floor(s)), 7u);
    let a = w_hulls.h[k].beam[i / 4u][i % 4u];
    let b = w_hulls.h[k].beam[(i + 1u) / 4u][(i + 1u) % 4u];
    return mix(a, b, s - f32(i));
}

fn w_in_hull(p: vec3<f32>) -> bool {
    for (var k = 0u; k < min(w_hulls.n.x, 16u); k = k + 1u) {
        let h = w_hulls.h[k];
        let d = p - h.pos.xyz;
        if (dot(d.xz, d.xz) > h.ends.w * h.ends.w) {
            continue;
        }
        let q = vec4<f32>(-h.rot.xyz, h.rot.w);
        let t = 2.0 * cross(q.xyz, d);
        let l = d + q.w * t + cross(q.xyz, t);
        if (l.y < h.pos.w && l.y > -h.ends.z && abs(l.x) < w_hull_beam(k, l.z)) {
            return true;
        }
    }
    return false;
}

fn w_expo_set(xz: vec2<f32>) {
    let on_e = wu.wv_gg2.z > 0.5 && wg_gg2(1u);
    if (on_e) {
        let e = textureSampleLevel(w_expo, w_clamp, (xz - wu.wv_expo.xy) * wu.wv_expo.zw, 0.0);
        wg_ex = vec4<f32>(e.x, e.y * 2.0, e.z, 1.0);
    }
    wb_set(xz);
    if (wb.on > 0.0 && wg_ex.x >= 0.0) {
        wg_ex.x = mix(wg_ex.x, clamp(wb.kr, 0.0, 1.0), wb.on);
    }
}

fn w_field_at(xz: vec2<f32>) -> vec2<f32> {
    let dims = vec2<f32>(textureDimensions(w_field, 0));
    let t = (xz - wu.field.xy) / wu.field.zw * (dims - 1.0);
    return textureSampleLevel(w_field, w_clamp, (t + 0.5) / dims, 0.0).xy;
}

fn w_casc_uv(xz: vec2<f32>, c: u32) -> vec2<f32> {
    return xz / wu.sizes[c] + vec2<f32>(0.5 / 256.0);
}

fn w_wave_ramp(f: vec2<f32>) -> f32 {
    return wg_smooth(50.0, 220.0, f.x) * (1.0 - 0.6 * f.y) + 0.25 * f.y * wg_smooth(0.0, 60.0, f.x);
}

fn w_cascade_ramp(f: vec2<f32>) -> vec4<f32> {
    let r = w_wave_ramp(f);
    let wall = max(r, (1.0 - f.y) * wg_smooth(-5.0, 6.0, f.x));
    return vec4<f32>(r, r, wall, wall);
}

fn w_displacement_vel(base: vec2<f32>, spacing: f32, f: vec2<f32>) -> vec3<f32> {
    var disp = vec3<f32>(0.0);
    let local = wg_local(base);
    let gain = wg_action(base) * (1. + local.y);
    if (wu.flags.w > 0.5 && wv_feat(2048u)) {
        let ramp = w_cascade_ramp(f);
        if (ramp.z > 0.0) {
            let w = wg_band(spacing) * wg_cascade_amp(base.x) * ramp;
            for (var c = 0u; c < 4u; c = c + 1u) {
                if (w[c] > 0.0) {
                    disp = disp + textureSampleLevel(w_disp, w_repeat, w_casc_uv(base + local.zw, c), c, 0.0).xyz * (w[c] * gain[c]);
                }
            }
        }
    } else if (wu.flags.w > 0.5) {
        let ramp = w_wave_ramp(f);
        if (ramp > 0.0) {
            let w = wg_band(spacing) * wg_cascade_amp(base.x);
            for (var c = 0u; c < 4u; c = c + 1u) {
                if (w[c] > 0.0) {
                    disp = disp + textureSampleLevel(w_disp, w_repeat, w_casc_uv(base + local.zw, c), c, 0.0).xyz * (w[c] * gain[c]);
                }
            }
            disp = disp * ramp;
        }
    }
    disp.y += local.x;
    return disp;
}

struct VelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) base: vec2<f32>,
};

@vertex
fn vs_vel(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VelOut {
    let pid = w_patches[ii];
    let side = WG_PATCH_QUADS + 1u;
    let gi = f32((pid % WG_PATCHES) * WG_PATCH_QUADS + vi % side);
    let gj = f32((pid / WG_PATCHES) * WG_PATCH_QUADS + vi / side);
    let r = wu.fwd.w;
    var local = vec2<f32>(wg_axis(gi, r), wg_axis(gj, r));
    let last = f32(WG_PATCHES * WG_PATCH_QUADS);
    let sk = mix(12.0, 1.0, wg_smooth(60.0, 200.0, wu.cam.y - wu.grid.z));
    if (gi < 0.5 || gi > last - 0.5) {
        local.x = local.x * sk;
    }
    if (gj < 0.5 || gj > last - 0.5) {
        local.y = local.y * sk;
    }
    let base = wu.grid.xy + local;
    w_expo_set(base);
    let f = w_field_at(base);
    let spacing = max(wg_spacing(local.x, r), wg_spacing(local.y, r));
    let disp = w_displacement_vel(base, spacing, f);
    let world = vec3<f32>(base.x + disp.x, wu.grid.z + disp.y, base.y + disp.z);
    var o: VelOut;
    o.clip = wu.view_proj * vec4<f32>(world, 1.0);
    o.clip.z = max(o.clip.z, 1e-9);
    o.world = world;
    o.base = base;
    return o;
}

/// Reactive TAA weight for an ocean/bay fragment at view offset `to_cam`, shore signed
/// distance `signed` (m), and beach weight `beach` (0..1).
/// Grazing and mid/far wave facets suffer sub-pixel specular fireflies if TAA history is
/// rejected aggressively, so grazing/distant open water stays gently reactive (`~0.05`)
/// while steeper foreground ripples (`dist < 65 m`, `elev > 0.09`) and breaking beach
/// surf foam carry mild reactivity (`~0.16..0.32`).
fn w_vel_reactive(to_cam: vec3<f32>, signed: f32, beach: f32) -> f32 {
    let dist = length(to_cam);
    let elev = abs(to_cam.y) / max(dist, 1e-3);
    let near_w = 1.0 - smoothstep(10.0, 65.0, dist);
    let angle_w = smoothstep(0.09, 0.24, elev);
    let surf_w = beach * smoothstep(35.0, 0.0, signed) * (1.0 - smoothstep(20.0, 90.0, dist));
    return clamp(0.05 + 0.21 * near_w * angle_w + 0.08 * surf_w, 0.05, 0.32);
}

@fragment
fn fs_vel(in: VelOut) -> @location(0) vec4<f32> {
    if (skyu.taa.w <= 0.0005 && (u32(look.fog_color.w + 0.5) & 256u) == 0u) {
        discard;
    }
    let fs = w_field_at(in.base);
    let signed = fs.x;
    let beach = fs.y;
    var mask = select(wu.flags.z, wu.probe.w, beach > 0.5);
    if (wv_feat(64u)) {
        mask = select(WS_WALL_REACH_M, wu.probe.w, beach > 0.5);
    }
    let reach = wg_reach();
    let in_field = all(in.world.xz > wu.field.xy) && all(in.world.xz < wu.field.xy + wu.field.zw);
    let cut_land = (signed < mask && in_field)
        || in.world.x < reach.x
        || in.world.x > reach.z
        || in.world.z < reach.y
        || in.world.z > reach.w;
    if (cut_land) {
        discard;
    }
    if (wv_feat(4096u) && w_in_hull(in.world)) {
        discard;
    }
    let reactive = w_vel_reactive(wu.cam.xyz - in.world, signed, beach);
    return vec4<f32>(2000.0 + reactive * 1000.0, 0.0, 0.0, 1.0);
}
