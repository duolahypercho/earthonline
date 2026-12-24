// Instanced Tier A 3D interior room shader (`--hybrid-rooms`, hybrid_rooms.rs).
// Appended to `look::props_city_base_source()` so it shares `@group(0)` (`frame`)
// and `@group(1)` (`look`, cascaded shadow map `lk_shadow`, `lk_ao`, clustered
// `sky_local_lights_ao`, cloud shadows, and fog) with the city pass.
//
// Draws both opaque parts per qualified `PlannedRoom`:
//   - Part 1 (`aux.w < 0.5`): Parametric 3D architectural shell (inward-facing
//     box + fixed-meter baseboard, wainscot chair rail, crown molding, ceiling
//     coffer beams, and practical ceiling luminaire), shaded with world/room-meter
//     wood planks / marble terrazzo / acoustic tiles / matte plaster (zero stretching).
//   - Part 2 (`aux.w >= 0.5`): Unstretched Blender 3D furniture cluster GLBs
//     (8 archetypes in `hr_albedo`/`hr_normal`/`hr_orm`/`hr_emissive` 2D texture
//     arrays), clipped strictly inside the safe room box so zero geometry ever
//     pokes outside any wall or window.

const HR_FLAG_SHELL: u32 = 1u;
const HR_FLAG_FURN: u32 = 2u;
const HR_FLAG_FLIP_X: u32 = 4u;

const HR_KIND_RES: u32 = 0u;
const HR_KIND_SHOP: u32 = 1u;
const HR_KIND_OFFICE: u32 = 2u;
const HR_KIND_LOBBY: u32 = 3u;

const HR_NIGHT_WHITE_K: f32 = 4300.0;

struct HrInstance {
    origin_rw: vec4<f32>,
    right_rh: vec4<f32>,
    into_dsafe: vec4<f32>,
    wall_kelvin: vec4<f32>,
    floor_scale: vec4<f32>,
    furn_off_seed: vec4<f32>,
    tags: vec4<u32>,
};

@group(2) @binding(0) var<storage, read> hr_instances: array<HrInstance>;
@group(2) @binding(1) var<storage, read> hr_visible: array<u32>;
@group(2) @binding(2) var hr_albedo: texture_2d_array<f32>;
@group(2) @binding(3) var hr_normal: texture_2d_array<f32>;
@group(2) @binding(4) var hr_orm: texture_2d_array<f32>;
@group(2) @binding(5) var hr_emissive: texture_2d_array<f32>;
@group(2) @binding(6) var hr_samp: sampler;

struct HrOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    // Physical room-local metres: x in [-rw/2, rw/2], y in [0, rh], z in [-d_safe, 0].
    @location(2) local_pos: vec3<f32>,
    @location(3) uv: vec2<f32>,
    // x = unused, y = shell part_id (0=floor,1=wall,2=trim,3=ceil,4=lamp), z = ao_hint, w = is_furn
    @location(4) aux: vec4<f32>,
    @location(5) @interpolate(flat) inst: u32,
};

@vertex
fn hr_vs(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) aux: vec4<f32>,
    @builtin(instance_index) ii: u32,
) -> HrOut {
    let vis_len = max(arrayLength(&hr_visible), 1u);
    let idx = hr_visible[min(ii, vis_len - 1u)];
    let inst = hr_instances[idx];

    let origin = inst.origin_rw.xyz;
    let rw = inst.origin_rw.w;
    let right = inst.right_rh.xyz;
    let rh = inst.right_rh.w;
    let into = inst.into_dsafe.xyz;
    let d_safe = inst.into_dsafe.w;
    let is_furn = aux.w > 0.5;
    let flip_x = (inst.tags.y & HR_FLAG_FLIP_X) != 0u;

    var local_pos: vec3<f32>;
    var local_n: vec3<f32>;
    if (!is_furn) {
        // Parametric architectural shell: normalized box anchor * (rw, rh, d_safe)
        // plus fixed physical-meter molding offsets (uv.x, uv.y, aux.x) so baseboards,
        // chair rails, crown moldings, and coffer beams never stretch.
        let raw = vec3<f32>(
            pos.x * rw + uv.x,
            pos.y * rh + uv.y,
            pos.z * d_safe + aux.x,
        );
        local_pos = clamp(
            raw,
            vec3<f32>(-0.5 * rw, 0.0, -d_safe),
            vec3<f32>(0.5 * rw, rh, 0.0),
        );
        local_n = normalize(normal);
    } else {
        let s = inst.floor_scale.w;
        let fx = select(1.0, -1.0, flip_x);
        local_pos = vec3<f32>(pos.x * fx, pos.y, pos.z) * s + inst.furn_off_seed.xyz;
        local_n = normalize(vec3<f32>(normal.x * fx, normal.y, normal.z));
    }

    // Right-handed glTF Y-up room basis: +X = right, +Y = up, -Z = into.
    let world = origin
        + right * local_pos.x
        + vec3<f32>(0.0, local_pos.y, 0.0)
        + into * (-local_pos.z);
    let world_n = normalize(
        right * local_n.x
        + vec3<f32>(0.0, local_n.y, 0.0)
        + into * (-local_n.z)
    );

    var out: HrOut;
    out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 5u, idx & 31u);
    out.world = world;
    out.world_n = world_n;
    out.local_pos = local_pos;
    out.uv = uv;
    out.aux = aux;
    out.inst = idx;
    return out;
}

// Blackbody colour fit matching `rooms.wgsl::fg_kelvin` / `fg_lamp`.
fn hr_srgb1(c: f32) -> f32 {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

fn hr_kelvin_raw(kelvin: f32) -> vec3<f32> {
    let t = clamp(kelvin, 1800.0, 9000.0) / 100.0;
    var r = 1.0;
    var g = 0.0;
    if (t <= 66.0) {
        g = clamp((99.4708025861 * log(t) - 161.1195681661) / 255.0, 0.0, 1.0);
    } else {
        r = clamp(329.698727446 * pow(t - 60.0, -0.1332047592) / 255.0, 0.0, 1.0);
        g = clamp(288.1221695283 * pow(t - 60.0, -0.0755148492) / 255.0, 0.0, 1.0);
    }
    var b = 1.0;
    if (t <= 19.0) {
        b = 0.0;
    } else if (t < 66.0) {
        b = clamp((138.5177312231 * log(t - 10.0) - 305.0447927307) / 255.0, 0.0, 1.0);
    }
    let c = vec3<f32>(hr_srgb1(r), hr_srgb1(g), hr_srgb1(b));
    return c / max(c.r, max(c.g, c.b));
}

fn hr_lamp_color(kelvin: f32) -> vec3<f32> {
    let c = hr_kelvin_raw(kelvin) / hr_kelvin_raw(HR_NIGHT_WHITE_K);
    return c / max(c.r, max(c.g, c.b));
}

// Screen-space derivative cotangent frame for glTF normal maps (handles both
// unflipped and flip_x mirrored furniture without needing stored tangents).
fn hr_perturb_normal(
    ng: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    duv1: vec2<f32>,
    duv2: vec2<f32>,
    map_n: vec3<f32>,
) -> vec3<f32> {
    let dp2perp = cross(dp2, ng);
    let dp1perp = cross(ng, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    let inv_max = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-10));
    if (dot(t, t) + dot(b, b) < 1e-10) {
        return ng;
    }
    let tn = t * inv_max;
    let bn = b * inv_max;
    return normalize(tn * map_n.x + bn * map_n.y + ng * max(map_n.z, 0.05));
}

struct HrMat {
    albedo: vec3<f32>,
    rough: f32,
    metal: f32,
    ao: f32,
    emissive: vec3<f32>,
    n: vec3<f32>,
};

// sf:PROCEDURAL_AA_ALL+
var<private> hr_fw_lp: vec3<f32> = vec3<f32>(1e-4);
// sf:end

// Procedural physical-meter architectural shell finishes (zero UV stretching).
fn hr_shell_material(
    inst: HrInstance,
    lp: vec3<f32>,
    ng: vec3<f32>,
    part_id: u32,
    ao_hint: f32,
) -> HrMat {
    var m: HrMat;
    m.n = ng;
    m.metal = 0.0;
    m.emissive = vec3<f32>(0.0);

    let rw = inst.origin_rw.w;
    let rh = inst.right_rh.w;
    let d_safe = inst.into_dsafe.w;
    let wall_rgb = inst.wall_kelvin.xyz;
    let floor_rgb = inst.floor_scale.xyz;
    let seed = inst.furn_off_seed.w;
    let arch = inst.tags.x;
    let kind = inst.tags.z;

    // Room-corner and ceiling/floor junction ambient occlusion in physical metres.
    let dx_edge = max(0.5 * rw - abs(lp.x), 0.0);
    let dy_floor = max(lp.y, 0.0);
    let dy_ceil = max(rh - lp.y, 0.0);
    let dz_back = max(lp.z + d_safe, 0.0);
    let corner_w = smoothstep(0.0, 0.36, dx_edge);
    let corner_v = smoothstep(0.0, 0.28, min(dy_floor, dy_ceil));
    let corner_b = smoothstep(0.0, 0.42, dz_back);
    let cavity = mix(0.56, 1.0, corner_w * 0.42 + corner_v * 0.36 + corner_b * 0.22);
    let depth_ao = mix(1.0, 0.74, clamp(-lp.z / max(d_safe, 1.0), 0.0, 1.0));
    m.ao = clamp(ao_hint * cavity * depth_ao, 0.28, 1.0);

    let ph = vec2<f32>(seed * 19.7, seed * 31.3);

    if (part_id == 0u) {
        // Floor: physical-meter planar coordinates (x, -z).
        let fp = vec2<f32>(lp.x, -lp.z) + ph * 0.13;
        if (kind == HR_KIND_LOBBY || arch == 1u) {
            // Honed stone / marble / terrazzo tiles (0.60 m square grid).
            let grid = fp / 0.60;
            let cell = floor(grid);
            let f = fract(grid);
            var seam = smoothstep(0.0, 0.012, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
            var tv = st_hash(cell + ph);
            var vein = st_noise(fp * 2.4 + vec2<f32>(tv * 7.0, 0.0)) * 0.5
                     + st_noise(fp * 7.5 + vec2<f32>(0.0, tv * 11.0)) * 0.5;
// sf:PROCEDURAL_AA_ALL+
            let fw_fp = vec2<f32>(hr_fw_lp.x, hr_fw_lp.z);
            seam = 1.0 - aa_filtered_grid(grid, vec2<f32>(0.012), fw_fp / 0.60);
            let tile_keep = 1.0 - smoothstep(0.30, 0.90, max(fw_fp.x, fw_fp.y) / 0.60);
            let vein_keep = 1.0 - smoothstep(0.08, 0.30, max(fw_fp.x, fw_fp.y));
            tv = mix(0.5, tv, tile_keep);
            vein = mix(0.5, vein, vein_keep);
// sf:end
            let tile_col = floor_rgb * (0.86 + 0.22 * tv + 0.10 * (vein - 0.5));
            m.albedo = mix(floor_rgb * 0.48, tile_col, seam);
            m.rough = mix(0.72, 0.22 + 0.12 * vein, seam);
        } else if (kind == HR_KIND_OFFICE) {
            // Commercial modular carpet tiles (0.50 m grid, subtle alternating nap).
            let grid = fp / 0.50;
            let cell = floor(grid);
            let f = fract(grid);
            var seam = smoothstep(0.0, 0.016, min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)));
            let checker = ((i32(cell.x) + i32(cell.y)) & 1);
            var weave = st_noise(fp * select(vec2<f32>(28.0, 8.0), vec2<f32>(8.0, 28.0), checker != 0));
            var nap = select(0.95, 1.05, checker != 0);
// sf:PROCEDURAL_AA_ALL+
            let fw_fp = vec2<f32>(hr_fw_lp.x, hr_fw_lp.z);
            seam = 1.0 - aa_filtered_grid(grid, vec2<f32>(0.016), fw_fp / 0.50);
            let tile_keep = 1.0 - smoothstep(0.25, 0.85, max(fw_fp.x, fw_fp.y) / 0.50);
            let weave_keep = 1.0 - smoothstep(0.012, 0.05, max(fw_fp.x, fw_fp.y));
            nap = mix(1.0, nap, tile_keep);
            weave = mix(0.5, weave, weave_keep);
// sf:end
            m.albedo = floor_rgb * nap * (0.90 + 0.16 * weave) * mix(0.82, 1.0, seam);
            m.rough = 0.88;
        } else {
            // San Francisco hardwood planks (0.11 m wide x 1.35 m staggered boards).
            let row = floor(fp.x / 0.11);
            let stagger = st_hash(vec2<f32>(row, seed * 7.1)) * 1.35;
            let col = floor((fp.y + stagger) / 1.35);
            let fx = fract(fp.x / 0.11);
            let fy = fract((fp.y + stagger) / 1.35);
            var plank_h = st_hash(vec2<f32>(row * 1.31 + col * 3.7, seed * 13.0));
            var grain = st_noise(vec2<f32>(fp.x * 46.0 + plank_h * 9.0, fp.y * 4.5 + plank_h * 5.0));
            let seam_x = smoothstep(0.0, 0.055, min(fx, 1.0 - fx));
            let seam_y = smoothstep(0.0, 0.012, min(fy, 1.0 - fy));
            var seam = seam_x * seam_y;
// sf:PROCEDURAL_AA_ALL+
            let fw_fp = vec2<f32>(hr_fw_lp.x, hr_fw_lp.z);
            let aa_sx = 1.0 - aa_filtered_line(fp.x / 0.11, 0.055, fw_fp.x / 0.11);
            let aa_sy = 1.0 - aa_filtered_line((fp.y + stagger) / 1.35, 0.012, fw_fp.y / 1.35);
            seam = aa_sx * aa_sy;
            let plank_keep = 1.0 - smoothstep(0.25, 0.85, fw_fp.x / 0.11);
            let grain_keep = 1.0 - smoothstep(0.008, 0.032, fw_fp.x);
            plank_h = mix(0.5, plank_h, plank_keep);
            grain = mix(0.5, grain, grain_keep);
// sf:end
            let wood = floor_rgb * (0.80 + 0.30 * plank_h) * (0.88 + 0.22 * grain);
            m.albedo = mix(floor_rgb * 0.36, wood, seam);
            m.rough = mix(0.75, 0.32 + 0.16 * grain, seam);
        }
    } else if (part_id == 1u) {
        // Smooth matte architectural plaster / painted walls (physical-meter planar coordinates,
        // low-frequency subtle tonal warmth so walls stay crisp and noise-free under night lamps).
        let is_side = abs(ng.x) > 0.5;
        let wp = vec2<f32>(select(lp.x, -lp.z, is_side), lp.y);
        let broad = st_noise(wp * 0.9 + ph * 0.5);
        let soft = st_noise(wp * 3.2 + ph * 1.1);
        var col = wall_rgb * (0.975 + 0.045 * (broad - 0.5) + 0.025 * (soft - 0.5));
        // Subtle wainscot dado paneling below chair rail (0.92 m) in parlors/cafes/bars/lobbies.
        if (lp.y < 0.90 && kind != HR_KIND_OFFICE) {
            let panel_u = fract((wp.x + 0.5) / 0.85);
            let panel_v = clamp((lp.y - 0.16) / 0.68, 0.0, 1.0);
            var in_recess = smoothstep(0.08, 0.12, panel_u) * (1.0 - smoothstep(0.88, 0.92, panel_u))
                          * smoothstep(0.08, 0.14, panel_v) * (1.0 - smoothstep(0.86, 0.92, panel_v));
// sf:PROCEDURAL_AA_ALL+
            let fw_wu = select(hr_fw_lp.x, hr_fw_lp.z, is_side) / 0.85;
            let fw_wv = max(hr_fw_lp.y / 0.68, 0.04);
            let rec_u = aa_filtered_stripe((wp.x + 0.5) / 0.85 - 0.10, 0.80, max(fw_wu, 0.04));
            let rec_v = clamp(aa_smooth_step(0.11, panel_v, fw_wv) - aa_smooth_step(0.89, panel_v, fw_wv), 0.0, 1.0);
            in_recess = rec_u * rec_v;
// sf:end
            let dado_col = mix(wall_rgb * 0.86, vec3<f32>(0.80, 0.77, 0.71), select(0.32, 0.12, kind == HR_KIND_SHOP));
            col = mix(dado_col * 0.94, dado_col * 1.03, in_recess);
            m.rough = mix(0.46, 0.54, in_recess);
        } else {
            m.rough = 0.84 + 0.04 * soft;
        }
        m.albedo = col;
    } else if (part_id == 2u) {
        // Architectural trim: baseboard, chair rail, crown molding.
        let dark_wood = (arch == 2u || arch == 3u) && seed > 0.35;
        let trim_base = select(
            mix(vec3<f32>(0.84, 0.81, 0.75), wall_rgb * 1.12, 0.22),
            floor_rgb * 0.68,
            dark_wood,
        );
        m.albedo = clamp(trim_base, vec3<f32>(0.05), vec3<f32>(0.90));
        m.rough = select(0.34, 0.40, dark_wood);
    } else if (part_id == 3u) {
        // Ceiling & architectural coffer beams.
        let cp = vec2<f32>(lp.x, -lp.z);
        var grain = st_noise(cp * 8.0 + ph);
        if (kind == HR_KIND_OFFICE) {
            let g = fract(cp / 0.60);
            var grid = smoothstep(0.0, 0.03, min(min(g.x, 1.0 - g.x), min(g.y, 1.0 - g.y)));
// sf:PROCEDURAL_AA_ALL+
            let fw_cp = vec2<f32>(hr_fw_lp.x, hr_fw_lp.z);
            grid = 1.0 - aa_filtered_grid(cp / 0.60, vec2<f32>(0.03), fw_cp / 0.60);
            grain = mix(0.5, grain, 1.0 - smoothstep(0.04, 0.18, max(fw_cp.x, fw_cp.y)));
// sf:end
            m.albedo = mix(vec3<f32>(0.58, 0.59, 0.60), vec3<f32>(0.82, 0.82, 0.80) * (0.96 + 0.06 * grain), grid);
            m.rough = mix(0.45, 0.90, grid);
        } else {
            let warm_ceil = mix(vec3<f32>(0.85, 0.83, 0.79), wall_rgb * 1.18, 0.25);
            m.albedo = clamp(warm_ceil * (0.96 + 0.06 * grain), vec3<f32>(0.15), vec3<f32>(0.90));
            m.rough = 0.86;
        }
    } else {
        // Practical ceiling luminaire diffuser disc (`part_id == 4`).
        m.albedo = vec3<f32>(0.92, 0.91, 0.88);
        m.rough = 0.20;
        m.ao = 1.0;
        m.emissive = vec3<f32>(1.0);
    }
    return m;
}

// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
// Where the eye looks into this room (`hr_look`): a point of the glass, the glass's own directions
// (along it left to right from outside, and in), that point in the space of the room's people.
struct HrSight {
    p: vec3<f32>,
    along: vec3<f32>,
    into: vec3<f32>,
    enter: vec3<f32>,
    reach: f32,      // metres from the eye to `p`
    window: f32,     // and to the window's corner
    outside: bool,   // the eye is on the street's side of it
};
var<private> hr_sight: HrSight;

// The window through which the eye sees the point `world` of this room, as the painted room behind
// the same glass has it (window_identity.wgsl). Key 0: its glass is not known.
fn hr_look(inst: HrInstance, world: vec3<f32>) -> WiWin {
    let eye = frame.cam_pos.xyz;
    let ray = world - eye;
    let first = HR_GLASS + (inst.tags.w >> 8u);
    var best = 1e9;
    var pick = first;
    var at = vec2<f32>(0.0);
    // of the room's panes, the one the ray goes through, or passes nearest
    for (var i = 0u; i < (inst.tags.w & 255u); i = i + 1u) {
        let g = hr_instances[first + i];
        let n = vec3<f32>(g.right_rh.x, 0.0, g.right_rh.y);
        let half_size = 0.5 * g.right_rh.zw;
        let ahead = dot(eye - g.origin_rw.xyz, n);
        let down = -dot(ray, n);
        var q = half_size;
        var off = 1e8;
        if (ahead > 0.02 && down > 1e-4) {
            let hit = eye + ray * (ahead / down) - g.origin_rw.xyz;
            q = vec2<f32>(dot(hit, wi_along(n)), hit.y);
            let over = max(abs(q - half_size) - half_size, vec2<f32>(0.0));
            off = dot(over, over);
        }
        if (off < best) {
            best = off;
            pick = first + i;
            at = q;
        }
    }
    if (best >= 1e9) {
        var none: WiWin;
        return none;
    }
    let g = hr_instances[pick];
    let corner = g.origin_rw.xyz;
    let n = vec3<f32>(g.right_rh.x, 0.0, g.right_rh.y);
    let t = wi_along(n);
    hr_sight.p = corner + t * at.x + vec3<f32>(0.0, at.y, 0.0);
    hr_sight.along = t;
    hr_sight.into = -n;
    hr_sight.reach = distance(eye, hr_sight.p);
    hr_sight.window = distance(eye, corner);
    hr_sight.outside = best < 1e8;
    let on = clamp(at, vec2<f32>(0.0), g.right_rh.zw);
    let pos = corner + t * on.x + vec3<f32>(0.0, on.y, 0.0);
    var front: SrFront;
    var light = vec4<f32>(0.0);
    if (HR_SHOPS && (skyu.flags.x & SKY_SHOPS) != 0u && g.tags.z == 2u) {
        if (look.rooms_env.x > 0.0) {
            light = rm_shop_light(pos, n);
            light.w = select(-1.0, 1.0, light.w > 0.5);
        }
        if (lx_shop_fronts[0].y != 0u) {
            front = sr_front(g.tags.w, pos, n);
        }
    }
    var w = wi_find(g.tags.xyz, corner, on, n, g.tags.w, g.origin_rw.w, front, light);
    w.at = w.at + (at - on);
    return w;
}
// sf:HYBRID_ROOMS&ROOM_PEOPLE+

// a point of the world in the space of the room's people
fn hr_among(world: vec3<f32>) -> vec3<f32> {
    let q = world - hr_sight.p;
    return hr_sight.enter + vec3<f32>(dot(q, hr_sight.along), q.y, dot(q, hr_sight.into));
}

// a direction of that space in the world
fn hr_turn(v: vec3<f32>) -> vec3<f32> {
    return hr_sight.along * v.x + vec3<f32>(0.0, v.y, 0.0) + hr_sight.into * v.z;
}

// (`--room-people`) Whoever stands between the eye and the point `world` of the room, or nobody
// (room_people.wgsl), in the space of the room's people: that of the window `w`, or without one
// this room's own.
fn hr_who(inst: HrInstance, w: WiWin, world: vec3<f32>) -> RpSeen {
    var nobody: RpSeen;
    let size = vec3<f32>(inst.origin_rw.w, inst.right_rh.w, inst.into_dsafe.w);
    let ray = world - frame.cam_pos.xyz;
    var r: RpRoom;
    if (w.key != 0u) {
        if (!hr_sight.outside) { return nobody; }
        r = rp_behind(w, vec3<f32>(dot(ray, hr_sight.along), ray.y, dot(ray, hr_sight.into)), hr_sight.reach);
        // the walls are this room's
        let o = inst.origin_rw.xyz - hr_sight.p;
        r.lo = r.enter + vec3<f32>(dot(o, hr_sight.along) - 0.5 * size.x, o.y, dot(o, hr_sight.into));
        // and so is the floor; the painted room's by the time that one comes in, at 44 m
        let rise = r.lo.y * (1.0 - smoothstep(30.0, 44.0, hr_sight.window));
        r.enter.y = r.enter.y - rise;
        r.lo.y = r.lo.y - rise;
        r.hi = r.lo + size;
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_HABITS+
        if (w.kind == 0u && wh_screen(w.lamp, w.lit, size).lm > 0.0) { r.lit = 1.0; }
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    } else {
        let o = inst.origin_rw.xyz - inst.right_rh.xyz * (0.5 * size.x);
        let rel = frame.cam_pos.xyz - o;
        let eye = vec3<f32>(dot(rel, inst.right_rh.xyz), rel.y, dot(rel, inst.into_dsafe.xyz));
        r.dir = vec3<f32>(dot(ray, inst.right_rh.xyz), ray.y, dot(ray, inst.into_dsafe.xyz));
        if (eye.z > -0.05 || r.dir.z < 0.01) { return nobody; }
        let k = -eye.z / r.dir.z;
        r.enter = eye + r.dir * k;
        r.reach = length(r.dir) * k;
        r.size = size;
        r.hi = size;
        r.pane = vec2<f32>(0.4, size.x - 0.4);
        r.key = bitcast<u32>(inst.furn_off_seed.w);
        r.kind = inst.tags.z;
        r.lit = hr_lamps_on(r.kind, fract(inst.furn_off_seed.w * 7.3183 + 0.137));
        r.dusk = clamp(look.rooms_env.x, 0.0, 1.0);
        hr_sight.p = frame.cam_pos.xyz + ray * k;
        hr_sight.along = inst.right_rh.xyz;
        hr_sight.into = inst.into_dsafe.xyz;
// sf:HYBRID_ROOMS&ROOM_PEOPLE&WINDOW_HABITS+
        if (r.kind == HR_KIND_RES && wh_screen(r.key, r.lit, size).lm > 0.0) { r.lit = 1.0; }
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    }
    hr_sight.enter = r.enter;
    return rp_meet(r);
}
// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+

// Whether a room's lamps are on after dark, by its own roll.
fn hr_lamps_on(kind: u32, roll: f32) -> f32 {
    var share = look.rooms_env.y;
    var least = 0.46; // (the lamp block's own floors)
    if (kind == HR_KIND_SHOP) {
        share = look.rooms_env.z;
        least = 0.72;
    } else if (kind == HR_KIND_OFFICE) {
        share = look.rooms_work.x;
        least = 0.36;
    }
// sf:HYBRID_ROOMS&WINDOW_HABITS+
    // (`--window-habits`) as many as the painted rooms light, and a twentieth of the offices all night
    least = select(0.0, 0.05, kind == HR_KIND_OFFICE);
    share = share + least;
// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
    return select(0.0, 1.0, roll < max(share, least) || kind == HR_KIND_LOBBY);
}

// sf:end
@fragment
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
fn hr_fs(hr_in: HrOut) -> @location(0) vec4<f32> {
    var in = hr_in;
// sf:!HYBRID_ROOMS|!ROOM_PEOPLE+
fn hr_fs(in: HrOut) -> @location(0) vec4<f32> {
// sf:end
    // Compute derivatives in uniform control flow before any discard or branch.
    let dp1 = dpdx(in.world);
    let dp2 = dpdy(in.world);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);
// sf:PROCEDURAL_AA_ALL+
    hr_fw_lp = max(abs(dpdx(in.local_pos)) + abs(dpdy(in.local_pos)), vec3<f32>(1e-4));
// sf:end

    let inst = hr_instances[in.inst];
    let rw = inst.origin_rw.w;
    let rh = inst.right_rh.w;
    let d_safe = inst.into_dsafe.w;
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    var is_furn = in.aux.w > 0.5;
// sf:!HYBRID_ROOMS|!ROOM_PEOPLE+
    let is_furn = in.aux.w > 0.5;
// sf:end

    // Strict safe-box clip on furniture fragments: guarantees zero furniture mesh
    // can ever clip past room walls, ceiling, floor, or exterior window glazing.
    if (is_furn) {
        if (abs(in.local_pos.x) > 0.5 * rw - 0.015
            || in.local_pos.y < -0.01
            || in.local_pos.y > rh - 0.015
            || in.local_pos.z < -d_safe + 0.015
            || in.local_pos.z > -0.02)
        {
            discard;
        }
    }

// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    var ng = normalize(in.world_n);
// sf:!HYBRID_ROOMS|!ROOM_PEOPLE+
    let ng = normalize(in.world_n);
// sf:end
    var mat: HrMat;
    if (!is_furn) {
        let part_id = u32(round(in.aux.y));
        mat = hr_shell_material(inst, in.local_pos, ng, part_id, in.aux.z);
    } else {
        let layer = i32(min(inst.tags.x, 7u));
        let alb = textureSampleGrad(hr_albedo, hr_samp, in.uv, layer, duv1, duv2).rgb;
        let nmap = textureSampleGrad(hr_normal, hr_samp, in.uv, layer, duv1, duv2).xyz * 2.0 - 1.0;
        let orm = textureSampleGrad(hr_orm, hr_samp, in.uv, layer, duv1, duv2).rgb;
        let em = textureSampleGrad(hr_emissive, hr_samp, in.uv, layer, duv1, duv2).rgb;
        let floor_contact = mix(0.68, 1.0, smoothstep(0.0, 0.24, in.local_pos.y));
        mat.albedo = alb;
        mat.rough = clamp(orm.g, 0.08, 0.96);
        mat.metal = clamp(orm.b, 0.0, 1.0);
        mat.ao = clamp(orm.r * floor_contact, 0.22, 1.0);
        mat.emissive = em;
        mat.n = hr_perturb_normal(ng, dp1, dp2, duv1, duv2, nmap);
    }

// sf:HYBRID_ROOMS&ROOM_PEOPLE|HYBRID_ROOMS&WINDOW_HABITS+
    let seen = hr_look(inst, in.world); // the window, as the painted room has it
// sf:HYBRID_ROOMS&ROOM_PEOPLE+
    let who = hr_who(inst, seen, in.world);
    let here = hr_among(in.world);
    if (who.a >= 0.5 && who.p.z < here.z) {
        // the person's surface takes this one's place, and all the room's light below with it
        in.world = hr_sight.p + hr_turn(who.p - hr_sight.enter);
        let rel = in.world - inst.origin_rw.xyz;
        in.local_pos = vec3<f32>(dot(rel, inst.right_rh.xyz), rel.y, -dot(rel, inst.into_dsafe.xyz));
        ng = normalize(hr_turn(who.n));
        is_furn = true;
        mat.albedo = who.alb;
        mat.rough = 0.85;
        mat.metal = 0.0;
        mat.ao = 1.0; // (the pictures hold their own)
        mat.emissive = vec3<f32>(0.0);
        mat.n = ng;
    } else if (in.local_pos.y < 0.03) {
        mat.ao = mat.ao * rp_floor(here.xz);
    }
// sf:end
    let n = mat.n;
    let v = normalize(frame.cam_pos.xyz - in.world);
    let nv = max(dot(n, v), 1e-4);
    let diffuse_albedo = mat.albedo * (1.0 - mat.metal);
    let f0 = mix(vec3<f32>(0.04), mat.albedo, mat.metal);

    // Room geometry & exterior window aperture framing.
    let origin = inst.origin_rw.xyz;
    let right = inst.right_rh.xyz;
    let into = inst.into_dsafe.xyz;
    let outward = -into;
    let depth_m = max(-in.local_pos.z, 0.0);
    let ap_scale = max(min(rw, rh), 1.45);
    let window_vf = 1.0 / (1.0 + (depth_m / ap_scale) * (depth_m / ap_scale) * 1.10);

    // Screen-space AO from `lk_ao` (gently blended with analytical room cavity AO so contact
    // grounding stays crisp without introducing half-res stochastic GI stipple from bright coolers).
    let ao_s = ao_fetch(in.world);
    let ao_vis = clamp(mat.ao * mix(1.0, ao_s.a, 0.48), 0.22, 1.0);
    let ao_mb = ao_multi_bounce_albedo(ao_vis, diffuse_albedo);

    // 1. Real direct sunlight + cascaded sun shadows (`lk_shadow`) streaming through
    //    the 3D window openings & mullions onto interior floors, walls & furniture.
    let sun_l = look.key_dir.xyz;
    let sun_enter = smoothstep(-0.06, 0.08, dot(sun_l, outward));
    let sun_day = smoothstep(-0.04, 0.08, look.sun.y);
    let cloud_t = sky_cloud_transmittance(in.world);
    let nl_sun = max(dot(n, sun_l), 0.0);
    var sun_vis = 0.0;
    var direct_d = vec3<f32>(0.0);
    var direct_s = vec3<f32>(0.0);
    if (nl_sun > 0.0 && sun_enter > 0.001 && sun_day > 0.001) {
        sun_vis = lk_shadow(in.world, ng) * cloud_t * sun_enter;
        if (sun_vis > 0.001) {
            let sun_e = look.key.rgb * (nl_sun * sun_vis);
            direct_d = sun_e * diffuse_albedo / LK_PI;
            direct_s = sun_e * lk_ggx(n, v, sun_l, f0, mat.rough);
        }
    }

    // 2. Real sky portal fill through the window aperture (no outdoor zenith leak
    //    onto interior ceilings; modulated by aperture view-factor and normal toward window).
    let env_i = mix(look.ambient.w * look.env_class.x, 1.0, lk_phys());
    let ext_sky = max(
        mix(look.hemi_ground.xyz, look.hemi_sky.xyz, 0.55) + look.ambient.xyz + lk_sh(outward) * env_i,
        vec3<f32>(0.0),
    ) * sun_day;
    let win_face = 0.34 + 0.66 * clamp(dot(n, outward) * 0.5 + 0.5, 0.0, 1.0);
    let sky_irr = ext_sky * (0.42 * window_vf * win_face + 0.12 * sqrt(window_vf));
    var indirect_d = sky_irr * ao_mb * diffuse_albedo / LK_PI;

    // 3. Warm sunlit floor bounce GI when direct sun enters this window.
    var bounce_d = vec3<f32>(0.0);
    if (sun_enter > 0.02 && sun_day > 0.01 && cloud_t > 0.02) {
        let win_probe = origin + vec3<f32>(0.0, min(1.15, rh * 0.45), 0.0) + outward * 0.25;
        let win_sun = lk_shadow(win_probe, outward) * cloud_t * max(dot(sun_l, outward), 0.0);
        if (win_sun > 0.01) {
            let floor_ref = clamp(inst.floor_scale.xyz, vec3<f32>(0.06), vec3<f32>(0.75));
            let up_bounce = 0.45 + 0.55 * clamp(-n.y * 0.5 + 0.5, 0.0, 1.0);
            let bounce_e = look.key.rgb * (win_sun * 0.34 * window_vf * up_bounce) * (floor_ref + vec3<f32>(0.08));
            bounce_d = bounce_d + bounce_e * ao_mb * diffuse_albedo / LK_PI;
        }
    }

    // Specular window-portal reflection (gives hardwood floors, marble, brass & tabletops crisp sheen).
    let r_dir = reflect(-v, n);
    let r_win = smoothstep(-0.25, 0.70, dot(r_dir, outward));
    let dfg = lk_dfg(nv, mat.rough);
    let spec_env = mix(ext_sky * 0.08, ext_sky * 0.42, r_win) * window_vf;
    var indirect_s = spec_env * (f0 * dfg.x + vec3<f32>(dfg.y)) * ao_vis;

    // 4. Exterior clustered local lights (`sky_local_lights_ao`: street lamps & car headlights spilling in).
    let local_ext = sky_local_lights_ao(in.world, n, v, diffuse_albedo, f0, mat.rough, ao_vis) * window_vf;

// sf:HYBRID_ROOMS&WINDOW_HABITS+
    // 5. (`--window-habits`) The room's own lamps in lux and cd/m2 (window_habits.rs `WH_LUX`): a
    //    home's one opal fitting under its ceiling, the rows of them over a shop, an office or a lobby.
    let seed = inst.furn_off_seed.w;
    var kind = inst.tags.z;
    var wh_id = bitcast<u32>(seed);
    var wh_dark = hr_lamps_on(kind, fract(seed * 7.3183 + 0.137));
    if (seen.key != 0u) {
        kind = seen.kind;
        wh_id = seen.lamp;
        wh_dark = seen.lit;
    }
    let home = kind == HR_KIND_RES;
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0);
    // by day a home's are off and the others' go by the hour; after dark, the rooms' own share
    let lamp_on = mix(select(0.0, 1.0, wh_by_day(kind, wh_id) && !seen.empty), wh_dark, dusk);
    // (as rooms.wgsl `wg_ev`: a home from one dim lamp to every light on, the others closer)
    let wh_ev = select(mix(-0.7, 0.6, bh_r(wh_id, 121u)), mix(-1.6, 0.9, bh_r(wh_id, 121u)), home);
    let lux = lamp_on * WH_LUX[kind] * exp2(wh_ev);
    let nit = wh_units();
    // (rooms.wgsl `rm_atlas_lamp_tint`; a shop's is its own light's)
    var lamp_col = mix(vec3<f32>(1.0), hr_lamp_color(wh_kelvin(kind, wh_id)), 0.88);
    let glow = max(seen.glow.x, max(seen.glow.y, seen.glow.z));
    if (glow > 0.0) { lamp_col = seen.glow / glow; }
    let ld = origin + vec3<f32>(0.0, rh - 0.18, 0.0) + into * min(d_safe * 0.46, 1.45) - in.world;
    let d2 = max(dot(ld, ld), 0.06);
    let l_dir = ld * inverseSqrt(d2);
    // a room's surfaces, half of whose light goes on (rooms.rs `RW_ROOM_R`): `lux` over all of them
    // takes this many lumens
    let wh_area = 2.0 * (rw * rh + rh * d_safe + d_safe * rw);
    let wh_lm = lux * wh_area * 0.5;
    // the fitting: Lambert, downward; the rows: full on what faces up, a fifth on the ceiling. estimate
    let spot = wh_lm * max(l_dir.y, 0.0) * max(dot(n, l_dir), 0.0) / (LK_PI * d2);
    let e_direct = select(0.0, spot, home);
    let e_spread = lux * select(mix(0.2, 1.0, 0.5 + 0.5 * n.y), 0.5, home);
    let per_lux = lamp_col * (nit / LK_PI);
    let lamp_direct = per_lux * e_direct * (diffuse_albedo + LK_PI * lk_ggx(n, v, l_dir, f0, mat.rough));
    var lamp_fill = per_lux * e_spread * ao_mb * diffuse_albedo;
    let lamp_spec_fill = per_lux * e_spread * (f0 * dfg.x + vec3<f32>(dfg.y)) * ao_vis;
    if (home && dusk > 0.0) {
        // (where the painted room has it, short of the back wall; that one counts x the other way)
        let size = vec3<f32>(rw, rh, min(1.4 * d_safe, WI_DEPTH[0]));
        let tv = wh_screen(wh_id, wh_dark, size);
        if (tv.lm > 0.0) {
            let e_tv = wh_screen_e(tv, size, vec3<f32>(0.5 * rw - in.local_pos.x, in.local_pos.y, -in.local_pos.z), vec3<f32>(-dot(n, right), n.y, dot(n, into)));
            lamp_fill = lamp_fill + hr_lamp_color(tv.kelvin) * (e_tv * dusk * nit / LK_PI) * ao_mb * diffuse_albedo;
        }
    }
    var self_emit = vec3<f32>(0.0);
    if (!is_furn) {
        if (u32(round(in.aux.y)) == 4u) {
            // the ceiling disc: a home's gives off the whole of its light (0.42 m square), a row's is its lens
            self_emit = lamp_col * (nit * select(WH_LENS_CD * lamp_on, wh_lm / (LK_PI * 0.1764), home));
        }
    } else if (dot(mat.emissive, vec3<f32>(1.0)) > 1e-4) {
        // screens, small shades and lit cases. estimate: 150 cd/m2, a tenth of them on in a dark room
        self_emit = mat.emissive * mix(vec3<f32>(1.0), lamp_col, 0.35) * (150.0 * nit * max(lamp_on, 0.1));
    }
// sf:!HYBRID_ROOMS|!WINDOW_HABITS+
    // 5. Practical per-room interior ceiling lamp (matched to `look.rooms_env`, `look.rooms_work`,
    //    `kelvin`, and `lk_practical_gain()` so day, dusk, and night read cohesively with Tier B).
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0);
    let res_occ = clamp(look.rooms_env.y, 0.0, 1.0);
    let shop_occ = clamp(look.rooms_env.z, 0.0, 1.0);
    let off_occ = clamp(look.rooms_work.x, 0.0, 1.0);
    let seed = inst.furn_off_seed.w;
    let occ_roll = fract(seed * 7.3183 + 0.137);
    let kind = inst.tags.z;

    var day_lamp = 0.06;
    var night_lamp = 0.0;
    var base_power = 2.8;
    if (kind == HR_KIND_LOBBY) {
        day_lamp = 0.55;
        night_lamp = 1.0;
        base_power = 4.2;
    } else if (kind == HR_KIND_SHOP) {
        day_lamp = 0.44;
        night_lamp = select(0.22, 1.0, occ_roll < max(shop_occ, 0.72));
        base_power = 3.8;
    } else if (kind == HR_KIND_OFFICE) {
        day_lamp = select(0.12, 0.34, occ_roll < 0.80);
        night_lamp = select(0.06, 0.92, occ_roll < max(off_occ, 0.36));
        base_power = 3.4;
    } else {
        day_lamp = 0.05;
        night_lamp = select(0.04, 0.95, occ_roll < max(res_occ, 0.46));
        base_power = 2.6;
    }
// sf:HYBRID_ROOMS&ROOM_PEOPLE&!WINDOW_HABITS+
    if (seen.key != 0u) { night_lamp = max(0.95 * seen.lit, 0.04); } // (on or off as the painted room)
// sf:!HYBRID_ROOMS|!WINDOW_HABITS+
    let lamp_on = mix(day_lamp, night_lamp, dusk);
    let lamp_col = hr_lamp_color(inst.wall_kelvin.w);
    let p_gain = lk_practical_gain();
    // Scale lamp radiance gently between daytime exposure (when sun dominates) and night photometry.
    let lamp_scale = mix(0.75, 0.62 * p_gain, dusk) * base_power * lamp_on;

    let lamp_local = vec3<f32>(0.0, rh - 0.18, -min(d_safe * 0.46, 1.45));
    let lamp_world = origin
        + right * lamp_local.x
        + vec3<f32>(0.0, lamp_local.y, 0.0)
        + into * (-lamp_local.z);
    let ld = lamp_world - in.world;
    let d2 = dot(ld, ld);
    let dist_l = sqrt(max(d2, 1e-4));
    let l_dir = ld / dist_l;
    let atten = 1.0 / (d2 + 0.65);
    // Soft luminaire vertical distribution: strong downward cone onto furniture & floor,
    // warm soft uplight onto ceiling & upper plaster walls so coffers read warmly at night.
    let down_cos = clamp(-l_dir.y, -1.0, 1.0);
    let ies = mix(0.42, 1.0, smoothstep(-0.35, 0.25, down_cos));
    let nl_l = max(dot(n, l_dir), 0.0);
    let lamp_e = lamp_col * (lamp_scale * atten * ies);
    let lamp_direct = lamp_e * (nl_l * diffuse_albedo / LK_PI + nl_l * lk_ggx(n, v, l_dir, f0, mat.rough));
    // Soft interior inter-reflection fill from the practical lamp (keeps walls & corners warm).
    let lamp_fill = lamp_col * (lamp_scale * 0.16) * ao_mb * diffuse_albedo / LK_PI;
    let lamp_spec_fill = lamp_col * (lamp_scale * 0.05) * (f0 * dfg.x + vec3<f32>(dfg.y)) * ao_vis;

    // Self-emissive surfaces: ceiling luminaire disc + Blender furniture emissives (lamps, monitors, display cases).
    var self_emit = vec3<f32>(0.0);
    if (!is_furn) {
        let part_id = u32(round(in.aux.y));
        if (part_id == 4u) {
            self_emit = lamp_col * (lamp_on * mix(0.45, 1.45 * p_gain, dusk));
        }
    } else if (dot(mat.emissive, vec3<f32>(1.0)) > 1e-4) {
        let furn_emit_scale = mix(0.55, 1.35 * p_gain, dusk) * max(lamp_on, 0.20);
        self_emit = mat.emissive * mix(vec3<f32>(1.0), lamp_col, 0.35) * furn_emit_scale;
    }
// sf:end

    var lit = direct_d + direct_s + indirect_d + indirect_s + bounce_d + local_ext
            + lamp_direct + lamp_fill + lamp_spec_fill + self_emit;

    // Range fog matching `look_light.wgsl` (respecting physical volume aerial perspective).
    var vd = dot(in.world - look.cam_pos.xyz, look.cam_fwd.xyz);
    if (frame.copy_step.z > 0.5) {
        vd = distance(in.world, frame.cam_pos.xyz);
    }
    if (frame.copy_step.z < 0.5 && skyu.flags.x != 0u) {
        let u = max(abs(in.world.y - look.cam_pos.y) - 20.0, 0.0) / 400.0;
        if (u > 1e-2) {
            vd = vd * (1.0 - exp(-u)) / u;
        }
    }
    var fog = lk_smooth(look.fog.x, look.fog.y, vd);
    if (frame.copy_step.z < 0.5 && skyu.atmo2.x > 0.5 && skyu.flags.w == 1u) {
        fog = 0.0;
    }
    lit = mix(lit, look.fog_color.xyz, fog);

    // Radiance probe debug hook (`EO_LOOK_DEBUG=10..18`).
    if (look.ao_params.z > 9.5) {
        lit = lk_probe(
            i32(round(look.ao_params.z)),
            lit,
            direct_d,
            direct_s,
            indirect_d,
            indirect_s,
            bounce_d + lamp_direct + lamp_fill + self_emit,
            mat.albedo,
        );
    }

    return vec4<f32>(lit, 1.0);
}
