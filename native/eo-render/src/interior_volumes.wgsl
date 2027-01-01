// Multi-volume data-driven interior lighting & optics (`interior_volumes.rs`,
// `--interior-volumes` / `--no-interior-volumes`, gated by `SF_INTERIOR_VOLUMES`).
//
// Each `InteriorVolume` is 128 bytes (8 x vec4<f32>), up to 32 active volumes in
// `@group(1) @binding(25) var<storage, read> lx_interiors: array<InteriorVolume>;`
// (bound in `look_ext.wgsl` / `look.rs`). Count & runtime enable live in unused
// `look.lx[20].w` (count, 0..32 when active) and `look.lx[21].w` (1.0 when enabled).
//
// Apple AGX safety: every storage-buffer read is indexed with `iv_nu(world.y)`
// (`probe_grid.wgsl::pg_nu` pattern) so Metal never hoists device-buffer loads
// into the fragment uniform preamble alongside `discard`.

// `struct InteriorVolume` (128 B = 8 x vec4<f32>) is declared in `look_common.wgsl`
// so `look_ext.wgsl` (`@group(1) @binding(25)`), `surfaces_ao.wgsl`, `rt_scene.wgsl`,
// and `rt_composite.wgsl` share one canonical definition.

const IV_MAX_VOLUMES: u32 = 32u;
const IV_DEPTH_HAZE: u32 = 4u;
const IV_MICRO_AO: u32 = 8u;
const IV_PARALLAX_PROBE: u32 = 16u;
const IV_TUBE_SPEC: u32 = 32u;

struct IvEval {
    // Overall interior enclosure weight [0..1] (0 outside all volumes).
    weight: f32,
    // Effective direct-sun & rim seal [0..1].
    seal_sun: f32,
    // Effective outdoor sky-IBL & marine-fog seal [0..1].
    seal_sky: f32,
    controls_sky: bool,
    // Winning volume index (valid only when weight > 0.0).
    index: u32,
    // Winning volume flags bitmask.
    flags: u32,
    // Volume indirect bounce tint & base irradiance (w <= 0: auto).
    ambient_floor: vec4<f32>,
    // Exponential depth haze rgb & density_per_m.
    haze_params: vec4<f32>,
    // Parallax reflection box min (w = probe_slot_f32).
    probe_box_min: vec4<f32>,
    // Parallax reflection box max (w = exposure_target).
    probe_box_max: vec4<f32>,
    // Winning volume inverse XZ basis (for tube specular orientation).
    inv_basis: vec4<f32>,
};

// Keeps storage-buffer reads out of Apple AGX's uniform preamble (`probe_grid.wgsl::pg_nu`).
fn iv_nu(x: f32) -> u32 {
    return u32(abs(x) > 1e30);
}

// Whether `--interior-volumes` is enabled at runtime (`--no-interior-volumes` sets 0.0).
fn iv_enabled() -> bool {
    return look.lx[21].w > 0.5;
}

// Active interior volume count (0 when disabled or empty).
fn iv_count() -> u32 {
    if (look.lx[20].w < 0.5) {
        return 0u;
    }
    return min(u32(look.lx[20].w + 0.5), IV_MAX_VOLUMES);
}

fn iv_empty() -> IvEval {
    return IvEval(
        0.0,
        0.0,
        0.0,
        false,
        0u,
        0u,
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0, 0.0, 0.0, -1.0),
        vec4<f32>(0.0),
        vec4<f32>(1.0, 0.0, 0.0, 1.0),
    );
}

// (`--true-sources`) Which space a lamp and a surface are in: the sky-sealed volumes' own
// boxes, no fades (interior_volumes.rs `lamp_shares_space`, its mirror).
fn iv_sealed_holds(i: u32, p: vec3<f32>, m: f32) -> bool {
    let idx = i + iv_nu(p.y);
    let yb = lx_interiors[idx].y_bounds_flags;
    if (p.y < yb.x - max(m, 0.05) || p.y > yb.y + m + 0.1 || (u32(max(yb.z, 0.0) + 0.5) & IV_SEAL_SKY) == 0u) {
        return false;
    }
    let oe = lx_interiors[idx].origin_extent;
    let ib = lx_interiors[idx].inv_basis;
    let dp = p.xz - oe.xy;
    let q = vec2<f32>(dot(dp, ib.xy), dot(dp, ib.zw));
    return oe.z > 0.0 && oe.w > 0.0 && all(q >= vec2<f32>(-m)) && all(q <= oe.zw + vec2<f32>(m));
}

// Where a surface is: the air before it. A point of a wall stands on the edge of the rooms' boxes,
// so rounding can put its pixels now in the room, now in the next one or outside, each with that
// space's lamps.
const IV_AIR_M: f32 = 0.1;
fn iv_air(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return p + n * IV_AIR_M;
}

// the first sealed volume holding `p`, or -1
fn iv_room_at(p: vec3<f32>) -> i32 {
    let n = iv_count();
    if (n == 0u || !iv_possible(p, look.lx[53], look.lx[54], look.lx[55], look.lx[56], look.lx[57], look.lx[58])) {
        return -1;
    }
    for (var i = 0u; i < n; i = i + 1u) {
        if (iv_sealed_holds(i, p, 0.05)) {
            return i32(i);
        }
    }
    return -1;
}

// Parts of one room mirror one reflection box (room_base.rs `rooms_of`).
fn iv_same_room(i: u32, j: u32, y: f32) -> bool {
    let a = i + iv_nu(y);
    let b = j + iv_nu(y);
    return all(lx_interiors[a].probe_box_min.xyz == lx_interiors[b].probe_box_min.xyz)
        && all(lx_interiors[a].probe_box_max.xyz == lx_interiors[b].probe_box_max.xyz);
}

const IV_OPENINGS_BIT: u32 = 64u; // room_base.rs `IV_ROOM_BASE`: the spans are packed

// Does the way from `a`, in volume `i`, to `b`, outside it, leave through a declared opening?
// The side's span along it and the openings' heights, as room_base.rs packs them.
fn iv_through_opening(i: u32, a: vec3<f32>, b: vec3<f32>) -> bool {
    let idx = i + iv_nu(a.y);
    let yb = lx_interiors[idx].y_bounds_flags;
    if ((u32(max(yb.z, 0.0) + 0.5) & IV_OPENINGS_BIT) == 0u) {
        return false;
    }
    let oe = lx_interiors[idx].origin_extent;
    let ib = lx_interiors[idx].inv_basis;
    let da = a.xz - oe.xy;
    let db = b.xz - oe.xy;
    let p = vec3<f32>(dot(da, ib.xy), a.y, dot(da, ib.zw));
    let d = vec3<f32>(dot(db, ib.xy), b.y, dot(db, ib.zw)) - p;
    let lo = vec3<f32>(0.0, yb.x, 0.0);
    let hi = vec3<f32>(oe.z, yb.y, oe.w);
    var t = vec3<f32>(2.0);
    for (var k = 0; k < 3; k++) {
        if (abs(d[k]) > 1e-6) { t[k] = (select(lo[k], hi[k], d[k] > 0.0) - p[k]) / d[k]; }
    }
    let out = min(t.x, min(t.y, t.z));
    if (out > 1.0 || t.y <= min(t.x, t.z)) {
        return false; // never leaves, or by the floor or the ceiling
    }
    // 0 front (z 0), 1 back, 2 left (x 0), 3 right
    var side = select(2u, 3u, d.x > 0.0);
    if (t.z < t.x) { side = select(0u, 1u, d.z > 0.0); }
    let pr = lx_interiors[idx].portal_rect;
    if ((u32(max(pr.z, 0.0) + 0.5) & (1u << side)) == 0u) {
        return false;
    }
    let hit = p + d * max(out, 0.0);
    let span = u32(lx_interiors[idx].haze_params[side]);
    let tall = u32(lx_interiors[idx].probe_box_max.w);
    var along = hit.x / oe.z;
    if (side >= 2u) { along = hit.z / oe.w; }
    let up = (hit.y - yb.x) / max(yb.y - yb.x, 0.01);
    return along >= f32(span >> 12u) / 4095.0 && along <= f32(span & 4095u) / 4095.0
        && up >= f32(tall >> 12u) / 4095.0 && up <= f32(tall & 4095u) / 4095.0;
}

// The volumes whose lamps light a surface at `p` in `room` with no opening between, a bit each
// (at most 32, interior_volumes.rs `MAX_INTERIOR_VOLUMES`): the room, its other parts, what else holds `p`.
fn iv_room_parts(room: i32, p: vec3<f32>) -> u32 {
    if (room < 0) {
        return 0u;
    }
    let r = u32(room);
    var parts = 1u << r;
    for (var i = 0u; i < iv_count(); i = i + 1u) {
        if (i != r && (iv_same_room(r, i, p.y) || iv_sealed_holds(i, p, 0.05))) {
            parts = parts | (1u << i);
        }
    }
    return parts;
}

// A surface in a sealed room takes its room's lamps, and another's only through the openings.
// Outside every room, a room's own fitting (`practical`) comes out through the openings only;
// other lamps pass.
// `parts` is `iv_room_parts(room, p)`, asked once a surface: a station hall of 30 boxes under 64
// lamps read every box for every lamp of every pixel.
fn iv_lamp_shares(room: i32, parts: u32, p: vec3<f32>, lamp: vec3<f32>, practical: bool) -> bool {
    if (room < 0) {
        if (!practical) { return true; }
        let home = iv_room_at(lamp);
        return home < 0 || iv_through_opening(u32(home), lamp, p);
    }
    var left = parts;
    while (left != 0u) {
        if (iv_sealed_holds(firstTrailingBit(left), lamp, 0.1)) {
            return true;
        }
        left = left & (left - 1u);
    }
    if (!iv_through_opening(u32(room), p, lamp)) {
        return false;
    }
    let home = iv_room_at(lamp);
    return home < 0 || iv_through_opening(u32(home), lamp, p);
}

// A fog or character sample already lies in air. Offsetting it along a strand's
// shading normal could put it on the other side of a nearby wall. Resolve
// the sealed boxes once per cluster lookup and use the surface lamp rule.
struct IvLightReceiver {
    world: vec3f,
    room: i32,
    parts: u32,
    enabled: bool,
}

fn iv_light_receiver(world: vec3f, enabled: bool) -> IvLightReceiver {
    if (!enabled || !iv_enabled() || iv_count() == 0u) {
        return IvLightReceiver();
    }
    let room = iv_room_at(world);
    return IvLightReceiver(world, room, iv_room_parts(room, world), true);
}

fn iv_receives_lamp(receiver: IvLightReceiver, lamp: vec3f, practical: bool) -> bool {
    return !receiver.enabled || iv_lamp_shares(receiver.room, receiver.parts, receiver.world, lamp, practical);
}

// Evaluate all active `lx_interiors` at `world` with lazy SSBO field loads (1 vec4 Y-cull
// before XZ/payload reads) and early exit once a volume reaches full containment (`w >= 0.999`).
// Zero storage reads when `iv_count() == 0u` (bit-identical outdoor `medium`).
fn iv_eval(world: vec3<f32>) -> IvEval {
    let n = iv_count();
    if (n == 0u || !iv_possible(world, look.lx[53], look.lx[54], look.lx[55], look.lx[56], look.lx[57], look.lx[58])) {
        return iv_empty();
    }
    let nu = iv_nu(world.y);
    var best = iv_empty();
    for (var i = 0u; i < n; i = i + 1u) {
        let idx = i + nu;
        let yb = lx_interiors[idx].y_bounds_flags;
        let fade = max(yb.w, 0.05);
        if (world.y < yb.x - fade || world.y > yb.y + 0.10) {
            continue;
        }
        let oe = lx_interiors[idx].origin_extent;
        let w_ext = oe.z;
        let d_ext = oe.w;
        if (w_ext <= 0.0 || d_ext <= 0.0) {
            continue;
        }
        let ib = lx_interiors[idx].inv_basis;
        let dp = world.xz - oe.xy;
        let lx = dot(dp, ib.xy);
        let lz = dot(dp, ib.zw);
        let pr = lx_interiors[idx].portal_rect;
        let side_mask = u32(max(pr.z, 0.0) + 0.5);
        let flags = u32(max(yb.z, 0.0) + 0.5);
        let closed_box = side_mask == 0u && (flags & (IV_SEAL_SUN | IV_SEAL_SKY)) == (IV_SEAL_SUN | IV_SEAL_SKY);
        let wall_pad = select(select(0.0, 0.05, iv_portal_box(flags, side_mask)), 0.35, closed_box);
        if (lx < -wall_pad || lx > w_ext + wall_pad || lz < -wall_pad || lz > d_ext + wall_pad) {
            continue;
        }
        let w = iv_box_weight(yb, oe, pr, lx, lz, world.y, closed_box);
        if (w > best.weight) {
            var sun_k = select(0.0, 1.0, (flags & IV_SEAL_SUN) != 0u);
            var sky_k = select(0.0, 1.0, (flags & IV_SEAL_SKY) != 0u);
            if ((side_mask & IV_PORTAL_TRANSLUCENT_ROOF) != 0u) {
                sky_k = clamp(pr.x, 0.0, 1.0);
                sun_k = clamp(pr.y, 0.0, 1.0);
            }
            best.weight = w;
            best.seal_sun = w * sun_k;
            best.seal_sky = w * sky_k;
            best.controls_sky = iv_controls_sky(flags, side_mask);
            best.index = i;
            best.flags = flags;
            best.ambient_floor = lx_interiors[idx].ambient_floor;
            best.haze_params = lx_interiors[idx].haze_params;
            best.probe_box_min = lx_interiors[idx].probe_box_min;
            best.probe_box_max = lx_interiors[idx].probe_box_max;
            best.inv_basis = ib;
            if (w >= 0.999) {
                break;
            }
        }
    }
    return best;
}

// The winning volume's own fields, read again from the storage words `iv_eval` read them from,
// where a long body (`look_light`) uses them: only the weights and the index stay live through
// it (fewer registers held on Apple's GPU, so more fragments in flight). Outside every volume
// (`weight` 0) they are `iv_empty()`'s, so the light is the same to the bit.
fn iv_slot(e: IvEval, world_y: f32) -> u32 {
    return e.index + iv_nu(world_y);
}

fn iv_flags_of(e: IvEval, world_y: f32) -> u32 {
    if (e.weight <= 0.0) {
        return 0u;
    }
    return u32(max(lx_interiors[iv_slot(e, world_y)].y_bounds_flags.z, 0.0) + 0.5);
}

fn iv_ambient_floor_of(e: IvEval, world_y: f32) -> vec4<f32> {
    if (e.weight <= 0.0) {
        return vec4<f32>(0.0);
    }
    return lx_interiors[iv_slot(e, world_y)].ambient_floor;
}

fn iv_haze_of(e: IvEval, world_y: f32) -> vec4<f32> {
    if (e.weight <= 0.0) {
        return vec4<f32>(0.0);
    }
    return lx_interiors[iv_slot(e, world_y)].haze_params;
}

fn iv_probe_min_of(e: IvEval, world_y: f32) -> vec4<f32> {
    if (e.weight <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    return lx_interiors[iv_slot(e, world_y)].probe_box_min;
}

fn iv_probe_max_of(e: IvEval, world_y: f32) -> vec4<f32> {
    if (e.weight <= 0.0) {
        return vec4<f32>(0.0);
    }
    return lx_interiors[iv_slot(e, world_y)].probe_box_max;
}

fn iv_inv_basis_of(e: IvEval, world_y: f32) -> vec4<f32> {
    if (e.weight <= 0.0) {
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
    return lx_interiors[iv_slot(e, world_y)].inv_basis;
}

// Oriented tube axis from an `InteriorVolume`'s inverse XZ basis (matches `sky_sm_tube_axis`).
fn iv_tube_axis(inv_basis: vec4<f32>, cos_outer: f32) -> vec3<f32> {
    if (cos_outer < -0.8) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    if (cos_outer < -0.315) {
        let ib = inv_basis.zw;
        let ax = normalize(vec2<f32>(ib.y, -ib.x) + vec2<f32>(1e-6, 0.0));
        return vec3<f32>(ax.x, 0.0, ax.y);
    }
    let ia = inv_basis.xy;
    let bk = normalize(vec2<f32>(-ia.y, ia.x) + vec2<f32>(1e-6, 0.0));
    return vec3<f32>(bk.x, 0.0, bk.y);
}

// Analytical interior room-environment fallback when no local cubemap probe covers the volume.
fn iv_env_fallback(r: vec3<f32>, tint: vec3<f32>, base_irrad: f32) -> vec3<f32> {
    let up = smoothstep(-0.15, 0.45, r.y);
    let ceil_hi = smoothstep(0.25, 0.85, r.y);
    let floor_col = vec3<f32>(0.65, 0.63, 0.60) * 0.34;
    let wall_col = vec3<f32>(0.53, 0.52, 0.50) * 0.44;
    let ceil_col = vec3<f32>(0.96, 0.94, 0.90) * 0.70;
    // (`--true-sources`) no tint is no light: these colours are a painted room, and a volume
    // without its floor of light reflects only what its probes and rays find
    let t = select(select(vec3<f32>(1.0), tint, any(tint > vec3<f32>(1e-4))), tint, TRUE_SOURCES);
    return mix(mix(floor_col, wall_col, up), ceil_col, ceil_hi) * t * base_irrad;
}

// Higher-contrast architectural interior fallback used under `--unified-gi` / `--hybrid-reflect`
// so floors without a local parallax probe still reflect distinct overhead ceiling luminance over
// darker lower walls instead of a uniform grey wash.
fn iv_env_fallback_crisp(r: vec3<f32>, tint: vec3<f32>, base_irrad: f32) -> vec3<f32> {
    let up = smoothstep(-0.12, 0.36, r.y);
    let ceil_hi = smoothstep(0.30, 0.82, r.y);
    let overhead_band = smoothstep(0.48, 0.92, r.y);
    let floor_col = vec3<f32>(0.56, 0.55, 0.53) * 0.24;
    let wall_col = vec3<f32>(0.46, 0.45, 0.44) * 0.36;
    let ceil_col = vec3<f32>(0.98, 0.96, 0.92) * (0.78 + 0.42 * overhead_band);
    // (`--true-sources`) no tint is no light: these colours are a painted room, and a volume
    // without its floor of light reflects only what its probes and rays find
    let t = select(select(vec3<f32>(1.0), tint, any(tint > vec3<f32>(1e-4))), tint, TRUE_SOURCES);
    return mix(mix(floor_col, wall_col, up), ceil_col, ceil_hi) * t * base_irrad;
}
