// `--lamp-pick-fresh`, `--lamp-shadow-history`, `--lamp-tube-shadows` (restir_di/penumbra.rs):
// appended to the split specialization of restir_di.wgsl in a module of its own, so that the
// pass without them is the text it was.
//
// The split draw takes the other lamp's pick exactly in proportion to each lamp's unshadowed
// light, so reusing picks over frames and neighbours adds nothing: the pick here is one blue
// noise number a pixel, stepped by the golden ratio each frame. The history keeps the share
// shadowed / unshadowed, not colour, so a surface or a turning light never lags.

// how many frames the history counts at most, where nothing that moves shadows the pixel
const RDI_HISTORY_FRAMES: f32 = 16.0;
// ... and where a ray stopped at a moving instance within RDI_MOVER_REACH pixels, held this long
const RDI_MOVER_FRAMES: f32 = 1.0;
const RDI_MOVER_REACH: i32 = 2;
const RDI_MOVER_HOLD: f32 = 8.0;

@group(2) @binding(8) var rdi_history_in: texture_2d<f32>;
@group(2) @binding(9) var rdi_history_out: texture_storage_2d<rgba16float, write>;
@group(2) @binding(11) var rdi_support: texture_2d<f32>;

// (`--lamp-top-shadows`, bit 16 of params.y) the three strongest lamps of a pixel are each traced
// every frame and only the weaker rest is picked among, so the share's noise is the rest's alone;
// a still pixel's history counts four times the frames. The two further ranks ride in `m`.
const RDI_TOP_FRAMES: f32 = 64.0;
const RDI_NO_RANK: u32 = 0x7ffu;
const RDI_TOP_MARK: u32 = 0x400000u;

fn rdi_top() -> bool { return (rdi.params.y >> 16u) != 0u; }

var<private> rdi_pick_u: f32;
var<private> rdi_tube_t: f32;
var<private> rdi_hit_mover: bool;
// rdi:support var<private> rdi_frame_support: vec4f;

fn rdi_noise(px: vec2<u32>, step: f32) -> f32 {
    let i = (px.y % 32u) * 32u + (px.x % 32u);
    let v = (RDI_BLUE_NOISE[i / 4u] >> (8u * (i % 4u))) & 255u;
    return fract((f32(v) + 0.5) / 256.0 + f32(rdi.params.x % 1024u) * step);
}

fn rdi_begin_pixel(px: vec2<u32>) {
    rdi_hit_mover = false;
    rdi_pick_u = min(rdi_noise(px, 0.6180339887), 0.999999);
    rdi_tube_t = 2.0 * rdi_noise(px + vec2<u32>(17u, 11u), 0.7548776662) - 1.0;
}

// The split draw with the pick at a given place of the running sum: rdi_split_draw's lamps, the
// strongest apart, and of the rest the one whose stretch of the sum holds `rdi_pick_u`. Each
// lamp has one stretch, so a stepped number gives every lamp its share of the frames. The
// unshadowed light of all goes into the reservoir's position words.
var<private> rdi_each: array<f32, 64>;

fn rdi_rank(k: u32, overflow: bool) -> u32 {
    if (overflow) { return k; }
    return rdi_tile_at(k);
}

fn rdi_fresh_draw(s: RdiSurface, count: u32) -> DiReservoir {
    let overflow = count > RDI_TILE_MAX_LIGHTS;
    let n = select(count, rdi_light_count(), overflow);
    var free = vec3<f32>(0.0);
    // rdi:support var changed = false;
    // rdi:support var contributors = 0u;
    var lead = 0u;
    var peak = 0.0;
    var second = RDI_NO_RANK;
    var second_y = 0.0;
    var third = RDI_NO_RANK;
    var third_y = 0.0;
    var sum = 0.0;
    for (var k = 0u; k < n; k++) {
        let rank = rdi_rank(k, overflow);
        let e = rdi_eval_irradiance(s.world, s.n, rdi_light_at(rank));
        let y = lk_luma(e);
        // The visibility fraction includes every emitter in free, even
        // when this frame's residual ray happens to pick a different lamp.
        // rdi:support contributors += u32(y > 0.);
        // rdi:support if (y > 0. && !rdi_rank_history_matches(rank)) { changed = true; }
        free += e;
        sum += y;
        // the place this lamp takes among the strongest; the one it displaces moves down
        var at_k = k;
        var at_y = y;
        if (at_y > peak) {
            let l = lead; let ly = peak;
            lead = at_k; peak = at_y; at_k = l; at_y = ly;
        }
        if (rdi_top() && at_y > second_y) {
            let l = second; let ly = second_y;
            second = at_k; second_y = at_y; at_k = l; at_y = ly;
        }
        if (rdi_top() && at_y > third_y) { third = at_k; third_y = at_y; }
        if (!overflow) { rdi_each[k] = y; }
    }
    if (peak <= 0.0) { return rdi_empty_reservoir(); }
    // The leading rays and one residual cover two lamps, or four in top mode.
    // A weighted pick beyond that limit represents several colours.
    // rdi:support let sampled = contributors > select(2u, 4u, rdi_top());
    // rdi:support rdi_frame_support = vec4f(rdi_stored_free(free), f32(u32(changed) | (u32(sampled) << 1u)));
    let rest = max(sum - peak - second_y - third_y, 0.0);
    let at = rdi_pick_u * rest;
    var pick = RDI_INVALID_LIGHT;
    var target_y = 0.0;
    var run = 0.0;
    for (var k = 0u; k < n; k++) {
        if (k == lead || k == second || k == third) { continue; }
        var y = 0.0;
        if (overflow) {
            y = lk_luma(rdi_eval_irradiance(s.world, s.n, rdi_light_at(k)));
        } else {
            y = rdi_each[k];
        }
        if (y <= 0.0) { continue; }
        run += y;
        pick = rdi_rank(k, overflow);
        target_y = y;
        if (run > at) { break; }
    }
    var m = max(1u, rdi.params.y & 0xffffu);
    if (rdi_top()) {
        var b = RDI_NO_RANK;
        var c = RDI_NO_RANK;
        if (second_y > 0.0) { b = rdi_rank(second, overflow); }
        if (third_y > 0.0) { c = rdi_rank(third, overflow); }
        m = RDI_TOP_MARK | b | (c << 11u);
    }
    return DiReservoir(pick, rest, m, f32(rdi_rank(lead, overflow)), target_y, free.x, free.y, free.z);
}

// A person, a vehicle or a posed figure: an instance of the dynamic pool that moves.
fn rdi_note_mover(custom: u32) {
    if ((custom & (RT_DYN_BIT | RT_LEAF_BIT)) != RT_DYN_BIT) { return; }
    let kind = rt_dyn[(custom & 0x7fffffu) * RT_DYN_INST_WORDS + 5u];
    if (kind == RT_DYN_KIND_VEHICLE || kind == RT_DYN_KIND_PERSON || kind == RT_DYN_KIND_FIG) { rdi_hit_mover = true; }
}

// (`--lamp-tube-shadows`) the ray's end steps along a tube. Its half length is the record's size,
// its axis by its lobe (sky_lights.wgsl `lt_interior_shop`), on the axes of the volume it hangs in.
fn rdi_tube_axis(li: RtLocalLight) -> vec3<f32> {
    if (li.cos_outer < -0.8) { return vec3<f32>(0.0, 1.0, 0.0); }
    let along_x = li.cos_outer < -0.315;
    var axis = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), along_x);
// sf:INTERIOR_VOLUMES_ALL+
    for (var i = 0u; i < arrayLength(&rt_interiors); i = i + 1u) {
        let v = rt_interiors[i];
        let rel = li.pos.xz - v.origin_extent.xy;
        let l = vec2<f32>(dot(rel, v.inv_basis.xy), dot(rel, v.inv_basis.zw));
        if (all(l >= vec2<f32>(0.0)) && all(l <= v.origin_extent.zw)
            && li.pos.y >= v.y_bounds_flags.x - 0.1 && li.pos.y <= v.y_bounds_flags.y + 0.1) {
            let ib = select(v.inv_basis.xy, v.inv_basis.zw, along_x);
            let flat = select(vec2<f32>(-ib.y, ib.x), vec2<f32>(ib.y, -ib.x), along_x);
            let d = normalize(flat + vec2<f32>(1e-6, 0.0));
            axis = vec3<f32>(d.x, 0.0, d.y);
            break;
        }
    }
// sf:end
    return axis;
}

fn rdi_tube_head(li: RtLocalLight) -> vec3<f32> {
    let tube = (li.kind == 4u || li.kind == 11u) && li.cos_outer < 0.0;
    if (!tube) { return rdi_lamp_head(li); }
    return li.pos + rdi_tube_axis(li) * (li.size * rdi_tube_t);
}

// ---- the passes ----

fn rdi_shaded(r: DiReservoir, surf: RdiSurface) -> RdiSplitLight {
    var result = rdi_split_light(surf, r);
    if (rdi_top() && (r.m & RDI_TOP_MARK) != 0u) {
        for (var i = 0u; i < 2u; i++) {
            let at = (r.m >> (11u * i)) & RDI_NO_RANK;
            if (at >= rdi_light_count()) { continue; }
            let extra = rdi_trace_leader(surf, rdi_light_at(at));
            result.visible += extra.visible;
            result.blocked += extra.blocked;
        }
    }
    result.visible = max(result.visible, vec3f(0.));
    return result;
}

// The spatial pass with no neighbours: the pixel's own two lamps, traced.
@compute @workgroup_size(8, 8)
fn restir_shade(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    var rgb = vec3<f32>(0.0);
    // The initial pass writes m == 0 for empty tiles and unlit receivers.
    let r = rdi_res_in_b[rdi_flat_idx(gid.xy)];
    if (r.m != 0u) {
        let surf = rdi_load_surface(hp);
        if (surf.valid) {
            rdi_begin_pixel(gid.xy);
            rgb = rdi_shaded(r, surf).visible;
        }
    }
    let peak = max(rgb.r, max(rgb.g, rgb.b));
    // Only the fresh, no-history path knows here that no emitter reaches
    // this receiver. Keep a blocked pick eligible even when its RGB is zero.
    // The intermediate alpha is consumed and cleared by restir_bilateral.
    let support = select(RDI_FRESH_EMPTY, RDI_FRESH_SUPPORTED, r.m != 0u);
    textureStore(rdi_rad_out, hp, vec4<f32>(rgb * (65504.0 / max(peak, 65504.0)), support));
}

fn rdi_stored_free(free: vec3f) -> vec3f {
    let peak = max(free.r, max(free.g, free.b));
    return free * (65504.0 / max(peak, 65504.0));
}

fn rdi_multiple(r: DiReservoir) -> bool {
    return r.light_idx != RDI_INVALID_LIGHT ||
        ((r.m & RDI_TOP_MARK) != 0u && (r.m & RDI_NO_RANK) != RDI_NO_RANK);
}

// Keep the full half-float precision of the visible share. Adding a flag
// to a small share loses the dim lamp when a mover blocks the bright one.
// Use the sign for moving hits and a distinct code if the share stores
// as zero, since the sign of a zero need not survive a texture write.
const RDI_MOVER_DARK: f32 = 2.0;

fn rdi_stored_share(share: f32, moved: bool) -> f32 {
    if (!moved) { return share; }
    let dark = (pack2x16float(vec2f(share, 0.)) & 0x7fffu) == 0u;
    return select(-share, RDI_MOVER_DARK, dark);
}

fn rdi_share_moved(code: f32) -> bool {
    return code < 0. || code == RDI_MOVER_DARK;
}

fn rdi_visible_share(code: f32) -> f32 {
    return select(abs(code), 0., code == RDI_MOVER_DARK);
}

// Store unshadowed RGB and the current share for the history.
@compute @workgroup_size(8, 8)
fn restir_shade_ratio(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    var out = vec4<f32>(0.0);
    // The initial pass writes m == 0 for empty tiles and unlit receivers.
    let r = rdi_res_in_b[rdi_flat_idx(gid.xy)];
    if (r.m != 0u) {
        let surf = rdi_load_surface(hp);
        if (surf.valid) {
            rdi_begin_pixel(gid.xy);
            let free = vec3<f32>(r.light_pos_x, r.light_pos_y, r.light_pos_z);
            let lighting = rdi_shaded(r, surf);
            let got = lighting.visible;
            let share = clamp(lk_luma(got) / max(lk_luma(free), 1e-6), 0.0, 1.0);
            out = vec4<f32>(rdi_stored_free(free), rdi_stored_share(share, rdi_hit_mover));
            // Free RGB remains the support key for the next frame. Preserve
            // the actual visible mixture after carry has consumed the old bank.
            if (rdi_multiple(r)) {
                let sampled = textureLoad(rdi_support, hp, 0).a >= 2.;
                // A residual drawn from several lamps estimates brightness.
                // Its colour cannot stand in for the untraced contributors.
                let spectrum = select(got, max(free - lighting.blocked, vec3f(0.)),
                                      sampled || all(lighting.blocked == vec3f(0.)));
                let limit = clamp(lk_luma(spectrum) / max(lk_luma(free), 1e-6), 0., 1.);
                textureStore(rdi_history_out, hp, vec4f(rdi_stored_free(spectrum), limit));
            }
        }
    }
    textureStore(rdi_rad_out, hp, out);
}

// The last frame's history carried to this pixel: restir_temporal's test of depth and normal.
// A zero tag means no incident light. A blocked light still has a tag. Keep
// the leading canonical rank in the 10 half-float mantissa bits, multiple
// contributors in the sign and the mover countdown (0..9) in the exponent.
// All live tags are normal finite values, including rank zero with no hold.
fn rdi_share_tag(owner: u32, hold: f32) -> f32 {
    return unpack2x16float(owner | ((15u + u32(hold)) << 10u)).x;
}

fn rdi_share_owner(tag: f32) -> u32 {
    return pack2x16float(vec2f(tag, 0.0)) & 0x83ffu;
}

fn rdi_share_hold(tag: f32) -> f32 {
    return f32(pack2x16float(vec2f(abs(tag), 0.0)) >> 10u) - 15.0;
}

// Out: (long share, fast share, frames, current owner and mover hold).
@compute @workgroup_size(8, 8)
fn restir_history_carry(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    let g_cur = textureLoad(rdi_surf_cur, hp, 0);
    let r = rdi_res_in_b[rdi_flat_idx(gid.xy)];
    if (g_cur.w < 0.0 || r.m == 0u) {
        textureStore(rdi_history_out, hp, vec4<f32>(0.0));
        return;
    }
    let multiple = rdi_multiple(r);
    let owner = u32(r.w) | select(0u, 0x8000u, multiple);
    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    var left = 0.0;
    var previous_uv = vec2<f32>(0.0);
    // Initial used this frame's not-yet-blended history bank as scratch.
    // The low bit flags a changed contributor, including equal-power replacements.
    let support = textureLoad(rdi_support, hp, 0);
    if (rdi.cam_pos_valid.w >= 0.5 && rdi.params.w != 0u && (u32(support.a) & 1u) == 0u) {
        let surf = rdi_load_surface(hp);
        let clip = rdi.prev_vp * vec4<f32>(surf.world, 1.0);
        if (surf.valid && clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            previous_uv = uv;
            let dims = vec2<i32>(rdi.size.xy);
            // rdi_load_surface reads full pixel 2 * hp. Invert its centre,
            // including odd full extents, before bilinear interpolation.
            let f = (uv * vec2<f32>(rdi.size.zw) - 0.5) * 0.5;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= dims)) { continue; }
                let pg = textureLoad(rdi_surf_prev, q, 0);
                if (pg.w < 0.0 || abs(pg.w - g_cur.w) / max(g_cur.w, 0.25) > rdi.tuning.y || dot(g_cur.xyz, pg.xyz) < rdi.tuning.z) {
                    continue;
                }
                let w = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                let h = textureLoad(rdi_history_in, q, 0);
                if (w <= 0.0 || h.z <= 0.0 || h.w == 0.0 || rdi_share_owner(h.w) != owner) { continue; }
                // A departed lamp has no current rank to check. Compare the
                // old and new unshadowed sums at the same stored precision.
                // A single contributor is already fully identified by its rank.
                if (multiple && any(textureLoad(rdi_rad_in, q, 0).rgb != support.rgb)) { continue; }
                sum += h.xyz * w;
                left = max(left, rdi_share_hold(h.w));
                weight += w;
            }
        }
    }
    var out = vec4<f32>(0.0, 0.0, 0.0, rdi_share_tag(owner, 0.0));
    if (weight > 0.05) { out = vec4<f32>(sum / weight, rdi_share_tag(owner, left)); }
    // (`--lamp-top-shadows`) only a still pixel counts past the sixteen
    if (rdi_top() && weight > 0.05) {
        let own = (vec2<f32>(hp * 2) + 0.5) / vec2<f32>(rdi.size.zw);
        if (length((previous_uv - own) * vec2<f32>(rdi.size.xy)) > 0.75) { out.z = min(out.z, RDI_HISTORY_FRAMES); }
    }
    textureStore(rdi_history_out, hp, out);
}

fn rdi_same_surface(a: vec4<f32>, b: vec4<f32>) -> bool {
    return b.w >= 0.0 && abs(b.w - a.w) / max(a.w, 0.25) <= rdi.tuning.y && dot(a.xyz, b.xyz) >= rdi.tuning.z;
}

// Adds this frame. The long history is held within the fast one's mean and spread round the
// pixel, so a change no ray attributes to a mover (a lamp out) is taken up too. Where a mover's
// shadow is, only this frame counts.
@compute @workgroup_size(8, 8)
fn restir_history_blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    let g0 = textureLoad(rdi_surf_cur, hp, 0);
    let was = textureLoad(rdi_history_in, hp, 0);
    let incident = textureLoad(rdi_rad_in, hp, 0);
    if (g0.w < 0.0 || was.w == 0.0 || !any(incident.rgb > vec3f(0.0))) {
        textureStore(rdi_history_out, hp, vec4<f32>(0.0));
        return;
    }
    let dims = vec2<i32>(rdi.size.xy);
    let owner = rdi_share_owner(was.w);
    let share = rdi_visible_share(incident.a);
    var moved = false;
    var sum = 0.0;
    var squares = 0.0;
    var count = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = hp + vec2<i32>(dx, dy);
            if (any(q < vec2<i32>(0)) || any(q >= dims)) { continue; }
            if (!rdi_same_surface(g0, textureLoad(rdi_surf_cur, q, 0))) { continue; }
            let h = textureLoad(rdi_history_in, q, 0);
            let raw = textureLoad(rdi_rad_in, q, 0);
            if (h.w == 0.0 || rdi_share_owner(h.w) != owner || !any(raw.rgb > vec3f(0.0))) { continue; }
            let hit = rdi_share_moved(raw.a);
            moved = moved || (max(abs(dx), abs(dy)) <= RDI_MOVER_REACH && hit);
            let s = rdi_visible_share(raw.a);
            // the fast share: about the last four frames
            let fast = select(h.y + (s - h.y) * max(1.0 / (h.z + 1.0), 0.25), s,
                hit || rdi_share_hold(h.w) > 1.0);
            sum += fast;
            squares += fast * fast;
            count += 1.0;
        }
    }
    let left = select(max(rdi_share_hold(was.w) - 1.0, 0.0), RDI_MOVER_HOLD + 1.0, moved);
    let most = select(select(RDI_HISTORY_FRAMES, RDI_TOP_FRAMES, rdi_top()), RDI_MOVER_FRAMES, left > 0.0);
    let frames = min(was.z + 1.0, most);
    let mean = sum / max(count, 1.0);
    let spread = select(0.5, 1.0, rdi_top()) * sqrt(max(squares / max(count, 1.0) - mean * mean, 0.0)) + 0.01;
    let long = clamp(was.x, mean - spread, mean + spread);
    // A mover or a missing predecessor starts both histories together.
    // Otherwise the fast clamp can bring the old visibility back after a hit.
    let slow = select(long + (share - long) / frames, share, frames == 1.0);
    let fast = select(was.y + (share - was.y) * max(1.0 / frames, 0.25), share, frames == 1.0);
    textureStore(rdi_history_out, hp, vec4<f32>(slow, fast, frames, rdi_share_tag(owner, left)));
}

// The share over the pixel's surface, 5 x 5 while its history is young and 3 x 3 after, times
// the pixel's own unshadowed light.
@compute @workgroup_size(8, 8)
fn restir_history_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rdi.size.x || gid.y >= rdi.size.y) { return; }
    let hp = vec2<i32>(gid.xy);
    // rdi:edge rdi_edge_samples(hp);
    let g0 = textureLoad(rdi_surf_cur, hp, 0);
    if (g0.w < 0.0) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0));
        return;
    }
    let dims = vec2<i32>(rdi.size.xy);
    let here = textureLoad(rdi_history_in, hp, 0);
    if (here.z <= 0.0 || here.w == 0.0) {
        textureStore(rdi_rad_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    let owner = rdi_share_owner(here.w);
    let reach = select(2, 1, here.z >= 8.0);
    var sum = 0.0;
    var weight = 0.0;
    for (var dy = -reach; dy <= reach; dy++) {
        for (var dx = -reach; dx <= reach; dx++) {
            let q = hp + vec2<i32>(dx, dy);
            if (any(q < vec2<i32>(0)) || any(q >= dims)) { continue; }
            let g = textureLoad(rdi_surf_cur, q, 0);
            if (!rdi_same_surface(g0, g)) { continue; }
            let h = textureLoad(rdi_history_in, q, 0);
            if (h.z <= 0.0 || h.w == 0.0 || rdi_share_owner(h.w) != owner) { continue; }
            // binomial weights of the reach
            let wx = select(select(0.25, 0.5, dx == 0), select(select(0.0625, 0.25, abs(dx) == 1), 0.375, dx == 0), reach == 2);
            let wy = select(select(0.25, 0.5, dy == 0), select(select(0.0625, 0.25, abs(dy) == 1), 0.375, dy == 0), reach == 2);
            let w = wx * wy * pow(max(dot(g0.xyz, g.xyz), 0.0), 32.0);
            // Accumulate deviations so a constant share stays exact even
            // with a truncated footprint and approximate GPU reciprocal.
            sum += (h.x - here.x) * w;
            weight += w;
        }
    }
    let share = here.x + select(0.0, sum / weight, weight > 1e-6);
    let free = textureLoad(rdi_rad_in, hp, 0).rgb;
    let filtered = clamp(share, 0.0, 1.0);
    var rgb = free * filtered;
    if ((owner & 0x8000u) != 0u) {
        // Denoise brightness while keeping the chromaticity of the rays
        // that reached this receiver. A blocked red light must not turn
        // a visible blue light purple. Never exceed local channel support.
        let lit = textureLoad(rdi_support, hp, 0);
        if (lit.a == 0.) {
            rgb = vec3f(0.);
        } else {
            // Even a fully rounded half-float share can hide a blocked channel.
            rgb = min(free, lit.rgb * min(1., filtered / lit.a));
        }
    }
    textureStore(rdi_rad_out, hp, vec4f(rgb, 1.));
}
