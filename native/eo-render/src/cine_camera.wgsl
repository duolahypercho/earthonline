// The camera model's meter (`--cine-camera`, camera track; cine_post.rs lists
// the steps). Composed after look_common (`Look`, `Sky`, `lk_luma`), cine_post.rs's
// `Cine` and `CamState` and its camera constants (`CAM_*`). Three passes over
// the resolved frame, before the post pass reads it:
//
// - `cam_build`: one workgroup a grid column (`CAM_CELL_PX` pixels square), a
//   thread a 4 x 4 pixel block: the block's log luminance (exposed by the hour's
//   exposure) into the meter's histogram (weighted toward the lower centre), into
//   the frame's plain histogram (every block alike) and into the column's
//   luminance slices (sum of positions, count);
// - `cam_adapt`: one workgroup: the histogram's log-average over the meter's
//   window, the correction of the hour's exposure (clamped; snapped on a cut,
//   else converging), the frame's range (its dark end where `CAM_RANGE_SHARE.x`
//   of the metered weight lies, its bright end where `CAM_RANGE_SHARE.y` of the
//   whole frame does, its brightest sources at `CAM_TOP_SHARE`) and from it the
//   local exposure's compression under middle grey and over the highlights'
//   knee (only as much as brings that range into the display's room,
//   `cine.cam3.xy`), or the highlights' expansion when the frame's brightest
//   sources fall short of `cine.cam4.y` (at night: the lamps' cores burn), the
//   visible sun's energy over its disc, and the lens's focus (the mean dioptre
//   of the frame's middle, from the distances the resolve leaves in its alpha);
// - `cam_blur`: the grid blurred ([1 2 1] in x, y and the slices) and, beside
//   it, the 5 x 5 column blur of each column's mean, into a 3D texture the
//   post pass samples.
//
// (`--lens-flare`, `SF_CAM_FLARE`) `cam_build` ends with the cell's point
// source: its brightest block over `CAM_FLARE_DETECT`, refined and tested by
// `cam_find_source`, appended to the list the post pass draws spikes from.
// (`--white-balance`,
// `SF_CAM_WB`) `cam_build` sums the chromaticity of the frame's surfaces (no
// sky; within `CAM_WB_EV` of middle grey at the last frame's exposure; under
// `CAM_WB_CHROMA`) after the histograms, and `cam_adapt` turns it into the
// balance's gains (`cam_state.wb_*`): the colour temperature's axis corrected
// by `cam6.x` for a warm light and `cam6.y` for a cool one, the green-magenta
// axis by `cam6.z`.

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var cam_src: texture_2d<f32>;
@group(0) @binding(3) var cam_lin: sampler;
// the meter's histogram (weighted, bins 0 .. CAM_HIST_BINS) and the frame's plain one (after it).
@group(0) @binding(4) var<storage, read_write> cam_hist: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> cam_state: CamState;
// per cell (column-major in z: (row * columns + column) * CAM_GRID_Z + slice): the
// slices' sum of grid positions (x 65535) and their count.
@group(0) @binding(6) var<storage, read_write> cam_cells: array<vec2<u32>>;
// per column: the same over all its slices.
@group(0) @binding(7) var<storage, read_write> cam_cols: array<vec2<u32>>;
@group(0) @binding(8) var cam_grid_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(9) var<uniform> cine: Cine;

const CAM_POS_SCALE: f32 = 65535.0;
/// a cell's blocks (8 x 8): the grid's counts are written as shares of it.
const CAM_CELL_BLOCKS: f32 = 64.0;

var<workgroup> wg_hist: array<atomic<u32>, 2u * CAM_HIST_BINS>;
var<workgroup> wg_sum: array<atomic<u32>, CAM_GRID_Z>;
var<workgroup> wg_cnt: array<atomic<u32>, CAM_GRID_Z>;
// (`--white-balance`) the workgroup's chromaticity sums (red, green, blue x weight) and weight.
var<workgroup> wg_wb: array<atomic<u32>, 4>;
/// (`--white-balance`) the estimate's fixed point (a block of full weight adds this much).
const CAM_WB_SCALE: f32 = 4096.0;
// (`--night-exposure`) the night meter: its window (shares of the metered weight), the darkest a
// block counts as, the exposure in EV (x + y times the window's mean), what a view from high over
// the city takes off, the most it lifts and its rate (1/s).
const CAM_NIGHT_WINDOW: vec2<f32> = vec2<f32>(0.2, 0.8);
const CAM_NIGHT_FLOOR_EV: f32 = -8.0;
const CAM_NIGHT_KEY: vec2<f32> = vec2<f32>(-3.3, -0.72);
const CAM_NIGHT_HIGH_EV: f32 = 1.55;
const CAM_NIGHT_LIFT_EV: f32 = 2.0;
const CAM_NIGHT_RATE: f32 = 0.8;
// (`--night-exposure`, by a lit street) the lamp-lit ground: the median of the surfaces under this
// height of the frame, put here on the display curve's input (log2): in the picture about 0.2 to 0.28,
// 1.5 stops under middle grey, as night photographs have a lit pavement
const CAM_NIGHT_GROUND_V: f32 = 0.55;
const CAM_NIGHT_GROUND_X: f32 = -5.2;
// (`--night-exposure`) what a night picture may not exceed, whatever a rule above asks: this share of
// the whole frame's blocks (by area, sky and all) stays at or under this value of the curve's input
// (log2, after the gain). On the measured curve: the median 0.22 of display white at most, the 90th
// percentile 0.55, the 96th 0.77, and the 98.5th short of white: the limits (night photographs:
// night_hold_tests.rs) less a tenth of a stop, for what moves between two readings.
const CAM_NIGHT_HOLD_AT: vec4<f32> = vec4<f32>(0.5, 0.9, 0.96, 0.985);
const CAM_NIGHT_HOLD_X: vec4<f32> = vec4<f32>(-4.1, -2.15, -0.7, 0.9);
// and the median is not taken under this (0.08), unless the lit surfaces above need it
const CAM_NIGHT_HOLD_FLOOR_X: f32 = -5.8;
// (a room's white at night, `cam12.zw` > 0) the median red over blue (log2) of its mid-tones,
// after the lamps' balance, over the warmth a room keeps: that share of the excess is taken too,
// this many stops at most. Light that came by bounces or through a door is redder than its lamp.
const CAM_LAMP_KEEP_EV: f32 = 1.6;
const CAM_LAMP_EXTRA: vec2<f32> = vec2<f32>(0.85, 1.2);
const CAM_DOOR_CEIL: f32 = 0.6;
// (the night's shadow toe, hyper_tonemap.wgsl `cam_night_toe`: the metered weight's darkest fifth
// is brought up to the second level, stops under 1 on the display curve's input, by a slope under
// the first no less than the third)
const CAM_NIGHT_TOE_AT: f32 = -4.0;
const CAM_NIGHT_TOE_WANT: f32 = -6.4;
const CAM_NIGHT_TOE_SLOPE: f32 = 0.5;
// (`--sunlit-meter`) the workgroup's surface weight, sunlit weight and the sunlit blocks'
// EV over `CAM_SUNLIT_EV.x` by weight (the histogram buffer's `CAM_SUNLIT_SLOT` ..).
var<workgroup> wg_sunlit: array<atomic<u32>, 3>;
const CAM_SUNLIT_SLOT: u32 = 2u * CAM_HIST_BINS + 4u;
/// (`--sunlit-meter`) a block's weight in fixed point (the meter's weight is at most 1) and
/// the EV sum's (1/64 EV): a 4K frame's sums stay inside a u32.
const CAM_SUNLIT_W: f32 = 8.0;
const CAM_SUNLIT_EV_SCALE: f32 = 64.0;
// (`--shade-balance`) the workgroup's shaded and sunlit blocks' chromaticity sums (red, green, blue
// x weight) and weights (the histogram buffer's `CAM_SHADE_SLOT` ..).
var<workgroup> wg_shade: array<atomic<u32>, 8>;
const CAM_SHADE_SLOT: u32 = CAM_SUNLIT_SLOT + 3u;
// (`--room-exposure`) a room's mid-tones' chromaticity (each block's colour over its luminance,
// x weight) and weight; the meter's window and cut; the exposure (log2) that the mean of a dim
// and of a daylit room is put at on the room's curve, and the luminance (cd/m2) of each; how far
// the balance goes for a mild and a strong cast (log2 red over blue), its limits, and the
// meter's range (EV). The curve, the daylit key and the mild balance were fitted to the offline
// reference of the stucco home's living room (mean error 3 of 255).
var<workgroup> wg_room: array<atomic<u32>, 229>;
// (the sunlit share: blocks nearer than this are the room's, not the window's view; how far over
// the room's mean a sunlit one stands; the share of the frame at which the key starts to close and
// has closed, and by how much, EV)
const CAM_ROOM_NEAR_M: f32 = 8.0;
const CAM_ROOM_SUN_OVER_EV: f32 = 2.5;
// (sunlit means bright and warm: direct sun on a surface is warm beside the sky's light and a
// window's pane, which stand neutral to blue; red over blue at least this)
const CAM_ROOM_SUN_WARM: f32 = 2.2;
const CAM_ROOM_SUN_SHARE: vec2<f32> = vec2<f32>(0.04, 0.10);
const CAM_ROOM_SUN_BIN_EV: f32 = (CAM_HIST_HI - CAM_HIST_LO) / 32.0;
// The room's meter adapts in stops, including turns past lamps and windows.
const CAM_ROOM_RATE: f32 = 0.25;
// (the doorway meter, 1/s)
const CAM_DOOR_RATE: f32 = 1.4;
// (deep shade by day: a frame with no sunlit part, its 90th percentile under `.x` (log2 of the
// hour-exposed light; fading out to `.y`), is let up to `CAM_SHADE_MOST_EV` stops toward
// `CAM_SHADE_KEY.x + CAM_SHADE_KEY.y * mean`, so a porch or a shaded front reads and stays shade)
const CAM_SHADE_P90: vec2<f32> = vec2<f32>(-4.5, -3.5);
const CAM_SHADE_KEY: vec2<f32> = vec2<f32>(-1.5, -0.75);
const CAM_SHADE_MOST_EV: f32 = 5.0;
// Start fast adaptation only when the eye crosses the midpoint of the
// indoor blend. A pan can move the meter several stops inside one volume.
fn cam_crossed_door(previous: f32, current: f32) -> bool {
    return (previous > .5) != (current > .5);
}

const CAM_CROSSING_S: f32 = 1.6;
const CAM_OPEN_EV_S: f32 = 4.0;
const CAM_CLOSE_EV_S: f32 = 7.0;
const CAM_ROOM_SLOT: u32 = CAM_SHADE_SLOT + 8u;
const CAM_ROOM_SCALE: f32 = 256.0;
// (the print's median, display-linear, by day and after the sun is 6 deg under: 0.425 and 0.35 in
// the picture's own values; a day room and a shop sit at the first, a lamplit home at night at the
// second)
const CAM_ROOM_PRINT_DAY: f32 = 0.151;
const CAM_ROOM_PRINT_NIGHT: f32 = 0.1005;
const CAM_ROOM_MED_BIN_EV: f32 = (CAM_HIST_HI - CAM_HIST_LO) / 64.0;
// (after a cut or a jump the meter is its own reading, frame by frame, for this long: the room's
// light settles over the first frames)
const CAM_SETTLE_S: f32 = 1.0;
const CAM_ROOM_WB_DEGREE: vec2<f32> = vec2<f32>(0.2, 0.6);
const CAM_ROOM_WB_CAST: vec2<f32> = vec2<f32>(0.85, 1.6);
const CAM_ROOM_WB_LIMIT: vec2<f32> = vec2<f32>(0.7, 1.45);
const CAM_ROOM_MOST_EV: f32 = 14.0;
// (`--lens-flare`) the cell's brightest block (its exposed luminance's bits) and the
// first thread holding it.
var<workgroup> wg_star: atomic<u32>;
var<workgroup> wg_star_li: atomic<u32>;

// How near the eye a surface is the car's own cabin (metres), and the share of its weight in the
// meter from the seat: a little is kept, so a garage with nothing beyond the glass still meters.
const CAM_SEAT_NEAR_M: f32 = 1.8;
const CAM_SEAT_WEIGHT: f32 = 0.08;

/// The meter's weight at `uv`: the lower two thirds and the centre count most
/// (a street, not the sky over it; a subject, not the frame's edge).
fn cam_meter_weight(uv: vec2<f32>) -> f32 {
    let v = 0.35 + 0.65 * smoothstep(0.08, 0.55, uv.y);
    let h = 1.0 - 0.5 * smoothstep(0.2, 0.5, abs(uv.x - 0.5));
    return v * h;
}

/// (`--anamorphic-lens`) Chroma-aware point-source luminance: neutral sunlit concrete,
/// walls, and skies (`sat < 0.32`) keep exact Rec.709 luminance (zero false triggers),
/// while saturated ruby brake lights and warm amber lamps recover their optical red-channel peak.
fn cam_anam_luma(rgb: vec3<f32>) -> f32 {
    let y = lk_luma(rgb);
    let mx = max(rgb.r, max(rgb.g, rgb.b));
    let mn = min(rgb.r, min(rgb.g, rgb.b));
    let sat = (mx - mn) / max(mx, 1e-5);
    return max(y, mx * mix(0.42, 0.78, smoothstep(0.32, 0.74, sat)));
}

fn cam_columns(dims: vec2<u32>) -> vec2<u32> {
    return (dims + vec2<u32>(CAM_CELL_PX - 1u)) / CAM_CELL_PX;
}

// Only cam_local in the legacy camera reads the bilateral grid. The two
// global curves still need both histograms, white balance and point sources.
fn cam_needs_local_grid() -> bool {
    // (`--room-local-exposure`) the display pass reads the grid
    if (cine.cam12.x > 0.0 && (cine.cam10.x > 0.0 || cine.cam10.w > 0.0 || cine.cam12.y > 0.0)) {
        return true;
    }
    if (transport_fast() && SF_ONE_CAMERA) {
        return false;
    }
// sf:HYPER_TONEMAP+
    if (transport_fast() && cine.cam2.z < 1.5 && cine.cam7.y <= 1.0) { // (`--window-view` reads it)
        return false;
    }
// sf:end
    return true;
}

@compute @workgroup_size(8, 8)
fn cam_build(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let local_grid = cam_needs_local_grid();
    for (var i = li; i < 2u * CAM_HIST_BINS; i = i + 64u) {
        atomicStore(&wg_hist[i], 0u);
    }
    if (local_grid && li < CAM_GRID_Z) {
        atomicStore(&wg_sum[li], 0u);
        atomicStore(&wg_cnt[li], 0u);
    }
    if (SF_CAM_WB && li < 4u) {
        atomicStore(&wg_wb[li], 0u);
    }
    if (SF_CAM_SUNLIT && li < 3u) {
        atomicStore(&wg_sunlit[li], 0u);
    }
    if (SF_CAM_SHADE_BAL && li < 8u) {
        atomicStore(&wg_shade[li], 0u);
    }
    for (var i = li; i < 229u; i = i + 64u) {
        atomicStore(&wg_room[i], 0u);
    }
    if ((SF_CAM_FLARE || SF_CAM_ANAMORPHIC) && li == 0u) {
        atomicStore(&wg_star, 0u);
        atomicStore(&wg_star_li, 0xffffffffu);
    }
    workgroupBarrier();
    let dims = textureDimensions(cam_src);
    // (`--lens-flare` / `--anamorphic-lens`) the block's mean and (when anamorphic) peak exposed luminance.
    var blk = 0.0;
    var blk_peak = 0.0;
    let p0 = wid.xy * CAM_CELL_PX + lid.xy * 4u;
    if (all(p0 < dims)) {
        // the block's mean: four bilinear taps, each the mean of 2 x 2 pixels.
        let inv = 1.0 / vec2<f32>(dims);
        let b = vec2<f32>(p0);
        let t0 = textureSampleLevel(cam_src, cam_lin, (b + vec2<f32>(1.0, 1.0)) * inv, 0.0);
        let t1 = textureSampleLevel(cam_src, cam_lin, (b + vec2<f32>(3.0, 1.0)) * inv, 0.0);
        let t2 = textureSampleLevel(cam_src, cam_lin, (b + vec2<f32>(1.0, 3.0)) * inv, 0.0);
        let t3 = textureSampleLevel(cam_src, cam_lin, (b + vec2<f32>(3.0, 3.0)) * inv, 0.0);
        let c = t0.rgb + t1.rgb + t2.rgb + t3.rgb;
        let y = lk_luma(max(c * 0.25, vec3<f32>(0.0))) * look.key.w;
        blk = select(0.0, y * cam_state.gain, y == y);
        if (SF_CAM_ANAMORPHIC) {
            let e_tap = look.key.w * cam_state.gain;
            let r0 = max(t0.rgb, vec3<f32>(0.0));
            let r1 = max(t1.rgb, vec3<f32>(0.0));
            let r2 = max(t2.rgb, vec3<f32>(0.0));
            let r3 = max(t3.rgb, vec3<f32>(0.0));
            let p0_y = cam_anam_luma(r0);
            let p1_y = cam_anam_luma(r1);
            let p2_y = cam_anam_luma(r2);
            let p3_y = cam_anam_luma(r3);
            let pm = max(max(p0_y, p1_y), max(p2_y, p3_y)) * e_tap;
            blk_peak = select(0.0, pm, pm == pm);
        }
        let l = log2(max(y, 1e-12));
        if (l == l) {
            let uv = (b + vec2<f32>(2.0)) * inv;
            let hb = u32(clamp((l - CAM_HIST_LO) / (CAM_HIST_HI - CAM_HIST_LO) * f32(CAM_HIST_BINS), 0.0, f32(CAM_HIST_BINS) - 1.0));
            // (`--white-balance`) the block's sky: its mean distance from the resolve's alpha
            // (2 + metres, the sky 65504: a quarter of it is past 16000 m).
            let am = 0.25 * (t0.a + t1.a + t2.a + t3.a);
            let sky = am > 16000.0;
            // (from a car's seat, `cine.cam9.y` 2: eo-look `shadow::set_seat_meter`) the eye
            // exposes for what is seen through the glass: what stands within CAM_SEAT_NEAR_M of
            // it, the cabin, hardly counts (the frame's alpha is 2 + metres)
            let cabin = select(1.0, CAM_SEAT_WEIGHT, cine.cam9.y > 1.5 && am < 2.0 + CAM_SEAT_NEAR_M);
            var mw = cam_meter_weight(uv) * cabin;
            if (SF_PHOTO_TONEMAP) {
                // Ground-aware center-lower metering by day (`cine.grade.w` == 0 at night and blue hour):
                // suppress bright sky (especially overcast) so ground and foliage expose naturally
                // without clipping cloud texture.
                let pw = clamp(cine.grade.w, 0.0, 1.0);
                if (pw > 0.001) {
                    let ov = clamp(look.wx.x, 0.0, 1.0);
                    let sky_w = mix(0.45, 0.12, ov);
                    let ground_w = 1.0 + 0.35 * smoothstep(0.35, 0.80, uv.y) * (1.0 - 0.35 * smoothstep(0.22, 0.50, abs(uv.x - 0.5)));
                    mw = mix(mw, mw * select(ground_w, sky_w, sky), pw);
                }
            }
// sf:HYPER_TONEMAP+
            // Ground-aware center-lower metering by day: keep bright sky (especially coastal overcast)
            // from under-exposing sunlit/shaded streets while letting the sky stay luminous.
            let h_alt = degrees(asin(clamp(look.sun.y, -1.0, 1.0)));
            let h_dt = clamp((h_alt + 9.0) / 11.0, 0.0, 1.0);
            let h_day = h_dt * h_dt * (3.0 - 2.0 * h_dt);
            if (h_day > 0.001) {
                let h_ov = clamp(look.wx.x, 0.0, 1.0);
                let h_sky_w = mix(0.42, 0.16, h_ov);
                let h_ground_w = 1.0 + 0.30 * smoothstep(0.35, 0.80, uv.y) * (1.0 - 0.30 * smoothstep(0.22, 0.50, abs(uv.x - 0.5)));
                mw = mix(mw, mw * select(h_ground_w, h_sky_w, sky), h_day);
            }
// sf:end
            atomicAdd(&wg_hist[hb], u32(mw * 64.0 + 0.5));
            if (SF_CAM_WB && !sky && am >= 2.0) {
                // a surface lit near middle grey at the last frame's exposure, not a strong colour.
                let cs = max(c * 0.25, vec3<f32>(0.0));
                let sum = cs.r + cs.g + cs.b;
                let mx = max(cs.r, max(cs.g, cs.b));
                let chroma = (mx - min(cs.r, min(cs.g, cs.b))) / max(mx, 1e-12);
                let u = l + log2(max(cam_state.gain, 1e-6)) - log2(0.18);
                var w = cam_meter_weight(uv) * smoothstep(CAM_WB_EV.x - 1.0, CAM_WB_EV.x, u) * (1.0 - smoothstep(CAM_WB_EV.y, CAM_WB_EV.y + 1.0, u))
                    * (1.0 - smoothstep(CAM_WB_CHROMA.x, CAM_WB_CHROMA.y, chroma));
                if (SF_CAM_WB_LUMA) {
                    // (`--wb-luma-weight`) by the light the block sends, not its area: its
                    // exposed luminance against the window's top (at most 2 inside the window,
                    // so the sums stay well inside a u32).
                    w = w * exp2(min(u, CAM_WB_EV.y + 1.0) - CAM_WB_EV.y);
                }
                if (w > 0.0 && sum > 1e-12) {
                    let q = cs / sum * (w * CAM_WB_SCALE);
                    atomicAdd(&wg_wb[0], u32(q.r + 0.5));
                    atomicAdd(&wg_wb[1], u32(q.g + 0.5));
                    atomicAdd(&wg_wb[2], u32(q.b + 0.5));
                    atomicAdd(&wg_wb[3], u32(w * CAM_WB_SCALE + 0.5));
                }
            }
            // A negative tag carries -(1 + bore lift in EV). A final -1
            // frame has no lift but still retires the bore's local hold.
            let outdoor_ev = min(skyu.bloom_w2.x + 1.0, 0.0);
            if (SF_CAM_SUNLIT && !sky && am >= 2.0) {
                // (`--sunlit-meter`) a surface, and whether it is sunlit at the hour's exposure
                // (in a bore, undo the CPU lift here only, leaving the histogram and grid alone).
                let mw = u32(cam_meter_weight(uv) * cabin * CAM_SUNLIT_W + 0.5);
                atomicAdd(&wg_sunlit[0], mw);
                let r = l - log2(0.18) + outdoor_ev;
                if (r >= CAM_SUNLIT_EV.x && r <= CAM_SUNLIT_EV.y) {
                    atomicAdd(&wg_sunlit[1], mw);
                    atomicAdd(&wg_sunlit[2], mw * u32((r - CAM_SUNLIT_EV.x) * CAM_SUNLIT_EV_SCALE + 0.5));
                }
            }
            // (the lamp-lit ground's own histogram, for the night meter)
            if (CAM_NIGHT_EXPOSURE > 0.0 && !sky && am >= 2.0 && uv.y > CAM_NIGHT_GROUND_V) {
                atomicAdd(&wg_room[165u + u32(clamp((l - CAM_HIST_LO) / CAM_ROOM_MED_BIN_EV, 0.0, 63.0))], 1u);
            }
            // (every block's light, unweighted: the room meter's median, the night meter's hold)
            if (cine.cam10.x > 0.0 || skyu.atmo.y < 0.0) {
                atomicAdd(&wg_room[69u + u32(clamp((l - CAM_HIST_LO) / CAM_ROOM_MED_BIN_EV, 0.0, 63.0))], 1u);
            }
            if (cine.cam10.x > 0.0) {
                // (`--room-exposure`) the room's mid-tones at the last frame's exposure: the light
                // on them, lamp and daylight by their shares, for the balance.
                let cs = max(c * 0.25, vec3<f32>(0.0));
                let cy = lk_luma(cs);
                let u = l + log2(max(cam_state.gain, 1e-6)) - log2(0.18);
                let w = cam_meter_weight(uv) * smoothstep(-4.0, -3.0, u) * (1.0 - smoothstep(2.0, 3.0, u));
                atomicAdd(&wg_room[4], 1u);
                if (am >= 2.0 && am - 2.0 < CAM_ROOM_NEAR_M && cs.r > CAM_ROOM_SUN_WARM * cs.b) {
                    let bin = u32(clamp((l - CAM_HIST_LO) / CAM_ROOM_SUN_BIN_EV, 0.0, 31.0));
                    atomicAdd(&wg_room[5u + bin], 1u);
                }
                if (u > -3.5 && u < 2.5 && min(cs.r, cs.b) > 1e-12) {
                    atomicAdd(&wg_room[133u + u32(clamp((log2(cs.r / cs.b) + 2.0) * 4.0, 0.0, 31.0))], 1u);
                }
                if (w > 0.0 && cy > 1e-12) {
                    let q = min(cs / cy, vec3<f32>(8.0)) * (w * CAM_ROOM_SCALE);
                    atomicAdd(&wg_room[0], u32(q.r + 0.5));
                    atomicAdd(&wg_room[1], u32(q.g + 0.5));
                    atomicAdd(&wg_room[2], u32(q.b + 0.5));
                    atomicAdd(&wg_room[3], u32(w * CAM_ROOM_SCALE + 0.5));
                }
            }
            // (`--room-exposure`) at a door: the middle of the frame's own light
            if (cine.cam10.w > 0.0 && length((uv - vec2<f32>(0.5)) / vec2<f32>(0.22, 0.35)) < 1.0) {
                atomicAdd(&wg_room[37u + u32(clamp((l - CAM_HIST_LO) / CAM_ROOM_SUN_BIN_EV, 0.0, 31.0))], 1u);
            }
            if (SF_CAM_SHADE_BAL && !sky && am >= 2.0) {
                // (`--shade-balance`) the shaded and the sunlit surfaces' light at the hour's exposure,
                // each a grey world (no strong colour), by the meter's weight.
                let cs = max(c * 0.25, vec3<f32>(0.0));
                let sum = cs.r + cs.g + cs.b;
                let mx = max(cs.r, max(cs.g, cs.b));
                let chroma = (mx - min(cs.r, min(cs.g, cs.b))) / max(mx, 1e-12);
                let w = cam_meter_weight(uv) * (1.0 - smoothstep(CAM_WB_CHROMA.x, CAM_WB_CHROMA.y, chroma));
                let r = l - log2(0.18) + outdoor_ev;
                var o = 8u;
                if (r >= CAM_SHADE_BAL_EV.x && r <= CAM_SHADE_BAL_EV.y) {
                    o = 0u;
                } else if (r >= CAM_SUNLIT_EV.x && r <= CAM_SUNLIT_EV.y) {
                    o = 4u;
                }
                if (o < 8u && w > 0.0 && sum > 1e-12) {
                    let q = cs / sum * (w * CAM_WB_SCALE);
                    atomicAdd(&wg_shade[o], u32(q.r + 0.5));
                    atomicAdd(&wg_shade[o + 1u], u32(q.g + 0.5));
                    atomicAdd(&wg_shade[o + 2u], u32(q.b + 0.5));
                    atomicAdd(&wg_shade[o + 3u], u32(w * CAM_WB_SCALE + 0.5));
                }
            }
            atomicAdd(&wg_hist[CAM_HIST_BINS + hb], 64u);
            if (local_grid) {
                let gz = clamp((l - CAM_GRID_LO) / (CAM_GRID_HI - CAM_GRID_LO), 0.0, 1.0);
                let zb = min(u32(gz * f32(CAM_GRID_Z)), CAM_GRID_Z - 1u);
                atomicAdd(&wg_sum[zb], u32(gz * CAM_POS_SCALE + 0.5));
                atomicAdd(&wg_cnt[zb], 1u);
            }
        }
    }
    workgroupBarrier();
    for (var i = li; i < 2u * CAM_HIST_BINS; i = i + 64u) {
        let v = atomicLoad(&wg_hist[i]);
        if (v > 0u) {
            atomicAdd(&cam_hist[i], v);
        }
    }
    if (SF_CAM_SUNLIT && li < 3u) {
        let v = atomicLoad(&wg_sunlit[li]);
        if (v > 0u) {
            atomicAdd(&cam_hist[CAM_SUNLIT_SLOT + li], v);
        }
    }
    for (var i = li; i < 229u; i = i + 64u) {
        let v = atomicLoad(&wg_room[i]);
        if (v > 0u) {
            atomicAdd(&cam_hist[CAM_ROOM_SLOT + i], v);
        }
    }
    if (SF_CAM_SHADE_BAL && li < 8u) {
        let v = atomicLoad(&wg_shade[li]);
        if (v > 0u) {
            atomicAdd(&cam_hist[CAM_SHADE_SLOT + li], v);
        }
    }
    if (SF_CAM_WB && li < 4u) {
        let v = atomicLoad(&wg_wb[li]);
        if (v > 0u) {
            atomicAdd(&cam_hist[2u * CAM_HIST_BINS + li], v);
        }
    }
    let gd = cam_columns(dims);
    let col = wid.y * gd.x + wid.x;
    if (local_grid && li < CAM_GRID_Z) {
        cam_cells[col * CAM_GRID_Z + li] = vec2<u32>(atomicLoad(&wg_sum[li]), atomicLoad(&wg_cnt[li]));
    }
    if (local_grid && li == 0u) {
        var t = vec2<u32>(0u);
        for (var z = 0u; z < CAM_GRID_Z; z = z + 1u) {
            t = t + vec2<u32>(atomicLoad(&wg_sum[z]), atomicLoad(&wg_cnt[z]));
        }
        cam_cols[col] = t;
    }
    // (`--lens-flare` / `--anamorphic-lens` / `--adapt-glare`) the cell's point source: its brightest block over the threshold, the
    // first thread holding it refines and tests it.
    if (SF_CAM_FLARE || SF_CAM_ANAMORPHIC || SF_CAM_ADAPT_GLARE) {
        let star_score = select(blk, max(blk, blk_peak), SF_CAM_ANAMORPHIC);
        let star_thresh = select(CAM_FLARE_DETECT, ANAM_DETECT_PEAK, SF_CAM_ANAMORPHIC);
        if (star_score > star_thresh) {
            atomicMax(&wg_star, bitcast<u32>(star_score));
        }
        workgroupBarrier();
        let top = atomicLoad(&wg_star);
        if (top != 0u && bitcast<u32>(star_score) == top) {
            atomicMin(&wg_star_li, li);
        }
        workgroupBarrier();
        if (top != 0u && atomicLoad(&wg_star_li) == li) {
            cam_find_source(vec2<i32>(p0), vec2<i32>(dims));
        }
    }
}

/// (`--lens-flare` / `--anamorphic-lens`) a cell's point source from its brightest block `p0`: the block's
/// brightest pixel, kept only if no pixel within 5 px is brighter (an equal one only
/// in a cell further along: one cell keeps a flat core), it stands `CAM_FLARE_POINT`
/// over the mean of a ring `CAM_FLARE_RING_PX` round it (a lamp or its globe, not a
/// lit window), or `CAM_FLARE_ORB` x that over a ring twice as wide (a near lamp's
/// globe inside its own glow), or (under `--anamorphic-lens`) exceeds `ANAM_PIXEL_PEAK`
/// with high local peak-to-surround contrast (`ANAM_CONTRAST_MIN`, rejecting flat sunlit
/// concrete/sky while capturing headlights, ruby brake lights, tunnel luminaires, and
/// crisp chrome/glass glints); and it is not on the sun's disc.
fn cam_find_source(p0: vec2<i32>, dims: vec2<i32>) {
    let e = look.key.w * cam_state.gain;
    let di = dims - vec2<i32>(1);
    var best = -1.0;
    var bp = p0;
    for (var k = 0; k < 16; k = k + 1) {
        let q = p0 + vec2<i32>(k % 4, k / 4);
        if (any(q > di)) {
            continue;
        }
        let rgb = max(textureLoad(cam_src, q, 0).rgb, vec3<f32>(0.0));
        let l_raw = select(lk_luma(rgb), cam_anam_luma(rgb), SF_CAM_ANAMORPHIC);
        let l = l_raw * e;
        if (l > best) {
            best = l;
            bp = q;
        }
    }
    if (!(best > select(0.0, ANAM_PIXEL_PEAK, SF_CAM_ANAMORPHIC))) {
        return;
    }
    let px = f32(dims.y) / 1080.0;
    // not on the sun's disc (2.5 x its radius).
    let sc = skyu.vp * vec4<f32>(skyu.atmo.xyz, 0.0);
    if (sc.w > 1e-6) {
        let sp = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5) * vec2<f32>(dims);
        let r = 2.5 * 0.0046548 / max(skyu.cluster.z, 1e-4) * 0.5 * f32(dims.y);
        if (length(vec2<f32>(bp) + 0.5 - sp) < r) {
            return;
        }
    }
    // a point: its ring's mean well under it (or, a globe in its glow, the wider ring's well
    // under that). Skip out-of-frame ring samples instead of clamping them onto a border-edge
    // luminaire core (e.g. streetlamps near the top edge of the frame).
    var ring = 0.0;
    var ring_n = 0.0;
    var ring2 = 0.0;
    var ring2_n = 0.0;
    for (var k = 0; k < 16; k = k + 1) {
        let a = f32(k) * 0.3926991;
        let dir = vec2<f32>(cos(a), sin(a)) * CAM_FLARE_RING_PX * px;
        let p1 = bp + vec2<i32>(round(dir));
        if (all(p1 >= vec2<i32>(0)) && all(p1 <= di)) {
            ring = ring + lk_luma(max(textureLoad(cam_src, p1, 0).rgb, vec3<f32>(0.0)));
            ring_n = ring_n + 1.0;
        }
        let p2 = bp + vec2<i32>(round(2.0 * dir));
        if (all(p2 >= vec2<i32>(0)) && all(p2 <= di)) {
            ring2 = ring2 + lk_luma(max(textureLoad(cam_src, p2, 0).rgb, vec3<f32>(0.0)));
            ring2_n = ring2_n + 1.0;
        }
    }
    let ring_m = ring * e / max(ring_n, 1.0);
    let ring2_m = ring2 * e / max(ring2_n, 1.0);
    let anam_surr = min(ring_m, ring2_m);
    let std_point = (best >= CAM_FLARE_POINT * ring_m) || (best >= CAM_FLARE_ORB * CAM_FLARE_POINT * ring2_m);
    let anam_contrast = best / max(anam_surr, 0.35);
    let anam_point = SF_CAM_ANAMORPHIC && (anam_contrast >= ANAM_CONTRAST_MIN);
    if (!std_point && !anam_point) {
        return;
    }
    let cell = vec2<i32>(i32(CAM_CELL_PX));
    let bc = bp / cell;
    let bci = bc.y * dims.x + bc.x;
    var flux = 0.0;
// sf:ANAMORPHIC_FLARE+
    var centre_weight = 0.0;
    var moment = vec2<f32>(0.0);
// sf:ANAMORPHIC_FLARE-
    var anam_cw = 0.0;
    var anam_moment = vec2<f32>(0.0);
// sf:end
    var col = vec3<f32>(0.0);
    for (var k = 0; k < 121; k = k + 1) {
        let q = bp + vec2<i32>(k % 11 - 5, k / 11 - 5);
        if (any(q < vec2<i32>(0)) || any(q > di)) {
            continue;
        }
        let c = max(textureLoad(cam_src, q, 0).rgb, vec3<f32>(0.0)) * e;
        let l = select(lk_luma(c), cam_anam_luma(c), SF_CAM_ANAMORPHIC);
        if (!(l == l)) {
            continue;
        }
        let qc = q / cell;
        if (l > best || (l == best && qc.y * dims.x + qc.x < bci)) {
            return;
        }
        let over = max(l - CAM_FLARE_FLUX_FLOOR, 0.0);
        flux = flux + over;
// sf:ANAMORPHIC_FLARE+
        // Track the centre of the exposed lamp or specular glint at
        // subpixel precision. Limit influence from adjacent sources.
        let offset = vec2<f32>(q - bp);
        let weight = over / (1.0 + 0.16 * dot(offset, offset));
        moment += offset * weight;
        centre_weight += weight;
// sf:ANAMORPHIC_FLARE-
        if (SF_CAM_ANAMORPHIC) {
            let offset_a = vec2<f32>(q - bp);
            let weight_a = over / (1.0 + 0.16 * dot(offset_a, offset_a));
            anam_moment = anam_moment + offset_a * weight_a;
            anam_cw = anam_cw + weight_a;
        }
// sf:end
        col = col + c * (over / max(l, 1e-6));
    }
    if (!(flux > 0.0)) {
        return;
    }
// sf:ANAMORPHIC_FLARE+
    // A broad highlight across a ripple can have several nearby maxima.
    // Reserve long streaks for compact sources. The peak-normalized area
    // comes from the same HDR samples, so no second gather is needed.
    let area = flux / max(best - CAM_FLARE_FLUX_FLOOR, 1e-5);
    let spread = smoothstep(7.0, 50.0, area);
    let day = smoothstep(-0.06, 0.20, look.sun.y);
    // Sun glitter lights up both rings around a peak, unlike a
    // point light. Under `--anamorphic-lens`, preserve high-contrast compact glints
    // off car chrome/glass while still suppressing broad low-contrast glare patches.
    let surround = min(ring, ring2) * (e / 16.0);
    let isolated = 1.0 - smoothstep(0.28, 1.0, surround);
    let day_keep = select(0.33 * isolated, mix(0.33 * isolated, 1.0, smoothstep(ANAM_CONTRAST_MIN, ANAM_CONTRAST_MIN * 2.4, anam_contrast)), SF_CAM_ANAMORPHIC);
    flux *= mix(1.0, day_keep, day) * (1.0 - 0.86 * spread);
    if (flux <= 0.0) { return; }
// sf:ANAMORPHIC_FLARE-
    if (SF_CAM_ANAMORPHIC) {
        // Gate broad flat bright patches (e.g. sunlit facades, sky edges) by peak-normalized
        // area and local peak-to-surround contrast so only compact point emitters & crisp glints streak.
        let area_a = flux / max(best - CAM_FLARE_FLUX_FLOOR, 1e-5);
        let spread_a = smoothstep(14.0, 58.0, area_a);
        let contrast_k = smoothstep(ANAM_CONTRAST_MIN * 0.85, ANAM_CONTRAST_MIN * 1.9, anam_contrast);
        flux = flux * (1.0 - 0.85 * spread_a) * mix(0.35, 1.0, contrast_k);
        if (flux <= 0.0) {
            return;
        }
    }
// sf:end
    let fc = select(flux, CAM_FLARE_FLUX_CAP * (1.0 + log(flux / CAM_FLARE_FLUX_CAP)), flux > CAM_FLARE_FLUX_CAP);
    let a = CAM_FLARE_SPIKE.x * fc;
    if (a < 2.0 * CAM_FLARE_SPIKE.w) {
        return;
    }
    // drawn out to where the longest (red) spike falls under `CAM_FLARE_SPIKE.w`; a source
    // whose spikes would be shorter than the floor draws none.
    let len0 = CAM_FLARE_SPIKE.z * (pow(a / CAM_FLARE_SPIKE.w, 1.0 / CAM_FLARE_SPIKE.y) - 1.0) * CAM_FLARE_DISPERSION.x;
    let min_px = select(CAM_FLARE_SPIKE_MIN_PX, ANAM_SPIKE_MIN_PX, SF_CAM_ANAMORPHIC);
    if (len0 < min_px) {
        return;
    }
    let len = min(len0, CAM_FLARE_SPIKE_MAX_PX) * px;
    var centre = vec2<f32>(bp) + 0.5;
// sf:ANAMORPHIC_FLARE+
    centre += moment / max(centre_weight, 1e-6);
// sf:ANAMORPHIC_FLARE-
    if (SF_CAM_ANAMORPHIC) {
        centre = centre + anam_moment / max(anam_cw, 1e-6);
    }
// sf:end
    let col_den = select(lk_luma(col), cam_anam_luma(col), SF_CAM_ANAMORPHIC);
    cam_star_push(vec4<f32>(centre, a, len), vec4<f32>(col / max(col_den, 1e-6), 0.0));
}

var<workgroup> wa_cum: array<f32, CAM_HIST_BINS>;
// the plain histogram's prefix sum.
var<workgroup> wa_cum2: array<f32, CAM_HIST_BINS>;
var<workgroup> wa_num: array<f32, CAM_HIST_BINS>;
var<workgroup> wa_den: array<f32, CAM_HIST_BINS>;
var<workgroup> wa_sun: array<f32, 64>;
// the focus's taps: (dioptres, 1 if the frame carried a distance there).
var<workgroup> wa_af: array<vec2<f32>, 64>;
// the frame's range: the log luminance (exposed by the hour's exposure) at its dark
// end (`CAM_RANGE_SHARE.x` of the metered weight), its bright end (`CAM_RANGE_SHARE.y`
// of the whole frame), its brightest sources (`CAM_TOP_SHARE`), and its 99.98% peak (`GLARE_PEAK_SHARE`).
var<workgroup> wa_range: array<f32, 4>;

// Match eo_sky::night::exposure_nightness. The hour already exposes
// a lit grey card. Allow the meter to stop down for brighter subjects.
fn cam_calibrated_correction(ev: f32, sun_y: f32, manual: bool) -> f32 {
    if (manual || ev <= 0.) { return ev; }
    let altitude = degrees(asin(clamp(sun_y, -1., 1.)));
    return ev * smoothstep(-9., -3., altitude);
}

// The night rule's share: 0 with the sun less than 2 deg under the horizon, 1 from 6 deg.
// A bounded automatic lift in stops. Match the meter's slope at zero,
// retain some response in dim rooms and approach one stop in deep dark.
fn cam_adapted_correction(ev: f32, sun_y: f32, manual: bool) -> f32 {
    if (manual || ev <= 0. || sun_y >= sin(radians(-3.))) { return ev; }
    let lift = 1. - exp(-ev);
    return lift + cam_calibrated_correction(ev - lift, sun_y, false);
}

fn cam_night_share() -> f32 {
    return smoothstep(2.0, 6.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))));
}

// The exposure correction `corr` held to `CAM_NIGHT_HOLD_*` by the frame's blocks of the last
// meter pass (their light before the gain, so nothing feeds back). Night_hold_tests.rs mirrors it.
fn cam_night_hold(corr: f32) -> f32 {
    var total = 0.0;
    for (var b = 0u; b < 64u; b = b + 1u) {
        total = total + f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 69u + b]));
    }
    if (total <= 64.0) {
        return corr;
    }
    var at = vec4<f32>(CAM_HIST_HI);
    var under = 0.0;
    for (var b = 0u; b < 64u; b = b + 1u) {
        let v = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 69u + b]));
        for (var k = 0u; k < 4u; k = k + 1u) {
            let want = CAM_NIGHT_HOLD_AT[k] * total;
            if (under < want && under + v >= want) {
                at[k] = CAM_HIST_LO + (f32(b) + (want - under) / max(v, 1.0)) * CAM_ROOM_MED_BIN_EV;
            }
        }
        under = under + v;
    }
    let cap = CAM_NIGHT_HOLD_X - at;
    let lit = min(cap.y, min(cap.z, cap.w));
    return max(min(corr, min(cap.x, lit)), min(CAM_NIGHT_HOLD_FLOOR_X - at.x, lit));
}

// sf:HYPER_TONEMAP+
// --exposure-rolloff. Protect broad highlights measured by the unweighted
// 99th percentile, leaving isolated glints out of the exposure decision.
// Unit scene white is 2.47 stops above an 18% card. Spend at most one
// additional stop on it, with zero slope at the knee and no gain in shade.
fn cam_white_cut(log_white: f32, correction: f32) -> f32 {
    let excess = max(log_white + correction, 0.0);
    return excess * excess / (1.0 + excess * excess);
}
// sf:end

@compute @workgroup_size(128)
fn cam_adapt(@builtin(local_invocation_index) li: u32) {
    let i = li;
    let v = f32(atomicLoad(&cam_hist[i]));
    let v2 = f32(atomicLoad(&cam_hist[CAM_HIST_BINS + i]));
    wa_cum[i] = v;
    wa_cum2[i] = v2;
    workgroupBarrier();
    // the inclusive prefix sums (Hillis and Steele).
    for (var off = 1u; off < CAM_HIST_BINS; off = off * 2u) {
        var t = 0.0;
        var t2 = 0.0;
        if (i >= off) {
            t = wa_cum[i - off];
            t2 = wa_cum2[i - off];
        }
        workgroupBarrier();
        wa_cum[i] = wa_cum[i] + t;
        wa_cum2[i] = wa_cum2[i] + t2;
        workgroupBarrier();
    }
    let total = wa_cum[CAM_HIST_BINS - 1u];
    let total2 = wa_cum2[CAM_HIST_BINS - 1u];
    // this bin's part of the window [lo, hi] of the metered weight.
    let lo = cine.cam1.x * total;
    let hi = cine.cam1.y * total;
    let a = wa_cum[i] - v;
    let inw = max(min(wa_cum[i], hi) - max(a, lo), 0.0);
    let centre = CAM_HIST_LO + (f32(i) + 0.5) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
    wa_num[i] = inw * centre;
    wa_den[i] = inw;
    if (SF_ONE_CAMERA) {
        // (`--one-camera`) a reflected-light meter's reading: the arithmetic mean of the exposed
        // luminance over the whole frame, by the meter's weights (ISO 2720: L the average luminance).
        wa_num[i] = v * exp2(centre);
        wa_den[i] = v;
    }
    // the range's ends: the bin the cumulative weight crosses each share in (interpolated in it).
    if (i == 0u) {
        wa_range[0] = CAM_HIST_LO;
        wa_range[1] = CAM_HIST_HI;
        wa_range[2] = CAM_HIST_HI;
        wa_range[3] = CAM_HIST_HI;
    }
    workgroupBarrier();
    let bw = (CAM_HIST_HI - CAM_HIST_LO) / f32(CAM_HIST_BINS);
    let edge = CAM_HIST_LO + f32(i) * bw;
    let q0 = CAM_RANGE_SHARE.x * total;
    if (v > 0.0 && a < q0 && wa_cum[i] >= q0) {
        wa_range[0] = edge + bw * clamp((q0 - a) / v, 0.0, 1.0);
    }
    let a2 = wa_cum2[i] - v2;
    for (var e = 1u; e < 4u; e = e + 1u) {
        let share = select(select(CAM_RANGE_SHARE.y, CAM_TOP_SHARE, e == 2u), GLARE_PEAK_SHARE, e == 3u);
        let q = share * total2;
        if (v2 > 0.0 && a2 < q && wa_cum2[i] >= q) {
            wa_range[e] = edge + bw * clamp((q - a2) / v2, 0.0, 1.0);
        }
    }
    // the sun's disc: 64 taps over 1.2 x its radius (the first 64 threads).
    if (i < 64u) {
        var e = 0.0;
        let sc = skyu.vp * vec4<f32>(skyu.atmo.xyz, 0.0);
        if (sc.w > 1e-6) {
            let suv = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
            let dims = vec2<f32>(textureDimensions(cam_src));
            // the disc's radius (0.2667 deg) in pixels of the frame's height.
            let r = 1.2 * 0.0046548 / max(skyu.cluster.z, 1e-4) * 0.5 * dims.y;
            let ga = f32(i) * 2.3999632;
            let o = vec2<f32>(cos(ga), sin(ga)) * r * sqrt((f32(i) + 0.5) / 64.0);
            let q = suv * dims + o;
            if (all(q >= vec2<f32>(0.0)) && all(q < dims)) {
                e = lk_luma(max(textureSampleLevel(cam_src, cam_lin, q / dims, 0.0).rgb, vec3<f32>(0.0))) * look.key.w;
            }
        }
        wa_sun[i] = select(0.0, e, e == e);
    } else {
        // the focus: an 8 x 8 grid over the frame's middle (a third across, 30 % down), each
        // tap's distance from the resolve's alpha (2 + metres; the sky 65504: 0 dioptres).
        let j = i - 64u;
        let dims = vec2<f32>(textureDimensions(cam_src));
        let uv = vec2<f32>(0.333 + 0.333 * (f32(j % 8u) + 0.5) / 8.0, 0.35 + 0.3 * (f32(j / 8u) + 0.5) / 8.0);
        let a = textureLoad(cam_src, vec2<i32>(uv * dims), 0).a;
        var t = vec2<f32>(0.0);
        if (a >= 2.0) {
            t = vec2<f32>(select(1.0 / max(a - 2.0, 0.3), 0.0, a > 60000.0), 1.0);
        }
        wa_af[j] = t;
    }
    workgroupBarrier();
    for (var s = CAM_HIST_BINS / 2u; s > 0u; s = s / 2u) {
        if (i < s) {
            wa_num[i] = wa_num[i] + wa_num[i + s];
            wa_den[i] = wa_den[i] + wa_den[i + s];
            if (i < 32u && s <= 32u) {
                wa_sun[i] = wa_sun[i] + wa_sun[i + s];
                wa_af[i] = wa_af[i] + wa_af[i + s];
            }
        }
        workgroupBarrier();
    }
    if (i == 0u) {
        let ev_hour = log2(max(look.key.w, 1e-12));
        // (`--night-exposure`) the night rule's share: all of it from 6 deg under the horizon, none
        // from 2. An indoor meter's window keeps the indoor rule.
        let night_w = CAM_NIGHT_EXPOSURE * smoothstep(2.0, 6.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))))
            * smoothstep(0.35, 0.55, cine.cam1.x);
        let v2 = cine.cam9.y > 0.5;
        // (`--auto-exposure-v2`) tunnel-bore awareness (`cine.cam9.x` in 0..1) grants extra
        // stop-down headroom when exiting a tunnel into bright sunlight.
        var cut_limit = cine.cam1.w + select(0.0, 3.0 * clamp(cine.cam9.x, 0.0, 1.0), v2);
        // (`--one-camera`) a camera's exposure is not held near the hour's: the look's lift and cut
        // limits are off (a numeric guard of `ONE_CAM_RANGE_EV` either way stays).
        var lift_limit = cine.cam0.z;
        if (SF_ONE_CAMERA) {
            cut_limit = ONE_CAM_RANGE_EV;
            lift_limit = ONE_CAM_RANGE_EV;
        }
        // A prior from the bore can exceed the outdoor exposure by more stops than the
        // ordinary meter is allowed to cut. Only measured daylight can use that reach.
        let portal_ev = select(0.0, min(skyu.bloom_w2.x + 1.0, 0.0), SF_CAM_SUNLIT);
        let history_limit = max(cut_limit, cine.cam1.w - portal_ev);
        var meter_limit = cut_limit;
        var st = cam_state;
        // (`--room-exposure`) 0..1: a sun patch in the room, for the print's toe
        var room_sun = 0.0;
        var corr = 0.0;
        var outdoor_t = 0.0;
        var held_t = 0.0; // (`--sunlit-meter`) what the hold takes off the correction
        if (wa_den[0] > 0.5) {
            var mean = wa_num[0] / wa_den[0];
            // (`--one-camera`) the average put at middle grey: no key offset, no sunlit hold.
            var comp = cine.cam1.z;
            if (SF_ONE_CAMERA) {
                mean = log2(max(mean, 1e-12));
                comp = 0.0;
            }
            st.mean = mean;
            let raw0 = log2(0.18) + comp - mean;
            var raw = raw0;
            if (SF_CAM_SUNLIT && !SF_ONE_CAMERA) {
                // (`--sunlit-meter`) by day, never brighter than the sunlit surfaces call for,
                // as far as the frame's surfaces are sunlit.
                let tot = f32(atomicLoad(&cam_hist[CAM_SUNLIT_SLOT]));
                let sw = f32(atomicLoad(&cam_hist[CAM_SUNLIT_SLOT + 1u]));
                if (tot > 32.0 * CAM_SUNLIT_W && sw > 0.5) {
                    // Return the outdoor-referenced sum to the histogram's units before
                    // constraining the gain. The global meter already cancels part of the lift.
                    let mean_sun = log2(0.18) + CAM_SUNLIT_EV.x + f32(atomicLoad(&cam_hist[CAM_SUNLIT_SLOT + 2u])) / (sw * CAM_SUNLIT_EV_SCALE) - portal_ev;
// sf:HYPER_TONEMAP+
                    // Highlight protection on predominantly sunlit streets without local bilateral lifting:
                    // keeps bright sunlit limestone facades from clipping while letting shaded alleys breathe.
                    let h_ov = smoothstep(0.25, 0.85, clamp(look.wx.x, 0.0, 1.0));
                    let hold = smoothstep(0.28, 0.62, sw / tot) * clamp(cine.cam8.z, 0.0, 1.0) * 0.74 * (1.0 - 0.85 * h_ov);
// sf:PHOTOREAL&!HYPER_TONEMAP+
                    // (`--photoreal`) its 0.78 hold takes precedence over `--photo-tonemap`'s shade/wet terms.
                    let hold = smoothstep(CAM_SUNLIT_SHARE.x, CAM_SUNLIT_SHARE.y, sw / tot) * clamp(cine.cam8.z, 0.0, 1.0) * 0.78;
// sf:PHOTOREAL|HYPER_TONEMAP-
                    var share_lo = CAM_SUNLIT_SHARE.x;
                    var share_hi = CAM_SUNLIT_SHARE.y;
                    if (SF_PHOTO_TONEMAP) {
                        // In shade-dominated close-ups where sunlit curbs/asphalt occupy only a
                        // small upper strip, let the camera expose naturally for the shaded subject
                        // so sunlit edges shine cleanly instead of being squashed to mid-grey.
                        let pw = clamp(cine.grade.w, 0.0, 1.0);
                        share_lo = mix(share_lo, 0.34, pw);
                        share_hi = mix(share_hi, 0.60, pw);
                    }
                    var hold = smoothstep(share_lo, share_hi, sw / tot) * clamp(cine.cam8.z, 0.0, 1.0);
                    if (SF_PHOTO_TONEMAP) {
                        hold = hold * (1.0 - smoothstep(0.25, 0.85, clamp(look.wx.x, 0.0, 1.0)));
                    }
// sf:end
                    let sun_corr = log2(0.18) + cine.cam1.z - mean_sun;
                    raw = mix(raw, min(raw, sun_corr), hold);
                    // Track the ordinary hold separately before the opening
                    // changes the target. Its history survives the handoff.
                    outdoor_t = max(clamp(raw0, -cut_limit, cine.cam0.z) - clamp(raw, -cut_limit, cine.cam0.z), 0.);
                    if (portal_ev < 0.0) {
                        // A distant opening occupies far less of the frame than an outdoor
                        // street. Ignore isolated bright points (<1/128 of surface weight)
                        // and reach the daylight constraint at 1/32, fading in over one EV.
                        let opening = smoothstep(1.0 / 128.0, 1.0 / 32.0, sw / tot);
                        let weight = opening * smoothstep(0.0, 1.0, -portal_ev) * clamp(cine.cam8.z, 0.0, 1.0);
                        let metered = clamp(raw, -cut_limit, cine.cam0.z);
                        meter_limit = history_limit;
                        raw = mix(metered, min(metered, max(-meter_limit, sun_corr)), weight);
                    }
                }
            }
            corr = clamp(raw, -meter_limit, lift_limit);
// sf:HYPER_TONEMAP+
            if ((SF_SCENE_TONEMAP || transport_enabled(16u)) && !SF_ONE_CAMERA && total2 > 0.0) {
                // Share one exposure decision across the world and the sky.
                // At night let bright windows roll off without burying the street.
                var cut_ev = cam_white_cut(wa_range[1], corr);
                if (SF_SCENE_TONEMAP) {
                    // Keep the extra daylight cut below a stop in backlit streets.
                    cut_ev *= mix(0.125, 0.85, smoothstep(-0.15, 0.04, look.sun.y));
                }
                corr = max(-meter_limit, corr - cut_ev);
            }
// sf:end
            held_t = max(clamp(raw0, -cut_limit, lift_limit) - corr, 0.0);
            // (`--true-sunset`, `more2.w`) dusk is let be dusk: of the falling light (about 0.85 EV
            // a degree from the sun 4 deg up) the meter gives back a third, never more than
            // `cam10.z` stops (0.7; lab toggle `dusk_cap_centi`), and none where lamps carry the
            // frame: by a lit street (`fog2.w`), or with the sun 4 to 6 deg under.
            let sun_deg = degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0)));
            let back = min(clamp((4.0 - sun_deg) * 0.85, 0.0, 5.5) / 3.0, cine.cam10.z);
            corr = corr - skyu.more2.w * back * (1.0 - clamp(skyu.fog2.w, 0.0, 1.0)) * smoothstep(-6.0, -4.0, sun_deg)
                * (1.0 - clamp(cine.cam10.x, 0.0, 1.0));
            // (`--room-exposure`, `cam11.x`) out of doors by day in deep shade the hour's sunlit
            // exposure held the meter's lift to 2.5 to 3 stops and a porch stood black
            if (cine.cam11.x > 0.0 && total > 0.5) {
                var p90 = CAM_HIST_HI;
                for (var b = 0u; b < CAM_HIST_BINS; b = b + 1u) {
                    if (wa_cum[b] >= 0.9 * total) {
                        p90 = CAM_HIST_LO + (f32(b) + 0.5) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
                        break;
                    }
                }
                let shade = (1.0 - smoothstep(CAM_SHADE_P90.x, CAM_SHADE_P90.y, p90))
                    * smoothstep(0.03, 0.10, skyu.atmo.y) * (1.0 - clamp(cine.cam10.x, 0.0, 1.0));
                let lifted = clamp(CAM_SHADE_KEY.x + CAM_SHADE_KEY.y * mean, 0.0, CAM_SHADE_MOST_EV);
                corr = mix(corr, max(corr, lifted), shade);
                lift_limit = mix(lift_limit, max(lift_limit, lifted), shade);
            }
            if (night_w > 0.0 && !SF_ONE_CAMERA && total > 0.5) {
                // (`--night-exposure`) as a night cinematographer exposes, for the lamplit street: the
                // mean of the metered weight's 20th to 80th percentile (lit windows, lamps and signs lie
                // over it and do not count; black stops counting at `CAM_NIGHT_FLOOR_EV`), most of the
                // scene's own darkness kept, and less from high over the city, whose lights keep colour.
                var num = 0.0;
                var den = 0.0;
                var below = 0.0;
                for (var b = 0u; b < CAM_HIST_BINS; b = b + 1u) {
                    let cum = wa_cum[b];
                    let part = max(min(cum, CAM_NIGHT_WINDOW.y * total) - max(below, CAM_NIGHT_WINDOW.x * total), 0.0);
                    let at = CAM_HIST_LO + (f32(b) + 0.5) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
                    num = num + part * max(at, CAM_NIGHT_FLOOR_EV);
                    den = den + part;
                    below = cum;
                }
                if (den > 0.5) {
                    let high = smoothstep(60.0, 200.0, skyu.eye.y);
                    var night = clamp(CAM_NIGHT_KEY.x + CAM_NIGHT_KEY.y * (num / den) - CAM_NIGHT_HIGH_EV * high, -2.5, CAM_NIGHT_LIFT_EV);
                    // by a lit street the camera reads the ground the lamps light, not the sky and
                    // the dark walls; a median, so a passing car does not move it
                    var on_ground = 0.0;
                    for (var b = 0u; b < 64u; b = b + 1u) {
                        on_ground = on_ground + f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 165u + b]));
                    }
                    var under = 0.0;
                    for (var b = 0u; b < 64u; b = b + 1u) {
                        let v = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 165u + b]));
                        if (on_ground > 64.0 && under + v >= 0.5 * on_ground) {
                            let ground = CAM_HIST_LO + (f32(b) + (0.5 * on_ground - under) / max(v, 1.0)) * CAM_ROOM_MED_BIN_EV;
                            night = mix(night, clamp(CAM_NIGHT_GROUND_X - ground, -4.0, CAM_NIGHT_LIFT_EV), clamp(skyu.fog2.w, 0.0, 1.0));
                            break;
                        }
                        under = under + v;
                    }
                    corr = mix(corr, night, night_w);
                    lift_limit = mix(lift_limit, max(lift_limit, CAM_NIGHT_LIFT_EV), night_w);
                }
            }
        }
        // no night answer above burns the picture, with or without `--night-exposure`
        let hold_w = cam_night_share();
        if (hold_w > 0.0 && total > 0.5) {
            // the night camera's long exposure, which the display took after the meter, is now
            // the meter's own, so it is held with the rest (hyper_tonemap.wgsl takes none)
            let long_ev = (2.7 - 1.9 * skyu.fog2.w) * skyu.fog2.z * sky_dark_weight(skyu.atmo.y)
                * (1.0 - clamp(skyu.fog2.w, 0.0, 1.0) * CAM_NIGHT_EXPOSURE);
            let held = cam_night_hold(corr + long_ev);
            corr = mix(corr, held, hold_w);
            lift_limit = mix(lift_limit, max(lift_limit, held), hold_w);
        }
        // (`--room-exposure`) for an eye in a room, by its share: the mean of the room's own
        // surfaces (the metered weight's 20th to 80th percentile of what lies under 2.5 EV over
        // the median: the window, sun patches and lamps do not count) is put 2.5 stops (a room
        // of 2 cd/m2) to 1.5 stops (12 cd/m2 and up) under 1 on the room's curve, and the balance
        // takes a fifth of a mild cast of its mid-tones to three fifths of a strong one.
        let share_now = clamp(cine.cam10.x, 0.0, 1.0);
        if (share_now > 0.0 && total > 0.5) {
            // the median of the frame's blocks, every one counting once
            let blocks = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 4u]));
            var below = 0.0;
            var median = CAM_HIST_HI;
            for (var b = 0u; b < 64u; b = b + 1u) {
                let v = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 69u + b]));
                if (blocks > 0.5 && below + v >= 0.5 * blocks) {
                    median = CAM_HIST_LO + (f32(b) + (0.5 * blocks - below) / max(v, 1.0)) * CAM_ROOM_MED_BIN_EV;
                    break;
                }
                below = below + v;
            }
            if (blocks > 0.5 && median < CAM_HIST_HI) {
                // direct sun in the room: a photographer closes, so the patch keeps its pattern
                var sunlit = 0.0;
                let over = (median + CAM_ROOM_SUN_OVER_EV - CAM_HIST_LO) / CAM_ROOM_SUN_BIN_EV;
                for (var b = 0u; b < 32u; b = b + 1u) {
                    sunlit = sunlit + f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 5u + b])) * clamp(f32(b) + 1.0 - over, 0.0, 1.0);
                }
                let share = sunlit / max(f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 4u])), 1.0);
                let patch_w = smoothstep(CAM_ROOM_SUN_SHARE.x, CAM_ROOM_SUN_SHARE.y, share) * smoothstep(0.0, 0.05, skyu.atmo.y);
                room_sun = patch_w;
                // the median is printed at the target on the room's curve (with a sun patch the
                // toe is eased): a room is as bright in the picture as its kind is printed,
                // whatever its light
                let day = smoothstep(-6.0, 0.0, degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))));
// sf:AGX+
                // Anchor the block median directly in linear light. 18% grey
                // by day, fading to the AgX inverse of the night print level.
                let lo = mix(log2(.104), log2(.18), day);
// sf:AGX-
                let want = mix(CAM_ROOM_PRINT_NIGHT, CAM_ROOM_PRINT_DAY, day);
                let toe = mix(0.27, 0.17, patch_w);
                var lo = -12.0;
                var hi = 6.0;
                for (var k = 0; k < 24; k = k + 1) {
                    let at = 0.5 * (lo + hi);
                    if (cam_room_curve(exp2(at), toe) < want) {
                        lo = at;
                    } else {
                        hi = at;
                    }
                }
// sf:end
                var room_ev = clamp(lo - median, -4.0, CAM_ROOM_MOST_EV);
                // (lab toggle `room_ev_centi`, `cam10.y`: a shot's EV100 held by hand; the gain
                // that gives it, from the hour's exposure, ISO 2720's K = 12.5)
                if (cine.cam10.y > 0.0) {
                    room_ev = log2(0.18 * CAM_CD_PER_UNIT / max(look.key.w, 1e-12) * 100.0 / 12.5) - cine.cam10.y;
                }
                corr = mix(corr, room_ev, share_now);
                lift_limit = mix(lift_limit, max(lift_limit, CAM_ROOM_MOST_EV), share_now);
            }
            let rn = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 3u]));
            if (!SF_CAM_WB && rn > 8.0 * CAM_ROOM_SCALE) {
                let cast_rgb = vec3<f32>(f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT])), f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 1u])), f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 2u]))) / rn;
                let cast_ev = log2(max(cast_rgb.r, 1e-4) / max(cast_rgb.b, 1e-4));
                let degree = mix(CAM_ROOM_WB_DEGREE.x, CAM_ROOM_WB_DEGREE.y, smoothstep(CAM_ROOM_WB_CAST.x, CAM_ROOM_WB_CAST.y, cast_ev));
                var g = clamp(pow(1.0 / max(cast_rgb, vec3<f32>(1e-4)), vec3<f32>(degree)), vec3<f32>(CAM_ROOM_WB_LIMIT.x), vec3<f32>(CAM_ROOM_WB_LIMIT.y));
                g = g / max(lk_luma(g), 1e-4);
                var k = 1.0;
                if (st.wb_ok > 0.5 && st.init > 0.5 && skyu.taa.y >= 0.5 && cine.cam11.w < 0.5) {
                    k = 1.0 - exp(-clamp(skyu.taa.w, 1.0 / 240.0, 0.25) * CAM_ADAPT_RATE);
                }
                st.wb_r = mix(select(1.0, st.wb_r, st.wb_ok > 0.5), g.r, k);
                st.wb_g = mix(select(1.0, st.wb_g, st.wb_ok > 0.5), g.g, k);
                st.wb_b = mix(select(1.0, st.wb_b, st.wb_ok > 0.5), g.b, k);
                st.wb_ok = 1.0;
            }
        } else if (!SF_CAM_WB) {
            st.wb_ok = 0.0;
        }
        // (`--room-exposure`, `cam10.w`) looking in at a door the meter moves toward the light in
        // the middle of the frame, the room's, as an operator opens up on the way in: by the
        // middle's median under the frame's, at most `cam11.x` stops, never down.
        let door_w = clamp(cine.cam10.w, 0.0, 1.0);
        if (door_w > 0.0 && total > 0.5) {
            var whole = CAM_HIST_HI;
            for (var b = 0u; b < CAM_HIST_BINS; b = b + 1u) {
                if (wa_cum[b] >= 0.5 * total) {
                    whole = CAM_HIST_LO + (f32(b) + 0.5) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
                    break;
                }
            }
            var mid_n = 0.0;
            for (var b = 0u; b < 32u; b = b + 1u) {
                mid_n = mid_n + f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 37u + b]));
            }
            var below = 0.0;
            var middle = whole;
            for (var b = 0u; b < 32u; b = b + 1u) {
                let v = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 37u + b]));
                if (mid_n > 0.5 && below + v >= 0.5 * mid_n) {
                    middle = CAM_HIST_LO + (f32(b) + (0.5 * mid_n - below) / max(v, 1.0)) * CAM_ROOM_SUN_BIN_EV;
                    break;
                }
                below = below + v;
            }
            // never past what the lit side can take: the metered weight's top 2 % stays at
            // `CAM_DOOR_CEIL` (log2 of the curve's input, where the picture reads 0.9), so sunlit
            // paint beside the door keeps its texture until the eye is under the lintel
            var lit = CAM_HIST_HI;
            for (var b = 0u; b < CAM_HIST_BINS; b = b + 1u) {
                if (wa_cum[b] >= 0.98 * total) {
                    lit = CAM_HIST_LO + (f32(b) + 1.0) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
                    break;
                }
            }
            let open_ev = min(clamp(whole - middle, 0.0, cine.cam11.x), max(CAM_DOOR_CEIL - lit - corr, 0.0)) * door_w;
            corr = corr + open_ev;
            lift_limit = lift_limit + open_ev;
        }
        if (CAM_CALIBRATED_NIGHT && SF_NIGHT_PHOTOMETRY && look.fog.z > 0.) {
            // Apply once, after both the room and the entrance have metered.
            let manual = share_now > 0. && cine.cam10.y > 0.;
            if (CAM_NIGHT_ADAPTATION) {
                corr = cam_adapted_correction(corr, skyu.atmo.y, manual);
            } else {
                corr = cam_calibrated_correction(corr, skyu.atmo.y, manual);
            }
        }
        let target_ev = ev_hour + corr;
        // a cut (no history), the first frame, or a far jump snaps; else converge.
        // (`cam11.w`: the CPU saw the eye jump or turn right round in a room)
        let jumped = cine.cam11.w > 1.5 || (cine.cam11.w > 0.5 && (cine.cam10.x > 0.0 || st.room_prev > 0.0));
        let cut = skyu.taa.y < 0.5 || st.init < 0.5 || jumped || !(abs(st.ev - target_ev) < 12.0);
        var ev = target_ev;
        if (!cut) {
            let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
            if (v2) {
                let diff = target_ev - st.ev;
                if (abs(diff) <= CAM_ADAPT_DEADBAND_EV) {
                    ev = st.ev;
                } else {
                    let eff = diff - sign(diff) * CAM_ADAPT_DEADBAND_EV;
                    var rate = select(CAM_ADAPT_RATE_FALL, CAM_ADAPT_RATE_RISE, diff > 0.0);
// sf:HYPER_TONEMAP+
                    rate = select(CAM_ADAPT_RATE_FALL * 1.25, CAM_ADAPT_RATE_RISE * 1.40, diff > 0.0);
// sf:end
                    // (`--night-exposure`) about a second either way: a passing car does not pump it
                    rate = mix(rate, CAM_NIGHT_RATE, night_w);
                    rate = mix(rate, CAM_DOOR_RATE, door_w);
                    rate = mix(rate, CAM_ROOM_RATE, share_now);
                    ev = st.ev + eff * (1.0 - exp(-dt * rate));
                }
            } else {
                ev = st.ev + (target_ev - st.ev) * (1.0 - exp(-dt * mix(mix(CAM_ADAPT_RATE, CAM_NIGHT_RATE, night_w), CAM_ROOM_RATE, share_now)));
            }
        }
        let in_cut_room = cine.cam11.x > 0.0 && (share_now > 0.0 || st.room_prev > 0.0);
        var crossing = select(st.crossing, 0.0, cut || !(st.crossing == st.crossing));
        if (cut && (in_cut_room || cine.cam11.w > 1.5)) {
            crossing = -CAM_SETTLE_S;
        }
        if (!cut && crossing >= 0.0 && in_cut_room && cam_crossed_door(st.room_prev, share_now)) {
            crossing = CAM_CROSSING_S;
        }
        // (a held exposure is the exposure at once)
        if (share_now > 0.0 && cine.cam10.y > 0.0) {
            ev = target_ev;
        } else if (!cut && crossing < 0.0) {
            // settling after a cut
            ev = target_ev;
            crossing = min(crossing + clamp(skyu.taa.w, 1.0 / 240.0, 0.25), 0.0);
        } else if (!cut && crossing > 0.0) {
            let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
            let gap = target_ev - st.ev;
            let per_s = select(CAM_CLOSE_EV_S, CAM_OPEN_EV_S, gap > 0.0);
            ev = st.ev + sign(gap) * min(abs(gap), max(per_s * dt, abs(gap) * (1.0 - exp(-dt * 2.5))));
            // Negative time is reserved for cuts, including on the last step.
            crossing = max(0.0, crossing - dt);
        }
        st.crossing = crossing;
        let stayed_inside = share_now > .5 && st.room_prev > .5;
        st.room_prev = share_now;
        // Looking away from the opening releases the target immediately. Keep the
        // previous exposure in range while it converges to that darker scene.
        let prev_gain = select(1.0, max(st.gain, 1e-6), st.init > 0.5 && st.gain > 0.0 && st.gain == st.gain);
        let rel = clamp(ev - ev_hour, -max(history_limit, max(4.0 * night_w, 4.0 * share_now)), lift_limit);
        st.ev = ev_hour + rel;
        st.gain = exp2(rel);
        if (SF_CAM_SUNLIT) {
            // (`--sunlit-meter`) the hold's EV, converging as the exposure does (snapped on a cut).
            var h = held_t;
            var outdoor = outdoor_t;
            if (!cut && st.held == st.held) {
                let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
                let weight = 1.0 - exp(-dt * CAM_ADAPT_RATE);
                h = st.held + (held_t - st.held) * weight;
                outdoor = st.outdoor_held + (outdoor_t - st.outdoor_held) * weight;
            }
            // Retire only the portal history. An exit can still be in shade.
            st.outdoor_held = max(outdoor, 0.);
            st.held = select(max(h, 0.0), 0.0, skyu.bloom_w2.x == -1.0);
        } else {
            st.held = 0.0;
            st.outdoor_held = 0.;
        }
        if (SF_CAM_SHADE_BAL) {
            // (`--shade-balance`) the shade's cast: half the log blue/red difference between the shaded
            // and the sunlit surfaces' light, `CAM_SHADE_BAL_DEGREE` of it taken off (a bluer shade
            // only, by day), converging as the exposure does (snapped on a cut).
            var kt = 0.0;
            let ws = f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 3u]));
            let wl = f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 7u]));
            if (ws > 32.0 * CAM_WB_SCALE && wl > 32.0 * CAM_WB_SCALE) {
                let es = vec3<f32>(f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT])), f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 1u])), f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 2u]))) / ws;
                let el = vec3<f32>(f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 4u])), f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 5u])), f32(atomicLoad(&cam_hist[CAM_SHADE_SLOT + 6u]))) / wl;
                let shade_cast = 0.5 * (log2(max(es.b, 1e-4) / max(es.r, 1e-4)) - log2(max(el.b, 1e-4) / max(el.r, 1e-4)));
                kt = clamp(shade_cast * CAM_SHADE_BAL_DEGREE, 0.0, CAM_SHADE_BAL_LIMIT) * clamp(cine.cam8.w, 0.0, 1.0);
            }
            var k = kt;
            if (!cut && st.shade_k == st.shade_k) {
                let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
                k = st.shade_k + (kt - st.shade_k) * (1.0 - exp(-dt * CAM_ADAPT_RATE));
            }
            st.shade_k = clamp(k, 0.0, CAM_SHADE_BAL_LIMIT);
        } else {
            st.shade_k = 0.0;
        }
        // the local exposure's compression: the range's ends about middle grey once the
        // meter has exposed the frame, brought inside the display's room (`cam3.xy`), each
        // side only as far as it needs and never past `cam0.xy` (the highlights above
        // their knee `cam3.w`); or, when even the frame's brightest sources fall short of
        // `cam4.y`, the highlights expanded over the knee toward it, never past `cam4.x`;
        // converging as the meter does.
        let mid = log2(0.18);
        // (`--sunlit-meter`: the dark end already given back what the hold took, as `cam_local` gives it)
        let lo0 = wa_range[0] + rel - mid;
        let local_held = select(st.held, 0.0, portal_ev < 0.0);
// sf:PHOTOREAL+
        let shade_weight = (1.0 - smoothstep(CAM_SUNLIT_SHADE_EV.x, CAM_SUNLIT_SHADE_EV.y, lo0)) * (0.25 * smoothstep(-4.0, -1.6, lo0));
// sf:PHOTOREAL-
        let shade_weight = 1.0 - smoothstep(CAM_SUNLIT_SHADE_EV.x, CAM_SUNLIT_SHADE_EV.y, lo0);
// sf:end
        // Keep st.lo in the original diagnostic units. Under a raised
        // prior, compress the shadows only if they still exceed display
        // range after the recovery actually applied in cam_local.
        let lo = lo0 + local_held * shade_weight;
        var compress_lo = lo0 + st.outdoor_held * shade_weight;
        if (portal_ev < 0.) {
            // cam_recovery already weights the portal. Fade only the
            // outdoor photo taper back to legacy metering over the last
            // half stop, before PortalMeter retires at two deadbands.
            let taper = smoothstep(2. * CAM_ADAPT_DEADBAND_EV, 0.5, -portal_ev);
            compress_lo = lo0 + cam_recovery(skyu.bloom_w2.x, st.held, st.outdoor_held, lo0,
                select(0., cine.grade.w * taper, SF_PHOTO_TONEMAP));
        }
        let hi = wa_range[1] + rel - mid;
        let top = wa_range[2] + rel - mid;
        let knee = cine.cam3.w;
        var ks = 1.0;
        var kh = 1.0;
        if (total > 0.5 && total2 > 0.5) {
            ks = clamp(cine.cam3.x / max(-compress_lo, 1e-3), cine.cam0.x, 1.0);
            if (hi > cine.cam3.y) {
                kh = clamp((cine.cam3.y - knee) / max(hi - knee, 1e-3), cine.cam0.y, 1.0);
            } else if (top > knee + 0.5 && top < cine.cam4.y) {
                kh = clamp((cine.cam4.y - knee) / (top - knee), 1.0, max(cine.cam4.x, 1.0));
            }
            if (SF_AIR_LENS && !(hi > cine.cam3.y)) {
                // (`--air-lens`) the expansion over the push's own knee (`cam9.z`; by day under the
                // local exposure's, cine_post.rs `CAM_AIR_DAY_PUSH_KNEE_EV`), as `cam_push` takes it.
                let kp = cine.cam9.z;
                kh = 1.0;
                if (top > kp + 0.5 && top < cine.cam4.y) {
                    kh = clamp((cine.cam4.y - kp) / (top - kp), 1.0, max(cine.cam4.x, 1.0));
                }
            } else if (SF_PHOTO_TONEMAP && cine.grade.w > 0.001 && !(hi > cine.cam3.y)) {
                // (`--photo-tonemap`) daytime photographic highlight expansion: gentle over a
                // 0.65 EV knee on sunlit/overcast scenes (protecting clouds & golden highlights),
                // smoothly widening on clear shade-dominated close-ups (`mean_exp < -0.55 EV`)
                // so sunlit curbs and streets shine cleanly while shaded foreground grass stays deep.
                let pw = clamp(cine.grade.w, 0.0, 1.0);
// sf:DAYLIGHT_HIGHLIGHTS-
                let mean_exp = st.mean + rel - mid;
                var shade_dom = 0.0;
                if (mean_exp == mean_exp) {
                    let clear_w = 1.0 - smoothstep(0.25, 0.75, clamp(look.wx.x, 0.0, 1.0));
                    shade_dom = (1.0 - smoothstep(-1.15, -0.55, mean_exp)) * clear_w * pw;
                }
                let kp = mix(knee, mix(0.65, -0.94, shade_dom), pw);
                let top_t = mix(cine.cam4.y, 5.95, shade_dom);
                let max_e = mix(max(cine.cam4.x, 1.0), 2.56, shade_dom);
// sf:DAYLIGHT_HIGHLIGHTS+
                // A shaded frame already has a metered gain. Keep the same
                // shoulder as daylight outside, including the expansion
                // limit and highlight target. cam_push uses this same knee.
                let kp = mix(knee, 0.65, pw);
                let top_t = cine.cam4.y;
                let max_e = max(cine.cam4.x, 1.0);
// sf:end
                kh = 1.0;
                if (top > kp + 0.5 && top < top_t) {
                    kh = clamp((top_t - kp) / (top - kp), 1.0, max_e);
// sf:DAYLIGHT_HIGHLIGHTS+
                    // The percentile moves in histogram steps. Fade in over
                    // another half stop rather than snapping at the first bin.
                    kh = mix(1.0, kh, smoothstep(0.5, 1.0, top - kp));
// sf:end
                }
            }
        }
// sf:HYPER_TONEMAP+
        // Single global exposure: bypass local bilateral shadow/highlight compression. (The
        // shadows' number is free in this camera: under 1 it says how far a room's sun patch
        // eases the print's toe.)
        // (`--night-exposure`) from dusk on, how much of the shadow toe the frame's dim end asks
        // for: its darkest fifth as the display takes it (the gain, and the night camera's long
        // exposure); a lit street asks for none. A room keeps its own print.
        var night_toe = 0.0;
        let night_on = CAM_NIGHT_EXPOSURE * smoothstep(-2.0, 4.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))));
        if (night_on > 0.0 && total > 0.5) {
            var dim = CAM_HIST_LO;
            for (var b = 0u; b < CAM_HIST_BINS; b = b + 1u) {
                if (wa_cum[b] >= 0.2 * total) {
                    dim = CAM_HIST_LO + (f32(b) + 0.5) / f32(CAM_HIST_BINS) * (CAM_HIST_HI - CAM_HIST_LO);
                    break;
                }
            }
            let long_ev = (2.7 - 1.9 * skyu.fog2.w) * skyu.fog2.z * sky_dark_weight(skyu.atmo.y) * (1.0 - cam_night_share());
            let at = dim + log2(max(st.gain, 1e-6)) + long_ev;
            let slope = clamp((CAM_NIGHT_TOE_AT - CAM_NIGHT_TOE_WANT) / max(CAM_NIGHT_TOE_AT - at, 1e-3), CAM_NIGHT_TOE_SLOPE, 1.0);
            night_toe = (1.0 - slope) * night_on;
        }
        ks = 1.0 - 0.999 * mix(night_toe, room_sun, clamp(cine.cam10.x, 0.0, 1.0));
        kh = 1.0;
        if (cine.cam7.y > 1.0 && total2 > 0.5) {
            // (`--window-view`) but for the street through a room's window (window_view.rs `kept`)
            let kept = clamp((WV_TOP_EV - WV_KNEE_EV) / max(hi - WV_KNEE_EV, 1e-3), WV_LEAST, 1.0);
            kh = mix(1.0, kept, clamp(cine.cam7.y - 1.0, 0.0, 1.0));
        }
// sf:end
        if (cut || !(st.k_shadow > 0.0) || !(st.k_high > 0.0)) {
            st.k_shadow = ks;
            st.k_high = kh;
        } else {
            let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
            let f = 1.0 - exp(-dt * CAM_ADAPT_RATE);
            st.k_shadow = st.k_shadow + (ks - st.k_shadow) * f;
            st.k_high = st.k_high + (kh - st.k_high) * f;
        }
        let last_lamp = st.lo;
        st.lo = lo;
        // (a room at night) the excess the display takes on top of the lamps' balance, in `lo`,
        // which the hyper camera does not read in a room
        if (cine.cam12.z > 0.0 && cine.cam10.x > 0.0) {
            var n = 0.0;
            for (var b = 0u; b < 32u; b = b + 1u) {
                n = n + f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 133u + b]));
            }
            var below = 0.0;
            var excess = 0.0;
            for (var b = 0u; b < 32u; b = b + 1u) {
                let v = f32(atomicLoad(&cam_hist[CAM_ROOM_SLOT + 133u + b]));
                if (n > 8.0 && below + v >= 0.5 * n) {
                    let median = (f32(b) + (0.5 * n - below) / max(v, 1.0)) * 0.25 - 2.0;
                    let after = median - log2(max(cine.cam12.w, 1e-3));
                    excess = min(max(after - CAM_LAMP_KEEP_EV, 0.0) * CAM_LAMP_EXTRA.x, CAM_LAMP_EXTRA.y);
                    break;
                }
                below = below + v;
            }
            if (!cut && stayed_inside && last_lamp >= 0. && last_lamp <= CAM_LAMP_EXTRA.y) {
                let dt = clamp(skyu.taa.w, 1. / 240., .25);
                excess = mix(last_lamp, excess, 1. - exp(-dt * CAM_DOOR_RATE));
            }
            st.lo = excess;
        }
        // the focus pulled toward the middle's mean dioptre (snapped on a cut).
        if (wa_af[0].y > 32.0) {
            let target_f = wa_af[0].x / wa_af[0].y;
            if (cut || st.focus_ok < 0.5 || !(st.focus == st.focus)) {
                st.focus = target_f;
            } else {
                let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
                st.focus = st.focus + (target_f - st.focus) * (1.0 - exp(-dt * CAM_FOCUS_RATE));
            }
            st.focus_ok = 1.0;
        } else {
            st.focus_ok = 0.0;
        }
        st.sun_e = wa_sun[0] / 64.0 * st.gain;
        // (`--white-balance`) the balance: the surfaces' mean chromaticity's log ratios, red and
        // blue over green; the colour temperature's axis (blue against red) corrected by
        // `cam6.x` (warm) or `cam6.y` (cool), the green-magenta axis (green against red and
        // blue) by `cam6.z`, each within its limit; the estimate's luminance kept (the balance moves colour, not the
        // exposure); converging as the meter does (snapped on a cut). No estimate (a frame of
        // sky, or of nothing near grey): toward neutral.
        if (SF_CAM_WB) {
            let wb0 = 2u * CAM_HIST_BINS;
            let sw = f32(atomicLoad(&cam_hist[wb0 + 3u]));
            var g = vec3<f32>(1.0);
            if (sw > 32.0 * CAM_WB_SCALE) {
                let e = vec3<f32>(f32(atomicLoad(&cam_hist[wb0])), f32(atomicLoad(&cam_hist[wb0 + 1u])), f32(atomicLoad(&cam_hist[wb0 + 2u]))) / sw;
                let lr = log2(max(e.r, 1e-4) / max(e.g, 1e-4));
                let lb = log2(max(e.b, 1e-4) / max(e.g, 1e-4));
                // (a warm light, blue under red: `cam6.x`; a cool one: `cam6.y`)
                let tl = 0.5 * (lb - lr);
                let tc = clamp(tl * select(cine.cam6.y, cine.cam6.x, tl < 0.0), -cine.cam6.w, cine.cam6.w);
                let mc = clamp(-0.5 * (lr + lb) * cine.cam6.z, -CAM_WB_TINT_LIMIT, CAM_WB_TINT_LIMIT);
                g = exp2(vec3<f32>(tc, -mc, -tc));
                g = g * (lk_luma(e) / max(lk_luma(e * g), 1e-6));
            }
            var wb = vec3<f32>(st.wb_r, st.wb_g, st.wb_b);
            if (cut || st.wb_ok < 0.5 || !all(wb > vec3<f32>(0.0)) || !all(wb < vec3<f32>(16.0))) {
                wb = g;
            } else {
                let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
                wb = exp2(mix(log2(wb), log2(g), 1.0 - exp(-dt * CAM_ADAPT_RATE)));
            }
            st.wb_r = wb.r;
            st.wb_g = wb.g;
            st.wb_b = wb.b;
            st.wb_ok = 1.0;
        }
        // (`--adapt-glare`) transient dark-to-light eye-adaptation glare state machine.
        if (SF_CAM_ADAPT_GLARE) {
            let mean_scene = st.mean - ev_hour;
            let top_scene = max(wa_range[2] - ev_hour, wa_range[3] - ev_hour - 0.5);
            let dims_f = vec2<f32>(textureDimensions(cam_src));
            let star_flux_exp = cam_star_foveal_flux(dims_f);
            let star_ev_scene = select(
                mean_scene,
                log2(max(star_flux_exp / 0.015, 1e-4)) - log2(max(look.key.w * prev_gain, 1e-6)),
                star_flux_exp > 1e-4,
            );
            let sun_ev_scene = select(
                mean_scene,
                log2(max(wa_sun[0] / 64.0 / max(look.key.w, 1e-6), 1e-6)),
                wa_sun[0] > 1e-4,
            );
            let peak_scene = max(max(top_scene, mean_scene), max(star_ev_scene, sun_ev_scene));
            if (cut || !(st.glare_adapt_ev == st.glare_adapt_ev) || !(st.glare_peak_ev == st.glare_peak_ev)) {
                st.glare_adapt_ev = mean_scene;
                st.glare_peak_ev = peak_scene;
                st.glare_burst = 0.0;
                st.glare_phase = 0.0;
                st.glare_veil = 0.0;
            } else {
                let dt = clamp(skyu.taa.w, 1.0 / 240.0, 0.25);
                let alt_deg = degrees(asin(clamp(look.sun.y, -1.0, 1.0)));
                let day = smoothstep(-9.0, 2.0, alt_deg);
                let day_pupil = 1.0 - smoothstep(GLARE_PUPIL_DAY_EV.x, GLARE_PUPIL_DAY_EV.y, st.glare_adapt_ev);
                let pupil_open = clamp(max(day_pupil, GLARE_PUPIL_NIGHT_MIN * (1.0 - day)), 0.0, 1.0);
                let drv_global = smoothstep(GLARE_GLOBAL_JUMP_EV.x, GLARE_GLOBAL_JUMP_EV.y, max(mean_scene - st.glare_adapt_ev, 0.0));
                let drv_peak = smoothstep(GLARE_PEAK_JUMP_EV.x, GLARE_PEAK_JUMP_EV.y, max(peak_scene - st.glare_peak_ev, 0.0));
                let bright_gate = smoothstep(GLARE_BRIGHT_GATE_EV.x, GLARE_BRIGHT_GATE_EV.y, peak_scene + st.ev - log2(0.18));
                let drive = clamp(max(drv_global, drv_peak) * pupil_open * bright_gate, 0.0, 1.0);
                let veil_drive = clamp(drv_global * pupil_open * bright_gate, 0.0, 1.0);

                let b_rate = select(GLARE_DECAY_RATE, GLARE_ATTACK_RATE, drive > st.glare_burst);
                var burst = st.glare_burst + (drive - st.glare_burst) * (1.0 - exp(-dt * b_rate));
                if (drive < 0.002 && burst < 0.004) {
                    burst = 0.0;
                }
                let v_rate = select(GLARE_VEIL_DECAY_RATE, GLARE_ATTACK_RATE * 0.65, veil_drive > st.glare_veil);
                var veil = st.glare_veil + (veil_drive - st.glare_veil) * (1.0 - exp(-dt * v_rate));
                if (veil_drive < 0.002 && veil < 0.004) {
                    veil = 0.0;
                }
                let a_rate = select(GLARE_ADAPT_DOWN_RATE, GLARE_ADAPT_UP_RATE, mean_scene > st.glare_adapt_ev);
                let p_rate = select(GLARE_PEAK_DOWN_RATE, GLARE_PEAK_UP_RATE, peak_scene > st.glare_peak_ev);
                st.glare_adapt_ev = st.glare_adapt_ev + (mean_scene - st.glare_adapt_ev) * (1.0 - exp(-dt * a_rate));
                st.glare_peak_ev = st.glare_peak_ev + (peak_scene - st.glare_peak_ev) * (1.0 - exp(-dt * p_rate));
                st.glare_burst = clamp(burst, 0.0, 1.0);
                st.glare_veil = clamp(veil, 0.0, 1.0);
                if (st.glare_burst > 0.0) {
                    st.glare_phase = (st.glare_phase + dt * GLARE_SHIMMER_SPEED) % 62.831853;
                } else {
                    st.glare_phase = 0.0;
                }
            }
        } else {
            st.glare_adapt_ev = 0.0;
            st.glare_peak_ev = 0.0;
            st.glare_burst = 0.0;
            st.glare_phase = 0.0;
            st.glare_veil = 0.0;
        }
        st.init = 1.0;
        cam_state = st;
    }
}

fn cam_cell(c: vec3<i32>, gd: vec3<i32>) -> vec2<f32> {
    if (any(c < vec3<i32>(0)) || any(c >= gd)) {
        return vec2<f32>(0.0);
    }
    let v = cam_cells[u32((c.y * gd.x + c.x) * gd.z + c.z)];
    return vec2<f32>(f32(v.x) / CAM_POS_SCALE, f32(v.y)) / CAM_CELL_BLOCKS;
}

fn cam_col(c: vec2<i32>, gd: vec2<i32>) -> vec2<f32> {
    let q = clamp(c, vec2<i32>(0), gd - 1);
    let v = cam_cols[u32(q.y * gd.x + q.x)];
    return vec2<f32>(f32(v.x) / CAM_POS_SCALE, f32(v.y)) / CAM_CELL_BLOCKS;
}

@compute @workgroup_size(4, 4, 4)
fn cam_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (!cam_needs_local_grid()) {
        return;
    }
    let gd = vec3<i32>(textureDimensions(cam_grid_out));
    let p = vec3<i32>(gid);
    if (any(p >= gd)) {
        return;
    }
    // the grid: [1 2 1] in x, y and the slices (homogeneous: sums and counts together).
    var b = vec2<f32>(0.0);
    for (var k = 0; k < 27; k = k + 1) {
        let o = vec3<i32>(k % 3 - 1, (k / 3) % 3 - 1, k / 9 - 1);
        let w = (2.0 - f32(abs(o.x))) * (2.0 - f32(abs(o.y))) * (2.0 - f32(abs(o.z))) / 64.0;
        b = b + cam_cell(p + o, gd) * w;
    }
    // the columns: [1 4 6 4 1] in x and y (about 1.3 cells), clamped at the frame's edge.
    var c = vec2<f32>(0.0);
    for (var k = 0; k < 25; k = k + 1) {
        let o = vec2<i32>(k % 5 - 2, k / 5 - 2);
        let wx = select(select(1.0, 4.0, abs(o.x) == 1), 6.0, o.x == 0);
        let wy = select(select(1.0, 4.0, abs(o.y) == 1), 6.0, o.y == 0);
        c = c + cam_col(p.xy + o.xy, gd.xy) * (wx * wy / 256.0);
    }
    textureStore(cam_grid_out, p, vec4<f32>(b, c));
}
