// (`--whole-panes`, whole_panes.rs: why, the measurements and the tests) A pane without a known joint is
// one smooth sheet: its tilt, pillow, haze and tint change from window to window, never in a step
// inside one.

// Wider than this a window has uprights somewhere (three in four do), but not where the shader knows.
const WP_WIDEST_M: f32 = 3.2;
// Panes that no frame locates change over this far, along and up.
const WP_DRIFT_M: vec2<f32> = vec2<f32>(1.5, 1.8);
// Windows whose lower corners are this far apart are tilted each on its own.
const WP_APART_M: f32 = 0.75;
// The sashes of a window meet over twice this height where no rail is drawn.
const WP_SOFT_M: f32 = 0.125;
// Beyond this distance the roller wave turns the mirrored picture back on itself: a row of pixels up
// the glass moves the ray by less than the wave moves it back.
const WP_FOLD_M: f32 = 0.5 * GLASS_WAVE_M / (GLASS_WAVE_SLOPE * 6.2831853);

// A pane's numbers, each 0 to 1. `a`: its tilt along and up, its pillow, where its wave begins.
// `b`: the upper sash's tilt, the pane's tint, its haze.
struct WpDraws {
    a: vec4<f32>,
    b: vec4<f32>,
}

fn wp_draws(cell: vec3<f32>) -> WpDraws {
    let h = rm_cell_draw(cell);
    return WpDraws(
        vec4<f32>(h, fract(h * vec3<f32>(31.7, 57.3, 83.9) + vec3<f32>(0.13, 0.71, 0.29))),
        fract(h * vec4<f32>(113.1, 41.3, 97.7, 149.9) + vec4<f32>(0.53, 0.37, 0.19, 0.83)),
    );
}

// The numbers at `at` (cells): one cell's own over its middle half, and a smooth way to the next. A mean of
// several draws lies nearer the middle than one draw does, so it is spread again by as much as that takes.
fn wp_field(at: vec3<f32>) -> WpDraws {
    let cell = floor(at - 0.5);
    let k = smoothstep(vec3<f32>(0.25), vec3<f32>(0.75), at - 0.5 - cell);
    var sum = WpDraws(vec4<f32>(0.0), vec4<f32>(0.0));
    var square = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let o = vec3<f32>(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u));
        let w = mix(vec3<f32>(1.0) - k, k, o);
        let share = w.x * w.y * w.z;
        if (share > 0.0) {
            let d = wp_draws(cell + o);
            sum.a += d.a * share;
            sum.b += d.b * share;
            square += share * share;
        }
    }
    let spread = inverseSqrt(square);
    sum.a = clamp((sum.a - 0.5) * spread + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
    sum.b = clamp((sum.b - 0.5) * spread + 0.5, vec4<f32>(0.0), vec4<f32>(1.0));
    return sum;
}

// How much of the roller wave a pane `dist` metres off shows. Rollers mark heat-treated glass, which
// offices and shops have and a home's sash does not (IBC 2406.4 asks for it in doors and large low panes).
fn wp_wave(dist: f32, heat_treated: bool) -> f32 {
    return select(0.0, min(WP_FOLD_M / max(dist, 0.01), 1.0), heat_treated);
}

struct WpPane {
    slope: vec2<f32>, // along the wall and up
    tint: f32,
    haze: f32,
    keep: f32,
}

// A kit pane by its frame's bytes (rooms.rs). `fp`: the pixel's footprint there, `dist` how far it is.
// The bytes round a window's size to 1/8 m, so the corner found from them creeps up to 6 cm across it:
// `wp_field` turns that into a bend no eye finds, where a cell's edge made a step.
fn wp_pane(pane: vec4<f32>, pos: vec3<f32>, tangent: vec3<f32>, fp: f32, dist: f32) -> WpPane {
    let b = u32(round(pane.z * 255.0));
    let steps = vec2<f32>(f32(b & 127u), abs(round(pane.w * 127.0)));
    let size = max(steps / 8.0, vec2<f32>(0.05));
    let local = pane.xy * size;
    let home = b < 128u && pane.w >= 0.0;
    let one = vec2<bool>(steps.x < 127.0 && size.x < WP_WIDEST_M, steps.y < 127.0);
    let back = select(vec2<f32>(0.0), local, one);
    let at = pos - tangent * back.x - vec3<f32>(0.0, back.y, 0.0);
    let apart = select(WP_DRIFT_M, vec2<f32>(WP_APART_M), one);
    let d = wp_field(at / apart.xyx);
    var own = d.a;
    if (home && one.x && one.y && size.x >= JN_RAIL_FROM.x && size.y >= JN_RAIL_FROM.y) {
        let rail = JN_RAIL_AT.x * size.y + JN_RAIL_AT.y;
        let upper = smoothstep(rail - WP_SOFT_M, rail + WP_SOFT_M, local.y);
        own = vec4<f32>(mix(d.a.xy, d.b.xy, upper), d.a.zw);
    }
    let q = select(vec2<f32>(0.0), clamp(pane.xy * 2.0 - 1.0, vec2<f32>(-1.0), vec2<f32>(1.0)), one);
    let span = select(WP_DRIFT_M, size, one);
    let least = min(span.x, span.y);
    let wave = wp_wave(dist, !home) * (1.0 - rm_ss(0.25 * GLASS_WAVE_M, 0.8 * GLASS_WAVE_M, fp));
    var out: WpPane;
    out.keep = 1.0 - rm_ss(0.25 * least, 0.9 * least, fp);
    out.slope = glass_pane_slope(own, q, select(pos.y, local.y, one.y), out.keep, wave);
    out.tint = d.b.z;
    out.haze = d.b.w;
    return out;
}
