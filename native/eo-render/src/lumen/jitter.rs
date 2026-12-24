//! `--probe-direction-jitter` (off): the screen probes do not look the same 64
//! ways every frame.
//!
//! `lp_direction` gives the middle of each cell of the probe's 8 x 8 map, so
//! every probe traced the same 64 world directions for ever. About two of them
//! pass a window: each prints the window's shape on the walls, and no filter
//! can average it away. With the switch the point moves inside its cell over
//! frames, and the four probes a receiver blends take four different points (by
//! the parity of their tile). The map is equal-area, so each cell keeps its
//! solid angle. The points are one R2 sequence over `CYCLE` frames, four a
//! frame: any run of frames is well spread, and they do not sit on a lattice.
//! (Sixteen Hammersley points and quarter shifts did: 16 columns and rows of a
//! cell, whatever the probe or the frame.)
//!
//! The integral stays exact: each probe is integrated along the very
//! directions it traced, with its own count of those above the surface, and
//! the four results are blended with the weights as before. The history takes
//! the change: its clamp, which is as wide as the spread of the neighbours of
//! one frame, is widened to the spread the pixel has shown over time, and it
//! keeps 16 frames where it kept 8 (lamp and sky edits still shorten it).
//!
//! The variant shaders are made when the switch is on, or in a lab (toggle
//! `probe_direction_jitter`, a uniform). Otherwise every text is as before.
//! The world probes (`lrc_ray`) are not touched.

pub const SWITCHES: [&str; 2] = ["--probe-direction-jitter", "--no-probe-direction-jitter"];
const TOGGLE: &str = "probe_direction_jitter";
pub(crate) const CYCLE: u32 = 1024;

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    crate::facade::last_switch(super::super::process_args(), SWITCHES[0], SWITCHES[1])
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

fn build() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    asked() || crate::lab::enabled()
}

/// 1 in w while the directions move. The points are the shader's (`lp_offset`),
/// from the frame index it already has.
pub(crate) fn uniform() -> [f32; 4] {
    at(crate::lab::toggle_bool(TOGGLE, asked()))
}

fn at(on: bool) -> [f32; 4] {
    [0.5, 0.5, 0.0, if on { 1.0 } else { 0.0 }]
}

/// `lp_offset` on the processor, for the tests.
#[cfg(test)]
fn point(frame: u32, class: u32) -> [f32; 2] {
    let n = (frame % CYCLE) * 4 + class;
    [3242174889u32, 2447445414].map(|step| (0x8000_0000u32.wrapping_add(n.wrapping_mul(step)) >> 8) as f32 / 16777216.0)
}

fn swap(source: &mut String, old: &str, new: &str) {
    crate::rt_waves::swap(source, old, new);
}

const FIELD: &str = "    size: vec4<u32>,\n};";
const DIRECTION: &str = "fn lp_direction(coord: vec2u) -> vec3f {\n    let uv = (vec2f(coord) + .5) * .25 - 1.;\n";
const DIRECTIONS: &str = "// lp_cls: the class of the probe this lane traces (by its tile's parity).
var<private> lp_cls: u32;
fn lp_class(tile: vec2u) -> u32 {
    return (tile.x & 1u) | ((tile.y & 1u) << 1u);
}
fn lp_offset(cls: u32) -> vec2f {
    if (!(rt.jitter.w > 0.)) { return vec2f(.5); }
    // point n of the R2 sequence: four a frame, one a class, over 1024 frames
    let n = (u32(rt.cam.w) % 1024u) * 4u + cls;
    let at = vec2u(0x80000000u) + vec2u(n) * vec2u(3242174889u, 2447445414u);
    return vec2f(at >> vec2u(8u)) / 16777216.;
}
fn lp_direction(coord: vec2u) -> vec3f {
    return lp_direction_at(coord, lp_cls);
}
fn lp_direction_at(coord: vec2u, cls: u32) -> vec3f {
    let uv = (vec2f(coord) + lp_offset(cls)) * .25 - 1.;
";
const PIXEL: &str = "    let px = lp_pixel(tile, rt.size.zw, u32(rt.cam.w));\n";
const TRACED: &str = "    let d = lp_direction(gid.xy % 8u);\n";
const WORKGROUP: &str = "var<workgroup> lp_directions: array<vec3f, 64>;\n";
const ALL_CLASSES: &str = "var<workgroup> lp_directions: array<vec3f, 256>;
fn lp_fill(coord: vec2u, lane: u32) {
    for (var c = 0u; c < 4u; c++) {
        lp_directions[c * 64u + lane] = lp_direction_at(coord, c);
    }
}
";
const PREPARE: &str = "    lp_directions[coord.y * 8u + coord.x] = lp_direction(coord);\n";

const CLAMP: &str = "hist = clamp(hist, max(mean - sigma * 2.75, vec4<f32>(0.0)), mean + sigma * 2.75);";
/// The history's moments are of the frames' guide values: their spread over the
/// mean, applied to each channel.
const CLAMP_WIDE: &str = "var sigma_t = sigma;
                    if (rt.jitter.w > 0.) {
                        sigma_t = max(sigma, mean * (sqrt(max(0., mom.z - mom.y * mom.y)) / max(mom.y, 1e-6)));
                    }
                    hist = clamp(hist, max(mean - sigma_t * 2.75, vec4<f32>(0.0)), mean + sigma_t * 2.75);";
const LIMIT: &str = "let limit = select(7., select(3., 0., mom.y <= 1e-6), edited);";
const LIMIT_LONG: &str = "let limit = select(select(7., 15., rt.jitter.w > 0.), select(3., 0., mom.y <= 1e-6), edited);";

const BROAD: &str = "angular += lk_luma(weighted.rgb) * vec2f(rt_broad_weight(n, v, d, roughness), 1.);";

/// `lp_integral` with each probe along its own directions.
fn integral(angular: bool) -> String {
    let angle = if angular {
        "angle[j] += lk_luma(weighted.rgb) * vec2f(rt_broad_weight(n, v, d, roughness), 1.);"
    } else {
        ""
    };
    format!(
        "fn lp_integral(stencil: LpStencil, n: vec3f, v: vec3f, roughness: f32) -> LpIntegral {{
    var sum: array<vec4f, 4>;
    var count: array<u32, 4>;
    var angle: array<vec2f, 4>;
    for (var i = 0u; i < 64u; i++) {{
        let coord = vec2u(i % 8u, i / 8u);
        for (var j = 0u; j < 4u; j++) {{
            if (!(stencil.weights[j] > 0.)) {{ continue; }}
            let d = lp_directions[lp_class(stencil.tile[j]) * 64u + i];
            let nl = dot(d, n);
            if (!(nl > 0.)) {{ continue; }}
            let p = stencil.tile[j] * 8u + coord;
            var incident = vec4f(0.);
            incident += textureLoad(rt_in_a, vec2i(p), 0) * stencil.weights[j];
            // lp:observe lp_observe_incident(p, stencil.weights[j] * saturate(nl));
            let weighted = incident * saturate(nl);
            sum[j] += weighted;
            count[j]++;
            {angle}
        }}
    }}
    var out = LpIntegral(vec3f(0.), 0., 0u, vec2f(0.));
    for (var j = 0u; j < 4u; j++) {{
        let factor = 2. * LK_PI / max(1., f32(count[j]));
        out.irradiance += sum[j].rgb * factor;
        out.open += sum[j].a * (factor / LK_PI);
        out.angular += angle[j] * factor;
        out.directions = max(out.directions, count[j]);
    }}
    return out;
}}"
    )
}

/// The composed probe source (the trace's or the gather's) with the moving
/// directions; unchanged when they are not built.
pub(crate) fn specialize(mut s: String) -> String {
    if !build() {
        return s;
    }
    swap(&mut s, FIELD, "    size: vec4<u32>,\n    // xy the frame's point in a direction's cell, w 1 while it moves\n    jitter: vec4<f32>,\n};");
    swap(&mut s, DIRECTION, DIRECTIONS);
    if s.contains(TRACED) {
        swap(&mut s, PIXEL, &format!("{PIXEL}    lp_cls = lp_class(tile);\n"));
    }
    if s.contains(WORKGROUP) {
        swap(&mut s, WORKGROUP, ALL_CLASSES);
        swap(&mut s, PREPARE, "    lp_fill(coord, coord.y * 8u + coord.x);\n");
        let header = "fn lp_integral(";
        let from = super::waves::once(&s, header);
        let end = super::waves::function_end(&s, header);
        let angular = s[from..end].contains(BROAD);
        s.replace_range(from..end, &integral(angular));
    }
    // the temporal stage is in the same source
    if s.contains(CLAMP) {
        swap(&mut s, CLAMP, CLAMP_WIDE);
    }
    if s.contains(LIMIT) {
        swap(&mut s, LIMIT, LIMIT_LONG);
    }
    s
}

/// The same for the text that is added after `specialize` (the cull, the
/// shared gather, the adaptive gather), whose directions are filled by name.
pub(crate) fn appended(mut s: String) -> String {
    if !s.contains("var<private> lp_cls: u32;") {
        return s;
    }
    for (old, new) in [
        ("lp_cull_dirs[lane] = lp_direction(vec2u(lane % 8u, lane / 8u));",
            "lp_cull_dirs[lane] = lp_direction_at(vec2u(lane % 8u, lane / 8u), lp_class(tile));"),
        ("lp_directions[lane] = lp_direction(coord);", "lp_fill(coord, lane);"),
        ("lp_directions[i] = lp_direction(vec2u(i % 8u, i / 8u));", "lp_fill(vec2u(i % 8u, i / 8u), i);"),
    ] {
        if s.contains(old) {
            swap(&mut s, old, new);
        }
    }
    s
}

#[cfg(test)]
#[path = "jitter_tests.rs"]
mod tests;
