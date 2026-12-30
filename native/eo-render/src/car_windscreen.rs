//! `--car-windscreen` (off): dust and glare, the dash's reflection, rain and wipers on the
//! windscreen seen from inside (car_windscreen.wgsl). The shader is spliced in here, after the
//! cars' own finish, so without the switch the cars' text is unchanged.
//!
//! `--car-mirror-cabin` (off): the rear cabin and the window's frame in the inside mirror
//! (car_mirror_cabin.wgsl), spliced in the same way after the mirror glass is silvered.

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// Set from the launch line, before the cars' pipelines are made.
pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// agents_draw.wgsl's call of the cars' finish, after which the windscreen is done.
const AT: &str = "c = ag_car_finish(c, car, in.world, g, in.local, cd.px);";
const CALL: &str = " c = ag_ws_glass(c, car.glass, in.agent, in.glass_pane, in.local, g.n, g.v);";

static MIRROR: AtomicBool = AtomicBool::new(false);

/// (`--car-mirror-cabin`) Set from the launch line, as `set`.
pub fn set_mirror_cabin(on: bool) {
    MIRROR.store(on, Ordering::Relaxed);
}

/// agents_draw.wgsl's silvering of a mirror's glass.
// The live material table rewrites AG_MIRROR_R into a function call.
// Splice after the shared silver value has been read, in either mode.
const MIRROR_AT: &str = "ag_silver = mirror_tint * k.cg;";
const MIRROR_CALL: &str = " ag_rc_mirror(g, in.agent, in.local);";

/// The cars' module with the windscreen and the mirror's cabin in it, each with its switch.
pub(crate) fn splice(mut source: String) -> String {
    if ON.load(Ordering::Relaxed) { source = spliced(source); }
    if MIRROR.load(Ordering::Relaxed) { source = with_cabin(source); }
    source
}

pub(super) fn with_cabin(source: String) -> String {
    if source.matches(MIRROR_AT).count() != 1 || !source.contains("fn ag_cg_frame") {
        eprintln!("car-mirror-cabin: the cars' module has no place for it; drawn without");
        return source;
    }
    let mut out = source.replacen(MIRROR_AT, &format!("{MIRROR_AT}{MIRROR_CALL}"), 1);
    out.push_str(crate::wgsl!("car_mirror_cabin.wgsl"));
    out
}

/// Left as it is, and said, where the module lacks the call's place or the day glass the
/// windscreen reads (`--car-day-glass`).
fn spliced(source: String) -> String {
    if source.matches(AT).count() != 1 || !source.contains("fn ag_cg_eye_inside") {
        eprintln!("car-windscreen: the cars' module has no place for it; drawn without");
        return source;
    }
    let mut out = source.replacen(AT, &format!("{AT}{CALL}"), 1);
    out.push_str(crate::wgsl!("car_windscreen.wgsl"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    #[test]
    fn the_windscreen_goes_in_after_the_cars_finish_and_only_with_its_switch() {
        let draw = include_str!("agents_draw.wgsl");
        assert_eq!(draw.matches(AT).count(), 1, "the call's place");
        assert!(splice(draw.to_owned()) == draw, "off: the text as it was");
        let on = spliced(draw.to_owned());
        assert!(on.contains(CALL) && on.contains("fn ag_ws_glass"));
    }

    #[test]
    fn the_mirrors_cabin_goes_in_after_the_silvering() {
        let draw = include_str!("agents_draw.wgsl");
        assert_eq!(draw.matches(MIRROR_AT).count(), 1, "the call's place");
        assert!(with_cabin(draw.to_owned()).contains(MIRROR_CALL));
    }

    #[test]
    fn its_shader_is_valid_wgsl() {
        // what it reads of the cars' module, as stand-ins of the same types
        const STUBS: &str = "struct A { speed: f32, model: u32, rot: vec4<f32> };
struct M { wheel: array<vec4<f32>, 4> };
struct S { albedo: vec3<f32>, metal: f32, rough: f32 };
struct AgSurf { s: S, v: vec3<f32>, n: vec3<f32> };
struct Look { key: vec4<f32>, key_dir: vec4<f32>, hemi_ground: vec4<f32>, hemi_sky: vec4<f32>, ambient: vec4<f32> };
struct Sky { wet: vec4<f32>, flags: vec4<u32> };
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var<storage, read> ag_agents: array<A>;
var<private> lk_key_vis: f32;
var<private> ag_silver: vec3<f32>;
@group(0) @binding(3) var<storage, read> ag_models: array<M>;
fn ag_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
const SKY_WET: u32 = 1u;
fn sky_on(f: u32, b: u32) -> bool { return (f & b) != 0u; }
fn st_hash(p: vec2<f32>) -> f32 { return fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453); }
fn ag_cg_eye_inside(a: A) -> bool { return a.model > 0u; }
fn ag_cg_frame(model: u32) -> vec4<f32> { return vec4<f32>(f32(model)); }
";
        let source = format!("{STUBS}{}{}", include_str!("car_windscreen.wgsl"), include_str!("car_mirror_cabin.wgsl"));
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
