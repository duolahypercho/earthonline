//! Optional changes to light transport. Bit order is shared with WGSL.
//! The capture and play parsers accept the same switches in command order.
use std::sync::OnceLock;

pub const TRANSPORT_SWITCHES: [&str; 12] = [
    "conserve-energy",
    "integrated-skylight",
    "directional-visibility",
    "calibrate-reflectance",
    "exposure-rolloff",
    "gi-leak-guard",
    "contact-hardening",
    "gi-color-bleed",
    "marine-scattering",
    "reflection-response",
    "gi-stability",
    "night-irradiance",
];

const ALL: u32 = (1 << TRANSPORT_SWITCHES.len()) - 1;

/// Limit a capture to one enabled option. Never enable an option disabled
/// on the command line, so one camera file can be run on both sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Selection(Option<usize>);

impl Selection {
    pub fn only(name: &str) -> Option<Self> {
        TRANSPORT_SWITCHES
            .iter()
            .position(|&f| f == name)
            .map(|i| Self(Some(i)))
    }

    fn restrict(self, enabled: u32) -> u32 {
        self.0.map_or(enabled, |i| enabled & (1 << i))
    }

    pub(crate) fn active(self) -> u32 {
        self.restrict(mask())
    }

    pub fn names(self) -> impl Iterator<Item = &'static str> {
        let bits = self.active();
        TRANSPORT_SWITCHES
            .into_iter()
            .enumerate()
            .filter_map(move |(i, name)| (bits & (1 << i) != 0).then_some(name))
    }
}

fn switch(arg: &str) -> Option<(u32, bool)> {
    match arg {
        "--light-transport" => return Some((ALL, true)),
        "--no-light-transport" => return Some((ALL, false)),
        _ => {}
    }
    let name = arg.strip_prefix("--")?;
    let (name, on) = name
        .strip_prefix("no-")
        .map_or((name, true), |n| (n, false));
    let bits = 1 << TRANSPORT_SWITCHES.iter().position(|&f| f == name)?;
    Some((bits, on))
}

pub fn is_switch(arg: &str) -> bool {
    matches!(arg, "--transport-fast" | "--no-transport-fast") || switch(arg).is_some()
}

fn resolve(args: impl IntoIterator<Item = impl AsRef<str>>) -> u32 {
    args.into_iter()
        .filter_map(|arg| switch(arg.as_ref()))
        .fold(
            0,
            |value, (bits, on)| {
                if on { value | bits } else { value & !bits }
            },
        )
}

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    mask: u32,
    fast: bool,
    per_view: bool,
}

/// Read the same per-feature mask that specializes the light transport shader.
pub fn launch_options(args: &[String]) -> impl Iterator<Item = (&'static str, bool)> {
    let plan = Plan::parse(args);
    TRANSPORT_SWITCHES.into_iter().enumerate().map(move |(i, name)| (name, plan.mask & (1 << i) != 0))
        .chain([("light-transport", plan.mask == ALL), ("transport-fast", plan.fast)])
}

impl Plan {
    fn parse(args: &[String]) -> Self {
        let mask = resolve(args);
        let fast = mask != 0 && args.iter().rev().find_map(|s| match s.as_str() {
            "--transport-fast" => Some(true),
            "--no-transport-fast" => Some(false),
            _ => None,
        }).unwrap_or(false);
        let per_view = args.iter().any(|a| a == "--shots" || a.starts_with("--shots="));
        Self { mask, fast, per_view }
    }

    pub(crate) fn specialize(self, mut source: String) -> String {
        // A --shots file can narrow the mask from view to view. All other
        // launches keep it fixed, so Metal can drop both inactive branches
        // and the uniform bit tests before register allocation.
        const TEST: &str = "return (u32(look.lx[27].y) & bit) != 0u;";
        if self.mask == 0 {
            source = source.replacen(TEST, "return false;", 1);
        }
        if self.fast {
            source = source.replacen("const TRANSPORT_FAST: bool = false;", "const TRANSPORT_FAST: bool = true;", 1);
            if !self.per_view {
                source = source.replacen(TEST, &format!("return ({}u & bit) != 0u;", self.mask), 1);
            }
        }
        source
    }
}

pub(crate) fn plan() -> Plan {
    #[cfg(test)]
    if let Some(p) = TEST_PLAN.get() {
        return p;
    }
    static PLAN: OnceLock<Plan> = OnceLock::new();
    *PLAN.get_or_init(|| Plan::parse(&std::env::args().skip(1).collect::<Vec<_>>()))
}

#[cfg(test)]
thread_local! {
    static TEST_PLAN: std::cell::Cell<Option<Plan>> = const { std::cell::Cell::new(None) };
}

pub fn fast() -> bool {
    plan().fast
}

pub(crate) fn mask() -> u32 {
    plan().mask
}

/// The upper hemisphere contributes zero light to a downward face. Its
/// SH9 approximation leaves a residual of the same sign on both poles.
/// Remove that error with P2(y), a zero-mean correction that leaves the
/// directional first moment, integrated power and ground lobe intact.
pub(crate) fn anchor_skylight(
    sh: &mut [[f32; 4]; 9],
    d: &eo_look::phys::Daylight,
    grade: [f64; 3],
) {
    let down = [0., -1., 0.];
    let total = eo_look::atmosphere::sh_eval(&d.env_sh, down);
    let ground = eo_look::atmosphere::sh_eval(&d.env_sh_ground, down);
    for c in 0..3 {
        let residual = (total[c] - ground[c]) * grade[c] * d.weight;
        // -P2(y) = (3 z² - 1)/4 + 3 (x² - y²)/4 in the renderer's basis.
        sh[6][c] += (residual * 0.25 / 0.315392) as f32;
        sh[8][c] += (residual * 0.75 / 0.546274) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_transport_preserves_feature_selection() {
        let parse = |a: &[&str]| Plan::parse(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert!(!parse(&["--transport-fast"]).fast);
        assert!(!parse(&["--light-transport"]).fast);
        let planned = parse(&["--transport-fast", "--light-transport", "--no-gi-stability", "--shots", "test.json"]);
        assert!(planned.fast && planned.per_view);
        assert_eq!(planned.mask, ALL ^ 1024);
        let reference = parse(&["--gi-stability", "--transport-fast", "--no-transport-fast"]);
        assert!(!reference.fast && !reference.per_view);
        assert_eq!(reference.mask, 1024);
    }

    #[test]
    fn tiled_gi_matches_direct_filter_at_edges_and_interior() {
        // The real two kernels with procedural texture inputs. The odd size
        // straddles a full 32x32 block and both incomplete edge regions.
        let kernel = |fast: bool, step: u32, surface_lighting: bool| {
            let old = TEST_PLAN.replace(Some(Plan { mask: ALL, fast, per_view: false }));
            let src = crate::look::with_shader_features(crate::look::ShaderFeatures {
                rt_gi: true, rt_refine: true, surface_lighting,
                ..crate::look::ShaderFeatures::NONE
            }, crate::rt_gi::shader_source);
            TEST_PLAN.set(old);
            let end = &src[src.rfind("fn rt_ray_rel(").unwrap()..];
            let mut test = String::from(r#"
struct Frame { size: vec4u, fade: vec4f, fwd: vec4f }
const rt = Frame(vec4u(43, 39, 86, 78), vec4f(0.,0.,32.,0.25), vec4f(0.,0.,1.,0.));
struct Camera { inv_view_proj: mat4x4f }
const look = Camera(mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.), vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.)));
const TRUE_SOURCES = false;
const RT_NONE = -1.;
const RT_LUMA_SIGMA = 4.;
const RT_LUMA_FLOOR = 0.1;
const rt_in_a = 0;
const rt_in_b = 1;
const rt_in_c = 2;
const rt_direction = 3;
const rt_in_sky = 4;
const rt_out_a = 0;
const rt_out_c = 1;
const rt_out_var = 2;
const rt_in_var = 5;
fn lk_smooth(a: f32, b: f32, x: f32) -> f32 { return smoothstep(a,b,x); }
fn lk_lobe_support(a: f32,b: f32) -> f32 { return 1.-abs(a-b); }
fn rt_direction_ratio(a: vec2f) -> f32 { return a.x/max(1.e-6,a.y); }
fn rt_guide(c: vec4f, sky_luma: f32) -> f32 { return c.y + sky_luma * c.w; }
fn load_input(slot:i32, q:vec2i, level:i32) -> vec4f {
    let t = f32((q.x * 17 + q.y * 31) % 113) / 113.;
    let n = normalize(vec3f((t - 0.5) * 0.3, 0., 1.));
    if (slot == 1) {
        let z = select(4.,7.,q.x >= 14) + t * .09;
        return vec4f(n,select(z,-1.,q.x == 8 || q.y == 17));
    }
    // A spatially varying f32 sky cache exercises all three strides
    // and the direct path used at the borders of the tiled dispatch.
    if (slot == rt_in_sky) { return vec4f(0.5 + 2. * n.x, 0., 0., 0.); }
    // The first pass's 3 x 3 variance sum of the moments below.
    if (slot == rt_in_var) { return vec4f(9. * (.09 - .2 * .2)); }
    if (slot == 2) { return vec4f(7.,.2,.09,t*.5); }
    return vec4f(t, 1.-t,t*t,1.);
}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
fn record(slot:i32, p:vec2i, c:vec4f) {
    if (slot > 1) { return; }
    results[2*(p.y*43 + p.x)+slot] = c;
}
"#);
            test += &format!("const rt_step = vec4u({step}u, 1u, {}u, 0u);\n", step.max(1).trailing_zeros());
            test += &end.replace("fn rt_atrous(", "fn furnace(")
                .replace("textureLoad(", "load_input(").replace("textureStore(", "record(");
            crate::metal_energy_tests::read_grid(test, 43, 39)
        };
        for surface in [false, true] {
            for step in [0, 1, 2, 4] {
                let Some(reference) = kernel(false, step, surface) else { return };
                let Some(tiled) = kernel(true, step, surface) else { return };
                for (i, (a, b)) in reference.iter().zip(&tiled).enumerate() {
                    assert_ne!(a[4], 0., "unwritten texel {i}");
                    assert!(a.iter().zip(b).all(|(x, y)| (x-y).abs() < 1e-5),
                            "surface {surface}, step {step} texel {i}: {a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn optimized_transport_shaders_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) { TEST_PLAN.set(None); }
        }
        let _reset = Reset;
        for per_view in [true, false] {
            TEST_PLAN.set(Some(Plan { mask: ALL, fast: true, per_view }));
            for detailed in [true, false] {
                with_shader_features(ShaderFeatures {
                    rt_gi: true,
                    rt_reflect: true,
                    rt_refine: detailed,
                    surface_lighting: detailed,
                    radiance_cache: detailed,
                    restir_di: detailed,
                    ..ShaderFeatures::NONE
                }, || {
                    for src in [
                        crate::look::city_shader_source(),
                        crate::rt_gi::shader_source(),
                        crate::rt_reflect::shader_source(),
                        crate::rt_composite::shader_source(),
                    ] {
                        let module = wgpu::naga::front::wgsl::parse_str(&src)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        wgpu::naga::valid::Validator::new(
                            wgpu::naga::valid::ValidationFlags::all(),
                            wgpu::naga::valid::Capabilities::all(),
                        ).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    }
                });
            }
        }
    }

    #[test]
    fn sky_only_reconstruction_matches_the_two_poles_and_keeps_total_flux() {
        let d = eo_look::phys::Daylight::new([0.6, 0.8, 0.], 1., 1.);
        let mut sh = d.env_sh.map(|[r, g, b]| [r as f32, g as f32, b as f32, 0.]);
        let mean = sh[0];
        anchor_skylight(&mut sh, &d, [1.; 3]);
        assert_eq!(mean, sh[0]);
        let sky = std::array::from_fn(|i| {
            std::array::from_fn(|c| f64::from(sh[i][c]) - d.env_sh_ground[i][c])
        });
        let up = eo_look::atmosphere::sh_eval(&sky, [0., 1., 0.]);
        let down = eo_look::atmosphere::sh_eval(&sky, [0., -1., 0.]);
        for c in 0..3 {
            assert!(down[c].abs() < 1e-5 * up[c], "{down:?} {up:?}");
            let integral = 2. * 0.488603 * sky[1][c];
            assert!((up[c] - integral).abs() < 1e-5 * integral);
        }
    }

    #[test]
    fn transport_gpu_sky_openings_and_solar_penumbra() {
        let light = crate::wgsl!("look_light.wgsl");
        let mut src = format!(
            "const LK_PI: f32 = 3.14159265; const PS_TAN_DIAMETER: f32 = {}; const PS_TENT_TEXELS: f32 = 1.;\n",
            eo_look::penumbra::SUN_DIAMETER_DEG.to_radians().tan()
        );
        src += "fn transport_fast() -> bool { return true; }\n";
        for name in ["lk_sky_covariance", "lk_overcast_sky", "lk_contact_radius"] {
            let body = &light[light.find(&format!("fn {name}(")).unwrap()..];
            src.push_str(&body[..body.find("\n}").unwrap() + 2]);
            src.push('\n');
        }
        src += r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let x = f32(id.x) / 16.;
    let a = vec2f(x - .5, 0.);
    let n = vec3f(0., 1., 0.);
    let sky = lk_sky_covariance(a, n, .5, vec3f(1.), vec3f(1., 0., -1.), vec3f(0.));
    let uniform = lk_sky_covariance(a, n, .5, vec3f(1.), vec3f(0.), vec3f(0.));
    results[2u * id.x] = vec4f(sky, lk_overcast_sky(2. * x - 1.));
    results[2u * id.x + 1u] = vec4f(uniform, lk_contact_radius(x * 80., .05, 6., 0.));
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 17, 1) else {
            return;
        };
        assert!(rows[0][3].abs() < 1e-5 && (rows[16][3] - 1.).abs() < 1e-5);
        assert!((rows[8][3] - (1.5 + 4. / std::f32::consts::PI) / 7.).abs() < 1e-4);
        assert_eq!(rows[8][0], 0.);
        assert!(rows[4][0] < 0. && rows[12][0] > 0.);
        for r in &rows {
            assert!(r[0].abs() <= 0.5 && (r[0] + r[2]).abs() < 1e-6);
            assert_eq!(&r[4..7], &[0.; 3]);
        }
        assert_eq!(rows[0][7], 0.);
        assert!((rows[2][7] - 0.931).abs() < 0.002);
        assert_eq!(rows[16][7], 6.);
        assert!(
            rows.windows(2)
                .all(|r| r[0][7] <= r[1][7] && r[0][3] < r[1][3])
        );
    }

    #[test]
    fn independent_transport_switches_restore_the_previous_look() {
        assert_eq!(resolve(["--play", "--play-look", "--quality", "hyper"]), 0);
        assert!(!is_switch(concat!("--light-transport", "-extra")));
        for (i, name) in TRANSPORT_SWITCHES.iter().enumerate() {
            let selection = Selection::only(name).unwrap();
            assert_eq!(selection.restrict(ALL), 1 << i);
            assert_eq!(selection.restrict(ALL ^ (1 << i)), 0);
            let on = &format!("--{name}");
            let off = &format!("--no-{name}");
            assert_eq!(resolve([on, off]), 0);
            assert_eq!(resolve(["--light-transport", off]), ALL ^ (1 << i));
            assert_eq!(resolve([off, "--light-transport"]), ALL);
            assert_eq!(
                resolve(["--light-transport", "--no-light-transport", on]),
                1 << i
            );
        }
    }
}
