//! (CM1 of Docs/CAR-MATERIALS-PLAN.md) The cars' material harness: the shader's own
//! code, cut from its sources, run on the GPU (compute, `metal_energy_tests::read_grid`),
//! and the lamps' colours against the regulation's chromaticity boxes.
//!
//! - the paint's white furnace: a white base under the lacquer (look_light.wgsl, the
//!   coat's own line) returns no more than the light it gets;
//! - the flakes' glints: their count (agents_draw.wgsl `ag_cf_count`) averages to the plain
//!   lobe's, and the far lights' speckle keeps its mean and is gone past the glint's pixel;
//! - the lamps: CIE 1931 xy of each lamp colour against SAE J578's boxes as 49 CFR 571.108
//!   S14.4.1.4.2 gives them. The working space (linear Rec. 709) cannot hold J578 red or
//!   amber at all (asserted here); every lamp inside its box waits on Display P3 output
//!   (`#[ignore]`d test), CM6 draws each at its measured Oklab hue on Rec. 709's edge;
//! - (CM2) the glass: a thin pane's transmittance at normal incidence (look_light.wgsl
//!   `lk_thin_glass_alpha`) against its material value, for every glass and tint finish.

use crate::look::{ShaderFeatures, sf_select, with_shader_features};
use crate::metal_energy_tests::read_grid;

/// The function `name` as the source `src` writes it.
fn cut(src: &str, name: &str) -> String {
    let start = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("missing {name}"));
    let body = &src[start..];
    let end = body.find("\n}").unwrap_or_else(|| panic!("unterminated {name}"));
    format!("{}\n", &body[..end + 2])
}

/// The lacquer over the base coat (look_light.wgsl, the cars' coat: `sky_coat`): its
/// Fresnel at the eye and the line that lays it over what the base returned.
const COAT_FRESNEL: &str = "        let fcc = 0.04 + 0.96 * pow(1.0 - nvc, 5.0);\n";
const COAT_DFG: &str = "        let dfg_c = lk_dfg(nvc, ccr);\n";
const COAT_LINE: &str = "        lit = lit * (1.0 - sky_coat * fcc) + sky_coat * (rad_c * (0.04 * dfg_c.x + dfg_c.y) * coat_occ + cc_dir + coat_l);\n";
/// (CM4, `--car-paint-master`) the coat's line with the layered paint (agents_car_paint.rs
/// `COAT`, spliced into the cars' copy before the coat's occlusion and its line): the base
/// attenuated by the coat's directional albedo.
fn coat_line_paint() -> String {
    use crate::agents::car_paint::{COAT, COAT_AT};
    let raw = crate::wgsl!("look_light.wgsl");
    assert_eq!(raw.matches(&format!("{COAT_AT}{COAT_LINE}")).count(), 1, "the paint's splice stands before the coat's line");
    format!("{COAT}{COAT_LINE}")
}
/// The coat's weight on the base with the paint (for the report).
const COAT_E_PAINT: &str = "        let e_cc = select(fcc, 0.04 * dfg_c.x + dfg_c.y, lk_cp_on);\n";

/// A white base coat under the lacquer, lit by unit radiance from every direction with
/// nothing occluded, returns at most what it gets: the base's own lobe with its
/// multiple scattering (`lk_dfg`, `lk_metal_scatter`: 1 for white) under the coat,
/// plus the coat's own reflection. Over the eye's angle and the lacquer's roughness as
/// the cars' shader bounds it (0.03, ag_surface's floor, to 0.7, `ag_topcoat`'s
/// ceiling). Without `--car-paint-master` (the coat's Schlick weight at the eye) CM1
/// measured up to 1.0139 at roughness 0.03 and n.v 0.58, 1.0083 at 0.14, under 1 from
/// 0.37: printed here, not held (that path's pixels stay as they were). With it (CM4:
/// the coat takes its split-sum directional albedo out of the base) the paint returns
/// what it gets within the 1% stated here, SU1's tolerance until SU1 states its own.
#[test]
fn car_paint_white_furnace_returns_no_more_than_it_gets() {
    let raw = crate::wgsl!("look_light.wgsl");
    for line in [COAT_FRESNEL, COAT_DFG] {
        assert!(raw.contains(line), "the coat's line in look_light.wgsl: {line}");
    }
    assert_eq!(raw.matches(COAT_LINE).count(), 1, "the car coat's line in look_light.wgsl, once: {COAT_LINE}");
    let coat_line_paint = coat_line_paint();
    let light = with_shader_features(ShaderFeatures { surface_lighting: true, ..ShaderFeatures::NONE }, || sf_select(raw));
    let src = format!(
        "{}{}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {{
    let ccr = mix(0.03, 0.7, f32(id.x) / f32(grid.x - 1u));
    let nvc = mix(0.02, 1.0, f32(id.y) / f32(grid.y - 1u));
    let dfg_b = lk_dfg(nvc, 0.35);
    var lit = vec3f(dfg_b.x + dfg_b.y) + lk_metal_scatter(vec3f(1.0), dfg_b);
    let base = lit;
    let sky_coat = 1.0;
    let rad_c = vec3f(1.0);
    let coat_occ = 1.0;
    let cc_dir = vec3f(0.0);
    let coat_l = vec3f(0.0);
{COAT_FRESNEL}{COAT_DFG}{COAT_LINE}    let off = lit;
    lit = base;
    let lk_cp_on = true;
{COAT_E_PAINT}{coat_line_paint}    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(lit.x, off.x, fcc, e_cc);
    results[i + 1u] = vec4f(base, 0.04 * dfg_c.x + dfg_c.y);
}}
",
        cut(&light, "lk_dfg"),
        cut(&light, "lk_metal_scatter"),
    );
    const ROUGH: u32 = 25;
    const VIEWS: u32 = 50;
    let Some(got) = read_grid(src, ROUGH, VIEWS) else { return };
    // SU1's tolerance (estimate, measured in CM1: the split-sum fit's own error over this range)
    const TOL: f32 = 0.01;
    let rough = |s: u32| 0.03 + 0.67 * s as f32 / (ROUGH - 1) as f32;
    let view = |s: u32| 0.02 + 0.98 * s as f32 / (VIEWS - 1) as f32;
    for (col, label) in [(1usize, "without --car-paint-master"), (0, "with --car-paint-master")] {
        let (mut most, mut least, mut at) = (0.0f32, f32::MAX, (0, 0));
        let mut by_rough = [0.0f32; ROUGH as usize];
        for (i, row) in got.iter().enumerate() {
            assert!(row.iter().all(|x| x.is_finite()), "non-finite at {i}: {row:?}");
            assert!((row[4] - 1.0).abs() < 1e-4, "the white base returns all it gets: {row:?}");
            let e = row[col];
            by_rough[i % ROUGH as usize] = by_rough[i % ROUGH as usize].max(e);
            if e > most {
                most = e;
                at = (i as u32 % ROUGH, i as u32 / ROUGH);
            }
            least = least.min(e);
        }
        eprintln!("car paint furnace ({label}): white base under the lacquer returns {least:.4} .. {most:.4} (most at roughness {:.3}, n.v {:.3})", rough(at.0), view(at.1));
        for (s, m) in by_rough.iter().enumerate().step_by(4) {
            eprintln!("car paint furnace ({label}): lacquer roughness {:.3}: most {m:.4}", rough(s as u32));
        }
        if col == 0 {
            assert!(most <= 1.0 + TOL, "the paint returns more than it gets: {most}");
        }
    }
}

/// (CM4, `--car-paint-master`) The flakes' glints average to the plain lobe:
/// agents_car_paint.wgsl's `lk_cp_glint` (a cell's glinting flakes over their mean count `rate` x cell^2, two
/// octaves of cells blended by the pixel's footprint) over many cells of the body, for
/// mean counts from under the gain's floor to thousands, near and past `AG_CP_GLINT_PX`;
/// every glint stays under the gain, and under the gain's floor the glints still draw.
#[test]
fn car_paint_glints_average_to_the_plain_lobe() {
    let light = crate::wgsl!("agents_car_paint.wgsl");
    let draw = crate::wgsl!("agents_draw.wgsl");
    let consts: String = ["AG_CP_GLINT_PX", "AG_CP_GLINT_GAIN", "AG_CP_FLAKE_MIRROR"]
        .iter()
        .map(|c| format!("{}\n", draw.lines().find(|l| l.starts_with(&format!("const {c}: f32 = "))).unwrap_or_else(|| panic!("{c}"))))
        .collect();
    let src = format!(
        "{consts}const LK_PI: f32 = 3.14159265;
var<private> lk_cp_on: bool;
var<private> lk_cp_spark: vec4<f32>;
var<private> lk_cp_pos: vec3<f32>;
var<private> lk_cp_gain: f32;
var<private> lk_cp_mirror: f32;
{}{}{}{}{}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {{
    var LAMS = array<f32, 12>(0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 1.5, 2.5, 4.0, 20.0, 300.0, 5000.0);
    var PXS = array<f32, 4>(0.1, 0.37, 0.8, 1.0);
    let px = PXS[id.y] * AG_CP_GLINT_PX;
    lk_cp_on = true;
    lk_cp_gain = AG_CP_GLINT_GAIN;
    lk_cp_mirror = AG_CP_FLAKE_MIRROR;
    lk_cp_spark = vec4f(px, 1.0, 0.18, AG_CP_GLINT_PX);
    // a mean count `lam` in the footprint's own cell: rate x cell^2 at its octave
    let c0 = exp2(floor(log2(px)));
    let rate = LAMS[id.x] / (c0 * c0);
    const N: u32 = 65536u;
    var sum = 0.0;
    var sum2 = 0.0;
    var most = 0.0;
    for (var j = 0u; j < N; j++) {{
        lk_cp_pos = (vec3f(f32(j % 256u), f32(j / 256u), 3.0) + 0.5) * c0 + vec3f(1.7, -4.1, 0.3);
        // the mirrors' count under the sun: the sun's solid angle over the flakes' cone, of the mirrors' share
        let g = lk_cp_glint(rate * vec2f(1.0, 6.8e-5 / 0.1 * AG_CP_FLAKE_MIRROR), 5u);
        sum += g;
        sum2 += g * g;
        most = max(most, g);
    }}
    let mean = sum / f32(N);
    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(mean, sqrt(max(sum2 / f32(N) - mean * mean, 0.0)), most, LAMS[id.x]);
    results[i + 1u] = vec4f(px, c0, 0.0, 0.0);
}}
",
        cut(&light, "lk_cp_hash"),
        cut(&light, "lk_cp_count"),
        cut(&light, "lk_cp_ratio"),
        cut(&light, "lk_cp_cell"),
        cut(&light, "lk_cp_glint"),
    );
    let Some(got) = read_grid(src, 12, 4) else { return };
    let value = |c: &str| {
        draw.lines()
            .find_map(|l| l.strip_prefix(&format!("const {c}: f32 = ")))
            .and_then(|v| v.trim_end_matches(';').parse::<f32>().ok())
            .unwrap_or_else(|| panic!("{c}"))
    };
    let (gain, glint_px) = (value("AG_CP_GLINT_GAIN"), value("AG_CP_GLINT_PX"));
    for row in &got {
        let (mean, sd, most, lam, px) = (row[0], row[1], row[2], row[3], row[4]);
        eprintln!("car paint glints: lam {lam:>7} px {:.4} m: mean {mean:.4} sd {sd:.3} most {most:.2}", px);
        assert!(most <= gain * 1.0001, "lam {lam}: a glint over the gain ({most})");
        // the mean of 65,536 cells (two octaves blended: about half as many draws each)
        // within four of its standard errors, and 0.5% for the fold the count has under 3
        let tol = 4.0 * sd / (65536.0f32 / 2.0).sqrt() + 0.005;
        assert!((mean - 1.0).abs() <= tol, "lam {lam} px {px}: the glints' mean is the lobe's ({mean} +- {tol})");
        // the footprint past the glints': the plain lobe, exactly
        if px >= glint_px {
            assert!(mean == 1.0 && sd == 0.0 && most == 1.0, "lam {lam} px {px}: the plain lobe, exactly ({mean}, {sd})");
        } else if 4.0 * lam * gain < 1.0 {
            // both octaves' cells under the gain's floor: glints still draw (the gain's,
            // blended between the octaves), the mean kept (above), no edge where the floor starts
            assert!(most > 1.0 && sd > 0.0, "lam {lam} px {px}: under the floor the glints draw ({most}, {sd})");
        }
    }
}

/// The far lights' speckle (agents_draw.wgsl `ag_car_finish`): a fifth of a pixel's
/// flakes x4, the rest x0.25, the mean kept; past the glint's pixel the plain lobe.
const SPECKLE_LINE: &str = "            far = far * mix(1.0, select(0.25, 4.0, u < 0.2), k.fx.w * ag_cf_resolved(px));\n";

/// The flakes' glints average to the plain lobe: `ag_cf_count` (the glints a pixel
/// holds, drawn from a uniform `u` about the lobe's mean count `lam`) over `u`, and the
/// far lights' speckle over `u`, near and past `AG_CF_GLINT_PX`.
#[test]
fn car_flake_glints_average_to_the_plain_lobe() {
    let draw = crate::wgsl!("agents_draw.wgsl");
    assert_eq!(draw.matches(SPECKLE_LINE).count(), 1, "the speckle's line in agents_draw.wgsl");
    let glint_px = draw.lines().find(|l| l.starts_with("const AG_CF_GLINT_PX: f32 = ")).expect("AG_CF_GLINT_PX");
    let src = format!(
        "{glint_px}\n{}{}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {{
    var LAMS = array<f32, 12>(0.01, 0.1, 0.5, 0.9, 0.99, 1.0, 1.5, 2.0, 3.0, 10.0, 100.0, 1000.0);
    var PXS = array<f32, 12>(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.5, 2.0, 4.0, 10.0, 100.0);
    const N: u32 = 8192u;
    var sum = 0.0;
    var low = 1e9;
    if (id.y == 0u) {{
        let lam = LAMS[id.x];
        for (var j = 0u; j < N; j++) {{
            let c = ag_cf_count(lam, (f32(j) + 0.5) / f32(N));
            sum += c;
            low = min(low, c);
        }}
        let i = 2u * (id.y * grid.x + id.x);
        results[i] = vec4f(sum / f32(N) / lam, lam, low, 0.0);
        results[i + 1u] = vec4f(0.0);
    }} else {{
        let px = PXS[id.x] * AG_CF_GLINT_PX;
        var far = vec3f(1.0);
        let k = vec4f(0.0, 0.0, 0.0, 1.0);
        for (var j = 0u; j < N; j++) {{
            let u = (f32(j) + 0.5) / f32(N);
            sum += mix(1.0, select(0.25, 4.0, u < 0.2), k.w * ag_cf_resolved(px));
            low = min(low, mix(1.0, select(0.25, 4.0, u < 0.2), k.w * ag_cf_resolved(px)));
        }}
        let i = 2u * (id.y * grid.x + id.x);
        results[i] = vec4f(sum / f32(N), px, low, ag_cf_resolved(px));
        results[i + 1u] = vec4f(far, 0.0);
    }}
}}
",
        cut(draw, "ag_cf_resolved"),
        cut(draw, "ag_cf_count"),
    );
    let Some(got) = read_grid(src, 12, 2) else { return };
    for row in &got[..12] {
        let (ratio, lam) = (row[0], row[1]);
        eprintln!("car flake glints: lam {lam}: mean count / lam {ratio:.4}");
        if !(1.0..3.0).contains(&lam) {
            assert!((ratio - 1.0).abs() < 0.01, "lam {lam}: the glints' mean is the lobe's ({ratio})");
        }
    }
    for row in &got[12..] {
        let (mean, px, low, resolved) = (row[0], row[1], row[2], row[3]);
        eprintln!("car far speckle: px {px:.5} m: mean {mean:.4}, least {low:.3}, resolved {resolved:.3}");
        assert!((mean - 1.0).abs() < 1e-3, "px {px}: the speckle keeps its mean ({mean})");
        if px >= 0.002 {
            assert!(mean == 1.0 && low == 1.0, "past the glint's pixel: the plain lobe, exactly ({mean}, {low})");
        }
    }
}

/// The cars' assembled module sources, as digests (CM2's evidence: the records leave the
/// text the pipelines compile unchanged). `--ignored --nocapture` prints them.
#[test]
#[ignore = "evidence: prints the assembled car sources' digests"]
fn car_sources_digest() {
    use sha2::{Digest, Sha256};
    let hex = |s: &str| Sha256::digest(s.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>();
    for (name, src) in [
        ("physical_materials_test_source", crate::agents::physical_materials_test_source()),
        ("compact_agent_source(false,false)", crate::agents::compact_agent_source(false, false)),
        ("compact_agent_source(false,true)", crate::agents::compact_agent_source(false, true)),
        ("car_wgsl", crate::agents::car_wgsl()),
    ] {
        eprintln!("car source {name}: {} bytes sha256 {}", src.len(), hex(&src));
    }
}

/// A thin pane's transmittance at normal incidence (look_light.wgsl `lk_thin_glass_alpha`,
/// the branch every `F_THIN_GLASS` pane takes): 1 - its coverage, head-on, is
/// (1 - F0)(1 - absorption), the transmission its material states less its front face's
/// 4 %, for every glass and tint finish of the car records, with the conserving switches
/// (`--glass-rt`, `--aaa-brdf`, `--optics-pbr`: the lobe returns F0 head-on) and without.
/// Each finish's transmittance is listed against FMVSS 205's 70 % (49 CFR 571.205, a
/// windscreen's floor at normal incidence; CM5 measures the panes).
#[test]
fn car_glass_transmits_its_material_value_at_normal_incidence() {
    use eo_agents::automotive::{Master, catalog};
    let light = crate::wgsl!("look_light.wgsl");
    let common = crate::wgsl!("look_common.wgsl");
    let panes: Vec<(&str, u8)> = catalog().filter(|i| matches!(i.master, Master::Glass | Master::Tint)).map(|i| (i.name, i.detail)).collect();
    assert!(panes.len() >= 10, "the glass and tint finishes");
    let percent = panes.iter().map(|p| format!("{}u", p.1)).collect::<Vec<_>>().join(", ");
    let src = format!(
        "{}{}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {{
    var P = array<u32, {n}>({percent});
    // the absorption as the cook binds it (eo-agents automotive.rs: detail / 100)
    let a = f32(P[id.x]) / 100.0;
    let fv = glass_schlick(0.04, 1.0, 5.0);
    let alpha = lk_thin_glass_alpha(fv, fv, a, id.y == 1u);
    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(1.0 - alpha, fv, a, alpha);
    results[i + 1u] = vec4f(0.0);
}}
",
        cut(common, "glass_schlick"),
        cut(light, "lk_thin_glass_alpha"),
        n = panes.len(),
    );
    let Some(got) = read_grid(src, panes.len() as u32, 2) else { return };
    for (k, row) in got.iter().enumerate() {
        let (name, p) = panes[k % panes.len()];
        let a = p as f32 / 100.0;
        let want = (1.0 - 0.04f32) * (1.0 - a);
        let (t, fv) = (row[0], row[1]);
        assert_eq!(fv, 0.04, "Schlick head-on is F0");
        if k < panes.len() {
            eprintln!("car glass {name}: absorption {a:.2}, transmits {t:.4} head-on ({}: FMVSS 205's 70 %)", if t >= 0.70 { "over" } else { "under" });
        }
        assert!((t - want).abs() <= 1e-6, "{name} (conserving {}): transmits {t}, its material {want}", k >= panes.len());
    }
}

/// CIE 1931 xy of a linear Rec. 709 (sRGB primaries, D65) colour: IEC 61966-2-1's matrix.
fn xy(rgb: [f32; 3]) -> (f32, f32) {
    let [r, g, b] = rgb;
    let x = 0.4124 * r + 0.3576 * g + 0.1805 * b;
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let z = 0.0193 * r + 0.1192 * g + 0.9505 * b;
    let s = x + y + z;
    (x / s, y / s)
}

/// SAE J578's boxes as 49 CFR 571.108 (FMVSS No. 108) S14.4.1.4.2.1-3 gives them.
fn j578_red(x: f32, y: f32) -> bool {
    y <= 0.33 && y >= 0.98 - x // yellow boundary, purple boundary
}

fn j578_amber(x: f32, y: f32) -> bool {
    y >= 0.39 && y >= 0.79 - 0.67 * x && y <= x - 0.12 // red, white and green boundaries
}

/// White: the red boundary (y = 0.38) bounds the yellowish end and the purple one
/// (y = 0.05 + 0.75x) the bluish end, so below it is whichever of the two is lower.
fn j578_white(x: f32, y: f32) -> bool {
    (0.31..=0.50).contains(&x) && y <= 0.44 && y <= 0.15 + 0.64 * x && y >= (0.05 + 0.75 * x).min(0.38)
}

#[test]
fn j578_boxes_hold_known_colours() {
    // Display P3's red primary (SMPTE EG 432-1) is J578 red; Rec. 709's (ITU-R BT.709) is not
    assert!(j578_red(0.680, 0.320) && !j578_red(0.640, 0.330));
    // the spectrum at 590 nm (CIE 1931 2-degree observer) is J578 amber; Rec. 709's red is not
    assert!(j578_amber(0.5752, 0.4242) && !j578_amber(0.640, 0.330));
    // CIE illuminant A is J578 white; the 590 nm amber and D65's blue side past x 0.31 are not
    assert!(j578_white(0.4476, 0.4074) && !j578_white(0.5752, 0.4242) && !j578_white(0.300, 0.320));
    let (wx, wy) = xy([1.0, 1.0, 1.0]);
    assert!((wx - 0.3127).abs() < 1e-3 && (wy - 0.3290).abs() < 1e-3, "the matrix's white is D65");
    // No linear Rec. 709 colour is J578 red or amber: the red primary is the gamut's
    // most saturated red, and the red-green edge passes below the amber box.
    assert!(!j578_red(0.640, 0.330));
    for t in 0..=100 {
        let t = t as f32 / 100.0;
        let (x, y) = (0.64 - 0.34 * t, 0.33 + 0.27 * t);
        assert!(!j578_amber(x, y), "the gamut's red-green edge at ({x}, {y})");
    }
}

/// The lamps' colours: the shader's LED colours and each lamp channel's (`HERO_LAMP`).
fn lamp_colours() -> Vec<(&'static str, &'static str, [f32; 3])> {
    let draw = crate::wgsl!("agents_draw.wgsl");
    let constant = |name: &str| -> [f32; 3] {
        let line = draw.lines().find(|l| l.starts_with(&format!("const {name}: vec3<f32> = vec3<f32>("))).unwrap_or_else(|| panic!("{name}"));
        let v: Vec<f32> = line.split('(').nth(1).unwrap().trim_end_matches(");").split(',').map(|s| s.trim().parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    };
    let mut out = vec![("AG_CAR_LED_RED", "red", constant("AG_CAR_LED_RED")), ("AG_CAR_LED_AMBER", "amber", constant("AG_CAR_LED_AMBER"))];
    if let Ok(js) = eo_agents::catalog::AgentsJs::load_fleet(false) {
        let l = eo_agents::vehicles::LampColours::from_js(&js);
        out.extend([("HERO_LAMP tail", "red", l.tail), ("HERO_LAMP brake", "red", l.brake), ("HERO_LAMP indicator", "amber", l.indicator), ("HERO_LAMP head", "white", l.head), ("HERO_LAMP reverse", "white", l.reverse)]);
    }
    out
}

/// The lamp colours' chromaticity, printed for the plan (CM1: the audit, no verdict).
#[test]
fn car_lamp_colours_chromaticity_audit() {
    for (name, kind, rgb) in lamp_colours() {
        let (x, y) = xy(rgb);
        let inside = match kind {
            "red" => j578_red(x, y),
            "amber" => j578_amber(x, y),
            _ => j578_white(x, y),
        };
        eprintln!("car lamp {name} ({kind}): linear {rgb:?} -> x {x:.4} y {y:.4}: {} J578 {kind}", if inside { "inside" } else { "outside" });
    }
}

/// (CM6, `--car-lamp-master`) The colours the cars' material path emits with the switch:
/// the red and amber LEDs as the assembled shader declares them (car_records sets them
/// from the lamp records' colours as drawn: plan 7.1 items 3 and 4), and the white
/// channels' `HERO_LAMP` colours (head, reverse; `ag_car_prepare` keeps their hue). The
/// red and amber channels' `HERO_LAMP` colours are not emitted on this path: the LEDs
/// take their place (`ag_car_prepare`, tail, brake and indicator).
fn lamp_master_colours() -> Vec<(&'static str, &'static str, [f32; 3])> {
    let draw = crate::car_lamp_master::with_car_lamp_master(true, || crate::car_records::apply(crate::look::sf_select(crate::wgsl!("agents_draw.wgsl"))));
    let constant = |name: &str| -> [f32; 3] {
        let line = draw.lines().find(|l| l.starts_with(&format!("const {name}: vec3<f32> = vec3<f32>("))).unwrap_or_else(|| panic!("{name}"));
        let v: Vec<f32> = line.split('(').nth(1).unwrap().trim_end_matches(");").split(',').map(|s| s.trim().parse().unwrap()).collect();
        [v[0], v[1], v[2]]
    };
    let mut out = vec![("AG_CAR_LED_RED", "red", constant("AG_CAR_LED_RED")), ("AG_CAR_LED_AMBER", "amber", constant("AG_CAR_LED_AMBER"))];
    if let Ok(js) = eo_agents::catalog::AgentsJs::load_fleet(false) {
        let l = eo_agents::vehicles::LampColours::from_js(&js);
        out.extend([("HERO_LAMP head", "white", l.head), ("HERO_LAMP reverse", "white", l.reverse)]);
    }
    out
}

/// CM2: every lamp colour inside its J578 box (needs a working space wider than Rec. 709
/// for red and amber: `j578_boxes_hold_known_colours`). CM6: the records' measured colours
/// are (eo-agents `car_lamps::load` checks them); the colours drawn are Rec. 709's nearest
/// at the same Oklab hue (`car_lamp_master_draws_the_records_colours`) until the output
/// can show more (Display P3, an owner decision).
#[test]
#[ignore = "Display P3 output (owner decision): Rec. 709 holds no J578 red or amber"]
fn car_lamp_colours_are_inside_their_j578_boxes() {
    let colours = lamp_master_colours();
    for (name, kind, rgb) in colours {
        let (x, y) = xy(rgb);
        let inside = match kind {
            "red" => j578_red(x, y),
            "amber" => j578_amber(x, y),
            _ => j578_white(x, y),
        };
        assert!(inside, "{name} ({kind}) at x {x:.4} y {y:.4}");
    }
}

/// (CM3, `--car-wear`) The age layer's open tells draw from their records: road film behind
/// the wheels and on square backs, the parking bands' dings and scuffs, swirl glints, chips
/// on chrome, handle-placed prints, and the coarse failed-coat edge broken by the finer mip.
/// Every tell's constant is declared in `car_age.wgsl` and set by a sourced record.
#[test]
fn car_age_open_tells_are_recorded_and_used() {
    use eo_assets::material_record::RecordSet;
    let set = RecordSet::parse(eo_agents::automotive::wear::CAR_AGE).unwrap();
    let src = include_str!("car_age.wgsl");
    for name in [
        "AG_WEAR_FILM_BEHIND_M",
        "AG_WEAR_FILM_SQUARE_BACK",
        "AG_WEAR_FILM_BACK_RAMP",
        "AG_WEAR_DOOR_BAND_M",
        "AG_WEAR_BUMPER_BAND_M",
        "AG_WEAR_CHALK_EDGE",
        "AG_WEAR_SWIRL_GLINT",
        "AG_WEAR_PRINT_HANDLE_M",
        "AG_WEAR_STEEP_RAMP",
        "AG_WEAR_DING_RADIUS_M",
        "AG_WEAR_SCUFF_HALF_M",
        "AG_WEAR_SCUFF_COLOUR",
        "AG_WEAR_SCUFF_OPACITY",
        "AG_WEAR_SCUFF_ROUGH",
    ] {
        assert!(set.shader_constants().any(|(w, _, _)| w == name), "{name}: no car-age.json record");
        assert!(src.matches(name).count() >= 2, "{name}: declared and used in car_age.wgsl");
    }
    let roles = set.get("car/wear/roles").unwrap().param("chips").unwrap().value.components().unwrap();
    assert!(roles[5] > 0.0, "chrome takes stone chips");
    let prints = set.get("car/wear/fingerprints").unwrap();
    assert!(prints.param("max_cover").unwrap().number().unwrap() > 0.0, "prints are on, placed at handles");
    let handles = set.get("car/wear/handles").unwrap();
    for id in ["sedan", "coupe", "compactSuv", "deliveryVan", "patrolSuv", "sedanSport"] {
        let v = handles.params.get(id).unwrap_or_else(|| panic!("{id}: no handle record")).value.components().unwrap();
        assert_eq!(v.len(), 12, "{id}: four handle centres");
        assert!(v[..3].iter().any(|&x| x != 0.0), "{id}: a measured driver handle");
    }
}

/// (CM6, `--car-lamp-master`) The shader's red and amber are the records' colours as drawn
/// (`chromaticity_xy_rec709`, at the measured colour's Oklab hue, no negative part); the
/// white channels inside J578 white.
#[test]
fn car_lamp_master_draws_the_records_colours() {
    use eo_agents::car_lamps::{Kind, REC709, current, oklab_hue};
    let l = current();
    for (name, kind, rgb) in lamp_master_colours() {
        let (x, y) = xy(rgb);
        assert!(rgb.iter().all(|&v| v >= 0.0), "{name}: {rgb:?} has no negative part");
        let lamp = match kind {
            "red" => l.get(Kind::Stop),
            "amber" => l.get(Kind::TurnRear),
            _ => {
                assert!(j578_white(x, y), "{name} at x {x:.4} y {y:.4}");
                continue;
            }
        };
        let drawn = REC709.xy(lamp.rec709_drawn());
        assert!((x as f64 - drawn[0]).abs() < 1e-3 && (y as f64 - drawn[1]).abs() < 1e-3, "{name}: x {x:.4} y {y:.4}, the record's drawn {drawn:?}");
        let (h, m) = (oklab_hue(rgb.map(f64::from)).0, oklab_hue(lamp.rec709_unit()).0);
        assert!((h - m).abs() < 0.1, "{name}: Oklab hue {h:.2}, measured {m:.2}");
        eprintln!("car lamp master {name}: linear {rgb:?} -> x {x:.4} y {y:.4}, Oklab hue {h:.2} (measured {m:.2})");
    }
}
