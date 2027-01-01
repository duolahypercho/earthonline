//! `--one-lawn` without a graphics card: the off text, the on text's validity, the settings,
//! and the light of blades against ground, run on the CPU from the shaders' own functions
//! (wgsl_cpu.rs). `cargo test --release -p eo-render one_lawn -- --nocapture` prints the table.

use super::*;
use crate::look::{self, NATURE_ALL, ShaderFeatures};
use crate::wgsl_cpu::{Shader, V};
use wgpu::naga;

fn parse(src: &str) -> naga::Module {
    naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)))
}

fn validate(src: &str) {
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&parse(src))
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
}

fn play() -> ShaderFeatures {
    ShaderFeatures { nature: NATURE_ALL, clump_sward: true, ..ShaderFeatures::ALL }
}

#[test]
fn the_switch_is_off_unless_asked_and_the_last_wins() {
    assert!(!asked::<&str>(&[]));
    assert!(asked(&[SWITCH]));
    assert!(!asked(&[SWITCH, NO_SWITCH]));
    assert!(asked(&[NO_SWITCH, SWITCH]));
}

#[test]
fn off_the_shaders_hold_none_of_it_and_on_they_compile() {
    assert!(!on(), "the tests' command line has no {SWITCH}");
    for photoreal in [false, true] {
        crate::lawn_blades::sward::with_lawn_photoreal(photoreal, || {
            look::with_shader_features(play(), || {
                let draw = crate::lawn_blades::draw_wgsl();
                let culls = [crate::lawn_blades::cull_plain_wgsl(), crate::lawn_blades::cull_hzb_wgsl()];
                let city = look::city_shader_source();
                for off in [&draw, &culls[0], &culls[1], &city] {
                    for mark in ["ol_care", "ol_emit", "OL_GREEN", "gc_light"] {
                        assert!(!off.contains(mark), "{mark} without the switch");
                    }
                }
                let lit = blades(&draw);
                assert!(!lit.contains("let sun_self") && !lit.contains("let ao_near"));
                // the patched fragment lights the blade with the canopy model and nothing else
                for line in ["lk_no_contact_shadow = true;", "let gc = ol_blade_light(t_v, dot(v, n_terr), mu_sun, in.edge_info.x, distance(in.world, frame.cam_pos.xyz));", "s.albedo = in.leaf_alb;", "s.ao = gc.y;", "s.n = n_terr;", "lm_key_vis = gc.x;"] {
                    assert!(lit.contains(line), "{line}");
                }
                // the rosettes', clover's and wall stalks' own colours and the wall feet's shade stay
                for line in ["blade_kind = 3.0;", "let ros_base", "let clv_base", "wall_k * 0.65", "alb = ol_blade_albedo(fld, root.xz, kind_h, s3, ol_lane);"] {
                    assert!(lit.contains(line), "{line}");
                }
                validate(&lit);
                for c in &culls {
                    let c = cull(c);
                    validate(&c);
                    validate(&detail::fine_cull(&c));
                    // no tuft of the lowest set height is thrown away, the wall feet keep
                    // their own height, and the far lattice has its further tufts
                    assert!(!c.contains("h < 0.014") && !c.contains("sh < 0.014") && !c.contains("sh < 0.018"));
                    assert!(c.contains("mix(0.066, 0.116, h3) * h_boost, wall_foot)") && c.contains("var ol_pos"));
                }
                let g = ground(&city);
                assert!(g.contains("ol_emit = look.key.xyz"));
                validate(&g);
            });
        });
    }
}

/// The anchors are there once in the shader files as the city composes them (before the
/// features are cut).
#[test]
fn the_ground_s_anchors_are_in_draw_wgsl_as_it_is_written() {
    let g = ground(crate::wgsl!("draw.wgsl"));
    assert!(g.contains("ol_ground_albedo(f, p, fw, ol_lane)") && g.contains("ol_scan = vec4<f32>(p_alb, "));
}

/// Far away and without a scan the ground is the canopy's mean; near, a gap in the scan shows
/// the scan's own soil, and the scan's light and dark leave the mean where it was.
#[test]
fn the_floor_between_near_blades_is_the_scan_s_and_the_far_lawn_the_canopy_s() {
    let sh = shader();
    let (turf, soil) = ([0.05, 0.09, 0.03], [0.11, 0.10, 0.07]);
    let floor = |w: f32, cavity: f32, d: f32| {
        let scan = V::vec(&[soil[0], soil[1], soil[2], w]);
        sh.call("ol_floor", vec![V::vec(&turf), scan, V::F(cavity), V::F(d)]).unwrap().floats()
    };
    let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
    assert!(near(&floor(1.9, 0.4, 30.0), &turf), "far");
    assert!(near(&floor(0.0, 0.4, 2.0), &turf), "no scan");
    assert!(near(&floor(1.0, 0.74, 2.0), &turf), "the scan's grass at its mean light");
    let gap = floor(2.0, 0.74, 2.0);
    assert!((0..3).all(|i| (gap[i] - (turf[i] + 0.85 * (soil[i] - turf[i]))).abs() < 1e-5), "{gap:?}");
    let (dark, light) = (floor(1.0, 0.60, 2.0), floor(1.0, 0.88, 2.0));
    assert!((0..3).all(|i| dark[i] < turf[i] && ((dark[i] + light[i]) * 0.5 - turf[i]).abs() < 1e-5), "{dark:?} {light:?}");
}

#[test]
fn the_table_holds_the_mapped_uses_and_a_park_lawn_is_mown() {
    let park = care("park");
    assert!((0.03..=0.07).contains(&park.height_m), "{park:?}");
    assert!(park.cured < 0.2 && care("wild").cured > 0.8 && care("verge").cured > care("residential").cured);
    for of in ["park", "garden", "residential", "verge", "wild"] {
        assert!(table().uses.iter().any(|u| u.0 == of), "{of}");
    }
    assert_eq!(care("no such use"), drawn_care());
    let v: serde_json::Value = serde_json::from_str(include_str!("../data/lawn-care.json")).unwrap();
    for u in v["uses"].as_array().unwrap() {
        for k in ["height_m", "cured", "wear"] {
            assert!(u[k]["source"].as_str().is_some_and(|s| !s.is_empty()), "{} {k} has no source", u["use"]);
        }
    }
    // the turf is Trenholm's: r/g and b/g as --lawn-tone states them
    let g = table().green;
    assert!((g[0] / g[1] - 0.55).abs() < 0.02 && (g[2] / g[1] - 0.35).abs() < 0.02, "{g:?}");
}

#[test]
fn the_three_numbers_are_live_settings_with_units_ranges_and_the_table_s_defaults() {
    declare();
    {
        let s = eo_data::material_live::store();
        for (id, unit, lo, hi) in [(HEIGHT, "m", 0.02, 0.12), (COVER, "share", 0.2, 1.0), (DRYNESS, "share", 0.0, 1.0)] {
            let (r, p) = s.setting(id).unwrap_or_else(|| panic!("{id} in settings.json"));
            assert!(r.id == RECORD && s.is_drawn(RECORD) && !p.scopes.is_empty(), "{id}");
            assert_eq!((p.unit.as_deref(), p.bounds), (Some(unit), Some([lo, hi])), "{id}");
        }
    }
    assert_eq!(Live::own(), Live { height_m: drawn_care().height_m, cover: 1.0, dryness: drawn_care().cured });
    // what the shaders read back from the lanes, and with nothing set
    let sh = shader();
    for l in [Live::own(), Live { height_m: 0.032, cover: 0.4, dryness: 0.8 }] {
        let w = l.cull_lane();
        assert!((sh.call("ol_height", vec![V::F(w)]).unwrap().f() - l.height_m).abs() < 1e-4);
        assert!((sh.call("ol_cover", vec![V::F(w)]).unwrap().f() - l.cover).abs() < 1e-6);
        let got = sh.call("ol_care", vec![V::F(l.look_lane())]).unwrap().floats();
        assert!((got[0] - l.dryness).abs() < 1e-4 && (got[1] - l.cover).abs() < 1e-6, "{got:?}");
    }
    for dryness in [0.0, 1.0] {
        let got = sh.call("ol_care", vec![V::F(Live { height_m: 0.05, cover: 0.2, dryness }.look_lane())]).unwrap().floats();
        assert!((got[0] - dryness).abs() < 1e-4 && (got[1] - 0.2).abs() < 1e-6, "{got:?}");
    }
    assert_eq!(sh.call("ol_care", vec![V::F(0.0)]).unwrap().floats(), vec![drawn_care().cured, 1.0]);
    assert_eq!(sh.call("ol_height", vec![V::F(0.0)]).unwrap().f(), drawn_care().height_m);
}

/// The lane the draws read the live numbers from is nobody else's: every WGSL file takes the
/// look uniform's `veil_tint` by `.xyz`, and the sky uniform is not written at all.
#[test]
fn the_borrowed_lane_is_read_by_no_shader_and_the_sky_is_left_alone() {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "wgsl") {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let mut reads = 0;
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        if f.ends_with("one_lawn.wgsl") {
            continue;
        }
        // (the uniform's member; a local of the same name is not it)
        for (at, _) in text.match_indices("look.veil_tint") {
            let rest = &text[at + "look.veil_tint".len()..];
            assert!(rest.starts_with(".xyz"), "{} reads look.veil_tint{}", f.display(), &rest[..8]);
            reads += 1;
        }
    }
    assert!(reads > 0);
    assert!(!include_str!("sky.rs").contains("one_lawn"));
}

/// Emitted tufts a cell of one lattice at distance `d` (the shader's own count and ranks, with
/// the cull's `part < 0.08` drop).
fn emitted(sh: &Shader, near: bool, d: f32) -> f32 {
    let n = sh.call("ol_cell_count", vec![V::B(near), V::F(d)]).unwrap();
    let mut total = 0.0;
    for k in 0..6 {
        for i in 0..32 {
            let h = (i as f32 + 0.5) / 32.0;
            if sh.call("ol_present", vec![n.clone(), V::F(k as f32), V::F(h)]).unwrap().f() >= 0.08 {
                total += 1.0 / 32.0;
            }
        }
    }
    total
}

#[test]
fn the_two_lattices_hold_one_density_law_and_tufts_leave_one_by_one() {
    let sh = shader();
    let f = |name: &str, a: Vec<V>| sh.call(name, a).unwrap().f();
    let (near_m2, far_m2) = (1.0 / (0.105f32 * 0.105), 1.0 / (0.26f32 * 0.26));
    let mut last = f("ol_density", vec![V::F(0.0)]);
    assert!((last - 6.0 * near_m2).abs() < 0.1);
    for i in 1..440 {
        let d = i as f32 * 0.1;
        let want = f("ol_density", vec![V::F(d)]);
        let cells = |near| f("ol_cell_count", vec![V::B(near), V::F(d)]);
        assert!((cells(true) * near_m2 + cells(false) * far_m2 - want).abs() < 0.1, "{d} m");
        // no step: under 4 % from 0.1 m to the next
        assert!(want <= last && want > last * 0.96, "{d} m: {last} to {want}");
        last = want;
        // no lattice asks for more tufts than the cull can emit
        assert!(cells(true) <= 6.0 + 1e-3 && cells(false) <= 5.0, "{d} m: {} {}", cells(true), cells(false));
    }
}

/// The share of the view the drawn blades cover, by the cull's and the draw's own rules: tufts
/// a square metre, blades a tuft kept, their width, the far end's sinking (random leaves:
/// 1 - exp(-0.5 area / the view's cosine)). `thinned` false: every tuft and blade kept.
fn drawn_cover(sh: &Shader, d: f32, thinned: bool) -> f32 {
    let f = |name: &str, a: Vec<V>| sh.call(name, a).unwrap().f();
    let mu = EYE_M / (d * d + EYE_M * EYE_M).sqrt();
    let h = drawn_care().height_m;
    // four blades a tuft, mean width 0.58 of the base's (the draw's three segments)
    let area = if thinned {
        4.0 * f("ol_kept", vec![V::F(d)]) * f("ol_density", vec![V::F(d)]) * h * 2.0 * f("ol_half_w", vec![V::F(0.5), V::F(d)]) * 0.58 * (1.0 - smoothstep(30.0, 44.0, d))
    } else {
        4.0 * f("ol_density", vec![V::F(0.0)]) * h * 2.0 * (0.0033f32).max(d * 0.0007) * 0.58
    };
    1.0 - (-0.5 * area / mu).exp()
}

#[test]
fn the_cover_holds_with_distance_and_has_no_ring() {
    let sh = shader();
    let draw = crate::wgsl!("lawn_blades_clump_draw.wgsl");
    // `ol_kept` is the draw's own blade rank rule
    assert!(draw.contains("clamp(pow(thin_start / max(dist, thin_start), 0.78), 0.28, 1.0)") && draw.contains("flush_edge_w > 0.25 || wall_k > 0.25);"));
    let near = drawn_cover(&sh, 5.5, true);
    let mut last = drawn_cover(&sh, 1.0, true);
    for i in 1..=86 {
        let d = 1.0 + i as f32 * 0.5;
        let c = drawn_cover(&sh, d, true);
        assert!((c - last).abs() < 0.09, "{d} m: {last} to {c}");
        // (the pixel floor on a blade's width starts past 5 m and leaves a dip under 2 %)
        if d > 5.5 && d <= 30.0 {
            assert!(c >= near * 0.98, "{d} m: {c} under the {near} at 5.5 m");
        }
        last = c;
    }
    for d in DISTANCES {
        println!("{d:>4} m: blade cover {:.3} (unthinned {:.3})", drawn_cover(&sh, d, true), drawn_cover(&sh, d, false));
    }
}

/// The tufts in view stay under the cull's cap on an open flat lawn with nothing worn or
/// paved: eye 1.7 m, 56 degrees of height, up to a 32:9 picture, level to straight down.
#[test]
fn the_tufts_stay_under_the_cap() {
    let sh = shader();
    let cells = [(true, 0.105f32, 18.2f32), (false, 0.26, 44.0)];
    // emitted a square metre, every 0.25 m of distance
    let table: Vec<f32> = (0..=184)
        .map(|i| {
            let d = i as f32 * 0.25;
            cells.iter().map(|&(near, pitch, end)| if d <= end { emitted(&sh, near, d.max(14.5 * f32::from(!near))) / (pitch * pitch) } else { 0.0 }).sum()
        })
        .collect();
    let eye = glam::Vec3::new(0.0, EYE_M, 0.0);
    let mut most = (0.0f32, 0.0f32, 0.0f32);
    for aspect in [16.0f32 / 9.0, 21.0 / 9.0, 32.0 / 9.0] {
        for pitch in [0.0f32, -10.0, -20.0, -35.0, -60.0, -89.0] {
            let (s, c) = pitch.to_radians().sin_cos();
            let view = glam::camera::rh::view::look_to_mat4(eye, glam::Vec3::new(0.0, s, -c), glam::Vec3::Y);
            let planes = crate::camera::frustum_planes(glam::camera::rh::proj::directx::perspective(56f32.to_radians(), aspect, 4000.0, 0.1) * view);
            let step = 0.25f32;
            let mut total = 0.0;
            for i in -184..184 {
                for j in -184..184 {
                    let (x, z) = ((i as f32 + 0.5) * step, (j as f32 + 0.5) * step);
                    let root = glam::Vec3::new(x, 0.0, z);
                    let d = root.distance(eye);
                    if d < 45.9 && planes.iter().all(|p| p.truncate().dot(root + glam::Vec3::Y * 0.12) + p.w >= -0.36) {
                        total += table[(d * 4.0) as usize] * step * step;
                    }
                }
            }
            if total > most.0 {
                most = (total, aspect, pitch);
            }
            if pitch == -20.0 || pitch == 0.0 {
                println!("aspect {aspect:.2} pitch {pitch}: {total:.0} tufts");
            }
        }
    }
    println!("most tufts: {:.0} (aspect {:.2}, pitch {})", most.0, most.1, most.2);
    assert!(most.0 < 114_688.0 * 0.95, "{most:?}");
}

/// The functions alone (they bind nothing).
fn shader() -> Shader {
    Shader::new(parse(&format!("{}\n{}", crate::wgsl!("clump_sward.wgsl"), wgsl())))
}

/// The clump shader's own lines from `from` up to `to`.
fn lines<'a>(src: &'a str, from: &str, to: &str) -> &'a str {
    let a = src.find(from).unwrap_or_else(|| panic!("{from}"));
    let b = a + src[a..].find(to).unwrap_or_else(|| panic!("{to}"));
    &src[a..b]
}

/// Without the switch: the clump shader's darkening terms and blade tints, cut from its text
/// into functions (no scan: its texture paths cannot run here).
fn before() -> Shader {
    let draw = crate::wgsl!("lawn_blades_clump_draw.wgsl");
    let dark = lines(draw, "    let down_view = smoothstep(0.18, 0.70", "    // True 3D per-leaf normal");
    let sun = lines(draw, "    let sun_root_occ", "    var s: Surface;");
    let tint = lines(draw, "    var alb = cs_live_albedo(fld);", "    if (wall_k > 0.02 && blade_kind < 0.5) {");
    Shader::new(parse(&format!(
        "{}
fn old_terms(t_v: f32, crown_r: f32, sun_lean_dot: f32, mu: f32, s_vis: f32, sun_contrast: f32, fade_far: f32) -> vec3<f32> {{
    let n_terr = vec3<f32>(0.0, 1.0, 0.0);
    let v = vec3<f32>(0.0, mu, -sqrt(max(1.0 - mu * mu, 0.0)));
    let sun_l = vec3<f32>(0.0, 0.5, 0.866);
    let sun_vis = s_vis * sun_contrast;
    let side_u = 0.5;
    let flush_edge_w = 0.0;
    let wall_k = 0.0;
    let lush_ring = 0.0;
{dark}{sun}    return vec3<f32>(sun_self * dot(shade_lift, vec3<f32>(0.2126, 0.7152, 0.0722)), ao, 0.0);
}}
fn old_blade(p: vec2<f32>, t_v: f32, t_seed: f32, s2: f32, s3: f32, blade_kind: f32) -> vec3<f32> {{
    let fld = cs_field(p);
    let pbr_c = vec4<f32>(0.0);
    let pbr_valid = 0.0;
    let pbr_yellow = 0.0;
    let lush_ring = 0.0;
    let f_stress = fld.stress;
    let is_dirt_rim = false;
    let s1 = 0.5;
    let sdf_u = 0.5;
{tint}    return alb;
}}
fn old_straw_share(p: vec2<f32>) -> vec2<f32> {{
    let f = cs_field(p);
    let lush = smoothstep(0.42, 0.78, f.moisture) * (1.0 - smoothstep(0.04, 0.25, f.thin)) * (1.0 - smoothstep(0.18, 0.52, f.stress));
    let thatch = clamp(0.05 + 0.05 * f.stress + 0.06 * f.thin, 0.05, 0.22) * (1.0 - 0.55 * lush);
    return vec2<f32>(thatch, clamp((0.08 + 0.12 * f.stress + 0.14 * f.thin) * (1.0 - 0.48 * lush), 0.04, 0.88));
}}
fn old_ground(p: vec2<f32>, fw: f32, dist: f32) -> vec3<f32> {{
    let f = cs_field_filtered(p, fw);
    return cs_canopy_albedo(f, 0.5) * mix(1.0, 0.82, smoothstep(14.0, 30.0, dist) * (1.0 - f.bare * 0.72));
}}
",
        crate::wgsl!("clump_sward.wgsl")
    )))
}

/// A fixed stream of uniform numbers (the golden ratio's multiples).
fn u(i: usize, k: usize) -> f32 {
    let step = [0.754_877_7, 0.569_840_3, 0.618_034, 0.414_213_6, 0.732_050_8, 0.236_068][k];
    ((i as f64 + 1.0) * step).fract() as f32
}

#[derive(Clone, Copy)]
struct Sky {
    name: &'static str,
    /// Lux on a surface facing the sun, lux from the sky (INFERRED: clear noon, a low sun,
    /// an overcast day), the sun's elevation, and whether it stands before the eye.
    sun: f32,
    sky: f32,
    elevation: f32,
    toward: bool,
    /// Lux of a street lamp over the lawn (no canopy factor in the shaders: blades and
    /// ground take it by their albedo).
    lamp: f32,
}

const SKIES: [Sky; 6] = [
    Sky { name: "sun 60, toward", sun: 100_000.0, sky: 18_000.0, elevation: 60.0, toward: true, lamp: 0.0 },
    Sky { name: "sun 60, away", sun: 100_000.0, sky: 18_000.0, elevation: 60.0, toward: false, lamp: 0.0 },
    Sky { name: "sun 15, toward", sun: 45_000.0, sky: 9_000.0, elevation: 15.0, toward: true, lamp: 0.0 },
    Sky { name: "sun 15, away", sun: 45_000.0, sky: 9_000.0, elevation: 15.0, toward: false, lamp: 0.0 },
    Sky { name: "overcast", sun: 0.0, sky: 12_000.0, elevation: 45.0, toward: true, lamp: 0.0 },
    Sky { name: "lamp at night", sun: 0.0, sky: 0.0, elevation: 45.0, toward: true, lamp: 20.0 },
];
const DISTANCES: [f32; 12] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 45.0, 60.0];
const EYE_M: f32 = 1.7;
const PLACES: usize = 64;
const BLADES: usize = 10;

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn rgb(v: V) -> [f32; 3] {
    let f = v.floats();
    [f[0], f[1], f[2]]
}

/// The share of the view the drawn blades cover: after, `drawn_cover`; before, the diagnosis's
/// counts (2,177 blades/m2 near, 725 at 10 m, 360 at 13 m, 59 past 18 m) of 9 cm blades.
fn cover(d: f32, mu: f32, after: bool, sh: &Shader) -> f32 {
    if after {
        return drawn_cover(sh, d, true);
    }
    if d >= 45.0 {
        return 0.0;
    }
    let at = [(0.0, 2177.0), (4.0, 2177.0), (10.0, 725.0), (13.0, 360.0), (18.0, 59.0), (44.0, 59.0), (45.0, 0.0), (99.0, 0.0)];
    let i = at.iter().position(|p| p.0 >= d).unwrap().max(1);
    let ((a, x), (b, y)) = (at[i - 1], at[i]);
    let density = x + (y - x) * (d - a) / (b - a);
    1.0 - (-0.5 * density * 0.09 * 0.0066 * 0.6 / mu.max(0.03)).exp()
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// (mean blades-plus-gaps over mean ground: luminance, r, g, b; share of blade samples under
/// a fifth of the blades' mean)
/// `seen`: the blades weighted as a canopy of the turf's leaf area shows them (lower parts
/// hidden by the blades before them), which the software picture's own pixels agree with to a
/// few percent; else by their area alone (nothing hidden: printed, to show how much the result
/// rests on the weighting). Model results until a capture confirms them.
fn measure(sh: &Shader, old: &Shader, after: bool, sky: Sky, d: f32, seen: bool) -> ([f32; 4], f32) {
    let r = (d * d + EYE_M * EYE_M).sqrt();
    let mu = EYE_M / r;
    let e = sky.elevation.to_radians();
    let l = [0.0, e.sin(), if sky.toward { e.cos() } else { -e.cos() }];
    let v = [0.0, mu, -d / r];
    let fw = r * 0.001 / mu; // one pixel of 1080 lines, on the ground
    let h = drawn_care().height_m;
    let care = V::vec(&[drawn_care().cured, 1.0]);
    let trans = if after { rgb(sh.call("ol_trans", vec![V::vec(&v), V::vec(&l)]).unwrap()) } else { [0.0; 3] };
    let sun = sky.sun * l[1];
    let lit = |alb: [f32; 3], sun_k: f32, sky_k: f32, t: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| alb[c] * (sun * sun_k * (1.0 + t[c]) + sky.sky * sky_k + sky.lamp)) };
    let kv = sh.call("gc_k", vec![V::F(mu)]).unwrap().f();
    let lai = if seen { crate::lawn_blades::sward::light::LAI_PER_M as f32 * h } else { 1e-3 };
    let (mut blades, mut ground, mut weight) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
    let mut lumas: Vec<(f32, f32)> = Vec::new();
    for i in 0..PLACES {
        let p = V::vec(&[(u(i, 0) - 0.5) * 600.0, (u(i, 1) - 0.5) * 600.0]);
        let field = sh.call("cs_field", vec![p.clone()]).unwrap();
        let g = if after {
            let filtered = sh.call("cs_field_filtered", vec![p.clone(), V::F(fw)]).unwrap();
            let a = rgb(sh.call("ol_ground_albedo", vec![filtered, p.clone(), V::F(fw), care.clone()]).unwrap());
            lit(a, 1.0, 1.0, trans)
        } else {
            lit(rgb(old.call("old_ground", vec![p.clone(), V::F(fw), V::F(d)]).unwrap()), 1.0, 1.0, [0.0; 3])
        };
        for c in 0..3 {
            ground[c] += g[c] / PLACES as f32;
        }
        for j in 0..BLADES {
            let n = i * BLADES + j;
            let (t, pick, jitter) = (u(n, 2), u(n, 3), u(n, 4));
            // blades seen: a random canopy shows depth L as exp(-k_view L), tapering blades
            let w = 2.0 * (1.0 - t) * (-kv * lai * (1.0 - t) * (1.0 - t)).exp();
            let b = if after {
                let a = rgb(sh.call("ol_blade_albedo", vec![field.clone(), p.clone(), V::F(pick), V::F(jitter), care.clone()]).unwrap());
                let k = sh.call("ol_blade_light", vec![V::F(t), V::F(mu), V::F(l[1]), V::F(h), V::F(d)]).unwrap().floats();
                lit(a, k[0], k[1], trans)
            } else {
                let shares = old.call("old_straw_share", vec![p.clone()]).unwrap().floats();
                let kind = if pick < shares[0] { 2.0 } else if pick < shares[0] + shares[1] { 1.0 } else { 0.0 };
                let a = rgb(old.call("old_blade", vec![p.clone(), V::F(t), V::F(u(n, 0)), V::F(u(n, 1)), V::F(jitter), V::F(kind)]).unwrap());
                let contrast = if sky.sun > 0.0 { 1.0 } else { 0.0 };
                let s_vis = if sky.sun > 0.0 { 1.0 } else { 0.0 };
                let fade = smoothstep(13.0, 32.0, d);
                let k = old.call("old_terms", vec![V::F(t), V::F(u(n, 5)), V::F((u(n, 1) * std::f32::consts::TAU).cos()), V::F(mu), V::F(s_vis), V::F(contrast), V::F(fade)]).unwrap().floats();
                // (its `sun_self` multiplies the albedo, so the sky's light too)
                lit([a[0] * k[0], a[1] * k[0], a[2] * k[0]], 1.0, k[1], [0.0; 3])
            };
            for c in 0..3 {
                blades[c] += b[c] * w;
            }
            weight += w;
            lumas.push((luma(b), w));
        }
    }
    let blades = blades.map(|c| c / weight);
    let cov = cover(d, mu, after, sh);
    let mix: [f32; 3] = std::array::from_fn(|c| blades[c] * cov + ground[c] * (1.0 - cov));
    let mean = luma(blades);
    let dark: f32 = lumas.iter().filter(|x| x.0 < 0.2 * mean).fold(0.0, |a, x| a + x.1) / weight;
    ([luma(mix) / luma(ground), mix[0] / ground[0], mix[1] / ground[1], mix[2] / ground[2]], dark)
}

#[test]
fn the_blades_and_gaps_have_the_ground_s_light_and_colour_at_every_distance() {
    let (sh, old) = (shader(), before());
    let mut worst = (0.0f32, String::new());
    let mut dark_after = 0.0f32;
    println!("blades+gaps over ground (luminance r g b), dark share of blade pixels; before | after");
    for sky in SKIES {
        for d in DISTANCES {
            let (b, bd) = measure(&sh, &old, false, sky, d, true);
            let (a, ad) = measure(&sh, &old, true, sky, d, true);
            let (u, ud) = measure(&sh, &old, true, sky, d, false);
            println!("{:<15} {d:>4} m  after, by blade area alone {:.3} {:.3} {:.3} {:.3} dark {:.3}", sky.name, u[0], u[1], u[2], u[3], ud);

            println!(
                "{:<15} {d:>4} m  before {:.3} {:.3} {:.3} {:.3} dark {:.3} | after {:.3} {:.3} {:.3} {:.3} dark {:.3}",
                sky.name, b[0], b[1], b[2], b[3], bd, a[0], a[1], a[2], a[3], ad
            );
            dark_after = dark_after.max(ad);
            for x in a {
                if (x - 1.0).abs() > worst.0 {
                    worst = ((x - 1.0).abs(), format!("{} at {d} m: {a:?}", sky.name));
                }
            }
        }
    }
    println!("worst after: {:.4} ({}); most dark blade pixels after: {dark_after:.4}", worst.0, worst.1);
    assert!(worst.0 < 0.05, "{}", worst.1);
    assert!(dark_after < 0.01, "{dark_after}");
}

#[test]
fn the_feed_leaves_the_screen_s_occlusion_out_where_blades_stand() {
    // the feed as every launch composes it, and the blades that mark their pixels
    let plain = crate::light_field::shader_source();
    let lawn = field(&plain);
    assert!(!plain.contains("ol_scene") && lawn.contains("textureLoad(ol_scene,"));
    assert_eq!(lawn.replace("ol_open(hp, textureLoad(lf_ao_in, hp, 0))", "textureLoad(lf_ao_in, hp, 0)").strip_prefix(plain.as_str()).map(|rest| rest.contains("fn ol_open(")), Some(true), "one line and the helper");
    assert_eq!((BLADE_ALPHA * 512.0).fract(), 0.0);
    let slot = format!("@group(1) @binding({FIELD_BINDING})");
    assert_eq!((plain.matches(&slot).count(), lawn.matches(&slot).count()), (0, 1), "the slot was free");
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(&lawn).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&lawn)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
}

#[test]
fn lawn_detail_infill_is_bounded_and_local() {
    let sh = Shader::new(parse(detail::FILL));
    let fill = |d, a| sh.call("ol_fill", vec![V::F(d), V::F(a)]).unwrap().f();
    assert_eq!(fill(0.2, 0.), 0.);
    assert_eq!(fill(0.2, 1.), 3.);
    assert_eq!(fill(3.5, 1.), 0.);
    assert!(fill(1.6, 1.) > fill(2.1, 1.) && fill(2.1, 1.) > fill(3., 1.));
}

#[test]
fn lawn_detail_preserves_canopy_care_and_validates_the_material_shaders() {
    let sh = Shader::new(parse(&format!("{}\n{}",crate::wgsl!("clump_sward.wgsl"), detail::scoped(&wgsl()))));
    for step in 0..=63 {
        let amount=step as f32/63.;
        for care in [Live::own(),Live{height_m:0.05,cover:0.2,dryness:1.0}] {
            let lane=detail::pack(care.look_lane(),amount);
            let got=sh.call("ol_care",vec![V::F(lane)]).unwrap().floats();
            assert!((got[0]-care.dryness).abs()<=0.0005);
            assert!((got[1]-care.cover).abs()<0.00001);
            assert!((sh.call("ol_detail",vec![V::F(lane)]).unwrap().f()-amount).abs()<0.00001);
        }
    }
    look::with_shader_features(play(), || {
        let draw = blades(&crate::lawn_blades::draw_wgsl());
        validate(&detail::blades(&draw));
        for fine in [false, true] { validate(&detail::blade_shader(&draw,true,fine)); }
        for mask in [0, crate::pbr_pipeline::BIT_HEX_TILING] {
            crate::pbr_pipeline::with_mask(mask, || {
                let city = ground(&look::city_shader_source());
                validate(&look::sf_select(&detail::ground(&city)));
                for fine in [false, true] { validate(&look::sf_select(&detail::ground_shader(&city,true,fine))); }
            });
        }
    });
}
