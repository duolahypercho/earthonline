//! (`--sward-light`, off by default; with `--turf-sward`) The mown sward's light down a blade.
//!
//! The sward's drawn blades take the sun and the sky by the leaf area above the point
//! (Beer-Lambert through a canopy: Monsi and Saeki 1953; Campbell and Norman 1998, An
//! Introduction to Environmental Biophysics, chapter 15), and nothing else darkens them: the
//! painted root-to-tip tints, hand-set occlusion and added fill lights of the sward's blade
//! shader are replaced.
//!
//! - Leaf area index: FAO Irrigation and Drainage Paper 56 (Allen et al. 1998), Box 5, "for
//!   clipped grass a general equation for LAI is LAI = 24 h", h the height in metres
//!   (fao.org/4/x0490e/x0490e06.htm). h is the preset's mown height (data/turf-presets.json).
//! - Leaf angles: Campbell's ellipsoidal distribution, x = 0.7. Fitted here to Brougham 1958
//!   (Aust. J. Agric. Res. 9: 39-52, abstract): perennial ryegrass takes 95 % of the light at
//!   leaf area index 7.1 near midday in midsummer. The sun's zenith then is taken as 17 degrees
//!   (ASSUMED: the abstract gives none). The measure holds the leaves' own scattering, so
//!   none is added.
//! - Profile: a blade tapers to its tip, so the leaf area above height fraction t is
//!   LAI (1 - t)^2.
//!
//! The join with the ground: each term is divided by its mean over the blades the eye sees, so
//! a stand's mean light is 1 and its mean colour is the albedo the ground and the lawn past the
//! blades are drawn with (the preset's measured canopy albedo; the blades lose their
//! `leaf_gain`). Blades, floor and far lawn take one roughness. This is exact for the random
//! leaf model, not measured on the drawn pixels.
//!
//! Direct sun: applied only where the blades cast into no shadow map (no grass pages); with
//! pages the shadow map already does it.
//!
//! Live: `grass/canopy.lai_per_m` (eo-assets data/settings.json). Off: no shader text, buffer
//! size or frame differs.

use std::sync::OnceLock;

pub const SWITCH: &str = "--sward-light";
pub const NO_SWITCH: &str = "--no-sward-light";

/// Campbell's ellipsoidal leaf angle parameter (module doc).
pub const X: f64 = 0.7;
/// FAO-56 Box 5: leaf area index per metre of clipped grass height.
pub const LAI_PER_M: f64 = 24.0;
/// The lowest sun cosine the beam term follows: below it a few tips would take all of it.
pub const SUN_MU_MIN: f64 = 0.17;
pub const RECORD: &str = "grass/canopy";

/// Whether the command line asks for it (the last of the pair wins).
pub fn asked<S: AsRef<str>>(args: &[S]) -> bool {
    args.iter().rev().find_map(|a| match a.as_ref() {
        SWITCH => Some(true),
        NO_SWITCH => Some(false),
        _ => None,
    }) == Some(true)
}

pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()))
}

fn denominator() -> f64 {
    X + 1.774 * (X + 1.182).powf(-0.733)
}

/// Beam extinction per unit leaf area at zenith cosine `mu` (as `gc_k`).
pub fn extinction(mu: f64) -> f64 {
    let m = mu.clamp(0.05, 1.0);
    (X * X + (1.0 - m * m) / (m * m)).sqrt() / denominator()
}

/// The sky's three Gauss points over mu^2: (weight, extinction).
pub fn sky_nodes() -> [(f64, f64); 3] {
    let d = (3.0f64 / 5.0).sqrt() * 0.5;
    [(5.0 / 18.0, 0.5 - d), (8.0 / 18.0, 0.5), (5.0 / 18.0, 0.5 + d)].map(|(w, s): (f64, f64)| (w, extinction(s.sqrt())))
}

/// As `gc_share`.
pub fn share(k: f64, kv: f64, lai: f64, above: f64) -> f64 {
    let mean = kv / (kv + k) * (1.0 - (-(kv + k) * lai).exp()) / (1.0 - (-kv * lai).exp());
    (-k * above).exp() / mean
}

/// (sun, sky) at height fraction `t`, as `gc_light`.
pub fn light(t: f64, mu_view: f64, mu_sun: f64, lai: f64) -> (f64, f64) {
    let lai = lai.max(0.01);
    let above = lai * (1.0 - t) * (1.0 - t);
    let kv = extinction(mu_view);
    let sun = share(extinction(mu_sun.max(SUN_MU_MIN)), kv, lai, above);
    let sky = sky_nodes().iter().map(|&(w, k)| w * share(k, kv, lai, above)).sum();
    (sun, sky)
}

/// The live leaf area per metre of height (the shared settings).
pub fn lai_per_m() -> f32 {
    if eo_data::material_live::scoped_revision() == 0 {
        return LAI_PER_M as f32;
    }
    let mut s = eo_data::material_live::store();
    if s.add_settings().is_err() {
        return LAI_PER_M as f32;
    }
    s.resolve_number("grass/canopy.lai_per_m", &eo_data::scoped::Here::default(), LAI_PER_M).unwrap_or(LAI_PER_M) as f32
}

/// Say that the running renderer reads the record.
pub fn declare() {
    let mut s = eo_data::material_live::store();
    if s.add_settings().is_ok() {
        s.set_drawn(RECORD);
    }
}

fn swap(src: &str, anchor: &str, with: &str) -> String {
    assert!(src.matches(anchor).count() == 1, "--sward-light: the sward's shader changed, `{anchor}` is not there once");
    src.replacen(anchor, with, 1)
}

const CAVITY: &str = "            (*s).ao = (*s).ao * mix(1.0, cavity_ao, mk);\n";
const CROWN: &str = "            alb = alb * mix(1.0, crown_mod, mk);\n";

/// turf_sward.wgsl's ground and far lawn with the switch: no painted crevice shade or
/// occlusion (the measured canopy albedo holds the canopy's own shade already).
pub fn surface(src: &str) -> String {
    swap(&swap(src, CAVITY, ""), CROWN, "")
}

/// The blade's colour: the ground's own albedo at its clump, straw or green by the field's
/// share, so the mean over blades is `ts_albedo` (less its two noise terms).
const VERTEX: &str = "    {
        var a = select(green, pr.straw, bj < cure);
        if (TS_LAWN_MIX || TS_LAWN_PHOTOREAL) {
            let th = clamp(cure * 0.55 + fld.y * 0.35, 0.0, 1.0);
            a = mix(a, mix(pr.soil, pr.straw * 0.72, 0.35), th * select(0.24, 0.30, TS_LAWN_PHOTOREAL));
        }
        a = mix(a, pr.soil, smoothstep(0.68, 1.02, fld.y) * 0.45);
        if (TS_LAWN_PHOTOREAL) {
            a = a * mix(vec3<f32>(1.0), mix(vec3<f32>(0.91, 0.98, 0.93), vec3<f32>(1.07, 1.01, 0.82), tuft_sp), 0.55);
        }
        alb = a * mix(0.84, 1.16, sw_hb(seed, i, 0x17u));
    }
";

/// The fragment's light, over every hand-set term before it.
const FRAGMENT: &str = "    let gc = gc_light(t, dot(v, n_terr), l.y, sw_draw.light.x * pr.height_m);
    var gc_alb = in.albedo;
    if (is_floor) {
        let gp = TsPatch(preset, in.blade.y, 1.0e4);
        gc_alb = ts_albedo(ts_field(in.world.xz, gp), gp);
    }
    s.albedo = gc_alb;
    s.ao = select(gc.y, 1.0, is_floor);
    s.rough = mix(0.86, 0.95, pr.cure);
    m.params.x = s.rough;
    let gc_sun = select(gc.x, 1.0, is_floor || GC_CASTS);
    let gc_trans = ts_canopy_light(gc_alb, nb, v, l, 1.0, tp).trans;
    m.emissive = vec4<f32>(select(look.key.xyz * (s_vis / LK_PI) * gc_trans * gc_sun, vec3<f32>(0.0), is_floor) / max(lk_practical_gain(), 1e-4), 0.0);
    lm_key_vis = gc_sun;";

pub(crate) fn constants() -> String {
    let k = sky_nodes().map(|(_, k)| k);
    format!(
        "\nconst GC_X: f32 = {X:?};\nconst GC_DEN: f32 = {:?};\nconst GC_SKY_K: vec3<f32> = vec3<f32>({:?}, {:?}, {:?});\nconst GC_SUN_MU_MIN: f32 = {SUN_MU_MIN:?};\nconst GC_CASTS: bool = false;\n",
        denominator() as f32,
        k[0] as f32,
        k[1] as f32,
        k[2] as f32,
    )
}

/// The sward's draw source with the switch.
pub fn draw(src: &str) -> String {
    let s = swap(src, "    out.albedo = alb;\n", &format!("{VERTEX}    out.albedo = alb;\n"));
    let s = swap(&s, "    lm_key_vis = c.sun;", FRAGMENT);
    let s = swap(&s, "    clock: vec4<f32>,\n};", "    clock: vec4<f32>,\n    // x the leaf area index per metre of blade height\n    light: vec4<f32>,\n};");
    format!("{s}{}{}", constants(), crate::wgsl!("lawn_blades_sward_light.wgsl"))
}

/// The draw source where the blades cast into the sun's shadow maps.
pub fn casting(src: String) -> String {
    swap(&src, "const GC_CASTS: bool = false;", "const GC_CASTS: bool = true;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked_and_the_last_wins() {
        assert!(!asked::<&str>(&[]));
        assert!(asked(&[SWITCH]));
        assert!(!asked(&[SWITCH, NO_SWITCH]));
    }

    #[test]
    fn the_leaf_angles_give_brougham_s_ryegrass() {
        let measured = -(0.05f64).ln() / 7.1;
        let k = extinction(17f64.to_radians().cos());
        assert!((k / measured - 1.0).abs() < 0.01, "{k} against {measured}");
    }

    #[test]
    fn three_points_are_the_sky_s_integral() {
        for lai in [0.3, 1.32, 1.56, 2.16, 3.0] {
            let n = 4000;
            let fine: f64 = (0..n).map(|i| (-extinction(((i as f64 + 0.5) / n as f64).sqrt()) * lai).exp()).sum::<f64>() / n as f64;
            let three: f64 = sky_nodes().iter().map(|&(w, k)| w * (-k * lai).exp()).sum();
            assert!((three - fine).abs() < 0.01, "lai {lai}: {three} against {fine}");
        }
    }

    #[test]
    fn root_over_tip_is_beer_lambert() {
        let lai = LAI_PER_M * 0.065;
        for mu_sun in [0.3, 0.7, 1.0] {
            let (root, tip) = (light(0.0, 0.8, mu_sun, lai), light(1.0, 0.8, mu_sun, lai));
            assert!((root.0 / tip.0 - (-extinction(mu_sun) * lai).exp()).abs() < 1e-9);
            let sky: f64 = sky_nodes().iter().map(|&(w, k)| w * (-k * lai).exp()).sum::<f64>();
            // (each sky point is divided by its own mean, so the ratio is below the plain
            // integral's: the low sky reaches the root less)
            assert!(root.1 < tip.1 && root.1 / tip.1 > 0.5 * sky && root.1 / tip.1 < 1.5 * sky);
        }
    }

    /// The hand-over: over the blades the eye sees in a random leaf canopy, the mean of each
    /// term is 1, the light the ground between the blades and the lawn past them take.
    #[test]
    fn a_stand_s_mean_light_is_the_ground_s() {
        for h in [0.055, 0.065, 0.09] {
            let lai = LAI_PER_M * h;
            for mu_view in [0.1, 0.5, 1.0] {
                for mu_sun in [0.2, 0.6, 1.0] {
                    let kv = extinction(mu_view);
                    let (n, mut sum, mut weight) = (4000, [0.0f64; 2], 0.0);
                    for i in 0..n {
                        let above = (i as f64 + 0.5) / n as f64 * lai;
                        let w = kv * (-kv * above).exp();
                        let (sun, sky) = light(1.0 - (above / lai).sqrt(), mu_view, mu_sun, lai);
                        sum[0] += w * sun;
                        sum[1] += w * sky;
                        weight += w;
                    }
                    for s in sum {
                        assert!((s / weight - 1.0).abs() < 1e-3, "h {h}, view {mu_view}, sun {mu_sun}: {}", s / weight);
                    }
                }
            }
        }
    }

    /// The noise terms of `ts_albedo` the blades leave out (thatch up to +0.30 of its field,
    /// soil's ragged edge) move the albedo's luminance by little: soil and thatch are about
    /// as bright as the green.
    #[test]
    fn what_the_blades_leave_out_of_the_ground_s_albedo_is_small() {
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for p in super::super::presets() {
            let (green, straw, soil) = (p.colour("green"), p.colour("straw"), p.colour("soil"));
            let thatch: [f32; 3] = std::array::from_fn(|i| soil[i] + (straw[i] * 0.72 - soil[i]) * 0.35);
            let moved = 0.30 * 0.30 * (luma(thatch) - luma(green)).abs();
            assert!(moved / luma(green) < 0.05, "{}: {}", p.name, moved / luma(green));
        }
    }

    fn city_and_draw() -> String {
        let f = crate::look::ShaderFeatures { nature: crate::look::NATURE_ALL, turf_sward: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, super::super::draw_wgsl)
    }

    fn validate(src: &str, lit: bool) {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        let layout = super::super::draw_uniform(lit);
        let (uniform, _) = module.global_variables.iter().find(|(_, var)| {
            var.binding.is_some_and(|b| b.group == 2 && b.binding == layout.binding)
        }).unwrap();
        for (i, ep) in module.entry_points.iter().enumerate() {
            if info.get_entry_point(i)[uniform].is_empty() { continue; }
            let stage = match ep.stage {
                naga::ShaderStage::Vertex => wgpu::ShaderStages::VERTEX,
                naga::ShaderStage::Fragment => wgpu::ShaderStages::FRAGMENT,
                _ => panic!("unexpected draw uniform use in {}", ep.name),
            };
            assert!(layout.visibility.contains(stage), "{} cannot see the draw uniform, lit={lit}", ep.name);
        }
    }

    #[test]
    fn off_the_sward_s_shaders_hold_none_of_it_and_on_they_compile() {
        assert!(!on(), "the tests' command line has no {SWITCH}");
        for photoreal in [false, true] {
            super::super::with_lawn_photoreal(photoreal, || {
                let off = city_and_draw();
                assert!(!off.contains("gc_light") && !off.contains("GC_CASTS") && off.contains(CAVITY.trim()) && off.contains("    lm_key_vis = c.sun;"));
                let lit = surface(&draw(&off));
                assert!(!lit.contains(CAVITY.trim()) && !lit.contains(CROWN.trim()) && !lit.contains("    lm_key_vis = c.sun;"));
                validate(&off, false);
                validate(&lit, true);
                validate(&casting(lit), true);
            });
        }
    }

    #[test]
    fn the_leaf_area_per_metre_is_a_live_setting_with_the_published_default() {
        declare();
        let s = eo_data::material_live::store();
        let (r, p) = s.setting("grass/canopy.lai_per_m").expect("in settings.json");
        assert!(r.id == RECORD && s.is_drawn(RECORD) && !p.scopes.is_empty());
        let v = s.resolve_number("grass/canopy.lai_per_m", &eo_data::scoped::Here::default(), 0.0).unwrap();
        assert_eq!(v, LAI_PER_M);
    }
}
