//! (`--car-paint-master`; CM4 of Docs/CAR-MATERIALS-PLAN.md) The cars' paint as a
//! layered finish: a lacquer whose lobe takes the light it reflects out of the base
//! (the white furnace holds), a base coat of pigment and flakes in place of the mixed
//! metalness, the lacquer's own normal with orange peel near the camera, and the
//! flakes' glints from every light (the sun, the sky and the probes, the street
//! lamps), each a count of the flakes facing it over their mean.
//!
//! CM4 lands its lobes where SU1 (the shared surface-light plan) would own them: SU1
//! does not exist yet, so they go into the cars' copy of look_light.wgsl and
//! sky_light.wgsl alone. `splice` joins agents_car_paint.wgsl (the lobes' state and
//! functions) to that copy and puts six calls at six lines of it (`SPLICES`: the flake
//! layer, the sun's, the sky's and the lamps' glints, the coat's normal, the lacquer's
//! energy); agents.rs `agents_city_source_for` calls it where the car features are kept
//! and the car materials are on. The base coat's layer is agents_draw.wgsl's
//! `// sf:CAR_PAINT_DRAW` blocks, on with the car materials too, which the people's
//! module strips with the cars' light: a module holds both halves or neither.
//!
//! The city's, the props' and the people's modules never hold the paint: compiled into
//! them as dead code it took the city's street, blend and probe pipelines past Apple's
//! shader compiler (XPC_ERROR_CONNECTION_INTERRUPTED in the shared engine, 2026-12-17).
//! With the switch off look_light.wgsl and sky_light.wgsl are untouched and
//! agents_draw.wgsl's text is byte for byte the one before.
//!
//! Read when a pipeline is built, so it switches at a restart or a pipeline rebuild:
//! the resident lab's toggle `car_paint_master` rebuilds the agents' pipelines with it
//! for one side (`earth_ab --toggle car_paint_master=1`). The paint loads nothing of its
//! own (no binding, no texture): its records are constants in the WGSL. The fleet's
//! colour shares (eo-agents car_paint.rs) are drawn when the library is built, so they
//! follow the command-line switch alone, not the lab's toggle.

use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// (`--car-paint-master` / `--no-car-paint-master`; off by default) the layered paint.
pub fn set_car_paint_master(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The switch: the resident lab's toggle `car_paint_master` for the side being drawn
/// (`earth_ab --toggle car_paint_master=1`), else the process's.
pub fn car_paint_master() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::SCOPED_ON.with(|s| s.get()) {
        return on;
    }
    crate::lab::toggle_bool("car_paint_master", ON.load(Ordering::Relaxed))
}

/// `// sf:CAR_PAINT_DRAW` (agents_draw.wgsl): the switch, with the car materials.
pub(crate) fn draw_selected(f: &crate::look::ShaderFeatures) -> bool {
    car_paint_master() && f.car_materials
}

/// The cars' copy of the light takes the paint: the switch, the car features kept
/// (`strip_car_features` false) and the car materials on (as agents_draw's half).
pub(crate) fn cars_light(f: &crate::look::ShaderFeatures, strip_car_features: bool) -> bool {
    !strip_car_features && draw_selected(f)
}

/// The flake layer (look_light): after the base's F0, the pigment's share of the
/// diffuse and the flakes' own lobe (their F0; the binder's interface with the lacquer
/// reflects nothing, their indices match), in place of mixed metalness. Where dirt, a
/// sticker or a bared primer lies over part of the paint, that part is a dielectric of
/// its own (`lk_cp_bare`, 0 on a clean car: agents_draw.wgsl `ag_cp_settle`).
pub(crate) const FLAKE_AT: &str = "    var f0 = mix(vec3<f32>(0.04), s.albedo, s.metal);\n";
const FLAKE: &str = "    // (`--car-paint-master`) the base coat under the lacquer: pigment and flakes, and what lies\n    // over the paint off its own face (`lk_cp_bare`); selects, no branch (`ag_cp_settle`)\n    diffuse = diffuse * select(1.0, lk_cp_flake.y, lk_cp_on);\n    f0 = select(f0, s.albedo * lk_cp_flake.x + lk_cp_bare, lk_cp_on);\n";
/// The sun's glints (look_light), before the sun's specular is taken.
pub(crate) const SUN_AT: &str = "    var direct_s = key * lk_sun_ggx;\n";
const SUN: &str = "    lk_sun_ggx = lk_sun_ggx * lk_cp_sparkle(n, v, l, LK_CP_SUN_SR, 0u); // (`--car-paint-master`) the flakes' glints from the sun\n";
/// The sky's and the probes' glints (look_light): every flake sends some of them to the
/// eye, so a cell's count is all its flakes (and its mirrors').
pub(crate) const SKY_AT: &str = "        environment_spec = saturate(single_spec * surface_ms);\n    }\n";
const SKY: &str = "    environment_spec = environment_spec * lk_cp_among(lk_cp_glint(lk_cp_spark.y * vec2<f32>(1.0, lk_cp_mirror), 1u)); // (`--car-paint-master`) the flakes' glints from the sky and the probes\n";
/// The lacquer's normal with its orange peel (look_light; one of the two, `--pbr-maps`).
pub(crate) const COAT_N_AT: [&str; 2] = ["let coat_n = select(ng, n, lk_no_contact_shadow && !lk_coupe_lacquer);", "let coat_n = pbr_coat_n;"];
const COAT_N: [&str; 2] = ["let coat_n = lk_cp_tilt(select(ng, n, lk_no_contact_shadow && !lk_coupe_lacquer)); // (`--car-paint-master`) its orange peel", "let coat_n = lk_cp_tilt(pbr_coat_n); // (`--car-paint-master`) its orange peel"];
/// The lacquer takes out of the base what it reflects (look_light): its directional
/// albedo (the split sum's), not Schlick's F at the view, so a white base under it
/// returns what it gets (car_material_tests.rs, the white furnace). The base is scaled
/// on the line before the coat's occlusion, so the coat's own line (`(1 - sky_coat x
/// fcc)`) then leaves `(1 - sky_coat x E)`; the coat's two lines stay as written, and
/// `--car-rt`'s splice (agents.rs `CAR_RT_COAT_OCC_AT`, which takes both) still finds
/// them. Under the traced coat (F0 0.054) the base keeps that coat's Fresnel over the
/// plain coat's in the same ratio (within 1.5 % of its own albedo's).
pub(crate) const COAT_AT: &str = "        let coat_occ = select(ao, mix(mix(0.32, 1.0, spec_occ), 1.0, ssr.a), SF_REF_LOOKDEV);\n";
pub(crate) const COAT: &str = "        lit = lit * select(1.0, (1.0 - sky_coat * (0.04 * dfg_c.x + dfg_c.y)) / max(1.0 - sky_coat * fcc, 1e-4), lk_cp_on); // (`--car-paint-master`) the lacquer takes its directional albedo out of the base\n";
/// The lamps' glints (sky_light, the clusters' loop), before the coat's gather: each
/// lamp's lens a disc of SKY_CINE_SRC_STREET as the coat's bound takes it.
pub(crate) const LAMP_AT: &str = "            if (LK_GLASS_COAT && LK_COAT && SKY_CINE_FULL && sky_coat > 0.0) {\n";
const LAMP: &str = "            spec = spec * lk_cp_sparkle(n, v, l, LK_PI * SKY_CINE_SRC_STREET * SKY_CINE_SRC_STREET / max(d2, 1e-4), 2u + sky_clusters[base + k]); // (`--car-paint-master`) the flakes' glints from this lamp\n";

/// Each splice: its name, the line it finds (once) and what stands there after.
pub(crate) fn splices() -> Vec<(&'static str, &'static str, String)> {
    vec![
        ("the flake layer", FLAKE_AT, format!("{FLAKE_AT}{FLAKE}")),
        ("the sun's glints", SUN_AT, format!("{SUN}{SUN_AT}")),
        ("the sky's glints", SKY_AT, format!("{SKY_AT}{SKY}")),
        ("the lacquer's energy", COAT_AT, format!("{COAT}{COAT_AT}")),
        ("the lamps' glints", LAMP_AT, format!("{LAMP}{LAMP_AT}")),
    ]
}

/// The cars' copy of look_light and sky_light (`src`, the agents' city source) with the
/// paint's lobes: agents_car_paint.wgsl joined and the six calls put in. A line not
/// found once leaves its lobe out (named on stderr; tests hold every one).
pub(crate) fn splice(mut src: String) -> String {
    let mut missed = vec![];
    for (name, at, to) in splices() {
        if src.matches(at).count() == 1 {
            src = src.replacen(at, &to, 1);
        } else {
            missed.push(name);
        }
    }
    match COAT_N_AT.map(|at| src.matches(at).count()) {
        [1, 0] => src = src.replacen(COAT_N_AT[0], COAT_N[0], 1),
        [0, 1] => src = src.replacen(COAT_N_AT[1], COAT_N[1], 1),
        _ => missed.push("the coat's normal"),
    }
    if !missed.is_empty() {
        eprintln!("car paint: {} not found once in the cars' light; left out", missed.join(", "));
    }
    src.push('\n');
    src.push_str(crate::shader_src::live_wgsl!("agents_car_paint.wgsl"));
    src
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::look::{ShaderFeatures, ShadowLevels, city_shader_source_variant_probes, with_shader_features};
    use std::cell::Cell;
    use wgpu::naga;

    thread_local! {
        pub(super) static SCOPED_ON: Cell<Option<bool>> = const { Cell::new(None) };
    }

    /// The switch on this thread alone while `body` runs: lib tests run side by side.
    pub(crate) fn with_car_paint_master<R>(on: bool, body: impl FnOnce() -> R) -> R {
        let old = SCOPED_ON.with(|s| s.replace(Some(on)));
        struct Restore(Option<bool>);
        impl Drop for Restore {
            fn drop(&mut self) {
                SCOPED_ON.with(|s| s.set(self.0));
            }
        }
        let _restore = Restore(old);
        body()
    }

    /// Every line a splice finds is in look_light.wgsl or sky_light.wgsl once.
    #[test]
    fn car_paint_splices_find_their_lines_once() {
        let text = [crate::wgsl!("look_light.wgsl"), crate::wgsl!("sky_light.wgsl")].concat();
        for (name, at, _) in super::splices() {
            assert_eq!(text.matches(at).count(), 1, "{name}: {at:?}");
        }
        for at in super::COAT_N_AT {
            assert_eq!(text.matches(at).count(), 1, "the coat's normal: {at:?}");
        }
    }

    /// With the switch the paint compiles into the cars' module alone: the agents' module
    /// holds every lobe and validates (with the maps' coat normal and without); the
    /// city's, the props' and the people's light hold none of it; without the switch the
    /// agents' module holds none either.
    #[test]
    fn car_paint_compiles_into_the_cars_module_alone() {
        let lobes = ["fn lk_cp_sparkle(", "fn ag_cp_paint(", "f0 = select(f0, s.albedo * lk_cp_flake.x + lk_cp_bare, lk_cp_on);", "lk_cp_sparkle(n, v, l, LK_CP_SUN_SR, 0u)", "lk_cp_glint(lk_cp_spark.y * vec2<f32>(1.0, lk_cp_mirror), 1u)", "lk_cp_tilt(", "(1.0 - sky_coat * (0.04 * dfg_c.x + dfg_c.y)) / max(1.0 - sky_coat * fcc, 1e-4), lk_cp_on)", "2u + sky_clusters[base + k]"];
        with_car_paint_master(true, || {
            for pbr in [ShaderFeatures::ALL.pbr, ShaderFeatures::NONE.pbr] {
                with_shader_features(ShaderFeatures { pbr, ..ShaderFeatures::ALL }, || {
                    let agents = super::super::physical_materials_test_source();
                    for part in lobes {
                        assert!(agents.contains(part), "the agents' module holds {part}");
                    }
                    let module = naga::front::wgsl::parse_str(&agents).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&agents)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("the agents' module with the paint: {e:?}"));
                })
            }
            with_shader_features(ShaderFeatures::ALL, || {
                let others = [
                    ("city", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Full, ShadowLevels::Full, true)),
                    ("props", city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, ShadowLevels::Near, false)),
                    ("people's light", super::super::agents_city_source_for(true, true)),
                ];
                for (what, src) in others {
                    assert!(!src.contains("lk_cp_"), "the {what} module holds none of the paint's code");
                }
            })
        });
        with_car_paint_master(false, || {
            assert!(!with_shader_features(ShaderFeatures::ALL, super::super::physical_materials_test_source).contains("lk_cp_"));
        });
    }

    /// With the paint the cars' traced reflections (`--car-rt`, `--car-rt-maps`, on in the
    /// play look) still find every splice point in the cars' module, keep the paint's
    /// lobes and validate: a paint splice that moved one of theirs turned the traced cars
    /// off at start and failed the lab's rebuild.
    #[test]
    fn car_paint_keeps_the_traced_cars() {
        let f = ShaderFeatures {
            car_materials: true,
            car_reflections: true,
            car_finish: true,
            structures: true,
            tunnels: true,
            glass_rt: true,
            rt_reflect: true,
            unified_reflect: true,
            window_sunlight: true,
            rt_shadows: true,
            aaa_buildings: crate::look::AAA_ALL,
            car_rt: true,
            ..ShaderFeatures::ALL
        };
        with_car_paint_master(true, || {
            with_shader_features(f, || {
                let cars = super::super::physical_materials_test_source().replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
                assert!(cars.contains("lk_cp_on)"), "the cars' module holds the paint");
                let traced = [("--car-rt", super::super::car_rt_source(&cars)), ("--car-rt-maps", super::super::car_rt_maps_source(&cars))];
                for (what, src) in traced {
                    let src = src.unwrap_or_else(|| panic!("{what}: every splice point found with the paint"));
                    for part in ["/ max(1.0 - sky_coat * fcc, 1e-4), lk_cp_on)", "lk_cp_sparkle(n, v, l, LK_CP_SUN_SR, 0u)", "rad_c = ag_rt_coat("] {
                        assert_eq!(src.matches(part).count(), 1, "{what}: {part}");
                    }
                    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{what} with the paint: {e:?}"));
                }
            })
        });
    }
}
