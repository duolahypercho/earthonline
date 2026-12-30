//! (`--car-split`; CM1 of Docs/CAR-MATERIALS-PLAN.md) The cars' colour pipelines
//! specialised to the materials each one draws.
//!
//! A car is drawn per mesh: one command a list draws every material of the body
//! (each vertex carries its material, `AgentVertex::tag`), so the cars' module
//! (`AG_PIPE` 1) holds every material family's code. With the switch each car
//! pipeline is compiled for the materials its own draws can hold: the camera's
//! opaque list (`agent-opaque`, `agent-car-receiver`, `agent-opaque-car-rt`) and
//! its blended list (`agent-glass`, `agent-glass-car-rt`) are scanned once at
//! attach (every index of the vehicle meshes' ranges, the material each vertex
//! names), and the module's `AG_FAM_*` constants (agents_draw.wgsl) say which
//! kinds of material occur. A kind's constant is `false` only when no material
//! the pipeline draws is of that kind, so the code it guards could never run
//! there: the guard compiles it out and leaves every pixel as it was (the guards
//! only add `false &&` before a test that was already false for every pixel).
//! Without the switch the constants keep their defaults (all `true`) and the
//! module is the one before. Without a car-only module (a library whose vehicle
//! meshes do not all come before the people's: the play look's city) the mixed
//! module's `agent-opaque` and `agent-glass` are specialised the same way over
//! every agent mesh. Exact guards still let Metal move a few quad-edge pixels of
//! the mixed opaque list by one f16 step (tests/car_split.rs).
//!
//! Kinds read from what a material is once shaded, so a flag the shader adds is
//! counted: roles 1, 2 and 6 (glass, tinted glass, lens) and the coupe's lamp
//! cover (`layer` -5) gain `F_GLASS` and `F_THIN_GLASS` in agents_draw.wgsl. A
//! material's `params.w` (its master family) can change per car
//! (`ag_vehicle_instance`), so no kind keys on it; flags, role and layer cannot.

use eo_agents::library::Library;
use eo_agents::{AgentMaterial, F_BLEND, F_GLASS, F_THIN_GLASS, M_BRAKE, M_DRL, M_HEAD, M_INDICATOR, M_PAINT, M_REVERSE, M_TAIL};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// (`--car-split` / `--no-car-split`; off by default) Compile each car pipeline for
/// the materials it draws. Read when the agents attach.
pub fn set_car_split(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// The switch, or the shared engine's per-side lab toggle `car_split` (eo-render lab.rs,
/// only in the live engine) when a job sets it.
pub fn car_split() -> bool {
    crate::lab::toggle_bool("car_split", ON.load(Ordering::Relaxed))
}

/// The lamp flags (agents_draw.wgsl `lamp`).
pub const LAMP_FLAGS: u32 = eo_agents::automotive::M_MARKER | M_TAIL | M_BRAKE | M_INDICATOR | M_HEAD | M_DRL | M_REVERSE;
/// eo-agents vehicles.rs `M_ROLE_SHIFT` (agents_draw.wgsl `AG_ROLE_SHIFT`).
const ROLE_SHIFT: u32 = 20;
const ROLE_GLASS: u32 = 1;
const ROLE_GLASS_TINT: u32 = 2;
const ROLE_LENS: u32 = 6;

/// What the materials a pipeline draws can be (a union over its draws).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kinds(pub u32);

impl Kinds {
    /// `M_PAINT`.
    pub const PAINT: u32 = 1 << 0;
    /// A lamp flag (`LAMP_FLAGS`).
    pub const LAMP: u32 = 1 << 1;
    /// `F_GLASS`, as stored or as the shader sets it.
    pub const GLASS: u32 = 1 << 2;
    /// `F_THIN_GLASS`, as stored or as the shader sets it.
    pub const THIN: u32 = 1 << 3;
    /// `F_BLEND` (never set by the shader).
    pub const BLEND: u32 = 1 << 4;
    /// Not `F_BLEND`.
    pub const OPAQUE: u32 = 1 << 5;
    /// Role `r` (0..15) at bit `ROLES + r`.
    pub const ROLES: u32 = 16;
    pub const NONE: Kinds = Kinds(0);
    pub const ALL: Kinds = Kinds(u32::MAX);

    pub fn of(m: &AgentMaterial) -> Kinds {
        let role = (m.flags >> ROLE_SHIFT) & 15;
        let glassy = matches!(role, ROLE_GLASS | ROLE_GLASS_TINT | ROLE_LENS) || m.layer == -5;
        let mut k = 1 << (Self::ROLES + role);
        if m.flags & M_PAINT != 0 {
            k |= Self::PAINT;
        }
        if m.flags & LAMP_FLAGS != 0 {
            k |= Self::LAMP;
        }
        if m.flags & F_GLASS != 0 || glassy {
            k |= Self::GLASS;
        }
        // agents_draw.wgsl adds F_THIN_GLASS only to a material it treats as glass.
        if m.flags & F_THIN_GLASS != 0 || m.flags & F_GLASS != 0 || glassy {
            k |= Self::THIN;
        }
        k |= if m.flags & F_BLEND != 0 { Self::BLEND } else { Self::OPAQUE };
        Kinds(k)
    }

    pub fn has(self, bits: u32) -> bool {
        self.0 & bits != 0
    }

    pub fn role(self, r: u32) -> bool {
        self.has(1 << (Self::ROLES + r))
    }

    pub fn roles(self) -> u32 {
        self.0 >> Self::ROLES
    }

    pub fn union(self, o: Kinds) -> Kinds {
        Kinds(self.0 | o.0)
    }

    /// The module's constants for these kinds (agents_draw.wgsl's defaults first).
    pub fn constants(self) -> [(&'static str, String); 7] {
        let b = |name: &str, bit: u32| format!("const {name}: bool = {};", self.has(bit));
        [
            (DEFAULTS[0], b("AG_FAM_PAINT", Self::PAINT)),
            (DEFAULTS[1], b("AG_FAM_LAMP", Self::LAMP)),
            (DEFAULTS[2], b("AG_FAM_GLASS", Self::GLASS)),
            (DEFAULTS[3], b("AG_FAM_THIN", Self::THIN)),
            (DEFAULTS[4], b("AG_FAM_BLEND", Self::BLEND)),
            (DEFAULTS[5], b("AG_FAM_OPAQUE", Self::OPAQUE)),
            (DEFAULTS[6], format!("const AG_FAM_ROLES: u32 = {:#x}u;", self.roles() & 0xffff)),
        ]
    }

    /// For the log: the kinds by name, the roles by number.
    pub fn describe(self) -> String {
        let names = [(Self::PAINT, "paint"), (Self::LAMP, "lamp"), (Self::GLASS, "glass"), (Self::THIN, "thin"), (Self::BLEND, "blend"), (Self::OPAQUE, "opaque")];
        let mut s: Vec<String> = names.iter().filter(|(b, _)| self.has(*b)).map(|(_, n)| n.to_string()).collect();
        let roles: Vec<String> = (0..16).filter(|&r| self.role(r)).map(|r| r.to_string()).collect();
        s.push(format!("roles [{}]", roles.join(",")));
        s.join(" ")
    }
}

/// agents_draw.wgsl's defaults, each once in the module (all kinds: the shader as before).
const DEFAULTS: [&str; 7] = [
    "const AG_FAM_PAINT: bool = true;",
    "const AG_FAM_LAMP: bool = true;",
    "const AG_FAM_GLASS: bool = true;",
    "const AG_FAM_THIN: bool = true;",
    "const AG_FAM_BLEND: bool = true;",
    "const AG_FAM_OPAQUE: bool = true;",
    "const AG_FAM_ROLES: u32 = 0xffffu;",
];

/// `look_light`'s tests of the shaded material's flags, each read through the
/// kinds' constants (agents_draw.wgsl `ag_fam_*`): the same value for every
/// material the pipeline draws.
const LIGHT_TESTS: [(&str, &str); 6] = [
    ("(m.flags & F_BLEND) != 0u", "ag_fam_blend(m.flags)"),
    ("(m.flags & F_BLEND) == 0u", "!ag_fam_blend(m.flags)"),
    ("(m.flags & F_GLASS) != 0u", "ag_fam_glass(m.flags)"),
    ("(m.flags & F_GLASS) == 0u", "!ag_fam_glass(m.flags)"),
    ("(m.flags & F_THIN_GLASS) != 0u", "ag_fam_thin(m.flags)"),
    ("(m.flags & F_THIN_GLASS) == 0u", "!ag_fam_thin(m.flags)"),
];

/// The cars' module `src` compiled for `kinds`: the constants set and
/// `look_light`'s flag tests read through them. Also how many tests it rewrote.
/// None when a default or `look_light` is not found once (a shader changed under
/// it): the caller then keeps the module as it is.
pub fn specialise(src: &str, kinds: Kinds) -> Option<(String, usize)> {
    let mut s = src.to_string();
    for (from, to) in kinds.constants() {
        if s.matches(from).count() != 1 {
            return None;
        }
        s = s.replacen(from, &to, 1);
    }
    const LIGHT: &str = "\nfn look_light(s_in: Surface, m: Material,";
    if s.matches(LIGHT).count() != 1 {
        return None;
    }
    let start = s.find(LIGHT)? + 1;
    let len = s[start..].find("\n}\n")? + 3;
    let mut body = s[start..start + len].to_string();
    let mut n = 0;
    for (from, to) in LIGHT_TESTS {
        n += body.matches(from).count();
        body = body.replace(from, to);
    }
    s.replace_range(start..start + len, &body);
    Some((s, n))
}

/// The kinds of the materials the meshes `meshes` draw in their opaque and their
/// blended ranges (every index looked up: a vertex names its material). ALL for
/// a list with an index or a material out of range (nothing specialised).
pub fn list_kinds(lib: &Library, meshes: std::ops::Range<u32>) -> (Kinds, Kinds) {
    let per: Vec<Kinds> = lib.materials.iter().map(Kinds::of).collect();
    let scan = |first: u32, count: u32, base: i32| -> Option<Kinds> {
        let mut k = Kinds::NONE;
        for &i in lib.indices.get(first as usize..(first + count) as usize)? {
            let v = lib.vertices.get(usize::try_from(base + i as i32).ok()?)?;
            k = k.union(*per.get((v.tag & 0xffff) as usize)?);
        }
        Some(k)
    };
    let (mut opaque, mut glass) = (Some(Kinds::NONE), Some(Kinds::NONE));
    for m in meshes {
        let Some(gm) = lib.meshes.get(m as usize) else { return (Kinds::ALL, Kinds::ALL) };
        opaque = opaque.zip(scan(gm.first_index, gm.index_count, gm.base_vertex)).map(|(a, b)| a.union(b));
        glass = glass.zip(scan(gm.glass_first, gm.glass_count, gm.base_vertex)).map(|(a, b)| a.union(b));
    }
    (opaque.unwrap_or(Kinds::ALL), glass.unwrap_or(Kinds::ALL))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mat(flags: u32, layer: i32) -> AgentMaterial {
        AgentMaterial { flags, layer, ..Default::default() }
    }

    #[test]
    fn kinds_count_the_flags_the_shader_adds() {
        let paint = Kinds::of(&mat(M_PAINT, -1));
        assert!(paint.has(Kinds::PAINT | Kinds::OPAQUE) && !paint.has(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | Kinds::LAMP));
        assert!(paint.role(0) && !paint.role(1));
        // a lens without F_GLASS becomes glass in `ag_car_prepare`
        let lens = Kinds::of(&mat(ROLE_LENS << ROLE_SHIFT, -1));
        assert!(lens.has(Kinds::GLASS) && lens.has(Kinds::THIN) && lens.role(ROLE_LENS));
        // the coupe's lamp cover (layer -5) becomes thin glass in `ag_shade`
        assert!(Kinds::of(&mat(0, -5)).has(Kinds::GLASS | Kinds::THIN));
        let tail = Kinds::of(&mat(M_TAIL | F_BLEND, -1));
        assert!(tail.has(Kinds::LAMP | Kinds::BLEND) && !tail.has(Kinds::OPAQUE));
    }

    #[test]
    fn specialise_sets_the_constants_and_reads_look_light_through_them() {
        let src = format!(
            "{}\nfn look_light(s_in: Surface, m: Material, v: vec3<f32>) -> vec4<f32> {{\n    let a = (m.flags & F_BLEND) != 0u;\n    let b = (m.flags & F_GLASS) == 0u;\n}}\nfn other(m: Material) {{ let c = (m.flags & F_BLEND) != 0u; }}\n",
            DEFAULTS.join("\n")
        );
        let (out, n) = specialise(&src, Kinds(Kinds::OPAQUE | Kinds::PAINT | 1 << (Kinds::ROLES + 9))).unwrap();
        assert_eq!(n, 2);
        assert!(out.contains("const AG_FAM_PAINT: bool = true;") && out.contains("const AG_FAM_BLEND: bool = false;"));
        assert!(out.contains("const AG_FAM_ROLES: u32 = 0x200u;"));
        assert!(out.contains("let a = ag_fam_blend(m.flags);") && out.contains("let b = !ag_fam_glass(m.flags);"));
        // outside look_light nothing changes
        assert!(out.contains("fn other(m: Material) { let c = (m.flags & F_BLEND) != 0u; }"));
        // all kinds: the constants as they were
        let (all, _) = specialise(&src, Kinds::ALL).unwrap();
        for d in DEFAULTS {
            assert!(all.contains(d), "{d}");
        }
        assert!(specialise("fn nothing() {}", Kinds::ALL).is_none());
    }

    /// The cars' module (`AG_PIPE` 1) as agents.rs composes it, in the play look's set with
    /// `--car-lamps` and `--car-wet` too: each list's specialisation validates, keeps every
    /// `--car-rt` splice point, and its MSL is written (naga; sizes printed for the plan).
    #[test]
    fn specialised_car_modules_validate_and_keep_the_traced_splices() {
        let f = crate::look::ShaderFeatures {
            car_materials: true,
            car_reflections: true,
            car_finish: true,
            car_lamps: true,
            car_wet: true,
            car_signals: true,
            structures: true,
            tunnels: true,
            glass_rt: true,
            rt_reflect: true,
            unified_reflect: true,
            window_sunlight: true,
            rt_shadows: true,
            aaa_buildings: crate::look::AAA_ALL,
            car_rt: true,
            ..crate::look::ShaderFeatures::ALL
        };
        crate::look::with_shader_features(f, || {
            let cars = format!(
                "{}\nconst SF_PEOPLE_SHADING: bool = false;\nconst SF_PEOPLE_BOUNCE: bool = false;\nconst SF_PEOPLE_LAMPS: bool = false;\n{}\n{}\n{}\n{}\n{}",
                super::super::agents_city_source_for(false, false),
                super::super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                crate::look::sf_select(crate::wgsl!("agents_draw.wgsl")),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            )
            .replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1);
            let role = |r: u32| 1u32 << (Kinds::ROLES + r);
            let opaque = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
            let glass = Kinds(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | role(1) | role(2) | role(6));
            let msl = |src: &str| -> usize {
                let m = wgpu::naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                let info = wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
                // wgpu builds naga's Metal writer on Apple targets only: elsewhere the WGSL is checked alone.
                #[cfg(target_os = "macos")]
                {
                    let opts = wgpu::naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                    return wgpu::naga::back::msl::write_string(&m, &info, &opts, &Default::default()).map(|(s, _)| s.len()).unwrap_or(0);
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = &info;
                    0
                }
            };
            let before = msl(&cars);
            for (name, kinds) in [("opaque", opaque), ("glass", glass), ("all", Kinds::ALL)] {
                let (src, n) = specialise(&cars, kinds).expect("every constant and look_light found");
                assert!(n > 0, "{name}: look_light's flag tests read through the kinds");
                let size = msl(&src);
                eprintln!("car split ({name}: {}): {n} look_light tests; WGSL {} KB, MSL {} KB (one module: MSL {} KB)", kinds.describe(), src.len() / 1024, size / 1024, before / 1024);
                let rt = super::super::car_rt_source(&src).expect("every --car-rt splice point found");
                let maps = super::super::car_rt_maps_source(&src).expect("every --car-rt-maps splice point found");
                for s in [&rt, &maps] {
                    let m = wgpu::naga::front::wgsl::parse_str(s).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(s)));
                    wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
                }
            }
        });
    }

    /// Without a car-only module the mixed module (every agent, `AG_PIPE` 0, rail on)
    /// is specialised per list the same way, and each list's module validates.
    #[test]
    fn specialised_mixed_modules_validate() {
        let f = crate::look::ShaderFeatures { car_materials: true, car_reflections: true, car_finish: true, car_lamps: true, car_wet: true, ..crate::look::ShaderFeatures::ALL };
        crate::look::with_shader_features(f, || {
            let mixed = format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}",
                super::super::agents_city_source(),
                super::super::people_shading_wgsl(),
                super::super::car_wgsl(),
                crate::wgsl!("agents_types.wgsl"),
                crate::wgsl!("agents_common.wgsl"),
                super::super::rail_variant(super::super::draw_source(false), true),
                crate::look::sf_select(crate::wgsl!("sky_velocity.wgsl")),
            );
            let role = |r: u32| 1u32 << (Kinds::ROLES + r);
            let opaque = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
            let glass = Kinds(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | role(0) | role(1) | role(2) | role(6));
            for (name, kinds) in [("opaque", opaque), ("glass", glass)] {
                let (src, n) = specialise(&mixed, kinds).expect("every constant and look_light found in the mixed module");
                assert!(n > 0, "{name}: look_light's flag tests read through the kinds");
                let m = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
                eprintln!("car split (mixed module, {name}: {}): {n} look_light tests; WGSL {} KB", kinds.describe(), src.len() / 1024);
            }
        });
    }
}

/// `--car-day-glass` and `--car-fleet-finish` in the modules of `together`, and what they give.
#[cfg(test)]
#[path = "agents_car_look_tests.rs"]
mod look_tests;
#[cfg(test)]
#[path = "agents_bus_livery_tests.rs"]
mod bus_livery_tests;

/// The seven car switches together (paint, glass, lamps, wheels, wear, damage, stickers):
/// the cars' module as agents.rs composes it with none, each, every pair and all of them.
/// (tests) `f` with the cars' look switches on this thread alone: `bits` as `together::NAMES`,
/// `look` the dark cabins, the fleet's finish and the sharp reflections.
#[cfg(test)]
pub(crate) fn with_car_switches<T>(bits: u32, look: bool, f: impl FnOnce() -> T) -> T {
    together::with(bits, || super::with_car_look(look, look, || crate::rt_reflect::mirror::with_enabled(look, f)))
}

#[cfg(test)]
mod together {
    use super::*;
    use crate::look::{ShaderFeatures, sf_select, with_shader_features};
    use wgpu::naga;

    const NAMES: [&str; 7] = ["paint", "glass", "lamp", "wheel", "wear", "damage", "decals"];
    pub(super) const GLASS: u32 = 2;
    const DAMAGE: u32 = 32;
    pub(super) const ALL: u32 = 127;

    pub(super) fn name(bits: u32) -> String {
        let on: Vec<_> = (0..7).filter(|i| bits >> i & 1 != 0).map(|i| NAMES[i]).collect();
        if on.is_empty() { "none".into() } else { on.join("+") }
    }

    /// `f` with the switches of `bits` on this thread alone (the glass's are its text's
    /// markers, the damage's its splice: `module`).
    pub(super) fn with<T>(bits: u32, f: impl FnOnce() -> T) -> T {
        let on = |i: u32| bits >> i & 1 != 0;
        let wear = crate::car_wear::SCOPED_ON.with(|s| s.replace(Some(on(4))));
        let decals = crate::car_decals::SCOPED_ON.with(|s| s.replace(Some(on(6))));
        let out = super::super::car_paint::tests::with_car_paint_master(on(0), || {
            crate::car_lamp_master::with_car_lamp_master(on(2), || crate::car_wheel_master::with_car_wheel_master(on(3), f))
        });
        crate::car_wear::SCOPED_ON.with(|s| s.set(wear));
        crate::car_decals::SCOPED_ON.with(|s| s.set(decals));
        out
    }

    pub(super) fn features(car_rt: bool) -> ShaderFeatures {
        ShaderFeatures {
            car_materials: true,
            car_reflections: true,
            car_finish: true,
            car_lamps: true,
            car_wet: true,
            car_signals: true,
            structures: true,
            tunnels: true,
            glass_rt: true,
            rt_reflect: true,
            unified_reflect: true,
            window_sunlight: true,
            rt_shadows: true,
            aaa_buildings: crate::look::AAA_ALL,
            car_rt,
            ..ShaderFeatures::ALL
        }
    }

    /// The cars' module (agents.rs `make_cars_src`; `cars` false: the mixed one) in `f`.
    pub(super) fn module(bits: u32, cars: bool, f: ShaderFeatures) -> String {
        module_of(crate::wgsl!("agents_draw.wgsl"), bits, cars, f)
    }

    /// `module` with `raw` as its agents_draw.wgsl.
    pub(super) fn module_of(raw: &str, bits: u32, cars: bool, f: ShaderFeatures) -> String {
        let draw = || {
            // (`--car-day-glass` selects the master's blocks itself)
            let raw = if bits & GLASS != 0 && !super::super::car_glass_panes() { raw.replace("// sf:CAR_GLASS+", "// sf:!CAR_GLASS+").replace("// sf:CAR_GLASS-", "// sf:!CAR_GLASS-") } else { raw.to_owned() };
            super::super::rail_variant(crate::car_wear::source(crate::car_records::apply(sf_select(&raw))), true)
        };
        with(bits, || {
            with_shader_features(f, || {
                let car_sf = ShaderFeatures { interior_volumes: false, station: false, supermarket: false, interior_pbr: false, house_cycles_pbr: false, ..f };
                let (people, draw) = if cars {
                    ("const SF_PEOPLE_SHADING: bool = false;\nconst SF_PEOPLE_BOUNCE: bool = false;\nconst SF_PEOPLE_LAMPS: bool = false;".to_owned(), with_shader_features(car_sf, draw))
                } else {
                    (super::super::people_shading_wgsl().to_string(), draw())
                };
                let src = format!(
                    "{}\n{people}\n{}\n{}\n{}\n{draw}\n{}",
                    if cars { super::super::agents_city_source_for(false, false) } else { super::super::agents_city_source() },
                    super::super::car_wgsl(),
                    crate::wgsl!("agents_types.wgsl"),
                    crate::wgsl!("agents_common.wgsl"),
                    sf_select(crate::wgsl!("sky_velocity.wgsl")),
                );
                let src = if cars { src.replacen("const AG_PIPE: u32 = 0u;", "const AG_PIPE: u32 = 1u;", 1) } else { src };
                crate::car_wear::module(crate::agents_dents::splice_if(src, bits & DAMAGE != 0))
            })
        })
    }

    pub(super) fn check(what: &str, src: &str) -> naga::Module {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src).chars().take(1500).collect::<String>()));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{what}: {}", e.emit_to_string(src).chars().take(1500).collect::<String>()));
        m
    }

    /// `f` over `jobs` on a few threads (the switches and features are each thread's own, but for
    /// the people's realism, the process's: a test beside these turns it on and off, and two texts
    /// made one after the other would differ by it without the lock).
    pub(super) fn spread<J: Sync>(jobs: &[J], f: impl Fn(&J) + Sync) {
        let next = std::sync::atomic::AtomicUsize::new(0);
        crate::agents::with_npc_realism_test_lock(|| std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    while let Some(j) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        f(j);
                    }
                });
            }
        }));
    }

    /// None, each switch, every pair and all seven validate in the cars' module, and with
    /// none or all of them the mixed module, each list's specialisation, the G-buffer
    /// receiver and both traced copies do too. `EO_CAR_MODULES_OUT` names a folder that
    /// takes each module's text (a change's off-state proof compares two runs).
    #[test]
    fn the_seven_car_switches_compose() {
        let mut sets = vec![0u32, ALL];
        sets.extend((0..7).map(|i| 1 << i));
        sets.extend((0..7).flat_map(|a| (a + 1..7).map(move |b| 1 << a | 1 << b)));
        let out = std::env::var_os("EO_CAR_MODULES_OUT").map(std::path::PathBuf::from);
        spread(&sets, |&bits| {
            let what = name(bits);
            let src = module(bits, true, features(false));
            if let Some(dir) = &out {
                std::fs::write(dir.join(format!("{what}.wgsl")), &src).unwrap();
            }
            check(&what, &src);
        });
        let role = |r: u32| 1u32 << (Kinds::ROLES + r);
        let opaque = Kinds(Kinds::PAINT | Kinds::LAMP | Kinds::OPAQUE | role(0) | role(3) | role(4) | role(5) | role(7) | role(8) | role(9) | role(12));
        let glass = Kinds(Kinds::GLASS | Kinds::THIN | Kinds::BLEND | role(1) | role(2) | role(6));
        spread(&[(0, 0), (0, 1), (0, 2), (ALL, 0), (ALL, 1), (ALL, 2)], |&(bits, part)| {
            let what = name(bits);
            if part == 0 {
                let mixed = module(bits, false, features(false));
                if let Some(dir) = &out {
                    std::fs::write(dir.join(format!("mixed-{what}.wgsl")), &mixed).unwrap();
                }
                check(&format!("mixed {what}"), &mixed);
                return;
            }
            let (list, kinds) = [("opaque", opaque), ("glass", glass)][part - 1];
            let own = module(bits, true, features(true));
            let (src, _) = specialise(&own, kinds).unwrap_or_else(|| panic!("{list} {what}: a constant or look_light is missing"));
            check(&format!("{list} {what}"), &src);
            with(bits, || {
                with_shader_features(features(true), || {
                    let traced = super::super::car_rt_source(&src).unwrap_or_else(|| panic!("{list} {what}: a --car-rt splice point is missing"));
                    check(&format!("traced {list} {what}"), &traced);
                    let maps = super::super::car_rt_maps_source(&src).unwrap_or_else(|| panic!("{list} {what}: a --car-rt-maps splice point is missing"));
                    check(&format!("traced maps {list} {what}"), &maps);
                    if part == 2 {
                        // (`--car-sharp-reflections`) the windows' own rays, from the glass list's module
                        let rays = super::super::car_rt_glass_source(&src).unwrap_or_else(|| panic!("{what}: the windows' splice point is missing"));
                        check(&format!("window rays {what}"), &rays);
                    }
                    if part == 1 {
                        let (input, shade) = crate::car_wear::receiver_entry();
                        check(&format!("receiver {what}"), &super::super::opaque_receiver_source(&src, input, shade));
                    }
                })
            });
        });
        // each switch's code is in the whole
        let whole = module(ALL, true, features(false));
        for part in ["fn ag_cp_paint(", "fn ag_cg_pane(", "fn ag_lm_led(", "ag_cm7_table", "fn ag_age_surface(", "fn ag_mk_surface(", "fn ag_decal_surface("] {
            assert!(whole.contains(part), "all seven hold {part}");
        }
    }

    /// The workshop car this checkout holds, with its kit (eo-agents `masks::kit`): its library
    /// entry names the kit, and the sticker and tyre tables, the masks and the dents take it as
    /// they take a fleet body. A checkout without either has nothing to check.
    #[test]
    fn an_imported_cars_kit_fills_its_tables() {
        use eo_agents::automotive::masks::kit;
        use eo_agents::library::{CookOptions, Library, local_coupe::LocalCoupe};
        let root = eo_data::DataPaths::discover().unwrap().repo_root.join("external/vehicle-workshop/active.json");
        let Ok(text) = std::fs::read_to_string(&root) else { return };
        let receipt: serde_json::Value = serde_json::from_str(&text).unwrap();
        let Some(kit) = kit::of(receipt["sha256"].as_str().unwrap()).unwrap() else { return };
        let cook = |car_damage| CookOptions { vehicle_materials: Some(Default::default()), car_materials: true, car_panels: true, gltf_materials: true, car_damage, ..Default::default() };
        let install = |car_damage| {
            let car = LocalCoupe::for_play(true).unwrap();
            let mut lib = Library::default();
            let t = std::time::Instant::now();
            car.install(&mut lib, cook(car_damage)).unwrap();
            (lib, t.elapsed().as_secs_f64() * 1e3)
        };
        let ((plain, plain_ms), (lib, _), (_, warm_ms)) = (install(false), install(true), install(true));
        // off: the car as it was, but for the rows that name its kit; on, its own vertices first,
        // then its long triangles' cuts (`dent_stream::split_long`)
        assert!(plain.dents.is_none() && plain.indices.len() < lib.indices.len());
        let model = lib.meta.vehicle_models["localCoupe"] as usize;
        // the finest level's triangles, each as its corners' bytes. The dents' cook packs a mesh's
        // vertices in the order its triangles first use them, so their places in the buffer move
        // with the cuts: what is drawn is compared, not where it is stored.
        type Tri = [Vec<u8>; 3];
        let triangles = |l: &Library| -> Vec<(Tri, [glam::Vec3; 3])> {
            let m = &l.meshes[l.models[model].meshes[0] as usize];
            l.indices[m.first_index as usize..(m.first_index + m.index_count) as usize]
                .chunks_exact(3)
                .map(|t| {
                    let v = [0, 1, 2].map(|k| l.vertices[(m.base_vertex as i64 + i64::from(t[k])) as usize]);
                    (v.map(|v| bytemuck::bytes_of(&v).to_vec()), v.map(|v| glam::Vec3::from(v.pos)))
                })
                .collect()
        };
        let (was, is) = (triangles(&plain), triangles(&lib));
        let corners: std::collections::HashSet<&Vec<u8>> = is.iter().flat_map(|t| &t.0).collect();
        let lost = was.iter().flat_map(|t| &t.0).filter(|v| !corners.contains(v)).count();
        assert_eq!(lost, 0, "the finest level's own vertices");
        let kept: std::collections::HashSet<&Tri> = is.iter().map(|t| &t.0).collect();
        let short = |p: &[glam::Vec3; 3]| (0..3).all(|k| p[k].distance(p[(k + 1) % 3]) <= eo_agents::automotive::dent_stream::SPLIT_M);
        let changed = was.iter().filter(|t| short(&t.1) && !kept.contains(&t.0)).count();
        assert_eq!(changed, 0, "a triangle with no long edge is drawn as it was");
        let area = |t: &[(Tri, [glam::Vec3; 3])]| t.iter().map(|(_, p)| f64::from((p[1] - p[0]).cross(p[2] - p[0]).length()) * 0.5).sum::<f64>();
        let (a0, a1) = (area(&was), area(&is));
        assert!((a1 - a0).abs() < 1e-4 * a0, "the cuts add no surface and take none: {a0} m2, {a1} m2");
        assert_eq!(lib.meta.vehicle_lods["localCoupe"][0].url, kit.lods()[0].url);
        let masks = &lib.meta.vehicle_masks["localCoupe"];
        assert_eq!((masks.model as usize, masks.lod0_url.as_str()), (model, kit.lods()[0].url.as_str()));
        let mesh = &lib.meshes[lib.models[model].meshes[0] as usize];
        assert!(masks.opaque.iter().map(|r| r[1]).sum::<u32>() <= mesh.index_count);
        let dents = lib.dents.as_ref().expect("the kit's cage");
        assert_eq!((dents.models.len(), dents.models[0].model as usize, dents.meshes.len()), (1, model, lib.meshes.len()));
        for k in &lib.models[model].meshes[..3] {
            assert_ne!(dents.meshes[*k as usize], eo_agents::automotive::dent_stream::NO_STREAM, "each cooked level dents");
        }
        assert_eq!(lib.meta.vehicle_notes, Vec::<String>::new());
        let (table, _, notes) = crate::car_decals::table(&lib).unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        let width = table.len() / (lib.models.len() + 1);
        let rows = table[(model + 1) * width..(model + 2) * width].iter().filter(|t| **t != [0; 4]).count();
        assert!(rows > 0, "its frames are in the table");
        let wheels = crate::car_wheel_master::table(&lib, &eo_agents::automotive::treads::Treads::compiled().unwrap(), [true; 3]).unwrap();
        assert_eq!((wheels.bodies, wheels.tyres), (1, 8), "four tyres, on the two levels with maps");
        eprintln!("the workshop car: {rows} sticker texels, {} tyre rows, {} mask runs; install {plain_ms:.0} ms, with the dents' weights cached {warm_ms:.0} ms", wheels.tyres, masks.opaque.len());
    }

    /// The seven with `--car-live-look`. Alone in its process (the switch is the process's):
    /// `-- --ignored --exact agents::car_split::together::the_seven_compose_with_the_live_look`.
    #[test]
    #[ignore = "sets the process's live look; run alone"]
    fn the_seven_compose_with_the_live_look() {
        crate::car_records::set_live_look(true);
        let mut sets = vec![0u32, ALL];
        sets.extend((0..7).map(|i| 1 << i));
        spread(&sets, |&bits| {
            for cars in [true, false] {
                let src = module(bits, cars, features(false));
                assert!(src.contains("fn ag_live_"), "{}: reads the live table", name(bits));
                assert_eq!(src.contains("fn ag_live_ag_cp_bare_f0()"), bits & 1 != 0, "{}", name(bits));
                check(&format!("live {}", name(bits)), &src);
            }
        });
        crate::car_records::set_live_look(false);
    }

    /// The merge's gate: with the seven off, the assembled shader is the base commit's, byte for
    /// byte (cars' and mixed module, plain and traced features), and the four sets of text the
    /// switches add leave a module as it is. `EO_CAR_BASE_REV` names the base (the commit the
    /// branch left main at). Run it on the merged tree:
    /// `-- --ignored --exact agents::car_split::together::the_seven_off_leave_the_base_text`.
    #[test]
    #[ignore = "the merge's gate: compares with a commit's file"]
    fn the_seven_off_leave_the_base_text() {
        let rev = std::env::var("EO_CAR_BASE_REV").unwrap_or_else(|_| "a0e2688a5".into());
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let show = std::process::Command::new("git").arg("-C").arg(&repo).args(["show", &format!("{rev}:native/eo-render/src/agents_draw.wgsl")]).output().unwrap();
        assert!(show.status.success(), "{}", String::from_utf8_lossy(&show.stderr));
        let base = String::from_utf8(show.stdout).unwrap();
        for (cars, car_rt) in [(true, false), (false, false), (true, true), (false, true)] {
            let now = module_of(crate::wgsl!("agents_draw.wgsl"), 0, cars, features(car_rt));
            assert!(now == module_of(&base, 0, cars, features(car_rt)), "cars {cars}, traced {car_rt}: not {rev}'s text");
            for added in ["fn ag_cp_", "lk_cp_", "ag_cg_", "ag_cm7_", "ag_lm_", "fn ag_wear_", "fn ag_age_", "fn ag_decal_", "fn ag_mk_", "ag_dent"] {
                assert!(!now.contains(added), "cars {cars}, traced {car_rt}: holds {added}");
            }
        }
        with(0, || {
            let text = "fn f() {}\n".to_owned();
            assert_eq!(crate::car_wear::source(text.clone()), text);
            assert_eq!(crate::car_wear::module(crate::agents_dents::splice_if(text.clone(), false)), text);
        });
    }
}
