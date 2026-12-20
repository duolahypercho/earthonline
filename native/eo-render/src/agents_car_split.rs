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
pub const LAMP_FLAGS: u32 = M_TAIL | M_BRAKE | M_INDICATOR | M_HEAD | M_DRL | M_REVERSE;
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
    /// Layer tags in the mesh materials, independent of the player's finish.
    pub const ATLAS: u32 = 1 << 6;
    pub const OPTICS: u32 = 1 << 7;
    pub const COVER: u32 = 1 << 8;
    /// Role `r` (0..15) at bit `ROLES + r`.
    pub const ROLES: u32 = 16;
    pub const NONE: Kinds = Kinds(0);
    pub const ALL: Kinds = Kinds(u32::MAX);

    pub fn of(m: &AgentMaterial) -> Kinds {
        let role = (m.flags >> ROLE_SHIFT) & 15;
        let glassy = matches!(role, ROLE_GLASS | ROLE_GLASS_TINT | ROLE_LENS) || m.layer == -5;
        let mut k = 1 << (Self::ROLES + role);
        k |= match m.layer {
            -2 => Self::ATLAS,
            -3 | -4 => Self::OPTICS,
            -5 => Self::COVER,
            _ => 0,
        };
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
