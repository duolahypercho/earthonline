//! (`--leaf-venation`, opt-in until its captures and gate, S16) The leaves' venation programs on the shared blade
//! material (vegetation global plan G1, lane L1).
//!
//! Before, every leaf drawn on the meadow's blade material (`P_BLADE_PBR`: the meadow patches,
//! the street's ground plants, the bank willow and fern) took the grass blade's keel and parallel
//! ribs, and every leaf of the park verge took one arcuate pinnate pattern (the woodland ivy
//! too). Now each leafy model has a program word ([`program_word`]): its venation class from its
//! row's leaf type. The shader reads it by the instance's model (`pr_leaf_prog`, generated here
//! from the rows) and draws the class's veins (props_leaf_vein.wgsl `pr_leaf_vein`); a pinnate
//! leaf on the blade material keeps the blade's V fold at its midrib. A model with no program,
//! and the parallel class on the blade material, keep the shading as before.
//!
//! No gloss yet: the ivy row's glossy cuticle (roughness 0.34, no velvet) was drawn in w2r1 and
//! turned the shaded ground ivy white-blue (the sky's reflection, which nothing under the canopy
//! occludes for the props); it waits for that occlusion (the light stream).
//!
//! The rows:
//! * the street's ground plants (eo-props `data/sf-ground-plants-v1.json`): the row's
//!   `leaf_shape` and `form` ([`ground_plant_venation`]);
//! * the bank plants (props_lib2 `V_BANK`): cattail and rush monocot blades (parallel), the
//!   arroyo willow's lanceolate leaves and the sword fern's pinnae (pinnate);
//! * the park verge (eo-landmarks `park_verge_life::Form`): the bent grass and the plantain
//!   parallel, the woodland ivy palmate (its row is the ground plants' `ivy`).
//!
//! With the switch off the `lv:` blocks of props_draw.wgsl and props_leaf_vein.wgsl are left out,
//! so the props shader is the one before, byte for byte (the library's meshes do not change
//! either way: nothing here enters its cache key).

use std::sync::atomic::{AtomicU8, Ordering};

use eo_landmarks::park_verge_life::Form as Verge;
use eo_props::ground_plants::{self as gp, Form};

/// The switch names the parsers take (eo-app main.rs, play.rs) and the registry lists.
pub const SWITCHES: &[&str] = &["--leaf-venation", "--no-leaf-venation"];

/// The venation classes (props_leaf_vein.wgsl `PR_LV_*`; Ellis et al. 2009, Manual of Leaf
/// Architecture: the primary veins' course).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Venation {
    /// No program: the shading as before.
    Kept = 0,
    /// The monocots' blades and Plantago's ribs.
    Parallel = 1,
    /// One midrib, secondaries arching to the margin.
    Pinnate = 2,
    /// Primaries from the base, one to each lobe, on a blade's UVs.
    Palmate = 3,
    /// The same on a fan's UVs (eo-props ground_plants `Gen::fan`).
    PalmateFan = 4,
}

/// Leaves shorter than this show no vein at the near level's distances (a 1 cm leaf at 1 m
/// spans 10 px at 1080 lines and 60 deg): they keep the shading as before (the moss).
pub const VEIN_MIN_LEAF_M: f32 = 0.01;

/// 0 from the command line, 1 on, 2 off (eo-app and the tests set it).
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the venation programs are on for `args`: off unless `--leaf-venation`, the last of it
/// and `--no-leaf-venation` deciding.
pub fn from_args(args: &[String]) -> bool {
    args.iter()
        .rev()
        .find_map(|a| match a.as_str() {
            "--leaf-venation" => Some(true),
            "--no-leaf-venation" => Some(false),
            _ => None,
        })
        .unwrap_or(false)
}

/// Whether the props draw module made after this call draws the programs (default off).
pub fn leaf_venation() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            static ARGS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ARGS.get_or_init(|| from_args(&std::env::args().collect::<Vec<_>>()))
        }
    }
}

/// Set the switch for the modules built after this call (the tests; eo-app reads the command line).
pub fn set_leaf_venation(on: bool) {
    STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// A ground-plant row's venation from its leaf type: the monocot forms' blades (`tuft`: Poa;
/// `strap`: Agapanthus) and Plantago's `ribbed` leaves parallel; `palmate` (Hedera) palmate, on
/// the fan the vine grows its leaves as; every other broad leaf shape (obcordate, runcinate,
/// lanceolate, elliptic, ovate, needle, linear on a dicot) pinnate; no leaf, a succulent's thick
/// leaf (its own optics) and leaves under [`VEIN_MIN_LEAF_M`] (the moss) kept.
pub fn ground_plant_venation(sp: &gp::Species) -> Venation {
    if sp.leaf_shape == "none" || sp.leaf_len_m[1] < VEIN_MIN_LEAF_M || matches!(sp.form, Form::Succulent | Form::Bed | Form::Litter) {
        return Venation::Kept;
    }
    match (sp.form, sp.leaf_shape.as_str()) {
        (Form::Tuft | Form::Strap, _) | (_, "ribbed") => Venation::Parallel,
        (Form::Vine, "palmate") => Venation::PalmateFan,
        (_, "palmate") => Venation::Palmate,
        _ => Venation::Pinnate,
    }
}

/// A model's program word: its venation class (props_leaf_vein.wgsl `PR_LV_*`).
pub fn program_word(v: Venation) -> u32 {
    v as u32
}

/// Every model the programs reach: (first model, end, program word), in model order.
pub fn programs() -> Vec<(u32, u32, u32)> {
    use crate::props_lib2::{ground_plant_models as gpm, vegetation_models as vm, VERGE_LIFE_BASE};
    let mut out = vec![
        // the bank plants (vegetation_models.rs: cattail, willow, fern, rush)
        (vm::V_BANK, vm::V_BANK + 1, program_word(Venation::Parallel)),
        (vm::V_BANK + 1, vm::V_BANK + 2, program_word(Venation::Pinnate)),
        (vm::V_BANK + 2, vm::V_BANK + 3, program_word(Venation::Pinnate)),
        (vm::V_BANK + 3, vm::V_BANK + 4, program_word(Venation::Parallel)),
    ];
    // the park verge's leafy forms (their row: the ivy's is the ground plants' `ivy`)
    for (form, v) in [(Verge::BentGrass, Venation::Parallel), (Verge::Plantain, Venation::Parallel), (Verge::WoodlandIvy, Venation::Palmate)] {
        let m = VERGE_LIFE_BASE + form as u32;
        out.push((m, m + 1, program_word(v)));
    }
    for (s, sp) in gp::table().iter().enumerate().take(gpm::GP_SPECIES as usize) {
        let v = ground_plant_venation(sp);
        if v != Venation::Kept {
            let first = gpm::model_of(s as u32, 0);
            out.push((first, first + gpm::GP_SLOTS, program_word(v)));
        }
    }
    out.sort_unstable();
    out
}

/// `pr_leaf_prog`: a model's program word (0: none), from [`programs`].
pub fn prog_wgsl() -> String {
    let mut s = String::from("// (props_leaf_vein.rs `programs`) a model's venation program word, 0 for none\nfn pr_leaf_prog(model: u32) -> u32 {\n");
    for (a, b, w) in programs() {
        s.push_str(&format!("    if (model >= {a}u && model < {b}u) {{\n        return {w}u;\n    }}\n"));
    }
    s.push_str("    return 0u;\n}\n");
    s
}

/// props_draw.wgsl (or a text built on it) with the switch's blocks: on, the `lv:on+` blocks
/// kept and the programs and veins appended; off, the `lv:off+` blocks kept and nothing added.
pub fn select(src: &str) -> String {
    let on = leaf_venation();
    let base = crate::props::marker_select(src, "lv", on);
    if on {
        format!("{base}\n{}\n{}", crate::wgsl!("props_leaf_vein.wgsl"), prog_wgsl())
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Every ground-plant row with a leaf of its own has a program; the kept ones are named.
    #[test]
    fn every_leafy_ground_plant_row_has_a_program() {
        let mut kept = vec![];
        for sp in gp::table() {
            let v = ground_plant_venation(sp);
            if v == Venation::Kept {
                kept.push(sp.id.as_str());
            }
        }
        assert_eq!(kept, ["moss", "litter", "aeonium", "bed"], "the rows with no program");
        let by = |id: &str| ground_plant_venation(&gp::table()[gp::species::index(id).unwrap()]);
        assert_eq!(by("poa"), Venation::Parallel);
        assert_eq!(by("agapanthus"), Venation::Parallel);
        assert_eq!(by("plantain"), Venation::Parallel);
        assert_eq!(by("ivy"), Venation::PalmateFan);
        for id in ["oxalis", "white-clover", "dandelion", "alyssum", "sowthistle", "salvia", "rosemary", "lavender", "ceanothus", "valerian"] {
            assert_eq!(by(id), Venation::Pinnate, "{id}");
        }
    }

    /// The programs cover the bank plants, the verge's leafy forms and the ground plants, in
    /// disjoint ranges, and the generated function returns each.
    #[test]
    fn the_programs_are_disjoint_and_generated() {
        let p = programs();
        assert!(p.windows(2).all(|w| w[0].1 <= w[1].0), "overlapping ranges: {p:?}");
        assert!(p.iter().all(|&(a, b, w)| a < b && w != 0));
        let ivy = crate::props_lib2::VERGE_LIFE_BASE + Verge::WoodlandIvy as u32;
        assert!(p.iter().any(|&(a, _, w)| a == ivy && w == program_word(Venation::Palmate)));
        assert_eq!(p.len(), 4 + 3 + 16, "4 bank plants, 3 verge forms, 16 ground-plant rows");
        let src = prog_wgsl();
        assert_eq!(src.matches("return ").count(), p.len() + 1);
    }

    /// Off, the props shader's text is the one before (no `lv:` line, no program); on, it holds
    /// the programs, and both parse and validate.
    #[test]
    fn the_switch_restores_the_shader_and_both_validate() {
        let _l = lock();
        let file = crate::wgsl!("props_draw.wgsl");
        assert!(file.contains("// lv:on+"), "props_draw.wgsl has the switch's blocks");
        set_leaf_venation(false);
        let off_draw = select(file);
        let off = crate::props::prop_draw_source();
        set_leaf_venation(true);
        let on = crate::props::prop_draw_source();
        assert!(!off_draw.contains("pr_leaf_vein") && !off_draw.contains("lv:"), "off: nothing of the programs");
        // the off text is the file's lines with the `lv:on+` blocks and the markers left out
        let mut keep = true;
        let mut lines = vec![];
        for l in file.lines() {
            match l.trim() {
                "// lv:on+" => keep = false,
                "// lv:off+" | "// lv:end" => keep = true,
                _ if keep => lines.push(l),
                _ => {}
            }
        }
        assert_eq!(off_draw, lines.join("\n") + "\n");
        assert!(on.contains("fn pr_leaf_prog(") && on.contains("fn pr_leaf_vein("));
        for (label, src) in [("off", off), ("on", on)] {
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(&src)));
        }
        set_leaf_venation(true);
    }
}
