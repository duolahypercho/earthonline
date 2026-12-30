//! (`--side-walls`, off unless asked) The faces that are not on a street: a San
//! Francisco lot-line wall or rear is plainer than the front, painted once long
//! ago or never. The finish is drawn per building from its age, its front
//! material and its own number, related to the front's colour but older and
//! duller; the change falls at the corner where the front face ends. Towers and
//! civic buildings keep one cladding all round. Used by every level that emits
//! the kit's parts (`pipeline::build_rung`, the far cells and districts that
//! bake from them).
//!
//! The rules are INFERRED from photographs (work notes `RESEARCH/walls.md`: large
//! blank side walls in one flat tan, beige or pale grey paint; fronts and sides
//! differ); no published share of SF side-wall finishes was found.

use crate::pipeline::{DrawnMaterials, Planned, base_material_name, material_tint};
use eo_data::roof_colours as rc;
use std::sync::OnceLock;

/// The last of `--side-walls` / `--no-side-walls` wins; neither: off.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::args().fold(false, |v, a| match a.as_str() {
            "--side-walls" => true,
            "--no-side-walls" => false,
            _ => v,
        })
    })
}

/// Storeys from which a building is clad alike on every face.
const TOWER_STOREYS: f64 = 10.0;

/// The kind of side wall a building carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Old wood: grey or once-painted board.
    Board,
    /// A brick block's common brick, bare or painted.
    Brick,
    /// Plain stucco in an older, duller coat.
    Stucco,
}

pub fn kind_of(front_material: &str, year_built: f64, archetype: &str) -> Kind {
    let m = front_material;
    if m.contains("brick") || (year_built > 0.0 && year_built < 1931.0 && matches!(archetype, "retail-strip" | "soma-warehouse" | "industrial-shed")) {
        Kind::Brick
    } else if m.contains("clapboard") || m.contains("shingle") || m.contains("siding") || m.contains("timber") || archetype.starts_with("victorian") {
        Kind::Board
    } else {
        Kind::Stucco
    }
}

/// The side wall's colour (linear) from the front's, by the building's number.
pub fn colour(kind: Kind, front: [f32; 3], seed: u32) -> Option<[f32; 3]> {
    let h = (seed.wrapping_mul(0x9e37_79b1) >> 8) as f32 / 16_777_216.0;
    let k = (seed.wrapping_mul(0x85eb_ca6b) >> 8) as f32 / 16_777_216.0;
    let lum = 0.2126 * front[0] + 0.7152 * front[1] + 0.0722 * front[2];
    // the front's own paint, gone chalky: half its colour and a fifth of its light.
    let faded = front.map(|c| (c + (lum - c) * 0.55) * 0.80);
    let grey = |v: f32, warm: f32| [v * (1.0 + warm), v, v * (1.0 - warm)];
    let age = 0.85 + 0.30 * k;
    Some(match kind {
        // common brick as laid (no paint of its own), else painted once
        Kind::Brick if h < 0.65 => return None,
        Kind::Brick => faded.map(|c| c * age),
        Kind::Board if h < 0.40 => grey(0.21 * age, 0.04),
        Kind::Board if h < 0.75 => faded,
        Kind::Board => grey(0.40 * age, 0.07),
        Kind::Stucco if h < 0.60 => faded,
        Kind::Stucco if h < 0.80 => grey(0.42 * age, 0.08),
        Kind::Stucco => grey(0.30 * age, 0.02),
    })
}

fn base_colour(name: &str) -> Option<[f32; 3]> {
    crate::wall_paint::drawn_base(name).or_else(|| crate::roof_measured::material_colour(name))
}

/// The side finish of a building: the material its side and rear walls draw
/// (`<name>@rrggbb`, or a bare brick), or None to keep the front's.
pub fn finish(planned: &Planned, drawn: &DrawnMaterials) -> Option<String> {
    if !on() {
        return None;
    }
    let c = &planned.classified;
    if c.storeys >= TOWER_STOREYS || c.civic.is_some() || c.presidio || c.archetype == "downtown-tower" {
        return None;
    }
    let wall = drawn.materials.get("wall")?;
    let tint = drawn.tints.get(wall).copied().or_else(|| material_tint(wall));
    let base = base_colour(base_material_name(wall))?;
    let t = tint.map(|h| rc::rgb8_linear([(h >> 16) as u8, (h >> 8) as u8, h as u8])).unwrap_or([1.0; 3]);
    let front = [base[0] * t[0], base[1] * t[1], base[2] * t[2]];
    let kind = kind_of(base_material_name(wall), c.year_built, c.archetype);
    let material = match kind {
        Kind::Brick => "brick-common-bond",
        Kind::Board => "painted-clapboard",
        Kind::Stucco => "painted-stucco",
    };
    Some(match colour(kind, front, c.seed) {
        None => material.to_string(),
        Some(want) => {
            let mean = base_colour(material)?;
            let b = [0, 1, 2].map(|i| (rc::linear_to_srgb((want[i] / mean[i].max(1e-4)).clamp(0.0, 1.0)) * 255.0).round() as u32);
            format!("{material}@{:02x}{:02x}{:02x}", b[0], b[1], b[2])
        }
    })
}

/// The name `part` draws in place of its slot's material when it is a wall face
/// away from any street (`side` from [`finish`]); None: its own. A far wall
/// with its windows in the texture keeps them (`<name>+fenestrated@paint`).
pub fn name_for(planned: &Planned, part: &crate::elevation::Part, side: Option<&str>) -> Option<String> {
    let side = side?;
    let fenestrated = part.slot == crate::lod::FENESTRATED_WALL_SLOT;
    let away = (fenestrated || part.slot == "wall") && part.edge.and_then(|e| planned.frame.edges.get(e)).is_some_and(|e| !matches!(e.role, "front" | "front-secondary"));
    away.then(|| if fenestrated { with_windows(side) } else { side.to_string() })
}

/// `painted-stucco@aabbcc` as `painted-stucco+fenestrated@aabbcc`.
fn with_windows(name: &str) -> String {
    let (base, paint) = name.split_once('@').map_or((name, None), |(b, p)| (b, Some(p)));
    let suffix = crate::pipeline::FENESTRATED_SUFFIX;
    paint.map_or_else(|| format!("{base}{suffix}"), |p| format!("{base}{suffix}@{p}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_walls_take_a_duller_coat_of_their_own_kind() {
        assert_eq!(kind_of("brick-running-bond", 1915.0, "retail-strip"), Kind::Brick);
        assert_eq!(kind_of("painted-clapboard", 1900.0, "victorian-row"), Kind::Board);
        assert_eq!(kind_of("painted-stucco", 1940.0, "stucco-row"), Kind::Stucco);
        let front = [0.55, 0.20, 0.12];
        let sat = |c: [f32; 3]| (c[0] - c[2]) / (c[0] + c[1] + c[2]);
        let (mut bare, mut painted) = (0, 0);
        for seed in 0..300u32 {
            match colour(Kind::Stucco, front, seed) {
                Some(c) => {
                    painted += 1;
                    assert!(c[0] < front[0], "older and darker than the front: {c:?}");
                    assert!(sat(c) < sat(front), "duller: {c:?}");
                }
                None => unreachable!("stucco is always painted"),
            }
            bare += usize::from(colour(Kind::Brick, front, seed).is_none());
        }
        assert!(bare > 150 && painted == 300);
        let far = with_windows("painted-stucco@8a7f70");
        assert_eq!(base_material_name(&far), "painted-stucco");
        assert_eq!(material_tint(&far), Some(0x8a7f70));
    }
}
