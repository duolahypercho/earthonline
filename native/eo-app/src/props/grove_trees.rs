//! (`--grove-trees`, on in play; with `--no-grove-trees`, the
//! groves as before) The Mount Sutro and Pioneer Park groves (eo-landmarks
//! grove.rs: the trees planted round Sutro and Coit towers from the OSM
//! greens and the ESA WorldCover tree class, each with its height and crown
//! width) drawn as the hill parks' coastal tree models in both tiers, as the
//! lidar parks' trees are (props/lidar_trees.rs): the near tier (props.rs
//! `cook`) the `Kind::Tree` model at the planted height and crown, the
//! distant cards (main.rs `hlod_trees`) that model's card, instead of the
//! grove landmark's plain icosphere lumps (a far grey-green mass of round
//! blobs from Twin Peaks). The species' model: eo-landmarks
//! `grove::coastal_model` (Monterey cypress, Monterey pine, blue gum as the
//! stand gum or the blue gum). The tea tree and the understory keep their
//! lumps, and the forest floor stays under every tree (grove.rs).

use super::lidar_trees::{Form, Placed, ROOT_SINK_M, lean_of, variety_on};
use std::sync::OnceLock;

/// The explicit switch outside the play look.
pub const SWITCH: &str = "--grove-trees";
/// Its off form.
pub const OFF: &str = "--no-grove-trees";

/// Whether the command line asks for it: the last of [`SWITCH`] and [`OFF`] wins.
pub fn from_args<S: AsRef<str>>(args: impl IntoIterator<Item = S>) -> bool {
    let mut on = false;
    for a in args {
        match a.as_ref() {
            SWITCH => on = true,
            OFF => on = false,
            _ => {}
        }
    }
    on
}

/// [`from_args`] of this process's command line, read once.
pub fn enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| from_args(std::env::args()))
}

/// The groves' model trees (eo-landmarks `grove::model_trees_in`, empty
/// without the switch) whose trunk lies in [x0, x1) x [z0, z1) (game metres),
/// placed as props/lidar_trees.rs `placed_in` places a measured tree: not
/// where anything is `blocked` within one 2 m cell (a footprint, the drawn
/// street, water), on `ground` (with `relief`, the drawn relief where the
/// hill builder's 2 m relief moved it), its root sunk as the lattice's, its
/// lean, yaw and tint draw the measured trees' own. Both tiers call this with
/// their own ground and `blocked`, so a tree is the same tree in both.
pub fn placed_in(x0: f64, z0: f64, x1: f64, z1: f64, ground: &dyn Fn(f64, f64) -> f64, blocked: &dyn Fn(f64, f64) -> bool, relief: bool) -> Vec<Placed> {
    let trees = eo_landmarks::grove::model_trees_in(x0, z0, x1, z1);
    if trees.is_empty() {
        return vec![];
    }
    let gs = eo_data::groundscale::scale();
    let mut out = Vec::with_capacity(trees.len());
    for m in trees {
        let (x, z) = (m.tree.at[0], m.tree.at[2]);
        // (`--measured-canopy`) not where the green's own trees were measured
        if super::lidar_trees::canopy_covers(x, z) || [-1.0, 0.0, 1.0].iter().any(|dz| [-1.0, 0.0, 1.0].iter().any(|dx| blocked(x + dx * 2.0, z + dz * 2.0))) {
            continue;
        }
        let y = if relief { eo_data::detail_ground::height(x, z).unwrap_or_else(|| ground(x, z)) } else { ground(x, z) };
        if !y.is_finite() {
            continue;
        }
        let (ix, iz) = ((x * 8.0) as i64, (z * 8.0) as i64);
        let h = |salt: u32| eo_landmarks::vegetation::hash(ix, iz, salt);
        let base = eo_landmarks::vegetation::TREE_BASE_OF[m.model as usize];
        let lean = if variety_on() {
            let (lon, _) = eo_landmarks::rocks::place::lon_lat(x, z, gs);
            lean_of(base, lon, h(95), h(96))
        } else {
            [0.0; 2]
        };
        out.push(Placed { x, y: y - ROOT_SINK_M, z, height_m: m.tree.height, crown_r_m: m.tree.radius, form: Form::Coastal(m.model), lean, yaw: h(93) * std::f64::consts::TAU, draw: h(92) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_last_form_wins() {
        assert!(!from_args(["eo-app", "--play-look"]));
        assert!(from_args(["eo-app", "--play-look", SWITCH]));
        assert!(!from_args(["eo-app", SWITCH, OFF]));
        assert!(from_args(["eo-app", OFF, SWITCH]));
    }

    #[test]
    fn without_the_switch_no_grove_tree_is_placed() {
        // the landmarks are not built here, so the groves' model list is empty: nothing in either tier.
        if eo_landmarks::grove::model_tree_count() == 0 {
            assert!(placed_in(-1e6, -1e6, 1e6, 1e6, &|_, _| 0.0, &|_, _| false, false).is_empty());
        }
    }
}
