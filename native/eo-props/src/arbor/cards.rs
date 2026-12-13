//! The leaf-cluster cards' provenance (`public/assets/vegetation/arbor/
//! arbor-cards-v1.provenance.json`, written by
//! `scripts/vegetation/bake-twig-cards.py`): the atlas files and their
//! digests (the renderer checks the bytes it loads against them), and per
//! species its card's size, opaque fraction (the crown search's
//! `leafOpaqueFraction`) and leaf optics (eo-render `--leaf-pbr`).
//!
//! `CardOptics`'s accessor (`card_count`, `card_uv`, `card_class`,
//! `card_role`, `card_layer`, `hull`, `hull_tris`, `opaque_frac`, `pick`) is
//! the programme's card contract (fixed by V0): every reader of a species'
//! cards goes through it, so the cards v2 (`--leaf-cards2`, W1-CARDS) change
//! its values, not its readers. Version 1's values: two cards a species side
//! by side in its tile (`card_uv`), both sprays for any light, on the species'
//! one layer (0), each a quad hull (4 triangles folded, 2 flat), the group a
//! card was placed for drawn as itself (`pick(group, _) = group`).

use super::{TAXA, Taxon, species};
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// (`--leaf-cards2`) The cards v2 are read here (W1-CARDS sets this when it lands): until then
/// the switch is carried but inert (`cook::CookFlags::effective`).
pub(super) const CARDS_V2_LIVE: bool = false;

/// The provenance, compiled in (it is in the cook's key: new cards re-key the arbor cook).
pub const CARDS_PROVENANCE: &str = include_str!("../../../../public/assets/vegetation/arbor/arbor-cards-v1.provenance.json");

/// (`--arbor2`) The cards v2's provenance (`scripts/vegetation/bake-twig-cards.py --v2`: each leaf
/// turned on its own in the spray, its tone varied, the sprays freer), compiled in; the grown
/// trees draw them, the others the cards above.
pub const CARDS2_PROVENANCE: &str = include_str!("../../../../public/assets/vegetation/arbor/arbor-cards-v2.provenance.json");

/// The provenance of the cards a cook under `flags` draws (v2 with `--arbor2`).
pub fn provenance_for(flags: &super::cook::CookFlags) -> &'static str {
    if flags.arbor2 { CARDS2_PROVENANCE } else { CARDS_PROVENANCE }
}

/// The provenance of the cards drawn under the cook's flags as set (`cook::flags`).
pub fn provenance() -> &'static str {
    provenance_for(&super::cook::flags())
}

#[derive(Clone, Debug, Deserialize)]
pub struct CardFile {
    pub file: String,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSpecies {
    tile: usize,
    card_m: [f64; 2],
    leaf_length_m: [f64; 2],
    opaque_fraction: Vec<f64>,
    mean_albedo_linear: Vec<[f64; 3]>,
    upper_linear: [f64; 3],
    lower_linear: [f64; 3],
    roughness: [f64; 2],
    thickness_mm: f64,
    transmission: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawLayout {
    tile: u32,
    aux_tile: u32,
    cols: u32,
    rows: u32,
    cards_per_tile: u32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Raw {
    version: String,
    layout: RawLayout,
    alpha_test: f64,
    files: BTreeMap<String, CardFile>,
    species: BTreeMap<String, RawSpecies>,
}

/// One species' card and leaf optics.
#[derive(Clone, Debug)]
pub struct CardOptics {
    pub tile: usize,
    /// Card width and height (m) at leaf scale 1.
    pub card_m: [f64; 2],
    /// The shortest and longest leaf baked on a card at leaf scale 1 (m; the baker's `leaf_m`, from
    /// the species' cited leaf length).
    pub leaf_length_m: [f64; 2],
    /// Share of a card's texels at or over the alpha test (mean of its cards).
    pub opaque_fraction: f64,
    /// Mean linear albedo of the opaque texels (as the camera sees the cards).
    pub mean_albedo: [f64; 3],
    /// Linear albedo of the leaf's upper and lower faces.
    pub upper: [f64; 3],
    pub lower: [f64; 3],
    /// GGX roughness of the upper and lower faces.
    pub roughness: [f64; 2],
    pub thickness_mm: f64,
    /// Light through the leaf against a thin mesophytic leaf's (1).
    pub transmission: f64,
    /// Each card's share of texels at or over the alpha test (the provenance's list, card order).
    pub opaque_fractions: Vec<f64>,
}

/// What a card holds (`CardOptics::card_class`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CardClass {
    /// A leafy spray (version 1's cards).
    Spray,
    /// A small shoot of a few leaves (a clump's shell).
    Shoot,
    /// A mid-level cluster card (several sprays as one).
    Cluster,
}

/// Which shoot a card was baked from (`CardOptics::card_role`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CardRole {
    /// For any light (version 1's cards).
    Any,
    Sun,
    Shade,
}

impl CardOptics {
    /// The cards the species has.
    pub fn card_count(&self) -> usize {
        self.opaque_fractions.len().max(1)
    }
    /// Card `i`'s part of the species' tile: [u0, v0, u1, v1] (y-up, 0..1 of the tile).
    pub fn card_uv(&self, i: usize) -> [f64; 4] {
        let n = self.card_count() as f64;
        let k = (i % self.card_count()) as f64;
        [k / n, 0.0, (k + 1.0) / n, 1.0]
    }
    pub fn card_class(&self, _i: usize) -> CardClass {
        CardClass::Spray
    }
    pub fn card_role(&self, _i: usize) -> CardRole {
        CardRole::Any
    }
    /// Card `i`'s layer slot among the species' leaf layers (eo-render `arbor_mesh` draws it
    /// with that layer's leaf material).
    pub fn card_layer(&self, _i: usize) -> u8 {
        0
    }
    /// Card `i`'s alpha hull, counter-clockwise in the card's own unit square (x across, y up
    /// its stem).
    pub fn hull(&self, _i: usize) -> &'static [[f64; 2]] {
        const QUAD: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        &QUAD
    }
    /// The triangles card `i` takes, folded along its stem (the near level) or flat.
    pub fn hull_tris(&self, i: usize, folded: bool) -> usize {
        let k = self.hull(i).len();
        if folded { 2 * (k - 2) } else { k - 2 }
    }
    /// Card `i`'s share of texels at or over the alpha test.
    pub fn opaque_frac(&self, i: usize) -> f64 {
        self.opaque_fractions.get(i % self.card_count()).copied().unwrap_or(self.opaque_fraction)
    }
    /// The card drawn for a card placed for `group` (the skeleton's card choice), `hash` its own
    /// seed: version 1 draws the group's own card.
    pub fn pick(&self, group: usize, _hash: u64) -> usize {
        group
    }
}

pub struct Cards {
    pub version: String,
    pub tile: u32,
    pub aux_tile: u32,
    pub cols: u32,
    pub rows: u32,
    pub cards_per_tile: u32,
    pub alpha_test: f64,
    /// "albedo", "normal", "orm".
    pub files: BTreeMap<String, CardFile>,
    /// By taxon.
    pub optics: Vec<CardOptics>,
}

impl Cards {
    /// The cards drawn under the cook's flags as set (`cook::flags`: v2 with `--arbor2`).
    pub fn get() -> Result<&'static Cards> {
        Self::for_flags(&super::cook::flags())
    }

    /// The cards a cook under `flags` draws (v2 with `--arbor2`, v1 otherwise).
    pub fn for_flags(flags: &super::cook::CookFlags) -> Result<&'static Cards> {
        static C1: OnceLock<std::result::Result<Cards, String>> = OnceLock::new();
        static C2: OnceLock<std::result::Result<Cards, String>> = OnceLock::new();
        let (cell, text) = if flags.arbor2 { (&C2, CARDS2_PROVENANCE) } else { (&C1, CARDS_PROVENANCE) };
        cell.get_or_init(|| Cards::parse(text).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
    }

    pub fn parse(text: &str) -> Result<Cards> {
        let raw: Raw = serde_json::from_str(text).context("arbor cards provenance")?;
        let mut optics = Vec::with_capacity(TAXA.len());
        for t in TAXA {
            let key = species(t).key;
            let s = raw.species.get(key).ok_or_else(|| anyhow!("arbor cards: no card for {key}"))?;
            if s.tile != t as usize {
                return Err(anyhow!("arbor cards: {key} is in tile {}, the species order says {}", s.tile, t as usize));
            }
            let n = s.opaque_fraction.len().max(1) as f64;
            let mut mean = [0.0; 3];
            for m in &s.mean_albedo_linear {
                for k in 0..3 {
                    mean[k] += m[k] / s.mean_albedo_linear.len().max(1) as f64;
                }
            }
            optics.push(CardOptics {
                tile: s.tile,
                card_m: s.card_m,
                leaf_length_m: s.leaf_length_m,
                opaque_fraction: s.opaque_fraction.iter().sum::<f64>() / n,
                mean_albedo: mean,
                upper: s.upper_linear,
                lower: s.lower_linear,
                roughness: s.roughness,
                thickness_mm: s.thickness_mm,
                transmission: s.transmission,
                opaque_fractions: s.opaque_fraction.clone(),
            });
        }
        for k in ["albedo", "normal", "orm"] {
            if !raw.files.contains_key(k) {
                return Err(anyhow!("arbor cards: no {k} file"));
            }
        }
        Ok(Cards {
            version: raw.version,
            tile: raw.layout.tile,
            aux_tile: raw.layout.aux_tile,
            cols: raw.layout.cols,
            rows: raw.layout.rows,
            cards_per_tile: raw.layout.cards_per_tile,
            alpha_test: raw.alpha_test,
            files: raw.files,
            optics,
        })
    }

    pub fn of(&self, t: Taxon) -> &CardOptics {
        &self.optics[t as usize]
    }

    /// A species' tile's top-left pixel in an atlas of tile size `tile` (albedo `self.tile`,
    /// normal and orm `self.aux_tile`).
    pub fn tile_origin(&self, t: Taxon, tile: u32) -> (u32, u32) {
        let i = self.of(t).tile as u32;
        ((i % self.cols) * tile, (i / self.cols) * tile)
    }
}
