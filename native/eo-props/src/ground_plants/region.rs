//! The regional look (design stage, for the world plant generator): what a place
//! and a season do to a species' traits before the shared form grammar grows it.
//! The shape stays the species' own (its form and its ranges' proportions); the
//! place sets how green or cured, how vigorous, how trodden, how late in bloom.
//!
//! A `Place` comes from location data (the fog belt, whether the ground is
//! watered, how near a path), the season from the climate's dryness on the day
//! (eo-look `season::dryness`, passed in so this crate needs no look crate).
//! `Look::apply` returns the species with its ranges and palette moved, so
//! `generator::grow` needs no change: the same seed grows the same plant, at the
//! place's size and in the place's colours.
//!
//! Every coefficient here is INFERRED (from the approved reference photographs
//! and the meadow passes' cited curves): this is the design's first cut, to be
//! replaced by cited traits per species (`summer` habit, drought response) and
//! measured place data (fog hours, irrigation, paths) as the generator grows.

use super::species::{Form, Species};

/// What a place gives its plants: each 0..1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// 0 a sunny district .. 1 the fog belt (summer fog: cool, moist air, late bloom).
    pub fog: f32,
    /// 0 unwatered (a crack, a vacant lot) .. 1 irrigated (a planted strip, a watered basin).
    pub water: f32,
    /// 0 untrodden .. 1 beside a path or a car door, trodden and cut back.
    pub wear: f32,
}

/// How a species answers the dry season (INFERRED from its form until the table
/// carries the trait).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Summer {
    /// Annual grasses and weeds: cure to straw.
    Cures,
    /// Perennial herbs: brown at the leaf tips and edges, the rest green.
    Browns,
    /// Evergreen shrubs, succulents, ivy: hardly change.
    Evergreen,
    /// Summer-dormant bulbs (Oxalis): die back to the ground.
    Dormant,
}

pub fn summer_of(sp: &Species) -> Summer {
    match sp.form {
        Form::Tuft | Form::Upright if sp.id != "valerian" => Summer::Cures,
        Form::Rosette | Form::Mat | Form::Cushion => Summer::Browns,
        Form::Trifoliate if sp.id == "white-clover" => Summer::Browns,
        Form::Trifoliate => Summer::Dormant,
        _ => Summer::Evergreen,
    }
}

/// The place's effect on one species on a day of dryness `dry` (0 green season .. 1 the
/// height of the dry season).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// The share of the leaves cured to straw, 0..1.
    pub cure: f32,
    /// Size and leafiness, about 0.6 .. 1.2.
    pub vigour: f32,
    /// The height left by treading and cutting, 0.45 .. 1.
    pub flatten: f32,
    /// The share of the species' flowering left (drought cuts it), 0..1.
    pub bloom: f32,
}

/// The dry straw a cured leaf turns to (sRGB; INFERRED, the meadow's cured grass).
pub const STRAW_SRGB: [[u8; 3]; 3] = [[178, 152, 104], [158, 132, 88], [190, 168, 122]];

impl Look {
    pub fn of(sp: &Species, place: &Place, dry: f32) -> Look {
        let thirst = (dry * (1.0 - place.water) * (1.0 - 0.45 * place.fog)).clamp(0.0, 1.0);
        let (cure, droop) = match summer_of(sp) {
            Summer::Cures => (thirst, 0.35),
            Summer::Browns => (0.45 * thirst, 0.25),
            Summer::Evergreen => (0.08 * thirst, 0.08),
            Summer::Dormant => (0.6 * thirst, 0.7),
        };
        let vigour = ((0.82 + 0.22 * place.water + 0.12 * place.fog) * (1.0 - droop * thirst)).clamp(0.45, 1.25);
        Look { cure, vigour, flatten: 1.0 - 0.55 * place.wear, bloom: (1.0 - 0.7 * thirst).max(0.0) }
    }

    /// The species as this place grows it: heights by vigour and wear, spreads and
    /// counts by vigour, flowers by the drought's cut, and a share of its leaves cured
    /// to straw, each leaf by its own draw (a mottled, half-cured plant rather than one
    /// tinted whole).
    pub fn apply(&self, sp: &Species) -> Species {
        let mut s = sp.clone();
        let k = |r: [f32; 2], f: f32| [r[0] * f, r[1] * f];
        s.height_m = k(sp.height_m, self.vigour * self.flatten);
        s.spread_m = k(sp.spread_m, self.vigour);
        s.leaves = [(sp.leaves[0] * self.vigour).max(1.0), (sp.leaves[1] * self.vigour).max(1.0)];
        s.leaf_len_m = k(sp.leaf_len_m, self.vigour.sqrt());
        if let Some(f) = s.flower.as_mut() {
            f.count = [f.count[0] * self.bloom, (f.count[1] * self.bloom).max(f.count[0] * self.bloom)];
            f.scape_m = k(f.scape_m, self.flatten.max(0.6));
        }
        // the cured share, leaf by leaf (generator `leaf_c`): a half-cured plant is mottled,
        // not tinted whole.
        s.dry_share = self.cure;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::super::species::{index, table};
    use super::*;

    const FOG_STRIP: Place = Place { fog: 1.0, water: 0.8, wear: 0.1 };
    const SUNNY_LOT: Place = Place { fog: 0.1, water: 0.0, wear: 0.4 };

    #[test]
    fn a_watered_fog_belt_strip_stays_green_and_a_sunny_lot_cures() {
        let poa = &table()[index("poa").unwrap()];
        let (a, b) = (Look::of(poa, &FOG_STRIP, 1.0), Look::of(poa, &SUNNY_LOT, 1.0));
        assert!(a.cure < 0.2 && b.cure > 0.85, "{a:?} {b:?}");
        assert!(a.vigour > b.vigour && a.flatten > b.flatten);
        // in the green season both are green.
        assert!(Look::of(poa, &SUNNY_LOT, 0.0).cure == 0.0);
        // an evergreen shrub hardly changes.
        let ros = &table()[index("rosemary").unwrap()];
        assert!(Look::of(ros, &SUNNY_LOT, 1.0).cure < 0.1);
    }

    #[test]
    fn the_same_seed_grows_the_same_shape_at_the_place_s_size() {
        let poa = &table()[index("poa").unwrap()];
        let (a, b) = (Look::of(poa, &FOG_STRIP, 1.0).apply(poa), Look::of(poa, &SUNNY_LOT, 1.0).apply(poa));
        let (ma, mb) = (super::super::grow(&a, 3, 0), super::super::grow(&b, 3, 0));
        let (ha, hb) = (ma.bounds().1[1], mb.bounds().1[1]);
        assert!(ha > hb, "the watered tuft stands taller ({ha} vs {hb})");
        assert!(b.dry_share > 0.85 && a.dry_share < 0.2);
        // the dry leaves are straw-coloured (red over green), leaf by leaf.
        let dry = mb.v.iter().filter(|v| v.part == super::super::Part::Leaf && v.colour[0] > 0.8 * v.colour[1]).count();
        let all = mb.v.iter().filter(|v| v.part == super::super::Part::Leaf).count();
        assert!(dry * 2 > all, "{dry} of {all} leaf vertices dry");
    }
}
