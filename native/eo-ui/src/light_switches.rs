//! The critic-gated lighting switches: the one table that says which quality
//! tiers turn each on (the owner's decision of 2026-12-13).
//!
//! A lighting switch that a harsh visual critic passes as AAA on same-build
//! captures is turned on by default in the play look and in the right quality
//! presets, without the owner playing it first; one that fails stays off. So
//! each switch here names the tiers that turn it on, and every place that sets
//! a look reads this table:
//!
//! - `--quality <tier>`: the switches whose `on` holds the tier (eo-app
//!   quality.rs `Switches::apply`).
//! - The play look (`--play`, `--play-look`): the High tier's, since the play
//!   look is `--quality high` with its own defaults over it (eo-app play.rs
//!   `play_tier`; `PLAY_TIER`).
//! - The Settings presets: Low, Medium, High and Hyper their tier's; Max
//!   Cinematic Hyper's (`preset_set`). Each switch is also a toggle on the
//!   Settings screen's Graphics page (screens.rs), stored in
//!   `FeatureSettings::light_switches`.
//! - An explicit `--<flag>` / `--no-<flag>` on the command line always wins
//!   (`LightChoice::given`), wherever it stands; then a stored Settings toggle;
//!   then the preset's or the tier's.
//! - A switch that `needs` another is on from the table only with it: the four
//!   that stand on the source lighting are dropped without it
//!   (`LightChoice::effective`; given on the line, each stays as given, inert,
//!   as before); the shop rooms' luminance compiles in only beside the hybrid
//!   rooms (eo-render `ShaderFeatures::of`).
//!
//! Every switch is off in every tier today: the critics have not judged build
//! B39. To turn one on for High and Hyper once it passes (and with them the
//! play look and Max Cinematic), change its `on: Tiers::NONE` to
//! `on: Tiers::HIGH_UP`. Nothing else changes.
//!
//! Left out on purpose: `--far-lamp-photometry` (inert) and `--capture-lock`
//! (a capture tool).

use std::cell::Cell;

/// A set of quality tiers (Low, Medium, High, Hyper), as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tiers(u8);

impl Tiers {
    /// Off in every tier: the switch is on only when asked for.
    pub const NONE: Tiers = Tiers(0);
    pub const LOW: Tiers = Tiers(1);
    pub const MEDIUM: Tiers = Tiers(2);
    pub const HIGH: Tiers = Tiers(4);
    pub const HYPER: Tiers = Tiers(8);
    /// High and Hyper, and with them the play look and Max Cinematic.
    pub const HIGH_UP: Tiers = Tiers(4 | 8);
    pub const ALL: Tiers = Tiers(15);

    pub const fn or(self, other: Tiers) -> Tiers {
        Tiers(self.0 | other.0)
    }

    /// Whether the tier named `tier` (`low`, `medium`, `high`, `hyper`) is in the set.
    pub fn holds(self, tier: &str) -> bool {
        tier_bit(tier).is_some_and(|b| self.0 & b != 0)
    }
}

fn tier_bit(tier: &str) -> Option<u8> {
    Some(match tier {
        "low" => Tiers::LOW.0,
        "medium" => Tiers::MEDIUM.0,
        "high" => Tiers::HIGH.0,
        "hyper" => Tiers::HYPER.0,
        _ => return None,
    })
}

/// What a switch stands on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Needs {
    Nothing,
    /// Another switch of this table, by index.
    Switch(usize),
    /// The hybrid rooms (`--hybrid-rooms`, which no tier sets and the play look
    /// turns on): enforced by eo-render `ShaderFeatures::of`.
    HybridRooms,
}

/// One switch: its command-line name, its Settings key and words, what it
/// stands on, and the tiers that turn it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightSwitch {
    /// The switch without its dashes: `--<flag>` / `--no-<flag>`.
    pub flag: &'static str,
    /// Its key in the Settings record (`FeatureSettings::light_switches`).
    pub key: &'static str,
    /// Its row on the Settings screen, in plain words.
    pub label: &'static str,
    pub desc: &'static str,
    pub needs: Needs,
    /// The tiers that turn it on.
    pub on: Tiers,
}

pub const SKY_TRANSPORT: usize = 0;
pub const SHADE_TONE: usize = 1;
pub const SHADOW_GRAIN: usize = 2;
pub const CONTACT_VISIBILITY: usize = 3;
pub const SOURCE_LIGHTING: usize = 4;
pub const LAMP_OWNERSHIP: usize = 5;
pub const POOL_RETURN: usize = 6;
pub const CLUSTER_FIT: usize = 7;
pub const TRUE_LAMP_COLOUR: usize = 8;
pub const SHOP_LUMINANCE: usize = 9;
pub const LIT_WINDOWS: usize = 10;
pub const NIGHT_SKY: usize = 11;
pub const COUNT: usize = 12;

/// The table. One line a switch; `on` is the only field a critic's verdict changes.
#[rustfmt::skip]
pub const LIGHT_SWITCHES: [LightSwitch; COUNT] = [
    // day
    LightSwitch { flag: "sky-transport", key: "skyTransport", label: "Sky light in shade", desc: "Daylight in shade from the share of open sky each spot sees, and the light the sunlit ground returns from below.", needs: Needs::Nothing, on: Tiers::NONE },
    LightSwitch { flag: "shade-tone", key: "shadeTone", label: "Shade at photo contrast", desc: "Open shade shown at the contrast a street photograph records against the sunlit street.", needs: Needs::Nothing, on: Tiers::NONE },
    LightSwitch { flag: "shadow-grain", key: "shadowGrain", label: "Camera grain", desc: "The camera's grain from its gain: hardly any by day, a real sensor's noise at night. With the cinematic camera only.", needs: Needs::Nothing, on: Tiers::HIGH_UP },
    LightSwitch { flag: "contact-visibility", key: "contactVisibility", label: "Traced contact shade", desc: "Sky and bounce light hidden where things meet, traced within 0.7 m. Only with ray-traced lighting on a GPU that has it.", needs: Needs::Nothing, on: Tiers::NONE },
    // night
    LightSwitch { flag: "source-lighting", key: "sourceLighting", label: "Night lit by its lamps", desc: "At night the streets take their light from the lamps, shops and sky themselves, with no fill light standing in.", needs: Needs::Nothing, on: Tiers::NONE },
    LightSwitch { flag: "lamp-ownership", key: "lampOwnership", label: "One lens per street lamp", desc: "Each street lamp's lens drawn once, near or far, never twice. Needs Night lit by its lamps.", needs: Needs::Switch(SOURCE_LIGHTING), on: Tiers::NONE },
    LightSwitch { flag: "pool-return", key: "poolReturn", label: "Light back from lamp pools", desc: "Walls past the nearest lamps lit by the light the street returns from its lamp pools. Needs Night lit by its lamps.", needs: Needs::Switch(SOURCE_LIGHTING), on: Tiers::NONE },
    LightSwitch { flag: "cluster-fit", key: "clusterFit", label: "Lamp light where it reaches", desc: "Each light counted only where its beam reaches, not across its whole box. Needs Night lit by its lamps.", needs: Needs::Switch(SOURCE_LIGHTING), on: Tiers::NONE },
    LightSwitch { flag: "true-lamp-colour", key: "trueLampColour", label: "True lamp colours", desc: "Lamps and shops glow in their own colour; the camera alone balances it. Needs Night lit by its lamps.", needs: Needs::Switch(SOURCE_LIGHTING), on: Tiers::NONE },
    LightSwitch { flag: "shop-luminance", key: "shopLuminance", label: "Shop rooms as bright as their windows", desc: "A lit shop's room lit to its own window's brightness. Needs the 3D rooms behind the windows.", needs: Needs::HybridRooms, on: Tiers::NONE },
    LightSwitch { flag: "lit-windows", key: "litWindows", label: "Homes lit room by room", desc: "At night fewer home windows lit, each at its own level and lamp colour, near and far.", needs: Needs::Nothing, on: Tiers::NONE },
    LightSwitch { flag: "night-sky", key: "nightSky", label: "Natural night sky", desc: "The clear night sky from its sources: the natural sky, moonlight, the city lamps' glow and stars at their brightness.", needs: Needs::Nothing, on: Tiers::NONE },
];

/// The tier the play look draws at (eo-app play.rs `play_tier` takes `--quality high`).
pub const PLAY_TIER: &str = "high";

thread_local! {
    // A test's copy of the table on this thread (`TableGuard`); None reads `LIGHT_SWITCHES`.
    static TEST_TABLE: Cell<Option<[LightSwitch; COUNT]>> = const { Cell::new(None) };
}

/// The table in force: `LIGHT_SWITCHES`, or a test's copy on this thread.
pub fn table() -> [LightSwitch; COUNT] {
    TEST_TABLE.with(Cell::get).unwrap_or(LIGHT_SWITCHES)
}

/// (tests) A copy of the table in force on this thread while the guard lives.
pub struct TableGuard(Option<[LightSwitch; COUNT]>);

impl TableGuard {
    pub fn new(t: [LightSwitch; COUNT]) -> Self {
        TableGuard(TEST_TABLE.with(|c| c.replace(Some(t))))
    }

    /// The table with every switch off in every tier.
    pub fn all_off() -> Self {
        Self::new(LIGHT_SWITCHES.map(|s| LightSwitch { on: Tiers::NONE, ..s }))
    }

    /// The table with every switch off but `on`'s, each in its tiers.
    pub fn with(on: &[(usize, Tiers)]) -> Self {
        let mut t = LIGHT_SWITCHES.map(|s| LightSwitch { on: Tiers::NONE, ..s });
        for &(i, tiers) in on {
            t[i].on = tiers;
        }
        Self::new(t)
    }
}

impl Drop for TableGuard {
    fn drop(&mut self) {
        TEST_TABLE.with(|c| c.set(self.0));
    }
}

/// Switches by index, as bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightSet(pub u32);

impl LightSet {
    pub const NONE: LightSet = LightSet(0);

    pub const fn has(self, i: usize) -> bool {
        self.0 & (1 << i) != 0
    }

    pub const fn with(self, i: usize, on: bool) -> LightSet {
        if on { LightSet(self.0 | (1 << i)) } else { LightSet(self.0 & !(1 << i)) }
    }

    /// The table's switches in this set, by their command-line names.
    pub fn flags(self) -> Vec<&'static str> {
        LIGHT_SWITCHES.iter().enumerate().filter(|(i, _)| self.has(*i)).map(|(_, s)| s.flag).collect()
    }
}

/// `set` without the switches whose table switch they stand on is out of it
/// (`keep` holds the ones left as they are: given on the line).
fn drop_orphans(t: &[LightSwitch; COUNT], set: LightSet, keep: LightSet) -> LightSet {
    let mut v = set;
    for (i, s) in t.iter().enumerate() {
        if let Needs::Switch(d) = s.needs {
            if !keep.has(i) && !v.has(d) {
                v = v.with(i, false);
            }
        }
    }
    v
}

/// The switches the tier named `tier` turns on (none for a name that is no tier), as the
/// table lists them; what each stands on is looked at once the line is read (`LightChoice::effective`).
pub fn tier_set(tier: &str) -> LightSet {
    table().iter().enumerate().filter(|(_, s)| s.on.holds(tier)).fold(LightSet::NONE, |v, (i, _)| v.with(i, true))
}

/// The play look's switches: its tier's.
pub fn play_set() -> LightSet {
    tier_set(PLAY_TIER)
}

/// The switches a Settings preset (`FEATURE_PRESETS`) turns on: its tier's, Max
/// Cinematic Hyper's; None for a key that is no preset (`custom`).
pub fn preset_set(preset: &str) -> Option<LightSet> {
    match preset {
        "low" | "medium" | "high" | "hyper" => Some(tier_set(preset)),
        "maxCinematic" => Some(tier_set("hyper")),
        _ => None,
    }
}

/// `--<flag>` / `--no-<flag>` of a switch in the table: its index and whether on.
pub fn parse_flag(arg: &str) -> Option<(usize, bool)> {
    let (name, on) = match arg.strip_prefix("--no-") {
        Some(n) => (n, false),
        None => (arg.strip_prefix("--")?, true),
    };
    LIGHT_SWITCHES.iter().position(|s| s.flag == name).map(|i| (i, on))
}

/// The index of the switch whose Settings key is `key`.
pub fn index_of_key(key: &str) -> Option<usize> {
    LIGHT_SWITCHES.iter().position(|s| s.key == key)
}

/// How a run's switches were chosen: the defaults (the tier's, the play look's,
/// a Settings preset's or toggle's) and the switches the command line gave,
/// which win over them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightChoice {
    pub defaults: LightSet,
    /// The switches the command line named, and of them the ones it turned on.
    pub given: LightSet,
    pub on: LightSet,
}

impl LightChoice {
    /// This choice with the line's `given` (and of them `on`) over its own.
    pub fn over(self, given: LightSet, on: LightSet) -> LightChoice {
        LightChoice {
            defaults: self.defaults,
            given: LightSet(self.given.0 | given.0),
            on: LightSet((self.on.0 & !given.0) | (on.0 & given.0)),
        }
    }

    /// Switch `i` as chosen, before what it stands on is looked at.
    pub fn value(self, i: usize) -> bool {
        if self.given.has(i) { self.on.has(i) } else { self.defaults.has(i) }
    }

    /// The switches on: as chosen, a default left out where the table switch it
    /// stands on is off (a given one stays as given; its code checks again).
    pub fn effective(self) -> LightSet {
        let chosen = LightSet((self.defaults.0 & !self.given.0) | (self.on.0 & self.given.0));
        drop_orphans(&table(), chosen, self.given)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_indices_name_their_rows_and_every_flag_and_key_is_its_own() {
        let named = [
            (SKY_TRANSPORT, "sky-transport"), (SHADE_TONE, "shade-tone"), (SHADOW_GRAIN, "shadow-grain"),
            (CONTACT_VISIBILITY, "contact-visibility"), (SOURCE_LIGHTING, "source-lighting"),
            (LAMP_OWNERSHIP, "lamp-ownership"), (POOL_RETURN, "pool-return"), (CLUSTER_FIT, "cluster-fit"),
            (TRUE_LAMP_COLOUR, "true-lamp-colour"), (SHOP_LUMINANCE, "shop-luminance"),
            (LIT_WINDOWS, "lit-windows"), (NIGHT_SKY, "night-sky"),
        ];
        assert_eq!(named.len(), COUNT);
        for (i, flag) in named {
            assert_eq!(LIGHT_SWITCHES[i].flag, flag);
            assert_eq!(parse_flag(&format!("--{flag}")), Some((i, true)));
            assert_eq!(parse_flag(&format!("--no-{flag}")), Some((i, false)));
            assert_eq!(index_of_key(LIGHT_SWITCHES[i].key), Some(i));
        }
        for (i, a) in LIGHT_SWITCHES.iter().enumerate() {
            assert!(LIGHT_SWITCHES.iter().skip(i + 1).all(|b| a.flag != b.flag && a.key != b.key), "{}", a.flag);
            assert!(!a.label.is_empty() && !a.desc.is_empty(), "{}", a.flag);
        }
        for left_out in ["--far-lamp-photometry", "--no-far-lamp-photometry", "--capture-lock", "--quality", "sky-transport", "--sky-transportx"] {
            assert_eq!(parse_flag(left_out), None, "{left_out}");
        }
        assert_eq!(LIGHT_SWITCHES[LAMP_OWNERSHIP].needs, Needs::Switch(SOURCE_LIGHTING));
        assert_eq!(LIGHT_SWITCHES[SHOP_LUMINANCE].needs, Needs::HybridRooms);
    }

    /// The shipped table turns no switch on in a tier where what it stands on is off (there it
    /// would be dropped without a word): turn the source lighting on with its four.
    #[test]
    fn the_shipped_table_turns_nothing_on_without_what_it_stands_on() {
        for s in LIGHT_SWITCHES {
            if let Needs::Switch(d) = s.needs {
                assert_eq!(s.on.0 & !LIGHT_SWITCHES[d].on.0, 0, "{} is on in a tier without {}", s.flag, LIGHT_SWITCHES[d].flag);
            }
        }
    }

    #[test]
    fn a_tier_a_preset_and_the_play_look_read_the_table() {
        let _t = TableGuard::with(&[(SKY_TRANSPORT, Tiers::HIGH_UP), (NIGHT_SKY, Tiers::HYPER)]);
        assert_eq!(tier_set("low"), LightSet::NONE);
        assert_eq!(tier_set("medium"), LightSet::NONE);
        assert_eq!(tier_set("high").flags(), ["sky-transport"]);
        assert_eq!(tier_set("hyper").flags(), ["sky-transport", "night-sky"]);
        assert_eq!(play_set(), tier_set("high"));
        assert_eq!(preset_set("maxCinematic"), Some(tier_set("hyper")));
        assert_eq!(preset_set("high"), Some(tier_set("high")));
        assert_eq!(preset_set("custom"), None);
        assert_eq!(tier_set("ultra"), LightSet::NONE);
    }

    #[test]
    fn a_switch_on_without_what_it_stands_on_is_off_unless_given() {
        let _t = TableGuard::with(&[(LAMP_OWNERSHIP, Tiers::HIGH_UP), (SOURCE_LIGHTING, Tiers::HYPER)]);
        let high = LightChoice { defaults: tier_set("high"), ..Default::default() };
        assert_eq!(high.effective(), LightSet::NONE, "lamp ownership without the source lighting");
        let with_source = high.over(LightSet::NONE.with(SOURCE_LIGHTING, true), LightSet::NONE.with(SOURCE_LIGHTING, true));
        assert_eq!(with_source.effective().flags(), ["source-lighting", "lamp-ownership"], "the line's source lighting under it");
        let hyper = LightChoice { defaults: tier_set("hyper"), ..Default::default() };
        assert_eq!(hyper.effective().flags(), ["source-lighting", "lamp-ownership"]);
        let no_source = hyper.over(LightSet::NONE.with(SOURCE_LIGHTING, true), LightSet::NONE);
        assert_eq!(no_source.effective(), LightSet::NONE, "--no-source-lighting takes its lamps with it");
        let asked = LightChoice::default().over(LightSet::NONE.with(LAMP_OWNERSHIP, true), LightSet::NONE.with(LAMP_OWNERSHIP, true));
        assert_eq!(asked.effective().flags(), ["lamp-ownership"], "given on the line it stays as given");
    }

    #[test]
    fn the_line_wins_over_the_defaults_and_a_later_choice_keeps_it() {
        let d = LightChoice { defaults: LightSet::NONE.with(SKY_TRANSPORT, true).with(NIGHT_SKY, true), ..Default::default() };
        let c = d.over(LightSet::NONE.with(SKY_TRANSPORT, true).with(SHADE_TONE, true), LightSet::NONE.with(SHADE_TONE, true));
        assert_eq!(c.effective().flags(), ["shade-tone", "night-sky"]);
        // a later tier (a fresh set of defaults, no switch of its own) keeps what the line gave
        let later = LightChoice { defaults: LightSet::NONE.with(SKY_TRANSPORT, true), ..c }.over(LightSet::NONE, LightSet::NONE);
        assert_eq!(later.effective().flags(), ["shade-tone"]);
        assert!(!later.value(SKY_TRANSPORT) && later.value(SHADE_TONE));
    }
}
